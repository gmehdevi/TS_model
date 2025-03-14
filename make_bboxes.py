#!/usr/bin/env python3.10
import os
import glob
import json
import logging
import zipfile
import numpy as np
from shapely.geometry import shape, box
from shapely.strtree import STRtree
import geopandas as gpd
from rasterio.transform import from_origin
from PIL import Image
from tqdm import tqdm
import warnings
import gc

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None

#  ------------------ Configuration ------------------
GEOJSON_DIR = "/mnt/Gabriel/Ortofoto/SPT_2023/new_bboxes"  # Directory with GeoJSON files
ZIP_FOLDER = "/mnt/Gabriel/Ortofoto/"  # Directory containing ZIP files (with JPEG + world file)
SHAPEFILE = "/mnt/Gabriel/Ortofoto/SPT_2023/F_A_SPT_2023.shp"  # Shapefile with polygons (SPT field)
OUTPUT_DIR = "/mnt/Gabriel/Ortofoto/SPT_2023/new_bbox/"  # Base folder for output patches

SPT_FIELD = "SPT"
MAX_SAMPLES_PER_CLASS = None  # No limit if None
PADDING_FACTOR = 0.1  # Padding factor for bounding box extraction

# ------------------ Custom Logging Setup ------------------
class TqdmLoggingHandler(logging.Handler):
    """
    Logging handler that writes log messages using tqdm.write() so that they appear alongside
    progress bars without interrupting them.
    """
    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)

logger = logging.getLogger()
logger.setLevel(logging.INFO)
logger.handlers = []
handler = TqdmLoggingHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(handler)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------ CRS Enforcement & Shapefile Loading ------------------
logger.info("Loading shapefile...")
try:
    gdf_shp = gpd.read_file(SHAPEFILE)
except Exception as e:
    logger.error(f"Error reading shapefile: {e}")
    raise

if gdf_shp.crs is None:
    gdf_shp.set_crs(epsg=5514, inplace=True)
elif gdf_shp.crs.to_string() != "EPSG:5514":
    gdf_shp = gdf_shp.to_crs(epsg=5514)
shp_sindex = gdf_shp.sindex

# ------------------ Global Caches ------------------
zip_image_cache = {}  # Cache for loaded JPEG images from ZIP files

# ------------------ Helper Functions ------------------
def pad_geometry(geom, padding_factor):
    """Expand the geometry's bounding box by the given padding factor."""
    minx, miny, maxx, maxy = geom.bounds
    width = maxx - minx
    height = maxy - miny
    pad_x = padding_factor * width
    pad_y = padding_factor * height
    return box(minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y)

def compute_image_bbox(world_params, img_w, img_h):
    """Compute image bounding box from world file parameters."""
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2
    east = west + p_x * img_w
    south = north + p_y * img_h
    return box(west, south, east, north)

def get_affine_from_world(world_params):
    """Compute affine transform from world file parameters."""
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2
    return from_origin(west, north, p_x, -p_y)

def extract_zip_info(zip_path):
    """Extract JPEG filename, world file parameters, and image bbox from a zip file."""
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            files = zf.namelist()
            jpeg_file = next((f for f in files if f.lower().endswith(('.jpg', '.jpeg'))), None)
            world_file = next((f for f in files if f.lower().endswith('.jgw')), None)
            if not jpeg_file or not world_file:
                raise ValueError("Missing JPEG or world file.")
            with zf.open(world_file) as f:
                # Only read the first 6 lines
                lines = [f.readline().decode('utf-8').strip() for _ in range(6)]
            if len(lines) < 6:
                raise ValueError("Invalid world file.")
            p_x = float(lines[0])
            p_y = float(lines[3])
            c_x = float(lines[4])
            c_y = float(lines[5])
            world_params = (p_x, p_y, c_x, c_y)
            with zf.open(jpeg_file) as f:
                with Image.open(f) as img:
                    img_w, img_h = img.size
            bbox = compute_image_bbox(world_params, img_w, img_h)
            # Force bounding box to EPSG:5514
            bbox = gpd.GeoSeries([bbox], crs="EPSG:5514").iloc[0]
            return {'zip_path': zip_path, 'jpeg_file': jpeg_file, 'world_params': world_params, 'bbox': bbox}
    except Exception as e:
        logger.error(f"Error extracting zip info from {zip_path}: {e}")
        return None

def load_jpeg_from_zip(zip_info):
    """
    Load and return the JPEG image from a zip file as a NumPy array.
    Uses a cache to avoid reloading the same image multiple times.
    """
    global zip_image_cache
    zip_path = zip_info['zip_path']
    if zip_path in zip_image_cache:
        return zip_image_cache[zip_path]
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            with zf.open(zip_info['jpeg_file']) as f:
                with Image.open(f) as img:
                    image = np.array(img.convert("RGB"))
        zip_image_cache[zip_path] = image
        return image
    except Exception as e:
        logger.error(f"Error loading JPEG from {zip_path}: {e}")
        return None

def extract_patch_from_zip(zip_info, padded_geom):
    """
    Extract a patch from the image using a window defined by the centroid of the padded geometry
    and its dimensions. The window is centered on the centroid. If the window extends beyond the image,
    missing areas are filled with zeros.
    """
    try:
        img = load_jpeg_from_zip(zip_info)
        if img is None:
            return None
        affine = get_affine_from_world(zip_info['world_params'])
        inv_affine = ~affine
        centroid = padded_geom.centroid
        cx, cy = centroid.x, centroid.y
        minx, miny, maxx, maxy = padded_geom.bounds
        width_world = maxx - minx
        height_world = maxy - miny
        pixel_width = affine.a
        pixel_height = abs(affine.e)
        half_w = int((width_world / pixel_width) / 2)
        half_h = int((height_world / pixel_height) / 2)
        pcx, pcy = map(int, inv_affine * (cx, cy))
        window_x0 = pcx - half_w
        window_y0 = pcy - half_h
        window_x1 = pcx + half_w
        window_y1 = pcy + half_h
        H, W, C = img.shape
        clip_x0 = max(0, window_x0)
        clip_y0 = max(0, window_y0)
        clip_x1 = min(W, window_x1)
        clip_y1 = min(H, window_y1)
        full_patch = np.zeros((window_y1 - window_y0, window_x1 - window_x0, C), dtype=img.dtype)
        offset_x = clip_x0 - window_x0
        offset_y = clip_y0 - window_y0
        full_patch[offset_y:offset_y + (clip_y1 - clip_y0),
                   offset_x:offset_x + (clip_x1 - clip_x0), :] = img[clip_y0:clip_y1, clip_x0:clip_x1, :]
        return full_patch
    except Exception as e:
        logger.error(f"Error during patch extraction: {e}")
        return None

def process_geojson_file(geojson_path, zip_infos, zip_tree, zip_bbox_to_info):
    """
    Process a GeoJSON file. For each feature, compute the padded geometry and its centroid.
    Then, select a ZIP candidate (based on centroid containment) and classify the feature
    using shapefile polygons. Only process features whose polygon's SPT field contains 'C'.
    Extract the patch and save it with a unique name.
    """
    logger.info(f"Processing GeoJSON file: {geojson_path}")
    try:
        with open(geojson_path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        logger.error(f"Error reading GeoJSON file {geojson_path}: {e}")
        return
    features = data.get("features", [])
    for feature in tqdm(features, desc="Processing features", leave=False):
        try:
            geom = shape(feature["geometry"])
            padded_geom = pad_geometry(geom, PADDING_FACTOR)
            centroid = padded_geom.centroid
        except Exception as e:
            logger.error(f"Error processing geometry: {e}")
            continue

        # Query the spatial index for candidate ZIPs
        candidate_bboxes = zip_tree.query(centroid)
        zip_candidates = [zip_bbox_to_info[id(b)] for b in candidate_bboxes if b.contains(centroid)]
        if not zip_candidates:
            logger.info("Feature centroid not contained in any ZIP image; skipping.")
            continue
        zip_info = zip_candidates[0]

        try:
            candidate_idx = list(shp_sindex.intersection((centroid.x, centroid.y, centroid.x, centroid.y)))
            candidates = gdf_shp.iloc[candidate_idx]
            poly_matches = [row for _, row in candidates.iterrows() if row.geometry.contains(centroid)]
        except Exception as e:
            logger.error(f"Error during spatial lookup: {e}")
            continue
        if not poly_matches:
            logger.info("No shapefile polygon contains feature centroid; skipping.")
            continue
        best_match = poly_matches[0]
        spt_value = best_match.get(SPT_FIELD)
        if not spt_value or "C" not in spt_value.upper():
            logger.info("Feature's polygon SPT field does not contain 'C'; skipping.")
            continue

        spt_folder = os.path.join(OUTPUT_DIR, str(spt_value))
        os.makedirs(spt_folder, exist_ok=True)
        if MAX_SAMPLES_PER_CLASS is not None:
            try:
                # Using os.scandir for efficiency in listing directory contents.
                existing = sum(1 for entry in os.scandir(spt_folder) if entry.is_file())
            except Exception as e:
                logger.error(f"Error listing directory {spt_folder}: {e}")
                existing = 0
            if existing >= MAX_SAMPLES_PER_CLASS:
                logger.info(f"Max samples reached for SPT {spt_value}; skipping feature.")
                continue

        patch = extract_patch_from_zip(zip_info, padded_geom)
        if patch is None:
            continue

        try:
            # Generate a unique ID using a hash of the geometry's string representation.
            feature_id = str(abs(hash(str(feature["geometry"]))) % (10 ** 8))
        except Exception as e:
            logger.error(f"Error generating feature id: {e}")
            feature_id = "unknown"
        base_name = os.path.splitext(os.path.basename(geojson_path))[0]
        output_filename = os.path.join(spt_folder, f"{base_name}_{feature_id}.png")
        try:
            Image.fromarray(patch).save(output_filename)
            logger.info(f"Saved patch to {output_filename}")
        except Exception as e:
            logger.error(f"Error saving patch image: {e}")

def main():
    global zip_image_cache
    logger.info("Extracting ZIP info...")
    zip_files = glob.glob(os.path.join(ZIP_FOLDER, "*.zip"))
    zip_infos = []
    for zf in tqdm(zip_files, desc="Processing ZIP files"):
        info = extract_zip_info(zf)
        if info is not None:
            zip_infos.append(info)
    if not zip_infos:
        logger.error("No valid zip files found in ZIP_FOLDER.")
        return

    # Build a spatial index for ZIP bounding boxes.
    zip_bboxes = []
    zip_bbox_to_info = {}
    for zi in zip_infos:
        if zi is not None:
            bbox = zi['bbox']
            zip_bboxes.append(bbox)
            zip_bbox_to_info[id(bbox)] = zi
    zip_tree = STRtree(zip_bboxes)

    geojson_files = glob.glob(os.path.join(GEOJSON_DIR, "*.geojson"))
    if not geojson_files:
        logger.error(f"No GeoJSON files found in {GEOJSON_DIR}.")
        return

    logger.info(f"Found {len(geojson_files)} GeoJSON files. Starting processing...")
    for gj in tqdm(geojson_files, desc="Processing GeoJSON files"):
        try:
            process_geojson_file(gj, zip_infos, zip_tree, zip_bbox_to_info)
            # Clear the JPEG cache after processing each GeoJSON file to free memory.
            zip_image_cache.clear()
            gc.collect()
        except Exception as e:
            logger.error(f"Error processing GeoJSON file {gj}: {e}")
            continue

    logger.info("All GeoJSON files have been processed.")
    tqdm.write("Processing complete.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Unhandled exception: {e}")
