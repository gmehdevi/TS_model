#!/usr/bin/env python3.10
import os
import glob
import json
import logging
import zipfile
import numpy as np
from shapely.geometry import shape, box
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds
from rasterio.transform import from_origin
from rasterio.plot import reshape_as_image
from PIL import Image
from tqdm import tqdm
import warnings
import gc

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None

TARGET_CRS = "EPSG:5514"
VECTOR_DIR = "/mnt/Gabriel/Ortofoto/SPT_2023/Bounding_boxes_VLS"  # Directory with GeoJSON or GPKG files
ZIP_FOLDER = "/mnt/Gabriel/Ortofoto/"  # Directory containing ZIP files (with JPEG + world file)
RASTER = "/mnt/Gabriel/Ortofoto/vls_all_5514.tif"  # Raster file for extracting patches
SHAPEFILE = "/mnt/Gabriel/Ortofoto/SPT_2023/F_A_SPT_2023.shp"  # Shapefile with polygons (SPT field)
OUTPUT_DIR = "/mnt/Gabriel/Ortofoto/SPT_2023/bbox/"  # Base folder for output patches

SPT_FIELD = "SPT"
MAX_SAMPLES_PER_CLASS = None  # No limit if None
PADDING_FACTOR = 0           # No padding; change (e.g., 0.05 for 5% padding)

os.makedirs(OUTPUT_DIR, exist_ok=True)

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

# ------------------ CRS Enforcement & Shapefile Loading ------------------
logger.info("Loading shapefile...")
try:
    gdf_shp = gpd.read_file(SHAPEFILE)
except Exception as e:
    logger.error(f"Error reading shapefile: {e}")
    raise

# Ensure the shapefile is in TARGET_CRS
if gdf_shp.crs is None:
    gdf_shp.set_crs(TARGET_CRS, inplace=True)
elif gdf_shp.crs.to_string() != TARGET_CRS:
    gdf_shp = gdf_shp.to_crs(TARGET_CRS)
shp_sindex = gdf_shp.sindex

# ------------------ Global ZIP Cache ------------------
zip_cache = {}  # Cache for loaded JPEG images from ZIP files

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
                lines = f.read().decode('utf-8').splitlines()
            if len(lines) < 6:
                raise ValueError("Invalid world file.")
            p_x = float(lines[0].strip())
            p_y = float(lines[3].strip())
            c_x = float(lines[4].strip())
            c_y = float(lines[5].strip())
            world_params = (p_x, p_y, c_x, c_y)
            with zf.open(jpeg_file) as f:
                with Image.open(f) as img:
                    img_w, img_h = img.size
            bbox = compute_image_bbox(world_params, img_w, img_h)
            # Force bounding box to TARGET_CRS
            bbox = gpd.GeoSeries([bbox], crs=TARGET_CRS).iloc[0]
            return {'zip_path': zip_path, 'jpeg_file': jpeg_file, 'world_params': world_params, 'bbox': bbox}
    except Exception as e:
        logger.error(f"Error extracting zip info from {zip_path}: {e}")
        return None

def load_jpeg_from_zip(zip_info):
    """Load and return the JPEG image from a zip file as a NumPy array (no caching)."""
    try:
        with zipfile.ZipFile(zip_info['zip_path'], 'r') as zf:
            with zf.open(zip_info['jpeg_file']) as f:
                with Image.open(f) as img:
                    return np.array(img.convert("RGB"))
    except Exception as e:
        logger.error(f"Error loading JPEG from {zip_info['zip_path']}: {e}")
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

def load_features(vector_file):
    """
    Load features from a vector file (GeoJSON or GPKG) using GeoPandas.
    The features are reprojected to TARGET_CRS to match the shapefile and raster.
    """
    try:
        gdf = gpd.read_file(vector_file)
        # If the vector file doesn't have a CRS, assume TARGET_CRS
        if gdf.crs is None:
            gdf.set_crs(TARGET_CRS, inplace=True)
        elif gdf.crs.to_string() != TARGET_CRS:
            gdf = gdf.to_crs(TARGET_CRS)
        features = []
        for idx, row in gdf.iterrows():
            feature = {
                "geometry": row.geometry.__geo_interface__,
                "properties": row.to_dict()
            }
            features.append(feature)
        return features
    except Exception as e:
        logger.error(f"Error loading features from {vector_file}: {e}")
        return []

def extract_patch_from_raster(raster_path, geom, padding_factor):
    """Extract a patch from the raster using the geometry bounds and padding."""
    try:
        with rasterio.open(raster_path) as raster:
            padded_geom = pad_geometry(geom, padding_factor)
            minx, miny, maxx, maxy = padded_geom.bounds
            logger.debug(f"Padded geometry bounds: {minx}, {miny}, {maxx}, {maxy}")
            window = from_bounds(minx, miny, maxx, maxy, transform=raster.transform)
            patch = raster.read(window=window)
            return patch
    except Exception as e:
        logger.error(f"Error extracting patch from raster: {e}")
        return None

def process_vector_file_raster(vector_file, raster_path):
    """
    Process a vector file (GeoJSON or GPKG) for raster extraction.
    For each feature, compute the padded geometry and its centroid.
    Classify the feature using the shapefile and only process features with SPT field containing 'C'.
    Extract the patch from the raster and save it as a PNG image.
    """
    logger.info(f"Processing vector file: {vector_file}")
    features = load_features(vector_file)
    if not features:
        logger.error(f"No features found in {vector_file}.")
        return

    for feature in tqdm(features, desc="Processing features", leave=False):
        try:
            geom = shape(feature["geometry"])
            padded_geom = pad_geometry(geom, PADDING_FACTOR)
            centroid = padded_geom.centroid
        except Exception as e:
            logger.error(f"Error processing geometry: {e}")
            continue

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
                existing = len([f for f in os.listdir(spt_folder) if os.path.isfile(os.path.join(spt_folder, f))])
            except Exception as e:
                logger.error(f"Error listing directory {spt_folder}: {e}")
                existing = 0
            if existing >= MAX_SAMPLES_PER_CLASS:
                logger.info(f"Max samples reached for SPT {spt_value}; skipping feature.")
                continue

        patch = extract_patch_from_raster(raster_path, geom, PADDING_FACTOR)
        if patch is None:
            logger.warning("Failed to extract patch for feature, skipping")
            continue

        try:
            logger.debug(f"Patch shape: {patch.shape}, dtype: {patch.dtype}")
            feature_id = str(abs(hash(str(feature["geometry"]))) % (10 ** 8))
            base_name = os.path.splitext(os.path.basename(vector_file))[0]
            output = os.path.join(spt_folder, f"{base_name}_{feature_id}.png")
            patch_image = reshape_as_image(patch)
            Image.fromarray(patch_image).save(output)
            logger.info(f"Saved patch to {output}")
        except Exception as e:
            logger.error(f"Error saving patch: {e}")

def process_vector_file_zip(vector_file, zip_infos):
    """
    Process a vector file (GeoJSON or GPKG) for ZIP-based extraction.
    For each feature, compute the padded geometry and its centroid.
    Classify the feature using the shapefile and only process features with SPT field containing 'C'.
    Extract the patch from the corresponding ZIP image and save it as a PNG.
    """
    logger.info(f"Processing vector file: {vector_file}")
    features = load_features(vector_file)
    if not features:
        logger.error(f"No features found in {vector_file}.")
        return

    for feature in tqdm(features, desc="Processing features", leave=False):
        try:
            geom = shape(feature["geometry"])
            padded_geom = pad_geometry(geom, PADDING_FACTOR)
            centroid = padded_geom.centroid
        except Exception as e:
            logger.error(f"Error processing geometry: {e}")
            continue

        zip_candidates = [zi for zi in zip_infos if zi is not None and zi['bbox'].contains(centroid)]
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
                existing = len([f for f in os.listdir(spt_folder) if os.path.isfile(os.path.join(spt_folder, f))])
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
            feature_id = str(abs(hash(str(feature["geometry"]))) % (10 ** 8))
        except Exception as e:
            logger.error(f"Error generating feature id: {e}")
            feature_id = "unknown"
        base_name = os.path.splitext(os.path.basename(vector_file))[0]
        output_filename = os.path.join(spt_folder, f"{base_name}_{feature_id}.png")
        try:
            Image.fromarray(patch).save(output_filename)
            logger.info(f"Saved patch to {output_filename}")
        except Exception as e:
            logger.error(f"Error saving patch image: {e}")

def main():
    # Determine vector files (GeoJSON or GPKG) in the directory
    vector_files = glob.glob(os.path.join(VECTOR_DIR, "*.geojson"))
    vector_files += glob.glob(os.path.join(VECTOR_DIR, "*.gpkg"))
    if not vector_files:
        logger.error(f"No vector files (GeoJSON or GPKG) found in {VECTOR_DIR}.")
        return

    logger.info(f"Found {len(vector_files)} vector files. Starting processing...")

    # If a raster is defined, process with raster extraction
    if RASTER is not None:
        for vf in tqdm(vector_files, desc="Processing vector files"):
            process_vector_file_raster(vf, RASTER)
    else:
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
        for vf in tqdm(vector_files, desc="Processing vector files"):
            process_vector_file_zip(vf, zip_infos)
            zip_cache.clear()
            gc.collect()

    logger.info("All vector files have been processed.")
    tqdm.write("Processing complete.")

if __name__ == "__main__":
    main()
