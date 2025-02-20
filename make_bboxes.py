#!/usr/bin/env python3.10
import os
import glob
import json
import zipfile
import numpy as np
from shapely.geometry import shape, box
import geopandas as gpd
from rasterio.transform import from_origin
from PIL import Image
from tqdm import tqdm
import warnings
import gc

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None

# ------------------ Configuration ------------------
GEOJSON_DIR = "/mnt/Gabriel/Ortofoto/SPT_2023/Bounding_boxes_UHUL"  # Directory with GeoJSON files
ZIP_FOLDER = "/mnt/Gabriel/Ortofoto/"  # Directory containing ZIP files (with JPEG + world file)
SHAPEFILE = "/mnt/Gabriel/Ortofoto/SPT_2023/F_A_SPT_2023.shp"  # Shapefile with polygons (SPT field)
OUTPUT_DIR = "/mnt/Gabriel/Ortofoto/SPT_2023/bbox"  # Base folder for output patches

SPT_FIELD = "SPT"
MAX_SAMPLES_PER_CLASS = None  # No limit if None
PADDING_FACTOR = 0.05         # Increase bounding boxes by 5%

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------ Helper Functions ------------------
def pad_geometry(geom, padding_factor):
    minx, miny, maxx, maxy = geom.bounds
    pad_x = padding_factor * (maxx - minx)
    pad_y = padding_factor * (maxy - miny)
    return box(minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y)

def compute_image_bbox(world_params, img_w, img_h):
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2
    return box(west, north - p_y * img_h, west + p_x * img_w, north)

def get_affine_from_world(world_params):
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2
    return from_origin(west, north, p_x, -p_y)

def extract_zip_info(zip_path):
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
            bbox = gpd.GeoSeries([bbox], crs="EPSG:5514").iloc[0]
            return {'zip_path': zip_path, 'jpeg_file': jpeg_file, 'world_params': world_params, 'bbox': bbox}
    except Exception as e:
        tqdm.write(f"ERROR: Error extracting zip info from {zip_path}: {e}")
        return None

def load_jpeg_from_zip(zip_info):
    try:
        with zipfile.ZipFile(zip_info['zip_path'], 'r') as zf:
            with zf.open(zip_info['jpeg_file']) as f:
                with Image.open(f) as img:
                    return np.array(img.convert("RGB"))
    except Exception as e:
        tqdm.write(f"ERROR: Error loading JPEG from {zip_info['zip_path']}: {e}")
        return None

def extract_patch_from_zip(zip_info, padded_geom):
    try:
        img = load_jpeg_from_zip(zip_info)
        if img is None:
            return None
        affine = get_affine_from_world(zip_info['world_params'])
        inv_affine = ~affine
        centroid = padded_geom.centroid
        cx, cy = centroid.x, centroid.y
        minx, miny, maxx, maxy = padded_geom.bounds
        pixel_w = affine.a
        pixel_h = abs(affine.e)
        half_w = int((maxx - minx) / (2 * pixel_w))
        half_h = int((maxy - miny) / (2 * pixel_h))
        pcx, pcy = map(int, inv_affine * (cx, cy))
        window = (pcx - half_w, pcy - half_h, pcx + half_w, pcy + half_h)
        H, W, C = img.shape
        win_x0 = max(0, window[0])
        win_y0 = max(0, window[1])
        win_x1 = min(W, window[2])
        win_y1 = min(H, window[3])
        patch = np.zeros((window[3] - window[1], window[2] - window[0], C), dtype=img.dtype)
        offset_x = win_x0 - window[0]
        offset_y = win_y0 - window[1]
        patch[offset_y:offset_y + (win_y1 - win_y0),
              offset_x:offset_x + (win_x1 - win_x0), :] = img[win_y0:win_y1, win_x0:win_x1, :]
        return patch
    except Exception as e:
        tqdm.write(f"ERROR: Error during patch extraction: {e}")
        return None

def process_geojson_file(geojson_path, zip_infos, gdf_shp, shp_sindex):
    tqdm.write(f"INFO: Processing GeoJSON file: {geojson_path}")
    try:
        with open(geojson_path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        tqdm.write(f"ERROR: Error reading GeoJSON file {geojson_path}: {e}")
        return
    features = data.get("features", [])
    for feature in tqdm(features, desc="Processing features", leave=False):
        try:
            geom = shape(feature["geometry"])
            padded_geom = pad_geometry(geom, PADDING_FACTOR)
        except Exception as e:
            tqdm.write(f"ERROR: Error processing geometry: {e}")
            continue

        zip_candidates = [zi for zi in zip_infos if zi is not None and zi['bbox'].contains(padded_geom.centroid)]
        if not zip_candidates:
            tqdm.write("INFO: Feature centroid not contained in any ZIP image; skipping.")
            continue
        zip_info = zip_candidates[0]

        try:
            candidate_idx = list(shp_sindex.intersection((padded_geom.centroid.x, padded_geom.centroid.y,
                                                            padded_geom.centroid.x, padded_geom.centroid.y)))
            candidates = gdf_shp.iloc[candidate_idx]
            poly_matches = [row for _, row in candidates.iterrows() if row.geometry.contains(padded_geom.centroid)]
        except Exception as e:
            tqdm.write(f"ERROR: Error during spatial lookup: {e}")
            continue
        if not poly_matches:
            tqdm.write("INFO: No shapefile polygon contains feature centroid; skipping.")
            continue
        best_match = poly_matches[0]
        spt_value = best_match.get(SPT_FIELD)
        if not spt_value or "C" not in spt_value.upper():
            tqdm.write("INFO: Feature's polygon SPT field does not contain 'C'; skipping.")
            continue

        spt_folder = os.path.join(OUTPUT_DIR, str(spt_value))
        os.makedirs(spt_folder, exist_ok=True)
        if MAX_SAMPLES_PER_CLASS is not None:
            try:
                existing = len([f for f in os.listdir(spt_folder) if os.path.isfile(os.path.join(spt_folder, f))])
            except Exception as e:
                tqdm.write(f"ERROR: Error listing directory {spt_folder}: {e}")
                existing = 0
            if existing >= MAX_SAMPLES_PER_CLASS:
                tqdm.write(f"INFO: Max samples reached for SPT {spt_value}; skipping feature.")
                continue

        patch = extract_patch_from_zip(zip_info, padded_geom)
        if patch is None:
            continue

        try:
            feature_id = str(abs(hash(str(feature["geometry"]))) % (10 ** 8))
        except Exception as e:
            tqdm.write(f"ERROR: Error generating feature id: {e}")
            feature_id = "unknown"
        base_name = os.path.splitext(os.path.basename(geojson_path))[0]
        minx, miny, maxx, maxy = padded_geom.bounds
        coord_str = f"{minx:.2f}_{miny:.2f}_{maxx:.2f}_{maxy:.2f}"
        output_filename = os.path.join(spt_folder, f"{base_name}_{feature_id}_{coord_str}.png")
        try:
            Image.fromarray(patch).save(output_filename)
            tqdm.write(f"INFO: Saved patch to {output_filename}")
        except Exception as e:
            tqdm.write(f"ERROR: Error saving patch image: {e}")

# --------------------------- Main Entry Point ---------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tqdm.write("INFO: Loading shapefile...")
    try:
        gdf_shp = gpd.read_file(SHAPEFILE)
    except Exception as e:
        tqdm.write(f"ERROR: Error reading shapefile: {e}")
        raise

    if gdf_shp.crs is None:
        gdf_shp.set_crs(epsg=5514, inplace=True)
    elif gdf_shp.crs.to_string() != "EPSG:5514":
        gdf_shp = gdf_shp.to_crs(epsg=5514)
    shp_sindex = gdf_shp.sindex

    tqdm.write("INFO: Extracting ZIP info...")
    zip_files = glob.glob(os.path.join(ZIP_FOLDER, "*.zip"))
    zip_infos = []
    for zf in tqdm(zip_files, desc="Processing ZIP files"):
        info = extract_zip_info(zf)
        if info is not None:
            zip_infos.append(info)
    if not zip_infos:
        tqdm.write("ERROR: No valid zip files found in ZIP_FOLDER.")
        return

    geojson_files = glob.glob(os.path.join(GEOJSON_DIR, "*.geojson"))
    if not geojson_files:
        tqdm.write(f"ERROR: No GeoJSON files found in {GEOJSON_DIR}.")
        return

    tqdm.write(f"INFO: Found {len(geojson_files)} GeoJSON files. Starting processing...")
    for gj in tqdm(geojson_files, desc="Processing GeoJSON files"):
        try:
            process_geojson_file(gj, zip_infos, gdf_shp, shp_sindex)
            gc.collect()
        except Exception as e:
            tqdm.write(f"ERROR: Error processing GeoJSON file {gj}: {e}")
            continue

    tqdm.write("INFO: All GeoJSON files have been processed.")
    tqdm.write("Processing complete.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        tqdm.write(f"ERROR: Unhandled exception: {e}")
