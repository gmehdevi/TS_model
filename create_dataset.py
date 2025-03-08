#!/usr/bin/env python3.10
import os
import zipfile
import warnings
import math
import time

import rasterio
from rasterio.windows import Window
import rasterio.features
import geopandas as gpd
import numpy as np
from shapely.geometry import box
from PIL import Image
from tqdm import tqdm
from rasterio.transform import from_origin

warnings.filterwarnings("ignore", category=UserWarning)
Image.MAX_IMAGE_PIXELS = None

# --- Configuration ---
ZIP_FOLDER = "/mnt/Gabriel/Ortofoto"
SHAPE_FILE = f"{ZIP_FOLDER}/SPT_2023/F_A_SPT_2023.shp"
OUTPUT_DIR = "/mnt/Gabriel/Ortofoto/SPTDataset256"
PATCH_SIZE = 256
OVERLAP_FACTOR = 0.5
PATCH_LIMIT = 300  # Limit per SPT folder.
SAVE_AS_PNG = True
EXCLUDE_NODATA_PATCHES = True
NODATA = 0

# Exclusion filters (adjust as needed)
EXCLUSION_CHARS = set()
EXCLUDED_SUBSTRINGS = []

# Cache patch counts to avoid repeated disk calls.
patch_counts = {}

# --- Helper Functions ---

def get_cached_folder_patch_count(folder):
    """Return the number of patch files in the given folder, using our cache."""
    if folder in patch_counts:
        return patch_counts[folder]
    try:
        count = len([f for f in os.listdir(folder)
                     if f.startswith("patch_") and (f.endswith(".png") or f.endswith(".tif"))])
    except FileNotFoundError:
        count = 0
    patch_counts[folder] = count
    return count

def update_patch_count(folder, count):
    patch_counts[folder] = patch_counts.get(folder, 0) + count

def normalize_patch(patch, band_mins, band_maxs):
    """Normalize patch pixel values using per-band min/max and clip to 0-255."""
    band_mins = np.array(band_mins)[:, None, None]
    band_maxs = np.array(band_maxs)[:, None, None]
    diff = band_maxs - band_mins
    diff[diff == 0] = 1  # Avoid division by zero
    norm = ((patch - band_mins) / diff * 255).clip(0, 255).astype(np.uint8)
    return norm

def make_patch_coords(img_h, img_w, patch_size, overlap):
    """Return a list of (r, c) coordinates for the top-left corner of each patch."""
    stride = max(1, int(patch_size * (1 - overlap)))
    return [(r, c) for r in range(0, img_h - patch_size + 1, stride)
                   for c in range(0, img_w - patch_size + 1, stride)]

def save_patch(patch, poly_idx, row, col, out_dir, affine=None, raster=None):
    """Save the patch as PNG or GeoTIFF."""
    ext = "png" if SAVE_AS_PNG else "tif"
    fname = f"patch_{poly_idx}_{row}_{col}.{ext}"
    fpath = os.path.join(out_dir, fname)
    try:
        if SAVE_AS_PNG:
            if patch.shape[0] < 3:
                return 0
            rgb = np.transpose(patch[:3, :, :], (1, 2, 0))
            Image.fromarray(rgb).save(fpath)
        else:
            trans = rasterio.windows.transform(Window(col, row, PATCH_SIZE, PATCH_SIZE), affine)
            with rasterio.open(
                fpath,
                "w",
                driver="GTiff",
                height=patch.shape[1],
                width=patch.shape[2],
                count=patch.shape[0],
                dtype=patch.dtype,
                crs=raster.crs,
                transform=trans,
            ) as dst:
                dst.write(patch)
    except Exception as e:
        print(f"[ERROR] Saving patch '{fname}': {e}")
        return 0
    return 1


def is_patch_inside(integral, r, c, patch_size):
    r1, c1 = r, c
    r2, c2 = r + patch_size - 1, c + patch_size - 1
    total = int(integral[r2, c2])
    if r1 > 0:
        total -= int(integral[r1 - 1, c2])
    if c1 > 0:
        total -= int(integral[r2, c1 - 1])
    if r1 > 0 and c1 > 0:
        total += int(integral[r1 - 1, c1 - 1])
    return total == patch_size * patch_size


def generate_patches_from_array(img_array, affine, polygon_geom, out_dir, poly_idx, simulate=False):
    """
    Generate patches from img_array that fall within polygon_geom.
    If simulate=True, only count the patches without writing files.
    """
    patches_created = 0
    img_h, img_w = img_array.shape[1:3]

    # Compute per-band min and max for normalization.
    if SAVE_AS_PNG:
        band_mins, band_maxs = [], []
        for i in range(img_array.shape[0]):
            band = img_array[i]
            valid_pixels = band[band != NODATA]
            if valid_pixels.size == 0:
                print(f"[WARN] Polygon {poly_idx}: No valid data in band {i}.")
                raise ValueError(f"No valid data in band {i}")
            band_mins.append(valid_pixels.min())
            band_maxs.append(valid_pixels.max())

    try:
        mask_img = rasterio.features.geometry_mask(
            [polygon_geom],
            out_shape=(img_h, img_w),
            transform=affine,
            invert=True,
        )
    except Exception as e:
        print(f"[ERROR] Creating geometry mask for polygon {poly_idx}: {e}")
        return patches_created

    # Compute the integral image (using uint64 to avoid overflow)
    mask_int = mask_img.astype(np.uint64).cumsum(axis=0).cumsum(axis=1)
    coords = make_patch_coords(img_h, img_w, PATCH_SIZE, OVERLAP_FACTOR)
    pbar = tqdm(coords, desc=f"Poly {poly_idx} | Patches: {patches_created}", leave=False)
    for r, c in pbar:
        if get_cached_folder_patch_count(out_dir) + patches_created >= PATCH_LIMIT:
            print(f"[INFO] Subfolder {out_dir} reached patch limit ({PATCH_LIMIT}). Skipping further patches.")
            break

        if not is_patch_inside(mask_int, r, c, PATCH_SIZE):
            continue

        patch = img_array[:, r:r+PATCH_SIZE, c:c+PATCH_SIZE]
        # Skip if any band's range is zero (i.e. region is uniform)
        if np.any(np.ptp(patch, axis=(1, 2)) == 0):
            continue
        if EXCLUDE_NODATA_PATCHES and np.any(patch == NODATA):
            continue

        if simulate:
            patches_created += 1
        else:
            final_patch = normalize_patch(patch, band_mins, band_maxs) if SAVE_AS_PNG else patch
            saved = save_patch(final_patch, poly_idx, r, c, out_dir, affine)
            if saved:
                patches_created += saved
                pbar.set_description(f"Poly {poly_idx} | Patches: {patches_created}")

    return patches_created

def compute_image_bbox(world_params, img_w, img_h):
    """
    Compute the image bounding box from world file parameters.
    Adjust based on the sign of the y-scale (p_y).
    """
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    east = west + p_x * img_w
    if p_y < 0:
        north = c_y - p_y / 2
        south = north + p_y * img_h
    else:
        south = c_y - p_y / 2
        north = south + p_y * img_h
    return box(west, south, east, north)

def extract_zip_info(zip_path, target_crs):
    """Extract image information and compute its bounding box from a zip file."""
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            files = zf.namelist()
            jpeg_file = next((f for f in files if f.lower().endswith((".jpg", ".jpeg"))), None)
            world_file = next((f for f in files if f.lower().endswith(".jgw")), None)
            if not jpeg_file or not world_file:
                raise ValueError(f"Zip file {zip_path} missing JPEG or world file.")
            with zf.open(world_file) as f:
                lines = f.read().decode("utf-8").splitlines()
            if len(lines) < 6:
                raise ValueError(f"Invalid world file in {zip_path}.")
            p_x, _, _, p_y, c_x, c_y = tuple(map(float, [line.strip() for line in lines[:6]]))
            world_params = (p_x, p_y, c_x, c_y)
            with zf.open(jpeg_file) as f:
                with Image.open(f) as img:
                    img_w, img_h = img.size
            bbox = compute_image_bbox(world_params, img_w, img_h)
            bbox = gpd.GeoSeries([bbox], crs=target_crs).iloc[0]
            return {"zip_path": zip_path, "jpeg_file": jpeg_file,
                    "world_params": world_params, "bbox": bbox}
    except Exception as e:
        print(f"[ERROR] Extracting zip info from {zip_path}: {e}")
        raise

def get_affine_from_world(world_params):
    """Compute an affine transform from the world file parameters."""
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2 if p_y < 0 else c_y + p_y / 2
    return from_origin(west, north, p_x, -abs(p_y))

def load_jpeg_from_zip(zip_info):
    """Load the JPEG image from a zip file and return it as a NumPy array."""
    try:
        with zipfile.ZipFile(zip_info["zip_path"], "r") as zf:
            with zf.open(zip_info["jpeg_file"]) as f:
                img = Image.open(f).convert("RGB")
                return np.array(img)
    except Exception as e:
        print(f"[ERROR] Loading JPEG from {zip_info['zip_path']}: {e}")
        raise

def process_zip_mode(target_crs, gdf):
    """Process polygons that pass all filters and extract patches from intersecting zips."""
    # --- Preload zip file information ---
    zip_infos = []
    for fname in os.listdir(ZIP_FOLDER):
        if fname.lower().endswith(".zip"):
            zip_path = os.path.join(ZIP_FOLDER, fname)
            try:
                info = extract_zip_info(zip_path, target_crs)
                zip_infos.append(info)
            except Exception as e:
                print(f"[WARN] Skipping zip {fname} due to error: {e}")
                continue

    # --- Spatial Pre-filter: Only process polygons that intersect any zip file bbox ---
    zip_bboxes = [zi["bbox"] for zi in zip_infos if "bbox" in zi]
    if zip_bboxes:
        union_bbox = zip_bboxes[0]
        for bbox in zip_bboxes[1:]:
            union_bbox = union_bbox.union(bbox)
        filtered_gdf = gdf[gdf.intersects(union_bbox)]
        print(f"[INFO] Processing {len(filtered_gdf)} out of {len(gdf)} polygons after spatial filtering.")
    else:
        filtered_gdf = gdf

    total = 0
    for poly_idx, poly in enumerate(filtered_gdf.itertuples(), start=1):
        spt_value = getattr(poly, "SPT", None)
        if spt_value is None or (isinstance(spt_value, str) and spt_value.strip() == ""):
            print(f"[INFO] Polygon {poly_idx} rejected: SPT value is empty or missing.")
            continue
        if (any(ch in spt_value for ch in EXCLUSION_CHARS) or 
            any(substr in spt_value for substr in EXCLUDED_SUBSTRINGS)):
            print(f"[INFO] Polygon {poly_idx} rejected: SPT value '{spt_value}' hit exclusion filter.")
            continue
        if not poly.geometry or poly.geometry.is_empty:
            print(f"[INFO] Polygon {poly_idx} rejected: Geometry is empty or invalid.")
            continue

        poly_geom = poly.geometry
        relevant_zips = [zi for zi in zip_infos if zi["bbox"].intersects(poly_geom)]
        if not relevant_zips:
            print(f"[INFO] Polygon {poly_idx} rejected: No intersecting zip files for SPT '{spt_value}'.")
            continue

        # --- Quick Geometric Check ---
        # Instead of a full simulation, use the intersection area.
        potential = False
        for zinfo in relevant_zips:
            world_params = zinfo["world_params"]
            pixel_area = abs(world_params[0] * world_params[1])
            patch_area_map = PATCH_SIZE**2 * pixel_area
            if poly_geom.intersection(zinfo["bbox"]).area >= patch_area_map:
                potential = True
                break
        if not potential:
            print(f"[INFO] Polygon {poly_idx} for SPT '{spt_value}' has too small an intersection area. Skipping folder creation.")
            continue

        # --- Actual Patch Generation ---
        spt_folder = os.path.join(OUTPUT_DIR, str(spt_value))
        if not os.path.exists(spt_folder):
            os.makedirs(spt_folder, exist_ok=True)
            print(f"[INFO] Created folder for SPT '{spt_value}' at {spt_folder}")
            patch_counts[spt_folder] = 0

        for zinfo in relevant_zips:
            try:
                img_arr = load_jpeg_from_zip(zinfo)
                affine = get_affine_from_world(zinfo["world_params"])
                standardized_img = np.transpose(img_arr, (2, 0, 1))
                patches = generate_patches_from_array(standardized_img, affine, poly_geom, spt_folder, poly_idx, simulate=False)
                if patches > 0:
                    print(f"[INFO] Polygon {poly_idx} for SPT '{spt_value}' produced {patches} patches.")
                update_patch_count(spt_folder, patches)
                total += patches
            except Exception as e:
                print(f"[ERROR] Processing zip {zinfo['zip_path']} for polygon {poly_idx}: {e}")
                continue

    print(f"[INFO] Total patches produced: {total}")

def cleanup_empty_folders(base_folder):
    """Remove any empty folders within base_folder."""
    for folder in os.listdir(base_folder):
        folder_path = os.path.join(base_folder, folder)
        if os.path.isdir(folder_path) and not os.listdir(folder_path):
            os.rmdir(folder_path)
            print(f"[INFO] Removed empty folder: {folder_path}")

def main():
    try:
        start_time = time.time()
        print(f"[INFO] Loading shapefile {SHAPE_FILE}...")
        gdf = gpd.read_file(SHAPE_FILE)
        target_crs = gdf.crs
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        process_zip_mode(target_crs, gdf)
        cleanup_empty_folders(OUTPUT_DIR)
        print(f"[INFO] Processing completed in {time.time() - start_time:.2f} seconds.")
    except Exception as err:
        print(f"[ERROR] in main: {err}")

if __name__ == "__main__":
    main()
