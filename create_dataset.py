#!/usr/bin/env python3.10
import os
import zipfile
import warnings
import math

import rasterio
from rasterio.windows import Window
from rasterio.mask import mask
import rasterio.features
import geopandas as gpd
import numpy as np
from shapely.geometry import box
from PIL import Image
from tqdm import tqdm
from rasterio.transform import from_origin

warnings.filterwarnings("ignore", category=UserWarning)
Image.MAX_IMAGE_PIXELS = None

# Configuration
ZIP_FOLDER = "/mnt/Gabriel/Ortofoto"
SHAPE_FILE = f"{ZIP_FOLDER}/SPT_2023/F_A_SPT_2023.shp"
OUTPUT_DIR = "/mnt/Gabriel/Ortofoto/SPTDataset256"
PATCH_SIZE = 256
OVERLAP_FACTOR = 0.5

PATCH_LIMIT = 100
SAVE_AS_PNG = True
EXCLUDE_NODATA_PATCHES = True
NODATA = 0

def folder_patch_count(folder):
    """Return the number of patch files in the given folder."""
    return len([
        f for f in os.listdir(folder)
        if f.startswith("patch_") and (f.endswith(".png") or f.endswith(".tif"))
    ])

def normalize_patch(patch, band_mins, band_maxs):
    band_mins = np.array(band_mins)[:, None, None]
    band_maxs = np.array(band_maxs)[:, None, None]
    diff = band_maxs - band_mins
    diff[diff == 0] = 1  # Avoid division by zero
    norm = ((patch - band_mins) / diff * 255).clip(0, 255).astype(np.uint8)
    return norm

def make_patch_coords(img_h, img_w, patch_size, overlap):
    stride = max(1, int(patch_size * (1 - overlap)))
    for r in range(0, img_h - patch_size + 1, stride):
        for c in range(0, img_w - patch_size + 1, stride):
            yield r, c

def save_patch(patch, poly_idx, row, col, out_dir, affine=None, raster=None):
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
        print(f"Error saving patch {fname}: {e}")
        return 0
    return 1

def generate_patches_from_array(img_array, affine, polygon_geom, out_dir, poly_idx):
    patches_created = 0
    img_h, img_w = img_array.shape[1:3]

    # For PNG saving, compute per-band min and max values
    if SAVE_AS_PNG:
        band_mins, band_maxs = [], []
        for i in range(img_array.shape[0]):
            band = img_array[i]
            valid_pixels = band[band != NODATA]
            if valid_pixels.size == 0:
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
        print(f"Error creating geometry mask for polygon {poly_idx}: {e}")
        return patches_created

    pbar = tqdm(make_patch_coords(img_h, img_w, PATCH_SIZE, OVERLAP_FACTOR),
                desc=f"Poly {poly_idx} | Patches: {patches_created}", leave=False)
    for r, c in pbar:
        # Check if the subfolder has already reached the patch limit.
        if folder_patch_count(out_dir) >= PATCH_LIMIT:
            print(f"Subfolder {out_dir} reached patch limit ({PATCH_LIMIT}). Skipping further patches.")
            break
        
        try:
            # Only take patches fully inside the polygon
            if not np.all(mask_img[r:r+PATCH_SIZE, c:c+PATCH_SIZE]):
                continue

            patch = img_array[:, r:r+PATCH_SIZE, c:c+PATCH_SIZE]
            if any(np.all(band == band[0, 0]) for band in patch):
                continue
            if EXCLUDE_NODATA_PATCHES and np.any(patch == NODATA):
                continue

            final_patch = normalize_patch(patch, band_mins, band_maxs) if SAVE_AS_PNG else patch
            saved = save_patch(final_patch, poly_idx, r, c, out_dir, affine)
            if saved:
                patches_created += saved
                pbar.set_description(f"Poly {poly_idx} | Patches: {patches_created}")
        except Exception as e:
            print(f"Error processing patch at ({r},{c}) for polygon {poly_idx}: {e}")
            continue

    return patches_created

def compute_image_bbox(world_params, img_w, img_h):
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2
    east = west + p_x * img_w
    south = north + p_y * img_h
    return box(west, south, east, north)

def extract_zip_info(zip_path, target_crs):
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
            return {"zip_path": zip_path, "jpeg_file": jpeg_file, "world_params": world_params, "bbox": bbox}
    except Exception as e:
        print(f"Error extracting zip info from {zip_path}: {e}")
        raise

def get_affine_from_world(world_params):
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2
    return from_origin(west, north, p_x, -p_y)

def load_jpeg_from_zip(zip_info):
    try:
        with zipfile.ZipFile(zip_info["zip_path"], "r") as zf:
            with zf.open(zip_info["jpeg_file"]) as f:
                img = Image.open(f).convert("RGB")
                return np.array(img)
    except Exception as e:
        print(f"Error loading JPEG from {zip_info['zip_path']}: {e}")
        raise

def process_zip_mode(target_crs, polygons):
    # Preload zip file information
    zip_infos = []
    for fname in os.listdir(ZIP_FOLDER):
        if fname.lower().endswith(".zip"):
            zip_path = os.path.join(ZIP_FOLDER, fname)
            try:
                info = extract_zip_info(zip_path, target_crs)
                zip_infos.append(info)
            except Exception as e:
                print(f"Skipping zip {fname} due to error: {e}")
                continue

    total = 0
    # Iterate through each polygon in the shapefile
    for poly_idx, poly in enumerate(polygons.itertuples(), start=1):
        # Only process if the SPT field is valid (non-null, non-empty)
        spt_value = getattr(poly, "SPT", None)
        if spt_value is None or (isinstance(spt_value, str) and spt_value.strip() == ""):
            continue

        # Create a subfolder for this SPT value.
        spt_folder = os.path.join(OUTPUT_DIR, str(spt_value))
        os.makedirs(spt_folder, exist_ok=True)

        # Skip this polygon if the subfolder already reached the patch limit.
        if folder_patch_count(spt_folder) >= PATCH_LIMIT:
            print(f"Subfolder {spt_folder} already reached patch limit ({PATCH_LIMIT}). Skipping polygon {poly_idx}.")
            continue

        if not poly.geometry or poly.geometry.is_empty:
            print(f"Skipping empty or invalid geometry for polygon {poly_idx}")
            continue

        poly_geom = poly.geometry
        # Find zip files whose image bounding boxes intersect the polygon
        relevant_zips = [zi for zi in zip_infos if zi["bbox"].intersects(poly_geom)]
        if not relevant_zips:
            continue

        for zinfo in relevant_zips:
            try:
                img_arr = load_jpeg_from_zip(zinfo)
                affine = get_affine_from_world(zinfo["world_params"])
                # Rearrange image to (channels, height, width)
                standardized_img = np.transpose(img_arr, (2, 0, 1))
                patches = generate_patches_from_array(standardized_img, affine, poly_geom, spt_folder, poly_idx)
                total += patches
                if total >= PATCH_LIMIT:
                    print(f"{PATCH_LIMIT} patches reached overall.")
                    return
            except Exception as e:
                print(f"Error processing zip {zinfo['zip_path']} for polygon {poly_idx}: {e}")
                continue

def main():
    try:
        print(f"Loading shapefile {SHAPE_FILE}...")
        gdf = gpd.read_file(SHAPE_FILE)
        target_crs = gdf.crs
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        process_zip_mode(target_crs, gdf)
    except Exception as err:
        print(f"Error in main: {err}")

if __name__ == "__main__":
    main()
