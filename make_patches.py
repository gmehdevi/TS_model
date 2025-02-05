#!/usr/bin/env python3
import os
import re
import operator
import warnings

import rasterio
from rasterio.windows import Window
from rasterio.mask import mask
import geopandas as gpd
import numpy as np
from shapely.geometry import box
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

NODATA = 0
SAVE_AS_PNG = True
PATCH_LIMIT = 50

SHAPE_PATH = "./SPT_2023/F_A_SPT_2023.shp"
GEOJSON_PATH = f"{SHAPE_PATH.removesuffix('.shp')}.geojson"
RASTER_PATH = "/mnt/Gabriel/Ortofoto/merged.tiff"
OUTPUT_DIR = "/mnt/Gabriel/Ortofoto/new_patches_tiff"

PATCH_SIZE = 128
OVERLAP_FACTOR = 0.5

EXCLUDE_NODATA_PATCHES = True
EXCLUDE_ALL_POLYGONS = False

PROPERTY_FILTER = [
    ("SPT", "==", "C1")
]

def create_geojson_from_shape(shape_path, geojson_path):
    if os.path.exists(geojson_path):
        print(f"GeoJSON '{geojson_path}' already exists.")
        return
    print(f"Converting shapefile '{shape_path}' to GeoJSON '{geojson_path}'...")
    gpd.read_file(shape_path).to_file(geojson_path, driver='GeoJSON')
    print("Conversion complete.")

def load_data(raster_path, geojson_path):
    print(f"Loading raster from '{raster_path}'...")
    raster = rasterio.open(raster_path)
    print(f"Loading GeoJSON from '{geojson_path}'...")
    geojson = gpd.read_file(geojson_path)
    return raster, geojson

def try_convert(value):
    for cast in (int, float):
        try:
            return cast(value)
        except (ValueError, TypeError):
            continue
    return value

def filter_polygons(geojson, filters):
    df = geojson.copy()
    if EXCLUDE_ALL_POLYGONS:
        print("Processing all polygons.")
        return df
    ops = {'<': operator.lt, '>': operator.gt, '<=': operator.le,
           '>=': operator.ge, '==': operator.eq, '!=': operator.ne}
    for cond in filters:
        prop, op, value = cond
        op_func = ops[op]
        if prop not in df.columns:
            print(f"Property '{prop}' not found.")
            continue
        df[f"{prop}_conv"] = df[prop].apply(try_convert)
        value_conv = try_convert(value)
        df = df[df[f"{prop}_conv"].apply(lambda x: op_func(x, value_conv))]
        df = df.drop(columns=[f"{prop}_conv"])
    print(f"{len(df)} polygons remain after filtering.")
    return df

# Reuse method drom DCGAN project
def compute_min_max(raster):
    band_mins, band_maxs = [], []
    print("Computing global min/max for each band...")
    for b in raster.indexes:
        data = []
        for _, window in raster.block_windows(b):
            try:
                arr = raster.read(b, window=window)
            except Exception:
                continue
            nodata = raster.nodata if raster.nodata is not None else NODATA
            arr = arr[arr != nodata]
            if arr.size:
                data.append(arr)
        if not data:
            raise ValueError(f"No valid data for band {b}")
        data = np.concatenate(data)
        band_mins.append(data.min())
        band_maxs.append(data.max())
    print(f"Global band stats: mins={band_mins}, maxs={band_maxs}")
    return band_mins, band_maxs

def normalize_patch_png(patch, band_mins, band_maxs):
    norm = np.empty_like(patch, dtype=np.uint8)
    for i in range(patch.shape[0]):
        bmin, bmax = band_mins[i], band_maxs[i]
        if bmax - bmin:
            norm[i] = ((patch[i] - bmin) / (bmax - bmin) * 255).astype(np.uint8)
        else:
            norm[i] = np.zeros_like(patch[i], dtype=np.uint8)
    return norm

# Generate coordinates for patches
# Future patch stacking to implement here
def get_patch_coordinates(height, width, patch_size, overlap_factor):
    stride = max(1, int(patch_size * (1 - overlap_factor)))
    for i in range(0, height - patch_size + 1, stride):
        for j in range(0, width - patch_size + 1, stride):
            yield i, j

def get_property_filter_str(props, filters):
    # For more clarity in the filter used
    # ops = {'<': 'lt', '>': 'gt', '<=': 'le', '>=': 'ge', '==': 'eq', '!=': 'ne'} ops[op]
    parts = []
    for prop, op, value in filters:
        val = str(props.get(prop, value))
        parts.append(f"{prop}{val}")
    name = "_".join(parts)
    return re.sub(r'\W+', '_', name)

def save_patch(patch, idx, i, j, out_dir, raster, out_transform):
    ext = "png" if SAVE_AS_PNG else "tif"
    filename = f"patch_{idx}_{i}_{j}.{ext}"
    filepath = os.path.join(out_dir, filename)
    if SAVE_AS_PNG:
        if patch.shape[0] < 3:
            print(f"WARNING: Skipping patch at ({i},{j}): less than 3 bands.")
            return 0
        img_arr = np.transpose(patch[:3, :, :], (1, 2, 0))
        Image.fromarray(img_arr).save(filepath)
    else:
        window_transform = rasterio.windows.transform(Window(j, i, PATCH_SIZE, PATCH_SIZE), out_transform)
        with rasterio.open(filepath, 'w', driver='GTiff', height=patch.shape[1],
                           width=patch.shape[2], count=patch.shape[0],
                           dtype=patch.dtype, crs=raster.crs, transform=window_transform) as dst:
            dst.write(patch)
    return 1

def generate_patches(raster, polygon, out_dir, props, idx, band_mins, band_maxs, preview=False):
    count = 0
    try:
        out_image, out_transform = mask(raster, [polygon], crop=True)
    except Exception as e:
        print(f"ERROR: Masking polygon {idx} failed: {e}")
        return count
    height, width = out_image.shape[1:3]
    mask_arr = rasterio.features.geometry_mask([polygon], out_shape=(height, width),
                                                 transform=out_transform, invert=True)
    stride = max(1, int(PATCH_SIZE * (1 - OVERLAP_FACTOR)))
    total = ((height - PATCH_SIZE) // stride + 1) * ((width - PATCH_SIZE) // stride + 1)
    print(f"Polygon {idx}: image size {height}x{width}, candidate patches: {total}")
    for i, j in tqdm(get_patch_coordinates(height, width, PATCH_SIZE, OVERLAP_FACTOR),
                     total=total, desc=f"Polygon {idx}", leave=False):
        if count >= PATCH_LIMIT:
            print(f"Patch limit {PATCH_LIMIT} reached for polygon {idx}.")
            break
        if not np.all(mask_arr[i:i+PATCH_SIZE, j:j+PATCH_SIZE]):
            continue
        patch = out_image[:, i:i+PATCH_SIZE, j:j+PATCH_SIZE]
        # Skip uniform patches. Problem in raster
        if all(np.all(band == band[0, 0]) for band in patch):
            continue
        if EXCLUDE_NODATA_PATCHES and raster.nodata is not None and np.any(patch == raster.nodata):
            continue
        patch_to_save = normalize_patch_png(patch, band_mins, band_maxs) if SAVE_AS_PNG else patch
        count += save_patch(patch_to_save, props, idx, i, j, out_dir, raster, out_transform)
        if preview and SAVE_AS_PNG:
            plt.imshow(np.transpose(patch_to_save[:3, :, :], (1, 2, 0)))
            plt.title(f"Preview of patch from polygon {idx}")
            plt.axis('off')
            plt.show()
            preview = False
    print(f"Polygon {idx}: {count} patches generated.")
    return count

def main():
    create_geojson_from_shape(SHAPE_PATH, GEOJSON_PATH)
    subfolder_name = re.sub(r'\W+', '_', "_".join(f"{prop}{op}{value}" for prop, op, value in PROPERTY_FILTER))
    out_subdir = os.path.join(OUTPUT_DIR, subfolder_name)
    os.makedirs(out_subdir, exist_ok=True)
    print(f"Output directory: {out_subdir}")

    raster, geojson = load_data(RASTER_PATH, GEOJSON_PATH)
    polys = filter_polygons(geojson, PROPERTY_FILTER)
    polys = polys[polys.geometry.intersects(box(*raster.bounds))]
    print(f"{len(polys)} polygons intersect the raster bounds.")

    if polys.empty:
        print("No polygons to process. Exiting.")
        return
    if SAVE_AS_PNG:
        global_mins, global_maxs = compute_min_max(raster)
    else:
        global_mins = global_maxs = None
    total_patches = 0
    for idx, row in tqdm(polys.iterrows(), total=len(polys), desc="Processing Polygons"):
        print(f"Processing polygon {idx}")
        patches = generate_patches(raster, row.geometry, out_subdir, row.to_dict(), idx,
                                   global_mins, global_maxs, preview=(idx == polys.index[0]))
        total_patches += patches
        print(f"Total patches so far: {total_patches}")
        if total_patches >= PATCH_LIMIT:
            print("Global patch limit reached. Stopping further processing.")
            break
    print(f"Processing complete. Total patches created: {total_patches}")
    raster.close()

if __name__ == '__main__':
    main()
