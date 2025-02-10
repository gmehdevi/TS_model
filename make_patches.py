#!/usr/bin/env python3
import os, re, zipfile, operator, warnings
import rasterio
from rasterio.windows import Window
from rasterio.mask import mask
import geopandas as gpd
import numpy as np
from shapely.geometry import box
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
from rasterio.transform import from_origin

warnings.filterwarnings("ignore", category=UserWarning)
Image.MAX_IMAGE_PIXELS = None  # Disable decompression protection

ZIP_FOLDER = "/mnt/Gabriel/Ortofoto/"  #"" or None for raster mode.
RASTER_FILE = "/mnt/Gabriel/Ortofoto/merged.tiff"
SAVE_AS_PNG = True
GLOBAL_PATCH_LIMIT = 3000

SHAPE_FILE = "./SPT_2023/F_A_SPT_2023.shp"
GEOJSON_FILE = f"{SHAPE_FILE.removesuffix('.shp')}.geojson"
OUTPUT_DIR = "/mnt/Gabriel/Ortofoto/SmrkZtepilyOnly128"

PATCH_SIZE = 128
OVERLAP_FACTOR = 0.5
EXCLUDE_NODATA_PATCHES = True
EXCLUDE_ALL_POLYGONS = False
NODATA = 0

PROPERTY_FILTER = [("SPT", "==", "C1")]


def create_geojson(shape_file, geojson_file):
    if not os.path.exists(geojson_file):
        gpd.read_file(shape_file).to_file(geojson_file, driver='GeoJSON')

def try_convert(value):
    for cast in (int, float):
        try:
            return cast(value)
        except (ValueError, TypeError):
            continue
    return value

def filter_polygons(gdf, filters):
    # Filters DataFrame using PROPERTY_FILTER.
    df = gdf.copy()
    if EXCLUDE_ALL_POLYGONS:
        return df
    for field, op, crit in filters:
        if field not in df.columns:
            continue
        if op == "like":
            df = df[df[field].astype(str).str.contains(str(crit))]
        elif op == "not like":
            df = df[~df[field].astype(str).str.contains(str(crit))]
        else:
            df[f"{field}_num"] = df[field].apply(lambda v: try_convert(v))
            df = df[df[f"{field}_num"].apply(lambda x: {"<": operator.lt, ">": operator.gt,
                                                         "<=": operator.le, ">=": operator.ge,
                                                         "==": operator.eq, "!=": operator.ne}[op](x, try_convert(crit)))]
            df.drop(columns=[f"{field}_num"], inplace=True)
    return df

def compute_band_stats(src):
    mins, maxs = [], []
    for band in src.indexes:
        samples = []
        for _, win in src.block_windows(band):
            try:
                arr = src.read(band, window=win)
            except Exception:
                continue
            nd = src.nodata if src.nodata is not None else NODATA
            arr = arr[arr != nd]
            if arr.size:
                samples.append(arr)
        if not samples:
            raise ValueError(f"No valid data for band {band}")
        samples = np.concatenate(samples)
        mins.append(samples.min())
        maxs.append(samples.max())
    return mins, maxs

def normalize_patch(patch, band_mins, band_maxs):
    norm = np.empty_like(patch, dtype=np.uint8)
    for b in range(patch.shape[0]):
        norm[b] = ((patch[b] - band_mins[b]) / (band_maxs[b] - band_mins[b]) * 255).astype(np.uint8) if (band_maxs[b] - band_mins[b]) else np.zeros_like(patch[b], dtype=np.uint8)
    return norm

def get_patch_coords(img_h, img_w, patch_size, overlap):
    stride = max(1, int(patch_size * (1 - overlap)))
    for r in range(0, img_h - patch_size + 1, stride):
        for c in range(0, img_w - patch_size + 1, stride):
            yield r, c

def save_patch_file(patch, poly_props, poly_idx, row, col, out_dir, raster, affine):
    ext = "png" if SAVE_AS_PNG else "tif"
    fname = f"patch_{poly_idx}_{row}_{col}.{ext}"
    fpath = os.path.join(out_dir, fname)
    if SAVE_AS_PNG:
        if patch.shape[0] < 3:
            return 0
        rgb = np.transpose(patch[:3, :, :], (1, 2, 0))
        Image.fromarray(rgb).save(fpath)
    else:
        trans = rasterio.windows.transform(Window(col, row, PATCH_SIZE, PATCH_SIZE), affine)
        with rasterio.open(fpath, 'w', driver='GTiff', height=patch.shape[1],
                           width=patch.shape[2], count=patch.shape[0],
                           dtype=patch.dtype, crs=raster.crs, transform=trans) as dst:
            dst.write(patch)
    return 1

def generate_patches_from_array(img_array, affine, polygon_geom, out_dir, poly_props, poly_idx, band_mins, band_maxs, nodata, limit, preview=False):
    # img_array: shape (bands, height, width)
    patches_created = 0
    img_h, img_w = img_array.shape[1:3]
    mask_img = rasterio.features.geometry_mask([polygon_geom], out_shape=(img_h, img_w), transform=affine, invert=True)
    stride = max(1, int(PATCH_SIZE * (1 - OVERLAP_FACTOR)))
    total_candidates = (((img_h - PATCH_SIZE) // stride) + 1) * (((img_w - PATCH_SIZE) // stride) + 1)
    tqdm.write(f"Poly {poly_idx}: image {img_h}x{img_w}, candidates: {total_candidates}")
    for r, c in tqdm(get_patch_coords(img_h, img_w, PATCH_SIZE, OVERLAP_FACTOR), total=total_candidates, desc=f"Poly {poly_idx}", leave=False):
        if patches_created >= limit:
            break
        if not np.all(mask_img[r:r+PATCH_SIZE, c:c+PATCH_SIZE]):
            continue
        patch = img_array[:, r:r+PATCH_SIZE, c:c+PATCH_SIZE]
        if all(np.all(band == band[0, 0]) for band in patch):
            continue
        if EXCLUDE_NODATA_PATCHES and np.any(patch == NODATA):
            continue
        final_patch = normalize_patch(patch, band_mins, band_maxs) if SAVE_AS_PNG else patch
        patches_created += save_patch_file(final_patch, poly_props, poly_idx, r, c, out_dir, None, affine)
        if preview and SAVE_AS_PNG:
            plt.imshow(np.transpose(final_patch[:3, :, :], (1, 2, 0)))
            plt.title(f"Preview poly {poly_idx}")
            plt.axis('off')
            plt.show()
            preview = False
    return patches_created

def process_raster_mode(polys):
    with rasterio.open(RASTER_FILE) as src:
        valid_polys = polys[polys.geometry.intersects(box(*src.bounds))]
        if valid_polys.empty:
            return
        band_mins, band_maxs = compute_band_stats(src) if SAVE_AS_PNG else (None, None)
        total = 0
        for poly_idx, poly in tqdm(valid_polys.iterrows(), total=len(valid_polys), desc="Raster Polys"):
            try:
                img_arr, affine = mask(src, [poly.geometry], crop=True)
            except Exception:
                continue
            nd_val = NODATA
            remaining = GLOBAL_PATCH_LIMIT - total
            patches = generate_patches_from_array(img_arr, affine, poly.geometry, OUTPUT_DIR, poly.to_dict(), poly_idx, band_mins, band_maxs, nd_val, limit=remaining)
            total += patches
            if total >= GLOBAL_PATCH_LIMIT:
                break

def process_zip_mode(target_crs, polys):
    zip_infos = []
    for fname in os.listdir(ZIP_FOLDER):
        if fname.lower().endswith('.zip'):
            try:
                info = extract_zip_info(os.path.join(ZIP_FOLDER, fname), target_crs)
                zip_infos.append(info)
            except Exception:
                continue
    if SAVE_AS_PNG and zip_infos:
        try:
            sample_img = load_jpeg_from_zip(zip_infos[0])
            sample_img = np.transpose(sample_img, (2, 0, 1))
            band_mins = sample_img.min(axis=(1,2)).tolist()
            band_maxs = sample_img.max(axis=(1,2)).tolist()
        except Exception:
            band_mins = band_maxs = None
    else:
        band_mins = band_maxs = None
    total = 0
    for poly_idx, poly in tqdm(polys.iterrows(), total=len(polys), desc="Zip Polys"):
        poly_geom = gpd.GeoSeries([poly.geometry], crs=target_crs).iloc[0]
        relevant_zips = [zi for zi in zip_infos if zi['bbox'].intersects(poly_geom)]
        if not relevant_zips:
            continue
        for zinfo in relevant_zips:
            img_arr = load_jpeg_from_zip(zinfo)
            affine = get_affine_from_world(zinfo['world_params'], img_arr.shape[1], img_arr.shape[0])
            standardized_img = np.transpose(img_arr, (2, 0, 1))
            remaining = GLOBAL_PATCH_LIMIT - total
            patches = generate_patches_from_array(standardized_img, affine, poly_geom, OUTPUT_DIR, poly.to_dict(), poly_idx, band_mins, band_maxs, nodata=None, limit=remaining)
            total += patches
            if total >= GLOBAL_PATCH_LIMIT:
                break
        if total >= GLOBAL_PATCH_LIMIT:
            break

def extract_zip_info(zip_path, target_crs):
    with zipfile.ZipFile(zip_path, 'r') as zf:
        files = zf.namelist()
        jpeg_file = next((f for f in files if f.lower().endswith(('.jpg', '.jpeg'))), None)
        world_file = next((f for f in files if f.lower().endswith('.jgw')), None)
        if not jpeg_file or not world_file:
            raise ValueError(f"Zip file {zip_path} missing JPEG or world file.")
        with zf.open(world_file) as f:
            lines = f.read().decode('utf-8').splitlines()
        if len(lines) < 6:
            raise ValueError(f"Invalid world file in {zip_path}.")
        # pixel widht, pixel height, coordinate x, coordinate y
        p_x, _, _, p_y, c_x, c_y = tuple(map(float, [lines[i].strip() for i in range(6)]))
        west = c_x - p_x / 2
        north = c_y - p_y / 2
        east = west + p_x * Image.open(zipfile.ZipFile(zip_path, 'r').open(jpeg_file)).size[0]
        south = north + p_y * Image.open(zipfile.ZipFile(zip_path, 'r').open(jpeg_file)).size[1]
        bbox = box(west, south, east, north)
        bbox = gpd.GeoSeries([bbox], crs=target_crs).iloc[0]
        return {'zip_path': zip_path, 'jpeg_file': jpeg_file, 'world_params': (p_x, p_y, c_x, c_y), 'bbox': bbox}

def get_affine_from_world(world_params, img_w, img_h):
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2
    return from_origin(west, north, p_x, -p_y)

def compute_image_bbox(world_params, img_w, img_h):
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x / 2
    north = c_y - p_y / 2
    east = west + p_x * img_w
    south = north + p_y * img_h
    return box(west, south, east, north)

def load_jpeg_from_zip(zip_info):
    with zipfile.ZipFile(zip_info['zip_path'], 'r') as zf:
        with zf.open(zip_info['jpeg_file']) as f:
            img = Image.open(f).convert('RGB')
            return np.array(img)

def main():
    try:
        create_geojson(SHAPE_FILE, GEOJSON_FILE)
        gdf = gpd.read_file(GEOJSON_FILE)
        target_crs = gdf.crs
        filtered_polys = filter_polygons(gdf, PROPERTY_FILTER)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        if ZIP_FOLDER:
            process_zip_mode(target_crs, filtered_polys)
        else:
            process_raster_mode(filtered_polys)
    except Exception as err:
        print(f"Error: {err}")

if __name__ == '__main__':
    main()
