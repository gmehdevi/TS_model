#!/usr/bin/env python3.10
import os
import time
import zipfile
import warnings
import gc  # For explicit garbage collection
from collections import OrderedDict
import concurrent.futures

import numpy as np
import rasterio
from rasterio.windows import Window
import rasterio.features
import geopandas as gpd
from shapely.geometry import box
from shapely.prepared import prep
from PIL import Image
from tqdm import tqdm
from rasterio.transform import from_origin, Affine

warnings.filterwarnings("ignore", category=UserWarning)
Image.MAX_IMAGE_PIXELS = None

# --- Configuration ---
TARGET_CRS = "EPSG:5514"  # Krovak 5514
ZIP_FOLDER = "/mnt/Gabriel/Ortofoto/"  # Use folder containing ZIP files
RASTER_FOLDER = None  # Not used when ZIP_FOLDER is provided.
SHAPE_FILE = "/mnt/Gabriel/Ortofoto/SPT_2023/F_A_SPT_2023.shp"
OUTPUT_DIR = "/mnt/Gabriel/Ortofoto/SPTDataset512"
PATCH_SIZE = 512
OVERLAP_FACTOR = 0.5
PATCH_LIMIT = 0
SAVE_AS_PNG = True
NODATA = 0
# Lower the cache size to reduce memory footprint.
MAX_ZIP_CACHE_SIZE = 2
EXCLUSION_CHARS = set()
EXCLUDED_SUBSTRINGS = []

# Global patch count cache.
patch_counts = {}

def get_cached_folder_patch_count(folder):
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

class ZipImageCache:
    """Bounded LRU cache for loaded ZIP images."""
    def __init__(self, max_size=MAX_ZIP_CACHE_SIZE):
        self.cache = OrderedDict()
        self.max_size = max_size

    def get_image(self, zip_path, zip_info):
        if zip_path in self.cache:
            img = self.cache.pop(zip_path)
            self.cache[zip_path] = img  # Mark as recently used.
            return img
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                with zf.open(zip_info["jpeg_file"]) as f:
                    img = Image.open(f).convert("RGB")
                    image = np.array(img)
            self.cache[zip_path] = image
            if len(self.cache) > self.max_size:
                self.cache.popitem(last=False)
            return image
        except Exception as e:
            print(f"[ERROR] Loading JPEG from {zip_path}: {e}")
            raise

class PatchGenerator:
    """Generates patches from an image array given a polygon geometry.
       No normalization is applied.
    """
    def __init__(self, patch_size, overlap, nodata, save_as_png, patch_limit):
        self.patch_size = patch_size
        self.overlap = overlap
        self.nodata = nodata
        self.save_as_png = save_as_png
        self.patch_limit = patch_limit

    def save_patch(self, patch, poly_idx, row, col, out_dir, affine):
        os.makedirs(out_dir, exist_ok=True)
        ext = "png" if self.save_as_png else "tif"
        fname = f"patch_{poly_idx}_{row}_{col}.{ext}"
        fpath = os.path.join(out_dir, fname)
        try:
            if self.save_as_png:
                if patch.shape[0] < 3:
                    return 0
                rgb = np.transpose(patch[:3, :, :], (1, 2, 0))
                Image.fromarray(rgb).save(fpath)
            else:
                trans = rasterio.windows.transform(Window(col, row, self.patch_size, self.patch_size), affine)
                with rasterio.open(
                    fpath,
                    "w",
                    driver="GTiff",
                    height=patch.shape[1],
                    width=patch.shape[2],
                    count=patch.shape[0],
                    dtype=patch.dtype,
                    transform=trans,
                ) as dst:
                    dst.write(patch)
        except Exception as e:
            print(f"[ERROR] Saving patch '{fname}': {e}")
            return 0
        return 1

    def generate_patches_sliding_window(self, img_array, affine, polygon, out_dir, poly_idx, image_id=None):
        patches_created = 0
        img_h, img_w = img_array.shape[1:3]

        # Convert polygon bounds to pixel coordinates.
        inv_affine = ~affine
        (px_min, py_min) = inv_affine * (polygon.bounds[0], polygon.bounds[1])
        (px_max, py_max) = inv_affine * (polygon.bounds[2], polygon.bounds[3])
        row_min = int(np.floor(min(py_min, py_max)))
        row_max = int(np.ceil(max(py_min, py_max)))
        col_min = int(np.floor(min(px_min, px_max)))
        col_max = int(np.ceil(max(px_min, px_max)))
        # Constrain to image bounds.
        row_min = max(0, row_min)
        col_min = max(0, col_min)
        row_max = min(img_h - self.patch_size, row_max)
        col_max = min(img_w - self.patch_size, col_max)

        stride = max(1, int(self.patch_size * (1 - self.overlap)))
        prepared_poly = prep(polygon)

        for r in tqdm(range(row_min, row_max + 1, stride), desc=f"Poly {poly_idx}", leave=False):
            for c in range(col_min, col_max + 1, stride):
                (mx1, my1) = affine * (c, r)
                (mx2, my2) = affine * (c + self.patch_size, r + self.patch_size)
                candidate_box = box(min(mx1, mx2), min(my1, my2), max(mx1, mx2), max(my1, my2))
                if not prepared_poly.contains(candidate_box):
                    continue

                patch = img_array[:, r:r+self.patch_size, c:c+self.patch_size]
                if np.any(np.ptp(patch, axis=(1, 2)) == 0):
                    continue

                saved = self.save_patch(patch, poly_idx, r, c, out_dir, affine)
                patches_created += saved
                if self.patch_limit != 0 and (get_cached_folder_patch_count(out_dir) + patches_created >= self.patch_limit):
                    print(f"[INFO] Folder {out_dir} reached patch limit ({self.patch_limit}).")
                    return patches_created
        # Explicitly free memory used by img_array if possible.
        del img_array
        gc.collect()
        return patches_created

def compute_image_bbox(world_params, img_w, img_h):
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x/2
    east = west + p_x * img_w
    if p_y < 0:
        north = c_y - p_y/2
        south = north + p_y * img_h
    else:
        south = c_y - p_y/2
        north = south + p_y * img_h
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
        print(f"[ERROR] Extracting zip info from {zip_path}: {e}")
        raise

def get_affine_from_world(world_params):
    p_x, p_y, c_x, c_y = world_params
    west = c_x - p_x/2
    north = c_y - p_y/2 if p_y < 0 else c_y + p_y/2
    return from_origin(west, north, p_x, -abs(p_y))

def prefilter_polygons(gdf, infos):
    bboxes = [info["bbox"] for info in infos if "bbox" in info]
    if bboxes:
        union_bbox = bboxes[0]
        for bbox in bboxes[1:]:
            union_bbox = union_bbox.union(bbox)
        return gdf[gdf.intersects(union_bbox)]
    return gdf

def process_polygon(poly_idx, poly, infos, patch_gen, cache):
    """Process a single polygon, generating patches from all intersecting imagery."""
    poly_patches = 0
    spt_value = getattr(poly, "SPT", None)
    if not spt_value or (isinstance(spt_value, str) and not spt_value.strip()):
        print(f"[INFO] Polygon {poly_idx} rejected: Empty SPT value.")
        return 0
    if any(ch in spt_value for ch in EXCLUSION_CHARS) or any(substr in spt_value for substr in EXCLUDED_SUBSTRINGS):
        print(f"[INFO] Polygon {poly_idx} rejected: SPT value '{spt_value}' hit exclusion filter.")
        return 0
    if not poly.geometry or poly.geometry.is_empty:
        print(f"[INFO] Polygon {poly_idx} rejected: Invalid geometry.")
        return 0

    poly_bounds = poly.geometry.bounds
    relevant_infos = [info for info in infos if box(*info["bbox"].bounds).intersects(box(*poly_bounds))]
    if not relevant_infos:
        print(f"[INFO] Polygon {poly_idx} rejected: No intersecting imagery.")
        return 0

    out_folder = os.path.join(OUTPUT_DIR, str(spt_value))
    os.makedirs(out_folder, exist_ok=True)
    if out_folder not in patch_counts:
        patch_counts[out_folder] = 0

    for info in relevant_infos:
        try:
            if info.get("jpeg_file") is not None:
                img_arr = cache.get_image(info["zip_path"], info)
                img_arr = np.transpose(img_arr, (2, 0, 1))
                affine = get_affine_from_world(info["world_params"])
            else:
                with rasterio.open(info["zip_path"]) as src:
                    inv_transform = ~src.transform
                    (px_min, py_min) = inv_transform * (poly.geometry.bounds[0], poly.geometry.bounds[1])
                    (px_max, py_max) = inv_transform * (poly.geometry.bounds[2], poly.geometry.bounds[3])
                    row_min = int(max(0, np.floor(min(py_min, py_max))))
                    row_max = int(min(src.height, np.ceil(max(py_min, py_max))))
                    col_min = int(max(0, np.floor(min(px_min, px_max))))
                    col_max = int(min(src.width, np.ceil(max(px_min, px_max))))
                    if row_max - row_min < PATCH_SIZE:
                        row_max = min(src.height, row_min + PATCH_SIZE)
                    if col_max - col_min < PATCH_SIZE:
                        col_max = min(src.width, col_min + PATCH_SIZE)
                    window = Window(col_min, row_min, col_max - col_min, row_max - row_min)
                    img_arr = src.read(window=window)
                    affine = rasterio.windows.transform(window, src.transform)
            patches = patch_gen.generate_patches_sliding_window(
                img_arr, affine, poly.geometry, out_folder, poly_idx, image_id=info["zip_path"]
            )
            poly_patches += patches
        except Exception as e:
            print(f"[ERROR] Processing {info['zip_path']} for polygon {poly_idx}: {e}")
            continue
    # Free polygon geometry memory and trigger garbage collection.
    del poly
    gc.collect()
    return poly_patches

def main():
    start_time = time.time()
    print(f"[INFO] Loading shapefile {SHAPE_FILE}...")
    gdf = gpd.read_file(SHAPE_FILE)
    if gdf.crs is None or gdf.crs.to_string() != TARGET_CRS:
        gdf = gdf.to_crs(TARGET_CRS)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    infos = []
    if ZIP_FOLDER is not None:
        for fname in os.listdir(ZIP_FOLDER):
            if fname.lower().endswith(".zip"):
                zip_path = os.path.join(ZIP_FOLDER, fname)
                try:
                    info = extract_zip_info(zip_path, TARGET_CRS)
                    infos.append(info)
                except Exception as e:
                    print(f"[WARN] Skipping zip {fname}: {e}")
                    continue
    else:
        raster_path = RASTER_FOLDER
        try:
            with rasterio.open(raster_path) as src:
                affine = src.transform
                bounds = src.bounds
                bbox = box(bounds.left, bounds.bottom, bounds.right, bounds.top)
            infos.append({
                "zip_path": raster_path,
                "jpeg_file": None,
                "world_params": None,
                "bbox": bbox,
                "affine": affine
            })
        except Exception as e:
            print(f"[WARN] Skipping raster {raster_path}: {e}")

    gdf_filtered = prefilter_polygons(gdf, infos)
    print(f"[INFO] Processing {len(gdf_filtered)} out of {len(gdf)} polygons after filtering.")

    cache = ZipImageCache(max_size=MAX_ZIP_CACHE_SIZE)
    patch_gen = PatchGenerator(PATCH_SIZE, OVERLAP_FACTOR, NODATA, SAVE_AS_PNG, PATCH_LIMIT)

    total_patches = 0
    # Limit concurrency to reduce resource usage.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = []
        for poly_idx, poly in enumerate(gdf_filtered.itertuples(), start=1):
            futures.append(executor.submit(process_polygon, poly_idx, poly, infos, patch_gen, cache))
        for future in concurrent.futures.as_completed(futures):
            try:
                total_patches += future.result()
            except Exception as e:
                print(f"[ERROR] A polygon task failed: {e}")
    print(f"[INFO] Total patches produced: {total_patches}")
    print(f"[INFO] Processing completed in {time.time() - start_time:.2f} seconds.")

if __name__ == "__main__":
    main()
