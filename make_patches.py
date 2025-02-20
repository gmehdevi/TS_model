#!/usr/bin/env python3.10
import os
import zipfile
import operator
import warnings
import time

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
Image.MAX_IMAGE_PIXELS = None

ZIP_FOLDER = "/mnt/Gabriel/Ortofoto/"  # "" or None if using a merged raster.
RASTER_FILE = None
SAVE_AS_PNG = True
PATCH_LIMIT = 6000

SHAPE_FILE = f"{ZIP_FOLDER}/SPT_2023/F_A_SPT_2023.shp"  # Now uses Shapefile by default.
GEOJSON_FILE = f"{SHAPE_FILE.removesuffix('.shp')}.geojson"
OUTPUT_DIR = "/mnt/Gabriel/Ortofoto/patches_UHUL/VariousDub128"

PATCH_SIZE = 128
OVERLAP_FACTOR = 0.5
EXCLUDE_NODATA_PATCHES = True
NODATA = 0

PROPERTY_FILTER = [("SPT", "like", "C5")]

# 0 Souše

# 1 smrk ztepilý
# 1e smrk pichlavý, smrk omorika, smrk Engelmannův, smrk černý, smrk sivý, smrky ostatní

# 2 jedle bělokorá
# 2e jedle obrovská, jedle ojíněná, jedle kavkazská, jedle vznešená, jedle ostatní, douglaska, tisolistá

# 3 borovice lesní
# 3e borovice černá, banksovka, vejmutovka, limba, borovice pokroucená, borovice ostatní

# 4 modřín evropský, modříny ostatní
# 4k kosodřevina, blatka
# 4x tis červený, jalovec obecný, ostatní jehličnaté

# 5 dub letní, dub zimní, dub pýřitý, dub bahenní, dub cer, jilm habrolistý, jilm horský,
# vaz, lípa srdčitá, lípa velkolistá, lípa stříbrná
# 5e dub letní slavonský, dub červený, duby ostatní, ořešák královský, ořešák černý

# 6 buk lesní, javor mléč, javor klen, třešeň ptačí

# 7 jasan ztepilý, jasan úzkolistý
# 7e akát

# 8 olše lepkavá, olše šedá, olše zelená

# 9 vrba bílá, v. křehká, topol bílý, topol černý, osika, topoly šlechtěné, ostatní topoly nešlechtěné
# 9e kaštanovník jedlý, jírovec maďal, platan javorolistý, javor jasanolistý, jasan americký, javory ostatní, pajasan žláznatý
# 9x habr obecný, javor babyka, bříza bradavičnatá, bříza pýřitá, jíva, střemcha pozdní, jeřáb ptačí, břek, muk, hrušeň, jabloň, ostatní listnaté tvrdé, ostatní listnaté měkké, keře


def try_convert(value):
    for cast in (int, float):
        try:
            return cast(value)
        except (ValueError, TypeError):
            continue
    return value


def filter_polygons(gdf, filters):
    df = gdf.copy()
    if not filters:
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
            df = df[
                df[f"{field}_num"].apply(
                    lambda x: {
                        "<": operator.lt,
                        ">": operator.gt,
                        "<=": operator.le,
                        ">=": operator.ge,
                        "==": operator.eq,
                        "!=": operator.ne,
                    }[op](x, try_convert(crit))
                )
            ]
            df.drop(columns=[f"{field}_num"], inplace=True)
    return df


def compute_bands(src):
    mins, maxs = [], []
    for band in src.indexes:
        arr = src.read(band)
        arr = arr[arr != NODATA]
        if arr.size == 0:
            raise ValueError(f"No valid data for band {band}")
        mins.append(arr.min())
        maxs.append(arr.max())
    return mins, maxs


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


def save_patch(patch, poly_props, poly_idx, row, col, out_dir, raster, affine):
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
            trans = rasterio.windows.transform(
                Window(col, row, PATCH_SIZE, PATCH_SIZE), affine
            )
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


def generate_patches_from_array(
    img_array, affine, polygon_geom, out_dir, poly_props, poly_idx
):
    patches_created = 0
    img_h, img_w = img_array.shape[1:3]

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
            [polygon_geom], out_shape=(img_h, img_w), transform=affine, invert=True
        )
    except Exception as e:
        print(f"Error creating geometry mask for poly {poly_idx}: {e}")
        return patches_created

    for r, c in tqdm(
        make_patch_coords(img_h, img_w, PATCH_SIZE, OVERLAP_FACTOR),
        desc=f"Poly {poly_idx}",
        leave=False,
    ):
        try:
            if patches_created >= PATCH_LIMIT:
                break

            if not np.all(mask_img[r : r + PATCH_SIZE, c : c + PATCH_SIZE]):
                continue

            patch = img_array[:, r : r + PATCH_SIZE, c : c + PATCH_SIZE]
            if any(np.all(band == band[0, 0]) for band in patch):
                continue
            if EXCLUDE_NODATA_PATCHES and np.any(patch == NODATA):
                continue

            final_patch = (
                normalize_patch(patch, band_mins, band_maxs) if SAVE_AS_PNG else patch
            )
            saved = save_patch(
                final_patch, poly_props, poly_idx, r, c, out_dir, None, affine
            )
            if saved:
                tqdm.write(
                    f"Patch saved: patch_{poly_idx}_{r}_{c}.{'png' if SAVE_AS_PNG else 'tif'}"
                )
            patches_created += saved

        except Exception as e:
            print(f"Error processing patch at ({r},{c}) for poly {poly_idx}: {e}")
            continue

    return patches_created


def process_raster_mode(polys):
    try:
        with rasterio.open(RASTER_FILE) as src:
            valid_polys = polys[polys.geometry.intersects(box(*src.bounds))]
            if valid_polys.empty:
                print("No valid polygons intersect the raster bounds.")
                return
            total = 0
            for poly_idx, poly in tqdm(
                valid_polys.iterrows(), total=len(valid_polys), desc="Raster Polys"
            ):
                try:
                    if not poly.geometry or poly.geometry.is_empty:
                        print(f"Skipping empty or invalid geometry for poly {poly_idx}")
                        continue
                    img_arr, affine = mask(src, [poly.geometry], crop=True)
                    patches = generate_patches_from_array(
                        img_arr,
                        affine,
                        poly.geometry,
                        OUTPUT_DIR,
                        poly.to_dict(),
                        poly_idx,
                    )
                    total += patches
                    if total >= PATCH_LIMIT:
                        print(f"{PATCH_LIMIT} patches reached.")
                        return
                except Exception as e:
                    print(f"Error processing polygon {poly_idx}: {e}")
                    continue
    except Exception as e:
        print(f"Error opening raster file: {e}")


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
            jpeg_file = next(
                (f for f in files if f.lower().endswith((".jpg", ".jpeg"))), None
            )
            world_file = next((f for f in files if f.lower().endswith(".jgw")), None)
            if not jpeg_file or not world_file:
                raise ValueError(f"Zip file {zip_path} missing JPEG or world file.")
            with zf.open(world_file) as f:
                lines = f.read().decode("utf-8").splitlines()
            if len(lines) < 6:
                raise ValueError(f"Invalid world file in {zip_path}.")
            p_x, _, _, p_y, c_x, c_y = tuple(
                map(float, [line.strip() for line in lines[:6]])
            )
            world_params = (p_x, p_y, c_x, c_y)
            with zf.open(jpeg_file) as f:
                with Image.open(f) as img:
                    img_w, img_h = img.size
            bbox = compute_image_bbox(world_params, img_w, img_h)
            bbox = gpd.GeoSeries([bbox], crs=target_crs).iloc[0]
            return {
                "zip_path": zip_path,
                "jpeg_file": jpeg_file,
                "world_params": world_params,
                "bbox": bbox,
            }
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


def process_zip_mode(target_crs, polys):
    zip_infos = []
    for fname in os.listdir(ZIP_FOLDER):
        if fname.lower().endswith(".zip"):
            try:
                info = extract_zip_info(os.path.join(ZIP_FOLDER, fname), target_crs)
                zip_infos.append(info)
            except Exception as e:
                print(f"Skipping zip {fname} due to error: {e}")
                continue

    total = 0
    for poly_idx, poly in tqdm(
        polys.iterrows(), total=len(polys), desc="Polygons processed"
    ):
        try:
            if not poly.geometry or poly.geometry.is_empty:
                print(f"Skipping empty or invalid geometry for poly {poly_idx}")
                continue
            poly_geom = gpd.GeoSeries([poly.geometry], crs=target_crs).iloc[0]
            relevant_zips = [zi for zi in zip_infos if zi["bbox"].intersects(poly_geom)]
            if not relevant_zips:
                continue
            for zinfo in relevant_zips:
                try:
                    img_arr = load_jpeg_from_zip(zinfo)
                    affine = get_affine_from_world(zinfo["world_params"])
                    standardized_img = np.transpose(img_arr, (2, 0, 1))
                    patches = generate_patches_from_array(
                        standardized_img,
                        affine,
                        poly_geom,
                        OUTPUT_DIR,
                        poly.to_dict(),
                        poly_idx,
                    )
                    total += patches
                    if total >= PATCH_LIMIT:
                        print(f"{PATCH_LIMIT} patches reached.")
                        return
                except Exception as e:
                    print(
                        f"Error processing zip {zinfo['zip_path']} for poly {poly_idx}: {e}"
                    )
                    continue
        except Exception as e:
            print(f"Error processing polygon {poly_idx} in ZIP mode: {e}")
            continue


def main():
    try:
        if os.path.exists(SHAPE_FILE):
            print(f"Loading shapefile {SHAPE_FILE}...")
            gdf = gpd.read_file(SHAPE_FILE)
        else:
            if not os.path.exists(GEOJSON_FILE):
                print(f"Converting {SHAPE_FILE} to GeoJSON...")
                gpd.read_file(SHAPE_FILE).to_file(GEOJSON_FILE, driver="GeoJSON")
            print(f"Loading {GEOJSON_FILE}...")
            gdf = gpd.read_file(GEOJSON_FILE)
        target_crs = gdf.crs
        filtered_polys = filter_polygons(gdf, PROPERTY_FILTER)
        if filtered_polys.empty:
            print("No polygons found matching the filter criteria.")
            return
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        if ZIP_FOLDER:
            process_zip_mode(target_crs, filtered_polys)
        else:
            process_raster_mode(filtered_polys)
    except Exception as err:
        print(f"Error in main: {err}")


if __name__ == "__main__":
    main()
