#!/usr/bin/env python3

import os
import glob
import zipfile
import shutil
import rasterio
from osgeo import gdal
import gc
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

dataset_dir = "/mnt/Gabriel/Ortofoto/patches_tiff/DR_NAZ_is_Smrk ztepilý_ZAST_is_100"
output_path = "/mnt/Gabriel/Ortofoto/merged_train.tif"
temp_dir = os.path.join(dataset_dir, 'temp_extract')
crs = "EPSG:5514"
block_size = 128

# Creates a temporary directory for extracted files
# Only if all the intermediate directories exist 
if not os.path.exists(temp_dir):
    if os.path.exists(dataset_dir):
        os.makedirs(temp_dir, exist_ok=True)
        print(f"Created temporary directory {temp_dir}")
else:
    print(f"dataset_dir: {dataset_dir} needs to exist")

def process_image(image_path, jgw_path=None):
    try:
        if jgw_path:
            with open(jgw_path, 'r') as jgw_file:
                jgw_values = [float(line) for line in jgw_file.read().strip().splitlines()]
                A, D, B, E, C, F = jgw_values
                transform = rasterio.Affine.from_gdal(C, A, B, F, D, E)
        else:
            transform = None

        with rasterio.open(image_path) as src:
            profile = src.profile
            profile.update({
                'driver': 'GTiff',
                'crs': crs,
                'transform': transform,
                'photometric': 'RGB',
                'compress': 'lzw',
                'tiled': True,
                'blockxsize': block_size,
                'blockysize': block_size
            })
            output_tif_path = os.path.join(temp_dir, f"{os.path.splitext(os.path.basename(image_path))[0]}.tif")
            with rasterio.open(output_tif_path, 'w', **profile) as dst:
                dst.write(src.read())
            return output_tif_path
    except Exception as e:
        print(f"Failed to process image {image_path}: {e}")
        return None

def process_zip_file(zip_path):
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            namelist = zip_ref.namelist()
            jpeg_files = [name for name in namelist if name.lower().endswith(('.jpg', '.jpeg', '.tif', '.tiff'))]
            processed_files = []
            for image_filename in jpeg_files:
                jgw_filename = os.path.splitext(image_filename)[0] + ".jgw"
                zip_ref.extract(image_filename, temp_dir)
                image_path = os.path.join(temp_dir, image_filename)
                jgw_path = None
                if jgw_filename in namelist:
                    zip_ref.extract(jgw_filename, temp_dir)
                    jgw_path = os.path.join(temp_dir, jgw_filename)
                result = process_image(image_path, jgw_path)
                if result:
                    processed_files.append(result)
            return processed_files
    except Exception as e:
        print(f"Failed to process zip file {zip_path}: {e}")
        return []

try:
    input_files = glob.glob(os.path.join(dataset_dir, "*"))
    print(f"List of files in dataset_dir: {os.listdir(dataset_dir)}")
    print(os.path.join(dataset_dir, "*"))
    print(input_files[:5])
    image_paths = []

    num_processes = min(multiprocessing.cpu_count(), len(input_files))
    print(f"Using {num_processes} parallel processes.")

    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        futures = {}
        for input_file in input_files:
            if input_file.lower().endswith(('.zip')):
                futures[executor.submit(process_zip_file, input_file)] = input_file
            elif input_file.lower().endswith(('.tif', '.tiff')):
                futures[executor.submit(process_image, input_file)] = input_file

        for future in as_completed(futures):
            input_file = futures[future]
            result = future.result()
            if result:
                if isinstance(result, list):
                    image_paths.extend(result)
                else:
                    image_paths.append(result)
            else:
                print(f"Processing failed for {input_file}")

    if not image_paths:
        print("No images to merge. Exiting.")
        exit()


    # Keep using rasterio instead
    print("Merging images using GDAL...")

    vrt_path = os.path.join(temp_dir, 'merged.vrt')
    gdal.SetConfigOption('VRT_SHARED_SOURCE', '0')
    gdal.BuildVRT(vrt_path, image_paths)

    translate_options = gdal.TranslateOptions(
        creationOptions=[
            'COMPRESS=LZW',
            'TILED=YES',
            'BLOCKXSIZE=$block_size',
            'BLOCKYSIZE=$block_size',
            'BIGTIFF=YES'
        ],
        outputSRS=crs,
        numThreads='ALL_CPUS'
    )

    gdal.Translate(output_path, vrt_path, options=translate_options)
    print(f"Merged file created at {output_path}")

finally:
    if os.path.exists(temp_dir):
        print(f"Cleaning up temporary directory {temp_dir}")
        try:
            gc.collect()
            shutil.rmtree(temp_dir)
        except Exception as e:
            print(f"Failed to remove temporary directory {temp_dir}: {e}")
