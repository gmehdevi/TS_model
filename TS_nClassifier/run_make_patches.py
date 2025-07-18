#!/usr/bin/env python3
"""
Batch Dataset Creation Script

For each configuration (i.e. property filter and desired output path), this script:
  - Loads a shapefile.
  - Filters the polygons using the given property filter.
  - Sets the corresponding output directory (and optionally ZIP_FOLDER or RASTER_FILE).
  - Calls the dataset creation process (using process_zip_mode or process_raster_mode).

Usage:
    python batch_make_dataset.py --shape_file /path/to/shapefile.shp \
        [--geojson_file /path/to/converted.geojson] [--zip_folder /path/to/zips] [--raster_file /path/to/raster.tif]
"""

import os
import argparse
import geopandas as gpd

# Global defaults used for argparse and also by the make_dataset module.
ZIP_FOLDER = "/mnt/Gabriel/Ortofoto"       # set to "" or None if using a merged raster.
RASTER_FILE = None                         # e.g., "/mnt/Gabriel/Ortofoto/vls_all_5514.tif"
SAVE_AS_PNG = True
PATCH_LIMIT = 10000

SHAPE_FILE = "/mnt/Gabriel/Ortofoto/SPT_2023/F_A_SPT_2023.shp"
GEOJSON_FILE = f"{SHAPE_FILE.removesuffix('.shp')}.geojson"
# Note: OUTPUT_DIR here is just a default; each configuration later will override it.
OUTPUT_DIR = "/mnt/Gabriel/Ortofoto/patches_UHUL/NewDs/C1"

PATCH_SIZE = 256
OVERLAP_FACTOR = 0.5    
EXCLUDE_NODATA_PATCHES = True
NODATA = 0

# Import functions and globals from your dataset creation module.
# Here we assume your module is named make_patches.py.
import make_patches as make_dataset

def main():
    parser = argparse.ArgumentParser(description="Batch dataset creation using multiple property filters.")
    parser.add_argument("--shape_file", type=str, default=SHAPE_FILE,
                        help="Path to the input shapefile (default: %(default)s)")
    parser.add_argument("--geojson_file", type=str, default=GEOJSON_FILE,
                        help="(Optional) Path to output GeoJSON if conversion is needed (default: %(default)s)")
    parser.add_argument("--zip_folder", type=str, default=ZIP_FOLDER,
                        help="(Optional) Folder containing ZIP files (default: %(default)s). Leave empty if using a single raster file.")
    parser.add_argument("--raster_file", type=str, default=RASTER_FILE,
                        help="(Optional) Path to a raster file if not using ZIPs (default: %(default)s)")
    args = parser.parse_args()

    # Define your list of configurations.
    # Each configuration is a dictionary with a property filter and an output directory.
    configurations_redo = [
        {"property_filter": [["SPT", "==", "C1"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C1"},
         {"property_filter": [["SPT", "==", "C1e"]],
          "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C1e"},
         {"property_filter": [["SPT", "==", "C2"]],
          "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C2"},
        {"property_filter": [["SPT", "==", "C2e"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C2e"},
        {"property_filter": [["SPT", "==", "C3"]],
            "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C3"},
        {"property_filter": [["SPT", "==", "C3e"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C3e"},
        {"property_filter": [["SPT", "==", "C4"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C4"},
        {"property_filter": [["SPT", "==", "C4k"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C4k"},
         {"property_filter": [["SPT", "==", "C4x"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C4x"},
        {"property_filter": [["SPT", "==", "C5"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C5"},
        {"property_filter": [["SPT", "==", "C5e"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C5e"},
        {"property_filter": [["SPT", "==", "C6"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C6"},
        {"property_filter": [["SPT", "==", "C7"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C7"},
        {"property_filter": [["SPT", "==", "C7e"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C7e"},
        {"property_filter": [["SPT", "==", "C8"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C8"},
        {"property_filter": [["SPT", "==", "C9"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C9"},
         {"property_filter": [["SPT", "==", "C9e"]],
          "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C9e"},
        {"property_filter": [["SPT", "==", "C9x"]],
         "output_dir": "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/C/C9x"},
    ]


    # Load the shapefile (or GeoJSON if conversion is needed).
    if args.geojson_file and not os.path.exists(args.shape_file):
        print(f"Converting {args.shape_file} to GeoJSON: {args.geojson_file}")
        gdf = gpd.read_file(args.shape_file)
        gdf.to_file(args.geojson_file, driver="GeoJSON")
        gdf = gpd.read_file(args.geojson_file)
    else:
        print(f"Loading shapefile: {args.shape_file}")
        gdf = gpd.read_file(args.shape_file)

    # For each configuration, filter polygons and call dataset creation.
    for config in configurations_redo:
        prop_filter = config["property_filter"]
        output_dir = config["output_dir"]
        print(f"\nProcessing configuration: Filter: {prop_filter} -> Output Dir: {output_dir}")

        # Filter polygons using the provided property filter.
        filtered_polys = make_dataset.filter_polygons(gdf, prop_filter)
        if filtered_polys.empty:
            print("No polygons found matching filter. Skipping configuration.")
            continue

        # Update module globals with this configuration.
        make_dataset.OUTPUT_DIR = output_dir
        os.makedirs(output_dir, exist_ok=True)
        if args.zip_folder:
            make_dataset.ZIP_FOLDER = args.zip_folder
        if args.raster_file:
            make_dataset.RASTER_FILE = args.raster_file
        # Also update other globals if needed.
        make_dataset.PATCH_SIZE = PATCH_SIZE
        make_dataset.OVERLAP_FACTOR = OVERLAP_FACTOR
        make_dataset.EXCLUDE_NODATA_PATCHES = EXCLUDE_NODATA_PATCHES
        make_dataset.NODATA = NODATA
        make_dataset.SAVE_AS_PNG = SAVE_AS_PNG
        make_dataset.PATCH_LIMIT = PATCH_LIMIT

        # Call the dataset creation routine.
        # Use ZIP mode if a ZIP folder is provided; otherwise use raster mode.
        if args.zip_folder:
            print(f"Processing in ZIP mode with folder: {args.zip_folder}")
            make_dataset.process_zip_mode(gdf.crs, filtered_polys)
        else:
            print("Processing in raster mode.")
            make_dataset.process_raster_mode(filtered_polys)

if __name__ == "__main__":
    main()
