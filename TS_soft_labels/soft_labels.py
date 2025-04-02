#!/usr/bin/env python3.10
import os
import csv
import re
import argparse
import logging
import numpy as np
import collections

ROOT_DIR = "/mnt/Gabriel/Ortofoto/SPTDataset256"
OUTPUT_CSV = "/mnt/Gabriel/Ortofoto/distribution.csv"

EXCLUDE_SPECIES = []

SPECIES_ORDER = [
    "0", "1", "1e", "2", "2e", "3", "3e",
    "4", "4k", "4x", "5", "5e", "6",
    "7", "7e", "8", "9", "9e", "9x"
]

DENSITY_MAPPING = {
    "C": 0.90,  # 90-100%
    "D": 0.70,  # 70-89.9%
    "M": 0.50,  # 50-69.9%
    "Z": 0.30,  # 30-49.9%
    "P": 0.10   # 10-29.9%
}

def parse_folder_name(folder_name, num_species, exclusions=None):
    """
    Parses a folder name into a distribution vector of length num_species.
    The folder name is expected to contain tokens such as 'D4' or 'P1e'.
    Each token starts with a density letter (C, D, M, Z, P) followed by a species token.
    For tokens where the species token matches an entry in SPECIES_ORDER or is a digit,
    the corresponding index in the vector is assigned the baseline probability.
    
    A token is skipped if it is in the exclusions list.
    
    The resulting vector is then normalized so that its sum equals 1.
    """
    if exclusions is None:
        exclusions = []
    distribution = np.zeros(num_species, dtype=np.float32)
    tokens = re.findall(r"([CDMZP])([^\sCDMZP]+)", folder_name)
    for letter, token in tokens:
        token = token.strip()
        # Skip token if it is in the exclusion list
        if token in exclusions:
            continue
        density = DENSITY_MAPPING.get(letter, 0)
        if token.isdigit():
            idx = int(token)
            if 0 <= idx < num_species:
                distribution[idx] = density
        else:
            if token in SPECIES_ORDER:
                idx = SPECIES_ORDER.index(token)
                distribution[idx] = density
            else:
                match = re.search(r"\d+", token)
                if match:
                    idx = int(match.group())
                    if 0 <= idx < num_species:
                        distribution[idx] = density
    total = distribution.sum()
    if total > 0:
        distribution = distribution / total
    return distribution

def count_images(folder_path):
    """
    Counts the number of image files in the folder.
    Considers common image extensions: .jpg, .jpeg, .png, .bmp, .tiff, .tif.
    """
    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    images = [f for f in os.listdir(folder_path)
              if os.path.splitext(f)[1].lower() in allowed_extensions]
    return len(images)

def remove_empty_directories(root_dir):
    """
    Removes directories in root_dir that contain no image files.
    """
    subfolders = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    for folder in subfolders:
        folder_path = os.path.join(root_dir, folder)
        if count_images(folder_path) == 0:
            try:
                os.rmdir(folder_path)
                logging.info("Removed empty directory: %s", folder_path)
            except Exception as e:
                logging.error("Failed to remove directory %s: %s", folder_path, e)

def create_distribution_csv(root_dir, output_csv, num_species, exclusions=None):
    """
    Scans the given root directory for subdirectories, removes empty ones,
    and creates a CSV file. Each subdirectory's name is parsed to generate
    a soft-label distribution vector. In addition, for each folder the number
    of images is counted and the per-species contribution is computed (image_count * distribution).
    
    The CSV will have three columns: "folder", "num_images", and "labels" (a comma-separated list of probabilities).
    After processing all folders, an overall species representation (total weighted count and percentage)
    and token counts (for each {Letter}{Label}) are logged.
    """
    # First, remove empty directories
    remove_empty_directories(root_dir)

    rows = []
    overall_species = np.zeros(num_species, dtype=np.float32)
    overall_images = 0
    token_counter = collections.Counter()

    # Get the list of subfolders again after removal.
    subfolders = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    for folder in subfolders:
        folder_path = os.path.join(root_dir, folder)
        image_count = count_images(folder_path)
        overall_images += image_count
        
        # Update token counter from folder name tokens.
        tokens = re.findall(r"([CDMZP])([^\sCDMZP]+)", folder)
        for letter, token in tokens:
            token_counter[f"{letter}{token.strip()}"] += 1

        dist_vector = parse_folder_name(folder, num_species, exclusions)
        overall_species += image_count * dist_vector
        
        labels_str = ",".join(f"{p:.4f}" for p in dist_vector)
        rows.append([folder, image_count, labels_str])
        logging.info("Folder '%s': %d images, labels: %s", folder, image_count, labels_str)
    
    # Write the per-folder information to CSV.
    with open(output_csv, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["folder", "num_images", "labels"])
        writer.writerows(rows)
    logging.info("CSV file created at: %s", output_csv)

    # Log overall species representation.
    if overall_images > 0:
        overall_percentages = overall_species / overall_images
    else:
        overall_percentages = np.zeros(num_species, dtype=np.float32)
    
    logging.info("Overall dataset: %d images", overall_images)
    for idx in range(num_species):
        species_name = SPECIES_ORDER[idx] if idx < len(SPECIES_ORDER) else str(idx)
        count = overall_species[idx]
        percent = overall_percentages[idx] * 100
        logging.info("Species '%s': Count = %.2f, Percentage = %.2f%%", species_name, count, percent)
    
    # Log token count summary.
    logging.info("Token count summary:")
    for token, count in token_counter.items():
        logging.info("Token '%s': %d occurrences", token, count)

def main():
    parser = argparse.ArgumentParser(
        description="Generate CSV mapping subfolders to soft-label distributions, remove empty directories, and show overall species and token occurrence summaries."
    )
    parser.add_argument("--root_dir", type=str, default=ROOT_DIR,
                        help="Root directory containing subfolders (each folder name encodes the distribution)")
    parser.add_argument("--output_csv", type=str, default=OUTPUT_CSV,
                        help="Path to output CSV file")
    # num_species is inferred from SPECIES_ORDER if not explicitly provided.
    parser.add_argument("--num_species", type=int, default=len(SPECIES_ORDER),
                        help="Total number of species classes (defaults to the length of SPECIES_ORDER)")
    parser.add_argument("--log_level", type=str, default="INFO", help="Logging level")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s - %(levelname)s - %(message)s")
    logging.info("Starting CSV generation for root directory: %s", args.root_dir)

    create_distribution_csv(args.root_dir, args.output_csv, args.num_species, exclusions=EXCLUDE_SPECIES)

if __name__ == "__main__":
    main()
