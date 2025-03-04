#!/usr/bin/env python3.10
import os
import random
import shutil
import argparse
import logging
from PIL import Image, UnidentifiedImageError

# Global variables
SAMPLE_LIMIT_NEG = 6000 // 9  # Set to None to use the minimum count among non-target classes.

OUTPUT_DIR = "/mnt/Gabriel/Ortofoto/patches_UHUL/BinaryDs"

SRC_DIR = "/mnt/Gabriel/Ortofoto/patches_UHUL/NineSpecies"


def setup_logging(log_level):
    logging.basicConfig(level=log_level.upper(),
                        format="%(asctime)s - %(levelname)s - %(message)s")
    logging.info("Logging initialized at level: %s", log_level.upper())

def is_image_file(filename, exts=["png", "jpg", "jpeg", "tif", "tiff"]):
    return filename.split('.')[-1].lower() in exts

def safe_listdir(dir_path):
    """Returns a list of valid image filenames in dir_path."""
    files = []
    for f in os.listdir(dir_path):
        if is_image_file(f):
            try:
                with Image.open(os.path.join(dir_path, f)) as img:
                    img.verify()
                files.append(f)
            except (UnidentifiedImageError, OSError):
                logging.warning("Skipping bad image: %s", os.path.join(dir_path, f))
    return files

def create_binary_dataset(source_dir, output_dir):
    """
    For each class in source_dir, creates a binary dataset in output_dir.
    Each binary dataset is a folder named <target>_binary containing two subfolders:
      - <target>: All images from the target class.
      - <target>less: A balanced combination of images from all other classes.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Get list of classes (subdirectories)
    classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    logging.info("Found %d classes in source dataset.", len(classes))

    for target in classes:
        logging.info("Creating binary dataset for target class: %s", target)
        dataset_name = f"{target}_binary"
        dataset_dir = os.path.join(output_dir, dataset_name)
        pos_dir = os.path.join(dataset_dir, target)           # Positive folder.
        neg_dir = os.path.join(dataset_dir, f"{target}less")    # Negative folder.
        os.makedirs(pos_dir, exist_ok=True)
        os.makedirs(neg_dir, exist_ok=True)

        # --- Positive samples: copy all images from target class.
        target_path = os.path.join(source_dir, target)
        pos_images = safe_listdir(target_path)
        logging.info("Target class '%s': copying %d images to positive folder.", target, len(pos_images))
        for img in pos_images:
            src_img = os.path.join(target_path, img)
            dst_img = os.path.join(pos_dir, img)
            try:
                shutil.copy(src_img, dst_img)
            except Exception as e:
                logging.warning("Failed to copy %s: %s", src_img, str(e))

        # --- Negative samples: for all other classes, sample equal number of images.
        neg_images_by_class = {}
        for other in classes:
            if other == target:
                continue
            other_path = os.path.join(source_dir, other)
            imgs = safe_listdir(other_path)
            neg_images_by_class[other] = imgs
            logging.info("Other class '%s': found %d valid images.", other, len(imgs))

        # Determine the number of samples per non-target class.
        if not neg_images_by_class:
            logging.warning("No negative classes found for target %s", target)
            continue

        min_count = min(len(imgs) for imgs in neg_images_by_class.values())
        if SAMPLE_LIMIT_NEG is not None:
            samples_per_class = min(SAMPLE_LIMIT_NEG, min_count)
        else:
            samples_per_class = min_count

        logging.info("Using %d images per negative class for target '%s'.", samples_per_class, target)
        # Copy sampled negative images to the negative folder.
        for other, imgs in neg_images_by_class.items():
            if len(imgs) > samples_per_class:
                imgs = random.sample(imgs, samples_per_class)
            for img in imgs:
                src_img = os.path.join(source_dir, other, img)
                # Optionally, rename the file to include the original class label.
                dst_img = os.path.join(neg_dir, f"{other}_{img}")
                try:
                    shutil.copy(src_img, dst_img)
                except Exception as e:
                    logging.warning("Failed to copy %s: %s", src_img, str(e))
        logging.info("Binary dataset '%s' created with %d positive images and %d negative images.",
                     dataset_name, len(pos_images), samples_per_class * len(neg_images_by_class))
    logging.info("All binary datasets created in: %s", output_dir)

def main():
    parser = argparse.ArgumentParser(description="Create binary classification datasets for OVA training.")
    parser.add_argument("--source_dir", type=str, default=SRC_DIR,
                        help="Path to the unsplit dataset directory (each subdirectory is a class).")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR,
                        help="Path to the output directory where binary datasets will be created.")
    parser.add_argument("--log_level", type=str, default="INFO", help="Logging level")
    args = parser.parse_args()

    setup_logging(args.log_level)
    create_binary_dataset(args.source_dir, args.output_dir)

if __name__ == "__main__":
    main()
