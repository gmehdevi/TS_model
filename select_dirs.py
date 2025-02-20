#!/usr/bin/env python3.10
import os
import shutil
import argparse

SRC_DIR = "/mnt/Gabriel/Ortofoto/SPT_2023/bbox"
DEST_DIR = "/mnt/Gabriel/Ortofoto/patches_UHUL/bbox_test"
PATTERN = "C1"
INVERT = True

def combine_directories(src, dest, pattern, invert=False):
    """
    Combine all files from subdirectories in src that match the pattern into dest.
    """
    if not os.path.exists(dest):
        os.makedirs(dest)
    
    for entry in os.listdir(src):
        entry_path = os.path.join(src, entry)
        if os.path.isdir(entry_path):
            if (entry.startswith(pattern) and not invert) or (not entry.startswith(pattern) and invert):
                print(f"Processing directory: '{entry_path}'")
                for root, _, files in os.walk(entry_path):
                    for file in files:
                        src_file = os.path.join(root, file)
                        dest_file = os.path.join(dest, file)
                        print(f"  Copying '{src_file}' -> '{dest_file}'")
                        shutil.copy2(src_file, dest_file)

def main():
    global SRC_DIR, DEST_DIR, PATTERN, INVERT

    if INVERT:
        DEST_DIR = DEST_DIR + "NOT_" + PATTERN
    else:
        DEST_DIR = DEST_DIR + "_" + PATTERN

    print(f"Source Directory: {SRC_DIR}")
    print(f"Combining subdirectories that {'do NOT start with' if INVERT else 'start with'} '{PATTERN}'")
    print(f"Destination Directory: {DEST_DIR}")

    combine_directories(SRC_DIR, DEST_DIR, PATTERN, INVERT)

if __name__ == "__main__":
    main()
