#!/usr/bin/env python3.10
import os
import shutil

SRC_DIR = "/mnt/Gabriel/Ortofoto/patches_UHUL/NewDs"
DEST_DIR = "/mnt/Gabriel/Ortofoto/patches_UHUL/NewBinaryDs/"
# PATTERN = "Only4"
INVERT = True
LIMIT = 6000


def combine_directories(src, dest, pattern, invert=False, limit=6000):
    matching_dirs = []
    for entry in os.listdir(src):
        entry_path = os.path.join(src, entry)
        if os.path.isdir(entry_path):
            if (entry.startswith(pattern) and not invert) or (not entry.startswith(pattern) and invert):
                matching_dirs.append(entry_path)

    if not matching_dirs:
        print("No matching directories found.")
        return

    if not os.path.exists(dest):
        os.makedirs(dest)

    num_dirs = len(matching_dirs)
    base = limit // num_dirs
    remainder = limit % num_dirs

    total_copied = 0

    for idx, entry_path in enumerate(matching_dirs):
        num_to_copy = base + (1 if idx < remainder else 0)
        print(f"Processing directory: '{entry_path}' (aiming to copy up to {num_to_copy} files)")

        all_files = []
        for root, _, files in os.walk(entry_path):
            for file in files:
                all_files.append(os.path.join(root, file))
        all_files.sort()

        if len(all_files) < num_to_copy:
            print(f"Warning: Directory '{entry_path}' has only {len(all_files)} files, expected {num_to_copy}.")
            num_to_copy = len(all_files)

        for file_path in all_files[:num_to_copy]:
            dest_file = os.path.join(dest, os.path.basename(file_path))
            shutil.copy2(file_path, dest_file)
            total_copied += 1

    print(f"Total files copied: {total_copied}")


def main():
    global SRC_DIR, DEST_DIR, PATTERN, INVERT
    
    patterns = ["Only1", "Only4", "Only5", "Only6", "Only7", "Only8", "Only9x", "Other"]
    base_dest = DEST_DIR
    for pat in patterns:
        final_dest = os.path.join(base_dest, ("NOT_" if INVERT else "_") + pat)
        print(f"\nRunning for pattern: {pat}")
        print(f"Source Directory: {SRC_DIR}")
        print(f"Combining subdirectories that {'do NOT' if INVERT else 'start with'} '{pat}'")
        print(f"Destination Directory: {final_dest}")
        print(f"Total file limit: {LIMIT}")
        combine_directories(SRC_DIR, final_dest, pat, INVERT, LIMIT)



    # if INVERT:
    #     DEST_DIR = os.path.join(DEST_DIR, "NOT_" + PATTERN)
    # else:
    #     DEST_DIR = os.path.join(DEST_DIR, "_" + PATTERN)

    # print(f"Source Directory: {SRC_DIR}")
    # print(f"Combining subdirectories that {'do NOT' if INVERT else 'start with'} '{PATTERN}'")
    # print(f"Destination Directory: {DEST_DIR}")
    # print(f"Total file limit: {LIMIT}")

    # combine_directories(SRC_DIR, DEST_DIR, PATTERN, INVERT, LIMIT)


if __name__ == "__main__":
    main()
