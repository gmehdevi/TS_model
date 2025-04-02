#!/usr/bin/env python3.10
import os
import argparse
import subprocess
import configparser
import tempfile

'''
Reads the subdirectories for training using provided config.
Modifies the config based on each subdirectory.
'''

ROOT_DIR = "/mnt/Gabriel/Ortofoto/patches_UHUL/NewBinaryDs"


def main():
    parser = argparse.ArgumentParser(
        description="Run train.py for every dataset folder under a root directory by updating the config."
    )
    parser.add_argument("--root_dir", type=str, default=ROOT_DIR,
                        help="Root directory containing subfolders (each is a dataset)")
    parser.add_argument("--config_template", type=str, default="config.ini",
                        help="Path to the config template (default: config.ini)")
    parser.add_argument("--train_script", type=str, default="train.py",
                        help="Path to the training script (default: train.py)")
    
    args = parser.parse_args()

    config = configparser.ConfigParser()
    config.read(args.config_template)

    for folder in os.listdir(args.root_dir):
        dataset_path = os.path.join(args.root_dir, folder)
        if os.path.isdir(dataset_path):
            print(f"Running train.py with dataset: {dataset_path}")

            config["DEFAULT"]["data_dir"] = dataset_path
            config["DEFAULT"]["model_output"] = f"{folder}.pth"

            with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".ini") as temp_config:
                config.write(temp_config)
                temp_config_filename = temp_config.name

            subprocess.run(["python", args.train_script, "--config", temp_config_filename])
            os.remove(temp_config_filename)

if __name__ == "__main__":
    main()
