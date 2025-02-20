#!/usr/bin/env python3.10
import os
import argparse
import subprocess
import configparser
import tempfile

def main():
    parser = argparse.ArgumentParser(
        description="Run train.py for every dataset folder under a root directory by updating the config."
    )
    parser.add_argument("--root_dir", type=str, required=True,
                        help="Root directory containing subfolders (each is a dataset)")
    parser.add_argument("--config_template", type=str, default="config.ini",
                        help="Path to the config template (default: config.ini)")
    parser.add_argument("--train_script", type=str, default="train.py",
                        help="Path to the training script (default: train.py)")
    args = parser.parse_args()

    # Read the config template.
    config = configparser.ConfigParser()
    config.read(args.config_template)

    # Loop over every subfolder in the root directory.
    for folder in os.listdir(args.root_dir):
        dataset_path = os.path.join(args.root_dir, folder)
        if os.path.isdir(dataset_path):
            print(f"Running train.py with dataset: {dataset_path}")

            # Update the config's DEFAULT section:
            # Set the data_dir to the current folder.
            config["DEFAULT"]["data_dir"] = dataset_path
            # Optionally, update the model_output name based on the folder name.
            config["DEFAULT"]["model_output"] = f"{folder}.pth"

            # Write the updated config to a temporary file.
            with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".ini") as temp_config:
                config.write(temp_config)
                temp_config_filename = temp_config.name

            # Run the training script using the temporary config.
            subprocess.run(["python", args.train_script, "--config", temp_config_filename, "--balance"])
            
            # Remove the temporary config file.
            os.remove(temp_config_filename)

if __name__ == "__main__":
    main()
