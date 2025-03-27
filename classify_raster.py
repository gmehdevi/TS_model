#!/usr/bin/env python3.10
import os
import argparse
import json
import logging
import random
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
import rasterio
from rasterio.windows import Window
from train import build_model

from osgeo import gdal
from PIL import Image

MODEL_CHECKPOINT = "/home/pheuw/Desktop/TreeSpecies/TS_model/NewDsCasVitT/model.pth"
INPUT_RASTER = "/mnt/Gabriel/Ortofoto/vls_all_5514.tif"
# INPUT_RASTER = "/home/pheuw/Downloads/test.tif"
OUTPUT_RASTER = "/home/pheuw/Downloads/classifiedTtest.tif"
WINDOW_SIZE = 128
STRIDE = 64

def setup_logging(log_level):
    logging.basicConfig(level=getattr(logging, log_level.upper(), logging.INFO),
                        format="%(asctime)s - %(levelname)s - %(message)s")
    logging.info("Logging initialized at level: %s", log_level.upper())

def load_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        model_type = checkpoint.get("model_type", "CAS-ViT")
        num_classes = checkpoint.get("num_classes", 2)
        input_shape = checkpoint.get("input_shape", (3, WINDOW_SIZE, WINDOW_SIZE))
        variant = checkpoint.get("variant", "CAS-ViT-T")
        class_names = checkpoint.get("class_names", [str(i) for i in range(num_classes)])
    else:
        state_dict = checkpoint
        model_type = "MNv3"
        num_classes = 2 
        input_shape = (3, WINDOW_SIZE, WINDOW_SIZE)
        variant = None
        class_names = [str(i) for i in range(num_classes)]
    model = build_model(model_type, input_shape, num_classes, fine_tune=False, variant=variant)
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        new_key = k.replace("module.", "")
        if new_key.startswith("backbone."):
            new_key = new_key[len("backbone."):]
        new_state_dict[new_key] = v
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model, class_names

def classify_raster(model, src_path, window_size, stride, device, raw_logits=False):
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    with rasterio.open(src_path) as src:
        meta = src.meta.copy()
        meta["driver"] = "GTiff"
        width, height = src.width, src.height
        out_arr = np.zeros((height, width), dtype=np.uint8)
        for top in range(0, height - window_size + 1, stride):
            for left in range(0, width - window_size + 1, stride):
                window = Window(left, top, window_size, window_size)
                patch = src.read(window=window)
                patch = patch.astype(np.float32) / 255.0
                patch_img = Image.fromarray((patch.transpose(1, 2, 0) * 255).astype(np.uint8))
                input_tensor = eval_transform(patch_img).unsqueeze(0).to(device)
                with torch.no_grad():
                    output = model(input_tensor)
                    if raw_logits:
                        output = F.softmax(output, dim=1)
                    pred = output.argmax(dim=1).item()
                out_arr[top:top+window_size, left:left+window_size] = pred
    return out_arr, meta

def generate_random_color():
    return (random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255),
            255)

def save_classification(out_arr, meta, output_path, class_names):
    logging.info("Saving classification to: %s", output_path)
    meta.update({"count": 1, "dtype": "uint8"})
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(out_arr, 1)
        colormap = {}
        for i, name in enumerate(class_names):
            colormap[i] = generate_random_color()
        dst.write_colormap(1, colormap)
        dst.update_tags(CLASS_MAPPING=json.dumps({i: name for i, name in enumerate(class_names)}))
    mapping_path = os.path.splitext(output_path)[0] + "_class_mapping.txt"
    with open(mapping_path, "w") as f:
        for i, name in enumerate(class_names):
            f.write(f"{i}: {name} - Color: {colormap[i]}\n")
    logging.info("Classification saved and class mapping written to: %s", mapping_path)
    ds = gdal.Open(output_path, gdal.GA_Update)
    if ds is None:
        logging.error("GDAL failed to open the output file for updating the RAT.")
        return
    band = ds.GetRasterBand(1)
    num_classes = len(class_names)
    rat = gdal.RasterAttributeTable()
    rat.CreateColumn("Value", gdal.GFT_Integer, gdal.GFU_MinMax)
    rat.CreateColumn("Count", gdal.GFT_Integer, gdal.GFU_Generic)
    rat.CreateColumn("Label", gdal.GFT_String, gdal.GFU_Name)
    rat.SetRowCount(num_classes)
    for i, name in enumerate(class_names):
        rat.SetValueAsInt(i, 0, i)
        rat.SetValueAsInt(i, 1, 0)
        rat.SetValueAsString(i, 2, name)
    band.SetDefaultRAT(rat)
    ds = None

def main():
    parser = argparse.ArgumentParser(description="Tile-based raster classification using a trained model.")
    parser.add_argument("--input", type=str, default=INPUT_RASTER, help="Path to input raster file or zip archive")
    parser.add_argument("--model", type=str, default=MODEL_CHECKPOINT, help="Path to model checkpoint (.pth file)")
    parser.add_argument("--output", type=str, default=OUTPUT_RASTER, help="Path to output classified raster")
    parser.add_argument("--window_size", type=int, default=WINDOW_SIZE, help="Window size for tiling")
    parser.add_argument("--stride", type=int, default=STRIDE, help="Stride for tiling")
    parser.add_argument("--log_level", type=str, default="INFO", help="Logging level")
    parser.add_argument("--raw_logits", action="store_true", help="Interpret model outputs as raw logits and apply softmax")
    args = parser.parse_args()

    setup_logging(args.log_level)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Using device: %s", device)

    model, class_names = load_model(args.model, device)
    logging.info("Model loaded successfully with class mapping: %s", class_names)

    logging.info("Reading input raster: %s", args.input)
    out_arr, meta = classify_raster(model, args.input, args.window_size, args.stride, device, raw_logits=args.raw_logits)
    logging.info("Raster classification completed.")

    save_classification(out_arr, meta, args.output, class_names)
    logging.info("Output saved to: %s", args.output)

if __name__ == "__main__":
    main()
