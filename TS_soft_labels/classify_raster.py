#!/usr/bin/env python3
import argparse
import logging
import json
import os

import numpy as np
import rasterio
from rasterio.windows import Window
import rasterio.features
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union
import torch
from torchvision import transforms
from PIL import Image
from scipy.stats import mode
import cv2  # For additional smoothing/morphological filtering

# --------------------------
# Global Defaults
# --------------------------
RASTER = "/mnt/Gabriel/Ortofoto/vls_all_5514.tif"         # Input raster file (EPSG:5514)
MODEL_CHECKPOINT = "SpeciesDistribution.pth"               # Model checkpoint file
PATCH_SIZE = 128                                           # Patch size in pixels
# STRIDE: if less than PATCH_SIZE, patches will overlap.
STRIDE = 64                                               # Default stride (adjust for overlap)
TILE_SIZE = 2560                                           # Tile size for processing (pixels)
OUTPUT_GEOJSON = "output.geojson"                          # Output GeoJSON file
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODE_WINDOW = 3                                            # Mode filter window size (in patch cells)

# Predefined color palette for QGIS styling.
COLOR_PALETTE = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe",
    "#008080", "#e6beff", "#9a6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#808080"
]

# --------------------------
# Density Function
# --------------------------
def get_density_letter(p):
    if p >= 0.90:
        return "C"
    elif p >= 0.70:
        return "D"
    elif p >= 0.50:
        return "M"
    elif p >= 0.30:
        return "Z"
    elif p >= 0.10:
        return "P"
    else:
        return "N"

# --------------------------
# Define Patch Transformation
# --------------------------
# This transformation now mirrors the validation pipeline used during training.
patch_transform = transforms.Compose([
    transforms.Resize((PATCH_SIZE, PATCH_SIZE)),
    transforms.ToTensor(),  # Converts PIL image to tensor (scales to [0,1])
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# --------------------------
# Model Loading and Prediction Functions
# --------------------------
def load_model(checkpoint_path, device):
    """
    Loads a model from a checkpoint.
    The checkpoint should contain:
      - "state_dict": model parameters,
      - "num_classes": integer,
      - "class_names": list of species labels.
    For demonstration, a dummy model returning random logits is used.
    Replace the dummy with your actual model-loading code.
    """
    state = torch.load(checkpoint_path, map_location=device)
    num_classes = state.get("num_classes", 10)
    class_names = state.get("class_names", [str(i) for i in range(num_classes)])
    
    class DummyModel(torch.nn.Module):
        def __init__(self, num_classes):
            super().__init__()
            self.num_classes = num_classes
        def forward(self, x):
            batch = x.size(0)
            logits = torch.rand(batch, self.num_classes, device=x.device)
            return logits
            
    model = DummyModel(num_classes)
    # For a real model, uncomment:
    # model.load_state_dict(state["state_dict"])
    model.to(device)
    model.eval()
    return model, num_classes, class_names

def predict_patch(model, patch_tensor):
    """
    Given a patch tensor (already transformed) of shape (C, H, W),
    returns a soft probability distribution (numpy array of shape (num_classes,)).
    """
    with torch.no_grad():
        logits = model(patch_tensor.unsqueeze(0))
        probs = torch.softmax(logits, dim=1)
    return probs.squeeze(0).cpu().numpy()

# --------------------------
# Tiled Overlapping Raster Processing Functions
# --------------------------
def process_tile_overlapping(src, tile_window, model, patch_size, stride, device, num_classes):
    """
    Processes a single tile (Window) using overlapping patches.
    For each patch (with given stride) in the tile, applies the proper transformation,
    gets predictions, and accumulates them into a local probability map.
    Returns the averaged probability map for the tile.
    """
    w = int(tile_window.width)
    h = int(tile_window.height)
    prob_accum = np.zeros((h, w, num_classes), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            global_x = int(tile_window.col_off + x)
            global_y = int(tile_window.row_off + y)
            window = Window(global_x, global_y, patch_size, patch_size)
            patch = src.read(window=window)  # shape: (bands, patch_size, patch_size)
            # Rearrange from (bands, H, W) to (H, W, bands)
            patch = np.transpose(patch, (1, 2, 0))
            # Ensure patch has exactly 3 channels.
            if patch.shape[2] < 3:
                patch = np.repeat(patch, 3, axis=2)
            elif patch.shape[2] > 3:
                patch = patch[:, :, :3]
            # Convert the patch to a PIL image.
            patch_img = Image.fromarray(patch.astype(np.uint8))
            # Apply the consistent transformation.
            patch_tensor = patch_transform(patch_img).to(device)
            patch_probs = predict_patch(model, patch_tensor)
            prob_accum[y:y+patch_size, x:x+patch_size, :] += patch_probs.reshape(1, 1, -1)
            count[y:y+patch_size, x:x+patch_size] += 1
            
    count[count == 0] = 1
    avg_tile_prob = prob_accum / count[..., None]
    return avg_tile_prob

def process_raster_overlapping_tiled(raster_path, model, patch_size, stride, tile_size, device, num_classes, class_names):
    """
    Processes the raster in tiles.
    For each tile, uses overlapping patches (with stride < patch_size) to compute
    a high-resolution averaged probability map. Each tile is then vectorized.
    Returns a list of GeoJSON features and the global transform.
    """
    features_all = []
    with rasterio.open(raster_path) as src:
        if src.crs.to_string() != "EPSG:5514":
            logging.warning("Raster CRS is %s, but expected EPSG:5514.", src.crs)
        height, width = src.height, src.width
        global_transform = src.transform
        
        for row_off in range(0, height, tile_size):
            for col_off in range(0, width, tile_size):
                w = min(tile_size, width - col_off)
                h = min(tile_size, height - row_off)
                tile_window = Window(col_off, row_off, w, h)
                tile_prob = process_tile_overlapping(src, tile_window, model, patch_size, stride, device, num_classes)
                if tile_prob is None:
                    continue
                # Optional: smooth tile_prob here if desired.
                tile_class = np.argmax(tile_prob, axis=2).astype(np.uint8)
                tile_transform = rasterio.windows.transform(tile_window, global_transform)
                tile_feats = vectorize_classification(tile_prob, tile_transform, class_names)
                features_all.extend(tile_feats)
    return features_all, global_transform

# --------------------------
# Vectorization and Post-Processing
# --------------------------
def vectorize_classification(prob_map, transform, class_names):
    """
    Converts a full-resolution probability map into a discrete classification map (via argmax),
    then vectorizes it into polygons.
    For each polygon, assigns attributes based on the classified value.
    Returns a list of GeoJSON features.
    """
    class_map = np.argmax(prob_map, axis=2).astype(np.uint8)
    shapes_gen = rasterio.features.shapes(class_map, transform=transform)
    features = []
    for geom, value in shapes_gen:
        if value is None:
            continue
        poly = shape(geom)
        cls_idx = int(value)
        one_hot = np.zeros(len(class_names), dtype=np.float32)
        one_hot[cls_idx] = 1.0
        species_label = class_names[cls_idx] if cls_idx < len(class_names) else str(cls_idx)
        density_letter = get_density_letter(1.0)
        symbol = f"{density_letter}{species_label}"
        color = COLOR_PALETTE[cls_idx % len(COLOR_PALETTE)]
        feat = {
            "type": "Feature",
            "properties": {
                "distribution": one_hot.tolist(),
                "class": species_label,
                "density": density_letter,
                "symbol": symbol,
                "color": color
            },
            "geometry": mapping(poly)
        }
        features.append(feat)
    return features

def merge_polygons(features):
    """
    Merges adjacent polygons that share the same classification.
    Returns a list of merged GeoJSON features.
    """
    groups = {}
    for feat in features:
        key = feat["properties"]["class"]
        groups.setdefault(key, []).append(feat)
    
    merged_features = []
    for key, feats in groups.items():
        geoms = [shape(feat["geometry"]) for feat in feats]
        merged_geom = unary_union(geoms).buffer(0)
        species_label = key
        density_letter = get_density_letter(1.0)
        symbol = f"{density_letter}{species_label}"
        one_hot = np.zeros(len(feats[0]["properties"]["distribution"]), dtype=np.float32)
        color = feats[0]["properties"]["color"]
        merged_features.append({
            "type": "Feature",
            "properties": {
                "distribution": one_hot.tolist(),
                "class": species_label,
                "density": density_letter,
                "symbol": symbol,
                "color": color
            },
            "geometry": mapping(merged_geom)
        })
    return merged_features

def create_geojson(features, output_path, crs="EPSG:5514"):
    geojson = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": crs}},
        "features": features
    }
    with open(output_path, "w") as f:
        json.dump(geojson, f, indent=2)
    logging.info("GeoJSON saved to %s", output_path)

# --------------------------
# Main Entry Point
# --------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Raster Classification with Overlapping Patches (Increased Resolution)"
    )
    parser.add_argument("--raster", type=str, default=RASTER, help="Path to input raster file")
    parser.add_argument("--checkpoint", type=str, default=MODEL_CHECKPOINT, help="Path to model checkpoint")
    parser.add_argument("--patch_size", type=int, default=PATCH_SIZE, help="Patch size (pixels)")
    parser.add_argument("--stride", type=int, default=STRIDE, help="Stride for overlapping patches (pixels)")
    parser.add_argument("--tile_size", type=int, default=TILE_SIZE, help="Tile size for processing (pixels)")
    parser.add_argument("--output", type=str, default=OUTPUT_GEOJSON, help="Output GeoJSON file")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    device = torch.device(DEVICE)
    logging.info("Using device: %s", device)

    # Load the model.
    model, num_classes, class_names = load_model(args.checkpoint, device)
    logging.info("Loaded model with %d classes: %s", num_classes, class_names)

    # Process the raster in overlapping patches tile-by-tile.
    features, global_transform = process_raster_overlapping_tiled(
        args.raster, model, args.patch_size, args.stride, args.tile_size, device, num_classes, class_names
    )
    logging.info("Vectorized classification into %d polygons.", len(features))

    # Merge adjacent polygons with the same classification.
    merged_features = merge_polygons(features)
    logging.info("Merged adjacent polygons.")

    # Create the GeoJSON.
    create_geojson(merged_features, args.output, crs="EPSG:5514")

if __name__ == "__main__":
    main()
