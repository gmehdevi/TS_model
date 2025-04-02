#!/usr/bin/env python3
"""
Script to classify a large raster image using a patch‐based approach.
The raster is read in patches (windows) using rasterio so that the entire file
is not loaded into memory at once. Each patch is converted from its raw form
(with pixel values in [0,255]) to a PIL image and then passed through a transform
that converts it to a tensor and normalizes it with fixed mean/std.
Predictions are aggregated into a patch grid that is saved both as a numpy
array and as a GeoTIFF (with a geotransform computed from the original raster
and the stride). Additionally, the script logs patch statistics, the computed
geotransform, and prints the class names.
 
Usage example:
    python classify_raster.py
"""

import argparse
import math
import os
import logging
import time

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.transform import Affine
from tqdm import tqdm

# Global default values
MODEL_CHECKPOINT = "/home/pheuw/Desktop/TreeSpecies/TS_model/NewDsCasVitTRedo/model.pth"
INPUT_RASTER = "/mnt/Gabriel/Ortofoto/vls_all_5514.tif"
OUTPUT_NPY = "/home/pheuw/Downloads/classifiedTtest.npy"
OUTPUT_TIFF = "/home/pheuw/Downloads/classifiedTtest.tif"
WINDOW_SIZE = 128
STRIDE = 128
BATCH_SIZE = 512

# Import model builders – these should be available in your project.
from models import build_ENetB0, build_MNv2, build_ResNet50, build_MNv3
from cas_vit import build_cas_vit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

# Utility function: log basic patch statistics
def log_patch_stats(patch_array, patch_index):
    mean_val = np.mean(patch_array)
    std_val = np.std(patch_array)
    min_val = np.min(patch_array)
    max_val = np.max(patch_array)
    logging.info(f"Patch {patch_index}: mean={mean_val:.2f}, std={std_val:.2f}, min={min_val}, max={max_val}")

def build_model(model_type, input_shape, num_classes, fine_tune=False, variable_input=False, variant=None, **kwargs):
    if model_type == "CAS-ViT":
        variant = variant or "CAS-ViT-T"
        return build_cas_vit(input_shape, num_classes, variant=variant)
    elif model_type == "MNv2":
        return build_MNv2(num_classes, input_shape=input_shape[1:], variable_input=variable_input,
                          fine_tune=fine_tune, **kwargs)
    elif model_type == "EfficientNetB0":
        return build_ENetB0(num_classes, fine_tune=fine_tune, **kwargs)
    elif model_type == "ResNet50":
        return build_ResNet50(num_classes, fine_tune=fine_tune, **kwargs)
    elif model_type == "MNv3":
        return build_MNv3(num_classes, fine_tune=fine_tune, **kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_type = checkpoint.get("model_type", "CAS-ViT")
    num_classes = checkpoint.get("num_classes", None)
    input_shape = checkpoint.get("input_shape", None)
    if num_classes is None or input_shape is None:
        raise ValueError("Checkpoint missing 'num_classes' or 'input_shape'!")
    if model_type == "CAS-ViT":
        model = build_cas_vit(input_shape, num_classes, variant="CAS-ViT-T")
    else:
        model = build_model(model_type, input_shape, num_classes, fine_tune=False, variable_input=False)
    new_state_dict = {k.replace("module.", ""): v for k, v in checkpoint["state_dict"].items()}
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    class_names = checkpoint.get("class_names", None)
    return model, class_names

def precompute_patch_coords(width, height, patch_size, stride):
    coords = []
    num_patches_x = math.ceil((width - patch_size) / stride) + 1
    num_patches_y = math.ceil((height - patch_size) / stride) + 1
    for row in range(num_patches_y):
        for col in range(num_patches_x):
            x = col * stride
            y = row * stride
            coords.append((row, col, x, y))
    return coords, num_patches_y, num_patches_x

def classify_raster_from_file(model, raster_path, patch_size, stride, transform, device, batch_size=32):
    start_time = time.time()
    with rasterio.open(raster_path) as src:
        width, height = src.width, src.height
        logging.info(f"Raster size: {width} x {height}")
        coords, num_patches_y, num_patches_x = precompute_patch_coords(width, height, patch_size, stride)
        logging.info(f"Processing {len(coords)} patches (grid: {num_patches_y} x {num_patches_x}).")
        
        classification_map = np.zeros((num_patches_y, num_patches_x), dtype=np.int32)
        batch_images = []
        batch_coords = []
        patch_counter = 0
        
        for row, col, x, y in tqdm(coords, total=len(coords), desc="Processing patches"):
            window = Window(x, y, patch_size, patch_size)
            patch_array = src.read(window=window, boundless=True, fill_value=0)
            patch_array = np.transpose(patch_array, (1, 2, 0))
            if patch_array.shape[2] >= 3:
                patch_array = patch_array[:, :, :3]
            else:
                patch_array = np.repeat(patch_array, 3, axis=2)
            # if patch_counter % 1000 == 0:
            #     log_patch_stats(patch_array, patch_counter)
            patch_counter += 1
            
            patch_image = Image.fromarray(patch_array.astype(np.uint8))
            batch_images.append(transform(patch_image))
            batch_coords.append((row, col))
            
            if len(batch_images) == batch_size:
                batch_tensor = torch.stack(batch_images).to(device)
                with torch.no_grad():
                    outputs = model(batch_tensor)
                    preds = outputs.argmax(dim=1).cpu().numpy()
                for (r, c), pred in zip(batch_coords, preds):
                    classification_map[r, c] = pred
                batch_images = []
                batch_coords = []
        
        if batch_images:
            batch_tensor = torch.stack(batch_images).to(device)
            with torch.no_grad():
                outputs = model(batch_tensor)
                preds = outputs.argmax(dim=1).cpu().numpy()
            for (r, c), pred in zip(batch_coords, preds):
                classification_map[r, c] = pred

    elapsed = time.time() - start_time
    logging.info(f"Classification completed in {elapsed:.2f} seconds.")
    return classification_map, src.transform, src.crs

def save_geotiff(classification_map, reference_transform, reference_crs, stride, output_path):
    """
    Save the classification map as a GeoTIFF using a new transform computed
    from the reference transform and the stride.
    """
    # Compute new transform:
    new_transform = Affine(
        reference_transform.a * stride, reference_transform.b, reference_transform.c,
        reference_transform.d, reference_transform.e * stride, reference_transform.f
    )
    meta = {
        "driver": "GTiff",
        "height": classification_map.shape[0],
        "width": classification_map.shape[1],
        "count": 1,
        "dtype": classification_map.dtype,
        "crs": reference_crs,
        "transform": new_transform,
    }
    import rasterio
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(classification_map, 1)
    logging.info(f"GeoTIFF saved as: {output_path}")
    logging.info(f"Computed geotransform: {new_transform}")

def main():
    parser = argparse.ArgumentParser(description="Raster Classification using Patch-based Inference")
    parser.add_argument("--model", default=MODEL_CHECKPOINT,
                        help="Path to trained model checkpoint (default: %(default)s)")
    parser.add_argument("--raster", default=INPUT_RASTER,
                        help="Path to input raster image (default: %(default)s)")
    parser.add_argument("--patch_size", type=int, default=WINDOW_SIZE,
                        help="Patch size (default: %(default)s)")
    parser.add_argument("--stride", type=int, default=STRIDE,
                        help="Stride for patch extraction (default: %(default)s)")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE,
                        help="Batch size for inference (default: %(default)s)")
    parser.add_argument("--output_npy", type=str, default=OUTPUT_NPY,
                        help="Output filename for the classification map as a numpy file (default: %(default)s)")
    parser.add_argument("--output_tiff", type=str, default=OUTPUT_TIFF,
                        help="Output filename for the classification map as a GeoTIFF (default: %(default)s)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Running on device: {device}")

    logging.info("Loading model checkpoint...")
    model, class_names = load_model(args.model, device)
    if class_names is None:
        logging.warning("No class names found; using numeric labels.")
        try:
            num_classes = model.fc.out_features
        except AttributeError:
            num_classes = 2
        class_names = [str(i) for i in range(num_classes)]
    logging.info("Model loaded successfully.")
    logging.info(f"Class names: {class_names}")

    transform = transforms.Compose([
        transforms.Resize((args.patch_size, args.patch_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    logging.info("Starting classification...")
    classification_map, ref_transform, ref_crs = classify_raster_from_file(
        model, args.raster, args.patch_size, args.stride, transform, device, args.batch_size
    )

    np.save(args.output_npy, classification_map)
    logging.info(f"Classification map saved as numpy file: {args.output_npy}")

    save_geotiff(classification_map, ref_transform, ref_crs, args.stride, args.output_tiff)

    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 8))
        plt.imshow(classification_map, cmap="viridis", interpolation="nearest")
        plt.title("Classification Map (Patch Predictions)")
        cbar = plt.colorbar(ticks=range(len(class_names)))
        cbar.ax.set_yticklabels(class_names)
        vis_output = os.path.splitext(args.output_npy)[0] + ".png"
        plt.savefig(vis_output)
        plt.show()
        logging.info(f"Visualization saved as: {vis_output}")
    except Exception as e:
        logging.warning("Matplotlib plotting failed: " + str(e))

if __name__ == "__main__":
    main()
