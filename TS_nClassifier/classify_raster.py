#!/usr/bin/env python3
"""
Mode‐Vote Patch‐Based Raster Classification (GeoTIFF only)

Slides overlapping patches, records the most‐likely class per patch,
and writes out a single‐band GeoTIFF containing the mode‐vote grid,
with class names embedded in metadata.
"""
import os
import sys
import time
import argparse
import logging
from collections import OrderedDict

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import rasterio
from rasterio.windows import Window
from rasterio.transform import Affine
from tqdm import tqdm

# ─── adjust these defaults ─────────────────────────────────────────────────────
DEFAULT_RASTER     = "/mnt/Gabriel/Ortofoto/vls_all_5514.tif"
DEFAULT_CHECKPOINT = "SpeciesDistribution.pth"
DEFAULT_PATCH      = 128
DEFAULT_STRIDE     = 64
DEFAULT_BATCH      = 512
DEFAULT_OUT_TIF    = "classification.tif"
DEVICE             = "cuda" if torch.cuda.is_available() else "cpu"
# ────────────────────────────────────────────────────────────────────────────────

# ensure project root on PYTHONPATH so ModelFactory is importable
script_dir   = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)
from models import ModelFactory  # your ModelFactory

def get_transform():
    return T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.5]*3, std=[0.5]*3),
    ])

def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model_args = ckpt["model_args"]
    model = ModelFactory.build(**model_args).to(device)
    # strip any "module." prefixes
    sd = ckpt["state_dict"]
    new_sd = OrderedDict((k.replace("module.",""), v) for k,v in sd.items())
    model.load_state_dict(new_sd)
    model.eval()
    class_names = ckpt.get("class_names",
                           [str(i) for i in range(model_args["num_classes"])])
    return model, class_names, model_args

def precompute_patch_coords(width, height, patch_size, stride):
    nx = int(np.ceil((width  - patch_size) / stride)) + 1
    ny = int(np.ceil((height - patch_size) / stride)) + 1
    coords = []
    for r in range(ny):
        y = r * stride
        for c in range(nx):
            x = c * stride
            coords.append((r, c, x, y))
    return coords, ny, nx

def classify_raster(model, raster_path, patch_size, stride, batch_size, transform, device):
    t0 = time.time()
    with rasterio.open(raster_path) as src:
        W, H = src.width, src.height
        coords, ny, nx = precompute_patch_coords(W, H, patch_size, stride)
        logging.info("Raster %dx%d → %d patches (%dx%d grid)", W, H, len(coords), ny, nx)

        # initialize classification grid
        class_map = np.zeros((ny, nx), dtype=np.uint8)

        batch_tensors = []
        batch_indices = []
        for (r, c, x, y) in tqdm(coords, desc="Patching"):
            win = Window(x, y, patch_size, patch_size)
            arr = src.read(window=win, boundless=True, fill_value=0)  # (bands,H,W)
            arr = np.transpose(arr, (1,2,0))                           # (H,W,bands)
            # ensure 3 channels
            if arr.shape[2] >= 3:
                arr = arr[:,:,:3]
            else:
                arr = np.repeat(arr, 3, axis=2)
            img = Image.fromarray(arr.astype(np.uint8))
            batch_tensors.append(transform(img))
            batch_indices.append((r,c))

            if len(batch_tensors) == batch_size:
                inp = torch.stack(batch_tensors).to(device)
                with torch.no_grad():
                    out = model(inp)
                    preds = out.argmax(1).cpu().numpy()
                for (rr,cc), p in zip(batch_indices, preds):
                    class_map[rr,cc] = p
                batch_tensors.clear()
                batch_indices.clear()

        # final partial batch
        if batch_tensors:
            inp = torch.stack(batch_tensors).to(device)
            with torch.no_grad():
                preds = model(inp).argmax(1).cpu().numpy()
            for (rr,cc), p in zip(batch_indices, preds):
                class_map[rr,cc] = p

    logging.info("Inference done in %.1f sec", time.time() - t0)
    return class_map, src.transform, src.crs

def write_geotiff(path, array, ref_transform, ref_crs, stride, class_names):
    """
    Writes a single‐band uint8 GeoTIFF.
    Embeds class_names as a comma‐separated TAG.
    """
    new_tf = Affine(
        ref_transform.a * stride, ref_transform.b, ref_transform.c,
        ref_transform.d, ref_transform.e * stride, ref_transform.f
    )
    profile = {
        "driver": "GTiff",
        "height": array.shape[0],
        "width":  array.shape[1],
        "count":  1,
        "dtype":  rasterio.uint8,
        "crs":    ref_crs,
        "transform": new_tf,
        "compress": "lzw"
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)
        # write class_names into metadata tag
        dst.update_tags(CLASS_NAMES=",".join(class_names))
    logging.info("GeoTIFF saved to %s", path)

def main():
    p = argparse.ArgumentParser(description="Patch–based mode‐vote classification → GeoTIFF")
    p.add_argument("--raster",     default=DEFAULT_RASTER,     help="Input raster")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Model checkpoint .pth")
    p.add_argument("--patch",      type=int, default=DEFAULT_PATCH,  help="Patch size")
    p.add_argument("--stride",     type=int, default=DEFAULT_STRIDE, help="Stride")
    p.add_argument("--batch",      type=int, default=DEFAULT_BATCH,  help="Batch size")
    p.add_argument("--out_tif",    default=DEFAULT_OUT_TIF,        help="Output GeoTIFF")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = torch.device(DEVICE)
    logging.info("Loading model from %s", args.checkpoint)
    model, class_names, model_args = load_model(args.checkpoint, device)

    transform = get_transform()
    class_map, ref_tf, ref_crs = classify_raster(
        model, args.raster,
        args.patch, args.stride, args.batch,
        transform, device
    )

    write_geotiff(args.out_tif, class_map, ref_tf, ref_crs, args.stride, class_names)

if __name__=="__main__":
    main()
