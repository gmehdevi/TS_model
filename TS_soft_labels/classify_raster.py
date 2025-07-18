#!/usr/bin/env python3
"""
Raster Classification Script

Loads a trained model checkpoint (saved with `model_args` and `state_dict`),
divides a large raster into patches, classifies each patch, and writes
out a single‐band GeoTIFF with the predicted class index per pixel.
"""
import os
import sys
import argparse
import logging
from collections import OrderedDict

import numpy as np
import torch
from torchvision import transforms
from PIL import Image, ImageOps
import rasterio
from rasterio.windows import Window
from rasterio.transform import Affine
from tqdm import tqdm

# ensure project root on PYTHONPATH
script_dir   = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)

from models import ModelFactory
from train import SPECIES_ORDER

# ── Defaults ───────────────────────────────────────────────────────────────────
# DEFAULT_RASTER     = "/media/bob/49cebfbd-1ad7-4b47-9f6f-45b353986c07/Species_to_predict/Sumava.tif"
DEFAULT_RASTER     = "/home/bob/Desktop/Normalisation/out.tif"
DEFAULT_CHECKPOINT = "Swin.pth"
DEFAULT_PATCH      = 256
DEFAULT_STRIDE     = 64
DEFAULT_BATCH      = 32
DEFAULT_OUT_TIF    = "classification_Swin_Sumava.tif"
DEVICE             = "cuda" if torch.cuda.is_available() else "cpu"
# ────────────────────────────────────────────────────────────────────────────────

def get_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]),
    ])

def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model_args = ckpt["model_args"]
    model = ModelFactory.build(**model_args).to(device)
    # strip "module." if present
    state_dict = ckpt["state_dict"]
    new_sd = OrderedDict((k.replace("module.",""), v) for k,v in state_dict.items())
    model.load_state_dict(new_sd)
    model.eval()
    # class names from training
    class_names = SPECIES_ORDER
    return model, class_names, model_args


def classify_raster(raster_path, model, patch_size, stride, batch_size, transform, device):
    with rasterio.open(raster_path) as src:
        W, H = src.width, src.height
        nodata = src.nodata
        profile = src.profile.copy()
        profile.update({
            "count": 1,
            "dtype": rasterio.uint8,
            "compress": "lzw"
        })

        out_map = np.full((H, W), fill_value=0 if nodata is None else nodata, dtype=np.uint8)
        batch_imgs, batch_coords = [], []

        rows = list(range(0, H, stride))
        cols = list(range(0, W, stride))
        total = len(rows) * len(cols)
        pbar = tqdm(total=total, desc="Patches")

        for y in rows:
            for x in cols:
                w = min(patch_size, W - x)
                h = min(patch_size, H - y)
                win = Window(x, y, w, h)

                # read all bands, filling with nodata
                arr = src.read(window=win, boundless=True, fill_value=nodata)
                # if the entire patch is nodata, skip it
                if nodata is not None and np.all(arr == nodata):
                    pbar.update(1)
                    continue

                arr = np.transpose(arr, (1,2,0))
                # ensure 3 channels
                if arr.shape[2] >= 3:
                    patch = arr[:, :, :3]
                else:
                    patch = np.repeat(arr, 3, axis=2)
                img = Image.fromarray(patch.astype(np.uint8))

                # pad partial patches
                if (w, h) != (patch_size, patch_size):
                    pad_right = patch_size - w
                    pad_bottom = patch_size - h
                    img = ImageOps.expand(img, border=(0, 0, pad_right, pad_bottom), fill=0)

                batch_imgs.append(transform(img))
                batch_coords.append((x, y, w, h))

                # once batch full, run it
                if len(batch_imgs) == batch_size:
                    inp = torch.stack(batch_imgs).to(device)
                    with torch.no_grad():
                        preds = model(inp).argmax(1).cpu().numpy()
                    for (xx, yy, ww, hh), p in zip(batch_coords, preds):
                        out_map[yy:yy+hh, xx:xx+ww] = p
                    batch_imgs.clear()
                    batch_coords.clear()

                pbar.update(1)

        # final partial batch
        if batch_imgs:
            inp = torch.stack(batch_imgs).to(device)
            with torch.no_grad():
                preds = model(inp).argmax(1).cpu().numpy()
            for (xx, yy, ww, hh), p in zip(batch_coords, preds):
                out_map[yy:yy+hh, xx:xx+ww] = p

        pbar.close()

    return out_map, profile, src.transform, src.crs



def write_geotiff(path, array, profile, orig_transform, crs, stride, class_names):
    # adjust transform so each output pixel corresponds to stride input pixels
    new_tf = Affine(
        orig_transform.a, orig_transform.b, orig_transform.c,
        orig_transform.d, orig_transform.e, orig_transform.f
    )
    profile["transform"] = new_tf
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)
        # embed class names in metadata
        dst.update_tags(CLASS_NAMES=",".join(class_names))
    logging.info("Written classification GeoTIFF to %s", path)

def main():
    parser = argparse.ArgumentParser(description="Patch‐based raster classification → GeoTIFF")
    parser.add_argument("--raster",     default=DEFAULT_RASTER,     help="Input raster path")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Model checkpoint (.pth)")
    parser.add_argument("--patch_size", type=int, default=DEFAULT_PATCH,  help="Patch size")
    parser.add_argument("--stride",     type=int, default=DEFAULT_STRIDE, help="Stride between patches")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH,  help="Batch size for inference")
    parser.add_argument("--out_tif",    default=DEFAULT_OUT_TIF,    help="Output GeoTIFF path")
    parser.add_argument("--device",     default=DEVICE,            help="cpu or cuda")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = torch.device(args.device)
    logging.info("Loading model from %s", args.checkpoint)
    model, class_names, model_args = load_model(args.checkpoint, device)

    transform = get_transform()
    out_map, profile, orig_tf, crs = classify_raster(
        args.raster, model,
        args.patch_size, args.stride,
        args.batch_size, transform, device
    )

    write_geotiff(args.out_tif, out_map, profile, orig_tf, crs, args.stride, class_names)

if __name__ == "__main__":
    main()
