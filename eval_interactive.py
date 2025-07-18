#!/usr/bin/env python3
import argparse
import os
import sys
import logging
import configparser
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np

from models import build_ENetB0, build_MNv2, build_ResNet50, build_MNv3
from cas_vit import build_cas_vit

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    datefmt='%H:%M',
)

DEFAULT_CHECKPOINT   = "SpeciesDistributionTemp128.pth"
DEFAULT_IMAGE_FOLDER = "/mnt/Gabriel/Ortofoto/vls_test_patches"
DEFAULT_CONFIG       = "config.ini"

def load_config(path):
    cfg = configparser.ConfigParser()
    read = cfg.read(path)
    if not read:
        logging.warning("Config file %r not found, relying on defaults.", path)
    return cfg

def resize_and_pad(img: Image.Image, target_size: int) -> Image.Image:
    w, h = img.size
    scale = target_size / max(w, h)
    nw, nh = int(w * scale), int(h * scale)
    try:
        resample = Image.Resampling.LANCZOS
    except AttributeError:
        resample = Image.LANCZOS
    img = img.resize((nw, nh), resample)
    pad_w, pad_h = target_size - nw, target_size - nh
    padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
    return ImageOps.expand(img, padding)

def build_model(model_type, input_shape, num_classes, fine_tune=False, variable_input=False, variant=None, **kw):
    logging.info("Building model %s", model_type)
    if model_type == "CAS-ViT":
        return build_cas_vit(input_shape, num_classes, variant=variant or "CAS-ViT-T")
    if model_type == "MNv2":
        return build_MNv2(num_classes, input_shape=input_shape[1:], variable_input=variable_input, fine_tune=fine_tune, **kw)
    if model_type == "EfficientNetB0":
        return build_ENetB0(num_classes, fine_tune=fine_tune, **kw)
    if model_type == "ResNet50":
        return build_ResNet50(num_classes, fine_tune=fine_tune, **kw)
    if model_type == "MNv3":
        return build_MNv3(num_classes, fine_tune=fine_tune, **kw)
    raise ValueError(f"Unknown model_type {model_type!r}")

def get_eval_transforms(image_size: int):
    return transforms.Compose([
        transforms.Lambda(lambda img: resize_and_pad(img, target_size=image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]),
    ])

def get_image_files(folder, exts=('jpg','jpeg','png','tif','tiff')):
    imgs = [os.path.join(folder,f)
            for f in os.listdir(folder)
            if f.lower().endswith(exts)]
    imgs.sort()
    return imgs

def display_image(cls_idx, img_idx, model, data_map, idx2cls, transforms_val,
                  class_names, ax_img, ax_bar, slider, device):
    folder = idx2cls[cls_idx]
    images = data_map[folder]
    img_idx = img_idx % len(images)
    path = images[img_idx]

    pil = Image.open(path).convert('RGB')
    inp = transforms_val(pil).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(inp)
    probs = F.softmax(logits / slider.val, dim=1)[0].cpu().numpy()

    ax_img.clear()
    ax_img.imshow(pil)
    ax_img.set_title(f"{folder} ▶ {class_names[probs.argmax()]}")
    ax_img.axis('off')

    ax_bar.clear()
    bars = ax_bar.bar(class_names, probs)
    ax_bar.set_ylim(0,1)
    ax_bar.set_ylabel("P")
    ax_bar.set_xticks(range(len(class_names)))
    ax_bar.set_xticklabels(class_names, rotation=45, ha='right')
    for i,p in enumerate(probs):
        ax_bar.text(i, p+0.02, f"{p:.2f}", ha='center')
    plt.suptitle(f"{folder}: image {img_idx+1}/{len(images)}")
    plt.draw()

    return img_idx

if __name__ == "__main__":
    p = argparse.ArgumentParser("Interactive eval (fixed preprocessing)")
    p.add_argument("--checkpoint",  "-l", default=DEFAULT_CHECKPOINT,   help=".pth checkpoint")
    p.add_argument("--image_folder","-i", default=DEFAULT_IMAGE_FOLDER, help="root with class-subfolders")
    p.add_argument("--config",      "-c", default=DEFAULT_CONFIG,       help="training config.ini")
    args = p.parse_args()

    # load config
    cfg = load_config(args.config)
    image_size = cfg.getint("DEFAULT","image_size", fallback=128)

    # build transforms
    val_tf = get_eval_transforms(image_size)

    # device & model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ─── NEW: load checkpoint & strip prefixes ────────────────────────────────
    ckpt = torch.load(args.checkpoint, map_location=device)
    sd = ckpt.get("state_dict", ckpt)
    new_sd = OrderedDict()
    for k, v in sd.items():
        # strip DataParallel "module." prefix if present
        name = k
        if name.startswith("module."):
            name = name[len("module."):]
        # strip our model wrapper "backbone." prefix if present
        if name.startswith("backbone."):
            name = name[len("backbone."):]
        new_sd[name] = v
    # ────────────────────────────────────────────────────────────────────────────

    model_type   = ckpt.get("model_type","CAS-ViT")
    num_classes  = ckpt.get("num_classes", len(ckpt.get("class_names",[])))
    class_names  = ckpt.get("class_names",[f"cls{i}" for i in range(num_classes)])
    input_shape  = ckpt.get("input_shape",(3,image_size,image_size))
    variant      = ckpt.get("variant",None)

    model = build_model(model_type, input_shape, num_classes, variant=variant)
    model.load_state_dict(new_sd)   # now keys line up
    model.to(device).eval()

    # gather images
    data_map = OrderedDict()
    for cls in sorted(os.listdir(args.image_folder)):
        fp = os.path.join(args.image_folder, cls)
        if os.path.isdir(fp):
            imgs = get_image_files(fp)
            if imgs:
                data_map[cls] = imgs
    if not data_map:
        logging.error("No images found under %s", args.image_folder)
        sys.exit(1)

    idx2cls = {i:cls for i,cls in enumerate(data_map.keys())}

    # setup figure
    fig, (ax_img, ax_bar) = plt.subplots(1,2, figsize=(12,6))
    plt.subplots_adjust(bottom=0.15)
    s_ax = fig.add_axes([0.25,0.02,0.5,0.03])
    slider = Slider(s_ax, "Temp", 0.5, 10.0, valinit=1.0)

    current_cls, current_idx = 0, 0
    current_idx = display_image(
        current_cls, current_idx, model, data_map, idx2cls,
        val_tf, class_names, ax_img, ax_bar, slider, device
    )

    slider.on_changed(lambda v: display_image(
        current_cls, current_idx, model, data_map, idx2cls,
        val_tf, class_names, ax_img, ax_bar, slider, device
    ))

    def on_key(evt):
        global current_cls, current_idx
        folder = idx2cls[current_cls]
        n = len(data_map[folder])
        if evt.key == "up":
            current_cls = (current_cls+1) % len(idx2cls)
            current_idx = 0
        elif evt.key == "down":
            current_cls = (current_cls-1) % len(idx2cls)
            current_idx = 0
        elif evt.key == "left":
            current_idx = (current_idx-1) % n
        elif evt.key == "right":
            current_idx = (current_idx+1) % n
        current_idx = display_image(
            current_cls, current_idx, model, data_map, idx2cls,
            val_tf, class_names, ax_img, ax_bar, slider, device
        )

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", lambda e: sys.exit(0))
    plt.show()
