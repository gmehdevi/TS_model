#!/usr/bin/env python3.10
import torch
import torch.nn as nn
import argparse
import os
import shutil
import random
import numpy as np
from collections import OrderedDict
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import datasets, transforms
import logging
from PIL import Image, UnidentifiedImageError
from torchvision.datasets.folder import default_loader  # Import default_loader

from cas_vit import build_cas_vit
from models import build_MNv2, build_MNv3, build_ResNet50, build_ENetB0
from train import build_model

DEFAULT_DATA_DIR = "/mnt/Gabriel/Ortofoto/patches_UHUL/NineSpecies"
DEFAULT_MODEL_PATH = "./Results/OVA.pth"
DEFAULT_IMAGE_SIZE = 128
DEFAULT_BATCH_SIZE = 32
SAMPLE_LIMIT_EVAL = 3000

class SafeImageFolder(datasets.ImageFolder):
    def __init__(self, root, transform=None, target_transform=None, loader=None, is_valid_file=None):
        if loader is None:
            loader = default_loader
        super().__init__(root, transform=transform, target_transform=target_transform, loader=loader, is_valid_file=is_valid_file)
        logging.info("Found %d samples before filtering.", len(self.samples))
        valid_samples = []
        for sample in self.samples:
            path, _ = sample
            try:
                with Image.open(path) as img:
                    img.verify()
                valid_samples.append(sample)
            except Exception as e:
                logging.warning("Removing bad image %s: %s", path, str(e))
        self.samples = valid_samples
        logging.info("Found %d samples after filtering.", len(self.samples))

def load_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        model_type = checkpoint.get("model_type", "CAS-ViT")
        num_classes = checkpoint.get("num_classes", 2)
        input_shape = checkpoint.get("input_shape", (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))
        variant = checkpoint.get("variant", "CAS-ViT-M")
    else:
        state_dict = checkpoint
        model_type = "MNv3"
        num_classes = 2
        input_shape = (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
        variant = None
    model = build_model(model_type, input_shape, num_classes, fine_tune=False, variant=variant)
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        new_state_dict[k.replace("module.", "")] = v
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model

def create_test_dataset(source_dir, test_dir, image_formats, sample_limit=SAMPLE_LIMIT_EVAL):
    if os.path.exists(test_dir) and os.listdir(test_dir):
        logging.info("Test dataset already exists at: %s", test_dir)
        return test_dir

    logging.info("Creating test dataset from unsplit data in %s", source_dir)
    os.makedirs(test_dir, exist_ok=True)
    for cls in os.listdir(source_dir):
        cls_path = os.path.join(source_dir, cls)
        if os.path.isdir(cls_path) and cls.lower() not in ["train", "validation", "test"]:
            dst_cls = os.path.join(test_dir, cls)
            os.makedirs(dst_cls, exist_ok=True)
            images = [f for f in os.listdir(cls_path) if f.split('.')[-1].lower() in image_formats]
            if len(images) > sample_limit:
                images = random.sample(images, sample_limit)
            logging.info("Copying %d images for class '%s' to test dataset.", len(images), cls)
            for img in images:
                src_img = os.path.join(cls_path, img)
                dst_img = os.path.join(dst_cls, img)
                try:
                    shutil.copy(src_img, dst_img)
                except Exception as e:
                    logging.warning("Failed to copy image %s: %s", src_img, str(e))
    logging.info("Test dataset created at: %s", test_dir)
    return test_dir

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=DEFAULT_DATA_DIR, help='Path to dataset root')
    parser.add_argument('--model_path', type=str, default=DEFAULT_MODEL_PATH, help='Path to saved model checkpoint (.pth file)')
    parser.add_argument('--batch_size', type=int, default=DEFAULT_BATCH_SIZE, help='Batch size')
    parser.add_argument('--split', type=str, default='test', help='Dataset split to evaluate (e.g., train, validation, test)')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logging.info("Starting evaluation script.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transforms.Compose([
        transforms.Resize((DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)),
        transforms.ToTensor()
    ])

    if args.split.lower() == "test":
        test_dir = os.path.join(args.data_dir, "test")
        test_dir = create_test_dataset(args.data_dir, test_dir, ["png", "jpg", "jpeg", "tif", "tiff"])
    else:
        test_dir = os.path.join(args.data_dir, args.split)
    logging.info("Using dataset split directory: %s", test_dir)
    
    test_dataset = SafeImageFolder(test_dir, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    class_names = test_dataset.classes
    print("Classes found:", class_names)

    model = load_model(args.model_path, device)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    conf_matrix = confusion_matrix(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    accuracy = np.mean(all_labels == all_preds)

    base_name = os.path.splitext(args.model_path)[0]
    plt.figure(figsize=(8,6))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.savefig(f"{base_name}_confusion.png")
    plt.close()

    report = classification_report(all_labels, all_preds, target_names=class_names)
    with open(f"{base_name}_metrics.txt", "w") as f:
        f.write(f"Accuracy: {accuracy:.4f}\nWeighted F1-Score: {f1:.4f}\n\nClassification Report:\n{report}\n")
    print(f"Accuracy: {accuracy:.4f}\nWeighted F1-Score: {f1:.4f}\n")
    print(report)

if __name__ == "__main__":
    main()
