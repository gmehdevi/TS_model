#!/usr/bin/env python3.10
import torch
import torch.nn as nn
import argparse
import os
import shutil
import random
import logging
from collections import OrderedDict, defaultdict
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import datasets, transforms
from PIL import Image, UnidentifiedImageError
from torchvision.datasets.folder import default_loader, IMG_EXTENSIONS

from cas_vit import build_cas_vit
from models import build_MNv2, build_MNv3, build_ResNet50, build_ENetB0
from train import build_model

# Global defaults and mappings
DEFAULT_DATA_DIR = "/mnt/Gabriel/Ortofoto/patches_UHUL/BinaryDs"
DEFAULT_MODEL_PATH = "multihead_model.pth"
DEFAULT_IMAGE_SIZE = 128
DEFAULT_BATCH_SIZE = 32
SAMPLE_LIMIT_EVAL = 3000
CHECKPOINT_DIR_DEFAULT = "/home/pheuw/Desktop/TreeSpecies/TS_model/BinaryDs"
DATA_DIR_DEFAULT = "/mnt/Gabriel/Ortofoto/patches_UHUL/BinaryDs"

DATASET_CLASSES_ORDER = [
    "Borovice128_binary",
    "Buk128_binary",
    "Dub128_binary",
    "Jasan128_binary",
    "JedleBelokora128_binary",
    "Modriny128_binary",
    "Nine128_binary",
    "Olse128_binary",
    "Smrk128_binary"
]
MODEL_FILENAME_MAPPING = {
    "Borovice": "Borovice128_binary",
    "Buk": "Buk128_binary",
    "Dub": "Dub128_binary",
    "Jasan": "Jasan128_binary",
    "Jedle": "JedleBelokora128_binary",
    "Modriny": "Modriny128_binary",
    "Nine": "Nine128_binary",
    "Olse": "Olse128_binary",
    "Smrk": "Smrk128_binary"
}

SAMPLE_LIMIT_TRAIN = 1000

def setup_logging(log_level):
    logger = logging.getLogger()
    if logger.hasHandlers():
        logger.handlers.clear()
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(level=numeric_level,
                        format="%(asctime)s - %(levelname)s - %(message)s")
    logging.info("Logging initialized at level: %s", log_level.upper())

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
            images = [f for f in os.listdir(cls_path) if f.split('.')[-1].lower() in IMG_EXTENSIONS]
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

class SafeImageFolder(datasets.ImageFolder):
    def __init__(self, root, transform=None, target_transform=None, loader=None, is_valid_file=None):
        if loader is None:
            loader = default_loader
        super().__init__(root, transform=transform, target_transform=target_transform,
                         loader=loader, is_valid_file=is_valid_file)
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

def sample_equal_dataset(dataset, sample_limit):
    class_samples = defaultdict(list)
    for sample in dataset.samples:
        path, label = sample
        class_samples[label].append(sample)
    new_samples = []
    for label, samples in class_samples.items():
        if len(samples) > sample_limit:
            new_samples.extend(random.sample(samples, sample_limit))
        else:
            new_samples.extend(samples)
    dataset.samples = new_samples
    return dataset

def load_individual_model(ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location=device)
    model_type = checkpoint.get("model_type", "MNv3")
    num_classes = 2 if model_type == "MNv3" else 1
    input_shape = checkpoint.get("input_shape", (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))
    variant = checkpoint.get("variant", None)
    model = build_model(model_type, input_shape, num_classes, fine_tune=False, variant=variant)
    new_state_dict = OrderedDict()
    for k, v in checkpoint["state_dict"].items():
        new_state_dict[k.replace("module.", "")] = v
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model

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

def extract_backbone_and_head(model, device):
    dummy = torch.randn(1, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE).to(device)
    feat = model.features(dummy)
    if feat.dim() == 4:
        _, C, H, W = feat.shape
        if H != 1 or W != 1:
            backbone = nn.Sequential(model.features, nn.AdaptiveAvgPool2d((1, 1)))
        else:
            backbone = model.features
    else:
        backbone = model.features
    head = model.classifier
    return backbone, head

class MultiHeadFineTuningModel(nn.Module):
    def __init__(self, backbone, heads):
        super(MultiHeadFineTuningModel, self).__init__()
        self.backbone = backbone
        self.heads = nn.ModuleList(heads)
        self.temperature = nn.Parameter(torch.ones(1))
    def forward(self, x):
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        outputs = [head(features) for head in self.heads]
        logits = torch.cat(outputs, dim=1)
        logits = logits / self.temperature
        return logits

def build_multihead_model(ckpt_dir, device):
    ordered_ckpt_paths = []
    for cls in DATASET_CLASSES_ORDER:
        expected_filename = "model.pth"
        cp_path = os.path.join(ckpt_dir, cls, expected_filename)
        if not os.path.isfile(cp_path):
            raise FileNotFoundError(f"Checkpoint file {cp_path} not found for class {cls}")
        ordered_ckpt_paths.append(cp_path)
    logging.info("Found %d checkpoints for multi-head model.", len(ordered_ckpt_paths))
    first_model = load_individual_model(ordered_ckpt_paths[0], device)
    backbone, _ = extract_backbone_and_head(first_model, device)
    for param in backbone.parameters():
        param.requires_grad = False
    heads = []
    for cp_path in ordered_ckpt_paths:
        model = load_individual_model(cp_path, device)
        _, head = extract_backbone_and_head(model, device)
        heads.append(head)
        logging.info("Loaded head from: %s", cp_path)
    multihead_model = MultiHeadFineTuningModel(backbone, heads)
    return multihead_model

def train_joint(model, train_loader, criterion, optimizer, device, epochs):
    model.train()
    for epoch in range(epochs):
        running_loss, correct, total = 0.0, 0, 0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += images.size(0)
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        logging.info("Joint Fine-Tuning Epoch %d/%d: Loss=%.4f, Acc=%.4f", epoch+1, epochs, epoch_loss, epoch_acc)

def main():
    parser = argparse.ArgumentParser(description="Evaluate model on a split (test or validation).")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR, help="Path to dataset root")
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH, help="Path to saved model checkpoint (.pth file)")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate (e.g., train, validation, test)")
    parser.add_argument("--multihead", action="store_true", help="Flag to indicate model is multi-head")
    parser.add_argument("--ckpt_dir", type=str, default=CHECKPOINT_DIR_DEFAULT, help="Directory containing individual binary classifier folders (for multi-head model)")
    parser.add_argument("--sample_limit", type=int, default=1000, help="Maximum number of samples per class for evaluation")
    parser.add_argument("--log_level", type=str, default="INFO", help="Logging level")
    args = parser.parse_args()

    setup_logging(args.log_level)
    logging.info("Starting evaluation script.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize((DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)),
        transforms.ToTensor()
    ])
    split_dir = os.path.join(args.data_dir, args.split)
    if args.split.lower() == "test" and (not os.path.exists(split_dir) or not os.listdir(split_dir)):
        split_dir = create_test_dataset(args.data_dir, split_dir, ["png", "jpg", "jpeg", "tif", "tiff"])
    logging.info("Using dataset split directory: %s", split_dir)
    test_dataset = SafeImageFolder(split_dir, transform=transform)
    test_dataset = sample_equal_dataset(test_dataset, args.sample_limit)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    class_names = test_dataset.classes
    target_names = DATASET_CLASSES_ORDER if args.multihead else class_names
    print("Classes found:", class_names)
    if args.multihead:
        model = build_multihead_model(args.ckpt_dir, device)
        state_dict = torch.load(args.model_path, map_location=device)
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_state_dict[k.replace("module.", "")] = v
        model.load_state_dict(new_state_dict)
    else:
        model = load_model(args.model_path, device)
    model.to(device)
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            if args.multihead:
                # For multi-head, apply sigmoid to get probabilities
                outputs = torch.sigmoid(outputs)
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
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.savefig(f"{base_name}_confusion.png")
    plt.close()
    report = classification_report(all_labels, all_preds, target_names=target_names)
    with open(f"{base_name}_metrics.txt", "w") as f:
        f.write(f"Accuracy: {accuracy:.4f}\nWeighted F1-Score: {f1:.4f}\n\nClassification Report:\n{report}\n")
    print(f"Accuracy: {accuracy:.4f}\nWeighted F1-Score: {f1:.4f}\n")
    print(report)

if __name__ == "__main__":
    main()
