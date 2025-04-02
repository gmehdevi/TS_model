#!/usr/bin/env python
import os
import sys
# Insert parent directory into sys.path to import modules from there.
sys.path.insert(0, os.path.abspath(".."))

import csv
import argparse
import configparser
import logging
import random
import sys
from collections import Counter, OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report, confusion_matrix
from cas_vit import build_cas_vit
from models import build_ENetB0, build_MNv2, build_MNv3, build_ResNet50
import math

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    datefmt='%H:%M',
    stream=sys.stdout
)

# Global constants
SPECIES_ORDER = [
    "0", "1", "1e", "2", "2e", "3", "3e",
    "4", "4k", "4x", "5", "5e", "6",
    "7", "7e", "8", "9", "9e", "9x"
]
NUM_SPECIES = len(SPECIES_ORDER)
DEFAULT_RESOLUTION = 512

# New parameters: lower and upper limit of samples per folder
SAMPLE_LOWER_LIMIT = 30
SAMPLE_UPPER_LIMIT = 300

ROOT_DIR = "/mnt/Gabriel/Ortofoto/SPTDataset512"
INPUT_CSV = "/mnt/Gabriel/Ortofoto/distribution.csv"

# --------------------------
# Config system functions
# --------------------------
def load_config(config_path):
    config = configparser.ConfigParser()
    config.read(config_path)
    logging.info("Loaded config file: %s", config_path)
    return config

# --------------------------
# Dataset: FolderDistributionCSV
# --------------------------
class FolderDistributionCSV(Dataset):
    """
    Dataset for soft-label species distribution.
    The CSV file must have two columns:
      - folder: relative path (from the dataset root) to a folder containing image patches.
      - labels: a comma-separated list of float values representing the soft-label distribution.
    All images in a folder share the same distribution.
    
    This version enforces lower and upper limits on the number of samples per folder.
    """
    def __init__(self, csv_file, root_dir, num_classes, transform=None, extensions=None):
        self.root_dir = root_dir
        self.transform = transform
        self.num_classes = num_classes
        self.extensions = extensions if extensions is not None else {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        self.samples = []  # List of (relative_image_path, distribution_tensor)
        self._load_from_csv(csv_file)

    def _load_from_csv(self, csv_file):
        logging.info("Parsing dataset from CSV file: %s", csv_file)
        with open(csv_file, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                folder = row["folder"].strip()
                try:
                    distribution = [float(x.strip()) for x in row["labels"].split(",") if x.strip() != ""]
                except Exception as e:
                    logging.warning("Error parsing labels in folder %s: %s; skipping.", folder, e)
                    continue
                if len(distribution) != self.num_classes:
                    logging.warning("Folder %s: distribution length (%d) != NUM_SPECIES (%d); skipping.",
                                    folder, len(distribution), self.num_classes)
                    continue
                total = sum(distribution)
                if total > 0:
                    distribution = [v / total for v in distribution]
                else:
                    distribution = [0.0] * self.num_classes

                folder_path = os.path.join(self.root_dir, folder)
                if not os.path.isdir(folder_path):
                    logging.warning("Folder %s not found; skipping.", folder_path)
                    continue
                images = [f for f in os.listdir(folder_path)
                          if os.path.splitext(f)[1].lower() in self.extensions]
                num_images = len(images)
                if num_images == 0:
                    logging.warning("Folder %s contains no images; skipping.", folder_path)
                    continue

                if num_images < SAMPLE_LOWER_LIMIT:
                    logging.warning("Folder %s has only %d images, below lower limit (%d).",
                                    folder_path, num_images, SAMPLE_LOWER_LIMIT)
                    multiplier = SAMPLE_LOWER_LIMIT // num_images
                    remainder = SAMPLE_LOWER_LIMIT % num_images
                    images = images * multiplier + random.sample(images, remainder)
                elif num_images > SAMPLE_UPPER_LIMIT:
                    logging.warning("Folder %s has %d images, above upper limit (%d).",
                                    folder_path, num_images, SAMPLE_UPPER_LIMIT)
                    images = random.sample(images, SAMPLE_UPPER_LIMIT)
                    
                for fname in images:
                    rel_path = os.path.join(folder, fname)
                    self.samples.append((rel_path, torch.tensor(distribution, dtype=torch.float32)))
        logging.info("Loaded %d samples from CSV file %s.", len(self.samples), csv_file)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rel_path, distribution = self.samples[idx]
        img_path = os.path.join(self.root_dir, rel_path)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, distribution

# --------------------------
# Model Definition: SpeciesDistributionModel
# --------------------------
class SpeciesDistributionModel(nn.Module):
    """
    Model for predicting a soft species distribution.
    Supports multiple architectures (e.g., CAS-ViT, MNv2, MNv3, ResNet50, EfficientNetB0).
    Outputs log-probabilities via log_softmax.
    """
    def __init__(self, model_type, input_shape, num_classes, fine_tune=False, variable_input=False, variant=None, **kwargs):
        super(SpeciesDistributionModel, self).__init__()
        self.model_type = model_type
        if model_type == "CAS-ViT":
            variant = variant or "CAS-ViT-T"
            self.backbone = build_cas_vit(input_shape, num_classes, variant=variant, **kwargs)
        elif model_type == "MNv2":
            from models import build_MNv2
            self.backbone = build_MNv2(num_classes, input_shape=input_shape[1:], variable_input=variable_input, fine_tune=fine_tune, **kwargs)
        elif model_type == "MNv3":
            from models import build_MNv3
            self.backbone = build_MNv3(num_classes, fine_tune=fine_tune, **kwargs)
        elif model_type == "ResNet50":
            from models import build_ResNet50
            self.backbone = build_ResNet50(num_classes, fine_tune=fine_tune, **kwargs)
        elif model_type == "EfficientNetB0":
            from models import build_ENetB0
            self.backbone = build_ENetB0(num_classes, fine_tune=fine_tune, **kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        self.variant = variant

    def forward(self, x, temperature=1.0):
        logits = self.backbone(x)
        return torch.log_softmax(logits / temperature, dim=1)

def get_model_summary(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    num_layers = sum(1 for _ in model.modules()) - 1
    return f"{num_layers} layers, Total params: {total_params:,}, Trainable params: {trainable_params:,}"

# --------------------------
# Evaluation Metrics
# --------------------------
def compute_brier_score(true_probs, pred_probs):
    return np.mean(np.sum((pred_probs - true_probs)**2, axis=1))

def compute_ece(true_hard, pred_probs, num_bins=10):
    confidences = np.max(pred_probs, axis=1)
    predictions = np.argmax(pred_probs, axis=1)
    accuracies = (predictions == true_hard).astype(float)
    ece = 0.0
    bin_edges = np.linspace(0, 1, num_bins+1)
    for i in range(num_bins):
        bin_lower = bin_edges[i]
        bin_upper = bin_edges[i+1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin) if np.sum(in_bin) > 0 else 0
        if prop_in_bin > 0:
            avg_confidence = np.mean(confidences[in_bin])
            avg_accuracy = np.mean(accuracies[in_bin])
            ece += np.abs(avg_confidence - avg_accuracy) * prop_in_bin
    return ece

def compute_kl_div(true_probs, log_pred_probs):
    kl_divs = []
    for i in range(true_probs.shape[0]):
        t = true_probs[i]
        lp = log_pred_probs[i]
        kl_sample = np.sum(t * (np.log(np.where(t==0, 1, t)) - lp))
        kl_divs.append(kl_sample)
    return np.mean(kl_divs)

# --------------------------
# Custom Loss Function (Using CrossEntropyLoss)
# --------------------------
# For ImageFolder datasets, it's standard to use CrossEntropyLoss which expects integer labels.
# Here we use label_smoothing for potential regularization.
def get_loss_function():
    return nn.CrossEntropyLoss(label_smoothing=0.1)

# --------------------------
# Training and Validation Functions
# --------------------------
def train_one_epoch(model, dataloader, criterion, optimizer, device, temperature):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds, all_targets = [], []
    for images, targets in dataloader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(images, temperature=temperature)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += images.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())
    epoch_loss = total_loss / total
    epoch_acc = correct / total
    epoch_prec = precision_score(all_targets, all_preds, average="weighted", zero_division=0)
    epoch_f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)
    return epoch_loss, epoch_acc, epoch_prec, epoch_f1, all_preds, all_targets

def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images, temperature=1.0)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += images.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    epoch_loss = total_loss / total
    epoch_acc = correct / total
    epoch_prec = precision_score(all_targets, all_preds, average="weighted", zero_division=0)
    epoch_f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)
    return epoch_loss, epoch_acc, epoch_prec, epoch_f1, all_preds, all_targets

def plot_metrics(epochs, train_losses, val_losses, train_accs, val_accs,
                 train_precs, val_precs, train_f1s, val_f1s, output_folder, class_names, conf_matrix, class_report):
    os.makedirs(output_folder, exist_ok=True)
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(10,8))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(os.path.join(output_folder, "loss.png"))
    plt.close()

    plt.figure(figsize=(10,8))
    plt.plot(epochs, train_accs, label="Train Accuracy")
    plt.plot(epochs, val_accs, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(os.path.join(output_folder, "accuracy.png"))
    plt.close()

    plt.figure(figsize=(10,8))
    plt.plot(epochs, train_precs, label="Train Precision")
    plt.plot(epochs, val_precs, label="Validation Precision")
    plt.xlabel("Epoch")
    plt.ylabel("Precision")
    plt.legend()
    plt.savefig(os.path.join(output_folder, "precision.png"))
    plt.close()

    plt.figure(figsize=(10,8))
    plt.plot(epochs, train_f1s, label="Train F1")
    plt.plot(epochs, val_f1s, label="Validation F1")
    plt.xlabel("Epoch")
    plt.ylabel("F1 Score")
    plt.legend()
    plt.savefig(os.path.join(output_folder, "f1.png"))
    plt.close()

    plt.figure(figsize=(8,6))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(output_folder, "confusion_matrix.png"))
    plt.close()

    metrics_file = os.path.join(output_folder, "metrics.txt")
    with open(metrics_file, "w") as f:
        f.write("Epoch,Train Loss,Val Loss,Train Accuracy,Val Accuracy,Train Precision,Val Precision,Train F1,Val F1\n")
        for i in range(len(epochs)):
            f.write(f"{epochs[i]},{train_losses[i]:.4f},{val_losses[i]:.4f},"
                    f"{train_accs[i]:.4f},{val_accs[i]:.4f},{train_precs[i]:.4f},{val_precs[i]:.4f},"
                    f"{train_f1s[i]:.4f},{val_f1s[i]:.4f}\n")
        f.write("\nConfusion Matrix:\n")
        f.write(str(conf_matrix))
        f.write("\n\nClassification Report:\n")
        f.write(class_report)
    logging.info("Metrics and plots saved to folder: %s", output_folder)

def main():
    parser = argparse.ArgumentParser(description="Train a soft-label species distribution model using folder-based CSV data with config.")
    parser.add_argument("--config", type=str, default="config_dist.ini", help="Path to config file")
    args = parser.parse_args()

    config = load_config(args.config)
    data_dir = config["DEFAULT"].get("data_dir", ROOT_DIR)
    model_output = config["DEFAULT"].get("model_output", "species_distribution_model.pth")
    resolution = int(config["DEFAULT"].get("image_size", DEFAULT_RESOLUTION))
    batch_size = int(config["DEFAULT"].get("batch_size", 32))
    epochs = int(config["DEFAULT"].get("epochs", 60))
    val_ratio = float(config["DEFAULT"].get("val_ratio", 0.2))
    model_type = config["DEFAULT"].get("model_type", "CAS-ViT")
    fine_tune = config["DEFAULT"].getboolean("fine_tune", False)
    variable_input = config["DEFAULT"].getboolean("variable_input", False)

    # Additional hyperparameters for soft-label management (not used in loss now)
    temperature = float(config["TRAINING"].get("temperature", 1.0))
    lambda_entropy = float(config["TRAINING"].get("lambda_entropy", 0.1))
    lambda_mse = float(config["TRAINING"].get("lambda_mse", 0.5))
    early_stopping_patience = int(config["TRAINING"].get("early_stopping_patience", 10))
    early_stopping_monitor = config["TRAINING"].get("early_stopping_monitor", "val_accuracy")
    early_stopping_mode = config["TRAINING"].get("early_stopping_mode", "max")
    early_stopping_min_delta = float(config["TRAINING"].get("early_stopping_min_delta", 0.0001))

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        transforms.GaussianBlur(kernel_size=3, sigma=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    image_formats = config["FORMATS"].get("image_formats", "png,jpg,jpeg,tif,tiff").split(",")

    logging.info("Using device: %s", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_dataset = FolderDistributionCSV(
        csv_file=config["DEFAULT"].get("csv", INPUT_CSV),
        root_dir=data_dir,
        num_classes=NUM_SPECIES,
        transform=train_transform,
        extensions=set([f".{ext.strip()}" for ext in image_formats])
    )
    num_samples = len(full_dataset)
    logging.info("Full dataset contains %d samples.", num_samples)
    
    # For ImageFolder (or folder CSV) the labels are provided as a distribution.
    # For training with CrossEntropyLoss we need integer labels.
    # Here we convert by taking the argmax of each distribution.
    new_samples = []
    for path, dist in full_dataset.samples:
        new_samples.append((path, torch.argmax(dist).item()))
    full_dataset.samples = new_samples

    # Create uniform sample weights.
    sample_weights = [1.0 for _ in full_dataset.samples]
    
    indices = list(range(num_samples))
    random.shuffle(indices)
    split_point = int((1 - val_ratio) * num_samples)
    train_indices = indices[:split_point]
    val_indices = indices[split_point:]
    
    train_sample_weights = [sample_weights[i] for i in train_indices]
    sampler = WeightedRandomSampler(train_sample_weights, num_samples=len(train_sample_weights), replacement=True)

    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    # Use validation transform for the validation dataset.
    full_dataset.transform = val_transform
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    logging.info("Dataset: %d training samples, %d validation samples", len(train_dataset), len(val_dataset))

    input_shape = (3, resolution, resolution)
    model = SpeciesDistributionModel(model_type, input_shape, num_classes=NUM_SPECIES, fine_tune=fine_tune, variable_input=variable_input)
    model.to(device)
    logging.info("Model built: %s", get_model_summary(model))

    # Use standard CrossEntropyLoss with label smoothing.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=float(config["DEFAULT"].get("lr", 1e-3)))

    best_metric = -float("inf") if early_stopping_mode.lower() == "max" else float("inf")
    patience_counter = 0
    best_checkpoint = None

    epochs_list = []
    train_losses, val_losses = [], []
    train_f1s, val_f1s = [], []
    train_accs, val_accs = [], []
    train_precs, val_precs = [], []

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc, tr_prec, tr_f1, train_preds, train_targets = train_one_epoch(model, train_loader, criterion, optimizer, device, temperature)
        vl_loss, vl_acc, vl_prec, vl_f1, val_preds, val_targets = validate(model, val_loader, criterion, device)
        epochs_list.append(epoch)
        train_losses.append(tr_loss)
        val_losses.append(vl_loss)
        train_f1s.append(tr_f1)
        val_f1s.append(vl_f1)
        train_accs.append(tr_acc)
        val_accs.append(vl_acc)
        train_precs.append(tr_prec)
        val_precs.append(vl_prec)
        
        logging.info("Epoch %d/%d - Train: Loss=%.4f, Acc=%.4f, Prec=%.4f, F1=%.4f | Val: Loss=%.4f, Acc=%.4f, Prec=%.4f, F1=%.4f (Patience: %d/%d)",
                     epoch, epochs, tr_loss, tr_acc, tr_prec, tr_f1,
                     vl_loss, vl_acc, vl_prec, vl_f1, patience_counter + 1, early_stopping_patience)

        # Early stopping logic.
        if early_stopping_monitor.lower() == "val_loss":
            current_metric = vl_loss
        elif early_stopping_monitor.lower() in ["val_accuracy", "val_acc"]:
            current_metric = vl_acc
        elif early_stopping_monitor.lower() == "val_f1":
            current_metric = vl_f1
        elif early_stopping_monitor.lower() == "val_precision":
            current_metric = vl_prec
        elif early_stopping_monitor.lower() == "val_recall":
            current_metric = vl_prec
        else:
            current_metric = vl_f1

        improvement = False
        if early_stopping_mode.lower() == "max":
            if current_metric > best_metric + early_stopping_min_delta:
                improvement = True
        else:
            if current_metric < best_metric - early_stopping_min_delta:
                improvement = True

        if improvement:
            best_metric = current_metric
            patience_counter = 0
            best_checkpoint = {
                "model_type": model_type,
                "num_classes": NUM_SPECIES,
                "input_shape": input_shape,
                "variant": model.variant,
                "class_names": SPECIES_ORDER,
                "state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict()
            }
            torch.save(best_checkpoint, model_output)
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                logging.info("Early stopping triggered: %d epochs without improvement.", patience_counter)
                break

    if best_checkpoint is not None:
        torch.save(best_checkpoint, model_output)
        logging.info("Final checkpoint saved.")
    else:
        logging.info("No checkpoint was saved during training.")

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    conf_matrix = confusion_matrix(all_labels, all_preds)
    class_report = classification_report(all_labels, all_preds, target_names=train_dataset.classes)

    base_folder = os.path.splitext(model_output)[0]
    os.makedirs(base_folder, exist_ok=True)
    plot_metrics(epochs_list, train_losses, val_losses, train_accs, val_accs,
                 train_precs, val_precs, train_f1s, val_f1s, base_folder, train_dataset.classes, conf_matrix, class_report)

    logging.info("Training completed and all plots/metrics saved.")

if __name__ == "__main__":
    main()
