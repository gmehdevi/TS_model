#!/usr/bin/env python

import sys
import os

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import random
import shutil
import configparser
import logging
import argparse
from collections import OrderedDict, defaultdict

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, utils
from sklearn.metrics import confusion_matrix, classification_report, precision_score, f1_score

from models import build_ENetB0, build_MNv2, build_ResNet50, build_MNv3
from cas_vit import build_cas_vit

from PIL import Image, ImageOps

SAMPLE_LIMIT = 5000

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    datefmt='%H:%M',
)

def load_config(config_path):
    config = configparser.ConfigParser()
    config.read(config_path)
    logging.info("Loaded config file: %s", config_path)
    return config

def split_dataset(source_dir, train_dir, val_dir, test_dir=None, train_ratio=0.7,
                  val_ratio=0.2, test_ratio=0.1, image_formats=None):
    logging.info("Splitting dataset into train and validation sets...")
    classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    logging.info("Found %d classes in dataset.", len(classes))
    logging.info("Classes: %s", classes)
    for cls in classes:
        cls_path = os.path.join(source_dir, cls)
        images = [f for f in os.listdir(cls_path) if f.split(".")[-1].lower() in image_formats]
        if not images:
            logging.warning("Skipping class %s (no images with allowed formats).", cls)
            continue
        random.shuffle(images)
        if SAMPLE_LIMIT is not None:
            images = images[:SAMPLE_LIMIT]
        n = len(images)
        n_val = int(n * val_ratio)
        train_images = images[n_val:]
        val_images = images[:n_val]
        for split, split_images in zip((train_dir, val_dir), (train_images, val_images)):
            if not split_images:
                continue
            split_cls_path = os.path.join(split, cls)
            os.makedirs(split_cls_path, exist_ok=True)
            for img in split_images:
                try:
                    shutil.copy(os.path.join(cls_path, img), split_cls_path)
                except Exception as e:
                    logging.warning("Failed to copy image %s: %s", img, str(e))
    logging.info("Dataset split completed.")
    # Clean up any empty class directories created previously
    for split_root in filter(None, (train_dir, val_dir, test_dir)):
        if not os.path.isdir(split_root):
            continue
        for cls in os.listdir(split_root):
            cls_dir = os.path.join(split_root, cls)
            if not os.path.isdir(cls_dir):
                continue
            if not any(os.path.isfile(os.path.join(cls_dir, f)) for f in os.listdir(cls_dir)):
                shutil.rmtree(cls_dir, ignore_errors=True)


def split_contains_data(split_dir, image_formats):
    if not os.path.isdir(split_dir):
        return False
    has_any = False
    for cls in os.listdir(split_dir):
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        files = [
            f for f in os.listdir(cls_dir)
            if os.path.splitext(f)[1].lower().lstrip('.') in image_formats
        ]
        if not files:
            return False
        has_any = True
    return has_any


def ensure_dataset_splits(source_dir, train_dir, val_dir, test_dir, train_ratio,
                          val_ratio, test_ratio, image_formats):
    def cleanup():
        for path in filter(None, (train_dir, val_dir, test_dir)):
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)

    train_ok = split_contains_data(train_dir, image_formats)
    val_ok = split_contains_data(val_dir, image_formats)
    test_ok = True if test_dir is None else split_contains_data(test_dir, image_formats)

    if not (train_ok and val_ok and test_ok):
        logging.info("Detected malformed or missing split directories. Rebuilding splits...")
        cleanup()
        split_dataset(
            source_dir, train_dir, val_dir, test_dir,
            train_ratio, val_ratio, test_ratio, image_formats
        )

def get_model_summary(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    num_layers = sum(1 for _ in model.modules()) - 1
    return f"Model Summary: {num_layers} layers, Total params: {total_params:,}, Trainable params: {trainable_params:,}"

def build_model(model_type, input_shape, num_classes, fine_tune=False,
                variable_input=False, variant=None, **kwargs):
    logging.info("Building model of type: %s", model_type)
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

### For consistency we do not apply any per–patch normalization here.
def resize_and_pad(image, target_size):
    w, h = image.size
    scale_factor = target_size / max(w, h)
    new_w = int(w * scale_factor)
    new_h = int(h * scale_factor)
    try:
        resample_method = Image.Resampling.LANCZOS
    except AttributeError:
        resample_method = Image.LANCZOS
    image = image.resize((new_w, new_h), resample_method)
    delta_w = target_size - new_w
    delta_h = target_size - new_h
    padding = (delta_w // 2, delta_h // 2, delta_w - (delta_w // 2), delta_h - (delta_h // 2))
    new_image = ImageOps.expand(image, padding)
    return new_image

def random_resize_and_pad(image, target_size, scale_range=(0.8, 1.0)):
    w, h = image.size
    scale = random.uniform(*scale_range)
    scale_factor = (target_size * scale) / max(w, h)
    new_w = int(w * scale_factor)
    new_h = int(h * scale_factor)
    try:
        resample_method = Image.Resampling.LANCZOS
    except AttributeError:
        resample_method = Image.LANCZOS
    image = image.resize((new_w, new_h), resample_method)
    delta_w = target_size - new_w
    delta_h = target_size - new_h
    padding = (delta_w // 2, delta_h // 2, delta_w - (delta_w // 2), delta_h - (delta_h // 2))
    new_image = ImageOps.expand(image, padding)
    return new_image

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    epoch_prec = precision_score(all_targets, all_preds, average="weighted", zero_division=0)
    epoch_f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)
    return epoch_loss, epoch_acc, epoch_prec, epoch_f1, all_preds, all_targets

def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    epoch_prec = precision_score(all_targets, all_preds, average="weighted", zero_division=0)
    epoch_f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)
    return epoch_loss, epoch_acc, epoch_prec, epoch_f1, all_preds, all_targets

def plot_metrics(epochs, train_losses, val_losses, train_accs, val_accs,
                 train_precs, val_precs, train_f1s, val_f1s, base_folder, class_names, conf_matrix, class_report):
    plt.figure(figsize=(10,8))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(os.path.join(base_folder, "loss.png"))
    plt.close()

    plt.figure(figsize=(10,8))
    plt.plot(epochs, train_accs, label="Train Accuracy")
    plt.plot(epochs, val_accs, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(os.path.join(base_folder, "accuracy.png"))
    plt.close()

    plt.figure(figsize=(10,8))
    plt.plot(epochs, train_precs, label="Train Precision")
    plt.plot(epochs, val_precs, label="Validation Precision")
    plt.xlabel("Epoch")
    plt.ylabel("Precision")
    plt.legend()
    plt.savefig(os.path.join(base_folder, "precision.png"))
    plt.close()

    plt.figure(figsize=(10,8))
    plt.plot(epochs, train_f1s, label="Train F1")
    plt.plot(epochs, val_f1s, label="Validation F1")
    plt.xlabel("Epoch")
    plt.ylabel("F1 Score")
    plt.legend()
    plt.savefig(os.path.join(base_folder, "f1.png"))
    plt.close()

    plt.figure(figsize=(8,6))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(base_folder, "confusion_matrix.png"))
    plt.close()

    with open(os.path.join(base_folder, "metrics.txt"), "w") as f:
        f.write("Epoch,Train Loss,Val Loss,Train Accuracy,Val Accuracy,Train Precision,Val Precision,Train F1,Val F1\n")
        for i in range(len(epochs)):
            f.write(f"{epochs[i]},{train_losses[i]:.4f},{val_losses[i]:.4f},"
                    f"{train_accs[i]:.4f},{val_accs[i]:.4f},{train_precs[i]:.4f},{val_precs[i]:.4f},"
                    f"{train_f1s[i]:.4f},{val_f1s[i]:.4f}\n")
        f.write("\nConfusion Matrix:\n")
        f.write(str(conf_matrix))
        f.write("\n\nClassification Report:\n")
        f.write(class_report)
    logging.info("Metrics and plots saved to folder: %s", base_folder)

def main():
    parser = argparse.ArgumentParser(description="Train Tree Species Classifier with multi-scale variable input handling.")
    parser.add_argument("--config", "-c", type=str, default="config.ini", help="Path to config file")
    parser.add_argument("--load", "-l", type=str, default=None, help="Path to checkpoint for resuming training")
    parser.add_argument("--test", action="store_true", help="Enable creation of a separate test set")
    parser.add_argument("--train_ratio", type=float, default=0.7, help="Train set percentage")
    parser.add_argument("--val_ratio", type=float, default=0.3, help="Validation set percentage")
    parser.add_argument("--test_ratio", type=float, default=0.1, help="Test set percentage")
    parser.add_argument("--sample_limit", type=int, default=1000, help="Maximum number of samples per class for evaluation")
    args = parser.parse_args()

    config = load_config(args.config)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    data_dir = config["DEFAULT"].get("data_dir", "dataset")
    model_output = config["DEFAULT"].get("model_output", "model.pth")
    image_size = int(config["DEFAULT"].get("image_size", 256))
    batch_size = int(config["DEFAULT"].get("batch_size", 32))
    epochs = int(config["DEFAULT"].get("epochs", 60))
    learning_rate = float(config["DEFAULT"].get("learning_rate", 0.001))
    
    if args.test:
        train_ratio, val_ratio, test_ratio = args.train_ratio, args.val_ratio, args.test_ratio
    else:
        val_ratio = float(config["DEFAULT"].get("val_ratio", 0.3))
        train_ratio = 1 - val_ratio
        test_ratio = 0.0

    fine_tune = config["DEFAULT"].getboolean("fine_tune", False)
    variable_input = config["DEFAULT"].getboolean("variable_input", False)
    shuffle_data = config["DEFAULT"].getboolean("shuffle", True)
    model_type = config["DEFAULT"].get("model_type", "CAS-ViT")
    
    image_formats = ["png", "jpg", "jpeg", "tif", "tiff"]

    training_cfg = config["TRAINING"] if config.has_section("TRAINING") else config["DEFAULT"]
    early_stopping = training_cfg.getboolean("use_early_stopping", True)
    early_stopping_patience = int(training_cfg.get("early_stopping_patience", 15))
    early_stopping_monitor = training_cfg.get("early_stopping_monitor", "val_accuracy")
    early_stopping_mode = training_cfg.get("early_stopping_mode", "max")
    early_stopping_min_delta = float(training_cfg.get("early_stopping_min_delta", 0.0001))
    if early_stopping_monitor in ["val_accuracy", "val_acc"]:
        if early_stopping_mode != "max":
            logging.warning("Monitoring %s; switching early_stopping_mode to 'max'.", early_stopping_monitor)
            early_stopping_mode = "max"

    logging.info("Preparing dataset splits...")
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "validation")
    test_dir_path = os.path.join(data_dir, "test") if args.test else None
    ensure_dataset_splits(
        data_dir, train_dir, val_dir, test_dir_path,
        train_ratio, val_ratio, test_ratio, image_formats
    )

    train_dataset = datasets.ImageFolder(train_dir)
    
    if variable_input:
        train_transforms = transforms.Compose([
            transforms.Lambda(lambda img: random_resize_and_pad(img, target_size=image_size, scale_range=(0.8, 1.0))),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.GaussianBlur(kernel_size=3, sigma=0.1),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        val_transforms = transforms.Compose([
            transforms.Lambda(lambda img: resize_and_pad(img, target_size=image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
    else:
        train_transforms = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.GaussianBlur(kernel_size=3, sigma=0.1),
            # transforms.RandomRotation(degrees=180),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        val_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    logging.info("Loading datasets...")
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transforms)
    train_dataset = sample_equal_dataset(train_dataset, args.sample_limit)
    val_dataset = sample_equal_dataset(val_dataset, args.sample_limit)

    logging.info("Train dataset size: %d", len(train_dataset))
    logging.info("Validation dataset size: %d", len(val_dataset))
    logging.info("Classes order: %s", train_dataset.classes)


    # Save a training sample grid (32 images) to verify transform outputs.
    sample_indices = random.sample(range(len(train_dataset)), 32)
    sample_images = [train_dataset[i][0] for i in sample_indices]
    grid_img = utils.make_grid(sample_images, nrow=8, padding=2, normalize=True)
    base_folder = os.path.splitext(model_output)[0]
    os.makedirs(base_folder, exist_ok=True)
    sample_save_path = os.path.join(base_folder, "sample_transforms.png")
    plt.figure(figsize=(12,12))
    plt.imshow(np.transpose(grid_img.cpu().numpy(), (1,2,0)))
    plt.axis("off")
    plt.savefig(sample_save_path, bbox_inches="tight")
    plt.close()
    logging.info("Saved sample transformed images to: %s", sample_save_path)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle_data)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    class_names = train_dataset.classes

    if args.load is None:
        num_classes = len(class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Using device: %s", device)

    input_shape = (3, image_size, image_size)
    variant = None
    model_output = os.path.join(base_folder, "model.pth")

    if args.load is not None:
        logging.info("Resuming training from checkpoint: %s", args.load)
        checkpoint = torch.load(args.load, map_location=device)
        model_type = checkpoint.get("model_type", model_type)
        num_classes = checkpoint.get("num_classes", len(class_names))
        input_shape = checkpoint.get("input_shape", input_shape)
        variant = checkpoint.get("variant", None)
        if model_type == "CAS-ViT":
            from cas_vit import build_cas_vit
            model = build_cas_vit(input_shape, num_classes, variant=variant)
        else:
            model = build_model(model_type, input_shape, num_classes, fine_tune=fine_tune,
                                variable_input=variable_input, variant=variant)
        new_state_dict = OrderedDict()
        for k, v in checkpoint["state_dict"].items():
            new_state_dict[k.replace("module.", "")] = v
        model.load_state_dict(new_state_dict)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    else:
        logging.info("Building model from scratch...")
        num_classes = len(class_names)
        model = build_model(model_type, input_shape, num_classes, fine_tune=fine_tune,
                            variable_input=variable_input, variant=variant)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    model.to(device)
    logging.info(get_model_summary(model))

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                           patience=5, factor=0.5, verbose=True)

    if early_stopping:
        best_metric = float("inf") if early_stopping_mode == "min" else -float("inf")
    else:
        best_metric = None
    patience_counter = 0

    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []
    train_precisions, val_precisions = [], []
    train_f1s, val_f1s = [], []

    logging.info("Starting training loop for %d epochs...", epochs)
    for epoch in range(epochs):
        train_loss, train_acc, train_prec, train_f1, _, _ = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_prec, val_f1, _, _ = validate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        train_precisions.append(train_prec)
        train_f1s.append(train_f1)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)
        val_precisions.append(val_prec)
        val_f1s.append(val_f1)

        logging.info("Epoch %d/%d - Train: Loss=%.4f, Acc=%.4f, Prec=%.4f, F1=%.4f | Val: Loss=%.4f, Acc=%.4f, Prec=%.4f, F1=%.4f (Patience: %d/%d)",
                     epoch+1, epochs, train_loss, train_acc, train_prec, train_f1,
                     val_loss, val_acc, val_prec, val_f1,
                     patience_counter + 1, early_stopping_patience)

        scheduler.step(val_loss)

        if early_stopping:
            if early_stopping_monitor == "val_loss":
                current_metric = val_loss
            elif early_stopping_monitor in ["val_accuracy", "val_acc"]:
                current_metric = val_acc
            elif early_stopping_monitor == "val_precision":
                current_metric = val_prec
            elif early_stopping_monitor == "val_f1":
                current_metric = val_f1
            else:
                current_metric = val_f1

            improvement = False
            if early_stopping_mode == "min":
                if current_metric < best_metric - early_stopping_min_delta:
                    improvement = True
            elif early_stopping_mode == "max":
                if current_metric > best_metric + early_stopping_min_delta:
                    improvement = True

            if improvement:
                best_metric = current_metric
                patience_counter = 0
                torch.save({
                    "model_type": model_type,
                    "num_classes": num_classes,
                    "input_shape": input_shape,
                    "variant": variant,
                    "class_names": class_names,
                    "state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict()
                }, model_output)
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logging.info("Early stopping triggered: %d epochs without improvement.", patience_counter)
                    break
        else:
            torch.save({
                "model_type": model_type,
                "num_classes": num_classes,
                "input_shape": input_shape,
                "variant": variant,
                "class_names": class_names,
                "state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict()
            }, model_output)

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
    class_report = classification_report(all_labels, all_preds, target_names=class_names)

    epochs_range = list(range(1, len(train_losses) + 1))
    plot_metrics(epochs_range, train_losses, val_losses, train_accuracies, val_accuracies,
                 train_precisions, val_precisions, train_f1s, val_f1s, base_folder, class_names, conf_matrix, class_report)

    logging.info("Training completed and all plots/metrics saved.")

if __name__ == "__main__":
    main()
