#!/usr/bin/env python3.10
import os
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
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report, precision_score

from models import build_ENetB0, build_MNv2, build_ResNet50, build_MNv3
from cas_vit import build_cas_vit

SAMPLE_LIMIT = 1600  # Maximum number of samples per class for training

def setup_logging(log_level):
    logger = logging.getLogger()
    if logger.hasHandlers():
        logger.handlers.clear()  # Remove any existing handlers.
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(level=numeric_level,
                        format="%(asctime)s - %(levelname)s - %(message)s")
    logging.info("Logging initialized at level: %s", log_level.upper())

def load_config(config_path):
    config = configparser.ConfigParser()
    config.read(config_path)
    logging.info("Loaded config file: %s", config_path)
    return config

def split_dataset(source_dir, train_dir, val_dir, test_dir=None, train_ratio=0.7,
                  val_ratio=0.2, test_ratio=0.1, image_formats=None):
    if test_dir:
        logging.info("Splitting dataset into train, validation, and test sets...")
    else:
        logging.info("Splitting dataset into train and validation sets...")
    classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    logging.info("Found %d classes in dataset.", len(classes))
    for cls in classes:
        cls_path = os.path.join(source_dir, cls)
        images = [f for f in os.listdir(cls_path) if f.split(".")[-1].lower() in image_formats]
        random.shuffle(images)
        if SAMPLE_LIMIT is not None:
            images = images[:SAMPLE_LIMIT]
        n = len(images)
        if test_dir:
            total = train_ratio + val_ratio + test_ratio
            train_ratio_norm = train_ratio / total
            val_ratio_norm = val_ratio / total
            test_ratio_norm = test_ratio / total
            n_train = int(n * train_ratio_norm)
            n_val = int(n * val_ratio_norm)
            train_images = images[:n_train]
            val_images = images[n_train:n_train+n_val]
            test_images = images[n_train+n_val:]
        else:
            n_val = int(n * val_ratio)
            train_images = images[n_val:]
            val_images = images[:n_val]
        for split, split_images in zip(
            (train_dir, val_dir, test_dir) if test_dir else (train_dir, val_dir),
            (train_images, val_images, test_images) if test_dir else (train_images, val_images)
        ):
            split_cls_path = os.path.join(split, cls)
            os.makedirs(split_cls_path, exist_ok=True)
            for img in split_images:
                try:
                    shutil.copy(os.path.join(cls_path, img), split_cls_path)
                except Exception as e:
                    logging.warning("Failed to copy image %s: %s", img, str(e))
                    split_images.remove(img)
    logging.info("Dataset split completed.")

def get_model_summary(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    num_layers = sum(1 for _ in model.modules()) - 1  # Exclude the top-level module.
    summary_str = (
        f"Model Summary: {num_layers} layers, "
        f"Total params: {total_params:,}, "
        f"Trainable params: {trainable_params:,}"
    )
    return summary_str

def build_model(model_type, input_shape, num_classes, fine_tune=False,
                variable_input=False, variant=None, **kwargs):
    logging.info("Building model of type: %s", model_type)
    if model_type == "CAS-ViT":
        variant = variant or "CAS-ViT-M"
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
    return epoch_loss, epoch_acc, epoch_prec, all_preds, all_targets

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
    return epoch_loss, epoch_acc, epoch_prec, all_preds, all_targets

def plot_metrics(epochs, train_losses, val_losses, train_accs, val_accs,
                 train_precs, val_precs, base_folder, class_names, conf_matrix, class_report):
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

    plt.figure(figsize=(8,6))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(base_folder, "confusion_matrix.png"))
    plt.close()

    with open(os.path.join(base_folder, "metrics.txt"), "w") as f:
        f.write("Epoch,Train Loss,Val Loss,Train Accuracy,Val Accuracy,Train Precision,Val Precision\n")
        for i in range(len(epochs)):
            f.write(f"{epochs[i]},{train_losses[i]:.4f},{val_losses[i]:.4f},"
                    f"{train_accs[i]:.4f},{val_accs[i]:.4f},{train_precs[i]:.4f},{val_precs[i]:.4f}\n")
        f.write("\nConfusion Matrix:\n")
        f.write(str(conf_matrix))
        f.write("\n\nClassification Report:\n")
        f.write(class_report)
    logging.info("Metrics and plots saved to folder: %s", base_folder)

def main():
    parser = argparse.ArgumentParser(description="Train Tree Species Classifier with optional advanced augmentation.")
    parser.add_argument("--config", "-c", type=str, default="../config.ini", help="Path to config file")
    parser.add_argument("--load", "-l", type=str, default=None, help="Path to saved model checkpoint for resuming training")
    parser.add_argument("--test", action="store_true", help="Enable creation of a separate test set")
    parser.add_argument("--train_ratio", type=float, default=0.7, help="Train set percentage")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Validation set percentage")
    parser.add_argument("--test_ratio", type=float, default=0.1, help="Test set percentage")
    parser.add_argument("--advanced_augment", action="store_true", help="Enable advanced augmentation methods")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config["DEFAULT"].get("log_level", "INFO"))

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    data_dir = config["DEFAULT"].get("data_dir", "dataset")
    model_output = config["DEFAULT"].get("model_output", "model.pth")
    image_size = int(config["DEFAULT"].get("image_size", 128))
    batch_size = int(config["DEFAULT"].get("batch_size", 32))
    epochs = int(config["DEFAULT"].get("epochs", 20))
    if args.test:
        train_ratio, val_ratio, test_ratio = args.train_ratio, args.val_ratio, args.test_ratio
    else:
        val_ratio = float(config["DEFAULT"].get("val_ratio", 0.2))
        train_ratio = 1 - val_ratio
        test_ratio = 0.0

    fine_tune = config["DEFAULT"].getboolean("fine_tune", False)
    variable_input = config["DEFAULT"].getboolean("variable_input", False)
    augment = config["DEFAULT"].getboolean("augment", True)
    shuffle_data = config["DEFAULT"].getboolean("shuffle", True)
    model_type = config["DEFAULT"].get("model_type", "CAS-ViT")
    image_formats = config["FORMATS"].get("image_formats", "png,jpg,jpeg,tif,tiff").split(",")

    early_stopping = config["TRAINING"].getboolean("use_early_stopping", False)
    early_stopping_patience = int(config["TRAINING"].get("early_stopping_patience", 5))
    early_stopping_monitor = config["TRAINING"].get("early_stopping_monitor", "val_loss")
    early_stopping_mode = config["TRAINING"].get("early_stopping_mode", "min")
    early_stopping_min_delta = float(config["TRAINING"].get("early_stopping_min_delta", 1e-3))

    logging.info("Preparing dataset splits...")
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "validation")
    test_dir = os.path.join(data_dir, "test") if args.test else None
    if not (os.path.exists(train_dir) and os.path.exists(val_dir)) or (args.test and not os.path.exists(test_dir)):
        split_dataset(data_dir, train_dir, val_dir, test_dir, train_ratio, val_ratio, test_ratio, image_formats)

    if args.advanced_augment:
        train_transforms = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.ToTensor(),
        ])
    else:
        train_transforms = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip() if augment else transforms.Lambda(lambda x: x),
            transforms.ToTensor(),
        ])
    val_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    logging.info("Loading datasets...")
    from torchvision import datasets
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transforms)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle_data)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    class_names = train_dataset.classes
    logging.info("Classes found: %s", class_names)

    if args.load is None:
        num_classes = len(class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Using device: %s", device)

    input_shape = (3, image_size, image_size)
    variant = None

    base_folder = os.path.splitext(model_output)[0]
    os.makedirs(base_folder, exist_ok=True)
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
    else:
        logging.info("Building model from scratch...")
        num_classes = len(class_names)
        model = build_model(model_type, input_shape, num_classes, fine_tune=fine_tune,
                            variable_input=variable_input, variant=variant)
    model.to(device)
    logging.info(get_model_summary(model))

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    if early_stopping:
        best_metric = float("inf") if early_stopping_mode == "min" else -float("inf")
    else:
        best_metric = None
    patience_counter = 0

    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []
    train_precisions, val_precisions = [], []

    logging.info("Starting training loop for %d epochs...", epochs)
    for epoch in range(epochs):
        train_loss, train_acc, train_prec, _, _ = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_prec, _, _ = validate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        train_precisions.append(train_prec)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)
        val_precisions.append(val_prec)

        # Print epoch metrics along with succinct patience info
        logging.info("Epoch %d/%d - Train: Loss=%.4f, Acc=%.4f, Prec=%.4f | Val: Loss=%.4f, Acc=%.4f, Prec=%.4f (Patience: %d/%d)",
                     epoch+1, epochs, train_loss, train_acc, train_prec, val_loss, val_acc, val_prec, patience_counter, early_stopping_patience)

        if early_stopping:
            if early_stopping_monitor == "val_loss":
                current_metric = val_loss
            elif early_stopping_monitor == "val_accuracy":
                current_metric = val_acc
            elif early_stopping_monitor == "val_precision":
                current_metric = val_prec
            else:
                current_metric = val_loss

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
                torch.save({"model_type": model_type,
                            "num_classes": num_classes,
                            "input_shape": input_shape,
                            "variant": variant,
                            "class_names": class_names,
                            "state_dict": model.state_dict()},
                           model_output)
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logging.info("Early stopping triggered: %d epochs without improvement.", patience_counter)
                    break
        else:
            torch.save({"model_type": model_type,
                        "num_classes": num_classes,
                        "input_shape": input_shape,
                        "variant": variant,
                        "class_names": class_names,
                        "state_dict": model.state_dict()},
                       model_output)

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
                 train_precisions, val_precisions, base_folder, class_names, conf_matrix, class_report)

    logging.info("Training completed and all plots/metrics saved.")

if __name__ == "__main__":
    main()
