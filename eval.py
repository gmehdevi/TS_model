#!/usr/bin/env python3.10
import torch
import torch.nn as nn
import argparse
import os
import numpy as np
from collections import OrderedDict
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import datasets, transforms

from cas_vit import build_cas_vit
from mnv2 import build_MNv2, build_MNv3
from ENetB0 import build_ENetB0
from ResNet50 import build_ResNet50

DEFAULT_DATA_DIR = "/mnt/Gabriel/Ortofoto/patches_UHUL/BinaryBorovice"
DEFAULT_MODEL_PATH = "../MNV2BBorovice.pth"
DEFAULT_IMAGE_SIZE = 128
DEFAULT_BATCH_SIZE = 32

def build_model(model_type, input_shape, num_classes, fine_tune=False, variable_input=False, variant=None, **kwargs):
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
    elif model_type == "MobileNetV3":
        return build_MNv2(num_classes, fine_tune=fine_tune, **kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

def load_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    model_type = checkpoint.get("model_type", "CAS-ViT")
    num_classes = checkpoint.get("num_classes", 2)
    input_shape = checkpoint.get("input_shape", (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))
    variant = checkpoint.get("variant", "CAS-ViT-M")
    model = build_model(model_type, input_shape, num_classes, fine_tune=False, variant=variant)
    new_state_dict = OrderedDict()
    for k, v in checkpoint["state_dict"].items():
        name = k.replace("module.", "")
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=DEFAULT_DATA_DIR, help='Path to dataset')
    parser.add_argument('--model_path', type=str, default=DEFAULT_MODEL_PATH, help='Path to saved model checkpoint (.pth file)')
    parser.add_argument('--batch_size', type=int, default=DEFAULT_BATCH_SIZE, help='Batch size')
    parser.add_argument('--split', type=str, default='validation', help='Dataset split to evaluate (e.g., train, validation, test)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transforms.Compose([
        transforms.Resize((DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)),
        transforms.ToTensor()
    ])

    test_dir = os.path.join(args.data_dir, args.split)
    test_dataset = datasets.ImageFolder(test_dir, transform=transform)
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
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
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
