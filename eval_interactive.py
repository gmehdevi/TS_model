#!/usr/bin/env python3
import argparse
import os
from collections import OrderedDict

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

from models import build_ENetB0, build_MNv2, build_ResNet50, build_MNv3
from cas_vit import build_cas_vit

import sys

DEFAULT_CHECKPOINT = "TS_model/SpeciesDistributionTemp512.pth"
DEFAULT_IMAGE_FOLDER = "/mnt/Gabriel/Ortofoto/vls_test_patches"
# DEFAULT_IMAGE_FOLDER = "/mnt/Gabriel/Ortofoto/patches_UHUL/NewDsRedo/validation"
DEFAULT_IMAGE_SIZE = 256

def build_model(model_type, input_shape, num_classes, fine_tune=False,
                variable_input=False, variant=None, **kwargs):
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

def load_checkpoint(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    return checkpoint

def preprocess_image(image_path, image_size):
    """
    Load an image from disk, convert to RGB, resize to image_size x image_size,
    and then convert to tensor and normalize with mean=0.5, std=0.5.
    """
    image = Image.open(image_path).convert('RGB')
    image = image.resize((image_size, image_size))
    
    # Apply the transform which only does the normalization inside Compose
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)  # Normalization after converting to tensor
    ])
    
    return transform(image)

def get_image_files(folder, extensions=('jpg', 'jpeg', 'png', 'tif', 'tiff')):
    files = [os.path.join(folder, f) for f in os.listdir(folder)
             if f.lower().endswith(extensions)]
    files.sort()
    return files

# Global variables to store the current raw logits and temperature
current_logits = None
current_temperature = 1.0

def display_image(label_idx, img_idx, model, images_labeled, index_to_label,
                  image_size, class_names, ax_img, ax_bar, slider):
    global current_logits, current_temperature
    folder = index_to_label[label_idx]
    images = images_labeled[folder]
    img_idx = img_idx % len(images)
    image_path = images[img_idx]

    ax_img.clear()
    ax_bar.clear()

    image_tensor = preprocess_image(image_path, image_size)
    input_tensor = image_tensor.unsqueeze(0).to(device)

    # Store raw logits for temperature scaling
    with torch.no_grad():
        current_logits = model(input_tensor)  # raw logits
    current_temperature = slider.val
    probabilities = F.softmax(current_logits / current_temperature, dim=1).cpu().numpy()[0]

    # Display the image.
    img = np.array(Image.open(image_path).convert('RGB'))
    ax_img.imshow(img)
    ax_img.axis('off')
    predicted_label = class_names[np.argmax(probabilities)]
    ax_img.set_title(f"{os.path.basename(image_path)} - Predicted: {predicted_label}")

    # Plot softmax probabilities.
    bars = ax_bar.bar(class_names, probabilities, color='skyblue')
    ax_bar.set_ylim([0, 1])
    ax_bar.set_ylabel('Probability')
    ax_bar.set_title('Softmax Output')
    for i, p in enumerate(probabilities):
        ax_bar.text(i, p, f"{p:.2f}", ha='center', va='bottom')

    plt.suptitle(f"Class: {folder} - Image {img_idx+1}/{len(images)}", fontsize=16)
    plt.draw()
    return img_idx

def update_temperature(val, ax_bar, slider):
    """Callback for slider update. Recalculate probabilities using the new temperature."""
    global current_logits
    if current_logits is not None:
        new_temp = slider.val
        probabilities = F.softmax(current_logits / new_temp, dim=1).cpu().numpy()[0]
        ax_bar.clear()
        bars = ax_bar.bar(class_names, probabilities, color='skyblue')
        ax_bar.set_ylim([0, 1])
        ax_bar.set_ylabel('Probability')
        ax_bar.set_title('Softmax Output')
        for i, p in enumerate(probabilities):
            ax_bar.text(i, p, f"{p:.2f}", ha='center', va='bottom')
        plt.draw()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Interactive Evaluation Script")
    parser.add_argument('--checkpoint', type=str, default=DEFAULT_CHECKPOINT,
                        help="Path to model checkpoint (e.g. model.pth)")
    parser.add_argument('--image_folder', type=str, default=DEFAULT_IMAGE_FOLDER,
                        help="Folder containing images to evaluate")
    parser.add_argument('--image_size', type=int, default=DEFAULT_IMAGE_SIZE,
                        help="Image size for evaluation")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = load_checkpoint(args.checkpoint, device)
    model_type = checkpoint.get("model_type", "CAS-ViT")
    num_classes = checkpoint.get("num_classes", 2)
    input_shape = checkpoint.get("input_shape", (3, args.image_size, args.image_size))
    variant = checkpoint.get("variant", None)
    image_size = input_shape[1] if isinstance(input_shape, (list, tuple)) else args.image_size

    if "class_names" in checkpoint:
        class_names = checkpoint["class_names"]
    else:
        class_names = [f"Class {i}" for i in range(num_classes)]

    model = build_model(model_type, input_shape, num_classes, fine_tune=False, variant=variant)
    state_dict = checkpoint["state_dict"]
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        new_key = k.replace("module.", "")
        if new_key.startswith("backbone."):
            new_key = new_key[len("backbone."):]
        new_state_dict[new_key] = v
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()

    # Build an OrderedDict mapping folder names to lists of image file paths.
    images_labeled = OrderedDict()
    for folder in os.listdir(args.image_folder):
        folder_path = os.path.join(args.image_folder, folder)
        if os.path.isdir(folder_path):
            imgs = get_image_files(folder_path)
            if imgs:
                images_labeled[folder] = imgs

    if not images_labeled:
        print("No image files found in the provided folder.")
        exit()

    # Create a mapping from index to folder name.
    index_to_label = {i: label for i, label in enumerate(list(images_labeled.keys()))}

    # Set initial indices.
    current_index = 0
    current_class = 0

    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(12, 6))
    plt.subplots_adjust(bottom=0.15)  # Leave space for slider

    # Create a slider for temperature.
    slider_ax = fig.add_axes([0.25, 0.02, 0.50, 0.03])
    temp_slider = Slider(slider_ax, 'Temperature', 0.5, 10.0, valinit=1.0)

    # Initial display of image
    current_index = display_image(current_class, current_index, model, images_labeled,
                                  index_to_label, args.image_size, class_names, ax_img, ax_bar, temp_slider)

    # Connect slider update callback.
    temp_slider.on_changed(lambda val: update_temperature(val, ax_bar, temp_slider))

    def on_key(event):
        global current_index, current_class
        folder = index_to_label[current_class]
        num_images = len(images_labeled[folder])
        if event.key == 'up':
            current_class = (current_class + 1) % len(index_to_label)
            current_index = 0
        elif event.key == 'down':
            current_class = (current_class - 1) % len(index_to_label)
            current_index = 0
        elif event.key == 'left':
            current_index = (current_index - 1) % num_images
        elif event.key == 'right':
            current_index = (current_index + 1) % num_images
        current_index = display_image(current_class, current_index, model, images_labeled,
                                      index_to_label, args.image_size, class_names, ax_img, ax_bar, temp_slider)

    fig.canvas.mpl_connect('key_press_event', on_key)

    def on_close(event):
        sys.exit(0)

    fig.canvas.mpl_connect('close_event', on_close)

    plt.show()
