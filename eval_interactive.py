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

from collections import OrderedDict

from models import build_ENetB0, build_MNv2, build_ResNet50, build_MNv3
from cas_vit import build_cas_vit

DEFAULT_CHECKPOINT = "NewDsCasVit/model.pth"
DEFAULT_IMAGE_FOLDER = "/mnt/Gabriel/Ortofoto/patches_UHUL/NewDs/validation"
DEFAULT_IMAGE_SIZE = 128

def build_model(model_type, input_shape, num_classes, fine_tune=False,
                variable_input=False, variant=None, **kwargs):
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

def load_checkpoint(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    return checkpoint

def preprocess_image(image_path, image_size):
    """Load an image, convert it to RGB, resize and convert to tensor."""
    image = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
    return transform(image)

def get_image_files(folder, extensions=('jpg', 'jpeg', 'png', 'tif', 'tiff')):
    files = [os.path.join(folder, f) for f in os.listdir(folder) 
             if f.lower().endswith(extensions)]
    files.sort()
    return files

def main():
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
        new_state_dict[k.replace("module.", "")] = v
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()

    folders = [f for f in os.listdir(args.image_folder) if os.path.isdir(os.path.join(args.image_folder, f))]
    images_labeled = OrderedDict()
    for folder in folders:
        images_labeled[folder] = get_image_files(os.path.join(args.image_folder, folder))

    index_to_label = {i: label for i, label in enumerate(images_labeled.keys())}

    if not images_labeled.items():
        print("No image files found in the provided folder.")
        return

    current_index = 0
    current_class = 0

    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(12, 6))


    # Displays the image along with the label in the title with the softmax probabilities as a bar chart.
    def display_image(label_index, image_index):
        nonlocal index_to_label

        index_to_label = {i: label for i, label in enumerate(images_labeled.keys())}

        label_index = index_to_label[label_index]

        ax_img.clear()
        ax_bar.clear()

        image_path = images_labeled[label_index][image_index]
        image_tensor = preprocess_image(image_path, image_size)
        input_tensor = image_tensor.unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = F.softmax(output, dim=1).cpu().numpy()[0]

        # Display the image.
        img = np.array(Image.open(image_path).convert('RGB'))
        ax_img.imshow(img)
        ax_img.axis('off')
        predicted_label = class_names[np.argmax(probabilities)]
        ax_img.set_title(f"{os.path.basename(image_path)} - Predicted: {predicted_label}")

        # Plot softmax probabilities.
        ax_bar.bar(class_names, probabilities, color='skyblue')
        ax_bar.set_ylim([0, 1])
        ax_bar.set_ylabel('Probability')
        ax_bar.set_title('Softmax Output')
        for i, p in enumerate(probabilities):
            ax_bar.text(i, p, f"{p:.2f}", ha='center', va='bottom')

        fig.suptitle(f"Class: {label_index} - Image {image_index+1}/{len(images_labeled[label_index])}", fontsize=16)
        fig.canvas.draw()

    def on_key(event):
        nonlocal current_index
        nonlocal current_class
        nonlocal images_labeled

        if event.key == 'up':
            current_class = (current_class + 1) % len(images_labeled)
            current_index = 0
            display_image(current_class, current_index)
        elif event.key == 'down':
            current_class = (current_class - 1) % len(images_labeled)
            current_index = 0
            display_image(current_class, current_index)
        elif event.key == 'left':
            current_index = (current_index - 1) % len(images_labeled[index_to_label[current_class]])
            display_image(current_class, current_index)
        elif event.key == 'right':
            current_index = (current_index + 1) % len(images_labeled[index_to_label[current_class]])
            display_image(current_class, current_index)

    fig.canvas.mpl_connect('key_press_event', on_key)
    display_image(current_class, current_index)
    plt.show()

if __name__ == '__main__':
    main()
