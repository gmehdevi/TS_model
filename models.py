import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import MobileNet_V2_Weights


def build_MNv2(num_classes, input_shape=None, variable_input=False, fine_tune=False):
    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    if not fine_tune:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.last_channel
    classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, num_classes)
    )
    model.classifier = classifier
    return model


def build_MNv3(num_classes, mode="large", fine_tune=False, dropout_rate=0.2, pretrained=True):
    if mode.lower() == "large":
        model = models.mobilenet_v3_large(
            weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        )
    else:
        model = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V2 if pretrained else None
        )
    if not fine_tune:
        for param in model.parameters():
            param.requires_grad = False
    in_features = model.classifier[0].in_features 
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 1280),
        nn.Hardswish(),
        nn.Dropout(dropout_rate),
        nn.Linear(1280, num_classes)
    )
    return model


def build_ResNet50(num_classes, fine_tune=False, dropout_rate=0.0, pretrained=True):
    model = models.resnet50(
        weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    )
    if not fine_tune:
        for param in model.parameters():
            param.requires_grad = False
    in_features = model.fc.in_features
    if dropout_rate > 0:
        model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_features, num_classes)
        )
    else:
        model.fc = nn.Linear(in_features, num_classes)
    return model


def build_ENetB0(num_classes, fine_tune=False, dropout_rate=0.2, pretrained=True):
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.IMAGENET1K_V2 if pretrained else None
    )
    if not fine_tune:
        for param in model.parameters():
            param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(dropout_rate),
        nn.Linear(in_features, num_classes)
    )
    return model
