import torch.nn as nn
from torchvision import models

def build_ENetB0(num_classes, fine_tune=False, dropout_rate=0.2, pretrained=True):
    """
    Builds an EfficientNet-B0-based classifier.
    
    Parameters:
      num_classes (int): Number of target classes.
      fine_tune (bool): If False, freezes the backbone.
      dropout_rate (float): Dropout probability before the classifier.
      pretrained (bool): Whether to load pretrained weights.
    
    Returns:
      nn.Module: Configured EfficientNet-B0 model.
    """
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
