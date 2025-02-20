import torch.nn as nn
from torchvision import models

def build_ResNet50(num_classes, fine_tune=False, dropout_rate=0.0, pretrained=True):
    """
    Builds a ResNet-50-based classifier.
    
    Parameters:
      numimport torch.nn as nn
from torchvision import models_classes (int): Number of target classes.
      fine_tune (bool): If False, freezes the backbone.
      dropout_rate (float): If > 0, applies dropout before the final linear layer.
      pretrained (bool): Whether to load pretrained weights.
    
    Returns:
      nn.Module: Configured ResNet-50 model.
    """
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