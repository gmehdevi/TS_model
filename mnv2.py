import torch
import torch.nn as nn
import torchvision.models as models

def build_MNv2(num_classes, input_shape=None, variable_input=False, fine_tune=False):
    """
    Builds a MobileNetV2-based classifier.
    :param num_classes: number of classes
    :param input_shape: not used here (but kept for compatibility)
    :param variable_input: ignored – torchvision models can handle variable sizes (subject to minimum dimensions)
    :param fine_tune: if False, freezes the base network
    :return: MobileNetV2 model (nn.Module)
    """
    model = models.mobilenet_v2(weights=True)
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
    """
    Builds a MobileNetV3-based classifier.
    
    Parameters:
      num_classes (int): Number of target classes.
      mode (str): "large" or "small" variant.
      fine_tune (bool): If False, freezes the backbone.
      dropout_rate (float): Dropout probability in the classifier.
      pretrained (bool): Whether to load pretrained weights.
    
    Returns:
      nn.Module: Configured MobileNetV3 model.
    """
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
    # Replace classifier with a custom one.
    # For MobileNetV3-Large, the default classifier is:
    #   nn.Sequential(nn.Linear(in_features, 1280), nn.Hardswish(), nn.Dropout(0.2), nn.Linear(1280, num_classes))
    # Here, we rebuild a similar classifier.
    in_features = model.classifier[0].in_features  # The input features to the first linear layer.
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 1280),
        nn.Hardswish(),
        nn.Dropout(dropout_rate),
        nn.Linear(1280, num_classes)
    )
    return model