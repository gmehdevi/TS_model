import torch
import torch.nn as nn
import torch.nn.functional as F


class CATMLayer(nn.Module):
    """
    Convolutional Additive Token Mixer layer.
    Uses two depthwise convolutions (implemented via groups equal to channels) and applies a sigmoid on their sum.
    """
    def __init__(self, channels):
        super(CATMLayer, self).__init__()
        self.dw_conv_q = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.dw_conv_k = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        q = self.dw_conv_q(x)
        k = self.dw_conv_k(x)
        return self.sigmoid(q + k)


class LayerNorm2d(nn.Module):
    """
    Implements per-pixel (i.e. over channels only) layer normalization.
    For each (B, H, W) location, we compute mean and variance over the channel dimension.
    """
    def __init__(self, num_channels, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_channels))
        self.beta = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        # x: (B, C, H, W)
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        gamma = self.gamma.view(1, -1, 1, 1)
        beta = self.beta.view(1, -1, 1, 1)
        return gamma * x_norm + beta


class CASBlock(nn.Module):
    """
    A CAS Block combining:
      - A depthwise convolution (“integration”)
      - The CATM module
      - An MLP (implemented via 1×1 convolutions) with GELU activation and dropout.
      - Residual connections.
    """
    def __init__(self, filters, mlp_ratio=4, drop_rate=0.1):  # increased default drop_rate
        super(CASBlock, self).__init__()
        self.integration_conv = nn.Conv2d(
            filters, filters, kernel_size=3, padding=1, groups=filters, bias=False)
        self.catm = CATMLayer(filters)
        self.norm = LayerNorm2d(filters)
        self.mlp_expand = nn.Conv2d(filters, filters * mlp_ratio, kernel_size=1)
        self.gelu = nn.GELU()
        self.mlp_project = nn.Conv2d(filters * mlp_ratio, filters, kernel_size=1)
        self.dropout = nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity()

    def forward(self, x):
        identity = x
        x_integration = self.integration_conv(x)
        catm_out = self.catm(x_integration)
        x = identity + catm_out

        y = self.norm(x)
        y = self.mlp_expand(y)
        y = self.gelu(y)
        y = self.mlp_project(y)
        y = self.dropout(y)
        return x + y


class CASViT(nn.Module):
    """
    CAS-ViT network.

    Parameters:
      - input_shape: tuple (channels, height, width)
      - num_classes: number of output classes
      - variant: one of "CAS-ViT-XS", "CAS-ViT-S", "CAS-ViT-M", "CAS-ViT-T"
      - mlp_ratio: expansion ratio in the MLP block
      - drop_rate: dropout probability in the MLP block
    """
    def __init__(self, input_shape, num_classes, variant="CAS-ViT-T", mlp_ratio=4, drop_rate=0.1):
        super(CASViT, self).__init__()
        variants = {
            "CAS-ViT-XS": {"blocks": [2, 2, 4, 2], "channels": [48, 56, 112, 220]},
            "CAS-ViT-S":  {"blocks": [3, 3, 6, 3], "channels": [48, 64, 128, 256]},
            "CAS-ViT-M":  {"blocks": [3, 3, 6, 3], "channels": [64, 96, 192, 384]},
            "CAS-ViT-T":  {"blocks": [3, 3, 6, 3], "channels": [96, 128, 256, 512]},
        }
        if variant not in variants:
            raise ValueError(f"Variant {variant} not recognized. Choose from {list(variants.keys())}.")
        config_variant = variants[variant]
        blocks_list = config_variant["blocks"]
        channels_list = config_variant["channels"]

        in_channels = input_shape[0]
        # Consider using a smaller kernel/stride if spatial resolution is critical:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels_list[0], kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm2d(channels_list[0]),
            nn.GELU()
        )

        layers = []
        current_channels = channels_list[0]
        for i, (num_blocks, out_channels) in enumerate(zip(blocks_list, channels_list)):
            if i > 0:
                layers.append(nn.Sequential(
                    nn.Conv2d(current_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.GELU()
                ))
                current_channels = out_channels
            for _ in range(num_blocks):
                layers.append(CASBlock(filters=out_channels, mlp_ratio=mlp_ratio, drop_rate=drop_rate))
                current_channels = out_channels
        self.blocks = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.layer_norm = nn.LayerNorm(channels_list[-1], eps=1e-6)
        self.num_classes = num_classes

        self.classifier = nn.Linear(channels_list[-1], num_classes)

    def forward(self, x):
        # x: (B, 3, H, W)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.global_pool(x)  # (B, C, 1, 1)
        x = x.view(x.size(0), -1)  # (B, C)
        x = self.layer_norm(x)
        logits = self.classifier(x)
        return logits


def build_cas_vit(
    input_shape,
    num_classes: int,
    variant: str = "CAS-ViT-T",
    mlp_ratio: float = 4.0,
    drop_rate: float = 0.1,
    fine_tune: bool = False,
    **_
):
    """
    Helper so older training/eval scripts can import build_cas_vit directly.
    Mirrors the ModelFactory.registered builder.
    """
    model = CASViT(input_shape, num_classes, variant, mlp_ratio, drop_rate)
    if not fine_tune:
        for p in model.parameters():
            p.requires_grad = False
    return model
