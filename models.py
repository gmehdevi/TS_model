import torch
import torch.nn as nn
import torchvision.models as tv
from cas_vit import CASViT
from torchvision.models import (
    MobileNet_V2_Weights,
    Swin_T_Weights, Swin_S_Weights, Swin_B_Weights,
    Swin_V2_T_Weights, Swin_V2_S_Weights, Swin_V2_B_Weights,
)

# A simple registry / factory
class ModelFactory:
    _builders: dict[str,callable] = {}
    @classmethod
    def register(cls, name: str):
        def decorator(fn):
            cls._builders[name] = fn
            return fn
        return decorator

    @classmethod
    def build(cls, model_type: str, **kwargs):
        if model_type not in cls._builders:
            raise KeyError(f"Unknown model type '{model_type}'")
        return cls._builders[model_type](**kwargs)


@ModelFactory.register("MNv2")
def build_MNv2(
    num_classes: int,
    input_shape=None,
    variable_input: bool=False,
    fine_tune: bool=False,
    **_
):
    m = tv.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    if not fine_tune:
        for p in m.parameters(): p.requires_grad = False
    in_feat = m.last_channel
    m.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_feat, num_classes)
    )
    return m


@ModelFactory.register("MNv3")
def build_MNv3(
    num_classes: int,
    mode: str="large",
    fine_tune: bool=False,
    dropout_rate: float=0.2,
    pretrained: bool=True,
    **_
):
    w = (tv.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None) \
        if mode.lower()=="large" else \
        (tv.MobileNet_V3_Small_Weights.IMAGENET1K_V2 if pretrained else None)
    m = tv.mobilenet_v3_large(weights=w) if mode.lower()=="large" else tv.mobilenet_v3_small(weights=w)
    if not fine_tune:
        for p in m.parameters(): p.requires_grad = False
    in_feat = m.classifier[0].in_features
    m.classifier = nn.Sequential(
        nn.Linear(in_feat, 1280),
        nn.Hardswish(),
        nn.Dropout(dropout_rate),
        nn.Linear(1280, num_classes),
    )
    return m


@ModelFactory.register("ResNet50")
def build_ResNet50(
    num_classes: int,
    fine_tune: bool=False,
    dropout_rate: float=0.0,
    pretrained: bool=True,
    **_
):
    w = tv.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = tv.resnet50(weights=w)
    if not fine_tune:
        for p in m.parameters(): p.requires_grad = False
    in_feat = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(dropout_rate),
        nn.Linear(in_feat, num_classes)
    ) if dropout_rate>0 else nn.Linear(in_feat, num_classes)
    return m


@ModelFactory.register("EfficientNetB0")
def build_ENetB0(
    num_classes: int,
    fine_tune: bool=False,
    dropout_rate: float=0.2,
    pretrained: bool=True,
    **_
):
    w = tv.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    m = tv.efficientnet_b0(weights=w)
    if not fine_tune:
        for p in m.parameters(): p.requires_grad = False
    in_feat = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(dropout_rate),
        nn.Linear(in_feat, num_classes)
    )
    return m


def _make_swin(ctor, weights_enum, num_classes, fine_tune, dropout_rate, pretrained, variant):
    w = weights_enum.IMAGENET1K_V1 if pretrained else None
    m = ctor(weights=w)
    if not fine_tune:
        for p in m.parameters(): p.requires_grad = False
    in_feat = m.head.in_features
    layers = [nn.Dropout(dropout_rate)] if dropout_rate>0 else []
    layers.append(nn.Linear(in_feat, num_classes))
    m.head = nn.Sequential(*layers)
    return m

@ModelFactory.register("Swin")
def build_Swin(
    num_classes: int,
    fine_tune: bool=False,
    dropout_rate: float=0.0,
    pretrained: bool=True,
    variant: str="base",
    **_
):
    v = variant.lower()
    if v=="tiny":
        return _make_swin(tv.swin_t,   Swin_T_Weights,   num_classes, fine_tune, dropout_rate, pretrained, variant)
    if v=="small":
        return _make_swin(tv.swin_s,   Swin_S_Weights,   num_classes, fine_tune, dropout_rate, pretrained, variant)
    if v=="base":
        return _make_swin(tv.swin_b,   Swin_B_Weights,   num_classes, fine_tune, dropout_rate, pretrained, variant)
    raise ValueError(f"Unknown Swin variant '{variant}'")

@ModelFactory.register("SwinV2")
def build_SwinV2(
    num_classes: int,
    fine_tune: bool=False,
    dropout_rate: float=0.0,
    pretrained: bool=True,
    variant: str="base",
    **_
):
    v = variant.lower()
    if v=="tiny":
        return _make_swin(tv.swin_v2_t, Swin_V2_T_Weights, num_classes, fine_tune, dropout_rate, pretrained, variant)
    if v=="small":
        return _make_swin(tv.swin_v2_s, Swin_V2_S_Weights, num_classes, fine_tune, dropout_rate, pretrained, variant)
    if v=="base":
        return _make_swin(tv.swin_v2_b, Swin_V2_B_Weights, num_classes, fine_tune, dropout_rate, pretrained, variant)
    raise ValueError(f"Unknown SwinV2 variant '{variant}'")

@ModelFactory.register("CAS-ViT")
def build_CASViT(
    num_classes: int,
    input_shape,
    variant: str = "CAS-ViT-T",
    mlp_ratio: float = 4.0,
    drop_rate: float = 0.1,
    fine_tune: bool = False,
    **_
):
    if (variant not in ["CAS-ViT-XS", "CAS-ViT-S", "CAS-ViT-M", "CAS-ViT-T"]):
        raise ValueError(f"Unknown CAS-ViT variant '{variant}'")
    model = CASViT(input_shape, num_classes, variant, mlp_ratio, drop_rate)
    if not fine_tune:
        for p in model.parameters():
            p.requires_grad = False
    return model