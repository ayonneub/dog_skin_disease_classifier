"""
Model factory.

Supports several pre-trained backbones; the classifier head is always
replaced with a fresh head matching the target number of classes.
"""

import torch.nn as nn
from torchvision import models


_BACKBONE_REGISTRY = {
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "efficientnet_b2": (models.efficientnet_b2, models.EfficientNet_B2_Weights.IMAGENET1K_V1),
    "resnet50":        (models.resnet50,        models.ResNet50_Weights.IMAGENET1K_V1),
    "resnet34":        (models.resnet34,        models.ResNet34_Weights.IMAGENET1K_V1),
    "mobilenet_v3":    (models.mobilenet_v3_large,
                        models.MobileNet_V3_Large_Weights.IMAGENET1K_V1),
    "convnext_tiny":   (models.convnext_tiny,   models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
}


def _replace_head_efficientnet(model: nn.Module, num_classes: int,
                               dropout: float) -> nn.Module:
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout * 0.5),
        nn.Linear(256, num_classes),
    )
    return model


def _replace_head_resnet(model: nn.Module, num_classes: int,
                         dropout: float) -> nn.Module:
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout * 0.5),
        nn.Linear(256, num_classes),
    )
    return model


def _replace_head_mobilenet(model: nn.Module, num_classes: int,
                            dropout: float) -> nn.Module:
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def _replace_head_convnext(model: nn.Module, num_classes: int,
                           dropout: float) -> nn.Module:
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    return model


_HEAD_REPLACERS = {
    "efficientnet_b0": _replace_head_efficientnet,
    "efficientnet_b2": _replace_head_efficientnet,
    "resnet50":        _replace_head_resnet,
    "resnet34":        _replace_head_resnet,
    "mobilenet_v3":    _replace_head_mobilenet,
    "convnext_tiny":   _replace_head_convnext,
}


def build_model(
    model_name: str = "efficientnet_b2",
    num_classes: int = 4,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """
    Build a classification model with a pre-trained backbone and a new
    head for ``num_classes``.

    Parameters
    ----------
    model_name : str
        Key in ``_BACKBONE_REGISTRY``.
    num_classes : int
        Number of target classes (4 for this project).
    pretrained : bool
        Whether to load ImageNet weights.
    dropout : float
        Dropout probability for the classifier head.
    """
    if model_name not in _BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Choose from: {list(_BACKBONE_REGISTRY.keys())}"
        )

    constructor, weights = _BACKBONE_REGISTRY[model_name]
    model = constructor(weights=weights if pretrained else None)
    model = _HEAD_REPLACERS[model_name](model, num_classes, dropout)
    return model


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    """Freeze all layers except the classifier head."""
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze only the head
    if "efficientnet" in model_name:
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif "resnet" in model_name:
        for param in model.fc.parameters():
            param.requires_grad = True
    elif "mobilenet" in model_name:
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif "convnext" in model_name:
        for param in model.classifier.parameters():
            param.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze every parameter in the model."""
    for param in model.parameters():
        param.requires_grad = True


def count_parameters(model: nn.Module) -> dict:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}

