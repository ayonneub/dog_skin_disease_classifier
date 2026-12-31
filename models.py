import torch
import torch.nn as nn
from torchvision import models

MODEL_NAMES = ["convnext_tiny", "efficientnet_b0", "efficientnet_b2",
               "mobilenet_v3", "resnet34", "resnet50"]


def mlp_head(in_features, num_classes, dropout=0.3):
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout / 2),
        nn.Linear(256, num_classes),
    )


def build_model(name, num_classes=4):
    """ImageNet-pretrained backbone with a new classifier. Returns (model, head)."""
    if name == "convnext_tiny":
        model = models.convnext_tiny(weights="IMAGENET1K_V1")
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        head = model.classifier
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights="IMAGENET1K_V1")
        model.classifier = mlp_head(model.classifier[1].in_features, num_classes)
        head = model.classifier
    elif name == "efficientnet_b2":
        model = models.efficientnet_b2(weights="IMAGENET1K_V1")
        model.classifier = mlp_head(model.classifier[1].in_features, num_classes)
        head = model.classifier
    elif name == "mobilenet_v3":
        model = models.mobilenet_v3_large(weights="IMAGENET1K_V1")
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        head = model.classifier
    elif name == "resnet34":
        model = models.resnet34(weights="IMAGENET1K_V1")
        model.fc = mlp_head(model.fc.in_features, num_classes)
        head = model.fc
    elif name == "resnet50":
        model = models.resnet50(weights="IMAGENET1K_V1")
        model.fc = mlp_head(model.fc.in_features, num_classes)
        head = model.fc
    elif name == "vit_b_16":
        model = models.vit_b_16(weights="IMAGENET1K_V1")
        model.heads = mlp_head(model.hidden_dim, num_classes)
        head = model.heads
    elif name == "dinov2_ft":
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        head = mlp_head(backbone.embed_dim, num_classes)
        model = nn.Sequential(backbone, head)
    else:
        raise ValueError(f"unknown model: {name}")
    return model, head
