import warnings

import torch.nn as nn
from torchvision import models


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.35),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def _safe_weights(enum_cls, default_name):
    try:
        return getattr(enum_cls, default_name)
    except Exception:
        return None


def create_model(model_name: str, num_classes: int = 2, freeze_backbone: bool = True, pretrained: bool = True):
    model_name = model_name.lower()
    if model_name == "custom_cnn":
        return CustomCNN(num_classes=num_classes)

    if model_name == "mobilenet_v3_small":
        weights = _safe_weights(models.MobileNet_V3_Small_Weights, "DEFAULT") if pretrained else None
        try:
            model = models.mobilenet_v3_small(weights=weights)
        except Exception as exc:
            warnings.warn(f"Falling back to randomly initialized MobileNetV3-Small: {exc}")
            model = models.mobilenet_v3_small(weights=None)
        if freeze_backbone:
            for parameter in model.features.parameters():
                parameter.requires_grad = False
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model_name: {model_name}")
