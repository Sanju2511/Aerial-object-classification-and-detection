from pathlib import Path
from typing import Union

import torch
from PIL import Image

from .data import IMAGENET_MEAN, IMAGENET_STD
from .models import create_model


def load_checkpoint(checkpoint_path: Union[str, Path], map_location: str = "cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    model = create_model(
        checkpoint["model_name"],
        num_classes=len(checkpoint["class_names"]),
        freeze_backbone=False,
        pretrained=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["class_names"], checkpoint["image_size"]


def build_inference_transform(image_size: int):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def predict_image(image: Image.Image, checkpoint_path: Union[str, Path]):
    model, class_names, image_size = load_checkpoint(checkpoint_path)
    transform = build_inference_transform(image_size)
    input_tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0)
    predicted_index = int(torch.argmax(probabilities).item())
    confidence = float(probabilities[predicted_index].item())
    probability_map = {class_name: float(probabilities[idx].item()) for idx, class_name in enumerate(class_names)}
    return class_names[predicted_index], confidence, probability_map
