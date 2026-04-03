from pathlib import Path

from PIL import ImageFile
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from .config import TrainingConfig


ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(image_size: int):
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def build_datasets(config: TrainingConfig):
    train_transform, eval_transform = build_transforms(config.image_size)
    train_dataset = datasets.ImageFolder(config.train_dir, transform=train_transform)
    valid_dataset = datasets.ImageFolder(config.valid_dir, transform=eval_transform)
    test_dataset = datasets.ImageFolder(config.test_dir, transform=eval_transform)
    return train_dataset, valid_dataset, test_dataset


def build_dataloaders(config: TrainingConfig):
    train_dataset, valid_dataset, test_dataset = build_datasets(config)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return train_dataset, valid_dataset, test_dataset, train_loader, valid_loader, test_loader


def count_images_by_class(split_dir: Path) -> dict[str, int]:
    return {
        class_dir.name: len([path for path in class_dir.iterdir() if path.is_file()])
        for class_dir in sorted(split_dir.iterdir())
        if class_dir.is_dir()
    }

