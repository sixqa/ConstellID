"""Datasets shared only by the paper experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from torchvision import datasets, transforms

ImageMode = Literal["train", "test"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def image_transform(mode: ImageMode):
    """Build the ResNet-Embedder transforms described in the manuscript."""

    if mode == "train":
        return transforms.Compose(
            [
                transforms.RandomApply([transforms.CenterCrop(224)], p=0.5),
                transforms.RandomAffine(
                    15,
                    translate=(0.1, 0.1),
                    scale=(0.9, 1.1),
                    shear=5,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.4,
                    contrast=0.4,
                    saturation=0.4,
                    hue=0.1,
                ),
                transforms.RandomGrayscale(p=0.1),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
                transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
                transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                transforms.RandomErasing(
                    p=0.5,
                    scale=(0.02, 0.2),
                    ratio=(0.3, 3.3),
                ),
            ]
        )
    if mode == "test":
        return transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    raise ValueError(f"unsupported image mode: {mode}")


def image_folder(root: str | Path, mode: ImageMode):
    """Load an ``ImageFolder`` whose directory names are individual IDs."""

    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    return datasets.ImageFolder(root=root, transform=image_transform(mode))


__all__ = ["IMAGENET_MEAN", "IMAGENET_STD", "image_folder", "image_transform"]
