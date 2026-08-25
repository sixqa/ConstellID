"""Grad-CAM comparison experiment for the image baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms

from experiments.baselines.image_resnet import LCrayfishFace


class CrayfishWrapper(nn.Module):
    def __init__(self, trained_model):
        super().__init__()
        self.model = trained_model

    def forward(self, inputs):
        embeddings, _ = self.model.embedding_model(inputs)
        return embeddings


class SimilarityToConceptTarget:
    def __init__(self, features):
        self.features = features

    def __call__(self, model_output):
        return torch.nn.functional.cosine_similarity(
            model_output,
            self.features,
            dim=1,
        )


class DifferenceFromConceptTarget:
    def __init__(self, features):
        self.features = features

    def __call__(self, model_output):
        return 1 - torch.nn.functional.cosine_similarity(
            model_output,
            self.features,
            dim=1,
        )


def get_img(path):
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    image = Image.open(path).convert("RGB")
    rgb_float = np.asarray(image.resize((224, 224)), dtype=np.float32) / 255.0
    return rgb_float, transform(image).unsqueeze(0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--negative", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--output", default="outputs/paper/xai")
    parser.add_argument("--num-classes", type=int, default=668)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trained_model = LCrayfishFace.load_from_checkpoint(
        args.checkpoint,
        pretrained=False,
        num_classes=args.num_classes,
    ).eval()
    model = CrayfishWrapper(trained_model).to(device)
    target_layers = [trained_model.embedding_model.backbone[-2]]

    _, reference_tensor = get_img(args.reference)
    _, negative_tensor = get_img(args.negative)
    query_rgb, query_tensor = get_img(args.query)
    reference_features = model(reference_tensor.to(device))
    negative_features = model(negative_tensor.to(device))
    query_tensor = query_tensor.to(device)

    targets = [
        (
            "similarity.jpg",
            SimilarityToConceptTarget(reference_features),
        ),
        (
            "difference.jpg",
            DifferenceFromConceptTarget(negative_features),
        ),
    ]
    for filename, target in targets:
        with GradCAM(model=model, target_layers=target_layers) as cam:
            grayscale = cam(input_tensor=query_tensor, targets=[target])[0, :]
        result = show_cam_on_image(query_rgb, grayscale, use_rgb=True)
        Image.fromarray(result).save(output_dir / filename)


if __name__ == "__main__":
    main()
