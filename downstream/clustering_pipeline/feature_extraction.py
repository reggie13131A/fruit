from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm


@dataclass
class ExtractedFeatures:
    features: np.ndarray
    fruit_labels: np.ndarray
    quality_labels: np.ndarray
    combined_labels: np.ndarray
    paths: Optional[List[str]] = None


DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


def build_eval_transform(
    resize_size: int = 256,
    crop_size: int = 224,
    mean: Optional[list[float]] = None,
    std: Optional[list[float]] = None,
) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean or DEFAULT_MEAN, std=std or DEFAULT_STD),
        ]
    )


def extract_features(
    dataloader: DataLoader,
    backbone: torch.nn.Module,
    device: str,
    normalize: bool = True,
) -> ExtractedFeatures:
    backbone.eval()
    backbone.to(device)

    feats_list = []
    fruit_labels = []
    quality_labels = []
    combined_labels = []
    paths: List[str] = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting features"):
            if len(batch) == 4:
                images, fruit_lbl, quality_lbl, combined_lbl = batch
                batch_paths = None
            elif len(batch) == 5:
                images, fruit_lbl, quality_lbl, combined_lbl, batch_paths = batch
            else:
                raise ValueError(
                    f"Unexpected batch format. Expected 4 or 5 items, got {len(batch)}"
                )

            images = images.to(device)
            feats = backbone(images).flatten(1)
            if normalize:
                feats = F.normalize(feats, p=2, dim=1)

            feats_list.append(feats.cpu().numpy())
            fruit_labels.append(fruit_lbl.numpy())
            quality_labels.append(quality_lbl.numpy())
            combined_labels.append(combined_lbl.numpy())

            if batch_paths is not None:
                if isinstance(batch_paths, (list, tuple)):
                    paths.extend(list(batch_paths))
                else:
                    paths.extend(batch_paths)

    return ExtractedFeatures(
        features=np.vstack(feats_list),
        fruit_labels=np.concatenate(fruit_labels),
        quality_labels=np.concatenate(quality_labels),
        combined_labels=np.concatenate(combined_labels),
        paths=paths if paths else None,
    )
