from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


@dataclass
class ExtractedFeatures:
    features: torch.Tensor
    fruit_labels: torch.Tensor
    quality_labels: torch.Tensor
    indices: torch.Tensor
    paths: Optional[List[str]] = None

    def to(self, device: str) -> 'ExtractedFeatures':
        return ExtractedFeatures(
            features=self.features.to(device),
            fruit_labels=self.fruit_labels.to(device),
            quality_labels=self.quality_labels.to(device),
            indices=self.indices.to(device),
            paths=self.paths,
        )


class DatasetWithIndex(Dataset):
    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        item = self.dataset[index]
        if isinstance(item, tuple):
            return (*item, index)
        if isinstance(item, list):
            return [*item, index]
        raise TypeError(f'Unsupported dataset item type: {type(item)}')



def build_eval_transform(
    resize_size: int = 256,
    crop_size: int = 224,
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean or DEFAULT_MEAN, std=std or DEFAULT_STD),
        ]
    )



def _parse_batch(batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[List[str]], torch.Tensor]:
    if len(batch) == 4:
        images, fruit_lbl, quality_lbl, indices = batch
        paths = None
    elif len(batch) == 5:
        images, fruit_lbl, quality_lbl, maybe_paths, indices = batch
        if isinstance(maybe_paths, (list, tuple)):
            paths = list(maybe_paths)
        else:
            # 某些数据集第四项可能不是 path，这里保守处理
            paths = None
    elif len(batch) == 6:
        images, fruit_lbl, quality_lbl, _combined_lbl, maybe_paths, indices = batch
        paths = list(maybe_paths) if isinstance(maybe_paths, (list, tuple)) else None
    else:
        raise ValueError(f'Unexpected batch format. Got {len(batch)} items.')
    return images, fruit_lbl, quality_lbl, paths, indices



def extract_features(
    dataloader: DataLoader,
    backbone: torch.nn.Module,
    device: str,
    normalize: bool = True,
) -> ExtractedFeatures:
    backbone.eval()
    backbone.to(device)

    all_feats = []
    all_fruit_labels = []
    all_quality_labels = []
    all_indices = []
    all_paths: List[str] = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Extracting features'):
            images, fruit_lbl, quality_lbl, maybe_paths, indices = _parse_batch(batch)
            images = images.to(device)
            feats = backbone(images).flatten(1)
            if normalize:
                feats = F.normalize(feats, p=2, dim=1)

            all_feats.append(feats.cpu())
            all_fruit_labels.append(fruit_lbl.cpu())
            all_quality_labels.append(quality_lbl.cpu())
            all_indices.append(indices.cpu())

            if maybe_paths is not None:
                all_paths.extend(maybe_paths)

    if not all_feats:
        raise ValueError('No features were extracted. Please check dataset and dataloader configuration.')

    return ExtractedFeatures(
        features=torch.cat(all_feats, dim=0),
        fruit_labels=torch.cat(all_fruit_labels, dim=0),
        quality_labels=torch.cat(all_quality_labels, dim=0),
        indices=torch.cat(all_indices, dim=0),
        paths=all_paths if all_paths else None,
    )
