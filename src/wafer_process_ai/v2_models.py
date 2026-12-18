"""Datasets and model wrappers for the full WM-811K v2 study."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision.models import resnet18

from .model import WaferFusionCNN
from .v2_data import CLASS_NAMES, one_hot_map


class CachedWaferDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, split: str, maps_path: str | Path,
                 features_path: str | Path, feature_mean=None, feature_std=None):
        self.rows = manifest[manifest["split"] == split].reset_index(drop=True)
        self.maps = np.load(maps_path, mmap_mode="r")
        self.features = np.load(features_path, mmap_mode="r")
        self.lookup = {name: index for index, name in enumerate(CLASS_NAMES)}
        self.mean = np.asarray(feature_mean if feature_mean is not None else 0, np.float32)
        self.std = np.asarray(feature_std if feature_std is not None else 1, np.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        map_index = int(row["map_index"])
        categorical = np.asarray(self.maps[map_index], dtype=np.uint8)
        image = torch.from_numpy(one_hot_map(categorical))
        features = (np.asarray(self.features[map_index], np.float32) - self.mean) / self.std
        return image, torch.from_numpy(features), self.lookup[str(row["label"])], int(row["row_id"]), str(row["lot_name"])


def training_feature_stats(manifest: pd.DataFrame, features_path: str | Path):
    features = np.load(features_path, mmap_mode="r")
    indices = manifest.loc[manifest["split"] == "train", "map_index"].astype(int).to_numpy()
    values = np.asarray(features[indices], dtype=np.float32)
    mean, std = values.mean(0), values.std(0)
    std[std < 1e-6] = 1.0
    return mean, std


class ResNet18Wafer(nn.Module):
    def __init__(self, num_classes: int = 9):
        super().__init__()
        backbone = resnet18(weights=None)
        embedding_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def embed(self, image: torch.Tensor, features=None) -> torch.Tensor:
        return self.backbone(image)

    def forward(self, image: torch.Tensor, features=None) -> torch.Tensor:
        return self.classifier(self.embed(image))


def build_model(name: str, num_features: int, width: int = 24, dropout: float = 0.2):
    if name == "fusion":
        return WaferFusionCNN(len(CLASS_NAMES), in_channels=3, num_features=num_features,
                              width=width, dropout=dropout)
    if name == "resnet18":
        return ResNet18Wafer(len(CLASS_NAMES))
    raise ValueError(f"unknown model: {name}")
