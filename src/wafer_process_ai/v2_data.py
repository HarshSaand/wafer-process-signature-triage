"""Full WM-811K parsing, canonicalization, hashing, resizing, and datasets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

LABEL_ALIASES = {
    "center": "Center", "donut": "Donut", "edge-loc": "Edge-Loc",
    "edge local": "Edge-Loc", "edge-ring": "Edge-Ring",
    "edge ring": "Edge-Ring", "loc": "Loc", "local": "Loc",
    "near-full": "Near-full", "near full": "Near-full", "random": "Random",
    "scratch": "Scratch", "none": "none",
}
CLASS_NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
               "Near-full", "Random", "Scratch", "none"]
V2_FEATURE_NAMES = [
    "defect_fraction", "valid_fraction", "centroid_x", "centroid_y",
    "radial_mean", "radial_std", "core_density", "middle_density",
    "edge_density", "left_density", "right_density", "top_density",
    "bottom_density", "anisotropy", "orientation_sin", "orientation_cos",
    "angular_entropy", "radial_entropy", "component_count",
    "largest_component_fraction", "map_aspect", "log_die_count",
]


def unwrap_scalar(value) -> str | None:
    """Unwrap nested WM-811K object cells without conflating null with 'none'."""
    if value is None:
        return None
    array = np.asarray(value, dtype=object)
    if array.size == 0:
        return None
    item = array.reshape(-1)[0]
    if item is None or (isinstance(item, float) and np.isnan(item)):
        return None
    text = str(item).strip()
    return text or None


def canonical_label(value) -> str | None:
    raw = unwrap_scalar(value)
    if raw is None:
        return None
    key = raw.lower().replace("_", "-")
    return LABEL_ALIASES.get(key, raw)


def load_lswmd(path: str | Path) -> pd.DataFrame:
    """Load the verified public pickle and validate its six-column schema."""
    frame = pd.read_pickle(Path(path))
    required = {"waferMap", "dieSize", "lotName", "waferIndex", "failureType"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"LSWMD schema missing columns: {sorted(missing)}")
    split_col = "trainTestLabel" if "trainTestLabel" in frame else "trianTestLabel"
    if split_col not in frame:
        raise ValueError("LSWMD schema missing train/test marker")
    frame.attrs["split_column"] = split_col
    return frame


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def map_sha256(wafer_map: np.ndarray) -> str:
    array = np.asarray(wafer_map, dtype=np.uint8)
    digest = hashlib.sha256()
    digest.update(np.asarray(array.shape, dtype=np.int32).tobytes())
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def resize_categorical(wafer_map: np.ndarray, size: int = 64) -> np.ndarray:
    """Aspect-fit a categorical map with nearest-neighbour interpolation."""
    source = np.asarray(wafer_map, dtype=np.uint8)
    if source.ndim != 2 or not set(np.unique(source)).issubset({0, 1, 2}):
        raise ValueError("waferMap must be a two-dimensional categorical grid in {0,1,2}")
    height, width = source.shape
    scale = min(size / max(width, 1), size / max(height, 1))
    new_width = max(1, min(size, round(width * scale)))
    new_height = max(1, min(size, round(height * scale)))
    resized = np.asarray(
        Image.fromarray(source).resize((new_width, new_height), Image.Resampling.NEAREST),
        dtype=np.uint8,
    )
    canvas = np.zeros((size, size), dtype=np.uint8)
    y0, x0 = (size - new_height) // 2, (size - new_width) // 2
    canvas[y0:y0 + new_height, x0:x0 + new_width] = resized
    return canvas


def one_hot_map(categorical: np.ndarray) -> np.ndarray:
    array = np.asarray(categorical, dtype=np.uint8)
    return np.stack([array == value for value in (0, 1, 2)]).astype(np.float32)


def perceptual_hash(categorical: np.ndarray, hash_size: int = 8) -> str:
    defect = (np.asarray(categorical) == 2).astype(np.uint8) * 255
    small = np.asarray(
        Image.fromarray(defect).resize((hash_size + 1, hash_size), Image.Resampling.NEAREST)
    )
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    value = sum(int(bit) << index for index, bit in enumerate(bits))
    return f"{value:0{hash_size * hash_size // 4}x}"


def categorical_features(wafer_map: np.ndarray) -> np.ndarray:
    array = np.asarray(wafer_map, dtype=np.uint8)
    valid, defect = array > 0, array == 2
    height, width = array.shape
    yy, xx = np.mgrid[:height, :width]
    x = (xx - (width - 1) / 2) / max((width - 1) / 2, 1)
    y = (yy - (height - 1) / 2) / max((height - 1) / 2, 1)
    radius = np.sqrt(x * x + y * y)
    active = defect & valid
    n, valid_n = int(active.sum()), int(valid.sum())

    def density(region: np.ndarray) -> float:
        denominator = int((region & valid).sum())
        return float((region & active).sum() / denominator) if denominator else 0.0

    if n:
        xa, ya, ra = x[active], y[active], radius[active]
        centroid_x, centroid_y = float(xa.mean()), float(ya.mean())
        covariance = np.cov(np.stack([xa, ya]), bias=True)
        eigenvalues = np.linalg.eigvalsh(covariance)
        anisotropy = float((eigenvalues[-1] - eigenvalues[0]) / (eigenvalues.sum() + 1e-8))
        angle = 0.5 * np.arctan2(2 * covariance[0, 1], covariance[0, 0] - covariance[1, 1])
        radial_mean, radial_std = float(ra.mean()), float(ra.std())
    else:
        xa = ya = ra = np.array([], dtype=float)
        centroid_x = centroid_y = anisotropy = angle = radial_mean = radial_std = 0.0

    def entropy(values: np.ndarray, bins: int, domain: tuple[float, float]) -> float:
        if not len(values):
            return 0.0
        counts, _ = np.histogram(values, bins=bins, range=domain)
        probabilities = counts[counts > 0] / counts.sum()
        return float(-(probabilities * np.log(probabilities)).sum() / np.log(bins))

    components, component_count = ndimage.label(active)
    sizes = np.bincount(components.reshape(-1))[1:]
    largest = float(sizes.max() / n) if len(sizes) and n else 0.0
    values = [
        n / max(valid_n, 1), valid_n / max(array.size, 1), centroid_x, centroid_y,
        radial_mean, radial_std, density(radius < 0.33),
        density((radius >= 0.33) & (radius < 0.70)), density(radius >= 0.70),
        density(x < 0), density(x >= 0), density(y < 0), density(y >= 0),
        anisotropy, np.sin(2 * angle), np.cos(2 * angle),
        entropy(np.arctan2(ya, xa), 8, (-np.pi, np.pi)),
        entropy(ra, 5, (0, 1.5)), int(component_count), largest,
        width / max(height, 1), np.log1p(valid_n),
    ]
    return np.asarray(values, dtype=np.float32)


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[right] = left


def assign_exact_groups(hashes: Iterable[str]) -> list[str]:
    lookup: dict[str, str] = {}
    groups = []
    for value in hashes:
        lookup.setdefault(value, f"exact_{len(lookup):07d}")
        groups.append(lookup[value])
    return groups


def json_hash(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()
