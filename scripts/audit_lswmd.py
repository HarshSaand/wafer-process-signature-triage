#!/usr/bin/env python3
"""Audit the verified full WM-811K pickle and cache compact v2 inputs."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from wafer_process_ai.v2_data import (
    CLASS_NAMES, V2_FEATURE_NAMES, UnionFind, assign_exact_groups, canonical_label,
    categorical_features, load_lswmd, map_sha256, perceptual_hash,
    resize_categorical, sha256_file, unwrap_scalar,
)


class BKTree:
    """Small Hamming-distance index for unique 64-bit perceptual hashes."""
    def __init__(self):
        self.root = None

    @staticmethod
    def distance(left: int, right: int) -> int:
        return (left ^ right).bit_count()

    def add(self, value: int, index: int) -> None:
        if self.root is None:
            self.root = [value, index, {}]
            return
        node = self.root
        while True:
            distance = self.distance(value, node[0])
            if distance == 0:
                return
            if distance not in node[2]:
                node[2][distance] = [value, index, {}]
                return
            node = node[2][distance]

    def query(self, value: int, radius: int) -> list[int]:
        if self.root is None:
            return []
        found, stack = [], [self.root]
        while stack:
            node = stack.pop()
            distance = self.distance(value, node[0])
            if distance <= radius:
                found.append(node[1])
            low, high = distance - radius, distance + radius
            stack.extend(child for edge, child in node[2].items() if low <= edge <= high)
        return found


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=False).stdout.strip()


def perceptual_group_ids(values: list[str | None], radius: int = 3) -> list[str | None]:
    """Group hashes within Hamming radius using four interleaved exact-match lanes.

    With at most three changed bits, at least one of four 16-bit lanes is unchanged,
    so the index is exact for radius three without an all-pairs comparison.
    """
    unique = sorted({value for value in values if value})
    integers = [int(value, 16) for value in unique]
    union = UnionFind(len(unique)); buckets = defaultdict(list)

    def lanes(value: int):
        output = [0, 0, 0, 0]
        positions = [0, 0, 0, 0]
        for bit in range(64):
            lane = bit % 4
            output[lane] |= ((value >> bit) & 1) << positions[lane]
            positions[lane] += 1
        return output

    for index, integer in enumerate(integers):
        lane_values = lanes(integer); candidates = set()
        for lane, value in enumerate(lane_values):
            candidates.update(buckets[(lane, value)])
        for neighbor in candidates:
            if (integer ^ integers[neighbor]).bit_count() <= radius:
                union.union(index, neighbor)
        for lane, value in enumerate(lane_values):
            buckets[(lane, value)].append(index)
    roots: dict[int, str] = {}
    by_value = {}
    for index, value in enumerate(unique):
        root = union.find(index)
        roots.setdefault(root, f"phash_{len(roots):07d}")
        by_value[value] = roots[root]
    return [by_value.get(value) for value in values]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle", type=Path, default=Path("data/raw/wm811k/LSWMD.pkl"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/v2"))
    parser.add_argument("--results", type=Path, default=Path("results/v2/data_audit.json"))
    parser.add_argument("--expected-sha256", default="1d04fccb3dd3176b276878b926b20fead7e077c5751e4d353ea9741a5e7b5c65")
    args = parser.parse_args()

    started = time.time()
    source_sha = sha256_file(args.pickle)
    if args.expected_sha256 and source_sha != args.expected_sha256:
        raise RuntimeError(f"source SHA-256 mismatch: {source_sha}")
    frame = load_lswmd(args.pickle)
    split_column = frame.attrs["split_column"]
    labels = [canonical_label(value) for value in frame["failureType"]]
    invalid_labels = sorted({label for label in labels if label and label not in CLASS_NAMES})
    if invalid_labels:
        raise ValueError(f"unexpected labels: {invalid_labels}")
    labelled_count = sum(label is not None for label in labels)

    args.output.mkdir(parents=True, exist_ok=True)
    maps_path, features_path = args.output / "labeled_maps.npy", args.output / "features.npy"
    maps = np.lib.format.open_memmap(maps_path, mode="w+", dtype=np.uint8,
                                     shape=(labelled_count, 64, 64))
    features = np.lib.format.open_memmap(features_path, mode="w+", dtype=np.float32,
                                         shape=(labelled_count, len(V2_FEATURE_NAMES)))

    exact_hashes, perceptual_hashes, heights, widths = [], [], [], []
    map_indices = np.full(len(frame), -1, dtype=np.int64)
    label_index = 0
    for row_index, wafer_map in enumerate(frame["waferMap"]):
        array = np.asarray(wafer_map, dtype=np.uint8)
        if array.ndim != 2 or not set(np.unique(array)).issubset({0, 1, 2}):
            raise ValueError(f"invalid categorical map at row {row_index}")
        heights.append(int(array.shape[0])); widths.append(int(array.shape[1]))
        exact_hashes.append(map_sha256(array))
        if labels[row_index] is None:
            perceptual_hashes.append(None)
        else:
            resized = resize_categorical(array)
            maps[label_index] = resized
            features[label_index] = categorical_features(array)
            perceptual_hashes.append(perceptual_hash(resized))
            map_indices[row_index] = label_index
            label_index += 1
        if (row_index + 1) % 50000 == 0:
            print(json.dumps({"rows_processed": row_index + 1, "elapsed_seconds": round(time.time() - started, 1)}))
    maps.flush(); features.flush()

    exact_groups = assign_exact_groups(exact_hashes)
    phash_groups = perceptual_group_ids(perceptual_hashes, radius=3)
    labels_by_exact = defaultdict(set)
    lots_by_exact = defaultdict(set)
    for group, label, lot in zip(exact_groups, labels, frame["lotName"]):
        if label is not None:
            labels_by_exact[group].add(label)
        lots_by_exact[group].add(str(lot))
    conflicting_groups = {group for group, group_labels in labels_by_exact.items() if len(group_labels) > 1}

    metadata = pd.DataFrame({
        "row_id": np.arange(len(frame), dtype=np.int64),
        "label": labels,
        "lot_name": frame["lotName"].astype(str),
        "wafer_index": frame["waferIndex"].astype(float),
        "die_size": frame["dieSize"].astype(float),
        "original_split": [unwrap_scalar(value) for value in frame[split_column]],
        "height": heights, "width": widths,
        "exact_hash": exact_hashes, "exact_group": exact_groups,
        "perceptual_hash": perceptual_hashes, "perceptual_group": phash_groups,
        "conflicting_exact_label": [group in conflicting_groups for group in exact_groups],
        "map_index": map_indices,
    })
    metadata_path = args.output / "metadata.parquet"
    metadata.to_parquet(metadata_path, index=False)

    labelled = metadata[metadata["label"].notna()]
    summary = {
        "generated_at_unix": time.time(), "git_commit": git_commit(),
        "source": str(args.pickle), "source_sha256": source_sha,
        "archive_sha256": "0e4bd4316a110a04e475a88071f5e1c7fe4303b12ee53c851d2cae4d995a93e2",
        "license": "CC0: Public Domain", "kaggle_ref": "qingyi/wm811k-wafer-map",
        "python": platform.python_version(), "rows": int(len(metadata)),
        "labelled_rows": int(len(labelled)), "unlabelled_rows": int(metadata["label"].isna().sum()),
        "classes": {name: int((labelled["label"] == name).sum()) for name in CLASS_NAMES},
        "lots": int(metadata["lot_name"].nunique()),
        "labelled_lots": int(labelled["lot_name"].nunique()),
        "map_shapes": {f"{h}x{w}": int(count) for (h, w), count in
                       Counter(zip(metadata["height"], metadata["width"])).most_common()},
        "unique_exact_maps": int(metadata["exact_hash"].nunique()),
        "exact_duplicate_groups": int((metadata.groupby("exact_group").size() > 1).sum()),
        "cross_label_exact_groups": int(len(conflicting_groups)),
        "cross_lot_exact_groups": int(sum(len(lots) > 1 for lots in lots_by_exact.values())),
        "perceptual_groups_hamming_le_3_labelled": int(labelled["perceptual_group"].nunique()),
        "quarantined_labelled_rows": int(labelled["conflicting_exact_label"].sum()),
        "metadata_sha256": sha256_file(metadata_path),
        "maps_sha256": sha256_file(maps_path),
        "features_sha256": sha256_file(features_path),
        "feature_names": V2_FEATURE_NAMES,
        "elapsed_seconds": time.time() - started,
        "command": "python scripts/audit_lswmd.py",
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
