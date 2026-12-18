"""Deterministic paired split construction for the WM-811K v2 study."""
from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _select_groups_by_class(frame: pd.DataFrame, targets: dict[str, int], seed: int,
                            group_column: str = "exact_group") -> set[str]:
    rng = np.random.default_rng(seed)
    selected: set[str] = set()
    for label, target in sorted(targets.items()):
        subset = frame[frame["label"] == label]
        groups = subset.groupby(group_column).size().reset_index(name="size")
        order = rng.permutation(len(groups))
        total = 0
        for index in order:
            group = str(groups.iloc[index][group_column])
            size = int(groups.iloc[index]["size"])
            if total >= target:
                break
            selected.add(group); total += size
    return selected


def choose_common_test(frame: pd.DataFrame, fraction: float, seed: int) -> set[int]:
    targets = {str(label): max(1, round(count * fraction))
               for label, count in frame["label"].value_counts().items()}
    # Restrict candidate wafers to one grouped fold first. Sampling across the
    # entire cohort would touch nearly every lot and collapse the lot-disjoint
    # training set. Four folds leave enough same-lot non-test wafers to expose
    # the random-split condition while retaining roughly three quarters of lots.
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    candidates = []
    for _, pool_index in splitter.split(np.zeros(len(frame)), frame["label"], frame["lot_name"]):
        pool = frame.iloc[pool_index]
        counts = pool["label"].value_counts()
        deficit = sum(max(0, target - int(counts.get(label, 0))) for label, target in targets.items())
        candidates.append((deficit, abs(len(pool) / len(frame) - 0.25), pool))
    deficit, _, pool = min(candidates, key=lambda item: (item[0], item[1]))
    if deficit:
        raise ValueError(f"no grouped test-lot pool covers class targets; deficit={deficit}")
    groups = _select_groups_by_class(pool, targets, seed + 1)
    # Expand selected duplicate groups globally so an exact map never crosses.
    return set(frame.loc[frame["exact_group"].isin(groups), "row_id"].astype(int))


def choose_grouped_validation(frame: pd.DataFrame, seed: int) -> set[int]:
    if frame.empty:
        return set()
    splitter = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    labels = frame["label"].to_numpy()
    group_column = "lot_supergroup" if "lot_supergroup" in frame else "lot_name"
    groups = frame[group_column].to_numpy()
    candidates = []
    for _, validation_index in splitter.split(np.zeros(len(frame)), labels, groups):
        validation = frame.iloc[validation_index]
        score = abs(len(validation) / len(frame) - 0.15)
        score += 0.01 * sum(value == 0 for value in validation["label"].value_counts())
        candidates.append((score, set(validation["row_id"].astype(int))))
    return min(candidates, key=lambda item: item[0])[1]


def select_matched_rows(frame: pd.DataFrame, targets: dict[str, int], seed: int) -> set[int]:
    groups = _select_groups_by_class(frame, targets, seed)
    selected = frame[frame["exact_group"].isin(groups)].copy()
    # Groups larger than one can overshoot. Preserve groups and report the deviation.
    return set(selected["row_id"].astype(int))


def split_counts(frame: pd.DataFrame) -> dict:
    return {
        split: {
            "samples": int(len(part)), "lots": int(part["lot_name"].nunique()),
            "classes": {str(k): int(v) for k, v in part["label"].value_counts().sort_index().items()},
            "exact_groups": int(part["exact_group"].nunique()),
        }
        for split, part in frame.groupby("split")
    }


def overlap_counts(frame: pd.DataFrame) -> dict:
    parts = {split: set(part["lot_name"]) for split, part in frame.groupby("split")}
    names = [name for name in ("train", "val", "test") if name in parts]
    return {f"{left}_{right}": len(parts[left] & parts[right])
            for index, left in enumerate(names) for right in names[index + 1:]}
