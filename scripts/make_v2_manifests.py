#!/usr/bin/env python3
"""Build paired random and lot-disjoint WM-811K manifests."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from wafer_process_ai.v2_data import UnionFind, sha256_file
from wafer_process_ai.v2_splits import (
    choose_common_test, choose_grouped_validation, overlap_counts,
    select_matched_rows, split_counts,
)


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=False).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=Path("data/processed/v2/metadata.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/v2"))
    parser.add_argument("--results", type=Path, default=Path("results/v2/split_audit.json"))
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()

    metadata = pd.read_parquet(args.metadata)
    cohort = metadata[metadata["label"].notna() & ~metadata["conflicting_exact_label"]].copy()
    lots = sorted(cohort["lot_name"].unique()); lot_index = {lot: index for index, lot in enumerate(lots)}
    union = UnionFind(len(lots))
    for _, part in cohort.groupby("exact_group"):
        group_lots = part["lot_name"].unique()
        for lot in group_lots[1:]: union.union(lot_index[group_lots[0]], lot_index[lot])
    roots = {}; supergroups = {}
    for lot in lots:
        root = union.find(lot_index[lot]); roots.setdefault(root, f"lotgroup_{len(roots):06d}")
        supergroups[lot] = roots[root]
    cohort["lot_supergroup"] = cohort["lot_name"].map(supergroups)
    test_ids = choose_common_test(cohort, 0.15, args.seed)
    test_lots = set(cohort.loc[cohort["row_id"].isin(test_ids), "lot_name"])
    test_supergroups = set(cohort.loc[cohort["row_id"].isin(test_ids), "lot_supergroup"])

    grouped_eligible = cohort[~cohort["row_id"].isin(test_ids) & ~cohort["lot_supergroup"].isin(test_supergroups)]
    grouped_val_ids = choose_grouped_validation(grouped_eligible, args.seed + 1)
    grouped_train_ids = set(grouped_eligible.loc[~grouped_eligible["row_id"].isin(grouped_val_ids), "row_id"].astype(int))

    grouped = cohort.copy(); grouped["split"] = "excluded_test_lot"
    grouped.loc[grouped["row_id"].isin(grouped_train_ids), "split"] = "train"
    grouped.loc[grouped["row_id"].isin(grouped_val_ids), "split"] = "val"
    grouped.loc[grouped["row_id"].isin(test_ids), "split"] = "test"

    grouped_train_counts = grouped[grouped["split"] == "train"]["label"].value_counts().to_dict()
    grouped_val_counts = grouped[grouped["split"] == "val"]["label"].value_counts().to_dict()
    random_pool = cohort[~cohort["row_id"].isin(test_ids)].copy()
    random_val_ids = select_matched_rows(random_pool, grouped_val_counts, args.seed + 2)
    remaining = random_pool[~random_pool["row_id"].isin(random_val_ids)]
    random_train_ids = select_matched_rows(remaining, grouped_train_counts, args.seed + 3)
    random = cohort.copy(); random["split"] = "unused_matched"
    random.loc[random["row_id"].isin(random_train_ids), "split"] = "train"
    random.loc[random["row_id"].isin(random_val_ids), "split"] = "val"
    random.loc[random["row_id"].isin(test_ids), "split"] = "test"

    args.output.mkdir(parents=True, exist_ok=True)
    random_path, grouped_path = args.output / "manifest_random.parquet", args.output / "manifest_lot_disjoint.parquet"
    random.to_parquet(random_path, index=False); grouped.to_parquet(grouped_path, index=False)

    def verify(frame: pd.DataFrame, regime: str) -> None:
        active = frame[frame["split"].isin(["train", "val", "test"])]
        if active["row_id"].duplicated().any(): raise AssertionError("duplicate row IDs")
        group_splits = active.groupby("exact_group")["split"].nunique()
        if int((group_splits > 1).sum()): raise AssertionError("exact group crosses partitions")
        if regime == "lot_disjoint" and any(overlap_counts(active).values()):
            raise AssertionError("lot-disjoint manifest has lot overlap")
        if set(active.loc[active["split"] == "test", "row_id"]) != test_ids:
            raise AssertionError("test cohort changed")

    verify(random, "random"); verify(grouped, "lot_disjoint")
    summary = {
        "git_commit": git_commit(), "seed": args.seed,
        "metadata_sha256": sha256_file(args.metadata),
        "random_manifest_sha256": sha256_file(random_path),
        "lot_disjoint_manifest_sha256": sha256_file(grouped_path),
        "common_test_rows": len(test_ids), "common_test_lots": len(test_lots),
        "random": {"counts": split_counts(random), "lot_overlap": overlap_counts(random[random["split"].isin(["train", "val", "test"])])},
        "lot_disjoint": {"counts": split_counts(grouped), "lot_overlap": overlap_counts(grouped[grouped["split"].isin(["train", "val", "test"])])},
        "lot_disjoint_excluded_test_lot_or_exact_connected": int((grouped["split"] == "excluded_test_lot").sum()),
        "command": "python scripts/make_v2_manifests.py",
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(summary, indent=2) + "\n")
    (args.results.parent / "split_random.json").write_text(json.dumps(summary["random"], indent=2) + "\n")
    (args.results.parent / "split_lot_disjoint.json").write_text(json.dumps(summary["lot_disjoint"], indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
