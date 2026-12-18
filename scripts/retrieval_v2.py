#!/usr/bin/env python3
"""Evaluate lot-disjoint embedding retrieval against class-prior precision."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from train_v2 import predict, resolve_device
from wafer_process_ai.v2_data import CLASS_NAMES
from wafer_process_ai.v2_models import CachedWaferDataset, build_model


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--model", choices=["fusion", "resnet18"], default="fusion")
    parser.add_argument("--device", default="auto"); parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--query-batch", type=int, default=256); args = parser.parse_args()
    runs = ROOT / "work/v2_final" / args.model / "lot_disjoint"
    candidates = []
    for directory in runs.glob("seed_*"):
        report = json.loads((directory / "run.json").read_text()); candidates.append((report["validation"]["macro_f1"], directory))
    _, run_dir = max(candidates); checkpoint = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    manifest_dir = ROOT / "data/processed/v2"; manifest = pd.read_parquet(manifest_dir / "manifest_lot_disjoint.parquet")
    datasets = {split: CachedWaferDataset(manifest, split, manifest_dir / "labeled_maps.npy", manifest_dir / "features.npy",
                                          checkpoint["feature_mean"], checkpoint["feature_std"]) for split in ("train", "test")}
    device = resolve_device(args.device); model = build_model(args.model, len(checkpoint["feature_mean"]),
            int(checkpoint["config"].get("width", 24)), float(checkpoint["config"].get("dropout", 0.2)))
    model.load_state_dict(checkpoint["state_dict"]); model.to(device)
    outputs = {}
    for split in ("train", "test"):
        loader = DataLoader(datasets[split], batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=device.type == "cuda")
        _, labels, embeddings, rows, lots = predict(model, loader, device)
        outputs[split] = (torch.nn.functional.normalize(embeddings.to(device), dim=1), labels.numpy(), rows, lots)
    train_embeddings, train_labels, _, _ = outputs["train"]; test_embeddings, test_labels, _, _ = outputs["test"]
    ks = [1, 5, 10]; per_query = {k: [] for k in ks}
    for start in range(0, len(test_embeddings), args.query_batch):
        query = test_embeddings[start:start + args.query_batch]
        indices = (query @ train_embeddings.T).topk(max(ks), dim=1).indices.cpu().numpy()
        labels = test_labels[start:start + len(indices)]
        retrieved = train_labels[indices]
        for k in ks: per_query[k].extend((retrieved[:, :k] == labels[:, None]).mean(1).tolist())
    class_priors = np.bincount(train_labels, minlength=len(CLASS_NAMES)) / len(train_labels)
    result = {"model": args.model, "seed": checkpoint["seed"], "run": str(run_dir), "queries": len(test_labels),
              "index_rows": len(train_labels), "precision_at_k": {},
              "class_prior_baseline_macro": float(np.mean(class_priors)),
              "scope": "Label agreement in a lot-disjoint index; not process-root-cause retrieval."}
    for k in ks:
        values = np.asarray(per_query[k]); per_class = {CLASS_NAMES[label]: float(values[test_labels == label].mean()) for label in range(len(CLASS_NAMES))}
        result["precision_at_k"][str(k)] = {"macro": float(np.mean(list(per_class.values()))), "per_class": per_class}
    destination = ROOT / "results/v2/retrieval.json"; destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
