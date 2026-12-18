#!/usr/bin/env python3
"""Exploratory scoring of unlabelled WM-811K maps with no accuracy claim."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from train_v2 import resolve_device
from wafer_process_ai.v2_data import CLASS_NAMES, canonical_label, categorical_features, load_lswmd, one_hot_map, resize_categorical
from wafer_process_ai.v2_models import build_model


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--pickle", type=Path, default=Path("data/raw/wm811k/LSWMD.pkl"))
    parser.add_argument("--device", default="auto"); parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--sample-size", type=int, default=1000); args = parser.parse_args()
    runs = ROOT / "work/v2_final/fusion/lot_disjoint"; candidates = []
    for directory in runs.glob("seed_*"):
        report = json.loads((directory / "run.json").read_text()); candidates.append((report["validation"]["macro_f1"], directory))
    _, run_dir = max(candidates); checkpoint = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    device = resolve_device(args.device); model = build_model("fusion", len(checkpoint["feature_mean"]),
        int(checkpoint["config"].get("width", 24)), float(checkpoint["config"].get("dropout", 0.2)))
    model.load_state_dict(checkpoint["state_dict"]); model.to(device); model.eval()
    mean, std = checkpoint["feature_mean"], checkpoint["feature_std"]
    frame = load_lswmd(args.pickle); unlabelled = [index for index, value in enumerate(frame["failureType"]) if canonical_label(value) is None]
    rng = np.random.default_rng(20261218); sample_rows = set(rng.choice(unlabelled, size=min(args.sample_size, len(unlabelled)), replace=False).tolist())
    confidences, energies, assignments, sample = [], [], Counter(), []
    maps, features, rows = [], [], []

    def flush():
        if not maps: return
        image = torch.from_numpy(np.stack([one_hot_map(value) for value in maps])).to(device)
        feature = torch.from_numpy((np.stack(features) - mean) / std).float().to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(image, feature).float(); probabilities = torch.softmax(logits / checkpoint["temperature"], 1)
        confidence, prediction = probabilities.max(1); energy = -torch.logsumexp(logits, 1)
        for row, pred, conf, score in zip(rows, prediction.cpu().tolist(), confidence.cpu().tolist(), energy.cpu().tolist()):
            assignments[CLASS_NAMES[pred]] += 1; confidences.append(conf); energies.append(score)
            if row in sample_rows: sample.append({"row_id": row, "predicted_label": CLASS_NAMES[pred], "confidence": conf, "energy": score})
        maps.clear(); features.clear(); rows.clear()

    for row in unlabelled:
        wafer = np.asarray(frame.iloc[row]["waferMap"], dtype=np.uint8)
        maps.append(resize_categorical(wafer)); features.append(categorical_features(wafer)); rows.append(row)
        if len(maps) >= args.batch_size: flush()
    flush()
    result = {"model": "fusion", "seed": checkpoint["seed"], "rows": len(unlabelled),
              "class_assignments": dict(assignments),
              "confidence_quantiles": {str(q): float(np.quantile(confidences, q)) for q in (0, .05, .25, .5, .75, .95, 1)},
              "energy_quantiles": {str(q): float(np.quantile(energies, q)) for q in (0, .05, .25, .5, .75, .95, 1)},
              "review_sample_seed": 20261218, "review_sample": sorted(sample, key=lambda item: item["row_id"]),
              "scope": "Exploratory model scores on records without labels. No open-set accuracy or novelty-detection claim."}
    destination = ROOT / "results/v2/open_set.json"; destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps({k: v for k, v in result.items() if k != "review_sample"}, indent=2))


if __name__ == "__main__": main()
