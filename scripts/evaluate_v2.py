#!/usr/bin/env python3
"""One locked test pass per frozen v2 checkpoint and paired aggregation."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

from train_v2 import predict, resolve_device
from wafer_process_ai.metrics import classification_metrics
from wafer_process_ai.v2_data import CLASS_NAMES, sha256_file
from wafer_process_ai.v2_models import CachedWaferDataset, build_model

SEEDS = [17, 29, 42, 73, 101]
MODELS = ["boosting", "fusion", "resnet18"]
REGIMES = ["random", "lot_disjoint"]


def git_commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True, check=False).stdout.strip()


def calibrated_probabilities(raw_probabilities: np.ndarray, temperature: float):
    logits = np.log(np.clip(raw_probabilities, 1e-12, 1.0))
    return softmax(logits / float(temperature), axis=1)


def evaluate_run(model_name, regime, seed, manifest_dir, device, batch_size):
    run_dir = ROOT / "work/v2_final" / model_name / regime / f"seed_{seed}"
    run = json.loads((run_dir / "run.json").read_text())
    manifest_path = manifest_dir / f"manifest_{regime}.parquet"
    manifest = pd.read_parquet(manifest_path)
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    features_path, maps_path = manifest_dir / "features.npy", manifest_dir / "labeled_maps.npy"
    if model_name == "boosting":
        payload = joblib.load(run_dir / "model.joblib"); features = np.load(features_path, mmap_mode="r")
        indices = test["map_index"].astype(int).to_numpy()
        x = (np.asarray(features[indices]) - payload["feature_mean"]) / payload["feature_std"]
        raw = payload["model"].predict_proba(x); temperature = payload["temperature"]
        embeddings = x.astype(np.float32)
    else:
        checkpoint = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
        dataset = CachedWaferDataset(manifest, "test", maps_path, features_path,
                                     checkpoint["feature_mean"], checkpoint["feature_std"])
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4,
                            pin_memory=device.type == "cuda")
        model = build_model(model_name, len(checkpoint["feature_mean"]),
                            int(checkpoint["config"].get("width", 24)),
                            float(checkpoint["config"].get("dropout", 0.2)))
        model.load_state_dict(checkpoint["state_dict"]); model.to(device)
        logits, labels, embedding_tensor, row_ids, lots = predict(model, loader, device)
        if row_ids != test["row_id"].astype(int).tolist(): raise AssertionError("test row order mismatch")
        raw = torch.softmax(logits, 1).numpy(); temperature = checkpoint["temperature"]
        embeddings = embedding_tensor.numpy()
    labels = test["label"].map({name: index for index, name in enumerate(CLASS_NAMES)}).to_numpy()
    calibrated = calibrated_probabilities(raw, temperature)
    result = {
        "git_commit": git_commit(), "model": model_name, "regime": regime, "seed": seed,
        "manifest_sha256": sha256_file(manifest_path), "test_rows": int(len(test)),
        "temperature": float(temperature),
        "before_temperature": classification_metrics(labels, raw, CLASS_NAMES),
        "after_temperature": classification_metrics(labels, calibrated, CLASS_NAMES),
        "source_run": str(run_dir / "run.json"),
        "command": "python scripts/evaluate_v2.py",
    }
    output = ROOT / "results/v2/runs" / model_name / regime
    output.mkdir(parents=True, exist_ok=True)
    (output / f"seed_{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(run_dir / "test_predictions.npz", row_ids=test["row_id"].to_numpy(),
                        lots=test["lot_name"].to_numpy(dtype=str), labels=labels,
                        probabilities=calibrated, embeddings=embeddings)
    return result, test, calibrated


def macro_f1(y_true, y_pred, classes=9):
    confusion = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)
    tp = np.diag(confusion); fp = confusion.sum(0) - tp; fn = confusion.sum(1) - tp
    scores = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(classes, float), where=(2 * tp + fp + fn) > 0)
    return float(scores.mean())


def paired_bootstrap(test, labels, predictions_a, predictions_b, seed=20261218, replicates=10000):
    lots = test["lot_name"].astype(str).to_numpy(); unique = np.unique(lots)
    indices = {lot: np.flatnonzero(lots == lot) for lot in unique}; rng = np.random.default_rng(seed)
    differences = np.empty(replicates, dtype=float)
    for iteration in range(replicates):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        chosen = np.concatenate([indices[lot] for lot in sampled])
        seed_differences = [macro_f1(labels[chosen], left[chosen]) - macro_f1(labels[chosen], right[chosen])
                            for left, right in zip(predictions_a, predictions_b)]
        differences[iteration] = np.mean(seed_differences)
    return {"replicates": replicates, "mean": float(differences.mean()),
            "ci_95": [float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/processed/v2"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    args = parser.parse_args(); device = resolve_device(args.device)
    collected, predictions = {}, defaultdict(dict); common_test = None; common_labels = None
    for model in MODELS:
        for regime in REGIMES:
            for seed in SEEDS:
                result, test, probabilities = evaluate_run(model, regime, seed, args.manifest_dir, device, args.batch_size)
                collected[(model, regime, seed)] = result
                predictions[(model, regime)][seed] = probabilities.argmax(1)
                if common_test is None: common_test, common_labels = test, test["label"].map({name: index for index, name in enumerate(CLASS_NAMES)}).to_numpy()
                elif test["row_id"].tolist() != common_test["row_id"].tolist(): raise AssertionError("non-identical test cohort")

    aggregate = {"git_commit": git_commit(), "models": {}}
    gap = {"git_commit": git_commit(), "estimand": "difference between the complete random and lot-disjoint split-and-training procedures", "models": {}}
    for model in MODELS:
        aggregate["models"][model] = {}
        for regime in REGIMES:
            values = [collected[(model, regime, seed)]["after_temperature"] for seed in SEEDS]
            aggregate["models"][model][regime] = {
                metric: {"mean": float(np.mean([value[metric] for value in values])),
                         "std": float(np.std([value[metric] for value in values], ddof=1)),
                         "seeds": {str(seed): float(collected[(model, regime, seed)]["after_temperature"][metric]) for seed in SEEDS}}
                for metric in ("macro_f1", "balanced_accuracy", "ece_15", "negative_log_likelihood", "brier_score")
            }
        left = [predictions[(model, "random")][seed] for seed in SEEDS]
        right = [predictions[(model, "lot_disjoint")][seed] for seed in SEEDS]
        seed_differences = [macro_f1(common_labels, a) - macro_f1(common_labels, b) for a, b in zip(left, right)]
        gap["models"][model] = {"seed_differences": dict(zip(map(str, SEEDS), map(float, seed_differences))),
                                "mean": float(np.mean(seed_differences)), "std": float(np.std(seed_differences, ddof=1)),
                                "paired_lot_cluster_bootstrap": paired_bootstrap(common_test, common_labels, left, right, replicates=args.bootstrap_replicates)}
    destination = ROOT / "results/v2"; destination.mkdir(parents=True, exist_ok=True)
    (destination / "aggregate_metrics.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    (destination / "split_gap.json").write_text(json.dumps(gap, indent=2) + "\n")
    calibration = {model: {regime: {
        "ece_before_mean": float(np.mean([collected[(model, regime, seed)]["before_temperature"]["ece_15"] for seed in SEEDS])),
        "ece_after_mean": float(np.mean([collected[(model, regime, seed)]["after_temperature"]["ece_15"] for seed in SEEDS]))}
        for regime in REGIMES} for model in MODELS}
    (destination / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    print(json.dumps({"aggregate": aggregate, "gap": gap}, indent=2))


if __name__ == "__main__": main()
