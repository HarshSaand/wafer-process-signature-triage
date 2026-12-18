#!/usr/bin/env python3
"""Validation-only bounded hyperparameter search for v2 models."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SEARCH = {
    "boosting": [
        {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31, "min_samples_leaf": 30, "l2_regularization": 0.1},
        {"learning_rate": 0.08, "max_iter": 250, "max_leaf_nodes": 63, "min_samples_leaf": 30, "l2_regularization": 0.1},
        {"learning_rate": 0.05, "max_iter": 350, "max_leaf_nodes": 63, "min_samples_leaf": 50, "l2_regularization": 1.0},
        {"learning_rate": 0.10, "max_iter": 200, "max_leaf_nodes": 31, "min_samples_leaf": 50, "l2_regularization": 1.0},
    ],
    "fusion": [
        {"learning_rate": 0.001, "weight_decay": 0.0001, "width": 24, "dropout": 0.2, "batch_size": 256, "workers": 4},
        {"learning_rate": 0.0005, "weight_decay": 0.001, "width": 32, "dropout": 0.3, "batch_size": 256, "workers": 4},
        {"learning_rate": 0.002, "weight_decay": 0.0001, "width": 24, "dropout": 0.3, "batch_size": 256, "workers": 4},
    ],
    "resnet18": [
        {"learning_rate": 0.001, "weight_decay": 0.0001, "batch_size": 128, "workers": 4},
        {"learning_rate": 0.0005, "weight_decay": 0.001, "batch_size": 128, "workers": 4},
        {"learning_rate": 0.002, "weight_decay": 0.0001, "batch_size": 128, "workers": 4},
    ],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", choices=["random", "lot_disjoint"], required=True)
    parser.add_argument("--model", choices=list(SEARCH), required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("results/v2/search"))
    args = parser.parse_args()
    trials = []
    for index, config in enumerate(SEARCH[args.model]):
        directory = args.output / args.model / args.regime / f"trial_{index:02d}"
        command = [sys.executable, str(ROOT / "scripts/train_v2.py"), "--regime", args.regime,
                   "--model", args.model, "--seed", "314159", "--config", json.dumps(config),
                   "--output", str(directory), "--device", args.device, "--max-epochs", "40",
                   "--patience", "6"]
        subprocess.run(command, cwd=ROOT, check=True)
        report = json.loads((directory / "run.json").read_text())
        trials.append({"trial": index, "config": config, "validation": report["validation"],
                       "run": str(directory / "run.json")})
    chosen = max(trials, key=lambda trial: (trial["validation"]["macro_f1"], -trial["validation"]["nll"]))
    summary = {"model": args.model, "regime": args.regime, "search_seed": 314159,
               "test_accessed": False, "trials": trials, "chosen": chosen,
               "command": " ".join(sys.argv)}
    destination = args.output / args.model / f"{args.regime}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
