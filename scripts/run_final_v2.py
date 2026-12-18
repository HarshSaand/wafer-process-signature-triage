#!/usr/bin/env python3
"""Train five frozen seeds from validation-only search selections."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [17, 29, 42, 73, 101]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["boosting", "fusion", "resnet18"], required=True)
    parser.add_argument("--regime", choices=["random", "lot_disjoint"], required=True)
    parser.add_argument("--seed-index", type=int, help="Run one seed for a Slurm array task")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    search = json.loads((ROOT / "results/v2/search" / args.model / f"{args.regime}.json").read_text())
    config = search["chosen"]["config"]
    seeds = [SEEDS[args.seed_index]] if args.seed_index is not None else SEEDS
    for seed in seeds:
        output = ROOT / "work/v2_final" / args.model / args.regime / f"seed_{seed}"
        command = [sys.executable, str(ROOT / "scripts/train_v2.py"), "--model", args.model,
                   "--regime", args.regime, "--seed", str(seed), "--config", json.dumps(config),
                   "--output", str(output), "--device", args.device]
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__": main()
