#!/usr/bin/env python3
"""Train one validation-selected WM-811K v2 run without touching the test split."""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, log_loss
from sklearn.utils.class_weight import compute_sample_weight
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from wafer_process_ai.model import TemperatureScaler
from wafer_process_ai.v2_data import CLASS_NAMES, sha256_file
from wafer_process_ai.v2_models import CachedWaferDataset, build_model, training_feature_stats


def git_commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True, check=False).stdout.strip()


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    try: torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception: pass


def resolve_device(requested: str):
    if requested != "auto": return torch.device(requested)
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


def predict(model, loader, device):
    model.eval(); logits=[]; labels=[]; embeddings=[]; rows=[]; lots=[]
    with torch.no_grad():
        for image, features, target, row_id, lot in loader:
            image, features = image.to(device), features.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                output = model(image, features); embedding = model.embed(image, features)
            logits.append(output.float().cpu()); embeddings.append(embedding.float().cpu())
            labels.append(target); rows.extend(row_id.tolist()); lots.extend(lot)
    return torch.cat(logits), torch.cat(labels), torch.cat(embeddings), rows, lots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", choices=["random", "lot_disjoint"], required=True)
    parser.add_argument("--model", choices=["boosting", "fusion", "resnet18"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", default="{}", help="JSON model/training overrides")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/processed/v2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=0.001)
    args = parser.parse_args(); config = json.loads(args.config); seed_all(args.seed)
    started = time.time(); manifest_path = args.manifest_dir / f"manifest_{args.regime}.parquet"
    manifest = pd.read_parquet(manifest_path)
    maps_path, features_path = args.manifest_dir / "labeled_maps.npy", args.manifest_dir / "features.npy"
    mean, std = training_feature_stats(manifest, features_path)
    args.output.mkdir(parents=True, exist_ok=True)

    if args.model == "boosting":
        features = np.load(features_path, mmap_mode="r")
        lookup = {name: index for index, name in enumerate(CLASS_NAMES)}
        train = manifest[manifest["split"] == "train"]; val = manifest[manifest["split"] == "val"]
        train_idx, val_idx = train["map_index"].astype(int), val["map_index"].astype(int)
        x_train = (np.asarray(features[train_idx]) - mean) / std
        x_val = (np.asarray(features[val_idx]) - mean) / std
        y_train = train["label"].map(lookup).to_numpy(); y_val = val["label"].map(lookup).to_numpy()
        model = HistGradientBoostingClassifier(
            learning_rate=float(config.get("learning_rate", 0.08)),
            max_iter=int(config.get("max_iter", 250)),
            max_leaf_nodes=int(config.get("max_leaf_nodes", 31)),
            max_depth=config.get("max_depth"), min_samples_leaf=int(config.get("min_samples_leaf", 30)),
            l2_regularization=float(config.get("l2_regularization", 0.1)), random_state=args.seed,
        )
        model.fit(x_train, y_train, sample_weight=compute_sample_weight("balanced", y_train))
        probabilities = model.predict_proba(x_val)
        probability_tensor = torch.tensor(np.clip(probabilities, 1e-8, 1.0), dtype=torch.float32)
        calibration = TemperatureScaler().fit(probability_tensor.log(), torch.tensor(y_val))
        validation = {"macro_f1": float(f1_score(y_val, probabilities.argmax(1), average="macro", zero_division=0)),
                      "nll": float(log_loss(y_val, probabilities, labels=np.arange(len(CLASS_NAMES)))),
                      "temperature": float(calibration.temperature.detach())}
        joblib.dump({"model": model, "feature_mean": mean, "feature_std": std,
                     "temperature": validation["temperature"]}, args.output / "model.joblib")
        artifact = args.output / "model.joblib"
    else:
        device = resolve_device(args.device); batch_size = int(config.get("batch_size", 256 if args.model == "fusion" else 128))
        datasets = {split: CachedWaferDataset(manifest, split, maps_path, features_path, mean, std) for split in ("train", "val")}
        generator = torch.Generator().manual_seed(args.seed)
        loaders = {
            "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True, num_workers=int(config.get("workers", 4)), pin_memory=device.type == "cuda", generator=generator),
            "val": DataLoader(datasets["val"], batch_size=batch_size, shuffle=False, num_workers=int(config.get("workers", 4)), pin_memory=device.type == "cuda"),
        }
        model = build_model(args.model, len(mean), int(config.get("width", 24)), float(config.get("dropout", 0.2))).to(device)
        counts = datasets["train"].rows["label"].value_counts()
        weights = torch.tensor([len(datasets["train"]) / (len(CLASS_NAMES) * counts.get(name, 1)) for name in CLASS_NAMES], dtype=torch.float32, device=device)
        criterion = torch.nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate", 1e-3)), weight_decay=float(config.get("weight_decay", 1e-4)))
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        best = None; stale = 0; history = []
        for epoch in range(args.max_epochs):
            model.train(); loss_sum = 0.0
            for image, feature, target, _, _ in loaders["train"]:
                image, feature, target = image.to(device), feature.to(device), target.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    loss = criterion(model(image, feature), target)
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                loss_sum += float(loss.detach()) * len(target)
            val_logits, val_y, _, _, _ = predict(model, loaders["val"], device)
            probabilities = torch.softmax(val_logits, 1).numpy()
            score = float(f1_score(val_y.numpy(), probabilities.argmax(1), average="macro", zero_division=0))
            nll = float(log_loss(val_y.numpy(), probabilities, labels=np.arange(len(CLASS_NAMES))))
            history.append({"epoch": epoch + 1, "train_loss": loss_sum / len(datasets["train"]), "val_macro_f1": score, "val_nll": nll})
            improved = best is None or score > best[0] + args.min_delta or (abs(score - best[0]) <= args.min_delta and nll < best[1])
            if improved:
                best = (score, nll, epoch + 1, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}); stale = 0
            else: stale += 1
            print(json.dumps(history[-1]), flush=True)
            if stale >= args.patience: break
        model.load_state_dict(best[3]); val_logits, val_y, _, _, _ = predict(model, loaders["val"], device)
        temperature = TemperatureScaler().to(device).fit(val_logits.to(device), val_y.to(device))
        validation = {"macro_f1": best[0], "nll": best[1], "best_epoch": best[2], "temperature": float(temperature.temperature.detach().cpu())}
        artifact = args.output / "model.pt"
        torch.save({"state_dict": model.state_dict(), "model": args.model, "config": config,
                    "feature_mean": mean, "feature_std": std, "temperature": validation["temperature"],
                    "classes": CLASS_NAMES, "seed": args.seed}, artifact)
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")

    elapsed = time.time() - started
    report = {
        "git_commit": git_commit(), "manifest_sha256": sha256_file(manifest_path),
        "model": args.model, "regime": args.regime, "seed": args.seed, "config": config,
        "validation": validation, "artifact": str(artifact), "artifact_sha256": sha256_file(artifact),
        "compute": {"device": str(resolve_device(args.device)) if args.model != "boosting" else "cpu",
                    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    "precision": "amp-fp16" if torch.cuda.is_available() and args.model != "boosting" else "fp32",
                    "wall_seconds": elapsed, "gpu_hours": elapsed / 3600 if torch.cuda.is_available() and args.model != "boosting" else 0.0,
                    "batch_size": config.get("batch_size")},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__, "slurm_job_id": os.getenv("SLURM_JOB_ID")},
        "command": " ".join(sys.argv),
    }
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
