# Wafer Process-Signature Triage

Project report | Harsh Saand | 22 September 2026

## The problem

A wafer map contains spatial information that a single defect count loses. This project identifies recurring map patterns and places a prediction beside similar cases for engineering review.

## What a user gets

Upload a wafer-map image to obtain nine-class rankings, spatial descriptors, a review route and nearest training examples. The output supports investigation of a pattern; it does not identify its physical cause.

## Practical value

The useful handoff is a prioritised, explainable case for a reviewer. The recorded grouped test supports pattern recognition on the curated image release. No tool, lot or recipe data is present to measure manufacturing root-cause accuracy or yield improvement.

## Logic and flow

```mermaid
flowchart TD
  N0["Wafer-map image"]
  N1["Cartesian + polar views + 17 descriptors"]
  N2["Fusion CNN"]
  N3["Temperature scaling + review routing"]
  N4["Class ranking + similar maps + JSON"]
  N0 --> N1
  N1 --> N2
  N2 --> N3
  N3 --> N4
```

<details>
<summary><strong>Dataset at a glance</strong></summary>

The audited Kaggle image release contains **902 JPEG wafer-map images, each 32 × 32 pixels**, arranged in nine label folders: Center (100), Donut (102), Edge Local (103), Edge Ring (102), Local (100), Scratch (100), near full (95), none (100) and random (100). One item is a small spatial defect-pattern image with its folder-derived class; not a process recipe, sensor trace or verified root-cause record.

| Partition | Images | Perceptual groups |
|---|---:|---:|
| Training | 627 | 615 |
| Validation | 137 | 135 |
| Test | 138 | 138 |

All 902 byte hashes are unique; the audit identifies 888 perceptual groups. Grouping is performed within label folders and keeps related images in one partition; cross-label near-duplicate checks remain a limitation. This is a **curated image derivative, not the full 811,457-wafer WM-811K collection**. It lacks lot/tool/recipe metadata. Source and access details: [`DATA_PROVENANCE.md`](https://github.com/HarshSaand/wafer-process-signature-triage/blob/3da4e35421a2d109c2e522f3c0a3313da523e668/DATA_PROVENANCE.md); exact counts: [`manifest.summary.json`](https://github.com/HarshSaand/wafer-process-signature-triage/blob/3da4e35421a2d109c2e522f3c0a3313da523e668/data/processed/manifest.summary.json).

</details>

<details>
<summary><strong>Technical snapshot</strong></summary>

| Question | Implementation |
|---|---|
| What is the task? | Nine-class wafer-map pattern triage |
| What does the model see? | Cartesian image, polar image, and a 17-value engineer-readable spatial signature |
| How is leakage controlled? | Exact and perceptual groups found within each label folder remain within one partition; a global cross-label duplicate audit is a documented follow-up |
| How is confidence handled? | Validation-only temperature scaling and an adjustable review threshold |
| What supports interpretation? | Spatial descriptors, calibrated class ranking, and similar known cases |
| What is the operational boundary? | Review prioritization and hypothesis support, not causal root-cause diagnosis |

</details>

<details>
<summary><strong>What is implemented</strong></summary>

- Duplicate-aware dataset audit and reproducible train/validation/test manifest
- Interpretable 17-value spatial signature (radial, angular, density, centroid,
  and anisotropy descriptors)
- WPST fusion CNN with Cartesian and polar views plus engineered descriptors
- Class-weighted training, validation-only temperature calibration, and a
  balanced logistic-regression baseline
- Macro-F1, balanced accuracy, per-class precision/recall, confusion matrix,
  and calibration evaluation
- Streamlit workbench with uncertainty routing and similar-case retrieval
- Command-line inference, automated tests, and reproducibility controls

The included seed-42 run achieved **0.812 macro-F1** and **0.812 balanced
accuracy** on the untouched 138-image grouped test split; the engineered-feature
logistic baseline achieved 0.140 macro-F1. These results apply only to this
curated JPEG derivative and exact manifest. See `outputs/metrics.json` and the
technical report for per-class findings and limitations.

This is a single-seed result with 15-16 test examples per class. The baseline is an exploratory engineered-feature comparator, not sufficient evidence that the fusion architecture is superior in general. Multiple-seed confidence intervals, stronger image-only and descriptor-only baselines, and a global cross-label near-duplicate audit remain important follow-up work.

</details>

<details>
<summary><strong>Command-line inference</strong></summary>

The CLI computes the same 17 descriptors automatically. Advanced users may
override them with `--features` in the checkpoint's displayed order.

```bash
python scripts/infer.py path/to/wafer.jpg --checkpoint artifacts/model.pt --top-k 3
```

It prints JSON containing the calibrated prediction, top-three probabilities,
and nearest known training cases when reference embeddings are available.

</details>

<details>
<summary><strong>Reproducibility and interpretation</strong></summary>

- Default random seed: 42; split groups prevent exact/perceptual groups from
  crossing train, validation, and test partitions.
- Class weighting and macro metrics reduce the chance that majority classes
  obscure weak minority-class behavior.
- Temperature scaling is fitted on validation logits only; test labels remain
  unseen until final evaluation.
- Similarity uses learned embeddings and is an inspection aid, not causal
  evidence.
- Folder labels, low image resolution, curated sampling, and missing fab context
  limit external validity. Production use would require fab-owned validation,
  temporal/lot splits, OOD monitoring, traceability, and human governance.

</details>

## Evidence and reproduction references

Source revision: 3da4e35421a2d109c2e522f3c0a3313da523e668

- [README.md](https://github.com/HarshSaand/wafer-process-signature-triage/blob/3da4e35421a2d109c2e522f3c0a3313da523e668/README.md)
- [docs/output-example.json](https://github.com/HarshSaand/wafer-process-signature-triage/blob/3da4e35421a2d109c2e522f3c0a3313da523e668/docs/output-example.json)
- [outputs/metrics.json](https://github.com/HarshSaand/wafer-process-signature-triage/blob/3da4e35421a2d109c2e522f3c0a3313da523e668/outputs/metrics.json)

This report describes the source and saved evidence at the revision above. Training and full benchmark runs were not repeated for this documentation release. Dataset, model and dependency licences remain separate from the project documentation.
