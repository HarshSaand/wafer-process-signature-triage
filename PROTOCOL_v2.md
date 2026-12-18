# WPST v2 Experimental Protocol

Status: **proposed, awaiting approval**  
Branch: `v2-full-wm811k-study`  
Protocol version: 2.0, 2026-12-18  
Scope: full-scale WM-811K classification, split-leakage study, calibration and retrieval  

No v2 data has been downloaded and no v2 model has been trained or evaluated. Values that must be established from the downloaded release are marked `[NOT MEASURED]`.

## 1. Research question and hypotheses

**Primary question.** How much does wafer-level random splitting inflate macro-F1 relative to a lot-disjoint split when both regimes use the same labelled WM-811K release, matched training sizes and the same test wafers?

**Primary hypothesis H1.** Allowing lots to overlap between training and test will increase test macro-F1 relative to a lot-disjoint regime. This remains a hypothesis until the paired analysis is complete.

**Secondary hypotheses.**

- H2: a tuned gradient-boosted model on spatial features will materially improve on the v1 logistic-regression baseline.
- H3: the existing Cartesian/polar fusion model will retain useful performance after being adapted from rendered JPEGs to categorical wafer maps.
- H4: validation-fit temperature scaling will reduce ECE without changing predicted classes.
- H5: embeddings learned under the lot-disjoint regime will retrieve same-label training wafers above the class-prior baseline.

No hypothesis may be described as confirmed before the preregistered analysis is written to `results/v2/*.json`.

## 2. Study boundaries

- v1 remains the existing 902-image derivative study. Its artifacts and claims will be preserved under `results/v1/` during the implementation phase.
- v2 uses only the public WM-811K/LSWMD release. It will not use A*STAR, Tetherfi or any other internship data, code or metadata.
- The task is spatial pattern classification and retrieval. It does not infer process root cause, recommend recipes, validate production disposition or establish transfer to another fab.
- Only single-label records with a valid `failureType` are used for supervised training and evaluation. Unlabelled records are reserved for the exploratory open-set analysis.
- The label `none` is a valid class. An empty array, Python null or missing label is unlabelled and must not be converted to `none`.

## 3. Data sources, licences and approval gates

| Dataset or component | Intended use | Expected contents, to be verified | Licence or terms status | Gate |
|---|---|---|---|---|
| Full WM-811K / LSWMD, Kaggle mirror `qingyi/wm811k-wafer-map`, originating from MIR Lab | Primary v2 supervised and unlabelled study | 811,457 wafer maps; approximately 172,950 labelled records and 638,507 unlabelled records; fields `waferMap`, `dieSize`, `lotName`, `waferIndex`, `trainTestLabel` or misspelled equivalent, and `failureType` | **[NOT VERIFIED, BLOCKING]**. Public access and academic provenance are documented, but a clear dataset reuse licence was not visible in the reviewed sources. Kaggle terms are not a substitute for a dataset licence. | Do not download onto NTU resources or begin v2 processing until the dataset page licence/terms and original-source terms are captured in `DATA_PROVENANCE.md` and approved. |
| Current 902-image Kaggle derivative `muhammedjunayed/wm811k-silicon-wafer-map-dataset-image` | v1 preservation only; never mixed into v2 | 902 rendered 32 by 32 JPEGs in nine folders | **[NOT VERIFIED]** in the current repo; raw files remain excluded from Git. | Preserve existing provenance and results. Do not redistribute. No new use in v2. |
| Repository source code | Implementation | Existing and new project code | MIT, as declared by the repository | Retain third-party notices and do not imply the MIT licence covers data or weights. |
| PyTorch, torchvision, scikit-learn and related packages | Models and evaluation | Versions to be pinned in `requirements-lock.txt` before execution | Package licences must be recorded from the exact locked versions. | Dependency lock and licence inventory required before cluster submission. |

Required provenance record before preprocessing:

1. exact download URL and access date;
2. dataset-page licence field or an explicit statement that no licence is provided;
3. original paper citation and source attribution;
4. archive filename, byte size and SHA-256;
5. extracted `LSWMD.pkl` SHA-256;
6. raw row count, schema, class counts, lot count and map-shape distribution generated from the local file;
7. confirmation that raw data is excluded from Git and is not redistributed.

If the licence remains unclear, the v2 experiment is blocked until the rights holder, dataset host or NTU research-data guidance resolves permitted research use.

## 4. Cohort construction and data audit

The preprocessing command will parse the pickle without relying on `dropna` for nested array labels.

### 4.1 Canonical records

Each row will store:

- source row index;
- canonical label or null;
- canonical lot name;
- wafer index;
- original map height and width;
- die count;
- original train/test marker as metadata only;
- exact-map SHA-256;
- normalized perceptual hash;
- data-source SHA-256 and code commit.

The canonical exact hash will include the original shape, dtype and categorical map bytes so that differently shaped maps cannot collide through resizing. Perceptual hashes will be computed from a documented nearest-neighbour 64 by 64 rendering and used only as an audit signal.

### 4.2 Duplicate policy

1. Audit exact duplicates globally, including across labels and lots.
2. Quarantine exact maps carrying conflicting non-null labels from all supervised splits. Report their count and class pairs; do not relabel them.
3. Assign same-label exact duplicates to one duplicate group. A group may not cross train, validation and test within either regime.
4. Report near-duplicate pairs and connected components at preregistered perceptual-distance thresholds. Near-duplicate filtering is a sensitivity analysis, not an undocumented deletion.
5. Report lots that contain multiple labels and duplicate groups that span lots.

Every exclusion reason and count will be saved. No hard class may be removed because it is rare or difficult.

### 4.3 Labelled and unlabelled cohorts

- **Supervised cohort:** all valid labelled records after only the documented integrity exclusions.
- **Unlabelled cohort:** all valid maps with no label. It is never used to tune supervised metrics in this protocol.
- Expected counts are provisional until the audit runs. The audit output is the source of truth.

## 5. Split design

### 5.1 Fixed split seed and sizes

- Split seed: `20261218`.
- Target fractions: 70 percent train, 15 percent validation and 15 percent test after integrity exclusions.
- The exact sample counts will be determined once from the audited labelled cohort and saved in both manifests.
- Both regimes will use the same test wafers and the same number of training and validation wafers per class. When the lot-disjoint constraint reduces the available cohort, the random regime will be deterministically downsampled to the lot-disjoint regime's per-class counts.
- The training records necessarily differ between regimes. The comparison therefore estimates the performance difference between these two complete split-and-training procedures; it does not identify a causal effect of lot overlap in isolation.

### 5.2 Common paired test cohort

The test cohort will be selected first as a fixed, class-stratified sample of wafers drawn across lots while keeping exact-duplicate groups intact. All models in both regimes will be evaluated on these identical test records. The test manifest is frozen before training and its labels are inaccessible to training, hyperparameter search, early stopping and calibration.

For Regime B, every non-test wafer belonging to a lot represented in the test cohort is excluded from training and validation. For Regime A, those non-test same-lot wafers remain eligible for random train or validation assignment. This deliberate difference creates the lot-overlap condition being measured without placing the same wafer or exact duplicate group in more than one partition. The number of overlapping lots and eligible same-lot training wafers is saved.

### 5.3 Regime A: random stratified, duplicate-safe

- Training and validation wafers are sampled by class from the remaining labelled cohort.
- Exact-duplicate groups remain intact.
- Other wafers from a test or validation lot may appear in training. This lot overlap is deliberate and quantified.
- Train, validation and test sample counts match Regime B per class.

### 5.4 Regime B: lot-disjoint grouped

- `lotName` is the grouping key.
- No lot may appear in more than one partition.
- All non-test records from lots represented in the common test cohort are excluded from Regime B training and validation and logged as the lot-disjoint exclusion set.
- Exact-duplicate groups remain intact. If a duplicate group spans lots, all connected lots are treated as one super-group for assignment.
- The allocator optimizes class representation while preserving whole groups. Deviations from target counts are reported, not silently corrected by breaking groups.

### 5.5 Mandatory split checks

Automated tests must establish for each manifest:

- row IDs are unique and partitions are exhaustive;
- no exact duplicate group crosses partitions;
- Regime B has zero lot overlap;
- Regime A's lot overlap counts are explicitly recorded;
- the two regimes have identical test row IDs;
- Regime B has no training or validation record from a common-test lot, while Regime A's same-lot counts are explicitly recorded;
- train and validation counts match across regimes by class, or any unavoidable difference is reported before training;
- train and validation lot counts, class counts, map-shape distributions, die-count distributions and duplicate-group counts are saved side by side so residual cohort differences remain visible;
- conflicting-label duplicates are absent from supervised manifests;
- hashes of the raw file, manifest and split configuration are saved.

CI tests will use small synthetic fixtures and will not download WM-811K.

## 6. Input representation and resize rule

Original categorical maps use `0` for outside-wafer, `1` for normal die and `2` for failed die. The default neural input is three binary channels, one per value. Maps are resized to 64 by 64 using nearest-neighbour interpolation only. No bilinear interpolation is allowed for categorical states.

The resize implementation will preserve the wafer aspect ratio by fitting the map inside a 64 by 64 canvas and symmetric zero-padding the remainder. It will not stretch rectangular maps. Padding is outside-wafer in the categorical representation.

Geometric augmentation is limited to rotations by multiples of 90 degrees and horizontal or vertical flips, applied to training only. Results without augmentation remain the primary analysis unless validation-only selection chooses the preregistered augmented configuration. No class is synthetically oversampled to match the `none` class.

## 7. Models

All models use identical split manifests and class labels.

### M0: class-prior and majority references

- majority-class predictor;
- class-prior probabilistic predictor for calibration context.

These are references, not competitive models.

### M1: engineered-feature gradient boosting

- A documented spatial-feature vector derived from the original categorical map, including defect density, centroid, radial bands, angular sectors, connected components, anisotropy and edge concentration.
- `HistGradientBoostingClassifier` or an equivalently maintained gradient-boosting implementation selected before execution.
- Class-balanced sample weights.
- Hyperparameters considered: learning rate, maximum leaves, maximum depth, minimum samples per leaf and L2 regularization.
- Logistic regression from v1 remains a historical comparator but is not the v2 strong baseline.

### M2: adapted WPST fusion CNN

- The existing Cartesian and polar encoders plus engineered spatial features.
- Three-channel categorical input and the aspect-preserving resize rule above.
- Polar transformation, feature normalization and fusion dimensions will be documented in the saved run configuration.
- Weighted cross-entropy is the default loss.

### M3: stronger image backbone

- ResNet-18 trained from scratch on the same three-channel categorical input.
- No ImageNet weights are used in the primary protocol, avoiding an unverified pretrained-data licensing dependency and keeping the comparison explicit.
- The classification head has nine outputs. Weighted cross-entropy is the default loss.
- A pretrained variant requires a protocol amendment that records weight provenance, terms and validation-only justification before it is run.

Model size, trainable parameters and inference latency will be saved, but no serving or production claim is planned.

## 8. Hyperparameter search and training

### 8.1 Seeds

Stochastic training seeds are fixed to:

`17, 29, 42, 73, 101`

Python, NumPy, PyTorch CPU and CUDA seeds will be set. Deterministic algorithms will be enabled where supported; any nondeterministic operation will be logged.

### 8.2 Search budget

- Hyperparameter search is conducted separately for each model and split regime using validation data only.
- Maximum 20 trials for M1 and maximum 12 trials each for M2 and M3.
- One search seed, `314159`, defines trial generation.
- The objective is validation macro-F1. Ties within `0.001` are resolved by lower validation negative log-likelihood, then lower model complexity.
- Test labels and metrics are unavailable to the search process.
- Once a configuration is selected, it is frozen and trained with all five seeds.

### 8.3 Neural optimization

- Optimizer: AdamW.
- Maximum epochs: 100.
- Mixed precision: CUDA automatic mixed precision.
- Initial batch size: 256 for M2 and 128 for M3, reduced only for out-of-memory errors and then fixed across regimes for that model.
- Gradient accumulation may preserve the effective batch size. The physical and effective batch sizes must both be logged.
- Learning-rate schedule and weight decay are selected only through the validation search space recorded in the run config.

### 8.4 Stopping and checkpoint rule

- Evaluate validation macro-F1 at the end of each epoch.
- Save the checkpoint with the highest validation macro-F1.
- Early stop after 12 consecutive epochs without an improvement of at least `0.001` macro-F1.
- If macro-F1 ties, select lower validation negative log-likelihood, then the earlier epoch.
- Temperature scaling is fit once on validation logits from the selected checkpoint.
- The test set is evaluated once per frozen seed checkpoint after every model, configuration and calibration choice is locked.

Any rerun caused by infrastructure failure is logged and does not authorize a new model choice.

## 9. Metrics and statistical analysis

### 9.1 Primary outcome

Test macro-F1 under Regime A minus test macro-F1 under Regime B for each matched model and seed. This is the gap between the two specified split-and-training procedures, including their different training records. It is not described as the isolated causal effect of lot overlap.

Report:

- each seed;
- mean and standard deviation across five seeds;
- a 95 percent paired cluster-bootstrap interval from 10,000 replicates: sample test lots with replacement, include every test wafer from each sampled lot, compute macro-F1 for both regimes on the identical resample for each seed, subtract Regime B from Regime A, then average the five seed-specific differences; use the 2.5th and 97.5th percentiles of those replicate mean differences;
- the paired random-minus-lot-disjoint gap on the identical test records;
- side-by-side training-cohort summaries so the result is not attributed to lot overlap alone.

The effect size and paired cluster-bootstrap interval are the inferential result. No hypothesis-test p-value is planned for the non-additive macro-F1 outcome.

### 9.2 Classification outcomes

- macro-F1;
- balanced accuracy;
- per-class recall, precision, F1 and support;
- confusion matrix;
- overall accuracy as a secondary descriptive metric.

No micro or accuracy result may replace macro-F1 in the headline because of class imbalance.

### 9.3 Calibration

- ECE with 15 fixed equal-width bins before and after temperature scaling;
- negative log-likelihood and multiclass Brier score before and after scaling;
- reliability table with bin counts, confidence and accuracy.

Temperature is fit only on validation logits for the same model seed and regime.

### 9.4 Retrieval

- Queries: the common labelled test cohort.
- Index: training embeddings from the same lot-disjoint model seed only.
- Similarity: cosine similarity.
- Metrics: precision at 1, 5 and 10, macro-averaged by query class.
- Relevance: same failure-pattern label. Lot-disjointness prevents same-lot retrieval.
- Baseline: expected precision from the indexed class distribution.

### 9.5 Unlabelled open-set exploration

The frozen lot-disjoint models will score the unlabelled cohort after supervised evaluation. Report score and embedding-distance distributions, class assignment frequencies and a fixed, seeded review sample. Because ground-truth labels are absent, this section reports **no accuracy, recall, novelty-detection rate or open-set performance claim**.

## 10. Result files and claim discipline

Implementation will create:

```text
results/
  v1/                         # preserved current outputs
  v2/
    data_audit.json
    split_random.json
    split_lot_disjoint.json
    split_audit.json
    search/<model>/<regime>.json
    runs/<model>/<regime>/<seed>.json
    aggregate_metrics.json
    split_gap.json
    calibration.json
    retrieval.json
    open_set.json
    compute.json
```

Every JSON will contain the Git commit, raw-data SHA-256, manifest SHA-256, model configuration, seed and generation command. `CLAIMS.md` will map each public number to a v2 JSON file and regeneration command. Unmeasured fields remain `[NOT MEASURED]`.

The v1 README claims remain in place until v2 is complete. A later implementation phase will add the required v1-to-v2 changelog table without deleting negative results that still apply.

## 11. Compute plan

### 11.1 CPU, memory and storage

- Data audit, hashing, manifest generation and gradient boosting: CPU.
- Minimum recommended RAM: 16 GB; 32 GB preferred for safe pickle parsing and feature extraction.
- Working storage: reserve at least 15 GB for the raw archive, extracted pickle, manifests, cached processed arrays, checkpoints and logs. Actual use is `[NOT MEASURED]`.
- Raw data and large caches remain outside Git.

### 11.2 GPU

- Hardware: one NTU NVIDIA GPU with at least 16 GB VRAM. A 24 GB or larger GPU is preferred for stable batch sizes and search throughput.
- CUDA mixed precision is required for M2 and M3 unless a documented compatibility issue prevents it.
- Planned batch sizes: M2 physical 256; M3 physical 128; reduce only after a recorded out-of-memory event.
- Reserve ceiling: 60 GPU-hours for validation search plus five-seed final training across two regimes. This is a planning ceiling, not a measured requirement.
- Actual GPU model, GPU-hours, wall time, precision, batch sizes and peak memory are `[NOT MEASURED]` and must be written per run to `results/v2/compute.json`.
- Cluster job scripts will target the scheduler actually documented by NTU. Scheduler type, queue, time limit and module/container versions are `[NOT VERIFIED]`; no SLURM assumption will be encoded until confirmed.

No private employer data or credentials may be copied to NTU storage or job logs.

## 12. Reproducibility and execution gates

Before the first training job:

1. approve this protocol;
2. resolve the dataset licence gate;
3. record dataset and extracted-file hashes;
4. implement and test both split builders;
5. freeze and hash both manifests;
6. pin dependencies in `requirements-lock.txt`;
7. record package licences;
8. confirm the NTU scheduler and acceptable-use requirements;
9. create `results/v1/`, `results/v2/`, `CLAIMS.md` and `CHANGELOG.md` without changing v1 claims;
10. commit all protocol, provenance and split code before any test evaluation.

The test-evaluation command must refuse to run unless it can verify the approved protocol version, frozen manifest hashes and a clean Git commit. One later top-level command will regenerate all v2 tables from saved checkpoints and immutable manifests; it will not silently retrain or retune models.

## 13. Stop conditions and acceptance criteria

Stop the v2 study when all of the following are satisfied:

- both split regimes are reproducible by one documented preparation command;
- all split leakage tests pass;
- M1, M2 and M3 complete five frozen seeds in both regimes, or a documented compute/failure reason is recorded;
- the paired random-versus-lot-disjoint macro-F1 gap and interval are saved;
- calibration and per-class tables are saved;
- retrieval precision at k is saved for the lot-disjoint index;
- unlabelled scoring is clearly labelled exploratory;
- compute and provenance records are complete;
- all public claims are traceable through `CLAIMS.md`;
- README limitations are changed only where a saved measurement warrants it.

A worse v2 result, a non-significant split gap or a failed hypothesis is still a completed result and must be reported.

## 14. Approval record

Protocol approval: **pending**  
Approved by: `[PENDING]`  
Approval date: `[PENDING]`  
Permitted next phase after approval: data-licence resolution, provenance capture and split implementation only. Training and test evaluation require the remaining execution gates above.
