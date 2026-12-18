# Third-party licence inventory

The repository source is MIT-licensed. That licence does not grant rights to third-party data or generated weights.

| Component | Licence | Use |
|---|---|---|
| WM-811K Kaggle mirror (`qingyi/wm811k-wafer-map`) | CC0: Public Domain | v2 data |
| NumPy | BSD-3-Clause | arrays and numerics |
| pandas | BSD-3-Clause | manifests |
| scikit-learn | BSD-3-Clause | boosting and metrics |
| SciPy | BSD-3-Clause | calibrated probabilities |
| PyTorch / torchvision | BSD-style | neural models |
| Pillow | HPND | image utilities |
| PyArrow | Apache-2.0 | Parquet manifests |
| Streamlit | Apache-2.0 | inspection interface |

Exact installed versions are recorded in `requirements-lock.txt`; cluster jobs also save runtime versions in each `run.json`.
