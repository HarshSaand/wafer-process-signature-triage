# WM-811K v2 data provenance

Accessed 2026-12-18 from the public Kaggle API for `qingyi/wm811k-wafer-map`, a mirror of the MIR Lab LSWMD/WM-811K release.

- Dataset page: https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map
- API metadata endpoint: https://www.kaggle.com/api/v1/datasets/view/qingyi/wm811k-wafer-map
- API licence field: **CC0: Public Domain**
- Archive: `wm811k-wafer-map.zip`, 156,170,785 bytes
- Archive SHA-256: `0e4bd4316a110a04e475a88071f5e1c7fe4303b12ee53c851d2cae4d995a93e2`
- Extracted `LSWMD.pkl` SHA-256: `1d04fccb3dd3176b276878b926b20fead7e077c5751e4d353ea9741a5e7b5c65`
- Raw rows: 811,457; labelled: 172,950; unlabelled: 638,507; lots: 46,293
- Raw fields: `waferMap`, `dieSize`, `lotName`, `waferIndex`, `trianTestLabel`, `failureType`

The raw pickle is treated as untrusted input and is processed only after its hash is verified. Raw data, cached maps and model checkpoints are excluded from Git. The repository does not redistribute the dataset.

Original scholarly source: Ming-Ju Wu, Jyh-Shing R. Jang, and Jui-Long Chen, “Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets,” *IEEE Transactions on Semiconductor Manufacturing*, 28(1), 2015. DOI: https://doi.org/10.1109/TSM.2014.2364237

Machine-readable audit: `results/v2/data_audit.json`. Frozen manifests and their hashes: `results/v2/split_audit.json`.
