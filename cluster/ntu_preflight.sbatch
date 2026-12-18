#!/bin/bash
#SBATCH --job-name=wpst-preflight
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=work/slurm/%x-%j.out
set -euo pipefail
module load python312
source .venv-ntu/bin/activate
mkdir -p work/slurm
nvidia-smi
python - <<'PY'
import torch
print({"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
       "cuda_runtime": torch.version.cuda,
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
assert torch.cuda.is_available()
x = torch.randn(1024, 1024, device="cuda")
print({"matmul_sum": float((x @ x).sum()), "peak_bytes": torch.cuda.max_memory_allocated()})
PY
python -m pytest -q
