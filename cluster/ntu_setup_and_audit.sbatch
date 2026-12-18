#!/bin/bash
#SBATCH --job-name=wpst-audit
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=06:00:00
#SBATCH --output=work/slurm/%x-%j.out
set -euo pipefail
module load python312
mkdir -p work/slurm
python -m venv .venv-ntu
source .venv-ntu/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/audit_lswmd.py
python scripts/make_v2_manifests.py >/dev/null
python -m pytest -q
