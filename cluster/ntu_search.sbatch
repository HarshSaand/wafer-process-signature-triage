#!/bin/bash
#SBATCH --job-name=wpst-search
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=06:00:00
#SBATCH --array=0-3%1
#SBATCH --output=work/slurm/%x-%A_%a.out
set -euo pipefail
module load python312
source .venv-ntu/bin/activate
mkdir -p work/slurm
models=(fusion fusion resnet18 resnet18)
regimes=(random lot_disjoint random lot_disjoint)
python scripts/search_v2.py --model "${models[$SLURM_ARRAY_TASK_ID]}" --regime "${regimes[$SLURM_ARRAY_TASK_ID]}" --device cuda
