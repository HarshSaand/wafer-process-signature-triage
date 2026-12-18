#!/bin/bash
#SBATCH --job-name=wpst-final
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=06:00:00
#SBATCH --array=0-19%1
#SBATCH --output=work/slurm/%x-%A_%a.out
set -euo pipefail
module load python312
source .venv-ntu/bin/activate
mkdir -p work/slurm
models=(fusion resnet18)
regimes=(random lot_disjoint)
combo=$((SLURM_ARRAY_TASK_ID / 5))
seed_index=$((SLURM_ARRAY_TASK_ID % 5))
model_index=$((combo / 2))
regime_index=$((combo % 2))
python scripts/run_final_v2.py --model "${models[$model_index]}" --regime "${regimes[$regime_index]}" --seed-index "$seed_index" --device cuda
