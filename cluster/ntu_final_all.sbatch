#!/bin/bash
#SBATCH --job-name=wpst-final-all
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=06:00:00
#SBATCH --output=work/slurm/%x-%j.out
set -euo pipefail
module load python312
source .venv-ntu/bin/activate
mkdir -p work/slurm
for model in boosting fusion resnet18; do
  for regime in random lot_disjoint; do
    python scripts/run_final_v2.py --model "$model" --regime "$regime" --device cuda
  done
done
