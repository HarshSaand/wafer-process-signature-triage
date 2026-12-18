#!/bin/bash
#SBATCH --job-name=wpst-eval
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
python scripts/evaluate_v2.py --device cuda
python scripts/retrieval_v2.py --device cuda
python scripts/score_unlabelled_v2.py --device cuda
