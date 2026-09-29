#!/bin/bash
#SBATCH --job-name=swp-train-xgb
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1                     # XGBoost hist on CUDA; also runs on CPU if no GPU
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-7                      # one task per group of leads (= models.xgb.n_tasks)
#SBATCH --output=logs/%x_%A_%a.out
source slurm/trained/_env.sh
python scripts/trained/train_xgb.py --config "$CFG" --task "${SLURM_ARRAY_TASK_ID}"
