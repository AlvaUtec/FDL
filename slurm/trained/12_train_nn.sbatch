#!/bin/bash
#SBATCH --job-name=swp-train-nn
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-4                      # one task per seed (= len(models.nn.seeds)) -> ensemble
#SBATCH --output=logs/%x_%A_%a.out
source slurm/trained/_env.sh
python scripts/trained/train_nn.py --config "$CFG"
