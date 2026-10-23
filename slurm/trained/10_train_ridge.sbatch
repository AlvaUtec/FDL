#!/bin/bash
#SBATCH --job-name=swp-train-ridge
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8                # 72 leads in parallel (joblib); x3_insitu took 31 s on 32 CPUs
#SBATCH --mem=32G
#SBATCH --time=01:00:00                  # short requests start sooner on a busy cluster (backfill)
#SBATCH --output=logs/%x_%j.out
source slurm/trained/_env.sh
python scripts/trained/train_ridge.py --config "$CFG"
