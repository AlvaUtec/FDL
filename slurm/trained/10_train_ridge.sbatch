#!/bin/bash
#SBATCH --job-name=swp-train-ridge
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=32               # the 72 leads are fitted in parallel (joblib)
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
source slurm/trained/_env.sh
python scripts/trained/train_ridge.py --config "$CFG"
