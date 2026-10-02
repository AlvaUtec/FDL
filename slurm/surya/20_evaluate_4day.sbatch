#!/bin/bash
#SBATCH --job-name=surya-eval-4day
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Uses the swp env (not Surya's): scores Surya's 4-day forecasts vs references and our models.
source slurm/trained/_env.sh
python scripts/surya/evaluate_4day.py --config "$CFG"
