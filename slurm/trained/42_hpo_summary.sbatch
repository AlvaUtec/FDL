#!/bin/bash
#SBATCH --job-name=swp-hpo-summary
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%j.out
source slurm/trained/_env.sh
python scripts/trained/hpo_summary.py --config "$CFG"
