#!/bin/bash
#SBATCH --job-name=swp-evaluate
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
source slurm/trained/_env.sh
python scripts/trained/evaluate.py --config "$CFG"
