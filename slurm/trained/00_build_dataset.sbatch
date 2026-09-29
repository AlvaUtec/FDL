#!/bin/bash
#SBATCH --job-name=swp-dataset
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
source slurm/trained/_env.sh
python scripts/trained/build_dataset.py --config "$CFG"
