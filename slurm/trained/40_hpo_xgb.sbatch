#!/bin/bash
#SBATCH --job-name=swp-hpo-xgb
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-31                     # one task per trial (= hpo.xgb.n_trials)
#SBATCH --output=logs/%x_%A_%a.out
source slurm/trained/_env.sh
python scripts/trained/hpo.py --config "$CFG" --model xgb --trial "${SLURM_ARRAY_TASK_ID}"
