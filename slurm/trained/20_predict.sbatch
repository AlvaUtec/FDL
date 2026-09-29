#!/bin/bash
#SBATCH --job-name=swp-predict
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-15                     # one task per shard (= predict.n_shards)
#SBATCH --output=logs/%x_%A_%a.out
# MODEL must be passed: sbatch --export=ALL,MODEL=xgb slurm/trained/20_predict.sbatch
source slurm/trained/_env.sh
python scripts/trained/predict.py --config "$CFG" --model "${MODEL:?set MODEL}" --shard "${SLURM_ARRAY_TASK_ID}"
