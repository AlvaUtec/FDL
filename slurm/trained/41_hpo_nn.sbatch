#!/bin/bash
#SBATCH --job-name=swp-hpo-nn
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-15%2                   # one task per trial (= hpo.nn.n_trials); 2 GPUs at a time
#SBATCH --output=logs/%x_%A_%a.out
source slurm/trained/_env.sh
python scripts/trained/hpo.py --config "$CFG" --model nn --trial "${SLURM_ARRAY_TASK_ID}"
