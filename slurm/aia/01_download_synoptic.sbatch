#!/bin/bash
# Exp X1: AIA synoptic 1024^2 (193 + 211 A) from JSOC, 4 images/day ~20 min before each issue time.
# One array task per year, 2010 -> 2026, at most 3 at a time to stay polite with JSOC (it answers
# 503 under heavy parallel load). Resumable: re-submit to fill gaps. Output: $SWP_DATA/aia_synoptic
#   mkdir -p logs && sbatch slurm/aia/01_download_synoptic.sbatch
#   sbatch --array=16 slurm/aia/01_download_synoptic.sbatch        # only 2026 (e.g. to top up)
#SBATCH --job-name=aia-x1
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=08:00:00
#SBATCH --array=0-16%3
#SBATCH --output=logs/%x_%A_%a.out
source slurm/trained/_env.sh
YEAR=$((2010 + ${SLURM_ARRAY_TASK_ID:-0}))
python scripts/aia/download_synoptic.py --year "$YEAR" --threads 2 ${AIA_ARGS:-}
