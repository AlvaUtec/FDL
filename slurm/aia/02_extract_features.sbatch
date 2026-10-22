#!/bin/bash
# Exp X2: coronal-hole features (extractors th, kmunet, ca, chm, vote) for every downloaded target time,
# one array task per year (2010 -> 2026). Needs astropy in the swp env (pip install astropy).
# Needs the kmunet weights ($SWP_RESULTS/km_unet/unet.pt, slurm/aia/04_km_unet.sh).
# 10 tasks at a time: 80 of the 96 CPUs per user on mit_normal (sacctmgr, 21 Oct 2026).
# Resumable; targets are processed again when their 171 / HMI images arrive later.
# Output $SWP_DATA/ch_features/ch_<YYYY>.parquet and monthly QC images in $SWP_RESULTS/ch_qc.
#   mkdir -p logs && sbatch slurm/aia/02_extract_features.sbatch
#SBATCH --job-name=aia-x2
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --array=0-16%10
#SBATCH --output=logs/%x_%A_%a.out
source slurm/trained/_env.sh
YEAR=$((2010 + ${SLURM_ARRAY_TASK_ID:-0}))
python scripts/aia/extract_features.py --year "$YEAR"
