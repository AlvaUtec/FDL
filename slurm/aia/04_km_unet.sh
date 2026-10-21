#!/bin/bash
# Option B for km: learned segmentation synoptic 193 + 211 -> Inceoglu maps of Collin et al. 2024.
#   1) CPU array, one task per year 2010-2024: scripts/aia/km_unet_data.py  -> $SWP_DATA/km_unet/pairs_<Y>.npz
#   2) GPU job after the array (afterany: a failed year is just missing): scripts/aia/km_unet_train.py
#      -> $SWP_RESULTS/km_unet/ (unet.pt, metrics_by_year.csv, qc_*.png)
#   bash slurm/aia/04_km_unet.sh          (from ~/FDL, env swp active)
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
DATA_JOB=$(sbatch --parsable -J km-unet-data -p mit_normal -c 8 --mem=16G -t 01:00:00 --array=0-14%6 \
  -o logs/%x_%A_%a.out --wrap 'source slurm/trained/_env.sh; python scripts/aia/km_unet_data.py --year $((2010 + SLURM_ARRAY_TASK_ID))')
TRAIN_JOB=$(sbatch --parsable -J km-unet-train -p mit_normal_gpu --gres=gpu:1 -c 8 --mem=64G -t 03:00:00 \
  --dependency=afterany:${DATA_JOB} -o logs/%x_%j.out --wrap 'source slurm/trained/_env.sh; python scripts/aia/km_unet_train.py --epochs 40')
echo "data array: ${DATA_JOB}   training (starts after it): ${TRAIN_JOB}"
echo "progress:   squeue --me    |   tail -f logs/km-unet-train_${TRAIN_JOB}.out"
