#!/bin/bash
# Option B for km: learned segmentation synoptic 193 + 211 -> Inceoglu maps of Collin et al. 2024.
#   1) CPU array, one task per year 2010-2024: scripts/aia/km_unet_data.py  -> $SWP_DATA/km_unet/pairs_<Y>.npz
#   2) GPU job after the array (afterany: a failed year is just missing): scripts/aia/km_unet_train.py
#      -> $SWP_RESULTS/km_unet/ (unet.pt, metrics_by_year.csv, qc_*.png)
#   bash slurm/aia/04_km_unet.sh                                   (from ~/FDL, env swp active)
#   DATA_PART=mit_preemptable DATA_EXTRA=--requeue bash slurm/aia/04_km_unet.sh   (when mit_normal is
#      congested; ORCD docs: preemptable jobs may be stopped and should be requeued/checkpointed - each
#      year is an independent task that rewrites its own file, so a requeued task just starts over)
#   Per-user limits (ORCD docs + sacctmgr show qos, 21 Oct 2026; every array task counts as one job):
#      partition        max time   cpu / gpu / mem per user      MaxSubmitPU (pending + running)
#      mit_normal       12 h       96 / - / 386G                 448
#      mit_normal_gpu   6 h        32 / 2 / 515G                 64
#      mit_quicktest    15 min     48 / - / 193G                 8    (the 15-task array was refused)
#      mit_preemptable  48 h       1024 / 4 / 4T                 256
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
DATA_PART=${DATA_PART:-mit_normal}
DATA_TIME=${DATA_TIME:-01:00:00}
DATA_CONC=${DATA_CONC:-6}
DATA_EXTRA=${DATA_EXTRA:-}
GPU_PART=${GPU_PART:-mit_normal_gpu}
DATA_JOB=$(sbatch --parsable $DATA_EXTRA -J km-unet-data -p "$DATA_PART" -c 8 --mem=16G -t "$DATA_TIME" --array=0-14%"$DATA_CONC" \
  -o logs/%x_%A_%a.out --wrap 'source slurm/trained/_env.sh; python scripts/aia/km_unet_data.py --year $((2010 + SLURM_ARRAY_TASK_ID))')
TRAIN_JOB=$(sbatch --parsable -J km-unet-train -p "$GPU_PART" --gres=gpu:1 -c 8 --mem=64G -t 03:00:00 \
  --dependency=afterany:${DATA_JOB} -o logs/%x_%j.out --wrap 'source slurm/trained/_env.sh; python scripts/aia/km_unet_train.py --epochs 40')
echo "data array: ${DATA_JOB} (${DATA_PART})   training (starts after it): ${TRAIN_JOB} (${GPU_PART})"
echo "progress:   squeue --me    |   tail -f logs/km-unet-train_${TRAIN_JOB}.out"
