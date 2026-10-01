#!/bin/bash
#SBATCH --job-name=surya-embed
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300              # 5 min before the time limit -> requeue ourselves
# Stream SDO images from S3 -> fine-tuned Surya (4-day speed + 1280-d embedding) -> delete image.
# Submit from ~/FDL, e.g. a 1-month pilot:
#   START=2021-01-01 END=2021-01-31 RUN=pilot sbatch --array=0 slurm/surya/10_stream_embed.sbatch
# Full period in chunks (tasks that hit the time limit requeue themselves and resume):
#   START=2021-01-01 END=2024-12-31 NTASKS=8 RUN=v1 sbatch --array=0-7 slurm/surya/10_stream_embed.sbatch
REPO=$PWD
source slurm/surya/_env.sh
export SWP_RESULTS=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
OUT=$SWP_RESULTS/surya/embeddings/${RUN:-pilot}
SCR=${TMPDIR:-/tmp}/surya_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}
JOB=${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}; JOB=${JOB:-$SLURM_JOB_ID}
# Automatic requeue: on the pre-timeout signal stop python and put this same task back in the
# queue; stream_embed.py skips what is already in the index csv, so it resumes where it stopped.
trap 'echo "[requeue] time limit close, requeueing $JOB"; kill -TERM $PID 2>/dev/null; wait $PID; rm -rf "$SCR"; scontrol requeue $JOB; exit 0' USR1
python "$REPO/scripts/surya/stream_embed.py" --start "${START:?}" --end "${END:?}" \
    --cadence-h "${CADENCE_H:-6}" --n-tasks "${NTASKS:-1}" --task "${SLURM_ARRAY_TASK_ID:-0}" \
    --out "$OUT" --scratch "$SCR" &
PID=$!
wait $PID
rm -rf "$SCR"
