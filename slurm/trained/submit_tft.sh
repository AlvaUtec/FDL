#!/bin/bash
# Track T (25 Nov): TFT seeds on GPU (array, --requeue, checkpoint every epoch) -> the check against cand + L1 (CPU).
# Usage (repo root, conda env swp):  bash slurm/trained/submit_tft.sh [config, default configs/trained_x3h_kmunet_s8_mix_cme.yaml]
# Overrides: PART_GPU, PART_CPU, SEEDS (array spec, default 0-2), EXCLUDE.
set -euo pipefail
CFG=${1:-configs/trained_x3h_kmunet_s8_mix_cme.yaml}
PART_GPU=${PART_GPU:-mit_normal_gpu,mit_preemptable}
PART_CPU=${PART_CPU:-mit_normal,mit_preemptable}
SEEDS=${SEEDS:-0-2}
EXCLUDE=${EXCLUDE-node1804,node3006}
S=slurm/trained
R=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
mkdir -p logs
X=(--requeue); [ -n "$EXCLUDE" ] && X+=(--exclude="$EXCLUDE")
[ -f "$CFG" ] || { echo "missing $CFG" >&2; exit 1; }
RUN=$(python -c "import yaml; print(yaml.safe_load(open('$CFG'))['run_name'])")
[ -f "$R/bundle/candidate_v5avg_r26_mix_lag7_cme/candidate.json" ] || { echo "missing the _cme bundle (the check reads its rules.cme)" >&2; exit 1; }
g=$(sbatch --parsable --export=ALL "${X[@]}" -p "$PART_GPU" --gres=gpu:1 -c 8 --mem=64G -t 02:00:00 --array=$SEEDS \
     -J swp-tft -o logs/%x_%A_%a.out \
     --wrap "source $S/_env.sh && cd scripts/trained && python train_tft.py --config ../../$CFG")
c=$(sbatch --parsable --export=ALL --requeue -p "$PART_CPU" --dependency=afterany:$g -c 4 --mem=48G -t 00:45:00 \
     -J phase-t-check -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/phase_t_check.py --run $RUN")
echo "TFT $RUN: train (array $SEEDS) $g | check $c"
echo "logs: logs/swp-tft_${g}_<seed>.out logs/phase-t-check_$c.out"
