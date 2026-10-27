#!/bin/bash
# Train one candidate-style pair with Slurm dependencies (27 Oct): the in-situ ensemble run A (Ridge, XGBoost,
# NN + their predictions) and the image Ridge run B (Ridge + predictions + regime detector/expert).
#
#   A: build ─┬─ ridge (CPU) ── predict ridge ─┐
#             ├─ xgb (GPU x8) ── predict xgb  ─┤
#             └─ nn  (GPU x5) ── predict nn   ─┼─ (last line: DEPS <job ids>, for a job that needs all of it)
#   B: build ─┬─ ridge (CPU) ── predict ridge ─┤
#             └─ regime (GPU) ─────────────────┘
#
# Usage (repo root, conda env swp):  bash slurm/trained/submit_pair.sh configs/<A>.yaml configs/<B>.yaml
# Overrides: PART_CPU, PART_GPU, EXCLUDE (default node1804; "" for none)
set -euo pipefail
A=${1:?config of the ensemble run}
B=${2:?config of the image Ridge run}
PART_CPU=${PART_CPU:-mit_normal}
PART_GPU=${PART_GPU:-mit_normal_gpu}
EXCLUDE=${EXCLUDE-node1804}
S=slurm/trained
mkdir -p logs
X=(); [ -n "$EXCLUDE" ] && X=(--exclude="$EXCLUDE")
sb()  { sbatch --parsable --export=ALL ${X[@]+"${X[@]}"} "$@"; }
dep() { echo "--dependency=afterok:$1"; }

export CFG=$A
dA=$(sb -p "$PART_CPU" $S/00_build_dataset.sbatch)
rA=$(sb -p "$PART_CPU" "$(dep "$dA")" $S/10_train_ridge.sbatch)
xA=$(sb -p "$PART_GPU" "$(dep "$dA")" --array=0-7 $S/11_train_xgb.sbatch)
nA=$(sb -p "$PART_GPU" "$(dep "$dA")" --array=0-4 $S/12_train_nn.sbatch)
P=""
for m in ridge xgb nn; do
  case $m in ridge) d=$rA ;; xgb) d=$xA ;; nn) d=$nA ;; esac
  j=$(MODEL=$m sb -p "$PART_CPU" "$(dep "$d")" --array=0-15 $S/20_predict.sbatch); P=${P:+$P:}$j
done
echo "$(basename "$A" .yaml): dataset $dA | ridge $rA | xgb $xA | nn $nA | predict $P" >&2

export CFG=$B
dB=$(sb -p "$PART_CPU" $S/00_build_dataset.sbatch)
rB=$(sb -p "$PART_CPU" "$(dep "$dB")" $S/10_train_ridge.sbatch)
pB=$(MODEL=ridge sb -p "$PART_CPU" "$(dep "$rB")" --array=0-15 $S/20_predict.sbatch)
gB=$(sb -p "$PART_GPU" "$(dep "$dB")" --gres=gpu:1 -c 8 --mem=64G -t 03:00:00 -J swp-regime \
      -o logs/%x_%j.out --wrap "source $S/_env.sh && python scripts/trained/train_regime.py --config $B")
echo "$(basename "$B" .yaml): dataset $dB | ridge $rB | predict $pB | regime $gB" >&2
echo "DEPS $P:$pB:$gB"
