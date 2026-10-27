#!/bin/bash
# Status <= 8 experiment (27 Oct): train the candidate again with the ACE status 1-8 hours kept, then compare.
#
#   v4h_s8:        build ─┬─ ridge (CPU) ── predict ridge ─┐
#                         ├─ xgb (GPU x8) ── predict xgb  ─┤
#                         └─ nn  (GPU x5) ── predict nn   ─┤
#   x3h_kmunet_s8: build ─┬─ ridge (CPU) ── predict ridge ─┼─ s8_compare.py (cand vs s8, targets Y0 / Y8)
#                         └─ regime (GPU) ─────────────────┘
#
# Usage (repo root, conda env swp):  bash slurm/trained/submit_s8.sh
# Overrides: PART_CPU, PART_GPU, EXCLUDE (default node1804, the node that failed before; "" for none)
set -euo pipefail
PART_CPU=${PART_CPU:-mit_normal}
PART_GPU=${PART_GPU:-mit_normal_gpu}
EXCLUDE=${EXCLUDE-node1804}
A=configs/trained_v4h_s8.yaml
B=configs/trained_x3h_kmunet_s8.yaml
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
echo "v4h_s8:        dataset $dA | ridge $rA | xgb $xA | nn $nA | predict $P"

export CFG=$B
dB=$(sb -p "$PART_CPU" $S/00_build_dataset.sbatch)
rB=$(sb -p "$PART_CPU" "$(dep "$dB")" $S/10_train_ridge.sbatch)
pB=$(MODEL=ridge sb -p "$PART_CPU" "$(dep "$rB")" --array=0-15 $S/20_predict.sbatch)
gB=$(sb -p "$PART_GPU" "$(dep "$dB")" --gres=gpu:1 -c 8 --mem=64G -t 03:00:00 -J swp-regime-s8 \
      -o logs/%x_%j.out --wrap "source $S/_env.sh && python scripts/trained/train_regime.py --config $B")
echo "x3h_kmunet_s8: dataset $dB | ridge $rB | predict $pB | regime $gB"

cmp=$(sb -p "$PART_CPU" "$(dep "$P:$pB:$gB")" -c 4 --mem=32G -t 01:00:00 -J s8-compare -o logs/%x_%j.out \
      --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/s8_compare.py")
echo "compare       $cmp     (log: logs/s8-compare_$cmp.out)"
echo "monitor: squeue -u ${USER:-$(whoami)}"
