#!/bin/bash
# One image Ridge + regime run, end to end, and its check against a reference image run (9 Nov: r26, DINO):
#   build dataset -> ridge -> predict ridge (16 shards) ─┐
#                 └─ regime (1 GPU) ─────────────────────┴─ r25_check.py --img <run> --ref-img <ref>
#   optional (BUNDLE=<set>): export_bundle.py --set <set> -> replay.py, after the check (ready if it passes)
# The in-situ ensembles (v4h_s8, v4oh_s8) and the A / B weights stay as they are: only the image part changes.
# Usage:  bash slurm/trained/submit_img.sh configs/trained_<run>.yaml [<reference run>, default x3h_kmunet_s8_r25]
# Env:    DEP=<job id> (start after it), BUNDLE=s8avg_r26, PART_CPU, PART_GPU, EXCLUDE (default node1804)
set -euo pipefail
C=${1:?config of the image run}
REF=${2:-x3h_kmunet_s8_r25}
RUN=$(basename "$C" .yaml); RUN=${RUN#trained_}
PART_CPU=${PART_CPU:-mit_normal}
PART_GPU=${PART_GPU:-mit_normal_gpu}
EXCLUDE=${EXCLUDE-node1804}
S=slurm/trained
R=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
mkdir -p logs
X=(); [ -n "$EXCLUDE" ] && X=(--exclude="$EXCLUDE")
sb()  { sbatch --parsable --export=ALL ${X[@]+"${X[@]}"} "$@"; }
D0=(); [ -n "${DEP:-}" ] && D0=(--dependency=afterok:$DEP)
export CFG=$C
d=$(sb -p "$PART_CPU" ${D0[@]+"${D0[@]}"} $S/00_build_dataset.sbatch)
r=$(sb -p "$PART_CPU" --dependency=afterok:$d $S/10_train_ridge.sbatch)
p=$(MODEL=ridge sb -p "$PART_CPU" --dependency=afterok:$r --array=0-15 $S/20_predict.sbatch)
g=$(sb -p "$PART_GPU" --dependency=afterok:$d --gres=gpu:1 -c 8 --mem=64G -t 03:00:00 -J swp-regime \
      -o logs/%x_%j.out --wrap "source $S/_env.sh && python scripts/trained/train_regime.py --config $C")
c=$(sb -p "$PART_CPU" --dependency=afterok:$p:$g -c 4 --mem=48G -t 01:00:00 -J img-check-$RUN -o logs/%x_%j.out \
      --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/r25_check.py --img $RUN --ref-img $REF")
echo "$RUN: dataset $d | ridge $r | predict $p | regime $g | check $c -> logs/img-check-${RUN}_$c.out"
if [ -n "${BUNDLE:-}" ]; then
  name=candidate_v5${BUNDLE#s8}                        # s8avg_r26 -> candidate_v5avg_r26
  e=$(sb -p "$PART_CPU" -c 4 --mem=48G -t 01:00:00 -J bundle-$name --dependency=afterok:$c -o logs/%x_%j.out \
       --wrap "source $S/_env.sh && python scripts/live/export_bundle.py --set $BUNDLE --weights $R/x7_s8/x7b_weights.json --weights2 $R/omni_s8/weights.json --out $R/bundle/$name")
  q=$(sb -p "$PART_CPU" -c 8 --mem=64G -t 01:30:00 -J replay-$name --dependency=afterok:$e -o logs/%x_%j.out \
       --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/replay.py --bundle $R/bundle/$name --n 40 --ace-rule train")
  echo "$name: bundle $e | replay $q  (logs/bundle-${name}_$e.out, logs/replay-${name}_$q.out)"
fi
