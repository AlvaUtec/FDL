#!/bin/bash
# Option B (6 Nov): the s8 candidate with the OMNI in-situ ensemble, end to end with Slurm dependencies:
#   v4oh_s8: build -> ridge (CPU) / xgb (GPU x8) / nn (GPU x5) -> predictions
#   -> omni_s8_check.py (vs cand_s8 on test and 2025-07 onwards; writes the weights)
#   -> export_bundle.py --set s8omni -> $SWP_RESULTS/bundle/candidate_v4omni (+ .zip)
#   -> replay.py (40 test t0 through the live code; should be ~0)
#   -> two chained shadow runs (~24 h, no rtsw fill) -> $SWP_RESULTS/shadow_v4omni
# The image Ridge, regime and gap fallbacks are the existing s8 runs. Usage: bash slurm/trained/submit_omni_b.sh
set -euo pipefail
PART_CPU=${PART_CPU:-mit_normal}
PART_GPU=${PART_GPU:-mit_normal_gpu}
EXCLUDE=${EXCLUDE-node1804}
S=slurm/trained
R=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
mkdir -p logs
X=(); [ -n "$EXCLUDE" ] && X=(--exclude="$EXCLUDE")
sb()  { sbatch --parsable --export=ALL ${X[@]+"${X[@]}"} "$@"; }
dep() { echo "--dependency=afterok:$1"; }
export CFG=configs/trained_v4oh_s8.yaml
d=$(sb -p "$PART_CPU" -t 02:00:00 --mem=64G $S/00_build_dataset.sbatch)
r=$(sb -p "$PART_CPU" -t 03:00:00 --mem=64G "$(dep "$d")" $S/10_train_ridge.sbatch)
x=$(sb -p "$PART_GPU" "$(dep "$d")" --array=0-7 $S/11_train_xgb.sbatch)
n=$(sb -p "$PART_GPU" "$(dep "$d")" --array=0-4 $S/12_train_nn.sbatch)
P=""
for m in ridge xgb nn; do
  case $m in ridge) j=$r ;; xgb) j=$x ;; nn) j=$n ;; esac
  p=$(MODEL=$m sb -p "$PART_CPU" -t 02:00:00 --mem=32G "$(dep "$j")" --array=0-15 $S/20_predict.sbatch); P=${P:+$P:}$p
done
echo "v4oh_s8: dataset $d | ridge $r | xgb $x | nn $n | predict $P"
c=$(sb -p "$PART_CPU" -c 4 --mem=48G -t 01:00:00 -J omni-check "$(dep "$P")" -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/omni_s8_check.py")
e=$(sb -p "$PART_CPU" -c 4 --mem=48G -t 01:00:00 -J bundle-v4omni "$(dep "$c")" -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && python scripts/live/export_bundle.py --set s8omni --with-lag13 --weights $R/omni_s8/weights.json --out $R/bundle/candidate_v4omni")
q=$(sb -p "$PART_CPU" -c 8 --mem=64G -t 01:00:00 -J replay-v4omni "$(dep "$e")" -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/replay.py --bundle $R/bundle/candidate_v4omni --n 40 --ace-rule train")
prev=$q
for i in 1 2; do
  prev=$(sb -p "$PART_CPU,mit_preemptable" -c 2 --mem=16G -t 12:00:00 -J shadow-v4omni --dependency=afterany:$prev \
         -o logs/%x_%j.out --wrap "source $S/_env.sh && python scripts/live/shadow.py --hours 11.9 --bundle $R/bundle/candidate_v4omni --out $R/shadow_v4omni --rules '{\"rtsw\": null}'")
done
echo "check $c | bundle $e | replay $q | shadow ...$prev"
echo "logs: logs/omni-check_$c.out  logs/bundle-v4omni_$e.out  logs/replay-v4omni_$q.out"
