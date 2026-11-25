#!/bin/bash
# Phase E (25 Nov), levels L2 / L3: retrain the mixed-loss architecture with the CME features (configs *_cme.yaml).
#
#   v4h_s8_mix_cme, v4oh_s8_mix_cme          dataset -> ridge (CPU) / xgb (GPU x8) / nn (GPU x5) -> predictions   (L3)
#   x3h_kmunet_s8_r26_mix_cme                dataset -> ridge -> predictions; regime (1 GPU)    image part, as submitted
#   x3h_kmunet_s8_mix_cme                    dataset -> ridge -> predictions; regime (1 GPU)    2010-2016: clean val / test
# The regime detector + expert of the image runs with CME features are level L2; everything together is L3.
# Unlike submit_mix.sh the datasets are REBUILT (the features change): needs $SWP_DATA/donki/raw/enlil
# (scripts/live/donki_fetch.py --what lists). GPU jobs with --requeue; nothing touches existing runs or bundles.
#
# Usage (repo root, conda env swp):  bash slurm/trained/submit_cme.sh [suffix of the configs, default mix_cme]
# Overrides: PART_CPU, PART_GPU, EXCLUDE, RUNS="ens:<run> ensb:<run> img:<run> ..." (ensb = OMNI limits).
# Last line: "DEPS <job ids>" = everything the checks need.
set -euo pipefail
SUF=${1:-mix_cme}
PART_CPU=${PART_CPU:-mit_normal,mit_preemptable}
PART_GPU=${PART_GPU:-mit_normal_gpu,mit_preemptable}
EXCLUDE=${EXCLUDE-node1804,node3006}
RUNS=${RUNS:-"ens:v4h_s8 ensb:v4oh_s8 img:x3h_kmunet_s8_r26 img:x3h_kmunet_s8"}
S=slurm/trained
D=${SWP_DATA:-$HOME/orcd/pool/fdl/data}
mkdir -p logs
X=(--requeue); [ -n "$EXCLUDE" ] && X+=(--exclude="$EXCLUDE")
sb()  { sbatch --parsable --export=ALL "${X[@]}" "$@"; }
dep() { echo "--dependency=afterok:$1"; }

ls "$D"/donki/raw/enlil/*.json > /dev/null 2>&1 || { echo "no $D/donki/raw/enlil: run donki_fetch.py --what lists" >&2; exit 1; }
for spec in $RUNS; do                  # check everything first: nothing is submitted if a config is missing
  IFS=: read -r kind run <<< "$spec"
  case $kind in ens|ensb|img) ;; *) echo "RUNS: unknown spec $spec" >&2; exit 1 ;; esac
  [ -f "configs/trained_${run}_$SUF.yaml" ] || { echo "missing configs/trained_${run}_$SUF.yaml" >&2; exit 1; }
  grep -q "^cme:" "configs/trained_${run}_$SUF.yaml" || { echo "configs/trained_${run}_$SUF.yaml has no cme block" >&2; exit 1; }
done

ALL=""
for spec in $RUNS; do
  IFS=: read -r kind run <<< "$spec"
  export CFG=configs/trained_${run}_$SUF.yaml
  OD=(); OR=(); OP=()
  [ "$kind" = ensb ] && { OD=(-t 02:00:00 --mem=64G); OR=(-t 03:00:00 --mem=64G); OP=(-t 02:00:00 --mem=32G); }
  d=$(sb -p "$PART_CPU" ${OD[@]+"${OD[@]}"} $S/00_build_dataset.sbatch)
  r=$(sb -p "$PART_CPU" ${OR[@]+"${OR[@]}"} "$(dep "$d")" $S/10_train_ridge.sbatch)
  if [ "$kind" = img ]; then
    p=$(MODEL=ridge sb -p "$PART_CPU" "$(dep "$r")" --array=0-15 $S/20_predict.sbatch)
    g=$(sb -p "$PART_GPU" "$(dep "$d")" --gres=gpu:1 -c 8 --mem=64G -t 03:00:00 -J swp-regime -o logs/%x_%j.out \
          --wrap "source $S/_env.sh && python scripts/trained/train_regime.py --config $CFG")
    echo "${run}_$SUF: dataset $d | ridge $r | predict $p | regime $g" >&2
    ALL=${ALL:+$ALL:}$p:$g
  else
    x=$(sb -p "$PART_GPU" "$(dep "$d")" --array=0-7 $S/11_train_xgb.sbatch)
    n=$(sb -p "$PART_GPU" "$(dep "$d")" --array=0-4 $S/12_train_nn.sbatch)
    P=""
    for m in ridge xgb nn; do
      case $m in ridge) j=$r ;; xgb) j=$x ;; nn) j=$n ;; esac
      q=$(MODEL=$m sb -p "$PART_CPU" ${OP[@]+"${OP[@]}"} "$(dep "$j")" --array=0-15 $S/20_predict.sbatch); P=${P:+$P:}$q
    done
    echo "${run}_$SUF: dataset $d | ridge $r | xgb $x | nn $n | predict $P" >&2
    ALL=${ALL:+$ALL:}$P
  fi
done
echo "monitor: squeue --me -o '%.12i %.9P %.14j %.8T %.10M %R' | logs in logs/" >&2
echo "DEPS $ALL"
