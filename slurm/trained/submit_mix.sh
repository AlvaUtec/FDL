#!/bin/bash
# B2 (18 Nov, official score): retrain the active architecture with the mixed loss (configs *_<suffix>.yaml, B1).
#
#   v4h_s8_<suf>, v4oh_s8_<suf>              ridge (CPU) / xgb (GPU x8) / nn (GPU x5) -> predictions (16 shards each)
#   x3h_kmunet_s8_r26_<suf>                  ridge -> predictions; regime (1 GPU)     the image part of the system
#   x3h_kmunet_s8_<suf>                      ridge -> predictions; regime (1 GPU)     only to choose w / lambda on validation
#
# The datasets are NOT rebuilt: features, targets and splits are those of the original runs (only the loss changes),
# so each new run directory gets a symlink dataset -> the original run's dataset (saves the ~1 h OMNI build).
# GPU jobs go to PART_GPU (default both GPU partitions, whichever starts first) with --requeue: a preempted task
# starts again from scratch (each takes minutes). Nothing here touches the existing runs or bundles.
#
# Usage (repo root, conda env swp):  bash slurm/trained/submit_mix.sh [suffix, default mix]
# Overrides: PART_CPU, PART_GPU, EXCLUDE (default node1804,node3006; "" for none)
# Last line: "DEPS <job ids>" = everything B3 needs (pass it to submit_mix_check.sh as DEP=...).
set -euo pipefail
SUF=${1:-mix}
PART_CPU=${PART_CPU:-mit_normal}
PART_GPU=${PART_GPU:-mit_normal_gpu,mit_preemptable}
EXCLUDE=${EXCLUDE-node1804,node3006}
S=slurm/trained
R=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
mkdir -p logs
X=(); [ -n "$EXCLUDE" ] && X=(--exclude="$EXCLUDE")
sb()  { sbatch --parsable --export=ALL ${X[@]+"${X[@]}"} "$@"; }
dep() { echo "--dependency=afterok:$1"; }

link_dataset() {                       # $1 = source dir under trained/, $2 = original run
  local src="$R/trained/$1/$2/dataset" dst="$R/trained/$1/$2_$SUF/dataset"
  [ -f "configs/trained_$2_$SUF.yaml" ] || { echo "missing configs/trained_$2_$SUF.yaml" >&2; exit 1; }
  [ -f "$src/meta.json" ] || { echo "no dataset in $src" >&2; exit 1; }
  if [ -e "$dst" ]; then echo "  dataset of $2_$SUF: already there ($(readlink "$dst" || echo 'a real directory'))" >&2
  else mkdir -p "$(dirname "$dst")"; ln -s "$src" "$dst"; echo "  dataset of $2_$SUF -> $src" >&2; fi
}

ALL=""
ensemble() {                           # $1 = source dir, $2 = original run, $3 / $4 = extra sbatch options (ridge / predict)
  local src=$1 run=$2 r x n P="" m j p
  local -a OR=(${3:-}) OP=(${4:-})
  link_dataset "$src" "$run"
  export CFG=configs/trained_${run}_$SUF.yaml
  r=$(sb -p "$PART_CPU" ${OR[@]+"${OR[@]}"} $S/10_train_ridge.sbatch)
  x=$(sb -p "$PART_GPU" --requeue --array=0-7 $S/11_train_xgb.sbatch)
  n=$(sb -p "$PART_GPU" --requeue --array=0-4 $S/12_train_nn.sbatch)
  for m in ridge xgb nn; do
    case $m in ridge) j=$r ;; xgb) j=$x ;; nn) j=$n ;; esac
    p=$(MODEL=$m sb -p "$PART_CPU" ${OP[@]+"${OP[@]}"} "$(dep "$j")" --array=0-15 $S/20_predict.sbatch); P=${P:+$P:}$p
  done
  echo "${run}_$SUF: ridge $r | xgb $x | nn $n | predict $P" >&2
  ALL=${ALL:+$ALL:}$P
}
image() {                              # $1 = original image run (source ace_rtsw)
  local run=$1 r p g
  link_dataset ace_rtsw "$run"
  export CFG=configs/trained_${run}_$SUF.yaml
  r=$(sb -p "$PART_CPU" $S/10_train_ridge.sbatch)
  p=$(MODEL=ridge sb -p "$PART_CPU" "$(dep "$r")" --array=0-15 $S/20_predict.sbatch)
  g=$(sb -p "$PART_GPU" --requeue --gres=gpu:1 -c 8 --mem=64G -t 03:00:00 -J swp-regime -o logs/%x_%j.out \
        --wrap "source $S/_env.sh && python scripts/trained/train_regime.py --config $CFG")
  echo "${run}_$SUF: ridge $r | predict $p | regime $g" >&2
  ALL=${ALL:+$ALL:}$p:$g
}

ensemble ace_rtsw v4h_s8
ensemble omni+ace_rtsw v4oh_s8 "-t 03:00:00 --mem=64G" "-t 02:00:00 --mem=32G"    # OMNI: limits of submit_omni_b.sh
image x3h_kmunet_s8_r26
image x3h_kmunet_s8
echo "monitor: squeue -u $USER -o '%.12i %.9P %.14j %.8T %.10M %R' | logs in logs/" >&2
echo "DEPS $ALL"
