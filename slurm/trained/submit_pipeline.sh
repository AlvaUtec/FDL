#!/bin/bash
# Submit the whole trained-baselines pipeline with Slurm dependencies:
#
#   build_dataset ─┬─ train_ridge (CPU, 32 cores) ── predict ridge (16 shards) ─┐
#                  ├─ train_xgb   (GPU array 8)   ── predict xgb   (16 shards) ─┤
#                  ├─ train_nn    (GPU array 5)   ── predict nn    (16 shards) ─┼─ evaluate
#                  └──────────────────────────────── predict baselines (16)   ──┘
#
# Usage (from the repo root, with `conda activate swp`):
#   bash slurm/trained/submit_pipeline.sh                          # everything
#   STAGES="train predict evaluate" bash slurm/trained/submit_pipeline.sh   # reuse the dataset
#   STAGES="predict evaluate" MODELS="xgb" bash slurm/trained/submit_pipeline.sh
# Partitions can be overridden: PART_CPU=... PART_GPU=... (e.g. PART_GPU=mit_preemptable)
set -euo pipefail
export CFG=${1:-${CFG:-configs/trained_baselines.yaml}}
STAGES=${STAGES:-"build train predict evaluate"}
MODELS=${MODELS:-"ridge xgb nn"}
PART_CPU=${PART_CPU:-mit_normal}
PART_GPU=${PART_GPU:-mit_normal_gpu}
S=slurm/trained
mkdir -p logs
read -r NX NS NSEEDS < <(python -c "import yaml;c=yaml.safe_load(open('$CFG'));print(c['models']['xgb']['n_tasks'],c['predict']['n_shards'],len(c['models']['nn']['seeds']))")
has() { [[ " $STAGES " == *" $1 "* ]]; }
dep() { [ -n "$1" ] && echo "--dependency=afterok:$1" || true; }
sb()  { sbatch --parsable --export=ALL "$@"; }

J_DS=""; declare -A J_TR; P_ALL=""
if has build; then J_DS=$(sb -p "$PART_CPU" $S/00_build_dataset.sbatch); echo "dataset      $J_DS"; fi
if has train; then
  for m in $MODELS; do
    case $m in
      ridge) J_TR[$m]=$(sb -p "$PART_CPU" $(dep "$J_DS") $S/10_train_ridge.sbatch) ;;
      xgb)   J_TR[$m]=$(sb -p "$PART_GPU" $(dep "$J_DS") --array=0-$((NX-1)) $S/11_train_xgb.sbatch) ;;
      nn)    J_TR[$m]=$(sb -p "$PART_GPU" $(dep "$J_DS") --array=0-$((NSEEDS-1)) $S/12_train_nn.sbatch) ;;
    esac
    echo "train $m    ${J_TR[$m]}"
  done
fi
if has predict; then
  for m in baselines $MODELS; do
    d=${J_TR[$m]:-$J_DS}
    j=$(sb -p "$PART_CPU" $(dep "$d") --array=0-$((NS-1)) --export=ALL,MODEL=$m $S/20_predict.sbatch)
    echo "predict $m  $j"; P_ALL=${P_ALL:+$P_ALL:}$j
  done
fi
if has evaluate; then J_EV=$(sb -p "$PART_CPU" $(dep "$P_ALL") $S/30_evaluate.sbatch); echo "evaluate     $J_EV"; fi
echo "monitor: squeue -u $USER   |   logs in logs/"
