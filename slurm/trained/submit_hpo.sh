#!/bin/bash
# Hyperparameter search on an existing run's dataset (default: v1_mse), then the summary
# that writes configs/tuned/<run_name>_best.yaml:
#
#   hpo xgb (CPU array, 32 trials) ─┐
#   hpo nn  (GPU array, 16 trials)  ─┴─ summary (runs even if some trials failed)
#
# Usage (repo root, `conda activate swp`):
#   bash slurm/trained/submit_hpo.sh                                  # both models
#   MODELS="xgb" bash slurm/trained/submit_hpo.sh configs/trained_baselines_mse.yaml
set -euo pipefail
export CFG=${1:-${CFG:-configs/trained_baselines_mse.yaml}}
MODELS=${MODELS:-"xgb nn"}
PART_CPU=${PART_CPU:-mit_normal}
PART_GPU=${PART_GPU:-mit_normal_gpu}
S=slurm/trained
mkdir -p logs
read -r NX NN < <(python -c "import yaml;h=yaml.safe_load(open('$CFG'))['hpo'];print(h['xgb']['n_trials'],h['nn']['n_trials'])")
sb() { sbatch --parsable --export=ALL "$@"; }
J=""
for m in $MODELS; do
  case $m in
    xgb) j=$(sb -p "$PART_CPU" --array=0-$((NX-1)) $S/40_hpo_xgb.sbatch) ;;
    nn)  j=$(sb -p "$PART_GPU" --array=0-$((NN-1))%2 $S/41_hpo_nn.sbatch) ;;
  esac
  echo "hpo $m      $j"; J=${J:+$J:}$j
done
JS=$(sb -p "$PART_CPU" --dependency=afterany:$J $S/42_hpo_summary.sbatch); echo "summary     $JS"
echo "monitor: squeue -u $USER   |   logs in logs/   |   result: configs/tuned/"
