#!/bin/bash
#SBATCH --job-name=swp-baselines
#SBATCH --partition=mit_normal          # CPU is enough; use mit_quicktest (15 min) to smoke-test
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
module load miniforge
conda activate swp
export SWP_DATA=${SWP_DATA:-$HOME/orcd/pool/fdl/data}
export SWP_RESULTS=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
python scripts/run_baselines.py --config configs/baselines.yaml --source "${SOURCE:-ace_l2_hourly}" --save-forecasts
