#!/bin/bash
#SBATCH --job-name=swp-baselines
#SBATCH --partition=mit_normal          # CPU is enough; use mit_quicktest (15 min) to smoke-test
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out        # la carpeta logs/ debe existir ANTES de sbatch (mkdir -p logs)
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
# Slurm hereda el entorno de quien hace sbatch: lo ideal es `conda activate swp` antes de lanzar.
if ! python -c "import swp" 2>/dev/null; then
    module load miniforge 2>/dev/null || true
    eval "$(conda shell.bash hook)"
    conda activate swp
fi
echo "[job] host=$(hostname) python=$(which python) SWP_DATA=${SWP_DATA:-unset}"
export SWP_DATA=${SWP_DATA:-$HOME/orcd/pool/fdl/data}
export SWP_RESULTS=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
python scripts/run_baselines.py --config configs/baselines.yaml --source "${SOURCE:-ace_l2_hourly}" --save-forecasts
