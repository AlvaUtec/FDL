# Sourced by every sbatch in slurm/trained/. Slurm inherits the submitting shell's env;
# if `swp` is not importable we activate the conda env ourselves.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
if ! python -c "import swp" 2>/dev/null; then
    module load miniforge 2>/dev/null || true
    eval "$(conda shell.bash hook)"
    conda activate swp
fi
export SWP_DATA=${SWP_DATA:-$HOME/orcd/pool/fdl/data}
export SWP_RESULTS=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1
CFG=${CFG:-configs/trained_baselines.yaml}
echo "[job] ${SLURM_JOB_NAME} id=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID:--} host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} gpu=${CUDA_VISIBLE_DEVICES:-none} cfg=${CFG}"
command -v nvidia-smi >/dev/null && [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
