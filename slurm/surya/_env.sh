set -eo pipefail
SURYA=${SURYA_ROOT:-$HOME/orcd/pool/fdl/external/Surya}
cd "$SURYA"
source .venv/bin/activate
export HF_HUB_OFFLINE=1                  # everything was downloaded by setup_surya.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1
echo "[job] ${SLURM_JOB_NAME} id=${SLURM_JOB_ID} host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} gpu=${CUDA_VISIBLE_DEVICES:-none}"
command -v nvidia-smi >/dev/null && [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
