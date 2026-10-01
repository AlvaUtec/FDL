#!/bin/bash
#SBATCH --job-name=surya-smoke-gpu
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Submit from ~/FDL:  mkdir -p logs && sbatch slurm/surya/00_smoke_gpu.sbatch
LOGDIR="$PWD/logs"
source slurm/surya/_env.sh
echo "=== 1) foundation model test (reference losses)"
/usr/bin/time -v python -m pytest -q -s tests/test_surya.py 2>&1 | tail -n 40
echo "=== 2) solar-wind inference on GPU"
cd downstream_examples/solar_wind_forcasting
/usr/bin/time -v python infer.py --config_path ./config_infer.yaml --checkpoint_path ./assets/solar_wind_weights.pth \
    --output_dir ./inference_results_gpu --num_samples 5 --device cuda 2>&1 | tail -n 60
nvidia-smi --query-gpu=memory.used --format=csv || true
