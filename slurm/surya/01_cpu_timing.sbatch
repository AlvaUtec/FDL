#!/bin/bash
#SBATCH --job-name=surya-cpu-timing
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8                # same as the Benchlab max (8 vCPU / 32 GB)
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Is one Surya forward pass feasible inside the 15-min live budget?
source slurm/surya/_env.sh
cd downstream_examples/solar_wind_forcasting
/usr/bin/time -v python infer.py --config_path ./config_infer.yaml --checkpoint_path ./assets/solar_wind_weights.pth \
    --output_dir ./inference_results_cpu --num_samples 2 --device cpu 2>&1 | tail -n 60
