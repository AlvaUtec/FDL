# Surya on Engaging — phase 0 (reproduce + measure)

Surya (NASA-IMPACT / IBM, 366M params) lives in its OWN uv environment, separate from `swp`.
Code + weights + sample data go to pool storage (large files):

    $SURYA_ROOT = ~/orcd/pool/fdl/external/Surya

1. Login node (needs internet): `bash external/surya/setup_surya.sh`
   - clones the repo, `uv sync` (CUDA 12.6 torch), downloads: foundation weights (surya.366m.v1.pt),
     fine-tuned solar-wind weights, scalers, index CSVs, sample inference data and the 5 test .nc files.
2. GPU smoke test: `sbatch slurm/surya/00_smoke_gpu.sbatch`
   - `pytest tests/test_surya.py` (foundation model reproduces reference losses)
   - solar-wind `infer.py` on the sample data (prediction vs ground truth, timed)
3. CPU timing (Benchlab-like: 8 vCPU / 32 GB): `sbatch slurm/surya/01_cpu_timing.sbatch`
   - same inference on CPU; the question is whether one forward pass fits the 15-min live budget.

Logs: `logs/surya-*.out`. Results: `$SURYA_ROOT/downstream_examples/solar_wind_forcasting/inference_results*`.
