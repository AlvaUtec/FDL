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

## Phase 2 — stream SDO from S3 and keep only Surya outputs

`slurm/surya/10_stream_embed.sbatch` runs `scripts/surya/stream_embed.py`: for each timestamp on a
grid (default every 6 h) it downloads the hourly SDO file (~600 MB) from `s3://nasa-surya-bench`,
runs the fine-tuned solar-wind Surya on the GPU, stores the 4-day speed forecast and the 1280-d
embedding (input of the regression head), and deletes the image. Downloads run ahead in 2 threads.
Output: `$SWP_RESULTS/surya/embeddings/<RUN>/index_taskXXX.csv` + `emb_taskXXX_*.npy` (float16).
Resubmitting the same command resumes (timestamps already in the csv are skipped).

    START=2021-01-01 END=2021-01-31 RUN=pilot sbatch --array=0 slurm/surya/10_stream_embed.sbatch

Note: the S3 archive covers 2010-05 → 2024-12. Surya was pretrained on 2011–2019 and its solar-wind
head was fine-tuned on SuryaBench (2010–2023, test days 15–31 of each month), so only 2024 is fully
unseen by the head; cycle 25 was never seen by the backbone.
