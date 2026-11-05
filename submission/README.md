# Team Prisma — FDL Benchlab Solar Wind Prediction 2026

72 hourly forecasts of the solar-wind speed at L1 (NOAA SWPC ACE/SWEPAM 1-hour `speed`, km/s) for
t0 + 1 h … t0 + 72 h, from public near-real-time data downloaded inside the container at run time.
Source code: https://github.com/AlvaUtec/FDL (package `src/swp`; this ZIP ships a copy in `swp/`).

## Contract
- The platform runs `/app/run.sh <t0>` (t0 = `YYYYMMDDTHHMMSSZ`, also in `$INFERENCE_TIMESTAMP`).
- `run.sh` runs `python -m swp.live.forecast --t0 <t0> --bundle /app/bundle --work <tmp> --out /tmp/forecast.json
  --diag <tmp>/diag.json --rules "$(cat /app/rules.json)"`, then uploads `/tmp/forecast.json` with the
  unchanged official `upload.sh`. Only a `mktemp -d` directory and `/tmp/forecast.json` are written.
- Safety net in `run.sh` (`fallback.py`, standard library only): if the model crashes, times out (660 s) or
  leaves an invalid file, it writes persistence of the last usable ACE speed (≤ 72 h old), else a constant
  420 km/s, and uploads it. The run never ends without uploading 72 finite values; the exit code is non-zero
  only if the upload itself fails twice.
- Threads pinned to the 8 declared vCPUs (`OMP/OPENBLAS/MKL_NUM_THREADS`, torch and XGBoost).

## Data used at run time (all public; information available at or before t0 only)
| Source | Domain | What | Rule |
|---|---|---|---|
| NOAA ACE SWEPAM + MAG 1-hour monthly files | sohoftp.nascom.nasa.gov | last 14 months (≈ 28 files, < 2 MB each) | the file is re-issued about hourly; if its `:Issued:` time is ≤ t0 all its rows are used, otherwise only rows with label + 77 min ≤ t0 (measured publication delay). Status codes 0–8 with values are used (as in training). |
| SDO/AIA synoptic 1024² NRT, 193 and 211 Å; HMI 1k magnetograms | jsoc1.stanford.edu | images for lags 0–6 and 27 days (≈ 16–24 FITS of ~1.2 MB) | `T_OBS` ≤ t0 − 18 min and ≤ 14 h old; if the newest image is missing, images up to 6 / 12 / 24 h older |
| SWPC real-time solar wind 1-minute JSON | services.swpc.noaa.gov | optional rebuild of hours NOAA had not published yet (minutes published ≤ t0 − 15 min) | **disabled** in this version (`rules.json` = `{"rtsw": null}`) |

Total download: tens of MB per run. Other declared domains are fallbacks for provider changes.

## Model (weights in `bundle/`, exported from our training runs; `bundle/manifest.json` lists md5 + versions)
1. In-situ ensemble **v4h**: mean of Ridge, 72 XGBoost models (one per lead) and a 1-D CNN over the last
   168 h (5 seeds), on 291+ ACE features (speed, density, temperature, Bt, Bz, 27/54-day recurrence,
   compression features), trained with weights from the official TIMSE (thresholds = unique observed speeds).
2. **x3h** Ridge with coronal-hole features: a small U-Net (1.9 M parameters, trained on the published
   Inceoglu et al. maps of Collin et al. 2024) segments coronal holes on AIA 193/211; features per lag and
   HMI magnetic features (empty when HMI is unavailable).
3. Blend per lead band `y = w·v4h + (1 − w)·x3h` (w = 0.85 / 0.60 / 0.55 for 1–24 / 25–48 / 49–72 h) and a
   fast-wind regime correction `y' = y + λ·p·(expert − y)` (p = P(V ≥ 550) from an XGBoost detector per lead,
   expert = Ridge trained on V ≥ 500; λ = 0.75 / 1 / 1).
4. If ACE speed is missing for ≥ 6 h (≥ 12 h) up to t0, the same structure trained for that gap (lag7 / lag13).
5. Fallback chain: no images → v4h only; a member fails → remaining members; no usable ACE → persistence;
   nothing → 420 km/s. Output clipped to 200–1500 km/s.
Training: ACE 2000–2016 (images 2010-06 → 2016), validation 2017–2020, test 2021-04 → 2025-03, blocks of
90 days. Replay of 40 past t0 through this code reproduces the offline predictions (≤ 0.0001 km/s).

## Build and dependencies
`public.ecr.aws/docker/library/python:3.11.16-slim`; CPU-only torch 2.14.0; versions pinned in
`requirements.txt` (same as the training environment); our package installed with `pip install --no-deps`.
Resources: 8192 CPU units / 32768 MiB. Typical run: 1–2.5 min plus image pull.

## Reproducibility
`swp/` is the exact code; `bundle/manifest.json` records the git commit, package versions and md5 of every
weight file. Training configs are in `bundle/runs/<run>/config.yaml`; the full pipeline (data download,
training, evaluation, bundle export with `scripts/live/export_bundle.py`) is in the repository.
