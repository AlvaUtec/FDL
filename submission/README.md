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

## Model (bundle `candidate_v5avg_r25`; `/app/bundle/manifest.json` lists md5 + versions)
The bundle installed in this image is the one named in `bundle_src/source.json` (its `set` is in
`/app/bundle/candidate.json`); the description below is `s8avg_r25`. Prepared variants with the same structure:
`s8avg` (image Ridge and regime trained 2010-06 → 2016), `s8avg_r26` (trained to 2024-06) and `s8avg_r25_dino`
(adds 24 features per image from a frozen DINOv2 ViT-S/14 on AIA 193/211: CLS, disk mean and central-meridian
mean, PCA 3 × 8; the ViT code and weights are inside the bundle, no network).
1. Two in-situ ensembles, each the mean of Ridge, 72 XGBoost models (one per lead) and a 1-D CNN over the
   last 168 h (5 seeds), on 291+ ACE features (speed, density, temperature, Bt, Bz, 27/54-day recurrence,
   compression features), trained with weights from the official TIMSE (thresholds = unique observed speeds):
   **v4h_s8** (ACE 2000–2016) and **v4oh_s8** (cleaned OMNI 1973–1999, rescaled to ACE, + ACE 2000–2016).
   ACE hours with status 1–8 that carry values are used as inputs and targets.
2. **x3h** Ridge with coronal-hole features: a small U-Net (1.9 M parameters, trained on the published
   Inceoglu et al. maps of Collin et al. 2024) segments coronal holes on AIA 193/211; features per lag and
   HMI magnetic features (empty when HMI is unavailable). Trained 2010-06 → 2023-06 (validation 2023-10 →
   2025-03).
3. For each ensemble, a blend per lead band `y = w·ens + (1 − w)·x3h` and a fast-wind regime correction
   `y' = y + λ·p·(expert − y)` (p = P(V ≥ 550) from an XGBoost detector per lead, expert = Ridge trained on
   V ≥ 500): w = 0.85 / 0.60 / 0.55 and λ = 0.75 / 1 / 1 with v4h_s8; w = 0.90 / 0.65 / 0.55 and
   λ = 0.50 / 1 / 1 with v4oh_s8 (1–24 / 25–48 / 49–72 h, chosen on validation). **The forecast is the mean of
   the two systems.**
4. If ACE speed is missing for ≥ 6 h up to t0, the same structure trained for that gap (lag7: inputs end at
   t0 − 7 h).
5. Fallback chain: no images → mean of the two ensembles; a member fails → remaining members; no usable ACE
   (or a speed gap ≥ 72 h) → persistence; nothing → 420 km/s. Output clipped to 200–1500 km/s.
Evaluation: paired comparison on 90-day blocks (test 2021-04 → 2025-03, recent period 2025-07 →). Replay of 40
past t0 through this code reproduces the offline predictions (median 3.5e-5 km/s), and the container gives the
same 72 values as our training environment for a recorded live t0 (max difference 0.0000 km/s).

## Weights: downloaded once at build time
The ZIP carries no weights (the platform did not process our ~400 MiB ZIP). `bundle_src/source.json` holds the
URL and md5 of the bundle zip, published as a public GitHub Release
(https://github.com/AlvaUtec/prisma-swp-bundles/releases/tag/bundles-v1). During `docker build`,
`fetch_bundle.py` (standard library only) downloads it to `/app/bundle`, checks the zip md5 and the md5 of
every file against `manifest.json`, and **fails the build** on any mismatch, so the image always holds exactly
the exported model. Nothing is downloaded from GitHub at run time (it is not a run-time data source).

## Build and dependencies
`public.ecr.aws/docker/library/python:3.11.16-slim`; CPU-only torch 2.14.0; versions pinned in
`requirements.txt` (same as the training environment); our package installed with `pip install --no-deps`.
Resources: 8192 CPU units / 32768 MiB. Typical run: under 1 min plus image pull (dry run on the platform: 51 s).

## Reproducibility
`swp/` is the exact code; `/app/bundle/manifest.json` records the git commit, package versions and md5 of every
weight file. Training configs are in `/app/bundle/runs/<run>/config.yaml`; the full pipeline (data download,
training, evaluation, bundle export with `scripts/live/export_bundle.py`) is in the repository.
