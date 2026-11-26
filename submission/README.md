# Team Prisma — FDL Benchlab Solar Wind Prediction 2026

72 hourly forecasts of the solar-wind speed at L1 (NOAA SWPC ACE/SWEPAM 1-hour `speed`, km/s) for
t0 + 1 h … t0 + 72 h, from public near-real-time data downloaded inside the container at run time.
Source code: https://github.com/AlvaUtec/FDL (package `src/swp`; this ZIP ships a copy in `swp/`).

## Public method summary (Terms §10.4)
Team Prisma forecasts the hourly solar-wind speed at L1 for t0 + 1 … t0 + 72 h with a statistical / machine-learning
system that runs entirely inside the container on public near-real-time data. Inputs: NOAA ACE SWEPAM and MAG hourly
data for the last 14 months (sohoftp.nascom.nasa.gov; the SWPC hourly JSON on services.swpc.noaa.gov only if a monthly
file cannot be downloaded); SDO/AIA 193 and 211 Å synoptic images and HMI magnetograms (jsoc1.stanford.edu) at lags of
0–6 and 27 days; and the WSA-ENLIL+Cone CME simulations of NASA's DONKI service (ccmc.gsfc.nasa.gov). A small U-Net
segments coronal holes on the AIA images; their area and position per lag, plus HMI magnetic features, feed an image
Ridge model trained on 2010–2024. Two in-situ ensembles (Ridge, one XGBoost per lead and a 1-D CNN over the last
168 h) use about 300 ACE features (speed, density, temperature, field, 27- and 54-day recurrence, compression); one
is trained on ACE 2000–2016, the other on OMNI 1973–1999 rescaled to ACE plus ACE 2000–2016. Each ensemble is
blended with the image model per lead band and corrected by a fast-wind regime model (an XGBoost detector of
V ≥ 550 km/s and an expert trained on fast wind); the forecast is the mean of the two systems. Models are trained
with an equal mix of plain and threshold-weighted squared error. Finally, each Earth-directed CME arrival predicted
by DONKI raises the forecast smoothly around the predicted arrival time towards a speed derived from the CME speed;
it never lowers it. If ACE speed is missing for 6 h or more before t0, a variant trained for that gap is used;
without images, the in-situ ensembles alone; without usable ACE, persistence. Weights were chosen on 2013–2020
data and checked on 2021–2025 and on data since July 2025.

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
| SWPC ACE hourly JSON (SWEPAM, MAG) | services.swpc.noaa.gov | last ~30 days, only for a month whose monthly file failed | same row rule (label + 77 min ≤ t0); values identical to the monthly file |
| DONKI WSA-ENLIL+Cone simulations | ccmc.gsfc.nasa.gov | one JSON list per run, [t0 − 10 d, t0] (~0.1 MB) | `modelCompletionTime` ≤ t0 − 6 h; see "CME information" |

Total download: tens of MB per run. Other declared domains are fallbacks for provider changes.

## Model (bundle `candidate_v5avg_r26_mix_lag7_cme`; `/app/bundle/manifest.json` lists md5 + versions)
The bundle installed in this image is the one named in `bundle_src/source.json` (its `set` is in
`/app/bundle/candidate.json`).
1. Two in-situ ensembles, each the mean of Ridge, 72 XGBoost models (one per lead) and a 1-D CNN over the last
   168 h (5 seeds), on 291+ ACE features (speed, density, temperature, Bt, Bz, 27/54-day recurrence, compression
   features): **v4h_s8_mix** (ACE 2000–2016) and **v4oh_s8_mix** (cleaned OMNI 1973–1999, rescaled to ACE, + ACE
   2000–2016). ACE hours with status 1–8 that carry values are used as inputs and targets. Sample weights
   `(1 − λ) + λ·w(y)` with λ = 0.5 and w the threshold (TIMSE) weight of the target speed.
2. **x3h** Ridge with coronal-hole features (`x3h_kmunet_s8_r26_mix`): a small U-Net (1.9 M parameters, trained on
   the published Inceoglu et al. maps of Collin et al. 2024) segments coronal holes on AIA 193/211; features per lag
   and HMI magnetic features (empty when HMI is unavailable). Trained 2010-06 → 2024-06.
3. For each ensemble, a blend per lead band `y = w·ens + (1 − w)·x3h` and a fast-wind regime correction
   `y' = y + λ·p·(expert − y)` (p = P(V ≥ 550) from an XGBoost detector per lead, expert = Ridge trained on
   V ≥ 500): w = 0.80 / 0.55 / 0.50 with v4h_s8_mix and 0.85 / 0.60 / 0.50 with v4oh_s8_mix, λ = 0.75 / 1 / 1 in both
   (1–24 / 25–48 / 49–72 h, chosen on validation). **The forecast is the mean of the two systems**, then the CME
   expert (next section).
4. If ACE speed is missing for ≥ 6 h up to t0, the same structure trained for that gap (lag7: `v4h_lag7_s8_mix` +
   `x3h_kmunet_lag7_s8_mix`, inputs end at t0 − 7 h, w = 0.70 / 0.55 / 0.45, λ = 1 / 1 / 1), without the CME expert.
5. Fallback chain: no images → mean of the two ensembles; a member fails → remaining members; no usable ACE
   (or a speed gap ≥ 72 h) → persistence; nothing → 420 km/s. Output clipped to 200–1500 km/s.
Evaluation: paired comparison on 90-day blocks with the official score (validation 2017–2020, test 2021-04 → 2025-03,
recent period 2025-07 →). Replay of 40 past t0 through this code reproduces the offline predictions (within 1e-4 km/s),
and the container gives the same 72 values as our training environment for recorded live t0 (max difference
0.0000 km/s), including one with an active CME arrival.

## CME information (DONKI, CCMC)
At each issue time t0 the container downloads, once, the WSA-ENLIL+Cone simulations of NASA's DONKI service
(https://ccmc.gsfc.nasa.gov/DONKI/WS/get/WSAEnlilSimulations) completed in [t0 − 10 days, t0]. A simulation is used
only if its `modelCompletionTime` is at least 6 h before t0 (publication margin; 95 % of the simulations completed
since 2021 were entered in DONKI within 9 h of completion, the median within 13 min). For each CME only its most
recent simulation counts. Each predicted Earth arrival (direct hits only; glancing blows and minor impacts are
ignored) adds a smooth time kernel (linear rise over the 12 h before the predicted shock, 24 h plateau, 24 h linear
decay) and an expected speed at L1 of a · v_cone^b km/s (a = 82.48, b = 0.264, fitted on 2013–2020); the forecast is
raised towards that speed by λ · kernel (λ = 0.25 / 0.5 / 0.25 for leads 1–24 / 25–48 / 49–72 h). The forecast is
never lowered. The expert is applied only to the main system (not to the ACE-gap variant or the fallbacks). If the
download fails or the answer is not valid, the forecast is exactly the one without CME information and the error is
logged. Only `ccmc.gsfc.nasa.gov` is contacted (one request per run, timeout 15 s, 2 tries).

**Logging and reproducibility.** Every DONKI answer is logged in `diag.json` (`cme`): URL, download time (UTC),
duration, size, SHA-256 of the response, number of records and simulations, the arrivals used and the largest change
applied; the run log prints a one-line summary (`[diag] cme …`). DONKI analyses are edited after publication, but the
simulations are not (all 6,719 runs of 2010-06 → 2026-11 are version 1) and only simulation fields are used;
`ipsList` (added after an arrival is observed) is never read. The SHA-256 of a DONKI answer can change between calls
without any change of content (the internal order of `ipsList`, a field that is not read, is not stable). A re-run
can still differ if DONKI receives a simulation late (about 5 % arrive more than 6 h after completion): that is a
change of the public source, documented by the logged hash.

## Data timing
ACE monthly files are rewritten about hourly. If a downloaded file's `:Issued:` time is ≤ t0 it is the copy that
existed at t0 and all its rows are used; otherwise only rows with label + 77 min ≤ t0 are used (77 min is the
measured publication delay, so the last row used is normally t0 − 2 h). The SWPC hourly JSON fallback applies the
same row rule. Hourly labels are interpreted as the **start** of the averaging hour (label t = mean of t … t + 59 min),
consistent with verifying lead h against the row labelled t0 + h. Rows with status 0–8 that carry values are used as
inputs. An AIA / HMI image is used only if its `T_OBS` ≤ t0 − 18 min.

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
Resources: 8192 CPU units / 32768 MiB. Typical run: about 1 min plus image pull.

## Reproducibility
`swp/` is the exact code; `/app/bundle/manifest.json` records the git commit, package versions and md5 of every
weight file. Training configs are in `/app/bundle/runs/<run>/config.yaml`; the full pipeline (data download,
training, evaluation, bundle export with `scripts/live/export_bundle.py`) is in the repository.
