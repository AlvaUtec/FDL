# Solar Wind Speed Forecasting at L1 (FDL Benchlab 2026)

Operational machine learning system that forecasts the hourly solar wind speed at the L1 point, between the Sun and Earth, for the next 72 hours. A new forecast is issued every 6 hours from public near real time data: ACE in situ plasma and magnetic field measurements, SDO/AIA extreme ultraviolet images of the Sun, and NASA DONKI coronal mass ejection simulations. Built by Team PRISMA for the **FDL Benchlab Solar Wind Prediction AI Tournament 2026**, in collaboration with **MIT Haystack Observatory**.

## Problem

The solar wind is the stream of charged particles that flows continuously from the Sun. Its speed at L1, about 1.5 million km upstream of Earth, is the main driver of geomagnetic activity: fast streams from coronal holes and coronal mass ejections (CMEs) trigger storms that disturb satellites, GNSS positioning, HF radio communications and power grids. Forecasting it days ahead gives operators time to protect their assets.

At each forecast time t0 (00, 06, 12 and 18 UTC) the system issues 72 hourly forecasts of the ACE/SWEPAM bulk speed, from t0 + 1 h to t0 + 72 h, using only information published at or before t0. Forecasts are scored against the observed speed with the official metric: the mean over lead times of √(RMSE × TRMSE), where TRMSE weights errors on high speed observations more heavily.

## Highlights

* **Beats every official baseline:** 14 % lower RMSE than persistence, 22 % than climatology and 37 % than 27 day recurrence on 2021 to 2025.
* **Ranked 12th of 50 teams** on the live leaderboard (31 Dec 2026).
* **Multimodal:** in situ ensembles, a U-Net on solar images and a CME expert on NASA simulations.
* **In production:** a CPU container that forecasts every 6 hours in about 65 seconds, with forecasts identical to the cluster bit for bit.

## Data

All sources are public. The repository does not include data; `data/README.md` explains how to obtain it.

| Source | Variables | Resolution | Use |
|---|---|---|---|
| NOAA SWPC ACE real time SWEPAM and MAG (monthly files) | speed, density, temperature, \|B\|, Bz | hourly, 2000 → present | training, live input, target |
| ACE Level 2 (Caltech ASC) | same | 64 s → hourly, 1998 → 2024 | historical training |
| NASA OMNI (low resolution) | same, rescaled to ACE | hourly, 1973 → 1999 | extended training for one ensemble |
| SDO/AIA synoptic images, 193 and 211 Å (JSOC) | coronal hole masks and positions | 1024², 4 per day, 2010 → present | image model features |
| SDO/HMI magnetograms (JSOC) | radial field under coronal holes | 1k, 2010 → present | image model features |
| NASA CCMC DONKI WSA-ENLIL simulations | predicted CME arrival time, cone speed, direct or glancing impact | per simulation, 2010 → present | CME expert |
| Richardson & Cane ICME list, DONKI IPS shocks | observed CME arrivals | event list | evaluation only |

Every series is time stamped at the start of its hour. Live inputs follow strict publication rules: an ACE hourly row is used only once it has been published (about 1 h 17 min after its timestamp), and a DONKI simulation only if it finished at least 6 h before t0.

## Approach

**Features.** About 300 in situ features per forecast time: recent history of speed, density, temperature and magnetic field; 27, 81 and 365 day means; 27 and 54 day recurrence (solar rotation); and compression and total pressure indicators. Image features come from a U-Net (1.9 M parameters) trained to segment coronal holes on AIA 193 and 211 Å images: coronal hole area, latitude band and position relative to the central meridian at lags of 0 to 6 and 27 days, plus the HMI magnetic field. CME features place a smooth time kernel around each Earth arrival predicted by WSA-ENLIL.

**Models.** One model per lead time (72 leads):

* **Ridge regression**
* **XGBoost**
* **1D CNN** over the last 168 hours of ACE data (5 seeds)

These form two in situ ensembles, one trained on ACE 2000 to 2016 and one on OMNI 1973 to 1999 plus ACE. A separate Ridge model uses the coronal hole features.

**Blend.** Each ensemble is blended with the image model using weights per lead band (1 to 24, 25 to 48 and 49 to 72 h) chosen on the validation period; the weight of the images grows with lead time. A regime model (an XGBoost detector of V ≥ 550 km/s plus an expert trained on fast wind) corrects the blend in proportion to the predicted probability of fast wind. The final forecast is the mean of the two systems, followed by a CME expert that raises the forecast towards the expected speed of each predicted CME arrival. Models are trained with an equal mix of plain and threshold weighted squared error, which matched the official metric better than either loss alone. A variant retrained for missing ACE data takes over when the last 6 hours of speed are unavailable.

**Evaluation.** The official metric was reimplemented and checked against the organizers' scorer to within 1e-6. Splits are by forecast date with a 72 h purge at each boundary: train up to 2016, validation 2017 to 2020, test 2021-04 to 2025-03, plus a recent holdout from 2025-07. Candidates are compared with a paired bootstrap over 90 day blocks, and every adoption rule was fixed before seeing the results.

**Why not a more complex architecture.** More complex options were tested under the same adoption rules, and none beat the blend: a Temporal Fusion Transformer with the CME arrivals as known future inputs (5 to 6 % worse on validation and test; with 3.5 M parameters it overfit the available training years), features from the Surya solar foundation model and from DINOv2, stacking with learned weights per model family, and retraining the models with the CME features as inputs. Each one either lost or did not hold on the recent holdout, so the final system keeps the simpler blend, which generalized best.

## Results

All numbers below are on the test period 2021-04 to 2025-03, for forecasts issued at 00, 06, 12 and 18 UTC, with RMSE in km/s averaged over 90 day blocks.

**In situ models**

| Model | Ensemble A (ACE 2000 to 2016) | Ensemble B (OMNI and ACE 1973 to 2016) |
|---|---|---|
| Ridge | 72.95 | 73.85 |
| XGBoost | 69.95 | 69.64 |
| 1D CNN | 71.56 | 72.01 |
| Ensemble (mean of the three) | 70.43 | 70.83 |

XGBoost is the strongest single model in RMSE, but the ensemble has the best official score in both systems (87.86 and 87.61, against 88.05 to 89.55 for the individual models), because averaging reduces the large errors on fast wind that the score weights most.

**Full system against the official baselines**

| Model | RMSE | Blend improvement |
|---|---|---|
| Persistence | 77.94 | 13.9 % lower |
| Climatology (469.5 km/s) | 86.24 | 22.2 % lower |
| 27 day recurrence | 105.71 | 36.5 % lower |
| Best single model (XGBoost, ensemble B) | 69.64 | 3.6 % lower |
| **Blend (two ensembles + image model + regime)** | **67.11** | |

The CME expert improves the official score by a further 0.98 % on the test period (95 % CI from 0.45 % to 1.55 %) and 1.30 % on the 2025-07 to 2026-07 holdout, with the gain concentrated on hours with real CME arrivals.

**Live leaderboard.** **12th of 50 as of 31 Dec 2026.** The live evaluation runs from 27 Nov 2026 to 18 Feb 2027; final results are announced in spring 2027.

## How to run

**Install**

```bash
git clone https://github.com/AlvaUtec/FDL.git && cd FDL
conda env create -f environment.yml        # creates env "swp" and installs the package in editable mode
conda activate swp
# without conda: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .

export SWP_DATA=/path/to/data              # raw and processed data
export SWP_RESULTS=/path/to/results        # datasets, models, predictions, metrics
python scripts/download_ace_rtsw.py        # ACE real time archive; see data/README.md for the other sources
pytest                                     # unit and integration tests
```

**Pretrained models.** The trained model bundles (weights, per lead models, blend weights and rules, U-Net) are published as releases of [AlvaUtec/prisma-swp-bundles](https://github.com/AlvaUtec/prisma-swp-bundles). The bundle that runs in the competition is `candidate_v5avg_r26_mix_lag7_cme.zip` in release [`bundles-v1`](https://github.com/AlvaUtec/prisma-swp-bundles/releases/tag/bundles-v1); every file is checked against the md5 manifest inside the bundle.

```bash
curl -L -o bundle.zip https://github.com/AlvaUtec/prisma-swp-bundles/releases/download/bundles-v1/candidate_v5avg_r26_mix_lag7_cme.zip
unzip bundle.zip -d bundle
```

**Train locally** (all stages of one configuration, one after another):

```bash
MODELS="ridge" bash slurm/trained/run_inline.sh "build train predict evaluate" configs/trained_v4h_s8_mix.yaml
MODELS="xgb nn" bash slurm/trained/run_inline.sh "train predict evaluate" configs/trained_v4h_s8_mix.yaml   # GPU recommended
```

**Train on a SLURM cluster** (dependent jobs: dataset, Ridge on CPU, XGBoost and CNN on GPU arrays, prediction shards, evaluation):

```bash
PART_CPU=<cpu-partition> PART_GPU=<gpu-partition> bash slurm/trained/submit_pipeline.sh configs/trained_v4h_s8_mix.yaml
```

Blending, the regime model and the CME expert are fitted with `scripts/trained/blend_runs.py`, `scripts/trained/train_regime.py` and `scripts/live/phase_e_l1.py`.

**Generate a forecast** (with the pretrained bundle, or with one you export from your own runs):

```bash
python scripts/live/export_bundle.py --out "$SWP_RESULTS/bundle/my_bundle"      # optional: package your own models
python -m swp.live.forecast --t0 20261224T120000Z --bundle ./bundle \
    --work ./work --out ./forecast.json --diag ./diag.json
```

`submission/` contains the Dockerfile and tooling that package the same code as the competition container; during the build it downloads the bundle from the release above and verifies its md5.

## Repository structure

```
configs/            experiment configurations (YAML), one per model run
data/               data instructions only; data lives in $SWP_DATA
docs/               competition notes (organizer documents are not redistributed)
external/surya/     setup for the Surya foundation model (explored, not used in the final system)
notebooks/          analysis notebooks; research/ holds the documented experiment series
scripts/trained/    dataset building, training, prediction, blending and evaluation
scripts/live/       live forecasting checks, bundle export, replay and validation studies
scripts/aia/        solar image download, preprocessing and U-Net coronal hole segmentation
scripts/plots/      figure generation
slurm/              SLURM job templates and pipelines
src/swp/data/       ACE, OMNI and real time data loaders
src/swp/features/   in situ, image and CME feature engineering
src/swp/aia/        image processing and U-Net
src/swp/models/     Ridge, XGBoost, CNN, attention and TFT models
src/swp/eval/       official metric, backtesting and paired bootstrap tests
src/swp/live/       operational forecast pipeline (downloads, blend, fallbacks, CME expert)
submission/         competition container (Dockerfile, run script, packaging tools)
tests/              pytest suite
```

Trained model bundles: [AlvaUtec/prisma-swp-bundles](https://github.com/AlvaUtec/prisma-swp-bundles).

## Acknowledgments

This work was developed by Team PRISMA for the **FDL Benchlab Solar Wind Prediction AI Tournament 2026**, organized by the Frontier Development Lab and Trillium Technologies with NASA, SWx TREC at CU Boulder and Queen Mary University of London, in collaboration with **MIT Haystack Observatory**. Computations ran on the MIT ORCD Engaging cluster. Data courtesy of NOAA SWPC, NASA CDAWeb and SPDF, the ACE Science Center, the SDO/AIA and HMI teams at JSOC (Stanford) and the NASA CCMC DONKI service.

## License

Released under the [Apache License 2.0](LICENSE), as required for tournament submissions.

## Author

Designed and developed by **Alvaro M. Garcia Hurtado** ([GitHub](https://github.com/AlvaUtec)).
