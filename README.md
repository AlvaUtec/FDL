# FDL — Solar Wind Prediction 2026

Solar-wind speed forecasting (72 h, hourly) for the **FDL Benchlab Solar Wind Prediction AI Tournament 2026**.
Entrenamiento y experimentos corren en **Engaging (MIT ORCD)**; la submission final es un contenedor CPU que Benchlab ejecuta cada 6 h.

## Estructura

```
configs/            yaml por experimento
src/swp/
  data/             loaders: ACE L2 (h5), ACE real-time NOAA (monthly txt)
  eval/             métricas (RMSE, MAE, TIMSE-hipótesis) + Backtest cada 6 h con corte en t0
  models/           baselines (naive, recurrence27, trailing27_mean, blend) y, luego, modelos ML
  features/, utils/
scripts/            download_ace_rtsw.py, run_baselines.py, trained/ (pipeline de modelos entrenados)
slurm/              plantillas sbatch para Engaging (trained/ = pipeline con dependencias)
notebooks/          01_baselines, 02_baseline_results, 03_trained_results (notebooks in English)
submission/         paquete Benchlab (a partir del starter kit)
tests/              pytest
data/               fuera de git, agrupada por origen (ver data/README.md); $SWP_DATA
results/            fuera de git; $SWP_RESULTS
docs/               documentación de la competencia (PDFs fuera de git)
```

## Setup en Engaging

```bash
git clone https://github.com/AlvaUtec/FDL.git && cd FDL
module load miniforge
conda env create -f environment.yml      # crea el env "swp" e instala el paquete en modo editable
conda activate swp
# alternativa sin conda: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .
python -m ipykernel install --user --name swp     # para usarlo en OnDemand Jupyter

# en ~/.bashrc
export SWP_DATA=$HOME/orcd/pool/fdl/data
export SWP_RESULTS=$HOME/orcd/pool/fdl/results
```

Copiar `data/ace_l2_caltech_asc/` a `$SWP_DATA/ace_l2_caltech_asc/` (ver `data/README.md`), por ejemplo con `scp`/`rsync` o Globus.

## Datos

| Fuente | Uso | Cómo |
|---|---|---|
| ACE L2 MAG/SWEPAM 64 s → horario (1998-02 → 2024-07) | entrenamiento histórico | H5 ya construidos |
| ACE real-time NOAA `swepam_1h` + `mag_1h` (2000-08 → hoy) | mismo producto que el target en vivo | `python scripts/download_ace_rtsw.py` (login node) |

Convención de tiempo: toda serie horaria se etiqueta por el **inicio** de la hora (como NOAA). El H5 horario L2 viene etiquetado por el borde derecho y `load_l2_hourly` lo corre −1 h.

## Baselines

```bash
python scripts/run_baselines.py --source ace_l2_hourly --save-forecasts   # ~10 s en CPU
sbatch slurm/run_baselines.sbatch                                         # lo mismo como job
```

Notebooks (en OnDemand Jupyter, kernel `swp`):

| Notebook | Para qué |
|---|---|
| `notebooks/01_baselines.ipynb` | Corre el backtest dentro del notebook para una fuente (`SWP_SOURCE`) — exploración interactiva |
| `notebooks/02_baseline_results.ipynb` | Visualiza las salidas de los jobs de Slurm (`$SWP_RESULTS/baselines/*/`) y compara L2 vs NOAA real-time: métricas, error por lead, por año, por velocidad observada y un caso de estudio |

Salidas de `run_baselines.py` por fuente: `scores_{all,eval}.csv`, `by_horizon_{rmse,mae,timse}[_eval].csv`,
`by_year_{rmse,mae,timse}.csv`, `forecasts_<model>.parquet` (con `--save-forecasts`) y `meta.json`. Resultado en ACE L2, emisiones 2017-01 → 2024-07 (blend ajustado con ≤ 2016):

| Modelo | TIMSE* | RMSE (km/s) | MAE (km/s) |
|---|---|---|---|
| blend (naive + 27 d) | 9 305 | 67.0 | 49.5 |
| naive (oficial) | 13 597 | 83.5 | 59.7 |
| recurrence27 | 15 861 | 96.4 | 71.4 |
| trailing27_mean | 15 935 | 86.8 | 67.9 |

\*TIMSE según nuestra hipótesis (`src/swp/eval/metrics.py`) hasta que Benchlab publique la definición oficial.

## Reglas clave de Benchlab

- 72 valores horarios t0+1 … t0+72 (km/s), JSON ≤ 1 MiB, `null` permitido.
- Solo información publicada en o antes de t0. Contenedor linux/amd64, CPU, ≤ 8 vCPU/32 GB, 15 min, stateless.
- La submission se publica bajo licencia MIT.

## Modelos entrenados (Ridge, XGBoost, CNN)

Pipeline de Slurm con dependencias; el notebook `03_trained_results.ipynb` solo carga resultados.

```bash
conda activate swp && pip install -r requirements.txt     # agrega scikit-learn, xgboost, torch
bash slurm/trained/submit_pipeline.sh                                  # run v1 (loss ponderada TIMSE)
bash slurm/trained/submit_pipeline.sh configs/trained_baselines_mse.yaml   # run v1_mse (MSE simple)
```

| Etapa | Recurso | Paralelismo |
|---|---|---|
| `00_build_dataset` | CPU | 1 job (~1 min) |
| `10_train_ridge` | CPU, 32 cores | 72 leads en paralelo (joblib) |
| `11_train_xgb` | GPU (`mit_normal_gpu`) | array de 8 tareas × 9 leads |
| `12_train_nn` | GPU | array de 5 seeds (ensemble) |
| `20_predict` | CPU | array de 16 shards por familia de modelos |
| `30_evaluate` | CPU | 1 job; escribe `metrics/*.csv` |

Splits por fecha de emisión (purga de 72 h en cada frontera): train 2000–2016, val 2017–2020, test 2021→hoy.
Resultados en `$SWP_RESULTS/trained/<source>/<run_name>/{dataset,models,predictions,metrics}`.
