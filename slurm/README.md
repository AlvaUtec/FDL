# slurm/

Plantillas `sbatch` para Engaging. Se lanzan desde la raíz del repo:

```bash
conda activate swp && mkdir -p logs
sbatch slurm/run_baselines.sbatch                    # L2 horario
SOURCE=ace_rtsw sbatch slurm/run_baselines.sbatch    # archivo real-time NOAA
```

Límites por usuario (documentación de ORCD y `sacctmgr show qos`, 21 oct 2026). Cada tarea de un array
cuenta como un job para `MaxSubmitPU` (pendientes + corriendo):

| Partición | Tiempo máx. | CPU / GPU / memoria | MaxSubmitPU |
|---|---|---|---|
| `mit_normal` | 12 h | 96 / – / 386G | 448 |
| `mit_normal_gpu` | 6 h | 32 / 2 / 515G | 64 |
| `mit_quicktest` | 15 min | 48 / – / 193G | **8** |
| `mit_preemptable` | 48 h | 1024 / 4 / 4T | 256 (puede detenerse: usar `--requeue` y tareas reiniciables) |

En `mit_quicktest` no caben arrays de más de 8 tareas (contando los otros jobs que tengas ahí).
Ver los límites: `sacctmgr -P show qos format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU | grep -E "Name|mit_"`.

## Modelos entrenados (`slurm/trained/`)

```bash
bash slurm/trained/submit_pipeline.sh configs/<run>.yaml          # dataset → train → predict → evaluate
STAGES="evaluate" bash slurm/trained/submit_pipeline.sh configs/<run>.yaml   # solo re-evaluar (p. ej. añadir el ensemble)
bash slurm/trained/submit_hpo.sh configs/trained_baselines_mse.yaml          # búsqueda de hiperparámetros + resumen
```

La búsqueda escribe `configs/tuned/v1_mse_best.yaml`, que usan las runs `trained_v3_*.yaml` (`models_file:`).
`evaluate.py` añade `ensemble` = media de ridge, xgb y nn cuando las tres predicciones existen.

## Métricas y protocolo de comparación (F1, 19 oct 2026)

`evaluate.py` escribe tres columnas de TIMSE en `metrics/overall.csv`:

| Columna | Definición | Uso |
|---|---|---|
| `TIMSE` | Hipótesis anterior (cada observación es un umbral) | Comparar con tablas viejas |
| `TIMSE_u` | Oficial: umbrales = velocidades observadas únicas, todo el split junto | Referencia |
| `TIMSE_90d` | Oficial en bloques de 90 días de t0, promediado (lo que mide la ventana en vivo) | **Selección de modelos** |

También escribe `metrics/blocks.csv` (TIMSE por bloque), `metrics/paired.csv` (cada modelo contra
`evaluate.paired_refs`: diferencia relativa media, IC bootstrap 95 %, % de bloques ganados, prueba de
signos, veredicto) y actualiza `$SWP_RESULTS/leaderboard.csv` (una fila por run/modelo/split).
El split `holdout` no aparece en ninguna tabla salvo `report_holdout: true` (se usa recién en F5).

```bash
STAGES="evaluate" bash slurm/trained/submit_pipeline.sh configs/trained_v3_mse.yaml   # re-evaluar runs viejas
python scripts/trained/compare_runs.py --ref configs/trained_v3_mse.yaml:ridge \
    --cand configs/trained_v3_mix25.yaml:ridge configs/trained_v3_mix50.yaml:ridge     # entre runs
```

## Imágenes AIA (`slurm/aia/`, Exp X1)

```bash
mkdir -p logs && sbatch slurm/aia/01_download_synoptic.sbatch     # 2010 → 2026, un año por tarea, 3 a la vez
python scripts/aia/download_synoptic.py --summary                 # cobertura en disco por año y longitud de onda
```
193 y 211 Å, 4 imágenes por día (05:40, 11:40, 17:40, 23:40 UT, ~20 min antes de cada t0, como en vivo),
del archivo sinóptico final de JSOC y, si falta, del árbol NRT. Se puede re-lanzar para rellenar huecos.

## Agujeros coronales (Exp X2) y prueba con imágenes (Exp X3)

```bash
python scripts/aia/get_correction_table.py                  # una vez: tabla de degradación AIA (V10, la de aiapy)
sbatch slurm/aia/02_extract_features.sbatch                 # features por target, un año por tarea
python scripts/aia/extract_features.py --summary            # cobertura y área media por extractor
srun -p mit_quicktest -c 8 --mem=16G -t 00:15:00 python scripts/aia/diagnose_masks.py --per-year 12   # ca/chm por etapa
sbatch -p mit_normal -c 8 --mem=32G -t 01:00:00 --wrap "python scripts/aia/bench_psf.py"   # PSF 193/211 (una vez) y costo
JSOC_EMAIL=alvamau@mit.edu sbatch slurm/aia/03_km_pairs.sbatch   # km: pares exacto (nivel 1 4096²) vs aproximado
srun -p mit_quicktest -c 8 --mem=16G -t 00:15:00 python scripts/aia/compare_collin.py --per-year 12   # vs mapas de Inceoglu (Collin 2024)
srun -p mit_quicktest -c 8 --mem=16G -t 00:15:00 python scripts/aia/km_variants.py --per-year 10       # km: puntos abiertos del paper
bash slurm/aia/04_km_unet.sh   # km opción B: pares sinóptica→mapa (CPU, 2010–2024) y U-Net (GPU) → $SWP_RESULTS/km_unet
sbatch -J km-unet-eval -p mit_normal_gpu --gres=gpu:1 -c 8 --mem=64G -t 00:20:00 -o logs/%x_%j.out \
    --wrap 'source slurm/trained/_env.sh; python scripts/aia/km_unet_train.py --eval-only'   # métricas y QC sin re-entrenar
for a in insitu th kmunet ca chm vote all; do MODELS="ridge" bash slurm/trained/submit_pipeline.sh configs/trained_x3_$a.yaml; done
python scripts/trained/compare_runs.py --ref configs/trained_x3_insitu.yaml:ridge --leads 36-72 \
    --cand configs/trained_x3_{th,kmunet,ca,chm,vote,all}.yaml:ridge
# Con la cola congestionada: todas las etapas de varias configs en UN job (Ridge), p. ej. X3a (2000-2016 + imágenes):
sbatch -p mit_normal,mit_preemptable --requeue -c 16 --mem=48G -t 01:00:00 -J x3a -o logs/%x_%j.out \
    --wrap 'bash slurm/trained/run_inline.sh "build train predict evaluate" configs/trained_x3a_kmunet.yaml configs/trained_x3a_vote.yaml'
python scripts/trained/compare_runs.py --ref configs/trained_v4_insitu.yaml:ridge --cand configs/trained_x3a_{kmunet,vote}.yaml:ridge
python scripts/trained/blend_runs.py --a configs/trained_v4_insitu.yaml:ensemble --b configs/trained_x3_kmunet.yaml:ridge --leads 36-72   # mezcla v4 + imágenes
# X3d-A: área de agujeros por tiempo de paso por el meridiano central (configs trained_x3d_{kmunet,vote}_{cmt,both}.yaml)
```
Extractores (`src/swp/aia/extractors.py`): `th` umbral fijo, `kmunet` U-Net que reproduce los mapas de
Inceoglu 2022 (entrenada con Collin et al. 2024; reemplazó al k-means `km` el 22 oct), `ca` umbral por
región tipo CATCH (Heinemann 2019), `chm` umbrales de CHIMERA 171/193/211 (Garton 2018), `vote` ≥ 2 de
kmunet/ca/chm, más `vote_unc` (desacuerdo en el borde, Reiss et al. 2021; Linker et al. 2021). Con HMI se
descartan regiones de flujo balanceado. La extracción necesita los pesos de la U-Net
(`$SWP_RESULTS/km_unet/unet.pt` o `SWP_KMUNET`).
Preprocesamiento (`src/swp/aia/image.py`): DN → DN/s, corrección suave de abrillantamiento al limbo de
Verbeeck et al. 2014 (radios 0.70/0.95/1.08/1.12 R☉) y división por la mediana del disco; la degradación
(fórmula de aiapy, `src/swp/aia/degradation.py`) solo afecta a las features de brillo absoluto `logmed*`.
Estas se calculan pero X3 no las usa por defecto (`aia.absolute_brightness: false`). La tabla V10 es la
versión más reciente en JSOC `aia.response` (consultado el 2026-10-19), y su última época, desde el
2020-06-01, es plana. Por eso, después de 2020 mezclarían degradación instrumental con actividad solar.
Imágenes de control mensuales con las máscaras de cada extractor en `$SWP_RESULTS/ch_qc/`.
