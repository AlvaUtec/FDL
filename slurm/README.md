# slurm/

Plantillas `sbatch` para Engaging. Se lanzan desde la raíz del repo:

```bash
conda activate swp && mkdir -p logs
sbatch slurm/run_baselines.sbatch                    # L2 horario
SOURCE=ace_rtsw sbatch slurm/run_baselines.sbatch    # archivo real-time NOAA
```

Particiones públicas: `mit_quicktest` (15 min), `mit_normal` (12 h, CPU), `mit_normal_gpu` (6 h, 2 GPU),
`mit_preemptable` (48 h, requiere checkpointing). Ajustar a las que tengas acceso (`sinfo`).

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
