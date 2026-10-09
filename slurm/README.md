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
