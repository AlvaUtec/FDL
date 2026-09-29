# slurm/

Plantillas `sbatch` para Engaging. Se lanzan desde la raíz del repo:

```bash
conda activate swp && mkdir -p logs
sbatch slurm/run_baselines.sbatch                    # L2 horario
SOURCE=ace_rtsw sbatch slurm/run_baselines.sbatch    # archivo real-time NOAA
```

Particiones públicas: `mit_quicktest` (15 min), `mit_normal` (12 h, CPU), `mit_normal_gpu` (6 h, 2 GPU),
`mit_preemptable` (48 h, requiere checkpointing). Ajustar a las que tengas acceso (`sinfo`).
