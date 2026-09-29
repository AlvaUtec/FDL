# submission/

Aquí vivirá el paquete que se sube a Benchlab (Dockerfile, run.sh, upload.sh, submission.json, README.md, model.py).

Partir del `submission_pack/` del starter kit oficial:
https://github.com/TLAB-HGU/Benchlab-Solar-Wind-Prediction-AI-Tournament-2026

No se copia todavía porque su licencia es preliminar (v0.9). El modelo final debe importar `swp`
(copiar `src/swp` al build context) para que el código del backtest y el de inferencia sean el mismo.
El `conformance_pack` NO va en este repo: se sube sin modificar.
