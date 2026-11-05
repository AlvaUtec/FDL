# Cómo actualizar la submission (Prisma) — guía para el equipo

Lo que se sube es `submission/_build/prisma_submission.zip`, armado por `build_zip.py`. **No** se edita a mano.

## Qué se puede cambiar sin tocar el contenedor
| Cambio | Dónde | Qué hacer |
|---|---|---|
| Modelo nuevo (pesos, mezcla, λ, sistemas) | bundle exportado en Engaging con `scripts/live/export_bundle.py` | traerlo a Windows y pasarlo con `--bundle` |
| Heurística en código (ingesta, imágenes, respaldos) | `src/swp/live/*.py` | commit; entra sola al reconstruir |
| Regla sin reexportar (relleno rtsw, márgenes, recorte) | `submission/rules.json` (se mezcla con las reglas del bundle) | editar el JSON |

Un bundle nuevo entra sin cambios si: (1) sale de `export_bundle.py` (mismo `candidate.json`), (2) usa solo
los paquetes de `requirements.txt`, (3) el ZIP final queda ≤ 500 MiB (el v3 ocupa 380.8 MiB), (4) pasó el
replay en Engaging. Si necesita otro paquete o dominio: `requirements.txt` / `submission.json`.

## Pasos (Windows, Git Bash, Docker Desktop encendido)
1. Kit oficial clonado fuera del repo (una vez):
   `cd /c/Users/amgar/Documents/MIT && git clone -c core.autocrlf=false https://github.com/Trillium-Technologies/benchlab-starter-kit`
2. Bundle: en Engaging `md5sum $SWP_RESULTS/bundle/<bundle>.zip`; bajarlo con OnDemand → Files → Download.
3. Armar: `python submission/build_zip.py --bundle <ruta al .zip> --bundle-md5 <md5> --kit ../benchlab-starter-kit --with-local-tests`
   (debe terminar en `OK`; revisa md5 del bundle, submission.json, rules.json y los límites).
4. Probar: `cd submission/_build/pkg/local_tests && CPU=8 MEM=32g bash test_local.sh <t0 reciente>` hasta `PASS`;
   revisar en el log `[diag] level=... errors=0`.
5. Subir el ZIP en el portal y esperar `ELIGIBLE` (cada resubida vuelve a calificar; la última debe estar
   ELIGIBLE antes del 10 nov 19:00 Lima = 11 nov 00:00 UTC).
