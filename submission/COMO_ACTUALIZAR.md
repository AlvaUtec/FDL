# Cómo actualizar la submission (Prisma) — guía para el equipo

Actualizado: 9 nov 2026. Activa y `ELIGIBLE`: **`candidate_v5avg_r25`** (promedio A + B con el Ridge de
imágenes r25). El ZIP se arma con `build_zip.py`; **no** se edita a mano.

## Cómo funciona el envío (desde el 9 nov)
- La plataforma **no procesa ZIP grandes** (el de 380 MiB se subió dos veces con 204 y nunca pasó a
  BUILDING; sondas de 3 KB y 100 MiB sí). Por eso el ZIP (~0.1 MiB) lleva solo código, reglas y
  `bundle_src/source.json` (URL + md5 del bundle).
- Los pesos (el bundle exportado en Engaging) están en el **GitHub Release público**
  `AlvaUtec/prisma-swp-bundles`, tag `bundles-v1`. En el `docker build`, `fetch_bundle.py` los baja a
  `/app/bundle`, verifica el md5 del zip y cada archivo contra `manifest.json`, y si algo no coincide el
  build falla. En las corridas no se descarga nada de GitHub.
- **No borrar ni reemplazar los assets del release** mientras dure la evaluación: el build de la
  plataforma depende de esa URL. Para un bundle nuevo, subir un asset con nombre nuevo.
- El link del portal (con token) está solo en `../benchlab-starter-kit/.team`. Nunca en el repo ni en
  documentos.

## Qué se puede cambiar sin tocar el contenedor
| Cambio | Dónde | Qué hacer |
|---|---|---|
| Modelo nuevo (pesos, mezcla, λ, sistemas) | bundle exportado en Engaging con `scripts/live/export_bundle.py` | asset nuevo en el release + `--bundle-url` |
| Heurística en código (ingesta, imágenes, respaldos) | `src/swp/live/*.py` | commit; entra al rearmar el ZIP |
| Regla sin reexportar (relleno rtsw, red de imágenes, recorte) | `submission/rules.json` (se mezcla con las reglas del bundle) | editar el JSON |

## Pasos para una versión nueva (Windows: Git Bash con Docker Desktop encendido; Engaging: OnDemand)
1. **Engaging**: `md5sum $SWP_RESULTS/bundle/<bundle>.zip` y grabar la paridad en el último ciclo:
   `T0=<último ciclo YYYYMMDDTHH0000Z> && D=$SWP_RESULTS/parity/<nombre>_$T0 && srun -p mit_quicktest -c 8 --mem=32G -t 15 env PYTHONPATH=$HOME/FDL/src OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SWP_TORCH_THREADS=8 python submission/tools/parity.py record --t0 $T0 --bundle $SWP_RESULTS/bundle/<bundle> --rules-file submission/rules.json --dir $D && tar czf $SWP_RESULTS/parity/parity_<nombre>_$T0.tgz -C $SWP_RESULTS/parity <nombre>_$T0`
2. Bajar con OnDemand → Files el `<bundle>.zip` (a la raíz del repo; `*.zip` está ignorado) y el `.tgz`
   (a Descargas). Subir el zip como asset del release `bundles-v1` y comprobar:
   `curl -sIL https://github.com/AlvaUtec/prisma-swp-bundles/releases/download/bundles-v1/<bundle>.zip | grep -iE '^HTTP|content-length' | tail -2` → 200 y el tamaño exacto.
3. Armar y construir (el md5 local debe ser igual al de Engaging):
   `python3 submission/build_zip.py --bundle <bundle>.zip --bundle-md5 <md5> --bundle-url <URL del paso 2> --kit ../benchlab-starter-kit --with-local-tests --build-dir submission/_build/<nombre>`
   (debe terminar en `OK`), luego `cd submission/_build/<nombre>/pkg && docker build --platform linux/amd64 -t swp-<nombre> .`
   (debe mostrar `[bundle] ok: … files match manifest.json` e `imports ok`).
4. Paridad sin red: replay del `.tgz` con `docker run --network none … swp-<nombre> /diag/parity.py replay …`
   y `python3 submission/tools/parity.py compare --dir submission/_build/parity/<nombre>_$T0`
   → máx. |dif| ≈ 0.0000 km/s (comando completo en `claude/contenedor_fdl.md` §9).
5. Subir: `ZIP=submission/_build/<nombre>/prisma_submission.zip bash submission/tools/submit.sh` (204 = llegó).
6. Seguir el portal hasta `ELIGIBLE` y revisar el log de la corrida nueva: `[diag] level=…` (el sistema
   esperado), `images used=True … img_finite=1.0`, `[check] ok`, `[upload] ok`.

Cada resubida reemplaza a la anterior y vuelve a calificar; si falla, la activa queda sin calificar hasta
subir otra (respaldo probado: `submission/_build/v5avg_r25/` o `submission/_build/v3url/`). La última tiene
que estar `ELIGIBLE` antes del **10 nov 19:00 Lima (11 nov 00:00 UTC)**.
