#!/usr/bin/env bash
# Diagnóstico local (NO va en el ZIP): dónde se va el tiempo de swp.live.forecast dentro de la imagen.
#   MSYS_NO_PATHCONV=1 docker run --rm --cpus=8 --memory=24g -v "C:/Users/amgar/Documents/MIT/FDL/submission/tools:/diag:ro" \
#       --entrypoint bash swp-local /diag/diag_run.sh <T0>
set -u
T0="${1:?uso: diag_run.sh <YYYYMMDDTHHMMSSZ>}"
NT="${SWP_THREADS:-8}"
export OMP_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT" NUMEXPR_NUM_THREADS="$NT" SWP_TORCH_THREADS="$NT"
D="${T0:0:4}/${T0:4:2}/${T0:6:2}"
echo "== red desde el contenedor (t0=$T0, hilos=$NT)"
for u in "https://sohoftp.nascom.nasa.gov/sdb/ace/monthly/${T0:0:6}_ace_swepam_1h.txt" \
         "https://jsoc1.stanford.edu/data/aia/synoptic/nrt/$D/" \
         "https://jsoc1.stanford.edu/data/hmi/fits/$D/" \
         "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json"; do
    curl -s -o /dev/null --max-time 30 -w "  %{http_code} conectar=%{time_connect}s total=%{time_total}s bytes=%{size_download}  $u\n" "$u" \
        || echo "  FALLA (curl exit $?)  $u"
done
W="$(mktemp -d)"
( while sleep 30; do
    n=$(find "$W/work" -type f 2>/dev/null | wc -l)
    last=$(find "$W/work" -type f -printf '%T@ %P\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2)
    echo "== +${SECONDS}s archivos=$n tamaño=$(du -sh "$W/work" 2>/dev/null | cut -f1) último=$last"
  done ) &
MON=$!
cat > "$W/go.py" <<PY
import faulthandler, runpy, sys
faulthandler.dump_traceback_later(120, repeat=True)   # pila de Python cada 2 min mientras corre
sys.argv = ["forecast", "--t0", "$T0", "--bundle", "/app/bundle", "--work", "$W/work",
            "--out", "$W/forecast.json", "--diag", "$W/diag.json", "--rules", '{"rtsw": null}']
runpy.run_module("swp.live.forecast", run_name="__main__")
PY
echo "== modelo"
timeout 840 python3 "$W/go.py"; RC=$?
kill "$MON" 2>/dev/null
echo "== exit=$RC tras ${SECONDS}s"
python3 - "$W/diag.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print("sin diag.json:", type(e).__name__); sys.exit()
for k in ("level", "system", "gap_h", "seconds"):
    print(f"  {k}: {d.get(k)}")
for e in d.get("errors", []):
    print("  ERROR", e.get("step"), "|", e.get("error"))
print("  ace:", json.dumps(d.get("ace", {}), default=str)[:500])
log = d.get("image_log") or []
print(f"  image_log: {len(log)} entradas, {sum('error' in x for x in log)} con error; últimas 12:")
for x in log[-12:]:
    print("   ", json.dumps(x)[:200])
PY
