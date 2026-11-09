#!/usr/bin/env bash
# Team Prisma — run.sh, derived from the official template (submission_pack/run.sh).
# The official "EDIT THIS LINE" block is replaced by our workflow plus a safety net:
# the run never ends without uploading 72 finite values (model -> fallback.py -> bash constant).
# No "set -e" on purpose: every failure is handled below.
set -uo pipefail

T0="${1:?FATAL: no timestamp argument supplied by platform}"
echo "[run] t0=${T0} submission=${SUBMISSION_ID:-unknown}"

OUT=/tmp/forecast.json
RUN_DIR="$(mktemp -d)"
trap 'rm -rf "$RUN_DIR"' EXIT
rm -f "$OUT"

# ================= EDIT THIS LINE (our workflow) ==============
# Threads pinned to the declared vCPUs (unpinned joblib/BLAS threads hung jobs on our cluster).
NT="${SWP_THREADS:-8}"
export OMP_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT" \
       NUMEXPR_NUM_THREADS="$NT" SWP_TORCH_THREADS="$NT"

# Rules merged over the bundle rules (e.g. {"rtsw": null} = no rtsw fill). Validated by build_zip.py.
RULES="$(cat /app/rules.json 2>/dev/null || echo '{}')"

START=$(date +%s)
timeout --kill-after=15 "${SWP_TIMEOUT_S:-660}" \
    python3 -m swp.live.forecast --t0 "$T0" --bundle /app/bundle --work "$RUN_DIR/work" \
        --out "$OUT" --diag "$RUN_DIR/diag.json" --rules "$RULES"
RC=$?
echo "[run] forecast exit=${RC} after $(( $(date +%s) - START ))s"
python3 /app/fallback.py summary "$RUN_DIR/diag.json" || true

# Safety net: if the model did not leave a valid forecast (crash, OOM, timeout), write one.
if ! python3 /app/fallback.py check "$OUT" "$T0"; then
    echo "[run] WARNING: no valid forecast from the model, writing the fallback"
    python3 /app/fallback.py write "$OUT" "$T0" "$RUN_DIR/work/ace" || true
fi
if ! python3 /app/fallback.py check "$OUT" "$T0" 2>/dev/null; then
    echo "[run] WARNING: python fallback failed, writing constant 420 km/s from bash"
    D="${T0:0:4}-${T0:4:2}-${T0:6:2}T${T0:9:2}:${T0:11:2}:${T0:13:2}Z"
    V="$(date -u -d "${T0:0:8} ${T0:9:2}:${T0:11:2} UTC + 1 hour" +%Y-%m-%dT%H:%M:%SZ)"
    VALS="$(printf '420.0,%.0s' $(seq 72))"
    printf '{"t0": "%s", "valid_from": "%s", "forecast_speed_kms": [%s]}' "$D" "$V" "${VALS%,}" > "$OUT"
fi
# ==============================================================

echo "[run] produced $(wc -c < "$OUT") bytes"
# The forecast itself in the log (653-662 bytes), to compare live runs with our offline reproduction.
echo "[forecast] $(tr -d '\n' < "$OUT" 2>/dev/null)"
if ! /app/upload.sh "$OUT"; then
    echo "[run] upload failed, retrying in 10 s"
    sleep 10
    /app/upload.sh "$OUT" || { echo "[run] FATAL: upload failed twice"; exit 1; }
fi
echo "[run] done"
