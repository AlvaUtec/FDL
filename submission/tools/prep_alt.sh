#!/usr/bin/env bash
# Prepare an alternative bundle WITHOUT uploading it: build the ZIP (--bundle-url), docker build, replay the
# Engaging parity recording offline and compare, optionally test_local.sh. Git Bash, from the repo root.
#   [T0=<t0 of the recording>] bash submission/tools/prep_alt.sh <v5avg|v5avg_r26|v5avg_r25_dino|v5avg_r26_mix|v5avg_r26_mix_lag7> [--test-local]
# Needs: candidate_<name>.zip in the repo root, ~/Downloads/parity_<name>_$T0.tgz, Docker running.
set -euo pipefail
NAME=${1:?name}; TL=${2:-}
T0=${T0:-20261109T180000Z}
case "$NAME" in
  v5avg)          MD5=ca05ef5d3d44a70bae779b57e9fca883; DIR=v5avg_url;  IMG=swp-v5avg ;;
  v5avg_r26)      MD5=4cd50495b553c99fa117254de3fc93a1; DIR=v5avg_r26;  IMG=swp-r26 ;;
  v5avg_r25_dino) MD5=c1071b9fbb8b9524674924b69551794b; DIR=v5avg_dino; IMG=swp-dino ;;
  v5avg_r26_mix)  MD5=3736e5fe4164f0862226ac2cae1465ee; DIR=v5avg_r26_mix;  IMG=swp-mix ;;
  v5avg_r26_mix_lag7) MD5=2ca1f9bdc3896e37e52891566963ea77; DIR=v5avg_r26_mix_lag7; IMG=swp-mixlag7 ;;
  v5avg_r26_mix_lag7_stack) MD5=371f65606fb03843798563ddf590c41d; DIR=v5avg_r26_mix_lag7_stack; IMG=swp-stack ;;
  v5avg_r26_mix_lag7_cme) MD5=a306e82c99456678f4ad84f8474312c6; DIR=v5avg_r26_mix_lag7_cme; IMG=swp-cme ;;
  *) echo "unknown name $NAME"; exit 2 ;;
esac
ROOT=$(pwd); B=submission/_build/$DIR; URL=https://github.com/AlvaUtec/prisma-swp-bundles/releases/download/bundles-v1/candidate_$NAME.zip
[ -f submission/build_zip.py ] || { echo "run from the repo root"; exit 2; }
[ -z "$(git status --porcelain src submission)" ] || { echo "FATAL: uncommitted changes in src/ or submission/"; git status --short src submission; exit 1; }
echo "== $NAME | code $(git log -1 --format=%h) | bundle md5 $MD5"
LOCAL=$(md5sum "candidate_$NAME.zip" | cut -d' ' -f1)
[ "$LOCAL" = "$MD5" ] || { echo "FATAL: local candidate_$NAME.zip md5 $LOCAL != $MD5"; exit 1; }
curl -sIL "$URL" | grep -iE '^HTTP|content-length' | tail -2
python3 submission/build_zip.py --bundle "candidate_$NAME.zip" --bundle-md5 "$MD5" --bundle-url "$URL" \
    --kit ../benchlab-starter-kit --with-local-tests --build-dir "$B" | grep -E 'bundle ok|zip md5|^OK|FATAL|ERROR'
( cd "$B/pkg" && docker build --platform linux/amd64 -t "$IMG" . > ../docker_build.log 2>&1 ) || { tail -30 "$B/docker_build.log"; exit 1; }
grep -E '\[bundle\]|imports ok|dino ok|FATAL|naming to' "$B/docker_build.log" | sed 's/^#[0-9]* [0-9.]* //'
echo "image size: $(docker image inspect "$IMG" --format '{{.Size}}' | awk '{printf "%.0f MiB", $1/1048576}')"
mkdir -p submission/_build/parity && tar xzf ~/Downloads/parity_${NAME}_$T0.tgz -C submission/_build/parity
S=$(date +%s)
MSYS_NO_PATHCONV=1 docker run --rm --network none --cpus=8 --memory=24g -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 \
    -e MKL_NUM_THREADS=8 -e SWP_TORCH_THREADS=8 -v "$(cygpath -m "$ROOT")/submission/tools:/diag:ro" \
    -v "$(cygpath -m "$ROOT")/submission/_build/parity:/par" --entrypoint python3 "$IMG" \
    /diag/parity.py replay --t0 "$T0" --bundle /app/bundle --rules-file /app/rules.json --dir /par/${NAME}_$T0 2>&1 \
    | grep -v -i 'xformers\|warnings.warn'
echo "replay wall time: $(( $(date +%s) - S )) s"
python3 submission/tools/parity.py compare --dir submission/_build/parity/${NAME}_$T0
if [ "$TL" = "--test-local" ]; then
  S=$(date +%s)
  ( cd "$B/pkg/local_tests" && CPU=8 MEM=24g bash test_local.sh "$T0" > ../../test_local.log 2>&1 ) || true
  echo "test_local wall time: $(( $(date +%s) - S )) s"
  grep -E '\[(run|diag|check|upload)\]|PASS|FAIL' "$B/test_local.log" | cut -c1-200 || true
  grep '^\[forecast\] {' "$B/test_local.log" | python3 -c "import sys,json; j=json.loads(sys.stdin.read().split('[forecast] ',1)[1]); print('forecast line:', len(j['forecast_speed_kms']), 'values')" || echo "forecast line: MISSING"
fi
echo "ZIP $B/prisma_submission.zip md5 $(md5sum "$B/prisma_submission.zip" | cut -d' ' -f1)  (NOT uploaded)"
