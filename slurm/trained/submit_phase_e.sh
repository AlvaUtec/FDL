#!/bin/bash
# Phase E (25 Nov), level L1 in a bundle: the cand + the CME expert of scripts/live/phase_e_l1.py, only if its rule
# passed (l1_<base>_decision.json has "cme"). Technical gate as in phase D: tests -> export + md5 -> replay (40 t0,
# GATE against the offline reference with the expert) and the parity recording at the last 6-hourly cycle, which
# now includes the DONKI answer. Nothing here uploads; the existing bundles are not touched.
#
# Usage (repo root, conda env swp):  bash slurm/trained/submit_phase_e.sh mix|stack
#   mix    candidate_v5avg_r26_mix_lag7_cme        the active cand (#10) + cme
#   stack  candidate_v5avg_r26_mix_lag7_stack_cme  the stacked cand + cme
set -euo pipefail
MODE=${1:-}
PART_CPU=${PART_CPU:-mit_normal,mit_preemptable}
EXCLUDE=${EXCLUDE-node1804,node3006}
S=slurm/trained
R=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
D=${SWP_DATA:-$HOME/orcd/pool/fdl/data}
mkdir -p logs
X=(--requeue --kill-on-invalid-dep=yes); [ -n "$EXCLUDE" ] && X+=(--exclude="$EXCLUDE")
sb() { sbatch --parsable --export=ALL "${X[@]}" "$@"; }
PY="source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python"
BASE=candidate_v5avg_r26_mix_lag7
W="--weights $R/phase_c/weights_A.json --weights2 $R/omni_s8_official/weights.json"
case "$MODE" in
  mix)   N=${BASE}_cme;       Q=$R/phase_e/l1_mix_decision.json;   ARGS="--set s8avg_r26_mix_lag7 $W --cme $Q" ;;
  stack) N=${BASE}_stack_cme; Q=$R/phase_e/l1_stack_decision.json
         ARGS="--set s8avg_r26_mix_lag7_stack $W --stack $R/phase_c/extra_choices.json --cme $Q" ;;
  *) echo "usage: bash slurm/trained/submit_phase_e.sh mix|stack" >&2; exit 1 ;;
esac
for f in $R/phase_c/weights_A.json $R/omni_s8_official/weights.json submission/tools/parity.py submission/rules.json \
         src/swp/live/donki.py src/swp/live/cme.py "$Q"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
grep -q '^ "cme": {' "$Q" || { echo "$Q has no \"cme\": rule L1 did not pass for this base, nothing to package" >&2; exit 1; }
grep -q "def cme_step" src/swp/live/forecast.py || { echo "src/swp/live/forecast.py has no cme_step (git pull?)" >&2; exit 1; }
ls "$D"/donki/raw/enlil/*.json > /dev/null 2>&1 || { echo "no $D/donki/raw/enlil (the replay reference needs it)" >&2; exit 1; }
if [ -e "$R/bundle/$N" ] || [ -e "$R/bundle/$N.zip" ]; then echo "$R/bundle/$N already exists: not overwritten" >&2; exit 1; fi

t=$(sb -p "$PART_CPU" -c 4 --mem=32G -t 00:30:00 -J phase-e-tests -o logs/%x_%j.out --wrap "$PY -m pytest tests -q")
e=$(sb -p "$PART_CPU" --dependency=afterok:$t -c 4 --mem=48G -t 00:45:00 -J phase-e-export -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && python scripts/live/export_bundle.py $ARGS --out $R/bundle/$N && md5sum $R/bundle/$N.zip && ls -l $R/bundle/$N.zip")
rp=$(sb -p "$PART_CPU" --dependency=afterok:$e -c 8 --mem=48G -t 00:45:00 -J phase-e-replay -o logs/%x_%j.out \
      --wrap "$PY scripts/live/replay.py --bundle $R/bundle/$N --n 40 --ace-rule train")
M=${N#candidate_}
pa=$(sb -p "$PART_CPU" --dependency=afterok:$e -c 8 --mem=32G -t 00:30:00 -J phase-e-parity -o logs/%x_%j.out \
      --wrap "source $S/_env.sh && T0=\$(date -u -d @\$(( (\$(date -u +%s) - 7200) / 21600 * 21600 )) +%Y%m%dT%H0000Z) && PYTHONPATH=\$HOME/FDL/src OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SWP_TORCH_THREADS=8 python submission/tools/parity.py record --t0 \$T0 --bundle $R/bundle/$N --rules-file submission/rules.json --dir $R/parity/${M}_\$T0 && grep -c DONKI $R/parity/${M}_\$T0/rec/index.json && python -c \"import json,sys; d=json.load(open('$R/parity/${M}_\$T0/record/diag.json')); print('level', d.get('level')); print('cme', json.dumps(d.get('cme'))[:900]); print('errors', d.get('errors'))\" && tar czf $R/parity/parity_${M}_\$T0.tgz -C $R/parity ${M}_\$T0 && ls -l $R/parity/parity_${M}_\$T0.tgz")
echo "mode $MODE -> bundle $N | tests $t | export (+ md5) $e | replay $rp | parity $pa"
echo "$t $e $rp $pa" > logs/phase_e_jobs_$MODE.txt
echo "logs: logs/phase-e-tests_$t.out logs/phase-e-export_$e.out logs/phase-e-replay_$rp.out logs/phase-e-parity_$pa.out"
