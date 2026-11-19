#!/bin/bash
# Phase D (18 Nov night, claude/fase_d_fdl.md): the second bundle, one mode per call. Every bundle keeps the cand runs
# and weights of candidate_v5avg_r26_mix_lag7 and its retrained lag7 (set s8avg_r26_mix_lag7, weights of phase C).
#
#   stack        D1: tests (the whole suite; nothing is exported if one fails) -> export
#                candidate_v5avg_r26_mix_lag7_stack (--set s8avg_r26_mix_lag7_stack --stack phase_c/extra_choices.json)
#                + md5 -> replay of 40 test issue times against the OFFLINE STACKING reference (the technical gate:
#                its last line "GATE ... OK") and the parity recording; in parallel D3 on the stacked cand
#                (phase_d_check.py --only d3 --cand stack), which only matters if the gate is OK
#   stack_qmap   D1 + D3: the same with the map of phase_d/d3_stack_decision.json (only if D3 passed on the stack)
#   qmap         D3 alone: the mix cand + the map of phase_d/d3_mix_decision.json (only if D1 is out and D3 passed on the mix)
# Each mode: export + md5sum, replay (40 t0) and parity recording at the last 6-hourly cycle. Nothing here uploads.
# Usage (repo root):  bash slurm/trained/submit_phase_d.sh stack        Overrides: PART_CPU, EXCLUDE
set -euo pipefail
MODE=${1:-}
PART_CPU=${PART_CPU:-mit_normal,mit_preemptable}
EXCLUDE=${EXCLUDE-node1804,node3006}
S=slurm/trained
R=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
mkdir -p logs
X=(--requeue --kill-on-invalid-dep=yes); [ -n "$EXCLUDE" ] && X+=(--exclude="$EXCLUDE")
sb() { sbatch --parsable --export=ALL "${X[@]}" "$@"; }
PY="source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python"
BASE=candidate_v5avg_r26_mix_lag7
W="--weights $R/phase_c/weights_A.json --weights2 $R/omni_s8_official/weights.json"

case "$MODE" in
  stack)      N=${BASE}_stack;      ARGS="--set s8avg_r26_mix_lag7_stack $W --stack $R/phase_c/extra_choices.json"; Q="" ;;
  stack_qmap) N=${BASE}_stack_qmap; Q=$R/phase_d/d3_stack_decision.json
              ARGS="--set s8avg_r26_mix_lag7_stack $W --stack $R/phase_c/extra_choices.json --qmap $Q" ;;
  qmap)       N=${BASE}_qmap;       Q=$R/phase_d/d3_mix_decision.json; ARGS="--set s8avg_r26_mix_lag7 $W --qmap $Q" ;;
  *) echo "usage: bash slurm/trained/submit_phase_d.sh stack|stack_qmap|qmap" >&2; exit 1 ;;
esac

for f in $R/phase_c/weights_A.json $R/omni_s8_official/weights.json scripts/live/phase_d_check.py submission/tools/parity.py submission/rules.json; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
grep -q "def stack_members" src/swp/live/blend.py && grep -q "def qmap" src/swp/live/blend.py \
  || { echo "src/swp/live/blend.py has no stack_members / qmap: the phase D live code is not here (git pull?)" >&2; exit 1; }
case "$MODE" in stack*) [ -f "$R/phase_c/extra_choices.json" ] || { echo "missing $R/phase_c/extra_choices.json (phase_c_extra.py)" >&2; exit 1; } ;; esac
if [ -n "$Q" ]; then
  [ -f "$Q" ] || { echo "missing $Q (run phase_d_check.py --only d3 first)" >&2; exit 1; }
  grep -q '^ "qmap": {' "$Q" || { echo "$Q has no \"qmap\": D3 did not pass its rule, there is no map to package" >&2; exit 1; }
fi

t=$(sb -p "$PART_CPU" -c 4 --mem=32G -t 00:30:00 -J phase-d-tests -o logs/%x_%j.out --wrap "$PY -m pytest tests -q")
e=$(sb -p "$PART_CPU" --dependency=afterok:$t -c 4 --mem=48G -t 00:45:00 -J phase-d-export -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && python scripts/live/export_bundle.py $ARGS --out $R/bundle/$N && md5sum $R/bundle/$N.zip && ls -l $R/bundle/$N.zip")
rp=$(sb -p "$PART_CPU" --dependency=afterok:$e -c 8 --mem=48G -t 00:45:00 -J phase-d-replay -o logs/%x_%j.out \
      --wrap "$PY scripts/live/replay.py --bundle $R/bundle/$N --n 40 --ace-rule train")
M=${N#candidate_}
pa=$(sb -p "$PART_CPU" --dependency=afterok:$e -c 8 --mem=32G -t 00:30:00 -J phase-d-parity -o logs/%x_%j.out \
      --wrap "source $S/_env.sh && T0=\$(date -u -d @\$(( (\$(date -u +%s) - 7200) / 21600 * 21600 )) +%Y%m%dT%H0000Z) && PYTHONPATH=\$HOME/FDL/src OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SWP_TORCH_THREADS=8 python submission/tools/parity.py record --t0 \$T0 --bundle $R/bundle/$N --rules-file submission/rules.json --dir $R/parity/${M}_\$T0 && tar czf $R/parity/parity_${M}_\$T0.tgz -C $R/parity ${M}_\$T0 && ls -l $R/parity/parity_${M}_\$T0.tgz")
echo "mode $MODE -> bundle $N | tests $t | export (+ md5) $e | replay $rp | parity $pa"
LOGS="logs/phase-d-tests_$t.out logs/phase-d-export_$e.out logs/phase-d-replay_$rp.out logs/phase-d-parity_$pa.out"
if [ "$MODE" = stack ]; then
  q=$(sb -p "$PART_CPU" --dependency=afterok:$t -c 4 --mem=48G -t 00:45:00 -J phase-d-d3-stack -o logs/%x_%j.out \
       --wrap "$PY scripts/live/phase_d_check.py --only d3 --cand stack")
  echo "D3 on the stacked cand $q"
  LOGS="$LOGS logs/phase-d-d3-stack_$q.out"
fi
echo "logs: $LOGS"
echo "$MODE $N $t $e $rp $pa" > logs/phase_d_jobs_$MODE.txt
