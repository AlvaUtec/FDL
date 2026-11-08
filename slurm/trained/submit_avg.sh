#!/bin/bash
# A + B average (8 Nov), end to end with Slurm dependencies; no training (everything is already trained):
#   avg_check.py (stored predictions: avg vs A on test and 2025-07 onwards, r25 image Ridge inside the average)
#   -> export_bundle.py --set s8avg      -> $SWP_RESULTS/bundle/candidate_v5avg      (+ .zip; no lag13: ZIP limit)
#   -> export_bundle.py --set s8avg_r25  -> $SWP_RESULTS/bundle/candidate_v5avg_r25  (only used if rule 2 passes)
#   -> replay.py on each (40 test t0 through the live code; should be ~0 except a t0 that uses lag7)
#   -> two chained shadow runs on each (~24 h, no rtsw fill) -> $SWP_RESULTS/shadow_v5avg[_r25]
# Which bundle goes to the container is decided by the two rules printed at the end of logs/avg-check_*.out.
# Usage: bash slurm/trained/submit_avg.sh
set -euo pipefail
PART_CPU=${PART_CPU:-mit_normal}
EXCLUDE=${EXCLUDE-node1804}
S=slurm/trained
R=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
mkdir -p logs
X=(); [ -n "$EXCLUDE" ] && X=(--exclude="$EXCLUDE")
sb()  { sbatch --parsable --export=ALL ${X[@]+"${X[@]}"} "$@"; }
c=$(sb -p "$PART_CPU" -c 4 --mem=48G -t 01:00:00 -J avg-check -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/avg_check.py")
echo "check $c -> logs/avg-check_$c.out"
for v in s8avg s8avg_r25; do
  name=candidate_v5${v#s8}                        # candidate_v5avg, candidate_v5avg_r25
  e=$(sb -p "$PART_CPU" -c 4 --mem=48G -t 01:00:00 -J bundle-$name --dependency=afterok:$c -o logs/%x_%j.out \
       --wrap "source $S/_env.sh && python scripts/live/export_bundle.py --set $v --weights $R/x7_s8/x7b_weights.json --weights2 $R/omni_s8/weights.json --out $R/bundle/$name")
  q=$(sb -p "$PART_CPU" -c 8 --mem=64G -t 01:30:00 -J replay-$name --dependency=afterok:$e -o logs/%x_%j.out \
       --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/replay.py --bundle $R/bundle/$name --n 40 --ace-rule train")
  prev=$q
  for i in 1 2; do
    prev=$(sb -p "$PART_CPU,mit_preemptable" -c 2 --mem=16G -t 12:00:00 -J shadow-$name --dependency=afterany:$prev \
           -o logs/%x_%j.out --wrap "source $S/_env.sh && python scripts/live/shadow.py --hours 11.9 --bundle $R/bundle/$name --out $R/shadow_${name#candidate_} --rules '{\"rtsw\": null}'")
  done
  echo "$name: bundle $e | replay $q | shadow ...$prev  (logs/bundle-${name}_$e.out, logs/replay-${name}_$q.out)"
done
