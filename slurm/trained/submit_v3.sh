#!/bin/bash
# Bundle v3 (27 Oct, status <= 8 adopted until the organizers say otherwise), all with Slurm dependencies:
#   1. train the gap fallbacks with the ACE status 1-8 rows kept: v4h_lag7_s8 + x3h_kmunet_lag7_s8, and lag13
#      (the candidate itself, v4h_s8 + x3h_kmunet_s8, was trained the night of 26-27 Oct)
#   2. x7b_gaps.py on cand_s8 / lag7_s8 / lag13_s8: w and lambda on validation (x7b_weights.json), the gap test
#      and the gap frequency with the s8 data  -> $SWP_RESULTS/x7_s8/
#   3. export_bundle.py --set s8 -> $SWP_RESULTS/bundle/candidate_v3 (+ .zip), rules ace_status_max 8, rtsw margin 15
#   4. replay.py: 40 test issue times through the live code vs the offline s8 candidate (should be ~0)
# Usage (repo root, conda env swp):  bash slurm/trained/submit_v3.sh
set -euo pipefail
PART_CPU=${PART_CPU:-mit_normal}
EXCLUDE=${EXCLUDE-node1804}
S=slurm/trained
R=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
X=(); [ -n "$EXCLUDE" ] && X=(--exclude="$EXCLUDE")
sb() { sbatch --parsable --export=ALL ${X[@]+"${X[@]}"} "$@"; }
D7=$(bash $S/submit_pair.sh configs/trained_v4h_lag7_s8.yaml configs/trained_x3h_kmunet_lag7_s8.yaml | sed -n 's/^DEPS //p')
D13=$(bash $S/submit_pair.sh configs/trained_v4h_lag13_s8.yaml configs/trained_x3h_kmunet_lag13_s8.yaml | sed -n 's/^DEPS //p')
[ -n "$D7" ] && [ -n "$D13" ] || { echo "submission failed"; exit 1; }
G=$(sb -p "$PART_CPU" --dependency=afterok:$D7:$D13 -c 8 --mem=96G -t 03:00:00 -J x7b-s8 -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/x7b_gaps.py --systems cand_s8,lag7_s8,lag13_s8 --ref-run v4h_s8 --ref-system cand_s8 --out $R/x7_s8")
E=$(sb -p "$PART_CPU" --dependency=afterok:$G -c 4 --mem=32G -t 01:00:00 -J bundle-v3 -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && python scripts/live/export_bundle.py --set s8 --with-lag13 --weights $R/x7_s8/x7b_weights.json --out $R/bundle/candidate_v3")
P=$(sb -p "$PART_CPU" --dependency=afterok:$E -c 8 --mem=48G -t 01:00:00 -J replay-v3 -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/replay.py --bundle $R/bundle/candidate_v3 --n 40 --ace-rule train")
echo "x7b $G | bundle $E | replay $P"
echo "logs: logs/x7b-s8_$G.out  logs/bundle-v3_$E.out  logs/replay-v3_$P.out   | monitor: squeue -u ${USER:-$(whoami)}"
