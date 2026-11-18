#!/bin/bash
# B3 (18 Nov, official score): after the mixed-loss runs of submit_mix.sh, choose w / lambda with the official
# metric and apply the fixed rule (CPU only, stored predictions + the gap table):
#   x7b_gaps.py --metric official     -> $SWP_RESULTS/x7_s8_official/x7b_weights.json  (cand_s8_<suf>, lag7_s8, lag13_s8)
#   omni_s8_check.py --metric official -> $SWP_RESULTS/omni_s8_official/weights.json    (member B)
#   mix_check.py                      -> $SWP_RESULTS/mix_check_<suf>/ (rule B3: ADOPT mix / keep r26; decision.json)
# Usage: [DEP=<job ids of submit_mix.sh, the DEPS line>] bash slurm/trained/submit_mix_check.sh [suffix, default mix]
# (suffix other than mix: the two weight folders get _<suffix>). Overrides: PART_CPU, EXCLUDE.
set -euo pipefail
SUF=${1:-mix}
TAG=""; [ "$SUF" != mix ] && TAG=_$SUF
PART_CPU=${PART_CPU:-mit_normal}
EXCLUDE=${EXCLUDE-node1804}
S=slurm/trained
R=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
mkdir -p logs
X=(); [ -n "$EXCLUDE" ] && X=(--exclude="$EXCLUDE")
sb()  { sbatch --parsable --export=ALL ${X[@]+"${X[@]}"} "$@"; }
D0=(); [ -n "${DEP:-}" ] && D0=(--dependency=afterok:$DEP)
g=$(sb -p "$PART_CPU" ${D0[@]+"${D0[@]}"} -c 8 --mem=64G -t 02:00:00 -J x7b-official-$SUF -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/x7b_gaps.py --systems cand_s8_$SUF,lag7_s8,lag13_s8 --ref-run v4h_s8 --ref-system cand_s8_$SUF --metric official --gaps 0,6,12 --out $R/x7_s8_official$TAG")
o=$(sb -p "$PART_CPU" --dependency=afterok:$g -c 4 --mem=48G -t 01:00:00 -J omni-official-$SUF -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/omni_s8_check.py --metric official --key cand_s8_$SUF --omni-run v4oh_s8_$SUF --weights-in $R/x7_s8_official$TAG/x7b_weights.json --out $R/omni_s8_official$TAG")
c=$(sb -p "$PART_CPU" --dependency=afterok:$o -c 4 --mem=48G -t 01:00:00 -J mix-check-$SUF -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/mix_check.py --suffix $SUF")
echo "x7b $g | omni $o | mix_check $c"
echo "logs: logs/x7b-official-${SUF}_$g.out  logs/omni-official-${SUF}_$o.out  logs/mix-check-${SUF}_$c.out"
