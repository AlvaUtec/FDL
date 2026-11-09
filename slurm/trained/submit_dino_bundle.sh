#!/bin/bash
# DINO live part (9 Nov, for the decision with Enrique; DINO did not pass r25_check): bundle
# candidate_v5avg_r25_dino (the r25 average with the DINO image Ridge + regime, + dino/ code, weights, PCA),
# its replay of 40 test t0 through the live code (expected ~0), and the DINO parity of the live path:
# archive FITS vs the stored table (expected ~0) and NRT vs final images (what changes live).
# Usage: bash slurm/trained/submit_dino_bundle.sh
set -euo pipefail
PART_CPU=${PART_CPU:-mit_normal}
EXCLUDE=${EXCLUDE-node1804}
S=slurm/trained
R=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
mkdir -p logs
X=(); [ -n "$EXCLUDE" ] && X=(--exclude="$EXCLUDE")
sb()  { sbatch --parsable --export=ALL ${X[@]+"${X[@]}"} "$@"; }
name=candidate_v5avg_r25_dino
e=$(sb -p "$PART_CPU" -c 4 --mem=48G -t 01:00:00 -J bundle-$name -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && python scripts/live/export_bundle.py --set s8avg_r25_dino --weights $R/x7_s8/x7b_weights.json --weights2 $R/omni_s8/weights.json --out $R/bundle/$name && md5sum $R/bundle/$name.zip")
q=$(sb -p "$PART_CPU" -c 8 --mem=64G -t 01:30:00 -J replay-$name --dependency=afterok:$e -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/replay.py --bundle $R/bundle/$name --n 40 --ace-rule train")
p=$(sb -p "$PART_CPU" -c 8 --mem=32G -t 01:30:00 -J dino-parity --dependency=afterok:$e -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/dino_parity.py --bundle $R/bundle/$name --n 40 --nrt --n-nrt 30 --threads 8")
echo "$name: bundle $e | replay $q | dino parity $p  (logs/bundle-${name}_$e.out, logs/replay-${name}_$q.out, logs/dino-parity_$p.out)"
