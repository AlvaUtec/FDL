#!/bin/bash
# B4 (18 Nov, official score): ONLY if mix_check.py says ADOPT mix. Bundle candidate_v5avg_r26_<suf> (the mixed-loss
# average, official w / lambda, lag7_s8 with its official weights, no lag13: ZIP), its md5, and the replay of 40 test
# issue times through the live code (expected 39/40 ~ 0; the t0 2024-01-05 06:00 uses lag7).
# Usage: [CALIB=1] bash slurm/trained/submit_mix_bundle.sh [suffix, default mix]
#   CALIB=1 writes the calibration of $SWP_RESULTS/mix_check_<suf>/decision.json into the bundle rules (only when
#   mix_check.py said "with calib"; the export fails if that file has no "calib" entry).
# The parity recording for the container is a separate srun (submission/COMO_ACTUALIZAR.md, step 3).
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
name=candidate_v5avg_r26_$SUF
CAL=""; [ -n "${CALIB:-}" ] && CAL="--calib $R/mix_check_$SUF/decision.json"
e=$(sb -p "$PART_CPU" -c 4 --mem=48G -t 01:00:00 -J bundle-$name -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && python scripts/live/export_bundle.py --set s8avg_r26_$SUF --weights $R/x7_s8_official$TAG/x7b_weights.json --weights2 $R/omni_s8_official$TAG/weights.json $CAL --out $R/bundle/$name && md5sum $R/bundle/$name.zip")
q=$(sb -p "$PART_CPU" -c 8 --mem=64G -t 01:30:00 -J replay-$name --dependency=afterok:$e -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/live/replay.py --bundle $R/bundle/$name --n 40 --ace-rule train")
echo "$name: bundle $e | replay $q  (logs/bundle-${name}_$e.out, logs/replay-${name}_$q.out)"
