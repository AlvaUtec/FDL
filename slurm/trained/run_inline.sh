#!/bin/bash
# Run pipeline stages for one or more configs inside ONE job, one config after another, instead of ~35
# queued jobs per config: on a congested cluster one small job waits once (ORCD best practices: fewer,
# right-sized jobs; short walltimes backfill sooner; mit_preemptable for flexibility). Ridge only;
# stages: build (dataset), train, predict (baselines and ridge), evaluate.
# Idempotent (every stage rewrites its outputs), so --requeue after a preemption just starts over.
#
#   sbatch -p mit_preemptable --requeue -c 16 --mem=48G -t 01:00:00 -J x3-inline -o logs/%x_%j.out \
#     --wrap 'bash slurm/trained/run_inline.sh "train predict evaluate" configs/trained_x3_ca.yaml configs/trained_x3_chm.yaml'
# (mit_quicktest is "meant for testing" in the ORCD docs: use it only to try this script.)
set -eo pipefail
STAGES=${1:?stages, e.g. "train predict evaluate"}; shift
[ $# -gt 0 ] || { echo "give at least one config" >&2; exit 2; }
has() { [[ " $STAGES " == *" $1 "* ]]; }
# predictions to (re)make: ridge always; the baselines too when the dataset is (re)built
PRED_MODELS="ridge"; if has build; then PRED_MODELS="baselines ridge"; fi
for CFG in "$@"; do
    export CFG
    source slurm/trained/_env.sh
    t0=$(date +%s)
    if has build; then python scripts/trained/build_dataset.py --config "$CFG"; fi
    if has train; then python scripts/trained/train_ridge.py --config "$CFG"; fi
    if has predict; then
        NS=$(python -c "import yaml;print(yaml.safe_load(open('$CFG'))['predict']['n_shards'])")
        P=$(( ${SLURM_CPUS_PER_TASK:-4} / 2 )); P=$(( P < 1 ? 1 : P ))
        export OMP_NUM_THREADS=2
        for M in $PRED_MODELS; do
            seq 0 $((NS - 1)) | xargs -P "$P" -I{} python scripts/trained/predict.py --config "$CFG" --model "$M" --shard {}
        done
    fi
    if has evaluate; then python scripts/trained/evaluate.py --config "$CFG"; fi
    echo "[inline] $CFG: $STAGES done in $(( $(date +%s) - t0 )) s"
done
