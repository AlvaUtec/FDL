#!/bin/bash
# Run pipeline stages for one or more configs inside ONE job, one config after another, instead of ~35
# queued jobs per config: on a congested cluster one small job waits once (ORCD best practices: fewer,
# right-sized jobs; short walltimes backfill sooner; mit_preemptable for flexibility).
# Stages: build (dataset), train, predict (baselines when the dataset is rebuilt + every model), evaluate.
# MODELS (default "ridge") picks the families: ridge (CPU), xgb, nn and attn (GPU when the job has one;
# all 72 leads of XGBoost and every NN / attention seed run one after another in this job; attn predicts
# both "attn1" (stage 1, in-situ only) and "attn" (stage 2, with images)).
# RESUME=1 skips XGBoost leads / NN seeds that already finished (use it with --requeue on
# mit_preemptable, so a preempted job continues instead of starting over). Everything else is
# idempotent (every stage rewrites its outputs).
#
#   CPU, Ridge:
#   sbatch -p mit_normal,mit_preemptable --requeue -c 16 --mem=48G -t 01:00:00 -J x3-inline -o logs/%x_%j.out \
#     --wrap 'bash slurm/trained/run_inline.sh "build train predict evaluate" configs/trained_x3_ca.yaml'
#   GPU, XGBoost + NN on an existing dataset (Exp X3b):
#   sbatch -p mit_normal_gpu,mit_preemptable --requeue --gres=gpu:1 -c 8 --mem=64G -t 06:00:00 -J x3b \
#     -o logs/%x_%j.out --export=ALL,MODELS="xgb nn",RESUME=1 \
#     --wrap 'bash slurm/trained/run_inline.sh "train predict evaluate" configs/trained_x3d_kmunet_cmt.yaml'
# (mit_quicktest is "meant for testing" in the ORCD docs: use it only to try this script.)
set -eo pipefail
STAGES=${1:?stages, e.g. "train predict evaluate"}; shift
[ $# -gt 0 ] || { echo "give at least one config" >&2; exit 2; }
MODELS=${MODELS:-ridge}
RESUME=${RESUME:-0}
export RESUME
has() { [[ " $STAGES " == *" $1 "* ]]; }

todo_xgb_leads() {   # comma-separated leads still to train (all of them unless RESUME=1)
    python - "$1" <<'PY'
import os, sys
sys.path.insert(0, "src")
from swp.runs import load_cfg, run_dir
cfg = load_cfg(sys.argv[1])
d = run_dir(cfg) / "models" / "xgb"
resume = os.environ.get("RESUME", "0") == "1"
done = lambda k: resume and (d / f"lead_{k:02d}.json").exists() and (d / f"log_lead_{k:02d}.json").exists()
print(",".join(str(k) for k in range(1, cfg["dataset"]["horizon_h"] + 1) if not done(k)))
PY
}

todo_nn_seeds() {    # seeds still to train; history_seed<k>.json is written when a seed finishes
    python - "$1" <<'PY'
import os, sys
sys.path.insert(0, "src")
from swp.runs import load_cfg, run_dir
cfg = load_cfg(sys.argv[1])
d = run_dir(cfg) / "models" / "nn"
resume = os.environ.get("RESUME", "0") == "1"
print(" ".join(str(s) for s in cfg["models"]["nn"]["seeds"] if not (resume and (d / f"history_seed{s}.json").exists())))
PY
}

todo_attn_seeds() {  # X5c seeds still to train; history_attn_seed<k>.json is written when both stages finish
    python - "$1" <<'PY'
import os, sys
sys.path.insert(0, "src")
from swp.runs import load_cfg, run_dir
cfg = load_cfg(sys.argv[1])
d = run_dir(cfg) / "models" / "attn"
resume = os.environ.get("RESUME", "0") == "1"
print(" ".join(str(s) for s in cfg["models"]["attn"]["seeds"] if not (resume and (d / f"history_attn_seed{s}.json").exists())))
PY
}

for CFG in "$@"; do
    export CFG
    source slurm/trained/_env.sh
    t0=$(date +%s)
    PRED_MODELS="${MODELS/attn/attn1 attn}"; if has build; then PRED_MODELS="baselines $PRED_MODELS"; fi
    if has build; then python scripts/trained/build_dataset.py --config "$CFG"; fi
    if has train; then
        for M in $MODELS; do
            case $M in
                ridge) python scripts/trained/train_ridge.py --config "$CFG" ;;
                xgb)   L=$(todo_xgb_leads "$CFG")
                       if [ -n "$L" ]; then python scripts/trained/train_xgb.py --config "$CFG" --leads "$L"
                       else echo "[inline] xgb: all leads already trained (RESUME=1)"; fi ;;
                nn)    for s in $(todo_nn_seeds "$CFG"); do python scripts/trained/train_nn.py --config "$CFG" --seed "$s"; done ;;
                attn)  for s in $(todo_attn_seeds "$CFG"); do python scripts/trained/train_attn.py --config "$CFG" --seed "$s"; done ;;
                *)     echo "unknown model $M" >&2; exit 2 ;;
            esac
        done
    fi
    if has predict; then
        NS=$(python -c "import yaml;print(yaml.safe_load(open('$CFG'))['predict']['n_shards'])")
        P=$(( ${SLURM_CPUS_PER_TASK:-4} / 2 )); P=$(( P < 1 ? 1 : P ))
        export OMP_NUM_THREADS=2
        for M in $PRED_MODELS; do
            PM=$P; case $M in nn|attn|attn1) PM=1 ;; esac   # one GPU: network shards one at a time
            seq 0 $((NS - 1)) | xargs -P "$PM" -I{} python scripts/trained/predict.py --config "$CFG" --model "$M" --shard {}
        done
    fi
    if has evaluate; then python scripts/trained/evaluate.py --config "$CFG"; fi
    echo "[inline] $CFG: $STAGES ($MODELS) done in $(( $(date +%s) - t0 )) s"
done
