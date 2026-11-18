#!/bin/bash
# Phase C (18 Nov, claude/metrica_oficial_fdl.md section 7): one more round on top of the adopted mixed-loss system,
# end to end and unattended. Rules are the ones fixed in section 7 before running; phase_c_decide.py applies them.
#
#   C1  phase_c_check.py --only c1          baselines with the official score (CPU, starts at once, informative)
#   C2  x3h_kmunet_dino_s8_r25_mix          ridge -> predictions; regime (1 GPU)   -> phase_c_check.py --only c2
#   C3  v4h_lag7_s8_mix                     ridge / xgb (GPU x8) / nn (GPU x5) -> predictions
#       x3h_kmunet_lag7_s8_mix              ridge -> predictions; regime (1 GPU)   -> x7b_gaps.py --metric official
#   C4  x3h_kmunet_s8_r25_mix               ridge -> predictions; regime (1 GPU)   (third variant of the C2 check)
#       v4h_s8_mix25 (MIX25=0 to skip)      ensemble with loss_mix 0.25            -> phase_c_check.py --only c4
#   decide   phase_c_decide.py (rules C2 / C3) and, ONLY if something passes, export_bundle.py + md5sum
#   replay   40 test issue times through the live code (expected 39/40 ~ 0)        only if a bundle was exported
#   parity   submission/tools/parity.py record at the last 6-hourly cycle + .tgz   only if a bundle was exported
#
# Trainings reuse submit_mix.sh (RUNS=...): datasets linked, not rebuilt. Every job goes to two partitions (whichever
# starts first) with --requeue and short limits. The checks start "afterany" of their trainings: a failed training
# shows up as a SKIPPED / missing variant, which never passes a rule (--kill-on-invalid-dep=yes cancels the jobs that
# waited for a failed one, so the chain goes on instead of staying pending).
# Usage (repo root):  bash slurm/trained/submit_phase_c.sh        Overrides: PART_CPU, PART_GPU, EXCLUDE, MIX25=0
set -euo pipefail
export PART_CPU=${PART_CPU:-mit_normal,mit_preemptable}
export PART_GPU=${PART_GPU:-mit_normal_gpu,mit_preemptable}
export EXCLUDE=${EXCLUDE-node1804,node3006}
export REQUEUE_CPU=1
S=slurm/trained
R=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
mkdir -p logs
X=(--requeue --kill-on-invalid-dep=yes); [ -n "$EXCLUDE" ] && X+=(--exclude="$EXCLUDE")
sb()    { sbatch --parsable --export=ALL "${X[@]}" "$@"; }
train() { RUNS="$1" bash $S/submit_mix.sh "${2:-mix}" | awk '/^DEPS/{print $2}'; }   # $1 = RUNS, $2 = suffix -> job ids a:b:c
PY="source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python"

# everything the checks read must exist before anything is submitted
for f in x7_s8_official/x7b_weights.json omni_s8_official/weights.json x7_s8/x7b_weights.json omni_s8/weights.json; do
  [ -f "$R/$f" ] || { echo "missing $R/$f (phase B must have run)" >&2; exit 1; }
done
for f in scripts/live/phase_c_check.py scripts/live/phase_c_decide.py submission/tools/parity.py submission/rules.json; do
  [ -f "$f" ] || { echo "missing $f (git pull?)" >&2; exit 1; }
done

c1=$(sb -p "$PART_CPU" -c 4 --mem=32G -t 00:30:00 -J c1-baselines -o logs/%x_%j.out \
      --wrap "$PY scripts/live/phase_c_check.py --only c1")
d2=$(train "img:x3h_kmunet_dino_s8_r25")
d3=$(train "ens:ace_rtsw:v4h_lag7_s8 img:x3h_kmunet_lag7_s8")
d4=$(train "img:x3h_kmunet_s8_r25")
d5=""; if [ "${MIX25:-1}" = 1 ]; then d5=$(train "ens:ace_rtsw:v4h_s8" mix25); fi
for d in "$d2" "$d3" "$d4"; do [ -n "$d" ] || { echo "a training group returned no job ids" >&2; exit 1; }; done

c2=$(sb -p "$PART_CPU" --dependency=afterany:$d2:$d4 -c 4 --mem=48G -t 00:45:00 -J c2-image -o logs/%x_%j.out \
      --wrap "$PY scripts/live/phase_c_check.py --only c2")
x7=$(sb -p "$PART_CPU" --dependency=afterany:$d3 -c 8 --mem=64G -t 01:00:00 -J c3-lag7 -o logs/%x_%j.out \
      --wrap "$PY scripts/live/x7b_gaps.py --systems cand_s8_mix,lag7_s8,lag7_s8_mix --ref-run v4h_s8 --ref-system cand_s8_mix --metric official --gaps 6,12,24 --pairs lag7_s8_mix:lag7_s8 --out $R/x7_s8_official_lag7")
D4=(); [ -n "$d5" ] && D4=(--dependency=afterany:$d5)
c4=$(sb -p "$PART_CPU" ${D4[@]+"${D4[@]}"} -c 4 --mem=48G -t 00:45:00 -J c4-combine -o logs/%x_%j.out \
      --wrap "$PY scripts/live/phase_c_check.py --only c4")
dec=$(sb -p "$PART_CPU" --dependency=afterany:$c2:$x7 -c 4 --mem=48G -t 00:45:00 -J phase-c-decide -o logs/%x_%j.out \
      --wrap "source $S/_env.sh && python scripts/live/phase_c_decide.py && N=\$(cat $R/phase_c/bundle_name.txt) && if [ -n \"\$N\" ]; then python scripts/live/export_bundle.py \$(cat $R/phase_c/bundle_args.txt) && md5sum $R/bundle/\$N.zip; else echo 'no new bundle: nothing to export'; fi")
rp=$(sb -p "$PART_CPU" --dependency=afterok:$dec -c 8 --mem=48G -t 00:45:00 -J phase-c-replay -o logs/%x_%j.out \
      --wrap "source $S/_env.sh && N=\$(cat $R/phase_c/bundle_name.txt) && if [ -n \"\$N\" ]; then OPENBLAS_NUM_THREADS=1 python scripts/live/replay.py --bundle $R/bundle/\$N --n 40 --ace-rule train; else echo 'no new bundle: no replay'; fi")
pa=$(sb -p "$PART_CPU" --dependency=afterok:$dec -c 8 --mem=32G -t 00:30:00 -J phase-c-parity -o logs/%x_%j.out \
      --wrap "source $S/_env.sh && N=\$(cat $R/phase_c/bundle_name.txt) && if [ -n \"\$N\" ]; then M=\${N#candidate_} && T0=\$(date -u -d @\$(( (\$(date -u +%s) - 7200) / 21600 * 21600 )) +%Y%m%dT%H0000Z) && PYTHONPATH=\$HOME/FDL/src OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SWP_TORCH_THREADS=8 python submission/tools/parity.py record --t0 \$T0 --bundle $R/bundle/\$N --rules-file submission/rules.json --dir $R/parity/\${M}_\$T0 && tar czf $R/parity/parity_\${M}_\$T0.tgz -C $R/parity \${M}_\$T0 && ls -l $R/parity/parity_\${M}_\$T0.tgz; else echo 'no new bundle: no parity recording'; fi")

echo "C1 baselines $c1 | C2 image check $c2 | C3 lag7 gaps $x7 | C4 combine $c4 | decide (+ export) $dec | replay $rp | parity $pa"
echo "trainings: dino $d2 | lag7 $d3 | r25 $d4 | mix25 ${d5:--}"
echo "logs: logs/c1-baselines_$c1.out logs/c2-image_$c2.out logs/c3-lag7_$x7.out logs/c4-combine_$c4.out logs/phase-c-decide_$dec.out logs/phase-c-replay_$rp.out logs/phase-c-parity_$pa.out"
echo "$c1 $c2 $x7 $c4 $dec $rp $pa" > logs/phase_c_jobs.txt
