#!/bin/bash
# Phase C, second chain (18 Nov ~17:30, after submit_phase_c.sh; claude/metrica_oficial_fdl.md section 7). Added before
# any C2 / C3 number was seen:
#   dino26   x3h_kmunet_dino_s8_r26_mix: the image Ridge + regime of the mix (trained to 2024-06, mixed loss) + DINO
#            features. dataset (built here) -> ridge -> predictions; regime (1 GPU) -> phase_c_check.py --only c2
#            --variants mix_dino26 --tag c2b (same rule C2 as the other image variants)
#   extra    phase_c_extra.py: recurrence blend and stacking with the official score (C4.5, informative, starts at once)
#   lag7     the C3 table repeated on 2025-07 -> (x7b_gaps.py --split holdout), informative; after the first chain's C3
#   decide   phase_c_decide.py again once the first chain has finished: it now also sees mix_dino26 (first in the order).
#            Only if the bundle it names differs from the first chain's, export + md5sum, then replay and parity recording.
# Needs logs/phase_c_jobs.txt of submit_phase_c.sh. Usage (repo root): bash slurm/trained/submit_phase_c2.sh
# Overrides: PART_CPU, PART_GPU, EXCLUDE, DINO26=0 (only the informative jobs)
set -euo pipefail
PART_CPU=${PART_CPU:-mit_normal,mit_preemptable}
PART_GPU=${PART_GPU:-mit_normal_gpu,mit_preemptable}
EXCLUDE=${EXCLUDE-node1804,node3006}
S=slurm/trained
R=${SWP_RESULTS:-$HOME/orcd/pool/fdl/results}
DATA=${SWP_DATA:-$HOME/orcd/pool/fdl/data}
mkdir -p logs
X=(--requeue --kill-on-invalid-dep=yes); [ -n "$EXCLUDE" ] && X+=(--exclude="$EXCLUDE")
sb() { sbatch --parsable --export=ALL "${X[@]}" "$@"; }
PY="source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python"
C=configs/trained_x3h_kmunet_dino_s8_r26_mix.yaml

[ -f logs/phase_c_jobs.txt ] || { echo "logs/phase_c_jobs.txt not found: run slurm/trained/submit_phase_c.sh first" >&2; exit 1; }
read -r c1 c2 x7 c4 dec rp pa < logs/phase_c_jobs.txt
[ -n "${pa:-}" ] || { echo "logs/phase_c_jobs.txt: expected 7 job ids" >&2; exit 1; }
for f in $C scripts/live/phase_c_extra.py scripts/live/phase_c_check.py scripts/live/phase_c_decide.py submission/tools/parity.py; do
  [ -f "$f" ] || { echo "missing $f (git pull?)" >&2; exit 1; }
done
[ -d "$DATA/dino_features" ] || { echo "missing $DATA/dino_features (DINO table of 9 Nov)" >&2; exit 1; }

ex=$(sb -p "$PART_CPU" -c 4 --mem=48G -t 00:45:00 -J c45-extra -o logs/%x_%j.out --wrap "$PY scripts/live/phase_c_extra.py")
x7r=$(sb -p "$PART_CPU" --dependency=afterany:$x7 -c 8 --mem=64G -t 01:00:00 -J c3-lag7-recent -o logs/%x_%j.out \
       --wrap "$PY scripts/live/x7b_gaps.py --systems cand_s8_mix,lag7_s8,lag7_s8_mix --ref-run v4h_s8 --ref-system cand_s8_mix --metric official --gaps 6,12,24 --pairs lag7_s8_mix:lag7_s8 --split holdout --out $R/x7_s8_official_lag7_recent")
echo "C4.5 extra $ex | C3 on 2025-07 -> $x7r  (logs/c45-extra_$ex.out, logs/c3-lag7-recent_$x7r.out)"
if [ "${DINO26:-1}" != 1 ]; then echo "DINO26=0: only the informative jobs"; exit 0; fi

export CFG=$C
d=$(sb -p "$PART_CPU" $S/00_build_dataset.sbatch)
r=$(sb -p "$PART_CPU" --dependency=afterok:$d $S/10_train_ridge.sbatch)
p=$(MODEL=ridge sb -p "$PART_CPU" --dependency=afterok:$r --array=0-15 $S/20_predict.sbatch)
g=$(sb -p "$PART_GPU" --dependency=afterok:$d --gres=gpu:1 -c 8 --mem=64G -t 03:00:00 -J swp-regime -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && python scripts/trained/train_regime.py --config $C")
c2b=$(sb -p "$PART_CPU" --dependency=afterany:$p:$g -c 4 --mem=48G -t 00:45:00 -J c2b-dino26 -o logs/%x_%j.out \
       --wrap "$PY scripts/live/phase_c_check.py --only c2 --variants mix_dino26 --tag c2b")
dec2=$(sb -p "$PART_CPU" --dependency=afterany:$c2b:$dec:$rp:$pa -c 4 --mem=48G -t 00:45:00 -J phase-c2-decide -o logs/%x_%j.out \
        --wrap "source $S/_env.sh && P=\$(cat $R/phase_c/bundle_name.txt 2>/dev/null || true) && python scripts/live/phase_c_decide.py && N=\$(cat $R/phase_c/bundle_name.txt) && if [ -n \"\$N\" ] && [ \"\$N\" != \"\$P\" ]; then python scripts/live/export_bundle.py \$(cat $R/phase_c/bundle_args.txt) && md5sum $R/bundle/\$N.zip && echo \$N > $R/phase_c/bundle2_name.txt; else : > $R/phase_c/bundle2_name.txt; echo \"second chain: same decision as the first chain ('\$P'): nothing new to export\"; fi")
rp2=$(sb -p "$PART_CPU" --dependency=afterok:$dec2 -c 8 --mem=48G -t 00:45:00 -J phase-c2-replay -o logs/%x_%j.out \
       --wrap "source $S/_env.sh && N=\$(cat $R/phase_c/bundle2_name.txt) && if [ -n \"\$N\" ]; then OPENBLAS_NUM_THREADS=1 python scripts/live/replay.py --bundle $R/bundle/\$N --n 40 --ace-rule train; else echo 'no new bundle: no replay'; fi")
pa2=$(sb -p "$PART_CPU" --dependency=afterok:$dec2 -c 8 --mem=32G -t 00:30:00 -J phase-c2-parity -o logs/%x_%j.out \
       --wrap "source $S/_env.sh && N=\$(cat $R/phase_c/bundle2_name.txt) && if [ -n \"\$N\" ]; then M=\${N#candidate_} && T0=\$(date -u -d @\$(( (\$(date -u +%s) - 7200) / 21600 * 21600 )) +%Y%m%dT%H0000Z) && PYTHONPATH=\$HOME/FDL/src OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SWP_TORCH_THREADS=8 python submission/tools/parity.py record --t0 \$T0 --bundle $R/bundle/\$N --rules-file submission/rules.json --dir $R/parity/\${M}_\$T0 && tar czf $R/parity/parity_\${M}_\$T0.tgz -C $R/parity \${M}_\$T0 && ls -l $R/parity/parity_\${M}_\$T0.tgz; else echo 'no new bundle: no parity recording'; fi")
echo "dino26: dataset $d | ridge $r | predict $p | regime $g | check $c2b | decide (+ export) $dec2 | replay $rp2 | parity $pa2"
echo "logs: logs/c2b-dino26_$c2b.out logs/phase-c2-decide_$dec2.out logs/phase-c2-replay_$rp2.out logs/phase-c2-parity_$pa2.out"
echo "$ex $x7r $d $r $p $g $c2b $dec2 $rp2 $pa2" > logs/phase_c2_jobs.txt
