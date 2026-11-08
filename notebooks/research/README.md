# Research notebooks (FDL Benchlab Solar Wind 2026, team Prisma)

One notebook per stage of the project, in order. Each notebook states the question, the method and the
literature, shows the plots, gives the decision and its caveats, and ends with a **reproduction check**.
The check compares three sources for each headline number:
1. the value recomputed here from per-block files with `swp.eval.paired`;
2. the value the scripts logged (`comparisons.csv`, `x7*_summary.csv`, `s8_summary.csv`, the check CSVs, Slurm logs);
3. the value in the experiment catalog.

| Notebook | Question |
|---|---|
| `R00_overview` | The task, TIMSE, splits and the paired comparison |
| `R01_insitu` | Baselines, the loss, Surya, v4 (ACE only) |
| `R02_coronal_holes` | Coronal-hole detectors and the U-Net (kmunet) |
| `R03_images_x3` | Do images improve the forecast, and where? (X3, X3d, X3b) |
| `R04_what_learned` | Attribution, factor k, cycle phase, the transformer X5c |
| `R05_blend_holdout` | Blend with v4, the holdout, diagnosis, X9 |
| `R06_refinements` | Idea C, no-HMI, calibration, compression, regime, OMNI, X3i, stacking |
| `R07_live_operations` | ACE latency, NRT parity, X7 costs, rtsw fill, status ≤ 8, gap backups, bundle |
| `R08_shadow_run` | The first live shadow sessions (27 Oct – 4 Nov) against ACE |
| `R09_decision_log` | Ladder, funnel, timeline of decisions, the system, open items |
| `R10_rtsw_fill` | C2: the rebuilt last hour vs the official one; X7d / X7d-2; the fill is switched off |
| `R11_competitiveness` | TIMSE vs persistence and recurrence, MAE by situation, s8 on the recent period |
| `R12_last_improvements` | Slow regime, refit r25, combinations, option B (OMNI s8), the average A + B |
| `R13_live_tracking` | Running record of every shadow session, image downloads, replays, bundles (re-run it) |

**Rules.** The notebooks only load results and plot; they never train or predict. Shared helpers are in
`fdlnb.py`, which imports `swp.eval` from `src/` and the plotting style from `scripts/plots/x3_figures.py`.
Some numbers were only printed on screen by a script (for example `blend_runs.py --blocks`, `vs_persistence.py`,
`refit_check.py`). Those are read from the Slurm logs in `~/FDL/logs/` when they exist, or quoted from the
catalog, and the check says which.

**Run on Engaging.**
```
cd ~/FDL/notebooks/research && conda activate swp && SWP_RESULTS=~/orcd/pool/fdl/results jupyter nbconvert --to notebook --execute --inplace R*.ipynb
```
Before re-running R13, re-score the shadow sessions (command at the top of R13).

They also run on a copy of the results: set `SWP_RESULTS` to the folder made from the tars of
`comparisons.csv`, `leaderboard.csv`, `trained/*/*/metrics`, `trained/*/*/attribution`, `ch_qc`, `km_unet`,
`nrt_parity`, `x7*`, `s8*`, `slow_regime`, `refit_r25`, `combo_check`, `omni_s8`, `avg_check`, `shadow*`,
`rtsw_probe/*/polls.csv`, `rtsw_probe/c2`, `bundle/*/*.json`, plus a `logs/` folder with the Slurm logs
(the notebooks look in `~/FDL/logs` first, then in `<results>/logs`).
The committed versions were executed on the results of 8 Nov 2026, 12 UTC.
