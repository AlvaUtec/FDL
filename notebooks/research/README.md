# Research notebooks (FDL Benchlab Solar Wind 2026, team Prisma)

One notebook per stage of the project, in order. Each notebook states the question, the method and the
literature, shows the plots, gives the decision and its caveats, and ends with a **reproduction check**.
The check compares three sources for each headline number:
1. the value recomputed here from per-block files with `swp.eval.paired`;
2. the value the scripts logged (`comparisons.csv`, `x7*_summary.csv`, `s8_summary.csv`, ...);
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
| `R08_shadow_run` | Live shadow runs and the backtest comparison with persistence |
| `R09_decision_log` | Funnel of candidates and the final system |

**Rules.** The notebooks only load results and plot; they never train or predict. Shared helpers are in
`fdlnb.py`, which imports `swp.eval` from `src/` and the plotting style from `scripts/plots/x3_figures.py`.
Some numbers were only printed on screen by a script (for example `blend_runs.py --blocks`). Those are
quoted from the catalog through `x3_figures.SCREEN`, and the check says so.

**Run on Engaging.**
```
cd ~/FDL/notebooks/research && conda activate swp && SWP_RESULTS=~/orcd/pool/fdl/results jupyter nbconvert --to notebook --execute --inplace R0*.ipynb
```
They also run on a copy of the results: set `SWP_RESULTS` to the folder made from the tar of
`comparisons.csv`, `leaderboard.csv`, `trained/*/*/metrics`, `trained/*/*/attribution`, `ch_qc`, `km_unet`,
`nrt_parity`, `x7*`, `s8`, `shadow*`, `rtsw_probe/*/polls.csv` and `bundle/candidate_v3/*.json`.
The committed versions were executed on the results of 2 Nov 2026.
