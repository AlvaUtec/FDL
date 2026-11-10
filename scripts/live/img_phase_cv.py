#!/usr/bin/env python3
"""Phase-wise cross-validation of the image Ridge: kmunet (r25 recipe) vs kmunet + DINO.

Informative only (does not change the 10-Nov decision rule). Answers: "does DINO help the
image Ridge in every phase of the cycle, or only in the 2023-2025 period it was validated on?"

Folds: consecutive --fold-years windows inside [--start, --end] (default 2010-06 -> 2025-03,
everything the SDO-era image Ridge can be trained on; the live-like test 2025-07 -> is NOT used).
For fold k: test = fold k, val = fold k+1 (fold k-1 for the last), train = the rest minus a
--buffer-days gap on both sides of test and val. Same recipe as scripts/trained/train_ridge.py:
RidgeForecaster(cfg alphas), TIMSE loss weights (weights_for), alpha per lead chosen on val.
Both systems use identical rows (aligned on t0) and identical folds, so the comparison is paired.

Scoring: out-of-fold predictions at the Benchlab cadence (issue_hours_utc), 90-day blocks,
swp.eval.paired (DINO vs kmunet, and each vs persistence), per fold, per phase group and pooled.

--grid-test: instead of kmunet vs DINO, compares ONE config (configs[0]) with its own alpha grid
vs the grid extended upward (--extra-alphas), same folds and rows (is the Ridge under-regularized?).

--check first refits each config with its ORIGINAL splits and compares with the saved
models/ridge/model.joblib on the test rows (recipe sanity check; expect max |diff| ~1e-3 km/s).

Outputs -> $SWP_RESULTS/img_phase_cv/: folds.csv, blocks.csv, paired.csv, oof_preds.npz
"""
import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "trained"))

from _common import Timer, load_all, load_cfg, split_idx, sub, weights_for  # noqa: E402

from swp.eval.paired import block_table, paired, verdict  # noqa: E402
from swp.models.ridge import RidgeForecaster  # noqa: E402
from swp.runs import RESULTS  # noqa: E402

# Phase labels fixed a priori from the cycle dates (C24 max 2014-04, minimum 2019-12, C25 max ~2024-10),
# keyed by fold start year. "declive" is the closest analog of the live period (2025-07 ->, declining).
PHASE = {2010: "subida C24", 2012: "maximo C24", 2014: "maximo-declive C24", 2016: "declive C24",
         2018: "minimo 24/25", 2020: "subida C25", 2022: "subida-maximo C25", 2024: "maximo C25"}
GROUPS = {"activo": {2012, 2014, 2022, 2024}, "calmo": {2016, 2018}, "declive": {2014, 2016},
          "subida": {2010, 2020}}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--configs", nargs=2, default=[str(ROOT / "configs/trained_x3h_kmunet_s8_r25.yaml"),
                                               str(ROOT / "configs/trained_x3h_kmunet_dino_s8_r25.yaml")])
ap.add_argument("--names", nargs=2, default=["kmunet", "dino"])
ap.add_argument("--start", default="2010-06-01")
ap.add_argument("--end", default="2025-03-31")
ap.add_argument("--fold-years", type=int, default=2)
ap.add_argument("--buffer-days", type=int, default=30)
ap.add_argument("--check", action="store_true")
ap.add_argument("--grid-test", action="store_true")
ap.add_argument("--extra-alphas", type=float, nargs="+", default=[3e5, 1e6, 3e6, 1e7])
ap.add_argument("--out", default=str(RESULTS / "img_phase_cv"))
a = ap.parse_args()
n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- load + align on t0
runs = []
if a.grid_test:
    cfg = load_cfg(a.configs[0])
    ds, meta, wfn = load_all(cfg)
    base_grid = list(cfg["models"]["ridge"]["alphas"])
    a.names = ["grid", "grid_ext"]
    for name, grid in zip(a.names, [base_grid, sorted(set(base_grid) | set(a.extra_alphas))]):
        runs.append({"name": name, "cfg": cfg, "ds": ds, "meta": meta, "wfn": wfn, "alphas": grid})
        print(f"{name}: alphas {grid} ({cfg['run_name']})", flush=True)
    out = out.parent / (out.name + "_grid_" + cfg["run_name"])
    out.mkdir(parents=True, exist_ok=True)
else:
    for name, path in zip(a.names, a.configs):
        cfg = load_cfg(path)
        ds, meta, wfn = load_all(cfg)
        runs.append({"name": name, "cfg": cfg, "ds": ds, "meta": meta, "wfn": wfn,
                     "alphas": cfg["models"]["ridge"]["alphas"]})
for r in runs:
    print(f"{r['name']}: N={len(r['ds']['t0'])} F={r['ds']['X_tab'].shape[1]} ({r['cfg']['run_name']})", flush=True)

t_common = np.intersect1d(runs[0]["ds"]["t0"], runs[1]["ds"]["t0"])
for r in runs:
    t = np.asarray(r["ds"]["t0"])
    r["ix"] = np.searchsorted(t, t_common)
    assert np.array_equal(t[r["ix"]], t_common), "t0 not sorted/unique"
Y0 = np.asarray(runs[0]["ds"]["Y"])[runs[0]["ix"]]
b0 = np.asarray(runs[0]["ds"]["base"])[runs[0]["ix"]]
for r in runs[1:]:
    Yr = np.asarray(r["ds"]["Y"])[r["ix"]]
    br = np.asarray(r["ds"]["base"])[r["ix"]]
    assert np.allclose(Y0, Yr, equal_nan=True) and np.allclose(b0, br, equal_nan=True), "Y/base differ"
for r in runs:
    r["X"] = np.asarray(r["ds"]["X_tab"])[r["ix"]]
T = pd.DatetimeIndex(pd.to_datetime(t_common, utc=True))
print(f"aligned rows: {len(T)}  ({T[0]} -> {T[-1]})", flush=True)


def fit(r, tr, va):
    m = RidgeForecaster(r["alphas"], n_jobs=n_jobs)
    w = lambda i: weights_for(Y0[i], r["cfg"], r["wfn"])  # noqa: E731
    return m.fit(r["X"][tr], Y0[tr], b0[tr], w(tr), r["X"][va], Y0[va], b0[va], w(va))


# ---------------------------------------------------------------- recipe check
if a.check:
    for r in (runs[:1] if a.grid_test else runs):
        ds = r["ds"]
        tr, va, te = (split_idx(ds, s) for s in ("train", "val", "test"))
        X, Y, base = ds["X_tab"], ds["Y"], ds["base"]
        cfg, wfn = r["cfg"], r["wfn"]
        with Timer(f"check {r['name']}: refit original splits ({len(tr)} train / {len(va)} val)"):
            m = RidgeForecaster(cfg["models"]["ridge"]["alphas"], n_jobs=n_jobs).fit(
                np.asarray(X[tr]), np.asarray(Y[tr]), np.asarray(base[tr]), weights_for(np.asarray(Y[tr]), cfg, wfn),
                np.asarray(X[va]), np.asarray(Y[va]), np.asarray(base[va]), weights_for(np.asarray(Y[va]), cfg, wfn))
        saved = joblib.load(sub(cfg, "models", "ridge") / "model.joblib")
        Xt, bt = np.asarray(X[te]), np.asarray(base[te])
        d = np.abs(m.predict(Xt, bt) - saved.predict(Xt, bt))
        same_alpha = float(np.mean(m.alpha_ == saved.alpha_))
        print(f"[check] {r['name']}: test rows {len(te)}  max|diff| {np.nanmax(d):.2e} km/s  "
              f"mean|diff| {np.nanmean(d):.2e}  same alpha {same_alpha:.0%} of leads", flush=True)

# ---------------------------------------------------------------- folds
lo, hi = pd.Timestamp(a.start, tz="UTC"), pd.Timestamp(a.end, tz="UTC") + pd.Timedelta(hours=23)
edges = list(pd.date_range(lo, hi, freq=pd.DateOffset(years=a.fold_years)))
if edges[-1] < hi:
    edges.append(hi)
folds = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
win = (T >= lo) & (T <= hi)
fold_of = np.full(len(T), -1)
for k, (f0, f1) in enumerate(folds):
    fold_of[(T >= f0) & (T < f1) & win] = k
buf = pd.Timedelta(days=a.buffer_days)


def near(k):
    f0, f1 = folds[k]
    return (T >= f0 - buf) & (T < f1 + buf)


oof = {r["name"]: np.full(Y0.shape, np.nan, np.float32) for r in runs}
frows = []
for k, (f0, f1) in enumerate(folds):
    v = k + 1 if k + 1 < len(folds) else k - 1
    te = np.flatnonzero(fold_of == k)
    va = np.flatnonzero(fold_of == v)
    tr = np.flatnonzero(win & ~near(k) & ~near(v))
    info = {"fold": k, "start": f0.date(), "end": f1.date(), "phase": PHASE.get(f0.year, "?"),
            "val_fold": v, "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
    for r in runs:
        with Timer(f"fold {k} {f0.date()}->{f1.date()} {r['name']} ({len(tr)}/{len(va)}/{len(te)})"):
            m = fit(r, tr, va)
        oof[r["name"]][te] = m.predict(r["X"][te], b0[te])
        al, cnt = np.unique(m.alpha_, return_counts=True)
        info[f"alpha_{r['name']}"] = " ".join(f"{x:g}x{c}" for x, c in zip(al, cnt))
    frows.append(info)
    print(info, flush=True)
pd.DataFrame(frows).to_csv(out / "folds.csv", index=False)
np.savez_compressed(out / "oof_preds.npz", t0=t_common, Y=Y0, base=b0, fold=fold_of,
                    **{n: p for n, p in oof.items()})

# ---------------------------------------------------------------- scoring
ev = runs[0]["cfg"].get("evaluate", {})
hours = ev.get("issue_hours_utc", [0, 6, 12, 18])
bd = ev.get("block_days", 90)
rows = (fold_of >= 0) & np.isin(T.hour, hours) & (T.minute == 0)
preds = {**oof, "persistence": np.repeat(b0[:, None], Y0.shape[1], axis=1)}
tab = block_table(Y0, preds, t_common, rows=rows, block_days=bd)
mid = pd.to_datetime(tab["block_start"]) + pd.Timedelta(days=bd / 2)
tab["fold"] = pd.DatetimeIndex([f[0] for f in folds[1:]]).searchsorted(pd.DatetimeIndex(mid), side="right")
tab["fold_start_year"] = [folds[f][0].year for f in tab["fold"]]
tab["phase"] = [PHASE.get(y, "?") for y in tab["fold_start_year"]]
tab.to_csv(out / "blocks.csv", index=False)

cand, ref = a.names[1], a.names[0]
scopes = [("pooled", tab)]
scopes += [(f"fold{k} {folds[k][0].date()} {PHASE.get(folds[k][0].year, '?')}", tab[tab.fold == k])
           for k in range(len(folds))]
scopes += [(f"group {g}", tab[tab.fold_start_year.isin(ys)]) for g, ys in GROUPS.items()]
res = []
for scope, t in scopes:
    for c, rf in [(cand, ref), (cand, "persistence"), (ref, "persistence")]:
        for metric in ("TIMSE", "RMSE"):
            p = paired(t, c, rf, metric=metric)
            p.update(scope=scope, verdict=verdict(p))
            res.append(p)
res = pd.DataFrame(res)
res.to_csv(out / "paired.csv", index=False)

pd.set_option("display.width", 200)
show = res[(res.cand == cand) & (res.ref == ref)]
for metric in ("TIMSE", "RMSE"):
    s = show[show.metric == metric]
    print(f"\n=== {cand} vs {ref} ({metric}; negative = {cand} better) ===")
    print(s[["scope", "n_blocks", f"{metric}_cand", f"{metric}_ref", "mean_rel", "ci_lo", "ci_hi",
             "frac_blocks_better", "sign_test_p", "verdict"]].round(4).to_string(index=False))
s = res[(res.ref == "persistence") & (res.metric == "TIMSE") & (res.scope == "pooled")]
print("\nvs persistence (pooled TIMSE):")
print(s[["cand", "n_blocks", "mean_rel", "ci_lo", "ci_hi", "frac_blocks_better"]].round(4).to_string(index=False))
print("\nsaved ->", out)
