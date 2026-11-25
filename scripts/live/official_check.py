#!/usr/bin/env python3
"""Official Benchlab score (13 Nov) and a linear calibration for it (16 Nov). Stored predictions only, CPU.

The ranking metric is not TIMSE: for each lead, sqrt(RMSE * weighted RMSE), averaged over the 72 leads
(swp.eval.metrics.official_score). Our models were trained for TIMSE and carry an upward bias (~+43 km/s) that
helps the weighted part and hurts the plain RMSE, which now weighs half. Scored here on 90-day blocks (each one
like a 3-month competition window).

1. Every candidate on 2025-07 onwards (A, B, avg, avg_r25, avg_r26 = ACTIVE, avg_dino) and on test (A, B, avg):
   score, RMSE, weighted RMSE and bias, for w = TIMSE weights (main), v and v^2 (sensitivity).
2. Calibration y' = y + a + (b - 1)(y - 400) per lead band (1-24, 25-48, 49-72 h), fitted on VALIDATION 2017-04 ->
   2020 on the avg system (A + B with the 2010-2016 image Ridge: nothing there was trained on validation), main
   weight, status <= 8 targets. The same a, b are then applied to the active system (avg_r26).
3. Checks: (i) the method on test 2021-04 -> 2025-03 (avg + calib vs avg); (ii) the active system on 2025-07 ->
   (avg_r26 + calib vs avg_r26), with y8 and y0 targets and the three weights.
   Sensitivity only (not for the decision): a, b refitted on r26's own validation (2024-10 -> 2025-03).

Rule fixed before running: the calibration goes into the submission (rules.json "calib") only if
  (a) test, avg, y8, TIMSE weight: mean change < 0, bootstrap CI upper bound < 0 and >= 60 % of blocks better;
  (b) 2025-07 ->, avg_r26, y8, TIMSE weight: mean change < 0 and >= 4/6 blocks better;
  (c) 2025-07 ->, avg_r26: not worse than +0.2 % with y0 (TIMSE weight) nor with the v and v^2 weights (y8).

B0 (18 Nov, --only b0, or after the above with --only all): which training loss scores best with the official
metric? The October in-situ runs trained with pure TIMSE weights (v1, v4_insitu), a mix (v3_mix50, v3_mix25:
weight = (1 - loss_mix) + loss_mix * w_TIMSE) and plain MSE (v3_mse, v1_mse), Ridge / XGBoost / NN / ensemble, on
the issue times all of them have in 2021-04 -> 2025-03 (test of v4; none was trained or validated there), status-0
targets (what those runs were trained on). Informative: it says which loss_mix the retraining (B1) should use.

    OPENBLAS_NUM_THREADS=1 python scripts/live/official_check.py [--only all|a|b0]
Output: $SWP_RESULTS/official_check/{candidates.csv, blocks.csv, checks.csv, calib.json, b0_losses.csv, b0_blocks.csv}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from avg_deep import targets  # noqa: E402
from final_compare import systems  # noqa: E402
from x7_stress import load_preds  # noqa: E402

from swp.eval.metrics import OFFICIAL_WEIGHT, block_index, official_blocks, official_weights  # noqa: E402
from swp.features import dataset as D  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

H = 72
ACTIVE = "avg_r26"
WEIGHTS = ("pct", "timse", "v", "v2")       # M1 (25 Nov): pct = the published scorer; the rest as on 13-19 Nov
# Headline of every rule (M3, 25 Nov): status-0 targets and the published scorer. The robustness rows of the rules
# ("not worse than +0.2 % with ...") become the other target and the old weight. SWP_OFFICIAL_WEIGHT=timse gives
# back the rows of 13-19 Nov (y8 + timse; robustness y0, v, v2).
HEAD_W = OFFICIAL_WEIGHT
HEAD_T = "y0" if HEAD_W == "pct" else "y8"
ALT = (("y8", "pct"), ("y0", "timse")) if HEAD_W == "pct" else (("y0", "timse"), ("y8", "v"), ("y8", "v2"))
ALT_LABEL = " / ".join(f"{t} {w}" for t, w in ALT)
CENTER = 400.0
GRID_A = np.arange(-80.0, 30.01, 1.0)
GRID_B = np.round(np.arange(0.50, 1.301, 0.01), 2)


def block_stats(Y, P, t0, weight, block_days=90, min_coverage=0.5):
    """Per (block, lead) means needed to score y + a + beta (y - c) in closed form:
    plain and weighted means of d, q, d^2, q^2, d q (d = P - Y, q = P - c) and of the weight."""
    b = block_index(t0, block_days)
    ids, counts = np.unique(b, return_counts=True)
    keep = ids[counts >= min_coverage * counts.max()]
    S = np.full((2, 6, len(keep), H), np.nan)          # [plain|weighted, (1, d, q, d2, q2, dq)]
    for j, i in enumerate(keep):
        m = b == i
        for k in range(H):
            y, p = Y[m, k], P[m, k]
            f = np.isfinite(y) & np.isfinite(p)
            if not f.any():
                continue
            y, p = y[f], p[f]
            d, q = p - y, p - CENTER
            for s, wt in ((0, np.ones_like(y)), (1, official_weights(y, weight))):
                S[s, :, j, k] = [wt.mean(), (wt * d).mean(), (wt * q).mean(), (wt * d * d).mean(),
                                 (wt * q * q).mean(), (wt * d * q).mean()]
    return S


def scores_grid(S, a, beta):
    """Score per (a, beta, block, lead) for the stats S; a, beta broadcastable."""
    def e2(s):
        w, d, q, d2, q2, dq = (S[s, i] for i in range(6))
        return d2 + a * a * w + beta * beta * q2 + 2 * a * d + 2 * beta * dq + 2 * a * beta * q
    return np.sqrt(np.sqrt(np.maximum(e2(0), 0)) * np.sqrt(np.maximum(e2(1), 0)))


def fit_calib(S, bands=BL.BANDS):
    A = GRID_A[:, None, None, None]
    Bt = (GRID_B - 1.0)[None, :, None, None]
    out = {"a": [], "b": [], "center": CENTER}
    for lo, hi in bands:
        sub = S[:, :, :, lo - 1:hi]
        obj = np.nanmean(scores_grid(sub, A, Bt), axis=(2, 3))     # mean over blocks and leads
        ia, ib = np.unravel_index(np.nanargmin(obj), obj.shape)
        out["a"].append(float(GRID_A[ia]))
        out["b"].append(float(GRID_B[ib]))
    return out


def paired(sa, sb, n_boot=5000, seed=0):
    """Mean relative change per block of a vs b (%), bootstrap CI over blocks, blocks better."""
    rel = (sa / sb - 1.0).dropna()
    rng = np.random.default_rng(seed)
    boots = rng.choice(rel.to_numpy(), (n_boot, len(rel))).mean(1)
    return {"mean_%": 100 * rel.mean(), "lo_%": 100 * np.percentile(boots, 2.5), "hi_%": 100 * np.percentile(boots, 97.5),
            "better": f"{int((rel < 0).sum())}/{len(rel)}", "frac_better": float((rel < 0).mean())}


# B0: run -> (config file, loss). Pure-TIMSE runs first: the first one found is the reference of the paired rows.
B0_RUNS = {"v4_insitu": ("trained_v4_insitu.yaml", "timse (unique thresholds, 90-d blocks)"),
           "v3_timse": ("trained_v3_timse.yaml", "timse"),
           "v1": ("trained_baselines.yaml", "timse (first hypothesis, default hyperparameters)"),
           "v3_mix50": ("trained_v3_mix50.yaml", "mix 0.50"),
           "v3_mix25": ("trained_v3_mix25.yaml", "mix 0.25"),
           "v3_mse": ("trained_v3_mse.yaml", "mse"),
           "v1_mse": ("trained_baselines_mse.yaml", "mse (default hyperparameters)")}
B0_MODELS = ("ridge", "xgb", "nn", "ensemble")
B0_PERIOD = ("2021-04-01", "2025-03-31 23:00")


def b0_table(Y, P, T, ref_of):
    """P: {(run, model): (N, H)}; scored on the pairs every prediction has. ref_of(run, model) -> key or None.
    Returns (summary rows, per-block frame)."""
    Y = np.array(Y, float)
    ok = np.isfinite(Y)
    for p in P.values():
        ok &= np.isfinite(p)
    Y[~ok] = np.nan
    tabs = {(k, w): official_blocks(Y, p, T, weight=w) for k, p in P.items() for w in WEIGHTS}
    rows, blocks = [], []
    for (run, model), p in P.items():
        t = tabs[((run, model), "timse")]
        row = {"run": run, "model": model, "score": t.score.mean(), "rmse": t.rmse.mean(), "wrmse": t.wrmse.mean(),
               "bias_kms": float(np.nanmean(np.where(ok, p - Y, np.nan))),
               "score_v": tabs[((run, model), "v")].score.mean(), "score_v2": tabs[((run, model), "v2")].score.mean()}
        ref = ref_of(run, model)
        if ref is not None and ref != (run, model) and ref in P:
            row.update(ref=ref[0], **paired(t.score, tabs[(ref, "timse")].score))
            for w in ("v", "v2"):
                row[f"mean_%_{w}"] = paired(tabs[((run, model), w)].score, tabs[(ref, w)].score)["mean_%"]
        rows.append(row)
        blocks.append(t.assign(run=run, model=model).reset_index())
    return rows, pd.concat(blocks)


def b0(out):
    """Official score of the October in-situ runs by training loss (see the module docstring)."""
    P, loss, T, Y = {}, {}, None, None
    for run, (cfile, lname) in B0_RUNS.items():
        f = ROOT / "configs" / cfile
        if not f.exists():
            print(f"  B0: {run}: no config {cfile} (skipped)")
            continue
        cfg = load_cfg(f)
        if cfg["run_name"] != run or not (run_dir(cfg) / "predictions" / "ridge").exists():
            print(f"  B0: {run}: no stored predictions in {run_dir(cfg)} (skipped)")
            continue
        if T is None:                                  # issue times and status-0 targets from the first run found
            ds, _ = D.load(run_dir(cfg) / "dataset")
            tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
            hours = cfg.get("evaluate", {}).get("issue_hours_utc", [0, 6, 12, 18])
            m = np.isin(tt.hour, hours) & (tt >= B0_PERIOD[0]) & (tt <= B0_PERIOD[1])
            T, Y = tt[m], np.asarray(ds["Y"], np.float64)[m]
        for model in B0_MODELS:
            try:
                p = load_preds(cfg, model, H)
            except (AttributeError, TypeError):        # an ensemble member without predictions
                p = None
            if p is None:
                print(f"  B0: {run}/{model}: no predictions (skipped)")
                continue
            p = p[~p.index.duplicated()].reindex(T).to_numpy(np.float64)
            if not np.isfinite(p).any():
                print(f"  B0: {run}/{model}: no predictions in the period (skipped)")
                continue
            P[(run, model)] = p
        loss[run] = lname
    if not P:
        print("  B0: nothing to score")
        return None
    refs = [r for r in ("v4_insitu", "v3_timse", "v1") if any(k[0] == r for k in P)]
    ref_run = refs[0] if refs else None
    rows, blocks = b0_table(Y, P, T, lambda run, model: (ref_run, model) if ref_run else None)
    R = pd.DataFrame(rows)
    R.insert(1, "loss", R.run.map(loss))
    R.to_csv(out / "b0_losses.csv", index=False)
    blocks.to_csv(out / "b0_blocks.csv", index=False)
    n_pairs = int(np.isfinite(Y).sum())
    print(f"\n== B0: official score by training loss, {B0_PERIOD[0]} -> {B0_PERIOD[1][:10]}, {len(T)} issue times, status-0 "
          f"targets ({n_pairs} target values), common pairs; mean over 90-day blocks; paired columns vs {ref_run} "
          "(same model family), % per block, - = better")
    for model in B0_MODELS:
        g = R[R.model == model]
        if len(g):
            print(f"\n-- {model}")
            cols = [c for c in ("loss", "score", "rmse", "wrmse", "bias_kms", "mean_%", "lo_%", "hi_%", "better",
                                "score_v", "mean_%_v", "score_v2", "mean_%_v2") if c in g.columns]
            print(g.set_index("run")[cols].round(2).to_string())
    piv = blocks[blocks.model == "ensemble"].pivot_table(index="block", columns="run", values="score")
    print("\n-- ensemble, loss vs loss (official score, TIMSE weight, % per 90-day block, - = first is better)")
    for a_, b_ in (("v3_mix25", "v3_mix50"), ("v3_mix50", "v3_mse"), ("v3_mix25", "v3_mse")):
        if a_ in piv and b_ in piv:
            r = paired(piv[a_], piv[b_])
            print(f"   {a_} vs {b_}: {r['mean_%']:+.2f} % [{r['lo_%']:+.2f}, {r['hi_%']:+.2f}], better in {r['better']} blocks")
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="all", choices=["all", "a", "b0"],
                    help="a: candidates + calibration (route A); b0: official score by training loss; all: both")
    args = ap.parse_args()
    out = RESULTS / "official_check"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    if args.only in ("all", "a"):
        route_a(out)
    if args.only in ("all", "b0"):
        b0(out)


def route_a(out):
    c8 = load_cfg(ROOT / "configs" / "trained_v4h_s8.yaml")
    ds, _ = D.load(run_dir(c8) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sp = np.asarray(ds["split"])
    cad = np.isin(tt.hour, c8["evaluate"]["issue_hours_utc"])
    Ys = targets(tt)
    per = {k: tt[cad & (sp == D.SPLIT_CODES[c])] for k, c in (("val", "val"), ("test", "test"), ("recent", "holdout"))}
    r26val = per["test"][(per["test"] >= "2024-10-01") & (per["test"] < "2025-04-01")]

    # 2. calibration on validation (avg, y8, TIMSE weight)
    Tv = per["val"]
    Pv = systems(Tv)["avg"]
    Yv = Ys["y8"].reindex(Tv).to_numpy()
    calib = fit_calib(block_stats(Yv, Pv, Tv, "timse"))
    print("calibration fitted on validation 2017-2020 (avg, y8, TIMSE weight):", calib)

    # sensitivity: refit on r26's validation (2024-10 -> 2025-03), avg_r26
    P26 = systems(r26val).get(ACTIVE)
    calib_r26val = fit_calib(block_stats(Ys["y8"].reindex(r26val).to_numpy(), P26, r26val, "timse", block_days=30)) \
        if P26 is not None else None
    print("sensitivity, refit on 2024-10 -> 2025-03 (avg_r26, 30-day blocks):", calib_r26val)

    # 1 + 3. candidates and checks
    rows, blocks, checks = [], [], []
    for pname in ("test", "recent"):
        T = per[pname]
        P = systems(T)
        if pname == "test":
            P = {k: v for k, v in P.items() if k in ("A", "B", "avg")}
        base = "avg" if pname == "test" else ACTIVE
        if base not in P:
            print(f"  ({base} missing on {pname})")
            continue
        P[f"{base}+calib"] = BL.calibrate(P[base], calib)
        if pname == "recent" and calib_r26val:
            P[f"{base}+calib_r26val"] = BL.calibrate(P[base], calib_r26val)
        for tgt, Ydf in Ys.items():
            Y = Ydf.reindex(T).to_numpy()
            for wname in WEIGHTS:
                tabs = {k: official_blocks(Y, p, T, weight=wname) for k, p in P.items()}
                for k, t in tabs.items():
                    rows.append({"period": pname, "target": tgt, "weight": wname, "cand": k,
                                 "score": t.score.mean(), "rmse": t.rmse.mean(), "wrmse": t.wrmse.mean(),
                                 "bias_kms": float(np.nanmean(P[k] - Y))})
                    blocks.append(t.assign(period=pname, target=tgt, weight=wname, cand=k).reset_index())
                for k in tabs:
                    if k == base:
                        continue
                    r = paired(tabs[k].score, tabs[base].score)
                    checks.append({"period": pname, "target": tgt, "weight": wname, "cand": k, "ref": base, **r})
    C = pd.DataFrame(rows)
    K = pd.DataFrame(checks)
    C.to_csv(out / "candidates.csv", index=False)
    pd.concat(blocks).to_csv(out / "blocks.csv", index=False)
    K.to_csv(out / "checks.csv", index=False)
    for (pname, tgt, wname), g in C.groupby(["period", "target", "weight"], sort=False):
        print(f"\n== {pname}, target {tgt}, weight {wname}: mean over 90-day blocks (score = official, lower is better)")
        print(g.set_index("cand")[["score", "rmse", "wrmse", "bias_kms"]].round(2).to_string())
    print("\n== calibrated vs uncalibrated, per 90-day block (% change, - = better)")
    print(K.round(2).to_string(index=False))

    def get(pname, tgt, wname, cand):
        r = K[(K.period == pname) & (K.target == tgt) & (K.weight == wname) & (K.cand == cand)]
        return r.iloc[0] if len(r) else None
    a = get("test", "y8", "timse", "avg+calib")
    b = get("recent", "y8", "timse", f"{ACTIVE}+calib")
    cs = [get("recent", "y0", "timse", f"{ACTIVE}+calib"), get("recent", "y8", "v", f"{ACTIVE}+calib"),
          get("recent", "y8", "v2", f"{ACTIVE}+calib")]
    ok_a = a is not None and a["mean_%"] < 0 and a["hi_%"] < 0 and a["frac_better"] >= 0.6
    ok_b = b is not None and b["mean_%"] < 0 and b["frac_better"] >= 4 / 6 - 1e-9
    ok_c = all(c is not None and c["mean_%"] <= 0.2 for c in cs)
    verdict = ok_a and ok_b and ok_c
    print(f"\nrule (a) method on test: {'PASS' if ok_a else 'fail'} | (b) active on 2025-07 ->: {'PASS' if ok_b else 'fail'}"
          f" | (c) robustness y0 / v / v2: {'PASS' if ok_c else 'fail'}  ->  {'ADOPT calib' if verdict else 'keep r26 as is'}")
    json.dump({"calib": calib, "calib_r26val_sensitivity": calib_r26val, "adopt": bool(verdict),
               "rules_json": {"rtsw": None, "calib": calib} if verdict else {"rtsw": None}},
              open(out / "calib.json", "w"), indent=1)
    print("->", out, "| submission/rules.json if adopted:", json.dumps({"rtsw": None, "calib": calib}))


if __name__ == "__main__":
    main()
