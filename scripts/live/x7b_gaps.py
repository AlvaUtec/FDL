#!/usr/bin/env python3
"""X7b (26 Oct): which system holds up best when ACE has a gap that reaches t0, and how often that happens.

X7 showed that the only expensive live failure is an ACE gap ending at t0 (+3 % with 2 missing hours, +36 %
with 24 h, much more on leads 1-24 h). Here several systems are scored on the test split with g extra
hours of ACE missing before the last usable row (g = 0 is the training situation; live without the rtsw
fill is g = 1), each against the candidate at the same g:
  cand    v4h ensemble + x3h Ridge + regime (the candidate)
  omni    the same with the OMNI-trained ensemble v4oh (1973-2016; tied with cand, -1.3 %)
  v4h     the in-situ ensemble alone (also the no-image fallback);  v4oh  the OMNI one alone
  lagK    v4h_lagK + x3h_kmunet_lagK (+ its regime): trained with the last usable row at t0 - K, i.e. made
          for a gap of K - 1 hours. With g missing hours it sees its own training situation when g = K - 1;
          for g >= K - 1 it gets g - (K - 1) extra missing hours
Weights and lambda of every blend are chosen on validation (offline predictions, as blend_runs.py) and
printed, then applied unchanged under the gaps. Also prints how often ACE gaps reach t0 at the issue
hours (test, validation, holdout period), from the hourly frame.

    OMP_NUM_THREADS=8 python scripts/live/x7b_gaps.py                       # ~30-40 min on 8 CPU
    python scripts/live/x7b_gaps.py --systems cand,v4h --gaps 0,1 --limit 300   # quick check
    # status <= 8 systems (27 Oct, bundle v3): targets of v4h_s8, compared with cand_s8
    python scripts/live/x7b_gaps.py --systems cand_s8,lag7_s8,lag13_s8 --ref-run v4h_s8 --ref-system cand_s8 \
        --out $SWP_RESULTS/x7_s8
    # official score (18 Nov, B3): w / lambda chosen with the Benchlab ranking metric instead of TIMSE_90d, for
    # the mixed-loss candidate and the (not retrained) gap systems; --gaps 0 is enough for the weights
    python scripts/live/x7b_gaps.py --systems cand_s8_mix,lag7_s8,lag13_s8 --ref-run v4h_s8 \
        --ref-system cand_s8_mix --metric official --gaps 0,6,12 --out $SWP_RESULTS/x7_s8_official
    # phase C (18 Nov, C3): lag7 retrained with the mixed loss against the deployed lag7_s8, both with official weights
    python scripts/live/x7b_gaps.py --systems cand_s8_mix,lag7_s8,lag7_s8_mix --ref-run v4h_s8 --ref-system cand_s8_mix \
        --metric official --gaps 6,12,24 --pairs lag7_s8_mix:lag7_s8 --out $SWP_RESULTS/x7_s8_official_lag7
Output: $SWP_RESULTS/x7/x7b_summary.csv, x7b_timse.csv, gap_frequency.csv, x7b_weights.json (w / lambda chosen
on validation per system, read by export_bundle.py --weights); rows appended to comparisons.csv (TIMSE runs only).
"""
import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from x7_stress import load_preds  # noqa: E402

from swp.data.frame import load_frame  # noqa: E402
from swp.eval.paired import block_table, paired, verdict  # noqa: E402
from swp.features import dataset as D  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.live.features import features_at  # noqa: E402
from swp.live.models import run_models  # noqa: E402
from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

C = "configs/trained_{}.yaml"
SYSTEMS = {
    "cand": {"a": "v4h_insitu", "b": "x3h_kmunet", "regime": "x3h_kmunet"},
    "omni": {"a": "v4oh_insitu", "b": "x3h_kmunet", "regime": "x3h_kmunet"},
    "v4h": {"a": "v4h_insitu"},
    "v4oh": {"a": "v4oh_insitu"},
    "lag7": {"a": "v4h_lag7", "b": "x3h_kmunet_lag7", "regime": "x3h_kmunet_lag7"},
    "lag13": {"a": "v4h_lag13", "b": "x3h_kmunet_lag13", "regime": "x3h_kmunet_lag13"},
    # status <= 8 (27 Oct): the same systems trained with the ACE status 1-8 rows kept (data.status_max 8)
    "cand_s8": {"a": "v4h_s8", "b": "x3h_kmunet_s8", "regime": "x3h_kmunet_s8"},
    "lag7_s8": {"a": "v4h_lag7_s8", "b": "x3h_kmunet_lag7_s8", "regime": "x3h_kmunet_lag7_s8"},
    "lag13_s8": {"a": "v4h_lag13_s8", "b": "x3h_kmunet_lag13_s8", "regime": "x3h_kmunet_lag13_s8"},
    # mixed loss (18 Nov, official score): the s8 candidate retrained with loss_weighting mix; the image Ridge is
    # the 2010-2016 one (as cand_s8), so validation 2017-2020 is clean for choosing w / lambda
    "cand_s8_mix": {"a": "v4h_s8_mix", "b": "x3h_kmunet_s8_mix", "regime": "x3h_kmunet_s8_mix"},
    "cand_s8_mix25": {"a": "v4h_s8_mix25", "b": "x3h_kmunet_s8_mix25", "regime": "x3h_kmunet_s8_mix25"},
    # phase C (18 Nov, C3): the gap system lag7 retrained with the mixed loss
    "lag7_s8_mix": {"a": "v4h_lag7_s8_mix", "b": "x3h_kmunet_lag7_s8_mix", "regime": "x3h_kmunet_lag7_s8_mix"},
}


def gap_frequency(frame, t0, label):
    """Hours of consecutive missing speed ending at t0 - 1 h (the last row the models use), per issue time."""
    v = frame["V"].to_numpy()
    miss = ~np.isfinite(v)
    run = np.zeros(len(v), np.int32)                     # run[i] = consecutive missing rows ending at i
    for i in range(len(v)):
        run[i] = (run[i - 1] + 1 if i else 1) if miss[i] else 0
    loc = frame.index.get_indexer(t0)
    g = run[np.clip(loc - 1, 0, None)]
    bins = [(0, 0), (1, 1), (2, 5), (6, 11), (12, 23), (24, 10**6)]
    row = {"period": label, "n_t0": len(g)}
    for lo, hi in bins:
        row[f"{lo}-{hi}h" if hi < 10**6 else f">={lo}h"] = float(((g >= lo) & (g <= hi)).mean())
    row["mean_h"] = float(g.mean())
    return row


def compare(P, Y, t0, ref_system, extra_pairs=(), col="TIMSE", n_boot=5000, split="test"):
    """P: {(system, gap_h): (N, H) forecasts}. Mean TIMSE / SCORE per system and gap, and the paired rows: every
    system vs `ref_system` with the same gap (and vs the intact one), plus `extra_pairs` = [(cand, ref), ...] at the
    same gap. Returns (rows for x7b_summary.csv, rows for x7b_timse.csv)."""
    rows, tim = [], []
    names = {k: f"{k[0]}@{k[1]}h" for k in P}
    for leads in ("1-72", "1-24"):
        lo, hi = map(int, leads.split("-"))
        sl = slice(lo - 1, hi)
        tab = block_table(Y[:, sl], {names[k]: x[:, sl] for k, x in P.items()}, t0)
        means = tab.groupby("model")[["TIMSE", "SCORE"]].mean()
        for k in P:
            tim.append({"leads": leads, "system": k[0], "gap_h": k[1], "TIMSE_90d": float(means.at[names[k], "TIMSE"]),
                        "SCORE_90d": float(means.at[names[k], "SCORE"])})
        for (s, g) in P:
            refs = [(ref_system, g)] + ([(ref_system, 0)] if g else [])
            refs += [(r, g) for c, r in extra_pairs if c == s]
            for r in refs:
                if r in P and r != (s, g):
                    res = paired(tab, names[(s, g)], names[r], metric=col, n_boot=n_boot)
                    rows.append({"compared_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
                                 "split": split, "block_days": 90, "leads": leads, **res, "verdict": verdict(res)})
    return rows, tim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", default="cand,omni,v4h,v4oh,lag7,lag13")
    ap.add_argument("--gaps", default="0,1,2,6,12,24")
    ap.add_argument("--split", default="test", choices=["val", "test", "holdout"])   # holdout = 2025-07 -> (s8 runs)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out", default=str(RESULTS / "x7"))
    ap.add_argument("--ref-run", default="v4h_insitu", help="run whose dataset gives the issue times and targets")
    ap.add_argument("--ref-system", default="cand", help="every system is compared with this one at the same gap")
    ap.add_argument("--metric", default="timse", choices=sorted(BL.METRICS),
                    help="metric that chooses w / lambda on validation and scores the table: timse (TIMSE_90d) or "
                         "official (Benchlab score per 90-day block, 18 Nov)")
    ap.add_argument("--pairs", default="", help="extra paired rows at the same gap, 'cand:ref,cand2:ref2' "
                                                "(besides every system vs --ref-system)")
    a = ap.parse_args()
    t_start = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gaps = [int(x) for x in a.gaps.split(",")]
    col = BL.METRICS[a.metric]

    ref_cfg = load_cfg(ROOT / C.format(a.ref_run))
    dsR, mR = D.load(run_dir(ref_cfg) / "dataset")
    H = mR["horizon_h"]
    tR = pd.DatetimeIndex(pd.to_datetime(np.asarray(dsR["t0"]), utc=True))
    hours = ref_cfg["evaluate"]["issue_hours_utc"]
    cad = np.isin(tR.hour, hours)
    split = np.asarray(dsR["split"])
    sel = np.flatnonzero(cad & (split == D.SPLIT_CODES[a.split]))
    if a.limit:
        sel = sel[:a.limit]
    t0 = tR[sel]
    tv = tR[cad & (split == D.SPLIT_CODES["val"])]
    Y = np.asarray(dsR["Y"][sel], np.float64)
    Yv = np.asarray(dsR["Y"][tR.get_indexer(tv)], np.float64)

    frames = {}

    def frame_for(cfg):
        k = (cfg["data"]["source"], cfg["data"].get("status_max", 0))
        if k not in frames:
            frames[k] = load_frame(cfg["data"])
        return frames[k]

    # how often does an ACE gap reach t0 (rows labelled up to t0 - 1 h)?
    fr = frame_for(ref_cfg)
    hold = tR[cad & (split == D.SPLIT_CODES["holdout"])]
    gf = pd.DataFrame([gap_frequency(fr, tt, lab) for tt, lab in ((t0, a.split), (tv, "val"), (hold, "holdout period"))
                       if len(tt)])
    gf.to_csv(out / "gap_frequency.csv", index=False)
    pd.set_option("display.width", 220)
    print("share of issue times whose speed is already missing for g hours before t0 - 1 h (frame, no extra gap):")
    print(gf.round(4).to_string(index=False), flush=True)

    feats = {}

    def insitu(cfg, hide):
        key = (cfg["data"]["source"], cfg["data"].get("status_max", 0), cfg["dataset"]["availability_lag_h"],
               cfg["dataset"].get("compression", False),
               cfg["dataset"].get("density_relative", False), hide)
        if key not in feats:
            t = time.time()
            feats[key] = features_at(frame_for(cfg), t0, cfg, hide_h=hide)
            print(f"  features {key}: {time.time() - t:.0f} s", flush=True)
        return feats[key]

    def x_full(cfg, ds, meta, f):
        """Full feature matrix of a run for t0: in-situ part from f, the rest (images) from its dataset."""
        tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
        idx = tt.get_indexer(t0)
        assert (idx >= 0).all(), f"{cfg['run_name']}: issue times missing"
        X = np.asarray(ds["X_tab"][idx], np.float32).copy()
        nI = len(f["names"])
        assert meta["feature_names"][:nI] == f["names"], f"{cfg['run_name']}: in-situ features differ"
        X[:, :nI] = f["X"]
        return X

    P, info, W = {}, {}, {}
    for s in [x for x in a.systems.split(",") if x]:
        spec = SYSTEMS[s]
        try:
            cA = load_cfg(ROOT / C.format(spec["a"]))
            lagA = cA["dataset"]["availability_lag_h"]
            mods = {"A": run_models(run_dir(cA), ("ridge", "xgb", "nn"), H)}
            if len(mods["A"]) < 3:
                raise FileNotFoundError(f"{spec['a']}: models {sorted(mods['A'])}")
            dsA, mA = D.load(run_dir(cA) / "dataset")
            # weights and lambda on validation, from the offline predictions (blend_runs.py does the same)
            EA = load_preds(cA, "ensemble", H)
            if EA is None:
                raise FileNotFoundError(f"{spec['a']}: no predictions")
            w = lam = None
            if "b" in spec:
                cB, cR = load_cfg(ROOT / C.format(spec["b"])), load_cfg(ROOT / C.format(spec["regime"]))
                mods["B"] = run_models(run_dir(cB), ("ridge",), H)
                mods["R"] = run_models(run_dir(cR), ("regime",), H)
                if not mods["B"] or not mods["R"]:
                    raise FileNotFoundError(f"{s}: image Ridge or regime models missing")
                dsB, mB = D.load(run_dir(cB) / "dataset")
                dsRg, mRg = D.load(run_dir(cR) / "dataset")
                ea, rb = EA.reindex(tv).to_numpy(np.float64), load_preds(cB, "ridge", H).reindex(tv).to_numpy(np.float64)
                pr, er = (load_preds(cR, m, H).reindex(tv).to_numpy(np.float64) for m in ("regime_p", "regime_expert"))
                ok = np.isfinite(ea).all(1) & np.isfinite(rb).all(1) & np.isfinite(pr).all(1)
                w = BL.fit_weights(ea[ok], rb[ok], Yv[ok], tv[ok], metric=a.metric)
                bl = BL.blend(ea[ok], rb[ok], BL.per_lead(w, H))
                lam = BL.fit_lambda(bl, pr[ok], er[ok], Yv[ok], tv[ok], metric=a.metric)
            info[s] = f"A {spec['a']} (lag {lagA})" + (f", w {w}, lambda {lam}" if w else "")
            if w:
                W[s] = {"w_ensemble": [float(x) for x in w], "lambda": [float(x) for x in lam], "ensemble": spec["a"],
                        "image_ridge": spec["b"], "regime": spec["regime"], "fit_on": f"validation targets of {a.ref_run}",
                        "fit_metric": a.metric}
            print(f"{s}: {info[s]}", flush=True)
            for g in gaps:
                hide = g - (lagA - 1)                      # extra hours beyond the gap the system was made for
                if hide < 0:
                    continue
                fA = insitu(cA, hide)
                XA = x_full(cA, dsA, mA, fA)
                base = fA["base"]
                ens = (mods["A"]["ridge"].predict(XA, base) + mods["A"]["xgb"].predict(XA, base)
                       + mods["A"]["nn"].predict(XA, base, fA["channels"])) / 3.0
                if "b" in spec:
                    fB = insitu(cB, hide)
                    XB = x_full(cB, dsB, mB, fB)
                    XR = XB if spec["regime"] == spec["b"] else x_full(cR, dsRg, mRg, insitu(cR, hide))
                    bl = BL.blend(ens, mods["B"]["ridge"].predict(XB, fB["base"]), BL.per_lead(w, H))
                    p, e = mods["R"]["regime"].predict(XR, fB["base"])
                    P[(s, g)] = BL.regime(bl, p, e, BL.per_lead(lam, H))
                else:
                    P[(s, g)] = ens.astype(np.float64)
                print(f"  {s} with {g} h missing: done", flush=True)
        except (FileNotFoundError, AssertionError, KeyError) as e:
            print(f"{s}: SKIPPED ({type(e).__name__}: {e})", flush=True)

    extra_pairs = [tuple(x.split(":")) for x in a.pairs.split(",") if x]
    rows, tim = compare(P, Y, t0, a.ref_system, extra_pairs, col, a.n_boot, a.split)
    import json
    (out / "x7b_weights.json").write_text(json.dumps(W, indent=1))
    df, T = pd.DataFrame(rows), pd.DataFrame(tim)
    df.to_csv(out / "x7b_summary.csv", index=False)
    T.to_csv(out / "x7b_timse.csv", index=False)
    if not a.limit and a.metric == "timse" and len(df):            # comparisons.csv has TIMSE columns only
        f = RESULTS / "comparisons.csv"
        df.assign(cand=lambda d: "x7b:" + d.cand, ref=lambda d: "x7b:" + d.ref).to_csv(
            f, mode="a", header=not f.exists(), index=False)
    print(f"\n{col}_90d by system (rows) and hours of ACE missing before t0 - 1 h (columns):")
    for leads, g in T.groupby("leads"):
        print(f"leads {leads}:")
        print(g.pivot_table(index="system", columns="gap_h", values=f"{col}_90d").round(0 if col == "TIMSE" else 2).to_string())
    if len(df):                                         # empty when only the reference system was scored
        show = df.assign(mean=100 * df.mean_rel, lo=100 * df.ci_lo, hi=100 * df.ci_hi,
                         worse=((1 - df.frac_blocks_better) * df.n_blocks).round().astype(int))
        print(f"\npaired ({col}) vs the reference system with the same gap (and vs the intact one), + = worse:")
        print(show[["leads", "cand", "ref", "mean", "lo", "hi", "worse", "n_blocks", "verdict"]].round(2).to_string(index=False))
    print("\nsystems:", "; ".join(f"{k}: {v}" for k, v in info.items()))
    print(f"-> {out}  ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
