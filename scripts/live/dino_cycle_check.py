#!/usr/bin/env python3
"""Is DINO the solar-cycle phase in disguise? (9 Nov, DINO stage 1; fixed before reading the DINO result).

(1) The 24 DINO principal components (dino_pca.py, $SWP_DATA/dino_features) per target against time (decimal
    year), the monthly sunspot number and F10.7 of the target's month ($SWP_DATA/solar_indices/monthly.csv):
    Pearson correlation, and the shift of each PC between the training targets (2010-06 -> 2023-06) and
    2025-07 onwards, in training standard deviations (a PC that drifts with the cycle shows up in both).
(2) Where the gain of the image run is made: from the r25_check.py output of the run (blocks_y8/y0.csv,
    periods30_y8/y0.csv), the gain per 90-day block and per 30-day period against the activity of that period
    (TIMSE of the reference, mean SSN of its months): Spearman rho and the mean gain in the more active and
    the calmer half (r25: almost all of its gain was in the active half).

    OPENBLAS_NUM_THREADS=1 python scripts/live/dino_cycle_check.py [--check-dir <r25_check output dir>]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.paths import DATA, RESULTS  # noqa: E402

TRAIN = ("2010-06-01", "2023-06-30 23:59")
RECENT = "2025-07-01"


def monthly():
    m = pd.read_csv(DATA / "solar_indices" / "monthly.csv")
    m["month"] = m.month.astype(str).str[:7]
    for c in ("ssn", "f107"):
        m[c] = pd.to_numeric(m[c], errors="coerce").where(lambda s: s >= 0)
    return m.set_index("month")[["ssn", "f107"]]


def pcs_vs_cycle(m):
    files = sorted((DATA / "dino_features").glob("ch_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    t = pd.to_datetime(df.t_obs, utc=True, format="ISO8601")
    cols = [c for c in df.columns if c.startswith("dino_")]
    ix = m.reindex(t.dt.strftime("%Y-%m"))
    year = (t.dt.year + (t.dt.dayofyear - 1) / 365.25).to_numpy()
    tr = ((t >= pd.Timestamp(TRAIN[0], tz="UTC")) & (t <= pd.Timestamp(TRAIN[1], tz="UTC"))).to_numpy()
    rc = (t >= pd.Timestamp(RECENT, tz="UTC")).to_numpy()
    rows = []
    for c in cols:
        v = df[c].to_numpy(float)
        ok = np.isfinite(v)
        r = {"pc": c}
        for name, x in (("time", year), ("ssn", ix.ssn.to_numpy(float)), ("f107", ix.f107.to_numpy(float))):
            k = ok & np.isfinite(x)
            r[f"corr_{name}"] = float(np.corrcoef(v[k], x[k])[0, 1]) if k.sum() > 10 else np.nan
        sd = np.nanstd(v[tr & ok])
        r["shift_recent_sd"] = float((np.nanmean(v[rc & ok]) - np.nanmean(v[tr & ok])) / sd) if sd > 0 else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    print(f"(1) {len(df)} targets, {len(cols)} PCs; correlation with time / SSN / F10.7 of the month, and the shift "
          f"of the mean from train ({TRAIN[0][:7]} -> {TRAIN[1][:7]}) to {RECENT[:7]} -> in train sd")
    print(out.round(2).to_string(index=False))
    a = out[["corr_time", "corr_ssn", "corr_f107"]].abs()
    best = []
    for c, name in (("corr_time", "time"), ("corr_ssn", "SSN"), ("corr_f107", "F10.7")):
        best.append(f"{name} {a[c].max():.2f} ({out.pc[a[c].idxmax()]})" if a[c].notna().any() else f"{name} n/a")
    print("   max |corr|: " + ", ".join(best) + f"; PCs with |corr SSN| >= 0.5: {int((a.corr_ssn >= 0.5).sum())} of "
          f"{len(out)}; |shift| >= 1 sd: {int((out.shift_recent_sd.abs() >= 1).sum())}")
    return out


def gain_vs_activity(d, m):
    print(f"\n(2) gain of the new image run vs activity ({d})")
    rows = []
    for tgt in ("y8", "y0"):
        for kind, f in (("90d", d / f"blocks_{tgt}.csv"), ("30d", d / f"periods30_{tgt}.csv")):
            if not f.exists():
                print(f"   {f.name}: missing")
                continue
            if kind == "90d":
                b = pd.read_csv(f, parse_dates=["block_start"])
                gcol = "avg_new_vs_avg" if "avg_new_vs_avg" in b else "avg_r25_vs_avg"     # r25_check before 9 Nov
                start, gain, act = b.block_start, b[gcol], b["avg"]
                days = 90
            else:
                b = pd.read_csv(f, parse_dates=[0])
                start, gain = b.iloc[:, 0], b.iloc[:, 1]
                act, days = None, 30
            ssn = [m.reindex(pd.date_range(s, s + pd.Timedelta(days=days - 1), freq="D", tz=None).strftime("%Y-%m")
                             .unique()).ssn.mean() for s in pd.to_datetime(start).dt.tz_localize(None)]
            ssn = np.array(ssn, float)
            for aname, x in (("TIMSE_ref", None if act is None else act.to_numpy(float)), ("SSN", ssn)):
                if x is None:
                    continue
                k = np.isfinite(x) & np.isfinite(gain.to_numpy(float))
                g, xx = gain.to_numpy(float)[k], x[k]
                rho, p = spearmanr(xx, g) if k.sum() >= 3 else (np.nan, np.nan)
                hi = xx >= np.median(xx)
                rows.append({"target": tgt, "periods": kind, "activity": aname, "n": int(k.sum()), "rho": rho, "p": p,
                             "gain_active_half": g[hi].mean(), "gain_calm_half": g[~hi].mean()})
    if rows:
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        print("   rho < 0: more gain (more negative change) in the more active periods")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-dir", default=str(RESULTS / "img_check_x3h_kmunet_dino_s8_r25_vs_x3h_kmunet_s8_r25"))
    a = ap.parse_args()
    m = monthly()
    out = pcs_vs_cycle(m)
    rd = RESULTS / "dino"
    rd.mkdir(parents=True, exist_ok=True)
    out.to_csv(rd / "pcs_vs_cycle.csv", index=False)
    gain_vs_activity(Path(a.check_dir), m)
    if Path(a.check_dir).name.startswith("img_check_x3h_kmunet_dino"):
        r25 = RESULTS / "r25_check"                      # same table for r25 vs the packaged image run, to compare
        if r25.exists():
            print("\n(2b) for comparison, r25 vs the packaged image run (r25_check output):")
            gain_vs_activity(r25, m)
    print("->", rd / "pcs_vs_cycle.csv")


if __name__ == "__main__":
    main()
