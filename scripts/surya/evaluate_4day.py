#!/usr/bin/env python3
"""Surya phase 1 (CPU, swp env): score Surya's own 4-day-ahead solar-wind forecasts against
observations and against references that use the same information cutoff.

For an SDO image taken at tau, Surya predicts V at T = tau + 96 h. At the same valid time T:
  naive_96h        last ACE speed available at tau, repeated
  recurrence27     speed observed 655 h before T
  trailing27_mean  mean of the 27 days before tau
  blend_96h        linear blend of naive + recurrence27 fitted on tau <= 2016
  <run>/<model>@72h  our trained models issued at T - 72 h (24 h MORE recent information)
Outputs in $SWP_RESULTS/surya/eval_4day/: overall.csv, by_year.csv, by_speed.csv, series.parquet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from swp.data.frame import load_frame  # noqa: E402
from swp.eval.metrics import mae, rmse, timse  # noqa: E402
from swp.features.dataset import ROT, _Win, causal_ffill  # noqa: E402
from swp.features.surya import load_embeddings  # noqa: E402
from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default=str(ROOT / "configs/trained_baselines.yaml"))
ap.add_argument("--emb-dirs", nargs="+", default=["surya/embeddings/v1_train", "surya/embeddings/v1_test"])
ap.add_argument("--runs", nargs="*", default=["v1_mse", "v1"], help="trained runs to include at 72 h lead")
ap.add_argument("--lead-h", type=int, default=96)
a = ap.parse_args()
cfg = load_cfg(a.config)
H = pd.Timedelta(hours=1)

frame = load_frame(cfg["data"])
v = frame["V"].to_numpy(np.float64)
t_first = frame.index[0]
pos_of = lambda ts: ((ts - t_first) / H).astype(int)                     # noqa: E731

tau_ns, pred, _ = load_embeddings([RESULTS / d for d in a.emb_dirs])
tau = pd.to_datetime(tau_ns, utc=True)
T = (tau + a.lead_h * H).floor("h")
pT, pa = pos_of(T), pos_of(tau.floor("h")) - 1                           # target row, last usable row
ok = (pa - 2 * ROT >= 0) & (pT < len(v))
tau, T, pred, pT, pa = tau[ok], T[ok], pred[ok], pT[ok], pa[ok]

vf, _ = causal_ffill(v.astype(np.float32), limit=72)
S = pd.DataFrame({"tau": tau, "valid_time": T, "obs": v[pT], "surya_4d": pred})
S["naive_96h"] = vf[pa]
S["recurrence27"] = vf[pT - ROT]
S["trailing27_mean"] = _Win(v).mean(pa, ROT)
fit = (S.tau <= pd.Timestamp("2016-12-31", tz="UTC")) & S[["obs", "naive_96h", "recurrence27"]].notna().all(axis=1)
A = np.c_[np.ones(fit.sum()), S.loc[fit, ["naive_96h", "recurrence27"]]]
c = np.linalg.lstsq(A, S.loc[fit, "obs"], rcond=None)[0]
S["blend_96h"] = c[0] + c[1] * S.naive_96h + c[2] * S.recurrence27
print(f"blend_96h = {c[0]:.1f} + {c[1]:.2f}*naive + {c[2]:.2f}*rec27  (fit on {fit.sum()} points <= 2016)")

source = cfg["data"]["source"]
for run in a.runs:
    for m in ["blend", "ridge", "xgb", "nn"]:
        d = RESULTS / "trained" / source / run / "predictions" / m
        if not d.exists():
            continue
        p = pd.read_parquet(d, columns=["t0", "p72"]).drop_duplicates("t0").set_index("t0")["p72"]
        S[f"{run}/{m}@72h"] = p.reindex(S.valid_time - 72 * H).to_numpy()

out = RESULTS / "surya" / "eval_4day"
out.mkdir(parents=True, exist_ok=True)
S.to_parquet(out / "series.parquet", index=False)
models = [c_ for c_ in S.columns if c_ not in ("tau", "valid_time", "obs")]
same_info = ["surya_4d", "naive_96h", "recurrence27", "trailing27_mean", "blend_96h"]
PERIODS = {"2010-2019 (Surya head trained here)": ("2010-01-01", "2019-12-31"),
           "2020-2024 (unseen by Surya)": ("2020-01-01", "2024-12-31"),
           "2021-2024 (our test split)": ("2021-01-01", "2024-12-31")}


def table(sub, cols):
    common = sub[["obs"] + cols].notna().all(axis=1)
    s = sub[common]
    rows = []
    for m in cols:
        y, p = s.obs.to_numpy(), s[m].to_numpy()
        rows.append({"model": m, "RMSE": rmse(y, p), "MAE": mae(y, p), "bias": float(np.mean(p - y)),
                     "TIMSE": timse(y, p, "all"), "corr": float(np.corrcoef(y, p)[0, 1]) if len(y) > 2 else np.nan, "n": len(y)})
    return pd.DataFrame(rows)


rows = []
for name, (lo, hi) in PERIODS.items():
    sub = S[(S.valid_time >= pd.Timestamp(lo, tz="UTC")) & (S.valid_time <= pd.Timestamp(hi, tz="UTC") + 23 * H)]
    rows.append(table(sub, same_info).assign(period=name, comparison="same information cutoff (96 h)"))
    ours = [m for m in models if "@72h" in m and sub[m].notna().any()]
    if ours:
        rows.append(table(sub, same_info[:1] + ["blend_96h"] + ours).assign(period=name, comparison="vs our models at 72 h lead"))
overall = pd.concat(rows, ignore_index=True)
overall.to_csv(out / "overall.csv", index=False)
print(overall.round(2).to_string(index=False))

by_year = pd.concat([table(g, same_info).assign(year=y) for y, g in S.groupby(S.valid_time.dt.year)], ignore_index=True)
by_year.to_csv(out / "by_year.csv", index=False)
bins = cfg["evaluate"]["speed_bins"]
test = S[S.valid_time >= pd.Timestamp("2020-01-01", tz="UTC")]
by_speed = pd.concat([table(g, same_info).assign(bin=str(b)) for b, g in test.groupby(pd.cut(test.obs, bins), observed=True)
                      if len(g) > 5], ignore_index=True)
by_speed.to_csv(out / "by_speed.csv", index=False)
print("saved ->", out)
