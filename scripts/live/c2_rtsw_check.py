#!/usr/bin/env python3
"""Stage C2 (2 Nov): is the hour rebuilt from the SWPC 1-minute feed close to the official hourly ACE value?

The live forecast rebuilds the hour(s) NOAA has not published at t0 (always t0 - 1 h) as the mean of the
1-minute values published by t0 - margin (swp.live.rtsw.hourly; margin 15 min, >= 30 minutes, ACE first, then
SOLAR1, then IMAP). X7 showed the rebuilt hour recovers ~85 % of the cost of the missing hour if exact, ~70 % with
5 km/s of error, ~30 % with 10 km/s. Here the probe snapshots (one copy of each feed at the start of every hour,
scripts/live/rtsw_probe.py) are replayed: for a snapshot taken just after hour boundary H, t0 = H, and
  last hour   the hour H - 1 rebuilt exactly as live would (only minutes <= t0 - margin): the live case
  full hours  the other hours of the 24 h window (all their minutes): how close the feed is to the hourly product
each per spacecraft, compared with the official hourly value downloaded now from sohoftp (final; status 0 and
status <= 8), for V, N, T, Bt, Bz. Also the effect of the margin (10 / 15 / 20 / 25 min) and of min_minutes on the
last hour, and what overall_quality looks like.

    OPENBLAS_NUM_THREADS=1 python scripts/live/c2_rtsw_check.py        # all probe folders under $SWP_RESULTS/rtsw_probe
Output: $SWP_RESULTS/rtsw_probe/c2/c2_hours.csv and c2_summary.csv.
"""
import argparse
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.data.ace_rtsw import BASE_URL, parse_rtsw_file  # noqa: E402
from swp.live import rtsw as RT  # noqa: E402
from swp.live.ace import _get  # noqa: E402
from swp.paths import RESULTS  # noqa: E402

COLS = {"V": ("swepam", "Vp"), "N": ("swepam", "Np"), "T": ("swepam", "Tp"), "Bt": ("mag", "Bt"), "Bz": ("mag", "Bz_gsm")}
SOURCES = ("ACE", "SOLAR1", "IMAP")


def official(months, work, status_max):
    out = {}
    for prod in ("swepam", "mag"):
        parts = []
        for m in months:
            p = work / f"{m.year:04d}{m.month:02d}_ace_{prod}_1h.txt"
            p.write_bytes(_get(f"{BASE_URL}/{p.name}"))           # always fresh (files grow every hour)
            df, _ = parse_rtsw_file(p, prod, status_max)
            parts.append(df)
        d = pd.concat(parts).sort_index()
        d = d[~d.index.duplicated(keep="last")]
        d.index = pd.DatetimeIndex(d.index).tz_convert("UTC")
        out[prod] = d
    return pd.DataFrame({c: out[p][k] for c, (p, k) in COLS.items()})


def load_snap(path):
    with gzip.open(path, "rb") as g:
        return RT.records(g.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe-root", default=str(RESULTS / "rtsw_probe"))
    ap.add_argument("--min-minutes", type=int, default=30)
    a = ap.parse_args()
    root = Path(a.probe_root)
    out = root / "c2"
    (out / "ace").mkdir(parents=True, exist_ok=True)
    snaps = {}
    for f in sorted(root.glob("2*/snapshots/*_rtsw_wind_1m.json.gz")):
        stamp = pd.Timestamp(pd.to_datetime(f.name.split("_")[0], format="%Y%m%dT%H%M%SZ", utc=True))
        m = f.with_name(f.name.replace("rtsw_wind_1m", "rtsw_mag_1m"))
        if m.exists():
            snaps.setdefault(stamp.floor("h"), (stamp, f, m))       # first snapshot of each hour
    if not snaps:
        raise SystemExit(f"no snapshots under {root}")
    hours = sorted(snaps)
    months = pd.period_range((hours[0] - pd.Timedelta(days=1)).tz_localize(None).to_period("M"),
                             hours[-1].tz_localize(None).to_period("M"), freq="M")
    off = {k: official(months, out / "ace", sm) for k, sm in (("s0", 0), ("s8", 8))}
    print(f"{len(hours)} hourly snapshots, {hours[0]:%Y-%m-%d %H:%M} -> {hours[-1]:%Y-%m-%d %H:%M} UTC; "
          f"official hourly values up to {off['s8']['V'].last_valid_index()}", flush=True)

    rows, qual = [], []
    for H in hours:
        stamp, fw, fm = snaps[H]
        wind, mag = load_snap(fw), load_snap(fm)
        if "overall_quality" in wind:
            q = wind[(wind.time >= H - pd.Timedelta(hours=1)) & (wind.time < H)]
            for (src, v), n in q.groupby(["source", "overall_quality"]).size().items():
                qual.append({"t0": H, "source": src, "overall_quality": v, "n_min": int(n)})
        for src in SOURCES:
            for margin in (10, 15, 20, 25):
                vals, _ = RT.hourly(wind, mag, H, fill_hours=24, margin_min=margin, min_minutes=1, sources=(src,))
                # minutes behind each hourly mean (min_minutes is applied afterwards, to test several thresholds)
                cut = H - pd.Timedelta(minutes=margin)
                for col, (prod, keys) in RT.FIELDS.items():
                    df = wind if prod == "wind" else mag
                    key = next((k for k in keys if k in df.columns), None)
                    if key is None:
                        continue
                    d = df[(df.source == src) & (df.time <= cut) & (df.time >= vals.index[0])]
                    cnt = d.assign(x=pd.to_numeric(d[key], errors="coerce"), hour=d.time.dt.floor("h")) \
                        .dropna(subset=["x"]).groupby("hour").size()
                    for h in vals.index:
                        last = h == H - pd.Timedelta(hours=1)
                        if margin != 15 and not last:
                            continue
                        rows.append({"t0": H, "snapshot": stamp, "source": src, "margin_min": margin, "hour": h,
                                     "kind": "last" if last else "full", "channel": col, "rebuilt": vals.at[h, col],
                                     "n_min": int(cnt.get(h, 0)),
                                     "official_s0": off["s0"][col].get(h, np.nan),
                                     "official_s8": off["s8"][col].get(h, np.nan)})
    R = pd.DataFrame(rows)
    R.to_csv(out / "c2_hours.csv", index=False)
    R["err"] = R.rebuilt - R.official_s8
    R["flag18"] = np.isfinite(R.official_s8) & ~np.isfinite(R.official_s0)
    ok = np.isfinite(R.err)

    def summ(g):
        e = g.err
        return pd.Series({"n": len(e), "bias": e.mean(), "MAE": e.abs().mean(), "p90_abs": e.abs().quantile(0.9),
                          "max_abs": e.abs().max()})

    pd.set_option("display.width", 220)
    S = []
    base = R[ok & (R.n_min >= a.min_minutes)]
    print(f"\nrebuilt - official (status <= 8), hours with >= {a.min_minutes} minutes, margin 15 min:")
    t = base[base.margin_min == 15].groupby(["kind", "channel", "source"]).apply(summ, include_groups=False)
    print(t.round(2).to_string())
    S.append(t.reset_index().assign(table="by_kind_channel_source"))
    print("\nlast hour (the live case), V, by margin (minutes behind t0) and source:")
    t = base[(base.kind == "last") & (base.channel == "V")].groupby(["margin_min", "source"]).apply(summ, include_groups=False)
    print(t.round(2).to_string())
    S.append(t.reset_index().assign(table="last_V_by_margin"))
    print("\nlast hour, V, ACE, margin 15: by number of minutes in the hour")
    lv = R[ok & (R.kind == "last") & (R.channel == "V") & (R.source == "ACE") & (R.margin_min == 15)].copy()
    lv["minutes"] = pd.cut(lv.n_min, [0, 20, 30, 40, 50, 61], right=False)
    t = lv.groupby("minutes", observed=True).apply(summ, include_groups=False)
    print(t.round(2).to_string())
    S.append(t.reset_index().astype({"minutes": str}).assign(table="last_V_ACE_by_minutes"))
    print("\nfull hours, V, ACE: hours flagged status 1-8 vs nominal")
    t = base[(base.kind == "full") & (base.channel == "V") & (base.source == "ACE")].groupby("flag18").apply(summ, include_groups=False)
    print(t.round(2).to_string())
    S.append(t.reset_index().assign(table="full_V_ACE_by_flag"))
    print("\nhow many last hours each source could rebuild (>= min minutes), V, margin 15:")
    lst = R[(R.kind == "last") & (R.channel == "V") & (R.margin_min == 15)]
    print(lst.assign(rebuilt_ok=lst.n_min >= a.min_minutes).groupby("source").rebuilt_ok.agg(["sum", "count"]).to_string())
    if qual:
        Q = pd.DataFrame(qual)
        print("\noverall_quality in the wind feed (minutes of the last hour, all snapshots):")
        print(Q.groupby(["source", "overall_quality"]).n_min.sum().unstack(fill_value=0).to_string())
    pd.concat(S, ignore_index=True).to_csv(out / "c2_summary.csv", index=False)
    print("\n->", out, "(c2_hours.csv, c2_summary.csv)")


if __name__ == "__main__":
    main()
