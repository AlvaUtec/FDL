#!/usr/bin/env python3
"""Stage E (29 Oct): score the shadow-run forecasts against what ACE then measured.

For every issue time in $SWP_RESULTS/shadow/<t0>/ (variant ontime, else catchup, else late) the 72 forecast
values are compared with the NOAA SWPC ACE/SWEPAM 1-hour speed downloaded now from sohoftp (the scored
product), for the leads already observed. Two observed series: status 0 only (how the models were judged so
far) and status <= 8 (the rows NOAA flags 1-8 that carry values; the s8 candidate, adopted 27 Oct, trains on
them). References, both from the status <= 8 series with the information public at t0 (rows <= t0 - 2 h):
  persistence    last valid hourly speed before t0 (the starter-kit baseline)
  recurrence27   the speed 27 days (one solar rotation) earlier, at the same hour
With a handful of forecasts the numbers are illustrative only (a 90-day block has ~360 issue times); TIMSE is
printed for completeness on the pooled pairs.

    python scripts/live/shadow_score.py                     # -> $SWP_RESULTS/shadow/score/
Output: series.csv (t0, lead, time, observed, forecast, references), scores.csv (per t0 and pooled, per lead
band), shadow_series.png (forecast vs observed per t0), shadow_error_by_lead.png.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.data.ace_rtsw import BASE_URL, parse_rtsw_file  # noqa: E402
from swp.eval.metrics import timse  # noqa: E402
from swp.live.ace import _get  # noqa: E402
from swp.paths import RESULTS  # noqa: E402

H = 72
BANDS = {"1-24": (1, 24), "25-48": (25, 48), "49-72": (49, 72), "1-72": (1, 72)}
PREFER = ("ontime", "catchup", "late")
# reference palette (dataviz skill): ink for the observation, categorical slots for the systems
INK, MUTED, GRID = "#0b0b0b", "#8a8985", "#e6e5e0"
COLORS = {"forecast": "#2a78d6", "recurrence27": "#eb6834", "persistence": MUTED}


def find_forecasts(shadow):
    rows = []
    for d in sorted(p for p in Path(shadow).iterdir() if p.is_dir() and p.name[:2] == "20"):
        for v in PREFER:
            f = d / v / "forecast.json"
            if f.exists():
                js = json.loads(f.read_text())
                diag = d / v / "diag.json"
                dg = json.loads(diag.read_text()) if diag.exists() else {}
                rows.append({"t0": pd.Timestamp(js["t0"]), "variant": v, "forecast": np.asarray(js["forecast_speed_kms"], float),
                             "level": dg.get("level"), "system": dg.get("system")})
                break
    return rows


def observed(months, work, status_max):
    parts = []
    for m in months:
        name = f"{m.year:04d}{m.month:02d}_ace_swepam_1h.txt"
        p = work / name
        if not p.exists():
            p.write_bytes(_get(f"{BASE_URL}/{name}"))
        df, _ = parse_rtsw_file(p, "swepam", status_max)
        parts.append(df["Vp"])
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.index = pd.DatetimeIndex(s.index).tz_convert("UTC")
    return s.asfreq("1h")


def scores(y, p):
    ok = np.isfinite(y) & np.isfinite(p)
    if not ok.any():
        return {"n": 0}
    e = p[ok] - y[ok]
    return {"n": int(ok.sum()), "MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "bias": float(e.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shadow", default=str(RESULTS / "shadow"))
    ap.add_argument("--out", default=None, help="default <shadow>/score")
    a = ap.parse_args()
    out = Path(a.out or Path(a.shadow) / "score")
    work = out / "ace"
    work.mkdir(parents=True, exist_ok=True)
    fc = find_forecasts(a.shadow)
    if not fc:
        raise SystemExit(f"no forecasts in {a.shadow}")
    now = pd.Timestamp.now(tz="UTC")
    t_first = min(r["t0"] for r in fc) - pd.Timedelta(days=28)
    months = pd.period_range(t_first.tz_localize(None).to_period("M"), now.tz_localize(None).to_period("M"), freq="M")
    for f in work.glob("*.txt"):                      # files are rewritten every hour (and the previous month keeps
        f.unlink()                                    # growing until it ends): never reuse a cached copy (bug, 2 Nov)
    obs = {k: observed(months, work, sm) for k, sm in (("obs_s0", 0), ("obs_s8", 8))}
    print(f"observed ACE up to {obs['obs_s8'].last_valid_index()} (downloaded {now:%Y-%m-%d %H:%M} UTC); "
          f"{len(fc)} shadow forecasts", flush=True)

    rows = []
    for r in fc:
        t0 = r["t0"]
        times = t0 + pd.to_timedelta(np.arange(1, H + 1), "h")
        ref = obs["obs_s8"]                              # status <= 8, as the adopted s8 candidate reads ACE
        past = ref[ref.index <= t0 - pd.Timedelta(hours=2)].dropna()
        pers = float(past.iloc[-1]) if len(past) else np.nan
        rec = ref.reindex(times - pd.Timedelta(days=27)).to_numpy()
        for k in range(H):
            rows.append({"t0": t0, "variant": r["variant"], "system": r["system"], "lead": k + 1, "time": times[k],
                         "obs_s0": obs["obs_s0"].get(times[k], np.nan), "obs_s8": obs["obs_s8"].get(times[k], np.nan),
                         "forecast": r["forecast"][k], "persistence": pers, "recurrence27": rec[k]})
    S = pd.DataFrame(rows)
    S.to_csv(out / "series.csv", index=False)

    sc = []
    for tgt in ("obs_s0", "obs_s8"):
        for t0, g in list(S.groupby("t0")) + [("all", S)]:
            for band, (lo, hi) in BANDS.items():
                gb = g[(g.lead >= lo) & (g.lead <= hi)]
                for m in ("forecast", "persistence", "recurrence27"):
                    row = {"target": tgt, "t0": str(t0), "leads": band, "system": m,
                           **scores(gb[tgt].to_numpy(float), gb[m].to_numpy(float))}
                    if t0 == "all" and band == "1-72" and row["n"]:
                        ok = np.isfinite(gb[tgt]) & np.isfinite(gb[m])
                        row["TIMSE_pooled"] = float(timse(gb[tgt][ok].to_numpy(), gb[m][ok].to_numpy()))
                    sc.append(row)
    D = pd.DataFrame(sc)
    D.to_csv(out / "scores.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nobserved vs forecast every 6 h (km/s; obs = status <= 8, * = that hour is status 1-8):")
    for t0, g in S.groupby("t0"):
        g = g[g.lead % 6 == 0]
        cells = []
        for _, x in g.iterrows():
            o = "  -  " if not np.isfinite(x.obs_s8) else f"{x.obs_s8:5.0f}" + ("*" if not np.isfinite(x.obs_s0) else "")
            cells.append(f"{x.lead:2d}h {o}/{x.forecast:4.0f}")
        print(f"  t0 {t0:%d %H:%M}: " + "  ".join(cells))
    show = D[D.n > 0].pivot_table(index=["target", "t0", "leads"], columns="system", values="MAE").round(1)
    print("\nMAE (km/s) by issue time and lead band (forecast vs persistence vs 27-day recurrence):")
    print(show.to_string())
    pooled = D[(D.t0 == "all") & (D.leads == "1-72")][["target", "system", "n", "MAE", "RMSE", "bias", "TIMSE_pooled"]]
    print("\npooled, all leads observed so far:")
    print(pooled.round(1).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    t0s = sorted(S.t0.unique())
    fig, axes = plt.subplots(len(t0s), 1, figsize=(9, 2.4 * len(t0s)), sharex=True, squeeze=False)
    for ax, t0 in zip(axes[:, 0], t0s):
        g = S[S.t0 == t0]
        ax.plot(g.lead, g.obs_s8, color=INK, lw=2, label="ACE observed (status ≤ 8)")
        bad = g[np.isfinite(g.obs_s8) & ~np.isfinite(g.obs_s0)]
        ax.plot(bad.lead, bad.obs_s8, "o", ms=4, mfc="white", mec=INK, label="hour flagged status 1–8")
        ax.plot(g.lead, g.forecast, color=COLORS["forecast"], lw=2, label="shadow forecast")
        ax.plot(g.lead, g.persistence, color=COLORS["persistence"], lw=1.5, ls="--", label="persistence")
        ax.plot(g.lead, g.recurrence27, color=COLORS["recurrence27"], lw=1.5, ls=":", label="27-day recurrence")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_ylabel("km/s")
        ax.set_title(f"t0 {pd.Timestamp(t0):%Y-%m-%d %H:%M} UTC ({g.variant.iloc[0]}, system {g.system.iloc[0]})",
                     loc="left", fontsize=9, color=INK)
    axes[0, 0].legend(loc="upper left", ncol=3, frameon=False, fontsize=8)
    axes[-1, 0].set_xlabel("hours after t0 (lead)")
    axes[-1, 0].set_xlim(0, H + 1)
    fig.tight_layout()
    fig.savefig(out / "shadow_series.png", dpi=150)

    E = S.assign(**{f"err_{m}": (S[m] - S.obs_s8).abs() for m in ("forecast", "persistence", "recurrence27")})
    by = E.groupby("lead")[[f"err_{m}" for m in ("forecast", "persistence", "recurrence27")]].mean()
    fig, ax = plt.subplots(figsize=(9, 3))
    for m, ls in (("forecast", "-"), ("persistence", "--"), ("recurrence27", ":")):
        ax.plot(by.index, by[f"err_{m}"], color=COLORS[m], lw=2, ls=ls, label=m)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("hours after t0 (lead)")
    ax.set_ylabel("mean |error| (km/s)")
    ax.set_title(f"Mean absolute error vs ACE (status ≤ 8), {len(t0s)} issue times", loc="left", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "shadow_error_by_lead.png", dpi=150)
    print("\n->", out, "(series.csv, scores.csv, shadow_series.png, shadow_error_by_lead.png)")


if __name__ == "__main__":
    main()
