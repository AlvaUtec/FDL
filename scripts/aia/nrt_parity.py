#!/usr/bin/env python3
"""Live readiness of the image features (X7, 24 Oct): do the NRT images give the same features as
the final archive the models were trained and tested on, and what is live right now?

The training / test features come from the final AIA synoptic archive (~8 days behind) and the
definitive HMI magnetograms; the live container only has the NRT trees of jsoc1 (AIA synoptic NRT
kept since 2024-12-20, hmi.M_720s_nrt). Two modes:

  --live     latest NRT 193 / 211 / 171 image and HMI magnetogram on jsoc1 and their age now.
  (default)  parity: for target times in [--start, --end] whose images came from the final tree,
             download the NRT image of the same observation, run process_target on both and
             compare: features (difference in units of the 2010-2016 spread), kmunet mask IoU, and the
             change in the forecast of the candidate's Ridge (--config, default x3_kmunet) if the lag 0-6 d
             image features of a t0 moved by that difference (all lags at once: worst case, km/s).
             Also the forecast change when the HMI features are missing (imputed with the train median),
             i.e. what happens live if no magnetogram arrives.

    python scripts/aia/nrt_parity.py --live
    python scripts/aia/nrt_parity.py --start 2026-09-01 --end 2026-10-14 --n 60 --workers 6
Output: $SWP_RESULTS/nrt_parity/parity_targets.csv, parity_features.csv, parity_ridge.csv + summary.
NRT files go to $SWP_DATA/aia_nrt_parity (separate from the training archive).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "aia"))
sys.path.insert(0, str(ROOT / "scripts" / "trained"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import download_synoptic as DS  # noqa: E402
from swp.paths import DATA, RESULTS  # noqa: E402

HOST = "jsoc1.stanford.edu"
NAME_T = re.compile(r"(\d{8})_(\d{4,6})")
EX = "kmunet"
FEATS = [f"{EX}_{c}" for c in ["frac", "frac_low", "frac_cm15", "lat_cm30", "largest", "dark", "br_mean",
                               "imbalance"]] + [f"{EX}_lon{a:+d}" for a in range(-60, 60, 10)] + \
        ["logI193_mean", "bright_cm30", "ca_frac", "chm_frac", "vote_frac", "th_frac"]
MAG = [f"{EX}_br_mean", f"{EX}_imbalance"]


def t_of(name):
    ymd, hms = NAME_T.search(name).groups()
    hms = hms + "00" if len(hms) == 4 else hms
    return datetime.strptime(ymd + hms, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)


def nrt_aia(t_ref, wave, tol_min=6):
    """NRT synoptic file closest to t_ref (the final image's time) within tol_min: (name, url) or None."""
    base = f"https://{HOST}/data/aia/synoptic/nrt"
    found = []
    for h in sorted({(t_ref + timedelta(minutes=d)).replace(minute=0, second=0) for d in (-tol_min, 0, tol_min)}):
        url = f"{base}/{h:%Y/%m/%d}/H{h:%H}00/"
        st, files = DS.list_dir(url)
        found += [(abs((t - t_ref).total_seconds()), name, url) for (t, w), name in files.items() if w == wave]
    found = [f for f in found if f[0] <= tol_min * 60]
    return (min(found)[1], min(found)[2]) if found else None


def hmi_files(day):
    """All HMI 1k file names of one day folder (definitive and _nrt), with their URL."""
    url = f"https://{HOST}/data/hmi/fits/{day:%Y/%m/%d}/"
    st, data = DS.http(url)
    if st != 200:
        return url, []
    return url, [m[0] for m in DS._HMI.findall(data.decode("utf-8", "replace"))]


def nrt_hmi(t_ref, tol_min=30):
    best = None
    for d in sorted({(t_ref - timedelta(hours=1)).date(), t_ref.date(), (t_ref + timedelta(hours=1)).date()}):
        url, names = hmi_files(d)
        for n in names:
            if "_nrt" in n:
                dt = abs((t_of(n) - t_ref).total_seconds())
                if dt <= tol_min * 60 and (best is None or dt < best[0]):
                    best = (dt, n, url)
    return (best[1], best[2]) if best else None


def fetch(name, url, out):
    dest = out / name
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest
    st, data = DS.http(url + name)
    if st != 200 or len(data) < 100_000:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def live():
    now = datetime.now(timezone.utc)
    print(f"now {now:%Y-%m-%d %H:%M} UTC  ·  host {HOST}")
    base = f"https://{HOST}/data/aia/synoptic/nrt"
    for wave in (193, 211, 171, 304):
        latest = None
        for k in range(0, 6):
            h = (now - timedelta(hours=k)).replace(minute=0, second=0, microsecond=0)
            st, files = DS.list_dir(f"{base}/{h:%Y/%m/%d}/H{h:%H}00/")
            ts = [t for (t, w) in files if w == wave]
            if ts:
                latest = max(ts)
                break
        age = f"{(now - latest).total_seconds() / 60:6.0f} min" if latest else "  none in the last 6 h"
        print(f"  AIA {wave:4d}  latest NRT {latest:%Y-%m-%d %H:%M:%S}  age {age}" if latest else f"  AIA {wave:4d} {age}")
    for kind in ("_nrt", "definitive"):
        ts = []
        for d in (now.date(), (now - timedelta(days=1)).date(), (now - timedelta(days=2)).date()):
            ts += [t_of(n) for n in hmi_files(d)[1] if (("_nrt" in n) == (kind == "_nrt"))]
        if ts:
            t = max(ts)
            print(f"  HMI {kind:10s} latest {t:%Y-%m-%d %H:%M}  age {(now - t).total_seconds() / 3600:5.1f} h  "
                  f"({len(ts)} files in 3 days)")
        else:
            print(f"  HMI {kind:10s} none in the last 3 days")


def final_targets(src, start, end):
    rows = []
    for y in range(start.year, end.year + 1):
        f = src / "index" / f"index_{y}.csv"
        if f.exists():
            rows.append(pd.read_csv(f, dtype={"wave": str}))
    idx = pd.concat(rows)
    idx = idx[idx.status.isin(["ok", "cached"]) & idx.file.notna()]
    idx["_t"] = pd.to_datetime(idx.target_utc, utc=True)
    idx = idx[(idx._t >= start) & (idx._t <= end + timedelta(days=1))]
    out = {}
    for t, g in idx.groupby("target_utc"):
        d = {("hmi" if r.wave == "hmi" else int(r.wave)): r for r in g.itertuples()}
        if all(k in d and d[k].tree == "final" for k in (193, 211)):
            out[t] = {k: src / r.file for k, r in d.items() if k == "hmi" or r.tree == "final"}
    return out


def one(item):
    from swp.aia.features import process_target
    t, pf, pn = item
    res = {"target_utc": t}
    try:
        ff, mf, _ = process_target({k: str(v) for k, v in pf.items()}, with_masks=True)
        fn, mn, _ = process_target({k: str(v) for k, v in pn.items()}, with_masks=True)
    except Exception as e:  # noqa: BLE001
        return {**res, "error": f"{type(e).__name__}: {e}"[:200]}
    a, b = mf.get(EX), mn.get(EX)
    if a is not None and b is not None and a.shape == b.shape:
        u = (a | b).sum()
        res["iou_kmunet"] = float((a & b).sum() / u) if u else 1.0
    for k in FEATS:
        res[f"{k}|final"], res[f"{k}|nrt"] = ff.get(k, np.nan), fn.get(k, np.nan)
    res["has171|final"], res["has171|nrt"] = ff.get("has171"), fn.get("has171")
    res["hashmi|final"], res["hashmi|nrt"] = ff.get("hashmi"), fn.get("hashmi")
    res["error"] = ""
    return res


def ridge_impact(cfg_path, T):
    """Change of the candidate Ridge forecast (km/s per lead) from the NRT-final feature differences
    (lags 0-6 d moved together) and from missing HMI features (imputed with the train median)."""
    import joblib
    from _common import D, load_cfg, run_dir, sub
    cfg = load_cfg(cfg_path)
    m = joblib.load(sub(cfg, "models", "ridge") / "model.joblib")
    names = D.load(run_dir(cfg) / "dataset")[1]["feature_names"]
    col = {n: i for i, n in enumerate(names)}
    lags = [f"_lag{L}d" for L in range(0, 7)]
    H = m.coef_.shape[0]
    rows = []
    for _, r in T.iterrows():
        dz_nrt = np.zeros(len(names))
        dz_mag = np.zeros(len(names))
        for k in FEATS:
            xf, xn = r.get(f"{k}|final"), r.get(f"{k}|nrt")
            for s in lags:
                j = col.get(k + s)
                if j is None:
                    continue
                if np.isfinite(xf) and np.isfinite(xn):
                    dz_nrt[j] = (xn - xf) / m.pre.sd[j]
                if k in MAG and np.isfinite(xf):
                    dz_mag[j] = (m.pre.med[j] - xf) / m.pre.sd[j]
        rows.append({"target_utc": r.target_utc, **{f"nrt_h{h + 1}": float(m.coef_[h] @ dz_nrt) for h in range(H)},
                     **{f"nohmi_h{h + 1}": float(m.coef_[h] @ dz_mag) for h in range(H)}})
    return pd.DataFrame(rows), cfg["run_name"], H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--start", default=None, help="default: 45 days ago")
    ap.add_argument("--end", default=None, help="default: 10 days ago (the final archive is ~8 days behind)")
    ap.add_argument("--n", type=int, default=60, help="target times sampled evenly in the window")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--config", default="configs/trained_x3_kmunet.yaml", help="candidate Ridge for the impact")
    a = ap.parse_args()
    if a.live:
        live()
        return
    now = datetime.now(timezone.utc)
    start = datetime.fromisoformat(a.start).replace(tzinfo=timezone.utc) if a.start else now - timedelta(days=45)
    end = datetime.fromisoformat(a.end).replace(tzinfo=timezone.utc) if a.end else now - timedelta(days=10)
    src, nout = DATA / "aia_synoptic", DATA / "aia_nrt_parity"
    tg = final_targets(src, start, end)
    keys = sorted(tg)
    if not keys:
        raise SystemExit(f"no final-tree targets between {start:%Y-%m-%d} and {end:%Y-%m-%d} in {src}/index")
    keys = [keys[i] for i in np.unique(np.linspace(0, len(keys) - 1, min(a.n, len(keys))).astype(int))]
    print(f"parity · {len(keys)} target times {keys[0]} -> {keys[-1]} · NRT files -> {nout}", flush=True)
    items, meta = [], []
    for t in keys:
        pf, pn, info = tg[t], {}, {"target_utc": t}
        for k, p in pf.items():
            tf = t_of(p.name)
            hit = nrt_hmi(tf) if k == "hmi" else nrt_aia(tf, k)
            if hit is None:
                info[f"nrt_{k}"] = "missing"
                continue
            f = fetch(hit[0], hit[1], nout / str(k))
            info[f"nrt_{k}"] = "ok" if f else "error"
            info[f"dt_{k}_s"] = (t_of(hit[0]) - tf).total_seconds()
            if f:
                pn[k] = f
        meta.append(info)
        if 193 in pn and 211 in pn:
            pf = {k: v for k, v in pf.items() if k in pn}          # same inputs on both sides
            items.append((t, pf, pn))
    M = pd.DataFrame(meta)
    print("NRT counterparts found:", {c: int((M[c] == "ok").sum()) for c in M if c.startswith("nrt_")},
          f"of {len(M)}", flush=True)
    if a.workers <= 1:
        res = [one(x) for x in items]
    else:
        with Pool(a.workers) as pool:
            res = pool.map(one, items)
    T = pd.DataFrame(res).merge(M, on="target_utc", how="left")
    od = RESULTS / "nrt_parity"
    od.mkdir(parents=True, exist_ok=True)
    T.to_csv(od / "parity_targets.csv", index=False)
    bad = T[T.error != ""]
    if len(bad):
        print(f"{len(bad)} targets failed, e.g. {bad.error.iloc[0]}")
    T = T[T.error == ""]
    if T.empty:
        raise SystemExit("no target processed")

    from swp.features.aia import load_table
    ref = load_table(DATA / "ch_features")
    ref = ref[(ref._t >= np.datetime64("2010-06-01").astype("datetime64[ns]").astype(np.int64))
              & (ref._t < np.datetime64("2017-01-01").astype("datetime64[ns]").astype(np.int64))]
    S = []
    np.seterr(divide="ignore", invalid="ignore")
    for k in FEATS:
        x, y = T[f"{k}|final"].to_numpy(float), T[f"{k}|nrt"].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        sd = float(np.nanstd(ref[k])) if k in ref else np.nan
        S.append({"feature": k, "n": int(ok.sum()), "mean_final": np.nanmean(x[ok]) if ok.any() else np.nan,
                  "mean_nrt": np.nanmean(y[ok]) if ok.any() else np.nan,
                  "mean_diff_sd": float(np.mean(y[ok] - x[ok]) / sd) if ok.any() else np.nan,
                  "mae_sd": float(np.mean(np.abs(y[ok] - x[ok])) / sd) if ok.any() else np.nan,
                  "max_abs_sd": float(np.max(np.abs(y[ok] - x[ok])) / sd) if ok.any() else np.nan,
                  "corr": float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 2 and np.std(x[ok]) > 0 else np.nan,
                  "n_only_final": int((np.isfinite(x) & ~np.isfinite(y)).sum())})
    S = pd.DataFrame(S)
    S.to_csv(od / "parity_features.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\nfeatures, NRT vs final ({len(T)} target times; differences in units of the 2010-2016 spread):")
    print(S.round(3).to_string(index=False))
    if "iou_kmunet" in T:
        q = T.iou_kmunet.quantile([0.1, 0.5]).to_numpy()
        print(f"\nkmunet mask IoU NRT vs final: median {q[1]:.3f}, 10th percentile {q[0]:.3f}, min {T.iou_kmunet.min():.3f}")
    for k in ("193", "211", "171", "hmi"):
        c = f"dt_{k}_s"
        if c in T:
            print(f"  {k}: NRT image vs final image time difference (s): median {T[c].abs().median():.0f}, max {T[c].abs().max():.0f}")
    try:
        R, run, H = ridge_impact(a.config, T)
        R.to_csv(od / "parity_ridge.csv", index=False)
        print(f"\nforecast change of {run}:ridge (km/s, |median| / 90th pct / max over target times):")
        for tag, lab in (("nrt", "NRT instead of final, lags 0-6 d"), ("nohmi", "no HMI (median imputed), lags 0-6 d")):
            for lo, hi in ((1, 24), (25, 48), (49, 72)):
                v = np.abs(R[[f"{tag}_h{h}" for h in range(lo, hi + 1)]].to_numpy()).max(1)
                print(f"  {lab:38s} leads {lo:2d}-{hi:2d}: {np.median(v):5.1f} / {np.quantile(v, 0.9):5.1f} / {v.max():5.1f}")
        print("  (multiply by the Ridge weight in the blend: 0.25 / 0.40 / 0.45 for 1-24 / 25-48 / 49-72 h)")
    except Exception as e:  # noqa: BLE001
        print("ridge impact skipped:", type(e).__name__, e)
    print("->", od)


if __name__ == "__main__":
    main()
