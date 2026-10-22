#!/usr/bin/env python3
"""Exp X2 - coronal-hole features from several extractors for every downloaded target time.

    python scripts/aia/extract_features.py --year 2015            # Slurm array task (8 CPUs)
    python scripts/aia/extract_features.py --year 2015 --limit 12 # quick test (first 12 target times)
    python scripts/aia/extract_features.py --summary              # rows, coverage and mean CH area per year

Input   $SWP_DATA/aia_synoptic/index/index_<YYYY>.csv + the FITS it lists (scripts/aia/download_synoptic.py)
        193 and 211 are required; 171 enables the CHIMERA-like extractor, 'hmi' the magnetic checks.
        kmunet weights: $SWP_KMUNET or $SWP_RESULTS/km_unet/unet.pt (required).
Output  $SWP_DATA/ch_features/ch_<YYYY>.parquet   one row per target time (src/swp/aia/features.py)
        $SWP_RESULTS/ch_qc/<YYYYMM>.png           first full target (193+211+171+HMI) of each month,
                                                  193 A with the mask of every extractor
Resumable: target times already processed with all their inputs are skipped.
"""
import os

# Parallelism comes from the process pool: one BLAS/OpenMP thread per worker. OpenBLAS also aborts
# when it sees more than 128 cores (Engaging login nodes), so set this before numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from swp.aia import degradation as DG  # noqa: E402
from swp.aia import unet as UNET  # noqa: E402
from swp.aia.features import process_target  # noqa: E402
from swp.paths import DATA, RESULTS  # noqa: E402

COLORS = {"th": "yellow", "kmunet": "cyan", "ca": "magenta", "chm": "lime", "vote": "red"}


HMI_MAX_AGE_H = 7      # HMI was downloaded at 11:40 / 23:40: the 05:40 / 17:40 targets use the one 6 h older


def _index(src, year):
    f = src / "index" / f"index_{year}.csv"
    if not f.exists():
        return None
    idx = pd.read_csv(f, dtype={"wave": str})
    return idx[idx.status.isin(["ok", "cached"]) & idx.file.notna()]


def targets_for_year(src, year, hmi_fill=True):
    """{target_utc: {193, 211, 171?, 'hmi'?: path}}. Targets without their own magnetogram get the latest
    earlier one within HMI_MAX_AGE_H (never a later one: it would not exist yet in live use)."""
    idx = _index(src, year)
    if idx is None:
        raise FileNotFoundError(f"{src / 'index' / f'index_{year}.csv'} not found (download first)")
    out = {}
    for t, g in idx.groupby("target_utc"):
        d = {}
        for _, r in g.iterrows():
            key = "hmi" if r.wave == "hmi" else int(r.wave)
            p = src / r.file
            if p.exists():
                d[key] = str(p)
        if 193 in d and 211 in d:
            out[t] = d
    if hmi_fill:
        hm = pd.concat([i for i in (_index(src, y) for y in (year - 1, year)) if i is not None])
        hm = hm[hm.wave == "hmi"]
        hm = hm.assign(_t=pd.to_datetime(hm.target_utc)).sort_values("_t")
        hm = hm[[(src / f).exists() for f in hm.file]]
        times, files = hm._t.to_numpy(), hm.file.to_numpy()
        for t, d in out.items():
            if "hmi" in d or not len(times):
                continue
            tt = np.datetime64(pd.Timestamp(t))
            i = np.searchsorted(times, tt, side="right") - 1
            if i >= 0 and (tt - times[i]) <= np.timedelta64(HMI_MAX_AGE_H, "h"):
                d["hmi"] = str(src / files[i])
    return out


DEGR = None                                     # correction table path, set in main()


def work(item):
    t, paths = item
    try:
        f = process_target(paths, degr_table=DEGR)
        f["target_utc"] = t
        f["error"] = ""
        return f
    except Exception as e:  # noqa: BLE001
        return {"target_utc": t, "error": f"{type(e).__name__}: {e}"[:200]}


def qc_png(t, paths, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, masks, (I193, geo) = process_target(paths, with_masks=True, degr_table=DEGR)
    fig, ax = plt.subplots(figsize=(7, 7), dpi=110)
    ax.imshow(np.log10(np.clip(I193, 0.05, 20)), origin="lower", cmap="gray", vmin=-1.2, vmax=1.0)
    handles = []
    for ex, m in masks.items():
        if m is None or not m.any():
            continue
        ax.contour(m.astype(float), levels=[0.5], colors=COLORS[ex], linewidths=0.7)
        handles.append(plt.Line2D([], [], color=COLORS[ex], label=f"{ex} {100 * f[ex + '_frac']:.1f}%"))
    ax.legend(handles=handles, loc="lower left", fontsize=7, framealpha=0.6)
    ax.set_title(f"{t} UT  ·  193 A  ·  171: {bool(f['has171'])}  HMI: {bool(f['hashmi'])}", fontsize=8)
    ax.axis("off")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def summary(out_dir):
    files = sorted(out_dir.glob("ch_*.parquet"))
    if not files:
        print("no feature files in", out_dir); return
    print(f"{'year':6s} {'targets':>8s} {'errors':>7s} {'w/171':>6s} {'w/HMI':>6s}   mean CH area (% hemisphere): "
          f"{'th':>6s} {'kmunet':>6s} {'ca':>6s} {'chm':>6s} {'vote':>6s}")
    for f in files:
        d = pd.read_parquet(f)
        ok = d[d.error == ""]
        m = [100 * ok[f"{e}_frac"].mean() if f"{e}_frac" in ok else np.nan for e in ("th", "kmunet", "ca", "chm", "vote")]
        print(f"{f.stem[-4:]:6s} {len(d):8d} {int((d.error != '').sum()):7d} {int(ok.has171.sum()):6d} "
              f"{int(ok.hashmi.sum()):6d}   {'':27s}" + " ".join(f"{x:6.2f}" for x in m))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    ap.add_argument("--src", type=Path, default=DATA / "aia_synoptic")
    ap.add_argument("--out", type=Path, default=DATA / "ch_features")
    ap.add_argument("--qc", type=Path, default=RESULTS / "ch_qc")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--degr-table", type=Path, default=DATA / "aia_correction" / DG.TABLE_NAME,
                    help="AIA correction table (scripts/aia/get_correction_table.py); without it the "
                         "absolute-brightness features are NaN, the masks do not change")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary(a.out); return
    if a.year is None:
        ap.error("--year is required (or --summary)")
    if not os.path.exists(UNET.model_path()):
        raise SystemExit(f"no kmunet weights at {UNET.model_path()} (train them with slurm/aia/04_km_unet.sh "
                         "or set SWP_KMUNET); without them the kmunet and vote features would be NaN / 2-of-2")
    global DEGR
    DEGR = str(a.degr_table) if a.degr_table.exists() else None
    if DEGR is None:
        print(f"WARNING: no correction table at {a.degr_table}: logmed* features will be NaN", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out / f"ch_{a.year}.parquet"
    old = pd.read_parquet(dest) if dest.exists() else pd.DataFrame(columns=["target_utc", "error"])
    tg = targets_for_year(a.src, a.year)
    # a target is done if it has no error and already used every input now on disk (171 / HMI may
    # arrive later than 193 / 211: those targets are processed again)
    prev = {r.target_utc: (r.has171, r.hashmi) for r in old[old.error == ""].itertuples()} if len(old) else {}
    done = {t for t, p in tg.items() if t in prev and prev[t][0] >= (171 in p) and prev[t][1] >= ("hmi" in p)}
    items = [(t, p) for t, p in sorted(tg.items()) if t not in done]
    items = items[: a.limit] if a.limit else items
    print(f"X2 CH features {a.year}: {len(items)} new target times ({len(done)} done), {a.workers} workers", flush=True)
    t0 = time.time()
    rows = []
    if items:
        with Pool(a.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(work, items, chunksize=4), 1):
                rows.append(r)
                if i % 200 == 0:
                    print(f"  {i}/{len(items)} {time.time() - t0:.0f} s", flush=True)
    new = pd.DataFrame(rows)
    redo = set(new.target_utc) if len(new) else set()
    df = pd.concat([old[(old.error == "") & ~old.target_utc.isin(redo)], new], ignore_index=True) if len(old) else new
    if len(df):
        df["t_obs"] = pd.to_datetime(df["t_obs"].astype(str).str.replace("Z", "", regex=False),
                                     utc=True, errors="coerce", format="ISO8601")
        df = df.sort_values("target_utc").reset_index(drop=True)
        df.to_parquet(dest, index=False)
    n_err = int((new.error != "").sum()) if len(new) else 0
    print(f"done in {time.time() - t0:.0f} s: {len(new)} processed, {n_err} errors -> {dest}")
    if n_err:
        print(new.loc[new.error != "", ["target_utc", "error"]].head(10).to_string(index=False))
    seen = set()
    for t, p in sorted(tg.items()):                               # QC: first full target per month
        ym = t[:7].replace("-", "")
        out = a.qc / f"{ym}.png"
        if ym in seen or out.exists() or not (171 in p and "hmi" in p):
            continue
        seen.add(ym)
        try:
            qc_png(t, p, out)
        except Exception as e:  # noqa: BLE001
            print("qc failed", t, e)
    print("QC images ->", a.qc)


if __name__ == "__main__":
    main()
