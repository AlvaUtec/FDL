#!/usr/bin/env python3
"""Exp X2 / km - resolve the open points of Inceoglu et al. 2022 against their own published output.

Our first km marks ~33 % of the disk; the Inceoglu maps published by Collin et al. 2024 mark ~4 %
(scripts/aia/compare_collin.py). The paper leaves three things unspecified; we try only those:
  peak       contrast window from the "brighter" or the "taller" Gaussian of the histogram
  domain     pixels histogrammed and clustered: "inner" (r < 0.95), "disk" (r < 1), "image" (whole frame)
  composite  "2d" pixel vectors (193, 211) or "mean" of the two contrast-stretched channels
Everything else is the paper: log intensities, mu +- 4 sigma window, k-means k = 3, darkest cluster,
objects < 200 px removed, closing r = 2 (src/swp/aia/extractors.kmeans_2cc). The variant is chosen by
mean IoU with the reference on 2011-2016 and checked on 2017-2023 (never used to choose).

    srun -p mit_quicktest -c 8 --mem=16G -t 00:15:00 python scripts/aia/km_variants.py --per-year 10
Output: $SWP_RESULTS/ch_qc/km_variants.csv (one row per date and variant), summary on stdout,
$SWP_RESULTS/ch_qc/km_best_<date>.png for the chosen variant.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import itertools  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "aia"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import compare_collin as CC  # noqa: E402
from swp.aia import extractors as E  # noqa: E402
from swp.aia.image import prep_euv, read_fits  # noqa: E402
from swp.paths import DATA, RESULTS  # noqa: E402

VARIANTS = [dict(peak=p, domain=d, composite=c) for p, d, c in
            itertools.product(("brighter", "taller"), ("inner", "disk", "image"), ("2d", "mean"))]


def vname(v):
    return f"{v['peak']}/{v['domain']}/{v['composite']}"


def full_frame(data, hdr, I_disk, geo):
    """Whole-frame relative intensity: our limb-corrected disk, raw DN/s / disk median off the limb."""
    exp = float(hdr.get("EXPTIME", 1.0)) or 1.0
    dns = np.where(np.isfinite(data) & (data > 0), data / exp, np.nan)
    on = np.isfinite(geo[0])
    med = float(np.nanmedian(dns[on]))
    return np.where(on, I_disk, dns / med).astype(np.float32)


def run(item):
    t, paths = item
    try:
        ref = CC.ref_map(t)
        if ref is None:
            return []
        d193, h193 = read_fits(paths[193])
        I193, geo, _ = prep_euv(d193, h193)
        d211, h211 = read_fits(paths[211])
        I211, _, _ = prep_euv(d211, h211, geo)
        full = (full_frame(d193, h193, I193, geo), full_frame(d211, h211, I211, geo))
        rows = []
        for v in VARIANTS:
            m = E.kmeans_2cc(I193, I211, geo, full=full, **v)
            g, r = CC.to_ref_grid(m, h193)
            s = CC.scores(ref, g > 0.5, r < 0.95)
            rows.append({"target_utc": t, "variant": vname(v), **s})
        return rows
    except Exception as e:  # noqa: BLE001
        return [{"target_utc": t, "variant": "error", "error": f"{type(e).__name__}: {e}"[:200]}]


def qc(t, paths, v, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = CC.ref_map(t)
    d193, h193 = read_fits(paths[193]); I193, geo, _ = prep_euv(d193, h193)
    d211, h211 = read_fits(paths[211]); I211, _, _ = prep_euv(d211, h211, geo)
    full = (full_frame(d193, h193, I193, geo), full_frame(d211, h211, I211, geo))
    m_old = E.kmeans_2cc(I193, I211, geo)
    m_new = E.kmeans_2cc(I193, I211, geo, full=full, **v)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6), dpi=100)
    ax[0].imshow(np.log10(np.clip(I193, 0.05, 20)), origin="lower", cmap="gray", vmin=-1.2, vmax=1.0)
    ax[0].set_title(f"{t} UT 193 A", fontsize=9)
    for a, m, title in ((ax[1], m_old, "first km (brighter/inner/2d)"), (ax[2], m_new, f"chosen km ({vname(v)})")):
        a.imshow(ref, origin="lower", cmap="Greys", vmin=0, vmax=1.6)
        a.contour((CC.to_ref_grid(m, h193)[0] > 0.5).astype(float), levels=[0.5], colors="red", linewidths=0.8)
        a.set_title(f"reference (grey) vs {title} (red)", fontsize=9)
    for a in ax:
        a.axis("off")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    from extract_features import targets_for_year
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, default=DATA / "collin2024")
    ap.add_argument("--per-year", type=int, default=10)
    ap.add_argument("--train", default="2011-2016")
    ap.add_argument("--check", default="2017-2023")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--out", type=Path, default=RESULTS / "ch_qc" / "km_variants.csv")
    a = ap.parse_args()
    CC.REF_DIR[0] = str(a.ref)
    span = lambda s: list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1))  # noqa: E731
    train, check = span(a.train), span(a.check)
    rng = np.random.default_rng(1)
    items = {}
    for y in train + check:
        tg = {t: p for t, p in targets_for_year(DATA / "aia_synoptic", y, hmi_fill=False).items() if t.endswith("T11:40")}
        ts = sorted(tg)
        for t in sorted(str(v) for v in rng.choice(ts, min(a.per_year, len(ts)), replace=False)):
            items[t] = tg[t]
    with Pool(a.workers) as pool:
        rows = [r for rs in pool.map(run, list(items.items())) for r in rs]
    df = pd.DataFrame(rows)
    err = df[df.variant == "error"] if len(df) else df
    if len(err):
        print(len(err), "targets failed, e.g.", err.iloc[0].to_dict())
    df = df[df.variant != "error"].copy()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    df["year"] = df.target_utc.str[:4].astype(int)
    df["set"] = np.where(df.year.isin(train), "train", "check")
    print(f"{df.target_utc.nunique()} dates ({(df.set == 'train').sum() // len(VARIANTS)} train, "
          f"{(df.set == 'check').sum() // len(VARIANTS)} check); reference area mean {df.groupby('target_utc').area_ref.first().mean():.2f} %")
    tab = df.pivot_table(index="variant", columns="set", values=["iou", "area", "prec", "rec"], aggfunc="mean")
    tab = tab.sort_values(("iou", "train"), ascending=False).round(3)
    pd.set_option("display.width", 250)
    print(tab.to_string())
    best = tab.index[0]
    print("\nchosen on train:", best)
    print("by year (chosen variant):")
    print(df[df.variant == best].groupby("year")[["area_ref", "area", "iou", "prec", "rec"]].mean().round(2).to_string())
    v = dict(zip(("peak", "domain", "composite"), best.split("/")))
    for t in sorted(items)[:: max(1, len(items) // 3)][:3]:
        qc(t, items[t], v, RESULTS / "ch_qc" / f"km_best_{t[:10].replace('-', '')}.png")
    print("->", a.out, "and", RESULTS / "ch_qc" / "km_best_*.png")


if __name__ == "__main__":
    main()
