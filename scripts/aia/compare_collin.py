#!/usr/bin/env python3
"""Exp X2 - our coronal-hole masks vs the published Inceoglu et al. 2022 maps of Collin et al. 2024.

Reference: Collin et al. 2024, GFZ doi:10.5880/GFZ.2.7.2024.001, "1_segmentation_maps": monthly pickles
[maps (n, 200, 200) float, dates (n,) datetime], hourly 2010-06 -> 2024-06, k-means 193 + 211 (Inceoglu
2022), binary maps downsampled and cropped to the solar disk; curation = removal of maps with outlying
total area + pixel interpolation of the gaps (Data Description v2.0).

For sampled synoptic targets at 11:40 UT (with 171 + HMI) it runs our extractors (src/swp/aia/features.py)
and compares each mask with the reference map of the nearest hour (12:00 UT):
  area_<ex>, area_ref   % of the disk pixels with r < 0.95 (same pixels for both)
  iou_<ex>, prec_<ex>, rec_<ex>   overlap with the reference (precision: share of our CH pixels the
                        reference also marks; recall: share of the reference CH pixels we mark)
Grid assumption, checked by the script: the 200 x 200 crop spans the disk diameter (centre 99.5, radius
100 px) and has the same row order as our arrays. All 4 flips are scored on the first dates and the best
one is used; the scores are printed.

    srun -p mit_quicktest -c 8 --mem=16G -t 00:15:00 python scripts/aia/compare_collin.py --per-year 12
Output: per-year means on stdout, every row in $SWP_RESULTS/ch_qc/compare_collin.csv and a few
$SWP_RESULTS/ch_qc/collin_<date>.png (reference vs our kmunet and ca).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
from functools import lru_cache  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "aia"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from swp.aia.features import process_target  # noqa: E402
from swp.aia.image import read_fits, solar_radius_px  # noqa: E402
from swp.paths import DATA, RESULTS  # noqa: E402

EXTRACTORS = ("th", "kmunet", "ca", "chm", "vote")
N_REF, R_REF = 200, 100.0
FLIPS = {"none": lambda a: a, "ud": np.flipud, "lr": np.fliplr, "both": lambda a: a[::-1, ::-1]}
REF_DIR = [None]
_C = (np.arange(N_REF) - (N_REF - 1) / 2) / R_REF
R_GRID = np.hypot(_C[None, :], _C[:, None])          # r (R_sun) of each reference cell, under the assumption


@lru_cache(maxsize=4)
def ref_month(ym):
    f = next(Path(REF_DIR[0]).rglob(f"{ym}.pickle"), None)
    if f is None:
        return None
    maps, dates = pickle.load(open(f, "rb"))
    return np.asarray(maps), pd.to_datetime(list(dates))


def ref_map(t):
    """Reference map of the hour nearest to t (None if missing)."""
    t = pd.Timestamp(str(t)).round("h")
    m = ref_month(f"{t:%Y-%m}")
    if m is None:
        return None
    maps, dates = m
    i = np.flatnonzero(dates == t)
    return (maps[i[0]] > 0.5) if i.size else None


def to_ref_grid(mask, hdr, sub=4):
    """Our 1024^2 mask -> fraction on the 200 x 200 reference grid (sub x sub samples per cell),
    plus r (R_sun) of each reference cell."""
    cdelt = float(hdr.get("CDELT1", 2.4))
    x0 = float(hdr.get("CRPIX1", 512.5)) - 1 - float(hdr.get("CRVAL1", 0.0)) / cdelt
    y0 = float(hdr.get("CRPIX2", 512.5)) - 1 - float(hdr.get("CRVAL2", 0.0)) / cdelt
    rp = solar_radius_px(hdr, cdelt)
    o = (np.arange(sub) + 0.5) / sub - 0.5
    j = (np.arange(N_REF)[:, None] + o[None, :]).ravel()               # fine grid along one axis
    u = (j - (N_REF - 1) / 2) / R_REF                                  # R_sun units
    X = np.clip(np.rint(x0 + u[None, :] * rp).astype(int), 0, mask.shape[1] - 1)
    Y = np.clip(np.rint(y0 + u[:, None] * rp).astype(int), 0, mask.shape[0] - 1)
    fine = mask[Y, X].astype(float).reshape(N_REF, sub, N_REF, sub).mean(axis=(1, 3))
    return fine, R_GRID


def compare(item):
    t, paths = item
    try:
        ref = ref_map(t)
        if ref is None:
            return {"target_utc": t, "error": "no reference map"}
        f, masks, (I193, geo) = process_target(paths, with_masks=True)
        _, hdr = read_fits(paths[193])
        out = {"target_utc": t, "error": ""}
        disk = None
        grids = {}
        for ex in EXTRACTORS:
            if masks.get(ex) is None:
                continue
            g, r = to_ref_grid(masks[ex], hdr)
            grids[ex] = g > 0.5
            disk = r < 0.95
        out["ref_r_max"] = float(np.percentile(R_GRID[ref], 99.5)) if ref.any() else np.nan
        out["_grids"] = grids
        out["_ref"] = ref
        out["_disk"] = disk
        out["_I193"] = I193
        return out
    except Exception as e:  # noqa: BLE001
        return {"target_utc": t, "error": f"{type(e).__name__}: {e}"[:200]}


def scores(ref, ours, disk):
    a, b = ref & disk, ours & disk
    inter, union = (a & b).sum(), (a | b).sum()
    n = disk.sum()
    return {"area_ref": 100 * a.sum() / n, "area": 100 * b.sum() / n, "iou": inter / union if union else np.nan,
            "prec": inter / b.sum() if b.sum() else np.nan, "rec": inter / a.sum() if a.sum() else np.nan}


def qc_png(path, t, ref, grids, I193):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6), dpi=100)
    ax[0].imshow(np.log10(np.clip(I193, 0.05, 20)), origin="lower", cmap="gray", vmin=-1.2, vmax=1.0)
    ax[0].set_title(f"{t} UT 193 A (ours, 1024)", fontsize=9)
    for a, ex in zip(ax[1:], ("kmunet", "ca")):
        a.imshow(ref, origin="lower", cmap="Greys", vmin=0, vmax=1.6)
        if ex in grids:
            a.contour(grids[ex].astype(float), levels=[0.5], colors="red", linewidths=0.8)
        a.set_title(f"reference (grey) vs our {ex} (red)", fontsize=9)
    for a in ax:
        a.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    from extract_features import targets_for_year
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, default=DATA / "collin2024")
    ap.add_argument("--years", default="2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023")
    ap.add_argument("--per-year", type=int, default=12)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--out", type=Path, default=RESULTS / "ch_qc" / "compare_collin.csv")
    a = ap.parse_args()
    REF_DIR[0] = str(a.ref)
    rng = np.random.default_rng(0)
    items = []
    for y in [int(v) for v in a.years.split(",")]:
        tg = {t: p for t, p in targets_for_year(DATA / "aia_synoptic", y).items()
              if t.endswith("T11:40") and 171 in p and "hmi" in p}
        ts = sorted(tg)
        for t in sorted(str(v) for v in rng.choice(ts, min(a.per_year, len(ts)), replace=False)):
            items.append((t, tg[t]))                     # plain str: numpy.str_ breaks pandas 3
    with Pool(a.workers) as pool:
        res = pool.map(compare, items)
    ok = [r for r in res if r.get("error") == ""]
    print(f"{len(ok)} targets compared, {len(res) - len(ok)} without result")
    for r in [r for r in res if r.get("error")][:5]:
        print("  ", r["target_utc"], r["error"])
    if not ok:
        return
    # orientation of the reference grid: best mean IoU of ca (the boundary-following extractor)
    flip_iou = {k: np.nanmean([scores(f(r["_ref"]), r["_grids"]["ca"], r["_disk"])["iou"] for r in ok if "ca" in r["_grids"]])
                for k, f in FLIPS.items()}
    best = max(flip_iou, key=flip_iou.get)
    print("orientation check, mean IoU of ca vs reference:", {k: round(v, 3) for k, v in flip_iou.items()}, "-> using", best)
    print("99.5th percentile of r of the reference CH pixels (should be <= ~1.0 if the crop spans the disk):",
          round(float(np.nanmedian([r["ref_r_max"] for r in ok])), 3))
    rows = []
    for k, r in enumerate(ok):
        ref = FLIPS[best](r["_ref"])
        row = {"target_utc": r["target_utc"]}
        for ex, g in r["_grids"].items():
            s = scores(ref, g, r["_disk"])
            row["area_ref"] = s["area_ref"]
            row.update({f"area_{ex}": s["area"], f"iou_{ex}": s["iou"], f"prec_{ex}": s["prec"], f"rec_{ex}": s["rec"]})
        rows.append(row)
        if k % max(1, len(ok) // 6) == 0:
            qc_png(RESULTS / "ch_qc" / f"collin_{r['target_utc'][:10].replace('-', '')}.png", r["target_utc"], ref, r["_grids"], r["_I193"])
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    df["year"] = df.target_utc.str[:4]
    pd.set_option("display.width", 250)
    cols = ["area_ref"] + [f"{m}_{ex}" for m in ("area", "iou", "prec", "rec") for ex in EXTRACTORS if f"{m}_{ex}" in df]
    print(df.groupby("year")[cols].mean().round(2).T.to_string())
    print("\nall years:")
    print(df[cols].mean().round(3).to_string())
    print("->", a.out, "and", RESULTS / "ch_qc" / "collin_*.png")


if __name__ == "__main__":
    main()
