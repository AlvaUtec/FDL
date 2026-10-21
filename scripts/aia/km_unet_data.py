#!/usr/bin/env python3
"""Option B data: (synoptic 193 + 211 on the 200 x 200 disk grid, Inceoglu map of Collin et al. 2024).

For every downloaded target time of one year (4 per day at HH:40) with 193 and 211, the input is
swp.aia.unet.inputs (log10 relative intensity of both channels + disk indicator) and the label is the
reference map of the nearest hour (HH+1:00, 20 min later; only used to train the segmenter, the forecast
features use the HH:40 image alone). Reference maps exist 2010-06 -> 2024-06.

    python scripts/aia/km_unet_data.py --year 2015           # Slurm array task (slurm/aia/04_km_unet.sh)
Output: $SWP_DATA/km_unet/pairs_<YYYY>.npz  X (n, 3, 200, 200) float16, Y (n, 200, 200) uint8, t (n,) str
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "aia"))

import numpy as np  # noqa: E402

from swp.aia import unet as U  # noqa: E402
from swp.aia.image import prep_euv, read_fits  # noqa: E402
from swp.paths import DATA  # noqa: E402


def one(item):
    t, paths, ref = item
    try:
        d193, h193 = read_fits(paths[193])
        I193, geo, _ = prep_euv(d193, h193)
        d211, h211 = read_fits(paths[211])
        if d211.shape != d193.shape:
            return None
        I211, _, _ = prep_euv(d211, h211, geo)
        x = U.inputs(I193, I211, h193)
        return t, x.astype(np.float16), ref.astype(np.uint8)
    except Exception as e:  # noqa: BLE001
        print("skip", t, type(e).__name__, str(e)[:120], flush=True)
        return None


def main():
    from extract_features import targets_for_year
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--ref", type=Path, default=DATA / "collin2024")
    ap.add_argument("--out", type=Path, default=DATA / "km_unet")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    tg = targets_for_year(DATA / "aia_synoptic", a.year, hmi_fill=False)
    targets = sorted(tg.items())[: a.limit] if a.limit else sorted(tg.items())

    def items():
        """(t, paths, reference map) month by month: one monthly pickle (~240 MB) in memory at a time."""
        import pickle
        import pandas as pd
        by_month = {}
        for t, p in targets:
            by_month.setdefault(pd.Timestamp(str(t)).round("h").strftime("%Y-%m"), []).append((str(t), p))
        for ym, group in sorted(by_month.items()):
            f = next(Path(a.ref).rglob(f"{ym}.pickle"), None)
            if f is None:
                continue
            maps, dates = pickle.load(open(f, "rb"))
            index = {pd.Timestamp(d): i for i, d in enumerate(dates)}
            for t, p in group:
                i = index.get(pd.Timestamp(t).round("h"))
                if i is not None:
                    yield t, p, np.asarray(maps[i]) > 0.5
            del maps

    t0 = time.time()
    with Pool(a.workers) as pool:
        res = [r for r in pool.imap(one, items(), chunksize=8) if r is not None]
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out / f"pairs_{a.year}.npz"
    if not res:
        print(f"{a.year}: no pairs (no reference maps for this year?)")
        return
    np.savez_compressed(dest, X=np.stack([r[1] for r in res]), Y=np.stack([r[2] for r in res]),
                        t=np.array([r[0] for r in res]))
    print(f"{a.year}: {len(res)} pairs of {len(targets)} targets in {time.time() - t0:.0f} s -> {dest}")


if __name__ == "__main__":
    main()
