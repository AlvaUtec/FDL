#!/usr/bin/env python3
"""DINO stage 1 (9 Nov): DINOv2 embeddings of the AIA 193 / 211 synoptic images, one row per target time.

Each target: 193 and 211 prepared exactly as for the coronal-hole features (DN/s, Verbeeck limb correction,
division by the on-disk median: swp.aia.image.prep_euv), log10 intensity scaled to [0, 1] (off-disk 0),
three channels (193, 211, their mean), 448 x 448 (32 x 32 patches of 14 px), ImageNet normalisation, a frozen
DINOv2 ViT-S/14 (self-supervised on natural images; no solar training, so no training cut-off in time).
Three 384-d vectors per target: the CLS token, the mean patch token over the disk, and the mean over the
central-meridian strip (|lon| < 15 deg, |lat| < 30 deg: where the wind that reaches the Earth in 2-5 days
leaves). scripts/aia/dino_pca.py reduces them and writes the table the datasets read.

    python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')"   # login node, once
    python scripts/aia/dino_embed.py --year 2015 [--limit 8]
Input   $SWP_DATA/aia_synoptic/index/index_<YYYY>.csv + FITS (as extract_features.py)
Output  $SWP_DATA/dino_raw/dino_<YYYY>.parquet (target_utc, t_obs, quality, error, cls_*, mean_*, cm_*)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from swp.aia import dino as DN  # noqa: E402  (the same code runs live: swp.live via swp.aia.dino)
from swp.paths import DATA  # noqa: E402


def prep(item):
    """(target, paths) -> dict with the 3 x n x n input and the patch masks, or the error."""
    t, paths = item
    try:
        return {"target_utc": t, **DN.prep_pair(paths[193], paths[211]), "error": ""}
    except Exception as e:  # noqa: BLE001
        return {"target_utc": t, "error": f"{type(e).__name__}: {e}"[:200]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="dinov2_vits14")
    ap.add_argument("--workers", type=int, default=4, help="processes preparing the FITS")
    ap.add_argument("--threads", type=int, default=4, help="torch threads for the model (CPU)")
    ap.add_argument("--out", default=str(DATA / "dino_raw"))
    a = ap.parse_args()
    from extract_features import targets_for_year
    items = sorted(targets_for_year(DATA / "aia_synoptic", a.year, hmi_fill=False).items())
    if a.limit:
        items = items[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, t_start = [], time.time()
    with Pool(a.workers) as pool:                       # forked before torch is imported (no fork after threads)
        emb = DN.Embedder(a.model, threads=a.threads)
        print(f"[dino] {a.year}: {len(items)} targets, model {a.model} on {emb.dev}, {a.workers} workers", flush=True)
        for k, r in enumerate(pool.imap(prep, items, chunksize=2)):
            if r["error"]:
                rows.append({"target_utc": r["target_utc"], "t_obs": "", "quality": np.nan, "error": r["error"]})
                continue
            row = {"target_utc": r["target_utc"], "t_obs": r["t_obs"], "quality": r["quality"], "error": ""}
            row.update(DN.raw_row(emb.forward(r)))
            rows.append(row)
            if (k + 1) % 100 == 0:
                print(f"[dino] {a.year}: {k + 1}/{len(items)} ({time.time() - t_start:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    f = out / f"dino_{a.year}.parquet"
    tmp = f.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    n_err = int((df.error != "").sum())
    print(f"[dino] {a.year}: {len(df)} rows, {n_err} errors, {time.time() - t_start:.0f} s -> {f}", flush=True)


if __name__ == "__main__":
    main()
