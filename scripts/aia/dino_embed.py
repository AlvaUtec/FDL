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

from swp.aia.image import prep_euv, read_fits  # noqa: E402
from swp.paths import DATA  # noqa: E402

SIZE, PATCH = 448, 14
GRID = SIZE // PATCH                          # 32 x 32 patches
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def scale(I):
    """Relative intensity -> log10 in [-1.5, 1] -> [0, 1]; off-disk / missing 0."""
    x = np.log10(np.clip(I, 10 ** -1.5, 10.0))
    x = (x + 1.5) / 2.5
    return np.where(np.isfinite(x), x, 0.0).astype(np.float32)


def prep(item):
    """(target, paths) -> dict with the 3 x SIZE x SIZE input and the patch masks, or the error."""
    t, paths = item
    try:
        d193, h193 = read_fits(paths[193])
        I193, geo, _ = prep_euv(d193, h193)
        d211, h211 = read_fits(paths[211])
        if d211.shape != d193.shape:
            raise ValueError("193/211 shapes differ")
        I211, _, _ = prep_euv(d211, h211, geo)
        a, b = scale(I193), scale(I211)
        img = np.stack([a, b, (a + b) / 2])
        n = img.shape[1]
        step = n // GRID                       # patch centres on the original grid (1024 / 32 = 32 px)
        c = np.arange(GRID) * step + step // 2
        lat, lon = geo[1][np.ix_(c, c)], geo[2][np.ix_(c, c)]
        disk = np.isfinite(lat)
        cm = disk & (np.abs(np.nan_to_num(lon, nan=999)) < 15) & (np.abs(np.nan_to_num(lat, nan=999)) < 30)
        q = int(h193.get("QUALITY", 0) or 0) | int(h211.get("QUALITY", 0) or 0)     # bit flags
        return {"target_utc": t, "t_obs": str(h193.get("T_OBS") or ""), "quality": q, "img": img,
                "disk": disk.ravel(), "cm": cm.ravel(), "error": ""}
    except Exception as e:  # noqa: BLE001
        return {"target_utc": t, "error": f"{type(e).__name__}: {e}"[:200]}


def load_model(name):
    import torch
    local = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    m = torch.hub.load(str(local), name, source="local") if local.exists() else torch.hub.load("facebookresearch/dinov2", name)
    return m.eval()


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
        import torch
        import torch.nn.functional as Fnn
        torch.set_num_threads(a.threads)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_model(a.model).to(dev)
        print(f"[dino] {a.year}: {len(items)} targets, model {a.model} on {dev}, {a.workers} workers", flush=True)
        mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
        torch.set_grad_enabled(False)
        for k, r in enumerate(pool.imap(prep, items, chunksize=2)):
            if r["error"]:
                rows.append({"target_utc": r["target_utc"], "t_obs": "", "quality": np.nan, "error": r["error"]})
                continue
            x = torch.from_numpy(r["img"])[None]
            x = Fnn.interpolate(x, size=(SIZE, SIZE), mode="area")
            x = ((x - mean) / std).to(dev)
            f = model.forward_features(x)
            cls = f["x_norm_clstoken"][0].cpu().numpy()
            pt = f["x_norm_patchtokens"][0].cpu().numpy()          # (GRID * GRID, 384), row-major
            disk, cm = r["disk"], r["cm"]
            mean_d = pt[disk].mean(0) if disk.any() else np.full(pt.shape[1], np.nan)
            mean_c = pt[cm].mean(0) if cm.any() else np.full(pt.shape[1], np.nan)
            row = {"target_utc": r["target_utc"], "t_obs": r["t_obs"], "quality": r["quality"], "error": ""}
            row.update({f"cls_{i}": float(v) for i, v in enumerate(cls)})
            row.update({f"mean_{i}": float(v) for i, v in enumerate(mean_d)})
            row.update({f"cm_{i}": float(v) for i, v in enumerate(mean_c)})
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
