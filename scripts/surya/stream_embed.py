#!/usr/bin/env python3
"""Surya phase 2: stream SDO images from the public S3 bucket, run the fine-tuned Surya
solar-wind model, keep only its 4-day speed forecast + the 1280-d embedding, delete the image.

Run with Surya's own venv, from anywhere (paths are resolved from SURYA_ROOT):
    python scripts/surya/stream_embed.py --start 2019-01-01 --end 2019-12-31 --cadence-h 6 \
        --task 0 --n-tasks 1 --out $SWP_RESULTS/surya/embeddings/v1
Each Slurm array task processes a contiguous chunk of the time grid. Output per task:
    index_task{T:03d}.csv   time, file, pred_v_4d_kms, seconds_download, seconds_model
    emb_task{T:03d}_{part:04d}.npy  float16 (n, 1280), rows in the same order as the csv
Re-running skips timestamps already in the csv (safe to resubmit after a timeout/preemption).
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SURYA = Path(os.environ.get("SURYA_ROOT", Path.home() / "orcd/pool/fdl/external/Surya"))
SW = SURYA / "downstream_examples/solar_wind_forcasting"
sys.path[:0] = [str(SURYA), str(SW)]
os.chdir(SW)                                   # their configs use relative ./assets paths

import torch  # noqa: E402
import xarray as xr  # noqa: E402
import yaml  # noqa: E402

BUCKET = "nasa-surya-bench"


def s3_list_month(year, month):
    r = subprocess.run(["aws", "s3", "ls", f"s3://{BUCKET}/{year}/{month:02d}/", "--no-sign-request"],
                       capture_output=True, text=True, timeout=300)
    out = {}
    for line in r.stdout.splitlines():
        name = line.split()[-1] if line.strip() else ""
        if name.endswith(".nc"):
            try:
                out[pd.Timestamp(pd.to_datetime(name[:-3], format="%Y%m%d_%H%M"))] = f"{year}/{month:02d}/{name}"
            except ValueError:
                pass
    return out


def resolve_files(times, tol_min):
    avail = {}
    for y, m in sorted({(t.year, t.month) for t in times}):
        avail.update(s3_list_month(y, m))
    keys = pd.DatetimeIndex(sorted(avail))
    res = []
    for t in times:
        if not len(keys):
            res.append(None); continue
        i = keys.get_indexer([t], method="nearest")[0]
        k = keys[i]
        res.append(avail[k] if abs((k - t).total_seconds()) <= tol_min * 60 else None)
    return res


def download(key, scratch):
    dst = Path(scratch) / Path(key).name
    t = time.time()
    r = subprocess.run(["aws", "s3", "cp", f"s3://{BUCKET}/{key}", str(dst), "--no-sign-request",
                        "--only-show-errors"], capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not dst.exists():
        raise RuntimeError(f"download failed {key}: {r.stderr.strip()[:300]}")
    return dst, time.time() - t


def build_model(device):
    from finetune import apply_peft_lora, get_model
    cfg = yaml.safe_load(open(SW / "config_infer.yaml"))
    cfg["data"]["scalers"] = yaml.safe_load(open(cfg["data"]["scalers_path"]))
    model = get_model(cfg, wandb_logger=None)
    if cfg["model"]["use_lora"]:
        model = apply_peft_lora(model, cfg)
    ck = torch.load(SW / "assets/solar_wind_weights.pth", map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck.get("state_dict", ck))
    sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    emb = {}
    unembed = [m for n, m in model.named_modules() if n.endswith("unembed")]
    assert unembed, "unembed layer not found"
    unembed[-1].register_forward_hook(lambda mod, inp, out: emb.__setitem__("x", inp[0].detach()))
    from surya.utils.data import build_scalers
    sc = build_scalers(info=cfg["data"]["scalers"])
    ch = cfg["data"]["channels"]
    stats = {k: torch.tensor([getattr(sc[c], k) for c in ch], dtype=torch.float32, device=device).view(-1, 1, 1)
             for k in ("mean", "std", "epsilon", "sl_scale_factor")}
    # the regression head was trained on (V - min) / ptp of the training wind index
    tr = pd.read_csv(SW / cfg["data"]["solarwind_train_index"].replace("validation.csv", "train.csv"))
    vmin, vptp = float(tr["V"].min()), float(np.ptp(tr["V"]))
    return model, emb, ch, stats, vmin, vptp


def load_image(path, channels, stats, device):
    with xr.open_dataset(path, engine="h5netcdf", chunks=None, cache=False) as ds:
        x = ds[channels].to_array().load().to_numpy().astype(np.float32)
    x = torch.from_numpy(x).to(device)
    x = x * stats["sl_scale_factor"]
    x = torch.sign(x) * torch.log1p(torch.abs(x))
    return (x - stats["mean"]) / (stats["std"] + stats["epsilon"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True); ap.add_argument("--end", required=True)
    ap.add_argument("--cadence-h", type=int, default=6)
    ap.add_argument("--tolerance-min", type=int, default=60)
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--scratch", type=Path, default=Path(os.environ.get("TMPDIR", "/tmp")) / "surya_stream")
    ap.add_argument("--flush-every", type=int, default=50)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True); a.scratch.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    grid = pd.date_range(a.start, a.end, freq=f"{a.cadence_h}h")
    times = list(np.array_split(grid, a.n_tasks)[a.task])
    idx_csv = a.out / f"index_task{a.task:03d}.csv"
    done = set(pd.to_datetime(pd.read_csv(idx_csv)["time"])) if idx_csv.exists() else set()
    times = [t for t in times if t not in done]
    print(f"task {a.task}/{a.n_tasks}: {len(times)} timestamps to do ({len(done)} already done) on {dev}", flush=True)
    if not times:
        return
    keys = resolve_files(times, a.tolerance_min)
    todo = [(t, k) for t, k in zip(times, keys) if k]
    print(f"  {len(todo)} have an SDO file within ±{a.tolerance_min} min", flush=True)

    model, emb, channels, stats, vmin, vptp = build_model(dev)
    part = len(list(a.out.glob(f"emb_task{a.task:03d}_*.npy")))
    rows, embs = [], []

    def flush():
        nonlocal rows, embs, part
        if not rows:
            return
        np.save(a.out / f"emb_task{a.task:03d}_{part:04d}.npy", np.stack(embs).astype(np.float16))
        pd.DataFrame(rows).to_csv(idx_csv, mode="a", header=not idx_csv.exists(), index=False)
        part += 1; rows, embs = [], []

    import signal
    def _term(*_):
        flush(); print('terminated: partial results saved', flush=True); os._exit(0)
    signal.signal(signal.SIGTERM, _term)

    pool = ThreadPoolExecutor(max_workers=2)                 # download ahead while the GPU works
    futs = [pool.submit(download, k, a.scratch) for _, k in todo[:2]]
    for i, (t, k) in enumerate(todo):
        try:
            path, t_dl = futs[i].result()
        except Exception as e:  # noqa: BLE001
            print("  skip", t, e, flush=True); path = None
        if i + 2 < len(todo):
            futs.append(pool.submit(download, todo[i + 2][1], a.scratch))
        if path is None:
            continue
        t0 = time.time()
        try:
            x = load_image(path, channels, stats, dev)
            batch = {"ts": x[None, :, None], "time_delta_input": torch.zeros(1, 1, device=dev)}
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                y = model(batch).float().item()
            embs.append(emb["x"].float().squeeze(0).cpu().numpy())
            rows.append({"time": t, "file": k, "pred_v_4d_kms": y * vptp + vmin,
                         "seconds_download": round(t_dl, 1), "seconds_model": round(time.time() - t0, 1)})
        except Exception as e:  # noqa: BLE001
            print("  failed", t, repr(e)[:300], flush=True)
        finally:
            path.unlink(missing_ok=True)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(todo)} last={t} dl={t_dl:.0f}s model={time.time() - t0:.0f}s", flush=True)
        if len(rows) >= a.flush_every:
            flush()
    flush()
    print("done ->", a.out, flush=True)


if __name__ == "__main__":
    main()
