#!/usr/bin/env python3
"""Stage 2 (CPU array, or GPU for nn): predict every sample of one shard with one model family.
Writes predictions/<model>/shard_XXX.parquet with columns t0, split, p1..p72 (km/s).
--model baselines writes naive, recurrence27, trailing27_mean and blend (blend fitted on train)."""
import os

import numpy as np
import pandas as pd
from _common import Timer, load_all, load_cfg, parser, split_idx, sub

ap = parser(__doc__)
ap.add_argument("--model", required=True, choices=["baselines", "ridge", "xgb", "nn", "attn", "attn1"])
ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
a = ap.parse_args()
cfg = load_cfg(a.config)
ds, meta, wfn = load_all(cfg)
H, lag = meta["horizon_h"], meta["availability_lag_h"]
N = len(ds["t0"])
idx = np.array_split(np.arange(N), cfg["predict"]["n_shards"])[a.shard]
X, base, pos = np.asarray(ds["X_tab"][idx]), np.asarray(ds["base"][idx]), np.asarray(ds["pos"][idx])
preds = {}

with Timer(f"{a.model} shard {a.shard} ({len(idx)} issue times)"):
    if a.model == "baselines":
        from swp.models import Naive, PersistenceBlend, Recurrence27, TrailingMean
        v = np.asarray(ds["channels"][:, 0], dtype=float)
        preds["naive"] = Naive().predict(v, pos, pos - lag, H)
        preds["recurrence27"] = Recurrence27().predict(v, pos, pos - lag, H)
        preds["trailing27_mean"] = TrailingMean().predict(v, pos, pos - lag, H)
        tr = split_idx(ds, "train")
        tr = tr[np.asarray(pd.DatetimeIndex(np.asarray(ds["t0"][tr])).hour) % 6 == 0]
        ptr = np.asarray(ds["pos"][tr])
        blend = PersistenceBlend().fit(v, ptr, ptr - lag, H, np.asarray(ds["Y"][tr], dtype=float))
        preds["blend"] = blend.predict(v, pos, pos - lag, H)
    elif a.model == "ridge":
        import joblib
        m = joblib.load(sub(cfg, "models", "ridge") / "model.joblib")
        preds["ridge"] = m.predict(X, base)
    elif a.model == "xgb":
        from swp.models.xgb import XGBForecaster
        preds["xgb"] = XGBForecaster(sub(cfg, "models", "xgb"), H).predict(X, base)
    elif a.model == "nn":
        import torch
        from swp.models.nn import Inputs, Net
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
        ch = np.asarray(ds["channels"])
        ckpts = sorted(sub(cfg, "models", "nn").glob("seed*.pt"))
        assert ckpts, "no NN checkpoints found"
        acc = np.zeros((len(idx), H), np.float64)
        for c in ckpts:
            ck = torch.load(c, map_location=dev, weights_only=False)
            nc = ck["cfg"]
            net = Net(ck["n_tab"], 10, nc["channels"], nc["hidden"], H, nc["dropout"]).to(dev).eval()
            net.load_state_dict(ck["state_dict"])
            inp = Inputs(X, ch, pos, ck["lag"], ck["seq_hours"], ck["stats"], dev)
            out = []
            with torch.no_grad():
                for i in range(0, len(idx), 8192):
                    b = torch.arange(i, min(i + 8192, len(idx)), device=dev)
                    out.append(net(*inp.batch(b)).float().cpu().numpy())
            pk = np.concatenate(out) * 100.0 + base[:, None]
            acc += pk
            if cfg["predict"].get("nn_per_seed", False):     # seed-noise estimate for the paired protocol
                preds[f"nn_{c.stem}"] = pk.astype(np.float32)
            print("  used", c.name)
        preds["nn"] = (acc / len(ckpts)).astype(np.float32)
    elif a.model in ("attn", "attn1"):                   # X5c: stage 2 (with images) / stage 1 (in-situ only)
        import torch
        from swp.models.attn import AttnInputs, AttnNet
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
        ch = np.asarray(ds["channels"])
        stem = "attn2" if a.model == "attn" else "attn1"
        ckpts = sorted(sub(cfg, "models", "attn").glob(f"{stem}_seed*.pt"))
        assert ckpts, f"no {stem} checkpoints found"
        acc = np.zeros((len(idx), H), np.float64)
        for c in ckpts:
            ck = torch.load(c, map_location=dev, weights_only=False)
            mc, dm, cc = ck["cfg"], ck["dims"], ck["cols"]
            cols = (cc["tab"], np.asarray(cc["ch"], dtype=int), cc["offsets"], cc["glob"], cc["avail"])
            net = AttnNet(dm["n_tab"], dm["n_glob"], dm["n_ch_feat"], dm["n_offsets"], 10, ck["seq_hours"], H,
                          mc["d_model"], mc["heads"], mc["enc_layers"], mc["dec_layers"], mc["ff"], mc["dropout"])
            net.load_state_dict(ck["state_dict"])
            net = net.to(dev).eval()
            inp = AttnInputs(X, ch, pos, ck["lag"], ck["seq_hours"], cols, ck["stats"], dev)
            out = []
            with torch.no_grad():
                for i in range(0, len(idx), 4096):
                    b = torch.arange(i, min(i + 4096, len(idx)), device=dev)
                    out.append(net(*inp.batch(b, ck["images"])).float().cpu().numpy())
            pk = np.concatenate(out) * 100.0 + base[:, None]
            acc += pk
            if cfg["predict"].get("nn_per_seed", False):
                preds[f"{a.model}_{c.stem.split('_')[-1]}"] = pk.astype(np.float32)
            print("  used", c.name)
        preds[a.model] = (acc / len(ckpts)).astype(np.float32)

meta_cols = {"t0": pd.to_datetime(np.asarray(ds["t0"][idx]), utc=True), "split": np.asarray(ds["split"][idx])}
for name, P in preds.items():
    df = pd.DataFrame({**meta_cols, **{f"p{k}": np.asarray(P[:, k - 1], np.float32) for k in range(1, H + 1)}})
    f = sub(cfg, "predictions", name) / f"shard_{a.shard:03d}.parquet"
    df.to_parquet(f, index=False)
    print("wrote", f)
