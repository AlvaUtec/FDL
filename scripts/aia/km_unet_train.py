#!/usr/bin/env python3
"""Option B: train the small U-Net (src/swp/aia/unet.py) to reproduce the Inceoglu maps of Collin et al. 2024.

Splits by year, same idea as the forecast splits: train 2010-06 -> 2016, validation 2017-2020 (model
selection: best epoch by validation IoU), test 2021 -> 2024-06 (reported, never used to choose).
Loss: BCE + soft Dice on the disk. Augmentation: random left-right / up-down flips.
Metrics as in scripts/aia/compare_collin.py: IoU, precision, recall and area on r < 0.95.

    sbatch slurm/aia/04_km_unet.sh            # builds the pairs (CPU array) and then runs this (GPU)
    python scripts/aia/km_unet_train.py --epochs 2 --limit 500     # quick test
Output: $SWP_RESULTS/km_unet/unet.pt (+ .json config and scores), metrics_by_year.csv, qc_<date>.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from swp.aia import unet as U  # noqa: E402
from swp.paths import DATA, RESULTS  # noqa: E402


def load(src, years, limit=0):
    X, Y, T = [], [], []
    for y in years:
        f = src / f"pairs_{y}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        X.append(d["X"]); Y.append(d["Y"]); T.append(d["t"])
    if not X:
        return None
    X, Y, T = np.concatenate(X), np.concatenate(Y), np.concatenate(T)
    if limit and len(X) > limit:
        i = np.random.default_rng(0).choice(len(X), limit, replace=False)
        X, Y, T = X[i], Y[i], T[i]
    return X, Y, T


def scores(pred, ref, region):
    a, b = ref & region, pred & region
    inter, union, n = (a & b).sum(), (a | b).sum(), region.sum()
    return {"iou": inter / union if union else np.nan, "prec": inter / b.sum() if b.sum() else np.nan,
            "rec": inter / a.sum() if a.sum() else np.nan, "area": 100 * b.sum() / n, "area_ref": 100 * a.sum() / n}


def predict_all(net, X, device, bs=64):
    import torch
    out = []
    net.eval()
    with torch.no_grad():
        for k in range(0, len(X), bs):
            x = torch.from_numpy(X[k:k + bs].astype(np.float32)).to(device)
            out.append(torch.sigmoid(net(x))[:, 0].float().cpu().numpy())
    return np.concatenate(out) * U.DISK          # no loss is applied off the disk: its output is meaningless


def evaluate(P, Y, T, thr=0.5):
    region = U.R_GRID < 0.95
    rows = [{"t": str(t), **scores(p >= thr, y.astype(bool), region)} for p, y, t in zip(P, Y, T)]
    df = pd.DataFrame(rows)
    df["year"] = df.t.str[:4].astype(int)
    return df


def main():
    import torch
    import torch.nn.functional as F
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DATA / "km_unet")
    ap.add_argument("--out", type=Path, default=RESULTS / "km_unet")
    ap.add_argument("--train", default="2010-2016")
    ap.add_argument("--val", default="2017-2020")
    ap.add_argument("--test", default="2021-2024")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="subsample each split (test runs)")
    ap.add_argument("--max-minutes", type=float, default=140, help="stop training after this and evaluate the best epoch")
    ap.add_argument("--eval-only", action="store_true", help="load <out>/unet.pt, skip training, redo metrics and QC")
    a = ap.parse_args()
    span = lambda s: list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1))  # noqa: E731
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    tr, va, te = (load(a.src, span(s), a.limit) for s in (a.train, a.val, a.test))
    if tr is None or va is None:
        raise SystemExit(f"no pairs in {a.src} (run scripts/aia/km_unet_data.py first)")
    print(f"device {device}; pairs train {len(tr[0])}, val {len(va[0])}, test {len(te[0]) if te else 0}; "
          f"reference area train {100 * tr[1][:, U.R_GRID < 0.95].mean():.2f} %", flush=True)
    net = U.build_unet(a.base, a.depth).to(device)
    print(f"parameters: {sum(p.numel() for p in net.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * int(np.ceil(len(tr[0]) / a.batch)))
    disk = torch.from_numpy((U.R_GRID < 1.0).astype(np.float32)).to(device)
    Xtr, Ytr = torch.from_numpy(tr[0]), torch.from_numpy(tr[1])
    a.out.mkdir(parents=True, exist_ok=True)
    best, best_iou, hist = None, -1.0, []
    if a.eval_only:
        best = torch.load(a.out / "unet.pt", map_location=device)
        prev = json.load(open(str(a.out / "unet.pt") + ".json"))
        best_iou, hist, a.epochs = prev["best_val_iou"], prev["history"], prev["epochs"]
        print(f"--eval-only: loaded {a.out / 'unet.pt'} (best val IoU {best_iou:.4f})", flush=True)
    t_start = time.time()
    if device == "cpu" and a.epochs > 5:
        print("WARNING: no GPU visible to torch; training on CPU will be slow", flush=True)
    rng = np.random.default_rng(0)
    for ep in range(0 if a.eval_only else a.epochs):
        net.train()
        t0, tot, nb = time.time(), 0.0, 0
        for idx in np.array_split(rng.permutation(len(Xtr)), max(1, len(Xtr) // a.batch)):
            x = Xtr[idx].float().to(device, non_blocking=True)
            y = Ytr[idx].float().to(device, non_blocking=True)
            if rng.random() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if rng.random() < 0.5:
                x, y = x.flip(-2), y.flip(-2)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logit = net(x)[:, 0].float()
            bce = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * disk).sum() / (disk.sum() * len(idx))
            p = torch.sigmoid(logit) * disk
            dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
            loss = bce + dice
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()); nb += 1
        dv = evaluate(predict_all(net, va[0], device), va[1], va[2])
        miou = float(dv.iou.mean())
        hist.append({"epoch": ep + 1, "loss": tot / nb, "val_iou": miou, "val_area": float(dv.area.mean()),
                     "val_area_ref": float(dv.area_ref.mean()), "sec": time.time() - t0})
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in hist[-1].items()}), flush=True)
        if miou > best_iou:
            best_iou, best = miou, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            torch.save(best, a.out / "unet.pt")                    # keep the best so far (time limits)
        if (time.time() - t_start) / 60 > a.max_minutes:
            print(f"stopping after epoch {ep + 1}: --max-minutes {a.max_minutes} reached", flush=True)
            break
    net.load_state_dict(best)
    torch.save(best, a.out / "unet.pt")
    rows = []
    for name, d in (("train", tr), ("val", va), ("test", te)):
        if d is None:
            continue
        df = evaluate(predict_all(net, d[0], device), d[1], d[2])
        df["set"] = name
        rows.append(df)
    allm = pd.concat(rows)
    by_year = allm.groupby(["set", "year"])[["area_ref", "area", "iou", "prec", "rec"]].mean().round(3)
    by_year.to_csv(a.out / "metrics_by_year.csv")
    summary = allm.groupby("set")[["area_ref", "area", "iou", "prec", "rec"]].mean().round(3)
    json.dump({"base": a.base, "depth": a.depth, "epochs": a.epochs, "best_val_iou": best_iou,
               "train": a.train, "val": a.val, "test": a.test, "history": hist,
               "summary": summary.reset_index().to_dict("records")}, open(str(a.out / "unet.pt") + ".json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print("\nby year:\n" + by_year.to_string())
    print("\nsummary (reference = Inceoglu maps of Collin et al. 2024; first km: IoU ~0.19):\n" + summary.to_string())
    # QC: a few validation / test dates
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, d in (("val", va), ("test", te)):
        if d is None:
            continue
        P = predict_all(net, d[0][:: max(1, len(d[0]) // 3)][:3], device)
        for x, y, t, p in zip(d[0][:: max(1, len(d[0]) // 3)][:3], d[1][:: max(1, len(d[0]) // 3)][:3],
                              d[2][:: max(1, len(d[0]) // 3)][:3], P):
            fig, ax = plt.subplots(1, 2, figsize=(9, 4.6), dpi=100)
            ax[0].imshow(np.where(x[2] > 0, x[0].astype(float), np.nan), origin="lower", cmap="gray", vmin=-0.8, vmax=0.6)
            ax[0].contour(y.astype(float), levels=[0.5], colors="cyan", linewidths=0.8)
            for q in ax:
                q.contour(U.R_GRID, levels=[1.0], colors="0.5", linewidths=0.6)   # limb
            ax[0].set_title(f"{t} 193 A, reference (cyan)", fontsize=9)
            ax[1].imshow(np.where(x[2] > 0, x[0].astype(float), np.nan), origin="lower", cmap="gray", vmin=-0.8, vmax=0.6)
            ax[1].contour((p >= 0.5).astype(float), levels=[0.5], colors="red", linewidths=0.8)
            ax[1].set_title(f"U-Net ({name}) (red)", fontsize=9)
            for q in ax:
                q.axis("off")
            fig.savefig(a.out / f"qc_{str(t)[:10].replace('-', '')}.png", bbox_inches="tight")
            plt.close(fig)
    print("->", a.out)


if __name__ == "__main__":
    main()
