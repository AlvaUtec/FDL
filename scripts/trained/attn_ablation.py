#!/usr/bin/env python3
"""What does the attention forecaster actually use? Ablations of X5c (24 Oct).

Attention weights say where each lead looks, not what changes the forecast. Here the stage-2
checkpoints (models/attn/attn2_seed*.pt, the model "attn") are run on the test split at the Benchlab
issue hours with one input group destroyed at a time, and the TIMSE_90d of each variant is compared
with the intact model (paired 90-day blocks, F1). Positive change = the forecast gets worse without
that group = the model uses it.
  perm_<group>   that group's tokens taken from another (random) issue time: permutation importance
                 (tab, recent, rot27, rot54, ch, glob); the inputs stay realistic, only the link breaks
  no_images      coronal-hole and global AIA tokens masked (what the model sees without images)
  ch_shift-1d/+1d  coronal-hole timeline moved one day earlier / later (2 tokens of 0.5 d; the gap is
                 filled as "missing"): if the model uses the transit time, a wrong timing should hurt
Also prints the centroid of the coronal-hole attention per lead from attribution/attn_ch.csv (run
attn_attribution.py first), restricted to passages between -4 and +1 d, and the implied transit.

    python scripts/trained/attn_ablation.py --config configs/trained_x5c_attn.yaml
Output: <run>/attribution/ablation.csv (+ comparisons.csv) and a summary.
"""
import argparse
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from _common import D, load_cfg, run_dir, sub

from swp.eval.paired import block_table, paired, verdict
from swp.models.attn import AttnInputs, AttnNet
from swp.paths import RESULTS

GROUPS = {"tab": 0, "recent": 1, "rot27": 2, "rot54": 3, "ch": 4, "glob": 5}   # position in AttnInputs.batch


def shift_ch(xc, s):
    """Move the coronal-hole timeline by s tokens along the offset axis (s > 0: to later passages)."""
    out = torch.zeros_like(xc)                                        # value 0 + mask 0 = missing
    if s > 0:
        out[:, s:] = xc[:, :-s]
    elif s < 0:
        out[:, :s] = xc[:, -s:]
    else:
        out = xc
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--bands", default="1-24,25-48,49-72")
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    cfg = load_cfg(a.config)
    ds, meta = D.load(run_dir(cfg) / "dataset")
    t0_all = pd.to_datetime(np.asarray(ds["t0"]), utc=True)
    hours = cfg.get("evaluate", {}).get("issue_hours_utc", [0, 6, 12, 18])
    rows = np.flatnonzero((np.asarray(ds["split"]) == D.SPLIT_CODES[a.split]) & np.isin(t0_all.hour, hours))
    X = np.asarray(ds["X_tab"][rows], np.float64)
    Y = np.asarray(ds["Y"][rows], np.float64)
    base = np.asarray(ds["base"][rows], np.float64)
    pos = np.asarray(ds["pos"][rows])
    t0 = t0_all[rows]
    ch = np.asarray(ds["channels"])
    ckpts = sorted(sub(cfg, "models", "attn").glob("attn2_seed*.pt"))
    assert ckpts, "no attn2 checkpoints"
    N, H = Y.shape
    perm = torch.from_numpy(np.random.default_rng(0).permutation(N))  # same shuffle for every seed
    variants = ["full", "no_images"] + [f"perm_{g}" for g in GROUPS] + ["ch_shift-1d", "ch_shift+1d"]
    acc = {v: np.zeros((N, H)) for v in variants}
    for c in ckpts:
        ck = torch.load(c, map_location="cpu", weights_only=False)
        mc, dm, cc = ck["cfg"], ck["dims"], ck["cols"]
        cols = (cc["tab"], np.asarray(cc["ch"], dtype=int), cc["offsets"], cc["glob"], cc["avail"])
        net = AttnNet(dm["n_tab"], dm["n_glob"], dm["n_ch_feat"], dm["n_offsets"], 10, ck["seq_hours"], H,
                      mc["d_model"], mc["heads"], mc["enc_layers"], mc["dec_layers"], mc["ff"], mc["dropout"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        offs = np.asarray(cc["offsets"], float)
        step = int(round(1.0 / float(np.median(np.diff(offs))))) if len(offs) > 1 else 0   # tokens per day
        inp = AttnInputs(X, ch, pos, ck["lag"], ck["seq_hours"], cols, ck["stats"], "cpu")
        with torch.no_grad():
            for i in range(0, N, 2048):
                b = torch.arange(i, min(i + 2048, N))
                full = list(inp.batch(b, True))
                shuf = list(inp.batch(perm[b], True))
                for v in variants:
                    x = list(full)
                    if v == "no_images":
                        x[6] = torch.zeros_like(x[6])
                    elif v.startswith("perm_"):
                        k = GROUPS[v[5:]]
                        x[k] = shuf[k]
                    elif v.startswith("ch_shift"):
                        x[4] = shift_ch(x[4], step * (1 if v.endswith("+1d") else -1))
                    acc[v][i:i + len(b)] += net(*x).float().numpy() * 100.0 + base[i:i + len(b), None]
        print("  used", c.name, flush=True)
    P = {v: acc[v] / len(ckpts) for v in variants}

    bands = [(1, H)] + [tuple(map(int, s.split("-"))) for s in a.bands.split(",") if s]
    out = []
    for lo, hi in bands:
        sl = slice(lo - 1, hi)
        tab = block_table(Y[:, sl], {v: p[:, sl] for v, p in P.items()}, t0, block_days=90)
        for v in variants[1:]:
            r = paired(tab, v, "full", n_boot=a.n_boot)
            out.append({"compared_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "split": a.split,
                        "block_days": 90, "leads": f"{lo}-{hi}", **r, "verdict": verdict(r),
                        "cand": f"{cfg['run_name']}:attn[{v}]", "ref": f"{cfg['run_name']}:attn"})
    df = pd.DataFrame(out)
    df["variant"] = df.cand.str.extract(r"\[(.*)\]")[0]
    df["worse_blocks"] = (1 - df.frac_blocks_better) * df.n_blocks
    sd = sub(cfg, "attribution")
    df.to_csv(sd / "ablation.csv", index=False)
    f = RESULTS / "comparisons.csv"
    df.drop(columns=["variant", "worse_blocks"]).to_csv(f, mode="a", header=not f.exists(), index=False)
    pd.set_option("display.width", 200)
    print(f"\nablations of {cfg['run_name']}:attn on {a.split} (change in TIMSE_90d vs the intact model; + = it uses it)")
    tbl = df.pivot_table(index="variant", columns="leads", values="mean_rel", sort=False) * 100
    print(tbl.reindex(variants[1:]).round(1).to_string())
    print("\nall leads, with 95 % CI and blocks where the ablated model is worse:")
    d = df[df.leads == f"1-{H}"].set_index("variant").reindex(variants[1:])
    for v, r in d.iterrows():
        print(f"  {v:13s} {100 * r.mean_rel:+6.1f} %  [{100 * r.ci_lo:+.1f}, {100 * r.ci_hi:+.1f}]  "
              f"worse in {int(round(r.worse_blocks))}/{int(r.n_blocks)} blocks")

    f_ch = sd / "attn_ch.csv"
    if f_ch.exists():
        A = pd.read_csv(f_ch, index_col=0)
        k = np.array([float(c[3:-1]) for c in A.columns])
        win = (k >= -4) & (k <= 1)
        print("\ncoronal-hole attention, centroid of the excess over uniform, passages -4 ... +1 d:")
        for h in range(6, H + 1, 6):
            r = A.loc[h].to_numpy()
            r = r / r.sum()
            e = np.clip(r - 1 / len(r), 0, None) * win
            cen = (e * k).sum() / max(e.sum(), 1e-12)
            print(f"   lead {h:2d} h: centroid {cen:+.2f} d -> transit {h / 24 - cen:.2f} d")
    print("->", sd / "ablation.csv")


if __name__ == "__main__":
    main()
