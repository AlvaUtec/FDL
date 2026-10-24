#!/usr/bin/env python3
"""Where does the attention forecaster look? (Exp X5c attribution, 24 Oct)

Runs the stage-2 checkpoints (models/attn/attn2_seed*.pt) on the test split at the Benchlab issue
hours and averages the cross-attention weights of the lead queries (mean over heads, samples, seeds):
  1. share of attention per token group (in-situ tabular, ACE last 168 h, 27 d before, 54 d before,
     coronal-hole timeline, global AIA) for each lead;
  2. attention over the coronal-hole timeline tokens (lead x central-meridian passage offset), its
     peak per lead and the implied transit time (lead - offset): physics says ~3-4 days;
  3. the same restricted to fast-wind arrivals (V_obs >= 550 km/s while the persistence base < 450).
Attention is not causality: it says what each lead reads, not what changes the forecast.

    python scripts/trained/attn_attribution.py --config configs/trained_x5c_attn.yaml
Output: <run>/attribution/attn_groups.csv, attn_ch.csv, attn_ch.png (+ _arrival variants) and a summary.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from _common import D, load_cfg, run_dir, sub

from swp.models.attn import ROT_SPAN, AttnInputs, AttnNet, PATCH

GROUPS = ["tab", "recent", "rot27", "rot54", "ch", "glob"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    ds, meta = D.load(run_dir(cfg) / "dataset")
    t0 = pd.to_datetime(np.asarray(ds["t0"]), utc=True)
    hours = cfg.get("evaluate", {}).get("issue_hours_utc", [0, 6, 12, 18])
    rows = np.flatnonzero((np.asarray(ds["split"]) == D.SPLIT_CODES[a.split]) & np.isin(t0.hour, hours))
    X = np.asarray(ds["X_tab"][rows], np.float64)
    Y = np.asarray(ds["Y"][rows], np.float64)
    base = np.asarray(ds["base"][rows], np.float64)
    pos = np.asarray(ds["pos"][rows])
    ch = np.asarray(ds["channels"])
    ckpts = sorted(sub(cfg, "models", "attn").glob("attn2_seed*.pt"))
    assert ckpts, "no attn2 checkpoints"
    H = Y.shape[1]
    arrival = (Y >= 550) & (base[:, None] < 450)                     # (N, H)
    acc_all, acc_arr, n_arr = None, None, None
    for c in ckpts:
        ck = torch.load(c, map_location="cpu", weights_only=False)
        mc, dm, cc = ck["cfg"], ck["dims"], ck["cols"]
        cols = (cc["tab"], np.asarray(cc["ch"], dtype=int), cc["offsets"], cc["glob"], cc["avail"])
        net = AttnNet(dm["n_tab"], dm["n_glob"], dm["n_ch_feat"], dm["n_offsets"], 10, ck["seq_hours"], H,
                      mc["d_model"], mc["heads"], mc["enc_layers"], mc["dec_layers"], mc["ff"], mc["dropout"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        inp = AttnInputs(X, ch, pos, ck["lag"], ck["seq_hours"], cols, ck["stats"], "cpu")
        att = []
        with torch.no_grad():
            for i in range(0, len(rows), 2048):
                b = torch.arange(i, min(i + 2048, len(rows)))
                att.append(net(*inp.batch(b, True), want_attn=True)[1].float().numpy())
        A = np.concatenate(att)                                       # (N, H, n_tok)
        s_all = A.mean(0)
        w = arrival[:, :, None].astype(float)
        s_arr = (A * w).sum(0) / np.maximum(w.sum(0), 1)
        acc_all = s_all if acc_all is None else acc_all + s_all
        acc_arr = s_arr if acc_arr is None else acc_arr + s_arr
        n_arr = arrival.sum(0)
        print("  used", c.name, flush=True)
        offsets, seq = cc["offsets"], ck["seq_hours"]
    acc_all /= len(ckpts)
    acc_arr /= len(ckpts)
    n_rec, n_rot, K = seq // PATCH, (ROT_SPAN[1] - ROT_SPAN[0]) // PATCH, len(offsets)
    edges = np.cumsum([0, 1, n_rec, n_rot, n_rot, K, 1])
    out = sub(cfg, "attribution")
    offs = np.array(offsets)
    views = [("", acc_all)] + ([("_arrival", acc_arr)] if n_arr.sum() > 0 else [])
    for tag, S in views:
        grp = pd.DataFrame({g: S[:, edges[i]:edges[i + 1]].sum(1) for i, g in enumerate(GROUPS)},
                           index=pd.RangeIndex(1, H + 1, name="lead_h"))
        grp.to_csv(out / f"attn_groups{tag}.csv")
        C = S[:, edges[4]:edges[5]]
        pd.DataFrame(C, columns=[f"cmt{k:+.1f}d" for k in offs], index=grp.index).to_csv(out / f"attn_ch{tag}.csv")
        title = "all test issue times" if not tag else "fast-wind arrivals (V >= 550, persistence < 450)"
        print(f"\n== {title}")
        print("share of attention per token group (lead 12 / 24 / 48 / 72 h):")
        print(grp.loc[[12, 24, 48, 72]].round(3).to_string())
        print("coronal-hole tokens: peak offset per lead -> implied transit (lead - offset):")
        for h in (12, 24, 36, 48, 60, 72):
            r = C[h - 1] / max(C[h - 1].sum(), 1e-12)
            k = offs[np.argmax(r)]
            print(f"   lead {h:2d} h: peak at {k:+.1f} d -> transit {h / 24 - k:4.1f} d   (share of ch attention at peak {r.max():.2f})")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            Cn = C / np.maximum(C.sum(1, keepdims=True), 1e-12)
            step = float(np.median(np.diff(offs)))
            fig, ax = plt.subplots(figsize=(8, 4.5), dpi=110)
            im = ax.imshow(Cn, aspect="auto", origin="lower", cmap="viridis",
                           extent=[offs[0] - step / 2, offs[-1] + step / 2, 0.5, H + 0.5])
            hh = np.arange(1, H + 1)
            for tr in (2, 3, 4, 5):
                ax.plot(hh / 24 - tr, hh, "w--", lw=0.6)
                ax.text(hh[-1] / 24 - tr, hh[-1] + 1, f"{tr} d", fontsize=7, ha="center")
            ax.set_xlim(offs[0] - step / 2, offs[-1] + step / 2)
            ax.set_xlabel("central-meridian passage relative to t0 (days)")
            ax.set_ylabel("lead (h)")
            ax.set_title(f"{cfg['run_name']}: attention of each lead over the coronal-hole tokens ({title})", fontsize=8)
            fig.colorbar(im, ax=ax, label="share of the coronal-hole attention")
            fig.savefig(out / f"attn_ch{tag}.png", bbox_inches="tight")
            plt.close(fig)
        except Exception as e:  # noqa: BLE001
            print("plot skipped:", e)
    print(f"\nfast-wind arrival pairs per lead: {int(n_arr.min())}-{int(n_arr.max())}")
    print("->", out)


if __name__ == "__main__":
    main()
