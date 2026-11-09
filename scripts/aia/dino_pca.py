#!/usr/bin/env python3
"""DINO stage 1 (9 Nov): reduce the DINOv2 embeddings (scripts/aia/dino_embed.py) to a few principal
components per vector (CLS, disk mean, central-meridian mean), fitted ONLY on the training targets of the r25
recipe (2010-06 -> 2023-06), and write them as a table the datasets read (features.aia.build_features,
aia.extra = [{dir: dino_features, prefix: dino_}]).

    python scripts/aia/dino_pca.py [--k 8] [--train-end 2023-06-30]
Output  $SWP_DATA/dino_features/ch_<YYYY>.parquet   (target_utc, t_obs, quality, error, dino_cls1..k, dino_mean1..k,
                                                     dino_cm1..k)
        $SWP_RESULTS/dino/pca.npz                    (means, scales, components: needed to apply it live)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.paths import DATA, RESULTS  # noqa: E402

KINDS = ("cls", "mean", "cm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--train-start", default="2010-06-01")
    ap.add_argument("--train-end", default="2023-06-30")
    ap.add_argument("--raw", default=str(DATA / "dino_raw"))
    ap.add_argument("--out", default=str(DATA / "dino_features"))
    a = ap.parse_args()
    files = sorted(Path(a.raw).glob("dino_*.parquet"))
    if not files:
        raise SystemExit(f"no embeddings in {a.raw} (run dino_embed.py)")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[(df.error.fillna("") == "") & df.t_obs.notna() & (df.t_obs.astype(str) != "")].copy()
    # T_OBS comes in mixed spellings ("...05.843" and "...05.84Z"): parse as UTC, write back one format
    t = pd.to_datetime(df.t_obs.astype(str).str.strip().str.rstrip("Z"), format="ISO8601", utc=True, errors="coerce")
    if t.isna().any():
        print(f"  dropped {int(t.isna().sum())} targets with an unreadable T_OBS, e.g. {df.t_obs[t.isna()].iloc[0]!r}")
    df, t = df[t.notna()].copy(), t[t.notna()]
    df["t_obs"] = t.dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    tr = (t >= pd.Timestamp(a.train_start, tz="UTC")) & (t <= pd.Timestamp(a.train_end + " 23:59", tz="UTC"))
    tr &= pd.to_numeric(df.quality, errors="coerce").fillna(0).to_numpy() == 0
    print(f"{len(df)} embedded targets ({df.target_utc.min()} -> {df.target_utc.max()}); PCA fitted on {int(tr.sum())} "
          f"training targets ({a.train_start} -> {a.train_end})", flush=True)
    out = df[["target_utc", "t_obs", "quality", "error"]].copy()
    save = {}
    for kind in KINDS:
        cols = [c for c in df.columns if c.startswith(f"{kind}_")]
        X = df[cols].to_numpy(np.float64)
        ok = np.isfinite(X).all(1)
        fit = X[tr.to_numpy() & ok]
        mu, sd = fit.mean(0), fit.std(0) + 1e-6
        Z = (fit - mu) / sd
        _, s, vt = np.linalg.svd(Z, full_matrices=False)
        comp = vt[: a.k]
        ev = (s ** 2 / (s ** 2).sum())[: a.k]
        P = np.full((len(df), a.k), np.nan, np.float32)
        P[ok] = ((X[ok] - mu) / sd @ comp.T).astype(np.float32)
        for i in range(a.k):
            out[f"dino_{kind}{i + 1}"] = P[:, i]
        save.update({f"{kind}_mu": mu, f"{kind}_sd": sd, f"{kind}_comp": comp})
        print(f"  {kind}: {len(cols)} dims, explained variance of the first {a.k}: "
              + " ".join(f"{100 * v:.1f}" for v in ev) + f" % (total {100 * ev.sum():.1f} %); missing rows {int((~ok).sum())}",
              flush=True)
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    years = pd.to_datetime(out.target_utc).dt.year
    for y, g in out.groupby(years):
        g.to_parquet(od / f"ch_{y}.parquet", index=False)
    rd = RESULTS / "dino"
    rd.mkdir(parents=True, exist_ok=True)
    np.savez(rd / "pca.npz", k=a.k, train_start=a.train_start, train_end=a.train_end, **save)
    # how much of the coronal-hole information they already carry: correlation with the kmunet area at lag 0
    try:
        ch = pd.concat([pd.read_parquet(f) for f in sorted((DATA / "ch_features").glob("ch_*.parquet"))])
        m = out.merge(ch[["target_utc", "kmunet_frac", "kmunet_frac_cm15"]], on="target_utc", how="inner")
        for c in ("kmunet_frac", "kmunet_frac_cm15"):
            r = [abs(m[c].corr(m[f"dino_{k}{i}"])) for k in KINDS for i in (1, 2, 3)]
            r = [x for x in r if np.isfinite(x)]
            print(f"  max |corr| of the first 3 PCs with {c}: {max(r):.2f}" if r else f"  {c}: no overlap")
    except Exception as e:  # noqa: BLE001
        print(f"  (no comparison with ch_features: {e})")
    print("->", od, "and", rd / "pca.npz")


if __name__ == "__main__":
    main()
