#!/usr/bin/env python3
"""DINO live parity (9 Nov): does the live path compute the same DINO features as the offline extraction?

The live path = swp.aia.dino.prep_pair + Embedder(model_dir=<bundle>/dino) (ViT code and weights from the bundle,
no network) + PCA(<bundle>/dino/pca.npz), as swp.live.images.dino_process runs it in the container.
  (1) archive: --n targets spread over 2010-2026, the archive FITS through the live path vs the stored table
      ($SWP_DATA/dino_features, made by dino_embed.py + dino_pca.py). Expected ~0 (float rounding).
  (2) NRT (--nrt): recent targets whose images came from the final tree, the NRT image of the same observation
      from jsoc1 (scripts/aia/nrt_parity.py helpers) vs the final one, both through the live path. This is what
      changes live (training and test used the final archive). Reported in training standard deviations of each
      PC, like nrt_parity.py for the coronal-hole features (kmunet: <= 0.03 sd).

    python scripts/live/dino_parity.py --bundle $SWP_RESULTS/bundle/candidate_v5avg_r25_dino --n 40 [--nrt --n-nrt 30]
Output: $SWP_RESULTS/dino/parity_archive.csv, parity_nrt.csv
"""
import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "aia"))

from swp.aia import dino as DN  # noqa: E402
from swp.paths import DATA, RESULTS  # noqa: E402

TRAIN = ("2010-06-01", "2023-06-30 23:59")


def live_pcs(emb, pca, p193, p211):
    p = DN.prep_pair(str(p193), str(p211))
    return pca.row(emb.forward(p)), p


def train_sd(table, names):
    t = pd.to_datetime(table.t_obs, utc=True, format="ISO8601")
    tr = (t >= pd.Timestamp(TRAIN[0], tz="UTC")) & (t <= pd.Timestamp(TRAIN[1], tz="UTC"))
    return table.loc[tr, names].std()


def archive(emb, pca, ref, sd, n):
    from extract_features import targets_for_year
    names = pca.names()
    ref = ref[ref[names[0]].notna()].reset_index(drop=True)
    pick = ref.iloc[np.unique(np.linspace(0, len(ref) - 1, n).round().astype(int))]
    rows = []
    paths_by_year = {}
    for _, r in pick.iterrows():
        y = int(str(r.target_utc)[:4])
        if y not in paths_by_year:
            paths_by_year[y] = targets_for_year(DATA / "aia_synoptic", y, hmi_fill=False)
        paths = paths_by_year[y].get(r.target_utc)
        if paths is None:
            rows.append({"target_utc": r.target_utc, "error": "no FITS"})
            continue
        live, _ = live_pcs(emb, pca, paths[193], paths[211])
        d = np.array([live[c] for c in names], float) - r[names].to_numpy(float)
        rows.append({"target_utc": r.target_utc, "max_abs": float(np.nanmax(np.abs(d))),
                     "max_abs_sd": float(np.nanmax(np.abs(d) / sd[names].to_numpy(float))), "error": ""})
    df = pd.DataFrame(rows)
    ok = df[df.error == ""]
    print(f"(1) archive: {len(ok)} of {len(df)} targets ({pick.target_utc.iloc[0]} -> {pick.target_utc.iloc[-1]}); "
          f"live path vs stored table: max |diff| {ok.max_abs.max():.3g} (PC units), {ok.max_abs_sd.max():.3g} train sd; "
          f"median per-target max {ok.max_abs.median():.3g}", flush=True)
    return df


def nrt(emb, pca, sd, n, start, end):
    import nrt_parity as NP
    src, nout = DATA / "aia_synoptic", DATA / "aia_nrt_parity"
    tg = NP.final_targets(src, start, end)
    keys = sorted(tg)
    keys = [keys[i] for i in np.unique(np.linspace(0, len(keys) - 1, min(n, len(keys))).astype(int))] if keys else []
    names = pca.names()
    rows = []
    for t in keys:
        pf, pn = tg[t], {}
        for k in (193, 211):
            hit = NP.nrt_aia(NP.t_of(pf[k].name), k)
            f = NP.fetch(hit[0], hit[1], nout / str(k)) if hit else None
            if f:
                pn[k] = f
        if len(pn) < 2:
            rows.append({"target_utc": t, "error": "no NRT pair"})
            continue
        try:
            a, pa = live_pcs(emb, pca, pf[193], pf[211])
            b, pb = live_pcs(emb, pca, pn[193], pn[211])
        except Exception as e:  # noqa: BLE001
            rows.append({"target_utc": t, "error": f"{type(e).__name__}: {e}"[:200]})
            continue
        r = {"target_utc": t, "error": "", "quality_nrt": pb["quality"]}
        r.update({f"{c}|final": a[c] for c in names})
        r.update({f"{c}|nrt": b[c] for c in names})
        rows.append(r)
    df = pd.DataFrame(rows)
    ok = df[df.error == ""] if len(df) else df
    print(f"\n(2) NRT vs final: {len(ok)} of {len(df)} targets ({start:%Y-%m-%d} -> {end:%Y-%m-%d}); differences in "
          "training sd of each PC (kmunet features: <= 0.03 sd)", flush=True)
    if len(ok):
        S = []
        for c in names:
            x, y = ok[f"{c}|final"].to_numpy(float), ok[f"{c}|nrt"].to_numpy(float)
            k = np.isfinite(x) & np.isfinite(y)
            S.append({"pc": c, "n": int(k.sum()), "mean_diff_sd": float(np.mean(y[k] - x[k]) / sd[c]),
                      "mae_sd": float(np.mean(np.abs(y[k] - x[k])) / sd[c]),
                      "max_abs_sd": float(np.max(np.abs(y[k] - x[k])) / sd[c]),
                      "corr": float(np.corrcoef(x[k], y[k])[0, 1]) if k.sum() > 2 else np.nan})
        S = pd.DataFrame(S)
        print(S.round(3).to_string(index=False))
        print(f"   worst PC: mean |diff| {S.mae_sd.max():.3f} sd ({S.pc[S.mae_sd.idxmax()]}), max {S.max_abs_sd.max():.3f} sd; "
              f"lowest corr {S['corr'].min():.3f}")
        S.to_csv(RESULTS / "dino" / "parity_nrt_summary.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--nrt", action="store_true")
    ap.add_argument("--n-nrt", type=int, default=30)
    ap.add_argument("--start", default=None, help="NRT window start (default: 45 days ago)")
    ap.add_argument("--end", default=None, help="NRT window end (default: 10 days ago)")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    d = Path(a.bundle) / "dino"
    emb, pca = DN.Embedder(model_dir=d, device="cpu", threads=a.threads), DN.PCA(d / "pca.npz")
    from swp.features.aia import load_table
    ref = load_table(DATA / "dino_features", drop_bad_quality=True)
    sd = train_sd(ref, pca.names())
    out = RESULTS / "dino"
    out.mkdir(parents=True, exist_ok=True)
    archive(emb, pca, ref, sd, a.n).to_csv(out / "parity_archive.csv", index=False)
    if a.nrt:
        now = datetime.now(timezone.utc)
        start = datetime.fromisoformat(a.start).replace(tzinfo=timezone.utc) if a.start else now - timedelta(days=45)
        end = datetime.fromisoformat(a.end).replace(tzinfo=timezone.utc) if a.end else now - timedelta(days=10)
        nrt(emb, pca, sd, a.n_nrt, start, end).to_csv(out / "parity_nrt.csv", index=False)
    print("->", out)


if __name__ == "__main__":
    main()
