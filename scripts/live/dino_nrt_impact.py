#!/usr/bin/env python3
"""How much does the NRT-vs-final difference of the DINO features move the forecast? (10 Nov)

Training and every offline number used the DINO features of the FINAL AIA archive; live, the container only
has the NRT images of the same observations, and dino_parity.py found the DINO components 0.015-0.075 sd
apart (max 0.23 sd), ~10x the coronal-hole features. This script turns that into km/s on the full system of
the bundle (A + B average, image Ridge DINO, regime), isolating the DINO part:

  1. N recent issue times (00/06/12/18 UTC, spread over [--start, --end]); for each, the DINO table rows the
     forecast uses at its 8 lags (same selection as features.aia.build_features: latest T_OBS <= t0 - 18 min
     - lag, at most 14 h old).
  2. For each of those rows whose images came from the final tree: the NRT 193 / 211 of the same observation
     from jsoc1 (nrt_parity.py helpers) through the live DINO path of the bundle (swp.aia.dino: prep_pair,
     ViT from <bundle>/dino, PCA) -> NRT components. An NRT image whose QUALITY has bad bits other than the
     NRT flag is dropped live: its DINO columns are set empty here too.
  3. forecast() in archive mode twice per t0 with the same ACE frame and the same coronal-hole table:
     (a) the stored DINO table (final images), (b) the same table with those rows replaced by the NRT values.
     Difference (b) - (a) = the DINO NRT effect, on the system output and on the image Ridge / regime p.
Reference for the coronal-hole features (nrt_parity.py, 24 Oct): image Ridge change <= 0.4 / 0.5 / 0.8 km/s
(max per band, before the blend weight).

    OPENBLAS_NUM_THREADS=1 SWP_TORCH_THREADS=8 python scripts/live/dino_nrt_impact.py \
        --bundle $SWP_RESULTS/bundle/candidate_v5avg_r25_dino --n 16
Output: $SWP_RESULTS/dino/nrt_impact_t0.csv (per t0), nrt_impact_rows.csv (per replaced table row)
"""
import argparse
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "aia"))

import nrt_parity as NP  # noqa: E402

import swp.live.forecast as FC  # noqa: E402
from swp.aia import dino as DN  # noqa: E402
from swp.data.frame import load_frame  # noqa: E402
from swp.features import aia as AIA  # noqa: E402
from swp.live.images import NRT_QUALITY_BITS  # noqa: E402
from swp.paths import DATA, RESULTS  # noqa: E402

DAY = 86400 * 10**9

# capture the image Ridge / regime output of each forecast (forecast() calls the module-level image_part)
_CAPTURED = []
_image_part = FC.image_part


def _rec(*a, **k):
    r = _image_part(*a, **k)
    _CAPTURED.append(r)
    return r


FC.image_part = _rec


def ts_utc(x):
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def needed_rows(dfe, feats, t0s, acfg, lags):
    """{t0: [table row index used at each lag]} with the selection of build_features (extra tables)."""
    g = np.flatnonzero(np.isfinite(dfe[feats[0]].to_numpy(float)))
    times = dfe._t.to_numpy()[g]
    avail = int(acfg.get("availability_min", 18) * 60 * 10**9)
    max_age = int(acfg.get("max_age_h", 14) * 3600 * 10**9)
    out = {}
    for t0 in t0s:
        t0n = t0.value
        rows = []
        for lag in lags:
            cutoff = t0n - avail - lag * DAY
            i = np.searchsorted(times, cutoff, side="right") - 1
            if i >= 0 and cutoff - times[i] <= max_age:
                rows.append(int(g[i]))
        out[t0] = rows
    return out


def fetch_nrt(item):
    """(row, final paths) -> (row, {193: path, 211: path} or None, note)."""
    row, pf = item
    pn = {}
    for k in (193, 211):
        try:
            hit = NP.nrt_aia(NP.t_of(Path(pf[k]).name), k)
            f = NP.fetch(hit[0], hit[1], DATA / "aia_nrt_parity" / str(k)) if hit else None
        except Exception as e:  # noqa: BLE001
            return row, None, f"{type(e).__name__}: {e}"[:120]
        if not f:
            return row, None, f"no NRT {k}"
        pn[k] = f
    return row, pn, ""


def band_stats(d, bands, prefix):
    out = {}
    for lo, hi in bands:
        x = np.abs(d[lo - 1:hi])
        out[f"{prefix}_max_{lo}_{hi}"] = float(np.nanmax(x))
        out[f"{prefix}_mean_{lo}_{hi}"] = float(np.nanmean(x))
    out[f"{prefix}_signed_mean"] = float(np.nanmean(d))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--n", type=int, default=16, help="issue times")
    ap.add_argument("--start", default="2026-08-20")
    ap.add_argument("--end", default="2026-10-25", help="clipped to the ACE frame and the final image archive")
    ap.add_argument("--workers", type=int, default=3, help="parallel NRT downloads (jsoc1 gives 503 with many)")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    t_start = time.time()
    b = FC.Bundle(a.bundle)
    members = b.systems["cand"].get("members") or [b.systems["cand"]]
    run_b = members[0]["image_ridge"]
    acfg = b.cfg(run_b)["aia"]
    ext = [e for e in acfg.get("extra") or [] if e["prefix"].startswith("dino")]
    if not ext:
        sys.exit(f"{run_b} has no DINO features: wrong bundle")
    ext = ext[0]
    lags = ext.get("lags_days", acfg.get("lags_days", [0, 1, 2, 3, 4, 5, 6, 27]))
    drop = acfg.get("drop_bad_quality", True)

    frame = load_frame(b.cfg(members[0]["ensemble"])["data"])
    table = AIA.load_table(DATA / acfg.get("dir", "ch_features"), drop)
    dfe = AIA.load_table(DATA / ext["dir"], drop)
    pca = DN.PCA(Path(a.bundle) / "dino" / "pca.npz")
    feats = pca.names()
    print(f"archive loaded in {time.time() - t_start:.0f} s: ACE frame to {frame.index.max()}, DINO table "
          f"{len(dfe)} rows to {pd.Timestamp(dfe._t.max())}", flush=True)

    # final images available (synoptic index); the newest targets may only have NRT files
    start, end = ts_utc(a.start), ts_utc(a.end)
    tg = NP.final_targets(DATA / "aia_synoptic", (start - pd.Timedelta(days=29)).to_pydatetime(), end.to_pydatetime())
    final = {ts_utc(k): v for k, v in tg.items()}
    last_final = max(final) if final else start
    end = min(end, ts_utc(frame.index.max()) - pd.Timedelta(hours=2), last_final + pd.Timedelta(hours=12))
    grid = pd.date_range(start.ceil("6h"), end.floor("6h"), freq="6h", tz="UTC")
    t0s = list(grid[np.unique(np.linspace(0, len(grid) - 1, a.n).round().astype(int))])
    print(f"{len(t0s)} issue times {t0s[0]} -> {t0s[-1]} (last final image target {last_final})", flush=True)

    use = needed_rows(dfe, feats, t0s, acfg, lags)
    rows = sorted({r for v in use.values() for r in v})
    tgt = {r: ts_utc(dfe.target_utc.iloc[r]) for r in rows}
    todo = [(r, final[tgt[r]]) for r in rows if tgt[r] in final]
    print(f"{len(rows)} DINO table rows used by these t0 ({sum(len(v) for v in use.values())} lag slots); "
          f"{len(todo)} with final 193/211 to replace by NRT; downloading with {a.workers} threads", flush=True)
    t = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        got = list(ex.map(fetch_nrt, todo))
    print(f"NRT downloads {time.time() - t:.0f} s: {sum(p is not None for _, p, _ in got)} pairs", flush=True)

    emb = DN.Embedder(model_dir=Path(a.bundle) / "dino", device="cpu", threads=a.threads)
    tobs = pd.to_datetime(dfe.t_obs, utc=True)
    sd = dfe.loc[(tobs >= ts_utc("2010-06-01")) & (tobs <= ts_utc("2023-06-30 23:59")), feats].std()   # train sd
    mod = dfe.copy()
    rec = []
    pf_of = dict(todo)
    for i, (r, pn, note) in enumerate(got):
        info = {"row": r, "target_utc": str(tgt[r]), "note": note}
        if pn is None:
            rec.append({**info, "replaced": False})
            continue
        try:
            p = DN.prep_pair(str(pn[193]), str(pn[211]))
            v = pca.row(emb.forward(p))
            if i < 3:                                    # the live path on the final pair must give the table
                vf = pca.row(emb.forward(DN.prep_pair(str(pf_of[r][193]), str(pf_of[r][211]))))
                info["final_check_max_abs"] = float(np.nanmax(np.abs([vf[c] - dfe.at[r, c] for c in feats])))
        except Exception as e:  # noqa: BLE001
            rec.append({**info, "replaced": False, "note": f"{type(e).__name__}: {e}"[:120]})
            continue
        bad = (int(p["quality"]) & ~int(NRT_QUALITY_BITS)) != 0
        d = np.array([v[c] - dfe.at[r, c] for c in feats], float) / sd[feats].to_numpy(float)
        mod.loc[r, feats] = np.nan if bad else [v[c] for c in feats]
        rec.append({**info, "replaced": True, "nrt_quality": int(p["quality"]), "dropped_bad_quality": bad,
                    "max_abs_sd": float(np.nanmax(np.abs(d))), "mean_abs_sd": float(np.nanmean(np.abs(d)))})
    R = pd.DataFrame(rec)
    if not len(R) or not R.replaced.any():
        sys.exit("no row could be replaced by its NRT images (see the notes): nothing to compare")
    ok = R[R.replaced]
    print(f"replaced {len(ok)} of {len(rows)} rows ({int(ok.get('dropped_bad_quality', pd.Series(dtype=bool)).sum())} "
          f"emptied for bad NRT quality); per row |NRT - final| mean {ok.mean_abs_sd.mean():.3f} sd, "
          f"max {ok.max_abs_sd.max():.3f} sd", flush=True)
    if "final_check_max_abs" in R:
        print(f"check, live path on the final pair vs table (first rows): max |diff| "
              f"{R.final_check_max_abs.max():.3g} (expected ~0)", flush=True)

    bands = [tuple(x) for x in b.rules["bands"]]
    arch_o = {"frame": frame, "table": table, "extra": {ext["dir"]: dfe}}
    arch_n = {"frame": frame, "table": table, "extra": {ext["dir"]: mod}}
    rep_rows = set(ok.row)
    out = []
    with tempfile.TemporaryDirectory() as work:
        for i, t0 in enumerate(t0s):
            _CAPTURED.clear()
            yo, do = FC.forecast(t0, b, Path(work) / f"o{i}", "archive", arch_o, "train")
            io = _CAPTURED[-1] if _CAPTURED else None
            _CAPTURED.clear()
            yn, dn = FC.forecast(t0, b, Path(work) / f"n{i}", "archive", arch_n, "train")
            inn = _CAPTURED[-1] if _CAPTURED else None
            nrep = sum(1 for r in use[t0] if r in rep_rows)
            row = {"t0": t0, "system": do.get("system"), "level_final": do.get("level"), "level_nrt": dn.get("level"),
                   "lags_used": len(use[t0]), "lags_replaced": nrep,
                   "errors": len(do.get("errors", [])) + len(dn.get("errors", []))}
            row.update(band_stats(yn - yo, bands, "sys"))
            if io is not None and inn is not None:
                row.update(band_stats(inn[0] - io[0], bands, "ridge"))
                row["regime_p_max"] = float(np.nanmax(np.abs(inn[1] - io[1])))
            out.append(row)
            print(f"  {t0:%Y-%m-%d %H} UTC: {row['lags_replaced']}/{row['lags_used']} lags NRT, system max |diff| "
                  f"{max(row[k] for k in row if k.startswith('sys_max')):.2f} km/s", flush=True)
    T = pd.DataFrame(out)
    pd.set_option("display.width", 240)
    print("\nper t0 (km/s; sys = A + B system output, ridge = DINO image Ridge before the blend weight):")
    cols = ["t0", "system", "lags_replaced"] + [c for c in T.columns if c.startswith(("sys_max", "ridge_max"))] + \
        [c for c in ("regime_p_max", "errors") if c in T]
    print(T[cols].round(2).to_string(index=False))
    print("\nsummary over t0 (median / 90th pct / max of the per-t0 max |NRT - final|, km/s):")
    for c in [c for c in T.columns if c.startswith(("sys_max", "ridge_max"))]:
        x = T[c].to_numpy(float)
        print(f"  {c:16s} {np.nanmedian(x):6.2f} / {np.nanpercentile(x, 90):6.2f} / {np.nanmax(x):6.2f}")
    print(f"  signed mean system change {T.sys_signed_mean.mean():+.2f} km/s; same level in both runs: "
          f"{(T.level_final == T.level_nrt).all()}; reference coronal-hole NRT (Ridge, max per band): 0.4 / 0.5 / 0.8")
    d = RESULTS / "dino"
    d.mkdir(parents=True, exist_ok=True)
    T.to_csv(d / "nrt_impact_t0.csv", index=False)
    R.to_csv(d / "nrt_impact_rows.csv", index=False)
    print(f"-> {d}/nrt_impact_t0.csv, nrt_impact_rows.csv ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
