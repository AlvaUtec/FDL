#!/usr/bin/env python3
"""P3 follow-up (26 Nov 07:50): is the difference between the two live forecasts of each issue time only the CME
expert? phase_e_p3.py ran the `_cme` forecast first (downloading) and the forecast without cme second (served from
the answers of the first, but a URL the first did not ask for is downloaded then, and the image fetcher has a time
budget), so the two can see different inputs. Here the clean comparison: the forecast without cme vs that same
forecast + the expert computed offline (swp.live.cme.expert on the runs of $SWP_DATA/donki, the rule of the bundle,
then the clip): exactly what the live code does on the same inputs (P1: difference 0).

    python scripts/live/phase_e_p3_check.py [--out $SWP_RESULTS/phase_e/p3]
Output: <out>/p3_check.csv (per issue time), p3_check.json; the same scores and blocks as phase_e_p3.py score.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase_e_l1 as L1  # noqa: E402
import phase_e_p3 as P3  # noqa: E402

from swp.live import cme as C  # noqa: E402
from swp.paths import RESULTS  # noqa: E402

H = 72


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(RESULTS / "phase_e" / "p3"))
    ap.add_argument("--bundle", default=str(RESULTS / "bundle" / "candidate_v5avg_r26_mix_lag7_cme"))
    a = ap.parse_args()
    out = Path(a.out)
    rule = json.load(open(Path(a.bundle) / "candidate.json"))["rules"]["cme"]
    clip = json.load(open(Path(a.bundle) / "candidate.json"))["rules"].get("clip_kms", [200.0, 1500.0])
    runs, _ = L1.load_runs()
    R = [json.loads(f.read_text()) for f in sorted((out / "t0").glob("*.json"))]
    R = [r for r in R if "cme" in r and "base" in r and "failed" not in r]
    T = pd.DatetimeIndex(pd.to_datetime([r["t0"] for r in R], format="%Y%m%dT%H%M%SZ", utc=True))
    Pc = np.asarray([r["cme"]["y"] for r in R], float)
    Pb = np.asarray([r["base"]["y"] for r in R], float)
    Pe = np.empty_like(Pb)
    rows = []
    for i, (t, r) in enumerate(zip(T, R)):
        y, info = C.expert(Pb[i], int(t.value), runs, rule)
        Pe[i] = np.clip(y, clip[0], clip[1])
        live_ids = sorted(r.get("donki", {}).get("arrivals") or [])
        rows.append({"t0": r["t0"], "arrivals_live": " ".join(live_ids),
                     "same_arrivals": live_ids == sorted(x["id"] for x in info["arrivals"]),
                     "shift_clean": float((Pe[i] - Pb[i]).max()), "shift_runs": float((Pc[i] - Pb[i]).max()),
                     "min_runs": float((Pc[i] - Pb[i]).min()), "runs_vs_clean": float(np.abs(Pc[i] - Pe[i]).max()),
                     "sec_cme": r["cme"]["seconds"], "sec_base": r["base"]["seconds"], "urls": r.get("urls"),
                     "url_errors": r.get("url_errors")})
    D = pd.DataFrame(rows)
    D.to_csv(out / "p3_check.csv", index=False)
    bad = D[D.runs_vs_clean > 1e-6]
    print(f"{len(D)} issue times | arrivals of the live run = arrivals from the archive: {int(D.same_arrivals.sum())}/{len(D)}")
    print(f"the two runs differ by more than the expert (|cme run - (base + expert)| > 1e-6): {len(bad)} issue times; "
          f"lowered anywhere: {int((D.min_runs < -1e-9).sum())}; clean shift > 0: {int((D.shift_clean > 0).sum())}, "
          f"largest {D.shift_clean.max():.2f} km/s")
    if len(bad):
        pd.set_option("display.width", 220)
        print(bad.sort_values("runs_vs_clean", ascending=False).head(30).round(2).to_string(index=False))
    now = pd.Timestamp.now(tz="UTC")
    work = out / "ace_check"
    work.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(T.min().tz_localize(None).to_period("M"), now.tz_localize(None).to_period("M"), freq="M")
    obs = {k: P3.observed(months, work, sm) for k, sm in (("y0", 0), ("y8", 8))}
    tau = (T.as_unit("ns").asi8[:, None] + np.arange(1, H + 1)[None, :] * 3600 * 10**9).ravel()
    Y = {k: s.reindex(pd.DatetimeIndex(tau, tz="UTC")).to_numpy(float).reshape(len(T), H) for k, s in obs.items()}
    print(f"observed ACE (status 0) up to {obs['y0'].last_valid_index()}")
    res = {"n": len(D), "n_inputs_differ": int(len(bad))}
    print(f"\n{'=' * 20} P3 clean: forecast without cme vs the same + the expert {'=' * 20}")
    for k in ("y0", "y8"):
        s = P3.pair_scores(Y[k], Pb, Pe)
        res[k] = s
        print(f"{k}: {s['n_t0']} issue times, {s['n_pairs']} pairs | official score {s['base']['score']:.3f} -> "
              f"{s['cme']['score']:.3f} ({s['score_%']:+.2f} %) | plain RMSE {s['rmse_%']:+.2f} % | bias "
              f"{s['base']['bias']:+.1f} -> {s['cme']['bias']:+.1f} km/s")
    ok = D.runs_vs_clean.to_numpy() <= 1e-6
    if (~ok).any() and ok.any():
        s = P3.pair_scores(Y["y0"][ok], Pb[ok], Pc[ok])
        print(f"y0, only the {int(ok.sum())} issue times where the two runs differ only by the expert: "
              f"{s['score_%']:+.2f} %")
    res["alarm_clean"] = bool(res["y0"]["score_%"] > P3.ALARM)
    print(f"ALARM (y0, clean, worse than +{P3.ALARM} %): {'YES' if res['alarm_clean'] else 'no'}")
    act = D.shift_clean.to_numpy() > 0
    if act.any():
        s = P3.pair_scores(Y["y0"][act], Pb[act], Pe[act])
        print(f"only the {int(act.sum())} issue times with a clean shift (y0): {s['score_%']:+.2f} %, plain RMSE "
              f"{s['rmse_%']:+.2f} %, bias {s['base']['bias']:+.1f} -> {s['cme']['bias']:+.1f}")
        print("per issue time with a shift (y0; observed leads only): t0, arrivals, shift, RMSE base -> cme, mean obs")
        for i in np.where(act)[0]:
            m = np.isfinite(Y["y0"][i])
            if m.any():
                eb = np.sqrt(np.mean((Pb[i][m] - Y["y0"][i][m]) ** 2))
                ec = np.sqrt(np.mean((Pe[i][m] - Y["y0"][i][m]) ** 2))
                print(f"  {R[i]['t0']} {D.arrivals_live[i]:40s} {D.shift_clean[i]:6.1f} | {eb:6.1f} -> {ec:6.1f} | "
                      f"obs {np.nanmean(Y['y0'][i]):5.0f}, base {Pb[i][m].mean():5.0f}")
    (out / "p3_check.json").write_text(json.dumps(res, indent=1, default=str))
    print("\n->", out)


if __name__ == "__main__":
    main()
