#!/usr/bin/env python3
"""Track T (25 Nov, plan_semana section 3.6): the TFT against cand + L1, and its variable-selection weights by stratum.

  cand_l1  mix + the CME expert with rules["cme"] of the bundle candidate_v5avg_r26_mix_lag7_cme (the level that passed)
  tft      mean of the TFT seeds found (predictions tft_s<seed> of the run --run, trained 2010-2016 like the image
           run of validation / test; on 2025-07 -> the same models: no r26 retraining)
  tft_l1   tft + the same CME expert (informative)
Rule (fixed before the numbers; B3 against cand + L1): validation mean < 0, CI < 0, >= 60 % of blocks; test mean < 0,
CI < 0; 2025-07 -> mean < 0 and >= 4/6; plain RMSE not worse than +0.5 % (test and 2025-07 ->); D-E6 window
(2026-07-24 ->) not worse than +0.5 %. 2025-07 -> and the D-E6 window are looked at only if validation and test pass.
Variable selection by stratum (ICME = R&C event or +-24 h of an IPS shock; false alarm = CME kernel of 18 h > 0
without ICME; quiet = no kernel of 24 h and no ICME), on validation and test: mean static weight of each variable,
mean past weight of each ACE channel, mean future weight of each known-future variable, per stratum.

    OPENBLAS_NUM_THREADS=1 python scripts/live/phase_t_check.py [--run x3h_kmunet_s8_mix_cme]
Output: $SWP_RESULTS/phase_t/{candidates,blocks,checks,vsn_static,vsn_past,vsn_future}.csv, decision.json
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mix_check as MC  # noqa: E402
import phase_c_check as PC  # noqa: E402
import phase_e_l1 as L1  # noqa: E402

from swp.eval import metrics as M  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.live import cme as C  # noqa: E402
from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

H = 72
HT, HW = PC.HEAD_T, PC.HEAD_W
P_ = lambda x: "PASS" if x else "fail"  # noqa: E731
D6_FROM = "2026-07-24"


def get(K, period, cand, ref):
    r = K[(K.period == period) & (K.target == HT) & (K.weight == HW) & (K.cand == cand) & (K.ref == ref)]
    return r.iloc[0] if len(r) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="x3h_kmunet_s8_mix_cme")
    ap.add_argument("--bundle", default=str(RESULTS / "bundle" / "candidate_v5avg_r26_mix_lag7_cme"))
    ap.add_argument("--out", default=str(RESULTS / "phase_t"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 500)
    cfg = load_cfg(ROOT / "configs" / f"trained_{a.run}.yaml")
    rd = run_dir(cfg)
    seeds = sorted(p.name for p in (rd / "predictions").glob("tft_s*") if any(p.glob("shard_*.parquet")))
    if not seeds:
        raise SystemExit(f"no TFT predictions under {rd / 'predictions'} (scripts/trained/train_tft.py)")
    for s in seeds:
        h = json.load(open(rd / "models" / "tft" / f"history_{s[4:]}.json"))
        print(f"{s}: {len(h['history'])} epochs, best weighted val MSE {h['best_val_wmse']:.1f}, "
              f"{h['train_seconds']:.0f} s")
    rule = json.load(open(Path(a.bundle) / "candidate.json"))["rules"]["cme"]
    lam = np.repeat(np.asarray(rule["lambda"], float), [hi - lo + 1 for lo, hi in BL.BANDS])
    S = PC.setup()
    runs, _ = L1.load_runs()
    truth = L1.truth_ns()
    print(f"\n{'=' * 30} Track T: TFT ({len(seeds)} seeds) vs cand + L1; {HT}, weight {HW} {'=' * 30}")
    rows, blocks, checks, keep = [], [], [], {}
    pairs = [("tft", "cand_l1"), ("tft", "mix"), ("tft_l1", "cand_l1"), ("cand_l1", "mix")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for period in ("val", "test", "recent"):
            T = S["per"][period]
            mix = MC.avg(PC.ENS_M, PC.IMG_LIVE_M if period == "recent" else PC.IMG_VAL_M, T, S["Wmix"])
            Sx, Ax = L1.terms(T, runs, rule, float(rule["margin_h"]))
            tft = np.mean([MC.preds(a.run, s, T) for s in seeds], axis=0)
            P = {"mix": mix, "cand_l1": C.apply_expert(mix, Sx, Ax, lam), "tft": tft, "tft_l1": C.apply_expert(tft, Sx, Ax, lam)}
            PC.score(period, P, S["Ys"], T, pairs, rows, blocks, checks)
            keep[period] = (T, P)
    Cc, K = PC.save(out, "t", rows, blocks, checks)
    for period in ("val", "test"):
        PC.show(Cc, period)
    k = K[(K.weight == HW) & (K.target == HT)]
    print(k[k.period != "recent"].round(2).to_string(index=False))
    bl = pd.concat(blocks)
    bl = bl[(bl.target == HT) & (bl.weight == HW)]

    def rmse_rel(period, cand, ref):
        g = bl[bl.period == period]
        return float(100 * ((g[g.cand == cand].set_index("block").rmse / g[g.cand == ref].set_index("block").rmse).mean() - 1))

    v, t = get(K, "val", "tft", "cand_l1"), get(K, "test", "tft", "cand_l1")
    ok1 = bool(v["mean_%"] < 0 and v["hi_%"] < 0 and v["frac_better"] >= 0.6)
    ok2 = bool(t["mean_%"] < 0 and t["hi_%"] < 0)
    line = (f"RULE T (tft vs cand + L1): (1) validation {v['mean_%']:+.2f} % [{v['lo_%']:+.2f}, {v['hi_%']:+.2f}] {v['better']} "
            f"{P_(ok1)} | (2) test {t['mean_%']:+.2f} % [{t['lo_%']:+.2f}, {t['hi_%']:+.2f}] {t['better']} {P_(ok2)}")
    res = {"val": ok1, "test": ok2, "recent": None, "rmse": None, "d6": None}
    if ok1 and ok2:
        r = get(K, "recent", "tft", "cand_l1")
        ok3 = bool(r["mean_%"] < 0 and r["frac_better"] >= 4 / 6 - 1e-9)
        rr = [rmse_rel(p, "tft", "cand_l1") for p in ("test", "recent")]
        ok4 = all(x <= 0.5 for x in rr)
        T6, P6 = keep["recent"]
        sel = T6 >= pd.Timestamp(D6_FROM, tz="UTC")
        Y6 = S["Ys"][HT].reindex(T6[sel]).to_numpy()
        okm = np.isfinite(Y6) & np.isfinite(P6["tft"][sel]) & np.isfinite(P6["cand_l1"][sel])
        Yc = np.where(okm, Y6, np.nan)
        d6 = 100 * (M.official_score(Yc, np.nan_to_num(P6["tft"][sel])) / M.official_score(Yc, np.nan_to_num(P6["cand_l1"][sel])) - 1)
        ok5 = bool(d6 <= 0.5)
        line += (f" | (3) 2025-07 -> {r['mean_%']:+.2f} % [{r['lo_%']:+.2f}, {r['hi_%']:+.2f}] {r['better']} {P_(ok3)} | "
                 f"(4) RMSE test / 2025-07 -> {rr[0]:+.2f} / {rr[1]:+.2f} % {P_(ok4)} | (5) D-E6 window {d6:+.2f} % {P_(ok5)}")
        res.update(recent=ok3, rmse=ok4, d6=ok5)
        PC.show(Cc, "recent")
        print(k[k.period == "recent"].round(2).to_string(index=False))
    else:
        line += " | (3)-(5) not looked at"
    res["passed"] = bool(all(res[x] for x in ("val", "test", "recent", "rmse", "d6")))
    print(line + f"  ->  {'PASS' if res['passed'] else 'does not pass'}")

    # ---------------------------------------------------------------- variable selection by stratum
    vs = [np.load(rd / "models" / "tft" / f"vsn_{s[4:]}.npz") for s in seeds]
    z = vs[0]
    t_ns = z["t0"]
    Wst = np.mean([x["static"].astype(np.float32) for x in vs], 0)
    Wpa = np.mean([x["past"].astype(np.float32) for x in vs], 0)
    Wfu = np.mean([x["future"].astype(np.float32) for x in vs], 0)
    sn, pn, fn = list(z["static_names"]), list(z["past_names"]), list(z["future_names"])
    out_s, out_p, out_f = [], [], []
    for period in ("val", "test"):
        T = keep[period][0]
        ix = pd.Index(t_ns).get_indexer(T.as_unit("ns").asi8)
        T, ix = T[ix >= 0], ix[ix >= 0]
        tau = T.as_unit("ns").asi8[:, None] + np.arange(1, H + 1)[None, :] * C.HOUR_NS
        icme = L1.icme_mask(tau, truth) & (tau <= truth[3])
        k18 = L1.terms(T, runs, {**rule, "sigma": 18.0, "gb_weight": 1.0}, float(rule["margin_h"]))[0]
        k24 = L1.terms(T, runs, {**rule, "sigma": 24.0, "gb_weight": 1.0}, float(rule["margin_h"]))[0]
        strata = {"ICME": icme, "false alarm": ~icme & (k18 > 0), "quiet": ~icme & (k24 == 0)}
        for name, m in strata.items():
            n = int(m.sum())
            if not n:
                continue
            w_t = m.sum(1)                                           # lead hours of the stratum per issue time
            out_s.append({"period": period, "stratum": name, "n_hours": n,
                          **dict(zip(sn, (Wst[ix] * w_t[:, None]).sum(0) / w_t.sum()))})
            out_p.append({"period": period, "stratum": name, "n_hours": n,
                          **dict(zip(pn, (Wpa[ix] * w_t[:, None]).sum(0) / w_t.sum()))})
            out_f.append({"period": period, "stratum": name, "n_hours": n,
                          **dict(zip(fn, Wfu[ix][m].mean(0)))})
    Vs, Vp, Vf = pd.DataFrame(out_s), pd.DataFrame(out_p), pd.DataFrame(out_f)
    for n_, df in (("vsn_static", Vs), ("vsn_past", Vp), ("vsn_future", Vf)):
        df.to_csv(out / f"{n_}.csv", index=False)
    top = Vs[sn].mean().sort_values(ascending=False).index[:15].tolist()
    print(f"\n== variable selection, static ({len(sn)} variables; the 15 with the largest mean weight; uniform = "
          f"{1 / len(sn):.3f})")
    print(Vs.set_index(["period", "stratum"])[["n_hours"] + top].round(3).T.to_string())
    print("== variable selection, past ACE channels (uniform = 0.200)")
    print(Vp.set_index(["period", "stratum"]).round(3).T.to_string())
    print(f"== variable selection, known future ({len(fn)} variables; uniform = {1 / len(fn):.3f})")
    print(Vf.set_index(["period", "stratum"]).round(3).T.to_string())
    json.dump({"seeds": seeds, "rule": res, "cme_rule": rule}, open(out / "decision.json", "w"), indent=1)
    print("\n->", out)


if __name__ == "__main__":
    main()
