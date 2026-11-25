#!/usr/bin/env python3
"""Phase C (18 Nov, claude/metrica_oficial_fdl.md section 7): one more round with the official Benchlab score on top
of the adopted mixed-loss system ("mix" = bundle candidate_v5avg_r26_mix). Stored predictions only, CPU.
The weights of the mix (w / lambda of A and B, chosen on validation with the official score) are READ from the
files the bundle was exported with and never refitted here.

  c1  Baselines (informative, no rule): persistence (the last speed before t0, as the models see it), 27-day
      recurrence (the speed one rotation before each target hour) and climatology (mean speed of the training
      period 2000-2016), against
      the active r26 system ("cur") and the mix; test 2021-04 -> 2025-03 (image Ridge 2010-2016, clean) and
      2025-07 -> (image Ridge r26, as submitted); y8 / y0 targets, weights timse / v / v2. Each baseline is scored
      on the pairs it shares with cur and mix (the number of pairs is printed).
  c2  Image part of the mix: the same ensembles and the same w / lambda with another image Ridge + regime
        mix_dino  x3h_kmunet_dino_s8_r25_mix   DINO features, trained to 2023-06          (C2)
        mix_r25   x3h_kmunet_s8_r25_mix        no DINO, trained to 2023-06                (C4.3)
        mix_r16   x3h_kmunet_s8_mix            trained 2010-2016                          (C4.3)
        mix_dino26  x3h_kmunet_dino_s8_r26_mix DINO features, trained to 2024-06 as the mix: only DINO changes
                    (added 18 Nov 17:30 before any C2 number was seen; second chain: --variants mix_dino26 --tag c2b)
      each against mix (x3h_kmunet_s8_r26_mix) on 2025-07 ->. RULE C2 (fixed in section 7 before running; C4.3 uses
      the same rule): the variant replaces the mix only if on 2025-07 ->, y8, TIMSE weight: mean change per 90-day
      block < 0, bootstrap 95 % CI upper bound < 0 and >= 4/6 blocks better; and not worse than +0.2 % with y0
      targets nor with the v and v^2 weights. Test 2021-04 -> 2025-03 is printed marked IN-SAMPLE (the r25 / r26
      image Ridges are trained there). Also printed, informative: mix_dino vs mix_r25 (DINO features vs training
      period), and the linear calibration fitted on validation on the mix applied on top of every variant
      (route A's rule cannot be evaluated for them: no clean test; never adopted from here).
  c4  A + B combination with the official score (informative; a different combination needs live code, so it is
      not packaged in this round): weight of A per lead band ("amix"), per band and regime-probability bin
      ("gate"), and one system on the mean of the two ensembles ("C"), all chosen on validation 2017-04 -> 2020
      (image Ridge 2010-2016) and scored against the 50 / 50 mix on validation, test and 2025-07 ->. Also the
      in-situ ensemble v4h_s8_mix25 (loss_mix 0.25) vs v4h_s8_mix, if it was trained.

    OPENBLAS_NUM_THREADS=1 python scripts/live/phase_c_check.py [--only c1,c2,c4]
Output: $SWP_RESULTS/phase_c/{c1,c2,c4}_{candidates,blocks,checks}.csv and c2_decision.json (read by phase_c_decide.py)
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

import mix_check as MC  # noqa: E402
from avg_deep import apply_gate, fit_gate, sysw, targets  # noqa: E402
from official_check import ALT, HEAD_T, HEAD_W, WEIGHTS, block_stats, fit_calib, paired  # noqa: E402

from swp.features import dataset as D  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

H = 72
SUF = "mix"
ENS_M = tuple(f"{e}_{SUF}" for e in MC.ENS)                    # v4h_s8_mix, v4oh_s8_mix
IMG_VAL_M, IMG_LIVE_M = f"{MC.IMG_VAL}_{SUF}", f"{MC.IMG_LIVE}_{SUF}"
VARIANTS = {"mix_dino": "x3h_kmunet_dino_s8_r25_mix", "mix_r25": "x3h_kmunet_s8_r25_mix", "mix_r16": IMG_VAL_M,
            "mix_dino26": "x3h_kmunet_dino_s8_r26_mix"}
DEFAULT_VARIANTS = "mix_dino,mix_r25,mix_r16"                 # the first chain (submit_phase_c.sh)
CONTEXT = {"mix_dino": "mix_r25", "mix_dino26": "mix_dino"}   # extra informative pair: variant vs this one, if available
LABEL = {"val": "validation 2017-04 -> 2020 (image Ridge 2010-2016)",
         "test": "test 2021-04 -> 2025-03 (image Ridge 2010-2016, clean)",
         "test_insample": "test 2021-04 -> 2025-03, IN-SAMPLE for the r25 / r26 image Ridges (informative only)",
         "recent": "2025-07 -> (the systems as they would be submitted)"}


def speed_series(cfg):
    """Hourly speed of the frame the models are trained on (status <= 8 for the s8 runs)."""
    from swp.data.frame import load_frame
    return load_frame(cfg["data"])["V"]


def recurrence27(v, T):
    tt = T.as_unit("ns").asi8[:, None] + (np.arange(1, H + 1)[None, :] * 3600 - 27 * 86400) * 10**9
    return v.reindex(pd.to_datetime(tt.ravel(), utc=True)).to_numpy(np.float64).reshape(len(T), H)


def setup():
    c8 = load_cfg(ROOT / "configs" / "trained_v4h_s8.yaml")
    ds, _ = D.load(run_dir(c8) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sp = np.asarray(ds["split"])
    cad = np.isin(tt.hour, c8["evaluate"]["issue_hours_utc"])
    per = {k: tt[cad & (sp == D.SPLIT_CODES[c])] for k, c in (("val", "val"), ("test", "test"), ("recent", "holdout"))}
    Wcur = [json.load(open(RESULTS / "x7_s8" / "x7b_weights.json"))["cand_s8"],
            json.load(open(RESULTS / "omni_s8" / "weights.json"))["cand_s8"]]
    key = f"cand_s8_{SUF}"
    Wmix = [json.load(open(RESULTS / "x7_s8_official" / "x7b_weights.json"))[key],
            json.load(open(RESULTS / "omni_s8_official" / "weights.json"))[key]]
    assert [w["ensemble"] for w in Wcur] == list(MC.ENS), [w["ensemble"] for w in Wcur]
    assert [w["ensemble"] for w in Wmix] == list(ENS_M), [w["ensemble"] for w in Wmix]
    print("weights read from the files of the bundles (not refitted): w ensemble per band 1-24 / 25-48 / 49-72 h; lambda")
    for name, Ws in (("cur (r26 active, TIMSE)", Wcur), ("mix (adopted, official)", Wmix)):
        for m, w in zip("AB", Ws):
            print(f"  {name:26s} {m}: w {w['w_ensemble']}  lambda {w['lambda']}")
    return {"cfg": c8, "ds": ds, "tt": tt, "per": per, "Ys": targets(tt), "Wcur": Wcur, "Wmix": Wmix}


def n_pairs(P, Y):
    ok = np.isfinite(Y)
    for p in P.values():
        ok &= np.isfinite(p)
    return int(ok.sum())


def score(period, P, Ys, T, pairs, rows, blocks, checks, extra=None):
    """Score the candidates P on their common pairs and add the paired rows `pairs` = [(cand, ref), ...]."""
    tabs = MC.score_tables(P, Ys, T)
    for (tgt, wname, k), t in tabs.items():
        rows.append({"period": period, "target": tgt, "weight": wname, "cand": k, "score": t.score.mean(),
                     "rmse": t.rmse.mean(), "wrmse": t.wrmse.mean(), "bias_kms": t.bias_kms.iloc[0], "n_blocks": len(t),
                     "n_pairs": n_pairs(P, Ys[tgt].reindex(T).to_numpy()), **(extra or {})})
        blocks.append(t.assign(period=period, target=tgt, weight=wname, cand=k, **(extra or {})).reset_index())
    for tgt in Ys:
        for wname in WEIGHTS:
            for k, r in pairs:
                if (tgt, wname, k) in tabs and (tgt, wname, r) in tabs:
                    checks.append({"period": period, "target": tgt, "weight": wname, "cand": k, "ref": r,
                                   **paired(tabs[(tgt, wname, k)].score, tabs[(tgt, wname, r)].score), **(extra or {})})


def show(C, period, cands=None, tgt=HEAD_T, wname=HEAD_W, extra=""):
    g = C[(C.period == period) & (C.target == tgt) & (C.weight == wname)]
    if cands:
        g = g[g.cand.isin(cands)]
    if not len(g):
        return
    print(f"\n== {period}: {LABEL.get(period, period)}; {tgt}, weight {wname}; {int(g.n_blocks.iloc[0])} blocks, "
          f"{int(g.n_pairs.iloc[0])} pairs{extra} (score = official, lower is better)")
    print(g.drop_duplicates("cand").set_index("cand")[["score", "rmse", "wrmse", "bias_kms"]].round(2).to_string())


def save(out, tag, rows, blocks, checks):
    C, K = pd.DataFrame(rows), pd.DataFrame(checks)
    C.to_csv(out / f"{tag}_candidates.csv", index=False)
    if blocks:
        pd.concat(blocks).to_csv(out / f"{tag}_blocks.csv", index=False)
    K.to_csv(out / f"{tag}_checks.csv", index=False)
    return C, K


def systems_cur_mix(S, T, recent):
    img, img_m = (MC.IMG_LIVE, IMG_LIVE_M) if recent else (MC.IMG_VAL, IMG_VAL_M)
    return {"cur": MC.avg(MC.ENS, img, T, S["Wcur"]), "mix": MC.avg(ENS_M, img_m, T, S["Wmix"])}


# ------------------------------------------------------------------------------------------------------------ C1
def c1(S, out):
    print("\n" + "=" * 30 + " C1: baselines with the official score (informative, no rule) " + "=" * 30)
    v = speed_series(S["cfg"])
    lo, hi = (pd.Timestamp(x, tz="UTC") for x in S["cfg"]["splits"]["train"])
    clim = float(np.nanmean(v[(v.index >= lo) & (v.index < hi + pd.Timedelta(days=1))].to_numpy()))
    print(f"climatology = mean speed of the frame over the training period of v4h_s8 ({lo.date()} -> {hi.date()}) "
          f"= {clim:.1f} km/s")
    base = pd.Series(np.asarray(S["ds"]["base"], np.float64), index=S["tt"])
    base = base[~base.index.duplicated()]
    rows, blocks, checks = [], [], []
    for period in ("test", "recent"):
        T = S["per"][period]
        P = systems_cur_mix(S, T, period == "recent")
        pers = np.repeat(base.reindex(T).to_numpy()[:, None], H, axis=1)
        B = {"persistence": pers, "recurrence27": recurrence27(v, T), "climatology": np.full((len(T), H), clim)}
        for name, b in B.items():                      # each baseline on the pairs it shares with cur and mix
            score(period, {name: b, **P}, S["Ys"], T, [("mix", name), ("cur", name), ("mix", "cur")], rows, blocks, checks,
                  {"table": name})
    C, K = save(out, "c1", rows, blocks, checks)
    for period in ("test", "recent"):
        for tgt in ("y8", "y0"):
            g = C[(C.period == period) & (C.target == tgt) & (C.weight == HEAD_W)]
            print(f"\n== {period}: {LABEL[period]}; {tgt}, weight {HEAD_W} (score = official, lower is better)")
            for name in ("persistence", "recurrence27", "climatology"):
                t = g[g.table == name].set_index("cand")
                print(f"-- with {name} ({int(t.n_pairs.iloc[0])} pairs, {int(t.n_blocks.iloc[0])} blocks):")
                print(t.loc[[name, "cur", "mix"], ["score", "rmse", "wrmse", "bias_kms"]].round(2).to_string())
    k = K[K.ref != "cur"].drop(columns=["table"])
    print("\n== paired vs each baseline, % change of the official score per 90-day block (- = better than the baseline); "
          "TIMSE weight")
    print(k[k.weight == HEAD_W].round(2).to_string(index=False))
    print("\n== the same with the v and v^2 weights (mean % per block, y8)")
    print(k[(k.weight != HEAD_W) & (k.target == HEAD_T)].pivot_table(index=["period", "cand", "ref"], columns="weight",
                                                                    values="mean_%").round(2).to_string())


# ------------------------------------------------------------------------------------------------------------ C2
def rule_c2(K, cand, ref="mix", period="recent"):
    """Rule C2 for `cand` vs the mix: (main, robust). main: 2025-07 ->, y8, TIMSE weight: mean < 0, CI upper bound
    < 0, >= 4/6 blocks; robust: mean <= +0.2 % with y0 targets and with the v / v^2 weights. A missing row fails."""
    def get(tgt, w):
        r = K[(K.period == period) & (K.target == tgt) & (K.weight == w) & (K.cand == cand) & (K.ref == ref)]
        return r.iloc[0] if len(r) else None
    m = get(HEAD_T, HEAD_W)
    cs = [get(t, w) for t, w in ALT]
    ok1 = m is not None and m["mean_%"] < 0 and m["hi_%"] < 0 and m["frac_better"] >= 4 / 6 - 1e-9
    ok2 = all(c is not None and c["mean_%"] <= 0.2 for c in cs)
    return bool(ok1), bool(ok2)


def c2(S, out, variants=None, tag="c2"):
    variants = variants or DEFAULT_VARIANTS.split(",")
    print("\n" + "=" * 30 + " C2 / C4.3: image part of the mix (rule C2) " + "=" * 30)
    Tv = S["per"]["val"]
    Yv = S["Ys"][HEAD_T].reindex(Tv).to_numpy()
    calib = fit_calib(block_stats(Yv, MC.avg(ENS_M, IMG_VAL_M, Tv, S["Wmix"]), Tv, HEAD_W))
    print(f"calibration fitted on validation on the mix ({HEAD_T}, weight {HEAD_W}; informative): {calib}")
    rows, blocks, checks, have = [], [], [], {}
    for period, key in (("recent", "recent"), ("test_insample", "test")):
        T = S["per"][key]
        P = {"cur": MC.avg(MC.ENS, MC.IMG_LIVE, T, S["Wcur"]), "mix": MC.avg(ENS_M, IMG_LIVE_M, T, S["Wmix"])}
        for name in variants:
            img = VARIANTS[name]
            try:
                P[name] = MC.avg(ENS_M, img, T, S["Wmix"])
                have[name] = img
            except (FileNotFoundError, OSError) as e:
                if period == "recent":
                    print(f"  {name} ({img}): SKIPPED ({type(e).__name__}: {e})")
        ctx = {}
        for c in {CONTEXT[n] for n in variants if n in P and n in CONTEXT}:
            try:
                ctx[c] = P[c] if c in P else MC.avg(ENS_M, VARIANTS[c], T, S["Wmix"])
            except (FileNotFoundError, OSError):
                pass
        names = [n for n in variants if n in P]
        y8 = S["Ys"][HEAD_T].reindex(T).to_numpy()
        print(f"  {period}: {HEAD_T} pairs scored: cur + mix {n_pairs({'cur': P['cur'], 'mix': P['mix']}, y8)}; "
              + "; ".join(f"with {n} {n_pairs({'cur': P['cur'], 'mix': P['mix'], n: P[n]}, y8)}" for n in names)
              + "  (fewer pairs with a variant = predictions missing for some issue times)")
        # every variant against the mix on the pairs the two share (a variant with missing rows cannot shrink the others)
        for name in names:
            Q = {"cur": P["cur"], "mix": P["mix"], name: P[name], f"{name}+calib": BL.calibrate(P[name], calib)}
            pairs = [(name, "mix"), (name, "cur"), (f"{name}+calib", name)]
            if CONTEXT.get(name) in ctx:
                Q[CONTEXT[name]] = ctx[CONTEXT[name]]
                pairs.append((name, CONTEXT[name]))
            score(period, Q, S["Ys"], T, pairs, rows, blocks, checks, {"table": name})
    C, K = save(out, tag, rows, blocks, checks)
    dec = {"rule": "2025-07 ->, y8, timse: mean < 0, CI upper < 0, >= 4/6 blocks; mean <= +0.2 % with y0, v, v2",
           "calib_fitted_on_mix": calib, "variants": {}}
    for name, img in have.items():
        for period in ("recent", "test_insample"):
            g = C[(C.table == name)]
            show(g, period, ["cur", "mix", name, f"{name}+calib"], extra=f"; table of {name} ({img})")
        k = K[K.table == name]
        print(f"\n-- paired, {name} ({img}); % change per 90-day block (- = cand better); recent / {HEAD_T} / {HEAD_W} is the rule row")
        print(k[k.ref != "cur"].drop(columns=["table"]).round(2).to_string(index=False))   # vs cur: in the CSV
        piv = pd.concat(blocks)
        piv = piv[(piv.table == name) & (piv.period == "recent") & (piv.target == HEAD_T) & (piv.weight == HEAD_W)].pivot_table(
            index="block_start", columns="cand", values="score")
        piv[f"{name}_vs_mix_%"] = 100 * (piv[name] / piv["mix"] - 1)
        print(f"-- 2025-07 ->, official score per 90-day block ({HEAD_T}, weight {HEAD_W}), {name}:")
        print(piv[["cur", "mix", name, f"{name}_vs_mix_%"]].round(2).to_string())
        k1 = k.drop(columns=["table"])
        m1, m2 = rule_c2(k1, name)
        r = k1[(k1.period == "recent") & (k1.target == HEAD_T) & (k1.weight == HEAD_W) & (k1.cand == name) & (k1.ref == "mix")].iloc[0]
        dec["variants"][name] = {"image": img, "main": m1, "robust": m2, "pass": bool(m1 and m2),
                                 "mean_%": float(r["mean_%"]), "lo_%": float(r["lo_%"]), "hi_%": float(r["hi_%"]),
                                 "better": r["better"]}
        P_ = lambda x: "PASS" if x else "fail"  # noqa: E731
        print(f"RULE C2, {name} vs mix: (main) 2025-07 -> {HEAD_T} {r['mean_%']:+.2f} % [{r['lo_%']:+.2f}, {r['hi_%']:+.2f}] "
              f"{r['better']} {P_(m1)} | (robust) {" / ".join(t + " " + w for t, w in ALT)} {P_(m2)}  ->  "
              f"{name + ' PASSES rule C2' if m1 and m2 else name + ' does NOT replace the mix'}")
    for name in variants:
        if name not in have:
            dec["variants"][name] = {"image": VARIANTS[name], "pass": False, "missing": True}
    json.dump(dec, open(out / f"{tag}_decision.json", "w"), indent=1)
    print("\nsummary rule C2:", {k: ("missing" if v.get("missing") else ("PASS" if v["pass"] else "fail"))
                                 for k, v in dec["variants"].items()})
    print("(the calibration rows are informative: route A's rule needs a clean test, which these variants do not have)")


# ------------------------------------------------------------------------------------------------------------ C4
def c4(S, out):
    print("\n" + "=" * 30 + " C4: A + B combination with the official score (informative, not packaged) " + "=" * 30)
    G = {}
    for period in ("val", "test", "recent"):
        T = S["per"][period]
        img = IMG_LIVE_M if period == "recent" else IMG_VAL_M
        E = [MC.preds(e, "ensemble", T) for e in ENS_M]
        R, p, e = (MC.preds(img, m, T) for m in ("ridge", "regime_p", "regime_expert"))
        A, B = (sysw(E[i], R, p, e, S["Wmix"][i]["w_ensemble"], S["Wmix"][i]["lambda"]) for i in (0, 1))
        G[period] = {"A": A, "B": B, "E": E, "R": R, "p": p, "e": e, "T": T}
    v, Tv = G["val"], S["per"]["val"]
    Yv = S["Ys"][HEAD_T].reindex(Tv).to_numpy()
    ok = np.isfinite(v["A"]).all(1) & np.isfinite(v["B"]).all(1) & np.isfinite(v["p"]).all(1)
    grid = np.round(np.arange(0, 1.01, 0.1), 1)
    a_band = []
    for lo, hi in BL.BANDS:
        s = slice(lo - 1, hi)
        cand = {f"{a:.1f}": a * v["A"][ok, s] + (1 - a) * v["B"][ok, s] for a in grid}
        a_band.append(float(BL.score90(Yv[ok][:, s], cand, Tv[ok], "official").idxmin()))
    WG = fit_gate(v["A"][ok], v["B"][ok], v["p"][ok], Yv[ok], Tv[ok], metric="official")
    EM = (v["E"][0] + v["E"][1]) / 2
    okc = ok & np.isfinite(EM).all(1) & np.isfinite(v["R"]).all(1)
    wC = BL.fit_weights(EM[okc], v["R"][okc], Yv[okc], Tv[okc], metric="official")
    lamC = BL.fit_lambda(BL.blend(EM[okc], v["R"][okc], BL.per_lead(wC, H)), v["p"][okc], v["e"][okc], Yv[okc], Tv[okc],
                         metric="official")
    print(f"chosen on validation (official score, y8): weight of A per band {a_band} (the mix is 0.5); "
          f"C (mean of the ensembles): w {list(wC)}, lambda {list(lamC)}")
    print("gate, weight of A per band (rows 1-24 / 25-48 / 49-72 h) x regime p bin (p < 0.1, 0.1-0.3, >= 0.3):\n"
          + "\n".join(f"   {r}" for r in WG.tolist()))
    A_ = BL.per_lead(a_band, H)[None, :]
    rows, blocks, checks = [], [], []
    for period, g in G.items():
        P = {"A": g["A"], "B": g["B"], "mix": (g["A"] + g["B"]) / 2, "amix": A_ * g["A"] + (1 - A_) * g["B"],
             "gate": apply_gate(g["A"], g["B"], g["p"], WG),
             "C": sysw((g["E"][0] + g["E"][1]) / 2, g["R"], g["p"], g["e"], wC, lamC)}
        score(period, P, S["Ys"], g["T"], [("amix", "mix"), ("gate", "mix"), ("C", "mix"), ("A", "mix"), ("B", "mix")],
              rows, blocks, checks)
    # loss_mix 0.25 vs 0.5, in-situ ensemble A only (if v4h_s8_mix25 was trained)
    try:
        for period in ("val", "test", "recent"):
            T = S["per"][period]
            P = {"ensA_timse": MC.preds("v4h_s8", "ensemble", T), "ensA_mix": MC.preds("v4h_s8_mix", "ensemble", T),
                 "ensA_mix25": MC.preds("v4h_s8_mix25", "ensemble", T)}
            score(period, P, S["Ys"], T, [("ensA_mix25", "ensA_mix"), ("ensA_mix", "ensA_timse"), ("ensA_mix25", "ensA_timse")],
                  rows, blocks, checks)
    except (FileNotFoundError, OSError, AttributeError, TypeError) as e:
        print(f"  v4h_s8_mix25: not available, skipped ({type(e).__name__}: {e})")
    C, K = save(out, "c4", rows, blocks, checks)
    for period in ("val", "test", "recent"):
        show(C, period, ["A", "B", "mix", "amix", "gate", "C"])
        show(C, period, ["ensA_timse", "ensA_mix", "ensA_mix25"], extra="; in-situ ensemble A alone")
    print(f"\n== paired, % change of the official score per 90-day block (- = cand better); weight {HEAD_W} (the others in the CSV); "
          "validation is where they were chosen")
    print(K[K.weight == HEAD_W].round(2).to_string(index=False))
    for k in ("amix", "gate", "C"):
        g = K[(K.cand == k) & (K.ref == "mix") & (K.weight == HEAD_W)].set_index(["period", "target"])
        va, re8, re0 = g.loc[("val", HEAD_T)], g.loc[("recent", HEAD_T)], g.loc[("recent", ALT[0][0])]
        would = va["mean_%"] < 0 and va["hi_%"] < 0 and va["frac_better"] >= 0.6 and re8["mean_%"] <= 0 and re0["mean_%"] <= 0
        print(f"informative, {k} vs mix: validation {va['mean_%']:+.2f} % [{va['lo_%']:+.2f}, {va['hi_%']:+.2f}] {va['better']}; "
              f"2025-07 -> {HEAD_T} {re8['mean_%']:+.2f} % {re8['better']}, {ALT[0][0]} {re0['mean_%']:+.2f} %  ->  "
              f"{'would pass' if would else 'would not pass'} 'better on validation, not worse on 2025-07 ->' (not packaged)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="c1,c2,c4")
    ap.add_argument("--out", default=str(RESULTS / "phase_c"))
    ap.add_argument("--variants", default=DEFAULT_VARIANTS, help=f"c2: image variants to score, of {sorted(VARIANTS)}")
    ap.add_argument("--tag", default="c2", help="c2: prefix of its output files (c2b for the second chain)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 500)
    S = setup()
    todo = [x for x in a.only.split(",") if x]
    for name, fn in (("c1", c1), ("c2", lambda S_, o: c2(S_, o, [v for v in a.variants.split(",") if v], a.tag)), ("c4", c4)):
        if name in todo:
            fn(S, out)
    print("\n->", out)


if __name__ == "__main__":
    main()
