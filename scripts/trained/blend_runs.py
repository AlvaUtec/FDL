#!/usr/bin/env python3
"""Blend two (or three, --c) runs' forecasts, w * A + (1 - w) * B [+ C], with the weights chosen on the
validation split (Exp X3, 24 Oct; three members 24 Oct evening).

A is the reference (e.g. the v4 in-situ ensemble trained from 2000), B the candidate (e.g. the
2010-2016 Ridge with coronal-hole features). The weight is picked by TIMSE_90d on validation
(2017-04 -> 2020, shared by both runs), either one weight for all leads or one per lead band, and the
blend is then compared on the test blocks with the paired protocol (F1) against A and against B.

    python scripts/trained/blend_runs.py --a configs/trained_v4_insitu.yaml:ensemble \
        --b configs/trained_x3_kmunet.yaml:ridge [--bands 1-24,25-48,49-72] [--leads 36-72]

Targets, issue times and splits come from A's dataset (the runs share val / test / holdout dates).
The holdout is only scored with --holdout (the one-time check of a candidate chosen beforehand). Appends the test comparisons to $SWP_RESULTS/comparisons.csv.
Note: B's Ridge alpha was also chosen on this validation split (mild reuse, same for every w).
"""
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from _common import D, load_cfg, run_dir

from swp.eval.paired import block_table, paired, verdict
from swp.paths import RESULTS


def load_preds(cfg, model, H):
    """Same as compare_runs.load_preds (that script runs on import): 'ensemble' / 'a+b' = mean of members."""
    ens = cfg.get("evaluate", {}).get("ensembles", {"ensemble": ["ridge", "xgb", "nn"]})
    members = ens.get(model) or (model.split("+") if "+" in model else None)
    if members:
        parts = [load_preds(cfg, m, H) for m in members]
        idx = parts[0].index
        return sum(p.reindex(idx) for p in parts) / len(parts)
    shards = sorted((run_dir(cfg) / "predictions" / model).glob("shard_*.parquet"))
    assert shards, f"no predictions for {cfg['run_name']}:{model}"
    df = pd.concat([pd.read_parquet(f) for f in shards], ignore_index=True)
    return df.set_index("t0")[[f"p{k}" for k in range(1, H + 1)]]


def spec(s):
    path, model = s.rsplit(":", 1)
    cfg = load_cfg(path)
    return cfg, model, f"{cfg['run_name']}:{model}"


def timse90(Y, P, t0, rows, block_days):
    """Mean over blocks of the per-block TIMSE for each named prediction (same pairs for all)."""
    tab = block_table(Y, P, t0, rows=rows, block_days=block_days)
    return tab.groupby("model").TIMSE.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="reference config.yaml:model")
    ap.add_argument("--b", required=True, help="candidate config.yaml:model")
    ap.add_argument("--c", default=None, help="optional third member config.yaml:model (weights on the simplex)")
    ap.add_argument("--calib", action="store_true",
                    help="Exp X6-lite: also an affine calibration of the blend per lead band, y' = y + a + (b - 1)(y - 400), "
                         "a and b chosen on validation by TIMSE_90d (the blend weights come first)")
    ap.add_argument("--calib-state", default=None,
                    help="Exp X6: state-dependent calibration. Feature of A's dataset known at t0 (e.g. V_mean_27d); "
                         "issue times are split in terciles of it (cut points from validation) and each tercile gets its "
                         "own a, b per band (coordinate search on the validation TIMSE_90d, starting from --calib)")
    ap.add_argument("--regime", default=None,
                    help="Exp X3e-2: config whose run holds the predictions regime_p / regime_expert "
                         "(train_regime.py): y' = blend + lambda * p * (expert - blend), lambda per band on validation")
    ap.add_argument("--regime-max", type=float, default=2.0, help="largest lambda tried (1 = plain mixture of experts)")
    ap.add_argument("--blocks", action="store_true", help="also print the test split block by block")
    ap.add_argument("--regime-gate", action="store_true",
                    help="also a gated version against false alarms: the correction uses g = clip((p - p_min)/(1 - p_min), 0, 1) "
                         "instead of p, with p_min and lambda per band chosen on validation (model '+regG')")
    ap.add_argument("--alt-pair", action="append", default=[],
                    help="'cfgA.yaml:model,cfgB.yaml:model': another two-member blend with its own validation weights "
                         "(on the main run's validation rows), compared with the main blend, e.g. the old candidate (X9)")
    ap.add_argument("--alt", action="append", default=[],
                    help="config.yaml:model of another candidate B': the blend A + B' (its own validation weights) "
                         "is compared with the main blend on test (repeatable), e.g. the current candidate")
    ap.add_argument("--grid", type=float, default=0.05, help="step of the weight grid on [0, 1]")
    ap.add_argument("--bands", default="1-24,25-48,49-72", help="lead bands with their own weight ('' = one weight)")
    ap.add_argument("--leads", default=None, help="also report the test comparison on these leads, e.g. 36-72")
    ap.add_argument("--block-days", type=int, default=90)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--holdout", action="store_true",
                    help="also score the holdout split (2025-07 ->) with the SAME validation weights: the one-time "
                         "check of a pre-chosen candidate (F5). Never use it to choose between candidates.")
    a = ap.parse_args()

    acfg, amodel, aname = spec(a.a)
    specs = [spec(x) for x in [a.a, a.b] + ([a.c] if a.c else [])]
    names = [n for _, _, n in specs]
    ds, ameta = D.load(run_dir(acfg) / "dataset")
    Y = np.asarray(ds["Y"], np.float64)
    H = Y.shape[1]
    t0 = pd.to_datetime(np.asarray(ds["t0"]), utc=True)
    split = np.asarray(ds["split"])
    cad = np.isin(t0.hour, acfg["evaluate"]["issue_hours_utc"])
    val = cad & (split == D.SPLIT_CODES["val"])
    M = [load_preds(c, m, H).reindex(t0).to_numpy(np.float64) for c, m, _ in specs]
    ok = np.logical_and.reduce([np.isfinite(x) for x in M])
    M = [np.where(ok, x, np.nan) for x in M]                          # identical pairs for every blend
    bands = [(1, H)] if not a.bands else [tuple(map(int, s.split("-"))) for s in a.bands.split(",")]
    g = np.round(np.arange(0, 1 + 1e-9, a.grid), 4)
    lab = lambda w: "w=" + "/".join(f"{x:.2f}" for x in w)            # noqa: E731
    Yv, tv = Y[val], t0[val]

    def fit_weights(Ms, names_):
        """Weights per lead band on validation (TIMSE_90d); prints the members and the chosen weights."""
        if len(Ms) == 2:
            combos = [(w, round(1 - w, 4)) for w in g]
        else:                                                         # weights on the simplex
            combos = [(wa, wb, round(1 - wa - wb, 4)) for wa in g for wb in g if wa + wb <= 1 + 1e-9]
        W = np.zeros((len(Ms), H))
        print("members: " + "   ".join(f"{k} = {n}" for k, n in zip("ABC", names_)) +
              "   blend = sum of w_k * member_k, weights chosen on validation (TIMSE_90d)")
        Mv = [x[val] for x in Ms]
        for lo, hi in bands:
            sl = slice(lo - 1, hi)
            scores = {}
            for i in range(0, len(combos), 40):                        # chunks keep memory small
                P = {lab(w): sum(wk * x[:, sl] for wk, x in zip(w, Mv)) for w in combos[i:i + 40]}
                scores.update(timse90(Yv[:, sl], P, tv, None, a.block_days).to_dict())
            best = min(scores, key=scores.get)
            w = [float(x) for x in best[2:].split("/")]
            W[:, sl] = np.array(w)[:, None]
            single = "  ".join(f"{k} {scores[lab(tuple(1.0 if j == i else 0.0 for j in range(len(Ms))))]:8.1f}"
                               for i, k in enumerate("ABC"[:len(Ms)]))
            print(f"  leads {lo:2d}-{hi:2d}: val TIMSE_90d  {single}  best w = {'/'.join(f'{x:.2f}' for x in w)} -> "
                  f"{scores[best]:8.1f}")
        return W

    alts = [spec(x) for x in a.alt]
    Malt = [load_preds(c, m, H).reindex(t0).to_numpy(np.float64) for c, m, _ in alts]
    pairs_alt = [[spec(x) for x in s.split(",")] for s in a.alt_pair]
    Mpair = [[load_preds(c, m, H).reindex(t0).to_numpy(np.float64) for c, m, _ in pr] for pr in pairs_alt]
    for mp in Mpair:
        ok = ok & np.isfinite(mp[0]) & np.isfinite(mp[1])
    Rreg = None
    if a.regime:
        rc = load_cfg(a.regime)
        Rreg = [load_preds(rc, m, H).reindex(t0).to_numpy(np.float64) for m in ("regime_p", "regime_expert")]
        ok = ok & np.isfinite(Rreg[0]) & np.isfinite(Rreg[1])
    ok = ok & np.logical_and.reduce([np.isfinite(x) for x in Malt]) if Malt else ok
    M = [np.where(ok, x, np.nan) for x in M]                          # identical pairs for every blend
    Malt = [np.where(ok, x, np.nan) for x in Malt]
    Mpair = [[np.where(ok, x, np.nan) for x in mp] for mp in Mpair]
    if Rreg is not None:
        Rreg = [np.where(ok, x, np.nan) for x in Rreg]
    Wb = fit_weights(M, names)
    blend = sum(Wb[k][None, :] * M[k] for k in range(len(M)))
    name = "blend[" + "|".join([amodel] + names[1:]) + "]"
    if a.calib_state:
        a.calib = True
    if a.calib:                                                       # Exp X6-lite (25 Oct)
        grid = [(aa, round(bb, 2)) for aa in range(-30, 31, 5) for bb in np.arange(0.85, 1.301, 0.05)]
        cal = blend.copy()
        bv = blend[val]
        print("calibration y' = y + a + (b - 1)(y - 400) per band, chosen on validation (TIMSE_90d):")
        glob_par = {}
        for lo, hi in bands:
            sl = slice(lo - 1, hi)
            scores, par = {}, {}
            for i in range(0, len(grid), 40):
                P = {}
                for aa, bb in grid[i:i + 40]:
                    k = f"c{aa:+d}/{bb:.2f}"
                    par[k] = (aa, bb)
                    P[k] = bv[:, sl] + aa + (bb - 1) * (bv[:, sl] - 400)
                scores.update(timse90(Yv[:, sl], P, tv, None, a.block_days).to_dict())
            best = min(scores, key=scores.get)
            aa, bb = par[best]
            cal[:, sl] = blend[:, sl] + aa + (bb - 1) * (blend[:, sl] - 400)
            print(f"  leads {lo:2d}-{hi:2d}: a = {aa:+d} km/s, b = {bb:.2f}  val TIMSE_90d {scores['c+0/1.00']:8.1f} -> "
                  f"{scores[best]:8.1f}")
            glob_par[(lo, hi)] = (aa, bb)
    if a.calib_state:                                                 # Exp X6 (25 Oct)
        # TIMSE thresholds are the speeds observed in the evaluation window, so the optimal shift depends on
        # how active the window is: in a quiet window a fast-wind hour weighs far more than in an active one.
        # The weighted loss already gives E[wY]/E[w] for the AVERAGE training window; here the recent activity
        # (a feature known at t0) picks a / b per tercile.
        s = np.asarray(ds["X_tab"][:, ameta["feature_names"].index(a.calib_state)], np.float64)
        q = np.nanquantile(s[val], [1 / 3, 2 / 3])
        grp = np.digitize(np.where(np.isfinite(s), s, np.nanmedian(s[val])), q)
        gv = grp[val]
        sgrid = [(aa, round(bb, 2)) for aa in range(-20, 21, 5) for bb in np.arange(0.90, 1.301, 0.05)]
        cals = blend.copy()
        print(f"state-dependent calibration on {a.calib_state} terciles (cuts {q[0]:.1f}, {q[1]:.1f}):")
        for lo, hi in bands:
            sl = slice(lo - 1, hi)
            par = {g: glob_par[(lo, hi)] for g in range(3)}

            def apply(pp, rows_grp, base):
                out = base.copy()
                for g, (aa, bb) in pp.items():
                    m = rows_grp == g
                    out[m] = base[m] + aa + (bb - 1) * (base[m] - 400)
                return out
            bvs = blend[val][:, sl]
            for g in range(3):
                scores, cand = {}, {}
                for i in range(0, len(sgrid), 40):
                    P = {}
                    for aa, bb in sgrid[i:i + 40]:
                        k = f"g{g}c{aa:+d}/{bb:.2f}"
                        cand[k] = (aa, bb)
                        P[k] = apply({**par, g: (aa, bb)}, gv, bvs)
                    scores.update(timse90(Yv[:, sl], P, tv, None, a.block_days).to_dict())
                par[g] = cand[min(scores, key=scores.get)]
            cals[:, sl] = apply(par, grp, blend[:, sl])
            v_final = timse90(Yv[:, sl], {"x": apply(par, gv, bvs)}, tv, None, a.block_days)["x"]
            print(f"  leads {lo:2d}-{hi:2d}: " + "  ".join(f"T{g + 1}: a {par[g][0]:+d} b {par[g][1]:.2f}" for g in range(3))
                  + f"  -> val TIMSE_90d {v_final:8.1f}")
    if a.regime:                                                      # Exp X3e-2 (25 Oct)
        lam_grid = [x for x in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0) if x <= a.regime_max + 1e-9]
        reg = blend.copy()
        pv, ev, bvv = Rreg[0][val], Rreg[1][val], blend[val]
        print("regime: y' = blend + lambda * p * (expert - blend), lambda per band on validation (TIMSE_90d):")
        for lo, hi in bands:
            sl = slice(lo - 1, hi)
            P = {f"l{lam:.2f}": bvv[:, sl] + lam * pv[:, sl] * (ev[:, sl] - bvv[:, sl]) for lam in lam_grid}
            sc = timse90(Yv[:, sl], P, tv, None, a.block_days).to_dict()
            best = min(sc, key=sc.get)
            lam = float(best[1:])
            reg[:, sl] = blend[:, sl] + lam * Rreg[0][:, sl] * (Rreg[1][:, sl] - blend[:, sl])
            print(f"  leads {lo:2d}-{hi:2d}: lambda = {lam:.2f}  val TIMSE_90d {sc['l0.00']:8.1f} -> {sc[best]:8.1f}  "
                  f"(lambda 1: {sc.get('l1.00', float('nan')):8.1f})")
        if a.regime_gate:                                             # against false alarms (26 Oct)
            gate = lambda p, pm: np.clip((p - pm) / (1 - pm), 0, 1)  # noqa: E731
            regG = blend.copy()
            print("gated regime: g = clip((p - p_min) / (1 - p_min), 0, 1), lambda and p_min per band on validation:")
            for lo, hi in bands:
                sl = slice(lo - 1, hi)
                P, par = {}, {}
                for lam in lam_grid:
                    for pm in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
                        k = f"l{lam:.2f}p{pm:.1f}"
                        par[k] = (lam, pm)
                        P[k] = bvv[:, sl] + lam * gate(pv[:, sl], pm) * (ev[:, sl] - bvv[:, sl])
                sc = {}
                keys = list(P)
                for i in range(0, len(keys), 40):
                    sc.update(timse90(Yv[:, sl], {k: P[k] for k in keys[i:i + 40]}, tv, None, a.block_days).to_dict())
                best = min(sc, key=sc.get)
                lam, pm = par[best]
                regG[:, sl] = blend[:, sl] + lam * gate(Rreg[0][:, sl], pm) * (Rreg[1][:, sl] - blend[:, sl])
                print(f"  leads {lo:2d}-{hi:2d}: lambda = {lam:.2f}, p_min = {pm:.1f}  val TIMSE_90d {sc['l0.00p0.0']:8.1f} -> "
                      f"{sc[best]:8.1f}")
    alt_blends = {}
    if a.regime:
        alt_blends[name + "+reg"] = reg
    if a.regime and a.regime_gate:
        alt_blends[name + "+regG"] = regG
    if a.calib:
        alt_blends[name + "+cal"] = cal
    if a.calib_state:
        alt_blends[name + "+calS"] = cals
    for (c, m, n), x in zip(alts, Malt):
        Wa = fit_weights([M[0], x], [aname, n])
        alt_blends["blend[" + amodel + "|" + n + "]"] = Wa[0][None, :] * M[0] + Wa[1][None, :] * x
    for pr, mp in zip(pairs_alt, Mpair):
        Wa = fit_weights(mp, [pr[0][2], pr[1][2]])
        alt_blends["blend[" + pr[0][2] + "|" + pr[1][2] + "]"] = Wa[0][None, :] * mp[0] + Wa[1][None, :] * mp[1]
    out = []
    per_block = {}
    splits = ["test"] + (["holdout"] if a.holdout else [])
    for spl in splits:
        rows = cad & (split == D.SPLIT_CODES[spl])
        for leads in [None] + ([a.leads] if a.leads else []):
            sl = slice(0, H) if leads is None else slice(int(leads.split("-")[0]) - 1, int(leads.split("-")[1]))
            P = {n: x[:, sl] for n, x in zip(names, M)}
            P[name] = blend[:, sl]
            P.update({n: x[:, sl] for n, x in alt_blends.items()})
            tab = block_table(Y[:, sl], P, t0, rows=rows, block_days=a.block_days)
            if leads is None and (spl == "holdout" or a.blocks):
                per_block[spl] = tab
            pairs = [(name, n) for n in names] + [(n, aname) for n in names[1:]] + \
                [(name, n) for n in alt_blends if not n.endswith(("+cal", "+calS", "+reg", "+regG"))] + \
                ([(name + "+reg", name), (name + "+reg", aname)] if a.regime else []) + \
                ([(name + "+regG", name), (name + "+regG", name + "+reg")] if a.regime and a.regime_gate else []) + \
                ([(name + "+cal", name), (name + "+cal", aname)] if a.calib else []) + \
                ([(name + "+calS", name), (name + "+calS", name + "+cal"), (name + "+calS", aname)] if a.calib_state else [])
            for cand, ref in pairs:
                res = paired(tab, cand, ref, n_boot=a.n_boot)
                out.append({"compared_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "split": spl,
                            "block_days": a.block_days, "leads": leads or f"1-{H}", **res, "verdict": verdict(res),
                            "weights": " ".join(f"{lo}-{hi}:" + "/".join(f"{Wb[k][lo - 1]:.2f}" for k in range(len(M)))
                                                for lo, hi in bands)})
    df = pd.DataFrame(out)
    cols = ["split", "leads", "cand", "ref", "n_blocks", "TIMSE_cand", "TIMSE_ref", "mean_rel", "ci_lo", "ci_hi",
            "frac_blocks_better", "sign_test_p", "verdict"]
    pd.set_option("display.width", 250)
    print("\npaired comparison, 90-day blocks (weights from validation):")
    print(df[cols].round(4).to_string(index=False))
    if "holdout" in per_block:
        t = per_block["holdout"].pivot_table(index=["block", "block_start"], columns="model", values="TIMSE")
        t["blend_vs_A"] = t[name] / t[aname] - 1
        print("\nholdout, block by block (few blocks: read the direction, not the p-value):")
        print(t.round(3).to_string())
    if a.blocks and "test" in per_block:
        t = per_block["test"].pivot_table(index=["block", "block_start"], columns="model", values="TIMSE")
        keep = [aname, name] + [n for n in alt_blends if n in t]
        t = t[keep]
        for n in keep[2:]:
            t[n.replace(name, "") + "_vs_blend"] = t[n] / t[name] - 1
        print("\ntest, block by block (TIMSE; relative change vs the blend):")
        print(t.round(3).to_string())
    f = RESULTS / "comparisons.csv"
    df.to_csv(f, mode="a", header=not f.exists(), index=False)
    print("appended ->", f)


if __name__ == "__main__":
    main()
