#!/usr/bin/env python3
"""Phase E (19 Nov night): CMEs. E1 = the ceiling: how much of the official score sits in the hours of an ICME.

The Richardson & Cane ICME list (https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm) is downloaded once
to $SWP_DATA/icme/ (raw page with its download date, the parsed events as csv and fetched.json with the URL, the
"Revised ..." date of the page, md5 and the number of events). A target hour tau (= t0 + lead h, lead 1..72) is a
CME hour when it falls between the start of the disturbance (the earlier of the disturbance and the ICME plasma
start) and the end of the ICME plus 48 h (Collin 2025). Target hours after the revision date of the list carry no
label (the list is not complete there): they are left out of every E1 score of the period (reported).

Per period (validation as context; test and 2025-07 -> as asked) and per 90-day block, on the stored predictions of
stack (the final cand, phase_c/extra_choices.json) and mix:
  (a) official score with all (labelled) hours;
  (b) official score without the CME hours;
  (c) hypothetical: the system on non-CME hours + the observed speed on CME hours (a perfect CME expert);
      context only (not in the rule): c_icme = the same without the 48 h tail; c_shift = perfect on the CME mask
      moved 45 days later, i.e. on as many ordinary hours: c vs c_shift is the part of the ceiling specific to CMEs;
  (d) RMSE and bias by observed speed (< 400, 400-550, 550-700, >= 700), CME / non-CME separately;
  (e) fraction of the hours >= 700 and 550-700 km/s that are CME (unique hours of the s8 frame);
  (f) CME hours per block.
The ceiling is -(mean over blocks of c / a - 1) on stack, 2025-07 ->, with the headline target and weight
(--target y0 --weight pct since M1, 25 Nov: status-0 targets and the published scorer; y8 / timse = 19 Nov).
19 Nov rule: ceiling < 3 % -> close. Since the re-plan of 25 Nov (plan_semana) E1 is informative, not a gate.

    python scripts/live/phase_e_check.py --only fetch          # login node: download the list (a few seconds)
    OPENBLAS_NUM_THREADS=1 python scripts/live/phase_e_check.py --only e1
Output: $SWP_RESULTS/phase_e/e1_{scores,blocks,checks,bins,fractions}.csv, e1_decision.json.
"""
import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from swp.paths import DATA, RESULTS  # noqa: E402

H = 72
RC_URL = "https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm"
AFTER_H = 48                       # Collin 2025: the hours after the end of the ICME still count as CME
SHIFT_D = 45                       # context: the same mask 45 days later (an equal share of ordinary hours)
CEILING_MIN = 3.0                  # %, the E1 rule
SPEED_BINS = ((-np.inf, 400.0, "< 400"), (400.0, 550.0, "400-550"), (550.0, 700.0, "550-700"), (700.0, np.inf, ">= 700"))
_DATE = re.compile(r"(\d{4})\D(\d{1,2})\D(\d{1,2})\s+(\d{2})(\d{2})")
_MONTHS = {m: i for i, m in enumerate(("january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"), 1)}


# ---------------------------------------------------------------- the list
def _ts(m):
    y, mo, d, hh, mm = (int(x) for x in m.groups())
    return pd.Timestamp(dt.datetime(y, mo, d, hh, mm), tz="UTC")


def parse_rc(html):
    """Rows of the table -> DataFrame(disturbance, icme_start, icme_end, start, end) in UTC. A row is any <tr> whose
    first three cells carry a date 'YYYY/MM/DD HHMM' (suffixes such as '(A)', days without zero padding and line
    breaks inside the cell are tolerated); header rows are skipped. Raises if a row has a date in its first cell but
    not in the next two (a format change must not go unnoticed)."""
    rows = []
    for tr in re.split(r"<tr\b", html, flags=re.I)[1:]:
        cells = [re.sub(r"<[^>]*>|&nbsp;", " ", c).strip() for c in re.split(r"<td\b[^>]*>", tr, flags=re.I)[1:]]
        if len(cells) < 3:
            continue
        m = [_DATE.search(c) for c in cells[:3]]
        if not m[0]:
            continue
        if not all(m):
            raise ValueError(f"ICME row without start / end date: {cells[:3]}")
        rows.append([_ts(x) for x in m])
    ev = pd.DataFrame(rows, columns=["disturbance", "icme_start", "icme_end"])
    ev["start"] = ev[["disturbance", "icme_start"]].min(axis=1)
    ev["end"] = ev["icme_end"]
    if (ev.end < ev.start).any():
        raise ValueError(f"ICME rows ending before they start: {ev[ev.end < ev.start].to_dict('records')}")
    return ev


def revised(html):
    """'Revised July  23, 2026' -> Timestamp (UTC midnight), or None."""
    m = re.search(r"Revised\s+([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})", html)
    if not m or m.group(1).lower() not in _MONTHS:
        return None
    return pd.Timestamp(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2)), tz="UTC")


def fetch(dst, refresh=False, url=RC_URL):
    """Download (or reuse) the list. -> (events, meta)."""
    dst.mkdir(parents=True, exist_ok=True)
    meta_f = dst / "fetched.json"
    if refresh or not meta_f.exists():
        t = pd.Timestamp.now(tz="UTC")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "prisma-fdl/1"}), timeout=60) as r:
            raw = r.read()
        html = raw.decode("latin-1")
        ev = parse_rc(html)
        rev = revised(html)
        page = dst / f"icmetable2_{t:%Y%m%dT%H%MZ}.htm"
        page.write_bytes(raw)
        csv = dst / f"rc_icme_{t:%Y%m%d}.csv"
        ev.to_csv(csv, index=False)
        meta = {"url": url, "fetched_utc": t.isoformat(), "revised": rev.date().isoformat() if rev is not None else None,
                "md5": hashlib.md5(raw).hexdigest(), "bytes": len(raw), "n_events": len(ev),
                "first": ev.disturbance.min().isoformat(), "last": ev.disturbance.max().isoformat(),
                "page": page.name, "csv": csv.name}
        meta_f.write_text(json.dumps(meta, indent=1))
    meta = json.loads(meta_f.read_text())
    ev = pd.read_csv(dst / meta["csv"], parse_dates=["disturbance", "icme_start", "icme_end", "start", "end"])
    for c in ev.columns:
        ev[c] = pd.to_datetime(ev[c], utc=True)
    return ev, meta


def intervals(ev, after_h=AFTER_H):
    """Merged [start, end + after_h] intervals, as int64 ns arrays."""
    s = pd.DatetimeIndex(ev.start).as_unit("ns").asi8
    e = pd.DatetimeIndex(ev.end + pd.Timedelta(hours=after_h)).as_unit("ns").asi8
    o = np.argsort(s)
    S, E = [], []
    for a, b in zip(s[o], e[o]):
        if S and a <= E[-1]:
            E[-1] = max(E[-1], b)
        else:
            S.append(a)
            E.append(b)
    return np.asarray(S, np.int64), np.asarray(E, np.int64)


def in_intervals(t_ns, S, E):
    """t_ns (any shape, int64 ns) inside a closed interval [S_i, E_i]."""
    t = np.asarray(t_ns, np.int64)
    i = np.searchsorted(S, t, side="right") - 1
    return (i >= 0) & (t <= E[np.clip(i, 0, None)]) if len(S) else np.zeros(t.shape, bool)


def target_ns(T, h=H):
    """(N, h) int64 ns of the target hours t0 + lead h."""
    return T.as_unit("ns").asi8[:, None] + np.arange(1, h + 1)[None, :] * 3600 * 10**9


def perfect(p, Y, cme):
    """The system on non-CME hours, the observation on CME hours (where it exists)."""
    return np.where(cme & np.isfinite(Y), Y, p)


# ---------------------------------------------------------------- E1
def bins_rows(period, P, Y, cme):
    ok = np.isfinite(Y)
    for p in P.values():
        ok &= np.isfinite(p)
    rows = []
    for lo, hi, label in SPEED_BINS:
        for kind, sel in (("CME", cme), ("non-CME", ~cme)):
            m = ok & sel & (Y >= lo) & (Y < hi)
            for k, p in P.items():
                d = (p - Y)[m]
                rows.append({"period": period, "speed_kms": label, "hours": kind, "cand": k, "n_pairs": int(m.sum()),
                             "rmse": float(np.sqrt(np.mean(d ** 2))) if len(d) else np.nan,
                             "bias_kms": float(d.mean()) if len(d) else np.nan})
    return rows


def fractions(period, v, T, S_, E_, cov_end):
    """(e) on the unique hours of the frame covered by the period's targets (and by the list)."""
    lo, hi = T.min() + pd.Timedelta(hours=1), min(T.max() + pd.Timedelta(hours=H), cov_end)
    s = v[(v.index >= lo) & (v.index <= hi)].dropna()
    cme = in_intervals(s.index.as_unit("ns").asi8, S_, E_)
    out = []
    for a, b, label in SPEED_BINS:
        m = (s.to_numpy() >= a) & (s.to_numpy() < b)
        out.append({"period": period, "speed_kms": label, "hours": int(m.sum()), "cme_hours": int((m & cme).sum()),
                    "frac_cme": float((m & cme).sum() / m.sum()) if m.sum() else np.nan})
    out.append({"period": period, "speed_kms": "all", "hours": len(s), "cme_hours": int(cme.sum()),
                "frac_cme": float(cme.mean()) if len(s) else np.nan})
    return out


def e1(S, out, ev, meta, tgt0="y0", w0="pct"):
    import mix_check as MC
    import phase_d_check as PD
    from official_check import WEIGHTS, paired
    from swp.eval.metrics import block_index
    import phase_c_check as PC

    print("\n" + "=" * 30 + " E1: the CME ceiling (Richardson & Cane, + 48 h) " + "=" * 30)
    cov_end = pd.Timestamp(meta["revised"], tz="UTC") if meta.get("revised") else ev.end.max()
    print(f"list: {meta['n_events']} ICMEs {meta['first'][:10]} -> {meta['last'][:10]}, revised {meta.get('revised')}, "
          f"downloaded {meta['fetched_utc'][:16]} (md5 {meta['md5']}); CME hour = [min(disturbance, ICME start), "
          f"ICME end + {AFTER_H} h]; target hours after {cov_end.date()} have no label and are left out")
    S_, E_ = intervals(ev)
    S0, E0 = intervals(ev, 0)
    shift = SHIFT_D * 86400 * 10**9
    stack = PD.load_stack()
    v = PC.speed_series(S["cfg"])
    v.index = pd.to_datetime(v.index, utc=True)
    rows, blocks, checks, bins, fracs = [], [], [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for period in ("val", "test", "recent"):
            T = S["per"][period]
            B = PD.build(S, period, stack=stack)
            P = {k: B[k] for k in ("stack", "mix")}
            tau = target_ns(T)
            cme = in_intervals(tau, S_, E_)
            masks = {"perfect": cme, "perfect_icme": in_intervals(tau, S0, E0),
                     "perfect_shift": in_intervals(tau - shift, S_, E_)}
            lab = tau <= cov_end.value
            Ycomb = S["Ys"]["y0"].reindex(T).to_numpy().copy()
            y8 = S["Ys"]["y8"].reindex(T).to_numpy()
            Ycomb[~np.isfinite(Ycomb)] = y8[~np.isfinite(Ycomb)]
            Pa = {**P, **{f"{k}_{n}": perfect(p, Ycomb, mk) for k, p in P.items() for n, mk in masks.items()}}
            Ya = {t: pd.DataFrame(np.where(lab, S["Ys"][t].reindex(T).to_numpy(), np.nan), index=T) for t in S["Ys"]}
            Yb = {t: pd.DataFrame(np.where(lab & ~cme, S["Ys"][t].reindex(T).to_numpy(), np.nan), index=T) for t in S["Ys"]}
            ta, tb = MC.score_tables(Pa, Ya, T), MC.score_tables(P, Yb, T)
            bi = block_index(T)
            for tgt in S["Ys"]:
                for w in WEIGHTS:
                    for k in P:
                        a, b, c = ta[(tgt, w, k)], tb[(tgt, w, k)], ta[(tgt, w, f"{k}_perfect")]
                        c0, cs = ta[(tgt, w, f"{k}_perfect_icme")], ta[(tgt, w, f"{k}_perfect_shift")]
                        rows.append({"period": period, "target": tgt, "weight": w, "cand": k, "a_all": a.score.mean(),
                                     "b_no_cme": b.score.mean(), "c_perfect_cme": c.score.mean(),
                                     "c_icme": c0.score.mean(), "c_shift": cs.score.mean(),
                                     "n_blocks": int(a.score.notna().sum())})
                        for name, x in (("c vs a", c), ("c_icme vs a", c0), ("c_shift vs a", cs)):
                            checks.append({"period": period, "target": tgt, "weight": w, "cand": k, "cmp": name,
                                           **paired(x.score, a.score)})
                        checks.append({"period": period, "target": tgt, "weight": w, "cand": k, "cmp": "b vs a",
                                       **paired(b.score, a.score)})
                        if tgt == tgt0 and w == w0:
                            for blk in a.index:
                                m = bi == blk
                                tb_ = tau[m]
                                blocks.append({"period": period, "cand": k, "block_start": a.loc[blk, "block_start"],
                                               "a_all": a.loc[blk, "score"], "b_no_cme": b.score.get(blk, np.nan),
                                               "c_perfect_cme": c.loc[blk, "score"],
                                               "ceiling_%": 100 * (1 - c.loc[blk, "score"] / a.loc[blk, "score"]),
                                               "icme_%": 100 * (1 - c0.loc[blk, "score"] / a.loc[blk, "score"]),
                                               "shift_%": 100 * (1 - cs.loc[blk, "score"] / a.loc[blk, "score"]),
                                               "cme_hours": int(np.unique(tb_[cme[m] & lab[m]]).size),
                                               "labelled_hours": int(np.unique(tb_[lab[m]]).size),
                                               "frac_pairs_cme": float((cme[m] & lab[m]).sum() / max(lab[m].sum(), 1))})
            bins += bins_rows(period, P, np.where(lab, S["Ys"][tgt0].reindex(T).to_numpy(), np.nan), cme)
            fracs += fractions(period, v, T, S_, E_, cov_end)
    C, K, Bk, Bn, Fr = (pd.DataFrame(x) for x in (rows, checks, blocks, bins, fracs))
    for name, df in (("scores", C), ("checks", K), ("blocks", Bk), ("bins", Bn), ("fractions", Fr)):
        df.to_csv(out / f"e1_{name}.csv", index=False)
    for period in ("val", "test", "recent"):
        print(f"\n== {period}: {PC.LABEL.get(period, period)}; {tgt0}, weight {w0} (score = official, lower is better)")
        g = C[(C.period == period) & (C.target == tgt0) & (C.weight == w0)].set_index("cand")
        print(g[["a_all", "b_no_cme", "c_perfect_cme", "c_icme", "c_shift", "n_blocks"]].round(2).to_string())
        k = K[(K.period == period) & (K.weight == w0)]
        for _, r in k.iterrows():
            print(f"   {r['cand']:5s} {r['target']} {r['cmp']}: {r['mean_%']:+.2f} % [{r['lo_%']:+.2f}, {r['hi_%']:+.2f}] "
                  f"{r['better']}")
        print(f"-- {period}: per block (stack; ceiling = 1 - c / a; CME hours = unique labelled target hours)")
        print(Bk[(Bk.period == period) & (Bk.cand == "stack")].drop(columns=["period", "cand"]).assign(
            block_start=lambda d: pd.to_datetime(d.block_start).dt.date).round(2).to_string(index=False))
        order = [x[2] for x in SPEED_BINS]
        g = Bn[(Bn.period == period)]
        print(f"-- {period}: RMSE / bias (km/s) by observed speed, {tgt0}, CME vs non-CME (pairs)")
        print(g.pivot_table(index=["speed_kms", "hours"], columns="cand", values=["rmse", "bias_kms"], sort=False)
              .reindex(order, level=0).round(1).to_string())
        print(g[g.cand == "stack"].set_index(["speed_kms", "hours"]).n_pairs.reindex(order, level=0).to_dict())
        print(f"-- {period}: fraction of the hours that are CME (unique hours of the s8 frame)")
        print(Fr[Fr.period == period].drop(columns="period").round(3).to_string(index=False))
    r = K[(K.period == "recent") & (K.target == tgt0) & (K.weight == w0) & (K.cand == "stack") & (K.cmp == "c vs a")]
    ceil = float(-r["mean_%"].iloc[0]) if len(r) else np.nan
    ctx = {f"{p_}_{c_}": float(-K[(K.period == p_) & (K.target == tgt0) & (K.weight == w0) & (K.cand == "stack") &
                                  (K.cmp == f"{c_} vs a")]["mean_%"].iloc[0])
           for p_ in ("test", "recent") for c_ in ("c_icme", "c_shift")}
    go = bool(np.isfinite(ceil) and ceil >= CEILING_MIN)
    dec = {"target": tgt0, "weight": w0, "ceiling_recent_stack_%": ceil, "ci_%": [float(-r["hi_%"].iloc[0]), float(-r["lo_%"].iloc[0])] if len(r) else None,
           "threshold_%": CEILING_MIN, "e2": "go" if go else "close", "list": meta, "after_h": AFTER_H,
           "label_end": cov_end.isoformat(), "context_ceilings_%": ctx, "shift_days": SHIFT_D,
           "ceiling_test_stack_%": float(-K[(K.period == "test") & (K.target == tgt0) & (K.weight == w0) &
                                                      (K.cand == "stack") & (K.cmp == "c vs a")]["mean_%"].iloc[0])}
    (out / "e1_decision.json").write_text(json.dumps(dec, indent=1, default=str))
    print(f"\nE1 (informative since the re-plan of 25 Nov; the 3 % line of 19 Nov is kept as written): ceiling "
          f"2025-07 -> (stack, {tgt0}, {w0}, mean over blocks of 1 - c/a) "
          f"{ceil:.2f} % [{dec['ci_%'][0]:.2f}, {dec['ci_%'][1]:.2f}] vs {CEILING_MIN} %  ->  "
          f"{'>= 3 %' if go else '< 3 %'}; test {dec['ceiling_test_stack_%']:.2f} % "
          f"(expectation written before: 3-8 %, in 2025-11 and 2026-02)")
    print(f"context (not in the rule): ceiling without the 48 h tail recent {ctx['recent_c_icme']:.2f} % / test "
          f"{ctx['test_c_icme']:.2f} %; perfect on as many ordinary hours (mask + {SHIFT_D} d) recent "
          f"{ctx['recent_c_shift']:.2f} % / test {ctx['test_c_shift']:.2f} %: the CME-specific part is the difference")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="e1", help="fetch | e1")
    ap.add_argument("--refresh", action="store_true", help="download the list again")
    ap.add_argument("--out", default=str(RESULTS / "phase_e"))
    ap.add_argument("--target", default="y0", choices=["y0", "y8"], help="headline target (official: status 0)")
    ap.add_argument("--weight", default="pct", help="headline weight (pct = the published scorer)")
    a = ap.parse_args()
    ev, meta = fetch(DATA / "icme", a.refresh)
    print(f"R&C list: {meta['n_events']} events, revised {meta.get('revised')}, fetched {meta['fetched_utc']}, "
          f"md5 {meta['md5']} -> {DATA / 'icme' / meta['csv']}")
    todo = [x for x in a.only.split(",") if x]
    if "e1" in todo:
        import phase_c_check as PC
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        pd.set_option("display.width", 240)
        pd.set_option("display.max_rows", 500)
        e1(PC.setup(), out, ev, meta, a.target, a.weight)
        print("\n->", out)


if __name__ == "__main__":
    main()
