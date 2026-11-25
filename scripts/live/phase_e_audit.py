#!/usr/bin/env python3
"""Phase E2a (25 Nov): leak audit of the CME sources downloaded by donki_fetch.py and skill of the ENLIL arrivals.

Reads only $SWP_DATA/donki (no datasets, no predictions): runs in seconds on a login node.
  1. CMEAnalysis versions (versions.jsonl, from the web view): how many analyses were edited, what changed between
     the first and the last version, and how long after the first one.
  2. Latency by year: CMEAnalysis submissionTime - time21_5 (when did DONKI start to be loaded in real time?);
     ENLIL modelCompletionTime - CME start; ENLIL entry in DONKI - modelCompletionTime, from the runs linked in the
     saved analysis pages (the API gives no submission time for the runs): this fixes the publication margin.
  3. ENLIL Earth arrivals against the observed shocks, by period: Richardson & Cane disturbance times and the IPS
     list of DONKI at Earth. Predicted arrivals as known at the arrival time (swp.live.cme.active: newest run per
     CME, publication margin). Hits / false alarms / misses within +-12 h and +-24 h, POD, FAR, MAE and bias of
     the timing, warning time, split by direct / glancing blow / minor impact.
  4. CME Scoreboard: predictions submitted before the observed arrival (no "Average / Median of all Methods"):
     MAE and bias by period; CMEs with and without arrival.
  5. How many issue times (00/06/12/18 UTC) have an active arrival, by period.

    python scripts/live/phase_e_audit.py [--margin 6]
Output: printed; $SWP_DATA/donki/audit.json.
"""
import argparse
import collections
import datetime as dt
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import donki_fetch as F  # noqa: E402

from swp.live import cme as C  # noqa: E402

H = C.HOUR_NS
PERIODS = {"train 2011-2016": ("2011-01-01", "2017-01-01"), "val 2017-04 -> 2020": ("2017-04-01", "2021-01-01"),
           "test 2021-04 -> 2025-03": ("2021-04-01", "2025-04-01"), "2025-07 -> (R&C ends 2026-07-23)": ("2025-07-01", "2026-07-23")}


def ns(s):
    return C._ns(s)


def iso_ns(s):
    """'2025-09-05T14:04:28.000Z' -> ns."""
    return int(dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()) * 10**9 if s else None


def load(R, kind):
    out = []
    for f in sorted((R / "raw" / kind).glob("*.json")):
        out += json.loads(f.read_bytes())
    return out


def q(v, p):
    return float(np.percentile(v, p)) if len(v) else float("nan")


def year(t_ns):
    return dt.datetime.fromtimestamp(t_ns / 1e9, dt.timezone.utc).year


# ---------------------------------------------------------------- 1. versions
def audit_versions(R, A):
    f = R / "versions.jsonl"
    cur = collections.Counter(min(int(x.get("versionId") or 1), 4) for x in A)
    print(f"\n== 1. CMEAnalysis versions: {len(A)} analyses in the API (one row each, the latest version); current "
          f"version 1 / 2 / 3 / >= 4: {[cur.get(k, 0) for k in (1, 2, 3, 4)]} -> "
          f"{100 * (1 - cur.get(1, 0) / max(len(A), 1)):.1f} % edited at least once")
    if not f.exists():
        print("   versions.jsonl not there yet (donki_fetch.py --what versions)")
        return {}
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    by = collections.defaultdict(dict)
    for r in rows:
        if r["kind"] == "cmeanalysis":
            by[r["id"]][r["version"]] = r
    full = {i: v for i, v in by.items() if 1 in v and len(v) >= 2}
    ch = collections.Counter()
    dspeed, delay, ddir = [], [], []
    for i, v in full.items():
        a, b = v[1], v[max(v)]
        for k in ("speed", "latitude", "longitude", "halfAngle", "time21_5", "isMostAccurate"):
            ch[k] += a.get(k) != b.get(k)
        if a.get("speed") is not None and b.get("speed") is not None and a["speed"] != b["speed"]:
            dspeed.append(abs(a["speed"] - b["speed"]))
        if None not in (a.get("latitude"), b.get("latitude"), a.get("longitude"), b.get("longitude")):
            d = abs(a["latitude"] - b["latitude"]) + abs(a["longitude"] - b["longitude"])
            if d:
                ddir.append(d)
        if a.get("submitted") and b.get("submitted"):
            delay.append((iso_ns(b["submitted"]) - iso_ns(a["submitted"])) / H)
    n = max(len(full), 1)
    print(f"   {len(rows)} version pages parsed, {len(full)} analyses with their first and last version")
    print("   first -> last version, share of the edited analyses whose field changed: " +
          ", ".join(f"{k} {100 * ch[k] / n:.1f} %" for k in ("speed", "latitude", "longitude", "halfAngle", "time21_5",
                                                             "isMostAccurate")))
    print(f"   when the speed changed (n = {len(dspeed)}): median |change| {q(dspeed, 50):.0f} km/s, p90 {q(dspeed, 90):.0f}; "
          f"direction changed in {len(ddir)} (median |dlat| + |dlon| {q(ddir, 50):.0f} deg)")
    print(f"   hours from the first to the last version: median {q(delay, 50):.1f}, p90 {q(delay, 90):.1f}, "
          f"p99 {q(delay, 99):.1f}; share edited more than 6 h later {100 * np.mean(np.asarray(delay) > 6):.1f} %")
    return {"edited_share": 1 - cur.get(1, 0) / max(len(A), 1), "n_first_last": len(full),
            "changed_share": {k: ch[k] / n for k in ch}, "hours_first_to_last_p50_p90": [q(delay, 50), q(delay, 90)]}


# ---------------------------------------------------------------- 2. latency
def enlil_entry_delays(R):
    """(completion ns, hours from modelCompletionTime to the entry in DONKI) of the runs linked in the saved pages."""
    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("wsaenlilnugget"), dict) and o.get("submittedDate"):
                yield o
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)
    seen = {}
    for f in sorted((R / "raw" / "versions").glob("*.html")):
        ev = F.view_event(f.read_text(encoding="utf-8", errors="replace"))
        for nug in walk(ev or {}):
            done = F._d(nug["wsaenlilnugget"].get("modelCompletionTime"))
            sub = F._d(nug["submittedDate"])
            if done and sub and nug.get("versionId") == 1:
                seen[nug["id"]] = (iso_ns(done), (iso_ns(sub) - iso_ns(done)) / H)
    return list(seen.values())


def audit_latency(R, A, E):
    print("\n== 2. latency by year")
    lat = collections.defaultdict(list)
    for x in A:
        a, b = ns(x.get("submissionTime")), ns(x.get("time21_5"))
        if a and b:
            lat[year(b)].append((a - b) / H)
    print("   CMEAnalysis, submissionTime (of the latest version) - time21_5: year: n, median h, share within 48 h")
    print("   " + "; ".join(f"{y}: {len(v)}, {st.median(v):.1f}, {np.mean(np.asarray(v) < 48):.2f}" for y, v in sorted(lat.items())))
    el = collections.defaultdict(list)
    for x in E:
        starts = [ns(i.get("cmeStartTime")) for i in x.get("cmeInputs") or [] if i.get("cmeStartTime")]
        d = ns(x.get("modelCompletionTime"))
        if starts and d:
            el[year(d)].append((d - min(starts)) / H)
    print("   ENLIL, modelCompletionTime - start of its first CME: year: n, median h")
    print("   " + "; ".join(f"{y}: {len(v)}, {st.median(v):.1f}" for y, v in sorted(el.items())))
    ed = enlil_entry_delays(R)
    by = collections.defaultdict(list)
    for done, d in ed:
        by[year(done)].append(d)
    print(f"   ENLIL, entry in DONKI - modelCompletionTime ({len(ed)} runs linked in the saved analysis pages): "
          "year: n, median h, p90 h, share within 6 h")
    print("   " + "; ".join(f"{y}: {len(v)}, {st.median(v):.2f}, {q(v, 90):.1f}, {np.mean(np.asarray(v) <= 6):.2f}"
                            for y, v in sorted(by.items())))
    rec = [d for done, d in ed if year(done) >= 2021]
    if rec:
        print(f"   runs completed since 2021 (n = {len(rec)}): entry delay median {q(rec, 50):.2f} h, p90 {q(rec, 90):.2f}, "
              f"p95 {q(rec, 95):.2f}, p99 {q(rec, 99):.2f}; within 3 / 6 / 12 h: "
              + " / ".join(f"{100 * np.mean(np.asarray(rec) <= m):.1f} %" for m in (3, 6, 12)))
    return {"enlil_entry_delay_since_2021_h": {"n": len(rec), "p50": q(rec, 50), "p90": q(rec, 90), "p95": q(rec, 95)},
            "enlil_entry_delay_by_year": {y: [len(v), st.median(v)] for y, v in sorted(by.items())},
            "analysis_latency_by_year": {y: [len(v), st.median(v)] for y, v in sorted(lat.items())}}


# ---------------------------------------------------------------- 3. arrivals vs observed shocks
def known_arrivals(runs, margin):
    """Each Earth arrival as it was known when it was due: for every run with an arrival, the run counts if at its
    own predicted arrival time it is still active (not superseded, published). -> list of runs."""
    out = []
    dones = np.asarray([r["done"] for r in runs], np.int64)
    for r in runs:
        if r["arrival"] is None:
            continue
        act = C.active(r["arrival"], C.near(runs, dones, r["arrival"]), margin, horizon_h=0, sigma_max=0.0)
        if any(a["id"] == r["id"] for a in act):
            out.append(r)
    return out


def match(pred, obs, window_h):
    """pred, obs: sorted ns arrays. -> (hits = observed with a prediction within the window, false alarms =
    predictions without an observed shock within the window, signed errors pred - obs (h) of the nearest pairs)."""
    pred, obs = np.asarray(pred, np.int64), np.asarray(obs, np.int64)
    w = window_h * H
    err, hits = [], 0
    for o in obs:
        if len(pred):
            d = pred - o
            j = np.abs(d).argmin()
            if abs(d[j]) <= w:
                hits += 1
                err.append(d[j] / H)
    fa = sum(1 for p in pred if not len(obs) or np.abs(obs - p).min() > w)
    return hits, fa, err


def audit_arrivals(R, E, margin):
    import phase_e_check as PE
    runs = C.parse_enlil(E)
    known = known_arrivals(runs, margin)
    pages = sorted((R / "raw" / "rc").glob("*.htm"))
    rc = PE.parse_rc(pages[-1].read_text(encoding="latin-1")) if pages else None
    rc_ns = np.sort(np.asarray([int(t.value) for t in rc.disturbance.dt.as_unit("ns")], np.int64)) if rc is not None else np.array([], np.int64)
    ips = np.sort(np.asarray([ns(x["eventTime"]) for x in load(R, "ips") if x.get("location") == "Earth" and x.get("eventTime")], np.int64))
    print(f"\n== 3. ENLIL Earth arrivals vs observed shocks (publication margin {margin:g} h). Runs: {len(runs)}; with an "
          f"Earth arrival {sum(r['arrival'] is not None for r in runs)}; arrivals still standing when due {len(known)} "
          f"(direct {sum(not (r['gb'] or r['minor']) for r in known)}, glancing {sum(r['gb'] for r in known)}, "
          f"minor {sum(r['minor'] for r in known)})")
    out = {}
    for name, (a, b) in PERIODS.items():
        lo, hi = ns(a + "T00:00"), ns(b + "T00:00")
        pk = [r for r in known if lo <= r["arrival"] < hi]
        warn = [(r["arrival"] - r["done"]) / H - margin for r in pk]
        print(f"-- {name}: predicted arrivals {len(pk)}; observed: R&C {int(((rc_ns >= lo) & (rc_ns < hi)).sum())}, "
              f"IPS at Earth {int(((ips >= lo) & (ips < hi)).sum())}; warning time (arrival - publication) median "
              f"{q(warn, 50):.0f} h, share inside the 72 h horizon {100 * np.mean((np.asarray(warn) > 0) & (np.asarray(warn) <= 72)) if warn else float('nan'):.0f} %")
        out[name] = {"predicted": len(pk)}
        for truth, t in (("R&C", rc_ns), ("IPS", ips)):
            ob = t[(t >= lo) & (t < hi)]
            for sel, lab in ((lambda r: True, "all"), (lambda r: not (r["gb"] or r["minor"]), "direct"),
                             (lambda r: r["gb"], "glancing")):
                p = np.sort(np.asarray([r["arrival"] for r in pk if sel(r)], np.int64))
                for w in (12, 24):
                    hits, fa, err = match(p, t, w)             # false alarms against ALL observed shocks
                    hits_in = match(p, ob, w)[0] if lab == "all" else None
                    pod = hits_in / len(ob) if hits_in is not None and len(ob) else float("nan")
                    far = fa / len(p) if len(p) else float("nan")
                    e = [x for x in match(p, ob, w)[2]]
                    print(f"   vs {truth:3s} {lab:8s} +-{w:2d} h: predictions {len(p):3d}, false alarms {fa:3d} (FAR {far:.2f})"
                          + (f", observed hit {hits_in}/{len(ob)} (POD {pod:.2f})" if hits_in is not None else "")
                          + (f", timing error mean {np.mean(e):+.1f} h, MAE {np.mean(np.abs(e)):.1f} h" if e else ""))
                    out[name][f"{truth}_{lab}_{w}"] = {"n_pred": len(p), "false_alarms": fa, "far": far, "pod": pod,
                                                         "mae_h": float(np.mean(np.abs(e))) if e else None}
    return out, runs


# ---------------------------------------------------------------- 4. scoreboard
def audit_scoreboard(R):
    S = load(R, "scoreboard")
    print(f"\n== 4. CME Scoreboard: {len(S)} CMEs; with arrival {sum(not x.get('noArrivalObserved') and bool(x.get('arrivalTime')) for x in S)}, "
          f"no arrival observed {sum(bool(x.get('noArrivalObserved')) for x in S)}")
    out = {}
    for name, (a, b) in PERIODS.items():
        lo, hi = ns(a + "T00:00"), ns(b + "T00:00")
        err, n_cme, n_pred, n_fa = [], 0, 0, 0
        for x in S:
            preds = [p for p in x.get("predictions") or [] if p.get("predictedArrivalTime") and p.get("submissionTime")
                     and not str(p.get("predictedMethodName", "")).lower().startswith(("average", "median"))]
            arr = ns(x.get("arrivalTime"))
            if arr is None:
                n_fa += sum(lo <= ns(p["predictedArrivalTime"]) < hi for p in preds)
                continue
            if not lo <= arr < hi:
                continue
            ok = [p for p in preds if ns(p["submissionTime"]) <= arr]
            if ok:
                n_cme += 1
                n_pred += len(ok)
                err.append(float(np.median([(ns(p["predictedArrivalTime"]) - arr) / H for p in ok])))
        print(f"-- {name}: CMEs that arrived with a prediction submitted before the arrival {n_cme} ({n_pred} predictions); "
              f"median prediction per CME: bias {np.mean(err) if err else float('nan'):+.1f} h, MAE "
              f"{np.mean(np.abs(err)) if err else float('nan'):.1f} h; predictions for CMEs that never arrived {n_fa}")
        out[name] = {"cmes": n_cme, "mae_h": float(np.mean(np.abs(err))) if err else None, "pred_no_arrival": n_fa}
    return out


# ---------------------------------------------------------------- 5. issue times with an active arrival
def audit_issue_times(runs, margin):
    print(f"\n== 5. issue times (00 / 06 / 12 / 18 UTC) with at least one active arrival (swp.live.cme.active, margin {margin:g} h)")
    out = {}
    for name, (a, b) in PERIODS.items():
        t, hi = ns(a + "T00:00"), ns(b + "T00:00")
        n = n_act = n_dir = 0
        hours = 0.0
        dones = np.asarray([r["done"] for r in runs], np.int64)
        while t < hi:
            f, act = C.features(t, C.near(runs, dones, t), margin_h=margin)
            n += 1
            n_act += bool(act)
            n_dir += any(not (x["gb"] or x["minor"]) for x in act)
            hours += float((f["k18"] > 0).sum())
            t += 6 * H
        print(f"-- {name}: {n_act}/{n} issue times ({100 * n_act / n:.1f} %); with a direct hit {100 * n_dir / n:.1f} %; "
              f"lead hours with k18 > 0: {100 * hours / (72 * n):.1f} %")
        out[name] = {"issue_times": n, "with_arrival": n_act, "share_lead_hours_k18": hours / (72 * n)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--margin", type=float, default=C.MARGIN_H)
    a = ap.parse_args()
    R = F.root()
    A, E = load(R, "cmeanalysis"), load(R, "enlil")
    res = {"margin_h": a.margin, "versions": audit_versions(R, A), "latency": audit_latency(R, A, E)}
    res["arrivals"], runs = audit_arrivals(R, E, a.margin)
    res["scoreboard"] = audit_scoreboard(R)
    res["issue_times"] = audit_issue_times(runs, a.margin)
    (R / "audit.json").write_text(json.dumps(res, indent=1, default=str))
    print("\n->", R / "audit.json")


if __name__ == "__main__":
    main()
