#!/usr/bin/env python3
"""P1 + P2 of 26 Nov (plan_semana section 9): the CME expert of a `_cme` bundle on the LIVE path of forecast.py, at an
issue time with an active ENLIL arrival, and what happens when DONKI fails. A test tool: it is NOT part of the ZIP.

  record (Engaging, network + $SWP_DATA/donki):
      python scripts/live/cme_live_check.py record --bundle B_cme [--base-bundle B_mix_lag7] --dir D [--t0 T ...]
    For the first --t0 with an active direct arrival in the archive: forecast(source="live") with every HTTP answer
    recorded in D/rec (the format of submission/tools/parity.py: index.json url -> file or error). The DONKI answer is
    the archived one (the records of $SWP_DATA/donki/raw/enlil whose completion date is in [startDate, endDate] of the
    URL, which is what the service returns; --donki live asks the service instead). Then, all from the recording:
      P1  the forecast with the expert against (a) the offline reference: the same forecast without the expert +
          the terms of phase_e_l1.py from the whole archive, and (b) an independent implementation of the expert
          (plain datetime arithmetic, nothing of swp.live.cme) fed with the recorded DONKI answer; tolerance 1e-4 km/s
      P2  DONKI failing (timeout, HTTP 503, invalid JSON, truncated JSON, not a list, blocked domain): the forecast
          must be identical to the one without the expert (and to the one of --base-bundle, the bundle without
          "cme") and diag must carry an error of the step "cme"; an empty list is a valid answer (no arrivals)
    D/expected.json keeps every forecast in full precision; D/record/ is what parity.py record would have written.
  replay (container, no network; only D and the bundle):
      python3 /diag/cme_live_check.py replay --bundle /app/bundle --rules-file /app/rules.json --dir D
    The same cases from the recording, compared with D/expected.json (Engaging) and with the references.
Exit code 0 only when P1 and P2 pass.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import socket
import sys
import tempfile
import time
import urllib.error
from pathlib import Path

import numpy as np

_P = Path(__file__).resolve().parents
ROOT = _P[2] if len(_P) > 2 else _P[-1]                # in the container the script sits in /diag
H = 72
TOL = 1e-4
T0_DEFAULT = ["20260907T120000Z", "20260908T000000Z", "20260801T120000Z", "20261014T000000Z", "20260827T120000Z"]
FAILURES = ("timeout", "http_503", "invalid_json", "truncated_json", "not_a_list", "blocked_domain")


def _t(s):
    return dt.datetime.strptime(s[:16], "%Y-%m-%dT%H:%M").replace(tzinfo=dt.timezone.utc)


def independent_terms(records, t0, rule):
    """(S, A, ids of the active arrivals) of the expert from raw DONKI records, written apart from swp.live.cme:
    a run is known when t0 - window <= completion <= t0 - margin; it counts when it is the newest known run of at
    least one of its CMEs; kernel: 0 before -sigma, linear rise, 1 for 24 h, linear tail of 24 h."""
    known = {}
    for x in records:
        if not isinstance(x, dict) or not x.get("cmeInputs") or not x.get("modelCompletionTime"):
            continue
        done = _t(x["modelCompletionTime"])
        if t0 - dt.timedelta(days=float(rule.get("window_d", 10.0))) <= done <= t0 - dt.timedelta(hours=float(rule["margin_h"])):
            known[str(x["simulationID"])] = (done, x)
    newest = {}
    for i, (done, x) in known.items():
        for c in x["cmeInputs"]:
            k = str(c.get("CMEID"))
            if k not in newest or (done, i) > newest[k]:
                newest[k] = (done, i)
    sigma = float(rule["sigma"])
    S, num, ids = [0.0] * H, [0.0] * H, []
    for i, (done, x) in known.items():
        if not any(newest[str(c.get("CMEID"))] == (done, i) for c in x["cmeInputs"]):
            continue
        if not x.get("estimatedShockArrivalTime"):
            continue
        arr = _t(x["estimatedShockArrivalTime"])
        if not (t0 - dt.timedelta(hours=47) <= arr <= t0 + dt.timedelta(hours=H + sigma)):
            continue
        ids.append(i)
        w = float(rule.get("gb_weight", 1.0)) if (x.get("isEarthGB") or x.get("isEarthMinorImpact")) else 1.0
        amp = float(rule["const"]) if rule.get("const") is not None else \
            float(rule["a"]) * max(float(c["speed"]) for c in x["cmeInputs"]) ** float(rule["b"])
        for h in range(1, H + 1):
            d = (t0 + dt.timedelta(hours=h) - arr).total_seconds() / 3600.0
            k = 0.0 if (d < -sigma or d > 48.0) else ((d + sigma) / sigma if d < 0 else (1.0 if d <= 24.0 else (48.0 - d) / 24.0))
            S[h - 1] += k * w
            num[h - 1] += k * w * amp
    A = [n / s if s > 0 else 0.0 for n, s in zip(num, S)]
    return S, A, sorted(ids)


def independent_expert(y, records, t0, rule, bands):
    S, A, ids = independent_terms(records, t0, rule)
    out = []
    for h in range(H):
        lam = next((float(l) for (lo, hi), l in zip(bands, rule["lambda"]) if lo <= h + 1 <= hi), 0.0)
        out.append(float(y[h]) + lam * min(S[h], 1.0) * max(A[h] - float(y[h]), 0.0))
    return np.asarray(out), ids


def versions():
    out = {"python": sys.version.split()[0]}
    for m in ("numpy", "pandas", "scipy", "sklearn", "joblib", "xgboost", "torch", "astropy", "yaml"):
        try:
            out[m] = __import__(m).__version__
        except Exception as e:  # noqa: BLE001
            out[m] = f"? {type(e).__name__}"
    return out


def replay_get(rec, index, donki_host, mode=None):
    """get(url) served from the recording; mode: one of FAILURES or "empty_list" for the DONKI URL."""
    def get(url):
        if mode and donki_host in url:
            if mode == "timeout":
                raise RuntimeError(f"{url}: timed out") from socket.timeout("timed out")
            if mode == "http_503":
                raise RuntimeError(f"{url}: HTTP Error 503: Service Unavailable") from \
                    urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None)
            if mode == "blocked_domain":
                e = urllib.error.URLError(socket.gaierror(-2, "Name or service not known"))
                raise RuntimeError(f"{url}: {e}") from e
            if mode == "invalid_json":
                return b"<html><head><title>503 Service Temporarily Unavailable</title></head><body></body></html>"
            if mode == "not_a_list":
                return b'{"error": "Internal Server Error", "status": 500}'
            if mode == "empty_list":
                return b"[]"
            if mode == "truncated_json":
                data = (rec / index[url]["file"]).read_bytes()
                return data[:len(data) // 2]
            raise ValueError(mode)
        e = index.get(url)
        if e is None:
            raise RuntimeError(f"{url}: not recorded") from TimeoutError("not recorded")
        if "error" in e:
            if e.get("http_code"):
                raise RuntimeError(e["error"]) from urllib.error.HTTPError(url, e["http_code"], "recorded", {}, None)
            raise RuntimeError(e["error"]) from OSError("recorded network error")
        return (rec / e["file"]).read_bytes()
    return get


def one(F, t0, bundle, rules, get):
    work = Path(tempfile.mkdtemp(prefix="cme_live_"))
    t = time.time()
    y, diag = F.forecast(t0, bundle, work, rules_override=rules, get=get)
    return np.asarray(y, np.float64), diag, round(time.time() - t, 1)


def run_cases(F, DK, d, t0, bundle, base_bundle, rules, only=None):
    """Every case from the recording -> {name: {"y", "level", "system", "errors" (steps), "cme", "seconds"}}."""
    rec = d / "rec"
    index = json.loads((rec / "index.json").read_text())
    names = ["cme", "no_cme"] + (["base_bundle"] if base_bundle is not None else []) + list(FAILURES) + ["empty_list"]
    out = {}
    for name in [n for n in names if not only or n in only or n in ("cme", "no_cme")]:
        if name == "cme":
            y, diag, s = one(F, t0, bundle, rules, replay_get(rec, index, DK.HOST))
        elif name == "no_cme":
            y, diag, s = one(F, t0, bundle, {**(rules or {}), "cme": None}, replay_get(rec, index, DK.HOST))
        elif name == "base_bundle":
            y, diag, s = one(F, t0, base_bundle, rules, replay_get(rec, index, DK.HOST))
        else:
            y, diag, s = one(F, t0, bundle, rules, replay_get(rec, index, DK.HOST, name))
        out[name] = {"y": [float(v) for v in y], "level": diag.get("level"), "system": diag.get("system"),
                     "errors": [e.get("step") for e in diag.get("errors", []) if isinstance(e, dict)],
                     "cme_error": next((e.get("error") for e in diag.get("errors", [])
                                        if isinstance(e, dict) and e.get("step") == "cme"), None),
                     "cme": diag.get("cme"), "seconds": s}
        print(f"  case {name:15s} {s:6.1f} s | {diag.get('level')} | errors {out[name]['errors']}", flush=True)
    return out


def mx(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def verdict(cases, rule, bands, donki_records, t0_dt, clip, ref_offline=None, expected=None):
    """Prints P1 / P2 and returns (ok1, ok2, reference of the independent implementation)."""
    y, base = np.asarray(cases["cme"]["y"]), np.asarray(cases["no_cme"]["y"])
    inside = bool((base > clip[0]).all() and (base < clip[1]).all())
    ind, ids = independent_expert(base, donki_records, t0_dt, rule, bands)
    ind = np.clip(ind, clip[0], clip[1])
    info = cases["cme"]["cme"] or {}
    shift = y - base
    lead = int(np.argmax(shift)) + 1
    print(f"\nP1 | level '{cases['cme']['level']}' | DONKI: {info.get('n_records')} records -> {info.get('n_runs')} runs, "
          f"arrivals {[a['id'] for a in info.get('arrivals', [])]} (independent: {ids})")
    print(f"P1 | shift of the expert: max {shift.max():.4f} km/s at lead {lead} ({base[lead - 1]:.2f} -> {y[lead - 1]:.2f}), "
          f"leads moved {int((shift != 0).sum())}/72, min {shift.min():.4f}; diag max_shift_kms {info.get('max_shift_kms')}")
    d_ind = mx(y, ind)
    ok = ["+ cme" in str(cases["cme"]["level"]), bool(shift.max() > 0), d_ind <= TOL, inside,
          "cme" not in cases["cme"]["errors"], "cme" not in str(cases["no_cme"]["level"])]
    line = f"P1 | live path vs independent implementation: max |dif| {d_ind:.2e} km/s"
    if ref_offline is not None:
        d_off = mx(y, ref_offline)
        ok.append(d_off <= TOL)
        line += f" | vs offline reference (phase_e_l1 terms, whole archive): max |dif| {d_off:.2e} km/s"
    print(line + f" | tolerance {TOL:g} | forecast without the expert inside the clip {clip}: {inside}")
    ok1 = all(ok)
    print(f"P1 -> {'PASS' if ok1 else 'FAIL'}")
    ok2 = True
    print("P2 | DONKI failing: forecast vs the one without the expert" + (" / vs the bundle without cme" if "base_bundle" in cases else ""))
    if "base_bundle" in cases:
        db = mx(base, cases["base_bundle"]["y"])
        ok2 &= db == 0.0
        print(f"P2 | no_cme (rules cme = null) vs base bundle '{cases['base_bundle']['level']}': max |dif| {db:.2e} km/s "
              f"{'ok' if db == 0.0 else 'DIFFERENT'}")
    for name in FAILURES:
        if name not in cases:
            continue
        c = cases[name]
        dn = mx(c["y"], base)
        good = dn == 0.0 and "cme" in c["errors"] and "+ cme" not in str(c["level"]) and c["cme"] is None
        if "base_bundle" in cases:
            good &= mx(c["y"], cases["base_bundle"]["y"]) == 0.0
        ok2 &= good
        print(f"P2 | {name:15s} max |dif| {dn:.2e} km/s | level '{c['level']}' | cme error: {str(c['cme_error'])[:110]} "
              f"-> {'ok' if good else 'FAIL'}")
    if "empty_list" in cases:
        c = cases["empty_list"]
        good = mx(c["y"], base) == 0.0 and "cme" not in c["errors"]
        ok2 &= good
        print(f"P2 | {'empty_list':15s} max |dif| {mx(c['y'], base):.2e} km/s | level '{c['level']}' | no error expected "
              f"-> {'ok' if good else 'FAIL'}")
    print(f"P2 -> {'PASS' if ok2 else 'FAIL'}")
    if expected is not None:
        print("vs Engaging (expected.json), max |dif| per case (km/s):")
        worst = 0.0
        for name, c in cases.items():
            if name in expected["cases"]:
                e = expected["cases"][name]
                dd = mx(c["y"], e["y"])
                worst = max(worst, dd)
                same = c["level"] == e["level"] and c["errors"] == e["errors"]
                print(f"  {name:15s} {dd:.4f} | level and error steps {'equal' if same else 'DIFFERENT: ' + str(e['level']) + ' ' + str(e['errors'])}")
        print(f"  TOTAL max |dif| = {worst:.4f} km/s")
    return ok1, ok2, ind


def record(a, F, DK, CME):
    import pandas as pd
    sys.path.insert(0, str(ROOT / "scripts" / "live"))
    import phase_e_l1 as L1
    from swp.paths import DATA
    bundle = F.Bundle(a.bundle)
    rule = bundle.rules.get("cme")
    if not rule:
        raise SystemExit(f"{a.bundle}: the bundle rules have no \"cme\"")
    base_bundle = F.Bundle(a.base_bundle) if a.base_bundle else None
    if base_bundle is not None and base_bundle.rules.get("cme"):
        raise SystemExit(f"{a.base_bundle}: --base-bundle must be the bundle WITHOUT cme")
    rules = json.loads(Path(a.rules_file).read_text()) if a.rules_file else None
    bands = [tuple(b) for b in bundle.rules.get("bands", F.BL.BANDS)]
    clip = [float(v) for v in bundle.rules.get("clip_kms", [200.0, 1500.0])]
    raw = []
    for f in sorted((Path(DATA) / "donki" / "raw" / "enlil").glob("*.json")):
        raw += json.loads(f.read_bytes())
    by_id = {str(x.get("simulationID")): x for x in raw}                      # a list downloaded twice: one copy
    raw = sorted(by_id.values(), key=lambda x: (str(x.get("modelCompletionTime")), str(x.get("simulationID"))))
    runs = CME.parse_enlil(raw)
    print(f"archive: {len(raw)} WSA-ENLIL records -> {len(runs)} runs; rule {json.dumps(rule)}", flush=True)
    lam = np.repeat(np.asarray(rule["lambda"], float), [hi - lo + 1 for lo, hi in bands])
    for t0s in a.t0 or T0_DEFAULT:
        t0 = F.parse_t0(t0s)
        S, A = L1.terms(pd.DatetimeIndex([t0]), runs, rule, float(rule["margin_h"]))
        if not (lam * np.minimum(S[0], 1.0) * A[0]).max() > 0:
            print(f"t0 {t0s}: no active arrival with weight in the archive, skipped", flush=True)
            continue
        d = Path(a.dir) / t0s
        rec = d / "rec"
        if (rec / "index.json").exists():
            raise SystemExit(f"{d} already has a recording: not overwritten")
        rec.mkdir(parents=True, exist_ok=True)
        index = {}

        def get(url):
            key = hashlib.sha1(url.encode()).hexdigest()
            if DK.HOST in url and a.donki == "archive":
                q = dict(p.split("=") for p in url.split("?", 1)[1].split("&"))
                data = json.dumps([x for x in raw if q["startDate"] <= str(x["modelCompletionTime"])[:10] <= q["endDate"]]).encode()
                (rec / key).write_bytes(data)
                index[url] = {"file": key, "bytes": len(data), "source": "archive: $SWP_DATA/donki/raw/enlil, completion "
                              "date in [startDate, endDate]"}
                return data
            try:
                data = F.default_get(url)
            except Exception as e:  # noqa: BLE001
                c = e.__cause__ or e
                index[url] = {"error": f"{type(e).__name__}: {e}"[:300], "http_code": getattr(c, "code", None)}
                raise
            (rec / key).write_bytes(data)
            index[url] = {"file": key, "bytes": len(data)}
            return data

        print(f"\n===== t0 {t0s}: live forecast, every answer recorded in {rec}", flush=True)
        y, diag, secs = one(F, t0s, bundle, rules, get)
        (rec / "index.json").write_text(json.dumps(index, indent=1))
        out = d / "record"
        out.mkdir(parents=True, exist_ok=True)
        F.write_forecast(diag.get("t0", t0s), y, out / "forecast.json")
        (out / "diag.json").write_text(json.dumps(diag, indent=1, default=str))
        n_err = sum("error" in v for v in index.values())
        (out / "meta.json").write_text(json.dumps({
            "t0": t0s, "mode": "record", "seconds": secs, "rules": rules, "bundle": str(a.bundle), "versions": versions(),
            "recorded": {"urls": len(index), "errors": n_err, "bytes": sum(v.get("bytes", 0) for v in index.values())}}, indent=1))
        steps = [e.get("step") for e in diag.get("errors", [])]
        print(f"[record] {diag.get('level')} | system {diag.get('system')} | gap {diag.get('gap_h')} h | {secs} s | "
              f"{len(index)} URLs ({n_err} with error) | error steps {steps} | cme {json.dumps(diag.get('cme'), default=str)[:400]}",
              flush=True)
        durl = [u for u in index if DK.HOST in u]
        if "+ cme" not in str(diag.get("level")) or not (diag.get("cme") or {}).get("max_shift_kms", 0) > 0 or len(durl) != 1:
            print(f"t0 {t0s}: the live forecast did not apply a shift (level / system above; DONKI URLs {durl}); "
                  f"recording kept in {d}, next t0", flush=True)
            continue
        donki_records = json.loads((rec / index[durl[0]]["file"]).read_bytes())
        print(f"DONKI answer in the recording: {durl[0]} | {len(donki_records)} records, {index[durl[0]]['bytes']} bytes, "
              f"{a.donki}", flush=True)
        if a.donki == "archive" and not a.no_live_compare:               # informative: the service today, same range
            try:
                live = json.loads(F.default_get(durl[0], timeout=20, tries=2))
                ia, il = {str(x["simulationID"]) for x in donki_records}, {str(x["simulationID"]) for x in live}
                same = sum(json.dumps(by_id[i], sort_keys=True) == json.dumps(x, sort_keys=True)
                           for x in live for i in [str(x["simulationID"])] if i in ia)
                print(f"DONKI today for the same URL: {len(live)} records; only in the archive {sorted(ia - il)}, only "
                      f"live {sorted(il - ia)}, identical records {same}/{len(ia & il)}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"DONKI today for the same URL: not compared ({type(e).__name__}: {str(e)[:150]})", flush=True)
        print("cases from the recording:", flush=True)
        cases = run_cases(F, DK, d, t0s, bundle, base_bundle, rules, a.cases)
        d_rr = mx(cases["cme"]["y"], y)
        print(f"record vs replay of the same recording: max |dif| {d_rr:.2e} km/s", flush=True)
        base = np.asarray(cases["no_cme"]["y"])
        ref = np.clip(CME.apply_expert(base, S[0], A[0], lam), clip[0], clip[1])
        ok1, ok2, ind = verdict(cases, rule, bands, donki_records, t0.to_pydatetime(), clip, ref_offline=ref)
        ok1 &= d_rr == 0.0
        (d / "expected.json").write_text(json.dumps({
            "t0": t0s, "bundle": Path(a.bundle).name, "base_bundle": Path(a.base_bundle).name if a.base_bundle else None,
            "rules": rules, "cme_rule": rule, "donki_url": durl[0], "cases": cases, "reference_offline": [float(v) for v in ref],
            "reference_independent": [float(v) for v in ind], "record_y": [float(v) for v in y],
            "passed": {"P1": bool(ok1), "P2": bool(ok2)}, "versions": versions()}, indent=1, default=str))
        print(f"\nRESULT t0 {t0s}: P1 {'PASS' if ok1 else 'FAIL'} | P2 {'PASS' if ok2 else 'FAIL'} -> {d}", flush=True)
        return 0 if (ok1 and ok2) else 1
    print("no issue time gave a forecast with a CME shift: nothing verified")
    return 2


def replay(a, F, DK):
    d = Path(a.dir)
    exp = json.loads((d / "expected.json").read_text())
    bundle = F.Bundle(a.bundle)
    rule = bundle.rules.get("cme")
    if not rule:
        raise SystemExit(f"{a.bundle}: the bundle rules have no \"cme\"")
    if rule != exp["cme_rule"]:
        print(f"WARNING: rules cme of this bundle {json.dumps(rule)} != the recorded one {json.dumps(exp['cme_rule'])}")
    rules = json.loads(Path(a.rules_file).read_text()) if a.rules_file else None
    if rules != exp["rules"]:
        print(f"WARNING: rules file {rules} != the one of the recording {exp['rules']}")
    bands = [tuple(b) for b in bundle.rules.get("bands", F.BL.BANDS)]
    clip = [float(v) for v in bundle.rules.get("clip_kms", [200.0, 1500.0])]
    base_bundle = F.Bundle(a.base_bundle) if a.base_bundle else None
    index = json.loads((d / "rec" / "index.json").read_text())
    donki_records = json.loads((d / "rec" / index[exp["donki_url"]]["file"]).read_bytes())
    print(f"replay of {d} (t0 {exp['t0']}, recorded with {exp['bundle']}); versions {versions()}", flush=True)
    cases = run_cases(F, DK, d, exp["t0"], bundle, base_bundle, rules, a.cases)
    ok1, ok2, _ = verdict(cases, rule, bands, donki_records, F.parse_t0(exp["t0"]).to_pydatetime(), clip,
                          ref_offline=np.asarray(exp["reference_offline"]), expected=exp)
    out = d / "replay"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases.json").write_text(json.dumps({"cases": cases, "passed": {"P1": bool(ok1), "P2": bool(ok2)},
                                                "versions": versions()}, indent=1, default=str))
    print(f"\nRESULT t0 {exp['t0']}: P1 {'PASS' if ok1 else 'FAIL'} | P2 {'PASS' if ok2 else 'FAIL'} -> {out}", flush=True)
    return 0 if (ok1 and ok2) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["record", "replay"])
    ap.add_argument("--bundle", required=True, help="the bundle with rules cme")
    ap.add_argument("--base-bundle", default=None, help="the same bundle without cme (candidate_..._mix_lag7)")
    ap.add_argument("--rules-file", default=None, help="submission/rules.json (merged over the bundle rules)")
    ap.add_argument("--dir", required=True, help="record: parent directory (one sub-directory per t0); replay: the t0 directory")
    ap.add_argument("--t0", nargs="*", default=None, help=f"record: issue times to try in order (default {' '.join(T0_DEFAULT)})")
    ap.add_argument("--donki", default="archive", choices=["archive", "live"])
    ap.add_argument("--no-live-compare", action="store_true")
    ap.add_argument("--cases", nargs="*", default=None, help="only these failure cases (cme and no_cme always run)")
    a = ap.parse_args()
    os.environ["SWP_KMUNET"] = str(Path(a.bundle) / "unet" / "unet.pt")
    try:
        import swp  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(ROOT / "src"))
    from swp.live import cme as CME
    from swp.live import donki as DK
    from swp.live import forecast as F
    return record(a, F, DK, CME) if a.mode == "record" else replay(a, F, DK)


if __name__ == "__main__":
    sys.exit(main())
