"""P3 of 26 Nov: scripts/live/phase_e_p3.py (live forecasts with and without the CME expert, then the score)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from swp.live import forecast as F
from test_cme_live import CAND, RULE, _rec
from test_phase_d_live import blend_member, fake_bundle, patched  # noqa: F401  (patched: fixture)

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("phase_e_p3", ROOT / "scripts" / "live" / "phase_e_p3.py")
P3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P3)
RECS = [_rec(1, "2026-11-06T10:00Z", "2026-11-09T06:00Z")]


def test_issue_times():
    T = P3.issue_times("2026-09-26T18:00:00Z", "2026-09-28T07:00:00Z")
    assert len(T) == 7 and str(T[0]) == "2026-09-26 18:00:00+00:00" and str(T[-1]) == "2026-09-28 06:00:00+00:00"


def test_run_then_score(patched, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(F.ACE, "live_frame", lambda *a, **k: (F.ACE.archive_frame(), {}))
    fb = fake_bundle(CAND, {"cme": RULE})
    monkeypatch.setattr(F.Bundle, "__init__", lambda self, p: self.__dict__.update(fb.__dict__))
    calls = []

    def default_get(url, **k):
        calls.append(url)
        if "2026-11-07" in url.split("endDate=")[1]:
            raise RuntimeError("down")
        return json.dumps(RECS).encode()

    monkeypatch.setattr(F, "default_get", default_get)
    rules = tmp_path / "rules.json"
    rules.write_text('{"rtsw": null}')
    for task in (0, 1):
        monkeypatch.setattr(sys, "argv", ["p3", "run", "--bundle", str(tmp_path / "b"), "--rules-file", str(rules), "--out",
                                          str(tmp_path / "o"), "--from", "2026-11-07T00:00:00Z", "--to", "2026-11-08T12:00:00Z",
                                          "--task", str(task), "--of", "2"])
        P3.main()
    files = sorted((tmp_path / "o" / "t0").glob("*.json"))
    assert len(files) == 7 and len(calls) == 7                      # one DONKI call per issue time, reused by the base run
    base = (blend_member(CAND["members"][0]) + blend_member(CAND["members"][1])) / 2
    r = json.loads((tmp_path / "o" / "t0" / "20261108T000000Z.json").read_text())
    assert np.array_equal(r["base"]["y"], base) and r["donki"]["arrivals"] == ["WSA-ENLIL/1/1"] and r["donki"]["max_shift_kms"] > 0
    assert r["cme"]["level"].endswith("+ cme") and "cme" not in r["base"]["level"]
    r = json.loads((tmp_path / "o" / "t0" / "20261107T060000Z.json").read_text())      # DONKI down: the two are equal
    assert r["cme"]["errors"] == ["cme"] and np.array_equal(r["cme"]["y"], r["base"]["y"]) and r["donki"]["error"]
    P3.main()                                                        # everything done: nothing is run again
    assert len(calls) == 7
    idx = pd.date_range("2026-11-01", "2026-11-10 23:00", freq="h", tz="UTC")
    truth = pd.Series(np.where(idx >= pd.Timestamp("2026-11-09", tz="UTC"), 700.0, 430.0), idx)   # the CME arrives
    truth[idx >= pd.Timestamp("2026-11-10 12:00", tz="UTC")] = np.nan                               # not observed yet
    monkeypatch.setattr(P3, "observed", lambda months, work, sm: truth)
    monkeypatch.setattr(sys, "argv", ["p3", "score", "--out", str(tmp_path / "o")])
    capsys.readouterr()
    P3.main()
    out = capsys.readouterr().out
    res = json.loads((tmp_path / "o" / "p3.json").read_text())
    assert res["y0"]["score_%"] < 0 and res["alarm"] is False and "ALARM (y0, worse than +0.5 %): no" in out
    assert res["y0"]["n_t0"] == 7 and res["y0"]["n_pairs"] < 7 * 72 and "cme errors (DONKI failed): 4" in out


def test_check_finds_runs_that_differ_by_more_than_the_expert(patched, tmp_path, monkeypatch, capsys):  # noqa: F811
    from swp.live import cme as C
    spec2 = importlib.util.spec_from_file_location("phase_e_p3_check", ROOT / "scripts" / "live" / "phase_e_p3_check.py")
    CK = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(CK)
    L1 = CK.L1
    rule = {**RULE}
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "candidate.json").write_text(json.dumps({"rules": {"cme": rule}}))
    runs = C.parse_enlil(RECS)
    base = np.full(72, 400.0)
    (tmp_path / "o" / "t0").mkdir(parents=True)
    for t0, extra in (("20261108T000000Z", 0.0), ("20261108T060000Z", -3.0)):   # the second: inputs differed
        y, info = C.expert(base, int(pd.Timestamp(t0).value), runs, rule)
        r = {"t0": t0, "cme": {"y": list(y + extra), "seconds": 1, "level": "x + cme", "system": "cand", "errors": []},
             "base": {"y": list(base), "seconds": 1}, "donki": {"arrivals": [x["id"] for x in info["arrivals"]]}}
        (tmp_path / "o" / "t0" / f"{t0}.json").write_text(json.dumps(r))
    monkeypatch.setattr(L1, "load_runs", lambda: (runs, None))
    idx = pd.date_range("2026-11-01", "2026-11-12", freq="h", tz="UTC")
    monkeypatch.setattr(CK.P3, "observed", lambda m, w, sm: pd.Series(np.where(idx >= pd.Timestamp("2026-11-09", tz="UTC"), 700.0, 430.0), idx))
    monkeypatch.setattr(sys, "argv", ["ck", "--out", str(tmp_path / "o"), "--bundle", str(tmp_path / "b")])
    CK.main()
    out = capsys.readouterr().out
    res = json.loads((tmp_path / "o" / "p3_check.json").read_text())
    assert res["n_inputs_differ"] == 1 and "lowered anywhere: 1" in out and res["y0"]["score_%"] < 0 and not res["alarm_clean"]
