"""P1 + P2 of 26 Nov: scripts/live/cme_live_check.py end to end on a fake bundle (record with the archived DONKI
answer, then replay from the recording), and its independent implementation of the expert against swp.live.cme."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swp.live import cme as C
from swp.live import donki as DK
from swp.live import forecast as F
from test_cme_live import CAND, RULE, _rec
from test_phase_d_live import blend_member, fake_bundle, patched  # noqa: F401  (patched: fixture)

ROOT = Path(__file__).resolve().parents[1]
T0 = "20261108T000000Z"
RECS = [_rec(1, "2026-11-06T10:00Z", "2026-11-09T06:00Z"),                       # known at t0, arrives at lead 30
        _rec(2, "2026-11-07T22:00Z", "2026-11-08T12:00Z", cme="c2"),             # finished 2 h before t0: margin 6 h
        _rec(3, "2026-11-08T03:00Z", "2026-11-08T20:00Z", cme="c3"),             # finished after t0 (same date)
        _rec(4, "2026-11-05T08:00Z", "2026-11-08T02:00Z", cme="c1"),             # older run of c1: superseded by run 1
        _rec(5, "2026-11-04T08:00Z", "2026-11-08T09:00Z", gb=True, cme="c5"),    # glancing blow: weight 0
        _rec(6, "2026-10-20T08:00Z", "2026-11-08T05:00Z", cme="c6"),             # older than the 10-day window
        _rec(7, "2026-11-09T01:00Z", "2026-11-10T05:00Z", cme="c7")]             # after endDate: not in the answer


def _load():
    spec = importlib.util.spec_from_file_location("cme_live_check", ROOT / "scripts" / "live" / "cme_live_check.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


K = _load()


def test_independent_expert_is_the_live_expert():
    rng = np.random.default_rng(1)
    recs = []
    for i in range(400):                                 # random runs around a year, several per CME
        done = pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(minutes=int(rng.integers(0, 360 * 1440)))
        arr = done + pd.Timedelta(minutes=int(rng.integers(600, 5 * 1440)))
        recs.append(_rec(i, done.strftime("%Y-%m-%dT%H:%MZ"), arr.strftime("%Y-%m-%dT%H:%MZ") if rng.random() < 0.6 else None,
                         speed=float(rng.integers(300, 2500)), gb=bool(rng.random() < 0.3), cme=f"c{int(rng.integers(0, 200))}"))
    runs = C.parse_enlil(recs)
    bands = [(1, 24), (25, 48), (49, 72)]
    hit = 0
    for rule in (RULE, {**RULE, "sigma": 24.0, "gb_weight": 0.5, "margin_h": 10.0}, {**RULE, "const": 520.0}):
        for k in range(300):
            t0 = pd.Timestamp("2026-01-15", tz="UTC") + pd.Timedelta(hours=int(rng.integers(0, 330 * 24)))
            y = rng.normal(420, 60, 72)
            ref, info = C.expert(y, int(t0.value), runs, rule)
            got, ids = K.independent_expert(y, recs, t0.to_pydatetime(), rule, bands)
            assert np.abs(got - ref).max() < 1e-9 and ids == sorted(a["id"] for a in info["arrivals"])
            hit += info["max_shift_kms"] > 0
    assert hit > 100


@pytest.fixture
def setup(patched, tmp_path, monkeypatch):  # noqa: F811
    import swp.paths
    data = tmp_path / "data"
    (data / "donki" / "raw" / "enlil").mkdir(parents=True)
    (data / "donki" / "raw" / "enlil" / "enlil_202611.json").write_text(json.dumps(RECS[:3] + RECS[3:5] + RECS[6:]))
    (data / "donki" / "raw" / "enlil" / "enlil_202610.json").write_text(json.dumps([RECS[5], RECS[0]]))   # run 1 twice
    monkeypatch.setattr(swp.paths, "DATA", data)
    monkeypatch.setattr(F.ACE, "live_frame", lambda *a, **k: (F.ACE.archive_frame(), {}))
    bundles = {"cme": fake_bundle(CAND, {"cme": RULE}), "base": fake_bundle(CAND, None)}
    monkeypatch.setattr(F.Bundle, "__init__", lambda self, p: self.__dict__.update(bundles[Path(p).name].__dict__))
    rules = tmp_path / "rules.json"
    rules.write_text('{"rtsw": null}')
    return tmp_path, rules


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["cme_live_check.py", *argv])
    return K.main()


def test_record_then_replay(setup, monkeypatch, capsys):
    tmp, rules = setup
    rc = _run(monkeypatch, "record", "--bundle", str(tmp / "cme"), "--base-bundle", str(tmp / "base"), "--rules-file",
              str(rules), "--dir", str(tmp / "out"), "--t0", "20261101T000000Z", T0, "--no-live-compare")
    out = capsys.readouterr().out
    assert rc == 0 and "P1 -> PASS" in out and "P2 -> PASS" in out and "20261101T000000Z: no active arrival" in out
    d = tmp / "out" / T0
    exp = json.loads((d / "expected.json").read_text())
    index = json.loads((d / "rec" / "index.json").read_text())
    assert list(index) == [DK.url_for(F.parse_t0(T0))] and exp["donki_url"] == list(index)[0]
    served = json.loads((d / "rec" / index[exp["donki_url"]]["file"]).read_bytes())
    assert sorted(x["simulationID"] for x in served) == [f"WSA-ENLIL/{i}/1" for i in (1, 2, 3, 4, 5)]   # 6, 7: out of range
    base = (blend_member(CAND["members"][0]) + blend_member(CAND["members"][1])) / 2
    y = np.asarray(exp["cases"]["cme"]["y"])
    amp = RULE["a"] * 1500.0 ** RULE["b"]
    assert np.array_equal(exp["cases"]["no_cme"]["y"], base) and np.array_equal(exp["cases"]["base_bundle"]["y"], base)
    assert np.isclose(y[29], base[29] + 0.5 * (amp - base[29])) and y[0] == base[0]          # only run 1 acts
    assert [a["id"] for a in exp["cases"]["cme"]["cme"]["arrivals"]] == ["WSA-ENLIL/5/1", "WSA-ENLIL/1/1"]
    assert np.abs(y - np.asarray(exp["reference_offline"])).max() < 1e-9
    for name in K.FAILURES:
        c = exp["cases"][name]
        assert np.array_equal(c["y"], base) and c["errors"] == ["cme"] and "+ cme" not in c["level"]
    assert exp["cases"]["empty_list"]["errors"] == [] and exp["passed"] == {"P1": True, "P2": True}
    assert json.loads((d / "record" / "forecast.json").read_text())["t0"] == "2026-11-08T00:00:00Z"
    with pytest.raises(SystemExit):                      # a recording is never overwritten
        _run(monkeypatch, "record", "--bundle", str(tmp / "cme"), "--dir", str(tmp / "out"), "--t0", T0, "--no-live-compare")
    rc = _run(monkeypatch, "replay", "--bundle", str(tmp / "cme"), "--rules-file", str(rules), "--dir", str(d))
    out = capsys.readouterr().out
    assert rc == 0 and "TOTAL max |dif| = 0.0000 km/s" in out and "P1 -> PASS" in out and "P2 -> PASS" in out
    assert "DIFFERENT" not in out and "WARNING" not in out


def test_a_wrong_forecast_fails(setup, monkeypatch, capsys):
    tmp, rules = setup
    real = C.expert
    monkeypatch.setattr(C, "expert", lambda y, *a, **k: (lambda o, i: (o + 0.01 * (o != y), i))(*real(y, *a, **k)))
    rc = _run(monkeypatch, "record", "--bundle", str(tmp / "cme"), "--base-bundle", str(tmp / "base"), "--rules-file",
              str(rules), "--dir", str(tmp / "out"), "--t0", T0, "--no-live-compare")
    assert rc == 1 and "P1 -> FAIL" in capsys.readouterr().out


def test_the_gap_system_never_gets_the_expert_nor_calls_donki(patched, tmp_path, monkeypatch):  # noqa: F811
    """Review R (26 Nov): rules cme systems = ["cand"]; with an ACE gap >= 7 h the system is lag7 and the forecast
    is the one of the bundle without cme, with no DONKI download."""
    from test_phase_d_live import B
    monkeypatch.setattr(F.ACE, "live_frame", lambda *a, **k: (F.ACE.archive_frame(), {}))
    monkeypatch.setattr(F.ACE, "gap_hours", lambda *a, **k: 8)
    calls = []

    def get(url):
        calls.append(url)
        return json.dumps(RECS).encode()

    out = {}
    for name, rules in (("cme", {"cme": RULE}), ("base", {})):
        b = fake_bundle(CAND, {**rules, "rtsw": None, "gap_systems": [[7, "lag7"]]})
        b.systems["lag7"] = B
        out[name] = F.forecast(T0, b, tmp_path / name, source="live", get=get)
    (y, d), (yb, db) = out["cme"], out["base"]
    assert d["system"] == "lag7" and np.array_equal(y, yb) and np.array_equal(y, blend_member(B))
    assert "cme" not in d and "cme" not in d["level"] and not d["errors"] and calls == []
