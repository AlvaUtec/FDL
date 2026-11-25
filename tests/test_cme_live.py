"""Phase E (25 Nov), level L1 in the live code: the CME expert after the regime (off unless the bundle rules carry
"cme"), the DONKI download, what happens when it fails, and the bundle export."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swp.live import cme as C
from swp.live import donki as DK
from swp.live import forecast as F
from test_phase_d_live import A, B, blend_member, fake_bundle, patched  # noqa: F401  (patched: fixture)

ROOT = Path(__file__).resolve().parents[1]
H = 72
T0 = "2026-11-08T00:00:00Z"
T0_NS = int(pd.Timestamp(T0).value)
RULE = {"sigma": 12.0, "a": 82.5, "b": 0.264, "gb_weight": 0.0, "margin_h": 6.0, "lambda": [0.25, 0.5, 0.25],
        "systems": ["cand"], "window_d": 10.0}
CAND = {**A, "members": [A, B]}


def _rec(i, done, arrival, speed=1500.0, gb=False, cme="c1"):
    return {"simulationID": f"WSA-ENLIL/{i}/1", "modelCompletionTime": done, "estimatedShockArrivalTime": arrival,
            "isEarthGB": gb, "isEarthMinorImpact": False, "kp_90": 7,
            "cmeInputs": [{"CMEID": cme, "speed": speed, "halfAngle": 45.0}]}


RECS = [_rec(1, "2026-11-06T10:00Z", "2026-11-09T06:00Z"),                       # known at t0, arrives at lead 30
        _rec(2, "2026-11-07T22:00Z", "2026-11-08T12:00Z", cme="c2"),             # finished 2 h before t0: margin 6 h
        _rec(3, "2026-11-08T03:00Z", "2026-11-08T20:00Z", cme="c3")]             # finished after t0
BASE = (blend_member(A) + blend_member(B)) / 2


def _get(payload, log=None):
    def get(url):
        if log is not None:
            log.append(url)
        if isinstance(payload, Exception):
            raise payload
        return payload
    return get


def run(tmp_path, rules, source="archive", archive=None, get=None):
    return F.forecast(T0, fake_bundle(CAND, rules), tmp_path, source=source, archive=archive or {"frame": None}, get=get)


def test_url_and_window():
    assert DK.url_for(T0) == ("https://ccmc.gsfc.nasa.gov/DONKI/WS/get/WSAEnlilSimulations"
                              "?startDate=2026-10-29&endDate=2026-11-08")
    recs, rep = DK.fetch_enlil(T0, _get(json.dumps(RECS).encode()))
    assert len(recs) == 3 and rep["n_records"] == 3 and len(rep["sha256"]) == 64 and rep["url"] == DK.url_for(T0)
    assert DK.fetch_enlil(T0, _get(b"[]"))[0] == [] and DK.fetch_enlil(T0, _get(b""))[0] == []
    with pytest.raises(ValueError):
        DK.fetch_enlil(T0, _get(b'{"error": "x"}'))


def test_without_the_key_nothing_changes_and_nothing_is_downloaded(patched, tmp_path):  # noqa: F811
    y, d = run(tmp_path, None)
    assert np.array_equal(y, BASE) and "cme" not in d and d["level"] == "cand: blend + regime (mean of 2)"


def test_expert_applied_from_the_archive_runs(patched, tmp_path):  # noqa: F811
    runs = C.parse_enlil(RECS)
    y, d = run(tmp_path, {"cme": RULE}, archive={"frame": None, "enlil": runs})
    ref, info = C.expert(BASE, T0_NS, runs, RULE)
    assert np.array_equal(y, ref) and d["level"] == "cand: blend + regime (mean of 2) + cme" and not d["errors"]
    assert [a["id"] for a in d["cme"]["arrivals"]] == ["WSA-ENLIL/1/1"]            # runs 2 and 3: not published at t0
    amp = 82.5 * 1500.0 ** 0.264
    assert np.isclose(y[29], BASE[29] + 0.5 * (amp - BASE[29])) and (y >= BASE).all() and y[0] == BASE[0]


def test_live_download_gives_the_same_forecast_as_the_archive(patched, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(F.ACE, "live_frame", lambda *a, **k: (F.ACE.archive_frame(), {}))
    log = []
    y, d = run(tmp_path / "live", {"cme": RULE, "rtsw": None}, source="live", get=_get(json.dumps(RECS).encode(), log))
    ya, _ = run(tmp_path / "arch", {"cme": RULE}, archive={"frame": None, "enlil": C.parse_enlil(RECS)})
    assert np.array_equal(y, ya) and log == [DK.url_for(T0)] and d["cme"]["n_records"] == 3 and d["cme"]["bytes"] > 0


@pytest.mark.parametrize("payload", [RuntimeError("timeout"), b"<html>503</html>", b'{"error": "down"}'])
def test_any_donki_failure_leaves_the_forecast_untouched(patched, tmp_path, monkeypatch, payload):  # noqa: F811
    monkeypatch.setattr(F.ACE, "live_frame", lambda *a, **k: (F.ACE.archive_frame(), {}))
    y, d = run(tmp_path, {"cme": RULE, "rtsw": None}, source="live", get=_get(payload))
    assert np.array_equal(y, BASE) and d["level"] == "cand: blend + regime (mean of 2)" and "cme" not in d
    assert [e["step"] for e in d["errors"]] == ["cme"]


def test_empty_answer_is_the_forecast_without_arrivals(patched, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(F.ACE, "live_frame", lambda *a, **k: (F.ACE.archive_frame(), {}))
    y, d = run(tmp_path, {"cme": RULE, "rtsw": None}, source="live", get=_get(b"[]"))
    assert np.array_equal(y, BASE) and d["level"].endswith("+ cme") and d["cme"]["arrivals"] == [] and not d["errors"]


def test_archive_without_runs_is_an_error_not_a_silent_skip(patched, tmp_path):  # noqa: F811
    y, d = run(tmp_path, {"cme": RULE})
    assert np.array_equal(y, BASE) and [e["step"] for e in d["errors"]] == ["cme"]


def test_export_reads_the_decision_file(tmp_path):
    spec = importlib.util.spec_from_file_location("export_bundle", ROOT / "scripts" / "live" / "export_bundle.py")
    EB = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(EB)
    f = tmp_path / "l1.json"
    f.write_text(json.dumps({"passed": True, "cme": {"sigma": 12.0, "a": 82.5, "b": 0.264, "const": None, "gb_weight": 0.0,
                                                     "lambda": [0.25, 0.5, 0.25], "margin_h": 6.0}}))
    got = EB.read_cme(f)
    assert got == {"sigma": 12.0, "gb_weight": 0.0, "margin_h": 6.0, "lambda": [0.25, 0.5, 0.25], "systems": ["cand"],
                   "window_d": 10.0, "a": 82.5, "b": 0.264}
    f.write_text(json.dumps({"passed": False}))
    with pytest.raises(SystemExit):
        EB.read_cme(f)
