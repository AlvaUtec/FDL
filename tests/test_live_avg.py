"""8 Nov: a system with "members" (A + B average) forecasts the mean of its members' blend + regime."""
import numpy as np
import pandas as pd
import pytest

from swp.live import blend as BL
from swp.live import forecast as F

H = 72
T0 = "2026-11-08T00:00:00Z"
A = {"ensemble": "ensA", "image_ridge": "img", "regime": "img", "w_ensemble": [0.85, 0.6, 0.55], "lambda": [0.75, 1, 1]}
B = {"ensemble": "ensB", "image_ridge": "img", "regime": "img", "w_ensemble": [0.9, 0.65, 0.55], "lambda": [0.5, 1, 1]}
ENS = {"ensA": np.linspace(400, 470, H), "ensB": np.linspace(420, 520, H)}
RB, P, E = np.full(H, 380.0), np.full(H, 0.3), np.full(H, 600.0)


def fake_bundle(cand):
    b = F.Bundle.__new__(F.Bundle)
    b.cand = {"systems": {"cand": cand}, "default_system": "cand", "rules": {"bands": [[1, 24], [25, 48], [49, 72]]}}
    b.rules, b.systems = b.cand["rules"], b.cand["systems"]
    b.cfg = lambda run: {"dataset": {"availability_lag_h": 1}}
    return b


def one(m, ens):
    bl = BL.blend(ens[None, :], RB[None, :], BL.per_lead(m["w_ensemble"], H))
    return BL.regime(bl, P[None, :], E[None, :], BL.per_lead(m["lambda"], H))[0]


@pytest.fixture
def patched(monkeypatch):
    idx = pd.date_range("2026-10-01", "2026-11-07 23:00", freq="h", tz="UTC")
    frame = pd.DataFrame({"V": np.full(len(idx), 450.0, np.float32)}, index=idx)
    monkeypatch.setattr(F.ACE, "archive_frame", lambda *a, **k: frame)
    monkeypatch.setattr(F.ACE, "summary", lambda *a, **k: {})
    monkeypatch.setattr(F.ACE, "gap_hours", lambda *a, **k: 0)
    calls = {"img": 0, "fail": set()}

    def ensemble(bundle, run, frame, t0, diag):
        if run in calls["fail"]:
            raise RuntimeError("boom")
        diag["ensemble_members"] = {"ok": ["ridge"], "errors": {}}
        return ENS[run].copy(), None

    def image_part(bundle, sysd, frame, t0, diag, table_fn, extra_tables=None):
        calls["img"] += 1
        return RB.copy(), P.copy(), E.copy()
    monkeypatch.setattr(F, "ensemble", ensemble)
    monkeypatch.setattr(F, "image_part", image_part)
    return calls


def test_average_of_two_members(patched, tmp_path):
    y, d = F.forecast(T0, fake_bundle({**A, "members": [A, B]}), tmp_path, source="archive", archive={"frame": None})
    assert np.allclose(y, (one(A, ENS["ensA"]) + one(B, ENS["ensB"])) / 2)
    assert d["level"] == "cand: blend + regime (mean of 2)" and patched["img"] == 1   # shared image Ridge: once
    assert set(d["ensemble_members"]) == {"ensA", "ensB"}


def test_single_system_unchanged(patched, tmp_path):
    y, d = F.forecast(T0, fake_bundle(A), tmp_path, source="archive", archive={"frame": None})
    assert np.allclose(y, one(A, ENS["ensA"])) and d["level"] == "cand: blend + regime"
    assert d["ensemble_members"] == {"ok": ["ridge"], "errors": {}}


def test_failed_member_is_left_out(patched, tmp_path):
    patched["fail"].add("ensB")
    y, d = F.forecast(T0, fake_bundle({**A, "members": [A, B]}), tmp_path, source="archive", archive={"frame": None})
    assert np.allclose(y, one(A, ENS["ensA"])) and d["level"] == "cand: blend + regime (mean of 1)"
    assert any("ensemble ensB" in e["step"] for e in d["errors"])
