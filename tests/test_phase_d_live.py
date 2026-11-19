"""Phase D (18 Nov night, claude/fase_d_fdl.md), D1 and the live part of D3: stacking and the output map in the live
code (both off unless the bundle carries their key) and the bundle export for them."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swp.live import blend as BL
from swp.live import forecast as F

ROOT = Path(__file__).resolve().parents[1]
H = 72
T0 = "2026-11-08T00:00:00Z"
WA = [[0, 0.8, 0, 0.2], [0, 0.2, 0.4, 0.4], [0, 0.2, 0.3, 0.5]]          # the weights chosen by phase_c_extra.py
WB = [[0, 0.6, 0.3, 0.1], [0, 0.1, 0.5, 0.4], [0, 0.2, 0.3, 0.5]]
A = {"ensemble": "ensA", "image_ridge": "img", "regime": "img", "w_ensemble": [0.8, 0.55, 0.5], "lambda": [0.75, 1, 1]}
B = {"ensemble": "ensB", "image_ridge": "img", "regime": "img", "w_ensemble": [0.85, 0.6, 0.5], "lambda": [0.75, 1, 1]}
SA = {**A, "stack": {"weights": WA, "lambda": [0.5, 1, 1]}}
SB = {**B, "stack": {"weights": WB, "lambda": [0.75, 1, 1]}}
FAM = {"ensA": {"ridge": np.linspace(400, 470, H), "xgb": np.linspace(410, 500, H), "nn": np.linspace(395, 455, H)},
       "ensB": {"ridge": np.linspace(420, 520, H), "xgb": np.linspace(430, 480, H), "nn": np.linspace(415, 540, H)}}
RB, P, E = np.linspace(380, 430, H), np.full(H, 0.3), np.full(H, 600.0)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "live" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _slice(script, start, end, pre="import numpy as np\nimport pandas as pd\nfrom swp.live import blend as BL\nH = 72\n"):
    """Functions of a script that cannot be imported here (it needs the stored predictions), by source."""
    src = (ROOT / "scripts" / "live" / script).read_text()
    ns = {}
    exec(pre + src[src.index(start):src.index(end)], ns)
    return ns


EB = _load("export_bundle")


# ---------------------------------------------------------------- blend.stack_members
def test_stack_members_is_the_offline_stack_of_phase_c_extra():
    rng = np.random.default_rng(0)
    comps = [rng.normal(450, 60, (50, H)) for _ in range(4)]
    px = _slice("phase_c_extra.py", "def stack_blend", "def live_rule")
    got = BL.stack_members(dict(zip(BL.FAMILIES, comps)), WB)
    assert np.array_equal(got, px["stack_blend"](comps, WB))
    one = BL.stack_members({f: c[3] for f, c in zip(BL.FAMILIES, comps)}, WB)        # (H,) rows as the live code
    assert one.shape == (H,) and np.array_equal(one, got[3])


def test_stack_members_missing_family():
    fam = {**FAM["ensA"], "image": RB}
    no_ridge = {k: v for k, v in fam.items() if k != "ridge"}                        # weight 0 in every band: not needed
    assert np.array_equal(BL.stack_members(no_ridge, WA), BL.stack_members(fam, WA))
    assert np.array_equal(BL.stack_members({**fam, "ridge": None}, WA), BL.stack_members(fam, WA))
    assert BL.stack_members({k: v for k, v in fam.items() if k != "nn"}, WA) is None     # weight 0.4 at 25-48 h
    assert BL.stack_members({k: v for k, v in fam.items() if k != "image"}, WA) is None
    assert BL.stack_members({}, WA) is None
    with pytest.raises(ValueError):
        BL.stack_members(fam, WA[:2])


def test_stack_with_the_blend_weights_is_the_blend():
    w = [0.8, 0.55, 0.5]
    Wst = [[x / 3, x / 3, x / 3, 1 - x] for x in w]
    fam = FAM["ensA"]
    ens = np.mean([fam["ridge"], fam["xgb"], fam["nn"]], axis=0)
    ref = BL.blend(ens[None, :], RB[None, :], BL.per_lead(w, H))[0]
    assert np.allclose(BL.stack_members({**fam, "image": RB}, Wst), ref, atol=1e-9)


# ---------------------------------------------------------------- blend.qmap
Q = {"x": [[400.0, 500.0, 600.0]] * 3, "y": [[380.0, 500.0, 680.0], [400.0, 500.0, 600.0], [390.0, 520.0, 700.0]]}


def test_qmap_identity_monotone_and_continuous():
    y = np.linspace(250, 900, H)
    assert BL.qmap(y, None) is y and BL.qmap(y, {}) is y
    ident = {"x": [[400.0, 500.0, 600.0]] * 3, "y": [[400.0, 500.0, 600.0]] * 3}
    assert np.allclose(BL.qmap(y, ident), y)
    grid = np.repeat(np.linspace(200, 1000, 1601)[:, None], H, axis=1)              # every band sees the whole range
    g = BL.qmap(grid, Q)
    assert g.shape == grid.shape and (np.diff(g, axis=0) >= -1e-9).all()             # never decreasing
    assert np.abs(np.diff(g, axis=0)).max() < 1.0                                    # no jump (step 0.5 km/s, slope <= 1.8)
    assert np.allclose(g[:, 30], grid[:, 30])                                        # band 2 has identity nodes
    lead0 = dict(zip(grid[:, 0], g[:, 0]))
    assert lead0[400.0] == 380.0 and lead0[600.0] == 680.0 and np.isclose(lead0[450.0], 440.0)
    assert np.isclose(lead0[300.0], 280.0) and np.isclose(lead0[900.0], 980.0)       # slope 1 outside the nodes
    assert np.allclose(BL.qmap(grid[700], Q), g[700])                                # (H,) like (N, H)


# ---------------------------------------------------------------- forecast with "stack" / rules["qmap"]
def fake_bundle(cand, rules=None):
    b = F.Bundle.__new__(F.Bundle)
    b.cand = {"systems": {"cand": cand}, "default_system": "cand",
              "rules": {"bands": [[1, 24], [25, 48], [49, 72]], **(rules or {})}}
    b.rules, b.systems = b.cand["rules"], b.cand["systems"]
    b.cfg = lambda run: {"dataset": {"availability_lag_h": 1}}
    return b


def blend_member(m, fam=None):
    fam = fam or FAM[m["ensemble"]]
    ens = np.mean(list(fam.values()), axis=0)
    bl = BL.blend(ens[None, :], RB[None, :], BL.per_lead(m["w_ensemble"], H))
    return BL.regime(bl, P[None, :], E[None, :], BL.per_lead(m["lambda"], H))[0]


def stack_member(m):
    st = BL.stack_members({**FAM[m["ensemble"]], "image": RB}, m["stack"]["weights"])
    return BL.regime(st[None, :], P[None, :], E[None, :], BL.per_lead(m["stack"]["lambda"], H))[0]


@pytest.fixture
def patched(monkeypatch):
    idx = pd.date_range("2026-10-01", "2026-11-07 23:00", freq="h", tz="UTC")
    frame = pd.DataFrame({"V": np.full(len(idx), 450.0, np.float32)}, index=idx)
    monkeypatch.setattr(F.ACE, "archive_frame", lambda *a, **k: frame)
    monkeypatch.setattr(F.ACE, "summary", lambda *a, **k: {})
    monkeypatch.setattr(F.ACE, "gap_hours", lambda *a, **k: 0)
    state = {"drop": {}, "fams_calls": 0}

    def ensemble(bundle, run, frame, t0, diag, fams=None):
        ok = {k: v.copy() for k, v in FAM[run].items() if k not in state["drop"].get(run, ())}
        diag["ensemble_members"] = {"ok": list(ok), "errors": {}}
        if fams is not None:
            state["fams_calls"] += 1
            fams.update(ok)
        return np.mean(list(ok.values()), axis=0), None

    monkeypatch.setattr(F, "ensemble", ensemble)
    monkeypatch.setattr(F, "image_part", lambda *a, **k: (RB.copy(), P.copy(), E.copy()))
    return state


def run(cand, tmp_path, rules=None):
    return F.forecast(T0, fake_bundle(cand, rules), tmp_path, source="archive", archive={"frame": None})


def test_without_the_keys_the_forecast_is_the_old_one(patched, tmp_path):
    y, d = run({**A, "members": [A, B]}, tmp_path)
    assert np.array_equal(y, (blend_member(A) + blend_member(B)) / 2)
    assert d["level"] == "cand: blend + regime (mean of 2)" and "stack" not in d and patched["fams_calls"] == 0


def test_stacked_members(patched, tmp_path):
    y, d = run({**A, "members": [SA, SB]}, tmp_path)
    assert np.allclose(y, (stack_member(SA) + stack_member(SB)) / 2, atol=1e-9)
    assert not np.allclose(y, (blend_member(A) + blend_member(B)) / 2, atol=0.5)     # and it is not the blend
    assert d["level"] == "cand: stack + regime (mean of 2)"
    assert d["stack"] == {"members_stacked": 2, "members_used": 2} and not d["errors"]


def test_missing_family_with_weight_falls_back_to_the_blend_of_that_member(patched, tmp_path):
    patched["drop"]["ensA"] = ("nn",)                                                # A needs the net at 25-72 h
    y, d = run({**A, "members": [SA, SB]}, tmp_path)
    fam = {k: v for k, v in FAM["ensA"].items() if k != "nn"}
    assert np.allclose(y, (blend_member(A, fam) + stack_member(SB)) / 2, atol=1e-9)  # A: its ordinary blend and lambda
    assert d["level"] == "cand: stack/blend + regime (mean of 2)" and d["stack"]["members_stacked"] == 1


def test_missing_family_without_weight_keeps_the_stack(patched, tmp_path):
    patched["drop"]["ensA"] = ("ridge",)                                             # the in-situ Ridge has weight 0
    y, d = run({**A, "members": [SA, SB]}, tmp_path)
    assert np.allclose(y, (stack_member(SA) + stack_member(SB)) / 2, atol=1e-9)
    assert d["level"] == "cand: stack + regime (mean of 2)"


def test_bad_stack_weights_never_cost_the_forecast(patched, tmp_path):
    bad = {**A, "stack": {"weights": WA[:2], "lambda": [0.5, 1, 1]}}
    y, d = run({**A, "members": [bad, SB]}, tmp_path)
    assert np.allclose(y, (blend_member(A) + stack_member(SB)) / 2, atol=1e-9)
    assert any(e["step"] == "stack ensA" for e in d["errors"]) and d["level"].startswith("cand: stack/blend + regime")


def test_qmap_rule_is_applied_last_and_only_if_present(patched, tmp_path):
    y0, d0 = run({**A, "members": [A, B]}, tmp_path)
    y1, d1 = run({**A, "members": [A, B]}, tmp_path, {"qmap": Q})
    assert np.allclose(y1, BL.qmap(y0, Q)) and not np.allclose(y1, y0)
    assert d1["level"] == d0["level"] + " + qmap"
    y2, d2 = run({**A, "members": [SA, SB]}, tmp_path, {"qmap": Q})
    assert np.allclose(y2, BL.qmap((stack_member(SA) + stack_member(SB)) / 2, Q), atol=1e-9)
    assert d2["level"] == "cand: stack + regime (mean of 2) + qmap"


def test_ensemble_fills_the_families(monkeypatch):
    class M:
        def __init__(self, v):
            self.v = v

        def predict(self, X, base, *a):
            return np.full((1, H), self.v)
    b = F.Bundle.__new__(F.Bundle)
    b.cfg = lambda run: {}
    b.names = lambda run: ["f"]
    b.models = lambda run, fams: {"ridge": M(400.0), "xgb": M(np.nan), "nn": M(460.0)}
    monkeypatch.setattr(F, "features_at", lambda *a, **k: {"names": ["f"], "X": None, "base": None, "channels": None})
    monkeypatch.setattr(F, "frame_for_run", lambda frame, cfg: frame)
    fams, d = {}, {}
    y, _ = F.ensemble(b, "r", None, None, d, fams)
    assert set(fams) == {"ridge", "nn"} and np.allclose(y, 430.0) and d["ensemble_members"]["errors"] == {"xgb": "non-finite"}
    y2, _ = F.ensemble(b, "r", None, None, {})                                       # the old call: same mean
    assert np.array_equal(y, y2)


# ---------------------------------------------------------------- export_bundle: --stack / --qmap
def _W(ens, img):
    return {"ensemble": ens, "image_ridge": img, "regime": img, "w_ensemble": [0.8, 0.55, 0.5], "lambda": [0.75, 1.0, 1.0]}


def _systems(set_name):
    W = {"cand_s8_mix": _W("v4h_s8_mix", "x3h_kmunet_s8_mix"), "lag7_s8_mix": _W("v4h_lag7_s8_mix", "x3h_kmunet_lag7_s8_mix")}
    W2 = {"cand_s8_mix": _W("v4oh_s8_mix", "x3h_kmunet_s8_mix"), "lag7_s8": _W("v4h_lag7_s8", "x3h_kmunet_lag7_s8")}
    return EB.build_systems(set_name, False, W, W2)


CHOICES = [{"weights_ridge_xgb_nn_image": WA, "lambda": [0.75, 1.0, 1.0]},
           {"weights_ridge_xgb_nn_image": WB, "lambda": [0.75, 1.0, 1.0]}]


def test_stack_set_is_the_lag7_set_plus_the_stack_key():
    base, st = _systems("s8avg_r26_mix_lag7"), _systems("s8avg_r26_mix_lag7_stack")
    assert st == base and EB.SETS["s8avg_r26_mix_lag7_stack"]["stack"] is True
    assert "stack" not in EB.SETS["s8avg_r26_mix_lag7"]
    out = EB.add_stack(st, CHOICES)
    ms = out["cand"]["members"]
    assert [m["ensemble"] for m in ms] == ["v4h_s8_mix", "v4oh_s8_mix"]
    assert ms[0]["stack"]["weights"] == [[float(x) for x in r] for r in WA] and ms[1]["stack"]["weights"][0] == [0.0, 0.6, 0.3, 0.1]
    assert ms[0]["stack"]["lambda"] == [0.75, 1.0, 1.0] and ms[0]["stack"]["families"] == list(BL.FAMILIES)
    for m, b in zip(ms, base["cand"]["members"]):                                    # the fallback fields are untouched
        assert {k: v for k, v in m.items() if k != "stack"} == b
    assert "stack" not in out["lag7"] and out["lag7"] == base["lag7"]
    json.dumps(out)                                                                  # plain JSON types


def test_add_stack_rejects_what_it_cannot_trust():
    with pytest.raises(SystemExit):
        EB.add_stack(_systems("s8avg_r26_mix_lag7_stack"), CHOICES[::-1][:1])        # one entry for two members
    bad = [dict(CHOICES[0], weights_ridge_xgb_nn_image=[[0, 0.7, 0, 0.2]] * 3), CHOICES[1]]   # does not sum to 1
    with pytest.raises(SystemExit):
        EB.add_stack(_systems("s8avg_r26_mix_lag7_stack"), bad)
    s = _systems("s8avg_r26_mix_lag7_stack")
    s["cand"]["members"] = s["cand"]["members"][::-1]                                # members not in the order A, B
    with pytest.raises(SystemExit):
        EB.add_stack(s, CHOICES)


def test_read_qmap(tmp_path):
    f = tmp_path / "d.json"
    f.write_text(json.dumps({"pass": True, "qmap": Q}))
    assert EB.read_qmap(f) == Q
    f.write_text(json.dumps({"pass": False}))
    with pytest.raises(SystemExit):
        EB.read_qmap(f)                                                              # D3 did not pass: no key
    f.write_text(json.dumps({"qmap": {"x": [[400.0, 400.0, 600.0]] * 3, "y": Q["y"]}}))
    with pytest.raises(SystemExit):
        EB.read_qmap(f)                                                              # x not strictly increasing


# ---------------------------------------------------------------- the offline map of phase_d_check.py = the live one
def test_offline_nodes_map_is_the_live_qmap():
    nodes = _slice("phase_d_check.py", "def nodes_map", "def row(")["nodes_map"]
    rng = np.random.default_rng(2)
    y = rng.uniform(150, 1100, (200, H))
    y[3, 5] = np.nan
    a, b = nodes(y, Q), BL.qmap(y, Q)
    assert np.array_equal(a, b, equal_nan=True) and np.array_equal(nodes(y[7], Q), BL.qmap(y[7], Q))
