"""Phase E (25 Nov): swp.live.cme (what is known at t0 from the WSA-ENLIL runs of DONKI, kernel, per-lead features)."""
import numpy as np

from swp.live import cme as C

H = C.HOUR_NS


def _run(i, done, arrival, cmes=("c1",), speed=800.0, gb=False, minor=False):
    f = lambda t: None if t is None else f"2024-05-{10 + int(t // 24):02d}T{int(t % 24):02d}:00Z"  # noqa: E731
    return {"simulationID": f"WSA-ENLIL/{i}/1", "modelCompletionTime": f(done), "estimatedShockArrivalTime": f(arrival),
            "isEarthGB": gb, "isEarthMinorImpact": minor, "kp_90": 6,
            "cmeInputs": [{"CMEID": c, "speed": speed, "halfAngle": 40.0, "ipsList": [{"x": 1}]} for c in cmes]}


T = C._ns("2024-05-10T00:00Z")


def test_kernel_shape():
    k = C.kernel([-18.1, -18, -9, 0, 12, 24, 36, 48, 49], 18.0)
    assert np.allclose(k, [0, 0, 0.5, 1, 1, 1, 0.5, 0, 0])


def test_publication_rule_and_margin():
    runs = C.parse_enlil([_run(1, 20, 60)])                       # done 20 h after T, arrival 60 h after T
    t0 = T + 24 * H
    assert C.active(t0, runs, margin_h=6.0) == []                 # 20 + 6 > 24: not published yet
    assert len(C.active(t0 + 2 * H, runs, margin_h=6.0)) == 1     # 20 + 6 <= 26
    assert len(C.active(t0, runs, margin_h=0.0)) == 1


def test_newer_run_supersedes_also_when_it_misses_earth():
    recs = [_run(1, 5, 60, ("c1",)), _run(2, 10, 70, ("c1", "c2")), _run(3, 12, None, ("c3",)), _run(4, 14, None, ("c2",))]
    runs = C.parse_enlil(recs)
    t0 = T + 30 * H
    assert [a["id"] for a in C.active(t0, runs, 0.0)] == ["WSA-ENLIL/2/1"]         # newest run of c1 (run 1 is superseded)
    assert [a["id"] for a in C.active(T + 9 * H, runs, 0.0)] == ["WSA-ENLIL/1/1"]
    newer = C.parse_enlil(recs + [_run(5, 16, None, ("c1",))])                      # the newest run of c1 misses Earth
    assert C.active(t0, newer, 0.0) == []


def test_window_of_the_active_arrivals():
    runs = C.parse_enlil([_run(1, 0, 30, ("a",)), _run(2, 1, 170, ("b",)), _run(3, 2, 300, ("c",))])
    t0 = T + 78 * H                                                # arrival of run 1 was 48 h ago: lead 1 is past it
    assert [a["id"] for a in C.active(t0, runs, 0.0)] == ["WSA-ENLIL/2/1"]     # 170 <= 78 + 72 + 24 < 300
    assert [a["id"] for a in C.active(t0 - H, runs, 0.0)][0] == "WSA-ENLIL/1/1"


def test_features_values_and_no_arrival():
    runs = C.parse_enlil([_run(1, 0, 40, speed=1000.0), _run(2, 1, 50, ("d",), speed=500.0, gb=True)])
    t0 = T + 10 * H
    f, act = C.features(t0, runs, margin_h=0.0)
    assert set(f) == set(C.FEATURE_NAMES) and all(v.shape == (72,) for v in f.values()) and len(act) == 2
    lead = 30                                                      # target = T + 40 h: at arrival 1, 10 h before 2
    assert np.isclose(f["k18"][lead - 1], 1.0 + (18 - 10) / 18)
    assert np.isclose(f["kv18"][lead - 1], 1000.0 + 500.0 * 8 / 18) and np.isclose(f["kd18"][lead - 1], 1.0)
    assert f["dt"][lead - 1] == 0.0 and f["dt"][0] == -29.0 and f["n"][0] == 2 and f["vmax"][0] == 1000.0 and f["kp"][0] == 6
    f0, act0 = C.features(T - 500 * H, runs, margin_h=0.0)
    assert act0 == [] and all(np.all(f0[k] == 0) for k in C.FEATURE_NAMES if k != "dt") and np.all(f0["dt"] == 96)


def test_bad_records_never_raise():
    assert C.parse_enlil(None) == [] and C.parse_enlil([{}, {"modelCompletionTime": "x", "cmeInputs": [{}]}, 3]) == []


def test_expert_moves_up_only_and_is_identity_without_arrivals():
    runs = C.parse_enlil([_run(1, 0, 40, speed=1000.0), _run(2, 1, 44, ("d",), speed=600.0, gb=True)])
    rule = {"sigma": 18.0, "a": 30.0, "b": 0.45, "gb_weight": 0.0, "lambda": [0.0, 0.5, 1.0], "margin_h": 0.0}
    t0 = T + 10 * H
    y = np.full(72, 450.0)
    y[40:] = 900.0                                                 # already above the expected CME speed
    out, info = C.expert(y, t0, runs, rule)
    amp = 30.0 * 1000.0 ** 0.45
    assert np.all(out[:24] == y[:24])                              # lambda 0 in the first band
    assert np.isclose(out[29], 450.0 + 0.5 * 1.0 * (amp - 450.0))  # lead 30: at the arrival, band 2; glancing run ignored
    assert np.all(out[40:] == 900.0) and np.all(out >= y) and len(info["arrivals"]) == 2
    same, info0 = C.expert(y, T - 500 * H, runs, rule)
    assert np.array_equal(same, y) and info0["arrivals"] == [] and info0["max_shift_kms"] == 0.0
    both = C.expert(y, t0, runs, {**rule, "gb_weight": 1.0, "lambda": [1, 1, 1]})[0]
    S, A = C.expert_terms(t0, C.active(t0, runs, 0.0), {**rule, "gb_weight": 1.0})
    assert S.max() > 1 and np.all(both <= np.maximum(y, A) + 1e-9)  # overlapping arrivals never overshoot
    const = C.expert(y, t0, runs, {**rule, "const": 520.0, "lambda": [1, 1, 1]})[0]
    assert np.isclose(const[29], 520.0)
