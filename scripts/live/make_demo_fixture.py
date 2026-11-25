#!/usr/bin/env python3
"""M1 (25 Nov): tests/data/scoring_demo.npz from the starter kit's scoring_demo (the scorer's own code builds the
observation grid and the persistence-filled prediction matrices; nothing of ours touches the numbers).

    python scripts/live/make_demo_fixture.py <path to benchlab-starter-kit/scoring_demo>
"""
import json
import sys
from pathlib import Path

import numpy as np

demo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(demo))
from swp_scoring.core.evaluate import build_grid, observation_window  # noqa: E402
from swp_scoring.core.grid import parse_forecast, prediction_matrix  # noqa: E402
from swp_scoring.core.types import load_competition_contract, parse_cycle_ts, parse_valid_time  # noqa: E402

sys.argv = ["score.py"]
import score as SC  # noqa: E402

c = load_competition_contract()
win = json.loads((demo / "data" / "window.json").read_text())
start, end = parse_valid_time(win["start"]), parse_valid_time(win["end"])
obs = SC.load_observations(*observation_window(start, end, c), demo / "data" / "ace", c)
grid = build_grid(obs, start, end, c)
exp = json.loads((demo / "expected_report.json").read_text())["scores"]
out = {"obs": grid.obs, "t0": np.array([t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in grid.cycles])}
for name in ("persistence", "climatology", "recurrence_27d"):
    doc = json.loads((demo / "data" / "forecasts" / f"{name}.json").read_text())
    f = {parse_cycle_ts(k): parse_forecast(v, c) for k, v in doc["forecasts"].items()}
    out[name] = prediction_matrix(grid.cycles, f, grid.persistence, c.horizon_hours)
    e = exp[name]
    out[f"{name}_expected"] = np.array([e["s_final"], e["mean_rmse"], e["mean_trmse"]])
    out[f"{name}_s_curve"] = np.array([np.nan if x is None else x for x in e["s_curve"]], float)
dst = Path(__file__).resolve().parents[2] / "tests" / "data" / "scoring_demo.npz"
dst.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(dst, **out)
print(dst, grid.obs.shape, int(np.isfinite(grid.obs).sum()), "valid pairs")
