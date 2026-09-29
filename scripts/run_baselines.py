#!/usr/bin/env python3
"""Backtest all baselines and save metrics + forecasts to $SWP_RESULTS/baselines/<source>/.

    python scripts/run_baselines.py --config configs/baselines.yaml [--source ace_rtsw]
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swp.data import load_l2_hourly, load_rtsw  # noqa: E402
from swp.eval import Backtest, mae, rmse, timse  # noqa: E402
from swp.models import Naive, PersistenceBlend, Recurrence27, TrailingMean  # noqa: E402
from swp.paths import DATA, RESULTS  # noqa: E402


def load_speed(cfg, source):
    d = cfg["data"]
    if source == "ace_l2_hourly":
        return load_l2_hourly(DATA / d["l2_hourly_file"])["Vp"]
    if source == "ace_rtsw":
        return load_rtsw(DATA / d["rtsw_dir"], products=("swepam",))["Vp"]
    raise ValueError(source)


def run(cfg, source):
    b = cfg["backtest"]
    bt = Backtest(load_speed(cfg, source), horizon_h=b["horizon_h"],
                  issue_hours_utc=tuple(b["issue_hours_utc"]),
                  availability_lag_h=b["availability_lag_h"],
                  start=b.get("start"), end=b.get("end"))
    bt.run("naive", Naive(max_age_h=b["max_age_h"]))
    bt.run("recurrence27", Recurrence27())
    bt.run("trailing27_mean", TrailingMean())
    blend = bt.fit(PersistenceBlend(), end=cfg["split"]["fit_end"])
    bt.run("blend", blend)
    return bt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baselines.yaml")
    ap.add_argument("--source", default=None)
    ap.add_argument("--save-forecasts", action="store_true", help="also write long parquet per model")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    source = a.source or cfg["data"]["source"]
    bt = run(cfg, source)
    out = RESULTS / "baselines" / source
    out.mkdir(parents=True, exist_ok=True)
    ev = cfg["split"]["eval_start"]
    bt.scores().to_csv(out / "scores_all.csv")
    bt.scores(start=ev).to_csv(out / "scores_eval.csv")
    for name, f in {"rmse": rmse, "mae": mae, "timse": timse}.items():
        bt.by_horizon(f).to_csv(out / f"by_horizon_{name}.csv")              # all issue times
        bt.by_horizon(f, start=ev).to_csv(out / f"by_horizon_{name}_eval.csv")  # eval window only
        bt.by_year(f).to_csv(out / f"by_year_{name}.csv")
    if a.save_forecasts:
        for m in bt.preds:
            bt.to_frame(m).to_parquet(out / f"forecasts_{m}.parquet")
    json.dump({"source": source, "n_issues": len(bt.t0), "first_t0": bt.t0[0], "last_t0": bt.t0[-1],
               "eval_start": ev, "config": cfg}, open(out / "meta.json", "w"),
              indent=2, default=str)
    print(bt.scores(start=ev).round(2).to_string())
    print("saved ->", out)


if __name__ == "__main__":
    main()
