#!/usr/bin/env python3
"""Stage B parity (26 Oct): replay past issue times through the live forecast (swp.live.forecast, archive
source) and compare with the candidate rebuilt from the stored offline predictions.

With --ace-rule train (last ACE row t0 - 1 h, as in training) the live path must reproduce the offline
candidate (differences of ~1e-3 km/s from float rounding). With --ace-rule live (the publication rule, last
row t0 - 2 h, no rtsw fill in the archive) the difference is the cost of the latency, as in X7 ace_hide1.

    python scripts/live/replay.py --bundle $SWP_RESULTS/bundle/candidate_v2 --n 40 --ace-rule train
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from x7_stress import load_preds  # noqa: E402

from swp.data.frame import load_frame  # noqa: E402
from swp.features import aia as AIA  # noqa: E402
from swp.features import dataset as D  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.live.forecast import Bundle, forecast  # noqa: E402
from swp.paths import DATA, RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=str(RESULTS / "bundle" / "candidate_v2"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--ace-rule", default="train", choices=["train", "live"])
    ap.add_argument("--configs", default=str(ROOT / "configs"), help="where trained_<run>.yaml live")
    a = ap.parse_args()
    b = Bundle(a.bundle)
    sysd = b.systems["cand"]
    members = sysd.get("members") or [sysd]            # 8 Nov: the A + B average is the mean of its members
    cfg = lambda run: load_cfg(Path(a.configs) / f"trained_{run}.yaml")  # noqa: E731
    cA, cB = cfg(sysd["ensemble"]), cfg(sysd["image_ridge"])
    ds, meta = D.load(run_dir(cA) / "dataset")
    t_all = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    rows = np.flatnonzero((np.asarray(ds["split"]) == D.SPLIT_CODES[a.split]) &
                          np.isin(t_all.hour, cA["evaluate"]["issue_hours_utc"]))
    t0s = t_all[rows[np.linspace(0, len(rows) - 1, a.n).round().astype(int)]]
    bands = [tuple(x) for x in b.rules["bands"]]
    offs = []
    for m in members:
        mA, mB = cfg(m["ensemble"]), cfg(m["image_ridge"])
        ens = load_preds(mA, "ensemble").reindex(t0s).to_numpy(np.float64)
        rb = load_preds(mB, "ridge").reindex(t0s).to_numpy(np.float64)
        p = load_preds(mB, "regime_p").reindex(t0s).to_numpy(np.float64)
        e = load_preds(mB, "regime_expert").reindex(t0s).to_numpy(np.float64)
        offs.append(BL.regime(BL.blend(ens, rb, BL.per_lead(m["w_ensemble"], 72, bands)), p, e,
                              BL.per_lead(m["lambda"], 72, bands)))
    off = BL.calibrate(np.mean(offs, axis=0), b.rules.get("calib"), 72, bands)   # 18 Nov: rules calib, if any
    print(f"replay of {len(t0s)} {a.split} issue times, ACE rule '{a.ace_rule}', bundle {a.bundle}", flush=True)
    t = time.time()
    archive = {"frame": load_frame(cA["data"]),
               "table": AIA.load_table(DATA / cB["aia"].get("dir", "ch_features"), cB["aia"].get("drop_bad_quality", True)),
               "extra": {e["dir"]: AIA.load_table(DATA / e["dir"], cB["aia"].get("drop_bad_quality", True))
                         for e in cB["aia"].get("extra") or []}}       # 9 Nov: DINO table of the image run
    print(f"archive loaded in {time.time() - t:.0f} s", flush=True)
    out = []
    with tempfile.TemporaryDirectory() as work:
        for i, t0 in enumerate(t0s):
            y, diag = forecast(t0, b, Path(work) / str(i), "archive", archive, a.ace_rule)
            d = y - off[i]
            out.append({"t0": t0, "level": diag.get("level"), "system": diag.get("system"), "gap_h": diag.get("gap_h"),
                        "image_shift_h": diag.get("images", {}).get("shift_h"), "max_abs_diff": float(np.nanmax(np.abs(d))),
                        "mean_diff": float(np.nanmean(d)), "seconds": diag.get("seconds"),
                        "errors": json.dumps(diag.get("errors"))[:300]})
    df = pd.DataFrame(out)
    pd.set_option("display.width", 220)
    print(df.drop(columns=["errors"]).round({"max_abs_diff": 4, "mean_diff": 4}).to_string(index=False))
    errs = df[df.errors != "[]"]
    if len(errs):
        print("\nerrors:")
        print(errs[["t0", "errors"]].to_string(index=False))
    print(f"\nmax |live - offline| over all t0 and leads: {df.max_abs_diff.max():.4g} km/s; "
          f"median per-t0 max {df.max_abs_diff.median():.4g}; levels {df.level.value_counts().to_dict()}; "
          f"mean {df.seconds.mean():.1f} s per forecast")
    f = RESULTS / "x7" / f"replay_{a.split}_{a.ace_rule}_{Path(a.bundle).name}.csv"   # one file per bundle
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    print("->", f)


if __name__ == "__main__":
    main()
