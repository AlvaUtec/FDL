#!/usr/bin/env python3
"""Stage 0 (CPU): build the supervised dataset (features + targets + splits) once."""
import json

import numpy as np
from _common import D, Timer, load_cfg, parser, sub

from swp.data.frame import load_frame
from swp.models.common import TimseWeight

a = parser(__doc__).parse_args()
cfg = load_cfg(a.config)
with Timer("load frame"):
    frame = load_frame(cfg["data"])
print(frame.index[0], "->", frame.index[-1], "| missing:", frame.isna().mean().round(3).to_dict())
with Timer("build features"):
    ds, meta = D.build(frame, cfg)
out = sub(cfg, "dataset")
D.save(ds, meta, out)
tr = ds["split"] == 0
twc = cfg.get("timse_weight", {})                 # default = legacy weights of runs v1-v3
wfn = TimseWeight().fit(ds["Y"][tr], t0=ds["t0"][tr], thresholds=twc.get("thresholds", "all"),
                        block_days=twc.get("block_days"), issue_hours_utc=twc.get("issue_hours_utc"))
print("TIMSE weight:", wfn.info)
json.dump(wfn.to_dict(), open(out / "timse_weight.json", "w"))
counts = {k: int((ds["split"] == c).sum()) for k, c in D.SPLIT_CODES.items()}
print("samples:", len(ds["t0"]), "| features:", ds["X_tab"].shape[1], "| splits:", counts)
json.dump({"n_samples": len(ds["t0"]), "n_features": int(ds["X_tab"].shape[1]), "splits": counts},
          open(out / "summary.json", "w"), indent=1)
print("saved ->", out)
