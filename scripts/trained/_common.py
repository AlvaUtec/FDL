"""Helpers shared by the trained-model scripts."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.features import dataset as D  # noqa: E402
from swp.models.common import TimseWeight, weights_for  # noqa: E402
from swp.runs import load_cfg, run_dir, sub  # noqa: E402


def parser(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=str(ROOT / "configs/trained_baselines.yaml"))
    return ap


def load_all(cfg):
    ds, meta = D.load(run_dir(cfg) / "dataset")
    wfn = TimseWeight.from_dict(json.load(open(run_dir(cfg) / "dataset" / "timse_weight.json")))
    return ds, meta, wfn


def split_idx(ds, name):
    return np.flatnonzero(np.asarray(ds["split"]) == D.SPLIT_CODES[name])


class Timer:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        self.t = time.time()
        print(f"[{self.msg}] ...", flush=True)
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t
        print(f"[{self.msg}] done in {self.dt:.1f} s", flush=True)


__all__ = ["parser", "load_all", "split_idx", "Timer", "load_cfg", "run_dir", "sub", "weights_for", "D"]
