"""Directory layout of a trained-models run:
$SWP_RESULTS/trained/<source>/<run_name>/
    dataset/        features + targets (.npy) — scripts/trained/build_dataset.py
    models/<m>/     fitted models + training logs
    predictions/<m>/shard_XXX.parquet  wide: t0, split, p1..p72
    metrics/        csv tables — scripts/trained/evaluate.py
"""
from pathlib import Path

import yaml

from .paths import RESULTS


def load_cfg(path):
    return yaml.safe_load(open(path))


def run_dir(cfg):
    return RESULTS / "trained" / cfg["data"]["source"] / cfg["run_name"]


def sub(cfg, *parts):
    p = run_dir(cfg).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
