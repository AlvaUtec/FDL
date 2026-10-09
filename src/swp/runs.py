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
    """Read a run config. An optional `models_file:` (path relative to the repo root, i.e. the
    parent of configs/) is merged into `models`, key by key, so tuned hyperparameters written by
    scripts/trained/hpo_summary.py can be shared by several runs."""
    path = Path(path)
    cfg = yaml.safe_load(open(path))
    mf = cfg.get("models_file")
    if mf:
        f = Path(mf)
        if not f.is_absolute():
            f = path.resolve().parent.parent / f
        if not f.exists():
            raise FileNotFoundError(f"models_file not found: {f} (run the HPO summary first)")
        tuned = yaml.safe_load(open(f)).get("models", {})
        for m, params in tuned.items():
            cfg.setdefault("models", {}).setdefault(m, {}).update(params)
    return cfg


def run_dir(cfg):
    return RESULTS / "trained" / cfg["data"]["source"] / cfg["run_name"]


def sub(cfg, *parts):
    p = run_dir(cfg).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
