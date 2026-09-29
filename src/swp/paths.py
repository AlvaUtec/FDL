"""Central place for filesystem locations.

Set SWP_DATA / SWP_RESULTS in your shell (e.g. ~/.bashrc on Engaging):
    export SWP_DATA=$HOME/orcd/pool/fdl/data
    export SWP_RESULTS=$HOME/orcd/pool/fdl/results
Defaults fall back to <repo>/data and <repo>/results.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("SWP_DATA", REPO / "data")).expanduser()
RESULTS = Path(os.environ.get("SWP_RESULTS", REPO / "results")).expanduser()
