#!/usr/bin/env python3
"""Download the AIA degradation correction table (calibration version 10, the one aiapy uses) once.

    python scripts/aia/get_correction_table.py            # -> $SWP_DATA/aia_correction/<table>
    python scripts/aia/get_correction_table.py --check    # also compare our port with aiapy, if installed

The table is static (its last epoch runs to 2030) and is shipped with the container, so the live run
needs no extra domain. Source mirrors and SHA-256 are the ones pinned by aiapy (src/swp/aia/degradation.py).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.aia import degradation as D  # noqa: E402
from swp.paths import DATA  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", type=Path, default=DATA / "aia_correction")
ap.add_argument("--check", action="store_true")
a = ap.parse_args()
path = D.fetch_table(a.out)
print("table ->", path)
dates = ["2010-06-01", "2014-01-01", "2018-01-01", "2022-01-01", "2026-10-19"]
print(f"{'date':12s} " + " ".join(f"{w:>8d}" for w in (171, 193, 211)))
for d in dates:
    print(f"{d:12s} " + " ".join(f"{D.factor(w, d, path):8.4f}" for w in (171, 193, 211)))
if a.check:
    try:
        import astropy.units as u
        from aiapy.calibrate import degradation
        from aiapy.calibrate.utils import get_correction_table
        from astropy.time import Time
    except Exception as e:  # noqa: BLE001
        sys.exit(f"aiapy not importable ({e}); pip install aiapy to run the check")
    tab = get_correction_table(path)
    worst = 0.0
    for d in dates:
        for w in (94, 131, 171, 193, 211, 304, 335):
            ref = float(degradation(w * u.angstrom, Time(d), correction_table=tab).value[0])
            ours = D.factor(w, d, path)
            worst = max(worst, abs(ours / ref - 1))
    print(f"max relative difference vs aiapy: {worst:.2e}")
