"""10 Nov: the SWPC JSON fallback for ACE (swp.live.ace) on a real t0, three ways: normal, the current
monthly file failing, sohoftp completely down. Prints the level, the gap and the change vs normal.

    python scripts/live/ace_fallback_check.py --t0 20261110T180000Z --bundle $SWP_RESULTS/bundle/candidate_v5avg_r26
"""
import argparse
import tempfile

import numpy as np

from swp.live import ace as ACE
from swp.live import forecast as F

ap = argparse.ArgumentParser()
ap.add_argument("--t0", required=True)
ap.add_argument("--bundle", required=True)
a = ap.parse_args()
t0 = a.t0


def cur_fail(u):
    if "sohoftp" in u and f"{t0[:6]}_ace_" in u:
        raise RuntimeError("simulated: current monthly file unavailable")
    return F.default_get(u)


def down(u):
    if "sohoftp" in u:
        raise RuntimeError("simulated: sohoftp down")
    return F.default_get(u)


bundle = F.Bundle(a.bundle)
ref = None
for name, get in (("normal", None), ("mes_actual_falla", cur_fail), ("sohoftp_caido", down)):
    y, d = F.forecast(t0, bundle, tempfile.mkdtemp(), get=get, rules_override={"rtsw": None})
    ref = y if ref is None else ref
    js = [(j["product"], j.get("rows_public")) for j in d.get("ace", {}).get("swpc_json", [])]
    print(f"[{name}] level={d['level']} gap_h={d['gap_h']} errors={len(d['errors'])} "
          f"{[e['step'] for e in d['errors']]} img={d.get('images', {}).get('used')} json={js} "
          f"s={d['seconds']} | leads 1/24/72 = {y[0]:.2f} / {y[23]:.2f} / {y[71]:.2f} "
          f"| max|dif| vs normal = {np.abs(y - ref).max():.4f}")
