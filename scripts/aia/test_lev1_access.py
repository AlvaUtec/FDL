#!/usr/bin/env python3
"""Exp X2 / km - can we get full-frame 4096^2 level-1 AIA images (what the PSF deconvolution needs)?

For 193 and 211 A it times a JSOC export of one image from
  archive  aia.lev1_euv_12s   (training: 2010 -> about a week ago)
  NRT      aia.lev1_nrt2      (live: last days)
and reports the file size. JSOC exports need an e-mail registered at
http://jsoc.stanford.edu/ajax/register_email.html (one time).

    pip install drms
    python scripts/aia/test_lev1_access.py --email you@mit.edu
"""
import argparse
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


def try_export(client, query, dest):
    t = time.time()
    try:
        r = client.export(query, method="url", protocol="fits")
        r.wait(sleep=5, timeout=900)
        if not r.has_succeeded():
            return f"FAILED status={r.status} ({time.time() - t:.0f} s)"
        t_ready = time.time() - t
        files = r.download(str(dest))
        size = sum(Path(p).stat().st_size for p in files.download) / 1e6
        return f"ok: export {t_ready:.0f} s, download {time.time() - t - t_ready:.0f} s, {len(files)} file(s), {size:.1f} MB"
    except Exception as e:  # noqa: BLE001
        return f"ERROR {type(e).__name__}: {str(e)[:200]} ({time.time() - t:.0f} s)"


def main():
    import drms
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--email", required=True)
    a = ap.parse_args()
    c = drms.Client(email=a.email)
    now = datetime.now(timezone.utc)
    nrt_t = (now - timedelta(hours=3)).strftime("%Y.%m.%d_%H:%M:%S")
    tests = []
    for w in (193, 211):
        tests.append((f"archive {w}", f"aia.lev1_euv_12s[2016.03.01_11:40:00/1m][{w}]{{image}}"))
        tests.append((f"NRT {w}", f"aia.lev1_nrt2[{nrt_t}/1m][{w}]{{image}}"))
    with tempfile.TemporaryDirectory() as d:
        for name, q in tests:
            print(f"{name:12s} {q}", flush=True)
            print(f"{'':12s} -> {try_export(c, q, d)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
