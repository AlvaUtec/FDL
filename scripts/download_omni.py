#!/usr/bin/env python3
"""Download NASA SPDF OMNI2 hourly files and write one parquet (Exp X10: in-situ history before ACE).

    python scripts/download_omni.py                       # 1963 -> this year
    python scripts/download_omni.py --start 1965 --end 2025
Output: $SWP_DATA/omni/raw/omni2_YYYY.dat and $SWP_DATA/omni/omni2_hourly.parquet (V, N, T, Bt, Bz),
plus the fraction of valid hours per decade. Run on an Engaging login node (needs internet).
"""
import argparse
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swp.data.omni import URL, parse_omni2  # noqa: E402
from swp.paths import DATA  # noqa: E402


def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FDL-Benchlab-OMNI/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 ** (k + 1))
    raise RuntimeError(f"{url}: {err}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=1963)
    ap.add_argument("--end", type=int, default=datetime.now(timezone.utc).year)
    ap.add_argument("--out", type=Path, default=DATA / "omni")
    a = ap.parse_args()
    raw = a.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    parts = []
    for y in range(a.start, a.end + 1):
        f = raw / f"omni2_{y}.dat"
        if not f.exists() or y >= datetime.now(timezone.utc).year - 1:      # recent years still change
            f.write_bytes(get(URL.format(year=y)))
        df = parse_omni2(f.read_text(errors="replace"))
        parts.append(df)
        print(f"  {y}: {len(df)} hours, V valid {df.V.notna().mean():.2f}", flush=True)
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    dest = a.out / "omni2_hourly.parquet"
    tmp = dest.with_suffix(".tmp.parquet")
    df.to_parquet(tmp)
    back = pd.read_parquet(tmp)                    # verify before replacing (a 0-byte file was seen on 25 Oct)
    if os.path.getsize(tmp) == 0 or len(back) != len(df):
        raise SystemExit(f"parquet write failed ({os.path.getsize(tmp)} bytes, {len(back)} rows): check the quota")
    os.replace(tmp, dest)
    print(f"wrote {dest} ({os.path.getsize(dest) / 1e6:.1f} MB, {len(df)} hours)")
    dec = (df.index.year // 10) * 10
    print("\nvalid fraction per decade:")
    print(df.notna().groupby(dec).mean().round(2).to_string())
    print("->", dest)


if __name__ == "__main__":
    main()
