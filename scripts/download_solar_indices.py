#!/usr/bin/env python3
"""Download the monthly solar-cycle indices of NOAA SWPC (sunspot number and F10.7), for the
solar-cycle-phase features (src/swp/features/solar_cycle.py, 24 Oct).

Source: https://services.swpc.noaa.gov/json/solar-cycle/observed-solar-cycle-indices.json
(the domain is already among the live-feed domains). Fields: time-tag (YYYY-MM), ssn, f10.7,
smoothed_* (centred 13-month means: they use FUTURE months, never used as features), -1 = missing.
Run on an Engaging LOGIN node (compute nodes may lack internet).

    python scripts/download_solar_indices.py          # -> $SWP_DATA/solar_indices/monthly.csv (+ raw json)
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swp.paths import DATA  # noqa: E402

URL = "https://services.swpc.noaa.gov/json/solar-cycle/observed-solar-cycle-indices.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DATA / "solar_indices")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as r:
        raw = r.read()
    (a.out / "observed-solar-cycle-indices.json").write_bytes(raw)
    rows = json.loads(raw)
    import pandas as pd
    df = pd.DataFrame({"month": [x["time-tag"] for x in rows],
                       "ssn": [x.get("ssn", -1) for x in rows],
                       "f107": [x.get("f10.7", -1) for x in rows]})
    for c in ("ssn", "f107"):
        df.loc[pd.to_numeric(df[c], errors="coerce").fillna(-1) < 0, c] = float("nan")
    df.to_csv(a.out / "monthly.csv", index=False)
    ok = df.dropna(subset=["f107"])
    print(f"{len(df)} months ({df.month.iloc[0]} -> {df.month.iloc[-1]}); F10.7 from {ok.month.iloc[0]}; "
          f"last: {df.iloc[-1].to_dict()} -> {a.out / 'monthly.csv'}")


if __name__ == "__main__":
    main()
