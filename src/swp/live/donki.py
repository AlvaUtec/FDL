"""Live download of the WSA-ENLIL runs of DONKI for one issue time (phase E, 25 Nov).

One call, https://ccmc.gsfc.nasa.gov/DONKI/WS/get/WSAEnlilSimulations for [t0 - 10 d, t0] (the service filters by
modelCompletionTime; a call cannot span more than 60 days). The old host kauai.ccmc.gsfc.nasa.gov does not answer
(probe of 25 Nov) and is not tried. Whatever goes wrong (network, HTTP error, not a JSON list) raises: the caller
records the error and keeps the forecast without the CME expert. An empty list is a valid answer (no runs).
The report (url, download time, bytes, sha256, number of records) goes to diag.json: FAQ #19 p4 / #26 p2.
"""
import hashlib
import json
import time

import pandas as pd

HOST = "ccmc.gsfc.nasa.gov"
PATH = "/DONKI/WS/get/WSAEnlilSimulations?startDate={a}&endDate={b}"
NET = {"timeout_s": 15, "tries": 2}          # at most ~35 s when the service is down


def url_for(t0, window_d=10.0, host=HOST):
    t0 = pd.Timestamp(t0)
    a = (t0 - pd.Timedelta(days=window_d)).strftime("%Y-%m-%d")
    return f"https://{host}{PATH.format(a=a, b=t0.strftime('%Y-%m-%d'))}"


def fetch_enlil(t0, get, window_d=10.0, host=HOST):
    """-> (records, report). get(url) -> bytes."""
    url = url_for(t0, window_d, host)
    t = time.time()
    raw = get(url)
    raw = raw if isinstance(raw, (bytes, bytearray)) else str(raw).encode()
    recs = json.loads(raw.decode("utf-8", "replace")) if raw.strip() else []
    if not isinstance(recs, list):
        raise ValueError(f"DONKI answered {type(recs).__name__}, not a list: {str(recs)[:120]}")
    rep = {"url": url, "downloaded_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
           "seconds": round(time.time() - t, 2), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
           "n_records": len(recs)}
    return recs, rep
