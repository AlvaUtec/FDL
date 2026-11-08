"""Parallel image prefetch (container, 8 Nov): same rows as sequential, faster with a slow host, breaker intact.
A fake jsoc1: hourly NRT AIA directories with 193/211 at HH:40 of 05/11/17/23 UT, the final tree answers 404,
HMI NRT magnetograms every hour at :36, every FITS carries a DATE 15 min after its observation."""
import re
import threading
import time
import urllib.error
from datetime import datetime, timedelta, timezone

import pandas as pd

from swp.live import images as I

T0 = pd.Timestamp("2026-11-08T06:00Z")
ACFG = {"lags_days": [0, 1, 2, 3, 4, 5, 6, 27], "availability_min": 18, "max_age_h": 14, "magnetic": True}


def fits_bytes(t):
    head = f"SIMPLE  = T DATE    = '{(t + timedelta(minutes=15)):%Y-%m-%dT%H:%M:%S}' ".encode()
    return head + b" " * (120_000 - len(head))


class FakeJsoc:
    def __init__(self, latency=0.0, dead=False):
        self.latency, self.dead, self.n, self.lock = latency, dead, 0, threading.Lock()

    def __call__(self, url):
        with self.lock:
            self.n += 1
        time.sleep(self.latency)
        if self.dead:
            raise RuntimeError(f"{url}: timed out") from TimeoutError("timed out")
        m = re.search(r"/data/aia/(synoptic/nrt|synoptic)/(\d{4})/(\d{2})/(\d{2})/H(\d{2})00/(.*)$", url)
        if m:
            if m.group(1) == "synoptic":
                raise RuntimeError(f"{url}: 404") from urllib.error.HTTPError(url, 404, "nf", {}, None)
            y, mo, d, h, name = m.groups()[1:]
            if name:
                tt = re.search(r"AIA(\d{8})_(\d{4})_", name).groups()
                return fits_bytes(datetime.strptime("".join(tt), "%Y%m%d%H%M").replace(tzinfo=timezone.utc))
            hh = int(h)
            if hh not in I.SLOTS_H:
                return b"<html></html>"
            return "".join(f'<a href="AIA{y}{mo}{d}_{hh:02d}40_{w:04d}.fits">x</a>' for w in (193, 211)).encode()
        m = re.search(r"/data/hmi/fits/(\d{4})/(\d{2})/(\d{2})/(.*)$", url)
        if m:
            y, mo, d, name = m.groups()
            if name:
                tt = re.search(r"\.(\d{8})_(\d{6})_TAI", name).groups()
                return fits_bytes(datetime.strptime("".join(tt), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc))
            return "".join(f'<a href="hmi.M_720s_nrt.{y}{mo}{d}_{h:02d}3600_TAI.fits">x</a>' for h in range(24)).encode()
        raise RuntimeError(f"{url}: unexpected")


def process(paths):
    name = paths[193].split("/")[-1]
    ymd, hm = re.search(r"AIA(\d{8})_(\d{4})_", name).groups()
    hmi = paths["hmi"].split("/")[-1] if paths["hmi"] else None
    return {"t_obs": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}T{hm[:2]}:{hm[2:]}:00", "quality": 0, "hmi": hmi}


def run(tmp_path, workers, latency=0.0, dead=False, budget=None):
    get = FakeJsoc(latency, dead)
    f = I.Fetcher(tmp_path / f"w{workers}", get, T0, budget_s=budget, max_failures=4, workers=workers)
    t = time.monotonic()
    rows, _ = I.target_rows(T0, ACFG, tmp_path, get, process=process, fetcher=f)
    return sorted(rows, key=lambda r: r["target_utc"]), get, f, time.monotonic() - t


def test_parallel_selects_the_same_rows(tmp_path):
    seq, g1, _, _ = run(tmp_path, 1)
    par, g3, _, _ = run(tmp_path, 3)
    assert seq == par and len(seq) == 8 and all(not r.get("error") for r in seq)
    assert all(r["hmi"] for r in seq)
    assert g3.n == g1.n                         # nothing fetched twice


def test_parallel_is_faster_with_a_slow_host(tmp_path):
    _, _, _, t1 = run(tmp_path, 1, latency=0.05)
    _, _, _, t3 = run(tmp_path, 3, latency=0.05)
    assert t3 < 0.6 * t1, (t1, t3)


def test_breaker_still_stops_a_dead_host(tmp_path):
    rows, get, f, _ = run(tmp_path, 3, dead=True)
    assert f.down and get.n <= 4 + 3 - 1      # max_failures plus the requests already in flight
    assert all(r.get("error") for r in rows)
