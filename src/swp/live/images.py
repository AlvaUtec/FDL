"""AIA (193, 211) and HMI images for one issue time, processed exactly like the training archive.

Training targets (scripts/aia/download_synoptic.py): 05:40, 11:40, 17:40 and 23:40 UT, the image closest to
the target in [target - 60 min, target + 10 min]; HMI 1k magnetograms at 11:40 / 23:40, the 05:40 / 17:40
targets use the one 6 h older (<= 7 h, rotated; extract_features.targets_for_year). The features of an
issue time t0 take, per lag L, the latest target with T_OBS <= t0 - 18 min - L days and <= 14 h old
(features/aia.build_features). Live we fetch those same targets from the jsoc1 NRT tree (kept since
2024-12-20; identical to the final archive, X7 parity), falling back to the final tree, and run
aia.features.process_target on them. Publication rule: an image whose FITS DATE (file creation) is later
than t0 is not used; without DATE, T_OBS + 18 min <= t0 (AIA) or + 2 h (HMI NRT, ~1.7 h latency) is required.
"""
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HOST = "https://jsoc1.stanford.edu"
SLOTS_H = (5, 11, 17, 23)
SLOT_MIN = 40
_NAME = re.compile(r'href="(AIA(\d{8})_(\d{4}|\d{6})_(\d{4})\.fits)"')
_HMI = re.compile(r'href="(hmi\.M_720s(?:_nrt)?\.(\d{8})_(\d{6})_TAI\.fits)"')
_DATE = re.compile(rb"DATE\s*=\s*'([^']+)'")
NRT_QUALITY_BITS = 1 << 30      # QUALITY bit set on near-real-time images (to be confirmed on the live headers)


def quality_ok(q, ignore=NRT_QUALITY_BITS):
    try:
        return (int(float(q or 0)) & ~ignore) == 0
    except (TypeError, ValueError):
        return False


def slots_before(cutoff, n=3):
    """The last n target times (HH:40 at 05/11/17/23 UT) not later than cutoff, newest first."""
    c = pd.Timestamp(cutoff).tz_convert("UTC")
    out, day = [], c.normalize()
    while len(out) < n:
        for h in reversed(SLOTS_H):
            s = day + pd.Timedelta(hours=h, minutes=SLOT_MIN)
            if s <= c and len(out) < n:
                out.append(s)
        day -= pd.Timedelta(days=1)
    return out


def _host_answered(e):
    """True if the server replied with HTTP 4xx (e.g. an hour directory that does not exist yet): host is up."""
    c = e.__cause__ or e
    code = getattr(c, "code", None)
    return isinstance(code, int) and 400 <= code < 500


class Fetcher:
    """Listings and downloads from jsoc1 for one t0. Circuit breaker (container, 5 Nov): after `max_failures`
    consecutive network failures (no reply / 5xx; HTTP 4xx does not count), or once `budget_s` seconds have
    passed, the host is treated as down and nothing else is requested -> the forecast falls back to the
    in-situ ensemble instead of spending the 15-min budget on timeouts."""

    def __init__(self, work_dir, get, t0, budget_s=None, max_failures=None, workers=1):
        self.work, self.get, self.t0 = Path(work_dir), get, pd.Timestamp(t0).tz_convert("UTC")
        self.work.mkdir(parents=True, exist_ok=True)
        self._dirs = {}
        self.log = []
        self.budget_s, self.max_failures, self.workers = budget_s, max_failures, max(1, int(workers or 1))
        self._t_start, self._fails, self.n_requests, self.down = time.monotonic(), 0, 0, None
        self._lock, self._key_locks = threading.Lock(), {}     # thread-safe for the parallel prefetch

    def _key_lock(self, key):
        """One lock per listing URL / file, so two threads never fetch the same thing twice."""
        with self._lock:
            return self._key_locks.setdefault(key, threading.Lock())

    def _fetch(self, url):
        with self._lock:
            if self.down is None and self.budget_s is not None and time.monotonic() - self._t_start > self.budget_s:
                self.down = f"time budget of {self.budget_s} s spent"
                self.log.append({"breaker": self.down})
            if self.down:
                raise RuntimeError(f"not requested: host treated as down ({self.down})")
            self.n_requests += 1
        try:
            data = self.get(url)
        except Exception as e:  # noqa: BLE001
            if not _host_answered(e):
                with self._lock:
                    self._fails += 1
                    if self.down is None and self.max_failures and self._fails >= self.max_failures:
                        self.down = f"{self._fails} consecutive network failures"
                        self.log.append({"breaker": self.down})
            raise
        with self._lock:
            self._fails = 0
        return data

    def state(self):
        return {"down": self.down, "requests": self.n_requests, "workers": self.workers,
                "seconds": round(time.monotonic() - self._t_start, 1)}

    def prefetch(self, slots, with_hmi=True):
        """Network only (container, 8 Nov): download the files of `slots` (newest slot of each lag, in lag
        order) with `workers` threads, so the sequential selection in target_rows finds them on disk.
        Which image is used is decided exactly as before; this only fills the listing and file caches."""
        if self.workers <= 1 or not slots:
            return

        def one(s):
            for wave in (193, 211):
                if self.aia(s, wave) is None:
                    return                      # target_rows needs both waves before it asks for HMI
            if with_hmi:
                self.hmi(s)

        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            list(ex.map(one, slots))

    def listing(self, url):
        with self._key_lock(url):
            return self._listing(url)

    def _listing(self, url):
        if url not in self._dirs:
            try:
                txt = self._fetch(url).decode("utf-8", "replace")
            except Exception as e:  # noqa: BLE001
                self.log.append({"url": url, "error": f"{type(e).__name__}: {e}"[:160]})
                txt = ""
            files = {}
            for name, ymd, hms, wave in _NAME.findall(txt):
                hms = hms + "00" if len(hms) == 4 else hms
                files[(datetime.strptime(ymd + hms, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc), int(wave))] = name
            for name, ymd, hms in _HMI.findall(txt):
                t = datetime.strptime(ymd + hms, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                files.setdefault((t, "hmi"), [])
                files[(t, "hmi")].append(name)
            self._dirs[url] = files
        return self._dirs[url]

    def download(self, url, name, min_bytes=100_000):
        with self._key_lock(name):
            return self._download(url, name, min_bytes)

    def _download(self, url, name, min_bytes=100_000):
        dest = self.work / name
        if not dest.exists():
            try:
                data = self._fetch(url + name)
            except Exception as e:  # noqa: BLE001
                self.log.append({"file": name, "error": f"{type(e).__name__}: {e}"[:160]})
                return None
            if len(data) < min_bytes:
                self.log.append({"file": name, "error": f"only {len(data)} bytes"})
                return None
            dest.write_bytes(data)
        return dest

    def published(self, path, t_obs, latency_min):
        """True if the file existed at t0: FITS DATE <= t0, else T_OBS + latency <= t0."""
        head = Path(path).open("rb").read(40000)
        m = _DATE.search(head)
        if m:
            try:
                d = pd.Timestamp(m.group(1).decode().strip().replace("Z", "")).tz_localize("UTC")
                return d <= self.t0, str(d)
            except Exception:  # noqa: BLE001
                pass
        return pd.Timestamp(t_obs) + pd.Timedelta(minutes=latency_min) <= self.t0, None

    def aia(self, slot, wave):
        """Path of the image of `wave` closest to `slot` in [slot - 60, slot + 10] min, published by t0."""
        lo, hi = slot - pd.Timedelta(minutes=60), slot + pd.Timedelta(minutes=10)
        for tree in ("synoptic/nrt", "synoptic"):
            found = []
            for h in sorted({slot.floor("h"), lo.floor("h")}, reverse=True):
                url = f"{HOST}/data/aia/{tree}/{h:%Y/%m/%d}/H{h:%H}00/"
                found += [(abs((pd.Timestamp(t) - slot).total_seconds()), t, name, url)
                          for (t, w), name in self.listing(url).items() if w == wave and lo <= pd.Timestamp(t) <= hi]
            for _, t, name, url in sorted(found):
                p = self.download(url, name)
                if p is None:
                    continue
                ok, date = self.published(p, t, 18)
                self.log.append({"file": name, "slot": str(slot), "published_by_t0": bool(ok), "DATE": date})
                if ok:
                    return p
        return None

    def hmi(self, slot):
        """Latest magnetogram (definitive preferred) at or before the slot's HMI time, <= 7 h old, published by t0.
        Training: HMI at 11:40 / 23:40; the 05:40 / 17:40 targets use the one 6 h earlier."""
        lo = slot - pd.Timedelta(hours=7)
        found = []
        for d in sorted({lo.date(), slot.date()}):
            url = f"{HOST}/data/hmi/fits/{d:%Y/%m/%d}/"
            for (t, w), names in self.listing(url).items():
                if w == "hmi" and lo <= pd.Timestamp(t) <= slot + pd.Timedelta(minutes=10):
                    for n in sorted(names, key=lambda n: "_nrt" in n):         # definitive first
                        found.append((pd.Timestamp(t), n, url))
        for t, name, url in sorted(found, key=lambda x: x[0], reverse=True):
            p = self.download(url, name, min_bytes=50_000)
            if p is None:
                continue
            ok, date = self.published(p, t, 120)
            self.log.append({"file": name, "slot": str(slot), "published_by_t0": bool(ok), "DATE": date})
            if ok:
                return p
        return None


def target_rows(t0, acfg, work_dir, get, shift_h=0, with_hmi=True, process=None, fetcher=None, cache=None):
    """process_target rows for the slots the image features of t0 need: per lag, the newest slot whose image
    is usable (T_OBS <= cutoff, quality 0, published), going back at most 3 slots (the 14 h max age).
    `cache` (dict slot -> row) is shared between calls (e.g. the image-age shifts). Returns (rows, log)."""
    if process is None:
        from ..aia.features import process_target as process
    t0 = pd.Timestamp(t0).tz_convert("UTC")
    f = fetcher or Fetcher(work_dir, get, t0)
    cache = {} if cache is None else cache
    avail = pd.Timedelta(minutes=acfg.get("availability_min", 18)) + pd.Timedelta(hours=shift_h)
    max_age = pd.Timedelta(hours=acfg.get("max_age_h", 14))

    def row_for(s):
        if s not in cache:
            row = {"target_utc": s.strftime("%Y-%m-%dT%H:%M")}
            paths = {193: f.aia(s, 193), 211: f.aia(s, 211)}
            if paths[193] is None or paths[211] is None:
                cache[s] = {**row, "error": "missing 193/211"}
            else:
                hmi = f.hmi(s) if want_hmi else None
                try:
                    r = process({193: str(paths[193]), 211: str(paths[211]), 171: None,
                                 "hmi": str(hmi) if hmi is not None else None})
                    cache[s] = {**row, **r, "error": ""}
                except Exception as e:  # noqa: BLE001
                    cache[s] = {**row, "error": f"{type(e).__name__}: {e}"[:200]}
        return cache[s]

    lags = acfg.get("lags_days", [0, 1, 2, 3, 4, 5, 6, 27])
    want_hmi = bool(with_hmi and acfg.get("magnetic", True))
    first = [s for s in (slots_before(t0 - avail - pd.Timedelta(days=lag), n=1)[0] for lag in lags) if s not in cache]
    f.prefetch(list(dict.fromkeys(first)), with_hmi=want_hmi)
    for lag in lags:
        cutoff = t0 - avail - pd.Timedelta(days=lag)
        for s in slots_before(cutoff, n=3):
            r = row_for(s)
            if r.get("error"):
                continue
            tobs = pd.Timestamp(r["t_obs"]).tz_localize("UTC") if pd.Timestamp(r["t_obs"]).tzinfo is None \
                else pd.Timestamp(r["t_obs"]).tz_convert("UTC")
            if tobs <= cutoff and cutoff - tobs <= max_age and quality_ok(r.get("quality")):
                break
    return list(cache.values()), f.log


def image_features(t0, acfg, table, data_root=None, extra_tables=None):
    """aia.build_features for one t0 from a prepared table. Returns (x (F,), names, lag0 present)."""
    from ..features import aia
    X, names, info = aia.build_features(np.array([pd.Timestamp(t0).tz_convert("UTC").value]), acfg, data_root,
                                        table=table, extra_tables=extra_tables)
    ex = acfg.get("extractors", ["kmunet"])[0]
    lag0 = [i for i, n in enumerate(names) if n == f"{ex}_frac_lag{acfg.get('lags_days', [0])[0]}d"]
    return X[0], names, bool(lag0 and np.isfinite(X[0, lag0[0]]))



def dino_process(bundle_root, acfg, threads=None, process=None):
    """9 Nov (DINO stage 1): a process_target that also adds the DINO columns of aia.extra (prefix dino_) to
    each live row, computed with the training code (swp.aia.dino) from the bundle's dino/ folder (ViT code and
    weights, pca.npz). Rows where the DINO part fails, or whose 193 / 211 QUALITY is not 0 (the NRT bit aside),
    get NaN DINO columns (offline those targets were dropped from the DINO table). None if the run has no DINO."""
    if not any(str(e.get("prefix", "")).startswith("dino") for e in (acfg.get("extra") or [])):
        return None
    from ..aia import dino as DN
    if process is None:
        from ..aia.features import process_target as process
    d = Path(bundle_root) / "dino"
    emb, pca = DN.Embedder(model_dir=d, device="cpu", threads=threads), DN.PCA(d / "pca.npz")

    def proc(paths):
        r = process(paths)
        try:
            p = DN.prep_pair(paths[193], paths[211])
            r.update(pca.row(emb.forward(p)) if quality_ok(p["quality"]) else pca.empty())
        except Exception:  # noqa: BLE001
            r.update(pca.empty())
        return r
    proc.pca, proc.embedder = pca, emb
    return proc
