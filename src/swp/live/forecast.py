"""Stage B (26 Oct): the live forecast for one issue time t0, from a bundle (scripts/live/export_bundle.py).

    python -m swp.live.forecast --t0 20261111T060000Z --bundle /app/bundle --work "$RUN_DIR" \
        --out "$RUN_DIR/forecast.json" --diag "$RUN_DIR/diag.json"

Steps (every one guarded; the forecast always has 72 finite values):
  1. ACE hourly (sohoftp monthly files, ~14 months) with the publication rule: row t used only if
     t + 77 min <= t0 (swp.live.ace).
  2. Missing hours of the last 24 h (always the hour t0 - 1 h) rebuilt from the SWPC 1-minute feed with
     minutes published before t0 (swp.live.rtsw).
  3. System by the ACE gap that reaches t0 (X7b): speed missing >= 12 h -> lag13, >= 6 h -> lag7 (if they
     are in the bundle), else the candidate.
  4. In-situ features with the training code (swp.live.features.features_at); ensemble of Ridge + XGBoost +
     NN (mean of the members that work). A system with "members" (8 Nov: A + B average) runs steps 4-5 for
     each member (its own ensemble, image Ridge, regime, weights) and returns the mean of the members that work.
     Phase D (18 Nov night), only when the bundle carries the keys: a member with "stack" combines its three
     in-situ families and the image Ridge with one weight each per lead band (swp.live.blend.stack_members) instead
     of w * ensemble + (1 - w) * image; rules["qmap"] maps the final output (swp.live.blend.qmap).
  5. AIA 193 / 211 (+ HMI) targets like the training archive (swp.live.images), coronal-hole features;
     if the newest image is missing, images up to 6 / 12 / 24 h older (X7: still better than none); no
     HMI -> magnetic features empty (X7: same score). Image Ridge, blend per lead band, regime correction.
  6. Fallbacks: no images -> ensemble alone; no ensemble -> persistence of the last valid speed (<= 72 h);
     nothing -> constant. Non-finite leads are replaced by the next level; values clipped to a physical range.
--source archive replays a past t0 from the local archive (Engaging) to check parity with the stored
predictions (scripts/live/replay.py); --ace-rule train uses the training assumption (last row t0 - 1 h).
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import ace as ACE
from . import blend as BL
from . import rtsw as RT
from .features import features_at
from .models import run_models

H = 72
# Image downloads (jsoc1): per-URL timeout / tries, consecutive network failures before giving up, and a time
# budget for all the image requests of one run (bundle rules["image_net"] or --rules override these).
IMAGE_NET = {"timeout_s": 15, "tries": 2, "max_failures": 4, "budget_s": 360, "workers": 3}


def parse_t0(s):
    """'20261111T060000Z' (platform format), any ISO time, or 'latest' (the last 6-hourly cycle) -> UTC Timestamp."""
    s = str(s).strip()
    if s == "latest":
        now = pd.Timestamp.now(tz="UTC")
        return now.floor("h") - pd.Timedelta(hours=now.hour % 6)
    try:
        t = pd.Timestamp(pd.to_datetime(s, format="%Y%m%dT%H%M%SZ", utc=True))
    except ValueError:
        t = pd.Timestamp(s)
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t


class Bundle:
    def __init__(self, root):
        self.root = Path(root)
        self.cand = json.load(open(self.root / "candidate.json"))
        self.rules, self.systems = self.cand["rules"], self.cand["systems"]
        self._cfg, self._names, self._models = {}, {}, {}
        unet = self.root / "unet" / "unet.pt"
        if unet.exists():
            os.environ.setdefault("SWP_KMUNET", str(unet))

    def cfg(self, run):
        if run not in self._cfg:
            c = yaml.safe_load(open(self.root / "runs" / run / "config.yaml"))
            c.pop("models_file", None)                  # tuned hyperparameters: not needed for inference
            self._cfg[run] = c
        return self._cfg[run]

    def names(self, run):
        if run not in self._names:
            self._names[run] = json.load(open(self.root / "runs" / run / "feature_names.json"))
        return self._names[run]

    def dino_process(self, acfg):
        """9 Nov: process_target + DINO columns for image runs with aia.extra (dino_); None otherwise."""
        if "_dino" not in self._models:
            from .images import dino_process
            self._models["_dino"] = dino_process(self.root, acfg, threads=os.environ.get("SWP_TORCH_THREADS"))
        return self._models["_dino"]

    def models(self, run, fams):
        key = (run, tuple(fams))
        if key not in self._models:
            self._models[key] = run_models(self.root / "runs" / run, fams, H)
        return self._models[key]


def default_get(url, timeout=30, tries=3):
    return ACE._get(url, timeout=timeout, tries=tries)


def choose_system(bundle, gap_h):
    for g, name in sorted(bundle.rules.get("gap_systems", []), key=lambda x: -x[0]):
        if gap_h >= g and name in bundle.systems:
            return name
    return bundle.cand.get("default_system", "cand")


def models_usable(gap_h, rules):
    """5 Nov (found by the container's --network none test): with no ACE speed for max_gap_h hours or more (by
    default 72, e.g. every download failed and the frame is all NaN) the models would still return numbers from
    NaN features. Below that the gap systems apply (lag13 up to 24 h measured in X7b; 24-72 h is a choice, not a
    measurement); from it on the forecast falls to persistence (which itself needs a value <= 72 h old) or the
    constant."""
    return gap_h < rules.get("max_gap_h", 72)


def frame_for_run(frame, cfg):
    """6 Nov: runs trained on OMNI + ACE (data.source omni+ace_rtsw) have the feature omni_era (1 before 2000,
    always 0 live): add the column the live ACE frame does not carry; drop it for the ACE-only runs."""
    omni = str(cfg.get("data", {}).get("source", "")).startswith("omni")
    if omni and "src_omni" not in frame.columns:
        return frame.assign(src_omni=np.float32(0.0))
    if not omni and "src_omni" in frame.columns:
        return frame.drop(columns="src_omni")
    return frame


def ensemble(bundle, run, frame, t0, diag, fams=None):
    """Mean of the in-situ families that work. fams (a dict, phase D): filled with {family: its (H,) prediction}."""
    cfg = bundle.cfg(run)
    f = features_at(frame_for_run(frame, cfg), [t0], cfg)
    if f["names"] != bundle.names(run):
        raise ValueError(f"{run}: in-situ feature names differ from the bundle")
    mods = bundle.models(run, ("ridge", "xgb", "nn"))
    preds, errs = {}, {}
    for fam, m in mods.items():
        try:
            p = m.predict(f["X"], f["base"], f["channels"]) if fam == "nn" else m.predict(f["X"], f["base"])
            p = np.asarray(p, np.float64)[0]
            if np.isfinite(p).all():
                preds[fam] = p
            else:
                errs[fam] = "non-finite"
        except Exception as e:  # noqa: BLE001
            errs[fam] = f"{type(e).__name__}: {e}"[:200]
    diag["ensemble_members"] = {"ok": [k for k in mods if k not in errs], "errors": errs}
    if not preds:
        raise RuntimeError("no ensemble member worked")
    if fams is not None:
        fams.update(preds)
    return np.mean(list(preds.values()), axis=0), f


def image_part(bundle, sysd, frame, t0, diag, table_fn, extra_tables=None):
    """x3h Ridge and regime predictions for t0, or None. table_fn(shift_h) -> prepared image table."""
    from ..features import aia as AIA
    from .images import image_features
    run_b, run_r = sysd["image_ridge"], sysd["regime"]
    cfgB = bundle.cfg(run_b)
    for shift in bundle.rules.get("image_shift_h", [0]):
        acfg = dict(cfgB["aia"], availability_min=cfgB["aia"].get("availability_min", 18) + 60 * shift)
        table = table_fn(shift, acfg)
        if table is None or not len(table) or "t_obs" not in table:
            continue
        if "_t" not in table:                         # live rows: summary for the diagnostics, then prepare
            from .images import NRT_QUALITY_BITS
            diag.setdefault("image_rows", []).append({
                "shift_h": shift, "n_rows": int(len(table)),
                "n_errors": int((table.get("error", pd.Series("", index=table.index)).fillna("") != "").sum()),
                "qualities": sorted({str(q) for q in table.get("quality", pd.Series(dtype=float)).dropna().unique()})[:10],
                "kmunet_rows": int(table["kmunet_frac"].notna().sum()) if "kmunet_frac" in table else 0})
            table = AIA.prepare_table(table, acfg.get("drop_bad_quality", True), quality_ignore=NRT_QUALITY_BITS)
            diag["image_rows"][-1]["n_after_quality"] = int(len(table))
            if not len(table):
                continue
        xa, na, has0 = image_features(t0, acfg, table, extra_tables=extra_tables)
        if has0:
            break
    else:
        diag["images"] = {"used": False}
        return None
    fB = features_at(frame, [t0], cfgB)
    X = np.concatenate([fB["X"][0], xa])[None, :].astype(np.float32)
    if fB["names"] + na != bundle.names(run_b):
        raise ValueError(f"{run_b}: feature names differ from the bundle")
    mag = [i for i, n in enumerate(na) if "_br_mean" in n or "_imbalance" in n]
    diag["images"] = {"used": True, "shift_h": shift, "image_features_finite": float(np.isfinite(xa).mean()),
                      "hmi_features_finite": float(np.isfinite(xa[mag]).mean()) if mag else None}
    rb = np.asarray(bundle.models(run_b, ("ridge",))["ridge"].predict(X, fB["base"]), np.float64)[0]
    if run_r != run_b:
        raise ValueError("regime must use the image Ridge's features")
    p, e = bundle.models(run_r, ("regime",))["regime"].predict(X, fB["base"])
    return rb, np.asarray(p, np.float64)[0], np.asarray(e, np.float64)[0]


def cme_step(y, t0, rule, source, archive, get, bands):
    """The CME expert of phase E on one forecast -> (y', report for diag). Live: one DONKI call through `get`
    (recorded / replayed by the parity tool like every other URL); archive: the runs given in archive["enlil"]."""
    from . import cme as CME
    from . import donki as DK
    if source == "archive":
        if (archive or {}).get("enlil") is None:
            raise KeyError("archive['enlil'] missing (runs of swp.live.cme.parse_enlil)")
        runs, rep = archive["enlil"], {"source": "archive"}
    else:
        net = {**DK.NET, **(rule.get("net") or {})}
        g = get if get is not default_get else (lambda u: default_get(u, timeout=net["timeout_s"], tries=net["tries"]))
        recs, rep = DK.fetch_enlil(t0, g, float(rule.get("window_d", CME.WINDOW_D)))
        runs = CME.parse_enlil(recs)
    out, info = CME.expert(y, int(pd.Timestamp(t0).value), runs, rule, H, bands)
    return out, {**rep, "n_runs": len(runs), **info}


def persistence(frame, t0, max_age_h=72):
    if frame is None:
        return None
    v = frame["V"][frame.index <= t0 - pd.Timedelta(hours=1)].dropna()
    if not len(v) or (t0 - v.index[-1]) > pd.Timedelta(hours=max_age_h):
        return None
    return np.full(H, float(v.iloc[-1]))


def archive_enlil(data_root):
    """The WSA-ENLIL runs of the local download (scripts/live/donki_fetch.py --what lists) for source='archive'."""
    from . import cme as CME
    recs = []
    for f in sorted((Path(data_root) / "donki" / "raw" / "enlil").glob("*.json")):
        recs += json.loads(f.read_bytes())
    if not recs:
        raise FileNotFoundError(f"no WSA-ENLIL lists under {Path(data_root) / 'donki'}")
    return CME.parse_enlil(recs)


def merge_rules(rules, override):
    """Rules of the bundle updated with `override` (dicts merged one level deep), e.g. {"rtsw": {"margin_min": 15}}."""
    out = json.loads(json.dumps(rules))
    for k, v in (override or {}).items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def forecast(t0, bundle, work_dir, source="live", archive=None, ace_rule="live", get=None, rules_override=None):
    """Returns (72 values, diag). archive (source='archive'): {'frame': hourly ACE frame, 'table': prepared
    CH table} from the local data (swp.data.frame.load_frame, swp.features.aia.load_table)."""
    t_start = time.time()
    t0 = parse_t0(t0)
    bundle = bundle if isinstance(bundle, Bundle) else Bundle(bundle)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    get = get or default_get
    rules = merge_rules(bundle.rules, rules_override)
    diag = {"t0": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "source": source, "errors": []}
    bands = [tuple(b) for b in rules.get("bands", BL.BANDS)]

    def err(step, e):
        diag["errors"].append({"step": step, "error": f"{type(e).__name__}: {e}"[:300],
                               "trace": traceback.format_exc(limit=3)[-600:]})

    # 1-2. ACE with the publication rule, then the rtsw fill
    frame = None
    try:
        if source == "live":
            frame, rep = ACE.live_frame(t0, work / "ace", rules.get("ace_pub_delay_min", 77), get=get,
                                        status_max=rules.get("ace_status_max", 0))
        else:
            lag = bundle.cfg(bundle.systems["cand"]["ensemble"])["dataset"]["availability_lag_h"]
            frame = ACE.archive_frame(t0, archive["frame"], ace_rule, lag, rules.get("ace_pub_delay_min", 77))
            rep = ACE.summary(frame, t0)
        diag["ace"] = rep
    except Exception as e:  # noqa: BLE001
        err("ace", e)
    if frame is not None and source == "live" and rules.get("rtsw"):
        try:
            r = rules["rtsw"]
            wind, mag, frep = RT.fetch(get)
            # only the hours NOAA had not published at t0 (by default): t0 - 1 h, and more if the file is late
            pub_cut = t0 - pd.Timedelta(minutes=rules.get("ace_pub_delay_min", 77))
            lp = diag.get("ace", {}).get("last_row_published")
            after = min(pd.Timestamp(lp), pub_cut) if lp and r.get("only_unpublished", True) else \
                (pub_cut if r.get("only_unpublished", True) else None)
            frame, fill_rep = RT.fill(frame, t0, wind, mag, after=after, fill_hours=r.get("fill_hours", 24),
                                      margin_min=r.get("margin_min", 15), min_minutes=r.get("min_minutes", 30),
                                      sources=tuple(r.get("sources", ["ACE", "SOLAR1", "IMAP"])),
                                      offsets=r.get("offsets"))
            diag["rtsw"] = {**frep, **fill_rep, "fill_after": str(after) if after is not None else None}
        except Exception as e:  # noqa: BLE001
            err("rtsw", e)

    # 3. system by the ACE gap
    gap = ACE.gap_hours(frame, t0) if frame is not None else 10**6
    name = choose_system(bundle, gap)
    sysd = bundle.systems[name]
    use = models_usable(gap, rules)
    diag.update(gap_h=gap, system=name if use else None, ace_missing_72h=bool(gap >= 72), models_skipped_gap=not use)

    # 4. ensemble, one per member: a system may be the mean of several complete systems (8 Nov, A + B average:
    #    sysd["members"], each with its own ensemble / image Ridge / regime / weights / lambda); otherwise the
    #    system itself is its only member
    members = sysd.get("members") or [sysd]
    ens_m = [None] * len(members)
    fam_m = [None] * len(members)                       # phase D: per-family predictions of the members with "stack"
    if frame is not None and use:
        for i, m in enumerate(members):
            try:
                d = diag if len(members) == 1 else {}
                if m.get("stack"):
                    fams = {}
                    ens_m[i], _ = ensemble(bundle, m["ensemble"], frame, t0, d, fams)
                    fam_m[i] = fams
                else:
                    ens_m[i], _ = ensemble(bundle, m["ensemble"], frame, t0, d)
                if len(members) > 1:
                    diag.setdefault("ensemble_members", {})[m["ensemble"]] = d["ensemble_members"]
            except Exception as e:  # noqa: BLE001
                err("ensemble" if len(members) == 1 else f"ensemble {m['ensemble']}", e)
    ok_ens = [e for e in ens_m if e is not None]
    ens = np.mean(ok_ens, axis=0) if ok_ens else None   # also the no-image fallback: mean of the member ensembles

    # 5. images, blend, regime
    y, level = None, None
    if ens is not None:
        cache, fetch = {}, {}
        net = {**IMAGE_NET, **(rules.get("image_net") or {})}

        def table_fn(shift, acfg):
            if source == "archive":
                return archive["table"]
            from .images import Fetcher, target_rows
            if "f" not in fetch:                         # one fetcher (listings, breaker) for all the shifts
                ig = get if get is not default_get else \
                    (lambda u: default_get(u, timeout=net["timeout_s"], tries=net["tries"]))
                fetch["f"] = Fetcher(work / "images", ig, t0, budget_s=net["budget_s"],
                                     max_failures=net["max_failures"], workers=net.get("workers", 1))
            proc = bundle.dino_process(acfg) if acfg.get("extra") else None
            c = cache.setdefault("dino" if proc else "ch", {})   # rows with / without the DINO columns
            rows, log = target_rows(t0, acfg, work / "images", get, shift_h=0, cache=c, fetcher=fetch["f"],
                                    process=proc)
            diag["image_log"] = log[-120:]
            diag["image_net"] = {**net, **fetch["f"].state()}
            return pd.DataFrame(rows) if rows else None
        try:
            ips, ys, stacked = {}, [], []
            for m, em, fm in zip(members, ens_m, fam_m):
                if em is None:                          # a member whose ensemble failed is left out of the mean
                    continue
                key = (m["image_ridge"], m["regime"])   # members sharing the image Ridge compute it once
                if key not in ips:
                    ips[key] = image_part(bundle, m, frame, t0, diag, table_fn,
                                          extra_tables=(archive or {}).get("extra") if source == "archive" else None)
                if ips[key] is None:
                    continue
                rb, p, e = ips[key]
                bl, lam = None, m["lambda"]
                if m.get("stack") and fm is not None:   # phase D: stacking; any problem -> the ordinary blend below
                    try:
                        st = BL.stack_members({**fm, "image": rb}, m["stack"]["weights"], H, bands)
                        if st is not None and np.isfinite(st).all():
                            bl, lam = st[None, :], m["stack"].get("lambda", m["lambda"])
                    except Exception as e2:  # noqa: BLE001
                        err(f"stack {m['ensemble']}", e2)
                stacked.append(bl is not None)
                if bl is None:
                    bl = BL.blend(em[None, :], rb[None, :], BL.per_lead(m["w_ensemble"], H, bands))
                ys.append(BL.regime(bl, p[None, :], e[None, :], BL.per_lead(lam, H, bands))[0])
            if ys:
                y = np.mean(ys, axis=0)
                how = "blend" if not any(stacked) else ("stack" if all(stacked) else "stack/blend")
                level = f"{name}: {how} + regime" + (f" (mean of {len(ys)})" if len(members) > 1 else "")
                if any(m.get("stack") for m in members):
                    diag["stack"] = {"members_stacked": int(sum(stacked)), "members_used": len(ys)}
                if rules.get("calib"):                  # 16 Nov: linear calibration for the official score
                    y = BL.calibrate(y, rules["calib"], H, bands)
                    level += " + calib"
                if rules.get("qmap"):                   # phase D (D3): monotone map of the output per lead band
                    y = BL.qmap(y, rules["qmap"], H, bands)
                    level += " + qmap"
                if rules.get("cme") and name in rules["cme"].get("systems", ["cand"]):
                    # phase E (L1): CME expert from the WSA-ENLIL runs of DONKI known at t0. Any problem (download,
                    # format, non-finite result) -> the forecast stays exactly as it is and the error goes to diag.
                    try:
                        y_cme, rep = cme_step(y, t0, rules["cme"], source, archive, get, bands)
                        if not np.isfinite(y_cme).all():
                            raise ValueError("non-finite values after the CME expert")
                        y, diag["cme"] = y_cme, rep
                        level += " + cme"
                    except Exception as e2:  # noqa: BLE001
                        err("cme", e2)
        except Exception as e:  # noqa: BLE001
            err("images", e)
        if y is None:
            y, level = ens, f"{name}: in-situ ensemble only"

    # 6. fallbacks and checks
    pers = persistence(frame, t0) if frame is not None else None
    if y is None:
        y, level = (pers, "persistence") if pers is not None else (None, None)
    if y is None:
        y, level = np.full(H, float(rules.get("constant_kms", 420.0))), "constant"
    y = np.asarray(y, np.float64)
    bad = ~np.isfinite(y)
    if bad.any():
        for alt in (ens, pers, np.full(H, float(rules.get("constant_kms", 420.0)))):
            if alt is not None:
                y[bad] = np.asarray(alt, np.float64)[bad]
                bad = ~np.isfinite(y)
                if not bad.any():
                    break
        diag["nonfinite_leads_replaced"] = True
    lo, hi = rules.get("clip_kms", [200.0, 1500.0])
    y = np.clip(y, lo, hi)
    diag.update(level=level, seconds=round(time.time() - t_start, 1))
    return y, diag


def write_forecast(t0, y, path):
    t0 = parse_t0(t0)
    obj = {"t0": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "valid_from": (t0 + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "forecast_speed_kms": [round(float(v), 2) for v in y]}
    assert len(obj["forecast_speed_kms"]) == H and all(np.isfinite(obj["forecast_speed_kms"]))
    Path(path).write_text(json.dumps(obj))
    return obj


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t0", default=os.environ.get("INFERENCE_TIMESTAMP"))
    ap.add_argument("--bundle", default=os.environ.get("SWP_BUNDLE", "/app/bundle"))
    ap.add_argument("--work", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--diag", default=None)
    ap.add_argument("--source", default="live", choices=["live", "archive"])
    ap.add_argument("--ace-rule", default="live", choices=["live", "train"])
    ap.add_argument("--rules", default=None, help='JSON merged into the bundle rules, e.g. \'{"rtsw": {"margin_min": 15}}\'')
    a = ap.parse_args(argv)
    if not a.t0:
        ap.error("--t0 (or $INFERENCE_TIMESTAMP) is required")
    work = Path(a.work or Path(a.out).parent / "work")
    archive = None
    if a.source == "archive":
        from ..data.frame import load_frame
        from ..features import aia as AIA
        from ..paths import DATA
        b = Bundle(a.bundle)
        cfg = b.cfg(b.systems["cand"]["ensemble"])
        acfg = b.cfg(b.systems["cand"]["image_ridge"])["aia"]
        archive = {"frame": load_frame(cfg["data"]),
                   "enlil": archive_enlil(DATA) if b.rules.get("cme") else None,
                   "table": AIA.load_table(DATA / acfg.get("dir", "ch_features"), acfg.get("drop_bad_quality", True)),
                   "extra": {e["dir"]: AIA.load_table(DATA / e["dir"], acfg.get("drop_bad_quality", True))
                             for e in acfg.get("extra") or []}}
    try:
        y, diag = forecast(a.t0, a.bundle, work, a.source, archive, a.ace_rule,
                           rules_override=json.loads(a.rules) if a.rules else None)
    except Exception as e:  # noqa: BLE001  (last resort: never leave without a forecast)
        y = np.full(H, 420.0)
        diag = {"level": "constant (forecast crashed)", "errors": [f"{type(e).__name__}: {e}"]}
    write_forecast(diag.get("t0", a.t0), y, a.out)
    if a.diag:
        Path(a.diag).write_text(json.dumps(diag, indent=1, default=str))
    print(f"[forecast] t0 {a.t0}: {diag.get('level')} | system {diag.get('system')} | gap {diag.get('gap_h')} h | "
          f"images {diag.get('images', {}).get('used')} | {diag.get('seconds')} s | errors {len(diag.get('errors', []))}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
