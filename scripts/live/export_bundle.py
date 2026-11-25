#!/usr/bin/env python3
"""A2 (26 Oct, updated 26 Oct night): copy everything the live forecast needs into one bundle directory.

Bundle layout (the container copies it to /app/bundle; swp.live.forecast reads it):
    candidate.json             systems (runs, blend weights and regime lambda per lead band) and live rules
    manifest.json              every file with size and md5, git commit, package versions, creation time
    runs/<run>/config.yaml     the run config (features are rebuilt from it live)
    runs/<run>/feature_names.json
    runs/<run>/models/...      ridge/model.joblib, xgb/lead_XX.ubj, nn/seed*.pt, regime/*
    unet/unet.pt               the kmunet U-Net (coronal-hole maps from AIA 193/211)
Systems (decisions of 26 Oct, X7 / X7b): "cand" = the candidate (v4h + x3h + regime); "lag7" (and with
--with-lag13 "lag13") = models trained for an ACE gap of 6 (12) hours reaching t0, used only then. No
x3h_nomag: without HMI the magnetic features are left empty (X7: same score). --xgb-format ubj stores the
XGBoost models as UBJSON (checked to predict exactly like the JSON originals; not smaller in a quick test,
the zip compresses JSON ~3x anyway).

    python scripts/live/export_bundle.py --out $SWP_RESULTS/bundle/candidate_v2 [--with-lag13]
Bundle v3 (27 Oct, status <= 8 adopted until the organizers say otherwise): the same three systems trained with the
ACE status 1-8 rows kept (runs *_s8, data.status_max 8), weights / lambda from x7b_gaps.py on the s8 runs, and the
live rule ace_status_max 8 (the container must read ACE exactly as the models were trained):
    python scripts/live/export_bundle.py --set s8 --with-lag13 --weights $SWP_RESULTS/x7_s8/x7b_weights.json \
        --out $SWP_RESULTS/bundle/candidate_v3
A + B average (8 Nov): "cand" = mean of the s8 and the OMNI candidates; without lag13 to fit the ZIP:
    python scripts/live/export_bundle.py --set s8avg --weights $SWP_RESULTS/x7_s8/x7b_weights.json \
        --weights2 $SWP_RESULTS/omni_s8/weights.json --out $SWP_RESULTS/bundle/candidate_v5avg
DINO (9 Nov, --set s8avg_r25_dino): the r25 average with the image Ridge + regime of x3h_kmunet_dino_s8_r25; adds
    dino/repo/                 the DINOv2 hub code (torch.hub cache), loaded with source="local", no network
    dino/dinov2_vits14_pretrain.pth, dino/pca.npz   the frozen ViT weights and the PCA of dino_pca.py
Official score (18 Nov, --set s8avg_r26_mix): the active r26 average retrained with the mixed loss (runs *_mix), w /
lambda chosen with the official metric (x7b_gaps.py / omni_s8_check.py --metric official; the gap system lag7_s8 is
not retrained, only its weights change); --calib writes the linear calibration of mix_check.py into the rules:
    python scripts/live/export_bundle.py --set s8avg_r26_mix --weights $SWP_RESULTS/x7_s8_official/x7b_weights.json \
        --weights2 $SWP_RESULTS/omni_s8_official/weights.json --out $SWP_RESULTS/bundle/candidate_v5avg_r26_mix
Phase C (18 Nov, only what passes its rule; scripts/live/phase_c_decide.py prints the exact command): sets
s8avg_<tag>_mix[_lag7], tag = r26 (as adopted) | r26_dino / r25_dino (DINO image Ridge, adds dino/) | r25 | r16;
_lag7 = the gap system retrained with the mixed loss (C3), weights under lag7_s8_mix.
Phase D (18 Nov night, claude/fase_d_fdl.md), on top of s8avg_r26_mix_lag7:
    --set s8avg_r26_mix_lag7_stack --stack $SWP_RESULTS/phase_c/extra_choices.json
        D1: each member of "cand" gets "stack": {"weights": [[ridge, xgb, nn, image] per band], "lambda": [...]}
        (phase_c_extra.py, chosen on validation); w_ensemble / lambda stay as the fallback of the live code
    --qmap $SWP_RESULTS/phase_d/d3_<cand>_decision.json
        D3: its "qmap" ({"x": [[..] per band], "y": [[..] per band]}) is written into the rules (only if it passed)
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

SYSTEMS = {   # name -> runs and the weights / lambda chosen on validation (blend_runs.py, x7b_gaps.py)
    "cand": {"ensemble": "v4h_insitu", "image_ridge": "x3h_kmunet", "regime": "x3h_kmunet",
             "w_ensemble": [0.80, 0.55, 0.50], "lambda": [0.75, 1.00, 1.00]},
    "lag7": {"ensemble": "v4h_lag7", "image_ridge": "x3h_kmunet_lag7", "regime": "x3h_kmunet_lag7",
             "w_ensemble": [0.70, 0.55, 0.50], "lambda": [1.00, 1.00, 1.00]},
    "lag13": {"ensemble": "v4h_lag13", "image_ridge": "x3h_kmunet_lag13", "regime": "x3h_kmunet_lag13",
              "w_ensemble": [0.60, 0.50, 0.50], "lambda": [1.00, 1.00, 1.00]},
}
S8_RUNS = {"v4h_insitu": "v4h_s8", "x3h_kmunet": "x3h_kmunet_s8",       # status <= 8 versions (27 Oct)
           "v4h_lag7": "v4h_lag7_s8", "x3h_kmunet_lag7": "x3h_kmunet_lag7_s8",
           "v4h_lag13": "v4h_lag13_s8", "x3h_kmunet_lag13": "x3h_kmunet_lag13_s8"}
OMNI_RUNS = {**S8_RUNS, "v4h_insitu": "v4oh_s8"}
R25 = {"x3h_kmunet": "x3h_kmunet_s8_r25"}      # image Ridge + regime trained to 2023-06 (refit r25, 4-5 Nov)
R26 = {"x3h_kmunet": "x3h_kmunet_s8_r26"}      # same, trained to 2024-06 (9 Nov; did not pass r25_check)
DINO = {"x3h_kmunet": "x3h_kmunet_dino_s8_r25"}  # r25 + DINOv2 features (9 Nov, stage 1; did not pass r25_check)
S8R = {"ace_status_max": 8}


def mix_sets(suf, img=None, tag="r26", lag7=False):
    """Sets of the mixed-loss retraining (18 Nov): both ensembles and the image Ridge + regime are runs *_<suf>;
    the candidate's weights are under cand_s8_<suf> (fitted with the 2010-2016 mixed-loss image Ridge).
    img / tag: the image run of the average (default the r26 one, x3h_kmunet_s8_r26_<suf>) and its label in the
    set name. lag7=True (phase C, C3): the gap system is the retrained v4h_lag7_s8_<suf> + x3h_kmunet_lag7_s8_<suf>
    with the weights under lag7_s8_<suf>, and the set name ends in _lag7; otherwise lag7_s8 as trained (TIMSE)."""
    im = {"x3h_kmunet": img or f"x3h_kmunet_s8_r26_{suf}"}
    wk = {"cand": f"cand_s8_{suf}"}
    a_runs = {**S8_RUNS, "v4h_insitu": f"v4h_s8_{suf}", **im}
    a_wk, name = dict(wk), f"s8avg_{tag}_{suf}"
    if lag7:
        a_runs.update({"v4h_lag7": f"v4h_lag7_s8_{suf}", "x3h_kmunet_lag7": f"x3h_kmunet_lag7_s8_{suf}"})
        a_wk["lag7"] = f"lag7_s8_{suf}"
        name += "_lag7"
    return {f"s8omni_{tag}_{suf}": {"rules": S8R, "runs": {**OMNI_RUNS, "v4h_insitu": f"v4oh_s8_{suf}", **im},
                                    "weights_key": "{}_s8", "weights_keys": wk},
            name: {"rules": S8R, "runs": a_runs, "weights_key": "{}_s8", "weights_keys": a_wk,
                   "average": f"s8omni_{tag}_{suf}"}}


# phase C (18 Nov): image part of the mixed-loss average: tag -> image run (None = the adopted r26 one)
MIX_IMG = {"r26": None, "r25_dino": "x3h_kmunet_dino_s8_r25_mix", "r25": "x3h_kmunet_s8_r25_mix",
           "r16": "x3h_kmunet_s8_mix", "r26_dino": "x3h_kmunet_dino_s8_r26_mix"}

SETS = {"s0": {}, "s8": {"rules": S8R, "runs": S8_RUNS, "weights_key": "{}_s8"},
        # option B (6 Nov): the s8 candidate with the OMNI in-situ ensemble; weights from omni_s8_check.py
        "s8omni": {"rules": S8R, "runs": OMNI_RUNS, "weights_key": "{}_s8"},
        # 8 Nov: system "cand" = mean of the s8 candidate (weights W) and the OMNI candidate (weights W2,
        # omni_s8/weights.json); gap systems as in s8. *_r25: both members with the r25 image Ridge + regime
        # (same weights / lambda), only if avg_check.py says so
        "s8avg": {"rules": S8R, "runs": S8_RUNS, "weights_key": "{}_s8", "average": "s8omni"},
        "s8omni_r25": {"rules": S8R, "runs": {**OMNI_RUNS, **R25}, "weights_key": "{}_s8"},
        "s8avg_r25": {"rules": S8R, "runs": {**S8_RUNS, **R25}, "weights_key": "{}_s8", "average": "s8omni_r25"},
        "s8omni_r26": {"rules": S8R, "runs": {**OMNI_RUNS, **R26}, "weights_key": "{}_s8"},
        "s8avg_r26": {"rules": S8R, "runs": {**S8_RUNS, **R26}, "weights_key": "{}_s8", "average": "s8omni_r26"},
        "s8omni_r25_dino": {"rules": S8R, "runs": {**OMNI_RUNS, **DINO}, "weights_key": "{}_s8"},
        "s8avg_r25_dino": {"rules": S8R, "runs": {**S8_RUNS, **DINO}, "weights_key": "{}_s8", "average": "s8omni_r25_dino"},
        **mix_sets("mix"), **mix_sets("mix25"),
        # phase C: s8avg_<tag>_mix[_lag7] (s8avg_r25_dino_mix = C2; *_lag7 = C3; r25 / r16 = C4)
        **{k: v for tag, img in MIX_IMG.items() for lag7 in (False, True)
           for k, v in mix_sets("mix", img, tag, lag7).items()}}
# phase D (D1): the same runs and weights, plus the stacking weights of --stack on the members of "cand"
SETS["s8avg_r26_mix_lag7_stack"] = {**SETS["s8avg_r26_mix_lag7"], "stack": True}
STACK_ORDER = ("v4h_s8_mix", "v4oh_s8_mix")        # members A, B: the order of phase_c_extra.py (PC.ENS_M)


def add_stack(systems, choices, n_bands=3):
    """Attach the stacking weights of phase_c_extra.py (extra_choices.json["stack"], one entry per member in the
    order A, B) to the members of systems["cand"]. Checks the order, the shape and that every band sums to 1."""
    members = systems["cand"].get("members") or []
    if [m["ensemble"] for m in members] != list(STACK_ORDER):
        raise SystemExit(f"--stack: expected members {STACK_ORDER}, got {[m['ensemble'] for m in members]}")
    if len(choices) != len(members):
        raise SystemExit(f"--stack: {len(choices)} entries for {len(members)} members")
    for m, c in zip(members, choices):
        W = np.asarray(c["weights_ridge_xgb_nn_image"], np.float64)
        lam = [float(x) for x in c["lambda"]]
        if W.shape != (n_bands, 4) or (W < 0).any() or np.abs(W.sum(1) - 1).max() > 1e-6 or len(lam) != n_bands:
            raise SystemExit(f"--stack: bad weights for {m['ensemble']}: {W.tolist()} lambda {lam}")
        m["stack"] = {"families": ["ridge", "xgb", "nn", "image"], "weights": [[float(x) for x in r] for r in W],
                      "lambda": lam}
    return systems


def read_cme(path, n_bands=3):
    """rules["cme"] from l1_<base>_decision.json of phase_e_l1.py (key "cme"; absent when rule L1 did not pass)."""
    c = json.load(open(path)).get("cme")
    if not c:
        raise SystemExit(f"--cme {path}: no \"cme\" entry (rule L1 did not pass?)")
    amp_ok = c.get("const") is not None or (c.get("a") is not None and c.get("b") is not None)
    if not (amp_ok and len(c.get("lambda", [])) == n_bands and all(0 <= float(x) <= 1 for x in c["lambda"])
            and float(c.get("sigma", 0)) > 0 and float(c.get("margin_h", -1)) >= 0):
        raise SystemExit(f"--cme {path}: needs sigma > 0, margin_h >= 0, a and b (or const) and {n_bands} lambdas in [0, 1]")
    out = {"sigma": float(c["sigma"]), "gb_weight": float(c.get("gb_weight", 1.0)), "margin_h": float(c["margin_h"]),
           "lambda": [float(x) for x in c["lambda"]], "systems": ["cand"], "window_d": 10.0}
    out.update({"const": float(c["const"])} if c.get("const") is not None else {"a": float(c["a"]), "b": float(c["b"])})
    return out


def read_qmap(path, n_bands=3):
    """rules["qmap"] from the decision file of phase_d_check.py (key "qmap"; absent when D3 did not pass)."""
    q = json.load(open(path)).get("qmap")
    if not q:
        raise SystemExit(f"--qmap {path}: no \"qmap\" entry (D3 did not pass its rule?)")
    x, y = [[float(v) for v in r] for r in q["x"]], [[float(v) for v in r] for r in q["y"]]
    ok = len(x) == len(y) == n_bands and all(len(a) == len(b) >= 2 and (np.diff(a) > 0).all() and (np.diff(b) >= 0).all()
                                             for a, b in zip(x, y))
    if not ok:
        raise SystemExit(f"--qmap {path}: needs {n_bands} bands, x strictly increasing and y non-decreasing")
    return {"x": x, "y": y}


def build_systems(set_name, with_lag13, W, W2=None):
    """Systems of the bundle for a set: runs renamed to that set, weights / lambda from W (x7b_weights.json,
    keys <system> or <system>_s8) or, for the s0 set without W, the values chosen on 26 Oct. A set with
    "average" makes "cand" the mean of its own candidate and the candidate of that other set (weights W2):
    cand keeps the first member's fields at the top level and lists both under "members"."""
    st = SETS[set_name]
    if st.get("average"):
        if not W2:
            raise SystemExit(f"--set {set_name}: needs --weights2 (the second member's weights)")
        systems = _build(set_name, with_lag13, W)
        other = _build(st["average"], False, W2)["cand"]
        first = dict(systems["cand"])
        systems["cand"] = {**first, "members": [first, other]}
        return systems
    return _build(set_name, with_lag13, W)


def _build(set_name, with_lag13, W):
    st = SETS[set_name]
    runs = st.get("runs", {})
    systems = {}
    for k, v in SYSTEMS.items():
        if k == "lag13" and not with_lag13:
            continue
        s = {f: runs.get(v[f], v[f]) for f in ("ensemble", "image_ridge", "regime")}
        wkey = st.get("weights_keys", {}).get(k) or st.get("weights_key", "{}").format(k)
        w = W.get(wkey) or (W.get(k) if not runs else None)
        if w:
            assert w.get("ensemble", s["ensemble"]) == s["ensemble"], (k, w.get("ensemble"), s["ensemble"])
            s.update(w_ensemble=w["w_ensemble"], **{"lambda": w["lambda"]})
        elif runs:
            raise SystemExit(f"--set {set_name}: no weights for {wkey} in --weights "
                             "(run x7b_gaps.py first)")
        else:
            s.update(w_ensemble=v["w_ensemble"], **{"lambda": v["lambda"]})
        systems[k] = s
    return systems
RULES = {
    "bands": [[1, 24], [25, 48], [49, 72]],
    "ace_pub_delay_min": 77,        # sohoftp hourly row t appears at ~t + 1 h 17 min (F0, probe 26 Oct); a file
                                    # issued by t0 is used whole (swp.live.ace.published_rows, 27 Oct)
    "ace_status_max": 0,            # = data.status_max of the training runs (0: nominal rows only)
    "gap_systems": [[12, "lag13"], [6, "lag7"]],   # ACE speed missing >= g hours before t0 - 1 h -> system
    "image_shift_h": [0, 6, 12, 24],               # X7: an image up to 24 h older beats dropping the images
    "rtsw": {"fill_hours": 24, "margin_min": 15, "min_minutes": 30, "sources": ["ACE", "SOLAR1", "IMAP"]},
    "max_gap_h": 72,                # 5 Nov: ACE speed missing >= this -> no models (persistence / constant)
    "clip_kms": [200.0, 1500.0],
    "constant_kms": 420.0,
}
FILES = {"ridge": ["model.joblib"], "xgb": ["lead_*.json"], "nn": ["seed*.pt"],
         "regime": ["detector_lead_*.json", "expert.npz", "log.json"]}


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versions():
    out = {"python": sys.version.split()[0]}
    for m in ("numpy", "pandas", "scipy", "sklearn", "joblib", "xgboost", "torch", "astropy", "pyarrow", "yaml"):
        try:
            out[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            out[m] = None
    return out


def copy_xgb(src_files, dst, fmt, X):
    """Copy XGBoost boosters, converting to UBJSON; returns the max |difference| of the predictions of the
    converted model vs the original on rows X (should be 0)."""
    import xgboost as xgb
    worst = 0.0
    for f in src_files:
        if fmt == "json" or f.suffix != ".json":
            shutil.copy(f, dst / f.name)
            continue
        b = xgb.Booster()
        b.load_model(f)
        out = dst / (f.stem + ".ubj")
        b.save_model(out)
        if X is not None and f.stem.endswith(("_01", "_72")):
            c = xgb.Booster()
            c.load_model(out)
            d = xgb.DMatrix(X)
            worst = max(worst, float(np.abs(b.predict(d) - c.predict(d)).max()))
            if b.attr("best_iteration") != c.attr("best_iteration"):
                raise RuntimeError(f"{out}: best_iteration attribute lost")
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(RESULTS / "bundle" / "candidate_v2"))
    ap.add_argument("--unet", default=str(RESULTS / "km_unet" / "unet.pt"))
    ap.add_argument("--with-lag13", action="store_true")
    ap.add_argument("--xgb-format", default="json", choices=["ubj", "json"])
    ap.add_argument("--set", default="s0", choices=sorted(SETS),
                    help="s0: runs trained on status-0 ACE rows (bundle v1/v2); s8: status <= 8 runs (bundle v3)")
    ap.add_argument("--weights", default=None,
                    help="x7b_weights.json (x7b_gaps.py): w / lambda per system, keys <system> or <system>_s8")
    ap.add_argument("--weights2", default=None,
                    help="sets with an average (s8avg*): weights of the second member (omni_s8/weights.json)")
    ap.add_argument("--calib", default=None,
                    help='JSON with {"calib": {"a": [..], "b": [..], "center": 400}} (mix_check.py decision.json or '
                         "official_check.py calib.json): written into the bundle rules, applied after blend + regime")
    ap.add_argument("--stack", default=None,
                    help="extra_choices.json of phase_c_extra.py: stacking weights of the members of cand "
                         "(only with a *_stack set, so the set name says what the bundle is)")
    ap.add_argument("--qmap", default=None,
                    help="d3_<cand>_decision.json of phase_d_check.py: its \"qmap\" goes into the bundle rules")
    ap.add_argument("--cme", default=None,
                    help="l1_<base>_decision.json of phase_e_l1.py: its \"cme\" goes into the bundle rules (phase E, L1)")
    ap.add_argument("--dino-repo", default=None, help="DINOv2 hub code (default: torch hub cache)")
    ap.add_argument("--dino-weights", default=None, help="dinov2_vits14_pretrain.pth (default: torch hub cache)")
    ap.add_argument("--dino-pca", default=str(RESULTS / "dino" / "pca.npz"))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    st = SETS[a.set]
    W = json.load(open(a.weights)) if a.weights else {}
    W2 = json.load(open(a.weights2)) if a.weights2 else None
    systems = build_systems(a.set, a.with_lag13, W, W2)
    if bool(st.get("stack")) != bool(a.stack):
        raise SystemExit(f"--set {a.set}: " + ("needs --stack" if st.get("stack") else "--stack needs a *_stack set"))
    if a.stack:
        systems = add_stack(systems, json.load(open(a.stack))["stack"], len(RULES["bands"]))
    for k, s in systems.items():
        print(f"system {k}: {s}")
    status_max = st.get("rules", {}).get("ace_status_max", 0)
    need = {}                                          # run -> model families
    for s in systems.values():
        for m in s.get("members") or [s]:
            need.setdefault(m["ensemble"], set()).update({"ridge", "xgb", "nn"})
            need.setdefault(m["image_ridge"], set()).add("ridge")
            need.setdefault(m["regime"], set()).add("regime")
    sizes, man = {}, []
    from swp.features import dataset as D
    for name, fams in need.items():
        cpath = ROOT / "configs" / f"trained_{name}.yaml"
        cfg = load_cfg(cpath)
        rd = run_dir(cfg)
        assert cfg["run_name"] == name, (cpath, cfg["run_name"])
        assert cfg["data"].get("status_max", 0) == status_max, (name, "data.status_max differs from the bundle rule")
        dst = out / "runs" / name
        dst.mkdir(parents=True)
        shutil.copy(cpath, dst / "config.yaml")
        meta = json.load(open(rd / "dataset" / "meta.json"))
        json.dump(meta["feature_names"], open(dst / "feature_names.json", "w"))
        X = None
        for fam in sorted(fams):
            src = rd / "models" / fam
            files = sorted(f for pat in FILES[fam] for f in src.glob(pat))
            if not files:
                raise FileNotFoundError(f"{name}: no {fam} models in {src}")
            (dst / "models" / fam).mkdir(parents=True)
            if fam in ("xgb", "regime"):
                if X is None:
                    ds, _ = D.load(rd / "dataset")
                    X = np.asarray(ds["X_tab"][:500], np.float32)
                diff = copy_xgb([f for f in files if f.suffix == ".json" and f.name != "log.json"],
                                dst / "models" / fam, a.xgb_format, X)
                for f in files:
                    if f.suffix != ".json" or f.name == "log.json":
                        shutil.copy(f, dst / "models" / fam / f.name)
                print(f"  {name}/{fam}: {a.xgb_format}, max |pred diff| vs original {diff:.3g}")
            else:
                for f in files:
                    shutil.copy(f, dst / "models" / fam / f.name)
            sizes[f"{name}/{fam}"] = sum(f.stat().st_size for f in (dst / "models" / fam).iterdir())
    dino_runs = [n for n in need if any(str(e.get("prefix", "")).startswith("dino")
                                        for e in (load_cfg(ROOT / "configs" / f"trained_{n}.yaml").get("aia") or {}).get("extra") or [])]
    if dino_runs:                                       # 9 Nov: DINOv2 code, weights and PCA for the live features
        import torch
        hub = Path(torch.hub.get_dir())
        repo, w = Path(a.dino_repo or hub / "facebookresearch_dinov2_main"), Path(a.dino_weights or hub / "checkpoints" / "dinov2_vits14_pretrain.pth")
        d = out / "dino"
        shutil.copytree(repo, d / "repo", ignore=shutil.ignore_patterns(".git", "__pycache__", "notebooks", "*.ipynb", "*.png", "*.jpg"))
        shutil.copy(w, d / w.name)
        shutil.copy(a.dino_pca, d / "pca.npz")
        sizes["dino"] = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        print(f"  dino ({', '.join(dino_runs)}): repo {repo}, weights {w.name}, pca {a.dino_pca}")
    (out / "unet").mkdir()
    shutil.copy(a.unet, out / "unet" / "unet.pt")
    if Path(a.unet + ".json").exists():                 # architecture (base, depth) read by aia.unet.load_model
        shutil.copy(a.unet + ".json", out / "unet" / "unet.pt.json")
    sizes["unet"] = sum(f.stat().st_size for f in (out / "unet").iterdir())
    rules = {**RULES, **st.get("rules", {})}
    rules["gap_systems"] = [g for g in RULES["gap_systems"] if g[1] in systems]
    if a.calib:
        cal = json.load(open(a.calib)).get("calib")
        if not cal:
            raise SystemExit(f"--calib {a.calib}: no \"calib\" entry")
        assert len(cal["a"]) == len(cal["b"]) == len(rules["bands"]), "calib: one a, b per lead band"
        rules["calib"] = {"a": [float(x) for x in cal["a"]], "b": [float(x) for x in cal["b"]],
                          "center": float(cal.get("center", 400.0))}
        print("rules calib:", rules["calib"])
    if a.qmap:
        rules["qmap"] = read_qmap(a.qmap, len(rules["bands"]))
        print("rules qmap:", rules["qmap"])
    if a.cme:
        rules["cme"] = read_cme(a.cme, len(rules["bands"]))
        print("rules cme:", rules["cme"])
    cand = {"created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "systems": systems, "default_system": "cand", "rules": rules, "set": a.set}
    json.dump(cand, open(out / "candidate.json", "w"), indent=1)
    for f in sorted(out.rglob("*")):
        if f.is_file():
            man.append({"path": str(f.relative_to(out)), "bytes": f.stat().st_size, "md5": md5(f)})
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = None
    json.dump({"created_utc": cand["created_utc"], "git_commit": commit, "versions": versions(), "files": man},
              open(out / "manifest.json", "w"), indent=1)
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(out.parent))
    MiB = 1024 ** 2
    print("bundle parts (MiB):")
    for k, v in sizes.items():
        print(f"  {k:32s} {v / MiB:8.1f}")
    total = sum(m["bytes"] for m in man)
    print(f"  {'total (uncompressed)':32s} {total / MiB:8.1f}")
    print(f"  {'zip':32s} {zpath.stat().st_size / MiB:8.1f}   (submission ZIP limit 500 MiB, with code)")
    print("systems:", ", ".join(systems), "| package versions:", json.dumps(versions()))
    print("->", out, "and", zpath)


if __name__ == "__main__":
    main()
