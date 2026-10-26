#!/usr/bin/env python3
"""A2 (26 Oct): copy everything the live forecast needs into one bundle directory and measure it.

Bundle layout (what the container copies to /app/bundle):
    candidate.json             blend weights and regime lambda per lead band, fallback rules, run names
    manifest.json              every file with size and md5, git commit, package versions, creation time
    runs/<run>/config.yaml     the run config (features are rebuilt from it live)
    runs/<run>/feature_names.json
    runs/<run>/models/...      ridge/model.joblib, xgb/lead_XX.json, nn/seed*.pt, regime/*
    unet/unet.pt               the kmunet U-Net (coronal-hole maps from AIA 193/211)
Prints the size per part and of a zip of the whole bundle (the submission ZIP limit is 500 MiB).

    python scripts/live/export_bundle.py --out $SWP_RESULTS/bundle/candidate_v1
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

RUNS = {  # run config -> model families the live forecast uses
    "configs/trained_v4h_insitu.yaml": ["ridge", "xgb", "nn"],
    "configs/trained_x3h_kmunet.yaml": ["ridge", "regime"],
    "configs/trained_x3h_kmunet_nomag.yaml": ["ridge"],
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(RESULTS / "bundle" / "candidate_v1"))
    ap.add_argument("--unet", default=str(RESULTS / "km_unet" / "unet.pt"))
    ap.add_argument("--w", default="0.80,0.55,0.50")
    ap.add_argument("--lam", default="0.75,1.00,1.00")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    sizes, man = {}, []
    names = {}
    for cpath, fams in RUNS.items():
        cfg = load_cfg(ROOT / cpath)
        rd, name = run_dir(cfg), cfg["run_name"]
        names[cpath] = name
        dst = out / "runs" / name
        dst.mkdir(parents=True)
        shutil.copy(ROOT / cpath, dst / "config.yaml")
        meta = json.load(open(rd / "dataset" / "meta.json"))
        json.dump(meta["feature_names"], open(dst / "feature_names.json", "w"))
        for fam in fams:
            src = rd / "models" / fam
            files = sorted(f for pat in FILES[fam] for f in src.glob(pat))
            if not files:
                raise FileNotFoundError(f"{name}: no {fam} models in {src}")
            (dst / "models" / fam).mkdir(parents=True)
            for f in files:
                shutil.copy(f, dst / "models" / fam / f.name)
            sizes[f"{name}/{fam}"] = sum(f.stat().st_size for f in files)
    if not Path(a.unet).exists():
        raise FileNotFoundError(a.unet)
    (out / "unet").mkdir()
    shutil.copy(a.unet, out / "unet" / "unet.pt")
    sizes["unet"] = Path(a.unet).stat().st_size
    fl = lambda s: [float(x) for x in s.split(",")]  # noqa: E731
    cand = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bands": [[1, 24], [25, 48], [49, 72]],
        "ensemble": {"run": names["configs/trained_v4h_insitu.yaml"], "members": ["ridge", "xgb", "nn"]},
        "image_ridge": {"run": names["configs/trained_x3h_kmunet.yaml"], "model": "ridge"},
        "image_ridge_nomag": {"run": names["configs/trained_x3h_kmunet_nomag.yaml"], "model": "ridge"},
        "regime": {"run": names["configs/trained_x3h_kmunet.yaml"], "model": "regime"},
        "w_ensemble": fl(a.w), "lambda": fl(a.lam),
        "rules": {"hmi_max_age_h": 7, "note": "fallback order and image age limits are set by X7 (scripts/live/x7_stress.py)"},
    }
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
    print("package versions:", json.dumps(versions()))
    print("->", out, "and", zpath)


if __name__ == "__main__":
    main()
