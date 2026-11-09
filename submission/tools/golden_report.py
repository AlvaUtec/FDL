#!/usr/bin/env python3
"""¿Siguen los pronósticos el camino completo o caen a un respaldo? (herramienta de revisión; NO va en el ZIP)

Lee los diag.json que ya existen (shadow runs: $SWP_RESULTS/shadow*/<t0>/<variante>/diag.json; paridad:
$SWP_RESULTS/parity/*/{record,replay}/diag.json) y clasifica cada corrida:
  completo            sistema cand, blend + regime, features de imagen y HMI al 100 %, sin errores
  imagenes_parciales  cand, blend + regime, pero faltan rezagos de imagen o de HMI
  hueco_ace           sistema lag7 / lag13 (ACE con hueco real: es el respaldo correcto, no una falla nuestra)
  sin_imagenes        in-situ ensemble only
  persistencia / constante
y marca aparte las corridas con errores (paso que falló). Solo lee archivos; no descarga nada.

    python submission/tools/golden_report.py [--root $SWP_RESULTS] [--last 12] [--csv out.csv]
"""
import argparse
import glob
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def category(d):
    level = str(d.get("level") or "")
    system = str(d.get("system") or "")
    img = d.get("images") or {}
    if level.startswith("persistence"):
        return "persistencia"
    if level.startswith("constant"):
        return "constante"
    if "in-situ ensemble only" in level:
        return "sin_imagenes"
    if "blend + regime" in level:
        if system != "cand":
            return "hueco_ace"
        f, h = img.get("image_features_finite"), img.get("hmi_features_finite")
        if (f is not None and f < 0.999) or (h is not None and h < 0.999):
            return "imagenes_parciales"
        return "completo"
    return "otro:" + level[:40]


def rows(root):
    out = []
    pats = [os.path.join(root, "shadow*", "*", "*", "diag.json"),
            os.path.join(root, "parity", "*", "record", "diag.json"),
            os.path.join(root, "parity", "*", "replay", "diag.json")]
    for p in sorted({q for pat in pats for q in glob.glob(pat)}):
        try:
            d = json.load(open(p))
        except Exception:  # noqa: BLE001
            continue
        rel = Path(p).relative_to(root).parts
        group = rel[0] if rel[0] != "parity" else f"parity/{rel[2]}"
        img, net = d.get("images") or {}, d.get("image_net") or {}
        errs = [e.get("step", "?") if isinstance(e, dict) else str(e)[:40] for e in d.get("errors", [])]
        out.append({"group": group, "t0": d.get("t0"), "run": rel[2] if rel[0] != "parity" else rel[1],
                    "cat": category(d), "level": d.get("level"), "system": d.get("system"), "gap_h": d.get("gap_h"),
                    "img": img.get("image_features_finite"), "hmi": img.get("hmi_features_finite"),
                    "shift_h": img.get("shift_h"), "seconds": d.get("seconds"),
                    "net_requests": net.get("requests"), "net_seconds": net.get("seconds"), "net_down": net.get("down"),
                    "errors": ";".join(errs)})
    return out


def fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("SWP_RESULTS", "."))
    ap.add_argument("--last", type=int, default=12, help="corridas más recientes a listar por grupo")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rs = rows(a.root)
    if not rs:
        print(f"no encontré diag.json bajo {a.root}"); return
    by = defaultdict(list)
    for r in rs:
        by[r["group"]].append(r)
    cats = ["completo", "imagenes_parciales", "hueco_ace", "sin_imagenes", "persistencia", "constante"]
    print(f"{len(rs)} corridas en {len(by)} grupos (raíz {a.root})\n")
    print(f"{'grupo':28s} {'n':>4s} " + " ".join(f"{c[:12]:>12s}" for c in cats) + f" {'otros':>6s} {'c/err':>6s} {'seg med/máx':>12s}")
    for g, lst in sorted(by.items()):
        c = Counter(r["cat"] for r in lst)
        sec = [r["seconds"] for r in lst if isinstance(r["seconds"], (int, float))]
        other = sum(v for k, v in c.items() if k not in cats)
        nerr = sum(1 for r in lst if r["errors"])
        s = f"{statistics.median(sec):.0f}/{max(sec):.0f}" if sec else "-"
        print(f"{g:28s} {len(lst):4d} " + " ".join(f"{c.get(k, 0):12d}" for k in cats) + f" {other:6d} {nerr:6d} {s:>12s}")
    allc = Counter(r["cat"] for r in rs)
    print("\nTotal: " + ", ".join(f"{k} {v} ({100 * v / len(rs):.0f} %)" for k, v in allc.most_common()))
    errs = Counter(e for r in rs for e in r["errors"].split(";") if e)
    if errs:
        print("Pasos con error: " + ", ".join(f"{k} ×{v}" for k, v in errs.most_common()))
    print()
    for g, lst in sorted(by.items()):
        lst = sorted(lst, key=lambda r: (str(r["t0"]), r["run"]))[-a.last:]
        print(f"== {g} (últimas {len(lst)})")
        for r in lst:
            print(f"  {str(r['t0'])[:16]} {r['run']:8s} {r['cat']:18s} sys={fmt(r['system'])} gap={fmt(r['gap_h'])} "
                  f"img={fmt(r['img'])} hmi={fmt(r['hmi'])} shift={fmt(r['shift_h'])} seg={fmt(r['seconds'], 0)} "
                  f"jsoc1 req={fmt(r['net_requests'])} s={fmt(r['net_seconds'], 0)} down={fmt(r['net_down'])} "
                  f"err={r['errors'] or '-'}")
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
        print(f"\nCSV: {a.csv}")


if __name__ == "__main__":
    main()
