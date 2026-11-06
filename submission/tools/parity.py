#!/usr/bin/env python3
"""Paridad contenedor vs Engaging para un mismo t0 (herramienta de prueba; NO va en el ZIP).

Graba en Engaging cada respuesta HTTP del pronóstico en vivo y la reproduce dentro del contenedor sin red,
así las entradas son idénticas byte a byte (ACE se reemite cada hora; jsoc1 no es alcanzable desde todas
las redes) y la única diferencia posible es el entorno (paquetes, CPU, código instalado).

  record  (Engaging):   python submission/tools/parity.py record --t0 T --bundle B --rules-file submission/rules.json --dir D
  replay  (contenedor): python3 /diag/parity.py replay --t0 T --bundle /app/bundle --rules-file /app/rules.json --dir D
  compare (cualquiera): python parity.py compare --dir D

D/rec/ = respuestas grabadas (index.json: url -> archivo o error); D/record/ y D/replay/ = forecast.json,
diag.json y meta.json (versiones). En ambos modos SWP_KMUNET apunta a la U-Net del bundle.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def versions():
    out = {"python": sys.version.split()[0]}
    for m in ("numpy", "pandas", "scipy", "sklearn", "joblib", "xgboost", "torch", "astropy", "yaml"):
        try:
            out[m] = __import__(m).__version__
        except Exception as e:  # noqa: BLE001
            out[m] = f"? {type(e).__name__}"
    try:
        import swp
        out["swp_file"] = swp.__file__
    except Exception:  # noqa: BLE001
        pass
    return out


def run(mode, a):
    d = Path(a.dir)
    os.environ["SWP_KMUNET"] = str(Path(a.bundle) / "unet" / "unet.pt")
    from swp.live import forecast as F
    rec = d / "rec"
    if mode == "record":
        rec.mkdir(parents=True, exist_ok=True)
        index = {}

        def get(url):
            key = hashlib.sha1(url.encode()).hexdigest()
            try:
                data = F.default_get(url)
            except Exception as e:  # noqa: BLE001
                c = e.__cause__ or e
                index[url] = {"error": f"{type(e).__name__}: {e}"[:300], "http_code": getattr(c, "code", None)}
                raise
            (rec / key).write_bytes(data)
            index[url] = {"file": key, "bytes": len(data)}
            return data
    else:
        index = json.loads((rec / "index.json").read_text())
        served = {"ok": 0, "error": 0, "missing": 0}

        def get(url):
            e = index.get(url)
            if e is None:
                served["missing"] += 1
                raise RuntimeError(f"{url}: not recorded") from TimeoutError("not recorded")
            if "error" in e:
                served["error"] += 1
                if e.get("http_code"):
                    import urllib.error
                    raise RuntimeError(e["error"]) from urllib.error.HTTPError(url, e["http_code"], "recorded", {}, None)
                raise RuntimeError(e["error"]) from OSError("recorded network error")
            served["ok"] += 1
            return (rec / e["file"]).read_bytes()

    rules = json.loads(Path(a.rules_file).read_text()) if a.rules_file else None
    work = Path(tempfile.mkdtemp(prefix="parity_"))
    t_start = time.time()
    y, diag = F.forecast(a.t0, a.bundle, work, rules_override=rules, get=get)
    out = d / mode
    out.mkdir(parents=True, exist_ok=True)
    F.write_forecast(diag.get("t0", a.t0), y, out / "forecast.json")
    (out / "diag.json").write_text(json.dumps(diag, indent=1, default=str))
    meta = {"t0": a.t0, "mode": mode, "seconds": round(time.time() - t_start, 1), "rules": rules,
            "bundle": str(a.bundle), "versions": versions()}
    if mode == "record":
        (rec / "index.json").write_text(json.dumps(index, indent=1))
        meta["recorded"] = {"urls": len(index), "errors": sum("error" in v for v in index.values()),
                            "bytes": sum(v.get("bytes", 0) for v in index.values())}
    else:
        meta["served"] = served
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[{mode}] t0 {a.t0}: {diag.get('level')} | system {diag.get('system')} | gap {diag.get('gap_h')} h | "
          f"{meta['seconds']} s | errors {len(diag.get('errors', []))} | {meta.get('recorded') or meta.get('served')}")


def compare(a):
    import math
    d = Path(a.dir)
    side = {}
    for m in ("record", "replay"):
        side[m] = {k: json.loads((d / m / f"{k}.json").read_text()) for k in ("forecast", "diag", "meta")}
    r, p = side["record"]["forecast"]["forecast_speed_kms"], side["replay"]["forecast"]["forecast_speed_kms"]
    assert len(r) == len(p) == 72 and all(math.isfinite(x) for x in r + p)
    diff = [abs(x - y) for x, y in zip(r, p)]
    print(f"t0 record {side['record']['forecast']['t0']} / replay {side['replay']['forecast']['t0']}")
    for m in ("record", "replay"):
        dg, mt = side[m]["diag"], side[m]["meta"]
        img = dg.get("images") or {}
        print(f"  {m:6s}: level={dg.get('level')} | system={dg.get('system')} | gap={dg.get('gap_h')} | "
              f"images used={img.get('used')} shift={img.get('shift_h')} finite={img.get('image_features_finite')} "
              f"hmi={img.get('hmi_features_finite')} | members={(dg.get('ensemble_members') or {}).get('ok')} | "
              f"errors={len(dg.get('errors', []))} | {mt['seconds']} s")
        print(f"          versions={ {k: v for k, v in mt['versions'].items() if k != 'swp_file'} }")
    for lo, hi in ((1, 24), (25, 48), (49, 72)):
        seg = diff[lo - 1:hi]
        print(f"  leads {lo:2d}-{hi:2d}: max |dif| {max(seg):.4f} km/s, media {sum(seg) / len(seg):.4f}")
    k = max(range(72), key=lambda i: diff[i])
    print(f"  TOTAL max |dif| = {max(diff):.4f} km/s (lead {k + 1}: record {r[k]} vs replay {p[k]})")
    print(f"  record 1/24/48/72 h: {r[0]} {r[23]} {r[47]} {r[71]}")
    print(f"  replay 1/24/48/72 h: {p[0]} {p[23]} {p[47]} {p[71]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["record", "replay", "compare"])
    ap.add_argument("--t0")
    ap.add_argument("--bundle")
    ap.add_argument("--rules-file")
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    if a.mode == "compare":
        return compare(a)
    if not (a.t0 and a.bundle):
        ap.error("record/replay need --t0 and --bundle")
    run(a.mode, a)


if __name__ == "__main__":
    main()
