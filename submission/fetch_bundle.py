#!/usr/bin/env python3
"""Install the model bundle during the Docker build (standard library only).

    python fetch_bundle.py <bundle_src dir> <dest dir>

<bundle_src>/source.json = {"md5": "<md5 of the bundle zip>", "url": "<public URL>"} (url optional).
If <bundle_src>/bundle.zip exists it is used; otherwise the zip is downloaded from `url` (a public URL that
needs no credentials). The zip md5 must match, then every file is checked against the bundle's manifest.json.
Any mismatch stops the build: an image is never built with a different or partial model.
Why: the Benchlab pipeline silently ignored our 380 MiB ZIP (1.27 GiB uncompressed) while it processed
3 KB-250 MiB test ZIPs (9 Nov), so the weights are fetched at build time and the uploaded ZIP stays small.
"""
import hashlib
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(url, dest, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "prisma-swp-build"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as w:
                shutil.copyfileobj(r, w, 1 << 20)
            return
        except Exception as e:  # noqa: BLE001
            print(f"[bundle] download attempt {k + 1} failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(5 * (k + 1))
    sys.exit("[bundle] FATAL: could not download the bundle")


def main(src, dst):
    src, dst = Path(src), Path(dst)
    meta = json.loads((src / "source.json").read_text())
    zp = src / "bundle.zip"
    if not zp.is_file():
        zp = Path("/tmp/bundle_download.zip")
        print(f"[bundle] downloading {meta['url']}", flush=True)
        t = time.time()
        download(meta["url"], zp)
        print(f"[bundle] {zp.stat().st_size / 2**20:.1f} MiB in {time.time() - t:.0f} s", flush=True)
    got = md5(zp)
    if got != meta["md5"]:
        sys.exit(f"[bundle] FATAL: md5 {got} != expected {meta['md5']}")
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        strip = len({n.split("/", 1)[0] for n in names}) == 1 and all("/" in n for n in names)
        for n in names:
            rel = n.split("/", 1)[1] if strip else n
            out = (dst / rel).resolve()
            if dst.resolve() not in out.parents:
                sys.exit(f"[bundle] FATAL: unsafe path {n}")
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as r, open(out, "wb") as w:
                shutil.copyfileobj(r, w, 1 << 20)
    man = json.loads((dst / "manifest.json").read_text())
    bad = [f["path"] for f in man["files"] if not (dst / f["path"]).is_file() or md5(dst / f["path"]) != f["md5"]]
    if bad:
        sys.exit(f"[bundle] FATAL: {len(bad)} files differ from manifest.json, e.g. {bad[:3]}")
    if zp.parent == Path("/tmp"):
        zp.unlink()
    print(f"[bundle] ok: zip md5 {got}, {len(man['files'])} files match manifest.json", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
