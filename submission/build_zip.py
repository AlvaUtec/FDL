#!/usr/bin/env python3
"""Assemble the Benchlab submission ZIP (standard library only; runs on Windows, Linux, Engaging).

    python submission/build_zip.py --bundle <candidate_vN.zip> --bundle-md5 <md5> --kit <benchlab-starter-kit>
                                   [--bundle-url <public URL of that same zip>] [--with-local-tests]

With --bundle-url the ZIP does NOT carry the weights: the Docker build downloads the zip from that URL and checks
its md5 and manifest (fetch_bundle.py). The local --bundle is still verified here and must be the same file.
Why (9 Nov): the Benchlab pipeline silently ignored our 380 MiB ZIP (1.27 GiB uncompressed) while it processed
3 KB-250 MiB test ZIPs right away.

Steps: stage submission/ files + upload.sh (unchanged, from the official kit) + our package (pyproject.toml
+ src/swp) + the bundle into submission/_build/pkg (text files with LF endings) -> check every bundle file
against its manifest.json md5 -> validate submission.json and rules.json -> write
submission/_build/prisma_submission.zip with Dockerfile, README.md, submission.json at the root ->
check the limits (<= 500 MiB compressed, <= 2 GiB uncompressed).
--with-local-tests copies the kit's local_tests into the staging dir (not into the ZIP) so that
`cd submission/_build/pkg/local_tests && bash test_local.sh <t0>` builds exactly what will be uploaded.
"""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

SUB = Path(__file__).resolve().parent
REPO = SUB.parent
MiB = 1024 ** 2
LIMIT_ZIP, LIMIT_RAW = 500 * MiB, 2048 * MiB
OWN_FILES = ["Dockerfile", "README.md", "submission.json", "run.sh", "fallback.py",
             "requirements.txt", "rules.json", ".dockerignore"]
import tempfile  # noqa: E402
TEXT_SUFFIXES = {".sh", ".py", ".json", ".txt", ".md", ".toml", ".yaml", ".yml", ""}
# Fargate combinations accepted by Benchlab (cpu_units -> memory_mib range, step)
FARGATE = {1024: (2048, 8192, 1024), 2048: (4096, 16384, 1024), 4096: (8192, 30720, 1024),
           8192: (16384, 32768, 4096)}


def fail(msg):
    sys.exit(f"FAIL: {msg}")


def md5(p, chunk=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def copy_text(src, dst):
    """Copy a text file converting CRLF -> LF (a CRLF run.sh breaks the container)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))


def stage_bundle(src, dst, expected_md5):
    if src.is_file():
        if expected_md5:
            got = md5(src)
            if got != expected_md5.lower():
                fail(f"bundle zip md5 {got} != expected {expected_md5}")
            print(f"bundle zip md5 ok ({got})")
        with zipfile.ZipFile(src) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            tops = {n.split("/", 1)[0] for n in names}
            strip = len(tops) == 1 and all("/" in n for n in names)   # candidate_vN/... -> ...
            for n in names:
                rel = n.split("/", 1)[1] if strip else n
                out = (dst / rel).resolve()
                if dst.resolve() not in out.parents:
                    fail(f"unsafe path in bundle zip: {n}")
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(n) as r, open(out, "wb") as w:
                    shutil.copyfileobj(r, w)
    elif src.is_dir():
        shutil.copytree(src, dst)
    else:
        fail(f"bundle not found: {src}")
    man_p = dst / "manifest.json"
    if not man_p.exists():
        fail("bundle has no manifest.json")
    man = json.loads(man_p.read_text())
    bad = [f["path"] for f in man["files"] if not (dst / f["path"]).is_file() or md5(dst / f["path"]) != f["md5"]]
    if bad:
        fail(f"{len(bad)} bundle files missing or with wrong md5, e.g. {bad[:5]}")
    for need in ("candidate.json", "unet/unet.pt"):
        if not (dst / need).is_file():
            fail(f"bundle has no {need}")
    cand = json.loads((dst / "candidate.json").read_text())
    print(f"bundle ok: {len(man['files'])} files match manifest.json | set {cand.get('set')} | "
          f"systems {sorted(cand.get('systems', {}))} | created {cand.get('created_utc')} | "
          f"commit {str(man.get('git_commit'))[:10]}")


def check_submission_json(p):
    s = json.loads(p.read_text())
    for k in ("team_name", "contact_email", "cpu_units", "memory_mib", "declared_domains"):
        if k not in s:
            fail(f"submission.json without {k}")
    if "REEMPLAZAR" in s["contact_email"] or "@" not in s["contact_email"]:
        fail("set contact_email in submission/submission.json")
    lo, hi, step = FARGATE.get(s["cpu_units"], (None, None, None))
    if lo is None or not (lo <= s["memory_mib"] <= hi and (s["memory_mib"] - lo) % step == 0):
        fail(f"cpu_units {s['cpu_units']} / memory_mib {s['memory_mib']} is not a valid combination")
    print(f"submission.json ok: {s['team_name']} | {s['cpu_units']} CPU / {s['memory_mib']} MiB | "
          f"{len(s['declared_domains'])} domains")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--kit", required=True, type=Path, help="clone of Trillium-Technologies/benchlab-starter-kit")
    ap.add_argument("--bundle-md5", required=True)
    ap.add_argument("--bundle-url", default=None, help="public URL of the same bundle zip (downloaded at build time)")
    ap.add_argument("--with-local-tests", action="store_true")
    ap.add_argument("--build-dir", type=Path, default=SUB / "_build")
    a = ap.parse_args()

    pkg, out_zip = a.build_dir / "pkg", a.build_dir / "prisma_submission.zip"
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)

    for name in OWN_FILES:
        copy_text(SUB / name, pkg / name)
    upload = a.kit / "submission_pack" / "upload.sh"
    if not upload.is_file():
        fail(f"official upload.sh not found in {upload}")
    copy_text(upload, pkg / "upload.sh")
    json.loads((pkg / "rules.json").read_text())                 # invalid JSON would crash the model run
    print(f"rules.json ok: {(pkg / 'rules.json').read_text().strip()}")
    check_submission_json(pkg / "submission.json")

    copy_text(REPO / "pyproject.toml", pkg / "swp" / "pyproject.toml")
    for f in sorted((REPO / "src" / "swp").rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
            dst = pkg / "swp" / "src" / "swp" / f.relative_to(REPO / "src" / "swp")
            copy_text(f, dst) if f.suffix in TEXT_SUFFIXES else (dst.parent.mkdir(parents=True, exist_ok=True),
                                                                 shutil.copy2(f, dst))
    if not a.bundle.is_file():
        fail("--bundle must be the bundle .zip")
    with tempfile.TemporaryDirectory() as tmp:                  # verify md5 + manifest, then discard
        stage_bundle(a.bundle, Path(tmp) / "bundle", a.bundle_md5)
    bsrc = pkg / "bundle_src"
    bsrc.mkdir()
    copy_text(SUB / "fetch_bundle.py", bsrc / "fetch_bundle.py")
    src_meta = {"md5": a.bundle_md5.lower()}
    if a.bundle_url:
        src_meta["url"] = a.bundle_url
        print(f"bundle: NOT in the ZIP, downloaded at build time from {a.bundle_url}")
    else:
        shutil.copy2(a.bundle, bsrc / "bundle.zip")
        print("bundle: embedded in the ZIP (bundle_src/bundle.zip)")
    (bsrc / "source.json").write_text(json.dumps(src_meta, indent=1) + "\n")

    if a.with_local_tests:
        lt = a.kit / "submission_pack" / "local_tests"
        shutil.copytree(lt, pkg / "local_tests")
        for f in (pkg / "local_tests").glob("*"):
            if f.suffix in (".sh", ".py"):
                copy_text(f, f)
        print(f"local tests copied: cd {pkg / 'local_tests'} && bash test_local.sh <t0>")

    out_zip.unlink(missing_ok=True)
    raw = 0
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(pkg.rglob("*")):
            rel = f.relative_to(pkg)
            if not f.is_file() or rel.parts[0] == "local_tests":
                continue
            zi = zipfile.ZipInfo(rel.as_posix(), date_time=(2026, 11, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o100755 if f.suffix == ".sh" else 0o100644) << 16
            with open(f, "rb") as r, z.open(zi, "w") as w:
                shutil.copyfileobj(r, w, 1 << 20)
            raw += f.stat().st_size
    with zipfile.ZipFile(out_zip) as z:
        root = {n for n in z.namelist() if "/" not in n}
    for need in ("Dockerfile", "README.md", "submission.json"):
        if need not in root:
            fail(f"{need} is not at the ZIP root")
    size = out_zip.stat().st_size
    print(f"ZIP {out_zip}: {size / MiB:.1f} MiB compressed (cap 500), {raw / MiB:.1f} MiB uncompressed (cap 2048)")
    if size > LIMIT_ZIP or raw > LIMIT_RAW:
        fail("ZIP over the limits")
    print(f"zip md5 {md5(out_zip)}\nOK")


if __name__ == "__main__":
    main()
