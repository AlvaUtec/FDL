#!/usr/bin/env python3
"""Progress report for the FDL work on Engaging: Slurm queue, AIA download (X1) and trained runs.

    python scripts/status.py                 # everything
    python scripts/status.py --runs v3_mse v3_mix25 v3_mix50
    python scripts/status.py --no-aia        # skip the (slower) scan of the FITS folders

Reads only: squeue, logs/, $SWP_DATA/aia_synoptic and $SWP_RESULTS/trained/<source>/<run>/.
"""
import argparse
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("SWP_DATA", ROOT / "data")).expanduser()
RESULTS = Path(os.environ.get("SWP_RESULTS", ROOT / "results")).expanduser()
FIRST_AIA = date(2010, 5, 13)


def hr(title):
    print(f"\n=== {title} " + "=" * max(0, 70 - len(title)))


def queue():
    hr("Slurm queue")
    try:
        out = subprocess.run(["squeue", "--me", "-h", "-o", "%i|%j|%T|%M|%R"], capture_output=True,
                             text=True, timeout=30).stdout
    except Exception as e:  # noqa: BLE001
        print("squeue not available:", e)
        return
    rows = [l.split("|") for l in out.strip().splitlines() if l]
    if not rows:
        print("no jobs in the queue")
        return
    groups = {}
    for jid, name, state, t, reason in rows:
        g = groups.setdefault(name, Counter())
        n = 1
        m = re.search(r"\[(\d+)-(\d+)(?:%\d+)?\]", jid)        # pending array range counts as many tasks
        if m:
            n = int(m.group(2)) - int(m.group(1)) + 1
        g[f"{state}" + (f" ({reason})" if state == "PENDING" else "")] += n
    for name, c in sorted(groups.items()):
        print(f"  {name:12s} " + ", ".join(f"{k}: {v}" for k, v in sorted(c.items())))


def aia(scan=True):
    hr("AIA synoptic download (X1)")
    logs = sorted((ROOT / "logs").glob("aia-x1_*.out"))
    if logs:
        latest_job = max(re.match(r"aia-x1_(\d+)_", l.name).group(1) for l in logs if re.match(r"aia-x1_(\d+)_", l.name))
        print(f"  logs of job {latest_job}:")
        for l in sorted(logs, key=lambda p: int(p.stem.rsplit("_", 1)[1])):
            if f"_{latest_job}_" not in l.name:
                continue
            task = int(l.stem.rsplit("_", 1)[1])
            lines = l.read_text(errors="replace").splitlines()
            prog = [x.strip() for x in lines if re.match(r"\s+\d+/\d+ ", x) or x.startswith("done in")]
            err = [x for x in lines if "Traceback" in x or "Error" in x]
            last = prog[-1] if prog else (lines[-1].strip() if lines else "(empty)")
            print(f"    {2010 + task}: {last[:110]}" + ("   <-- ERROR, see log" if err else ""))
    else:
        print("  no logs/aia-x1_*.out yet")
    if not scan:
        return
    root = DATA / "aia_synoptic"
    if not root.exists():
        print("  no data in", root)
        return
    today = datetime.now(timezone.utc).date()
    waves = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name not in ("index",))
    # expected images per day: 4 for the main channels (193/211), 2 for the extra AIA channels and HMI
    tpd = {w: 4 if w in ("0193", "0211") else 2 for w in waves}
    print(f"\n  files on disk ({root}):  % of {', '.join(f'{w}:{n}/d' for w, n in tpd.items())}")
    print(f"    {'year':6s} " + " ".join(f"{w:>10s}" for w in waves) + "   GB")
    tot_gb = 0.0
    for y in range(2010, today.year + 1):
        start, end = max(date(y, 1, 1), FIRST_AIA), min(date(y, 12, 31), today)
        ndays = (end - start).days + 1
        cells, gb = [], 0.0
        for w in waves:
            expected = ndays * tpd[w]
            d = root / w / str(y)
            n = 0
            if d.exists():
                for e in os.scandir(d):
                    if e.name.endswith(".fits"):
                        n += 1
                        gb += e.stat().st_size / 1e9
            cells.append(f"{n:5d} {100 * n / expected:3.0f}%")
        tot_gb += gb
        print(f"    {y:<6d} " + " ".join(f"{c:>10s}" for c in cells) + f"   {gb:.1f}")
    print(f"    total {tot_gb:.1f} GB")


def runs(names, source):
    hr("Trained runs")
    try:
        import pandas as pd
        import yaml
    except ImportError:
        print("  pandas/yaml missing: conda activate swp"); return
    cfgs = {}
    for f in sorted((ROOT / "configs").glob("trained_*.yaml")):
        try:
            c = yaml.safe_load(open(f))
            cfgs[c["run_name"]] = c
        except Exception:  # noqa: BLE001
            pass
    names = names or [n for n in cfgs if (RESULTS / "trained" / source / n).exists()]
    for n in names:
        c = cfgs.get(n, {})
        rd = RESULTS / "trained" / (c.get("data", {}).get("source", source)) / n
        if not rd.exists():
            print(f"  {n}: not started"); continue
        ns = c.get("predict", {}).get("n_shards", 16)
        pdir = rd / "predictions"
        preds = {d.name: len(list(d.glob("shard_*.parquet"))) for d in sorted(pdir.iterdir())} if pdir.exists() else {}
        ptxt = " ".join(f"{m}{'' if k == ns else f'({k}/{ns})'}" for m, k in preds.items()) or "none"
        mdir = rd / "metrics"
        state = "evaluated (new scorer)" if (mdir / "paired.csv").exists() else \
            "evaluated (OLD scorer: re-run STAGES=evaluate)" if (mdir / "overall.csv").exists() else "not evaluated"
        when = ""
        if (mdir / "overall.csv").exists():
            when = datetime.fromtimestamp((mdir / "overall.csv").stat().st_mtime).strftime("%m-%d %H:%M")
        print(f"  {n}: {state} {when}\n     predictions: {ptxt}")
        if (mdir / "paired.csv").exists():
            ov = pd.read_csv(mdir / "overall.csv")
            ov = ov[ov.split == "test"].sort_values("TIMSE_90d")
            pr = pd.read_csv(mdir / "paired.csv")
            pr = pr[(pr.split == "test") & (pr.ref == "blend")].set_index("cand")
            print(f"     {'model':16s} {'TIMSE_90d':>10s} {'TIMSE_old':>10s} {'RMSE':>6s} {'bias':>6s} "
                  f"{'vs blend':>9s} {'95% CI':>17s} {'blocks':>7s} verdict")
            for _, r in ov.iterrows():
                p = pr.loc[r.model] if r.model in pr.index else None
                rel = f"{100 * p.mean_rel:+.1f}%" if p is not None else "ref"
                ci = f"[{100 * p.ci_lo:+.1f}, {100 * p.ci_hi:+.1f}]" if p is not None else ""
                bl = f"{100 * p.frac_blocks_better:.0f}%" if p is not None else ""
                print(f"     {r.model:16s} {r.TIMSE_90d:10.0f} {r.TIMSE:10.0f} {r.RMSE:6.1f} {r.bias:+6.1f} "
                      f"{rel:>9s} {ci:>17s} {bl:>7s} {p.verdict if p is not None else ''}")
    lb = RESULTS / "leaderboard.csv"
    if lb.exists():
        d = pd.read_csv(lb)
        d = d[d.split == "test"].sort_values("TIMSE_90d").head(10)
        hr("Leaderboard (test, best 10 by TIMSE_90d)")
        for _, r in d.iterrows():
            rel = "      ref" if pd.isna(r.rel_vs_ref) else f"{100 * r.rel_vs_ref:+8.1f}%"
            v = r.verdict if isinstance(r.verdict, str) else ""
            print(f"  {r.run + ':' + r.model:28s} TIMSE_90d {r.TIMSE_90d:8.0f}  RMSE {r.RMSE:5.1f}  "
                  f"bias {r.bias:+5.1f}  vs blend {rel}  {v}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None, help="run names (default: every run with results)")
    ap.add_argument("--source", default="ace_rtsw")
    ap.add_argument("--no-aia", action="store_true")
    a = ap.parse_args()
    print(f"FDL status · {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    queue()
    aia(scan=not a.no_aia)
    runs(a.runs, a.source)


if __name__ == "__main__":
    main()
