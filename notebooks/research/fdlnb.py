"""Shared helpers for the research notebooks (notebooks/research/R*.ipynb).

The notebooks only LOAD results that already exist under $SWP_RESULTS and plot them; they never
train or predict. Every headline number is either
  * recomputed here from per-block files (metrics/blocks.csv, x7_blocks.csv, ...) with the same
    statistic the experiment scripts use (swp.eval.paired), or
  * read from the log the scripts wrote (comparisons.csv, x7*_summary.csv, s8_summary.csv, ...), or
  * quoted from the experiment catalog (claude/experimentos_fdl.md, section 4) when the script only
    printed it on screen (blend_runs.py --blocks, amplify_images.py, ...).
`check()` puts the three side by side so a reader can see which numbers were reproduced.

Usage inside a notebook (cwd = notebooks/research):
    from fdlnb import *
    R = results_dir()            # $SWP_RESULTS, or ~/orcd/pool/fdl/results on Engaging
"""
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
import matplotlib.dates
import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "plots"))

from swp.eval.metrics import timse, timse_weights  # noqa: E402
from swp.eval.paired import paired, verdict  # noqa: E402
import x3_figures as xf  # noqa: E402  (style, forest plot, numbers only printed on screen)

RUNS = "trained/ace_rtsw"
SPLITS = {  # issue-time splits shared by v4 and the image runs (configs/trained_*.yaml)
    "train (v4)": ("2000-01-01", "2016-12-31"),
    "train (images)": ("2010-06-01", "2016-12-31"),
    "val": ("2017-04-01", "2020-12-31"),
    "test": ("2021-04-01", "2025-03-31"),
    "holdout": ("2025-07-01", "2026-10-31"),
}
INK, INK2, MUTED, REF, IMG, MIX, ALT = xf.INK, xf.INK2, xf.MUTED, xf.REF, xf.IMG, xf.MIX, xf.ALT
AXIS, GRID = xf.AXIS, xf.GRID
SEQ3 = xf.SEQ3
pct, forest, PCT_AXIS = xf.pct, xf.forest, xf.PCT_AXIS
from matplotlib.lines import Line2D  # noqa: E402


def verdict_legend(ax, extra=()):
    """English legend below the x axis (filled = 'better' verdict, hollow = tie)."""
    h = [Line2D([], [], marker="o", ls="", ms=9, mfc=IMG, mec=IMG, label="better (CI < 0 and >= 60 % of blocks)"),
         Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=IMG, mew=2, label="tie / worse")]
    ax.legend(handles=list(extra) + h, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(h) + len(extra),
              fontsize=11.5, handletextpad=0.3, columnspacing=1.6)


# ------------------------------------------------------------------------------------ setup
def results_dir():
    p = os.environ.get("SWP_RESULTS") or "~/orcd/pool/fdl/results"
    p = Path(p).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"results dir {p} not found: set SWP_RESULTS")
    return p


def setup():
    try:  # x3_figures selects the Agg backend at import; notebooks need the inline one back
        matplotlib.use("module://matplotlib_inline.backend_inline")
    except Exception:
        pass
    xf.setup_style()
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160})
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.precision", 3)


def note(fig, text):
    xf.note(fig, text)


def md(text):
    display(Markdown(text))


# ------------------------------------------------------------------------------------ loading
def comparisons(R):
    """comparisons.csv (append-only log of every paired comparison), latest row per key."""
    return xf.load_comparisons(R)


def logged(comp, cand, ref, split="test", leads="1-72"):
    """Logged comparison as a dict in percent (rel, lo, hi, won, n, verdict, timse_cand, timse_ref)."""
    r = xf.cmp_row(comp, cand, ref, split, leads)
    r["verdict"] = "better" if r["better"] else ("worse" if r["worse"] else "tie")
    return r


def leaderboard(R):
    lb = pd.read_csv(Path(R) / "leaderboard.csv")
    return lb.sort_values("evaluated_utc").drop_duplicates(["run", "model", "split"], keep="last")


def run_metric(R, run, name, source="ace_rtsw"):
    return pd.read_csv(Path(R) / "trained" / source / run / "metrics" / f"{name}.csv")


def blocks(R, run, model, split="test", source="ace_rtsw"):
    b = run_metric(R, run, "blocks", source)
    b = b[(b.split == split) & (b.model == model)]
    return b.set_index("block")[["block_start", "TIMSE"]]


def block_table(R, members, split="test"):
    """members: {label: (run, model) or (run, model, source)} -> long table for swp.eval.paired."""
    rows = []
    for lab, m in members.items():
        run, model = m[0], m[1]
        source = m[2] if len(m) > 2 else "ace_rtsw"
        b = blocks(R, run, model, split, source).reset_index()
        b["model"] = lab
        rows.append(b)
    return pd.concat(rows, ignore_index=True)


def recompute(R, cand, ref, split="test"):
    """Paired comparison of two (run, model) on all leads, from metrics/blocks.csv, with
    swp.eval.paired (same bootstrap and seed as compare_runs.py). Returns a dict in percent."""
    t = block_table(R, {"cand": cand, "ref": ref}, split)
    return _pct(paired(t, "cand", "ref"))


def recompute_from_blocks(cand_vals, ref_vals, n_boot=5000, seed=0):
    """Same statistic on two lists of per-block TIMSE (e.g. a table of the catalog)."""
    n = len(cand_vals)
    t = pd.DataFrame({"block": list(range(n)) * 2, "model": ["cand"] * n + ["ref"] * n,
                      "TIMSE": list(cand_vals) + list(ref_vals)})
    return _pct(paired(t, "cand", "ref", n_boot=n_boot, seed=seed))


def _pct(res):
    out = {"rel": 100 * res["mean_rel"], "lo": 100 * res["ci_lo"], "hi": 100 * res["ci_hi"],
           "won": int(round(res["frac_blocks_better"] * res["n_blocks"])), "n": res["n_blocks"],
           "timse_cand": res["TIMSE_cand"], "timse_ref": res["TIMSE_ref"], "p_sign": res["sign_test_p"]}
    out["verdict"] = verdict(res)
    out["better"], out["worse"] = out["verdict"] == "better", out["verdict"] == "worse"
    return out


def logs_dir(R):
    """Slurm logs (logs/<job>_<id>.out): ~/FDL/logs on Engaging, or <results>/logs in a copy of the results."""
    for p in (REPO / "logs", Path(R) / "logs"):
        if p.exists():
            return p
    return None


def latest_log(R, pattern):
    """Newest log file matching pattern (e.g. 'refit-check_*.out'), or None."""
    d = logs_dir(R)
    files = sorted(d.glob(pattern), key=lambda f: f.stat().st_mtime) if d else []
    return files[-1] if files else None


def log_block_table(path, header):
    """Parse a whitespace table printed by a script after the line `header` (pandas to_string with an
    index called block_start), e.g. refit_check.py's 'TIMSE per 90-day block:'. Returns a DataFrame
    indexed by block start date."""
    lines = Path(path).read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip().startswith(header))
    cols = lines[i + 1].split()[1:]
    rows = []
    for l in lines[i + 3:]:
        parts = l.split()
        if len(parts) != len(cols) + 2:  # date + time+tz + values
            break
        rows.append([parts[0]] + [float(x) for x in parts[2:]])
    return pd.DataFrame(rows, columns=["block_start"] + cols).set_index("block_start")


def check_row(df, cand, ref, leads="1-72", period=None):
    """Row of the new check CSVs (avg_check, omni_s8_check, combo_check, slow_regime_check, refit_check;
    columns period, leads, cand, ref + the paired statistics) -> dict in percent."""
    extra = {} if period is None else {"period": period}
    return summary_row(df, cand, ref, leads, **extra)


def summary_row(df, cand, ref, leads="1-72", **extra):
    """Row of an x7 / x7b / s8 summary CSV (same columns as comparisons.csv) -> dict in percent."""
    m = (df.cand == cand) & (df.ref == ref) & (df.leads == leads)
    for k, v in extra.items():
        m &= df[k] == v
    r = df[m].iloc[-1]
    out = {"rel": 100 * r.mean_rel, "lo": 100 * r.ci_lo, "hi": 100 * r.ci_hi,
           "won": int(round(r.frac_blocks_better * r.n_blocks)), "n": int(r.n_blocks),
           "timse_cand": r.TIMSE_cand, "timse_ref": r.TIMSE_ref, "verdict": r.verdict}
    out["better"], out["worse"] = out["verdict"] == "better", out["verdict"] == "worse"
    return out


# ------------------------------------------------------------------------------------ checks
class Checks:
    """Collects (quantity, recomputed, logged, catalog) rows and shows them with a match flag.
    Tolerances: 0.05 percentage points on relative changes (the catalog rounds to 0.1 or 0.01),
    1 unit on TIMSE, exact on block counts."""

    def __init__(self):
        self.rows = []

    def add(self, what, recomputed=None, logged=None, catalog=None, tol=0.06, source=""):
        vals = [v for v in (recomputed, logged, catalog) if v is not None]
        ok = all(abs(a - b) <= tol for a in vals for b in vals) if len(vals) > 1 else None
        self.rows.append({"quantity": what, "recomputed": recomputed, "logged": logged,
                          "catalog": catalog, "match": {True: "yes", False: "NO", None: "—"}[ok],
                          "source": source})

    def cmp(self, what, rec=None, log=None, cat=None, source=""):
        """rec/log: dicts from recompute()/logged(); cat: (rel, lo, hi, won) from the catalog."""
        self.add(f"{what}: mean %", rec and rec["rel"], log and log["rel"], cat and cat[0], 0.06, source)
        if cat is None or len(cat) > 1:
            self.add(f"{what}: CI low %", rec and rec["lo"], log and log["lo"], cat and cat[1], 0.06, source)
            self.add(f"{what}: CI high %", rec and rec["hi"], log and log["hi"], cat and cat[2], 0.06, source)
        if cat is None or len(cat) > 3:
            self.add(f"{what}: blocks won", rec and rec["won"], log and log["won"],
                     cat[3] if cat and len(cat) > 3 else None, 0, source)

    def table(self):
        def fmt(v):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return ""
            if isinstance(v, (int, np.integer)):
                return str(int(v))
            return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.2f}"
        rows = [{**r, **{c: fmt(r[c]) for c in ("recomputed", "logged", "catalog")}} for r in self.rows]
        return pd.DataFrame(rows, columns=["quantity", "recomputed", "logged", "catalog", "match", "source"])

    def show(self):
        d = self.table()
        n_no = (d.match == "NO").sum()
        md(f"**Reproduction check:** {len(d)} quantities, "
           f"{(d.match == 'yes').sum()} match, {n_no} differ, {(d.match == '—').sum()} single-source.")
        display(d.style.apply(lambda r: ["background-color:#FBE3E3" if r.match == "NO" else "" for _ in r], axis=1)
                .hide(axis="index"))
        return d


# ------------------------------------------------------------------------------------ plots
def forest_rows(items):
    """items: list of (label, dict | None). None = section header."""
    rows = []
    for lab, d in items:
        if d is None:
            rows.append({"label": lab, "header": True})
        else:
            r = dict(d)
            r["label"] = lab
            if "right" not in r and "rel" in r and "won" in r:
                r["right"] = (f"{r['rel']:+.2f} %   {r['won']}/{r['n']}").replace("-", "−")
            rows.append(r)
    return rows


def forest_plot(items, xlim, xlabel, title=None, figsize=(11, 4.8), gate=None, src=""):
    fig, ax = plt.subplots(figsize=figsize)
    forest(ax, forest_rows(items), xlim=xlim, gate=gate)
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)
    verdict_legend(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    if src:
        note(fig, src)
    plt.show()


MES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def month_labels(starts, sep="\n"):
    out = []
    for s in starts:
        t = pd.Timestamp(s)
        out.append(f"{MES[t.month - 1]}{sep}{str(t.year)[2:]}")
    return out


# ------------------------------------------------------------------------------------ raw ACE files
def read_ace_swepam(paths):
    """NOAA SWPC monthly ACE/SWEPAM 1-hour files -> DataFrame indexed by UTC hour
    (columns status, density, speed, temperature; missing values as NaN)."""
    rows = []
    for p in sorted(paths):
        for line in Path(p).read_text().splitlines():
            if not line or line[0] in ":#":
                continue
            f = line.split()
            if len(f) < 10:
                continue
            t = pd.Timestamp(f"{f[0]}-{f[1]}-{f[2]} {f[3][:2]}:{f[3][2:]}", tz="UTC")
            rows.append((t, int(f[6]), float(f[7]), float(f[8]), float(f[9])))
    d = pd.DataFrame(rows, columns=["time", "status", "density", "speed", "temperature"]).set_index("time")
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d.loc[d.density < -9000, "density"] = np.nan
    d.loc[d.speed < -9000, "speed"] = np.nan
    d.loc[d.temperature < -9e4, "temperature"] = np.nan
    return d
