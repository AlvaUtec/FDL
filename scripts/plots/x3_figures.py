#!/usr/bin/env python3
"""Figures for the F2 / X3 progress deck ("do the images help?").

Loads results that already exist under $SWP_RESULTS and draws PNGs; it never trains or predicts.
Code is in English; the text inside the figures is in Spanish because the deck is in Spanish.

    python scripts/plots/x3_figures.py                       # all figures -> $SWP_RESULTS/figures/x3
    python scripts/plots/x3_figures.py --only f04,f11        # a subset
    python scripts/plots/x3_figures.py --results /path/to/results --out /tmp/figs

Inputs (relative to --results):
    comparisons.csv, leaderboard.csv
    trained/ace_rtsw/<run>/metrics/{blocks,by_lead,by_speed,events}.csv
    trained/ace_rtsw/x3d_kmunet_cmt/attribution/{coef_cmt_kmunet,contrib_by_speed}.csv
    ch_qc/compare_collin.csv, ch_qc/collin_*.png, km_unet/{metrics_by_year.csv,unet.pt.json,qc_*.png}

A few numbers were only printed on screen (factor k on validation, holdout TIMSE per block); they
live in SCREEN below, with the script and date that printed them.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# --------------------------------------------------------------------------------------------
# Style: palette of the 20 Oct deck (validated for CVD with the dataviz validator on white)
# --------------------------------------------------------------------------------------------
INK, INK2, MUTED = "#1B2333", "#5A6270", "#8A96A3"
GRID, AXIS = "#E6E4DE", "#C9C6BC"
NAVY = "#0B1D3A"
REF = "#8A96A3"   # without images / reference (de-emphasis)
IMG = "#2272B4"   # with images (Ridge / models with coronal-hole features)
MIX = "#E07A1F"   # the candidate: v4 + images blend, and the holdout check
ALT = "#2E9B6A"   # second image variant (vote); always direct-labelled (CVD warn vs orange)
SEQ3 = ["#86B6EF", "#2A78D6", "#104281"]  # ordinal blue ramp for lead ranges 1-24 / 25-48 / 49-72

RUNS = "trained/ace_rtsw"
DPI = 200

# Numbers that only exist in terminal output (sources in the comments).
SCREEN = {
    # scripts/trained/amplify_images.py, 24 Oct: validation TIMSE_90d per factor k.
    "k_values": [0, 0.5, 1.0, 1.5, 2, 3, 4],
    "k_curves": {
        ("x3d_vote_cmt", "1-24"): [3345, 3037, 2908, 2958, 3186, 4178, 5884],
        ("x3d_vote_cmt", "25-48"): [7400, 6278, 5876, 6194, 7234, 11474, 18597],
        ("x3d_vote_cmt", "49-72"): [8282, 6792, 6407, 7127, 8951, 15913, 27295],
        ("x3d_kmunet_cmt", "49-72"): [8229, 6887, 6491, 7041, 8536, 14365, 23978],
        ("x3_kmunet", "49-72"): [8842, 7250, 6404, 6303, 6948, 10475, 16985],
    },
    # scripts/trained/blend_runs.py --holdout, 24 Oct (run once): TIMSE per 90-day block.
    # Blocks are on the global 90-d grid; the holdout starts 2025-07-01, so the first block
    # (2025-05-19) holds ~1.5 months of holdout and the last one ends after today.
    "holdout_blocks": pd.DataFrame({
        "block_start": ["2025-05-19", "2025-08-17", "2025-11-15", "2026-02-13", "2026-05-14", "2026-08-12"],
        "v4": [4198, 17702, 15828, 6254, 8201, 3437],
        "mix_kmunet": [3918, 17460, 17485, 6214, 7100, 3477],
        "rel_mix_kmunet": [-6.7, -1.4, 10.5, -0.6, -13.4, 1.2],
        "rel_mix_vote_cmt": [-4.6, -1.7, 7.7, -4.3, -10.6, 6.4],
    }),
}


def setup_style():
    have = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ["Calibri", "Carlito", "Lato", "DejaVu Sans"] if f in have), "sans-serif")
    plt.rcParams.update({
        "font.family": family, "font.size": 13,
        "axes.edgecolor": AXIS, "axes.linewidth": 1.0, "axes.labelcolor": INK2, "axes.labelsize": 13,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.titlesize": 14, "axes.titlecolor": INK, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 10,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 12, "ytick.labelsize": 12,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 12, "text.color": INK,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": DPI,
    })


def note(fig, text):
    """Small source line at the bottom-left of a figure."""
    fig.text(0.01, 0.01, text, fontsize=9.5, color=MUTED, ha="left", va="bottom")


def pct(x, nd=1):
    return f"{x:+.{nd}f} %".replace("-", "−")


PCT_AXIS = matplotlib.ticker.FuncFormatter(lambda v, _: (f"{v:+g} %" if v else "0 %").replace("-", "−"))


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------
BASE = ["compared_utc", "split", "block_days", "cand", "ref", "metric", "n_blocks", "TIMSE_cand",
        "TIMSE_ref", "mean_rel", "median_rel", "ci_lo", "ci_hi", "ratio_of_means", "ratio_ci_lo",
        "ratio_ci_hi", "frac_blocks_better", "sign_test_p", "verdict"]


def load_comparisons(results):
    """comparisons.csv is append-only and its width grew over time: 19 fields (no leads column),
    20 (with leads) and 21 (with the blend weights / k of blend_runs.py and amplify_images.py).
    Keeps the latest row per (split, leads, cand, ref)."""
    rows = []
    with open(Path(results) / "comparisons.csv", newline="") as fh:
        for r in csv.reader(fh):
            if not r or r[0] == "compared_utc":
                continue
            if len(r) == 19:
                r = r[:3] + ["1-72"] + r[3:] + [""]
            elif len(r) == 20:
                r = r + [""]
            rows.append(r[:21])
    d = pd.DataFrame(rows, columns=BASE[:3] + ["leads"] + BASE[3:] + ["extra"])
    for c in BASE[6:18]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["compared_utc"] = pd.to_datetime(d["compared_utc"])
    d = d.sort_values("compared_utc").drop_duplicates(["split", "leads", "cand", "ref"], keep="last")
    return d.reset_index(drop=True)


def cmp_row(comp, cand, ref, split="test", leads="1-72"):
    m = comp[(comp.split == split) & (comp.leads == leads) & (comp.cand == cand) & (comp.ref == ref)]
    if m.empty:
        raise KeyError(f"no comparison {cand} vs {ref} ({split}, {leads}) in comparisons.csv")
    r = m.iloc[-1]
    return {"rel": 100 * r.mean_rel, "lo": 100 * r.ci_lo, "hi": 100 * r.ci_hi,
            "won": int(round(r.frac_blocks_better * r.n_blocks)), "n": int(r.n_blocks),
            "better": r.verdict == "better", "worse": r.verdict == "worse",
            "timse_cand": r.TIMSE_cand, "timse_ref": r.TIMSE_ref, "extra": r.extra}


def metric(results, run, name):
    return pd.read_csv(Path(results) / RUNS / run / "metrics" / f"{name}.csv")


def blocks(results, run, model, split="test"):
    b = metric(results, run, "blocks")
    b = b[(b.split == split) & (b.model == model)]
    return b.set_index("block_start").TIMSE


def paired_from_blocks(results, cand, ref, n_boot=5000, seed=0):
    """Same statistic as swp.eval.paired on all leads: mean per-block relative difference, bootstrap
    95 % CI over blocks, blocks won. cand/ref are (run, model)."""
    j = pd.concat([blocks(results, *cand), blocks(results, *ref)], axis=1, join="inner").dropna()
    x = (j.iloc[:, 0] / j.iloc[:, 1] - 1).to_numpy()
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (n_boot, len(x))).mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"rel": 100 * x.mean(), "lo": 100 * lo, "hi": 100 * hi, "won": int((x < 0).sum()),
            "n": len(x), "better": hi < 0 and (x < 0).mean() >= 0.6, "worse": lo > 0}


def parse_weights(extra):
    """'1-24:0.75 25-48:0.60 49-72:0.55' -> [0.75, 0.60, 0.55] (weight of the v4 ensemble)."""
    return [float(t.split(":")[1]) for t in extra.split()]


# --------------------------------------------------------------------------------------------
# Generic forest plot
# --------------------------------------------------------------------------------------------
def forest(ax, rows, xlim, gate=None, right_text=True):
    """rows: dicts with label, rel, lo, hi, won, n, better (+ optional 'header' rows).
    Filled marker = 'better' verdict (CI < 0 and >= 60 % of blocks); hollow = tie / worse."""
    y = 0
    ticks, labels = [], []
    for r in rows:
        if r.get("header"):
            ax.text(xlim[0], y, r["label"], fontsize=12, color=INK2, fontweight="bold", va="center")
            y -= 0.8
            continue
        color = r.get("color", IMG)
        ax.plot([r["lo"], r["hi"]], [y, y], color=color, lw=2.2, solid_capstyle="round", zorder=2)
        ax.scatter([r["rel"]], [y], s=90, zorder=3, marker=r.get("marker", "o"),
                   facecolor=color if r["better"] else "white", edgecolor=color, linewidth=2)
        if right_text:
            ax.text(xlim[1], y, f"{pct(r['rel'])}   {r['won']}/{r['n']}", ha="right", va="center",
                    fontsize=12, color=INK if r["better"] else INK2,
                    fontweight="bold" if r["better"] else "normal")
        ticks.append(y)
        labels.append(r["label"])
        y -= 1
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y + 0.4, 0.8)
    ax.set_xlim(*xlim)
    ax.axvline(0, color=INK2, lw=1.2, zorder=1)
    if gate is not None:
        ax.axvline(gate, color=MIX, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(PCT_AXIS)
    ax.tick_params(axis="y", labelsize=12.5, labelcolor=INK)


def verdict_legend(ax, extra=()):
    """Legend below the x axis, so it never covers a row."""
    h = [Line2D([], [], marker="o", ls="", ms=9, mfc=IMG, mec=IMG, label="mejora (IC < 0 y ≥ 60 % de bloques)"),
         Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=IMG, mew=2, label="empate")]
    ax.legend(handles=list(extra) + h, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(h) + len(extra),
              fontsize=11.5, handletextpad=0.3, columnspacing=1.6)


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------
def f01_timse_ladder(R, comp, out):
    """Where we were and where we are: TIMSE_90d on test (2021-04 -> 2025-03, 16 blocks)."""
    lb = pd.read_csv(Path(R) / "leaderboard.csv")
    lb = lb[(lb.run == "v4_insitu") & (lb.split == "test")].sort_values("evaluated_utc")
    blend = lb[lb.model == "blend"].TIMSE_90d.iloc[-1]
    v4row = lb[lb.model == "ensemble"].iloc[-1]
    v4 = v4row.TIMSE_90d  # rel_vs_ref = paired mean per-block difference vs the blend (not the ratio)
    mix = cmp_row(comp, "blend[ensemble|x3_kmunet:ridge]", "v4_insitu:ensemble")
    ho = cmp_row(comp, "blend[ensemble|x3_kmunet:ridge]", "v4_insitu:ensemble", split="holdout")
    items = [("Blend persistencia + recurrencia 27 d", blend, MUTED, ""),
             ("v4: solo ACE (submission del 1 nov)", v4, INK2, f"{pct(100 * v4row.rel_vs_ref)} vs blend · 16/16 bloques"),
             ("v4 + Ridge con imágenes (mezcla)", mix["timse_cand"], MIX,
              f"{pct(mix['rel'])} vs v4 · {mix['won']}/{mix['n']} bloques")]
    fig, ax = plt.subplots(figsize=(11, 3.9))
    for i, (lab, v, c, t) in enumerate(items):
        ax.barh(-i, v, height=0.52, color=c)
        ax.text(v + 120, -i, f"{v:,.0f}", va="center", fontsize=15, fontweight="bold", color=INK)
        if t:
            ax.text(v + 1250, -i, t, va="center", fontsize=12.5, color=INK2)
    ax.set_yticks([0, -1, -2], [it[0] for it in items])
    ax.set_ylim(-2.8, 0.45)
    ax.set_xlim(0, blend * 1.42)
    ax.set_xlabel("TIMSE_90d en test (menor es mejor)")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0"))
    ax.text(80, -2.5, f"Holdout (6 bloques, mirado una vez): mezcla vs v4 {pct(ho['rel'], 2)} "
            f"[{pct(ho['lo'])}, {pct(ho['hi'])}], {ho['won']}/{ho['n']}",
            ha="left", va="center", fontsize=12, color=INK,
            bbox=dict(boxstyle="round,pad=0.4", fc="#FBEFE3", ec="none"))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    note(fig, "Test 2021-04 → 2025-03 (16 bloques de 90 d). Fuente: leaderboard.csv y comparisons.csv (blend_runs.py, pesos de validación).")
    fig.savefig(out / "f01_timse_ladder.png")


def f02_extractors_iou(R, comp, out):
    c = pd.read_csv(Path(R) / "ch_qc/compare_collin.csv")
    k = pd.read_csv(Path(R) / "km_unet/metrics_by_year.csv").sort_values("year")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    names = [("km", "k-means (nuestro, original)"), ("chm", "chm (tipo CHIMERA)"), ("vote", "vote"),
             ("th", "th (umbral)"), ("ca", "ca (tipo CATCH)")]
    vals = [(lab, c[f"iou_{key}"].mean(), REF) for key, lab in names]
    test = k[k.set == "test"]
    vals.append(("U-Net (kmunet), test 2021–24", test.iou.mean(), IMG))
    for i, (lab, v, col) in enumerate(vals):
        y = -i - (0.5 if i == len(vals) - 1 else 0)
        a.barh(y, v, height=0.55, color=col)
        a.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=12.5, color=INK, fontweight="bold" if col == IMG else "normal")
    a.set_yticks([-i - (0.5 if i == len(vals) - 1 else 0) for i in range(len(vals))], [v[0] for v in vals])
    a.set_xlim(0, 0.85)
    a.set_xlabel("IoU contra los mapas de Inceoglu (Collin et al. 2024)")
    a.set_title("Detectores contra la referencia", fontsize=13.5)
    a.grid(axis="y", visible=False)
    # right: U-Net IoU by year with the split bands
    spans = {"train": ("entrenamiento", "#F3F1EC"), "val": ("validación (elige la época)", "#E9EEF4"), "test": ("test", "#FBEFE3")}
    for s, (lab, bg) in spans.items():
        yrs = k[k.set == s].year
        b.axvspan(yrs.min() - 0.5, yrs.max() + 0.5, color=bg, zorder=0)
        b.text((yrs.min() + yrs.max()) / 2, 0.95, lab, ha="center", fontsize=11.5, color=INK2)
    b.bar(k.year, k.iou, width=0.6, color=IMG, zorder=2)
    for _, r in k.iterrows():
        b.text(r.year, r.iou + 0.012, f"{r.iou:.2f}", ha="center", fontsize=10, color=INK2)
    b.set_ylim(0, 1.0)
    b.set_xticks(k.year, [str(y)[2:] if i else str(y) for i, y in enumerate(k.year)])
    b.set_ylabel("IoU")
    b.set_title("U-Net por año: alta con agujeros grandes, baja en los máximos", fontsize=13.5)
    b.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Gris: 156 fechas 2011–2023 (compare_collin.csv, 21 oct). U-Net: sus pares de test 2021–2024, otra muestra (km_unet/metrics_by_year.csv, media por año).")
    fig.savefig(out / "f02_extractors_iou.png")


def f03_qc_panel(R, comp, out):
    """Before / after: our original k-means vs the U-Net, against the published reference maps."""
    import matplotlib.image as mpimg
    km = mpimg.imread(Path(R) / "ch_qc/collin_20211128.png")
    un = mpimg.imread(Path(R) / "km_unet/qc_20220303.png")
    h1, w1 = km.shape[:2]
    h2, w2 = un.shape[:2]
    crop = lambda im, x0, x1, top: im[top:, x0:x1]  # noqa: E731
    panels = [
        (crop(km, 0, w1 // 3, 24), "193 Å · 2021-11-28"),
        (crop(km, w1 // 3, 2 * w1 // 3, 24), "k-means original (rojo)\nvs referencia (gris)"),
        (crop(un, 0, w2 // 2, 24), "Referencia (celeste) · 2022-03-03"),
        (crop(un, w2 // 2, w2, 24), "U-Net en test (rojo)"),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.9))
    for ax, (im, t) in zip(axs, panels):
        ax.imshow(im)
        ax.set_title(t, fontsize=12, loc="center", fontweight="normal", color=INK)
        ax.axis("off")
    fig.text(0.255, 0.02, "Antes (21 oct): marca 33 % del disco · IoU 0.19", ha="center", fontsize=12.5, color=INK, fontweight="bold")
    fig.text(0.75, 0.02, "Ahora: U-Net · IoU 0.57 en test", ha="center", fontsize=12.5, color=INK, fontweight="bold")
    fig.add_artist(Line2D([0.5, 0.5], [0.06, 0.92], color=AXIS, lw=1.2))
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(out / "f03_qc_panel.png")


def f04_x3_forest(R, comp, out):
    ref = "x3_insitu:ridge"
    arms = [("th", "x3_th"), ("chm", "x3_chm"), ("ca", "x3_ca"), ("all (todo junto)", "x3_all"),
            ("vote", "x3_vote"), ("kmunet (U-Net)", "x3_kmunet")]
    cmt = [("kmunet, línea del meridiano", "x3d_kmunet_cmt"), ("vote, línea del meridiano", "x3d_vote_cmt")]
    rows = [{"header": True, "label": "X3 · área por día y franja (~170 features)"}]
    rows += sorted([dict(label=l, **cmp_row(comp, f"{r}:ridge", ref, leads="36-72")) for l, r in arms],
                   key=lambda d: -d["rel"])
    rows += [{"header": True, "label": "X3d · paso por el meridiano central (22 features)"}]
    rows += sorted([dict(label=l, **cmp_row(comp, f"{r}:ridge", ref, leads="36-72")) for l, r in cmt],
                   key=lambda d: -d["rel"])
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    forest(ax, rows, xlim=(-19, 9), gate=-3)
    ax.text(-3.2, 0.62, "puerta −3 %", color=INK2, fontsize=11, ha="right", va="center")
    ax.set_xlabel("Cambio de TIMSE_90d vs Ridge sin imágenes (leads 36–72 h, IC 95 %)   ← mejor · peor →")
    verdict_legend(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    note(fig, "Ridge, train 2010-06 → 2016, test 2021-04 → 2025-03 (16 bloques). 8 variantes sobre el mismo test: la mejor sale optimista. Fuente: comparisons.csv.")
    fig.savefig(out / "f04_x3_forest.png")


def f05_gain_by_lead(R, comp, out):
    a = metric(R, "x3_insitu", "by_lead")
    b = metric(R, "x3_kmunet", "by_lead")
    sel = lambda d: d[(d.split == "test") & (d.model == "ridge")].set_index("lead_h")  # noqa: E731
    a, b = sel(a), sel(b)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.axvspan(36, 72, color="#F3F1EC", zorder=0)
    ax.text(54, 3.2, "tramo de la puerta (36–72 h)", ha="center", fontsize=11.5, color=INK2)
    for col, c, lab in [("TIMSE", IMG, "TIMSE"), ("RMSE", MUTED, "RMSE")]:
        y = 100 * (b[col] / a[col] - 1)
        ax.plot(y.index, y.values, color=c, lw=2.4, solid_capstyle="round")
        ax.scatter([72], [y.loc[72]], s=60, color=c, edgecolor="white", linewidth=2, zorder=3)
        ax.text(73.2, y.loc[72], f"{lab}  {pct(y.loc[72])}", va="center", fontsize=12.5, color=INK)
    ax.axhline(0, color=INK2, lw=1.2)
    ax.set_xlim(0, 85)
    ax.set_ylim(-17, 5)
    ax.set_xticks([1, 12, 24, 36, 48, 60, 72])
    ax.set_xlabel("Lead (horas después de t0)")
    ax.set_ylabel("Cambio con imágenes")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    ax.yaxis.set_major_formatter(PCT_AXIS)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Ridge con kmunet vs Ridge sin imágenes (x3_kmunet vs x3_insitu), test completo. TIMSE con umbrales = todas las observaciones, por lead. Fuente: metrics/by_lead.csv.")
    fig.savefig(out / "f05_gain_by_lead.png")


def f06_bias_by_speed(R, comp, out):
    get = lambda run: metric(R, run, "by_speed").query("split == 'test' and model == 'ridge'").set_index("bin")  # noqa: E731
    a, b = get("x3_insitu"), get("x3_kmunet")
    bins = list(a.index)
    labels = [s.replace("700-2000", "≥700").replace("0-350", "<350").replace("-", "–") for s in bins]
    x = np.arange(len(bins))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.7))
    for ax, col, title in [(axs[0], "bias", "Sesgo (km/s): + sobreestima, − subestima"), (axs[1], "RMSE", "RMSE (km/s)")]:
        for i in x:
            ax.plot([i, i], [a[col].iloc[i], b[col].iloc[i]], color=AXIS, lw=2.5, zorder=1)
        ax.scatter(x, a[col], s=80, color=REF, edgecolor="white", linewidth=2, zorder=2, label="sin imágenes")
        ax.scatter(x, b[col], s=80, color=IMG, edgecolor="white", linewidth=2, zorder=3, label="con imágenes (kmunet)")
        ax.set_xticks(x, labels, rotation=0, fontsize=11)
        ax.set_xlabel("Velocidad observada (km/s)")
        ax.set_title(title, fontsize=13.5)
        ax.grid(axis="x", visible=False)
        if col == "bias":
            ax.axhline(0, color=INK2, lw=1.2)
            for i in (0, 2, 7):
                ax.text(i + 0.15, b[col].iloc[i], f"{a[col].iloc[i]:+.0f} → {b[col].iloc[i]:+.0f}".replace("-", "−"),
                        fontsize=11, color=INK, va="center")
    axs[0].legend(loc="lower left", fontsize=11.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Ridge, todos los leads, test 2021-04 → 2025-03. Fuente: metrics/by_speed.csv de x3_insitu y x3_kmunet.")
    fig.savefig(out / "f06_bias_by_speed.png")


def f07_events(R, comp, out):
    get = lambda run: metric(R, run, "events").query("split == 'test' and model == 'ridge'").set_index("leads")  # noqa: E731
    a, b = get("x3_insitu"), get("x3_kmunet")
    leads = ["1-24 h", "25-48 h", "49-72 h"]
    x = np.arange(3)
    w = 0.34
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, col, title in [(axs[0], "FAR", "Falsas alarmas (FAR) · menor es mejor"),
                           (axs[1], "POD", "Detección (POD)"), (axs[2], "HSS", "Habilidad (HSS)")]:
        for off, d, c, lab in [(-w / 2 - 0.01, a, REF, "sin imágenes"), (w / 2 + 0.01, b, IMG, "con imágenes (kmunet)")]:
            v = d.loc[leads, col].to_numpy()
            ax.bar(x + off, v, width=w, color=c, label=lab)
            for xi, vi in zip(x + off, v):
                ax.text(xi, vi + 0.012, f"{vi:.2f}", ha="center", fontsize=10.5, color=INK2)
        ax.set_xticks(x, [s.replace("-", "–") for s in leads])
        ax.set_ylim(0, 0.85)
        ax.set_title(title, fontsize=13)
        ax.grid(axis="x", visible=False)
    axs[0].legend(loc="upper left", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Evento = viento rápido V ≥ 550 km/s. Ridge, test 2021-04 → 2025-03. Fuente: metrics/events.csv de x3_insitu y x3_kmunet.")
    fig.savefig(out / "f07_events.png")


def f08_attribution_map(R, comp, out):
    c = pd.read_csv(Path(R) / RUNS / "x3d_kmunet_cmt/attribution/coef_cmt_kmunet.csv").set_index("lead_h")
    offs = np.array([float(s.split("cmt")[1].rstrip("d")) for s in c.columns])
    v = np.abs(c.to_numpy()).max()
    fig, ax = plt.subplots(figsize=(11, 5.2))
    step = 0.5
    edges_x = np.r_[offs - step / 2, offs[-1] + step / 2]
    edges_y = np.r_[c.index.to_numpy() - 0.5, c.index.max() + 0.5]
    m = ax.pcolormesh(edges_x, edges_y, c.to_numpy(), cmap="RdBu_r", vmin=-v, vmax=v, shading="flat")
    for T in (2, 3, 4, 5):
        L = np.array([1, 72])
        ax.plot(L / 24 - T, L, color=INK, lw=1, ls=(0, (4, 3)))
        ax.text(72 / 24 - T, 74, f"{T} d", ha="center", fontsize=11, color=INK)
    ax.set_xlabel("Paso del agujero por el meridiano central, relativo a t0 (días)")
    ax.set_ylabel("Lead (h)")
    ax.set_ylim(0.5, 72.5)
    ax.set_yticks([1, 12, 24, 36, 48, 60, 72])
    ax.grid(False)
    cb = fig.colorbar(m, ax=ax, pad=0.02)
    cb.set_label("Coeficiente Ridge (km/s por 1 desvío del área)", color=INK2)
    cb.outline.set_visible(False)
    ax.text(0.01, 1.08, "Líneas: tiempo de tránsito Sol → L1. Rojo = sube el pronóstico; azul = lo baja.",
            transform=ax.transAxes, fontsize=11.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "x3d_kmunet_cmt (Ridge, features estandarizadas). Es atribución, no causalidad: el control físico es que el máximo caiga en un tránsito de 3–4 d. Fuente: attribution/coef_cmt_kmunet.csv.")
    fig.savefig(out / "f08_attribution_map.png")


def f09_contrib_by_speed(R, comp, out):
    d = pd.read_csv(Path(R) / RUNS / "x3d_kmunet_cmt/attribution/contrib_by_speed.csv")
    bias = metric(R, "x3d_kmunet_cmt", "by_speed").query("split == 'test' and model == 'ridge'").set_index("bin").bias
    order = [b for b in d.V_obs.unique()]
    lab = {b: b.replace("700-2000", "≥700").replace("0-350", "<350").replace("-", "–") for b in order}
    lab[order[-1]] = "llegada*"
    x = np.arange(len(order)) + np.array([0] * (len(order) - 1) + [0.6])
    w = 0.26
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for k, (L, col) in enumerate(zip(["1-24", "25-48", "49-72"], SEQ3)):
        v = d[d.leads == L].set_index("V_obs").loc[order, "image_contrib_mean"].to_numpy()
        ax.bar(x + (k - 1) * (w + 0.02), v, width=w, color=col, label=f"{L.replace('-', '–')} h")
    for i in (len(order) - 2, len(order) - 1):
        v = d[(d.leads == "49-72") & (d.V_obs == order[i])].image_contrib_mean.iloc[0]
        ax.text(x[i] + (w + 0.02), v + 1.2, f"+{v:.0f}", ha="center", fontsize=11.5, color=INK, fontweight="bold")
    ax.axhline(0, color=INK2, lw=1.2)
    ax.set_xticks(x, [lab[b] for b in order])
    ax.set_xlabel("Velocidad observada (km/s)")
    ax.set_ylabel("Aporte medio de las imágenes (km/s)")
    ax.grid(axis="x", visible=False)
    ax.legend(title="Lead", loc="upper left", fontsize=11.5, title_fontsize=11.5)
    b700 = bias.loc["700-2000"]
    ax.text(0.99, 0.06, f"Dirección correcta, pero tímido:\ncon V ≥ 700 el modelo sigue {b700:+.0f} km/s por debajo".replace("-", "−"),
            transform=ax.transAxes, ha="right", fontsize=12, color=INK,
            bbox=dict(boxstyle="round,pad=0.4", fc="#F3F1EC", ec="none"))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "* Llegada de viento rápido: V ≥ 550 km/s con V(t0) < 450. Aporte exacto = Σ coeficiente × feature de imagen (x3d_kmunet_cmt, test). Fuente: attribution/contrib_by_speed.csv.")
    fig.savefig(out / "f09_contrib_by_speed.png")


def f10_blend_weights(R, comp, out):
    rows = [("v4 + kmunet (candidata)", "blend[ensemble|x3_kmunet:ridge]", MIX, "o"),
            ("v4 + vote_cmt", "blend[ensemble|x3d_vote_cmt:ridge]", ALT, "s")]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for lab, cand, c, mk in rows:
        w = np.array(parse_weights(cmp_row(comp, cand, "v4_insitu:ensemble")["extra"]))
        img = 100 * (1 - w)
        ax.plot(x, img, color=c, lw=2.4, marker=mk, ms=9, mec="white", mew=2)
        dy = 2.2 if c == ALT else -4.8
        for xi, yi in zip(x, img):
            ax.text(xi, yi + dy, f"{yi:.0f} %", ha="center", fontsize=11.5, color=INK2)
        ax.text(2.12, img[-1], lab, va="center", fontsize=12, color=INK)
    ax.set_xticks(x, ["1–24 h", "25–48 h", "49–72 h"])
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(0, 65)
    ax.set_ylabel("Peso del Ridge con imágenes (1 − w)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f} %"))
    ax.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    note(fig, "Pronóstico = w × ensemble v4 + (1 − w) × Ridge con imágenes; w por tramo,\nelegido en validación 2017–2020. Fuente: comparisons.csv (blend_runs.py).")
    fig.savefig(out / "f10_blend_weights.png")


def _test_vs_holdout(ax, pairs, xlim):
    """pairs: list of (label, test_dict, holdout_dict). Two markers per row."""
    for i, (lab, t, h) in enumerate(pairs):
        y = -i
        for d, c, mk, dy in [(t, MUTED, "o", 0.16), (h, MIX, "D", -0.16)]:
            ax.plot([d["lo"], d["hi"]], [y + dy, y + dy], color=c, lw=2.2, solid_capstyle="round")
            ax.scatter([d["rel"]], [y + dy], s=80, marker=mk, zorder=3,
                       facecolor=c if d["better"] else "white", edgecolor=c, linewidth=2)
            ax.text(xlim[1], y + dy, f"{pct(d['rel'])}   {d['won']}/{d['n']}", ha="right", va="center",
                    fontsize=11.5, color=INK if d["better"] else INK2, fontweight="bold" if d["better"] else "normal")
    ax.set_yticks([-i for i in range(len(pairs))], [p[0] for p in pairs])
    ax.set_ylim(-len(pairs) + 0.45, 0.55)
    ax.set_xlim(*xlim)
    ax.axvline(0, color=INK2, lw=1.2)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=12.5, labelcolor=INK)
    ax.xaxis.set_major_formatter(PCT_AXIS)
    h = [Line2D([], [], marker="o", ls="-", lw=2, color=MUTED, ms=8, label="test (16 bloques)"),
         Line2D([], [], marker="D", ls="-", lw=2, color=MIX, ms=8, label="holdout (6 bloques, una vez)"),
         Line2D([], [], marker="o", ls="", ms=8, mfc=INK2, mec=INK2, label="relleno = mejora significativa")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=11.5, columnspacing=1.6)


def f11_test_vs_holdout(R, comp, out):
    ref = "v4_insitu:ensemble"
    items = [("Mezcla v4 + kmunet", "blend[ensemble|x3_kmunet:ridge]"),
             ("Mezcla v4 + vote_cmt", "blend[ensemble|x3d_vote_cmt:ridge]"),
             ("Ridge kmunet solo", "x3_kmunet:ridge"),
             ("Ridge vote_cmt solo", "x3d_vote_cmt:ridge")]
    pairs = [(lab, cmp_row(comp, c, ref), cmp_row(comp, c, ref, split="holdout")) for lab, c in items]
    fig, ax = plt.subplots(figsize=(11.5, 5.3))
    _test_vs_holdout(ax, pairs, xlim=(-14, 30))
    ax.set_xlabel("Cambio de TIMSE_90d vs ensemble v4 (todos los leads, IC 95 %)   ← mejor · peor →")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Candidatas y pesos fijados antes de mirar el holdout (2025-07 → hoy). Fuente: comparisons.csv (blend_runs.py --holdout, 24 oct).")
    fig.savefig(out / "f11_test_vs_holdout.png")


def f12_holdout_blocks(R, comp, out):
    d = SCREEN["holdout_blocks"].copy()
    x = np.arange(len(d))
    w = 0.36
    fig, ax = plt.subplots(figsize=(12, 4.9))
    ax.bar(x - w / 2 - 0.01, d.rel_mix_kmunet, width=w, color=MIX, label="mezcla v4 + kmunet")
    ax.bar(x + w / 2 + 0.01, d.rel_mix_vote_cmt, width=w, color=ALT, label="mezcla v4 + vote_cmt")
    for xi, v in zip(x - w / 2, d.rel_mix_kmunet):
        ax.text(xi, v + (0.6 if v >= 0 else -0.6), pct(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=11, color=INK)
    ax.axhline(0, color=INK2, lw=1.2)
    mes = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
    lab = [f"{mes[pd.Timestamp(s).month - 1]} {pd.Timestamp(s).year}" for s in d.block_start]
    lab[0] += "\n(parcial)"
    lab[-1] += "\n(en curso)"
    lab[2] += "\n(CME)"
    ax.set_xticks(x, lab)
    ax.set_ylim(-18, 16)
    for xi, v in zip(x, d.v4):
        ax.text(xi, 14.2, f"v4: {v:,.0f}", ha="center", fontsize=10.5, color=INK2)
    ax.set_ylabel("Cambio de TIMSE vs v4 en el bloque")
    ax.yaxis.set_major_formatter(PCT_AXIS)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=11.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Bloques de 90 d por fecha de inicio; arriba, TIMSE del ensemble v4 en cada bloque. Fuente: salida de blend_runs.py --holdout (24 oct).")
    fig.savefig(out / "f12_holdout_blocks.png")


def f13_x3b_families(R, comp, out):
    fams = [("Ridge", "ridge"), ("XGBoost", "xgb"), ("Red", "nn"), ("Ensemble", "ensemble")]
    x = np.arange(len(fams))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, (lab, m) in enumerate(fams):
        r = cmp_row(comp, f"x3d_kmunet_cmt:{m}", f"x3_insitu:{m}")
        a, b = r["timse_ref"], r["timse_cand"]
        ax.bar(i - w / 2 - 0.01, a, width=w, color=REF, label="sin imágenes" if i == 0 else None)
        ax.bar(i + w / 2 + 0.01, b, width=w, color=IMG, label="con imágenes (kmunet_cmt)" if i == 0 else None)
        ax.text(i - w / 2, a + 60, f"{a:,.0f}", ha="center", fontsize=10.5, color=INK2)
        ax.text(i + w / 2, b + 60, f"{b:,.0f}", ha="center", fontsize=10.5, color=INK2)
        ax.text(i, max(a, b) + 420, pct(r["rel"]), ha="center", fontsize=13, fontweight="bold" if r["better"] else "normal", color=INK)
    ax.set_xticks(x, [f[0] for f in fams])
    ax.set_ylim(6000, 9300)
    ax.set_ylabel("TIMSE_90d en test")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.1f}K"))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=11.5, ncol=2, bbox_to_anchor=(1, 1.13))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    note(fig, "Eje desde 6K para ver las diferencias. Todos los leads, test 2021-04 → 2025-03. Fuente: comparisons.csv (x3d_kmunet_cmt vs x3_insitu).")
    fig.savefig(out / "f13_x3b_families.png")


def f14_k_factor(R, comp, out):
    kv = np.array(SCREEN["k_values"])
    cur = SCREEN["k_curves"]
    show = kv <= 2.0
    fig, ax = plt.subplots(figsize=(10, 4.7))
    for (run, L), col in zip([("x3d_vote_cmt", "1-24"), ("x3d_vote_cmt", "25-48"), ("x3d_vote_cmt", "49-72")], SEQ3):
        y = np.array(cur[(run, L)]) / cur[(run, L)][2]
        ax.plot(kv[show], y[show], color=col, lw=2.4, marker="o", ms=7, mec="white", mew=1.5)
        ax.text(2.06, y[show][-1] + (0.012 if L == "1-24" else 0), f"vote_cmt {L.replace('-', '–')} h", fontsize=11.5, color=INK, va="center")
    y = np.array(cur[("x3_kmunet", "49-72")]) / cur[("x3_kmunet", "49-72")][2]
    ax.plot(kv[show], y[show], color=MUTED, lw=2, ls=(0, (4, 3)), marker="o", ms=6, mec="white")
    ax.annotate("x3_kmunet 49–72 h (170 features):\nmínimo en k = 1.5, pero en test +1.3 %", xy=(1.5, y[3]), xytext=(1.12, 0.905),
                fontsize=11, color=INK2, va="top", arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    ax.axvline(1, color=INK2, lw=1.2)
    ax.text(0.97, 1.47, "k = 1: el modelo tal cual", fontsize=11.5, color=INK2, ha="right")
    ax.set_xlim(-0.08, 2.6)
    ax.set_ylim(0.82, 1.5)
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.set_xlabel("Factor k que multiplica el aporte de las imágenes (0 = sin imágenes)")
    ax.set_ylabel("TIMSE_90d en validación / valor con k = 1")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Validación 2017–2020. Con k = 3 y 4 el TIMSE sube a 1.4–4.3× (no se muestran). Fuente: salida de amplify_images.py (24 oct).")
    fig.savefig(out / "f14_k_factor.png")


def f15_dead_ends(R, comp, out):
    rows = [
        dict(label="Historia 2000–16 + imágenes (X3a)\nvs v4 Ridge", **cmp_row(comp, "x3a_kmunet:ridge", "v4_insitu:ridge")),
        dict(label="Amplificar ×k (k de validación)\nvs k = 1", **cmp_row(comp, "x3_kmunet:ridge_amp", "x3_kmunet:ridge")),
        dict(label="+ fase del ciclo, solo ACE 2000–16\n(v4c vs v4)", **cmp_row(comp, "v4c_insitu:ridge", "v4_insitu:ridge")),
        dict(label="+ fase del ciclo, con imágenes\n(x3f vs x3d_kmunet_cmt)", **cmp_row(comp, "x3f_kmunet_cmt:ridge", "x3d_kmunet_cmt:ridge")),
        dict(label="+ fase del ciclo, solo ACE 2010–16\n(x3f vs x3_insitu)", **cmp_row(comp, "x3f_insitu:ridge", "x3_insitu:ridge")),
    ]
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    forest(ax, rows, xlim=(-9, 10))
    ax.set_xlabel("Cambio de TIMSE_90d vs su referencia (Ridge, todos los leads, IC 95 %)   ← mejor · peor →")
    verdict_legend(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    note(fig, "Test 2021-04 → 2025-03 (16 bloques). Fase del ciclo = SSN y F10.7 mensuales hacia atrás. Fuente: comparisons.csv.")
    fig.savefig(out / "f15_dead_ends.png")


def f16_holdout_diagnosis(R, comp, out):
    pairs = [
        ("Solo ACE 2010–16 vs solo ACE 2000–16\n(x3_insitu vs v4 Ridge)",
         paired_from_blocks(R, ("x3_insitu", "ridge"), ("v4_insitu", "ridge")),
         cmp_row(comp, "x3_insitu:ridge", "v4_insitu:ridge", split="holdout")),
        ("Imágenes kmunet vs sin imágenes\n(ambos 2010–16)",
         cmp_row(comp, "x3_kmunet:ridge", "x3_insitu:ridge"),
         cmp_row(comp, "x3_kmunet:ridge", "x3_insitu:ridge", split="holdout")),
        ("Imágenes vote_cmt vs sin imágenes\n(ambos 2010–16)",
         cmp_row(comp, "x3d_vote_cmt:ridge", "x3_insitu:ridge"),
         cmp_row(comp, "x3d_vote_cmt:ridge", "x3_insitu:ridge", split="holdout")),
    ]
    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    _test_vs_holdout(ax, pairs, xlim=(-16, 26))
    ax.set_xlabel("Cambio de TIMSE_90d (Ridge, todos los leads, IC 95 %)   ← mejor · peor →")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Solo diagnóstico: no se eligió nada con el holdout. Fila 1 en test recalculada desde metrics/blocks.csv; el resto de comparisons.csv.")
    fig.savefig(out / "f16_holdout_diagnosis.png")


def f17_unet_training(R, comp, out):
    h = pd.DataFrame(json.load(open(Path(R) / "km_unet/unet.pt.json"))["history"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    a.plot(h.epoch, h.loss, color=MUTED, lw=2.2)
    a.set_title("Loss de entrenamiento (BCE + Dice)", fontsize=13)
    a.set_xlabel("Época")
    b.plot(h.epoch, h.val_iou, color=IMG, lw=2.2)
    best = h.val_iou.idxmax()
    b.scatter([h.epoch[best]], [h.val_iou[best]], s=70, color=IMG, edgecolor="white", linewidth=2, zorder=3)
    b.text(h.epoch[best] + 1.2, h.val_iou[best], f"mejor {h.val_iou[best]:.2f} (época {h.epoch[best]}, la que se guarda)", ha="left", va="center", fontsize=11.5, color=INK)
    b.set_title("IoU en validación 2017–2020", fontsize=13)
    b.set_xlabel("Época")
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "U-Net 1.94 M parámetros, 40 épocas en ~10 min (L40S). Fuente: km_unet/unet.pt.json.")
    fig.savefig(out / "f17_unet_training.png")


FIGURES = {f.__name__.split("_")[0]: f for f in [
    f01_timse_ladder, f02_extractors_iou, f03_qc_panel, f04_x3_forest, f05_gain_by_lead, f06_bias_by_speed,
    f07_events, f08_attribution_map, f09_contrib_by_speed, f10_blend_weights, f11_test_vs_holdout,
    f12_holdout_blocks, f13_x3b_families, f14_k_factor, f15_dead_ends, f16_holdout_diagnosis, f17_unet_training]}


def default_results():
    try:
        from swp.paths import RESULTS
        return Path(RESULTS)
    except Exception:
        return Path(os.environ.get("SWP_RESULTS", "~/orcd/pool/fdl/results")).expanduser()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=None, help="results dir (default: $SWP_RESULTS)")
    p.add_argument("--out", type=Path, default=None, help="output dir (default: <results>/figures/x3)")
    p.add_argument("--only", default="", help="comma-separated figure ids, e.g. f04,f11")
    a = p.parse_args(argv)
    R = a.results or default_results()
    out = a.out or R / "figures" / "x3"
    out.mkdir(parents=True, exist_ok=True)
    setup_style()
    comp = load_comparisons(R)
    ids = [s.strip() for s in a.only.split(",") if s.strip()] or list(FIGURES)
    for fid in ids:
        try:
            FIGURES[fid](R, comp, out)
            print(f"ok    {fid}")
        except Exception as e:  # keep going: one missing input should not block the rest
            print(f"FAIL  {fid}: {type(e).__name__}: {e}")
        plt.close("all")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
