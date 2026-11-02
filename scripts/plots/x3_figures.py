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
        # blend_runs.py --c --holdout, 24 Oct 19 h (second, declared look): v4 + kmunet + attn
        "rel_mix3_kmunet": [2.5, -0.5, 25.3, 13.4, -18.8, 6.7],
    }),
    # From claude/experimentos_fdl.md §4 (printed by blend_runs.py / compare_runs.py, 24-25 Oct).
    # Each entry: rel, lo, hi in %, won, n, verdict.
    "three_way_weights": {  # validation 2017-2020, A = ensemble v4, B = Ridge x3_kmunet, C = attn (X5c)
        "1-24": (0.75, 0.25, 0.00), "25-48": (0.25, 0.35, 0.40), "49-72": (0.10, 0.40, 0.50)},
    "vs_v4": {  # all leads, vs ensemble v4
        ("mix2_kmunet", "test"): (-4.9, -7.6, -2.3, 15, 16, "better"),
        ("mix2_kmunet", "holdout"): (-1.75, -7.4, 4.1, 4, 6, "tie"),
        ("mix3_kmunet", "test"): (-5.85, -9.7, -2.2, 14, 16, "better"),
        ("mix3_kmunet", "holdout"): (4.8, -6.1, 15.2, 2, 6, "tie"),
        ("ridge_kmunet", "test"): (-3.0, -9.1, 3.2, 9, 16, "tie"),
        ("ridge_kmunet", "holdout"): (9.2, -4.6, 23.0, 1, 6, "tie"),
        ("attn", "holdout"): (20.7, 4.2, 36.1, 1, 6, "worse"),
    },
    "x5c_diag": {  # transformer, holdout diagnosis (24 Oct) and test
        ("attn_vs_attn1", "test"): (-3.6, -6.9, -0.5, 11, 16, "better"),
        ("attn_vs_attn1", "holdout"): (-1.9, -10.6, 6.4, 3, 6, "tie"),
        ("attn1_vs_nn_v4", "holdout"): (19.7, 12.9, 26.2, 0, 6, "worse"),
    },
    # attn_ablation.py (test): damage when a token group is broken, all leads; attention share at 48 h.
    "x5c_groups": pd.DataFrame({
        "group": ["Tabla in-situ", "ACE reciente (168 h)", "Rotación 27 d", "Rotación 54 d",
                  "Agujeros (meridiano)", "AIA global"],
        "attn48": [1.0, 36.1, 25.7, 25.0, 11.3, 1.0],
        "uniform": [1.1, 30.4, 21.7, 21.7, 23.9, 1.1],
        "abl": [114.8, 0.9, 1.3, 0.5, 3.7, 1.0],
        "abl_lo": [96.9, -1.6, 0.1, -0.7, 1.5, -0.2],
        "abl_hi": [132.3, 3.1, 2.7, 1.7, 6.0, 2.3],
    }),
    "x5c_no_images": (6.9, 4.5, 9.2, 14, 16),
    # blend_runs.py --alt / --alt-pair / --calib (test, 16 blocks): vs the previous candidate v4 + x3_kmunet
    "vs_candidate": [
        ("Compresión en v4 y en el Ridge\n(v4h + x3h_kmunet)", -0.6, -1.0, -0.2, 12, 16, "better"),
        ("Compresión solo en el Ridge\n(v4 + x3h_kmunet)", -0.4, -0.7, -0.05, 12, 16, "better"),
        ("Sin features de HMI\n(v4 + x3_kmunet_nomag)", 0.1, -0.9, 1.1, 6, 16, "tie"),
        ("Idea C: × latitud de la Tierra\n(v4 + x3c_kmunet_lat)", 0.9, -0.8, 2.5, 6, 16, "tie"),
        ("Idea C: × latitud y |B_r|\n(v4 + x3c_kmunet_latb)", 0.03, -1.6, 1.7, 8, 16, "tie"),
        ("Calibración lineal por tramo\n(X6-lite)", -0.4, -2.6, 1.9, 11, 16, "tie"),
    ],
    # X3h: v4h_insitu vs v4_insitu (test)
    "x3h_families": [
        ("Ridge", 7927, 7907, -0.4, -0.9, 0.1, 10, 16, "tie"),
        ("XGBoost", 8113, 8089, -0.4, -0.7, -0.1, 12, 16, "better"),
        ("Red", 7846, 7819, -1.0, -1.8, -0.2, 10, 16, "better"),
        ("Ensemble", 7744, 7727, -0.5, -1.0, -0.1, 10, 16, "better"),
    ],
    "candidate_timse": 7261,  # v4h + x3h_kmunet, test TIMSE_90d mean
    # X9 (25 Oct): weight of v4 per lead range chosen on each validation period
    "x9_weights": {
        "Val 2017–2020 (candidata)": (0.75, 0.60, 0.55),
        "Val 2022–2023, mezcla vieja": (0.45, 0.20, 0.30),
        "Val 2022–2023, mezcla nueva": (0.25, 0.10, 0.05),
    },
    "x9_ridge_holdout": [  # Ridge with images alone vs v4, holdout
        ("Ridge kmunet entrenado 2010–2016\nvs v4", 9.2, -4.6, 23.0, 1, 6, "tie"),
        ("Ridge kmunet entrenado hasta 2022-06\nvs v4_all", 1.8, -8.8, 8.8, 2, 6, "tie"),
    ],
    # scripts/aia/nrt_parity.py (24 Oct, 60 hours Sep-Oct 2026): NRT vs final, in sd of 2010-2016
    "nrt_features": pd.DataFrame({
        "feature": ["kmunet: área total", "kmunet: área ±15° del meridiano", "kmunet: latitud ±30°",
                    "kmunet: 12 franjas de longitud", "Brillo medio 193 Å", "ca: área total", "vote: área total"],
        "mean": [0.003, 0.006, 0.004, 0.007, 0.005, 0.037, 0.025],
        "max": [0.012, 0.028, 0.026, 0.078, 0.019, 0.218, 0.167],
    }),
    "nrt_forecast_change_max": (0.4, 0.5, 0.8),  # km/s, 1-24 / 25-48 / 49-72 h
    "nrt_iou": (0.989, 0.964),  # median, minimum
    # ---- 25-29 Oct (catalog of 29 Oct, sections 3 and 4) ----------------------------------------
    # X3e-2 regime: blend_runs.py --regime --regime-max 1 --blocks (25 Oct), vs the blend without regime
    "regime": {
        "timse": 7013, "vs_cand": (-2.95, -5.6, -0.4, 12, 16, "better"),
        "auc": pd.DataFrame({"lead": [6, 12, 24, 36, 48, 60, 72],
                             "val": [0.987, 0.975, 0.941, 0.921, 0.901, 0.906, 0.890],
                             "test": [0.970, 0.941, 0.871, 0.827, 0.803, 0.785, 0.775]}),
        # per test block: TIMSE v4h ensemble / candidate (no regime) / candidate + regime
        "blocks": pd.DataFrame({
            "block_start": ["2021-03-11", "2021-06-09", "2021-09-07", "2021-12-06", "2022-03-06", "2022-06-04",
                            "2022-09-02", "2022-12-01", "2023-03-01", "2023-05-30", "2023-08-28", "2023-11-26",
                            "2024-02-24", "2024-05-24", "2024-08-22", "2024-11-20"],
            "v4h": [5376, 3109, 9494, 6222, 4605, 5437, 7656, 10281, 6902, 6112, 11125, 6165, 23979, 4510, 6199, 6455],
            "cand": [5243, 3116, 8942, 5749, 4450, 5140, 7582, 8606, 7385, 6065, 9361, 6096, 22510, 4193, 6034, 5707],
            "reg": [4892, 3120, 8788, 5353, 4368, 4924, 7496, 7448, 7265, 5941, 8030, 6568, 22052, 4261, 6212, 5495]}),
    },
    # X3e-2 false alarms (26 Oct; alarm p >= 0.5, event V >= 550; includes the partial block 2025-02-18)
    "regime_events": pd.DataFrame({"lead": [24, 48, 72], "pod": [0.29, 0.15, 0.07], "far": [0.28, 0.37, 0.49],
                                   "false_alarms": [45, 34, 28], "timing": [98, 82, 68]}),
    # exact decomposition of the TIMSE change per block, % of the blend's TIMSE, by observed V
    "regime_decomp": pd.DataFrame({
        "block_start": ["2021-03-11", "2021-06-09", "2021-09-07", "2021-12-06", "2022-03-06", "2022-06-04",
                        "2022-09-02", "2022-12-01", "2023-03-01", "2023-05-30", "2023-08-28", "2023-11-26",
                        "2024-02-24", "2024-05-24", "2024-08-22", "2024-11-20", "2025-02-18"],
        "total": [-6.69, 0.14, -1.73, -6.90, -1.86, -4.21, -1.13, -13.46, -1.62, -2.04, -14.21, 7.74, -2.03, 1.61, 2.94, -3.71, -4.86],
        "slow": [4.19, 6.68, 2.14, 1.41, 2.29, 3.03, 1.43, 0.87, 1.01, 2.09, 0.67, 2.39, 0.52, 4.13, 3.25, 4.24, 1.90],
        "mid": [-0.25, -1.17, 0.07, 1.22, 1.05, 1.83, 1.23, -0.03, 1.45, -0.58, 0.06, 2.56, -0.04, -0.79, 0.09, 8.01, 1.50],
        "fast": [-10.63, -5.37, -3.94, -9.53, -5.20, -9.07, -3.79, -14.30, -4.08, -3.55, -14.93, 2.79, -2.51, -1.73, -0.41, -15.96, -8.26]}),
    # Weekend refinements against the candidate v4h + x3h (26 Oct)
    "weekend": [
        ("vs la mezcla v4h + x3h (7,261)", None),
        ("Régimen de viento rápido, λ ≤ 1 (X3e-2)", (-2.95, -5.6, -0.4, 12, 16, "better")),
        ("OMNI: v4 entrenado desde 1973 (X10)", (-1.3, -2.6, 0.1, 12, 16, "tie")),
        ("Stacking de 4 miembros por tramo", (-0.2, -0.7, 0.3, 9, 16, "tie")),
        ("Densidad relativa a su media de 27 d (X3i)", (0.3, -0.15, 0.9, 7, 16, "tie")),
        ("Pesos suavizados en el lead", (0.12, 0.01, 0.23, 6, 16, "worse")),
        ("vs la mezcla + régimen (7,013)", None),
        ("OMNI + régimen", (-0.75, -1.9, 0.4, 10, 16, "tie")),
    ],
    # X10: median ACE/OMNI density ratio per year (overlap 2000-2016)
    "omni_density": pd.DataFrame({"year": list(range(2000, 2017)),
                                  "ratio": [0.86, 0.833, 0.782, 0.735, 0.629, 0.578, 0.600, 0.607, 0.512, 0.424,
                                            0.407, 0.385, 0.419, 0.681, 0.768, 0.745, 0.736]}),
    # X10: per test block TIMSE, OMNI blend / candidate without regime
    "omni_blocks": pd.DataFrame({
        "block_start": ["2021-03", "2021-06", "2021-09", "2021-12", "2022-03", "2022-06", "2022-09", "2022-12",
                        "2023-03", "2023-05", "2023-08", "2023-11", "2024-02", "2024-05", "2024-08", "2024-11"],
        "omni": [5283, 3241, 8817, 5329, 4312, 4941, 7359, 8588, 7155, 6061, 8968, 5994, 22491, 4307, 6139, 5604],
        "cand": [5243, 3116, 8942, 5749, 4450, 5140, 7582, 8606, 7385, 6065, 9361, 6096, 22510, 4193, 6034, 5707]}),
    # X7 (26 Oct): change vs the ideal candidate (7,013), all leads / leads 1-24; verdict on all leads
    "x7_ace_gaps": [("1 h (la latencia\nen vivo, sin relleno)", 0.80, 4.65, "tie"), ("2 h", 3.32, 15.25, "worse"),
                    ("6 h", 9.75, 41.1, "worse"), ("12 h", 18.36, 76.1, "worse"), ("24 h", 35.87, 142.8, "worse")],
    "x7_images": [("Imagen 6 h más vieja", 0.39, 0.17, "tie"), ("Imagen 12 h más vieja", 1.26, 0.56, "tie"),
                  ("Imagen 24 h más vieja", 3.72, 1.56, "worse"), ("Sin HMI\n(features vacías)", 0.75, 0.26, "tie"),
                  ("Sin imágenes AIA\n(v4h solo)", 9.50, 3.30, "worse")],
    # X7 rtsw fill (26 Oct): change vs the ideal candidate, all leads / leads 1-24
    "x7_fill": [("Sin la última hora\n(como llega en vivo)", 0.80, 4.65), ("Relleno rtsw exacto", 0.39, 0.64),
                ("Relleno con error ±5 km/s", 0.81, 1.47), ("Relleno con error ±10 km/s", 1.70, 3.20),
                ("Reentrenar con latencia 2 h", 1.71, 5.12)],
    # X7b with s8 systems (29 Oct): TIMSE_90d by ACE hours missing before t0 - 1 h
    "x7b_s8": {
        "gaps": [0, 1, 2, 6, 12, 24],
        ("1-72", "cand_s8"): [7184, 7273, 7508, 7990, 8646, 9832],
        ("1-72", "lag7_s8"): [None, None, None, 7824, 8439, 9384],
        ("1-72", "lag13_s8"): [None, None, None, None, 8292, 9100],
        ("1-24", "cand_s8"): [4324, 4522, 4983, 6044, 7519, 10232],
        ("1-24", "lag7_s8"): [None, None, None, 5624, 7049, 9218],
        ("1-24", "lag13_s8"): [None, None, None, None, 6625, 8586],
    },
    # Share of t0 whose ACE speed is missing g hours in a row up to t0 - 1 h (x7/ and x7_s8/ gap_frequency)
    "gap_freq": pd.DataFrame({
        "period": ["Test", "Test", "Validación", "Validación", "Último año", "Último año"],
        "status": ["status 0", "status ≤ 8", "status 0", "status ≤ 8", "status 0", "status ≤ 8"],
        "g0": [76.8, 89.7, 73.0, 81.6, 79.0, 93.9], "g1": [11.7, 4.3, 11.7, 6.8, 13.2, 3.8],
        "g2_5": [8.9, 4.3, 8.6, 5.6, 7.1, 2.0], "g6_11": [2.2, 1.46, 6.4, 5.76, 0.66, 0.28],
        "g12p": [0.36, 0.25, 0.38, 0.20, 0.06, 0.0]}),  # 12-23 h + >= 24 h
    # Status <= 8 (27 Oct): s8 vs cand (with regime) on three targets; (rel, lo, hi, blocks worse of 16, verdict)
    "s8": [("Status 0 (el objetivo de siempre), 1–72 h", (-0.48, -1.51, 0.54, 7, "tie")),
           ("Status 0, 1–24 h", (-1.07, -2.23, 0.18, 6, "tie")),
           ("Status ≤ 8, 1–72 h", (-0.83, -1.82, 0.18, 6, "tie")),
           ("Status ≤ 8, 1–24 h", (-1.24, -2.37, -0.08, 5, "better")),
           ("Solo horas de status 1–8, 1–72 h", (-2.04, -3.09, -0.93, 5, "better")),
           ("Solo horas de status 1–8, 1–24 h", (-1.95, -3.40, -0.41, 3, "better"))],
    # Shadow run 1 scored against ACE (29 Oct, partial), MAE in km/s, all leads available
    "shadow": pd.DataFrame({"t0": ["27 oct 06 UTC", "27 oct 12 UTC", "27 oct 18 UTC\n(solo 1–48 h)", "Todos"],
                            "model": [37.6, 30.1, 29.3, 32.8], "persistence": [18.9, 41.5, 36.2, 31.3],
                            "recurrence": [89.9, 82.2, 79.2, 84.3]}),
}


def _row(label, t):
    """SCREEN tuple (rel, lo, hi, won, n, verdict) -> forest row dict."""
    rel, lo, hi, won, n, v = t
    return {"label": label, "rel": rel, "lo": lo, "hi": hi, "won": won, "n": n,
            "better": v == "better", "worse": v == "worse"}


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


def pct(x, nd=None):
    """Signed percent; keeps a second decimal only when the value has one (e.g. −1.75 %)."""
    if nd is None:  # literal values like -1.75 keep two decimals; computed floats get one
        nd = 2 if abs(x * 100 - round(x * 100)) < 1e-6 and abs(round(x, 2) - round(x, 1)) > 1e-9 else 1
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
            txt = r.get("right") or f"{pct(r['rel'])}   {r['won']}/{r['n']}"
            ax.text(xlim[1], y, txt, ha="right", va="center",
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
    cand = SCREEN["candidate_timse"]
    alt = SCREEN["vs_candidate"][0]
    reg = SCREEN["regime"]
    items = [("Blend persistencia + recurrencia 27 d", blend, MUTED, ""),
             ("v4: solo ACE (submission del 1 nov)", v4, INK2, f"{pct(100 * v4row.rel_vs_ref)} vs blend · 16/16 bloques"),
             ("v4 + Ridge kmunet (mezcla del 24 oct)", mix["timse_cand"], "#F6CFA9",
              f"{pct(mix['rel'])} vs v4 · {mix['won']}/{mix['n']} bloques"),
             ("v4h + Ridge x3h (compresión, 25 oct)", cand, "#EDA160",
              f"{pct(alt[1])} vs la mezcla del 24 · {alt[4]}/{alt[5]} bloques"),
             ("+ régimen de viento rápido (candidata)", reg["timse"], MIX,
              f"{pct(reg['vs_cand'][0], 2)} vs sin régimen · {reg['vs_cand'][3]}/{reg['vs_cand'][4]} bloques")]
    n = len(items)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for i, (lab, v, c, t) in enumerate(items):
        ax.barh(-i, v, height=0.52, color=c)
        ax.text(v + 120, -i, f"{v:,.0f}", va="center", fontsize=15, fontweight="bold", color=INK)
        if t:
            ax.text(v + 1250, -i, t, va="center", fontsize=12.5, color=INK2)
    ax.set_yticks([-i for i in range(n)], [it[0] for it in items])
    ax.set_ylim(-n - 0.6, 0.45)
    ax.set_xlim(0, blend * 1.42)
    ax.set_xlabel("TIMSE_90d en test (menor es mejor)")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0"))
    ax.text(80, -n + 0.5 - 0.8, f"Holdout de la mezcla del 24 oct (6 bloques): vs v4 {pct(ho['rel'], 2)} "
            f"[{pct(ho['lo'])}, {pct(ho['hi'])}], {ho['won']}/{ho['n']}",
            ha="left", va="center", fontsize=12, color=INK,
            bbox=dict(boxstyle="round,pad=0.4", fc="#FBEFE3", ec="none"))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    note(fig, "Test 2021-04 → 2025-03 (16 bloques de 90 d). Fuente: leaderboard.csv, comparisons.csv y, para compresión y régimen, catálogo §4 (25–26 oct).")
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
            if d is None:
                ax.text(xlim[1], y + dy, "IC no disponible", ha="right", va="center", fontsize=11, color=MUTED)
                continue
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
         Line2D([], [], marker="D", ls="-", lw=2, color=MIX, ms=8, label="holdout (6 bloques)"),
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
        ("Transformer sin imágenes vs red v4\n(X5c, attn1)", None,
         _row("", SCREEN["x5c_diag"][("attn1_vs_nn_v4", "holdout")])),
        ("Transformer con vs sin imágenes\n(X5c, attn vs attn1)",
         _row("", SCREEN["x5c_diag"][("attn_vs_attn1", "test")]),
         _row("", SCREEN["x5c_diag"][("attn_vs_attn1", "holdout")])),
    ]
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    _test_vs_holdout(ax, pairs, xlim=(-16, 40))
    ax.set_xlabel("Cambio de TIMSE_90d (todos los leads, IC 95 %)   ← mejor · peor →")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Solo diagnóstico. Filas 1–3: Ridge (fila 1 en test recalculada desde blocks.csv). Filas 4–5: transformer X5c (catálogo §4; test de la fila 4: +2.4 %, IC no impreso).")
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


def f18_three_way(R, comp, out):
    """Three-way blend (v4 + Ridge + transformer): weights and test vs holdout against v4."""
    W = SCREEN["three_way_weights"]
    V = SCREEN["vs_v4"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1, 1.6]})
    cols = [("v4", "#5A6270"), ("Ridge kmunet", IMG), ("Transformer", "#F2B98A")]
    x = np.arange(3)
    bottom = np.zeros(3)
    for k, (lab, c) in enumerate(cols):
        v = np.array([W[t][k] for t in ["1-24", "25-48", "49-72"]])
        a.bar(x, v, bottom=bottom, width=0.6, color=c, label=lab, edgecolor="white", linewidth=2)
        for xi, vi, bi in zip(x, v, bottom):
            if vi >= 0.1:
                a.text(xi, bi + vi / 2, f"{vi:.2f}", ha="center", va="center", fontsize=11.5,
                       color="#0B1D3A" if c == "#F2B98A" else "white", fontweight="bold")
        bottom += v
    a.set_xticks(x, ["1–24 h", "25–48 h", "49–72 h"])
    a.set_ylim(0, 1.0)
    a.set_ylabel("Peso en la mezcla")
    a.set_title("Pesos elegidos en validación", fontsize=13.5)
    a.grid(axis="x", visible=False)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=11)
    pairs = [("Mezcla de dos\n(v4 + Ridge kmunet)", _row("", V[("mix2_kmunet", "test")]), _row("", V[("mix2_kmunet", "holdout")])),
             ("Mezcla de tres\n(+ transformer)", _row("", V[("mix3_kmunet", "test")]), _row("", V[("mix3_kmunet", "holdout")])),
             ("Ridge kmunet solo", _row("", V[("ridge_kmunet", "test")]), _row("", V[("ridge_kmunet", "holdout")])),
             ("Transformer solo (attn)", None, _row("", V[("attn", "holdout")]))]
    _test_vs_holdout(b, pairs, xlim=(-14, 52))
    b.set_title("Contra el ensemble v4", fontsize=13.5)
    b.set_xlabel("Cambio de TIMSE_90d (todos los leads, IC 95 %)")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Transformer solo en test: 0.0 % vs v4 (empate; IC no impreso). Fuente: blend_runs.py --c y --holdout (24 oct), catálogo §3–§4.")
    fig.savefig(out / "f18_three_way.png")


def f19_x5c_ablation(R, comp, out):
    """Transformer X5c: attention share per token group vs damage when the group is broken."""
    d = SCREEN["x5c_groups"].copy()
    nim = SCREEN["x5c_no_images"]
    d.loc[len(d)] = ["Todas las imágenes (quitadas)", np.nan, np.nan, nim[0], nim[1], nim[2]]
    y = np.arange(len(d))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    a.barh(y + 0.18, d.uniform, height=0.34, color="#D9D6CE", label="si fuera uniforme")
    a.barh(y - 0.18, d.attn48, height=0.34, color=IMG, label="atención real (lead 48 h)")
    for yi, v in zip(y - 0.18, d.attn48):
        if np.isnan(v):
            a.text(0.8, yi + 0.18, "— (no es un grupo de tokens)", va="center", fontsize=11, color=MUTED)
            continue
        a.text(v + 0.6, yi, f"{v:.0f} %" if v >= 1 else f"{v:.1f} %", va="center", fontsize=11, color=INK2)
    a.set_yticks(y, d.group)
    a.set_xlim(0, 45)
    a.set_xlabel("Parte de la atención (%)")
    a.set_title("Dónde mira (atención)", fontsize=13.5)
    a.grid(axis="y", visible=False)
    a.legend(loc="lower right", fontsize=11)
    clip = 12
    for yi, (_, r) in zip(y, d.iterrows()):
        v, lo, hi = r.abl, r.abl_lo, r.abl_hi
        sig = lo > 0
        b.barh(yi, min(v, clip), height=0.5, color=IMG if sig else "#B9C9DB")
        if v > clip:
            b.text(clip - 0.2, yi, f"+{v:.0f} % →", va="center", ha="right", fontsize=12, color="white", fontweight="bold")
        else:
            b.plot([max(lo, -2), hi], [yi, yi], color=INK2, lw=1.4)
            b.text(max(hi, v) + 0.3, yi, pct(v), va="center", fontsize=11, color=INK2)
    b.axvline(0, color=INK2, lw=1.2)
    b.set_xlim(-2, clip)
    b.xaxis.set_major_formatter(PCT_AXIS)
    b.set_xlabel("Cuánto empeora el TIMSE_90d al romper el grupo")
    b.set_title("Qué usa de verdad (ablación)", fontsize=13.5)
    b.grid(axis="y", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Transformer X5c, test. Ablación = permutar el grupo entre emisiones; azul fuerte = IC 95 % sobre 0. Fuente: attn_ablation.py y attn_attribution.py (24 oct), catálogo §4.")
    fig.savefig(out / "f19_x5c_ablation.png")


def f20_vs_candidate(R, comp, out):
    """Every refinement tried against the 24 Oct candidate blend (v4 + Ridge kmunet), test."""
    rows = [_row(r[0], r[1:]) for r in SCREEN["vs_candidate"]]
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    forest(ax, rows, xlim=(-3.5, 3.5))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
    ax.set_xlabel("Cambio de TIMSE_90d vs la mezcla v4 + Ridge kmunet (todos los leads, IC 95 %)   ← mejor · peor →")
    verdict_legend(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    note(fig, "Test 2021-04 → 2025-03 (16 bloques); pesos de cada mezcla elegidos en validación 2017–2020. Fuente: blend_runs.py --alt / --alt-pair / --calib, catálogo §4.")
    fig.savefig(out / "f20_vs_candidate.png")


def f21_compression(R, comp, out):
    """X3h: adding compression features of ACE to each model family of v4 (v4h vs v4), test."""
    rows = [_row(f"{r[0]}  ({r[1]:,} → {r[2]:,})", r[3:]) for r in SCREEN["x3h_families"]]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    forest(ax, rows, xlim=(-2.5, 1.5))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.set_xlabel("Cambio de TIMSE_90d al agregar compresión (v4h vs v4)   ← mejor · peor →")
    verdict_legend(ax)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Test, 16 bloques, todos los leads; entre paréntesis TIMSE_90d sin → con. Fuente: compare_runs.py (25 oct), catálogo §4 X3h.")
    fig.savefig(out / "f21_compression.png")


def f22_more_data(R, comp, out):
    """X9: blend weights depend on the validation period; the Ridge with images generalizes better with more data."""
    W = SCREEN["x9_weights"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.2, 1]})
    x = np.arange(3)
    w = 0.26
    for k, ((lab, v), c) in enumerate(zip(W.items(), [MIX, "#86B6EF", "#104281"])):
        a.bar(x + (k - 1) * (w + 0.02), np.array(v) * 100, width=w, color=c, label=lab)
        for xi, vi in zip(x + (k - 1) * (w + 0.02), v):
            a.text(xi, vi * 100 + 1.5, f"{vi * 100:.0f}", ha="center", fontsize=10.5, color=INK2)
    a.set_xticks(x, ["1–24 h", "25–48 h", "49–72 h"])
    a.set_ylim(0, 90)
    a.set_ylabel("Peso de v4 en la mezcla (%)")
    a.set_title("El peso depende del período de validación", fontsize=13.5)
    a.grid(axis="x", visible=False)
    a.legend(loc="upper right", fontsize=10.5)
    rows = [_row(r[0], r[1:]) for r in SCREEN["x9_ridge_holdout"]]
    forest(b, rows, xlim=(-12, 42))
    b.set_title("Ridge con imágenes solo, en el holdout", fontsize=13.5)
    b.set_xlabel("Cambio de TIMSE_90d vs v4 (IC 95 %)")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "X9: train hasta 2022-06, validación 2022-10 → 2023-12, test 2024-04 → 2025-03. Fuente: catálogo §4 X9 (25 oct).")
    fig.savefig(out / "f22_more_data.png")


def f23_holdout_blocks_mix3(R, comp, out):
    """Holdout block by block: two-way vs three-way blend against v4."""
    d = SCREEN["holdout_blocks"]
    x = np.arange(len(d))
    w = 0.36
    fig, ax = plt.subplots(figsize=(12, 4.9))
    ax.bar(x - w / 2 - 0.01, d.rel_mix_kmunet, width=w, color=MIX, label="mezcla de dos (v4 + Ridge kmunet)")
    ax.bar(x + w / 2 + 0.01, d.rel_mix3_kmunet, width=w, color="#5A6270", label="mezcla de tres (+ transformer)")
    for xi, v in zip(x + w / 2, d.rel_mix3_kmunet):
        ax.text(xi, v + (0.8 if v >= 0 else -0.8), pct(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=11, color=INK)
    ax.axhline(0, color=INK2, lw=1.2)
    mes = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
    lab = [f"{mes[pd.Timestamp(s).month - 1]} {pd.Timestamp(s).year}" for s in d.block_start]
    lab[0] += "\n(parcial)"
    lab[-1] += "\n(en curso)"
    lab[2] += "\n(CME)"
    ax.set_xticks(x, lab)
    ax.set_ylim(-24, 32)
    ax.set_ylabel("Cambio de TIMSE vs v4 en el bloque")
    ax.yaxis.set_major_formatter(PCT_AXIS)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=11.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Holdout por bloque de 90 d. Fuente: blend_runs.py --holdout y --c --holdout (24 oct), catálogo §4.")
    fig.savefig(out / "f23_holdout_blocks_mix3.png")


def f24_nrt_parity(R, comp, out):
    """X7: near-real-time images vs the final archive, features and forecast."""
    d = SCREEN["nrt_features"]
    y = np.arange(len(d))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    a.barh(y, d["max"], height=0.5, color="#B9C9DB", label="máximo")
    a.scatter(d["mean"], y, s=70, color=IMG, edgecolor="white", linewidth=2, zorder=3, label="medio")
    for yi, m in zip(y, d["max"]):
        a.text(m + 0.004, yi, f"{m:.3f}", va="center", fontsize=10.5, color=INK2)
    a.set_yticks(y, d.feature)
    a.set_xlim(0, 0.26)
    a.set_xlabel("Diferencia NRT − final (en desviaciones estándar de 2010–2016)")
    a.set_title("Las features casi no cambian", fontsize=13.5)
    a.grid(axis="y", visible=False)
    a.legend(loc="lower right", fontsize=11)
    iou = SCREEN["nrt_iou"]
    a.text(0.98, 0.42, f"IoU de la máscara kmunet\nNRT vs final: mediana {iou[0]:.3f},\nmínimo {iou[1]:.3f}",
           transform=a.transAxes, ha="right", fontsize=11.5, color=INK, bbox=dict(boxstyle="round,pad=0.4", fc="#F3F1EC", ec="none"))
    v = SCREEN["nrt_forecast_change_max"]
    b.bar(np.arange(3), v, width=0.55, color=IMG)
    for i, vi in enumerate(v):
        b.text(i, vi + 0.03, f"{vi:.1f} km/s", ha="center", fontsize=11.5, color=INK)
    b.set_xticks(np.arange(3), ["1–24 h", "25–48 h", "49–72 h"])
    b.set_ylim(0, 1.2)
    b.set_ylabel("Cambio máximo del pronóstico (km/s)")
    b.set_title("El pronóstico del Ridge tampoco", fontsize=13.5)
    b.grid(axis="x", visible=False)
    b.text(1, 1.08, "Para comparar: el RMSE del modelo es ~78 km/s", ha="center", fontsize=11, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "60 horas de sep–oct 2026; imagen NRT a 60 s de la final. Fuente: nrt_parity.py (24 oct), catálogo §4 X7.")
    fig.savefig(out / "f24_nrt_parity.png")


MES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def _month_labels(starts, sep=" ", short_year=True):
    out = []
    for s in starts:
        t = pd.Timestamp(s)
        out.append(f"{MES[t.month - 1]}{sep}{str(t.year)[2:] if short_year else t.year}")
    return out


def f25_weekend(R, comp, out):
    """Everything tried on 25-26 Oct against the candidate; only the regime correction passes."""
    rows = []
    for lab, t in SCREEN["weekend"]:
        if t is None:
            rows.append({"label": lab, "header": True})
            continue
        r = _row(lab, t)
        r["color"] = IMG
        rows.append(r)
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    forest(ax, rows, xlim=(-6.5, 2.5))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
    ax.set_xlabel("Cambio de TIMSE_90d vs la referencia de cada grupo (todos los leads, IC 95 %)   ← mejor · peor →")
    verdict_legend(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    note(fig, "Test 2021-04 → 2025-03 (16 bloques); pesos y λ elegidos en validación 2017–2020. Pesos suavizados: IC > 0 (peor, 6/16 mejores). Fuente: blend_runs.py, catálogo §3 (25–26 oct).")
    fig.savefig(out / "f25_weekend.png")


def f26_regime(R, comp, out):
    """X3e-2: the fast-wind detector (AUC by lead) and the regime correction block by block."""
    g = SCREEN["regime"]
    auc, b = g["auc"], g["blocks"]
    fig, (a, c) = plt.subplots(1, 2, figsize=(14, 5.0), gridspec_kw={"width_ratios": [1, 1.9]})
    a.plot(auc.lead, auc.val, color=REF, lw=2.4, marker="o", ms=7, label="validación 2017–2020")
    a.plot(auc.lead, auc.test, color=MIX, lw=2.4, marker="o", ms=7, label="test 2021–2025")
    for x, v in zip(auc.lead, auc.test):
        a.text(x, v - 0.017, f"{v:.2f}", ha="center", va="top", fontsize=10.5, color=INK)
    a.set_xticks([6, 12, 24, 36, 48, 60, 72])
    a.set_ylim(0.70, 1.0)
    a.set_xlabel("Lead (h)")
    a.set_ylabel("AUC del detector P(V ≥ 550 km/s)")
    a.set_title("El detector sabe cuándo, sobre todo cerca", fontsize=13.5)
    a.legend(loc="lower left", fontsize=11)
    a.axhline(0.5, color=AXIS)
    rel = (b.reg / b.cand - 1) * 100
    x = np.arange(len(b))
    c.bar(x, rel, width=0.62, color=[IMG if v < 0 else MIX for v in rel])
    for xi, v in zip(x, rel):
        if abs(v) > 3:
            c.text(xi, v + (0.5 if v > 0 else -0.5), pct(v), ha="center", va="bottom" if v > 0 else "top", fontsize=10.5, color=INK)
    c.axhline(0, color=INK2, lw=1.2)
    m = g["vs_cand"]
    c.axhline(m[0], color=IMG, lw=1.2, ls=(0, (4, 3)))
    c.text(-0.4, 8.6, f"media (línea punteada) {pct(m[0], 2)} [{pct(m[1])}, {pct(m[2])}], {m[3]}/{m[4]} bloques",
           ha="left", va="center", fontsize=11.5, color=IMG)
    c.set_xticks(x, _month_labels(b.block_start, "\n"), fontsize=10.5)
    c.set_ylim(-17.5, 10)
    c.yaxis.set_major_formatter(PCT_AXIS)
    c.set_ylabel("Cambio de TIMSE en el bloque")
    c.set_title("Régimen vs la mezcla sin régimen, bloque a bloque (λ ≤ 1)", fontsize=13.5)
    c.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Detector: XGBoost por lead; experto: Ridge entrenado con V ≥ 500 km/s; y' = y + λ·p·(experto − y). Fuente: train_regime.py, blend_runs.py --regime --blocks (25 oct), catálogo §4.")
    fig.savefig(out / "f26_regime.png")


def f27_regime_errors(R, comp, out):
    """Where the regime gains and loses: detection skill by lead and the exact decomposition by observed speed."""
    e, d = SCREEN["regime_events"], SCREEN["regime_decomp"]
    fig, (a, c) = plt.subplots(1, 2, figsize=(14, 5.1), gridspec_kw={"width_ratios": [1, 2]})
    x = np.arange(len(e))
    w = 0.36
    a.bar(x - w / 2 - 0.01, e.pod, width=w, color=IMG, label="POD (detección)")
    a.bar(x + w / 2 + 0.01, e.far, width=w, color=MIX, label="FAR (falsas alarmas)")
    for xi, p, f, t in zip(x, e.pod, e.far, e.timing):
        a.text(xi - w / 2, p + 0.012, f"{p:.2f}", ha="center", fontsize=10.5)
        a.text(xi + w / 2, f + 0.012, f"{f:.2f}", ha="center", fontsize=10.5)
        a.text(xi, 0.70, f"{t} %", ha="center", fontsize=12.5, fontweight="bold", color=INK)
    a.text(1, 0.78, "Falsas alarmas que son error de tiempo\n(hubo viento rápido a ±24 h)", ha="center", fontsize=10.5, color=INK2)
    a.set_xticks(x, [f"{l} h" for l in e.lead])
    a.set_ylim(0, 0.9)
    a.set_title("Detecta poco y avisa a destiempo", fontsize=13.5)
    a.legend(loc="upper left", fontsize=10.5, bbox_to_anchor=(0, 0.66))
    a.grid(axis="x", visible=False)
    xb = np.arange(len(d))
    pos = np.zeros(len(d))
    neg = np.zeros(len(d))
    for col, color, lab in [("slow", MIX, "V < 450 km/s"), ("mid", "#B9C9DB", "450–550"), ("fast", IMG, "V ≥ 550")]:
        v = d[col].to_numpy()
        base = np.where(v >= 0, pos, neg)
        c.bar(xb, v, bottom=base, width=0.66, color=color, label=lab)
        pos += np.where(v >= 0, v, 0)
        neg += np.where(v < 0, v, 0)
    c.scatter(xb, d.total, marker="D", s=34, color=INK, zorder=4, label="cambio total")
    c.axhline(0, color=INK2, lw=1.2)
    lab = _month_labels(d.block_start, "\n")
    lab[-1] += "*"
    c.set_xticks(xb, lab, fontsize=10)
    c.yaxis.set_major_formatter(PCT_AXIS)
    c.set_ylabel("Aporte al cambio de TIMSE (% de la mezcla)")
    c.set_title("Cuesta con viento lento siempre; gana con el rápido en 16 de 17 bloques", fontsize=13.5)
    c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=10.5)
    c.set_ylim(-17, 14)
    c.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Test; alarma = p ≥ 0.5, evento = V ≥ 550. * bloque parcial 2025-02-18. Descomposición exacta del TIMSE por V observada. Fuente: blend_runs.py --regime --events (26 oct), catálogo §4.")
    fig.savefig(out / "f27_regime_errors.png")


def f28_ace_latency(R, comp, out):
    """Timeline for t0 = 06:00 UTC: which ACE hourly rows exist at t0, what training assumed, and the rtsw fill."""
    fig, ax = plt.subplots(figsize=(13.5, 5.0))
    ax.set_xlim(2.6, 7.2)
    ax.set_ylim(-0.4, 4.4)
    ax.grid(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.set_yticks([])
    hours = [3, 4, 5, 6, 7]
    ax.set_xticks(hours, [f"{h:02d}:00" for h in hours], fontsize=12.5)
    ax.axvline(6, color=INK, lw=2)
    ax.text(6.03, 4.25, "t0 = 06:00", fontsize=13, fontweight="bold", va="center")
    pub = 77 / 60
    rows = [(3, "fila 03:00", True), (4, "fila 04:00", True), (5, "fila 05:00", False)]
    for i, (h, lab, ok) in enumerate(rows):
        y = 3.4 - i * 0.9
        col = IMG if ok else MIX
        ax.add_patch(matplotlib.patches.Rectangle((h, y - 0.22), 1, 0.44, color=col, alpha=0.85 if ok else 0.35, lw=0))
        ax.text(h + 0.5, y, f"{lab} (promedio {h:02d}:00–{h:02d}:59)", ha="center", va="center", fontsize=11.5,
                color="white" if ok else INK)
        t_pub = h + pub
        ax.plot([t_pub], [y], marker="v", ms=11, color=INK, zorder=4)
        ax.text(t_pub + 0.04, y + 0.3, f"publicada ~{int(t_pub):02d}:{round((t_pub % 1) * 60):02d}"
                + ("" if ok else " → después de t0"), fontsize=11, color=INK if ok else "#A4500C", fontweight="normal" if ok else "bold")
    y = 0.7
    ax.add_patch(matplotlib.patches.Rectangle((5, y - 0.2), 0.75, 0.4, color=ALT, alpha=0.8, lw=0))
    ax.text(5.375, y, "minutos rtsw ≤ t0 − 15 min", ha="center", va="center", fontsize=11, color="white")
    ax.text(3.0, y, "Relleno en vivo: la hora 05:00 se\nreconstruye con el JSON de 1 minuto", va="center", fontsize=11.5, color=INK)
    ax.annotate("", xy=(5.0, 1.15), xytext=(5.0, 1.62), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.4))
    ax.text(2.65, 0.0, "Entrenamiento: supone la fila 05:00 disponible en t0 (lag 1 h).  En vivo, sin relleno, la última fila es la 04:00.",
            fontsize=11.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Publicación ≈ t + 1 h 17 min (F0); la sonda del 26–27 oct vio emisiones a ~HH:10 que a veces saltan una hora, y el JSON de 1 minuto con retraso máx. 13.6 min. Fuente: catálogo §3–4.")
    fig.savefig(out / "f28_ace_latency.png")


def _paired_bars(ax, items, xlim, title, colors=(MIX, "#F2B98A"), labels=("leads 1–24", "todos los leads")):
    """items: (label, all_leads, leads_1_24[, verdict_all]). Two horizontal bars per item."""
    y = np.arange(len(items))[::-1] * 1.0
    h = 0.36
    for yi, it in zip(y, items):
        lab, a_all, a_24 = it[:3]
        ax.barh(yi + h / 2 + 0.01, a_24, height=h, color=colors[0])
        ax.barh(yi - h / 2 - 0.01, a_all, height=h, color=colors[1],
                hatch="//" if len(it) > 3 and it[3] == "tie" else None, edgecolor="white", lw=0)
        nd = lambda v: 2 if round(v, 1) != round(v, 2) else 1  # noqa: E731  literal decimals of the catalog
        ax.text(a_24 + xlim[1] * 0.012, yi + h / 2, pct(a_24, nd(a_24)), va="center", fontsize=11, color=INK, fontweight="bold")
        ax.text(a_all + xlim[1] * 0.012, yi - h / 2, pct(a_all, nd(a_all)), va="center", fontsize=10.5, color=INK2)
    ax.set_yticks(y, [it[0] for it in items])
    ax.set_xlim(*xlim)
    ax.axvline(0, color=INK2, lw=1.2)
    ax.xaxis.set_major_formatter(PCT_AXIS)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, fontsize=13.5)
    hs = [matplotlib.patches.Patch(color=colors[0], label=labels[0]), matplotlib.patches.Patch(color=colors[1], label=labels[1])]
    return hs


def f29_live_costs(R, comp, out):
    """X7: what each live failure costs against the ideal candidate (test)."""
    fig, (a, c) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    hs = _paired_bars(a, SCREEN["x7_ace_gaps"], (0, 175), "Horas de ACE que faltan hasta t0")
    a.set_xlabel("Peor que la candidata ideal (TIMSE_90d)")
    _paired_bars(c, SCREEN["x7_images"], (0, 13), "Imágenes viejas o ausentes")
    c.set_xlabel("Peor que la candidata ideal (TIMSE_90d)")
    hs.append(matplotlib.patches.Patch(facecolor="#F2B98A", hatch="//", edgecolor="white", label="empate (todos los leads)"))
    fig.legend(handles=hs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.045), fontsize=11.5)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    note(fig, "Test, 16 bloques, 5,832 t0; candidata ideal TIMSE_90d 7,013 (status 0). Ojo: escalas distintas. Fuente: scripts/live/x7_stress.py (26 oct), catálogo §4 X7.")
    fig.savefig(out / "f29_live_costs.png")


def f30_rtsw_fill(R, comp, out):
    """X7: rebuilding the unpublished last hour with the 1-minute SWPC JSON recovers most of the cost."""
    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    items = SCREEN["x7_fill"]
    hs = _paired_bars(ax, items, (0, 6.4), "")
    ax.set_xlabel("Peor que la candidata ideal (TIMSE_90d)")
    ax.legend(handles=hs, loc="upper right", fontsize=11.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Test, 16 bloques. Relleno exacto vs sin la última hora en 1–24 h: −3.51 % [−5.98, −0.23], mejora. Fuente: x7_stress.py --variants ... --out x7_fill (26 oct), catálogo §4.")
    fig.savefig(out / "f30_rtsw_fill.png")


def f31_status8(R, comp, out):
    """Status <= 8: ACE hours flagged 1-8 that carry values; using them closes gaps and never loses."""
    g = SCREEN["gap_freq"]
    fig, (a, c) = plt.subplots(1, 2, figsize=(14, 5.0), gridspec_kw={"width_ratios": [1, 1.25]})
    cols = [("g0", "sin hueco", "#D9D6CE"), ("g1", "1 h", "#86B6EF"), ("g2_5", "2–5 h", "#2A78D6"),
            ("g6_11", "6–11 h", "#104281"), ("g12p", "≥ 12 h", MIX)]
    ypos = [5.2, 4.6, 3.2, 2.6, 1.2, 0.6]
    left = np.zeros(len(g))
    for col, lab, color in cols:
        v = g[col].to_numpy()
        a.barh(ypos, v, left=left, height=0.5, color=color, label=lab)
        left += v
    for yp, v in zip(ypos, g.g0):
        a.text(v - 1.2, yp, f"{v:.1f} %", ha="right", va="center", fontsize=10.5, color=INK)
    a.set_yticks(ypos, [f"{p} · {s}" for p, s in zip(g.period, g.status)], fontsize=11.5)
    a.set_xlim(60, 100.5)
    a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f} %"))
    a.set_xlabel("Parte de los t0 (eje desde 60 %)")
    a.set_title("Huecos de ACE hasta t0 − 1 h", fontsize=13.5)
    a.grid(axis="y", visible=False)
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=5, fontsize=10.5, handlelength=1.2, columnspacing=1)
    rows = []
    for lab, (rel, lo, hi, worse, v) in SCREEN["s8"]:
        rows.append({"label": lab, "rel": rel, "lo": lo, "hi": hi, "better": v == "better", "color": IMG,
                     "right": f"{pct(rel, 2)}   {worse} peores"})
    forest(c, rows, xlim=(-4.5, 2.4))
    c.set_title("Candidata s8 vs la de status 0, según el objetivo", fontsize=13.5)
    c.set_xlabel("Cambio de TIMSE_90d (IC 95 %)   ← mejor · peor →")
    c.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Status 0 = nominal; 1–8 = 'bad data record' pero con valores (~11.8 % de las horas 2021–2025). 'Peores' = bloques de 16 donde s8 pierde. Fuente: s8_compare.py (27 oct), x7b gap_frequency (26 y 29 oct).")
    fig.savefig(out / "f31_status8.png")


def f32_gap_backups(R, comp, out):
    """X7b with s8 systems: specialist models trained without the last 6 or 12 hours cut the cost of long ACE gaps."""
    g = SCREEN["x7b_s8"]
    gaps = g["gaps"]
    x = np.arange(len(gaps))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    for ax, leads, title in [(axes[0], "1-72", "Todos los leads"), (axes[1], "1-24", "Leads 1–24 h")]:
        for sysname, color, lab in [("cand_s8", MIX, "candidata"), ("lag7_s8", IMG, "lag7 (sin las últimas 6 h)"),
                                    ("lag13_s8", "#104281", "lag13 (sin las últimas 12 h)")]:
            v = np.array([np.nan if t is None else t for t in g[(leads, sysname)]], dtype=float)
            ax.plot(x, v, color=color, lw=2.6, marker="o", ms=7, label=lab)
            last = np.where(~np.isnan(v))[0][-1]
            ax.text(x[last] + 0.12, v[last], f"{v[last]:,.0f}", va="center", fontsize=11, color=color)
        ax.set_xticks(x, [f"{h} h" for h in gaps])
        ax.set_xlim(-0.3, len(gaps) - 0.2)
        ax.set_xlabel("Horas de ACE que faltan antes de t0 − 1 h")
        ax.set_title(title, fontsize=13.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("TIMSE_90d en test")
    axes[0].legend(loc="upper left", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Sistemas s8 (status ≤ 8), test 16 bloques, objetivo status ≤ 8. Todas las comparaciones lag vs candidata con el mismo hueco son mejoras. Fuente: x7b_gaps.py --systems cand_s8,lag7_s8,lag13_s8 (29 oct).")
    fig.savefig(out / "f32_gap_backups.png")


def f33_shadow(R, comp, out):
    """Shadow run 1 (27 Oct, bundle v2) scored against ACE: MAE per issue time vs persistence and 27-day recurrence."""
    d = SCREEN["shadow"]
    x = np.arange(len(d))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    for k, (col, lab, color) in enumerate([("model", "candidata (en vivo)", MIX), ("persistence", "persistencia", REF),
                                           ("recurrence", "recurrencia 27 d", "#C9C6BC")]):
        xs = x + (k - 1) * (w + 0.02)
        ax.bar(xs, d[col], width=w, color=color, label=lab)
        for xi, v in zip(xs, d[col]):
            ax.text(xi, v + 1.2, f"{v:.1f}", ha="center", fontsize=10.5, color=INK if col == "model" else INK2,
                    fontweight="bold" if col == "model" else "normal")
    ax.axvline(2.5, color=AXIS, lw=1)
    ax.set_xticks(x, d.t0)
    ax.set_ylim(0, 112)
    ax.set_ylabel("MAE (km/s)")
    ax.legend(loc="upper left", ncol=3, fontsize=11.5)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "Parcial: observado hasta el 29 oct 14 UTC, 115 pares (objetivo status ≤ 8). Viento lento bajando de ~434 a ~368 km/s. Fuente: scripts/live/shadow_score.py (29 oct), catálogo §4.")
    fig.savefig(out / "f33_shadow.png")


def f34_omni(R, comp, out):
    """X10 OMNI: the ACE density drifts against OMNI, and more solar cycles tie with the candidate."""
    dd, b = SCREEN["omni_density"], SCREEN["omni_blocks"]
    fig, (a, c) = plt.subplots(1, 2, figsize=(14, 4.9), gridspec_kw={"width_ratios": [1, 1.5]})
    a.plot(dd.year, dd.ratio, color=IMG, lw=2.6, marker="o", ms=6)
    for yr in [2000, 2011, 2016]:
        v = dd.set_index("year").ratio[yr]
        a.text(yr, v + 0.03, f"{v:.2f}", ha="center", fontsize=11, color=INK)
    a.set_ylim(0.3, 1.0)
    a.set_xticks([2000, 2004, 2008, 2012, 2016])
    a.set_ylabel("Densidad ACE / OMNI (mediana del año)")
    a.set_title("La densidad de ACE se desvía de OMNI", fontsize=13.5)
    a.grid(axis="x", visible=False)
    rel = (b.omni / b.cand - 1) * 100
    x = np.arange(len(b))
    c.bar(x, rel, width=0.62, color=[IMG if v < 0 else MIX for v in rel])
    c.axhline(0, color=INK2, lw=1.2)
    c.axhline(-1.3, color=IMG, lw=1.2, ls=(0, (4, 3)))
    c.text(len(b) - 0.5, 4.9, "media (punteada) −1.3 % [−2.6, +0.1], 12/16: empate", ha="right", va="center", fontsize=11, color=IMG)
    c.set_xticks(x, _month_labels([s + "-01" for s in b.block_start], "\n"), fontsize=10.5)
    c.yaxis.set_major_formatter(PCT_AXIS)
    c.set_ylim(-9, 5.8)
    c.set_ylabel("Mezcla OMNI vs candidata (TIMSE)")
    c.set_title("Entrenar desde 1973: empata con la candidata", fontsize=13.5)
    c.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, "OMNI2 horario (NASA SPDF); N y T antes de 2000 llevados a la escala de ACE con una curva en V. Barras: cociente de TIMSE por bloque. Fuente: v4oh_insitu, blend_runs.py (25–26 oct), catálogo §4 X10.")
    fig.savefig(out / "f34_omni.png")


FIGURES = {f.__name__.split("_")[0]: f for f in [
    f01_timse_ladder, f02_extractors_iou, f03_qc_panel, f04_x3_forest, f05_gain_by_lead, f06_bias_by_speed,
    f07_events, f08_attribution_map, f09_contrib_by_speed, f10_blend_weights, f11_test_vs_holdout,
    f12_holdout_blocks, f13_x3b_families, f14_k_factor, f15_dead_ends, f16_holdout_diagnosis, f17_unet_training,
    f18_three_way, f19_x5c_ablation, f20_vs_candidate, f21_compression, f22_more_data, f23_holdout_blocks_mix3,
    f24_nrt_parity, f25_weekend, f26_regime, f27_regime_errors, f28_ace_latency, f29_live_costs, f30_rtsw_fill,
    f31_status8, f32_gap_backups, f33_shadow, f34_omni]}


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
