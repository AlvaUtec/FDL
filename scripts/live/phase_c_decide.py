#!/usr/bin/env python3
"""Phase C (18 Nov, claude/metrica_oficial_fdl.md section 7): apply the rules fixed before running and say which
bundle, if any, replaces the adopted mixed-loss one (candidate_v5avg_r26_mix). Reads only what the checks wrote:

  image part  $SWP_RESULTS/phase_c/c2_decision.json and, if the second chain ran, c2b_decision.json (phase_c_check.py,
              rule C2). Order fixed before any number was seen: DINO trained to 2024-06 like the mix (mix_dino26, second
              chain) first; then the DINO variant of C2 (r25); only if no DINO variant passes, those of C4.3 (r25, then
              2010-2016). Same rule for all.
  gap system  $SWP_RESULTS/x7_s8_official_lag7/x7b_summary.csv (x7b_gaps.py --metric official --pairs
              lag7_s8_mix:lag7_s8). RULE C3: lag7_s8_mix replaces lag7_s8 only if, on test, leads 1-72, official
              score, with a 6 h gap AND with a 12 h gap: mean change per 90-day block < 0 and >= 60 % of blocks
              better (both systems with their own official weights). The 24 h gap and leads 1-24 are informative.

A missing or unreadable input counts as "does not pass". The weights of the mix (cand_s8_mix of A and B) are taken
from the files the adopted bundle was exported with; only lag7_s8_mix is added when C3 passes.

    python scripts/live/phase_c_decide.py
Output: $SWP_RESULTS/phase_c/decision.json, weights_A.json, and for the Slurm chain bundle_name.txt (empty when
nothing passes) and bundle_args.txt (the arguments of export_bundle.py).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.paths import RESULTS  # noqa: E402

BASE = "candidate_v5avg_r26_mix"
# variant, set tag, label. Order fixed before any number was seen: DINO with the training period of the mix (r26) first,
# then the DINO run of C2 (r25), then the variants of C4.3
IMG_ORDER = (("mix_dino26", "r26_dino", "dino26"), ("mix_dino", "r25_dino", "dino"), ("mix_r25", "r25", "r25"),
             ("mix_r16", "r16", "r16"))
GAPS = (6, 12)


def rule_c3(df, cand="lag7_s8_mix", ref="lag7_s8", gaps=GAPS, leads="1-72"):
    """(passes, rows). df: x7b_summary.csv. A gap without its row fails."""
    rows, ok = [], True
    for g in gaps:
        r = df[(df.leads.astype(str) == leads) & (df.cand == f"{cand}@{g}h") & (df.ref == f"{ref}@{g}h")] if len(df) else df
        if not len(r):
            rows.append({"gap_h": g, "missing": True})
            ok = False
            continue
        r = r.iloc[-1]
        p = bool(r["mean_rel"] < 0 and r["frac_blocks_better"] >= 0.6)
        rows.append({"gap_h": g, "mean_%": 100 * float(r["mean_rel"]), "lo_%": 100 * float(r["ci_lo"]),
                     "hi_%": 100 * float(r["ci_hi"]), "frac_better": float(r["frac_blocks_better"]),
                     "n_blocks": int(r["n_blocks"]), "pass": p})
        ok &= p
    return bool(ok), rows


def choose_image(variants):
    """First variant of IMG_ORDER that passes rule C2 -> (variant, set tag, label) or None."""
    for name, tag, label in IMG_ORDER:
        if variants.get(name, {}).get("pass"):
            return name, tag, label
    return None


def plan(img, lag7):
    """(set name, bundle name) for the chosen image variant (or None) and the lag7 verdict; (None, None) = keep B."""
    if not img and not lag7:
        return None, None
    tag, labels = (img[1], [img[2]]) if img else ("r26", [])
    if lag7:
        labels.append("lag7")
    return f"s8avg_{tag}_mix" + ("_lag7" if lag7 else ""), f"{BASE}_{'_'.join(labels)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(RESULTS / "phase_c"))
    ap.add_argument("--lag7-dir", default=str(RESULTS / "x7_s8_official_lag7"))
    a = ap.parse_args()
    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    # ---- image part (C2, then C4.3)
    variants = {}
    for f in (out / "c2_decision.json", out / "c2b_decision.json"):       # first chain; second chain (mix_dino26), if run
        try:
            variants.update(json.load(open(f))["variants"])
        except (OSError, ValueError, KeyError) as e:
            if f.name == "c2_decision.json":
                print(f"image part: no usable {f} ({type(e).__name__}: {e})")
    for name, _, _ in IMG_ORDER:
        v = variants.get(name)
        if v is None or v.get("missing"):
            print(f"  rule C2, {name}: not evaluated (missing)")
        else:
            print(f"  rule C2, {name} ({v['image']}): 2025-07 -> y8 {v['mean_%']:+.2f} % [{v['lo_%']:+.2f}, {v['hi_%']:+.2f}] "
                  f"{v['better']}; main {'PASS' if v['main'] else 'fail'}, robust {'PASS' if v['robust'] else 'fail'}")
    img = choose_image(variants)
    # ---- gap system (C3)
    lag7_dir = Path(a.lag7_dir)
    try:
        df = pd.read_csv(lag7_dir / "x7b_summary.csv")
    except (OSError, ValueError) as e:
        print(f"gap system: no usable {lag7_dir / 'x7b_summary.csv'} ({type(e).__name__}: {e}) -> rule C3 does not pass")
        df = pd.DataFrame()
    lag7, rows3 = rule_c3(df)
    for r in rows3:
        if r.get("missing"):
            print(f"  rule C3, gap {r['gap_h']} h: no row lag7_s8_mix vs lag7_s8 (fails)")
        else:
            print(f"  rule C3, gap {r['gap_h']} h, test, leads 1-72: lag7_s8_mix vs lag7_s8 {r['mean_%']:+.2f} % "
                  f"[{r['lo_%']:+.2f}, {r['hi_%']:+.2f}], {round(r['frac_better'] * r['n_blocks'])}/{r['n_blocks']} blocks "
                  f"-> {'PASS' if r['pass'] else 'fail'}")
    WA = json.load(open(RESULTS / "x7_s8_official" / "x7b_weights.json"))       # the weights of the adopted bundle
    if lag7:
        Wl = json.load(open(lag7_dir / "x7b_weights.json"))
        if "lag7_s8_mix" not in Wl:
            print("  rule C3 passes but x7b_weights.json has no lag7_s8_mix -> treated as not passing")
            lag7 = False
        else:
            same = all(Wl.get("cand_s8_mix", {}).get(k) == WA["cand_s8_mix"][k] for k in ("w_ensemble", "lambda"))
            print(f"  weights of cand_s8_mix refitted in the lag7 run {'= the adopted ones' if same else 'DIFFER from the adopted ones'}"
                  " (the adopted ones are used in any case)")
            WA["lag7_s8_mix"] = Wl["lag7_s8_mix"]
            print(f"  lag7_s8_mix: w {Wl['lag7_s8_mix']['w_ensemble']}, lambda {Wl['lag7_s8_mix']['lambda']}; "
                  f"lag7_s8 (deployed): w {WA['lag7_s8']['w_ensemble']}, lambda {WA['lag7_s8']['lambda']}")
    set_name, bundle = plan(img, lag7)
    fA = out / "weights_A.json"
    json.dump(WA, open(fA, "w"), indent=1)
    dec = {"image": {"chosen": img[0] if img else None, "variants": variants}, "lag7": {"pass": lag7, "rows": rows3},
           "set": set_name, "bundle": bundle}
    json.dump(dec, open(out / "decision.json", "w"), indent=1)
    (out / "bundle_name.txt").write_text((bundle or "") + "\n")
    args = ""
    if bundle:
        args = (f"--set {set_name} --weights {fA} --weights2 {RESULTS / 'omni_s8_official' / 'weights.json'} "
                f"--out {RESULTS / 'bundle' / bundle}")
    (out / "bundle_args.txt").write_text(args + "\n")
    print(f"\nPHASE C DECISION: image part: {img[0] + ' PASSES rule C2' if img else 'nothing passes rule C2 (r26 mix stays)'}; "
          f"gap system: {'lag7_s8_mix PASSES rule C3' if lag7 else 'rule C3 does not pass (lag7_s8 stays)'}")
    if bundle:
        print(f"NEW BUNDLE: {bundle} (set {set_name})\n  python scripts/live/export_bundle.py {args}")
    else:
        print(f"NOTHING PASSES: the adopted bundle {BASE} stays as the submission; no new bundle")
    print("->", out)


if __name__ == "__main__":
    main()
