#!/usr/bin/env python3
"""Exp X2 / km - cost of the AIA PSF deconvolution used by Inceoglu et al. 2022 (aiapy.psf).

aiapy only supports full-frame 4096x4096 level-1 images (the synoptic 1024^2 files are already rescaled),
so this measures, on the container budget (8 CPUs, 32 GB):
  1. the PSF of 193 and 211 A (once per channel; cached as $SWP_DATA/aia_psf/psf_<w>.npy for reuse)
  2. one Richardson-Lucy deconvolution (aiapy default 25 iterations) of a 4096^2 image per channel.
The image content does not change the cost (FFT-based), so a synoptic 193/211 frame upsampled to 4096^2
is used as stand-in input; the result is only timed, not used.

    pip install aiapy sunpy "jax[cpu]"
    srun -p mit_normal -c 8 --mem=32G -t 01:00:00 python scripts/aia/bench_psf.py
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from swp.paths import DATA  # noqa: E402


def stand_in_map(wave):
    """A 4096^2 sunpy Map built from one synoptic frame (4x upsampled, header rescaled)."""
    import pandas as pd
    import sunpy.map
    from swp.aia.image import read_fits
    idx = pd.read_csv(DATA / "aia_synoptic" / "index" / "index_2016.csv", dtype={"wave": str})
    f = idx[(idx.wave == str(wave)) & idx.status.isin(["ok", "cached"])].file.iloc[0]
    d, h0 = read_fits(DATA / "aia_synoptic" / f)
    big = np.kron(np.nan_to_num(d), np.ones((4, 4), np.float32)) / 16
    # only the WCS / observer keys: some synoptic headers carry unparsable cards (e.g. OSCNMEAN)
    from astropy.io import fits
    h = fits.Header()
    for k in ("CDELT1", "CDELT2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CUNIT1", "CUNIT2", "CTYPE1",
              "CTYPE2", "CROTA2", "WAVELNTH", "WAVEUNIT", "TELESCOP", "INSTRUME", "DATE-OBS", "T_OBS",
              "EXPTIME", "RSUN_OBS", "RSUN_REF", "DSUN_OBS", "HGLN_OBS", "HGLT_OBS", "CRLN_OBS", "CRLT_OBS"):
        try:
            if k in h0:
                h[k] = h0[k]
        except Exception:  # noqa: BLE001
            pass
    for k in ("CDELT1", "CDELT2"):
        h[k] = float(h[k]) / 4
    for k in ("CRPIX1", "CRPIX2"):
        h[k] = (float(h[k]) - 0.5) * 4 + 0.5
    h["NAXIS1"] = h["NAXIS2"] = 4096
    return sunpy.map.Map(big.astype(np.float32), h)


def main():
    import astropy.units as u
    import aiapy
    import aiapy.psf as P
    calc = getattr(P, "calculate_psf", None) or getattr(P, "psf")
    try:
        import jax
        backend = f"jax {jax.__version__} ({jax.default_backend()})"
    except ImportError:
        backend = "numpy (no jax)"
    print(f"aiapy {aiapy.__version__}, backend {backend}, CPUs {os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count())}",
          flush=True)
    out = DATA / "aia_psf"
    out.mkdir(parents=True, exist_ok=True)
    for w in (193, 211):
        f = out / f"psf_{w}.npy"
        if f.exists():
            psf = np.load(f)
            print(f"{w} A: PSF loaded from {f}", flush=True)
        else:
            t = time.time()
            psf = np.asarray(calc(w * u.angstrom), dtype=np.float32)
            print(f"{w} A: PSF computed in {time.time() - t:.1f} s, shape {psf.shape}, saved to {f}", flush=True)
            np.save(f, psf)
        m = stand_in_map(w)
        t = time.time()
        r = P.deconvolve(m, psf=psf)
        dt = time.time() - t
        ratio = float(np.nanmedian(r.data[1024:3072, 1024:3072]) / np.nanmedian(m.data[1024:3072, 1024:3072]))
        print(f"{w} A: deconvolution of 4096^2 (25 iterations) in {dt:.1f} s  (median ratio {ratio:.3f})", flush=True)


if __name__ == "__main__":
    main()
