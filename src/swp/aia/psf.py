"""AIA point-spread-function deconvolution (Exp X2, km of Inceoglu et al. 2022).

Exact path (training only): aiapy.psf.deconvolve on full-frame 4096^2 level-1 images with the aiapy PSF
(scripts/aia/km_pairs.py). Live path (our approximation, validated against the exact one): the same
Richardson-Lucy iteration as aiapy.psf.deconvolve, applied to the 1024^2 synoptic images with the
aiapy PSF binned 4x4 to their 2.4"/px grid.

PSFs are computed once per channel by scripts/aia/bench_psf.py ($SWP_DATA/aia_psf/psf_<w>.npy, 4096^2).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=8)
def load_psf(wave, root, size=4096):
    """aiapy PSF of channel `wave` (normalised to sum 1), binned to `size` x `size` if smaller than 4096."""
    psf = np.load(Path(root) / f"psf_{int(wave)}.npy").astype(np.float64)
    if size != psf.shape[0]:
        f = psf.shape[0] // size
        if f * size != psf.shape[0]:
            raise ValueError(f"cannot bin a {psf.shape} PSF to {size}")
        psf = psf.reshape(size, f, size, f).sum(axis=(1, 3))
    return (psf / psf.sum()).astype(np.float32)


def richardson_lucy(img, psf, iterations=25, clip_negative=True):
    """Richardson-Lucy deconvolution, the FFT loop of aiapy.psf.deconvolve (default 25 iterations):
        est = I_k (*) P ; I_{k+1} = I_k * ((img / est) (*) P^T)
    img and psf have the same shape; the PSF is centred in its array. NaNs are treated as 0."""
    from scipy import fft
    x = np.nan_to_num(np.asarray(img, dtype=np.float64))
    if clip_negative:
        x = np.where(x < 0, 0.0, x)
    pf = fft.rfft2(np.fft.ifftshift(psf.astype(np.float64)), workers=-1)
    pc = np.conj(pf)
    cur = x.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(iterations):
            est = fft.irfft2(fft.rfft2(cur, workers=-1) * pf, s=x.shape, workers=-1)
            ratio = np.where(est > 0, x / est, 0.0)
            cur = cur * fft.irfft2(fft.rfft2(ratio, workers=-1) * pc, s=x.shape, workers=-1)
    return cur.astype(np.float32)
