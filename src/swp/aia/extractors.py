"""Coronal-hole (CH) extractors for AIA synoptic images (Exp X2). Each returns a boolean on-disk mask.

th     fixed threshold on 193 A, I < 0.35 x on-disk median: the value of Rotter et al. 2012 as used by
       Hofmeister et al. 2017 (arXiv:1702.02050, Sect. 3.1) and Reiss et al. 2016. Baseline only.
kmunet Inceoglu et al. 2022 maps reproduced by a small U-Net (src/swp/aia/unet.py) trained on the
       published maps of Collin et al. 2024 (GFZ doi:10.5880/GFZ.2.7.2024.001), 2010-06 -> 2016;
       IoU 0.58 vs those maps in 2021-2024 (not seen in training). Replaced km (22 Oct 2026).
km     (kept for scripts/aia/km_variants.py, not extracted any more) two-channel k-means after Inceoglu
       et al. 2022 (193 + 211): contrast window from a 2-Gaussian fit of each log-intensity histogram
       (mu +- 4 sigma of the brighter peak), k-means with k = 3, darkest cluster = CH, objects < 200 px
       removed, closing radius 2. Marks quiet Sun (33 % of the disk vs 4.4 % in the reference maps).
ca     CATCH-like (Heinemann et al. 2019): every dark seed gets its own threshold, the one where the
       region's area is most stable against small threshold changes (the boundary sits on the steepest
       intensity gradient); the area spread over +-0.02 is kept as a boundary-uncertainty measure.
       Seeds: the 0.35 x median mask above. Threshold search range 0.20-0.60 x median: CATCH thresholds
       over 2010-2019 average 40.4 +- 6.3 % of the median disk intensity (37.3 % near maximum, 46.2 %
       in the decline/minimum; Heinemann et al. 2019, Sect. 3.2.2), so 20-60 % is mean +- 3 sigma, and
       60 % matches their "intensity drops by at least 40 % from the quiet-Sun level" at CH boundaries.
       The 4x seed-area cap that stops a region from leaking into the quiet Sun is our own choice.
       With a magnetogram, regions with flux imbalance < 10 % are dropped.
chm    CHIMERA (Garton et al. 2018) with the candidate thresholds of CHIMERApy / the original IDL code
       (three channel-ratio conditions on clipped log DN/s, AND-combined), area >= 1000 arcsec^2 and,
       with a magnetogram, unipolar (|<B_r>| > 1 G, > 0.1 G for regions > 60000 arcsec^2). Works on
       DN/s without limb correction or median normalisation, as the original. A first version fitted
       the histogram valleys itself (the paper gives no coefficients); on real data it almost never
       found a valley, so it was replaced by the published constants.
vote   pixels flagged by at least 2 of kmunet, ca, chm, our own design; features.process_target only
       builds it when all three exist, so its definition does not depend on the hour.
       vote_unc = (area flagged by >= 1 - area flagged by all) / vote area: boundary uncertainty, after
       the method-agreement maps of Reiss et al. 2021 (ApJ 913, 28) and Linker et al. 2021 (ApJ 918, 21).
These are re-implementations of the published ideas on 1024^2 synoptic data, not the original codes.
"""
import numpy as np
from scipy import ndimage

from .image import R_MAX, sample_grid


def clean(mask, min_px=0, close_r=0, open_r=0):
    if open_r:
        mask = ndimage.binary_opening(mask, structure=_disk(open_r))
    if close_r:
        mask = ndimage.binary_closing(mask, structure=_disk(close_r))
    if min_px:
        lab, n = ndimage.label(mask)
        if n:
            sizes = np.bincount(lab.ravel())
            keep = sizes >= min_px
            keep[0] = False
            mask = keep[lab]
    return mask


def _disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def _inner(I, geo):
    return np.isfinite(I) & np.isfinite(geo[0]) & (geo[0] < R_MAX)


# ------------------------------------------------------------------------------------------- th
def threshold(I193, geo, thr=0.35):
    return clean((I193 < thr) & _inner(I193, geo), min_px=30, open_r=1)


# ------------------------------------------------------------------------------------------- km
def _contrast(logI, inner, rng, peak="brighter"):
    """Contrast window mu +- 4 sigma of one component of a 2-Gaussian fit of the log-intensity histogram.
    Inceoglu et al. 2022 use "the higher peak" (the lower one being the CH pixels); the text does not say
    whether that is the brighter or the taller component: peak = "brighter" | "taller"."""
    from sklearn.mixture import GaussianMixture
    v = logI[inner]
    s = v[rng.choice(v.size, min(v.size, 40000), replace=False)].reshape(-1, 1)
    g = GaussianMixture(2, random_state=0).fit(s)
    b = int(np.argmax(g.means_.ravel() if peak == "brighter" else g.weights_.ravel()))
    mu, sd = float(g.means_.ravel()[b]), float(np.sqrt(g.covariances_.ravel()[b]))
    lo, hi = mu - 4 * sd, mu + 4 * sd
    return np.clip((logI - lo) / (hi - lo), 0, 1)


def kmeans_2cc(I193, I211, geo, seed=0, peak="brighter", domain="inner", composite="2d", full=None):
    """k-means (k = 3) on 193 + 211, darkest cluster = CH (Inceoglu et al. 2022). The paper leaves open
    (i) which histogram peak sets the window (peak), (ii) which pixels are histogrammed and clustered
    (domain: "inner" r < 0.95, "disk" r < 1, "image" = whole frame incl. off-limb, needs full=(A193, A211)
    relative intensities of the whole frame) and (iii) how the 2-channel composite is formed
    (composite: "2d" = pixel vectors, "mean" = mean of the two contrast-stretched channels).
    The defaults are the first version; the variants are compared against the published maps of
    Collin et al. 2024 by scripts/aia/km_variants.py. The mask is always returned on r < 0.95."""
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed)
    if domain == "image":
        A, B = full
        fit = np.isfinite(A) & np.isfinite(B) & (A > 0) & (B > 0)
    else:
        A, B = I193, I211
        fit = (_inner(I193, geo) if domain == "inner" else np.isfinite(I193) & np.isfinite(geo[0])) & np.isfinite(I211)
    a = _contrast(np.log10(np.clip(A, 1e-3, None)), fit, rng, peak)
    b = _contrast(np.log10(np.clip(B, 1e-3, None)), fit, rng, peak)
    X = np.stack([a[fit], b[fit]], axis=1) if composite == "2d" else ((a[fit] + b[fit]) / 2)[:, None]
    sub = X[rng.choice(len(X), min(len(X), 60000), replace=False)]
    km = KMeans(3, n_init=3, random_state=seed).fit(sub)
    dark = int(np.argmin(km.cluster_centers_.sum(1)))
    m = np.zeros(I193.shape, bool)
    m[fit] = km.predict(X) == dark
    return clean(m & _inner(I193, geo), min_px=200, close_r=2)


# ------------------------------------------------------------------------------------------- ca
def catch_like(I193, geo, br=None, seed_thr=0.35, grid=np.arange(0.20, 0.61, 0.01), min_seed_px=50, pad=40):
    """Returns (mask, mean relative area uncertainty of the kept regions)."""
    inner = _inner(I193, geo)
    mu = geo[3]
    w = np.where(inner, 1.0 / np.maximum(mu, 0.2), 0.0)
    seeds, n = ndimage.label(clean((I193 < seed_thr) & inner, min_px=min_seed_px, open_r=1))
    out = np.zeros_like(inner)
    unc = []
    for sl, k in zip(ndimage.find_objects(seeds), range(1, n + 1)):
        y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, I193.shape[0])
        x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, I193.shape[1])
        Iw, inw, ww = I193[y0:y1, x0:x1], inner[y0:y1, x0:x1], w[y0:y1, x0:x1]
        core = seeds[y0:y1, x0:x1] == k
        areas, regs = [], []
        for t in grid:
            lab, _ = ndimage.label((Iw < t) & inw)
            ids = np.unique(lab[core & (lab > 0)])
            reg = np.isin(lab, ids) & (lab > 0)
            regs.append(reg)
            areas.append(float((ww * reg).sum()))
        A = np.array(areas)
        a0 = A[np.searchsorted(grid, seed_thr - 1e-9)]
        dA = np.abs(np.gradient(A, grid)) / np.maximum(A, 1e-9)
        ok = (grid >= seed_thr - 1e-9) & (A <= 4 * a0)          # do not leak into the quiet Sun
        if not ok.any():
            continue
        i = int(np.flatnonzero(ok)[np.argmin(dA[ok])])
        reg = regs[i]
        lo, hi = max(i - 2, 0), min(i + 2, len(grid) - 1)
        if br is not None:
            b = br[y0:y1, x0:x1][reg]
            b = b[np.isfinite(b)]
            if b.size and abs(b.sum()) / max(np.abs(b).sum(), 1e-9) < 0.10:
                continue                                         # balanced flux: not a CH
        out[y0:y1, x0:x1] |= reg
        unc.append((A[hi] - A[lo]) / max(2 * A[i], 1e-9))
    return out, (float(np.mean(unc)) if unc else np.nan)


# ------------------------------------------------------------------------------------------ chm
# Candidate segmentation of CHIMERApy (DIAS Solar, chimerapy.chimera.generate_candidate_mask), whose
# constants come from the original IDL chimera.pro of Garton et al. 2018: log10 DN/s clipped to fixed
# ranges and scaled to 0-255, three channel-ratio conditions against the on-disk means, combined with AND.
CHM_CLIP = {171: (1.2, 3.9), 193: (1.4, 3.0), 211: (0.8, 2.7)}
CHM_T171_193, CHM_T171_211, CHM_T193_211 = 1.5102, 0.6357, 0.7


def _chm_scaled(dns, w):
    lo, hi = CHM_CLIP[w]
    return (np.clip(np.log10(np.clip(dns, 1e-6, None)), lo, hi) - lo) / (hi - lo) * 255


def chimera_parts(dns171, dns193, dns211, disk):
    """The three CHIMERA candidate conditions on DN/s images (not limb-corrected, not normalised)."""
    m171, m193, m211 = (float(np.mean(d[disk])) for d in (dns171, dns193, dns211))
    s171, s193, s211 = _chm_scaled(dns171, 171), _chm_scaled(dns193, 193), _chm_scaled(dns211, 211)
    with np.errstate(divide="ignore", invalid="ignore"):
        c171_193 = (s171 / s193) >= m171 * CHM_T171_193 / m193
        c171_211 = (s171 / s211) >= m171 * CHM_T171_211 / m211
    c211_193 = (s211 + s193) < CHM_T193_211 * (m193 + m211)
    return c171_193 & disk, c171_211 & disk, c211_193 & disk


def chimera_like(dns171, dns193, dns211, geo, br=None, cdelt=2.4):
    """CHIMERA (Garton et al. 2018): candidates = AND of the three conditions above, regions >= 1000 arcsec^2
    and, with a magnetogram, unipolar: |<B_r>| > 1 G (> 0.1 G for regions > 60000 arcsec^2)."""
    disk = _inner(dns193, geo) & np.isfinite(dns171) & np.isfinite(dns211)
    a, b, c = chimera_parts(dns171, dns193, dns211, disk)
    m = a & b & c
    px_arcsec2 = cdelt * cdelt
    # CHIMERApy replaces every kept region by the filled outline of its contour: fill enclosed gaps
    m = ndimage.binary_fill_holes(m) & disk
    m = clean(m, min_px=int(np.ceil(1000 / px_arcsec2)))
    if br is not None:
        lab, n = ndimage.label(m)
        for k in range(1, n + 1):
            reg = lab == k
            v = br[reg]
            v = v[np.isfinite(v)]
            need = 0.1 if reg.sum() * px_arcsec2 > 60000 else 1.0
            if not v.size or abs(v.mean()) <= need:
                m[reg] = False
    return m


# ----------------------------------------------------------------------------------------- vote
def vote(masks, k=2):
    ms = [m for m in masks if m is not None]
    if len(ms) < 2:
        return None
    return np.sum(ms, axis=0) >= min(k, len(ms))


def vote_unc(masks, k=2):
    """(area flagged by >= 1 method - area flagged by all) / area of vote; NaN without a vote area."""
    ms = [m for m in masks if m is not None]
    if len(ms) < 2:
        return np.nan
    n = np.sum(ms, axis=0)
    v = int((n >= min(k, len(ms))).sum())
    return float(((n >= 1).sum() - (n == len(ms)).sum()) / v) if v else np.nan


def synodic_rate(lat_deg):
    """Differential rotation (deg/day, synodic) from the magnetic-feature rate of Snodgrass & Ulrich 1990
    (sidereal 14.252 - 1.678 sin^2 B - 2.401 sin^4 B) minus the Earth's orbital 0.9856 deg/day."""
    s2 = np.sin(np.deg2rad(lat_deg)) ** 2
    return 14.252 - 1.678 * s2 - 2.401 * s2 * s2 - 0.9856


def br_on_aia(mag_grid, geo, dt_days=0.0):
    """Radial field (G) at every AIA pixel from an HMI lat/lon grid (see image.mag_on_grid).
    dt_days = t_AIA - t_HMI: a feature at HMI longitude L sits at L + omega dt at the AIA time, so the
    AIA pixel at longitude L is read at L - omega(lat) dt (HMI up to ~6 h older than the EUV image)."""
    grid, le, oe = mag_grid
    lon = geo[2] - synodic_rate(geo[1]) * dt_days if dt_days else geo[2]
    return sample_grid(grid, le, oe, geo[1], lon)
