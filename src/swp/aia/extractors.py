"""Coronal-hole (CH) extractors for AIA synoptic images (Exp X2). Each returns a boolean on-disk mask.

th     fixed threshold on 193 A, I < 0.35 x on-disk median: the value of Rotter et al. 2012 as used by
       Hofmeister et al. 2017 (arXiv:1702.02050, Sect. 3.1) and Reiss et al. 2016. Baseline only.
km     two-channel k-means after Inceoglu et al. 2022 (193 + 211): contrast window from a 2-Gaussian
       fit of each log-intensity histogram (mu +- 4 sigma of the brighter peak), k-means with k = 3 on
       the pixel vectors, darkest cluster = CH, objects < 200 px removed, closing radius 2.
ca     CATCH-like (Heinemann et al. 2019): every dark seed gets its own threshold, the one where the
       region's area is most stable against small threshold changes (the boundary sits on the steepest
       intensity gradient); the area spread over +-0.02 is kept as a boundary-uncertainty measure.
       Seeds: the 0.35 x median mask above. Threshold search range 0.20-0.60 x median: CATCH thresholds
       over 2010-2019 average 40.4 +- 6.3 % of the median disk intensity (37.3 % near maximum, 46.2 %
       in the decline/minimum; Heinemann et al. 2019, Sect. 3.2.2), so 20-60 % is mean +- 3 sigma, and
       60 % matches their "intensity drops by at least 40 % from the quiet-Sun level" at CH boundaries.
       The 4x seed-area cap that stops a region from leaking into the quiet Sun is our own choice.
       With a magnetogram, regions with flux imbalance < 10 % are dropped.
chm    CHIMERA-like (Garton et al. 2018): for each channel pair (171-193, 171-211, 193-211) a
       segmentation line is fitted through the valley of the 2-D log-intensity histogram that
       separates the dark CH cluster from the quiet Sun; CH = below all three lines, area >= 1000
       arcsec^2 and, with a magnetogram, unipolar (|<B_r>| > 1 G, > 0.1 G for very large holes).
vote   pixels flagged by at least 2 of km, ca, chm (whatever is available).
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
def _contrast(logI, inner, rng):
    from sklearn.mixture import GaussianMixture
    v = logI[inner]
    s = v[rng.choice(v.size, min(v.size, 40000), replace=False)].reshape(-1, 1)
    g = GaussianMixture(2, random_state=0).fit(s)
    b = int(np.argmax(g.means_.ravel()))
    mu, sd = float(g.means_.ravel()[b]), float(np.sqrt(g.covariances_.ravel()[b]))
    lo, hi = mu - 4 * sd, mu + 4 * sd
    return np.clip((logI - lo) / (hi - lo), 0, 1)


def kmeans_2cc(I193, I211, geo, seed=0):
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed)
    inner = _inner(I193, geo) & np.isfinite(I211)
    a = _contrast(np.log10(np.clip(I193, 1e-3, None)), inner, rng)
    b = _contrast(np.log10(np.clip(I211, 1e-3, None)), inner, rng)
    X = np.stack([a[inner], b[inner]], axis=1)
    sub = X[rng.choice(len(X), min(len(X), 60000), replace=False)]
    km = KMeans(3, n_init=3, random_state=seed).fit(sub)
    dark = int(np.argmin(km.cluster_centers_.sum(1)))
    m = np.zeros_like(inner)
    m[inner] = km.predict(X) == dark
    return clean(m, min_px=200, close_r=2)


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
def _valley_line(la, lb, nbins=16):
    """Fit s_thr(d) = alpha + beta d through the histogram valleys of s = (la+lb)/2 per d-bin."""
    s, d = (la + lb) / 2, la - lb
    edges = np.quantile(d, np.linspace(0, 1, nbins + 1))
    xs, ys, ws = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        v = s[(d >= a) & (d <= b)]
        if v.size < 500:
            continue
        h, e = np.histogram(v, bins=80)
        h = ndimage.gaussian_filter1d(h.astype(float), 2)
        c = (e[:-1] + e[1:]) / 2
        mode = int(np.argmax(h))
        lo = int(np.searchsorted(c, np.quantile(v, 0.002)))
        if mode - lo < 3:
            continue
        j = lo + int(np.argmin(h[lo:mode]))
        if h[j] > 0.6 * h[mode] or j == lo:                      # no real valley in this bin
            continue
        xs.append((a + b) / 2); ys.append(c[j]); ws.append(v.size)
    if len(xs) >= 3:
        beta, alpha = np.polyfit(xs, ys, 1, w=np.sqrt(ws))
        return alpha, beta
    # unimodal histogram (no clear CH population): conservative fallback
    med, mad = np.median(s), np.median(np.abs(s - np.median(s))) * 1.4826
    return med - 4 * mad, 0.0


def chimera_like(I171, I193, I211, geo, br=None, cdelt=2.4):
    inner = _inner(I193, geo) & np.isfinite(I171) & np.isfinite(I211)
    L = {k: np.log10(np.clip(v, 1e-3, None)) for k, v in (("171", I171), ("193", I193), ("211", I211))}
    m = inner.copy()
    for p, q in (("171", "193"), ("171", "211"), ("193", "211")):
        la, lb = L[p][inner], L[q][inner]
        alpha, beta = _valley_line(la, lb)
        cand = np.zeros_like(inner)
        cand[inner] = (la + lb) / 2 < alpha + beta * (la - lb)
        m &= cand
    px_arcsec2 = cdelt * cdelt
    m = clean(m, min_px=int(np.ceil(1000 / px_arcsec2)), close_r=1)
    if br is not None:
        lab, n = ndimage.label(m)
        for k in range(1, n + 1):
            reg = lab == k
            b = br[reg]
            b = b[np.isfinite(b)]
            need = 0.1 if reg.sum() * px_arcsec2 > 60000 else 1.0
            if not b.size or abs(b.mean()) <= need:
                m[reg] = False
    return m


# ----------------------------------------------------------------------------------------- vote
def vote(masks, k=2):
    ms = [m for m in masks if m is not None]
    if len(ms) < 2:
        return None
    return np.sum(ms, axis=0) >= min(k, len(ms))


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
