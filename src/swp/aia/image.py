"""Common AIA/HMI image handling for the coronal-hole extractors (Exp X2).

read_fits      -> data, header of a (Rice-compressed) synoptic AIA or 1k HMI FITS file
geometry       -> r (R_sun), heliographic latitude, central-meridian longitude, mu per pixel
prep_euv       -> DN/s, smooth limb-brightening correction (Verbeeck et al. 2014), division by the
                  on-disk median; optional aiapy degradation factor for the absolute median
mag_on_grid    -> radial-field estimate B/mu of an HMI magnetogram resampled on a lat/lon grid,
                  so it can be read at the AIA pixels without matching the two image geometries
Longitude is measured from the central meridian, positive towards the west limb; a coronal hole at
longitude L (deg) reaches the central meridian in ~ -L / 13.2 days.
"""
import numpy as np

R_MAX = 0.95                     # ignore the extreme limb (projection, occultation by loops)


def read_fits(path):
    from astropy.io import fits
    with fits.open(path, memmap=False) as h:
        hdu = next(x for x in h if getattr(x, "data", None) is not None and np.ndim(x.data) == 2)
        return np.asarray(hdu.data, dtype=np.float32), hdu.header


def solar_radius_px(hdr, cdelt=None):
    """Solar radius in pixels of THIS image. RSUN_OBS (arcsec) / CDELT1 (arcsec/px) first: the 1024^2
    synoptic AIA files keep R_SUN of the original 4096^2 image (1614.9 px for CDELT 2.4 instead of
    ~403 px, i.e. 4x too large), so R_SUN is only a fallback when RSUN_OBS is missing."""
    cdelt = float(cdelt if cdelt is not None else hdr.get("CDELT1", 2.4))
    if hdr.get("RSUN_OBS"):
        return float(hdr["RSUN_OBS"]) / cdelt
    if hdr.get("R_SUN"):
        return float(hdr["R_SUN"])
    return 960.0 / cdelt


def geometry(shape, hdr):
    """r (R_sun), latitude, CM longitude (deg), mu for every pixel (NaN off-disk) and R_sun in px."""
    ny, nx = shape
    cdelt = float(hdr.get("CDELT1", 2.4))
    cdelt2 = float(hdr.get("CDELT2", cdelt))
    x0 = float(hdr.get("CRPIX1", (nx + 1) / 2)) - 1 - float(hdr.get("CRVAL1", 0.0)) / cdelt
    y0 = float(hdr.get("CRPIX2", (ny + 1) / 2)) - 1 - float(hdr.get("CRVAL2", 0.0)) / cdelt2
    rpix = solar_radius_px(hdr, cdelt)
    if not 0.2 * min(shape) < rpix < 0.7 * min(shape):      # full disk must fit in the image
        raise ValueError(f"solar radius {rpix:.1f} px implausible for a {shape} image")
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    x, y = (xx - x0) / rpix, (yy - y0) / rpix
    rot = np.deg2rad(float(hdr.get("CROTA2", 0.0)))          # HMI images have CROTA2 ~ 180 deg
    if abs(rot) > 1e-4:
        x, y = x * np.cos(rot) - y * np.sin(rot), x * np.sin(rot) + y * np.cos(rot)
    r2 = x * x + y * y
    on = r2 < 1.0
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    b0 = np.deg2rad(float(hdr.get("CRLT_OBS", 0.0)))
    lat = np.degrees(np.arcsin(np.clip(y * np.cos(b0) + z * np.sin(b0), -1, 1)))
    lon = np.degrees(np.arctan2(x, z * np.cos(b0) - y * np.sin(b0)))
    nan = np.float32(np.nan)
    return (np.where(on, np.sqrt(r2), nan).astype(np.float32), np.where(on, lat, nan).astype(np.float32),
            np.where(on, lon, nan).astype(np.float32), np.where(on, z, nan).astype(np.float32), rpix)


LIMB_RADII = (0.70, 0.95, 1.08, 1.12)   # Verbeeck et al. 2014 (SPoCA), optimised for SDO/AIA


def limb_weight(r, radii=LIMB_RADII):
    """f(rho) of Verbeeck et al. 2014: 0 inside r1, sinusoidal ramp to 1 at r2, 1 up to r3, ramp to 0 at r4."""
    r1, r2, r3, r4 = radii
    f = np.zeros_like(r, dtype=np.float32)
    up = (r > r1) & (r < r2)
    f[up] = np.sin(0.5 * np.pi * (r[up] - r1) / (r2 - r1)) ** 2
    f[(r >= r2) & (r <= r3)] = 1.0
    dn = (r > r3) & (r < r4)
    f[dn] = np.cos(0.5 * np.pi * (r[dn] - r3) / (r4 - r3)) ** 2
    return f


def limb_correct(img, r, rpix, med_disk, radii=LIMB_RADII):
    """Smooth limb-brightening correction of Verbeeck et al. 2014 (A&A 561, A29, Sect. 2.5):
        I_corr(rho) = m_sun * I / g(rho),  g = mean intensity of the 1-pixel-wide annulus at rho
        I_smooth    = (1 - f(rho)) I + f(rho) I_corr
    m_sun is the median on-disk intensity. Only on-disk pixels exist here (r < 1), so the off-limb
    part of the original correction (up to 1.12 R_sun) is not used."""
    out = img.copy()
    ok = np.isfinite(img) & np.isfinite(r) & (r > radii[0])
    k = np.floor(r[ok] * rpix).astype(np.int64)                  # 1-pixel annuli
    vals = img[ok]
    s = np.bincount(k, weights=vals)
    n = np.bincount(k)
    g = np.where(n > 0, s / np.maximum(n, 1), np.nan)[k]
    corr = np.where(np.isfinite(g) & (g > 0), med_disk * vals / g, vals)
    f = limb_weight(r[ok], radii)
    out[ok] = (1 - f) * vals + f * corr
    return out


def prep_euv(data, hdr, geo=None, limb=True, degr_table=None):
    """Return (I, geo, med_dns): intensity relative to the on-disk median, NaN off-disk.
    Steps: DN -> DN/s (the synoptic files are in DN per original 0.6" pixel, not exposure-normalised,
    JSOC synoptic README); optional degradation correction (aiapy formula, degradation.py);
    Verbeeck 2014 limb correction; division by the on-disk median of the corrected image (as in
    Verbeeck 2014). Because every extractor works on this relative intensity, the degradation factor
    (a per-image scalar) does not change the masks; it only matters for med_dns, the absolute on-disk
    median in DN/s, which is a solar-activity feature. med_dns is NaN without a correction table."""
    geo = geo or geometry(data.shape, hdr)
    r, rpix = geo[0], geo[4]
    exp = float(hdr.get("EXPTIME", 1.0)) or 1.0
    img = np.where(np.isfinite(data) & (data > 0) & np.isfinite(r), data / exp, np.nan).astype(np.float32)
    disk = np.isfinite(img)
    m = float(np.nanmedian(img[disk])) if disk.any() else np.nan
    med_dns = np.nan
    if degr_table is not None:
        from . import degradation as D
        fac = D.factor(int(hdr.get("WAVELNTH", 0) or 0), D.parse_tobs(hdr.get("T_OBS")), degr_table)
        if np.isfinite(fac) and fac > 0:
            med_dns = m / fac
    if limb:
        img = limb_correct(img, r, rpix, m)
    m2 = float(np.nanmedian(img[disk])) if disk.any() else np.nan
    return img / m2, geo, med_dns


def mag_on_grid(data, hdr, res=0.5):
    """HMI LOS field -> radial estimate B/mu binned on a (lat, lon) grid of `res` degrees.
    Returns (grid (nlat, nlon), lat_edges, lon_edges); NaN where no HMI pixel."""
    r, lat, lon, mu, _ = geometry(data.shape, hdr)
    ok = np.isfinite(data) & (r < R_MAX) & (mu > 0.15)
    br = data[ok] / mu[ok]
    le = np.arange(-90, 90 + res, res)
    oe = np.arange(-90, 90 + res, res)
    i = np.clip(np.digitize(lat[ok], le) - 1, 0, len(le) - 2)
    j = np.clip(np.digitize(lon[ok], oe) - 1, 0, len(oe) - 2)
    s = np.zeros((len(le) - 1, len(oe) - 1)); n = np.zeros_like(s)
    np.add.at(s, (i, j), br); np.add.at(n, (i, j), 1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan), le, oe


def sample_grid(grid, lat_edges, lon_edges, lat, lon):
    i = np.clip(np.digitize(lat, lat_edges) - 1, 0, grid.shape[0] - 1)
    j = np.clip(np.digitize(lon, lon_edges) - 1, 0, grid.shape[1] - 1)
    v = grid[i, j]
    return np.where(np.isfinite(lat) & np.isfinite(lon), v, np.nan)
