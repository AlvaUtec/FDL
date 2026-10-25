import numpy as np
import pandas as pd
import pytest

pytest.importorskip("astropy")
from astropy.io import fits  # noqa: E402

from swp.aia.features import process_target  # noqa: E402
from swp.aia.image import geometry  # noqa: E402
from swp.features import aia  # noqa: E402

N = 512


def _hdr(w, t):
    h = fits.Header()
    h["CRPIX1"] = h["CRPIX2"] = (N + 1) / 2
    h["CDELT1"] = h["CDELT2"] = 4.8
    h["RSUN_OBS"] = 960.0                                  # 200 px at 4.8"/px
    h["R_SUN"] = 800.0                                     # like the synoptic files: R_SUN of the 4x image
    h["CRLT_OBS"] = 4.0
    h["EXPTIME"] = 2.0
    h["QUALITY"] = 0
    h["WAVELNTH"] = w
    h["T_OBS"] = t
    return h


def _scene(d, t, ch_lon=20.0, seed=0):
    """CH (dark in 171/193/211, unipolar), filament (dark in 193/211, bipolar), limb brightening."""
    rng = np.random.default_rng(seed)
    r, lat, lon, mu, _ = geometry((N, N), _hdr(193, t))
    on = np.isfinite(r)
    ch = (np.abs(lat - 5) < 9) & (np.abs(lon - ch_lon) < 9)
    fil = (np.abs(lat + 25) < 2) & (np.abs(lon + 20) < 15)
    paths = {}
    # quiet Sun ~400 / 500 / 80 DN/s (EXPTIME 2 s); CH at 40 / 15 / 10 % (weak contrast in 171)
    for w, qs, chf, ff in ((171, 800, 0.4, 0.9), (193, 1000, 0.15, 0.35), (211, 160, 0.10, 0.35)):
        img = np.where(on, qs * (1 + 0.6 * np.nan_to_num(r) ** 6) * np.exp(rng.normal(0, 0.1, (N, N))), 0.0)
        img[ch] *= chf
        img[fil] *= ff
        p = d / f"{w}_{seed}.fits"
        fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(img.astype(np.int16), header=_hdr(w, t))]).writeto(p)
        paths[w] = str(p)
    hm = fits.Header()
    hm["CRPIX1"] = hm["CRPIX2"] = (N + 1) / 2
    hm["CDELT1"] = hm["CDELT2"] = 4.0
    hm["RSUN_OBS"] = 960.0
    hm["CRLT_OBS"] = 4.0
    hm["CROTA2"] = 180.0
    r2, lat2, lon2, mu2, _ = geometry((N, N), hm)
    B = np.where(np.isfinite(r2), rng.normal(0, 3, (N, N)), np.nan)
    c2 = (np.abs(lat2 - 5) < 9) & (np.abs(lon2 - ch_lon) < 9)
    B[c2] += 8 * mu2[c2]
    f2 = (np.abs(lat2 + 25) < 4) & (np.abs(lon2 + 20) < 15)
    B[f2] += np.where(lat2[f2] > -25, 20, -20)
    p = d / f"hmi_{seed}.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(B.astype(np.float32), header=hm)]).writeto(p)
    paths["hmi"] = str(p)
    return paths


@pytest.fixture(autouse=True)
def _no_kmunet(monkeypatch, tmp_path_factory):
    """By default no U-Net weights: kmunet is NaN and vote = ca AND chm (test_kmunet_* train their own)."""
    from swp.aia import unet as U
    monkeypatch.setenv("SWP_KMUNET", str(tmp_path_factory.mktemp("nokm") / "missing.pt"))
    U._MODEL.clear()
    yield
    U._MODEL.clear()


def test_extractors_find_ch_and_reject_filament(tmp_path):
    f = process_target(_scene(tmp_path, "2015-03-01T11:40:05Z"))
    expected = np.deg2rad(18) ** 2 / (2 * np.pi)
    assert np.isnan(f.get("vote_frac", np.nan))            # vote needs all three extractors
    for ex in ("ca", "chm"):                               # magnetic check removes the filament
        assert abs(f[f"{ex}_frac_low"] - expected) / expected < 0.15, ex
        assert f[f"{ex}_lon-20"] < 0.1 * expected, ex
        assert f[f"{ex}_imbalance"] > 0.5, ex
    assert np.isnan(f.get("kmunet_frac", np.nan))           # no weights -> no kmunet features
    assert f["ca_lon+20"] > f["ca_lon+10"] > 0


def test_lagged_table_no_leak(tmp_path):
    rows = []
    for k, t in enumerate(pd.date_range("2015-03-01 05:40:05", periods=8, freq="6h")):
        p = _scene(tmp_path, t.strftime("%Y-%m-%dT%H:%M:%S.84Z"), -40 + 3.3 * k, seed=k)
        if t.hour not in (11, 23):
            p = {193: p[193], 211: p[211]}
        rows.append({**process_target(p), "target_utc": f"{t:%Y-%m-%dT%H:%M}", "error": ""})
    df = pd.DataFrame(rows)
    df["t_obs"] = pd.to_datetime(df.t_obs.str.replace("Z", ""), utc=True)
    (tmp_path / "feat").mkdir()
    df.to_parquet(tmp_path / "feat" / "ch_2015.parquet")
    t0 = pd.date_range("2015-03-02 00:00", periods=4, freq="6h", tz="UTC").as_unit("ns")
    X, names, info = aia.build_features(t0.asi8, {"lags_days": [0], "dir": "feat"}, tmp_path)
    assert info["coverage_lag0_chm"] == 1.0 and info["coverage_lag0_ca"] == 1.0
    ca = X[:, names.index("ca_frac_lag0d")]
    assert np.all(np.isfinite(ca))
    assert "ca_unc_lag0d" in names and "logI193_mean_lag0d" in names
    # 06 and 18 UT issues: only 193/211 targets 20 min before; CHIMERA falls back to the 6 h older one
    chm_ok = np.isfinite(X[:, names.index("chm_frac_lag0d")])
    assert chm_ok.all()


def test_verbeeck_limb_correction_flattens_profile():
    from swp.aia.image import limb_weight, prep_euv
    h = _hdr(193, "2015-03-01T11:40:05Z")
    r, lat, lon, mu, rpix = geometry((N, N), h)
    img = np.where(np.isfinite(r), 1000 * (1 + 0.8 * np.nan_to_num(r) ** 8), 0.0).astype(np.float32)
    I, _, _ = prep_euv(img, h)
    edge, centre = np.nanmean(I[(r > 0.96) & (r < 0.99)]), np.nanmean(I[r < 0.5])
    assert abs(edge / centre - 1) < 0.05                    # raw image: 1.6x brighter at the edge
    assert limb_weight(np.array([0.5, 0.7, 0.95, 1.0, 1.2])).tolist() == [0, 0, 1, 1, 0]


def test_degradation_formula(tmp_path):
    from swp.aia import degradation as D
    p = tmp_path / "t.txt"
    p.write_text(
        "DATE VER_NUM WAVE_STR WAVELNTH T_START T_STOP EFFA_P1 EFFA_P2 EFFA_P3 EFF_AREA EFF_WVLN\n"
        "2020-11-19 10 193_THIN 193 2010-03-24T00:00:00.000Z 2015-01-01T00:00:00.000Z 0.0 0.0 0.0 2.0 193\n"
        "2020-11-19 10 193_THIN 193 2015-01-01T00:00:00.000Z 2030-01-01T00:00:00.000Z -1e-4 0.0 0.0 1.5 193\n")
    D.load_table.cache_clear()
    assert np.isclose(D.factor(193, "2012-01-01", p), 1.0)
    assert np.isclose(D.factor(193, "2015-01-11", p), 0.75 * (1 - 1e-3))
    assert np.isnan(D.factor(171, "2015-01-11", p))


def test_radius_from_rsun_obs_not_full_res_r_sun():
    from swp.aia.image import solar_radius_px
    h = _hdr(193, "2015-03-01T11:40:05Z")
    assert np.isclose(solar_radius_px(h), 200.0)
    r = geometry((N, N), h)[0]
    assert np.isclose(np.isfinite(r).mean(), np.pi * 200 ** 2 / N ** 2, rtol=0.01)
    real = {"CDELT1": 2.4, "RSUN_OBS": 967.470276, "R_SUN": 1614.9375}   # header of a real synoptic 171 file
    assert abs(solar_radius_px(real) - 403.1) < 0.1


def test_hmi_rotated_to_euv_time():
    from swp.aia.extractors import br_on_aia, synodic_rate
    le = oe = np.arange(-90, 90.5, 0.5)
    grid = np.zeros((len(le) - 1, len(oe) - 1))
    grid[:, (oe[:-1] >= 0) & (oe[:-1] < 1)] = 10.0                 # feature at CM longitude 0-1 deg at HMI time
    lat = np.zeros(4, np.float32)
    lon = np.array([0.5, 13.0, 13.7, 20.0], np.float32)
    assert br_on_aia((grid, le, oe), (None, lat, lon), 0.0).tolist() == [10, 0, 0, 0]
    assert 13.2 < synodic_rate(0.0) < 13.3
    assert br_on_aia((grid, le, oe), (None, lat, lon), 1.0).tolist() == [0, 0, 10, 0]   # 1 day later: ~13.3 deg W


def test_targets_get_latest_earlier_hmi(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "aia"))
    from extract_features import targets_for_year
    rows = []
    for t in ("2015-01-01T05:40", "2015-01-01T11:40", "2015-01-01T17:40", "2015-01-02T05:40"):
        for w in ("193", "211"):
            rows.append((t, w, f"{w}/{t[:13]}.fits"))
    rows += [("2015-01-01T11:40", "hmi", "hmi/a.fits"), ("2014-12-31T23:40", "hmi", "hmi/b.fits")]
    (tmp_path / "index").mkdir()
    for t, w, f in rows:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_bytes(b"x")
    df = pd.DataFrame(rows, columns=["target_utc", "wave", "file"]).assign(status="ok")
    df[df.target_utc.str[:4] == "2015"].to_csv(tmp_path / "index" / "index_2015.csv", index=False)
    df[df.target_utc.str[:4] == "2014"].to_csv(tmp_path / "index" / "index_2014.csv", index=False)
    tg = targets_for_year(tmp_path, 2015)
    assert tg["2015-01-01T05:40"]["hmi"].endswith("b.fits")        # 6 h older, from the previous year
    assert tg["2015-01-01T11:40"]["hmi"].endswith("a.fits")
    assert tg["2015-01-01T17:40"]["hmi"].endswith("a.fits")
    assert "hmi" not in tg["2015-01-02T05:40"]                     # 18 h old: too old


def test_obs_time_formats():
    from swp.aia.features import obs_time
    assert str(obs_time({"T_OBS": "2016.04.01_10:59:60_TAI"})) == "2016-04-01 11:00:00"   # seen in a real HMI file
    assert str(obs_time({"T_OBS": "2016-03-01T11:40:05.84Z"})) == "2016-03-01 11:40:05.840000"
    assert obs_time({}) is None


def test_richardson_lucy_restores_contrast(tmp_path):
    from scipy import ndimage
    from swp.aia.psf import load_psf, richardson_lucy
    n = 256
    yy, xx = np.mgrid[:n, :n]
    psf = np.exp(-((xx - n / 2) ** 2 + (yy - n / 2) ** 2) / (2 * 3.0 ** 2)) + 1e-4   # core + flat scatter
    np.save(tmp_path / "psf_193.npy", (psf / psf.sum()).astype(np.float32))
    p = load_psf(193, str(tmp_path), 128)                                            # binned 2x2
    assert p.shape == (128, 128) and np.isclose(p.sum(), 1, atol=1e-5)
    p = load_psf(193, str(tmp_path), 256)
    truth = np.full((n, n), 100.0)
    truth[100:140, 100:140] = 10.0                                                    # dark "hole"
    blurred = np.real(np.fft.ifft2(np.fft.fft2(truth) * np.fft.fft2(np.fft.ifftshift(p))))
    out = richardson_lucy(blurred, p, iterations=25)
    hole = (slice(110, 130), slice(110, 130))
    assert out[hole].mean() < blurred[hole].mean() - 2                                 # darker after deconvolution
    assert abs(out[20:60, 20:60].mean() - 100) < 2                                     # flux kept away from it
    assert ndimage.sum(out) == pytest.approx(ndimage.sum(blurred), rel=0.01)


def test_kmunet_extractor_and_vote_unc(tmp_path, monkeypatch):
    """kmunet with (untrained, random) weights: runs through process_target, stays inside r < R_MAX,
    feeds vote (2 of 3) and vote_unc."""
    torch = pytest.importorskip("torch")
    import json

    from swp.aia import extractors as E
    from swp.aia import unet as U
    from swp.aia.features import process_target as pt
    from swp.aia.image import R_MAX
    torch.manual_seed(0)
    net = U.build_unet(4, 2)
    w = tmp_path / "unet.pt"
    torch.save(net.state_dict(), w)
    json.dump({"base": 4, "depth": 2}, open(str(w) + ".json", "w"))
    monkeypatch.setenv("SWP_KMUNET", str(w))
    U._MODEL.clear()
    paths = _scene(tmp_path, "2015-03-01T11:40:05Z")
    f, masks, (I193, geo) = pt(paths, with_masks=True)
    m = masks["kmunet"]
    assert m is not None and m.shape == I193.shape
    assert not m[~(np.isfinite(geo[0]) & (geo[0] < R_MAX))].any()
    assert np.isfinite(f["kmunet_frac"])
    trio = [masks["kmunet"], masks["ca"], masks["chm"]]
    assert np.array_equal(masks["vote"], np.sum(trio, axis=0) >= 2)
    n = np.sum(trio, axis=0)
    v = (n >= 2).sum()
    want = ((n >= 1).sum() - (n == 3).sum()) / v if v else np.nan
    assert np.isclose(f["vote_unc"], want, equal_nan=True)


def test_vote_unc_values():
    from swp.aia import extractors as E
    a = np.zeros((4, 4), bool); b = a.copy(); c = a.copy()
    a[:2] = True; b[:2] = True; c[:1] = True               # rows 0: 3 votes, row 1: 2 votes
    assert np.isclose(E.vote_unc([a, b, c]), (8 - 4) / 8)
    assert np.isclose(E.vote_unc([a, b, None]), 0.0)      # two methods that agree exactly
    assert np.isnan(E.vote_unc([a, None, None]))


def test_vote_only_from_full_targets_and_unc_in_own_group(tmp_path):
    """vote (and vote_unc) are taken only from targets with all three extractors, even when an older
    file holds a 2-of-2 vote at 05:40; ca_unc / vote_unc belong to their extractor's arm."""
    t = pd.to_datetime(["2015-03-01 23:40", "2015-03-02 05:40"], utc=True)
    df = pd.DataFrame({"target_utc": ["2015-03-01T23:40", "2015-03-02T05:40"], "error": "", "quality": 0.0,
                       "t_obs": t, "has171": [1.0, 0.0], "logI193_mean": [0.0, 0.0], "bright_cm30": [0.1, 0.1],
                       "th_frac": [0.01, 0.02], "ca_frac": [0.03, 0.04], "ca_unc": [0.2, 0.3],
                       "vote_frac": [0.05, 0.99], "vote_unc": [0.5, 0.9]})
    (tmp_path / "feat").mkdir()
    df.to_parquet(tmp_path / "feat" / "ch_2015.parquet")
    t0 = pd.DatetimeIndex(["2015-03-02 06:00"], tz="UTC").as_unit("ns")
    cfg = {"lags_days": [0], "dir": "feat", "extractors": ["th", "vote"]}
    X, names, _ = aia.build_features(t0.asi8, cfg, tmp_path)
    assert X[0, names.index("vote_frac_lag0d")] == pytest.approx(0.05)      # 23:40, not the 05:40 one
    assert X[0, names.index("vote_unc_lag0d")] == pytest.approx(0.5)
    assert X[0, names.index("th_frac_lag0d")] == pytest.approx(0.02)        # th: the latest target
    assert "ca_unc_lag0d" not in names                                       # not in the th / vote arms


def test_availability_flag(tmp_path):
    """X3a: aia_available = 1 where image features exist, 0 before the images (features NaN there)."""
    t = pd.to_datetime(["2015-03-01 23:40"], utc=True)
    df = pd.DataFrame({"target_utc": ["2015-03-01T23:40"], "error": "", "quality": 0.0, "t_obs": t,
                       "has171": [1.0], "logI193_mean": [0.0], "bright_cm30": [0.1], "th_frac": [0.01]})
    (tmp_path / "feat").mkdir()
    df.to_parquet(tmp_path / "feat" / "ch_2015.parquet")
    t0 = pd.DatetimeIndex(["2005-01-01 00:00", "2015-03-02 00:00"], tz="UTC").as_unit("ns")
    cfg = {"lags_days": [0], "dir": "feat", "extractors": ["th"], "availability_flag": True}
    X, names, info = aia.build_features(t0.asi8, cfg, tmp_path)
    assert names[-1] == "aia_available"
    assert list(X[:, -1]) == [0.0, 1.0]
    assert np.isnan(X[0, names.index("th_frac_lag0d")]) and info["frac_available"] == 0.5
    X2, names2, _ = aia.build_features(t0.asi8, {**cfg, "availability_flag": False}, tmp_path)
    assert "aia_available" not in names2 and X2.shape[1] == X.shape[1] - 1


def test_cm_timeline_alignment(tmp_path):
    """X3d-A: each hole appears at its central-meridian passage time: past offsets from the CM slice,
    future ones from the longitude band where the hole is now (13.2 deg/day)."""
    lon = {f"kmunet_lon{a:+d}": [0.0] for a in range(-60, 60, 10)}
    lon["kmunet_lon-20"] = [0.5]                                  # 0.05 per degree, 20-10 deg east
    df = pd.DataFrame({"target_utc": ["2015-03-01T23:40"], "error": "", "quality": 0.0,
                       "t_obs": pd.to_datetime(["2015-03-01 23:40"], utc=True), "has171": [1.0],
                       "logI193_mean": [0.0], "bright_cm30": [0.1], "kmunet_frac": [0.1],
                       "kmunet_frac_cm15": [0.3], **lon})
    (tmp_path / "feat").mkdir()
    df.to_parquet(tmp_path / "feat" / "ch_2015.parquet")
    t0 = pd.DatetimeIndex(["2015-03-02 00:00"], tz="UTC").as_unit("ns")
    offs = [-1.0, 0.0, 1.5, 5.0]
    cfg = {"lags_days": [0], "dir": "feat", "extractors": ["kmunet"], "ch_lags": False,
           "cmt": {"offsets_days": offs}}
    X, names, _ = aia.build_features(t0.asi8, cfg, tmp_path)
    v = dict(zip(names, X[0]))
    assert not any(n.startswith("kmunet_frac_lag") for n in names)     # ch_lags off: only the timeline
    assert "logI193_mean_lag0d" in names                                 # global features stay
    assert np.isnan(v["kmunet_cmt-1.0d"])                                # no image within 6 h of t0 - 1 d
    assert v["kmunet_cmt+0.0d"] == pytest.approx(0.01)                   # CM slice / 30 deg
    assert v["kmunet_cmt+1.5d"] == pytest.approx(0.05)                   # L = -20 deg -> band [-20, -10)
    assert np.isnan(v["kmunet_cmt+5.0d"])                                # beyond 60 deg east


def test_cm_modified_idea_c(tmp_path):
    """X3c: CM area x latitude weight and x |B_r|, past offsets only; no hole -> 0; images without
    a magnetogram are skipped for absB (the latest one with B within the gap is used)."""
    t = pd.to_datetime(["2015-09-06 05:40", "2015-09-06 11:40", "2015-09-06 23:40"], utc=True)
    df = pd.DataFrame({"target_utc": [str(x) for x in t], "error": "", "quality": 0.0, "t_obs": t,
                       "has171": 1.0, "logI193_mean": 0.0, "bright_cm30": 0.1, "kmunet_frac": 0.1,
                       "kmunet_frac_cm15": [0.3, 0.0, 0.3], "kmunet_lat_cm30": [7.25, np.nan, 22.25],
                       "kmunet_br_mean": [-4.0, np.nan, np.nan],
                       **{f"kmunet_lon{a:+d}": 0.0 for a in range(-60, 60, 10)}})
    (tmp_path / "feat").mkdir()
    df.to_parquet(tmp_path / "feat" / "ch_2015.parquet")
    t0 = pd.DatetimeIndex(["2015-09-06 06:00", "2015-09-06 12:00", "2015-09-07 00:00"], tz="UTC").as_unit("ns")
    cfg = {"lags_days": [0], "dir": "feat", "extractors": ["kmunet"], "ch_lags": False, "magnetic": False,
           "cmt": {"offsets_days": [-0.5, 0.0, 1.0], "modifiers": ["lat", "absB"], "lat_sigma": 15.0,
                   "max_gap_h": 13}}
    X, names, _ = aia.build_features(t0.asi8, cfg, tmp_path)
    v0, v1, v2 = (dict(zip(names, x)) for x in X)
    assert "kmunet_cmL+1.0d" not in names and "kmunet_cmB+1.0d" not in names      # past offsets only
    assert abs(aia.b0_deg(t[:1].as_unit("ns").asi8)[0] - 7.25) < 0.05                             # early September
    assert v0["kmunet_cmL+0.0d"] == pytest.approx(0.01)                   # 05:40: hole at B0 -> weight 1
    assert v0["kmunet_cmB+0.0d"] == pytest.approx(0.04)                   # 0.01 x |-4 G|
    assert np.isnan(v0["kmunet_cmL-0.5d"])                                # no image before t0 - 12 h
    assert v1["kmunet_cmL+0.0d"] == pytest.approx(0.0)                    # 11:40: no hole in the slice -> 0
    assert v1["kmunet_cmB+0.0d"] == pytest.approx(0.0)                    # no hole: 0 even without HMI
    assert v2["kmunet_cmL+0.0d"] == pytest.approx(0.01 * np.exp(-1), rel=1e-3)   # 15 deg from B0
    assert v2["kmunet_cmB+0.0d"] == pytest.approx(0.0)                    # 23:40 has no B -> 11:40 (no hole)


def test_solar_cycle_features_use_only_past_months():
    """Trailing means of complete months published before t0 (month end + 7 d); trend sign."""
    from swp.features import solar_cycle as SC
    months = pd.period_range("2019-01", "2021-12", freq="M").astype(str)
    v = np.arange(len(months), dtype=float)                          # rising index: 0, 1, 2, ...
    df = pd.DataFrame({"month": months, "ssn": v, "f107": 100 + v})
    df["end"] = pd.to_datetime(df.month + "-01", utc=True) + pd.offsets.MonthBegin(1)
    t0 = pd.DatetimeIndex(["2021-01-05 00:00", "2021-01-09 00:00"], tz="UTC").as_unit("ns")
    X, names, _ = SC.build_features(t0.asi8, {"publish_lag_days": 7}, None, monthly=df)
    f = {n: X[:, i] for i, n in enumerate(names)}
    # 2021-01-05: December 2020 (index 23) not yet published (ends 2021-01-01 + 7 d) -> last = Nov (22)
    assert f["ssn_mean_3m"][0] == pytest.approx((20 + 21 + 22) / 3)
    assert f["ssn_mean_3m"][1] == pytest.approx((21 + 22 + 23) / 3)          # December available now
    assert f["ssn_mean_13m"][1] == pytest.approx(np.mean(np.arange(11, 24)))
    assert f["ssn_trend_12m"][1] == pytest.approx(6.0)                          # rising: +6 per half-year
    assert f["f107_mean_3m"][1] == pytest.approx(100 + (21 + 22 + 23) / 3)
