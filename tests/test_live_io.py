"""swp.live data inputs (26 Oct): ACE publication rule, rtsw 1-minute fill, image target slots."""
import json

import numpy as np
import pandas as pd

from swp.live import ace as ACE
from swp.live import rtsw as RT
from swp.live.images import slots_before

T0 = pd.Timestamp("2026-11-11T06:00:00Z")


def _swepam(month, rows):
    lines = [":Issued: 2026 Nov 11 0617 UT", "#  header"]
    for t, v in rows:
        lines.append(f"{t:%Y %m %d  %H%M}   61355      0     0    5.0  {v:7.1f}   1.0e+05")
    return ("\n".join(lines) + "\n").encode()


def _mag(rows):
    lines = [":Issued: 2026 Nov 11 0617 UT"]
    for t, b in rows:
        lines.append(f"{t:%Y %m %d  %H%M}   61355      0     0    1.0  -2.0   -3.0   {b:5.1f}   10.0  200.0")
    return ("\n".join(lines) + "\n").encode()


def test_publication_rule_keeps_rows_up_to_t0_minus_2h(tmp_path):
    hours = pd.date_range(T0 - pd.Timedelta(hours=30), T0 - pd.Timedelta(hours=1), freq="1h")
    def get(url):
        if "202611" in url and "swepam" in url:
            return _swepam("202611", [(t, 400 + i) for i, t in enumerate(hours)])
        if "202611" in url and "mag" in url:
            return _mag([(t, 5.0) for t in hours])
        raise RuntimeError("404")
    fr, rep = ACE.live_frame(T0, tmp_path, pub_delay_min=77, get=get)
    assert fr.index[-1] == T0
    assert np.isfinite(fr.at[T0 - pd.Timedelta(hours=2), "V"])            # published 05:17 <= 06:00
    assert np.isnan(fr.at[T0 - pd.Timedelta(hours=1), "V"])               # published 06:17 > t0
    assert rep["gap_h"] == 1
    assert sum(f["ok"] for f in rep["files"]) == 2                        # the other months failed, reported


def test_gap_hours():
    idx = ACE.hourly_index(T0, 48)
    fr = pd.DataFrame({"V": 400.0, "N": 5, "T": 1e5, "Bt": 5, "Bz": 0}, index=idx)
    fr.loc[fr.index > T0 - pd.Timedelta(hours=8), "V"] = np.nan
    assert ACE.gap_hours(fr, T0) == 7


def _feed(src_vals, key, t_last):
    recs = []
    for src, val in src_vals.items():
        for m in range(0, 24 * 60):
            t = t_last - pd.Timedelta(minutes=m)
            recs.append({"time_tag": t.strftime("%Y-%m-%dT%H:%M:%S"), "source": src, "active": src == "SOLAR1",
                         key: None if val is None else float(val)})
    return RT.records(json.dumps(recs).encode())


def test_rtsw_fill_last_hour_with_published_minutes_only():
    idx = ACE.hourly_index(T0, 48)
    fr = pd.DataFrame({"V": 400.0, "N": 5.0, "T": 1e5, "Bt": 5.0, "Bz": 0.0}, index=idx)
    fr.loc[fr.index >= T0 - pd.Timedelta(hours=1), :] = np.nan
    t_last = T0 + pd.Timedelta(minutes=3)                                  # the feed already has minutes after t0
    wind = _feed({"ACE": 450, "SOLAR1": 470}, "proton_speed", t_last)
    mag = _feed({"ACE": 7.0}, "bt", t_last)
    out, rep = RT.fill(fr, T0, wind, mag, margin_min=10, min_minutes=30)
    assert out.at[T0 - pd.Timedelta(hours=1), "V"] == 450                  # ACE first
    assert out.at[T0 - pd.Timedelta(hours=1), "Bt"] == 7.0
    assert np.isnan(out.at[T0 - pd.Timedelta(hours=1), "N"])               # the feed has no density
    assert np.isnan(out.at[T0, "V"])                                       # t0 itself is never filled
    assert out.at[T0 - pd.Timedelta(hours=3), "V"] == 400                  # existing hours are not overwritten
    vals, srcs = RT.hourly(wind, None, T0, margin_min=10)
    assert srcs.at[T0 - pd.Timedelta(hours=1), "V"] == "ACE"
    # only ACE missing -> SOLAR1
    wind2 = _feed({"ACE": None, "SOLAR1": 470}, "proton_speed", t_last)
    out2, _ = RT.fill(fr, T0, wind2, mag)
    assert out2.at[T0 - pd.Timedelta(hours=1), "V"] == 470
    # too few published minutes in the hour (margin 40 min -> 20 minutes) -> not filled
    out3, _ = RT.fill(fr, T0, wind, mag, margin_min=40, min_minutes=30)
    assert np.isnan(out3.at[T0 - pd.Timedelta(hours=1), "V"])


def test_slots_before():
    s = slots_before(pd.Timestamp("2026-11-11T05:42:00Z"), 3)
    assert [x.strftime("%d %H:%M") for x in s] == ["11 05:40", "10 23:40", "10 17:40"]
    s = slots_before(pd.Timestamp("2026-11-11T05:39:00Z"), 1)
    assert s[0].strftime("%d %H:%M") == "10 23:40"


def test_rtsw_fill_into_float32_frame():
    """Live frames are float32: pandas 3 refused writing a float64 mean into them (live test 27 Oct)."""
    idx = ACE.hourly_index(T0, 48)
    fr = pd.DataFrame({"V": 400.0, "N": 5.0, "T": 1e5, "Bt": 5.0, "Bz": 0.0}, index=idx).astype("float32")
    fr.loc[fr.index >= T0 - pd.Timedelta(hours=1), :] = np.nan
    wind = _feed({"ACE": 339.3540425531915}, "proton_speed", T0 + pd.Timedelta(minutes=3))
    out, rep = RT.fill(fr, T0, wind, None)
    assert out.dtypes.eq("float32").all() and rep["filled"]["V"] == 1
    assert abs(out.at[T0 - pd.Timedelta(hours=1), "V"] - 339.354) < 1e-3


def test_quality_mask_ignores_only_the_nrt_bit():
    from swp.features.aia import prepare_table
    from swp.live.images import NRT_QUALITY_BITS, quality_ok
    df = pd.DataFrame({"t_obs": ["2026-10-26T23:39:05Z", "2026-10-26T17:39:05Z", "2026-10-26T11:39:05Z"],
                       "quality": [float(NRT_QUALITY_BITS), float(NRT_QUALITY_BITS | 4), 0.0], "error": ""})
    assert len(prepare_table(df)) == 1                                      # archive behaviour unchanged
    assert len(prepare_table(df, quality_ignore=NRT_QUALITY_BITS)) == 2
    assert quality_ok(NRT_QUALITY_BITS) and not quality_ok(NRT_QUALITY_BITS | 4) and quality_ok(0)


def test_rtsw_fill_only_after_the_last_published_row():
    """Hours NOAA published as bad (missing before the last published row) are not rebuilt from rtsw."""
    idx = ACE.hourly_index(T0, 48)
    fr = pd.DataFrame({"V": 400.0, "N": 5.0, "T": 1e5, "Bt": 5.0, "Bz": 0.0}, index=idx)
    fr.loc[fr.index >= T0 - pd.Timedelta(hours=1), :] = np.nan            # not yet published
    fr.loc[T0 - pd.Timedelta(hours=4), "V"] = np.nan                         # published, flagged bad
    wind = _feed({"ACE": 450}, "proton_speed", T0 + pd.Timedelta(minutes=3))
    out, rep = RT.fill(fr, T0, wind, None, after=T0 - pd.Timedelta(hours=2))
    assert out.at[T0 - pd.Timedelta(hours=1), "V"] == 450
    assert np.isnan(out.at[T0 - pd.Timedelta(hours=4), "V"]) and rep["filled"]["V"] == 1
