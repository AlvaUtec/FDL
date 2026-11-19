"""Phase E (19 Nov): the Richardson & Cane list and the CME hour mask of scripts/live/phase_e_check.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "live"))
import phase_e_check as E  # noqa: E402

# the real page's shapes: header cells, line breaks inside a cell, a suffix, a day without zero padding, '...'
HTML = """<table><thead><tr><td><b>Disturbance Y/M/D (UT)</b></td><td><b>ICME start</b></td><td>end</td></tr></thead>
 <tr align="center"><td>1996/05/27 1500 </td><td>1996/05/27 1500 </td><td> 1996/05/29 0300 </td><td>... </td></tr>
 <tr align="center"><td>\n\n2024/09/4 1400 (A)</td><td> 2024/09/04 1300 </td><td> 2024/09/05 0200 </td><td>2</td></tr>
 <tr align="center"><td>\n\n2026/07/03 1100 </td><td> 2026/07/04 0100 </td><td> 2026/07/06 1500 </td><td>&nbsp;</td></tr>
 <tr align="center"><td>\n\n\n</table><p>Revised July  23, 2026 ... revised after they are initially posted</p>"""


def test_parse_rows_and_revision():
    ev = E.parse_rc(HTML)
    assert len(ev) == 3
    assert ev.disturbance.iloc[1] == pd.Timestamp("2024-09-04 14:00", tz="UTC")
    assert ev.start.iloc[1] == pd.Timestamp("2024-09-04 13:00", tz="UTC")       # the earlier of the two
    assert ev.end.iloc[2] == pd.Timestamp("2026-07-06 15:00", tz="UTC")
    assert E.revised(HTML) == pd.Timestamp("2026-07-23", tz="UTC")


def test_parse_refuses_a_broken_row():
    bad = '<tr><td>2020/01/01 0000</td><td>...</td><td>2020/01/02 0000</td></tr>'
    with pytest.raises(ValueError):
        E.parse_rc(bad)


def test_mask_bounds_and_merge():
    ev = pd.DataFrame({"start": pd.to_datetime(["2020-01-01 00:00", "2020-01-03 00:00"], utc=True),
                       "end": pd.to_datetime(["2020-01-01 10:00", "2020-01-03 05:00"], utc=True)})
    S, F = E.intervals(ev, 48)
    assert len(S) == 1                                                            # 01-01 + 58 h overlaps 01-03
    t = pd.to_datetime(["2019-12-31 23:00", "2020-01-01 00:00", "2020-01-05 05:00", "2020-01-05 06:00"], utc=True)
    assert E.in_intervals(t.as_unit("ns").asi8, S, F).tolist() == [False, True, True, False]
    S0, F0 = E.intervals(ev, 0)
    assert len(S0) == 2
    assert E.in_intervals(pd.to_datetime(["2020-01-02 00:00"], utc=True).as_unit("ns").asi8, S0, F0).tolist() == [False]


def test_target_hours_and_perfect():
    T = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 06:00"], utc=True)
    tau = E.target_ns(T, 3)
    assert pd.to_datetime(tau[1], utc=True).tolist() == list(pd.to_datetime(
        ["2020-01-01 07:00", "2020-01-01 08:00", "2020-01-01 09:00"], utc=True))
    p = np.array([[400.0, 410, 420]])
    Y = np.array([[500.0, np.nan, 700]])
    cme = np.array([[True, True, False]])
    assert E.perfect(p, Y, cme).tolist() == [[500.0, 410.0, 420.0]]               # no observation: the system stays


def test_empty_list():
    S, F = E.intervals(pd.DataFrame({"start": pd.to_datetime([], utc=True), "end": pd.to_datetime([], utc=True)}))
    assert not E.in_intervals(np.array([0, 1], np.int64), S, F).any()
