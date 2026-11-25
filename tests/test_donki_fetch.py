"""Phase E2a (25 Nov): scripts/live/donki_fetch.py (periods of the calls, the web view parser, the old versions wanted)."""
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "live"))
import donki_fetch as F  # noqa: E402


def test_months_never_exceed_the_60_day_limit():
    m = F.months("2010-06", dt.date(2026, 11, 25))
    assert m[0] == (dt.date(2010, 6, 1), dt.date(2010, 6, 30)) and m[-1] == (dt.date(2026, 11, 1), dt.date(2026, 11, 25))
    assert len(m) == 198 and max((b - a).days for a, b in m) == 30
    assert all(m[i][1] + dt.timedelta(days=1) == m[i + 1][0] for i in range(len(m) - 1))      # no gap, no overlap
    p = F.periods("scoreboard", "2010-06", dt.date(2026, 11, 25))
    assert p[0] == ("2010", dt.date(2010, 1, 1), dt.date(2010, 12, 31)) and p[-1][2] == dt.date(2026, 11, 25)


def _page(event, versions):
    payload = 'x:["$","div",null,{"id":"41050-1","versions":%s,"event":%s}]\n' % (json.dumps(versions), json.dumps(event))
    half = len(payload) // 2                                    # the payload comes split over several pushes
    return "<html><script>self.__next_f.push([1,%s])</script><script>self.__next_f.push([1,%s])</script></html>" % (
        json.dumps(payload[:half]), json.dumps(payload[half:]))


def test_view_event_and_row():
    ev = {"nuggetID": 41050, "nuggetVersionID": 1, "speed": 1379, "latitude": -9, "longitude": -14, "halfAngle": 37,
          "time21_5": "2025-09-04T22:02:00.000Z", "isMostAccurate": True, "catalog": "M2M_CATALOG",
          "nugget": {"id": 41050, "versionId": 1, "submittedDate": "$D2025-09-05T14:04:28.000Z", "level": 0,
                     "note": 'a "quoted" note with {braces} and a back\\slash'}}
    got = F.view_event(_page(ev, ["4", "3", "2", "1"]))
    assert got["nugget"]["note"] == ev["nugget"]["note"] and got["_versions"] == ["4", "3", "2", "1"]
    row = F.version_row(got, "cmeanalysis")
    assert (row["id"], row["version"], row["submitted"], row["speed"]) == (41050, 1, "2025-09-05T14:04:28.000Z", 1379)
    assert F.view_event("<html>no payload</html>") is None


def test_wanted_versions(tmp_path):
    (tmp_path / "raw" / "cmeanalysis").mkdir(parents=True)
    (tmp_path / "raw" / "enlil").mkdir(parents=True)
    (tmp_path / "raw" / "cmeanalysis" / "cmeanalysis_202509.json").write_text(json.dumps([
        {"link": "https://ccmc.gsfc.nasa.gov/DONKI/view/CMEAnalysis/41050/-1", "versionId": 3},
        {"link": "https://ccmc.gsfc.nasa.gov/DONKI/view/CMEAnalysis/41051/-1", "versionId": 1}]))
    (tmp_path / "raw" / "enlil" / "enlil_202509.json").write_text(json.dumps([
        {"simulationID": "WSA-ENLIL/41023/1"}, {"simulationID": "WSA-ENLIL/41060/2"}]))
    assert F.wanted_versions(tmp_path) == [("cmeanalysis", 41050, 1), ("cmeanalysis", 41050, 2), ("cmeanalysis", 41050, 3),
                                           ("enlil", 41060, 1), ("enlil", 41060, 2)]
