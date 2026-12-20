"""ScoreZone safeties + special-teams card text.

A safety was not modeled anywhere: the defending DST got no credit, the
ball carrier's card hid it behind a bare "Run", and the as-of score walk
distrusted any game containing one. The DST now gets a def_safety row
(ESPN association + Tank01 text fallback), scored at the league's safety
rate ("safety" / "safe"), and the affected cards name the safety.
Special-teams synthetic cards synthesize clean text from the kick
classification instead of printing the raw booth line.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("flask")

from utils.scorezone import extract_espn_pbp_plays

ROOT = Path(__file__).resolve().parents[1]
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")


def _espn_payload(text, *, drive_team="CHI", ptype="Rush"):
    return {"gamepackageJSON": {"drives": {"previous": [{
        "team": {"abbreviation": drive_team},
        "plays": [{
            "id": "4017729997777", "sequenceNumber": "99", "text": text,
            "type": {"text": ptype}, "scoringPlay": False,
            "period": {"number": 4}, "clock": {"displayValue": "2:00"},
            "start": {"down": 1, "distance": 10, "possessionText": "CHI 2"},
            "end": {"possessionText": "CHI 0"},
        }],
    }]}}}


def test_espn_safety_credits_defending_dst():
    plays = extract_espn_pbp_plays(
        _espn_payload(
            "D.Swift up the middle tackled in End Zone for -2 yards, SAFETY."
        ),
        "20261220_BUF@CHI",
        name_to_pid={"dandre swift": "100"},
        team_to_def_pid={"BUF": "900", "CHI": "901"},
    )
    dst_rows = [p for p in plays if p["pid"] == "900"]
    assert len(dst_rows) == 1
    assert dst_rows[0]["stat_line"] == {"def_safety": 1}
    # The ball carrier keeps his -2 rushing yards.
    swift = [p for p in plays if p["pid"] == "100"]
    assert swift and swift[0]["stat_line"].get("rush_yds") == -2


def test_espn_sack_safety_credits_dst_and_qb_keeps_sack_yds():
    plays = extract_espn_pbp_plays(
        _espn_payload(
            "C.Williams sacked in End Zone for -10 yards, SAFETY.",
            ptype="Sack",
        ),
        "20261220_BUF@CHI",
        name_to_pid={"caleb williams": "200"},
        team_to_def_pid={"BUF": "900", "CHI": "901"},
    )
    dst_rows = [p for p in plays if p["pid"] == "900"]
    assert len(dst_rows) == 1
    assert dst_rows[0]["stat_line"] == {"def_safety": 1}
    qb = [p for p in plays if p["pid"] == "200"]
    assert qb and qb[0]["stat_line"].get("sack_yds") == -10


def test_special_teams_cards_synthesize_clean_desc():
    # The synthetic special-teams card must never print the booth line.
    assert "desc: play.play_text || ''" not in SCOREZONE_JS
    for snippet in (
        "'Blocked punt'",
        "'Onside kick recovered'",
        "' return TD'",
        "' return · fumble lost'",
        "kick.return_yards",
    ):
        assert snippet in SCOREZONE_JS


def test_scorezone_safety_js_harness():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for the JS behavioral harness")
    result = subprocess.run(
        [node, str(ROOT / "tests" / "scorezone_safety_harness.mjs")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CHECKS PASSED" in result.stdout
