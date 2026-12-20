"""QB sacks in ScoreZone: clean card text and negative sack_yds scoring.

Kaedon 2026-12-20, from a Caleb Williams screenshot: the sack card showed
the raw booth line ("(Shotgun) C.Williams sacked at BUF 25 for -8 yards
(sack split by D.Walker and T.Parker).") and scored 0. The lost yards now
land on their own sack_yds key (never rush_yds/pass_yds, so the QB's
totals stay clean) and the client scores them at the league's rush_yd
rate and describes the play as "Sacked for a loss of N yards".
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("flask")

from utils.scorezone import extract_espn_pbp_plays, parse_pbp_play_stats

ROOT = Path(__file__).resolve().parents[1]

WILLIAMS_SACK = (
    "(Shotgun) C.Williams sacked at BUF 25 for -8 yards "
    "(sack split by D.Walker and T.Parker)."
)


def test_sack_credits_negative_sack_yds_not_a_rush():
    sl = parse_pbp_play_stats(WILLIAMS_SACK)
    assert sl == {"c.williams": {"sack_yds": -8}}


def test_sack_loss_of_wording():
    assert parse_pbp_play_stats(
        "J.Allen sacked at NYJ 30 for a loss of 9 yards (Q.Williams)."
    ) == {"j.allen": {"sack_yds": -9}}


def test_sack_no_gain_is_zero():
    assert parse_pbp_play_stats(
        "J.Allen sacked at NYJ 30 for no gain (Q.Williams)."
    ) == {"j.allen": {"sack_yds": 0}}


def test_sack_fumble_stacks_sack_yds_and_fum_lost():
    sl = parse_pbp_play_stats(
        "(Shotgun) D.Maye sacked at BUF 30 for -7 yards (E.Oliver). "
        "FUMBLES (E.Oliver), RECOVERED by BUF-G.Gaines at BUF 30.",
        team="NE",
    )
    assert sl == {"d.maye": {"sack_yds": -7, "fum_lost": 1}}


def test_espn_sacked_qb_row_carries_sack_yds_and_sacker_gets_no_row():
    payload = {
        "gamepackageJSON": {
            "drives": {
                "previous": [
                    {
                        "plays": [
                            {
                                "id": "2",
                                "text": (
                                    "T.Tagovailoa sacked at MIA 20 for -7 yards "
                                    "(M.Crosby)."
                                ),
                                "clock": {"displayValue": "9:00"},
                                "period": {"number": 2},
                                "start": {"down": 2, "distance": 10},
                                "type": {"text": "Sack"},
                                "scoringPlay": False,
                            }
                        ]
                    }
                ]
            }
        }
    }
    plays = extract_espn_pbp_plays(
        payload,
        "20260913_LV@MIA",
        name_to_pid={"maxx crosby": "300", "tua tagovailoa": "400"},
    )
    assert [p["pid"] for p in plays] == ["400"]
    assert plays[0]["stat_line"].get("sack_yds") == -7
    assert "rush_yds" not in plays[0]["stat_line"]


def test_loss_of_wording_parses_for_runs_and_catches():
    # "for a loss of N yards" used to parse to nothing at all: the card
    # leaked the raw booth line and scored 0 instead of the loss.
    assert parse_pbp_play_stats(
        "(Shotgun) D.Swift left end to CHI 20 for a loss of 3 yards (T.Parker)."
    ) == {"d.swift": {"rush_yds": -3, "carries": 1}}
    assert parse_pbp_play_stats(
        "C.Williams pass short left to D.Moore for a loss of 4 yards (T.Parker)."
    ) == {
        "c.williams": {"pass_yds": -4, "pass_cmp": 1, "pass_att": 1},
        "d.moore": {"rec": 1, "rec_yds": -4, "targets": 1},
    }


def test_blocked_field_goal_parses_as_flagged_miss():
    assert parse_pbp_play_stats(
        "C.Santos 47 yard field goal is BLOCKED (D.Walker)."
    ) == {"c.santos": {"fgmiss": 1, "fga": 1, "fgmiss_yds": 47,
                        "fg_blocked": 1, "fgmiss_40_49": 1}}


def test_scorezone_sack_js_harness():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for the JS behavioral harness")
    result = subprocess.run(
        [node, str(ROOT / "tests" / "scorezone_sack_harness.mjs")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CHECKS PASSED" in result.stdout
