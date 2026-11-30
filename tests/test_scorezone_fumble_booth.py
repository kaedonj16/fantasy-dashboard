"""Fumble handling in the booth-line parser (the live ESPN/Sleeper path).

Before this fix the live path scored lost fumbles 0: parse_pbp_play_stats
intentionally left fumbles unscored, so a lost fumble never carried
fum_lost, the feed had nothing to kind as 'neg', and Moments could only
guess from raw text. The parser now credits fum_lost only on positive
evidence the opponent recovered the ball.
"""
from utils.scorezone_alt_pbp import (
    extract_espn_pbp_plays,
    parse_pbp_play_stats,
)

MAYE_TEXT = (
    "D.Maye sacked at BUF 30 for -7 yards (E.Oliver). "
    "FUMBLES (E.Oliver) [E.Oliver], RECOVERED by BUF-G.Gaines at BUF 30."
)


def test_espn_sack_fumble_lost_scores_fum_lost():
    sl = parse_pbp_play_stats(MAYE_TEXT, team="NE")
    assert sl["d.maye"]["fum_lost"] == 1


def test_run_fumble_lost_scores_fum_lost_and_keeps_yards():
    sl = parse_pbp_play_stats(
        "J.Cook up the middle to BUF 40 for 12 yards (T.Bernard). "
        "FUMBLES (T.Bernard), RECOVERED by KC-C.Jones at BUF 40.",
        team="BUF",
    )
    assert sl["j.cook"]["rush_yds"] == 12
    assert sl["j.cook"]["fum_lost"] == 1


def test_own_team_recovery_is_not_lost():
    sl = parse_pbp_play_stats(
        "J.Cook up the middle to BUF 40 for 12 yards (T.Bernard). "
        "FUMBLES (T.Bernard), RECOVERED by BUF-J.Cook at BUF 40.",
        team="BUF",
    )
    assert "fum_lost" not in sl.get("j.cook", {})
    assert sl["j.cook"]["rush_yds"] == 12


def test_fumble_out_of_bounds_is_not_lost():
    sl = parse_pbp_play_stats(
        "J.Cook up the middle to BUF 40 for 12 yards. "
        "FUMBLES, ball out of bounds at BUF 40.",
        team="BUF",
    )
    assert "fum_lost" not in sl.get("j.cook", {})


def test_fumble_without_team_context_stays_unscored():
    # No drive team -> opponent recovery cannot be verified -> safe 0.
    sl = parse_pbp_play_stats(MAYE_TEXT)
    assert "fum_lost" not in sl.get("d.maye", {})


def test_own_recovery_in_end_zone_keeps_td_credit():
    # A teammate recovering a fumble in the end zone scores: the fumble
    # must not suppress the TD the offense actually kept.
    sl = parse_pbp_play_stats(
        "J.Cook up the middle to KC 1 for 4 yards. FUMBLES, "
        "RECOVERED by BUF-D.Knox in the end zone, TOUCHDOWN.",
        team="BUF",
    )
    # TD credit survives on the play (the parser credits the ball carrier;
    # recoverer-specific TD credit is a separate attribution problem).
    assert sl["j.cook"].get("rush_td") == 1
    assert "fum_lost" not in sl.get("j.cook", {})


def test_lost_fumble_still_suppresses_offensive_td():
    sl = parse_pbp_play_stats(
        "D.Montgomery up the middle for 2 yards, fumble, TOUCHDOWN Seattle.",
        team="DET",
    )
    assert "rush_td" not in sl.get("d.montgomery", {})


def test_muffed_punt_lost_scores_returner_fum_lost():
    # Drive team is the punting team (KC); recovery BY KC is the returner's
    # loss. The fumbler is the returner, not the punter.
    sl = parse_pbp_play_stats(
        "M.Araiza punts 48 yards to DEN 12. K.Williams to DEN 20 for 8 yards "
        "(J.Watson). FUMBLES (J.Watson), RECOVERED by KC-J.Watson at DEN 20.",
        team="KC",
    )
    assert sl["k.williams"]["fum_lost"] == 1
    assert "fum_lost" not in sl.get("m.araiza", {})


def test_muffed_punt_kept_by_return_team_is_not_lost():
    sl = parse_pbp_play_stats(
        "M.Araiza punts 48 yards to DEN 12. K.Williams to DEN 20 for 8 yards "
        "(J.Watson). FUMBLES (J.Watson), RECOVERED by DEN-K.Williams at DEN 20.",
        team="KC",
    )
    assert "fum_lost" not in sl.get("k.williams", {})


def _espn_payload(text, *, drive_team="NE", ptype="Rush"):
    return {"gamepackageJSON": {"drives": {"previous": [{
        "team": {"abbreviation": drive_team},
        "plays": [{
            "id": "4017729997777", "sequenceNumber": "99", "text": text,
            "type": {"text": ptype}, "scoringPlay": False,
            "period": {"number": 3}, "clock": {"displayValue": "4:34"},
            "start": {"down": 1, "distance": 10, "possessionText": "NE 25"},
            "end": {"possessionText": "BUF 30"},
        }],
    }]}}}


def test_espn_extractor_sack_fumble_row_carries_fum_lost():
    plays = extract_espn_pbp_plays(
        _espn_payload(MAYE_TEXT, ptype="Sack"), "20260928_NE@BUF",
        name_to_pid={"drake maye": "maye1"},
        player_meta_by_pid={"maye1": {"name": "Drake Maye", "team": "NE",
                                      "position": "QB"}},
        team_to_def_pid={"BUF": "bufdst"},
    )
    maye = [p for p in plays if p.get("pid") == "maye1"]
    assert maye, "expected a Maye row for the sack-fumble"
    assert maye[0]["stat_line"].get("fum_lost") == 1
    # The recovering defense's DST gets its fum_rec row on the live path.
    dst = [p for p in plays if (p.get("stat_line") or {}).get("fum_rec")]
    assert dst, "expected a DST fum_rec row"
