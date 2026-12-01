"""Punt / kickoff retention in ScoreZone (Kaedon's spec, 2026-11-29).

ScoreZone must not omit punts and kickoffs: every one is retained as a
play-level row (pid "") carrying a ``kick`` classification, routine ones
render client-side as thin possession/spot transitions, special ones
(return TD, turnover on the return, blocked punt, onside recovery, big
return) as compact special-teams cards, and every one feeds the field
board's kick animation. Fixtures are trimmed from real captured ESPN
summary payloads (2026-11-29 slate, captured 2026-11-30): the play
shapes, type texts, statYardage values and booth lines are the feed's
own.
"""
from utils.scorezone_alt_pbp import (
    extract_espn_pbp_plays,
    extract_sleeper_pbp_plays,
)
from utils.scorezone_clips import build_wanted_plays


def _payload(text, *, drive_team, ptype, stat_yardage=None, scoring=False,
             start=None, end=None, play_id="401873087101"):
    play = {
        "id": play_id, "sequenceNumber": "101", "text": text,
        "type": {"text": ptype}, "scoringPlay": scoring,
        "period": {"number": 2}, "clock": {"displayValue": "7:41"},
        "start": start or {}, "end": end or {},
    }
    if stat_yardage is not None:
        play["statYardage"] = stat_yardage
    return {"gamepackageJSON": {"drives": {"previous": [{
        "team": {"abbreviation": drive_team}, "plays": [play],
    }]}}}


def _meta(*rows):
    n2p, meta = {}, {}
    for name, pid, team, pos in rows:
        n2p[name.lower()] = pid
        meta[pid] = {"name": name, "team": team, "position": pos}
    return n2p, meta


def _kick_rows(plays):
    return [p for p in plays if p.get("play_kind")]


def _player_rows(plays):
    return [p for p in plays if p.get("pid")]


# ── Routine retention ────────────────────────────────────────────────────

def test_routine_punt_with_return_is_one_kick_row_and_no_player_rows():
    # NO@CIN 2026-11-29: Rehkow's 79-yard punt, Brown returns 16.
    n2p, meta = _meta(("Brandon Brown", "brown1", "NO", "WR"))
    plays = extract_espn_pbp_plays(
        _payload(
            "R.Rehkow punts 79 yards to NO 16, Center-W.Wagner. "
            "B.Brown pushed ob at NO 32 for 16 yards (S.Perine).",
            drive_team="CIN", ptype="Punt", stat_yardage=16,
            start={"down": 4, "distance": 14, "possessionText": "CIN 5"},
            end={"possessionText": "NO 32"},
        ),
        "20261129_NO@CIN", name_to_pid=n2p, player_meta_by_pid=meta,
        team_to_def_pid={"NO": "nodst", "CIN": "cindst"},
    )
    kicks = _kick_rows(plays)
    assert len(kicks) == 1
    k = kicks[0]["kick"]
    assert kicks[0]["play_kind"] == "punt" and kicks[0]["pid"] == ""
    assert k["special"] is None
    assert k["return_yards"] == 16
    assert k["returner_pid"] == "brown1"
    assert k["kick_team"] == "CIN" and k["recv_team"] == "NO"
    assert k["from_label"] == "CIN 5"
    assert kicks[0]["end_yard_line"] == "NO 32"
    # The returner is not a player event on a routine punt.
    assert _player_rows(plays) == []


def test_touchback_kickoff_is_retained_with_spots():
    # ATL@MIN 2026-11-29: Moody touchback. A kickoff is the first play
    # of the RECEIVING team's drive (drive team MIN).
    plays = extract_espn_pbp_plays(
        _payload(
            "J.Moody kicks 65 yards from ATL 35 to end zone, "
            "Touchback to the MIN 35.",
            drive_team="MIN", ptype="Kickoff", stat_yardage=0,
            end={"possessionText": "MIN 35"},
        ),
        "20261129_ATL@MIN", name_to_pid={}, player_meta_by_pid={},
        team_to_def_pid={"MIN": "mindst", "ATL": "atldst"},
    )
    kicks = _kick_rows(plays)
    assert len(kicks) == 1, "kickoffs must not be dropped at ingest"
    k = kicks[0]["kick"]
    assert kicks[0]["play_kind"] == "kickoff"
    assert k["special"] is None and k["touchback"] is True
    assert k["return_yards"] == 0
    assert k["kick_team"] == "ATL" and k["recv_team"] == "MIN"
    assert k["from_label"] == "ATL 35"
    assert kicks[0]["end_yard_line"] == "MIN 35"
    assert _player_rows(plays) == []


# ── Return touchdowns ────────────────────────────────────────────────────

def test_punt_return_td_stamps_return_td_and_dst_def_td():
    # NYG@IND 2026-11-29: Gipson's 67-yard punt return TD. The punt is
    # the last play of the PUNTING team's drive (drive team IND).
    n2p, meta = _meta(("Xavier Gipson", "gipson1", "NYG", "WR"))
    plays = extract_espn_pbp_plays(
        _payload(
            "R.Sanchez punts 36 yards to NYG 33, Center-L.Rhodes. "
            "X.Gipson for 67 yards, TOUCHDOWN.",
            drive_team="IND", ptype="Punt Return Touchdown",
            stat_yardage=67, scoring=True,
            start={"down": 4, "distance": 9, "possessionText": "IND 31"},
            end={"yardLine": 100},
        ),
        "20261129_NYG@IND", name_to_pid=n2p, player_meta_by_pid=meta,
        team_to_def_pid={"NYG": "nygdst", "IND": "inddst"},
    )
    kicks = _kick_rows(plays)
    assert len(kicks) == 1
    k = kicks[0]["kick"]
    assert k["special"] == "return_td"
    assert k["return_yards"] == 67
    assert k["returner_pid"] == "gipson1"
    assert kicks[0]["is_td"] is True
    # The returning team's DST carries the points via def_td.
    dst = [p for p in plays if p.get("pid") == "nygdst"]
    assert dst and dst[0]["stat_line"].get("def_td") == 1
    assert dst[0]["is_td"] is True


def test_kickoff_return_td_stamps_return_td_and_dst_def_td():
    # ATL@MIN 2026-11-29: Price's 99-yard kickoff return TD (drive
    # team MIN, the receiving team).
    n2p, meta = _meta(("Myles Price", "price1", "MIN", "WR"))
    plays = extract_espn_pbp_plays(
        _payload(
            "J.Moody kicks 64 yards from ATL 35 to MIN 1. "
            "M.Price for 99 yards, TOUCHDOWN.",
            drive_team="MIN", ptype="Kickoff Return Touchdown",
            stat_yardage=99, scoring=True,
            end={"yardLine": 100},
        ),
        "20261129_ATL@MIN", name_to_pid=n2p, player_meta_by_pid=meta,
        team_to_def_pid={"MIN": "mindst", "ATL": "atldst"},
    )
    k = _kick_rows(plays)[0]["kick"]
    assert k["special"] == "return_td"
    assert k["return_yards"] == 99 and k["returner_pid"] == "price1"
    dst = [p for p in plays if p.get("pid") == "mindst"]
    assert dst and dst[0]["stat_line"].get("def_td") == 1


# ── Turnovers on the return ──────────────────────────────────────────────

def test_kickoff_return_fumble_lost_credits_returner_once():
    # LV@CLE 2026-11-29: Corley's kickoff return fumble, recovered by
    # the kicking team. The booth parser cannot credit this shape (its
    # kick branch keys on the punting team), so the kick path emits the
    # fum_lost row -- exactly once.
    n2p, meta = _meta(
        ("Malachi Corley", "corley1", "CLE", "WR"),
        ("Isaiah Pola-Mao", "polamao1", "LV", "S"),
    )
    plays = extract_espn_pbp_plays(
        _payload(
            "M.Gay kicks 60 yards from LV 35 to CLV 5. M.Corley to "
            "CLV 28 for 23 yards (T.McCollum). FUMBLES (T.McCollum), "
            "RECOVERED by LV-I.Pola-Mao at CLV 27.",
            drive_team="CLE", ptype="Kickoff", stat_yardage=22,
            end={"possessionText": "CLE 27"},
        ),
        "20261129_LV@CLE", name_to_pid=n2p, player_meta_by_pid=meta,
        team_to_def_pid={"LV": "lvdst", "CLE": "cledst"},
    )
    k = _kick_rows(plays)[0]["kick"]
    assert k["special"] == "turnover"
    assert k["returner_pid"] == "corley1"
    lost = [p for p in plays
            if (p.get("stat_line") or {}).get("fum_lost")]
    assert len(lost) == 1 and lost[0]["pid"] == "corley1"


def test_punt_fumble_lost_is_not_double_credited():
    # The Araiza/Williams shape: the booth parser already credits the
    # returner's fum_lost on a punt (drive team = punting team), so the
    # kick path must not add a second one.
    n2p, meta = _meta(("Kyren Williams", "williams1", "DEN", "RB"))
    plays = extract_espn_pbp_plays(
        _payload(
            "M.Araiza punts 48 yards to DEN 12. K.Williams to DEN 20 "
            "for 8 yards (J.Watson). FUMBLES (J.Watson), RECOVERED by "
            "KC-J.Watson at DEN 20.",
            drive_team="KC", ptype="Punt", stat_yardage=8,
            start={"down": 4, "distance": 6, "possessionText": "KC 40"},
            end={"possessionText": "DEN 20"},
        ),
        "20261129_KC@DEN", name_to_pid=n2p, player_meta_by_pid=meta,
        team_to_def_pid={"KC": "kcdst", "DEN": "dendst"},
    )
    k = _kick_rows(plays)[0]["kick"]
    assert k["special"] == "turnover"
    lost = [p for p in plays
            if (p.get("stat_line") or {}).get("fum_lost")]
    assert len(lost) == 1 and lost[0]["pid"] == "williams1"


def test_muff_recovered_by_own_team_is_routine():
    # LV@CLE 2026-11-29: Sanders muffs the catch but his own team
    # recovers -- no turnover, no card.
    plays = extract_espn_pbp_plays(
        _payload(
            "M.Gay kicks 57 yards from LV 35 to CLV 8. R.Sanders MUFFS "
            "catch, touched at CLV 8, recovered by CLV-D.Sampson at "
            "CLV 19.",
            drive_team="CLE", ptype="Kickoff", stat_yardage=0,
            end={"possessionText": "CLE 19"},
        ),
        "20261129_LV@CLE", name_to_pid={}, player_meta_by_pid={},
        team_to_def_pid={"LV": "lvdst", "CLE": "cledst"},
    )
    k = _kick_rows(plays)[0]["kick"]
    assert k["special"] is None
    assert not [p for p in plays if (p.get("stat_line") or {}).get("fum_lost")]


# ── Onside / big return / blocked ────────────────────────────────────────

def test_onside_recovered_by_kicking_team():
    # WAS@ARZ 2026-11-29: Ryland's onside, recovered by ARZ (the
    # kicking team). ESPN's booth prefix is ARZ while its drive team
    # abbreviation is ARI; the headline keeps the recovered-by team.
    n2p, meta = _meta(
        ("Dadrion Taylor-Demerson", "taylor1", "ARZ", "S"),
    )
    plays = extract_espn_pbp_plays(
        _payload(
            "C.Ryland kicks onside 7 yards from ARZ 35 to ARZ 42, "
            "impetus ends at ARZ 44. RECOVERED by ARZ-D.Taylor-Demerson.",
            drive_team="WAS", ptype="Kickoff", stat_yardage=7,
            end={"possessionText": "ARI 42"},
        ),
        "20261129_WAS@ARZ", name_to_pid=n2p, player_meta_by_pid=meta,
        team_to_def_pid={"ARZ": "arzdst", "WAS": "wasdst"},
    )
    k = _kick_rows(plays)[0]["kick"]
    assert k["special"] == "onside"
    assert k["headline_team"] == "ARZ"
    assert k["returner_pid"] == "taylor1"


def test_big_kickoff_return_threshold():
    # NO@CIN 2026-11-29: a 26-yard return is a big return; a 22-yard
    # return is routine.
    n2p, meta = _meta(("Darius Meyers", "meyers1", "CIN", "WR"),
                      ("Brandon Brown", "brown1", "NO", "WR"))
    big = extract_espn_pbp_plays(
        _payload(
            "C.Smyth kicks 63 yards from NO 35 to CIN 2. D.Meyers to "
            "CIN 28 for 26 yards (C.Rumph; D.Richardson).",
            drive_team="CIN", ptype="Kickoff", stat_yardage=26,
            end={"possessionText": "CIN 28"}, play_id="p-big",
        ),
        "20261129_NO@CIN", name_to_pid=n2p, player_meta_by_pid=meta,
        team_to_def_pid={},
    )
    assert _kick_rows(big)[0]["kick"]["special"] == "big_return"
    routine = extract_espn_pbp_plays(
        _payload(
            "E.McPherson kicks 59 yards from CIN 35 to NO 6. B.Brown "
            "to NO 28 for 22 yards (J.Black).",
            drive_team="NO", ptype="Kickoff", stat_yardage=22,
            end={"possessionText": "NO 28"}, play_id="p-routine",
        ),
        "20261129_NO@CIN", name_to_pid=n2p, player_meta_by_pid=meta,
        team_to_def_pid={},
    )
    assert _kick_rows(routine)[0]["kick"]["special"] is None


def test_short_return_into_red_zone_is_big():
    # A short return that still sets the offense up inside the kicking
    # team's 20 qualifies on field position alone: CIN punts, the
    # return ends at the CIN 18 (CIN territory, per ESPN's spot label),
    # so NO takes over in the red zone despite a 12-yard return.
    plays = extract_espn_pbp_plays(
        _payload(
            "R.Rehkow punts 30 yards to CIN 30, Center-W.Wagner. "
            "B.Brown to CIN 18 for 12 yards (S.Perine).",
            drive_team="CIN", ptype="Punt", stat_yardage=12,
            start={"down": 4, "distance": 4, "possessionText": "CIN 40"},
            end={"possessionText": "CIN 18"},
        ),
        "20261129_NO@CIN", name_to_pid={}, player_meta_by_pid={},
        team_to_def_pid={},
    )
    k = _kick_rows(plays)[0]["kick"]
    assert k["return_yards"] == 12
    assert k["special"] == "big_return"


def test_blocked_punt_is_special():
    plays = extract_espn_pbp_plays(
        _payload(
            "J.Stout punts 20 yards, blocked by IND-A.Gould at NYG 30, "
            "recovered by IND-A.Gould at NYG 28.",
            drive_team="NYG", ptype="Punt", stat_yardage=0,
            start={"down": 4, "distance": 8, "possessionText": "NYG 20"},
            end={"possessionText": "NYG 28"}, play_id="p-blocked",
        ),
        "20261129_NYG@IND", name_to_pid={}, player_meta_by_pid={},
        team_to_def_pid={},
    )
    assert _kick_rows(plays)[0]["kick"]["special"] == "blocked"


def test_kickoff_out_of_bounds_is_not_a_big_return():
    # LV@CLE 2026-11-29: the kick itself sailed out of bounds; ESPN
    # still stamps statYardage 25. No return happened, so no card.
    plays = extract_espn_pbp_plays(
        _payload(
            "M.Gay kicks 63 yards from LV 35 to CLV 2, out of bounds."
            "PENALTY on LV-M.Gay, Kickoff Out of Bounds, 0 yards, "
            "enforced at CLV 40.",
            drive_team="CLE", ptype="Kickoff", stat_yardage=25,
            end={"possessionText": "CLE 40"},
        ),
        "20261129_LV@CLE", name_to_pid={}, player_meta_by_pid={},
        team_to_def_pid={},
    )
    k = _kick_rows(plays)[0]["kick"]
    assert k["special"] is None
    assert k["return_yards"] is None
    assert k["out_of_bounds"] is True
    assert k["returner_abbrev"] == ""


def test_fake_punt_is_a_scrimmage_play_not_a_kick():
    # A fake punt is a pass play by type: it must keep surfacing as the
    # scrimmage play it is, with no kick row and no transition.
    n2p, meta = _meta(("Taysom Hill", "hill1", "NO", "TE"),
                      ("Rashid Shaheed", "shaheed1", "NO", "WR"))
    plays = extract_espn_pbp_plays(
        _payload(
            "T.Hill pass complete short right to R.Shaheed for 14 "
            "yards (J.Black).",
            drive_team="NO", ptype="Pass Reception",
            start={"down": 4, "distance": 3, "possessionText": "NO 40"},
            end={"possessionText": "CIN 46"},
        ),
        "20261129_NO@CIN", name_to_pid=n2p, player_meta_by_pid=meta,
        team_to_def_pid={},
    )
    assert _kick_rows(plays) == []
    assert _player_rows(plays), "the fake's pass rows must survive"


# ── Sleeper-sourced plays ────────────────────────────────────────────────

def test_sleeper_punt_is_retained_and_mentions_suppressed():
    n2p = {"brandon brown": "brown1"}
    plays = extract_sleeper_pbp_plays(
        [{
            "play_id": "sl-1", "quarter": "2", "clock": "7:41",
            "team": "CIN", "yard_line": "CIN 5", "end_yard_line": "NO 32",
            "play": "R.Rehkow punts 79 yards to NO 16. B.Brown pushed "
                    "ob at NO 32 for 16 yards (S.Perine).",
        }],
        "20261129_NO@CIN", name_to_pid=n2p,
    )
    kicks = _kick_rows(plays)
    assert len(kicks) == 1
    k = kicks[0]["kick"]
    assert kicks[0]["play_kind"] == "punt"
    assert k["special"] is None and k["return_yards"] == 16
    assert k["returner_pid"] == "brown1"
    assert _player_rows(plays) == []


# ── Moments qualification ────────────────────────────────────────────────

def test_moments_counts_a_40_plus_return_as_big_gain():
    rows = [{
        "play_id": "kp1", "pid": "", "name": "", "team": "NYG",
        "stat_line": {}, "is_td": False, "play_kind": "punt",
        "play_text": "R.Sanchez punts 50 yards. X.Gipson to NYG 44 "
                     "for 42 yards.",
        "wallclock": "2026-11-29T18:30:00Z",
        "kick": {"kind": "punt", "special": "big_return",
                 "return_yards": 42, "returner_pid": "gipson1"},
    }]
    wanted = build_wanted_plays(
        "20261129_NYG@IND", rows, {"gipson1": "Xavier Gipson"},
        def_pids=set(), away="NYG", home="IND",
    )
    assert wanted and wanted[0]["kind"] == "big_gain"
    assert "Xavier Gipson" in (wanted[0].get("scorers") or [])


def test_moments_ignores_a_short_return():
    rows = [{
        "play_id": "kp2", "pid": "", "name": "", "team": "NYG",
        "stat_line": {}, "is_td": False, "play_kind": "punt",
        "play_text": "R.Sanchez punts 50 yards. X.Gipson to NYG 30 "
                     "for 12 yards.",
        "wallclock": "2026-11-29T18:30:00Z",
        "kick": {"kind": "punt", "special": None,
                 "return_yards": 12, "returner_pid": "gipson1"},
    }]
    wanted = build_wanted_plays(
        "20261129_NYG@IND", rows, {"gipson1": "Xavier Gipson"},
        def_pids=set(), away="NYG", home="IND",
    )
    assert wanted == []
