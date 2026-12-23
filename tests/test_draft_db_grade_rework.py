"""Draft Database grading rework (Dec 23): true team counts,
round-relative at-draft bands, and the windowed grading ADP basis.

Covers the three failure modes from draft 1440741156466991104 (a
14-team Superflex startup the crawler stored as 10 teams and graded
against 10-team ADP by raw pick number: 94 F's on a 252-pick board,
Gibbs at 1.02 a D on a -3.5 diff):

- derive_num_teams reads the team count from the draft itself and
  overrides a wrong stored/league value;
- pick_grade measures reach in rounds, floors first-round-ADP
  assets at A within half a round of ADP (B out to one round), and
  never lets the BPA penalty double-count the Superflex QB premium
  or manufacture an F;
- grading_adp_window picks the exact-size 90-day window, widens to
  the cross-size window when the exact segment is too thin, and
  reports no basis when both are thin (season-aggregate fallback);
- grading_segment_season / grading_adp_for_draft switch an
  offseason startup (December of its stored season or later) to the
  NEXT season's segment, because that is the market it drafted
  into; a September startup stays on its stored season;
- compute_and_store_grade_summary grades a mis-stored draft against
  its TRUE segment and writes the corrected team count back.
"""
from __future__ import annotations

import json

from dashboard_services.adp_service import (
    grading_adp_for_draft, grading_adp_window)
from utils.draft_db_grades import (
    build_grade_summary, derive_num_teams, grading_segment_season,
    pick_grade)


# ── derive_num_teams ─────────────────────────────────────────────────

def _picks(per_round, rounds=2):
    out = []
    n = 0
    for r in range(1, rounds + 1):
        for i in range(per_round):
            n += 1
            out.append({"player_id": f"p{n}", "pick_no": n,
                        "round": r, "roster_id": (i % per_round) + 1})
    return out


def test_derive_prefers_picks_per_round_over_stored():
    # 14 picks in a round beats the league record's 10.
    assert derive_num_teams(_picks(14), stored=10) == 14


def test_derive_uses_slot_map_when_no_picks():
    slots = {str(i): i for i in range(1, 15)}
    assert derive_num_teams(None, slot_to_roster_id=slots,
                            stored=10) == 14
    assert derive_num_teams([], slot_to_roster_id=slots,
                            stored=10) == 14


def test_derive_falls_back_to_stored_and_none():
    assert derive_num_teams(None, stored=12) == 12
    assert derive_num_teams(None, stored=None) is None
    assert derive_num_teams([{"round": None, "roster_id": None}],
                            stored="junk") is None


# ── pick_grade round-relative bands ──────────────────────────────────

def test_elite_first_rounders_are_not_ds_in_sf():
    # The two sanity targets from the 14-team SF startup: the best
    # RB and best WR in the pool, taken 1.02 / 1.03 a few spots ahead
    # of even the (stale, wrong-segment) ADP, with a QB still on the
    # board behind them (large bpa_gap). Old bands: D and D. Both
    # sit within half a round of their ADP in a 14-team draft, so
    # the tiered elite floor puts them at A: in the top range, an
    # elite asset a few picks ahead of ADP is a super high quality
    # pickup, not a B.
    gibbs = pick_grade(-3.5, bpa_gap=40, is_bpa=False, pos="RB",
                       is_sf=True, qb_count=0, num_teams=14,
                       avg_pick=5.5, pick_no=2)
    jsn = pick_grade(-5.2, bpa_gap=40, is_bpa=False, pos="WR",
                     is_sf=True, qb_count=0, num_teams=14,
                     avg_pick=8.3, pick_no=3)
    assert gibbs == "A"
    assert jsn == "A"


def test_elite_floor_tiers_by_distance():
    # Half a round to one round early on a first-round-ADP asset:
    # the floor is B, not A (0.75 rounds early in a 14-team draft;
    # the raw band alone is a D).
    letter = pick_grade(-10.5, bpa_gap=None, is_bpa=False, pos="RB",
                        is_sf=True, qb_count=0, num_teams=14,
                        avg_pick=12.5, pick_no=2)
    assert letter == "B"
    # An elite asset who FALLS a few spots past his ADP also floors
    # at A: the A tier covers any fall, not just small reaches.
    letter = pick_grade(2.0, bpa_gap=None, is_bpa=False, pos="WR",
                        is_sf=True, qb_count=0, num_teams=14,
                        avg_pick=12.0, pick_no=14)
    assert letter == "A"


def test_non_elite_gets_no_floor_at_a_tier_distance():
    # The same quarter-round reach Gibbs got floored on, but on a
    # player whose ADP sits outside round 1: no floor, the raw
    # round-relative band stands (C, "as drafted").
    letter = pick_grade(-3.5, bpa_gap=None, is_bpa=False, pos="WR",
                        is_sf=False, qb_count=0, num_teams=14,
                        avg_pick=40.0, pick_no=10)
    assert letter == "C"


def test_small_reach_is_not_a_cliff_at_any_size():
    # -3.5 picks was a D under the raw-pick bands; in rounds it is a
    # quarter-round reach in a 14-team draft, a third of a round in
    # a 10-team one -- "as drafted" territory either way.
    for teams in (10, 12, 14):
        letter = pick_grade(-3.5, bpa_gap=None, is_bpa=False,
                            pos="WR", is_sf=False, qb_count=0,
                            num_teams=teams, avg_pick=40.0,
                            pick_no=10)
        assert letter in ("C", "B"), (teams, letter)


def test_genuine_reach_stays_low():
    # McCaffrey at 1.05 against a ~31 ADP: nearly two rounds early.
    # No floor applies (his ADP is outside round 1) and the grade
    # stays in the D/F range after the segment correction.
    cmc = pick_grade(-26.3, bpa_gap=None, is_bpa=False, pos="RB",
                     is_sf=True, qb_count=0, num_teams=14,
                     avg_pick=31.3, pick_no=5)
    assert cmc in ("D", "F")
    # Three rounds early is an F outright.
    huge = pick_grade(-42.0, bpa_gap=None, is_bpa=False, pos="WR",
                      is_sf=True, qb_count=0, num_teams=14,
                      avg_pick=60.0, pick_no=18)
    assert huge == "F"


def test_bpa_penalty_cannot_manufacture_an_f():
    # A one-round reach in a 12-team 1QB draft with a big faller
    # behind it: the capped penalty deepens D no further than D.
    letter = pick_grade(-12.0, bpa_gap=30, is_bpa=False, pos="RB",
                        is_sf=False, qb_count=0, num_teams=12,
                        avg_pick=30.0, pick_no=18)
    assert letter == "D"


def test_bpa_bonus_still_rewards_the_faller():
    letter = pick_grade(0.0, bpa_gap=0, is_bpa=True, pos="WR",
                        is_sf=False, qb_count=0, num_teams=12,
                        avg_pick=30.0, pick_no=30)
    assert letter in ("B", "A", "A+")


# ── best-available floor + observed-range exemption ─────────────────
# ADP is an average with no exact slots (2027 SF startup market:
# Gibbs 2.06, JSN 2.94), so the top picks are almost always taken
# "ahead of ADP". Two legs keep the model from calling that a reach:
# a pick that took the best player still on the board floors at A,
# and a pick inside the player's observed range (his segment
# high_pick) carries no reach at all.

def _summary(picks, adp_map, positions, highs=None, teams=12):
    return build_grade_summary(
        picks, adp_map, positions, is_superflex=True, num_teams=teams,
        draft_type="startup", adp_high_picks=highs)


def _pick(pid, pick_no, roster=1):
    return {"player_id": pid, "pick_no": pick_no,
            "round": (pick_no - 1) // 12 + 1, "roster_id": roster,
            "team": f"T{roster}"}


def test_best_available_floor_gibbs_at_101():
    # Gibbs (ADP 2.06) taken at 1.01: the raw diff is negative, the
    # old math read B (band C + BPA bonus). He was the best player
    # on the board -- nobody drafted after him has a better ADP --
    # so the best-available floor puts the pick in the A range.
    picks = [_pick("gibbs", 1), _pick("jsn", 2), _pick("bijan", 3),
             _pick("allen", 4), _pick("chase", 5)]
    adp = {"gibbs": 2.06, "jsn": 2.94, "bijan": 3.35,
           "allen": 4.18, "chase": 4.82}
    pos = {"gibbs": "RB", "jsn": "WR", "bijan": "RB",
           "allen": "QB", "chase": "WR"}
    s = _summary(picks, adp, pos)
    assert s["per_pick"]["gibbs"]["grade"] == "A"
    assert s["per_pick"]["gibbs"]["adp_diff"] == -1.1


def test_best_available_floor_only_for_the_best_available():
    # The same -13 diff twice in a 12-team draft: floored at A when
    # the player was the best still on the board, a plain D when a
    # better-ADP player went after him (so he was NOT the best
    # available and the capped BPA penalty applies instead).
    pos = {"x": "RB", "y": "WR"}
    s = _summary([_pick("x", 25), _pick("y", 26)],
                 {"x": 38.0, "y": 40.0}, pos)
    assert s["per_pick"]["x"]["grade"] == "A"
    s = _summary([_pick("x", 25), _pick("y", 26)],
                 {"x": 38.0, "y": 20.0}, pos)
    assert s["per_pick"]["x"]["grade"] == "D"


def test_observed_range_exemption_zeroes_reach():
    # "range" (ADP 26) taken at pick 20 in a 14-team draft, so the
    # -6 diff is 0.43 rounds -- inside the leg's half-round cap --
    # and real segment drafts have taken him at 18
    # (high_pick 18 <= 20): no reach, the letter is the as-drafted
    # C even though a better-ADP player went right after (he is not
    # best-available, so no A floor either). The stored adp_diff
    # stays the true -6.
    picks = [_pick("range", 20, roster=1), _pick("better", 21, roster=2)]
    adp = {"range": 26.0, "better": 12.0}
    pos = {"range": "WR", "better": "WR"}
    s = _summary(picks, adp, pos, highs={"range": 18}, teams=14)
    assert s["per_pick"]["range"]["grade"] == "C"
    assert s["per_pick"]["range"]["adp_diff"] == -6.0
    # Same pick, but his observed range starts at 21 -- one pick
    # later than he went here: the exemption does not bind and the
    # pick grades on the true diff. Inside half a round the band
    # itself already treats the reach as noise, so the letter is
    # the same C -- the exemption's letter bite is past half a
    # round, which is exactly where the cap now stops it (next
    # test).
    s = _summary(picks, adp, pos, highs={"range": 21}, teams=14)
    assert s["per_pick"]["range"]["grade"] == "C"
    # No high_pick map at all (aggregate basis): unchanged.
    s = _summary(picks, adp, pos, highs=None, teams=14)
    assert s["per_pick"]["range"]["grade"] == "C"


def test_observed_range_exemption_stops_past_half_round():
    # The same in-range shape at 0.71 rounds early: "range" (ADP 30)
    # taken at pick 20 in a 14-team draft, high_pick 18 <= 20, so
    # the pick IS inside his observed range -- but the reach is past
    # the half-round cap, so the exemption stays off and the letter
    # grades on the true diff (D, BPA penalty capped).
    picks = [_pick("range", 20, roster=1), _pick("better", 21, roster=2)]
    adp = {"range": 30.0, "better": 12.0}
    pos = {"range": "WR", "better": "WR"}
    s = _summary(picks, adp, pos, highs={"range": 18}, teams=14)
    assert s["per_pick"]["range"]["grade"] == "D"
    assert s["per_pick"]["range"]["adp_diff"] == -10.0


def test_observed_range_exemption_capped_at_half_round():
    # The late-draft leak the cap exists for: an ADP-200 player has
    # an observed range starting at 125, so pick 150 is "inside his
    # range" -- but the reach is 50 picks (3.6 rounds in a 14-team
    # draft), far past the half-round cap. The exemption stays off
    # and the pick keeps its F.
    picks = [_pick("late", 150, roster=1), _pick("after", 151, roster=2)]
    adp = {"late": 200.0, "after": 100.0}
    pos = {"late": "WR", "after": "WR"}
    s = _summary(picks, adp, pos, highs={"late": 125}, teams=14)
    assert s["per_pick"]["late"]["grade"] == "F"


def test_observed_range_does_not_rescue_a_genuine_reach():
    # McCaffrey shape: ADP 35.29 taken at 1.05 in a 14-team draft,
    # and his trimmed high_pick in the segment is 6 -- one pick
    # AFTER he went here -- so the exemption stays off and the
    # grade stays in the D/F range. (His raw earliest observed
    # pick across December startups is 3; the trimmed 5th-percentile
    # high_pick is what keeps one room's reach from licensing
    # every room's.)
    picks = [_pick("gibbs", 1), _pick("jsn", 2), _pick("bijan", 3),
             _pick("allen", 4), _pick("cmc", 5), _pick("arsb", 6)]
    adp = {"gibbs": 2.06, "jsn": 2.94, "bijan": 3.35, "allen": 4.18,
           "cmc": 35.29, "arsb": 10.35}
    pos = {"gibbs": "RB", "jsn": "WR", "bijan": "RB", "allen": "QB",
           "cmc": "RB", "arsb": "WR"}
    highs = {"gibbs": 1, "jsn": 1, "bijan": 1, "allen": 1,
             "cmc": 6, "arsb": 4}
    s = _summary(picks, adp, pos, highs=highs, teams=14)
    assert s["per_pick"]["cmc"]["grade"] in ("D", "F")
    # And the two the legs exist for, on the same board:
    assert s["per_pick"]["gibbs"]["grade"] == "A"
    assert s["per_pick"]["jsn"]["grade"] == "A"


# ── grading_adp_window basis selection ───────────────────────────────

class _WindowResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _WindowConn:
    """Answers the window count/average queries from canned counts,
    keyed on which teams clause the SQL carries."""

    def __init__(self, exact_n, xsize_n):
        self.exact_n = exact_n
        self.xsize_n = xsize_n
        self.queries = []

    def execute(self, sql, params=()):
        self.queries.append(sql)
        if "COUNT(*) AS n" in sql:
            if "BETWEEN 8 AND 18" in sql:
                return _WindowResult([{"n": self.xsize_n}])
            return _WindowResult([{"n": self.exact_n}])
        if "AVG(p.pick_no)" in sql:
            return _WindowResult(
                [{"player_id": "p1", "avg_pick": 7.5, "high_pick": 3}])
        raise AssertionError(f"unexpected query: {sql}")


_KW = dict(draft_type="startup", season=2026, is_superflex=True,
           num_teams=14, as_of="2026-12-23T00:00:00+00:00",
           exclude_draft_id="dX")


def test_window_exact_segment_basis():
    conn = _WindowConn(exact_n=30, xsize_n=99)
    adp_map, n, basis, highs = grading_adp_window(conn, **_KW)
    assert basis == "window_90d"
    assert n == 30
    assert adp_map == {"p1": 7.5}
    # The window also carries each player's observed earliest pick
    # (trimmed high_pick) for the grader's observed-range exemption.
    assert highs == {"p1": 3}


def test_window_widens_cross_size_when_exact_thin():
    conn = _WindowConn(exact_n=1, xsize_n=47)
    adp_map, n, basis, highs = grading_adp_window(conn, **_KW)
    assert basis == "window_90d_xsize"
    assert n == 47
    assert adp_map == {"p1": 7.5}
    assert highs == {"p1": 3}


def test_window_no_basis_when_both_thin():
    conn = _WindowConn(exact_n=1, xsize_n=4)
    adp_map, n, basis, highs = grading_adp_window(conn, **_KW)
    assert adp_map == {}
    assert basis is None
    assert highs == {}


def test_window_never_raises():
    class _Boom:
        def execute(self, sql, params=()):
            raise RuntimeError("db down")

    assert grading_adp_window(_Boom(), **_KW) == ({}, 0, None, {})


# ── offseason startups grade on the NEXT season's segment ───────────

def test_segment_season_december_startup_switches():
    # A startup held in December of its stored season is drafting
    # for the next season: it grades on the 2027 segment, not 2026.
    assert grading_segment_season(
        "startup", 2026, "2026-12-23T00:04:42") == 2027
    # The January/February tail of the stored season's calendar
    # span (calendar_nfl_season still calls it 2026) switches too.
    assert grading_segment_season("startup", 2026, "2027-01-15") == 2027
    assert grading_segment_season("startup", 2026, "2027-02-08") == 2027


def test_segment_season_inseason_startup_stays():
    # A September startup is the stored season's own startup.
    assert grading_segment_season(
        "startup", 2026, "2026-09-05T18:00:00") == 2026
    assert grading_segment_season(
        "startup", 2026, "2026-11-20T18:00:00") == 2026
    # No date, no switch; non-startups never switch.
    assert grading_segment_season("startup", 2026, None) == 2026
    assert grading_segment_season(
        "rookie", 2026, "2026-12-23T00:04:42") == 2026
    assert grading_segment_season(
        "redraft", 2026, "2026-12-23T00:04:42") == 2026


class _SeasonWindowConn:
    """Window queries keyed on the season parameter: counts per
    (season, exact|xsize), averages from a single canned row."""

    def __init__(self, counts):
        self.counts = counts  # {(season, kind): n}
        self.seasons_seen = []

    def execute(self, sql, params=()):
        params = tuple(params or ())
        if "COUNT(*) AS n" in sql:
            season = params[1]
            self.seasons_seen.append(season)
            kind = "x" if "BETWEEN 8 AND 18" in sql else "exact"
            return _WindowResult(
                [{"n": self.counts.get((season, kind), 0)}])
        if "AVG(p.pick_no)" in sql:
            return _WindowResult(
                [{"player_id": "p1", "avg_pick": 7.5, "high_pick": 2}])
        raise AssertionError(f"unexpected query: {sql}")


_DEC_KW = dict(draft_type="startup", season=2026, is_superflex=True,
               num_teams=14, exclude_draft_id="dX")


def test_for_draft_december_startup_prices_on_next_season():
    conn = _SeasonWindowConn({(2027, "exact"): 0, (2027, "x"): 47,
                              (2026, "exact"): 30, (2026, "x"): 60})
    adp_map, n, basis, seg, highs = grading_adp_for_draft(
        conn, as_of="2026-12-23T00:04:42", **_DEC_KW)
    assert seg == 2027
    assert basis == "window_90d_xsize"
    assert n == 47
    assert adp_map == {"p1": 7.5}
    assert highs == {"p1": 2}
    # The stored season's window was never even probed.
    assert 2026 not in conn.seasons_seen


def test_for_draft_september_startup_prices_on_stored_season():
    conn = _SeasonWindowConn({(2027, "exact"): 25, (2027, "x"): 40,
                              (2026, "exact"): 30, (2026, "x"): 60})
    adp_map, n, basis, seg, highs = grading_adp_for_draft(
        conn, as_of="2026-09-05T18:00:00", **_DEC_KW)
    assert seg == 2026
    assert basis == "window_90d"
    assert adp_map == {"p1": 7.5}
    assert highs == {"p1": 2}
    assert 2027 not in conn.seasons_seen


def test_for_draft_thin_next_season_falls_back_to_stored_window():
    conn = _SeasonWindowConn({(2027, "exact"): 0, (2027, "x"): 4,
                              (2026, "exact"): 30, (2026, "x"): 60})
    adp_map, n, basis, seg, highs = grading_adp_for_draft(
        conn, as_of="2026-12-23T00:04:42", **_DEC_KW)
    assert seg == 2026
    assert basis == "window_90d"
    assert adp_map == {"p1": 7.5}
    assert highs == {"p1": 2}


def test_for_draft_no_window_reports_switched_season():
    # Both seasons thin: no map, but the switched season is still
    # reported so the caller's aggregate ladder tries the next
    # season's aggregate before the stored season's.
    conn = _SeasonWindowConn({(2027, "exact"): 0, (2027, "x"): 4,
                              (2026, "exact"): 1, (2026, "x"): 3})
    adp_map, n, basis, seg, highs = grading_adp_for_draft(
        conn, as_of="2026-12-23T00:04:42", **_DEC_KW)
    assert adp_map == {}
    assert basis is None
    assert seg == 2027
    assert highs == {}


# ── crawler: a mis-stored draft grades on its true segment ──────────

from data_building.trade_intel.draft_adp_crawler import (  # noqa: E402
    compute_and_store_grade_summary,
)

_DRAFT_ROW = {
    "draft_id": "d14", "season": 2026, "draft_type": "startup",
    "num_teams": 10,  # the league record's wrong value
    "is_superflex": True,
    "slot_to_roster_id": {str(i): i for i in range(1, 15)},
    "draft_started_at": None, "crawled_at": None,
    "roster_names": {str(i): f"Team {i}" for i in range(1, 15)},
}
_PICKS14 = _picks(14, rounds=2)
_POSITIONS = [{"player_id": p["player_id"],
               "position": ("QB", "RB", "WR", "TE")[i % 4]}
              for i, p in enumerate(_PICKS14)]
_AGG14 = [{"player_id": p["player_id"],
           "avg_pick": float(p["pick_no"] + 2)} for p in _PICKS14]


class _GradeConn:
    def __init__(self):
        self.queries = []   # (sql, params)
        self.updates = []   # (sql, params)

    def execute(self, sql, params=()):
        params = tuple(params or ())
        self.queries.append((sql, params))
        if sql.startswith("SET LOCAL"):
            return _WindowResult([])
        if sql.startswith("UPDATE"):
            self.updates.append((sql, params))
            return _WindowResult([])
        if "make_interval" in sql:
            return _WindowResult([{"n": 0}])  # empty grading window
        if "COUNT(*)" in sql and "FROM draft_adp_drafts" in sql:
            return _WindowResult([{"n": 500}])  # fat segment
        if "FROM draft_adp_drafts WHERE draft_id" in sql:
            return _WindowResult([_DRAFT_ROW])
        if "FROM draft_adp_picks WHERE draft_id" in sql:
            return _WindowResult(_PICKS14)
        if "FROM draft_adp " in sql:
            return _WindowResult(_AGG14)
        if "FROM player_values" in sql:
            return _WindowResult(_POSITIONS)
        if "FROM player_weekly_metrics" in sql:
            return _WindowResult([])
        raise AssertionError(f"unexpected query: {sql}")


def test_crawler_grades_true_segment_and_corrects_stored_count():
    conn = _GradeConn()
    summary = compute_and_store_grade_summary(conn, "d14")
    assert summary is not None
    # The stored team count was corrected from the draft itself.
    fixes = [p for sql, p in conn.updates if "num_teams = %s" in sql]
    assert fixes and fixes[0][0] == 14
    # The segment aggregate was priced for 14 teams, not the stored 10.
    seg = [p for sql, p in conn.queries if "FROM draft_adp " in sql]
    assert seg and 14 in seg[0]
    # The persisted summary records which basis priced the draft;
    # with the window empty in this fixture it is the season
    # aggregate (of the TRUE 14-team segment, per the checks above).
    stored = [json.loads(p[0]) for sql, p in conn.updates
              if isinstance(p[0], str) and p[0].startswith("{")]
    assert len(stored) == 1
    assert stored[0]["at_draft"]["adp_basis"] == "season_aggregate"
