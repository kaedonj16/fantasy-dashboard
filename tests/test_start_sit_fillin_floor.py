"""Fill-in floor (Kaedon, 2026-12-21): a playing RB whose room's
touch lead is not playing this week is floored at his own raw
projection — the rating's downward adjustments are read off his
backup cameo history and undo information the projection already
priced for the role he steps into. The floor never lowers a score
and never adds information: max(score, proj), fill-ins only.

The touch lead is mechanical (the backtest definition that graded
best): most touches (carries + targets) over his OWN prior 3 played
games, at least 20 — a player-games window, not a team-games one, so
a lead who has been out for weeks is still the lead his backup is
filling in for.

Layers covered here: the pure helpers (utils.start_sit
.rb_touch_lead_pid / .rb_fillin_floor) and the floor composed with
compute_start_score exactly as the scoring paths apply it. The
derivation marker (which RBs carry a touch lead at all) is covered
in tests/test_start_sit_fillin_derive.py.
"""
from utils.start_sit_score import (
    compute_start_score, rb_fillin_floor, rb_touch_lead_pid)


# ---------------------------------------------------------------------------
# Touch lead (rb_touch_lead_pid)
# ---------------------------------------------------------------------------

def test_touch_lead_is_most_touches_over_own_prior_3_played():
    # a: last 3 played = 10+12+8 = 30; b: 3+4+2 = 9.
    assert rb_touch_lead_pid({"a": [5, 10, 12, 8], "b": [3, 4, 2]}) == "a"


def test_touch_lead_window_is_the_players_own_played_games():
    # a's huge week is 4 played games back: outside his own prior-3
    # window (1+1+1 = 3), so b (8+8+8 = 24) is the lead. This is the
    # player-games reading the headline backtest verdict depends on.
    assert rb_touch_lead_pid({"a": [30, 1, 1, 1], "b": [8, 8, 8]}) == "b"


def test_touch_lead_needs_20_touches_or_the_room_has_no_lead():
    # Top total 15 < 20: no established lead, so no fill-ins either.
    assert rb_touch_lead_pid({"a": [5, 5, 5], "b": [2, 2, 2]}) is None
    # Exactly 20 qualifies.
    assert rb_touch_lead_pid({"a": [6, 7, 7], "b": [2, 2, 2]}) == "a"


def test_touch_lead_ties_break_on_player_id():
    assert rb_touch_lead_pid({"b": [10, 10], "a": [10, 10]}) == "a"


def test_touch_lead_skips_empty_and_junk_usage():
    assert rb_touch_lead_pid({"a": [], "b": None, "c": [None, "x"]}) is None
    assert rb_touch_lead_pid({}) is None
    assert rb_touch_lead_pid(None) is None


# ---------------------------------------------------------------------------
# The floor (rb_fillin_floor)
# ---------------------------------------------------------------------------

def test_fillin_dragged_below_projection_is_floored_at_projection():
    # The Tucker shape: computed score dragged under the projection,
    # lead Out with no line -> the score stands at the projection.
    assert rb_fillin_floor(11.7, 13.7, touch_lead_pid="201",
                           lead_status="OUT",
                           lead_proj_pts=0.0) == 13.7


def test_fillin_floored_when_lead_has_no_projection_line():
    # The lead is only Questionable but the feed publishes no line
    # for him at all: the role has already moved (the
    # feed_priced_replacement signal), so the floor fires.
    assert rb_fillin_floor(11.7, 13.7, touch_lead_pid="201",
                           lead_status="QUESTIONABLE",
                           lead_proj_pts=None) == 13.7
    assert rb_fillin_floor(11.7, 13.7, touch_lead_pid="201",
                           lead_status=None,
                           lead_proj_pts=None) == 13.7


def test_fillin_above_projection_is_unchanged():
    # Upward adjustments stand: the floor never trims a score the
    # rating legitimately raised.
    assert rb_fillin_floor(15.2, 13.7, touch_lead_pid="201",
                           lead_status="IR",
                           lead_proj_pts=None) == 15.2


def test_no_floor_when_the_lead_is_playing():
    # Lead active with a projection line: the handcuff world — a
    # dragged score stands exactly as computed.
    assert rb_fillin_floor(11.7, 13.7, touch_lead_pid="201",
                           lead_status=None,
                           lead_proj_pts=15.0) == 11.7
    # Questionable WITH a line is still the handcuff world.
    assert rb_fillin_floor(11.7, 13.7, touch_lead_pid="201",
                           lead_status="QUESTIONABLE",
                           lead_proj_pts=9.0) == 11.7


def test_no_marker_no_floor():
    # A non-fill-in (no touch lead carried on his entry) is never
    # touched, whatever the other inputs say.
    assert rb_fillin_floor(11.7, 13.7) == 11.7
    assert rb_fillin_floor(11.7, 13.7, touch_lead_pid=None,
                           lead_status="OUT",
                           lead_proj_pts=None) == 11.7


def test_floor_never_lowers_and_fails_closed_on_junk():
    assert rb_fillin_floor(0.0, 13.7, touch_lead_pid="201",
                           lead_status="OUT",
                           lead_proj_pts=None) == 13.7
    # A junk lead line fails closed: no floor.
    assert rb_fillin_floor(11.7, 13.7, touch_lead_pid="201",
                           lead_status="QUESTIONABLE",
                           lead_proj_pts="junk") == 11.7
    # A junk score is returned untouched rather than raised on.
    assert rb_fillin_floor("junk", 13.7, touch_lead_pid="201",
                           lead_status="OUT",
                           lead_proj_pts=None) == "junk"


# ---------------------------------------------------------------------------
# The floor composed with compute_start_score (the scoring paths'
# exact composition: raw projection in, floor after the score)
# ---------------------------------------------------------------------------

def _dragged_fillin_score(proj=13.7):
    """A fill-in's computed score with the full drag stack on: cold
    form against his own season line, a backup's bust rate, and the
    not-a-locked-lead role factor."""
    score, _, _ = compute_start_score(
        proj, recent_ppg=4.0, season_ppg=9.0, bust_rate=0.9,
        role_confidence=0.0, position="RB", played_games=8,
        last4_ppg=5.0, usage_delta=-2.0, usage_season_avg=6.0)
    assert score < proj  # the drag is real in this fixture
    return score


def test_composed_fillin_score_floors_at_the_raw_projection():
    score = _dragged_fillin_score()
    floored = rb_fillin_floor(score, 13.7, touch_lead_pid="201",
                              lead_status="OUT", lead_proj_pts=0.0)
    assert floored == 13.7


def test_composed_fillin_score_above_projection_stands():
    score, _, _ = compute_start_score(
        10.0, recent_ppg=18.0, season_ppg=10.0, bust_rate=0.1,
        role_confidence=1.0, position="RB", played_games=10,
        last4_ppg=16.0)
    assert score > 10.0
    assert rb_fillin_floor(score, 10.0, touch_lead_pid="201",
                           lead_status="OUT",
                           lead_proj_pts=None) == score


def test_composed_non_fillin_and_lead_scores_are_unchanged():
    score = _dragged_fillin_score()
    # A non-fill-in RB (no marker on his entry): the same dragged
    # score stands.
    assert rb_fillin_floor(score, 13.7) == score
    # The lead back himself carries no marker either (the derivation
    # only marks non-leads), so his dragged score stands too.
    assert rb_fillin_floor(score, 13.7, touch_lead_pid=None,
                           lead_status="OUT",
                           lead_proj_pts=None) == score
    # And while the lead is active with a line, his fill-in's
    # dragged score stands (handcuff world).
    assert rb_fillin_floor(score, 13.7, touch_lead_pid="201",
                           lead_status=None,
                           lead_proj_pts=16.4) == score
