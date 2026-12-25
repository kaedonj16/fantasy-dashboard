"""Round-complete settlement gating for two-week playoff rounds (PR1 chunk B).

A non-final leg of a multi-week round is only a cumulative lead: no
win moment / confetti on the matchup slide, no "final" in League
Scores (either copy), no W/L or manufactured record in the week
results push, no loser struck/alive-removed from the bracket. The
round-final week settles exactly as before, and one-week leagues are
unchanged.
"""
import pytest

pytest.importorskip("pandas")
pytest.importorskip("numpy")

from dashboard_services import service
from dashboard_services import matchups as mmod
from utils.standings import bracket_alive_rids

ESPN_2WK = {"playoff_week_start": 14, "playoff_matchup_period_length": 2}
ROUNDS = [1, 2]


# ── span helper ──────────────────────────────────────────────────────

def test_week_is_mid_round_leg_espn_two_week():
    assert service.week_is_mid_round_leg(14, ROUNDS, ESPN_2WK, 14) is True
    assert service.week_is_mid_round_leg(14, ROUNDS, ESPN_2WK, 15) is False
    assert service.week_is_mid_round_leg(14, ROUNDS, ESPN_2WK, 16) is True
    assert service.week_is_mid_round_leg(14, ROUNDS, ESPN_2WK, 17) is False


def test_week_is_mid_round_leg_sleeper_types():
    two = {"playoff_round_type": 2}
    assert service.week_is_mid_round_leg(14, ROUNDS, two, 14) is True
    assert service.week_is_mid_round_leg(14, ROUNDS, two, 15) is False
    # Type 1: only the final runs two weeks.
    one = {"playoff_round_type": 1}
    assert service.week_is_mid_round_leg(14, ROUNDS, one, 14) is False
    assert service.week_is_mid_round_leg(14, ROUNDS, one, 15) is True
    assert service.week_is_mid_round_leg(14, ROUNDS, one, 16) is False


def test_week_is_mid_round_leg_one_week_league_never():
    for wk in (14, 15, 16, 17):
        assert service.week_is_mid_round_leg(14, ROUNDS, {}, wk) is False
    assert service.week_is_mid_round_leg(None, ROUNDS, ESPN_2WK, 14) is False
    assert service.week_is_mid_round_leg(14, [], ESPN_2WK, 14) is False


# ── matchup slide win moment ─────────────────────────────────────────

def _slide(mid_round):
    matchup = {
        "left": {"name": "Left", "roster_id": "1", "starters": [],
                 "bench": [], "pts_total": 120.0},
        "right": {"name": "Right", "roster_id": "2", "starters": [],
                  "bench": [], "pts_total": 100.0},
    }
    kwargs = {}
    if mid_round is not None:
        kwargs["mid_round_leg"] = mid_round
    return mmod.render_matchup_slide(
        "2026", matchup, 14, 14, {}, {}, {}, {}, {},
        viewer_roster_id="1", compact=True, **kwargs)


def test_slide_mid_round_leg_has_no_win_moment():
    html = _slide(True)
    assert "matchupwin" not in html
    assert "whistle" not in html
    assert "data-br-confetti" not in html


def test_slide_round_final_week_keeps_win_moment():
    html = _slide(False)
    assert "whistle" in html
    assert "data-br-confetti" in html


def test_slide_default_one_week_behaviour_unchanged():
    html = _slide(None)
    assert "whistle" in html


def test_slide_span_end_stamp_on_matchup_gates():
    matchup = {
        "left": {"name": "Left", "roster_id": "1", "starters": [],
                 "bench": [], "pts_total": 120.0},
        "right": {"name": "Right", "roster_id": "2", "starters": [],
                  "bench": [], "pts_total": 100.0},
        "bracket": "winners", "bracket_round": 1, "round_span_end": 15,
    }
    html = mmod.render_matchup_slide(
        "2026", matchup, 14, 14, {}, {}, {}, {}, {},
        viewer_roster_id="1", compact=True)
    assert "matchupwin" not in html
    assert mmod.matchup_mid_round_leg(matchup, 15) is False
    assert mmod.matchup_mid_round_leg(matchup, 14) is True
    assert mmod.matchup_mid_round_leg({}, 14) is False


# ── League Scores status (matchups.py copy) ──────────────────────────

def _team(rid, pid):
    return {"name": f"T{rid}", "roster_id": str(rid), "avatar": "",
            "starters": [{"pid": pid, "pts": None}], "record": "", "rank": None}


def _scores(mid_round):
    m = {"matchup_id": 1, "left": _team(1, "a"), "right": _team(2, "b")}
    kwargs = {}
    if mid_round is not None:
        kwargs["mid_round_leg"] = mid_round
    out = mmod.build_league_scores_list(
        [m], viewer_rid="1",
        status_by_pid={"a": mmod.STATUS_FINAL, "b": mmod.STATUS_FINAL},
        proj_map={"a": 10.0, "b": 10.0},
        league_id="L1", season=2026, week=14, **kwargs)
    return out[0]["status"]


def test_league_scores_mid_round_leg_is_not_final():
    assert _scores(True) == "in"


def test_league_scores_round_final_is_final():
    assert _scores(False) == "final"
    assert _scores(None) == "final"


# ── League Scores status (routes/user_pages_bp.py copy) ──────────────

def test_user_pages_status_label_gated():
    bp = pytest.importorskip("routes.user_pages_bp")
    assert bp._matchup_status_label({"a": "final"}, ["a"]) == "final"
    assert bp._matchup_status_label(
        {"a": "final"}, ["a"], mid_round_leg=True) == "in"
    assert bp._matchup_status_label(
        {"a": "in_progress"}, ["a"], mid_round_leg=True) == "in"


# ── bracket alive gating ─────────────────────────────────────────────

_BRACKET = [
    {"m": 1, "r": 1, "t1": 1, "t2": 2, "w": 1, "l": 2},
    {"m": 2, "r": 2, "t1": 1, "t2": 3, "w": None, "l": None},
]
_SPANS = {1: (14, 15), 2: (16, 17)}


def test_bracket_alive_mid_round_loser_still_alive():
    alive = bracket_alive_rids(_BRACKET, round_weeks=_SPANS, as_of_week=14)
    assert alive == {"1", "2", "3"}


def test_bracket_alive_round_complete_loser_out():
    alive = bracket_alive_rids(_BRACKET, round_weeks=_SPANS, as_of_week=15)
    assert alive == {"1", "3"}


def test_bracket_alive_without_spans_unchanged():
    assert bracket_alive_rids(_BRACKET) == {"1", "3"}
    # One-week spans: the loser is out once that week has been played.
    one = {1: (14, 14), 2: (15, 15)}
    assert bracket_alive_rids(
        _BRACKET, round_weeks=one, as_of_week=14) == {"1", "3"}


# ── History bracket tab renders gated ────────────────────────────────

def test_history_bracket_html_mid_round_no_strike(monkeypatch):
    pd = pytest.importorskip("pandas")
    from dashboard_services.pages import history_page
    bracket = [
        {"m": 1, "r": 1, "t1": 1, "t2": 2, "w": 1, "l": 2},
        {"m": 2, "r": 1, "t1": 3, "t2": 4, "w": 3, "l": 4},
        {"m": 3, "r": 2, "t1": None, "t2": None,
         "t1_from": {"w": 1}, "t2_from": {"w": 2}},
    ]
    monkeypatch.setattr(history_page, "get_bracket", lambda *a, **k: bracket)
    rows = []
    for rid, pts in ((1, 120.0), (2, 100.0), (3, 110.0), (4, 90.0)):
        rows.append({"week": 14, "matchup_id": 1, "roster_id": rid,
                     "points": pts, "owner": f"T{rid}"})
    ctx = {
        "platform": "espn", "season": 2026, "league_id": "L1",
        "resolved_league_id": "L1",
        "roster_map": {str(i): f"T{i}" for i in range(1, 5)},
        "league": {"settings": dict(ESPN_2WK)},
        "league_settings": dict(ESPN_2WK),
        "df_weekly": pd.DataFrame(rows),
    }
    html = history_page._get_history_bracket_html(ctx)
    assert "Weeks 14-15" in html
    assert "pb-trow--loser" not in html


# ── push week results ────────────────────────────────────────────────

def _patch_push(monkeypatch, settings):
    from utils import push_notifications as pn
    import dashboard_services.platform_api as papi

    def fake_matchups(platform, league_id, week, season, **kw):
        pts = {14: (120.0, 100.0), 15: (130.0, 90.0), 13: (80.0, 70.0)}
        my, opp = pts[int(week)]
        return [
            {"roster_id": 1, "matchup_id": 1, "points": my},
            {"roster_id": 2, "matchup_id": 1, "points": opp},
        ]

    monkeypatch.setattr(papi, "get_matchups", fake_matchups)
    monkeypatch.setattr(papi, "get_rosters", lambda *a, **k: [
        {"roster_id": 1, "owner_id": "u1",
         "settings": {"wins": 10, "losses": 3, "ties": 0}},
        {"roster_id": 2, "owner_id": "u2",
         "settings": {"wins": 3, "losses": 10, "ties": 0}},
    ])
    monkeypatch.setattr(papi, "get_users", lambda *a, **k: [
        {"user_id": "u1", "display_name": "Me", "roster_id": 1},
        {"user_id": "u2", "display_name": "Opp", "roster_id": 2},
    ])
    monkeypatch.setattr(papi, "get_league", lambda *a, **k: {
        "name": "Two Week League", "settings": dict(settings)})
    monkeypatch.setattr(papi, "get_bracket", lambda *a, **k: [
        {"m": 1, "r": 1, "t1": 1, "t2": 2},
        {"m": 2, "r": 2, "t1": None, "t2": None},
    ])
    return pn


def test_push_mid_round_leg_no_result_no_record(monkeypatch):
    pn = _patch_push(monkeypatch, ESPN_2WK)
    res = pn._recap_league_result("espn", "L1", 2026, 14, 1)
    assert res is not None
    assert res["mid_round_leg"] is True
    assert res["h2h"] is None
    assert res["wins"] == 0 and res["losses"] == 0
    assert res["season_wins"] is None
    title, body, _single = pn._week_results_copy([res], 14)
    assert "won" not in title.lower()
    assert "lead" in title.lower()
    assert "120.0 to 100.0" in body
    assert "continues" in body
    assert "now" not in body  # no manufactured record increment


def test_push_round_final_week_settles(monkeypatch):
    pn = _patch_push(monkeypatch, ESPN_2WK)
    res = pn._recap_league_result("espn", "L1", 2026, 15, 1)
    assert res is not None
    assert not res.get("mid_round_leg")
    assert res["h2h"] == "W"
    assert res["wins"] == 1


def test_push_one_week_league_unchanged(monkeypatch):
    pn = _patch_push(monkeypatch, {})
    res = pn._recap_league_result("espn", "L1", 2026, 14, 1)
    assert res is not None
    assert not res.get("mid_round_leg")
    assert res["h2h"] == "W"
    assert res["wins"] == 1


def test_push_copy_multi_mid_round_names_lead_not_record(monkeypatch):
    pn = _patch_push(monkeypatch, ESPN_2WK)
    mid = pn._recap_league_result("espn", "L1", 2026, 14, 1)
    other = dict(mid)
    other["name"] = "Other League"
    other["mid_round_leg"] = False
    other["h2h"] = "W"
    other["wins"] = 1
    other["season_wins"] = 11
    other["season_losses"] = 3
    other["season_ties"] = 0
    title, body, single = pn._week_results_copy([mid, other], 14)
    assert single is None
    assert "mid-round" in body
    assert "Two Week League is now" not in body
