"""#3982 PR2: two-week playoff rounds on the remaining settlement surfaces.

PR1 (merged Dec 24) gated the core engine, slides, ScoreZone flag,
push, dashboard and portfolio: a non-final leg of a multi-week round is
only a cumulative lead, never a result. These surfaces read settlement
themselves and had no gate on main:

- Weekly Recap (recap_page): its hero and standings status read the raw
  bracket w/l fields, naming round winners on leg 1.
- League Awards (awards): the W/L streak sequences counted leg-1 games
  as wins and losses.
- Weekly Recap AI payload (ai/weekly_recap): storylines counted leg-1
  games in records/streaks, named upset and blowout winners, and the
  prompt framed the week as decided.
- Waivers streaming targets: the playoff-window kicker settle-it stamp
  fired during leg 1, before the round is decided.

Every test pairs the mid-round leg with its final leg (round settles
exactly as before) and a one-week league control (byte-for-byte the old
behavior). Language mirrors PR1: "This playoff round continues next
week; no result is final yet." and lead framing ("You lead", "so far").
"""
from unittest import mock

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("numpy")
pytest.importorskip("flask")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import app as app_module  # noqa: E402
from dashboard_services import awards as aw  # noqa: E402
from dashboard_services.ai.weekly_recap import (  # noqa: E402
    _build_team_storylines, _generate_ai_storyline,
    build_weekly_recap_payload)
from dashboard_services.pages import history_page as H  # noqa: E402
from dashboard_services.pages import recap_page  # noqa: E402
from dashboard_services.service import finalize_team_stats  # noqa: E402

NAMES = {1: "Alpha", 2: "Bravo", 3: "Charlie", 4: "Delta",
         5: "Echo", 6: "Foxtrot", 7: "Golf", 8: "Hotel"}
BASE = {i: 130.0 - 4.0 * (i - 1) for i in range(1, 9)}
SETTINGS_1WK = {"playoff_week_start": 14, "playoff_teams": 6}
SETTINGS_2WK = {"playoff_week_start": 14, "playoff_teams": 6,
                "playoff_round_type": 2}


def _rr_rounds(n=8):
    arr = list(range(1, n + 1))
    rounds = []
    for _ in range(n - 1):
        rounds.append([(arr[i], arr[n - 1 - i]) for i in range(n // 2)])
        arr = [arr[0]] + [arr[-1]] + arr[1:-1]
    return rounds


ROUNDS = _rr_rounds()
# Quarterfinal legs: Charlie beats Foxtrot both legs; Delta wins leg 1,
# Echo wins leg 2 big enough to take the aggregate.
QF_LEG1 = [(1, 3, 131.0, 6, 103.0), (2, 4, 127.0, 5, 123.0)]
QF_LEG2 = [(1, 3, 120.0, 6, 110.0), (2, 4, 118.0, 5, 125.0)]


def _games(week):
    jitter = float((week % 3) - 1)
    return [(mi + 1, a, BASE[a] + jitter, b, BASE[b] + jitter)
            for mi, (a, b) in enumerate(ROUNDS[(week - 1) % 7])]


def _df_weekly(settings, through_leg=1):
    rows = []
    for week in range(1, 14):
        for mid, a, pa, b, pb in _games(week):
            for rid, pts, opp in ((a, pa, pb), (b, pb, pa)):
                rows.append({"week": week, "matchup_id": mid,
                             "roster_id": rid, "points": float(pts),
                             "points_against": float(opp),
                             "finalized": True, "owner": NAMES[rid]})
    legs = [QF_LEG1, QF_LEG2][:through_leg]
    for li, games in enumerate(legs):
        for mid, a, pa, b, pb in games:
            for rid, pts, opp in ((a, pa, pb), (b, pb, pa)):
                rows.append({"week": 14 + li, "matchup_id": mid,
                             "roster_id": rid, "points": float(pts),
                             "points_against": float(opp),
                             "finalized": True, "owner": NAMES[rid]})
    return pd.DataFrame(rows)


def _matchups_by_week(settings, through_leg=1):
    def side(rid, pts):
        return {"roster_id": str(rid), "name": NAMES[rid],
                "username": NAMES[rid], "pts_total": float(pts),
                "starters": [], "bench": [], "avatar": "",
                "lineup_is_historical": True}

    by_week = {}
    for week in range(1, 14):
        by_week[week] = [{"matchup_id": mid, "left": side(a, pa),
                          "right": side(b, pb)}
                         for mid, a, pa, b, pb in _games(week)]
    legs = [QF_LEG1, QF_LEG2][:through_leg]
    for li, games in enumerate(legs):
        by_week[14 + li] = [{"matchup_id": mid, "left": side(a, pa),
                             "right": side(b, pb)}
                            for mid, a, pa, b, pb in games]
    return by_week


def _bracket():
    # Platform-recorded results: leg 1 winners are already in w/l, and
    # at the final leg the aggregate winners are Charlie and Echo.
    return [
        {"r": 1, "m": 1, "t1": 3, "t2": 6, "t1_from": None, "t2_from": None,
         "w": 3, "l": 6},
        {"r": 1, "m": 2, "t1": 4, "t2": 5, "t1_from": None, "t2_from": None,
         "w": 5, "l": 4},
        {"r": 2, "m": 3, "t1": 1, "t2": None, "t1_from": None,
         "t2_from": {"w": 2}, "w": None, "l": None},
        {"r": 2, "m": 4, "t1": 2, "t2": None, "t1_from": None,
         "t2_from": {"w": 1}, "w": None, "l": None},
        {"r": 3, "m": 5, "t1": None, "t2": None, "t1_from": {"w": 3},
         "t2_from": {"w": 4}, "w": None, "l": None},
    ]


def _ctx(settings, through_leg=1):
    df = _df_weekly(settings, through_leg)
    mbw = _matchups_by_week(settings, through_leg)
    latest = 13 + through_leg
    return {
        "platform": "sleeper", "season": 2026, "league_id": "PR2-L",
        "resolved_league_id": "PR2-L",
        "df_weekly": df, "roster_map": dict(NAMES), "users": [],
        "league": {"name": "PR2 Fixture League",
                   "settings": dict(settings)},
        "league_settings": dict(settings),
        "rosters": [{"roster_id": i, "owner_id": str(i), "players": [],
                     "starters": [],
                     "settings": {"wins": 0, "losses": 0, "ties": 0,
                                  "fpts": 0, "fpts_decimal": 0}}
                    for i in range(1, 9)],
        "matchups_by_week": mbw,
        "roster_positions": ["QB", "RB", "WR", "FLEX"],
        "players_index": {}, "players_map": {}, "model_value_table": [],
        "team_stats": finalize_team_stats(df, {}, mbw, [], latest),
        "current_week": latest + 1,
    }


def _patch_bracket(monkeypatch):
    bracket = _bracket()

    def _get(platform, league_id, bracket_type, season=None):
        return bracket if bracket_type == "winners" else []
    monkeypatch.setattr(H, "get_bracket", _get)


_EFF_PATCH = mock.patch(
    "dashboard_services.season_efficiency.compute_league_season_efficiency",
    return_value={"by_rid": {}, "state": "complete",
                  "completed_weeks": [], "incomplete": {}})


def _body(ctx, week, monkeypatch):
    _patch_bracket(monkeypatch)
    with _EFF_PATCH:
        with app_module.app.test_request_context("/"):
            return recap_page.build_recap_body(ctx, selected_week=week,
                                               generic=True)


def _viewer_body(ctx, week, rid, monkeypatch):
    _patch_bracket(monkeypatch)
    monkeypatch.setattr(app_module, "has_premium_for_viewer",
                        lambda *a, **k: False)
    with _EFF_PATCH:
        with app_module.app.test_request_context("/"):
            return recap_page.build_recap_body(
                ctx, selected_week=week,
                viewer_snapshot={"viewer_roster_id": rid},
                defer_activity=True)


def _myteam(body):
    if "<!--recap-myteam-start-->" not in body:
        return ""
    return body.split("<!--recap-myteam-start-->", 1)[1].split(
        "<!--recap-myteam-end-->", 1)[0]


def _hero(body):
    return body.split('class="recap-hero"')[1].split("</header>")[0]


# ── Recap: mid-round leg names no winner ────────────────────────────────

def test_recap_leg1_hero_names_no_winner(monkeypatch):
    body = _body(_ctx(SETTINGS_2WK, through_leg=1), 14, monkeypatch)
    hero = _hero(body)
    assert "move on to the semifinals" not in hero
    assert "are done" not in hero
    assert "This playoff round continues next week" in hero
    # Nobody is out: the recorded leg-1 losers still count as alive
    # (6-team field, no settled losses).
    assert "Still alive" in hero
    assert '<span class="rc-hstat-value">6</span>' in hero
    # Standings status never marks a leg loser Out mid-round (teams
    # that missed the field entirely may still read Out -- that was
    # decided in the regular season).
    for rid in ("4", "6"):
        row = body.split(f'data-rid="{rid}"', 1)[1].split(
            'data-rid="', 1)[0]
        assert "rc-status--out" not in row


def test_recap_leg1_myteam_leads_not_wins(monkeypatch):
    ctx = _ctx(SETTINGS_2WK, through_leg=1)
    view = _myteam(_viewer_body(ctx, 14, "3", monkeypatch))
    assert "You lead Foxtrot" in view
    assert "so far" in view
    assert "move on" not in view
    assert "Cost the Win" not in view

    trailer = _myteam(_viewer_body(ctx, 14, "6", monkeypatch))
    assert "You trail Charlie" in trailer
    assert "Your season is over" not in trailer
    assert "rc-status--out" not in trailer


def test_recap_final_leg_settles_as_before(monkeypatch):
    body = _body(_ctx(SETTINGS_2WK, through_leg=2), 15, monkeypatch)
    hero = _hero(body)
    assert "Charlie and Echo move on to the semifinals" in hero
    assert "Foxtrot and Delta are done" in hero
    assert "This playoff round continues next week" not in hero
    assert '<span class="rc-hstat-value">4</span>' in hero
    assert "rc-status--out" in body

    view = _myteam(_viewer_body(_ctx(SETTINGS_2WK, through_leg=2), 15,
                                "3", monkeypatch))
    assert "You move on to the semifinals" in view


def test_recap_one_week_league_unchanged(monkeypatch):
    body = _body(_ctx(SETTINGS_1WK, through_leg=1), 14, monkeypatch)
    hero = _hero(body)
    assert "Charlie and Echo move on to the semifinals" in hero
    assert "This playoff round continues next week" not in hero
    assert '<span class="rc-hstat-value">4</span>' in hero


# ── Awards: streak sequences skip the unsettled leg ─────────────────────

def _streak_df():
    # A beats B in weeks 1-2 and again in week 3 (the leg under test):
    # counting the leg extends both streaks to 3, skipping it holds 2.
    rows = []
    for week, (pa, pb) in enumerate(
            [(120.0, 100.0), (130.0, 90.0), (150.0, 70.0)], start=1):
        rows.append({"owner": "A", "week": week, "points": pa,
                     "points_against": pb, "matchup_id": week})
        rows.append({"owner": "B", "week": week, "points": pb,
                     "points_against": pa, "matchup_id": week})
    return pd.DataFrame(rows)


def _streak(d, key, team):
    """_awards_core streak entries are (teams, length, spans) tuples."""
    entry = d.get(key)
    if not entry:
        return None
    teams, length = entry[0], entry[1]
    return length if team in teams else None


def test_awards_core_counts_leg_without_gate():
    d = aw._awards_core(_streak_df())
    assert _streak(d, "longest_win_streak", "A") == 3
    assert _streak(d, "longest_loss_streak", "B") == 3


def test_awards_core_skips_unsettled_leg():
    d = aw._awards_core(_streak_df(), mid_round_leg_weeks={3})
    # Week 3 never enters a sequence: both streaks hold at the two
    # settled weeks instead of extending to three.
    assert _streak(d, "longest_win_streak", "A") == 2
    assert _streak(d, "longest_loss_streak", "B") == 2


def test_awards_mid_round_keys_from_bracket(monkeypatch):
    import dashboard_services.platform_api as papi

    def fake_get_bracket(platform, league_id, bracket_type, season=None):
        return _bracket() if bracket_type == "winners" else []
    monkeypatch.setattr(papi, "get_bracket", fake_get_bracket)
    keys = aw._mid_round_leg_week_keys(
        "sleeper", "PR2-L", 2026, SETTINGS_2WK, [14, 15, 16])
    assert keys == {(2026, 14), (2026, 16)}
    # One-week settings establish no multi-week span: fail-closed empty.
    assert aw._mid_round_leg_week_keys(
        "sleeper", "PR2-L", 2026, SETTINGS_1WK, [14, 15, 16]) == set()


# ── AI weekly recap payload ─────────────────────────────────────────────

def _payload(settings, week, through_leg=1):
    ctx = _ctx(settings, through_leg)
    return build_weekly_recap_payload(
        ctx["df_weekly"], ctx["matchups_by_week"], week,
        {str(i): NAMES[i] for i in range(1, 9)},
        {"name": "PR2 Fixture League", "settings": dict(settings)})


def test_ai_payload_leg1_names_no_result():
    payload = _payload(SETTINGS_2WK, 14)
    assert payload["mid_round_leg"] is True
    assert payload["upsets"] == []
    assert payload["biggest_blowout"] is None
    for ctx_entry in payload["matchups"]:
        assert ctx_entry["winner"] is None
    charlie = next(s for s in payload["teams"]
                   if s["team"] == "Charlie")
    assert charlie["won"] is None
    # The leg does not move his record: still his 13-week regular line.
    reg = _build_team_storylines(_df_weekly(SETTINGS_2WK, 1), 13,
                                 {str(i): NAMES[i] for i in range(1, 9)})
    reg_charlie = next(s for s in reg if s["team"] == "Charlie")
    assert charlie["record_after"] == reg_charlie["record_after"]


def test_ai_payload_final_leg_settles(monkeypatch):
    payload = _payload(SETTINGS_2WK, 15, through_leg=2)
    assert "mid_round_leg" not in payload
    winners = {c["winner"] for c in payload["matchups"]}
    assert winners == {"Charlie", "Echo"}


def test_ai_payload_one_week_league_unchanged():
    payload = _payload(SETTINGS_1WK, 14)
    assert "mid_round_leg" not in payload
    winners = {c["winner"] for c in payload["matchups"]}
    assert winners == {"Charlie", "Delta"}


def test_ai_prompt_mid_round_block_only_on_leg(monkeypatch):
    import dashboard_services.ai.weekly_recap as wr
    seen = {}

    def fake_create(**kwargs):
        seen["prompt"] = kwargs["input"][1]["content"]
        return mock.Mock(output_text=(
            '{"headline": "h", "paragraphs": ["p"], '
            '"looking_ahead": ""}'))

    fake_client = mock.Mock()
    fake_client.responses.create = fake_create
    monkeypatch.setattr(wr, "get_ai_client", lambda: fake_client)

    _generate_ai_storyline(_payload(SETTINGS_2WK, 14))
    assert "non-final leg of a two-week playoff round" in seen["prompt"]
    assert "no team has won, lost, advanced, or been eliminated" \
        in seen["prompt"]

    _generate_ai_storyline(_payload(SETTINGS_1WK, 14))
    assert "non-final leg of a two-week playoff round" not in seen["prompt"]


# ── Waivers: settle-it waits for the round's final week ─────────────────

WAIVER_SCHEDULE = [
    {"home": "KC", "away": "BUF", "gameDate": "20261210"},
    {"home": "MIA", "away": "NE", "gameDate": "20261210"},
]
WAIVER_IMPLIED = {"KC": 28.0, "BUF": 24.0, "MIA": 17.0, "NE": 19.0}
WAIVER_PLAYERS = {
    "k_kc": {"pos": "K", "team": "KC", "name": "KC Kicker"},
    "k_buf": {"pos": "K", "team": "BUF", "name": "BUF Kicker"},
    "k_mia": {"pos": "K", "team": "MIA", "name": "MIA Kicker"},
}
WAIVER_K_PROJ = {
    15: {"k_kc": 5.0, "k_buf": 6.0, "k_mia": 7.0},
    16: {"k_kc": 5.0, "k_buf": 6.0, "k_mia": 9.0},
    17: {"k_kc": 5.0, "k_buf": 6.0, "k_mia": 8.0},
}


@pytest.fixture
def waiver_env(monkeypatch):
    import utils.data_cache as dc
    import utils.projections as proj
    import utils.start_sit as ss
    monkeypatch.setattr(dc, "load_week_sched",
                        lambda season, week: list(WAIVER_SCHEDULE))
    monkeypatch.setattr(dc, "load_week_projection",
                        lambda season, week: dict(
                            WAIVER_K_PROJ.get(week, {})))
    monkeypatch.setattr(proj, "weekly_projection_points",
                        lambda wm, pid, raw, pos="": (wm or {}).get(pid))
    monkeypatch.setattr(ss, "build_week_conditions",
                        lambda season, week, games: {
                            t: {"implied_total": v}
                            for t, v in WAIVER_IMPLIED.items()})


def _waiver_ctx(settings, week):
    return {
        "current_week": week,
        "roster_positions": ["QB", "RB", "WR", "TE", "K", "DEF", "BN"],
        "rosters": [{"roster_id": 1, "players": []}],
        "players_index": dict(WAIVER_PLAYERS),
        "league": {"settings": dict(settings)},
        "raw_scoring_settings": {},
    }


def test_waiver_settle_pick_waits_out_leg1(waiver_env):
    from utils.waivers import streaming_targets
    settings = {"playoff_week_start": 15, "playoff_teams": 6,
                "playoff_round_type": 2}
    res = streaming_targets(_waiver_ctx(settings, 15), 2026)
    top = res["kicker"][0]
    # The summed playoff ranking still renders; only the settle-it
    # stamp waits for the round to be decided.
    assert top["player_id"] == "k_mia"
    assert top["playoff_proj_total"] is not None
    assert "settle_pick" not in top


def test_waiver_settle_pick_fires_on_final_leg(waiver_env):
    from utils.waivers import streaming_targets
    settings = {"playoff_week_start": 15, "playoff_teams": 6,
                "playoff_round_type": 2}
    res = streaming_targets(_waiver_ctx(settings, 16), 2026)
    top = res["kicker"][0]
    assert top["player_id"] == "k_mia"
    assert top["settle_pick"] is True


def test_waiver_settle_pick_one_week_league_unchanged(waiver_env):
    from utils.waivers import streaming_targets
    settings = {"playoff_week_start": 15, "playoff_teams": 6}
    res = streaming_targets(_waiver_ctx(settings, 15), 2026)
    top = res["kicker"][0]
    assert top["player_id"] == "k_mia"
    assert top["settle_pick"] is True
