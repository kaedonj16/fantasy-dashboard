"""Next Steps lineup swaps must run on the blended start score.

Regression for Kaedon's 2026-12-04 report (Week 13): the Start/Sit
score ranked Ollie Gordon II over Quinshon Judkins (11.35 vs 10.94),
but Next Steps told him to start Judkins over Gordon because it fed
raw projections (11.5 vs 9.7) to the swap solver. Every other advice
surface (Start/Sit, Autopilot, Lineup Lab) uses the blended score;
Next Steps was the last projection-only one. These tests pin the
score path: projection order never overrides score order, a genuine
score upgrade still surfaces with score-quoting copy, a sub-0.5 score
edge is a coin flip (no nudge), and the locked / injured exclusions
hold on the score path. When the pool cannot score anyone, the
legacy projection behavior remains as the fail-open fallback.
"""
import time

import pytest

pd = pytest.importorskip("pandas")

import app as app_module  # noqa: E402

NOW = time.time()

# pid: (name, team) - all RBs, two RB slots, no flex: pure same-position
# pairing, exactly the Gordon/Judkins shape.
PLAYERS = {
    "gordon": ("Ollie Gordon II", "MIA"),
    "judkins": ("Quinshon Judkins", "CLE"),
    "rb_ok": ("Steady Back", "DET"),
    "weak": ("Weak Starter", "NYJ"),
    "riser": ("Rising Back", "BUF"),
    "close": ("Close Back", "TEN"),
    "hurt": ("Hurt Back", "HOU"),
}
GAMES = [
    ("MIA", "DEN"), ("CLE", "CIN"), ("DET", "GB"),
    ("NYJ", "BUF"), ("TEN", "HOU"),
]


def _run(monkeypatch, *, proj, scores, starters, players,
         statuses=None, past_teams=()):
    statuses = statuses or {}
    full = {
        pid: {
            "full_name": name, "team": team, "position": "RB",
            "injury_status": statuses.get(pid, ""),
        }
        for pid, (name, team) in PLAYERS.items()
    }
    monkeypatch.setattr(app_module, "get_players_global", lambda: full)

    def fake_schedule(season, week):
        return [
            {
                "home": home, "away": away,
                "gameTime_epoch": NOW - 3600 if home in past_teams else NOW + 3600,
            }
            for home, away in GAMES
        ]

    monkeypatch.setattr(app_module, "load_week_schedule", fake_schedule)

    if scores is None:
        pool = {"kind": None, "by_pos": {}, "by_pid": {}}
    else:
        pool = {"kind": "score", "by_pos": {}, "by_pid": dict(scores)}
    monkeypatch.setattr(
        app_module, "start_score_pool_scores", lambda *a, **k: pool)

    roster_players = list(players)
    ctx = {
        "platform": "sleeper",
        "league_id": "L1",
        "current_season": 2026,
        "current_week": 13,
        "rosters": [{
            "roster_id": 1,
            "starters": list(starters),
            "players": roster_players,
            "reserve": [],
            "taxi": [],
        }],
        "players_map": {
            pid: {"name": name, "team": team, "pos": "RB"}
            for pid, (name, team) in PLAYERS.items()
            if pid in roster_players
        },
        "roster_positions": ["RB", "RB", "BN", "BN", "BN"],
        "proj_by_week": {13: {"projections": dict(proj)}},
    }
    with app_module.app.test_request_context("/"):
        return app_module._next_steps_lineup_actions(ctx, 1)


GORDON_JUDKINS_PROJ = {"gordon": 9.7, "judkins": 11.5, "rb_ok": 12.0}
GORDON_JUDKINS_SCORE = {"gordon": 11.35, "judkins": 10.94, "rb_ok": 12.5}


def test_score_order_beats_projection_order_no_judkins_swap(monkeypatch):
    # The Week 13 case verbatim: Judkins out-projects Gordon by 1.8 but
    # Gordon's start score is higher. No Judkins-over-Gordon action, and
    # no swap action at all (the score-optimal lineup is already set).
    actions = _run(
        monkeypatch,
        proj=GORDON_JUDKINS_PROJ, scores=GORDON_JUDKINS_SCORE,
        starters=["gordon", "rb_ok"],
        players=["gordon", "rb_ok", "judkins"],
    )
    assert actions == []


def test_projection_fallback_reproduces_the_old_call(monkeypatch):
    # Control / fail-open: with no pool scores at all, the same fixture
    # falls back to the legacy projection behavior (the quiet
    # sub-threshold Judkins nudge) instead of going silent.
    actions = _run(
        monkeypatch,
        proj=GORDON_JUDKINS_PROJ, scores=None,
        starters=["gordon", "rb_ok"],
        players=["gordon", "rb_ok", "judkins"],
    )
    assert len(actions) == 1
    assert actions[0]["action"] == "Start Quinshon Judkins over Ollie Gordon II"
    assert "projects 11.5" in actions[0]["why"]


def test_genuine_score_upgrade_surfaces_with_score_copy(monkeypatch):
    # Riser projects LESS than Weak (10.0 vs 11.0) but his start score
    # is far higher (13.5 vs 9.0): the swap fires and the copy quotes
    # the scores, not a projected-points gain that does not exist.
    actions = _run(
        monkeypatch,
        proj={"weak": 11.0, "riser": 10.0, "rb_ok": 12.0},
        scores={"weak": 9.0, "riser": 13.5, "rb_ok": 12.5},
        starters=["weak", "rb_ok"],
        players=["weak", "rb_ok", "riser"],
    )
    assert len(actions) == 1
    a = actions[0]
    assert a["action"] == "Start Rising Back over Weak Starter"
    assert a["why"] == (
        "Rising Back's start score is 13.5 vs Weak Starter's 9.0."
    )
    assert a["impact"] == "+4.5 start score"
    assert a["priority"] == "high"


def test_sub_half_point_score_edge_is_a_coin_flip(monkeypatch):
    # Close out-scores Gordon by only 0.25: under the 0.5 floor that is
    # not a nudge, and the score path has no sub-threshold quiet pass.
    actions = _run(
        monkeypatch,
        proj={"gordon": 9.7, "close": 10.1, "rb_ok": 12.0},
        scores={"gordon": 11.35, "close": 11.6, "rb_ok": 12.5},
        starters=["gordon", "rb_ok"],
        players=["gordon", "rb_ok", "close"],
    )
    assert actions == []


def test_locked_starter_excluded_on_score_path(monkeypatch):
    # Gordon's game already kicked off: even a bench back with a much
    # higher score cannot be suggested in his place.
    actions = _run(
        monkeypatch,
        proj={"gordon": 2.0, "riser": 15.0, "rb_ok": 12.0},
        scores={"gordon": 2.0, "riser": 15.0, "rb_ok": 12.5},
        starters=["gordon", "rb_ok"],
        players=["gordon", "rb_ok", "riser"],
        past_teams=("MIA",),
    )
    assert actions == []


# ── DEF: the Week 15, 2026 Fleaflicker case ─────────────────────────
# Next Steps said start Washington D/ST (proj 6.3) over Seattle (proj
# 5.0) because the pool never scored DEF, so both sides fell back to
# raw projections — while the Lab's start score ranked Seattle higher.
# The pool now scores K/DEF, so these pin the same score-over-projection
# behavior for a defense that the RB tests above pin for skill players.
#
# The scores below are the TRIMMED K/DEF scores (2026-12-17 audit):
# projection x the inverted opponent-total Vegas leg, nothing else.
# The generic formula's form blend could manufacture a big inversion
# (Seattle 5.0 -> 6.4 over Washington 6.3); the trim cannot — the leg
# moves a defense at most +4% / -6%, so it only flips NEAR-TIED
# projections. The fixture is exactly that shape: Seattle projects
# 12.0 against the week's lowest opponent total (x1.04 -> 12.48) and
# Washington projects 12.3 against the highest (x0.94 -> 11.56).

DEF_PLAYERS = {
    "sea_dst": ("Seattle Seahawks", "SEA"),
    "was_dst": ("Washington Commanders", "WAS"),
}
DEF_PROJ = {"sea_dst": 12.0, "was_dst": 12.3}
DEF_SCORE = {"sea_dst": 12.48, "was_dst": 11.56}


def _run_def(monkeypatch, *, proj, scores, starters):
    full = {
        pid: {
            "full_name": name, "team": team, "position": "DEF",
            "injury_status": "",
        }
        for pid, (name, team) in DEF_PLAYERS.items()
    }
    monkeypatch.setattr(app_module, "get_players_global", lambda: full)
    monkeypatch.setattr(
        app_module, "load_week_schedule",
        lambda season, week: [
            {"home": "SEA", "away": "WAS", "gameTime_epoch": NOW + 3600},
        ],
    )
    if scores is None:
        pool = {"kind": None, "by_pos": {}, "by_pid": {}}
    else:
        pool = {"kind": "score", "by_pos": {}, "by_pid": dict(scores)}
    monkeypatch.setattr(
        app_module, "start_score_pool_scores", lambda *a, **k: pool)
    ctx = {
        "platform": "sleeper",
        "league_id": "L1",
        "current_season": 2026,
        "current_week": 15,
        "rosters": [{
            "roster_id": 1,
            "starters": list(starters),
            "players": list(DEF_PLAYERS),
            "reserve": [],
            "taxi": [],
        }],
        "players_map": {
            pid: {"name": name, "team": team, "pos": "DEF"}
            for pid, (name, team) in DEF_PLAYERS.items()
        },
        "roster_positions": ["DEF", "BN", "BN"],
        "proj_by_week": {15: {"projections": dict(proj)}},
    }
    with app_module.app.test_request_context("/"):
        return app_module._next_steps_lineup_actions(ctx, 1)


def test_def_score_order_beats_projection_order_no_swap(monkeypatch):
    # The trimmed shape: Washington out-projects Seattle 12.3 to 12.0,
    # but the opponent-total leg lifts Seattle's score above
    # Washington's (12.48 vs 11.56) and Seattle is already starting.
    # No Washington-over-Seattle action.
    actions = _run_def(
        monkeypatch, proj=DEF_PROJ, scores=DEF_SCORE,
        starters=["sea_dst"],
    )
    assert actions == []


def test_def_genuine_score_upgrade_surfaces_with_score_copy(monkeypatch):
    # Reverse: Washington is starting. Seattle's score edge (12.48 vs
    # 11.56, a 0.92 gap — clear of the 0.5 coin-flip floor) fires the
    # swap even though Seattle projects LESS, and the copy quotes the
    # start scores, not projected points.
    actions = _run_def(
        monkeypatch, proj=DEF_PROJ, scores=DEF_SCORE,
        starters=["was_dst"],
    )
    assert len(actions) == 1
    a = actions[0]
    assert a["action"] == "Start Seattle Seahawks over Washington Commanders"
    assert a["why"] == (
        "Seattle Seahawks's start score is 12.5 vs "
        "Washington Commanders's 11.6."
    )
    assert a["impact"] == "+0.9 start score"


def test_injured_bench_player_never_the_in_side_on_score_path(monkeypatch):
    # Hurt owns the pool's top score but is listed Out: he is excluded
    # from the "in" side, so no swap is suggested.
    actions = _run(
        monkeypatch,
        proj={"weak": 8.0, "hurt": 16.0, "rb_ok": 12.0},
        scores={"weak": 8.0, "hurt": 16.0, "rb_ok": 12.5},
        starters=["weak", "rb_ok"],
        players=["weak", "rb_ok", "hurt"],
        statuses={"hurt": "Out"},
    )
    assert actions == []
