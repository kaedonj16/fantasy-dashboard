"""PR #3554 follow-on: the playoff checklist reaches the two surfaces
that did not read the Next Steps queue directly.

* The chatbot's Next Steps pack (assistant evidence.next_steps_actions)
  must aggregate app._next_steps_playoff_checklist_actions alongside
  the other queue builders.
* The Front Office Report (ai.front_office_report.build_front_office_data)
  must carry the D/ST pair add and the decoration cuts in its data, its
  top moves / cut candidates, and the prompt payload the written report
  is generated from. The chatbot's Front Office pack consumes that same
  builder, so it inherits the findings from there.

Both surfaces are gated by the SAME window as the queue:
utils.playoff_checklist.playoff_window, active from
playoff_week_start - 2 through the last playoff week. Each surface gets
an in-window and an outside-window test; outside the window the
surfaces must be exactly as they were before the checklist existed.
"""
import pytest

pytest.importorskip("pandas")
pytest.importorskip("numpy")
pytest.importorskip("openai")

import app as app_module  # noqa: E402
from dashboard_services.ai import front_office_report as fmod  # noqa: E402
from dashboard_services.ai.prompts import (  # noqa: E402
    build_front_office_prompt_payload)
from dashboard_services.assistant import evidence  # noqa: E402

# Per-week Sleeper-shaped projections: NO is strong in Weeks 15/17 and
# bottom-third in Week 16; WAS covers Week 16. k1 out-projects k2.
PROJ = {
    15: {"NO": 9.0, "WAS": 5.0, "DEN": 7.0, "KC": 6.0, "BUF": 8.0,
         "MIA": 6.5, "NYJ": 7.5, "SF": 5.0, "k1": 8.0, "k2": 7.0},
    16: {"NO": 2.0, "WAS": 9.5, "DEN": 7.0, "KC": 6.0, "BUF": 8.0,
         "MIA": 6.5, "NYJ": 7.5, "SF": 8.5, "k1": 8.0, "k2": 7.0},
    17: {"NO": 8.0, "WAS": 5.5, "DEN": 7.0, "KC": 6.0, "BUF": 8.0,
         "MIA": 6.5, "NYJ": 7.5, "SF": 5.0, "k1": 8.0, "k2": 7.0},
}

PLAYERS = {
    "k1": {"name": "Kicker One", "pos": "K", "position": "K"},
    "k2": {"name": "Kicker Two", "pos": "K", "position": "K"},
    "qb1": {"name": "Quarter Back", "pos": "QB", "position": "QB"},
}
ROSTER_PIDS = ["NO", "k1", "k2", "qb1"]
RPOS_1QB = ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "K", "DEF", "BN"]


@pytest.fixture
def proj_env(monkeypatch):
    import utils.data_cache as dc
    import utils.projections as proj
    monkeypatch.setattr(dc, "load_week_projection",
                        lambda season, week: dict(PROJ.get(week, {})))
    monkeypatch.setattr(proj, "weekly_projection_points",
                        lambda wm, pid, raw, pos="": (wm or {}).get(pid))
    monkeypatch.setattr(app_module, "get_players_global", lambda: {})


def _ctx(current_week=14):
    return {
        "platform": "sleeper",
        "league_id": "L-pc",
        "current_season": 2026,
        "season": 2026,
        "current_week": current_week,
        "league": {"settings": {"playoff_week_start": 15}},
        "league_settings": {"playoff_week_start": 15},
        "rosters": [
            {"roster_id": 1, "players": list(ROSTER_PIDS),
             "starters": ["qb1", "k1", "NO"], "reserve": [], "taxi": []},
            {"roster_id": 2, "players": ["DEN"],
             "starters": [], "reserve": [], "taxi": []},
        ],
        "players_index": dict(PLAYERS),
        "players_map": dict(PLAYERS),
        "roster_positions": list(RPOS_1QB),
        "raw_scoring_settings": {},
        "model_value_table": [],
    }


# ── Chatbot Next Steps pack ──────────────────────────────────────────────

@pytest.fixture
def quiet_queue(monkeypatch):
    """Silence the queue's other builders so the pack test isolates the
    checklist builder (kept real, with its real window gate)."""
    for name in ("_next_steps_lineup_actions", "_next_steps_waiver_actions",
                 "_next_steps_trade_actions", "_next_steps_roster_actions",
                 "_next_steps_bench_check_actions"):
        monkeypatch.setattr(app_module, name, lambda *a, **k: [])


def test_chatbot_next_steps_includes_checklist_in_window(
        proj_env, quiet_queue):
    actions = evidence.next_steps_actions(_ctx(14), 1, [])
    texts = [a.get("action") or "" for a in actions]
    assert any("Add WAS D/ST to pair with NO D/ST" in t for t in texts)
    assert any(t.startswith("Cut Kicker Two") for t in texts)


def test_chatbot_next_steps_unchanged_outside_window(
        proj_env, quiet_queue):
    # Week 10 is before the run-up (window opens at Week 13 for a
    # Week-15 playoff start): no checklist actions at all.
    assert evidence.next_steps_actions(_ctx(10), 1, []) == []


# ── Front Office Report ──────────────────────────────────────────────────

ROWS = [
    {"id": "qb1", "name": "Quarter Back", "position": "QB", "team": "BUF",
     "age": 27, "value": 900.0, "pos_rank": 3, "pos_rank_label": "QB3",
     "role": "Starter", "trend_7d": None, "injury": "", "bye_week": 7},
    {"id": "NO", "name": "New Orleans Saints", "position": "DEF",
     "team": "NO", "age": None, "value": 100.0, "pos_rank": 12,
     "pos_rank_label": "DEF12", "role": "Depth", "trend_7d": None,
     "injury": "", "bye_week": 11},
    {"id": "k1", "name": "Kicker One", "position": "K", "team": "KC",
     "age": 26, "value": 50.0, "pos_rank": 5, "pos_rank_label": "K5",
     "role": "Depth", "trend_7d": None, "injury": "", "bye_week": 10},
    {"id": "k2", "name": "Kicker Two", "position": "K", "team": "MIA",
     "age": 29, "value": 40.0, "pos_rank": 18, "pos_rank_label": "K18",
     "role": "Depth", "trend_7d": None, "injury": "", "bye_week": 6},
]


@pytest.fixture
def fo_env(monkeypatch):
    """Stub the report's heavy sub-builders; _cut_candidates,
    _drop_add_pairs and _build_top_moves stay real so the checklist is
    exercised through the report's actual ranking and pairing code."""
    team_ctx = {
        "team_name": "Checklist FC", "record": "9-4", "week": 14,
        "season": 2026, "season_phase": "playoffs", "scoring_type": "redraft",
        "direction": "contender", "playoff_pct": 88.0,
        "weakest_positions": [],
    }
    monkeypatch.setattr(fmod, "_ctx_with_playoff_odds",
                        lambda ctx, block=False: ctx)
    monkeypatch.setattr(fmod, "build_team_gm_context",
                        lambda ctx, rid: dict(team_ctx))
    monkeypatch.setattr(fmod, "_trade_targets", lambda *a, **k: [])
    monkeypatch.setattr(fmod, "_qb_context", lambda *a, **k: {
        "add_allowed": False, "excess": [], "total": 1, "healthy": 1,
        "questionable": 0, "is_sf": False, "covered": True,
        "starter_questionable_name": ""})
    monkeypatch.setattr(fmod, "_hole_positions", lambda *a, **k: [])
    monkeypatch.setattr(fmod, "_waiver_targets", lambda *a, **k: [])
    monkeypatch.setattr(fmod, "_urgent_needs", lambda *a, **k: [])
    monkeypatch.setattr(fmod, "_apply_urgency", lambda *a, **k: None)
    monkeypatch.setattr(fmod, "_potential_trade_targets", lambda *a, **k: [])
    monkeypatch.setattr(fmod, "_build_injury_rows", lambda *a, **k: [])
    monkeypatch.setattr(fmod, "_last_week_result", lambda *a, **k: None)
    monkeypatch.setattr(fmod, "_this_week_matchup", lambda *a, **k: None)
    monkeypatch.setattr(fmod, "_waiver_bar_filter",
                        lambda wt, rr, holes: wt)
    monkeypatch.setattr(fmod, "_annotate_waiver_alternatives",
                        lambda *a, **k: None)
    monkeypatch.setattr(fmod, "_opponent_injuries", lambda *a, **k: [])
    monkeypatch.setattr(fmod, "_build_decision_moves", lambda **k: [])
    monkeypatch.setattr(fmod, "_qb_needy_team_count", lambda *a, **k: 0)
    monkeypatch.setattr(fmod, "_build_playoff_path", lambda *a, **k: None)
    monkeypatch.setattr(fmod, "_trade_deadline_info", lambda *a, **k: {})
    monkeypatch.setattr(fmod, "_qb_note", lambda qb: "")
    return team_ctx


def _fo_data(current_week):
    return fmod.build_front_office_data(
        _ctx(current_week), "1",
        model_value_lookup={}, roster_rows=[dict(r) for r in ROWS],
        grades=[])


def test_front_office_carries_checklist_in_window(proj_env, fo_env):
    fo_env["week"] = 14
    data = _fo_data(14)
    assert data is not None
    kinds = {i["kind"] for i in data["playoff_checklist"]}
    assert "def_pair" in kinds
    assert "cut_second_kicker" in kinds
    pair_item = next(i for i in data["playoff_checklist"]
                     if i["kind"] == "def_pair")
    assert pair_item["add_name"] == "WAS D/ST"
    # The findings ride the report's real Top Moves ranking...
    lines = [m["line"] for m in data["top_moves"]]
    assert any("Add WAS D/ST to pair with NO D/ST" in ln for ln in lines)
    # ...and the decoration drop joins cut candidates.
    assert "k2" in {str(c.get("id")) for c in data["cut_candidates"]}
    # The prompt payload carries the checklist so the written report
    # can cite the pair add and the cut.
    payload = build_front_office_prompt_payload(data)
    pc = {i["kind"]: i for i in payload["playoff_checklist"]}
    assert pc["def_pair"]["add"] == "WAS D/ST"
    assert pc["cut_second_kicker"]["drop"] == "Kicker Two"


def test_front_office_unchanged_outside_window(proj_env, fo_env):
    fo_env["week"] = 10
    data = _fo_data(10)
    assert data is not None
    assert data["playoff_checklist"] == []
    assert all("D/ST" not in (m["line"] or "")
               for m in data["top_moves"])
    # Cut candidates fall back to the pre-checklist skill-only list:
    # the second kicker is not in it.
    assert "k2" not in {str(c.get("id")) for c in data["cut_candidates"]}
    payload = build_front_office_prompt_payload(data)
    assert payload["playoff_checklist"] == []
