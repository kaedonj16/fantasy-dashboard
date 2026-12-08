"""Waiver batch B (2026-12-08): claim chains, streaming plans, and the
per-position backtest extension.

Kaedon approved the full follow-up batch after PR #3518: real waiver
play is a sequence of claims (primary, same-position fallback, then
the rest), a QB/TE hole deserves a multi-week streaming plan rather
than a fresh one-week add every Tuesday, and the pickup score's
calibration loop must report per-position results so a QB-scale bias
cannot hide inside pooled metrics again.
"""
import importlib.util
from pathlib import Path

from utils.waivers import build_claim_chain, build_streaming_plan

ROOT = Path(__file__).resolve().parents[1]


def _row(pid, name, pos, outcome="add_drop", **kw):
    r = {"player_id": pid, "name": name, "position": pos, "team": "BUF",
         "outcome": outcome, "drop": {"name": kw.pop("drop", "Bench Guy")},
         "faab_target": kw.pop("faab_target", 12),
         "faab_dollars_target": kw.pop("faab_dollars", 24),
         "why": kw.pop("why", "")}
    r.update(kw)
    return r


# ── claim chain ───────────────────────────────────────────────────────────────

def test_chain_primary_fallback_additional():
    rows = [
        _row("te1", "Top Tight End", "TE", why="Fills your TE hole"),
        _row("te2", "Second Tight End", "TE"),
        _row("rb1", "Wire Back", "RB"),
        _row("wr1", "Wire Wideout", "WR", outcome="stash"),
    ]
    chain = build_claim_chain(rows)
    assert [s["player_id"] for s in chain] == ["te1", "te2", "rb1"]
    assert chain[0]["kind"] == "primary"
    assert chain[1]["kind"] == "fallback"
    assert chain[1]["fallback_for"] == "Top Tight End"
    assert chain[2]["kind"] == "additional"
    assert chain[0]["drop_name"] == "Bench Guy"
    assert chain[0]["faab_dollars_target"] == 24


def test_chain_skips_holds_and_caps_length():
    rows = [_row("a", "A", "RB", outcome="hold")]
    rows += [_row(f"p{i}", f"P{i}", "RB") for i in range(6)]
    chain = build_claim_chain(rows, limit=3)
    assert len(chain) == 3
    assert all(s["kind"] != "fallback" or s["rank"] > 1 for s in chain)


# ── streaming plan ────────────────────────────────────────────────────────────

def _cand(pid, name, pos, weekly):
    return {"player_id": pid, "name": name, "position": pos,
            "team": "BUF", "weekly_pts": weekly}


def test_streaming_plan_pairs_around_a_bye():
    cands = [
        _cand("teA", "Streamer A", "TE", [12.0, None, 11.0]),
        _cand("teB", "Streamer B", "TE", [7.0, 9.0, 6.0]),
        _cand("teC", "Streamer C", "TE", [5.0, 5.0, 5.0]),
    ]
    plans = build_streaming_plan(cands, hole_positions={"TE"})
    assert len(plans) == 1
    plan = plans[0]
    assert plan["kind"] == "pair"
    assert [p["player_id"] for p in plan["players"]] == ["teA", "teB"]
    assert [w["player_id"] for w in plan["weeks"]] == ["teA", "teB", "teA"]
    assert plan["weeks"][1]["pts"] == 9.0


def test_streaming_plan_single_when_fully_covered():
    cands = [_cand("qbA", "QB A", "QB", [19.0, 18.0, 20.0]),
             _cand("qbB", "QB B", "QB", [15.0, 15.0, 15.0])]
    plans = build_streaming_plan(cands, hole_positions={"QB"})
    assert plans[0]["kind"] == "single"
    assert len(plans[0]["players"]) == 1


def test_streaming_plan_only_for_hole_positions():
    cands = [_cand("teA", "Streamer A", "TE", [11.0, None, 10.0])]
    assert build_streaming_plan(cands, hole_positions=set()) == []
    assert build_streaming_plan(cands, hole_positions={"RB"}) == []


# ── Waivers API: claim chain rides the payload ────────────────────────────────

import pytest

_RP = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX",
       "BN", "BN", "BN", "BN", "BN", "BN"]
_POS = {"will": "QB", "nix": "QB", "purdy": "QB",
        "rb1": "RB", "rb2": "RB", "rb3": "RB", "rbfa": "RB",
        "wr1": "WR", "wr2": "WR", "wr3": "WR",
        "te1": "TE", "mayf": "QB", "tefa": "TE"}
_NAMES = {p: p.title() for p in _POS}
_VAL = {"will": 2400, "nix": 2100, "purdy": 1500, "rb1": 4000, "rb2": 2600,
        "rb3": 800, "rbfa": 2000, "wr1": 4200, "wr2": 3400, "wr3": 2600,
        "te1": 2400, "mayf": 2600, "tefa": 900}
_PROJ = {"will": 19.5, "nix": 18.0, "purdy": 16.5, "rb1": 15.0, "rb2": 12.0,
         "rb3": 6.0, "rbfa": 16.0, "wr1": 15.0, "wr2": 13.0, "wr3": 11.0,
         "te1": 0.0, "mayf": 21.5, "tefa": 9.5}
_ROSTER = ["will", "nix", "purdy", "rb1", "rb2", "rb3",
           "wr1", "wr2", "wr3", "te1"]


def _api_client(monkeypatch):
    pytest.importorskip("flask")
    pytest.importorskip("pandas")
    from flask import Flask
    import routes.waiver_bp as waiver

    ctx = {
        "current_week": 15, "current_season": 2026,
        "league": {"type": 2, "settings": {"type": 2, "waiver_type": 0}},
        "settings": {"type": 2, "waiver_type": 0},
        "scoring_settings": {}, "raw_scoring_settings": {"rec": 0.5},
        "rosters": [
            {"roster_id": 1, "players": list(_ROSTER), "reserve": [], "taxi": []},
            {"roster_id": 2, "players": ["o1"], "reserve": [], "taxi": []},
        ],
        "users": [],
        "players_index": {
            **{p: {"name": _NAMES[p], "pos": _POS[p], "team": "BUF"}
               for p in _POS},
            "o1": {"name": "o1", "pos": "RB", "team": "GB"},
        },
        "roster_positions": list(_RP),
    }
    rows = [{"id": p, "name": _NAMES[p], "position": _POS[p], "team": "BUF",
             "value": _VAL[p], "sf_value": _VAL[p], "age": 25,
             "pos_rank_label": ""} for p in _POS]
    app = Flask(__name__)
    app.register_blueprint(waiver.waiver_bp)
    monkeypatch.setattr(waiver, "get_nfl_state",
                        lambda: {"season": 2026, "week": 15,
                                 "season_type": "reg"})
    monkeypatch.setattr(waiver, "get_league_ctx_from_cache", lambda *a: ctx)
    monkeypatch.setattr(waiver, "get_model_value_table_cached",
                        lambda *a, **k: rows)
    monkeypatch.setattr(waiver, "get_players_global", lambda *a, **k: {
        p: {"injury_status": "Out" if p == "te1" else "", "team": "BUF"}
        for p in _POS})
    monkeypatch.setattr(waiver, "_sleeper_trending_adds", lambda limit=50: [])
    monkeypatch.setattr("utils.utils.load_week_projection",
                        lambda season, week: {})
    monkeypatch.setattr("utils.utils.load_week_schedule",
                        lambda season, week: [{"away": "BUF", "home": "GB"}])
    monkeypatch.setattr("utils.utils.load_usage_table", lambda *a, **k: [
        {"player_id": p, "ppr_ppg": _PROJ[p]} for p in _PROJ])
    waiver._WAIVER_CANDIDATES_CACHE.clear()
    return app.test_client()


def test_api_payload_carries_claim_chain(monkeypatch):
    client = _api_client(monkeypatch)
    resp = client.get("/api/waiver-candidates?platform=sleeper&league_id=L1"
                      "&season=2026&rid=1&horizon=this_week")
    assert resp.status_code == 200
    data = resp.get_json()
    chain = data["claim_chain"]
    ids = [s["player_id"] for s in chain]
    # The TE hole fill and the RB upgrade are claims; the covered QB
    # (a hold) never enters the chain.
    assert "tefa" in ids and "rbfa" in ids
    assert "mayf" not in ids
    assert chain[0]["kind"] == "primary"
    assert "streaming_plans" in data


# ── backtest: per-position evaluation ─────────────────────────────────────────

def _load_backtest():
    import sys
    spec = importlib.util.spec_from_file_location(
        "backtest_waiver_targets", ROOT / "scripts" / "backtest_waiver_targets.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclass resolution needs the module live
    spec.loader.exec_module(mod)
    return mod


def _snap(bt, week_cands, realized):
    return bt.WeekSnapshot(
        candidates=week_cands, breakout={}, realized_points=realized)


def test_backtest_by_position_exposes_hidden_weak_position():
    bt = _load_backtest()
    from utils.waivers import WEIGHTS
    # Two positions whose realized points track value; pooled metrics
    # look fine. A third position (TE) is inverted: the model's top
    # TEs realize the LEAST, which only the per-position view exposes.
    cands, realized = [], {}
    for i in range(6):
        cands.append({"player_id": f"rb{i}", "position": "RB",
                      "value": 1000 - i * 100, "age": 25})
        realized[f"rb{i}"] = 60.0 - i * 5
    for i in range(6):
        cands.append({"player_id": f"te{i}", "position": "TE",
                      "value": 1000 - i * 100, "age": 25})
        realized[f"te{i}"] = 10.0 + i * 5
    out = bt.evaluate_by_position([_snap(bt, cands, realized)], WEIGHTS, k=3)
    assert out["RB"]["weeks"] == 1
    assert out["RB"]["points_over_replacement"] > 0
    assert out["TE"]["points_over_replacement"] < 0
    assert out["TE"]["spearman_model"] < 0


def test_backtest_by_position_reports_uncovered_not_zero():
    bt = _load_backtest()
    from utils.waivers import WEIGHTS
    cands = [{"player_id": "rb0", "position": "RB", "value": 900, "age": 25}]
    out = bt.evaluate_by_position(
        [_snap(bt, cands, {"rb0": 30.0})], WEIGHTS, k=3)
    # Too few candidates to grade: the position reports no covered
    # weeks instead of a fabricated 0.0.
    assert out["RB"]["weeks"] == 0
    assert out["RB"]["points_over_replacement"] is None
