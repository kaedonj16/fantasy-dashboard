"""Parity: Front Office potential targets run the shared checks.

_potential_trade_targets historically priced its own packages with
no legality pass: it could pitch a designated keeper as a target,
offer the viewer's own designated keeper as payment, and pitch a
partner's sole starter as a Reach. These tests pin the shared
layers' vetoes (keeper locks + trade_partner_checks.evaluate_package).
"""
import pytest

import dashboard_services.ai.front_office_report as fmod
from dashboard_services.ai.front_office_report import (
    _potential_trade_targets,
)


@pytest.fixture(autouse=True)
def _real_bindings(monkeypatch):
    # Whichever FO harness imports front_office_report first binds
    # its import-time stubs into the module: the espn safe_float
    # stub returns the default for every input (zeroing all values)
    # and utils.roster_strength may be stubbed to the int 0. Pin the
    # real semantics, as the sibling FO harnesses do, and let
    # monkeypatch restore them afterwards.
    monkeypatch.setattr(
        fmod, "safe_float",
        lambda x, default=0.0: default if x is None else float(x))
    monkeypatch.setattr(
        fmod, "STARTER_THRESHOLD",
        {"QB": 500, "RB": 350, "WR": 350, "TE": 200})


def _mk(players):
    """players: {pid: (pos, value)} -> (players_index, value_lookup)."""
    index, lookup = {}, {}
    for pid, (pos, value) in players.items():
        index[pid] = {"position": pos, "full_name": pid.upper(),
                      "team": "BUF", "age": 25}
        lookup[pid] = {"value": float(value), "position": pos,
                       "name": pid.upper(), "age": 25}
    return index, lookup


def _ctx():
    players = {
        # Viewer: one QB (not sendable), deep skill room.
        "vq1": ("QB", 900),
        "vrb1": ("RB", 800), "vrb2": ("RB", 700), "vrb3": ("RB", 650),
        "vrb4": ("RB", 600),
        "vwr1": ("WR", 780), "vwr2": ("WR", 720), "vwr3": ("WR", 680),
        "vwr4": ("WR", 620),
        "vte1": ("TE", 500),
        # Partner 2: a SOLE startable QB.
        "pq1": ("QB", 1000), "pq2": ("QB", 100),
        "prb1": ("RB", 850), "prb2": ("RB", 640),
        "pwr1": ("WR", 810), "pwr2": ("WR", 660), "pte1": ("TE", 480),
        # Partner 3: two startable QBs; the backup is gettable.
        "tq1": ("QB", 950), "tq2": ("QB", 800),
        "trb1": ("RB", 840), "trb2": ("RB", 630),
        "twr1": ("WR", 820), "twr2": ("WR", 670), "tte1": ("TE", 470),
    }
    index, lookup = _mk(players)

    def roster(rid, pids, **kw):
        row = {"roster_id": rid, "players": pids,
               "starters": pids[:6], "settings": {}}
        row.update(kw)
        return row

    ctx = {
        "players_index": index,
        "model_value_table": [],
        "roster_positions": ["QB", "RB", "RB", "WR", "WR", "TE",
                             "FLEX"],
        "rosters": [
            roster(1, ["vq1", "vrb1", "vrb2", "vrb3", "vrb4",
                       "vwr1", "vwr2", "vwr3", "vwr4", "vte1"]),
            roster(2, ["pq1", "pq2", "prb1", "prb2", "pwr1", "pwr2",
                       "pte1"]),
            roster(3, ["tq1", "tq2", "trb1", "trb2", "twr1", "twr2",
                       "tte1"]),
        ],
        "roster_map": {"1": "Viewer", "2": "Sole QB FC",
                       "3": "Two QB FC"},
        "platform": "sleeper", "league_id": "L", "season": 2026,
    }
    return ctx, lookup


def test_sole_starter_is_vetoed_by_the_shared_check():
    ctx, lookup = _ctx()
    out = _potential_trade_targets(ctx, "1", lookup, ["QB"])
    ids = {c["id"] for c in out}
    # Partner 2's only QB would leave him with nobody: the shared
    # check drops the pitch entirely.
    assert "pq1" not in ids
    # Partner 3's backup survives the same check and is annotated.
    assert "tq2" in ids
    kept = next(c for c in out if c["id"] == "tq2")
    assert kept["partner_check"]["viable"] is True
    assert "_pkg" not in kept      # internal package never leaks


def test_designated_keeper_is_never_a_target():
    ctx, lookup = _ctx()
    ctx["rosters"][2]["keepers"] = ["tq2"]   # designated: untradeable
    out = _potential_trade_targets(ctx, "1", lookup, ["QB"])
    ids = {c["id"] for c in out}
    assert "tq2" not in ids
    # The starter in front of him is still a legal (Reach) target.
    assert "tq1" in ids


def test_viewers_designated_keeper_is_never_the_payment():
    ctx, lookup = _ctx()
    open_out = _potential_trade_targets(ctx, "1", lookup, ["QB"])
    open_gap = next(c for c in open_out
                    if c["id"] == "tq2")["gap_pct"]
    # The viewer's cheapest sendable skill piece (vte1, 500) is a
    # designated keeper: he leaves the surplus pool, so the fairest
    # package for tq2 (800) is repriced from [500, 600] (73% gap)
    # to [600] alone (75% gap). The keeper was not spent.
    ctx["rosters"][0]["keepers"] = ["vte1"]
    out = _potential_trade_targets(ctx, "1", lookup, ["QB"])
    kept = next(c for c in out if c["id"] == "tq2")
    assert kept["partner_check"]["viable"] is True
    assert open_gap == 73
    assert kept["gap_pct"] == 75


# ── Alignment (2026-12-10): Front Office runs the shared selector ──
# The report used to re-implement the waiver gates and never call
# rank_team_waiver_suggestions, so its adds could diverge from the
# Waivers page / Next Steps. These tests pin the shared path: same
# top pick, selector-named drops, dollar FAAB, lineup-engine moves,
# and a cache fingerprint that notices target changes.

import dashboard_services.ai.front_office_report as _fmod2  # noqa: E402


@pytest.fixture
def _selector_inputs(monkeypatch):
    """Isolate the selector's file/DB/network inputs: no opportunity
    maps (the fail-closed / attested-hole paths are what this fixture
    exercises), no transactions delta, no role states, no DB."""
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setattr(
        "utils.waivers.selector_opportunity_inputs",
        lambda **kw: {"weekly_maps": None, "forward_pts_by_pid": {},
                      "weekly_pts_by_pid": {}, "weekly_availability": []})
    monkeypatch.setattr(
        "utils.waiver_freshness.get_transactions_delta",
        lambda *a, **k: {})
    monkeypatch.setattr(
        "utils.waiver_role.resolve_role_states", lambda *a, **k: {})


def _alignment_ctx():
    rows = [
        ("qb1", "QB", 600, 5), ("rb1", "RB", 500, 10), ("rb2", "RB", 450, 14),
        ("wr1", "WR", 480, 12), ("wr2", "WR", 430, 16), ("rb3", "RB", 400, 20),
        ("wr3", "WR", 120, 60),
        ("qb_wire", "QB", 800, 5), ("wr_flash", "WR", 700, 15),
        ("te_wire", "TE", 260, 8),
    ]
    table = [{"id": pid, "name": pid.upper(), "position": pos, "team": "BUF",
              "value": val, "pos_rank": rk,
              "pos_rank_label": f"{pos}{rk}", "age": 26}
             for pid, pos, val, rk in rows]
    pidx = {pid: {"full_name": pid.upper(), "position": pos, "team": "BUF"}
            for pid, pos, val, rk in rows}
    ctx = {
        "league_id": "L", "platform": "sleeper", "season": 2026,
        "current_season": 2026, "current_week": 7, "week": 7,
        "rosters": [
            {"roster_id": 1,
             "players": ["qb1", "rb1", "rb2", "wr1", "wr2", "rb3", "wr3"],
             "starters": ["qb1", "rb1", "rb2", "wr1", "wr2", "rb3"],
             "settings": {"waiver_budget_used": 25}},
            {"roster_id": 2, "players": [], "starters": [], "settings": {}},
        ],
        "roster_positions": ["QB", "RB", "RB", "WR", "WR", "TE",
                             "FLEX", "BN", "BN", "BN"],
        "players_index": pidx, "players_map": {}, "players": {},
        "model_value_table": table,
        "league_settings": {"waiver_type": 2, "waiver_budget": 100},
        "scoring_settings": {}, "raw_scoring_settings": {},
    }
    return ctx, table


def _fo_targets(ctx, table):
    from dashboard_services.ai.context_builders import (
        build_model_value_lookup,
    )
    lookup = build_model_value_lookup(
        table, is_sf=False, scoring_type="redraft")
    return fmod._waiver_targets(
        ctx, "1", lookup, "redraft", ["WR"], qb_add_allowed=True,
        hole_positions=["TE"], direction="contender", playoff_pct=80)


def test_fo_waiver_top_pick_matches_shared_selector(_selector_inputs):
    from utils.digest import (
        _waiver_need_context,
        waiver_add_clears_quality_bar,
        waiver_drop_bar_value,
    )
    from utils.waivers import rank_team_waiver_suggestions

    ctx, table = _alignment_ctx()
    targets = _fo_targets(ctx, table)
    # The TE hole fill is the only survivor: the covered QB room's
    # wire QB is suppressed by the selector's coverage rule and the
    # high-value WR with no lineup gain and no attested hole fails
    # the selector's fail-closed classification gate. The old FO
    # gates ranked both of those ahead of the TE.
    assert [t["id"] for t in targets] == ["te_wire"]
    assert targets[0]["why"] == "Fills your TE hole"

    pidx = ctx["players_index"]
    roster = ["qb1", "rb1", "rb2", "wr1", "wr2", "rb3", "wr3"]
    value_by_pid = {r["id"]: float(r["value"]) for r in table}
    need_mults, gaps = _waiver_need_context(
        roster, ctx["roster_positions"], pidx)
    direct = rank_team_waiver_suggestions(
        [{"player_id": pid, "name": pid.upper(), "position": pos,
          "team": "BUF", "value": val, "age": 26, "pos_rank": rk}
         for pid, pos, val, rk in [
             ("qb_wire", "QB", 800, 5), ("wr_flash", "WR", 700, 15),
             ("te_wire", "TE", 260, 8)]],
        owned_ids=set(roster), roster_pids=roster,
        roster_positions=ctx["roster_positions"],
        positions_by_pid={k: v["position"] for k, v in pidx.items()},
        roster_values_by_pid=value_by_pid,
        teams_by_pid={k: v["team"] for k, v in pidx.items()},
        drop_bars=waiver_drop_bar_value(roster, value_by_pid, {}, pidx),
        starter_gaps=gaps, need_mults=need_mults,
        is_redraft=True, is_sf=False, n_teams=2,
        quality_bar_fn=waiver_add_clears_quality_bar,
        direction="contender", playoff_pct=80,
        waiver_type="faab", budget_total=100, budget_remaining=75,
        limit=4, require_team=True, hard_exclude_serious=True,
    )
    assert [r["player_id"] for r in direct] == [t["id"] for t in targets]


def test_fo_waiver_faab_names_dollars_when_budget_known(_selector_inputs):
    ctx, table = _alignment_ctx()
    targets = _fo_targets(ctx, table)
    faab = targets[0]["faab"]
    # $100 season budget, $25 spent on the viewer's roster settings:
    # guidance is priced off the $75 remaining, in dollars.
    assert faab["budget_basis"] == "remaining_budget"
    assert faab["target"] is not None
    assert targets[0]["claim_guidance"]


def test_drop_add_pairs_use_selector_named_drop():
    cuts = [{"id": "wr3", "name": "Tail WR", "position": "WR",
             "value": 50.0}]
    waivers = [{"id": "te_wire", "name": "Wire TE", "position": "TE",
                "value": 260.0, "drop_pid": "rb3"}]
    roster_rows = [
        {"id": "wr3", "name": "Tail WR", "position": "WR", "value": 50.0},
        {"id": "rb3", "name": "Flex RB", "position": "RB", "value": 400.0},
    ]
    pairs = fmod._drop_add_pairs(cuts, waivers, roster_rows=roster_rows)
    # The selector's judged drop wins over the value-tail cut, even
    # though the tail cut is cheaper and the old pairing took it.
    assert pairs[0]["drop"]["id"] == "rb3"
    assert pairs[0]["drop"]["name"] == "Flex RB"


def test_cut_candidates_respect_protections():
    # roster_rows arrive value-sorted desc, as _build_roster_rows
    # returns them; the cut candidates are the tail of that order.
    rows = [
        {"id": "star", "name": "Star RB", "position": "RB",
         "value": 900.0},
        {"id": "c3", "name": "Cut TE", "position": "TE", "value": 50.0},
        {"id": "c2", "name": "Cut WR", "position": "WR", "value": 40.0},
        {"id": "keep", "name": "Keeper RB", "position": "RB",
         "value": 30.0},
    ]
    cuts = fmod._cut_candidates(rows, protected_ids={"keep"})
    assert "keep" not in {c["id"] for c in cuts}
    assert {c["id"] for c in cuts} == {"c2", "c3"}


def _lineup_ctx_rows():
    ctx = {"season": 2026, "current_season": 2026, "current_week": 7,
           "roster_positions": ["QB", "RB", "WR", "TE", "FLEX", "BN"],
           "players_index": {
               "qb1": {"full_name": "QB One", "position": "QB",
                       "team": "BUF"},
               "wr1": {"full_name": "WR One", "position": "WR",
                       "team": "BUF"}},
           "players_map": {}, "players": {"wr1": {"injury_status": "OUT"}}}
    roster = {"roster_id": 1, "starters": ["qb1", "0", "wr1"],
              "players": ["qb1", "wr1"]}
    rows = [
        {"id": "qb1", "name": "QB One", "position": "QB", "team": "BUF",
         "injury": "", "value": 600},
        {"id": "wr1", "name": "WR One", "position": "WR", "team": "BUF",
         "injury": "OUT", "value": 400},
    ]
    return ctx, roster, rows


def test_lineup_issue_surfaces_in_top_moves_and_dedupes(monkeypatch):
    monkeypatch.setattr(
        "utils.data_cache.load_week_schedule", lambda *a, **k: [])
    ctx, roster, rows = _lineup_ctx_rows()
    issues = fmod._lineup_issues(ctx, roster, rows, 7)
    assert [i["kind"] for i in issues] == ["empty", "injury"]
    assert issues[0]["position"] == "RB"

    urgent = [
        {"position": "WR", "player": "WR One", "reason": "injury",
         "detail": "WR One is OUT"},
        {"position": "RB", "player": "Bench RB", "reason": "injury",
         "detail": "Bench RB is IR"},
    ]
    merged = fmod._merge_lineup_issues(urgent, issues)
    # The hurt starter appears once (the engine's entry), the bench
    # IR entry (no engine counterpart) survives.
    assert [m.get("player") for m in merged].count("WR One") == 1
    assert merged[-1]["player"] == "Bench RB"

    moves = fmod._build_top_moves(
        trade_targets=[], drop_add_pairs=[], qb={}, injury_rows=[],
        roster={}, ctx={}, grades=[], holes=[], qb_needy_count=0,
        lineup_issues=issues)
    assert moves[0]["type"] == "Lineup"
    assert "empty" in moves[0]["line"].lower()

    board = fmod._build_decision_moves(
        trade_targets=[], potential_targets=[], drop_add_pairs=[],
        waiver_targets=[], cut_candidates=[], injury_rows=[],
        roster={"starters": []}, roster_rows=[], ctx={}, grades=[],
        holes=[], lineup_issues=issues)
    assert [m["kind"] for m in board] == ["lineup"]


def test_streaming_target_only_at_a_kdef_hole(monkeypatch):
    monkeypatch.setattr(
        "utils.waivers.streaming_targets",
        lambda *a, **k: {
            "defense": [], "kicker": [
                {"player_id": "k1", "name": "Kick One", "position": "K",
                 "team": "BUF", "matchup": "vs MIA", "stream_score": 7.5}],
            "in_season": True, "uses_def": False, "uses_k": True})
    ctx = {"season": 2026, "current_season": 2026, "current_week": 7,
           "roster_positions": ["QB", "RB", "WR", "TE", "K", "BN"],
           "players_index": {}}
    out = fmod._streaming_waiver_targets(
        ctx, {"roster_id": 1, "players": ["qb1"]}, [])
    assert len(out) == 1
    assert out[0]["position"] == "K"
    assert out[0]["no_drop_pair"] is True
    # With a kicker rostered there is no hole and no target.
    ctx["players_index"] = {
        "k9": {"full_name": "My K", "position": "K", "team": "DAL"}}
    out = fmod._streaming_waiver_targets(
        ctx, {"roster_id": 1, "players": ["k9"]}, [])
    assert out == []


def test_cache_key_changes_when_waiver_pool_changes():
    def _ctx(pool_value):
        return {
            "league_id": "L1", "current_week": 7, "current_season": 2026,
            "rosters": [
                {"roster_id": 1, "players": ["p1", "p2"]},
                {"roster_id": 2, "players": ["p3", "p4"]},
            ],
            "roster_positions": ["QB", "RB", "WR", "TE", "FLEX"],
            "roster_map": {},
            "standings_map": {1: {"record": "5-2", "PF": 900.0,
                                  "PA": 800.0}},
            "players_index": {
                "p1": {"full_name": "Alpha QB", "position": "QB",
                       "team": "KC"},
                "p2": {"full_name": "Beta RB", "position": "RB",
                       "team": "BUF"},
                "p3": {"full_name": "Gamma WR", "position": "WR",
                       "team": "MIA"},
                "p4": {"full_name": "Delta TE", "position": "TE",
                       "team": "BAL"},
            },
            "players_map": {}, "players": {},
            "model_value_table": [
                {"id": "p1", "value": 500.0, "position": "QB"},
                {"id": "p2", "value": 400.0, "position": "RB"},
                {"id": "p3", "value": 300.0, "position": "WR"},
                {"id": "p4", "value": 200.0, "position": "TE"},
                {"id": "w1", "value": pool_value, "position": "WR"},
            ],
        }

    key_a, _ = fmod._front_office_probe(_ctx(300.0), "1")
    key_b, _ = fmod._front_office_probe(_ctx(900.0), "1")
    assert key_a and key_b
    # Roster, record, grades and the viewer's top values are identical;
    # only the top of the waiver pool moved. The old fingerprint could
    # not tell these apart and served the stale cached report.
    assert key_a != key_b
