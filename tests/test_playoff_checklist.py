"""Tests for the playoff-window roster checklist (utils.playoff_checklist)
and the Waivers kicker settle-it ranking in the shared streaming ranker.

The checklist logic is pure over per-week projection maps; the maps here
are hand-built Sleeper-shaped point values, the same shape
weekly_projection_points returns for a league's scoring settings.
"""
import pytest

from utils.playoff_checklist import (
    decoration_cuts, def_pair_check, playoff_window, summed_window_points)

WEEKS = [15, 16, 17]


# ── Window ────────────────────────────────────────────────────────────────

def test_window_run_up_and_span():
    win = playoff_window(13, 15)
    assert win["active"] is True
    assert win["weeks"] == [15, 16, 17]
    assert win["weeks_left"] == [15, 16, 17]


def test_window_inactive_before_run_up_and_after():
    assert playoff_window(12, 15)["active"] is False
    assert playoff_window(18, 15)["active"] is False
    assert playoff_window(4, 15)["active"] is False


def test_window_weeks_left_shrinks():
    win = playoff_window(16, 15)
    assert win["active"] is True
    assert win["weeks_left"] == [16, 17]


def test_window_defaults_to_week_15_start():
    win = playoff_window(14, None)
    assert win["playoff_week_start"] == 15
    assert win["active"] is True


def test_window_uses_league_playoff_start():
    win = playoff_window(13, 14)
    assert win["weeks"] == [14, 15, 16]
    assert win["active"] is True


# ── D/ST pair check ───────────────────────────────────────────────────────

def _pool_pts(roster_pts, cand_pts, filler=6.0):
    """Weekly maps with enough filler defenses that bottom-third is real."""
    out = {}
    for w in WEEKS:
        m = {}
        for i in range(9):
            m[f"F{i}"] = filler + (i % 3)
        m.update(roster_pts.get(w, {}))
        m.update(cand_pts.get(w, {}))
        out[w] = m
    return out


def test_single_def_weak_week_names_covering_partner():
    weekly = _pool_pts(
        {15: {"NO": 9.0}, 16: {"NO": 2.0}, 17: {"NO": 8.0}},
        {15: {"WAS": 5.0}, 16: {"WAS": 9.5}, 17: {"WAS": 5.5}},
    )
    finding = def_pair_check(["NO"], ["WAS"], weekly, WEEKS)
    assert finding is not None
    assert finding["kind"] == "def_pair"
    assert finding["weak_week"] == 16
    assert finding["add_pid"] == "WAS"
    assert finding["add_week_pts"] == 9.5


def test_single_def_no_weak_week_no_finding():
    weekly = _pool_pts(
        {15: {"NO": 9.0}, 16: {"NO": 8.0}, 17: {"NO": 8.5}},
        {15: {"WAS": 5.0}, 16: {"WAS": 5.0}, 17: {"WAS": 5.0}},
    )
    assert def_pair_check(["NO"], ["WAS"], weekly, WEEKS) is None


def test_single_def_bye_week_is_a_hole():
    weekly = _pool_pts(
        {15: {"NO": 9.0}, 16: {"NO": None}, 17: {"NO": 8.0}},
        {15: {"WAS": 5.0}, 16: {"WAS": 7.0}, 17: {"WAS": 5.0}},
    )
    finding = def_pair_check(["NO"], ["WAS"], weekly, WEEKS)
    assert finding is not None
    assert finding["weak_week"] == 16
    assert finding["add_pid"] == "WAS"


def test_two_defs_shared_weak_week_flags_redundancy():
    weekly = _pool_pts(
        {15: {"NO": 9.0, "DEN": 8.0}, 16: {"NO": 2.0, "DEN": 3.0},
         17: {"NO": 8.0, "DEN": 9.0}},
        {15: {"WAS": 5.0}, 16: {"WAS": 9.5}, 17: {"WAS": 5.0}},
    )
    finding = def_pair_check(["NO", "DEN"], ["WAS"], weekly, WEEKS)
    assert finding is not None
    assert finding["kind"] == "def_pair_redundant"
    assert finding["weak_week"] == 16
    assert finding["add_pid"] == "WAS"
    # DEN sums higher over the window, so NO is the redundant body.
    assert finding["drop_pid"] == "NO"


def test_two_defs_covering_each_other_no_finding():
    weekly = _pool_pts(
        {15: {"NO": 9.0, "DEN": 3.0}, 16: {"NO": 2.0, "DEN": 9.0},
         17: {"NO": 8.0, "DEN": 8.0}},
        {15: {"WAS": 5.0}, 16: {"WAS": 5.0}, 17: {"WAS": 5.0}},
    )
    assert def_pair_check(["NO", "DEN"], ["WAS"], weekly, WEEKS) is None


def test_pair_check_no_data_no_verdict():
    weekly = {w: {"NO": None, "WAS": None} for w in WEEKS}
    assert def_pair_check(["NO"], ["WAS"], weekly, WEEKS) is None
    assert def_pair_check([], ["WAS"], weekly, WEEKS) is None
    assert def_pair_check(["NO"], [], weekly, WEEKS) is None


def test_partner_must_improve_the_weak_week():
    weekly = _pool_pts(
        {15: {"NO": 9.0}, 16: {"NO": 2.0}, 17: {"NO": 8.0}},
        {15: {"WAS": 5.0}, 16: {"WAS": 1.0}, 17: {"WAS": 5.0}},
    )
    assert def_pair_check(["NO"], ["WAS"], weekly, WEEKS) is None


# ── Summed window points (kicker settle-it math) ─────────────────────────

def test_summed_window_points():
    weekly = {15: {"k1": 8.0, "k2": None}, 16: {"k1": 9.0, "k2": 7.0},
              17: {"k1": 7.5, "k2": 7.0}}
    out = summed_window_points(weekly, ["k1", "k2", "k3"], WEEKS)
    assert out["k1"] == 24.5
    assert out["k2"] == 14.0  # bye week contributes nothing
    assert out["k3"] is None  # no data anywhere -> no number


# ── Decoration cuts ───────────────────────────────────────────────────────

RPOS_1QB = ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "K", "DEF", "BN"]
PURPOSE = "the freed spot is for NO D/ST, the pair add covering Week 16"


def _cuts(**over):
    base = dict(
        roster_pids=["qb1", "qb2", "k1", "k2", "te1", "te2", "rb1"],
        positions={"qb1": "QB", "qb2": "QB", "k1": "K", "k2": "K",
                   "te1": "TE", "te2": "TE", "rb1": "RB"},
        roster_positions=list(RPOS_1QB),
        values={"qb1": 90.0, "qb2": 40.0, "te1": 95.0, "te2": 30.0},
        forward_pts={"k1": 24.0, "k2": 18.0},
        injury_status={"qb1": ""},
        elite_te_pids={"te1"},
        purpose=PURPOSE,
    )
    base.update(over)
    return decoration_cuts(**base)


def test_all_three_decorations_flagged_with_purpose():
    kinds = {c["kind"]: c for c in _cuts()}
    assert kinds["cut_second_kicker"]["drop_pid"] == "k2"
    assert kinds["cut_backup_qb"]["drop_pid"] == "qb2"
    assert kinds["cut_backup_qb"]["keep_pids"] == ["qb1"]
    assert kinds["cut_second_te"]["drop_pid"] == "te2"
    for c in kinds.values():
        assert c["purpose"] == PURPOSE


def test_no_purpose_no_cuts():
    assert _cuts(purpose="") == []


def test_superflex_backup_qb_is_not_decoration():
    rpos = ["QB", "RB", "WR", "TE", "SUPER_FLEX", "K", "DEF", "BN"]
    kinds = {c["kind"] for c in _cuts(roster_positions=rpos)}
    assert "cut_backup_qb" not in kinds


def test_two_qb_league_backup_is_not_decoration():
    rpos = ["QB", "QB", "RB", "WR", "TE", "K", "DEF", "BN"]
    kinds = {c["kind"] for c in _cuts(roster_positions=rpos)}
    assert "cut_backup_qb" not in kinds


def test_hurt_starter_makes_backup_real_coverage():
    kinds = {c["kind"] for c in _cuts(injury_status={"qb1": "IR"})}
    assert "cut_backup_qb" not in kinds


# ── Dynasty + bye coverage guards (Kaedon, 2026-12-11) ─────────────────
# The screenshot case: Week 14, elite TE on bye that week, and a dynasty
# league whose QB3 was flagged as a redraft-style cut.

COVERAGE = [14, 15, 16, 17]


def test_dynasty_suppresses_qb_and_te_cuts_but_not_kicker():
    kinds = {c["kind"] for c in _cuts(is_dynasty=True)}
    assert "cut_backup_qb" not in kinds
    assert "cut_second_te" not in kinds
    assert "cut_second_kicker" in kinds


def test_elite_te_bye_in_coverage_week_suppresses_te_cut():
    kinds = {c["kind"] for c in _cuts(
        bye_weeks={"te1": 14}, coverage_weeks=COVERAGE)}
    assert "cut_second_te" not in kinds
    # The QB starter covers every week, so his cut still fires.
    assert "cut_backup_qb" in kinds


def test_starter_qb_bye_in_coverage_week_suppresses_qb_cut():
    kinds = {c["kind"] for c in _cuts(
        bye_weeks={"qb1": 14}, coverage_weeks=COVERAGE)}
    assert "cut_backup_qb" not in kinds


def test_bye_before_coverage_window_does_not_suppress():
    kinds = {c["kind"] for c in _cuts(
        bye_weeks={"te1": 9, "qb1": 9}, coverage_weeks=COVERAGE)}
    assert "cut_second_te" in kinds
    assert "cut_backup_qb" in kinds


def test_bye_signature_in_projections_suppresses_te_cut():
    weekly = {14: {"te1": None, "te2": 6.0},
              15: {"te1": 12.0, "te2": 6.0},
              16: {"te1": 12.0, "te2": 6.0},
              17: {"te1": 12.0, "te2": 6.0}}
    kinds = {c["kind"] for c in _cuts(
        weekly_pts=weekly, coverage_weeks=COVERAGE)}
    assert "cut_second_te" not in kinds


def test_no_projection_anywhere_is_no_data_not_a_bye():
    weekly = {w: {"te1": None, "te2": None} for w in COVERAGE}
    kinds = {c["kind"] for c in _cuts(
        weekly_pts=weekly, coverage_weeks=COVERAGE)}
    assert "cut_second_te" in kinds


def test_elite_te_serious_injury_suppresses_te_cut():
    kinds = {c["kind"] for c in _cuts(injury_status={"te1": "IR"})}
    assert "cut_second_te" not in kinds


def test_second_te_without_elite_not_flagged():
    kinds = {c["kind"] for c in _cuts(elite_te_pids=set())}
    assert "cut_second_te" not in kinds


def test_single_kicker_not_flagged():
    kinds = {c["kind"] for c in _cuts(
        roster_pids=["qb1", "k1", "te1"],
        positions={"qb1": "QB", "k1": "K", "te1": "TE"})}
    assert kinds == set()


# ── Streaming ranker: playoff kicker settle-it ────────────────────────────

SCHEDULE = [
    {"home": "KC", "away": "BUF", "gameDate": "20261210"},
    {"home": "MIA", "away": "NE", "gameDate": "20261210"},
]
IMPLIED = {"KC": 28.0, "BUF": 24.0, "MIA": 17.0, "NE": 19.0}
PLAYERS = {
    "k_kc": {"pos": "K", "team": "KC", "name": "KC Kicker"},
    "k_buf": {"pos": "K", "team": "BUF", "name": "BUF Kicker"},
    "k_mia": {"pos": "K", "team": "MIA", "name": "MIA Kicker"},
}
K_PROJ = {  # per-week Sleeper projections: MIA's kicker owns the window
    15: {"k_kc": 5.0, "k_buf": 6.0, "k_mia": 7.0},
    16: {"k_kc": 5.0, "k_buf": 6.0, "k_mia": 9.0},
    17: {"k_kc": 5.0, "k_buf": 6.0, "k_mia": 8.0},
}


@pytest.fixture
def settle_env(monkeypatch):
    import utils.data_cache as dc
    import utils.projections as proj
    import utils.start_sit as ss
    monkeypatch.setattr(dc, "load_week_sched",
                        lambda season, week: list(SCHEDULE))
    monkeypatch.setattr(dc, "load_week_projection",
                        lambda season, week: dict(K_PROJ.get(week, {})))
    monkeypatch.setattr(proj, "weekly_projection_points",
                        lambda wm, pid, raw, pos="": (wm or {}).get(pid))
    monkeypatch.setattr(ss, "build_week_conditions",
                        lambda season, week, games: {
                            t: {"implied_total": v}
                            for t, v in IMPLIED.items()})


def _stream_ctx(**over):
    ctx = {
        "current_week": 14,
        "roster_positions": ["QB", "RB", "WR", "TE", "K", "DEF", "BN"],
        "rosters": [{"roster_id": 1, "players": []}],
        "players_index": dict(PLAYERS),
        "league": {"settings": {"playoff_week_start": 15}},
        "raw_scoring_settings": {},
    }
    ctx.update(over)
    return ctx


def test_kicker_settle_it_ranks_by_summed_playoff_projection(settle_env):
    from utils.streaming_targets import streaming_targets
    res = streaming_targets(_stream_ctx(), 2026)
    got = [r["player_id"] for r in res["kicker"]]
    # Implied totals alone would rank KC first; the summed Weeks 15-17
    # projection ranks MIA's kicker first and labels him the settle pick.
    assert got == ["k_mia", "k_buf", "k_kc"]
    top = res["kicker"][0]
    assert top["settle_pick"] is True
    assert top["playoff_proj_total"] == 24.0
    assert top["playoff_weeks"] == [15, 16, 17]
    assert res["kicker"][1]["playoff_proj_total"] == 18.0


def test_kicker_settle_it_only_counts_remaining_weeks(settle_env):
    from utils.streaming_targets import streaming_targets
    res = streaming_targets(_stream_ctx(current_week=16), 2026)
    top = res["kicker"][0]
    assert top["player_id"] == "k_mia"
    assert top["playoff_weeks"] == [16, 17]
    assert top["playoff_proj_total"] == 17.0


def test_kicker_outside_window_keeps_implied_order(settle_env):
    from utils.streaming_targets import streaming_targets
    res = streaming_targets(_stream_ctx(current_week=10), 2026)
    got = [r["player_id"] for r in res["kicker"]]
    assert got == ["k_kc", "k_buf", "k_mia"]
    assert all("playoff_proj_total" not in r for r in res["kicker"])
