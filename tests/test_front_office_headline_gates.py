"""Headline gates for the Front Office Report (audit 2026-12-11).

A priced deal may render as a Trade targets card while still being a
bad headline: Long shot acceptance, a 'fix' at a position that is
already a strength, a QB deal into a covered QB room, a headline get
who cannot play, or a package the partner cannot survive. These tests
pin the eligibility gates both board builders apply, the strength
floor on 'fixes your room' language, the partner-viability pass in
_trade_targets, the alt-deal keeper lock, the deadline gate, and the
urgency floor.

Uses the same stub harness as tests/test_front_office_decisions_board.py.
"""
import sys
import types

import pytest

_INSTALLED_STUBS = []


def _stub(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    if name not in sys.modules:
        sys.modules[name] = m
        _INSTALLED_STUBS.append(name)


class _E(Exception):
    pass


_stub("dashboard_services.ai.client", AIRateLimitError=_E, AIUnavailableError=_E)
_stub(
    "dashboard_services.ai.context_builders",
    _ctx_is_sf=lambda *a: False,
    _record_pf_pa_for_roster=lambda *a: ("", 0.0, 0.0),
    build_model_value_lookup=lambda *a, **k: {},
    build_team_gm_context=lambda *a: {},
    build_trade_suggestions_context=lambda *a: {},
    ctx_scoring_type=lambda *a: "ppr",
)
_stub(
    "dashboard_services.ai.prompts",
    build_front_office_prompt_payload=lambda *a: {},
    generate_front_office_report_result=lambda *a: {},
    normalize_trade_scoring_type=lambda x: x,
)
_stub(
    "dashboard_services.ai.renderer",
    _ai_error_notice=lambda r="": "",
    _ctx_with_playoff_odds=lambda x, **k: x,
    _emit_ai_html=lambda x: x,
    ai_available=lambda: False,
)
_stub("dashboard_services.providers.espn_api", safe_float=lambda x, d=0.0: d)
_stub("utils.roster_strength", STARTER_THRESHOLD={"QB": 500, "RB": 350, "WR": 350, "TE": 200})

import dashboard_services.ai.front_office_report as fmod

for _stub_name in _INSTALLED_STUBS:
    sys.modules.pop(_stub_name, None)


@pytest.fixture(autouse=True)
def _real_safe_float(monkeypatch):
    monkeypatch.setattr(
        fmod, "safe_float", lambda x, default=0.0: default if x is None else float(x)
    )
    monkeypatch.setattr(
        fmod, "STARTER_THRESHOLD",
        {"QB": 500, "RB": 350, "WR": 350, "TE": 200},
    )


def _deal(name, pos, *, label="Possible", rate=50, fairness=0.9,
          injury="", vetoed=False, value=800):
    t = {
        "gets": [{"id": f"g-{name}", "name": name, "position": pos,
                  "value": value, "injury": injury}],
        "gives": [{"id": "give1", "name": "Give One", "position": "WR",
                   "value": 700}],
        "partner": "Partner A",
        "fairness": fairness,
        "fairness_label": "Fair deal, within 10%",
        "acceptance_rate": rate,
        "acceptance_label": label,
        "why_they_say_yes": "Fills their WR need.",
        "depth_checked": True, "depth_warnings": [],
        "analyzer_url": "/trade?x=1",
    }
    if vetoed:
        t["partner_vetoed"] = True
    return t


_GRADES_BOTTOM = [
    {"pos": "QB", "grade": "A", "rank": 2, "of": 10},
    {"pos": "RB", "grade": "D", "rank": 9, "of": 10},
    {"pos": "WR", "grade": "B", "rank": 4, "of": 10},
    {"pos": "TE", "grade": "C", "rank": 6, "of": 10},
]

_GRADES_TOP = [
    {"pos": "QB", "grade": "A", "rank": 3, "of": 10},
    {"pos": "RB", "grade": "A", "rank": 1, "of": 10},
    {"pos": "WR", "grade": "A", "rank": 2, "of": 10},
    {"pos": "TE", "grade": "A", "rank": 2, "of": 10},
]


def _board(trade_targets, **over):
    kw = dict(
        trade_targets=trade_targets, potential_targets=[],
        drop_add_pairs=[], waiver_targets=[], cut_candidates=[],
        injury_rows=[], roster={}, roster_rows=[], ctx={},
        grades=_GRADES_BOTTOM, holes=[],
    )
    kw.update(over)
    return fmod._build_decision_moves(**kw)


def _top(trade_targets, **over):
    kw = dict(
        trade_targets=trade_targets, drop_add_pairs=[], qb={},
        injury_rows=[], roster={}, ctx={}, grades=_GRADES_BOTTOM,
        holes=[], qb_needy_count=0,
    )
    kw.update(over)
    return fmod._build_top_moves(**kw)


# ── Acceptance floor ────────────────────────────────────────────────────

def test_decision_board_demotes_long_shot_for_next_eligible():
    long_shot = _deal("Long RB", "RB", label="Long shot", rate=20)
    eligible = _deal("Real RB", "RB", label="Possible", rate=55)
    moves = _board([long_shot, eligible])
    trade = [m for m in moves if m["kind"] == "trade"]
    assert len(trade) == 1
    assert trade[0]["target_index"] == 1
    assert "Real RB" in trade[0]["line"]


def test_decision_board_long_shot_cannot_be_plan_b():
    eligible = _deal("Real RB", "RB", label="Likely to accept", rate=70)
    long_shot = _deal("Long RB", "RB", label="Long shot", rate=10)
    moves = _board([eligible, long_shot])
    trade = [m for m in moves if m["kind"] == "trade"][0]
    assert trade["target_index"] == 0
    assert trade["plan_b_index"] is None


def test_decision_board_only_long_shot_falls_back_to_potential():
    long_shot = _deal("Long RB", "RB", label="Long shot", rate=20)
    pot = [{"name": "Pot RB", "position": "RB", "partner": "Team B",
            "gap_pct": 80, "attainability": "Realistic", "age": 24}]
    moves = _board([long_shot], potential_targets=pot)
    kinds = [m["kind"] for m in moves]
    assert "trade" not in kinds
    assert "potential" in kinds


def test_top_moves_long_shot_at_worst_room_does_not_headline():
    long_shot = _deal("Long RB", "RB", label="Long shot", rate=20)
    eligible = _deal("Real WR", "WR", label="Likely to accept", rate=70)
    moves = _top([long_shot, eligible])
    trades = [m for m in moves if m["type"] == "Trade"]
    assert trades[0]["line"] == "Trade for Real WR (WR)"


def test_top_moves_reach_potential_cannot_outrank_priced_eligible():
    priced = _deal("Real WR", "WR", label="Possible", rate=50, fairness=0.9)
    pot = [{"name": "Reach RB", "position": "RB", "partner": "Team B",
            "gap_pct": 95, "attainability": "Reach", "age": 24}]
    moves = _top([priced], potential_targets=pot)
    assert moves[0]["line"] == "Trade for Real WR (WR)"


# ── Strength floor ──────────────────────────────────────────────────────

def test_rank_three_room_gets_no_fix_language():
    deal = _deal("Their QB", "QB", label="Possible", rate=55)
    top = _top([deal], grades=_GRADES_TOP)
    trade = [m for m in top if m["type"] == "Trade"][0]
    assert "Fixes your" not in trade["why"]
    board = _board([deal], grades=_GRADES_TOP)
    btrade = [m for m in board if m["kind"] == "trade"][0]
    assert "Fixes your" not in btrade["why"]


def test_bottom_half_room_keeps_fix_language():
    deal = _deal("Real RB", "RB", label="Possible", rate=55)
    top = _top([deal], grades=_GRADES_BOTTOM)
    trade = [m for m in top if m["type"] == "Trade"][0]
    assert "Fixes your RB room, ranked 9 of 10." in trade["why"]


def test_hole_position_keeps_fix_language_above_bottom_half():
    deal = _deal("Their QB", "QB", label="Possible", rate=55)
    top = _top([deal], grades=_GRADES_TOP, holes=["QB"])
    trade = [m for m in top if m["type"] == "Trade"][0]
    assert "Fixes your QB room, ranked 3 of 10." in trade["why"]


# ── QB coverage gate ────────────────────────────────────────────────────

_COVERED_QB = {"covered": True, "add_allowed": False, "is_sf": False,
               "total": 2, "healthy": 2, "questionable": 0,
               "starter_questionable_name": "", "excess": []}


def test_covered_qb_trade_suppressed_for_next_eligible():
    qb_deal = _deal("Their QB", "QB", label="Likely to accept", rate=70)
    rb_deal = _deal("Real RB", "RB", label="Possible", rate=50)
    board = _board([qb_deal, rb_deal], qb=_COVERED_QB)
    trade = [m for m in board if m["kind"] == "trade"][0]
    assert trade["target_index"] == 1
    top = _top([qb_deal, rb_deal], qb=_COVERED_QB)
    trades = [m for m in top if m["type"] == "Trade"]
    assert trades[0]["line"] == "Trade for Real RB (RB)"


def test_qb_hole_overrides_coverage_gate():
    qb_deal = _deal("Their QB", "QB", label="Possible", rate=55)
    board = _board([qb_deal], qb=_COVERED_QB, holes=["QB"])
    assert [m["kind"] for m in board] == ["trade"]


# ── Partner veto + injury gates (builder level) ─────────────────────────

def test_partner_vetoed_deal_not_headlined():
    vetoed = _deal("Veto RB", "RB", label="Likely to accept", rate=70,
                   vetoed=True)
    clean = _deal("Real RB", "RB", label="Possible", rate=50)
    board = _board([vetoed, clean])
    trade = [m for m in board if m["kind"] == "trade"][0]
    assert trade["target_index"] == 1


def test_ir_headline_get_not_headlined():
    hurt = _deal("Hurt RB", "RB", label="Likely to accept", rate=70,
                 injury="IR")
    clean = _deal("Real RB", "RB", label="Possible", rate=50)
    board = _board([hurt, clean])
    trade = [m for m in board if m["kind"] == "trade"][0]
    assert trade["target_index"] == 1


def test_questionable_headline_get_not_headlined():
    q = _deal("Q RB", "RB", label="Likely to accept", rate=70,
              injury="QUESTIONABLE")
    clean = _deal("Real RB", "RB", label="Possible", rate=50)
    top = _top([q, clean])
    trades = [m for m in top if m["type"] == "Trade"]
    assert trades[0]["line"] == "Trade for Real RB (RB)"


# ── Urgency floor ───────────────────────────────────────────────────────

def test_urgency_does_not_promote_long_shot():
    normal = _deal("Normal WR", "WR", label="Possible", rate=50)
    long_shot = _deal("Long RB", "RB", label="Long shot", rate=15)
    trades = [normal, long_shot]
    fmod._apply_urgency(trades, [], [{"position": "RB", "detail": "RB1 is OUT"}])
    assert trades[0]["gets"][0]["name"] == "Normal WR"
    assert long_shot.get("urgent") is True  # flagged, just not promoted


def test_urgency_still_promotes_eligible_deal():
    normal = _deal("Normal WR", "WR", label="Possible", rate=50)
    urgent = _deal("Real RB", "RB", label="Possible", rate=55)
    trades = [normal, urgent]
    fmod._apply_urgency(trades, [], [{"position": "RB", "detail": "RB1 is OUT"}])
    assert trades[0]["gets"][0]["name"] == "Real RB"


# ── Deadline gate ───────────────────────────────────────────────────────

def test_trade_deadline_passed_distinguishes_no_deadline():
    passed = {"current_week": 12, "league_settings": {"trade_deadline": 10}}
    open_ = {"current_week": 9, "league_settings": {"trade_deadline": 10}}
    none_set = {"current_week": 12, "league_settings": {}}
    assert fmod._trade_deadline_passed(passed) is True
    assert fmod._trade_deadline_passed(open_) is False
    assert fmod._trade_deadline_passed(none_set) is False


def test_deadline_passed_suppresses_all_trade_moves():
    deal = _deal("Real RB", "RB", label="Likely to accept", rate=70)
    pot = [{"name": "Pot RB", "position": "RB", "partner": "Team B",
            "gap_pct": 80, "attainability": "Realistic", "age": 24}]
    board = _board([deal], potential_targets=pot, trade_deadline_passed=True)
    assert [m for m in board if m["kind"] in ("trade", "potential")] == []
    top = _top([deal], potential_targets=pot, trade_deadline_passed=True)
    assert [m for m in top if m["type"] == "Trade"] == []


def test_deadline_passed_render_replaces_trade_section():
    data = {
        "team_name": "Team", "week": 12, "record": "6-6",
        "playoff_pct": None, "grades": [], "roster_rows": [],
        "injury_rows": [], "trade_targets": [_deal("Real RB", "RB")],
        "potential_trade_targets": [], "waiver_targets": [],
        "cut_candidates": [], "drop_add_pairs": [], "top_moves": [],
        "decision_moves": [], "trade_deadline_passed": True,
        "trade_deadline": None, "last_week": {}, "this_week": {},
        "opponent_injuries": {}, "playoff_path": None,
        "urgent_needs": [], "lineup_issues": [], "qb_note": None,
        "weakest_positions": [], "season": "2026",
    }
    out = fmod.render_front_office_report_html(data, {})
    assert "trade deadline has passed" in out
    assert "Real RB" not in out


# ── _trade_targets: motive line, alt lock, alt why ──────────────────────

def _suggestions_ctx(monkeypatch, partners):
    monkeypatch.setattr(
        fmod, "build_trade_suggestions_context",
        lambda ctx, rid: {"top_partners": partners},
    )
    # Whichever FO harness imported fmod first binds its renderer stub;
    # test_front_office_decisions_board's _ctx_with_playoff_odds takes
    # no kwargs, so _trade_targets' block=False call raises and the
    # whole function returns [] under that harness. Pin the real
    # signature here so these tests do not depend on import order.
    monkeypatch.setattr(
        fmod, "_ctx_with_playoff_odds", lambda x, **k: x,
    )
    return {
        "platform": "sleeper", "season": "2026", "league_id": "L1",
        "rosters": [{"roster_id": "1", "players": []},
                    {"roster_id": "2", "players": []}],
        "roster_map": {"2": "Partner A"},
        "roster_positions": ["QB", "RB", "WR", "TE", "BN"],
    }


def _partner(**over):
    p = {
        "roster_id": "2", "team_name": "Partner A",
        "suggestion_score": 90,
        "targets_they_have": [
            {"id": "t1", "name": "Their RB", "position": "RB", "value": 800}],
        "targets_viewer_sends": [
            {"id": "v1", "name": "My WR", "position": "WR", "value": 700}],
        "partner_needs": [],
        "value_you_get": 800, "value_you_give": 700,
        "fairness": 0.88, "acceptance_rate": 50,
    }
    p.update(over)
    return p


def test_why_they_say_yes_invents_no_motive(monkeypatch):
    ctx = _suggestions_ctx(monkeypatch, [_partner()])
    out = fmod._trade_targets(ctx, "1", "ppr")
    assert len(out) == 1
    assert out[0]["why_they_say_yes"] == "No clear need match on their side."


def test_alt_deal_keeper_locked_is_dropped(monkeypatch):
    locked = types.ModuleType("utils.league_rules")
    locked.keeper_locked_ids = lambda ctx, *a, **k: frozenset({"lock1"})
    monkeypatch.setitem(sys.modules, "utils.league_rules", locked)
    alt = {
        "gets": [{"id": "lock1", "name": "Locked RB", "position": "RB",
                  "value": 900}],
        "gives": [{"id": "v2", "name": "My RB", "position": "RB",
                   "value": 850}],
        "fairness": 0.9, "acceptance_rate": 60,
    }
    ctx = _suggestions_ctx(monkeypatch, [_partner(alt_deal=alt)])
    out = fmod._trade_targets(ctx, "1", "ppr")
    assert len(out) == 1
    assert out[0]["gets"][0]["name"] == "Their RB"


def test_alt_deal_why_comes_from_alt_gives(monkeypatch):
    alt = {
        "gets": [{"id": "t2", "name": "Their TE", "position": "TE",
                  "value": 600}],
        "gives": [{"id": "v2", "name": "My RB", "position": "RB",
                   "value": 550}],
        "fairness": 0.92, "acceptance_rate": 60,
    }
    partner = _partner(partner_needs=["RB"], alt_deal=alt)
    ctx = _suggestions_ctx(monkeypatch, [partner])
    out = fmod._trade_targets(ctx, "1", "ppr")
    assert len(out) == 2
    assert out[1]["why_they_say_yes"] == "Fills their RB need."
    # The main deal's gives are a WR, which is not a partner need, and
    # the viewer gains value: no motive is invented for it either.
    assert out[0]["why_they_say_yes"] == "No clear need match on their side."


# ── Dec 11 examples, verbatim (audit follow-up 2026-12-28) ─────────────
# The two headline failures on record: the Nico-for-Allen Long shot
# that headlined the Blackedraw report, and a kicker bye headlining
# a board over real moves.

def _allen_long_shot():
    """The Dec 11 screenshot deal: offer Nico Collins (467.9) for
    Josh Allen (529.7), partner Trustfund QBs, labeled Long shot,
    pitched as fixing a QB room ranked 3 of 10."""
    t = _deal("Josh Allen", "QB", label="Long shot", rate=15, value=529.7)
    t["gets"] = [{"id": "g-allen", "name": "Josh Allen", "position": "QB",
                  "value": 529.7, "injury": ""}]
    t["gives"] = [{"id": "give-nico", "name": "Nico Collins",
                   "position": "WR", "value": 467.9}]
    t["partner"] = "Trustfund QBs"
    return t


def test_dec11_allen_long_shot_never_headlines_top_moves():
    eligible = _deal("Real RB", "RB", label="Possible", rate=55)
    moves = _top([_allen_long_shot(), eligible], grades=_GRADES_TOP)
    trades = [m for m in moves if m["type"] == "Trade"]
    assert trades, "the eligible deal should still headline"
    assert "Josh Allen" not in trades[0]["line"]
    assert "Real RB" in trades[0]["line"]


def test_dec11_allen_long_shot_alone_produces_no_headline():
    moves = _top([_allen_long_shot()], grades=_GRADES_TOP)
    assert not [m for m in moves if m["type"] == "Trade"]
    board = _board([_allen_long_shot()], grades=_GRADES_TOP)
    assert not [m for m in board if m["kind"] in ("trade", "potential")]


def test_dec11_allen_long_shot_not_on_decision_board():
    eligible = _deal("Real RB", "RB", label="Likely to accept", rate=70)
    board = _board([_allen_long_shot(), eligible], grades=_GRADES_TOP)
    trade = [m for m in board if m["kind"] == "trade"]
    assert len(trade) == 1
    assert "Real RB" in trade[0]["line"]
    assert trade[0]["plan_b_index"] is None


def test_strength_room_trade_gets_no_headline_preference():
    # QB is the raw worst room at 3 of 10 (_GRADES_TOP) but a strength,
    # so a QB deal earns no preference: the first eligible deal in
    # list order headlines instead.
    wr_deal = _deal("Real WR", "WR", label="Possible", rate=55)
    qb_deal = _deal("Their QB", "QB", label="Possible", rate=55)
    moves = _top([wr_deal, qb_deal], grades=_GRADES_TOP)
    trades = [m for m in moves if m["type"] == "Trade"]
    assert trades[0]["line"] == "Trade for Real WR (WR)"


def _bye_issue(name, pos):
    return [{"kind": "bye", "position": pos, "player": name,
             "player_id": "bye1", "reason": "lineup", "severity": 2,
             "detail": f"{name} is on bye"}]


def test_kicker_bye_does_not_headline_over_real_trade():
    deal = _deal("Real WR", "WR", label="Possible", rate=55)
    moves = _top([deal], lineup_issues=_bye_issue("Ka'imi Fairbairn", "K"))
    assert moves[0]["type"] == "Trade"
    assert "Fairbairn" not in moves[0]["line"]


def test_def_bye_does_not_headline_over_real_trade():
    deal = _deal("Real WR", "WR", label="Possible", rate=55)
    moves = _top([deal], lineup_issues=_bye_issue("Denver Broncos", "DEF"))
    assert moves[0]["type"] == "Trade"


def test_skill_bye_still_outranks_plain_trade():
    # Design intent preserved: a starting WR on bye with no cover is
    # a real lineup problem and still leads a non-room-fixing trade.
    deal = _deal("Real WR", "WR", label="Possible", rate=55)
    moves = _top([deal], lineup_issues=_bye_issue("Star WR", "WR"))
    assert moves[0]["type"] == "Lineup"
