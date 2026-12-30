"""Tests for the Front Office decision board (v3, Kaedon 2026-10-23).

The modal leads with a sequenced 'Do this first' board: moves in
deadline order (IR, waiver, trade, lineup) with dependency tags,
deterministic After lines, and their evidence rendered in place. The
standalone trade / waiver / injury sections and the bottom GM alert
fold into the board; grades and roster drop to a Reference section.
Fixtures without decision_moves keep the legacy layout.

Uses the same stub harness as tests/test_front_office_rework.py.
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
    build_model_value_lookup=lambda *a: {},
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
    _ctx_with_playoff_odds=lambda x: x,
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
    # Whichever FO harness imports front_office_report first binds its
    # STARTER_THRESHOLD (test_front_office_report_render stubs it as the
    # int 0). The builder does real threshold math, so pin the dict for
    # these tests and let monkeypatch restore it afterwards.
    monkeypatch.setattr(
        fmod, "STARTER_THRESHOLD",
        {"QB": 500, "RB": 350, "WR": 350, "TE": 200},
    )


def _row(pid, name, pos, value, injury="", role=None, team="BUF"):
    if role is None:
        role = "Starter" if value >= {"QB": 500, "RB": 350, "WR": 350, "TE": 200}.get(pos, 350) else "Depth"
    return {"id": pid, "name": name, "position": pos, "team": team,
            "value": value, "injury": injury, "role": role,
            "age": 25, "pos_rank_label": "", "trend_7d": None}


def _inj(pid, name, pos, injury, body="", ret="", role="Starter", action="Hold"):
    return {"id": pid, "name": name, "position": pos, "team": "BUF", "role": role,
            "injury": injury, "body": body, "weeks_out": None,
            "return_label": ret, "action": action}


def _scenario():
    roster_rows = [
        _row("q1", "QB One", "QB", 900, "QUESTIONABLE"),
        _row("q2", "QB Two", "QB", 500),
        _row("r1", "RB One", "RB", 800),
        _row("r3", "RB Three", "RB", 400, "IR"),
        _row("r5", "Worst RB", "RB", 200),
        _row("w2", "WR Two", "WR", 700, "OUT"),
        _row("w3", "WR Three", "WR", 500),
        _row("t1", "TE One", "TE", 300, "QUESTIONABLE"),
    ]
    injury_rows = [
        _inj("r3", "RB Three", "RB", "IR", "Knee", "out ~4 wks", action="Move to IR"),
        _inj("w2", "WR Two", "WR", "OUT", "Hamstring", "out ~2 wks", action="Hold"),
        _inj("q1", "QB One", "QB", "QUESTIONABLE", "Ankle", "", action="Hold"),
        _inj("t1", "TE One", "TE", "QUESTIONABLE", "Shoulder", "", action="Hold"),
    ]
    roster = {"starters": ["q1", "r1", "w2", "t1"], "reserve": [],
              "players": [r["id"] for r in roster_rows]}
    ctx = {"roster_positions": ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "BN", "IR"]}
    grades = [
        {"pos": "QB", "grade": "B", "rank": 4, "of": 10},
        {"pos": "RB", "grade": "D", "rank": 9, "of": 10},
        {"pos": "WR", "grade": "A", "rank": 2, "of": 10},
        {"pos": "TE", "grade": "C", "rank": 6, "of": 10},
    ]
    trade_targets = [
        {
            "gets": [{"id": "g1", "name": "Their RB2", "position": "RB", "value": 1240}],
            "gives": [{"name": "QB Three", "position": "QB", "value": 720},
                      {"name": "WR Five", "position": "WR", "value": 460}],
            "partner": "Partner A", "partner_record": "4-2",
            "partner_direction": "rebuilding",
            "fairness_label": "Fair deal, within 5%",
            "acceptance_label": "Likely to accept",
            "why_they_say_yes": "He is surplus for them.",
            "depth_checked": True, "depth_warnings": [],
            "analyzer_url": "/trade?x=1",
        },
        {
            "gets": [{"id": "g2", "name": "Plan B RB", "position": "RB", "value": 860}],
            "gives": [{"name": "QB Three", "position": "QB", "value": 720}],
            "partner": "Partner A",
            "fairness_label": "Fair deal, within 10%",
            "acceptance_label": "Possible",
            "why_they_say_yes": "Depth for them.",
            "depth_checked": True, "depth_warnings": [],
            "analyzer_url": "/trade?x=2",
        },
    ]
    pairs = [{"drop": {"name": "Worst RB", "position": "RB", "value": 200},
              "add": {"name": "Add RB", "position": "RB", "value": 640}}]
    waiver_targets = [{"id": "a1", "name": "Add RB", "position": "RB", "team": "FA",
                       "value": 640, "pos_rank_label": "RB24", "injury": ""}]
    cut_candidates = [{"id": "r5", "name": "Worst RB", "position": "RB", "value": 200}]
    return dict(roster_rows=roster_rows, injury_rows=injury_rows, roster=roster,
                ctx=ctx, grades=grades, trade_targets=trade_targets,
                drop_add_pairs=pairs, waiver_targets=waiver_targets,
                cut_candidates=cut_candidates)


def _build(sc, **over):
    kw = dict(
        trade_targets=sc["trade_targets"], potential_targets=[],
        drop_add_pairs=sc["drop_add_pairs"], waiver_targets=sc["waiver_targets"],
        cut_candidates=sc["cut_candidates"], injury_rows=sc["injury_rows"],
        roster=sc["roster"], roster_rows=sc["roster_rows"], ctx=sc["ctx"],
        grades=sc["grades"], holes=[],
    )
    kw.update(over)
    return fmod._build_decision_moves(**kw)


# ── Builder: sequence, dependencies, after lines ──────────────────────────

def test_decision_moves_sequence_deps_and_after_lines():
    sc = _scenario()
    moves = _build(sc)
    assert [m["kind"] for m in moves] == ["ir", "waiver", "trade", "lineup"]
    assert [m["rank"] for m in moves] == [1, 2, 3, 4]
    assert [m["timing"] for m in moves] == [
        "Do now", "Before waivers", "This week", "Before Sunday"]
    ir, waiver, trade, lineup = moves
    assert ir["line"] == "Move RB Three to the IR slot"
    assert ir["dep"] == "Unlocks Move 2"
    assert waiver["dep"] == "Needs Move 1"
    assert "3 startable RBs, up from 2" in waiver["after"]
    assert "No drop needed with Move 1 done" in waiver["after"]
    assert "Worst RB" in waiver["after"]
    assert waiver["add"]["pos_rank_label"] == "RB24"  # enriched from waiver row
    assert trade["line"] == "Offer QB Three + WR Five for Their RB2"
    assert trade["plan_b_index"] == 1
    assert "No new hole created" in trade["after"]
    assert lineup["line"] == "Bench WR Two, start WR Three"
    assert set(lineup["detail_injury_ids"]) == {"w2", "q1", "t1"}


def test_decision_moves_without_ir_slot_waiver_names_its_drop():
    sc = _scenario()
    sc["ctx"] = {"roster_positions": ["QB", "RB", "WR", "TE", "BN"]}
    moves = _build(sc)
    assert [m["kind"] for m in moves] == ["waiver", "trade", "lineup"]
    waiver = moves[0]
    assert waiver["dep"] is None
    assert "You drop Worst RB." in waiver["after"]


def test_lineup_move_requires_a_healthy_fill_in():
    sc = _scenario()
    sc["roster_rows"] = [r for r in sc["roster_rows"] if r["id"] != "w3"]
    moves = _build(sc)
    assert "lineup" not in [m["kind"] for m in moves]


def test_questionable_starter_alone_makes_no_lineup_move():
    sc = _scenario()
    sc["injury_rows"] = [r for r in sc["injury_rows"] if r["injury"] == "QUESTIONABLE"]
    sc["roster"]["reserve"] = []
    moves = _build(sc, drop_add_pairs=[], waiver_targets=[], trade_targets=[])
    assert moves == []


def test_stash_only_waiver_target_never_becomes_a_board_move():
    # The Alec Pierce regression (2026-10-23): the only waiver target
    # was an IR stash, pairs were empty because stashes never pair, and
    # the board's fallback still made him Move 1 with a named drop.
    pierce = {"id": "ap", "name": "Alec Pierce", "position": "WR", "team": "IND",
              "value": 199.6, "pos_rank_label": "WR38", "injury": "IR",
              "age": 25, "stash_only": True,
              "claim_guidance": "IR stash only."}
    waller = {"id": "dw", "name": "Darren Waller", "position": "TE", "value": 6.7}
    moves = _build(_scenario(), trade_targets=[], drop_add_pairs=[],
                   waiver_targets=[pierce], cut_candidates=[waller],
                   injury_rows=[], roster={}, roster_rows=[])
    assert moves == []


def test_waiver_fallback_skips_stash_for_the_first_real_add():
    stash = {"id": "ap", "name": "Alec Pierce", "position": "WR", "team": "IND",
             "value": 199.6, "pos_rank_label": "WR38", "injury": "IR",
             "age": 25, "stash_only": True}
    real_add = {"id": "ra", "name": "Real Add", "position": "RB", "team": "FA",
                "value": 420, "pos_rank_label": "RB30", "injury": "", "age": 24}
    drop = {"id": "dw", "name": "Darren Waller", "position": "TE", "value": 6.7}
    moves = _build(_scenario(), trade_targets=[], drop_add_pairs=[],
                   waiver_targets=[stash, real_add], cut_candidates=[drop],
                   injury_rows=[], roster={}, roster_rows=[])
    waiver = [m for m in moves if m["kind"] == "waiver"]
    assert len(waiver) == 1
    assert waiver[0]["line"] == "Add Real Add"


def test_pair_selection_skips_a_stash_add_for_the_next_pair():
    stash_pair = {"drop": {"name": "Worst RB", "position": "RB", "value": 200},
                  "add": {"name": "Alec Pierce", "position": "WR", "value": 199.6}}
    real_pair = {"drop": {"name": "Worst RB", "position": "RB", "value": 200},
                 "add": {"name": "Add RB", "position": "RB", "value": 640}}
    targets = [
        {"id": "ap", "name": "Alec Pierce", "position": "WR", "team": "IND",
         "value": 199.6, "pos_rank_label": "WR38", "injury": "IR",
         "stash_only": True},
        {"id": "a1", "name": "Add RB", "position": "RB", "team": "FA",
         "value": 640, "pos_rank_label": "RB24", "injury": ""},
    ]
    moves = _build(_scenario(), trade_targets=[],
                   drop_add_pairs=[stash_pair, real_pair], waiver_targets=targets)
    waiver = [m for m in moves if m["kind"] == "waiver"]
    assert len(waiver) == 1
    assert waiver[0]["line"] == "Add Add RB"


def test_rebuilding_never_gets_a_30_plus_acquisition():
    sc = _scenario()
    sc["trade_targets"][0]["gets"][0].update(
        {"name": "Old TE", "position": "TE", "age": 33})
    sc["trade_targets"][1]["gets"][0]["age"] = 26
    moves = _build(sc, direction="rebuild")
    trade = [m for m in moves if m["kind"] == "trade"][0]
    assert trade["target_index"] == 1
    assert trade["plan_b_index"] is None
    assert "Plan B RB" in trade["line"]
    assert "Old TE" not in trade["line"]

    top = fmod._build_top_moves(
        trade_targets=sc["trade_targets"], drop_add_pairs=[], qb={},
        injury_rows=[], roster={}, ctx={}, grades=sc["grades"], holes=[],
        qb_needy_count=0, direction="rebuild",
    )
    assert all("Old TE" not in m["line"] for m in top)

    pairs = [
        {"drop": {"name": "Worst RB", "position": "RB", "value": 200},
         "add": {"name": "Old TE", "position": "TE", "value": 640, "age": 33}},
        {"drop": {"name": "Worst RB", "position": "RB", "value": 200},
         "add": {"name": "Young RB", "position": "RB", "value": 620, "age": 24}},
    ]
    top = fmod._build_top_moves(
        trade_targets=[], drop_add_pairs=pairs, qb={},
        injury_rows=[], roster={}, ctx={}, grades=sc["grades"], holes=[],
        qb_needy_count=0, direction="rebuild",
    )
    assert [m["line"] for m in top] == ["Drop Worst RB, add Young RB"]


def test_rebuilding_skips_30_plus_waiver_and_potential_adds():
    old_pair = {"drop": {"name": "Worst RB", "position": "RB", "value": 200},
                "add": {"name": "Old TE", "position": "TE", "value": 640}}
    young_pair = {"drop": {"name": "Worst RB", "position": "RB", "value": 200},
                  "add": {"name": "Young RB", "position": "RB", "value": 620}}
    targets = [
        {"id": "ot", "name": "Old TE", "position": "TE", "team": "FA",
         "value": 640, "pos_rank_label": "TE8", "injury": "", "age": 33},
        {"id": "yr", "name": "Young RB", "position": "RB", "team": "FA",
         "value": 620, "pos_rank_label": "RB26", "injury": "", "age": 24},
    ]
    moves = _build(_scenario(), trade_targets=[], direction="rebuild",
                   drop_add_pairs=[old_pair, young_pair], waiver_targets=targets)
    waiver = [m for m in moves if m["kind"] == "waiver"][0]
    assert waiver["line"] == "Add Young RB"

    pot = [
        {"id": "p0", "name": "Old TE", "position": "TE", "value": 900,
         "partner": "Partner A", "gap_pct": 88, "age": 33},
        {"id": "p1", "name": "Young RB", "position": "RB", "value": 860,
         "partner": "Partner A", "gap_pct": 85, "age": 24},
    ]
    moves = _build(_scenario(), trade_targets=[], potential_targets=pot,
                   drop_add_pairs=[], waiver_targets=[], direction="retool")
    potential = [m for m in moves if m["kind"] == "potential"][0]
    assert potential["potential_indices"] == [1]
    assert potential["line"] == "Target Young RB (RB)"


def test_contender_can_still_acquire_a_30_plus_player():
    sc = _scenario()
    sc["trade_targets"][0]["gets"][0].update(
        {"name": "Old TE", "position": "TE", "age": 33})
    moves = _build(sc, direction="contender")
    trade = [m for m in moves if m["kind"] == "trade"][0]
    assert trade["target_index"] == 0
    assert "Old TE" in trade["line"]


def test_potential_targets_become_the_trade_move_when_nothing_priced():
    sc = _scenario()
    pot = [{"id": "p1", "name": "Gettable RB", "position": "RB", "value": 860,
            "partner": "Partner A", "gap_pct": 85, "attainability": "Realistic",
            "injury": "", "depth_rank": 3, "flex_slots": 0,
            "is_surplus": True, "sole_starter": False, "starting_point": {}}]
    moves = _build(sc, trade_targets=[], potential_targets=pot,
                   drop_add_pairs=[], waiver_targets=[])
    trade = [m for m in moves if m["kind"] == "potential"]
    assert len(trade) == 1
    assert trade[0]["line"] == "Target Gettable RB (RB)"
    assert "85%" in trade[0]["why"]


def test_each_potential_target_gets_its_own_move():
    # Kaedon, 2026-11-05: Javonte Williams was rendered inside
    # Target Bhayshul Tuten. Each target is its own board move, with
    # only its own row as evidence.
    sc = _scenario()
    pot = [
        {"id": "p1", "name": "Bhayshul Tuten", "position": "RB", "value": 378.2,
         "partner": "Veiny Oilers", "gap_pct": 95, "attainability": "Reach",
         "injury": "QUESTIONABLE", "depth_rank": 2, "flex_slots": 2,
         "is_surplus": False, "sole_starter": False, "starting_point": {}},
        {"id": "p2", "name": "Javonte Williams", "position": "RB", "value": 379.3,
         "partner": "Make Kamaraca Great Again", "gap_pct": 94,
         "attainability": "Reach", "injury": "", "depth_rank": 2,
         "flex_slots": 2, "is_surplus": False, "sole_starter": False,
         "starting_point": {}},
    ]
    moves = _build(sc, trade_targets=[], potential_targets=pot,
                   drop_add_pairs=[], waiver_targets=[])
    trade = [m for m in moves if m["kind"] == "potential"]
    assert [m["line"] for m in trade] == [
        "Target Bhayshul Tuten (RB)", "Target Javonte Williams (RB)"]
    assert trade[0]["potential_indices"] == [0]
    assert trade[1]["potential_indices"] == [1]
    assert [m["rank"] for m in trade] == sorted(m["rank"] for m in trade)
    # Rendered: Tuten's evidence contains only Tuten, Williams' only Williams.
    data = _render_data(sc, moves)
    data["potential_trade_targets"] = pot
    data["trade_targets"] = []
    out = fmod.render_front_office_report_html(data, _AI)
    tuten_at = out.index("Target Bhayshul Tuten")
    williams_at = out.index("Target Javonte Williams")
    assert tuten_at < williams_at
    assert out.count("Bhayshul Tuten") >= 2  # move line + its own evidence row
    # The evidence block for move 1 ends before move 2's line starts.
    first_block = out[tuten_at:williams_at]
    assert "Javonte Williams" not in first_block


def test_playoff_odds_never_round_undecided_99_9_up_to_100():
    # Kaedon, 2026-11-05 (and the settled 2026-09-30 rule): 100 only
    # when the raw value is exact / clinched.
    assert fmod._fmt_playoff_pct_display(99.9) == "99.9"
    assert fmod._fmt_playoff_pct_display(99.99) == "99.9"
    assert fmod._fmt_playoff_pct_display(99.4) == "99.4"
    assert fmod._fmt_playoff_pct_display(68.0) == "68.0"
    assert fmod._fmt_playoff_pct_display(100.0) == "100"
    assert fmod._fmt_playoff_pct_display(0.1) == "0.1"
    assert fmod._fmt_playoff_pct_display(0.0) == "0"
    sc = _scenario()
    data = _render_data(sc, _build(sc))
    data["playoff_pct"] = 99.9
    out = fmod.render_front_office_report_html(data, _AI)
    assert "99.9% playoff odds" in out
    assert "100% playoff odds" not in out
    card = fmod.render_front_office_card_html(data, _AI)
    assert "99.9%" in card
    assert "100%" not in card
    data["playoff_pct"] = 100.0
    out = fmod.render_front_office_report_html(data, _AI)
    assert "100% playoff odds" in out


# ── Renderer: board layout vs legacy fallback ─────────────────────────────

def _render_data(sc, moves):
    return {
        "team_name": "Caleb's Casting Couch", "week": 7, "record": "4-2",
        "playoff_pct": 68.0, "grades": sc["grades"],
        "roster_rows": sc["roster_rows"], "injury_rows": sc["injury_rows"],
        "trade_targets": sc["trade_targets"], "potential_trade_targets": [],
        "waiver_targets": sc["waiver_targets"],
        "cut_candidates": sc["cut_candidates"],
        "drop_add_pairs": sc["drop_add_pairs"],
        "decision_moves": moves,
        "qb_note": {"covered": True, "lead": "QB: covered, no move.",
                    "text": "QB One is QUESTIONABLE, a game-time call. "
                            "You hold 1 healthy QB behind him, so no QB add is suggested."},
        "opponent_injuries": {"entries": [{"name": "Their WR1"}],
                              "line": "Their WR1 is OUT this week."},
        "last_week": {"week": 6, "result": "W", "pf": 128.4, "pa": 112.7,
                      "opponent": "Partner B"},
        "risers_7d": [], "fallers_7d": [],
        "trade_deadline": {"weeks_remaining": 4},
    }


_AI = {"verdict": "HOLD", "headline": "Covered at QB. The leak is at RB depth.",
       "posture": "Fix RB depth this week.", "top_move": "",
       "gm_alert": "Trade deadline is 4 weeks out.",
       "trade_notes": {}, "waiver_notes": {}}


def test_board_layout_unified_order_and_tight_moves():
    """Redesign v10: ONE layout for board and no-board reports. The
    quick nav sits above the Top Move section, decision moves render
    as tight cards with NO evidence details, the standalone sections
    follow in mock order, and the roster table is collapsed at the
    very end after Health."""
    sc = _scenario()
    out = fmod.render_front_office_report_html(_render_data(sc, _build(sc)), _AI)
    board = out.index("id='forBoard'")
    assert out.index("for-quicknav") < board
    for sid in ("forTopMove", "forIntel", "forTrades", "forWaivers",
                "forRooms", "forLastWeek", "forHealth"):
        assert f"data-for-jump='{sid}'" in out
        assert f"id='{sid}'" in out
    assert "data-for-jump='forBoard'" not in out
    assert "data-for-jump='forReference'" not in out
    assert "href='#forTopMove'" not in out
    # Section order: TopMove, Intel, Trades, Waivers, Rooms, LastWeek, Health.
    order = [out.index(f"id='{sid}'") for sid in (
        "forTopMove", "forIntel", "forTrades", "forWaivers",
        "forRooms", "forLastWeek", "forHealth")]
    assert order == sorted(order)
    assert board < out.index("id='forIntel'")
    # No evidence details inside the tight board moves.
    assert "for-detail" not in out
    assert "Evidence" not in out
    # The priced swap cards live in Trade targets, after the board.
    assert out.index("for-swap-card") > out.index("id='forTrades'")
    assert "Plan B RB" in out
    # Waiver add renders in the Waivers section as a compact row.
    assert "Add RB" in out[out.index("id='forWaivers'"):]
    assert "RB24" in out
    # Hold / Watch / Alert rows ride in the Top Move section.
    holdbox = out.index("for-holdbox")
    assert board < holdbox < out.index("id='forIntel'")
    assert "QB: covered, no move." in out
    assert "TE One (TE) questionable." in out
    assert "Trade deadline is 4 weeks out." in out
    # Roster table collapsed at the very end, after Health.
    assert "Show table" in out
    assert out.index("Show table") > out.index("id='forHealth'")
    # Opponent line lives inside the Health section.
    assert out.index("Opponent missing") > out.index("id='forHealth'")


def test_jumpbar_omits_since_last_week_when_section_absent():
    # A jump button whose section never rendered is a dead control.
    sc = _scenario()
    data = _render_data(sc, _build(sc))
    data["last_week"] = None
    data["risers_7d"] = []
    data["fallers_7d"] = []
    out = fmod.render_front_office_report_html(data, _AI)
    assert "data-for-jump='forTopMove'" in out
    assert "data-for-jump='forLastWeek'" not in out
    assert "id='forLastWeek'" not in out
    assert "data-for-jump='forReference'" not in out


def test_movers_by_sign_never_backfills_opposite_direction():
    rows = [
        {"id": "a", "name": "Up Big", "position": "RB", "trend_7d": 5.0},
        {"id": "b", "name": "Up Mid", "position": "WR", "trend_7d": 3.0},
        {"id": "c", "name": "Up Small", "position": "TE", "trend_7d": 1.0},
        {"id": "d", "name": "Down One", "position": "RB", "trend_7d": -2.0},
        {"id": "e", "name": "Flat", "position": "QB", "trend_7d": 0},
        {"id": "f", "name": "No Data", "position": "QB", "trend_7d": None},
    ]
    rising = fmod._movers_by_sign(rows, rising=True)
    falling = fmod._movers_by_sign(rows, rising=False)
    assert [r["name"] for r in rising] == ["Up Big", "Up Mid", "Up Small"]
    assert [r["name"] for r in falling] == ["Down One"]
    assert fmod._movers_by_sign(rows[:3], rising=False) == []


def test_card_week_result_never_fabricates_opponent_zero():
    sc = _scenario()
    data = _render_data(sc, _build(sc))
    data["last_week"] = {"week": 8, "result": "W", "pf": 128.4,
                         "pa": None, "opponent": ""}
    card = fmod.render_front_office_card_html(data, _AI)
    assert "W 128.4" in card
    assert "128.4-0" not in card


def test_card_week_result_long_opponent_goes_to_note_not_side():
    # Kaedon 2026-12-28: with a long opponent name the nowrap side
    # ("L 99.3-122.4 vs Make Kamaraca Great Again") was wider than the
    # narrow rail card and overlapped the "Week 15 result" title.
    # The card side now carries only result + score; the opponent
    # rides the full-width note line under the row.
    import re

    sc = _scenario()
    data = _render_data(sc, _build(sc))
    data["last_week"] = {"week": 15, "result": "L", "pf": 99.3,
                         "pa": 122.4, "opponent": "Make Kamaraca Great Again"}
    card = fmod.render_front_office_card_html(data, _AI)
    side = re.search(r"for-drow-side'>(.*?)</div>", card, re.S)
    assert side, "card week row must render a for-drow-side"
    assert "L 99.3-122.4" in side.group(1)
    assert "Make Kamaraca Great Again" not in side.group(1)
    assert "for-drow-side-small" not in card
    note = re.search(r"for-drow-note'>(.*?)</div>", card, re.S)
    assert note, "card week row must render the opponent as a note"
    assert note.group(1) == "vs Make Kamaraca Great Again"


def test_card_grade_strip_is_two_tier_and_chip_inline():
    # Kaedon 2026-12-29: the card's grade area was a cramped row of five
    # mini segments (Team + QB/RB/WR/TE) with the verdict chip orphaned
    # in its own column beside the headline. Approved cleanup: headline
    # full-width with the chip inline on the team/week line, Team Grade
    # as the panel's top tier, and the strip below it carrying only the
    # four positions. Depth is one stat line; health counts are a
    # separate callout, not clauses wrapped into the Depth line.
    import re

    sc = _scenario()
    data = _render_data(sc, _build(sc))
    data["qb_context"] = {"excess": [{"name": "QB Two"}], "total": 2}
    data["injury_rows"] = [dict(r) for r in sc["injury_rows"]]
    for r in data["injury_rows"]:
        if r["position"] == "TE":
            r["is_starter"] = True
    card = fmod.render_front_office_card_html(data, _AI)
    assert "for-card-chiprow" not in card
    assert "for-card-subrow" in card
    assert card.index("for-card-headline") < card.index("for-card-subrow")
    subrow = re.search(r"for-card-subrow'>(.*?)</div>", card, re.S)
    assert subrow and "HOLD" in subrow.group(1)
    assert "Caleb&#x27;s Casting Couch" in subrow.group(1)
    assert "Week 7" in subrow.group(1)

    assert "for-rooms for-rooms-pos" in card
    tgrade = card[card.index("for-tgrade"):card.index("for-intel-box")]
    assert tgrade.count("for-room-seg") == 4
    assert ">Team</span>" not in tgrade
    for label in ("Trade chip", "Check actives"):
        assert label in tgrade
    note = re.search(r"for-rooms-note'>(.*?)</div>", tgrade, re.S)
    assert note, "card must render the Depth line inside the grade panel"
    assert note.group(1) == (
        "Depth: QB 2 · RB 3 · WR 2 · TE 1 rostered")
    health = re.search(r"for-rooms-health'>(.*?)</div>", tgrade, re.S)
    assert health, "health counts must render as their own callout"
    assert "RB 1 on the health report" in health.group(1)
    assert "WR 1 on the health report" in health.group(1)


def test_last_week_result_unknown_opponent_is_not_a_tie():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame([
        {"week": 8, "points": 128.4, "roster_id": "7"},
        {"week": 8, "points": 101.2, "roster_id": "3"},
    ])
    out = fmod._last_week_result({"df_weekly": df, "current_week": 9}, "7")
    assert out is not None
    assert out["pa"] is None
    assert out["result"] == ""


def test_tie_badge_uses_neutral_class_and_redraft_note_drops_dynasty():
    base = {"last_week": {"week": 8, "result": "T", "pf": 128.4,
                          "pa": 128.4, "opponent": "Partner B"},
            "risers_7d": [], "fallers_7d": []}
    out = fmod._changes_html(base)
    assert "for-score-t" in out
    assert "for-score-l" not in out
    assert "dynasty trade-value rank" in out
    redraft = dict(base, scoring_type="redraft")
    out_r = fmod._changes_html(redraft)
    assert "in trade-value rank" in out_r
    assert "dynasty" not in out_r


def test_waiver_evidence_labels_a_stash_add_if_one_is_ever_rendered():
    move = {"kind": "waiver",
            "add": {"id": "ap", "name": "Alec Pierce", "position": "WR",
                    "team": "IND", "value": 199.6, "pos_rank_label": "WR38",
                    "injury": "IR", "stash_only": True},
            "drop": {"name": "Darren Waller", "position": "TE", "value": 6.7}}
    out = fmod._move_evidence_html(move, {}, {"waiver_notes": {}})
    assert "IR stash only" in out


def test_jumpbar_is_not_sticky():
    from pathlib import Path
    css = Path("static/dashboard.css").read_text()
    rule = next(
        line for line in css.splitlines() if line.startswith(".for-jumpbar {")
    )
    assert "position: sticky" not in rule
    assert "display: flex" in rule


def test_legacy_layout_when_no_decision_moves():
    # Redesign v10: the no-board case uses the SAME unified layout;
    # the GM alert rides as a compact row in the Top Move section.
    sc = _scenario()
    data = _render_data(sc, [])
    out = fmod.render_front_office_report_html(data, _AI)
    assert "Do this first" not in out
    assert "Trade targets" in out
    assert "Trade deadline is 4 weeks out." in out
    assert "id='forTopMove'" in out and "id='forHealth'" in out
