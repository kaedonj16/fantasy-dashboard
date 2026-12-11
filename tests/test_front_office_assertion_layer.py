"""Assertion-layer validation for the Front Office Report (audit 2026-12-11).

The deterministic selection layer had hard gates; the text layer on
top of it did not. These tests pin: gm_alert cut-sentence validation,
beats-the-drop honesty in both move builders, protected drops on
every pairing path, the decision-board waiver fallback gates, the
WATCH fill-in bye check, and honest fairness wording.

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


# ── gm_alert validation ─────────────────────────────────────────────────

_DATA = {
    "cut_candidates": [
        {"id": "c1", "name": "Chig Okonkwo", "position": "TE", "value": 120},
    ],
    "playoff_checklist": [
        {"kind": "cut_backup_qb", "drop_name": "Bo Nix"},
    ],
    "roster_rows": [
        {"id": "c1", "name": "Chig Okonkwo", "position": "TE"},
        {"id": "q1", "name": "Bo Nix", "position": "QB"},
        {"id": "w1", "name": "Nico Collins", "position": "WR"},
        {"id": "r1", "name": "Quinshon Judkins", "position": "RB"},
    ],
}


def test_alert_sentence_naming_non_approved_cut_is_dropped():
    alert = ("Quinshon Judkins is QUESTIONABLE, a game-time call. "
             "Cut Nico Collins to free a roster spot.")
    out = fmod._validate_gm_alert(alert, _DATA)
    assert "Judkins is QUESTIONABLE" in out
    assert "Nico Collins" not in out


def test_alert_approved_cut_sentences_are_kept():
    alert = ("Cut Chig Okonkwo before Thursday. "
             "Bo Nix is a cut candidate for a playoff stash.")
    out = fmod._validate_gm_alert(alert, _DATA)
    assert "Cut Chig Okonkwo" in out
    assert "Bo Nix is a cut candidate" in out


def test_alert_superlative_cut_sentence_is_dropped():
    # The screenshot's ALERT line: both players WERE in the payload's
    # cut data, but the 'cleanest cuts' superlative is the model's
    # invention and never survives validation.
    alert = ("Jayden Higgins and Ricky Pearsall are all on IR, while "
             "Bo Nix and Chig Okonkwo are the cleanest cuts for playoff spots.")
    out = fmod._validate_gm_alert(alert, _DATA)
    assert out == ""


def test_alert_all_sentences_dropped_renders_empty_everywhere():
    ai = {"gm_alert": "Cut Nico Collins now."}
    data = dict(_DATA, qb_note=None, injury_rows=[], decision_moves=[],
                roster_rows=_DATA["roster_rows"], starter_ids=[])
    assert fmod._hold_watch_html(data, ai) == ""
    full_rows = [
        dict(r, team="BUF", value=100, role="Starter",
             pos_rank_label="", trend_7d=None, injury="")
        for r in _DATA["roster_rows"]
    ]
    report_data = {
        "team_name": "Team", "week": 12, "record": "6-6",
        "playoff_pct": None, "grades": [], "roster_rows": full_rows,
        "injury_rows": [], "trade_targets": [], "potential_trade_targets": [],
        "waiver_targets": [], "cut_candidates": _DATA["cut_candidates"],
        "playoff_checklist": _DATA["playoff_checklist"],
        "drop_add_pairs": [], "top_moves": [], "decision_moves": [],
        "trade_deadline": None, "last_week": {}, "this_week": {},
        "opponent_injuries": {}, "playoff_path": None,
        "urgent_needs": [], "lineup_issues": [], "qb_note": None,
        "weakest_positions": [], "season": "2026", "starter_ids": [],
    }
    out = fmod.render_front_office_report_html(report_data, ai)
    assert "GM alert" not in out
    assert "Cut Nico Collins" not in out


# ── Beats-the-drop honesty ──────────────────────────────────────────────

_GRADES = [
    {"pos": "QB", "grade": "A", "rank": 2, "of": 10},
    {"pos": "RB", "grade": "D", "rank": 9, "of": 10},
    {"pos": "WR", "grade": "B", "rank": 4, "of": 10},
    {"pos": "TE", "grade": "F", "rank": 10, "of": 10},
]


def _pair(add_name, add_pos, add_val, drop_name, drop_val):
    return {"drop": {"name": drop_name, "position": "RB", "value": drop_val},
            "add": {"name": add_name, "position": add_pos, "value": add_val}}


def test_top_moves_losing_pair_prints_no_value_win_claim():
    # TE hole fill: add 30 < drop 45. The old code printed
    # 'Add TE beats Drop RB on value (30 vs 45)'.
    pair = _pair("Wire TE", "TE", 30, "Bench RB", 45)
    moves = fmod._build_top_moves(
        trade_targets=[], drop_add_pairs=[pair], qb={}, injury_rows=[],
        roster={}, ctx={}, grades=_GRADES, holes=["TE"], qb_needy_count=0)
    waiver = [m for m in moves if m["type"] == "Waiver"]
    assert len(waiver) == 1
    assert "beats" not in waiver[0]["why"]
    assert "fills your TE hole" in waiver[0]["why"]


def test_top_moves_pair_with_neither_win_nor_hole_is_not_headlined():
    pair = _pair("Wire WR", "WR", 30, "Bench RB", 45)
    moves = fmod._build_top_moves(
        trade_targets=[], drop_add_pairs=[pair], qb={}, injury_rows=[],
        roster={}, ctx={}, grades=_GRADES, holes=[], qb_needy_count=0)
    assert [m for m in moves if m["type"] == "Waiver"] == []


def test_top_moves_value_win_still_claims_the_win():
    pair = _pair("Wire RB", "RB", 300, "Bench RB", 45)
    moves = fmod._build_top_moves(
        trade_targets=[], drop_add_pairs=[pair], qb={}, injury_rows=[],
        roster={}, ctx={}, grades=_GRADES, holes=[], qb_needy_count=0)
    waiver = [m for m in moves if m["type"] == "Waiver"][0]
    assert "beats Bench RB on value (300 vs 45)" in waiver["why"]


def test_decision_board_losing_pair_prints_no_value_win_claim():
    pair = _pair("Wire TE", "TE", 30, "Bench RB", 45)
    moves = fmod._build_decision_moves(
        trade_targets=[], potential_targets=[], drop_add_pairs=[pair],
        waiver_targets=[{"id": "a1", "name": "Wire TE", "position": "TE",
                         "team": "FA", "value": 30}],
        cut_candidates=[{"id": "d1", "name": "Bench RB", "position": "RB",
                         "value": 45}],
        injury_rows=[], roster={}, roster_rows=[], ctx={},
        grades=_GRADES, holes=["TE"])
    waiver = [m for m in moves if m["kind"] == "waiver"]
    assert len(waiver) == 1
    assert "beats" not in waiver[0]["why"]
    assert "fills your TE hole" in waiver[0]["why"]


# ── Protected drops ─────────────────────────────────────────────────────

def test_selector_drop_pid_naming_protected_player_is_rejected():
    rows = [
        {"id": "keep1", "name": "Keeper QB", "position": "QB", "value": 900},
        {"id": "cut1", "name": "Cut RB", "position": "RB", "value": 50},
    ]
    cuts = [{"id": "cut1", "name": "Cut RB", "position": "RB", "value": 50}]
    targets = [{"name": "Wire RB", "position": "RB", "value": 400,
                "drop_pid": "keep1"}]
    pairs = fmod._drop_add_pairs(cuts, targets, roster_rows=rows,
                                 protected_ids={"keep1"})
    assert pairs[0]["drop"]["name"] == "Cut RB"


def test_selector_drop_pid_unprotected_still_wins():
    rows = [
        {"id": "sel1", "name": "Selector Drop", "position": "WR", "value": 300},
        {"id": "cut1", "name": "Cut RB", "position": "RB", "value": 50},
    ]
    cuts = [{"id": "cut1", "name": "Cut RB", "position": "RB", "value": 50}]
    targets = [{"name": "Wire RB", "position": "RB", "value": 400,
                "drop_pid": "sel1"}]
    pairs = fmod._drop_add_pairs(cuts, targets, roster_rows=rows,
                                 protected_ids={"other"})
    assert pairs[0]["drop"]["name"] == "Selector Drop"


# ── Waiver fallback gates ───────────────────────────────────────────────

def _board(**over):
    kw = dict(
        trade_targets=[], potential_targets=[], drop_add_pairs=[],
        waiver_targets=[], cut_candidates=[], injury_rows=[], roster={},
        roster_rows=[], ctx={}, grades=_GRADES, holes=[],
    )
    kw.update(over)
    return fmod._build_decision_moves(**kw)


def test_streaming_fallback_names_no_skill_drop():
    streamer = {"id": "def1", "name": "Denver Broncos", "position": "DEF",
                "team": "DEN", "value": 0.0, "pos_rank_label": "DEF5",
                "injury": "", "no_drop_pair": True}
    cut = {"id": "c1", "name": "Bench WR", "position": "WR", "value": 90}
    moves = _board(waiver_targets=[streamer], cut_candidates=[cut])
    waiver = [m for m in moves if m["kind"] == "waiver"]
    assert len(waiver) == 1
    assert waiver[0]["line"] == "Add Denver Broncos"
    assert waiver[0]["drop"] is None
    assert "Bench WR" not in waiver[0]["after"]
    assert "Waivers path" in waiver[0]["after"]


def test_stash_outcome_target_never_becomes_board_add():
    stash = {"id": "s1", "name": "Stash RB", "position": "RB", "team": "FA",
             "value": 150, "pos_rank_label": "RB50", "injury": "IR",
             "outcome": "stash"}
    moves = _board(waiver_targets=[stash],
                   cut_candidates=[{"id": "c1", "name": "Bench WR",
                                    "position": "WR", "value": 90}])
    assert [m for m in moves if m["kind"] == "waiver"] == []


# ── WATCH fill-in bye check ─────────────────────────────────────────────

def _watch_data(fill_bye, week=14):
    return {
        "week": week,
        "starter_ids": ["rb1"],
        "injury_rows": [
            {"id": "rb1", "name": "Quinshon Judkins", "position": "RB",
             "injury": "QUESTIONABLE", "is_starter": True},
        ],
        "roster_rows": [
            {"id": "rb1", "name": "Quinshon Judkins", "position": "RB",
             "value": 700, "injury": "QUESTIONABLE", "is_starter": True},
            {"id": "rb2", "name": "Bye Back", "position": "RB",
             "value": 600, "injury": "", "bye_week": fill_bye},
            {"id": "rb3", "name": "Next Back", "position": "RB",
             "value": 400, "injury": "", "bye_week": 9},
        ],
    }


def test_watch_fill_on_bye_is_skipped_for_next_man():
    out = fmod._watch_text(_watch_data(fill_bye=14))
    assert "Next Back is the fill-in" in out
    assert "Bye Back" not in out


def test_watch_all_fills_on_bye_says_move_is_needed():
    data = _watch_data(fill_bye=14)
    data["roster_rows"] = [r for r in data["roster_rows"] if r["id"] != "rb3"]
    out = fmod._watch_text(data)
    assert "move IS needed" in out
    assert "No RB move unless" not in out


def test_watch_healthy_fill_keeps_original_wording():
    out = fmod._watch_text(_watch_data(fill_bye=9))
    assert "No RB move unless he is ruled out" in out
    assert "Bye Back is the fill-in" in out


# ── Fairness wording ────────────────────────────────────────────────────

def test_fairness_label_says_when_viewer_gains():
    label = fmod._fairness_label(0.88, value_get=529.7, value_give=467.9)
    assert label == "Fair deal, you gain about 12%"


def test_fairness_label_below_band_is_not_fair():
    label = fmod._fairness_label(0.60, value_get=600, value_give=1000)
    assert "Fair deal" not in label
    assert "40% off even" in label


def test_fairness_label_overpay_wording_kept():
    label = fmod._fairness_label(0.88, value_get=467.9, value_give=529.7)
    assert label == "Fair deal, you add about 12%"
