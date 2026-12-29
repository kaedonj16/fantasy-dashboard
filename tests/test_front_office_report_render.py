"""Regression tests for the Front Office Report visual redesign.

The full modal report was rebuilt with a hero block (verdict stamp + team
name + stat chips), move rows with a "spots in trade-value rank" explainer,
grade-tinted cards, picklist rows for waivers/cuts, and a quieter
AI-unavailable notice. These tests pin the new markup contract.

The module's heavy deps (openai, espn_api) are absent from the pure test
env, so they are stubbed; the render helpers under test are pure.
"""
import sys
import types

import pytest


# Names this module installed into sys.modules (only when the real module was
# not already imported). Undone after the front_office_report import below so
# later-collected test modules resolve the real dashboard_services.ai.*
# modules instead of these bare stubs.
_INSTALLED_STUBS = []


def _stub(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    # Track only the entries we actually install: if the real module is
    # already imported (e.g. the full-stack CI job), setdefault leaves it
    # alone and there is nothing to undo below.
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
_stub("utils.lineup_slots", canonicalize_slots=lambda x: x, count_lineup_slots=lambda x: 0)
_stub("utils.roster_strength", STARTER_THRESHOLD=0)

from dashboard_services.ai.front_office_report import (  # noqa: E402
    render_front_office_report_html,
)

# Remove the stub modules installed above. They exist only so this module can
# be imported without the heavy optional deps (openai, espn_api); the names
# front_office_report needed are already bound into its own namespace via
# from-imports. Leaving the stubs in sys.modules would poison later-collected
# test modules: e.g. `from dashboard_services.ai.prompts import GM_MEMO_SYSTEM`
# would resolve to the bare stub (no __file__, missing attrs) instead of the
# real module and fail collection.
for _stub_name in _INSTALLED_STUBS:
    sys.modules.pop(_stub_name, None)
# NOTE: _INSTALLED_STUBS is intentionally not deleted; a module-level `del`
# makes ruff F821 flag the earlier use inside _stub().


def _sample_data(**over):
    data = {
        "team_name": "Caleb's Casting Couch",
        "week": 3,
        "record": "2-0",
        "playoff_pct": 99.4,
        "last_week": {"week": 2, "result": "W", "pf": 157.6, "pa": 105.3, "opponent": "Veiny Oilers"},
        "risers_7d": [{"id": "101", "name": "Michael Wilson", "position": "WR", "trend_7d": 29}],
        "fallers_7d": [{"id": "202", "name": "Jaylen Warren", "position": "RB", "trend_7d": -58}],
        "grades": [
            {"pos": "QB", "grade": "D", "rank": 8, "of": 10},
            {"pos": "RB", "grade": "B", "rank": 4, "of": 10},
            {"pos": "WR", "grade": "A", "rank": 2, "of": 10},
            {"pos": "TE", "grade": "A", "rank": 2, "of": 10},
        ],
        "roster_rows": [
            {
                "name": "CeeDee Lamb",
                "position": "WR",
                "team": "DAL",
                "age": 27.4,
                "value": 782.6,
                "pos_rank_label": "WR5",
                "role": "Starter",
                "trend_7d": 4,
                "injury": "",
            }
        ],
        "trade_targets": [
            {
                "gets": [{"id": "1", "name": "Puka Nacua", "position": "WR", "age": 24, "value": 900.1}],
                "gives": [{"name": "Jaylen Warren", "position": "RB"}],
                "partner": "Veiny Oilers",
                "analyzer_url": "/trade?x=1",
            }
        ],
        "waiver_targets": [
            {"id": "9", "name": "WanDale Robinson", "position": "WR", "team": "NYG", "pos_rank_label": "WR48"}
        ],
        "cut_candidates": [{"name": "Chris Rodriguez Jr.", "position": "RB", "value": 12.5}],
    }
    data.update(over)
    return data


def _sample_ai(**over):
    ai = {
        "verdict": "CONTENDER",
        "headline": "Profiles as a balanced team.",
        "posture": "Buy now.",
        "top_move": "Trade for Puka Nacua: he fixes the WR room now.",
        "gm_alert": "Watch the QB room.",
        "trade_notes": {"1": "Elite target."},
        "waiver_notes": {"9": "Pace rising."},
    }
    ai.update(over)
    return ai


def _render(data=None, ai=None):
    return render_front_office_report_html(data or _sample_data(), ai or _sample_ai())


def test_hero_renders_chips_not_dot_meta():
    out = _render()
    assert "for-hero" in out
    assert "Week 3" in out and "2-0" in out and "99.4% playoff odds" in out
    assert "for-report-meta" not in out
    assert "CONTENDER" in out  # verdict stamp still present


def test_top_move_from_preview_appears_in_full_report():
    # The card preview shows ai["top_move"]; the full report must show the
    # same move, not drop it.
    out = _render()
    assert "Top move" in out
    assert "Trade for Puka Nacua: he fixes the WR room now." in out
    assert "for-card-move" in out
    # It leads the report body: after the headline/posture, before the
    # since-last-week changes and positional grades.
    assert out.index("Profiles as a balanced team.") < out.index("Top move")
    assert out.index("Top move") < out.index("Position rooms")


def test_top_move_omitted_when_empty():
    out = _render(ai=_sample_ai(top_move=""))
    # No move card renders (the quick-nav label alone is not a move).
    assert "for-card-move" not in out
    assert "for-move-card" not in out


def test_top_move_is_escaped():
    out = _render(ai=_sample_ai(top_move="<script>alert(1)</script>"))
    assert "<script>" not in out
    assert "&lt;script&gt;" in out


def test_move_rows_label_trade_value_spots():
    out = _render()
    assert "for-move-delta for-up" in out
    assert "for-move-delta for-down" in out
    assert "Michael Wilson" in out and "Jaylen Warren" in out
    assert "Spots gained or lost in dynasty trade-value rank" in out


def test_moves_split_into_risers_left_fallers_right():
    out = _render()
    # Scope to the Since last week section: Jaylen Warren also appears
    # earlier as a trade give in the redesigned layout.
    sec = out[out.index("id='forLastWeek'"):]
    assert "for-moves-cols" in sec
    assert sec.index("Risers") < sec.index("Michael Wilson")
    assert sec.index("Fallers") < sec.index("Jaylen Warren")
    # Risers column comes before the fallers column.
    assert sec.index("Michael Wilson") < sec.index("Fallers")
    assert sec.index("Jaylen Warren") < sec.index("Spots gained or lost")


def test_move_rows_are_clickable_player_names():
    out = _render()
    assert "player-clickable" in out
    assert "data-player-id='101'" in out
    assert "data-player-id='202'" in out
    assert "data-player-name='Michael Wilson'" in out


def test_score_row_renders_win_badge():
    out = _render()
    assert "for-score-w" in out
    assert "157.6-105.3" in out


def test_grades_render_as_rooms_strip():
    # Redesign v10: the modal carries grades as the shared rooms strip
    # (Team + QB/RB/WR/TE segments), not the old grade-card grid.
    out = _render()
    assert "for-rooms" in out
    assert out.count("for-room-seg") >= 5
    assert "for-room-grade" in out
    assert "for-grade-card" not in out


def test_roster_header_says_trend():
    out = _render()
    assert ">Trend</th>" in out
    assert ">7d</th>" not in out


def test_trade_target_card_structure():
    # Swap card design (Kaedon's pick): Get/Give boxes, partner in the
    # header, Analyze as a footer link.
    out = _render()
    assert "for-swap-card" in out
    assert "With <strong>Veiny Oilers</strong>" in out
    assert "You get" in out and "You give" in out
    assert "Puka Nacua" in out and "Jaylen Warren" in out
    assert "for-analyze-lite" in out and "Analyze &rarr;" in out


def _potential_entry(**over):
    entry = {
        "id": "7",
        "name": "Bijan Robinson",
        "position": "RB",
        "age": 24,
        "value": 850.0,
        "partner": "Veiny Oilers",
    }
    entry.update(over)
    return entry


def test_potential_trade_targets_render_when_no_priced_deal():
    # When the suggestions engine prices no fair package, the full report
    # still gets a trade targets section naming who to pursue.
    out = _render(data=_sample_data(
        trade_targets=[], potential_trade_targets=[_potential_entry()],
    ))
    assert "Potential trade targets" in out
    assert "Bijan Robinson" in out
    assert "Veiny Oilers" in out
    # No priced deal exists, so no give side or analyzer link is invented.
    assert "You give" not in out
    assert "Analyze" not in out


def test_priced_trade_targets_take_precedence_over_potential():
    out = _render(data=_sample_data(
        potential_trade_targets=[_potential_entry()],
    ))
    assert "Trade targets" in out
    assert "Potential trade targets" not in out
    assert "Puka Nacua" in out
    assert "Bijan Robinson" not in out


def test_trade_section_empty_state_when_no_targets_at_all():
    out = _render(data=_sample_data(trade_targets=[], potential_trade_targets=[]))
    assert "Trade targets" in out
    assert "No clear trade targets right now" in out
    assert "\u2014" not in out


def test_potential_trade_targets_are_escaped():
    out = _render(data=_sample_data(
        trade_targets=[],
        potential_trade_targets=[_potential_entry(name="<script>alert(1)</script>")],
    ))
    assert "<script>" not in out
    assert "&lt;script&gt;" in out


def test_potential_trade_targets_helper_picks_need_positions(monkeypatch):
    import dashboard_services.ai.front_office_report as fmod

    # The pure-test env stubs safe_float to always return the default; the
    # helper's value math needs the real conversion.
    monkeypatch.setattr(
        fmod, "safe_float", lambda x, default=0.0: default if x is None else float(x)
    )
    lookup = {
        "mine": {"name": "My RB", "position": "RB", "value": 500},
        "a": {"name": "Alpha RB", "position": "RB", "value": 800, "age": 25},
        "b": {"name": "Beta RB", "position": "RB", "value": 700},
        "c": {"name": "Gamma RB", "position": "RB", "value": 600},
        "d": {"name": "Delta WR", "position": "WR", "value": 900},
        "e": {"name": "Echo TE", "position": "TE", "value": 300},
    }
    ctx = {
        "rosters": [
            {"roster_id": 1, "players": ["mine"]},
            {"roster_id": 2, "players": ["a", "b", "d"]},
            {"roster_id": 3, "players": ["c", "e"]},
        ],
        "roster_map": {"2": "Veiny Oilers", "3": "Pittsburgh Pilots"},
    }
    out = fmod._potential_trade_targets(ctx, 1, lookup, ["RB", "WR"])
    # Viewer's own player excluded, TE is not a need position, and the
    # per-position cap drops the third RB. Need positions rank first.
    # Reworked gettability order: deeper on the partner's depth chart
    # first (Beta is their RB2, Alpha their RB1), so Beta now leads.
    assert [p["name"] for p in out] == ["Beta RB", "Alpha RB", "Delta WR"]
    assert out[0]["partner"] == "Veiny Oilers"
    assert out[0]["depth_rank"] == 2
    assert fmod._potential_trade_targets(ctx, 1, lookup, []) == []


def test_waivers_cuts_use_compact_rows():
    # Redesign v10: adds / cuts render as shared .for-drow rows.
    out = _render()
    assert "for-drow" in out
    assert ">Add<" in out and ">Cut<" in out
    assert "WanDale Robinson" in out and "Chris Rodriguez Jr." in out


def test_no_em_dashes_in_report_copy():
    out = _render()
    assert "\u2014" not in out


def test_html_escaping_preserved():
    data = _sample_data(team_name="<script>alert(1)</script>")
    out = _render(data)
    assert "<script>" not in out
    assert "&lt;script&gt;" in out


def test_empty_sections_render_minimal_report():
    out = render_front_office_report_html({"team_name": "X"}, {})
    assert "for-hero" in out
    assert "Since last week" not in out
    # The trade section no longer vanishes: it renders an explicit empty
    # state, same contract as the Injury report section.
    assert "Trade targets" in out
    assert "No clear trade targets right now" in out


def test_css_has_new_report_selectors():
    css = open("static/dashboard.css", encoding="utf-8").read()
    for sel in (
        ".for-hero", ".for-chip", ".for-chip-hot", ".for-moves", ".for-move-delta",
        ".for-score-row", ".for-grade-card", ".for-target-from", ".for-picklist",
        ".for-pick-badge", ".for-modal-body .ai-error-notice",
        ".for-drow", ".for-rooms", ".for-room-seg", ".for-quicknav",
        ".for-posture-chip", ".for-health-line", ".for-intel-box",
        ".cc-fo-btn.cc-fo-btn-mini", ".for-modal-foot",
    ):
        assert sel in css, f"missing CSS selector {sel}"


def test_gm_memo_loading_hides_button_and_quiet_row_side_can_wrap():
    """Kaedon 2026-12-28, two card bugs in one: (1) clicking Generate
    showed BOTH the button relabeled "Generating..." and the separate
    Analyzing spinner block; the handler now hides the button while
    loading and restores it in its finally. (2) The card's quiet
    week-result row side was nowrap, so a long opponent name overlapped
    the row title; the quiet row's side may wrap."""
    import re

    js = open("static/app.js", encoding="utf-8").read()
    start = js.index("const generateGmMemoBtn = event.target.closest('#generateGmMemoBtn')")
    handler = js[start:js.index("// History page dynamic loading", start)]
    assert "generateGmMemoBtn.style.display = 'none'" in handler
    assert "textContent = 'Generating...'" not in handler
    finally_at = handler.index("} finally {")
    assert "generateGmMemoBtn.style.display = ''" in handler[finally_at:]
    # forceRefresh is read from the label before the button is hidden.
    assert handler.index("const forceRefresh") < handler.index(
        "generateGmMemoBtn.style.display = 'none'")

    css = open("static/dashboard.css", encoding="utf-8").read()
    m = re.search(r"\.for-drow-quiet \.for-drow-side\s*\{([^}]*)\}", css)
    assert m, "missing .for-drow-quiet .for-drow-side rule"
    assert "white-space: normal" in m.group(1)


def test_card_result_clears_refresh_button_for_rotated_stamp():
    """The Season Hub card renders #gm-memo-result directly under the
    Refresh button, and the verdict stamp is rotated, so its top corner
    paints above its layout box. The result needs real top clearance or
    the stamp overlaps the button (Kaedon's 2026-10-14 screenshot)."""
    import re

    css = open("static/dashboard.css", encoding="utf-8").read()
    m = re.search(r"\.cc-fo-card #gm-memo-result\s*\{([^}]*)\}", css)
    assert m, "missing .cc-fo-card #gm-memo-result clearance rule"
    mt = re.search(r"margin-top:\s*(\d+(?:\.\d+)?)px", m.group(1))
    assert mt, "clearance rule must set margin-top"
    # The rotated 58px stamp protrudes ~3px; clearance must leave a
    # visible gap after that, not just cancel the protrusion.
    assert float(mt.group(1)) >= 10


def test_css_masthead_layout_and_stamp_animation():
    """L1 masthead (approved 2026-10-14): the verdict block is a row (stamp
    beside the headline, not a column above it), the stamp slams in, and
    reduced-motion users get a plain fade instead of the slam."""
    import re

    css = open("static/dashboard.css", encoding="utf-8").read()
    m = re.search(r"\.for-card-verdict\s*\{([^}]*)\}", css)
    assert m, "missing .for-card-verdict rule"
    assert "flex-direction: column" not in m.group(1)
    assert "align-items: center" in m.group(1)
    assert "@keyframes forStampSlam" in css
    assert ".for-card-verdict .for-stamp" in css
    assert "forStampSlam 0.5s" in css
    rm = re.search(r"prefers-reduced-motion: reduce\)\s*\{[^}]*forFadeUp 0\.2s", css)
    assert rm, "reduced-motion fallback for the card entrance is missing"
    # Key numbers render as a tile grid, injuries as one panel.
    assert re.search(r"\.for-keys\s*\{[^}]*display: grid", css)
    assert re.search(r"\.for-card-inj\s*\{[^}]*border: 1px solid", css)
    # F3: long verdict labels get a capped stamp with a smaller wrapped
    # label, scoped to the card masthead (the modal hero stamp is wider).
    assert re.search(r"\.for-card-verdict \.for-stamp-long\s*\{[^}]*max-width: 118px", css)
    assert re.search(r"\.for-stamp-long span\s*\{[^}]*font-size: 11px", css)


def test_positional_grades_match_teams_page_ranking(monkeypatch):
    import dashboard_services.ai.front_office_report as fmod
    from utils.roster_strength import rank_rosters_by_position
    from utils.utils import count_roster_positions

    # The pure-test env stubs safe_float to always return the default; the
    # grades math needs the real conversion.
    monkeypatch.setattr(
        fmod, "safe_float", lambda x, default=0.0: default if x is None else float(x)
    )
    _positional_grades = fmod._positional_grades

    lookup = {
        "p1": {"position": "WR", "value": 900},
        "p2": {"position": "WR", "value": 100},
        "p3": {"position": "WR", "value": 800},
    }
    rosters = [
        {"roster_id": 1, "players": ["p1", "p2"]},
        {"roster_id": 2, "players": ["p3"]},
    ]
    ctx = {"rosters": rosters, "roster_positions": ["WR", "WR", "BN", "BN"]}
    grades = _positional_grades(ctx, 1, lookup)
    by_pos = {g["pos"]: g for g in grades}

    team_pos_values = {
        "1": {"QB": [], "RB": [], "WR": [900.0, 100.0], "TE": []},
        "2": {"QB": [], "RB": [], "WR": [800.0], "TE": []},
    }
    _, expected_ranks = rank_rosters_by_position(
        team_pos_values,
        count_roster_positions(ctx["roster_positions"]),
        positions=["QB", "RB", "WR", "TE"],
    )
    assert by_pos["WR"]["rank"] == expected_ranks["WR"]["1"]
    assert by_pos["WR"]["of"] == 2


def test_second_of_ten_grades_an_a():
    from dashboard_services.ai.front_office_report import _grade_for_percentile
    assert _grade_for_percentile(100.0 * (10 - 2) / 9) == "A"
    assert _grade_for_percentile(100.0 * (10 - 8) / 9) == "D"
