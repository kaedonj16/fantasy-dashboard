"""Bare-text audit contracts (2026-12-13).

Kaedon flagged the Best Moves no-moves sentence rendering as plain text
on the page background. Root cause: the sentence sat as a raw text node
inside .wv-cx-group-head, a class that only carries padding (its styled
children are .wv-cx-group-title and .wv-cx-verdict). These tests pin the
fixes and guard the whole waivers render against raw text returning to
a group head.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RENDERER = (ROOT / "dashboard_services/ai/renderer.py").read_text()
WAIVERS = (ROOT / "dashboard_services/pages/waivers_page.py").read_text()
AM_PAGE = (ROOT / "dashboard_services/pages/advanced_metrics_page.py").read_text()
CSS = (ROOT / "static/dashboard.css").read_text()


@pytest.fixture(scope="module")
def body():
    from dashboard_services.pages.waivers_page import build_waivers_body

    return build_waivers_body("sleeper", 2026, "league", {})


def test_no_moves_sentence_rides_the_shared_notice_banner(body):
    assert "wv-cx-notice" in body
    assert (
        '<div class="wv-cx-notice">No moves worth making this week. '
        "Your lineup is set. Below are stashes and holds, not upgrades.</div>"
    ) in body


def test_no_raw_text_directly_inside_a_waivers_group_head(body):
    # Every group head must wrap its content in a styled child
    # (.wv-cx-group-title or .wv-cx-verdict), never a bare text node.
    heads = re.findall(r'class="wv-cx-group-head">\s*([A-Za-z][^<]{3,})', body)
    assert heads == []


def test_claim_and_streaming_heads_use_the_group_title(body):
    assert '<div class="wv-cx-group-title">Your claim order</div>' in body
    assert "streaming plan:" in body
    assert 'wv-cx-group-title">${esc(pl.position)} streaming plan:' in body


def test_notice_banner_is_one_shared_dashboard_css_rule():
    rule = re.search(r"\.wv-cx-notice \{([^}]*)\}", CSS)
    assert rule, "shared .wv-cx-notice rule missing from dashboard.css"
    decls = rule.group(1)
    assert "var(--radius)" in decls
    assert "var(--accent)" in decls
    assert "var(--text)" in decls
    assert "999px" not in decls


def test_optimal_fragment_error_class_actually_has_a_rule():
    # app.js creates div.opt-fragment-error for a failed Lineup fragment
    # load; the class had no CSS rule anywhere, so its sentence and Retry
    # button rendered bare.
    rule = re.search(r"\.opt-fragment-error \{([^}]*)\}", CSS)
    assert rule, ".opt-fragment-error rule missing from dashboard.css"
    assert "var(--radius)" in rule.group(1)
    assert re.search(r"\.opt-fragment-error button \{", CSS)


_RENDERER_BARE_MESSAGES = [
    "Not enough data for power rankings.",
    "Could not build trade suggestions context.",
    "No strong trade partners identified based on positional fit.",
    "No specific trade suggestions generated.",
]


def test_renderer_ai_empty_messages_are_not_bare_paragraphs():
    # The legacy /api/power-rankings and /api/trade-suggestions paths used
    # to return a class-less <p> as their entire HTML. None of the four
    # messages may come back in that bare form.
    for msg in _RENDERER_BARE_MESSAGES:
        assert f"<p>{msg}</p>" not in RENDERER
        assert msg in RENDERER  # copy itself is unchanged, just styled


def test_renderer_ai_empty_state_markup_and_wrap_classes():
    pytest.importorskip("openai")
    from dashboard_services.ai.html_sanitize import sanitize_ai_html
    from dashboard_services.ai.renderer import (
        _ai_empty_state,
        _render_trade_suggestions_fallback,
        _render_trade_suggestions_from_data,
    )

    pr = sanitize_ai_html(_ai_empty_state(
        "Not enough data for power rankings.", "power-rankings-wrap",
    ))
    assert '<div class="power-rankings-wrap">' in pr
    assert '<div class="empty-state is-compact">' in pr
    assert '<p class="empty-state-msg">Not enough data for power rankings.</p>' in pr

    ctx_fail = sanitize_ai_html(_ai_empty_state(
        "Could not build trade suggestions context.", "trade-suggestions-wrap",
    ))
    assert '<div class="trade-suggestions-wrap">' in ctx_fail
    assert "Could not build trade suggestions context." in ctx_fail

    no_sugg = sanitize_ai_html(_render_trade_suggestions_from_data([]))
    assert '<div class="trade-suggestions-wrap">' in no_sugg
    assert '<p class="empty-state-msg">No specific trade suggestions generated.</p>' in no_sugg

    fallback = sanitize_ai_html(_render_trade_suggestions_fallback({}))
    assert '<div class="trade-suggestions-wrap">' in fallback
    assert (
        '<p class="empty-state-msg">No strong trade partners identified '
        "based on positional fit.</p>"
    ) in fallback


def test_empty_state_component_lives_with_the_ai_wrap_rules():
    # Evidence .empty-state actually loads on the receiving surface: it is
    # defined in the same dashboard.css that carries .power-rankings-wrap
    # and .trade-suggestions-wrap, which the non-empty renders rely on.
    assert re.search(r"\.empty-state \{", CSS)
    assert re.search(r"\.empty-state-msg", CSS)
    assert re.search(r"\.power-rankings-wrap \{", CSS)
    assert re.search(r"\.trade-suggestions-wrap \{", CSS)


def test_advanced_metrics_network_error_uses_shared_empty_state():
    # The catch handler used to replace #amEmpty's .empty-state child with
    # a raw sentence inside the unstyled #amEmpty container.
    assert "empty.innerHTML = 'Couldn’t load this metric, network hiccup. '" not in AM_PAGE
    assert '<p class="empty-state-title">Couldn’t load this metric</p>' in AM_PAGE
    assert 'id="amRetryBtn" class="am-empty-relax"' in AM_PAGE
    # The retry wiring still binds by id after the markup change.
    assert "document.getElementById('amRetryBtn')" in AM_PAGE
    assert WAIVERS  # waivers source loaded (guard against a truncated read)
