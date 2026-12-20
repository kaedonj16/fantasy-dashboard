"""Weekly Hub LIVE badge + matchup-board final scores (2026-12-19).

Badge: on phone the hub's media block zeroed the badge's margin-left, so
its dot glued itself to the "Weekly Hub" title ("Weekly Hub• LIVE"); the
badge also still used the ScoreZone red. It now keeps margin-left: 8px
at every width and reads green on the shared --dot-live token (its dot
is currentColor, so it follows).

Final scores: the higher scorer's player number is no longer greened
(actual scores read in the plain text color, like the team totals;
green stays on the win% bar), and the final number grows to fill the
space the projection stack (number + PROJ label) occupies on live and
pre-game rows: 24px base, 30px at min-width 769px.
"""
from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_CSS = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _block(css: str, selector: str) -> str:
    i = css.index(selector)
    j = css.index("{", i)
    depth, k = 1, j + 1
    while depth:
        if css[k] == "{":
            depth += 1
        elif css[k] == "}":
            depth -= 1
        k += 1
    return css[j + 1 : k - 1]


# ── Weekly LIVE badge ───────────────────────────────────────────────────────


def test_live_badge_is_green_with_spaced_margin():
    body = _block(_CSS, ".weekly-live-badge {")
    assert "color: var(--dot-live)" in body
    assert "margin-left: 8px" in body
    assert "rz-red" not in body
    dot = _block(_CSS, ".weekly-live-badge::before {")
    assert "background: currentColor" in dot


def test_live_badge_phone_override_keeps_margin():
    body = _block(_CSS, ".weekly-hub .weekly-live-badge {")
    assert "margin-left: 8px" in body
    assert "margin-left: 0" not in body


# ── Matchup board numbers ───────────────────────────────────────────────────


def test_higher_scorer_number_is_not_greened():
    win = _block(_CSS, ".mb-a.mb-win {")
    assert "color: var(--text)" in win
    assert "var(--win)" not in win
    final_win = _block(_CSS, ".mb-a.mb-final.mb-win {")
    assert "color: var(--text)" in final_win
    assert "var(--win)" not in final_win


def test_final_score_fills_projection_stack_space():
    final = _block(_CSS, ".mb-a.mb-final {")
    assert "font-size: 24px" in final
    assert "color: var(--text)" in final
    i = _CSS.index("@media (min-width: 769px)", _CSS.index(".mb-a.mb-final {"))
    block = _CSS[i : i + 300]
    assert ".mb-a.mb-final { font-size: 30px; }" in block
    # The projection it replaces keeps its own sizes.
    assert ".mb-a.mb-preproj { font-size: 20px; }" in block
    preproj = _block(_CSS, ".mb-a.mb-preproj {")
    assert "color: var(--text-subtle)" in preproj
