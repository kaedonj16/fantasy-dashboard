"""Dashboard ScoreZone CTA banner: slim green live redesign (mock v5).

The old banner was a red wash (rgba(220, 38, 38, .07)) with a red pulsing
dot and a red outline link, which read as an alert and clashed with the
site-wide green live dot. The approved redesign is one slim 40px row:
green dot + LIVE label on the shared --dot-live token, light green tint,
compact filled CTA; pregame keeps the same template in amber with no
pulse. At the 640px phone breakpoint the markup's short message/CTA
variants swap in so the row fits in full with no truncation (the full
strings stay in the DOM, aria-hidden duplicates carry the short copy).
"""
from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_CSS = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
_CRITICAL = (_ROOT / "static" / "critical-home.css").read_text(encoding="utf-8")
_PAGE = (_ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(
    encoding="utf-8"
)


def _block(css: str, selector: str) -> str:
    """Return the body of the first rule whose selector starts with selector."""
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


def _banner_css() -> str:
    start = _CSS.index("Weekly: ScoreZone CTA banner")
    end = _CSS.index("Weekly Hub: ScoreZone entry button")
    return _CSS[start:end]


def _cta_markup() -> str:
    start = _PAGE.index("_rz_cta_html = (")
    end = _PAGE.index(")", _PAGE.index("'</div>'", start))
    return _PAGE[start:end]


# ── Markup: label + full/short variants ─────────────────────────────────────


def test_markup_has_state_label():
    src = _cta_markup()
    assert "weekly-rz-cta-label" in src
    assert '_rz_label = "LIVE"' in _PAGE
    assert '_rz_label = "PREGAME"' in _PAGE


def test_markup_copy_full_and_short_strings():
    src = _cta_markup()
    assert "weekly-rz-cta-full" in src and "weekly-rz-cta-short" in src
    for s in (
        "NFL games are live right now, track your players in real time.",
        "NFL games are live right now.",
        "Watch on ScoreZone",
        "Watch",
        "Kickoff is coming up. Get set to track your players live.",
        "Kickoff soon. Track your players live.",
        "Open ScoreZone",
        "Open",
    ):
        assert s in _PAGE, s


def test_markup_short_variants_are_aria_hidden():
    src = _cta_markup()
    # Both short spans (message + CTA) are visual-only duplicates.
    assert src.count('aria-hidden="true"') == 2
    assert src.count("weekly-rz-cta-short") == 2


# ── CSS: slim green live treatment ──────────────────────────────────────────


def test_banner_is_one_slim_row():
    body = _block(_banner_css(), ".weekly-rz-cta {")
    assert "height: 40px" in body
    assert "padding: 8px 12px" in body
    assert "font-size: 13px" in body


def test_banner_live_surface_is_green_not_red():
    banner = _banner_css()
    body = _block(_banner_css(), ".weekly-rz-cta {")
    assert "color-mix(in srgb, var(--dot-live) 8%, transparent)" in body
    assert "color-mix(in srgb, var(--dot-live) 30%, transparent)" in body
    assert "220, 38, 38" not in banner
    assert "var(--rz-red" not in banner
    assert "999px" not in banner


def test_live_dot_and_label_use_dot_live_token():
    dot = _block(_banner_css(), ".weekly-rz-cta-dot {")
    assert "background: var(--dot-live)" in dot
    assert "animation: br-live-pulse" in dot
    label = _block(_banner_css(), ".weekly-rz-cta-label {")
    assert "color: var(--dot-live)" in label
    assert "letter-spacing: .08em" in label


def test_cta_link_is_filled_navy_light_white_dark():
    link = _block(_banner_css(), ".weekly-rz-cta-link {")
    assert "background: var(--accent)" in link
    assert "padding: 4px 10px" in link
    dark = _block(_banner_css(), ':root[data-theme="dark"] .weekly-rz-cta-link {')
    assert "background: #fff" in dark
    assert "color: #122d4b" in dark


def test_pregame_is_amber_and_never_pulses():
    dot = _block(_banner_css(), ".weekly-rz-cta-pregame .weekly-rz-cta-dot {")
    assert "background: var(--warning, #f59e0b)" in dot
    assert "animation: none" in dot
    label = _block(_banner_css(), ".weekly-rz-cta-pregame .weekly-rz-cta-label {")
    assert "color: #b45309" in label
    tint = _block(_banner_css(), ".weekly-rz-cta-pregame {")
    assert "rgba(245, 158, 11, .08)" in tint


def test_phone_breakpoint_swaps_short_variants():
    body = _block(_banner_css(), ".weekly-rz-cta-short {")
    assert "display: none" in body
    # The banner's phone media block (the one carrying the swap rules):
    # it opens just before the first .weekly-rz-cta-full rule.
    full_at = _CSS.index(".weekly-rz-cta-full")
    start = _CSS.rindex("@media (max-width: 640px)", 0, full_at)
    block = _CSS[start : start + 400]
    assert ".weekly-rz-cta-full" in block and "display: none" in block
    assert ".weekly-rz-cta-short" in block and "display: inline" in block


def test_live_pulse_held_under_reduced_motion():
    # The shared reduced-motion block lists the banner dot among the live
    # pulses it holds at their resting frame.
    i = _CSS.index(".weekly-rz-cta-dot, .weekly-live-badge::before")
    opening = _CSS.rindex("@media (prefers-reduced-motion: reduce)", 0, i)
    assert i - opening < 3000
    assert "animation: none !important" in _CSS[i : i + 600]


def test_critical_css_carries_new_banner_rules():
    assert ".weekly-rz-cta-label" in _CRITICAL
    assert "height:40px" in _CRITICAL
    assert "rgba(220,38,38,.07)" not in _CRITICAL
