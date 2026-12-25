"""Live indicators are green site-wide (Kaedon, 2026-12-20).

PR #3834 greened the dashboard live banner + Weekly Hub LIVE badge; this
sweep finishes the job: every remaining live-state visual that used the
ScoreZone red token or a hard-coded red now uses the shared green tokens
(--rz-live / --dot-live). Red stays where it means something else:
negative plays/deltas, losing/opp markers, TD markers and the field
red-zone area.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
RZ = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
WAIVERS = (ROOT / "dashboard_services" / "pages" / "waivers_page.py").read_text(
    encoding="utf-8"
)

RED_BITS = ("rz-red", "#dc2626", "#f87171", "#fca5a5", "220, 38, 38", "var(--loss)")


def _block(selector: str) -> str:
    """First rule block for an exact selector in dashboard.css."""
    for opener in (selector + " {", selector + "{"):
        if opener in CSS:
            start = CSS.index(opener)
            return CSS[start : CSS.index("}", start)]
    raise AssertionError(f"selector not found: {selector}")


def test_live_token_is_the_established_green():
    # --rz-live already existed for pill status / live dots; the sweep
    # reuses it (and --dot-live) instead of inventing a new green.
    assert "--rz-live: #16a34a;" in CSS
    assert "--rz-live: #4ade80;" in CSS
    assert "--rz-live-soft: color-mix(in srgb, var(--rz-live)" in CSS


def test_scorezone_live_selectors_use_green():
    green = ("var(--rz-live)", "var(--dot-live)")
    for selector in (
        # .rz-brand-dot.is-live is gone with the header bar (No Bar,
        # 2026-12-24); the live chip's .rz-nav-dot carries the header's
        # live state now and is covered by the animations suite.
        ".rz-live-chip",
        ".rz-mc-dot",
        ".rz-mch-live",
        ".rz-lb-live",
        ".rz-meta-game.live",
        ".rz-player-pts.live-pts",
        ".rz-mt-sum-live",
        ".rz-mt-live",
        ".rz-mt-pts.live-pts",
        ".rz-mc-status.live",
        ".rz-fh-dot",
        ".rz-pm-status.live",
        ".hp-rz .rz-meta-game.live",
        ".hp-rz .rz-player-pts.live-pts",
    ):
        block = _block(selector)
        assert any(g in block for g in green), selector
        for red in RED_BITS:
            assert red not in block, (selector, red)


def test_live_row_and_badge_tints_use_green():
    assert "var(--dot-live) 4%" in _block(".rz-mt-row.is-live")
    assert "var(--dot-live)" in _block(".ls-status.is-live")
    for selector in (".path-live-dot", ".path-live-tag", ".path-live-chip"):
        block = _block(selector)
        assert "var(--dot-live)" in block, selector
        assert "#dc2626" not in block, selector


def test_nav_and_weekly_live_states_use_green():
    assert "background: var(--dot-live)" in _block(
        ".nav-pill-dropdown-item .rz-nav-dot"
    )
    pulse = CSS.split("@keyframes rz-nav-live-pulse {", 1)[1].split("}", 1)[0]
    assert "var(--dot-live)" in pulse and "#dc2626" not in pulse
    glow = CSS.split("@keyframes nav-scorezone-glow {", 1)[1][:300]
    assert "var(--dot-live)" in glow and "220, 38, 38" not in glow
    assert "color: var(--dot-live)" in _block(".weekly-rz-btn-live")
    assert "background: var(--dot-live)" in _block(".weekly-rz-btn-dot")
    tab = CSS.split("@keyframes pm-rz-tab-pulse {", 1)[1][:200]
    assert "var(--dot-live)" in tab and "#dc2626" not in tab


def test_js_and_page_builder_live_labels_use_green():
    assert 'style="color:var(--dot-live)">LIVE</span>' in RZ
    assert "#fca5a5" not in RZ
    assert ".wv-lab-live-badge { background: var(--dot-live);" in WAIVERS
    assert ".wv-lab-live-chip { background: var(--dot-live);" in WAIVERS


def test_pregame_amber_is_untouched():
    assert "color: #b45309" in _block(".rz-live-chip.rz-pregame-chip")
    assert "background: #ca8a04" in _block(
        ".rz-live-chip.rz-pregame-chip .rz-nav-dot"
    )
    cta = _block(".weekly-rz-cta-pregame .weekly-rz-cta-dot")
    assert "var(--warning" in cta


def test_non_live_reds_stay_red():
    # Negative plays / deltas keep the red token.
    assert "var(--rz-red)" in _block(".rz-event-yd.neg")
    assert "var(--rz-red)" in _block(".rz-event-delta.neg")
    assert "var(--rz-red)" in _block(".rz-event-contributor strong.neg")
    assert "var(--rz-red)" in _block(".rz-pm-lpts.neg")
    # Losing side of the advantage bar keeps red.
    assert "var(--rz-red)" in _block(".rz-adv-fill.losing")
    # The field red-zone area keeps its red tint.
    assert "var(--rz-red-soft" in _block(".rz-field-rz")
    # The ScoreZone brand pill itself is unchanged (not a live indicator).
    assert "#dc2626" in _block(".nav-pill-scorezone")
