"""ScoreZone No Bar compact stack (Kaedon, 2026-12-24).

The mock-approved No Bar variant, built: the .rz-header title bar is
deleted (the site nav already carries the BR Fantasy Football brand),
everything it showed folds into the scope row's .rz-scope-meta group,
the matchup strip status pill moves inline into team A's row, and the
Director row's Settings button goes gear-only on phones.

These are source contracts; the behavioral side (sticky bar pinning
under the nav, stale badge syncing into the meta group) lives in
tests/scorezone_sticky_spacing_harness.py and
tests/scorezone_stale_harness.mjs.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SZ = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _render_block():
    block = SZ[SZ.index("var scopeRow ="):]
    return block[: block.index("_syncFeed();")]


def _css_block(selector):
    return CSS.split(selector, 1)[1].split("}", 1)[0]


# ── No header in the render ──────────────────────────────────────────────────
def test_render_has_no_header_bar():
    render = _render_block()
    assert 'class="rz-header"' not in render
    assert "rz-brand-name" not in render
    assert "BR ScoreZone" not in render
    # No JS path queries the deleted header anymore.
    assert "querySelector('.rz-header')" not in SZ
    assert "_syncHeaderStuck" not in SZ
    # And no dead header CSS survives.
    assert ".rz-header {" not in CSS
    assert ".rz-header-right {" not in CSS
    assert ".rz-brand-name {" not in CSS
    assert ".rz-brand-dot {" not in CSS


# ── Scope row carries everything the header showed ───────────────────────────
def test_scope_row_meta_carries_header_contents():
    render = _render_block()
    assert 'class="rz-scope-row"' in render
    assert "_renderScopeToggle(true)" in render
    meta = render[render.index('class="rz-scope-meta"'):]
    meta = meta[: meta.index("</div>")]
    # Week chip (brand-week styling), demo pill, demo exit + link,
    # stale badge, delayed-scores chip, live chip: nothing vanished.
    assert 'class="rz-brand-week">Wk ' in meta
    assert "demoPill" in meta
    assert "exitBtn" in meta and "demoLink" in meta
    assert "staleChip" in meta and "sbChip" in meta
    assert "liveChip" in meta
    # The toggle comes before the meta group in the row.
    assert render.index("_renderScopeToggle(true)") < render.index('class="rz-scope-meta"')


def test_scope_row_css_sizes_toggle_to_content():
    row = _css_block(".rz-scope-row {")
    assert "display: flex" in row and "align-items: center" in row
    # In the row context only, the toggle stops flexing full width and
    # its own margins zero out (the wrapper carries the row margin).
    toggle = _css_block(".rz-scope-row .rz-scope-toggle {")
    assert "flex: 0 1 auto" in toggle and "margin: 0" in toggle
    btn = _css_block(".rz-scope-row .rz-scope-btn {")
    assert "flex: 0 0 auto" in btn
    # The popover copy (no row ancestor) keeps the base full-width rule.
    base = _css_block("\n.rz-scope-toggle {")
    assert "margin: 14px 14px 0" in base
    assert "flex: 1" in _css_block("\n.rz-scope-btn {")


def test_meta_group_is_the_single_sync_target():
    # Both in-place updaters target the meta container, and only it.
    assert SZ.count("querySelector('.rz-scope-meta')") == 2  # stale sync + partial update
    stale = SZ[SZ.index("function _syncStaleBadge("):]
    stale = stale[: stale.index("// Patch a mounted panel")]
    assert "querySelector('.rz-scope-meta')" in stale
    partial = SZ[SZ.index("function _partialUpdate("):]
    partial = partial[: partial.index("// Replace hero cards")]
    assert "querySelector('.rz-scope-meta')" in partial
    assert ".rz-header-right" not in SZ


# ── Sticky bar pins under the nav alone ──────────────────────────────────────
def test_sticky_bar_offset_has_no_header_term():
    bar = _css_block(".rz-sticky-bar {\n    position: fixed")
    assert "top: calc(var(--rz-nav-h, 56px) + 6px)" in bar
    assert "--rz-header-h" not in CSS
    bind = SZ[SZ.index("function _bindStickyBar()"):]
    bind = bind[: bind.index("function _momentMediaHtml") if "function _momentMediaHtml" in bind else 2000]
    assert "removeProperty('--rz-header-h')" in bind
    assert "querySelector('.rz-header')" not in bind


# ── Strip pill inline + hero row padding ─────────────────────────────────────
def test_strip_pill_inline_in_first_row():
    hero = SZ.split("function _renderHeroCards()", 1)[1].split(
        "function _renderLeaguesSummary", 1
    )[0]
    item = hero[hero.index("var stripItem"):]
    item = item[: item.index("if (_scope === 'user')")]
    row1 = item[item.index('<div class="rz-mcs-row">'):]
    row1 = row1[: row1.index("</div>")]
    assert "+ pill" in row1  # inside row 1, after team A's score
    pill_css = _css_block(".rz-mcs-pill {")
    assert "position: absolute" not in pill_css


def test_hero_row_top_padding_is_6px():
    row = _css_block(".rz-hero-cards-row {")
    assert "padding: 6px 40px 2px 0" in row
    strip = _css_block(".rz-mc-strip {")
    assert "padding: 6px 12px" in strip


# ── Settings gear-only on phones ─────────────────────────────────────────────
def test_settings_label_hidden_only_on_phones():
    # The button carries a label span + an aria-label (the plain
    # "Settings" fallback in the merged #3980 badge markup), and only
    # the phone block hides the span (desktop keeps the text). The
    # filter badge span is a sibling of the label span, so hiding the
    # label never hides the badge.
    assert 'class="rz-settings-label">Settings</span>' in SZ
    settings_line = [ln for ln in SZ.splitlines() if 'id="rz-settings-btn"' in ln][0]
    assert 'aria-label="' in settings_line and "'Settings'" in settings_line
    assert "filterBadge" in settings_line
    phone = CSS.split("@media (max-width: 640px)", 1)[1]
    hide = phone[phone.index(".rz-ctrl-actions .rz-settings-btn .rz-settings-label"):]
    assert "display: none" in hide.split("}", 1)[0]
    # The base (desktop) settings rule never hides the label.
    base = _css_block("\n.rz-settings-btn {")
    assert "rz-settings-label" not in base
