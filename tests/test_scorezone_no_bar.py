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


# ── Strip live dot gutter + hero row padding ─────────────────────────────────
def test_strip_live_is_a_dot_in_a_fixed_gutter_not_a_pill():
    # Kaedon 2026-12-28 (mock Option B): the live pill is gone from the
    # strip. A live card shows one 8px dot in a fixed-width gutter left
    # of the score column; every card renders the gutter so the score
    # columns align. Final / Leg / To play keep their inline pill.
    hero = SZ.split("function _renderHeroCards()", 1)[1].split(
        "function _renderLeaguesSummary", 1
    )[0]
    item = hero[hero.index("var stripItem"):]
    item = item[: item.index("if (_scope === 'user')")]
    # No live pill: pillCls starts at final (the strip root's own
    # is-live card class is a different thing and stays).
    assert "var pillCls = ms.state === 'final'" in item
    assert ".rz-mcs-pill.is-live" not in CSS
    # The dot is the site's shared live dot, decorative only (the
    # aria-label from _matchupAria still announces live status).
    assert "var liveDot = ms.state === 'live'" in item
    assert '<span class="rz-live-dot-sm" aria-hidden="true"></span>' in item
    assert "_matchupAria(nameA, ptsA, nameB, ptsB, ms)" in item
    assert "', live: '" in SZ  # _matchupAria still announces live status
    # Gutter sits between the names column and the scores column, and
    # is fixed-width so non-live cards reserve the same space.
    assert item.index("rz-mcs-main") < item.index("rz-mcs-gutter") < item.index("rz-mcs-scores")
    gutter_css = _css_block(".rz-mcs-gutter {")
    assert "flex: 0 0 8px" in gutter_css
    # The pulse is the site's existing one, spec unchanged.
    dot_css = _css_block(".rz-live-dot-sm {")
    assert "width: 8px" in dot_css and "height: 8px" in dot_css
    assert "background: var(--dot-live)" in dot_css
    assert "animation: br-live-pulse 1.6s ease-out infinite" in dot_css
    pulse = CSS.split("@keyframes br-live-pulse {", 1)[1][:300]
    assert "0 0 0 7px" in pulse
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
