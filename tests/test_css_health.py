"""Guards for static/dashboard.css hygiene.

These don't verify layout (that needs a browser) — they catch two things that
have actually bitten us: dead empty rule blocks, and breakpoint sprawl. Related
components using near-duplicate breakpoints (e.g. one grid switching at 480px,
its sibling at 700px) is what caused several mobile bugs where the two drifted
out of sync. The ratchet below freezes the current number of distinct
max-width breakpoints so new one-off values can't creep in — lower MAX_BREAKPOINTS
as the file is consolidated toward the canonical scale documented at the top of
dashboard.css (480 / 600 / 768 / 900 / 1180). A third guard locks tooltip chrome
to the shared --tooltip-* tokens (advanced-metrics .adv-def-tip).
"""
import os
import re

_CSS_PATH = os.path.join(os.path.dirname(__file__), "..", "static", "dashboard.css")

# Ratchet: the file uses this many distinct max-width @media breakpoints. It may
# only shrink from here — never add another near-duplicate "mobile" width.
MAX_BREAKPOINTS = 12


def _css():
    with open(_CSS_PATH, encoding="utf-8") as fh:
        return fh.read()


def test_no_empty_rule_blocks():
    css = _css()
    empty = re.findall(r"([^{}]+)\{\s*\}", css)
    # Report the offending selectors if any slipped in.
    assert not empty, "empty CSS rule blocks: " + ", ".join(e.strip()[:40] for e in empty)


def test_breakpoint_count_does_not_grow():
    css = _css()
    widths = set()
    for cond in re.findall(r"@media([^{]+)\{", css):
        widths.update(int(w) for w in re.findall(r"max-width:\s*(\d+)px", cond))
    assert len(widths) <= MAX_BREAKPOINTS, (
        f"distinct @media max-width breakpoints grew to {len(widths)} "
        f"(cap {MAX_BREAKPOINTS}). Reuse a canonical breakpoint instead of adding "
        f"a new one. Values: {sorted(widths)}"
    )


def test_tooltip_chrome_uses_shared_tokens():
    """Hover/tap text tooltips must share the advanced-metrics .adv-def-tip chrome.

    The pre-unification [data-tooltip] bubble was a hardcoded #333 chip that
    ignored the theme. Guard the shared tokens and that regression.
    """
    css = _css()
    for token in (
        "--tooltip-bg:",
        "--tooltip-fg:",
        "--tooltip-border:",
        "--tooltip-radius:",
        "--tooltip-pad:",
        "--tooltip-fs:",
        "--tooltip-lh:",
        "--tooltip-shadow:",
    ):
        assert token in css, f"missing tooltip token {token}"
    assert "background: #333" not in css
    wk = re.search(r"\.wk-tip\s*\{([^}]+)\}", css)
    assert wk, "missing .wk-tip rule"
    assert "var(--tooltip-bg)" in wk.group(1)
    assert "background: var(--text)" not in wk.group(1)


def test_discord_logo_inverts_white_in_dark_mode():
    """The Discord PNG is a black glyph. Dark mode must invert it to white.

    The More-sheet row (.br-sheet-icon-img) had size/opacity only, so the logo
    stayed black on the dark sheet. Cover the src selector (pill, sheet,
    contact, banner) and the sheet class itself.
    """
    css = _css()
    assert 'html[data-theme="dark"] img[src*="discord-brands-solid.png"]' in css
    assert "invert(100%)" in css
    sheet = re.search(
        r'html\[data-theme="dark"\]\s+\.br-sheet-icon-img\s*\{([^}]+)\}',
        css,
    )
    assert sheet, "missing dark-mode rule for .br-sheet-icon-img"
    assert "invert(100%)" in sheet.group(1)


def test_hub_alert_strips_share_tone_token():
    """Season-hub status strips (lineup / roster / trade / bench) share one
    --alert-tone so variants recolor instead of forking layout."""
    css = _css()
    assert "border-left: 3px solid #f59e0b" not in css
    shared = re.search(
        r"\.lineup-alert-card\s*,\s*\.trade-window-card\s*,\s*\.bench-check-card\s*\{([^}]+)\}",
        css,
    )
    assert shared, "hub alert strips must share one rule"
    body = shared.group(1)
    assert "--alert-tone:" in body
    assert "var(--warning)" in body
    assert "var(--card)" in body
    assert "linear-gradient" not in body
    rail = re.search(
        r"\.lineup-alert-card::before\s*,\s*\.trade-window-card::before\s*,\s*\.bench-check-card::before\s*\{([^}]+)\}",
        css,
    )
    assert rail, "hub alert strips must share a left rail"
    assert "var(--alert-tone)" in rail.group(1)
    assert ".roster-moves-card" in css
    assert ".trade-window-card.tw-buy" in css
    assert ".bench-check-card.bench-ok" in css
    assert ".bench-check-card.bench-miss" in css
    wl = re.search(r"\.wl-alerts\s*\{([^}]+)\}", css)
    assert wl and "--alert-tone:" in wl.group(1)


def test_rz_tokens_defined_on_root_for_out_of_page_surfaces():
    """Regression: the box-score sheet is appended to document.body (outside
    .rz-page), so the --rz-* tokens must exist on :root, not only .rz-page.
    Without them the sheet rendered transparent with unstyled text."""
    css = _css()
    root_block = re.search(r":root,\s*\.rz-page\s*\{([^}]*)\}", css)
    assert root_block, ":root, .rz-page token block missing"
    for token in ("--rz-card", "--rz-border", "--rz-text", "--rz-muted"):
        assert token in root_block.group(1), f"{token} not defined on :root"


def test_rz_boxscore_sheet_clears_mobile_dock():
    """Regression: the game box-score sheet used z-index 90/91, below the
    mobile dock (.br-tabbar at --z-chrome), so its lower rows slid under the
    dock and the body never scrolled on iOS. The sheet must sit at modal
    level and its body must be a shrinking flex child of the max-height
    column sheet."""
    css = _css()
    sheet = re.search(r"\.rz-bs-sheet\s*\{([^}]*)\}", css)
    assert sheet, ".rz-bs-sheet block missing"
    assert "var(--z-modal)" in sheet.group(1), \
        ".rz-bs-sheet must clear the dock at --z-modal"
    body = re.search(r"\.rz-bs-body\s*\{([^}]*)\}", css)
    assert body, ".rz-bs-body block missing"
    assert "min-height: 0" in body.group(1), \
        ".rz-bs-body needs min-height: 0 to shrink and scroll inside the sheet"
    assert "env(safe-area-inset-bottom)" in body.group(1), \
        ".rz-bs-body bottom padding must clear the home indicator"


def test_drive_bar_dark_chrome_scoped_to_dark_theme():
    """Regression (Kaedon, 2026-10-25): the matchup drive bar painted its
    near-black dark track on LIGHT pages. The shell only ever sets
    data-theme="dark"; light mode removes the attribute, so the old
    :root:not([data-theme="light"]) branch matched light pages too. The dark
    track / red-zone values must be reachable ONLY under [data-theme="dark"],
    and the light track base is the approved slate #edf1f5. Those guards stand.

    Intentional change (Kaedon, 2026-10-30): the bar was redesigned in the
    ScoreZone field board's language (her pick from the field-board artifact),
    superseding treatment B's flat fill. The fill is now a gradient that fades
    from transparent at the goal line to the flat team colour at the ball --
    still no gradient into a black color-mix and no dark drop shadow, which
    were the actual 2026-10-25 complaints.

    Second intentional change (same day): Kaedon found the redesign too
    bulky in line and picked the S1 ultra-slim bar -- a 10px track with the
    end labels outside it and the spot as plain text. The red-zone element
    (.mb-fld-rz) no longer exists at all, so its dark-scoping assertions are
    replaced by a total-absence pin; the track guards below stand."""
    css = _css()
    assert ':root:not([data-theme="light"]) .mb-fld-track' not in css
    assert ':root:not([data-theme="light"]) .mb-fld-rz' not in css
    dark_track = re.search(
        r':root\[data-theme="dark"\]\s+\.mb-fld-track\s*\{([^}]+)\}', css)
    assert dark_track, "dark drive-bar track rule missing"
    assert "#232329" in dark_track.group(1)
    # S1 has no red-zone element: the class is gone from the stylesheet.
    assert ".mb-fld-rz" not in css
    track = re.search(r"\.mb-fld-track\s*\{([^}]+)\}", css)
    assert track, ".mb-fld-track rule missing"
    assert "background: #edf1f5" in track.group(1)
    fill = re.search(r"\.mb-fld-fill\s*\{([^}]+)\}", css)
    assert fill, ".mb-fld-fill rule missing"
    assert "background: var(--mb-tc" in fill.group(1)
    assert "box-shadow" not in fill.group(1)
    # The gradient lives on the directional rules: transparent -> team colour,
    # never into black.
    for cls in (".mb-fld-fill.mb-away", ".mb-fld-fill.mb-home"):
        rule = re.search(re.escape(cls) + r"\s*\{([^}]+)\}", css)
        assert rule, cls + " rule missing"
        assert "linear-gradient" in rule.group(1)
        assert "var(--mb-tc" in rule.group(1)
        assert "#000000" not in rule.group(1)
        assert "box-shadow" not in rule.group(1)


def test_qb_position_chip_stays_bright_blue():
    """The QB position chip is a data color, not brand chrome: #3b82f6 in
    both themes, matching the bright RB/WR/TE badge solids.

    Regression (2026-12-17): the --brand-blue token sweep (1654771d9)
    silently swapped the chip to var(--brand-blue) navy #122d4b, leaving QB
    the only dark position badge. Kaedon ordered it restored; pin the hex
    on every QB chip rule so a future token sweep can't navy it again.
    """
    css = _css()
    for selector in (
        r"\.pos-badge\.QB",
        r"\.nav-search-pos-qb",
        r"\.hp-mb \.pos-badge\.QB",
    ):
        rule = re.search(selector + r"\s*\{([^}]+)\}", css)
        assert rule, selector + " rule missing"
        assert "background: #3b82f6" in rule.group(1), (
            selector + " must stay bright blue #3b82f6, got: " + rule.group(1)
        )
        assert "var(--brand-blue)" not in rule.group(1), (
            selector + " must not use var(--brand-blue) (navy)"
        )
    # Sibling QB chip families that carry their CSS inside page modules:
    # Lineup Lab (waivers page) and the rankings quick-look pill (players
    # page). Same pin: bright blue, never the navy brand token.
    root = os.path.join(os.path.dirname(__file__), "..")
    for rel, selector in (
        ("dashboard_services/pages/waivers_page.py", r"\.wv-lab-pos\.qb"),
        ("dashboard_services/pages/players_page.py", r"\.ql-pospill\.ql-pos-QB"),
    ):
        with open(os.path.join(root, rel), encoding="utf-8") as fh:
            page = fh.read()
        rule = re.search(selector + r"\s*\{([^}]+)\}", page)
        assert rule, selector + " rule missing in " + rel
        assert "background: #3b82f6" in rule.group(1), (
            selector + " must stay bright blue #3b82f6, got: " + rule.group(1)
        )
        assert "var(--brand-blue)" not in rule.group(1), (
            selector + " must not use var(--brand-blue) (navy)"
        )


def test_rz_sync_bar_styles_exist():
    """Regression: the visit-reconcile "updating" bar must exist as a fixed
    top bar with an .on state, an indeterminate creep animation, and a
    reduced-motion fallback."""
    css = _css()
    bar = re.search(r"\.rz-sync-bar\s*\{([^}]*)\}", css)
    assert bar, ".rz-sync-bar block missing"
    assert "position: fixed" in bar.group(1), "sync bar must pin to the viewport"
    assert re.search(r"\.rz-sync-bar\.on\s*\{", css), ".rz-sync-bar.on state missing"
    assert "@keyframes rz-sync-creep" in css, "sync bar creep animation missing"
    assert "prefers-reduced-motion" in css, "sync bar needs a reduced-motion fallback"
