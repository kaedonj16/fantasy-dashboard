"""Parity guard: guest lite packs must carry the signed-in mobile dock.

Signed-in pages load dashboard.css, whose .br-tabbar is a floating pill.
Guest/public pages load seo_lite.css (and the guest home landing_lite.css),
which carry their own copy of the dock + top-bar shortcut buttons. That copy
drifted once: flush edge-to-edge bar, sky-accent active tab, an inset accent
underline on the indicator, and NO rules at all for .br-top-search /
.br-top-notif (they rendered as full-width white bars). These pins keep the
lite copies matched to dashboard.css so they can't silently drift again.
"""
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DASH = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
LITES = {
    "seo_lite.css": (ROOT / "static" / "seo_lite.css").read_text(encoding="utf-8"),
    "landing_lite.css": (ROOT / "static" / "landing_lite.css").read_text(encoding="utf-8"),
}


def _block(css: str, selector: str) -> str:
    """Return the first declaration block for `selector` (no nesting needed:
    the pinned rules are flat)."""
    start = css.index(selector)
    open_brace = css.index("{", start)
    close_brace = css.index("}", open_brace)
    return css[open_brace + 1:close_brace]


@pytest.mark.parametrize("name", sorted(LITES))
def test_lite_dock_floats_like_signed_in(name):
    css = LITES[name]
    dock = _block(css, ".br-tabbar {")
    for needle in (
        "left: max(16px, env(safe-area-inset-left))",
        "right: max(16px, env(safe-area-inset-right))",
        "bottom: var(--dock-bottom)",
        "border: 1px solid var(--border)",
        "border-radius: 20px",
        "box-shadow: 0 16px 40px rgba(18, 45, 75, .18)",
        "backdrop-filter: blur(14px) saturate(1.5)",
        "background: color-mix(in srgb, var(--bg) 92%, transparent)",
    ):
        assert needle in dock, f"{name} dock missing: {needle}"
        assert needle in DASH, f"dashboard.css no longer carries: {needle}"
    # The old flush bar is gone.
    assert "border-top: 1px solid var(--border)" not in dock
    # Dark-theme border override, same as signed-in.
    assert ':root[data-theme="dark"] .br-tabbar' in css


@pytest.mark.parametrize("name", sorted(LITES))
def test_lite_dock_tokens_match_signed_in(name):
    css = LITES[name]
    for needle in (
        "--dock-bottom: 0px;",
        "--dock-bottom: max(6px, calc(env(safe-area-inset-bottom) - 14px))",
        "--dock-safe-bottom: calc(64px + var(--dock-bottom) + 2px)",
        "--dot-alert: #E24B4A;",
        "--dot-alert: #FF6B69;",
    ):
        assert needle in css, f"{name} missing token: {needle}"
        assert needle in DASH, f"dashboard.css no longer carries: {needle}"
    # The old 56px flush-bar clearance is gone.
    assert "calc(56px + env(safe-area-inset-bottom))" not in css


@pytest.mark.parametrize("name", sorted(LITES))
def test_lite_dock_items_and_active_signal(name):
    css = LITES[name]
    item = _block(css, ".br-tabbar-item {")
    assert "height: 64px" in item
    assert "font-size: 11px" in item
    # One active signal: the gliding pill. Active icon/label stay neutral.
    active = _block(css, ".br-tabbar-item.active {")
    assert "color: var(--text)" in active
    assert "color: var(--accent)" not in active
    more = _block(css, ".br-more-tab.active {")
    assert "color: var(--text)" in more
    assert "color: var(--accent)" not in more


@pytest.mark.parametrize("name", sorted(LITES))
def test_lite_dock_indicator_full_height_no_accent_underline(name):
    css = LITES[name]
    ind = _block(css, ".br-tabbar-ind {")
    assert "bottom: 0" in ind
    assert "env(safe-area-inset-bottom)" not in ind
    pill = _block(css, ".br-tabbar-ind::before {")
    assert "border-radius: 14px" in pill
    assert "color-mix(in srgb, var(--text) 10%, transparent)" in pill
    # The blue underline artifact from the screenshot must never come back.
    assert "inset 0 -2px 0 var(--accent)" not in css


@pytest.mark.parametrize("name", sorted(LITES))
def test_lite_top_bar_shortcut_buttons(name):
    css = LITES[name]
    # Hidden on desktop, like dashboard.css.
    base = _block(css, ".br-top-search,\n.br-top-notif {")
    assert "display: none" in base
    # 38px absolute icon buttons pinned top-right on phones.
    shared = _block(css, ".top-nav.br-mnav .br-top-search,\n    .top-nav.br-mnav .br-top-notif {")
    for needle in (
        "position: absolute",
        "top: 50%",
        "transform: translateY(-50%)",
        "width: 38px",
        "height: 38px",
        "background: transparent",
        "color: var(--text)",
    ):
        assert needle in shared, f"{name} top buttons missing: {needle}"
    assert "right: 12px" in _block(css, ".top-nav.br-mnav .br-top-search {")
    # (Plain substring: the shared rule above also ends in `.br-top-notif {`.)
    assert ".top-nav.br-mnav .br-top-notif {\n        right: 58px;\n    }" in css
    assert "transform: translateY(-50%) scale(.94)" in css
    # Unread dot + count badge ride along.
    dot = _block(css, ".top-nav.br-mnav .br-top-notif-dot {")
    assert "background: var(--dot-alert)" in dot
    assert ".top-nav.br-mnav .br-top-notif .count-badge {" in css
    assert ".count-badge {" in css
    assert ".count-badge[hidden]" in css
    # Logo keeps clear of the absolute buttons.
    assert "padding-right: 100px" in css
