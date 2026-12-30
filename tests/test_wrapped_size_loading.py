"""Season Wrapped stage size + first-open loading overlay (2026-12-30).

Kaedon: the Season deck opened far bigger than every other deck, with
its chrome (progress bar, share / pause / close) inset and overlapping
the slide header, and clicking "View Your Recap" showed nothing at all
until the lazy fetch returned and the deck popped in.

Fixes pinned here:
- the season stage uses the shared --wrap-w / --wrap-h portrait
  geometry (460px) the chrome is positioned from, no 680px / 840px
  season override;
- the shared launcher bootstrap inserts a loading overlay into the
  mount before the fetch starts, removes it on success (the deck
  markup replaces the mount content) and on final failure, and a
  close-click cancel keeps a late fetch result from opening the deck;
- the public share bootstrap still transforms cleanly and carries no
  launcher / loading code.
"""
import re
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from dashboard_services.pages import history_page as H  # noqa: E402

CSS = (Path(__file__).resolve().parent.parent
       / "static" / "dashboard.css").read_text(encoding="utf-8")


def _season_stage_block():
    m = re.search(
        r"@media \(min-width: 768px\) \{\s*\.wrapped-overlay-season "
        r"\.wrapped-stage \{(?P<body>.*?)\}\s*\}",
        CSS, re.S)
    assert m, "season stage desktop rule not found"
    return m.group("body")


# ── Fix 1: season stage geometry ─────────────────────────────────────

def test_season_stage_uses_shared_wrap_vars():
    body = _season_stage_block()
    assert "width: var(--wrap-w);" in body
    assert "height: var(--wrap-h);" in body


def test_season_stage_oversize_override_gone():
    body = _season_stage_block()
    assert "680px" not in body
    assert "840px" not in body
    assert "88vh" not in body and "88dvh" not in body


def test_season_desktop_head_clears_chrome_band():
    # The generic desktop Timo pad is 64px, which puts the season
    # slides' mono head row inside the 44-82px control band so its
    # spans run under the share/link/pause and close buttons. The
    # season scope restores the 92px pad on desktop, after the 64px
    # rule so it wins at equal specificity.
    season_rule = (".wrapped-overlay-season .wrapped-stage "
                   ".wrapped-slide.wrapped-timo {\n"
                   "        padding-top: calc(env(safe-area-inset-top) + 92px);")
    assert season_rule in CSS
    generic_rule = ("    .wrapped-overlay .wrapped-stage "
                    ".wrapped-slide.wrapped-timo {\n"
                    "        padding-top: calc(env(safe-area-inset-top) + 64px);")
    assert generic_rule in CSS
    assert CSS.index(season_rule) > CSS.index(generic_rule)


def test_loading_overlay_css_present_and_token_sized():
    assert ".wrapped-loading-stage" in CSS
    assert ".wrapped-loading-spinner" in CSS
    assert ".wrapped-loading-close" in CSS
    # Spinner reuses the launcher spin keyframes.
    spinner = re.search(r"\.wrapped-loading-spinner \{(?P<body>.*?)\}",
                        CSS, re.S)
    assert spinner and "wrapLaunchSpin" in spinner.group("body")
    # Banned pill radius stays banned file-wide.
    assert "border-radius: 999px" not in CSS


# ── Fix 2: bootstrap loading overlay ─────────────────────────────────

def test_bootstrap_inserts_loading_overlay_before_fetch():
    js = H._wrapped_bootstrap_js("wrapped")
    assert "wrapped-loading-overlay" in js
    assert "wrapped-loading-close" in js
    assert "Building your story" in js
    # The overlay is appended before the first fetch attempt runs.
    assert js.index("mount.appendChild(loadEl)") < js.index("tryFetch();")


def test_bootstrap_loading_cancel_and_failure_paths():
    js = H._wrapped_bootstrap_js("wrapped")
    # Close-click cancels and removes the overlay.
    assert "cancelled = true;" in js
    assert "removeLoading();" in js
    # A late fetch result must not open the deck after cancel.
    assert "if (cancelled) return;" in js
    # Final failure removes the overlay and keeps the existing toast.
    fail = js[js.index("function fail()"):]
    assert "removeLoading();" in fail
    assert "Could not load the story" in fail


def test_bootstrap_loading_overlay_is_namespaced_by_mount():
    # The overlay rides the per-launcher mount, so every namespace
    # (season / weekly / myseason) gets it from the shared bootstrap.
    for ns in ("wrapped", "weekly-wrapped", "myseason"):
        js = H._wrapped_bootstrap_js(ns)
        assert f"getElementById('{ns}Launch')" in js
        assert "mount.appendChild(loadEl)" in js


def test_public_bootstrap_unaffected_by_loading_overlay():
    pub = H._wrapped_public_bootstrap_js("wrapped")
    assert "Building your story" not in pub
    assert "wrapped-loading-overlay" not in pub
    assert "launch.addEventListener" not in pub
    assert "var launch = null;" in pub
    assert "openWrapped();" in pub
