"""ScoreZone Moments section is collapsible (Kaedon, 2026-12-24).

Expanded by default, the Moments header on the ScoreZone page is a
toggle button; collapsing hides the rail (header + count stay), and
the choice persists per league+scope via the existing prefs pattern
(localStorage key 'moments-collapsed' through _prefsKey/_savePrefs).
The behavioral rail rendering lives in
tests/scorezone_moments_any_clip_harness.mjs (extended with the
expanded/collapsed cases), which this file runs.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _rail_fn():
    start = SCOREZONE_JS.index("function _momentsRailHtml")
    end = SCOREZONE_JS.index("function _dynAfterRender")
    return SCOREZONE_JS[start:end]


def test_moments_state_defaults_expanded_and_persists():
    assert "var _momentsCollapsed = false" in SCOREZONE_JS
    # Loaded and saved through the shared prefs machinery, keyed per
    # league+scope like My Team / Big Plays.
    assert "_prefsKey('moments-collapsed')" in SCOREZONE_JS
    load = SCOREZONE_JS.split("function _loadPrefs()")[1].split("function _savePrefs()")[0]
    assert "moments-collapsed" in load and "_momentsCollapsed = true" in load
    save = SCOREZONE_JS.split("function _savePrefs()")[1].split("\n  }")[0]
    assert "moments-collapsed" in save and "_momentsCollapsed ? '1' : '0'" in save


def test_rail_header_is_a_toggle_button():
    rail = _rail_fn()
    assert 'data-moments-toggle' in rail
    assert 'class="rz-moments-rail-head"' in rail
    assert 'aria-expanded="' in rail
    # Collapsed renders the header only: no rail row, count stays.
    assert "is-collapsed" in rail
    assert "rz-moments-rail-count" in rail and "items.length" in rail
    # Harnesses eval this block without _momentsCollapsed in scope, so
    # the read must stay defensive.
    assert "typeof _momentsCollapsed !== 'undefined'" in rail


def test_toggle_handler_is_delegated_and_in_place():
    assert "[data-moments-toggle]" in SCOREZONE_JS
    handler = SCOREZONE_JS.split("[data-moments-toggle]")[1].split("data-rail-close")[0]
    assert "_momentsCollapsed = !_momentsCollapsed" in handler
    assert "_savePrefs()" in handler
    # Collapsing with a rail clip open closes that clip first.
    assert "_openClipSurface === 'rail'" in handler and "_closeRailClip()" in handler
    # Only the moments wrap is rebuilt, in place.
    assert "_momentsRailHtml()" in handler and "replaceWith" in handler
    # The toggle is handled before the rail-card handler.
    click_block = SCOREZONE_JS.split("root.addEventListener('click'")[1]
    assert click_block.index("data-moments-toggle") < click_block.index("data-rail-card")


def test_moments_head_css_present_and_no_banned_radius():
    assert ".rz-moments-rail-head {" in CSS
    head = CSS.split(".rz-moments-rail-head {", 1)[1].split("}", 1)[0]
    assert "width: 100%" in head and "cursor: pointer" in head
    assert ".rz-moments-rail-count {" in CSS
    assert ".rz-moments-rail-chev" in CSS and "rotate(180deg)" in CSS
    assert ".rz-moments-rail-wrap.is-collapsed" in CSS
    # Wrap spacing is pinned by the spacing harness: unchanged.
    wrap = CSS.rsplit(".rz-moments-rail-wrap {", 1)[1].split("}", 1)[0]
    assert "margin: 2px 12px 0" in wrap
    assert "border-radius: 999px" not in CSS


def test_moments_collapsible_harness_passes():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for the JS moments harness")
    harness = ROOT / "tests" / "scorezone_moments_any_clip_harness.mjs"
    proc = subprocess.run(
        [node, str(harness)], capture_output=True, text=True, cwd=str(ROOT)
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
