"""Settings menu / notification bell mutual exclusion + settings CSS.

Kaedon (2026-12-21, screenshot): the settings menu's CSS needed a pass
(the Opening league label rendered muted gray and its control rendered
as a plain white field, the theme options were three loose bordered
boxes, the section headings sat 2px off the row inset, and the Switch
league row was boxed by a doubled divider), and opening the settings
menu then tapping the notification bell (or vice versa) left BOTH
panels open, because each toggle stopPropagation()s its click and the
two panels kept independent open state.

The mutual exclusion goes through each panel's own closer, exposed as
window.brCloseSettingsDropdown / window.brCloseChangelogDropdown, so
the other panel's isDropdownOpen state and aria-expanded stay in sync
(hiding the other panel's element directly would desync its toggle:
the next tap on its button would "close" an already-closed panel).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_JS = (ROOT / "static" / "app.js").read_text()
CSS = (ROOT / "static" / "dashboard.css").read_text()


def _rule(selector: str) -> str:
    at = CSS.index(selector + " {")
    return CSS[at:CSS.index("}", at)]


def test_bell_and_gear_close_each_other_through_own_closers():
    # Each panel exposes its own closer for the other panel to call.
    assert "window.brCloseChangelogDropdown = closeDropdown;" in APP_JS
    assert "window.brCloseSettingsDropdown = closeDropdown;" in APP_JS
    # Opening the bell closes Settings; opening Settings closes the bell.
    assert "if (window.brCloseSettingsDropdown) window.brCloseSettingsDropdown();" in APP_JS
    assert "if (isDropdownOpen && window.brCloseChangelogDropdown) window.brCloseChangelogDropdown();" in APP_JS


def test_settings_heading_aligns_with_row_inset():
    heading = _rule(".settings-menu-heading")
    assert "padding: 12px 16px 4px" in heading


def test_switch_league_row_not_boxed_by_double_divider():
    # The League heading already separates the group; no settings-scoped
    # ls-toggle rule may add its own border-top hairline on top of it.
    import re
    for m in re.finditer(r"\.settings-dropdown \.ls-toggle \{([^}]*)\}", CSS):
        assert "border-top" not in m.group(1)


def test_theme_picker_is_one_row():
    # The segmented control shares the icon's row; the redundant
    # "Theme: X" text label is not rendered (initDarkMode still
    # updates its text in the DOM, and the radiogroup aria-label
    # names the row).
    picker = _rule(".settings-theme-picker")
    assert "flex-wrap: nowrap" in picker
    label = _rule(".settings-theme-picker .theme-text")
    assert "display: none" in label
    options = _rule(".settings-theme-picker .settings-theme-options")
    assert "flex: 1" in options


def test_switch_league_current_name_uses_leftover_space():
    cur = _rule(".settings-dropdown .ls-toggle-cur")
    assert "max-width: none" in cur
    assert "min-width: 0" in cur
