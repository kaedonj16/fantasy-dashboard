"""ScoreZone Settings button: active-filter badge (Kaedon, 2026-12-24).

His play log looked out of sync because a filter was active, but with
the Settings popover closed nothing on the Settings button showed a
filter was on inside it. The button now carries a count badge built
from the SAME helper the popover's Filter toggle uses, so the two
surfaces can never disagree.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SZ = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _fn(name, next_name):
    seg = SZ[SZ.index("function %s" % name):]
    return seg[: seg.index("function %s" % next_name)]


def _css_rule(selector):
    start = CSS.index(selector + " {")
    end = CSS.index("}", start)
    return CSS[start:end]


def test_filter_count_is_one_shared_helper():
    helper = _fn("_activeFilterCount()", "_renderFilterChips()")
    # Exactly the rostered/pos/stat definition, nothing else counted:
    # nfl is visible on the board, My Team / Big Plays show their own
    # active state beside Settings.
    assert "['rostered','pos','stat']" in helper
    assert "_filters[k] !== 'all'" in helper
    for not_counted in ("nfl", "_myTeamOnly", "_bigPlaysOnly", "_heroMid"):
        assert not_counted not in helper, not_counted


def test_both_surfaces_read_the_shared_helper():
    chips = _fn("_renderFilterChips()", "_posHtml")
    assert "var activeCount = _activeFilterCount();" in chips
    assert "'⊞ Filter (' + activeCount + ')'" in chips
    ctrl = _fn("_dirControlHtml()", "_settingsPopoverHtml()")
    assert "var filterCount = _activeFilterCount();" in ctrl
    # The old inline count definition is gone (no duplicated logic).
    assert SZ.count("['rostered','pos','stat'].filter") == 1


def test_settings_button_renders_badge_only_when_filters_active():
    ctrl = _fn("_dirControlHtml()", "_settingsPopoverHtml()")
    assert 'id="rz-settings-btn"' in ctrl
    # Badge markup exists, gated on the count, after the Settings label.
    assert '<span class="rz-tab-badge rz-filter-badge" aria-hidden="true">' in ctrl
    assert "filterCount\n      ?" in ctrl or "filterCount ?" in ctrl or "filterCount\r\n      ?" in ctrl
    btn = ctrl[ctrl.index('id="rz-settings-btn"'):]
    # The label span carries the rz-settings-label class since the No
    # Bar compact stack (it is what the phone CSS hides for the
    # gear-only button); the badge still renders after it.
    assert btn.index('<span class="rz-settings-label">Settings</span>') < btn.index("+ filterBadge +")
    # Accessible name announces the active filters; visible text unchanged.
    assert 'aria-label="' in ctrl and 'Settings, ' in ctrl
    assert "' filter' : ' filters'" in ctrl or "' filter'" in ctrl
    assert '<span class="rz-settings-label">Settings</span>' in ctrl


def test_filter_badge_css_is_sky_not_red():
    rule = _css_rule(".rz-tab-badge.rz-filter-badge")
    assert "background: #38bdf8" in rule
    assert "color: #122d4b" in rule
    # Red stays reserved for the unread badge / negatives / errors.
    base = _css_rule(".rz-tab-badge")
    assert "background: var(--rz-red)" in base
    assert "border-radius: var(--radius)" in base
    assert "999px" not in rule


def test_no_banned_pill_radius_anywhere():
    assert "border-radius: 999px" not in CSS
