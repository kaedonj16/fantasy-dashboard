"""Week chip selector for the player modal Advanced tab.

The dual-handle slider and the mobile floating panel are gone from the
modal: the Weeks group is a Full Season pill plus W1..W<max> chips sharing
the season-pill template. Chips toggle individually, drag-paint adds or
removes a run, unavailable weeks are disabled, and the selection travels
to the API as a non-contiguous `weeks` set. These are source-contract
tests in the style of test_advanced_metrics_week_range.py.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODAL = (ROOT / "static/player_modal.js").read_text()
CSS = (ROOT / "static/dashboard.css").read_text()
SW = (ROOT / "static/sw.js").read_text()
WEEK_RANGE = (ROOT / "static/week_range.js").read_text()
APP = (ROOT / "static/app.js").read_text()
PAGE = (ROOT / "dashboard_services/pages/advanced_metrics_page.py").read_text()


def test_old_slider_and_mobile_panel_are_gone_from_modal():
    for gone in ("advWkBar", "advWkPanel", "advWkField", "adv-wk-field",
                 "adv-wk-panel", "_advWireWeekPicker", "_advCloseWeekPanel",
                 "adv-week-bar-row", "Updates as you drag"):
        assert gone not in MODAL, gone
    for gone in (".adv-wk-field", ".adv-wk-panel"):
        assert gone not in CSS, gone


def test_shared_week_bar_survives_for_other_surfaces():
    # week_range.js is shared: Compare and the AM page still build bars.
    assert "global._wkBarBuild" in WEEK_RANGE
    assert "_wkBarBuild('cmpWkBar'" in APP
    assert "_wkBarBuild('amWkBar'" in PAGE


def test_chips_share_the_season_pill_template():
    assert 'class="adv-season-pill adv-week-chip' in MODAL
    assert "' data-week=\"' + w + '\"'" in MODAL or 'data-week="' in MODAL
    assert ">W' + w + '</button>" in MODAL
    # One shared template: no chip-specific pill styling of its own.
    chip_rule = re.search(r"\.adv-week-chip\s*\{([^}]*)\}", CSS)
    assert chip_rule is None or "border" not in chip_rule.group(1)


def test_full_season_pill_at_start_of_weeks_row():
    assert 'id="advWeekFullBtn">Full Season</button>' in MODAL
    assert 'class="adv-season-pill adv-week-full-btn' in MODAL
    # Full Season pill renders before the chips inside the same row.
    row = MODAL.index('id="advWeekChips"')
    assert MODAL.index('id="advWeekFullBtn"', row) < MODAL.index("chipsHTML", row)


def test_unavailable_weeks_render_disabled():
    assert "avail ? '' : ' disabled aria-disabled=\"true\"'" in MODAL
    assert ".adv-week-chip:disabled" in CSS
    assert "opacity: 0.38" in CSS


def test_chips_toggle_and_drag_paint():
    assert "chip.addEventListener('pointerdown'" in MODAL
    assert "chip.addEventListener('pointerenter'" in MODAL
    assert "paintMode = sel.has(w) ? 'remove' : 'add'" in MODAL
    assert "window.addEventListener('pointerup'" in MODAL
    # The last selected week cannot be removed (selection never empties).
    assert "sel.has(w) && sel.size > 1" in MODAL


def test_weeks_set_travels_to_both_apis():
    assert "`&weeks=${selectedWeeks.join(',')}`" in MODAL
    assert "function loadAdvancedMetrics(playerId, leagueId, season, weekStart, weekEnd, weeks)" in MODAL
    assert "`&weeks=${_rankWeeks.join(',')}`" in MODAL
    # Cache keys are the URLs themselves, so the week set is in the key.
    assert "const url = `/api/player-advanced-metrics/${encodeURIComponent(playerId)}?_=1${leagueParam}${seasonParam}${weekParam}`;" in MODAL


def test_presets_are_last_3_and_last_5_text_buttons():
    assert 'data-wk-preset="last3">Last 3</button>' in MODAL
    assert 'data-wk-preset="last5">Last 5</button>' in MODAL
    assert 'data-wk-preset="full"' not in MODAL
    preset_rule = re.search(r"\.adv-wk-preset\s*\{([^}]*)\}", CSS)
    assert preset_rule and "background: none" in preset_rule.group(1)
    assert "avail.slice(avail.length - n)" in MODAL


def test_readout_groups_runs_and_counts_weeks():
    assert "function _advGroupWeeksLabel" in MODAL
    assert "parts.join(' + ')" in MODAL
    assert "function _advWeeksReadout" in MODAL
    assert "'Full season" in MODAL and "Weeks '" in MODAL
    assert "id=\"advWeekReadout\"" in MODAL


def test_header_label_shows_grouped_set_not_fake_range():
    label_block = MODAL[MODAL.index("const _respWeeks = (metricsData.weeks"):MODAL.index("} else if (metricsData.week_start != null)")]
    assert "_advGroupWeeksLabel(_respWeeks)" in label_block
    assert "_advIsFullWeekSet(_respWeeks, _availW)" in label_block


def test_full_selection_is_the_no_week_args_load():
    assert "if (_advIsFullWeekSet(sel, avail)) {\n    loadAdvancedMetrics(playerId, leagueId, season);" in MODAL


def test_trends_panel_filters_by_week_set_membership():
    assert "wtWrap.dataset.wkWeeks" in MODAL
    render = MODAL[MODAL.index("function pmWtRender"):]
    render = render[:render.index("function pmToggleWeeklyTrends")]
    assert "wkWeeks.indexOf(Number(w.week)) >= 0" in render


def test_weeks_group_hidden_for_career_and_multi_season():
    assert "if (!isCareer && !isMultiSeason && activeSeason && availableWeeks.length > 0)" in MODAL


def test_in_place_refresh_keeps_painted_metrics():
    assert "_hadPainted" in MODAL
    assert "contentEl.querySelector('.adv-metrics-grid, .pm-adv-empty')" in MODAL


def test_motion_is_reduced_motion_gated():
    assert "@media (prefers-reduced-motion: no-preference)" in CSS
    assert "advChipPop 160ms ease-out" in CSS
    assert "advChipPop 120ms ease-out" in CSS
    assert "advMetricsIn 350ms ease-out" in CSS
    assert "advBarIn 350ms ease-out" in CSS
    assert "translateY(4px)" in CSS


def test_selector_has_no_card_and_chips_wrap_eight_per_row_on_phones():
    ctl = re.search(r"\.adv-time-ctl\s*\{([^}]*)\}", CSS)
    assert ctl and "background" not in ctl.group(1) and "border:" not in ctl.group(1)
    assert "calc((100% - 42px) / 8)" in CSS


def test_sw_cache_bumped():
    from pin_helpers import assert_sw_cache_current

    assert_sw_cache_current(SW)
