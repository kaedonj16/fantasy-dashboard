"""Week chip selector for the player modal Advanced tab.

The dual-handle slider and the mobile floating panel are gone from the
modal: the Weeks group is a Full Season pill plus small numbers-only
chips (1..W<max>) sharing the season-pill template, with the inline
WEEKS label and the readout/presets right-aligned (the meta wraps to
its own line when the row cannot fit at the modal's real inner width).
Chips toggle
individually, drag-paint adds or removes a run, unavailable weeks are
disabled, and the selection travels to the API as a non-contiguous
`weeks` set. These are source-contract tests in the style of
test_advanced_metrics_week_range.py.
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
    # Numbers-only chips (no W prefix -- the WEEKS label carries it), with
    # an aria-label spelling the week for assistive tech.
    assert '\' aria-label="Week \' + w + \'">\' + w + \'</button>\'' in MODAL
    assert ">W' + w + '</button>" not in MODAL
    # One shared template: the chip rule only shrinks the pill (padding /
    # font / min-width) -- no border/background of its own.
    chip_rule = re.search(r"\.adv-week-chip\s*\{([^}]*)\}", CSS)
    assert chip_rule is not None
    assert "border" not in chip_rule.group(1)
    assert "padding: 1px 6px" in chip_rule.group(1)
    assert "font-size: 12px" in chip_rule.group(1)
    assert "min-width: 24px" in chip_rule.group(1)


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


def test_bars_slide_from_previous_width_never_repaint_from_zero():
    # No from-zero bar keyframe anywhere in the update path.
    assert "advBarIn" not in CSS
    assert "#advancedMetricsContent.adv-metrics-in .pm-comp-bar" not in CSS
    # Bars carry a stable per-metric key so widths survive the re-render.
    assert "data-metric-key=" in MODAL
    # The update path captures painted widths BEFORE replacing content and
    # slides each bar from the captured width to its target.
    assert "function _pmAdvCaptureBarWidths" in MODAL
    assert "function _pmAdvSlideBars" in MODAL
    assert "_pmAdvCaptureBarWidths(contentEl)" in MODAL
    assert "_pmAdvSlideBars(contentEl, _prevBarW)" in MODAL
    slide = MODAL[MODAL.index("function _pmAdvSlideBars"):MODAL.index("function _pmAdvAnimateIn")]
    assert "bar.style.transition = 'none'" in slide
    assert "bar.style.width = prev[k]" in slide
    assert "width 350ms ease-out" in slide
    assert "prefers-reduced-motion: reduce" in slide
    # Capture happens before the innerHTML swap in the render sites.
    site = MODAL.index("const _prevBarW = _pmAdvCaptureBarWidths(contentEl);")
    assert site < MODAL.index("contentEl.innerHTML = buildAdvancedMetricsHTML", site)


def test_selector_has_no_card_and_chips_wrap_eight_per_row_on_phones():
    ctl = re.search(r"\.adv-time-ctl\s*\{([^}]*)\}", CSS)
    assert ctl and "background" not in ctl.group(1) and "border:" not in ctl.group(1)
    assert "calc((100% - 28px) / 8)" in CSS


def test_selector_is_compact_inline_labels_one_spacing_rhythm():
    # Labels sit inline left of their row, not stacked above it.
    group = re.search(r"\.adv-time-group\s*\{([^}]*)\}", CSS)
    assert group and "flex-direction: row" in group.group(1)
    label = re.search(r"\.adv-time-label\s*\{([^}]*)\}", CSS)
    assert label and "flex: 0 0 48px" in label.group(1)
    # One 7px rhythm between the two groups; the season pills' own
    # margin-bottom must not stack on top of it.
    ctl = re.search(r"\.adv-time-ctl\s*\{([^}]*)\}", CSS)
    assert ctl and "gap: 7px" in ctl.group(1)
    pills = re.search(r"\.adv-time-group \.adv-metrics-season-pills\s*\{([^}]*)\}", CSS)
    assert pills and "margin-bottom: 0" in pills.group(1)
    # Chips wrap inside their own container and the readout/presets meta
    # is right-aligned; when the full set cannot share one line at the
    # modal's real inner width, the meta wraps below instead of
    # overlapping the last chips (see the wrap contract test below).
    chips = re.search(r"\.adv-week-chips\s*\{([^}]*)\}", CSS)
    assert chips and "flex-wrap: wrap" in chips.group(1) and "gap: 4px" in chips.group(1)
    meta = re.search(r"\.adv-week-meta\s*\{([^}]*)\}", CSS)
    assert meta and "margin-left: auto" in meta.group(1)


def test_exactly_one_full_season_control_and_readout_is_plain_text():
    # The Full Season pill in the Weeks row is the only full-season click.
    assert MODAL.count('id="advWeekFullBtn"') == 1
    assert 'data-wk-preset="full"' not in MODAL
    # The readout is a plain span: no handler, no button.
    assert '<span class="adv-week-readout" id="advWeekReadout">' in MODAL
    # Presets are wired from the meta block they live in.
    assert "document.getElementById('advWeekMeta')" in MODAL
    assert 'id="advWeekMeta"' in MODAL


def test_selector_wraps_so_meta_never_overlaps_chips():
    # Regression (#4036 follow-up): measured against the modal's real
    # inner width (900px modal - 2x28px body padding = 844px; 788px left
    # for the Weeks row after the label), Full Season + 16 chips + the
    # meta block need ~812px. With nowrap rows the chips could not
    # shrink (flex: 0 0 auto pills) and the fixed meta painted over the
    # last chips. Every level of the row must wrap instead.
    group = re.search(r"\.adv-time-group\s*\{([^}]*)\}", CSS)
    assert group and "flex-wrap: wrap" in group.group(1)
    chips = re.search(r"\.adv-week-chips\s*\{([^}]*)\}", CSS)
    assert chips and "flex-wrap: wrap" in chips.group(1)
    assert "flex: 1 1 auto" in chips.group(1) and "min-width: 0" in chips.group(1)
    # The meta stays a fixed-size block: right-aligned via margin-left,
    # so when it wraps it lands on its own line, never on the chips.
    meta = re.search(r"\.adv-week-meta\s*\{([^}]*)\}", CSS)
    assert meta and "flex: 0 0 auto" in meta.group(1)
    assert "margin-left: auto" in meta.group(1)
    # Season pills wrap cleanly inside the time group too: no nowrap
    # hidden-scroll region clipping the last year.
    pills = re.search(r"\.adv-time-group \.adv-metrics-season-pills\s*\{([^}]*)\}", CSS)
    assert pills and "flex-wrap: wrap" in pills.group(1)
    assert "overflow-x" not in pills.group(1) and "nowrap" not in pills.group(1)


def test_sw_cache_bumped():
    from pin_helpers import assert_sw_cache_current

    assert_sw_cache_current(SW)
