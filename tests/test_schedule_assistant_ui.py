from pathlib import Path


SOURCE = Path("dashboard_services/pages/schedule_page.py").read_text()


def test_range_presets_and_manual_sync_are_derived_from_ranges():
    assert 'class="sched-view-toggle sched-presets" role="group" aria-label="Schedule range presets"' in SOURCE
    # Presets are the shared League / My Team component: they carry
    # sched-view-btn and no distinct preset styling of their own.
    assert 'class="sched-view-btn sched-preset-btn"' in SOURCE
    css = Path("static/dashboard.css").read_text()
    assert ".sched-preset-btn {\n    padding" not in css
    assert 'id="schedRosPreset"' in SOURCE
    assert "applyPreset(CFG.startWeek, CFG.playoffEnd)" in SOURCE
    assert "applyPreset(1, CFG.maxWeek)" in SOURCE
    assert "applyPreset(CFG.playoffStart, CFG.playoffEnd)" in SOURCE
    assert "wkStart === CFG.startWeek && wkEnd === CFG.playoffEnd" in SOURCE
    assert "wkStart === 1 && wkEnd === CFG.maxWeek" in SOURCE
    assert "syncPresetBtns();" in SOURCE
    assert "for (var w = 1; w <= CFG.maxWeek; w++)" in SOURCE


def test_mobile_range_row_stays_on_one_line():
    # The preset segment and the slim week selects share one row at
    # phone widths: no wrap, segment buttons shrink their padding, and
    # the week selects sit off to the right of the segment.
    css = Path("static/dashboard.css").read_text()
    assert ".sched-presets" in css
    assert ".sched-presets .sched-view-btn" in css
    assert ".sched-week-range .sched-select" in css
    assert ".sched-week-selects" in css
    phone = css.split("@media (max-width: 640px)", 1)[1]
    assert ".sched-week-range {\n        gap: 6px;\n        flex-wrap: nowrap;" in phone


def test_tooltips_explain_metric_seasons_weights_and_not_projection():
    assert "Ease ranks the selected schedule" in SOURCE
    assert "This is not ' + r.name + '’s projected score" in SOURCE
    assert "Early-season ratings blend" in SOURCE
    assert "currentWeight" in SOURCE and "previousWeight" in SOURCE
    assert "Ease is the 0 to 100 score for the selected range" in SOURCE


def test_unavailable_values_are_not_rendered_as_zero():
    assert "c.adjusted_percent != null" in SOURCE


def test_scope_toggle_and_position_pills():
    assert 'data-view="league"' in SOURCE
    assert 'data-view="myteam"' in SOURCE
    # No All pill: tapping the active pill clears it, and no selection
    # means all positions.
    assert 'data-pos="all"' not in SOURCE
    assert "rankPos = (pos === rankPos) ? 'all' : pos;" in SOURCE
    assert 'data-pos="QB"' in SOURCE
    # The custom player list is gone: no search/add input, no bye banner.
    assert "schedAddInput" not in SOURCE
    assert "Bye Outlook" not in SOURCE


def test_week_by_week_columns_and_adj_avg_at_both_widths():
    # Rank | Player | Ease | Adj Avg, then the week columns. Next 3 /
    # Playoffs stay gone, and the separate phone cards stay gone. Adj Avg
    # is a normal scrolling column on desktop and pins beside the player
    # column at <=768px (where Ease hides, it is the summary in view).
    assert '<th class="sched-th srk-th-ease">' in SOURCE
    assert '<th class="sched-th srk-th-adjavg">Adj Avg' in SOURCE
    assert "Average percentage by which the selected defenses increase or suppress" in SOURCE
    assert "srk-adjavg" in SOURCE and "r.adjusted_avg_percent" in SOURCE
    assert '<th class="sched-th">Next 3</th>' not in SOURCE
    assert '<th class="sched-th">Playoffs</th>' not in SOURCE
    assert "srk-mcard" not in SOURCE
    assert "schedRankingsCards" not in SOURCE
    assert "n3Rank" not in SOURCE and "poRank" not in SOURCE
    css = Path("static/dashboard.css").read_text()
    assert ".srk-th-adjavg" in css and ".srk-band-adjavg" in css
    # Nothing hides the column on desktop any more.
    assert ".srk-th-adjavg,\n.srk-adjavg,\n.srk-band-adjavg {\n    display: none;\n}" not in css
    # Pinning exists only inside the phone block.
    phone = css.split("@media (max-width: 768px)", 1)[1]
    assert ".schedule-card .srk-adjavg" in phone
    assert "left: 208px" in phone


def test_legend_has_one_info_tooltip_not_two():
    # The legend carried two identical info icons side by side (one for
    # ease, one for the data source). They are one button now, with the
    # source copy folded into the same tooltip.
    assert 'aria-label="About ease and the rating data"' in SOURCE
    assert 'aria-label="About ease"' not in SOURCE
    assert 'aria-label="Seasonal rating data source"' not in SOURCE
    assert "Bye weeks are excluded. __SOURCE_COPY__" in SOURCE
    assert SOURCE.count("fa-circle-info") == 1


def test_week_headers_sort_by_that_weeks_matchup():
    # Week headers are buttons carrying their week; clicking orders rows
    # by that week's adjusted % (higher = easier), a repeat click flips
    # direction, and byes / missing cells always land last.
    assert "var sortWeek    = null;" in SOURCE
    assert "data-sort-week=\"' + w + '\"" in SOURCE
    assert "function weekVal(m)" in SOURCE
    assert "cells[i].week === sortWeek" in SOURCE
    assert "cells[i].bye || cells[i].adjusted_percent == null" in SOURCE
    assert "if (va == null && vb != null) return 1;" in SOURCE
    assert "return hardFirst ? va - vb : vb - va;" in SOURCE
    assert "if (sortWeek === w) { hardFirst = !hardFirst; }" in SOURCE
    assert "else { sortWeek = w; hardFirst = false; }" in SOURCE
    # The active week is marked, the sort button names it, and the
    # Rank / Ease headers clear back to the range sort.
    assert "srk-th-sorted" in SOURCE
    assert "' &middot; Wk ' + sortWeek" in SOURCE
    assert 'data-sort-range="1"' in SOURCE
    assert "if (rgBtn && sortWeek != null) { sortWeek = null; render(); }" in SOURCE
    # Changing the week range clears a week sort that may no longer exist.
    assert "sortWeek = null;\n        mainCache = {};" in SOURCE
    css = Path("static/dashboard.css").read_text()
    assert ".srk-wk-sort" in css and ".srk-th-sorted" in css


def test_player_cell_spacing_is_a_flex_gap_not_flush_badges():
    # The player cell is one flex row (pos pill, name, team code, roster
    # badge). The badge carried no margin at all, so it rendered flush
    # against the team code ("LAR" + "YOURS" as one blob). The cell's
    # flex gap now owns all the spacing, and the shared inner margins
    # that would double it up are zeroed inside the cell.
    css = Path("static/dashboard.css").read_text()
    pcell = css.split(".srk-pcell {", 1)[1].split("}", 1)[0]
    assert "display: inline-flex;" in pcell
    assert "gap: 6px;" in pcell
    assert ".srk-pcell .sched-pos {\n    margin-right: 0;\n}" in css
    assert ".srk-pcell .sched-nfl {\n    margin-left: 0;\n}" in css
    # The phone override must not re-add a margin on top of the gap.
    assert ".schedule-card .sched-nfl {\n        flex-shrink: 0;\n        font-size: 11px;\n        margin-left: 0;\n    }" in css


def test_band_spacer_splits_so_ease_hiding_cannot_shift_the_band():
    # Rank+Player spacer is its own pinned cell; the Ease spacer hides with
    # the Ease column on phones, and the Adj Avg spacer shows only where
    # its column shows, instead of shifting the Playoffs band.
    assert '<th colspan="2" class="srk-band-pin"></th><th class="srk-band-ease"></th><th class="srk-band-adjavg"></th>' in SOURCE
    css = Path("static/dashboard.css").read_text()
    assert ".srk-band .srk-band-pin" in css
    assert ".schedule-card .srk-ease-cell" in css


def test_header_season_is_substituted_not_a_literal_placeholder():
    # The shell is a plain string (not an f-string): "{season}" rendered
    # verbatim in the page subtitle. It must use the __SEASON__ token,
    # replaced with the real season like __SOURCE_COPY__.
    assert "{season} season" not in SOURCE
    assert "__SEASON__ season" in SOURCE
    assert 'shell.replace("__SEASON__", str(season))' in SOURCE
