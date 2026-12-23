from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_recap_prompt_has_natural_record_and_power_rules():
    source = (ROOT / "dashboard_services/ai/weekly_recap.py").read_text()
    assert "Format records naturally as 1-0" in source
    assert "Use % rather than the word percent" in source
    assert "Standings describe what has happened" in source
    assert "Power rank describes how strong a team looks" in source
    assert "rank_gap" in source
    assert "v14_story" in source
    assert "Do not recap the award cards" in source
    # Streak codes must be translated, never copied into prose, and the
    # payload must carry the human wording alongside the code.
    assert "are data codes, never prose" in source
    assert '"3-game win streak"' in source
    assert "streak_label" in source
    assert "_humanize_streak_codes" in source


def test_lineup_selectors_share_one_historical_calculation():
    source = (ROOT / "dashboard_services/recap_calculations.py").read_text()
    app = (ROOT / "app.py").read_text()
    assert '"underperformers": underperformers' in source
    assert '"bench_gems": gems' in source
    assert "build_lineup_analysis(" in app


def test_recap_uses_shared_historical_and_picture_resolvers():
    source = (ROOT / "dashboard_services/pages/recap_page.py").read_text()
    assert 'recap_ctx["df_weekly"] = fin_df' in source
    assert "build_standings_as_of_week(\n        recap_ctx, selected_week, include_team_stats=not _power_is_live)" in source
    assert "power_teams = _power_teams_for(historical_ctx)" in source
    assert "_power_teams_from_team_stats" in source
    assert "team_avatar(_platform, roster, users)" in source
    assert "recap-rank-grid" in source


def test_recap_sections_follow_editorial_order_and_end_with_up_next():
    """The recap moves from the completed week to its forward-looking ending."""
    source = (ROOT / "dashboard_services/pages/recap_page.py").read_text()
    # The assembly is assigned to `body` (a client script is appended
    # before returning) since the generic-body recap rework.
    returned = source.split("    body = ('<main class=\"weekly-recap\">'", 1)[1]
    # Mock board order (2026-12-23): full-width scoreboard and glance,
    # then the main column (Top 3, standings, bench/misses, form, up
    # next) and the rail (efficiency, activity, injuries, story, odds).
    expected = ["week_selector", "scoreboard_html", "glance_html",
                "top3_html", "standings_html", "benchmiss_html",
                "form_html", "up_next_html", "efficiency_html",
                "activity_html", "injuries_html", "story_html",
                "odds_html"]
    positions = [returned.index(item) for item in expected]
    assert positions == sorted(positions)


def test_historical_movement_is_week_capped_and_week_one_safe():
    source = (ROOT / "dashboard_services/pages/recap_page.py").read_text()
    assert "if selected_week > 1:" in source
    assert "build_standings_as_of_week(\n            recap_ctx, selected_week - 1, include_team_stats=not _power_is_live)" in source
    assert "prior_power_teams = _power_teams_for(prior_ctx)" in source
    # Movement renders only when a prior week exists (power card).
    assert 'if prior_power_teams else ""' in source


def test_recap_keeps_preview_entitlements_divisions_and_new_section_names():
    source = (ROOT / "dashboard_services/pages/recap_page.py").read_text()
    for text in ("get_weekly_ai_recap_preview", "get_weekly_ai_recap_teaser",
                 "resolve_divisions", "Week at a Glance", "Weekly Story",
                 "Scoreboard", "Bench Gems", "Missed Opportunities",
                 "Last 3 Form", "Up Next &middot; League"):
        assert text in source


def test_matchup_badges_are_selective_and_do_not_use_fake_upsets():
    from dashboard_services.pages.recap_page import _matchup_badges

    games = [
        {"margin": 1, "w_pts": 100, "l_pts": 99},
        {"margin": 40, "w_pts": 140, "l_pts": 100},
        {"margin": 10, "w_pts": 120, "l_pts": 110},
    ]
    labels = _matchup_badges(games)
    assert len(labels) < len(games)
    assert all(len(badges) <= 2 for badges in labels.values())
    assert all("Upset" not in badge for badges in labels.values() for badge in badges)


def test_mobile_scoreboard_groups_each_matchup_before_its_footer():
    """A matchup owns both teams, its VS cue, badges, result, and navigation."""
    page = (ROOT / "dashboard_services/pages/recap_page.py").read_text()
    css = (ROOT / "static/dashboard.css").read_text()
    markup = page.split('<article class="recap-matchup-row">', 1)[1].split('</article>', 1)[0]

    assert markup.index("recap-matchup-badges") < markup.index("m['winner']")
    assert markup.index("m['winner']") < markup.index("recap-matchup-vs")
    assert markup.index("recap-matchup-vs") < markup.index("m['loser']")
    assert markup.index("m['loser']") < markup.index("recap-matchup-footer")
    assert "recap-matchup-footer" in css
    assert ".weekly-recap .recap-matchup-score { display:none; }" in css
    assert "border-bottom-width:2px" in css


def test_weekly_efficiency_math_order_missing_data_and_ties():
    from dashboard_services.pages.recap_page import _weekly_efficiency_rows

    data = {"by_rid": {
        "3": {"weeks": [{"week": 7, "actual": 90.0, "optimal": 100.0, "eff": 90.0}]},
        "2": {"weeks": [{"week": 7, "actual": 95.0, "optimal": 100.0, "eff": 95.0}]},
        "1": {"weeks": [{"week": 7, "actual": 95.0, "optimal": 100.0, "eff": 95.0}]},
        "4": {"weeks": [{"week": 6, "actual": 10.0, "optimal": 20.0, "eff": 50.0}]},
        "5": {"weeks": [{"week": 7, "actual": 0.0, "optimal": 0.0, "eff": None}]},
    }}

    rows = _weekly_efficiency_rows(data, 7)
    assert [row["rid"] for row in rows] == ["1", "2", "3"]
    assert rows[0]["eff"] == 95.0
    assert rows[0]["missed"] == 5.0
    assert all(row["rid"] not in {"4", "5"} for row in rows)


def test_lineup_efficiency_section_and_share_contract():
    page = (ROOT / "dashboard_services/pages/recap_page.py").read_text()
    js = (ROOT / "static/app.js").read_text()
    returned = page.split("    body = ('<main class=\"weekly-recap\">'", 1)[1]

    assert returned.index("scoreboard_html") < returned.index("glance_html")
    assert returned.index("glance_html") < returned.index("efficiency_html")
    assert '"best_lineup"' in page and '"most_left"' in page
    assert "compute_league_season_efficiency(" in page
    assert page.count("compute_league_season_efficiency(") == 1
    assert "LINEUP EFFICIENCY" in js
    assert "d.best_lineup" in js and "d.most_left" in js
    # Share goes through a preview modal so navigator.share() fires on a fresh
    # user gesture (iOS kills it after the async canvas paint/encode chain).
    assert "openRecapShareModal" in js
    assert "navigator.share({ files: [file]" in js


def test_toughest_bench_uses_legal_points_left_not_raw_bench_points():
    page = (ROOT / "dashboard_services/pages/recap_page.py").read_text()
    season = (ROOT / "dashboard_services/season_efficiency.py").read_text()

    assert 'key=lambda row: (-row["missed"], -row["actual"], row["rid"])' in page
    assert "raw bench" not in page.lower()
    assert "from utils.optimal_lineup import analyze_team_week" in season
    assert "analyze_team_week(matchup_rows, rid, players, slots" in season


def test_mobile_recap_no_longer_depends_on_sidebar_grid():
    page = (ROOT / "dashboard_services/pages/recap_page.py").read_text()
    css = (ROOT / "static/dashboard.css").read_text()
    assert "recap-scoreboard-grid" not in page
    assert "grid-template-columns: repeat(2, minmax(0, 1fr))" in css
    assert ".weekly-recap" in css
    assert "max-width: 1240px" in css
    assert "grid-template-columns:1fr" in css


def test_all_power_ranked_teams_are_rendered():
    source = (ROOT / "dashboard_services/pages/recap_page.py").read_text()
    loop = source.split("for i, p in enumerate(power_teams, 1):", 1)[1].split("power_html =", 1)[0]
    assert "power_rows.append" in loop
    assert "if i not in" not in loop


def test_weekly_story_and_lineup_review_layout_contract():
    """Recap-specific styles keep the story wide and lineup groups content-sized."""
    app = (ROOT / "app.py").read_text()
    css = (ROOT / "static/dashboard.css").read_text()

    assert ".weekly-recap .recap-story > .card { width:100%; max-width:none;" in css
    assert ".weekly-recap .recap-story [data-br-reveal-text] > *" in css
    assert ".weekly-recap .recap-lineup-cols { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); align-items:start; }" in css
    assert ".weekly-recap .rlc-section:nth-child(3) { grid-column:1 / -1; }" in css
    assert "@media (max-width: 1024px)" in css
    assert ".weekly-recap .recap-lineup-cols { display:block; }" in css
    assert ".rlc-section + .rlc-section { border-top:1px solid var(--border); }" in css
    # The lineup-review columns never ran three-up (the scoreboard's
    # own 3-up game grid is a different component).
    assert ".recap-lineup-cols { display:grid; grid-template-columns:repeat(3" not in css

    # Each missed opportunity is emitted as one expandable unit with both
    # players and its own gain, rather than as independently counted rows.
    missed = app.split("    def missed_row(item):", 1)[1].split("    missed_rows =", 1)[0]
    assert "rc-swap-row" in missed
    assert 'swap_player(started, "Started", "loss")' in missed
    assert 'swap_player(reserve, "Benched", "win")' in missed
    assert "Potential gain" in missed
    assert "player_row(" not in missed


def test_lineup_sections_have_independent_accessible_expansion_controls():
    app = (ROOT / "app.py").read_text()
    section = app.split("    def section(title, note, rows):", 1)[1].split("    viewer =", 1)[0]

    assert "rows[:3]" in section and "rows[3:]" in section
    assert "<details class='recap-lineup-more'>" in section
    assert "Show all" in section and "Show less" in section
    assert "<section class='rlc-section'>" in section


def test_gotw_matchup_index_matches_cached_pick_by_roster_ids():
    from dashboard_services.pages.recap_page import _gotw_matchup_index

    matchups = [
        {"w_rid": 10, "l_rid": 20},
        {"w_rid": "30", "l_rid": "40"},
    ]
    # Order-insensitive and int/str-insensitive.
    assert _gotw_matchup_index(matchups, {"roster_ids": ["20", "10"]}) == 0
    assert _gotw_matchup_index(matchups, {"roster_ids": [30, 40]}) == 1
    # No selection, malformed selection, or no matching matchup -> None.
    assert _gotw_matchup_index(matchups, None) is None
    assert _gotw_matchup_index(matchups, {}) is None
    assert _gotw_matchup_index(matchups, {"roster_ids": ["10"]}) is None
    assert _gotw_matchup_index(matchups, {"roster_ids": ["98", "99"]}) is None


def test_scoreboard_highlights_winners_and_chips_gotw():
    """Winners read at a glance: bold winner score, muted loser score, green
    won-by pill, dimmed loser side; the GOTW matchup gets its own chip."""
    source = (ROOT / "dashboard_services/pages/recap_page.py").read_text()
    css = (ROOT / "static/dashboard.css").read_text()

    for token in ("recap-score-w", "recap-score-l", "recap-margin-pill",
                  "recap-team--loser", "recap-badge-gotw", '"GOTW"'):
        assert token in source, token
    for token in (".recap-score-w", ".recap-score-l", ".recap-margin-pill",
                  ".recap-team--loser", ".recap-badge-gotw"):
        assert token in css, token
    # Ties keep the neutral treatment: no winner/loser emphasis, no pill.
    assert "if tied" in source
    # Repo design rule: no pill-shaped buttons (6px chips, not 999px).
    pill_rule = css.split(".recap-margin-pill")[1].split("}")[0]
    assert "999px" not in pill_rule


def test_recap_mock_a_layout_and_mobile_swap_css_contracts():
    """Mock A: rail layout in dashboard.css; missed-opportunity swaps read
    top to bottom on phones (team + gain header row, down arrow, Benched)."""
    css = (ROOT / "static/dashboard.css").read_text()
    assert ".weekly-recap .recap-layout { display:grid; grid-template-columns:minmax(0,1fr) 336px;" in css
    assert ".weekly-recap .recap-rail .recap-eff-grid { grid-template-columns:minmax(0,1fr); }" in css
    assert ".weekly-recap .recap-rail .rc-act-card { grid-template-columns:minmax(0,1fr); }" in css
    assert ".weekly-recap .recap-rail .rc-inj-card { grid-template-columns:minmax(0,1fr); }" in css
    assert 'grid-template-areas:"team gain" "pair pair"' in css
    assert ".weekly-recap .rc-swap-arrow { transform:rotate(90deg); justify-self:start;" in css
