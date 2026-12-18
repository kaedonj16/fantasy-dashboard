"""My Leagues live matchup score: endpoint wiring, gating, and card slot."""

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_live_matchup_endpoint_wired_and_gated():
    source = (ROOT / "routes" / "user_pages_bp.py").read_text()
    assert '@user_pages_bp.route("/api/portfolio/matchup")' in source
    endpoint = source.split("def api_portfolio_matchup")[1].split("\n@user_pages_bp.route")[0]
    # Signed-out visitors get a silent no-op, not an error.
    assert '"live": False' in endpoint
    # Only in-season / playoffs, and never offseason or an unlinked team.
    assert 'season_type' in endpoint
    # Gate must accept the NORMALIZED phase "reg" (get_nfl_state maps Sleeper's
    # "regular" onto off/pre/reg/post) -- a "regular"-only check never matched
    # in-season and hid every card.
    assert '"reg"' in endpoint
    assert '"post"' in endpoint
    assert 'offseason_mode' in endpoint
    assert 'viewer_roster_id' in endpoint
    # A Google-account viewer's team is linked via the account, not a Sleeper
    # session identity, so the roster must be resolved through the account (with a
    # session fallback) -- otherwise every card reads live:false for account users.
    assert 'resolve_account_viewer_for_league' in endpoint
    # The preview is shown all week (pre / live / final), matching the single-
    # league dashboard -- it is NOT suppressed until ~90 min before kickoff.
    assert "_week_scores_visible" not in endpoint
    assert "get_nfl_games_for_week" not in endpoint
    # Totals come from the shared live-total helper, oriented you/opp.
    assert "team_live_totals" in endpoint
    # Win probability from the site-standard model (sim first, analytic
    # fallback, via _site_win_prob_left), only when there's an opponent.
    assert "_site_win_prob_left" in endpoint
    assert '"win_prob": win_prob' in endpoint


def test_live_matchup_backfills_bundle_misses_from_raw_weekly_file():
    """Starters missing from the precomputed bundle (ESPN/Yahoo roster pids, or a
    first paint before hydration) must fall back to the raw weekly projection file
    -- league-scored -- so the card's projection and win bar match the Matchups
    tab instead of zeroing those players. Guards the fix from silent deletion."""
    source = (ROOT / "routes" / "user_pages_bp.py").read_text()
    endpoint = source.split("def api_portfolio_matchup")[1].split("\n@user_pages_bp.route")[0]
    # Same raw-file fallback the full matchup slide uses.
    assert "load_week_projection" in endpoint
    assert "_proj_value_for_pid" in endpoint
    assert "raw_week_map" in endpoint
    # Enrich a copy, never the TTL-cached bundle shared across requests.
    assert "dict(proj_map)" in endpoint


def test_live_matchup_fetch_is_cached_and_current_week_only():
    source = (ROOT / "routes" / "user_pages_bp.py").read_text()
    assert "_LIVE_MATCHUP_CACHE" in source
    assert "_LIVE_MATCHUP_TTL" in source
    # The compute moved into _compute_live_matchups (shared by the synchronous
    # build and the background stale-while-revalidate rebuild); the slice from
    # there to the next route covers the whole fetch path.
    builder = source.split("def _compute_live_matchups")[1].split("\n@user_pages_bp.route")[0]
    # One week's matchup + statuses, not a full-season rebuild.
    assert "build_matchup_preview" in builder
    assert "build_status_for_week" in builder
    assert "week=week" in builder


def test_matchup_status_label():
    pytest.importorskip("flask")
    from routes.user_pages_bp import _matchup_status_label
    from dashboard_services.matchups import (
        STATUS_FINAL, STATUS_IN_PROGRESS, STATUS_NOT_STARTED,
    )

    assert _matchup_status_label({}, []) == "pre"
    assert _matchup_status_label({"a": STATUS_NOT_STARTED, "b": STATUS_NOT_STARTED},
                                 ["a", "b"]) == "pre"
    assert _matchup_status_label({"a": STATUS_IN_PROGRESS, "b": STATUS_NOT_STARTED},
                                 ["a", "b"]) == "in"
    assert _matchup_status_label({"a": STATUS_FINAL, "b": STATUS_NOT_STARTED},
                                 ["a", "b"]) == "in"
    assert _matchup_status_label({"a": STATUS_FINAL, "b": STATUS_FINAL},
                                 ["a", "b"]) == "final"
    # Int pids resolve through the str() fallback.
    assert _matchup_status_label({"7": STATUS_FINAL}, [7]) == "final"


def test_portfolio_card_has_score_result_block_only():
    # Kaedon's 2026-10-01 reversal of #2025, partial: the score/result band is
    # back on Portfolio cards, but the My Matchup / League Scores tabs and
    # RedZone Moments stay out (matchup page / Weekly Hub only).
    source = (ROOT / "app.py").read_text()
    fn = source.split("def build_portfolio_body")[1].split("\ndef ")[0]
    # A per-league slot on valid cards carrying the fetch keys; starts as a
    # content-shaped skeleton so scores don't pop in empty.
    assert "data-lg-live" in fn
    assert "data-platform=" in fn
    assert "data-league-id=" in fn
    assert "pf-lg-live" in fn
    assert "aria-busy='true'" in fn
    assert "pf-live-skel" in fn
    assert "skeleton pf-live-skel-score" in fn
    # The slot sets display:flex, so it needs an explicit [hidden] rule to beat
    # it — hide after fetch when scores aren't live for the week.
    assert ".pf-lg-live[hidden]{display:none;}" in fn
    # Win-probability bar styles are back with the band.
    assert "pf-live-wp" in fn
    client = (ROOT / "static" / "app.js").read_text()
    assert "data.win_prob" in client
    assert "function matchupHtml" in client
    assert "function renderMatchup" in client
    # The kept-out pieces must not ride along inside the portfolio renderer.
    matchup_fn = client.split("function matchupHtml(data)")[1].split("function renderMatchup")[0]
    assert "ls-tabs" not in matchup_fn
    assert "data-ls-tab" not in matchup_fn
    assert "data-rzm-row" not in matchup_fn
    assert "_rzmMaybeLoad" not in client.split("function renderMatchup")[1].split("function destroy")[0]
    assert "_lsWireTabs" not in client.split("function renderMatchup")[1].split("function destroy")[0]
    # Client hydration hits the endpoint, caps concurrency, refreshes live games.
    assert "/api/portfolio/card" in client
    assert "document.hidden" in client
    assert "removeAttribute('aria-busy')" in client
    # Offseason cards do not get a live slot (odds/scores are meaningless there).
    live_block = fn.split("_lg_season_live")[1].split("league_rows +=")[0]
    assert 'lg.get("offseason")' in live_block


def test_live_slot_not_on_pending_or_error_cards():
    source = (ROOT / "app.py").read_text()
    fn = source.split("def build_portfolio_body")[1].split("\ndef ")[0]
    # The ready-card slot markup is emitted once, right before the valid-card
    # markup, so pending and error branches (which `continue` earlier) never
    # render it. (The loading shell uses a different attribute order, and the
    # JS querySelectorAll also references the attribute, hence the exact
    # "data-lg-live aria-busy" match here rather than a bare attribute count.)
    assert fn.count("data-lg-live aria-busy='true'") == 1


def test_final_matchup_card_tuesday_shows_won_by_margin():
    source = (ROOT / "app.py").read_text()
    fn = source.split("def build_portfolio_body")[1].split("\ndef ")[0]
    live_fn = (ROOT / "static" / "app.js").read_text().split("function matchupHtml(data)")[1].split("function renderMatchup")[0]
    # Final scores do not show projections and show W/L/margin.
    assert "WON BY" in live_fn
    assert "LOST BY" in live_fn
    assert "TIED" in live_fn
    assert "data.result" in live_fn
    assert "data.margin" in live_fn
    assert "number(team.score, status === 'final' ? 2 : 1)" in live_fn
    # The status header uses a plain "FINAL" label only when a result is present.
    assert "'Final · Wk '" in live_fn


def test_final_matchup_verdict_banner():
    """Kaedon's pick (mock A, 2026-10-26): a finished matchup leads with a
    solid verdict banner so a win vs a loss reads across the league grid
    without reading the scores."""
    source = (ROOT / "app.py").read_text()
    fn = source.split("def build_portfolio_body")[1].split("\ndef ")[0]
    live_fn = (ROOT / "static" / "app.js").read_text().split("function matchupHtml(data)")[1].split("function renderMatchup")[0]
    # Banner markup: one strip, outcome class, FINAL label left, verdict right.
    assert "pf-live-banner" in live_fn
    assert "' is-win'" in live_fn
    assert "' is-loss'" in live_fn
    assert "' is-tie'" in live_fn
    assert "pf-live-banner-verdict" in live_fn
    assert "pf-live-banner-fin" in live_fn
    # The old small centered result line is gone from the final render.
    assert "pf-live-result" not in live_fn
    # Winner treatment: the winning side carries .win (full-strength, larger
    # score via CSS), a tie lifts both sides, and the grid is flagged final.
    assert "isWin ? ' win' : ''" in live_fn
    assert "result === 'W' || result === 'T'" in live_fn
    assert "result === 'L' || result === 'T'" in live_fn
    assert "pf-live-grid is-final" in live_fn
    # Banner + score CSS lives with the rest of the band styles, no inline
    # styles on the banner element.
    assert ".pf-live-banner{" in fn
    assert ".pf-live-banner.is-win{" in fn
    assert ".pf-live-banner.is-loss{" in fn
    assert ".pf-live-banner.is-tie{" in fn
    assert ".pf-live-banner-verdict{" in fn
    assert ".pf-live-grid.is-final .pf-live-side.win .pf-live-score{" in fn
    assert 'pf-live-banner\\" style=' not in live_fn
    assert '.pf-live-result{' not in fn


def test_matchup_endpoint_fantasy_final_exposes_result_and_margin():
    source = (ROOT / "routes" / "user_pages_bp.py").read_text()
    fn = source.split("def api_portfolio_matchup")[1].split("\n@user_pages_bp.route")[0]
    # Visibility remains bounded to the game window, but fantasy finality (and
    # therefore the result) comes from provider week data, not NFL statuses.
    assert 'ZoneInfo("America/New_York")' in fn
    assert '_finalized_fantasy_week' in fn
    assert 'status = "final" if fantasy_final' in fn
    assert 'team.get("pts_total")' in fn
    assert 'result' in fn
    assert 'margin' in fn
    # Tuesday may use the just-finished week, but completed current-week results
    # are not hidden based on an unrelated wall-clock weekday.
    assert "finalized_week == week - 1 and today.weekday() == 1" in fn
    assert "today.weekday() not in (6, 0, 1)" not in fn
    assert '"live": True' in fn


def test_finalized_fantasy_week_supports_tuesday_rollover():
    pd = pytest.importorskip("pandas")
    from routes.user_pages_bp import _finalized_fantasy_week

    ctx = {"df_weekly": pd.DataFrame([
        {"roster_id": 9, "week": 2, "finalized": True},
        {"roster_id": 9, "week": 3, "finalized": False},
    ])}
    assert _finalized_fantasy_week(ctx, "9", 3) == 2
    assert _finalized_fantasy_week(ctx, "other", 3) is None


def test_finalized_fantasy_week_rederives_from_current_leg():
    """Regression (2026-10-27 screenshot): a league ctx built during the
    Monday-night game (leg still 7) stamps week 7 unfinalized; on Tuesday the
    state has rolled to leg 8 but the cached ctx has not rebuilt, so the
    build-time stamp alone stranded the Josh Allen's Twitter card on a
    Week 8 0.0 preview while every rebuilt league showed FINAL WK 7. The
    current leg must re-derive finalized at read time."""
    pd = pytest.importorskip("pandas")
    from routes.user_pages_bp import _finalized_fantasy_week

    stale_ctx = {"df_weekly": pd.DataFrame([
        {"roster_id": 9, "week": 6, "finalized": True},
        {"roster_id": 9, "week": 7, "finalized": False},
        {"roster_id": 9, "week": 8, "finalized": False},
    ])}
    # The bug, reproduced against the build-time stamp alone: week 6 is two
    # weeks back, outside the one-week fallback guard.
    assert _finalized_fantasy_week(stale_ctx, "9", 8) is None
    # With the current leg, week 7 (< 8) is finalized and week 8 is not.
    assert _finalized_fantasy_week(stale_ctx, "9", 8, current_leg=8) == 7
    # Mid-week, the current week stays unfinalized under its own leg.
    assert _finalized_fantasy_week(stale_ctx, "9", 8, current_leg=7) is None
    assert _finalized_fantasy_week(stale_ctx, "other", 8, current_leg=8) is None


def test_matchup_endpoint_passes_current_leg():
    source = (ROOT / "routes" / "user_pages_bp.py").read_text()
    fn = source.split("def api_portfolio_matchup")[1].split("\n@user_pages_bp.route")[0]
    # The endpoint owns the live NFL state, so it supplies the current leg
    # (the same source service.py stamped the ctx with at build time).
    assert 'nfl_state.get("leg")' in fn
    assert "current_leg=current_leg" in fn


def test_matchup_endpoint_attaches_current_week_receipts_on_tuesday_holdover():
    """Regression (2026-11-17): the Tuesday rollover rewrites the card week
    to last week's final, and the summary proj tile was fed from that same
    payload -- so "This week (proj)" counted last week's finals. The band
    keeps the Tuesday final (Kaedon's pick), but the endpoint must attach
    the current week's slice as `receipts` whenever the rewrite fires."""
    source = (ROOT / "routes" / "user_pages_bp.py").read_text()
    fn = source.split("def api_portfolio_matchup")[1].split("\n@user_pages_bp.route")[0]
    assert "requested_week = week" in fn
    assert "if week != requested_week:" in fn
    assert "_portfolio_week_receipts(" in fn
    assert 'payload["receipts"] = _receipts' in fn
    # The receipts build is for the REQUESTED (current) week, never the
    # rewritten final week.
    assert "season, requested_week, ctx" in fn


def test_receipts_slice_builds_requested_week_projections(monkeypatch):
    import routes.user_pages_bp as bp

    matchups = [{
        "left": {"roster_id": "9", "name": "You FC",
                 "starters": [{"pid": "1", "pos": "QB"}]},
        "right": {"roster_id": "4", "name": "Opp FC",
                  "starters": [{"pid": "2", "pos": "RB"}]},
    }]
    monkeypatch.setattr(
        bp, "_build_live_matchups",
        lambda platform, lid, season, week, ctx: (
            matchups, {}, {"1": 20.0, "2": 11.5}))
    monkeypatch.setattr(
        "utils.utils.load_week_projection", lambda season, week: {})

    out = bp._portfolio_week_receipts(
        "sleeper", "lg1", 2026, 11, {}, "9", current_leg=11)
    assert out["week"] == 11
    assert out["status"] == "pre"
    assert out["you"] == {"name": "You FC", "score": 0.0, "proj": 20.0}
    assert out["opp"] == {"name": "Opp FC", "score": 0.0, "proj": 11.5}
    # No viewer matchup / pending build -> no slice (tile gets no row).
    monkeypatch.setattr(
        bp, "_build_live_matchups",
        lambda platform, lid, season, week, ctx: None)
    assert bp._portfolio_week_receipts(
        "sleeper", "lg1", 2026, 11, {}, "9", current_leg=11) is None


def test_proj_tile_never_counts_a_prior_week_final():
    """The client feeds the proj tile from the `receipts` slice when the
    server attached one, and gates every push on the board (current NFL)
    week, so a prior week's final can never land in the tile."""
    js = (ROOT / "static" / "app.js").read_text()
    apply_fn = js.split("function applyCard(")[1].split("function requestCard(")[0]
    assert "payload.matchup.receipts || payload.matchup" in apply_fn
    assert "window.__pfBoardWeek" in apply_fn
    assert "Number(_rcSrc.week) === _boardWk" in apply_fn
