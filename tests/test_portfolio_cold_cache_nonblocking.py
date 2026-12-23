"""Best-effort portfolio readers must never trigger a cold synchronous league
build on the request path.

Regression guard for the log-observed failures:
  * ``GET /api/portfolio-actions`` blocked ~128s building every league serially
    on a cold cache.
  * ``GET /api/portfolio/matchup`` (one per My Leagues card) triggered the same
    cold build, which the card's 12s client abort always lost to -- so every
    matchup preview card stayed hidden.

The fix: ``get_league_ctx_from_cache`` grows an ``allow_build=False`` mode that
serves last-known-good or nothing and warms the cache in the background; the two
readers use it. Portfolio cards no longer render a matchup band at all, so the
45s poller keys refresh off summary hydration instead of matchup slots.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ctx_cache_helper_has_no_build_mode_and_background_warm():
    source = (ROOT / "app.py").read_text()
    # The keyword-only opt-out exists and never runs the synchronous build path.
    assert "def get_league_ctx_from_cache(" in source
    assert "allow_build: bool = True" in source
    # The public helper is a thin wrapper (Wave 1 rules overlay); the
    # build/cache behavior guarded here lives in the impl it delegates to.
    helper = source.split("def _get_league_ctx_from_cache_impl(")[1].split("\ndef ")[0]
    assert "if not allow_build:" in helper
    assert "_warm_league_ctx_async(" in helper
    # The no-build branch must return before acquiring the build lock.
    nobuild = helper.split("if not allow_build:")[1].split("_acquire_context_lock")[0]
    assert "build_league_context" not in nobuild

    # The background warm is deduplicated and concurrency-bounded so a page with
    # many leagues cannot spawn unbounded cold builds or spike worker memory.
    warm = source.split("def _warm_league_ctx_async(")[1].split("\ndef ")[0]
    assert "_LEAGUE_WARM_INFLIGHT" in warm
    assert "_LEAGUE_WARM_SEM" in warm
    assert "daemon=True" in warm


def test_matchup_endpoint_is_non_blocking_and_signals_pending():
    source = (ROOT / "routes" / "user_pages_bp.py").read_text()
    endpoint = source.split("def api_portfolio_matchup")[1].split("\n@user_pages_bp.route")[0]
    assert "allow_build=False" in endpoint
    # A cold miss is a fast, explicit "poll again", not a blocking build.
    assert '"pending": True' in endpoint


def test_portfolio_actions_skips_cold_leagues():
    source = (ROOT / "routes" / "user_pages_bp.py").read_text()
    # The per-league scan body lives in _scan_actions_league since the
    # 2026-12-22 extraction (api_portfolio_actions' pass loop and the
    # settled-card fragment kick both call it); the cache-only contract
    # is pinned there now.
    fn = source.split("def _scan_actions_league")[1].split("\ndef ")[0]
    assert "allow_build=False" in fn
    # Cold leagues are skipped for this pass rather than built inline.
    assert "if not lctx:" in fn


def test_portfolio_cards_have_matchup_client():
    source = (ROOT / "static" / "app.js").read_text()
    # The score/result band is back on portfolio cards (2026-10-01, reversing
    # #2025 for this portion only): matchup renderer, live-matchup slot, and
    # matchup-aware repolling all return. The 45s poller no longer keys off
    # summary hydration alone.
    assert "renderMatchup" in source
    assert "matchupHtml" in source
    assert "data-lg-live" in source
    assert "if (card.dataset.summaryGood !== 'true') schedule(owner, card)" not in source
