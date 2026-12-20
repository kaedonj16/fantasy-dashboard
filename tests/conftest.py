"""Shared pytest fixtures.

The pure unit tests here run with just the stdlib + a couple of light deps, so
this file must NOT import Flask/pandas/app at module load — otherwise collecting
the pure suite under a minimal interpreter would error. Everything heavy is
imported lazily inside fixtures, and integration modules gate themselves with
``pytest.importorskip("flask")`` so they simply skip when the full stack isn't
installed (see scripts/dev_setup.sh to create a venv that has it).
"""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def forbid_paid_nfl_provider(monkeypatch):
    """Fail fast if any code path attempts the retired paid hostname."""
    try:
        import requests
    except ImportError:
        yield
        return
    original = requests.sessions.Session.request

    def guarded(session, method, url, *args, **kwargs):
        lowered = str(url).lower()
        if "tank01-nfl-live-in-game-real-time-statistics-nfl.p.rapidapi.com" in lowered:
            pytest.fail(f"retired Tank01 outbound request attempted: {url}")
        # CI must be deterministic and must not spend repeated timeout budgets
        # on public ESPN. Tests that exercise fetching monkeypatch Session.get
        # with captured payloads, which bypasses this network-only guard.
        if any(host in lowered for host in (
            "site.api.espn.com", "site.web.api.espn.com", "cdn.espn.com",
        )):
            raise requests.ConnectionError(f"live ESPN request blocked in tests: {url}")
        return original(session, method, url, *args, **kwargs)

    monkeypatch.setattr(requests.sessions.Session, "request", guarded)
    yield


@pytest.fixture(autouse=True)
def _no_sleeper_week_backfill_network(monkeypatch, request):
    """Keep the runtime Sleeper week-file backfill offline in tests.

    app._ensure_sleeper_week_files downloads missing completed-week files over
    real HTTP. In the suite that makes modal/page renders hit the network and
    leaves real files on disk, which then pollute later tests that stub the
    league snapshot but read the on-disk file (e.g. the pre-kickoff board
    tests). Neutralize it everywhere except its own test module, which stubs
    the network layer and exercises the real helper.
    """
    if "test_sleeper_week_ensure" in getattr(request.module, "__name__", ""):
        return
    if not request.node.get_closest_marker("integration"):
        return
    try:
        import app as appmod
    except Exception:
        return
    if getattr(appmod, "_ensure_sleeper_week_files", None) is None:
        return
    monkeypatch.setattr(appmod, "_ensure_sleeper_week_files", lambda season: None)

# Files that import Flask/pandas/app belong in the full-stack CI job, not the
# pure-Python lint job. Auto-marked below so `pytest -m integration` / `-m
# "not integration"` can split the suite without annotating every module.
_STACK_HINTS = (
    'importorskip("flask")',
    "importorskip('flask')",
    'importorskip("pandas")',
    "importorskip('pandas')",
)
_APP_IMPORT = re.compile(r"(?m)^\s*(import app\b|from app import)")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: needs Flask/pandas (CI full-stack job)",
    )


def pytest_collection_modifyitems(config, items):
    cache: dict[str, bool] = {}

    def needs_stack(path: str) -> bool:
        if path not in cache:
            try:
                text = Path(path).read_text(encoding="utf-8")
            except OSError:
                cache[path] = False
            else:
                cache[path] = any(h in text for h in _STACK_HINTS) or bool(
                    _APP_IMPORT.search(text)
                )
        return cache[path]

    mark = pytest.mark.integration
    for item in items:
        path = str(getattr(item, "path", None) or item.fspath)
        if "offline_client" in getattr(item, "fixturenames", ()) or needs_stack(path):
            item.add_marker(mark)


@pytest.fixture
def offline_client(monkeypatch):
    """A Flask test client wired to render offline.

    Every Sleeper HTTP call funnels through dashboard_services.api.fetch_json,
    which otherwise blocks for up to 25s x 3 retries per call in a sandbox with
    no outbound access. Patch it to return canned NFL state (and empty for
    everything else, so features degrade instead of hanging). Game-data
    helpers still used ``SESSION.get`` directly and were hitting the network (HTTP 401
    plus a raise) on every dashboard render — stub those too. Short-circuit the
    once-a-day background build. This lets tour/mock routes and any page that
    doesn't need live league data render in-process.
    """
    pytest.importorskip("flask")

    import dashboard_services.api as api
    import dashboard_services.nfl_game_data as nfl_game_data

    def _fake_fetch_json(path, timeout=25, retries=3):
        if path == "/state/nfl":
            return {
                "season": "2026", "week": 0, "leg": 0,
                "season_type": "off", "display_week": 1,
                "season_start_date": "2026-09-10",
            }
        return {}

    monkeypatch.setattr(api, "fetch_json", _fake_fetch_json)
    # get_nfl_state is @ttl_cache(ttl=900) process-wide: a state an earlier
    # test cached (e.g. a regular-season state fetched through its own
    # fetch_json stub) would be served instead of this fixture's offseason
    # stub, and the offseason state fetched here would likewise leak into
    # later tests. Clear on setup AND teardown so the stub is the only
    # source while this fixture is active and nothing outlives it.
    api.get_nfl_state.clear_cache()
    # Same leak pattern for the players_bp response caches (metric-ranks /
    # advanced-trend payloads and the value-history route LRU): they are
    # process-wide dicts, so a payload one test cached under a
    # (player, season, PRO) key would be served to a later test whose
    # monkeypatched readers must decide the response (this is exactly how
    # test_ranks_endpoint_keeps_pro_for_pro's cached 4034/2025 payload
    # starved test_ranks_endpoint_merges_value_bounds of its VORP bounds).
    # Clear on setup AND teardown, like get_nfl_state above.
    import routes.players_bp as _players_bp
    _players_bp._METRICS_RESPONSE_CACHE.clear()
    _players_bp._VALUE_HISTORY_ROUTE_CACHE.clear()
    # Same leak pattern for the portfolio card endpoint's per-account
    # league-resolution memo (5s TTL, process-wide): a membership list one
    # test resolved for an account would be served to a later test whose
    # monkeypatched resolver must decide the response. Clear both sides.
    import routes.user_pages_bp as _user_pages_bp
    _user_pages_bp._ACCOUNT_LEAGUES_MEMO.clear()
    # Game data is not Sleeper: fetch_json doesn't cover these. HTTP 401 used to
    # raise out of get_nfl_games_for_week_raw and add seconds to every page.
    monkeypatch.setattr(api, "get_nfl_games_for_week_raw", lambda *a, **k: [])
    monkeypatch.setattr(api, "get_nfl_scores_for_date", lambda *a, **k: {})
    # ESPN NFL is the shared game-data backend. Keep page
    # rendering fully offline as promised by this fixture, including callers
    # that import the new service directly rather than through api.py.
    monkeypatch.setattr(nfl_game_data, "_request_json", lambda *a, **k: {})
    monkeypatch.setattr(nfl_game_data, "scoreboard_for_date", lambda *a, **k: {})
    monkeypatch.setattr(nfl_game_data, "games_for_week", lambda *a, **k: [])
    monkeypatch.setattr(nfl_game_data, "boxscore_for_game", lambda *a, **k: {})

    import app
    # Skip the per-request daily-build hook (it calls get_nfl_state + heavy work).
    monkeypatch.setattr(app, "daily_completed", _dt.date.today(), raising=False)
    # Tour/offline pages pin NFL state to offseason; don't let the on-disk
    # Week 1 schedule flip them to in-season when tests run during the opener.
    monkeypatch.setattr(app, "_regular_season_week_with_games", lambda *a, **k: None)
    app.app.config["TESTING"] = True
    with app.app.test_client() as client:
        try:
            yield client
        finally:
            api.get_nfl_state.clear_cache()
            _players_bp._METRICS_RESPONSE_CACHE.clear()
            _players_bp._VALUE_HISTORY_ROUTE_CACHE.clear()
            _user_pages_bp._ACCOUNT_LEAGUES_MEMO.clear()
