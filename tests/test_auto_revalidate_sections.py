"""Auto (on-open) revalidate is section-only, never a full rebuild.

The first-open auto pass used to call expireLeague -> POST
/api/refresh-league, which sets ``force_refresh`` + the shared bust and
forces a full ``build_league_context`` (7-28s) while the client polled
the whole-ctx freshness probe and fetched the full document. Phase 2's
fast path (_sections_due + background section refresh, cached ctx keeps
serving) only runs on the VALID-cache path, so the auto pass bypassed
it entirely.

Pins:
- POST /api/revalidate-league exists, shares /api/refresh-league's
  authorization helper, and reports {ok, due, cache_ts, sections,
  has_ctx} from ``_revalidate_league_sections``.
- The helper returns ``_sections_due``'s list, calls
  ``get_league_ctx_from_cache`` with ``allow_build=False`` (the kick
  through the existing section machinery), and NEVER sets
  force_refresh, touches the shared bust, clears provider caches or
  page_html, or builds synchronously.
- No cached entry -> due is empty, has_ctx is False, and the helper
  still never forces anything.
- Client: autoRevalidate calls revalidateLeague and never
  expireLeague; doRefresh (manual Refresh Data) still expires.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

import app as appmod  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
ADMIN = (ROOT / "routes" / "internal_bp.py").read_text(encoding="utf-8")
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")

SEASON = 2026


def _auto_block() -> str:
    start = APP_JS.index("async function autoRevalidate()")
    return APP_JS[start:APP_JS.index("window.brMaybeAutoRevalidate", start)]


def _do_refresh_block() -> str:
    start = APP_JS.index("async function doRefresh()")
    return APP_JS[start:APP_JS.index("window.brRefreshLeague = doRefresh;", start)]


# ── Client pins ────────────────────────────────────────────────────────

def test_auto_revalidate_uses_section_revalidate_not_expire():
    auto = _auto_block()
    assert "await revalidateLeague(controller ? controller.signal : undefined)" in auto
    assert "expireLeague(" not in auto
    # Nothing due settles immediately; due sections wait on the probe
    # (2s / 30s / 15 polls) and fetch the document exactly once via the
    # plain fetch, never the old full-build probe variant.
    assert "waitForSectionFreshTs(beforeTs" in auto
    assert "fetchFreshDocument(beforeTs, controller ? controller.signal : undefined, startHref)" in auto
    assert "fetchFreshDocumentWithProbe" not in auto
    # Hook success settles success even without a newer ts: the old
    # fall-through throw is gone from the auto path.
    assert "targeted refresh did not advance the freshness timestamp" not in auto


def test_manual_refresh_still_expires():
    body = _do_refresh_block()
    assert "await expireLeague(controller ? controller.signal : undefined)" in body
    assert "revalidateLeague" not in body


def test_revalidate_league_helper_exists_in_client():
    assert "function revalidateLeague(signal)" in APP_JS
    helper = APP_JS[APP_JS.index("function revalidateLeague(signal)"):
                    APP_JS.index("function canSwapInPlace()")]
    assert "'/api/revalidate-league'" in helper
    assert "method: 'POST'" in helper


def test_section_probe_wait_is_bounded():
    assert "var SECTION_PROBE_INTERVAL_MS = 2000;" in APP_JS
    assert "var SECTION_PROBE_BUDGET_MS = 30000;" in APP_JS
    assert "var SECTION_PROBE_MAX_POLLS = 15;" in APP_JS
    assert "function waitForSectionFreshTs(beforeTs, signal)" in APP_JS


# ── Server pins ────────────────────────────────────────────────────────

def test_revalidate_route_exists_with_shared_auth():
    assert '"/api/revalidate-league"' in ADMIN
    route = ADMIN[ADMIN.index("def api_revalidate_league"):]
    route = route[: route.index("@internal_bp.route", 10)]
    assert "_refresh_league_authorized(" in route
    assert "_revalidate_league_sections(platform, league_id, season)" in route
    assert '"30 per minute"' in ADMIN[ADMIN.index('"/api/revalidate-league"') - 200:
                                      ADMIN.index("def api_revalidate_league")]
    # The endpoint itself must not do any of the expire's destructive
    # steps; those stay exclusive to api_refresh_league (prose mentions
    # in the docstring are not writes).
    assert '["force_refresh"]' not in route
    assert "_touch_league_bust" not in route
    assert "clear_league_provider_cache" not in route
    assert "clear_espn_league_caches" not in route


def test_helper_never_force_expires_source_pin():
    helper = APP_PY[APP_PY.index("def _revalidate_league_sections"):]
    helper = helper[: helper.index("\ndef get_page_html_from_cache")]
    assert "allow_build=False" in helper
    assert "_sections_due(entry, ctx)" in helper
    # No force_refresh assignment / marker write (the docstring's prose
    # mention is not a write).
    assert '["force_refresh"]' not in helper
    assert "['force_refresh']" not in helper
    # Direct destructive calls must not appear in the helper body.
    assert "_touch_league_bust(" not in helper
    assert "clear_league_provider_cache" not in helper
    assert "build_league_context(" not in helper
    assert '["page_html"]' not in helper and "['page_html']" not in helper


# ── Helper behaviour ───────────────────────────────────────────────────

@pytest.fixture()
def seeded_entry(monkeypatch):
    league_id = "Lreval1"
    key = appmod._cache_key("sleeper", SEASON, league_id)
    ctx = {
        "platform": "sleeper", "league_id": league_id,
        "resolved_league_id": league_id, "season": SEASON,
        "current_week": 10, "rosters": [],
    }
    ts = time.time() - 1000
    entry = {
        "ctx": ctx, "ts": ts,
        "page_html": {"dashboard": (ts, "<old/>")},
        "section_ts": {"scores": ts, "core": ts},
    }
    appmod.DASHBOARD_CACHE[key] = entry
    yield league_id, key, entry
    appmod.DASHBOARD_CACHE.pop(key, None)


def _forbid(monkeypatch, name):
    def _boom(*a, **k):
        raise AssertionError(f"{name} must not be called by section revalidate")
    monkeypatch.setattr(appmod, name, _boom)


def test_helper_returns_due_and_kicks_allow_build_false(seeded_entry, monkeypatch):
    league_id, key, entry = seeded_entry
    calls = []

    def _fake_get(p, l, s, allow_build=True):
        calls.append((p, l, s, allow_build))
        return entry["ctx"]

    monkeypatch.setattr(appmod, "get_league_ctx_from_cache", _fake_get)
    monkeypatch.setattr(appmod, "_sections_due", lambda e, c, now=None: ["scores", "weekly"])
    _forbid(monkeypatch, "_touch_league_bust")
    _forbid(monkeypatch, "build_league_context")

    out = appmod._revalidate_league_sections("sleeper", league_id, SEASON)
    assert out["due"] == ["scores", "weekly"]
    assert out["has_ctx"] is True
    assert out["cache_ts"] == int(entry["ts"] * 1000)
    assert out["sections"] == {"scores": int(entry["ts"] * 1000),
                                "core": int(entry["ts"] * 1000)}
    # Exactly one kick, through the cache-only path.
    assert calls == [("sleeper", league_id, SEASON, False)]
    # Nothing was force-expired or cleared.
    assert "force_refresh" not in entry
    assert entry["page_html"] == {"dashboard": (entry["ts"], "<old/>")}


def test_helper_without_entry_returns_empty_and_never_forces(monkeypatch):
    league_id = "LrevalMissing"
    key = appmod._cache_key("sleeper", SEASON, league_id)
    appmod.DASHBOARD_CACHE.pop(key, None)
    calls = []

    def _fake_get(p, l, s, allow_build=True):
        calls.append((p, l, s, allow_build))
        return {}

    monkeypatch.setattr(appmod, "get_league_ctx_from_cache", _fake_get)
    _forbid(monkeypatch, "_touch_league_bust")
    _forbid(monkeypatch, "build_league_context")

    out = appmod._revalidate_league_sections("sleeper", league_id, SEASON)
    assert out == {"due": [], "cache_ts": 0, "sections": {}, "has_ctx": False}
    assert calls == [("sleeper", league_id, SEASON, False)]
    assert key not in appmod.DASHBOARD_CACHE


def test_helper_fails_soft_when_kick_raises(seeded_entry, monkeypatch):
    league_id, key, entry = seeded_entry

    def _boom(*a, **k):
        raise RuntimeError("kick exploded")

    monkeypatch.setattr(appmod, "get_league_ctx_from_cache", _boom)
    monkeypatch.setattr(appmod, "_sections_due", lambda e, c, now=None: ["core"])
    out = appmod._revalidate_league_sections("sleeper", league_id, SEASON)
    assert out["due"] == ["core"]
    assert out["has_ctx"] is True
    assert "force_refresh" not in entry


# ── Endpoint behaviour ─────────────────────────────────────────────────

def _client_as_viewer(league_id):
    client = appmod.app.test_client()
    with client.session_transaction() as sess:
        sess["last_league_id"] = league_id
    return client


def test_endpoint_reports_helper_result_and_preserves_entry(seeded_entry, monkeypatch):
    league_id, key, entry = seeded_entry
    calls = []

    def _fake_get(p, l, s, allow_build=True):
        calls.append((p, l, s, allow_build))
        return entry["ctx"]

    monkeypatch.setattr(appmod, "get_league_ctx_from_cache", _fake_get)
    monkeypatch.setattr(appmod, "_sections_due", lambda e, c, now=None: ["scores"])
    _forbid(monkeypatch, "_touch_league_bust")
    _forbid(monkeypatch, "_warm_league_ctx_async")

    client = _client_as_viewer(league_id)
    res = client.post(
        "/api/revalidate-league",
        json={"platform": "sleeper", "season": SEASON, "league_id": league_id},
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["ok"] is True
    assert body["due"] == ["scores"]
    assert body["has_ctx"] is True
    assert body["cache_ts"] == int(entry["ts"] * 1000)
    assert body["sections"]["scores"] == int(entry["ts"] * 1000)
    assert calls == [("sleeper", league_id, SEASON, False)]
    # The expire's destructive steps never happened.
    assert "force_refresh" not in appmod.DASHBOARD_CACHE[key]
    assert appmod.DASHBOARD_CACHE[key]["page_html"] == {
        "dashboard": (entry["ts"], "<old/>")}


def test_endpoint_requires_authorization(seeded_entry):
    league_id, _key, _entry = seeded_entry
    client = appmod.app.test_client()  # no session: not viewing, not a member
    res = client.post(
        "/api/revalidate-league",
        json={"platform": "sleeper", "season": SEASON, "league_id": league_id},
    )
    assert res.status_code in (400, 403)


def test_endpoint_requires_league_id():
    client = appmod.app.test_client()
    res = client.post("/api/revalidate-league", json={"platform": "sleeper"})
    assert res.status_code == 400
