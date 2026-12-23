"""Dec 22 slow-surface audit, draft caches batch:

1. /api/draft-playoff-odds mock-board sim (fixed seed 5000/1234) is
   deterministic per board, so its exact result is cached (in-process +
   Redis shared tier) keyed by a hash of the whole ctx.
2. adp_service's segment functions (Draft Database ADP) get the same
   600s cache + single-flight pattern as fetch_crawler_adp.
3. /api/draft/detect's default path gets a 45s per-worker cache (only
   history=1 was cached before), so the dashboard countdown tick stops
   re-hitting the provider.
"""
from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("flask")

import dashboard_services.db as dbmod
from dashboard_services import adp_service
from routes import draft_api_bp as bp


@pytest.fixture(autouse=True)
def _cold_caches():
    bp._board_sim_cache.clear()
    bp._detect_default_cache.clear()
    bp._detect_history_cache.clear()
    adp_service._SEGMENT_CACHE.clear()
    yield
    bp._board_sim_cache.clear()
    bp._detect_default_cache.clear()
    bp._detect_history_cache.clear()
    adp_service._SEGMENT_CACHE.clear()


# ── 1. Board playoff sim cache ──────────────────────────────────────────────

def _board_payload(players_a=("111", "222")):
    return {
        "use_league": False,
        "platform": "sleeper",
        "season": 2026,
        "ppr": 0.5,
        "playoff_teams": 4,
        "roster": {"QB": 1, "RB": 2, "WR": 2, "TE": 1},
        "teams": [
            {"slot": 0, "roster_id": 1, "name": "You", "players": ["x"]},
            {"slot": 1, "roster_id": 1, "name": "A", "players": list(players_a)},
            {"slot": 2, "roster_id": 2, "name": "B", "players": ["333", "444"]},
            {"slot": 3, "roster_id": 3, "name": "C", "players": ["555"]},
            {"slot": 4, "roster_id": 4, "name": "D", "players": ["666"]},
            {"slot": 5, "roster_id": 5, "name": "E", "players": ["777"]},
        ],
    }


def _counting_sim(calls):
    def _sim(ctx, platform="sleeper", **kwargs):
        calls.append(kwargs)
        return [
            {
                "roster_id": r["roster_id"],
                "team_name": ctx["roster_map"][str(r["roster_id"])],
                "playoff_pct": 50.0 if r["roster_id"] == 1 else 25.0,
                "bye_pct": 0,
                "first_seed_pct": 0,
                "avg_final_wins": 7,
                "avg_final_losses": 7,
            }
            for r in ctx["rosters"]
        ]
    return _sim


def _odds_client(monkeypatch, calls):
    from flask import Flask
    monkeypatch.setattr(bp, "_run_board_playoff_sim", _counting_sim(calls))
    # Isolate from any Redis tier configured in the environment.
    monkeypatch.setattr(bp, "_board_sim_get_shared", lambda key: None)
    monkeypatch.setattr(bp, "_board_sim_put_shared", lambda key, rows: None)
    app = Flask(__name__)
    app.register_blueprint(bp.draft_api_bp)
    return app.test_client()


def test_board_sim_runs_once_for_identical_board(monkeypatch):
    calls = []
    client = _odds_client(monkeypatch, calls)
    r1 = client.post("/api/draft-playoff-odds", json=_board_payload())
    r2 = client.post("/api/draft-playoff-odds", json=_board_payload())
    assert r1.status_code == r2.status_code == 200
    assert r1.get_json() == r2.get_json()
    assert len(calls) == 1
    assert calls[0].get("n_sims") == 5000
    assert calls[0].get("seed") == 1234


def test_board_sim_different_board_misses(monkeypatch):
    calls = []
    client = _odds_client(monkeypatch, calls)
    client.post("/api/draft-playoff-odds", json=_board_payload())
    client.post("/api/draft-playoff-odds",
                json=_board_payload(players_a=("111", "999")))
    assert len(calls) == 2


def test_board_sim_shared_tier_hit_skips_sim(monkeypatch):
    calls = []
    client = _odds_client(monkeypatch, calls)
    shared_rows = [
        {"roster_id": 1, "team_name": "A", "playoff_pct": 61.0,
         "bye_pct": 0, "first_seed_pct": 0,
         "avg_final_wins": 8, "avg_final_losses": 6},
        {"roster_id": 2, "team_name": "B", "playoff_pct": 39.0,
         "bye_pct": 0, "first_seed_pct": 0,
         "avg_final_wins": 6, "avg_final_losses": 8},
    ]
    monkeypatch.setattr(bp, "_board_sim_get_shared", lambda key: shared_rows)
    resp = client.post("/api/draft-playoff-odds", json=_board_payload())
    assert resp.status_code == 200
    assert calls == []  # sim never ran: the shared tier served it
    assert resp.get_json()["source"] == "board"


def test_board_sim_key_covers_every_ctx_input():
    ctx = {
        "season": 2026,
        "current_week": 0,
        "league_id": "",
        "scoring_settings": {"rec": 0.5},
        "raw_scoring_settings": {"rec": 0.5},
        "roster_positions": ["QB", "RB", "BN"],
        "rosters": [{"roster_id": 1, "players": ["111"]}],
        "roster_map": {"1": "A"},
        "team_stats": None,
        "league_settings": {"playoff_teams": 4, "playoff_week_start": 15,
                            "divisions": 0},
    }
    base = bp._board_sim_key(ctx, "sleeper", 5000, 1234)
    assert base
    # Key order in the source dicts must not matter.
    reordered = dict(reversed(list(ctx.items())))
    assert bp._board_sim_key(reordered, "sleeper", 5000, 1234) == base
    # Sim arguments are part of the key.
    assert bp._board_sim_key(ctx, "espn", 5000, 1234) != base
    assert bp._board_sim_key(ctx, "sleeper", 2000, 1234) != base
    assert bp._board_sim_key(ctx, "sleeper", 5000, 99) != base

    import copy
    variants = []
    v = copy.deepcopy(ctx); v["scoring_settings"]["rec"] = 1.0; variants.append(v)
    v = copy.deepcopy(ctx); v["raw_scoring_settings"]["rec"] = 1.0; variants.append(v)
    v = copy.deepcopy(ctx); v["roster_positions"] = ["QB", "WR", "BN"]; variants.append(v)
    v = copy.deepcopy(ctx); v["rosters"][0]["players"] = ["999"]; variants.append(v)
    v = copy.deepcopy(ctx); v["roster_map"]["1"] = "Renamed"; variants.append(v)
    v = copy.deepcopy(ctx); v["league_settings"]["playoff_teams"] = 6; variants.append(v)
    v = copy.deepcopy(ctx); v["season"] = 2025; variants.append(v)
    v = copy.deepcopy(ctx); v["team_stats"] = {"1": {"wins": 3}}; variants.append(v)
    for variant in variants:
        assert bp._board_sim_key(variant, "sleeper", 5000, 1234) != base


# ── 2. ADP segment cache ────────────────────────────────────────────────────

class _Cursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _CountingConn:
    def __init__(self, adp_rows=None, season_count=0, delay=0.0):
        self.adp_rows = adp_rows or []
        self.season_count = season_count
        self.delay = delay
        self.queries = 0
        self._lock = threading.Lock()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, query, params=()):
        with self._lock:
            self.queries += 1
        if self.delay:
            time.sleep(self.delay)
        q = " ".join(query.split())
        if "COUNT(*) AS n FROM draft_adp_drafts" in q:
            return _Cursor([{"n": self.season_count}])
        if "percentile_disc" in q:
            return _Cursor([])
        if "FROM draft_adp " in q:
            rows = [r for r in self.adp_rows
                    if int(r.get("sample_size") or 0)
                    >= (params[-2] if "LIMIT %s" in q else 0)]
            return _Cursor(rows)
        return _Cursor([])


_ADP_ROWS = [
    {"player_id": "p1", "avg_pick": 3.5, "std_pick": 1.2,
     "avg_round": 1.0, "sample_size": 40},
    {"player_id": "p2", "avg_pick": 9.0, "std_pick": 2.0,
     "avg_round": 1.5, "sample_size": 30},
]


def test_segment_fetch_cached_and_keyed(monkeypatch):
    conn = _CountingConn(adp_rows=_ADP_ROWS)
    monkeypatch.setattr(dbmod, "get_conn", lambda: conn)
    out1 = adp_service.fetch_crawler_adp_segment(
        2026, False, "startup", num_teams=12)
    first_queries = conn.queries
    assert first_queries > 0
    out2 = adp_service.fetch_crawler_adp_segment(
        2026, False, "startup", num_teams=12)
    assert conn.queries == first_queries  # second ask served from cache
    assert out1 == out2
    # A different segment is a different key.
    adp_service.fetch_crawler_adp_segment(
        2026, True, "startup", num_teams=12)
    assert conn.queries > first_queries


def test_segment_count_cached(monkeypatch):
    conn = _CountingConn(season_count=1516)
    monkeypatch.setattr(dbmod, "get_conn", lambda: conn)
    assert adp_service.count_crawler_adp_segment_drafts(
        2026, False, "startup", num_teams=12) == 1516
    n = conn.queries
    assert adp_service.count_crawler_adp_segment_drafts(
        2026, False, "startup", num_teams=12) == 1516
    assert conn.queries == n


def test_segment_refresh_after_ttl(monkeypatch):
    conn = _CountingConn(adp_rows=_ADP_ROWS)
    monkeypatch.setattr(dbmod, "get_conn", lambda: conn)
    adp_service.fetch_crawler_adp_segment(2026, False, "startup",
                                          num_teams=12)
    n = conn.queries
    # Age every entry past the TTL: the next ask must recompute.
    for key, (_ts, val) in list(adp_service._SEGMENT_CACHE.items()):
        adp_service._SEGMENT_CACHE[key] = (time.time() - 10000, val)
    adp_service.fetch_crawler_adp_segment(2026, False, "startup",
                                          num_teams=12)
    assert conn.queries > n


def test_segment_single_flight(monkeypatch):
    conn = _CountingConn(adp_rows=_ADP_ROWS, delay=0.3)
    monkeypatch.setattr(dbmod, "get_conn", lambda: conn)
    results = []

    def _ask():
        results.append(adp_service.fetch_crawler_adp_segment(
            2026, False, "startup", num_teams=12))

    threads = [threading.Thread(target=_ask) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 4
    assert all(r == results[0] for r in results)
    # One compute = the segment query + the hi/lo query, not 4x that.
    assert conn.queries <= 2


# ── 3. Draft detect default-path cache ──────────────────────────────────────

def _detect_client(monkeypatch, fetch):
    from flask import Flask
    monkeypatch.setattr(bp, "get_drafts", fetch)
    monkeypatch.setattr(bp, "_live_draft_type", lambda *a, **k: "snake")
    monkeypatch.setattr(bp, "_order_from_sleeper", lambda d: [])
    app = Flask(__name__)
    app.register_blueprint(bp.draft_api_bp)
    return app.test_client()


def test_detect_sleeper_default_cached_then_refreshes(monkeypatch):
    calls = []

    def _fetch(platform, league_id, season):
        calls.append((platform, league_id))
        return [{
            "draft_id": "d1", "status": "pre_draft", "type": "snake",
            "season": 2026, "start_time": 123, "league_id": league_id,
            "settings": {"teams": 12, "rounds": 15},
        }]

    client = _detect_client(monkeypatch, _fetch)
    url = "/api/draft/detect?platform=sleeper&league_id=L1&season=2026"
    r1 = client.get(url)
    r2 = client.get(url)
    assert r1.get_json() == r2.get_json()
    assert len(calls) == 1  # second tick served from the 45s cache
    # Age the entry past the TTL: the next tick re-hits the provider.
    for key, (ts, payload) in list(bp._detect_default_cache.items()):
        bp._detect_default_cache[key] = (ts - 1000, payload)
    client.get(url)
    assert len(calls) == 2


def test_detect_espn_default_cached(monkeypatch):
    calls = []

    def _fetch(platform, league_id, season):
        calls.append(platform)
        return [{
            "draft_id": "e1", "status": "pre_draft", "type": "snake",
            "season": 2026, "start_time": 5,
        }]

    client = _detect_client(monkeypatch, _fetch)
    url = "/api/draft/detect?platform=espn&league_id=E1&season=2026"
    r1 = client.get(url)
    r2 = client.get(url)
    assert r1.get_json() == r2.get_json()
    assert calls == ["espn"]


def test_detect_failure_not_cached(monkeypatch):
    calls = []

    def _fetch(platform, league_id, season):
        calls.append(platform)
        raise RuntimeError("provider down")

    client = _detect_client(monkeypatch, _fetch)
    url = "/api/draft/detect?platform=espn&league_id=E1&season=2026"
    assert client.get(url).get_json() == {"drafts": []}
    assert client.get(url).get_json() == {"drafts": []}
    assert len(calls) == 2  # a failed fetch must not pin an empty result
