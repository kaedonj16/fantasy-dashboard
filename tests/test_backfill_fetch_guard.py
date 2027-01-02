"""Backfill fetch-failure guard (2026-12-14).

The 2026-12-14 maps backfill ran into a CFBD quota wall: every
uncached call returned 429, _cfbd_get failed soft to None, and the
driver's only guard was "zero validated rows" - so a class built
from partial cache data could be marked done and its
replace-semantics writes could shrink fuller stored rows.

These tests pin the fix, all with fake transports (no live CFBD
calls, no quota spent):

- _cfbd_get records exactly one registry entry per failed call.
- backfill_cfbd_targets_from_plays buffers its sink writes and
  discards them when any fetch for the class failed AND was never
  recovered (the same request later served - store, cache, or
  live - recovers it; 2027-01-01), and flushes them when no
  unrecovered failure stands.
- The zone writers are non-destructive per player-season: a new
  composition with fewer rows than stored is skipped, not written.
- The driver marks such a class blocked_fetch_failures, not done.
"""

import importlib.util
import json
import os
import sys

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

import requests  # noqa: E402

from data_building.rookie_pipeline import ingestion as ing  # noqa: E402


# ── _cfbd_get failure registry ───────────────────────────────────

class _Resp429:
    status_code = 429
    reason = "Too Many Requests"
    headers = {}

    def raise_for_status(self):
        raise requests.HTTPError(response=self)

    def json(self):
        return []


class _RespOK:
    status_code = 200
    reason = "OK"
    headers = {}

    def raise_for_status(self):
        return None

    def json(self):
        return [{"id": 1}]


@pytest.fixture()
def cfbd_env(monkeypatch):
    monkeypatch.delenv("CFBD_PERSIST_STORE", raising=False)
    monkeypatch.delenv("CFBD_CALL_BUDGET", raising=False)
    monkeypatch.setattr(ing, "CFBD_KEY", "test-key")
    monkeypatch.setattr(ing.time, "sleep", lambda _s: None)
    ing._CFBD_CACHE.clear()
    return ing


class TestFetchFailureRegistry:
    def test_429_exhaustion_records_one_failure(self, cfbd_env,
                                                monkeypatch):
        monkeypatch.setattr(ing.requests, "get",
                            lambda *a, **k: _Resp429())
        before = ing.cfbd_fetch_failure_count()
        out = ing._cfbd_get("/plays", {"year": 1999, "week": 99},
                            retries=2)
        assert out is None
        assert ing.cfbd_fetch_failure_count() == before + 1
        entries = ing.cfbd_fetch_failures_since(before)
        assert len(entries) == 1
        assert entries[0].startswith("/plays")
        assert "429" in entries[0]

    def test_success_records_no_failure(self, cfbd_env, monkeypatch):
        monkeypatch.setattr(ing.requests, "get",
                            lambda *a, **k: _RespOK())
        before = ing.cfbd_fetch_failure_count()
        out = ing._cfbd_get("/games", {"year": 1998})
        assert out == [{"id": 1}]
        assert ing.cfbd_fetch_failure_count() == before


# ── Class-level gate in backfill_cfbd_targets_from_plays ─────────

class _FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.rowcount = 0
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.statements.append((sql, params))
        if "SELECT DISTINCT season, team" in sql:
            self._rows = [{"season": 2025, "team": "Ohio State"}]
        else:
            self._rows = []
        return self

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self):
        self.statements = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _FakeCursor(self)

    def commit(self):
        pass


def _wire_backfill(monkeypatch, simulate_failure):
    """Stub the DB + fetch for backfill_cfbd_targets_from_plays.
    Returns a recorder dict for the writers / game-log persists."""
    import dashboard_services.db as db

    conn = _FakeConn()
    monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
    calls = {"zones": [], "pbp": [], "rush": [], "gamelogs": 0,
             "gamelog_targets": 0}
    monkeypatch.setattr(
        ing, "_write_player_target_zones",
        lambda *a: calls["zones"].append(a) or 1)
    monkeypatch.setattr(
        ing, "_write_player_pbp_derived",
        lambda *a: calls["pbp"].append(a) or 1)
    monkeypatch.setattr(
        ing, "_write_player_rush_zones",
        lambda *a: calls["rush"].append(a) or 1)
    monkeypatch.setattr(
        ing, "_persist_derived_game_logs",
        lambda *a, **k: calls.__setitem__(
            "gamelogs", calls["gamelogs"] + 1) or 0)
    monkeypatch.setattr(
        ing, "_persist_game_log_targets",
        lambda *a, **k: calls.__setitem__(
            "gamelog_targets", calls["gamelog_targets"] + 1) or 0)
    monkeypatch.setattr(ing, "_stored_player_id_resolver",
                        lambda *a, **k: {})
    monkeypatch.setattr(ing, "_resolve_player_id",
                        lambda resolver, name: None)

    def fake_fetch(draft_year, teams_by_year, adopt_stored=True,
                   zone_sink=None, pbp_sink=None,
                   game_targets_sink=None, rush_sink=None, **kw):
        zone_sink(2025, "Ohio State",
                  {"bo jackson": {("deep", "left"): (5, 60, 4, 1, 1, 9)}},
                  {"bo jackson": {"games_covered": 1, "classified": 5,
                                   "total": 5}})
        pbp_sink(2025, "Ohio State",
                 {"bo jackson": {"games_covered": 1}})
        rush_sink(2025, "Ohio State",
                  {"bo jackson": {"middle": (4, 15)}},
                  {"bo jackson": {"games_covered": 1, "classified": 4,
                                   "total": 5}})
        if simulate_failure:
            # Exactly what _cfbd_get does when a call gives up.
            ing._note_fetch_failure("/plays", "HTTP 429")
        return {"bo jackson": {2025: {"targets": 12}}}

    monkeypatch.setattr(ing, "fetch_cfbd_targets_from_plays", fake_fetch)
    return calls


class TestBackfillClassGate:
    def test_failed_fetch_blocks_all_writes(self, monkeypatch):
        calls = _wire_backfill(monkeypatch, simulate_failure=True)
        summary = ing.backfill_cfbd_targets_from_plays(2027)
        assert summary["fetch_failures"] == 1
        assert summary["blocked"] == "fetch_failures"
        assert summary["updated"] == 0
        # Nothing was written for the class: no sink flushes, no
        # game-log persists, no targets update.
        assert calls["zones"] == [] and calls["pbp"] == []
        assert calls["rush"] == []
        assert calls["gamelogs"] == 0 and calls["gamelog_targets"] == 0

    def test_clean_fetch_flushes_all_writes(self, monkeypatch):
        calls = _wire_backfill(monkeypatch, simulate_failure=False)
        summary = ing.backfill_cfbd_targets_from_plays(2027)
        assert summary["fetch_failures"] == 0
        assert "blocked" not in summary
        assert len(calls["zones"]) == 1
        assert len(calls["pbp"]) == 1
        assert len(calls["rush"]) == 1
        assert calls["gamelogs"] == 1 and calls["gamelog_targets"] == 1


# ── Real fetch: a failed WEEKLY /plays call still trips the guard ──

class _Resp400:
    status_code = 400
    reason = "Bad Request"
    headers = {}

    def raise_for_status(self):
        raise requests.HTTPError(response=self)

    def json(self):
        return []


class TestWeeklyFailureTripsGuard:
    """The 2027-01-01 fix removed the week-less season-level /plays
    attempt (CFBD requires a week; the 400s poisoned every class).
    The guard itself is unchanged: a genuine WEEKLY fetch failure
    through the real fetch still records in the registry, still
    blocks the class, and still discards every buffered write."""

    def test_weekly_plays_400_blocks_class(self, cfbd_env, monkeypatch):
        import datetime as _dt

        import dashboard_services.db as db

        monkeypatch.setattr(ing, "_today", lambda: _dt.date(2027, 1, 1))
        conn = _FakeConn()
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        calls = {"zones": [], "pbp": [], "rush": [], "gamelogs": 0,
                 "gamelog_targets": 0}
        monkeypatch.setattr(
            ing, "_write_player_target_zones",
            lambda *a: calls["zones"].append(a) or 1)
        monkeypatch.setattr(
            ing, "_write_player_pbp_derived",
            lambda *a: calls["pbp"].append(a) or 1)
        monkeypatch.setattr(
            ing, "_write_player_rush_zones",
            lambda *a: calls["rush"].append(a) or 1)
        monkeypatch.setattr(
            ing, "_persist_derived_game_logs",
            lambda *a, **k: calls.__setitem__(
                "gamelogs", calls["gamelogs"] + 1) or 0)
        monkeypatch.setattr(
            ing, "_persist_game_log_targets",
            lambda *a, **k: calls.__setitem__(
                "gamelog_targets", calls["gamelog_targets"] + 1) or 0)

        plays_params = []

        def fake_get(url, headers=None, params=None, timeout=None):
            params = params or {}
            if url.endswith("/plays"):
                plays_params.append(dict(params))
                return _Resp400()
            if url.endswith("/roster"):
                return _RespOK()
            raise AssertionError(f"Unexpected URL in fake transport: {url}")

        monkeypatch.setattr(ing.requests, "get", fake_get)

        summary = ing.backfill_cfbd_targets_from_plays(2027)

        # Every /plays call the real fetch issued was a weekly call
        # (no week-less season-level attempt), one per candidate week
        # of the finished 2025 season, and every one of them counted.
        assert plays_params
        assert all("week" in p for p in plays_params)
        assert summary["fetch_failures"] == len(plays_params) == 17
        assert summary["blocked"] == "fetch_failures"
        assert summary["updated"] == 0
        assert calls["zones"] == [] and calls["pbp"] == []
        assert calls["rush"] == []
        assert calls["gamelogs"] == 0 and calls["gamelog_targets"] == 0


# ── Recovered failures: served later, they do not block ─────────

def _timeout_get(*a, **k):
    raise requests.Timeout()


def _sink_payloads(zone_sink, pbp_sink, rush_sink):
    zone_sink(2025, "Ohio State",
              {"bo jackson": {("deep", "left"): (5, 60, 4, 1, 1, 9)}},
              {"bo jackson": {"games_covered": 1, "classified": 5,
                               "total": 5}})
    pbp_sink(2025, "Ohio State",
             {"bo jackson": {"games_covered": 1}})
    rush_sink(2025, "Ohio State",
              {"bo jackson": {"middle": (4, 15)}},
              {"bo jackson": {"games_covered": 1, "classified": 4,
                               "total": 5}})


class TestFailureRecoveryKeying:
    """Recovery is keyed on the exact request identity (endpoint +
    canonical params): serving a different request never forgives
    a failure, and a keyless failure (noted outside _cfbd_get) can
    never be recovered."""

    def test_recovery_only_forgives_the_same_request(
            self, cfbd_env, monkeypatch):
        monkeypatch.setattr(ing.requests, "get", _timeout_get)
        before = ing.cfbd_fetch_failure_count()
        assert ing._cfbd_get(
            "/plays", {"year": 2025, "team": "Ohio State", "week": 3},
            retries=1) is None
        assert ing._cfbd_get(
            "/plays", {"year": 2025, "team": "Ohio State", "week": 4},
            retries=1) is None
        assert ing.cfbd_unrecovered_failure_count_since(before) == 2
        # Serve week 3 only: its failure recovers, week 4's stands.
        monkeypatch.setattr(ing.requests, "get",
                            lambda *a, **k: _RespOK())
        assert ing._cfbd_get(
            "/plays", {"year": 2025, "team": "Ohio State", "week": 3},
            retries=1) == [{"id": 1}]
        assert ing.cfbd_unrecovered_failure_count_since(before) == 1
        entries = ing.cfbd_unrecovered_failures_since(before)
        assert len(entries) == 1 and entries[0].startswith("/plays")

    def test_keyless_failure_is_never_recovered(
            self, cfbd_env, monkeypatch):
        before = ing.cfbd_fetch_failure_count()
        ing._note_fetch_failure("/plays", "HTTP 429")
        monkeypatch.setattr(ing.requests, "get",
                            lambda *a, **k: _RespOK())
        ing._cfbd_get("/plays", {"year": 2025, "week": 3}, retries=1)
        assert ing.cfbd_unrecovered_failure_count_since(before) == 1


class TestRecoveredFailureGuard:
    """The Louisiana 2023 shape (2027-01-01): a /plays call times
    out, the SAME request is later served, the composition
    completes - the class flushes.  The same failure with no later
    serve still blocks everything."""

    def _run_backfill(self, monkeypatch, fetch_body):
        calls = _wire_backfill(monkeypatch, simulate_failure=False)

        def fake_fetch(draft_year, teams_by_year, adopt_stored=True,
                       zone_sink=None, pbp_sink=None,
                       game_targets_sink=None, rush_sink=None, **kw):
            fetch_body()
            _sink_payloads(zone_sink, pbp_sink, rush_sink)
            return {"bo jackson": {2025: {"targets": 12}}}

        monkeypatch.setattr(
            ing, "fetch_cfbd_targets_from_plays", fake_fetch)
        return calls, ing.backfill_cfbd_targets_from_plays(2027)

    def test_failure_then_serve_does_not_block(
            self, cfbd_env, monkeypatch):
        params = {"year": 2025, "team": "Ohio State", "week": 3}
        monkeypatch.setattr(ing.requests, "get", _timeout_get)

        def body():
            # First attempt times out (the failure is recorded)...
            assert ing._cfbd_get("/plays", params, retries=1) is None
            # ...then the same request is served live.
            monkeypatch.setattr(ing.requests, "get",
                                lambda *a, **k: _RespOK())
            assert ing._cfbd_get("/plays", params, retries=1) == [
                {"id": 1}]

        before = ing.cfbd_fetch_failure_count()
        calls, summary = self._run_backfill(monkeypatch, body)
        # The raw registry still shows the failed call; the guard
        # counts only unrecovered failures, and this one recovered.
        assert ing.cfbd_fetch_failure_count() == before + 1
        assert summary["fetch_failures"] == 0
        assert "blocked" not in summary
        assert len(calls["zones"]) == 1
        assert len(calls["pbp"]) == 1
        assert len(calls["rush"]) == 1
        assert calls["gamelogs"] == 1

    def test_failure_never_served_still_blocks(
            self, cfbd_env, monkeypatch):
        params = {"year": 2025, "team": "Ohio State", "week": 3}
        monkeypatch.setattr(ing.requests, "get", _timeout_get)

        def body():
            assert ing._cfbd_get("/plays", params, retries=1) is None

        calls, summary = self._run_backfill(monkeypatch, body)
        assert summary["fetch_failures"] == 1
        assert summary["blocked"] == "fetch_failures"
        assert summary["updated"] == 0
        assert calls["zones"] == [] and calls["pbp"] == []
        assert calls["rush"] == []
        assert calls["gamelogs"] == 0 and calls["gamelog_targets"] == 0


# ── Non-destructive writer guard ─────────────────────────────────

class _CountCursor:
    """Fake cursor that also answers the writers' stored-row
    COUNT(*) guard query with a configured number."""

    def __init__(self, conn):
        self.conn = conn
        self.rowcount = 0
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.statements.append((sql, params))
        if "SELECT COUNT(*)" in sql:
            self._rows = [{"count": self.conn.stored_count}]
        elif "FROM rookie_prospect_source_data" in sql:
            self._rows = [{"player_id": pid}
                          for pid in self.conn.valid_ids]
        else:
            self._rows = []
        return self

    def fetchall(self):
        return self._rows


class _CountConn:
    def __init__(self, valid_ids, stored_count):
        self.valid_ids = valid_ids
        self.stored_count = stored_count
        self.statements = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _CountCursor(self)

    def commit(self):
        pass


class TestNonDestructiveWriters:
    def test_rush_writer_skips_smaller_composition(self, monkeypatch):
        import dashboard_services.db as db

        pid = ing._player_id_prefix(2027) + "bo_jackson"
        conn = _CountConn({pid}, stored_count=3)
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        n = ing._write_player_rush_zones(
            2027, 2026,
            {"bo jackson": {"middle": (10, 44), "left": (5, 30)}},
            {"bo jackson": {"games_covered": 1, "classified": 15,
                            "total": 17}})
        assert n == 0
        assert not any("DELETE FROM rookie_prospect_rush_zones" in s
                       for s, _p in conn.statements)
        assert not any("INSERT INTO rookie_prospect_rush_zones" in s
                       for s, _p in conn.statements)

    def test_rush_writer_writes_when_not_smaller(self, monkeypatch):
        import dashboard_services.db as db

        pid = ing._player_id_prefix(2027) + "bo_jackson"
        conn = _CountConn({pid}, stored_count=1)
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        n = ing._write_player_rush_zones(
            2027, 2026,
            {"bo jackson": {"middle": (10, 44), "left": (5, 30)}},
            {"bo jackson": {"games_covered": 3, "classified": 15,
                            "total": 17}})
        assert n == 1
        assert any("DELETE FROM rookie_prospect_rush_zones" in s
                   for s, _p in conn.statements)
        inserts = [p for s, p in conn.statements
                   if "INSERT INTO rookie_prospect_rush_zones" in s]
        assert len(inserts) == 2

    def test_target_writer_skips_smaller_composition(self, monkeypatch):
        import dashboard_services.db as db

        pid = ing._player_id_prefix(2027) + "bo_jackson"
        conn = _CountConn({pid}, stored_count=4)
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        n = ing._write_player_target_zones(
            2027, 2026,
            {"bo jackson": {("deep", "left"): (5, 60, 4, 1, 1, 200),
                            ("short", "right"): (3, 20, 3, 0, 0, 30)}},
            {"bo jackson": {"games_covered": 1, "classified": 8,
                            "total": 8}})
        assert n == 0
        assert not any("DELETE FROM rookie_prospect_target_zones" in s
                       for s, _p in conn.statements)


# ── Driver: blocked_fetch_failures, never done ───────────────────

def _load_driver():
    path = os.path.join(_REPO, "scripts", "backfill_prospect_maps.py")
    spec = importlib.util.spec_from_file_location(
        "backfill_prospect_maps", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestDriverGuard:
    def test_class_with_fetch_failures_is_blocked_not_done(
            self, monkeypatch, tmp_path):
        driver = _load_driver()
        monkeypatch.setenv("DATABASE_URL", "postgres://fake")
        monkeypatch.setattr(driver.ingestion, "CFBD_KEY", "test-key")
        monkeypatch.setattr(
            driver.ingestion, "backfill_cfbd_targets_from_plays",
            lambda year, **kw: {"teams": 40, "updated": 12,
                                "fetch_failures": 3,
                                "blocked": "fetch_failures",
                                "by_season": {2025: 12}})
        progress = tmp_path / "progress.json"
        monkeypatch.setattr(sys, "argv", [
            "backfill_prospect_maps.py", "--draft-year", "2027",
            "--progress", str(progress)])
        rc = driver.main()
        assert rc == 3
        data = json.loads(progress.read_text())
        assert data["2027"]["status"] == "blocked_fetch_failures"

    def test_clean_class_is_marked_done(self, monkeypatch, tmp_path):
        driver = _load_driver()
        monkeypatch.setenv("DATABASE_URL", "postgres://fake")
        monkeypatch.setattr(driver.ingestion, "CFBD_KEY", "test-key")
        monkeypatch.setattr(
            driver.ingestion, "backfill_cfbd_targets_from_plays",
            lambda year, **kw: {"teams": 40, "updated": 12,
                                "fetch_failures": 0,
                                "by_season": {2025: 12}})
        progress = tmp_path / "progress.json"
        monkeypatch.setattr(sys, "argv", [
            "backfill_prospect_maps.py", "--draft-year", "2027",
            "--progress", str(progress)])
        rc = driver.main()
        assert rc == 0
        data = json.loads(progress.read_text())
        assert data["2027"]["status"] == "done"
