"""Per-team-season flush for the prospect maps backfill (2027-01-02).

The class-wide buffer-and-guard shape died four times to host OOM
kills on the memory-tight Hetzner box (cgroup memory.events
oom_kill=4): the driver buffered a whole class in memory and
flushed only at class end, so every kill lost the entire class
pass, and one team-season's dead payload voided the class.  These
tests pin the durable shape, all with fake transports / fake DB
(no live CFBD calls, no quota spent):

- a team-season's rows are written when the NEXT team-season
  begins - before the class (and the fetch) finishes;
- a team-season with an unrecovered fetch failure in its own
  window is discarded and reported blocked while the next
  team-season flushes normally;
- progress is recorded per team-season: a restarted driver skips
  the flushed ones and retries the blocked ones, and an old
  per-class progress file loads without crashing;
- the in-memory CFBD response cache is bounded (LRU) and still
  returns the right payloads.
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


# ── Two-team-season backfill wiring ──────────────────────────────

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
            self._rows = [{"season": 2025, "team": "Ohio State"},
                          {"season": 2025, "team": "Michigan"}]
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


def _sink_all(sinks, season, team, totals, player):
    zone_sink, pbp_sink, rush_sink, on_team_season = sinks
    zone_sink(season, team,
              {player: {("deep", "left"): (5, 60, 4, 1, 1, 9)}},
              {player: {"games_covered": 1, "classified": 5,
                        "total": 5}})
    pbp_sink(season, team, {player: {"games_covered": 1}})
    rush_sink(season, team,
              {player: {"middle": (4, 15)}},
              {player: {"games_covered": 1, "classified": 4,
                        "total": 5}})
    if on_team_season is not None:
        on_team_season(season, team, totals)


def _wire(monkeypatch, fetch_body):
    """Stub DB + writers for backfill_cfbd_targets_from_plays with
    a scripted fake fetch.  Returns (calls, events): writer calls
    per kind and one shared ordered event log (fetch events and
    writer events interleaved) for ordering assertions."""
    import dashboard_services.db as db

    conn = _FakeConn()
    monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
    calls = {"zones": [], "pbp": [], "rush": [], "gamelogs": [],
             "gamelog_targets": 0}
    events = []

    def _writer(kind):
        def _write(*a):
            calls[kind].append(a)
            # The writers receive (draft_year, season, payload...)
            # - the payload's player key identifies the team-season
            # in these fixtures (one distinct player per team).
            marker = next(iter(a[2])) if isinstance(a[2], dict) else a[2]
            events.append(("write", kind, a[1], marker))
            return 1
        return _write

    monkeypatch.setattr(ing, "_write_player_target_zones",
                        _writer("zones"))
    monkeypatch.setattr(ing, "_write_player_pbp_derived",
                        _writer("pbp"))
    monkeypatch.setattr(ing, "_write_player_rush_zones",
                        _writer("rush"))

    def _gamelogs(draft_year, teams_by_year):
        calls["gamelogs"].append(teams_by_year)
        events.append(("write", "gamelogs", teams_by_year))
        return 0

    monkeypatch.setattr(ing, "_persist_derived_game_logs", _gamelogs)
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
                   game_targets_sink=None, rush_sink=None,
                   on_team_season=None, on_team_season_begin=None,
                   **kw):
        sinks = (zone_sink, pbp_sink, rush_sink, on_team_season)
        fetch_body(sinks, on_team_season_begin, events, teams_by_year)
        events.append(("fetch", "returned"))
        return {}

    monkeypatch.setattr(ing, "fetch_cfbd_targets_from_plays",
                        fake_fetch)
    return calls, events


class TestPerTeamSeasonFlush:
    def test_first_team_season_writes_before_class_finishes(
            self, monkeypatch):
        def body(sinks, begin, events, teams_by_year):
            begin(2025, "Ohio State")
            _sink_all(sinks, 2025, "Ohio State", {"bo jackson": 12},
                      "bo jackson")
            begin(2025, "Michigan")
            events.append(("fetch", "sink Michigan"))
            _sink_all(sinks, 2025, "Michigan",
                      {"denard robinson": 9}, "denard robinson")

        calls, events = _wire(monkeypatch, body)
        summary = ing.backfill_cfbd_targets_from_plays(2027)

        # Ohio State's writes landed when Michigan's composition
        # began - before Michigan's sinks fired and long before the
        # fetch returned.
        osu_write = events.index(("write", "zones", 2025,
                                  "bo jackson"))
        assert osu_write < events.index(("fetch", "sink Michigan"))
        assert osu_write < events.index(("fetch", "returned"))
        assert ("write", "gamelogs", {2025: ["Ohio State"]}) in events
        assert summary["flushed_team_seasons"] == [
            [2025, "Ohio State"], [2025, "Michigan"]]
        assert summary["blocked_team_seasons"] == []
        assert "blocked" not in summary
        assert len(calls["zones"]) == 2
        assert len(calls["gamelogs"]) == 2

    def test_failed_team_season_blocks_alone(self, monkeypatch):
        def body(sinks, begin, events, teams_by_year):
            begin(2025, "Ohio State")
            _sink_all(sinks, 2025, "Ohio State", {"bo jackson": 12},
                      "bo jackson")
            # Exactly what _cfbd_get records when a call gives up
            # and its payload never arrives.
            ing._note_fetch_failure("/plays", "HTTP 429")
            begin(2025, "Michigan")
            _sink_all(sinks, 2025, "Michigan",
                      {"denard robinson": 9}, "denard robinson")

        calls, events = _wire(monkeypatch, body)
        summary = ing.backfill_cfbd_targets_from_plays(2027)

        # Ohio State: nothing written, counted blocked.  Michigan:
        # flushed normally.  The summary never claims the blocked
        # team-season as done.
        assert summary["blocked_team_seasons"] == [
            [2025, "Ohio State"]]
        assert summary["flushed_team_seasons"] == [[2025, "Michigan"]]
        assert summary["fetch_failures"] == 1
        assert summary["blocked"] == "fetch_failures"
        written_players = {next(iter(a[2])) for a in calls["zones"]}
        assert written_players == {"denard robinson"}
        assert calls["gamelogs"] == [{2025: ["Michigan"]}]

    def test_skip_team_seasons_leaves_scope(self, monkeypatch):
        seen = {}

        def body(sinks, begin, events, teams_by_year):
            seen.update(teams_by_year)
            begin(2025, "Michigan")
            _sink_all(sinks, 2025, "Michigan",
                      {"denard robinson": 9}, "denard robinson")

        calls, events = _wire(monkeypatch, body)
        summary = ing.backfill_cfbd_targets_from_plays(
            2027, skip_team_seasons={(2025, "Ohio State")})
        assert seen == {2025: ["Michigan"]}
        assert summary["teams"] == 1
        assert summary["skipped_team_seasons"] == 1
        assert summary["flushed_team_seasons"] == [[2025, "Michigan"]]


# ── Driver: per-team-season progress, restart resume ─────────────

def _load_driver():
    path = os.path.join(_REPO, "scripts", "backfill_prospect_maps.py")
    spec = importlib.util.spec_from_file_location(
        "backfill_prospect_maps_ts", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_driver(driver, monkeypatch, tmp_path, backfill):
    monkeypatch.setenv("DATABASE_URL", "postgres://fake")
    monkeypatch.setattr(driver.ingestion, "CFBD_KEY", "test-key")
    monkeypatch.setattr(driver.ingestion,
                        "backfill_cfbd_targets_from_plays", backfill)
    progress = tmp_path / "progress.json"
    monkeypatch.setattr(sys, "argv", [
        "backfill_prospect_maps.py", "--draft-year", "2027",
        "--progress", str(progress)])
    rc = driver.main()
    data = (json.loads(progress.read_text())
            if progress.exists() else {})
    return rc, data


class TestDriverTeamSeasonProgress:
    def test_restart_skips_flushed_and_retries_blocked(
            self, monkeypatch, tmp_path):
        driver = _load_driver()

        def first_run(year, skip_team_seasons=None,
                      on_team_season_done=None):
            assert skip_team_seasons == set()
            on_team_season_done(2025, "Ohio State", "flushed")
            on_team_season_done(2025, "Michigan", "blocked")
            return {"teams": 2, "updated": 5, "fetch_failures": 1,
                    "blocked": "fetch_failures",
                    "flushed_team_seasons": [[2025, "Ohio State"]],
                    "blocked_team_seasons": [[2025, "Michigan"]],
                    "by_season": {2025: 5}}

        rc, data = _run_driver(driver, monkeypatch, tmp_path,
                               first_run)
        assert rc == 3
        entry = data["2027"]
        assert entry["status"] == "blocked_team_seasons"
        assert entry["team_seasons_done"] == ["2025|Ohio State"]
        assert entry["team_seasons_blocked"] == ["2025|Michigan"]

        def second_run(year, skip_team_seasons=None,
                       on_team_season_done=None):
            # The flushed team-season is skipped; the blocked one
            # is back in scope.
            assert skip_team_seasons == {(2025, "Ohio State")}
            on_team_season_done(2025, "Michigan", "flushed")
            return {"teams": 1, "updated": 3, "fetch_failures": 0,
                    "flushed_team_seasons": [[2025, "Michigan"]],
                    "blocked_team_seasons": [],
                    "by_season": {2025: 3}}

        rc, data = _run_driver(driver, monkeypatch, tmp_path,
                               second_run)
        assert rc == 0
        entry = data["2027"]
        assert entry["status"] == "done"
        assert entry["team_seasons_done"] == [
            "2025|Michigan", "2025|Ohio State"]
        assert entry["team_seasons_blocked"] == []

    def test_old_per_class_progress_file_still_loads(
            self, monkeypatch, tmp_path):
        driver = _load_driver()
        progress = tmp_path / "progress.json"
        progress.write_text(json.dumps({
            "2027": {"status": "blocked_fetch_failures",
                     "detail": "3 CFBD fetch(es) failed",
                     "at": 123}}))

        def clean_run(year, skip_team_seasons=None,
                      on_team_season_done=None):
            assert skip_team_seasons == set()
            return {"teams": 40, "updated": 12, "fetch_failures": 0,
                    "by_season": {2025: 12}}

        rc, data = _run_driver(driver, monkeypatch, tmp_path,
                               clean_run)
        assert rc == 0
        assert data["2027"]["status"] == "done"


# ── Bounded CFBD response cache ──────────────────────────────────

class _RespOK:
    status_code = 200
    reason = "OK"
    headers = {}

    def raise_for_status(self):
        return None

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


@pytest.fixture()
def cfbd_env(monkeypatch):
    monkeypatch.delenv("CFBD_PERSIST_STORE", raising=False)
    monkeypatch.delenv("CFBD_CALL_BUDGET", raising=False)
    monkeypatch.setattr(ing, "CFBD_KEY", "test-key")
    monkeypatch.setattr(ing.time, "sleep", lambda _s: None)
    ing._CFBD_CACHE.clear()
    return ing


class TestBoundedCache:
    def test_cache_evicts_lru_and_still_serves_correct_payloads(
            self, cfbd_env, monkeypatch):
        monkeypatch.setattr(ing, "_CFBD_CACHE_MAX_ENTRIES", 3)
        calls = []

        def fake_get(url, headers=None, params=None, timeout=None):
            calls.append(dict(params or {}))
            return _RespOK([{"week": (params or {}).get("week")}])

        monkeypatch.setattr(ing.requests, "get", fake_get)
        for week in (1, 2, 3, 4, 5):
            out = ing._cfbd_get("/plays", {"year": 2025,
                                            "week": week})
            assert out == [{"week": week}]
        assert len(ing._CFBD_CACHE) == 3
        assert len(calls) == 5
        # Week 5 survived (recent): a re-read is a cache hit with
        # the right payload and no new network call.
        assert ing._cfbd_get("/plays", {"year": 2025,
                                        "week": 5}) == [{"week": 5}]
        assert len(calls) == 5
        # Week 1 was evicted: it refetches and still returns the
        # correct payload.
        assert ing._cfbd_get("/plays", {"year": 2025,
                                        "week": 1}) == [{"week": 1}]
        assert len(calls) == 6
        assert len(ing._CFBD_CACHE) == 3
