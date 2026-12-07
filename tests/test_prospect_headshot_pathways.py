"""Headshot resolution on every prospect pathway (2026-12-07).

The pipeline's own run used to be the only place headshots were
resolved, so a prospect who reached rookie_prospects through any
other path (Collin Dixon via the stats/featured path) kept a NULL
headshot_url and his modal fell back to initials even though ESPN
carries his photo. Resolution now lives in ensure_prospect_headshots,
called from upsert_prospects, the one write every pathway funnels
through (pipeline ingestion, mock-draft creation, the evaluation
pipeline's seed upserts, the API's single-prospect adds).
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from data_building.rookie_pipeline import espn_scraper, pipeline  # noqa: E402

DIXON_URL = ("https://a.espncdn.com/i/headshots/college-football/"
             "players/full/4923226.png")


def _dixon():
    return {"player_id": "ROOKIE_2027_COLLIN_DIXON", "name": "Collin Dixon",
            "position": "WR", "school": "Illinois",
            "draft_class_year": 2027, "headshot_url": None}


class _Cur:
    def __init__(self, rows):
        self._rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self.sql = sql

    def fetchall(self):
        return list(self._rows)


class _Conn:
    def __init__(self, rows):
        self._rows = rows

    def cursor(self):
        return _Cur(self._rows)


def test_missing_headshot_resolves_via_espn_roster(monkeypatch):
    monkeypatch.setattr(
        espn_scraper, "fetch_espn_headshots",
        lambda names, draft_year=None, prospects_meta=None, delay=0.2:
            {"collin dixon": DIXON_URL})
    rows = [_dixon()]
    assert pipeline.ensure_prospect_headshots(rows, conn=None) == 1
    assert rows[0]["headshot_url"] == DIXON_URL


def test_existing_headshot_is_never_rescraped(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("fetch must not run when nothing is missing")
    monkeypatch.setattr(espn_scraper, "fetch_espn_headshots", _boom)
    row = _dixon()
    row["headshot_url"] = DIXON_URL
    assert pipeline.ensure_prospect_headshots([row], conn=None) == 0
    assert row["headshot_url"] == DIXON_URL


def test_db_row_refills_before_any_scrape(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("fetch must not run when the DB has the URL")
    monkeypatch.setattr(espn_scraper, "fetch_espn_headshots", _boom)
    conn = _Conn([{"player_id": "ROOKIE_2027_COLLIN_DIXON",
                   "headshot_url": DIXON_URL}])
    rows = [_dixon()]
    assert pipeline.ensure_prospect_headshots(rows, conn=conn) == 1
    assert rows[0]["headshot_url"] == DIXON_URL


def test_unmatched_prospect_stays_unset_not_faked(monkeypatch):
    monkeypatch.setattr(
        espn_scraper, "fetch_espn_headshots",
        lambda names, draft_year=None, prospects_meta=None, delay=0.2: {})
    rows = [_dixon()]
    assert pipeline.ensure_prospect_headshots(rows, conn=None) == 0
    assert rows[0]["headshot_url"] is None


def test_kill_switch_disables_resolution(monkeypatch):
    monkeypatch.setenv("PROSPECT_HEADSHOT_RESOLVE", "0")
    def _boom(*a, **k):
        raise AssertionError("fetch must not run with the switch off")
    monkeypatch.setattr(espn_scraper, "fetch_espn_headshots", _boom)
    assert pipeline.ensure_prospect_headshots([_dixon()], conn=None) == 0


def test_upsert_prospects_resolves_before_writing(monkeypatch):
    # The choke point: every pathway writes through upsert_prospects,
    # so the resolver must run there, not in any one caller.
    seen = {}
    monkeypatch.setattr(
        pipeline, "ensure_prospect_headshots",
        lambda prospects, conn=None: seen.setdefault("n", len(prospects)) or 0)

    class _UCur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            pass

    class _UConn:
        def cursor(self):
            return _UCur()

    row = _dixon()
    row["seasons"] = []
    assert pipeline.upsert_prospects([row], _UConn()) == 1
    assert seen["n"] == 1


# ── Archive (past-class) profiles: Hyatt / Fournette ────────────────

def _archive_row(name, pos, year, sleeper_id=None):
    return {"player_name": name, "position": pos,
            "draft_class_year": year, "school": "State U",
            "actual_pick": 4, "prospect_score": 90.0,
            "production_score": 90.0, "efficiency_score": 85.0,
            "breakout_profile_score": 80.0, "competition_score": 70.0,
            "model_version": "3.7", "sleeper_id": sleeper_id}


def test_archive_row_with_sleeper_id_gets_his_photo(monkeypatch):
    from dashboard_services import rookie_api as ra
    monkeypatch.setattr(ra, "_players_index_by_name", lambda: {})
    rows = ra._shape_archive_rows([
        _archive_row("Leonard Fournette", "RB", 2017, "3969"),
        _archive_row("Jalin Hyatt", "WR", 2023, "9497"),
    ])
    by_name = {r["name"]: r for r in rows}
    assert by_name["Leonard Fournette"]["headshot_url"] == (
        "https://sleepercdn.com/content/nfl/players/thumb/3969.jpg")
    assert by_name["Jalin Hyatt"]["headshot_url"] == (
        "https://sleepercdn.com/content/nfl/players/thumb/9497.jpg")


def test_archive_row_without_id_resolves_from_players_index(monkeypatch):
    from dashboard_services import rookie_api as ra
    monkeypatch.setattr(
        ra, "_players_index_by_name",
        lambda: {ra._normalize_player_name("Jalin Hyatt"): [("9497", "WR")]})
    rows = ra._shape_archive_rows([_archive_row("Jalin Hyatt", "WR", 2023)])
    assert rows[0]["sleeper_id"] == "9497"
    assert rows[0]["headshot_url"].endswith("/9497.jpg")


def test_archive_row_with_no_resolvable_id_stays_initials(monkeypatch):
    from dashboard_services import rookie_api as ra
    monkeypatch.setattr(ra, "_players_index_by_name", lambda: {})
    rows = ra._shape_archive_rows([_archive_row("Nobody Real", "WR", 2020)])
    assert rows[0]["headshot_url"] == ""
    assert rows[0]["sleeper_id"] is None


def test_live_row_stamp_falls_back_to_sleeper_thumb():
    from dashboard_services import rookie_api as ra
    d = {"headshot_url": None, "sleeper_id": "9497"}
    ra._stamp_headshot(d)
    assert d["espnHeadshot"].endswith("/9497.jpg")
    d2 = {"headshot_url": "https://example.com/espn.png",
          "sleeper_id": "9497"}
    ra._stamp_headshot(d2)
    assert d2["espnHeadshot"] == "https://example.com/espn.png"
