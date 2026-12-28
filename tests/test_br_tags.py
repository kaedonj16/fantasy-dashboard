"""BR tags (Buy / Fade / Upside Shot): store, gates, grading, freeze.

The tag layer is display-only and frozen per edition; these tests pin
the store semantics (live vs expired, no retroactive season reads),
the tracker-inheritance Buy gate on the real frozen Tracker feed
(the Golden case), the pick grading bands, and the draft-era
snapshot freeze (tag_at_pick, with the pre-migration fallback).
"""
import json

import pytest

from dashboard_services import br_tags
from utils.br_tag_grading import grade_tag_at_pick, rollup


# ── Store ────────────────────────────────────────────────────────────

def _edition(season=2027, expiry="2027-09-09", calls=None):
    return {
        "edition": f"{season}-preseason", "season": season,
        "asOf": "2027-08-20", "expiry": expiry,
        "calls": calls if calls is not None else [{
            "player_id": "12501", "name": "Matthew Golden",
            "position": "WR", "team": "GB", "verb": "Buy",
            "confidence": "Medium", "evidence": ["inheritance +3.1"],
            "trigger": "a replacement signing",
        }],
    }


@pytest.fixture()
def store(tmp_path, monkeypatch):
    editions = tmp_path / "editions"
    editions.mkdir()
    monkeypatch.setattr(br_tags, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(br_tags, "EDITIONS_DIR", str(editions))
    monkeypatch.setattr(br_tags, "CURRENT_PATH",
                        str(tmp_path / "current_edition.json"))
    monkeypatch.setattr(br_tags, "LEDGER_PATH",
                        str(tmp_path / "ledger.json"))
    br_tags._cache.update(path=None, mtime=None, edition=None)
    return tmp_path


def _write_current(store, edition):
    (store / "current_edition.json").write_text(json.dumps(edition))
    (store / "editions" / f"{edition['edition']}.json").write_text(
        json.dumps(edition))
    br_tags._cache.update(path=None, mtime=None, edition=None)


def test_live_tag_and_stamp(store):
    _write_current(store, _edition())
    tag = br_tags.get_live_tag("12501")
    assert tag["verb"] == "Buy"
    assert tag["edition"] == "2027-preseason"
    assert br_tags.live_tag_map()["12501"]["confidence"] == "Medium"
    assert br_tags.live_edition_stamp()["calls"] == 1
    assert br_tags.get_live_tag("99999") is None


def test_expired_edition_is_not_live_but_stays_on_record(store):
    _write_current(store, _edition(expiry="2020-09-09"))
    assert br_tags.get_live_tag("12501") is None
    assert br_tags.live_edition_stamp() is None
    record = br_tags.tag_record("12501")
    assert record["verb"] == "Buy"
    assert record["state"] == "expired"
    by_season = br_tags.tag_for_season("12501", 2027)
    assert by_season["verb"] == "Buy"
    assert br_tags.tag_for_season("12501", 2026) is None


def test_no_edition_fails_open(store):
    assert br_tags.load_current_edition() is None
    assert br_tags.get_live_tag("12501") is None
    assert br_tags.live_tag_map() == {}


# ── Slim payload attach ──────────────────────────────────────────────

def test_slim_board_player_carries_tag(monkeypatch):
    from dashboard_services import league_players_board as lpb
    monkeypatch.setattr(
        br_tags, "get_live_tag",
        lambda pid: {"verb": "Fade", "confidence": "High",
                     "edition": "2027-preseason", "asOf": "2027-08-20",
                     "evidence": ["TD-led"], "trigger": "role growth",
                     "expiry": "2027-09-09"} if str(pid) == "1" else None)
    player = {"id": "1", "name": "X", "position": "WR", "value": 5000}
    row = lpb.slim_board_player(player, is_superflex=False)
    assert row["br_tag"]["verb"] == "Fade"
    row2 = lpb.slim_board_player(
        {"id": "2", "name": "Y", "position": "RB", "value": 4000},
        is_superflex=False)
    assert "br_tag" not in row2
    drow = lpb.slim_draft_player(player)
    assert drow["br_tag"]["verb"] == "Fade"


# ── Tracker inheritance Buy gate (the Golden case) ───────────────────

def test_tracker_inheritance_sums_and_golden_stays_balanced():
    from dashboard_services.br_tag_edition import (
        _buy_from_tracker, tracker_inheritance)
    agg = tracker_inheritance([])
    assert agg["Christian Watson"]["summed_pts"] == pytest.approx(10.5)
    assert agg["Matthew Golden"]["summed_pts"] == pytest.approx(3.1)
    calls = {c["name"]: c for c in _buy_from_tracker([])}
    # Watson clears the WR band (3.29) on his inheritance: a Buy.
    assert calls["Christian Watson"]["verb"] == "Buy"
    # Golden's +3.1 sits inside the band on the only departure in his
    # room: no call. A second departure would sum him over the band.
    assert "Matthew Golden" not in calls


def test_generate_edition_one_tag_per_player(monkeypatch):
    import dashboard_services.br_tag_edition as gen
    monkeypatch.setattr(gen, "trait_candidates", lambda notes: {})
    edition, _notes = gen.generate_edition(2027, "2026-12-28", "2027-09-09")
    pids = [c["player_id"] for c in edition["calls"]]
    assert len(pids) == len(set(pids))
    assert all(c["verb"] == "Buy" for c in edition["calls"])
    assert len(edition["calls"]) >= 20  # the real Tracker feed's heirs


# ── Grading ──────────────────────────────────────────────────────────

def test_grade_tag_at_pick_bands():
    assert grade_tag_at_pick("Fade", "Bust") == "hit"
    assert grade_tag_at_pick("Fade", "Reach") == "hit"
    assert grade_tag_at_pick("Fade", "As drafted") == "partial"
    assert grade_tag_at_pick("Fade", "Steal") == "miss"
    assert grade_tag_at_pick("Buy", "Steal") == "hit"
    assert grade_tag_at_pick("Buy", "Hit") == "hit"
    assert grade_tag_at_pick("Buy", "As drafted") == "partial"
    assert grade_tag_at_pick("Buy", "Bust") == "miss"
    assert grade_tag_at_pick("Upside Shot", "Steal") == "hit"
    assert grade_tag_at_pick("Upside Shot", "Hit", delta=8) == "hit"
    assert grade_tag_at_pick("Upside Shot", "Hit", delta=2) == "partial"
    assert grade_tag_at_pick("Upside Shot", "Bust") == "miss"
    # No performance verdict yet: pending, never a miss.
    assert grade_tag_at_pick("Fade", None) is None
    assert grade_tag_at_pick("Buy", "Injured") is None


def test_rollup_counts():
    out = rollup([("Buy", "hit"), ("Buy", "miss"), ("Fade", "hit"),
                  ("Buy", None)])
    assert out["Buy"] == {"graded": 2, "hit": 1, "partial": 0,
                          "miss": 1, "hit_rate": 0.5}
    assert out["all"]["graded"] == 3


# ── Draft-era snapshot freeze ────────────────────────────────────────

def test_snapshot_rows_carry_tag_at_pick():
    from utils.draft_snapshot import build_snapshot_rows
    rows = build_snapshot_rows(
        season=2027, draft_type="redraft", is_superflex=False,
        num_teams=12, player_ids=["1", "2"],
        br_tags={"1": {"verb": "Buy", "confidence": "Medium",
                       "edition": "2027-preseason"}})
    assert rows[0]["br_tag_verb"] == "Buy"
    assert rows[0]["br_tag_edition"] == "2027-preseason"
    assert rows[1]["br_tag_verb"] is None


class _FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def executemany(self, sql, rows):
        self.conn.calls.append(sql)
        if "br_tag_verb" in sql and self.conn.fail_tagged:
            raise RuntimeError("column does not exist")
        self.rowcount = len(rows)


class _FakeConn:
    def __init__(self, fail_tagged):
        self.fail_tagged = fail_tagged
        self.calls = []

    def cursor(self):
        return _FakeCursor(self)

    def execute(self, sql, row):
        self.calls.append(sql)
        if "br_tag_verb" in sql and self.fail_tagged:
            raise RuntimeError("column does not exist")
        return _FakeCursor(self)


def test_snapshot_write_falls_back_before_migration():
    from utils.draft_snapshot import build_snapshot_rows, write_snapshot_rows
    rows = build_snapshot_rows(
        season=2027, draft_type="redraft", is_superflex=False,
        num_teams=12, player_ids=["1", "2"],
        br_tags={"1": {"verb": "Fade", "confidence": "High",
                       "edition": "2027-preseason"}})
    conn = _FakeConn(fail_tagged=True)
    # Pre-migration database: tagged INSERT fails, base INSERT lands.
    assert write_snapshot_rows(conn, rows) == 2
    assert any("br_tag_verb" in sql for sql in conn.calls)
    conn2 = _FakeConn(fail_tagged=False)
    assert write_snapshot_rows(conn2, rows) == 2
