"""Model 3.29 — the entry-backed mock consensus prices capital
first for live pre-draft classes (Kaedon, 2026-12-17: "make it use
the mocks and grade based on that").

The mechanism, exactly:

- market_blend.apply_market prices a player off his entry-backed
  consensus pick (rookie_mock_draft_consensus, num_mocks_used > 0)
  when one exists; otherwise the board geomean read runs exactly
  as it did through 3.28. Same capital curve, same position
  weights, same +/-10 delta cap either way.
- Seed-fallback picks (num_mocks_used = 0) are never a market
  read: latest_consensus_picks filters them out in SQL, and
  upsert_mock_consensus never persists a seed-only entry, so a
  player with no real mock entries has NO consensus row.
- Draft-complete classes are untouched: the consensus loader
  returns {} for them and apply_realized_market owns the class;
  run in the pipeline's order (market layer, then realized), the
  realized result is byte-identical to the realized-only result.

Synthetic data only; the loader tests fake the DB connection.
"""
import os
import sys

import pytest

pytest.importorskip("pandas")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "data_building"))

os.environ.setdefault("PROSPECT_MODEL", "v3")

from data_building.rookie_pipeline import market_blend as MB  # noqa: E402
from data_building.rookie_pipeline import prospect_model as pm  # noqa: E402
from data_building.rookie_pipeline.pipeline import (  # noqa: E402
    upsert_mock_consensus)


# ── version ─────────────────────────────────────────────────────

def test_model_version_is_329():
    assert pm.MODEL_VERSION == "3.29"


# ── consensus-first precedence ──────────────────────────────────

def _prospects():
    return [{"player_id": "a", "name": "Jeremiah Smith",
             "position": "WR", "school": "Ohio State"},
            {"player_id": "b", "name": "Nobody Listed",
             "position": "RB", "school": "Nowhere"}]


def _scores():
    return [{"player_id": "a", "prospect_score": 90.0,
             "talent_score": 90.0},
            {"player_id": "b", "prospect_score": 70.0,
             "talent_score": 70.0}]


def _market(_year):
    # Smith on the boards at a geomean of sqrt(2 * 8) = 4.0; the RB
    # is unlisted while a deep board is fresh.
    return {"jeremiahsmith": {
        "pfn_consensus": {"mock_adp": 2.0, "avg_rank": 1.0,
                          "board_rank": 1},
        "sticktothemodel": {"mock_adp": None, "avg_rank": None,
                            "board_rank": 8}}}


class TestConsensusFirst:
    def test_consensus_pick_beats_the_board_read(self, monkeypatch):
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        s = _scores()
        m = MB.apply_market(s, _prospects(), 2027,
                            load_market=_market,
                            load_consensus=lambda y: {"a": 20.0})
        assert m["consensus"] == 1 and m["matched"] == 1
        # Priced at the consensus pick 20, NOT the board's 4.0.
        assert s[0]["market_pick"] == pytest.approx(20.0)
        assert s[0]["market_sources"] == {"mock_consensus": 20.0}
        assert s[0]["projected_draft_capital_score"] == \
            pytest.approx(76.3)  # capital curve at pick 20, WR
        assert s[0]["prospect_score"] == pytest.approx(
            0.7 * 90 + 0.3 * 76.3)
        assert s[0]["talent_score"] == 90.0

    def test_harris_headline_arithmetic(self, monkeypatch):
        # The audit case: talent 73.00 WR, consensus pick 20 ->
        # capital 76.3 -> delta +0.99 -> grade 73.99.
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        pros = [{"player_id": "h", "name": "Jackson Harris",
                 "position": "WR", "school": "LSU"}]
        s = [{"player_id": "h", "prospect_score": 73.0,
              "talent_score": 73.0}]
        MB.apply_market(s, pros, 2027, load_market=lambda y: {},
                        load_consensus=lambda y: {"h": 20})
        assert s[0]["projected_draft_capital_score"] == \
            pytest.approx(76.3)
        assert s[0]["capital_delta"] == pytest.approx(0.99)
        assert s[0]["prospect_score"] == pytest.approx(73.99)

    def test_consensus_rescues_an_unlisted_player(self, monkeypatch):
        # No board lists the RB and a deep board is fresh: through
        # 3.28 he priced below the board (262). A real consensus
        # pick prices him at the pick instead.
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        s = _scores()
        m = MB.apply_market(s, _prospects(), 2027,
                            load_market=_market,
                            load_consensus=lambda y: {"b": 30.0})
        assert m["below_board"] == 0 and m["consensus"] == 1
        assert s[1]["market_pick"] == pytest.approx(30.0)
        assert s[1]["prospect_score"] == pytest.approx(
            MB.blend(70.0, 30.0, "RB"))


class TestBoardFallbackIntact:
    def test_no_consensus_means_328_behavior(self, monkeypatch):
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        s = _scores()
        m = MB.apply_market(s, _prospects(), 2027,
                            load_market=_market,
                            load_consensus=lambda y: {})
        assert m["consensus"] == 0 and m["matched"] == 1
        assert m["below_board"] == 1 and m["blended"] == 2
        assert s[0]["market_pick"] == pytest.approx(4.0)
        assert s[0]["prospect_score"] == pytest.approx(
            0.7 * 90 + 0.3 * 100)
        assert s[1]["market_pick"] == MB.BELOW_BOARD_PICK

    def test_consensus_loader_failure_is_soft(self, monkeypatch):
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)

        def boom(_):
            raise RuntimeError("no consensus table")

        s = _scores()
        m = MB.apply_market(s, _prospects(), 2027,
                            load_market=_market, load_consensus=boom)
        assert m["error"] is None and m["consensus"] == 0
        assert s[0]["prospect_score"] == pytest.approx(
            0.7 * 90 + 0.3 * 100)


# ── the consensus loader's gates ────────────────────────────────

class _LoaderCursor:
    def __init__(self, confirmed, rows):
        self._confirmed = confirmed
        self._rows = rows
        self.sqls = []
        self._one = None
        self._all = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.sqls.append(" ".join(str(sql).split()))
        if "draft_confirmed" in sql:
            self._one = (1,) if self._confirmed else None
        elif "rookie_mock_draft_consensus" in sql:
            self._all = self._rows

    def fetchone(self):
        return self._one

    def fetchall(self):
        return self._all


class _LoaderConn:
    def __init__(self, cur):
        self.cur = cur

    def cursor(self):
        return self.cur

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patch_conn(monkeypatch, cur):
    import dashboard_services.db as db
    monkeypatch.setattr(db, "get_conn", lambda: _LoaderConn(cur))


class TestConsensusLoader:
    def test_entry_backed_rows_come_back_as_picks(self, monkeypatch):
        cur = _LoaderCursor(False, [
            {"player_id": "ROOKIE_2027_JACKSON_HARRIS",
             "projected_pick": 20},
            {"player_id": "ROOKIE_2027_JEREMIAH_SMITH",
             "projected_pick": 1}])
        _patch_conn(monkeypatch, cur)
        out = MB.latest_consensus_picks(2027)
        assert out == {"ROOKIE_2027_JACKSON_HARRIS": 20.0,
                       "ROOKIE_2027_JEREMIAH_SMITH": 1.0}
        # The seed filter lives in the query itself: only
        # entry-backed rows (num_mocks_used > 0) can come back.
        consensus_sql = [q for q in cur.sqls
                         if "rookie_mock_draft_consensus" in q]
        assert len(consensus_sql) == 1
        assert "num_mocks_used > 0" in consensus_sql[0]

    def test_draft_confirmed_class_reads_nothing(self, monkeypatch):
        cur = _LoaderCursor(True, [
            {"player_id": "X", "projected_pick": 5}])
        _patch_conn(monkeypatch, cur)
        assert MB.latest_consensus_picks(2026) == {}
        # The consensus table is never even queried.
        assert not any("rookie_mock_draft_consensus" in q
                       for q in cur.sqls)

    def test_past_draft_window_reads_nothing(self, monkeypatch):
        import dashboard_services.db as db

        def forbidden():
            raise AssertionError("DB touched for a finished class")

        monkeypatch.setattr(db, "get_conn", forbidden)
        assert MB.latest_consensus_picks(2020) == {}

    def test_db_failure_is_soft(self, monkeypatch):
        import dashboard_services.db as db

        def boom():
            raise RuntimeError("no db")

        monkeypatch.setattr(db, "get_conn", boom)
        assert MB.latest_consensus_picks(2027) == {}


# ── seed picks are never persisted ──────────────────────────────

class _FakeCursor:
    """Minimal cursor: answers the resolver's prospect-id SELECT
    from a fixed stored-id list and records consensus INSERTs.
    (Same shape as tests/test_mock_consensus_id_resolution.py.)"""

    def __init__(self, stored_ids):
        self._stored = list(stored_ids)
        self._rows = []
        self.inserts = []
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        flat = " ".join(str(sql).split()).upper()
        if flat.startswith("SELECT PLAYER_ID FROM ROOKIE_PROSPECTS"):
            self._rows = [{"player_id": p} for p in self._stored]
            self.rowcount = len(self._rows)
        elif flat.startswith("INSERT INTO ROOKIE_MOCK_DRAFT_CONSENSUS"):
            self.inserts.append(params["player_id"])
            self.rowcount = 1
        else:  # SAVEPOINT / RELEASE
            self.rowcount = 0

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, stored_ids):
        self.cur = _FakeCursor(stored_ids)

    def cursor(self):
        return self.cur


def _entry(**over):
    entry = {
        "projected_round": 1, "projected_pick": 12,
        "projected_pick_low": 12, "projected_pick_high": 12,
        "projected_draft_capital_score": 85.0, "num_mocks_used": 2,
        "consensus_confidence": 80.0, "mock_sources": ["cbs"],
        "is_actual_pick": False,
    }
    entry.update(over)
    return entry


class TestSeedNeverPersisted:
    PID = "ROOKIE_2027_JULIAN_SAYIN"

    def test_seed_only_entry_is_not_written(self):
        conn = _FakeConn([self.PID])
        saved = upsert_mock_consensus(
            {self.PID: _entry(num_mocks_used=0,
                              mock_sources=["seed_consensus"])},
            2027, conn)
        assert saved == 0
        assert conn.cur.inserts == []

    def test_entry_backed_entry_is_written(self):
        conn = _FakeConn([self.PID])
        saved = upsert_mock_consensus({self.PID: _entry()}, 2027, conn)
        assert saved == 1
        assert conn.cur.inserts == [self.PID]

    def test_actual_pick_with_zero_mocks_is_written(self):
        # The post-draft overlay carries is_actual_pick=True with
        # whatever mock count the player had — including 0. It is
        # a real pick, not a seed read, and must persist.
        conn = _FakeConn([self.PID])
        saved = upsert_mock_consensus(
            {self.PID: _entry(num_mocks_used=0, is_actual_pick=True,
                              mock_sources=[])},
            2027, conn)
        assert saved == 1
        assert conn.cur.inserts == [self.PID]


# ── realized classes: the two-phase pipeline result is unchanged ─

class TestRealizedSupersedeUnchanged:
    def test_realized_result_matches_realized_only(self, monkeypatch):
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        pros = [{"player_id": "x", "name": "Drafted Guy",
                 "position": "WR", "school": "State"}]

        def fresh_scores():
            return [{"player_id": "x", "prospect_score": 80.0,
                     "talent_score": 80.0}]

        # Pipeline order: market layer (with a consensus read live),
        # then the realized layer over the same rows.
        s = fresh_scores()
        MB.apply_market(s, pros, 2026, load_market=lambda y: {},
                        load_consensus=lambda y: {"x": 20.0})
        MB.apply_realized_market(s, pros, {"x": 25})

        only = fresh_scores()
        MB.apply_realized_market(only, pros, {"x": 25})

        assert s[0]["prospect_score"] == only[0]["prospect_score"]
        assert s[0]["market_pick"] == 25.0
        assert s[0]["market_sources"] == {"actual": 25.0}
        assert s[0]["market_realized"] is True
        assert s[0]["capital_delta"] == only[0]["capital_delta"]
