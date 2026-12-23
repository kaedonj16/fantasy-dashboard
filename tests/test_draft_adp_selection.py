"""Draft ADP league-selection tests (Dec 2026 "find more drafts").

Covers draft_adp_crawler._leagues_to_crawl with a capturing fake
connection, in the style of test_trade_crawl_selection_timeout.py:

- The recheck lanes order by last_draft_adp_crawled_at ASC (oldest
  stamp first). The old DESC order kept re-picking the most recently
  crawled of the eligible leagues and starved the oldest stamps
  indefinitely, so drafts completed after an old crawl were never
  picked up.
- "both" mode leads with a fresh lane: current-season leagues that
  were crawled more than FRESH_RECRAWL_DAYS ago and have no stored
  draft yet, re-checked on that short cycle. Next-season leagues
  stay in the fresh lane even with a draft stored (the offseason
  startup pool), and the new lane orders newest season first so a
  just-discovered current/next-season league is not stuck behind
  the historical-season discovery flood.
- Lane caps split the batch fresh/new/existing (20/50/30), and a
  league picked by two lanes is returned once.
- Keepers (league_type 1) stay excluded in every mode.
"""
from unittest.mock import patch

from data_building.trade_intel import draft_adp_crawler as dac


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return list(self._rows)


class _CapturingConn:
    """Records executed (query, params); SELECTs return canned rows."""

    def __init__(self, rows=None):
        self.executed = []
        self._rows = rows or []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params=None):
        self.executed.append((" ".join(str(query).split()), params))
        return _FakeResult(self._rows)


def _run(mode, batch=100, rows=None, recrawl_days=30):
    conn = _CapturingConn(rows)
    with patch.object(dac, "get_conn", return_value=conn):
        out = dac._leagues_to_crawl(
            batch_size=batch, crawl_mode=mode, recrawl_days=recrawl_days)
    return out, conn.executed


# ── Oldest-first recheck ordering ────────────────────────────────────────────

def test_existing_mode_oldest_stamp_first():
    _, executed = _run("existing")
    q = executed[0][0]
    assert "ORDER BY last_draft_adp_crawled_at ASC" in q
    assert "last_draft_adp_crawled_at DESC" not in q


def test_both_mode_recheck_lanes_oldest_stamp_first():
    _, executed = _run("both")
    q = executed[0][0]
    # Fresh lane + existing lane both order oldest-first; only the
    # never-crawled lane orders by discovery recency (after season).
    assert q.count("last_draft_adp_crawled_at ASC") == 2
    assert "last_draft_adp_crawled_at DESC" not in q
    assert "discovered_at DESC" in q


def test_both_mode_new_lane_newest_season_first():
    _, executed = _run("both")
    q = executed[0][0]
    # A just-discovered current/next-season league (this week's
    # startups) must not queue behind thousands of historical-season
    # discoveries: the never-crawled lane sorts season DESC first.
    assert "ORDER BY COALESCE(season, 0) DESC, discovered_at DESC" in q


# ── Fresh lane ───────────────────────────────────────────────────────────────

def test_both_mode_fresh_lane_shape():
    _, executed = _run("both")
    q, params = executed[0]
    assert "NOT EXISTS" in q
    assert "draft_adp_drafts" in q
    # Fresh lane leads the batch (priority 0) on the short cycle, and the
    # season filter is parameterized with the current season four times
    # (COALESCE default + comparison, for both the >= current-season
    # gate and the > current-season stay-fresh clause).
    assert "0 as priority" in q
    assert params[0] == dac.FRESH_RECRAWL_DAYS
    assert params[1] == params[2] == dac._current_season()
    assert params[3] == params[4] == dac._current_season()
    # Next-season leagues stay fresh even with a draft stored.
    assert "OR COALESCE(t.season, %s) > %s" in q


def test_both_mode_lane_caps_split_batch():
    _, executed = _run("both", batch=2000, recrawl_days=30)
    _, params = executed[0]
    # (fresh_days, season x4, fresh_cap, new_cap,
    #  recrawl_days, existing_cap, total_cap)
    assert params[5] == 400    # 20% fresh
    assert params[6] == 1000   # 50% new
    assert params[7] == 30
    assert params[8] == 600    # 30% existing (remainder)
    assert params[9] == 2000


def test_both_mode_dedupes_leagues_picked_by_two_lanes():
    rows = [
        {"league_id": "a", "num_teams": 12, "is_superflex": False,
         "league_type": 2, "priority": 0},
        {"league_id": "a", "num_teams": 12, "is_superflex": False,
         "league_type": 2, "priority": 2},
        {"league_id": "b", "num_teams": 12, "is_superflex": False,
         "league_type": 2, "priority": 1},
    ]
    out, _ = _run("both", rows=rows)
    assert [r["league_id"] for r in out] == ["a", "b"]
    assert out[0]["priority"] == 0  # first (highest-priority) lane wins


# ── Invariants across modes ──────────────────────────────────────────────────

def test_all_modes_exclude_keepers():
    for mode in ("new", "existing", "both"):
        _, executed = _run(mode)
        assert "league_type IN (0, 2)" in executed[0][0]


def test_new_mode_only_uncrawled_and_no_fresh_lane():
    _, executed = _run("new")
    q = executed[0][0]
    assert "last_draft_adp_crawled_at IS NULL" in q
    assert "NOT EXISTS" not in q
