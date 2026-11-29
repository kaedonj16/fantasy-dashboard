"""Trade crawl league-selection statement timeout (Nov 2026).

The trade-recrawl cron's crawl stage died with
psycopg.errors.QueryCanceled (statement timeout) at the per-format
velocity pick in _leagues_to_crawl on 2026-11-27 and 2026-11-29: the
selection picks scan and sort trade_intel_leagues (~396k rows) once
per pick under the pooled 60s statement_timeout. _leagues_to_crawl
must raise its own timeout for the selection step only, via SET LOCAL
so the pooled fail-fast default survives for every other checkout
(the compute_adp pattern in test_get_conn_retry_scope.py).
"""
from unittest.mock import patch

import pytest

pytest.importorskip("requests")

from data_building.trade_intel import trade_crawler as tc


class _FakeResult:
    def fetchall(self):
        return []


class _CapturingConn:
    """Records every executed statement; SELECTs return no rows."""

    def __init__(self):
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params=None):
        self.executed.append(" ".join(str(query).split()))
        return _FakeResult()


def _run_selection(crawl_mode):
    conn = _CapturingConn()
    with patch.object(tc, "get_conn", return_value=conn):
        rows = tc._leagues_to_crawl(
            batch_size=100, crawl_mode=crawl_mode, recrawl_days=2)
    assert rows == []
    return conn.executed


@pytest.mark.parametrize("crawl_mode", ["new", "existing", "both"])
def test_selection_raises_statement_timeout_first(crawl_mode):
    executed = _run_selection(crawl_mode)
    assert executed[0].upper().startswith("SET LOCAL STATEMENT_TIMEOUT")
    assert "10MIN" in executed[0].upper().replace(" ", "")
    # The timeout raise is scoped to the selection step: it precedes
    # every league pick, and no later statement re-raises or resets it.
    assert all("trade_intel_leagues" in q for q in executed[1:])
    assert not any("STATEMENT_TIMEOUT" in q.upper() for q in executed[1:])


def test_both_mode_still_runs_every_pick():
    executed = _run_selection("both")
    # new + reserve + 3 per-format velocity picks + global velocity pick.
    assert len(executed) == 1 + 6
    per_format = [q for q in executed if "league_type = %s" in q]
    assert len(per_format) == 3
