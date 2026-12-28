"""Dec 24 2026 site-improvement fixes for Top Movers + dynasty surfaces.

Three finds, one contract each:

1. Redraft 90d Top Movers rendered BOTH sides empty live while every
   other format/window combo populated. Root cause: the baseline search
   in _get_top_movers_uncached accepted any snapshot date with 100+
   player ROWS, including pre-redraft dynasty snapshots whose
   redraft_value is NULL for every player (redraft tracking began late
   October 2026). The join then dropped everyone. The search now only
   counts rows carrying the requested format's own value, so it walks
   forward to the first date that really has redraft data and reports
   the shorter window honestly via used_days / comparison_date.

2. Redraft 7d risers padded with +0/+1 players. Risers/fallers now
   require a minimum absolute movement (_MIN_MOVER_DELTA) and run
   short instead of padding.

3. /rankings/dynasty defaulted to Superflex sort but printed the 1QB
   column first, so the table read as mis-sorted; the trade value
   chart (deliberate 1QB sort, no format toggle) now labels its basis
   in the subtitle, and the rankings hub prints the sorting format's
   column first.

The fake DB below serves rows in the real player_value_history shape
(every value column present, NULL where a format was not tracked) and
answers the reader's three query shapes from that dataset, so the
baseline search is exercised against the real column semantics, not a
stubbed result.
"""
from __future__ import annotations

import re
from datetime import date

import pytest

import data_building.player_value_history as pvh


# ── Fake player_value_history store ─────────────────────────────────────

def _row(pid, name, *, value=None, redraft=None):
    return {
        "player_id": pid, "name": name, "position": "RB", "team": "DET",
        "value": value, "value_sf": value, "value_8": None,
        "value_12": None, "value_14": None, "sf_value_8": None,
        "sf_value_12": None, "sf_value_14": None,
        "redraft_value": redraft, "redraft_sf_value": redraft,
        "redraft_value_8": None, "redraft_value_12": None,
        "redraft_value_14": None, "redraft_sf_value_8": None,
        "redraft_sf_value_12": None, "redraft_sf_value_14": None,
    }


class _FakeCursor:
    """Answers the reader's queries from {date: [row, ...]} datasets.

    ``col`` is the value column the caller is expected to select for
    the format under test (the SQL embeds it; the fake keys off the
    same column so a query that forgot the format filter would read
    the wrong column and fail the test).
    """

    def __init__(self, dataset, col):
        self._dataset = dataset
        self._col = col
        self._result = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        if "MAX(as_of_date) AS comparison_date" in sql:
            target = params[1]
            # The fixed query filters on the format column in SQL; the
            # fake applies the same filter only when the SQL asks for
            # it, so reverting the filter reintroduces the bug here.
            filtered = f"{self._col} IS NOT NULL" in sql
            dates = [
                d for d, rows in self._dataset.items()
                if d <= target and (
                    not filtered
                    or any(r[self._col] is not None for r in rows))
            ]
            self._result = {
                "comparison_date": max(dates) if dates else None}
        elif "COUNT(DISTINCT player_id)" in sql:
            on = params[1]
            filtered = f"{self._col} IS NOT NULL" in sql
            pids = {
                r["player_id"] for r in self._dataset.get(on, [])
                if not filtered or r[self._col] is not None
            }
            self._result = {"player_count": len(pids)}
        elif "WITH latest_rows" in sql:
            latest_date, comp_date = params[1], params[3]
            latest = {r["player_id"]: r for r in self._dataset[latest_date]}
            base = {r["player_id"]: r for r in self._dataset[comp_date]}
            out = []
            for pid, lrow in latest.items():
                brow = base.get(pid)
                if brow is None:
                    continue
                lv, bv = lrow[self._col], brow[self._col]
                if lv is None or bv is None:
                    continue
                out.append({
                    "player_id": pid, "name": lrow["name"],
                    "position": lrow["position"], "team": lrow["team"],
                    "old_value": round(float(bv), 1),
                    "new_value": round(float(lv), 1),
                    "delta": round(float(lv) - float(bv), 1),
                })
            out.sort(key=lambda r: (-r["delta"], -r["new_value"]))
            self._result = out
        else:  # pragma: no cover - a new query shape needs fake support
            raise AssertionError(f"unexpected SQL: {sql[:80]}")

    def fetchone(self):
        return self._result

    def fetchall(self):
        return self._result


class _FakeConn:
    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return self._cursor


def _run_movers(monkeypatch, dataset, col, **kwargs):
    cursor = _FakeCursor(dataset, col)
    monkeypatch.setattr(pvh, "init_value_history_db", lambda: None)
    monkeypatch.setattr(
        pvh, "get_latest_snapshot_date",
        lambda source="model": max(dataset))
    monkeypatch.setattr(pvh, "get_conn", lambda: _FakeConn(cursor))
    monkeypatch.setattr(
        "utils.utils.load_model_value_table", lambda **k: [])
    monkeypatch.setattr(
        "utils.utils.load_players_index", lambda *a, **k: {})
    kwargs.setdefault("limit", 20)
    return pvh._get_top_movers_uncached(**kwargs)


def _bulk(day, *, value=None, redraft=None, n=150):
    return [_row(f"p{i}", f"Player {i}", value=value, redraft=redraft)
            for i in range(n)]


# ── Find 1: redraft 90d baseline must carry redraft values ──────────────

def test_redraft_90d_skips_pre_redraft_snapshot(monkeypatch):
    dataset = {
        # Dynasty-only snapshot: 150 rows, every redraft value NULL.
        date(2026, 9, 20): _bulk(date(2026, 9, 20), value=500.0),
        # First redraft snapshot (tracking began late October 2026).
        date(2026, 10, 28): _bulk(date(2026, 10, 28),
                                  value=510.0, redraft=400.0),
        date(2026, 12, 24): _bulk(date(2026, 12, 24),
                                  value=520.0, redraft=500.0),
    }
    out = _run_movers(monkeypatch, dataset, "redraft_value",
                      days=90, scoring_type="redraft")
    assert out["comparison_date"] == "2026-10-28"
    assert out["used_days"] == 57
    assert out["risers"], "redraft 90d must populate from the oldest redraft snapshot"
    assert all(r["delta"] == 100.0 for r in out["risers"])


def test_dynasty_90d_still_uses_old_snapshot(monkeypatch):
    dataset = {
        date(2026, 9, 20): _bulk(date(2026, 9, 20), value=500.0),
        date(2026, 12, 24): _bulk(date(2026, 12, 24), value=560.0),
    }
    out = _run_movers(monkeypatch, dataset, "value", days=90)
    assert out["comparison_date"] == "2026-09-20"
    assert out["risers"] and out["risers"][0]["delta"] == 60.0


# ── Find 2 (audit #3): movement floor, no padding ───────────────────────

def test_risers_and_fallers_require_real_movement(monkeypatch):
    base = [
        _row("a", "Big Riser", value=500.0),
        _row("b", "Tiny Riser", value=500.0),
        _row("c", "Flat", value=500.0),
        _row("d", "Tiny Faller", value=500.0),
        _row("e", "Big Faller", value=500.0),
        _row("f", "Real Riser", value=500.0),
    ]
    latest = [
        _row("a", "Big Riser", value=610.0),   # +110
        _row("b", "Tiny Riser", value=503.0),  # +3, below the floor
        _row("c", "Flat", value=500.0),        # +0
        _row("d", "Tiny Faller", value=498.0),  # -2, above the floor
        _row("e", "Big Faller", value=386.0),  # -114
        _row("f", "Real Riser", value=527.0),  # +27
    ]
    dataset = {date(2026, 12, 17): base, date(2026, 12, 24): latest}
    out = _run_movers(monkeypatch, dataset, "value", days=7)
    assert [r["name"] for r in out["risers"]] == ["Big Riser", "Real Riser"]
    assert [r["name"] for r in out["fallers"]] == ["Big Faller"]


# ── Page: honest window note when history is shorter than requested ────

def _movers_body(**overrides):
    from dashboard_services.pages.dynasty_pages import (
        build_risers_fallers_body,
    )

    movers = {
        "risers": [{"name": "Riser One", "position": "RB", "team": "DET",
                    "new_value": 500.0, "old_value": 400.0, "delta": 100.0,
                    "player_id": "p1"}],
        "fallers": [],
        "latest_date": "2026-12-24", "comparison_date": "2026-10-28",
        "used_days": 57, "requested_days": 90,
    }
    movers.update(overrides)
    return build_risers_fallers_body(
        movers, as_of_date="December 24, 2026", days=90,
        scoring_format="redraft")


def test_board_labels_shortened_window():
    body = _movers_body()
    assert "only reaches back 57 days" in body
    assert "Comparing 2026-10-28 to 2026-12-24" in body


def test_board_no_note_when_window_is_covered():
    body = _movers_body(comparison_date="2026-09-25", used_days=90)
    assert "only reaches back" not in body


# ── Find 3 (audit #2): rankings hub sorting column first ────────────────

_ROWS = [
    {"name": "Jahmyr Gibbs", "position": "RB", "team": "DET",
     "age": 24, "value": 1091.0, "sf_value": 1013.0},
    {"name": "Jaxon Smith-Njigba", "position": "WR", "team": "SEA",
     "age": 24, "value": 1075.0, "sf_value": 1064.0},
]


def _row_cells(body, name):
    m = re.search(
        rf"<tr><td class=\"rnk-rank\">\d+</td>.*?{re.escape(name)}.*?</tr>",
        body, re.S)
    assert m, f"row for {name} not found"
    return re.findall(r'<td class="rnk-val[^"]*"[^>]*>([\d.]+)</td>', m.group(0))


def _header_order(body):
    head = re.search(r"<thead>(.*?)</thead>", body, re.S).group(1)
    return re.findall(r'<th class="rnk-val">(\w+)</th>', head)


def test_rankings_hub_default_prints_1qb_first():
    from dashboard_services.pages.dynasty_pages import (
        build_rankings_hub_body,
    )

    # No format argument: the hub defaults to 1QB, the same basis as
    # the trade value chart and the site's other dynasty surfaces.
    body = build_rankings_hub_body(list(_ROWS), as_of_date="December 24, 2026")
    assert "Ranked in 1QB order." in body
    assert _header_order(body) == ["1QB", "SF"]
    assert body.index("Jahmyr Gibbs") < body.index("Jaxon Smith-Njigba")
    assert _row_cells(body, "Jahmyr Gibbs") == ["1091", "1013"]


def test_rankings_hub_sf_toggle_prints_sf_first():
    from dashboard_services.pages.dynasty_pages import (
        build_rankings_hub_body,
    )

    body = build_rankings_hub_body(
        list(_ROWS), as_of_date="December 24, 2026", format="sf")
    assert "Ranked in Superflex order." in body
    assert _header_order(body) == ["SF", "1QB"]
    # JSN is #1 by SF; his first value cell is the SF value he sorts by.
    assert body.index("Jaxon Smith-Njigba") < body.index("Jahmyr Gibbs")
    assert _row_cells(body, "Jaxon Smith-Njigba") == ["1064", "1075"]


def test_rankings_hub_1qb_prints_1qb_first():
    from dashboard_services.pages.dynasty_pages import (
        build_rankings_hub_body,
    )

    body = build_rankings_hub_body(
        list(_ROWS), as_of_date="December 24, 2026", format="1qb")
    assert "Ranked in 1QB order." in body
    assert _header_order(body) == ["1QB", "SF"]
    assert body.index("Jahmyr Gibbs") < body.index("Jaxon Smith-Njigba")
    assert _row_cells(body, "Jahmyr Gibbs") == ["1091", "1013"]


def test_value_chart_labels_its_1qb_basis():
    from dashboard_services.pages.dynasty_pages import (
        build_dynasty_value_chart_body,
    )

    body = build_dynasty_value_chart_body(
        list(_ROWS), as_of_date="December 2026")
    assert "Ranked by 1QB value" in body
    # The chart's deliberate 1QB sort is unchanged: Gibbs still first.
    assert body.index("Jahmyr Gibbs") < body.index("Jaxon Smith-Njigba")
