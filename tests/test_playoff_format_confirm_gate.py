"""Playoff-format confirmation gate for regular playoff odds.

Regression for the claims-audit odds finding (Fleaflicker 92916, 2026):
bye probability was nonzero only in weeks 1-3 (avg 9.26%, max 98%) and
exactly 0 from week 10 on, because the early sims ran on the adapter's
6-team default (2 byes) before league_rules derived the real 8-team /
0-bye format around week 10. The format record existed the whole time
-- it sat at default_unverified -- but nothing in the odds path checked
its source, so odds computed against a field that never existed were
shown with full bye/seed claims and frozen as snapshots.

The rule now: odds trust a format only when it is provider-confirmed
(feed published it, a user confirmed it, or it was derived from the
provider's own prior-season bracket). On an unconfirmed format the sim
marks every row ``format_unconfirmed``, nulls the bye/seed claims, and
the snapshot/outcome writers refuse to freeze the rows.
"""
from contextlib import contextmanager

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

import pandas as pd  # noqa: E402

import data_building.simulate_playoff_odds as spo  # noqa: E402
from dashboard_services import claims_history as ch  # noqa: E402
from dashboard_services import playoff_odds_history as H  # noqa: E402
from utils import league_rules as lr  # noqa: E402


# ── helpers ─────────────────────────────────────────────────────────────

def _record(source, **kw):
    rec = lr._blank_record("fleaflicker", "92916", 2026)
    rec["source"] = source
    rec.update(kw)
    return rec


def _ctx(settings):
    return {
        "platform": "fleaflicker", "league_id": "92916", "season": 2026,
        "league_settings": dict(settings),
        "rosters": [{"roster_id": i} for i in range(1, 13)],
    }


def _completed_ctx(record):
    """A 12-team league whose regular season is finished (14 games
    each, playoffs start week 15), with the provider settings carrying
    the adapter's 6-team default and the rules record overlaid."""
    n = 12
    stats = pd.DataFrame({
        "owner": [f"Team {i}" for i in range(1, n + 1)],
        "Wins": [14 - i for i in range(1, n + 1)],
        "Losses": [i - 1 for i in range(1, n + 1)],
        "Ties": [0] * n,
        "PF": [2000.0 - 50.0 * i for i in range(1, n + 1)],
        "PA": [1500.0] * n,
        "G": [14] * n,
    })
    ctx = {
        "platform": "fleaflicker",
        "league_id": "92916",
        "season": 2026,
        "current_week": 15,
        "league_settings": {"playoff_week_start": 15, "playoff_teams": 6},
        "team_stats": stats,
        "roster_map": {i: f"Team {i}" for i in range(1, n + 1)},
        "rosters": [{"roster_id": i} for i in range(1, n + 1)],
        "roster_positions": [],
    }
    if record is not None:
        lr.apply_rules_overlay(ctx, record=record)
    return ctx


# ── overlay stamps + trust helper ───────────────────────────────────────

def test_overlay_stamps_default_unverified_as_unconfirmed():
    ctx = _ctx({"playoff_teams": 6, "playoff_week_start": 15})
    lr.apply_rules_overlay(ctx, record=_record(
        lr.SOURCE_DEFAULT, playoff_teams=6, playoff_week_start=15))
    assert ctx["league_settings"]["playoff_format_source"] == lr.SOURCE_DEFAULT
    assert ctx["league_settings"]["playoff_format_confirmed"] is False
    assert lr.playoff_format_confirmed(ctx) is False


def test_overlay_stamps_derived_as_confirmed_for_odds():
    ctx = _ctx({"playoff_teams": 6, "playoff_week_start": 15})
    lr.apply_rules_overlay(ctx, record=_record(
        lr.SOURCE_DERIVED, playoff_teams=8, playoff_week_start=15))
    # Derived corrects the field AND counts as confirmed for regular
    # odds (it still does not earn the championship verification flag).
    assert ctx["league_settings"]["playoff_teams"] == 8
    assert ctx["league_settings"]["playoff_format_confirmed"] is True
    assert ctx["league_settings"]["playoff_format_verified"] is False
    assert lr.playoff_format_confirmed(ctx) is True


def test_helper_trust_line_by_source():
    for source, expected in (
        (lr.SOURCE_USER_CONFIRMED, True),
        (lr.SOURCE_FEED, True),
        (lr.SOURCE_DERIVED, True),
        (lr.SOURCE_DEFAULT, False),
    ):
        ctx = {"_league_rules": {"source": source}}
        assert lr.playoff_format_confirmed(ctx) is expected, source


def test_helper_fleaflicker_adapter_defaults_earn_no_trust():
    # A Fleaflicker ctx that never saw the overlay: its settings are
    # adapter defaults its API never published (the adapter itself
    # stamps playoff_format_verified=False), so no trust without a
    # record. A Sleeper ctx's settings came straight from the payload.
    flea = {
        "platform": "fleaflicker",
        "league_settings": {"playoff_teams": 6,
                            "playoff_format_verified": False},
    }
    assert lr.playoff_format_confirmed(flea) is False
    sleeper = {
        "platform": "sleeper",
        "league_settings": {"playoff_teams": 6},
    }
    assert lr.playoff_format_confirmed(sleeper) is True


# ── sim behavior ────────────────────────────────────────────────────────

def test_provider_format_used_from_week_one_when_derived():
    # The provider-derived format (8 teams, 0 byes) differs from the
    # adapter default in the raw settings (6 teams, 2 byes). With the
    # record resolved before the first computation, the sim must use
    # 8 from the start: exactly 8 teams make the field, nobody gets a
    # bye, and no row is marked unconfirmed.
    ctx = _completed_ctx(_record(
        lr.SOURCE_DERIVED, playoff_teams=8, playoff_week_start=15))
    out = spo.simulate_playoff_odds(ctx, platform="fleaflicker")
    assert len(out) == 12
    made = [r for r in out if r["playoff_pct"] == 100.0]
    assert len(made) == 8
    assert all(r["bye_pct"] == 0.0 for r in out)
    assert all(not r.get("format_unconfirmed") for r in out)


def test_unconfirmed_format_marks_rows_and_strips_bye_seed_claims():
    # The 92916 weeks 1-3 shape: record still default_unverified, sim
    # running on the 6-team adapter default. Rows may be shown as
    # provisional playoff odds, but the bye/seed claims (which were
    # the confidently-wrong part) must not survive.
    ctx = _completed_ctx(_record(
        lr.SOURCE_DEFAULT, playoff_teams=6, playoff_week_start=15))
    out = spo.simulate_playoff_odds(ctx, platform="fleaflicker")
    assert out
    assert all(r.get("format_unconfirmed") is True for r in out)
    assert all(r["bye_pct"] is None for r in out)
    assert all(r["first_seed_pct"] is None for r in out)
    assert all(r["bye_if_win"] is None for r in out)
    assert all(r["first_seed_if_win"] is None for r in out)


# ── freeze refusal ──────────────────────────────────────────────────────

class _FakeCur:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, writes):
        self._writes = writes

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        if "INSERT INTO" in sql:
            self._writes.append(params)
        return _FakeCur([])


def _install_history(monkeypatch, writes):
    monkeypatch.setattr(H, "_TABLE_READY", True)
    monkeypatch.setattr(H, "_DAILY_TABLE_READY", True)
    monkeypatch.setattr(H, "get_conn", lambda: _FakeConn(writes))


def test_unconfirmed_rows_are_never_frozen(monkeypatch):
    writes = []
    _install_history(monkeypatch, writes)
    rows = [
        {"roster_id": 1, "playoff_pct": 90.0, "bye_pct": None,
         "first_seed_pct": None, "format_unconfirmed": True},
        {"roster_id": 2, "playoff_pct": 40.0, "bye_pct": None,
         "first_seed_pct": None, "format_unconfirmed": True},
    ]
    H.record_and_movement("92916", 2026, 3, rows, write=True)
    H.record_daily_and_movement("92916", 2026, rows, write=True)
    assert H.record_daily_title_probabilities("92916", 2026, rows) == 0
    assert writes == []


def test_confirmed_rows_still_freeze(monkeypatch):
    writes = []
    _install_history(monkeypatch, writes)
    rows = [
        {"roster_id": 1, "team_name": "A", "wins": 9, "losses": 4,
         "playoff_pct": 90.0, "bye_pct": 20.0, "first_seed_pct": 5.0,
         "miss_pct": 10.0, "avg_final_wins": 10.0,
         "avg_final_losses": 5.0},
        {"roster_id": 2, "team_name": "B", "wins": 8, "losses": 5,
         "playoff_pct": 40.0, "bye_pct": 0.0, "first_seed_pct": 0.0,
         "miss_pct": 60.0, "avg_final_wins": 9.0,
         "avg_final_losses": 6.0},
    ]
    H.record_and_movement("92916", 2026, 3, rows, write=True)
    assert writes, "confirmed rows must still snapshot as before"


# ── outcome freeze refusal ──────────────────────────────────────────────

class _ClaimsCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def executemany(self, sql, rows):
        self.conn.many.append((sql, list(rows)))
        return self

    def execute(self, sql, params=()):
        self.conn.calls.append((sql, params))
        return self


class _ClaimsConn:
    def __init__(self):
        self.calls = []
        self.many = []

    def execute(self, sql, params=()):
        self.calls.append((sql, params))
        return _ClaimsCursor(self)

    def cursor(self):
        return _ClaimsCursor(self)

    def commit(self):
        pass


def test_outcome_freeze_refuses_unconfirmed_rows(monkeypatch):
    conn = _ClaimsConn()

    @contextmanager
    def _cm():
        yield conn

    monkeypatch.setattr(ch, "_get_conn", lambda: _cm())
    monkeypatch.setattr(ch, "_TABLES_READY", True)
    rows = [
        {"roster_id": 1, "team_name": "Alpha", "is_complete": True,
         "playoff_pct": 100.0, "bye_pct": None, "first_seed_pct": None,
         "format_unconfirmed": True},
        {"roster_id": 2, "team_name": "Beta", "is_complete": True,
         "playoff_pct": 0.0, "bye_pct": None, "first_seed_pct": None,
         "format_unconfirmed": True},
    ]
    assert ch.record_playoff_outcomes(
        "fleaflicker", "92916", 2026, rows) is False
    assert conn.many == []
