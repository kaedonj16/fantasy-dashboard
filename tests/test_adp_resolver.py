"""Unit tests for the shared market-ADP resolver (dashboard_services.adp_service).

adp_service imports lightly (network calls are lazy), so these run in the pure
suite with the source fetchers monkeypatched.
"""
import sys

import pytest

from dashboard_services import adp_service as A


@pytest.fixture(autouse=True)
def _no_live_global_adp(monkeypatch):
    """These tests mock Sleeper / league-Yahoo; consensus still walks ESPN/Yahoo/MFL.
    Do not hydrate from DB or hit the live global feeds here."""
    monkeypatch.setattr(A, "ensure_global_adp_snapshot", lambda *a, **k: None)
    monkeypatch.setattr(A, "ensure_global_adp_snapshots", lambda *a, **k: None)


# ── consensus_adp ────────────────────────────────────────────────────────────

def test_consensus_single_source_kept_raw():
    assert A.consensus_adp([{"a": 3.0, "b": 20.0}]) == {"a": 3.0, "b": 20.0}
    assert A.consensus_adp([{}, {"a": 5.0}]) == {"a": 5.0}
    assert A.consensus_adp([]) == {}
    assert A.consensus_adp([{}, {}]) == {}


def test_consensus_averages_actual_adp():
    # Sources disagree on a vs b; consensus averages their actual ADP values.
    s = {"a": 1.0, "b": 2.0, "c": 3.0}   # ranks a1 b2 c3
    y = {"a": 2.0, "b": 1.0, "c": 3.0}   # ranks a2 b1 c3
    c = A.consensus_adp([s, y])
    assert c["a"] == 1.5 and c["b"] == 1.5 and c["c"] == 3.0


def test_consensus_uses_source_values_not_ordinal_ranks():
    # The values are already normalized to overall pick, so preserve their gaps.
    s = {"a": 1.0, "b": 2.0}
    big = {"a": 500.0, "b": 100.0}       # ranks b1 a2
    c = A.consensus_adp([s, big])
    assert c["a"] == 250.5
    assert c["b"] == 51.0


def test_consensus_matches_visible_source_value_average():
    sources = [
        {"ceedee": 9.5},
        {"ceedee": 10.0},
        {"ceedee": 10.7},
        {"ceedee": 14.1},
        {"ceedee": 10.4},
    ]
    assert A.consensus_adp(sources)["ceedee"] == pytest.approx(10.94)


def test_displayed_source_consensus_averages_rank_and_sleeper():
    # Rankings board: Sleeper raw 1.0 + BR Fantasy ordinal 2.0 → Cons 1.5,
    # not the raw-ADP blend that showed 3.1 next to those two columns.
    assert A.displayed_source_consensus({"sleeper": 1.0, "brfantasy": 2.0}) == 1.5
    assert A.displayed_source_consensus({"sleeper": 2.1, "brfantasy": 1.0}) == 1.6
    assert A.displayed_source_consensus({"sleeper": 4.1, "brfantasy": 4.0}) == 4.1
    assert A.displayed_source_consensus({"sleeper": 3.7, "brfantasy": 3.0}) == 3.4
    # (2.0 + 4.3) / 2 = 3.15 → 3.2, matching the modal range label.
    assert A.displayed_source_consensus({"brfantasy": 2.0, "sleeper": 4.3}) == 3.2
    assert A.displayed_source_consensus({"sleeper": 1.0, "brfantasy": 2.0, "consensus": 99.0}) == 1.5
    assert A.displayed_source_consensus({"mfl": 57.8}) is None
    assert A.displayed_source_consensus({}) is None


# ── resolve_market_adp ───────────────────────────────────────────────────────

def test_resolve_sleeper_field_by_format(monkeypatch):
    monkeypatch.setattr(A, "fetch_sleeper_adp", lambda season: {"1": {"adp_ppr": 3.0, "adp_2qb": 2.0}})
    assert A.resolve_market_adp(2026, False, "redraft", "sleeper") == {"1": 3.0}   # 1QB -> adp_ppr
    assert A.resolve_market_adp(2026, True, "redraft", "sleeper") == {"1": 2.0}    # SF  -> adp_2qb


def test_resolve_dynasty_uses_dynasty_field(monkeypatch):
    monkeypatch.setattr(A, "fetch_sleeper_adp", lambda season: {"1": {"adp_ppr": 3.0, "adp_dynasty_ppr": 8.0}})
    assert A.resolve_market_adp(2026, False, "dynasty", "sleeper") == {"1": 8.0}


def test_resolve_yahoo_is_redraft_only_and_falls_back(monkeypatch):
    monkeypatch.setattr(A, "fetch_sleeper_adp", lambda season: {"1": {"adp_dynasty_ppr": 8.0}})
    # yahoo requested on the dynasty axis is invalid -> resolver falls back to sleeper dynasty.
    assert A.resolve_market_adp(2026, False, "dynasty", "yahoo") == {"1": 8.0}


def test_resolve_consensus_omits_mfl_only_players(monkeypatch):
    # Production snapshots often have MFL ADP without draft_pct, so the 25%
    # selected-only filter cannot drop Jam Miller / Tanner Koziol. Consensus
    # must still refuse to treat MFL-only selected-only ADP as the market.
    def raw(name, season, is_sf, scoring_type, league_id=None, token=None):
        if name == "sleeper":
            return {"pollard": 87.3, "stafford": 89.6}
        if name == "mfl":
            return {"jam": 57.76, "tanner": 64.19, "pollard": 90.0, "stafford": 91.0}
        return {}
    monkeypatch.setattr(A, "_raw_source_map", raw)
    c = A.resolve_market_adp(2026, False, "redraft", "consensus")
    assert "jam" not in c and "tanner" not in c
    assert c["pollard"] == (87.3 + 90.0) / 2
    assert c["stafford"] == (89.6 + 91.0) / 2
    # The MFL source itself still returns the raw selected-only numbers.
    assert A.resolve_market_adp(2026, False, "redraft", "mfl", fallback=False)["jam"] == 57.76


def test_resolve_consensus_blends_sleeper_and_yahoo(monkeypatch):
    monkeypatch.setattr(A, "fetch_sleeper_adp", lambda season: {"a": {"adp_ppr": 1.0}, "b": {"adp_ppr": 2.0}})
    monkeypatch.setattr(A, "fetch_yahoo_adp", lambda lg, tok, season, is_sf: {"a": 2.0, "b": 1.0})
    # Equal source values in opposite order still average to a tie at 1.5.
    c = A.resolve_market_adp(2026, False, "redraft", "consensus", league_id="L", token="T")
    assert c["a"] == 1.5 and c["b"] == 1.5


def test_resolve_empty_when_no_sources(monkeypatch):
    monkeypatch.setattr(A, "fetch_sleeper_adp", lambda season: {})
    # Redraft consensus also consults Yahoo/ESPN/MFL snapshots; stub them empty
    # so "no sources" really means empty (CI/local snapshot files would otherwise
    # keep consensus non-empty even with Sleeper cleared).
    monkeypatch.setattr(A, "_yahoo_adp_source", lambda *a, **k: {})
    monkeypatch.setattr(A, "_espn_adp_source", lambda *a, **k: {})
    monkeypatch.setattr(A, "_mfl_adp_source", lambda *a, **k: {})
    monkeypatch.setattr(A, "_crawler_adp_source", lambda *a, **k: {})
    assert A.resolve_market_adp(2026, False, "redraft", "consensus") == {}


def test_resolve_sleeper_skips_999_undrafted_sentinel(monkeypatch):
    # Sleeper reports 999 for players it hasn't priced (common for rookies).
    # That sentinel must not surface as a real ADP.
    monkeypatch.setattr(A, "fetch_sleeper_adp",
                        lambda season: {"real": {"adp_dynasty_rookie": 4.0},
                                        "undrafted": {"adp_dynasty_rookie": 999.0}})
    monkeypatch.setattr(A, "_crawler_adp_source", lambda *a, **k: {})
    out = A.resolve_market_adp(2026, False, "rookie", "sleeper")
    assert out == {"real": 4.0}   # the 999 player is dropped, not shown as ADP 999


def test_consensus_rookie_ignores_sleeper_999(monkeypatch):
    # In a rookie draft Sleeper often has no ADP (all 999). Consensus must then
    # reflect BR Fantasy alone, not blend real picks against a wall of 999s.
    monkeypatch.setattr(A, "fetch_sleeper_adp",
                        lambda season: {"a": {"adp_dynasty_rookie": 999.0},
                                        "b": {"adp_dynasty_rookie": 999.0}})
    monkeypatch.setattr(A, "_crawler_adp_source", lambda season, is_sf, st: {"a": 1.1, "b": 2.6})
    c = A.resolve_market_adp(2026, False, "rookie", "consensus")
    assert c == {"a": 1.1, "b": 2.6}   # single live source kept raw, no 999 skew


def test_rookie_sleeper_falls_back_to_dynasty_adp(monkeypatch):
    # No rookie-specific Sleeper ADP, but Sleeper prices the rookies in its
    # overall dynasty ADP. The rookie axis must surface that fallback.
    monkeypatch.setattr(A, "fetch_sleeper_adp",
                        lambda season: {"a": {"adp_dynasty_ppr": 16.3},
                                        "b": {"adp_dynasty_ppr": 40.0}})
    monkeypatch.setattr(A, "_crawler_adp_source", lambda *a, **k: {})
    out = A.resolve_market_adp(2026, False, "rookie", "sleeper")
    assert out == {"a": 16.3, "b": 40.0}


def test_rookie_board_ranks_within_pool(monkeypatch):
    # Sleeper's dynasty fallback gives overall picks (16.3, 40, 200). Restricting
    # to the rookie pool and ranking turns them into a clean 1..N rookie board -
    # a rookie priced at overall 200 is still rookie pick 3, not pick 200.
    monkeypatch.setattr(A, "fetch_sleeper_adp",
                        lambda season: {"a": {"adp_dynasty_ppr": 16.3},
                                        "b": {"adp_dynasty_ppr": 200.0},
                                        "c": {"adp_dynasty_ppr": 40.0},
                                        "vet": {"adp_dynasty_ppr": 5.0}})
    monkeypatch.setattr(A, "_crawler_adp_source", lambda *a, **k: {})
    out = A.resolve_market_adp(2026, False, "rookie", "sleeper",
                               restrict_ids={"a", "b", "c"}, as_rank=True)
    # vet excluded; rookies ranked among themselves by their overall ADP.
    assert out == {"a": 1.0, "c": 2.0, "b": 3.0}


def test_rookie_consensus_blends_on_axis_within_pool(monkeypatch):
    # Consensus must blend rookie-only ranks from each source, not a rookie's
    # overall Sleeper rank against its BR Fantasy rookie rank.
    monkeypatch.setattr(A, "fetch_sleeper_adp",
                        lambda season: {"a": {"adp_dynasty_ppr": 16.3},
                                        "b": {"adp_dynasty_ppr": 40.0},
                                        "vet": {"adp_dynasty_ppr": 5.0}})
    # BR Fantasy disagrees: b ahead of a.
    monkeypatch.setattr(A, "_crawler_adp_source", lambda season, is_sf, st: {"a": 2.6, "b": 1.1})
    c = A.resolve_market_adp(2026, False, "rookie", "consensus",
                             restrict_ids={"a", "b"}, as_rank=True)
    # sleeper a<b, brfantasy b<a -> tie -> ordinal board breaks ties by id.
    assert c == {"a": 1.0, "b": 2.0}


# ── ordinal_rank_adp (option 2 display transform) ────────────────────────────

def test_ordinal_rank_makes_contiguous_board():
    # Raw ADP that never hits 1.0 (crawler-style floor) -> clean 1,2,3.
    assert A.ordinal_rank_adp({"a": 3.3, "b": 5.1, "c": 4.0}) == {"a": 1.0, "c": 2.0, "b": 3.0}


def test_ordinal_rank_ties_break_by_id_stable():
    assert A.ordinal_rank_adp({"b": 2.0, "a": 2.0}) == {"a": 1.0, "b": 2.0}


def test_ordinal_rank_empty():
    assert A.ordinal_rank_adp({}) == {}


def test_resolve_as_rank_applies_ordinal(monkeypatch):
    monkeypatch.setattr(A, "fetch_sleeper_adp",
                        lambda season: {"a": {"adp_dynasty_ppr": 3.3}, "b": {"adp_dynasty_ppr": 9.9}})
    monkeypatch.setattr(A, "_crawler_adp_source", lambda *a, **k: {})
    out = A.resolve_market_adp(2026, False, "dynasty", "sleeper", as_rank=True)
    assert out == {"a": 1.0, "b": 2.0}


# ── crawler source (size-combined dynasty/rookie ADP) ────────────────────────

class _FakeCur:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeConn:
    def __init__(self, handler):
        self._handler = handler

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params):
        return _FakeCur(self._handler(sql, params))


def _install_fake_db(monkeypatch, handler):
    import types as _t
    mod = _t.ModuleType("dashboard_services.db")
    mod.get_conn = lambda: _FakeConn(handler)
    monkeypatch.setitem(sys.modules, "dashboard_services.db", mod)


def test_crawler_redraft_yields_nothing():
    # crawler only sees startup/rookie drafts; redraft is off-axis.
    assert A.fetch_crawler_adp(2026, False, "redraft") == {}


def test_crawler_returns_avg_pick(monkeypatch):
    # SQL returns the sample-weighted average draft pick; the wrapper passes it
    # through unchanged (no size-normalization / round rescaling).
    def handler(sql, params):
        return [{"player_id": "1", "avg_pick": 6.0, "n": 30},
                {"player_id": "2", "avg_pick": 24.0, "n": 30}]
    _install_fake_db(monkeypatch, handler)
    assert A.fetch_crawler_adp(2026, False, "dynasty") == {"1": 6.0, "2": 24.0}


def test_crawler_caches_within_ttl(monkeypatch):
    # The GROUP BY is expensive; a repeat call for the same key inside the TTL
    # must be served from cache (a modal opens it several times, and concurrent
    # opens would otherwise stampede the DB).
    A._CRAWLER_ADP_CACHE.clear()
    calls = {"n": 0}

    def handler(sql, params):
        calls["n"] += 1
        return [{"player_id": "1", "avg_pick": 6.0, "n": 30}]
    _install_fake_db(monkeypatch, handler)
    first = A.fetch_crawler_adp(2099, False, "dynasty")
    second = A.fetch_crawler_adp(2099, False, "dynasty")
    assert first == second == {"1": 6.0}
    assert calls["n"] == 1   # second call hit the cache, not the DB
    A._CRAWLER_ADP_CACHE.clear()


def test_crawler_falls_back_to_latest_season(monkeypatch):
    calls = {"seasons": []}

    def handler(sql, params):
        if "MAX(season)" in sql:
            return [{"s": 2025}]
        season = params[1]
        calls["seasons"].append(season)
        if season == 2026:
            return []                       # requested season empty
        return [{"player_id": "9", "avg_pick": 12.0, "n": 50}]   # latest season has data
    _install_fake_db(monkeypatch, handler)
    out = A.fetch_crawler_adp(2026, True, "rookie")
    assert out == {"9": 12.0}
    assert calls["seasons"] == [2026, 2025]   # tried requested, then fell back


def test_resolve_dynasty_consensus_includes_crawler(monkeypatch):
    monkeypatch.setattr(A, "fetch_sleeper_adp", lambda season: {"a": {"adp_dynasty_ppr": 1.0},
                                                                "b": {"adp_dynasty_ppr": 2.0}})
    monkeypatch.setattr(A, "_crawler_adp_source", lambda season, is_sf, st: {"a": 24.0, "b": 6.0})
    # Consensus averages the actual picks supplied by both sources.
    c = A.resolve_market_adp(2026, False, "dynasty", "consensus")
    assert c["a"] == 12.5 and c["b"] == 4.0


def test_resolve_brfantasy_source_value(monkeypatch):
    monkeypatch.setattr(A, "_crawler_adp_source", lambda season, is_sf, st: {"x": 6.0, "y": 24.0})
    assert A.resolve_market_adp(2026, False, "dynasty", "brfantasy") == {"x": 6.0, "y": 24.0}


# ── adp_source_options (selector menus) ──────────────────────────────────────

def test_source_options_redraft_offers_yahoo_and_brfantasy():
    # The draft crawler now ingests keeper/redraft drafts, so BR Fantasy is a
    # redraft source alongside Yahoo. Live (14d) is selector-extra after it.
    opts = A.adp_source_options("redraft")
    values = [v for v, _label in opts]
    assert values[0] == "consensus"
    assert "yahoo" in values and "brfantasy" in values
    assert "brfantasy_live" in values
    assert values.index("brfantasy_live") > values.index("brfantasy")
    assert dict(opts)["yahoo"] == "Yahoo"
    assert dict(opts)["brfantasy"] == "BR Fantasy"
    assert dict(opts)["brfantasy_live"] == "BR Fantasy Live (14d)"


def test_source_options_dynasty_offers_brfantasy_not_yahoo():
    opts = A.adp_source_options("dynasty")
    values = [v for v, _label in opts]
    assert "brfantasy" in values and "yahoo" not in values
    assert "brfantasy_live" in values
    assert dict(opts)["brfantasy"] == "BR Fantasy"


def test_source_options_unknown_axis_falls_back_to_redraft():
    assert A.adp_source_options("bogus") == A.adp_source_options("redraft")


def test_resolve_brfantasy_live_source(monkeypatch):
    monkeypatch.setattr(
        A, "_crawler_live_adp_source",
        lambda season, is_sf, st: {"x": 5.0, "y": 18.0},
    )
    assert A.resolve_market_adp(2026, False, "dynasty", "brfantasy_live") == {
        "x": 5.0, "y": 18.0,
    }


def test_consensus_excludes_brfantasy_live(monkeypatch):
    # Live must not dilute Consensus — it would double-count recent drafts.
    monkeypatch.setattr(
        A, "fetch_sleeper_adp",
        lambda season: {"a": {"adp_dynasty_ppr": 2.0}, "b": {"adp_dynasty_ppr": 4.0}},
    )
    monkeypatch.setattr(
        A, "_crawler_adp_source",
        lambda season, is_sf, st: {"a": 6.0, "b": 8.0},
    )
    calls = {"live": 0}

    def _live(*_a, **_k):
        calls["live"] += 1
        return {"a": 99.0, "b": 99.0}

    monkeypatch.setattr(A, "_crawler_live_adp_source", _live)
    c = A.resolve_market_adp(2026, False, "dynasty", "consensus")
    assert c["a"] == 4.0 and c["b"] == 6.0
    assert calls["live"] == 0


def test_crawler_live_filters_recent_drafts(monkeypatch):
    A._CRAWLER_ADP_CACHE.clear()
    seen = {}

    def handler(sql, params):
        seen["sql"] = sql
        seen["params"] = params
        return [{"player_id": "1", "avg_pick": 4.5, "n": 8}]

    _install_fake_db(monkeypatch, handler)
    out = A.fetch_crawler_adp_live(2026, False, "dynasty", days=7, min_samples=5)
    assert out == {"1": 4.5}
    assert "make_interval" in seen["sql"]
    assert "draft_started_at" in seen["sql"]
    # draft_type, season, is_sf, days, min_samples
    assert seen["params"] == ("startup", 2026, False, 7, 5)
    A._CRAWLER_ADP_CACHE.clear()


# ── fetch_league_adp_from_db size-normalized combination ─────────────────────

def test_league_adp_db_normalizes_across_sizes(monkeypatch, tmp_path):
    # Point the cache at an empty dir so the function goes to the (faked) DB,
    # and confirm avg_pick is the size-normalized round rescaled to 12 teams.
    import utils.paths
    monkeypatch.setattr(utils.paths, "DATA_DIR", tmp_path)

    def handler(sql, params):
        if "player_values" in sql:                 # position lookup
            return [{"player_id": "1", "position": "RB"},
                    {"player_id": "2", "position": "WR"}]
        return [{"player_id": "1", "norm_round": 0.5, "sample_size": 60},   # -> pick 6.0
                {"player_id": "2", "norm_round": 2.0, "sample_size": 60}]   # -> pick 24.0
    _install_fake_db(monkeypatch, handler)

    out = A.fetch_league_adp_from_db(is_sf=False, season=2026, draft_type="startup", min_samples=10)
    assert out["1"]["avg_pick"] == 6.0
    assert out["2"]["avg_pick"] == 24.0
    assert out["1"]["adp_rank"] == 1 and out["2"]["adp_rank"] == 2
