"""Tests for the prospect rankings redesign (synthetic data, no DB needed)."""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dashboard_services.rookie_api import (
    _build_advanced_metrics,
    _clip100,
    _compute_breakout_age,
    _grade_breakout_age,
    _grade_cmp,
    _grade_dominator,
    _grade_market_share,
    _grade_speed_score,
    _grade_td_int,
    _grade_ypa,
    _grade_ypc,
    _grade_ypr,
)
from dashboard_services.pages.rookies_page import build_prospects_body

def _page_html():
    """Body + the externalized prospects bundle (static/prospects.js,
    Batch 1 shell diet): page-JS assertions read both together."""
    from pathlib import Path as _P
    _js = (_P(__file__).parent.parent / "static" / "prospects.js").read_text(encoding="utf-8")
    return build_prospects_body(False) + "\n" + _js



class TestDisplayGrades:
    def test_clip100_bounds(self):
        assert _clip100(150) == 99.9
        assert _clip100(-5) == 0.0
        assert _clip100(None) is None
        assert _clip100("bad") is None

    def test_dominator_anchors_on_model_elite_mark(self):
        # Average (0.20) -> C (75); elite (0.35+) -> 99.9.
        assert _grade_dominator(0.35) == 99.9
        assert _grade_dominator(0.20) == 74.9
        assert _grade_dominator(None) is None

    def test_breakout_age_display_scale(self):
        # Display grading: average (~20.5-21) reads as C, not F.
        assert _grade_breakout_age(19.1, "WR") == 95.6
        assert _grade_breakout_age(20.8, "WR") == 73.2
        assert _grade_breakout_age(20.8, "QB") == 83.6  # shifted scale
        assert _grade_breakout_age(None, "WR") is None

    def test_efficiency_grades(self):
        assert _grade_ypr(18.0) == 99.9
        assert _grade_ypc(7.0) == 99.9
        assert _grade_market_share(0.35) == 99.9
        assert _grade_speed_score(120.0) == 99.9
        assert _grade_cmp(70.0) == 99.9
        assert _grade_td_int(4.0) == 99.9
        assert _grade_ypa(9.5) == 99.9
        assert _grade_ypr(None) is None


class TestBreakoutAge:
    def test_first_season_over_threshold(self):
        seasons = [
            {"season": 2023, "dominator_rating": 0.18},
            {"season": 2024, "dominator_rating": 0.31},
            {"season": 2025, "dominator_rating": 0.38},
        ]
        assert _compute_breakout_age(seasons, 20.4, "WR") == 19.4

    def test_position_thresholds(self):
        # TE threshold is 0.12; a 0.15 TE season counts as a breakout.
        seasons = [{"season": 2025, "dominator_rating": 0.15}]
        assert _compute_breakout_age(seasons, 21.5, "TE") == 21.5
        # Same dominator is not a breakout for a WR (threshold 0.25).
        assert _compute_breakout_age(seasons, 20.4, "WR") is None

    def test_qb_uses_pass_share_proxy(self):
        seasons = [
            {"season": 2024, "pass_yards": 2800, "team_total_yards": 5000},
            {"season": 2025, "pass_yards": 3500, "team_total_yards": 5000},
        ]
        assert _compute_breakout_age(seasons, 21.1, "QB") == 21.1

    def test_never_broke_out_returns_none(self):
        seasons = [{"season": 2025, "dominator_rating": 0.10}]
        assert _compute_breakout_age(seasons, 21.0, "WR") is None
        assert _compute_breakout_age([], 21.0, "WR") is None
        assert _compute_breakout_age(None, 21.0, "WR") is None
        assert _compute_breakout_age(seasons, None, "WR") is None


class TestAdvancedMetrics:
    def _row(self, pos="WR"):
        return {"position": pos, "age": 20.4,
                "efficiency_score": 84, "production_score": 90}

    def test_wr_metric_set(self):
        seasons = [{"season": 2025, "dominator_rating": 0.38,
                    "market_share_yards": 0.34, "market_share_tds": 0.28,
                    "yds_per_reception": 15.9}]
        adv = _build_advanced_metrics("WR", seasons, {"speed_score": 112}, self._row())
        # 2026-12-01 consistency pass: cross-season rows carry "Best "
        # labels, and dominator appears exactly once (the old list had
        # both "Dominator" and "Best Dominator" for the same stat).
        assert [a["label"] for a in adv] == [
            "Breakout Age", "Best Yds/Rec",
            "Best Mkt Share", "Best TD Share", "Best Tgt/Gm", "Best Catch%",
            "Speed Score", "Efficiency",
            "Best Dominator", "Career Yds/Rec", "Rec Yds/Gm",
        ]
        by_label = {a["label"]: a for a in adv}
        assert by_label["Best Dominator"]["raw"] == "38%"
        assert by_label["Best Dominator"]["grade"] == 99.9  # 0.38 / 0.267, capped below 100
        assert by_label["Best Yds/Rec"]["raw"] == "15.9"
        assert by_label["Speed Score"]["raw"] == "112"
        assert by_label["Best TD Share"]["raw"] == "28%"
        assert by_label["Best TD Share"]["grade"] == 99.9  # 0.28 / 0.20, capped below 100
        # Efficiency grade is the component score itself (84), not the
        # mid-to-C rescale, so it matches the Grade Breakdown bar.
        eff = next(a for a in adv if a["label"] == "Efficiency")
        assert eff["raw"] == "84"
        assert eff["grade"] == 84.0

    def test_decimal_inputs_from_psycopg(self):
        # Regression: psycopg returns NUMERIC columns as Decimal. A Decimal
        # recruiting_score used to kill _build_advanced_metrics outright
        # (Decimal - float TypeError in _rescale_mid_to_c), which the detail
        # endpoint swallowed, leaving the modal with NO advanced metrics.
        from decimal import Decimal
        seasons = [{"season": 2025, "dominator_rating": Decimal("0.315"),
                    "market_share_yards": Decimal("0.305"),
                    "market_share_tds": Decimal("0.333"),
                    "yds_per_reception": Decimal("19.08"),
                    "games_played": 7, "targets": 61, "receptions": 48}]
        row = self._row()
        row["recruiting_score"] = Decimal("88.5")
        row["recruit_stars"] = Decimal("5")
        adv = _build_advanced_metrics("WR", seasons, {}, row)
        by_label = {a["label"]: a for a in adv}
        assert by_label["Best Dominator"]["raw"] == "32%"
        assert by_label["Best Dominator"]["grade"] is not None
        assert by_label["Best Mkt Share"]["raw"] == "30%"
        # Recruiting is a Grade Breakdown component, never an advanced row,
        # even when the rankings row carries recruiting data.
        assert "Recruiting" not in by_label

    def test_te_uses_wr_set(self):
        adv = _build_advanced_metrics("TE", [], {}, self._row("TE"))
        assert [a["label"] for a in adv][1] == "Best Yds/Rec"

    def test_rb_metric_set(self):
        seasons = [{"season": 2025, "dominator_rating": 0.33,
                    "market_share_yards": 0.29, "yds_per_carry": 6.8,
                    "rush_yards": 1400, "receiving_yards": 300, "games_played": 12}]
        adv = _build_advanced_metrics("RB", seasons, {"speed_score": 118},
                                      self._row("RB"))
        assert [a["label"] for a in adv] == [
            "Best Dominator", "Breakout Age", "Best Yds/Carry", "Best Scrim Yds/Gm",
            "Best Mkt Share", "Best TD Share", "Speed Score", "Efficiency",
        ]
        assert adv[2]["raw"] == "6.8"
        scrim = next(a for a in adv if a["label"] == "Best Scrim Yds/Gm")
        assert scrim["raw"] == "141.7"  # 1700 / 12
        assert scrim["grade"] == 99.9  # capped below 100

    def test_qb_metric_set(self):
        seasons = [{"season": 2025, "completion_pct": 67.2, "td_int_ratio": 3.1,
                    "yds_per_attempt": 8.9, "pass_yards": 3500, "pass_tds": 30,
                    "interceptions": 8, "pass_attempts": 400,
                    "team_total_yards": 5000}]
        adv = _build_advanced_metrics(
            "QB", seasons, {},
            {"position": "QB", "age": 21.1,
             "efficiency_score": 90, "production_score": 90})
        assert [a["label"] for a in adv] == [
            "Best Cmp%", "Best TD:INT", "Best Yds/Att", "Best AY/A",
            "Best Rush Yds/Gm", "Best Yds/Carry", "Best Rush TDs",
            "Breakout Age", "Efficiency", "Production",
        ]
        assert adv[0]["raw"] == "67%"
        assert adv[1]["raw"] == "3.1"
        aya = next(a for a in adv if a["label"] == "Best AY/A")
        assert aya["raw"] == "9.3"  # (3500 + 600 - 360) / 400
        assert aya["grade"] == 89.0  # 9.35 / 10.5
        # Efficiency shows the component score itself; Production (also a
        # component) keeps the mid-to-C rescale by design.
        eff = next(a for a in adv if a["label"] == "Efficiency")
        assert eff["grade"] == 90.0
        prod = next(a for a in adv if a["label"] == "Production")
        assert prod["grade"] == 70.0  # 50 + (90 - 50) * 0.5

    def test_missing_data_degrades_to_nulls(self):
        adv = _build_advanced_metrics(
            "WR", [], {}, {"position": "WR", "age": None,
                           "efficiency_score": None, "production_score": None})
        assert len(adv) == 11  # v3.2 marks rows in, Recruiting row out, duplicate Dominator row out (2026-12-01)
        assert all(a["raw"] is None and a["grade"] is None for a in adv)

    def test_speed_score_derived_from_forty_and_weight(self):
        # No official speed_score stored, but forty + weight exist.
        seasons = [{"season": 2025, "dominator_rating": 0.31,
                    "market_share_yards": 0.30, "yds_per_carry": 7.1}]
        adv = _build_advanced_metrics(
            "RB", seasons, {"forty_yard": 4.53},
            {"position": "RB", "age": 21.5, "weight_lbs": 195,
             "efficiency_score": 80, "production_score": 80})
        speed = next(a for a in adv if a["label"] == "Speed Score")
        assert speed["raw"] == "92.6"
        assert speed["grade"] == 77.2

    def test_recruiting_metric_absent_even_when_scored(self):
        # Kaedon's ruling: Recruiting is not an advanced-metrics row. It
        # stays a Grade Breakdown component only, even with data present.
        adv = _build_advanced_metrics(
            "WR", [], {},
            {"position": "WR", "age": None, "efficiency_score": None,
             "production_score": None, "recruiting_score": 85,
             "recruit_stars": 4})
        assert "Recruiting" not in [a["label"] for a in adv]


class TestPageBuilder:
    def test_redesign_markers_present(self):
        # Markers for the current approved design set (native board +
        # the single-scroll report-card modal, 2026-11-24). The tabbed
        # modal's markers (rkHeadshot, rk-adv-tbl, m-season-table) were
        # superseded by that design and are gone.
        html = _page_html()
        for marker in (
            "pr-tier-divider-line",   # tier breaks, native board grammar
            "data-pr-sort-col",       # sortable native board header
            "rc-initials",            # report-card initials tile
            "brUndoToast",            # shared undo toast for the watchlist
            "rc-metric-row",          # metric breakdown rows
            "rc-table",               # season-by-season table
            "/api/prospects/player/",       # detail bundle endpoint
            "/api/prospects/comparables/",  # historical comparables endpoint
        ):
            assert marker in html, marker

    def test_no_value_or_fantasy_adp(self):
        html = build_prospects_body(False)
        assert '<option value="value">' not in html
        assert '<option value="adp">' not in html
        # The approved board has no Mock column or mock sort; sorting is
        # by rank, the three board percentiles, or name.
        assert '<option value="mock">' not in html
        assert '<option value="prod">' in html
        assert '<option value="eff">' in html
        assert '<option value="brk">' in html
        assert "rkSettingsPanel" not in html


class TestHeadshots:
    def test_espn_headshot_url_format(self):
        from data_building.rookie_pipeline.espn_scraper import _ESPN_HEADSHOT_URL
        url = _ESPN_HEADSHOT_URL.format(id="5079369")
        assert url == ("https://a.espncdn.com/i/headshots/college-football/"
                       "players/full/5079369.png")

    def test_fetch_espn_headshots_uses_cache(self):
        # Roster API path: mock the HTTP layer so no network is needed.
        from data_building.rookie_pipeline import espn_scraper as es

        orig_get = es._get

        def fake_get(url, params=None, headers=None):
            class FakeResp:
                def json(self):
                    if "teams/" in url and "roster" in url:
                        return {"athletes": [{"position": "RB", "items": [
                            {"fullName": "Jeremiyah Love",
                             "headshot": {"href": "https://a.espncdn.com/i/headshots/college-football/players/full/1234567.png"}},
                        ]}]}
                    # teams list
                    return {"sports": [{"leagues": [{"teams": [
                        {"team": {"id": "87", "displayName": "Notre Dame",
                                  "shortDisplayName": "Notre Dame"}},
                    ]}]}]}
            return FakeResp()

        es._get = fake_get
        try:
            out = es.fetch_espn_headshots(
                ["Jeremiyah Love"], 2027,
                prospects_meta=[{"name": "Jeremiyah Love",
                                 "school": "Notre Dame", "position": "RB"}],
                delay=0,
            )
        finally:
            es._get = orig_get
        assert out["jeremiyah love"] == (
            "https://a.espncdn.com/i/headshots/college-football/"
            "players/full/1234567.png")


class TestProspectDraftClass:
    def test_turns_over_around_week_four(self):
        from datetime import date
        from data_building.rookie_pipeline import pipeline as pl
        assert pl.get_active_rookie_class(date(2026, 10, 9)) == 2027
        assert pl.get_active_rookie_class(date(2026, 9, 20)) == 2027
        assert pl.get_active_rookie_class(date(2026, 9, 19)) == 2026
        assert pl.get_active_rookie_class(date(2026, 9, 1)) == 2026
        assert pl.get_active_rookie_class(date(2026, 8, 31)) == 2026
        assert pl.get_active_rookie_class(date(2027, 2, 15)) == 2027
        assert pl.get_active_rookie_class(date(2027, 5, 1)) == 2027
        assert pl.get_active_rookie_class(date(2026, 4, 1)) == 2026


class TestBundledSeed2027:
    def test_bundled_seed_loads_for_2027(self):
        from data_building.rookie_pipeline.ingestion import get_seed_prospects, normalize_prospect
        seed = get_seed_prospects(2027)
        assert len(seed) >= 50
        positions = {p["position"] for p in seed}
        assert {"QB", "RB", "WR", "TE"} <= positions
        normed = [normalize_prospect(p) for p in seed]
        assert len(normed) == len(seed)
        assert all(p.get("draft_class_year") == 2027 for p in seed)


class TestCfbdRosterBio:
    def test_fills_missing_measurements(self, monkeypatch):
        import data_building.rookie_pipeline.ingestion as ing
        monkeypatch.setattr(ing, "_cfbd_get", lambda path, params=None, retries=2: [
            {"firstName": "Arch", "lastName": "Manning", "height": 76, "weight": 225},
        ])
        monkeypatch.setattr(ing, "CFBD_KEY", "test")
        prospects = [{"name": "Arch Manning", "height_inches": None, "weight_lbs": None}]
        out = ing._enrich_bio_from_cfbd_roster(prospects, 2027)
        assert out[0]["height_inches"] == 76
        assert out[0]["weight_lbs"] == 225

    def test_no_key_noop(self, monkeypatch):
        import data_building.rookie_pipeline.ingestion as ing
        monkeypatch.setattr(ing, "CFBD_KEY", "")
        prospects = [{"name": "Arch Manning", "height_inches": None, "weight_lbs": None}]
        assert ing._enrich_bio_from_cfbd_roster(prospects, 2027) == prospects


class TestBreakoutDiscovery:
    def _fake_cfbd(self, path, params=None, retries=2):
        if path == "/roster":
            return [
                {"firstName": "Breakout", "lastName": "Star", "year": 4, "team": "Kansas"},
                {"firstName": "Young", "lastName": "Phenom", "year": 2, "team": "Georgia"},
            ]
        if path == "/stats/player/season" and (params or {}).get("category") == "passing":
            return [
                {"player": "Breakout Star", "position": "QB", "team": "Kansas", "statType": "YDS", "stat": 2800},
                {"player": "Young Phenom", "position": "QB", "team": "Georgia", "statType": "YDS", "stat": 2700},
            ]
        return []

    def test_finds_eligible_new_leaders(self, monkeypatch):
        import data_building.rookie_pipeline.ingestion as ing
        monkeypatch.setattr(ing, "_cfbd_get", self._fake_cfbd)
        monkeypatch.setattr(ing, "CFBD_KEY", "test")
        found = ing.discover_breakout_prospects(2027, {"Some Veteran"})
        assert len(found) == 1
        assert found[0]["name"] == "Breakout Star"
        assert found[0]["draft_class_year"] == 2027
        assert found[0]["source"] == "cfbd_discovery"

    def test_excludes_known_and_ineligible(self, monkeypatch):
        import data_building.rookie_pipeline.ingestion as ing
        monkeypatch.setattr(ing, "_cfbd_get", self._fake_cfbd)
        monkeypatch.setattr(ing, "CFBD_KEY", "test")
        found = ing.discover_breakout_prospects(2027, {"Breakout Star"})
        assert found == []

    def test_no_key_returns_empty(self, monkeypatch):
        import data_building.rookie_pipeline.ingestion as ing
        monkeypatch.setattr(ing, "CFBD_KEY", "")
        assert ing.discover_breakout_prospects(2027, set()) == []


class TestSportradarTrialSkip:
    def test_trial_skips_prospect_fetch(self, monkeypatch):
        import data_building.rookie_pipeline.ingestion as ing
        monkeypatch.setattr(ing, "SPORTRADAR_KEY", "test")
        monkeypatch.setattr(ing, "SPORTRADAR_ACCESS", "trial")
        called = []
        monkeypatch.setattr(ing, "_sportradar_get", lambda path: called.append(path) or {})
        assert ing.fetch_sportradar_prospects(2027) == []
        assert called == []


class TestSeedConsensus:
    def test_builds_consensus_from_seed_picks(self):
        from data_building.rookie_pipeline.pipeline import build_seed_consensus
        prospects = [
            {"player_id": "ROOKIE_2027_arch_manning", "name": "Arch Manning",
             "position": "QB", "school": "Texas", "projected_pick": 1},
            {"player_id": "ROOKIE_2027_nobody", "name": "Nobody Real",
             "position": "WR", "school": "Nowhere"},
        ]
        sc = build_seed_consensus(prospects)
        assert len(sc) == 1
        entry = sc["ROOKIE_2027_arch_manning"]
        assert entry["projected_pick"] == 1
        assert entry["projected_round"] == 1
        assert entry["projected_draft_capital_score"] == 100.0
        assert entry["mock_sources"] == ["seed_consensus"]
        assert entry["is_actual_pick"] is False

    def test_full_seed_has_nineteen_picks(self):  # v3.2 V1 coverage: 14 + Mestemaker, Sayin, Green, Carter Jr., Clarke
        from data_building.rookie_pipeline.pipeline import build_seed_consensus
        from data_building.rookie_pipeline.ingestion import get_seed_prospects
        sc = build_seed_consensus(get_seed_prospects(2027))
        assert len(sc) == 19


class TestCfbdTargets:
    def _fake_cfbd(self, path, params=None, retries=2):
        if path == "/plays/stats/types":
            return [{"id": 7, "name": "Targets"}]
        if path == "/plays/stats":
            return [
                {"athlete": "Ryan Wingo", "stat": 68},
                {"athlete": "Parker Livingstone", "stat": 42},
            ]
        return []

    def test_collects_targets_and_share(self, monkeypatch):
        import datetime as _dt

        import data_building.rookie_pipeline.ingestion as ing
        monkeypatch.setattr(ing, "_cfbd_get", self._fake_cfbd)
        monkeypatch.setattr(ing, "CFBD_KEY", "test")
        # Pin the clock to 2027 so 2026 is a finished season: finished
        # seasons are fetched with one season-level call per team (the
        # week-incremental path applies to the in-progress season only).
        monkeypatch.setattr(ing, "_today", lambda: _dt.date(2027, 1, 15))
        out = ing.fetch_cfbd_targets(2027, {2026: ["Texas"]})
        assert out["ryan wingo"][2026]["targets"] == 68
        assert out["ryan wingo"][2026]["target_share"] == round(68 / 110, 4)

    def test_no_targets_type_returns_empty(self, monkeypatch):
        import data_building.rookie_pipeline.ingestion as ing
        monkeypatch.setattr(ing, "_cfbd_get", lambda *a, **k: [{"id": 1, "name": "Yards"}])
        monkeypatch.setattr(ing, "CFBD_KEY", "test")
        assert ing.fetch_cfbd_targets(2027, {2026: ["Texas"]}) == {}

    def test_no_key_returns_empty(self, monkeypatch):
        import data_building.rookie_pipeline.ingestion as ing
        monkeypatch.setattr(ing, "CFBD_KEY", "")
        assert ing.fetch_cfbd_targets(2027, {2026: ["Texas"]}) == {}
