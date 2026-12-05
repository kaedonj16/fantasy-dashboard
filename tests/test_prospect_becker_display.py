"""Becker display fix (2026-11-28): the modal's Grade Breakdown shows
component SCORES (not percentiles), Production carries a one-line
basis, the season table gains a Prod column with the priced season's
production price, and reason lines built from impossible target data
are suppressed.

QA case: Charlie Becker, 2027 WR. Stored grade 92.61, production leg
95.33, efficiency 94.55, breakout 88.98, competition 94.55; per-season
production prices 2024 27.62 / 2025 18.90 / 2026 91.61 (the priced
season is 2026). The synthetic seasons below reproduce the priced
season's price and basis exactly from the model's own season scorer.

Synthetic data only; no DB needed.
"""

import os
import sys

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


# Becker-shaped seasons (audit values): 2025 = 679 yards / 14 GP,
# 2026 = 59 receptions on a bogus 32 stored targets, 101.5 yds/g,
# dominator .423, 10 receiving TDs, 11 GP in progress.
BECKER_SEASONS = [
    {"season": 2024, "games_played": 2, "receptions": 1,
     "receiving_yards": 9, "receiving_tds": 0, "dominator_rating": 0.02},
    {"season": 2025, "games_played": 14, "receptions": 44,
     "receiving_yards": 679, "receiving_tds": 5, "dominator_rating": 0.15},
    {"season": 2026, "games_played": 11, "receptions": 59, "targets": 32,
     "receiving_yards": 1117, "receiving_tds": 10,
     "dominator_rating": 0.423},
]

BECKER_ROW = {
    "player_id": "becker-test", "position": "WR",
    "prospect_score": 92.61,
    "production_score": 95.33, "efficiency_score": 94.55,
    "breakout_profile_score": 88.98, "competition_score": 94.55,
    "key_reasons": "Volume and explosiveness at the same time: "
                   "102 receiving yards a game on 18.9 yards per catch, "
                   "with 10 touchdowns in 11 games",
}


@pytest.fixture(autouse=True)
def _pin_in_season(monkeypatch):
    """2026 is the in-progress season for this QA case, regardless of
    the calendar date the suite runs on."""
    from dashboard_services import rookie_api
    monkeypatch.setattr(
        rookie_api, "is_in_season",
        lambda season, gp, today=None: season == 2026 and gp is not None
        and 1 <= float(gp) <= 11)


class TestProductionPrices:
    def test_priced_season_is_2026_at_the_audited_price(self):
        from dashboard_services.rookie_api import _production_prices
        prices, priced = _production_prices("WR", BECKER_SEASONS)
        assert priced == 2026
        assert prices[2026] == 91.61

    def test_basis_line_matches_the_approved_mock(self):
        from dashboard_services.rookie_api import (
            _production_basis, _production_prices)
        _prices, priced = _production_prices("WR", BECKER_SEASONS)
        basis = _production_basis("WR", BECKER_SEASONS, priced)
        assert basis == "Priced from 2026: 102 yds/g, 42% dominator"

    def test_season_lines_default_to_unpriced(self):
        from dashboard_services.rookie_api import _season_lines
        lines = _season_lines("WR", BECKER_SEASONS)
        assert len(lines) == 3
        for line in lines:
            assert line["prod_price"] is None
            assert line["priced"] is False
        # The in-season year stays in the normal season list, in order.
        assert [l["season"] for l in lines] == [2024, 2025, 2026]
        assert lines[-1]["in_progress"] is True


class TestComponentScoresPayload:
    def test_detail_carries_the_stored_leg_scores(self):
        from dashboard_services.rookie_api import _get_prospect_detail
        detail = _get_prospect_detail("becker-test", dict(BECKER_ROW))
        assert detail["component_scores"] == {
            "production": 95.33, "efficiency": 94.55,
            "breakout": 88.98, "competition": 94.55,
        }
        assert "production_basis" in detail


class TestReasonsGuard:
    """2026-12-01 consistency audit: the payload prose guard is GONE.
    It dropped every line containing "target" when any season's
    stored targets were impossible, which deleted unrelated lines
    (the "Big target" portrait) on the detail re-render and could
    hide the whole notes section. The builder-side guard below is
    the one that matters: no note is ever BUILT from impossible
    target data."""

    def test_payload_prose_guard_removed(self):
        from dashboard_services import rookie_api
        assert not hasattr(rookie_api, "_guard_key_reasons")

    def test_detail_does_not_attach_filtered_reasons(self):
        from dashboard_services.rookie_api import _get_prospect_detail
        detail = _get_prospect_detail("becker-test", dict(BECKER_ROW))
        # No DB in the test env: the detail carries no key_reasons
        # override, so the row's stored notes reach the modal as-is.
        assert "key_reasons" not in detail

    def test_builder_never_builds_the_bogus_flag(self):
        from data_building.rookie_pipeline.prospect_model import _build_reasons
        out = _build_reasons(
            {"age": 21.3}, "WR", BECKER_SEASONS,
            95.33, 15.8, 94.55, 88.89, 88.98, None, 94.55, None, 94.44)
        assert "Limited target volume" not in out
        assert "targets/game" not in out
        # v5 voice on his real (non-target) evidence: the combined
        # volume + efficiency claim and the share trajectory.
        assert ("He paired volume with efficiency: "
                "102 receiving yards a game on 18.9 yards per catch, "
                "with 10 touchdowns in 11 games") in out
        assert "His share of the offense grew from 15% to 42%" in out

    def test_builder_still_flags_real_limited_volume(self):
        from data_building.rookie_pipeline.prospect_model import _build_reasons
        seasons = [dict(BECKER_SEASONS[-1], targets=110)]
        out = _build_reasons(
            {"age": 21.3}, "WR", seasons,
            95.33, 15.8, 94.55, 88.89, 88.98, None, 94.55, None, 94.44)
        assert "His role was limited: 10.0 targets a game" in out


class TestRenderers:
    def test_grade_breakdown_shows_scores_not_percentiles(self):
        for rel in ("static/prospects.js",
                    "static/app.js"):
            src = _read(rel)
            assert "component_scores" in src, rel
            assert "production_basis" in src, rel
            assert "rc-gb-basis" in src, rel
            assert "Component scores" in src, rel
            # The false soft-spot read line is gone from both renderers.
            assert "is the soft spot" not in src, rel

    def test_season_table_gains_prod_column(self):
        for rel in ("static/prospects.js",
                    "static/app.js"):
            src = _read(rel)
            assert "<th>Prod</th>" in src, rel
            assert "rc-priced" in src, rel
            assert "rc-prod-dash" in src, rel

    def test_notes_renderers_have_no_targets_prose_guard(self):
        # 2026-12-01: the renderers must not delete note lines by
        # substring; notes render identically before and after the
        # detail bundle loads.
        page = (_read("dashboard_services/pages/rookies_page.py")
                + "\n" + _read("static/prospects.js"))
        app = _read("static/app.js")
        assert "TargetsImpossible" not in page
        assert "TargetsImpossible" not in app
        assert "/target/i" not in page
        assert "/target/i" not in app

    def test_board_still_renders_percentiles(self):
        # The board is byte-identical by design: its columns still
        # come from the percentile enrichment, untouched by this fix.
        api = _read("dashboard_services/rookie_api.py")
        assert 'd["percentiles"] = component_percentiles(' in api
        page = (_read("dashboard_services/pages/rookies_page.py")
                + "\n" + _read("static/prospects.js"))
        assert "rkBoardRow" in page
