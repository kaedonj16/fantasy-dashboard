"""Jan 1 rollover regressions (all five CI failures of 2027-01-01).

Three surfaces keyed "current season / current year" off the wall
clock instead of the season they were actually serving, so each
flipped at midnight on New Year's Day while its season was still
live:

- ROS rankings titled themselves with datetime.now().year; the 2026
  season's board became "ROS DEF Rankings 2027" on Jan 1. The title
  year is now the payload's season (load_ros_map stamps it), falling
  back to the payload's own updated stamp.
- Prospect durability keyed its in-progress season off today.year,
  flipping the 2026 college season to completed (with its missed-
  games penalty) on Jan 1, while the model's own run-calendar
  convention (active_season_year_for_run) keeps Jan 1-20 in the
  prior season. A 3-game season's durability fell 61.11 -> 20.69
  overnight and moved a pinned grade 77.24 -> 77.12.
- Archetype pick pricing built its pick table with
  current_year = the wall-clock year, so a 2026 league's 2026 1st
  lost its own-season pricing in 2027 (327.0 -> 271.4) and the only
  balancing distribute package fell 0.6 under the band floor. The
  table is now built as of the league's season.

Synthetic data only; no DB needed.
"""

import copy
import os
import sys
from datetime import date

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))


class TestRosTitleYear:
    def _payload(self, **kw):
        payload = {"players": {}, "window": {"start_week": 16, "end_week": 17},
                   "updated": "December 22, 2026"}
        payload.update(kw)
        return payload

    def test_title_uses_payload_season_not_wall_clock(self):
        from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

        # A 2026-season payload whose stamp rolled to January 2027
        # still titles as 2026: the season key wins over the stamp.
        body = build_ros_rankings_body(
            self._payload(season=2026, updated="January 1, 2027"), [],
            position="DEF")
        assert '<h1 class="rnk-title">ROS DEF Rankings 2026</h1>' in body

    def test_title_falls_back_to_payload_stamp_year(self):
        from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

        body = build_ros_rankings_body(self._payload(), [], position="K")
        assert '<h1 class="rnk-title">ROS K Rankings 2026</h1>' in body


class TestDurabilitySeasonConvention:
    def test_january_window_keeps_prior_season_in_progress(self):
        from data_building.rookie_pipeline import prospect_model as pm
        from test_prospect_v32 import GREEN

        seasons = copy.deepcopy(GREEN["seasons"])
        dec = pm.calc_durability_score(seasons, position="TE",
                                       _today=date(2026, 12, 15))
        jan = pm.calc_durability_score(seasons, position="TE",
                                       _today=date(2027, 1, 1))
        assert dec is not None and jan == dec

    def test_pinned_panel_grade_stable_across_new_year(self):
        from data_building.rookie_pipeline import prospect_model as pm
        from test_prospect_v32 import GREEN

        r = pm.score_prospect(copy.deepcopy(GREEN), None, skip_sagarin=True,
                              _today=date(2027, 1, 1))
        assert r["prospect_score"] == 77.24


class TestPickTableSeason:
    def test_league_season_prices_its_own_picks(self):
        from dashboard_services.archetype_engine import _pick_send_candidates

        conv = _pick_send_candidates(
            [{"season": "2026", "round": 1, "original_roster_id": 2}],
            10, None, current_season=2026)
        assert conv and conv[0]["value"] == 327.0
