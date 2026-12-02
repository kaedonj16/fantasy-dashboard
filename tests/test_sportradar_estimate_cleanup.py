"""Sportradar / Derived sources must not manufacture estimate metrics.

routes_run, yprr, and tprr were modeled estimates: routes were never
counted, only derived by dividing targets (or receptions) by a
hardcoded league-average rate constant, and yprr / tprr were built on
that estimated denominator. Under Kaedon's no-estimates rule the
sources no longer write them at all; the counted feed stats (targets,
games_played, snap_counts) still flow.
"""
import pytest

pytest.importorskip("pandas")

from data_building.rookie_pipeline.rookie_sources import (
    DerivedRookieMetricsSource,
    RookieMetricSpec,
    SportradarNCAAFBSource,
)

ESTIMATES = {"routes_run", "yprr", "tprr"}


class _FakeIndex:
    """Minimal stand-in for SportradarNCAAIndex."""

    def __init__(self, stats):
        self._stats = stats

    def __len__(self):
        return 1

    def get_season_stats(self, name, season):
        return self._stats


# A season that fully satisfies every old estimate formula: targets and
# receptions both present, so routes could be "estimated" either way.
SR_STATS = {
    "targets": 110,
    "receptions": 85,
    "receiving_yards": 1400,
    "games_played": 13,
}

PLAYER = {"name": "Estimate Wr", "position": "WR", "draft_class_year": 2027}
SEASON_RECORD = {"season": 2026}


def _specs(*names):
    return [RookieMetricSpec(n) for n in names]


class TestSportradarEstimatesRemoved:
    def test_no_estimates_written(self):
        src = SportradarNCAAFBSource(index=_FakeIndex(SR_STATS))
        out = src.fetch_player_season_metrics(
            PLAYER, SEASON_RECORD,
            _specs("routes_run", "yprr", "tprr",
                   "targets", "games_played", "snap_counts"),
        )
        assert ESTIMATES.isdisjoint(out.keys())

    def test_counted_feed_stats_still_written(self):
        src = SportradarNCAAFBSource(index=_FakeIndex(SR_STATS))
        out = src.fetch_player_season_metrics(
            PLAYER, SEASON_RECORD,
            _specs("targets", "games_played", "snap_counts"),
        )
        assert out["targets"]["value"] == 110
        assert out["games_played"]["value"] == 13
        assert out["snap_counts"]["value"] == 13


class TestDerivedRoutesRunRemoved:
    def test_routes_run_not_derived(self):
        src = DerivedRookieMetricsSource()
        season = {
            "season": 2026,
            "games_played": 13,
            "targets": 110,
            "receptions": 85,
            "receiving_yards": 1400,
        }
        out = src.fetch_player_season_metrics(
            PLAYER, season, _specs("routes_run"))
        assert out == {}
