"""Value categories: the top-500 production pool (Kaedon ruling,
2026-12-16) and the two adapter fixes the first live snapshot exposed.

The first live snapshot (2026-12-16, pulled at Kaedon's order)
diverged from the verified formula placements for three diagnosed
reasons, each pinned here:

1. Pool size. It classified the full ~1,275-player 1QB pool, so the
   percentile legs (PPG percentile inside insulation, overall value
   ranks, healthy-sample ranks) were computed over a far bigger
   population than the gates were tuned on: Centerpiece ballooned to
   44 and every boundary moved. The production pool is now the TOP
   500 by dynasty value, sliced before run_pool so run_pool's own
   pool-level percentiles see the same 500.

2. starter_seasons_prior starvation. build_production_inputs' trend
   adapter loads advanced metrics for the prior/current seasons
   only, capping run_pool's prior-starter-season count at 1: Final
   Window (needs >= 3) was structurally EMPTY, Fading Star (>= 2)
   nearly dead, and Blue Chip's realized-ceiling leg degraded
   (Caleb Williams / Brock Purdy fell to Centerpiece). The prototype
   read the trend endpoint, which serves all stored seasons.
   _production_rows now replaces the count with a career count over
   every stored advanced-metrics season, using composites' rule.

3. Injury downloads 404'd. _production_injury_data pointed at the
   dead nflverse/nfldata repo; the working source is the
   nflverse-data release (reconstruction.INJURIES_URL). With no
   report rows, missed-week reconstruction ran on the roster arm
   alone and the missed-games legs read fallback data.

The top-500 proof below drives the Dec 11 2026 payload snapshot
through the production classifier core the way _production_rows
feeds it (run_pool-shaped rows + value_sf). The 263 players who are
also in results_v2.6 carry their exact verified feature rows; the
remaining top-500 slots are ballast rows derived from payload fields
only (documented in the fixture generator): their role is the
percentile denominators, and their own placements are approximate
(the payload snapshot carries no years_exp, so ballast tenure is 0
and the proof's Final Window count is a floor). Every named verdict
player carries exact features.
"""
import json
import os
from collections import Counter

import pytest

from dashboard_services import value_categories as vc

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures",
                        "value_categories")


@pytest.fixture(scope="module")
def classified500():
    with open(os.path.join(FIXTURES, "top500_rows_fixture.json")) as fh:
        rows = json.load(fh)
    assert len(rows) == 500
    return vc.compute_player_categories(rows, season_key="2026")


def test_top500_named_verdicts_land(classified500):
    got = {p["name"]: p["category"] for p in classified500}
    # Kaedon's explicit Final Window ruling.
    for name in ("Christian McCaffrey", "Travis Kelce", "George Kittle",
                 "Derrick Henry", "Mike Evans", "Davante Adams",
                 "Dallas Goedert"):
        assert got[name] == "Final Window", (name, got[name])
    # Hunter Henry was the eighth Final Window of the verified 264
    # run, but the Dec 19, 2026 tightening ("tighter but not too
    # tight") put a hard production bar on every arm (TE12, healthy
    # read only on an injury sample). His rank misses it, so he
    # lands Reliable Depth now, by design.
    assert got["Hunter Henry"] == "Reliable Depth"
    # Best-of cross-position rank: the Superflex-valuable QBs are
    # Blue Chip assets in 1QB too.
    assert got["Caleb Williams"] == "Blue Chip"
    assert got["Brock Purdy"] == "Blue Chip"


def test_top500_distribution_is_structurally_sane(classified500):
    counts = Counter(p["category"] for p in classified500)
    assert sum(counts.values()) == 500
    assert set(counts) == set(vc.CATEGORY_ORDER)
    # The verified 264 run: Blue Chip 13, Centerpiece 29, Final
    # Window 8, Fading Star 5. The 500 pool reports its own numbers;
    # the bands below catch the live run's structural failures
    # (Final Window 0, Centerpiece 44 on a 1,275 pool) without
    # forcing the 264 counts onto the bigger pool.
    assert 10 <= counts["Blue Chip"] <= 16
    assert 20 <= counts["Centerpiece"] <= 40
    assert counts["Final Window"] >= 8
    # Fading Star's band drops to >= 1 after the Dec 2026
    # performance-decline rule: the label now requires measured
    # per-game decline, and this fixture's ballast rows carry no
    # decay inputs at all (fam_decay_n 0, no ppg_decay_h), so the
    # conservative fallback reads them as not-declining. The
    # verified 264 run, whose rows carry real trend data, holds
    # Fading Star at 7. Production rows carry ppg_decay_h, the
    # primary test, so the live count is not bounded by this.
    assert 1 <= counts["Fading Star"] <= 8


# ------------------------------------------------------- pool slicing
def test_production_rows_classify_only_the_top_500(monkeypatch):
    from dashboard_services import value_profiles as vp

    big_pool = [{"id": str(i), "name": f"P{i}", "position": "RB",
                 "team": "BUF", "age": 25.0, "value": float(i)}
                for i in range(600)]
    captured = {}

    def fake_inputs():
        return ({"1qb": big_pool, "sf": []}, {"1qb": {}}, {},
                {"seasons": (2025, 2026)}, (2025, 2026))

    def fake_run_pool(pool, payload, raw, inj_data, *, value_key):
        captured["pool"] = list(pool)
        results = [dict(r, ppg_cur_h=10.0) for r in pool]
        return results, {}, None

    monkeypatch.setattr(vp, "build_production_inputs", fake_inputs)
    monkeypatch.setattr(vp, "run_pool", fake_run_pool)
    monkeypatch.setattr(vp, "_sf_current_values", lambda: {})
    monkeypatch.setattr(vc, "_career_starter_detail", lambda *a: ({}, {}))

    rows, season_key, skipped = vc._production_rows()
    assert season_key == "2026"
    assert skipped == 0
    assert len(captured["pool"]) == vc.POOL_SIZE == 500
    values = [r["value"] for r in captured["pool"]]
    assert values == sorted(values, reverse=True)
    assert values[0] == 599.0 and values[-1] == 100.0
    assert len(rows) == 500


# ------------------------------------------------------- value floor
def test_production_rows_apply_the_displayed_value_floor(monkeypatch):
    """Dec 2026 audit: pool entry must require real displayed value.
    Raw epsilon values (a served 0.0) admitted 234 zero-value
    players into the Dec 17 live snapshot. The floor reads the
    calibrated value in EITHER format, and applies before run_pool
    so ranks are computed over the floored pool only."""
    from dashboard_services import value_profiles as vp

    pool = [
        {"id": "a", "name": "A", "position": "RB", "team": "BUF",
         "age": 25.0, "value": 1000.0},
        {"id": "b", "name": "B", "position": "RB", "team": "BUF",
         "age": 25.0, "value": 20.0},
        {"id": "c", "name": "C", "position": "RB", "team": "BUF",
         "age": 25.0, "value": 9.9},
        {"id": "d", "name": "D", "position": "RB", "team": "BUF",
         "age": 25.0, "value": 5.0},
        {"id": "e", "name": "E", "position": "RB", "team": "BUF",
         "age": 25.0, "value": 0.03},
    ]
    captured = {}

    def fake_inputs():
        return ({"1qb": pool, "sf": []}, {"1qb": {}}, {},
                {"seasons": (2025, 2026)}, (2025, 2026))

    def fake_run_pool(pool_, payload, raw, inj_data, *, value_key):
        captured["pool"] = list(pool_)
        return [dict(r, ppg_cur_h=10.0) for r in pool_], {}, None

    monkeypatch.setattr(vp, "build_production_inputs", fake_inputs)
    monkeypatch.setattr(vp, "run_pool", fake_run_pool)
    # d is sub-floor in 1QB but carries a real SF value: he stays.
    monkeypatch.setattr(vp, "_sf_current_values",
                        lambda: {"d": {"value_sf": 50.0}})
    monkeypatch.setattr(vc, "_career_starter_detail", lambda *a: ({}, {}))

    rows, _season_key, _skipped = vc._production_rows()
    assert [r["id"] for r in captured["pool"]] == ["a", "b", "d"]
    assert [r["id"] for r in rows] == ["a", "b", "d"]


# ------------------------------------------------------- career tenure
class _FakeCursor:
    def __init__(self, weekly_rows, adv_rows):
        self._weekly = weekly_rows
        self._adv = adv_rows
        self._sql = ""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, *args, **kwargs):
        self._sql = sql

    def fetchall(self):
        if "player_weekly_metrics" in self._sql:
            return self._weekly
        return self._adv


class _FakeConn:
    def __init__(self, weekly_rows, adv_rows):
        self._weekly = weekly_rows
        self._adv = adv_rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _FakeCursor(self._weekly, self._adv)

    def commit(self):
        pass


def test_career_starter_seasons_counts_all_stored_seasons(monkeypatch):
    import dashboard_services.db as db

    # The count reads prior seasons on the games he played (weekly
    # aggregates), with the advanced-metrics season share as the
    # fallback for seasons without usable weekly snap data.
    weekly = [
        # qb1 2024 (the Maye shape): 13 games, share in played games
        # 81.5 -- under the QB 85 bar -- but 12 primary games, so
        # the takeover arm counts it. 2023: 16 games at 97, counts
        # on the share arm.
        {"player_id": "qb1", "season": 2024, "games": 13,
         "snaps_sum": 815, "team_snaps_sum": 1000, "primary_games": 12},
        {"player_id": "qb1", "season": 2023, "games": 16,
         "snaps_sum": 970, "team_snaps_sum": 1000, "primary_games": 16},
        # rb1 2024: 12 games at 62 (>= 55) counts; 2023: 15 games
        # at 40 does not.
        {"player_id": "rb1", "season": 2024, "games": 12,
         "snaps_sum": 620, "team_snaps_sum": 1000, "primary_games": 0},
        {"player_id": "rb1", "season": 2023, "games": 15,
         "snaps_sum": 400, "team_snaps_sum": 1000, "primary_games": 0},
        # qb2 2024: weekly rows exist but the snap columns are
        # zero-filled (the 2018-19 shape) -- unusable, so the
        # advanced fallback decides.
        {"player_id": "qb2", "season": 2024, "games": 12,
         "snaps_sum": 0, "team_snaps_sum": 900, "primary_games": 0},
        # qb3 2024: a 3-game cameo at a 99 share -- under the
        # quarter-season games floor, so the weekly read decides
        # (no), and the advanced row for the same season must NOT
        # resurrect it.
        {"player_id": "qb3", "season": 2024, "games": 3,
         "snaps_sum": 297, "team_snaps_sum": 300, "primary_games": 3},
    ]
    adv = [
        # qb1 2022 has no weekly rows: fallback share 88 (percent
        # form) counts. qb2 2024 fallback share 0.90 counts.
        {"player_id": "qb1", "season": 2022, "snap_share": 88},
        {"player_id": "qb2", "season": 2024, "snap_share": 0.90},
        {"player_id": "qb3", "season": 2024, "snap_share": 0.99},
        # rb2 2022: newest snapshot wins the fallback -- 0.40
        # arrives first, the later 0.99 must not win; 40 < 55, no.
        {"player_id": "rb2", "season": 2022, "snap_share": 0.40},
        {"player_id": "rb2", "season": 2022, "snap_share": 0.99},
    ]
    monkeypatch.setattr(db, "get_conn", lambda: _FakeConn(weekly, adv))
    counts = vc._career_starter_seasons(
        2026, {"qb1": "QB", "rb1": "RB", "qb2": "QB", "qb3": "QB",
               "rb2": "RB"})
    assert counts == {"qb1": 3, "rb1": 1, "qb2": 1}


def test_career_starter_seasons_fails_open(monkeypatch):
    import dashboard_services.db as db

    def _boom():
        raise RuntimeError("no db")

    monkeypatch.setattr(db, "get_conn", _boom)
    assert vc._career_starter_seasons(2026, {"qb1": "QB"}) == {}


# ------------------------------------------------------- injury source
def test_injury_data_reads_the_live_nflverse_release(monkeypatch):
    from data_building.breakout_engine import reconstruction
    from dashboard_services import value_profiles as vp

    seen = []

    def fake_download(url, filename, max_age_hours=None):
        seen.append(url)
        return None

    monkeypatch.setattr(reconstruction, "_download_csv", fake_download)
    vp._production_injury_data([], (2025, 2026))
    injury_urls = [u for u in seen if "injuries" in u]
    assert injury_urls == [
        reconstruction.INJURIES_URL.format(season=2025),
        reconstruction.INJURIES_URL.format(season=2026),
    ]
    assert all("nflverse-data" in u for u in injury_urls)
