"""Prospect modal consistency pass (2026-12-01 audit).

Regressions pinned here:
(a) A "Big target" scouting note survives a season whose stored
    targets are impossible (targets < receptions): the prose guards
    that deleted note lines by substring are gone, server and client.
(b) Mestemaker-shaped QB: the Metric Breakdown's best-season rate
    rows are labeled "Best ...", print one decimal, and a
    41-attempt cameo season cannot headline Yds/Att or AY/A.
(c) Placeholder / rookie_eval season rows never reach the detail
    payload's seasons.
(d) WR/TE (and RB) breakdowns carry exactly one dominator row.
Plus the storage and headshot code-side fixes from the same audit:
targets now follows the counting-stat COALESCE rule in the eval
save, and ESPN roster matching uses the canonical normalize_name.

Synthetic data only; the DB is faked where a payload is needed.
"""

import contextlib
import os
import sys

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


# ── (a) notes survive impossible target data ─────────────────────

BIG_TARGET_REASONS = (
    "Big target at 6-4, 222: a perimeter mismatch who wins above "
    "the rim\n"
    "Volume and explosiveness at the same time: 102 receiving "
    "yards a game on 18.9 yards per catch"
)


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeDetailConn:
    """Serves the two source-data queries; every other table raises,
    which the detail builder fail-softs around by design."""

    def __init__(self, season_rows, derived_rows):
        self._season_rows = season_rows
        self._derived_rows = derived_rows

    def execute(self, sql, params=None):
        if "rookie_prospect_source_data" in sql:
            if "pbp_rush_att" in sql:
                return _Result(self._derived_rows)
            return _Result(self._season_rows)
        raise Exception("table not faked")

    def rollback(self):
        pass


def _detail_with(monkeypatch, season_rows, derived_rows, row):
    import dashboard_services.db as db
    from dashboard_services.rookie_api import _get_prospect_detail

    conn = _FakeDetailConn(season_rows, derived_rows)

    @contextlib.contextmanager
    def fake_get_conn(*a, **kw):
        yield conn

    monkeypatch.setattr(db, "get_conn", fake_get_conn)
    return _get_prospect_detail(row["player_id"], row)


def _season(**kw):
    base = {k: None for k in (
        "season", "games_played", "team", "conference", "pass_yards",
        "pass_tds", "pass_attempts", "completions", "interceptions",
        "rush_attempts", "rush_yards", "rush_tds", "receptions",
        "targets", "receiving_yards", "receiving_tds",
        "dominator_rating", "market_share_yards", "market_share_tds",
        "yds_per_carry", "yds_per_reception", "yds_per_attempt",
        "completion_pct", "td_int_ratio", "source")}
    base.update(kw)
    return base


BECKER_LIKE_SEASONS = [
    _season(season=2025, games_played=14, receptions=44, targets=70,
            receiving_yards=679, receiving_tds=5,
            dominator_rating=0.15, source="cfbd"),
    # Impossible targets: 32 stored vs 59 receptions.
    _season(season=2026, games_played=11, receptions=59, targets=32,
            receiving_yards=1117, receiving_tds=10,
            dominator_rating=0.423, source="cfbd"),
]


class TestNotesSurviveImpossibleTargets:
    def test_detail_attaches_no_filtered_reasons(self, monkeypatch):
        row = {"player_id": "big-target-test", "position": "WR",
               "key_reasons": BIG_TARGET_REASONS}
        detail = _detail_with(monkeypatch, BECKER_LIKE_SEASONS, [], row)
        # No override attached: the stored notes (portrait line
        # included) reach the modal exactly as stored.
        assert "key_reasons" not in detail

    def test_renderers_do_not_filter_target_lines(self):
        for rel in ("dashboard_services/pages/rookies_page.py",
                    "static/app.js"):
            src = _read(rel)
            assert "TargetsImpossible" not in src, rel
            assert "/target/i" not in src, rel


# ── (c) placeholder seasons never reach the detail payload ───────

class TestPlaceholderSeasonsDropped:
    def test_drop_helper(self):
        from dashboard_services.rookie_api import _drop_placeholder_seasons
        rows = [
            _season(season=2025, receptions=44, receiving_yards=679,
                    source="cfbd"),
            _season(season=2027, source="rookie_eval"),
            _season(season=2023, source="cfbd"),  # no counting stats
        ]
        kept = _drop_placeholder_seasons(rows)
        assert [s["season"] for s in kept] == [2025]

    def test_detail_seasons_exclude_placeholders(self, monkeypatch):
        rows = BECKER_LIKE_SEASONS + [
            _season(season=2027, source="rookie_eval"),
            _season(season=2023, source="cfbd"),
        ]
        row = {"player_id": "placeholder-test", "position": "WR",
               "key_reasons": BIG_TARGET_REASONS}
        detail = _detail_with(monkeypatch, rows, [], row)
        assert [s["season"] for s in detail["seasons"]] == [2025, 2026]
        assert [l["season"] for l in detail["season_lines"]] == [2025, 2026]
        # The internal source marker never leaks into the payload.
        assert all("source" not in s for s in detail["seasons"])


# ── (b) Mestemaker-shaped QB rate rows ───────────────────────────

MESTEMAKER_LIKE = [
    # 2024 cameo: 41 attempts, the highest raw Y/A on the file.
    {"season": 2024, "games_played": 2, "pass_attempts": 41,
     "pass_yards": 393, "pass_tds": 4, "interceptions": 0,
     "yds_per_attempt": 9.6, "completion_pct": 68.0,
     "td_int_ratio": 4.0},
    # 2025 full season.
    {"season": 2025, "games_played": 13, "pass_attempts": 463,
     "pass_yards": 4379, "pass_tds": 34, "interceptions": 9,
     "yds_per_attempt": 9.5, "completion_pct": 66.0,
     "td_int_ratio": 3.8},
    # 2026 latest season: the note's basis (9.3 Y/A).
    {"season": 2026, "games_played": 7, "pass_attempts": 169,
     "pass_yards": 1573, "pass_tds": 12, "interceptions": 4,
     "yds_per_attempt": 9.3, "completion_pct": 65.0,
     "td_int_ratio": 3.0},
]


class TestBestSeasonRateRows:
    def _rows(self, seasons):
        from dashboard_services.rookie_api import _build_advanced_metrics
        adv = _build_advanced_metrics(
            "QB", seasons, {}, {"position": "QB", "age": 21.0,
                                "efficiency_score": 88.0,
                                "production_score": 90.0})
        return {a["label"]: a for a in adv}

    def test_cameo_cannot_headline_and_rows_are_labeled(self):
        rows = self._rows(MESTEMAKER_LIKE)
        # Best Yds/Att is the best FLOORED season (2025, 9.5), never
        # the 41-attempt cameo's 9.6, and it is labeled as a best.
        assert rows["Best Yds/Att"]["raw"] == "9.5"
        assert "Yds/Att" not in rows
        # AY/A from the same floored basis: (4379 + 680 - 405) / 463.
        assert rows["Best AY/A"]["raw"] == "10.1"
        assert "AY/A" not in rows

    def test_cameo_only_file_has_no_rate_rows(self):
        rows = self._rows(MESTEMAKER_LIKE[:1])
        assert rows["Best Yds/Att"]["raw"] is None
        assert rows["Best AY/A"]["raw"] is None
        assert rows["Best Cmp%"]["raw"] is None

    def test_rate_format_keeps_the_decimal(self):
        from dashboard_services.rookie_api import _fmt_rate
        assert _fmt_rate(9.96) == "10.0"
        assert _fmt_rate(9.0) == "9.0"
        assert _fmt_rate(None) is None


# ── (d) exactly one dominator row ────────────────────────────────

class TestSingleDominatorRow:
    @pytest.mark.parametrize("pos", ["WR", "TE", "RB"])
    def test_one_dominator_row(self, pos):
        from dashboard_services.rookie_api import _build_advanced_metrics
        seasons = [{"season": 2025, "games_played": 12,
                    "dominator_rating": 0.35, "market_share_yards": 0.30,
                    "market_share_tds": 0.28, "receptions": 60,
                    "targets": 90, "receiving_yards": 900,
                    "rush_attempts": 150, "rush_yards": 800,
                    "yds_per_reception": 15.0, "yds_per_carry": 5.3}]
        adv = _build_advanced_metrics(
            pos, seasons, {}, {"position": pos, "age": 21.0,
                               "efficiency_score": 80.0,
                               "production_score": 85.0})
        dom = [a["label"] for a in adv if "ominator" in a["label"]]
        assert dom == ["Best Dominator"]


# ── storage COALESCE + headshot matching ─────────────────────────

class TestStorageAndHeadshots:
    def test_targets_follows_counting_stat_coalesce(self):
        src = _read("data_building/rookie_pipeline/rookie_db_storage.py")
        assert ("targets                 = COALESCE("
                "rookie_prospect_source_data.targets, "
                "EXCLUDED.targets)") in src
        assert ("targets                 = COALESCE(EXCLUDED.targets, "
                "rookie_prospect_source_data.targets)") not in src

    def test_roster_match_uses_canonical_name(self, monkeypatch):
        from data_building.rookie_pipeline import espn_scraper

        class _Resp:
            def __init__(self, payload):
                self._payload = payload

            def json(self):
                return self._payload

        teams = {"sports": [{"leagues": [{"teams": [
            {"team": {"displayName": "LSU Tigers",
                      "shortDisplayName": "LSU", "id": "99"}}]}]}]}
        roster = {"athletes": [{"items": [
            {"fullName": "Trey'Dez Green",
             "headshot": {"href": "https://img.example/green.png"}}]}]}

        def fake_get(url, headers=None):
            if "roster" in url:
                return _Resp(roster)
            return _Resp(teams)

        monkeypatch.setattr(espn_scraper, "_get", fake_get)
        out = espn_scraper.fetch_espn_headshots_via_roster(
            [{"name": "Treydez Green", "school": "LSU"}], delay=0)
        # Apostrophe folded by the canonical normalizer: the roster
        # spelling and the prospect spelling land on the same key.
        assert out.get("treydez green") == "https://img.example/green.png"
