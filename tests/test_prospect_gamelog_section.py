"""Game Log section in the prospect modal (2026-12-03).

The section sits directly under Season Lines (before Target Map)
in both modal renderers, with a STATIC section head (not
collapsible; only the seasons inside collapse, each starting
closed), and renders only when
the detail payload's pbp block carries game lines that clear the
same coverage gate as the PBP summary rows (>=3 games, >=60% of the
season's games played).  Historical players have no PBP rows, so
the section simply never appears for them.
"""
import pathlib

import pytest

pytest.importorskip("flask")

from dashboard_services import rookie_api  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
# The page as shipped: the builder's Python/SSR source plus the
# externalized rk* bundle (static/prospects.js, Batch 1 shell diet)
# that used to be inline in rookies_page.py.
SSR = ((ROOT / "dashboard_services" / "pages" / "rookies_page.py"
        ).read_text(encoding="utf-8")
       + "\n" + (ROOT / "static" / "prospects.js"
                 ).read_text(encoding="utf-8"))
APPJS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _games(n, opp="Opponent"):
    return [{
        "g": 1000 + i, "opp": f"{opp} {i}", "pass_yds": 0, "pass_td": 0,
        "rush_yds": 12, "rush_td": 0, "rec_yds": 84, "rec_td": 1,
        "vs_top10": False,
    } for i in range(n)]


class _Res:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return list(self._rows)


class _Conn:
    def __init__(self, logs):
        self._logs = logs

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        if "rookie_prospect_pbp_game_logs" in sql:
            return _Res(self._logs)
        return _Res([])


class TestPayloadGames:
    def _payload(self, monkeypatch, logs, played):
        monkeypatch.setattr(
            "dashboard_services.db.get_conn",
            lambda: _Conn(logs))
        seasons = [{"season": 2026, "games_played": played}]
        return rookie_api._pbp_derived_payload("P1", seasons, "WR")

    def test_games_ride_the_block_when_coverage_clears(self, monkeypatch):
        block, rows = self._payload(
            monkeypatch, [{"season": 2026, "games": _games(12)}], 12)
        assert block is not None
        assert block["logs_season"] == 2026
        assert len(block["games"]) == 12
        first = block["games"][0]
        assert first["opp"] == "Opponent 0"
        assert first["rec_yds"] == 84 and first["rec_td"] == 1
        # The summary rows still ride derived_metrics as before.
        assert any(r["label"] == "Median game" for r in rows)

    def test_thin_coverage_hides_the_log(self, monkeypatch):
        # 12 logged games of 30 played = 40% coverage: no log, and
        # no summary rows either (one gate for the whole PBP pack).
        block, rows = self._payload(
            monkeypatch, [{"season": 2026, "games": _games(12)}], 30)
        assert block["games"] == []
        assert rows == []

    def test_too_few_games_hides_the_log(self, monkeypatch):
        block, _rows = self._payload(
            monkeypatch, [{"season": 2026, "games": _games(2)}], 2)
        assert block["games"] == []

    def test_no_logs_at_all(self, monkeypatch):
        block, rows = self._payload(monkeypatch, [], 12)
        assert block is None and rows == []

    def test_all_gated_seasons_ride_games_by_season(self, monkeypatch):
        logs = [{"season": 2026, "games": _games(12)},
                {"season": 2025, "games": _games(11)},
                {"season": 2024, "games": _games(4)}]
        monkeypatch.setattr(
            "dashboard_services.db.get_conn", lambda: _Conn(logs))
        seasons = [{"season": 2026, "games_played": 12},
                   {"season": 2025, "games_played": 12},
                   {"season": 2024, "games_played": 13}]
        block, _rows = rookie_api._pbp_derived_payload(
            "P1", seasons, "WR")
        by_season = block["games_by_season"]
        # Latest first; the 2024 season (4 of 13 = 31% coverage)
        # fails the gate and simply does not appear.
        assert [s["season"] for s in by_season] == [2026, 2025]
        assert len(by_season[0]["games"]) == 12
        assert len(by_season[1]["games"]) == 11
        # The legacy flat list stays the latest gated season.
        assert block["games"] == by_season[0]["games"]

    def test_unrecorded_volume_fields_are_null_never_zero(
            self, monkeypatch):
        # Stored lines written before the parity pass carry none of
        # the volume fields: the payload must surface them as None
        # (the renderer dashes them), never as a fabricated 0.
        block, _rows = self._payload(
            monkeypatch, [{"season": 2026, "games": _games(12)}], 12)
        first = block["games"][0]
        assert first["targets"] is None
        assert first["receptions"] is None
        assert first["pass_att"] is None
        assert first["rush_att"] is None
        # A line that DOES carry the fields passes them through.
        games = _games(12)
        games[0].update({"targets": 7, "receptions": 5,
                         "rush_att": 2, "pass_att": 1, "pass_cmp": 1,
                         "pass_int": 0})
        block2, _rows2 = self._payload(
            monkeypatch, [{"season": 2026, "games": games}], 12)
        first2 = block2["games"][0]
        assert first2["targets"] == 7 and first2["receptions"] == 5
        assert first2["rush_att"] == 2 and first2["pass_int"] == 0


class TestRendererParity:
    @pytest.mark.parametrize("src,prefix", [(SSR, "rk"), (APPJS, "rcf")])
    def test_renderer_reads_all_seasons(self, src, prefix):
        assert "games_by_season" in src
        assert f"data-{prefix}-gamelog-year" in src
        assert "rc-gamelog-year-head" in src

    @pytest.mark.parametrize("src", [SSR, APPJS])
    def test_renderer_has_standard_groups_and_volume_columns(self, src):
        for token in ("'Passing'", "'Rushing'", "'Receiving'",
                      "'Tar'", "'Rec'", "'Car'", "'Att'", "'Cmp'",
                      "'INT'", "'Y/A'", "'Yd/A'", "'YPT'"):
            assert token in src, token

    @pytest.mark.parametrize("src", [SSR, APPJS])
    def test_missing_cells_dash_never_zero(self, src):
        # The old zero fallback is gone from the game-log renderer.
        assert "!= null ? g[c[0]] : 0" not in src
        assert "v == null ? '-' :" in src

    def test_sticky_opponent_column_css(self):
        assert ".rc-gamelog-table td:first-child" in CSS
        assert "position: sticky" in CSS

    @pytest.mark.parametrize("src", [SSR, APPJS])
    def test_metric_rows_render_the_season(self, src):
        assert "rc-m-season" in src
        assert "a.season" in src

    def test_metric_season_css_exists(self):
        assert ".rc-m-season {" in CSS


class TestMetricSeasonAttribution:
    def _marsh_seasons(self):
        base = {"games_played": 11, "receptions": 48, "targets": 54,
                "receiving_yards": 846, "receiving_tds": 10,
                "rush_yards": 0, "rush_attempts": 0, "rush_tds": 0,
                "pass_attempts": 0, "pass_yards": 0, "pass_tds": 0,
                "interceptions": 0}
        s2024 = dict(base, season=2024, games_played=13, receptions=41,
                     targets=None, receiving_yards=649, receiving_tds=3,
                     dominator_rating=0.242, market_share_yards=0.166,
                     market_share_tds=0.125, yds_per_reception=15.83)
        s2025 = dict(base, season=2025, games_played=12, receptions=59,
                     targets=None, receiving_yards=662, receiving_tds=6,
                     dominator_rating=0.266, market_share_yards=0.162,
                     market_share_tds=0.167, yds_per_reception=11.22)
        s2026 = dict(base, season=2026,
                     dominator_rating=0.343, market_share_yards=0.183,
                     market_share_tds=0.244, yds_per_reception=17.62)
        return [s2024, s2025, s2026]

    def test_best_rows_carry_their_season(self):
        rows = rookie_api._build_advanced_metrics(
            "WR", self._marsh_seasons(), {},
            {"age": 20.5, "efficiency_score": 84.7,
             "production_score": 75.1})
        by_label = {r["label"]: r for r in rows}
        # Marsh's best market share is his 2026 season (0.183).
        assert by_label["Best Mkt Share"]["season"] == 2026
        assert by_label["Best TD Share"]["season"] == 2026
        assert by_label["Best Yds/Rec"]["season"] == 2026
        assert by_label["Best Dominator"]["season"] == 2026
        assert by_label["Best Tgt/Gm"]["season"] == 2026
        # Rec Yds/Gm is the latest season's rate.
        assert by_label["Rec Yds/Gm"]["season"] == 2026
        # The career row is labeled as a career mark, not a season.
        assert by_label["Career Yds/Rec"]["season"] == "Career"
        # Non-season rows carry no attribution.
        assert by_label["Speed Score"]["season"] is None
        assert by_label["Efficiency"]["season"] is None

    def test_marks_name_the_best_dominator_season(self):
        marks = rookie_api._advanced_marks(self._marsh_seasons())
        assert marks["best_dominator"] == 0.343
        assert marks["best_dominator_season"] == 2026
        assert marks["latest_season"] == 2026


class TestRendererPlacement:
    @pytest.mark.parametrize("src,prefix", [(SSR, "rk"), (APPJS, "rcf")])
    def test_section_sits_between_season_lines_and_target_map(
            self, src, prefix):
        season = src.index('<section class="rc-section rc-sec-season">')
        gamelog = src.index(
            '<section class="rc-section rc-sec-gamelog" '
            f'id="{prefix}RcGameLogSection"')
        zones = src.index('<section class="rc-section rc-sec-zones"')
        assert season < gamelog < zones

    @pytest.mark.parametrize("src,prefix", [(SSR, "rk"), (APPJS, "rcf")])
    def test_section_head_is_static_not_collapsible(self, src, prefix):
        # Kaedon 2026-12-07: the Game Log header itself must not
        # collapse; only the seasons inside do. The head is the
        # modal's plain section head, the season/year meta rides its
        # right side, and no toggle markup or binding survives.
        assert ('<div class="rc-sec-head"><h3>Game Log</h3>' in src)
        assert f'<span class="rc-side" id="{prefix}RcGameLogMeta">' in src
        assert f'data-{prefix}-gamelog-toggle' not in src
        assert f'{prefix}RcGameLogBody' not in src

    @pytest.mark.parametrize("src,prefix", [(SSR, "rk"), (APPJS, "rcf")])
    def test_every_season_starts_closed(self, src, prefix):
        # No season is rendered pre-expanded: the render call passes
        # a literal false for every season, never i === 0.
        assert "return seasonHTML(sg, false);" in src
        assert "seasonHTML(sg, i === 0)" not in src

    @pytest.mark.parametrize("src,prefix", [(SSR, "rk"), (APPJS, "rcf")])
    def test_fill_renders_gamelog_between_season_and_target_map(
            self, src, prefix):
        season = src.index(f"{prefix}RcRenderSeasonTable(r, d);")
        gamelog = src.index(f"{prefix}RcRenderGameLog(r, d);")
        zones = src.index(f"{prefix}RcRenderTargetMap(r, d);")
        assert season < gamelog < zones

    @pytest.mark.parametrize("src,prefix", [(SSR, "rk"), (APPJS, "rcf")])
    def test_render_function_reads_the_payload_block(self, src, prefix):
        assert f"function {prefix}RcRenderGameLog(r, d)" in src
        assert "d.pbp_derived" in src


class TestPhoneOrderAndCss:
    def test_phone_order_places_gamelog_sixth(self):
        assert ".rc-sec-season { order: 5; }" in CSS
        assert ".rc-sec-gamelog { order: 6; }" in CSS
        assert ".rc-sec-zones { order: 7; }" in CSS
        assert ".rc-sec-metrics { order: 8; }" in CSS
        assert ".rc-comps-head { order: 9;" in CSS

    def test_year_head_styles_exist_without_pill_radius(self):
        # The section head is a plain .rc-sec-head now; the year
        # heads are the only collapsible headers left.
        assert ".rc-gamelog-toggle" not in CSS
        assert ('.rc-gamelog-year-head[aria-expanded="true"] '
                ".rc-gamelog-chev" in CSS)
        # The global button radius must not curve a year head's
        # bottom border into an arc.
        block = CSS[CSS.index(".rc-gamelog-year-head {"):
                    CSS.index(".rc-gamelog-year-head {") + 500]
        assert "border-radius: 0;" in block
        # The banned radius never appears in the modal CSS block.
        start = CSS.index("/* Game Log:")
        assert "999px" not in CSS[start:start + 1600]


class TestContainedAccordion:
    """Kaedon 2026-12-16: an expanded season's table must read as
    part of its accordion item (one bordered surface), and the
    open/close must animate instead of snapping."""

    @pytest.mark.parametrize("src", [SSR, APPJS])
    def test_body_inner_wrap_and_open_class_toggle(self, src):
        # The grid-rows animation needs the overflow-clipping
        # inner wrap, and the toggle drives the .open state class
        # instead of only flipping hidden.
        assert "rc-gamelog-year-body-in" in src
        assert "classList.add('open')" in src
        assert "classList.remove('open')" in src

    def test_year_is_a_bordered_container(self):
        block = CSS[CSS.index(".rc-gamelog-year {"):
                    CSS.index(".rc-gamelog-year {") + 300]
        assert "border: 1px solid var(--border);" in block
        assert "border-radius: 12px;" in block
        # The head's hairline is the head/table divider, so it
        # lands only while the item is open.
        assert ('.rc-gamelog-year.open .rc-gamelog-year-head '
                '{ border-bottom: 1px solid var(--border); }' in CSS)

    def test_body_animates_grid_rows(self):
        assert (".rc-gamelog-year-body { display: grid; "
                "grid-template-rows: 0fr;" in CSS)
        assert (".rc-gamelog-year.open .rc-gamelog-year-body "
                "{ grid-template-rows: 1fr; }" in CSS)
        assert (".rc-gamelog-year-body-in { overflow: hidden; "
                "min-height: 0; }" in CSS)
        # Reduced motion: no transition on the body.
        rm = CSS.index(".rc-gamelog-year-body { transition: none; }")
        assert CSS.rindex("@media (prefers-reduced-motion: reduce)",
                          0, rm) > 0


class TestGoodBandConsumers:
    @pytest.mark.parametrize("src", [SSR, APPJS])
    def test_tag_class_maps_carry_good(self, src):
        assert "good: 'tag-good'" in src

    def test_ssr_band_maps_carry_good(self):
        # The page module's own maps: divider color + short label,
        # in both the Python (board SSR) and JS copies.
        assert '"good": "#122d4b"' in SSR
        assert '"good": "Good"' in SSR
        assert "good: 'Good'" in SSR
        assert "good: '#122d4b'" in SSR

    def test_good_chip_css_exists(self):
        assert ".tag-good {" in CSS
