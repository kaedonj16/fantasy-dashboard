"""Game Log section in the prospect modal (2026-12-03).

The section sits directly under Season Lines (before Target Map)
in both modal renderers, starts COLLAPSED (its head is a disclosure
toggle: aria-expanded=false, body hidden), and renders only when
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
    def test_section_starts_collapsed(self, src, prefix):
        assert (f'data-{prefix}-gamelog-toggle aria-expanded="false"'
                in src)
        assert f'id="{prefix}RcGameLogBody" hidden' in src
        # The toggle binding flips aria-expanded and the hidden body.
        assert f"getElementById('{prefix}RcGameLogBody')" in src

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

    def test_toggle_styles_exist_without_pill_radius(self):
        assert ".rc-gamelog-toggle" in CSS
        assert ('.rc-gamelog-toggle[aria-expanded="true"] '
                ".rc-gamelog-chev" in CSS)
        # The banned radius never appears in the modal CSS block.
        start = CSS.index("/* Game Log:")
        assert "999px" not in CSS[start:start + 1600]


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
