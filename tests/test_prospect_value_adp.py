"""Tests for surfacing dynasty VALUE and rookie ADP on the prospect
rankings board and in the prospect modal (2026-12-11).

The rules under test:

- A row carries value / sf_value only when it passes the has-value
  test (the Class Strength test): draft_confirmed AND a stored
  sleeper_id AND that id present, with value > 0, in the live value
  map. The stored rookie_value grade translation is NEVER a value.
- Default board order: has-value players first by SF value desc,
  everyone else by stored overall_rank.
- The detail payload carries the same four facts for the modal.
- The list diet keeps the market fields (they are board content).
- The two modal renderers (rk* in prospects.js, rcf* in app.js)
  stay byte-consistent modulo the prefix.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)
pytest.importorskip("flask")

import copy
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dashboard_services import rookie_api as ra
from dashboard_services.pages import rookies_page as rp

_ROOT = Path(__file__).parent.parent


def _client():
    from flask import Flask
    app = Flask(__name__)
    app.register_blueprint(ra.rookie_bp)
    return app.test_client()


_MV = [
    {"id": "900001", "value": 402, "sf_value": 486},
    {"id": "900003", "value": 300, "sf_value": 350},
    {"id": "900004", "value": 0, "sf_value": 275},
]


def _patch_value_sources(monkeypatch):
    import utils.utils as uu
    import dashboard_services.player_value_history as pvh
    monkeypatch.setattr(uu, "load_model_value_table",
                        lambda: copy.deepcopy(_MV))
    monkeypatch.setattr(pvh, "load_current_values_from_db", lambda: [])


def _row(pid, name, rank, **kw):
    d = {
        "player_id": pid, "name": name, "position": "WR",
        "school": "State U", "overall_rank": rank, "position_rank": rank,
        "prospect_score": 90.0 - rank, "tier": 2,
        "percentiles": {"production": 50, "efficiency": 50,
                        "breakout": 50},
    }
    d.update(kw)
    return d


class TestMarketFacts:
    def test_confirmed_and_priced(self):
        mv = {"s1": {"value": 402, "sf_value": 486}}
        d = {"sleeper_id": "s1", "draft_confirmed": True}
        assert ra._market_facts(d, mv) == (True, 402, 486)

    def test_unconfirmed_gets_nothing(self):
        mv = {"s1": {"value": 402, "sf_value": 486}}
        d = {"sleeper_id": "s1", "draft_confirmed": False}
        assert ra._market_facts(d, mv) == (False, None, None)

    def test_no_sleeper_link_gets_nothing(self):
        mv = {"s1": {"value": 402, "sf_value": 486}}
        d = {"sleeper_id": None, "draft_confirmed": True}
        assert ra._market_facts(d, mv) == (False, None, None)

    def test_not_in_value_map_gets_nothing(self):
        d = {"sleeper_id": "ghost", "draft_confirmed": True}
        assert ra._market_facts(d, {}) == (False, None, None)

    def test_zero_value_is_not_a_value(self):
        mv = {"s1": {"value": 0, "sf_value": 0}}
        d = {"sleeper_id": "s1", "draft_confirmed": True}
        assert ra._market_facts(d, mv) == (False, None, None)

    def test_sf_only_still_has_value(self):
        mv = {"s1": {"value": 0, "sf_value": 275}}
        d = {"sleeper_id": "s1", "draft_confirmed": True}
        assert ra._market_facts(d, mv) == (True, None, 275)

    def test_override_flag_wins_over_row(self):
        mv = {"s1": {"value": 402, "sf_value": 486}}
        d = {"sleeper_id": "s1", "draft_confirmed": False}
        assert ra._market_facts(d, mv, draft_confirmed=True) == (
            True, 402, 486)
        d2 = {"sleeper_id": "s1", "draft_confirmed": True}
        assert ra._market_facts(d2, mv, draft_confirmed=False) == (
            False, None, None)


class TestDefaultOrder:
    def test_basis_is_sf_value(self):
        # The ordering basis is SF value; flipping this constant to
        # "value" is the one-line 1QB switch.
        assert ra._BOARD_ORDER_VALUE_FIELD == "sf_value"

    def test_mixed_board_order(self):
        rows = [
            {"name": "best-grade", "has_value": False,
             "overall_rank": 1, "rookie_value": 9999},
            {"name": "priced-low", "has_value": True, "sf_value": 300,
             "overall_rank": 9},
            {"name": "mid-grade", "has_value": False,
             "overall_rank": 2},
            {"name": "priced-high", "has_value": True, "sf_value": 800,
             "overall_rank": 7},
        ]
        ordered = sorted(rows, key=ra._board_default_sort_key)
        # Has-value first by SF value desc (the translation-only
        # 9999 rookie_value does NOT promote best-grade), then the
        # rest in grade order.
        assert [r["name"] for r in ordered] == [
            "priced-high", "priced-low", "best-grade", "mid-grade"]


class TestSlimKeepsMarketFields:
    def test_market_fields_survive(self):
        rows = [{"name": "A", "value": None, "sf_value": None,
                 "has_value": False, "avg_pick": 14.5,
                 "sf_avg_pick": 9.2,
                 "percentiles": {"production": 1, "efficiency": 2,
                                 "breakout": 3}}]
        slimmed, _ = ra._slim_list_rows(copy.deepcopy(rows))
        d = slimmed[0]
        for f in ("value", "sf_value", "has_value", "avg_pick",
                  "sf_avg_pick"):
            assert f in d


class TestRankingsEndpointMarket:
    def _patch_board(self, monkeypatch):
        rows = [
            _row("T3", "Unconfirmed", 2, sleeper_id="900003",
                 draft_confirmed=False, rookie_value=333,
                 rookie_sf_value=444),
            _row("T1", "Priced", 3, sleeper_id="900001",
                 draft_confirmed=True, rookie_value=111,
                 rookie_sf_value=222),
            _row("T2", "Unpriced", 1, sleeper_id="900002",
                 draft_confirmed=True, rookie_value=222,
                 rookie_sf_value=333),
        ]
        monkeypatch.setattr(ra, "_get_rankings",
                            lambda yr: copy.deepcopy(rows))
        monkeypatch.setattr(ra, "_attach_rank_deltas",
                            lambda result, year: None)
        monkeypatch.setattr(ra, "_attach_board_enrichment",
                            lambda result: None)
        monkeypatch.setattr(ra, "_attach_featured",
                            lambda result, year=None: None)
        _patch_value_sources(monkeypatch)

    def test_gating_and_default_order(self, monkeypatch):
        self._patch_board(monkeypatch)
        resp = _client().get("/api/prospects/rankings?year=2026")
        assert resp.status_code == 200
        rows = resp.get_json()["rankings"]
        # Priced leads despite the worst grade rank; the rest follow
        # in grade order.
        assert [r["name"] for r in rows] == [
            "Priced", "Unpriced", "Unconfirmed"]
        by_name = {r["name"]: r for r in rows}
        priced = by_name["Priced"]
        assert priced["has_value"] is True
        assert priced["value"] == 402
        assert priced["sf_value"] == 486
        for name in ("Unpriced", "Unconfirmed"):
            r = by_name[name]
            assert r["has_value"] is False
            assert r["value"] is None
            assert r["sf_value"] is None
        # The grade translation stays internal (display_value) and
        # is never the row's value: Unpriced has no market entry, so
        # its display_value IS the translation — and value is null.
        unpriced = by_name["Unpriced"]
        assert unpriced["display_value"] == unpriced["rookie_value"]


class TestDetailMarket:
    def _patch_detail(self, monkeypatch, confirmed):
        row = _row("T1", "Priced", 3, sleeper_id="900001",
                   draft_confirmed=confirmed, rookie_value=111)
        monkeypatch.setattr(ra, "_get_rankings", lambda yr: [row])
        monkeypatch.setattr(ra, "_get_prospect_detail",
                            lambda pid, r: {})
        monkeypatch.setattr(ra, "_live_draft_confirmed",
                            lambda pid: confirmed)
        monkeypatch.setattr(ra, "_attach_profile_bridge",
                            lambda payload, draft_confirmed: None)
        _patch_value_sources(monkeypatch)

    def test_detail_carries_market_facts(self, monkeypatch):
        self._patch_detail(monkeypatch, True)
        resp = _client().get("/api/prospects/player/T1?year=2026")
        assert resp.status_code == 200
        d = resp.get_json()
        assert d["has_value"] is True
        assert d["value"] == 402
        assert d["sf_value"] == 486

    def test_detail_unconfirmed_carries_nulls(self, monkeypatch):
        self._patch_detail(monkeypatch, False)
        resp = _client().get("/api/prospects/player/T1?year=2026")
        assert resp.status_code == 200
        d = resp.get_json()
        assert d["has_value"] is False
        assert d["value"] is None
        assert d["sf_value"] is None


class TestSsrPairCells:
    def test_pick_str(self):
        assert rp._rk_pick_str(1.2) == "1.01"
        assert rp._rk_pick_str(14.5) == "2.03"
        assert rp._rk_pick_str(25) == "3.01"
        assert rp._rk_pick_str(None) is None
        assert rp._rk_pick_str(0) is None

    def test_value_pair_renders_numbers(self):
        html = rp._rk_value_pair_cell(
            {"has_value": True, "sf_value": 486, "value": 402})
        assert ">486<" in html and ">402<" in html
        assert "pr-val" in html

    def test_value_pair_dashes_without_value(self):
        html = rp._rk_value_pair_cell(
            {"has_value": False, "sf_value": 486, "value": 402,
             "rookie_value": 9999})
        assert html.count("&ndash;") == 2
        assert "486" not in html and "9999" not in html

    def test_adp_pair(self):
        html = rp._rk_adp_pair_cell(
            {"sf_avg_pick": 14.5, "avg_pick": 32.8})
        assert "2.03" in html and "3.09" in html
        empty = rp._rk_adp_pair_cell({})
        assert empty.count("&ndash;") == 2


def _fn_body(src, name):
    i = src.index(f"function {name}")
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
    raise AssertionError(f"unbalanced braces in {name}")


class TestClientSources:
    @classmethod
    def setup_class(cls):
        cls.prospects = (_ROOT / "static" / "prospects.js").read_text()
        cls.app = (_ROOT / "static" / "app.js").read_text()
        cls.page = (_ROOT / "dashboard_services" / "pages"
                    / "rookies_page.py").read_text()
        cls.css = (_ROOT / "static" / "dashboard.css").read_text()

    def test_board_sort_keys_present(self):
        for key in ("val_sf", "val_1qb", "adp_sf", "adp_1qb", "grade"):
            assert f"{key}:" in self.prospects
            assert f'value="{key}"' in self.page

    def test_board_header_columns(self):
        assert 'id="rkValHeader"' in self.page
        assert 'id="rkAdpHeader"' in self.page
        assert "92px 92px" in self.page

    def test_board_pair_renderers_gate_on_has_value(self):
        assert "function rkPairCell" in self.prospects
        assert "if (!r.has_value) return rkPairCell(null, null" \
            in self.prospects

    def test_modal_market_parity(self):
        rk = _fn_body(self.prospects, "rkRcRenderMarket")
        rcf = _fn_body(self.app, "rcfRcRenderMarket")
        # Prefix swap on identifier starts only (a blind replace
        # would corrupt words like "Market").
        assert re.sub(r"\brk(?=[A-Z])", "rcf", rk) == rcf

    def test_modal_skeleton_order(self):
        for src, p in ((self.prospects, "rk"), (self.app, "rcf")):
            mkt = src.index(f'id="{p}RcMarket"')
            std = src.index(f'id="{p}RcStanding"')
            comps = src.index(f'id="{p}RcComps"')
            assert mkt < std < comps

    def test_market_css_before_icons_marker(self):
        assert ".rc-mkt-grid" in self.css
        assert ".rc-mkt-val" in self.css
        assert self.css.index(".rc-mkt-grid") < \
            self.css.index("MERGED: icons.css")
        assert "border-radius: 999px" not in self.css


class TestMarketColumnHiding:
    """A class with no data for a market column hides the column
    (2026-12-12): the client gates on the full loaded board, SSR
    applies the same classes for the first paint, the page CSS drops
    the grid track, and the modal rail sticks while the main column
    scrolls."""

    @classmethod
    def setup_class(cls):
        cls.prospects = (_ROOT / "static" / "prospects.js").read_text()
        cls.page = (_ROOT / "dashboard_services" / "pages"
                    / "rookies_page.py").read_text()
        cls.css = (_ROOT / "static" / "dashboard.css").read_text()

    def test_client_gates(self):
        assert "function rkBoardHasValue" in self.prospects
        assert "function rkBoardHasAdp" in self.prospects
        assert "function rkSyncMarketColumns" in self.prospects
        assert "rkSyncMarketColumns();" in self.prospects
        assert "classList.toggle('rk-no-value', !hasVal)" in self.prospects
        assert "classList.toggle('rk-no-adp', !hasAdp)" in self.prospects

    def test_page_css_drops_tracks(self):
        assert "#prospectsCard.rk-no-value #rkValHeader" in self.page
        assert "#prospectsCard.rk-no-adp #rkAdpHeader" in self.page
        assert "#prospectsCard.rk-no-value.rk-no-adp .pr-grid-row" \
            in self.page
        # Skeleton pairs carry the column classes so they hide too.
        assert 'class="rk-pair pr-val"' in self.page
        assert 'class="rk-pair pr-adp"' in self.page

    def test_phone_both_columns_gone_grade_far_right(self):
        # At <=480px Prod/Eff/ADP cells are display:none, so a class
        # with neither Value nor ADP has exactly three visible cells
        # (rank | player | grade). The combined selector outranks the
        # single-class 480px rules and the combined 600px rule, so the
        # 480px block must carry its own combined rule with the
        # 3-track template; otherwise the 600px 5-track template wins,
        # grade sits mid-row, and the squeezed player track truncates
        # names (Kaedon's 2027 screenshot, 2026-12-13).
        import re
        blocks = re.findall(
            r"@media \(max-width: 480px\) \{(.*?)\n  \}", self.page,
            re.S)
        phone = [b for b in blocks if "rk-no-" in b]
        assert phone, "no 480px market-column block found"
        assert ("#prospectsCard.rk-no-value.rk-no-adp .pr-grid-row "
                "{ grid-template-columns: 66px minmax(0,1fr) 60px "
                "!important; }") in phone[-1]

    def test_ssr_applies_classes(self, monkeypatch):
        body = ('<div class="card central" id="prospectsCard">'
                '<div id="rkTableHeader" class="pr-grid-row" '
                'style="display:none"></div>'
                '<div id="rkCount" style="display:none;"></div>'
                '<div id="rkLoading" class="sk-list" '
                'style="margin-top:4px;"></div>'
                '<div id="rkList"></div></div>')
        monkeypatch.setattr(rp, "_prospects_ssr",
                            lambda: ("<div>row</div>", 1, 1, 1))
        monkeypatch.setitem(rp._ssr_cache, "mkt", (False, False))
        out = rp._inject_ssr_rows(body)
        assert 'class="card central rk-no-value rk-no-adp"' in out
        monkeypatch.setitem(rp._ssr_cache, "mkt", (True, False))
        out = rp._inject_ssr_rows(body)
        card_tag = out.split('id="prospectsCard"')[0]
        assert "rk-no-adp" in card_tag
        assert "rk-no-value" not in card_tag

    def test_rail_sticky_css(self):
        i = self.css.index(".rc-rail { position: sticky")
        block = self.css[max(0, i - 200):self.css.index("}", i)]
        assert "@media (min-width: 1025px)" in block
        assert "top: 44px" in block
        assert "max-height: calc(90vh - 44px)" in block
        assert "overflow-y: auto" in block


class TestChangelog:
    def test_feature_entry_present(self):
        from tests.pin_helpers import changelog_entry
        e = changelog_entry("dynasty value and rookie ADP")
        assert e["date"] == "2026-12-11"
        assert e["link"] == "/prospects"
        assert "value" in e["text"].lower()
        assert "ADP" in e["text"]


# ── Combined board: archive rows carry the same gated facts ────────
# The combined (?year=all) board merges archive-only classes through
# _shape_archive_rows, which historically attached no market fields,
# so priced archive players (Chase, Pitts, ...) rendered dashes.
# The gate adaptation: archive rows are drafted by construction
# (one graded row per drafted QB/RB/WR/TE — the profile bridge's
# premise), so the remaining test is sleeper-linked AND present,
# value > 0, in the live value map, per format. ADP attaches from
# the row's own class-year snapshot only.

def _fake_population(pos):
    # 40 values per distribution: component_percentile needs >= 30.
    return {
        "values": {
            "production": [float(i) for i in range(40)],
            "efficiency": [float(i) for i in range(40)],
            "breakout": [float(i) for i in range(40)],
            "competition": [float(i * 2) for i in range(40)],
            "athleticism": [],
        },
        "drivers": {
            "production": [float(i * 10) for i in range(40)],
            "efficiency": [float(i) for i in range(40)],
            "breakout": [i / 100.0 for i in range(40)],
        },
        "classes": [2016, 2024],
        "n": 40,
    }


def _archive_row(name, year, score, sleeper_id=None, position="WR"):
    r = {
        "player_name": name, "position": position,
        "draft_class_year": year, "school": "State U",
        "actual_pick": 12, "prospect_score": score,
        "production_score": 80.0, "efficiency_score": 80.0,
        "breakout_profile_score": 80.0, "competition_score": 60.0,
        "model_version": "3.7",
    }
    if sleeper_id is not None:
        r["sleeper_id"] = sleeper_id
    return r


class TestCombinedBoardMarket:
    def _patch_combined(self, monkeypatch, rows_by_year, active=2020):
        monkeypatch.setattr(
            ra, "_archive_store_rows",
            lambda year=None: [r for rows in rows_by_year.values()
                               for r in rows] if year is None
            else list(rows_by_year.get(year, [])))
        monkeypatch.setattr(ra, "reference_population",
                            lambda pos, ref_rows=None:
                            _fake_population(pos))
        monkeypatch.setattr(ra, "_reference_rows", lambda pos: [])
        monkeypatch.setattr(ra, "get_board_rows", lambda yr: [])
        from data_building.rookie_pipeline import pipeline
        monkeypatch.setattr(pipeline, "get_active_rookie_class",
                            lambda: active)
        _patch_value_sources(monkeypatch)
        ra._archive_cache.clear()

    def test_archive_rows_carry_gated_values(self, monkeypatch):
        rows = {2020: [
            _archive_row("Priced Archive", 2020, 88.0,
                         sleeper_id="900001"),
            _archive_row("Unpriced Archive", 2020, 91.0,
                         sleeper_id="900002"),
            _archive_row("Unlinked Archive", 2020, 85.0),
            _archive_row("Sf Only Archive", 2020, 82.0,
                         sleeper_id="900004"),
        ]}
        self._patch_combined(monkeypatch, rows)
        board = ra._combined_board_rows()
        by_name = {d["name"]: d for d in board}
        priced = by_name["Priced Archive"]
        assert priced["has_value"] is True
        assert priced["value"] == 402
        assert priced["sf_value"] == 486
        # Per-format independence survives the archive gate: 900004
        # has a 0 1QB value and a real SF one.
        sf_only = by_name["Sf Only Archive"]
        assert sf_only["has_value"] is True
        assert sf_only["value"] is None
        assert sf_only["sf_value"] == 275
        # Linked but unpriced, and unlinked: nulls, never a number.
        for name in ("Unpriced Archive", "Unlinked Archive"):
            d = by_name[name]
            assert d["has_value"] is False
            assert d["value"] is None
            assert d["sf_value"] is None
        # Default combined order is still grade, value or not: the
        # unpriced 91.0 leads the priced 88.0.
        assert [d["name"] for d in board] == [
            "Unpriced Archive", "Priced Archive",
            "Unlinked Archive", "Sf Only Archive"]
        assert [d["overall_rank"] for d in board] == [1, 2, 3, 4]

    def test_adp_from_own_class_snapshot_only(self, monkeypatch,
                                              tmp_path):
        import json as _json
        import utils.paths as upaths
        (tmp_path / "league_adp_rookie_sf_2020.json").write_text(
            _json.dumps({"900001": {"avg_pick": 9.2}}))
        (tmp_path / "league_adp_rookie_1qb_2020.json").write_text(
            _json.dumps({"900001": {"avg_pick": 14.5}}))
        monkeypatch.setattr(upaths, "DATA_DIR", tmp_path)
        monkeypatch.setattr(upaths, "CACHE_DIR", tmp_path)
        rows = {
            2020: [_archive_row("Priced Archive", 2020, 88.0,
                                sleeper_id="900001")],
            2019: [_archive_row("Older Priced", 2019, 90.0,
                                sleeper_id="900003")],
        }
        self._patch_combined(monkeypatch, rows)
        board = ra._combined_board_rows()
        by_name = {d["name"]: d for d in board}
        priced = by_name["Priced Archive"]
        assert priced["sf_avg_pick"] == 9.2
        assert priced["avg_pick"] == 14.5
        # 2019 is priced (900003 is in the value map) but has no
        # snapshot file: value attaches, ADP stays absent (dashes),
        # never borrowed from another class's snapshot.
        older = by_name["Older Priced"]
        assert older["has_value"] is True
        assert older["sf_value"] == 350
        assert "avg_pick" not in older
        assert "sf_avg_pick" not in older

    def test_combined_payload_keeps_market_fields(self, monkeypatch):
        rows = {2020: [_archive_row("Priced Archive", 2020, 88.0,
                                    sleeper_id="900001")]}
        self._patch_combined(monkeypatch, rows)
        resp = _client().get("/api/prospects/rankings?year=all")
        assert resp.status_code == 200
        payload = resp.get_json()
        assert payload["archive"] is True
        (d,) = payload["rankings"]
        assert d["has_value"] is True
        assert d["value"] == 402
        assert d["sf_value"] == 486
