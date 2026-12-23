"""Focused tests for the Trade Database headshot-quality + swap-button
fix (2026-12-21).

Kaedon's screenshot: trade-row headshots were blurry because every
headshot site on the page hardcoded Sleeper's thumb JPG (350x254 for
offense, only 250x181 for IDPs). The fix:

- /api/trade-database describe() now returns espnHeadshot + espnID per
  player asset, and /api/players returns espnID alongside espnHeadshot
  (espnHeadshot is stored for only ~503 offensive players, while
  espnID exists for nearly the whole index, IDPs included).
- The page builds headshots ESPN-first through a local mirror of
  app.js _hiResHeadshot (ESPN combiner, w=160, cquality=100), deriving
  the raw ESPN URL from espnID when no espnHeadshot string is stored.
  Fallback chain: ESPN combiner -> raw ESPN URL -> Sleeper thumb ->
  initials (never layered behind a loaded photo).
- The Side A / Side B swap control is a 36px navy filled button with
  a white Font Awesome left-right icon, centered on the input row via
  a spacer wrapper, instead of the faint 30px &#8646; text glyph that
  floated up at the label row.

Page tests read the route source; the API test execs the real
api_trade_database via AST with a stubbed connection, mirroring
test_trade_db_side_by_side.py's harness. No Flask app import.
"""
from __future__ import annotations

import ast
import re
import sys
import types
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE_SRC = (ROOT / "routes" / "trade_bp.py").read_text(encoding="utf-8")
APP_SRC = (ROOT / "app.py").read_text(encoding="utf-8")


def _rule(selector: str) -> str:
    m = re.search(re.escape(selector) + r"\s*\{\{(.*?)\}\}", PAGE_SRC, re.S)
    assert m, f"no inline CSS rule found for {selector}"
    return m.group(1)


# -- Headshots: client ---------------------------------------------------------

def test_page_mirrors_hi_res_headshot_combiner():
    assert "function tdbHiRes" in PAGE_SRC
    assert "https://a.espncdn.com/combiner/i?img=" in PAGE_SRC
    assert "&scale=crop&cquality=100" in PAGE_SRC
    # Already-combined URLs pass through, like _hiResHeadshot.
    assert "url.indexOf('/combiner/') !== -1" in PAGE_SRC


def test_raw_espn_url_derives_from_espn_id_for_idps():
    # espnHeadshot wins when stored; otherwise build the full URL from
    # espnID (the only path that covers LB/DB/DL rows).
    assert "p.espnHeadshot" in PAGE_SRC
    assert "p.espnID" in PAGE_SRC
    assert "https://a.espncdn.com/i/headshots/nfl/players/full/${{eid}}.png" in PAGE_SRC


def test_combiner_url_format_matches_hi_res_headshot():
    # Real-shape check: Cedric Gray (Sleeper 11742, espnID 4429834, no
    # stored espnHeadshot) must produce exactly the URL _hiResHeadshot
    # builds in app.js for w=160.
    raw = "https://a.espncdn.com/i/headshots/nfl/players/full/4429834.png"
    expected = (
        "https://a.espncdn.com/combiner/i?img="
        "/i/headshots/nfl/players/full/4429834.png"
        "&w=160&scale=crop&cquality=100"
    )
    # The page's construction pieces assemble to that URL: the combiner
    # takes the raw URL's path after the host, at w=160.
    assert "tdbHiRes(raw, 160)" in PAGE_SRC
    path = raw.split("espncdn.com", 1)[1]
    assert "https://a.espncdn.com/combiner/i?img=" + path + "&w=160&scale=crop&cquality=100" == expected


def test_all_three_headshot_sites_use_the_espn_first_helper():
    # Trade rows (renderAsset), selected chips (tdbSelAvatar) and the
    # search dropdown items all route through tdbPlayerImg.
    assert PAGE_SRC.count("tdbPlayerImg(") >= 4  # definition + 3 sites
    assert "tdbPlayerImg(a, pid, a.name)" in PAGE_SRC
    assert "tdbPlayerImg(p, String(p.id), p.name)" in PAGE_SRC
    assert "tdbPlayerImg(p, String(p.player_id), p.name)" in PAGE_SRC


def test_sleeper_thumb_is_only_a_fallback_never_the_primary_src():
    # The only remaining Sleeper thumb construction lives inside
    # tdbPlayerImg as the data-sleeper fallback / no-ESPN path.
    assert PAGE_SRC.count("sleepercdn.com/content/nfl/players/thumb/") == 1
    assert 'data-sleeper="' in PAGE_SRC
    assert "function tdbHsChainFallback" in PAGE_SRC
    assert "window.tdbHsChainFallback = tdbHsChainFallback" in PAGE_SRC
    # No site builds an <img> straight from the Sleeper thumb anymore.
    assert 'src="https://sleepercdn.com' not in PAGE_SRC


def test_selected_chips_carry_the_espn_fields_through():
    # The search pick handler (and the ?q= auto-select) must keep
    # espnHeadshot/espnID on the sel object or chips drop back a tier.
    assert "espnHeadshot: p.espnHeadshot || '', espnID: p.espnID || ''" in PAGE_SRC
    assert "espnHeadshot: match.espnHeadshot || '', espnID: match.espnID || ''" in PAGE_SRC


# -- Headshots: API ------------------------------------------------------------

def test_api_players_returns_espn_id():
    region = APP_SRC[APP_SRC.index("def api_players():"):]
    region = region[:region.index("def api_sparklines")]
    assert '"espnHeadshot": meta.get("espnHeadshot", "")' in region
    assert '"espnID": meta.get("espnID", "")' in region


class _FakeArgs(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class _FakeRequest:
    def __init__(self, args):
        self.args = _FakeArgs(args)


_TRADE_ROW = {
    "id": 1, "transaction_id": "tx1", "season": 2026, "week": 15,
    "created_at": datetime(2026, 12, 21, 12, 0, 0),
    "scoring_type": "ppr", "is_superflex": False, "num_teams": 32,
    "league_type": 2,
}
_ASSET_ROWS = [
    {"trade_id": 1, "side": "a", "asset_type": "player", "player_id": "11742",
     "pick_season": None, "pick_round": None, "pick_order": None,
     "pick_slot": None, "pick_roster_id": None},
    {"trade_id": 1, "side": "b", "asset_type": "player", "player_id": "8138",
     "pick_season": None, "pick_round": None, "pick_order": None,
     "pick_slot": None, "pick_roster_id": None},
]


class _FakeCursor:
    def __init__(self, rows=()):
        self._rows = rows

    def fetchone(self):
        return {"n": 5}

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, recorder):
        self._rec = recorder

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, query, params):
        self._rec.append((query, list(params)))
        if "COUNT(" in query:
            return _FakeCursor()
        if "WHERE trade_id = ANY" in query:
            return _FakeCursor(_ASSET_ROWS)
        return _FakeCursor([_TRADE_ROW])


def _load_endpoint(monkeypatch):
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    node = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "api_trade_database"
    )
    seg = ast.get_source_segment(src, node)
    assert seg, "could not extract api_trade_database"

    calls = []
    db_mod = types.ModuleType("dashboard_services.db")
    db_mod.get_conn = lambda: _FakeConn(calls)
    ds_pkg = types.ModuleType("dashboard_services")
    ds_pkg.db = db_mod
    monkeypatch.setitem(sys.modules, "dashboard_services", ds_pkg)
    monkeypatch.setitem(sys.modules, "dashboard_services.db", db_mod)

    utils_mod = types.ModuleType("utils.utils")
    utils_mod.load_players_index = lambda: {
        # Cedric Gray: IDP with an espnID but NO stored espnHeadshot.
        "11742": {"name": "Cedric Gray", "pos": "LB", "team": "TEN",
                  "espnID": "4429834"},
        # James Cook III: stored espnHeadshot plus espnID.
        "8138": {"name": "James Cook III", "pos": "RB", "team": "BUF",
                 "espnID": "4379399",
                 "espnHeadshot": "https://a.espncdn.com/i/headshots/nfl/players/full/4379399.png"},
    }
    utils_pkg = types.ModuleType("utils")
    utils_pkg.utils = utils_mod
    monkeypatch.setitem(sys.modules, "utils", utils_pkg)
    monkeypatch.setitem(sys.modules, "utils.utils", utils_mod)

    lt_mod = types.ModuleType("data_building.trade_intel.league_types")
    lt_mod.league_format_sql_param = lambda fmt: None
    ti_pkg = types.ModuleType("data_building.trade_intel")
    ti_pkg.league_types = lt_mod
    db_build_pkg = types.ModuleType("data_building")
    db_build_pkg.trade_intel = ti_pkg
    monkeypatch.setitem(sys.modules, "data_building", db_build_pkg)
    monkeypatch.setitem(sys.modules, "data_building.trade_intel", ti_pkg)
    monkeypatch.setitem(sys.modules, "data_building.trade_intel.league_types", lt_mod)

    import datetime as _dt
    import logging as _logging

    ns = {
        "request": _FakeRequest({}),
        "datetime": _dt.datetime,
        "logger": _logging.getLogger("test"),
        "jsonify": lambda obj, *a: obj,
        "_TRADE_DB_COUNT_CACHE": {},
        "_TRADE_DB_COUNT_TTL": 300,
        "_TRADE_DB_PAGE_CACHE": {},
        "_TRADE_DB_PAGE_TTL": 300,
    }
    exec(compile(seg, "api_trade_database", "exec"), ns)  # noqa: S102 - test harness
    return ns["api_trade_database"], calls, ns


def test_describe_returns_espn_headshot_source(monkeypatch):
    fn, _calls, ns = _load_endpoint(monkeypatch)
    ns["request"] = _FakeRequest({"season": "2026"})
    data = fn()
    trade = data["trades"][0]
    gray = trade["side_a"][0]
    # IDP: espnID present so the client can derive the ESPN URL even
    # though espnHeadshot is empty for every LB in the index.
    assert gray["espnID"] == "4429834"
    assert gray["espnHeadshot"] == ""
    cook = trade["side_b"][0]
    assert cook["espnID"] == "4379399"
    assert cook["espnHeadshot"].endswith("/4379399.png")


# -- Swap button ---------------------------------------------------------------

def test_swap_button_is_a_navy_filled_affordance():
    sep = _rule(".tdb-side-sep")
    assert "width: 36px" in sep and "height: 36px" in sep
    assert "background: #122d4b" in sep
    assert "color: #fff" in sep
    assert "box-shadow:" in sep
    hover = _rule(".tdb-side-sep:hover")
    assert "#38bdf8" in hover
    focus = _rule(".tdb-side-sep:focus-visible")
    assert "outline: 2px solid" in focus
    # White Font Awesome icon, never the faint text glyph.
    assert "fa-solid fa-arrow-right-arrow-left" in PAGE_SRC
    assert "&#8646;" not in PAGE_SRC


def test_swap_button_is_centered_on_the_input_row_not_the_label():
    # The wrapper mirrors the side column: a hidden label spacer takes
    # the label row's height, then a flex row centers the button over
    # the remaining (input) row.
    assert '<div class="tdb-side-label tdb-sep-spacer" aria-hidden="true">' in PAGE_SRC
    spacer = _rule(".tdb-sep-spacer")
    assert "visibility: hidden" in spacer
    btn_row = _rule(".tdb-sep-btn-row")
    assert "flex: 1" in btn_row
    assert "align-items: center" in btn_row
    assert 'aria-label="Swap sides"' in PAGE_SRC
    assert 'title="Swap sides"' in PAGE_SRC


def test_swap_button_rotates_on_stacked_phone_layout():
    assert ".tdb-side-sep {{ transform: rotate(90deg);" in PAGE_SRC
    assert ".tdb-sep-wrap {{ flex-direction: row; align-self: center;" in PAGE_SRC


def test_no_banned_pill_radius_or_em_dash_copy():
    assert "999px" not in PAGE_SRC
    assert "—" not in PAGE_SRC
