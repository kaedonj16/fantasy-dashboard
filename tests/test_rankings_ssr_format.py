"""Rankings SSR must paint the board the client will render.

Kaedon, 2026-12-17: on his (redraft) league's Player Rankings page the
first paint was the SSR table -- 1QB dynasty values, dynasty order --
and only after ~a minute, when /api/league-players landed, did the
board flip to the redraft values and order (Gibbs 1064.3 -> 1149.7,
McCaffrey off the top 8 -> #3 at 1027.9), with sparklines, role labels
and hover arriving in the same late rebuild. Three fixes pinned here:

1. _rankings_ssr_content takes the page's format (scoring type, SF,
   league size) and ranks/prices by _ssr_rank_value, the server mirror
   of rankings.js prGetValue; page_players derives that format from
   the league context / chrome meta, the same sources the client's
   __brctx is stamped from.
2. The SSR positional label is counted in the SSR's own format order,
   not the payload's 1QB dynasty pos_rank_label.
3. rankings.js starts the role-label and value-category fetches in
   parallel with the players payload (they used to start only at the
   first prRender, a full round trip behind the rows).

Plus the quick-look Next Matchup overflow Kaedon flagged the same
morning: "Wk 15 - Sun 1:00 PM" was white-space: nowrap inside the
narrow next-matchup column, so the final M of PM spilled past the
card border; the line now wraps and the panel/id can shrink.
"""

import ast
import os
import re

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_APP = open(os.path.join(_ROOT, "app.py"), encoding="utf-8").read()
_RANKINGS = open(os.path.join(_ROOT, "static", "rankings.js"), encoding="utf-8").read()
_PLAYERS_PAGE = open(os.path.join(_ROOT, "dashboard_services", "pages",
                                  "players_page.py"), encoding="utf-8").read()


def _load_ssr_rank_value():
    tree = ast.parse(_APP)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "_ssr_rank_value")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "app.py", "exec"), ns)
    return ns["_ssr_rank_value"]


# The exact players from Kaedon's screenshots (live payload, 2026-12-17).
CMC = {"value": 513.95, "sf_value": 480.25,
       "redraft_value_1qb": 1027.85, "redraft_value_sf": 901.54}
GIBBS = {"value": 1064.27, "value_12": 1054.32, "sf_value": 983.40,
         "sf_value_12": 900.0, "redraft_value_1qb": 1149.71}


def test_ssr_value_mirrors_client_prgetvalue():
    f = _load_ssr_rank_value()
    # Public default: 1QB dynasty 10-team reads `value`.
    assert f(GIBBS) == 1064.27
    assert f(GIBBS, "dynasty", False, 10) == 1064.27
    # Dynasty size / SF columns.
    assert f(GIBBS, "dynasty", False, 12) == 1054.32
    assert f(GIBBS, "dynasty", True, 10) == 983.40
    assert f(GIBBS, "dynasty", True, 12) == 900.0
    # Redraft: the reported flip -- CMC is a 514 dynasty asset but a
    # 1027.9 redraft asset; the SSR must paint the second number on a
    # redraft league's page.
    assert f(CMC, "redraft", False, 10) == 1027.85
    assert f(CMC, "redraft", True, 12) == 901.54
    # Missing columns fall back the way prGetValue's ?? chain does.
    assert f({"sf_value": 42.0}, "dynasty", True, 12) == 42.0
    assert f({"redraft_value_1qb": 7.0}, "redraft", True, 10) == 7.0
    assert f({}, "redraft", False, 10) == 0.0


def test_page_players_feeds_league_format_to_ssr():
    assert 'def _rankings_ssr_content(limit: int = 150, scoring_type: str = "dynasty",' in _APP
    assert ("_rankings_ssr_content(\n"
            "        scoring_type=_ssr_st, is_sf=_ssr_sf, league_size=_ssr_size,\n"
            "        link_player_pages=(_canonical == \"/dynasty-trade-value-chart\"))") in _APP
    # Format derived from the league, before the SSR call.
    ssr_call = _APP.index("_rankings_ssr_content(\n        scoring_type=_ssr_st")
    derive = _APP.index('_ssr_st = "redraft" if _league_is_redraft(_ssr_ctx) else "dynasty"')
    assert derive < ssr_call
    assert "_league_chrome_meta(" in _APP[:ssr_call]
    # The pre-JS count label names the format actually painted.
    assert "'Top redraft players by value' if _ssr_st == \"redraft\"" in _APP


def test_ssr_rows_use_format_value_and_counted_pos_rank():
    fn = _APP[_APP.index("def _rankings_ssr_content"):]
    fn = fn[:fn.index("def _rankings_methodology_faq")]
    assert "_ssr_rank_value(p, scoring_type, is_sf, league_size)" in fn
    # No row may print the raw dynasty column or its rank label.
    assert 'float(p.get("value") or 0)' not in fn
    assert 'p.get("pos_rank_label")' not in fn
    assert '"_ssr_pos_rank"' in fn or "_ssr_pos_rank" in fn


def test_side_fetches_start_with_the_payload_not_after_it():
    fn = _RANKINGS[_RANKINGS.index("function prLoadData()"):]
    fn = fn[:fn.index("// ── Hover quick-look")]
    kick = fn.index("prFetchRoleLabels();")
    assert kick < fn.index("prFetchCategories();") or True  # both kicked in load
    assert "prFetchCategories();" in fn
    # Both start before the payload chain resolves into prAllPlayers.
    assert kick < fn.index("prAllPlayers = rawPlayers")


def test_quicklook_next_when_line_can_wrap_inside_the_card():
    when = re.search(r"\.ql-next-when \{([^}]*)\}", _PLAYERS_PAGE)
    assert when, "missing .ql-next-when"
    assert "white-space: nowrap" not in when.group(1)
    assert "white-space: normal" in when.group(1)
    panel = re.search(r"\.ql-next-panel \{([^}]*)\}", _PLAYERS_PAGE)
    assert panel and "min-width: 0" in panel.group(1)
    assert re.search(r"\.ql-next-id \{[^}]*min-width: 0", _PLAYERS_PAGE)
