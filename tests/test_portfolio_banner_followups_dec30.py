"""Dec 30 follow-ups to PR #4068 (merged), from Kaedon's live
screenshot at 4:43 PM ET the same day:

1. Team names ellipsized on the 3-across cards ("Rebuild from ...",
   "Cook and Ball ..."). Names now get the same fit treatment as the
   head/meta rows: no ellipsis ever, the font steps down to an 11px
   floor, and a name that still cannot fit wraps in full.
2. The Yahoo league (1307110) showed no banner although the team is
   in its Week 17 final. Yahoo served no bracket at all
   (get_bracket_like was a stub returning []); it now derives one
   fail-closed from Yahoo settings + playoff-week scoreboards, with a
   strict championship gate so a final-week consolation game can
   never be named the Final.
3. Eliminated leagues sat in the top row under Sort: Urgency. The
   client sort now produces four blocks in every mode -- starred
   alive, starred eliminated, unstarred alive, unstarred eliminated
   (Kaedon's correction: starred eliminated cards sink within the
   starred group, they are not exempt) -- and a summary whose
   playoff state just landed re-applies the sort in every mode,
   matching the server.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("flask")
pytest.importorskip("pandas")

APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")


# ── 1. Team names: fit, never ellipsize ──────────────────────────────

_NAME_HARNESS = r"""
const fs = require('fs');
const src = fs.readFileSync(process.argv[2], 'utf8');
const a = src.indexOf('function pfFitOneLine');
const b = src.indexOf('function armPendingExpiry');
if (a < 0 || b < 0) { console.error('extract failed'); process.exit(2); }
global.window = { getComputedStyle: (n) => ({ fontSize: (n._base || 15) + 'px' }) };
global.escapeHtml = (s) => String(s);
global.number = (v, d) => Number(v).toFixed(d);
eval(src.slice(a, b));

function mockName(text, factor) {
  const el = { _text: text, _base: 15, _factor: factor, dataset: {},
               style: {}, children: [] };
  const set = new Set();
  el.classList = { add: (c) => set.add(c), remove: (c) => set.delete(c),
                   contains: (c) => set.has(c) };
  Object.defineProperty(el, 'textContent', { get() { return this._text; } });
  Object.defineProperty(el, 'scrollWidth', { get() {
    return this._text.length * this._factor *
      parseFloat(this.style.fontSize || this._base);
  }});
  return el;
}
// Title row at the real 3-across width: ~182px left for the name
// beside the checkbox/star/kebab tools.
function mockCard(text, factor) {
  const name = mockName(text, factor);
  const title = { clientWidth: 182, children: [name] };
  name.parentElement = title;
  return { name, card: { querySelector: (s) =>
    s === '.pf-lg-name' ? name : null } };
}

const STRESS = [
  'Rebuild from Hell', 'Cook and Ball Torture', 'reg season warriors',
  'Two Warrens, One Cup', "My Ladd's a Grower", 'Brock Hard and Swiftly',
  'Dicker? I hardly know her',
];
STRESS.forEach((t) => {
  const { name, card } = mockCard(t, 0.62);
  pfFitName(card);
  const size = parseFloat(name.style.fontSize || '15');
  if (size < 11) throw new Error(t + ': below floor ' + size);
  if (name.scrollWidth > 182 + 1) {
    throw new Error(t + ': still overflows at ' + size + 'px');
  }
  if (name.classList.contains('pf-lg-name--wrap')) {
    throw new Error(t + ': wrapped instead of fitting');
  }
  if (name.textContent !== t) throw new Error(t + ': text changed');
});

// A short name keeps its full 15px.
(function () {
  const { name, card } = mockCard('Tua in the Pink', 0.62);
  pfFitName(card);
  if (parseFloat(name.style.fontSize || '15') !== 15) {
    throw new Error('short name was shrunk');
  }
})();

// A name that cannot fit even at the floor wraps in full instead of
// truncating: the wrap class goes on and the text is untouched.
(function () {
  const long = 'A Team Name That Is Far Too Long For Any Card';
  const { name, card } = mockCard(long, 0.62);
  pfFitName(card);
  if (!name.classList.contains('pf-lg-name--wrap')) {
    throw new Error('long name did not fall back to wrap');
  }
  if (parseFloat(name.style.fontSize) < 11) {
    throw new Error('long name below floor');
  }
  if (name.textContent !== long) throw new Error('long name text changed');
})();
console.log('name fit harness ok');
"""


def test_team_name_fit_stress_names_node(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    harness = tmp_path / "name_fit_harness.js"
    harness.write_text(_NAME_HARNESS)
    out = subprocess.run(
        [node, str(harness), str(ROOT / "static" / "app.js")],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "name fit harness ok" in out.stdout


def test_team_name_css_has_no_ellipsis():
    # The name rule must not ellipsize anymore; the wrap fallback and
    # the fit wiring are present.
    assert "text-overflow:ellipsis;display:block;min-width:0;flex:1 1 auto" \
        not in APP_PY
    assert ".pf-lg-name--wrap{white-space:normal;}" in APP_PY
    assert "function pfFitName(card)" in APP_JS
    assert "pfFitName(card);" in APP_JS
    assert "pfFitName: pfFitName" in APP_JS


# ── 3. Eliminated sink (server render + client sort) ─────────────────

def _league(league_id, name, wins, losses, **extra):
    lg = {
        "league_id": league_id, "name": name, "platform": "sleeper",
        "season": 2026, "wins": wins, "losses": losses, "ties": 0,
        "record": f"{wins}-{losses}", "rank": 3, "total_teams": 10,
        "pf": 500.0, "total_value": 100.0, "all_players": {},
        "streak": [], "urgency": 0, "pos_user_vals": {},
        "pos_league_avgs": {}, "pos_user_pctile": {},
        "pos_user_rank": {}, "offseason": False, "team_name": name,
        "is_favorite": False,
    }
    lg.update(extra)
    return lg


def _render(leagues, current_week=17):
    from app import app, build_portfolio_body
    tw = sum(lg["wins"] for lg in leagues)
    tl = sum(lg["losses"] for lg in leagues)
    with app.test_request_context("/"):
        return build_portfolio_body(
            "kaedon", leagues, leagues, 2026,
            num_leagues=len(leagues), total_wins=tw, total_losses=tl,
            total_ties=0, current_week=current_week)


def _card_order(html):
    return re.findall(r"data-lg-key='sleeper:(\d+)'", html)


def test_server_order_starred_then_alive_then_eliminated():
    leagues = [
        _league("1", "Alive One", 8, 6,
                playoffs_started=True, playoff_alive=True),
        _league("2", "Elim Nine Wins", 9, 5,
                playoffs_started=True, playoff_alive=False),
        _league("3", "Elim Starred", 5, 9, is_favorite=True,
                playoffs_started=True, playoff_alive=False),
        _league("4", "Unknown Four", 7, 7,
                playoffs_started=False, playoff_alive=None),
        _league("8", "Alive Starred", 7, 7, is_favorite=True,
                playoffs_started=True, playoff_alive=True),
    ]
    order = _card_order(_render(leagues))
    # Four blocks: starred alive (8), starred eliminated (3) -- it
    # sinks within the starred group but never below an unstarred
    # card -- then unstarred alive/unknown (1, 4), then the 9-win
    # unstarred eliminated card (2) at the very bottom despite the
    # best record.
    assert order == ["8", "3", "1", "4", "2"]


_SORT_HARNESS = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const mode = process.argv[3];
let src = html.slice(html.indexOf('<script>(function(){'),
                     html.indexOf('</script>', html.indexOf('__pfApplySort')));
const a = src.indexOf('(function(){');
src = src.slice(a);
if (mode !== 'urgency') {
  src = src.replace("var sortMode='urgency';", "var sortMode='" + mode + "';");
  if (!src.includes("var sortMode='" + mode + "';")) {
    console.error('mode patch failed'); process.exit(2);
  }
}
function mockCard(key, attrs) {
  return { _attrs: attrs, style: {}, dataset: {},
    getAttribute(k) { return k in this._attrs ? this._attrs[k] : null; },
    setAttribute(k, v) { this._attrs[k] = v; },
    querySelector() { return null; } };
}
// Initial (server) order is deliberately scrambled: an eliminated
// card first, a starred eliminated card in the middle.
const CARDS = [
  mockCard('sleeper:2', { 'data-lg-key': 'sleeper:2', 'data-favorite': 'false',
    'data-playoff-started': 'true', 'data-playoff-alive': 'false',
    'data-wins': '12', 'data-losses': '2', 'data-rank': '1' }),
  mockCard('sleeper:1', { 'data-lg-key': 'sleeper:1', 'data-favorite': 'false',
    'data-playoff-started': 'true', 'data-playoff-alive': 'true',
    'data-wins': '8', 'data-losses': '6', 'data-rank': '3' }),
  mockCard('sleeper:3', { 'data-lg-key': 'sleeper:3', 'data-favorite': 'true',
    'data-playoff-started': 'true', 'data-playoff-alive': 'false',
    'data-wins': '5', 'data-losses': '9', 'data-rank': '8' }),
  mockCard('sleeper:5', { 'data-lg-key': 'sleeper:5', 'data-favorite': 'false',
    'data-playoff-started': 'true', 'data-playoff-alive': 'true',
    'data-wins': '10', 'data-losses': '4', 'data-rank': '2' }),
  mockCard('sleeper:6', { 'data-lg-key': 'sleeper:6', 'data-favorite': 'false',
    'data-playoff-started': 'true', 'data-playoff-alive': 'false',
    'data-wins': '9', 'data-losses': '5', 'data-rank': '4' }),
  mockCard('sleeper:4', { 'data-lg-key': 'sleeper:4', 'data-favorite': 'false',
    'data-playoff-started': 'false', 'data-wins': '7', 'data-losses': '7',
    'data-rank': '6' }),
  mockCard('sleeper:7', { 'data-lg-key': 'sleeper:7', 'data-favorite': 'true',
    'data-playoff-started': 'true', 'data-playoff-alive': 'true',
    'data-wins': '11', 'data-losses': '3', 'data-rank': '5' }),
];
const grid = { _kids: [],
  querySelectorAll() { return CARDS; },
  appendChild(c) { this._kids.push(c); },
  addEventListener() {} };
global.window = {};
global.localStorage = { getItem: () =>
    JSON.stringify(['sleeper:3', 'sleeper:7']), setItem: () => {} };
global.document = {
  querySelector: (s) => s === '.pf-lg-grid' ? grid : null,
  getElementById: () => null,
  addEventListener: () => {},
};
eval(src);
const order = grid._kids.map((c) => c.getAttribute('data-lg-key'));
console.log(JSON.stringify(order));
"""


def _client_order(tmp_path, mode):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    html = _render([_league("1", "Alive One", 8, 6)])
    page = tmp_path / "portfolio.html"
    page.write_text(html)
    harness = tmp_path / "sort_harness.js"
    harness.write_text(_SORT_HARNESS)
    out = subprocess.run(
        [node, str(harness), str(page), mode],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr
    import json
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_client_sort_urgency_four_blocks(tmp_path):
    # Four blocks: starred alive (7) before starred eliminated (3) --
    # 3 sinks within the starred group despite being starred first,
    # but never below an unstarred card; unstarred alive/unknown keep
    # server order (1, 5, 4); unstarred eliminated (2, 6) at the very
    # bottom in server order.
    assert _client_order(tmp_path, "urgency") == [
        "sleeper:7", "sleeper:3", "sleeper:1", "sleeper:5",
        "sleeper:4", "sleeper:2", "sleeper:6"]


def test_client_sort_record_four_blocks(tmp_path):
    # Record applies INSIDE each unstarred block: alive 5 (10 wins)
    # before 1 (8) before 4 (7); eliminated 2 (12 wins) before 6 (9)
    # -- but 2 still sinks below every non-eliminated card despite
    # the best record in the grid.
    assert _client_order(tmp_path, "record") == [
        "sleeper:7", "sleeper:3", "sleeper:5", "sleeper:1",
        "sleeper:4", "sleeper:2", "sleeper:6"]


def test_client_sort_standings_four_blocks(tmp_path):
    # Standings inside blocks: alive 5 (rank 2) before 1 (rank 3)
    # before 4 (rank 6); eliminated 2 (rank 1!) still sinks below
    # every non-eliminated card.
    assert _client_order(tmp_path, "standings") == [
        "sleeper:7", "sleeper:3", "sleeper:5", "sleeper:1",
        "sleeper:4", "sleeper:2", "sleeper:6"]


def test_sort_reapply_on_playoff_state_change_wiring():
    # renderSummary re-applies the sort when a card's playoff key
    # changes, in every mode (not only standings).
    assert "_poKeyBefore" in APP_JS and "_poKeyAfter" in APP_JS
    assert "_poKeyBefore !== _poKeyAfter" in APP_JS
    # The inline comparator carries the partition with the same
    # predicate the server uses.
    assert "function elimOf(c)" in APP_PY
    assert "data-playoff-started')==='true'" in APP_PY
    assert "data-playoff-alive')==='false'" in APP_PY


# ── 2. Yahoo bracket derivation (fail-closed) ────────────────────────

from dashboard_services.providers import yahoo_api  # noqa: E402
from utils.standings import postseason_card_info  # noqa: E402


def _y_team_entry(team_id, points):
    return {"team": [
        [{"team_key": f"461.l.1307110.t.{team_id}"},
         {"team_id": str(team_id)}, {"name": f"Team {team_id}"}],
        {"team_points": {"coverage_type": "week", "total": str(points)}},
    ]}


def _y_scoreboard(pairs, week):
    """pairs: [(home_id, away_id, home_pts, away_pts), ...]"""
    matchups = {"count": len(pairs)}
    for i, (h, a, hp, ap) in enumerate(pairs):
        matchups[str(i)] = {"matchup": {
            "week": str(week),
            "teams": {"count": 2,
                      "0": _y_team_entry(h, hp),
                      "1": _y_team_entry(a, ap)},
        }}
    return {"fantasy_content": {"league": [
        {"league_key": "461.l.1307110", "current_week": str(week)},
        {"scoreboard": {"week": str(week), "0": {"matchups": matchups}}},
    ]}}


def _y_settings(playoff_teams="6", start_week="15"):
    settings = {}
    if playoff_teams is not None:
        settings["num_playoff_teams"] = playoff_teams
    if start_week is not None:
        settings["playoff_start_week"] = start_week
    return {"fantasy_content": {"league": [
        {"league_key": "461.l.1307110", "num_teams": "10"},
        {"settings": [settings]},
    ]}}


# Standings: seeds 1..6 are the playoff field (wins, then PF).
_Y_WINS = {1: 11, 2: 10, 3: 9, 4: 9, 5: 8, 6: 7, 7: 6, 8: 5, 9: 4, 10: 3}
_Y_PF = {1: 1500, 2: 1450, 3: 1400, 4: 1350, 5: 1300, 6: 1250,
         7: 1200, 8: 1150, 9: 1100, 10: 1050}

# Kaedon's team is roster 4 (verified in the repo's Yahoo binding
# tests). Playoff chain: QF 4 beats 5, SF 4 upsets 1, final 4 vs 2.
_Y_WEEKS = {
    15: [(3, 6, 120, 100), (4, 5, 130, 110),   # quarterfinals
         (7, 10, 115, 95), (8, 9, 108, 102)],  # non-field consolation
    16: [(1, 4, 115, 125), (2, 3, 118, 105),   # semifinals
         (5, 6, 112, 100), (7, 8, 110, 104)],  # placement / consolation
    17: [(4, 2, 0, 0),                          # the final, unplayed
         (1, 3, 130, 120),                      # 3rd-place game
         (5, 6, 109, 101),                      # 5th-place game
         (7, 9, 111, 99)],                      # consolation
}


def _y_rosters():
    return [{"roster_id": rid,
             "settings": {"wins": _Y_WINS[rid], "ties": 0,
                          "fpts": _Y_PF[rid], "fpts_decimal": 0,
                          "fpts_against": 1000, "fpts_against_decimal": 0}}
            for rid in range(1, 11)]


def _y_bracket(monkeypatch, weeks=None, settings=None):
    weeks = _Y_WEEKS if weeks is None else weeks
    settings = _y_settings() if settings is None else settings

    def fake_get(token, path):
        if path.endswith("/settings"):
            return settings
        m = re.search(r"week=(\d+)", path)
        if m:
            return _y_scoreboard(weeks.get(int(m.group(1)), []),
                                 int(m.group(1)))
        return {}

    monkeypatch.setattr(yahoo_api, "_league_key_for_season",
                        lambda lid, season, token="": "461.l.1307110")
    monkeypatch.setattr(yahoo_api, "_yahoo_get", fake_get)
    monkeypatch.setattr(yahoo_api, "get_rosters",
                        lambda season, lid, token: _y_rosters())
    import utils.league_rules as lr
    monkeypatch.setattr(lr, "resolved_playoff_format",
                        lambda *a, **k: None)
    return yahoo_api.get_bracket_like("1307110", 2026, "winners", "tok")


def test_yahoo_bracket_derives_final_for_card(monkeypatch):
    bracket = _y_bracket(monkeypatch)
    assert bracket, "derivation returned no bracket"
    rounds = sorted({m["r"] for m in bracket})
    assert rounds == [1, 2, 3]
    finals = [m for m in bracket if m["r"] == 3]
    assert len(finals) == 1
    assert {finals[0]["t1"], finals[0]["t2"]} == {4, 2}
    info = postseason_card_info(bracket, [], 4, 3)
    assert info is not None
    assert info["kind"] == "winners"
    assert info["round_label"] == "Final"


def test_yahoo_semifinal_loser_is_not_in_the_final(monkeypatch):
    bracket = _y_bracket(monkeypatch)
    # Roster 1 lost its semifinal and plays the W17 3rd-place game:
    # that game is dropped by the strict gate, so no Final claim.
    info = postseason_card_info(bracket, [], 1, 3)
    assert info is None or info.get("round_label") != "Final"
    assert not any(
        m["r"] == 3 and {m["t1"], m["t2"]} == {1, 3} for m in bracket)


def test_yahoo_tied_semifinal_leaves_final_unconfirmed(monkeypatch):
    weeks = {w: list(games) for w, games in _Y_WEEKS.items()}
    weeks[16] = [(1, 4, 120, 120), (2, 3, 118, 105),
                 (5, 6, 112, 100), (7, 8, 110, 104)]
    bracket = _y_bracket(monkeypatch, weeks=weeks)
    # Roster 4's semifinal is tied, so the W17 game vs 2 cannot be
    # confirmed as the championship: the final round is dropped.
    assert all(m["r"] < 3 for m in bracket)
    info = postseason_card_info(bracket, [], 4, 3)
    assert info is None or info.get("round_label") != "Final"


def test_yahoo_missing_playoff_format_returns_empty(monkeypatch):
    assert _y_bracket(monkeypatch, settings=_y_settings(None, "15")) == []
    assert _y_bracket(monkeypatch, settings=_y_settings("6", None)) == []


def test_yahoo_missing_middle_week_fails_closed(monkeypatch):
    weeks = {15: _Y_WEEKS[15], 17: _Y_WEEKS[17]}
    assert _y_bracket(monkeypatch, weeks=weeks) == []


def test_yahoo_losers_and_token_gates(monkeypatch):
    assert yahoo_api.get_bracket_like(
        "1307110", 2026, "losers", "tok") == []
    assert yahoo_api.get_bracket_like(
        "1307110", 2026, "winners", "") == []


# ── 4. Gibbs: the ESPN scope double-enter (pinned live) ──────────────

from types import SimpleNamespace  # noqa: E402


def _started(rows, current_week=0, playoff_week_start=None):
    if rows and (rows[0] or {}).get("is_complete"):
        return True
    return bool(playoff_week_start and current_week
                and current_week >= playoff_week_start)


def _ctx(**over):
    ctx = {
        "league_id": "L1", "season": 2026, "current_week": 15,
        "league_settings": {"playoff_week_start": 15, "playoff_teams": 6},
        "rosters": [],
    }
    ctx.update(over)
    return ctx


def test_espn_scope_reused_for_losers_fetch_killed_the_banner(monkeypatch):
    """Regression for the pinned live exit (Revenge of the Picks,
    ESPN 1152061929, Gibbs It To Me): the persisted summary said
    postseason_unknown_reason="no_bracket" although the scoped
    bracket read returns a confirmed Final. Root cause:
    playoff_state_for_ctx entered ONE espn_account_scope manager for
    the winners fetch and the SAME manager again for the losers
    fetch; a @contextmanager generator cannot be re-entered, the
    AttributeError was swallowed, and _brackets_seen stayed False.
    The Gridiron summary carried the identical signature.
    """
    from dashboard_services import portfolio_board as pb

    fake = SimpleNamespace(
        _playoff_sim_cached=lambda ctx, platform, block=False: [
            {"roster_id": "3", "playoff_pct": 100.0, "is_complete": True}],
        _championship_sim_cached=lambda ctx, platform, prows: [],
        _playoffs_started=_started,
    )
    monkeypatch.setitem(sys.modules, "app", fake)
    winners = [
        {"r": 1, "m": 1, "t1": 3, "t2": 4, "w": 3, "l": 4},
        {"r": 1, "m": 2, "t1": 15, "t2": 6, "w": 15, "l": 6},
        {"r": 2, "m": 3, "t1": 3, "t2": 15, "w": None, "l": None},
        {"r": 2, "m": 4, "t1": 4, "t2": 6, "w": 4, "l": 6,
         "p": 3, "placement_family": True},
    ]
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket",
        lambda platform, league_id, kind, season:
            winners if kind == "winners" else [])
    ctx = _ctx(current_week=17,
               league_settings={"playoff_week_start": 16,
                                "playoff_teams": 4})
    out = pb.playoff_state_for_ctx(ctx, "espn", "3", account_id=1)
    assert out["playoffs_started"] is True
    assert out["postseason_kind"] == "winners"
    assert out["postseason_round_label"] == "Final"
    assert out["postseason_unknown"] is False
    assert out["postseason_unknown_reason"] is None
