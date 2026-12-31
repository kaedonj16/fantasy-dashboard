"""League Scores card redesign (Kaedon, 2026-12-16).

Covers the payload + client contract for the rebuilt cards:
(a) pregame cards surface the projection as the number, never a 0.0
    hero score;
(b) bracket tags come from the provider bracket provenance the
    preview stamps (Playoffs Rd N / Toilet Bowl Rd N / placement),
    and regular-season weeks carry no bracket tag;
(c) GOTW and Div game tags render only when the caller supplies the
    site's actual GOTW flags / a real division map;
(d) no per-card "Wk N" label is rendered (the week lives in the hub
    header / week selector).

Client rendering is driven through the same Node harness pattern as
tests/test_hub_league_scores.py.
"""
from __future__ import annotations

import json
import os
import subprocess
from unittest import mock

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from dashboard_services.matchups import (
    build_league_scores_list,
    league_scores_seed_map,
    matchup_bracket_tag,
)

_ROOT = os.path.join(os.path.dirname(__file__), "..")


def _team(rid, name, pid, record="10-4", rank=3):
    return {
        "name": name,
        "roster_id": str(rid),
        "avatar": "",
        "starters": [{"pid": pid, "pts": None}],
        "record": record,
        "rank": rank,
    }


def _matchup(left, right, **extra):
    m = {"matchup_id": 1, "left": left, "right": right}
    m.update(extra)
    return m


def _payload(matchups, **kwargs):
    proj = {}
    for m in matchups:
        for side in ("left", "right"):
            for p in (m.get(side) or {}).get("starters") or []:
                proj[p["pid"]] = 120.0
    return build_league_scores_list(
        matchups, viewer_rid="1", status_by_pid={}, proj_map=proj,
        league_id="L1", season=2026, week=15, **kwargs,
    )


# ── (a) payload: pregame numbers ─────────────────────────────────────

def test_payload_pregame_carries_proj_and_no_points_yet():
    out = _payload([_matchup(_team(1, "A", "a"), _team(2, "B", "b"))])
    assert out[0]["status"] == "pre"
    # The card's big number pregame is the projection; the raw score
    # stays 0 in the payload and the client must not hero it.
    assert out[0]["left"]["score"] == 0.0
    assert out[0]["left"]["proj"] == 120.0
    assert out[0]["left"]["record"] == "10-4"
    assert out[0]["left"]["rank"] == 3


# ── (b) bracket tags ─────────────────────────────────────────────────

def test_bracket_tag_labels():
    assert matchup_bracket_tag({"bracket": "winners", "bracket_round": 1}) == "Playoffs Rd 1"
    assert matchup_bracket_tag({"bracket": "losers", "bracket_round": 1}) == "Toilet Bowl Rd 1"
    assert matchup_bracket_tag({"bracket": "winners", "bracket_round": 2}) == "Playoffs Rd 2"
    assert matchup_bracket_tag({"bracket": "losers", "bracket_round": 3}) == "Toilet Bowl Rd 3"
    # A recorded placement uses the site's own bracket naming.
    assert matchup_bracket_tag(
        {"bracket": "winners", "bracket_round": 3, "placement": 3}) == "3rd Place"
    assert matchup_bracket_tag(
        {"bracket": "winners", "bracket_round": 3, "placement": 5}) == "5th Place"
    # No bracket provenance -> no tag, never a guess.
    assert matchup_bracket_tag({}) is None
    assert matchup_bracket_tag({"bracket": "winners"}) is None
    assert matchup_bracket_tag({"bracket_round": 1}) is None
    assert matchup_bracket_tag(None) is None


def test_payload_bracket_tags_from_preview_provenance():
    playoff = _matchup(_team(1, "A", "a"), _team(2, "B", "b"),
                       bracket="winners", bracket_round=1, placement=None)
    toilet = _matchup(_team(3, "C", "c"), _team(4, "D", "d"),
                      bracket="losers", bracket_round=1, placement=None)
    out = _payload([playoff, toilet])
    tags = {m["left"]["name"]: m["bracket_tag"] for m in out}
    assert tags["A"] == "Playoffs Rd 1"
    assert tags["C"] == "Toilet Bowl Rd 1"


def test_payload_regular_season_has_no_bracket_tag():
    out = _payload([_matchup(_team(1, "A", "a"), _team(2, "B", "b"))])
    assert out[0]["bracket_tag"] is None
    assert out[0]["is_gotw"] is False
    assert out[0]["is_div_game"] is False


def test_payload_playoff_game_is_not_a_div_game():
    # Kaedon (2026-12-19): a playoff game is not a divisional game
    # anymore, even when both teams share a division. The Div tag
    # drops so the bracket tag carries the card head.
    m = _matchup(_team(1, "A", "a"), _team(2, "B", "b"),
                 bracket="winners", bracket_round=1, placement=None)
    out = _payload([m], div_by_rid={1: 1, 2: 1})
    assert out[0]["bracket_tag"] == "Playoffs Rd 1"
    assert out[0]["is_div_game"] is False


def test_slide_playoff_banner_replaces_divisional(monkeypatch):
    # Carousel slides get the prominent playoff banner (Sleeper's
    # Round 1 strip as the reference), not a small badge.
    pytest.importorskip("pandas")
    import tests.test_matchup_game_sheet as gs

    base = {
        "left": {"name": "Left", "roster_id": "1", "pts_total": 12.0,
                 "starters": [{"pid": "1", "name": "Starter QB", "pos": "QB",
                               "nfl": "BUF", "pts": 12.0}], "bench": []},
        "right": {"name": "Right", "roster_id": "2", "pts_total": 9.0,
                  "starters": [{"pid": "9", "name": "Right RB", "pos": "RB",
                                "nfl": "MIA", "pts": 9.0}], "bench": []},
    }
    html = gs._render_slide(monkeypatch, {}, dict(base, bracket="winners", bracket_round=1))
    assert "m-playoff-banner is-winners" in html
    assert "Playoffs · Round 1" in html
    html = gs._render_slide(monkeypatch, {}, dict(base, bracket="losers", bracket_round=2))
    assert "m-playoff-banner is-losers" in html
    assert "Toilet Bowl · Round 2" in html
    html = gs._render_slide(monkeypatch, {}, base)
    assert "m-playoff-banner" not in html


def test_ls_card_head_declutter_css():
    css = open(os.path.join(_ROOT, "static", "dashboard.css"), encoding="utf-8").read()
    # Pills never wrap internally; the head row wraps instead, and the
    # first card clears the top of its view so its corners render.
    assert ".ls-card-head { display: flex; align-items: center; flex-wrap: wrap;" in css
    # Cards sit on the white --card surface like every other card on the
    # site (Kaedon, 2026-12-20: --card-soft #f8fafc blended into the
    # #f4f6f8 page); the neutral bracket tag takes the soft fill instead
    # so it keeps its contrast on the white card.
    assert ".ls-card { background: var(--card);" in css
    assert ".ls-tag { font-size: 11px; font-weight: 700; color: var(--text-muted); background: var(--card-soft);" in css
    # The "Your matchup" badge pill is gone (Kaedon, 2026-12-30
    # round 2): the viewer's own team carries the star marker.
    assert ".ls-you-badge" not in css
    assert ".ls-you-star {" in css and "white-space: nowrap; }" in css
    assert ".ls-view .ls-list { padding-top: 4px; }" in css
    assert ".m-playoff-banner {" in css
    # Winners strip is the sky gradient with navy text (mock variant B,
    # Kaedon's pick 2026-12-19).
    assert "background: linear-gradient(90deg, #38bdf8, #60a5fa);" in css
    assert ".weekly-hub .m-playoff-banner { margin: -8px -10px 8px; }" in css


# ── (c) GOTW / Div game / seeds only with real data ─────────────────

def test_payload_gotw_and_div_game_flags():
    m = _matchup(_team(1, "A", "a"), _team(2, "B", "b"))
    out = _payload([m], gotw_flags=[True], div_by_rid={1: 1, 2: 1})
    assert out[0]["is_gotw"] is True
    assert out[0]["is_div_game"] is True
    # Different divisions -> no Div game tag.
    out = _payload([m], gotw_flags=[False], div_by_rid={1: 1, 2: 2})
    assert out[0]["is_gotw"] is False
    assert out[0]["is_div_game"] is False
    # No division map at all -> no Div game tag.
    out = _payload([m], div_by_rid=None)
    assert out[0]["is_div_game"] is False


def test_seed_map_uses_site_seed_order():
    rosters = [
        {"roster_id": 1, "settings": {"wins": 10, "losses": 4, "fpts": 1500, "division": 1}},
        {"roster_id": 2, "settings": {"wins": 11, "losses": 3, "fpts": 1400, "division": 2}},
        {"roster_id": 3, "settings": {"wins": 9, "losses": 5, "fpts": 1600, "division": 1}},
        {"roster_id": 4, "settings": {"wins": 8, "losses": 6, "fpts": 1300, "division": 2}},
    ]
    seeds = league_scores_seed_map(rosters, div_by_rid={1: 1, 2: 2, 3: 1, 4: 2})
    # Division winners (rosters 1 and 2) seed ahead of wild cards.
    assert seeds["2"] == 1
    assert seeds["1"] == 2
    assert seeds["3"] == 3
    assert seeds["4"] == 4
    assert league_scores_seed_map([]) == {}
    assert league_scores_seed_map([{"roster_id": 1, "settings": {}}]) == {}


def test_payload_seed_stamped_only_when_supplied():
    m = _matchup(_team(1, "A", "a"), _team(2, "B", "b"))
    out = _payload([m], seed_by_rid={"1": 3, "2": 6})
    assert out[0]["left"]["seed"] == 3
    assert out[0]["right"]["seed"] == 6
    out = _payload([m])
    assert out[0]["left"]["seed"] is None


# ── preview stamps bracket provenance in playoff weeks ──────────────

_ROSTER_MAP = {str(i): f"Team {i}" for i in range(1, 11)}
_PLAYERS = {f"p{i}": {"name": f"P{i}", "pos": "RB", "team": "KC"}
            for i in range(1, 11)}


def _rosters():
    return [
        {"roster_id": i, "owner_id": f"o{i}", "players": [f"p{i}"],
         "starters": [f"p{i}"], "reserve": [],
         "settings": {"wins": 10, "losses": 4}}
        for i in range(1, 11)
    ]


def _rows(pairs):
    rows = []
    for mid, (a, b) in enumerate(pairs, start=1):
        for rid in (a, b):
            rows.append({"matchup_id": mid, "roster_id": rid, "points": 0.0,
                         "starters": [f"p{rid}"], "players": [f"p{rid}"],
                         "players_points": {}})
    return rows


def test_preview_playoff_week_stamps_bracket_provenance():
    from dashboard_services.matchups import build_matchup_preview

    winners = [
        {"m": 1, "r": 1, "t1": 1, "t2": 2, "w": None, "l": None},
        {"m": 2, "r": 1, "t1": 3, "t2": 4, "w": None, "l": None},
    ]
    losers = [
        {"m": 1, "r": 1, "t1": 5, "t2": 6, "w": None, "l": None},
        # The losers bracket's round-2 final (feeder-fed): without it
        # the one-match stub bracket would read as a confirmed 1-round
        # bracket whose only game is its final.
        {"m": 2, "r": 2, "t1_from": {"w": 1}, "t2": 7, "w": None, "l": None},
    ]
    brackets = {"winners": winners, "losers": losers}
    users = [{"user_id": f"o{i}", "roster_id": i, "display_name": f"U{i}"}
             for i in range(1, 11)]
    with mock.patch("dashboard_services.matchups.get_matchups",
                    return_value=_rows([(1, 2), (3, 4), (5, 6)])), \
            mock.patch("dashboard_services.matchups.get_rosters", return_value=_rosters()), \
            mock.patch("dashboard_services.matchups.get_users", return_value=users), \
            mock.patch("dashboard_services.matchups.get_league_settings",
                       return_value={"playoff_week_start": 15}), \
            mock.patch("dashboard_services.matchups.get_league", return_value={}), \
            mock.patch("dashboard_services.matchups.get_bracket",
                       side_effect=lambda p, l, k, s: brackets[k]), \
            mock.patch("dashboard_services.matchups.team_avatar", return_value=""):
        preview = build_matchup_preview(
            league_id="L1", week=15, roster_map=_ROSTER_MAP,
            players_map=_PLAYERS, season="2026", platform="sleeper",
            league_settings={"playoff_week_start": 15},
        )
    by_kind = {}
    for m in preview:
        by_kind.setdefault(m.get("bracket"), []).append(m)
    assert len(by_kind["winners"]) == 2
    assert len(by_kind["losers"]) == 1
    assert all(m["bracket_round"] == 1 for m in preview)
    tags = {matchup_bracket_tag(m) for m in preview}
    # The losers bracket is a confirmed 2-round bracket, so its round
    # 1 IS the semifinal under the dynamic labels (Kaedon, 2026-12-22);
    # the winners stub bracket confirms no total, so it stays numbered.
    assert tags == {"Playoffs Rd 1", "Toilet Bowl Semifinals"}
    # Confirmed totals stamp per bracket: the losers bracket's final
    # is positively identified (2 rounds); the winners stub bracket
    # shows no final, so its total stays unconfirmed (None) and its
    # round-1 label stays numbered rather than manufactured.
    assert all(m["bracket_total_rounds"] is None for m in by_kind["winners"])
    assert all(m["bracket_total_rounds"] == 2 for m in by_kind["losers"])


# ── client rendering (Node harness, same pattern as hub LS tests) ───

_HUB_LS_START = "/* Weekly hub: League Scores tab (My Matchup | League Scores)."


def _extract_ls_iife():
    src = open(os.path.join(_ROOT, "static", "app.js"), encoding="utf-8").read()
    start = src.index(_HUB_LS_START)
    end = src.index("})();", start) + len("})();")
    return src[start:end]


_NODE_HARNESS = r"""
const fs = require('fs');
const iifeSrc = fs.readFileSync(process.argv[2], 'utf8');
const scenario = JSON.parse(process.argv[3]);
let fetchCalls = [];
function makeEl(tag, attrs) {
  const el = {
    tagName: (tag || 'div').toUpperCase(),
    children: [],
    attributes: attrs || {},
    hidden: false,
    _lsWired: false,
    _lsLoading: false,
    textContent: '',
    innerHTML: '',
    isConnected: true,
    dataset: {},
    classList: {
      _s: new Set(),
      add(c) { this._s.add(c); },
      toggle(c, f) { if (f) this._s.add(c); else this._s.delete(c); },
      contains(c) { return this._s.has(c); },
    },
    getAttribute(name) { return this.attributes[name] || ''; },
    setAttribute(name, v) { this.attributes[name] = String(v); },
    querySelector(sel) {
      if (sel === '#weeklyMatchupsContainer') return global.__matchupView;
      if (sel === '[data-ls-view="league"]') return global.__leagueView;
      return null;
    },
    querySelectorAll(sel) {
      if (sel === '[data-ls-tab]') return [global.__tabMatchup, global.__tabLeague];
      return [];
    },
    closest(sel) {
      if (sel === '.matchups-shell') return global.__shell;
      if (sel === '[data-ls-tabs]') return global.__tabs;
      if (sel === '[data-ls-tab]') return null;
      return null;
    },
    contains(node) { return true; },
    addEventListener(type, fn) { (this._listeners[type] = this._listeners[type] || []).push(fn); },
    _listeners: {},
    _fire(type, ev) { (this._listeners[type] || []).forEach((fn) => fn(ev)); },
  };
  return el;
}
const shell = makeEl('div');
const tabs = makeEl('div', {
  'data-platform': scenario.platform || 'sleeper',
  'data-league-id': scenario.leagueId || '123',
  'data-season': scenario.season || '2026',
  'data-week': scenario.week || '15',
});
const tabMatchup = makeEl('button');
tabMatchup.setAttribute('data-ls-tab', 'matchup');
tabMatchup.classList.add('is-active');
const tabLeague = makeEl('button');
tabLeague.setAttribute('data-ls-tab', 'league');
const matchupView = makeEl('div');
matchupView.hidden = false;
const leagueView = makeEl('div');
leagueView.hidden = true;
global.__shell = shell;
global.__tabs = tabs;
global.__tabMatchup = tabMatchup;
global.__tabLeague = tabLeague;
global.__matchupView = matchupView;
global.__leagueView = leagueView;
const docListeners = {};
global.document = {
  readyState: 'complete',
  querySelector(sel) {
    if (sel === '[data-ls-tabs]') return tabs;
    return null;
  },
  getElementById(id) { return null; },
  addEventListener(type, fn) { (docListeners[type] = docListeners[type] || []).push(fn); },
  _fire(type, ev) { (docListeners[type] || []).forEach((fn) => fn(ev)); },
  createElement(tag) { return makeEl(tag); },
  body: makeEl('body'),
};
global.window = global;
if (scenario.viewerRid != null) global._viewerRid = scenario.viewerRid;
global.escapeHtml = (s) => String(s == null ? '' : s);
global.fetch = (url) => {
  fetchCalls.push(url);
  return Promise.resolve({ json: () => Promise.resolve(scenario.apiBody) });
};
eval(iifeSrc);
const clickEvent = {
  target: {
    closest(sel) {
      if (sel === '[data-ls-tab]') return tabLeague;
      return null;
    },
  },
  preventDefault() {},
};
global.document._fire('click', clickEvent);
setTimeout(() => {
  console.log(JSON.stringify({ leagueHtml: leagueView.innerHTML }));
  process.exit(0);
}, 100);
"""


def _run_harness(scenario):
    iife_path = "/tmp/ls_redesign_iife.js"
    harness_path = "/tmp/ls_redesign_harness.js"
    with open(iife_path, "w", encoding="utf-8") as f:
        f.write(_extract_ls_iife())
    with open(harness_path, "w", encoding="utf-8") as f:
        f.write(_NODE_HARNESS)
    proc = subprocess.run(
        ["node", harness_path, iife_path, json.dumps(scenario)],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip())


def _pregame_matchup(**extra):
    m = {
        "left": {"name": "Make Kamaraca Great Again", "score": 0.0, "proj": 122.6,
                 "record": "5-9", "seed": 6, "roster_id": "6", "is_you": True},
        "right": {"name": "Caleb's Casting Couch", "score": 0.0, "proj": 154.2,
                  "record": "10-4", "seed": 3},
        "win_prob": 22.0, "status": "pre", "is_you": True,
        "bracket_tag": "Playoffs Rd 1", "is_gotw": False, "is_div_game": False,
    }
    m.update(extra)
    return m


def test_client_pregame_shows_projection_not_zero_hero():
    out = _run_harness({
        "apiBody": {"matchups": [_pregame_matchup()], "week": 15},
    })
    html = out["leagueHtml"]
    # The big-number element carries the projection pregame.
    assert '<span class="ls-team-score">154.2</span>' in html
    assert '<span class="ls-team-score">122.6</span>' in html
    assert '<span class="ls-team-score">0.0</span>' not in html
    # Seed + record meta rides the team row.
    assert "3 seed" in html
    assert "10-4" in html
    assert "6 seed" in html


def test_client_renders_tags_and_no_week_label():
    out = _run_harness({
        "viewerRid": "6",
        "apiBody": {"matchups": [
            _pregame_matchup(),
            _pregame_matchup(
                left={"name": "Jeremiah pls save us", "score": 0.0, "proj": 110.4,
                      "record": "4-10", "seed": None},
                right={"name": "Hit the (Sa)Quon", "score": 0.0, "proj": 108.5,
                       "record": "5-9", "seed": None},
                is_you=False, bracket_tag="Toilet Bowl Rd 1",
                is_gotw=True, is_div_game=True, win_prob=56.0,
            ),
        ], "week": 15},
    })
    html = out["leagueHtml"]
    assert "Playoffs Rd 1" in html
    assert "Toilet Bowl Rd 1" in html
    assert "GOTW" in html
    assert "Div game" in html
    # The viewer's team (left, is_you) carries the star after its
    # name; no badge text anywhere.
    assert "ls-you-star" in html
    assert "Your matchup" not in html
    # (d) no per-card week label anywhere.
    assert "Wk 15" not in html
    assert "WK 15" not in html


def test_client_live_and_final_keep_score_hero():
    live = _pregame_matchup(status="in")
    live["left"] = dict(live["left"], score=45.5)
    live["right"] = dict(live["right"], score=60.2)
    out = _run_harness({"apiBody": {"matchups": [live], "week": 15}})
    html = out["leagueHtml"]
    assert '<span class="ls-team-score">60.2</span>' in html
    assert "Live" in html
    assert "proj 154.2" in html


def test_client_regular_season_card_has_no_tags():
    m = _pregame_matchup(bracket_tag=None, is_you=False)
    out = _run_harness({"apiBody": {"matchups": [m], "week": 15}})
    html = out["leagueHtml"]
    assert "Playoffs" not in html
    assert "GOTW" not in html
    assert "Div game" not in html
    assert "Wk 15" not in html


# ── sticky offset (CSS contract) ─────────────────────────────────────

def test_sticky_shell_clears_top_nav():
    css = open(os.path.join(_ROOT, "static", "dashboard.css"), encoding="utf-8").read()
    block_start = css.index(".wk-hub-col-match .matchups-shell")
    block = css[block_start:block_start + 700]
    assert "top: 12px;" not in block
    assert "var(--rz-nav-h" in block
    assert "scroll-margin-top" in css[css.index(".weekly-hub .matchups-shell"):]
