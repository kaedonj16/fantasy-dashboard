"""Dec 30 banner fixes: ESPN placement stamping, bracket-first
postseason state, the season-over gate, scoped bracket rebuilds,
and the scaffold-final confirmation.

Kaedon's reports, all on /portfolio My Leagues cards:

- an ESPN Round 1 loser showed "PLAYOFFS · RD 3" for the 5th Place
  Game (ESPN stamped a placement only on the semifinal losers' game,
  so the consolation ladder counted as main-path rounds and the
  last round had no identifiable final);
- KC fantasy-yearly's decided Week 16 final reappeared as a Week 17
  matchup (the preview builder clamped past-the-end weeks onto the
  last round, and the card endpoint only rewrote to the finalized
  week on Tuesdays);
- ESPN finals showed no banner (the background bracket rebuild ran
  without the owner's ESPN account scope, so private leagues rebuilt
  to an empty, negative-cached bracket; and a cold playoff sim
  suppressed the summary's bracket state outright).
"""
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parent.parent

from dashboard_services.providers import espn_api  # noqa: E402
from utils.standings import (  # noqa: E402
    bracket_final_match, postseason_card_info,
)


# ── ESPN consolation ladder: every decisive game stamped ─────────────


def _game(mid, period, tier, home, away, winner):
    return {"id": mid, "matchupPeriodId": period, "playoffTierType": tier,
            "winner": winner,
            "home": {"teamId": home, "totalPoints": 100.0},
            "away": {"teamId": away, "totalPoints": 90.0}}


def _eight_team_bracket():
    w, c = "WINNERS_BRACKET", "WINNERS_CONSOLATION_LADDER"
    schedule = [
        _game(1, 15, w, 1, 8, "HOME"), _game(2, 15, w, 4, 5, "HOME"),
        _game(3, 15, w, 2, 7, "HOME"), _game(4, 15, w, 3, 6, "HOME"),
        _game(5, 16, w, 1, 4, "HOME"), _game(6, 16, w, 2, 3, "AWAY"),
        _game(7, 16, c, 8, 5, "HOME"), _game(8, 16, c, 7, 6, "HOME"),
        _game(9, 17, w, 1, 3, "AWAY"),
        _game(10, 17, c, 4, 2, "HOME"), _game(11, 17, c, 8, 7, "HOME"),
        _game(12, 17, c, 5, 6, "HOME"),
    ]
    league = SimpleNamespace(
        settings=SimpleNamespace(reg_season_count=14, playoff_team_count=8,
                                 playoff_matchup_period_length=1),
        teams=[SimpleNamespace(team_id=i, standing=i) for i in range(1, 13)],
    )
    with patch.object(espn_api, "_playoff_schedule_cached",
                      return_value=schedule), \
            patch.object(espn_api, "_league", return_value=league):
        return espn_api.espn_get_bracket_like("1", 2026, "winners")


def test_espn_consolation_games_all_stamped_by_place():
    out = _eight_team_bracket()
    placement = [m for m in out if m.get("placement_family")]
    # 2 placement semis (non-decisive: flagged, no place) + the three
    # decisive games, each stamped with the place its winner takes.
    assert len(placement) == 5
    by_place = {m["p"]: m for m in placement if m.get("p")}
    assert set(by_place) == {3, 5, 7}
    assert {by_place[3]["t1"], by_place[3]["t2"]} == {4, 2}
    assert {by_place[5]["t1"], by_place[5]["t2"]} == {8, 7}
    assert {by_place[7]["t1"], by_place[7]["t2"]} == {5, 6}
    semis = [m for m in placement if not m.get("p")]
    assert len(semis) == 2
    assert all(m["r"] == 2 for m in semis)


def test_espn_fifth_place_game_is_not_a_main_path_round():
    out = _eight_team_bracket()
    main = [m for m in out if not m.get("placement_family")]
    # The final is positively identified again (a lone last-round
    # main-path match), so named rounds work for the finalists.
    final = bracket_final_match(main)
    assert final is not None and {final["t1"], final["t2"]} == {1, 3}
    from dashboard_services.matchups import confirmed_bracket_total_rounds
    assert confirmed_bracket_total_rounds(out) == 3
    champ = postseason_card_info(out, [], 3, 3)
    runner = postseason_card_info(out, [], 1, 3)
    assert champ["placement"] == "champion"
    assert runner["placement"] == "runner_up"
    # Team 8 plays the 5th Place game in round 3: its main-path run
    # ended in round 1, and no state may call that game "Round 3".
    info = postseason_card_info(out, [], 8, 3)
    assert info is not None
    assert info["round_label"] != "Round 3"
    assert info["eliminated"] is True


def test_placement_names_in_matchup_round_name():
    from dashboard_services.matchups import matchup_round_name
    assert matchup_round_name({
        "bracket": "winners", "placement": 5, "placement_family": True,
        "bracket_round": 3, "bracket_total_rounds": 3}) == "5th Place"
    # A non-decisive consolation game borrows no main-path name.
    assert matchup_round_name({
        "bracket": "winners", "placement": None, "placement_family": True,
        "bracket_round": 2, "bracket_total_rounds": 3}) is None
    # Main-path games are untouched.
    assert matchup_round_name({
        "bracket": "winners", "placement": None,
        "bracket_round": 3, "bracket_total_rounds": 3}) == "Championship"


# ── Scaffold final: feeder-resolved finalist is confirmed ────────────


def test_scaffold_final_confirms_finalist_when_round_lags():
    # ESPN shape via complete_bracket_with_games: semifinals decided,
    # the final's slots are feeder specs only. The caller derives
    # current round 1 (ESPN settings carry no playoff_week_start);
    # the finalist must still read as a Final appearance, not None.
    winners = [
        {"r": 1, "m": 1, "t1": 1, "t2": 4, "w": 1, "l": 4},
        {"r": 1, "m": 2, "t1": 2, "t2": 3, "w": 3, "l": 2},
        {"r": 2, "m": 3, "t1": None, "t2": None,
         "t1_from": {"w": 1}, "t2_from": {"w": 2}, "w": None, "l": None},
    ]
    info = postseason_card_info(winners, [], 1, 1)
    assert info is not None
    assert info["kind"] == "winners"
    assert info["round"] == 2
    assert info["round_label"] == "Final"
    assert info["placement"] is None
    # The semifinal LOSER is not a finalist through the same specs.
    loser = postseason_card_info(winners, [], 4, 1)
    assert loser is None or loser["round_label"] != "Final"


# ── Bracket-first summary state: a cold sim cannot suppress it ──────


def _started(rows, current_week=0, playoff_week_start=None):
    if rows and (rows[0] or {}).get("is_complete"):
        return True
    return bool(playoff_week_start and current_week
                and current_week >= playoff_week_start)


def _install_app(monkeypatch, rows, champ=()):
    fake = SimpleNamespace(
        _playoff_sim_cached=lambda ctx, platform, block=False: rows,
        _championship_sim_cached=lambda ctx, platform, prows: list(champ),
        _playoffs_started=_started,
    )
    monkeypatch.setitem(sys.modules, "app", fake)


def _ctx(**over):
    ctx = {
        "league_id": "L1", "season": 2026, "current_week": 15,
        "league_settings": {"playoff_week_start": 15, "playoff_teams": 6},
        "rosters": [],
    }
    ctx.update(over)
    return ctx


def test_cold_sim_still_yields_banner_from_bracket(monkeypatch):
    from dashboard_services import portfolio_board as pb
    _install_app(monkeypatch, [])  # sim cold
    winners = [
        {"r": 1, "m": 1, "t1": 3, "t2": 6, "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 4, "t2": 5, "w": None, "l": None},
        {"r": 2, "m": 3, "t1": None, "t2": None,
         "t1_from": {"w": 1}, "t2_from": {"w": 2}, "w": None, "l": None},
    ]
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket",
        lambda platform, league_id, kind, season:
            winners if kind == "winners" else [])
    out = pb.playoff_state_for_ctx(_ctx(), "sleeper", "3")
    assert out["playoffs_started"] is True
    assert out["postseason_kind"] == "winners"
    assert out["postseason_round_label"] == "Semifinal"
    assert out["postseason_unknown"] is False
    assert out["postseason_unknown_reason"] is None
    # The sim alone owns title %: still unset until it warms.
    assert out["title_pct"] is None


def test_cold_sim_and_no_bracket_is_unknown_with_reason(monkeypatch):
    from dashboard_services import portfolio_board as pb
    _install_app(monkeypatch, [])
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket",
        lambda platform, league_id, kind, season: [])
    out = pb.playoff_state_for_ctx(_ctx(), "sleeper", "3")
    assert out["playoffs_started"] is False
    assert out["postseason_kind"] is None
    assert out["postseason_unknown"] is True
    assert out["postseason_unknown_reason"] == "cold_sim"


def test_warm_sim_no_bracket_reason_is_no_bracket(monkeypatch):
    from dashboard_services import portfolio_board as pb
    rows = [{"roster_id": "3", "playoff_pct": 100.0, "is_complete": True}]
    _install_app(monkeypatch, rows)
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket",
        lambda platform, league_id, kind, season: [])
    out = pb.playoff_state_for_ctx(_ctx(), "sleeper", "3")
    assert out["postseason_unknown"] is True
    assert out["postseason_unknown_reason"] == "no_bracket"


# ── Season-over gate: no manufactured preview past the last span ────


def test_preview_past_last_round_span_builds_nothing():
    from dashboard_services.matchups import build_matchup_preview
    # KC shape: two rounds from Week 15 (spans 15, 16), the final
    # decided in Week 16. Week 17 is in no round's span.
    winners = [
        {"r": 1, "m": 1, "t1": 1, "t2": 4, "w": 1, "l": 4},
        {"r": 1, "m": 2, "t1": 2, "t2": 3, "w": 3, "l": 2},
        {"r": 2, "m": 3, "t1": 1, "t2": 3, "w": 3, "l": 1},
    ]
    rosters = [{"roster_id": i, "owner_id": f"o{i}", "players": [f"p{i}"],
                "starters": [f"p{i}"], "reserve": [],
                "settings": {"wins": 9, "losses": 5}} for i in range(1, 5)]
    users = [{"user_id": f"o{i}", "roster_id": i, "display_name": f"U{i}"}
             for i in range(1, 5)]
    rows = [{"matchup_id": 1, "roster_id": rid, "points": 0.0,
             "starters": [f"p{rid}"], "players": [f"p{rid}"],
             "players_points": {}} for rid in (1, 3)]
    brackets = {"winners": winners, "losers": []}
    with mock.patch("dashboard_services.matchups.get_matchups",
                    return_value=rows), \
            mock.patch("dashboard_services.matchups.get_rosters",
                       return_value=rosters), \
            mock.patch("dashboard_services.matchups.get_users",
                       return_value=users), \
            mock.patch("dashboard_services.matchups.get_league_settings",
                       return_value={"playoff_week_start": 15}), \
            mock.patch("dashboard_services.matchups.get_league",
                       return_value={}), \
            mock.patch("dashboard_services.matchups.get_bracket",
                       side_effect=lambda p, l, k, s: brackets[k]), \
            mock.patch("dashboard_services.matchups.team_avatar",
                       return_value=""):
        preview = build_matchup_preview(
            league_id="L1", week=17,
            roster_map={str(i): f"Team {i}" for i in range(1, 5)},
            players_map={f"p{i}": {"name": f"P{i}", "pos": "RB",
                                   "team": "KC"} for i in range(1, 5)},
            season="2026", platform="sleeper",
            league_settings={"playoff_week_start": 15})
    assert preview == []


def test_portfolio_postseason_past_last_span_is_empty(monkeypatch):
    import time

    import routes.user_pages_bp as bp
    winners = [
        {"r": 1, "m": 1, "t1": 3, "t2": 6, "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 4, "t2": 5, "w": None, "l": None},
        {"r": 2, "m": 3, "t1": 1, "t2": None, "t2_from": {"w": 1},
         "w": None, "l": None},
        {"r": 3, "m": 5, "t1": None, "t2": None,
         "t1_from": {"w": 3}, "t2_from": {"w": 4}, "w": None, "l": None},
    ]
    bp._BRACKET_CACHE[("sleeper", "L1", 2026)] = (time.time(), winners, [])
    monkeypatch.setattr(bp, "_kick_bracket_rebuild",
                        lambda *a, **k: None)
    ctx = _ctx(resolved_league_id="L1", rosters=[], users=[])
    # Spans are Weeks 15-17; Week 18 is past the end.
    assert bp._portfolio_postseason(ctx, "sleeper", "L1", 2026, "1", 18) == {}
    # Inside the span the state still resolves.
    out = bp._portfolio_postseason(ctx, "sleeper", "L1", 2026, "1", 15)
    assert out and out["kind"] == "winners"


def test_bracket_final_placement_helper_reads_decided_final(monkeypatch):
    import time

    import routes.user_pages_bp as bp
    winners = [
        {"r": 1, "m": 1, "t1": 1, "t2": 4, "w": 1, "l": 4},
        {"r": 1, "m": 2, "t1": 2, "t2": 3, "w": 3, "l": 2},
        {"r": 2, "m": 3, "t1": 1, "t2": 3, "w": 3, "l": 1},
    ]
    bp._BRACKET_CACHE[("sleeper", "L1", 2026)] = (time.time(), winners, [])
    monkeypatch.setattr(bp, "_kick_bracket_rebuild",
                        lambda *a, **k: None)
    assert bp._bracket_final_placement(
        {"resolved_league_id": "L1"}, "sleeper", "L1", 2026, "1") == "runner_up"
    assert bp._bracket_final_placement(
        {"resolved_league_id": "L1"}, "sleeper", "L1", 2026, "3") == "champion"
    assert bp._bracket_final_placement(
        {"resolved_league_id": "L1"}, "sleeper", "L1", 2026, "4") is None


# ── Scoped bracket rebuild (ESPN private leagues) ────────────────────


def test_bracket_rebuild_binds_owner_espn_scope(monkeypatch):
    import routes.user_pages_bp as bp
    seen = {}

    def _fake_get_bracket(platform, league_id, kind, season):
        seen[kind] = espn_api._bound_espn_account_id.get()
        return []

    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket", _fake_get_bracket)
    bp._fetch_brackets_live("espn", "L1", 2026, account_id=4242)
    assert seen == {"winners": 4242, "losers": 4242}
    seen.clear()
    bp._fetch_brackets_live("espn", "L1", 2026)
    assert seen == {"winners": None, "losers": None}
    # Non-ESPN platforms never bind a scope.
    seen.clear()
    bp._fetch_brackets_live("sleeper", "L1", 2026, account_id=4242)
    assert seen == {"winners": None, "losers": None}


# ── Layout shrink wiring ─────────────────────────────────────────────


def test_layout_shrink_wiring():
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "app.py").read_text()
    assert ("grid-template-columns:repeat(3,minmax(0,1fr))"
            in src)  # three shrunken cards on a row
    assert ".pf-layout-rail{grid-area:rail;min-width:0;position:sticky;top:116px;}" in src
    assert "grid-template-columns:minmax(0,1fr) 296px" in src  # rail width kept
    assert ".pf-lg-rec{font-size:36px" in src
    assert ".pf-lg-name{font-weight:900;font-size:15px" in src


# ── Added spec (Kaedon, 2026-12-30): concise Autopilot card line ────

def test_next_run_label_short_drops_today_tomorrow_and_et():
    from datetime import datetime, timezone
    from dashboard_services import autopilot_schedule as sched

    def _utc(y, m, d, hh=0, mm=0):
        return datetime(y, m, d, hh, mm, tzinfo=timezone.utc)

    # Tomorrow case: full label "Tomorrow, Thu 7:00 PM ET".
    assert sched.next_run_label(_utc(2026, 11, 25, 17, 0), rows=[]) == \
        "Tomorrow, Thu 7:00 PM ET"
    assert sched.next_run_label_short(
        _utc(2026, 11, 25, 17, 0), rows=[]) == "Thu 7:00 PM"
    # Today case.
    assert sched.next_run_label_short(
        _utc(2026, 11, 29, 16, 0), rows=[]) == "Sun 11:30 AM"
    # Far case: full label carries a date; the short one is day+time.
    assert sched.next_run_label_short(
        _utc(2026, 11, 29, 17, 0), rows=[]) == "Thu 7:00 PM"


def test_card_autopilot_line_uses_short_label_bar_keeps_full():
    src = (ROOT / "app.py").read_text()
    assert "next_run_label_short as _ap_next_short_label" in src
    # The card line appends the short label only -- no "Next run".
    assert "f\" &middot; {html.escape(_ap_next_short)}\"" in src
    assert "Next run {html.escape(_ap_next_text)}" not in src
    # The bar entry still carries the full label for its own line.
    assert '"next": _ap_next_text' in src
    assert '"next_short": _ap_next_short' in src
    # The client line builder prefers next_short and drops "Next run".
    assert "var nx=en.next_short||en.next;" in src
    assert "t+=' · Next run '+en.next" not in src
    # The Autopilot page's own next-run text is untouched.
    page = (ROOT / "dashboard_services/pages/autopilot_page.py").read_text()
    assert "ap-nextrun-main" in page


# ── Added spec: no wrap / no truncation fit on head + meta rows ─────

_FIT_HARNESS = r"""
const fs = require('fs');
const src = fs.readFileSync(process.argv[2], 'utf8');
const a = src.indexOf('function pfFitOneLine');
const b = src.indexOf('function armPendingExpiry');
if (a < 0 || b < 0) { console.error('extract failed'); process.exit(2); }
global.window = { getComputedStyle: (n) => ({ fontSize: (n._base || 11) + 'px' }) };
global.escapeHtml = (s) => String(s);
global.number = (v, d) => Number(v).toFixed(d);
eval(src.slice(a, b));

function mockEl(text, base, factor, kids) {
  const el = { _text: text, _base: base, _factor: factor, dataset: {},
               style: {}, children: kids || [], hidden: false };
  Object.defineProperty(el, 'textContent', { get() { return this._text; } });
  Object.defineProperty(el, 'scrollWidth', { get() {
    const own = this._text
      ? this._text.length * this._factor *
        parseFloat(this.style.fontSize || this._base)
      : 0;
    let sum = own;
    (this.children || []).forEach((c) => { sum += c.scrollWidth; });
    if (this.children && this.children.length > 1 && this._text === '') {
      sum += 6 * (this.children.length - 1); // flex gap
    }
    return sum;
  }});
  return el;
}

// Stress card 1: Jaxon Off -- head line with a long opponent name and
// the win % on the same row. Card inner width 259px at 3-across.
(function () {
  const txt = mockEl('Wk 17 · vs Chasing Down Victories', 11, 0.55);
  txt.classList = null;
  const wp = mockEl('46% to win', 11, 0.55);
  wp.offsetWidth = 62;
  const head = mockEl('', 11, 0.55, [txt, wp]);
  head.clientWidth = 259;
  head.querySelector = (sel) => sel === '.pf-live-head-txt' ? txt : null;
  pfFitHead(head);
  const size = parseFloat(txt.style.fontSize);
  if (!(size >= 10 && size < 11)) throw new Error('head size ' + size);
  if (!(txt.scrollWidth <= 259 - 62 - 6 - 2 + 1)) {
    throw new Error('head still overflows: ' + txt.scrollWidth);
  }
  if (txt.textContent !== 'Wk 17 · vs Chasing Down Victories') {
    throw new Error('head text changed');
  }
  if (wp.style.fontSize) throw new Error('win % chunk was shrunk');
})();

// Stress card 2: Gibbs It To Me -- meta line league + platform +
// posture on ONE line (was wrapping Contend to a second line).
(function () {
  const league = mockEl('Revenge of the Picks', 11, 0.62);
  const sep1 = mockEl('·', 11, 0.62);
  const plat = mockEl('ESPN', 11, 0.62);
  const sep2 = mockEl('·', 11, 0.62);
  const posture = mockEl('● Contend', 12, 0.62);
  const meta = mockEl('', 11, 0.62, [league, sep1, plat, sep2, posture]);
  meta.clientWidth = 259;
  pfFitOneLine(meta, 10);
  if (!(meta.scrollWidth <= 260)) {
    throw new Error('meta still overflows: ' + meta.scrollWidth);
  }
  [league, plat, posture].forEach((n) => {
    const s = parseFloat(n.style.fontSize || n._base);
    if (s < 10) throw new Error('part below floor: ' + s);
  });
  if (posture.textContent !== '● Contend') throw new Error('posture cut');
  if (league.textContent !== 'Revenge of the Picks') {
    throw new Error('league name cut');
  }
})();

// Week-prefix dedupe: with the banner carrying the week, the head
// line drops "Wk 17 · " but keeps opponent + win % in full.
(function () {
  const base = { status: 'pre', week: 17, you: { proj: 150.0 },
                 opp: { name: 'Chasing Down Victories' },
                 win_prob: 46, live: true };
  const withFlag = matchupHtml(Object.assign({ _banner_week: true }, base));
  if (withFlag.indexOf('Wk 17') !== -1) throw new Error('week kept');
  if (withFlag.indexOf('vs Chasing Down Victories') === -1) {
    throw new Error('opponent lost');
  }
  if (withFlag.indexOf('46% to win') === -1) throw new Error('win % lost');
  const plain = matchupHtml(base);
  if (plain.indexOf('Wk 17 · vs Chasing Down Victories') === -1) {
    throw new Error('prefix dropped without a banner');
  }
})();
console.log('fit harness ok');
"""


def test_one_line_fit_stress_cards_node(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    harness = tmp_path / "fit_harness.js"
    harness.write_text(_FIT_HARNESS)
    out = subprocess.run(
        [node, str(harness), str(ROOT / "static" / "app.js")],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "fit harness ok" in out.stdout


def test_no_wrap_no_ellipsis_css_wiring():
    app_src = (ROOT / "app.py").read_text()
    # Meta line: nowrap now (was flex-wrap:wrap).
    assert "gap:6px;flex-wrap:nowrap;min-width:0" in app_src
    assert ".pf-lg-meta>*{flex:0 0 auto;}" in app_src
    # Head text: ellipsis/clipping removed.
    assert (".pf-live-head-txt{white-space:nowrap;overflow:visible;"
            "text-overflow:clip;flex:0 0 auto;}") in app_src
    js = (ROOT / "static" / "app.js").read_text()
    assert "function pfFitOneLine" in js
    assert "pfFitSlotHeads(slot);" in js
    assert "pfFitMeta(card);" in js
