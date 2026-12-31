"""Wrapped story cut pins (Kaedon's rulings, 2026-12-31).

Pins the data rules behind the story decks:
- every "points" figure is TOTAL points while rostered, bench included;
- the trade count line counts ALL deals, offseason and picks-only too,
  and a picks-only trader is never told he never dealt;
- zero trades + no meaningful adds still ships a "you stood pat" slide;
- a player name headlines at most once per slide and never repeats in
  a position chip;
- the Final Card's place falls back to the standings order when no
  bracket finish exists, and stays blank (fail-closed) live;
- the worst-drop combo is gated on sustained production, so a one-week
  spike never qualifies.
"""
import re

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import pandas as pd  # noqa: E402

from dashboard_services.pages import history_page as H  # noqa: E402
from test_season_wrapped_expansion import BOX, DRAFT_PICKS, _ctx, _summary  # noqa: E402


def _clear_caches():
    H._WRAPPED_PLAYER_CACHE.clear()
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()
    H._WRAPPED_ROSTER_TOTAL_CACHE.clear()
    H._WRAPPED_BOXSCORE_CACHE.clear()


@pytest.fixture(autouse=True)
def _base(monkeypatch):
    _clear_caches()

    def _fake_matchups(platform, league_id, week, season=None):
        return [{"roster_id": rid, "starters": list(pp.keys()),
                 "players_points": dict(pp)}
                for rid, pp in (BOX.get(int(week)) or {}).items()]

    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _fake_matchups)
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_draft_picks",
        lambda platform, league_id, season, draft_id=None: list(DRAFT_PICKS))
    monkeypatch.setattr(H, "_wrapped_luck",
                        lambda ctx: (("Alpha", 2.4), ("Gamma", -1.8)))
    yield
    _clear_caches()


def _personal(ctx, team, rid, **kw):
    return H._build_season_personal_slides(
        ctx, _summary(), "Expansion League", 2025, team, rid, **kw)


def _by_kind(slides, kind):
    return next(s for s in slides if s["kind"] == kind)


def _beats_html(slide):
    return " ".join(b["html"] for b in slide.get("beats") or [])


# ── Total points while rostered (bench included) ─────────────────────

def _bench_ctx(monkeypatch):
    """Roster 1 starts pA (10/wk) and benches pB (20/wk), Weeks 1-3."""
    def _matchups(platform, league_id, week, season=None):
        if int(week) not in (1, 2, 3):
            return []
        return [
            {"roster_id": 1, "starters": ["pA"],
             "players_points": {"pA": 10.0, "pB": 20.0}},
            {"roster_id": 2, "starters": ["pC"],
             "players_points": {"pC": 5.0}},
        ]
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _matchups)
    return {"platform": "sleeper", "league_id": "bench-league",
            "resolved_league_id": "bench-league", "season": 2025,
            "players_map": {}, "roster_map": {1: "Alpha", 2: "Beta"}}


def test_total_points_include_bench_points(monkeypatch):
    ctx = _bench_ctx(monkeypatch)
    totals = H._wrapped_total_points_by_player(ctx)
    # pB never started a game, yet every bench point is in his totals.
    assert sum(totals["pB"].values()) == 60.0
    assert sum(totals["pA"].values()) == 30.0
    # A post-trade window (Week 2 on) still counts the bench weeks.
    assert sum(v for w, v in totals["pB"].items() if w >= 2) == 40.0
    series = H._wrapped_player_total_series(ctx)
    assert series["pB"]["total"] == 60.0
    assert series["pB"]["starts"] == 0


# ── Trade counting: all deals, offseason and picks-only included ────

_OFFSEASON_MS = 1767225600000   # 2026-01-01: an offseason stamp
_INSEASON_MS = 1791321600000    # 2026-10-06: an in-season stamp


def _trade_row(week, ts, rids=(1, 2), assets=True):
    teams = [{"rid": r, "name": {1: "Alpha", 2: "Beta", 3: "Gamma"}[r],
              "gets": [{"pid": "pX"}] if assets else [],
              "sends": [{"pid": "pY"}] if assets else []} for r in rids]
    return {"kind": "trade", "week": week, "ts": ts,
            "data": {"teams": teams}}


def test_trade_count_includes_offseason_deals():
    ctx = _ctx()
    ctx["activity_df"] = pd.DataFrame([
        _trade_row(1, _OFFSEASON_MS),          # offseason, Week 1 bucket
        _trade_row(1, _OFFSEASON_MS + 86400000),
        _trade_row(6, _INSEASON_MS),           # the in-season deal
        _trade_row(3, _INSEASON_MS, rids=(2, 3)),  # not Alpha's deal
    ])
    assert H._wrapped_team_trade_count(ctx, "Alpha", 1) == 3
    assert H._wrapped_team_trade_count(ctx, "Gamma", 3) == 1


def test_story_trade_in_season_stamp_rule():
    assert H._story_trade_in_season(_INSEASON_MS, 6, 2026) is True
    assert H._story_trade_in_season(_OFFSEASON_MS, 1, 2026) is False
    # No usable stamp: Week 2+ counts as in-season, Week 1 does not.
    assert H._story_trade_in_season(None, 3, 2026) is True
    assert H._story_trade_in_season(None, 1, 2026) is False
    # A junk stamp (fixture-scale epoch) falls back to the week rule.
    assert H._story_trade_in_season(5, 2, 2025) is True


def test_picks_only_trader_is_not_stood_pat():
    ctx = _ctx(trade_assets=False)   # the deal moved picks only
    assert H._wrapped_team_trade_count(ctx, "Alpha", 1) == 1
    tx = _by_kind(_personal(ctx, "Alpha", 1), "transactions")
    html = _beats_html(tx)
    assert "You made 1 trade this season" in html
    assert "You stood pat" not in html


def test_stood_pat_slide_when_no_deals_or_claims():
    tx = _by_kind(_personal(_ctx(), "Delta", 4), "transactions")
    html = _beats_html(tx)
    assert "You stood pat" in html
    assert "No trades. No claims that stuck." in html


# ── Name-once rule ────────────────────────────────────────────────────

def test_player_name_headlines_at_most_once_per_slide():
    from test_season_wrapped_expansion import PLAYERS
    names = {p["name"] for p in PLAYERS.values()}
    for team, rid in (("Alpha", 1), ("Beta", 2), ("Delta", 4)):
        for slide in _personal(_ctx(), team, rid):
            heads = re.findall(r"<h2 class='b-head[^']*'>(.*?)</h2>",
                               _beats_html(slide), re.S)
            head_text = " ".join(re.sub(r"<[^>]+>", "", h) for h in heads)
            for name in names:
                assert head_text.count(name) <= 1, (team, slide["kind"], name)
            # Position chips carry a position, never a repeated name.
            for chip in re.findall(r"<span class='pos'>(.*?)</span>",
                                   _beats_html(slide)):
                assert chip.strip() not in names


# ── Final place: bracket first, standings fallback, live fail-closed ─

def test_final_place_falls_back_to_standings():
    # Gamma has no bracket placement in the fixture (only Alpha/Beta
    # reached the final), so the card falls back to the standings order.
    card = _by_kind(_personal(_ctx(), "Gamma", 3), "finalcard")
    assert card["big"] in ("#3", "#4")
    html = _beats_html(card)
    assert "Final Place" in html and "Missed Playoffs" in html


def test_final_card_live_mode_stays_fail_closed():
    card = _by_kind(_personal(_ctx(), "Alpha", 1, live=True), "finalcard")
    assert card["big"] == ""
    html = _beats_html(card)
    assert "Final Place" not in html
    assert "Champion" not in html
    assert "Best Week" in html   # the grid's fourth cell instead


def test_consolation_finish_beyond_playoff_count_is_missed_playoffs():
    # Kaedon's ruling (2026-12-31): the fixture league sends 2 teams
    # to the playoffs. Gamma finished 3rd -- a consolation finish
    # beyond the playoff count IS missing the playoffs, never a
    # playoff finish -- while the confirmed place still shows.
    card = _by_kind(_personal(_ctx(), "Gamma", 3), "finalcard")
    html = _beats_html(card)
    assert "Missed Playoffs" in html
    assert "Final Place" in html and "#3" in html
    assert "Playoff Team" not in html


# ── Story merges: every deck plays as story arcs (2026-12-31) ────────

def test_season_league_deck_merges_into_story_arcs():
    raw = H._build_wrapped_slides(_ctx(), _summary(), "Expansion League",
                                  2025)
    merged = H._story_merge_season_league(raw)
    assert [s["kind"] for s in merged] == [
        "cover", "crown", "yearstory", "stars", "hardware", "moves",
        "history", "finalstandings",
    ]
    assert all(s.get("story") and s.get("beats") for s in merged)
    # Nothing dropped silently: every raw slide's content rides a beat.
    raw_kinds = {s["kind"] for s in raw}
    assert raw_kinds <= {"cover", "champion", "road", "timeline", "mvp",
                         "playerawards", "records", "performers",
                         "hardware", "besttrade", "waivers", "moves",
                         "history", "finalstandings"}


def test_weekly_decks_merge_into_story_arcs():
    raw = [
        {"kind": "cover", "big": "WEEK 3", "label": "WRAPPED",
         "boxes": [{"num": "480.1", "label": "TOTAL PTS"}], "sub": ""},
        {"kind": "headline", "text": "Alpha hung 150.5 on the league."},
        {"kind": "scoreboard", "games": [
            {"winner": "Alpha", "winner_pts": 150.5, "loser": "Beta",
             "loser_pts": 90.2, "margin": 60.3, "badge": "STATEMENT WIN"}]},
        {"kind": "performers", "rows": [
            ("RB · Alpha", "Alpha Star", "40.0", "", True)]},
        {"kind": "coaching", "sections": []},
        {"kind": "standings", "rows": [], "lede": ""},
        {"kind": "playoffs", "counts": [], "sections": [], "alive": []},
        {"kind": "bracket", "rounds": []},
        {"kind": "gotw", "big": "GAME OF THE WEEK", "preview_teams": [],
         "duel_meta": [], "form": [], "stakes": [], "watch": {}},
        {"kind": "ohmy", "blocks": [
            {"k": "HEARTBREAK", "n": "Beta", "v": "90.2",
             "note": "Lost by 0.6"}]},
    ]
    merged = H._story_merge_weekly(raw)
    assert [s["kind"] for s in merged] == [
        "cover", "scoreboard", "stars", "calls", "picture", "bracket",
        "gotw", "ohmy",
    ]
    # The bracket slide is in no merge group: it passes through as-is.
    assert merged[5] is raw[7]
    cover_html = " ".join(b["html"] for b in merged[0]["beats"])
    assert "480.1" in cover_html and "Alpha hung 150.5" in cover_html
    # Personal weekly: the One Swap rides The Calls.
    raw_p = raw + [{"kind": "coulda_swap", "sections": []}]
    merged_p = H._story_merge_weekly(raw_p, personal=True)
    calls = next(s for s in merged_p if s["kind"] == "calls")
    assert calls["story_label"] == "The Calls"


def test_my_season_merges_and_chalk_is_gone():
    raw = [
        {"kind": "cover", "big": "MY SEASON", "boxes": [], "sub": ""},
        {"kind": "msplayoff", "num": 2, "suffix": " OF 3",
         "label": "playoff teams", "sub": ""},
        {"kind": "msrecord", "big": "24-18", "sub": ""},
        {"kind": "mstitle", "big": "TITLE RACE", "sub": ""},
        {"kind": "standings", "eyebrow": "TITLE ODDS · WEEK 12",
         "title": "Who can win it", "rows": [], "lede": ""},
        {"kind": "mschamp", "big": "CHAMPIONSHIP CARD", "boxes": [],
         "sub": ""},
        {"kind": "mvp", "eyebrow": "BIGGEST STEAL",
         "hero": {"name": "Steal Guy", "meta": "", "line": "",
                  "sub": ""}},
        {"kind": "performers", "rows": []},
        {"kind": "mvp", "eyebrow": "BIGGEST BUST",
         "hero": {"name": "Bust Guy", "meta": "", "line": "",
                  "sub": ""}},
        {"kind": "standings", "eyebrow": "BEST TEAMS", "rows": [],
         "lede": ""},
        {"kind": "yourseason", "rows": []},
        {"kind": "standings", "eyebrow": "LEAGUE BY LEAGUE", "rows": [],
         "lede": ""},
        {"kind": "msforget", "big": "FORGET IT", "sub": ""},
        {"kind": "mspostseason", "big": "THE POSTSEASON", "sub": ""},
        {"kind": "msverdict", "big": "THE VERDICT", "sub": ""},
    ]
    merged = H._story_merge_my_season(raw)
    assert [s["kind"] for s in merged] == [
        "cover", "portfolio", "titlerace", "yourguys", "leagues",
        "postseason", "verdict",
    ]
    assert all(s.get("story") and s.get("beats") for s in merged)
    guys = " ".join(b["html"] for s in merged if s["kind"] == "yourguys"
                    for b in s["beats"])
    assert "Steal Guy" in guys and "Bust Guy" in guys


# ── Worst drop: sustained-production gate ─────────────────────────────

def _drop_ctx(monkeypatch, spike=True, steady=True):
    def _matchups(platform, league_id, week, season=None):
        w = int(week)
        pp = {}
        if spike and 2 <= w <= 6:
            pp["pS"] = 30.0 if w == 2 else 2.0
        if steady and 2 <= w <= 5:
            pp["pT"] = {2: 10.0, 3: 11.0, 4: 9.0, 5: 12.0}[w]
        if not pp:
            return [{"roster_id": 1, "starters": [], "players_points": {}}]
        return [{"roster_id": 2, "starters": list(pp.keys()),
                 "players_points": pp},
                {"roster_id": 1, "starters": [], "players_points": {}}]
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _matchups)
    drops = []
    if spike:
        drops.append({"pid": "pS", "name": "Spike Guy", "pos": "RB"})
    if steady:
        drops.append({"pid": "pT", "name": "Steady Guy", "pos": "WR"})
    return {
        "platform": "sleeper", "league_id": "drop-league",
        "resolved_league_id": "drop-league", "season": 2025,
        "players_map": {"pS": {"name": "Spike Guy", "pos": "RB"},
                        "pT": {"name": "Steady Guy", "pos": "WR"}},
        "roster_map": {1: "Alpha", 2: "Beta"},
        "activity_df": pd.DataFrame([
            {"kind": "waiver", "week": 1, "ts": 1,
             "data": {"rid": 1, "name": "Alpha", "adds": [],
                      "drops": drops}},
        ]),
    }


def test_worst_drop_gate_rejects_one_week_spike(monkeypatch):
    ctx = _drop_ctx(monkeypatch, spike=True, steady=False)
    # 38.0 pts over 5 weeks (7.6 PPG) with a single 30-point spike:
    # under the PPG bar and not sustained, so no worst drop at all.
    assert H._wrapped_worst_drop(ctx, "Alpha", 1) is None


def test_worst_drop_picks_the_sustained_producer(monkeypatch):
    ctx = _drop_ctx(monkeypatch, spike=True, steady=True)
    drop = H._wrapped_worst_drop(ctx, "Alpha", 1)
    assert drop is not None
    assert drop["name"] == "Steady Guy"
    assert drop["pts"] == 42.0
    assert drop["ppg"] == 10.5
    assert drop["claimed_team"] == "Beta"


# ── Renderer: story slides carry the story system ─────────────────────

def test_story_slide_markup_carries_lava_and_beats():
    slides = _personal(_ctx(), "Alpha", 1)
    html = H._wrapped_overlay_markup(
        slides, {"league": "Expansion League", "season": "2025"},
        season=2025, scope="personal", team="Alpha",
        teams=["Alpha", "Beta"])
    assert "ws-story" in html
    assert "ws-g-lime" in html and "data-lava='lime'" in html
    assert "ws-beat anim-wipe" in html
    assert "ws-wm" in html
    # The story engine ships in the shared bootstrap for every deck.
    js = H._wrapped_bootstrap_js("wrapped")
    assert "wsBuildLava" in js and "wsWipeTo" in js and "wsStageBeats" in js
