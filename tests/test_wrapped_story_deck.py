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


# ── Position mix: the share is the POSITION's, the player is its top
#    scorer (Kaedon, 2027-01-01) ───────────────────────────────────────

def test_position_mix_rows_belong_to_the_position():
    # The old row paired a bare player name with the POSITION's total
    # and share, reading as "Walker scored 28% of my points". Now the
    # row headlines the position group, the total + big % are the
    # position's, and the player rides the meta line labeled as the
    # position's top scorer with HIS OWN points.
    build = _by_kind(_personal(_ctx(), "Alpha", 1), "build")
    html = _beats_html(build)
    rows = html.split("<div class='trow'>")[1:]
    mix = [r for r in rows if "Top scorer:" in r]
    assert len(mix) == 2
    rb, wr = mix
    # Headline is the position group; no player name in any headline.
    assert "Running Backs" in rb and "Wide Receivers" in wr
    for name in ("Alpha Back", "Wire Star"):
        assert not any(name in m for m in
                       re.findall(r"<span class='nm'>(.*?)</span>", html))
    # Position totals + shares stay exactly as computed (Alpha fixture:
    # RB 165.0 of 368.0 = 45%, WR 203.0 = 55%).
    assert "165.0 points" in rb and "45%" in rb
    assert "203.0 points" in wr and "55%" in wr
    # The top scorer carries his own starter points, not the position
    # total: Wire Star scored 89.0 of the WRs' 203.0.
    assert "Top scorer: Alpha Back · 165.0 pts" in rb
    assert "Top scorer: Wire Star · 89.0 pts" in wr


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


# ── Readability: one ink color per ground, AA contrast, chrome ──────
# clearance, and fit (Kaedon's live report, 2026-12-31: muted tiers
# washed out on the colored grounds, the control cluster sat on the
# eyebrow, dense slides clipped a row at the footer, the footer team
# name truncated, and story text must be one color -- white on the
# colored grounds, black on cream, the system's one light ground
# ("on white and cream it should be black text"); hierarchy from
# size/weight/tracking, muted tiers are the ink at reduced opacity).

from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
_CSS_ALL = (_ROOT / "static/dashboard.css").read_text()
_STORY_CSS = _CSS_ALL.split("Wrapped Story system", 1)[1].split(
    "MERGED: icons.css", 1)[0]
_STORY_CSS_NC = re.sub(r"/\*.*?\*/", "", _STORY_CSS, flags=re.S)


def _ground_rules():
    rules = {}
    for name, body in re.findall(
            r"\.ws-g-(\w+) \{ ([^}]*) \}", _STORY_CSS_NC):
        bg = re.search(r"background: (#[0-9a-f]{6})", body).group(1)
        scrim = re.search(r"--ws-scrim: rgba\(5,8,16,([0-9.]+)\)", body)
        ink = re.search(r"--ws-ink: (#[0-9a-f]{6})", body).group(1)
        rules[name] = (bg, float(scrim.group(1)) if scrim else 0.0, ink)
    return rules


# Per-ground ink: black only on cream, the system's one light
# ground (Kaedon: "on white and cream it should be black text" --
# no ground keyed white ships; cream #f6efdd is the near-white
# ground he was looking at). Every other ground, lime / yellow /
# gold included, keeps white ink.
_WS_BLACK_INK = {"cream"}


def test_story_text_ink_is_one_color_per_ground():
    rules = _ground_rules()
    assert len(rules) == 11  # every story ground key
    for name, body in re.findall(
            r"\.ws-g-(\w+) \{ ([^}]*) \}", _STORY_CSS_NC):
        ink = "#000000" if name in _WS_BLACK_INK else "#ffffff"
        assert f"color: {ink}" in body, name
        assert f"--ws-ink: {ink}" in body, name
        assert rules[name][2] == ink, name
    # Cream carries no dark veil: black ink needs none, so the
    # light ground and its wash read light again.
    assert rules["cream"][1] == 0.0
    # No text color declaration anywhere in the story system other
    # than the two inks, referenced directly or through the ink
    # vars (the outline watermark's transparent fill is the one
    # exception; its stroke is currentColor = the ink).
    values = {v.strip() for v in
              re.findall(r"(?<![-\w])color:\s*([^;]+);", _STORY_CSS_NC)}
    assert values <= {"#ffffff", "#000000", "transparent",
                      "var(--ws-ink, #ffffff)",
                      "var(--ws-chip-ink, #ffffff)"}, values
    # The leaf components are pinned to the ground ink directly, so
    # the global .meta / .pts utility rules can never recolor a
    # story tier.
    for leaf in (".trow .meta", ".trow .pts", ".trow .nm",
                 ".statgrid .k", ".statgrid .v",
                 ".sline .sk", ".sline .sv"):
        assert leaf in _STORY_CSS_NC
    assert "color: var(--ws-ink, #ffffff)" in _STORY_CSS_NC.split(
        ".sline .sk, .ws-story .sline .sv", 1)[1].split("}", 1)[0]


def _lum(rgb):
    def lin(v):
        v = v / 255.0
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _blend(fg, bg, a):
    return tuple(a * f + (1 - a) * b for f, b in zip(fg, bg))


def _cr(c1, c2):
    l1, l2 = _lum(c1), _lum(c2)
    if l1 < l2:
        l1, l2 = l2, l1
    return (l1 + 0.05) / (l2 + 0.05)


def _hex(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def test_story_tiers_pass_aa_against_brightest_wash():
    src = (_ROOT / "dashboard_services/pages/history_page.py").read_text()
    lava = {}
    block = src.split("WS_LAVA_COLORS = {", 1)[1].split("}", 1)[0]
    for name, cols in re.findall(r'(\w+):\s*\[([^\]]*)\]', block):
        lava[name] = [_hex(c) for c in re.findall(r'"(#[0-9a-f]{6})"', cols)]
    base_op = float(re.search(
        r"\.ws-fields \{\s*position: absolute; inset: -35%;\s*"
        r"filter: blur\(70px\) saturate\(1\.45\); opacity: ([0-9.]+);",
        _STORY_CSS_NC).group(1))
    strong_op = float(re.search(
        r"\.ws-strong \.ws-fields \{ opacity: ([0-9.]+); \}",
        _STORY_CSS_NC).group(1))
    black = (0, 0, 0)
    for name, (bg_hex, scrim, ink_hex) in _ground_rules().items():
        bg = _hex(bg_hex)
        ink = _hex(ink_hex)  # white on colored grounds, black on cream
        layer_op = strong_op if name == "lime" else base_op
        worst = None
        for af in (0.92, 1.0):  # sustained dense wash, absolute peak
            for wash in lava[name]:
                eff = _blend(wash, bg, layer_op * af)
                if scrim:
                    eff = _blend(black, eff, scrim)
                for op in (0.92, 0.95, 1.0):  # sub tier, footer, full
                    v = _cr(_blend(ink, eff, op), eff)
                    worst = v if worst is None else min(worst, v)
            flat = _blend(black, bg, scrim) if scrim else bg
            for op in (0.92, 0.95, 1.0):
                v = _cr(_blend(ink, flat, op), flat)
                worst = v if worst is None else min(worst, v)
        assert worst >= 4.5, f"{name}: worst tier contrast {worst:.2f}"


def test_story_top_padding_clears_overlay_chrome():
    # Progress segments end ~41px below the slide top and the
    # share/link/pause/close cluster at ~82px (desktop) /
    # max(84px, safe-area + 70px) (phone fullscreen): story content
    # starts at safe-area + 92px, the Timo slides' clearance.
    assert ("padding: calc(env(safe-area-inset-top) + 92px) 24px 14px;"
            in _STORY_CSS_NC)


def test_story_fit_stack_scrim_and_footer_autofit():
    assert ".ws-body > .ws-stack" in _STORY_CSS_NC
    assert ".ws-story .ws-scrim" in _STORY_CSS_NC
    foot = _STORY_CSS_NC.split(".ws-foot .team", 1)[1].split("}", 1)[0]
    assert "text-overflow: ellipsis" not in foot
    assert "max-width: 65%" not in foot
    js = H._wrapped_bootstrap_js("wrapped")
    assert "ws-stack" in js and "team.scrollWidth" in js
    body = H._wrapped_story_body(
        {"beats": [{"anim": "fade", "html": "<div class='b-line'>x</div>"}],
         "story_label": "The Build", "wm": ""},
        team_name="Reg Season Warriors", idx=5, total=12)
    assert "ws-scrim" in body


# ── Recap finale fixes (Kaedon, 2027-01-01) ────────────────────────
# The appended share-card slide is gone from the season decks (the
# Personal deck ends on its Recap slide; the card lives on the Share
# button now, and the finale carries its own Save button). The
# finale's eyebrow label is "Recap". The story top line and footer
# stretch across the content box -- they used to shrink to their
# text, so the brand and label collided ("BR FANTASYFINAL CARD")
# and the footer rule + count stopped mid-slide. Story-line values
# wrap balanced, never stranding a word ("points", "+48.8") alone.

def test_final_card_is_labeled_recap_and_carries_save():
    card = _by_kind(_personal(_ctx(), "Gamma", 3), "finalcard")
    assert card["story_label"] == "Recap"
    assert any("ws-save-btn" in b["html"] for b in card["beats"])
    assert "Save this one" in _beats_html(card)


def test_story_top_and_foot_stretch_full_width():
    assert (".ws-story .ws-top, .ws-story .ws-foot "
            "{ align-self: stretch; }") in _STORY_CSS_NC


def test_story_line_values_wrap_balanced():
    bodies = re.findall(r"\.ws-story \.sline \.sv \{([^}]*)\}",
                        _STORY_CSS_NC)
    assert any("text-wrap: balance" in b and "text-align: right" in b
               for b in bodies)


def test_save_button_delegation_and_tapzone_standoff():
    js = H._wrapped_bootstrap_js("wrapped")
    assert "closest('.ws-save-btn')" in js and "shareBtn.click()" in js
    assert ('.wrapped-overlay:has(.wrapped-slide[data-kind="finalcard"]'
            '.active) .wrapped-tap') in _CSS_ALL


def test_personal_deck_ends_on_recap_slide():
    ctx = _ctx()
    ctx["summary"] = _summary()
    html = H.render_history_wrapped_overlay(
        ctx, 2025, scope="personal", team="Gamma")
    # No appended recap card; the Recap slide is the finale.
    assert "data-kind='recap'" not in html
    assert html.rfind("data-kind='finalcard'") > \
        html.rfind("data-kind='ended'")
    tail = html.rsplit("data-kind='finalcard'", 1)[1]
    assert ">Recap<" in tail and "ws-save-btn" in tail


def test_finale_stays_open_and_reopen_resumes_at_recap():
    # Kaedon, 2026-12-31: the last slide is the recap, so the deck
    # stays open on it and a reopen lands back on it. Pins the shared
    # player (every namespace) rather than any one deck's markup.
    for ns in ("wrapped", "weekly-wrapped", "myseason"):
        js = H._wrapped_bootstrap_js(ns)
        # Advancing past the end is a no-op, never a dismissal.
        assert "if (n >= slides.length) return;" in js
        assert "if (n >= slides.length) { close(); return; }" not in js
        # Reaching the finale arms the resume memory, keyed by deck
        # identity (launcher URL + scope + team) on the launch element.
        assert "launch.__wrappedFinaleKey = deckKey()" in js
        assert "data-' + 'wrapped-url'" in js and "data-scope" in js \
            and "data-team" in js
        # open() resumes at the finale (settled via visited) only when
        # the stored key matches this deck's identity.
        assert "launch.__wrappedFinaleKey === deckKey()" in js
        assert "visited[start] = true" in js
        # The PRO upsell appended after the recap is not the finale.
        assert "data-kind') === 'pro-cta'" in js
    # The public share variant still builds (its exact-string surgery
    # on the preamble / launch handler must keep matching) and carries
    # the same end behavior with launch == null.
    pub = H._wrapped_public_bootstrap_js("wrapped")
    assert "if (n >= slides.length) return;" in pub
    assert "__wrappedFinaleKey" in pub
