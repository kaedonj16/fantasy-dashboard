"""Timo-style Wrapped restyle + League | Personal decks (2026-12).

Covers: the per-slide Timo palette/mono-head/scope-bar markup the
renderer stamps on every deck, the Personal Season deck built from real
per-team data (archetype, position mix, heatmap, Team MVP, drought,
best/lost/never trade variants, league-ranked best claim, draft
revisited, final standing), the Personal Weekly deck (their game
badged, their performers/coaching/standings), fine-text removal, and
the share label naming the team for personal decks.

Season fixtures reuse the expansion suite's 4-team league (Alpha
champion, Beta runner-up, Delta winless in the regular season).
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import pandas as pd  # noqa: E402

from dashboard_services.pages import history_page as H  # noqa: E402
from test_season_wrapped_expansion import (  # noqa: E402
    BOX, DRAFT_PICKS, _ctx, _summary,
)


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    H._WRAPPED_PLAYER_CACHE.clear()
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()

    def _fake_matchups(platform, league_id, week, season=None):
        return [{"roster_id": rid, "starters": list(pp.keys()),
                 "players_points": dict(pp)}
                for rid, pp in (BOX.get(int(week)) or {}).items()]

    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _fake_matchups)
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_draft_picks",
        lambda platform, league_id, season, draft_id=None: list(DRAFT_PICKS))
    monkeypatch.setattr(
        "dashboard_services.season_efficiency.compute_league_season_efficiency",
        lambda ctx: {"by_rid": {
            1: {"actual": 500.0, "optimal": 520.0, "eff": 96.2},
            2: {"actual": 400.0, "optimal": 460.0, "eff": 87.0},
        }})
    monkeypatch.setattr(H, "_wrapped_luck",
                        lambda ctx: (("Alpha", 2.4), ("Gamma", -1.8)))
    yield
    H._WRAPPED_PLAYER_CACHE.clear()
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()


def _personal(team, rid):
    return H._build_season_personal_slides(
        _ctx(), _summary(), "Expansion League", 2025, team, rid)


def _kinds(slides):
    return [s["kind"] for s in slides]


def _by_kind(slides, kind):
    return next(s for s in slides if s["kind"] == kind)


# ── Personal Season deck ─────────────────────────────────────────────

def test_personal_season_deck_shape_for_champion():
    slides = _personal("Alpha", 1)
    assert _kinds(slides) == [
        "cover", "archetype", "posmix", "pheat", "mvp", "bestweek",
        "drought", "hardware", "besttrade", "waivers", "playerawards",
        "pstanding",
    ]
    cover = slides[0]
    assert cover["big"] == "Alpha"
    assert {b["label"] for b in cover["boxes"]} >= {"Record", "Points for"}


def test_personal_archetype_from_real_facts():
    arch = _by_kind(_personal("Alpha", 1), "archetype")
    # Alpha scored the most points in the fixture league.
    assert arch["title"] == "THE JUGGERNAUT"
    assert "TOP SCORER" in [b["k"] for b in arch["blocks"]]


def test_personal_position_mix_and_heatmap_are_real():
    slides = _personal("Alpha", 1)
    mix = _by_kind(slides, "posmix")
    assert {m["pos"] for m in mix["mix"]} == {"RB", "WR"}
    assert {m["best"] for m in mix["mix"]} == {"Alpha Back", "Wire Star"}
    assert sum(m["pts"] for m in mix["mix"]) > 0
    heat = _by_kind(slides, "pheat")
    assert len(heat["cells"]) == 6  # Weeks 1-6
    best = [c for c in heat["cells"] if c["best"]]
    assert len(best) == 1 and best[0]["pts"] == 135.0


def test_personal_team_mvp_is_their_top_starter():
    mvp = _by_kind(_personal("Alpha", 1), "mvp")
    assert mvp["hero"]["name"] == "Alpha Back"
    assert mvp["label"] == "Alpha Back"


def test_personal_drought_variants():
    # Delta lost Weeks 1-4 straight: a real drought slide.
    delta = _personal("Delta", 4)
    drought = _by_kind(delta, "drought")
    assert drought["big"] == "4"
    assert "without a win" in str(drought.get("label") or "")
    # Alpha only lost Week 1: no drought, quietest week instead.
    alpha_drought = _by_kind(_personal("Alpha", 1), "drought")
    assert "quietest week" in str(alpha_drought.get("label") or "")


def test_personal_trade_won_lost_and_never_dealt():
    won = _by_kind(_personal("Alpha", 1), "besttrade")
    assert "PAID" in won["title"]
    assert won["trade"]["net"] > 0
    lost = _by_kind(_personal("Beta", 2), "besttrade")
    assert "COST" in lost["title"]
    assert lost["trade"]["net"] < 0
    never = [s for s in _personal("Delta", 4)
             if s.get("label") == "Never dealt"]
    assert never and never[0]["big"] == "Delta"


def test_personal_best_claim_ranked_league_wide():
    claim = _by_kind(_personal("Alpha", 1), "waivers")
    assert claim["rows"][0][1] == "Wire Star"
    assert "No. 1 claim in the league" in claim["sub"]


def test_personal_draft_revisited_and_final_standing():
    slides = _personal("Alpha", 1)
    draft = _by_kind(slides, "playerawards")
    assert draft["title"] == "THE DRAFT, REVISITED"
    assert draft["plaques"][0]["award"] == "BEST PICK"
    assert draft["plaques"][0]["team"] == "Alpha Back"
    # Alpha's only first-rounder IS the best pick: no worst plaque.
    assert len(draft["plaques"]) == 1
    standing = _by_kind(slides, "pstanding")
    assert standing["big"] == "#1"  # champion


def test_personal_share_data_names_team():
    slides = _personal("Beta", 2)
    data = H._wrapped_personal_share_data("Beta", slides,
                                          "Expansion League", 2025)
    assert data["team"] == "Beta"
    finish = next(h for h in data["highlights"] if h["k"] == "FINISH")
    assert finish["v"] == "#2"


# ── Renderer: Timo layer + scope chrome ──────────────────────────────

def _two_slides():
    return [
        {"kind": "cover", "eyebrow": "SEASON WRAPPED", "big": "League",
         "num": False, "dp": 0, "suffix": "", "label": "", "sub": ""},
        {"kind": "mvp", "eyebrow": "LEAGUE MVP", "big": "100.0", "num": True,
         "dp": 1, "suffix": "", "label": "Alpha Back", "sub": "",
         "name": "Alpha Back", "team": "Alpha", "pos": "RB"},
        {"kind": "recap", "eyebrow": "SEASON RECAP", "big": "", "num": False,
         "dp": 0, "suffix": "", "label": "", "sub": "",
         "recap": {"league": "League", "season": "2025",
                   "highlights": [{"k": "TOP SCORER", "n": "Alpha",
                                   "v": "720.0"}]}},
    ]


def test_markup_stamps_timo_palette_scope_and_mono_head():
    html = H._wrapped_overlay_markup(
        _two_slides(), {"league": "League", "season": "2025"}, season=2025,
        scope="personal", team="Beta", teams=["Alpha", "Beta"])
    assert "wrapped-timo" in html
    # Exact-match pass: themes are stamped per slide KIND (the mock's own
    # assignment), not rotated by index: cover -> navy, archetype -> sky.
    assert "timo-t-navy" in html
    assert "timo-t-green" in html  # personal MVP theme
    assert "tw-head" in html
    assert "BR FANTASY" in html
    assert "data-scope='personal'" in html
    assert "wrapped-scope" in html
    assert "data-team='Beta'" in html
    # Full production chrome, in order, on every deck.
    for el in ("wrappedShare", "wrappedLink", "wrappedPause", "wrappedClose"):
        assert f'id="{el}"' in html
    assert html.index('id="wrappedShare"') < html.index('id="wrappedLink"') \
        < html.index('id="wrappedPause"') < html.index('id="wrappedClose"')


def test_markup_league_scope_has_no_team_param_needed():
    html = H._wrapped_overlay_markup(
        _two_slides(), {"league": "League", "season": "2025"}, season=2025,
        teams=["Alpha", "Beta"])
    assert "data-scope='league'" in html
    assert "wrapped-scope-on" in html


def test_fine_text_removed_from_league_slides():
    slides = H._build_wrapped_slides(_ctx(), _summary(),
                                     "Expansion League", 2025)
    performers = _by_kind(slides, "performers")
    assert performers.get("sub") in (None, "")
    waivers = _by_kind(slides, "waivers")
    assert "Ranked by points scored" not in str(waivers.get("sub") or "")


def test_timo_css_present_and_no_pill_radius():
    css = open("static/dashboard.css").read()
    assert ".wrapped-timo" in css
    assert ".wrapped-scope" in css
    assert "border-radius: 999px" not in css


# ── Personal Weekly deck ─────────────────────────────────────────────

def _weekly_ctx():
    df = pd.DataFrame([
        {"week": 3, "owner": "Alpha", "points": 150.5, "points_against": 90.2,
         "matchup_id": 1, "finalized": True, "roster_id": "r1"},
        {"week": 3, "owner": "Beta", "points": 90.2, "points_against": 150.5,
         "matchup_id": 1, "finalized": True, "roster_id": "r2"},
        {"week": 3, "owner": "Gamma", "points": 120.0, "points_against": 119.4,
         "matchup_id": 2, "finalized": True, "roster_id": "r3"},
        {"week": 3, "owner": "Delta", "points": 119.4, "points_against": 120.0,
         "matchup_id": 2, "finalized": True, "roster_id": "r4"},
    ])
    return {
        "platform": "sleeper", "league_id": "L1", "resolved_league_id": "L1",
        "season": 2026, "league": {"name": "Test League"},
        "df_weekly": df,
        "players_map": {
            "p1": {"name": "Star QB", "pos": "QB", "team": "KC"},
            "p2": {"name": "Star RB", "pos": "RB", "team": "SF"},
            "p3": {"name": "Star WR", "pos": "WR", "team": "DAL"},
            "p4": {"name": "Star TE", "pos": "TE", "team": "BAL"},
            "p5": {"name": "Cold K", "pos": "K", "team": "NE"},
            "p6": {"name": "Top D", "pos": "DEF", "team": "SF"},
        },
    }


def _weekly_boxscores(platform, league_id, week, season=None):
    return [
        {"roster_id": "r1", "players_points": {"p1": 32.5, "p2": 28.0, "p5": 1.2},
         "starters": ["p1", "p2", "p5"]},
        {"roster_id": "r3", "players_points": {"p3": 24.1, "p4": 18.6, "p6": 22.0},
         "starters": ["p3", "p4", "p6"]},
    ]


def test_personal_weekly_deck(monkeypatch):
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _weekly_boxscores)
    ctx = _weekly_ctx()
    slides = H._build_weekly_personal_slides(ctx, "Test League", 2026, 3,
                                              "Alpha", "r1")
    kinds = _kinds(slides)
    assert kinds[0] == "cover" and kinds[1] == "headline"
    assert "beat Beta" in slides[1]["text"]
    sb = _by_kind(slides, "scoreboard")
    mine = [g for g in sb["games"] if g.get("badge") == "YOUR GAME"]
    assert len(mine) == 1
    perf = _by_kind(slides, "performers")
    assert {r["k"] for r in perf["rows"]} == {"QB", "RB", "K"}
    assert all("League best" in r["vnote"] for r in perf["rows"])
    st = _by_kind(slides, "standings")
    assert any(r.get("cls") == "wrapped-row-you" and r.get("n") == "Alpha"
               for r in st["rows"] if isinstance(r, dict))
    om = _by_kind(slides, "ohmy")
    assert any(b["k"] == "THE LETDOWN" and b["n"] == "Cold K"
               for b in om["blocks"])


def test_personal_weekly_render_scope_and_share(monkeypatch):
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _weekly_boxscores)
    html = H.render_weekly_wrapped_overlay(_weekly_ctx(), 3,
                                           scope="personal", team="Alpha")
    assert "data-scope='personal'" in html
    assert "data-team='Alpha'" in html
    assert "wrapped-timo" in html
    data = H._wrapped_weekly_personal_share_data([], "Alpha", "Test League",
                                                  2026, 3)
    assert data["team"] == "Alpha"


def test_share_label_names_personal_team():
    from routes.history_bp import _share_label
    assert _share_label("season", {"league": "L", "season": "2025",
                                   "team": "Beta"}) == "L: Beta 2025 Season Wrapped"
    assert _share_label("weekly", {"league": "L", "week": 3,
                                   "team": "Beta"}) == "L: Beta Week 3 Wrapped"
    assert _share_label("weekly", {"league": "L", "week": 3}) == "L: Week 3 Wrapped"


def test_resolve_team_by_name_and_rid():
    ctx = _ctx()
    assert H._wrapped_resolve_team(ctx, "Gamma") == ("3", "Gamma")
    assert H._wrapped_resolve_team(ctx, "2") == ("2", "Beta")
    assert H._wrapped_resolve_team(ctx, "Nobody") == (None, None)
