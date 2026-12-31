"""Timo-style Wrapped restyle + League | Personal decks (2026-12).

Covers: the per-slide Timo palette/mono-head/scope-bar markup the
renderer stamps on every deck, the Personal Season STORY deck (the
approved 2026-12-31 story cut: cover / season arc / signature player /
transactions / draft revisited / how it ended / final card, all points
as totals while rostered, plus the combined Build / Coulda / Hardware /
Head-to-Head returns), the Personal Weekly deck (their game badged,
their performers/coaching/standings), fine-text removal, and the share
label naming the team for personal decks.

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

def _beats_html(slide):
    return " ".join(b["html"] for b in slide.get("beats") or [])


def test_personal_season_deck_shape_for_champion():
    slides = _personal("Alpha", 1)
    # The approved story cut plus the combined returns (Kaedon's
    # follow-up ruling, 2026-12-31): The Build and Your Hardware ride
    # between Draft Revisited and How It Ended. What Coulda Been and
    # Head to Head gate on data this fixture does not carry.
    assert _kinds(slides) == [
        "cover", "arc", "mvp", "transactions", "draft", "build",
        "trophies", "ended", "finalcard",
    ]
    assert all(s.get("story") and s.get("beats") for s in slides)
    assert [s["ground"] for s in slides] == [
        "blue", "black", "green", "lime", "blue", "royal", "gold",
        "cream", "navy",
    ]
    cover = slides[0]
    assert cover["big"] == "Alpha"
    assert cover["story_label"] == "Personal Wrapped"


def test_personal_arc_best_week_drought_and_record():
    arc = _by_kind(_personal("Alpha", 1), "arc")
    html = _beats_html(arc)
    assert "135.0" in html and "Week 6" in html  # the high
    assert "quietest week" in html  # Alpha has no drought: the low
    assert "3-1" in html  # and still: the record
    # Delta lost Weeks 1-4 straight: the drought is the turning point.
    delta_arc = _by_kind(_personal("Delta", 4), "arc")
    dhtml = _beats_html(delta_arc)
    assert "4 Games Without a Win" in dhtml
    assert "Weeks 1 to 4" in dhtml


def test_personal_team_mvp_is_their_top_starter():
    mvp = _by_kind(_personal("Alpha", 1), "mvp")
    assert mvp["hero"]["name"] == "Alpha Back"
    html = _beats_html(mvp)
    assert "Alpha Back" in html
    # Signature share is starter-based by definition.
    assert "35%" in html and "of your starter points" in html


def test_personal_trade_won_lost_and_stood_pat():
    won = _by_kind(_personal("Alpha", 1), "transactions")
    whtml = _beats_html(won)
    assert "You made 1 trade this season" in whtml
    assert "+46.0" in whtml and "You won the deal." in whtml
    lost = _by_kind(_personal("Beta", 2), "transactions")
    lhtml = _beats_html(lost)
    assert "-46.0" in lhtml and "That one cost you." in lhtml
    # Delta made no deals and no claims that stuck: stood pat, and the
    # slide still ships (with no trade rows staged).
    pat = _by_kind(_personal("Delta", 4), "transactions")
    phtml = _beats_html(pat)
    assert "You stood pat" in phtml
    assert "trow" not in phtml


def test_personal_best_claim_ranked_league_wide():
    tx = _by_kind(_personal("Alpha", 1), "transactions")
    html = _beats_html(tx)
    assert "Wire Star" in html
    assert "89.0 points while rostered" in html
    assert "No. 1 claim in the league" in html


def test_personal_draft_revisited_and_final_standing():
    slides = _personal("Alpha", 1)
    draft = _by_kind(slides, "draft")
    dhtml = _beats_html(draft)
    assert "Best Pick" in dhtml and "Alpha Back" in dhtml
    assert "165.0 points while rostered" in dhtml
    # Alpha's only first-rounder IS the best pick: no worst beat.
    assert "Worst First-Rounder" not in dhtml
    card = _by_kind(slides, "finalcard")
    assert card["big"] == "#1"  # champion
    chtml = _beats_html(card)
    assert "Champion" in chtml and "Final Place" in chtml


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


def _weekly_viewer_ctx():
    """The weekly ctx plus the roster/owner identity the viewer probe
    (_wrapped_your_season) resolves against: roster_map, rosters with
    owner ids, and the league's users."""
    ctx = _weekly_ctx()
    ctx["roster_map"] = {"r1": "Alpha", "r2": "Beta",
                         "r3": "Gamma", "r4": "Delta"}
    ctx["rosters"] = [
        {"roster_id": "r1", "owner_id": "u1"},
        {"roster_id": "r2", "owner_id": "u2"},
        {"roster_id": "r3", "owner_id": "u3"},
        {"roster_id": "r4", "owner_id": "u4"},
    ]
    ctx["users"] = [
        {"user_id": "u1", "username": "alpha_user"},
        {"user_id": "u2", "username": "beta_user"},
        {"user_id": "u3", "username": "gamma_user"},
        {"user_id": "u4", "username": "delta_user"},
    ]
    return ctx


def test_personal_weekly_defaults_to_viewer_team_by_roster_id(monkeypatch):
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _weekly_boxscores)
    html = H.render_weekly_wrapped_overlay(
        _weekly_viewer_ctx(), 3, scope="personal", team="",
        viewer={"roster_id": "r3", "user_id": None, "username": None})
    assert "data-scope='personal'" in html
    assert "data-team='Gamma'" in html


def test_personal_weekly_defaults_to_viewer_team_by_user_id(monkeypatch):
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _weekly_boxscores)
    html = H.render_weekly_wrapped_overlay(
        _weekly_viewer_ctx(), 3, scope="personal", team="",
        viewer={"roster_id": None, "user_id": "u2", "username": None})
    assert "data-scope='personal'" in html
    assert "data-team='Beta'" in html


def test_personal_weekly_specified_team_beats_viewer_default(monkeypatch):
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _weekly_boxscores)
    html = H.render_weekly_wrapped_overlay(
        _weekly_viewer_ctx(), 3, scope="personal", team="Alpha",
        viewer={"roster_id": "r3", "user_id": None, "username": None})
    assert "data-scope='personal'" in html
    assert "data-team='Alpha'" in html


def test_personal_weekly_unresolvable_viewer_gets_league_deck(monkeypatch):
    # Spectator / unlinked viewer: no team is guessed -- the league deck
    # comes back and the client opens the team picker instead.
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _weekly_boxscores)
    html = H.render_weekly_wrapped_overlay(
        _weekly_viewer_ctx(), 3, scope="personal", team="",
        viewer={"roster_id": None, "user_id": "u-nobody", "username": None})
    assert "data-scope='league'" in html


def test_personal_weekly_no_viewer_gets_league_deck(monkeypatch):
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _weekly_boxscores)
    html = H.render_weekly_wrapped_overlay(
        _weekly_viewer_ctx(), 3, scope="personal", team="")
    assert "data-scope='league'" in html


def test_weekly_endpoint_wires_viewer_and_viewer_cache_key():
    # The /api/weekly/.../wrapped endpoint must hand the renderer the
    # session viewer (same keys the Season endpoint reads) and keep
    # team-less Personal decks from crossing viewers in the cache.
    from pathlib import Path
    src = Path("routes/history_bp.py").read_text()
    block = src.split("def api_weekly_wrapped")[1].split("\ndef ")[0]
    assert '"viewer_user_id"' in block and '"viewer_roster_id"' in block
    assert "viewer=viewer" in block
    assert "_wrapped_viewer_digest(viewer)" in block


def test_weekly_bootstrap_personal_default_path():
    # The weekly Personal button fetches the team-less Personal deck
    # and only swaps when the returned deck is actually Personal;
    # otherwise the team picker opens on the current deck.
    js = H._wrapped_bootstrap_js("weekly-wrapped")
    assert "loadPersonalDefault" in js
    assert "scope=personal'" in js
    assert "wrapped-overlay-wk" in js
    assert "getAttribute('data-scope') === 'personal'" in js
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
