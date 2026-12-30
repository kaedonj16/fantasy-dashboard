"""Live Personal Season Wrapped (Kaedon, 2026-12-30).

"Your Recap" on the dashboard opens the viewer's PERSONAL Season
Wrapped deck generated from the LIVE current season at elimination.
Placement in that deck is fail-closed: the finish is a
bracket-confirmed place (utils.standings.confirmed_placement_finish)
or nothing -- the archived path's standings-order finish must never
leak into a live deck, where it would print a regular-season rank
as a playoff finish.

Builder fixtures reuse the expansion suite's 4-team league (Alpha
champion, Beta runner-up), so the archived finish for Beta is 2.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

from pathlib import Path  # noqa: E402

from dashboard_services.pages import history_page as H  # noqa: E402
from test_season_wrapped_expansion import (  # noqa: E402
    BOX, DRAFT_PICKS, _ctx, _summary,
)

ROOT = Path(__file__).parents[1]
HISTORY_BP_PY = (ROOT / "routes" / "history_bp.py").read_text(
    encoding="utf-8")
DASH_PY = (ROOT / "dashboard_services" / "pages"
           / "dashboard_page.py").read_text(encoding="utf-8")
DASH_CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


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


def _live(team, rid, finish, **kw):
    return H._build_season_personal_slides(
        _ctx(), _summary(), "Expansion League", 2025, team, rid,
        live=True, confirmed_finish=finish, **kw)


def _kinds(slides):
    return [s["kind"] for s in slides]


def _by_kind(slides, kind):
    return next(s for s in slides if s["kind"] == kind)


# ── Live gating: no confirmed finish, no placement claim ────────────

def test_live_without_finish_drops_standing_and_cover_box():
    slides = _live("Beta", 2, None)
    assert "pstanding" not in _kinds(slides)
    cover = _by_kind(slides, "cover")
    assert [b["label"] for b in cover["boxes"]] == [
        "Record", "Points for", "Pts / Game"]
    # The share card's FINISH highlight comes from the standing
    # slide, so it is gone too.
    data = H._wrapped_personal_share_data(
        "Beta", slides, "Expansion League", 2025)
    assert all(h["k"] != "FINISH" for h in data["highlights"])


def test_live_with_confirmed_finish_uses_it_everywhere():
    slides = _live("Beta", 2, 5)
    standing = _by_kind(slides, "pstanding")
    assert standing["big"] == "#5"
    cover = _by_kind(slides, "cover")
    finish_box = next(b for b in cover["boxes"] if b["label"] == "Finish")
    assert finish_box["num"] == "5th"
    data = H._wrapped_personal_share_data(
        "Beta", slides, "Expansion League", 2025)
    finish = next(h for h in data["highlights"] if h["k"] == "FINISH")
    assert finish["v"] == "#5"


def test_live_archetype_fallback_never_claims_a_place(monkeypatch):
    # Force the no-badges fallback block (the only archetype content
    # that ever printed a place).
    monkeypatch.setattr(H, "_wrapped_personal_archetype",
                        lambda *a, **k: ("THE GRINDER", []))
    archived = H._build_season_personal_slides(
        _ctx(), _summary(), "Expansion League", 2025, "Beta", 2)
    assert _by_kind(archived, "archetype")["blocks"][0]["n"] == \
        "3-1 · #2 of 4"
    live_open = _live("Beta", 2, None)
    assert _by_kind(live_open, "archetype")["blocks"][0]["n"] == "3-1"
    live_placed = _live("Beta", 2, 5)
    assert _by_kind(live_placed, "archetype")["blocks"][0]["n"] == \
        "3-1 · #5 of 4"


def test_archived_path_is_unchanged():
    slides = H._build_season_personal_slides(
        _ctx(), _summary(), "Expansion League", 2025, "Beta", 2)
    standing = _by_kind(slides, "pstanding")
    assert standing["big"] == "#2"  # runner-up, from the summary
    cover = _by_kind(slides, "cover")
    finish_box = next(b for b in cover["boxes"] if b["label"] == "Finish")
    assert finish_box["num"] == "2nd"


def test_overlay_threads_live_kwargs_to_personal_builder(monkeypatch):
    seen = {}
    real = H._build_season_personal_slides

    def _spy(ctx, summary, league_name, season, team, rid, **kw):
        seen.update(kw)
        return real(ctx, summary, league_name, season, team, rid, **kw)

    monkeypatch.setattr(H, "_build_season_personal_slides", _spy)
    out = H.render_history_wrapped_overlay(
        _ctx(), 2025, scope="personal", team="2",
        live=True, confirmed_finish=5)
    assert out  # a deck renders
    assert seen == {"live": True, "confirmed_finish": 5}


# ── Endpoint: the live path serves only confirmed exits ────────────

# Fixture league playoffs as a 4-team bracket: semifinals (round 1,
# Alpha over Beta, Gamma over Delta), then the p == 1 final.
_SEMI_DECIDED = [
    {"r": 1, "m": 1, "t1": 1, "t2": 2, "w": 1, "l": 2},
    {"r": 1, "m": 2, "t1": 3, "t2": 4, "w": 3, "l": 4},
]
_FINAL_DECIDED = _SEMI_DECIDED + [
    {"r": 2, "m": 3, "t1": 1, "t2": 3, "w": 1, "l": 3, "p": 1}]
_FINAL_POSTED = _SEMI_DECIDED + [
    {"r": 2, "m": 3, "t1": 1, "t2": 3, "p": 1}]


@pytest.fixture
def _endpoint(monkeypatch):
    import app as app_module
    import routes.history_bp as HB

    ctx = _ctx()
    monkeypatch.setattr(app_module, "get_league_ctx_from_cache",
                        lambda *a, **k: ctx)
    # 2025 is NOT an archived season for this league: the archived
    # gate alone would reject every request below.
    monkeypatch.setattr(app_module, "get_available_history_seasons",
                        lambda *a, **k: [2024])
    monkeypatch.setattr(app_module, "get_page_html_from_cache",
                        lambda *a, **k: None)
    monkeypatch.setattr(app_module, "store_page_html",
                        lambda *a, **k: None)
    monkeypatch.setattr(app_module, "build_league_history_map",
                        lambda *a, **k: {})
    monkeypatch.setattr(HB, "resolve_league_id_for_season",
                        lambda **kw: kw["league_id"])
    monkeypatch.setattr(HB, "_wrapped_request_has_premium",
                        lambda *a: True)
    return app_module.app.test_client()


def _get_wrapped(client, **params):
    q = "&".join(f"{k}={v}" for k, v in params.items())
    resp = client.get(
        f"/api/history/sleeper/2025/expansion-test-league/wrapped?{q}")
    assert resp.status_code == 200
    return resp.get_json()["html"]


def test_endpoint_serves_placed_team_with_its_finish(_endpoint,
                                                     monkeypatch):
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket",
        lambda platform, league_id, kind, season:
            list(_FINAL_DECIDED) if kind == "winners" else [])
    html = _get_wrapped(_endpoint, history_season=2025,
                        scope="personal", team=3)
    assert html and "Gamma" in html
    # Runner-up is bracket-confirmed, so the standing slide rides.
    assert "FINAL STANDING" in html


def test_endpoint_serves_eliminated_team_without_a_finish(_endpoint,
                                                          monkeypatch):
    # Beta lost the semifinal; the final is posted but undecided, so
    # Beta is confirmed out yet has NO confirmed place: the deck
    # serves, and no standing is claimed.
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket",
        lambda platform, league_id, kind, season:
            list(_FINAL_POSTED) if kind == "winners" else [])
    html = _get_wrapped(_endpoint, history_season=2025,
                        scope="personal", team=2)
    assert html and "Beta" in html
    assert "FINAL STANDING" not in html


def test_endpoint_refuses_a_team_still_playing(_endpoint, monkeypatch):
    # Only the semifinal is posted and it is undecided: nothing about
    # Beta's exit is confirmed, so no deck.
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket",
        lambda platform, league_id, kind, season:
            [{"r": 1, "m": 1, "t1": 1, "t2": 2}]
            if kind == "winners" else [])
    html = _get_wrapped(_endpoint, history_season=2025,
                        scope="personal", team=2)
    assert html == ""


def test_endpoint_league_scope_current_season_stays_archived(_endpoint):
    # The live path is personal-only: league scope for the current
    # season still hits the archived-seasons gate.
    html = _get_wrapped(_endpoint, history_season=2025, scope="league")
    assert html == ""


# ── Endpoint + dashboard wiring (source level) ──────────────────────

def test_endpoint_live_personal_path_exists_and_is_gated():
    # Scope/team are parsed before the archived-seasons gate, and a
    # current-season personal request takes the live path.
    assert 'live = (history_season == season' in HISTORY_BP_PY
    assert 'and str(scope).lower() == "personal")' in HISTORY_BP_PY
    # The gate is fail-closed and bracket-derived.
    assert "_live_personal_wrapped_gate(" in HISTORY_BP_PY
    assert "confirmed_placement_finish" in HISTORY_BP_PY
    assert "postseason_card_info" in HISTORY_BP_PY
    # Live decks cache briefly under a non-colliding key; the
    # archived key/TTL are untouched.
    assert "wrapped-season-live:" in HISTORY_BP_PY
    assert "cache_ttl = _WRAPPED_TTL_CURRENT" in HISTORY_BP_PY
    assert "cache_ttl = _WRAPPED_TTL_SEASON" in HISTORY_BP_PY
    # The overlay receives the live finish.
    assert "live=live," in HISTORY_BP_PY
    assert "confirmed_finish=live_finish)" in HISTORY_BP_PY


def test_dashboard_eliminated_card_wires_the_launcher():
    # The eliminated branch builds the live personal Wrapped URL and
    # renders the shared launcher as the card's action...
    assert '"&scope=personal"' in DASH_PY
    assert "?history_season={season}" in DASH_PY
    assert "_wrapped_launcher_html as _launcher_nm" in DASH_PY
    assert 'label="View Your Recap"' in DASH_PY
    # ...with the roster id URL-encoded as the team param.
    assert "&team={_quote_nm(str(viewer_roster_id), safe='')}" in DASH_PY
    # The launcher renders as a text link inside the ready row, star
    # hidden, no pill radius anywhere.
    assert ".os-matchup-next .wrapped-launch" in DASH_CSS
    assert ".os-matchup-next .wrapped-launch i" in DASH_CSS
    assert "border-radius: 999px" not in DASH_CSS
    # The fallback (probe failed) keeps the post-#4040/#4048 anchor +
    # in-place panel behavior.
    assert 'href="#dash-sec-season-review"' in DASH_PY
    assert 'id="dash-recap-panel" hidden' in DASH_PY
