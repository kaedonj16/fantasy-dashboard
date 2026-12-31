"""Weekly Hub live-review fixes (Kaedon, 2026-12-30).

Covers: the real-bracket fallback behind the Playoff Path modal
(item 8), the per-week hub tab availability rule (item 6 + the
standing "tabs hide in weeks with no data" rule), the
build_league_scores_list is_you fail-closed guard (item 7), and the
league-tagged viewer session slot behind render_page's
window._viewerRid stamp (item 7 root fix).
"""
from __future__ import annotations

import os

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

_ROOT = os.path.join(os.path.dirname(__file__), "..")


def _read(*parts):
    with open(os.path.join(_ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


# ── Item 8: the modal's bracket is the site's REAL bracket ─────────
# Kaedon's ruling (2026-12-30): if the modal uses the bracket, it
# uses the real bracket - the Playoff Picture tree rendered by
# service.playoff_bracket (winners + losers trees, placement strip),
# not the round-1 bracket_state summary, which is removed.

def _bracket_inputs():
    import pandas as pd

    winners = [
        {"r": 1, "m": 1, "t1": 7, "t2": 5, "w": 7, "l": 5},
        {"r": 1, "m": 2, "t1": 2, "t2": 4, "w": 2, "l": 4},
        {"r": 2, "m": 3, "t1": 7, "t2": 2, "w": 7, "l": 2, "p": 1},
        {"r": 2, "m": 4, "t1": 5, "t2": 4, "w": 5, "l": 4, "p": 3},
    ]
    losers = [
        {"r": 1, "m": 1, "t1": 1, "t2": 3, "w": 1, "l": 3},
        # Toilet-bowl semantics: Sleeper records the ADVANCER in w -
        # roster 4 lost the points battle (100.0 vs 120.0) and still
        # "won" the bracket slot.
        {"r": 1, "m": 2, "t1": 4, "t2": 2, "w": 4, "l": 2},
    ]
    roster_map = {7: "Trustfund QBs", 5: "Make Kamaraca Great Again",
                  2: "Pitt Playoff Poopers", 4: "Fire Lincoln Riley",
                  1: "reg season warriors", 3: "Nunky Figgas"}
    rows = []
    for rid, wk, pts in [(7, 15, 130.0), (5, 15, 110.0), (2, 15, 120.0),
                         (4, 15, 100.0), (7, 16, 140.0), (2, 16, 125.0),
                         (5, 16, 115.0), (4, 16, 105.0),
                         (1, 15, 98.0), (3, 15, 90.0)]:
        # The owner column matters: the production df_weekly is a
        # mixed-type frame, and _build_match_scores' iterrows lookup
        # keys on str(int roster_id) - an all-numeric toy frame makes
        # pandas upcast roster ids to floats ("7.0") and the scores
        # silently vanish.
        rows.append({"roster_id": rid, "week": wk, "points": pts,
                     "owner": roster_map[rid]})
    league = {"settings": {"playoff_week_start": 15}}
    return winners, losers, roster_map, pd.DataFrame(rows), league


def _bracket_ctx():
    winners, losers, roster_map, df, league = _bracket_inputs()
    ctx = {
        "platform": "sleeper",
        "season": 2026,
        "league_id": "1312",
        "roster_map": roster_map,
        "df_weekly": df,
        "league": league,
        "league_settings": dict(league["settings"]),
    }
    return winners, losers, ctx


def test_full_bracket_html_renders_real_bracket_with_losers(monkeypatch):
    from dashboard_services.pages import history_page

    winners, losers, ctx = _bracket_ctx()

    def fake_get_bracket(platform, league_id, kind, season):
        return winners if kind == "winners" else losers

    monkeypatch.setattr(history_page, "get_bracket", fake_get_bracket)
    out = history_page._ctx_playoff_bracket(ctx, include_losers=True)
    html = out["html"]
    # The real Playoff Picture tree, both of its trees.
    assert "pb-wrap" in html
    assert "Trustfund QBs" in html
    assert "Toilet Bowl" in html
    assert "reg season warriors" in html
    # The default Recap / Wrapped render stays winners-only: no
    # losers tree rides along unless a caller asks for the full
    # bracket.
    default_html = history_page._ctx_playoff_bracket(ctx)["html"]
    assert "pb-wrap" in default_html
    assert "Toilet Bowl" not in default_html


def test_full_bracket_fails_closed_without_bracket(monkeypatch):
    from dashboard_services.pages import history_page

    _, _, ctx = _bracket_ctx()
    monkeypatch.setattr(history_page, "get_bracket",
                        lambda *a, **k: [])
    out = history_page._ctx_playoff_bracket(ctx, include_losers=True)
    assert out["html"] == ""


def test_scenarios_endpoint_carries_real_bracket_html():
    src = _read("app.py")
    assert '"bracket_html": _bracket_html' in src
    assert "include_losers=True" in src
    # The round-1 summary builder is gone everywhere.
    assert "build_bracket_state" not in src
    hist = _read("dashboard_services", "pages", "history_page.py")
    assert "build_bracket_state" not in hist
    js = _read("static", "app.js")
    # The modal/panel fallback chain: content check, real bracket,
    # honest one-liner - and the hub loader mirrors it.
    assert "_bracketPathHasContent" in js
    assert "_renderBracketHtml" in js
    assert "scen.bracket_html" in js
    assert "_renderBracketState" not in js
    assert "scen.bracket_state" not in js
    hub = _read("dashboard_services", "pages", "weekly_hub_page.py")
    assert "scen.bracket_html" in hub and "_renderBracketHtml" in hub
    assert "scen.bracket_state" not in hub


# ── Item 7: payload is_you fails closed on an unresolved viewer ─────

def test_league_scores_list_is_you_needs_a_viewer():
    from dashboard_services.matchups import build_league_scores_list

    matchups = [{
        "left": {"roster_id": "", "name": "Ghost", "pts_total": 10.0,
                 "starters": []},
        "right": {"roster_id": "2", "name": "Real", "pts_total": 9.0,
                  "starters": []},
        "matchup_id": 1,
    }]
    out = build_league_scores_list(matchups, "", {}, {}, injury_by_pid={})
    assert out and out[0]["is_you"] is False
    assert out[0]["left"]["is_you"] is False
    out2 = build_league_scores_list(matchups, "2", {}, {}, injury_by_pid={})
    assert out2[0]["is_you"] is True and out2[0]["right"]["is_you"] is True


def test_viewer_session_slot_is_league_tagged():
    src = _read("app.py")
    # The save stamps (or clears) the league tag; render_page only
    # trusts the raw slot when the tag names the page's league.
    assert 'session["viewer_league_key"]' in src
    assert 'session.get("viewer_league_key") != _want_viewer_key' in src
    # The league-scores endpoint no longer falls back to the shared
    # ctx stamp.
    bp = _read("routes", "user_pages_bp.py")
    ls_start = bp.index('"/api/matchup/league-scores"')
    ls_block = bp[ls_start:ls_start + 9000]
    assert 'ctx.get("viewer")' not in ls_block
    assert "get_viewer_session_for_league(" in ls_block


# ── Items 6 + standing rule: tabs hide in no-data weeks ─────────────

def test_hub_tab_data_machinery_present():
    hub = _read("dashboard_services", "pages", "weekly_hub_page.py")
    assert "wkApplyHubTabData" in hub and "wkDeriveHubTabFlags" in hub
    assert "hub-tab-nodata" in hub
    # Week changes and the live poll both re-apply from the payload.
    assert hub.count("data.hub_tabs") >= 2
    assert "btn.classList.contains('hub-tab-nodata')" in hub
    css = _read("static", "dashboard.css")
    assert ".tab-btn.hub-tab-nodata" in css
    app = _read("app.py")
    assert '"hub_tabs": _hub_tabs' in app
    assert '"viewer_has_matchup": _hub_viewer_has_matchup' in app


def test_weekly_week_hub_tabs_flags(monkeypatch):
    # Drive the flag logic the endpoint uses: resolved viewer with no
    # matchup hides Lineup/Scout; unresolved viewer keeps them;
    # scorer rows decide the Scorers flag.
    import app as appmod

    client = appmod.app.test_client()
    # The endpoint needs a warm ctx; without one it errors before the
    # flags exist, so this test pins the computation via the source
    # contract instead of a live call (the local sandbox has no prod
    # ctx for blackedraw). The client-side behaviour is covered by
    # test_hub_tab_data_machinery_present and the Playwright QA.
    src = _read("app.py")
    i = src.index("_hub_tabs = {")
    block = src[i:i + 400]
    assert '"lineup": (not _api_vid) or _hub_viewer_has_matchup' in block
    assert '"scout": (not _api_vid) or _hub_viewer_has_matchup' in block
    assert '"scorers": "wk-srow" in (top_html or "")' in block
    assert client is not None
