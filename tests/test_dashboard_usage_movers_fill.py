"""Usage movers (Risers & Fallers) card: generic-body fill restore.

#3934's generic (per-league cached) dashboard body builds from a
viewer-stripped ctx, and _render_usage_movers returns "" without a
viewer -- the card is the viewer's own roster only. Every other
viewer-specific section displaced by the generic body got a lazy
mount filled from /api/dashboard-section (matchup, actions, awards,
gm, review, and hero in #3948); Usage movers never did, so the card
silently vanished for every signed-in user while its isolated render
tests stayed green.

The fix follows the hero pattern: the generic body carries an
invisible risers mount (with the card's dash-sec-risers anchor, like
the matchup/awards mounts carry theirs, so the "Risers" jump chip
keeps its target), the section API renders the card per request from
the ctx's viewer stamp via dashboard_usage_movers_section_html, and
the client fill list includes 'risers'. The inline render on the
non-generic path (league_pro=1) is unchanged.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

ROOT = Path(__file__).resolve().parents[1]
DASH_SRC = (ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(encoding="utf-8")
APP_SRC = (ROOT / "app.py").read_text(encoding="utf-8")

# Patch the trends lookup on the module object itself (see
# test_usage_movers_render.py: dotted-string targets can fail to
# resolve against the namespace package in a full-suite run).
import data_building.weekly_metrics as _weekly_metrics  # noqa: E402


def _trends():
    return {
        "101": {"stat": "targets", "season_avg": 4.2, "recent_avg": 7.8,
                "delta": 3.6, "weeks_played": 6},
        "102": {"stat": "touches", "season_avg": 12.0, "recent_avg": 13.2,
                "delta": 1.2, "weeks_played": 6},
    }


def _ctx(viewer):
    return {
        "league_id": "123", "current_season": 2026, "platform": "sleeper",
        "rosters": [{"roster_id": 1, "players": ["101", "102"]}],
        "players_index": {
            "101": {"full_name": "Target Riser", "pos": "WR", "team": "CIN"},
            "102": {"full_name": "Below Threshold", "pos": "RB", "team": "DAL"},
        },
        "viewer": viewer,
    }


@pytest.fixture()
def trends(monkeypatch):
    monkeypatch.setattr(
        _weekly_metrics, "get_usage_trends", lambda season: _trends())


# ── The section renderer ─────────────────────────────────────────────

def test_risers_section_renders_viewers_card_with_anchor(trends):
    from dashboard_services.pages.dashboard_page import (
        dashboard_usage_movers_section_html,
    )
    out = dashboard_usage_movers_section_html(
        _ctx({"viewer_roster_id": 1}))
    assert "Usage movers" in out
    assert "Target Riser" in out
    assert "Below Threshold" not in out
    # The anchor the "Risers" jump chip targets rides on the card,
    # stamped exactly as the inline path stamps it.
    assert '<section id="dash-sec-risers" class="os-card usage-movers-card">' in out


def test_risers_section_empty_without_resolved_viewer(trends):
    from dashboard_services.pages.dashboard_page import (
        dashboard_usage_movers_section_html,
    )
    # Guest / unresolved viewer: no card, the client removes the mount.
    assert dashboard_usage_movers_section_html(_ctx({})) == ""
    assert dashboard_usage_movers_section_html(
        _ctx({"viewer_team_name": "Alpha"})) == ""
    # A viewer whose roster is not in this league gets nothing either.
    assert dashboard_usage_movers_section_html(
        _ctx({"viewer_roster_id": 99})) == ""


# ── The generic body + endpoint wiring (the pins #3934 lacked) ──────

def test_generic_body_carries_risers_mount():
    # The mount exists, carries the section key and the anchor id.
    assert "_DASH_RISERS_MOUNT_HTML" in DASH_SRC
    assert 'data-dash-section="risers" id="dash-sec-risers"' in DASH_SRC
    # Generic builds swap the (always-empty) inline render for it.
    assert "usage_movers_html = _DASH_RISERS_MOUNT_HTML" in DASH_SRC
    # The non-generic inline render is untouched.
    assert "usage_movers_html = _render_usage_movers(ctx, viewer_roster_id)" in DASH_SRC


def test_fill_list_includes_risers():
    from dashboard_services.pages.dashboard_page import (
        _dash_generic_fill_script,
    )
    script = _dash_generic_fill_script("sleeper", 2026, "123")
    assert "'risers'" in script


def test_endpoint_knows_risers_section():
    start = APP_SRC.index("def api_dashboard_section")
    end = APP_SRC.index("@app.route", start + 10)
    src = APP_SRC[start:end]
    assert '"risers"' in src
    assert "dashboard_usage_movers_section_html" in src


# ── The endpoint serves the requesting viewer's card ────────────────

def test_endpoint_serves_risers_per_viewer(monkeypatch, trends):
    import app as appmod

    monkeypatch.setattr(
        appmod, "get_league_ctx_from_cache",
        lambda *a, **kw: _ctx({"viewer_roster_id": 1}))
    with appmod.app.test_request_context(
            "/api/dashboard-section?section=risers&platform=sleeper"
            "&league_id=123&season=2026"):
        payload = appmod.api_dashboard_section().get_json()
    assert payload["ready"] is True
    assert "Target Riser" in payload["html"]
    assert 'id="dash-sec-risers"' in payload["html"]

    # A guest request against the same league ctx answers ready with
    # no card -- never another viewer's movers.
    monkeypatch.setattr(
        appmod, "get_league_ctx_from_cache",
        lambda *a, **kw: _ctx({}))
    with appmod.app.test_request_context(
            "/api/dashboard-section?section=risers&platform=sleeper"
            "&league_id=123&season=2026"):
        payload = appmod.api_dashboard_section().get_json()
    assert payload["ready"] is True
    assert payload["html"] == ""
