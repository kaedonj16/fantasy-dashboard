"""Regression coverage for player headshots shared by search and the modal."""

import re
from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_league_player_payload_includes_modal_headshot():
    source = (ROOT / "app.py").read_text(encoding="utf-8")

    assert 'player["espnHeadshot"] = player_data.get("espnHeadshot") or ""' in source


def test_nav_search_uses_canonical_espn_headshot():
    source = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    nav_search = source.split("// ── Nav-wide player search", 1)[1]
    # Bound to this section only (next top-level `// ──` marker): later
    # sections such as ScoreZone Moments legitimately use other thumbnails.
    nav_search = nav_search.split("\n// ──", 1)[0]

    assert "headshot: String(p.espnHeadshot || '')" in nav_search
    assert "_hiResHeadshot(p.headshot, 110)" in nav_search
    assert "sleepercdn.com/content/nfl/players/thumb" not in nav_search


def _rule(css: str, selector: str) -> str:
    match = re.search(re.escape(selector) + r" \{(.*?)\}", css, re.S)
    assert match, f"missing CSS rule for {selector}"
    return match.group(1)


def test_modal_and_search_headshots_share_treatment():
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")

    modal = _rule(css, ".player-modal-headshot")
    # Square bottom corners: only the top corners keep the radius, so the
    # headshot sits flush on the tab bar below it.
    assert "border-radius: var(--radius) var(--radius) 0 0;" in modal
    assert "border-radius: var(--radius);" not in modal
    assert "object-fit: cover;" in modal
    assert "object-position: top;" in modal

    search = _rule(css, ".nav-search-avatar")
    # The search dropdown (Recent + results) renders headshots the way the
    # modal does, scaled to the row: rectangular cover crop anchored to
    # the top, square bottom corners, no circular crop, no fill behind
    # the cutout.
    assert "border-radius: var(--radius-sm) var(--radius-sm) 0 0;" in search
    assert "border-radius: 50%" not in search
    assert "object-fit: cover;" in search
    assert "object-position: top;" in search
    assert "background: transparent;" in search
    assert "background: var(--grid);" not in search
