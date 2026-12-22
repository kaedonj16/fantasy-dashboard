"""Guest lite-nav coverage for the rankings families (2026-12-22).

lite_nav.js swaps a guest page in place only when the fetched
#page-root passes its script gate: every <script> in the root must be
JSON-LD (data, never executed) or an inline script marked
``data-br-rerun`` (a self-contained re-runnable IIFE the swapper
re-executes after the swap). Anything else silently falls back to a
full load.

The dynasty / rest-of-season boards carried the league CTA's plain
inline script in the root, so guest swaps between the position pages
(the primary lite flow) never fired. The CTA script (and the trade
value chart's search script) now carry data-br-rerun. These tests pin
the contract on the *rendered guest pages*: extract #page-root, apply
the same gate predicate lite_nav.js applies, and require zero
blockers -- plus proof the CTA block itself is present, so the gate is
passing because the script is marked, not because it vanished.
"""
from __future__ import annotations

import os
import re

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SCRIPT_TAG_RE = re.compile(r"<script\b([^>]*)>", re.I)


def _page_root(html: str) -> str:
    start = html.find('id="page-root"')
    assert start != -1, "no #page-root in response"
    open_end = html.find(">", start)
    end = html.find("</main>", open_end)
    assert end != -1, "no closing </main> for #page-root"
    return html[open_end:end]


def _blocking_scripts(root_html: str) -> list[str]:
    """Mirror lite_nav.js's gate: a script blocks the swap unless it is
    JSON-LD or an inline (src-less) script marked data-br-rerun."""
    blockers = []
    for m in _SCRIPT_TAG_RE.finditer(root_html):
        attrs = m.group(1)
        type_m = re.search(r'type\s*=\s*"([^"]*)"', attrs, re.I)
        stype = (type_m.group(1) if type_m else "").lower()
        if stype == "application/ld+json":
            continue
        if "data-br-rerun" in attrs and not re.search(r"\bsrc\s*=", attrs, re.I):
            continue
        blockers.append(m.group(0))
    return blockers


def _value_table():
    table = []
    for pos in ("QB", "RB", "WR", "TE"):
        for i in range(1, 9):
            table.append({
                "id": f"{pos.lower()}{i}", "name": f"{pos} Player {i}",
                "team": "DET", "position": pos,
                "value": 100.0 - i, "sf_value": 110.0 - i, "age": 24,
            })
    return table


def _stub_dynasty_route(monkeypatch):
    import app as app_mod
    monkeypatch.setattr(
        app_mod, "get_model_value_table_cached", lambda: _value_table())


def _stub_ros_route(monkeypatch):
    import app as app_mod
    players = {}
    table = []
    for i in range(1, 9):
        pid = f"rb{i}"
        players[pid] = {"ros_ppg": 30.0 - i, "ros_total": 200.0 - i,
                        "ros_games": 7, "ros_sched_rank": 3,
                        "ros_pos_rank": i}
        table.append({"id": pid, "name": f"Back {i}", "team": "DET",
                      "position": "RB"})
    payload = {"players": players,
               "window": {"start_week": 14, "end_week": 17},
               "updated": "December 22, 2026"}
    monkeypatch.setattr(
        "utils.ros_rankings.load_ros_map", lambda season=None: payload)
    monkeypatch.setattr(
        app_mod, "get_model_value_table_cached", lambda: table)
    monkeypatch.setattr(app_mod, "get_nfl_state", lambda: {"season": 2026})


# ── Rendered guest pages pass the lite gate ─────────────────────────────

@pytest.mark.parametrize("path", [
    "/rankings/dynasty", "/rankings/dynasty-qb",
])
def test_guest_dynasty_pages_pass_lite_gate(offline_client, monkeypatch, path):
    import app as app_mod
    if not getattr(app_mod, "_FEATURES_JS_FILE", None):
        pytest.skip("app-features.js bundle not built in this environment")
    _stub_dynasty_route(monkeypatch)

    r = offline_client.get(path)
    assert r.status_code == 200, f"{path} -> {r.status_code}"
    page = r.get_data(as_text=True)
    assert '<meta name="br-shell" content="lite">' in page
    root = _page_root(page)
    # The guest-only league CTA block (and its script) really is in the
    # root -- the gate passes because the script is marked, not absent.
    assert "rnk-cta-row" in root
    assert "data-br-rerun" in root
    assert _blocking_scripts(root) == []


def test_guest_ros_page_passes_lite_gate(offline_client, monkeypatch):
    import app as app_mod
    if not getattr(app_mod, "_FEATURES_JS_FILE", None):
        pytest.skip("app-features.js bundle not built in this environment")
    _stub_ros_route(monkeypatch)

    r = offline_client.get("/rankings/rest-of-season-rb")
    assert r.status_code == 200
    page = r.get_data(as_text=True)
    assert '<meta name="br-shell" content="lite">' in page
    root = _page_root(page)
    assert "rnk-cta-row" in root
    assert "data-br-rerun" in root
    assert _blocking_scripts(root) == []


# ── Trade value chart body: the search script is marked ─────────────────

def test_value_chart_body_scripts_pass_lite_gate():
    from dashboard_services.pages.dynasty_pages import (
        build_dynasty_value_chart_body,
    )

    body = build_dynasty_value_chart_body(_value_table())
    assert 'id="dvtSearch"' in body
    assert "data-br-rerun" in body
    assert _blocking_scripts(body) == []


# ── lite_nav.js: marked scripts re-run, everything else still blocks ────

def test_lite_nav_rerun_mechanism_and_gate():
    src = open(os.path.join(_ROOT, "static", "lite_nav.js"),
               encoding="utf-8").read()
    # The gate admits marked inline scripts and re-creates them post-swap.
    assert "data-br-rerun" in src
    assert "rerunMarkedScripts" in src
    assert "replaceChild" in src
    # The conservative fallback is unchanged for everything else.
    assert "throw new Error('page-root script')" in src
    assert "application/ld+json" in src
    assert "location.href = url" in src  # full-load fallback


def test_rankings_builders_mark_their_scripts():
    src = open(os.path.join(
        _ROOT, "dashboard_services", "pages", "dynasty_pages.py"),
        encoding="utf-8").read()
    # The two scripts this batch covers (rankings CTA + chart search)
    # are marked. (The module's third inline script, the top-movers
    # swapper, is a different surface and out of scope here.)
    assert src.count("<script data-br-rerun>") == 2
    cta = src[src.index("_RANKINGS_CTA_SCRIPT"):src.index("def _rankings_league_cta_rows")]
    assert "<script data-br-rerun>" in cta
    assert "br_rnk_cta_dismissed" in cta
