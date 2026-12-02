"""Rankings league conversion block (2026-12-02): a signed-out-only
panel inside the dynasty and ROS boards, between rank 5 and rank 6.

The block is a full-width table row (colspan first cell, so the generic
sorter pins it like a divider). The route passes a Google sign-in href
with ``next`` set to the page itself; signed-in readers get no href and
no block. Dismissal is session-scoped with an Undo row.
"""
import os

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_HREF = "/auth/google?intent=login&next=%2Frankings%2Fdynasty"
# As rendered into the attribute (the builder HTML-escapes the href).
_HREF_ESCAPED = _HREF.replace("&", "&amp;")

_HEADLINE = "These rankings, through your league"
_SUPPORT = ("Link your league and this board becomes yours: your players "
            "highlighted, values set to your scoring, your trade targets "
            "flagged.")
_NOTE = ("Free. Sign in with Google, pick your league, land right back "
         "here.")


def _value_table(n=8):
    return [
        {"id": f"p{i}", "name": f"Player {i}", "team": "DET",
         "position": "RB", "value": 100.0 - i, "sf_value": 110.0 - i,
         "age": 24}
        for i in range(1, n + 1)
    ]


def _ros_payload(n=8):
    players = {}
    table = []
    for i in range(1, n + 1):
        pid = f"rb{i}"
        players[pid] = {"ros_ppg": 30.0 - i, "ros_total": 200.0 - i,
                        "ros_games": 7, "ros_sched_rank": 3,
                        "ros_pos_rank": i}
        table.append({"id": pid, "name": f"Back {i}", "team": "DET",
                      "position": "RB"})
    return ({"players": players,
             "window": {"start_week": 14, "end_week": 17},
             "updated": "December 2, 2026"}, table)


def _assert_block(body, fifth, sixth, colspan):
    assert '<tr class="rnk-cta-row">' in body
    assert f'<td class="rnk-cta-cell" colspan="{colspan}">' in body
    assert _HEADLINE in body
    assert _SUPPORT in body
    assert _NOTE in body
    assert f'href="{_HREF_ESCAPED}"' in body
    assert ">Link your league</a>" in body
    # Dismiss + Undo affordances ship with the block.
    assert 'class="rnk-cta-dismiss"' in body
    assert '<tr class="rnk-cta-undo-row" hidden>' in body
    assert 'class="rnk-cta-undo-btn">Undo</button>' in body
    assert "br_rnk_cta_dismissed" in body  # session-scoped dismiss script
    # Placement: after the rank-5 row, before the rank-6 row.
    assert body.index(fifth) < body.index("rnk-cta-row") < body.index(sixth)
    # No em dashes anywhere in the block copy (site rule).
    block = body[body.index("rnk-cta-row"):body.index("rnk-cta-undo-row")]
    assert "\u2014" not in block


# ── Builder level ────────────────────────────────────────────────────────

def test_dynasty_hub_block_between_rows_5_and_6():
    from dashboard_services.pages.dynasty_pages import build_rankings_hub_body

    body = build_rankings_hub_body(
        _value_table(), as_of_date="December 2, 2026",
        cta_signin_href=_HREF)
    _assert_block(body, "Player 5", "Player 6", 6)


def test_dynasty_hub_no_block_without_href():
    from dashboard_services.pages.dynasty_pages import build_rankings_hub_body

    body = build_rankings_hub_body(
        _value_table(), as_of_date="December 2, 2026")
    assert "rnk-cta" not in body


def test_dynasty_hub_no_block_when_board_too_short():
    from dashboard_services.pages.dynasty_pages import build_rankings_hub_body

    body = build_rankings_hub_body(
        _value_table(5), as_of_date="December 2, 2026",
        cta_signin_href=_HREF)
    assert "rnk-cta-row" not in body


def test_ros_block_between_rows_5_and_6():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _ros_payload()
    body = build_ros_rankings_body(
        payload, table, position="RB", cta_signin_href=_HREF)
    _assert_block(body, "Back 5", "Back 6", 4)


def test_ros_no_block_without_href():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _ros_payload()
    body = build_ros_rankings_body(payload, table, position="RB")
    assert "rnk-cta" not in body


# ── CSS pins ─────────────────────────────────────────────────────────────

def test_cta_css_in_both_sheets():
    for name in ("dashboard.css", "seo_lite.css"):
        css = open(os.path.join(_ROOT, "static", name),
                   encoding="utf-8").read()
        assert ".rnk-cta-panel" in css
        assert "background: #122d4b" in css
        assert "border-top: 3px solid var(--info)" in css  # sky #38bdf8
        assert ".rnk-cta-btn" in css
        assert "border-radius: 99px" in css
        assert "border-radius: 999px" not in css


# ── Route level: guests see it, signed-in readers never do ───────────────

def _stub_dynasty_route(monkeypatch):
    import app as app_mod
    monkeypatch.setattr(
        app_mod, "get_model_value_table_cached", lambda: _value_table())


def _stub_ros_route(monkeypatch):
    import app as app_mod
    payload, table = _ros_payload()
    monkeypatch.setattr(
        "utils.ros_rankings.load_ros_map", lambda season=None: payload)
    monkeypatch.setattr(
        app_mod, "get_model_value_table_cached", lambda: table)
    monkeypatch.setattr(app_mod, "get_nfl_state", lambda: {"season": 2026})


@pytest.mark.parametrize("path,stub", [
    ("/rankings/dynasty", _stub_dynasty_route),
    ("/rankings/rest-of-season-rb", _stub_ros_route),
])
def test_guest_rankings_page_shows_block(offline_client, monkeypatch,
                                         path, stub):
    stub(monkeypatch)
    r = offline_client.get(path)
    assert r.status_code == 200
    page = r.get_data(as_text=True)
    assert "rnk-cta-row" in page
    assert _HEADLINE in page
    # The button returns to this same page after Google sign-in.
    from urllib.parse import quote
    expected = ("/auth/google?intent=login&next="
                + quote(path, safe="")).replace("&", "&amp;")
    assert f'href="{expected}"' in page


@pytest.mark.parametrize("path,stub", [
    ("/rankings/dynasty", _stub_dynasty_route),
    ("/rankings/rest-of-season-rb", _stub_ros_route),
])
def test_signed_in_rankings_page_hides_block(offline_client, monkeypatch,
                                             path, stub):
    stub(monkeypatch)
    with offline_client.session_transaction() as sess:
        sess["viewer_username"] = "tester"
        sess["viewer_user_id"] = "u1"
    r = offline_client.get(path)
    assert r.status_code == 200
    page = r.get_data(as_text=True)
    assert "rnk-cta-row" not in page
    assert _HEADLINE not in page
