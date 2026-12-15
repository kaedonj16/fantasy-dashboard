"""Guest ROS rankings polish (2026-11-20): explainer dropdown, table
panel CSS, and the lite-shell no-reload swapper.

The ROS explainer renders as a collapsed native <details> (prose kept in
the HTML for SEO, no "optional read" label), the shared .rnk-* table is
one unified panel with a sticky header and theme-aware hover, and
logged-out lite shells carry the lite_nav.js swapper plus the br-shell
marker it checks on both ends of a soft navigation.
"""
import os

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fake_ros_payload():
    players = {
        "rb1": {"ros_ppg": 20.0, "ros_total": 140.0, "ros_games": 7,
                "ros_sched_rank": 4, "ros_pos_rank": 1},
        "rb2": {"ros_ppg": 18.0, "ros_total": 108.0, "ros_games": 6,
                "ros_sched_rank": 9, "ros_pos_rank": 2},
    }
    table = [
        {"id": "rb1", "name": "Back One", "team": "DET", "position": "RB"},
        {"id": "rb2", "name": "Back Two", "team": "MIA", "position": "RB"},
    ]
    return ({"players": players, "window": {"start_week": 11, "end_week": 17},
             "updated": "November 20, 2026"}, table)


# ── Explainer dropdown ───────────────────────────────────────────────────

@pytest.mark.parametrize("pos", [None, "QB", "RB", "WR", "TE"])
def test_ros_explainer_is_collapsed_details(pos):
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _fake_ros_payload()
    body = build_ros_rankings_body(payload, table, position=pos)
    # Native details, collapsed by default (no open attribute), heading
    # inside the summary, prose still present in the HTML.
    assert '<details class="rnk-analysis rnk-analysis-details">' in body
    assert '<details class="rnk-analysis rnk-analysis-details" open' not in body
    assert '<summary class="rnk-analysis-summary">' in body
    assert 'class="rnk-analysis-title"' in body
    assert 'class="rnk-analysis-chevron"' in body
    assert '<div class="rnk-analysis-body">' in body
    assert "optional read" not in body.lower()
    # The old always-open section markup is gone from ROS pages.
    assert '<section class="rnk-analysis">' not in body


def test_ros_explainer_keeps_prose_for_seo():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _fake_ros_payload()
    body = build_ros_rankings_body(payload, table, position="RB")
    assert "ROS RB rankings" in body
    assert "volume bet" in body  # RB prose, inside the closed details


def test_ros_table_primary_and_sched_markup():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _fake_ros_payload()
    body = build_ros_rankings_body(payload, table, position="RB")
    # Plain ranked list (Kaedon, 2026-11-22): no ROS Pts and no ROS
    # PPG column or cell anywhere; Sched is a pill; Exp. Games / Sched
    # carry the phone-drop column classes.
    assert "ROS Pts" not in body and "ROS PPG" not in body
    assert "140.0" not in body and "20.0" not in body
    assert '<span class="rnk-sched-pill">#4</span>' in body
    assert '<th class="rnk-val rnk-col-games">Exp. Games</th>' in body
    assert '<th class="rnk-age rnk-col-sched">Sched</th>' in body


# ── CSS pins ─────────────────────────────────────────────────────────────

def _rnk_css_block():
    css = open(os.path.join(_ROOT, "static", "dashboard.css"),
               encoding="utf-8").read()
    start = css.index("/* ── Rankings Hub")
    end = css.index("/* ── Share Card Modal")
    return css[start:end]


def test_rnk_css_panel_and_theme_fixes():
    block = _rnk_css_block()
    # The verified defects are gone from the rankings block.
    assert "rgba(30, 58, 95" not in block   # heavy hardcoded row lines
    assert "#38bdf8" not in block          # hardcoded sky-blue active nav
    # Unified panel + sticky header + scroll region behaviour.
    assert ".rnk-table-wrap" in block
    assert "overscroll-behavior: contain" in block
    assert "scrollbar-width: thin" in block
    assert ".rnk-table thead th" in block
    assert "position: sticky" in block
    # Theme-aware hover and hairline rows.
    assert ".rnk-table tr:hover td" in block
    assert "background: var(--row)" in block
    assert "border-bottom: 1px solid var(--border)" in block
    # Segmented nav on accent tokens, primary value, sched pill, phone drop.
    assert ".rnk-nav-btn-active" in block
    assert "background: var(--accent)" in block
    assert ".rnk-val-primary" in block
    assert ".rnk-sched-pill" in block
    assert ".rnk-col-games" in block and ".rnk-col-sched" in block
    assert "display: none" in block
    # Details dropdown chrome.
    assert ".rnk-analysis-summary" in block
    assert ".rnk-analysis-chevron" in block
    assert "prefers-reduced-motion" in block


# ── Compact header + ROS wording ─────────────────────────────────────────

def test_ros_header_is_compact_ros_wording():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _fake_ros_payload()
    body = build_ros_rankings_body(payload, table)
    # H1 uses the ROS form; the subtitle is one short meta line, not a
    # paragraph; the explainer heading follows the same wording.
    assert '<h1 class="rnk-title">ROS Fantasy Football Rankings' in body
    assert "Weeks 11 to 17 · Full PPR · Updated November 20, 2026" in body
    assert "How ROS rankings work" in body
    assert "Rest of Season Fantasy Football Rankings" not in body
    assert "How rest-of-season rankings work" not in body

    body_rb = build_ros_rankings_body(payload, table, position="RB")
    assert '<h1 class="rnk-title">ROS RB Rankings' in body_rb
    assert "Rest of Season RB Rankings" not in body_rb


def test_dynasty_hub_header_subtitle_is_one_meta_line():
    from dashboard_services.pages.dynasty_pages import build_rankings_hub_body

    table = [{"id": "p1", "name": "Player One", "team": "DET",
              "position": "RB", "value": 50.0, "sf_value": 60.0, "age": 24}]
    body = build_rankings_hub_body(table, as_of_date="November 20, 2026")
    assert '<h1 class="rnk-title">Dynasty Fantasy Football Rankings' in body
    assert ('<p class="rnk-subtitle">Ranked in Superflex order. '
            'Last updated November 20, 2026</p>') in body


# ── First-paint lite CSS + phone page scroll ─────────────────────────────

def _lite_css():
    return open(os.path.join(_ROOT, "static", "seo_lite.css"),
                encoding="utf-8").read()


def _lite_rnk_block():
    css = _lite_css()
    start = css.index("/* ── Rankings Hub (first paint)")
    return css[start:]


def test_lite_css_carries_rankings_block_with_dashboard_values():
    lite = _lite_rnk_block()
    dash = _rnk_css_block()
    # The board's core rules arrive in first paint, with the same core
    # values the full sheet carries (no unstyled flash on guest pages).
    for needle in (".rnk-table-wrap", ".rnk-table thead th",
                   ".rnk-nav-btn-active", ".rnk-sched-pill",
                   ".rnk-analysis-summary", ".rnk-pos-badge"):
        assert needle in lite
        assert needle in dash
    assert "background: var(--card)" in lite       # panel + sticky header
    assert "border-bottom: 1px solid var(--border)" in lite  # hairline rows
    assert "background: var(--row)" in lite        # theme-aware hover
    assert "background: var(--accent)" in lite     # active nav segment


def test_rankings_title_size_is_compact_in_both_sheets():
    # Understated page title (not the old 34px hero) in the full sheet
    # AND the first-paint lite sheet, since the header is above the fold.
    assert "font-size: 22px" in _rnk_css_block()
    assert "font-size: 22px" in _lite_rnk_block()
    assert "clamp(24px, 4.2vw, 34px)" not in _lite_rnk_block()


def test_phone_rankings_table_flows_with_page_scroll():
    # At <=640px the wrap is not an inner scroll box in either sheet:
    # no fixed height, no overflow trap; the header sticks to the
    # viewport below the lite top nav. Desktop keeps the panel scroller.
    for block in (_rnk_css_block(), _lite_rnk_block()):
        phone = block[block.index("@media (max-width: 640px)"):]
        assert "max-height: none" in phone
        assert "overflow: visible" in phone
        assert "overscroll-behavior: auto" in phone
        assert "top: 60px" in phone  # thead offset under the sticky nav
        assert "75vh" not in block
        base = block[:block.index("@media (max-width: 640px)")]
        assert "max-height: 80vh" in base  # desktop panel unchanged


def test_phone_rankings_name_cell_is_unpinned():
    # Regression (2026-12-09): on iOS the player name vanished from the
    # guest rankings table after first paint. The name cell is both
    # display:flex and pinned by the site-wide sticky-column block
    # (position:sticky; left:0), and WebKit drops the flexible name
    # link when the pinned cell repaints on scroll, leaving the badge /
    # team / role spilling past the cell's right border. At phone
    # widths the table is not a horizontal scroller, so the phone
    # block un-pins the cell in both sheets (the lite sheet, which
    # guests actually get, also drops the flex layout); the desktop
    # sticky pin stays in place.
    for block in (_rnk_css_block(), _lite_rnk_block()):
        phone = block[block.index("@media (max-width: 640px)"):]
        assert ".rnk-table tbody td.rnk-name-cell" in phone
        seg = phone[phone.index(".rnk-table tbody td.rnk-name-cell"):]
        seg = seg[:seg.index("}")]
        assert "position: static" in seg
        assert ".rnk-table thead th.rnk-player" in phone
        hseg = phone[phone.index(".rnk-table thead th.rnk-player"):]
        hseg = hseg[:hseg.index("}")]
        assert "left: auto" in hseg
    lite_phone = _lite_rnk_block()
    lite_phone = lite_phone[lite_phone.index("@media (max-width: 640px)"):]
    seg = lite_phone[lite_phone.index(".rnk-table tbody td.rnk-name-cell"):]
    seg = seg[:seg.index("}")]
    assert "display: table-cell" in seg
    # The desktop sticky pin itself is untouched in the lite sheet.
    assert "position: sticky" in _lite_css()


def test_phone_ros_table_player_column_takes_full_width():
    # Regression (2026-12-15): on phones the guest ROS table looked
    # broken: the Player column measured 112px on a 390px viewport,
    # names/team/role spilled past the cell, row rules stopped at the
    # cell edge, and the PLAYER header sat in a bordered box. Cause:
    # the main sheet's phone block lays .rnk-table out fixed (for the
    # dynasty hub's visible value columns), and the ROS table's hidden
    # Exp. Games / Sched columns still carry fixed .rnk-val / .rnk-age
    # widths that squeeze Player in fixed layout. The ROS table is
    # marked rnk-table-ros and, at phone widths in BOTH sheets, lays
    # out automatically and drops the header's sticky right border.
    # The dynasty hub table keeps the plain class and fixed layout.
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _fake_ros_payload()
    ros_body = build_ros_rankings_body(payload, table)
    assert 'class="rnk-table rnk-table-ros"' in ros_body

    for block in (_rnk_css_block(), _lite_rnk_block()):
        phone = block[block.index("@media (max-width: 640px)"):]
        assert ".rnk-table.rnk-table-ros" in phone
        seg = phone[phone.index(".rnk-table.rnk-table-ros"):]
        seg = seg[:seg.index("}")]
        assert "table-layout: auto" in seg
        hseg = phone[phone.index(
            ".rnk-table.rnk-table-ros thead th.rnk-player"):]
        hseg = hseg[:hseg.index("}")]
        assert "border-right: none" in hseg
    # The hub board keeps the existing behaviour: the main sheet
    # still pins the shared table layout fixed on phones.
    main_phone = _rnk_css_block()
    main_phone = main_phone[main_phone.index("@media (max-width: 640px)"):]
    assert "table-layout: fixed" in main_phone


# ── Lite shell swapper ───────────────────────────────────────────────────

def test_lite_nav_js_is_conservative():
    src = open(os.path.join(_ROOT, "static", "lite_nav.js"),
               encoding="utf-8").read()
    assert 'meta[name="br-shell"]' in src       # both-ends lite check
    assert "application/ld+json" in src          # only scripts allowed in a swap
    assert "page-root" in src                    # the shell content wrapper
    assert "pushState" in src
    assert "popstate" in src
    assert "location.href = url" in src          # full-load fallback


def _stub_ros_route(monkeypatch):
    """The offline env has no ROS data files (the route 503s without
    them), so stub the map + value table the route reads at call time."""
    import app as app_mod

    payload, table = _fake_ros_payload()
    monkeypatch.setattr(
        "utils.ros_rankings.load_ros_map", lambda season=None: payload)
    monkeypatch.setattr(
        app_mod, "get_model_value_table_cached", lambda: table)
    monkeypatch.setattr(app_mod, "get_nfl_state", lambda: {"season": 2026})


def test_guest_ros_page_carries_lite_nav_shell(offline_client, monkeypatch):
    import app as app_mod
    if not getattr(app_mod, "_FEATURES_JS_FILE", None):
        pytest.skip("app-features.js bundle not built in this environment")
    _stub_ros_route(monkeypatch)

    r = offline_client.get("/rankings/rest-of-season-rb")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert '<meta name="br-shell" content="lite">' in html
    assert "lite_nav" in html
    assert 'id="page-root"' in html
    # The explainer dropdown ships in the served page too.
    assert '<details class="rnk-analysis rnk-analysis-details">' in html


def test_signed_in_ros_page_has_no_lite_nav(offline_client, monkeypatch):
    import app as app_mod
    if not getattr(app_mod, "_FEATURES_JS_FILE", None):
        pytest.skip("app-features.js bundle not built in this environment")
    _stub_ros_route(monkeypatch)

    with offline_client.session_transaction() as sess:
        sess["viewer_username"] = "tester"
        sess["viewer_user_id"] = "u1"

    r = offline_client.get("/rankings/rest-of-season-rb")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert 'name="br-shell"' not in html
    assert "lite_nav" not in html
