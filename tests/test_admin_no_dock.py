"""The admin portal is its own shell: render_page never emits the
site's bottom dock (.br-tabbar) or its top header/nav (.top-nav) on
/admin paths, and the floating chrome -- the assistant launcher and
the Discord pill -- never mounts there either.

The suppression is keyed on the request path in app.render_page, so
every current and future admin page rendered through the shell is
covered without a per-page flag. The dock and the top nav are
server-rendered, so they are simply not emitted (the link-a-league
modal and its bundle, which ride inside the nav slot, go with the
nav); the two floating buttons are injected by static/app.js, so
the shell stamps the same decision into the server-injected
__brctx (adminShell) and the JS mount points (initAssistant /
initPills) refuse to create them when it is set.
Normal pages keep the dock (and the .has-tabbar wrapper that reserves
space for it), the full top header/nav and both floating buttons
exactly as before, and a path that merely starts with the letters
"/admin" (e.g. "/administrator") is NOT in the admin space.
"""
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import app as app_module

ROOT = Path(__file__).resolve().parents[1]


def _render(path, active="film-room"):
    with app_module.app.test_request_context(path):
        rv = app_module.render_page(
            "T", None, active, "<p>body</p>", noindex=True)
    # render_page returns a Response; assertions target the dock
    # ELEMENT markup (class='br-tabbar'), not the bare string, which
    # also appears in the inlined critical CSS rules.
    return rv.get_data(as_text=True) if hasattr(rv, "get_data") else rv


@pytest.mark.parametrize("path", [
    "/admin",
    "/admin/login",
    "/admin/analytics",
    "/admin/scouting",
    "/admin/scouting/login",
])
def test_no_dock_on_admin_paths(path):
    html = _render(path)
    assert "class='br-tabbar'" not in html
    assert "id='brMoreSheet'" not in html
    # No dock -> no wrapper reserving dock-sized bottom padding.
    assert "class='has-tabbar'" not in html
    # The floating Discord invite banner is not emitted either (it
    # only renders on Sundays, so this pins the element's absence
    # whenever it would otherwise appear).
    assert 'id="discordBanner"' not in html


@pytest.mark.parametrize("path", [
    "/admin",
    "/admin/login",
    "/admin/analytics",
    "/admin/scouting",
    "/admin/scouting/login",
])
def test_admin_shell_flag_stamped_on_admin_paths(path):
    # The floating assistant launcher and Discord pill are created by
    # static/app.js, so the shell's decision travels in __brctx: the
    # mount points read adminShell and never build the buttons.
    html = _render(path)
    assert "adminShell:true" in html


def test_dock_kept_on_normal_page():
    html = _render("/rankings", active="rankings")
    assert "class='br-tabbar'" in html
    assert "class='has-tabbar'" in html
    assert "adminShell:false" in html


def test_admin_prefix_lookalike_keeps_dock():
    html = _render("/administrator", active="rankings")
    assert "class='br-tabbar'" in html
    assert "adminShell:false" in html


@pytest.mark.parametrize("path", [
    "/admin",
    "/admin/login",
    "/admin/analytics",
    "/admin/scouting",
    "/admin/scouting/login",
])
def test_no_top_nav_on_admin_paths(path):
    html = _render(path)
    # The site's top header/nav bar element (assertions target the
    # ELEMENT markup, not the bare class name, which also appears in
    # the inlined critical CSS rules).
    assert "<nav class='top-nav" not in html
    assert "id='navPills'" not in html
    assert "id='settingsGearBtn'" not in html
    # The link-a-league modal and its bundle ride inside the nav
    # slot, so they are not emitted on admin paths either.
    assert 'id="linkModal"' not in html
    assert app_module._LINK_MODAL_JS_FILE not in html


def test_top_nav_kept_on_normal_page():
    html = _render("/rankings", active="rankings")
    assert "<nav class='top-nav" in html
    assert "id='navPills'" in html
    assert 'id="linkModal"' in html
    assert app_module._LINK_MODAL_JS_FILE in html


def test_admin_prefix_lookalike_keeps_top_nav():
    html = _render("/administrator", active="rankings")
    assert "<nav class='top-nav" in html
    assert 'id="linkModal"' in html


def test_nav_build_is_admin_gated_in_render_page():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'nav_html = ""' in src
    assert '_is_admin_path = _req_path == "/admin" or _req_path.startswith("/admin/")' in src


def _app_js_function_body(name):
    src = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    start = src.index(f"function {name}()")
    # The mount functions open with their gates; a window past the
    # signature covers the guard lines without pinning the whole body.
    return src[start:start + 400]


def test_app_js_mount_points_honor_admin_shell():
    # The helper reads the server-stamped flag (not a client-side path
    # check), and both floating-chrome mounts consult it before
    # creating anything.
    src = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "window.__brctx.adminShell" in src
    assert "if (adminShell()) return;" in _app_js_function_body("initAssistant")
    assert "if (adminShell()) return;" in _app_js_function_body("initPills")


def test_discord_banner_call_is_admin_gated_in_render_page():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert '"" if _is_admin_path else _discord_banner()' in src
