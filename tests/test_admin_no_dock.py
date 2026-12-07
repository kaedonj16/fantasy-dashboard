"""The admin portal is its own shell: render_page never emits the
site's bottom dock (.br-tabbar) on /admin paths.

The suppression is keyed on the request path in app.render_page, so
every current and future admin page rendered through the shell is
covered without a per-page flag. Normal pages keep the dock (and the
.has-tabbar wrapper that reserves space for it) exactly as before,
and a path that merely starts with the letters "/admin" (e.g.
"/administrator") is NOT in the admin space.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import app as app_module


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


def test_dock_kept_on_normal_page():
    html = _render("/rankings", active="rankings")
    assert "class='br-tabbar'" in html
    assert "class='has-tabbar'" in html


def test_admin_prefix_lookalike_keeps_dock():
    html = _render("/administrator", active="rankings")
    assert "class='br-tabbar'" in html
