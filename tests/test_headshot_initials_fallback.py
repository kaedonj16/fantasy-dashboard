"""Headshot initials must never show through a loaded photo.

Kaedon's audit (2026-12-16) found two surfaces still rendering the
fallback initials behind the headshot with nothing hiding them, so
transparent ESPN PNGs let the letters show through (the comparables
rail in PR #3718 was the third):

- Since Last Visit avatars (_slvAvatar in static/app.js): initials
  span always visible under the photo.
- Weekly Wrapped performer rows and the MVP hero face
  (history_page.py): .wrapped-face-init behind the img, no onload
  hide despite the docstring claiming the photo covered it.

Both now follow the site's settled pattern (Weekly Recap _face_html,
Draft Room drHsHtml): the photo hides the initials onload; onerror
removes the img so the initials return as the failure fallback.
"""

import os

import pytest

pytest.importorskip("flask")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(_REPO, rel), encoding="utf-8") as fh:
        return fh.read()


_ONLOAD_HIDE = "previousElementSibling.style.display='none'"


class TestSinceLastVisitAvatar:
    def test_photo_hides_initials_onload(self):
        src = _read("static/app.js")
        i = src.index("function _slvAvatar(")
        fn = src[i:src.index("\n}", i)]
        assert "slv-av-init" in fn
        # The JS source escapes the quotes (\'none\'); normalize first.
        assert "onload=" in fn and _ONLOAD_HIDE in fn.replace("\\", "")
        assert 'onerror="this.remove()"' in fn
        # In the rendered markup the initials span must be the img's
        # previous sibling for the onload hide to reach it: check the
        # return statement, where the span precedes the img variable.
        ret = fn[fn.index("return '"):]
        assert ret.index("slv-av-init") < ret.index("+ img +")


class TestWrappedFaces:
    def test_performer_row_photo_hides_initial_onload(self):
        from dashboard_services.pages.history_page import (
            _wrapped_face_row_html,
        )

        out = _wrapped_face_row_html(
            "QB", "Josh Allen", "37.2", img="https://x/a.png",
            is_top=True)
        assert "wrapped-face-init" in out
        assert _ONLOAD_HIDE in out
        assert "onerror='this.remove()'" in out
        # Init span directly precedes the img (its previous sibling).
        assert out.index("wrapped-face-init") < out.index(
            "wrapped-face-img")

    def test_performer_row_without_photo_keeps_initial(self):
        from dashboard_services.pages.history_page import (
            _wrapped_face_row_html,
        )

        out = _wrapped_face_row_html("QB", "Josh Allen", "37.2")
        assert "wrapped-face-init" in out
        assert "wrapped-face-img" not in out

    def test_hero_photo_hides_initial_onload(self):
        src = _read("dashboard_services/pages/history_page.py")
        i = src.index("wrapped-hero-img")
        region = src[max(0, i - 200):i + 400]
        assert _ONLOAD_HIDE in region
        assert "onerror='this.remove()'" in region
