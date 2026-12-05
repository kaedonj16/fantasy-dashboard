"""Archive comparables section gate in the prospect modal (2026-12-03).

The modal open path hides .rc-comps-section for archive rows
(past classes used to carry no comparables).  Since PR #3396 the
comparables endpoint resolves archive prospects from their stored
rows, so the payload can be present and rendered into a section
that stayed hidden.  Both comps renderers now re-show the section
from the payload for archive rows only, mirroring the season-lines
gate fix: shown when comps exist, kept absent when they do not.
Live-class rendering is untouched (the gate is keyed on the
archive flag the fetch call site passes).
"""
import pathlib

import pytest

pytest.importorskip("flask")

ROOT = pathlib.Path(__file__).resolve().parents[1]
# The page as shipped: the builder's Python/SSR source plus the
# externalized rk* bundle (static/prospects.js, Batch 1 shell diet)
# that used to be inline in rookies_page.py.
SSR = ((ROOT / "dashboard_services" / "pages" / "rookies_page.py"
        ).read_text(encoding="utf-8")
       + "\n" + (ROOT / "static" / "prospects.js"
                 ).read_text(encoding="utf-8"))
APPJS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")

GATE = ("if (isArchive && host.closest) {\n"
        "      var section = host.closest('.rc-comps-section');\n"
        "      if (section) section.style.display = "
        "comps.length ? '' : 'none';\n"
        "    }")


def _renderer_body(src, prefix):
    start = src.index(
        f"function {prefix}RcRenderComps(comps, prospectLegs, isArchive)")
    return src[start:start + 3000]


class TestCompsArchiveGate:
    @pytest.mark.parametrize("src,prefix", [(SSR, "rk"), (APPJS, "rcf")])
    def test_renderer_sets_section_display_from_payload(self, src, prefix):
        body = _renderer_body(src, prefix)
        assert GATE in body
        # The gate runs before the empty-payload branch, so an
        # archive row with no comps keeps the section absent instead
        # of flashing the empty state inside a hidden section.
        assert body.index(GATE) < body.index(
            "No close historical comps found.")

    @pytest.mark.parametrize("src,prefix", [(SSR, "rk"), (APPJS, "rcf")])
    def test_call_site_passes_the_archive_flag(self, src, prefix):
        call = src.index(
            f"{prefix}RcRenderComps((cd && cd.comparables) || [], {{")
        assert "!!r.archive" in src[call:call + 500]

    @pytest.mark.parametrize("src,prefix", [(SSR, "rk"), (APPJS, "rcf")])
    def test_open_time_archive_gate_is_unchanged(self, src, prefix):
        # The fix lives in the renderers; the open path still hides
        # the section for archive rows until the payload lands.
        assert ("['.rc-sec-prod', '.rc-sec-season', '.rc-comps-section',"
                in src)
