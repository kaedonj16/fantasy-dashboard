"""Prospect modal left rail must be visible on first paint.

Regression: both report-card renderers (rk* in static/prospects.js,
rcf* in static/app.js) ran their rail-fit pass BEFORE setting the
modal to display:flex. Measured while the modal was display:none,
content.clientHeight and rail.offsetTop are 0, so the fit pinned the
sticky rail to max-height:0px. The rail's content (Class Standing,
Comparable Players) was in the DOM but clipped until the first scroll
or resize recalculated the fit.

Pins, for both renderers:
- the rail-fit setup is called after the modal is shown, and
- the fit function refuses to write a max-height while the modal
  has no layout height (CSS cap stays in place).

Synthetic data only; no DB needed.
"""

import os
import sys

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


RENDERERS = [
    ("static/prospects.js", "rkRcSetupRailFit"),
    ("static/app.js", "rcfRcSetupRailFit"),
]


@pytest.mark.parametrize("rel,setup_fn", RENDERERS)
def test_rail_fit_runs_after_modal_is_shown(rel, setup_fn):
    src = _read(rel)
    call = src.index(setup_fn + "();")
    shown = src.index("modal.style.display = 'flex';", call - 2000)
    # The show must come before the (last) rail-fit call in the open flow.
    last_call = src.rindex(setup_fn + "();")
    assert shown < last_call


@pytest.mark.parametrize("rel,setup_fn", RENDERERS)
def test_rail_fit_never_pins_zero_height_while_hidden(rel, setup_fn):
    src = _read(rel)
    start = src.index("function " + setup_fn + "()")
    region = src[start:start + 1600]
    assert "if (!content.clientHeight) return;" in region
    # The guard must precede the max-height write it protects.
    assert region.index("if (!content.clientHeight) return;") < region.index(
        "rail.style.maxHeight = Math.max(0, content.clientHeight - top)"
    )
