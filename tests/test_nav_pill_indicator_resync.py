"""Sliding top-nav pill indicator: re-sync after the first placement.

Regression contract for the "sliding nav pill gets off line" report: the
.nav-pill-ind fill was measured once at load and only re-measured when the
pills *container* resized. A pill can move or change width while the
container's box stays the same size -- the Archivo webfont swapping in widens
the labels, a live dot/badge appears, a sibling pill changes -- and with the
row right-aligned that shifts the active pill sideways under a stale
indicator, a few px off in x and width.

The fix in initNavIndicator (static/app.js) must keep:
- a ResizeObserver on every .nav-pill, not just the container,
- a MutationObserver for class/child changes inside the container,
- a re-measure when document.fonts is ready and on window load,
- a post-glide settle re-measure in brNavGlide,
- a no-op guard in reposition() so the watchers cannot feed back on
  their own re-snaps.
"""
from __future__ import annotations

import re
from pathlib import Path

_JS = Path(__file__).resolve().parents[1] / "static" / "app.js"


def _indicator_block() -> str:
    src = _JS.read_text(encoding="utf-8")
    start = src.index("(function initNavIndicator()")
    end = src.index("})();", start)
    return src[start:end]


def test_resize_observer_watches_every_pill_not_just_container():
    block = _indicator_block()
    assert "ro.observe(c);" in block
    # Every pill is observed: a sibling pill changing width shifts the
    # (right-aligned) active pill even when the container box is unchanged.
    assert re.search(
        r"querySelectorAll\('\.nav-pill'\)\.forEach\(function \(p\) \{ ro\.observe\(p\); \}\)",
        block,
    )


def test_mutation_observer_watches_class_and_children():
    block = _indicator_block()
    assert "new MutationObserver" in block
    assert "childList: true" in block
    assert "attributeFilter: ['class']" in block


def test_remeasures_when_fonts_ready_and_on_load():
    block = _indicator_block()
    assert "document.fonts.ready.then" in block
    assert "window.addEventListener('load', reposition)" in block


def test_brnavglide_remeasures_after_glide_settles():
    block = _indicator_block()
    glide = block[block.index("window.brNavGlide"):]
    glide = glide[: glide.index("};")]
    # The glide target is measured in the swap frame; a settle re-measure
    # must be scheduled after the 340ms glide window.
    assert "setTimeout(reposition, 380)" in glide


def test_reposition_noops_when_already_on_the_pill():
    block = _indicator_block()
    assert "var lastRect = null;" in block
    assert "lastRect = r;" in block
    repo = block[block.index("function reposition()"):]
    repo = repo[: repo.index("\n  }")]
    assert "if (revealed && eq(lastRect, to)) return;" in repo
