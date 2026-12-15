"""Contract tests: ScoreZone game board live pill must not bounce its text.

Kaedon (2026-12-14, video): the green live dot next to the game clock
should pulse, but the clock text ("Q3 · 0:52") and the down line under it
bounced ~1px while it did. The scores, the cards above and the play text
below were all still -- only the centred middle column moved.

Root cause: the dot's pulse was an animated box-shadow (br-live-pulse),
which repaints the pill every frame; the middle column is auto-sized and
vertically centred in the score-row grid with fractional line heights, so
each repaint re-rounded it to a neighbouring pixel.

Fix pinned here:
- the pulse ring moves to the dot's ::after (transform + opacity via the
  shared brPulseRing keyframes, composited, no text repaint);
- the pill and the situation line get line-height: 1 and fixed heights so
  the column's height is a whole number that cannot flip between values.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _block(selector):
    start = CSS.index(selector + " {")
    return CSS[start:CSS.index("}", start)]


def test_board_live_dot_has_no_box_shadow_pulse():
    block = _block(".rz-nfl-live-dot")
    assert "background: var(--dot-live)" in block
    assert "width: 8px" in block and "height: 8px" in block
    assert "br-live-pulse" not in block
    assert "box-shadow" not in block
    assert "position: relative" in block


def test_board_live_dot_pulse_is_composited_ring():
    block = _block(".rz-nfl-live-dot::after")
    assert "position: absolute" in block
    assert "background: var(--dot-live)" in block
    assert "animation: brPulseRing 1.6s ease-out infinite" in block
    # brPulseRing animates transform + opacity only, never layout/paint
    # properties that would drag the neighbouring text along.
    kf = CSS.index("@keyframes brPulseRing")
    frames = CSS[kf:CSS.index("}", CSS.index("}", kf) + 1)]
    assert "transform: scale(2.6)" in frames
    assert "box-shadow" not in frames


def test_live_pill_and_sit_line_are_pinned():
    pill = _block(".rz-nfl-live-pill")
    assert "line-height: 1" in pill
    assert "height: 13px" in pill
    sit = _block(".rz-nfl-sit")
    assert "line-height: 1" in sit
    assert "height: 11px" in sit


def test_reduced_motion_stops_the_ring():
    assert ".rz-nfl-live-dot::after { animation: none; }" in CSS
    assert ".rz-nfl-live-dot::after," in CSS  # global reduced-motion kill list
