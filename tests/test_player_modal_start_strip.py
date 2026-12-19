"""Player modal Start/Sit strip: two quiet rows (cleanup spec).

Row 1: verdict + slot, compare link at the right. Row 2: short Score /
Proj / matchup fragments built from structured endpoint fields, never
the reason's lineup-context sentences.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JS = (ROOT / "static" / "player_modal.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")


def test_strip_renders_two_rows():
    assert "pm-ss-row1" in JS
    assert "pm-ss-frags" in JS
    assert ".pm-ss-row1 { display: flex; align-items: baseline;" in CSS
    assert ".pm-ss-frags { display: flex; align-items: baseline;" in CSS


def test_strip_fragments_come_from_structured_fields():
    assert "d.score != null" in JS and "'Score '" in JS
    assert "d.proj != null" in JS and "'Proj '" in JS
    assert "d.def_rank && d.opp" in JS and "' vs '" in JS
    # Endpoint supplies the fragments alongside the unchanged reason.
    assert '"score": _score' in APP
    assert '"def_rank": _dr if 0 < _dr <= 10 else None' in APP
    assert '"pos": row_pos' in APP


def test_strip_link_is_sky_with_chevron():
    assert "Compare in Start/Sit ›" in JS
    assert ".pm-ss-link { margin-left: auto; color: var(--info);" in CSS


def test_strip_stays_quiet_no_box_no_pills():
    strip_rule = CSS.split(".pm-ss-strip {")[1].split("}")[0]
    assert "background" not in strip_rule
    assert "border-bottom: 1px solid var(--border)" in strip_rule
    assert "border-radius: 999px" not in CSS.split(".pm-ss-strip")[1].split("}")[0]
    # The old hairline-segment classes are gone from the render path.
    assert "pm-ss-sep" not in JS
    assert "pm-ss-why" not in JS
