"""Player modal Start/Sit strip: one line on desktop (Dec 20 spec).

Verdict + dot-separated slot + short Score / Proj / matchup fragments
inline in a single flex row, compare link flush right. Fragments are
built from structured endpoint fields, never the reason's lineup-context
sentences, and their values are bolded. On small screens the fragments
wrap to a second line. The strip sets the site font explicitly.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JS = (ROOT / "static" / "player_modal.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")


def test_strip_renders_one_row_on_desktop():
    # No two-row wrapper: verdict, slot, fragments and link are direct
    # children of the single flex-row strip.
    assert "pm-ss-row1" not in JS
    assert ".pm-ss-row1" not in CSS
    assert "pm-ss-frags" in JS
    strip_rule = CSS.split(".pm-ss-strip {")[1].split("}")[0]
    assert "display: flex" in strip_rule
    assert "flex-wrap: nowrap" in strip_rule
    # Fragments sit inline in the same row, not in a block below it.
    frags_rule = CSS.split(".pm-ss-frags {")[1].split("}")[0]
    assert "display: inline-flex" in frags_rule
    assert "margin-top" not in frags_rule


def test_strip_font_matches_site():
    strip_rule = CSS.split(".pm-ss-strip {")[1].split("}")[0]
    assert "font-family: var(--font-sans)" in strip_rule


def test_strip_slot_is_secondary_to_verdict():
    verdict_rule = CSS.split(".pm-ss-verdict {")[1].split("}")[0]
    assert "font-size: 15px" in verdict_rule
    assert "font-weight: 700" in verdict_rule
    slot_rule = CSS.split(".pm-ss-slot {")[1].split("}")[0]
    assert "font-size: 13px" in slot_rule
    assert "font-weight: 600" in slot_rule
    assert "color: var(--muted, var(--text-muted))" in slot_rule
    # The slot is joined to the verdict by a dot separator.
    assert '.pm-ss-slot::before { content: "·";' in CSS


def test_strip_fragments_come_from_structured_fields():
    assert "d.score != null" in JS and "'Score <b>'" in JS
    assert "d.proj != null" in JS and "'Proj <b>'" in JS
    assert "d.def_rank && d.opp" in JS and "' <b>#'" in JS and "' vs '" in JS
    # Fragment values render dark, semibold and tabular against muted labels.
    assert ".pm-ss-frags b { color: var(--text); font-weight: 700; font-variant-numeric: tabular-nums; }" in CSS
    # Endpoint supplies the fragments alongside the unchanged reason.
    assert '"score": _score' in APP
    assert '"def_rank": _dr if 0 < _dr <= 10 else None' in APP
    assert '"pos": row_pos' in APP


def test_strip_wraps_to_two_lines_on_small_screens():
    assert "@media (max-width: 640px)" in CSS
    media = CSS.split(".pm-ss-frags { order: 4; flex-basis: 100%;")[0].rsplit("@media (max-width: 640px)", 1)[-1]
    assert "flex-wrap: wrap" in media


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
