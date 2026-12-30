"""Wrapped slide fit contracts (Kaedon 2026-12-08 cutoff audit).

Pins the fixes for slides clipping in a mobile browser (visible
viewport ~660-700px tall vs the PWA's 844): the centered Timo body must
never clip a title, the stage sizes from the dynamic viewport, short
stages compact via container-height tiers, and share-card stat boxes
are three clean lines (value / category / name) with numeric values
that never break mid-number and a nameless Playoff Picture box.
"""
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from dashboard_services.pages import history_page as H

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "static/dashboard.css").read_text()


def test_tw_body_safe_center_never_clips_title():
    """Centered overflow used to clip the title under the mono head;
    safe center falls back to top alignment instead."""
    assert "justify-content: safe center;" in CSS


def test_stage_sizes_from_dynamic_viewport():
    """dvh tracks the visible viewport in a mobile browser (URL bar +
    toolbar); vh fallbacks stay first for older engines."""
    assert "height: min(80dvh, 760px);" in CSS
    assert "--wrap-h: min(84dvh, 780px);" in CSS
    # The season deck's old 88dvh/840px oversize override is gone: it
    # now sizes from the shared --wrap-h like every other deck.
    assert "height: min(88dvh, 840px);" not in CSS


def test_short_stage_container_tiers_exist():
    for bound in ("780px", "712px", "680px"):
        assert f"@container (max-height: {bound})" in CSS


def test_numeric_box_values_never_wrap():
    assert ".tw-tg b.tw-tg-num" in CSS
    block = CSS.split(".tw-tg b.tw-tg-num", 1)[1].split("}", 1)[0]
    assert "white-space: nowrap;" in block


def test_box_name_line_is_sentence_case_archivo():
    block = CSS.split(".tw-final-grid .tw-tg span.tw-tg-n", 1)[1].split("}", 1)[0]
    assert '"Archivo"' in block
    assert "text-transform: none;" in block


@pytest.mark.parametrize("v,expected", [
    ("117.2-125.3", True),
    ("5 in · 2 out", True),
    ("1,292.2", True),
    ("45.9", True),
    ("THE JUGGERNAUT", False),
    ("Caleb's Casting Couch lost 146.0–148.0", False),
    ("W14", False),
    ("", False),
])
def test_numeric_value_detection(v, expected):
    assert H._tw_value_is_numeric(v) is expected


def test_playoff_share_highlight_carries_no_names():
    slides = [{"kind": "playoffs",
               "clinched": ["Alpha", "Beta"], "eliminated": ["Theta"]}]
    data = H._wrapped_weekly_share_data(slides, "Test League", 2026, 13)
    hl = {h["k"]: h for h in data["highlights"]}
    assert hl["PLAYOFF PICTURE"]["v"] == "2 in · 1 out"
    assert hl["PLAYOFF PICTURE"]["n"] == ""


def _recap_slide():
    return {
        "kind": "recap", "eyebrow": "WEEK 13 RECAP",
        "recap": {
            "league": "blackedraw", "season": "2026", "week": 13,
            "highlights": [
                {"k": "TOP PLAYER", "n": "Justin Jefferson", "v": "45.9"},
                {"k": "PLAYOFF PICTURE", "n": "", "v": "5 in · 2 out"},
                {"k": "GAME OF THE WEEK",
                 "n": "Trustfund QBs vs Veiny Oilers", "v": "117.2-125.3"},
            ],
        },
        "outro": {"big": "5 IN · 2 OUT",
                  "lines": ["Week 13 Wrapped · blackedraw"],
                  "bold": "Pittsburgh Pilots locked up a first-round bye.",
                  "boxes": [{"text": "W14", "label": "NEXT WEEK"}]},
    }


def test_recap_body_stamps_recap_class():
    body = H._wrapped_timo_body(_recap_slide(), weekly=True,
                                league_name="blackedraw")
    assert "tw-body-recap" in body


def test_share_card_boxes_are_three_clean_lines():
    body = H._wrapped_timo_body(_recap_slide(), weekly=True,
                                league_name="blackedraw")
    # Value: one line, numeric class pins nowrap.
    assert "<b class='tw-tg-num'>117.2-125.3</b>" in body
    assert "<b class='tw-tg-num'>45.9</b>" in body
    # Category label stands alone — no name glued on with a separator.
    assert "<span class='tw-tg-k'>TOP PLAYER</span>" in body
    assert "TOP PLAYER · " not in body
    assert "PLAYOFF PICTURE · " not in body
    # Name rides its own line; the Playoff Picture box has none.
    assert "<span class='tw-tg-n'>Justin Jefferson</span>" in body
    assert body.count("<span class='tw-tg-n") == 2  # Jefferson + GOTW only
