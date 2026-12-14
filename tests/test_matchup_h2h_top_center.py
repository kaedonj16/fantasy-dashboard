"""Matchup head layout (Kaedon, 2026-12-13, mobile revert same evening).

Desktop keeps the 2026-12-13 layout: the head-to-head lines (this-season
H2H + the client-filled all-time rivalry line) sit compressed in the
centre stack of the score row, between the two scores, right above the
win bar, and the game line (spread / ML / O/U) is centred between the
two team names on the team row.

Phones revert to the layout before it (Kaedon's screenshot, evening of
2026-12-13: the centre stack squeezed the scores and the odds row
truncated both team names): the score row is four tracks again, the
H2H lines show in the badge row's centre slot (2026-10-19) or, in the
Weekly Hub phone layout, in the .m-h2h-under copy under the records
(2026-11-02), and the game line drops to its own full-width row under
the names. Three markup copies of the H2H block exist (badge slot,
score stack, under copy); CSS shows exactly one per width/surface and
the client hydrates every rivalry node, so no extra fetch fires.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
MATCHUPS = (
    ROOT / "dashboard_services" / "matchups.py"
).read_text(encoding="utf-8")


def test_h2h_renders_in_all_three_homes():
    assert '<div class="m-espn-h2h">{h2h_html}</div>' in MATCHUPS
    assert "<div class='m-espn-badges-c'>{h2h_html}</div>" in MATCHUPS
    assert "<div class='m-h2h-under'>{h2h_html}</div>" in MATCHUPS
    assert MATCHUPS.count("{h2h_html}") == 3
    # The badge row renders even when only the H2H lines exist (no
    # GOTW, no divisional game), so the phone slot is always populated.
    assert "if gotw_badge_html or div_badge_html or h2h_html:" in MATCHUPS


def test_desktop_keeps_the_centre_stack_layout():
    assert ".m-espn-badges { display: grid; " \
        "grid-template-columns: 1fr auto 1fr;" in CSS
    assert ".m-espn-badges-l { justify-self: start; }" in CSS
    assert ".m-espn-badges-r { justify-self: end; }" in CSS
    # Slim spacing: the badge row's margin under it is 6px, not 12px.
    assert "align-items: center; gap: 8px; margin-bottom: 6px; }" in CSS
    assert ("grid-template-columns: 52px 1fr auto 1fr 52px;" in CSS)
    assert ".m-espn-teams { display: grid; " \
        "grid-template-columns: 1fr auto 1fr;" in CSS
    # The game line renders between the two team infos in source order.
    left = MATCHUPS.index("_espn_team_info(m['left'], 'left')")
    line = MATCHUPS.index("{line_html}", left)
    right = MATCHUPS.index("_espn_team_info(m['right'], 'right')", left)
    assert left < line < right
    # The badge-row copy hides on desktop, and a badge row carrying no
    # badges does not render there at all.
    assert ".m-espn-badges-c { display: none; }" in CSS
    assert ".m-espn-badges:not(:has(.m-head-badges, .div-badge))" in CSS


def test_team_row_slots_are_pinned_when_no_line_renders():
    # The game line renders only when the sim prices one (never on
    # compact slides, completed weeks, or a sim miss). Each team-row
    # slot is pinned to its column so an absent line cannot pull the
    # right team into the centre column (Kaedon, 2026-12-14).
    assert ".m-espn-teams .m-espn-team-l { grid-column: 1; " \
        "grid-row: 1; }" in CSS
    assert ".m-espn-teams .m-line { grid-column: 2; " \
        "grid-row: 1; }" in CSS
    assert ".m-espn-teams .m-espn-team-r { grid-column: 3; " \
        "grid-row: 1; }" in CSS


def test_h2h_stack_is_compressed_plain_text():
    assert ".m-espn-h2h { display: flex; flex-direction: column;" in CSS
    # No pill behind the all-time line in the centre stack; the pill
    # styling on the base rule belongs to the badge-slot copy.
    assert ".m-espn-h2h .m-rivalry { background: none;" in CSS
    assert ".m-head-espn .m-rivalry { font-size: 12px; " \
        "background: var(--card-soft);" in CSS


def test_mobile_reverts_score_row_and_line_placement():
    assert ".m-espn-h2h { display: none; }" in CSS
    assert ".m-espn-score-row { grid-template-columns: " \
        "52px 1fr 1fr 52px; }" in CSS
    assert ".m-espn-teams { grid-template-columns: 1fr 1fr; }" in CSS
    assert ".m-espn-teams .m-line { grid-column: 1 / -1; " \
        "grid-row: 2;" in CSS
    # The under-records copy is hidden everywhere except the hub's
    # phone layout (its show rule lives in the mobile hub tests).
    assert ".m-h2h-under { display: none; }" in CSS
