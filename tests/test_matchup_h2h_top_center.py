"""Matchup head layout (Kaedon, 2026-12-13, superseding 2026-10-19).

The head-to-head lines (this-season H2H + the client-filled all-time
rivalry line) sit compressed in the centre stack of the score row,
between the two scores, right above the win bar. The badge row above
them carries badges only (GOTW left, Divisional right) with slim
spacing. The game line (spread / ML / O/U) is centred between the two
team names on the team row, not on its own row under them.

History: the H2H lines began under the team names (pre-2026-10-19),
moved to the badge row's centre slot (2026-10-19), with a duplicate
under the records for the Weekly Hub phone layout (2026-11-02). The
2026-12-13 layout replaces both: one copy, in the score row, at every
width and surface.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
MATCHUPS = (
    ROOT / "dashboard_services" / "matchups.py"
).read_text(encoding="utf-8")


def test_h2h_renders_once_in_the_score_row_centre_stack():
    assert '<div class="m-espn-h2h">{h2h_html}</div>' in MATCHUPS
    # One emission site only: the old badge-row centre slot and the
    # .m-h2h-under duplicate are both gone.
    assert MATCHUPS.count("{h2h_html}") == 1
    assert "m-h2h-under" not in MATCHUPS
    assert "m-h2h-under" not in CSS


def test_badge_row_is_badges_only():
    assert "if gotw_badge_html or div_badge_html:" in MATCHUPS
    assert "<div class='m-espn-badges-c'></div>" in MATCHUPS
    assert ".m-espn-badges { display: grid; " \
        "grid-template-columns: 1fr auto 1fr;" in CSS
    assert ".m-espn-badges-l { justify-self: start; }" in CSS
    assert ".m-espn-badges-r { justify-self: end; }" in CSS
    # Slim spacing: the badge row's margin under it is 6px, not 12px.
    assert "align-items: center; gap: 8px; margin-bottom: 6px; }" in CSS


def test_score_and_team_rows_have_centre_columns():
    assert ("grid-template-columns: 52px 1fr auto 1fr 52px;" in CSS)
    assert ".m-espn-teams { display: grid; " \
        "grid-template-columns: 1fr auto 1fr;" in CSS
    # The game line renders between the two team infos in source order.
    left = MATCHUPS.index("_espn_team_info(m['left'], 'left')")
    line = MATCHUPS.index("{line_html}", left)
    right = MATCHUPS.index("_espn_team_info(m['right'], 'right')", left)
    assert left < line < right


def test_h2h_stack_is_compressed_plain_text():
    assert ".m-espn-h2h { display: flex; flex-direction: column;" in CSS
    # No pill behind the all-time line in the head any more.
    assert ".m-head-espn .m-rivalry { font-size: 12px; " \
        "background: none;" in CSS
