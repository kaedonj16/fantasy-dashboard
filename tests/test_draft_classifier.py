"""Batch 1B: one shared draft-type classifier + one letter vocabulary.

The classifier fixture table covers every rounds x league-type cell:
before 1B, /api/draft-grades called 6-9 round drafts "rookie" while
_live_draft_type called them startup/redraft, and Draft Recap
flattened startup to "redraft". The letter tests pin the rescale of
the per-pick-mean team letter onto the canonical 0-100 anchors
(dr_letter_to_score + dr_grade_letter): uniform classes keep their
letter, mixed classes stop rounding up to their best pick's letter.
"""
from __future__ import annotations

import pytest

pytest.importorskip("pandas")

from utils.draft import classify_draft_type, dr_team_letter_from_pick_letters
from utils.draft_db_grades import GRADE_SUMMARY_VERSION, team_grade


# ── Classifier fixture table: rounds x Sleeper league type ─────────────
# league_type_code: 0 redraft, 1 keeper, 2 dynasty, None unknown/non-Sleeper.

@pytest.mark.parametrize("rounds,code,expected", [
    # Rookie band: 1-5 rounds is a rookie draft in every league.
    (1, 0, "rookie"), (1, 1, "rookie"), (1, 2, "rookie"), (1, None, "rookie"),
    (3, 0, "rookie"), (3, 1, "rookie"), (3, 2, "rookie"), (3, None, "rookie"),
    (5, 0, "rookie"), (5, 1, "rookie"), (5, 2, "rookie"), (5, None, "rookie"),
    # The disputed band: 6-9 rounds follows the league, never "rookie".
    (6, 0, "redraft"), (6, 1, "redraft"), (6, 2, "startup"), (6, None, "startup"),
    (7, 0, "redraft"), (7, 1, "redraft"), (7, 2, "startup"), (7, None, "startup"),
    (9, 0, "redraft"), (9, 1, "redraft"), (9, 2, "startup"), (9, None, "startup"),
    # Long drafts.
    (10, 0, "redraft"), (10, 1, "redraft"), (10, 2, "startup"), (10, None, "startup"),
    (15, 0, "redraft"), (15, 1, "redraft"), (15, 2, "startup"), (15, None, "startup"),
    (25, 0, "redraft"), (25, 1, "redraft"), (25, 2, "startup"), (25, None, "startup"),
    # Unknown rounds: NOT a rookie default (the old endpoint default);
    # the league-type rule decides like any long draft.
    (0, 0, "redraft"), (0, 1, "redraft"), (0, 2, "startup"), (0, None, "startup"),
    (None, 0, "redraft"), (None, 2, "startup"), (None, None, "startup"),
])
def test_classify_draft_type_table(rounds, code, expected):
    assert classify_draft_type(rounds, code) == expected


def test_classify_draft_type_bad_code_is_startup_for_long_drafts():
    assert classify_draft_type(15, "dynasty") == "startup"
    assert classify_draft_type(15, 7) == "startup"


# ── Letter rescale: before (old per-pick-mean scale) vs after ──────────

def _old_scale(letters):
    """The pre-1B per-pick-mean scale, reproduced for the record:
    mean of A+ = 5 ... F = 0 on .5-step bands."""
    vals = {"A+": 5, "A": 4, "B": 3, "C": 2, "D": 1, "F": 0}
    avg = sum(vals[g] for g in letters) / len(letters)
    for band, letter in [(4.5, "A+"), (3.5, "A"), (2.5, "B"),
                         (1.5, "C"), (0.5, "D")]:
        if avg >= band:
            return letter
    return "F"


@pytest.mark.parametrize("letters,old,new", [
    (["A", "A", "A"], "A", "A"),          # uniform classes keep their letter
    (["B", "B"], "B", "B"),
    (["C", "C", "C"], "C", "C"),
    (["D", "D"], "D", "D"),
    (["F", "F"], "F", "F"),
    (["A", "B"], "A", "B+"),              # mixed: no more rounding up to the best pick
    (["A+", "A", "B", "C"], "A", "B+"),
    (["B", "B", "C"], "B", "B-"),
    (["C", "C", "D", "C"], "C", "C-"),
    (["D", "D", "F"], "D", "F"),
    (["B", "C", "C", "D"], "C", "C"),
])
def test_pick_mean_letter_rescale(letters, old, new):
    assert _old_scale(letters) == old
    assert dr_team_letter_from_pick_letters(letters) == new
    # The Draft DB copy delegates to the same shared scale.
    assert team_grade(letters) == new


def test_pick_mean_letter_ungradeable():
    assert dr_team_letter_from_pick_letters([]) == "N/A"
    assert dr_team_letter_from_pick_letters(["N/A", "N/A"]) == "N/A"
    assert team_grade([]) == "N/A"


def test_grade_summary_version_bumped_for_rescale():
    # Persisted v3 summaries carry best_draft letters on the old scale;
    # the version bump makes board/list rebuild-on-read re-derive them.
    # The rescale took the version to 4; Batch 4's rookie team-score
    # change bumped it further to 5, which still satisfies the rescale's
    # requirement (any version past 3 rebuilds stale summaries).
    assert GRADE_SUMMARY_VERSION >= 4
