"""Director anti-thrash + pending-switch robustness.

Two logic gaps in _dirEvaluate (static/scorezone.js):

1. No switch margin: at a drive boundary Director handed the screen to
   the best game even when it edged the current game by a hair, so two
   similar games traded the screen every drive as the has-the-ball and
   red-zone multipliers flipped. A challenger now needs
   _DIR_SWITCH_MARGIN (1.25x) over the current game's score; scoring
   interrupts and eligibility preempts never wait on it.
2. A pending switch was unconditionally cleared by the drive-hold
   branch, so a payload landing inside the 3-second countdown silently
   killed a switch already being shown. A pending whose target is still
   the best eligible game (or a scoring interrupt still in view) now
   keeps its countdown.

Plus: _dirScoringSeqs counts a safety (def_safety row) as a scoring
play, so a safety in another relevant game interrupts like a TD/FG.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")


def test_switch_margin_constant_and_gate():
    assert "var _DIR_SWITCH_MARGIN = 1.25;" in SCOREZONE_JS
    assert "best.score < curEntry.score * _DIR_SWITCH_MARGIN" in SCOREZONE_JS
    # The margin only guards the drive-boundary handoff: the eligibility
    # preempt above it still switches immediately via _dirDoSwitch.
    gate_at = SCOREZONE_JS.index("best.score < curEntry.score * _DIR_SWITCH_MARGIN")
    preempt_at = SCOREZONE_JS.index("if (!view[cur] && (anyMineLive || meta[cur]))")
    assert preempt_at < gate_at


def test_pending_survives_payload_inside_countdown():
    assert "_dir.pending.kind === 'score'" in SCOREZONE_JS
    assert "best.gid === _dir.pending.gid" in SCOREZONE_JS


def test_scoring_seqs_count_safeties():
    assert "(parseFloat(sl.def_safety) || 0) > 0" in SCOREZONE_JS


def test_director_hysteresis_js_harness():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for the JS behavioral harness")
    result = subprocess.run(
        [node, str(ROOT / "tests" / "scorezone_director_hysteresis_harness.mjs")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CHECKS PASSED" in result.stdout
