"""ScoreZone Moments: any play with a video is a Moment (Kaedon, 2026-11-30).

The rail used to require a TD, 4+ points, or a turnover on top of the
clip; that play-size gate is gone. The clip-fields requirement and the
feed-scope filter stay. The behavioral side lives in
tests/scorezone_moments_any_clip_harness.mjs, which runs the real
shipped rail builder against fixture feed events.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")


def _rail_fn():
    start = SCOREZONE_JS.index("function _momentsRailHtml")
    end = SCOREZONE_JS.index("function _dynAfterRender")
    return SCOREZONE_JS[start:end]


def test_rail_has_no_play_size_gate():
    rail = _rail_fn()
    # The old gate (TD kind, 4+ points, turnover wording) is gone.
    assert "ev.kind === 'td'" not in rail
    assert "(ev.pts || 0) >= 4" not in rail
    assert "isTurnover" not in rail


def test_rail_still_requires_clip_fields():
    rail = _rail_fn()
    # A card still requires the feed's clip contract; a tweet-matched
    # play whose video is still processing counts via its tweet id.
    assert "ev.clipTweetId || ev.clipVideoUrl || ev.clipPosterUrl" in rail


def test_rail_still_respects_feed_scope():
    rail = _rail_fn()
    # Moments filters with the feed's scope (Kaedon's 2026-11-15 rule):
    # My Team shows only his players' moments.
    assert "_eventMatches(ev)" in rail


def test_rail_cap_and_dedupe_unchanged():
    rail = _rail_fn()
    assert "items.length >= 10" in rail
    assert "seen[k]" in rail


def test_moments_any_clip_harness_passes():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for the JS moments harness")
    harness = ROOT / "tests" / "scorezone_moments_any_clip_harness.mjs"
    proc = subprocess.run(
        [node, str(harness)], capture_output=True, text=True, cwd=str(ROOT)
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
