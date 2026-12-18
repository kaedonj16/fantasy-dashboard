"""Value History chart: its own fetch, independent of the deferred payload.

The chart used to ride the deferred player-details payload, so it waited
on the modal's heaviest build and a deferred failure was the chart's
failure. Now the chart fires its own fetch pair against the standalone
/api/player-value-history endpoint (dynasty + redraft, the pair the
Dynasty/Redraft toggle reads), draws as soon as that lands, and owns its
block's pending/failed state:

- the block renders at first paint with a loading state (#3769),
- a history-fetch failure lands on the compact error + Retry in the
  block, and Retry re-runs just the history fetch (fresh cache key) and
  draws in place without reopening the modal,
- a deferred failure neither blocks nor errors the chart, and a chart
  failure never reaches the deferred patch,
- the deferred patch never draws the chart or overwrites its series
  (no two writers racing); it only still feeds __pmVH, the Trades
  tab's dynasty series,
- a settled-but-empty history still shows the honest no-history note.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODAL = (ROOT / "static" / "player_modal.js").read_text(encoding="utf-8")


def _block(src: str, start_marker: str, end_marker: str) -> str:
    start = src.index(start_marker)
    end = src.index(end_marker, start)
    return src[start:end]


# ── First paint: block exists with a loading state ──────────────────────

def test_block_renders_pending_instead_of_absent():
    assert "const _vhPending = !hasChart;" in MODAL
    block = _block(MODAL, "const _valueHistoryBlockHTML", "const valueHistoryBlock")
    assert "(hasChart || _vhPending || force)" in block
    assert 'data-vh-pending="1"' in block
    assert "Loading value history" in MODAL


def test_renderer_never_paints_empty_note_over_pending_or_failed():
    block = _block(MODAL, "const _vhHasPoint", "if (_vhHasPoint)")
    assert "_vhDiv.getAttribute('data-vh-pending') === '1'" in block
    assert "_vhDiv.getAttribute('data-vh-failed') === '1'" in block


# ── The chart has its own fetch pair ────────────────────────────────────

def test_chart_fires_own_value_history_fetch_pair():
    block = _block(MODAL, "const _vhBaseUrl",
                   "const _vhPromise = _pmFetchVhPair('');")
    assert "'/api/player-value-history/' + encodeURIComponent(playerId)" in MODAL
    assert "days=365" in block
    assert "league_type=" in block and "league_size=" in block
    # Both formats: the toggle reads the redraft series off the same pair.
    assert "'&scoring_type=redraft'" in block
    assert "pair[0]" in block and "pair[1]" in block
    # Fired at modal open, in parallel with core/deferred.
    assert "const _vhPromise = _pmFetchVhPair('');" in MODAL


def test_history_settle_draws_and_clears_flags():
    block = _block(MODAL, "function _pmApplyVhHistory(pair)",
                   "if (_vhPromise) {")
    assert "data.value_history = pair.dynasty" in block
    assert "data.value_history_redraft = pair.redraft" in block
    assert "data.pmScoringType = pmScoringType" in block
    assert "_vhDiv.removeAttribute('data-vh-pending');" in block
    assert "_vhDiv.removeAttribute('data-vh-failed');" in block
    # Settled-but-empty still goes through the renderer (honest note).
    assert "_pmRenderValueHistoryChart(data);" in block


# ── Independence: deferred and chart never block or error each other ────

def test_deferred_failure_does_not_touch_chart():
    wrapper = _block(MODAL, "if (_deferredPromise) {", "    })\n    .catch(err => {")
    assert "if (!dfd || dfd.error) return;" in wrapper
    assert "_pmVhLoadFailed" not in wrapper


def test_deferred_patch_never_draws_chart_or_overwrites_series():
    block = _block(MODAL, "function _pmPatchDeferred(dfd)",
                   "// Playoff schedule card")
    assert "_pmRenderValueHistoryChart" not in block
    assert "data.value_history = dfd" not in block
    assert "data.value_history_redraft = dfd" not in block
    # __pmVH (Trades tab) still gets the deferred dynasty series.
    assert "hist: dfd.value_history" in block


def test_history_failure_routes_to_vh_error():
    block = _block(MODAL, "if (_vhPromise) {", "      // Breakout tab reveal")
    assert "if (!pair) { _pmVhLoadFailed(); return; }" in block
    assert "_pmApplyVhHistory(pair);" in block
    assert "}).catch(function () { _pmVhLoadFailed(); });" in block


# ── Failure paints the compact error; Retry re-runs the history fetch ───

def test_vh_failure_paints_compact_error_with_retry():
    block = _block(MODAL, "function _pmVhLoadFailed()", "function _pmRetryVhHistory()")
    assert "_pmEnsureVhBlock()" in block
    assert "chartDiv.setAttribute('data-vh-failed', '1');" in block
    assert "chartDiv.removeAttribute('data-vh-pending');" in block
    assert ("window.brErrorState(chartDiv, 'Could not load value history.', "
            "_pmRetryVhHistory, { compact: true })") in block


def test_retry_refetches_history_with_fresh_key_and_draws_in_place():
    block = _block(MODAL, "function _pmRetryVhHistory()", "// The chart's own fetch settling")
    # Fresh key per attempt: the original key caches the null failure.
    assert "_pmFetchVhPair(':manual' + _vhManualRetries)" in block
    # Success draws in place; another failure re-lands on the error.
    assert "_pmApplyVhHistory(pair);" in block
    assert "if (!pair) { _pmVhLoadFailed(); return; }" in block
    # The retry never re-runs the deferred fetch and never reopen the modal.
    assert "deferred=1" not in block
    assert "closePlayerModal" not in block
    assert "openPlayerModal(" not in block


def test_ensure_block_inserts_ahead_of_adp_block():
    block = _block(MODAL, "function _pmEnsureVhBlock()", "function _pmPatchDeferred(dfd)")
    assert "_valueHistoryBlockHTML(true)" in block
    assert "_mainCol.insertBefore(_wrap.firstElementChild, _adpEl)" in block
