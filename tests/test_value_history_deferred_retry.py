"""Value History deferred-payload failure must be retryable in place.

The chart's data rides the deferred player-details payload, not the core
payload. Its cold build can outlast both automatic attempts (the 30s
small-fetch timeout plus one quiet retry), after which _pmSmallFetch
resolves null. Before this fix that path returned silently: no Value
History block ever appeared and the only recovery was closing and
reopening the modal.

Now: the block renders at first paint with a loading state, a failed
deferred payload lands on the shared compact error + Retry inside the
block, and Retry re-runs just the deferred fetch in place (fresh cache
key, same URL) and patches the result in.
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


# ── Deferred failure lands on a retryable in-section error ─────────────

def test_deferred_failure_routes_to_vh_error_not_silence():
    wrapper = _block(MODAL, "if (_deferredPromise) {", "    })\n    .catch(err => {")
    # The old silent return is gone from the whole file.
    assert "if (!dfd || dfd.error) return;" not in MODAL
    assert "if (!dfd || dfd.error) { _pmVhLoadFailed(); return; }" in wrapper
    assert "} catch (e) { _pmVhLoadFailed(); }" in wrapper
    assert "}).catch(function() { _pmVhLoadFailed(); });" in wrapper


def test_vh_failure_paints_compact_error_with_retry():
    block = _block(MODAL, "function _pmVhLoadFailed()", "function _pmRetryVhDeferred()")
    assert "_pmEnsureVhBlock()" in block
    assert "chartDiv.setAttribute('data-vh-failed', '1');" in block
    assert "chartDiv.removeAttribute('data-vh-pending');" in block
    assert ("window.brErrorState(chartDiv, 'Could not load value history.', "
            "_pmRetryVhDeferred, { compact: true })") in block


# ── Retry re-runs the deferred fetch in place ───────────────────────────

def test_retry_refetches_deferred_with_fresh_key_and_patches():
    block = _block(MODAL, "function _pmRetryVhDeferred()", "// Breakout tab reveal")
    # Fresh key per attempt: the original key caches the null failure.
    assert "_deferredKey + ':manual' + _vhManualRetries" in block
    assert "_detailsDescriptor.url + '&deferred=1', 30000" in block
    # Success patches in place; another failure re-lands on the error.
    assert "_pmPatchDeferred(dfd);" in block
    assert "if (!dfd || dfd.error) { _pmVhLoadFailed(); return; }" in block
    # The retry never closes/reopens the modal (the old #2714-era bug).
    assert "closePlayerModal" not in block
    assert "openPlayerModal(" not in block


# ── A settled payload clears the pending/failed state ──────────────────

def test_patch_clears_flags_and_draws_empty_note_when_no_history():
    block = _block(MODAL, "var _vhAny =", "// Playoff schedule card")
    assert "_vhSettledDiv.removeAttribute('data-vh-pending');" in block
    assert "_vhSettledDiv.removeAttribute('data-vh-failed');" in block
    # Settled-but-empty still replaces the loading state, via the renderer.
    assert "else if (_vhSettledDiv)" in block
    assert "_pmRenderValueHistoryChart(data);" in block


def test_ensure_block_inserts_ahead_of_adp_block():
    block = _block(MODAL, "function _pmEnsureVhBlock()", "function _pmPatchDeferred(dfd)")
    assert "_valueHistoryBlockHTML(true)" in block
    assert "_mainCol.insertBefore(_wrap.firstElementChild, _adpEl)" in block
