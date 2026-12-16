"""Modal compare must not render player 1's Start/Sit tab from the slim payload.

Regression test: the player modal opens its player with slim=1, and the
server leaves stats.start_sit / start_score empty on slim payloads by
design (the modal's own strip lazy-loads its data). The in-modal compare
picker passed that slim object straight into openComparisonView as player
1 while fetching player 2 with the full non-slim URL, so player 1's
Start/Sit tab showed all dashes (Bryce Young vs C.J. Stroud, 2026-12-16:
only Value and the season-PPG fallback on the "L4 PPG" row survived).

The fix upgrades player 1 through _cmpEnsureFullDetails (full payload via
_cmpPlayerDetailsUrl, slim object as the fallback on failure) at every
modal compare entry point: search pick, tier-average chip, search-result
baseline, and the self-compare button.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _app_js() -> str:
    return (ROOT / "static" / "app.js").read_text(encoding="utf-8")


def test_modal_compare_never_passes_slim_player1_directly():
    src = _app_js()
    # The bug pattern: player 1 handed to the compare view un-upgraded.
    assert "openComparisonView(player1Data" not in src
    # Every modal entry point routes through the upgrading wrapper.
    search = src[src.index("function openCompareSearch"):]
    search = search[:search.index("function _cmpLeagueParams")]
    assert "_openCompare(p2Data)" in search        # search pick
    assert "_openCompare(b)" in search             # tier chip + result baseline
    assert "_openCompare(null, true)" in search    # self-compare button


def test_modal_open_path_stays_slim():
    # The fix is compare-side only: the modal still opens fast with slim=1
    # and the server slim contract is untouched.
    modal = (ROOT / "static" / "player_modal.js").read_text(encoding="utf-8")
    assert "q.set('slim', '1')" in modal


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_cmp_ensure_full_details_upgrades_slim_and_falls_back():
    src = _app_js()
    start = src.index("function _cmpNeedsFullDetails")
    end = src.index("function _cmpPlayersSearchUrl", start)
    block = src[start:end]

    harness = """
const FULL = {player_id: '9228', name: 'Bryce Young', stats: {
  start_score: 22.7, start_score_pct: 93,
  start_sit: {proj_pts: 19.6, last4_ppg: 21.4}}};
const SLIM = {player_id: '9228', name: 'Bryce Young', stats: {
  start_score: null, start_score_pct: null, start_sit: null,
  value: 181, ppg: 17.3}};
let fetchCalls = [];
let fetchBehavior = () => Promise.resolve(
  {ok: true, json: () => Promise.resolve(FULL)});
function _cmpIsBaseline(pid) { return String(pid || '').startsWith('avg-'); }
function _cmpPlayerDetailsUrl(pid) { return '/api/player-details/' + pid + '?full=1'; }
function fetch(url) { fetchCalls.push(url); return fetchBehavior(url); }
""" + block + """
(async () => {
  const assert = (cond, msg) => { if (!cond) throw new Error(msg); };
  assert(_cmpNeedsFullDetails(SLIM) === true, 'slim player needs full details');
  assert(_cmpNeedsFullDetails(FULL) === false, 'full player does not refetch');
  assert(_cmpNeedsFullDetails(null) === false, 'null is safe');
  assert(_cmpNeedsFullDetails({player_id: 'avg-QB-1', stats: {}}) === false,
    'tier baselines are synthetic and never fetched');

  const upgraded = await _cmpEnsureFullDetails(SLIM);
  assert(upgraded === FULL, 'slim player upgrades to the full payload');
  assert(fetchCalls.length === 1 && fetchCalls[0].includes('9228'),
    'upgrade fetches the compare URL for player 1');

  fetchCalls = [];
  const same = await _cmpEnsureFullDetails(FULL);
  assert(same === FULL && fetchCalls.length === 0, 'full player is not refetched');

  fetchBehavior = () => Promise.reject(new Error('network down'));
  const fallback = await _cmpEnsureFullDetails(SLIM);
  assert(fallback === SLIM, 'fetch failure falls back to the slim object');

  fetchBehavior = () => Promise.resolve({ok: false, json: () => Promise.resolve({})});
  const fallback2 = await _cmpEnsureFullDetails(SLIM);
  assert(fallback2 === SLIM, 'HTTP error falls back to the slim object');

  console.log('PASS');
})().catch(e => { console.error(e.message); process.exit(1); });
"""
    proc = subprocess.run(
        ["node", "-e", harness], capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "PASS" in proc.stdout
