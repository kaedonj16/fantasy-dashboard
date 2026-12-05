"""Draft Room UI/source guards for ESPN live companion sync."""
from pathlib import Path

from dashboard_services.pages.draft_room_page import build_draft_room_body as _build_room_body

REPO = Path(__file__).resolve().parents[1]
ROOM_JS = (REPO / "static" / "draft_room.js").read_text(encoding="utf-8")
PAGE = (REPO / "dashboard_services" / "pages" / "draft_room_page.py").read_text(encoding="utf-8")
# The .dr-* rules ship in the versioned static/draft_room.css since Batch 2;
# body-reading assertions below read body + stylesheet together.
_ROOM_CSS = (REPO / "static" / "draft_room.css").read_text(encoding="utf-8")
PAGE += _ROOM_CSS


def build_draft_room_body(*args, **kwargs):
    return _build_room_body(*args, **kwargs) + _ROOM_CSS


def test_espn_sync_indicator_and_fallback_markup():
    body = build_draft_room_body("123", 2026, "espn", viewer_user_id="{AAA}", viewer_roster_id="3")
    assert 'id="drEspnSync"' in body
    assert 'id="drEspnFallback"' in body
    assert 'id="drEspnTools"' in body
    assert "ESPN sync needs a hand" in ROOM_JS or "who + ' sync needs a hand'" in ROOM_JS
    assert "Track manually" in ROOM_JS
    assert "showEspnTools({ unavailable: true })" in ROOM_JS
    assert "is-unavailable" in ROOM_JS
    assert "Get Chrome extension" in ROOM_JS
    assert "ESPN Draft · LIVE" in ROOM_JS or "who + ' Draft · LIVE" in ROOM_JS
    assert "ESPN Draft · Sync Unavailable" in ROOM_JS or "who + ' Draft · Sync Unavailable'" in ROOM_JS
    assert "ESPN Draft · Not Started" in ROOM_JS or "who + ' Draft · Not Started'" in ROOM_JS
    assert ".dr-pill-espn" in body
    assert '"viewerRosterId": "3"' in body
    assert '"chromeExtensionZipUrl"' in body


def test_espn_unavailable_uses_single_tools_card():
    """Broken sync folds into one tools card — no stacked warning + helpers."""
    body = build_draft_room_body("123", 2026, "espn", viewer_user_id="{AAA}", viewer_roster_id="3")
    assert "ESPN live sync unavailable" not in ROOM_JS
    assert "Switch to Manual Tracking" not in ROOM_JS
    assert ".dr-espn-tools.is-unavailable" in body
    assert ".dr-espn-tools-actions.is-split" in body
    assert "_onEspnHelperClick" in ROOM_JS
    assert "_espnToolsEl" in ROOM_JS
    assert "Track manually" in ROOM_JS
    # Generic start banners still stack their CTA under copy on phones.
    mobile = body.split("@media (max-width: 640px)")[1].split("@media")[0]
    assert ".dr-start-banner" in mobile
    assert "flex-wrap: wrap" in mobile
    assert "flex: 1 1 100%" in mobile


def test_sim_flag_still_declared():
    """Regression: ESPN relay vars must not drop the mock-draft `sim` flag."""
    assert "var sim = false;" in ROOM_JS
    assert "var simTimer = null;" in ROOM_JS


def test_extension_relay_wired_and_skips_manual_fallback():
    assert "function applyEspnExtensionRelay(detail)" in ROOM_JS
    assert "/api/draft/espn-relay" in ROOM_JS
    assert "brfantasy:espn-draft-relay" in ROOM_JS
    assert "if (_espnExtensionRecentlyActive()) return false;" in ROOM_JS
    assert "_espnRelayActive = true;" in ROOM_JS
    assert "function _relayPlatform(src)" in ROOM_JS
    assert "function _leagueIdsMatch(relayId, cfgId)" in ROOM_JS
    assert "function _mapExtensionPicksRaw(raw)" in ROOM_JS
    assert "function _pullExtensionRelaySnapshot(forceReplay)" in ROOM_JS
    assert "function _listenBrFantasy(name, fn)" in ROOM_JS
    assert "function _dispatchBrFantasy(name, detail)" in ROOM_JS
    assert "_pullExtensionRelaySnapshot()" in ROOM_JS
    assert "function reconnectExtensionSync(" in ROOM_JS
    assert 'id="drEspnReconnect"' in PAGE
    assert "drEspnReconnectTools" in ROOM_JS
    assert "detail.forceReplay" in ROOM_JS
    assert "_reconnectLastAt" in ROOM_JS
    assert "function openEspnMobileSync()" not in ROOM_JS
    assert "drEspnMobileSync" not in ROOM_JS
    assert "/api/draft/espn-relay/token" not in ROOM_JS
    assert "Copy bookmarklet" not in ROOM_JS
    assert "Copy iOS Shortcut JS" not in ROOM_JS
    assert "Mobile Sync" not in ROOM_JS
    assert "dr-msync-title" in PAGE
    assert "dr-msync-ver" in PAGE
    assert "github.com/kaedonj16/fantasy-dashboard/tree/main/extension" not in ROOM_JS
    assert "Extension setup" not in ROOM_JS
    assert "Get Chrome extension" in ROOM_JS
    assert "function openEspnExtensionInstall()" in ROOM_JS
    assert "chromeExtensionZipUrl" in PAGE
    assert "Load unpacked" in ROOM_JS
    assert "Use the BR Fantasy extension" in ROOM_JS
    assert "dr-msync-ver" in ROOM_JS
    assert "1.0.0" in ROOM_JS
    assert "Open Draft Assistant" in ROOM_JS
    assert "dr-espn-tools-body" in PAGE
    assert "dr-espn-tools-kicker" in PAGE
    assert "drEspnToolsDismiss" in ROOM_JS
    assert "Sync ESPN picks automatically" in ROOM_JS or "Sync ' + who + ' picks automatically" in ROOM_JS
    assert "Auto-sync needs a computer" in ROOM_JS
    assert "drEspnManualFromTools" in ROOM_JS
    assert "_espnToolsEl" in ROOM_JS
    assert "credentials: 'same-origin'" in ROOM_JS
    assert "function applyYahooExtensionRelay(detail)" in ROOM_JS
    assert "/api/draft/yahoo-relay" in ROOM_JS
    assert "brfantasy:yahoo-draft-relay" in ROOM_JS
    assert "function isExtLiveSource()" in ROOM_JS


def test_live_detect_requests_espn_sync_flag():
    assert "detectUrl += '&sync=1'" in ROOM_JS
    assert "Live sync currently supports Sleeper, ESPN, and Yahoo leagues." in ROOM_JS
    assert "plat === 'espn' || plat === 'yahoo'" in ROOM_JS or "detectUrl += '&sync=1'" in ROOM_JS


def test_sequential_missing_picks_and_idempotent_apply():
    assert "function applyOneLivePick(p, cap)" in ROOM_JS
    assert "function applyMissingLivePicks(picks)" in ROOM_JS
    assert "function _livePickAllowed(p, cap)" in ROOM_JS
    assert "function _liveCatchUpCap(picks)" in ROOM_JS
    assert "_liveCatchUpCap(picks)" in ROOM_JS.split("function applyLivePicks(picks)")[1].split("function applyOneLivePick")[0]
    assert "_liveCatchUpCap(picks)" in ROOM_JS.split("function applyMissingLivePicks(picks)")[1].split("function liveStatusLabel")[0]
    assert "state.current" in ROOM_JS.split("function _livePickAllowed(p, cap)")[1].split("function applyLivePicks")[0]
    assert "if (state.picks[p.pick_no]) return false;" in ROOM_JS
    assert "if (pid && !p.unresolved) drafted[pid] = true;" in ROOM_JS
    assert "applyMissingLivePicks(d.picks)" in ROOM_JS


def test_mid_draft_connect_catchup_cap_admits_full_snapshot():
    """Connect Live mid-draft must not drip-feed from pick 1 via state.current."""
    import json
    import shutil
    import subprocess

    import pytest

    if shutil.which("node") is None:
        pytest.skip("node not available")

    # Extract the live-pick helpers into a Node sandbox and simulate Connect Live
    # with current=1 while the remote snapshot is already in round 10.
    start = ROOM_JS.index("function livePickIsSelection(p){")
    end = ROOM_JS.index("function liveStatusLabel(s){", start)
    helpers = ROOM_JS[start:end]
    driver = r"""
const helpers = %s;
let state = {
  mode: 'live', isComplete: false, isDrafting: true,
  current: 1, teams: 12, rounds: 15, picks: {}, queue: []
};
let drafted = {};
let lastLivePicks = null;
let justPick = null;
let _boardSig = null;
let keeperSet = [];
const playersById = {};
function valLookup(){ return null; }
function valOf(){ return 0; }
function pickScoreFor(){ return 0; }
function psDisplay(x){ return x; }
function psCtxInvalidate(){}
function refreshPsPool(){}
function invalidateKeeperAdpCache(){}
function isKnownKeeperId(){ return false; }
function _pruneQueueOfDrafted(){
  if (!state || !state.queue) return;
  state.queue = state.queue.filter(function(id){ return !drafted[String(id)]; });
}
eval(helpers);
const remote = [];
for (let i = 1; i <= 109; i++) {
  remote.push({ pick_no: i, player_id: 'p' + i, name: 'Player ' + i, position: 'WR', team: 'KC' });
}
applyLivePicks(remote);
const filled = Object.keys(state.picks).filter(function(k){ return state.picks[k]; }).length;
if (filled !== 109) {
  console.error('expected 109 picks after mid-draft connect, got', filled, 'current', state.current);
  process.exit(1);
}
if (state.current !== 110) {
  console.error('expected current=110 after catch-up, got', state.current);
  process.exit(1);
}
// Future garbage beyond the snapshot max must still be rejected when applied alone.
const rejected = applyOneLivePick({ pick_no: 200, player_id: 'ghost', name: 'Ghost' });
if (rejected) {
  console.error('future pick beyond clock should be rejected');
  process.exit(1);
}
console.log(JSON.stringify({ filled: filled, current: state.current }));
""" % json.dumps(helpers)
    out = subprocess.run(
        ["node", "-e", driver],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert out.returncode == 0, out.stderr + out.stdout
    payload = json.loads(out.stdout.strip())
    assert payload["filled"] == 109
    assert payload["current"] == 110


def test_predraft_placeholder_picks_are_not_applied():
    assert "function livePickIsSelection(p)" in ROOM_JS
    assert "if (!livePickIsSelection(p)) return;" in ROOM_JS
    assert "var remote = (picks || []).slice().filter(function(p){" in ROOM_JS
    assert "livePickIsSelection(p) && _livePickAllowed(p, cap)" in ROOM_JS
    assert "if (state.mode === 'live' && String(state.status) === 'pre_draft' && !state.isComplete) return false;" in ROOM_JS
    assert "var done = _draftComplete();" in ROOM_JS


def test_live_picks_normalize_kicker_and_dst_positions():
    assert "function _normLivePos(pos)" in ROOM_JS
    assert "if (pos === 'PK') return 'K';" in ROOM_JS
    assert "if (pos === 'PK') pos = 'K';" in ROOM_JS
    assert "_normLivePos((meta && meta.position) || p.position)" in ROOM_JS


def test_offline_bar_clears_mobile_dock():
    css = (REPO / "static" / "dashboard.css").read_text(encoding="utf-8")
    app_js = (REPO / "static" / "app.js").read_text(encoding="utf-8")
    assert ".offline-bar {" in css
    assert "z-index: var(--z-toast);" in css.split(".offline-bar {")[1].split("}")[0]
    assert "bottom: calc(var(--dock-safe-bottom) + 20px);" in css
    # Hidden while online: opacity/visibility (not translate-only peek) + [hidden].
    assert "visibility: hidden;" in css.split(".offline-bar {")[1].split(".offline-bar.offline-bar-show")[0]
    assert ".offline-bar[hidden]" in css
    assert "navigator.onLine === false" in app_js
    assert "bar.setAttribute('hidden', '');" in app_js
    assert "bar.classList.add('offline-bar-show');" in app_js


def test_extension_relay_suppresses_rest_fallback():
    """REST picks_observed:false is normal mid-draft — extension mode must not bail early."""
    assert "function _espnExtensionRecentlyActive()" in ROOM_JS
    assert "picks_observed === false && _espnStallPolls >= 3" not in ROOM_JS
    assert "live_detail_present === false && _espnStallPolls >= 3" not in ROOM_JS
    assert "Math.max(parseInt(state.stallPolls, 10) || 8, 24)" in ROOM_JS


def test_auth_errors_do_not_retry_and_fallback_stops_polling():
    assert "d.error === 'auth_denied'" in ROOM_JS
    assert "_espnAuthFailed = true" in ROOM_JS
    assert "function switchEspnToManual()" in ROOM_JS
    assert "state.mode = undefined;" in ROOM_JS
    assert "if (_pollInFlight) return;" in ROOM_JS


def test_refresh_forces_full_reconcile():
    assert "lastLivePicks = null;  // force a full ESPN/Sleeper reconcile on the first poll" in ROOM_JS
    assert "lastLivePicks = null;  // refresh reconcile after the tab was away" in ROOM_JS


def test_sleeper_live_path_still_uses_apply_live_picks():
    assert "applyLivePicks(d.picks);" in ROOM_JS
    assert "ms = 2000;  // active Sleeper draft" in ROOM_JS


def test_poll_interval_uses_espn_payload():
    assert "state.pollIntervalMs" in ROOM_JS
    assert "espnToStart > _START_WINDOW_MS) ms = 60000" in ROOM_JS
