"""League switch must land on that league's current page and data.

Grades and Teams panels are now peer-relative / lazy-loaded. Switching rooms
used to keep a last-segment allowlist (dropping /draft and /draft/history) and
navigate into a prewarmed DASHBOARD_CACHE snapshot of the destination. These
tests lock the shipped JS/server contract:

  * ``navigateToLeague`` POSTs ``/api/refresh-league`` for Sleeper/Yahoo
    destinations, then navigates. ESPN skips that wait and navigates
    immediately. Nested paths after the league id are preserved.
  * ``api_refresh_league`` drops ``_DRAFT_GRADES_CACHE`` entries for that room.
  * Teams lazy loaders re-read ``window.__teamsCfg`` when the league identity
    changes so they do not keep serving the previous room's flags/data.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_APP_JS = _ROOT / "static" / "app.js"
_TEAMS_JS = _ROOT / "static" / "teams.js"
_ADMIN = (_ROOT / "routes" / "internal_bp.py").read_text(encoding="utf-8")

_NAV_RE = re.compile(
    r"function navigateToLeague\(leagueId, platform, season\) \{.*?"
    r"\}\n\n    // Top-bar league chip",
    re.DOTALL,
)


def _extract_navigate() -> str:
    src = _APP_JS.read_text(encoding="utf-8")
    m = _NAV_RE.search(src)
    assert m, "could not locate navigateToLeague() in static/app.js"
    return m.group(0).rsplit("\n\n    // Top-bar league chip", 1)[0]


def test_navigate_to_league_refreshes_destination_and_keeps_page():
    src = _extract_navigate()
    assert "/api/refresh-league" in src
    assert "pathParts.slice(3)" in src
    assert "pageParts.join('/')" in src
    assert "window.location.href = dest" in src
    # ESPN skips the refresh wait — it was the slow switch path.
    assert "=== 'espn'" in src or '=== "espn"' in src
    # Do not fall back to a last-segment allowlist that drops /draft.
    assert "leaguePages" not in src
    assert "lastSegment" not in src


def test_refresh_league_drops_draft_grades_cache():
    fn = _ADMIN[_ADMIN.index("def api_refresh_league") :]
    fn = fn[: fn.index("def api_flush_value_cache")]
    assert "_DRAFT_GRADES_CACHE" in fn
    assert "league_id" in fn
    # ESPN cache bust must be scoped to the destination league — a global
    # clear_espn_league_caches() wiped every room on the worker.
    # Phase 1: box scores are additionally scoped to the weeks the
    # rebuild will re-fetch (weeks=None when no ctx stash exists).
    assert "clear_espn_league_caches(league_id, season, weeks=_refetch_weeks)" in fn
    assert "clear_espn_league_caches()" not in fn


def test_prewarm_skips_espn_in_switcher_js():
    src = _APP_JS.read_text(encoding="utf-8")
    block = src[src.index("Prewarm the OTHER leagues") : src.index("fillLeagueChromeMenu(leagues)")]
    assert "!== 'espn'" in block or "!== \"espn\"" in block
    assert "/api/prewarm-league" in block


def test_prewarm_league_endpoint_skips_espn():
    fn = _ADMIN[_ADMIN.index("def api_prewarm_league") :]
    fn = fn[: fn.index("def api_refresh_league")]
    assert 'platform == "espn"' in fn
    assert '"skipped"' in fn or "skipped" in fn


def test_teams_loaders_resync_league_cfg():
    src = _TEAMS_JS.read_text(encoding="utf-8")
    assert "function _syncLeagueCfg()" in src
    for name in (
        "loadBtm",
        "loadSos",
        "loadRosterIntel",
    ):
        block = src[src.index("function %s()" % name) :]
        # Scope to this loader's own body: everything up to the next
        # top-level function (4-space indent inside the Teams IIFE).
        # (The old 200-char fallback window broke when loadBtm gained a
        # format-flip guard comment above its _loaded check.)
        nxt = block.find("\n    function ", 1)
        head = block if nxt < 0 else block[:nxt]
        # Each loader must re-read cfg before the lazy-load short-circuit.
        assert "_syncLeagueCfg()" in head, name
        assert head.index("_syncLeagueCfg()") < head.index("if (_loaded.")
    # Draft Grades / Power Rankings tabs were removed from Teams; keep them gone.
    assert "function loadDraft()" not in src
    assert "function loadPowerRankings()" not in src
    assert "draftPanel" not in src
    assert "powerRankingsPanel" not in src


_CASES = [
    {
        "from": "/sleeper/2026/aaa/draft",
        "to": ["bbb", "espn", "2026"],
        "want_dest": "/espn/2026/bbb/draft",
        "want_league": "bbb",
        "want_platform": "espn",
        "want_refresh": False,
    },
    {
        "from": "/sleeper/2026/aaa/draft/history",
        "to": ["ccc", "sleeper", "2026"],
        "want_dest": "/sleeper/2026/ccc/draft/history",
        "want_league": "ccc",
        "want_platform": "sleeper",
        "want_refresh": True,
    },
    {
        "from": "/sleeper/2026/aaa/teams",
        "to": ["ddd", None, None],
        "want_dest": "/sleeper/2026/ddd/teams",
        "want_league": "ddd",
        "want_platform": "sleeper",
        "want_refresh": True,
    },
    {
        "from": "/sleeper/2026/aaa",
        "to": ["eee", "yahoo", "2025"],
        "want_dest": "/yahoo/2025/eee/dashboard",
        "want_league": "eee",
        "want_platform": "yahoo",
        "want_refresh": True,
    },
]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_navigate_to_league_node_harness():
    harness = r"""
var currentLeagueId = 'aaa';
var currentPlatform = 'sleeper';
var currentSeason = '2026';
var fetches = [];
var locationHref = null;
var window = { location: { pathname: '', href: '' } };
function showFullscreenLoading() {}
function fetch(url, opts) {
  fetches.push({ url: url, opts: opts });
  return { then: function (ok, err) { ok(); return { then: function () {} }; } };
}
"""
    harness += _extract_navigate() + "\n"
    harness += "var cases = " + json.dumps(_CASES) + ";\n"
    harness += r"""
var bad = [];
// navigateToLeague now clears the destination's SW page-cache shell
// before navigating (async, bounded), so the href lands a tick later:
// run the cases sequentially and let each navigation settle first.
(async function () {
for (var ci = 0; ci < cases.length; ci++) {
  var c = cases[ci];
  fetches = [];
  locationHref = null;
  window.location.pathname = c.from;
  window.location.href = '';
  navigateToLeague(c.to[0], c.to[1], c.to[2]);
  await new Promise(function (r) { setTimeout(r, 30); });
  if (c.want_refresh) {
    if (fetches.length !== 1 || fetches[0].url !== '/api/refresh-league') {
      bad.push(c.from + ' missing refresh-league fetch');
      continue;
    }
    var body = JSON.parse(fetches[0].opts.body);
    if (String(body.league_id) !== String(c.want_league)) {
      bad.push(c.from + ' refresh league_id=' + body.league_id + ' want ' + c.want_league);
    }
    if (String(body.platform) !== String(c.want_platform)) {
      bad.push(c.from + ' refresh platform=' + body.platform + ' want ' + c.want_platform);
    }
  } else if (fetches.length) {
    bad.push(c.from + ' should skip refresh-league, got ' + fetches.length);
  }
  if (window.location.href !== c.want_dest) {
    bad.push(c.from + ' dest=' + window.location.href + ' want ' + c.want_dest);
  }
}
// Same-league is a no-op (no fetch, no navigation).
fetches = [];
window.location.pathname = '/sleeper/2026/aaa/draft';
window.location.href = '';
navigateToLeague('aaa', 'sleeper', '2026');
if (fetches.length || window.location.href) {
  bad.push('same-league switch should be a no-op');
}
if (bad.length) { console.error(bad.join('\n')); process.exit(1); }
process.exit(0);
})();
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "league_switch_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True)
    assert res.returncode == 0, "navigateToLeague mismatches:\n" + (res.stderr or res.stdout)
