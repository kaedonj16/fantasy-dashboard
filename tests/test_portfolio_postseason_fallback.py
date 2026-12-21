"""Postseason strip fallback (2026-12-21).

The #3895 postseason card treatments gate on SUMMARY fields
(postseason_kind / playoffs_started / playoff_seed) served from the
Postgres summary cache. Two failure modes stranded them:

- a summary built by pre-#3895 code (or while the playoff sim was
  cold) has no postseason_kind at all, so the strip's render gate
  never opened even though the brackets were decided;
- a cold-sim rebuild could re-store that field-less summary as
  ready/fresh, locking the old look in for another TTL.

Fixes pinned here:

- playoff_state_for_ctx marks postseason_unknown when the sim is
  cold or no bracket can be read, and _cached_summary_fresh treats a
  marked summary as needing rebuild (it still serves stale);
- the matchup payload's fresh postseason object (same
  postseason_card_info source) now also carries ``eliminated``, and
  the client's poEffectiveData maps it onto the summary fields when
  the summary lacks a kind, so renderPoStrip renders the strip.
"""
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from dashboard_services import portfolio_board as pb  # noqa: E402


# ── playoff_state_for_ctx: unknown vs known ─────────────────────────


def _started(rows, current_week=0, playoff_week_start=None):
    if rows and (rows[0] or {}).get("is_complete"):
        return True
    return bool(playoff_week_start and current_week
                and current_week >= playoff_week_start)


def _install_app(monkeypatch, rows, champ=()):
    fake = SimpleNamespace(
        _playoff_sim_cached=lambda ctx, platform, block=False: rows,
        _championship_sim_cached=lambda ctx, platform, prows: list(champ),
        _playoffs_started=_started,
    )
    monkeypatch.setitem(sys.modules, "app", fake)


def _ctx(**over):
    ctx = {
        "league_id": "L1",
        "season": 2026,
        "current_week": 15,
        "league_settings": {"playoff_week_start": 15, "playoff_teams": 6},
        "rosters": [],
    }
    ctx.update(over)
    return ctx


def test_cold_sim_marks_postseason_unknown(monkeypatch):
    # No sim rows: the read backgrounds the build and every postseason
    # field is undetermined. The state must say so instead of letting
    # the defaults pose as a final "no postseason".
    _install_app(monkeypatch, [])
    out = pb.playoff_state_for_ctx(_ctx(), "sleeper", "3")
    assert out["postseason_unknown"] is True
    assert out["postseason_kind"] is None
    assert out["playoffs_started"] is False


def test_warm_sim_preseason_playoffs_is_known(monkeypatch):
    # Sim rows present and the playoffs have not started: kind None is
    # a REAL answer (regular season), not an unknown.
    rows = [{"roster_id": "3", "playoff_pct": 42.0}]
    _install_app(monkeypatch, rows)
    out = pb.playoff_state_for_ctx(_ctx(current_week=10), "sleeper", "3")
    assert out["playoffs_started"] is False
    assert out["postseason_unknown"] is False


def test_started_but_no_bracket_readable_marks_unknown(monkeypatch):
    # Playoffs started per the sim, but both bracket reads come back
    # empty: the card state is undetermined, not "no postseason".
    rows = [{"roster_id": "3", "playoff_pct": 100.0, "is_complete": True}]
    _install_app(monkeypatch, rows)
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket",
        lambda platform, league_id, kind, season: [],
    )
    out = pb.playoff_state_for_ctx(_ctx(), "sleeper", "3")
    assert out["playoffs_started"] is True
    assert out["postseason_kind"] is None
    assert out["postseason_unknown"] is True


def test_team_absent_from_loaded_brackets_is_known(monkeypatch):
    # Brackets DID load and the team is in neither: a known state
    # (their postseason is the toilet path / nothing), never unknown.
    rows = [{"roster_id": "3", "playoff_pct": 100.0, "is_complete": True}]
    _install_app(monkeypatch, rows)
    winners = [
        {"r": 1, "m": 1, "t1": 1, "t2": 4, "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 2, "t2": 5, "w": None, "l": None},
    ]
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket",
        lambda platform, league_id, kind, season: winners if kind == "winners" else [],
    )
    out = pb.playoff_state_for_ctx(_ctx(), "sleeper", "3")
    assert out["playoffs_started"] is True
    assert out["postseason_unknown"] is False


# ── SWR freshness: the unknown marker is never final ────────────────


def _fresh_summary(**over):
    from datetime import datetime, timezone
    summary = {"state": "ready", "record": "8-6",
               "generated_at": datetime.now(timezone.utc).isoformat()}
    summary.update(over)
    return summary


def test_unknown_summary_is_never_fresh(offline_client):
    import routes.user_pages_bp as pages
    assert pages._cached_summary_fresh(
        _fresh_summary(postseason_unknown=True), 3600) is False
    # Control: the same summary without the marker IS fresh, and a
    # legacy entry with no marker key at all stays fresh too.
    assert pages._cached_summary_fresh(_fresh_summary(), 3600) is True
    assert pages._cached_summary_fresh(
        _fresh_summary(postseason_unknown=False), 3600) is True


def test_summary_build_passes_unknown_marker_through():
    # build_league_summary must carry the marker into the stored
    # summary, or the SWR layer can never see it.
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1]
           / "dashboard_services" / "portfolio_summary.py").read_text()
    assert 'postseason_unknown=bool(_pstate.get("postseason_unknown"))' in src


# ── Matchup payload carries eliminated for the client mapping ───────


def test_matchup_postseason_payload_includes_eliminated():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1]
           / "routes" / "user_pages_bp.py").read_text()
    assert '"eliminated": bool(info.get("eliminated"))' in src


# ── Client fallback: poEffectiveData + renderPoStrip (node) ─────────


def _extract_js_fn(src, name):
    start = src.index(f"function {name}(")
    depth = 0
    for i in range(src.index("{", start), len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
    raise AssertionError(f"unterminated function {name}")


def test_client_fallback_renders_strip_from_matchup_payload():
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    root = Path(__file__).resolve().parents[1]
    js = (root / "static" / "app.js").read_text(encoding="utf-8")
    fns = "\n".join([
        _extract_js_fn(js, "poEffectiveData"),
        _extract_js_fn(js, "renderPoStrip"),
    ])
    driver = fns + r"""
function makeEl() {
  const el = {
    _kids: {}, textContent: '', className: '', removed: false, _cls: {},
    classList: { toggle: function (n, on) { el._cls[n] = !!on; } },
    setAttribute: function () {},
    querySelector: function (sel) { return el._kids[sel] || null; },
    insertBefore: function (node) { el._strip = node; },
    remove: function () { el.removed = true; },
  };
  return el;
}
function makeStrip() {
  const s = makeEl();
  s._kids['[data-po-strip-txt]'] = makeEl();
  return s;
}
function makeCard(po) {
  const c = makeEl();
  c._pfPoMatchup = po || null;
  c.querySelector = function (sel) {
    return sel === '[data-po-strip]' ? (c._strip || null) : null;
  };
  return c;
}
global.document = { createElement: function () { return makeStrip(); } };

const out = {};
// 1) Summary without the fields + matchup postseason: strip renders.
let summary = { record: '8-6', playoffs_started: false, playoff_alive: null };
let card = makeCard({ kind: 'winners', round: 1, round_label: 'Quarterfinal',
                      is_bye: false, placement: null, eliminated: false, seed: 3 });
let merged = poEffectiveData(card, summary);
out.mergedKind = merged.postseason_kind;
out.mergedSeed = merged.playoff_seed;
out.mergedStarted = merged.playoffs_started;
out.summaryUntouched = !('postseason_kind' in summary);
renderPoStrip(card, merged);
out.stripText = card._strip ? card._strip._kids['[data-po-strip-txt]'].textContent : null;
out.stripCls = card._strip ? card._strip.className : null;
// 2) Bye: gold bye treatment + first-round bye text.
card = makeCard({ kind: 'winners', round: 2, round_label: 'Semifinal',
                  is_bye: true, placement: null, eliminated: false, seed: 1 });
merged = poEffectiveData(card, { record: '11-3' });
renderPoStrip(card, merged);
out.byeText = card._strip._kids['[data-po-strip-txt]'].textContent;
out.byeCls = card._strip.className;
out.byeCardCls = !!card._cls['pf-lg-po-bye'];
// 3) Champion placement.
card = makeCard({ kind: 'winners', round: 3, round_label: 'Final',
                  is_bye: false, placement: 'champion', eliminated: false, seed: 1 });
merged = poEffectiveData(card, { record: '12-2' });
renderPoStrip(card, merged);
out.champText = card._strip._kids['[data-po-strip-txt]'].textContent;
out.champCardCls = !!card._cls['pf-lg-po-champion'];
// 4) Eliminated: alive maps to false, no strip is created.
card = makeCard({ kind: 'winners', round: 1, round_label: 'Quarterfinal',
                  is_bye: false, placement: null, eliminated: true, seed: 6 });
merged = poEffectiveData(card, { record: '8-6' });
out.elimAlive = merged.playoff_alive;
renderPoStrip(card, merged);
out.elimStrip = card._strip ? 'created' : 'none';
// 5) Summary with its own kind stays primary (same object back).
const summary2 = { postseason_kind: 'losers', playoffs_started: true };
card = makeCard({ kind: 'winners', round: 1, round_label: 'Quarterfinal',
                  is_bye: false, placement: null, eliminated: false, seed: 2 });
out.primaryKept = poEffectiveData(card, summary2) === summary2
  && poEffectiveData(card, summary2).postseason_kind === 'losers';
// 6) No stash: data passes through untouched.
out.noStash = poEffectiveData(makeCard(null), summary) === summary;
console.log(JSON.stringify(out));
"""
    res = subprocess.run([node, "-e", driver], capture_output=True,
                         text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout.strip().splitlines()[-1])

    assert out["mergedKind"] == "winners"
    assert out["mergedSeed"] == 3
    assert out["mergedStarted"] is True
    assert out["summaryUntouched"] is True
    assert out["stripText"] == "PLAYOFFS · QUARTERFINAL"
    assert out["stripCls"] == "pf-lg-po-strip"
    assert out["byeText"] == "PLAYOFFS · FIRST-ROUND BYE"
    assert "is-bye" in out["byeCls"]
    assert out["byeCardCls"] is True
    assert out["champText"] == "Champion"
    assert out["champCardCls"] is True
    assert out["elimAlive"] is False
    assert out["elimStrip"] == "none"
    assert out["primaryKept"] is True
    assert out["noStash"] is True


def test_client_wiring_markers():
    from pathlib import Path
    js = (Path(__file__).resolve().parents[1]
          / "static" / "app.js").read_text(encoding="utf-8")
    # applyCard stashes before renderSummary; renderMatchup stashes
    # and re-runs; renderSummary consults the fallback.
    assert "card._pfPoMatchup = payload.matchup.postseason" in js
    assert "_poFbCard._pfPoMatchup = data.postseason" in js
    assert "data = poEffectiveData(card, data);" in js
    # The elim-block swap for a placement the shell rendered as
    # season-over.
    assert "payload.matchup.postseason.placement" in js
    assert "finBlock.replaceWith(slot)" in js
