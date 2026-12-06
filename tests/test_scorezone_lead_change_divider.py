"""Lead-change feed entries are slim dividers, not play cards.

The lead-change event used to be built as a normal 'gain' card with
pid '0': the card borrowed pid 0's Sleeper headshot (a random player)
and rendered the play-delta column as a lone "0". Kaedon ruled it
should render as a slim divider row like the punt / kickoff
transitions. These tests run the REAL shipped _eventHtml /
_eventMatches extracted from static/scorezone.js under Node, plus
source contracts on how _detectChanges builds the event.
"""
import json
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")

HARNESS = r"""
import { readFileSync } from 'node:fs';
const SRC = readFileSync(new URL('../static/scorezone.js', import.meta.url), 'utf8');
function extract(name) {
  const marker = 'function ' + name + '(';
  const start = SRC.indexOf(marker);
  if (start < 0) throw new Error('function ' + name + ' not found');
  let depth = 0;
  for (let j = SRC.indexOf('{', start); j < SRC.length; j++) {
    const c = SRC[j];
    if (c === '{') depth++;
    else if (c === '}') { depth--; if (depth === 0) return SRC.slice(start, j + 1); }
  }
  throw new Error('unbalanced braces extracting ' + name);
}
const FN_NAMES = ['_esc', '_isBigPlay', '_eventMatches', '_eventHtml'];
eval(FN_NAMES.map(extract).join('\n')
  + FN_NAMES.map(function(n) { return 'globalThis.' + n + ' = ' + n + ';'; }).join('\n'));
const { _eventMatches, _eventHtml } = globalThis;

var _state = { player_info: {} };
var _scope = 'league';
var _filters = { nfl: 'all', rostered: 'all', pos: 'all', stat: 'all' };
var _myTeamOnly = false, _bigPlaysOnly = false, _heroMid = null;
function _heroMatchupPids() { return null; }

// The exact shape _detectChanges now unshifts on a flip.
const leadEv = {
  pid: '0', name: 'Lead Change', pos: '', nflTeam: '',
  rosterId: 'r2', owner: 'qjames2000', league: 'blackedraw',
  mine: false, opp: true,
  desc: 'Lead change · qjames2000 (16.3 – 15.6)',
  kind: 'transition', transition: true, leadChange: true,
  stats: ['lead_change'], pts: 0, ts: 1, line: '', gameQuarter: '', gameClock: ''
};
// A routine kickoff divider, for contrast.
const kickEv = {
  pid: '', name: '', pos: '', nflTeam: '', rosterId: '', owner: '', league: '',
  mine: false, opp: false, gameId: 'g1',
  desc: 'Kickoff · LAC ball at its 19',
  kind: 'transition', transition: true, stats: [], pts: 0, totalPts: 0
};

const leadHtml = _eventHtml(leadEv, false);
const kickHtml = _eventHtml(kickEv, false);

const out = {};
out.leadHtml = leadHtml;
out.kickHtml = kickHtml;
out.leadPlain = _eventMatches(leadEv);
_filters.stat = 'lead_change';
out.leadUnderLeadFilter = _eventMatches(leadEv);
out.kickUnderLeadFilter = _eventMatches(kickEv);
_filters.stat = 'td';
out.leadUnderTdFilter = _eventMatches(leadEv);
_filters.stat = 'all';
_filters.pos = 'RB';
out.leadUnderPosFilter = _eventMatches(leadEv);
_filters.pos = 'all';
_myTeamOnly = true;
out.leadUnderMine = _eventMatches(leadEv);
_myTeamOnly = false;
_bigPlaysOnly = true;
out.leadUnderBig = _eventMatches(leadEv);
_bigPlaysOnly = false;
_filters.nfl = 'g1';
out.kickUnderOwnGame = _eventMatches(kickEv);
_filters.nfl = 'all';
console.log(JSON.stringify(out));
"""


def _run() -> dict:
    path = ROOT / "tests" / "_lc_divider_harness_tmp.mjs"
    path.write_text(HARNESS, encoding="utf-8")
    try:
        out = subprocess.check_output(
            ["node", str(path)], text=True, cwd=str(ROOT / "tests")
        )
    finally:
        path.unlink(missing_ok=True)
    return json.loads(out.strip().splitlines()[-1])


@needs_node
def test_lead_change_renders_as_divider_not_card():
    out = _run()
    html = out["leadHtml"]
    assert html.startswith('<div class="rz-transition rz-transition-lead">')
    assert "Lead change · qjames2000 (16.3 – 15.6)" in html
    # None of the broken card pieces: no headshot, no delta column, no card.
    assert "rz-event" not in html
    assert "sleepercdn" not in html
    assert "rz-event-delta" not in html


@needs_node
def test_kickoff_divider_unchanged_by_lead_class():
    out = _run()
    assert out["kickHtml"].startswith('<div class="rz-transition">')
    assert "rz-transition-lead" not in out["kickHtml"]
    assert out["kickUnderOwnGame"] is True


@needs_node
def test_lead_divider_filter_behavior():
    out = _run()
    assert out["leadPlain"] is True            # plain stream shows it
    assert out["leadUnderLeadFilter"] is True  # the Lead stat filter finds it
    assert out["kickUnderLeadFilter"] is False  # ...and only it
    assert out["leadUnderTdFilter"] is False
    assert out["leadUnderPosFilter"] is False
    assert out["leadUnderMine"] is False       # dividers are not player cards
    assert out["leadUnderBig"] is False


def test_detect_changes_builds_a_transition_and_alert_keeps_full_sentence():
    block = SCOREZONE_JS.split("var leadDesc =", 1)[1].split(
        "// Major player milestones", 1
    )[0]
    assert "transition: true, leadChange: true" in block
    assert "kind: 'transition'" in block
    assert "desc: 'Lead change · '" in block
    # The Alerts history entry still carries the full sentence.
    assert "desc: leadDesc" in block
    assert "takes the lead" in block


def test_lead_divider_text_can_wrap_on_narrow_phones():
    assert ".rz-transition-lead .rz-transition-text" in CSS
    lead_css = CSS.split(".rz-transition-lead .rz-transition-text", 1)[1][:200]
    assert "white-space: normal" in lead_css
