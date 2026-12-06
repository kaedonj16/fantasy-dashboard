"""Penalty line on ScoreZone play cards.

The foul is parsed ONCE, server-side, from the booth text the providers
already append to the play (utils.scorezone._penalties_from_text), into a
clean ``penalty`` field on every row of the play; the feed card renders
one line per foul under the play description with the field board's own
flag treatment. Fixtures below are shaped from REAL captured ESPN
summary payloads / live booth lines quoted in the existing ScoreZone
regression tests (event 401873087 capture in test_scorezone_director.py;
the 2026-11-15 HOU@TEN and 2026-11-29 LV@CLE live lines) -- no invented
payload fields: ESPN play objects carry no structured penalty field,
the clause lives in ``text`` and nowhere else.
"""
import json
import pathlib
import shutil
import subprocess

import pytest

from utils.scorezone_alt_pbp import (
    extract_espn_pbp_plays,
    extract_sleeper_pbp_plays,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _payload(text, *, drive_team="ATL", ptype="Pass", scoring=False,
             start=None, end=None):
    play = {
        "id": "p1", "sequenceNumber": "100",
        "text": text,
        "type": {"text": ptype},
        "scoringPlay": scoring,
        "period": {"number": 3}, "clock": {"displayValue": "7:22"},
        "start": start or {"down": 2, "distance": 9,
                           "possessionText": "DET 28"},
        "end": end or {"possessionText": "DET 28"},
    }
    return {"gamepackageJSON": {"drives": {"previous": [
        {"team": {"abbreviation": drive_team}, "plays": [play]},
    ]}}}


# ── ESPN: the foul clause is in the text, and only in the text ──────────

def test_espn_dpi_no_play_row_carries_the_penalty():
    # Kaedon's example shape (2026-12-06): an incomplete pass erased by an
    # accepted DPI. Real booth shape per test_scorezone_alt_pbp.py.
    rows = extract_espn_pbp_plays(
        _payload(
            "J.Brissett pass incomplete deep right to Mi.Wilson "
            "PENALTY on LAC-D.Jackson, Defensive Pass Interference, "
            "23 yards, enforced at ARZ 45 - No Play.",
            drive_team="ARI",
        ),
        "20260909_ARI@LAC",
        name_to_pid={"jacoby brissett": "qb", "michael wilson": "wr"},
        player_meta_by_pid={
            "qb": {"name": "Jacoby Brissett", "team": "ARI"},
            "wr": {"name": "Michael Wilson", "team": "ARI"},
        },
    )
    assert len(rows) == 1
    assert rows[0]["is_no_play"] is True
    assert rows[0]["penalty"] == [{
        "team": "LAC", "foul": "Defensive Pass Interference",
        "yards": 23, "state": "accepted",
    }]


def test_espn_standalone_penalty_type_play_carries_the_penalty():
    # Captured live from event 401873087 (2026-11-29, see
    # test_scorezone_director.py): a false start is its OWN play entry
    # with type {"id": "8", "text": "Penalty"}.
    payload = {"drives": {"previous": [{
        "id": "4018730871",
        "team": {"id": "4", "abbreviation": "CIN"},
        "plays": [{
            "id": "40187308763", "sequenceNumber": "6300",
            "text": "PENALTY on CIN-D.Fairchild, False Start, 5 yards, "
                    "enforced at CIN 28 - No Play.",
            "type": {"id": "8", "text": "Penalty"},
            "scoringPlay": False,
            "clock": {"displayValue": "14:54"},
            "period": {"number": 1},
            "start": {"down": 1, "distance": 10,
                      "possessionText": "CIN 28"},
            "end": {"possessionText": "CIN 23"},
        }],
    }]}}
    rows = extract_espn_pbp_plays(payload, "20261129_CIN@NO")
    assert len(rows) == 1
    assert rows[0]["penalty"] == [{
        "team": "CIN", "foul": "False Start", "yards": 5,
        "state": "accepted",
    }]


def test_espn_declined_penalty_rides_every_row_of_a_td_play():
    # HOU live line, 2026-11-15 (test_scorezone_push_dedupe.py): the TD
    # stands, the appended foul was declined. Every emitted row shares
    # the play's base, so every row carries the same penalty list.
    rows = extract_espn_pbp_plays(
        _payload(
            "(Shotgun) C.Stroud pass short right to D.Schultz for "
            "11 yards, TOUCHDOWN. PENALTY on HOU-N.Collins, "
            "Illegal Formation, 5 yards, declined.",
            drive_team="HOU", scoring=True,
        ),
        "20251115_HOU@TEN",
        name_to_pid={"c.j. stroud": "qb1", "dalton schultz": "te1",
                     "nico collins": "wr1"},
        player_meta_by_pid={
            "qb1": {"name": "C.J. Stroud", "team": "HOU"},
            "te1": {"name": "Dalton Schultz", "team": "HOU"},
            "wr1": {"name": "Nico Collins", "team": "HOU"},
        },
    )
    assert rows
    for r in rows:
        assert r["penalty"] == [{
            "team": "HOU", "foul": "Illegal Formation", "yards": 5,
            "state": "declined",
        }]


def test_espn_enforced_foul_on_a_counting_play_is_accepted():
    rows = extract_espn_pbp_plays(
        _payload(
            "M.Penix pass incomplete short middle [L.Van Ness]."
            "PENALTY on ATL-M.Penix, Intentional Grounding, 10 yards, "
            "enforced at ATL 35.",
            drive_team="ATL",
        ),
        "20260909_GB@ATL",
        name_to_pid={"michael penix": "qb9"},
        player_meta_by_pid={"qb9": {"name": "Michael Penix",
                                    "team": "ATL"}},
    )
    assert rows
    for r in rows:
        assert r["penalty"] == [{
            "team": "ATL", "foul": "Intentional Grounding",
            "yards": 10, "state": "accepted",
        }]


def test_espn_clean_play_has_no_penalty_field():
    rows = extract_espn_pbp_plays(
        _payload(
            "J.Love pass short right to M.Golden for 15 yards, TOUCHDOWN.",
            drive_team="GB", scoring=True,
        ),
        "20260909_GB@ATL",
        name_to_pid={"jordan love": "qb7", "matthew golden": "wr7"},
        player_meta_by_pid={
            "qb7": {"name": "Jordan Love", "team": "GB"},
            "wr7": {"name": "Matthew Golden", "team": "GB"},
        },
    )
    assert rows
    for r in rows:
        assert "penalty" not in r


def test_espn_reversed_punt_keeps_only_the_corrected_ruling():
    # LAC vs KC, Week 6 2026-10-18 live line (test_scorezone_alt_pbp.py):
    # the combined text first says "enforced", the post-review restated
    # segment says "declined" -- the corrected ruling is the only one
    # the card may show.
    text = (
        "(4:34) J.Scott punts 35 yards to LAC 37, Center-J.Harris. "
        "N.Remigio to LAC 41 for -4 yards (T.Dye). "
        "FUMBLES (T.Dye), recovered by KC-Ca.Jones at LAC 41. "
        "PENALTY on KC-J.Briningstool, Illegal Block Above the Waist, "
        "10 yards, enforced at LAC 41. "
        "Los Angeles Chargers challenged the loose ball recovery "
        "ruling, and the play was REVERSED. "
        "J.Scott punts 35 yards to LAC 37, Center-J.Harris. "
        "N.Remigio to LAC 41 for -4 yards (T.Dye). "
        "FUMBLES (T.Dye), RECOVERED by LAC-C.Murphy at LAC 41. "
        "Penalty on KC-J.Briningstool, Illegal Block Above the Waist, "
        "declined."
    )
    rows = extract_espn_pbp_plays(
        _payload(text, drive_team="KC", ptype="Punt"),
        "20261018_KC@LAC", name_to_pid={}, player_meta_by_pid={},
        team_to_def_pid={},
    )
    assert rows
    for r in rows:
        assert r["penalty"] == [{
            "team": "KC", "foul": "Illegal Block Above the Waist",
            "yards": None, "state": "declined",
        }]


def test_espn_kickoff_out_of_bounds_penalty_rides_the_kick_row():
    # LV@CLE 2026-11-29 live line (test_scorezone_punt_kickoff.py).
    rows = extract_espn_pbp_plays(
        _payload(
            "M.Gay kicks 63 yards from LV 35 to CLV 2, out of bounds."
            "PENALTY on LV-M.Gay, Kickoff Out of Bounds, 0 yards, "
            "enforced at CLV 40.",
            drive_team="CLE", ptype="Kickoff",
            end={"possessionText": "CLE 40"},
        ),
        "20261129_LV@CLE", name_to_pid={}, player_meta_by_pid={},
        team_to_def_pid={},
    )
    kicks = [p for p in rows if p.get("play_kind")]
    assert len(kicks) == 1
    assert kicks[0]["penalty"] == [{
        "team": "LV", "foul": "Kickoff Out of Bounds", "yards": 0,
        "state": "accepted",
    }]


# ── Sleeper fallback: same field, its own clause shape ──────────────────

def test_sleeper_foul_behind_the_team_hyphen():
    # Sleeper booth shape (test_scorezone_pbp_correctness.py): the foul
    # rides behind the team hyphen, with no yards and no stated ruling,
    # so the state stays empty rather than guessed.
    rows = extract_sleeper_pbp_plays(
        [{"play": "D.Maye pass complete to M.Hollins for 19 yards. "
                  "PENALTY on NE-Offensive Holding. No Play.",
          "play_id": "s1"}],
        "20260909_NE@SEA",
        name_to_pid={"drake maye": "qb2", "mack hollins": "wr2"},
    )
    assert rows
    for r in rows:
        assert r["penalty"] == [{
            "team": "NE", "foul": "Offensive Holding", "yards": None,
            "state": "",
        }]


def test_sleeper_team_only_clause_has_no_penalty_field():
    # "PENALTY on NE." names no foul -- nothing honest to display.
    rows = extract_sleeper_pbp_plays(
        [{"play": "(Shotgun) D.Maye pass incomplete. "
                  "PENALTY on NE. No Play.",
          "play_id": "s2"}],
        "20260909_NE@SEA",
        name_to_pid={"drake maye": "qb2"},
    )
    for r in rows:
        assert "penalty" not in r


# ── Feed rendering (Node harness over the real shipped functions) ──────

needs_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js not available")

FEED_PRELUDE = r"""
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
const FN_NAMES = ['_esc', '_n', '_quarterNumber', '_clockSecs', '_kickoffEpoch',
  '_playWallTime', '_stableString', '_contributionCompare', '_name', '_pos',
  '_team', '_rosterOf', '_ownerName', '_leagueOfRid', '_pidFromPlayName', '_nflPlayKey',
  '_contributionKey', '_contributionDataChanged', '_getNullifiedDesc',
  '_selectPrimaryActor', '_improvePlayDesc', '_describe',
  '_kickSyntheticEvent', '_eventsFromPbp', '_isBigPlay',
  '_eventMatches', '_eventHtml', '_fmtQuarter', '_downDist'];
eval(FN_NAMES.map(extract).join('\n') + '\n'
  + FN_NAMES.map(function(n) { return 'globalThis.' + n + ' = ' + n + ';'; }).join('\n'));
const { _esc, _n, _quarterNumber, _clockSecs, _kickoffEpoch, _playWallTime,
  _stableString, _contributionCompare, _name, _pos, _team, _rosterOf, _ownerName,
  _leagueOfRid, _pidFromPlayName, _nflPlayKey, _contributionKey,
  _contributionDataChanged, _getNullifiedDesc, _selectPrimaryActor,
  _improvePlayDesc, _describe,
  _kickSyntheticEvent, _eventsFromPbp, _isBigPlay, _eventMatches,
  _eventHtml, _fmtQuarter, _downDist } = globalThis;

// Stubbed module scope.
var _state = { player_info: {}, matchups: [], games: {} };
var _scope = 'league';
var _filters = { nfl: 'all', rostered: 'all', pos: 'all', stat: 'all' };
var _myTeamOnly = false, _bigPlaysOnly = false, _heroMid = null;
var _openClipKey = null, _openClipSurface = null;
var _pbpGames = {}, _contributionsByKey = {}, _pbpHistory = [];
var _seenContributions = new Set(), _seenPlayIds = new Set();
var _playGroupsByKey = {}, _kickEventsByKey = {};
function _totalPtsForPid(pid, scoring, data) { return 12.5; }
function _lineToPts(line, scoring, pos) { return 1.2; }
function _cumeToFantasyPts(cume, scoring, pos) { return null; }
function _gameLine(pid) { return {}; }
function _heroMatchupPids() { return new Set(); }
function _isInRedZone() { return false; }
function _scoreStrForEvent() { return ''; }
function _cumeLine() { return ''; }
function _secondaryContributors() { return []; }
function _fmtFantasyTotal(v) { return String(v); }
function _fmtFantasyDelta(v) { return String(v); }
var window = {};
"""


def _run_feed(body: str) -> dict:
    script = FEED_PRELUDE + body
    path = ROOT / "tests" / "_pen_line_harness_tmp.mjs"
    path.write_text(script, encoding="utf-8")
    try:
        out = subprocess.check_output(
            ["node", str(path)], text=True, cwd=str(ROOT / "tests")
        )
    finally:
        path.unlink(missing_ok=True)
    return json.loads(out.strip().splitlines()[-1])


@needs_node
def test_feed_card_renders_penalty_line_under_the_description():
    out = _run_feed(r"""
const GID = '20261206_DET@ATL';
function playRow(extra) {
  return Object.assign({
    play_id: 'p1', seq: 40, pid: 'wr1', name: 'Drake London', team: 'ATL',
    quarter: '3', clock: '7:22', down: '2', distance: '9',
    yard_line: 'DET 28',
    play_text: 'A.Dalton pass short right to D.London for 12 yards. '
      + 'PENALTY on DET-A.Cisco, Defensive Holding, 5 yards, '
      + 'enforced at DET 23.',
    stat_line: { rec: 1, rec_yds: 12, targets: 1 }, is_td: false
  }, extra || {});
}
const data = {
  pbp_by_game: { [GID]: [
    playRow({ penalty: [{ team: 'DET', foul: 'Defensive Holding',
      yards: 5, state: 'accepted' }] }),
    playRow({ play_id: 'p2', seq: 41,
      play_text: 'A.Dalton pass short right to D.London for 6 yards.',
      stat_line: { rec: 1, rec_yds: 6, targets: 1 } })
  ]},
  player_info: { wr1: { name: 'Drake London', team: 'ATL', pos: 'WR',
    game_id: GID } },
  games: { [GID]: { game_time_epoch: 1760000000 } },
  scoring: {}
};
const tags = { pidToRoster: {}, my: new Set(), opp: new Set() };
const scFor = function() { return {}; };
const evs = _eventsFromPbp(data, tags, scFor);
const byPlay = {};
evs.forEach(function(e) { byPlay[e.playId] = e; });
const withPen = byPlay[GID + ':p1'], clean = byPlay[GID + ':p2'];
const htmlPen = _eventHtml(withPen, false);
const htmlClean = _eventHtml(clean, false);
console.log(JSON.stringify({
  count: evs.length,
  penField: withPen.penalty || null,
  cleanField: clean.penalty || null,
  hasLine: htmlPen.indexOf('rz-event-penalty') >= 0,
  hasFlag: htmlPen.indexOf('rz-event-penflag') >= 0,
  lineText: htmlPen.indexOf('Defensive Holding, accepted') >= 0,
  afterDesc: htmlPen.indexOf('rz-event-penalty') > htmlPen.indexOf('rz-event-desc'),
  cleanHasLine: htmlClean.indexOf('rz-event-penalty') >= 0
}));
""")
    assert out["count"] == 2
    assert out["penField"] == [{
        "team": "DET", "foul": "Defensive Holding", "yards": 5,
        "state": "accepted",
    }]
    assert out["cleanField"] is None
    assert out["hasLine"] is True
    assert out["hasFlag"] is True
    assert out["lineText"] is True
    assert out["afterDesc"] is True
    assert out["cleanHasLine"] is False


def test_penalty_line_css_uses_the_boards_gold_flag_treatment():
    assert ".rz-event-penalty" in CSS
    block = CSS[CSS.index(".rz-event-penalty"):]
    block = block[:block.index("}", block.index(".rz-event-penflag-cloth"))]
    assert "var(--gold)" in block
    assert ".rz-event-penflag-pole" in block
    assert "var(--text-subtle)" in block
