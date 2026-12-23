"""Parity guard: the browser team-grade composite (static/draft_grade_team.js
teamGradeComposite) and the Python server mirror (utils.draft_grade
dr_team_grade_score) must produce the same raw composite total for identical
inputs. This is the third and last grade mirror (after the curve and the
per-pick formula); pinning it means the Draft Room and Teams-page team letters
can't drift apart.

Skips cleanly when Node isn't available.
"""
import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from utils.draft_grade import dr_team_grade_score

REPO = Path(__file__).resolve().parents[1]
TEAM_JS = REPO / "static" / "draft_grade_team.js"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="node not available"
)

POS = ["QB", "RB", "WR", "TE"]
SLOTS_1QB = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX"]
SLOTS_SF = ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "SF"]
TARGETS = {"QB": 1.7, "RB": 5.45, "WR": 5.8, "TE": 2.05}


def _js_totals(cases):
    # Cases are large, so pass them via a temp file rather than the command line.
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(cases, f)
        cases_path = f.name
    driver = (
        "const {teamGradeComposite} = require(%s);\n"
        "const cases = require(%s);\n"
        "const out = cases.map(c => {\n"
        "  const r = teamGradeComposite(c.picks, c.slots, c.targets, c.numTeams,"
        " c.draftType, c.leaguePpg, c.leagueVal, c.leaguePlayers, c.options || {});\n"
        "  return r ? r.total : null;\n"
        "});\n"
        "process.stdout.write(JSON.stringify(out));\n"
        % (json.dumps(str(TEAM_JS)), json.dumps(cases_path))
    )
    try:
        res = subprocess.run(["node", "-e", driver], capture_output=True, text=True, timeout=30)
    finally:
        Path(cases_path).unlink(missing_ok=True)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def _build_cases():
    rng = random.Random(2024)
    cases = []
    for _ in range(300):
        sf = rng.choice([True, False])
        slots = SLOTS_SF if sf else SLOTS_1QB
        n = rng.randint(4, 22)
        picks = []
        for i in range(n):
            picks.append({
                "id": f"p{i}",
                "pos": rng.choice(POS),
                "ps": rng.choice([None, rng.randint(20, 100)]),
                "pn": rng.randint(1, 260),
                "val": round(rng.uniform(0, 9000), 1),
                "ppg": rng.choice([None, round(rng.uniform(0, 24), 1)]),
            })
        league_ppg = [round(rng.uniform(0, 24), 1) for _ in range(rng.randint(0, 60))]
        league_val = [round(rng.uniform(0, 9000), 1) for _ in range(rng.randint(0, 120))]
        league_players = [{
            "pos": rng.choice(POS),
            "ppg": rng.choice([None, round(rng.uniform(0, 24), 1)]),
            "val": round(rng.uniform(0, 9000), 1),
        } for _ in range(rng.randint(20, 160))]
        options = {}
        if rng.random() < 0.4:
            league_teams = []
            for t in range(rng.randint(2, 4)):
                team = []
                for j in range(rng.randint(3, 10)):
                    team.append({
                        "id": f"t{t}p{j}",
                        "pos": rng.choice(POS),
                        "ps": rng.randint(20, 100),
                        "pn": rng.randint(1, 180),
                        "val": round(rng.uniform(0, 9000), 1),
                        "ppg": round(rng.uniform(4, 22), 1),
                    })
                league_teams.append(team)
            options["leagueTeams"] = league_teams
        if rng.random() < 0.15:
            options["peerStarterPpg"] = round(rng.uniform(8, 20), 2)
            options["peerStarterVal"] = round(rng.uniform(2000, 8000), 1)
        if rng.random() < 0.15:
            options["peerValuePs"] = round(rng.uniform(40, 90), 1)
        cases.append({
            "picks": picks, "slots": slots, "targets": TARGETS,
            "numTeams": rng.choice([10, 12, 14]),
            "draftType": rng.choice(["startup", "redraft"]),
            "leaguePpg": league_ppg, "leagueVal": league_val,
            "leaguePlayers": league_players,
            "options": options,
        })
    return cases


def test_team_grade_composites_match():
    cases = _build_cases()
    js_out = _js_totals(cases)
    mismatches = []
    for c, js in zip(cases, js_out):
        opt = c.get("options") or {}
        py = dr_team_grade_score(
            c["picks"], slots=c["slots"], targets=c["targets"],
            num_teams=c["numTeams"], draft_type=c["draftType"],
            league_ppg_list=c["leaguePpg"], league_val_list=c["leagueVal"],
            league_players=c["leaguePlayers"],
            league_teams=opt.get("leagueTeams"),
            peer_starter_ppg=opt.get("peerStarterPpg"),
            peer_starter_val=opt.get("peerStarterVal"),
            peer_value_ps=opt.get("peerValuePs"),
        )
        if (js is None) != (py is None):
            mismatches.append((js, py))
        elif js is not None and int(js) != int(py):
            mismatches.append((js, py))
    assert not mismatches, f"{len(mismatches)} composite mismatches, first: {mismatches[0]}"


# --- Batch 6B: redraft K/DEF timing deduction (parity + behavior) ---

def _kdef_picks(early_k=0, early_def=0, late_kdef=True):
    # 12-team, 16-round redraft-shaped roster. Core picks spread over
    # rounds 1-14; K/DEF picks placed early (round 5) or late (round 15).
    picks = []
    core = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "RB", "WR", "TE",
            "QB", "RB", "WR", "RB"]
    for i, pos in enumerate(core):
        picks.append({"id": f"c{i}", "pos": pos, "ps": 70, "pn": i * 12 + 1,
                      "val": 4000.0, "ppg": 12.0})
    n = 0
    for _ in range(early_k):
        picks.append({"id": f"ek{n}", "pos": "K", "ps": None, "pn": 4 * 12 + 1,
                      "val": 0.0, "ppg": None}); n += 1
    for _ in range(early_def):
        picks.append({"id": f"ed{n}", "pos": "DEF", "ps": None, "pn": 4 * 12 + 2,
                      "val": 0.0, "ppg": None}); n += 1
    if late_kdef:
        picks.append({"id": "lk", "pos": "K", "ps": None, "pn": 14 * 12 + 1,
                      "val": 0.0, "ppg": None})
        picks.append({"id": "ld", "pos": "DEF", "ps": None, "pn": 15 * 12 + 1,
                      "val": 0.0, "ppg": None})
    return picks


def _score(picks, draft_type="redraft", **kw):
    return dr_team_grade_score(
        picks, slots=SLOTS_1QB, targets=TARGETS, num_teams=12,
        draft_type=draft_type, league_ppg_list=[12.0] * 20,
        league_val_list=[4000.0] * 20, league_players=None, **kw)


def test_kdef_timing_deduction_behavior():
    base = _score(_kdef_picks(), kdef_timing_points=0.0)
    one = _score(_kdef_picks(early_k=1))
    two = _score(_kdef_picks(early_k=1, early_def=1))
    three = _score(_kdef_picks(early_k=2, early_def=1))
    assert base - one == 1.0
    assert base - two == 2.0
    assert base - three == 2.0  # capped at 2 points
    # Late K/DEF (final two rounds) is free.
    assert _score(_kdef_picks()) == base
    # Startup is inert.
    assert (_score(_kdef_picks(early_k=1), draft_type="startup")
            == _score(_kdef_picks(early_k=1), draft_type="startup",
                      kdef_timing_points=0.0))
    # A K/DEF pick with no pick number cannot be timed: no deduction.
    picks = _kdef_picks()
    picks.append({"id": "nk", "pos": "K", "ps": None, "pn": None,
                  "val": 0.0, "ppg": None})
    assert _score(picks) == base


def test_kdef_timing_parity():
    cases = []
    for ek, ed in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 1)]:
        for dt in ("redraft", "startup"):
            cases.append({
                "picks": _kdef_picks(early_k=ek, early_def=ed),
                "slots": SLOTS_1QB, "targets": TARGETS, "numTeams": 12,
                "draftType": dt, "leaguePpg": [12.0] * 20,
                "leagueVal": [4000.0] * 20, "leaguePlayers": None,
                "options": {},
            })
    js_out = _js_totals(cases)
    for c, js in zip(cases, js_out):
        py = _score(c["picks"], draft_type=c["draftType"])
        assert (js is None) == (py is None)
        if js is not None:
            assert int(js) == int(py), (c["draftType"], js, py)


# --- Batch 5B: Outlook split parity (47/0/53) ---------------------------

def test_outlook_split_parity():
    # The Outlook re-read (Value + Construction renormalized 35/40 ->
    # 47/53, Starters excluded) must agree across the mirror: JS via
    # options.splitOverride, Python via the weight kwargs.
    cases = []
    for c in _build_cases():
        oc = dict(c)
        oc["options"] = dict(c.get("options") or {})
        oc["options"]["splitOverride"] = [47, 0, 53]
        cases.append(oc)
    js_out = _js_totals(cases)
    mismatches = []
    for c, js in zip(cases, js_out):
        opt = c.get("options") or {}
        py = dr_team_grade_score(
            c["picks"], slots=c["slots"], targets=c["targets"],
            num_teams=c["numTeams"], draft_type=c["draftType"],
            league_ppg_list=c["leaguePpg"], league_val_list=c["leagueVal"],
            league_players=c["leaguePlayers"],
            league_teams=opt.get("leagueTeams"),
            peer_starter_ppg=opt.get("peerStarterPpg"),
            peer_starter_val=opt.get("peerStarterVal"),
            peer_value_ps=opt.get("peerValuePs"),
            value_weight=47, starter_weight=0, balance_weight=53,
        )
        if (js is None) != (py is None):
            mismatches.append((js, py))
        elif js is not None and int(js) != int(py):
            mismatches.append((js, py))
    assert not mismatches, (
        f"{len(mismatches)} outlook mismatches, first: {mismatches[0]}")


def test_team_grade_outlook_helper_matches_override():
    # BRTeamGrade.teamGradeOutlook (what the Draft Room calls) must be
    # exactly teamGradeComposite with the Outlook split override.
    case = _build_cases()[0]
    case["options"] = dict(case.get("options") or {})
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump([case], f)
        cases_path = f.name
    driver = (
        "const tg = require(%s);\n"
        "const cases = require(%s);\n"
        "const c = cases[0];\n"
        "const args = [c.picks, c.slots, c.targets, c.numTeams, c.draftType,"
        " c.leaguePpg, c.leagueVal, c.leaguePlayers, c.options || {}];\n"
        "const a = tg.teamGradeOutlook.apply(null, args);\n"
        "const o = Object.assign({}, c.options || {}, {splitOverride: [47, 0, 53]});\n"
        "const b = tg.teamGradeComposite(c.picks, c.slots, c.targets,"
        " c.numTeams, c.draftType, c.leaguePpg, c.leagueVal, c.leaguePlayers, o);\n"
        "process.stdout.write(JSON.stringify([a && a.total, b && b.total]));\n"
        % (json.dumps(str(TEAM_JS)), json.dumps(cases_path))
    )
    try:
        res = subprocess.run(["node", "-e", driver], capture_output=True,
                             text=True, timeout=30)
    finally:
        Path(cases_path).unlink(missing_ok=True)
    assert res.returncode == 0, res.stderr
    via_helper, via_override = json.loads(res.stdout)
    assert via_helper == via_override
