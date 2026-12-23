"""Parity guard: the browser pick-score formula (static/pick_score.js
computePickScore) and the Python server mirror (utils.pick_score.compute_pick_score)
must produce identical grades for identical inputs. This isolates the grade
FORMULA: if this passes, any remaining Draft-Room vs Teams-page difference is
input data, not math.

Skips cleanly when Node isn't available.
"""
import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from utils.pick_score import compute_pick_score, empirical_slot_allocation

REPO = Path(__file__).resolve().parents[1]
PICK_JS = REPO / "static" / "pick_score.js"
CORE_JS = REPO / "static" / "draft_board_core.js"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="node not available"
)


def _js_scores(cases):
    tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    try:
        json.dump(cases, tmp)
        tmp.close()
        driver = (
            "const {computePickScore} = require(%s);\n"
            "const cases = require(%s);\n"
            "process.stdout.write(JSON.stringify(cases.map(computePickScore)));\n"
            % (json.dumps(str(PICK_JS)), json.dumps(tmp.name))
        )
        res = subprocess.run(["node", "-e", driver], capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, res.stderr
        return json.loads(res.stdout)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _build_cases():
    rng = random.Random(99)
    positions = ["QB", "RB", "WR", "TE"]
    types = ["startup", "redraft", "rookie"]
    cases = []
    for _ in range(400):
        pos = rng.choice(positions)
        max_val = rng.choice([1000, 5000, 8000, 12000])
        c = {
            "pos": pos,
            "value": round(rng.uniform(0, max_val), 1),
            "vor": rng.choice([None, round(rng.uniform(-500, max_val), 1)]),
            "tier": rng.choice([None, 0, 1, 2, 3, 5, 9, 12]),
            "age": rng.choice([None, 21, 23, 24, 27, 29, 33]),
            "rankChange7d": rng.choice([None, -15, 0, 8, 25]),
            "avgPick": rng.choice([None, 1.0, 4.5, 8.0, 20.0, 55.0, 150.0]),
            "pickNo": rng.randint(1, 200),
            "maxVal": max_val,
            "draftType": rng.choice(types),
            "isSf": rng.choice([True, False]),
            "needRaw": round(rng.uniform(0, 1), 2),
            "qbCount": rng.randint(0, 3),
            "totalPicks": rng.choice([0, 180, 240, 288]),
            "numTeams": rng.choice([10, 12, 14]),
            "ppgNorm": rng.choice([None, 0.0, 0.3, 0.7, 1.0]),
            "ppr": rng.choice([0.0, 0.5, 1.0]),
            "tep": rng.choice([0.0, 0.5, 1.0]),
            "passTd": rng.choice([4.0, 6.0]),
            "isTierCliff": rng.choice([True, False]),
            "starterSlots": rng.choice([None, 1, 2, 3]),
            # Batch 3 ADP uncertainty inputs: shrunk-ADP term must match too.
            "adpStd": rng.choice([None, 0.0, 2.0, 9.0, 25.0, 60.0]),
            "adpPosMean": rng.choice([None, 10.0, 48.0, 120.0]),
            "adpMedianStd": rng.choice([None, 0.0, 5.0, 15.0, 30.0]),
            "adpUncertaintyEnabled": rng.choice([None, True, False]),
        }
        cases.append(c)
    # Forward pick-asset cases: pos PICK is graded VALUE ONLY (value + ADP
    # terms renormalized) in both mirrors. Value-appropriate vs reach slots
    # and a missing-ADP case pin the branch, including that the no-team
    # early return (score 2) never fires for an asset.
    for val, adp, pn in [(9000, 3.0, 5), (9000, 3.0, 60), (4500, 40.0, 12),
                         (1200, 150.0, 170), (9000, None, 30), (5308, 8.0, 97)]:
        cases.append({
            "pos": "PICK", "value": val, "vor": None, "tier": None,
            "age": None, "rankChange7d": None, "avgPick": adp, "pickNo": pn,
            "maxVal": 10000, "draftType": "startup", "isSf": True,
            "needRaw": 0.0, "qbCount": 0, "totalPicks": 192, "numTeams": 12,
            "ppgNorm": None, "ppr": 1.0, "tep": 0.0, "passTd": 4.0,
            "isTierCliff": False, "starterSlots": None,
        })
    return cases


def _py_score(c):
    return compute_pick_score(
        pos=c["pos"], value=c["value"], vor=c["vor"], tier=c["tier"],
        age=c["age"], rank_change_7d=c["rankChange7d"], avg_pick=c["avgPick"],
        pick_no=c["pickNo"], max_val=c["maxVal"], draft_type=c["draftType"],
        is_sf=c["isSf"], need_raw=c["needRaw"], qb_count=c["qbCount"],
        total_picks=c["totalPicks"], num_teams=c["numTeams"], ppg_norm=c["ppgNorm"],
        ppr=c["ppr"], tep=c["tep"], pass_td=c["passTd"], is_tier_cliff=c["isTierCliff"],
        starter_slots=c.get("starterSlots"),
        adp_std=c.get("adpStd"), adp_pos_mean=c.get("adpPosMean"),
        adp_median_std=c.get("adpMedianStd"),
        adp_uncertainty_enabled=c.get("adpUncertaintyEnabled"),
    )


def test_js_and_python_pick_scores_match():
    cases = _build_cases()
    js_out = _js_scores(cases)
    mismatches = []
    for c, js in zip(cases, js_out):
        py = _py_score(c)
        if int(js) != int(py):
            mismatches.append((c, js, py))
    assert not mismatches, (
        f"{len(mismatches)} formula mismatches, first: "
        f"case={mismatches[0][0]} js={mismatches[0][1]} py={mismatches[0][2]}"
    )


def test_empirical_slot_allocation_match():
    """The browser allocator (draft_board_core.js empiricalSlotAllocation) and the
    Python server mirror (utils.pick_score.empirical_slot_allocation) must derive
    the SAME starters-per-position from the same pool/slots/teams - it now anchors
    VOR and PPG replacement on both surfaces, so any drift re-opens the grade gap
    this parity guards against. Exercises FLEX/SF menus and the empty-slots
    default-roster branch."""
    rng = random.Random(2024)
    positions = ["QB", "RB", "WR", "TE"]
    slot_menus = [
        ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX"],
        ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX", "FLEX"],
        ["QB", "SUPER_FLEX", "RB", "RB", "WR", "WR", "TE", "FLEX"],
        ["QB", "RB", "RB", "WR", "WR", "TE", "WRRB_FLEX"],
        ["QB", "RB", "WR", "WR", "TE", "REC_FLEX", "W/R"],
        [],  # exercises the default-roster branch on both sides
    ]
    cases = []
    for _ in range(60):
        players = [
            {"position": rng.choice(positions), "value": round(rng.uniform(0, 9000), 1)}
            for _ in range(rng.randint(0, 40))
        ]
        cases.append({
            "players": players,
            "slots": rng.choice(slot_menus),
            "numTeams": rng.choice([8, 10, 12, 14]),
        })
    driver = (
        "global.self=global; global.BRPickScore=require(%s);\n"
        "const C=require(%s);\n"
        "const cases=%s;\n"
        "process.stdout.write(JSON.stringify(cases.map("
        "c=>C.empiricalSlotAllocation(c.players,c.slots,c.numTeams))));\n"
        % (json.dumps(str(PICK_JS)), json.dumps(str(CORE_JS)), json.dumps(cases))
    )
    res = subprocess.run(["node", "-e", driver], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    js_out = json.loads(res.stdout)
    for c, js in zip(cases, js_out):
        py = empirical_slot_allocation(c["players"], c["slots"], c["numTeams"])
        for pos in ("QB", "RB", "WR", "TE"):
            assert abs(float(js[pos]) - float(py[pos])) < 1e-9, (
                f"empirical mismatch pos={pos} case={c} js={js} py={py}"
            )


def test_starter_counts_match():
    from utils.pick_score import starter_counts

    rng = random.Random(7)
    cases = [
        {"QB": 1, "SF": 0, "RB": 2, "WR": 3, "TE": 1, "FLEX": 1},
        {"QB": 1, "SF": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 2},
        {"QB": 2, "SF": 0, "RB": 3, "WR": 3, "TE": 2, "FLEX": 0},
        {"QB": 1, "SF": 0, "RB": 2, "WR": 2, "TE": 1, "FLEX": 0, "RB_WR": 1, "WR_TE": 1},
    ]
    for _ in range(50):
        cases.append({k: rng.randint(0, 4) for k in ("QB", "SF", "RB", "WR", "TE", "FLEX")})
    driver = (
        "const {starterCounts} = require(%s);\n"
        "const cases = %s;\n"
        "process.stdout.write(JSON.stringify(cases.map(starterCounts)));\n"
        % (json.dumps(str(PICK_JS)), json.dumps(cases))
    )
    res = subprocess.run(["node", "-e", driver], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    js_out = json.loads(res.stdout)
    for c, js in zip(cases, js_out):
        py = starter_counts(c)
        assert {k: float(v) for k, v in js.items()} == {k: float(v) for k, v in py.items()}, (
            f"starter_counts mismatch for {c}: js={js} py={py}"
        )
