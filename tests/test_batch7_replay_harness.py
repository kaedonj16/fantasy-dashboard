"""Tests for the Batch 7B Node harnesses:
- scripts/replay_decision_scores.js (Student B historical Decision Score
  replay over the real DraftBoardCore), on a tiny hand-built contexts file;
- scripts/measure_cpu_reach.js (CPU reach-distribution probe), smoke run.

Skips cleanly when Node isn't available.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not available")


def _pool():
    # One obvious star RB, one weak RB, and filler so contexts are scorable.
    pool = [{"id": "star", "name": "Star RB", "position": "RB", "team": "DET",
             "age": 24, "value": 950, "sf_value": 950, "avg_pick": 2,
             "sf_avg_pick": 2, "proj_ppg": 22.0, "bye": 8}]
    pool.append({"id": "weak", "name": "Weak RB", "position": "RB", "team": "NYJ",
                 "age": 29, "value": 60, "sf_value": 60, "avg_pick": 40,
                 "sf_avg_pick": 40, "proj_ppg": 6.0, "bye": 9})
    for i in range(30):
        pos = ["QB", "WR", "TE", "RB"][i % 4]
        pool.append({"id": f"f{i}", "name": f"Filler {i}", "position": pos,
                     "team": "BUF", "age": 26, "value": 300 - i * 5,
                     "sf_value": 300 - i * 5, "avg_pick": 10 + i * 3,
                     "sf_avg_pick": 10 + i * 3, "proj_ppg": 12.0, "bye": 7})
    return pool


def _contexts(taken_id):
    # 4 teams x 3 rounds, snake. Viewer slot 1 owns picks 1, 8, 9.
    picks = [{"pick_no": 1, "player_id": taken_id, "roster_slot": 1}]
    others = [p["id"] for p in _pool() if p["id"] != taken_id]
    for pn in range(2, 13):
        picks.append({"pick_no": pn, "player_id": others[pn - 2],
                      "roster_slot": 1})
    return {"fixture_based": True, "drafts": [{
        "draft_id": "tiny", "draft_type": "startup", "sf": False,
        "teams": 4, "rounds": 3, "viewer_slot": 1,
        "roster": {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1, "SF": 0,
                   "K": 0, "DEF": 0, "BN": 5},
        "scoring": {"ppr": 1, "tep": 0, "passTd": 4},
        "pool": _pool(), "picks": picks,
    }]}


def _run_replay(tmp_path, taken_id):
    ctx = tmp_path / "contexts.json"
    ctx.write_text(json.dumps(_contexts(taken_id)))
    out = tmp_path / "report.json"
    res = subprocess.run(
        ["node", str(REPO / "scripts/replay_decision_scores.js"),
         "--contexts", str(ctx), "--out", str(out)],
        capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return json.loads(out.read_text())


def test_replay_taking_the_star_costs_nothing(tmp_path):
    report = _run_replay(tmp_path, "star")
    first = [r for r in report["rows"] if r["pick_no"] == 1][0]
    assert first["taken_id"] == "star"
    assert first["opportunity_cost"] == 0
    assert first["band"] == "none"
    assert report["manifest"]["fixture_based"] is True


def test_replay_taking_the_weak_pick_is_a_severe_miss(tmp_path):
    report = _run_replay(tmp_path, "weak")
    first = [r for r in report["rows"] if r["pick_no"] == 1][0]
    assert first["taken_id"] == "weak"
    assert first["best_alt_id"] == "star"
    assert first["opportunity_cost"] >= 15
    assert first["band"] == "severe"


def test_cpu_reach_probe_smoke(tmp_path):
    out = tmp_path / "reach.json"
    res = subprocess.run(
        ["node", str(REPO / "scripts/measure_cpu_reach.js"),
         "--drafts", "3", "--json", str(out)],
        capture_output=True, text=True, timeout=120, cwd=REPO)
    assert res.returncode == 0, res.stderr
    report = json.loads(out.read_text())
    assert report["picks"] == 3 * 12 * 15
    assert 0 <= report["full_round_reach_pct"] <= 100
    assert "human_baseline" in report
