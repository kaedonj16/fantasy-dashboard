"""Forward-facing (next-season) startup era for the Draft Room.

Kaedon 2026-12-11: a startup mock for NEXT season, priced from live ADP
instead of the past season's snapshot, with the next season's 1st-round
rookie pick draftable as an asset. Slots are assigned IN ORDER as the asset
is drafted (first taken = 1.01, then 1.02, ...), for the user and CPUs
alike -- there is no slot picker. Holding 1.0X implies that owner's
2.0X / 3.0X / 4.0X (linear rookie draft), shown as a note, never as
separate assets.
"""

import json
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

from dashboard_services import adp_service as A
from dashboard_services.pages.draft_room_page import build_draft_room_body


REPO = Path(__file__).resolve().parents[1]
ROOM_JS = (REPO / "static" / "draft_room.js").read_text(encoding="utf-8")
WIZARD_JS = (REPO / "static" / "draft_room_wizard.js").read_text(encoding="utf-8")
CORE_JS = REPO / "static" / "draft_board_core.js"


def _thick(n, start=1.0):
    return {str(i): start + i for i in range(n)}


# ── Forward ADP source chain (adp_service.forward_startup_adp) ───────────────

def test_forward_adp_live_target_season_wins_when_thick(monkeypatch):
    monkeypatch.setattr(A, "fetch_crawler_adp_live",
                        lambda season, sf, st: _thick(150) if season == 2027 else {})
    monkeypatch.setattr(A, "_sleeper_adp_source", lambda *a: _thick(200))
    m, src, label = A.forward_startup_adp(2027, False, 2026)
    assert len(m) == 150 and src == "brfantasy_live"
    assert label == "BR Fantasy Live (14d)"


def test_forward_adp_live_current_season_window_counts(monkeypatch):
    # December startups in current-season leagues are forward startups in
    # substance; the crawler tags them with the league's (current) season.
    monkeypatch.setattr(A, "fetch_crawler_adp_live",
                        lambda season, sf, st: _thick(150) if season == 2026 else {})
    monkeypatch.setattr(A, "_sleeper_adp_source", lambda *a: _thick(200))
    m, src, label = A.forward_startup_adp(2027, True, 2026)
    assert len(m) == 150 and src == "brfantasy_live"


def test_forward_adp_thin_live_falls_back_to_current_sleeper_dynasty(monkeypatch):
    monkeypatch.setattr(A, "fetch_crawler_adp_live", lambda *a: _thick(10))
    monkeypatch.setattr(A, "_sleeper_adp_source", lambda *a: _thick(200, 50.0))
    m, src, label = A.forward_startup_adp(2027, False, 2026)
    assert len(m) == 200 and src == "sleeper"
    assert "current" in label  # the label names the ACTUAL source used


def test_forward_adp_crawler_season_is_third_resort(monkeypatch):
    monkeypatch.setattr(A, "fetch_crawler_adp_live", lambda *a: {})
    monkeypatch.setattr(A, "_sleeper_adp_source", lambda *a: _thick(30))
    monkeypatch.setattr(A, "fetch_crawler_adp", lambda *a: _thick(90, 5.0))
    m, src, label = A.forward_startup_adp(2027, False, 2026)
    assert len(m) == 90 and src == "brfantasy"


def test_forward_adp_empty_everywhere_is_honest_empty(monkeypatch):
    monkeypatch.setattr(A, "fetch_crawler_adp_live", lambda *a: {})
    monkeypatch.setattr(A, "_sleeper_adp_source", lambda *a: {})
    monkeypatch.setattr(A, "fetch_crawler_adp", lambda *a: {})
    assert A.forward_startup_adp(2027, False, 2026) == ({}, "", "")


def test_forward_adp_never_raises_on_bad_season():
    assert A.forward_startup_adp("x", False, None) == ({}, "", "")


# ── Page: era control + forward config ───────────────────────────────────────

def _cfg():
    body = build_draft_room_body(None, None, None, is_guest=True)
    m = re.search(r"window\.__draftCfg = (\{.*?\});", body)
    return body, json.loads(m.group(1))


def test_page_has_era_control_startup_only_markup():
    body, _ = _cfg()
    assert 'id="drEra"' in body
    assert '<option value="current" selected>' in body
    assert '<option value="forward">' in body
    assert 'id="wzEraBox" hidden' in body          # wizard shows it for startup only
    assert 'data-wz-seg="era"' in body
    # No slot-picker UI anywhere: slots are assigned in order, never chosen.
    assert "drPickSlot" not in body
    assert "pickSlotPicker" not in body


def test_cfg_forward_season_and_pick_values():
    _, cfg = _cfg()
    assert cfg["forwardSeason"] == cfg["currentSeason"] + 1
    vals = cfg["forwardPickValues"]
    assert vals, "pick value table should price the forward 1st-round bundles"
    for axis in vals.values():
        slots = [axis[str(s)] for s in range(1, 13)]
        assert all(v > 0 for v in slots)
        # Bucket granularity: bundle value never rises as the slot gets later.
        assert all(a >= b for a, b in zip(slots, slots[1:]))


def test_wizard_maps_era_segment_to_original_select():
    assert "era: 'drEra'" in WIZARD_JS
    assert "updateEraBox" in WIZARD_JS


# ── Room JS: era gating, forward fetch, asset plumbing ───────────────────────

def test_era_is_gated_to_startup_in_read_setup():
    seg = ROOM_JS[ROOM_JS.index("var eraEl = document.getElementById('drEra');"):]
    seg = seg[:seg.index("var keeper = rawType === 'keeper';")]
    assert "rawType === 'startup'" in seg
    assert "'forward'" in seg and "'current'" in seg


def test_forward_era_fetches_forward_adp_and_injects_asset():
    assert "params.push('era=forward');" in ROOM_JS
    assert "resp.forward_adp" in ROOM_JS
    assert "if (isForwardEra()) refreshPickAsset();" in ROOM_JS


def test_pick_asset_fills_no_roster_slot():
    # teamCounts/myPosCounts only count the fixed position keys, so a PICK
    # record never increments a roster count or consumes a roster slot.
    assert "var c = { QB:0, RB:0, WR:0, TE:0, K:0, DEF:0 }" in ROOM_JS


def test_pick_asset_graded_value_only_in_room():
    # pickScore feeds the kernel's PICK branch exactly the asset's bundle
    # value + value-implied ADP: no vor/tier/age/need/ppg terms, and no
    # early null return (the asset IS graded, value only).
    ps = ROOM_JS[ROOM_JS.index("function pickScore(p, maxVal, counts, opts){"):]
    seg = ps[:ps.index("function ", 10)]
    assert "if (pos === 'PICK'){" in seg
    assert "vor: null, tier: null, age: null" in seg
    assert "needRaw: 0" in seg
    assert "ppgNorm: null" in seg
    assert "value: valOf(p)" in seg
    assert "avgPick: adpOf(p)" in seg
    # storedPickScore replays the same value-only score for a drafted asset
    # from its record (never null, never the no-team 2).
    sps = ROOM_JS[ROOM_JS.index("function storedPickScore(pn, pl){"):]
    sps = sps[:sps.index("function ", 10)]
    assert "isPickAssetRec(pl)" in sps
    assert "position: 'PICK'" in sps


def test_sim_pick_asset_branch_is_market_timing_only():
    seg = ROOM_JS[ROOM_JS.index("if (pos === 'PICK'){"):]
    seg = seg[:seg.index("var t = targets[pos] || 0")]
    assert "c.ds = Math.max(5, 100 - Math.abs(pn - a));" in seg
    assert "roster" in seg  # the comment pins the no-slot / no-cap exemption


def test_commit_and_undo_renumber_pick_assets():
    commit = ROOM_JS[ROOM_JS.index("function commitPick(p){"):]
    commit = commit[:commit.index("function draftPlayer")]
    assert "state.picks[pn].pickAsset = true;" in commit
    assert "renumberPickAssets();" in commit
    # The generic asset is never marked drafted; only the exact slot id is.
    assert "drafted[String(state.picks[pn].id)] = true;" in commit
    undo = ROOM_JS[ROOM_JS.index("function undo(){"):]
    undo = undo[:undo.index("function resetDraft")]
    assert "renumberPickAssets();" in undo
    assert "refreshPickAsset();" in undo


def test_board_cell_pick_treatment_has_no_headshot():
    cell = ROOM_JS[ROOM_JS.index("function cellInner(pn){"):]
    cell = cell[:cell.index("function buildBoard()")]
    pick_branch = cell[cell.index("=== 'PICK'"):]
    assert "drBoardHsHtml" not in pick_branch.split("return h;")[0]
    assert "dr-cell-pick" in pick_branch
    assert "also " in pick_branch  # implied later-round picks ride the cell


def test_my_team_and_results_surface_implied_picks():
    assert "rookie picks</div>" in ROOM_JS
    assert "pickAssetImpliedText(rec)" in ROOM_JS
    assert "pickAssetImpliedText(p)" in ROOM_JS  # report card sumRow


# ── Core kernel: in-order slots, undo renumber, implied picks (Node) ─────────

pytestmark_node = pytest.mark.skipif(shutil.which("node") is None,
                                     reason="node not available")


@pytestmark_node
def test_core_pick_asset_kernel(tmp_path):
    harness = tmp_path / "harness.cjs"
    harness.write_text(textwrap.dedent("""
        const Core = require("__CORE_PATH__");
        const out = {};
        out.exactId = Core.pickAssetExactId(2027, 3);
        out.label = Core.pickAssetLabel(2027, 3);
        out.implied = Core.pickAssetImpliedText(2027, 3, 4);

        // Simulate a draft: asset taken at picks 2, 5, 9 (user + CPU alike),
        // players interleaved. After each commit the records renumber.
        const picks = {};
        const commit = (pn, rec) => { picks[pn] = rec; Core.renumberPickAssets(picks, 2027); };
        commit(1, { id: '100', name: 'Player A', position: 'WR' });
        commit(2, { id: Core.PICK_ASSET_GENERIC_ID, name: '2027 1st Round Pick', position: 'PICK', pickAsset: true });
        commit(5, { id: Core.PICK_ASSET_GENERIC_ID, name: '2027 1st Round Pick', position: 'PICK', pickAsset: true });
        commit(9, { id: Core.PICK_ASSET_GENERIC_ID, name: '2027 1st Round Pick', position: 'PICK', pickAsset: true });
        out.slotsInOrder = Core.pickAssetPlays(picks).map(x => [x.pn, x.rec.pickSlot, x.rec.id, x.rec.name]);
        out.nextSlot12 = Core.nextPickAssetSlot(picks, 12);

        // Undo the FIRST asset taken (pick 2): later ones renumber up, no gap.
        delete picks[2];
        Core.renumberPickAssets(picks, 2027);
        out.afterUndo = Core.pickAssetPlays(picks).map(x => [x.pn, x.rec.pickSlot, x.rec.id]);
        out.slotFor9 = Core.pickAssetSlotForPn(picks, 9);

        // Exhaustion: 4-team league, 4 claims -> no next slot.
        const p2 = {};
        for (let i = 1; i <= 4; i++) { p2[i] = { position: 'PICK', pickAsset: true }; }
        Core.renumberPickAssets(p2, 2027);
        out.nextSlotFull = Core.nextPickAssetSlot(p2, 4);

        // Value-implied ADP: asset worth 500 in a pool worth [900, 700, 500, 300].
        out.adpFor500 = Core.pickAssetAdpForValue(500, [900, 700, 500, 300]);
        out.adpForNull = Core.pickAssetAdpForValue(null, [900]);

        // Greedy completion sim over the kernel: 4 teams x 3 rounds, asset
        // priced at ADP 3 -- the draft must complete, the asset is claimed
        // exactly `teams` times, slots unique and gapless.
        const teams = 4, total = teams * 3;
        const simPicks = {};
        let claims = 0;
        for (let pn = 1; pn <= total; pn++) {
          const next = Core.nextPickAssetSlot(simPicks, teams);
          if (next != null && pn >= 3 && claims < teams && pn % 3 === 0) {
            simPicks[pn] = { position: 'PICK', pickAsset: true };
            claims++;
          } else {
            simPicks[pn] = { id: 'p' + pn, name: 'Player ' + pn, position: 'RB' };
          }
          Core.renumberPickAssets(simPicks, 2027);
        }
        out.simClaims = claims;
        out.simSlots = Core.pickAssetPlays(simPicks).map(x => x.rec.pickSlot);
        console.log(JSON.stringify(out));
    """).replace("__CORE_PATH__", str(CORE_JS)), encoding="utf-8")
    res = subprocess.run(["node", str(harness)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    assert out["exactId"] == "2027_1_03"
    assert out["label"] == "2027 1.03"
    assert out["implied"] == "2027 2.03 · 2027 3.03 · 2027 4.03"
    assert out["slotsInOrder"] == [
        [2, 1, "2027_1_01", "2027 1.01"],
        [5, 2, "2027_1_02", "2027 1.02"],
        [9, 3, "2027_1_03", "2027 1.03"],
    ]
    assert out["nextSlot12"] == 4
    assert out["afterUndo"] == [[5, 1, "2027_1_01"], [9, 2, "2027_1_02"]]
    assert out["slotFor9"] == 2
    assert out["nextSlotFull"] is None
    assert out["adpFor500"] == 3  # two players worth strictly more, ties don't push it down
    assert out["adpForNull"] is None
    assert out["simClaims"] == 4
    assert out["simSlots"] == [1, 2, 3, 4]


# ── Grading: value-only pick score + Value-component-only team grade ─────────

def _asset_score(value, adp, pick_no):
    from utils.draft import compute_pick_score
    return compute_pick_score(
        pos="PICK", value=value, vor=None, tier=None, age=None,
        rank_change_7d=None, avg_pick=adp, pick_no=pick_no, max_val=10000,
        draft_type="startup", is_sf=True, need_raw=0, qb_count=0,
        total_picks=192, num_teams=12, ppg_norm=None,
    )


def test_asset_pick_score_value_only_semantics():
    # The asset's effective ADP is where its bundle value ranks in the pool
    # (here 40th). Taking it far EARLIER than that is a reach and scores
    # low; taking it at its value scores mid; letting it fall past its
    # value is a steal and scores high -- same semantics as a player.
    reach = _asset_score(4500, 40.0, 8)
    at_value = _asset_score(4500, 40.0, 42)
    steal = _asset_score(4500, 40.0, 90)
    assert reach < at_value < steal
    # Never the no-team early return (2) and never null.
    assert reach > 2
    # A late-round bundle value taken late still grades on value alone.
    assert _asset_score(1200, 150.0, 170) > 2
    # Missing ADP is neutral, not a crash and not the no-team 2.
    assert _asset_score(9000, None, 30) > 2


def test_asset_counts_toward_team_value_only():
    from utils.draft import dr_optimal_lineup, dr_weighted_pick_score
    slots = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX"]
    base = [
        {"id": "q1", "pos": "QB", "ps": 80, "pn": 1, "val": 8000, "ppg": 20.0},
        {"id": "r1", "pos": "RB", "ps": 75, "pn": 2, "val": 7000, "ppg": 15.0},
        {"id": "r2", "pos": "RB", "ps": 70, "pn": 3, "val": 6000, "ppg": 14.0},
        {"id": "w1", "pos": "WR", "ps": 72, "pn": 4, "val": 6500, "ppg": 14.5},
        {"id": "w2", "pos": "WR", "ps": 68, "pn": 5, "val": 5500, "ppg": 13.0},
        {"id": "w3", "pos": "WR", "ps": 66, "pn": 6, "val": 5000, "ppg": 12.5},
        {"id": "t1", "pos": "TE", "ps": 64, "pn": 7, "val": 4500, "ppg": 11.0},
        {"id": "b1", "pos": "RB", "ps": 40, "pn": 8, "val": 2000, "ppg": 8.0},
    ]
    asset = {"id": "2027_1_01", "pos": "PICK", "ps": 95, "pn": 9,
             "val": 5308, "ppg": None}
    # The asset is never in the optimal lineup (Starters exclusion).
    assert "2027_1_01" not in dr_optimal_lineup(base + [asset], slots)
    assert dr_optimal_lineup(base + [asset], slots) == dr_optimal_lineup(base, slots)
    # Its ps DOES move the weighted pick-score average (Value component)...
    w_base = dr_weighted_pick_score(base, slots, 12)
    w_asset = dr_weighted_pick_score(base + [asset], slots, 12)
    assert w_asset is not None and w_base is not None
    assert w_asset > w_base  # a 95-ps asset lifts the value average
    # ...at exactly the primary-weight / full-utility weight the explicit
    # PICK branch assigns: rnd 1 (pn 9, 12 teams), role_w 0.55, util 1.
    rnd = 1
    wt = (1.0 / ((1 + (rnd - 1) / 5) ** 0.85)) * 0.55 * (0.55 + 0.45 * 1.0)
    # Recompute the base weighted average's sums is not exposed; instead
    # verify via a two-row team where the closed form is exact.
    pair = [base[0], asset]
    w_pair = dr_weighted_pick_score(pair, slots, 12)
    # q1 is a starter (wt 1.0 * (0.55+0.45) = 1.0), asset wt = 0.55.
    expected = (80 * 1.0 + 95 * wt) / (1.0 + wt)
    assert abs(w_pair - expected) < 1e-9


@pytestmark_node
def test_team_grade_asset_moves_value_not_starters_or_construction(tmp_path):
    harness = tmp_path / "grade.cjs"
    harness.write_text(textwrap.dedent("""
        const {teamGradeComposite} = require("__GRADE_PATH__");
        const slots = ["QB","RB","RB","WR","WR","WR","TE","FLEX"];
        const targets = {QB:1.7, RB:5.45, WR:5.8, TE:2.05};
        const base = [
          {id:"q1", pos:"QB", ps:80, pn:1, val:8000, ppg:20},
          {id:"r1", pos:"RB", ps:75, pn:2, val:7000, ppg:15},
          {id:"r2", pos:"RB", ps:70, pn:3, val:6000, ppg:14},
          {id:"w1", pos:"WR", ps:72, pn:4, val:6500, ppg:14.5},
          {id:"w2", pos:"WR", ps:68, pn:5, val:5500, ppg:13},
          {id:"w3", pos:"WR", ps:66, pn:6, val:5000, ppg:12.5},
          {id:"t1", pos:"TE", ps:64, pn:7, val:4500, ppg:11},
          {id:"b1", pos:"RB", ps:40, pn:8, val:2000, ppg:8}
        ];
        const asset = {id:"2027_1_01", pos:"PICK", ps:95, pn:9, val:5308, ppg:null};
        const a = teamGradeComposite(base, slots, targets, 12, "startup", [], [], null, {});
        const b = teamGradeComposite(base.concat([asset]), slots, targets, 12, "startup", [], [], null, {});
        console.log(JSON.stringify({a, b}));
    """).replace("__GRADE_PATH__", str(REPO / "static" / "draft_grade_team.js")),
        encoding="utf-8")
    res = subprocess.run(["node", str(harness)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    a, b = out["a"], out["b"]
    assert a is not None and b is not None
    # Starters + Construction identical with the asset; only Value moves.
    assert b["starter"] == a["starter"]
    assert b["balance"] == a["balance"]
    assert b["value"] != a["value"]
