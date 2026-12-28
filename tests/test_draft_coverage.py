"""Tests for grade coverage reason codes + the coverage cube (Batch 2B).

Pure logic -- no DB/network. A fixture draft hits every reason code,
and the cube is checked to sum to 100% per segment/season.
"""
from utils.draft_db_grades import (
    COVERAGE_GRADED,
    COVERAGE_K_DEF,
    COVERAGE_MISSING_VALUE,
    COVERAGE_NO_POSITION,
    COVERAGE_NO_WEEKLY_ROWS,
    COVERAGE_NON_CORE_POSITION,
    COVERAGE_THIN_SEGMENT,
    GRADE_SUMMARY_VERSION,
    build_grade_summary,
    coverage_counts,
    coverage_cube,
    format_coverage_header,
)


def _pick(pid, pick_no):
    return {"player_id": pid, "pick_no": pick_no,
            "round": (pick_no - 1) // 12 + 1, "roster_id": 1, "team": "T"}


# ── Draft A: performance family active (PPG supplied, redraft) ───────
PICKS_A = [_pick("rb1", 5), _pick("k1", 170), _pick("def1", 180),
           _pick("nopos", 50), _pick("ghost", 60), _pick("idp1", 190)]
ADP_A = {"rb1": 10.0, "k1": 175.0, "def1": 185.0, "nopos": 55.0,
         "ghost": 70.0, "idp1": 195.0}
POS_A = {"rb1": "RB", "k1": "K", "def1": "DEF", "ghost": "WR",
         "idp1": "LB"}  # nopos deliberately absent
PPG_A = {"rb1": 18.0, "nopos": 9.0}  # ghost: no weekly rows


def _summary_a():
    return build_grade_summary(
        PICKS_A, ADP_A, POS_A, is_superflex=False, num_teams=12,
        draft_type="redraft", ppg_by_player=PPG_A)


def test_fixture_draft_hits_each_performance_reason():
    s = _summary_a()
    cov = {pid: e["coverage"] for pid, e in s["per_pick"].items()}
    assert cov["rb1"] == COVERAGE_GRADED
    assert cov["k1"] == COVERAGE_K_DEF
    assert cov["def1"] == COVERAGE_K_DEF
    assert cov["nopos"] == COVERAGE_NO_POSITION
    assert cov["idp1"] == COVERAGE_NON_CORE_POSITION
    # The graded pick really carries a performance verdict.
    assert s["per_pick"]["rb1"]["verdict"] is not None
    assert s["per_pick"]["rb1"]["score"] is not None
    # ghost (core position, no weekly rows) no longer vanishes: since
    # v9 he enters the pool at 0.0 PPG and grades, marked zero_games.
    assert cov["ghost"] == COVERAGE_GRADED
    assert s["per_pick"]["ghost"]["verdict"] is not None
    assert s["per_pick"]["ghost"]["zero_games"] is True


def test_summary_rollup_sums_to_total():
    s = _summary_a()
    block = s["coverage"]
    assert block["total"] == len(PICKS_A)
    assert block["graded"] == 2
    assert block["graded"] + sum(block["reasons"].values()) == block["total"]
    assert block["reasons"][COVERAGE_K_DEF] == 2
    assert block["reasons"][COVERAGE_NO_POSITION] == 1
    assert block["reasons"].get(COVERAGE_NO_WEEKLY_ROWS, 0) == 0
    assert block["reasons"][COVERAGE_NON_CORE_POSITION] == 1


# ── Draft B: performance family inactive (no PPG map) ────────────────
PICKS_B = [_pick("wr1", 20), _pick("thin1", 100), _pick("deep1", 110)]
ADP_B = {"wr1": 25.0}  # thin1 / deep1 have no segment ADP
POS_B = {"wr1": "WR", "thin1": "RB", "deep1": "RB"}
SIZES_B = {"wr1": 900, "thin1": 7, "deep1": 300}


def test_thin_segment_vs_missing_value():
    s = build_grade_summary(
        PICKS_B, ADP_B, POS_B, is_superflex=False, num_teams=12,
        draft_type="redraft", ppg_by_player=None,
        adp_sample_sizes=SIZES_B)
    cov = {pid: e["coverage"] for pid, e in s["per_pick"].items()}
    assert cov["wr1"] == COVERAGE_GRADED
    # Sample 7 < floor of 20 -> the segment is too thin to grade against.
    assert cov["thin1"] == COVERAGE_THIN_SEGMENT
    # Sample 300 but the player is absent from the ADP map -> a plain
    # missing value, not thinness.
    assert cov["deep1"] == COVERAGE_MISSING_VALUE


def test_missing_value_when_sizes_unknown():
    s = build_grade_summary(
        PICKS_B, ADP_B, POS_B, is_superflex=False, num_teams=12,
        draft_type="redraft", ppg_by_player=None)
    cov = {pid: e["coverage"] for pid, e in s["per_pick"].items()}
    # No size information: never guess thinness.
    assert cov["thin1"] == COVERAGE_MISSING_VALUE
    assert cov["deep1"] == COVERAGE_MISSING_VALUE


def test_startup_ignores_performance_for_coverage():
    # Startup drafts never take the performance family, so coverage
    # describes the at-draft family even when PPG is supplied.
    s = build_grade_summary(
        PICKS_A, ADP_A, POS_A, is_superflex=True, num_teams=12,
        draft_type="startup", ppg_by_player=PPG_A)
    cov = {pid: e["coverage"] for pid, e in s["per_pick"].items()}
    assert all(v == COVERAGE_GRADED for v in cov.values())
    assert s["performance"] is None


def test_entries_stay_backward_compatible():
    s = _summary_a()
    for entry in s["per_pick"].values():
        for key in ("grade", "adp_diff", "verdict", "delta_pick", "score"):
            assert key in entry
    # Additive fields only: 2B itself did not bump the version for a
    # backward-compatible addition (existing readers use .get on the
    # keys they know). The version was 4 from PR #3951's letter
    # rescale when 2B landed; Batch 4's rookie team-score change took
    # it to 5, Batch 5A's startup composite took it to 6, and Batch
    # 5B's Compete/Outlook horizon split took it to 7. The at-draft
    # band/team-count/windowed-basis rework took it to 8. The
    # zero-game performance-pool fix took it to 9.
    assert GRADE_SUMMARY_VERSION == 9


# ── Coverage cube ─────────────────────────────────────────────────────

def test_cube_sums_to_100_per_segment_and_overall():
    cube = coverage_cube([
        (2025, "redraft 1QB 12tm", _summary_a()),
        (2025, "redraft 1QB 12tm", _summary_a()),
        (2024, "startup SF 12tm", build_grade_summary(
            PICKS_B, ADP_B, POS_B, is_superflex=True, num_teams=12,
            draft_type="startup", ppg_by_player=None,
            adp_sample_sizes=SIZES_B)),
    ])
    assert cube["uncounted_drafts"] == 0
    for cell in list(cube["cells"].values()) + [cube["overall"]]:
        assert cell["graded"] + sum(cell["reasons"].values()) == cell["total"]
        # Shares are largest-remainder rounded in tenths, so the
        # tenths sum to exactly 1000 (= 100.0%).
        tenths = round(cell["graded_pct"] * 10) + sum(
            round(p * 10) for p in cell["reason_pct"].values())
        assert tenths == 1000
        pct_sum = cell["graded_pct"] + sum(cell["reason_pct"].values())
        assert round(pct_sum, 1) == 100.0
    cell = cube["cells"][(2025, "redraft 1QB 12tm")]
    assert cell["total"] == 2 * len(PICKS_A)
    assert cell["reasons"][COVERAGE_K_DEF] == 4


def test_cube_reports_pre_coverage_summaries_as_uncounted():
    legacy = {"version": 3, "per_pick": {"x": {"grade": "A"}}}
    assert coverage_counts(legacy) is None
    cube = coverage_cube([(2025, "redraft 1QB 12tm", legacy),
                          (2025, "redraft 1QB 12tm", _summary_a())])
    assert cube["uncounted_drafts"] == 1
    assert cube["overall"]["total"] == len(PICKS_A)


def test_coverage_counts_falls_back_to_per_pick():
    s = _summary_a()
    stripped = {"per_pick": s["per_pick"]}
    counts = coverage_counts(stripped)
    assert counts[COVERAGE_GRADED] == 2
    assert sum(counts.values()) == len(PICKS_A)


def test_header_names_graded_share_and_reasons():
    cube = coverage_cube([(2025, "redraft 1QB 12tm", _summary_a())])
    header = format_coverage_header(cube)
    assert "2025 redraft 1QB 12tm" in header
    assert "% graded" in header
    # Since v9 the zero-game ghost grades, so no_weekly_rows no
    # longer appears for this fixture; the header names the reasons
    # that remain.
    assert COVERAGE_NO_WEEKLY_ROWS not in header
    assert COVERAGE_K_DEF in header
    assert "ALL:" in header


# ── Zero-game picks (claims audit Phase 1 fix, v9) ───────────────────

def test_zero_game_pick_grades_as_bust_not_vanished():
    # A Mixon-type case: a mid-draft RB who never played a snap (no
    # PPG line at all). Before v9 he was dropped from the performance
    # pool and every aggregate; now he grades at 0.0 PPG.
    picks, adp, pos, ppg = [], {}, {}, {}
    for i in range(1, 21):
        pid = f"rb{i}"
        picks.append(_pick(pid, i))
        adp[pid] = float(i * 10)
        pos[pid] = "RB"
        if pid != "rb6":
            ppg[pid] = 21.0 - i  # descending realised production
    picks[5] = _pick("mixon", 6)
    adp["mixon"] = 60.0
    pos["mixon"] = "RB"
    del adp["rb6"], pos["rb6"]

    s = build_grade_summary(
        picks, adp, pos, is_superflex=False, num_teams=12,
        draft_type="redraft", ppg_by_player=ppg)
    entry = s["per_pick"]["mixon"]
    assert entry["coverage"] == COVERAGE_GRADED
    assert entry["zero_games"] is True
    assert entry["verdict"] == "Bust"
    assert entry["grade"] == "F"
    # He counts in the performance aggregate and can take the
    # biggest-bust card instead of being invisible to both.
    assert s["performance"]["graded_picks"] == 20
    assert s["performance"]["biggest_bust"]["player_id"] == "mixon"
    assert s["coverage"]["graded"] == 20
