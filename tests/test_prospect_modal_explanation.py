"""Prospect modal explanation layer (2026-12-10).

The modal's Grade area gains three display-only context pieces,
computed server-side in rookie_api and rendered identically by both
report-card renderers (rk* in static/prospects.js, rcf* in
static/app.js):

- the hit-rate cohort for the player's own grade floor at his
  position (archive classes 2016-2022, outcomes from the verified
  nflverse population in prospect_nfl_outcomes; the cohort is
  every archive player graded at or above a floor five points
  under his grade, snapped up to his grade-band floor when one
  sits in that span; the floor steps down in fives only when
  fewer than five players clear it, and the block is suppressed
  below that, never estimated), rendered as a stacked bar of
  best-season finishes across four position-relative tiers,
- the within-class z-score (hidden below a population of 10),
- the grade trajectory from the stored snapshot history
  (rookie_value_history), anchored 30+ days back and skipping the
  first-week intake ramp.

Nothing here feeds a grade. Synthetic data only; the DB is faked
where a payload is needed.
"""

import contextlib
import os
import sys
from datetime import date, timedelta

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


# ── cohort math ──────────────────────────────────────────────────

# Serve-time top-N cutoffs per position: {rank: PPR points}. The
# headline tiers (QB/TE 12, RB/WR 24) match the old single-threshold
# values; the extra ranks bound the distribution bar's buckets.
CUTS = {"QB": {6: 330.0, 12: 283.0, 24: 240.0},
        "RB": {12: 260.0, 24: 191.0, 36: 150.0},
        "WR": {12: 290.0, 24: 211.0, 36: 165.0},
        "TE": {6: 190.0, 12: 145.0, 24: 110.0}}


def _members(n, grade, peak):
    return [(grade, peak)] * n


class TestCohortStats:
    def test_mestemaker_shaped_floor_snaps_to_90(self):
        from dashboard_services.rookie_api import _cohort_stats
        # Mestemaker-shaped: a 93.54 QB. The band floor 90 sits
        # inside [88.54, 93.54], so his cohort is every QB graded
        # 90+ — the 89.0 decoys, however productive, are out.
        members = (_members(1, 97.0, 350.0) + _members(2, 92.0, 300.0)
                   + _members(2, 90.5, 100.0)
                   + _members(20, 89.0, 400.0))
        c = _cohort_stats(members, CUTS, "QB", 93.54)
        assert c is not None
        assert c["n"] == 5 and c["hits"] == 3 and c["pct"] == 60
        assert "Of 5 QBs graded 90+ in the 2016-2022 classes" in c["line"]
        assert "top-12 season in their first 4 years" in c["line"]
        assert "283+ PPR" in c["basis"]
        assert "grade minus five" in c["basis"]
        assert c["floor"] == "90+"
        assert c["meta"] == "5 QBs graded 90+ · 2016-22"
        # QB tiers are top-6 / 7-12 / 13-24 / outside top-24: the
        # 350 clears top-6, the 300s land 7-12, the 100s outside.
        assert [t["label"] for t in c["tiers"]] == [
            "Top 6", "7-12", "13-24", "Outside top 24"]
        assert [t["count"] for t in c["tiers"]] == [1, 2, 0, 2]
        assert [t["share"] for t in c["tiers"]] == [20.0, 40.0, 0.0, 40.0]
        assert sum(t["share"] for t in c["tiers"]) == 100.0

    def test_step_down_when_under_5(self):
        from dashboard_services.rookie_api import _cohort_stats
        # Only 3 QBs clear Mestemaker's 90 floor; one five-point
        # step to 85 picks up 2 more and stops there (the 84.0
        # decoys are never reached).
        members = (_members(3, 92.0, 300.0) + _members(2, 86.0, 100.0)
                   + _members(20, 84.0, 400.0))
        c = _cohort_stats(members, CUTS, "QB", 93.54)
        assert c is not None
        assert c["n"] == 5 and c["hits"] == 3
        assert c["floor"] == "85+"
        assert c["meta"] == "5 QBs graded 85+ · 2016-22"
        assert [t["count"] for t in c["tiers"]] == [0, 3, 0, 2]

    def test_step_down_snaps_to_crossed_band_floor(self):
        from dashboard_services.rookie_api import _cohort_stats
        # A 99.0 RB floors at 94 with only 2 members; the step
        # down crosses the 90 band floor and lands on it, not 89.
        members = (_members(2, 96.0, 300.0) + _members(4, 91.0, 100.0)
                   + _members(20, 89.0, 300.0))
        c = _cohort_stats(members, CUTS, "RB", 99.0)
        assert c is not None
        assert c["n"] == 6
        assert c["floor"] == "90+"
        assert c["meta"] == "6 RBs graded 90+ · 2016-22"

    def test_baugh_shaped_no_snap_prints_floored(self):
        from dashboard_services.rookie_api import _cohort_stats
        # Baugh-shaped: 77.83 RB; no band floor inside
        # [72.83, 77.83], so the floor is the exact 72.83, the
        # printed floor is 72 (never rounded up), and the 72.0
        # decoys under the exact floor stay out. Peaks split
        # across all four buckets; 9 clear the top-24 cutoff.
        members = (_members(5, 75.0, 300.0) + _members(4, 75.0, 200.0)
                   + _members(3, 75.0, 160.0) + _members(9, 75.0, 100.0)
                   + _members(10, 72.0, 300.0))
        c = _cohort_stats(members, CUTS, "RB", 77.83)
        assert c is not None
        assert c["n"] == 21 and c["hits"] == 9 and c["pct"] == 43
        assert c["floor"] == "72+"
        assert c["meta"] == "21 RBs graded 72+ · 2016-22"
        assert [t["count"] for t in c["tiers"]] == [5, 4, 3, 9]
        assert [t["share"] for t in c["tiers"]] == [23.8, 19.0, 14.3, 42.9]
        assert sum(t["share"] for t in c["tiers"]) == 100.0
        assert sum(t["count"] for t in c["tiers"]) == c["n"]
        # The headline hit count is the top two buckets combined.
        assert c["hits"] == c["tiers"][0]["count"] + c["tiers"][1]["count"]

    def test_suppressed_under_5_at_floor_60(self):
        from dashboard_services.rookie_api import _cohort_stats
        # Four QBs at 92 and a crowd at 55: the floor steps all
        # the way down to 60, still holds only 4, and the 55s
        # are never admitted — suppressed, never padded.
        members = _members(4, 92.0, 300.0) + _members(30, 55.0, 300.0)
        assert _cohort_stats(members, CUTS, "QB", 93.54) is None

    def test_boundary_exactly_5_renders(self):
        from dashboard_services.rookie_api import _cohort_stats
        # An 80.0 RB floors at his own band floor, 80; exactly
        # five members is enough, and the 79.0s stay out.
        members = _members(5, 82.0, 300.0) + _members(20, 79.0, 300.0)
        c = _cohort_stats(members, CUTS, "RB", 80.0)
        assert c is not None
        assert c["n"] == 5
        assert c["floor"] == "80+"
        assert c["meta"] == "5 RBs graded 80+ · 2016-22"

    def test_marsh_shaped_floor_snaps_to_80(self):
        from dashboard_services.rookie_api import _cohort_stats
        # Marsh-shaped: 82.42 WR; the 80 band floor sits inside
        # [77.42, 82.42], so the cohort is 80+ and the 79.0
        # decoys stay out even though they are within five.
        members = _members(14, 80.0, 250.0) + _members(20, 79.0, 300.0)
        c = _cohort_stats(members, CUTS, "WR", 82.42)
        assert c is not None
        assert c["n"] == 14 and c["hits"] == 14 and c["pct"] == 100
        assert c["floor"] == "80+"
        assert c["meta"] == "14 WRs graded 80+ · 2016-22"

    def test_green_shaped_floor_snaps_to_70(self):
        from dashboard_services.rookie_api import _cohort_stats
        # Green-shaped: 74.89 TE; 70 sits inside [69.89, 74.89],
        # and the 69.0 decoys under it stay out.
        members = _members(6, 71.0, 200.0) + _members(20, 69.0, 300.0)
        c = _cohort_stats(members, CUTS, "TE", 74.89)
        assert c is not None
        assert c["n"] == 6 and c["hits"] == 6
        assert c["floor"] == "70+"
        assert c["meta"] == "6 TEs graded 70+ · 2016-22"

    def test_smith_shaped_floor_snaps_to_94(self):
        from dashboard_services.rookie_api import _cohort_stats
        # Smith-shaped: 98.17 WR; 94 sits inside [93.17, 98.17],
        # so the cohort is the elite band only.
        members = _members(6, 96.0, 300.0) + _members(20, 93.0, 300.0)
        c = _cohort_stats(members, CUTS, "WR", 98.17)
        assert c is not None
        assert c["n"] == 6
        assert c["floor"] == "94+"
        assert c["meta"] == "6 WRs graded 94+ · 2016-22"

    def test_printed_floor_never_rounds_up(self):
        from dashboard_services.rookie_api import _cohort_stats
        # An 87.3 RB: exact floor 82.3, printed 82 — the label
        # may only read at or below the true floor.
        members = _members(6, 85.0, 250.0) + _members(20, 82.0, 300.0)
        c = _cohort_stats(members, CUTS, "RB", 87.3)
        assert c is not None
        assert c["n"] == 6
        assert c["floor"] == "82+"
        assert c["meta"] == "6 RBs graded 82+ · 2016-22"

    def test_low_grade_floor(self):
        from dashboard_services.rookie_api import _cohort_stats
        # A 61.0 QB: no band floor inside [56, 61], so the floor
        # is 56 and everyone above it counts, no step-down.
        members = _members(50, 58.0, 50.0) + _members(5, 58.0, 400.0)
        c = _cohort_stats(members, CUTS, "QB", 61.0)
        assert c is not None
        assert c["n"] == 55 and c["hits"] == 5
        assert c["floor"] == "56+"
        assert "graded 56+" in c["line"]
        assert "top-12 season" in c["line"]
        assert [t["count"] for t in c["tiers"]] == [5, 0, 0, 50]
        assert sum(t["share"] for t in c["tiers"]) == 100.0

    def test_floor_helper_snaps(self):
        from dashboard_services.rookie_api import (
            _cohort_floor, _cohort_floor_step)
        # Snap cases: the band floor inside [grade-5, grade] wins.
        assert _cohort_floor(93.54) == 90.0   # Mestemaker
        assert _cohort_floor(82.42) == 80.0   # Marsh
        assert _cohort_floor(74.89) == 70.0   # Green
        assert _cohort_floor(98.17) == 94.0   # Smith
        assert _cohort_floor(95.0) == 94.0    # two in span: higher wins
        assert _cohort_floor(90.0) == 90.0    # the floor itself
        # No snap: the exact grade-minus-five stands.
        assert _cohort_floor(77.83) == pytest.approx(72.83)  # Baugh
        assert _cohort_floor(89.0) == 84.0
        assert _cohort_floor(69.9) == pytest.approx(64.9)
        assert _cohort_floor(61.0) == 56.0
        # Steps land on band floors they cross.
        assert _cohort_floor_step(94.0) == 90.0
        assert _cohort_floor_step(72.83) == pytest.approx(70.0)
        assert _cohort_floor_step(90.0) == 85.0
        assert _cohort_floor_step(85.0) == 80.0

    def test_missing_inputs_suppress(self):
        from dashboard_services.rookie_api import _cohort_stats
        assert _cohort_stats([], CUTS, "RB", 84.0) is None
        assert _cohort_stats(_members(30, 85.0, 250.0), {}, "RB", 84.0) is None
        assert _cohort_stats(_members(30, 85.0, 250.0), CUTS, "RB", None) is None
        # Partial cutoffs (a tier rank missing) suppress too.
        assert _cohort_stats(_members(30, 85.0, 250.0),
                             {"RB": {24: 191.0}}, "RB", 84.0) is None


# ── class z-score ────────────────────────────────────────────────

class TestClassZ:
    def test_known_value(self):
        from dashboard_services.rookie_api import _class_z
        grades = [50.0, 60.0, 70.0, 80.0, 90.0] * 3  # mean 70, sd ~14.14
        z = _class_z(90.0, grades)
        assert z == pytest.approx(1.41, abs=0.01)

    def test_small_population_hides(self):
        from dashboard_services.rookie_api import _class_z
        assert _class_z(90.0, [50.0] * 9) is None

    def test_no_spread_hides(self):
        from dashboard_services.rookie_api import _class_z
        assert _class_z(70.0, [70.0] * 12) is None


# ── grade trajectory ─────────────────────────────────────────────

class TestTrajectory:
    def _snaps(self):
        base = date(2026, 10, 9)
        pts = [(0, 20.0), (1, 45.0), (3, 30.0), (7, 78.0),
               (23, 80.7), (53, 93.5), (58, 93.5)]
        return [(base + timedelta(days=d), s) for d, s in pts]

    def test_anchor_skips_ramp_and_reaches_30_days_back(self):
        from dashboard_services.rookie_api import _trajectory_for
        t = _trajectory_for(self._snaps(), 93.54)
        assert t is not None
        # Latest is day 58; the anchor is day 23 (the latest
        # snapshot at least 30 days earlier, past the first week).
        assert t["from_score"] == 80.7
        assert t["from_date"] == "2026-11-01"
        assert t["to_score"] == 93.5

    def test_no_movement_no_line(self):
        from dashboard_services.rookie_api import _trajectory_for
        snaps = [(date(2026, 10, 1), 80.0), (date(2026, 11, 15), 80.0),
                 (date(2026, 12, 1), 80.0)]
        assert _trajectory_for(snaps, 80.0) is None

    def test_short_history_no_line(self):
        from dashboard_services.rookie_api import _trajectory_for
        snaps = [(date(2026, 11, 20), 70.0), (date(2026, 12, 1), 75.0)]
        assert _trajectory_for(snaps, 75.0) is None

    def test_duplicate_dates_collapse(self):
        from dashboard_services.rookie_api import _trajectory_for
        snaps = [(date(2026, 10, 1), 60.0), (date(2026, 10, 1), 62.0),
                 (date(2026, 10, 20), 70.0), (date(2026, 12, 5), 75.0)]
        t = _trajectory_for(snaps, 75.0)
        assert t is not None and t["from_score"] == 70.0


# ── payload wiring ───────────────────────────────────────────────

class _Result:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeDetailConn:
    """Serves the source-data queries; every other table raises,
    which the detail builder fail-softs around by design (the
    pattern from test_prospect_modal_consistency)."""

    def execute(self, sql, params=None):
        if "rookie_prospect_source_data" in sql:
            return _Result([])
        raise Exception("table not faked")

    def rollback(self):
        pass


def _detail(monkeypatch, row):
    import dashboard_services.db as db
    from dashboard_services.rookie_api import _get_prospect_detail

    @contextlib.contextmanager
    def fake_get_conn(*a, **kw):
        yield _FakeDetailConn()

    monkeypatch.setattr(db, "get_conn", fake_get_conn)
    return _get_prospect_detail(row["player_id"], row)


class TestPayloadWiring:
    def test_detail_attaches_the_three_pieces(self, monkeypatch):
        import dashboard_services.rookie_api as ra
        monkeypatch.setattr(
            ra, "_prospect_cohort",
            lambda pos, grade: {"line": "L", "n": 21})
        monkeypatch.setattr(ra, "_live_class_z", lambda row: 1.53)
        monkeypatch.setattr(
            ra, "_grade_trajectory",
            lambda pid, cur: {"from_score": 80.7,
                              "from_date": "2026-11-01",
                              "to_score": 93.5})
        row = {"player_id": "wire-test", "position": "QB",
               "prospect_score": 93.54, "draft_class_year": 2027}
        detail = _detail(monkeypatch, row)
        assert detail["cohort"] == {"line": "L", "n": 21}
        assert detail["class_z"] == 1.53
        assert detail["trajectory"]["from_score"] == 80.7

    def test_builder_failure_leaves_nulls(self, monkeypatch):
        import dashboard_services.rookie_api as ra

        def boom(*a, **kw):
            raise RuntimeError("nope")

        monkeypatch.setattr(ra, "_prospect_cohort", boom)
        monkeypatch.setattr(ra, "_live_class_z", boom)
        monkeypatch.setattr(ra, "_grade_trajectory", boom)
        row = {"player_id": "wire-test-2", "position": "RB",
               "prospect_score": 77.83, "draft_class_year": 2027}
        detail = _detail(monkeypatch, row)
        assert detail["cohort"] is None
        assert detail["class_z"] is None
        assert detail["trajectory"] is None


# ── renderer parity ──────────────────────────────────────────────

class TestRendererParity:
    def test_both_renderers_carry_the_new_pieces(self):
        rk = _read("static/prospects.js")
        rcf = _read("static/app.js")
        for src, p in ((rk, "rk"), (rcf, "rcf")):
            assert f"function {p}RcRenderCohort" in src
            assert f"function {p}RcRenderGradeMeta" in src
            assert f'id="{p}RcCohort"' in src
            assert f'id="{p}RcGradeMeta"' in src
            assert f"{p}RcRenderCohort(r, d);" in src
            assert f"{p}RcRenderGradeMeta(r, d);" in src
            assert f"{p}RcRenderCohort(r, {{}});" in src
            assert f"{p}RcRenderGradeMeta(r, {{}});" in src
            # Graphic cohort: the host carries a caps label + meta
            # line, a stacked-bar element and a legend element the
            # renderer fills from the tier payload; the grade meta
            # renders label-over-value stat cells.
            assert f'<div class="rc-cohort" id="{p}RcCohort"' in src
            assert "rc-cohort-label\">Historical Hit Rate" in src
            assert 'class="rc-cohort-meta"></span>' in src
            assert 'class="rc-cohort-bar"></div>' in src
            assert 'class="rc-cohort-legend"></div>' in src
            assert "querySelector('.rc-cohort-meta')" in src
            assert "querySelector('.rc-cohort-bar')" in src
            assert "querySelector('.rc-cohort-legend')" in src
            assert "rc-cohort-seg t" in src
            assert "rc-cohort-chip t" in src
            assert "rc-gm-stat" in src
            assert "Class Z-Score" in src
            assert "Grade Trend" in src

    def test_new_functions_byte_consistent_modulo_prefix(self):
        rk = _read("static/prospects.js")
        rcf = _read("static/app.js")
        a = rk[rk.index("  // Cohort strip:"):rk.index("  // Production by Year:")]
        b = rcf[rcf.index("  // Cohort strip:"):rcf.index("  function rcfRcRenderChart")]
        assert a.replace("rk", "rcf").replace("RK_", "RCF_") == b

    def test_new_css_is_single_hue_and_before_the_merge_marker(self):
        css = _read("static/dashboard.css")
        marker = css.index("MERGED: icons.css")
        for sel in (".rc-cohort {", ".rc-cohort-bar {",
                    ".rc-grade-meta {", ".rc-gm-line {"):
            assert css.index(sel) < marker
        block = css[css.index(".rc-cohort {"):css.index(".rc-gm-line {") + 200]
        assert "999px" not in block
        assert "#f59e0b" not in block and "amber" not in block
