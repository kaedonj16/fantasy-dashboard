"""Self-derived metrics surface (2026-11-29): the prospect modal's
Metric Breakdown list gains entries built from fields the pipeline
derives itself from free feeds (the PBP rushing reads on the source
rows, migration 061, and team pass rate from CFBD team totals). The
entries render as ordinary rows of that existing list, never as a
section of their own.

Provenance rules pinned here: vendor-loaded charting columns (the
PFF export family) and the modeled routes family are never read by
the payload builder, and the four QB eval columns are not surfaced
either (adjusted completion % and turnover-worthy rate were PFF
metrics dropped from the pipeline; performance-vs-top-defenses and
the conference-table SOS are modeled proxy indexes, not measured
derivations).

Synthetic data only; no DB needed.
"""

import os
import sys

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


RB_ROW = {
    "season": 2025, "pbp_rush_att": 214, "pbp_exp12_rate": 0.132,
    "pbp_exp20_rate": 0.065, "pbp_stuff_ctx": -0.032,
    "team_pass_rate": 0.583,
}

BANNED_FIELDS = (
    # PFF-export loaded columns (licensed, personal use only).
    "slot_rate", "wide_rate", "inline_rate", "contested_catch_rate",
    "drop_rate", "avoided_tackles", "elusive_rating",
    "breakaway_percentage", "grades_offense", "grades_pass_block",
    "grades_pass_route", "pff_rushing_grade", "pff_passing_grade",
    "success_rate_vs_press", "success_rate_vs_man",
    "success_rate_vs_zone", "contested_catch_rate_rp",
    "tackle_break_rate", "route_target_rate", "big_time_throw_rate",
    "adjusted_completion_rate", "pressure_to_sack_rate",
    "avg_depth_of_target", "yards_after_catch",
    "yards_after_catch_per_reception",
    # Modeled routes family (estimates, never measurements).
    "eval_routes_run", "eval_yprr", "eval_tprr",
    "eval_yac_per_att", "eval_mtf_per_att",
    # QB eval columns dropped on provenance review (see module doc).
    "eval_adjusted_comp_pct", "eval_twp_rate", "eval_perf_vs_top_def",
    "eval_player_level_sos",
)


def _by_label(entries):
    return {e["label"]: e for e in entries}


class TestDerivedMetricsBuilder:
    def test_rb_profile_carries_all_entries(self):
        from dashboard_services.rookie_api import _derived_metrics
        entries = _derived_metrics("RB", [RB_ROW])
        by = _by_label(entries)
        assert by["Carries of 12+ yards"]["value"] == "13.2%"
        assert by["Carries of 20+ yards"]["value"] == "6.5%"
        assert by["Stuff rate vs. teammates"]["value"] == "-3.2 pts"
        assert by["Charted carries"]["value"] == "214"
        assert by["Team pass rate"]["value"] == "58.3%"
        for e in entries:
            assert e["detail"]

    def test_latest_season_with_data_wins(self):
        from dashboard_services.rookie_api import _derived_metrics
        older = dict(RB_ROW, season=2024)
        newer = {"season": 2025, "pbp_exp12_rate": 0.10,
                 "team_pass_rate": None}
        entries = _derived_metrics("RB", [older, newer])
        by = _by_label(entries)
        # The RB block prices off the newest season carrying PBP
        # data; fields that season never stored do not fall back
        # to the older season's reads.
        assert by["Carries of 12+ yards"]["value"] == "10.0%"
        assert "Carries of 20+ yards" not in by
        assert "Charted carries" not in by
        # Team pass rate takes its own latest stored season.
        assert by["Team pass rate"]["value"] == "58.3%"

    def test_positive_stuff_value_gets_a_plus_sign(self):
        from dashboard_services.rookie_api import _derived_metrics
        row = dict(RB_ROW, pbp_stuff_ctx=0.021)
        by = _by_label(_derived_metrics("RB", [row]))
        assert by["Stuff rate vs. teammates"]["value"] == "+2.1 pts"

    def test_empty_when_nothing_stored(self):
        from dashboard_services.rookie_api import _derived_metrics
        assert _derived_metrics("RB", []) == []
        assert _derived_metrics("RB", [{"season": 2025}]) == []
        assert _derived_metrics("QB", [{}]) == []

    def test_rb_block_is_position_gated(self):
        from dashboard_services.rookie_api import _derived_metrics
        by = _by_label(_derived_metrics("WR", [RB_ROW]))
        assert "Carries of 12+ yards" not in by
        assert by["Team pass rate"]["value"] == "58.3%"

    def test_qb_eval_columns_are_never_surfaced(self):
        from dashboard_services.rookie_api import _derived_metrics
        row = {
            "season": 2025, "team_pass_rate": 0.61,
            "eval_adjusted_comp_pct": 71.2, "eval_twp_rate": 2.4,
            "eval_perf_vs_top_def": 55.0, "eval_player_level_sos": 0.97,
            "eval_routes_run": 0.0, "eval_yprr": 0.0, "eval_tprr": 0.0,
        }
        entries = _derived_metrics("QB", [row])
        assert [e["label"] for e in entries] == ["Team pass rate"]


class TestProvenanceGuard:
    def test_builder_region_reads_no_banned_fields(self):
        src = _read("dashboard_services/rookie_api.py")
        start = src.index("Self-derived metrics surface")
        end = src.index("def _get_prospect_detail")
        region = src[start:end]
        for name in BANNED_FIELDS:
            assert name not in region, name


class TestDetailPayload:
    def test_detail_carries_empty_derived_metrics_without_db(self):
        from dashboard_services.rookie_api import _get_prospect_detail
        detail = _get_prospect_detail(
            "derived-test", {"player_id": "derived-test",
                             "position": "RB"})
        assert detail["derived_metrics"] == []


class TestRenderers:
    def test_page_entries_render_inside_metric_breakdown(self):
        page = (_read("dashboard_services/pages/rookies_page.py")
                + "\n" + _read("static/prospects.js"))
        # No standalone derived section remains anywhere.
        assert "Derived from Play-by-Play" not in page
        assert "RenderDerived" not in page
        assert "RcDerived" not in page
        # The merge lives in the Metric Breakdown renderer and its
        # row builder carries the entry's fraction (the compact
        # one-line rows replaced the stacked detail line).
        region = page[page.index("function rkRcMetricRow"):
                      page.index("function rkRcRenderNotes")]
        assert "derived_metrics" in region
        assert "rc-m-frac" in region
        assert "rkRcRenderMetrics(r, d);" in page
        # The RB rushing reads group with Efficiency by name.
        assert "'Carries of 12+ yards'" in page
        assert "'Stuff rate vs. teammates'" in page

    def test_app_entries_render_inside_metric_breakdown(self):
        app = _read("static/app.js")
        assert "Derived from Play-by-Play" not in app
        assert "RenderDerived" not in app
        assert "RcDerived" not in app
        region = app[app.index("function rcfRcMetricRow"):
                     app.index("function rcfRcRenderNotes")]
        assert "derived_metrics" in region
        assert "rc-m-frac" in region
        assert "rcfRcRenderMetrics(r, d);" in app
        assert "'Carries of 12+ yards'" in app
        assert "'Stuff rate vs. teammates'" in app

    def test_fraction_style_lives_in_dashboard_css(self):
        css = _read("static/dashboard.css")
        assert ".rc-m-frac" in css
        # The stacked per-row detail line is gone with the compact
        # one-line rows.
        assert ".rc-d-detail" not in css
