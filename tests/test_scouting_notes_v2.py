"""Scouting notes v2: _build_reasons rewrite (2026-11-27).

Kaedon asked for the prospect modal's scouting notes to be improved
after a live audit of the 2026 class (80 players, model 3.14) found:

- slot_rate / inline_rate thresholds tested fractions (>= 0.65) while
  the data is percent (0-100): 31 WRs were labelled "primary slot
  receiver" at 6% to 93% slot (Carnell Tate 10%, Chris Brazzell 6%),
  and every TE inline note said "traditional in-line TE", including
  Eli Stowers at 25% and Kenyon Sadiq at 30%.
- Filler dominated: 64/80 ended "Production came against quality
  competition" with no number, 59/80 opened with the bare
  "Limited production volume" line, and the modal's 5-note cap in
  stored order buried distinctive traits under generic leg bullets.
- Carson Beck's QB note printed a -5.5-yd aDOT from a field that is
  not a real QB depth of target.
- Sadiq opened with the bare limited-production slam despite elite
  traits, against the quality-over-production ruling (2026-11-27):
  production suppressed by circumstance (split room, short season)
  must carry that context.

v2 collects candidates with a distinctiveness priority, orders
strengths first, caps the stored list at 7, puts a real number on
every leg note, fixes the percent thresholds with honest labels at
both ends, drops the QB aDOT bullet, and adds RB receiving / QB
rushing notes from verified season fields.

HARD INVARIANT: notes-only. prospect_score and every component score
are byte-identical to the pre-v2 code for identical inputs; the panel
scores pinned below were recorded from the pre-v2 code in this repo
(skip_sagarin, no consensus) and must not move.

v3 (2026-11-29): the leg notes no longer repeat the component scores
(the Grade Breakdown already shows them). Each note is trait-first
and cites the raw evidence instead: per-game production, the
per-touch efficiency rate, the breakout season's dominator and age,
the conference by name. A size note covers the big-perimeter-target
read for WR/TE when measurables are stored.

v4 (2026-11-29): claims, not labels. Kaedon called the v3 output
bland - stat labels with numbers slotted in. The notes are now
claims about the player with the numbers as proof: a portrait line
first (size + role + headline claim), story lines (trajectory,
combined volume-and-efficiency, scoring, early production), then
the remaining strengths, context, and flags in the same voice. No
"Elite production:" / "High efficiency:" style headers anywhere.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_building.rookie_pipeline import prospect_model as pm
from test_prospect_v32 import GREEN, MESTEMAKER, SMITH


def _reasons(prospect, pos, seasons, **kw):
    """Call _build_reasons with neutral default legs, overridden by kw."""
    legs = dict(prod=60, util=50, eff=60, age_sc=60, break_sc=50,
                ath_sc=60, comp_sc=55, env_sc=50, dur_sc=80)
    legs.update(kw)
    return pm._build_reasons(
        prospect, pos, seasons,
        legs["prod"], legs["util"], legs["eff"], legs["age_sc"],
        legs["break_sc"], legs["ath_sc"], legs["comp_sc"],
        legs["env_sc"], legs["dur_sc"],
        loaded_adj=kw.get("loaded_adj"), depth_adj=kw.get("depth_adj"),
    )


def _lines(reasons):
    return [ln.strip().lstrip("• ").strip()
            for ln in reasons.split("\n") if ln.strip()]


class TestSlotAndInlineUnits:
    """Charted-data strip (2026-11-29): slot_rate / inline_rate are
    PFF-export fields, so the builder must produce NO alignment claim
    from them at any value - no slot / perimeter / inline role word
    in the portrait or anywhere else."""

    def test_slot_10_percent_produces_no_alignment_claim(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 90,
                    "receptions": 60, "receiving_yards": 900,
                    "receiving_tds": 8, "slot_rate": 10.0,
                    "conference": "Big Ten"}]
        r = _reasons({"age": 21.2}, "WR", seasons, prod=80, util=80)
        assert "slot" not in r.lower()
        assert "Outside receiver" not in r
        assert "perimeter" not in r
        assert "True X" not in r

    def test_slot_71_percent_produces_no_alignment_claim(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 90,
                    "receptions": 60, "receiving_yards": 900,
                    "receiving_tds": 8, "slot_rate": 71.0,
                    "conference": "Big Ten"}]
        r = _reasons({"age": 21.8}, "WR", seasons, prod=80, util=80)
        assert "slot" not in r.lower()
        assert "Primary slot" not in r

    def test_inline_25_percent_produces_no_alignment_claim(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 60,
                    "receptions": 45, "receiving_yards": 550,
                    "receiving_tds": 4, "inline_rate": 25.0,
                    "conference": "SEC"}]
        r = _reasons({"age": 21.5}, "TE", seasons, prod=60, util=60)
        assert "inline" not in r.lower()
        assert "Move TE" not in r
        assert "in-line" not in r.lower()

    def test_inline_72_percent_produces_no_alignment_claim(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 60,
                    "receptions": 45, "receiving_yards": 550,
                    "receiving_tds": 4, "inline_rate": 72.0,
                    "conference": "SEC"}]
        r = _reasons({"age": 21.5}, "TE", seasons, prod=60, util=60)
        assert "inline" not in r.lower()
        assert "traditional in-line" not in r


class TestQbAdotRemoved:
    def test_negative_qb_adot_produces_no_adot_bullet(self):
        # Carson Beck's live case: stored QB aDOT of -5.5.
        seasons = [{"season": 2026, "games_played": 12,
                    "pass_attempts": 264, "pass_yards": 2600,
                    "avg_depth_of_target": -5.5,
                    "pff_passing_grade": 78.8, "conference": "SEC"}]
        r = _reasons({"age": 22.0}, "QB", seasons, prod=60, util=80)
        assert "aDOT" not in r
        assert "-5.5" not in r
        # The pff_passing_grade bullet is stripped too (charted data).
        assert "Passing efficiency grade" not in r
        assert "78.8" not in r

    def test_positive_qb_adot_also_produces_no_adot_bullet(self):
        seasons = [{"season": 2026, "games_played": 12,
                    "pass_attempts": 400, "pass_yards": 3400,
                    "avg_depth_of_target": 10.5, "conference": "SEC"}]
        r = _reasons({"age": 21.0}, "QB", seasons, prod=80, util=80)
        assert "aDOT" not in r


class TestSuppressedProductionContext:
    def _sadiq_like(self):
        prospect = {"age": 21.1,
                    "athleticism": {"ras_score": 9.5}}
        seasons = [{"season": 2026, "games_played": 12, "team": "Oregon",
                    "conference": "Big Ten", "targets": 45,
                    "receptions": 32, "receiving_yards": 380,
                    "receiving_tds": 3, "inline_rate": 30.0,
                    "yards_after_catch_per_reception": 5.1,
                    "depth_rank": 2, "position_group_size": 3}]
        return prospect, seasons

    def test_sadiq_like_profile(self):
        prospect, seasons = self._sadiq_like()
        r = _reasons(prospect, "TE", seasons,
                     prod=40, util=50, eff=70, age_sc=85, break_sc=65,
                     ath_sc=95, comp_sc=77, loaded_adj=1.15)
        lines = _lines(r)
        # Never the old wrong labels or the bare slam.
        assert "traditional in-line" not in r
        assert "Limited production volume" not in r
        # Elite athleticism leads.
        assert "RAS 9.5" in lines[0]
        # The fixture's inline_rate / YAC fields are charted data:
        # no alignment or after-catch claim may be built from them.
        assert "inline" not in r.lower()
        assert "Move TE" not in r
        assert "YAC" not in r
        # Split-room context rides the production note.
        assert any("came with context" in ln and "crowded TE room" in ln
                   for ln in lines)
        # No capital text ever.
        assert "Projected pick" not in r
        assert "mock draft" not in r

    def test_low_production_without_circumstance_still_flags(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 40,
                    "receptions": 25, "receiving_yards": 300,
                    "receiving_tds": 1, "conference": "MAC"}]
        r = _reasons({"age": 22.5}, "WR", seasons,
                     prod=30, util=50, eff=50, ath_sc=50, comp_sc=55)
        assert ("His production was limited: 25 receiving yards "
                "a game was the whole of his latest-season output") in r
        assert "production score" not in r


class TestOrderingAndCap:
    def test_distinctive_notes_outrank_generic_ones(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 100,
                    "receptions": 70, "receiving_yards": 1000,
                    "receiving_tds": 9, "contested_catch_rate": 86.0,
                    "dominator_rating": 0.38, "slot_rate": 10.0,
                    "avg_depth_of_target": 14.8, "conference": "Big Ten"}]
        r = _reasons({"age": 21.2}, "WR", seasons,
                     prod=80, util=80, eff=60, age_sc=60, break_sc=50,
                     comp_sc=80)
        lines = _lines(r)
        # The fixture's contested-catch and depth-of-target fields are
        # charted data: neither may produce a note after the strip.
        assert "contested" not in r.lower()
        assert "depth of target" not in r
        # The dominator claim is the most distinctive remaining note
        # and must sit in the modal's visible top 5, ahead of the
        # generic competition note.
        idx_dom = next(i for i, ln in enumerate(lines)
                       if "ran through him" in ln)
        idx_comp = next(i for i, ln in enumerate(lines)
                        if "production came against" in ln)
        assert idx_dom < 5
        assert idx_dom < idx_comp

    def test_stored_list_capped_at_seven(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 120,
                    "receptions": 90, "receiving_yards": 1300,
                    "receiving_tds": 14, "contested_catch_rate": 86.0,
                    "dominator_rating": 0.40, "slot_rate": 71.0,
                    "yards_after_catch_per_reception": 7.0,
                    "avg_depth_of_target": 15.0, "conference": "SEC"}]
        prospect = {"age": 20.5, "early_declare": True,
                    "athleticism": {"ras_score": 9.8, "forty_yard": 4.32}}
        r = _reasons(prospect, "WR", seasons,
                     prod=95, util=90, eff=90, age_sc=90, break_sc=90,
                     ath_sc=95, comp_sc=90)
        assert len(_lines(r)) <= 7
        # Fully loaded with charted fields, still no charted claim.
        assert "contested" not in r.lower()
        assert "slot" not in r.lower()
        assert "YAC" not in r
        assert "depth of target" not in r

    def test_leg_notes_carry_evidence_not_scores(self):
        # v4: no leg score appears in any note, and no note is a stat
        # label - volume and efficiency arrive as one combined claim,
        # competition as a short standalone claim.
        seasons = [{"season": 2026, "games_played": 12, "targets": 100,
                    "receptions": 70, "receiving_yards": 1000,
                    "receiving_tds": 9, "conference": "SEC"}]
        r = _reasons({"age": 21.0}, "WR", seasons,
                     prod=80, eff=85, break_sc=80, comp_sc=85)
        assert ("He paired volume with efficiency: "
                "83 receiving yards a game on 14.3 yards per catch") in r
        # No dominator evidence in this fixture, so no breakout
        # claim: a breakout bullet needs the share data behind it
        # (the traceability rule), not just a priced leg.
        assert "broke out" not in r
        assert "His production came against SEC competition" in r
        assert "score" not in r.lower()
        # The old no-number filler phrasing is gone.
        assert r.count("Production came against quality competition") == 0


class TestNewPositionNotes:
    def test_rb_receiving_role(self):
        seasons = [{"season": 2026, "games_played": 12,
                    "rush_attempts": 200, "rush_yards": 1000,
                    "rush_tds": 10, "receptions": 40,
                    "receiving_yards": 320, "receiving_tds": 2,
                    "conference": "SEC"}]
        r = _reasons({"age": 21.0}, "RB", seasons,
                     prod=80, util=80, eff=70)
        assert ("He was a factor as a receiver: 40 catches for "
                "320 yards, 24% of his scrimmage yards") in r

    def test_qb_rushing_contribution(self):
        seasons = [{"season": 2026, "games_played": 12,
                    "pass_attempts": 380, "pass_yards": 3100,
                    "rush_attempts": 90, "rush_yards": 480,
                    "rush_tds": 7, "conference": "Big 12"}]
        r = _reasons({"age": 21.0}, "QB", seasons,
                     prod=80, util=80, eff=70)
        assert "480 yards (40 a game)" in r
        assert "7 rushing TDs" in r


class TestClaimsNotLabelsV4:
    """v4 (2026-11-29) introduced claim-shaped notes; v5
    (2026-12-04) keeps the shape, and the scout-voice amendment
    makes every claim a statement about the player that traces
    to stored data: numbers as evidence inside the claim,
    portrait first, no label prefixes, no leg score and no
    grade talk anywhere in the text."""

    def _smith_like(self):
        prospect = {"age": 21.3, "height_inches": 76, "weight_lbs": 222,
                    "school": "Ohio State"}
        seasons = [
            {"season": 2024, "games_played": 16, "receptions": 76,
             "receiving_yards": 1315, "receiving_tds": 15,
             "dominator_rating": 0.25, "conference": "Big Ten"},
            {"season": 2025, "games_played": 13, "receptions": 87,
             "receiving_yards": 1243, "receiving_tds": 12,
             "dominator_rating": 0.34, "conference": "Big Ten"},
            {"season": 2026, "games_played": 11, "targets": 110,
             "receptions": 87, "receiving_yards": 1482,
             "receiving_tds": 12, "dominator_rating": 0.49,
             "slot_rate": 12.0, "conference": "Big Ten"},
        ]
        return prospect, seasons

    def test_stacked_wr_notes_v4_voice(self):
        prospect, seasons = self._smith_like()
        r = _reasons(prospect, "WR", seasons,
                     prod=100, util=80, eff=80, age_sc=90, break_sc=98,
                     ath_sc=60, comp_sc=85)
        lines = _lines(r)
        # (a) The portrait leads: size + his team share. The fixture's
        # slot_rate is charted data, so no alignment role word ("True
        # X") may appear - the size phrase is "Big target".
        assert "Big target at 6-4, 222" in lines[0]
        assert "True X" not in r
        assert "slot" not in r.lower()
        assert "49% of Ohio State's receiving production" in lines[0]
        # (b) Volume and efficiency arrive as one combined claim.
        assert ("He paired volume with efficiency: "
                "135 receiving yards a game on 17.0 yards per catch, "
                "with 12 touchdowns in 11 games") in r
        # (c) The trajectory cites the share sequence itself.
        assert ("from 25% to 34% to 49% "
                "across his three seasons") in r
        # (d) The early-production line: first-season line + age.
        assert ("1,315 yards and 15 touchdowns at 19") in r
        # (e) Competition as a short standalone claim.
        assert "His production came against Big Ten competition" in r
        # (f) No leg score, and none of the old label prefixes.
        assert "score" not in r.lower()
        assert "Elite production:" not in r
        assert "High efficiency:" not in r

    def test_decimal_age_from_db_still_renders_early_line(self):
        # Regression: prospect dicts loaded from Postgres carry age as
        # Decimal; the early-production line does arithmetic on it and
        # crashed with TypeError before the float coercion.
        from decimal import Decimal
        prospect, seasons = self._smith_like()
        prospect = dict(prospect, age=Decimal("21.3"))
        r = _reasons(prospect, "WR", seasons,
                     prod=100, util=80, eff=80, age_sc=90, break_sc=98,
                     ath_sc=60, comp_sc=85)
        assert "1,315 yards and 15 touchdowns at 19" in r
        assert "Big target at 6-4, 222" in r

    def test_efficiency_note_drops_below_the_volume_gate(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 40,
                    "receptions": 15, "receiving_yards": 400,
                    "receiving_tds": 3, "conference": "SEC"}]
        r = _reasons({"age": 21.0}, "WR", seasons,
                     prod=60, util=50, eff=90)
        assert "High efficiency" not in r
        assert "efficiency" not in r.lower()

    def test_portrait_for_big_wr(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 90,
                    "receptions": 60, "receiving_yards": 900,
                    "receiving_tds": 8, "slot_rate": 10.0,
                    "conference": "Big Ten"}]
        prospect = {"age": 21.2, "height_inches": 75, "weight_lbs": 220}
        r = _reasons(prospect, "WR", seasons, prod=80, util=80)
        lines = _lines(r)
        # Size only: the slot_rate in the fixture is charted data and
        # earns no "True X" alignment phrase.
        assert "Big target at 6-3, 220" in lines[0]
        assert "True X" not in r

    def test_portrait_has_no_alignment_role(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 90,
                    "receptions": 60, "receiving_yards": 900,
                    "receiving_tds": 8, "slot_rate": 71.0,
                    "conference": "Big Ten"}]
        prospect = {"age": 21.2, "height_inches": 75, "weight_lbs": 220}
        r = _reasons(prospect, "WR", seasons, prod=80, util=80)
        assert "Big target at 6-3, 220" in r
        assert "Primary slot" not in r
        assert "slot" not in r.lower()
        assert "True X" not in r
        assert "perimeter" not in r

    def test_size_note_for_big_te(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 60,
                    "receptions": 45, "receiving_yards": 550,
                    "receiving_tds": 4, "inline_rate": 30.0,
                    "conference": "SEC"}]
        prospect = {"age": 21.5, "height_inches": 77, "weight_lbs": 250}
        r = _reasons(prospect, "TE", seasons, prod=60, util=60)
        assert "He measured 6-5 and 250 pounds" in r

    def test_no_size_note_without_measurables(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 90,
                    "receptions": 60, "receiving_yards": 900,
                    "receiving_tds": 8, "slot_rate": 10.0,
                    "conference": "Big Ten"}]
        r = _reasons({"age": 21.2}, "WR", seasons, prod=80, util=80)
        assert "Big perimeter target" not in r

    def test_no_portrait_without_measurables_or_role(self):
        # No height/weight, no slot rate, no dominator: the portrait
        # must not be forced - the player still gets correct, plain
        # claim notes.
        seasons = [{"season": 2026, "games_played": 12, "targets": 90,
                    "receptions": 60, "receiving_yards": 900,
                    "receiving_tds": 8, "conference": "Big Ten"}]
        r = _reasons({"age": 21.2}, "WR", seasons, prod=80, util=80)
        lines = _lines(r)
        assert len(lines) >= 2
        assert ("He was a high-volume producer: 75 receiving "
                "yards a game") in r
        assert "True X" not in r
        assert "offense runs through him" not in r
        assert "at 6-" not in r
        assert "Big target" not in r


class TestNoChartedDataClaims:
    """Charted-data strip (2026-11-29): a prospect whose season rows
    carry EVERY PFF-export field populated must still get notes with
    none of the charted claims. Kaedon's licensing rule: PFF consumer
    data is personal/non-commercial only, so charted fields may not
    appear in the product's notes."""

    BANNED_MARKERS = ["slot", "inline", "in-line", "contested", "yac",
                      "depth of target", "adot", "breakaway",
                      "elusive", "avoided", "drop rate", "perimeter",
                      "true x", "primary slot", "move te",
                      "passing efficiency grade"]

    def _assert_clean(self, r):
        low = r.lower()
        for marker in self.BANNED_MARKERS:
            assert marker not in low, f"banned marker {marker!r} in: {r}"

    def test_wr_fully_loaded_with_charted_fields(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 110,
                    "receptions": 75, "receiving_yards": 1150,
                    "receiving_tds": 11, "dominator_rating": 0.36,
                    "slot_rate": 71.0, "wide_rate": 25.0,
                    "contested_catch_rate": 86.0,
                    "contested_catch_rate_rp": 68.0,
                    "yards_after_catch_per_reception": 7.2,
                    "avg_depth_of_target": 15.2, "drop_rate": 3.1,
                    "avoided_tackles": 18, "grades_offense": 88.4,
                    "success_rate_vs_press": 72.0,
                    "success_rate_vs_man": 70.0,
                    "success_rate_vs_zone": 74.0,
                    "route_target_rate": 28.0,
                    "conference": "SEC"}]
        prospect = {"age": 21.4, "height_inches": 75, "weight_lbs": 205,
                    "school": "LSU"}
        r = _reasons(prospect, "WR", seasons,
                     prod=88, util=82, eff=84, age_sc=80, break_sc=85,
                     ath_sc=70, comp_sc=85)
        assert _lines(r)  # notes still exist, just clean
        self._assert_clean(r)

    def test_lemon_shaped_profile(self):
        # Makai Lemon's live case: 5-11 slot with elite contested and
        # YAC numbers stored from the PFF export. His stored notes
        # printed "Primary slot at 5-11, 195", "71% contested catch
        # rate" and "6.4 YAC/reception" before the strip.
        seasons = [{"season": 2026, "games_played": 12, "targets": 105,
                    "receptions": 79, "receiving_yards": 1156,
                    "receiving_tds": 11, "dominator_rating": 0.34,
                    "slot_rate": 70.6, "contested_catch_rate": 71.0,
                    "yards_after_catch_per_reception": 6.4,
                    "conference": "Big Ten"}]
        prospect = {"age": 21.8, "height_inches": 71, "weight_lbs": 195,
                    "school": "USC"}
        r = _reasons(prospect, "WR", seasons,
                     prod=90, util=85, eff=80, age_sc=85, break_sc=90,
                     ath_sc=65, comp_sc=95)
        self._assert_clean(r)
        assert "Primary slot" not in r

    def test_te_fully_loaded_with_charted_fields(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 70,
                    "receptions": 52, "receiving_yards": 640,
                    "receiving_tds": 6, "dominator_rating": 0.22,
                    "inline_rate": 72.0, "slot_rate": 20.0,
                    "contested_catch_rate": 80.0,
                    "yards_after_catch_per_reception": 5.0,
                    "drop_rate": 2.0, "grades_offense": 85.0,
                    "conference": "SEC"}]
        prospect = {"age": 21.6, "height_inches": 77, "weight_lbs": 250,
                    "school": "Georgia"}
        r = _reasons(prospect, "TE", seasons,
                     prod=75, util=70, eff=72, age_sc=75, break_sc=80,
                     ath_sc=70, comp_sc=85)
        self._assert_clean(r)

    def test_rb_fully_loaded_with_charted_fields(self):
        seasons = [{"season": 2026, "games_played": 12,
                    "rush_attempts": 210, "rush_yards": 1250,
                    "rush_tds": 13, "receptions": 30,
                    "receiving_yards": 260, "receiving_tds": 2,
                    "breakaway_percentage": 22.0,
                    "elusive_rating": 131.5, "avoided_tackles": 64,
                    "yards_after_catch_per_reception": 8.1,
                    "grades_offense": 90.2, "conference": "Big Ten"}]
        r = _reasons({"age": 21.0}, "RB", seasons,
                     prod=88, util=85, eff=85, age_sc=80, break_sc=80,
                     ath_sc=80, comp_sc=85)
        self._assert_clean(r)

    def test_qb_fully_loaded_with_charted_fields(self):
        seasons = [{"season": 2026, "games_played": 12,
                    "pass_attempts": 390, "pass_yards": 3300,
                    "pass_tds": 28, "rush_attempts": 70,
                    "rush_yards": 320, "rush_tds": 5,
                    "pff_passing_grade": 92.4, "grades_passing": 92.4,
                    "avg_depth_of_target": 9.8,
                    "conference": "SEC"}]
        r = _reasons({"age": 21.5}, "QB", seasons,
                     prod=85, util=80, eff=80, age_sc=80, break_sc=70,
                     ath_sc=70, comp_sc=85)
        self._assert_clean(r)
        assert "92.4" not in r


class TestScoresUnchanged:
    """Panel scores recorded from the pre-v2 code (skip_sagarin, no
    consensus dict). Notes are text only; these must not move.
    (3.21 re-pin: the values below are the B2 peak-share dock's
    prices - Smith 94.66 -> 94.54, Green 77.12 -> 77.24,
    Mestemaker 84.6 -> 84.08; the notes layer still moves
    nothing.)"""

    @pytest.mark.parametrize("fixture,expected", [
        (SMITH, 94.54), (GREEN, 77.24), (MESTEMAKER, 84.08),
    ])
    def test_panel_scores_byte_identical(self, fixture, expected):
        # Pin the run calendar: the pins were recorded in-season
        # (December 2026), and durability's in-progress denominator
        # legitimately moves with the calendar in the unpinned path.
        # This guard exists to prove the NOTES layer moves nothing,
        # not to freeze the calendar.
        from datetime import date as _date
        r = pm.score_prospect(copy.deepcopy(fixture), None,
                              skip_sagarin=True, _today=_date(2026, 12, 15))
        assert r["prospect_score"] == expected
        assert "Projected pick" not in r["key_reasons"]
        assert "mock draft" not in r["key_reasons"]
