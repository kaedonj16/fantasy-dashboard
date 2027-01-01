"""Scouting notes v5 (2026-12-04, from the notes audit), with the
scout-voice amendment (same day).

The audit of all 2,817 stored notes found six defect classes; v5
is the builder that closes them. Kaedon's amendments govern the
voice: no em dashes anywhere in generated note text, and the
notes are a SCOUT's report on the player, not a grading note:
no bullet may contain the word "grade", a grade or talent
number, a point delta, or model-mechanism language (priced,
docked, blend, capital read). What the old bridge stated as
arithmetic is converted, not deleted: draft stock as a plain
fact (board standing in words for live players, the actual pick
or "went undrafted" for archive players), stature as a physical
trait line, missing evidence as a certainty line, split-room as
room context. Every bullet traces to stored data: the player's
own file, a computed pool rank, a comparables result, a
recruiting fact, or a draft fact. These tests pin the defect
censuses at zero on a sample population, the no-grade-talk lint
over the population and every scout-fact template, the scout
facts' coverage, pool-rank factuality, the comparables line,
the thin-file stub form, the language bans and gates, and the
display layer's retirement of the bare "Projected pick" append
for rows whose note already states the draft fact. Text only:
the pinned grade panel must not move.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

import copy
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_building.rookie_pipeline import prospect_model as pm
from data_building.rookie_pipeline.market_blend import (
    apply_realized_market,
)
from test_prospect_v32 import GREEN, MESTEMAKER, SMITH
from test_prospect_v325 import _star, _suppressed

EM_DASH = "\u2014"
EN_DASH = "\u2013"


def _reasons(prospect, pos, seasons, **legs):
    kw = dict(prod=60, util=50, eff=60, age_sc=60, break_sc=50,
              ath_sc=60, comp_sc=55, env_sc=50, dur_sc=80)
    kw.update(legs)
    return pm._build_reasons(prospect, pos, seasons, **kw)


# ── Sample population: repo fixtures + the audit's defect shapes ──

def _no_season(pid, name, pos):
    return {"player_id": pid, "name": name, "position": pos,
            "age": 22.5, "school": "State U", "seasons": [],
            "recruiting": None}


def _fragment_qb():
    # The D2 shape: a 1-game fragment as the latest season over a
    # real earlier season (Ta'amu's stored shape).
    return {"player_id": "FRAG", "name": "Fragment Qb",
            "position": "QB", "age": 23.0, "school": "Ole Miss",
            "seasons": [
                {"season": 2019, "games_played": 12,
                 "pass_attempts": 320, "pass_yards": 2600,
                 "pass_tds": 18, "conference": "SEC"},
                {"season": 2020, "games_played": 1,
                 "pass_attempts": 411, "pass_yards": 3885,
                 "pass_tds": 30, "conference": "SEC"}]}


def _negative_wr():
    # The D1 variant: a stored negative receiving line (a real
    # Greg Ward shape from the audit).
    return {"player_id": "NEG", "name": "Neg Wr", "position": "WR",
            "age": 22.0, "school": "Houston",
            "seasons": [{"season": 2024, "games_played": 12,
                         "targets": 60, "receptions": 40,
                         "receiving_yards": -12, "receiving_tds": 0,
                         "conference": "Big 12"}]}


def _population():
    return [
        copy.deepcopy(SMITH), copy.deepcopy(GREEN),
        copy.deepcopy(MESTEMAKER),
        _star(), _suppressed(),
        _fragment_qb(), _negative_wr(),
        _no_season("NSQB", "No Season Qb", "QB"),
        _no_season("NSRB", "No Season Rb", "RB"),
        _no_season("NSWR", "No Season Wr", "WR"),
        _no_season("NSTE", "No Season Te", "TE"),
    ]


def _scored_population():
    prospects = _population()
    scores = pm.score_all_prospects(prospects, {}, skip_sagarin=True)
    picks = {p["player_id"]: 40 + 30 * i
             for i, p in enumerate(prospects)}
    apply_realized_market(scores, prospects, picks)
    pm.append_scout_facts(scores)
    pm.append_scouting_context(scores, prospects, comp_pool=None)
    return scores


def _all_population_notes():
    return [s["key_reasons"] or "" for s in _scored_population()]


# ── Amendment 1: no em dashes, no en dashes used as dashes ───────

class TestNoEmDashes:
    def test_population_notes_have_no_em_or_en_dash(self):
        for note in _all_population_notes():
            assert EM_DASH not in note
            assert EN_DASH not in note

    def test_every_scout_fact_template_is_dash_free(self):
        for row in _scout_matrix():
            bullets = pm.build_scout_facts(row)
            assert bullets, row
            for b in bullets:
                assert EM_DASH not in b
                assert EN_DASH not in b


# ── Amendment 2: no grade talk, anywhere ────────────────────────

class TestNoGradeTalk:
    """The scout-voice lint: no bullet may contain the word
    "grade", mechanism language, or the player's own grade or
    talent number. Pinned over the generated population and over
    every scout-fact template."""
    GRADE_WORD = re.compile(r"\bgrad\w*", re.IGNORECASE)
    MECHANISM = re.compile(
        r"\b(priced|pricing|docked|docking|blend\w*|points?)\b",
        re.IGNORECASE)

    def _lint(self, note, score=None):
        assert not self.GRADE_WORD.search(note), note
        assert not self.MECHANISM.search(note), note
        assert "capital read" not in note.lower(), note
        assert "stature price" not in note.lower(), note
        if score is not None:
            for key in ("talent_score", "prospect_score"):
                v = score.get(key)
                if v is not None:
                    assert f"{float(v):.1f}" not in note, (
                        key, note)

    def test_population_notes_have_no_grade_talk(self):
        for s in _scored_population():
            self._lint(s["key_reasons"] or "", s)

    def test_every_scout_fact_template_is_grade_free(self):
        for row in _scout_matrix():
            for b in pm.build_scout_facts(row):
                self._lint(b, row)


# ── D1 census: no false-zero or negative production claims ──────

class TestD1Census:
    ZERO_RATE = re.compile(
        r"\b0(\.0)? (receiving|passing|rushing|scrimmage) yards")

    def test_no_zero_rate_claims_anywhere(self):
        for note in _all_population_notes():
            assert not self.ZERO_RATE.search(note), note

    def test_no_season_rows_get_the_stub_not_a_zero(self):
        scores = {s["player_id"]: s for s in _scored_population()}
        for pid in ("NSQB", "NSRB", "NSWR", "NSTE"):
            note = scores[pid]["key_reasons"]
            assert note.startswith("• Thin file:"), note
            assert "no production claim in either direction" in note

    def test_negative_rate_is_unprintable(self):
        scores = {s["player_id"]: s for s in _scored_population()}
        note = scores["NEG"]["key_reasons"]
        assert "-12" not in note
        assert "-0" not in note
        assert "receiving yards a game" not in note


# ── D2 census: fragment seasons never cited ─────────────────────

class TestD2Census:
    def test_fragment_rates_never_appear(self):
        scores = {s["player_id"]: s for s in _scored_population()}
        note = scores["FRAG"]["key_reasons"]
        assert "411" not in note
        assert "3885" not in note and "3,885" not in note

    def test_the_eligible_season_is_the_one_cited(self):
        scores = {s["player_id"]: s for s in _scored_population()}
        note = scores["FRAG"]["key_reasons"]
        # 2,600 yards over 12 games, from the eligible season.
        assert "217 passing yards a game" in note


# ── Thin-file stub: the five empty-note shapes (D7) ──────────────

class TestThinFileStub:
    def test_five_empty_shapes_all_produce_the_stub(self):
        # The audit's five empty notes were all no-season archive
        # rows with a priced leg or two: the stub must be non-empty
        # for every one of those shapes.
        shapes = [
            _no_season("D1", "Devonte Dedmon", "WR"),
            _no_season("D2", "Jequez Ezzard", "WR"),
            _no_season("D3", "Garrett Hudson", "TE"),
            _no_season("D4", "Davion Davis", "WR"),
            _no_season("D5", "Brayden Lenius", "WR"),
        ]
        for p in shapes:
            r = pm.score_prospect(p, None, skip_sagarin=True)
            assert r["key_reasons"].startswith("• Thin file:")
            assert "provisional" in r["key_reasons"]


# ── The scout facts: every mechanism's fact, stated plainly ─────

def _scout_matrix():
    """One constructed score row per scout-fact variant."""
    base = {"talent_score": 80.0, "prospect_score": 80.0,
            "capital_delta": None, "market_pick": None,
            "market_sources": {}, "market_realized": False,
            "notes_receipts": {}}
    rows = []

    def row(**over):
        r = copy.deepcopy(base)
        r.update(over)
        rows.append(r)
        return r

    row(notes_receipts={"split_room": {
        "kind": "RB", "suppressor_name": "Star Back", "team": "State U",
        "my_value": 60.0, "mate_value": 285.0, "delta": 8.4,
        "talent_before": 50.2, "talent_after": 58.6}})
    row(notes_receipts={"split_room": {
        "kind": "WR", "suppressor_name": "Alpha Receiver",
        "team": "State U", "my_value": 800.0, "mate_value": 1400.0,
        "delta": 3.1, "talent_before": 66.0, "talent_after": 69.1}})
    row(notes_receipts={"b2_delta": -4.2,
                        "missing_legs": ["athleticism", "recruiting"]})
    row(notes_receipts={"b2_delta": 2.6,
                        "missing_legs": ["athleticism", "environment"]})
    row(talent_score=87.1,
        notes_receipts={"stature_adj": -6.0, "stature_height": 70.0})
    row(talent_score=87.1, prospect_score=91.0, capital_delta=3.9,
        market_pick=1.0, market_sources={"actual": 1.0},
        market_realized=True)
    row(talent_score=58.6, prospect_score=53.8, capital_delta=-4.8,
        market_pick=100.0, market_sources={"actual": 100.0},
        market_realized=True)
    row(talent_score=57.0, prospect_score=47.0, capital_delta=-10.0,
        market_pick=262.0, market_sources={"below_board": 262.0},
        market_realized=True)
    row(talent_score=91.9, prospect_score=81.9, capital_delta=-10.0,
        market_pick=245.9, market_sources={"below_board": 262.0},
        market_realized=False)
    row(talent_score=60.0, prospect_score=64.5, capital_delta=4.5,
        market_pick=45.0,
        market_sources={"drafttek": 40, "sticktothemodel": 52},
        market_realized=False)
    row(talent_score=77.7, prospect_score=69.5, capital_delta=-8.2,
        market_pick=329.4,
        market_sources={"drafttek": 226, "sticktothemodel": 480},
        market_realized=False)
    return rows


class TestScoutFacts:
    MARKERS = [
        "Star Back took 285 carries to his 60 at State U",
        "Alpha Receiver out-gained him as a receiver at State U",
        "The file has no combine testing or recruiting evidence",
        "The file has no combine testing or environment context",
        "well under the size the league usually drafts",
        "He was the No. 1 overall pick in the draft",
        "He was drafted 100th overall",
        "He went undrafted",
        "No deep board currently lists him",
        "Big boards currently have him in the second round",
        "The boards are split on him: reads run from the late "
        "rounds to past the end of the draft",
    ]

    def test_every_fact_variant_fires(self):
        for row, marker in zip(_scout_matrix(), self.MARKERS):
            bullets = pm.build_scout_facts(row)
            assert any(marker in b for b in bullets), (marker, bullets)

    def test_stature_states_the_pool_pattern_not_intuition(self):
        row = _scout_matrix()[4]
        (bullet,) = pm.build_scout_facts(row)
        assert bullet.startswith("At 5-10,")
        assert "statistical outliers in the pool" in bullet

    def test_draft_fact_is_not_delta_thresholded(self):
        # A draft fact is a fact at any size: the Price shape
        # (realized pick 32, a +1.87 move that sat under the old
        # bridge's threshold) states the pick, while the sub-
        # threshold stature and missing-evidence receipts stay
        # silent.
        row = {"talent_score": 70.7, "prospect_score": 72.5,
               "capital_delta": 1.87, "market_pick": 32.0,
               "market_sources": {"actual": 32.0},
               "market_realized": True,
               "notes_receipts": {"b2_delta": -0.3,
                                  "stature_adj": -1.0,
                                  "missing_legs": ["environment"]}}
        assert pm.build_scout_facts(row) == [
            "He was drafted 32nd overall"]

    def test_end_to_end_split_room_fact_lands(self):
        scores = {s["player_id"]: s for s in _scored_population()}
        note = scores["SUPP"]["key_reasons"]
        assert "shared backfield" in note
        assert "Star Back" in note


# ── Pool ranks: computed from the scored batch, never asserted ──

def _wr_pool(hero_dom, n=10, year=2027):
    """n receivers in one class; the hero carries hero_dom, the
    rest descend from 0.50 in 0.03 steps (skipping hero_dom)."""
    doms = []
    v = 0.50
    while len(doms) < n - 1:
        if abs(v - hero_dom) > 1e-9:
            doms.append(round(v, 2))
        v -= 0.03
    prospects = []
    for i, d in enumerate([hero_dom] + doms):
        prospects.append({
            "player_id": f"P{i}", "name": f"Pool Wr {i}",
            "position": "WR", "draft_class_year": year,
            "age": 21.5, "school": "Ohio State" if i == 0 else "State U",
            "seasons": [{"season": year - 1, "games_played": 12,
                         "targets": 100, "receptions": 70,
                         "receiving_yards": 1000 - 37 * i,
                         "receiving_tds": 8,
                         "dominator_rating": d,
                         "conference": "Big Ten"}],
            "recruiting": None})
    return prospects


class TestPoolRanks:
    def _notes(self, prospects):
        scores = pm.score_all_prospects(prospects, {},
                                         skip_sagarin=True)
        pm.append_scouting_context(scores, prospects, comp_pool=None)
        return {s["player_id"]: s["key_reasons"] or ""
                for s in scores}

    def test_pool_best_share_states_first(self):
        notes = self._notes(_wr_pool(0.54))
        assert ("His 54% share of Ohio State's receiving "
                "production is the highest in the 2027 receiver "
                "pool") in notes["P0"]

    def test_third_rank_states_third(self):
        notes = self._notes(_wr_pool(0.44))
        # Pool shares: hero 0.44 behind 0.50 and 0.47.
        assert "ranks third in the 2027 receiver pool" in notes["P0"]

    def test_sixth_rank_is_silent(self):
        notes = self._notes(_wr_pool(0.35))
        # Shares ahead: 0.50, 0.47, 0.44, 0.41, 0.38 -> rank 6:
        # no share bullet, though his pool-leading per-game line
        # (a different measure) still lands.
        assert "His 35% share" not in notes["P0"]

    def test_small_pool_is_silent(self):
        notes = self._notes(_wr_pool(0.54, n=5))
        assert "receiver pool" not in notes["P0"]

    def test_at_most_two_rank_bullets(self):
        # The hero leads the pool on share, per-game yards and
        # yards per catch: exactly two rank bullets land.
        notes = self._notes(_wr_pool(0.54))
        rank_lines = [ln for ln in notes["P0"].split("\n")
                      if "pool" in ln]
        assert len(rank_lines) == 2

    def test_stated_rank_matches_the_count(self):
        # Factuality: recompute the hero's share rank from the
        # fixture values and compare with the stated ordinal.
        prospects = _wr_pool(0.47)
        notes = self._notes(prospects)
        doms = [p["seasons"][0]["dominator_rating"] for p in prospects]
        rank = 1 + sum(1 for d in doms if d > 0.47)
        assert rank == 2
        assert "ranks second in the 2027 receiver pool" in notes["P0"]


# ── Comparables: the pool's own machinery and cutoff ────────────

class TestComparables:
    def _hero(self):
        prospects = [copy.deepcopy(SMITH)]
        scores = pm.score_all_prospects(prospects, {},
                                        skip_sagarin=True)
        # The production call sites append context only after a
        # market layer, so the hero carries a market pick (the
        # similarity's capital pair prices from it).
        scores[0]["market_pick"] = 2.0
        return prospects, scores

    def _comp_row(self, hero_score, name, year, leg_shift=0.0):
        from data_building.rookie_pipeline.market_blend import (
            capital_score)
        row = {"player_id": f"C-{name}", "name": name,
               "position": "WR",
               "draft_class_year": year,
               "prospect_score": hero_score["prospect_score"],
               "draft_capital_score": capital_score(2.0, "WR")}
        for key in ("production_score", "efficiency_score",
                    "breakout_profile_score", "competition_score",
                    "athleticism_score", "age_score"):
            row[key] = (hero_score[key] or 0) + leg_shift
        return row

    def test_close_profiles_are_named_in_order(self):
        prospects, scores = self._hero()
        hero = scores[0]
        year = hero["draft_class_year"]
        pool = [self._comp_row(hero, "Comp Alpha", year - 3),
                self._comp_row(hero, "Comp Beta", year - 2,
                               leg_shift=-4.0)]
        pm.append_scouting_context(scores, prospects, comp_pool=pool)
        assert ("His closest profile matches in the pool: "
                "Comp Alpha and Comp Beta") in hero["key_reasons"]

    def test_string_typed_pool_rows_still_match(self):
        # Pool rows can arrive with string-typed numerics (the
        # stored-pool export shape): the line must still land.
        prospects, scores = self._hero()
        hero = scores[0]
        year = hero["draft_class_year"]
        row = self._comp_row(hero, "Comp Alpha", year - 3)
        row = {k: (str(v) if isinstance(v, (int, float)) else v)
               for k, v in row.items()}
        pm.append_scouting_context(scores, prospects, comp_pool=[row])
        assert ("His closest profile match in the pool: "
                "Comp Alpha") in hero["key_reasons"]

    def test_no_pool_no_line(self):
        prospects, scores = self._hero()
        pm.append_scouting_context(scores, prospects, comp_pool=None)
        assert "profile match" not in (scores[0]["key_reasons"] or "")

    def test_below_cutoff_no_line(self):
        prospects, scores = self._hero()
        hero = scores[0]
        year = hero["draft_class_year"]
        pool = [self._comp_row(hero, "Far Off", year - 3,
                               leg_shift=-55.0)]
        pm.append_scouting_context(scores, prospects, comp_pool=pool)
        assert "profile match" not in (hero["key_reasons"] or "")


# ── Language bans and claim gates (D4, spec point 4) ────────────

class TestLanguageBans:
    BANNED = ["explosiveness", "scheme", "technique", "red-zone",
              "red zone", "goal-line", "goal line", "first read",
              "traits that", "win on"]

    def test_banned_language_absent_from_population(self):
        for note in _all_population_notes():
            low = note.lower()
            for bad in self.BANNED:
                assert bad not in low, (bad, note)

    def test_workhorse_requires_14_carries(self):
        seasons = [{"season": 2026, "games_played": 12,
                    "rush_attempts": 103, "rush_yards": 596,
                    "rush_tds": 9, "receptions": 40,
                    "receiving_yards": 392, "conference": "SEC"}]
        r = _reasons({"age": 21.9}, "RB", seasons,
                     prod=72, util=85, eff=78)
        assert "workhorse" not in r.lower()
        assert "bellcow" not in r.lower()
        assert "featured back's load" not in r

    def test_featured_load_claim_at_16_carries(self):
        seasons = [{"season": 2026, "games_played": 12,
                    "rush_attempts": 200, "rush_yards": 1000,
                    "rush_tds": 10, "conference": "SEC"}]
        r = _reasons({"age": 21.0}, "RB", seasons,
                     prod=80, util=80, eff=70)
        assert "featured back's load" in r

    def test_high_volume_passing_requires_30_attempts(self):
        low = [{"season": 2026, "games_played": 12,
                "pass_attempts": 288, "pass_yards": 2600,
                "pass_tds": 20, "conference": "SEC"}]
        r = _reasons({"age": 21.0}, "QB", low, prod=80, util=85, eff=70)
        assert "heavy passing workload" not in r
        high = [dict(low[0], pass_attempts=408)]
        r = _reasons({"age": 21.0}, "QB", high, prod=80, util=85, eff=70)
        assert ("He carried a heavy passing workload: "
                "34 attempts a game") in r


# ── Coherence (D5): role and efficiency flags in the new voice ──

class TestCoherenceAndDrivers:
    def test_featured_share_gets_no_part_time_claim(self):
        # The Marsh shape: a featured share (dominator >= 0.28)
        # with a low utilization leg may carry the role flag, but
        # never a factual part-time claim the share data
        # contradicts.
        seasons = [{"season": 2026, "games_played": 12, "targets": 55,
                    "receptions": 40, "receiving_yards": 700,
                    "receiving_tds": 6, "dominator_rating": 0.30,
                    "conference": "Big Ten"}]
        r = _reasons({"age": 21.0}, "WR", seasons,
                     prod=60, util=30, eff=70)
        assert "part-time option" not in r

    def test_utilization_flag_still_fires_on_valid_targets(self):
        # The Becker guard: valid target data plus a low
        # utilization leg produces the role flag.
        seasons = [{"season": 2026, "games_played": 12, "targets": 55,
                    "receptions": 40, "receiving_yards": 700,
                    "receiving_tds": 6, "dominator_rating": 0.10,
                    "conference": "Big Ten"}]
        r = _reasons({"age": 21.0}, "WR", seasons,
                     prod=60, util=30, eff=70)
        assert "His role was limited: 4.6 targets a game" in r

    def test_efficiency_flag_fires_at_50(self):
        # The Dixon shape: efficiency 45-55 is the file's weakest
        # leg and must surface (the v4 threshold of 35 hid it).
        seasons = [{"season": 2026, "games_played": 11, "targets": 118,
                    "receptions": 86, "receiving_yards": 1170,
                    "receiving_tds": 14, "dominator_rating": 0.494,
                    "conference": "Big Ten"}]
        r = _reasons({"age": 21.0, "school": "Illinois"}, "WR", seasons,
                     prod=96, util=84, eff=50, age_sc=88, break_sc=89,
                     comp_sc=94)
        assert ("His efficiency lagged his volume: "
                "13.6 yards per catch") in r

    def test_efficiency_flag_silent_at_60(self):
        seasons = [{"season": 2026, "games_played": 12, "targets": 100,
                    "receptions": 70, "receiving_yards": 1000,
                    "receiving_tds": 9, "conference": "SEC"}]
        r = _reasons({"age": 21.0}, "WR", seasons,
                     prod=80, util=80, eff=60)
        assert "efficiency lagged" not in r


# ── Recruiting as a claim source, extremes only (spec point 6) ──

class TestRecruitingClaims:
    SEASONS = [{"season": 2026, "games_played": 12, "targets": 90,
                "receptions": 60, "receiving_yards": 900,
                "receiving_tds": 8, "conference": "SEC"}]

    def test_elite_pedigree_claims(self):
        p = {"age": 21.0, "recruiting": {
            "stars": 5, "composite_rating": 0.9994, "national_rank": 2}}
        r = _reasons(p, "WR", self.SEASONS, prod=80, util=80, eff=70)
        assert "composite recruit" in r
        assert "the No. 2 recruit in his class" in r

    def test_low_pedigree_claims_the_other_way(self):
        p = {"age": 21.0, "recruiting": {
            "stars": 2, "composite_rating": 0.80}}
        r = _reasons(p, "WR", self.SEASONS, prod=80, util=80, eff=70)
        assert "He was a 0.80 composite recruit" in r
        assert "pedigree offers no support" not in r

    def test_mid_pedigree_stays_silent(self):
        p = {"age": 21.0, "recruiting": {
            "stars": 3, "composite_rating": 0.92}}
        r = _reasons(p, "WR", self.SEASONS, prod=80, util=80, eff=70)
        assert "composite recruit" not in r
        assert "five-star recruit" not in r


# ── Display layer: scout-fact rows retire the bare pick append ──

class TestCapitalDisplayRetirement:
    def _row(self, key_reasons):
        return {"player_id": "X1", "name": "Bridged Wr",
                "position": "WR", "prospect_score": 81.9,
                "key_reasons": key_reasons,
                "projected_round": 7, "projected_pick": 246,
                "projected_pick_low": 216, "projected_pick_high": 280,
                "num_mocks_used": 5, "consensus_confidence": None}

    def test_scout_fact_row_gets_no_second_pick_line(self):
        from dashboard_services import rookie_api as ra
        noted = "• No deep board currently lists him"
        out = ra._with_capital_note(self._row(noted))
        assert out["key_reasons"] == noted

    def test_unbridged_row_still_gets_the_display_line(self):
        from dashboard_services import rookie_api as ra
        plain = "• He handled a featured back's load: 17 carries a game"
        out = ra._with_capital_note(self._row(plain))
        assert "Projected pick" in out["key_reasons"]


# ── Grades do not move (text-only change) ───────────────────────

class TestGradesUnchanged:
    def test_pinned_panel(self):
        # Pin the run calendar (see the v2 twin): the pins were
        # recorded in-season (December 2026); the unpinned durability
        # denominator moves with the calendar by design.
        from datetime import date as _date
        for fixture, expected in ((SMITH, 94.54), (GREEN, 77.24),
                                  (MESTEMAKER, 84.08)):
            r = pm.score_prospect(copy.deepcopy(fixture), None,
                                  skip_sagarin=True, _today=_date(2026, 12, 15))
            assert r["prospect_score"] == expected
