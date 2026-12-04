"""Model 3.25 - the hardened RB stack + the breakout fairness fix.

Four RB mechanisms and one all-position fairness fix, each ported
from the stack-hardening lab (rb_stack_hardening_2026-12-04) at its
holdout-surviving parameters, never the first-pass forms:

  U  RB utilization re-anchored to recorded-population quantiles
     (rush p5/p95, receiving p10/p90): earning 70 on the old
     anchors took ~20 carries/game - a true bellcow line only the
     overall RB1 posts - so the whole mid band priced as if the
     expectation for a mid RB were a bellcow workload. WR/TE
     anchors were tested for the same defect and are load-bearing;
     RB only.
  A  Split-room production relief: an RB whose latest-season
     efficiency clears his production by 25+, who took <=45% of
     his backfield's carries, and whose top carry teammate grades
     90+ (an elite suppressor) has his PRICED production moved
     halfway to his efficiency at blend stage. Payload legs, the
     B2 census and the trim are untouched.
  B  Athleticism lone-outlier exclusion: production >= 70 and
     athleticism <= 40, sitting 25+ below the second-lowest other
     core leg, drops athleticism from the priced list. The
     production floor is the binding discipline (every prod-65
     variant taxed producers at the gate); a merely mediocre
     testing day inside a mediocre file changes nothing.
  R  The production recruiting attach runs the verified matcher
     (school + season-team corroboration over a draft-7..-3
     window, alias and punctuation-squash keys, position-change
     allowance, namesake rejection) instead of a bare exact-name
     join, and a class with rankings but <50% recruiting coverage
     gets its attach run by the coverage sweep instead of sitting
     dark - the 2026 class graded all 189 prospects with the leg
     dark because no path ever re-checked a non-active class.
  +  Breakout fairness: with age missing, the breakout leg's age
     term (20% of the leg) priced at literal 0.0 and the
     underclassman floor could not fire, while the 3.21 census
     docked the same player for the same hole. The leg now
     renormalizes over its observed terms (base / 0.8, capped);
     players WITH ages are byte-identical.

Gate (yardstick panel TOT/PEAK/PPG, OPP diagnostic): the composed
stack is positive on every RB cell with Poor flat; QB/WR/TE cells
identical to control. The breakout renormalization is gate-neutral
(356 movers, every cell within +/-0.0002).
"""
import os
import sys

import pytest

pytest.importorskip("pandas")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data_building"))

os.environ.setdefault("PROSPECT_MODEL", "v3")

from rookie_pipeline import prospect_model as pm  # noqa: E402
from rookie_pipeline.recruiting_matcher import (  # noqa: E402
    RecruitingMatcher, recruiting_dict)


def _season(year, team, att=0, yds=0, rec=0, rec_yds=0, tgts=None,
            gp=12, dom=0.20, conf=None):
    s = {"season": year, "team": team, "games_played": gp,
         "rush_attempts": att, "rush_yards": yds, "rush_tds": 0,
         "receptions": rec, "receiving_yards": rec_yds,
         "targets": tgts, "dominator_rating": dom,
         "pass_attempts": 0, "pass_yards": 0, "pass_tds": 0}
    if conf:
        s["conference"] = conf
    return s


def _rb(pid, name, seasons, age=21.5, **kw):
    p = {"player_id": pid, "name": name, "position": "RB",
         "school": kw.pop("school", "State U"), "age": age,
         "seasons": seasons, "athleticism": kw.pop("athleticism", None)}
    p.update(kw)
    return p


# ── version ─────────────────────────────────────────────────────

def test_model_version_is_325():
    assert pm.MODEL_VERSION == "3.27"


# ── U: frozen quantile anchors ──────────────────────────────────

def test_u_rush_anchor_frozen_constants():
    # p5 of recorded RB rush volume: 2.385 carries/game reads 0 on
    # the rush component (the old floor, 8.0, zeroed a quarter of
    # all recorded RB seasons); p95 (21.5/game) reads 100.
    low = pm._utilization_of_season(
        {"rush_attempts": 2.385 * 12, "games_played": 12,
         "receptions": 0, "targets": None}, "RB")
    assert low == pytest.approx(0.0, abs=1e-9)  # rush 0, recv 0
    high = pm._utilization_of_season(
        {"rush_attempts": 21.5 * 12, "games_played": 12,
         "receptions": 0, "targets": None}, "RB")
    assert high == pytest.approx(55.0)  # 0.55 * 100 + 0.45 * 0


def test_u_mid_band_workload_no_longer_zero():
    # 7.1 carries/game read 0.0 on the rush component under the
    # old (8, 22) anchors; under the robust anchors it prices.
    util = pm._utilization_of_season(
        {"rush_attempts": 85, "games_played": 12,
         "receptions": 0, "targets": None}, "RB")
    assert util > 10.0


def test_u_receiving_proxy_and_targets_anchors():
    # No targets recorded -> receptions/game on (0.385, 2.917).
    proxy = pm._utilization_of_season(
        {"rush_attempts": 0, "games_played": 10, "receptions": 29.17,
         "targets": None}, "RB")
    assert proxy == pytest.approx(45.0)  # 0.45 * 100
    # Targets recorded -> targets/game on (0.885, 4.417).
    with_tgts = pm._utilization_of_season(
        {"rush_attempts": 0, "games_played": 10, "receptions": 20,
         "targets": 44.17}, "RB")
    assert with_tgts == pytest.approx(45.0)


def test_u_wr_anchors_untouched():
    # WR prices a single targets scale (2.5, wr_tgt_hi) - the
    # pre-3.25 anchor, unchanged by the RB re-anchor.
    util = pm._utilization_of_season(
        {"rush_attempts": 0, "games_played": 12, "receptions": 60,
         "targets": 90}, "WR")
    assert util == pytest.approx(
        pm._scale(90 / 12, 2.5, float(pm.UTIL_CFG["wr_tgt_hi"])))


# ── A: split-room relief ────────────────────────────────────────

def _star():
    return _rb("STAR", "Star Back", [
        _season(2023, "State U", att=225, yds=1620, rec=34, rec_yds=310,
                tgts=44, gp=13, dom=0.36, conf="SEC"),
        _season(2024, "State U", att=265, yds=1960, rec=44, rec_yds=390,
                tgts=56, gp=13, dom=0.44, conf="SEC"),
        _season(2025, "State U", att=285, yds=2180, rec=50, rec_yds=450,
                tgts=64, gp=13, dom=0.48, conf="SEC")],
        age=20.5,
        athleticism={"forty_yard": 4.40, "weight_lbs": 218,
                     "vertical_inches": 39, "broad_jump_in": 130},
        recruiting={"stars": 5, "composite_rating": 0.995,
                    "national_rank": 2, "position_rank": 1,
                    "recruit_class_year": 2023,
                    "committed_school": "State U"})


def _suppressed():
    return _rb("SUPP", "Split Back", [
        _season(2024, "State U", att=90, yds=500, dom=0.10),
        _season(2025, "State U", att=60, yds=430, rec=18,
                rec_yds=170, tgts=24, dom=0.13)], age=21.8)


def test_a_fires_for_the_split_room_shape():
    star, supp = _star(), _suppressed()
    scores = {s["player_id"]: s for s in
              pm.score_all_prospects([star, supp], {}, skip_sagarin=True)}
    assert scores["STAR"]["prospect_score"] >= 90.0
    trig = pm._rb_split_room_relief_triggers([star, supp],
                                             list(scores.values()))
    assert trig == {"SUPP"}
    solo = pm.score_prospect(supp, {}, skip_sagarin=True)
    assert scores["SUPP"]["prospect_score"] > solo["prospect_score"]


def test_a_dose_moves_production_halfway_on_priced_values():
    supp = _suppressed()
    first = pm.score_prospect(supp, {}, skip_sagarin=True)
    assert first["efficiency_score"] - first["production_score"] >= 25.0
    treated = pm.score_prospect(supp, {}, skip_sagarin=True,
                                _rb_split_room_relief=True)
    assert treated["prospect_score"] > first["prospect_score"]
    # payload legs are NOT rewritten by the relief
    assert treated["production_score"] == first["production_score"]
    assert treated["efficiency_score"] == first["efficiency_score"]


def _fake_score(pid, grade, prod=None, eff=None):
    return {"player_id": pid, "prospect_score": grade,
            "production_score": prod, "efficiency_score": eff}


def test_a_share_above_45_blocks():
    # The candidate himself is the lead back (share 260/460 > .45):
    # no relief, however efficient he was per carry.
    lead = _rb("SUPP", "Lead Back", [
        _season(2025, "State U", att=260, yds=1650, dom=0.13)])
    mate = _rb("MATE", "Mate Back", [
        _season(2025, "State U", att=200, yds=1300, dom=0.30)])
    scores = [_fake_score("SUPP", 60.0, prod=40.0, eff=80.0),
              _fake_score("MATE", 95.0, prod=85.0, eff=85.0)]
    trig = pm._rb_split_room_relief_triggers([lead, mate], scores)
    assert trig == set()


def test_a_suppressor_below_90_blocks():
    supp = _suppressed()
    mate = _rb("MATE", "Mate Back", [
        _season(2025, "State U", att=285, yds=1700, dom=0.30)])
    scores = [_fake_score("SUPP", 57.0, prod=28.0, eff=83.0),
              _fake_score("MATE", 89.9, prod=80.0, eff=88.0)]
    trig = pm._rb_split_room_relief_triggers([supp, mate], scores)
    assert trig == set()


def test_a_qb_carries_never_count_as_suppressor():
    # A rushing QB is not a backfield suppressor: his carries must
    # not enter the carry table at all (the Noah Cain case - a
    # QB's 100+ carries once read as room competition). Even a
    # 95-graded QB teammate changes nothing.
    qb = {"player_id": "QB1", "name": "Running Qb", "position": "QB",
          "school": "State U", "age": 21.0,
          "seasons": [_season(2025, "State U", att=190, yds=900)],
          "athleticism": None}
    supp = _suppressed()
    scores = [_fake_score("SUPP", 57.0, prod=28.0, eff=83.0),
              _fake_score("QB1", 95.0, prod=85.0, eff=85.0)]
    trig = pm._rb_split_room_relief_triggers([qb, supp], scores)
    assert trig == set()


# ── B: athleticism lone-outlier exclusion ───────────────────────

def _producer(athleticism_marks, production_yds=1850,
              dom1=0.40, dom2=0.44):
    return _rb("PROD", "Producer Back", [
        _season(2024, "State U", att=235, yds=production_yds, rec=36,
                rec_yds=320, tgts=46, dom=dom1),
        _season(2025, "State U", att=250, yds=production_yds + 150,
                rec=40, rec_yds=360, tgts=50, dom=dom2)],
        athleticism=athleticism_marks)


def test_b_excludes_lone_outlier_athleticism():
    slow = _producer({"forty_yard": 4.62, "weight_lbs": 218})
    slower = _producer({"forty_yard": 4.78, "weight_lbs": 218})
    g_slow = pm.score_prospect(slow, {}, skip_sagarin=True)
    g_slower = pm.score_prospect(slower, {}, skip_sagarin=True)
    assert g_slow["production_score"] >= 70.0
    assert g_slow["athleticism_score"] <= 40.0
    assert g_slower["athleticism_score"] < g_slow["athleticism_score"]
    # The leg is OUT of the price: worse testing cannot move the
    # grade. (Priced, the slower file would grade strictly lower.)
    assert g_slower["prospect_score"] == pytest.approx(
        g_slow["prospect_score"])


def test_b_production_floor_is_binding():
    # Same terrible testing, mediocre production: NO exclusion -
    # the leg stays in the price (the floor is what separates the
    # treatment cohort from the thin files it would subsidize).
    thin = _producer({"forty_yard": 4.85, "weight_lbs": 218},
                     production_yds=620, dom1=0.16, dom2=0.18)
    g = pm.score_prospect(thin, {}, skip_sagarin=True)
    assert g["production_score"] < 70.0
    untested = _producer(None, production_yds=620,
                         dom1=0.16, dom2=0.18)
    g_untested = pm.score_prospect(untested, {}, skip_sagarin=True)
    # with athleticism priced, the tested-thin file grades BELOW
    # the untested twin (whose leg is simply missing)
    assert g["prospect_score"] < g_untested["prospect_score"]


# ── breakout fairness ───────────────────────────────────────────

def _bo_seasons():
    return [
        {"season": 2023, "games_played": 12, "dominator_rating": 0.18,
         "receiving_yards": 300, "rush_yards": 700, "receptions": 20,
         "targets": 30, "team": "State U"},
        {"season": 2024, "games_played": 12, "dominator_rating": 0.34,
         "receiving_yards": 420, "rush_yards": 1100, "receptions": 30,
         "targets": 44, "team": "State U"},
        {"season": 2025, "games_played": 12, "dominator_rating": 0.41,
         "receiving_yards": 500, "rush_yards": 1250, "receptions": 36,
         "targets": 52, "team": "State U"},
    ]


def test_breakout_age_present_byte_identical():
    seasons = _bo_seasons()
    for age in (20.4, 21.9, 23.2):
        assert pm.calc_breakout_score(seasons, age, "RB") == \
            pm._calc_breakout_score_base(seasons, age, "RB")


def test_breakout_age_missing_renormalizes():
    seasons = _bo_seasons()
    base = pm._calc_breakout_score_base(seasons, None, "RB")
    assert base is not None and base > 0
    fixed = pm.calc_breakout_score(seasons, None, "RB")
    assert fixed == pytest.approx(min(100.0, base / 0.8))
    assert fixed > base


def test_breakout_none_stays_none():
    # No recorded volume at all: the leg is missing, not zero, on
    # both sides of the fix.
    ghost = [{"season": 2025, "games_played": 12, "team": "State U"}]
    assert pm.calc_breakout_score(ghost, None, "RB") is None
    assert pm.calc_breakout_score(ghost, 21.0, "RB") is None


def test_breakout_empty_file_renormalizes_like_the_lab_wrap():
    # The lab's renormalization wrapped the whole leg, including
    # its no-seasons 52.0 return: 52.0 / 0.8 = 65.0 age-missing,
    # 52.0 untouched age-present.
    assert pm.calc_breakout_score([], 21.0, "RB") == 52.0
    assert pm.calc_breakout_score([], None, "RB") == pytest.approx(65.0)


# ── R: the verified matcher ─────────────────────────────────────

def _recruit(name, year, position, school_to, rating=0.90, rid="100",
             ranking=500):
    return {"name": name, "position": position, "stars": 4,
            "rating": rating, "ranking": ranking,
            "committed_school": school_to, "committed_to": school_to,
            "cfbd_id": rid, "recruit_year": year}


def _prospect(name, position, school, seasons=()):
    return {"player_id": "P1", "name": name, "position": position,
            "school": school,
            "seasons": [{"season": 2025, "team": t} for t in seasons]}


def test_r_strict_school_match():
    m = RecruitingMatcher(
        [_recruit("Exact Name", 2022, "RB", "Nebraska")], 2026)
    row, how = m.match(_prospect("Exact Name", "RB", "Nebraska"))
    assert row is not None and how.startswith("strict")


def test_r_namesake_double_contradiction_rejected():
    # Same name, wrong school AND wrong position on every row: a
    # namesake, not a match - the pre-3.25 bare name join attached
    # him anyway. (Two rows, so the unique-row rescue cannot fire.)
    m = RecruitingMatcher(
        [_recruit("Common Name", 2022, "CB", "Georgia", rating=0.97),
         _recruit("Common Name", 2021, "OT", "Alabama",
                rating=0.85)], 2026)
    row, how = m.match(_prospect("Common Name", "RB", "Nebraska"))
    assert row is None


def test_r_chase_roberts_og_row_never_matches():
    # The only same-name row is a 2012 offensive guard (6-3/280):
    # outside the draft-7..-3 window and position-incompatible.
    # The BYU wide receiver must stay dark rather than inherit an
    # offensive lineman's recruiting profile.
    og = _recruit("Chase Roberts", 2012, "OG", None, rating=0.8417,
                  rid="150071", ranking=1041)
    m = RecruitingMatcher([og], 2026)
    row, how = m.match(_prospect(
        "Chase Roberts", "WR", "BYU",
        seasons=("BYU", "BYU", "BYU", "BYU")))
    assert row is None


def test_r_star_thomas_is_not_justin_williams_thomas():
    m = RecruitingMatcher(
        [_recruit("Justin Williams-Thomas", 2022, "RB", "Tennessee",
                  rating=0.89)], 2026)
    row, how = m.match(_prospect(
        "Star Thomas", "RB", "New Mexico State",
        seasons=("New Mexico State",)))
    assert row is None


def test_r_alias_nick_singleton():
    m = RecruitingMatcher(
        [_recruit("Nick Singleton", 2022, "RB", "Penn State",
                  rating=0.986)], 2026)
    row, how = m.match(_prospect(
        "Nicholas Singleton", "RB", "Penn State",
        seasons=("Penn State",)))
    assert row is not None and how == "alias"
    assert row["rating"] == 0.986


def test_r_squash_aljay_henderson():
    m = RecruitingMatcher(
        [_recruit("Aljay Henderson", 2021, "RB", "Buffalo",
                  rating=0.8378)], 2026)
    row, how = m.match(_prospect(
        "Al-Jay Henderson", "RB", "Buffalo", seasons=("Buffalo",)))
    assert row is not None and how == "squash+school"


def test_r_position_change_stowers_shape():
    # Recruited as a QB, stored as a TE: matches only with school
    # corroboration from a season team, via the pos-change branch.
    m = RecruitingMatcher(
        [_recruit("Eli Stowers", 2021, "QB", "Texas A&M",
                  rating=0.9267)], 2026)
    row, how = m.match(_prospect(
        "Eli Stowers", "TE", "Vanderbilt",
        seasons=("New Mexico State", "Vanderbilt")))
    assert row is not None and how in ("pos-change", "window:single",
                                       "window+school")


def test_r_window_school_covid_senior():
    # Signed in draft-7 (2019): outside the strict pool, matched
    # only with school corroboration.
    m = RecruitingMatcher(
        [_recruit("Carson Beck", 2020, "QB", "Georgia",
                  rating=0.9095)], 2026)
    row, how = m.match(_prospect(
        "Carson Beck", "QB", "Georgia", seasons=("Georgia",)))
    assert row is not None and how.startswith("window")


def test_r_season_team_corroboration_transfer():
    # Stored school is the LAST school; the commitment corroborates
    # against an EARLIER season team (the transfer case).
    m = RecruitingMatcher(
        [_recruit("Tanner Koziol", 2021, "TE", "Ball State",
                  rating=0.84)], 2026)
    row, how = m.match(_prospect(
        "Tanner Koziol", "TE", "Wisconsin",
        seasons=("Ball State", "Wisconsin")))
    assert row is not None


def test_r_genuinely_dark_juco_stays_dark():
    m = RecruitingMatcher(
        [_recruit("Someone Else", 2022, "QB", "Georgia")], 2026)
    row, how = m.match(_prospect(
        "Diego Pavia", "QB", "Vanderbilt",
        seasons=("New Mexico State", "Vanderbilt")))
    assert row is None and how == "dark"


def test_r_recruiting_dict_hygiene():
    row = _recruit("Top Recruit", 2022, "QB", "Georgia",
                 rating=0.9999, ranking=1)
    d = recruiting_dict(row)
    assert d["national_rank"] == 1  # a real #1 keeps his rank
    inflated = _recruit("Inflated", 2022, "QB", "Georgia",
                    rating=0.91, ranking=1)
    assert recruiting_dict(inflated)["national_rank"] is None
