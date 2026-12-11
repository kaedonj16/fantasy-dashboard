"""Model 3.26 - WR split-room production relief.

The WR analogue of the RB Arm A split-room relief (3.25), built
at the BROADER configuration of the split-room lab
(splitroom_wr_rb_lab_2026-12-04): the shipped RB parameters do
NOT transfer - the floor-90 / dose-0.50 point regresses the
early holdout half (TOT P -0.0014) - while the broader point
(floor 85, dose 0.25) is the only family with positive evidence
in BOTH holdout halves (20 historical fires; Pickens and
McConkey among them).

Mechanism: WR only, latest college season.
  (i)   payload efficiency - production >= 25;
  (ii)  within-room receiving share <= 0.45, where share =
        receiving yards / total receiving yards of the scored
        WR/TE pool on that team-season (receiving yards, NOT
        targets - the historical feed carries no targets, so a
        target share is uncomputable on the gated classes);
  (iii) the room's top other pass-catcher (WR/TE) took MORE
        receiving yards, and that pass-catcher's first-pass
        talent grade is >= 85. A TE can be the suppressor.
Treatment mirrors Arm A's treatment point exactly: priced
production moves 25% toward priced efficiency at blend stage;
payload legs, the B2 census and the trim are untouched.

Gate (yardstick panel TOT/PEAK/PPG, built arm vs the composed
3.26-minus-WR control): no regression in either holdout
direction, Poor flat, other positions byte-identical.
"""
import os
import sys

import pytest

pytest.importorskip("pandas")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data_building"))

os.environ.setdefault("PROSPECT_MODEL", "v3")

from rookie_pipeline import prospect_model as pm  # noqa: E402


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


def _wr(pid, name, seasons, age=21.5, **kw):
    p = {"player_id": pid, "name": name, "position": "WR",
         "school": kw.pop("school", "State U"), "age": age,
         "seasons": seasons, "athleticism": kw.pop("athleticism", None)}
    p.update(kw)
    return p


def _fake_score(pid, grade, prod=None, eff=None):
    return {"player_id": pid, "prospect_score": grade,
            "production_score": prod, "efficiency_score": eff}


# ── version ─────────────────────────────────────────────────────

def test_model_version_is_326():
    assert pm.MODEL_VERSION == "3.28"


# ── the split-room shape, end to end ────────────────────────────

def _star_wr():
    return _wr("STAR", "Star Receiver", [
        _season(2023, "State U", rec=78, rec_yds=1240, tgts=112,
                gp=13, dom=0.36, conf="SEC"),
        _season(2024, "State U", rec=96, rec_yds=1560, tgts=138,
                gp=13, dom=0.44, conf="SEC"),
        _season(2025, "State U", rec=108, rec_yds=1740, tgts=152,
                gp=13, dom=0.48, conf="SEC")],
        age=20.5,
        athleticism={"forty_yard": 4.38, "weight_lbs": 205,
                     "vertical_inches": 40, "broad_jump_in": 132},
        recruiting={"stars": 5, "composite_rating": 0.995,
                    "national_rank": 2, "position_rank": 1,
                    "recruit_class_year": 2023,
                    "committed_school": "State U"})


def _suppressed_wr():
    # Low volume, elite per-catch efficiency, in the star's room:
    # the rate-vs-volume divergence the mechanism prices.
    return _wr("SUPP", "Split Receiver", [
        _season(2024, "State U", rec=26, rec_yds=560, tgts=38,
                dom=0.10),
        _season(2025, "State U", rec=32, rec_yds=760, tgts=46,
                dom=0.13)], age=21.8)


def test_wr_fires_for_the_split_room_shape():
    star, supp = _star_wr(), _suppressed_wr()
    scores = {s["player_id"]: s for s in
              pm.score_all_prospects([star, supp], {}, skip_sagarin=True)}
    assert scores["STAR"]["prospect_score"] >= 85.0
    trig = pm._wr_split_room_relief_triggers([star, supp],
                                             list(scores.values()))
    assert trig == {"SUPP"}
    solo = pm.score_prospect(supp, {}, skip_sagarin=True)
    assert scores["SUPP"]["prospect_score"] > solo["prospect_score"]


def test_wr_payload_legs_not_rewritten():
    supp = _suppressed_wr()
    first = pm.score_prospect(supp, {}, skip_sagarin=True)
    assert first["efficiency_score"] - first["production_score"] >= 25.0
    treated = pm.score_prospect(supp, {}, skip_sagarin=True,
                                _wr_split_room_relief=True)
    assert treated["prospect_score"] > first["prospect_score"]
    # payload legs are NOT rewritten by the relief
    assert treated["production_score"] == first["production_score"]
    assert treated["efficiency_score"] == first["efficiency_score"]


def test_wr_dose_is_a_quarter_on_priced_values():
    # Capture the priced lists the blend actually receives, with
    # and without the flag: the treated list must be identical
    # except production, moved exactly 0.25 of the way to the
    # priced efficiency. (The RB dose is 0.5; the WR lab point
    # is 0.25 - pin the number, not just the direction.)
    supp = _suppressed_wr()
    captured = {}
    orig_blend = pm._blend_grade

    def recorder(priced, pos=None, **kw):
        captured.setdefault("lists", []).append(
            [(n, w, v) for n, w, v in priced])
        return orig_blend(priced, pos, **kw)

    pm._blend_grade = recorder
    try:
        pm.score_prospect(supp, {}, skip_sagarin=True)
        pm.score_prospect(supp, {}, skip_sagarin=True,
                          _wr_split_room_relief=True)
    finally:
        pm._blend_grade = orig_blend
    base, treated = captured["lists"]
    bvals = {n: v for n, _, v in base}
    tvals = {n: v for n, _, v in treated}
    assert set(bvals) == set(tvals)
    for n in bvals:
        if n != "production":
            assert tvals[n] == bvals[n]
    assert tvals["production"] == pytest.approx(
        bvals["production"]
        + 0.25 * (bvals["efficiency"] - bvals["production"]))


# ── trigger discipline (fake first-pass scores) ─────────────────

def test_wr_share_above_45_blocks():
    # The candidate himself is the room's top receiver (share
    # 1500/2300 > .45): no relief, however efficient he was.
    lead = _wr("SUPP", "Lead Receiver", [
        _season(2025, "State U", rec=100, rec_yds=1500, dom=0.40)])
    mate = _wr("MATE", "Mate Receiver", [
        _season(2025, "State U", rec=55, rec_yds=800, dom=0.20)])
    scores = [_fake_score("SUPP", 60.0, prod=40.0, eff=80.0),
              _fake_score("MATE", 95.0, prod=85.0, eff=85.0)]
    trig = pm._wr_split_room_relief_triggers([lead, mate], scores)
    assert trig == set()


def test_wr_suppressor_below_85_blocks():
    supp = _suppressed_wr()
    mate = _wr("MATE", "Mate Receiver", [
        _season(2025, "State U", rec=110, rec_yds=1700, dom=0.30)])
    scores = [_fake_score("SUPP", 57.0, prod=28.0, eff=83.0),
              _fake_score("MATE", 84.9, prod=80.0, eff=88.0)]
    trig = pm._wr_split_room_relief_triggers([supp, mate], scores)
    assert trig == set()


def test_wr_gap_below_25_blocks():
    supp = _suppressed_wr()
    mate = _wr("MATE", "Mate Receiver", [
        _season(2025, "State U", rec=110, rec_yds=1700, dom=0.30)])
    scores = [_fake_score("SUPP", 57.0, prod=60.0, eff=84.0),
              _fake_score("MATE", 95.0, prod=85.0, eff=88.0)]
    trig = pm._wr_split_room_relief_triggers([supp, mate], scores)
    assert trig == set()


def test_wr_te_suppressor_allowed():
    # The suppressor pool is WR+TE: an elite tight end who
    # out-gained the candidate suppresses exactly like a WR
    # (the Pickens/McConkey-behind-Bowers shape).
    supp = _suppressed_wr()
    te = {"player_id": "TE1", "name": "Star Tight End",
          "position": "TE", "school": "State U", "age": 21.0,
          "seasons": [_season(2025, "State U", rec=88,
                              rec_yds=1250, dom=0.30)],
          "athleticism": None}
    scores = [_fake_score("SUPP", 57.0, prod=28.0, eff=83.0),
              _fake_score("TE1", 96.5, prod=88.0, eff=86.0)]
    trig = pm._wr_split_room_relief_triggers([supp, te], scores)
    assert trig == {"SUPP"}


def test_wr_qb_never_in_suppressor_pool():
    # A quarterback's receiving line (a trick-play catch) must
    # not enter the receiving table at all: even a 95-graded QB
    # credited with the room's top receiving yards changes
    # nothing.
    supp = _suppressed_wr()
    qb = {"player_id": "QB1", "name": "Passing Qb", "position": "QB",
          "school": "State U", "age": 21.0,
          "seasons": [_season(2025, "State U", rec=99,
                              rec_yds=2400)],
          "athleticism": None}
    scores = [_fake_score("SUPP", 57.0, prod=28.0, eff=83.0),
              _fake_score("QB1", 95.0, prod=85.0, eff=85.0)]
    trig = pm._wr_split_room_relief_triggers([qb, supp], scores)
    assert trig == set()


def test_wr_te_candidate_does_not_fire():
    # Relief is WR-only: a TE with the suppressed shape is not
    # a candidate, even behind an elite WR.
    te = {"player_id": "TEC", "name": "Split Tight End",
          "position": "TE", "school": "State U", "age": 21.8,
          "seasons": [_season(2025, "State U", rec=32,
                              rec_yds=760, dom=0.13)],
          "athleticism": None}
    star = _wr("MATE", "Mate Receiver", [
        _season(2025, "State U", rec=110, rec_yds=1700, dom=0.30)])
    scores = [_fake_score("TEC", 57.0, prod=28.0, eff=83.0),
              _fake_score("MATE", 95.0, prod=85.0, eff=88.0)]
    trig = pm._wr_split_room_relief_triggers([te, star], scores)
    assert trig == set()


def test_wr_marsh_shape_does_not_fire():
    # The named case (Nick Marsh, 2027, Indiana): on the built
    # model's legs his production (83.99) sits level with his
    # efficiency (84.74) - a 0.75 gap, nowhere near 25 - and his
    # roommate Charlie Becker (first-pass 92.84, more receiving
    # yards) clears the floor without mattering. A featured
    # receiver in a two-man room is not a suppressed one; the
    # mechanism must leave him exactly where he is.
    marsh = _wr("MARSH", "Featured Receiver", [
        _season(2025, "Indiana", rec=54, rec_yds=846, dom=0.34)],
        school="Indiana")
    becker = _wr("BECKER", "Roommate Receiver", [
        _season(2025, "Indiana", rec=64, rec_yds=1246, dom=0.40)],
        school="Indiana")
    scores = [_fake_score("MARSH", 84.46, prod=83.99, eff=84.74),
              _fake_score("BECKER", 92.84, prod=88.0, eff=86.0)]
    trig = pm._wr_split_room_relief_triggers([marsh, becker], scores)
    assert trig == set()


# ── flag scoping ────────────────────────────────────────────────

def test_wr_flag_scoped_to_wr_and_rb_flag_scoped_to_rb():
    supp = _suppressed_wr()
    plain = pm.score_prospect(supp, {}, skip_sagarin=True)
    rb_flagged = pm.score_prospect(supp, {}, skip_sagarin=True,
                                   _rb_split_room_relief=True)
    # The RB flag does nothing for a WR file.
    assert rb_flagged["prospect_score"] == plain["prospect_score"]
