"""Value categories (monthly snapshot classification, formula_v7 port).

The reproduction tests run the production classifier
(dashboard_services.value_categories) against the Dec 11 2026 snapshot
inputs the prototype validated on — the 264-player feature rows from
results_v2.6 (slimmed to the fields the classifier reads) plus the
Superflex values walked out of the league-players payload snapshot —
and assert it reproduces insulation_v9 exactly, all 264 players keyed
by name+position (the two Antonio Williamses, RB and WR, are distinct
keys), and picks_categories for all 42 picks.

The cross-positional rank is BEST-OF, not a blend (Kaedon ruling):
the better of the player's 1QB and SF overall ranks, so a player who
is super valuable in Superflex is still a valuable asset in 1QB.
Under best-of, Caleb Williams and Brock Purdy are Blue Chip and
Jordan Love is Centerpiece. (C.J. Stroud briefly joined Blue
Chip when the best-of cap widened to 26 in the Dec 2026
error-hunt cleanup; Kaedon's calibration round reverted the
cap to 24 and he is a Centerpiece again.)

Pick rules under test: a pick's category is the value band its
price earns against the same run's classified players (floors read
off the player pool by _pick_band_floors), monotone in price by
construction. No slot map and no named-player inheritance remains:
the Jeremiah Smith hard-code (EXPECTED_PICK_PLAYERS) is deleted and
a pin asserts its absence. The picks fixture carries the live pick
values after the Dec 2026 pick-table monotonicity fix.

The loader tests pin the fail-closed contract: no snapshot (or any
read error) returns {}, and the Rankings page hides the By Category
view on {} rather than painting an empty classification as real.
"""
import json
import os

import pytest

from dashboard_services import value_categories as vc

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures",
                        "value_categories")


def _load(name):
    with open(os.path.join(FIXTURES, name)) as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def classified():
    rows = _load("rows_fixture.json")
    sf = _load("sf_fixture.json")
    for r in rows:
        r["value_sf"] = sf.get(f"{r['name']}|{r['position']}")
    return vc.compute_player_categories(rows, season_key="2026")


def test_reproduces_insulation_v9_for_all_264_players(classified):
    expected = _load("expected_categories.json")
    got = {f"{p['name']}|{p['position']}": p["category"]
           for p in classified}
    assert len(classified) == 264
    assert len(got) == 264  # name+position keys are unique (2x Williams)
    mismatches = {k: (expected.get(k), got.get(k))
                  for k in expected if expected[k] != got.get(k)}
    assert not mismatches, mismatches
    assert set(got) == set(expected)


def test_category_counts_match_the_settled_snapshot(classified):
    from collections import Counter
    counts = Counter(p["category"] for p in classified)
    # Counts after the Dec 2026 audit fix bundle (64 movers vs the
    # original insulation_v9 reproduction, each traced to a fix in
    # the PR): the pool value floor and rank tie-break are
    # production-side and do not move this fixture. What moves it:
    # Fading Asset's position-scaled caps + the performance-decline
    # rule (decline = per-game production in games played, never
    # missed games or price alone: Chase Brown and Herbert leave
    # Fading Star for Locked-In Starter because their healthy
    # production holds; Brown/Metcalf/Waddle/Montgomery enter
    # Fading Star on collapsed per-game production; Diggs reads
    # as Final Window on the percentile leg), the LIS production
    # bound + decline veto (Ferguson, Barner, Chig, Darnold out),
    # the position-general Next Man Up leg, the dead-zone Rise
    # leg, the RD track-record leg, the Final Window percentile
    # leg, the Centerpiece youth leg (Loveland in: 29 -> 30, the
    # one intentional move off the verified count), and Next
    # Wave's played-and-flashed definition (24 -> 9: zero-game
    # players out entirely, no-flash players out, bust ranks
    # out; survivors are Hampton, Odunze, Egbuka, Judkins,
    # Boston, Allen, Gordon, Sadiq, Ferguson). Meyers and
    # Flournoy land in Fading Asset HERE only because the
    # prototype rows carry no games field; in production the
    # producer guard + RD production override route them to
    # Reliable Depth.
    # Follow-up (Kaedon, Dec 2026): the RD track-record leg's
    # value alternative no longer stands on price alone -- it
    # needs a measured, non-zero PPG beside the 150+ price.
    # Exactly one mover: Stribling (value 167, PPG 0.0, no rank,
    # no starter season) Reliable Depth -> Stash. Dart keeps RD
    # on the same arm (value 189 with a real 13.7 PPG; only his
    # rank field is missing).
    # Definition audit (Kaedon, Dec 2026): every category's
    # membership re-checked against its definition as written.
    # Three general legs sharpened, 9 more movers:
    # - Centerpiece now requires a prior starter season: the
    #   label means a year-in, year-out expectation, and a
    #   first-season player has no consistency record yet (the
    #   Tate prototype). Tate, Golden, Burden, Tuten and
    #   Coleman move Centerpiece -> On the Rise, which is the
    #   definition they fit (producing now, value climbing,
    #   pedigree-insulated, unproven over time). Coleman is the
    #   deliberate exception to his older verified Centerpiece
    #   placement: the definition review overrules it.
    # - Locked-In Starter's best-of-rank production door now
    #   requires a prior starter season too: a price cannot make
    #   a first-season player "locked in". Love (RB41 PPG) and
    #   Tyson (WR63) leave; Love then also fails Reliable
    #   Depth's new price ceiling (a top-40 overall price is
    #   not "priced below the starter tiers") and lands in
    #   Stash; Tyson lands in Reliable Depth.
    # - Reliable Depth's main leg gained a PPG-rank usability
    #   ceiling (75): Klare (1.0 PPG, rank 83) and Delp (0.7,
    #   rank 88) are pedigree prices, not usable depth, and
    #   move to Stash.
    # Kaedon correction (Dec 2026), reversing the definition
    # audit's season-count gates: for YOUNG players value carries
    # real weight -- premium draft capital is itself insulation,
    # and a top-of-board price is the market pricing predicted
    # potential -- so prior seasons may gate the PRODUCTION paths
    # (Blue Chip's realized leg) but never the PEDIGREE paths.
    # Eight traced movers, all into Centerpiece:
    # - Tate, Golden, Burden, Tuten, Coleman return through the
    #   restored price/insulation bands (no season bar); Coleman
    #   restores his Dec 11 verified placement.
    # - Love (top-3 pick shape, priced 14th overall) and Tyson
    #   (top-10 pick shape, a couple of games, priced 52nd)
    #   enter through the new pedigree leg: no prior season,
    #   under 25, top-55 overall price, top-25 positional rank,
    #   insulation >= 58, premium capital when capital is known.
    #   Love was in Stash and Tyson in Reliable Depth under the
    #   reversed gates -- the two placements Kaedon called bad.
    # - Fernando Mendoza is the one collateral mover: a young
    #   QB priced 40th overall (QB13) with no prior season is
    #   the same pedigree shape, so the general leg claims him
    #   too (On the Rise -> Centerpiece).
    # Stribling stays Stash (an undrafted no-production price is
    # not premium capital), and Klare / Delp stay Stash.
    # Kaedon's questionable-label rulings (Dec 2026), one mover:
    # - Fading Asset gains a steep-decline path: a chg90 at or
    #   beyond -40 relaxes the insulation ceiling by 2 (58 ->
    #   60), because a price in freefall is itself decline
    #   evidence. Marvin Harrison Jr. (insulation 59.2, chg90
    #   -48, per-game production declining) was stranded one
    #   point above the bar in Reliable Depth; he moves to
    #   Fading Asset. Simulated over the full fixture before
    #   adoption: he is the ONLY mover -- Lamar Jackson sits in
    #   the relaxed window on price but his per-game production
    #   holds (not declining, stays Locked-In Starter), and
    #   Hampton's insulation (66) is far above the relaxed
    #   ceiling (stays Next Wave; Kaedon: trust the flashes).
    # - On the Rise's consistency read now looks at prior-season
    #   PPG LEVEL (ppg_pri_h percentile), not just season count:
    #   a main-leg riser whose prior season already produced in
    #   the top quartile at his position is proven and takes
    #   Centerpiece's production path. NO fixture mover: the
    #   prototype rows carry no ppg_pri_h, so the prior level
    #   reads unknown here; Young and Mayer stay On the Rise
    #   (in production their prior per-game level was low, which
    #   is the right-reason read the synthetic pins cover).
    # Holes-v2 follow-up (Kaedon, Dec 2026), six movers, all
    # to Reliable Depth, all out of Locked-In Starter:
    # - The tier now reads ONE starter band per position (QB
    #   12, RB 30, WR 42, TE 12 -- the 12-team starter counts,
    #   flex-inclusive at RB/WR) on BOTH legs: positional value
    #   rank inside the band AND positional PPG rank inside
    #   it, the PPG cap mandatory. The top-90 best-of value
    #   rank that stood as an alternative was a price door,
    #   and on the live snapshot it carried a QB ranked 44th
    #   at his position in PPG (Mayfield) on his Superflex
    #   price alone -- "being top 90 doesn't make you a locked
    #   in starter", and a locked-in QB is a QB1 in value AND
    #   in points. The only substitution is the healthy-sample
    #   PPG rank on an injury-shortened sample (missed >= 3),
    #   the same read Blue Chip's production leg makes.
    # - Out on the mandatory PPG cap: Mayfield (value rank
    #   22, PPG rank 31, healthy rank 23, best-of rank 86 --
    #   the door was his only way in, and every band read
    #   fails) and Herbert (PPG rank 32, missed 1, healthy
    #   rank 30: no substitution available).
    # - Out on the tightened value band (the old arms admitted
    #   a positional 24/30 at QB/TE, a QB2/TE2 price): Goff
    #   (value rank 14), Hockenson (13), Strange (15, and PPG
    #   rank 14 past the TE band besides) and Freiermuth (25).
    # - Lamar STAYS on the healthy-sample read: raw PPG rank
    #   17 is past the QB band, his healthy rank is 8, with 8
    #   missed -- the substitution exists for exactly him.
    #   Achane stays the same way (raw 46, healthy 28 inside
    #   the RB band of 30, 10 missed).
    # - Fading Asset's steep-decline ceiling aligns with Fading
    #   Star's (ins < 72): the +2 relaxation was fitted to the
    #   fixture's Harrison Jr. print (59.2) and could never reach
    #   his live insulation (67.2). NO fixture mover: the
    #   widened window holds only Hurts (Fading Star first),
    #   Harrison (already caught) and Hampton (insulation 66.1),
    #   and Hampton is spared by the steep path's relaxed-window
    #   producer read (PPG rank 34 is current production), not
    #   by the ceiling. The pedigree bust line's injury-sample
    #   protection also has no fixture mover: the prototype rows
    #   carry no games field, so the void never fires here.
    # - Centerpiece's production floor for proven players: the
    #   price bands and youth leg require a near-the-top
    #   production print -- at 2+ prior starter seasons a
    #   CURRENT one (raw or healthy rank inside the band); the
    #   prior season's level counts only at exactly 1 prior
    #   season (sophomore protection). NO fixture mover: every
    #   proven Centerpiece member passes on a current read
    #   (the closest is Garrett Wilson, raw rank 23 against
    #   the WR band of 24; Loveland passes on his healthy
    #   rank 12 against the TE band of 12). The floor's bite
    #   is pinned synthetically; its production effect lands
    #   on priced-on-reputation veterans the fixture's
    #   verified set does not contain.
    # Final Window's hard production bar (Kaedon, Dec 2026):
    # the percentile arms are gone; every member's PPG rank
    # (raw, or healthy-sample on a missed >= 3 sample) must sit
    # inside {QB 12, RB 24, WR 36, TE 12}. Six traced movers:
    # - In, on starter-level ranks the percentile arms excluded
    #   despite them: Jacobs (RB19), Pollard (RB16), Stevenson
    #   (RB18) and Deebo (WR22) -- the producing veteran core
    #   the label names, previously in Reliable Depth / Fringe
    #   because their within-position percentile missed the old
    #   arms' reads. McLaurin (raw WR58) enters on the healthy
    #   read: his missed-games sample puts his healthy rank
    #   inside the WR bar (the Evans mechanics).
    # - Out: Hunter Henry (TE15 raw, healthy read does not
    #   reach the TE bar of 12) -- a TE2-level producer is
    #   useful, not a final-window headliner; Reliable Depth.
    # Centerpiece tightening (Kaedon, Dec 2026): "that's too
    # many" -- the proven band is a top-producer line now
    # (RB / WR 24 -> 18 in _CP_PR_CAP; QB / TE stay 12), and a
    # veteran past his young-breakout age line needs a MEASURED
    # top-quartile prior season corroborating a current print
    # (the sustained-print leg). Three fixture movers, all on
    # the band alone -- the prototype rows carry no ppg_pri_h,
    # so the sustained-print leg (measured priors only) cannot
    # fire here: Nabers (WR20) -> Next Wave, Garrett Wilson
    # (WR23, the previous floor note's closest call) and Breece
    # Hall (RB21) -> Locked-In Starter. A 19-24 print at RB /
    # WR is back-end starter production, not cornerstone
    # production; each lands on the starter / upside tier his
    # remaining profile earns.
    # Sample floors + Blue Chip cap (error-hunt cleanup, Dec
    # 2026): the healthy-rank floor, the decline sample floor
    # and the missing-roleq reweight cannot move this fixture --
    # the prototype rows carry no games_h / games_pri_h /
    # ppg_decay_h, so every sample reads unmeasured and stands.
    # The movers below are all traced to the Dec 2026
    # calibration round (Kaedon's label fits); earlier traces
    # (Stroud's cap-26 Blue Chip, Ferguson's healthy
    # substitution) are in this file's history.
    # - C.J. Stroud Blue Chip -> Centerpiece: the best-of cap
    #   reverted 26 -> 24 with the Love ruling, so his rank-26
    #   print no longer clears it.
    # - Ladd McConkey (age exactly 25.0 on these rows, healthy
    #   pop 14.4 vs 10.6), Cam Skattebo (24.8, the labeled
    #   case) and AJ Barner (24.6, role 63.6) Reliable Depth
    #   -> Next Wave on the age line 24.5 -> 25.0. (On the
    #   live pool McConkey is 25.1 and Barner's role reads
    #   55.3, so neither moves there.)
    # - Dontayvion Wicks Roster Fringe -> Stash on the rebuilt
    #   gate's top-half-season arm (he moves the same way on
    #   the live pool).
    # - The substance floor (value 40) empties three epsilon
    #   Next Man Up flags (Jake Tonges 22.8, Justin Fields
    #   14.0, Theo Johnson 15.6 -- the last two land in
    #   Reliable Depth on their track legs) and two epsilon
    #   Stash price claims (Jaylen Wright 39.9, Justin Joly
    #   7.4): names on a depth chart, not assets.
    assert counts == {
        "Blue Chip": 13, "Centerpiece": 30, "On the Rise": 14,
        "Next Wave": 12, "Locked-In Starter": 14, "Final Window": 13,
        "Fading Star": 7, "Fading Asset": 31, "Reliable Depth": 44,
        "Next Man Up": 13, "Stash": 27, "Roster Fringe": 46,
    }
    assert set(counts) == set(vc.CATEGORY_ORDER)


def test_best_of_rank_lands_the_superflex_qbs(classified):
    got = {p["name"]: p["category"] for p in classified}
    # Priced as top assets by their SF rank under best-of (their 1QB
    # ranks alone would leave them a tier lower under a 50/50 blend).
    assert got["Caleb Williams"] == "Blue Chip"
    assert got["Brock Purdy"] == "Blue Chip"
    # Stroud was Blue Chip while the best-of cap sat at 26
    # (Dec 2026 error-hunt cleanup): QB5 print, 94.2
    # insulation, best-of rank exactly 26 on these inputs.
    # Kaedon's calibration round reverted the cap to 24 with
    # the Love ruling, and both are Centerpieces again. Love's
    # rank (23) was never his blocker -- his PPG rank (7)
    # fails the top-6 production leg.
    assert got["C.J. Stroud"] == "Centerpiece"
    assert got["Jordan Love"] == "Centerpiece"


def _banded(classified):
    """The classified players with their source rows' prices zipped
    back on -- the shape compute_value_categories hands
    compute_pick_categories in production."""
    rows = _load("rows_fixture.json")
    sf = _load("sf_fixture.json")
    for r in rows:
        r["value_sf"] = sf.get(f"{r['name']}|{r['position']}")
    return [dict(p, value=r.get("value"), value_sf=r.get("value_sf"))
            for p, r in zip(classified, rows)]


def test_reproduces_pick_categories_for_all_42_picks(classified):
    picks = vc.compute_pick_categories(_load("picks_fixture.json"),
                                       _banded(classified))
    expected = _load("expected_pick_categories.json")
    got = {p["name"]: p["category"] for p in picks}
    assert len(picks) == 42
    assert got == expected


def test_no_named_player_confers_a_pick_category():
    # The Jeremiah Smith hard-code is gone: no expected-player map,
    # no slot map. A classified player by that name in the pool
    # changes a pick's category only through his price's effect on
    # the band floors (here: none -- he is priced as Roster Fringe,
    # which sets no floor).
    assert not hasattr(vc, "EXPECTED_PICK_PLAYERS")
    assert not hasattr(vc, "_pick_slot_category")
    picks = [{"id": "2027_1_early", "name": "2027 1st (Early)",
              "value": 320.8, "sf_value": 320.8}]
    pool = [{"name": "Anchor", "category": "Centerpiece",
             "value": 300.0, "value_sf": 300.0}]
    base = vc.compute_pick_categories(picks, pool)[0]["category"]
    with_smith = vc.compute_pick_categories(
        picks, pool + [{"name": "Jeremiah Smith",
                        "category": "Roster Fringe",
                        "value": 0.0, "value_sf": 0.0}])[0]["category"]
    assert base == with_smith == "Centerpiece"


def test_pick_bands_follow_the_player_pool_floors():
    players = [
        {"name": "BC", "category": "Blue Chip",
         "value": 500.0, "value_sf": 500.0},
        {"name": "CP", "category": "Centerpiece",
         "value": 300.0, "value_sf": 300.0},
        {"name": "NW", "category": "Next Wave",
         "value": 200.0, "value_sf": 250.0},
        {"name": "S1", "category": "Stash",
         "value": 40.0, "value_sf": 40.0},
        {"name": "S2", "category": "Stash",
         "value": 60.0, "value_sf": 60.0},
    ]
    # Floors: Blue Chip 500 (cheapest member's 1QB price),
    # Centerpiece 300, Next Wave 250 (cheapest member's best-of
    # price), Stash 50 (the two Stash members' mean best-of price).
    # Read on a 2nd-rounder: pure price banding, no round-1 floor.
    def cat(v):
        out = vc.compute_pick_categories(
            [{"id": "2027_2_early", "value": v, "sf_value": v}], players)
        return out[0]["category"]

    assert cat(600.0) == "Blue Chip"
    assert cat(320.8) == "Centerpiece"
    assert cat(260.0) == "Next Wave"
    assert cat(100.0) == "Stash"
    assert cat(30.0) == "Roster Fringe"


def test_first_round_pick_never_bands_below_next_wave():
    # Kaedon ruling, 2026-12-21: a first-round pick never sits in
    # Stash or lower, whatever its price. The floor is
    # one-directional -- no round-based ceiling, so a later-round
    # pick still bands as high as its price earns.
    players = [
        {"name": "BC", "category": "Blue Chip",
         "value": 500.0, "value_sf": 500.0},
        {"name": "CP", "category": "Centerpiece",
         "value": 300.0, "value_sf": 300.0},
        {"name": "NW", "category": "Next Wave",
         "value": 200.0, "value_sf": 250.0},
        {"name": "S1", "category": "Stash",
         "value": 40.0, "value_sf": 40.0},
        {"name": "S2", "category": "Stash",
         "value": 60.0, "value_sf": 60.0},
    ]

    def cat(pid, v):
        out = vc.compute_pick_categories(
            [{"id": pid, "value": v, "sf_value": v}], players)
        return out[0]["category"]

    # Priced at dust or at Stash money, a 1st floors at Next Wave.
    assert cat("2029_1_late", 5.0) == "Next Wave"
    assert cat("2029_1_late", 100.0) == "Next Wave"
    # The floor is round-1 only: the same prices band on price
    # alone for a 2nd or a 3rd.
    assert cat("2029_2_late", 100.0) == "Stash"
    assert cat("2029_2_late", 5.0) == "Roster Fringe"
    assert cat("2029_3_late", 5.0) == "Roster Fringe"
    # No ceiling: a 3rd priced like a Centerpiece is a Centerpiece.
    assert cat("2029_3_late", 320.8) == "Centerpiece"


def test_pick_categories_never_invert(classified):
    # Monotone in price by construction: sorted by price, the picks'
    # rungs never step back up the ladder.
    fixture = _load("picks_fixture.json")
    picks = vc.compute_pick_categories(fixture, _banded(classified))
    price = {p["name"]: max(p["value"], p["sf_value"]) for p in fixture}
    ladder = {c: i for i, c in enumerate(
        ("Blue Chip", "Centerpiece", "Next Wave", "Stash",
         "Roster Fringe"))}
    ranked = sorted(picks, key=lambda p: -price[p["name"]])
    rungs = [ladder[p["category"]] for p in ranked]
    assert rungs == sorted(rungs)


def test_pick_id_parsing_and_names():
    assert vc.parse_pick_id("2027_1_early") == (2027, 1, "Early")
    assert vc.parse_pick_id("2028_2_mid") == (2028, 2, "Mid")
    assert vc.parse_pick_id("2029_3_late") == (2029, 3, "Late")
    assert vc.parse_pick_id("2027_1_01") == (2027, 1, "Early")
    assert vc.parse_pick_id("2027_1_07") == (2027, 1, "Mid")
    assert vc.parse_pick_id("2027_1_11") == (2027, 1, "Late")
    assert vc.parse_pick_id("not_a_pick") is None
    assert vc.pick_display_name("2027_1_early") == "2027 1st (Early)"
    assert vc.pick_display_name("2027_1_01") == "2027 1.01"
    assert vc.pick_id_from_name("2027 1st (Early)") == "2027_1_early"
    assert vc.pick_id_from_name("2027 1.01") == "2027_1_01"


# --------------------------------------- Dec 2026 audit fix bundle
# Synthetic-row pins for the new gates. The Dec 11 fixture rows carry
# no games field, so the games-based legs are pinned here instead.

def _row(**kw):
    r = {"id": "t1", "name": "Target", "position": "WR", "team": None,
         "age": 26.0, "value": 100.0, "value_sf": 100.0,
         "value_rank": 60, "ppg": 8.0, "ppg_rank": 60, "ppg26_h": None,
         "roleq_pct": 40.0, "starter_seasons_prior": 0, "chg90": 0.0,
         "chg180": 0.0, "off_peak": 0.0, "fam_decay_n": 0,
         "inj_detail": {}}
    r.update(kw)
    return r


def _fillers(n=50):
    # High-value RB ballast (teamless, so no NMU grouping) pushing
    # the target's best-of overall rank past the top-tier bands.
    return [_row(id=f"f{i}", name=f"F{i}", position="RB", age=30.0,
                 value=1000.0 + i, value_sf=1000.0 + i, value_rank=90,
                 ppg=20.0, ppg_rank=90, ppg26_h=18.0) for i in range(n)]


def _classify(rows):
    out = vc.compute_player_categories(rows, season_key="2026")
    return {p["name"]: p["category"] for p in out}


def test_on_the_rise_requires_a_ppg_rank():
    # No measured production at all: a +50% price move alone no
    # longer qualifies (the Will Levis shape: value history and a
    # rank, zero games). He is not On the Rise, and under the
    # played-in-the-NFL definition he is not Next Wave either.
    # A price alone is not a track record, so he no longer lands
    # in Reliable Depth on the value leg either; he is a Stash.
    t = _row(age=24.0, value=200.0, value_rank=20, ppg=None,
             ppg_rank=None, chg90=50.0, val_90d_ago=100.0)
    got = _classify(_fillers() + [t])
    assert got["Target"] == "Stash"


def test_on_the_rise_suppresses_chg90_off_a_near_zero_base():
    # Age 26 on purpose: at 24 this price/production shape is a
    # Centerpiece pedigree claim under Kaedon's correction, which
    # would mask the chg90 signal this test pins. At 26 only the
    # 90-day signal decides between On the Rise and Locked-In
    # Starter.
    base = dict(age=26.0, value=200.0, value_rank=15, ppg_rank=20,
                chg90=400.0)
    got = _classify(_fillers() + [_row(val_90d_ago=5.0, **base)])
    # +400% off a 5.0 base is noise: not On the Rise. His rank and
    # production are real, so he reads as a Locked-In Starter.
    assert got["Target"] == "Locked-In Starter"
    got = _classify(_fillers() + [_row(val_90d_ago=100.0, **base)])
    assert got["Target"] == "On the Rise"  # a real base: signal stands


def test_reliable_depth_requires_a_track_record():
    # ~1 game, no starter season, sub-150 value: insulation floors
    # alone used to clear the bar (the Stribling shape). Now Stash.
    t = _row(position="RB", age=23.0, value=120.0, value_rank=45,
             ppg_rank=50, ppg_games=1)
    got = _classify(_fillers() + [t])
    assert got["Target"] == "Stash"


def test_reliable_depth_value_leg_needs_production_beside_the_price():
    # The full Stribling shape at production resolution: a 150+
    # price, ~1 game, a 0.0 PPG line and no PPG rank. The price
    # alone used to clear the track-record leg; now Stash.
    t = _row(position="WR", age=23.9, value=167.0, value_rank=46,
             ppg=0.0, ppg_rank=None, ppg_games=1)
    got = _classify(_fillers() + [t])
    assert got["Target"] == "Stash"
    # The Dart shape: the same 150+ price WITH a real PPG print
    # (13.7) and only the rank field missing. The corroborated
    # value arm still qualifies him: Reliable Depth.
    t = _row(position="QB", age=23.5, value=189.0, value_rank=15,
             ppg=13.7, ppg_rank=None)
    got = _classify(_fillers() + [t])
    assert got["Target"] == "Reliable Depth"


def test_centerpiece_pedigree_price_needs_no_prior_season():
    # The Tate prototype (Kaedon correction, Dec 2026): first
    # season in the league, producing at a top-20 clip with his
    # value climbing and a pedigree price. For a young player the
    # premium price IS the credential -- predicted potential,
    # insulated by draft capital -- so the price/insulation bands
    # carry no prior-season bar: Centerpiece. (The definition
    # audit briefly gated the bands on a prior starter season and
    # demoted this shape to On the Rise; Kaedon reversed that.)
    t = _row(position="WR", age=21.8, value=482.0, value_rank=13,
             ppg=14.4, ppg_rank=15, chg90=12.0,
             starter_seasons_prior=0)
    got = _classify(_fillers(10) + [t])
    assert got["Target"] == "Centerpiece"
    # The same player with a prior starter season is, as before,
    # Centerpiece through the same bands.
    t = _row(position="WR", age=22.8, value=482.0, value_rank=13,
             ppg=14.4, ppg_rank=15, chg90=12.0,
             starter_seasons_prior=1)
    got = _classify(_fillers(10) + [t])
    assert got["Target"] == "Centerpiece"


def test_centerpiece_pedigree_leg_reaches_a_tiny_sample_top_pick():
    # The Tyson shape: a top-10 pick, a rookie with a couple of
    # games and a weak early production line (PPG rank 63), priced
    # 52nd overall -- outside every price/insulation band and the
    # youth leg. The pedigree leg reaches him on capital and
    # price alone: no prior season, under 25, top-55 overall,
    # top-25 positional, insulation >= 58. (50 ballast rows put
    # his best-of rank at 51; his insulation clears the bar on
    # age and the single-WR pool percentile.)
    base = dict(position="WR", age=22.3, value=332.0, value_rank=24,
                ppg=7.7, ppg_rank=63, starter_seasons_prior=0)
    got = _classify(_fillers(50) + [_row(**base)])
    assert got["Target"] == "Centerpiece"
    # Stored capital, when the row carries it, must be premium:
    # the same shape with a known mid-round pick (150) makes no
    # pedigree claim. He falls to Reliable Depth now: the
    # Locked-In Starter price door he used to land on is gone
    # (the mandatory PPG cap, holes-v2), and a 63rd-ranked PPG
    # was never starter-tier production.
    got = _classify(_fillers(50) + [_row(draft_pick=150, **base)])
    assert got["Target"] == "Reliable Depth"
    # A known top-10 pick keeps the claim.
    got = _classify(_fillers(50) + [_row(draft_pick=7, **base)])
    assert got["Target"] == "Centerpiece"
    # But a real-sample bust line voids the claim: 8 games at a
    # 63rd-ranked PPG, none of them missed to injury, is shown
    # production, not potential.
    got = _classify(_fillers(50) + [_row(ppg_games=8, **base)])
    assert got["Target"] == "Reliable Depth"


def test_centerpiece_pedigree_bust_line_spares_an_injury_sample():
    # The Tyson shape at production resolution (holes-v2): a
    # top-10 pick (pick 8 on record), rookie, priced top-55
    # overall -- but 7 games missed to IR against 6 played, at
    # a 63rd-ranked PPG. The bust line voided the claim on the
    # live snapshot and he landed in Locked-In Starter. A
    # sample in which he missed at least as many games as he
    # played is an injury sample, not a full audition: the
    # claim stands.
    base = dict(position="WR", age=22.3, value=332.0, value_rank=24,
                ppg=7.7, ppg_rank=63, starter_seasons_prior=0,
                draft_pick=8)
    t = _row(ppg_games=6,
             inj_detail={"2026": {"missed": [1, 2, 3, 4, 5, 6, 7]}},
             **base)
    got = _classify(_fillers(50) + [t])
    assert got["Target"] == "Centerpiece"
    # The same line over a sample he actually played through
    # still voids the claim: 6 played against 2 missed is shown
    # production, and 9 played against 4 missed is too.
    t = _row(ppg_games=6,
             inj_detail={"2026": {"missed": [1, 2]}}, **base)
    got = _classify(_fillers(50) + [t])
    assert got["Target"] == "Reliable Depth"
    t = _row(ppg_games=9,
             inj_detail={"2026": {"missed": [1, 2, 3, 4]}}, **base)
    got = _classify(_fillers(50) + [t])
    assert got["Target"] == "Reliable Depth"


def test_centerpiece_production_floor_for_proven_players():
    # Kaedon (holes-v2): "Production floor for proven players,
    # pedigree rookies still get in on capital." A player with
    # a track record enters Centerpiece's price bands only
    # with a near-the-top production print: the current PPG
    # rank inside the top-producer band (WR 18) or the
    # healthy-sample rank inside it; a prior season already at
    # a top level (_pri_pct at the 75 line) counts only beside
    # exactly 1 prior season (sophomore protection -- the
    # veteran rule is pinned in the next test). The Tate
    # geometry below sits in the tight price band in every
    # variant; only the production reads change.
    base = dict(position="WR", age=23.0, value=482.0, value_rank=13,
                ppg=12.0, chg90=12.0, starter_seasons_prior=3,
                roleq_pct=90.0)
    # Current rank inside the band: Centerpiece.
    got = _classify(_fillers(10) + [_row(ppg_rank=15, **base)])
    assert got["Target"] == "Centerpiece"
    # Current rank 40, no healthy read, no prior data: the
    # floor fails and he falls through to what his profile
    # earns -- a rising, producing player reads On the Rise.
    got = _classify(_fillers(10) + [_row(ppg_rank=40, **base)])
    assert got["Target"] == "On the Rise"
    # A prior season already at the top of the position (his
    # 19.0 prior healthy PPG leads the ballast) still carries
    # a player with exactly ONE prior season: sophomore
    # protection keeps the prior read beside the current ones,
    # so the current dip does not demote him. (At 2+ prior
    # seasons the same shape fails the floor -- pinned in
    # test_centerpiece_floor_veterans_need_current_production.)
    pri = [_row(id=f"p{i}", name=f"P{i}", age=28.0, value=10.0,
                value_sf=10.0, value_rank=90, ppg=20.0, ppg_rank=90,
                ppg_pri_h=v)
           for i, v in enumerate([10.0, 11.0, 12.0, 13.0])]
    got = _classify(_fillers(10) + pri
                    + [_row(ppg_rank=40, ppg_pri_h=19.0,
                            **{**base, "starter_seasons_prior": 1})])
    assert got["Target"] == "Centerpiece"
    # A first-season player is exempt from the floor entirely:
    # the same price with the same rank-40 print is a rookie
    # whose price is the credential (the pedigree ruling).
    got = _classify(_fillers(10)
                    + [_row(ppg_rank=40,
                            **{**base, "starter_seasons_prior": 0})])
    assert got["Target"] == "Centerpiece"
    # The Loveland geometry: a proven TE at raw rank 16 --
    # outside the TE band (12) -- whose healthy-sample rank is
    # exactly 12. The healthy read is a real production print:
    # Centerpiece. With the healthy rank at 20 instead, every
    # read misses and he falls through: Locked-In Starter's TE
    # band (12) rejects the same production, Reliable Depth's
    # price ceiling rejects his top-6 overall price, so the
    # fall-through lands in Stash.
    te_hi = [_row(id=f"t{i}", name=f"T{i}", position="TE",
                  age=27.0, value=10.0, value_sf=10.0, value_rank=90,
                  ppg=6.0, ppg_rank=90, ppg26_h=10.0)
             for i in range(11)]
    te_lo = [_row(id=f"u{i}", name=f"U{i}", position="TE",
                  age=27.0, value=10.0, value_sf=10.0, value_rank=90,
                  ppg=6.0, ppg_rank=90, ppg26_h=5.0)
             for i in range(8)]
    lv = dict(position="TE", age=23.0, value=400.0, value_rank=3,
              ppg=8.6, ppg_rank=16, ppg26_h=8.6,
              starter_seasons_prior=1)
    got = _classify(_fillers(5) + te_hi + te_lo + [_row(**lv)])
    assert got["Target"] == "Centerpiece"
    te_all_hi = [_row(id=f"t{i}", name=f"T{i}", position="TE",
                      age=27.0, value=10.0, value_sf=10.0,
                      value_rank=90, ppg=6.0, ppg_rank=90,
                      ppg26_h=10.0) for i in range(19)]
    got = _classify(_fillers(5) + te_all_hi + [_row(**lv)])
    assert got["Target"] == "Stash"


def test_centerpiece_floor_veterans_need_current_production():
    # Kaedon (Dec 2026): "idc how many are in centerpiece, just
    # find a good definition and implement it." The definition:
    # a Centerpiece is a cornerstone you build a roster around
    # -- a PROVEN player who produces near the top of his
    # position right now, or a premium-capital prospect the
    # market already prices like one (the pedigree path,
    # unchanged). A proven player's price alone never makes
    # him a Centerpiece, and a past season alone no longer
    # carries him: at 2+ prior starter seasons the production
    # floor passes ONLY on the current PPG rank or the
    # healthy-sample rank inside the band (_CP_PR_CAP). Exactly
    # 1 prior season keeps the prior-season read (sophomore
    # protection). The count is not a target; the rule is.
    base = dict(position="WR", age=23.0, value=482.0, value_rank=13,
                ppg=12.0, chg90=12.0, roleq_pct=90.0)
    pri = [_row(id=f"p{i}", name=f"P{i}", age=28.0, value=10.0,
                value_sf=10.0, value_rank=90, ppg=20.0, ppg_rank=90,
                ppg_pri_h=v)
           for i, v in enumerate([10.0, 11.0, 12.0, 13.0])]
    # (1) Two prior seasons, current rank inside the band
    # (15 vs the WR line of 18): Centerpiece.
    got = _classify(_fillers(10)
                    + [_row(ppg_rank=15, starter_seasons_prior=2,
                            **base)])
    assert got["Target"] == "Centerpiece"
    # (2) Two prior seasons, current rank 45 AND healthy rank
    # outside the band (31st of the healthy pool, past the 18
    # line), prior season at the top of the position: the
    # prior read no longer qualifies him by itself. He falls
    # through to On the Rise. (Rank 45 is deliberate: at a
    # top-40 current rank the On the Rise prior-level redirect
    # -- a separate standing ruling that requires current
    # production beside the prior level -- can still claim
    # this shape; at 45 every current read is outside, and no
    # door re-admits him.)
    hballast = [_row(id=f"h{i}", name=f"H{i}", age=28.0, value=10.0,
                     value_sf=10.0, value_rank=90, ppg=20.0,
                     ppg_rank=90, ppg26_h=15.0) for i in range(30)]
    got = _classify(_fillers(10) + pri + hballast
                    + [_row(ppg_rank=45, ppg26_h=9.0, ppg_pri_h=19.0,
                            starter_seasons_prior=2, **base)])
    assert got["Target"] == "On the Rise"
    # (3) Exactly one prior season, the same prior-only shape:
    # sophomore protection keeps the prior read, Centerpiece.
    got = _classify(_fillers(10) + pri
                    + [_row(ppg_rank=40, ppg_pri_h=19.0,
                            starter_seasons_prior=1, **base)])
    assert got["Target"] == "Centerpiece"
    # (4) The pedigree path is untouched: a first-season
    # top-10 pick on a tiny, weak sample, priced top-55
    # overall, is still a Centerpiece on capital alone.
    ped = dict(position="WR", age=22.3, value=332.0, value_rank=24,
               ppg=7.7, ppg_rank=63, starter_seasons_prior=0,
               draft_pick=7)
    got = _classify(_fillers(50) + [_row(**ped)])
    assert got["Target"] == "Centerpiece"
    # (5) Three prior seasons, 4 games missed to injury, raw
    # rank 16 outside the TE band (12) but the healthy-sample
    # rank exactly 12: the healthy read is current production
    # on an injury-shortened sample -- Centerpiece.
    te_hi = [_row(id=f"t{i}", name=f"T{i}", position="TE",
                  age=27.0, value=10.0, value_sf=10.0, value_rank=90,
                  ppg=6.0, ppg_rank=90, ppg26_h=10.0)
             for i in range(11)]
    te_lo = [_row(id=f"u{i}", name=f"U{i}", position="TE",
                  age=27.0, value=10.0, value_sf=10.0, value_rank=90,
                  ppg=6.0, ppg_rank=90, ppg26_h=5.0)
             for i in range(8)]
    lv = dict(position="TE", age=23.0, value=400.0, value_rank=3,
              ppg=8.6, ppg_rank=16, ppg26_h=8.6,
              starter_seasons_prior=3,
              inj_detail={"2026": {"missed": [1, 2, 3, 4]}})
    got = _classify(_fillers(5) + te_hi + te_lo + [_row(**lv)])
    assert got["Target"] == "Centerpiece"


def test_locked_in_starter_price_alone_no_longer_locks_in():
    # The Love shape through the old price door: an elite price
    # (best-of rank 11 in this pool) with sub-starter production
    # (RB41). The door is gone (Kaedon, holes-v2: "being top 90
    # doesn't make you a locked in starter") -- the positional
    # PPG band is mandatory now, and RB41 is outside the RB band
    # of 30 with no healthy-sample read to stand in. In this
    # synthetic pool his insulation (57.5) sits under
    # Centerpiece's pedigree bar, so he lands in Stash; on the
    # verified fixture (insulation 64.5) the pedigree leg claims
    # him for Centerpiece first, as before.
    t = _row(position="RB", age=21.5, value=582.0, value_rank=6,
             ppg=8.9, ppg_rank=41, starter_seasons_prior=0)
    got = _classify(_fillers(10) + [t])
    assert got["Target"] == "Stash"
    # A prior starter season changes nothing: the band reads
    # production, not tenure or price.
    t = _row(position="RB", age=22.5, value=582.0, value_rank=6,
             ppg=8.9, ppg_rank=41, starter_seasons_prior=1)
    got = _classify(_fillers(10) + [t])
    assert got["Target"] == "Stash"
    # The same elite price WITH starter-band production is a
    # Locked-In Starter: the value legs remain the entry, the
    # production band is the gate (RB band 30, his rank 30 is
    # the last spot inside it).
    t = _row(position="RB", age=22.5, value=582.0, value_rank=6,
             ppg=14.0, ppg_rank=30, starter_seasons_prior=1)
    got = _classify(_fillers(10) + [t])
    assert got["Target"] == "Locked-In Starter"


def test_locked_in_starter_cap_is_mandatory_for_a_priced_qb():
    # The Mayfield shape (Kaedon ruling, holes-v2): a QB ranked
    # 44th at his position in PPG whose best-of overall rank
    # (51 in this pool) sat inside the old top-90 price door.
    # Both band reads fail: his positional value rank (22) is
    # outside the QB1 band of 12 -- barely a QB2 in value --
    # and his PPG rank (44) with a healthy-sample rank of 21
    # is outside the band on production too, so the injury
    # substitution cannot save him. He is Reliable Depth, not
    # a locked-in starter.
    qb_ballast = [_row(id=f"q{i}", name=f"Q{i}", position="QB",
                       age=28.0, value=10.0, value_sf=10.0,
                       value_rank=90, ppg=18.0, ppg_rank=90,
                       ppg26_h=16.0 + i * 0.4) for i in range(20)]
    t = _row(position="QB", age=31.6, value=250.0, value_sf=700.0,
             value_rank=22, ppg=11.4, ppg_rank=44, ppg26_h=14.7,
             roleq_pct=40.0, starter_seasons_prior=5,
             inj_detail={"2026": {"missed": [4, 5, 6]}})
    got = _classify(_fillers() + qb_ballast + [t])
    assert got["Target"] == "Reliable Depth"


def test_locked_in_starter_reads_the_healthy_sample_on_injury():
    # The Achane shape: raw PPG rank 46 is outside the RB band
    # (30), but he missed 10 games and his healthy-sample rank
    # (26th of this ballast) is inside it -- the same
    # substitution Blue Chip's production leg makes. Locked in.
    rb_hi = [_row(id=f"h{i}", name=f"H{i}", position="RB", age=28.0,
                  value=1000.0 + i, value_sf=1000.0 + i,
                  value_rank=90, ppg=20.0, ppg_rank=90, ppg26_h=18.0)
             for i in range(25)]
    rb_lo = [_row(id=f"l{i}", name=f"L{i}", position="RB", age=28.0,
                  value=900.0 + i, value_sf=900.0 + i, value_rank=90,
                  ppg=4.0, ppg_rank=90, ppg26_h=5.0)
             for i in range(20)]
    base = dict(position="RB", age=25.0, value=300.0, value_sf=300.0,
                value_rank=10, ppg=11.0, ppg_rank=46, ppg26_h=12.0,
                starter_seasons_prior=2, ppg_games=7)
    t = _row(inj_detail={"2026": {"missed": list(range(1, 11))}},
             **base)
    got = _classify(rb_hi + rb_lo + [t])
    assert got["Target"] == "Locked-In Starter"
    # The same player with a nearly full season (1 missed): no
    # substitution, the raw rank is the read, and he is depth.
    t = _row(inj_detail={"2026": {"missed": [3]}}, **base)
    got = _classify(rb_hi + rb_lo + [t])
    assert got["Target"] == "Reliable Depth"
    # The Lamar production shape: raw rank 25 outside the QB
    # band (12), 8 missed, healthy rank 11 inside it, and the
    # primary decline read (ppg_decay_h -5) flat. Locked-In
    # Starter.
    qb_mix = ([_row(id=f"a{i}", name=f"A{i}", position="QB",
                    age=28.0, value=10.0, value_sf=10.0,
                    value_rank=90, ppg=18.0, ppg_rank=90, ppg26_h=22.0)
               for i in range(10)]
              + [_row(id=f"b{i}", name=f"B{i}", position="QB",
                      age=28.0, value=10.0, value_sf=10.0,
                      value_rank=90, ppg=18.0, ppg_rank=90,
                      ppg26_h=12.0) for i in range(10)])
    lam = dict(position="QB", age=29.9, value=280.0, value_sf=700.0,
               value_rank=9, ppg=15.8, ppg_rank=25, ppg26_h=20.4,
               roleq_pct=40.0, starter_seasons_prior=5,
               ppg_decay_h=-5.0)
    t = _row(inj_detail={"2026": {"missed": [5, 6, 7, 9, 10, 11, 12, 14]}},
             **lam)
    got = _classify(_fillers() + qb_mix + [t])
    assert got["Target"] == "Locked-In Starter"
    # With only 2 missed the substitution never engages.
    t = _row(inj_detail={"2026": {"missed": [5, 6]}}, **lam)
    got = _classify(_fillers() + qb_mix + [t])
    assert got["Target"] == "Reliable Depth"


def test_reliable_depth_usability_ceiling():
    # The Klare shape: a pedigree TE price and a PPG rank of 83
    # at 1.0 PPG. "Dependable, usable depth" cannot describe
    # production that deep; he is a Stash.
    t = _row(position="TE", age=23.4, value=120.0, value_rank=34,
             ppg=1.0, ppg_rank=83, starter_seasons_prior=0)
    got = _classify(_fillers() + [t])
    assert got["Target"] == "Stash"


def test_reliable_depth_production_override():
    # A verified producer past the vr<=50 cliff (the Meyers shape:
    # WR51+ by value, top-55 PPG over 6+ games) is Reliable Depth,
    # and the producer guard keeps him out of Fading Asset despite
    # a falling price.
    others = [_row(id=f"w{i}", name=f"W{i}", age=30.0, value=10.0,
                   value_sf=10.0, value_rank=90, ppg=20.0,
                   ppg_rank=90) for i in range(4)]
    t = _row(age=29.0, value=130.0, value_rank=60, ppg_rank=40,
             ppg_games=9, chg90=-30.0, chg180=-40.0,
             starter_seasons_prior=2)
    got = _classify(_fillers() + others + [t])
    assert got["Target"] == "Reliable Depth"


def test_next_man_up_reaches_a_te2_behind_an_elite_te1():
    te1 = _row(id="te1", name="Elite TE", position="TE", team="LV",
               age=25.0, value=900.0, value_sf=900.0, value_rank=1,
               ppg=20.0, ppg_rank=1)
    t = _row(position="TE", team="LV", age=25.0, value=150.0,
             value_sf=150.0, value_rank=28, ppg_rank=30)
    got = _classify(_fillers() + [te1, t])
    assert got["Target"] == "Next Man Up"


def test_fading_asset_rank_cap_is_position_scaled():
    # A WR at positional rank 70 was unreachable under the flat
    # vr<=40 (his rank falls with his value); the WR cap is 80.
    others = [_row(id=f"w{i}", name=f"W{i}", age=30.0, value=10.0,
                   value_sf=10.0, value_rank=90, ppg=20.0,
                   ppg_rank=90) for i in range(4)]
    t = _row(age=28.0, value=90.0, value_rank=70, ppg_rank=50,
             ppg_games=2, chg90=-30.0, chg180=-40.0, fam_decay_n=2,
             starter_seasons_prior=2)
    got = _classify(_fillers() + others + [t])
    assert got["Target"] == "Fading Asset"


def test_fading_asset_steep_decline_relaxes_the_insulation_bar():
    # The Harrison Jr. shape (Kaedon ruling, Dec 2026): insulation
    # 59.5 -- a point and a half above Fading Asset's 58 bar --
    # with the price in freefall (chg90 -48) and per-game
    # production declining. A price falling that hard IS decline
    # evidence, so the steep-decline path relaxes the ceiling
    # and the label lands. (The WR ballast sets his pool
    # percentiles; his age keeps him out of Fading Star, whose
    # 25.5 floor he is under, exactly as on the verified fixture.)
    others = []
    for i, (ppg, h) in enumerate([(20.0, 15.0), (20.0, 15.0),
                                  (5.0, 15.0), (5.0, 15.0)]):
        others.append(_row(id=f"w{i}", name=f"W{i}", age=28.0,
                           value=10.0, value_sf=10.0, value_rank=90,
                           ppg=ppg, ppg_rank=90, ppg26_h=h))
    base = dict(position="WR", age=24.3, value=204.0, value_rank=40,
                ppg=7.0, ppg_rank=71, ppg26_h=5.4, roleq_pct=50.0,
                chg180=-53.6, off_peak=-53.8, fam_decay_n=2,
                starter_seasons_prior=2)
    got = _classify(_fillers() + others + [_row(chg90=-48.0, **base)])
    assert got["Target"] == "Fading Asset"
    # The same player with a merely bad quarter (chg90 -20, no
    # freefall) keeps the standard bar: 59.5 is above 58, so he
    # stays Reliable Depth -- the relaxation is earned by the
    # steepness, not granted to every dip.
    got = _classify(_fillers() + others + [_row(chg90=-20.0, **base)])
    assert got["Target"] == "Reliable Depth"
    # The ceiling is Fading Star's (ins < 72), not the original
    # +2 window: insulation 63.5 in the same freefall IS a
    # fading asset (the +2 window was fitted to this fixture
    # print and could never reach the live Harrison shape,
    # insulation 67.2 -- holes-v2).
    got = _classify(_fillers() + others
                    + [_row(**{**base, "chg90": -48.0,
                               "roleq_pct": 70.0})])
    assert got["Target"] == "Fading Asset"
    # Above 72 the ceiling still vetoes: insulation 74 in the
    # same freefall is a held asset, not a fading one.
    got = _classify(_fillers() + others
                    + [_row(**{**base, "chg90": -48.0,
                               "roleq_pct": 70.0, "off_peak": -10.0})])
    assert got["Target"] == "Reliable Depth"


def test_fading_asset_steep_path_reaches_the_live_harrison_shape():
    # The production-resolution Harrison shape (holes-v2): the
    # live snapshot read his insulation at 67.2 -- far above the
    # old +2 window's 60 ceiling, so the steep path never fired
    # and he landed in Reliable Depth against Kaedon's ruling.
    # At the aligned ceiling (72) the path fires on the full
    # production row: primary decline read (ppg_decay_h -20),
    # real games (9, so the producer guard reads them and his
    # rank 71 is no production defense), price in freefall.
    others = []
    for i, (ppg, h) in enumerate([(20.0, 15.0), (20.0, 15.0),
                                  (5.0, 15.0), (5.0, 15.0)]):
        others.append(_row(id=f"w{i}", name=f"W{i}", age=28.0,
                           value=10.0, value_sf=10.0, value_rank=90,
                           ppg=ppg, ppg_rank=90, ppg26_h=h))
    t = _row(position="WR", age=24.3, value=204.0, value_rank=40,
             ppg=7.0, ppg_rank=71, ppg26_h=5.4, roleq_pct=85.0,
             chg90=-48.0, chg180=-53.6, off_peak=-53.8,
             fam_decay_n=2, starter_seasons_prior=2,
             ppg_decay_h=-20.0, ppg_games=9)
    got = _classify(_fillers() + others + [t])
    assert got["Target"] == "Fading Asset"


def test_fading_asset_steep_path_spares_a_flashing_producer():
    # The Hampton guard (Kaedon: trust the flashes): a young back
    # inside the relaxed window on insulation (59.6) with an even
    # steeper price dip (chg90 -48) and a declining fallback read,
    # but a VERIFIED current producer (10 games, PPG rank 34) with
    # a live flash signal. The producer guard keeps Fading Asset
    # off him and Next Wave claims him. (The RB ballast below his
    # healthy PPG keeps Centerpiece's youth leg, which reads a
    # top-12 healthy rank in a thin pool, from claiming him
    # first; on the verified fixture his healthy rank is deep.)
    rb_others = [_row(id=f"r{i}", name=f"R{i}", position="RB",
                      age=28.0, value=10.0, value_sf=10.0,
                      value_rank=90, ppg=5.0, ppg_rank=90,
                      ppg26_h=14.0) for i in range(10)]
    t = _row(position="RB", age=24.4, value=412.0, value_rank=13,
             ppg=10.1, ppg_rank=34, ppg26_h=10.07, recent_cur_h=13.0,
             ppg_cur_h=10.0, roleq_pct=50.0, chg90=-48.0,
             chg180=-37.0, off_peak=-41.0, fam_decay_n=4,
             starter_seasons_prior=1, ppg_games=10)
    got = _classify(_fillers(10) + rb_others + [t])
    assert got["Target"] == "Next Wave"


def test_on_the_rise_reads_prior_season_level_not_season_count():
    # Kaedon ruling (Dec 2026): the Rise-vs-Centerpiece
    # consistency read looks at the PPG LEVEL of the earlier
    # seasons, not the count. The riser shape is identical in
    # all three runs (three prior starter seasons, price
    # climbing, producing now); only the prior-season PPG level
    # (ppg_pri_h, ranked within the WR pool) changes.
    riser = dict(position="WR", age=25.0, value=300.0, value_rank=15,
                 ppg=21.0, ppg_rank=15, chg90=30.0, roleq_pct=60.0,
                 starter_seasons_prior=3)
    # Prior season at the TOP of the position (his 19.0 prior
    # healthy PPG leads the ballast): he was already producing
    # at this level, so he is proven -- Centerpiece's production
    # path, not a breakout in progress.
    hi = [_row(id=f"h{i}", name=f"H{i}", age=28.0, value=10.0,
               value_sf=10.0, value_rank=90, ppg=20.0, ppg_rank=90,
               ppg_pri_h=v)
          for i, v in enumerate([10.0, 11.0, 12.0, 13.0])]
    got = _classify(_fillers() + hi + [_row(ppg_pri_h=19.0, **riser)])
    assert got["Target"] == "Centerpiece"
    # Prior seasons at a LOW level (his 6.0 trails the ballast):
    # the Young / Mayer shape -- three prior starter seasons
    # change nothing, because none of them was at this level.
    # On the Rise, for the right reason.
    lo = [_row(id=f"l{i}", name=f"L{i}", age=28.0, value=10.0,
               value_sf=10.0, value_rank=90, ppg=20.0, ppg_rank=90,
               ppg_pri_h=v)
          for i, v in enumerate([15.0, 16.0, 17.0, 18.0])]
    got = _classify(_fillers() + lo + [_row(ppg_pri_h=6.0, **riser)])
    assert got["Target"] == "On the Rise"
    # No prior-season data at all (the prototype rows' shape):
    # unknown level reads as unproven, On the Rise stands.
    got = _classify(_fillers() + lo + [_row(**riser)])
    assert got["Target"] == "On the Rise"


def test_decline_is_judged_on_performance_not_missed_games():
    # The Lamar shape: price down hard, 8 missed games, but his
    # healthy-sample PPG (20.4) towers over his raw PPG (15.8) --
    # when he plays, he produces. NOT Fading, even with every
    # price leg firing. (ppg_decay_h is the production primary;
    # these prototype-shaped rows exercise the fallback.)
    lamar = _row(id="lam", name="Star QB", position="QB", age=29.9,
                 value=280.0, value_sf=700.0, value_rank=9,
                 ppg=15.8, ppg_rank=17, ppg26_h=20.4, chg90=-38.0,
                 chg180=-37.0, off_peak=-39.0, fam_decay_n=2,
                 starter_seasons_prior=5,
                 inj_detail={"2026": {"missed": [1, 2, 3, 4, 5, 6, 7, 8]}})
    got = _classify(_fillers() + [lamar])
    assert got["Star QB"] == "Locked-In Starter"
    # The Saquon shape: injured AND regressing -- 11.1 healthy
    # PPG at RB is a collapsed per-game level, so the Fading
    # label stands even though he also missed games.
    saquon = _row(id="saq", name="Fading RB", position="RB",
                  age=29.8, value=285.0, value_sf=285.0,
                  value_rank=25, ppg=9.7, ppg_rank=36, ppg26_h=11.1,
                  chg90=-34.0, chg180=-33.0, off_peak=-37.0,
                  fam_decay_n=1, starter_seasons_prior=6,
                  inj_detail={"2026": {"missed": [1, 2]}})
    got = _classify(_fillers() + [saquon])
    assert got["Fading RB"] == "Fading Asset"


def test_next_wave_requires_play_and_a_flash():
    # Zero NFL games (no PPG at all): cannot be Next Wave, however
    # pretty the price (the Ty Simpson shape). Falls to Stash.
    prospect = _row(id="pro", name="Prospect QB", position="QB",
                    age=23.9, value=95.0, value_rank=26, ppg=None,
                    ppg_rank=None, ppg26_h=None)
    got = _classify(_fillers() + [prospect])
    assert got["Prospect QB"] == "Stash"
    # Played, young, right price shape, but no flash signal at
    # all (healthy PPG in line with season PPG, weak role): not
    # Next Wave either.
    flat = _row(id="flt", name="Flat WR", age=23.0, value=150.0,
                value_rank=30, ppg=9.0, ppg_rank=40, ppg26_h=9.2,
                roleq_pct=30.0)
    got = _classify(_fillers() + [flat])
    assert got["Flat WR"] != "Next Wave"
    # The same player with a spike profile (healthy-sample PPG
    # 40% above his season line) IS the wave.
    spike = _row(id="spk", name="Spike WR", age=23.0, value=150.0,
                 value_rank=30, ppg=9.0, ppg_rank=40, ppg26_h=12.6,
                 roleq_pct=30.0)
    got = _classify(_fillers() + [spike])
    assert got["Spike WR"] == "Next Wave"


# --------------------------------------- Dec 2026 full-audit fix bundle
# Synthetic pins for the six general legs the full-category audit
# derived from the live snapshot (each traced to fresh 2026
# production data, never to a remembered narrative). The Dec 11
# fixture carries no ppg_pri_h / ppg_decay_h, so four of the legs
# structurally cannot fire there; the other two (the Final
# Window ceiling, the level-checked LIS veto) fired nowhere on
# the verified set -- the reproduction above is unchanged.

def test_final_window_requires_current_production():
    # The Kupp shape: 33.5 years old, 9 prior starter seasons,
    # and a PPG rank of 73 at 7.0 PPG. The old-warrior arm's
    # percentile read (70th in this pool) used to carry him in;
    # "still producing at a high level" cannot describe that
    # line. He falls to Roster Fringe.
    wr_hi = [_row(id=f"a{i}", name=f"A{i}", age=28.0, value=10.0,
                  value_sf=10.0, value_rank=90, ppg=20.0,
                  ppg_rank=90) for i in range(6)]
    wr_lo = [_row(id=f"b{i}", name=f"B{i}", age=28.0, value=10.0,
                  value_sf=10.0, value_rank=90, ppg=5.0,
                  ppg_rank=90) for i in range(14)]
    kupp = dict(position="WR", age=33.5, value=44.0, value_rank=90,
                ppg=7.0, ppg_rank=73, starter_seasons_prior=9)
    got = _classify(_fillers() + wr_hi + wr_lo + [_row(**kupp)])
    assert got["Target"] == "Roster Fringe"
    # The same veteran still producing (PPG rank 30, inside
    # the WR bar of 36) is exactly the window the label names.
    got = _classify(_fillers() + wr_hi + wr_lo
                    + [_row(**{**kupp, "ppg_rank": 30})])
    assert got["Target"] == "Final Window"
    # The bar is the bar (Kaedon, Dec 2026): a rank past it
    # exits even on arm 1's own production level -- an 85th
    # percentile in a shallow pool is a statement about the
    # pool, not about his level. The percentile escape that
    # used to re-admit this shape is gone.
    wr_top = [_row(id=f"c{i}", name=f"C{i}", age=28.0, value=10.0,
                   value_sf=10.0, value_rank=90, ppg=20.0,
                   ppg_rank=90) for i in range(3)]
    wr_bot = [_row(id=f"d{i}", name=f"D{i}", age=28.0, value=10.0,
                   value_sf=10.0, value_rank=90, ppg=5.0,
                   ppg_rank=90) for i in range(17)]
    got = _classify(_fillers() + wr_top + wr_bot + [_row(**kupp)])
    assert got["Target"] == "Roster Fringe"
    # Just past the band edge (WR rank 40 vs the bar of 36)
    # with the same top percentile: still out.
    got = _classify(_fillers() + wr_top + wr_bot
                    + [_row(**{**kupp, "ppg_rank": 40})])
    assert got["Target"] == "Roster Fringe"


def test_final_window_healthy_read_on_an_injury_sample():
    # The Evans mechanics under the new bar: a veteran whose
    # raw rank (18 at TE) sits outside the TE bar (12) but
    # whose healthy-sample rank is exactly 12 qualifies when
    # the sample was injury-shortened (missed >= 3) -- the
    # substitution every other healthy read in the classifier
    # makes. On a near-full season the raw rank stands and he
    # is out.
    te_hi = [_row(id=f"t{i}", name=f"T{i}", position="TE",
                  age=27.0, value=10.0, value_sf=10.0, value_rank=90,
                  ppg=6.0, ppg_rank=90, ppg26_h=10.0)
             for i in range(11)]
    vet = dict(position="TE", age=32.0, value=44.0, value_rank=90,
               ppg=7.0, ppg_rank=18, ppg26_h=9.0,
               starter_seasons_prior=6)
    got = _classify(_fillers() + te_hi
                    + [_row(inj_detail={"2026": {"missed": [1, 2, 3, 4]}},
                            **vet)])
    assert got["Target"] == "Final Window"
    got = _classify(_fillers() + te_hi
                    + [_row(inj_detail={"2026": {"missed": [5]}},
                            **vet)])
    assert got["Target"] == "Roster Fringe"


def test_fading_star_severe_decay_needs_one_corroboration():
    # The live Saquon shape: a former RB1 whose healthy-sample
    # PPG collapsed by roughly a third (ppg_decay_h -30), price
    # -34% off peak and still falling at 180 days, every Fading
    # Star leg firing except the decay-family count (1 of the
    # required 2). A severe primary collapse needs only the one
    # corroboration: Fading Star, not Reliable Depth.
    base = dict(position="RB", age=29.0, value=299.0, value_rank=24,
                ppg=9.3, ppg_rank=40, roleq_pct=70.0,
                off_peak=-34.0, chg180=-26.0, chg90=-26.0,
                starter_seasons_prior=6, ppg_games=11)
    got = _classify(_fillers() + [_row(fam_decay_n=1,
                                       ppg_decay_h=-30.0, **base)])
    assert got["Target"] == "Fading Star"
    # A moderate decline (-15) with the same single family is
    # still just corroboration-starved: the guard holds and he
    # is Reliable Depth (the producer guard keeps Fading Asset
    # off him on the way down).
    got = _classify(_fillers() + [_row(fam_decay_n=1,
                                       ppg_decay_h=-15.0, **base)])
    assert got["Target"] == "Reliable Depth"
    # And a severe collapse with NO corroborating family at all
    # is still not enough: one signal, however loud, is one
    # signal.
    got = _classify(_fillers() + [_row(fam_decay_n=0,
                                       ppg_decay_h=-30.0, **base)])
    assert got["Target"] == "Reliable Depth"


def test_rise_redirect_respects_the_centerpiece_floor():
    # The redirect is Centerpiece's second door, so it reads
    # the same production floor: a veteran (2+ prior seasons)
    # whose prior season was top-quartile but whose CURRENT
    # rank (30) sits outside the WR band (18) is a riser, not a
    # cornerstone -- the top-40 read no longer re-admits him.
    pri = [_row(id=f"p{i}", name=f"P{i}", age=28.0, value=10.0,
                value_sf=10.0, value_rank=90, ppg=20.0, ppg_rank=90,
                ppg_pri_h=v)
           for i, v in enumerate([10.0, 11.0, 12.0, 13.0])]
    riser = dict(position="WR", age=25.0, value=300.0, value_rank=15,
                 ppg=15.0, chg90=30.0, roleq_pct=60.0, ppg_pri_h=19.0)
    got = _classify(_fillers() + pri
                    + [_row(ppg_rank=30, starter_seasons_prior=2,
                            **riser)])
    assert got["Target"] == "On the Rise"
    # Exactly 1 prior season keeps the wider read (sophomore
    # protection, mirroring the floor): the same shape is a
    # Centerpiece through the redirect.
    got = _classify(_fillers() + pri
                    + [_row(ppg_rank=30, starter_seasons_prior=1,
                            **riser)])
    assert got["Target"] == "Centerpiece"
    # And a veteran whose current rank IS inside the band still
    # graduates through the redirect.
    got = _classify(_fillers() + pri
                    + [_row(ppg_rank=15, starter_seasons_prior=2,
                            **riser)])
    assert got["Target"] == "Centerpiece"


def test_locked_in_starter_decline_veto_is_level_checked():
    # The Taylor shape: RB7 by value, RB9 in PPG, 13 games --
    # but his per-game line regressed from an RB3 peak
    # (ppg_decay_h -20), and the flat decline veto stranded him
    # in Roster Fringe (too old for Centerpiece's cap and Final
    # Window's floor, too expensive for Reliable Depth's price
    # ceiling). A top-of-position CURRENT level is regression
    # from a peak, not erosion out of starter grade: locked in.
    base = dict(position="RB", age=27.9, value=573.0, value_rank=7,
                ppg=17.6, roleq_pct=90.0, off_peak=-16.0,
                chg180=-8.0, chg90=-10.0, starter_seasons_prior=5,
                ppg_games=13)
    got = _classify(_fillers(10)
                    + [_row(ppg_rank=9, ppg_decay_h=-20.0, **base)])
    assert got["Target"] == "Locked-In Starter"
    # The veto still fires where the erosion is reaching his
    # starter status: the same decline at PPG rank 28 (inside
    # the RB starter band of 30, outside the near-the-top line
    # of 18) is not locked in -- and with a top-10 price he has
    # no depth home either.
    got = _classify(_fillers(10)
                    + [_row(ppg_rank=28, ppg_decay_h=-20.0,
                            **{**base, "ppg": 12.0})])
    assert got["Target"] == "Roster Fringe"
    # The same rank-28 line WITHOUT the decline is a Locked-In
    # Starter as always: only the veto changed, not the band.
    got = _classify(_fillers(10)
                    + [_row(ppg_rank=28, ppg_decay_h=-5.0,
                            **{**base, "ppg": 12.0})])
    assert got["Target"] == "Locked-In Starter"


def test_next_man_up_excludes_a_proven_producer():
    # The Wan'Dale shape: the #2 by value on his team behind a
    # top-5 WR1 -- but his own prior season produced at a
    # top-quartile level (a top-20 PPG season on record). That
    # is standalone value proven, not a handcuff awaiting an
    # event: Reliable Depth, whose production leg reaches him.
    elite = _row(id="e1", name="Elite WR", position="WR", team="NYG",
                 age=25.0, value=700.0, value_sf=700.0, value_rank=5,
                 ppg=20.0, ppg_rank=3)
    pri = [_row(id=f"p{i}", name=f"P{i}", age=28.0, value=10.0,
                value_sf=10.0, value_rank=90, ppg=20.0, ppg_rank=90,
                ppg_pri_h=v)
           for i, v in enumerate([8.0, 9.0, 10.0, 11.0])]
    base = dict(position="WR", team="NYG", age=26.0, value=128.0,
                value_rank=60, ppg=9.0, ppg_rank=54, ppg_games=9,
                starter_seasons_prior=2)
    got = _classify(_fillers() + [elite] + pri
                    + [_row(ppg_pri_h=14.0, **base)])
    assert got["Target"] == "Reliable Depth"
    # The same #2 shape with a low prior level (no proven
    # season on record) is a true Next Man Up.
    got = _classify(_fillers() + [elite] + pri
                    + [_row(ppg_pri_h=5.0, **base)])
    assert got["Target"] == "Next Man Up"


def test_reliable_depth_rescue_floors_a_hurt_proven_producer():
    # The Achane shape: RB5 in PPG last season (prior level at
    # the top of this pool), 3 games played against 11 missed
    # this year, price still top-10 at RB. Too expensive for
    # Reliable Depth's price ceiling, too small a sample for
    # the starter tiers (Locked-In's 4-game sanity included),
    # he landed in Stash -- a lottery-ticket label on a proven
    # producer. The rescue floors him at Reliable Depth.
    pri = [_row(id=f"p{i}", name=f"P{i}", position="RB", age=28.0,
                value=10.0, value_sf=10.0, value_rank=90, ppg=20.0,
                ppg_rank=90, ppg_pri_h=v)
           for i, v in enumerate([10.0, 11.0, 12.0, 13.0])]
    base = dict(position="RB", age=25.2, value=480.0, value_rank=10,
                ppg=8.2, ppg_rank=49, starter_seasons_prior=3,
                off_peak=-35.0, chg180=-30.0, chg90=-22.0)
    hurt = _row(ppg_pri_h=20.0, ppg_games=3,
                inj_detail={"2026": {"missed": list(range(1, 12))}},
                **base)
    got = _classify(_fillers(5) + pri + [hurt])
    assert got["Target"] == "Reliable Depth"
    # No proven season on record (prior level at the bottom of
    # the pool): no rescue, and the price ceiling stands --
    # Stash, as before.
    unproven = _row(ppg_pri_h=5.0, ppg_games=3,
                    inj_detail={"2026": {"missed": list(range(1, 12))}},
                    **base)
    got = _classify(_fillers(5) + pri + [unproven])
    assert got["Target"] == "Stash"
    # A played-through collapse is not an injury sample: 12
    # games against 2 missed at the same rank is shown
    # production, and the rescue does not fire.
    played = _row(ppg_pri_h=20.0, ppg_games=12,
                  inj_detail={"2026": {"missed": [1, 2]}}, **base)
    got = _classify(_fillers(5) + pri + [played])
    assert got["Target"] == "Stash"


def test_centerpiece_floor_healthy_read_needs_an_injury_sample():
    # Kaedon ruling (Dec 2026): the floor's healthy-sample
    # read is an injury substitution, not a free second print.
    # Every other healthy substitution in the classifier
    # (Blue Chip, Locked-In Starter) requires missed >= 3; the
    # floor read it unconditioned, which carried two live
    # veterans whose raw rank was outside the band and whose
    # healthy rank was inside it on a nearly full season (the
    # Wilson / Odunze shape: missed 0-1). At 2+ prior seasons
    # the healthy read now counts only on an injury-shortened
    # sample.
    base = dict(position="WR", age=23.0, value=482.0, value_rank=13,
                ppg=9.0, ppg_rank=45, ppg26_h=14.0, chg90=12.0,
                roleq_pct=90.0, starter_seasons_prior=2)
    # 17 WRs with a higher healthy-sample PPG put the target's
    # healthy rank at 18 -- inside the WR band (18) -- while
    # his raw rank (45) is well outside it.
    hballast = [_row(id=f"h{i}", name=f"H{i}", position="WR",
                     age=28.0, value=10.0, value_sf=10.0,
                     value_rank=90, ppg=20.0, ppg_rank=90,
                     ppg26_h=15.0) for i in range(17)]
    # Low-PPG WR ballast keeps the target's within-position
    # PPG percentile (an insulation input) off the floor of
    # this small pool.
    low = [_row(id=f"l{i}", name=f"L{i}", position="WR", age=28.0,
                value=10.0, value_sf=10.0, value_rank=90, ppg=5.0,
                ppg_rank=90) for i in range(12)]
    # Missed 1: the healthy read does not count, the floor
    # fails, and he falls through to On the Rise.
    got = _classify(_fillers(10) + hballast + low
                    + [_row(inj_detail={"2026": {"missed": [5]}},
                            **base)])
    assert got["Target"] == "On the Rise"
    # Missed 4: an injury-shortened sample, the healthy read
    # is the substitution it is everywhere else -- Centerpiece.
    got = _classify(_fillers(10) + hballast + low
                    + [_row(inj_detail={"2026": {"missed": [1, 2, 3, 4]}},
                            **base)])
    assert got["Target"] == "Centerpiece"


def test_reliable_depth_fall_through_for_a_vetoed_proven_producer():
    # The Wilson shape (Kaedon ruling, Dec 2026): a proven
    # producer (prior season at the top of the pool) whose
    # current PPG rank (25 at WR) sits inside the starter band
    # (42) but outside Centerpiece's band (18), priced in the
    # top 20 overall, with the decline veto active at that
    # rank. Centerpiece's floor rejects him (healthy rank 22,
    # but he missed only 1 game, so the healthy read no longer
    # counts), Locked-In Starter's veto rejects him, and
    # Reliable Depth's price ceiling rejected him too -- he
    # landed in Roster Fringe, a no-thesis label on a starting
    # producer. The proven-producer fall-through waives the
    # ceiling: prior top-quartile season plus current
    # starter-band production is this tier's track record.
    hballast = [_row(id=f"h{i}", name=f"H{i}", position="WR",
                     age=28.0, value=10.0, value_sf=10.0,
                     value_rank=90, ppg=20.0, ppg_rank=90,
                     ppg26_h=15.0) for i in range(21)]
    pri = [_row(id=f"q{i}", name=f"Q{i}", position="WR", age=28.0,
                value=10.0, value_sf=10.0, value_rank=90, ppg=20.0,
                ppg_rank=90, ppg_pri_h=v)
           for i, v in enumerate([10.0, 11.0, 12.0, 13.0])]
    wilson = dict(position="WR", age=26.0, value=470.0, value_rank=8,
                  ppg=13.0, ppg_rank=25, ppg26_h=14.0,
                  starter_seasons_prior=3, ppg_games=14,
                  ppg_decay_h=-15.0,
                  inj_detail={"2026": {"missed": [5]}})
    got = _classify(_fillers(10) + hballast + pri
                    + [_row(ppg_pri_h=19.0, **wilson)])
    assert got["Target"] == "Reliable Depth"
    # The same price and production with NO proven season on
    # record (prior level at the bottom of the pool): the
    # fall-through does not fire, the ceiling stands, and he
    # is Roster Fringe as before.
    got = _classify(_fillers(10) + hballast + pri
                    + [_row(ppg_pri_h=5.0, **wilson)])
    assert got["Target"] == "Roster Fringe"


def test_centerpiece_floor_prior_counts_when_injury_ate_the_year():
    # Kaedon ruling (Dec 2026): "prior season counts when
    # injury ate the year" -- the Achane principle. A proven
    # player (2+ prior seasons, prior season top-quartile)
    # whose current season is injury-dominated (missed >= 3
    # and at least as many missed as played) has no current
    # sample worth judging: the prior season satisfies
    # Centerpiece's production floor at any season count. The
    # price / insulation bands still apply -- this shape sits
    # inside them; the same shape below the bands is the
    # Reliable Depth rescue's floor (pinned in
    # test_reliable_depth_rescue_floors_a_hurt_proven_producer,
    # whose price geometry the bands reject).
    pri = [_row(id=f"p{i}", name=f"P{i}", position="RB", age=28.0,
                value=10.0, value_sf=10.0, value_rank=90, ppg=20.0,
                ppg_rank=90, ppg_pri_h=v)
           for i, v in enumerate([10.0, 11.0, 12.0, 13.0])]
    low = [_row(id=f"l{i}", name=f"L{i}", position="RB", age=28.0,
                value=10.0, value_sf=10.0, value_rank=90, ppg=5.0,
                ppg_rank=90) for i in range(12)]
    base = dict(position="RB", age=23.5, value=750.0, value_rank=4,
                ppg=11.5, ppg_rank=49, starter_seasons_prior=3,
                roleq_pct=90.0, chg90=5.0)
    pool = _fillers(5) + pri + low
    # (a) Missed 11, played 3, prior season at the top of the
    # pool, current rank (49) outside every current read:
    # Centerpiece on the prior season.
    hurt = _row(ppg_pri_h=20.0, ppg_games=3,
                inj_detail={"2026": {"missed": list(range(1, 12))}},
                **base)
    got = _classify(pool + [hurt])
    assert got["Target"] == "Centerpiece"
    # (b) The same proven player who PLAYED through the year
    # (12 played, 2 missed) at the same rank: shown
    # production, the arm does not fire -- Stash.
    played = _row(ppg_pri_h=20.0, ppg_games=12,
                  inj_detail={"2026": {"missed": [1, 2]}}, **base)
    got = _classify(pool + [played])
    assert got["Target"] == "Stash"
    # (c) The same injury sample with no proven season behind
    # it (prior level at the bottom of the pool): the arm does
    # not fire -- Stash.
    unproven = _row(ppg_pri_h=5.0, ppg_games=3,
                    inj_detail={"2026": {"missed": list(range(1, 12))}},
                    **base)
    got = _classify(pool + [unproven])
    assert got["Target"] == "Stash"


def test_centerpiece_sustained_print_and_top_producer_band():
    # Kaedon (Dec 2026): "that's too many. also chuba is
    # getting too boosted for his one year despite being
    # older." Two tightenings to Centerpiece's proven path:
    # (A) Sustained-print corroboration: at 2+ prior seasons, a
    # veteran past his position's young-breakout age line (RB
    # 25, WR 26, TE 27, QB 29) whose prior season was NOT
    # top-quartile has a spike year, not a track record -- his
    # current print no longer satisfies the floor by itself.
    # Below the line the same print reads as a young breakout;
    # with a top-quartile prior season it is corroborated. The
    # leg reads MEASURED priors only (an unmeasured prior
    # season is not a weak one). (B) The band is a top-producer
    # line: RB / WR 24 -> 18 (QB / TE stay 12). A build-around
    # is a top-18 producer, not a low-end RB2 / WR2.
    pri = [_row(id=f"p{i}", name=f"P{i}", position="RB", age=28.0,
                value=10.0, value_sf=10.0, value_rank=90, ppg=20.0,
                ppg_rank=90, ppg_pri_h=v)
           for i, v in enumerate([10.0, 11.0, 12.0, 13.0])]
    low = [_row(id=f"l{i}", name=f"L{i}", position="RB", age=28.0,
                value=10.0, value_sf=10.0, value_rank=90, ppg=5.0,
                ppg_rank=90) for i in range(12)]
    # The Hubbard shape: 27.5-year-old RB, 2 prior seasons, an
    # RB2 current print, priced into the loosest band on
    # insulation (82.4 in this pool).
    hub = dict(position="RB", age=27.5, value=425.0, value_rank=10,
               ppg=23.0, ppg_rank=2, ppg_games=13, chg90=12.0,
               roleq_pct=90.0, starter_seasons_prior=2)
    pool = _fillers(30) + pri + low
    # (A1) Prior season measured at the bottom of the pool
    # (his 8.0 trails the ballast): the spike stands alone, the
    # floor closes, and he is what his production still earns
    # -- a Locked-In Starter, not a cornerstone.
    got = _classify(pool + [_row(ppg_pri_h=8.0, **hub)])
    assert got["Target"] == "Locked-In Starter"
    # (A2) The same shape with a top-quartile prior season
    # (his 20.0 leads the ballast): corroborated -- Centerpiece.
    got = _classify(pool + [_row(ppg_pri_h=20.0, **hub)])
    assert got["Target"] == "Centerpiece"
    # (A3) The same weak-prior spike UNDER the RB age line
    # (24.5): a young breakout, not a veteran spike --
    # Centerpiece stands.
    got = _classify(pool + [_row(ppg_pri_h=8.0,
                                 **{**hub, "age": 24.5})])
    assert got["Target"] == "Centerpiece"
    # (A4) The injury arm is untouched past the line: a veteran
    # whose year was eaten by injury (11 missed, 3 played) with
    # a top-quartile prior season still satisfies the floor on
    # the prior print.
    hurt = dict(position="RB", age=27.5, value=750.0,
                value_rank=4, ppg=11.5, ppg_rank=49,
                starter_seasons_prior=3, roleq_pct=90.0,
                chg90=5.0)
    got = _classify(_fillers(5) + pri + low
                    + [_row(ppg_pri_h=20.0, ppg_games=3,
                            inj_detail={"2026": {"missed":
                                                 list(range(1, 12))}},
                            **hurt)])
    assert got["Target"] == "Centerpiece"
    # (B) The band edge, isolated from (A) by age (24.0 is
    # under the RB line, so no corroboration is in play): a
    # rank-19 or rank-20 current print no longer satisfies the
    # floor; rank 18 -- the last top-producer spot -- does.
    band = dict(position="RB", age=24.0, value=425.0,
                value_rank=10, ppg=19.0, chg90=0.0,
                roleq_pct=90.0, starter_seasons_prior=2,
                ppg_games=13)
    pool_b = _fillers(30) + low
    got = _classify(pool_b + [_row(ppg_rank=20, **band)])
    assert got["Target"] != "Centerpiece"
    got = _classify(pool_b + [_row(ppg_rank=19, **band)])
    assert got["Target"] != "Centerpiece"
    got = _classify(pool_b + [_row(ppg_rank=18, **band)])
    assert got["Target"] == "Centerpiece"


# --------------------------------------- error-hunt cleanup bundle
# Sample floors, missing-as-unknown role quality, the insulation
# PPG leg's healthy substitution, and the Blue Chip cap (Dec
# 2026). The Dec 11 fixture rows carry no games fields, so these
# legs are pinned on synthetic rows like the bundles above.

def test_healthy_rank_needs_three_healthy_games():
    # The Dart mirage: one healthy game at a huge PPG would top
    # the healthy ranking and, through the LIS substitution,
    # lock in a player whose raw rank is nowhere near the band.
    # At 2 healthy games the healthy read does not exist; at 3
    # it does (the Lamar preservation: his LIS rests on exactly
    # a 3-game healthy sample).
    rb_hi = [_row(id=f"h{i}", name=f"H{i}", position="RB", age=28.0,
                  value=1000.0 + i, value_sf=1000.0 + i,
                  value_rank=90, ppg=20.0, ppg_rank=90, ppg26_h=18.0,
                  games_h=10)
             for i in range(25)]
    rb_lo = [_row(id=f"l{i}", name=f"L{i}", position="RB", age=28.0,
                  value=900.0 + i, value_sf=900.0 + i, value_rank=90,
                  ppg=4.0, ppg_rank=90, ppg26_h=5.0, games_h=10)
             for i in range(20)]
    # Age 25.5 keeps Next Wave's flash (his healthy pop is
    # real) out of this test: the calibration round moved the
    # Wave age line to 25.0, and at 25.0 sharp he would enter
    # it at 2 healthy games instead of landing in depth.
    base = dict(position="RB", age=25.5, value=300.0, value_sf=300.0,
                value_rank=10, ppg=11.0, ppg_rank=46, ppg26_h=26.0,
                starter_seasons_prior=2, ppg_games=7,
                inj_detail={"2026": {"missed": list(range(1, 11))}})
    # 26.0 healthy PPG would rank 1st of this ballast -- but on
    # 2 healthy games there is no healthy rank to substitute,
    # so the raw rank (46, outside the RB band of 30) is the
    # read and he is depth.
    got = _classify(rb_hi + rb_lo + [_row(games_h=2, **base)])
    assert got["Target"] == "Reliable Depth"
    # At exactly 3 healthy games the rank exists (his 26.0 tops
    # the ballast, so it is 1st) and the substitution locks
    # him in.
    got = _classify(rb_hi + rb_lo + [_row(games_h=3, **base)])
    assert got["Target"] == "Locked-In Starter"
    # Unmeasured sample (no games_h on the row) reads as
    # unknown, never as below the floor: the rank stands.
    got = _classify(rb_hi + rb_lo + [_row(**base)])
    assert got["Target"] == "Locked-In Starter"


def test_decline_verdict_needs_four_healthy_games():
    # The verdict is a ratio of two season means; below 4
    # healthy games on a measured sample it reads unknown, not
    # decline, on either side of the ratio.
    assert vc._perf_declining({"ppg_decay_h": -30.0, "games_h": 3}) \
        is False
    assert vc._perf_declining({"ppg_decay_h": -30.0, "games_h": 4}) \
        is True
    assert vc._perf_declining({"ppg_decay_h": -30.0, "games_h": 9,
                               "games_pri_h": 3}) is False
    assert vc._perf_declining({"ppg_decay_h": -30.0, "games_h": 9,
                               "games_pri_h": 4}) is True
    # Unmeasured samples never void the verdict (prototype rows
    # carry no games fields at all).
    assert vc._perf_declining({"ppg_decay_h": -30.0}) is True
    assert vc._perf_declining({"ppg_decay_h": -5.0, "games_h": 9}) \
        is False


def test_missing_role_quality_reweights_insulation_not_invents_40():
    # One QB alone in his pool: _ppg_pct is 100 by construction,
    # age score 96.875 at 25, stability 100 on flat inputs,
    # tenure 45 on zero prior seasons.
    base = dict(position="QB", age=25.0, value=100.0, value_sf=100.0,
                value_rank=60, ppg=20.0, ppg_rank=10, ppg26_h=None,
                starter_seasons_prior=0)
    out = vc.compute_player_categories(
        [_row(roleq_pct=None, **base)], season_key="2026")
    # (0.30*96.875 + 0.25*100 + 0.15*100 + 0.10*45) / 0.80
    assert out[0]["insulation"] == 92.0
    # A measured role counts as itself -- even a 0, which the
    # old `or 40` silently upgraded to the invented default.
    out = vc.compute_player_categories(
        [_row(roleq_pct=0.0, **base)], season_key="2026")
    assert out[0]["insulation"] == 73.6
    out = vc.compute_player_categories(
        [_row(roleq_pct=40.0, **base)], season_key="2026")
    assert out[0]["insulation"] == 81.6


def test_insulation_ppg_leg_substitutes_the_healthy_sample():
    # Five QBs: the target's raw PPG (15.0) sits 4th of 5 (raw
    # percentile 25) while his healthy PPG (30.0) tops the pool
    # (healthy percentile 100). The other legs are held equal,
    # so the insulation gap between the variants is exactly the
    # PPG leg's substitution: 0.25 * (100 - 25) = 18.75.
    fillers = [_row(id=f"q{i}", name=f"Q{i}", position="QB",
                    age=28.0, value=10.0, value_sf=10.0,
                    value_rank=90, ppg=ppg, ppg_rank=90,
                    ppg26_h=h, games_h=10)
               for i, (ppg, h) in enumerate(
                   [(20.0, 19.0), (18.0, 17.0), (16.0, 13.0),
                    (14.0, 12.0)])]
    base = dict(position="QB", age=28.0, value=100.0, value_sf=100.0,
                value_rank=20, ppg=15.0, ppg_rank=20, ppg26_h=30.0,
                roleq_pct=50.0, starter_seasons_prior=2,
                inj_detail={"2026": {"missed": [1, 2, 3]}})

    def _ins(**kw):
        out = vc.compute_player_categories(
            fillers + [_row(**{**base, **kw})], season_key="2026")
        return {p["name"]: p["insulation"] for p in out}["Target"]

    # Missed >= 3 with a real healthy sample: substitution.
    assert abs(_ins(games_h=8) - _ins(games_h=1) - 18.75) < 0.2
    # The Dart guard: on ONE healthy game there is no healthy
    # percentile, so nothing substitutes -- his insulation is
    # the raw-read number, identical to a no-healthy-PPG row.
    out = vc.compute_player_categories(
        fillers + [_row(**{**base, "games_h": 1, "ppg26_h": None})],
        season_key="2026")
    raw_only = {p["name"]: p["insulation"] for p in out}["Target"]
    assert _ins(games_h=1) == raw_only
    # And without the injury sample (missed < 3) the raw read
    # stands however good the healthy sample is.
    out = vc.compute_player_categories(
        fillers + [_row(**{**base, "games_h": 8,
                           "inj_detail": {"2026": {"missed": [1]}}})],
        season_key="2026")
    assert {p["name"]: p["insulation"] for p in out}["Target"] \
        == raw_only


def test_blue_chip_cap_admits_bovr_24_not_25():
    # A top-6 producer with elite insulation: the only leg in
    # question is the best-of overall-rank cap. Fillers above
    # him set his best-of rank exactly. The cap was widened to
    # 26 for the Jordan Love print and reverted to 24 when
    # Kaedon's calibration round ruled that shape a
    # Centerpiece (Dec 2026). The target is a WR: quarterbacks
    # carry their own tighter price line (see the next test),
    # so the overall cap is pinned here on a position it
    # governs alone.
    def _target(n_above):
        fillers = [_row(id=f"f{i}", name=f"F{i}", position="RB",
                        age=30.0, value=200.0 + i, value_sf=200.0 + i,
                        value_rank=90, ppg=5.0, ppg_rank=90)
                   for i in range(n_above)]
        t = _row(position="WR", age=28.0, value=100.0,
                 value_sf=100.0, value_rank=5, ppg=24.0, ppg_rank=5,
                 roleq_pct=90.0, starter_seasons_prior=3)
        return _classify(fillers + [t])["Target"]

    assert _target(23) == "Blue Chip"   # best-of rank 24
    assert _target(24) == "Centerpiece"  # 25: the cap binds again
    assert _target(25) == "Centerpiece"  # 26: past every band's edge


def test_blue_chip_qb_price_line_excludes_the_love_shape():
    # Kaedon ruling (Dec 2026): a quarterback's best-of rank is
    # carried by his Superflex price, so a QB must be more
    # elite on that scale than the overall cap -- inside 20.
    # The live shape it excludes: Jordan Love, insulation 90.4,
    # a QB5 print, best-of 23 -- a Centerpiece. The same shape
    # at RB keeps the tier (the line is the position's), and a
    # QB inside the line is untouched.
    def _target(n_above, pos="QB"):
        fillers = [_row(id=f"f{i}", name=f"F{i}", position="RB",
                        age=30.0, value=200.0 + i, value_sf=200.0 + i,
                        value_rank=90, ppg=5.0, ppg_rank=90)
                   for i in range(n_above)]
        t = _row(position=pos, age=28.0, value=100.0,
                 value_sf=100.0, value_rank=5, ppg=24.0, ppg_rank=5,
                 roleq_pct=90.0, starter_seasons_prior=3)
        return _classify(fillers + [t])["Target"]

    assert _target(19) == "Blue Chip"    # QB at best-of 20: in
    assert _target(22) == "Centerpiece"  # QB at best-of 23: the Love shape
    assert _target(22, pos="WR") == "Blue Chip"  # same price, not a QB


def test_blue_chip_qb_cap_demotes_the_sixth_quarterback():
    # Kaedon ruling (Dec 2026): at most five quarterbacks hold
    # Blue Chip in a snapshot, however many pass every leg.
    # The demotion follows the tier's own ordering -- best-of
    # overall rank -- so the lowest-priced qualifier falls
    # through to the category his profile earns (Centerpiece),
    # and at five qualifiers the cap does not bind at all.
    # Every target here sits inside the QB price line (best-of
    # 1-6), so the cap is the only leg that can move one.
    def _pool(n_qbs):
        fillers = [_row(id=f"q{i}", name=f"QF{i}", position="QB",
                        age=30.0, value=10.0, value_sf=10.0,
                        value_rank=90, ppg=5.0, ppg_rank=90)
                   for i in range(30)]
        targets = [
            _row(id=f"t{i}", name=f"QB{i}", position="QB", age=26.0,
                 value=600.0 - 10 * i, value_sf=600.0 - 10 * i,
                 value_rank=i + 1, ppg=30.0 - i, ppg_rank=i + 1,
                 roleq_pct=90.0, starter_seasons_prior=3)
            for i in range(n_qbs)]
        return _classify(fillers + targets)

    got = _pool(6)
    assert [got[f"QB{i}"] for i in range(5)] == ["Blue Chip"] * 5
    assert got["QB5"] == "Centerpiece"  # the sixth, on price
    got = _pool(5)
    assert [got[f"QB{i}"] for i in range(5)] == ["Blue Chip"] * 5


def test_build_around_tiers_require_holding_the_job():
    # The Kyler Murray shape (Kaedon ruling, Dec 2026): elite
    # price / production / insulation reads, but the chart says
    # he lost the job -- third QB on his team, active, no injury
    # designation. Build-around tiers are closed to him; he
    # falls through to the starter tier his profile earns.
    # 19 fillers put his best-of rank at 20, inside the
    # quarterback price line (20; the overall cap is 24 since
    # the calibration round reverted the Love widening); the
    # gate is the leg under test.
    fillers = [_row(id=f"f{i}", name=f"F{i}", position="RB",
                    age=30.0, value=200.0 + i, value_sf=200.0 + i,
                    value_rank=90, ppg=5.0, ppg_rank=90)
               for i in range(19)]
    base = dict(position="QB", age=28.0, value=100.0, value_sf=100.0,
                value_rank=5, ppg=24.0, ppg_rank=5, roleq_pct=90.0,
                starter_seasons_prior=3)

    def _target(**depth):
        return _classify(fillers + [_row(**{**base, **depth})])["Target"]

    assert _target() == "Blue Chip"  # no chart data: gate silent
    assert _target(depth_order=1) == "Blue Chip"  # he is the starter
    # The Maye shape: demoted on the chart (QB3) but designated
    # Out -- the job is waiting for him, the gate reads job
    # loss, not availability, and does not fire.
    assert _target(depth_order=3, depth_inj="Out") == "Blue Chip"
    assert _target(depth_order=3, depth_inj="IR") == "Blue Chip"
    # Healthy and third on the chart: blocked from Blue Chip
    # AND Centerpiece, lands on his production.
    assert _target(depth_order=3) == "Locked-In Starter"
    assert _target(depth_order=2) == "Locked-In Starter"


def test_starter_gate_covers_the_centerpiece_bands_and_redirect():
    # The bands path: a QB priced into the ins >= 75 / bovr <= 35
    # band with a top-12 print is a Centerpiece -- unless the
    # chart says he is a healthy backup.
    fillers = [_row(id=f"f{i}", name=f"F{i}", position="RB",
                    age=30.0, value=200.0 + i, value_sf=200.0 + i,
                    value_rank=90, ppg=5.0, ppg_rank=90)
               for i in range(29)]
    base = dict(position="QB", age=28.0, value=100.0, value_sf=100.0,
                value_rank=20, ppg=22.0, ppg_rank=10, roleq_pct=90.0,
                starter_seasons_prior=3)
    got = _classify(fillers + [_row(**base)])
    assert got["Target"] == "Centerpiece"  # best-of rank 30
    got = _classify(fillers + [_row(depth_order=2, **base)])
    assert got["Target"] not in ("Blue Chip", "Centerpiece")
    # The On the Rise redirect path: a proven riser the redirect
    # would promote to Centerpiece stays On the Rise when the
    # chart says he is a healthy WR4.
    wr_fill = [_row(id=f"w{i}", name=f"W{i}", position="WR",
                    age=30.0, value=200.0 + i, value_sf=200.0 + i,
                    value_rank=90, ppg=8.0, ppg_rank=90,
                    ppg_pri_h=10.0)
               for i in range(55)]
    riser = dict(position="WR", age=26.0, value=100.0, value_sf=100.0,
                 value_rank=20, ppg=15.0, ppg_rank=20, ppg_pri_h=20.0,
                 chg90=20.0, roleq_pct=90.0, starter_seasons_prior=1)
    got = _classify(wr_fill + [_row(**riser)])
    assert got["Target"] == "Centerpiece"
    got = _classify(wr_fill + [_row(depth_order=4, **riser)])
    assert got["Target"] == "On the Rise"
    # A WR3 is a starter (three-wide base): the gate's line is
    # the starting slots, not the top of the chart.
    got = _classify(wr_fill + [_row(depth_order=3, **riser)])
    assert got["Target"] == "Centerpiece"


# ------------------------------------------------------- storage / loader
class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *args, **kwargs):
        pass

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, rows):
        self._rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _FakeCursor(self._rows)

    def commit(self):
        pass


def _reset_cache():
    vc._CATEGORIES_CACHE["data"] = None
    vc._CATEGORIES_CACHE["ts"] = 0.0


def test_loader_fails_closed_when_the_db_is_unreachable(monkeypatch):
    import dashboard_services.db as db

    def _boom():
        raise RuntimeError("no db")

    monkeypatch.setattr(db, "get_conn", _boom)
    _reset_cache()
    assert vc.get_value_categories() == {}


def test_loader_returns_the_snapshot(monkeypatch):
    import datetime

    import dashboard_services.db as db

    rows = [
        {"asset_id": "9221", "category": "Blue Chip",
         "snapshot_date": datetime.date(2026, 12, 1)},
        {"asset_id": "2027_1_early", "category": "Blue Chip",
         "snapshot_date": datetime.date(2026, 12, 1)},
    ]
    monkeypatch.setattr(db, "get_conn", lambda: _FakeConn(rows))
    monkeypatch.setattr(vc, "init_value_categories_db", lambda: None)
    _reset_cache()
    snap = vc.get_value_categories()
    assert snap["snapshot_date"] == "2026-12-01"
    assert snap["categories"] == {"9221": "Blue Chip",
                                  "2027_1_early": "Blue Chip"}
    _reset_cache()


# --------------------------------------- insulation availability legs
# (Dec 2026): the stability leg taxed the same missed games three
# ways -- the role leg read season-aggregate shares (fixed upstream
# in composites), the tenure leg erased takeover/injury seasons
# (fixed in _career_starter_seasons), and the stability leg charged
# an injury spell's value slide raw while reading a too-short value
# history as perfect stability. The two stability halves are pinned
# here on synthetic rows; rows carry the plumbed spell decomposition
# (val_inj_drop / val_inj_frac) and history length (hist_days) the
# production rows carry.

_INS_BASE = dict(roleq_pct=80.0, starter_seasons_prior=2)


def _ins_of(row):
    out = vc.compute_player_categories(_fillers() + [row],
                                       season_key="2026")
    return {p["name"]: p for p in out}["Target"]["insulation"]


def _ins_core():
    # The four non-stability legs for the _INS_BASE target: the lone
    # WR in his pool (ppg percentile 100), roleq 80, two starter
    # seasons (tenure 45 + 2*18 = 81).
    return (0.30 * vc._age_score("WR", 26.0) + 0.25 * 100.0
            + 0.20 * 80.0 + 0.10 * 81)


def test_insulation_stability_undoes_the_injury_fraction_of_a_spell_drop():
    # The Maye shape: off_peak -34, chg180 -32, with a documented
    # spell whose -21.1% window drop the injury accounts for 68.4%
    # of (graduated pre-spell read at pre_drop -16.3).
    base = dict(off_peak=-34.0, chg180=-32.0, **_INS_BASE)
    plain = _ins_of(_row(**base))
    # Raw: stab = 100 - 34*1.6 - 32*0.15 = 40.8.
    assert plain == pytest.approx(_ins_core() + 0.15 * 40.8, abs=0.11)
    adj = _ins_of(_row(val_inj_drop=-21.11, val_inj_frac=0.684, **base))
    # Undo factor 1 - 21.11*0.684/100 = 0.8556: off -34 -> -22.9,
    # chg -32 -> -20.5, stab 40.8 -> 60.3.
    assert adj == pytest.approx(_ins_core() + 0.15 * 60.34, abs=0.15)
    assert adj > plain + 2.5


def test_insulation_stability_charges_an_unexplained_slide_in_full():
    base = dict(off_peak=-34.0, chg180=-32.0, **_INS_BASE)
    # No spell on record, a spell the injury accounts for none of,
    # and a value RISE across the spell window all read exactly
    # like the raw formula: the adjustment only ever relieves an
    # injury-explained penalty.
    for kw in (dict(), dict(val_inj_drop=-21.11, val_inj_frac=0.0),
               dict(val_inj_drop=12.0, val_inj_frac=1.0)):
        got = _ins_of(_row(**{**base, **kw}))
        assert got == pytest.approx(_ins_core() + 0.15 * 40.8, abs=0.11)


def test_insulation_stability_adjustment_never_creates_a_bonus():
    # off_peak -5 with a fully explained -40 spell drop: undoing
    # the whole spell move would push the off-peak read ABOVE his
    # peak (+58). It caps at 0 -- the penalty is relieved, no
    # credit is manufactured -- while the still-negative chg180
    # read keeps its (relieved) charge: stab = 100 - 83.3*0.15.
    got = _ins_of(_row(off_peak=-5.0, chg180=-90.0,
                       val_inj_drop=-40.0, val_inj_frac=1.0, **_INS_BASE))
    assert got == pytest.approx(_ins_core() + 0.15 * 87.5, abs=0.15)


def test_insulation_stability_leg_is_unknown_on_a_short_history():
    base = dict(off_peak=-34.0, chg180=-32.0, **_INS_BASE)
    # A value series shorter than the leg's own 180-day window:
    # chg180 is unmeasurable and the peak is a short-series peak.
    # The leg is excluded -- not zeroed, not perfected -- and the
    # remaining weights renormalize (they sum to 0.85).
    short = _ins_of(_row(hist_days=100, **base))
    assert short == pytest.approx(_ins_core() / 0.85, abs=0.11)
    # A spotless short series reads identically: absent data
    # manufactures neither a penalty nor a perfect score.
    short_clean = _ins_of(_row(hist_days=100, off_peak=0.0,
                               chg180=None, **_INS_BASE))
    assert short_clean == pytest.approx(_ins_core() / 0.85, abs=0.11)
    # At the full window the leg reads normally again.
    full = _ins_of(_row(hist_days=180, **base))
    assert full == pytest.approx(_ins_core() + 0.15 * 40.8, abs=0.11)


# --------------------------------------- Dec 2026 error-hunt finds 1+2
# Find 1: the career starter-season count erased committee-lead
# seasons (a flat 55% snap line vs the modern lead back's
# 46-54%), and the sustained-print corroboration judged a
# split-lead prior season on the raw percentile alone. Find 2:
# an empty healthy sample read as decline through the prototype
# fallback. Each leg pinned separately below.

def _adv(pid, season, pos, share, games, touches=None, targets=None):
    return {"player_id": pid, "season": season, "position": pos,
            "snap_share": share, "games": games,
            "total_touches": touches, "total_targets": targets}


def _teamrow(pid, season, team):
    return {"player_id": pid, "season": season, "team": team}


def test_group_lead_counts_split_lead_seasons_walker_shape():
    # The Walker shape: four Seattle seasons at .536 / .521 /
    # .572 / .462 -- the outright engine counts only the .572;
    # the group-lead path adds the other three (he was the
    # group's opportunity lead in all of them: in 2025
    # Charbonnet out-snapped him on pass-pro downs while
    # Walker took the touches) and flags the prior season
    # split-lead. Total with the outright season: 4.
    adv = [
        _adv("w1", 2025, "RB", 0.462, 17, touches=252),
        _adv("w1", 2024, "RB", 0.572, 11, touches=190),
        _adv("w1", 2023, "RB", 0.521, 15, touches=248),
        _adv("w1", 2022, "RB", 0.536, 15, touches=255),
        _adv("c2", 2025, "RB", 0.484, 16, touches=205),
        _adv("c2", 2024, "RB", 0.527, 17, touches=190),
        _adv("c2", 2023, "RB", 0.487, 16, touches=141),
        _adv("p3", 2022, "RB", 0.379, 5, touches=61),
    ]
    teams = ([_teamrow(p, s, "SEA")
              for p in ("w1", "c2", "p3")
              for s in (2022, 2023, 2024, 2025)])
    extra, split = vc._group_lead_seasons(
        adv, teams, {"w1": "RB"}, 2026, {("w1", 2024)})
    assert extra == {"w1": 3}
    assert split == {"w1": True}


def test_group_lead_lost_lead_is_not_a_split_lead_hubbard_shape():
    # The Hubbard shape: in the prior season a teammate beat
    # him for the lead on snaps AND touches (Dowdle .514 / 275
    # vs Hubbard .458 / 164). The season counts by neither
    # path and earns no split-lead flag; his outright 2024
    # workhorse season is the outright engine's, untouched.
    adv = [
        _adv("h1", 2025, "RB", 0.458, 15, touches=164),
        _adv("h1", 2024, "RB", 0.773, 15, touches=290),
        _adv("d2", 2025, "RB", 0.514, 17, touches=275),
        _adv("d2", 2024, "RB", 0.110, 3, touches=20),
    ]
    teams = [_teamrow(p, s, "CAR") for p in ("h1", "d2")
             for s in (2024, 2025)]
    extra, split = vc._group_lead_seasons(
        adv, teams, {"h1": "RB"}, 2026, {("h1", 2024)})
    assert extra == {}
    assert split == {}


def test_group_lead_needs_a_real_season_and_a_contest():
    # A group lead in a 7-game season is not a starter season
    # of record, however clean the lead.
    adv = [_adv("s1", 2025, "RB", 0.50, 7, touches=120),
           _adv("s2", 2025, "RB", 0.30, 16, touches=110)]
    teams = [_teamrow(p, 2025, "BUF") for p in ("s1", "s2")]
    extra, split = vc._group_lead_seasons(
        adv, teams, {"s1": "RB"}, 2026, set())
    assert extra == {}
    # And a 1-game teammate cannot contest the lead away: the
    # QB takeover season (Maye shape: .805 in 13 games, the
    # veteran at .546 in 8, a 1-game cameo at .90) is a
    # group-lead season at the helper level. (In production
    # the outright engine's primary-games arm counts that
    # season first, the group path then skips it as already
    # counted -- exactly one count either way, pinned by the
    # second assertion.)
    adv = [_adv("q1", 2024, "QB", 0.805, 13),
           _adv("q2", 2024, "QB", 0.546, 8),
           _adv("q3", 2024, "QB", 0.90, 1)]
    teams = [_teamrow(p, 2024, "NE") for p in ("q1", "q2", "q3")]
    extra, split = vc._group_lead_seasons(
        adv, teams, {"q1": "QB"}, 2025, set())
    assert extra == {"q1": 1}
    assert split == {"q1": True}
    extra, split = vc._group_lead_seasons(
        adv, teams, {"q1": "QB"}, 2025, {("q1", 2024)})
    assert extra == {}
    assert split == {}
    # A dead-even split is a co-lead: both count (the
    # Javonte / Gordon 2021 shape, .460 apiece).
    adv = [_adv("j1", 2021, "RB", 0.460, 17, touches=246),
           _adv("g2", 2021, "RB", 0.460, 16, touches=231)]
    teams = [_teamrow(p, 2021, "DEN") for p in ("j1", "g2")]
    extra, _split = vc._group_lead_seasons(
        adv, teams, {"j1": "RB", "g2": "RB"}, 2026, set())
    assert extra == {"j1": 1, "g2": 1}


def test_centerpiece_split_lead_prior_reads_relative_to_role():
    # Kaedon ruling (Dec 2026): Walker was in a split, Chuba
    # was not -- a split-lead prior season is judged relative
    # to the role. The pool below puts the target's raw prior
    # percentile at 70 (12 of 40 above him) and his role read
    # at 92.5 (his PPG scaled 55/47 to the starter line passes
    # all but the 3 elites). Same player, same numbers: the
    # flag alone decides whether the corroboration is met.
    pri_vals = ([16.0, 17.0, 18.0]
                + [11.6 + 0.15 * i for i in range(9)]
                + [4.0 + 0.23 * i for i in range(28)])
    pool = [_row(id=f"p{i}", name=f"P{i}", position="RB", age=28.0,
                 value=50.0, value_sf=50.0, value_rank=90, ppg=8.0,
                 ppg_rank=90, ppg_pri_h=v)
            for i, v in enumerate(pri_vals)]
    base = dict(position="RB", age=27.0, value=600.0,
                value_sf=600.0, value_rank=10, ppg=24.0,
                ppg_rank=10, ppg26_h=23.0, roleq_pct=90.0,
                starter_seasons_prior=2, ppg_games=14,
                ppg_pri_h=11.3, snap_pri_h=47.0)
    got = _classify(pool + [_row(pri_split_lead=True, **base)])
    assert got["Target"] == "Centerpiece"
    # Without the split-lead season behind it, the identical
    # print is the Hubbard shape: one spike year on a modest
    # record, and he is a Locked-In Starter instead.
    got = _classify(pool + [_row(**base)])
    assert got["Target"] == "Locked-In Starter"


def test_perf_declining_unmeasured_decay_is_unknown_not_decline():
    # Find 2: a production row (ppg_decay_h present) whose
    # decay could not be measured -- empty healthy sample --
    # reads UNKNOWN. The prototype fallback (no key at all)
    # still fires, and the injury-explained guard covers it.
    brown = {"ppg": 6.0, "ppg26_h": None, "_ppg_pct": 10.0,
             "fam_decay_n": 7}
    assert vc._perf_declining({**brown, "ppg_decay_h": None}) is False
    assert vc._perf_declining(dict(brown)) is True
    assert vc._perf_declining(
        {**brown, "val_inj_explained": True}) is False
    # The measured primary read is untouched either way.
    assert vc._perf_declining({"ppg_decay_h": -20.0}) is True
    assert vc._perf_declining({"ppg_decay_h": -5.0}) is False


def test_fading_star_cannot_stand_on_an_empty_healthy_sample():
    # The A.J. Brown shape as a full row: every Fading Star
    # leg priced in (peak, price slide, family decay 7), but
    # his 4 appearances were all Exit/Return weeks -- zero
    # healthy games, decay unmeasured, the slide flagged
    # injury-explained by the injury layer.
    base = dict(position="WR", age=28.0, value=299.0,
                value_rank=32, ppg=6.0, ppg_rank=90,
                ppg26_h=None, roleq_pct=70.0, off_peak=-55.0,
                chg180=-40.0, chg90=-40.0, fam_decay_n=7,
                starter_seasons_prior=6, ppg_games=4)
    # WR ballast so the target's raw PPG percentile is the
    # bottom-of-pool read his 6.0 PPG earns (alone at his
    # position he would percentile at 100 by default).
    wr_pool = [_row(id=f"w{i}", name=f"W{i}", position="WR",
                    age=28.0, value=10.0, value_sf=10.0,
                    value_rank=90, ppg=15.0 + i * 0.1, ppg_rank=90,
                    ppg26_h=14.0) for i in range(20)]
    got = _classify(_fillers() + wr_pool
                    + [_row(ppg_decay_h=None,
                            val_inj_explained=True, **base)])
    assert got["Target"] not in ("Fading Star", "Fading Asset")
    # The identical row as a prototype row (no ppg_decay_h
    # field at all) keeps the verified fallback read: the
    # percentile path judges the healthy sample it carries,
    # and with none carried the raw read stands -- Fading
    # Star, exactly as the Dec 11 reproduction has it.
    got = _classify(_fillers() + wr_pool + [_row(**base)])
    assert got["Target"] == "Fading Star"
    # With his peak plumbed (peak_bovr: a top-23 overall price
    # at his best, 68 spots above where the heavier ballast
    # now prices him), the peak floor returns the production
    # row to Fading Star -- on the fall from the peak, not on
    # the voided verdict (Kaedon ruling, Dec 2026: a player
    # who held an elite peak and fell this far is a fading
    # label, never Roster Fringe). The decline test itself is
    # untouched: the verdict above still reads unknown.
    got = _classify(_fillers(90) + wr_pool
                    + [_row(ppg_decay_h=None, peak_bovr=23,
                            val_inj_explained=True, **base)])
    assert got["Target"] == "Fading Star"


def test_peak_floor_routes_a_price_only_fall_to_fading_asset():
    # The peak floor's other route: the price fell out of an
    # elite peak (top-23 overall at his best, ~91st now) but
    # the production still reads at a usable level (PPG rank
    # 42, the edge of the WR starter band) -- a Fading Asset,
    # not a Fading Star, and never Roster Fringe. The decline
    # verdict is unmeasured (production row, decay None), so
    # neither classic fading leg can fire; the positional
    # value rank (60) keeps Reliable Depth's legs from
    # reaching him first.
    t = _row(position="WR", age=29.0, value=299.0, value_rank=60,
             ppg=12.0, ppg_rank=42, ppg26_h=None, roleq_pct=70.0,
             off_peak=-55.0, chg180=-40.0, chg90=-40.0,
             fam_decay_n=7, starter_seasons_prior=6, ppg_games=4,
             ppg_decay_h=None, val_inj_explained=True, peak_bovr=23)
    got = _classify(_fillers(90) + [t])
    assert got["Target"] == "Fading Asset"


def test_peak_floor_spares_a_recovered_top_producer():
    # The guard the other way: the same elite peak and the
    # same price fall, but his CURRENT production is back
    # inside the top-producer band (PPG rank 15 at WR).
    # Reliable Depth's production override reaches him
    # (top-55 PPG over 8 games) before the floor is ever
    # consulted -- a tier earned on current evidence stands,
    # and the floor only relabels the fall-through.
    t = _row(position="WR", age=29.0, value=299.0, value_rank=60,
             ppg=16.0, ppg_rank=15, ppg26_h=None, roleq_pct=70.0,
             off_peak=-55.0, chg180=-40.0, chg90=-40.0,
             fam_decay_n=7, starter_seasons_prior=6, ppg_games=8,
             ppg_decay_h=None, val_inj_explained=True, peak_bovr=23)
    got = _classify(_fillers(90) + [t])
    assert got["Target"] == "Reliable Depth"


def test_peak_floor_needs_a_peak():
    # A player who never held an elite peak takes the plain
    # fall-through: the same collapsed line as the Brown
    # shape with a peak outside the elite band (90th at his
    # best) is Roster Fringe -- Fringe is for players who
    # never were anything, and he never was.
    t = _row(position="WR", age=29.0, value=299.0, value_rank=32,
             ppg=6.0, ppg_rank=90, ppg26_h=None, roleq_pct=70.0,
             off_peak=-55.0, chg180=-40.0, chg90=-40.0,
             fam_decay_n=7, starter_seasons_prior=6, ppg_games=4,
             ppg_decay_h=None, val_inj_explained=True, peak_bovr=90)
    got = _classify(_fillers(90) + [t])
    assert got["Target"] == "Roster Fringe"


def test_reliable_depth_history_only_track_needs_current_value():
    # Kaedon ruling (Dec 2026): history cannot promote a
    # player with no current value. The Garoppolo shape: 3
    # counted starter seasons, zero current games, no
    # measured production, priced 251st overall by the
    # ballast -- the prior-starter track leg alone cannot
    # lift him into Reliable Depth.
    base = dict(position="QB", age=34.0, value=40.0, value_sf=40.0,
                value_rank=45, ppg=None, ppg_rank=None,
                roleq_pct=55.0, starter_seasons_prior=3,
                ppg_games=0)
    got = _classify(_fillers(250) + [_row(**base)])
    assert got["Target"] == "Roster Fringe"
    # The identical history priced like an asset (151st
    # overall) keeps the promotion: the floor severs
    # history-only promotions past the rosterable-value
    # cliff, not the track leg itself.
    got = _classify(_fillers(150) + [_row(**base)])
    assert got["Target"] == "Reliable Depth"
    # The Rush shape: a single prior season, 2 token games,
    # no measured production, priced past the cliff.
    rush = dict(base, age=33.0, value=74.0, value_sf=74.0,
                value_rank=48, starter_seasons_prior=1, ppg_games=2)
    got = _classify(_fillers(250) + [_row(**rush)])
    assert got["Target"] == "Roster Fringe"
    # The Pickett shape survives: his track is also history
    # (3 games, a sub-150 price), but he is priced inside the
    # cliff and carries a measured current PPG rank -- a
    # backup with a pulse, which is what the track leg is
    # for.
    pickett = dict(position="QB", age=28.0, value=106.0,
                   value_sf=106.0, value_rank=40, ppg=9.0,
                   ppg_rank=53, roleq_pct=50.0,
                   starter_seasons_prior=2, ppg_games=3)
    got = _classify(_fillers(170) + [_row(**pickett)])
    assert got["Target"] == "Reliable Depth"


# --------------------------------------- Dec 2026 calibration round
# Synthetic pins for the legs Kaedon's label round fitted:
# every threshold below was set by his confirm/deny answers on
# the live pool (the scorecard is re-run against production
# data before each snapshot; these pins hold the shapes).

def test_blue_chip_prior_season_ceiling_arm():
    # The Nabers shape: a prior season's healthy-sample rank
    # inside the top 6 (on a measured 3-game prior sample) is a
    # demonstrated ceiling, and with insulation at the tier's
    # elite end it satisfies Blue Chip's production leg even
    # though the current raw rank (20) does not.
    # 19 fillers put his best-of rank at 20, inside the
    # quarterback price line (see _BC_QB_BOVR_CAP): the arm is
    # the leg under test, not the price.
    fillers = [_row(id=f"f{i}", name=f"F{i}", position="RB",
                    age=30.0, value=200.0 + i, value_sf=200.0 + i,
                    value_rank=90, ppg=5.0, ppg_rank=90)
               for i in range(19)]
    base = dict(position="QB", age=27.0, value=100.0,
                value_sf=100.0, value_rank=5, ppg=24.0, ppg_rank=20,
                ppg_pri_h=22.0, roleq_pct=90.0,
                starter_seasons_prior=3)
    got = _classify(fillers + [_row(games_pri_h=3, **base)])
    assert got["Target"] == "Blue Chip"
    # The same print on a 2-game prior sample is not a
    # demonstrated ceiling: an unmeasured-at-the-floor sample
    # cannot carry the arm.
    got = _classify(fillers + [_row(games_pri_h=2, **base)])
    assert got["Target"] != "Blue Chip"
    # The London / Lawrence / Cook shape: the same prior top-6
    # with insulation merely at the standard bar (here ~70,
    # under the arm's 88) is a Centerpiece profile, not a Blue
    # Chip -- the arm is narrower than the standard leg.
    low_ins = dict(base, ppg=10.0, roleq_pct=40.0)
    got = _classify(fillers + [_row(games_pri_h=17, **low_ins)])
    assert got["Target"] != "Blue Chip"


def test_centerpiece_reference_arm_reads_a_wrecked_season():
    # The Daniels shape: 2 missed + 2 mid-game exits, only 7
    # healthy games, the prior season's healthy level inside
    # the band at a top-quartile percentile. The current reads
    # (raw 17, healthy 21) judge a compromised year; the floor
    # reads the prior season instead.
    pri_qbs = [_row(id=f"p{i}", name=f"P{i}", position="QB",
                    age=28.0, value=10.0, value_sf=10.0,
                    value_rank=90, ppg=12.0, ppg_rank=90,
                    ppg26_h=16.0, ppg_pri_h=12.0)
               for i in range(20)]
    base = dict(position="QB", age=26.0, value=100.0,
                value_sf=100.0, value_rank=11, ppg=18.0,
                ppg_rank=17, ppg26_h=15.0, ppg_pri_h=22.0,
                roleq_pct=90.0, starter_seasons_prior=2,
                ppg_games=11, games_h=7)
    wrecked = _row(inj_detail={"2026": {"missed": [3, 4],
                                        "exit": [2, 13]}}, **base)
    got = _classify(_fillers(30) + pri_qbs + [wrecked])
    assert got["Target"] == "Centerpiece"
    # The Collins shape: he played his season (2 disrupted
    # weeks, 9 healthy games) and landed a spot short -- the
    # current read binds, the arm does not fire.
    played = _row(inj_detail={"2026": {"missed": [3, 4]}},
                  **dict(base, games_h=9))
    got = _classify(_fillers(30) + pri_qbs + [played])
    assert got["Target"] != "Centerpiece"


def test_centerpiece_reference_arm_needs_a_cornerstone_prior():
    # The Hall shape: the current season IS wrecked (3 missed,
    # 6 healthy games) but the prior season's healthy level
    # was not cornerstone-grade (rank 23 against the RB band
    # of 18, at a top-quartile percentile) -- there is no
    # reference level to read, and he stays a Locked-In
    # Starter on his current print.
    above = [_row(id=f"a{i}", name=f"A{i}", position="RB",
                  age=28.0, value=10.0, value_sf=10.0,
                  value_rank=90, ppg=5.0, ppg_rank=90,
                  ppg_pri_h=20.0) for i in range(22)]
    below = [_row(id=f"b{i}", name=f"B{i}", position="RB",
                  age=28.0, value=10.0, value_sf=10.0,
                  value_rank=90, ppg=5.0, ppg_rank=90,
                  ppg_pri_h=8.0) for i in range(77)]
    base = dict(position="RB", age=25.5, value=750.0,
                value_sf=750.0, value_rank=11, ppg=11.5,
                ppg_rank=24, ppg_pri_h=15.0, roleq_pct=90.0,
                starter_seasons_prior=3, ppg_games=8, games_h=6)
    hurt = _row(inj_detail={"2026": {"missed": [1, 2, 3]}}, **base)
    got = _classify(above + below + [hurt])
    assert got["Target"] == "Locked-In Starter"


def test_centerpiece_veto_spares_an_injury_dominated_season():
    # The Lamar shape: the prior season's percentile is itself
    # an injury read (57.9, under the corroboration bar), but
    # the current season is injury-dominated (9 missed to 5
    # played), so there is no spike print for the veto to
    # judge -- the healthy level inside the band carries the
    # floor.
    # The healthy rank sits at 9: inside Centerpiece's band,
    # outside Blue Chip's top-6 healthy leg -- Lamar's live
    # shape (healthy 13), not a stronger one.
    pri_qbs = [_row(id=f"p{i}", name=f"P{i}", position="QB",
                    age=28.0, value=10.0, value_sf=10.0,
                    value_rank=90, ppg=12.0, ppg_rank=90,
                    ppg26_h=24.0 if i < 8 else 14.0,
                    ppg_pri_h=20.0 if i < 8 else 10.0)
               for i in range(20)]
    base = dict(position="QB", age=30.0, value=750.0,
                value_sf=750.0, value_rank=8, ppg=20.0,
                ppg_rank=19, ppg26_h=22.0, ppg_pri_h=15.0,
                roleq_pct=90.0, starter_seasons_prior=7)
    hurt = _row(ppg_games=5,
                inj_detail={"2026": {"missed": list(range(1, 10))}},
                **base)
    got = _classify(pri_qbs + [hurt])
    assert got["Target"] == "Centerpiece"
    # The same veteran who PLAYED through the year: the veto
    # stands, a sub-bar prior season cannot corroborate the
    # print, and the floor fails.
    played = _row(ppg_games=12,
                  inj_detail={"2026": {"missed": [1, 2]}},
                  **dict(base, ppg_rank=8))
    got = _classify(pri_qbs + [played])
    assert got["Target"] != "Centerpiece"


def test_fading_star_usage_decay_is_a_decay_family():
    # The Rice shape: every trend family silent (fam 0) and a
    # severe per-game collapse, but the role itself fell --
    # healthy snap share down 11.4 points on the prior season.
    # Usage decay completes the corroboration.
    wrs = ([_row(id=f"h{i}", name=f"H{i}", position="WR", age=28.0,
                 value=10.0, value_sf=10.0, value_rank=90, ppg=20.0,
                 ppg_rank=90) for i in range(4)]
           + [_row(id=f"l{i}", name=f"L{i}", position="WR",
                   age=28.0, value=10.0, value_sf=10.0,
                   value_rank=90, ppg=5.0, ppg_rank=90)
              for i in range(16)])
    base = dict(position="WR", age=26.6, value=292.0,
                value_sf=292.0, value_rank=28, ppg=12.0,
                ppg_rank=41, roleq_pct=60.0,
                starter_seasons_prior=3, off_peak=-52.7,
                chg180=-41.9, fam_decay_n=0, ppg_decay_h=-40.0,
                games_h=8, games_pri_h=8, ppg_games=11)
    got = _classify(wrs + [_row(snap_h=67.35, snap_pri_h=78.77,
                                **base)])
    assert got["Target"] == "Fading Star"
    # A single-digit snap fall is not the family: with no
    # other corroboration the label does not fire.
    got = _classify(wrs + [_row(snap_h=70.0, snap_pri_h=78.77,
                                **base)])
    assert got["Target"] != "Fading Star"


def test_locked_in_starter_deep_arm_needs_insulation_72():
    # The Warren shape (after his starter-season count was
    # fixed): value rank 27, insulation ~70.7, a group lead's
    # production. The deep arm's bar is 72 now -- he is
    # Reliable Depth. The same shape with a real track record
    # (3 counted seasons, insulation ~74) still locks in.
    high = [_row(id=f"h{i}", name=f"H{i}", position="RB",
                 age=30.0, value=1000.0 + i, value_sf=1000.0 + i,
                 value_rank=90, ppg=20.0, ppg_rank=90)
            for i in range(50)]
    low = [_row(id=f"l{i}", name=f"L{i}", position="RB",
                age=30.0, value=10.0, value_sf=10.0,
                value_rank=90, ppg=5.0, ppg_rank=90)
           for i in range(99)]
    base = dict(position="RB", age=28.1, value=270.0,
                value_sf=270.0, value_rank=27, ppg=12.0,
                ppg_rank=18, roleq_pct=95.0, ppg_decay_h=2.9,
                games_h=13, games_pri_h=13, ppg_games=13)
    got = _classify(high + low + [_row(starter_seasons_prior=1,
                                       **base)])
    assert got["Target"] == "Reliable Depth"
    got = _classify(high + low + [_row(starter_seasons_prior=3,
                                       **base)])
    assert got["Target"] == "Locked-In Starter"


def test_buried_players_are_not_depth_and_not_peak_floor():
    # The Kyler shape: a healthy QB3 (two slots past the QB1
    # line), a former elite peak (46th overall), a collapsed
    # price (150th). He is not Reliable Depth (he is not
    # depth) and the peak floor does not relabel him a fading
    # star (his own team replaced him twice over) -- Roster
    # Fringe.
    base = dict(position="QB", age=29.3, value=53.0,
                value_sf=53.0, value_rank=39, ppg=12.0,
                ppg_rank=31, roleq_pct=90.0,
                starter_seasons_prior=7, ppg_games=6,
                peak_bovr=46)
    got = _classify(_fillers(149) + [_row(depth_order=3, **base)])
    assert got["Target"] == "Roster Fringe"
    # The direct backup (one slot past the line) is still
    # depth: the Pickett shape keeps Reliable Depth.
    got = _classify(_fillers(149) + [_row(depth_order=2, **base)])
    assert got["Target"] == "Reliable Depth"
    # A designation explains the chart spot: not buried.
    got = _classify(_fillers(149) + [_row(depth_order=3,
                                          depth_inj="Out", **base)])
    assert got["Target"] == "Reliable Depth"


def test_on_the_rise_dead_zone_arm_needs_a_real_price():
    # The Darnell Washington shape: +96% in 90 days, a
    # producing rank, but priced at ~51 (323rd overall) with
    # insulation under the main arm's bar. A percentage off a
    # tiny base is not a rise. (He lands in Reliable Depth on
    # his production -- see the calibration report: Kaedon
    # called the shape Fringe, but his own Reliable Depth legs
    # admit producers at this price, the Kmet shape; the Rise
    # floor is the part of the ruling the classifier can state
    # generally.)
    base = dict(position="TE", age=25.3, value=51.3,
                value_sf=51.3, value_rank=43, ppg=9.0,
                ppg_rank=34, roleq_pct=40.0,
                starter_seasons_prior=1, chg90=95.8,
                val_90d_ago=26.0, ppg_games=13)
    got = _classify(_fillers(120) + [_row(**base)])
    assert got["Target"] != "On the Rise"
    # The Douglas shape: the same arm at a real price (173)
    # still rises.
    got = _classify(_fillers(120) + [_row(
        position="WR", age=23.2, value=173.0, value_sf=173.0,
        value_rank=45, ppg=10.0, ppg_rank=39, roleq_pct=80.0,
        starter_seasons_prior=0, chg90=134.8, val_90d_ago=30.0,
        ppg_games=10)])
    assert got["Target"] == "On the Rise"


def test_next_man_up_needs_substance():
    # The Ewers shape: flagged #2 behind an elite QB, but a
    # value of 20 and no measured production -- a name on a
    # depth chart, not a handcuff. He is not Next Man Up, and
    # the Stash price arm does not claim him either (Kaedon's
    # bottom-of-board rule is value-based).
    qb1 = _row(id="q1", name="QB One", position="QB", team="JAX",
               age=27.0, value=500.0, value_sf=500.0, value_rank=5,
               ppg=22.0, ppg_rank=8, ppg_pri_h=20.0)
    base = dict(position="QB", team="JAX", age=23.7,
                value_sf=20.0, value_rank=61, ppg=None,
                ppg_rank=None, ppg_pri_h=8.0, roleq_pct=40.0,
                starter_seasons_prior=0, ppg_games=2)
    got = _classify([qb1, _row(value=20.0, **base)])
    assert got["Target"] == "Roster Fringe"
    # The same flag at a real (if shallow) price is the
    # handcuff the label names.
    got = _classify([qb1, _row(value=48.0, **base)])
    assert got["Target"] == "Next Man Up"


def test_next_wave_age_line_is_25():
    # The Skattebo shape: 24.8 years old, a committee lead's
    # role flash, a starter's price shape. The old 24.5 line
    # stranded him in a depth tier.
    base = dict(position="RB", age=24.8, value=290.0,
                value_sf=290.0, value_rank=23, ppg=10.6,
                ppg_rank=30, roleq_pct=63.3,
                starter_seasons_prior=1, ppg_games=11)
    got = _classify(_fillers(40) + [_row(**base)])
    assert got["Target"] == "Next Wave"
    # Past 25 the same shape is not the wave.
    got = _classify(_fillers(40) + [_row(**dict(base, age=25.1))])
    assert got["Target"] != "Next Wave"


def test_stash_needs_a_real_claim():
    # The Thornton shape: young, but no claim -- priced past
    # the rank line, no real value, no premium capital, no
    # top-half season on record (his insulation is the age
    # curve alone). Roster Fringe.
    wrs = [_row(id=f"w{i}", name=f"W{i}", position="WR",
                age=28.0, value=10.0, value_sf=10.0,
                value_rank=90, ppg=12.0, ppg_rank=90)
           for i in range(20)]
    base = dict(position="WR", age=23.7, value=60.0,
                value_sf=60.0, value_rank=90, ppg=6.0,
                ppg_rank=90, roleq_pct=30.0,
                starter_seasons_prior=0, draft_pick=90)
    got = _classify(_fillers(100) + wrs + [_row(**base)])
    assert got["Target"] == "Roster Fringe"
    # The Hunter shape: the #2 pick in his draft with a
    # top-half prior season is a claim, at any current price
    # rank.
    got = _classify(_fillers(100) + wrs + [_row(
        **dict(base, draft_pick=2, ppg_pri_h=18.0))])
    assert got["Target"] == "Stash"
    # The Tez Johnson shape: no capital and a thin price, but
    # a top-half current season on record (11th of 21 in the
    # pool's PPG) is a claim of its own.
    pool = ([_row(id=f"h{i}", name=f"H{i}", position="WR",
                  age=28.0, value=10.0, value_sf=10.0,
                  value_rank=90, ppg=15.0, ppg_rank=90)
             for i in range(10)]
            + [_row(id=f"l{i}", name=f"L{i}", position="WR",
                    age=28.0, value=10.0, value_sf=10.0,
                    value_rank=90, ppg=5.0, ppg_rank=90)
               for i in range(10)])
    got = _classify(pool + [_row(**dict(base, value=25.0,
                                        value_sf=25.0,
                                        value_rank=120, ppg=12.0,
                                        draft_pick=235))])
    assert got["Target"] == "Stash"


def test_fading_asset_veteran_fall_path():
    # The McLaurin shape: 31 years old, a former top-75
    # overall asset (peak 65), down 87 ranks from the peak,
    # the price in steep freefall -- but the decline verdict
    # reads silent (his per-game level in 4 healthy games
    # held, +5.6). A completed fall at his age is a fading
    # asset even without the verdict.
    wrs = ([_row(id=f"h{i}", name=f"H{i}", position="WR",
                 age=28.0, value=10.0, value_sf=10.0,
                 value_rank=90, ppg=15.0, ppg_rank=90)
            for i in range(10)]
           + [_row(id=f"l{i}", name=f"L{i}", position="WR",
                   age=28.0, value=10.0, value_sf=10.0,
                   value_rank=90, ppg=5.0, ppg_rank=90)
              for i in range(10)])
    base = dict(position="WR", age=31.2, value=123.0,
                value_sf=123.0, value_rank=64, ppg=10.0,
                ppg_rank=51, roleq_pct=40.0,
                starter_seasons_prior=7, chg90=-56.9,
                chg180=-46.8, off_peak=-62.0, fam_decay_n=4,
                ppg_decay_h=5.6, games_h=4, games_pri_h=4,
                ppg_games=5, peak_bovr=65)
    got = _classify(_fillers(151) + wrs + [_row(**base)])
    assert got["Target"] == "Fading Asset"
    # A 28-year-old with the same fall keeps the verdict's
    # protection: his window is not closed, and a silent
    # verdict means no fade label.
    got = _classify(_fillers(151) + wrs + [_row(**dict(base,
                                                       age=28.0))])
    assert got["Target"] != "Fading Asset"
    # And the path needs the peak: a never-was at 31 with a
    # steep dip is Fringe, not a fading asset.
    got = _classify(_fillers(151) + wrs + [_row(**dict(base,
                                                       peak_bovr=90))])
    assert got["Target"] != "Fading Asset"
