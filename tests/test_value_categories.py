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
C.J. Stroud and Jordan Love are Centerpiece.

Pick rules under test: a pick's category comes from the expected
rookie at the slot; when the expected player is in the classified
pool the pick inherits HIS category (the Jeremiah Smith tie), and
until then the slot mapping is the fallback (2027 early 1st = the
Blue Chip Smith placeholder).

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
    # - Centerpiece's production floor for proven players (1+
    #   prior starter seasons): the price bands and youth leg
    #   now require a near-the-top production print in the
    #   current raw rank, the current healthy rank, or the
    #   prior season's level. NO fixture mover: every proven
    #   Centerpiece member passes on at least one read (the
    #   closest is Garrett Wilson, raw rank 23 against the WR
    #   band of 24; Loveland passes on his healthy rank 12
    #   against the TE band of 12). The floor's bite is pinned
    #   synthetically; its production effect lands on priced-on-
    #   reputation veterans the fixture's verified set does not
    #   contain.
    assert counts == {
        "Blue Chip": 13, "Centerpiece": 33, "On the Rise": 13,
        "Next Wave": 9, "Locked-In Starter": 12, "Final Window": 9,
        "Fading Star": 7, "Fading Asset": 31, "Reliable Depth": 47,
        "Next Man Up": 16, "Stash": 28, "Roster Fringe": 46,
    }
    assert set(counts) == set(vc.CATEGORY_ORDER)


def test_best_of_rank_lands_the_superflex_qbs(classified):
    got = {p["name"]: p["category"] for p in classified}
    # Priced as top assets by their SF rank under best-of (their 1QB
    # ranks alone would leave them a tier lower under a 50/50 blend).
    assert got["Caleb Williams"] == "Blue Chip"
    assert got["Brock Purdy"] == "Blue Chip"
    assert got["C.J. Stroud"] == "Centerpiece"
    assert got["Jordan Love"] == "Centerpiece"


def test_reproduces_pick_categories_for_all_42_picks(classified):
    by_name = {p["name"]: p["category"] for p in classified}
    picks = vc.compute_pick_categories(_load("picks_fixture.json"), by_name)
    expected = _load("expected_pick_categories.json")
    got = {p["name"]: p["category"] for p in picks}
    assert len(picks) == 42
    assert got == expected


def test_pick_inherits_expected_players_category_once_he_is_classified():
    picks = [{"id": "2027_1_early", "name": "2027 1st (Early)",
              "value": 320.8, "sf_value": 320.8}]
    # Smith not in the data yet: the Blue Chip placeholder holds.
    out = vc.compute_pick_categories(picks, {})
    assert out[0]["category"] == "Blue Chip"
    # Once Smith carries his own category, the pick ties to it.
    out = vc.compute_pick_categories(picks, {"Jeremiah Smith": "Centerpiece"})
    assert out[0]["category"] == "Centerpiece"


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
             ppg=14.4, ppg_rank=19, chg90=12.0,
             starter_seasons_prior=0)
    got = _classify(_fillers(10) + [t])
    assert got["Target"] == "Centerpiece"
    # The same player with a prior starter season is, as before,
    # Centerpiece through the same bands.
    t = _row(position="WR", age=22.8, value=482.0, value_rank=13,
             ppg=14.4, ppg_rank=19, chg90=12.0,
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
    # a track record (1+ prior starter seasons) enters
    # Centerpiece's price bands only with a near-the-top
    # production print in SOME read -- current PPG rank inside
    # the starter-pool band (WR 24), the healthy-sample rank
    # inside it, or a prior season already at a top level
    # (_pri_pct at the 75 line). The Tate geometry below sits
    # in the tight price band in every variant; only the
    # production reads change.
    base = dict(position="WR", age=23.0, value=482.0, value_rank=13,
                ppg=12.0, chg90=12.0, starter_seasons_prior=3,
                roleq_pct=90.0)
    # Current rank inside the band: Centerpiece.
    got = _classify(_fillers(10) + [_row(ppg_rank=19, **base)])
    assert got["Target"] == "Centerpiece"
    # Current rank 40, no healthy read, no prior data: the
    # floor fails and he falls through to what his profile
    # earns -- a rising, producing player reads On the Rise.
    got = _classify(_fillers(10) + [_row(ppg_rank=40, **base)])
    assert got["Target"] == "On the Rise"
    # A prior season already at the top of the position (his
    # 19.0 prior healthy PPG leads the ballast) is the
    # consistency the label claims: Centerpiece on the prior
    # read, current dip notwithstanding.
    pri = [_row(id=f"p{i}", name=f"P{i}", age=28.0, value=10.0,
                value_sf=10.0, value_rank=90, ppg=20.0, ppg_rank=90,
                ppg_pri_h=v)
           for i, v in enumerate([10.0, 11.0, 12.0, 13.0])]
    got = _classify(_fillers(10) + pri
                    + [_row(ppg_rank=40, ppg_pri_h=19.0, **base)])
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
                 ppg=21.0, ppg_rank=20, chg90=30.0, roleq_pct=60.0,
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
