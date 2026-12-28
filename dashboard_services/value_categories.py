"""Player value categories (dynasty asset classification).

A MONTHLY SNAPSHOT classification of dynasty assets: values keep
updating daily, but a player's category is frozen between snapshots
and only moves when the monthly snapshot regenerates (Kaedon ruling,
2026-12-16). Since the Dec 2026 unification this snapshot is THE
primary classification every display surface shows: the By Category
view, the player modal's Category section and the rankings payloads
all read it through get_value_categories(); the daily descriptive
value profiles (dashboard_services.value_profiles) remain only as an
internal input (team labels) and as the trait source. One category
per player for BOTH 1QB and
Superflex: the classification gates on a best-of cross-positional
overall value rank (the better of the player's 1QB and SF overall
ranks: the classification is not format-dependent, and a player who
is super valuable in Superflex is still a valuable asset in 1QB), so
format changes values and order, never the category. This
supersedes the per-format pooling of PR #3592 for the primary
category.

The twelve categories, in display order (descending category value,
per the Dec 2026 audit's median-value ranking): Blue Chip,
Centerpiece, Locked-In Starter, Next Wave, On the Rise, Final Window,
Fading Star, Reliable Depth, Fading Asset, Stash, Next Man Up,
Roster Fringe.

The classifier is a faithful port of the validated prototype
(~/workspace/value-profiles-v1, formula_v7 -> insulation_v9): a
3-year outlook on how secure / insulated an asset's value is, from
insulation (age curve, PPG percentile, role quality, value stability,
tenure), best-of value rank, age gates/caps, a production leg for
Blue Chip, realized-vs-open ceiling for Blue Chip vs Centerpiece,
multi-year decline legs for the Fading labels (injury-blocked: a
decline measured across 3+ missed games THIS season never counts;
the missed-games input is the clean per-season injury detail, never
a cumulative multi-season count), and a handcuff leg for Next Man Up.

Production inputs reuse the value-profiles plumbing
(build_production_inputs + run_pool), restricted to the TOP 500
players by dynasty value (Kaedon ruling, 2026-12-16): every
percentile and rank leg, in run_pool's composites and in this
classifier, is computed over that 500-player pool, the population
the gates read as their universe. The Dec 2026 audit added a VALUE
FLOOR on top of the slice (POOL_MIN_VALUE): a player enters the
classified pool only if his calibrated value -- the number the site
serves -- reaches the floor in at least one format. The first
post-top-500 live snapshot classified 495 players of whom 234
carried a displayed value of 0, admitted on raw epsilon values
(0.03 passes a > 0 test while the calibrated value rounds to 0);
the floor is applied to the pool BEFORE run_pool so every rank
and percentile is computed over the floored pool only. Each row's SF value is attached
for the best-of rank; the healthy-sample PPG is the run's
ppg_cur_h, the same documented substitution the profiles module
makes for payload PPG. starter_seasons_prior is replaced with a
career count over every stored advanced-metrics season (see
_career_starter_seasons): build_production_inputs' trend adapter
loads only the prior/current seasons, capping the run count at 1
and starving every tenure gate, while the prototype read the trend
endpoint, which serves all stored seasons.

Draft picks are classified by the value band their price earns
against the same run's classified players (compute_pick_categories):
a pick takes the highest rung whose floor its best-of price clears,
the floors read off the player pool, so a pick sits with the players
it is actually priced among. No pick inherits a category from a
named player -- an early 1st is a slot range, never one certain
player (Kaedon ruling, 2026-12-20) -- and no slot map remains. The
one place a pick's id still speaks is the round-1 floor (Kaedon
ruling, 2026-12-21): a first-round pick never bands below Next
Wave, whatever its price; there is no matching ceiling, so a 2nd
or 3rd bands as high as its price earns.

Storage: player_value_categories table, one row per asset (players
and picks), fully replaced by each snapshot run and stamped with the
snapshot date. The read path fails closed: no snapshot (or any read
error) returns {}, and the Rankings page hides the By Category view
entirely rather than painting an empty or stale classification.
Rebuild entry point: data_building.build_value_categories
.run_value_categories (monthly cron service value-category-snapshot,
NOT the daily job).
"""
from __future__ import annotations

import logging
from datetime import date

logger = logging.getLogger(__name__)

POSITIONS = ("QB", "RB", "WR", "TE")

CATEGORY_ORDER = (
    "Blue Chip", "Centerpiece", "Locked-In Starter", "Next Wave",
    "On the Rise", "Final Window", "Fading Star", "Reliable Depth",
    "Fading Asset", "Stash", "Next Man Up", "Roster Fringe",
)

_AGE_CAP = {"RB": 29, "WR": 31, "TE": 32, "QB": 36}
_FW_AGE = {"RB": 28.5, "WR": 30, "TE": 31, "QB": 34}
_CP_AGE = {"RB": 27.5, "WR": 29.5, "TE": 30.5, "QB": 32}
_AGE_CURVES = {"RB": (22, 26, 30), "WR": (22, 28, 32),
               "TE": (23, 29, 34), "QB": (23, 32, 38)}
# Next Man Up: the #2's minimum positional value rank, by position
# (TE is a thin pool, so its band is shallower: a TE20 sitting behind
# the TE1 is the same one-injury-away profile as an RB40 handcuff).
_NMU_MIN_VR = {"RB": 35, "WR": 35, "TE": 15, "QB": 20}
# The substance floor (Kaedon calibration, Dec 2026): below
# this value a player is not an asset in any tier that asserts
# a present claim -- Next Man Up's one-injury-away profile and
# Stash's price arm both assert one, and both used to read a
# bare value > 0 (or a positional rank alone), which admitted
# the pool's epsilon tail on a flag or a rank (the Ewers
# shape: the #2 behind an elite QB on a value of 20, no
# measured production at all -- a name on a depth chart, not
# a handcuff). Kaedon's rule for the bottom of the board is
# value-based: no value, no claim. The floor sits in the
# empty stretch between that shape (20) and the shallowest
# real member of either gate (48).
_SUBSTANCE_VALUE_FLOOR = 40.0
# Fading Asset: the positional value-rank ceiling, scaled to how
# deep each position's valued pool runs. A flat 40 was nearly free
# at QB/TE (~40 deep) but a wall at RB/WR (75-100+ deep), because a
# declining RB/WR's rank falls past 40 together with his value --
# the label structurally caught only QBs and TEs.
_FA_VR_CAP = {"QB": 40, "TE": 50, "RB": 65, "WR": 80}
# On the Rise reads chg90 as a signal only when the value 90 days
# ago was a real price; a % move off a near-zero base is noise.
_CHG90_MIN_BASE = 25.0
# The dead-zone arm's price floor (Kaedon calibration, Dec
# 2026): the arm exists for a producing riser priced outside
# the main arm's value band, but a percentage climb is not a
# rise at any base -- a player priced in the pool's tail
# (the Darnell Washington shape: +96% in 90 days off a ~26
# base, still 323rd overall, insulation under the main arm's
# bar) has a noisy print, not momentum. The arm now requires
# a real current price as well as a real base; the arm's
# other live members sit at 130-175, the excluded shape at
# ~51, and the floor sits in the empty stretch between.
_RISE_DZ_MIN_VALUE = 100.0
# Fading Asset's steep-decline path (Kaedon ruling, Dec 2026): a
# price in freefall (chg90 at or beyond this) is itself decline
# evidence, so the insulation ceiling relaxes on that path --
# insulation is a blend whose age and stability legs can hold a
# genuinely fading player above the standard bar while his price
# falls out from under him. The first calibration relaxed the
# ceiling by 2 (58 -> 60), fitted to the fixture's Harrison Jr.
# print (insulation 59.2, chg90 -48): on the live snapshot his
# insulation reads 67.2, and a still-expensive decliner's blend
# can sit anywhere under the Fading Star ceiling, so a +2 window
# was a ceiling the shape it exists for could never reach. The
# steep ceiling now aligns with Fading Star's (ins < 72): the
# steepness is the signal, and the performance-decline test --
# never missed games, never price alone -- remains the guard
# (Lamar Jackson's price sits in the window but his per-game
# production holds, so the decline test keeps him out).
# Simulated over the verified fixture before adoption: the
# widened window (insulation 58-72, chg90 <= -40, every other
# Fading Asset leg unchanged) contains exactly three names --
# Hurts (Fading Star claims him first), Harrison Jr. (already
# caught) and Hampton (insulation 66.1, chg90 -40.6) -- and
# Hampton is spared by the steep path's producer read in
# _assign_category, not by the ceiling: a top-55 PPG rank is
# current production, and a producing player's price dip is a
# market / injury discount, not a fade (Kaedon: trust the
# flashes).
_FA_STEEP_CHG90 = -40.0
_FA_STEEP_INS_CAP = 72.0
# Fading Asset's veteran-fall peak line (see the FA gate in
# _assign_category): wider than the peak floor's elite line
# (50) -- the floor rescues former core assets from Fringe,
# while this path only has to separate a former top-75 asset's
# completed fall from an ordinary price dip.
_FA_VETERAN_PEAK_BOVR = 75
# On the Rise's prior-level bar (Kaedon ruling, Dec 2026): a
# riser whose PRIOR season already produced at this percentile
# of his position (healthy-sample PPG, within position) is not
# breaking out -- he is proven -- and reads on Centerpiece's
# production path instead. The prior LEVEL is the read, never
# the season count: prior seasons at a low level are exactly
# what On the Rise means (the Young / Mayer shape: three prior
# starter seasons each, all at a low per-game level).
_RISE_PRIOR_PCT = 75.0
# Centerpiece's production floor for proven players (Kaedon,
# Dec 2026): the top-producer PPG line at each position (the
# 12-team QB1 / TE1 line, top-18 at RB / WR). A build-around
# is a top producer, not a back-end starter: the RB / WR line
# was the RB1/RB2 and WR1/WR2 boundary (24) until the Dec 2026
# tightening, which moved it to 18 -- a low-end RB2 / WR2
# season is starter production, not cornerstone production.
# A Centerpiece is a cornerstone you build a roster around: a
# proven player who produces near the top of his position
# RIGHT NOW, or a premium-capital prospect the market already
# prices like one (the pedigree leg). A proven player's price
# alone never makes him a Centerpiece, and a past season alone
# no longer carries him: a player with 2+ prior starter
# seasons must show CURRENT production inside this band --
# the current PPG rank, or the healthy-sample PPG rank on an
# injury-shortened sample (missed >= 3, the condition every
# healthy substitution in this classifier carries) -- for the
# price / insulation bands or the youth leg to make him a
# Centerpiece. And a current print alone is not enough for an
# older veteran either (the sustained-print corroboration,
# same ruling): past his position's young-breakout age line
# (_CP_SUSTAIN_AGE), a 2+-season player whose prior season was
# NOT top-quartile has one spike year, not a track record --
# his current print satisfies the floor only alongside a
# top-quartile prior season (the _RISE_PRIOR_PCT bar) or while
# he is still young enough for the year to read as a breakout.
# One exception, same principle: when injury ate
# the current season (missed >= 3 and at least as many games
# missed as played), a top-quartile prior season IS the
# production read, at any prior-season count -- the classifier
# does not judge injury samples at face value anywhere else,
# and a proven producer's level is the season he actually
# played. A player with exactly 1 prior season keeps the wider
# read beside these (sophomore protection): any of current
# rank, healthy rank, or the prior season's PPG level at the
# _RISE_PRIOR_PCT line.
# First-season players are exempt: the pedigree leg (and the
# bands, for a rookie whose price IS the credential) still
# read value and capital alone, per the pedigree ruling.
_CP_PR_CAP = {"QB": 12, "RB": 18, "WR": 18, "TE": 12}
# The young-breakout age lines for the sustained-print
# corroboration (see the floor comment above): at or past
# these ages a veteran's current-season print needs a
# top-quartile prior season behind it; below them the same
# print can still be a young player breaking out.
_CP_SUSTAIN_AGE = {"QB": 29, "RB": 25, "WR": 26, "TE": 27}
# The reference arm's healthy-sample ceiling (see the
# Centerpiece floor in _assign_category): a wrecked season is
# one whose healthy sample is no larger than this -- a real
# starter's healthy workload runs well past it, and the one
# live admit sits exactly on it (Daniels: 7 healthy games).
_CP_REF_MAX_HEALTHY_GAMES = 7
# The starter snap-share lines the career tenure count reads
# (see _career_starter_detail): a season at or above the line
# is an outright starter season. Below it, a season still
# counts when the player was his team's primary option at the
# position while active (the group-lead path there) -- the
# modern committee lead plays 46-54% of the snaps, and a flat
# 55 line erases his seasons entirely.
_STARTER_SNAP_QB = 85.0
_STARTER_SNAP = 55.0
# The group-lead path's conditions: his own season must be a
# real season (8+ games) with a primary option's floor share,
# and a teammate needs a real sample (4+ games) to contest the
# lead he is measured against.
_GROUP_LEAD_MIN_GAMES = 8
_GROUP_LEAD_CONTEST_GAMES = 4
_GROUP_LEAD_MIN_SHARE = 35.0
# The split-lead prior read's ceiling (see the Lever A block in
# _assign_category): a split-lead prior season's PPG is scaled
# to the outright starter line by at most this factor before
# its percentile is read -- the role a split took from him is
# credited, never more than the split can explain.
_PRI_ROLE_FACTOR_CAP = 1.30
# Fading Star's positional value-rank ceiling, scaled like Fading
# Asset's: a flat 30 was reachable only at QB/TE.
_FS_VR_CAP = {"QB": 30, "TE": 30, "RB": 45, "WR": 45}
# Fading Star's usage-decay line (see the fam_ok block in
# _assign_category): a healthy snap-share fall of at least
# this many points against the prior season counts as one
# corroborating decay family.
_FS_USAGE_DECAY = -11.0
# Locked-In Starter's starter band (Kaedon definition, Dec
# 2026): the position's 12-team starter count -- QB1 and TE1
# run 12 deep, the RB band runs through the flex (~30), the
# WR band likewise (~42). BOTH legs read this band: the
# positional VALUE rank must sit inside it (a locked-in QB is
# a QB1 in value, not "barely a QB2") and the positional PPG
# rank must sit inside it (a locked-in QB is a QB1 in points,
# not a QB2 either). Top-90 overall value is not a credential
# at all: the bound once admitted it as an alternative to the
# PPG cap, and the price door carried a QB ranked 44th at his
# position in PPG on his Superflex price alone (the Mayfield
# shape). The PPG cap is MANDATORY, with one substitution: the
# healthy-sample PPG rank on an injury-shortened sample -- the
# same read Blue Chip's production leg makes (missed >= 3 and
# the healthy-sample rank inside the band). The band also
# tightens the value arms where they exceeded it: the arms'
# 24/30 positional caps now bind only inside the band at QB
# and TE (a TE13-QB14 value rank is a QB2/TE2 price, and the
# old arms admitted it at vr <= 24 / vr <= 30).
_LIS_STARTER_BAND = {"QB": 12, "RB": 30, "WR": 42, "TE": 12}
# Blue Chip's best-of overall-rank cap (Dec 2026): the tier is
# the untouchable core, so the price line is tight. The cap was
# widened to 26 in the Dec 2026 error-hunt cleanup for exactly
# one shape (the Jordan Love print: QB6, elite insulation,
# best-of rank 25); Kaedon's calibration round then ruled Love
# a Centerpiece, not a Blue Chip, so the widening is reverted:
# the cap is 24, and a top-6 print at 25th overall is a
# cornerstone, not an untouchable.
_BC_BOVR_CAP = 24
# Blue Chip's quarterback price line (Kaedon ruling, Dec
# 2026): a quarterback's best-of rank is carried by his
# Superflex price -- his 1QB value sits far lower (the live
# Jordan Love print: 258 in 1QB against 536 in Superflex,
# a best-of rank of 23 against a positional QB8) -- so the
# best-of scale overstates a quarterback's cross-format
# untouchability, and quarterbacks "aren't that
# disproportionately more valuable" (Kaedon). A QB must be
# more elite on that scale than the overall cap: inside
# _BC_QB_BOVR_CAP. The line sits in the empty stretch of the
# live pool between the five keepers (best-of 15 and better)
# and the Love print (23); the next quarterbacks on the
# scale (17, 22) fail Blue Chip on other legs, so the line
# moves exactly the one shape it exists for.
_BC_QB_BOVR_CAP = 20
# Blue Chip's quarterback cap (same ruling): at most
# _BC_QB_CAP quarterbacks hold the tier in any snapshot,
# however many pass every leg -- the tier is the untouchable
# core of a roster, and a core that is one-third quarterbacks
# (six of 17 on the Dec 2026 snapshot, against three running
# backs and one tight end) is a Superflex price artifact,
# not a core. When the cap binds, the demotion follows the
# tier's own ordering -- the best-of overall value rank the
# gate itself is built on, insulation as the tiebreak: the
# lowest-priced qualifiers fall through to the next category
# their profile earns. The ordering matters: insulation
# would demote the pool's most valuable quarterback (the
# live Josh Allen print: best-of 2, the group's LOWEST
# insulation at 83.6 on the age leg) and keep the 23rd-priced
# one (insulation 90.4), and the raw production rank would
# demote Drake Maye (raw 9 on four missed games, healthy 5);
# the price ordering demotes exactly the shape Kaedon ruled
# out, an 8-spot gap behind the fifth keeper.
_BC_QB_CAP = 5
# Blue Chip's prior-season ceiling arm (Kaedon calibration,
# Dec 2026): a demonstrated top-6 season is a demonstrated
# ceiling, and the current season's raw rank is not the only
# place a ceiling can be shown -- a player whose PRIOR season's
# healthy-sample PPG rank was top-6 at his position (on a real
# prior healthy sample, at least the healthy floor of games)
# has shown the level Blue Chip's production leg exists to
# certify. The arm is deliberately narrower than the standard
# leg: it additionally requires insulation at the tier's elite
# end (_BC_PRIOR_INS), because a past print plus a merely good
# present profile is a Centerpiece (the London / Lawrence /
# Cook shapes: prior top-6 seasons, insulation 79-85, all
# ruled Centerpiece in the same round). The one live admit is
# the Nabers shape: prior healthy rank 6 on a 3-game sample,
# insulation 90.7, priced top-10 overall. An unmeasured prior
# sample (no games_pri_h on the row) cannot carry the arm --
# a demonstrated ceiling needs a measured sample, the same
# doctrine as the healthy floor.
_BC_PRIOR_INS = 88.0
# Healthy-sample floors (Dec 2026 error hunt): the classifier's
# healthy-sample rank / percentile is computed over the rows
# carrying a healthy PPG, and until now ANY sample counted --
# one healthy game made Jaxson Dart the #1 healthy QB in the
# pool, and a 2-game sample carried Terrance Ferguson's Next
# Wave flash. A healthy rank exists only on a measured sample
# of at least _HEALTHY_MIN_GAMES healthy games -- 3, matching
# the payload raw rank's own >= 3 games floor, and set there
# deliberately: Lamar Jackson's Locked-In Starter rests on a
# healthy rank from exactly 3 healthy games, a label Kaedon
# has ruled correct, so the floor voids the 1-2 game mirages
# without touching it. Rows carrying no healthy-games evidence
# at all (the Dec 11 prototype rows) read as unknown sample,
# never as below the floor, as everywhere else in this file.
_HEALTHY_MIN_GAMES = 3
# The decline verdict's sample floor (same hunt): ppg_decay_h
# is a ratio of two season means, and it fired on whatever
# sample existed -- 27 verdicts in the live pool sit on <= 4
# current healthy games, including an armed "declining" flag
# on a 2-game sample (the Achane shape). Below
# _DECLINE_MIN_GAMES_H healthy games on either sample (where
# the plumbing exposes the count), the verdict reads unknown,
# not decline: the test judges performance in games played,
# and a sub-4-game sample is not evidence of anything. 4
# mirrors run_pool's healthy floor for its own healthy rank.
_DECLINE_MIN_GAMES_H = 4
# The peak floor (Kaedon ruling, Dec 2026): Roster Fringe is
# for players who never were anything. A player who once held
# an elite peak -- a best-of overall value rank inside
# _PEAK_FLOOR_BOVR over his stored history (peak_bovr, built
# in value_profiles.build_features from the same value-history
# series the stability leg reads) -- and has since fallen
# materially (his current best-of rank at least
# _PEAK_FLOOR_DROP spots below that peak) cannot classify
# below the fading tiers: the label has to describe the fall
# from the peak, and it must not depend on the healthy-sample
# decline verdict being measurable -- the verdict judges the
# current sample, and a star whose healthy sample is empty
# (the A.J. Brown shape: every appearance an Exit/Return
# week, the decline test reading unknown, the fall-through
# landing him in Fringe at PPG rank 86 after a top-23 overall
# peak) has no verdict for the fading legs to stand on, while
# the fall itself is measured fact. The elite line is
# Centerpiece's outer price band (50): a top-50 overall price
# is a core asset, and a fall of 40+ ranks out of it is not a
# dip. The floor sits late in the cascade (after Reliable
# Depth): a former-peak player whose current read earns a
# starter or depth tier on current evidence keeps it -- the
# floor only rescues the fall-through to Stash / Roster
# Fringe, and a price that actually recovered fails the fall
# test itself, so a recovered dip is never relabeled.
# Routing follows the evidence: a production
# fall (current PPG rank beyond the starter band) is Fading
# Star; a price fall with production still at a usable level
# is Fading Asset. Rows carrying no peak_bovr (the Dec 11
# prototype rows) read as never-peaked: unknown, not fallen.
_PEAK_FLOOR_BOVR = 50
_PEAK_FLOOR_DROP = 40
# The current-value floor on history-only track records
# (Kaedon ruling, Dec 2026): history cannot promote a player
# with no current value. Reliable Depth's track leg accepts a
# prior starter season as a standalone track record, which --
# once the career tenure count read history honestly --
# resurrected a zero-value backup who has barely played in
# years (the Garoppolo shape: 3 counted starter seasons, 0
# current games, best-of rank 368) into a depth label. When
# the ONLY track evidence is that history (no current-season
# games at the tier's own 4-game line, no current price /
# production arm), the promotion additionally requires a
# current best-of rank inside _RD_HIST_BOVR_CAP. The line is
# where the pool's rosterable value actually ends: the
# history-only depth population breaks cleanly there -- the
# deepest survivor (Pickett, 175: three current games and a
# measured PPG rank behind the history) sits inside it, the
# pure names (Rush 260, Dalton 320, Garoppolo 368) sit past
# it, and a best-of rank of 200 is roughly the last spot
# whose best-format value still reads ~100 points. A player
# with real current value or a real current role never sees
# this floor; it severs history-only promotions only.
_RD_HIST_BOVR_CAP = 200


def _healthy_sample_ok(r):
    """True when the row's healthy sample may carry a rank /
    percentile: either the sample is unmeasured (no games_h on
    the row -- unknown, not small) or it clears the floor."""
    g = r.get("games_h")
    return g is None or g >= _HEALTHY_MIN_GAMES


# The build-around tiers' starter gate (Kaedon ruling, Dec
# 2026): Blue Chip and Centerpiece are build-around labels,
# and a player who is not currently a starter on his own
# team's depth chart cannot hold one, whatever his price,
# production or insulation says -- a build-around must
# actually hold the job (the Kyler Murray shape: a former
# QB1 now third on Minnesota's chart, active with no injury
# designation; the job is gone, and an insulation rebound
# cannot make him a cornerstone). The gate reads JOB LOSS,
# never availability: Sleeper's chart demotes injured players
# while they are out (Drake Maye reads QB3 on New England's
# chart while designated Out, Puka Nacua WR8 while on IR --
# their jobs are waiting for them), so ANY current injury
# designation exempts the player outright, and the gate fires
# only on a healthy player sitting beyond his position's
# starting line (QB 1, RB 2, WR 3, TE 2: the slots that
# actually start, so a committee co-lead or a WR2/WR3 is a
# starter, not a catch). Unknown chart -- no Sleeper row, no
# team, unplumbed rows -- reads as no evidence and never
# fires, as everywhere else in this file.
_STARTER_LINE = {"QB": 1, "RB": 2, "WR": 3, "TE": 2}


def _lost_his_job(r):
    """True when the depth chart says the player lost his job:
    a measured depth order beyond his position's starting line
    with no current injury designation to explain it."""
    order = r.get("depth_order")
    if order is None or r.get("depth_inj"):
        return False
    return order > _STARTER_LINE.get(r["position"], 1)


def _buried(r):
    """True when the depth chart says the player is not even
    his team's direct backup: a measured depth order at least
    TWO slots beyond his position's starting line, with no
    injury designation to explain it (the Kyler Murray shape:
    a healthy QB3 behind two quarterbacks on his own team).
    One slot beyond the line is still depth -- the direct
    backup is the handcuff / the Superflex QB2, and Reliable
    Depth is full of him (the Pickett shape: QB2, a measured
    production pulse, priced like a backup). Two slots beyond
    is off the chart for fantasy purposes: he is not depth,
    and the peak floor's fall narrative does not describe him
    either -- a fading star is a starter losing his level, not
    a player his own team has already replaced twice over.
    Unknown chart reads as no evidence, as everywhere else."""
    order = r.get("depth_order")
    if order is None or r.get("depth_inj"):
        return False
    return order > _STARTER_LINE.get(r["position"], 1) + 1


# Final Window's production bar (Kaedon, Dec 2026): the label
# means STILL producing at a high level, so production is a
# hard bar on EVERY entry arm, not a percentile read with an
# escape. Every member's current PPG rank must sit inside
# this band -- the raw rank, or the healthy-sample rank on an
# injury-shortened sample (missed >= 3, the substitution the
# classifier makes everywhere). The earlier structure let a
# top-percentile read inside a shallow pool carry a collapsed
# producer (the Kupp shape: WR73 in PPG on the old-warrior
# arm's percentile, then a rank ceiling of 45 with the
# percentile as an escape past it); a percentile describes
# the pool, not the player's level. The age arms that define
# the "window" are unchanged -- only the production
# requirement tightened, toward the elite-producer read but
# not to a handful of names: QB1 / RB2 / WR3 / TE1 depth.
_FW_PR_CAP = {"QB": 12, "RB": 24, "WR": 36, "TE": 12}


def _flash(r):
    """Shown-potential signal for Next Wave: the player has flashed
    in real snaps. Any one of: healthy-sample PPG at least 25%
    above his season PPG with a real level (>= 6), a top-40%
    role-quality percentile (usage/advanced-metrics standing), or
    recent healthy PPG running at least 20% above his season
    healthy PPG (production rows carry the recent-form fields;
    prototype rows do not, and read as no signal on that leg)."""
    h, p = r.get("ppg26_h"), r.get("ppg")
    if h is not None and p and h >= p * 1.25 and h >= 6:
        return True
    # Missing role quality is no evidence, not a zero: the leg
    # simply does not speak for a player with no measured role
    # (the same missing-as-unknown read the insulation composite
    # makes -- the two used to invent different defaults, 0 here
    # and a flat 40 there, for the one missing input).
    rq = r.get("roleq_pct")
    if rq is not None and rq >= 60:
        return True
    rc, pc = r.get("recent_cur_h"), r.get("ppg_cur_h")
    if rc is not None and pc and rc >= pc * 1.2 and rc >= 6:
        return True
    return False


def _perf_declining(r):
    """The performance-decline test (Kaedon ruling, Dec 2026):
    decline is judged on PERFORMANCE in games played, never on
    missed games or value drop alone. A star whose per-game
    production holds up while he is hurt is NOT declining, however
    far his price fell; a player whose per-game production
    collapsed in the games he played IS, however many he missed.

    Primary input is ppg_decay_h: healthy-sample PPG vs the prior
    season's healthy-sample PPG, plumbed from run_pool. The Dec 11
    prototype rows carry no ppg_decay_h, so they fall back to the
    healthy-sample PPG percentile (a healthy sample that is no
    longer starter-level at the position, with trend-family decay
    present), with an injury rescue: a healthy-sample PPG far
    above his raw PPG is a player whose per-game level holds when
    he plays (the Lamar Jackson shape: 20.4 healthy vs 15.8 raw).

    A PRODUCTION row whose ppg_decay_h is present but None is a
    different case from a prototype row: run_pool could not
    measure the decay (the healthy sample is empty, or there is
    no prior healthy baseline), so the decline is UNKNOWN, not
    negative -- the fallback must not fire on it. The fallback
    read it replaces exists to judge performance in games
    played; an empty healthy sample is no performance evidence
    at all (the A.J. Brown shape: 4 appearances, all of them
    Exit/Return weeks, zero healthy games, a Fading Star built
    entirely from injury-compromised games while the injury
    layer flags his price slide as injury-explained). The
    injury-explained guard below covers the same doctrine on
    the fallback path itself: a slide the codebase's own injury
    layer attributes to a documented spell is a circumstance,
    not a decline verdict.

    Sample floor (Dec 2026 error hunt): the verdict needs a real
    sample on the side it judges. A measured current healthy
    sample under _DECLINE_MIN_GAMES_H games voids the verdict on
    either path (both judge the current healthy sample), and a
    measured prior healthy sample under the floor voids the
    primary read, which is the one that consumes it. Unmeasured
    samples (prototype rows, unplumbed counts) read as unknown,
    never as below the floor."""
    gh = r.get("games_h")
    if gh is not None and gh < _DECLINE_MIN_GAMES_H:
        return False
    d = r.get("ppg_decay_h")
    if d is not None:
        gp = r.get("games_pri_h")
        if gp is not None and gp < _DECLINE_MIN_GAMES_H:
            return False
        return d <= -12
    if "ppg_decay_h" in r:
        return False
    if r.get("val_inj_explained"):
        return False
    pct = r.get("_hppg_pct")
    if pct is None:
        pct = r.get("_ppg_pct")
    if pct is None or pct >= 62 or (r.get("fam_decay_n") or 0) < 1:
        return False
    hppg, ppg = r.get("ppg26_h"), r.get("ppg")
    if hppg is not None and ppg and hppg >= ppg * 1.15:
        return False
    return True


def _ppg_games(r):
    """Current-season PPG games for a row, from whichever games
    field the row's source carries (production rows: the payload's
    ppg_games, plumbed by _production_rows; run_pool's games counts
    as fallbacks). None when the row carries no games evidence at
    all (the Dec 11 prototype rows), which the gates treat as
    'unknown', never as 0."""
    for key in ("ppg_games", "games_raw", "games_h"):
        v = r.get(key)
        if v is not None:
            return v
    return None


def _rise_chg90(r):
    """chg90 as the On the Rise legs may read it: suppressed to 0
    (no signal) when the 90-day-ago base value is known to be below
    _CHG90_MIN_BASE, so a +900% print off an epsilon base cannot
    qualify anyone. Unknown base (prototype rows) = unsuppressed."""
    base = r.get("val_90d_ago")
    if base is not None and base < _CHG90_MIN_BASE:
        return 0
    return r.get("chg90") or 0


# ------------------------------------------------------- classifier core
def _age_score(pos, age):
    lo, mid, hi = _AGE_CURVES.get(pos, (22, 28, 33))
    if age <= lo + 1:
        return 100
    if age <= mid:
        return 100 - (age - (lo + 1)) / (mid - (lo + 1)) * 25
    if age <= hi:
        return 75 - (age - mid) / (hi - mid) * 55
    return max(5, 20 - (age - hi) * 5)


def _assign_category(r, season_key):
    pos = r["position"]
    vr = r.get("value_rank") or 999
    pr = r.get("ppg_rank") or 999
    pr_known = r.get("ppg_rank") is not None
    ins = r["_ins"]
    age = r["age"]
    seasons = r.get("starter_seasons_prior") or 0
    chg90 = r.get("chg90") or 0
    off = r.get("off_peak") or 0
    chg180 = r.get("chg180") or 0
    # Clean THIS-season missed-games count from the per-season injury
    # detail; never a cumulative multi-season field.
    missed = len((((r.get("inj_detail") or {}).get(season_key) or {})
                  .get("missed")) or [])
    # Mid-game exits from the same detail: a week he started and
    # left is a disrupted week the missed count never sees (the
    # Daniels shape: 2 missed + 2 exits in 2026 -- a season can
    # be wrecked by the games he left, not only the games he
    # never reached). The Centerpiece reference arm below reads
    # missed + exited as the disruption count.
    exited = len((((r.get("inj_detail") or {}).get(season_key) or {})
                  .get("exit")) or [])
    games = _ppg_games(r)
    # The starter gate (see _lost_his_job): a non-starter is
    # blocked from the two build-around tiers and falls through
    # to whatever his profile earns below them.
    job_lost = _lost_his_job(r)
    # The buried read (see _buried): not even the direct
    # backup. Reliable Depth and the peak floor both skip him.
    buried = _buried(r)
    # Final Window's production bar (see _FW_PR_CAP): the
    # rank that must sit inside the band is the raw PPG rank,
    # or the healthy-sample rank when the season was
    # injury-shortened (missed >= 3) -- the Evans shape: a
    # veteran whose raw rank is depressed by missed games is
    # judged on the level he produces at when he plays, the
    # same substitution as Blue Chip's and Locked-In Starter's.
    # The age arms define the window; the bar defines
    # "still producing", and it binds both arms alike.
    fw_rank = pr
    if missed >= 3 and r.get("_hppg_rank") is not None:
        fw_rank = min(pr, r["_hppg_rank"])
    if pr_known and seasons >= 3 and fw_rank <= _FW_PR_CAP[pos] and (
            age >= _FW_AGE[pos]
            or (age >= 32.5 and seasons >= 8 and pos != "QB")):
        return "Final Window"
    realized = seasons >= 2 or (seasons >= 1 and ins >= 84 and vr <= 5)
    prod_ok = (pr_known and pr <= 6) or (
        r.get("_hppg_rank") is not None and r["_hppg_rank"] <= 6
        and missed >= 3) or (
        ins >= _BC_PRIOR_INS
        and r.get("_pri_rank") is not None and r["_pri_rank"] <= 6
        and r.get("games_pri_h") is not None
        and r["games_pri_h"] >= _HEALTHY_MIN_GAMES)
    bovr_cap = _BC_QB_BOVR_CAP if pos == "QB" else _BC_BOVR_CAP
    if (ins >= 83 and r["_bovr"] <= bovr_cap and age <= _AGE_CAP[pos]
            and realized and prod_ok and not job_lost
            and not r.get("_bc_blocked")):
        return "Blue Chip"
    # Centerpiece's loosest band (best-of rank 36-45) carries the
    # highest insulation bar, 80: at 78 it admitted ~5 excess
    # players on the live pool (Dec 2026 audit). 80 is the strongest
    # bar the verified Dec 11 reproduction survives -- its three
    # band members sit at 81.6 / 82.7 / 85.3, and any bar above ~81
    # or a rank cap at 40 drops two of them (see PR notes).
    # Pedigree path (Kaedon correction, Dec 2026): for a YOUNG
    # player, value carries real weight. Premium draft capital is
    # insulation in itself -- a top-of-the-draft player is priced
    # on predicted potential, and that price is protected by the
    # capital his team sank into him -- so a first-season player
    # with NO track record can still be a core asset. The leg
    # reads the stored draft capital when the row carries it
    # (build_features' draft_pick, plumbed through run_pool).
    # Known capital must be premium (top-10 class): a known
    # mid-round pick makes no pedigree claim, and known premium
    # capital needs nothing behind it -- the capital IS the
    # insulation. Rows carrying no capital field (the Dec 11
    # prototype rows) stand on the top-of-board price instead --
    # a top-55 overall price with a top-25 positional rank, at
    # 24 or younger, IS the market pricing premium pedigree --
    # but the stand-in price needs at least a measured production
    # print behind it: a price with NO games and NO capital on
    # record (the Levis shape) is a Hollow Pop, not a core asset.
    # And a real-sample bust line (PPG rank beyond 60 over 6+
    # games) voids the claim: that is shown production, not
    # potential. The bust line assumes a full audition, so it
    # does not fire on an injury-dominated sample -- a season in
    # which the player missed at least as many games as he
    # played (the Tyson shape on the live snapshot: 7 missed to
    # IR, a short return at a ramped role, PPG rank 63 across
    # the line by a game or two, and the claim voided on what
    # was mostly an injury sample). The classifier does not
    # judge injury samples at face value anywhere else (Blue
    # Chip's healthy-sample substitution, the decline test's
    # rescue), and a top-10 pick's pedigree is not spent by a
    # return-from-IR ramp; the void still fires on any sample
    # he actually played through (games > missed), however many
    # games he missed.
    draft_pick = r.get("draft_pick")
    pedigree = (
        seasons == 0 and age < 25 and r["_bovr"] <= 55 and vr <= 25
        and ins >= 58
        and ((draft_pick is not None and draft_pick <= 10)
             or (draft_pick is None and pr_known))
        and not (games is not None and games >= 6
                 and pr_known and pr > 60
                 and not (missed >= 3 and games <= missed)))
    # The production floor (see _CP_PR_CAP): proven players
    # enter through the price / insulation bands or the youth
    # leg only with a near-the-top production print; the
    # pedigree leg is exempt by design (first-season players,
    # capital as the credential). With 2+ prior starter seasons
    # the print must be CURRENT -- the current PPG rank, or the
    # healthy-sample rank inside the band on an injury-
    # shortened sample (missed >= 3: the healthy read is an
    # injury substitution, the same condition Blue Chip's and
    # Locked-In Starter's substitutions carry; read
    # unconditioned, it carried veterans who simply had a
    # better healthy stretch than season -- the Wilson /
    # Odunze shape: missed 0-1, raw rank outside the band,
    # healthy rank inside it). A prior season at a top level
    # no longer carries a veteran by itself -- except when
    # injury ate the current season (the injury arm below).
    # Exactly 1 prior season keeps the healthy and prior reads
    # beside the current one (sophomore protection). A proven
    # player who fails the floor falls through to whatever
    # tier his full profile earns below.
    cp_healthy = (r.get("_hppg_rank") is not None
                  and r["_hppg_rank"] <= _CP_PR_CAP[pos])
    cp_current = pr_known and (
        pr <= _CP_PR_CAP[pos]
        or (cp_healthy and (seasons == 1 or missed >= 3)))
    # Sustained-print corroboration (Kaedon, Dec 2026): a
    # veteran past his position's young-breakout age line whose
    # prior season was not top-quartile has a spike year, not a
    # track record, and a spike does not make a cornerstone --
    # his current print (raw or healthy-sample) cannot satisfy
    # the floor by itself. Below the age line the same print
    # reads as a young breakout and stands; with a top-quartile
    # prior season the print is corroborated and stands. The
    # leg judges MEASURED track records only: a prior season
    # with no healthy sample on record (the Dec 11 prototype
    # rows carry none) is unmeasured, not weak, and the current
    # print stands -- the classifier does not judge missing
    # samples anywhere else either. The injury arm below is
    # untouched: it already requires the top-quartile prior
    # season it substitutes for the current one. (The Hubbard
    # shape: age 27.5 at RB, prior season measured at the 56th
    # percentile, one RB2 season -- a career year on a modest
    # record, priced into the loosest band on insulation
    # alone.)
    # The split-lead exception to the corroboration read
    # (Kaedon ruling, Dec 2026): a prior season spent as his
    # team's primary option in a SPLIT backfield/room is judged
    # relative to the role, not on the raw PPG percentile
    # alone -- the split capped the opportunity the percentile
    # measures, so the season's production is circumstance-
    # suppressed, the same doctrine the prospect model applies
    # to loaded rooms. _pri_pct_role is that season's PPG
    # scaled to the outright starter snap line (capped, see
    # _PRI_ROLE_FACTOR_CAP) and percentiled against the pool's
    # actual prior production: where his per-snap level would
    # have ranked with a normal lead's share, everyone else's
    # season held fixed. The read exists only for a measured
    # split-lead prior season (pri_split_lead, plumbed from
    # the tenure count): a player who was NOT his team's lead
    # gets no role credit -- his low prior percentile is his
    # level at the opportunity he actually held. (The Walker /
    # Hubbard contrast the ruling names: Walker's prior came
    # at ~47% of the snaps as Seattle's opportunity lead in a
    # designed split with Charbonnet; Hubbard's came after he
    # LOST Carolina's lead to Dowdle -- not a split-lead
    # season, no role read, the raw 56th percentile stands.)
    pri_pct = r.get("_pri_pct")
    if (pri_pct is not None and pri_pct < _RISE_PRIOR_PCT
            and r.get("_pri_pct_role") is not None):
        pri_pct = max(pri_pct, r["_pri_pct_role"])
    # The sustained-print veto does not judge an injury-ruined
    # season (Kaedon calibration, Dec 2026): when the current
    # year is injury-dominated (missed >= 3 and at least as many
    # missed as played -- the injury arm's own condition), there
    # is no current print to call a spike, and a weak prior
    # percentile that is ITSELF an injury-season read cannot
    # veto the healthy level he shows when he plays (the Lamar
    # shape: 9 missed to 5 played, the prior season's 63rd
    # percentile itself an injury read, the current healthy
    # rank inside the QB band). The exemption is narrow by
    # construction: it asks the same injury-domination test the
    # arm below already trusts.
    if (seasons >= 2 and age >= _CP_SUSTAIN_AGE[pos]
            and pri_pct is not None
            and pri_pct < _RISE_PRIOR_PCT
            and not (missed >= 3 and games is not None
                     and games <= missed)):
        cp_current = False
    # The injury arm (Kaedon ruling, Dec 2026): prior season
    # counts when injury ate the year. A proven player whose
    # current season is injury-dominated -- missed >= 3 and at
    # least as many games missed as played, the same condition
    # the pedigree bust void and the Reliable Depth rescue
    # use -- has no current sample worth judging, so a
    # top-quartile prior season satisfies the floor at any
    # prior-season count. It never fires on a played-through
    # collapse (games > missed) or without the top-quartile
    # prior season, and it only satisfies this floor: the
    # price / insulation bands still decide whether the asset
    # is a cornerstone, so a player whose price cratered out
    # of the bands does not qualify on this arm (his floor is
    # the Reliable Depth rescue below instead).
    cp_injury = (missed >= 3 and games is not None
                 and games <= missed
                 and (r.get("_pri_pct") or 0) >= _RISE_PRIOR_PCT)
    # The reference arm (Kaedon calibration, Dec 2026): the
    # injury arm above reads the prior season only when the
    # current season is injury-DOMINATED (at least as many
    # missed as played). A season can be wrecked short of that
    # line: a starter who keeps returning and keeps leaving
    # (the Daniels shape: 2 missed + 2 mid-game exits, only 7
    # healthy games in an 11-game season, a QB8 healthy level
    # the year before) has no honest current sample either --
    # his raw and healthy ranks both judge a compromised year.
    # When the disruption (missed + exited >= 3) leaves at most
    # _CP_REF_MAX_HEALTHY_GAMES healthy games, the floor reads
    # the prior season's healthy level instead: its rank inside
    # this same band, at the top-quartile percentile bar every
    # prior-season read in this classifier uses. The test is a
    # season test, not an availability count: a played-through
    # season never qualifies (Collins: 2 disrupted, 9 healthy
    # games -- his WR19 is his read; Wilson: 1 disrupted, 10
    # healthy games), and a wrecked season whose prior level
    # was not cornerstone-grade does not either (Hall: 3
    # disrupted, 6 healthy games, but a prior healthy rank of
    # 23 against the RB band of 18).
    cp_ref = (seasons >= 2 and missed + exited >= 3
              and r.get("games_h") is not None
              and r["games_h"] <= _CP_REF_MAX_HEALTHY_GAMES
              and (r.get("_pri_pct") or 0) >= _RISE_PRIOR_PCT
              and r.get("_pri_rank") is not None
              and r["_pri_rank"] <= _CP_PR_CAP[pos])
    cp_floor = seasons == 0 or cp_current or cp_injury or cp_ref or (
        seasons == 1
        and (r.get("_pri_pct") or 0) >= _RISE_PRIOR_PCT)
    if not job_lost and age <= _CP_AGE[pos] and (
            (((ins >= 80 and r["_bovr"] <= 45)
              or (ins >= 75 and r["_bovr"] <= 35)
              or (ins >= 72 and r["_bovr"] <= 25)
              or (age < 25 and r["_bovr"] <= 50 and pr_known
                  and (pr <= 15 or (r.get("_hppg_rank") is not None
                                    and r["_hppg_rank"] <= 12))))
             and cp_floor)
            or pedigree):
        # The youth leg's production bar is PPG rank <= 15, or a
        # top-12 HEALTHY-sample PPG rank: the raw rank alone was a
        # cliff that kept a TE3-value player out at raw rank 16
        # while his healthy-sample rank was 12 (Loveland shape).
        # The price/insulation bands carry NO prior-season bar
        # (Kaedon correction, Dec 2026, reversing the definition
        # audit's seasons >= 1 line): the bands read the market's
        # verdict, and for a young player a premium price is not
        # a technicality awaiting a track record, it is the
        # asset -- high predicted potential, insulated by draft
        # capital. A season-count gate on a price band misreads
        # what the band measures and demoted exactly the premium
        # rookies (the Tate class) the label exists to hold.
        # Season counts still gate the PRODUCTION paths (Blue
        # Chip's realized-ceiling leg above); they do not gate
        # the pedigree paths here.
        return "Centerpiece"
    # Peak reads the established level when the row carries one
    # (run_pool's est_level, built over the full stored history),
    # not just the off-peak window: career peaks predate the
    # window for the veteran decliners this label exists for.
    peak = ((r.get("value") or 0) / (1 + off / 100)) if off > -100 else 0
    peak = max(peak, r.get("est_level") or 0)
    declining = _perf_declining(r)
    # The decay-family corroboration guards against one noisy
    # family labeling a star faded. A SEVERE healthy-sample
    # collapse needs less guarding: when the primary read itself
    # shows a quarter or more of his per-game production gone
    # (ppg_decay_h <= -25), one corroborating family is enough
    # (the live Saquon shape: healthy PPG down roughly a third
    # year over year, fam count 1, every other leg firing, and
    # stranded in Reliable Depth -- a depth label on a former
    # RB1 whose per-game level fell to the RB40s).
    fam_n = r.get("fam_decay_n") or 0
    # Usage is a decay family (Kaedon calibration, Dec 2026):
    # a star can fade by losing the ROLE before he loses the
    # per-game efficiency the trend families read -- the
    # healthy snap share is the role, and a double-digit fall
    # in it against the prior season's healthy share is decay
    # evidence of the same standing as a trend family (the
    # Saquon shape: per-game families silent, healthy snap
    # share down 24 points, touches per game halved across two
    # seasons; the Rice shape: the same read at -11.4, every
    # other Fading Star leg firing, ruled Fading Star in the
    # same round -- the line sits at -11, the shallowest fall
    # that completes a full-gate passer; nobody else inside it
    # passes the remaining legs). Unmeasured snap reads (the
    # prototype rows) add no family, as everywhere else.
    snap_h, snap_pri_h = r.get("snap_h"), r.get("snap_pri_h")
    if (snap_h is not None and snap_pri_h is not None
            and snap_h - snap_pri_h <= _FS_USAGE_DECAY):
        fam_n += 1
    decay_h = r.get("ppg_decay_h")
    fam_ok = fam_n >= 2 or (
        fam_n >= 1 and decay_h is not None and decay_h <= -25)
    if (pr_known and peak >= 300 and off <= -25 and chg180 <= -15
            and fam_ok and ins < 72
            and vr <= _FS_VR_CAP[pos]
            and age >= 25.5 and seasons >= 2 and declining):
        return "Fading Star"
    # A verified current producer (top-55 PPG rank over 6+ games) is
    # depth, not a fading asset, whatever his price did: the Fading
    # Asset legs below are for players whose production faded too.
    producer = games is not None and games >= 6 and pr_known and pr <= 55
    steep = chg90 <= _FA_STEEP_CHG90
    fa_ins_cap = _FA_STEEP_INS_CAP if steep else 58
    # Inside the steep path's RELAXED window (insulation at or
    # above the standard 58 bar, admitted only by the steep
    # ceiling), a top-55 PPG rank is itself a veto when the row
    # carries no games evidence: the relaxation's theory is that
    # a collapsing price is decline evidence, and current
    # starter-level production contradicts it -- his dip reads
    # as a market / injury discount, not a fade (the Hampton
    # shape: rank 34, chg90 -41 off an injury season, insulation
    # 66). The standard path (insulation under 58) is untouched:
    # there the games-based guard above remains the only
    # producer read, exactly as the verified fixture has it.
    # Production rows always carry games, where the full guard
    # applies and this rank read never fires.
    relaxed_producer = (steep and ins >= 58 and games is None
                        and pr_known and pr <= 55)
    # The veteran-fall path (Kaedon calibration, Dec 2026):
    # the decline verdict judges the current healthy sample,
    # and it can read silent on a veteran whose fall is
    # nonetheless complete -- a 30+ former top-75 overall
    # asset, down 40+ ranks from that peak, his price in the
    # steep freefall this gate already treats as decline
    # evidence, his production read mid-pack rather than
    # collapsed (the McLaurin shape: 31 years old, peak 65th
    # overall, priced 152nd, PPG rank 51 with a top-40 healthy
    # read, the decay verdict at +5.6 because his per-game
    # level in 4 healthy games held). That is a fading asset
    # by every input except the one verdict, and at his age
    # the forward window the verdict protects is closed
    # anyway. The path is narrow on purpose: it needs the
    # age, the steep fall AND the peak fall together, and the
    # producer guard above still vetoes anyone actually
    # producing.
    _fa_peak = r.get("peak_bovr")
    fa_veteran_fall = (age >= 30 and steep
                       and _fa_peak is not None
                       and _fa_peak <= _FA_VETERAN_PEAK_BOVR
                       and r["_bovr"] - _fa_peak >= _PEAK_FLOOR_DROP)
    if (pr_known and chg90 < -8 and ins < fa_ins_cap
            and vr <= _FA_VR_CAP[pos]
            and not producer and not relaxed_producer
            and (declining or fa_veteran_fall)
            and not r.get("_nmu_behind_elite")):
        return "Fading Asset"
    rise_cap = 29 if pos == "QB" else 27
    chg90_rise = _rise_chg90(r)
    if pr_known and chg90_rise > 5 and age <= rise_cap and (
            (ins >= 58 and vr <= 28)
            or (39 <= vr <= 60 and pr <= 40
                and (r.get("value") or 0) >= _RISE_DZ_MIN_VALUE)):
        # The second leg is the dead-zone path: a producing, rising
        # player ranked 39-75 at his position previously had NO
        # upward category available (Rise capped at vr 28, Next Wave
        # at 38, Reliable Depth at 50), however good his recent form.
        # Prior-season LEVEL (Kaedon ruling, Dec 2026): On the Rise
        # means the breakout is new, so the consistency read looks
        # at what his earlier seasons actually produced, not just
        # how many of them there were. A main-leg riser whose
        # prior season already produced in the top quartile at his
        # position (the _pri_pct read on ppg_pri_h, plumbed from
        # run_pool by _production_rows) and who is still producing
        # now has a track record AT this level: he is proven, not
        # rising, and takes Centerpiece's production path (inside
        # Centerpiece's own age cap). Prior seasons at a LOW level
        # leave the label alone however many there are (Young and
        # Mayer carry three prior starter seasons each, all at a
        # low per-game level: On the Rise is the right read, for
        # the right reason). Unknown prior level (the Dec 11
        # prototype rows carry no ppg_pri_h) reads as unproven.
        # The redirect's current-production bar matches
        # Centerpiece's own floor (Dec 2026 audit): at 2+ prior
        # seasons the riser must be producing near the top NOW
        # (inside _CP_PR_CAP), not merely top-40 -- the wider
        # read was a side door around the floor the definition
        # just set, re-admitting veterans on last season's level
        # plus a decent current year. Exactly 1 prior season
        # keeps the top-40 read, mirroring the floor's sophomore
        # protection.
        if (ins >= 58 and vr <= 28 and age <= _CP_AGE[pos]
                and (pr <= _CP_PR_CAP[pos]
                     or (seasons == 1 and pr <= 40))
                and not declining and not job_lost
                and (r.get("_pri_pct") or 0) >= _RISE_PRIOR_PCT):
            return "Centerpiece"
        return "On the Rise"
    # Next Wave (Kaedon definition, Dec 2026): a young player who
    # HAS played in the NFL and shown potential in limited play --
    # flashes in usage, spike games, a rising role -- without the
    # big breakout yet. Missing production is a FAIL, not a pass:
    # a zero-game player cannot be Next Wave (he falls through to
    # Stash or Roster Fringe on his own merits). The flash leg
    # reads the signals the rows carry: a healthy-sample PPG at
    # least 25% above his season PPG (the boom games are in the
    # healthy sample), a top-40% role-quality percentile, or --
    # production rows only -- recent healthy PPG running 20%+
    # above his season healthy PPG. And the bust exclusion: a
    # PPG rank beyond 60 over a real sample (>= 6 games; unknown
    # games on the prototype rows reads as the sample the rank
    # came from) has shown what he is for now.
    nw_blocked = (not pr_known) or (
        pr > 60 and (games is None or games >= 6))
    # The age line is 25, not 24.5 (Kaedon calibration, Dec
    # 2026): the half-year stranded a 24.8-year-old committee
    # lead with a top-10 prior season and a real flash (the
    # Skattebo shape) in a depth tier, when every other leg of
    # the wave read present. The line stays a line -- the next
    # names past it sit at 25.1 -- it just reads at the round
    # age the definition means by "young".
    if (age <= 25.0 and vr <= 38 and seasons <= 2 and pr > 15
            and not nw_blocked and _flash(r)):
        return "Next Wave"
    # Locked-In Starter means good value AND producing, at
    # true starter level for the position (Kaedon definition,
    # Dec 2026): the positional value rank inside the starter
    # band (the value aspect) and the positional PPG rank
    # inside the same band (the PPG aspect). The PPG cap is
    # mandatory -- the top-90 best-of value rank that once
    # stood as an alternative was a price door, and it admitted
    # a QB ranked 44th at his position in PPG on his Superflex
    # price alone (the Mayfield shape: barely a QB2 in value,
    # for sure not a QB2 in PPG -- a locked-in QB is a QB1).
    # The one substitution is the healthy-sample read Blue
    # Chip's production leg already makes: on an
    # injury-shortened sample (missed >= 3) the healthy-sample
    # PPG rank may stand in for the raw rank, so a star whose
    # raw rank is depressed by the games he missed is judged on
    # the level he produces at when he plays (the Lamar shape:
    # raw rank 17, healthy rank 8, inside the QB band of 12;
    # the Achane shape: raw 46, healthy 28, inside the RB band
    # of 30). Also required: a minimum-games sanity (a 3-game
    # sample locks in nothing) and no performance decline -- a
    # player passing the decline test is never "locked in",
    # however his price ranks.
    lis_rank = pr
    if missed >= 3 and r.get("_hppg_rank") is not None:
        lis_rank = min(pr, r["_hppg_rank"])
    lis_prod = pr_known and lis_rank <= _LIS_STARTER_BAND[pos]
    # The decline veto, level-checked (Dec 2026 audit): decline
    # is a trajectory and locked-in is a level. The veto exists
    # so an eroding player is not called locked in, but a player
    # whose CURRENT level -- the same read that passes the
    # production leg above -- is still near the top of his
    # position (inside Centerpiece's production band) has
    # regressed from a higher peak, not eroded out of starter
    # grade: he is a top-10 producer at his position, priced
    # like one, and the veto otherwise strands him past every
    # other tier (too old for Centerpiece's age cap and Final
    # Window's age floor, too expensive for Reliable Depth's
    # price ceiling) in Roster Fringe (the Taylor shape: RB3
    # PPG to RB9, price RB7, 13 games played). The veto still
    # fires through the rest of the starter band, where the
    # erosion is actually reaching his starter status.
    lis_veto = declining and not (
        pr_known and lis_rank <= _CP_PR_CAP[pos])
    # The deeper arm (value rank 25-30) asks more insulation
    # than the shallow one: its bar is 72, not 70 (Kaedon
    # calibration, Dec 2026 -- the 70 line was fitted to the
    # Warren print before his starter-season count was fixed;
    # with the count honest he reads 70.3, and Kaedon ruled
    # that shape Reliable Depth, a group lead with a back-end
    # starter's production, not a locked-in starter. The
    # arm's other live member sits at 79.9, so the bar moves
    # inside an empty stretch of the pool).
    if ((vr <= 24 and ins >= 45) or (vr <= 30 and ins >= 72)) \
            and vr <= _LIS_STARTER_BAND[pos] \
            and lis_prod and not lis_veto \
            and (games is None or games >= 4):
        return "Locked-In Starter"
    # A prior season already at a starter level is standalone
    # value proven, not a handcuff awaiting an event: the #2
    # behind an elite teammate whose own prior season produced
    # in the top quartile at his position is proven depth (the
    # Wan'Dale shape: a top-20 PPG season on record, labeled
    # Next Man Up behind Nabers). Unknown prior level (the
    # prototype rows) reads as unproven, as everywhere else.
    if (r.get("_nmu_behind_elite")
            and (r.get("value") or 0) >= _SUBSTANCE_VALUE_FLOOR
            and vr >= _NMU_MIN_VR[pos] and ins < 75 and age <= 29
            and (r.get("_pri_pct") or 0) < _RISE_PRIOR_PCT):
        return "Next Man Up"
    # Reliable Depth requires evidence of reliability: real games
    # this season, a prior starter season, or a starter-level value
    # CORROBORATED by a measured, non-zero PPG. A price alone is
    # not a track record (Kaedon follow-up, Dec 2026): the value
    # alternative used to stand on its own, which admitted a
    # ~1-game player whose only credential was a 150+ price next
    # to a 0.0 PPG line (the Stribling shape). The value arm now
    # needs the production print too; a producing player whose
    # rank field is missing (the Dart shape: 13.7 PPG, no rank)
    # still qualifies on it. Insulation's floors alone score ~57
    # against this gate's 38 bar with zero production, which put
    # ~1-game players (and 18 zero-value players in the live
    # snapshot) in a category whose name asserts a track record.
    # When the row carries no games evidence at all (the Dec 11
    # prototype rows), a known PPG rank is itself the production
    # evidence. Young players failing the leg fall through to
    # Stash below instead.
    # The track record's arms split by WHEN the evidence is
    # from: current-season games, a current price corroborated
    # by a measured production print, or (prototype rows, which
    # carry no games at all) a known PPG rank -- against the
    # one purely historical arm, a prior starter season. The
    # current-value floor (see _RD_HIST_BOVR_CAP) binds only
    # the historical arm: a track record that is history alone
    # must still be priced like an asset.
    track_current = ((games is not None and games >= 4)
                     or ((r.get("value") or 0) >= 150
                         and (r.get("ppg") or 0) > 0)
                     or (games is None and pr_known))
    track = (track_current
             or (seasons >= 1 and r["_bovr"] <= _RD_HIST_BOVR_CAP))
    # The proven-producer rescue (Dec 2026 audit): the best-of
    # ceiling below keeps core-asset prices out of a depth
    # label, but it has no exception for a proven producer whose
    # price is high because he IS a producer and whose current
    # season is an injury sample -- a prior season in the top
    # quartile at his position, and this year he missed at least
    # as many games as he played. The classifier does not judge
    # injury samples at face value anywhere else (the pedigree
    # bust void, the healthy-sample substitutions, the decline
    # test's rescue), and without this arm he falls through
    # every starter tier into Stash, a lottery-ticket label
    # (the Achane shape: RB5 in PPG last season, 3 games this
    # year, price still top-10 at RB). Proven usable production
    # is exactly what this tier names, so it is his floor. The
    # rescue cannot fire on a played-through collapse (games >
    # missed), on an unproven player (no prior top-quartile
    # season on record), or past the tier's own legs below.
    rescue = (seasons >= 1 and missed >= 3 and games is not None
              and games <= missed
              and (r.get("_pri_pct") or 0) >= _RISE_PRIOR_PCT)
    # The proven-producer fall-through (Kaedon ruling, Dec
    # 2026): the price ceiling also strands a proven producer
    # whose CURRENT production is still starter-level but who
    # is blocked from every tier above -- short of
    # Centerpiece's tighter production band, and vetoed out of
    # Locked-In Starter by a decline read his current level
    # does not justify (the Wilson shape: a top-quartile prior
    # season, current PPG rank 25 at WR -- inside the starter
    # band of 42, outside Centerpiece's 18 -- a top-20 overall
    # price, and the decline veto active at that rank). A
    # top-quartile prior season plus current starter-band
    # production is a track record at a usable level, which is
    # this tier's whole claim: the ceiling waives. It cannot
    # fire on an unproven player (no top-quartile prior season
    # on record) or on production outside the starter band,
    # and the tier's own legs below still apply.
    rd_proven = ((r.get("_pri_pct") or 0) >= _RISE_PRIOR_PCT
                 and pr_known and pr <= _LIS_STARTER_BAND[pos])
    if ins >= 38 and not buried and (
            r["_bovr"] > 40 or rescue or rd_proven) and (
            (vr <= 50 and track and (not pr_known or pr <= 75))
            or (vr <= 75 and pr_known and pr <= 55
                and games is not None and games >= 6)):
        # The second leg is the production override: the vr <= 50
        # cliff dumped verified producers (a WR51 at 9.7 PPG missed
        # by one spot) into Roster Fringe alongside zero-value
        # players. Production-verified depth reaches to vr 75.
        # The main leg's PPG-rank ceiling is the definition
        # audit's usability line (Dec 2026): "dependable, usable
        # depth" cannot describe a player ranked beyond 75th at
        # his position in PPG (the 1.0-PPG TE shape: a pedigree
        # price with no usable production). He falls through to
        # Stash, whose definition is exactly a pedigree price
        # waiting on a role. Unknown rank (the Dart shape) is
        # not penalized; the track leg already vetted him.
        # The best-of-rank ceiling is the same audit's price
        # line: the definition says "priced BELOW the starter
        # tiers", and a top-40 overall price is a core-asset
        # price, not depth. (The rookie RB priced 14th overall
        # who first exposed this line is claimed by Centerpiece's
        # pedigree path above since Kaedon's correction; the
        # ceiling still keeps any other core-asset price that
        # falls this far out of a depth label.) Every other
        # member sits at 46 or deeper.
        return "Reliable Depth"
    # The peak floor (see _PEAK_FLOOR_BOVR): nothing above
    # claimed him, and what remains is Stash (a player whose
    # value is all future) or Roster Fringe (a player who
    # never was anything) -- neither can describe a former
    # elite asset in a material fall. Route by the evidence
    # that fell: production past the starter band is a Fading
    # Star; price alone, with production still at a usable
    # level, is a Fading Asset. A recovered player is safe
    # without a guard here: a price that actually recovered
    # fails the fall test above, and a player whose current
    # production earns a tier (Locked-In Starter, Reliable
    # Depth's production override) was claimed before this
    # block -- the floor only ever relabels the fall-through.
    pk_bovr = r.get("peak_bovr")
    if (pk_bovr is not None and pk_bovr <= _PEAK_FLOOR_BOVR
            and not buried
            and r["_bovr"] - pk_bovr >= _PEAK_FLOOR_DROP):
        if pr_known and pr > _LIS_STARTER_BAND[pos]:
            return "Fading Star"
        return "Fading Asset"
    # Stash (Kaedon calibration, Dec 2026): a young player is a
    # stash when SOMETHING real backs the wait -- the old gate
    # (age + a positional rank inside 75) floored every young
    # player at Stash, including names whose only asset was
    # their age-curve insulation, and stranded genuinely
    # backed young players priced past the rank line (the
    # Hunter shape: the #2 pick in his draft, a top-half
    # season on record, priced 87th at his position) in
    # Fringe. The gate is now a set of arms, any one of which
    # is a real claim: a rosterable price at a rosterable rank
    # (the rank arm, now carrying the substance floor -- a
    # rank with no value behind it is the Ewers shape, and
    # Kaedon's bottom-of-board rule is value-based), a real
    # price outright (best-of value in the pool's top ~100
    # points), premium draft capital (a top-10 pick), or a
    # top-half season on record at his position (the better
    # of the current and prior seasons' PPG percentiles --
    # the Noel / Tez Johnson shapes: a real season in the
    # books is a claim even when the current price is thin).
    # A young player with none of the four is Roster Fringe,
    # however the age curve scores his insulation (the
    # Thornton shape: insulation 55 on age alone, a 22nd-
    # percentile best season, no capital, no price).
    best_pct = max(r["_ppg_pct"], r.get("_pri_pct") or 0)
    if age <= 25.5 and (
            (vr <= 75 and (r.get("value") or 0) >= _SUBSTANCE_VALUE_FLOOR)
            or (r.get("value") or 0) >= 100
            or (draft_pick is not None and draft_pick <= 10)
            or best_pct >= 50):
        return "Stash"
    return "Roster Fringe"


def compute_player_categories(rows, *, season_key="2026"):
    """Classify prototype-shaped player rows into value categories.

    Each row carries the feature fields the gates read (name, position,
    team, age, value, value_rank, ppg, ppg_rank, ppg26_h, ppg_pri_h,
    games_h, games_pri_h, ppg_decay_h, snap_h, snap_pri_h, roleq_pct,
    depth_order,
    depth_inj, starter_seasons_prior, chg90, chg180, off_peak,
    fam_decay_n, inj_detail, peak_bovr) plus value_sf for the best-of rank. Returns one dict
    per row: {id, name, position, team, category, insulation}.
    """
    rows = [dict(r) for r in rows]
    bypos = {}
    for r in rows:
        bypos.setdefault(r["position"], []).append(r)
    s1 = sorted(rows, key=lambda x: -(x.get("value") or 0))
    for i, r in enumerate(s1):
        r["_ovr1"] = i + 1
    s2 = sorted(rows, key=lambda x: -(x.get("value_sf") or 0))
    for i, r in enumerate(s2):
        r["_ovrsf"] = i + 1
    for r in rows:
        r["_bovr"] = min(r["_ovr1"], r["_ovrsf"])
    for pos, lst in bypos.items():
        s = sorted(lst, key=lambda x: -(x.get("ppg") or 0))
        for i, r in enumerate(s):
            r["_ppg_pct"] = 100 * (1 - i / max(1, len(s) - 1))
        # The healthy rank / percentile exists only on a sample
        # that clears the healthy floor (see _HEALTHY_MIN_GAMES):
        # a 1-2 game healthy sample is a mirage, not a level, and
        # every substitution the gates make reads this rank.
        sh = sorted([x for x in lst if x.get("ppg26_h")
                     and _healthy_sample_ok(x)],
                    key=lambda x: -x["ppg26_h"])
        for i, x in enumerate(sh):
            x["_hppg_rank"] = i + 1
            x["_hppg_pct"] = 100 * (1 - i / max(1, len(sh) - 1))
        # Prior-season level: rank / percentile of the prior
        # season's healthy-sample PPG (ppg_pri_h, plumbed from
        # run_pool by _production_rows; the same quantity
        # value_profiles ranks as prod_rank_pri_h over its pool).
        # On the Rise's consistency read uses it to tell a first
        # breakout from a proven producer. Rows carrying no
        # ppg_pri_h (the Dec 11 prototype rows) read as unknown.
        sp = sorted([x for x in lst if x.get("ppg_pri_h")],
                    key=lambda x: -x["ppg_pri_h"])
        for i, x in enumerate(sp):
            x["_pri_rank"] = i + 1
            x["_pri_pct"] = 100 * (1 - i / max(1, len(sp) - 1))
    # The split-lead role read of the prior season (see the
    # Lever A block in _assign_category): for a row whose prior
    # season was a split-lead season (pri_split_lead, plumbed
    # from the tenure count), scale his prior healthy PPG to
    # the outright starter snap line and percentile the scaled
    # figure against the pool's ACTUAL prior PPGs -- the
    # counterfactual "same per-snap production, a normal
    # lead's share", with everyone else's season held fixed.
    for pos, lst in bypos.items():
        raw_vals = sorted((x["ppg_pri_h"] for x in lst
                           if x.get("ppg_pri_h")), reverse=True)
        n = len(raw_vals)
        thr = _STARTER_SNAP_QB if pos == "QB" else _STARTER_SNAP
        for x in lst:
            if not x.get("pri_split_lead"):
                continue
            ppg, snap = x.get("ppg_pri_h"), x.get("snap_pri_h")
            if ppg is None or not snap or snap >= thr or n <= 1:
                continue
            adj = ppg * min(thr / snap, _PRI_ROLE_FACTOR_CAP)
            i = sum(1 for v in raw_vals if v > adj)
            x["_pri_pct_role"] = 100 * (1 - i / max(1, n - 1))
    for r in rows:
        r.setdefault("_hppg_rank", None)
        r.setdefault("_hppg_pct", None)
        r.setdefault("_pri_rank", None)
        r.setdefault("_pri_pct", None)
        r.setdefault("_pri_pct_role", None)
    # Next Man Up leg, position-general (Dec 2026 audit): the #2 by
    # value at his position on his team, behind a #1 whose positional
    # value rank is top-10. The old leg evaluated RBs only, so no
    # WR/TE could ever carry the label (a TE2 behind the TE1 is the
    # same one-injury-away profile as an RB2 behind a top-10 back),
    # and it sorted on the classifier's raw pool values, which let
    # zero-value and even teamless backs win the leg. Teamless rows
    # never group, so they can never be flagged.
    by_team_pos = {}
    for r in rows:
        if r.get("team"):
            by_team_pos.setdefault((r["position"], r["team"]),
                                   []).append(r)
    for lst in by_team_pos.values():
        lst.sort(key=lambda x: -(x.get("value") or 0))
        if len(lst) > 1 and (lst[0].get("value_rank") or 999) <= 10:
            lst[1]["_nmu_behind_elite"] = True
    for r in rows:
        r.setdefault("_nmu_behind_elite", False)
    for r in rows:
        a = _age_score(r["position"], r["age"])
        ten = min(100, 45 + 18 * (r.get("starter_seasons_prior") or 0))
        # The PPG leg makes the same healthy substitution every
        # sibling gate makes (Dec 2026 error hunt): on an
        # injury-shortened sample (missed >= 3) the healthy-sample
        # percentile stands beside the raw one and the better
        # read carries -- this leg was the one production read in
        # the system that never substituted, charging a star's
        # insulation for the games he missed (the Lamar shape:
        # raw percentile 70.5, healthy 85.5). The substitution is
        # safe against mirages because the healthy percentile
        # itself now carries the _HEALTHY_MIN_GAMES floor: a
        # 1-game healthy sample has no percentile to substitute.
        ppg_leg = r["_ppg_pct"]
        missed = len((((r.get("inj_detail") or {}).get(season_key) or {})
                      .get("missed")) or [])
        if missed >= 3 and r.get("_hppg_pct") is not None:
            ppg_leg = max(ppg_leg, r["_hppg_pct"])
        # The stability leg reads a 180-day window (chg180 and
        # the off-peak peak). A value series shorter than the
        # window cannot measure it: chg180 comes back None --
        # which the raw formula reads as zero change -- and the
        # peak is only the short series' peak, which manufactured
        # the short-history cohort (a class of veterans re-added
        # to the value model on 2026-10-20: ~25 of them sat at a
        # flat stab 100 on < 180 days of history). Unknown is
        # not perfect: on a measured short history the leg does
        # not speak at all (stab stays None and the composite
        # below excludes it).
        hist = r.get("hist_days")
        stab = None
        if hist is None or hist >= 180:
            off = r.get("off_peak") or 0
            chg = r.get("chg180") or 0
            # Injury adjustment: the fraction of a documented
            # spell's value drop that the injury accounts for
            # (val_inj_frac, graduated in build_features from the
            # pre-spell picture) is not instability -- it is the
            # absence, and security is judged on what he does when
            # he plays. Undoing that fraction of the spell move
            # from the current value measures both reads against
            # the pre-spell level, rolled forward by his
            # post-return performance. The adjustment can only
            # relieve a penalty, never create a bonus: both reads
            # cap at 0, and a positive read is left alone.
            _inj = r.get("val_inj_drop")
            _frac = r.get("val_inj_frac") or 0
            if _inj is not None and _inj < 0 and _frac > 0:
                _f = 1.0 + _inj * _frac / 100.0
                if _f > 0:
                    if off < 0:
                        off = min(0.0, 100.0 * ((1.0 + off / 100.0)
                                                / _f - 1.0))
                    if chg < 0:
                        chg = min(0.0, 100.0 * ((1.0 + chg / 100.0)
                                                / _f - 1.0))
            stab = max(0, min(100, 100 + off * 1.6 + chg * 0.15))
        # Missing role quality reads UNKNOWN, never a fabricated
        # number (same hunt): the composite used to invent a flat
        # 40 -- a below-median role score -- for every player with
        # no measured role (95 players in the live pool), and a
        # measured 0.0 was silently upgraded to that same 40 by
        # the `or`. The composite is a weighted mean over the
        # legs that can speak: an unmeasured leg (role quality
        # here, stability on a short history above) is excluded
        # and the remaining weights renormalize onto what is
        # actually measured -- the short-history exclusion is
        # exactly this pattern with only the stability leg
        # missing (weights summing to 0.85). A measured role,
        # even a 0, is data and counts as itself.
        legs = [(0.30, a), (0.25, ppg_leg), (0.20, r.get("roleq_pct")),
                (0.15, stab), (0.10, ten)]
        known = [(w, v) for w, v in legs if v is not None]
        r["_ins"] = (sum(w * v for w, v in known)
                     / sum(w for w, _v in known))
    assigned = [_assign_category(r, season_key) for r in rows]
    # Blue Chip's quarterback cap (see _BC_QB_CAP): when more
    # quarterbacks pass every Blue Chip leg than the tier
    # holds, the lowest-priced of them (best-of rank, the
    # tier's own ordering; insulation, then name, as
    # tiebreaks) are re-read with the tier blocked and fall
    # through to the next category their full profile earns.
    bc_qbs = [i for i, r in enumerate(rows)
              if r["position"] == "QB" and assigned[i] == "Blue Chip"]
    if len(bc_qbs) > _BC_QB_CAP:
        bc_qbs.sort(key=lambda i: (rows[i]["_bovr"], -rows[i]["_ins"],
                                   rows[i]["name"]))
        for i in bc_qbs[_BC_QB_CAP:]:
            rows[i]["_bc_blocked"] = True
            assigned[i] = _assign_category(rows[i], season_key)
    return [
        {"id": r.get("id"), "name": r["name"], "position": r["position"],
         "team": r.get("team"),
         "category": assigned[k],
         "insulation": round(r["_ins"], 1)}
        for k, r in enumerate(rows)
    ]


# ------------------------------------------------------- picks

def pick_display_name(pick_id):
    """'2027_1_early' -> '2027 1st (Early)'; '2027_1_01' -> '2027 1.01'.
    Mirrors the league-players payload builder's pick naming."""
    parts = str(pick_id).split("_")
    if len(parts) >= 3:
        yr, rnd_s, third = parts[0], parts[1], "_".join(parts[2:])
        try:
            rnd = int(rnd_s)
            sfx = {1: "st", 2: "nd", 3: "rd"}.get(rnd, "th")
            bkt = {"early": "Early", "mid": "Mid", "late": "Late"}.get(
                third.lower())
            if bkt:
                return f"{yr} {rnd}{sfx} ({bkt})"
            return f"{yr} {rnd}.{int(third):02d}"
        except (ValueError, TypeError):
            return str(pick_id).replace("_", " ")
    return str(pick_id).replace("_", " ")


def pick_id_from_name(name):
    """'2027 1st (Early)' -> '2027_1_early'; '2027 1.01' -> '2027_1_01'.
    Inverse of pick_display_name, for pick rows that carry only the
    display name."""
    import re

    m = re.match(r"^(\d{4})\s+(\d+)(?:st|nd|rd|th)\s+\((Early|Mid|Late)\)$",
                 str(name or "").strip())
    if m:
        return f"{m.group(1)}_{m.group(2)}_{m.group(3).lower()}"
    m = re.match(r"^(\d{4})\s+(\d+)\.(\d+)$", str(name or "").strip())
    if m:
        return f"{m.group(1)}_{m.group(2)}_{int(m.group(3)):02d}"
    return None


def parse_pick_id(pick_id):
    """Pick id -> (year, round, bucket) with bucket in Early/Mid/Late,
    or None when the id is not a draft pick. Numeric slots map to
    buckets by 12-team thirds (1-4 Early, 5-8 Mid, 9+ Late); a generic
    round pick (no slot) reads as Mid."""
    parts = str(pick_id or "").split("_")
    if len(parts) < 2:
        return None
    try:
        year = int(parts[0])
        rnd = int(parts[1])
    except (ValueError, TypeError):
        return None
    if len(parts) < 3:
        return year, rnd, "Mid"
    third = parts[2].lower()
    if third in ("early", "mid", "late"):
        return year, rnd, third.capitalize()
    try:
        slot = int(third)
    except (ValueError, TypeError):
        return None
    return year, rnd, ("Early" if slot <= 4 else "Mid" if slot <= 8
                       else "Late")


def _pick_band_floors(players):
    """Value floors for the pick bands, read off this run's
    classified players: {rung: floor} for the rungs a pick can hold
    (Blue Chip, Centerpiece, Next Wave, Stash).

    Blue Chip / Centerpiece floors are the cheapest member's 1QB
    price -- the basis the pick table is built on and the category
    pages display. Next Wave's floor is the cheapest member's
    best-of price: the rung's cheapest member on 1QB is a
    quarterback whose 1QB price this classifier never reads alone
    (every player leg runs on best-of ranks), so a pick earns the
    rung only at the cheapest member's real, best-of price. The
    Stash floor is the average best-of price of Stash players: a
    pick worth at least the average Stash asset is one. A rung with
    no members in the run is unreachable (+inf).
    """
    by_cat = {}
    for p in players or []:
        by_cat.setdefault(p.get("category"), []).append(
            (p.get("value") or 0, p.get("value_sf") or 0))
    inf = float("inf")

    def _min_1qb(cat):
        return min((v1 for v1, _vsf in by_cat.get(cat) or []),
                   default=inf)

    def _min_best_of(cat):
        return min((max(v1, vsf) for v1, vsf in by_cat.get(cat) or []),
                   default=inf)

    def _mean_best_of(cat):
        vals = [max(v1, vsf) for v1, vsf in by_cat.get(cat) or []]
        return sum(vals) / len(vals) if vals else inf

    return {
        "Blue Chip": _min_1qb("Blue Chip"),
        "Centerpiece": _min_1qb("Centerpiece"),
        "Next Wave": _min_best_of("Next Wave"),
        "Stash": _mean_best_of("Stash"),
    }


def compute_pick_categories(picks, players):
    """Classify draft picks by the value band their price earns
    against this snapshot's classified players.

    picks: [{id, name, value, sf_value}]. players: the same run's
    classified players, each carrying {category, value, value_sf}.
    A pick takes the highest rung whose floor (see _pick_band_floors)
    its best-of price clears; below the Stash floor it is Roster
    Fringe. Read against the rungs in ladder order, the banding is
    price-monotone by construction, with one ruled exception: the
    round-1 floor (Kaedon, 2026-12-21) -- a first-round pick never
    sits below Next Wave, whatever its price. The floor is
    one-directional: there is no round-based ceiling, so a 2nd or
    3rd still bands as high as its price earns (pick value depends
    on the draft class). Returns [{id, name, category}].
    """
    floors = _pick_band_floors(players)
    out = []
    for p in picks or []:
        pid = str(p.get("id") or pick_id_from_name(p.get("name")) or "")
        parsed = parse_pick_id(pid)
        if parsed is None:
            continue
        price = max(p.get("value") or 0, p.get("sf_value") or 0)
        category = "Roster Fringe"
        for rung in ("Blue Chip", "Centerpiece", "Next Wave", "Stash"):
            if price >= floors[rung]:
                category = rung
                break
        if parsed[1] == 1 and category in ("Stash", "Roster Fringe"):
            category = "Next Wave"
        out.append({"id": pid, "name": p.get("name") or pick_display_name(pid),
                    "category": category})
    return out


# ------------------------------------------------------- production adapter
# The classified pool: the top 500 players by dynasty value (Kaedon
# ruling, 2026-12-16). The first live snapshot classified the full
# ~1,275-player 1QB pool and the gates' percentile denominators moved
# under them (a mid-tier back's PPG percentile is read against every
# rostered back in the bigger pool), ballooning Centerpiece and
# shifting every boundary; the gates are tuned on a bounded pool of
# dynasty-relevant assets.
POOL_SIZE = 500

# The value floor (Dec 2026 audit): a player enters the classified
# pool only if his calibrated value -- the number the site serves --
# reaches this in at least one format (1QB or SF). Pool entry
# otherwise tests raw model values at full float precision, so a
# raw 0.03 admitted players whose served value is 0.0; 234 of the
# 495 players in the Dec 17 live snapshot carried a displayed
# value of 0, and the zero-value tail actively corrupted other
# categories (both bad On the Rise labels, 4 of 5 Next Man Up
# labels, 18 Reliable Depth labels, 2 Final Window labels).
POOL_MIN_VALUE = 10.0


def _is_starter_season(position, games, share_in_played, primary_games):
    """One prior season's starter test, read on the games he played.

    The bar is the established one (snap share >= 85 for QBs, >= 55
    for everyone else) but the share is measured over the games he
    appeared in: a season is not erased by the games he missed. The
    games floor is low (4, a quarter season) and exists only to
    keep a handful of fill-in appearances from counting -- a season
    an injury cut to 5-7 games still counts when he was the starter
    in the games he played (McCaffrey 2021/2024, Daniels 2025,
    Wilson 2025). The QB arm is the takeover case: a QB who was his
    team's primary (a majority of team snaps in a game -- the starts
    proxy; no starts column is stored anywhere) in 8+ games was the
    starter that season even when blowout rests and a relief debut
    hold his share under 85 (Maye 2024: 12 primary games, share
    81.5 -- the old full-season read counted that season as
    nothing, permanently)."""
    if not games or share_in_played is None:
        return False
    thr = 85 if position == "QB" else 55
    if games >= 4 and share_in_played >= thr:
        return True
    return (position == "QB" and (primary_games or 0) >= 8
            and share_in_played >= 65)


def _group_lead_seasons(adv_rows, team_rows, positions_by_id,
                        cur_season, counted_seasons):
    """(extra_counts, split_lead_prior): the group-lead path of
    the career tenure count, layered over the outright engine
    in _career_starter_detail. Pure: newest-first
    advanced-metrics rows (player_id, season, position,
    snap_share, games, total_touches, total_targets) for EVERY
    player, modal-team rows (player_id, season, team), and the
    set of (player_id, season) the outright paths already
    counted.

    A season the outright read missed still counts when the
    player was his team's primary option at the position while
    active: the top snap share OR the top per-game opportunity
    (touches for RBs, targets for WR/TE) in his (team,
    position, season) group, among teammates with a real
    sample (4+ games), in a season he actually played (8+
    games) at a primary option's floor share (35%). The modern
    committee lead plays 46-54% of the snaps; a flat share line
    read his seasons as a backup's (Walker counted 1 of 4,
    Cook 1 of 4, Javonte 1 of 5), and every seasons-gated read
    downstream (the sustained-print corroboration, Final
    Window's tenure gate, Fading Star's, Blue Chip's realized
    leg, the insulation tenure leg) inherited the fiction.
    split_lead_prior holds the players whose PRIOR season
    (cur_season - 1) counted by this path: the split-lead
    seasons the corroboration's role read judges relative to
    the role (see _assign_category). A season in which he was
    beaten out for the lead (Hubbard's 2025, Dowdle ahead of
    him on snaps and touches alike) counts by neither path
    and earns no role read."""
    from collections import defaultdict

    from dashboard_services.value_profiles import fnum

    cur = int(cur_season)
    team_of = {}
    for row in team_rows:
        pid = str(row.get("player_id") or "")
        season = row.get("season")
        if pid and season is not None and row.get("team"):
            team_of[(pid, int(season))] = row["team"]
    share, meta = {}, {}
    for row in adv_rows:
        pid = str(row.get("player_id") or "")
        season = row.get("season")
        if not pid or season is None:
            continue
        key = (pid, int(season))
        if key in share:
            continue  # newest snapshot per (player, season) wins
        v = fnum(row.get("snap_share"))
        if v is None:
            continue
        share[key] = v * 100 if v <= 1.5 else v
        meta[key] = {"position": row.get("position"),
                     "games": fnum(row.get("games")),
                     "touches": fnum(row.get("total_touches")),
                     "targets": fnum(row.get("total_targets"))}
    groups = defaultdict(list)
    for (pid, season) in share:
        team = team_of.get((pid, season))
        pos = meta[(pid, season)]["position"]
        if team and pos:
            groups[(team, pos, season)].append(pid)

    def _opp_pg(pid, season):
        m = meta[(pid, season)]
        g = m["games"]
        if not g:
            return None
        if m["position"] == "RB":
            return (m["touches"] or 0) / g
        if m["position"] in ("WR", "TE"):
            return (m["targets"] or 0) / g
        return None

    def _is_lead(pid, season):
        team = team_of.get((pid, season))
        pos = meta[(pid, season)]["position"]
        if not team or not pos:
            return False
        members = [p2 for p2 in groups.get((team, pos, season), [])
                   if (meta[(p2, season)]["games"] or 0)
                   >= _GROUP_LEAD_CONTEST_GAMES]
        if not members:
            return False
        mine = share[(pid, season)]
        if all(mine >= share[(p2, season)] - 1e-9 for p2 in members):
            return True
        my_opp = _opp_pg(pid, season)
        if my_opp is not None:
            vals = [_opp_pg(p2, season) for p2 in members]
            if all(v is None or my_opp >= v - 1e-9 for v in vals):
                return True
        return False

    extra, split_prior = {}, {}
    for (pid, season), v in share.items():
        if pid not in positions_by_id or (pid, season) in counted_seasons:
            continue
        games = meta[(pid, season)]["games"]
        if (games is not None and games >= _GROUP_LEAD_MIN_GAMES
                and v >= _GROUP_LEAD_MIN_SHARE
                and _is_lead(pid, season)):
            extra[pid] = extra.get(pid, 0) + 1
            if season == cur - 1:
                split_prior[pid] = True
    return extra, split_prior


def _career_starter_detail(cur_season, positions_by_id):
    """({player_id: prior starter seasons}, {player_id: True for
    a split-lead prior season}) over EVERY stored season before
    cur_season.

    The outright count reads prior seasons on the games he
    played (player_weekly_metrics aggregates: games, share of
    team snaps in those games, primary-QB games; see
    _is_starter_season), with the newest advanced-metrics
    snapshot's season snap_share as the fallback for seasons
    with no usable weekly snap data (the 2018-19 snap columns
    are zero-filled). The previous read -- the advanced season
    share against the same bar -- diluted the share by every
    game he missed (and, for QBs, by the takeover stretch
    itself), so injury and takeover seasons silently never
    counted: a QB who missed 3+ games could not reach an 85
    full-season share at any per-game share, and Maye's
    12-start rookie season read 80.5 and counted for nothing.
    The group-lead path (_group_lead_seasons) then credits the
    split-lead seasons a share line cannot see at any
    denominator; it needs every player's season line (a lead
    is a fact about the whole room, teammates outside the
    classified pool included) and the modal team per (player,
    season) from player_week_team, the only stored source that
    knows who a player played FOR in a past season (the
    advanced rows' own team field is the snapshot-date team
    and mislabels history). The group-lead queries run under
    their own guard: any failure there leaves the outright
    counts standing.

    run_pool's own starter_seasons_prior cannot be used for the
    category gates: _production_raw loads trend metrics for the
    prior/current seasons only, so the count caps at 1, Final
    Window's >= 3 tenure gate can never fire, Fading Star's >= 2 is
    nearly dead, and Blue Chip's realized-ceiling leg degrades. The
    prototype's rows carried true career counts because it read the
    trend endpoint, which serves all stored seasons. Fails open to
    ({}, {}) (rows then keep the run_pool count)."""
    from dashboard_services.db import get_conn
    from dashboard_services.value_profiles import fnum

    if not positions_by_id:
        return {}, {}
    pids = list(positions_by_id)
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT player_id, season, COUNT(*) AS games,
                           SUM(snaps) AS snaps_sum,
                           SUM(team_snaps) AS team_snaps_sum,
                           SUM(CASE WHEN snap_pct >= 50 THEN 1 ELSE 0 END)
                               AS primary_games
                    FROM player_weekly_metrics
                    WHERE player_id = ANY(%s)
                      AND season IS NOT NULL AND season < %s
                      AND team_snaps IS NOT NULL
                    GROUP BY player_id, season
                    """,
                    (pids, int(cur_season)),
                )
                weekly = cur.fetchall()
                cur.execute(
                    """
                    SELECT player_id, season, snap_share
                    FROM player_advanced_metrics
                    WHERE player_id = ANY(%s)
                      AND season IS NOT NULL AND season < %s
                      AND snap_share IS NOT NULL
                    ORDER BY player_id, season, as_of_date DESC
                    """,
                    (pids, int(cur_season)),
                )
                fetched = cur.fetchall()
    except Exception:
        return {}, {}
    played = {}
    for row in weekly:
        row = dict(row)
        pid = str(row.get("player_id") or "")
        season = row.get("season")
        sn = fnum(row.get("snaps_sum"))
        ts = fnum(row.get("team_snaps_sum"))
        if not pid or season is None or not ts or not sn:
            continue  # zero-filled snap data: the fallback decides
        played[(pid, season)] = (int(row.get("games") or 0),
                                 100.0 * sn / ts,
                                 int(row.get("primary_games") or 0))
    share = {}
    for row in fetched:
        row = dict(row)
        pid = str(row.get("player_id") or "")
        season = row.get("season")
        if not pid or season is None or (pid, season) in share:
            continue  # newest snapshot per (player, season) wins
        share[(pid, season)] = fnum(row.get("snap_share"))
    counts, counted_seasons = {}, set()
    for (pid, season), (games, share_played, primary) in played.items():
        if _is_starter_season(positions_by_id.get(pid), games,
                              share_played, primary):
            counts[pid] = counts.get(pid, 0) + 1
            counted_seasons.add((pid, int(season)))
    for (pid, season), v in share.items():
        if (pid, season) in played or v is None:
            continue
        thr = 85 if positions_by_id.get(pid) == "QB" else 55
        if (v * 100 if v <= 1.5 else v) >= thr:
            counts[pid] = counts.get(pid, 0) + 1
            counted_seasons.add((pid, int(season)))
    split_prior = {}
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT player_id, season, position, snap_share,
                           games, total_touches, total_targets
                    FROM player_advanced_metrics
                    WHERE season IS NOT NULL AND season < %s
                      AND snap_share IS NOT NULL
                    ORDER BY player_id, season, as_of_date DESC
                    """,
                    (int(cur_season),),
                )
                adv_rows = [dict(r) for r in cur.fetchall()]
                cur.execute(
                    """
                    SELECT player_id, season, team FROM (
                        SELECT player_id, season, team,
                               ROW_NUMBER() OVER (
                                   PARTITION BY player_id, season
                                   ORDER BY COUNT(*) DESC, team) AS rn
                        FROM player_week_team
                        WHERE season IS NOT NULL AND season < %s
                          AND team IS NOT NULL
                        GROUP BY player_id, season, team
                    ) t WHERE rn = 1
                    """,
                    (int(cur_season),),
                )
                team_rows = [dict(r) for r in cur.fetchall()]
        extra, split_prior = _group_lead_seasons(
            adv_rows, team_rows, positions_by_id, cur_season,
            counted_seasons)
        for pid, n in extra.items():
            counts[pid] = counts.get(pid, 0) + n
    except Exception:
        split_prior = {}
    return counts, split_prior


def _career_starter_seasons(cur_season, positions_by_id):
    """{player_id: prior starter seasons} -- the counts half of
    _career_starter_detail, kept as the seam the loader tests
    pin."""
    counts, _split = _career_starter_detail(cur_season,
                                            positions_by_id)
    return counts

def _production_rows():
    """Feature rows for the classified pool from the value-profiles
    plumbing: run_pool over the top-POOL_SIZE slice of the 1QB pool
    (by dynasty value), each row carrying its SF value for the
    best-of rank, ppg26_h mapped from the run's healthy-sample PPG,
    and starter_seasons_prior replaced by the career count. Rows
    missing age or value cannot be classified honestly and are
    skipped (counted)."""
    from dashboard_services import value_profiles as vp

    pools, payloads, raw, inj_data, seasons = vp.build_production_inputs()
    sf_map = vp._sf_current_values()
    pool = sorted(pools["1qb"],
                  key=lambda r: -(r.get("value") or 0))[:POOL_SIZE]
    # The floor is applied BEFORE run_pool, so run_pool's ranks and
    # percentiles -- and every leg in this classifier -- are computed
    # over the floored pool only.
    pool = [r for r in pool
            if max(r.get("value") or 0,
                   (sf_map.get(str(r.get("id"))) or {}).get("value_sf")
                   or 0) >= POOL_MIN_VALUE]
    results, _coverage, _latest = vp.run_pool(
        pool, payloads["1qb"], raw, inj_data, value_key="value_1qb")
    career, split_lead_prior = _career_starter_detail(
        seasons[1], {str(r.get("id")): r.get("position")
                     for r in results or []})
    rows = []
    skipped = 0
    for r in results or []:
        if r.get("age") is None or r.get("value") is None:
            skipped += 1
            continue
        row = dict(r)
        row["ppg26_h"] = r.get("ppg_cur_h")
        row["value_sf"] = (sf_map.get(str(r.get("id"))) or {}).get("value_sf")
        # The payload's PPG games: the Reliable Depth track-record
        # and production-override legs read real games evidence,
        # which run_pool's result rows do not carry.
        row["ppg_games"] = (payloads["1qb"].get(str(r.get("id")))
                            or {}).get("ppg_games")
        # The performance-decline test's inputs (healthy-sample PPG
        # decay vs the prior season, and the established level the
        # Fading Star peak leg reads), both carried by run_pool's
        # result rows but not previously plumbed through.
        row["ppg_decay_h"] = r.get("ppg_decay_h")
        row["ppg_pri_h"] = r.get("ppg_pri_h")
        row["est_level"] = r.get("est_level")
        # The peak floor's input (see _PEAK_FLOOR_BOVR): the
        # best-of overall value rank the player reached at any
        # sampled date in his stored history, built by
        # build_features alongside the positional rank windows.
        row["peak_bovr"] = r.get("peak_bovr")
        # The insulation stability leg's inputs: the injury-spell
        # decomposition of his value path (spell-window drop,
        # post-return change, and the graduated fraction of the
        # spell drop the injury accounts for) and the length of
        # his value history, which decides whether the leg's
        # 180-day window is measurable at all.
        row["val_inj_drop"] = r.get("val_inj_drop")
        row["val_post_chg"] = r.get("val_post_chg")
        row["val_inj_frac"] = r.get("val_inj_frac")
        row["hist_days"] = r.get("hist_days")
        # The decline test's injury guard (see _perf_declining):
        # run_pool's verdict that this player's price slide is
        # explained by a documented injury spell.
        row["val_inj_explained"] = r.get("val_inj_explained")
        # Whether the prior season was a split-lead season (the
        # tenure count's group-lead path): the corroboration's
        # role read in _assign_category keys on it.
        row["pri_split_lead"] = str(r.get("id")) in split_lead_prior
        if str(r.get("id")) in career:
            row["starter_seasons_prior"] = career[str(r.get("id"))]
        rows.append(row)
    # One source of truth for age (Dec 2026 audit): the gates must
    # read the same age the site displays. The stored player_values
    # age can sit a season behind the displayed age (which the app
    # computes from the player's birthday at request time), which
    # put players in age-capped categories their displayed age
    # already exceeded. Recompute from the birthday, exactly as
    # the payload does (age_from_bday, falling back to the stored
    # age), so a snapshot's gates and the page agree as of the
    # snapshot date.
    try:
        from dashboard_services.service import age_from_bday
        from utils.utils import load_players_index

        players_index = load_players_index() or {}
        for row in rows:
            pdata = players_index.get(str(row.get("id"))) or {}
            if pdata.get("bDay"):
                fresh = age_from_bday(pdata["bDay"])
                if fresh is not None:
                    row["age"] = fresh
    except Exception:
        pass
    # Depth-chart standing for the build-around tiers' starter
    # gate (see _lost_his_job): the Sleeper players feed behind
    # get_nfl_players carries depth_chart_order and the current
    # injury designation per player. Attached here, beside the
    # age recompute, in the same fail-open shape: when the feed
    # is unavailable the rows keep no depth fields and the gate
    # reads unknown, never "benched".
    try:
        from dashboard_services.api import get_nfl_players

        sleeper = get_nfl_players() or {}
        for row in rows:
            pdata = sleeper.get(str(row.get("id"))) or {}
            order = pdata.get("depth_chart_order")
            try:
                order = int(order) if order is not None else None
            except (TypeError, ValueError):
                order = None
            row["depth_order"] = order if order and order > 0 else None
            row["depth_inj"] = pdata.get("injury_status") or None
    except Exception:
        pass
    return rows, str(seasons[1]), skipped


def _production_picks():
    """Live pick assets from the pick value table (both formats),
    dead picks (draft already happened) excluded."""
    from dashboard_services.picks import is_dead_pick, load_pick_value_table

    table_1qb = load_pick_value_table(is_sf=False) or {}
    table_sf = load_pick_value_table(is_sf=True) or {}
    out = []
    for pid in sorted(set(table_1qb) | set(table_sf)):
        if is_dead_pick(pid):
            continue
        v = float(table_1qb.get(pid) or 0)
        vsf = float(table_sf.get(pid) or 0)
        if v <= 0 and vsf <= 0:
            continue
        out.append({"id": pid, "name": pick_display_name(pid),
                    "value": v, "sf_value": vsf})
    return out


def compute_value_categories(store=True):
    """Full monthly snapshot run. Returns a summary dict for the
    cron log line: {snapshot_date, players, picks, skipped}."""
    rows, season_key, skipped = _production_rows()
    players = compute_player_categories(rows, season_key=season_key)
    # The pick bands read the classified players' prices; the
    # classifier's output rows are in input order, so zip the
    # source rows' values back on for compute_pick_categories.
    banded = [dict(p, value=r.get("value"), value_sf=r.get("value_sf"))
              for p, r in zip(players, rows)]
    picks = compute_pick_categories(_production_picks(), banded)
    snapshot_date = date.today().isoformat()
    if store:
        store_value_categories(players, picks, snapshot_date)
    return {"snapshot_date": snapshot_date, "players": len(players),
            "picks": len(picks), "skipped": skipped}


# ------------------------------------------------------- storage
_CATEGORIES_TABLE = "player_value_categories"
_CACHE_TTL = 300.0
_CATEGORIES_CACHE = {"data": None, "ts": 0.0}


def init_value_categories_db():
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS player_value_categories (
                    asset_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    category TEXT NOT NULL,
                    insulation DOUBLE PRECISION,
                    snapshot_date DATE NOT NULL,
                    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
        conn.commit()


def store_value_categories(players, picks, snapshot_date):
    """Persist one snapshot. Replaces the table contents atomically
    (delete + insert in one transaction), stamped with the snapshot
    date, so the read path always serves exactly one frozen snapshot."""
    from dashboard_services.db import get_conn

    init_value_categories_db()
    rows = []
    for p in players or []:
        if p.get("id") is None:
            continue
        rows.append((str(p["id"]), "player", p["category"],
                     p.get("insulation"), snapshot_date))
    for p in picks or []:
        rows.append((str(p["id"]), "pick", p["category"], None,
                     snapshot_date))
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM player_value_categories")
            if rows:
                cur.executemany(
                    """
                    INSERT INTO player_value_categories
                        (asset_id, kind, category, insulation,
                         snapshot_date, computed_at)
                    VALUES (%s, %s, %s, %s, %s, NOW())
                    """,
                    rows,
                )
        conn.commit()
    # Claims freeze (2026-12-28): the table above keeps only the
    # latest snapshot by design; append the same rows to the dated
    # history table so past category claims stay gradable. Separate
    # transaction, best-effort: a history failure never affects the
    # snapshot write or its readers.
    try:
        store_value_categories_history(rows)
    except Exception:
        logger.debug("value categories history write failed",
                     exc_info=True)
    _CATEGORIES_CACHE["data"] = None
    _CATEGORIES_CACHE["ts"] = 0.0
    return len(rows)


_HISTORY_TABLE = "player_value_categories_history"


def init_value_categories_history_db():
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS player_value_categories_history (
                    snapshot_date DATE NOT NULL,
                    asset_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    category TEXT NOT NULL,
                    insulation DOUBLE PRECISION,
                    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (snapshot_date, asset_id)
                )
                """
            )
        conn.commit()


def store_value_categories_history(rows):
    """Append one snapshot's rows (same tuple shape store_value_categories
    builds) to the dated history table. Insert-only; a same-date rerun
    refreshes that date's rows."""
    from dashboard_services.db import get_conn

    init_value_categories_history_db()
    if not rows:
        return 0
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO player_value_categories_history
                    (snapshot_date, asset_id, kind, category, insulation,
                     computed_at)
                VALUES (%s, %s, %s, %s, %s, NOW())
                ON CONFLICT (snapshot_date, asset_id) DO UPDATE SET
                    kind = EXCLUDED.kind,
                    category = EXCLUDED.category,
                    insulation = EXCLUDED.insulation,
                    computed_at = NOW()
                """,
                [(r[4], r[0], r[1], r[2], r[3]) for r in rows],
            )
        conn.commit()
    return len(rows)


def get_value_categories():
    """Load the current snapshot, cached for a few minutes.
    Returns {"snapshot_date": "YYYY-MM-DD",
             "categories": {asset_id: category}}.
    Fails closed to {} when no snapshot exists or on any error: the
    By Category view must never paint an empty or partial
    classification as real."""
    import time as _time

    now = _time.time()
    if (_CATEGORIES_CACHE["data"] is not None
            and (now - _CATEGORIES_CACHE["ts"]) < _CACHE_TTL):
        return _CATEGORIES_CACHE["data"]
    out = {}
    try:
        from dashboard_services.db import get_conn
        init_value_categories_db()
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT asset_id, category, snapshot_date
                    FROM player_value_categories
                    """
                )
                rows = cur.fetchall()
        categories = {}
        snapshot_date = None
        for row in rows:
            # get_conn() cursors use psycopg's dict_row factory.
            row = dict(row)
            categories[str(row.get("asset_id"))] = row.get("category")
            sd = row.get("snapshot_date")
            if sd is not None:
                snapshot_date = sd.isoformat() if hasattr(sd, "isoformat") \
                    else str(sd)
        if categories and snapshot_date:
            out = {"snapshot_date": snapshot_date, "categories": categories}
    except Exception:
        return {}
    _CATEGORIES_CACHE["data"] = out
    _CATEGORIES_CACHE["ts"] = now
    return out
