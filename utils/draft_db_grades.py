"""Persisted grade summaries for the Draft Database corpus.

Two grade families exist on the site and they stay distinct here, exactly
as the live endpoints define them:

(a) At-draft family (GET /api/draft-grades): each pick is graded against
    market ADP. ``adp_diff = pick_no - avg_pick`` (positive = the player
    fell past his ADP, i.e. value). The per-pick letter bands and the
    team-letter averaging below are the endpoint's own ``pick_grade`` /
    ``team_grade`` math (app.py, api_draft_grades). The corpus has no
    pre-draft rosters, so the endpoint's *need* modifier cannot be
    computed at crawl time and is passed as False; the BPA modifier IS
    computed, from the draft's own pick sequence plus the segment ADP
    map (a player drafted later with a better ADP was still available).
    Team grades: for STARTUP drafts the team grade is the Draft Room's
    real 0-100 composite (utils/draft.py ``dr_team_grade_score``:
    Value / Starters / Construction 35/25/40, RB-depth term included)
    whenever the composite's inputs exist in the grader's loaded data
    for that draft -- dynasty values (``values_by_player``), the loaded
    PPG map, positions and the segment ADP map. Pick scores are rebuilt
    with ``compute_pick_score`` from those same inputs (VOR and the PPG
    scale are derived from the draft's own pool; tier/age/momentum are
    not in the corpus and take the pick-score function's own neutral
    fallbacks -- nothing is invented for them). The summary records
    which basis produced the team grades in ``at_draft["basis"]``:
    ``"startup_composite"`` or ``"letter_average"``. Where values are
    missing or cover under half the graded picks, that draft falls back
    to the endpoint's letter average, per draft, and says so in the
    basis. Other draft types keep the letter average.

(b) Performance family: each pick is graded by how the player actually
    performed, via utils/draft_recap.py's ``performance_grade`` -- one
    score (the scarcity-weighted percentile edge of positional finish
    rank versus positional draft rank, with elite-finish floors) from
    which BOTH the per-pick letter and the verdict derive, so the pair
    shown on a board can never contradict. ``delta_pick`` (positional
    draft rank minus positional finish rank, both ranks taken among the
    graded pool at the position in this draft -- the recap's rookie-mode
    "class finish" basis) is kept on each pick for context. When a
    performance grade exists for a pick it replaces the at-draft letter
    in ``per_pick``: the board's letter is then the performance letter.
    Only computed when a PPG map for the draft's season is supplied;
    rookie drafts without performance data carry the note that
    performance grades land after Week 18, mirroring the recap's
    pending state.

    Performance grading only applies when the draft preceded the
    season being graded (a redraft league drafted in August is fairly
    judged on that season). STARTUP drafts are the exception and never
    take the performance family: a startup is drafted for the seasons
    ahead -- a December startup is building for next year -- so judging
    its picks on the season that was already being played when it ran
    grades the wrong thing entirely (a 2027 rookie taken at 2.08 in a
    Dec 2026 startup read as an F Bust off 2026 numbers). Startup picks
    keep the at-draft family: pick versus the segment's startup ADP,
    i.e. the current dynasty market outlook. The gate lives in
    ``build_grade_summary`` itself so every caller (crawler, backfill,
    board rebuild) inherits it.

Summary shape (JSON, stored on draft_adp_drafts.grade_summary):

    {
      "version": GRADE_SUMMARY_VERSION,
      "at_draft": {
        "family": "at_draft",
        "adp_source": "draft_adp segment aggregate",
        "basis": "startup_composite" | "letter_average"   (startup only),
        "team_grades": [{"roster_id", "team", "grade", "score",
                         "graded_picks"}]   (startup composite only),
        "best_draft":  {"roster_id", "team", "grade", "avg_adp_diff",
                        "graded_picks", startup: + "basis",
                        composite: + "score"} | None,
        "biggest_steal": {pick fields + "grade", "adp_diff"} | None,
        "biggest_bust":  {pick fields + "grade", "adp_diff"} | None,
      },
      "performance": {
        "family": "performance",
        "graded_picks": int,
        "biggest_steal": {pick fields + "verdict", "delta_pick"} | None,
        "biggest_bust":  {pick fields + "verdict", "delta_pick"} | None,
      } | None,
      "performance_note": str | None,
      "coverage": {"total": int, "graded": int,
                   "reasons": {reason_code: int}},
      "per_pick": {player_id: {"grade": letter | None,
                               "adp_diff": float | None,
                               "verdict": str | None,
                               "delta_pick": int | None,
                               "score": float | None,
                               "coverage": reason_code}},
    }

    ``grade`` is the at-draft letter until a performance grade exists
    for the pick, at which point it is the performance letter (same
    score as ``verdict``). ``score`` is the performance model's
    percentile edge; None until performance grades exist.

    ``coverage`` (Batch 2B) classifies EVERY pick in ``per_pick`` into
    exactly one bucket, so no pick is ever silently excluded from
    grading: ``graded``, or the reason it has no grade/verdict (see
    COVERAGE_* below). The summary-level ``coverage`` block is the
    per-draft roll-up of the same codes; ``coverage_cube`` aggregates
    blocks across drafts per season/segment. Both fields are additive:
    readers written before 2B ignore them, and summaries persisted
    before 2B simply lack them (the cube reports such drafts as
    uncounted rather than folding them in silently).

Pick fields: player_id, pick_no, round, roster_id, team.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from utils.draft import dr_rookie_team_score
from utils.draft_recap import performance_grade, rank_values

CORE_POSITIONS = ("QB", "RB", "WR", "TE")

ROOKIE_PERF_NOTE = "Performance grades land after Week 18."

#: Summary schema/model version. Version 1 summaries were graded by the
#: pre-rethink model (the recap's raw-delta verdict bands paired with
#: at-draft letters); version 2 is the unified performance model in
#: utils/draft_recap.py (``performance_grade``: return vs cost in
#: positional context, elite-finish floors, one score behind both the
#: letter and the verdict). Version 3 keeps that model but stops
#: applying the performance family to startup drafts (see the module
#: docstring): a startup's picks are graded on the at-draft/market
#: family only, never on the season that was in progress when it ran.
#: Version 4 keeps the v3 model but rescales the at-draft team letter
#: (``team_grade``, the best_draft grade): the per-pick-mean letter
#: moved onto the canonical 0-100 letter anchors shared with the
#: composite scale, so a persisted v3 best_draft letter is on the old
#: scale and must not be served as if it were the new one.
#: Version 5 keeps the v4 model but changes the ROOKIE team score
#: (``best_draft``) from the unweighted mean of per-pick letters to
#: slot-adjusted per-pick efficiency against position curves (see
#: ``ROOKIE_POS_CURVE_SHAPE`` / ``rookie_team_efficiency`` below).
#: Version 6 adds the startup team-grade composite (see the module
#: docstring): startup ``best_draft`` / ``team_grades`` come from
#: ``dr_team_grade_score`` when its inputs were loaded, with the basis
#: recorded per draft. Rebuilds on read carry no dynasty values, so a
#: rebuilt startup summary honestly reports the letter-average basis
#: until the crawler regrades it with values loaded.
#: Version 7 adds the Batch 5B horizon split on the startup composite
#: basis: each composite team grade (and ``best_draft``) also carries
#: ``compete`` (the standard composite, unchanged) and ``outlook``
#: (Value + Construction renormalized 35/40 -> 47/53, Starters
#: excluded; see ``OUTLOOK_SPLIT``). The headline letter and score do
#: not change. Letter-average drafts carry neither field: without
#: values there is no composite to re-read.
#: Version 8 fixes the at-draft family's inputs and bands. Team count
#: is derived from the draft itself (``derive_num_teams``) instead of
#: trusting the league record -- a 14-team draft stored as 10 was
#: graded against 10-team ADP by raw pick number and produced 94 F's
#: on one board. ``pick_grade`` now measures reach in ROUNDS
#: (adp_diff / num_teams) with an elite-asset floor, replacing the
#: raw-pick cliff at -3, and the BPA penalty no longer double-counts
#: the Superflex QB premium in round 1. Graders also record which ADP
#: basis priced the draft (``at_draft["adp_basis"]``): a date-windowed
#: segment (drafts held near the graded draft's own date) when that
#: window is thick enough, else the season aggregate. Two refinements
#: landed inside the same never-merged v8 change, so they carry no
#: version bump of their own (no v8 summary existed anywhere when
#: they landed): the elite floor tiers at A within half a round of
#: ADP, and an offseason startup grades on the NEXT season's segment
#: (``grading_segment_season``), recorded as
#: ``at_draft["adp_segment_season"]``. Two more legs landed in the
#: same v8 change on the same basis: the best-available floor (a
#: pick that took the best player still on the board floors at A;
#: see BEST_AVAILABLE_FLOOR_SCORE) and the observed-range exemption
#: (a pick at or after the player's window high_pick carries no
#: reach, capped at half a round early; see ``adp_high_picks``
#: in build_grade_summary and OBSERVED_RANGE_MAX_ROUNDS_EARLY).
#: Readers that serve grades off the persisted summary (the Draft
#: Database board) treat any other version as stale and rebuild it
#: with ``rebuild_summary_from_persisted`` rather than serving the
#: old model's verdicts.
GRADE_SUMMARY_VERSION = 9

#: Coverage reason codes (Batch 2B). Every pick in a grade summary
#: carries exactly one of these in its per-pick ``coverage`` field.
#: ``graded`` means the pick received the fullest grade its draft's
#: grading could give it; the rest name why it did not:
#:
#: - ``no_position``: no position was resolved for the player (absent
#:   from the positions map), so the performance pool's position check
#:   excludes the pick.
#: - ``no_weekly_rows``: legacy (pre-version-9). Core-position picks
#:   with no season PPG line used to be excluded under this code;
#:   since version 9 they enter the performance pool at 0.0 PPG
#:   (zero games played is a realised outcome, not missing evidence)
#:   and grade normally, so the performance family no longer emits
#:   this code. Kept for reading summaries persisted before v9.
#: - ``k_def``: the pick is a K or DEF. Performance grading is
#:   core-position only by design; these picks keep their at-draft
#:   letter but never take a performance verdict.
#: - ``non_core_position``: a position was resolved but is outside the
#:   core four and is not K/DEF (e.g. IDP positions) -- same code path
#:   as ``k_def`` (the pool's ``pos not in CORE_POSITIONS`` check),
#:   recorded separately so the K/DEF share stays measurable.
#: - ``missing_value``: the pick has no segment ADP (absent from the
#:   segment ADP map), so the at-draft family cannot grade it either,
#:   and no thinner-segment explanation applies.
#: - ``thin_segment``: like ``missing_value``, but the caller supplied
#:   segment ADP sample sizes and this player's sample is below
#:   THIN_SEGMENT_MIN_SAMPLES (absent from the aggregate counts as 0):
#:   the segment data is too thin to grade the pick against. This is a
#:   coverage classification only -- it does not change whether the
#:   at-draft family grades picks that DO have ADP (the unified
#:   grading floor is Batch 3's work).
COVERAGE_GRADED = "graded"
COVERAGE_NO_POSITION = "no_position"
COVERAGE_NO_WEEKLY_ROWS = "no_weekly_rows"
COVERAGE_K_DEF = "k_def"
COVERAGE_NON_CORE_POSITION = "non_core_position"
COVERAGE_MISSING_VALUE = "missing_value"
COVERAGE_THIN_SEGMENT = "thin_segment"

#: All non-graded reason codes, in reporting order.
COVERAGE_REASONS = (
    COVERAGE_NO_POSITION,
    COVERAGE_NO_WEEKLY_ROWS,
    COVERAGE_K_DEF,
    COVERAGE_NON_CORE_POSITION,
    COVERAGE_MISSING_VALUE,
    COVERAGE_THIN_SEGMENT,
)

#: Sample-size floor for the ``thin_segment`` coverage classification:
#: the corpus/display segment-ADP default minimum (20) from the
#: 2026-12-22 data-gaps audit. Classification only; see above.
THIN_SEGMENT_MIN_SAMPLES = 20


def derive_num_teams(picks: Optional[List[dict]] = None,
                     slot_to_roster_id=None,
                     stored=None) -> Optional[int]:
    """A draft's TRUE team count, derived from the draft itself.

    The crawler historically stored the LEAGUE record's team count,
    which can disagree with the draft that actually ran (a 14-team
    startup stored as 10 teams was graded against 10-team ADP by raw
    pick number: every pick number runs ~4 spots per round higher in
    the bigger draft, so ordinary picks read as massive reaches).
    The draft's own data is the ground truth, in priority order:

    1. picks per round (the max picks in any single round: every
       roster picks once per round, and the max survives a round a
       roster sat out via traded picks),
    2. the slot_to_roster_id map size,
    3. the distinct roster count across the draft's picks,
    4. the stored value, when the draft itself says nothing.

    Returns None when no source yields a plausible count (>= 2)."""
    candidates: List[int] = []
    if picks:
        per_round: Dict[object, int] = {}
        rosters = set()
        for p in picks:
            rid = p.get("roster_id")
            if rid is not None and str(rid) != "":
                rosters.add(str(rid))
            rnd = p.get("round")
            if rnd is not None:
                per_round[rnd] = per_round.get(rnd, 0) + 1
        if per_round:
            candidates.append(max(per_round.values()))
        if slot_to_roster_id:
            candidates.append(len(slot_to_roster_id))
        if rosters:
            candidates.append(len(rosters))
    elif slot_to_roster_id:
        candidates.append(len(slot_to_roster_id))
    for c in candidates:
        try:
            c = int(c)
        except (TypeError, ValueError):
            continue
        if c >= 2:
            return c
    try:
        stored_i = int(stored) if stored is not None else None
    except (TypeError, ValueError):
        stored_i = None
    return stored_i if stored_i and stored_i >= 2 else None


def _as_date(value):
    """Coerce a draft_started_at (datetime, date, or ISO string) to a
    date, else None."""
    if value is None:
        return None
    try:
        from datetime import date as _date, datetime as _datetime
        if isinstance(value, _datetime):
            return value.date()
        if isinstance(value, _date):
            return value
        text = str(value).strip()
        if not text:
            return None
        return _date.fromisoformat(text[:10])
    except (TypeError, ValueError):
        return None


def grading_segment_season(draft_type: str, stored_season,
                           draft_started_at) -> Optional[int]:
    """The season segment a draft's grading ADP must come from.

    Almost always the stored season. The one switch: a STARTUP draft
    held in the offseason of its stored season is drafting FOR the
    next season, so it grades against the next season's startup
    segment -- a startup held in December 2026 (stored season 2026)
    is a 2027 startup draft, and pricing it against any 2026 basis
    prices it against a dead market (the 2027 Superflex startup
    market already had JSN at ~2.9 while his 2026 aggregate sat at
    8.3). The boundary follows the codebase's season calendar
    (utils.nfl.calendar_nfl_season: the stored season spans
    September of its year through February of the next): a startup
    dated December of the stored season year or later, while still
    inside the stored season's calendar span, belongs to the next
    season; a startup dated after that span grades on the calendar
    season it actually precedes. In-season startups (September to
    November) and every non-startup type keep the stored season.
    Returns the stored season (as an int) when nothing can be
    resolved."""
    try:
        stored = int(stored_season)
    except (TypeError, ValueError):
        return None
    if str(draft_type or "").strip().lower() != "startup":
        return stored
    day = _as_date(draft_started_at)
    if day is None:
        return stored
    try:
        from datetime import date as _date

        from utils.nfl import calendar_nfl_season
        cal = calendar_nfl_season(day)
        if cal > stored:
            return cal
        if day >= _date(stored, 12, 1):
            return stored + 1
    except Exception:
        return stored
    return stored


#: Elite-asset floor for the at-draft family: a player whose segment
#: ADP sits in the FIRST ROUND is a top-tier asset, and taking any
#: first-round asset in round 1 is drafting from the same tier. The
#: floor is TIERED by distance: within half a round of his ADP (or
#: on any fall) he cannot grade below A -- in the top range of a
#: draft, an elite asset taken a few picks ahead of ADP is a super
#: high quality pickup, not a B; between half a round and one round
#: early he cannot grade below B. (The floor only binds on reaches,
#: and a reach on a first-round asset is by construction a round-1
#: pick, so the one-round span is the tier span.) Mirrors the elite
#: floors in the performance model: the best WR in the pool taken
#: at 1.03 against an 11.5 ADP in a 14-team Superflex startup is an
#: optimal pick, not a bust.
ELITE_FLOOR_A_MAX_ROUNDS_EARLY = 0.5
ELITE_FLOOR_A_SCORE = 4  # A
ELITE_FLOOR_MAX_ROUNDS_EARLY = 1.0
ELITE_FLOOR_SCORE = 3  # B

#: Observed-range exemption cap (see ``adp_high_picks`` in
#: build_grade_summary): a pick inside the player's observed range
#: grades on a zeroed diff only when it is at most this many rounds
#: ahead of his ADP -- the same half-round distance as the elite
#: floor's A tier. Beyond it, the range tail is too wide to call the
#: reach noise and the letter grades on the true diff.
OBSERVED_RANGE_MAX_ROUNDS_EARLY = 0.5

#: Best-available floor for the at-draft family: a pick that took
#: the best player still on the board can never be a reach, however
#: far ahead of that player's own ADP it came. "Best available" is
#: the is_bpa computation in build_grade_summary: the taken player's
#: segment ADP is the best among every player drafted after him, so
#: nobody better was left when the pick was made. ADP is an average
#: with no exact slots -- in the 2027 Superflex startup market
#: Gibbs sits at 2.06 and JSN at 2.94, so the 1.01 and 1.02 are
#: "ahead of ADP" for whoever takes the best player there -- and
#: grading those picks as reaches grades the market's noise, not
#: the pick. The floor is A: taking the best available player was
#: the optimal choice on the board, not merely a fair one. Like the
#: elite floor it is a market floor, applied before the redundant-QB
#: construction penalty, which can still pull a pick down.
BEST_AVAILABLE_FLOOR_SCORE = 4  # A


def pick_grade(adp_diff: Optional[float], bpa_gap: Optional[int],
               is_bpa: bool, pos: str, is_sf: bool, qb_count: int,
               num_teams: int, *, avg_pick: Optional[float] = None,
               pick_no: Optional[int] = None) -> str:
    """The at-draft per-pick letter, minus the need modifier (the
    corpus has no pre-draft rosters; need is always False here).

    Version 8 bands: reach is measured in ROUNDS (adp_diff /
    num_teams), not raw picks. The old bands cliffed at -3 picks --
    three spots early was a C and three and a half a D at ANY league
    size -- so in a 14-team draft a quarter-round reach read as a
    failure. The round-relative bands scale honestly with league
    size: a pick that fell half a round is an A, half a round
    early is still "as drafted" (inside ADP's own noise), and F
    starts past two rounds early. Two modifiers sit on top of the
    base band:

    - Elite floor: a first-round-ADP asset taken within half a
      round of his ADP floors at A; between half a round and one
      round early it floors at B (see ELITE_FLOOR_* above).
    - Best-available floor: a pick that took the best player still
      on the board (is_bpa) floors at A on top of its bonus, however
      negative the diff (see BEST_AVAILABLE_FLOOR_SCORE above).
    - BPA: being the best player available still earns its bonus,
      but the penalty for a better-ADP player going later is SKIPPED
      in round 1 of Superflex drafts: the segment ADP is already
      SF-specific, so the players who "should" have gone instead are
      QBs whose premium the ADP already priced -- penalizing a
      top RB/WR for not taking one double-counts it.
    """
    if adp_diff is None:
        return "N/A"
    teams = max(int(num_teams or 12), 1)
    rounds_diff = float(adp_diff) / teams
    # Band edges: ADP is a noisy average (the segment aggregate's
    # own std_pick runs +/-15 picks, about a round), so the bands
    # are scaled to that dispersion: half a round early is inside
    # the noise ("as drafted"), one to two rounds early is a reach
    # (D), and F is reserved for picks more than two rounds early --
    # roughly two standard deviations of the market, where no
    # plausible market reading makes the pick fair. The old raw-pick
    # bands put the F line at -3 picks in a 10-team draft and -13 in
    # a 12-team one, which is why ordinary boards flooded with F's.
    if rounds_diff >= 0.50:
        score = 4
    elif rounds_diff >= 0.20:
        score = 3
    elif rounds_diff >= -0.50:
        score = 2
    elif rounds_diff >= -2.00:
        score = 1
    else:
        score = 0
    if is_bpa:
        score += 1
        # Best-available floor: the bonus alone left a best-on-the-
        # board pick a band short when it came far ahead of its own
        # ADP (Gibbs at 1.01 against a 2.06 ADP graded B). Taking
        # the best player left cannot be a reach, full stop.
        score = max(score, BEST_AVAILABLE_FLOOR_SCORE)
    elif bpa_gap is not None and bpa_gap >= 5:
        # Capped BPA penalty: it can only deepen a pick that is
        # already a real reach on its own diff (past half a round
        # early), and it can never manufacture an F from a sub-2-round
        # reach. On a market-fair pick the penalty double-counts --
        # the faller's own grade already captures his value, and a
        # top prospect taken a few spots early is not a failure
        # because a different player happened to slide. Skipped
        # entirely in Superflex round 1 (QB premium double-count,
        # see the docstring).
        in_sf_round_1 = (bool(is_sf) and pick_no is not None
                         and int(pick_no) <= teams)
        if not in_sf_round_1 and rounds_diff < -0.50:
            score = max(score - 1, 1 if rounds_diff >= -2.00 else 0)
    # Elite-asset floor (before the QB-construction penalty below:
    # that penalty is a roster signal, not a market one, and can
    # still pull an elite QB down in 1QB).
    if avg_pick is not None and float(avg_pick) <= teams:
        if rounds_diff >= -ELITE_FLOOR_A_MAX_ROUNDS_EARLY:
            score = max(score, ELITE_FLOOR_A_SCORE)
        elif rounds_diff >= -ELITE_FLOOR_MAX_ROUNDS_EARLY:
            score = max(score, ELITE_FLOOR_SCORE)
    # No need modifier (see docstring); the redundant-QB penalty
    # from the endpoint still applies because qb_count is known from
    # the draft's own earlier picks.
    if pos == "QB" and not is_sf:
        if qb_count >= 2:
            score = max(score - 2, 0)
        elif qb_count >= 1:
            score = max(score - 1, 0)
    if rounds_diff >= -0.50:
        score = max(score, 1)
    return {5: "A+", 4: "A", 3: "B", 2: "C", 1: "D", 0: "F"}.get(
        min(score, 5), "F")


def team_grade(pick_letters: List[str]) -> str:
    """The /api/draft-grades team letter for a pick-by-pick class.

    RESCALED at GRADE_SUMMARY_VERSION 4 (Batch 1B): this used to average
    coarse letter values (A+ = 5 ... F = 0) and letter on its own .5-step
    bands -- a second A-F vocabulary that collided with the composite
    scale (dr_grade_letter), rounded mixed classes up to their best
    letter, and put 72% of corpus teams in its D/F band (research
    2026-12-22 report 01 s5.2). It now delegates to the shared
    dr_team_letter_from_pick_letters: mean of the canonical 0-100
    letter scores, lettered by dr_grade_letter, so a letter means one
    thing on every surface.

    Still the team score for startup/redraft drafts. For ROOKIE drafts
    with realized production it is superseded by the slot-adjusted
    efficiency score below (``rookie_team_efficiency``): the unweighted
    letter mean weights a 4th-round hit exactly like the 1.01 and
    carries no slot expectation at all."""
    from utils.draft import dr_team_letter_from_pick_letters
    return dr_team_letter_from_pick_letters(pick_letters)


# ── Rookie slot-adjusted efficiency (Batch 4) ─────────────────────────────
# Validated label from the draft learning loop (2026-12-02):
# candidate2_rookie_curves.py built POSITION-SPECIFIC pick curves on the
# 84,106-row rookie per-pick dataset (pass2-rookie-picks.json.gz) --
# expected production at a slot from same-position picks only, +-2
# pick-number smoothing, round-level fallback -- and the team label
# sum(realized) / sum(expected) cut the label's pick-count correlation
# from ~0.60 (total production) to 0.01-0.10. Round-level curves
# reproduced every cell of that analysis within +-0.06, so the shipped
# expectation uses the round-level variant of the same curves.
#
# The table below is the curve SHAPE: mean realized production for
# (segment, position, round) divided by that (segment, position) mean,
# fit on the saved dataset's <=2024 classes (the candidate-2 fit era),
# all league sizes (the candidate-2 all-sizes universe). Source:
# ~/workspace/draft-learning-loop/pass2-rookie-picks.json.gz via the
# candidate2_rookie_curves.py method. The shape is unit-free, so the
# grader anchors it to the draft's own graded pool: expected PPG for a
# pick = shape(segment, pos, round) x pool-mean PPG at that position in
# this draft. Rounds past 5 reuse the round-5 shape (rookie drafts in
# the corpus are <=5 scored rounds; round 6 had <=3 fit picks).
ROOKIE_POS_CURVE_SHAPE = {
    True: {  # Superflex
        "QB": [1.505, 0.822, 0.389, 0.269, 0.216],
        "RB": [2.006, 0.973, 0.869, 0.718, 0.398],
        "WR": [1.786, 1.053, 0.547, 0.470, 0.408],
        "TE": [2.553, 1.209, 0.735, 0.553, 0.436],
    },
    False: {  # 1QB
        "QB": [1.387, 1.205, 0.858, 0.480, 0.379],
        "RB": [1.689, 0.941, 0.808, 0.583, 0.391],
        "WR": [1.656, 0.924, 0.595, 0.456, 0.421],
        "TE": [2.298, 1.194, 0.729, 0.537, 0.443],
    },
}


def _rookie_expected_ppg(pos: str, rnd, pool_mean_ppg: float,
                         is_superflex: bool) -> float:
    """Pick-cost expectation (PPG units) for one rookie pick: the
    position-curve shape for its round, anchored to the graded pool's
    mean PPG at that position in this draft."""
    shapes = ROOKIE_POS_CURVE_SHAPE[bool(is_superflex)].get(pos)
    if not shapes or pool_mean_ppg <= 0:
        return float(pool_mean_ppg or 0.0)
    try:
        r = int(rnd or 1)
    except (TypeError, ValueError):
        r = 1
    idx = min(max(r, 1), len(shapes)) - 1
    return shapes[idx] * float(pool_mean_ppg)


def rookie_efficiency_letter(efficiency: float) -> str:
    """Letter for a rookie team's slot-adjusted efficiency
    (1.0 = exactly what its slots were expected to return)."""
    if efficiency >= 1.75:
        return "A+"
    if efficiency >= 1.45:
        return "A"
    if efficiency >= 1.20:
        return "B"
    if efficiency >= 0.90:
        return "C"
    if efficiency >= 0.60:
        return "D"
    return "F"


def rookie_team_efficiency(perf_rows: List[dict], *,
                           is_superflex: bool = False) -> List[dict]:
    """Per-team slot-adjusted efficiency for a rookie draft.

    perf_rows: graded performance rows for the draft, each with
    roster_id, team, pos, round and ppg (realized production, PPG as
    supplied to ``build_grade_summary``). Team score =
    sum(realized) / sum(position-curve expected) over the team's picks
    -- the candidate-2 validated aggregation. Returns one dict per
    roster, best efficiency first."""
    pool_sum: Dict[str, float] = {}
    pool_n: Dict[str, int] = {}
    for r in perf_rows:
        pos = str(r.get("pos") or "").upper()
        if pos not in CORE_POSITIONS:
            continue
        pool_sum[pos] = pool_sum.get(pos, 0.0) + float(r["ppg"])
        pool_n[pos] = pool_n.get(pos, 0) + 1
    pool_mean = {p: pool_sum[p] / pool_n[p] for p in pool_sum if pool_n[p]}
    by_roster: Dict[str, dict] = {}
    for r in perf_rows:
        pos = str(r.get("pos") or "").upper()
        if pos not in pool_mean:
            continue
        rid = str(r.get("roster_id") or "")
        e = by_roster.setdefault(rid, {
            "roster_id": r.get("roster_id"), "team": r.get("team") or "",
            "realized": 0.0, "expected": 0.0, "graded_picks": 0,
        })
        e["realized"] += float(r["ppg"])
        e["expected"] += _rookie_expected_ppg(
            pos, r.get("round"), pool_mean[pos], is_superflex)
        e["graded_picks"] += 1
    out = []
    for e in by_roster.values():
        if e["expected"] <= 0 or e["graded_picks"] == 0:
            continue
        eff = e["realized"] / e["expected"]
        out.append({
            "roster_id": e["roster_id"], "team": e["team"],
            "grade": rookie_efficiency_letter(eff),
            "efficiency": round(eff, 3),
            "graded_picks": e["graded_picks"],
        })
    out.sort(key=lambda t: (-t["efficiency"], -t["graded_picks"],
                            t["team"] or ""))
    return out


# ── Startup composite (Draft Room dr_team_grade_score) ────────────────────
# Default lineup slots + construction targets per format. The corpus does
# not store per-league roster settings, so the composite uses the same
# defaults the offline backtest reconstruction uses
# (data_building/draft_grade_backtest.py _SLOTS_*/_TARGETS_*): a stated
# calibration approximation, not a per-league roster read.
_STARTUP_SLOTS_1QB = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX"]
_STARTUP_SLOTS_SF = _STARTUP_SLOTS_1QB + ["SF"]
_STARTUP_TARGETS_1QB = {"QB": 2, "RB": 5, "WR": 6, "TE": 2}
_STARTUP_TARGETS_SF = {"QB": 3, "RB": 5, "WR": 5, "TE": 2}

#: A startup draft only takes the composite basis when dynasty values
#: cover at least this share of its ADP-graded picks; below that the
#: composite would be grading a roster the values never saw, so the
#: draft falls back to the letter average (basis recorded either way).
STARTUP_COMPOSITE_MIN_VALUE_COVERAGE = 0.5

#: Batch 5B horizon split (startup composite only). Outlook re-scores
#: the same picks with the Value and Construction caps renormalized
#: (the shipped startup 35/40 split becomes 47/53) and the Starters cap
#: at zero, so a deliberate rebuild is not graded down for a light
#: first-year lineup. Compete is the standard composite, unchanged.
#: The JS mirror is ``BRTeamGrade.teamGradeOutlook`` in
#: static/draft_grade_team.js (pinned by tests/test_team_grade_parity.py).
OUTLOOK_SPLIT = (47, 0, 53)


def _pool_replacement(sorted_desc: List[float], rank: int) -> Optional[float]:
    """Value at 1-based replacement ``rank`` in a desc-sorted pool
    (the last pool value when the pool is thinner than the rank)."""
    if not sorted_desc:
        return None
    return sorted_desc[min(max(rank, 1), len(sorted_desc)) - 1]


def startup_composite_team_grades(
        ordered: List[dict], adp_map: Dict[str, float],
        positions: Dict[str, str], values_by_player: Dict[str, float],
        ppg_by_player: Optional[Dict[str, float]], *,
        is_superflex: bool = False, num_teams: int = 12) -> List[dict]:
    """Per-team startup grades from the Draft Room composite.

    ``ordered`` is the draft's picks in pick order (same rows
    ``build_grade_summary`` grades). Pick scores come from
    ``compute_pick_score`` fed ONLY inputs the grader actually loaded:
    dynasty value, segment ADP, pick number, position, running QB count
    and a count-based need against the default targets. VOR is the
    player's value over the draft pool's replacement value at his
    position (replacement = the value at the league's starter-count
    rank for that position, from ``starter_counts`` over the default
    slots); the PPG term is position-normalized on the pool's own
    elite/replacement PPG scale, the same formula the live endpoint
    uses. Tier, age and 7-day momentum are NOT in the corpus: they are
    passed as None and take ``compute_pick_score``'s own neutral
    fallbacks (tier -> value norm, youth/momentum -> 0.5), never an
    invented number. The composite itself is ``dr_team_grade_score``
    unchanged (startup split 35/25/40, RB-depth term included), and the
    letter is ``dr_grade_letter`` on the raw composite -- absolute, no
    field curve, matching the live endpoint's current team grading.

    Returns [{roster_id, team, grade, score, graded_picks}] sorted by
    score desc; empty when fewer than two rosters can be scored.
    """
    from utils.draft import (
        clamp01, compute_pick_score, dr_grade_letter, dr_team_grade_score,
        starter_counts)

    slots = _STARTUP_SLOTS_SF if is_superflex else _STARTUP_SLOTS_1QB
    targets = _STARTUP_TARGETS_SF if is_superflex else _STARTUP_TARGETS_1QB
    slot_counts = {s: slots.count(s) for s in set(slots)}
    starters_at = starter_counts(slot_counts)

    # Draft-pool scales: replacement value / PPG per position.
    vals_at: Dict[str, List[float]] = {}
    ppgs_at: Dict[str, List[float]] = {}
    for p in ordered:
        pid = str(p["player_id"])
        pos = str(positions.get(pid) or "").upper()
        if pos not in CORE_POSITIONS:
            continue
        v = values_by_player.get(pid)
        if v is not None:
            vals_at.setdefault(pos, []).append(float(v))
        if ppg_by_player:
            g = ppg_by_player.get(pid)
            if g is not None:
                ppgs_at.setdefault(pos, []).append(float(g))
    repl_val: Dict[str, Optional[float]] = {}
    ppg_scale: Dict[str, tuple] = {}
    for pos in CORE_POSITIONS:
        rank = int(round(starters_at.get(pos, 0) * max(int(num_teams or 12), 1))) + 1
        repl_val[pos] = _pool_replacement(
            sorted(vals_at.get(pos, []), reverse=True), rank)
        pool = sorted(ppgs_at.get(pos, []), reverse=True)
        if pool:
            ppg_scale[pos] = (pool[0], _pool_replacement(pool, rank))
    max_val = max((float(v) for v in values_by_player.values()), default=0.0)
    total_picks = len(ordered)

    by_roster: Dict[str, dict] = {}
    have: Dict[str, Dict[str, int]] = {}
    qb_counts: Dict[str, int] = {}
    for p in ordered:
        pid = str(p["player_id"])
        pos = str(positions.get(pid) or "").upper()
        rid = str(p.get("roster_id") or "")
        team_rows = by_roster.setdefault(rid, {
            "roster_id": p.get("roster_id"), "team": p.get("team") or "",
            "rows": []})
        have_r = have.setdefault(rid, {})
        value = values_by_player.get(pid)
        ps = None
        if value is not None and pos in CORE_POSITIONS:
            vor = None
            if repl_val.get(pos) is not None:
                vor = float(value) - float(repl_val[pos])
            ppg_norm = None
            if ppg_by_player and pos in ppg_scale and ppg_by_player.get(pid) is not None:
                elite, repl = ppg_scale[pos]
                span = elite - (repl or 0.0)
                ppg_norm = (clamp01((float(ppg_by_player[pid]) - (repl or 0.0)) / span)
                            if span > 0 else clamp01(float(ppg_by_player[pid]) / max(elite, 1)))
            tgt = targets.get(pos, 0)
            need_raw = (clamp01(max(0, tgt - have_r.get(pos, 0)) / tgt)
                        if tgt else 0.0)
            try:
                ps = compute_pick_score(
                    pos=pos, value=float(value), vor=vor, tier=None,
                    age=None, rank_change_7d=None,
                    avg_pick=adp_map.get(pid), pick_no=int(p["pick_no"]),
                    max_val=max_val, draft_type="startup",
                    is_sf=bool(is_superflex), need_raw=need_raw,
                    qb_count=qb_counts.get(rid, 0),
                    total_picks=total_picks, num_teams=int(num_teams or 12),
                    ppg_norm=ppg_norm,
                    starter_slots=slot_counts.get(pos))
            except Exception:
                ps = None
        team_rows["rows"].append({
            "id": pid, "pos": pos, "ps": ps, "pn": p.get("pick_no"),
            "val": float(value) if value is not None else 0.0,
            "ppg": (float(ppg_by_player[pid])
                    if ppg_by_player and ppg_by_player.get(pid) is not None
                    else None),
        })
        if pos in CORE_POSITIONS:
            have_r[pos] = have_r.get(pos, 0) + 1
        if pos == "QB":
            qb_counts[rid] = qb_counts.get(rid, 0) + 1

    league_teams = [t["rows"] for t in by_roster.values() if t["rows"]]
    league_val_list = [float(v) for v in values_by_player.values()]
    league_ppg_list = ([float(v) for v in ppg_by_player.values()]
                       if ppg_by_player else [])
    out = []
    for t in by_roster.values():
        if not t["rows"]:
            continue
        raw = dr_team_grade_score(
            t["rows"], slots=slots, targets=targets,
            num_teams=int(num_teams or 12), draft_type="startup",
            league_ppg_list=league_ppg_list, league_val_list=league_val_list,
            league_teams=league_teams, sf=bool(is_superflex))
        if raw is None:
            continue
        # Batch 5B: the same rows re-scored on the Outlook split
        # (Value + Construction only). Additive: the headline grade
        # and score above stay the standard composite.
        outlook_raw = dr_team_grade_score(
            t["rows"], slots=slots, targets=targets,
            num_teams=int(num_teams or 12), draft_type="startup",
            league_ppg_list=league_ppg_list, league_val_list=league_val_list,
            league_teams=league_teams, sf=bool(is_superflex),
            value_weight=OUTLOOK_SPLIT[0], starter_weight=OUTLOOK_SPLIT[1],
            balance_weight=OUTLOOK_SPLIT[2])
        entry = {
            "roster_id": t["roster_id"],
            "team": t["team"],
            "grade": dr_grade_letter(raw),
            "score": round(float(raw), 1),
            "compete": round(float(raw), 1),
            "graded_picks": len(t["rows"]),
        }
        if outlook_raw is not None:
            entry["outlook"] = round(float(outlook_raw), 1)
        out.append(entry)
    if len(out) < 2:
        return []
    out.sort(key=lambda t: (-t["score"], -t["graded_picks"], t["team"] or ""))
    return out


def _pick_out(p: dict, extra: dict) -> dict:
    out = {
        "player_id": str(p.get("player_id") or ""),
        "pick_no": p.get("pick_no"),
        "round": p.get("round"),
        "roster_id": str(p.get("roster_id")) if p.get("roster_id") is not None else None,
        "team": p.get("team") or "",
    }
    out.update(extra)
    return out


def _missing_adp_reason(pid: str,
                        adp_sample_sizes: Optional[Dict[str, int]]) -> str:
    """Why a pick with no segment ADP has no at-draft grade:
    ``thin_segment`` when the caller supplied segment sample sizes and
    this player's is under the floor (absent counts as 0), else
    ``missing_value``."""
    if adp_sample_sizes is not None:
        try:
            n = int(adp_sample_sizes.get(pid) or 0)
        except (TypeError, ValueError):
            n = 0
        if n < THIN_SEGMENT_MIN_SAMPLES:
            return COVERAGE_THIN_SEGMENT
    return COVERAGE_MISSING_VALUE


def build_grade_summary(picks: List[dict], adp_map: Dict[str, float],
                        positions: Dict[str, str], *,
                        is_superflex: bool = False, num_teams: int = 12,
                        draft_type: str = "",
                        ppg_by_player: Optional[Dict[str, float]] = None,
                        adp_sample_sizes: Optional[Dict[str, int]] = None,
                        values_by_player: Optional[Dict[str, float]] = None,
                        adp_basis: Optional[str] = None,
                        adp_window_drafts: Optional[int] = None,
                        adp_segment_season: Optional[int] = None,
                        adp_high_picks: Optional[Dict[str, int]] = None) -> dict:
    """Build the persisted summary for one draft.

    picks: [{player_id, pick_no, round, roster_id, team}] in any order.
    adp_map: {player_id: avg_pick} for the draft's segment (draft_adp).
    positions: {player_id: position}.
    ppg_by_player: {player_id: season PPG} when performance data exists
    for the draft's season, else None (performance family stays empty).
    Ignored for startup drafts: their picks are graded on the at-draft
    (market) family only, however much PPG data the caller supplies.
    adp_sample_sizes: {player_id: segment ADP sample_size} when the
    caller read the segment aggregate; used only to classify picks
    with no ADP as ``thin_segment`` vs ``missing_value`` (coverage).

    Coverage: every per-pick entry carries a ``coverage`` code. When
    the performance family is active for this draft (PPG supplied, not
    a startup), the code describes the PERFORMANCE pool, because that
    family supersedes the at-draft letter on the board: a pick the
    pool excludes records its exclusion reason even if it holds an
    at-draft letter. When the performance family is inactive, the code
    describes the at-draft family: graded, or the reason the pick has
    no ADP grade.
    values_by_player: {player_id: dynasty value} in the draft's format
    (SF/1QB column chosen by the caller). Only used by the startup
    composite team grade; see the module docstring for the basis rule.
    adp_basis / adp_window_drafts: which ADP basis the caller's map
    came from (``"window_90d"`` -- same-segment drafts held within 90
    days before this draft -- or ``"season_aggregate"``), recorded on
    the summary so no surface presents one basis as the other. The
    basis choice itself is the caller's (see
    adp_service.grading_adp_window); this builder just grades the map
    it is handed and labels it.
    adp_segment_season: the season segment the caller's map was priced
    from, when it differs from the draft's stored season (an offseason
    startup graded on the next season's segment; see
    ``grading_segment_season``). Recorded on the summary next to the
    basis so no surface presents one season's market as the other's.
    adp_high_picks: {player_id: high_pick} for the grading map's
    segment -- each player's observed earliest pick in that segment
    (the trimmed 5th-percentile pick the ADP items carry as
    high_pick, computed by the windowed map; the stored aggregate
    does not carry it, so aggregate-basis callers pass None and the
    leg below simply does not bind). Observed-range exemption: when
    a player has actually been taken at or before this pick number
    in real segment drafts (pick_no >= high_pick), the pick is
    inside his observed range and its reach component is zeroed --
    the letter is computed as if he had fallen to the pick -- while
    the recorded ``adp_diff`` stays the true pick-minus-ADP value.
    The exemption is capped at half a round early
    (OBSERVED_RANGE_MAX_ROUNDS_EARLY): deep in a draft a
    player's observed range spans several rounds (an ADP-200 player
    has gone at 125 in the tail of his drafts), and being inside
    that tail does not make a three-round reach fair -- the leg
    exists for the top of the draft, where the average defines no
    exact slot, not as a blanket amnesty for late reaches. A player
    who is neither best-available nor inside his observed range
    grades exactly as before.
    """
    ordered = sorted(
        (p for p in picks if p.get("player_id") and p.get("pick_no")),
        key=lambda p: int(p["pick_no"]),
    )
    per_pick: Dict[str, dict] = {}
    graded: List[dict] = []  # rows with an at-draft grade

    # BPA context, split by direction because the two uses mean
    # different things:
    # - The BONUS (is_bpa) keeps the full-draft definition: no player
    #   drafted after this pick had a better ADP. That is rare and
    #   meaningful -- you took the best player left, full stop.
    # - The PENALTY compares only against the next round of picks
    #   (the next num_teams). Over the whole remaining draft the
    #   suffix minimum is always some player who fell a long way --
    #   and a player the entire room passed on for a full round is
    #   evidence his ADP is stale for this draft, not evidence
    #   against every earlier pick. Inside one round the comparison
    #   is honest: "he was there when you picked, and went right
    #   after."
    suffix_best: List[Optional[float]] = [None] * (len(ordered) + 1)
    for i in range(len(ordered) - 1, -1, -1):
        ap = adp_map.get(str(ordered[i]["player_id"]))
        nxt = suffix_best[i + 1]
        suffix_best[i] = ap if ap is not None and (nxt is None or ap < nxt) else nxt
    horizon = max(int(num_teams or 12), 1)
    horizon_best: List[Optional[float]] = [None] * len(ordered)
    for i in range(len(ordered)):
        window = [adp_map.get(str(ordered[j]["player_id"]))
                  for j in range(i + 1, min(i + 1 + horizon, len(ordered)))]
        window = [w for w in window if w is not None]
        horizon_best[i] = min(window) if window else None

    qb_counts: Dict[str, int] = {}
    for i, p in enumerate(ordered):
        pid = str(p["player_id"])
        pos = str(positions.get(pid) or "").upper()
        avg_pick = adp_map.get(pid)
        adp_diff = (int(p["pick_no"]) - float(avg_pick)) if avg_pick is not None else None
        rid = str(p.get("roster_id") or "")
        if adp_diff is None:
            letter = "N/A"
            entry = {"grade": None, "adp_diff": None,
                     "verdict": None, "delta_pick": None, "score": None,
                     "coverage": _missing_adp_reason(pid, adp_sample_sizes)}
        else:
            suffix_later = suffix_best[i + 1]
            is_bpa = suffix_later is None or (
                avg_pick is not None and suffix_later >= avg_pick)
            later_best = horizon_best[i]
            bpa_gap = None
            if (not is_bpa and later_best is not None
                    and avg_pick is not None
                    and float(later_best) < float(avg_pick)):
                bpa_gap = int(round(float(avg_pick) - float(later_best)))
            # Observed-range exemption: a player who has actually
            # gone at or before this pick in the grading segment's
            # real drafts (his high_pick) demonstrably goes there,
            # so a reach of up to half a round is the average's
            # noise, not the pick's fault: grade the letter on a
            # zeroed diff. Past half a round the exemption stops --
            # late in a draft the observed range spans rounds, and
            # its tail cannot license a bigger reach. The stored
            # adp_diff below stays true either way.
            grade_diff = adp_diff
            high_pick = (adp_high_picks or {}).get(pid)
            if high_pick is not None and float(adp_diff) < 0:
                try:
                    if (int(p["pick_no"]) >= int(high_pick)
                            and float(adp_diff)
                            >= -OBSERVED_RANGE_MAX_ROUNDS_EARLY
                            * max(int(num_teams or 12), 1)):
                        grade_diff = 0.0
                except (TypeError, ValueError):
                    pass
            letter = pick_grade(grade_diff, bpa_gap, is_bpa, pos,
                                bool(is_superflex), qb_counts.get(rid, 0),
                                int(num_teams or 12),
                                avg_pick=avg_pick, pick_no=p.get("pick_no"))
            entry = {"grade": letter, "adp_diff": round(float(adp_diff), 1),
                     "verdict": None, "delta_pick": None, "score": None,
                     "coverage": COVERAGE_GRADED}
            graded.append({**p, "grade": letter, "adp_diff": float(adp_diff)})
        per_pick[pid] = entry
        if pos == "QB":
            qb_counts[rid] = qb_counts.get(rid, 0) + 1

    # ── At-draft superlatives ─────────────────────────────────────────────
    best_draft = None
    _team_avg_diff: Dict[str, float] = {}
    if graded:
        by_roster: Dict[str, dict] = {}
        for r in graded:
            rid = str(r.get("roster_id") or "")
            e = by_roster.setdefault(rid, {
                "roster_id": r.get("roster_id"),
                "team": r.get("team") or "",
                "letters": [], "diffs": [],
            })
            e["letters"].append(r["grade"])
            e["diffs"].append(r["adp_diff"])
        teams = [{
            "roster_id": e["roster_id"],
            "team": e["team"],
            "grade": team_grade(e["letters"]),
            "avg_adp_diff": round(sum(e["diffs"]) / len(e["diffs"]), 1),
            "graded_picks": len(e["letters"]),
            # Best-draft ordering rides the same canonical scale the
            # letter now comes from (mean 0-100 letter score).
            "_gv": (dr_rookie_team_score(e["letters"]) or 0.0),
        } for e in by_roster.values()]
        teams.sort(key=lambda t: (-t["_gv"], -t["graded_picks"], t["team"] or ""))
        _team_avg_diff = {str(t["roster_id"]): t["avg_adp_diff"] for t in teams}
        top = dict(teams[0])
        top.pop("_gv", None)
        best_draft = top
    steal_ad = max(graded, key=lambda r: (r["adp_diff"], -(r.get("pick_no") or 0)),
                   default=None)
    bust_ad = min(graded, key=lambda r: (r["adp_diff"], r.get("pick_no") or 0),
                  default=None)
    # ── Startup team grades: real composite where its inputs exist ────────
    # Startup only. When dynasty values were loaded and cover at least
    # half the graded picks, the team grades (and best_draft) come from
    # the Draft Room composite instead of the letter average; otherwise
    # this draft keeps the letter average. The basis is recorded either
    # way so no surface can mistake one for the other.
    if str(draft_type or "").strip().lower() == "startup":
        basis = "letter_average"
        composite_teams: List[dict] = []
        if values_by_player and graded:
            covered = sum(1 for r in graded
                          if values_by_player.get(str(r["player_id"])) is not None)
            if covered / len(graded) >= STARTUP_COMPOSITE_MIN_VALUE_COVERAGE:
                composite_teams = startup_composite_team_grades(
                    ordered, adp_map, positions, values_by_player,
                    ppg_by_player, is_superflex=bool(is_superflex),
                    num_teams=int(num_teams or 12))
        if composite_teams:
            basis = "startup_composite"
            top = composite_teams[0]
            letter_top = next(
                (t for t in teams if str(t["roster_id"]) == str(top["roster_id"])),
                None) if graded else None
            best_draft = {
                "roster_id": top["roster_id"],
                "team": top["team"],
                "grade": top["grade"],
                "avg_adp_diff": (letter_top or {}).get("avg_adp_diff"),
                "graded_picks": top["graded_picks"],
                "score": top["score"],
                "basis": basis,
                "compete": top["compete"],
            }
            if top.get("outlook") is not None:
                best_draft["outlook"] = top["outlook"]
        elif best_draft is not None:
            best_draft = {**best_draft, "basis": basis}
        at_draft_extra = {"basis": basis}
        if composite_teams:
            at_draft_extra["team_grades"] = composite_teams
    else:
        at_draft_extra = {}

    at_draft = {
        "family": "at_draft",
        "adp_source": "draft_adp segment aggregate",
        **({"adp_basis": adp_basis,
            "adp_window_drafts": adp_window_drafts}
           if adp_basis else {}),
        **({"adp_segment_season": int(adp_segment_season)}
           if adp_segment_season else {}),
        **at_draft_extra,
        "best_draft": best_draft,
        "biggest_steal": (_pick_out(steal_ad, {"grade": steal_ad["grade"],
                                               "adp_diff": round(steal_ad["adp_diff"], 1)})
                          if steal_ad else None),
        "biggest_bust": (_pick_out(bust_ad, {"grade": bust_ad["grade"],
                                             "adp_diff": round(bust_ad["adp_diff"], 1)})
                         if bust_ad else None),
    }

    # ── Performance family ────────────────────────────────────────────────
    # Startup drafts never take performance grades (module docstring):
    # the draft is for the seasons ahead, so the season in progress when
    # it ran is the wrong yardstick. Their per-pick letters stay the
    # at-draft letters and the headline family stays at_draft.
    performance = None
    performance_note = None
    perf_rows_all: List[dict] = []
    if ppg_by_player and str(draft_type or "").strip().lower() != "startup":
        # Graded pool: every core-position pick. Draft rank and finish
        # rank are both taken inside this pool (recap rookie-mode
        # class-finish basis), so the percentile edge in
        # performance_grade compares like with like. A core-position
        # pick with NO PPG line has no player_weekly_metrics rows for
        # the season -- he never played a snap -- so his realised
        # production is 0.0, not missing: he enters the pool at the
        # bottom finish rank and takes the grade his draft cost earns
        # there (claims audit Phase 1, 2026-12-28: zero-game picks
        # used to vanish from the pool and every aggregate, which
        # hid the worst busts -- a mid-round pick who never played
        # graded as nothing instead of the bust he was). Rows carry
        # zero_games=True so consumers can tell a played 0.0 from a
        # never-played 0.0.
        rows: List[dict] = []
        for p in ordered:
            pid = str(p["player_id"])
            pos = str(positions.get(pid) or "").upper()
            if pos not in CORE_POSITIONS:
                continue
            ppg = ppg_by_player.get(pid)
            if ppg is None:
                rows.append({**p, "pos": pos, "ppg": 0.0,
                             "zero_games": True})
            else:
                rows.append({**p, "pos": pos, "ppg": ppg})
        draft_counter: Dict[str, int] = {}
        for r in rows:
            draft_counter[r["pos"]] = draft_counter.get(r["pos"], 0) + 1
            r["draft_pos_rank"] = draft_counter[r["pos"]]
        pool_sizes = dict(draft_counter)
        finish = {
            pos: rank_values({str(r["player_id"]): r["ppg"] for r in rows
                              if r["pos"] == pos})
            for pos in CORE_POSITIONS
        }
        overall_finish = rank_values(
            {str(r["player_id"]): r["ppg"] for r in rows})
        perf_rows = []
        for r in rows:
            fin = finish.get(r["pos"], {}).get(str(r["player_id"]))
            if fin is None:
                continue
            g = performance_grade(
                r["draft_pos_rank"], fin, pool_sizes.get(r["pos"], 0),
                r["pos"], is_superflex=bool(is_superflex),
                overall_finish_rank=overall_finish.get(str(r["player_id"])),
                pick_no=r.get("pick_no"))
            perf_rows.append({**r, "delta_pick": g["delta"],
                              "verdict": g["verdict"], "grade": g["letter"],
                              "score": g["score"]})
            entry = per_pick.get(str(r["player_id"]))
            if entry is not None:
                # The performance letter replaces the at-draft letter:
                # letter and verdict now come from the same score.
                entry["grade"] = g["letter"]
                entry["verdict"] = g["verdict"]
                entry["delta_pick"] = g["delta"]
                entry["score"] = g["score"]
                entry["coverage"] = COVERAGE_GRADED
                if r.get("zero_games"):
                    entry["zero_games"] = True
        # Coverage for the picks the performance pool excluded: record
        # WHY, mirroring the pool's own checks in order (position gate
        # first, then the PPG/weekly-rows gate). These picks may still
        # hold an at-draft letter; the coverage code names the
        # performance exclusion because that family supersedes.
        perf_pids = {str(r["player_id"]) for r in perf_rows}
        for p in ordered:
            pid = str(p["player_id"])
            if pid in perf_pids:
                continue
            entry = per_pick.get(pid)
            if entry is None:
                continue
            pos = str(positions.get(pid) or "").upper()
            if not pos:
                entry["coverage"] = COVERAGE_NO_POSITION
            elif pos in ("K", "DEF"):
                entry["coverage"] = COVERAGE_K_DEF
            elif pos not in CORE_POSITIONS:
                entry["coverage"] = COVERAGE_NON_CORE_POSITION
            else:
                entry["coverage"] = COVERAGE_NO_WEEKLY_ROWS
        perf_rows_all = perf_rows
        if perf_rows:
            steal = max(perf_rows,
                        key=lambda r: (r["score"], -(r.get("pick_no") or 0)))
            total = len(ordered)
            first_half = [r for r in perf_rows
                          if (r.get("pick_no") or 0) <= (total / 2)] or perf_rows
            bust = min(first_half,
                       key=lambda r: (r["score"], r.get("pick_no") or 0))
            performance = {
                "family": "performance",
                "graded_picks": len(perf_rows),
                "biggest_steal": _pick_out(steal, {
                    "verdict": steal["verdict"], "grade": steal["grade"],
                    "delta_pick": steal["delta_pick"]}),
                "biggest_bust": _pick_out(bust, {
                    "verdict": bust["verdict"], "grade": bust["grade"],
                    "delta_pick": bust["delta_pick"]}),
            }
    if performance is None and draft_type == "rookie":
        performance_note = ROOKIE_PERF_NOTE

    # Coverage roll-up: every per-pick entry carries exactly one code,
    # so the counts sum to the pick total by construction.
    cov_counts: Dict[str, int] = {c: 0 for c in COVERAGE_REASONS}
    cov_graded = 0
    for entry in per_pick.values():
        code = entry.get("coverage") or COVERAGE_MISSING_VALUE
        if code == COVERAGE_GRADED:
            cov_graded += 1
        elif code in cov_counts:
            cov_counts[code] += 1
        else:
            cov_counts[COVERAGE_MISSING_VALUE] += 1
    coverage = {
        "total": len(per_pick),
        "graded": cov_graded,
        "reasons": cov_counts,
    }

    # ── Rookie team score: slot-adjusted efficiency (Batch 4) ─────────────
    # For rookie drafts with realized production, the team score is NOT
    # the unweighted mean of per-pick letters: it is the team's realized
    # production vs the position-curve expectation for the slots it
    # owned (rookie_team_efficiency). The winning team's entry replaces
    # best_draft, carrying its efficiency and basis so no surface can
    # mistake it for the letter mean. Without production data the
    # efficiency is undefined and the letter mean stands (pre-Week-18
    # rookie boards keep the performance note above).
    if str(draft_type or "").strip().lower() == "rookie" and perf_rows_all:
        eff_teams = rookie_team_efficiency(
            perf_rows_all, is_superflex=bool(is_superflex))
        if eff_teams:
            top_eff = eff_teams[0]
            at_draft["best_draft"] = {
                "roster_id": top_eff["roster_id"],
                "team": top_eff["team"],
                "grade": top_eff["grade"],
                "avg_adp_diff": _team_avg_diff.get(str(top_eff["roster_id"])),
                "graded_picks": top_eff["graded_picks"],
                "efficiency": top_eff["efficiency"],
                "basis": "slot_adjusted_efficiency_position_curve",
            }

    return {
        "version": GRADE_SUMMARY_VERSION,
        "at_draft": at_draft,
        "performance": performance,
        "performance_note": performance_note,
        "coverage": coverage,
        "per_pick": per_pick,
    }


def headline_superlatives(summary: Optional[dict]) -> dict:
    """Card-level steal/bust pick: the performance family when it exists,
    else the at-draft family. The returned dict always names its family so
    the API/UI never present one family's verdict as the other's."""
    if not summary:
        return {"family": None, "biggest_steal": None, "biggest_bust": None,
                "best_draft": None, "best_draft_family": None}
    perf = summary.get("performance") or {}
    ad = summary.get("at_draft") or {}
    if perf.get("biggest_steal") or perf.get("biggest_bust"):
        return {
            "family": "performance",
            "biggest_steal": perf.get("biggest_steal"),
            "biggest_bust": perf.get("biggest_bust"),
            "best_draft": ad.get("best_draft"),
            "best_draft_family": "at_draft" if ad.get("best_draft") else None,
        }
    return {
        "family": "at_draft" if (ad.get("biggest_steal") or ad.get("biggest_bust")) else None,
        "biggest_steal": ad.get("biggest_steal"),
        "biggest_bust": ad.get("biggest_bust"),
        "best_draft": ad.get("best_draft"),
        "best_draft_family": "at_draft" if ad.get("best_draft") else None,
    }


def rebuild_summary_from_persisted(summary: Optional[dict],
                                   picks: List[dict],
                                   positions: Dict[str, str],
                                   ppg_by_player: Optional[Dict[str, float]],
                                   *, is_superflex: bool = False,
                                   num_teams: int = 12,
                                   draft_type: str = "",
                                   values_by_player: Optional[Dict[str, float]] = None,
                                   adp_map: Optional[Dict[str, float]] = None,
                                   adp_basis: Optional[str] = None,
                                   adp_window_drafts: Optional[int] = None,
                                   adp_segment_season: Optional[int] = None,
                                   adp_high_picks: Optional[Dict[str, int]] = None) -> Optional[dict]:
    """Rebuild a stale (pre-``GRADE_SUMMARY_VERSION``) summary with the
    current shared grader, for readers serving a persisted summary.

    The segment ADP map the original build used is recovered from the
    summary itself: each graded pick stored ``adp_diff = pick_no -
    avg_pick``, so ``avg_pick = pick_no - adp_diff``. Picks the old
    summary never graded stay ungraded. Returns the rebuilt summary, or
    None when there is nothing to rebuild from (no summary, or it is
    already current), so the caller keeps the persisted one.

    ``adp_map`` (version 8): a caller that can read the corpus passes
    the draft's CURRENT segment map (true team count, date-windowed
    basis) and it replaces the recovered map wholesale -- the
    recovered map bakes in whatever segment the original build used,
    which is exactly what's wrong for a draft stored with the wrong
    team count (its diffs recover the wrong segment's ADP). Players
    the fresh map does not cover grade as missing_value rather than
    silently keeping the old segment's number."""
    if not summary or summary.get("version") == GRADE_SUMMARY_VERSION:
        return None
    per_pick = summary.get("per_pick") or {}
    if not per_pick:
        return None
    if adp_map is None:
        adp_map = {}
        for p in picks:
            pid = str(p.get("player_id") or "")
            entry = per_pick.get(pid) or {}
            diff = entry.get("adp_diff")
            if diff is None or p.get("pick_no") is None:
                continue
            try:
                adp_map[pid] = float(p["pick_no"]) - float(diff)
            except (TypeError, ValueError):
                continue
    if not adp_map:
        return None
    return build_grade_summary(
        picks, adp_map, positions,
        is_superflex=bool(is_superflex), num_teams=int(num_teams or 12),
        draft_type=str(draft_type or ""), ppg_by_player=ppg_by_player,
        values_by_player=values_by_player,
        adp_basis=adp_basis, adp_window_drafts=adp_window_drafts,
        adp_segment_season=adp_segment_season,
        adp_high_picks=adp_high_picks)


# ── Coverage cube (Batch 2B) ──────────────────────────────────────────
#
# Aggregates per-summary coverage blocks into a per-(season, segment)
# cube for grading/backtest reports: % of picks graded plus the reason
# breakdown for the rest. Counts always sum to the pick total, and the
# percentage shares are largest-remainder rounded to 0.1 so they sum
# to exactly 100.0. Summaries persisted before Batch 2B carry no
# coverage data; they are counted separately as ``uncounted_drafts``
# and never folded into the percentages silently.


def coverage_counts(summary: Optional[dict]) -> Optional[Dict[str, int]]:
    """{code: count} for one summary (``graded`` plus every reason), or
    None when the summary carries no coverage data (pre-2B). Prefers
    the stored roll-up; falls back to counting per-pick entries so a
    summary whose roll-up was stripped still counts."""
    if not summary:
        return None
    block = summary.get("coverage")
    if isinstance(block, dict) and block.get("total"):
        counts = {COVERAGE_GRADED: int(block.get("graded") or 0)}
        reasons = block.get("reasons") or {}
        for code in COVERAGE_REASONS:
            counts[code] = int(reasons.get(code) or 0)
        return counts
    per_pick = summary.get("per_pick") or {}
    if not per_pick:
        return None
    if not any("coverage" in (e or {}) for e in per_pick.values()):
        return None
    counts = {COVERAGE_GRADED: 0, **{c: 0 for c in COVERAGE_REASONS}}
    for entry in per_pick.values():
        code = (entry or {}).get("coverage") or COVERAGE_MISSING_VALUE
        counts[code if code in counts else COVERAGE_MISSING_VALUE] += 1
    return counts


def _pct_shares(counts: Dict[str, int], total: int) -> Dict[str, float]:
    """Percentage shares at 0.1 precision summing to exactly 100.0
    (largest-remainder). All-zero when total is 0."""
    if total <= 0:
        return {k: 0.0 for k in counts}
    exact = {k: (v * 1000.0 / total) for k, v in counts.items()}  # tenths
    floors = {k: int(v) for k, v in exact.items()}
    remainder = 1000 - sum(floors.values())
    by_frac = sorted(counts, key=lambda k: (-(exact[k] - floors[k]), k))
    for k in by_frac[:remainder]:
        floors[k] += 1
    return {k: floors[k] / 10.0 for k in counts}


def coverage_cube(rows) -> dict:
    """Build the coverage cube from (season, segment, summary) rows.

    Returns {"cells": {(season, segment): cell}, "overall": cell,
    "uncounted_drafts": int} where a cell is {"total", "graded",
    "reasons": {code: count}, "graded_pct", "reason_pct": {code: pct}}
    and graded_pct + sum(reason_pct) == 100.0 whenever total > 0.
    """
    cells: Dict[tuple, Dict[str, int]] = {}
    overall: Dict[str, int] = {COVERAGE_GRADED: 0,
                               **{c: 0 for c in COVERAGE_REASONS}}
    uncounted = 0
    for season, segment, summary in rows:
        counts = coverage_counts(summary)
        if counts is None:
            uncounted += 1
            continue
        cell = cells.setdefault(
            (season, segment),
            {COVERAGE_GRADED: 0, **{c: 0 for c in COVERAGE_REASONS}})
        for code, n in counts.items():
            cell[code] += n
            overall[code] += n

    def _cell(counts: Dict[str, int]) -> dict:
        total = sum(counts.values())
        shares = _pct_shares(counts, total)
        return {
            "total": total,
            "graded": counts[COVERAGE_GRADED],
            "reasons": {c: counts[c] for c in COVERAGE_REASONS},
            "graded_pct": shares[COVERAGE_GRADED],
            "reason_pct": {c: shares[c] for c in COVERAGE_REASONS},
        }

    return {
        "cells": {k: _cell(v) for k, v in sorted(
            cells.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1])))},
        "overall": _cell(overall),
        "uncounted_drafts": uncounted,
    }


def format_coverage_header(cube: dict) -> str:
    """The report header: one line per (season, segment) cell plus an
    overall line, each naming the graded % and the reason breakdown."""
    def _line(label: str, cell: dict) -> str:
        parts = [f"{label}: {cell['graded_pct']:.1f}% graded "
                 f"(n={cell['total']})"]
        for code in COVERAGE_REASONS:
            if cell["reasons"].get(code):
                parts.append(f"{code} {cell['reason_pct'][code]:.1f}%")
        return " — ".join([parts[0], ", ".join(parts[1:])]) if len(parts) > 1 \
            else parts[0]

    lines = ["Coverage (share of picks graded, by segment/season):"]
    for (season, segment), cell in (cube.get("cells") or {}).items():
        lines.append("  " + _line(f"{season} {segment}", cell))
    lines.append("  " + _line("ALL", cube.get("overall") or
                               {"total": 0, "graded_pct": 0.0,
                                "reasons": {}, "reason_pct": {}}))
    if cube.get("uncounted_drafts"):
        lines.append(f"  ({cube['uncounted_drafts']} draft(s) predate "
                     "coverage tracking and are not in these shares.)")
    return "\n".join(lines)
