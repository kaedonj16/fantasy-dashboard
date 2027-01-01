"""Autopilot plan builder: real lineup plans from the site's own engines.

A plan is the diff between the team's current ESPN lineup (fresh,
cache-free read through :mod:`dashboard_services.providers.espn_writes`)
and the optimal lineup from ``utils.lineups.assign_optimal_lineup``, fed
by the blended start score exactly as the Start/Sit pool computes it
(``utils.start_sit_score.compute_start_score`` over the daily
start-score bundles, with the projection cap, return-from-absence shade,
and handcuff lead adjustments the pool applies; the matchup factor comes
from the same rank table the pool uses, neutral on any failure, which is
the pool's own fallback rule). No new formulas live here.

Guardrails applied at plan time (re-checked again at execution):

- Locked players (ESPN ``lineupLocked``) are pinned: their slot instance
  leaves the optimizer entirely, so no move can touch them (guardrail 6).
- Schedule-locked players are pinned the same way: a player whose NFL
  team's game has kicked off by plan time (per the real slate in
  autopilot_schedule, mapped through his ESPN proTeamId / bundle team)
  is locked for planning even when ESPN's flag has not caught up, and
  a schedule-locked bench player is never promoted. This is what keeps
  a Thursday-morning plan sane in Thanksgiving week, when a Wednesday
  game is already final and three more kickoffs land before Sunday.
- No-game players are priced like pool-excluded ones: when the week's
  slate is complete and a player's team has no kickoff in it (and the
  bundle does not call it a bye), his game was moved out of the week,
  so a starter scores 0.0 (the optimizer benches him) and a bench
  player is never promoted. A partial slate never triggers this.
- Stale Out tags are cross-checked before they bench anyone: when a
  player's Out designation is contradicted by a full practice in his
  own start-score bundle, the tag is judged stale and he is scored as
  available (the Dec 30, 2026 Brown benching: bundle still Out a day
  after he cleared, 0.0 behind a 7.0 starter). A projection alone
  never overrides the tag, a limited practice never does, and roster
  designations (IR / PUP / NFI) never do; see
  ``_stale_status_override``.
- Protected players are never benched by a plan (Kaedon's Phase 1
  decision): a protected starter is pinned to his slot. A protected bench
  player may still be promoted; protection binds benching and drops only.
- Starters who cannot be mapped to a canonical player or have no
  start-score bundle are pinned rather than guessed about; unscored bench
  players are simply never promoted.
- ``problem_slots_only`` (the Auto scope setting): only swap groups that
  fill an empty slot or bench an empty/bye/injured problem starter are
  kept (guardrail 5).
- No minimum-gain guardrail: a preference swap with any positive
  start-score gain is planned and executable, exactly as the optimal
  solver recommends it. Only zero or negative gain preference swaps
  are dropped, as churn. There is no per-league gain setting; any
  legacy stored value for one is ignored (see autopilot_store).
- IR slots ride the same proven ROSTER/LINEUP path (a LINEUP item's
  slot ids are generic; IR is slot 21): a healthy, scored player
  sitting on IR joins the optimizer pool like a bench player and can
  be activated into the lineup, and a cannot-play player (Out / IR /
  PUP / NFI, with slot 21 in his ESPN eligibleSlots) who is displaced
  from the lineup or parked on the bench is proposed to the IR slot
  instead of the bench when one is free. Protected and locked players
  are never moved to IR. No new transaction shape is involved.
- Coverage gaps: when the plan's final lineup still starts a player
  on bye (or with no game this week), a player who cannot play
  (Out / IR / PUP / NFI) with no bench cover, or leaves a starting
  slot empty, because no rostered player can fill the slot at a real
  score, the plan carries an explicit ``coverage_gaps`` item for the
  slot instead of silently starting the zero. Each gap names a
  RANKED list of free-agent pickup targets (best first, up to
  ``MAX_GAP_TARGETS``, by the same start score, from a read-only
  pool read) for the Phase 1.5 waiver cascade to walk down. Gaps are
  information, never executable moves: no pickup is ever planned as
  a LINEUP item.
- Waiver upgrades: a healthy starter whose slot has a free agent
  outscoring him by the x1.05 waiver bar gets a ``waiver_upgrades``
  item in the same shape (starter + ranked clearing targets), for
  the same cascade. Protected and locked starters are never
  upgrade targets, and upgrades are skipped under
  ``problem_slots_only``.

Plans are keyed to ESPN's ``scoringPeriodId`` from the roster read, never
the site's week number (plan doc risk note). For ESPN the scoring period
is the NFL week, which is also the start-score bundle week; the site's
own start/sit code treats them interchangeably
(``espn_api._espn_current_scoring_week``).

One open plan per league: persisting a plan supersedes the previous open
plan (guardrail 9). Every plan build writes a "planned" audit entry per
swap group.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set

from dashboard_services import autopilot_store as store
from dashboard_services.providers import espn_writes

logger = logging.getLogger(__name__)

BENCH_SLOT = espn_writes.BENCH_SLOT
IR_SLOT = espn_writes.IR_SLOT

#: ESPN injuryStatus -> the site's status vocabulary (find_lineup_issues /
#: start_sit_pool_excluded speak Sleeper-style statuses).
_ESPN_INJURY_MAP = {
    "ACTIVE": "",
    "PROBABLE": "",
    "QUESTIONABLE": "Questionable",
    "DAY_TO_DAY": "Questionable",
    "DOUBTFUL": "Doubtful",
    "OUT": "Out",
    "INJURY_RESERVE": "IR",
    "SUSPENSION": "Suspended",
    "PUP": "PUP",
    "NFI": "NFI",
}

#: Canonical slot name -> ESPN lineupSlotId (espn_api._ESPN_LINEUP_SLOT_IDS
#: inverted through _ESPN_SLOT_TO_SLEEPER). Used when a slot instance has
#: no current occupant to learn its id from (empty slots).
_CANONICAL_SLOT_IDS = {
    "QB": 0, "RB": 2, "RB_WR": 3, "WR": 4, "WR_TE": 5, "TE": 6,
    "SUPER_FLEX": 7, "DEF": 16, "K": 17, "FLEX": 23,
}

_PLAN_POSITIONS = ("QB", "RB", "WR", "TE", "K", "DEF")

#: Position labels other sources use for a plan position: the player
#: index (and therefore the start-score bundles built from it) stores
#: kickers as "PK", and some feeds label defenses "DST". Normalized
#: at the scoring seam (_player_score) so a kicker or defense can
#: never silently score None just because his bundle carries the
#: other label (the Dec 22 ROS bug class: kickers stored as "PK"
#: were skipped by every surface that only looked for "K").
_POS_NORM = {"PK": "K", "DST": "DEF"}


def _normalize_pos(pos) -> str:
    pos = str(pos or "").upper()
    return _POS_NORM.get(pos, pos)


#: The waiver-upgrade bar: a free-agent target must beat the starter
#: he would displace by this factor to be proposed. Mirrors
#: autopilot_cascade.WAIVER_BAR (the placement-time bar against the
#: drop candidate); the two must stay equal so a target the plan
#: proposes is a target placement will actually take.
WAIVER_UPGRADE_BAR = 1.05

#: Live statuses (site vocabulary) that make a player IR-move
#: eligible when ESPN also lists the IR slot in his eligibleSlots:
#: the Start/Sit pool exclusion set (Out / IR / PUP / NFI).
_IR_MOVE_STATUSES = {"Out", "IR", "PUP", "NFI"}

#: Pickup targets carried per coverage gap, best first: the Phase 1.5
#: waiver cascade claims the top target, then walks down this list on
#: later days when a claim fails, so the list is a short ranked bench
#: of options, not a single name.
MAX_GAP_TARGETS = 5


def _is_out_designation(status) -> bool:
    """True when an exclusion status is the weekly Out designation, as
    opposed to a roster designation (IR / PUP / NFI). Only the weekly
    designation can go stale on a player who has actually cleared: a
    designated-to-return player can log full practices for weeks while
    still ineligible to play, so roster designations are never
    second-guessed by the stale-status cross-check below."""
    s = str(status or "").upper()
    return "OUT" in s and not any(k in s for k in ("IR", "PUP", "NFI"))


def _bundle_full_practice(bundle: dict) -> bool:
    """The bundle's own practice signal says he practiced in full.

    Practice participation rides the same Sleeper refresh as the
    bundle's injury_status (players index -> bundle), normalized with
    the news-signals vocabulary. A full practice is the cleared
    signal: a player the week's report cycle has actually ruled out
    does not log one.
    """
    raw = bundle.get("practice_participation")
    if not raw:
        return False
    try:
        from dashboard_services.news_signals import normalize_practice

        return normalize_practice(str(raw)) == "full"
    except Exception:
        return str(raw).strip().lower().startswith("full")


def _stale_status_override(bundle: dict, status) -> bool:
    """Cross-check an exclusion-driving Out tag against the fresher
    evidence in the same bundle before the tag benches the player.

    The Dec 30, 2026 Chase Brown benching: his bundle still said Out
    a day after he cleared with full practices, carrying a 12.7
    projection in the same bundle, and the 0.0 the stale tag produced
    benched him behind a 7.0 starter (and, on the cascade side, priced
    the drop that #4077's keep-worth reprice later fixed). The tag is
    judged stale only on affirmative evidence he is playing: a full
    practice in the same bundle. A projection alone never overrides
    (a genuinely out player can carry a stale positive projection),
    a limited practice never overrides, and roster designations
    (IR / PUP / NFI) never override.
    """
    return _is_out_designation(status) and _bundle_full_practice(bundle)


def _score_text(value) -> str:
    """One-decimal start score for human-facing copy (audit details),
    matching how the queue renders scores; the raw float never
    reaches copy."""
    try:
        return f"{float(value):.1f}"
    except (TypeError, ValueError):
        return str(value)


def _slot_canonical_name(slot_id: int) -> str:
    """Canonical slot name for an ESPN lineupSlotId."""
    try:
        from dashboard_services.providers.espn_api import (
            _ESPN_LINEUP_SLOT_IDS,
            _map_espn_slot_name,
        )

        label = _ESPN_LINEUP_SLOT_IDS.get(int(slot_id))
        if label:
            return _map_espn_slot_name(label) or label
    except Exception:
        pass
    for name, sid in _CANONICAL_SLOT_IDS.items():
        if sid == int(slot_id):
            return name
    return ""


def _def_rank(season: int, pos: str, opponent) -> tuple:
    """Matchup rank (1 = easiest) + defense count, pool-identical source.

    Any failure leaves the factor neutral (None, 32), the same fallback
    the Start/Sit pool applies.
    """
    if not opponent:
        return None, 32
    try:
        from app import _matchup_rank_table, _norm_sched_team

        rank_map, total, _ri, _iz = _matchup_rank_table(int(season), pos)
        rank_map = rank_map or {}
        rank = rank_map.get(_norm_sched_team(opponent)) or rank_map.get(opponent)
        return rank, total or 32
    except Exception:
        return None, 32


def _player_score(canon_pid: str, bundles: Dict[str, dict], season: int,
                  live_status: Optional[str]) -> Optional[Dict[str, Any]]:
    """One player's blended start score from his bundle, pool-identical.

    Returns {"score", "pos", "excluded"} or None when there is no bundle
    (no honest score exists). ``excluded`` marks the IR/Out/PUP/NFI pool
    exclusion; such a player scores 0.0 so the optimizer benches him, and
    callers must never promote him from the bench. One exception, flagged
    as ``stale_status`` on the result: an Out designation the same
    bundle's full-practice signal contradicts is judged stale (see
    :func:`_stale_status_override`) and the player is scored as
    available instead of priced 0.0 on the tag alone.

    The dict also carries the bundle's raw legs -- ``proj_pts`` (the
    site's projection for the week), ``recent_ppg`` (actual scoring
    over his last 3 played games) and ``played_games`` -- unadjusted,
    exactly as the start/sit surfaces show them. The blended score
    dilutes those legs (projection blended with last-4 form at a 20%
    weight, the form factor capped at +/-8%), so a caller deciding a
    roster swap head-to-head (the cascade's upgrade gate) needs the
    legs themselves, not just the blend. A leg the bundle does not
    carry comes back None, never a guessed number.
    """
    bundle = bundles.get(str(canon_pid))
    if not isinstance(bundle, dict):
        return None
    from utils.start_sit_score import (
        cap_projection,
        compute_start_score,
        feed_priced_replacement,
        lead_adjusted_last4_ppg,
        lead_adjusted_score_inputs,
        rb_fillin_floor,
        return_adjusted_projection,
        start_sit_pool_excluded,
    )

    pos = _normalize_pos(bundle.get("pos"))
    if pos not in _PLAN_POSITIONS:
        return None

    def _leg(key):
        try:
            value = bundle.get(key)
            return None if value is None else float(value)
        except (TypeError, ValueError):
            return None

    legs = {
        "proj_pts": _leg("proj_pts"),
        "recent_ppg": _leg("recent_ppg"),
        "played_games": _leg("played_games"),
    }
    status = live_status or bundle.get("injury_status")
    stale_status = False
    if start_sit_pool_excluded(status):
        if _stale_status_override(bundle, status):
            # The tag is stale (see _stale_status_override): score him
            # as carrying no exclusion designation instead of pricing
            # him 0.0 on the tag alone. The result is flagged so the
            # plan can name the cross-check rather than silently
            # disagreeing with the feeds.
            stale_status = True
            logger.info(
                "autopilot: stale %s tag overridden by full practice "
                "for pid=%s; scoring him as available", status, canon_pid)
            status = ""
        else:
            return {"score": 0.0, "pos": pos, "excluded": True,
                    "stale_status": False, **legs}

    lead_pid = bundle.get("lead_pid")
    lead_bundle: Dict[str, Any] = {}
    lead_status = None
    lead_bye = False
    released = False
    if lead_pid:
        lead_bundle = bundles.get(str(lead_pid)) or {}
        lead_status = lead_bundle.get("injury_status")
        lead_bye = (bool(lead_bundle.get("on_bye")) if lead_bundle
                    else bool(bundle.get("on_bye")))
        # Feed-priced replacement (2026-12-17): pool-identical with
        # the ranked pools -- the feed publishes no line at all for
        # the lead while pricing this player as the room's starter,
        # so the cap and lead adjustments stand down (see
        # utils.start_sit.feed_priced_replacement).
        released = feed_priced_replacement(
            bundle.get("proj_pts") or 0.0, lead_bundle.get("proj_pts"),
            lead_bundle.get("season_ppg"))

    proj = cap_projection(bundle.get("proj_pts") or 0.0,
                          bundle.get("exp_last4_ppg"),
                          lead_released=released)
    proj = return_adjusted_projection(proj, bundle.get("absence_weeks"))
    last4 = bundle.get("last4_ppg")
    recent = bundle.get("recent_ppg") or 0.0
    season_ppg = bundle.get("season_ppg") or 0.0
    usage = bundle.get("usage_delta")
    trend = bundle.get("snap_trend")

    if lead_pid:
        last4 = lead_adjusted_last4_ppg(
            last4, bundle.get("last4_ppg_lead"), lead_pid,
            lead_status=lead_status, lead_on_bye=lead_bye,
            lead_released=released)
        (proj, recent, season_ppg, usage, trend) = lead_adjusted_score_inputs(
            proj, recent, season_ppg, usage, trend,
            season_ppg_lead=bundle.get("season_ppg_lead"),
            recent_ppg_lead=bundle.get("recent_ppg_lead"),
            usage_delta_lead=bundle.get("usage_delta_lead"),
            snap_trend_lead=bundle.get("snap_trend_lead"),
            lead_pid=lead_pid, lead_status=lead_status, lead_on_bye=lead_bye,
            lead_released=released)

    # Scoring inputs that the K/DEF trim below can neutralize; skill
    # positions pass the bundle's values through untouched.
    imp = bundle.get("implied_total")
    opp_imp = bundle.get("opp_implied_total")
    bust = bundle.get("bust_rate")
    weather = bundle.get("weather_kind")
    oline = bundle.get("oline_index")
    exp_plays = bundle.get("expected_team_plays")
    avg_plays = bundle.get("league_average_plays")
    role_conf = bundle.get("role_confidence")
    if pos in ("K", "DEF"):
        # Trimmed K/DEF scoring (2026-12-17 audit), identical to the
        # pool's trim in app.start_score_pool_scores -- this scorer is
        # pool-identical by contract, so it trims where the pool trims:
        # DEF keeps only the inverted opponent-total Vegas leg, K
        # keeps only the weather leg, every other leg neutralized.
        last4 = None
        recent = 0.0
        season_ppg = 0.0
        usage = None
        bust = None
        weather = None if pos == "DEF" else weather
        oline = None
        exp_plays = None
        avg_plays = None
        role_conf = None
        if pos == "K":
            imp = None
            opp_imp = None

    def_rank, def_total = _def_rank(season, pos, bundle.get("opponent"))
    if pos in ("K", "DEF"):
        # No matchup-rating rows exist for K/DEF today, and the trim
        # keeps the tiebreaker out even if rows appear: one leg only.
        def_rank, def_total = None, None
    try:
        score, _factors, _demotion = compute_start_score(
            proj,
            on_bye=bool(bundle.get("on_bye")),
            recent_ppg=recent,
            season_ppg=season_ppg,
            last4_ppg=last4,
            def_rank=def_rank,
            def_total=def_total,
            usage_delta=usage,
            usage_season_avg=bundle.get("usage_season_avg"),
            injury_status=status,
            played_games=bundle.get("played_games"),
            implied_total=imp,
            opp_implied_total=opp_imp,
            bust_rate=bust,
            weather_kind=weather,
            position=pos,
            oline_index=oline,
            expected_team_plays=exp_plays,
            league_average_plays=avg_plays,
            role_confidence=role_conf,
            snap_trend=trend,
            low_total_team=bool(bundle.get("low_total_team")),
        )
    except Exception:
        logger.debug("autopilot start score failed pid=%s", canon_pid, exc_info=True)
        return None
    if pos == "RB":
        # Fill-in floor (2026-12-21), pool-identical with the ranked
        # pools: a fill-in RB whose room's touch lead is not playing
        # is floored at his raw projection (the bundle's proj_pts,
        # before the cap / return / lead adjustments above). The
        # touch lead's status and line come from his bundle, exactly
        # as the season lead's do above. See
        # utils.start_sit.rb_fillin_floor.
        tl_pid = bundle.get("rb_touch_lead_pid")
        if tl_pid:
            tl_bundle = bundles.get(str(tl_pid)) or {}
            score = rb_fillin_floor(
                score, bundle.get("proj_pts") or 0.0,
                touch_lead_pid=tl_pid,
                lead_status=tl_bundle.get("injury_status"),
                lead_proj_pts=tl_bundle.get("proj_pts"))
    return {"score": float(score or 0.0), "pos": pos, "excluded": False,
            "stale_status": stale_status, **legs}


def _league_globals_from_payload(payload: dict) -> Dict[str, Any]:
    """Scoring settings + canonical roster positions from the raw payload.

    Mirrors espn_api.get_league_globals, but sourced from the payload the
    plan already read with the acting account's credentials (get_league_
    globals resolves credentials through the Flask session instead, which
    a cron / service caller does not have).
    """
    from dashboard_services.providers.espn_api import (
        expand_espn_lineup_slot_counts,
        normalize_espn_scoring_items,
    )
    from utils.league_scoring import normalize_league_scoring

    settings_node = payload.get("settings") or {}
    scoring_items = (
        (settings_node.get("scoringSettings") or {}).get("scoringItems") or []
    )
    scoring_settings: Dict[str, Any] = {
        "rec": 0.0, "pass_yd": 0.04, "pass_td": 4.0, "pass_int": -2.0,
        "rush_yd": 0.1, "rush_td": 6.0, "rec_yd": 0.1, "rec_td": 6.0,
        "fum_lost": -2.0, "2pt": 2.0, "fg_0_19": 3.0, "fg_20_29": 3.0,
        "fg_30_39": 3.0, "fg_40_49": 4.0, "fg_50p": 5.0, "xpt": 1.0,
    }
    scoring_settings.update(normalize_espn_scoring_items(scoring_items))
    try:
        scoring_settings = normalize_league_scoring("espn", scoring_settings)
    except Exception:
        logger.debug("autopilot normalize_league_scoring failed", exc_info=True)
    slot_counts = (settings_node.get("rosterSettings") or {}).get("lineupSlotCounts")
    roster_positions = expand_espn_lineup_slot_counts(slot_counts)
    return {"scoring_settings": scoring_settings, "roster_positions": roster_positions}


def _group_items(items: List[Dict[str, Any]], by_pid: Dict[int, dict]) -> List[Dict[str, Any]]:
    """Group LINEUP items into swap units (connected via starter slots).

    A direct swap, and any chain that runs through starter slots (bench
    player takes a slot whose occupant reshuffles into another slot whose
    occupant goes to the bench), is one unit: it is the smallest set of
    items that can be accepted or executed independently.
    """
    parent = {it["player_id"]: it["player_id"] for it in items}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a in items:
        for b in items:
            if a is b:
                continue
            if a["to_slot"] == b["from_slot"] and a["to_slot"] != BENCH_SLOT:
                union(a["player_id"], b["player_id"])
            if a["from_slot"] == b["to_slot"] and a["from_slot"] != BENCH_SLOT:
                union(a["player_id"], b["player_id"])

    groups: Dict[int, List[Dict[str, Any]]] = {}
    for it in items:
        groups.setdefault(find(it["player_id"]), []).append(it)

    swaps = []
    for group_items in groups.values():
        ins, outs = [], []
        delta = 0.0
        for it in group_items:
            info = by_pid[it["player_id"]]
            entry = {
                "player_id": it["player_id"],
                "canon_id": info.get("canon_id"),
                "name": info.get("name"),
                "pos": info.get("pos"),
                "score": info.get("score"),
                "from_slot": it["from_slot"],
                "to_slot": it["to_slot"],
            }
            # IR counts as "off the active roster" on both sides: a
            # player entering the lineup from the bench OR the IR slot
            # is an "in"; a starter shelved to the bench OR the IR
            # slot is an "out".
            if it["from_slot"] in (BENCH_SLOT, IR_SLOT) \
                    and it["to_slot"] not in (BENCH_SLOT, IR_SLOT):
                ins.append(entry)
                delta += float(info.get("score") or 0.0)
            elif it["to_slot"] in (BENCH_SLOT, IR_SLOT) \
                    and it["from_slot"] not in (BENCH_SLOT, IR_SLOT):
                outs.append(entry)
                delta -= float(info.get("score") or 0.0)
        swaps.append({
            "items": group_items,
            "in": ins,
            "out": outs,
            "delta": round(delta, 2),
        })
    swaps.sort(key=lambda s: -s["delta"])
    return swaps


def _ir_capacity(payload: dict) -> int:
    """How many IR slots the league has (0 when it has none)."""
    counts = (
        ((payload or {}).get("settings") or {}).get("rosterSettings") or {}
    ).get("lineupSlotCounts") or {}
    try:
        return int(counts.get(str(IR_SLOT)) or counts.get(IR_SLOT) or 0)
    except (TypeError, ValueError):
        return 0


def _ir_move_eligible(info: dict, protected: Set[int]) -> bool:
    """Whether a cannot-play player may be proposed to the IR slot.

    All four gates are hard: his live status is an IR-class status
    (Out / IR / PUP / NFI), ESPN itself lists the IR slot among his
    eligible slots (the league's own eligibility rule, and the same
    check execution revalidation applies), he is not protected
    (protected players are never shelved by Autopilot), and he is not
    locked by either ESPN's flag or the real schedule.
    """
    entry = info["entry"]
    if entry["player_id"] in protected:
        return False
    if entry["locked"] or info["sched_locked"]:
        return False
    if info.get("injury_status") not in _IR_MOVE_STATUSES:
        return False
    return IR_SLOT in (entry.get("eligible_slots") or [])


def _waiver_clear_label(clear_ms) -> Optional[str]:
    """Human label for a waiver clear timestamp (epoch ms), ET."""
    try:
        ms = int(clear_ms)
    except (TypeError, ValueError):
        return None
    from datetime import datetime, timezone

    dt = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    try:
        from zoneinfo import ZoneInfo

        dt = dt.astimezone(ZoneInfo("America/New_York"))
        return dt.strftime("%a %-I:%M %p ET")
    except Exception:
        return dt.strftime("%a %H:%M UTC")


def _rank_gap_targets(account_id, league_id, season, period,
                      scoring_settings, gaps, entries, bundles,
                      espn_to_canon, *, transport=None):
    """Fill each gap's ranked pickup target list from the FA pool.

    One read-only pool read serves every gap. Targets are ranked by
    the same blended start score the lineup optimizer uses (bundles
    loaded under the league's own scoring settings, exactly like the
    roster bundles), best first, capped at MAX_GAP_TARGETS per gap; a
    player who cannot play himself (pool-excluded status) or has no
    honest score is never a target. Any failure (no pool read,
    unmapped players) leaves the gaps with whatever targets could be
    scored, possibly none: the gap itself is the plan item, targets
    are best-effort. Mutates the gap dicts in place.
    """
    if not gaps:
        return
    try:
        pool = espn_writes.read_free_agent_pool(
            account_id, league_id, season, transport=transport
        )
    except Exception:
        logger.debug("autopilot FA pool read failed", exc_info=True)
        return
    from dashboard_services.providers.espn_api import resolve_espn_player_id
    from utils.lineups import slot_eligible_positions

    rostered = {e["player_id"] for e in entries}
    candidates: Dict[str, dict] = {}
    for p in pool:
        if p["player_id"] in rostered:
            continue
        try:
            canon = resolve_espn_player_id(p["player_id"], espn_to_canon)
        except Exception:
            canon = None
        if not canon:
            continue
        candidates.setdefault(str(canon), p)

    merged = dict(bundles)
    if candidates:
        try:
            from data_building.start_score_bundle import (
                load_start_score_bundles_for_scoring,
            )

            fa_bundles = load_start_score_bundles_for_scoring(
                int(season), int(period), scoring_settings,
                list(candidates),
            ) or {}
            merged.update(fa_bundles)
        except Exception:
            logger.debug("autopilot FA bundle load failed", exc_info=True)

    scored_targets: List[dict] = []
    for canon, p in candidates.items():
        live_status = _ESPN_INJURY_MAP.get(
            str(p.get("injury_status") or "").upper(), p.get("injury_status") or ""
        )
        scored = _player_score(canon, merged, int(season), live_status)
        if scored is None or scored["excluded"] or float(scored["score"]) <= 0:
            continue
        scored_targets.append({
            "player_id": p["player_id"],
            "canon_id": canon,
            "name": p["name"],
            "pos": scored["pos"],
            "score": round(float(scored["score"]), 2),
            "availability": (
                "free_agent" if p["status"] == "FREEAGENT" else "waivers"
            ),
            "waiver_clear": _waiver_clear_label(p.get("waiver_clear_ms")),
        })

    for gap in gaps:
        eligible_pos = slot_eligible_positions(gap["slot"])
        ranked = [t for t in scored_targets if t["pos"] in eligible_pos]
        ranked.sort(key=lambda t: (-t["score"], t["name"]))
        gap["targets"] = ranked[:MAX_GAP_TARGETS]


def build_plan(account_id, platform, league_id, season, *, transport=None,
               persist: bool = True, now=None) -> Dict[str, Any]:
    """Build (and by default persist) the current Autopilot plan.

    Returns a dict with a ``status``: "off" / "paused" / "kill_switch"
    (nothing planned), "no_moves" (plan persisted, lineup already
    optimal), or "planned" (plan persisted with swap groups). The plan
    dict itself is under ``plan`` when one was persisted.
    """
    settings = store.get_settings(account_id, platform, league_id, season)
    mode = settings["mode"]
    if mode == "off":
        return {"status": "off", "swaps": []}
    if store.get_kill_switch(account_id):
        return {"status": "kill_switch", "swaps": []}
    if settings["paused"]:
        return {"status": "paused", "swaps": []}
    if not settings["lineups_enabled"]:
        return {"status": "lineups_disabled", "swaps": []}

    from dashboard_services.providers.espn_api import (
        ESPN_PROTEAMID_TO_ABBR,
        _espn_to_canon_cached,
        resolve_espn_player_id,
    )
    from utils.lineups import assign_optimal_lineup, find_lineup_issues, starting_slots

    state = espn_writes.read_lineup_state(
        account_id, league_id, season, transport=transport
    )
    payload = state["payload"]
    period = state["scoring_period_id"]

    # --- Schedule locks --------------------------------------------------
    # Teams whose game has kicked off by plan time, from the real slate.
    # Any failure (or no slate) leaves the set empty: ESPN's own lock
    # flags still apply, and an unknown kickoff never locks a player.
    from datetime import datetime, timezone

    plan_now = now or datetime.now(timezone.utc)
    if plan_now.tzinfo is None:
        plan_now = plan_now.replace(tzinfo=timezone.utc)
    sched_locked_teams: Set[str] = set()
    week_kickoffs: Dict[str, Any] = {}
    slate_complete = False
    try:
        from dashboard_services import autopilot_schedule

        sched_locked_teams = autopilot_schedule.schedule_locked_teams(
            int(season), int(period), plan_now
        )
        week_kickoffs = autopilot_schedule.kickoffs_by_team(
            int(season), int(period)
        ) or {}
        slate_complete = autopilot_schedule.slate_is_complete(week_kickoffs)
    except Exception:
        logger.debug("autopilot schedule locks unavailable", exc_info=True)
    try:
        from utils.nfl import norm_sched_team
    except Exception:
        def norm_sched_team(t):  # type: ignore[misc]
            return str(t or "").upper().strip()

    def _entry_team_code(entry: dict, bundle_team: str) -> str:
        raw = str(entry.get("team") or "").strip()
        if raw.lstrip("-").isdigit():
            abbr = ESPN_PROTEAMID_TO_ABBR.get(int(raw))
            if abbr:
                return norm_sched_team(abbr)
        return norm_sched_team(bundle_team)
    entries = state["entries"]
    globals_ = _league_globals_from_payload(payload)
    roster_positions = globals_["roster_positions"]
    if not roster_positions:
        return {"status": "no_roster_positions", "swaps": []}
    slots = starting_slots(roster_positions)

    # --- Canonical mapping + scores -------------------------------------
    espn_to_canon = _espn_to_canon_cached()
    canon_of: Dict[int, Optional[str]] = {}
    for e in entries:
        try:
            canon_of[e["player_id"]] = resolve_espn_player_id(
                e["player_id"], espn_to_canon
            )
        except Exception:
            canon_of[e["player_id"]] = None

    canon_pids = [c for c in canon_of.values() if c]
    bundles: Dict[str, dict] = {}
    if canon_pids:
        from data_building.start_score_bundle import (
            load_start_score_bundles_for_scoring,
        )

        bundles = load_start_score_bundles_for_scoring(
            int(season), int(period), globals_["scoring_settings"], canon_pids
        ) or {}

    protected: Set[int] = set(settings["protected_player_ids"] or [])
    by_pid: Dict[int, dict] = {}
    for e in entries:
        canon = canon_of[e["player_id"]]
        live_status = _ESPN_INJURY_MAP.get(
            str(e.get("injury_status") or "").upper(), e.get("injury_status") or ""
        )
        scored = _player_score(canon, bundles, int(season), live_status) if canon else None
        bundle = bundles.get(str(canon)) if canon else None
        # A status the scoring seam judged stale (Out tag contradicted
        # by a full practice) is not the plan's effective status: the
        # player is treated as available everywhere the plan reads the
        # tag (issue detection, IR-move eligibility, upgrade copy),
        # exactly as his score already treats him.
        stale_status = bool((scored or {}).get("stale_status"))
        raw_status = live_status or (bundle or {}).get("injury_status") or ""
        team_code = _entry_team_code(e, str((bundle or {}).get("team") or ""))
        # No game this week: the slate is complete, this team has no
        # kickoff in it, and the bundle does not call it a bye. That is
        # a game moved out of the week (postponement / reschedule)
        # whose bundle still prices a game that will not be played.
        # Treat the player exactly like a pool-excluded one: a starter
        # scores 0.0 so the optimizer benches him, and a bench player
        # is never promoted. Only ever fires on a complete slate, so a
        # partial schedule load can never zero a roster.
        no_game = bool(
            slate_complete and team_code and team_code not in week_kickoffs
            and not (bundle or {}).get("on_bye")
        )
        eff_score = (scored or {}).get("score")
        eff_excluded = bool((scored or {}).get("excluded"))
        if no_game and eff_score is not None:
            eff_score = 0.0
            eff_excluded = True
        by_pid[e["player_id"]] = {
            "entry": e,
            "canon_id": canon,
            "name": e["name"],
            "pos": (scored or {}).get("pos")
                   or _normalize_pos((bundle or {}).get("pos"))
                   or e.get("position"),
            "score": eff_score,
            "excluded": eff_excluded,
            "on_bye": bool((bundle or {}).get("on_bye")),
            "no_game": no_game,
            "team": team_code,
            "sched_locked": bool(team_code) and team_code in sched_locked_teams,
            "injury_status": "" if stale_status else raw_status,
            "stale_status": stale_status,
        }

    # --- Slot instances and the current assignment ----------------------
    # Instances are the ordered starting slots. Each instance learns its
    # ESPN slot id from its current occupant when it has one.
    instances: List[Dict[str, Any]] = []
    by_slot_name: Dict[str, List[dict]] = {}
    for e in entries:
        if e["slot"] in (BENCH_SLOT, IR_SLOT):
            continue
        by_slot_name.setdefault(_slot_canonical_name(e["slot"]), []).append(e)
    for name in slots:
        pool = by_slot_name.get(name) or []
        occupant = pool.pop(0) if pool else None
        instances.append({
            "name": name,
            "espn_slot_id": (occupant["slot"] if occupant is not None
                             else _CANONICAL_SLOT_IDS.get(name)),
            "occupant": occupant,
        })

    def _pinned(entry: dict) -> bool:
        if entry["locked"]:
            return True
        if by_pid[entry["player_id"]]["sched_locked"]:
            return True
        if entry["player_id"] in protected:
            return True
        info = by_pid[entry["player_id"]]
        return info["canon_id"] is None or info["score"] is None

    # --- Problem slots (find_lineup_issues + bye flags) ------------------
    starters_in_order: List[str] = []
    player_info: Dict[str, dict] = {}
    for inst in instances:
        occ = inst["occupant"]
        starters_in_order.append(str(occ["player_id"]) if occ else "0")
        if occ is not None:
            info = by_pid[occ["player_id"]]
            if info["canon_id"]:
                player_info[info["canon_id"]] = {
                    "name": info["name"],
                    "team": info["team"],
                    "injury_status": info["injury_status"],
                }
    # find_lineup_issues keys player_info by the ids in `starters`; the
    # engine speaks canonical ids, so run it in canonical space.
    canon_starters = [
        (by_pid[int(pid)]["canon_id"] or "0") if pid != "0" else "0"
        for pid in starters_in_order
    ]
    issues = find_lineup_issues(canon_starters, player_info)
    problem_instances: Set[int] = set()
    espn_of_canon = {v: k for k, v in canon_of.items() if v}
    for idx, inst in enumerate(instances):
        occ = inst["occupant"]
        if occ is None:
            problem_instances.add(idx)
            continue
        info = by_pid[occ["player_id"]]
        if info["on_bye"]:
            problem_instances.add(idx)
            issues.append({
                "kind": "bye",
                "pid": info["canon_id"] or str(occ["player_id"]),
                "name": info["name"],
                "detail": f"{info['name']} is on bye",
            })
        if info.get("no_game"):
            problem_instances.add(idx)
            issues.append({
                "kind": "no_game",
                "pid": info["canon_id"] or str(occ["player_id"]),
                "name": info["name"],
                "detail": f"{info['name']} has no game this week "
                          "(his game was moved out of the week)",
            })
    issue_pids = {str(i.get("pid")) for i in issues}
    problem_pids: Set[int] = {
        espn_of_canon[p] for p in issue_pids if p in espn_of_canon
    }

    # --- Optimize over the unpinned pool --------------------------------
    unpinned_instances = [
        i for i, inst in enumerate(instances)
        if inst["occupant"] is None or not _pinned(inst["occupant"])
    ]
    opt_slots = [instances[i]["name"] for i in unpinned_instances]
    pts_map: Dict[str, float] = {}
    pos_map: Dict[str, str] = {}
    pool_pids: List[str] = []
    for i in unpinned_instances:
        occ = instances[i]["occupant"]
        if occ is not None:
            info = by_pid[occ["player_id"]]
            pts_map[info["canon_id"]] = float(info["score"])
            pos_map[info["canon_id"]] = info["pos"]
            pool_pids.append(info["canon_id"])
    for e in entries:
        if e["slot"] not in (BENCH_SLOT, IR_SLOT):
            continue
        info = by_pid[e["player_id"]]
        if info["canon_id"] is None or info["score"] is None:
            continue
        if info["sched_locked"]:
            continue  # his game has kicked off; he cannot be promoted
        if info["excluded"] or float(info["score"]) <= 0:
            continue  # never promote an excluded or zero-score bench player
        # Bench players and healthy IR players alike: an IR occupant
        # who passes these same checks is an activation candidate. An
        # IR player the optimizer does not assign keeps his IR slot
        # (see the target assignment below); he is never benched.
        pts_map[info["canon_id"]] = float(info["score"])
        pos_map[info["canon_id"]] = info["pos"]
        pool_pids.append(info["canon_id"])

    target_slot: Dict[int, int] = {e["player_id"]: e["slot"] for e in entries}
    if opt_slots and pool_pids:
        # Superflex QB leg: pts_map holds start scores, so a QB's
        # value for the OP/SUPER_FLEX comparison is re-anchored to
        # his bundle projection (see utils.lineups
        # .superflex_solver_scores). 1QB leagues are untouched.
        _sf_proj_map = {}
        for _cpid in pool_pids:
            _bun = bundles.get(str(_cpid)) or {}
            if _bun.get("proj_pts") is not None:
                try:
                    _sf_proj_map[str(_cpid)] = float(_bun["proj_pts"])
                except (TypeError, ValueError):
                    continue
        optimal = assign_optimal_lineup(
            pts_map, pos_map, opt_slots, pool_pids,
            superflex_proj_map=_sf_proj_map or None)
        assigned: Dict[str, int] = {}
        for inst_idx, canon in zip(unpinned_instances, optimal["assignment"]):
            if canon:
                assigned[str(canon)] = instances[inst_idx]["espn_slot_id"]
        assigned_espn = {
            espn_of_canon[c]: slot for c, slot in assigned.items() if c in espn_of_canon
        }
        for pid, slot_id in assigned_espn.items():
            target_slot[pid] = slot_id
        pool_espn = {espn_of_canon[c] for c in pool_pids if c in espn_of_canon}
        for pid in pool_espn:
            if pid not in assigned_espn and by_pid[pid]["entry"]["slot"] != IR_SLOT:
                target_slot[pid] = BENCH_SLOT

    # --- IR fold-in: displaced cannot-play starters ---------------------
    # A starter this plan benches who cannot play (Out / IR / PUP /
    # NFI) and is IR-eligible goes to the IR slot instead of the bench
    # when one is free: same swap group, same LINEUP item shape,
    # strictly better roster state. Activations in this same plan
    # free their IR slots first.
    ir_capacity = _ir_capacity(payload)
    if ir_capacity > 0:
        ir_free = ir_capacity - sum(
            1 for e in entries if e["slot"] == IR_SLOT
        )
        ir_free += sum(
            1 for e in entries
            if e["slot"] == IR_SLOT
            and target_slot.get(e["player_id"]) != IR_SLOT
        )
        for e in entries:
            if ir_free <= 0:
                break
            pid = e["player_id"]
            if target_slot.get(pid) != BENCH_SLOT:
                continue
            if e["slot"] in (BENCH_SLOT, IR_SLOT):
                continue  # only starters displaced by this plan
            if _ir_move_eligible(by_pid[pid], protected):
                target_slot[pid] = IR_SLOT
                ir_free -= 1

    # --- Diff into LINEUP items, group into swaps ------------------------
    items: List[Dict[str, Any]] = []
    for e in entries:
        pid = e["player_id"]
        if target_slot.get(pid, e["slot"]) != e["slot"]:
            items.append({
                "player_id": pid,
                "from_slot": e["slot"],
                "to_slot": target_slot[pid],
            })
    swaps = _group_items(items, by_pid)
    # Pure slot reshuffles (no player enters or leaves the starting
    # lineup, zero score change) are churn, not a plan: drop them. Their
    # instances keep their current occupants, which stays legal and does
    # not affect any surviving group.
    swaps = [s for s in swaps if s["in"] or s["out"]]
    # No minimum-gain guardrail (Kaedon, 2026-12-23): Autopilot
    # executes the optimal lineup exactly, so any preference swap
    # with a positive start-score gain survives, however small
    # (+0.8, +0.6, +0.1 all execute). The earlier floors (a 1.0
    # projected-gain guardrail, then the alignment sweep's 0.5
    # coin-flip floor) are removed. A preference swap at zero or
    # negative gain is churn, not a recommended move: drop it.
    # Hard-issue moves are NOT swaps and are never floored out: a
    # group that fills an empty slot (more ins than outs) or benches
    # a player who cannot play (excluded, zero score, bye, or no
    # game) survives at any delta.
    def _is_preference_swap(swap):
        if len(swap["in"]) > len(swap["out"]):
            return False
        for entry in swap["out"]:
            info = by_pid.get(entry["player_id"]) or {}
            if (info.get("excluded") or info.get("on_bye")
                    or info.get("no_game")
                    or not float(info.get("score") or 0.0) > 0):
                return False
        return True

    swaps = [s for s in swaps
             if not _is_preference_swap(s) or float(s["delta"]) > 0]
    items = [it for swap in swaps for it in swap["items"]]

    if settings["problem_slots_only"]:
        kept = []
        for swap in swaps:
            touches_problem = False
            for it in swap["items"]:
                if it["from_slot"] == BENCH_SLOT and it["to_slot"] != BENCH_SLOT:
                    # Promotion: qualifies when it fills an empty instance
                    # or takes a problem starter's slot instance.
                    for idx in unpinned_instances:
                        if instances[idx]["espn_slot_id"] == it["to_slot"] and (
                            idx in problem_instances
                            or (instances[idx]["occupant"] is not None
                                and instances[idx]["occupant"]["player_id"] in problem_pids)
                        ):
                            touches_problem = True
                if it["to_slot"] in (BENCH_SLOT, IR_SLOT) \
                        and it["player_id"] in problem_pids:
                    touches_problem = True
            if touches_problem:
                kept.append(swap)
        swaps = kept
        items = [it for swap in swaps for it in swap["items"]]

    # --- Standalone IR moves (bench players) ----------------------------
    # A cannot-play player parked on the bench gets his own IR group
    # when a slot is free after the lineup swaps are settled (the
    # surviving items fix the projected IR occupancy exactly).
    # Skipped under problem_slots_only: that scope is starters only.
    if not settings["problem_slots_only"] and ir_capacity > 0:
        occupancy = sum(1 for e in entries if e["slot"] == IR_SLOT)
        for it in items:
            if it["to_slot"] == IR_SLOT:
                occupancy += 1
            if it["from_slot"] == IR_SLOT:
                occupancy -= 1
        ir_free = ir_capacity - occupancy
        moved = {it["player_id"] for it in items}
        for e in entries:
            if ir_free <= 0:
                break
            pid = e["player_id"]
            if e["slot"] != BENCH_SLOT or pid in moved:
                continue
            info = by_pid[pid]
            if not _ir_move_eligible(info, protected):
                continue
            item = {"player_id": pid, "from_slot": BENCH_SLOT,
                    "to_slot": IR_SLOT}
            items.append(item)
            swaps.append({
                "kind": "ir",
                "items": [item],
                "in": [],
                "out": [],
                "ir": [{
                    "player_id": pid,
                    "canon_id": info.get("canon_id"),
                    "name": info.get("name"),
                    "pos": info.get("pos"),
                    "score": info.get("score"),
                    "from_slot": BENCH_SLOT,
                    "to_slot": IR_SLOT,
                }],
                "delta": 0.0,
            })
            ir_free -= 1

    # --- Coverage gaps ----------------------------------------------------
    # The lineup this plan leaves behind: the snapshot with the plan's
    # items applied. A starting slot whose final occupant is on bye or
    # has no game this week (or which ends empty) is a hole no
    # rostered player could fill at a real score: name it, with ranked
    # pickup targets, instead of silently starting the zero.
    final_slot = {e["player_id"]: e["slot"] for e in entries}
    for it in items:
        final_slot[it["player_id"]] = it["to_slot"]
    final_by_slot: Dict[int, List[int]] = {}
    for e in entries:
        final_by_slot.setdefault(final_slot[e["player_id"]], []).append(
            e["player_id"])
    coverage_gaps: List[Dict[str, Any]] = []
    final_occupants: Dict[int, Optional[int]] = {}
    for idx, inst in enumerate(instances):
        if inst["espn_slot_id"] is None:
            continue  # a slot id we cannot learn: never guess about it
        slot_pool = final_by_slot.get(inst["espn_slot_id"]) or []
        occupant_pid = slot_pool.pop(0) if slot_pool else None
        final_occupants[idx] = occupant_pid
        if occupant_pid is None:
            coverage_gaps.append({
                "kind": "coverage_gap", "slot": inst["name"],
                "slot_id": inst["espn_slot_id"], "reason": "empty",
                "starter_id": None, "starter_name": None, "targets": [],
            })
            continue
        info = by_pid[occupant_pid]
        reason = None
        if info["on_bye"]:
            reason = "bye"
        elif info.get("no_game"):
            reason = "no_game"
        elif info.get("excluded") and occupant_pid not in protected \
                and not info["entry"]["locked"] \
                and not info.get("sched_locked"):
            # Out / IR / PUP / NFI starter the plan could not cover
            # from the bench: he is still sitting in the slot at a
            # zero, so the slot is a fillable hole, exactly like an
            # empty one. Protected or locked starters are pinned by
            # guardrail and are never gap targets: Autopilot cannot
            # legally move them, so naming a pickup for their slot
            # would promise a fill it cannot make.
            reason = "out"
        if reason:
            coverage_gaps.append({
                "kind": "coverage_gap", "slot": inst["name"],
                "slot_id": inst["espn_slot_id"], "reason": reason,
                "starter_id": occupant_pid, "starter_name": info["name"],
                "targets": [],
            })

    # --- Waiver upgrades --------------------------------------------------
    # A healthy, active starter can still be the wrong starter: when
    # a free agent at his slot outscores him by the waiver bar, the
    # plan names a waiver upgrade (same shape as a coverage gap, with
    # the starter's score attached) for the cascade to work. This is
    # the "needed a new kicker" case: the K is rostered and playing,
    # so no coverage gap ever fired, and the upgrade was never even
    # proposed. Skipped under problem_slots_only (that scope is
    # problem slots only) and for protected / locked starters, who
    # can never be displaced.
    waiver_upgrades: List[Dict[str, Any]] = []
    if not settings["problem_slots_only"]:
        gap_slot_ids = {g["slot_id"] for g in coverage_gaps}
        for idx, inst in enumerate(instances):
            if inst["espn_slot_id"] is None \
                    or inst["espn_slot_id"] in gap_slot_ids:
                continue
            occupant_pid = final_occupants.get(idx)
            if occupant_pid is None:
                continue
            info = by_pid[occupant_pid]
            if occupant_pid in protected or info["entry"]["locked"] \
                    or info.get("sched_locked"):
                continue
            if info.get("excluded") or info["on_bye"] \
                    or info.get("no_game"):
                continue
            starter_score = info.get("score")
            if starter_score is None or float(starter_score) <= 0:
                continue
            waiver_upgrades.append({
                "kind": "waiver_upgrade", "slot": inst["name"],
                "slot_id": inst["espn_slot_id"], "reason": "upgrade",
                "starter_id": occupant_pid, "starter_name": info["name"],
                "starter_score": round(float(starter_score), 2),
                "targets": [],
            })
    if coverage_gaps or waiver_upgrades:
        _rank_gap_targets(
            account_id, league_id, season, period,
            globals_["scoring_settings"],
            coverage_gaps + waiver_upgrades, entries, bundles,
            espn_to_canon, transport=transport,
        )
        # An upgrade target only counts when it clears the bar
        # against the starter it displaces; anything under it is
        # churn, and an upgrade with no clearing target is dropped.
        kept_upgrades = []
        for upgrade in waiver_upgrades:
            bar = WAIVER_UPGRADE_BAR * float(upgrade["starter_score"])
            upgrade["targets"] = [
                t for t in upgrade["targets"]
                if float(t["score"]) >= bar
            ]
            if upgrade["targets"]:
                kept_upgrades.append(upgrade)
        waiver_upgrades = kept_upgrades

    plan = {
        "team_id": state["team_id"],
        "scoring_period": period,
        "mode": mode,
        "snapshot": state["snapshot"],
        "swaps": swaps,
        "lineup_items": items,
        "issues": issues,
        "coverage_gaps": coverage_gaps,
        "waiver_upgrades": waiver_upgrades,
    }
    if not persist:
        return {"status": "planned" if swaps else "no_moves", "plan": plan}

    saved = store.save_plan(account_id, platform, league_id, season, plan)
    for swap in swaps:
        for entry in swap["in"]:
            store.record_audit(
                account_id, platform, league_id, season, "planned",
                plan_id=saved["id"], scoring_period=period, mode=mode,
                player_id=entry["player_id"], player_name=entry["name"],
                from_slot=entry["from_slot"], to_slot=entry["to_slot"],
                score_delta=swap["delta"],
                detail=f"Start score {_score_text(entry.get('score'))} in, "
                       f"{', '.join(o['name'] for o in swap['out'])} out",
            )
    for swap in swaps:
        for entry in swap.get("ir") or []:
            store.record_audit(
                account_id, platform, league_id, season, "planned",
                plan_id=saved["id"], scoring_period=period, mode=mode,
                player_id=entry["player_id"], player_name=entry["name"],
                from_slot=entry["from_slot"], to_slot=entry["to_slot"],
                score_delta=0.0,
                detail=f"Move to IR: {entry['name']} is "
                       f"{by_pid[entry['player_id']]['injury_status']} "
                       "and the IR slot is open",
            )
    for gap in coverage_gaps:
        if gap["reason"] == "bye":
            what = f"{gap['starter_name']} is on bye"
        elif gap["reason"] == "no_game":
            what = f"{gap['starter_name']} has no game this week"
        elif gap["reason"] == "out":
            what = f"{gap['starter_name']} cannot play this week"
        else:
            what = "the slot is empty"
        detail = (
            f"Coverage gap at {gap['slot']}: {what}; no rostered "
            "player can fill the slot"
        )
        if gap["targets"]:
            detail += f". Top pickup target: {gap['targets'][0]['name']}"
        store.record_audit(
            account_id, platform, league_id, season, "planned",
            plan_id=saved["id"], scoring_period=period, mode=mode,
            player_id=gap.get("starter_id"),
            player_name=gap.get("starter_name"),
            from_slot=gap["slot_id"], to_slot=gap["slot_id"],
            detail=detail,
        )
    for upgrade in waiver_upgrades:
        top = upgrade["targets"][0]
        store.record_audit(
            account_id, platform, league_id, season, "planned",
            plan_id=saved["id"], scoring_period=period, mode=mode,
            player_id=upgrade.get("starter_id"),
            player_name=upgrade.get("starter_name"),
            from_slot=upgrade["slot_id"], to_slot=upgrade["slot_id"],
            detail=(
                f"Waiver upgrade at {upgrade['slot']}: {top['name']} "
                f"(start score {_score_text(top['score'])}) outscores "
                f"the starter {upgrade['starter_name']} "
                f"({_score_text(upgrade['starter_score'])}) by more "
                "than the x1.05 waiver bar"
            ),
        )
    return {
        "status": "planned" if swaps else "no_moves",
        "plan": saved,
    }
