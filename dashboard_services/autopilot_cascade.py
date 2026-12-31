"""Autopilot waiver cascade (Phase 1.5): coverage gaps become claims.

The plan builder (PR #3377) names the starting slots no rostered
player can fill (bye / no game / empty / cannot-play) and ranks up
to five pickup targets per gap. It also names waiver upgrades
(2026-12-24): a healthy starter, K and DEF included, whom a free
agent outscores by the x1.05 waiver bar. Both seed cascades here,
in the same shape. This module works that list on Kaedon's cadence
(2026-12-02), plus the same-pass step the lineup runs and Run now
invoke (run_league_cascade has no evening gate of its own; only the
standalone evening pass is evening-gated):

- Seeding happens on every evening pass: a fresh plan's coverage
  gaps become cascades the evening they are first seen. Tuesday is
  the normal weekly start, but a gap that appears mid-week (late
  injury news, a plan first built mid-week, a league enabled
  mid-week) enters the cascade that same evening instead of waiting
  for the next Tuesday, after the games it was for.
- If a claim fails at processing, the next evening re-checks and
  claims the next target, cascading day by day until the spot is
  filled or the targets run out.
- A target who is a free agent (not on waivers) is added instantly at
  the placement pass instead of claimed.

State lives in autopilot_store's autopilot_waiver_cascades table: one
row per (league, week, gap slot), with the ordered targets, the
current index, the placed claim's id, and a per-attempt history.

Modes and gates bind exactly like lineup execution: Off does nothing,
Approve proposes each step in the page queue for the user's Accept,
Auto places on schedule with no tap. The PRO gate (autopilot_access),
both kill switches (account + league pause), and the league's
waivers_enabled toggle are re-checked before every step. Credentials
resolve strictly per acting account through espn_writes, as everywhere
else in Autopilot.

Guardrails enforced here, at placement time, against fresh reads:

- No trades, ever (there is no trade shape in espn_writes).
- Protected players are never dropped; neither is a coverage
  gap's own starter (the cascade fills a roster spot, it does not
  churn the starter) nor a player the source plan is about to start.
  A waiver UPGRADE cascade is the one exception by design: its whole
  job is displacing the starter, so when the starter is a legal drop
  (not protected, not locked, not plan-promoted) he is the drop and
  the bar is checked against his score.
- The x1.05 waiver bar: when a pickup needs a drop, the target's
  blended start score must clear 1.05 x the drop candidate's score.
  A target who cannot clear it is skipped for the next target, the
  same way an unavailable target is. With an open roster slot there
  is no displaced player, so any honestly scored target clears.
- The upgrade comparison (2026-12-30): an UPGRADE cascade is a
  swap, so clearing the bar is not enough -- the pickup must also
  be at least as good as the player he displaces on projection,
  on recent form (actual PPG over his last 3 played games), and,
  when both are priced, on keep-worth (see _upgrade_verdict). The
  blend dilutes the first two legs and carries no value at all,
  which is how in-form starters were dropped for spike weeks.
  Coverage-gap fills are not swaps and are never gated by it.
- Drop order is keep-worth, not start score (Kaedon, 2026-12-30):
  the drop is the player worth the least to keep, where
  keep-worth is his Kaedon-served player value in the league's
  format split across the bench cover at his position (the sole
  bench backup at a position carries its whole bench value; each
  of two bench WRs carries half). One comparison, no thresholds:
  start score plays no part, so a player out for two weeks is
  not the drop for that reason (Chase Brown, league 887776065,
  dropped 2026-12-30 under the old score order to fund a K
  claim); a sole backup's keep-worth is undiscounted, so he is
  not dropped over a deeper bench spot of similar value; and a
  super-low-value player's keep-worth is near zero whatever his
  position, so he is naturally the drop. An exact keep-worth tie
  breaks on positional standing in the served table (deeper =
  more replaceable). A candidate with no served value sorts
  behind every valued candidate and is logged: missing data
  never makes a player the easiest drop. Only when NO candidate
  carries a served value does the legacy start-score order
  return, and that is logged too. The x1.05 bar above still
  compares start scores, but it prices the pickup against the
  player actually dropped: a claim-worthiness check, not the
  drop order.
- FAAB caps bind at execution: the bid is the league's minimum bid,
  and a claim is not placed when the bid would breach the per-claim
  cap, the weekly cap (bids on this week's pending + won claims), or
  the team's remaining budget.
- Verify by re-read after every write; a failed verification pauses
  the league, exactly like a lineup verification failure.
- Any ESPN rejection stops the cascade for that gap and surfaces it.
  Nothing is retried blind and no fallback drop is ever chained.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from dashboard_services import (
    autopilot_notify,
    autopilot_preview,
    autopilot_store as store,
)
from dashboard_services.providers import espn_writes

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

#: The waiver bar (spec guardrail 3): a pickup that displaces a
#: rostered player must beat that player's blended start score by
#: this factor.
WAIVER_BAR = 1.05

#: Cascade work happens on evening passes (ET): Tuesday-evening
#: placement, then a daily evening outcome check + next placement.
EVENING_HOUR_ET = 17

_DAY_INDEX = {
    "MONDAY": 0, "TUESDAY": 1, "WEDNESDAY": 2, "THURSDAY": 3,
    "FRIDAY": 4, "SATURDAY": 5, "SUNDAY": 6,
}

BENCH_SLOT = espn_writes.BENCH_SLOT


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _as_utc(now: Optional[datetime]) -> datetime:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _gates(account_id, platform, league_id, season):
    """(settings, None) when the cascade may act for this league,
    else (settings-or-None, refusal reason). Every gate lineup
    execution checks, plus the waivers toggle."""
    if not autopilot_preview.autopilot_access(
            account_id, platform, league_id, season):
        return None, "no_access"
    settings = store.get_settings(account_id, platform, league_id, season)
    if str(settings.get("mode") or "off") == "off":
        return settings, "off"
    if store.get_kill_switch(account_id):
        return settings, "kill_switch"
    if settings.get("paused"):
        return settings, "paused"
    if not settings.get("waivers_enabled"):
        return settings, "waivers_off"
    return settings, None


def _audit(account_id, platform, league_id, season, action, cascade, *,
           player_id=None, player_name=None, detail=None,
           verification=None, espn_status=None):
    store.record_audit(
        account_id, platform, league_id, season, action,
        plan_id=cascade.get("plan_id"),
        scoring_period=cascade.get("scoring_period"),
        mode=None, player_id=player_id, player_name=player_name,
        from_slot=cascade.get("gap_slot_id"),
        to_slot=cascade.get("gap_slot_id"),
        detail=detail, verification=verification, espn_status=espn_status,
    )


def _append_attempt(cascade: Dict[str, Any], now: datetime, **attempt) -> Dict[str, Any]:
    """Append one attempt record to the cascade and persist it."""
    now_et = _as_utc(now).astimezone(ET)
    record = {
        "at": now_et.isoformat(),
        "day": now_et.date().isoformat(),
    }
    record.update(attempt)
    attempts = list(cascade.get("attempts") or []) + [record]
    updated = store.update_cascade(cascade["id"], attempts=attempts)
    if updated is not None:
        cascade.update(updated)
    else:
        cascade["attempts"] = attempts
    return cascade


def _current_period(account_id, league_id, season, transport) -> int:
    payload, _creds = espn_writes.read_league_payload(
        account_id, league_id, season, transport=transport)
    return espn_writes.current_scoring_period(payload)


def _scores(account_id, league_id, season, period, state,
            pool_entries=()) -> Dict[int, Dict[str, Any]]:
    """Blended start scores for the roster entries in ``state`` plus
    any pool entries, keyed by ESPN player id: {score, excluded,
    canon}. Mirrors the plan builder's bundle loading exactly (same
    scoring settings from the payload, same _player_score), so a
    cascade decision prices players the way the planner did. Any
    failure leaves scores empty: callers treat unscored as 0.0 for
    drop ranking and as unavailable for targets.

    Each entry also carries the raw legs _player_score read off the
    bundle -- ``proj`` (the week's projection), ``recent`` (actual
    PPG over the last 3 played games) and ``games`` (played games
    behind that recent mark) -- for the upgrade gate's head-to-head
    comparison; a leg the bundle does not carry is None."""
    out: Dict[int, Dict[str, Any]] = {}
    try:
        from dashboard_services import autopilot_plan
        from dashboard_services.providers.espn_api import (
            _espn_to_canon_cached,
            resolve_espn_player_id,
        )
        from data_building.start_score_bundle import (
            load_start_score_bundles_for_scoring,
        )

        globals_ = autopilot_plan._league_globals_from_payload(
            state.get("payload") or {})
        espn_to_canon = _espn_to_canon_cached()
        wanted: Dict[int, Optional[str]] = {}
        live_status: Dict[int, str] = {}
        for entry in state.get("entries") or []:
            pid = int(entry["player_id"])
            try:
                wanted[pid] = resolve_espn_player_id(pid, espn_to_canon)
            except Exception:
                wanted[pid] = None
            live_status[pid] = autopilot_plan._ESPN_INJURY_MAP.get(
                str(entry.get("injury_status") or "").upper(),
                entry.get("injury_status") or "")
        for entry in pool_entries or []:
            pid = int(entry["player_id"])
            if pid in wanted:
                continue
            try:
                wanted[pid] = resolve_espn_player_id(pid, espn_to_canon)
            except Exception:
                wanted[pid] = None
            live_status[pid] = autopilot_plan._ESPN_INJURY_MAP.get(
                str(entry.get("injury_status") or "").upper(),
                entry.get("injury_status") or "")
        canon_pids = [c for c in wanted.values() if c]
        bundles: Dict[str, dict] = {}
        if canon_pids:
            bundles = load_start_score_bundles_for_scoring(
                int(season), int(period), globals_["scoring_settings"],
                canon_pids,
            ) or {}
        for pid, canon in wanted.items():
            if not canon:
                out[pid] = {"score": None, "excluded": False, "canon": None,
                            "proj": None, "recent": None, "games": None}
                continue
            scored = autopilot_plan._player_score(
                canon, bundles, int(season), live_status.get(pid))
            if scored is None:
                out[pid] = {"score": None, "excluded": False, "canon": canon,
                            "proj": None, "recent": None, "games": None}
            else:
                out[pid] = {
                    "score": float(scored["score"]),
                    "excluded": bool(scored["excluded"]),
                    "canon": canon,
                    "proj": scored.get("proj_pts"),
                    "recent": scored.get("recent_ppg"),
                    "games": scored.get("played_games"),
                }
    except Exception:
        logger.debug("autopilot cascade scoring failed", exc_info=True)
    return out


#: ESPN lineup slot id whose presence makes a league superflex for
#: served-value purposes: slot 7 is ESPN's OP slot, which espn_api
#: maps to the canonical SUPER_FLEX (autopilot_plan._CANONICAL_SLOT_IDS
#: carries the same id).
_SUPERFLEX_SLOT_ID = 7

#: Positional-rank sentinel for a valued player whose position group
#: cannot be ranked from the served table: treated as the most
#: replaceable standing, and only ever reached when his served value
#: exactly ties another candidate's.
_UNKNOWN_POS_RANK = 9999




def _drop_value_format(payload, platform):
    """(primary, fallback) served-value columns for this league.

    Mirrors the site's waiver-surface rule (app._waiver_value_keys):
    ESPN has no dynasty product, so an ESPN league prices off the
    redraft columns; an OP slot in the payload's lineup slot counts
    makes it superflex. The fallback is always the matching dynasty
    column, so a player missing a redraft price still ranks off his
    dynasty value instead of reading as unpriced.
    """
    from utils.trade import format_value_keys

    is_sf = _slot_counts(payload).get(_SUPERFLEX_SLOT_ID, 0) > 0
    is_redraft = str(platform or "").strip().lower() == "espn"
    return format_value_keys(is_redraft=is_redraft, is_sf=is_sf)


def _value_table(payload, platform):
    """The served-value table for this league's format:
    ({canon_id: row}, primary_key, fallback_key), or None when the
    values cannot be loaded (the failure is logged; callers treat
    every player as unpriced rather than guess a price). Shared by
    the drop order (_drop_value_data) and the upgrade gate
    (_upgrade_verdict), so both price players off the same read."""
    try:
        from dashboard_services.player_value_history import (
            load_current_values_from_db,
        )

        rows = load_current_values_from_db() or []
    except Exception:
        logger.warning(
            "autopilot cascade drop order: served values failed "
            "to load; falling back to start-score order",
            exc_info=True)
        return None
    primary, fallback = _drop_value_format(payload, platform)
    by_canon: Dict[str, dict] = {}
    for row in rows:
        if isinstance(row, dict) and row.get("id") is not None:
            by_canon[str(row["id"])] = row
    return by_canon, primary, fallback


def _served_value(canon, table):
    """One player's served value in the league's format, or None
    when he carries no price (no row, or no positive value in
    either column): an unpriced player never reads as zero."""
    if not canon or table is None:
        return None
    by_canon, primary, fallback = table
    row = by_canon.get(str(canon))
    if row is None:
        return None
    from utils.trade import row_format_value

    value = row_format_value(row, primary, fallback)
    return float(value) if value and value > 0 else None


def _priced_candidate(pid, entry, scores, table, entries):
    """(keep_worth, pos, canon) for one drop candidate, or None
    when he carries no served value (logged: he must never read
    as the easiest drop by default). Keep-worth is his served
    value split across the bench cover at his position -- see
    _drop_value_data for the doctrine."""
    canon = (scores.get(pid) or {}).get("canon")
    value = _served_value(canon, table)
    if value is None:
        logger.info(
            "autopilot cascade drop order: no served value "
            "for %s (espn pid %s); he sorts behind every valued "
            "candidate", entry.get("name"), pid)
        return None
    by_canon, _primary, _fallback = table
    row = by_canon.get(str(canon)) or {}
    from dashboard_services import autopilot_plan

    pos = autopilot_plan._normalize_pos(row.get("position"))
    # Bench cover at his position: how many OTHER bench players
    # share it. His keep-worth is his served value split across
    # that cover (himself included): the sole bench backup at a
    # position carries the position's whole bench value alone.
    entry_pos = str(entry.get("position") or "").upper()
    cover = sum(
        1 for e in entries or []
        if int(e["slot"]) == BENCH_SLOT
        and int(e["player_id"]) != pid
        and str(e.get("position") or "").upper() == entry_pos)
    return value / (1 + cover), pos, str(canon)


def _drop_value_data(candidates, scores, payload, platform, entries):
    """Keep-worth data for every drop candidate.

    Kaedon's ruling (2026-12-30): the drop is simply the player
    worth the least to keep, and it should just be logical about
    it. One comparison, no thresholds and no special cases:

        keep-worth = served value / (1 + other bench players
                      at his position)

    Served value is Kaedon's own FC+DP+WLS composite as served by
    player_value_history.load_current_values_from_db, read in the
    league's format (see _drop_value_format). Dividing by the
    bench cover at his position is value over replacement in
    roster terms: if he is the only bench RB, his whole value is
    at stake when he goes; if two bench WRs remain, each carries
    half the position's bench value, because the position still
    has cover either way. That one number produces each behavior
    Kaedon named, with no rule written for any of them:

    - Start score plays no part, so a player out for two weeks
      (start score at or near zero) is not the drop for that
      reason (Chase Brown, league 887776065, dropped 2026-12-30
      under the old start-score order to fund a K claim).
    - A sole backup's keep-worth is undiscounted, so he is not
      dropped over a deeper bench spot of similar value.
    - A super-low-value player's keep-worth is near zero whatever
      his position, so he is naturally the drop.

    Returns {espn_pid: (keep_worth, pos_rank)} for the candidates
    who carry a served value; pos_rank is his rank inside his
    position group in the served table and format (1 = the
    position's most valuable player) and only breaks exact
    keep-worth ties. A candidate with NO served value is absent
    from the result: _drop_sort_key ranks him behind every valued
    candidate, so an unpriced player never becomes the easiest
    drop by default; each such case is logged. Any failure loading
    values returns {} rather than guessing a price; _drop_sort_key
    then falls back to the legacy start-score order for the whole
    group, which is also what happens when no candidate is priced
    at all.
    """
    if len(candidates) < 2:
        return {}
    table = _value_table(payload, platform)
    if table is None:
        return {}
    by_canon, primary, fallback = table
    from dashboard_services import autopilot_plan
    from utils.trade import row_format_value

    valued: Dict[int, Any] = {}
    wanted_pos = set()
    for pid, _score, entry in candidates:
        priced = _priced_candidate(pid, entry, scores, table, entries)
        if priced is None:
            continue
        keep_worth, pos, canon = priced
        valued[pid] = (keep_worth, pos, canon)
        if pos:
            wanted_pos.add(pos)
    if not valued:
        logger.info(
            "autopilot cascade drop order: no drop candidate "
            "carries a served value; falling back to start-score "
            "order")
        return {}
    # Pool-wide positional ranks in the league's format, computed
    # only for the positions the candidates play.
    ranks: Dict[str, Dict[str, int]] = {}
    for pos in wanted_pos:
        group = [
            row for row in by_canon.values()
            if autopilot_plan._normalize_pos(row.get("position")) == pos
        ]
        group.sort(
            key=lambda r: row_format_value(r, primary, fallback),
            reverse=True)
        ranks[pos] = {str(r["id"]): i + 1 for i, r in enumerate(group)}
    out: Dict[int, Any] = {}
    for pid, (keep_worth, pos, canon) in valued.items():
        rank = ranks.get(pos, {}).get(canon, _UNKNOWN_POS_RANK)
        out[pid] = (keep_worth, rank)
    return out


def _drop_sort_key(candidate, drop_data):
    """Drop-candidate order (Kaedon, 2026-12-30): lowest
    keep-worth drops first, where keep-worth is served value
    split across the bench cover at his position (see
    _drop_value_data). An exact keep-worth tie breaks on
    positional standing (the deeper a player ranks at his
    position, the more replaceable he is), then name. Start score
    never orders valued candidates. A candidate with no served
    value sorts behind every valued candidate; among the unvalued
    the legacy start-score-then-name order applies, so when no
    candidate is priced at all the decision falls back to the
    pre-value order instead of the alphabet, and missing data
    still never makes a player the easiest drop."""
    pid, score, entry = candidate
    name = str(entry.get("name") or "")
    info = drop_data.get(pid)
    if info is None:
        return (1, score, 0, name)
    keep_worth, pos_rank = info
    return (0, keep_worth, -pos_rank, name)


def _upgrade_verdict(target_id, target_name, drop_pid, drop_entry, *,
                     scores, payload, platform, entries):
    """The upgrade comparison (Kaedon, 2026-12-30): is the pickup
    genuinely a better player to roster than the player he
    displaces? Returns None when the swap may fire, else the
    plain-language reason it may not.

    One comparison, three legs, no weights and no thresholds: the
    pickup must be at least as good as the drop on every leg that
    can speak --

    - projection: his projected points for this week (the site's
      own projection, the number start/sit shows);
    - recent form: his actual PPG over his last 3 played games.
      A multi-game average is what keeps one spike game from
      making an "upgrade": the spike is in the window, but it is
      one game of three, so a target whose case is one huge week
      on a weak base still trails a steady drop here;
    - value: when both players carry a served value, the
      pickup's value must at least match the drop's keep-worth
      (served value split across bench cover, #4077), so a
      valuable player is never churned for a rental.

    The x1.05 start-score bar still applies on top (checked by
    the caller): the legs keep the swap honest about WHO is
    better, the bar keeps it from firing on a coin flip. The
    blended start score alone could not do this job: it dilutes
    projection and form (a 20% last-4 blend, a form factor capped
    at +/-8%) and carries no value at all, which is how Hampton
    was dropped for Perine's spike week and Etienne for Tucker's
    (Dec 24-26, 2026): in both, the dropped player was the one
    producing, and no leg ever said so.

    Missing data fails safe toward NOT swapping, and is logged:
    a leg that cannot be read on either side (no projection, no
    played games behind the recent mark) blocks the swap, and so
    does a value leg priced on exactly one side -- an unpriced
    player never reads as worthless, so a priced player is never
    dropped for an unpriced one (or the reverse) on a guess. When
    NEITHER side is priced the value leg is simply silent: the
    served table prices no kickers or defenses at all, so a
    value requirement there would disable K/DEF upgrades
    outright; those swaps are decided by the projection and
    recent-form legs, which every bundle carries.

    Only upgrade cascades are gated here. A coverage-gap fill is
    not a swap -- the slot is empty -- so gap cascades never call
    this; their drop is chosen by keep-worth as before.
    """
    target = scores.get(target_id) or {}
    drop = scores.get(drop_pid) or {}
    target_name = target_name or "The pickup"
    drop_name = drop_entry.get("name") or "The rostered player"

    # --- Projection leg -------------------------------------------
    t_proj, d_proj = target.get("proj"), drop.get("proj")
    if t_proj is None or d_proj is None:
        logger.info(
            "autopilot cascade upgrade gate: no projection for "
            "%s or %s; swap held", target_name, drop_name)
        return (f"Not an upgrade: a projection is missing for "
                f"{target_name if t_proj is None else drop_name}, "
                "so the swap cannot be verified.")
    if t_proj < d_proj:
        return (f"Not an upgrade: {drop_name} projects for "
                f"{d_proj:.1f} this week, more than {target_name} "
                f"({t_proj:.1f}).")

    # --- Recent-form leg ------------------------------------------
    t_recent, d_recent = target.get("recent"), drop.get("recent")
    if t_recent is None or d_recent is None \
            or not target.get("games") or not drop.get("games"):
        logger.info(
            "autopilot cascade upgrade gate: no recent scoring "
            "for %s or %s; swap held", target_name, drop_name)
        return (f"Not an upgrade: recent scoring is missing for "
                f"{target_name if not target.get('games') else drop_name}, "
                "so the swap cannot be verified.")
    if t_recent < d_recent:
        return (f"Not an upgrade: {drop_name} has outscored "
                f"{target_name} over the last 3 played games "
                f"({d_recent:.1f} vs {t_recent:.1f} PPG).")

    # --- Value leg --------------------------------------------------
    table = _value_table(payload, platform)
    drop_kw = None
    if table is not None:
        priced = _priced_candidate(
            drop_pid, drop_entry, scores, table, entries)
        if priced is not None:
            drop_kw = priced[0]
    target_value = _served_value(target.get("canon"), table)
    if (target_value is None) != (drop_kw is None):
        logger.info(
            "autopilot cascade upgrade gate: served value priced "
            "on one side only (%s vs %s); swap held",
            target_name, drop_name)
        return (f"Not an upgrade: {target_name} and {drop_name} "
                "cannot both be priced, so the swap cannot be "
                "verified.")
    if target_value is not None and target_value < drop_kw:
        return (f"Not an upgrade: {target_name} is worth "
                f"{target_value:.0f} to keep against {drop_name}'s "
                f"keep-worth of {drop_kw:.0f}.")
    return None


def _slot_counts(payload: dict) -> Dict[int, int]:
    counts = (
        ((payload or {}).get("settings") or {}).get("rosterSettings") or {}
    ).get("lineupSlotCounts") or {}
    out: Dict[int, int] = {}
    for key, val in counts.items():
        try:
            out[int(key)] = int(val)
        except (TypeError, ValueError):
            continue
    return out


def _plan_promoted_ids(cascade: Dict[str, Any]) -> set:
    """Players the cascade's source plan is about to start: never
    drop candidates (dropping one would fight the lineup plan)."""
    plan_id = cascade.get("plan_id")
    if not plan_id:
        return set()
    try:
        plan = store.get_plan(plan_id)
    except Exception:
        return set()
    if not plan:
        return set()
    promoted = set()
    for group in plan.get("swaps") or []:
        for entry in group.get("in") or []:
            try:
                promoted.add(int(entry["player_id"]))
            except (TypeError, ValueError, KeyError):
                continue
    return promoted


def _weekly_bid_total(account_id, platform, league_id, season,
                      period: int) -> int:
    """FAAB bids committed this week: claims placed this scoring
    period that are still pending or were won. Lost claims never
    consume budget, so they do not count against the weekly cap."""
    total = 0
    for other in store.list_cascades(
            account_id, platform, league_id, season,
            scoring_period=period):
        for attempt in other.get("attempts") or []:
            if attempt.get("action") == "claim" \
                    and attempt.get("outcome") in ("placed", "won"):
                try:
                    total += int(attempt.get("bid") or 0)
                except (TypeError, ValueError):
                    continue
    return total


# ---------------------------------------------------------------------------
# Terminal transitions
# ---------------------------------------------------------------------------

def _stop(account_id, platform, league_id, season, cascade, reason, *,
          now, audit_action="failed", notify=True):
    """Halt the cascade for this gap and surface it."""
    store.update_cascade(
        cascade["id"], status="stopped", stop_reason=reason,
        claim_id=None, claim_target_id=None, claim_drop_id=None,
        claim_bid=None, claim_placed_at=None,
    )
    cascade["status"] = "stopped"
    cascade["stop_reason"] = reason
    targets = cascade.get("targets") or []
    index = int(cascade.get("current_index") or 0)
    current = targets[index] if index < len(targets) else {}
    _audit(account_id, platform, league_id, season, audit_action, cascade,
           player_id=current.get("player_id"),
           player_name=current.get("name"),
           detail=f"Waiver cascade for the {cascade.get('gap_slot')} gap "
                  f"stopped: {reason}")
    if notify:
        autopilot_notify.notify_cascade_event(
            account_id, platform, league_id, season, "stopped",
            week=cascade.get("scoring_period"),
            slot=cascade.get("gap_slot"), reason=reason,
            attempts=cascade.get("attempts"),
            targets=cascade.get("targets"))
    return {"outcome": "stopped", "cascade_id": cascade["id"],
            "detail": reason}


def _exhaust(account_id, platform, league_id, season, cascade, *, now):
    store.update_cascade(
        cascade["id"], status="exhausted",
        claim_id=None, claim_target_id=None, claim_drop_id=None,
        claim_bid=None, claim_placed_at=None,
    )
    cascade["status"] = "exhausted"
    _audit(account_id, platform, league_id, season, "skipped", cascade,
           detail=f"Waiver cascade for the {cascade.get('gap_slot')} gap "
                  "ran out of targets; the spot is still open.")
    autopilot_notify.notify_cascade_event(
        account_id, platform, league_id, season, "exhausted",
        week=cascade.get("scoring_period"), slot=cascade.get("gap_slot"),
        attempts=cascade.get("attempts"),
        targets=cascade.get("targets"))
    return {"outcome": "exhausted", "cascade_id": cascade["id"]}


def _refresh_plan_after_fill(account_id, platform, league_id, season,
                             cascade, *, transport=None):
    """Rebuild the stored plan after a fill so its coverage gaps stop
    reporting the slot the cascade just filled.

    The plan a pass works from is built before the cascade step runs,
    so the stored plan still shows the filled gap (with the pickup
    listed as a free-agent target) until something rebuilds it. A
    rebuild here makes the stored plan match the verified roster
    right away: the fresh roster read sees the pickup, so the gap is
    gone and the new player is in the next run's lineup math. Fill
    paths already run under the caller's per-league lock, so this
    calls build_plan directly, the same planning-only build the
    guardrail-flip refresh uses. Best effort: any failure leaves the
    previous plan in place and never changes the fill outcome (the
    page also reconciles gaps against cascade state at render).
    """
    try:
        period = int(cascade.get("scoring_period") or 0)
        if not period:
            return
        open_plan = store.get_open_plan(
            account_id, platform, league_id, season)
        if not open_plan:
            return
        if int(open_plan.get("scoring_period") or 0) != period:
            return
        slot_id = cascade.get("gap_slot_id")
        slot_name = str(cascade.get("gap_slot") or "")

        def _is_filled_gap(gap):
            if slot_id is not None and gap.get("slot_id") is not None:
                try:
                    return int(gap["slot_id"]) == int(slot_id)
                except (TypeError, ValueError):
                    pass
            return str(gap.get("slot") or "") == slot_name

        plan_items = list(open_plan.get("coverage_gaps") or []) \
            + list(open_plan.get("waiver_upgrades") or [])
        if not any(_is_filled_gap(gap) for gap in plan_items):
            return
        from dashboard_services import autopilot_plan

        autopilot_plan.build_plan(
            account_id, platform, league_id, season,
            transport=transport)
    except Exception:
        logger.warning(
            "autopilot cascade: plan refresh after fill failed for "
            "league %s", league_id, exc_info=True)


def _fill(account_id, platform, league_id, season, cascade, target, *,
          now, how: str, drop_name: Optional[str] = None,
          transport=None):
    store.update_cascade(cascade["id"], status="filled")
    cascade["status"] = "filled"
    if cascade.get("gap_reason") == "upgrade":
        fill_detail = (
            f"{target.get('name')} upgrades the "
            f"{cascade.get('gap_slot')} slot ({how}); verified by "
            "re-reading the roster.")
    else:
        fill_detail = (
            f"{target.get('name')} fills the "
            f"{cascade.get('gap_slot')} gap ({how}); verified by "
            "re-reading the roster.")
    _audit(account_id, platform, league_id, season, "executed", cascade,
           player_id=target.get("player_id"),
           player_name=target.get("name"),
           detail=fill_detail,
           verification="verified")
    if how in ("added", "won"):
        autopilot_notify.notify_cascade_event(
            account_id, platform, league_id, season, how,
            week=cascade.get("scoring_period"),
            slot=cascade.get("gap_slot"),
            target_name=target.get("name"), drop_name=drop_name,
            attempts=cascade.get("attempts"),
            targets=cascade.get("targets"))
    _refresh_plan_after_fill(
        account_id, platform, league_id, season, cascade,
        transport=transport)
    return {"outcome": "filled", "cascade_id": cascade["id"]}


# ---------------------------------------------------------------------------
# Seeding: coverage gaps from a fresh plan become cascades
# ---------------------------------------------------------------------------

def seed_cascades_from_plan(account_id, platform, league_id, season,
                            plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Create one cascade per coverage gap with targets on ``plan``,
    and one per waiver upgrade on it.

    The store's unique constraint dedups: re-seeding the same week
    never creates a second cascade for a gap. Gaps without targets
    seed nothing (there is no list to walk). Each created cascade is
    audited "planned". Returns the created rows.
    """
    created: List[Dict[str, Any]] = []
    if not plan:
        return created
    gap_items = list(plan.get("coverage_gaps") or []) \
        + list(plan.get("waiver_upgrades") or [])
    for gap in gap_items:
        targets = gap.get("targets") or []
        if not targets:
            continue
        row = store.create_cascade(account_id, platform, league_id, season, {
            "scoring_period": int(plan.get("scoring_period") or 0),
            "plan_id": plan.get("id"),
            "gap_slot": gap.get("slot"),
            "gap_slot_id": gap.get("slot_id"),
            "gap_reason": gap.get("reason"),
            "starter_id": gap.get("starter_id"),
            "starter_name": gap.get("starter_name"),
            "targets": targets,
            "status": "proposed",
        })
        if row is None:
            continue
        created.append(row)
        if gap.get("reason") == "upgrade":
            detail = (
                f"Waiver upgrade cascade for the {gap.get('slot')} "
                f"slot: {len(targets)} ranked targets over "
                f"{gap.get('starter_name')}, top target "
                f"{targets[0].get('name')}.")
        else:
            detail = (
                f"Waiver cascade for the {gap.get('slot')} gap: "
                f"{len(targets)} ranked targets, top target "
                f"{targets[0].get('name')}.")
        _audit(account_id, platform, league_id, season, "planned", row,
               player_id=targets[0].get("player_id"),
               player_name=targets[0].get("name"),
               detail=detail)
    return created


# ---------------------------------------------------------------------------
# Placement: claim or add the current target
# ---------------------------------------------------------------------------

def place_current_target(account_id, platform, league_id, season,
                         cascade_id, *, transport=None, now=None,
                         actor: str = "auto") -> Dict[str, Any]:
    """Place the cascade's current step: a WAIVER claim when the
    target is on waivers, an instant FREEAGENT add when he is not.

    Targets who vanished from the pool, lost their honest score, or
    cannot clear the x1.05 bar against the drop they would displace
    are skipped inside this same pass (the next target is tried
    immediately: those are placement-time facts, not claim failures).
    An ESPN rejection stops the cascade. Returns an outcome dict;
    never raises.
    """
    now = _as_utc(now)
    cascade = store.get_cascade(cascade_id)
    if cascade is None or int(cascade["account_id"]) != int(account_id) \
            or str(cascade["league_id"]) != str(league_id) \
            or str(cascade["platform"]) != str(platform):
        return {"outcome": "not_found", "cascade_id": cascade_id}
    if cascade["status"] != "proposed":
        return {"outcome": f"status_{cascade['status']}",
                "cascade_id": cascade_id}
    settings, refusal = _gates(account_id, platform, league_id, season)
    if refusal:
        return {"outcome": f"gated_{refusal}", "cascade_id": cascade_id}
    protected = {int(p) for p in (settings.get("protected_player_ids") or [])}
    period = int(cascade["scoring_period"])
    try:
        current = _current_period(account_id, league_id, season, transport)
    except Exception:
        logger.warning("autopilot cascade period read failed", exc_info=True)
        return {"outcome": "error", "cascade_id": cascade_id}
    if current > period:
        return _stop(account_id, platform, league_id, season, cascade,
                     "The week ended before the cascade could fill "
                     "this spot.", now=now, audit_action="skipped",
                     notify=False)

    targets = cascade.get("targets") or []
    while True:
        index = int(cascade.get("current_index") or 0)
        if index >= len(targets):
            return _exhaust(account_id, platform, league_id, season,
                            cascade, now=now)
        target = targets[index]
        target_id = int(target["player_id"])
        try:
            state = espn_writes.read_lineup_state(
                account_id, league_id, season,
                scoring_period_id=period, transport=transport)
        except Exception:
            logger.warning("autopilot cascade roster read failed",
                           exc_info=True)
            return {"outcome": "error", "cascade_id": cascade_id}
        entries = state["entries"]
        roster_ids = {int(e["player_id"]) for e in entries}
        if target_id in roster_ids:
            _append_attempt(cascade, now, action="check",
                            target_id=target_id, outcome="already_rostered",
                            detail="Target was already on the roster.")
            return _fill(account_id, platform, league_id, season,
                         cascade, target, now=now, how="already_rostered",
                         transport=transport)
        try:
            pool = espn_writes.read_free_agent_pool(
                account_id, league_id, season, transport=transport)
        except Exception:
            logger.warning("autopilot cascade pool read failed",
                           exc_info=True)
            return {"outcome": "error", "cascade_id": cascade_id}
        pool_entry = next(
            (p for p in pool if int(p["player_id"]) == target_id), None)
        if pool_entry is None:
            _append_attempt(cascade, now, action="check",
                            target_id=target_id, outcome="unavailable",
                            detail="Target left the free-agent pool "
                                   "before placement.")
            store.update_cascade(cascade["id"], current_index=index + 1)
            cascade["current_index"] = index + 1
            continue
        scores = _scores(account_id, league_id, season, period, state,
                         pool_entries=[pool_entry])
        target_score = (scores.get(target_id) or {}).get("score")
        target_excluded = (scores.get(target_id) or {}).get("excluded")
        if target_score is None or target_excluded or target_score <= 0:
            _append_attempt(cascade, now, action="check",
                            target_id=target_id, outcome="unavailable",
                            detail="Target has no honest start score "
                                   "or cannot play this week.")
            store.update_cascade(cascade["id"], current_index=index + 1)
            cascade["current_index"] = index + 1
            continue

        # --- Drop decision -------------------------------------------
        payload = state.get("payload") or {}
        counts = _slot_counts(payload)
        bench = [e for e in entries if int(e["slot"]) == BENCH_SLOT]
        roster_limit = sum(counts.values()) if counts else None
        bench_cap = counts.get(BENCH_SLOT)
        has_room = (
            roster_limit is not None and len(entries) < roster_limit
            and (bench_cap is None or len(bench) < bench_cap)
        )
        drop_entry: Optional[dict] = None
        drop_score = 0.0
        if not has_room:
            promoted = _plan_promoted_ids(cascade)
            starter_id = cascade.get("starter_id")
            candidates = []
            for entry in bench:
                pid = int(entry["player_id"])
                if pid in protected or pid in promoted:
                    continue
                if starter_id is not None and pid == int(starter_id):
                    continue
                if entry.get("locked"):
                    continue
                score = (scores.get(pid) or {}).get("score")
                candidates.append((pid, 0.0 if score is None else score,
                                     entry))
            if cascade.get("gap_reason") == "upgrade" \
                    and starter_id is not None:
                # An upgrade displaces its starter: when the starter
                # is a legal drop (not protected, not locked, not a
                # player the plan is about to start), he is the drop
                # and the x1.05 bar is checked against HIS score, the
                # player the target actually replaces. The bench
                # candidates above remain the fallback when the
                # starter cannot legally be dropped.
                starter_entry = next(
                    (e for e in entries
                     if int(e["player_id"]) == int(starter_id)), None)
                if starter_entry is not None \
                        and int(starter_id) not in protected \
                        and int(starter_id) not in promoted \
                        and not starter_entry.get("locked"):
                    s_score = (scores.get(int(starter_id)) or {}).get(
                        "score")
                    candidates = [(
                        int(starter_id),
                        0.0 if s_score is None else s_score,
                        starter_entry)]
            if not candidates:
                return _stop(
                    account_id, platform, league_id, season, cascade,
                    "No legal drop: every bench player is protected, "
                    "locked, or needed, so no roster spot can be "
                    "opened for a pickup.", now=now)
            drop_data = _drop_value_data(candidates, scores, payload,
                                         platform, entries)
            candidates.sort(key=lambda c: _drop_sort_key(c, drop_data))
            drop_pid, drop_score, drop_entry = candidates[0]
            if target_score < WAIVER_BAR * drop_score:
                _append_attempt(
                    cascade, now, action="check", target_id=target_id,
                    drop_id=drop_pid, outcome="below_bar",
                    detail=f"Target scores {target_score:.1f}; the "
                           f"x{WAIVER_BAR} bar against the drop "
                           f"({drop_entry.get('name')}, {drop_score:.1f}) "
                           f"needs {WAIVER_BAR * drop_score:.1f}.")
                store.update_cascade(cascade["id"], current_index=index + 1)
                cascade["current_index"] = index + 1
                continue
            if cascade.get("gap_reason") == "upgrade":
                # An upgrade is a swap, not a fill: clearing the
                # blended bar is not enough on its own. The pickup
                # must also win the head-to-head comparison against
                # the player he displaces -- projection, recent
                # form, and keep-worth (see _upgrade_verdict) -- on
                # these same fresh reads. Gap cascades never reach
                # this: their slot is empty, so there is no player
                # being swapped out to compare against.
                verdict = _upgrade_verdict(
                    target_id, target.get("name"), drop_pid, drop_entry,
                    scores=scores, payload=payload, platform=platform,
                    entries=entries)
                if verdict is not None:
                    _append_attempt(
                        cascade, now, action="check",
                        target_id=target_id, drop_id=drop_pid,
                        outcome="not_an_upgrade", detail=verdict)
                    store.update_cascade(
                        cascade["id"], current_index=index + 1)
                    cascade["current_index"] = index + 1
                    continue

        acq = espn_writes.parse_acquisition_settings(payload)
        team_id = int(state["team_id"])
        drop_id = int(drop_entry["player_id"]) if drop_entry else None
        drop_name = drop_entry.get("name") if drop_entry else None

        # --- Instant free agent --------------------------------------
        if pool_entry["status"] == "FREEAGENT":
            try:
                if drop_entry is not None:
                    espn_writes.submit_drop(
                        account_id, league_id, season, team_id, period,
                        drop_id, transport=transport)
                    after = espn_writes.read_lineup_state(
                        account_id, league_id, season,
                        scoring_period_id=period, transport=transport)
                    if drop_id in {int(e["player_id"])
                                   for e in after["entries"]}:
                        store.set_paused(
                            account_id, platform, league_id, season, True)
                        return _stop(
                            account_id, platform, league_id, season,
                            cascade,
                            "The drop was accepted but verification "
                            "failed, so this league's Autopilot is "
                            "paused.", now=now)
                espn_writes.submit_free_agent_add(
                    account_id, league_id, season, team_id, period,
                    target_id, transport=transport)
            except espn_writes.EspnWriteRejected as exc:
                _append_attempt(
                    cascade, now, action="add", target_id=target_id,
                    drop_id=drop_id, outcome="rejected",
                    detail=str(exc))
                return _stop(
                    account_id, platform, league_id, season, cascade,
                    f"ESPN rejected the pickup: {exc}", now=now)
            after = espn_writes.read_lineup_state(
                account_id, league_id, season,
                scoring_period_id=period, transport=transport)
            after_ids = {int(e["player_id"]) for e in after["entries"]}
            if target_id not in after_ids or (
                    drop_id is not None and drop_id in after_ids):
                store.set_paused(
                    account_id, platform, league_id, season, True)
                return _stop(
                    account_id, platform, league_id, season, cascade,
                    "The pickup was accepted but verification failed, "
                    "so this league's Autopilot is paused.", now=now)
            _append_attempt(cascade, now, action="add",
                            target_id=target_id, drop_id=drop_id,
                            outcome="added",
                            detail="Free-agent add executed and "
                                   "verified by re-read.")
            return _fill(account_id, platform, league_id, season,
                         cascade, target, now=now, how="added",
                         drop_name=drop_name, transport=transport)

        # --- Waiver claim --------------------------------------------
        bid: Optional[int] = None
        if acq.get("system") == "faab":
            try:
                bid = int(acq.get("minimum_bid") or 0)
            except (TypeError, ValueError):
                bid = 0
            cap_claim = settings.get("faab_cap_per_claim")
            if cap_claim is not None and bid > int(cap_claim):
                return _stop(
                    account_id, platform, league_id, season, cascade,
                    f"The minimum bid (${bid}) exceeds the per-claim "
                    f"FAAB cap (${int(cap_claim)}).", now=now)
            cap_week = settings.get("faab_cap_per_week")
            if cap_week is not None and \
                    _weekly_bid_total(account_id, platform, league_id,
                                      season, period) + bid > int(cap_week):
                return _stop(
                    account_id, platform, league_id, season, cascade,
                    "This claim would exceed the weekly FAAB cap "
                    f"(${int(cap_week)}).", now=now)
            budget = acq.get("budget")
            spent = None
            try:
                creds = espn_writes.resolve_account_credentials(
                    account_id, league_id, season)
                team_obj = espn_writes.find_team(payload, creds["swid"])
                spent = espn_writes.team_faab_state(team_obj).get(
                    "faab_spent")
            except Exception:
                spent = None
            if budget is not None and spent is not None:
                try:
                    if int(spent) + bid > int(budget):
                        return _stop(
                            account_id, platform, league_id, season,
                            cascade,
                            "This claim would exceed the team's "
                            "remaining FAAB budget.", now=now)
                except (TypeError, ValueError):
                    pass
        try:
            placed = espn_writes.submit_waiver_claim(
                account_id, league_id, season, team_id, period,
                target_id, drop_id, bid=bid, transport=transport)
        except espn_writes.EspnWriteRejected as exc:
            _append_attempt(cascade, now, action="claim",
                            target_id=target_id, drop_id=drop_id,
                            bid=bid, outcome="rejected", detail=str(exc))
            return _stop(account_id, platform, league_id, season,
                         cascade, f"ESPN rejected the claim: {exc}",
                         now=now)
        claim_id = placed.get("transaction_id")
        # Verify by re-read: the claim must be visible in pending.
        pending = espn_writes.read_pending_transactions(
            account_id, league_id, season, team_id, transport=transport)
        visible = any(
            (claim_id and tx["id"] == str(claim_id))
            or target_id in tx["adds"]
            for tx in pending)
        if not visible:
            return _stop(
                account_id, platform, league_id, season, cascade,
                "The claim was accepted but does not appear in the "
                "pending transactions on re-read, so the cascade "
                "stopped rather than assume it is in.", now=now)
        store.update_cascade(
            cascade["id"], status="awaiting_processing",
            claim_id=str(claim_id) if claim_id else None,
            claim_target_id=target_id, claim_drop_id=drop_id,
            claim_bid=bid, claim_placed_at=_as_utc(now))
        cascade["status"] = "awaiting_processing"
        _append_attempt(cascade, now, action="claim",
                        target_id=target_id, drop_id=drop_id, bid=bid,
                        drop_name=drop_name, outcome="placed",
                        detail="Claim placed and verified in pending "
                               "transactions.")
        _audit(account_id, platform, league_id, season, "executed",
               cascade, player_id=target_id,
               player_name=target.get("name"),
               detail=f"Waiver claim placed: {target.get('name')} "
                      f"for the {cascade.get('gap_slot')} gap"
                      + (f", dropping {drop_name}." if drop_name
                         else ", no drop needed."),
               verification="pending_verified", espn_status="PENDING")
        # No notification for a placed claim (Kaedon, 2026-12-04):
        # intermediate steps never notify; the owner hears once, when
        # the cascade resolves, with every attempt compiled.
        return {"outcome": "placed", "cascade_id": cascade_id,
                "claim_id": claim_id}


# ---------------------------------------------------------------------------
# Outcome check: did the placed claim process?
# ---------------------------------------------------------------------------

def check_cascade(account_id, platform, league_id, season, cascade_id, *,
                  transport=None, now=None) -> Dict[str, Any]:
    """Resolve an awaiting_processing cascade against fresh reads.

    Claim gone + target rostered = won (filled). Claim still pending
    = still waiting. Claim gone + target not rostered = the claim
    failed: the attempt is recorded and the cascade advances (Auto
    places the next target in this same pass; Approve re-proposes it
    for Accept). The owner is NOT told about the single miss; the
    resolution summary compiles every attempt. Never raises.
    """
    now = _as_utc(now)
    cascade = store.get_cascade(cascade_id)
    if cascade is None or int(cascade["account_id"]) != int(account_id) \
            or str(cascade["league_id"]) != str(league_id) \
            or str(cascade["platform"]) != str(platform):
        return {"outcome": "not_found", "cascade_id": cascade_id}
    if cascade["status"] != "awaiting_processing":
        return {"outcome": f"status_{cascade['status']}",
                "cascade_id": cascade_id}
    settings, refusal = _gates(account_id, platform, league_id, season)
    if refusal:
        return {"outcome": f"gated_{refusal}", "cascade_id": cascade_id}
    period = int(cascade["scoring_period"])
    target_id = cascade.get("claim_target_id")
    targets = cascade.get("targets") or []
    index = int(cascade.get("current_index") or 0)
    target = next(
        (t for t in targets if int(t["player_id"]) == int(target_id or 0)),
        targets[index] if index < len(targets) else {},
    )
    try:
        state = espn_writes.read_lineup_state(
            account_id, league_id, season,
            scoring_period_id=period, transport=transport)
        pending = espn_writes.read_pending_transactions(
            account_id, league_id, season, int(state["team_id"]),
            transport=transport)
    except Exception:
        logger.warning("autopilot cascade outcome read failed",
                       exc_info=True)
        return {"outcome": "error", "cascade_id": cascade_id}
    roster_ids = {int(e["player_id"]) for e in state["entries"]}
    if target_id is not None and int(target_id) in roster_ids:
        _append_attempt(cascade, now, action="check",
                        target_id=int(target_id), outcome="won",
                        detail="Claim processed: the target is on "
                               "the roster (verified by re-read).")
        drop_name = _name_of(cascade) if cascade.get("claim_drop_id") \
            else None
        return _fill(account_id, platform, league_id, season, cascade,
                     target, now=now, how="won", drop_name=drop_name,
                     transport=transport)
    claim_id = cascade.get("claim_id")
    still_pending = any(
        (claim_id and tx["id"] == str(claim_id))
        or (target_id is not None and int(target_id) in tx["adds"])
        for tx in pending)
    if still_pending:
        return {"outcome": "waiting", "cascade_id": cascade_id}
    # The claim is gone and the target is not rostered: it failed.
    _append_attempt(cascade, now, action="check",
                    target_id=int(target_id) if target_id else None,
                    outcome="claim_failed",
                    detail="The claim left pending transactions "
                           "without the target joining the roster.")
    _audit(account_id, platform, league_id, season, "failed", cascade,
           player_id=int(target_id) if target_id else None,
           player_name=target.get("name"),
           detail=f"Waiver claim for {target.get('name')} did not go "
                  "through at processing.")
    next_index = index + 1
    store.update_cascade(
        cascade["id"], current_index=next_index, status="proposed",
        claim_id=None, claim_target_id=None, claim_drop_id=None,
        claim_bid=None, claim_placed_at=None)
    cascade["current_index"] = next_index
    cascade["status"] = "proposed"
    if next_index >= len(targets):
        return _exhaust(account_id, platform, league_id, season,
                        cascade, now=now)
    # No notification for the miss itself (Kaedon, 2026-12-04): the
    # cascade advances on its own, and the owner gets one compiled
    # summary when it resolves, listing this attempt too.
    if str(settings.get("mode")) == "auto":
        return place_current_target(
            account_id, platform, league_id, season, cascade_id,
            transport=transport, now=now, actor="auto")
    return {"outcome": "advanced", "cascade_id": cascade_id}


def _name_of(cascade) -> Optional[str]:
    """The dropped player's name, recorded on the placed attempt."""
    for attempt in reversed(cascade.get("attempts") or []):
        if attempt.get("action") == "claim" \
                and attempt.get("outcome") == "placed":
            return attempt.get("drop_name")
    return None


# ---------------------------------------------------------------------------
# User actions (Approve queue + claim dismissal)
# ---------------------------------------------------------------------------

def accept_cascade(account_id, platform, league_id, season, cascade_id, *,
                   transport=None, now=None) -> Dict[str, Any]:
    """Approve mode: the user's Accept places the proposed step."""
    cascade = store.get_cascade(cascade_id)
    if cascade is None or int(cascade["account_id"]) != int(account_id) \
            or str(cascade["league_id"]) != str(league_id) \
            or str(cascade["platform"]) != str(platform):
        return {"outcome": "not_found", "cascade_id": cascade_id}
    settings = store.get_settings(account_id, platform, league_id, season)
    if str(settings.get("mode") or "off") != "approve":
        return {"outcome": "not_approve_mode", "cascade_id": cascade_id}
    if cascade["status"] != "proposed":
        return {"outcome": f"status_{cascade['status']}",
                "cascade_id": cascade_id}
    targets = cascade.get("targets") or []
    index = int(cascade.get("current_index") or 0)
    if index < len(targets):
        _audit(account_id, platform, league_id, season, "approved",
               cascade, player_id=targets[index].get("player_id"),
               player_name=targets[index].get("name"),
               detail="Cascade step accepted by the user.")
    return place_current_target(
        account_id, platform, league_id, season, cascade_id,
        transport=transport, now=now, actor="user")


def skip_cascade_target(account_id, platform, league_id, season,
                        cascade_id, *, now=None) -> Dict[str, Any]:
    """Skip the proposed target: the cascade advances to the next
    one (or ends) without placing anything. Never writes to ESPN."""
    now = _as_utc(now)
    cascade = store.get_cascade(cascade_id)
    if cascade is None or int(cascade["account_id"]) != int(account_id) \
            or str(cascade["league_id"]) != str(league_id) \
            or str(cascade["platform"]) != str(platform):
        return {"outcome": "not_found", "cascade_id": cascade_id}
    if cascade["status"] != "proposed":
        return {"outcome": f"status_{cascade['status']}",
                "cascade_id": cascade_id}
    targets = cascade.get("targets") or []
    index = int(cascade.get("current_index") or 0)
    if index < len(targets):
        target = targets[index]
        _append_attempt(cascade, now, action="skip",
                        target_id=int(target["player_id"]),
                        outcome="skipped_by_user",
                        detail="Target skipped by the user.")
        _audit(account_id, platform, league_id, season, "skipped",
               cascade, player_id=target.get("player_id"),
               player_name=target.get("name"),
               detail=f"Cascade target {target.get('name')} skipped "
                      "by the user.")
    store.update_cascade(cascade["id"], current_index=index + 1)
    cascade["current_index"] = index + 1
    if index + 1 >= len(targets):
        return _exhaust(account_id, platform, league_id, season,
                        cascade, now=now)
    return {"outcome": "advanced", "cascade_id": cascade_id}


def cancel_cascade_claim(account_id, platform, league_id, season,
                         cascade_id, *, transport=None, now=None
                         ) -> Dict[str, Any]:
    """Dismiss a placed claim: cancel it on ESPN (the proven CANCEL
    envelope), verify it left the pending list, and stop the
    cascade. Used by an Approve user dismissing a placed claim and
    available in Auto too: a user cancelling a claim means this
    cascade is done. Never raises."""
    now = _as_utc(now)
    cascade = store.get_cascade(cascade_id)
    if cascade is None or int(cascade["account_id"]) != int(account_id) \
            or str(cascade["league_id"]) != str(league_id) \
            or str(cascade["platform"]) != str(platform):
        return {"outcome": "not_found", "cascade_id": cascade_id}
    if cascade["status"] != "awaiting_processing" \
            or not cascade.get("claim_id"):
        return {"outcome": f"status_{cascade['status']}",
                "cascade_id": cascade_id}
    settings, refusal = _gates(account_id, platform, league_id, season)
    if refusal:
        return {"outcome": f"gated_{refusal}", "cascade_id": cascade_id}
    period = int(cascade["scoring_period"])
    try:
        state = espn_writes.read_lineup_state(
            account_id, league_id, season,
            scoring_period_id=period, transport=transport)
        espn_writes.cancel_claim(
            account_id, league_id, season, int(state["team_id"]),
            period, str(cascade["claim_id"]), transport=transport)
        pending = espn_writes.read_pending_transactions(
            account_id, league_id, season, int(state["team_id"]),
            transport=transport)
    except espn_writes.EspnWriteRejected as exc:
        return _stop(account_id, platform, league_id, season, cascade,
                     f"ESPN rejected the claim cancellation: {exc}",
                     now=now)
    except Exception:
        logger.warning("autopilot cascade cancel failed", exc_info=True)
        return {"outcome": "error", "cascade_id": cascade_id}
    if any(tx["id"] == str(cascade["claim_id"]) for tx in pending):
        return _stop(account_id, platform, league_id, season, cascade,
                     "The cancellation was sent but the claim still "
                     "appears in pending transactions on re-read.",
                     now=now)
    _append_attempt(cascade, now, action="cancel",
                    target_id=cascade.get("claim_target_id"),
                    outcome="cancelled_by_user",
                    detail="Pending claim cancelled by the user and "
                           "verified gone from pending transactions.")
    return _stop(account_id, platform, league_id, season, cascade,
                 "The pending claim was cancelled by the user.",
                 now=now, audit_action="skipped", notify=False)


# ---------------------------------------------------------------------------
# The per-league step + the evening pass (rides the cron hook)
# ---------------------------------------------------------------------------

def _cascade_candidate_leagues() -> List[Dict[str, Any]]:
    """Stored-settings leagues with mode not Off and waivers on."""
    store.init_autopilot_tables()
    from dashboard_services.db import get_conn

    with get_conn() as conn:
        rows = conn.execute(
            """SELECT account_id, platform, league_id, season
               FROM autopilot_settings
               WHERE mode <> 'off' AND waivers_enabled
               ORDER BY account_id, league_id"""
        ).fetchall()
    return [dict(r) for r in rows or []]


def _week_stale(season: int, period: int, now: datetime) -> bool:
    """True when every game in the week's slate has already kicked
    off: a coverage gap found then belongs to a week that is
    effectively over, and a pickup could no longer be put to use in
    it, so it must not seed a cascade. An unavailable or empty slate
    proves nothing, so it never blocks seeding (the fail-open
    convention the schedule locks use)."""
    try:
        from dashboard_services import autopilot_schedule

        kickoffs = autopilot_schedule.week_kickoffs(
            int(season), int(period))
    except Exception:
        return False
    if not kickoffs:
        return False
    now_utc = _as_utc(now)
    return all(kickoff <= now_utc for kickoff in kickoffs)


def run_league_cascade(account_id, platform, league_id, season, *,
                       transport=None, now=None, plan=None
                       ) -> Dict[str, Any]:
    """One cascade step for a single league: seed from a fresh plan,
    then work the league's live cascades.

    The shared entry point for the cron evening pass (which loops
    it over every eligible league) and the scheduler's per-league
    Run now path (which passes the plan it just built, so no second
    plan build happens). The caller holds the league lock.

    Seeding: each coverage gap on the plan with no live cascade
    becomes one that same evening, whatever the weekday. Tuesday is
    the normal weekly start, but a gap first seen mid-week enters
    the cascade the evening it is seen instead of waiting for the
    next Tuesday, after the games it was for. A week whose games
    have all kicked off seeds nothing. With no ``plan`` argument a
    fresh plan is built here; a plan passed in is used as-is.

    Working: awaiting claims get their outcome check, and in Auto
    leagues a proposed cascade places its current step in the same
    step (an instant add when the target is a free agent, a claim
    when he is on waivers). Approve cascades are only seeded and
    checked here; their placements wait for the user's Accept.
    Every gate lineup execution checks, plus the waivers toggle,
    is re-checked before anything happens. Returns a counts dict;
    never raises.
    """
    step: Dict[str, Any] = {
        "outcome": "ran", "seeded": 0, "placed": 0, "filled": 0,
        "advanced": 0, "stopped": 0, "errors": 0, "details": [],
    }
    now_utc = _as_utc(now)
    try:
        settings, refusal = _gates(account_id, platform, league_id, season)
    except Exception:
        logger.warning("autopilot cascade: gates failed for league %s",
                       league_id, exc_info=True)
        step["outcome"] = "error"
        step["errors"] += 1
        return step
    if refusal:
        step["outcome"] = f"gated_{refusal}"
        if refusal == "waivers_off" \
                and str((settings or {}).get("mode") or "") == "auto":
            # Auto promises full autonomy: waivers off must never be
            # a silent no-op. Surface it as a needs-attention audit
            # line on this run (the explicit user-off stands; it is
            # flagged, never overridden).
            step["waivers_off"] = True
            step["needs_attention"] = True
            try:
                store.record_audit(
                    account_id, platform, league_id, season, "skipped",
                    detail="Needs attention: waivers are off for this "
                           "Auto league, so Autopilot cannot place "
                           "waiver claims or free-agent pickups. Turn "
                           "on Waivers in the Autopilot guardrails to "
                           "include them.")
            except Exception:
                logger.debug(
                    "autopilot cascade: waivers-off audit failed for "
                    "league %s", league_id, exc_info=True)
        return step
    if plan is None:
        try:
            from dashboard_services import autopilot_plan

            built = autopilot_plan.build_plan(
                account_id, platform, league_id, season,
                transport=transport)
            plan = built.get("plan") or {}
        except Exception:
            logger.warning(
                "autopilot cascade: seed plan build failed for "
                "league %s", league_id, exc_info=True)
            step["errors"] += 1
            plan = {}
    if plan and (plan.get("coverage_gaps") or plan.get("waiver_upgrades")):
        period = int(plan.get("scoring_period") or 0)
        if period and _week_stale(season, period, now_utc):
            step["details"].append(
                {"outcome": "stale_week", "scoring_period": period})
        else:
            try:
                created = seed_cascades_from_plan(
                    account_id, platform, league_id, season, plan)
                step["seeded"] += len(created)
            except Exception:
                logger.warning(
                    "autopilot cascade: seed failed for league %s",
                    league_id, exc_info=True)
                step["errors"] += 1
    try:
        active = store.list_cascades(
            account_id, platform, league_id, season, active_only=True)
    except Exception:
        logger.warning(
            "autopilot cascade: cascade list failed for league %s",
            league_id, exc_info=True)
        step["errors"] += 1
        return step
    for cascade in active:
        try:
            if cascade["status"] == "awaiting_processing":
                outcome = check_cascade(
                    account_id, platform, league_id, season,
                    cascade["id"], transport=transport, now=now_utc)
            elif cascade["status"] == "proposed" \
                    and str(settings.get("mode")) == "auto":
                outcome = place_current_target(
                    account_id, platform, league_id, season,
                    cascade["id"], transport=transport, now=now_utc)
            else:
                continue
        except Exception:
            logger.warning(
                "autopilot cascade: step failed for cascade %s",
                cascade.get("id"), exc_info=True)
            step["errors"] += 1
            continue
        o = outcome.get("outcome")
        step["details"].append(
            {"cascade_id": cascade["id"], "outcome": o})
        if o == "placed":
            step["placed"] += 1
        elif o == "filled":
            step["filled"] += 1
        elif o in ("advanced", "exhausted"):
            step["advanced"] += 1
        elif o == "stopped":
            step["stopped"] += 1
    return step


def run_cascade_pass(*, now: Optional[datetime] = None,
                     transport_factory=None) -> Dict[str, Any]:
    """One waiver-cascade pass over every eligible league.

    Evening-gated (ET): outside the evening the pass is a quiet
    no-op, so the existing cron firings (which mostly serve lineup
    windows) cost nothing. Every evening each league gets its
    cascade step (see run_league_cascade): seed from a fresh plan's
    coverage gaps, resolve placed claims, and in Auto leagues place
    the next step. Approve leagues only ever get seeding and
    outcome checks here: their placements wait for the user's
    Accept. Per-league failures never stop the others. Never
    raises.
    """
    summary: Dict[str, Any] = {
        "ran": False, "leagues": 0, "seeded": 0, "placed": 0,
        "filled": 0, "advanced": 0, "stopped": 0, "errors": 0,
        "details": [],
    }
    now_utc = _as_utc(now)
    now_et = now_utc.astimezone(ET)
    if now_et.hour < EVENING_HOUR_ET:
        summary["reason"] = "not_evening"
        return summary
    summary["ran"] = True
    try:
        candidates = _cascade_candidate_leagues()
    except Exception:
        logger.warning("autopilot cascade: candidate query failed",
                       exc_info=True)
        summary["errors"] += 1
        return summary
    from dashboard_services import autopilot_schedule

    for cand in candidates:
        account_id = cand["account_id"]
        platform = cand["platform"]
        league_id = cand["league_id"]
        season = cand["season"]
        summary["leagues"] += 1
        lock = autopilot_schedule._league_lock(
            autopilot_schedule._league_key(
                account_id, platform, league_id, season))
        if not lock.acquire(blocking=False):
            continue
        try:
            transport = None
            if transport_factory is not None:
                transport = transport_factory(account_id, league_id, season)
            step = run_league_cascade(
                account_id, platform, league_id, season,
                transport=transport, now=now_utc)
            for key in ("seeded", "placed", "filled", "advanced",
                        "stopped", "errors"):
                summary[key] += step[key]
            for detail in step["details"]:
                entry = {"league_id": league_id}
                entry.update(detail)
                summary["details"].append(entry)
        except Exception:
            logger.warning(
                "autopilot cascade: league %s failed", league_id,
                exc_info=True)
            summary["errors"] += 1
        finally:
            lock.release()
    return summary
