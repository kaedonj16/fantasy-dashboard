"""Autopilot execution service: run an approved plan against ESPN.

One entry point, :func:`execute_plan`, used by Approve mode (the user
accepted specific swap groups) and Auto mode (the run itself is the
authorization, so every group in the plan executes). The check sequence
follows the Phase 1 plan Step 5 exactly; every guardrail is re-checked at
execution time against fresh reads, never trusted from plan time:

1. Settings re-read: access gate, mode matches the call, league not
   paused, account kill switch off, lineups enabled.
2. Live roster re-read: if it already equals the plan's intended final
   state, the run is an idempotent no-op ("already_applied"), not an
   error. If it differs from the plan's snapshot in any other way, the
   plan is discarded as superseded (guardrail 9) and nothing is written.
3. Per-group revalidation (guardrail 6): every item's player is still
   rostered at the planned from_slot, is not lineup-locked now (ESPN's
   flag, or his NFL team's game has kicked off per the real slate in
   autopilot_schedule), is eligible for the target slot, and no group
   benches a protected player. IR moves ride the same items: a move
   to the IR slot is exempt from the cannot-start / no-game skips
   (shelving a player who cannot play is its purpose), a protected
   player is never moved to IR either, and a move to IR additionally
   revalidates against the league's IR capacity from the fresh
   payload, tracked across the surviving groups. Two kinds of
   revalidation outcomes are
   NOT failures: a group whose player locked since planning (his game
   started; nothing can be done about him this week, hurt or not) is
   audited "skipped" with outcome "skipped_locked", and a group that
   would start a player who can no longer play (ruled out after the
   plan was built, or his game was moved out of this week per the
   fresh slate) is audited "skipped" with outcome "skipped_status".
   Both are informational: they never fail the run and never read as
   needing attention. A group that fails revalidation for any other
   reason is audited "failed" and excluded; the rest still execute.
   Nothing is ever silently swapped for another move. A lock alone
   never supersedes the plan: locking does not change the roster
   snapshot, so a group that locked since planning is skipped here
   while the surviving groups still write.
3b. Stale-starter scan: if the lineup this run would leave behind
   still starts an unlocked player who cannot play (ruled out, or no
   game this week) and no surviving group benches him, the plan went
   stale after it was built. In Auto mode the run replans ONCE
   against fresh data and executes the fresh plan instead; if even
   the fresh plan cannot fix him (no valid replacement), or the mode
   is Approve (a different plan than the accepted one is never
   executed), the run proceeds with the still-valid groups and flags
   ``needs_attention`` so the notification tells the owner honestly.
4. Credentials resolve for the acting account only (inside
   espn_writes); one ROSTER/LINEUP transaction carries all surviving
   groups' items. A rejection stops everything: audit "failed" with
   ESPN's words verbatim, no retry, no fallback (guardrail 8).
5. Verify by re-read (guardrail 7): the post-write roster must equal the
   intended final state for every submitted player. A mismatch is a
   failure and PAUSES the league (spec failure handling); the audit
   shows both states.

Every step writes append-only audit entries (guardrail 10). The return
value reports per-group outcomes for the caller (the UI PR / notifier).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Set

from dashboard_services import autopilot_preview, autopilot_store as store
from dashboard_services.providers import espn_writes

logger = logging.getLogger(__name__)

BENCH_SLOT = espn_writes.BENCH_SLOT
IR_SLOT = espn_writes.IR_SLOT


def _intended_final_state(plan: Dict[str, Any], groups: Sequence[dict]) -> Dict[int, int]:
    final = {int(k): int(v) for k, v in (plan.get("snapshot") or {}).items()}
    for group in groups:
        for item in group["items"]:
            final[int(item["player_id"])] = int(item["to_slot"])
    return final


def _audit_group(account_id, platform, league_id, season, plan, action, group,
                 *, detail=None, verification=None, espn_status=None):
    for entry in group["in"] or group.get("ir") or group["items"]:
        store.record_audit(
            account_id, platform, league_id, season, action,
            plan_id=plan["id"], scoring_period=plan["scoring_period"],
            mode=plan.get("mode"), player_id=entry["player_id"],
            player_name=entry.get("name"),
            from_slot=entry.get("from_slot"), to_slot=entry.get("to_slot"),
            score_delta=group.get("delta"), detail=detail,
            verification=verification, espn_status=espn_status,
        )


#: Live statuses (site vocabulary, via autopilot_plan's ESPN map) that
#: mean a player cannot play this week: starting him is a guaranteed
#: zero. This is the Start/Sit pool's exclusion set (Out / IR / PUP /
#: NFI) plus Suspended, who by definition does not play either.
_CANNOT_START_STATUSES = {"Out", "IR", "PUP", "NFI", "Suspended"}

_INFO_SKIP_OUTCOMES = ("skipped_locked", "skipped_status")


def execute_plan(account_id, platform, league_id, season, plan_id, *,
                 accepted_groups: Optional[Sequence[int]] = None,
                 transport=None, now=None,
                 _replan_attempted: bool = False) -> Dict[str, Any]:
    """Execute a stored plan. Returns a per-group outcome report.

    ``accepted_groups``: indexes into the plan's swap list. Required in
    Approve mode (only accepted groups run; the rest are audited
    "skipped"). Ignored in Auto mode, where the whole plan runs.
    """
    result: Dict[str, Any] = {
        "status": "refused", "plan_id": plan_id, "groups": [], "detail": None,
    }

    # --- Gate + settings (before any credential resolution) -------------
    if not autopilot_preview.autopilot_access(account_id, platform, league_id, season):
        result["detail"] = "Autopilot access gate refused this account/league."
        return result
    settings = store.get_settings(account_id, platform, league_id, season)
    mode = settings["mode"]
    if mode == "off":
        result["detail"] = "Autopilot is off for this league."
        return result
    if store.get_kill_switch(account_id):
        result["detail"] = "The account-wide Autopilot kill switch is on."
        result["status"] = "blocked_kill_switch"
        return result
    if settings["paused"]:
        result["detail"] = "Autopilot is paused for this league."
        result["status"] = "blocked_paused"
        return result
    if not settings["lineups_enabled"]:
        result["detail"] = "Lineups are disabled in this league's Autopilot settings."
        return result

    plan = store.get_plan(plan_id)
    if plan is None or int(plan["account_id"]) != int(account_id) \
            or str(plan["league_id"]) != str(league_id) \
            or str(plan["platform"]) != str(platform):
        result["detail"] = "Plan not found for this account/league."
        return result
    if plan["status"] != "open":
        result["detail"] = f"Plan is {plan['status']}, not open."
        return result

    swaps: List[dict] = plan.get("swaps") or []
    if mode == "approve":
        accepted_idx = set(accepted_groups or [])
        chosen = [g for i, g in enumerate(swaps) if i in accepted_idx]
        skipped = [g for i, g in enumerate(swaps) if i not in accepted_idx]
        for group in skipped:
            _audit_group(account_id, platform, league_id, season, plan,
                         "skipped", group, detail="Not accepted by the user.")
        for group in chosen:
            _audit_group(account_id, platform, league_id, season, plan,
                         "approved", group, detail="Accepted by the user.")
    else:  # auto: the run is the authorization
        chosen = list(swaps)
    if not chosen:
        result["status"] = "nothing_to_do"
        result["detail"] = "No swap groups selected for execution."
        store.set_plan_status(plan["id"], "executed")
        return result

    # --- Fresh roster: idempotency + snapshot guard (guardrail 9) ------
    state = espn_writes.read_lineup_state(
        account_id, league_id, season,
        scoring_period_id=int(plan["scoring_period"]), transport=transport,
    )
    current = state["snapshot"]
    intended_all = _intended_final_state(plan, chosen)
    if all(current.get(pid) == slot for pid, slot in intended_all.items()) \
            and set(current) == set(intended_all):
        store.set_plan_status(plan["id"], "already_applied")
        result["status"] = "already_applied"
        result["detail"] = "The roster already reflects this plan; no write sent."
        result["groups"] = [
            {"index": swaps.index(g), "outcome": "already_applied"} for g in chosen
        ]
        return result
    plan_snapshot = {int(k): int(v) for k, v in (plan.get("snapshot") or {}).items()}
    if current != plan_snapshot:
        store.set_plan_status(plan["id"], "superseded")
        for group in chosen:
            _audit_group(
                account_id, platform, league_id, season, plan, "failed", group,
                detail="Roster changed since the plan was built; plan discarded, replan needed.",
                verification="snapshot_mismatch",
            )
        result["status"] = "superseded"
        result["detail"] = "Roster changed since planning; plan discarded, replan needed."
        return result

    # --- Per-group revalidation (guardrail 6 + protected list) ----------
    entries = {e["player_id"]: e for e in state["entries"]}
    protected: Set[int] = set(settings["protected_player_ids"] or [])
    # Fresh schedule state for this week, loaded once at execution
    # time: kickoff per team from the real slate. Locks derive from it
    # (ESPN's lineupLocked normally says the same thing; the slate
    # catches any lag in ESPN's flag, and a kickoff MOVED since the
    # plan was built reclassifies the player here, never from the
    # plan's build-time view). Any failure to load the slate leaves
    # the map empty: no schedule locks, and "no game" reasoning (which
    # additionally requires a complete slate) stays off.
    from datetime import datetime, timezone

    exec_now = now or datetime.now(timezone.utc)
    if exec_now.tzinfo is None:
        exec_now = exec_now.replace(tzinfo=timezone.utc)
    kickoff_map: Dict[str, Any] = {}
    slate_complete = False
    try:
        from dashboard_services import autopilot_schedule
        from dashboard_services.providers.espn_api import ESPN_PROTEAMID_TO_ABBR
        from utils.nfl import norm_sched_team

        kickoff_map = autopilot_schedule.kickoffs_by_team(
            int(season), int(plan["scoring_period"])
        ) or {}
        slate_complete = autopilot_schedule.slate_is_complete(kickoff_map)
    except Exception:
        logger.debug("autopilot execute schedule state unavailable",
                     exc_info=True)
        kickoff_map = {}
        ESPN_PROTEAMID_TO_ABBR = {}
        def norm_sched_team(t):  # type: ignore[misc]
            return str(t or "").upper().strip()

    sched_locked_teams: Set[str] = {
        team for team, kickoff in kickoff_map.items()
        if kickoff is not None and kickoff <= exec_now
    }

    def _team_code(entry: dict) -> str:
        raw = str(entry.get("team") or "").strip()
        if raw.lstrip("-").isdigit():
            abbr = ESPN_PROTEAMID_TO_ABBR.get(int(raw))
            return norm_sched_team(abbr) if abbr else ""
        return norm_sched_team(raw) if raw else ""

    def _sched_locked(entry: dict) -> bool:
        if not sched_locked_teams:
            return False
        return _team_code(entry) in sched_locked_teams

    def _no_game(entry: dict) -> bool:
        """True when the fresh slate says this team has no game this
        week (its game was moved out of the week). Only ever true on a
        complete slate with a resolved team code: an unresolved team
        is "unknown", never "no game"."""
        if not slate_complete:
            return False
        code = _team_code(entry)
        return bool(code) and code not in kickoff_map

    try:
        from dashboard_services.autopilot_plan import _ESPN_INJURY_MAP
    except Exception:  # pragma: no cover - the plan module is in-repo
        _ESPN_INJURY_MAP = {}

    def _live_status(entry: dict) -> str:
        raw = str(entry.get("injury_status") or "")
        return _ESPN_INJURY_MAP.get(raw.upper(), raw)

    def _cannot_start(entry: dict) -> bool:
        return _live_status(entry) in _CANNOT_START_STATUSES

    # IR capacity from the fresh payload's own slot counts, tracked
    # across the surviving groups: a move to IR is only valid while
    # an IR slot stays free. Unknown capacity (the payload carries no
    # roster settings) skips the check: the planner already gated on
    # the real settings, and ESPN's own rejection remains the backstop.
    ir_capacity: Optional[int] = None
    try:
        counts = (
            ((state.get("payload") or {}).get("settings") or {})
            .get("rosterSettings") or {}
        ).get("lineupSlotCounts") or {}
        raw_ir = counts.get(str(IR_SLOT), counts.get(IR_SLOT))
        ir_capacity = int(raw_ir) if raw_ir is not None else None
    except (TypeError, ValueError):
        ir_capacity = None
    projected_ir = sum(
        1 for e in state["entries"] if int(e["slot"]) == IR_SLOT
    )

    live_groups: List[dict] = []
    outcomes: List[Dict[str, Any]] = []
    for group in chosen:
        problem = None
        kind = "failed"
        for item in group["items"]:
            entry = entries.get(int(item["player_id"]))
            if entry is None:
                problem = "Player is no longer on the roster."
                break
            if int(entry["slot"]) != int(item["from_slot"]):
                problem = "Player's slot changed since planning."
                break
            if entry["locked"]:
                problem = "Player's game has started; the player is locked."
                kind = "skipped_locked"
                break
            if _sched_locked(entry):
                problem = ("Player's game has kicked off (per the NFL "
                           "schedule); the player is locked.")
                kind = "skipped_locked"
                break
            if int(item["to_slot"]) != BENCH_SLOT \
                    and int(item["to_slot"]) not in entry["eligible_slots"]:
                problem = "Player is not eligible for the target slot."
                break
            if int(item["to_slot"]) in (BENCH_SLOT, IR_SLOT) \
                    and int(item["player_id"]) in protected:
                problem = ("Protected players are never benched or "
                           "moved to IR by Autopilot.")
                break
            # A move TO the IR slot is the one move whose whole point
            # is a player who cannot play: the cannot-start and
            # no-game skips below judge moves that would START him,
            # so they exempt the IR destination.
            if int(item["to_slot"]) not in (BENCH_SLOT, IR_SLOT) \
                    and _cannot_start(entry):
                problem = (
                    f"{entry['name']} was ruled out "
                    f"({_live_status(entry)}) after the plan was built; "
                    "the move was skipped."
                )
                kind = "skipped_status"
                break
            if int(item["to_slot"]) not in (BENCH_SLOT, IR_SLOT) \
                    and _no_game(entry):
                problem = (
                    f"{entry['name']}'s game was moved out of this week "
                    "after the plan was built; the move was skipped."
                )
                kind = "skipped_status"
                break
        group_ir_delta = 0
        if problem is None and ir_capacity is not None:
            group_ir_delta = sum(
                (1 if int(it["to_slot"]) == IR_SLOT else 0)
                - (1 if int(it["from_slot"]) == IR_SLOT else 0)
                for it in group["items"]
            )
            if projected_ir + group_ir_delta > ir_capacity:
                problem = "The IR slot is no longer free for this move."
        if problem:
            if kind == "failed":
                _audit_group(account_id, platform, league_id, season, plan,
                             "failed", group, detail=problem,
                             verification="revalidation_failed")
            else:
                _audit_group(account_id, platform, league_id, season, plan,
                             "skipped", group, detail=problem,
                             verification="revalidation_skipped")
            outcomes.append({
                "index": swaps.index(group), "outcome": kind,
                "detail": problem,
            })
        else:
            projected_ir += group_ir_delta
            live_groups.append(group)

    # --- Stale-starter scan (+ one replan in Auto) -----------------------
    # The lineup this run would leave behind: current slots with the
    # surviving groups applied. An unlocked starter in it who cannot
    # play (ruled out since planning, or his game left the week) and
    # is not benched by a surviving group means the plan went stale.
    final_state = {int(k): int(v) for k, v in current.items()}
    for group in live_groups:
        for item in group["items"]:
            final_state[int(item["player_id"])] = int(item["to_slot"])
    stale_entries: List[dict] = []
    for pid, slot in final_state.items():
        if slot in (BENCH_SLOT, IR_SLOT):
            continue
        entry = entries.get(pid)
        if entry is None or entry["locked"] or _sched_locked(entry):
            continue  # locked starters are case-closed: nothing can move them
        if _cannot_start(entry) or _no_game(entry):
            stale_entries.append(entry)

    needs_attention = False
    if stale_entries:
        replanned = None
        if mode == "auto" and not _replan_attempted:
            try:
                from dashboard_services import autopilot_plan

                built = autopilot_plan.build_plan(
                    account_id, platform, league_id, season,
                    transport=transport, now=now,
                )
            except Exception:
                logger.warning("autopilot stale-plan replan failed",
                               exc_info=True)
                built = None
            fresh = (built or {}).get("plan") or {}
            if (built or {}).get("status") in ("planned", "no_moves") \
                    and fresh.get("id") is not None \
                    and int(fresh["id"]) != int(plan["id"]) \
                    and (fresh.get("swaps") or []):
                replanned = execute_plan(
                    account_id, platform, league_id, season,
                    int(fresh["id"]), transport=transport, now=now,
                    _replan_attempted=True,
                )
                replanned["replanned"] = True
                replanned["replanned_from"] = plan["id"]
                replanned["plan"] = fresh
        if replanned is not None:
            return replanned
        # No replan (Approve mode, the one replan already spent, or the
        # fresh plan offered nothing better): proceed with the valid
        # groups and say plainly that a starter could not be fixed.
        needs_attention = True
        result["stale_starters"] = [e["name"] for e in stale_entries]
        for entry in stale_entries:
            reason = (
                f"ruled out ({_live_status(entry)})" if _cannot_start(entry)
                else "has no game this week"
            )
            store.record_audit(
                account_id, platform, league_id, season, "skipped",
                plan_id=plan["id"],
                scoring_period=plan["scoring_period"], mode=plan.get("mode"),
                player_id=entry["player_id"], player_name=entry["name"],
                from_slot=entry["slot"], to_slot=entry["slot"],
                detail=f"{entry['name']} is still starting but {reason}; "
                       "no valid replacement was applied.",
                verification="stale_starter",
            )

    if not live_groups:
        genuine_failed = any(o["outcome"] == "failed" for o in outcomes)
        if needs_attention:
            result["needs_attention"] = True
        if genuine_failed:
            store.set_plan_status(plan["id"], "failed")
            result["status"] = "failed"
            result["detail"] = "Every selected move failed revalidation; nothing was written."
        else:
            # Nothing executable remained, but nothing failed either:
            # every selected move was overtaken by kickoffs or status
            # changes. The plan is spent, not failed.
            store.set_plan_status(plan["id"], "partial")
            result["status"] = "skipped"
            result["detail"] = (
                "Every selected move was skipped: the players' games "
                "had started or their status changed after the plan "
                "was built. Nothing was written."
            )
        result["groups"] = outcomes
        return result

    # --- One transaction for all surviving groups ------------------------
    items = [item for group in live_groups for item in group["items"]]
    try:
        submitted = espn_writes.submit_lineup(
            account_id, league_id, season, int(plan["team_id"]),
            int(plan["scoring_period"]), items, transport=transport,
        )
    except espn_writes.EspnWriteRejected as exc:
        for group in live_groups:
            _audit_group(
                account_id, platform, league_id, season, plan, "failed", group,
                detail=f"ESPN rejected the lineup write: {exc}",
                espn_status=str(exc.espn_status or exc.http_status),
            )
            outcomes.append({
                "index": swaps.index(group), "outcome": "failed",
                "detail": str(exc),
            })
        store.set_plan_status(plan["id"], "failed")
        result["status"] = "rejected"
        result["detail"] = f"ESPN rejected the lineup write: {exc}"
        result["groups"] = outcomes
        return result

    # --- Verify by re-read (guardrail 7) ---------------------------------
    intended = _intended_final_state(plan, live_groups)
    ok, actual = espn_writes.verify_lineup(
        account_id, league_id, season, intended,
        scoring_period_id=int(plan["scoring_period"]), transport=transport,
    )
    if not ok:
        store.set_paused(account_id, platform, league_id, season, True)
        for group in live_groups:
            _audit_group(
                account_id, platform, league_id, season, plan, "failed", group,
                detail="Verification mismatch: the re-read roster does not "
                       "match the intended state. League paused.",
                verification=f"expected {intended}, actual {actual}",
                espn_status=str(submitted.get("status") or ""),
            )
            outcomes.append({
                "index": swaps.index(group), "outcome": "failed",
                "detail": "Verification mismatch; league paused.",
            })
        store.set_plan_status(plan["id"], "failed")
        result["status"] = "verification_failed"
        result["detail"] = "The write was accepted but verification failed; league paused."
        result["groups"] = outcomes
        return result

    for group in live_groups:
        _audit_group(
            account_id, platform, league_id, season, plan, "executed", group,
            detail="Lineup write executed and verified by re-read.",
            verification="verified",
            espn_status=str(submitted.get("status") or ""),
        )
        outcomes.append({"index": swaps.index(group), "outcome": "executed"})

    failed_any = any(o["outcome"] == "failed" for o in outcomes)
    skipped_any = any(o["outcome"] in _INFO_SKIP_OUTCOMES for o in outcomes)
    store.set_plan_status(
        plan["id"], "partial" if (failed_any or skipped_any) else "executed")
    result["status"] = "partial" if (failed_any or skipped_any) else "executed"
    if needs_attention:
        result["needs_attention"] = True
    result["groups"] = outcomes
    return result
