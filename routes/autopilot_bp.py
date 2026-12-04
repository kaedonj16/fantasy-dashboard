"""Autopilot action endpoints (Phase 1).

The Autopilot page, the My Leagues card control, and the scheduled
cron hook all write through here:

    POST /api/autopilot/<platform>/<season>/<league_id>/mode
        {mode: off|approve|auto} - the shared per-league mode.
    POST /api/autopilot/<platform>/<season>/<league_id>/settings
        Any of lineups_enabled, problem_slots_only, notify_push,
        notify_email, paused, protected_player_ids, waivers_enabled,
        faab_cap_per_claim, faab_cap_per_week. Flipping a
        plan-affecting guardrail (all of the above except the
        notification prefs and paused) rebuilds the league's plan
        immediately, planning only, and the response carries
        plan_refreshed so the page swaps the queue in place.
    POST /api/autopilot/<platform>/<season>/<league_id>/settings/apply-all
        Copies this league's stored guardrail values (the seven
        copyable keys; never protected players, pause, mode, or the
        kill switch) to every other Autopilot-usable league on the
        account, refreshing each affected league's plan the same way
        a local flip would. The response counts updated and refreshed
        leagues; one league's failure never fails the batch.
    POST /api/autopilot/<platform>/<season>/<league_id>/cascade/<id>/accept
        Approve mode: place the cascade's proposed claim or add.
    POST /api/autopilot/<platform>/<season>/<league_id>/cascade/<id>/skip
        Skip the cascade's proposed target; the next one is proposed.
    POST /api/autopilot/<platform>/<season>/<league_id>/cascade/<id>/cancel-claim
        Cancel the cascade's placed claim on ESPN and stop it.
    POST /api/autopilot/<platform>/<season>/<league_id>/execute
        {plan_id, groups: [swap indexes]} - runs autopilot_execute on
        the accepted groups, then notifies per the league's prefs.
    POST /api/autopilot/<platform>/<season>/<league_id>/replan
        Builds a fresh plan (superseding the open one) and returns it.
    POST /api/autopilot/<platform>/<season>/<league_id>/run-now
        Runs this league's scheduled pass immediately (the same
        per-league code path the cron calls) for the signed-in owner.
    POST /api/autopilot/run-all
        Runs the pass for every league the signed-in account has
        Autopilot on for (the My Leagues bar's Run all now) and
        returns per-league results: ran with executed/queued counts,
        skipped with a reason, or failed.
    POST /api/autopilot/kill-switch
        {on: bool} - the account-wide switch (store-level; surfaced
        on the Autopilot page).
    POST /api/cron/autopilot
        CRON_SECRET-authenticated scheduled run (Thu/Sun), dispatched
        on a background thread like /api/cron/notifications.

Every league endpoint is gated by autopilot_access for the session's
account and fails closed with a 404, exactly like the page: for anyone
else the surface does not exist. Execution itself re-checks every
guardrail inside autopilot_execute.
"""
from __future__ import annotations

import hmac
import logging
import os
import threading

from flask import Blueprint, jsonify, request, session

from extensions import limiter

logger = logging.getLogger(__name__)

autopilot_bp = Blueprint("autopilot", __name__)

_run_lock = threading.Lock()


def _gate(platform, season, league_id):
    """(account_id, None) when the session may act on this league, else
    (None, 404 response)."""
    account_id = session.get("account_id")
    if not account_id:
        return None, (jsonify({"error": "Not found"}), 404)
    try:
        from dashboard_services.autopilot_preview import autopilot_access

        if not autopilot_access(account_id, platform, league_id, season):
            return None, (jsonify({"error": "Not found"}), 404)
    except Exception:
        return None, (jsonify({"error": "Not found"}), 404)
    return account_id, None


def _json_body() -> dict:
    return request.get_json(silent=True) or {}


@autopilot_bp.route(
    "/api/autopilot/<platform>/<int:season>/<league_id>/mode", methods=["POST"]
)
@limiter.limit("30 per minute")
def api_autopilot_mode(platform: str, season: int, league_id: str):
    account_id, err = _gate(platform, season, league_id)
    if err:
        return err
    mode = str(_json_body().get("mode") or "").strip().lower()
    if mode not in ("off", "approve", "auto"):
        return jsonify({"ok": False, "error": "Invalid mode"}), 400
    from dashboard_services import autopilot_store as store

    settings = store.save_settings(
        account_id, platform, league_id, season, {"mode": mode}
    )
    return jsonify({"ok": True, "mode": settings["mode"]})


#: Guardrail keys whose change can change what the plan should be.
#: Flipping one rebuilds the league's plan immediately (planning
#: only) so the visible queue never waits for the next scheduled run
#: to catch up. Notification prefs and paused are deliberately
#: absent: they do not change the plan. (The kill switch has its own
#: endpoint and is absent for the same reason.)
_PLAN_AFFECTING_KEYS = (
    "lineups_enabled", "waivers_enabled", "problem_slots_only",
    "faab_cap_per_claim", "faab_cap_per_week", "protected_player_ids",
)


def _refresh_plan_after_guardrail_change(account_id, platform, league_id,
                                         season, new_settings) -> bool:
    """Planning-only plan refresh after a guardrail flip.

    Uses the same build the Run now pass uses (autopilot_plan.
    build_plan, under the scheduler's per-league lock) but never
    executes and never notifies: in Auto mode the rebuilt plan simply
    becomes what the next scheduled run works from, and in Approve
    mode the rebuilt queue waits for taps. Waivers state is
    reconciled with the cascade proposals the queue renders: with
    waivers off, unplaced proposals are deleted (a proposal never
    touched ESPN); with waivers on, proposals are seeded from the
    fresh plan's coverage gaps.

    Never raises. When the rebuild cannot run (mode off, league
    paused, kill switch on, a run already in progress, a failed ESPN
    read) the stored settings stand and the page quietly keeps the
    existing plan. Returns True when anything the page renders may
    have changed, so the caller can swap the queue in place.
    """
    changed = False
    try:
        from dashboard_services import autopilot_store as store

        if not new_settings.get("waivers_enabled"):
            try:
                if store.delete_proposed_cascades(
                        account_id, platform, league_id, season):
                    changed = True
            except Exception:
                logger.debug(
                    "autopilot cascade proposal cleanup failed",
                    exc_info=True)
        from dashboard_services import autopilot_plan, autopilot_schedule

        lock = autopilot_schedule._league_lock(
            autopilot_schedule._league_key(
                account_id, platform, league_id, season))
        if not lock.acquire(blocking=False):
            return changed
        try:
            built = autopilot_plan.build_plan(
                account_id, platform, league_id, season)
        finally:
            lock.release()
        if built.get("status") not in ("planned", "no_moves"):
            return changed
        changed = True
        plan = built.get("plan") or {}
        if plan and new_settings.get("waivers_enabled"):
            try:
                from dashboard_services import autopilot_cascade

                autopilot_cascade.seed_cascades_from_plan(
                    account_id, platform, league_id, season, plan)
            except Exception:
                logger.debug(
                    "autopilot cascade seeding after settings change "
                    "failed", exc_info=True)
    except Exception:
        logger.warning(
            "autopilot plan refresh after settings change failed",
            exc_info=True)
    return changed


@autopilot_bp.route(
    "/api/autopilot/<platform>/<int:season>/<league_id>/settings", methods=["POST"]
)
@limiter.limit("30 per minute")
def api_autopilot_settings(platform: str, season: int, league_id: str):
    account_id, err = _gate(platform, season, league_id)
    if err:
        return err
    body = _json_body()
    updates = {}
    for key in ("lineups_enabled", "problem_slots_only", "notify_push",
                "notify_email", "paused", "waivers_enabled"):
        if key in body:
            updates[key] = bool(body[key])
    for key in ("faab_cap_per_claim", "faab_cap_per_week"):
        if key in body:
            value = body[key]
            if value is None or value == "":
                updates[key] = None
            else:
                try:
                    updates[key] = int(value)
                except (TypeError, ValueError):
                    return jsonify({
                        "ok": False, "error": f"Invalid {key}"}), 400
    if "protected_player_ids" in body:
        try:
            updates["protected_player_ids"] = [
                int(p) for p in (body["protected_player_ids"] or [])
            ]
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "Invalid protected list"}), 400
    if not updates:
        return jsonify({"ok": False, "error": "No settings provided"}), 400
    from dashboard_services import autopilot_store as store

    before = store.get_settings(account_id, platform, league_id, season)
    try:
        settings = store.save_settings(
            account_id, platform, league_id, season, updates
        )
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    plan_refreshed = False
    if any(key in updates and updates[key] != before.get(key)
           for key in _PLAN_AFFECTING_KEYS):
        plan_refreshed = _refresh_plan_after_guardrail_change(
            account_id, platform, league_id, season, settings)
    return jsonify({"ok": True, "plan_refreshed": plan_refreshed, "settings": {
        k: settings[k] for k in (
            "mode", "lineups_enabled", "problem_slots_only", "notify_push",
            "notify_email", "paused", "protected_player_ids",
            "waivers_enabled", "faab_cap_per_claim", "faab_cap_per_week")
    }})


#: The guardrail values "Apply to all my leagues" copies from one
#: league to the account's other usable leagues. Protected players
#: (rosters differ), pause state, mode, and the account kill switch
#: are deliberately absent: they stay per league (or per account).
_APPLY_ALL_KEYS = (
    "lineups_enabled", "waivers_enabled", "problem_slots_only",
    "faab_cap_per_claim", "faab_cap_per_week",
    "notify_push", "notify_email",
)


@autopilot_bp.route(
    "/api/autopilot/<platform>/<int:season>/<league_id>/settings/apply-all",
    methods=["POST"],
)
@limiter.limit("12 per minute")
def api_autopilot_settings_apply_all(platform: str, season: int, league_id: str):
    """Copy this league's guardrails to the account's other usable
    leagues.

    The values come from the source league's STORED settings (the
    page saves every control the moment it changes, so the store is
    what the user sees). Each target league is written through the
    same store path as a local save, then refreshed through the same
    helper a local flip uses: a plan-affecting diff rebuilds that
    league's plan exactly once, and waivers-off clears its unplaced
    cascade proposals (placed claims are untouched). A paused or
    kill-switched league still receives the settings; its rebuild
    simply cannot run, exactly like a local flip there. Leagues are
    independent: one failure is counted and the batch continues.
    """
    account_id, err = _gate(platform, season, league_id)
    if err:
        return err
    from dashboard_services import autopilot_store as store
    from dashboard_services.autopilot_preview import other_usable_leagues

    source = store.get_settings(account_id, platform, league_id, season)
    values = {key: source.get(key) for key in _APPLY_ALL_KEYS}
    updated = 0
    refreshed = 0
    failed = 0
    for o_platform, o_league, o_season in other_usable_leagues(
            account_id, platform, league_id, season):
        try:
            before = store.get_settings(
                account_id, o_platform, o_league, o_season)
            settings = store.save_settings(
                account_id, o_platform, o_league, o_season, dict(values))
            updated += 1
            if any(values[key] != before.get(key)
                   for key in _PLAN_AFFECTING_KEYS if key in values):
                if _refresh_plan_after_guardrail_change(
                        account_id, o_platform, o_league, o_season,
                        settings):
                    refreshed += 1
        except Exception:
            failed += 1
            logger.warning(
                "autopilot apply-all failed for league %s",
                o_league, exc_info=True)
    return jsonify({
        "ok": True, "updated": updated, "refreshed": refreshed,
        "failed": failed,
    })


@autopilot_bp.route(
    "/api/autopilot/<platform>/<int:season>/<league_id>/execute", methods=["POST"]
)
@limiter.limit("12 per minute")
def api_autopilot_execute(platform: str, season: int, league_id: str):
    account_id, err = _gate(platform, season, league_id)
    if err:
        return err
    body = _json_body()
    try:
        plan_id = int(body.get("plan_id"))
        groups = [int(g) for g in (body.get("groups") or [])]
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Invalid plan or groups"}), 400
    from dashboard_services import (
        autopilot_execute,
        autopilot_notify,
        autopilot_store as store,
    )

    plan = store.get_plan(plan_id)
    result = autopilot_execute.execute_plan(
        account_id, platform, league_id, season, plan_id,
        accepted_groups=groups,
    )
    # Notifications never fail the execution response. A stale plan
    # may have been replanned inside the executor; notify against the
    # plan that actually ran, and keep the (bulky) plan dict itself
    # out of the API response.
    notify_plan = result.pop("plan", None) or plan
    autopilot_notify.notify_execution(
        account_id, platform, league_id, season, result, notify_plan
    )
    return jsonify({"ok": True, "result": result})


@autopilot_bp.route(
    "/api/autopilot/<platform>/<int:season>/<league_id>/replan", methods=["POST"]
)
@limiter.limit("12 per minute")
def api_autopilot_replan(platform: str, season: int, league_id: str):
    account_id, err = _gate(platform, season, league_id)
    if err:
        return err
    from dashboard_services import autopilot_plan

    try:
        built = autopilot_plan.build_plan(account_id, platform, league_id, season)
    except Exception as exc:
        logger.warning("autopilot replan failed", exc_info=True)
        return jsonify({"ok": False, "error": str(exc)}), 502
    plan = built.get("plan") or {}
    return jsonify({
        "ok": True,
        "status": built.get("status"),
        "plan_id": plan.get("id"),
        "swaps": len(plan.get("swaps") or []),
    })


@autopilot_bp.route(
    "/api/autopilot/<platform>/<int:season>/<league_id>/run-now", methods=["POST"]
)
@limiter.limit("6 per minute")
def api_autopilot_run_now(platform: str, season: int, league_id: str):
    """Manual trigger of this league's scheduled pass, owner-session
    authenticated (the page's Run now button; NOT the cron hook).

    Runs the scheduler's own per-league code path: Auto executes the
    fresh plan, Approve builds + stores it and notifies. A run already
    in progress for the league (cron or manual) answers 409 instead
    of queueing a second heavy plan build behind it.
    """
    account_id, err = _gate(platform, season, league_id)
    if err:
        return err
    from dashboard_services import autopilot_schedule

    outcome = autopilot_schedule.run_league_pass(
        account_id, platform, league_id, season
    )
    o = outcome.get("outcome")
    if o == "already_running":
        return jsonify({
            "ok": False, "status": o,
            "error": "A run is already in progress for this league.",
        }), 409
    if o == "off":
        return jsonify({
            "ok": False, "status": o,
            "error": "Autopilot is off for this league.",
        }), 400
    if o == "no_access":
        return jsonify({"error": "Not found"}), 404
    if o == "error":
        return jsonify({
            "ok": False, "status": o,
            "error": "The run did not complete. Try again.",
        }), 502
    return jsonify({
        "ok": True, "status": o, "swaps": outcome.get("swaps", 0),
        "result_status": outcome.get("result_status"),
    })


@autopilot_bp.route("/api/autopilot/run-all", methods=["POST"])
@limiter.limit("6 per minute")
def api_autopilot_run_all():
    """Manual trigger of the pass for every league the signed-in
    account has Autopilot on for (the My Leagues bar's Run all now
    button; NOT the cron hook).

    Gated like the account-wide kill switch below: no session
    answers 404, so for anyone signed out the surface does not
    exist. The batch only ever touches the caller's own leagues
    (run_account_passes re-checks autopilot_access per league), so
    a signed-in account with nothing on simply gets an empty
    summary. The batch itself lives in autopilot_schedule.
    run_account_passes and never raises: each league comes back as
    ran (with executed/queued move counts), skipped (locked, paused,
    kill switch, lineups off), or failed, and one league's failure
    never stops the rest.
    """
    account_id = session.get("account_id")
    if not account_id:
        return jsonify({"error": "Not found"}), 404
    from dashboard_services import autopilot_schedule

    summary = autopilot_schedule.run_account_passes(account_id)
    return jsonify({"ok": True, **summary})


def _cascade_action(platform: str, season: int, league_id: str,
                    cascade_id: int, action: str):
    """Shared handler for the cascade queue actions. The cascade
    module re-checks every gate and guardrail itself; this layer only
    authenticates the league surface and shapes the response."""
    account_id, err = _gate(platform, season, league_id)
    if err:
        return err
    from dashboard_services import autopilot_cascade

    fn = {
        "accept": autopilot_cascade.accept_cascade,
        "skip": autopilot_cascade.skip_cascade_target,
        "cancel-claim": autopilot_cascade.cancel_cascade_claim,
    }[action]
    outcome = fn(account_id, platform, league_id, season, cascade_id)
    o = outcome.get("outcome")
    if o == "not_found":
        return jsonify({"error": "Not found"}), 404
    if o and o.startswith("gated_"):
        return jsonify({"ok": False, "status": o,
                        "error": "Autopilot cannot act on this league "
                                 "right now."}), 409
    if o == "error":
        return jsonify({"ok": False, "status": o,
                        "error": "The action did not complete. "
                                 "Try again."}), 502
    return jsonify({"ok": True, "result": outcome})


@autopilot_bp.route(
    "/api/autopilot/<platform>/<int:season>/<league_id>/cascade/<int:cascade_id>/accept",
    methods=["POST"],
)
@limiter.limit("12 per minute")
def api_autopilot_cascade_accept(platform: str, season: int,
                                 league_id: str, cascade_id: int):
    return _cascade_action(platform, season, league_id, cascade_id, "accept")


@autopilot_bp.route(
    "/api/autopilot/<platform>/<int:season>/<league_id>/cascade/<int:cascade_id>/skip",
    methods=["POST"],
)
@limiter.limit("12 per minute")
def api_autopilot_cascade_skip(platform: str, season: int,
                               league_id: str, cascade_id: int):
    return _cascade_action(platform, season, league_id, cascade_id, "skip")


@autopilot_bp.route(
    "/api/autopilot/<platform>/<int:season>/<league_id>/cascade/<int:cascade_id>/cancel-claim",
    methods=["POST"],
)
@limiter.limit("12 per minute")
def api_autopilot_cascade_cancel(platform: str, season: int,
                                 league_id: str, cascade_id: int):
    return _cascade_action(
        platform, season, league_id, cascade_id, "cancel-claim")


@autopilot_bp.route("/api/autopilot/kill-switch", methods=["POST"])
@limiter.limit("30 per minute")
def api_autopilot_kill_switch():
    account_id = session.get("account_id")
    if not account_id:
        return jsonify({"error": "Not found"}), 404
    from dashboard_services import autopilot_store as store

    on = bool(_json_body().get("on"))
    return jsonify({"ok": True, "kill_switch": store.set_kill_switch(account_id, on)})


# ---------------------------------------------------------------------------
# Scheduled runs
# ---------------------------------------------------------------------------

def _cron_authorized(data: dict) -> bool:
    """Same convention as /api/cron/notifications: X-Admin-Secret header,
    or CRON_SECRET via the X-Cron-Secret header or the JSON body."""
    admin_secret = os.environ.get("ADMIN_SECRET", "")
    cron_secret = os.environ.get("CRON_SECRET", "")
    header_admin = request.headers.get("X-Admin-Secret", "") or ""
    header_cron = request.headers.get("X-Cron-Secret", "") or ""
    body_secret = str((data or {}).get("secret") or "")
    if admin_secret and header_admin and hmac.compare_digest(header_admin, admin_secret):
        return True
    if cron_secret:
        if header_cron and hmac.compare_digest(header_cron, cron_secret):
            return True
        if body_secret and hmac.compare_digest(body_secret, cron_secret):
            return True
    return False


def _run_schedule_background():
    try:
        from dashboard_services.autopilot_schedule import run_scheduled_runs

        summary = run_scheduled_runs()
        logger.info("[cron/autopilot] %s", summary)
    except Exception:
        logger.warning("[cron/autopilot] run failed", exc_info=True)
    try:
        # Missed-run watchdog: after the pass, check that every Auto
        # league's closed windows actually produced a run, and alert
        # the owner once per missed window. Runs on this same firing
        # (no extra cron service); the watchdog fails quiet when the
        # slate is unavailable and never raises.
        from dashboard_services.autopilot_watchdog import run_watchdog

        watchdog_summary = run_watchdog()
        if watchdog_summary.get("missed"):
            logger.info("[cron/autopilot] watchdog %s", watchdog_summary)
    except Exception:
        logger.warning("[cron/autopilot] watchdog failed", exc_info=True)
    try:
        # Waiver cascade (Phase 1.5): Tuesday-evening seeding from
        # coverage gaps plus the daily evening outcome check and
        # next placement. The pass evening-gates itself, so firings
        # outside the evening are quiet no-ops; it never raises.
        from dashboard_services.autopilot_cascade import run_cascade_pass

        cascade_summary = run_cascade_pass()
        if cascade_summary.get("ran"):
            logger.info("[cron/autopilot] cascade %s", cascade_summary)
    except Exception:
        logger.warning("[cron/autopilot] cascade pass failed", exc_info=True)
    finally:
        try:
            # Flush queued routine notifications as one compiled
            # summary per league (Kaedon, 2026-12-04): clean lineup
            # executions and filled cascades wait in the notify queue
            # instead of emailing one action at a time.
            from dashboard_services.autopilot_notify import (
                flush_queued_notifications,
            )

            flushed = flush_queued_notifications()
            if flushed.get("items"):
                logger.info("[cron/autopilot] notify flush %s", flushed)
        except Exception:
            logger.warning("[cron/autopilot] notify flush failed",
                           exc_info=True)
        _run_lock.release()


@autopilot_bp.route("/api/cron/autopilot", methods=["POST"])
@limiter.limit("60 per minute")
def api_cron_autopilot():
    """Scheduled Autopilot pass (the render.yaml autopilot crons).

    The pass due-gates against the week's real slate in
    autopilot_schedule: leagues run only inside a due window that has
    not been served yet, so the extra candidate firings are no-ops.
    After the pass, the missed-run watchdog (autopilot_watchdog)
    checks the windows that just closed and alerts the owner once
    for any Auto league that never ran.

    Answers 202 immediately and runs on a background thread, with the
    same non-blocking overlap guard as /api/cron/notifications, so a
    slow league read can never pile runs up.
    """
    data = _json_body()
    if not _cron_authorized(data):
        return jsonify({"error": "Forbidden"}), 403
    if not _run_lock.acquire(blocking=False):
        logger.info("[cron/autopilot] skipped, previous run still in progress")
        return jsonify({"ok": True, "skipped": "already_running"}), 202
    threading.Thread(target=_run_schedule_background, daemon=True).start()
    return jsonify({"ok": True, "queued": True}), 202
