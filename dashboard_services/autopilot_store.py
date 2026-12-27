"""Persistence for Autopilot Phase 1: settings, kill switch, plans, audit.

Tables (migration 060_autopilot.sql; also created idempotently here,
following the accounts.py / start_score_bundle pattern):

- ``autopilot_settings``: one row per user_leagues identity
  (account_id, platform, league_id, season): mode, guardrail toggles,
  notification preferences, protected player ids, paused flag. Waiver and
  FAAB columns exist from the start so Phase 1.5 needed no second
  migration; the write path refused to set them until Phase 1.5 landed.
- ``autopilot_account_state``: the account-wide kill switch.
- ``autopilot_plans``: one open plan per league at a time (guardrail 9);
  building a new plan supersedes the old one. Swap groups and the raw
  LINEUP items live as JSONB on the plan row.
- ``autopilot_audit``: append-only event log (guardrail 10). There is no
  update or delete function for it in this module, by design.
- ``autopilot_watchdog_notices``: append-only record of the missed-run
  watchdog's notifications, one row per (league, window). The unique
  constraint is the dedup: a window can be claimed exactly once, so a
  second watchdog pass can never re-notify the same miss.
- ``autopilot_waiver_cascades`` (Phase 1.5, migration 070): one row
  per coverage gap per week, carrying the gap's ranked target list,
  the current target index, the placed claim's id, the cascade status,
  and the per-attempt history. The waiver cascade engine
  (autopilot_cascade) is the only writer.

All functions take the acting account's id explicitly; nothing here reads
Flask session state.
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_TABLES_READY = False

MODES = ("off", "approve", "auto")
PLAN_STATUSES = ("open", "executed", "partial", "failed", "superseded", "already_applied")
AUDIT_ACTIONS = ("planned", "approved", "executed", "skipped", "failed")

#: Settings a caller may write. The waiver / FAAB keys joined the
#: writable set in Phase 1.5, when the waiver probe proved the claim
#: path and the cascade started binding them; before that they were
#: refused so a stored value could never imply claims were supported.
_WRITABLE_SETTINGS = {
    "mode",
    "lineups_enabled",
    "problem_slots_only",
    "notify_push",
    "notify_email",
    "protected_player_ids",
    "paused",
    "waivers_enabled",
    "faab_cap_per_claim",
    "faab_cap_per_week",
}

#: The removed minimum-gain guardrail (Kaedon, 2026-12-23: Autopilot
#: executes the optimal lineup exactly, with no gain floor). It was
#: never a column on autopilot_settings, so no migration is needed;
#: these legacy key names can only arrive in a settings payload or
#: an extra row key, and both paths ignore them: _settings_from_row
#: copies only DEFAULT_SETTINGS keys, and save_settings strips these
#: keys instead of raising or enforcing them, so a stale client or
#: stored value can never resurrect the floor or crash a save.
_LEGACY_IGNORED_SETTINGS = {
    "min_gain",
    "min_projected_gain",
    "gain_threshold",
    "min_gain_threshold",
    "minimum_gain",
    "min_score_gain",
    "score_gain_threshold",
    "projected_gain_threshold",
}

DEFAULT_SETTINGS: Dict[str, Any] = {
    "mode": "off",
    "lineups_enabled": True,
    "problem_slots_only": False,
    "notify_push": True,
    "notify_email": True,
    "protected_player_ids": [],
    "paused": False,
    "waivers_enabled": False,
    "faab_cap_per_claim": None,
    "faab_cap_per_week": None,
}


def _conn():
    from dashboard_services.db import get_conn

    return get_conn()


def init_autopilot_tables() -> None:
    """Create the Autopilot tables once per process. Never raises."""
    global _TABLES_READY
    if _TABLES_READY:
        return
    try:
        with _conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS autopilot_settings (
                    id                  SERIAL PRIMARY KEY,
                    account_id          INTEGER NOT NULL,
                    platform            TEXT NOT NULL,
                    league_id           TEXT NOT NULL,
                    season              INTEGER NOT NULL,
                    mode                TEXT NOT NULL DEFAULT 'off',
                    lineups_enabled     BOOLEAN NOT NULL DEFAULT TRUE,
                    problem_slots_only  BOOLEAN NOT NULL DEFAULT FALSE,
                    notify_push         BOOLEAN NOT NULL DEFAULT TRUE,
                    notify_email        BOOLEAN NOT NULL DEFAULT TRUE,
                    protected_player_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                    paused              BOOLEAN NOT NULL DEFAULT FALSE,
                    waivers_enabled     BOOLEAN NOT NULL DEFAULT FALSE,
                    faab_cap_per_claim  INTEGER,
                    faab_cap_per_week   INTEGER,
                    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
                    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
                    CONSTRAINT valid_autopilot_mode CHECK (mode IN ('off', 'approve', 'auto')),
                    UNIQUE (account_id, platform, league_id, season)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_autopilot_settings_account "
                "ON autopilot_settings(account_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS autopilot_account_state (
                    account_id  INTEGER PRIMARY KEY,
                    kill_switch BOOLEAN NOT NULL DEFAULT FALSE,
                    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS autopilot_plans (
                    id              SERIAL PRIMARY KEY,
                    account_id      INTEGER NOT NULL,
                    platform        TEXT NOT NULL,
                    league_id       TEXT NOT NULL,
                    season          INTEGER NOT NULL,
                    team_id         INTEGER NOT NULL,
                    scoring_period  INTEGER NOT NULL,
                    mode            TEXT NOT NULL,
                    status          TEXT NOT NULL DEFAULT 'open',
                    snapshot        JSONB NOT NULL DEFAULT '{}'::jsonb,
                    snapshot_hash   TEXT NOT NULL,
                    swaps           JSONB NOT NULL DEFAULT '[]'::jsonb,
                    lineup_items    JSONB NOT NULL DEFAULT '[]'::jsonb,
                    issues          JSONB NOT NULL DEFAULT '[]'::jsonb,
                    coverage_gaps   JSONB NOT NULL DEFAULT '[]'::jsonb,
                    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
                    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
                    CONSTRAINT valid_autopilot_plan_status CHECK (
                        status IN ('open', 'executed', 'partial', 'failed',
                                   'superseded', 'already_applied')
                    )
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_autopilot_plans_league "
                "ON autopilot_plans(account_id, platform, league_id, season, status)"
            )
            # Coverage gaps (bye / no-game holes with ranked pickup
            # targets) ride the plan row like swaps and issues; the
            # column postdates the original table, so add it
            # idempotently for existing installs (migration 068).
            conn.execute(
                "ALTER TABLE autopilot_plans "
                "ADD COLUMN IF NOT EXISTS coverage_gaps "
                "JSONB NOT NULL DEFAULT '[]'::jsonb"
            )
            # Waiver upgrades (a healthy starter outscored by a free
            # agent past the waiver bar) ride the plan row the same
            # way; the column postdates the original table, so add
            # it idempotently (migration 091).
            conn.execute(
                "ALTER TABLE autopilot_plans "
                "ADD COLUMN IF NOT EXISTS waiver_upgrades "
                "JSONB NOT NULL DEFAULT '[]'::jsonb"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS autopilot_audit (
                    id              SERIAL PRIMARY KEY,
                    account_id      INTEGER NOT NULL,
                    platform        TEXT NOT NULL,
                    league_id       TEXT NOT NULL,
                    season          INTEGER NOT NULL,
                    plan_id         INTEGER,
                    scoring_period  INTEGER,
                    action          TEXT NOT NULL,
                    mode            TEXT,
                    player_id       INTEGER,
                    player_name     TEXT,
                    from_slot       INTEGER,
                    to_slot         INTEGER,
                    score_delta     DOUBLE PRECISION,
                    detail          TEXT,
                    verification    TEXT,
                    espn_status     TEXT,
                    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
                    CONSTRAINT valid_autopilot_audit_action CHECK (
                        action IN ('planned', 'approved', 'executed', 'skipped', 'failed')
                    )
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_autopilot_audit_league "
                "ON autopilot_audit(account_id, platform, league_id, season, created_at DESC)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS autopilot_watchdog_notices (
                    id              SERIAL PRIMARY KEY,
                    account_id      INTEGER NOT NULL,
                    platform        TEXT NOT NULL,
                    league_id       TEXT NOT NULL,
                    season          INTEGER NOT NULL,
                    scoring_period  INTEGER NOT NULL,
                    window_start    TIMESTAMPTZ NOT NULL,
                    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
                    UNIQUE (account_id, platform, league_id, season,
                            scoring_period, window_start)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS autopilot_window_claims (
                    id              SERIAL PRIMARY KEY,
                    account_id      INTEGER NOT NULL,
                    platform        TEXT NOT NULL,
                    league_id       TEXT NOT NULL,
                    season          INTEGER NOT NULL,
                    scoring_period  INTEGER NOT NULL,
                    window_start    TIMESTAMPTZ NOT NULL,
                    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
                    UNIQUE (account_id, platform, league_id, season,
                            scoring_period, window_start)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS autopilot_waiver_cascades (
                    id              SERIAL PRIMARY KEY,
                    account_id      INTEGER NOT NULL,
                    platform        TEXT NOT NULL,
                    league_id       TEXT NOT NULL,
                    season          INTEGER NOT NULL,
                    scoring_period  INTEGER NOT NULL,
                    plan_id         INTEGER,
                    gap_slot        TEXT NOT NULL,
                    gap_slot_id     INTEGER,
                    gap_reason      TEXT,
                    starter_id      INTEGER,
                    starter_name    TEXT,
                    targets         JSONB NOT NULL DEFAULT '[]'::jsonb,
                    current_index   INTEGER NOT NULL DEFAULT 0,
                    status          TEXT NOT NULL DEFAULT 'proposed',
                    claim_id        TEXT,
                    claim_target_id INTEGER,
                    claim_drop_id   INTEGER,
                    claim_bid       INTEGER,
                    claim_placed_at TIMESTAMPTZ,
                    attempts        JSONB NOT NULL DEFAULT '[]'::jsonb,
                    stop_reason     TEXT,
                    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
                    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
                    CONSTRAINT valid_autopilot_cascade_status CHECK (
                        status IN ('proposed', 'awaiting_processing',
                                   'filled', 'exhausted', 'stopped')
                    ),
                    UNIQUE (account_id, platform, league_id, season,
                            scoring_period, gap_slot_id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_autopilot_cascades_league "
                "ON autopilot_waiver_cascades"
                "(account_id, platform, league_id, season, status)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS autopilot_notify_queue (
                    id          SERIAL PRIMARY KEY,
                    account_id  INTEGER NOT NULL,
                    platform    TEXT NOT NULL,
                    league_id   TEXT NOT NULL,
                    season      INTEGER NOT NULL,
                    kind        TEXT NOT NULL,
                    payload     JSONB NOT NULL DEFAULT '{}'::jsonb,
                    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_autopilot_notify_queue_league "
                "ON autopilot_notify_queue"
                "(account_id, platform, league_id, season, created_at)"
            )
            conn.commit()
        _TABLES_READY = True
    except Exception:
        logger.debug("init_autopilot_tables failed", exc_info=True)


def snapshot_hash(snapshot: Dict[Any, Any], scoring_period: int) -> str:
    """Stable hash of a {player_id: slot_id} lineup snapshot + period."""
    items = sorted((int(k), int(v)) for k, v in (snapshot or {}).items())
    raw = f"{int(scoring_period)}|" + ",".join(f"{p}:{s}" for p, s in items)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _as_json_list(value) -> list:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            return []
    return list(value) if isinstance(value, (list, tuple)) else []


def _settings_from_row(row) -> Dict[str, Any]:
    out = dict(DEFAULT_SETTINGS)
    if row is None:
        return out
    for key in DEFAULT_SETTINGS:
        if key in row and row[key] is not None:
            out[key] = row[key]
    out["protected_player_ids"] = [
        int(p) for p in _as_json_list(out["protected_player_ids"])
        if str(p).lstrip("-").isdigit()
    ]
    return out


# ---------------------------------------------------------------------------
# Settings + kill switch
# ---------------------------------------------------------------------------

def get_settings(account_id, platform, league_id, season) -> Dict[str, Any]:
    """Stored settings for one league identity, defaults when unset."""
    init_autopilot_tables()
    with _conn() as conn:
        row = conn.execute(
            """SELECT * FROM autopilot_settings
               WHERE account_id = %s AND platform = %s AND league_id = %s
                 AND season = %s""",
            (int(account_id), str(platform), str(league_id), int(season)),
        ).fetchone()
    return _settings_from_row(row)


def save_settings(account_id, platform, league_id, season, updates: Dict[str, Any]) -> Dict[str, Any]:
    """Upsert settings. Unknown keys raise, except the removed
    minimum-gain guardrail's legacy keys, which are stripped and
    ignored so a stale stored value or client can never enforce
    a gain floor again (or crash the save)."""
    updates = dict(updates or {})
    for legacy_key in _LEGACY_IGNORED_SETTINGS:
        updates.pop(legacy_key, None)
    unknown = set(updates) - _WRITABLE_SETTINGS
    if unknown:
        raise ValueError(f"Unknown autopilot settings: {sorted(unknown)}")
    if "mode" in updates and updates["mode"] not in MODES:
        raise ValueError(f"Invalid autopilot mode: {updates['mode']!r}")
    if "protected_player_ids" in updates:
        updates["protected_player_ids"] = [
            int(p) for p in (updates["protected_player_ids"] or [])
        ]
    for cap_key in ("faab_cap_per_claim", "faab_cap_per_week"):
        if cap_key in updates and updates[cap_key] is not None:
            try:
                cap = int(updates[cap_key])
            except (TypeError, ValueError):
                raise ValueError(f"Invalid {cap_key}: {updates[cap_key]!r}")
            if cap < 0:
                raise ValueError(f"Invalid {cap_key}: {cap} (must be >= 0)")
            updates[cap_key] = cap
    current = get_settings(account_id, platform, league_id, season)
    # Auto means full autonomy (Kaedon, 2026-12-24): a league being
    # switched INTO Auto gets waivers on by default, so Auto never
    # silently does nothing on the waiver wire. This only fires on
    # the transition into Auto and only when the save does not carry
    # its own waivers_enabled value: an explicit user-off in the same
    # save (or any later save) stands, and the cascade flags it on
    # the run instead of overriding it.
    if updates.get("mode") == "auto" and current.get("mode") != "auto" \
            and "waivers_enabled" not in updates:
        updates["waivers_enabled"] = True
    current.update(updates)
    init_autopilot_tables()
    with _conn() as conn:
        conn.execute(
            """INSERT INTO autopilot_settings
                   (account_id, platform, league_id, season, mode,
                    lineups_enabled, problem_slots_only, notify_push,
                    notify_email, protected_player_ids, paused,
                    waivers_enabled, faab_cap_per_claim, faab_cap_per_week,
                    updated_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s,
                       %s, %s, %s, now())
               ON CONFLICT (account_id, platform, league_id, season)
               DO UPDATE SET mode = EXCLUDED.mode,
                             lineups_enabled = EXCLUDED.lineups_enabled,
                             problem_slots_only = EXCLUDED.problem_slots_only,
                             notify_push = EXCLUDED.notify_push,
                             notify_email = EXCLUDED.notify_email,
                             protected_player_ids = EXCLUDED.protected_player_ids,
                             paused = EXCLUDED.paused,
                             waivers_enabled = EXCLUDED.waivers_enabled,
                             faab_cap_per_claim = EXCLUDED.faab_cap_per_claim,
                             faab_cap_per_week = EXCLUDED.faab_cap_per_week,
                             updated_at = now()""",
            (
                int(account_id), str(platform), str(league_id), int(season),
                current["mode"], bool(current["lineups_enabled"]),
                bool(current["problem_slots_only"]), bool(current["notify_push"]),
                bool(current["notify_email"]),
                json.dumps(current["protected_player_ids"]),
                bool(current["paused"]), bool(current["waivers_enabled"]),
                current["faab_cap_per_claim"], current["faab_cap_per_week"],
            ),
        )
        conn.commit()
    return get_settings(account_id, platform, league_id, season)


def get_kill_switch(account_id) -> bool:
    """Account-wide Autopilot kill switch. Defaults to off."""
    init_autopilot_tables()
    with _conn() as conn:
        row = conn.execute(
            "SELECT kill_switch FROM autopilot_account_state WHERE account_id = %s",
            (int(account_id),),
        ).fetchone()
    return bool(row and row["kill_switch"])


def set_kill_switch(account_id, on: bool) -> bool:
    init_autopilot_tables()
    with _conn() as conn:
        conn.execute(
            """INSERT INTO autopilot_account_state (account_id, kill_switch, updated_at)
               VALUES (%s, %s, now())
               ON CONFLICT (account_id)
               DO UPDATE SET kill_switch = EXCLUDED.kill_switch, updated_at = now()""",
            (int(account_id), bool(on)),
        )
        conn.commit()
    return get_kill_switch(account_id)


def set_paused(account_id, platform, league_id, season, paused: bool) -> Dict[str, Any]:
    """Per-league pause (used by the panel and by verification failures)."""
    return save_settings(
        account_id, platform, league_id, season, {"paused": bool(paused)}
    )


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------

def _plan_from_row(row) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    out = dict(row)
    for key in ("snapshot", "swaps", "lineup_items", "issues",
                "coverage_gaps", "waiver_upgrades"):
        value = out.get(key)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except Exception:
                value = {} if key == "snapshot" else []
        out[key] = value
    return out


def save_plan(account_id, platform, league_id, season, plan: Dict[str, Any]) -> Dict[str, Any]:
    """Store a new open plan, superseding any open plan for the league."""
    init_autopilot_tables()
    snap = {int(k): int(v) for k, v in (plan.get("snapshot") or {}).items()}
    period = int(plan["scoring_period"])
    with _conn() as conn:
        conn.execute(
            """UPDATE autopilot_plans SET status = 'superseded', updated_at = now()
               WHERE account_id = %s AND platform = %s AND league_id = %s
                 AND season = %s AND status = 'open'""",
            (int(account_id), str(platform), str(league_id), int(season)),
        )
        row = conn.execute(
            """INSERT INTO autopilot_plans
                   (account_id, platform, league_id, season, team_id,
                    scoring_period, mode, status, snapshot, snapshot_hash,
                    swaps, lineup_items, issues, coverage_gaps,
                    waiver_upgrades)
               VALUES (%s, %s, %s, %s, %s, %s, %s, 'open', %s::jsonb, %s,
                       %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb,
                       %s::jsonb)
               RETURNING *""",
            (
                int(account_id), str(platform), str(league_id), int(season),
                int(plan["team_id"]), period, str(plan.get("mode") or "approve"),
                json.dumps(snap), snapshot_hash(snap, period),
                json.dumps(plan.get("swaps") or []),
                json.dumps(plan.get("lineup_items") or []),
                json.dumps(plan.get("issues") or []),
                json.dumps(plan.get("coverage_gaps") or []),
                json.dumps(plan.get("waiver_upgrades") or []),
            ),
        ).fetchone()
        conn.commit()
    return _plan_from_row(row)


def get_plan(plan_id) -> Optional[Dict[str, Any]]:
    init_autopilot_tables()
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM autopilot_plans WHERE id = %s", (int(plan_id),)
        ).fetchone()
    return _plan_from_row(row)


def get_open_plan(account_id, platform, league_id, season) -> Optional[Dict[str, Any]]:
    init_autopilot_tables()
    with _conn() as conn:
        row = conn.execute(
            """SELECT * FROM autopilot_plans
               WHERE account_id = %s AND platform = %s AND league_id = %s
                 AND season = %s AND status = 'open'
               ORDER BY id DESC LIMIT 1""",
            (int(account_id), str(platform), str(league_id), int(season)),
        ).fetchone()
    return _plan_from_row(row)


def plan_exists_since(account_id, platform, league_id, season,
                      scoring_period, since, *, statuses=None) -> bool:
    """Whether any plan exists for the league + scoring period built
    at or after ``since`` (optionally restricted to plan statuses).

    The scheduler's served-window check reads through this: a plan
    built inside a due window is the record that the window's pass
    happened, so no parallel run-tracking table exists.
    """
    init_autopilot_tables()
    sql = (
        "SELECT 1 FROM autopilot_plans"
        " WHERE account_id = %s AND platform = %s AND league_id = %s"
        " AND season = %s AND scoring_period = %s AND created_at >= %s"
    )
    params: List[Any] = [
        int(account_id), str(platform), str(league_id), int(season),
        int(scoring_period), since,
    ]
    if statuses:
        sql += " AND status IN (" + ", ".join(["%s"] * len(statuses)) + ")"
        params.extend(str(s) for s in statuses)
    sql += " LIMIT 1"
    with _conn() as conn:
        row = conn.execute(sql, params).fetchone()
    return row is not None


def set_plan_status(plan_id, status: str) -> None:
    if status not in PLAN_STATUSES:
        raise ValueError(f"Invalid plan status: {status!r}")
    init_autopilot_tables()
    with _conn() as conn:
        conn.execute(
            "UPDATE autopilot_plans SET status = %s, updated_at = now() WHERE id = %s",
            (status, int(plan_id)),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Audit (append-only: insert + read, nothing else)
# ---------------------------------------------------------------------------

def record_audit(
    account_id, platform, league_id, season, action: str, *,
    plan_id=None, scoring_period=None, mode=None, player_id=None,
    player_name=None, from_slot=None, to_slot=None, score_delta=None,
    detail=None, verification=None, espn_status=None,
) -> None:
    """Append one audit entry. Never raises (auditing must not break a run;
    a failure here is logged and the caller's outcome stands)."""
    if action not in AUDIT_ACTIONS:
        raise ValueError(f"Invalid audit action: {action!r}")
    try:
        init_autopilot_tables()
        with _conn() as conn:
            conn.execute(
                """INSERT INTO autopilot_audit
                       (account_id, platform, league_id, season, plan_id,
                        scoring_period, action, mode, player_id, player_name,
                        from_slot, to_slot, score_delta, detail, verification,
                        espn_status)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                           %s, %s, %s, %s)""",
                (
                    int(account_id), str(platform), str(league_id), int(season),
                    int(plan_id) if plan_id is not None else None,
                    int(scoring_period) if scoring_period is not None else None,
                    action, mode,
                    int(player_id) if player_id is not None else None,
                    player_name,
                    int(from_slot) if from_slot is not None else None,
                    int(to_slot) if to_slot is not None else None,
                    float(score_delta) if score_delta is not None else None,
                    detail, verification, espn_status,
                ),
            )
            conn.commit()
    except Exception:
        logger.warning("autopilot audit write failed", exc_info=True)


def list_audit(account_id, platform, league_id, season, limit: int = 50) -> List[Dict[str, Any]]:
    init_autopilot_tables()
    with _conn() as conn:
        rows = conn.execute(
            """SELECT * FROM autopilot_audit
               WHERE account_id = %s AND platform = %s AND league_id = %s
                 AND season = %s
               ORDER BY id DESC LIMIT %s""",
            (int(account_id), str(platform), str(league_id), int(season),
             int(limit)),
        ).fetchall()
    return [dict(r) for r in rows or []]


# ---------------------------------------------------------------------------
# Watchdog notices (append-only dedup for missed-run alerts)
# ---------------------------------------------------------------------------

def watchdog_notice_exists(account_id, platform, league_id, season,
                           scoring_period, window_start) -> bool:
    """Whether a missed-run notice was already recorded for this window."""
    init_autopilot_tables()
    with _conn() as conn:
        row = conn.execute(
            """SELECT 1 FROM autopilot_watchdog_notices
               WHERE account_id = %s AND platform = %s AND league_id = %s
                 AND season = %s AND scoring_period = %s
                 AND window_start = %s
               LIMIT 1""",
            (int(account_id), str(platform), str(league_id), int(season),
             int(scoring_period), window_start),
        ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Waiver cascades (Phase 1.5)
# ---------------------------------------------------------------------------

CASCADE_STATUSES = (
    "proposed", "awaiting_processing", "filled", "exhausted", "stopped",
)
#: A cascade in one of these statuses still has work to do.
CASCADE_ACTIVE_STATUSES = ("proposed", "awaiting_processing")

_CASCADE_JSON_KEYS = ("targets", "attempts")
_CASCADE_WRITABLE = {
    "current_index", "status", "claim_id", "claim_target_id",
    "claim_drop_id", "claim_bid", "claim_placed_at", "attempts",
    "stop_reason", "targets",
}


def _cascade_from_row(row) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    out = dict(row)
    for key in _CASCADE_JSON_KEYS:
        value = out.get(key)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except Exception:
                value = []
        out[key] = value if isinstance(value, list) else []
    return out


def create_cascade(account_id, platform, league_id, season,
                   cascade: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Insert one cascade row. The unique (league, week, gap slot)
    constraint is the dedup: when a cascade already exists for the
    gap, returns None and the existing row stands."""
    init_autopilot_tables()
    with _conn() as conn:
        row = conn.execute(
            """INSERT INTO autopilot_waiver_cascades
                   (account_id, platform, league_id, season,
                    scoring_period, plan_id, gap_slot, gap_slot_id,
                    gap_reason, starter_id, starter_name, targets,
                    current_index, status, attempts)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                       %s::jsonb, %s, %s, %s::jsonb)
               ON CONFLICT (account_id, platform, league_id, season,
                            scoring_period, gap_slot_id)
               DO NOTHING
               RETURNING *""",
            (
                int(account_id), str(platform), str(league_id), int(season),
                int(cascade["scoring_period"]),
                int(cascade["plan_id"]) if cascade.get("plan_id") is not None else None,
                str(cascade.get("gap_slot") or ""),
                int(cascade["gap_slot_id"]) if cascade.get("gap_slot_id") is not None else None,
                cascade.get("gap_reason"),
                int(cascade["starter_id"]) if cascade.get("starter_id") is not None else None,
                cascade.get("starter_name"),
                json.dumps(cascade.get("targets") or []),
                int(cascade.get("current_index") or 0),
                str(cascade.get("status") or "proposed"),
                json.dumps(cascade.get("attempts") or []),
            ),
        ).fetchone()
        conn.commit()
    return _cascade_from_row(row)


def get_cascade(cascade_id) -> Optional[Dict[str, Any]]:
    init_autopilot_tables()
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM autopilot_waiver_cascades WHERE id = %s",
            (int(cascade_id),),
        ).fetchone()
    return _cascade_from_row(row)


def list_cascades(account_id, platform, league_id, season, *,
                  scoring_period=None, active_only: bool = False
                  ) -> List[Dict[str, Any]]:
    """Cascade rows for one league identity, oldest first. Optionally
    restricted to one scoring period and/or to active statuses."""
    init_autopilot_tables()
    sql = (
        "SELECT * FROM autopilot_waiver_cascades"
        " WHERE account_id = %s AND platform = %s AND league_id = %s"
        " AND season = %s"
    )
    params: List[Any] = [
        int(account_id), str(platform), str(league_id), int(season),
    ]
    if scoring_period is not None:
        sql += " AND scoring_period = %s"
        params.append(int(scoring_period))
    if active_only:
        sql += " AND status IN ('proposed', 'awaiting_processing')"
    sql += " ORDER BY id ASC"
    with _conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_cascade_from_row(r) for r in rows or []]


def update_cascade(cascade_id, **fields) -> Optional[Dict[str, Any]]:
    """Update the mutable cascade fields. Unknown fields raise."""
    unknown = set(fields) - _CASCADE_WRITABLE
    if unknown:
        raise ValueError(f"Unknown cascade fields: {sorted(unknown)}")
    if "status" in fields and fields["status"] not in CASCADE_STATUSES:
        raise ValueError(f"Invalid cascade status: {fields['status']!r}")
    if not fields:
        return get_cascade(cascade_id)
    init_autopilot_tables()
    sets = []
    params: List[Any] = []
    for key, value in fields.items():
        if key in _CASCADE_JSON_KEYS:
            sets.append(f"{key} = %s::jsonb")
            params.append(json.dumps(value or []))
        else:
            sets.append(f"{key} = %s")
            params.append(value)
    sets.append("updated_at = now()")
    params.append(int(cascade_id))
    with _conn() as conn:
        row = conn.execute(
            f"UPDATE autopilot_waiver_cascades SET {', '.join(sets)}"
            " WHERE id = %s RETURNING *",
            params,
        ).fetchone()
        conn.commit()
    return _cascade_from_row(row)


def delete_proposed_cascades(account_id, platform, league_id, season) -> int:
    """Delete waiver cascades still in 'proposed' status for a league.

    Used when waivers are turned off in the guardrails: a proposal
    never touched ESPN, so removing the row is the whole cleanup.
    A cascade with a claim already placed (awaiting_processing) and
    settled cascades are history and are never deleted here.
    Returns the number of rows removed.
    """
    init_autopilot_tables()
    with _conn() as conn:
        rows = conn.execute(
            """DELETE FROM autopilot_waiver_cascades
               WHERE account_id = %s AND platform = %s AND league_id = %s
                 AND season = %s AND status = 'proposed'
               RETURNING id""",
            (int(account_id), str(platform), str(league_id), int(season)),
        ).fetchall()
        conn.commit()
    return len(rows or [])


def claim_watchdog_notice(account_id, platform, league_id, season,
                          scoring_period, window_start) -> bool:
    """Claim the right to notify a missed window. Append-only insert;
    the table's unique constraint makes the claim atomic, so exactly
    one caller ever wins it for a given (league, window). Returns True
    when this caller claimed it (and must send the notification),
    False when it was already claimed."""
    init_autopilot_tables()
    with _conn() as conn:
        row = conn.execute(
            """INSERT INTO autopilot_watchdog_notices
                   (account_id, platform, league_id, season,
                    scoring_period, window_start)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (account_id, platform, league_id, season,
                            scoring_period, window_start)
               DO NOTHING
               RETURNING id""",
            (int(account_id), str(platform), str(league_id), int(season),
             int(scoring_period), window_start),
        ).fetchone()
        conn.commit()
    return row is not None


def claim_window(account_id, platform, league_id, season,
                 scoring_period, window_start) -> bool:
    """Claim the right to SERVE a scheduled window for a league.

    Same atomic append-only insert as claim_watchdog_notice: the
    table's unique constraint means exactly one caller ever wins the
    claim for a given (league, window), across every process and
    container that fires the cron hook. The scheduler claims before
    running a league pass (the plan-based served check alone races:
    two concurrent passes both read "unserved" before either has a
    plan to show for it, both execute, and both notify, which is how
    identical Autopilot emails went out twice on 2026-12-27). Returns
    True when this caller claimed the window and must run the pass,
    False when another pass already claimed it."""
    init_autopilot_tables()
    with _conn() as conn:
        row = conn.execute(
            """INSERT INTO autopilot_window_claims
                   (account_id, platform, league_id, season,
                    scoring_period, window_start)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (account_id, platform, league_id, season,
                            scoring_period, window_start)
               DO NOTHING
               RETURNING id""",
            (int(account_id), str(platform), str(league_id), int(season),
             int(scoring_period), window_start),
        ).fetchone()
        conn.commit()
    return row is not None


def release_window_claim(account_id, platform, league_id, season,
                         scoring_period, window_start) -> None:
    """Give a window claim back when the claiming pass did not serve
    the window (it errored, or a gate refused it), so the next firing
    in the same window can retry instead of the claim suppressing the
    league until the window closes. A pass that ran (executed, queued
    or no-moves) keeps its claim."""
    init_autopilot_tables()
    with _conn() as conn:
        conn.execute(
            """DELETE FROM autopilot_window_claims
               WHERE account_id = %s AND platform = %s
                 AND league_id = %s AND season = %s
                 AND scoring_period = %s AND window_start = %s""",
            (int(account_id), str(platform), str(league_id), int(season),
             int(scoring_period), window_start),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Notification queue: routine reports wait here for one compiled summary
# ---------------------------------------------------------------------------

def queue_notification(account_id, platform, league_id, season, kind,
                       payload: Dict[str, Any]) -> Optional[int]:
    """Queue one routine Autopilot report for the compiled summary.

    Routine reports (a clean lineup execution, a filled coverage gap)
    are not emailed one by one (Kaedon, 2026-12-04): they wait here
    until autopilot_notify.flush_queued_notifications delivers them as
    one compiled message per league at the end of an Autopilot cron
    pass. Action-needed events never queue; they dispatch immediately
    through autopilot_notify._send. Returns the queue row id.
    """
    init_autopilot_tables()
    with _conn() as conn:
        row = conn.execute(
            """INSERT INTO autopilot_notify_queue
                   (account_id, platform, league_id, season, kind, payload)
               VALUES (%s, %s, %s, %s, %s, %s)
               RETURNING id""",
            (int(account_id), str(platform), str(league_id), int(season),
             str(kind), json.dumps(payload or {})),
        ).fetchone()
        conn.commit()
    return int(row["id"]) if row else None


def list_queued_notifications() -> List[Dict[str, Any]]:
    """Every queued routine report, oldest first."""
    init_autopilot_tables()
    with _conn() as conn:
        rows = conn.execute(
            """SELECT id, account_id, platform, league_id, season, kind,
                      payload, created_at
               FROM autopilot_notify_queue
               ORDER BY created_at, id"""
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        payload = item.get("payload")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (TypeError, ValueError):
                payload = {}
        item["payload"] = payload or {}
        out.append(item)
    return out


def delete_queued_notifications(ids) -> int:
    """Remove flushed queue rows by id. Returns how many were removed."""
    ids = [int(i) for i in (ids or [])]
    if not ids:
        return 0
    init_autopilot_tables()
    with _conn() as conn:
        row = conn.execute(
            "DELETE FROM autopilot_notify_queue WHERE id = ANY(%s) "
            "RETURNING id",
            (ids,),
        ).fetchall()
        conn.commit()
    return len(row)
