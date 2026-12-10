"""Web push notification subsystem: VAPID keys, subscription CRUD, per-league
preferences, admin broadcast, and the cron notification hook.

Routes:
    /api/push/vapid-public-key
    /api/push/subscribe        (POST)
    /api/push/unsubscribe      (POST)
    /api/push/leagues
    /api/push/preferences      (GET, PUT)
    /api/push/broadcast        (POST, admin)
    /api/cron/notifications    (POST, admin; type=hourly|daily|weekly|scorezone|injury|recap)
                               weekly = weekly email digest (utils.weekly_email)
                               recap  = Tuesday weekly-recap push (notify_recap_ready)

Extracted from app.py. Depends on extensions.limiter + dashboard_services/utils
(DB, pywebpush, push_notifications) - no app.py internals. _push_broadcast is
imported by app.py's changelog startup notifier.
"""
from __future__ import annotations

import hmac
import logging
import os
import threading

from flask import Blueprint, jsonify, request, session

from extensions import limiter

logger = logging.getLogger(__name__)

push_bp = Blueprint("push", __name__)


# ── Push notifications ─────────────────────────────────────────────────────────

_PUSH_TABLE_INIT = False
_VAPID_KEYS: dict | None = None


def _init_push_table():
    global _PUSH_TABLE_INIT
    if _PUSH_TABLE_INIT:
        return
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS push_subscriptions (
                    id         SERIAL PRIMARY KEY,
                    endpoint   TEXT UNIQUE NOT NULL,
                    p256dh     TEXT NOT NULL,
                    auth       TEXT NOT NULL,
                    league_id  TEXT,
                    platform   TEXT DEFAULT 'sleeper',
                    owner_id   TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            # Migrate existing tables that predate the league/owner/prefs columns
            for col, defn in [("league_id", "TEXT"), ("platform", "TEXT DEFAULT 'sleeper'"), ("owner_id", "TEXT"), ("prefs", "TEXT")]:
                try:
                    conn.execute(f"ALTER TABLE push_subscriptions ADD COLUMN IF NOT EXISTS {col} {defn}")
                except Exception:
                    logger.debug("suppressed exception", exc_info=True)
            # Digest mode is per-account, not per-device: account_key holds the
            # signed-in Google account id from the session at subscribe time.
            # Rows subscribed while signed out keep account_key NULL and fall
            # back to per-endpoint digest grouping.
            try:
                conn.execute("ALTER TABLE push_subscriptions ADD COLUMN IF NOT EXISTS account_key TEXT")
                conn.execute("CREATE INDEX IF NOT EXISTS push_subscriptions_account_key_idx ON push_subscriptions (account_key)")
                # Perf: every broadcast filters by (league_id, owner_id); the
                # existing endpoint/account_key indexes do not serve these.
                conn.execute("CREATE INDEX IF NOT EXISTS push_subscriptions_league_owner_idx ON push_subscriptions (league_id, owner_id)")
            except Exception:
                logger.debug("suppressed exception", exc_info=True)
            conn.commit()
            # Per-league opt-outs: toggling a league off in notification settings
            # records (endpoint, league_id) here so the auto-enroll backfill
            # (bulk subscribe on page load) doesn't resurrect it. Toggling the
            # league back on clears the row.
            try:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS push_league_optouts (
                        endpoint   TEXT NOT NULL,
                        league_id  TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        PRIMARY KEY (endpoint, league_id)
                    )
                """)
                conn.commit()
            except Exception:
                logger.debug("suppressed exception", exc_info=True)
            # Multi-league support: a device (endpoint) can subscribe to several
            # leagues -- one row per (endpoint, league_id). Replace the old
            # endpoint-unique constraint with a composite unique index. All
            # league_ids are normalized to '' (never NULL) so the index is exact.
            try:
                conn.execute("UPDATE push_subscriptions SET league_id = '' WHERE league_id IS NULL")
                conn.execute("""
                    DELETE FROM push_subscriptions a USING push_subscriptions b
                    WHERE a.id < b.id AND a.endpoint = b.endpoint
                      AND COALESCE(a.league_id, '') = COALESCE(b.league_id, '')
                """)
                conn.execute("ALTER TABLE push_subscriptions DROP CONSTRAINT IF EXISTS push_subscriptions_endpoint_key")
                conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS push_sub_endpoint_league_idx ON push_subscriptions (endpoint, league_id)")
                conn.commit()
            except Exception as _mig_exc:
                logger.warning("[push] composite-key migration skipped: %s", _mig_exc)
        _PUSH_TABLE_INIT = True
    except Exception as exc:
        logger.warning("[push] table init failed: %s", exc)


def _get_vapid_keys() -> dict | None:
    global _VAPID_KEYS
    if _VAPID_KEYS:
        return _VAPID_KEYS
    pub  = os.environ.get("VAPID_PUBLIC_KEY", "").strip()
    priv = os.environ.get("VAPID_PRIVATE_KEY", "").replace("\\n", "\n").strip()
    if pub and priv:
        from utils.push_notifications import _normalize_vapid_private_key
        _VAPID_KEYS = {"public": pub, "private": _normalize_vapid_private_key(priv)}
        return _VAPID_KEYS
    # Generate ephemeral keys for this session; set env vars to persist
    try:
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.backends import default_backend
        from cryptography.hazmat.primitives import serialization
        import base64 as _b64
        priv_key = ec.generate_private_key(ec.SECP256R1(), default_backend())
        pub_raw  = priv_key.public_key().public_bytes(
            serialization.Encoding.X962,
            serialization.PublicFormat.UncompressedPoint,
        )
        priv_pem = priv_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        ).decode()
        pub_b64  = _b64.urlsafe_b64encode(pub_raw).rstrip(b"=").decode()
        logger.info(
            "[vapid] Generated ephemeral VAPID keys. Add to Render env vars to persist:\n"
            "  VAPID_PUBLIC_KEY=%s\n  VAPID_PRIVATE_KEY=%s",
            pub_b64,
            priv_pem.replace("\n", "\\n"),
        )
        _VAPID_KEYS = {"public": pub_b64, "private": priv_pem}
        return _VAPID_KEYS
    except Exception as exc:
        logger.warning("[vapid] key generation failed: %s", exc)
        return None


@push_bp.route("/api/push/vapid-public-key")
def api_push_vapid_public_key():
    keys = _get_vapid_keys()
    if not keys:
        return jsonify({"error": "Push not configured"}), 503
    return jsonify({"publicKey": keys["public"]})


def _resolve_league_owner_id(conn, league_id, platform, *, session_yahoo_guid=None,
                               team_id=None, fallback_owner_id=None,
                               account_yahoo_guids=None):
    """Resolve the platform-specific roster owner_id for a league.

    The stored owner_id must match the roster's owner_id at broadcast time
    (_broadcast_owner does an exact match on owner_id). Each platform uses a
    different ID namespace:
    - sleeper: Sleeper user_id (the session's viewer_user_id)
    - yahoo: the SUBSCRIBER's own manager guid (NOT the numeric team_id, and
      never another manager's guid)
    - espn: member ID from owners[0].id (NOT team_id; SWID brace variants
      are handled by owner_id_variants at broadcast time)
    - fleaflicker/mfl: team_id

    Yahoo caution: yahoo_league_owners records EVERY Yahoo user who ever
    authorized while viewing a league (it exists so background jobs can fetch
    a league on any authorized viewer's token). "Most recently seen guid" is
    therefore not the subscriber's identity -- using it wrote other managers'
    guids onto subscribers' rows, so devices got TD alerts for players on
    someone else's roster. Only the session's own guid or the signed-in
    account's linked Yahoo identity may be used here.
    """
    platform = (platform or "sleeper").lower()
    if platform == "sleeper":
        return fallback_owner_id
    if platform == "yahoo":
        # Prefer the session's Yahoo guid (user just authenticated via Yahoo).
        if session_yahoo_guid:
            return str(session_yahoo_guid).strip() or team_id
        # Then the signed-in account's own linked Yahoo identity. This is the
        # subscriber themself, never another viewer of the league.
        for guid in account_yahoo_guids or []:
            guid = str(guid or "").strip()
            if guid:
                return guid
        # Last resort: team_id won't match the roster guid, but it is better
        # than a Sleeper user_id from another league's session, and far
        # better than another manager's guid.
        return team_id
    # espn, fleaflicker, mfl and others: the roster owner_id is the team_id.
    return team_id or fallback_owner_id


@push_bp.route("/api/push/subscribe", methods=["POST"])
@limiter.limit("30 per minute")
def api_push_subscribe():
    data      = request.get_json(force=True) or {}
    endpoint  = data.get("endpoint", "").strip()
    p256dh    = (data.get("keys") or {}).get("p256dh", "").strip()
    auth      = (data.get("keys") or {}).get("auth",   "").strip()
    platform  = (data.get("platform")  or "sleeper").strip()
    # owner_id must match the *platform* roster owner id (Sleeper user id / ESPN
    # SWID) so per-owner pushes (_broadcast_owner: WHERE league_id AND owner_id)
    # actually reach this device. The signed-in Google account_id lives in a
    # different namespace and never equals a roster owner_id, so storing it here
    # silently dropped every owner-targeted notification (value drops, playoff
    # odds, breakouts, matchup preview, standings, close game, injury, ScoreZone,
    # per-owner lineup lock). Prefer the session's resolved platform viewer id,
    # then the client-supplied owner_id (the settings-modal league toggle path).
    owner_id  = (str(session.get("viewer_user_id") or "").strip()
                 or (data.get("owner_id") or "").strip() or None)
    # account_key: the signed-in Google account id. Digest mode is per-account,
    # so the account key ties this device's rows to the user's other devices.
    account_key = str(session.get("account_id") or "").strip() or None
    # Accept either a single league_id or a league_ids[] array (register the
    # device for every league at once -- the default-to-all subscribe path).
    raw_leagues = data.get("league_ids")
    is_bulk = isinstance(raw_leagues, list) and bool(raw_leagues)
    if not is_bulk:
        raw_leagues = [data.get("league_id")]
    leagues = list(dict.fromkeys((str(l).strip() if l else "") for l in raw_leagues))
    if not (endpoint and p256dh and auth):
        return jsonify({"error": "Invalid subscription"}), 400
    _init_push_table()
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            if is_bulk:
                # Auto-enroll backfill: skip leagues this device explicitly
                # opted out of so a settings toggle-off stays off.
                opted = {
                    r["league_id"]
                    for r in conn.execute(
                        "SELECT league_id FROM push_league_optouts WHERE endpoint = %s",
                        (endpoint,),
                    ).fetchall()
                }
                leagues = [lid for lid in leagues if lid not in opted]
                # Bulk subscribe doesn't send per-league owner_ids. Resolve them
                # from the account's team_ids: for fleaflicker/espn/yahoo/mfl the
                # roster owner_id IS the team_id, so TD notifier matching works.
                # (Sleeper uses user_id, not team_id, so it keeps the session's
                # viewer_user_id which is correct when subscribing from a
                # Sleeper league page.)
                team_ids = {}
                if account_key and platform != "sleeper":
                    try:
                        for r in conn.execute(
                            "SELECT league_id, team_id FROM user_leagues "
                            "WHERE account_id = %s AND platform = %s AND team_id IS NOT NULL",
                            (account_key, platform),
                        ).fetchall():
                            if r["league_id"] and r["team_id"]:
                                team_ids[str(r["league_id"])] = str(r["team_id"])
                    except Exception:
                        pass
            else:
                # Explicit single-league subscribe (settings toggle-on):
                # clear any prior opt-out for these leagues.
                for lid in leagues:
                    if lid:
                        conn.execute(
                            "DELETE FROM push_league_optouts WHERE endpoint = %s AND league_id = %s",
                            (endpoint, lid),
                        )
            # The per-league platform is sent by the client (bulk subscribe groups
            # league_ids by platform), so resolve each league's owner_id in its
            # own namespace. For the single-league toggle path the client sends
            # owner_id explicitly (window._viewerUid); keep that as fallback.
            session_yahoo_guid = session.get("yahoo_guid") or ""
            # The subscriber's own linked Yahoo identity (never another
            # viewer's guid -- see _resolve_league_owner_id).
            account_yahoo_guids = []
            if account_key:
                try:
                    from dashboard_services.accounts import (
                        list_account_platform_ids,
                    )
                    account_yahoo_guids = (
                        list_account_platform_ids(int(account_key), "yahoo") or []
                    )
                except Exception:
                    account_yahoo_guids = []
            for lid in leagues:
                lid_team_id = team_ids.get(str(lid)) if is_bulk else None
                lid_owner = _resolve_league_owner_id(
                    conn, lid, platform,
                    session_yahoo_guid=session_yahoo_guid,
                    team_id=lid_team_id,
                    fallback_owner_id=owner_id,
                    account_yahoo_guids=account_yahoo_guids,
                )
                conn.execute(
                    """
                    INSERT INTO push_subscriptions (endpoint, p256dh, auth, league_id, platform, owner_id, account_key)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (endpoint, league_id) DO UPDATE
                        SET p256dh    = EXCLUDED.p256dh,
                            auth      = EXCLUDED.auth,
                            platform  = COALESCE(EXCLUDED.platform,  push_subscriptions.platform),
                            owner_id  = COALESCE(EXCLUDED.owner_id,  push_subscriptions.owner_id),
                            account_key = COALESCE(EXCLUDED.account_key, push_subscriptions.account_key)
                    """,
                    (endpoint, p256dh, auth, lid, platform, lid_owner or owner_id, account_key),
                )
            # Keep notification-type prefs consistent across all of this device's
            # league rows (prefs are a device-level choice, not per-league).
            conn.execute(
                """
                UPDATE push_subscriptions SET prefs = (
                    SELECT prefs FROM push_subscriptions p2
                    WHERE p2.endpoint = %s AND p2.prefs IS NOT NULL LIMIT 1
                ) WHERE endpoint = %s AND prefs IS NULL
                """,
                (endpoint, endpoint),
            )
            conn.commit()
    except Exception as exc:
        logger.warning("[push] subscribe error: %s", exc)
        return jsonify({"error": "Could not save subscription"}), 500
    # Product analytics: a device subscribed to push notifications.
    from dashboard_services import analytics as _analytics
    _analytics.track_event(
        _analytics.EVENT_PUSH_SUBSCRIBED,
        account_id=_analytics.account_id_from_session(),
        session_id=_analytics.ensure_anon_session_id(),
        path="/api/push/subscribe",
        props={"platform": platform, "leagues": len([l for l in leagues if l])},
    )
    return jsonify({"ok": True})


@push_bp.route("/api/push/unsubscribe", methods=["POST"])
@limiter.limit("30 per minute")
def api_push_unsubscribe():
    data     = request.get_json(force=True) or {}
    endpoint = data.get("endpoint", "").strip()
    # When a league_id is supplied, only that league is toggled off for this
    # device; otherwise the whole device is unsubscribed (all leagues).
    league_id = (data.get("league_id") or "").strip()
    if not endpoint:
        return jsonify({"error": "Missing endpoint"}), 400
    _init_push_table()
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            if league_id:
                conn.execute(
                    "DELETE FROM push_subscriptions WHERE endpoint = %s AND league_id = %s",
                    (endpoint, league_id),
                )
                # Remember the opt-out so the auto-enroll backfill doesn't
                # re-subscribe this league on the next page load.
                conn.execute(
                    """INSERT INTO push_league_optouts (endpoint, league_id)
                       VALUES (%s, %s)
                       ON CONFLICT (endpoint, league_id) DO NOTHING""",
                    (endpoint, league_id),
                )
            else:
                conn.execute(
                    "DELETE FROM push_subscriptions WHERE endpoint = %s", (endpoint,)
                )
            conn.commit()
    except Exception as exc:
        logger.warning("[push] unsubscribe error: %s", exc)
    return jsonify({"ok": True})


@push_bp.route("/api/push/leagues")
@limiter.limit("60 per minute")
def api_push_leagues():
    """Return the league_ids this device (endpoint) is currently subscribed to,
    so the notification settings modal can show per-league toggle state."""
    endpoint = request.args.get("endpoint", "").strip()
    if not endpoint:
        return jsonify({"league_ids": []})
    _init_push_table()
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT league_id FROM push_subscriptions "
                "WHERE endpoint = %s AND COALESCE(league_id, '') <> ''",
                (endpoint,),
            ).fetchall()
        return jsonify({"league_ids": [r["league_id"] for r in rows]})
    except Exception as exc:
        logger.warning("[push] leagues get error: %s", exc)
        return jsonify({"league_ids": []})


@push_bp.route("/api/push/preferences", methods=["GET", "PUT"])
@limiter.limit("60 per minute")
def api_push_preferences():
    import json as _json
    _init_push_table()
    if request.method == "GET":
        endpoint = request.args.get("endpoint", "").strip()
        if not endpoint:
            return jsonify({"error": "Missing endpoint"}), 400
        try:
            from dashboard_services.db import get_conn
            with get_conn() as conn:
                row = conn.execute(
                    "SELECT prefs FROM push_subscriptions WHERE endpoint = %s", (endpoint,)
                ).fetchone()
            prefs_raw = (row["prefs"] if row else None) or "{}"
            return jsonify({"prefs": _json.loads(prefs_raw)})
        except Exception as exc:
            logger.warning("[push] preferences get error: %s", exc)
            return jsonify({"prefs": {}})
    else:  # PUT
        data = request.get_json(force=True) or {}
        endpoint = data.get("endpoint", "").strip()
        prefs = data.get("prefs") or {}
        if not endpoint:
            return jsonify({"error": "Missing endpoint"}), 400
        try:
            from dashboard_services.db import get_conn
            with get_conn() as conn:
                conn.execute(
                    "UPDATE push_subscriptions SET prefs = %s WHERE endpoint = %s",
                    (_json.dumps(prefs), endpoint),
                )
                # Prefs are a per-ACCOUNT choice now (type toggles, digest,
                # quiet hours and per-league mutes alike): mirror this
                # device's full prefs onto the account's other devices so
                # every device in the account notifies the same way.
                if isinstance(prefs, dict):
                    rows = conn.execute(
                        "SELECT endpoint, prefs, account_key FROM push_subscriptions "
                        "WHERE endpoint = %s",
                        (endpoint,),
                    ).fetchall()
                    acct = next(
                        (r["account_key"] for r in rows if r.get("account_key")),
                        None,
                    )
                    if acct:
                        conn.execute(
                            "UPDATE push_subscriptions SET prefs = %s "
                            "WHERE account_key = %s AND endpoint <> %s",
                            (_json.dumps(prefs), acct, endpoint),
                        )
                conn.commit()
        except Exception as exc:
            logger.warning("[push] preferences put error: %s", exc)
            return jsonify({"error": str(exc)}), 500
        return jsonify({"ok": True})


@push_bp.route("/api/push/catalog")
@limiter.limit("60 per minute")
def api_push_catalog():
    """The canonical notification-type catalog, grouped two ways.

    "buckets" is the legacy topic grouping the subscribe-time picker used;
    "groups" is the delivery grouping (Sent right away / Morning digest /
    Also available) the notification settings screen and the picker both
    render now. Either way the client renders from this, so the groups can
    never drift out of sync with the server's notif_type keys.
    """
    from utils.push_notifications import PUSH_DELIVERY_GROUPS, PUSH_TYPE_BUCKETS
    return jsonify({"buckets": PUSH_TYPE_BUCKETS, "groups": PUSH_DELIVERY_GROUPS})


# ── In-app notification inbox (the bell panel) ───────────────────────────────
# The bell reads the per-account history the senders record in
# user_notifications. Guests have no account and no history: the list route
# answers empty so the panel logic stays uniform, and the write routes 401.

def _inbox_account_key():
    return str(session.get("account_id") or "").strip()


@push_bp.route("/api/notifications")
@limiter.limit("60 per minute")
def api_notifications_list():
    # Polled by the notification bell: content-hash ETag so an unchanged
    # inbox revalidates as a 304 instead of re-sending the items list.
    from utils.etag_response import etag_json_response

    acct = _inbox_account_key()
    if not acct:
        return etag_json_response({"items": [], "unread": 0}, prefix="notif")
    from utils.push_notifications import list_user_notifications
    items, unread = list_user_notifications(acct)
    return etag_json_response({"items": items, "unread": unread}, prefix="notif")


@push_bp.route("/api/notifications/read", methods=["POST"])
@limiter.limit("60 per minute")
def api_notifications_read():
    acct = _inbox_account_key()
    if not acct:
        return jsonify({"error": "Not signed in"}), 401
    data = request.get_json(force=True, silent=True) or {}
    from utils.push_notifications import mark_user_notification_read
    ok = mark_user_notification_read(acct, data.get("id"))
    return jsonify({"ok": bool(ok)})


@push_bp.route("/api/notifications/read-all", methods=["POST"])
@limiter.limit("60 per minute")
def api_notifications_read_all():
    acct = _inbox_account_key()
    if not acct:
        return jsonify({"error": "Not signed in"}), 401
    from utils.push_notifications import mark_all_user_notifications_read
    ok = mark_all_user_notifications_read(acct)
    return jsonify({"ok": bool(ok)})


@push_bp.route("/api/push/broadcast", methods=["POST"])
@limiter.limit("10 per minute")
def api_push_broadcast():
    """Send a push to all subscribers. Requires X-Admin-Secret header."""
    secret = request.headers.get("X-Admin-Secret", "") or ""
    admin_secret = os.environ.get("ADMIN_SECRET", "") or ""
    if not admin_secret or not secret or not hmac.compare_digest(secret, admin_secret):
        return jsonify({"error": "Forbidden"}), 403
    data  = request.get_json(force=True) or {}
    title = data.get("title", "BR Fantasy Update")
    body  = data.get("body",  "Your weekly dynasty risers and fallers are ready!")
    url   = data.get("url",   "/top-movers")
    tag   = data.get("tag",   "weekly-update")
    # Sending is a per-device network round-trip, so a real audience takes tens of
    # seconds -- longer than an HTTP client (or the gunicorn worker) will wait,
    # which surfaces as a timeout and can kill the worker mid-blast. Fail fast on
    # a misconfigured server, then run the send loop on a background thread and
    # acknowledge immediately; the loop keeps going after the response returns.
    if not _get_vapid_keys():
        return jsonify({"error": "Push not configured"}), 503
    logger.info("[push] broadcast queued: title=%r tag=%r url=%r", title, tag, url)
    threading.Thread(
        target=_push_broadcast,
        kwargs={"title": title, "body": body, "url": url, "tag": tag},
        daemon=True,
    ).start()
    return jsonify({"ok": True, "queued": True}), 202


def _notifications_cron_authorized(data: dict) -> bool:
    """Accept either the admin header or the same CRON_SECRET the daily job uses."""
    admin_secret = os.environ.get("ADMIN_SECRET", "") or ""
    cron_secret = os.environ.get("CRON_SECRET", "") or ""
    header_admin = request.headers.get("X-Admin-Secret", "") or ""
    header_cron = request.headers.get("X-Cron-Secret", "") or ""
    body_secret = str(data.get("secret") or "")
    if admin_secret and hmac.compare_digest(header_admin, admin_secret):
        return True
    if cron_secret:
        if header_cron and hmac.compare_digest(header_cron, cron_secret):
            return True
        if body_secret and hmac.compare_digest(body_secret, cron_secret):
            return True
    return False


@push_bp.route("/api/cron/notifications", methods=["POST"])
@limiter.limit("60 per minute")
def api_cron_notifications():
    """Cron hook for push notifications and the weekly email digest.

    Pass type='hourly' (lineup lock / close games / drops),
    type='daily', type='scorezone' (server-side TD poll),
    type='injury' (starter injury flips, batched one per league, every 15 min on game days),
    type='weekly' (email digest), or type='recap' (Tuesday recap push).
    Auth is X-Admin-Secret or CRON_SECRET
    (header X-Cron-Secret or JSON ``secret``, same as /api/flush-value-cache).

    The work runs on a background daemon thread; this endpoint only
    authenticates, parses params, and dispatches, then returns 202. A
    non-blocking overlap guard skips the run when the previous one is still
    in progress, so per-minute cron hits can never pile up and exhaust the
    gunicorn request threads.
    """
    data = request.get_json(silent=True) or {}
    if not _notifications_cron_authorized(data):
        return jsonify({"error": "Forbidden"}), 403
    kind = str(data.get("type") or request.args.get("type") or "hourly").strip().lower()
    # Weekly email digest params. Parsed here (request thread) because the
    # background worker must not touch the Flask request context.
    raw_aid = data.get("account_id") if data.get("account_id") not in (None, "") else request.args.get("account_id")
    account_id = None
    try:
        if raw_aid not in (None, ""):
            account_id = int(raw_aid)
    except (TypeError, ValueError):
        account_id = None
    email = str(data.get("email") or request.args.get("email") or "").strip() or None
    force_raw = data.get("force") if "force" in data else request.args.get("force")
    force = str(force_raw or "").strip().lower() in ("1", "true", "yes", "on")
    if kind == "injury":
        # Injury flips run every 15 min on game days; they must never contend
        # with the per-minute scorezone poller for the shared overlap guard
        # (a slow flip run would delay TD alerts), so they get their own lock.
        if not _cron_injury_lock.acquire(blocking=False):
            logger.info("[cron/notifications] injury skipped, previous run still in progress")
            return jsonify({"ok": True, "skipped": "already_running"}), 202
        threading.Thread(target=_run_injury_notifications, daemon=True).start()
        return jsonify({"ok": True, "queued": True}), 202
    if not _cron_notifications_lock.acquire(blocking=False):
        logger.info("[cron/notifications] skipped, previous run still in progress")
        return jsonify({"ok": True, "skipped": "already_running"}), 202
    threading.Thread(
        target=_run_cron_notifications,
        kwargs={"kind": kind, "account_id": account_id,
                "email": email, "force": force},
        daemon=True,
    ).start()
    return jsonify({"ok": True, "queued": True}), 202


# Overlap guard for /api/cron/notifications. Created unlocked at module import;
# under gunicorn --preload the unlocked state forks cleanly into each worker,
# so every worker guards its own runs. Never create threads at import time.
_cron_notifications_lock = threading.Lock()

# Separate guard for the injury-flip kind (see above): it must never block or
# be blocked by the per-minute scorezone poller on the shared guard.
_cron_injury_lock = threading.Lock()


def _run_injury_notifications():
    """Background worker for the injury-flip cron kind. Never raises.

    Runs notify_injury_flip(), then releases the injury overlap guard.
    All exceptions are caught and logged.
    """
    try:
        from utils.push_notifications import notify_injury_flip
        sent = notify_injury_flip() or 0
        logger.info("[cron/notifications] injury-flip: sent=%d", sent)
    except Exception as exc:
        logger.warning("[cron/notifications] injury-flip failed: %s", exc)
    finally:
        _cron_injury_lock.release()


def _run_cron_notifications(kind, account_id=None, email=None, force=False):
    """Background worker for /api/cron/notifications. Never raises.

    Runs the notification job for ``kind``, then releases the overlap guard.
    All exceptions are caught and logged; a background failure must never
    affect the web worker that dispatched it.
    """
    try:
        from utils.push_notifications import (
            run_hourly, run_all_daily, run_scorezone_td_poll,
        )
        if kind == "daily":
            run_all_daily()
        elif kind == "scorezone":
            res = run_scorezone_td_poll() or {}
            logger.info("[cron/notifications] scorezone: sent=%s (games=%s, leagues=%s)",
                        res.get("sent", 0), res.get("games", 0), res.get("leagues", 0))
        elif kind == "weekly":
            # Weekly email digest. Safe to call more often -- it de-dupes per
            # account per ISO week.
            from utils.weekly_email import send_weekly_digests
            res = send_weekly_digests(account_id=account_id, email=email, force=force) or {}
            logger.info("[cron/notifications] weekly digest: sent=%s (eligible=%s, failed=%s)",
                        res.get("sent", 0), res.get("eligible", 0), res.get("failed", 0))
        elif kind == "recap":
            # Tuesday recap pushes, staggered: notify_week_results targets
            # 9am ET and notify_recap_ready 11am ET. Both self-gate to
            # Tuesdays and to their own target ET hour before claiming
            # (per account+week / per league+week in app_state), so the
            # cron's extra Tuesday runs are no-ops for whichever push is
            # not due or already sent.
            from utils.push_notifications import (
                notify_recap_ready, notify_week_results,
            )
            sent = (notify_week_results() or 0) + (notify_recap_ready() or 0)
            logger.info("[cron/notifications] recap push: sent=%s", sent)
        else:
            run_hourly()
    except Exception as exc:
        logger.warning("[cron/notifications] failed: %s", exc)
    finally:
        _cron_notifications_lock.release()


# Broadcast links are authored as app-relative paths that may be league-scoped
# (/waivers, /dashboard, /teams, ...). The in-app changelog dropdown prepends
# the viewer's /<platform>/<season>/<league_id> prefix; a push notification
# must resolve the same prefix per recipient or the tap 404s. Paths in this
# set are global-only and must never be prefixed.
_BROADCAST_GLOBAL_PATHS = frozenset({"/portfolio", "/top-movers"})


def _broadcast_season():
    """Current NFL season for league-scoped broadcast URLs. Never raises."""
    try:
        from dashboard_services.api import get_nfl_state
        season = int((get_nfl_state() or {}).get("season") or 0)
        if season > 0:
            return season
    except Exception:
        pass
    import datetime as _dt
    return _dt.datetime.now().year


def _is_broadcast_global_path(url):
    """True when a broadcast URL is global-only and must never be league-prefixed."""
    path = url.split("?", 1)[0].split("#", 1)[0].rstrip("/") or "/"
    return path == "/" or any(
        path == g or path.startswith(g + "/") for g in _BROADCAST_GLOBAL_PATHS
    )


def _resolve_broadcast_url(url, platform, season, league_id):
    """Resolve a broadcast URL against one recipient's league context.

    League-scoped pages 404 without the /<platform>/<season>/<league_id>
    prefix, so it is applied per recipient from their newest subscription row.
    Global-only pages ("/", /portfolio, /top-movers) are left alone. When the
    recipient has no league context, fall back to "/" rather than sending a
    URL that is guaranteed to 404.
    """
    if not isinstance(url, str) or not url.startswith("/"):
        return url or "/"
    if _is_broadcast_global_path(url):
        return url
    if league_id and season:
        return "/%s/%s/%s%s" % (platform or "sleeper", season, league_id, url)
    return "/"


def _broadcast_person_keys(row):
    """Identity keys under which a subscription row's PERSON can be known.

    owner_id on a push row is a PER-PLATFORM id (Sleeper user id, ESPN
    SWID, Yahoo guid, ...), not the site account: one person holds a
    different spelling per platform, and bulk subscribe has also stored
    small numeric team ids under it for some platforms. The site
    account_key is the only cross-platform identity a row carries.
    A short all-digit owner_id is a team-id spelling (unique only
    inside one league), so it is never used as a person key: keying on
    it would collapse different managers who share a team number.
    """
    keys = []
    acct = str(row.get("account_key") or "").strip()
    if acct:
        keys.append(("acct", acct))
    owner = str(row.get("owner_id") or "").strip()
    if owner and not (owner.isdigit() and len(owner) <= 6):
        platform = str(row.get("platform") or "").strip().lower()
        keys.append(("owner", platform, owner.strip("{}").lower()))
    return keys


def _dedupe_broadcast_rows(rows):
    """Collapse subscription rows to ONE send per person per broadcast.

    Rows must arrive newest first (id DESC). A row is kept only when
    neither its endpoint nor any of its person keys has been seen;
    keys from skipped rows are still recorded, so a person's other
    rows are recognised transitively (device B is theirs because an
    earlier skipped row linked it to a seen identity).

    This replaces the old SQL DISTINCT ON (owner_id): owner_id is a
    per-platform spelling, so the same phone endpoint stored once per
    league under several owner spellings survived that dedupe once
    per spelling and got one copy of every broadcast per spelling
    (five identical changelog pushes on 2026-10-25, both before and
    after the startup-claim fix in #2803, which only stopped
    worker-vs-worker resends, not duplicates inside one broadcast).
    """
    seen_endpoints = set()
    seen_keys = set()
    kept = []
    for row in rows:
        ep = str(row.get("endpoint") or "")
        keys = _broadcast_person_keys(row)
        if ep in seen_endpoints or any(k in seen_keys for k in keys):
            seen_endpoints.add(ep)
            seen_keys.update(keys)
            continue
        kept.append(row)
        seen_endpoints.add(ep)
        seen_keys.update(keys)
    return kept


def _push_broadcast(title: str, body: str, url: str = "/", tag: str = "update"):
    """Send a push to every subscribed device. Returns a (body_dict, status)
    tuple - deliberately NOT a Flask response, so it is safe to call outside a
    request/app context (e.g. the changelog startup notifier). The HTTP endpoint
    wraps the dict in jsonify."""
    import json as _json
    keys = _get_vapid_keys()
    if not keys:
        return {"error": "Push not configured"}, 503
    _init_push_table()
    try:
        from pywebpush import webpush, WebPushException
        from dashboard_services.db import get_conn
        with get_conn() as _pconn:
            # One send per person, not per subscription row. A user accumulates
            # several endpoints on the same phone (Safari vs installed PWA,
            # re-granting notifications, etc.) plus a row per league, and the
            # same endpoint is re-stored under a different per-platform
            # owner_id spelling for each of them. Fetch newest first and
            # collapse in Python (see _dedupe_broadcast_rows): the newest
            # surviving row wins, and its league context is what
            # league-scoped broadcast URLs resolve against.
            rows = _dedupe_broadcast_rows(_pconn.execute(
                "SELECT endpoint, p256dh, auth, league_id, platform, "
                "owner_id, account_key, prefs FROM push_subscriptions "
                "ORDER BY id DESC"
            ).fetchall())
    except Exception as exc:
        logger.warning("[push] broadcast query failed: %s", exc)
        return {"error": "DB error"}, 500

    # Site-update broadcasts honor the changelog prefs key like every typed
    # alert honors its own: a user who turned "Site updates" off in
    # notification settings gets neither the push nor an inbox entry.
    from utils.push_notifications import CHANGELOG_NOTIF_TYPE, _prefs_dict
    rows = [r for r in rows
            if _prefs_dict(r.get("prefs")).get(CHANGELOG_NOTIF_TYPE, True)
            is not False]

    season = None  # resolved lazily per recipient; global URLs never need it
    try:
        from utils.push_notifications import _make_vapid
        vapid_obj = _make_vapid(keys["private"])
    except Exception as exc:
        logger.warning("[push] Could not build Vapid object: %s", exc)
        return {"error": "VAPID key error"}, 500
    sent = failed = 0
    stale         = []
    recorded_accounts = set()

    for row in rows:
        ep, p256dh, auth = row["endpoint"], row["p256dh"], row["auth"]
        league_id = (row.get("league_id") or "").strip()
        platform = (row.get("platform") or "").strip()
        # Resolve league-scoped broadcast URLs against this recipient's league
        # context ("/waivers" -> "/sleeper/2026/<league>/waivers"); global URLs
        # pass through untouched. The season lookup is lazy so broadcasts with
        # global URLs never pay for it (and a Sleeper hiccup can't break them).
        if (league_id and isinstance(url, str) and url.startswith("/")
                and not _is_broadcast_global_path(url)):
            if season is None:
                season = _broadcast_season()
        target_url = _resolve_broadcast_url(url, platform, season, league_id)
        payload = _json.dumps({"title": title, "body": body, "url": target_url, "tag": tag})
        try:
            webpush(
                subscription_info={"endpoint": ep, "keys": {"p256dh": p256dh, "auth": auth}},
                data=payload,
                vapid_private_key=vapid_obj,
                vapid_claims={"sub": "mailto:admin@brfantasy.com"},
            )
            sent += 1
            # Fold the broadcast into the recipient's bell inbox as a
            # changelog item, once per account.
            acct = str(row.get("account_key") or "").strip()
            if acct and acct not in recorded_accounts:
                recorded_accounts.add(acct)
                from utils.push_notifications import record_user_notification
                record_user_notification(
                    acct, CHANGELOG_NOTIF_TYPE, title, body, target_url)
        except WebPushException as exc:
            # A 404/410 means the subscription is permanently dead and must be
            # pruned so we stop retrying it forever. Note: requests.Response is
            # falsy for non-2xx (its __bool__ returns .ok), so `if exc.response`
            # skips real 410s - check `is not None` and fall back to parsing the
            # status out of the message.
            resp = getattr(exc, "response", None)
            status = resp.status_code if resp is not None else None
            if status is None:
                import re as _re
                m = _re.search(r"\b([45]\d\d)\b", str(exc))
                status = int(m.group(1)) if m else 0
            if status in (404, 410):
                stale.append(ep)
            else:
                logger.warning("[push] send failed %s: %s", ep[:50], exc)
            failed += 1
        except Exception as exc:
            logger.warning("[push] unexpected: %s", exc)
            failed += 1

    if stale:
        try:
            from dashboard_services.db import get_conn
            with get_conn() as conn:
                conn.execute(
                    "DELETE FROM push_subscriptions WHERE endpoint = ANY(%s)", (stale,)
                )
                conn.commit()
            logger.info("[push] pruned %d dead subscription(s)", len(stale))
        except Exception:
            logger.debug("suppressed exception", exc_info=True)

    # Log the outcome so a background (fire-and-forget) broadcast still leaves a
    # visible record in the app logs -- the HTTP caller only gets a 202 and never
    # sees these totals.
    logger.info("[push] broadcast complete: sent=%d failed=%d pruned=%d", sent, failed, len(stale))
    return {"ok": True, "sent": sent, "failed": failed}, 200


