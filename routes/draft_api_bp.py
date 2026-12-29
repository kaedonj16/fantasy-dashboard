"""
Live-draft API endpoints: detect a league's drafts and poll live state.

Sleeper remains the original live board. ESPN uses the DraftSyncProvider
companion (observe picks only; never submit). Routes:

    /api/draft/detect   (api_draft_detect)
    /api/draft/live     (api_draft_live)

Extracted from app.py to reduce monolith size. The two draft-type/order helpers
live in app.py and are reached via the lazy shims below, so importing this
blueprint at start-up stays free of a circular import -- they're resolved only
when a request is served. Everything else comes from dashboard_services.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Optional, Tuple

from flask import Blueprint, jsonify, request, session

from dashboard_services.api import build_league_history_map
from dashboard_services.platform_api import (
    get_drafts, get_rosters, get_traded_picks, get_users,
)

logger = logging.getLogger(__name__)

draft_api_bp = Blueprint("draft_api", __name__)


# ── Draft detect default-path cache ──────────────────────────────────────────
# The history cache below covers history=1 only. The DEFAULT detect path
# (dashboard countdown card) had no cache at all: every tick re-hit the
# provider for the same league/season. The default response is assembled
# purely from provider draft lists (no viewer data), so cache it briefly
# per worker -- 45s is short enough that a draft's status/start_time can
# never go meaningfully stale for a countdown, long enough to absorb the
# tick rate. Keyed on platform + league + season.
_DETECT_DEFAULT_TTL = 45.0
_detect_default_cache: dict = {}


def _detect_default_get(key):
    entry = _detect_default_cache.get(key)
    if not entry:
        return None
    stored_at, payload = entry
    if time.monotonic() - stored_at >= _DETECT_DEFAULT_TTL:
        _detect_default_cache.pop(key, None)
        return None
    return payload


def _detect_default_put(key, payload):
    if len(_detect_default_cache) > 64:
        _detect_default_cache.clear()
    _detect_default_cache[key] = (time.monotonic(), payload)


# ── Draft History detect cache ───────────────────────────────────────────────
# history=1 walks a league's whole previous_league_id chain (one provider
# call per season). The assembled response used to be rebuilt from scratch on
# every Draft History page load; cache it briefly in-process instead. Drafts
# in history are completed/past, so a 10-minute TTL cannot go meaningfully
# stale. Keyed on platform + league + season + history flag (only history
# responses are stored).
_DETECT_HISTORY_TTL = 600.0
_detect_history_cache: dict = {}


def _detect_history_get(key):
    entry = _detect_history_cache.get(key)
    if not entry:
        return None
    stored_at, payload = entry
    if time.monotonic() - stored_at >= _DETECT_HISTORY_TTL:
        _detect_history_cache.pop(key, None)
        return None
    return payload


def _detect_history_put(key, payload):
    if len(_detect_history_cache) > 64:
        _detect_history_cache.clear()
    _detect_history_cache[key] = (time.monotonic(), payload)


# ── Lazy shims to app.py internals (resolved at request time) ─────────────────

def _live_draft_type(*args, **kwargs):
    from app import _live_draft_type as _fn
    return _fn(*args, **kwargs)


def _order_from_sleeper(*args, **kwargs):
    from app import _order_from_sleeper as _fn
    return _fn(*args, **kwargs)


def _viewer_ids():
    try:
        return (
            str(session.get("viewer_user_id") or "") or None,
            str(session.get("viewer_roster_id") or "") or None,
        )
    except RuntimeError:
        return None, None


def _espn_detect_sync(league_id: str, season: int):
    from dashboard_services.draft_sync import (
        DraftSyncAuthError,
        DraftSyncError,
        get_draft_sync_provider,
        snapshot_to_detect_record,
    )
    try:
        viewer_uid, viewer_rid = _viewer_ids()
        snapshot = get_draft_sync_provider("espn").get_snapshot(
            league_id, season,
            viewer_user_id=viewer_uid, viewer_roster_id=viewer_rid,
        )
    except DraftSyncAuthError:
        return jsonify({"drafts": [], "error": "auth_denied", "retry": False})
    except DraftSyncError as exc:
        logger.warning("[draft-detect] espn sync error_type=%s code=%s", type(exc).__name__, exc.code)
        return jsonify({"drafts": [], "error": exc.code, "retry": bool(exc.retry)})
    except Exception:
        logger.warning("[draft-detect] espn sync error_type=Exception")
        return jsonify({"drafts": [], "error": "fetch_failed"})
    return jsonify({"drafts": [snapshot_to_detect_record(snapshot)], "source": "espn"})


def _espn_live(draft_id: str, league_id: str, season: int):
    from dashboard_services.draft_sync import (
        DraftSyncAuthError,
        DraftSyncError,
        get_draft_sync_provider,
        parse_espn_draft_id,
        snapshot_to_live_payload,
    )
    from dashboard_services.espn_draft_relay import get_relay_snapshot, merge_live_with_relay

    parsed = parse_espn_draft_id(draft_id) if draft_id else None
    if parsed:
        league_id, season = parsed[0], parsed[1]
    if not league_id:
        return jsonify({"error": "league_required", "retry": False}), 400
    if not season:
        season = datetime.now().year
    try:
        viewer_uid, viewer_rid = _viewer_ids()
        snapshot = get_draft_sync_provider("espn").get_snapshot(
            league_id, int(season),
            viewer_user_id=viewer_uid, viewer_roster_id=viewer_rid,
        )
    except DraftSyncAuthError:
        return jsonify({"error": "auth_denied", "retry": False}), 403
    except DraftSyncError as exc:
        logger.warning("[draft-live] espn error_type=%s code=%s", type(exc).__name__, exc.code)
        status = 404 if getattr(exc, "code", "") == "not_found" else 502
        return jsonify({"error": exc.code, "retry": bool(exc.retry)}), status
    except Exception:
        logger.warning("[draft-live] espn error_type=Exception")
        return jsonify({"error": "fetch_failed", "retry": True}), 502
    payload = snapshot_to_live_payload(snapshot)
    try:
        payload = merge_live_with_relay(payload, get_relay_snapshot(str(league_id), int(season)))
    except Exception:
        logger.info("[draft-live] relay merge skipped error_type=Exception")
    # Never echo provider secrets even if a future field is added upstream.
    for secret_key in ("espn_s2", "swid", "SWID", "cookie", "cookies"):
        payload.pop(secret_key, None)
    return jsonify(payload)


def _yahoo_detect_sync(league_id: str, season: int):
    from dashboard_services.draft_sync import (
        DraftSyncAuthError,
        DraftSyncError,
        get_draft_sync_provider,
        snapshot_to_detect_record,
    )
    try:
        viewer_uid, viewer_rid = _viewer_ids()
        snapshot = get_draft_sync_provider("yahoo").get_snapshot(
            league_id, season,
            viewer_user_id=viewer_uid, viewer_roster_id=viewer_rid,
        )
    except DraftSyncAuthError:
        return jsonify({"drafts": [], "error": "auth_denied", "retry": False})
    except DraftSyncError as exc:
        logger.warning("[draft-detect] yahoo sync error_type=%s code=%s", type(exc).__name__, exc.code)
        return jsonify({"drafts": [], "error": exc.code, "retry": bool(exc.retry)})
    except Exception:
        logger.warning("[draft-detect] yahoo sync error_type=Exception")
        return jsonify({"drafts": [], "error": "fetch_failed"})
    return jsonify({"drafts": [snapshot_to_detect_record(snapshot)], "source": "yahoo"})


def _yahoo_live(draft_id: str, league_id: str, season: int):
    from dashboard_services.draft_sync import (
        DraftSyncAuthError,
        DraftSyncError,
        get_draft_sync_provider,
        parse_yahoo_draft_id,
        snapshot_to_live_payload,
    )
    from dashboard_services.yahoo_draft_relay import get_relay_snapshot, merge_live_with_relay

    parsed = parse_yahoo_draft_id(draft_id) if draft_id else None
    if parsed:
        league_id, season = parsed[0], parsed[1]
    if not league_id:
        return jsonify({"error": "league_required", "retry": False}), 400
    if not season:
        season = datetime.now().year
    try:
        viewer_uid, viewer_rid = _viewer_ids()
        snapshot = get_draft_sync_provider("yahoo").get_snapshot(
            league_id, int(season),
            viewer_user_id=viewer_uid, viewer_roster_id=viewer_rid,
        )
    except DraftSyncAuthError:
        return jsonify({"error": "auth_denied", "retry": False}), 403
    except DraftSyncError as exc:
        logger.warning("[draft-live] yahoo error_type=%s code=%s", type(exc).__name__, exc.code)
        status = 404 if getattr(exc, "code", "") == "not_found" else 502
        return jsonify({"error": exc.code, "retry": bool(exc.retry)}), status
    except Exception:
        logger.warning("[draft-live] yahoo error_type=Exception")
        return jsonify({"error": "fetch_failed", "retry": True}), 502
    payload = snapshot_to_live_payload(snapshot)
    try:
        payload = merge_live_with_relay(payload, get_relay_snapshot(str(league_id), int(season)))
    except Exception:
        logger.info("[draft-live] yahoo relay merge skipped error_type=Exception")
    for secret_key in ("access_token", "refresh_token", "cookie", "cookies", "token"):
        payload.pop(secret_key, None)
    return jsonify(payload)


def _espn_relay_normalize(body: dict):
    """Map extension-observed ESPN draft picks onto the live board pick shape."""
    from dashboard_services.draft_sync import normalize_espn_relay_payload
    from dashboard_services.providers import espn_api
    from dashboard_services.providers.espn_draft import _dst_from_espn_id, _player_lookup

    try:
        canon = espn_api._espn_to_canon_cached()
    except Exception:
        canon = {}
    return normalize_espn_relay_payload(
        body,
        espn_to_canon=canon,
        player_lookup=_player_lookup,
        dst_mapper=_dst_from_espn_id,
    )


def _yahoo_relay_normalize(body: dict):
    """Map extension-observed Yahoo draft picks onto the live board pick shape."""
    from dashboard_services.draft_sync import normalize_yahoo_relay_payload
    from dashboard_services.providers.yahoo_draft import _player_lookup
    from dashboard_services.providers import yahoo_api

    try:
        canon = yahoo_api._yahoo_id_to_canonical()
    except Exception:
        canon = {}
    return normalize_yahoo_relay_payload(
        body,
        yahoo_to_canon=canon,
        player_lookup=_player_lookup,
    )


def _relay_auth_ok(league_id: str, season: int) -> Tuple[bool, Optional[str]]:
    """Draft Room / extension session (same-origin). No mobile bearer tokens."""
    try:
        if session.get("account_id") or session.get("viewer_user_id") or session.get("viewer_roster_id"):
            return True, None
        # Same-origin Draft Room (guest boards) -- browser sends Sec-Fetch-Site.
        if (request.headers.get("Sec-Fetch-Site") or "").lower() == "same-origin":
            return True, None
    except RuntimeError:
        pass
    return False, "auth_required"



@draft_api_bp.route("/api/draft/detect")
def api_draft_detect():
    """List drafts for a league so the user can connect a live draft (Sleeper)."""
    platform = (request.args.get("platform") or "sleeper").strip().lower()
    league_id = (request.args.get("league_id") or "").strip()
    season = int(request.args.get("season") or datetime.now().year)
    if not league_id:
        return jsonify({"drafts": [], "error": "league_required"})
    # ESPN: the dashboard countdown card only needs start_time + status and must
    # not hit mDraftDetail on every tick. Draft Room / cheat-sheet live connect
    # pass sync=1; Draft History passes history=1 for the same enriched snapshot.
    if platform == "espn":
        want_sync = (request.args.get("sync") or "").strip().lower() in ("1", "true", "yes")
        want_history = (request.args.get("history") or "").strip().lower() in ("1", "true", "yes")
        if want_sync or want_history:
            return _espn_detect_sync(league_id, season)
        _key = ("espn", league_id, season)
        _cached = _detect_default_get(_key)
        if _cached is not None:
            return jsonify({"drafts": _cached})
        _fetch_ok = True
        try:
            _drafts = get_drafts("espn", league_id, season) or []
        except Exception as exc:
            logger.warning("[draft-detect] espn error_type=%s", type(exc).__name__)
            _drafts = []
            _fetch_ok = False
        _out = [{
            "draft_id": d.get("draft_id"),
            "status": d.get("status"),
            "type": d.get("type"),
            "season": d.get("season"),
            "start_time": d.get("start_time"),
        } for d in _drafts]
        if _fetch_ok:
            _detect_default_put(_key, list(_out))
        return jsonify({"drafts": _out})
    if platform == "yahoo":
        want_sync = (request.args.get("sync") or "").strip().lower() in ("1", "true", "yes")
        want_history = (request.args.get("history") or "").strip().lower() in ("1", "true", "yes")
        if want_sync or want_history:
            return _yahoo_detect_sync(league_id, season)
        _key = ("yahoo", league_id, season)
        _cached = _detect_default_get(_key)
        if _cached is not None:
            return jsonify({"drafts": _cached})
        _fetch_ok = True
        try:
            _drafts = get_drafts("yahoo", league_id, season) or []
        except Exception as exc:
            logger.warning("[draft-detect] yahoo error_type=%s", type(exc).__name__)
            _drafts = []
            _fetch_ok = False
        _out = [{
            "draft_id": d.get("draft_id"),
            "status": d.get("status"),
            "type": d.get("type"),
            "season": d.get("season"),
            "start_time": d.get("start_time"),
            "teams": d.get("teams"),
        } for d in _drafts]
        if _fetch_ok:
            _detect_default_put(_key, list(_out))
        return jsonify({"drafts": _out})
    if platform == "fleaflicker":
        _key = ("fleaflicker", league_id, season)
        _cached = _detect_default_get(_key)
        if _cached is not None:
            return jsonify({"drafts": _cached})
        _fetch_ok = True
        try:
            _drafts = get_drafts("fleaflicker", league_id, season) or []
        except Exception as exc:
            logger.warning("[draft-detect] fleaflicker error_type=%s", type(exc).__name__)
            _drafts = []
            _fetch_ok = False
        _out = [{
            "draft_id": d.get("draft_id"),
            "status": d.get("status"),
            "type": d.get("type"),
            "season": d.get("season"),
            "start_time": d.get("start_time"),
        } for d in _drafts]
        if _fetch_ok:
            _detect_default_put(_key, list(_out))
        return jsonify({"drafts": _out})
    if platform != "sleeper":
        return jsonify({"drafts": [], "unsupported": True})
    # The draft-history page wants every season's draft; the dashboard countdown
    # card only needs this league's, so it stays a single call unless history=1.
    want_history = (request.args.get("history") or "").strip() in ("1", "true", "yes")
    cache_key = (platform, league_id, season, bool(want_history))
    cached = (_detect_history_get(cache_key) if want_history
              else _detect_default_get(cache_key))
    if cached is not None:
        return jsonify({"drafts": cached})
    out = []
    seen_ids: set = set()
    _detect_failed = False
    try:
        # A Sleeper league chains across seasons via previous_league_id, so walk
        # the whole history and collect every season's drafts. Newest league
        # first so the current season leads.
        hist = {}
        if want_history:
            try:
                hist = build_league_history_map(platform, league_id, season) or {}
            except Exception:
                hist = {}
        league_ids = list(dict.fromkeys(
            [league_id] + [lid for _yr, lid in sorted(hist.items(), reverse=True)]))

        def _drafts_for(lid):
            try:
                return get_drafts(platform, lid, season) or []
            except Exception:
                return []

        # Fetch every season's draft list in parallel (the old sequential walk
        # stacked one provider round-trip per season on the page load).
        # Executor.map preserves league order, so the assembled response keeps
        # its newest-first ordering and draft_id dedupe exactly as before.
        if len(league_ids) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(league_ids))) as _ex:
                per_league = list(_ex.map(_drafts_for, league_ids))
        else:
            per_league = [_drafts_for(lid) for lid in league_ids]
        for lid, drafts in zip(league_ids, per_league):
            for d in drafts:
                did = str(d.get("draft_id") or "")
                if not did or did in seen_ids:
                    continue
                seen_ids.add(did)
                settings = d.get("settings") or {}
                rounds_val = int(settings.get("rounds") or 15)
                draft_type = _live_draft_type(
                    rounds_val, platform, d.get("league_id") or lid,
                    int(d.get("season") or season), cache_key=did,
                )
                out.append({
                    "draft_id": did,
                    "status": d.get("status"),
                    "type": d.get("type"),
                    "draft_type": draft_type,
                    "season": d.get("season"),
                    "start_time": d.get("start_time"),   # scheduled start (epoch ms) for the imminent-draft banner
                    "teams": settings.get("teams"),
                    "rounds": settings.get("rounds"),
                    "order": _order_from_sleeper(d),
                })
    except Exception as exc:
        logger.warning("[draft-detect] error: %s", exc)
        _detect_failed = True
    if want_history:
        _detect_history_put(cache_key, list(out))
    elif not _detect_failed:
        _detect_default_put(cache_key, list(out))
    return jsonify({"drafts": out})


@draft_api_bp.route("/api/draft/espn-relay", methods=["POST", "GET"])
def api_draft_espn_relay():
    """Normalize + store ESPN draft picks from the desktop browser extension.

    Observe-only: does not talk to ESPN and never submits picks. Auth is
    Draft Room session / same-origin only (no mobile bookmarklet tokens).
    """
    from dashboard_services.espn_draft_relay import (
        get_relay_snapshot,
        put_relay_snapshot,
    )

    if request.method == "GET":
        league_id = (request.args.get("league_id") or request.args.get("leagueId") or "").strip()
        try:
            season = int(request.args.get("season") or request.args.get("seasonId") or 0)
        except (TypeError, ValueError):
            season = 0
        if not league_id or not season:
            return jsonify({"error": "league_required"}), 400
        ok, err = _relay_auth_ok(league_id, season)
        if not ok:
            return jsonify({"error": err or "auth_required"}), 401
        entry = get_relay_snapshot(league_id, season)
        if not entry:
            return jsonify({"picks": [], "empty": True, "league_id": league_id, "season": season})
        payload = dict(entry.get("payload") or {})
        payload["relay_updated_at"] = entry.get("updated_at")
        payload["relay_source"] = entry.get("source")
        for secret_key in ("espn_s2", "swid", "SWID", "cookie", "cookies", "token"):
            payload.pop(secret_key, None)
        return jsonify(payload)

    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return jsonify({"error": "invalid_body"}), 400
    picks = body.get("picks")
    if not isinstance(picks, list):
        return jsonify({"error": "picks_required"}), 400
    if len(picks) > 500:
        return jsonify({"error": "too_many_picks"}), 400

    league_id = str(body.get("leagueId") or body.get("league_id") or "").strip()
    try:
        season = int(body.get("season") or body.get("seasonId") or 0)
    except (TypeError, ValueError):
        season = 0
    if not league_id or not season:
        return jsonify({"error": "league_required"}), 400

    ok, err = _relay_auth_ok(league_id, season)
    if not ok:
        return jsonify({"error": err or "auth_required"}), 401

    try:
        payload = _espn_relay_normalize(body)
    except Exception:
        logger.warning("[draft-espn-relay] normalize failed error_type=Exception")
        return jsonify({"error": "normalize_failed"}), 500

    payload["league_id"] = league_id
    payload["season"] = season
    source = str(body.get("source") or "extension")
    try:
        put_relay_snapshot(league_id, season, payload, source=source)
    except Exception:
        logger.info("[draft-espn-relay] store skipped error_type=Exception")

    for secret_key in ("espn_s2", "swid", "SWID", "cookie", "cookies", "token"):
        payload.pop(secret_key, None)
    return jsonify(payload)


@draft_api_bp.route("/api/draft/yahoo-relay", methods=["POST", "GET"])
def api_draft_yahoo_relay():
    """Normalize + store Yahoo draft picks from the desktop browser extension.

    Observe-only: does not talk to Yahoo and never submits picks. Auth is
    Draft Room session / same-origin only.
    """
    from dashboard_services.yahoo_draft_relay import (
        get_relay_snapshot,
        put_relay_snapshot,
    )

    if request.method == "GET":
        league_id = (request.args.get("league_id") or request.args.get("leagueId") or "").strip()
        try:
            season = int(request.args.get("season") or request.args.get("seasonId") or 0)
        except (TypeError, ValueError):
            season = 0
        if not league_id or not season:
            return jsonify({"error": "league_required"}), 400
        ok, err = _relay_auth_ok(league_id, season)
        if not ok:
            return jsonify({"error": err or "auth_required"}), 401
        entry = get_relay_snapshot(league_id, season)
        if not entry:
            return jsonify({"picks": [], "empty": True, "league_id": league_id, "season": season})
        payload = dict(entry.get("payload") or {})
        payload["relay_updated_at"] = entry.get("updated_at")
        payload["relay_source"] = entry.get("source")
        for secret_key in ("access_token", "refresh_token", "cookie", "cookies", "token"):
            payload.pop(secret_key, None)
        return jsonify(payload)

    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return jsonify({"error": "invalid_body"}), 400
    picks = body.get("picks")
    if not isinstance(picks, list):
        return jsonify({"error": "picks_required"}), 400
    if len(picks) > 500:
        return jsonify({"error": "too_many_picks"}), 400

    league_id = str(body.get("leagueId") or body.get("league_id") or "").strip()
    try:
        season = int(body.get("season") or body.get("seasonId") or 0)
    except (TypeError, ValueError):
        season = 0
    if not league_id or not season:
        return jsonify({"error": "league_required"}), 400

    ok, err = _relay_auth_ok(league_id, season)
    if not ok:
        return jsonify({"error": err or "auth_required"}), 401

    try:
        payload = _yahoo_relay_normalize(body)
    except Exception:
        logger.warning("[draft-yahoo-relay] normalize failed error_type=Exception")
        return jsonify({"error": "normalize_failed"}), 500

    payload["league_id"] = league_id
    payload["season"] = season
    source = str(body.get("source") or "extension")
    try:
        put_relay_snapshot(league_id, season, payload, source=source)
    except Exception:
        logger.info("[draft-yahoo-relay] store skipped error_type=Exception")

    for secret_key in ("access_token", "refresh_token", "cookie", "cookies", "token"):
        payload.pop(secret_key, None)
    return jsonify(payload)


@draft_api_bp.route("/api/draft/live")
def api_draft_live():
    """Current state + picks for a live draft (polled by the live board).

    Sleeper is keyed by ``draft_id``. ESPN / Yahoo are keyed by
    ``{platform}_{league_id}_{season}`` (or ``league_id`` + ``season``) and are
    observe-only.
    """
    platform = (request.args.get("platform") or "sleeper").strip().lower()
    draft_id = (request.args.get("draft_id") or "").strip()
    if platform == "espn":
        league_id = (request.args.get("league_id") or "").strip()
        try:
            season = int(request.args.get("season") or 0)
        except (TypeError, ValueError):
            season = 0
        return _espn_live(draft_id, league_id, season)
    if platform == "yahoo":
        league_id = (request.args.get("league_id") or "").strip()
        try:
            season = int(request.args.get("season") or 0)
        except (TypeError, ValueError):
            season = 0
        return _yahoo_live(draft_id, league_id, season)
    if not draft_id or platform != "sleeper":
        return jsonify({"error": "unsupported"}), 400
    try:
        from dashboard_services.api import (
            get_draft as _gd,
            get_draft_picks as _gdp,
            get_draft_picks_completed as _gdp_done,
        )
        draft = _gd(draft_id) or {}
        # A completed draft's picks never change: serve them from the
        # long-TTL cache instead of the 1s live-poll cache.
        if str(draft.get("status") or "") == "complete":
            picks_raw = _gdp_done(draft_id) or []
        else:
            picks_raw = _gdp(draft_id) or []
    except Exception as exc:
        logger.warning("[draft-live] error: %s", exc)
        return jsonify({"error": "fetch_failed"}), 502
    settings = draft.get("settings") or {}
    picks = []
    for p in picks_raw:
        pid = str(p.get("player_id") or "").strip()
        if not pid or pid in ("0", "None"):
            # Predraft slot placeholders are not selections; skip so the board
            # stays empty until a player is actually picked.
            continue
        meta = p.get("metadata") or {}
        nm = (str(meta.get("first_name") or "") + " " + str(meta.get("last_name") or "")).strip()
        picks.append({
            "pick_no": p.get("pick_no"),
            "round": p.get("round"),
            "draft_slot": p.get("draft_slot"),
            "picked_by": p.get("picked_by"),   # user_id of who made the pick (for ownership)
            "player_id": pid,
            "name": nm or (meta.get("player_name") or "Unknown"),
            "position": (meta.get("position") or "").upper(),
            "team": meta.get("team") or "",
            "picked_at": p.get("picked_at"),   # ms epoch when Sleeper recorded the pick
        })

    rounds_val = int(settings.get("rounds") or 15)
    # Rookie drafts are short (1-5 rounds); a long draft is a dynasty startup only
    # for true dynasty leagues. Redraft and keeper leagues run a full draft each
    # year, so they resolve to 'redraft' (redraft ADP + values), not dynasty.
    draft_type = _live_draft_type(
        rounds_val, platform, draft.get("league_id"),
        int(draft.get("season") or datetime.now().year), cache_key=draft_id,
    )
    pick_timer = int(settings.get("pick_timer") or 0)

    # Light poll: the board hits this every few seconds and only needs the things
    # that actually change - status + picks. Skip the 3 extra league API calls
    # (users, traded picks, rosters) that drive slot names / future-pick ownership;
    # those barely change and the board fetches them on connect + a periodic full
    # refresh. This keeps the hot poll path to ~2 upstream calls.
    roster_positions = settings.get("roster_positions") or []
    if request.args.get("light"):
        return jsonify({
            "status": draft.get("status"),
            "type": draft.get("type"),
            "draft_type": draft_type,
            "season": draft.get("season"),   # draft's season, so a historical view grades vs that year's ADP
            "pick_timer": pick_timer,
            "start_time": draft.get("start_time"),   # scheduled start (epoch ms), pre-draft countdown
            "teams": settings.get("teams"),
            "rounds": settings.get("rounds"),
            "order": _order_from_sleeper(draft),
            "draft_order": draft.get("draft_order") or {},
            "roster_positions": roster_positions,
            "picks": picks,
        })

    # Map draft slot -> team/owner display name (so the board shows real names).
    slot_names = {}
    draft_order = draft.get("draft_order") or {}     # {user_id: slot}
    traded_picks_out = []
    user_roster_map = {}  # user_id -> roster_id (for traded-pick ownership resolution)
    try:
        _lid = draft.get("league_id")
        _season = int(draft.get("season") or datetime.now().year)
        if _lid and draft_order:
            _users = get_users(platform, _lid, _season) or []
            _by_uid = {str(u.get("user_id")): u for u in _users}
            for _uid, _slot in draft_order.items():
                _u = _by_uid.get(str(_uid)) or {}
                _name = ((_u.get("metadata") or {}).get("team_name")
                         or _u.get("display_name") or ("Team " + str(_slot)))
                slot_names[str(_slot)] = _name
        if _lid:
            # Traded picks - filter to this draft's season so the frontend can
            # resolve future pick ownership correctly (trades change who owns what).
            _all_traded = get_traded_picks(platform, _lid, _season) or []
            _season_str = str(_season)
            traded_picks_out = [
                {"season": tp.get("season"), "round": tp.get("round"),
                 "roster_id": tp.get("roster_id"),   # original owner's roster_id
                 "owner_id": tp.get("owner_id")}      # current owner's roster_id
                for tp in _all_traded
                if str(tp.get("season") or "") == _season_str
            ]
            # Build user_id -> roster_id map so the frontend can identify the
            # viewer's roster_id and match it against traded_picks.owner_id.
            _rosters = get_rosters(platform, _lid, _season) or []
            for _r in _rosters:
                _uid = str(_r.get("owner_id") or "")
                _rid = _r.get("roster_id")
                if _uid and _rid is not None:
                    user_roster_map[_uid] = _rid
    except Exception as _e_sn:
        logger.info("[draft-live] slot names / traded picks skipped: %s", _e_sn)

    return jsonify({
        "status": draft.get("status"),
        "type": draft.get("type"),
        "draft_type": draft_type,
        "season": draft.get("season"),   # draft's season, so a historical view grades vs that year's ADP
        "pick_timer": pick_timer,
        "start_time": draft.get("start_time"),   # scheduled start (epoch ms), pre-draft countdown
        "teams": settings.get("teams"),
        "rounds": settings.get("rounds"),
        "order": _order_from_sleeper(draft),
        "draft_order": draft_order,
        "slot_names": slot_names,
        "roster_positions": roster_positions,
        "picks": picks,
        "traded_picks": traded_picks_out,
        "user_roster_map": user_roster_map,
    })


# Draft "roster slot" names -> the slot strings simulate_playoff_odds expects.
_DRAFT_SLOT_TO_ENGINE = {"SF": "SUPER_FLEX"}


def _draft_roster_positions(roster: dict) -> list:
    """Flatten the draft's roster-slot counts into the ordered position list the
    playoff simulator reads (starting slots first, bench last). SF -> SUPER_FLEX
    so the engine treats it as a QB-eligible flex."""
    out: list = []
    for slot in ("QB", "SF", "RB", "WR", "TE", "FLEX", "K", "DEF"):
        n = int(roster.get(slot) or 0)
        eng = _DRAFT_SLOT_TO_ENGINE.get(slot, slot)
        out.extend([eng] * n)
    out.extend(["BN"] * int(roster.get("BN") or 0))
    return out


def _ctx_has_roster_players(ctx: dict) -> bool:
    """True when at least two league rosters have player ids (post-draft / in-season)."""
    filled = 0
    for roster in ctx.get("rosters") or []:
        if roster.get("players"):
            filled += 1
            if filled >= 2:
                return True
    return False


def _format_playoff_row(row: dict, slot) -> dict:
    return {
        "slot": slot,
        "roster_id": row.get("roster_id"),
        "playoff_pct": round(float(row.get("playoff_pct") or 0), 1),
        "bye_pct": round(float(row.get("bye_pct") or 0), 1),
        "first_seed_pct": round(float(row.get("first_seed_pct") or 0), 1),
        "avg_final_wins": round(float(row.get("avg_final_wins") or 0), 1),
        "avg_final_losses": round(float(row.get("avg_final_losses") or 0), 1),
    }


def _rid_key(value) -> Optional[str]:
    if value in (None, ""):
        return None
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _map_playoff_odds_to_slots(
    odds: list, teams_in: list, viewer_slot=None
) -> list:
    """Attach each standings odds row to a draft-board slot.

    Live recap keys chips by board slot (and slot 0 = "You"). Standings keys by
    ``roster_id``. Prefer the posted ``roster_id``, then slot==roster_id, then
    team name. Slot 0 is a sentinel for the viewer's consolidated "You" row --
    when its roster_id misses, mirror odds from ``viewer_slot`` or any sibling
    seat that shares the same roster_id.
    """
    by_rid: dict[str, dict] = {}
    by_name: dict[str, dict] = {}
    for row in odds or []:
        rid = _rid_key(row.get("roster_id"))
        if rid is not None:
            by_rid[rid] = row
        name = str(row.get("team_name") or row.get("name") or "").strip().lower()
        if name:
            by_name[name] = row

    if not teams_in:
        return [_format_playoff_row(row, row.get("roster_id")) for row in (odds or [])]

    out = []
    for team in teams_in:
        slot = team.get("slot")
        if slot is None:
            continue
        row = None
        rid = _rid_key(team.get("roster_id"))
        if rid is not None:
            row = by_rid.get(rid)
        if row is None:
            row = by_rid.get(_rid_key(slot) or "")
        if row is None:
            name = str(team.get("name") or "").strip().lower()
            if name and name not in ("you", "your team"):
                row = by_name.get(name)
        if row is None:
            continue
        out.append(_format_playoff_row(row, slot))

    # Fill missing "You" (slot 0) from the viewer's real seat or a sibling rid.
    have_zero = any(
        r.get("slot") == 0 or str(r.get("slot")) == "0" for r in out
    )
    if have_zero:
        return out

    sibling = None
    try:
        vs = int(viewer_slot) if viewer_slot not in (None, "") else None
    except (TypeError, ValueError):
        vs = None
    if vs:
        sibling = next(
            (
                r for r in out
                if r.get("slot") == vs or str(r.get("slot")) == str(vs)
            ),
            None,
        )
    if sibling is None:
        you = next(
            (
                t for t in teams_in
                if t.get("slot") == 0 or str(t.get("slot")) == "0"
            ),
            None,
        )
        you_rid = _rid_key((you or {}).get("roster_id")) if you else None
        if you_rid:
            sibling = next(
                (
                    r for r in out
                    if _rid_key(r.get("roster_id")) == you_rid
                ),
                None,
            )
            if sibling is None and you_rid in by_rid:
                sibling = by_rid[you_rid]
    if sibling is not None:
        out.append(_format_playoff_row(sibling, 0))
    return out


def _overlay_league_settings(ctx: dict, league_ctx: dict) -> dict:
    """Copy real playoff format / scoring / lineup onto a board-built context."""
    ls = dict(ctx.get("league_settings") or {})
    real = league_ctx.get("league_settings") or {}
    if real.get("playoff_teams") not in (None, ""):
        try:
            ls["playoff_teams"] = int(real.get("playoff_teams"))
        except (TypeError, ValueError):
            pass
    if real.get("playoff_week_start") not in (None, ""):
        try:
            ls["playoff_week_start"] = int(real.get("playoff_week_start"))
        except (TypeError, ValueError):
            pass
    if real.get("divisions") not in (None, ""):
        try:
            ls["divisions"] = int(real.get("divisions"))
        except (TypeError, ValueError):
            pass
    ctx["league_settings"] = ls
    lid = str(league_ctx.get("league_id") or "")
    if lid:
        ctx["league_id"] = lid
    if league_ctx.get("scoring_settings"):
        ctx["scoring_settings"] = league_ctx.get("scoring_settings")
    if league_ctx.get("raw_scoring_settings"):
        ctx["raw_scoring_settings"] = league_ctx.get("raw_scoring_settings")
    if league_ctx.get("roster_positions"):
        ctx["roster_positions"] = league_ctx.get("roster_positions")
    return ctx


def _draft_scoring_settings(data: dict) -> dict:
    """PPR / TEP / pass-TD from the mock (or live-board) scoring controls."""
    try:
        rec_pts = float(data.get("ppr"))
    except (TypeError, ValueError):
        rec_pts = 1.0
    try:
        tep = float(0 if data.get("tep") is None else data.get("tep"))
    except (TypeError, ValueError):
        tep = 0.0
    raw_td = data.get("pass_td")
    if raw_td is None:
        raw_td = data.get("passTd")
    try:
        pass_td = float(4 if raw_td is None else raw_td)
    except (TypeError, ValueError):
        pass_td = 4.0
    pass_td = 6.0 if pass_td >= 6 else 4.0
    return {"rec": rec_pts, "bonus_rec_te": tep, "pass_td": pass_td}


def _synthetic_draft_ctx(data: dict, teams_in: list) -> Optional[dict]:
    """Board-built preseason room: this draft's settings vs these drafted teams.

    Slot 0 is the recap's "You" row, not an extra franchise -- skip it here and
    map it onto the viewer's seat after the sim.
    """
    roster = data.get("roster") or {}
    season = int(data.get("season") or 0) or datetime.now().year
    scoring = _draft_scoring_settings(data)

    roster_positions = _draft_roster_positions(roster)
    rosters = []
    roster_map = {}
    seen = set()
    for team in teams_in:
        slot = team.get("slot")
        try:
            if int(slot) == 0:
                continue
        except (TypeError, ValueError):
            pass
        rid = _rid_key(team.get("roster_id"))
        if rid is None:
            rid = _rid_key(slot)
        if rid is None or rid in seen:
            continue
        try:
            sim_id = int(rid)
        except (TypeError, ValueError):
            continue
        pids = [str(x) for x in (team.get("players") or []) if x not in (None, "")]
        seen.add(rid)
        rosters.append({"roster_id": sim_id, "players": pids})
        roster_map[str(sim_id)] = str(team.get("name") or ("Team " + str(sim_id)))
    if len(rosters) < 2:
        return None

    try:
        playoff_teams = int(data.get("playoff_teams") or 0)
    except (TypeError, ValueError):
        playoff_teams = 0
    if playoff_teams <= 0:
        playoff_teams = 4 if len(rosters) <= 8 else 6
    playoff_teams = max(1, min(playoff_teams, len(rosters) - 1))

    return {
        "season": season,
        "current_week": 0,
        "league_id": "",
        "scoring_settings": dict(scoring),
        "raw_scoring_settings": dict(scoring),
        "roster_positions": roster_positions,
        "rosters": rosters,
        "roster_map": roster_map,
        "team_stats": None,
        "league_settings": {
            "playoff_teams": playoff_teams,
            "playoff_week_start": 15,
            "divisions": 0,
        },
    }


def _load_league_ctx(platform: str, league_id: str, season: int):
    from app import get_league_ctx_from_cache
    return get_league_ctx_from_cache(platform, league_id, season)


def _run_league_playoff_sim(ctx: dict, platform: str):
    from app import _playoff_sim_cached
    return _playoff_sim_cached(ctx, platform)


def _run_board_playoff_sim(ctx: dict, platform: str, **kwargs):
    from data_building.simulate_playoff_odds import simulate_playoff_odds
    return simulate_playoff_odds(ctx, platform=platform, **kwargs)


# ── Board playoff-sim result cache ───────────────────────────────────────────
# The mock-board branch of /api/draft-playoff-odds always simulates with a
# FIXED seed (n_sims=5000, seed=1234), so for a given board the Monte Carlo
# result is deterministic -- yet it used to re-run the full 5,000-sim on the
# request thread for every completed mock. Cache the exact result, mirroring
# the live-league path's _playoff_sim_cached contract (3600s TTL): an
# in-process dict first, then the Redis shared store
# (dashboard_services.player_details_store) so sibling workers and worker
# recycles do not each repay the sim.
#
# The key is a SHA-256 of the ENTIRE ctx (canonical JSON) plus platform /
# n_sims / seed. The sim reads only the ctx (rosters, roster_map,
# scoring_settings + raw_scoring_settings, roster_positions, league_settings,
# season, team_stats) plus those three arguments, so hashing all of it covers
# every input; if the ctx ever fails to serialize, the key is None and the
# request simply runs uncached rather than risk a wrong hit.
_BOARD_SIM_TTL = 3600.0
_BOARD_SIM_MAX = 64
_BOARD_SIM_NAMESPACE = "draft_board_sim"
_board_sim_cache: dict = {}
_board_sim_lock = threading.Lock()


def _board_sim_key(ctx: dict, platform: str, n_sims: int, seed: int):
    try:
        blob = json.dumps(ctx, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return None
    raw = f"{platform}|{int(n_sims)}|{int(seed)}|{blob}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _board_sim_get_local(key):
    entry = _board_sim_cache.get(key)
    if not entry:
        return None
    stored_at, rows = entry
    if time.monotonic() - stored_at >= _BOARD_SIM_TTL:
        _board_sim_cache.pop(key, None)
        return None
    return rows


def _board_sim_put_local(key, rows):
    with _board_sim_lock:
        if len(_board_sim_cache) >= _BOARD_SIM_MAX:
            oldest = min(_board_sim_cache,
                         key=lambda k: _board_sim_cache[k][0])
            _board_sim_cache.pop(oldest, None)
        _board_sim_cache[key] = (time.monotonic(), rows)


def _board_sim_get_shared(key):
    try:
        from dashboard_services import player_details_store as _store
        hit = _store.get_json(_BOARD_SIM_NAMESPACE, (key,), _BOARD_SIM_TTL)
    except Exception:
        return None
    if hit is None:
        return None
    rows = hit.get("payload")
    return rows if isinstance(rows, list) else None


def _board_sim_put_shared(key, rows):
    try:
        from dashboard_services import player_details_store as _store
        _store.set_json(_BOARD_SIM_NAMESPACE, (key,), rows, time.time(),
                        int(_BOARD_SIM_TTL))
    except Exception:
        logger.debug("[draft-playoff-odds] shared sim cache write failed",
                     exc_info=True)


def _run_board_playoff_sim_cached(ctx: dict, platform: str, n_sims: int,
                                  seed: int):
    """Fixed-seed board sim behind the exact-result cache.

    Only non-empty results are cached: an empty list from the sim is
    indistinguishable from a soft failure, and pinning it for an hour
    would hide a recovered board behind a stale empty response."""
    key = _board_sim_key(ctx, platform, n_sims, seed)
    if key is not None:
        hit = _board_sim_get_local(key)
        if hit is not None:
            return hit
        shared = _board_sim_get_shared(key)
        if shared:
            _board_sim_put_local(key, shared)
            return shared
    res = _run_board_playoff_sim(ctx, platform, n_sims=n_sims, seed=seed)
    if key is not None and res:
        _board_sim_put_local(key, res)
        _board_sim_put_shared(key, res)
    return res


@draft_api_bp.route("/api/draft-playoff-odds", methods=["POST"])
def api_draft_playoff_odds():
    """Playoff odds for a completed draft recap.

    Live league drafts use the same ``get_league_ctx_from_cache`` +
    ``_playoff_sim_cached`` path as Standings (real settings, current rosters,
    real schedule / records). Mocks always simulate **this board**: the mock's
    roster/scoring/playoff size against the teams drafted in the mock. League
    settings are overlaid only when a live draft's platform rosters are still
    empty (so we do not invent a 6-team PPR room for a 4-team TEP league).
    """
    data = request.get_json(silent=True) or {}
    teams_in = data.get("teams") or []
    if not isinstance(teams_in, list) or len(teams_in) < 2:
        return jsonify({"error": "need_two_teams"}), 400
    if len(teams_in) > 32:
        return jsonify({"error": "too_many_teams"}), 400

    platform = str(data.get("platform") or "").strip().lower()
    league_id = str(data.get("league_id") or "").strip()
    try:
        season = int(data.get("season") or 0) or datetime.now().year
    except (TypeError, ValueError):
        season = datetime.now().year
    use_league = bool(data.get("use_league")) and bool(platform) and bool(league_id)

    league_ctx = None
    if use_league:
        try:
            league_ctx = _load_league_ctx(platform, league_id, season)
        except Exception:
            logger.debug("[draft-playoff-odds] league ctx skipped", exc_info=True)
            league_ctx = None

    if use_league and league_ctx and _ctx_has_roster_players(league_ctx):
        try:
            res = _run_league_playoff_sim(league_ctx, platform) or []
        except Exception as exc:
            logger.warning("[draft-playoff-odds] league sim failed: %s", exc)
            res = []
        mapped = _map_playoff_odds_to_slots(
            res, teams_in, viewer_slot=data.get("viewer_slot"),
        )
        if mapped:
            settings = league_ctx.get("league_settings") or {}
            playoff_teams = int(settings.get("playoff_teams") or 6)
            return jsonify({
                "odds": mapped,
                "playoff_teams": playoff_teams,
                "source": "league",
            })

    ctx = _synthetic_draft_ctx(data, teams_in)
    if not ctx:
        return jsonify({"error": "need_two_teams"}), 400
    # Live-only fallback: platform rosters not populated yet. Never overlay a
    # mock -- its scoring, lineup, and field are whatever the user set up.
    if use_league and league_ctx:
        _overlay_league_settings(ctx, league_ctx)
    settings = ctx.get("league_settings") or {}
    playoff_teams = int(settings.get("playoff_teams") or 6)
    sim_platform = platform or "sleeper"
    try:
        if use_league and ctx.get("league_id"):
            # Live fallback with a real league id → published schedule + seed.
            res = _run_board_playoff_sim(ctx, sim_platform)
        else:
            # Fixed seed → deterministic per board: serve the exact-result
            # cache instead of re-running 5,000 sims per completed mock.
            res = _run_board_playoff_sim_cached(
                ctx, sim_platform, n_sims=5000, seed=1234)
    except Exception as exc:
        logger.warning("[draft-playoff-odds] sim failed: %s", exc)
        return jsonify({"error": "sim_failed"}), 502

    return jsonify({
        "odds": _map_playoff_odds_to_slots(
            res, teams_in, viewer_slot=data.get("viewer_slot"),
        ),
        "playoff_teams": playoff_teams,
        "source": "board",
    })


# ────────────────────────────────────────────────────────────────────────────
# Merged from routes/draft_board_bp.py: Custom draft board override persistence API (pro).
# ────────────────────────────────────────────────────────────────────────────

def has_premium_for_viewer(*a, **k):
    from app import has_premium_for_viewer as _fn
    return _fn(*a, **k)


def _owner_key() -> str:
    """Stable per-user key: the logged-in account, else the Sleeper viewer id."""
    aid = session.get("account_id")
    if aid:
        return "acct:" + str(aid)
    vid = session.get("viewer_user_id")
    if vid:
        return "sleeper:" + str(vid)
    return ""


@draft_api_bp.route("/api/draft-board/overrides", methods=["GET"])
def get_board_overrides():
    platform = (request.args.get("platform") or "sleeper").strip()
    league_id = (request.args.get("league_id") or "").strip()
    board_key = (request.args.get("board_key") or "").strip()[:40]
    season = request.args.get("season")
    # Free viewers simply have no stored board; return empty rather than an error.
    if not has_premium_for_viewer(session.get("viewer_username"), session.get("viewer_user_id"),
                                  league_id or None, platform, season):
        return jsonify({"paywall": True, "overrides": {}})
    owner = _owner_key()
    if not owner:
        return jsonify({"overrides": {}})
    from dashboard_services.draft_board import get_overrides
    return jsonify({"overrides": get_overrides(owner, platform, league_id, board_key)})


@draft_api_bp.route("/api/draft-board/overrides", methods=["POST", "PUT"])
def put_board_overrides():
    body = request.get_json(silent=True) or {}
    platform = str(body.get("platform") or "sleeper").strip()
    league_id = str(body.get("league_id") or "").strip()
    board_key = str(body.get("board_key") or "").strip()[:40]
    season = body.get("season")
    overrides = body.get("overrides")
    if not isinstance(overrides, dict):
        return jsonify({"error": "overrides must be an object"}), 400
    if len(overrides) > 1000:
        return jsonify({"error": "too many overrides"}), 400
    if not has_premium_for_viewer(session.get("viewer_username"), session.get("viewer_user_id"),
                                  league_id or None, platform, season):
        return jsonify({"paywall": True}), 403
    owner = _owner_key()
    if not owner:
        return jsonify({"error": "no owner"}), 400
    from dashboard_services.draft_board import save_overrides
    ok = save_overrides(owner, platform, league_id, board_key, overrides)
    return jsonify({"ok": bool(ok)})
