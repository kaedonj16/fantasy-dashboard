# dashboard_services/espn_api.py
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import logging
import threading
import time
import uuid
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Tuple

from espn_api.football import League
from espn_api.football.box_score import BoxScore
import requests

from utils.utils import load_players_index
from utils.coerce import safe_int as _safe_int


# ============================================================
# Errors
# ============================================================

class ESPNError(Exception):
    pass


class ESPNRequestValidationError(ESPNError):
    pass


class ESPNAccessDenied(ESPNError):
    pass


class ESPNInvalidLeague(ESPNError):
    pass


class ESPNRateLimited(ESPNError):
    pass


class ESPNUnavailable(ESPNError):
    pass


class ESPNMalformedResponse(ESPNError):
    pass


ESPN_FFL_LEAGUE_URL = (
    "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/"
    "seasons/{season}/segments/0/leagues/{league_id}"
)
ESPN_REQUEST_TIMEOUT = 12
# Browser headers for direct ESPN API requests. ESPN's bot protection flags
# bare python-requests traffic (default User-Agent, no Accept/Referer),
# especially from datacenter IPs with no request history. Sending a real
# browser fingerprint keeps first-time connections from being challenged.
_ESPN_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
    "Referer": "https://fantasy.espn.com/",
}
logger = logging.getLogger(__name__)


class ESPNFantasyClient:
    """Small credential-scoped ESPN client used by connection endpoints.

    Credentials are kept on this short-lived instance and are never included in
    errors or responses.  The rest of the provider continues to consume the
    normalized helpers below.
    """

    def __init__(self, swid: Optional[str] = None, espn_s2: Optional[str] = None):
        if bool(swid) != bool(espn_s2):
            raise ESPNRequestValidationError("Both SWID and ESPN_S2 are required.")
        self._swid = _normalize_swid(swid or "") or None
        self._espn_s2 = _clean_secret(espn_s2 or "") or None

    @property
    def authenticated(self) -> bool:
        return bool(self._swid and self._espn_s2)

    def get_league_client(self, league_id: str, season: int) -> League:
        kwargs: Dict[str, Any] = {
            "league_id": int(league_id),
            "year": int(season),
        }
        if self.authenticated:
            kwargs.update(swid=self._swid, espn_s2=self._espn_s2)
        return League(**kwargs)

    def get_league(self, league_id: str, season: int) -> Dict[str, Any]:
        """Fetch basic league metadata directly from ESPN's v3 FFL API.

        The third-party ``espn-api`` package assumes successful JSON and can
        turn an empty ESPN response into an opaque ``NoneType.get`` exception.
        Connection validation uses the HTTP response directly so users receive
        an accurate access/not-found/unavailable message instead.
        """
        cookies = None
        if self.authenticated:
            cookies = {"SWID": self._swid, "espn_s2": self._espn_s2}
        request_id = uuid.uuid4().hex[:12]
        try:
            response = requests.get(
                ESPN_FFL_LEAGUE_URL.format(season=int(season), league_id=int(league_id)),
                params=(("view", "mSettings"), ("view", "mTeam")),
                cookies=cookies,
                headers=_ESPN_BROWSER_HEADERS,
                timeout=ESPN_REQUEST_TIMEOUT,
            )
        except requests.RequestException as exc:
            logger.warning(
                "[espn-connect] ref=%s outcome=request_error error_type=%s authenticated=%s league_id=%s season=%s",
                request_id, type(exc).__name__, self.authenticated, league_id, season,
            )
            raise ESPNUnavailable("ESPN is temporarily unavailable.") from exc
        content_type = response.headers.get("Content-Type", "") if hasattr(response, "headers") else ""
        content_length = len(response.content) if hasattr(response, "content") else None
        logger.info(
            "[espn-connect] ref=%s outcome=response status=%s content_type=%r content_length=%s authenticated=%s league_id=%s season=%s",
            request_id, response.status_code, content_type, content_length,
            self.authenticated, league_id, season,
        )
        if response.status_code in (401, 403):
            raise ESPNAccessDenied("ESPN denied access to this league.")
        if response.status_code == 404:
            raise ESPNInvalidLeague("ESPN could not find this league and season.")
        if response.status_code == 429:
            raise ESPNRateLimited("ESPN is rate limiting requests.")
        if response.status_code >= 500:
            raise ESPNUnavailable("ESPN is temporarily unavailable.")
        if not response.ok:
            raise ESPNMalformedResponse("ESPN returned an unexpected response.")
        try:
            payload = response.json()
        except (ValueError, TypeError) as exc:
            logger.warning(
                "[espn-connect] ref=%s outcome=json_decode_failed status=%s content_type=%r content_length=%s authenticated=%s league_id=%s season=%s",
                request_id, response.status_code, content_type, content_length,
                self.authenticated, league_id, season,
            )
            error = ESPNMalformedResponse("ESPN returned an invalid response.")
            error.debug_reference = request_id
            raise error from exc
        if not isinstance(payload, dict):
            logger.warning(
                "[espn-connect] ref=%s outcome=invalid_payload payload_type=%s authenticated=%s league_id=%s season=%s",
                request_id, type(payload).__name__, self.authenticated, league_id, season,
            )
            error = ESPNMalformedResponse("ESPN returned an empty response.")
            error.debug_reference = request_id
            raise error
        settings = payload.get("settings")
        if not isinstance(settings, dict):
            logger.warning(
                "[espn-connect] ref=%s outcome=missing_settings top_level_keys=%s authenticated=%s league_id=%s season=%s",
                request_id, sorted(str(key) for key in payload)[:30],
                self.authenticated, league_id, season,
            )
            error = ESPNMalformedResponse("ESPN returned incomplete league data.")
            error.debug_reference = request_id
            raise error
        teams = []
        for t in (payload.get("teams") or []):
            if not isinstance(t, dict):
                continue
            tid = t.get("id")
            if tid is None:
                continue
            name = (t.get("name")
                    or " ".join(part for part in (t.get("location"), t.get("nickname")) if part).strip()
                    or f"Team {tid}")
            teams.append({"id": str(tid), "name": str(name).strip(),
                          "owners": [str(o) for o in (t.get("owners") or []) if o]})
        return {
            "league_id": str(payload.get("id") or league_id),
            "season": int(payload.get("seasonId") or season),
            "name": settings.get("name") or f"ESPN League {league_id}",
            "teams": teams,
        }


# ============================================================
# Env + helpers
# ============================================================

def _clean_secret(raw: str) -> str:
    """Strip whitespace and one layer of matching surrounding quotes.

    Pasting a cookie into a hosting dashboard (Render, etc.) often wraps it in
    quotes (ESPN_S2="AEB...") or leaves a trailing newline; those characters ride
    along into os.getenv and silently break ESPN auth. Normalize them away.
    """
    s = (raw or "").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    return s


def _normalize_swid(swid: str) -> str:
    swid = _clean_secret(swid)
    if swid and not (swid.startswith("{") and swid.endswith("}")):
        swid = "{" + swid.strip("{}") + "}"
    return swid


def _espn_creds() -> Tuple[Optional[str], Optional[str]]:
    """(espn_s2, swid) from the environment, cleaned. Either may be None."""
    espn_s2 = _clean_secret(os.getenv("ESPN_S2", "")) or None
    swid = _normalize_swid(os.getenv("ESPN_SWID", "")) or None
    return espn_s2, swid


def espn_diagnostics() -> Dict[str, Any]:
    """Non-secret view of the configured ESPN credentials, for debugging a
    'my private league won't load' report. Never returns the actual values."""
    espn_s2, swid = _espn_creds()
    return {
        "espn_s2_present": bool(espn_s2),
        "espn_s2_len": len(espn_s2) if espn_s2 else 0,
        "espn_swid_present": bool(swid),
        "espn_swid_braced": bool(swid and swid.startswith("{") and swid.endswith("}")),
    }


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return default if x is None else float(x)
    except Exception:
        return default


def _split_points(val: Any) -> tuple[int, int]:
    f = safe_float(val, 0.0)
    whole = int(f)
    dec = int(round((f - whole) * 100))
    return whole, dec


def _streak_from_outcomes(outcomes: Any) -> str:
    if not isinstance(outcomes, list):
        return ""

    cleaned = [x for x in (str(o).upper() for o in outcomes) if x in ("W", "L", "T")]
    if not cleaned:
        return ""

    last = cleaned[-1]
    n = 0
    for x in reversed(cleaned):
        if x != last:
            break
        n += 1
    return f"{n}{last}"


# ============================================================
# GLOBAL CACHES (CRITICAL)
# ============================================================

# Public League objects previously lived in @lru_cache for the whole process.
# That froze empty pre-/mid-draft rosters until redeploy -- Teams stayed blank
# after ESPN finished the draft. Short TTL + explicit clear on refresh.
_PUBLIC_LEAGUE_TTL = 120  # seconds
_public_league_cache: Dict[Tuple[int, str], Tuple[float, Any]] = {}
_public_league_lock = threading.Lock()

# Private leagues cannot be loaded anonymously. Remember that fact so every
# later call skips a doomed ESPN round-trip (espn-api 0.45 also raises a
# None-cookies AttributeError on 401/403, which flooded logs and slowed the
# player modal's sync_league_globals path). Authenticated League objects are
# cached separately, keyed by a credential fingerprint so one account never
# reuses another's cookies.
_ANON_DENIED_TTL = 300  # seconds -- privacy of a league rarely flips mid-session
_anon_denied_until: Dict[Tuple[int, str], float] = {}
_AUTH_LEAGUE_TTL = 120  # seconds -- same freshness window as public leagues
_auth_league_cache: Dict[Tuple[int, str, str], Tuple[float, Any]] = {}
# Authenticated denials must be remembered like anonymous ones. A private
# league whose stored cookies ESPN rejects makes every credentialed League()
# load fail; without a memo, each parallel dashboard task (league/users/rosters/
# drafts all call _league()) and every later request re-paid a doomed
# authenticated ESPN round-trip AND an extra heavy-view diagnostic probe --
# eight round-trips and eight identical WARNING lines for one dashboard GET.
# Keyed by credential fingerprint so a reconnect with fresh cookies is retried
# immediately instead of waiting out the window.
_AUTH_DENIED_TTL = 300  # seconds -- matches the anonymous-denied window
_auth_denied_until: Dict[Tuple[int, str, str], float] = {}
_auth_league_lock = threading.Lock()
_league_load_locks: Dict[Tuple[int, str], threading.Lock] = {}
_league_load_locks_guard = threading.Lock()

# Scoring/roster settings change rarely; caching them avoids a second ESPN
# mSettings fetch on every player-modal open for the same league.
_LEAGUE_GLOBALS_TTL = 120  # seconds
_league_globals_cache: Dict[Tuple[int, str], Tuple[float, Dict[str, Any]]] = {}
_league_globals_lock = threading.Lock()


def _league_key(season: int, league_id: str) -> Tuple[int, str]:
    return (int(season), str(league_id))


def _cred_fingerprint(espn_s2: str, swid: str) -> str:
    """Stable non-reversible key for auth-cache entries (never log this alone)."""
    digest = hashlib.sha256(f"{swid}\0{espn_s2}".encode("utf-8")).hexdigest()
    return digest[:16]


def _load_lock_for(key: Tuple[int, str]) -> threading.Lock:
    with _league_load_locks_guard:
        lock = _league_load_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _league_load_locks[key] = lock
            # Bound lock map growth on multi-league workers.
            if len(_league_load_locks) > 64:
                # Drop unlocked entries first; leave in-use locks alone.
                for old_key, old_lock in list(_league_load_locks.items()):
                    if old_key == key:
                        continue
                    if old_lock.acquire(blocking=False):
                        old_lock.release()
                        _league_load_locks.pop(old_key, None)
                    if len(_league_load_locks) <= 48:
                        break
        return lock


def _store_public_league(key: Tuple[int, str], league: Any) -> None:
    with _public_league_lock:
        _public_league_cache[key] = (time.time(), league)
        if len(_public_league_cache) > 32:
            oldest = min(_public_league_cache.items(), key=lambda kv: kv[1][0])[0]
            _public_league_cache.pop(oldest, None)


def _store_auth_league(auth_key: Tuple[int, str, str], league: Any) -> None:
    with _auth_league_lock:
        _auth_league_cache[auth_key] = (time.time(), league)
        if len(_auth_league_cache) > 32:
            oldest = min(_auth_league_cache.items(), key=lambda kv: kv[1][0])[0]
            _auth_league_cache.pop(oldest, None)


def _mark_anonymous_denied(key: Tuple[int, str], *, via_attr_error: bool) -> None:
    now = time.time()
    with _public_league_lock:
        already = _anon_denied_until.get(key, 0.0) > now
        _anon_denied_until[key] = now + _ANON_DENIED_TTL
        if len(_anon_denied_until) > 64:
            expired = [k for k, until in _anon_denied_until.items() if until <= now]
            for k in expired:
                _anon_denied_until.pop(k, None)
    # Log once per denial window -- concurrent dashboard + modal traffic used to
    # emit dozens of identical INFO lines per second for the same private league.
    if via_attr_error and not already:
        logger.info(
            "[espn] treating espn-api anonymous None-cookies AttributeError as access denied league_id=%s season=%s",
            key[1], key[0],
        )


def _anonymous_denied(key: Tuple[int, str]) -> bool:
    now = time.time()
    with _public_league_lock:
        until = _anon_denied_until.get(key)
        if until is None:
            return False
        if until <= now:
            _anon_denied_until.pop(key, None)
            return False
        return True


def espn_denial_current(league_id, season) -> bool:
    """True while a denial recorded from a FRESH ESPN response is in window.

    Both denial memos are written only at the moment ESPN actually refuses
    a live load -- the anonymous 401/403 path (including espn-api's
    None-cookies AttributeError shape) and the authenticated path when the
    stored cookies are rejected -- and each lives only for its TTL window.
    This is a read of that live signal so callers (the portfolio summary
    builder) can surface the reconnect state for a league whose access
    died mid-session; it is never inferred from cached league data, and a
    denial whose window has closed reads False.
    """
    key = _league_key(season, league_id)
    if _anonymous_denied(key):
        return True
    now = time.time()
    with _auth_league_lock:
        return any(
            auth_key[0] == key[0] and auth_key[1] == key[1] and until > now
            for auth_key, until in _auth_denied_until.items()
        )


def _mark_authenticated_denied(auth_key: Tuple[int, str, str]) -> None:
    """Remember that ESPN rejected these exact cookies for this league."""
    now = time.time()
    with _auth_league_lock:
        _auth_denied_until[auth_key] = now + _AUTH_DENIED_TTL
        if len(_auth_denied_until) > 64:
            expired = [k for k, until in _auth_denied_until.items() if until <= now]
            for k in expired:
                _auth_denied_until.pop(k, None)


def _auth_cache_or_denied(auth_key: Tuple[int, str, str], now: float):
    """Fast-path resolver run under the auth-cache lock.

    Returns a still-fresh cached ``League`` when one exists, re-raises the
    remembered ``ESPNAccessDenied`` while the denial window is open, and
    otherwise returns ``None`` so the caller performs a live ESPN load.
    """
    with _auth_league_lock:
        hit = _auth_league_cache.get(auth_key)
        if hit and (now - hit[0]) < _AUTH_LEAGUE_TTL:
            return hit[1]
        denied_until = _auth_denied_until.get(auth_key)
        if denied_until is not None:
            if denied_until > now:
                raise ESPNAccessDenied(
                    "ESPN denied authenticated access to this league."
                )
            _auth_denied_until.pop(auth_key, None)
    return None


def _public_league_cached(season: int, league_id: str) -> League:
    key = _league_key(season, league_id)
    now = time.time()
    with _public_league_lock:
        hit = _public_league_cache.get(key)
        if hit and (now - hit[0]) < _PUBLIC_LEAGUE_TTL:
            return hit[1]
    lock = _load_lock_for(key)
    with lock:
        now = time.time()
        with _public_league_lock:
            hit = _public_league_cache.get(key)
            if hit and (now - hit[0]) < _PUBLIC_LEAGUE_TTL:
                return hit[1]
        # Parallel dashboard tasks (league/users/rosters/drafts) all call
        # _league() on a cold private room. Without this re-check, each waiter
        # that acquired the lock after a 401 still paid another anonymous ESPN
        # round-trip -- switching leagues felt like it hung for tens of seconds.
        if _anonymous_denied(key):
            raise ESPNAccessDenied("ESPN denied anonymous access to this league.")
        try:
            league = League(league_id=int(league_id), year=int(season))
        except Exception as exc:
            if _is_espn_access_denied(exc):
                _mark_anonymous_denied(key, via_attr_error=isinstance(exc, AttributeError))
            raise
        _store_public_league(key, league)
        return league


def _is_espn_access_denied(exc: Exception) -> bool:
    """Recognize access denial, including espn-api 0.45's anonymous bug.

    In espn-api 0.45.1, a 401/403 anonymous request enters the access-denied
    formatter with ``self.cookies is None``. Its attempt to call
    ``self.cookies.get(...)`` raises AttributeError before ESPNAccessDenied can
    be constructed. This exact compatibility case should trigger our
    credential retry; unrelated AttributeErrors must still propagate.
    """
    if type(exc).__name__ == "ESPNAccessDenied":
        return True
    return (
        isinstance(exc, AttributeError)
        and str(exc) == "'NoneType' object has no attribute 'get'"
    )


# Account whose stored ESPN credentials a session-less caller has bound
# for the loads inside one scoped block. Portfolio summaries are built on
# a ThreadPoolExecutor ("pf-refresh") with no Flask session, so the
# session-bound resolution below can never see the league owner's cookies
# there and private ESPN leagues fail anonymous-only. A ContextVar keeps
# concurrent builds for different accounts from crossing credentials.
_bound_espn_account_id: contextvars.ContextVar = contextvars.ContextVar(
    "bound_espn_account_id", default=None,
)


@contextlib.contextmanager
def espn_account_scope(account_id):
    """Bind one account's stored ESPN credentials to loads in this block.

    Consulted only when no request session resolves credentials first, so
    request-path behavior is unchanged. Restores the previous binding on
    exit.
    """
    try:
        aid = int(account_id) if account_id else None
    except (TypeError, ValueError):
        aid = None
    token = _bound_espn_account_id.set(aid)
    try:
        yield
    finally:
        _bound_espn_account_id.reset(token)


def _stored_creds_for_account(
    account_id, league_id: str, season: int,
) -> Tuple[Optional[str], Optional[str]]:
    """(espn_s2, swid) stored for one account: this league's row first,
    then any ESPN login on the same account -- the session path's
    preference order in _resolve_espn_request_creds."""
    try:
        from dashboard_services.accounts import (
            get_any_espn_account_credentials, get_espn_league_credentials,
        )
        stored = get_espn_league_credentials(account_id, league_id, season) or {}
        espn_s2, swid = stored.get("espn_s2"), stored.get("swid")
        if not (espn_s2 and swid):
            any_creds = get_any_espn_account_credentials(account_id) or {}
            espn_s2, swid = any_creds.get("espn_s2"), any_creds.get("swid")
    except Exception:
        return None, None
    if espn_s2 or swid:
        espn_s2 = _clean_secret(espn_s2 or "") or None
        swid = _normalize_swid(swid or "") or None
    return espn_s2, swid


def _has_bound_espn_credentials(league_id: str, season: int) -> bool:
    """True when this request already has cookies bound to THIS league.

    Bound cookies (saved on the linked row, or staged during connect) mean we
    should skip the doomed anonymous ESPN round-trip. Env cookies and the
    any-account fallback stay anonymous-first so a public league belonging to
    someone else still loads without the viewer's ESPN login scoping the request.
    """
    try:
        from flask import has_request_context, session
        if has_request_context():
            if session.get("account_id"):
                from dashboard_services.accounts import get_espn_league_credentials
                stored = get_espn_league_credentials(
                    session["account_id"], league_id, season,
                ) or {}
                if stored.get("espn_s2") and stored.get("swid"):
                    return True
            if session.get("pending_provider_connection_token"):
                from dashboard_services.accounts import peek_private_espn_connection
                staged = peek_private_espn_connection(
                    session["pending_provider_connection_token"], league_id, season,
                ) or {}
                if staged.get("espn_s2") and staged.get("swid"):
                    return True
    except Exception:
        pass
    # Session-less callers (portfolio summary builds) bind the league
    # owner's account with espn_account_scope; its stored cookies are
    # bound to this league the same way.
    aid = _bound_espn_account_id.get()
    if aid:
        b_s2, b_swid = _stored_creds_for_account(aid, league_id, season)
        if b_s2 and b_swid:
            return True
    return False


def _resolve_espn_request_creds(
    league_id: str, season: int,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve ESPN cookies for this request: account → staged → env."""
    espn_s2, swid = _espn_creds()
    try:
        from flask import has_request_context, session
        if has_request_context() and session.get("account_id"):
            from dashboard_services.accounts import (
                get_espn_league_credentials, get_any_espn_account_credentials,
            )
            stored = get_espn_league_credentials(session["account_id"], league_id, season) or {}
            # Prefer credentials attached to this saved league. If this league was
            # linked without cookies (or season-bumped away from the row that has
            # them), reuse any ESPN login on the same Google account -- never env /
            # another account's cookies.
            espn_s2 = stored.get("espn_s2")
            swid = stored.get("swid")
            if not (espn_s2 and swid):
                any_creds = get_any_espn_account_credentials(session["account_id"]) or {}
                espn_s2 = any_creds.get("espn_s2")
                swid = any_creds.get("swid")
        elif has_request_context() and session.get("pending_provider_connection_token"):
            from dashboard_services.accounts import peek_private_espn_connection
            staged = peek_private_espn_connection(
                session["pending_provider_connection_token"], league_id, season,
            ) or {}
            espn_s2 = staged.get("espn_s2")
            swid = staged.get("swid")
    except Exception:
        # Database/configuration trouble must not expose credentials and the
        # original ESPN access-denied result remains the useful outcome.
        pass
    # No session account resolved credentials (background thread, or a
    # session without an account): use the account a session-less caller
    # bound for this block, when it has stored cookies for the league.
    try:
        from flask import has_request_context, session
        _session_account = (
            session.get("account_id") if has_request_context() else None
        )
    except Exception:
        _session_account = None
    if not _session_account:
        aid = _bound_espn_account_id.get()
        if aid:
            b_s2, b_swid = _stored_creds_for_account(aid, league_id, season)
            if b_s2 and b_swid:
                espn_s2, swid = b_s2, b_swid
    # Match ESPNFantasyClient / connect_league: OneID and some pasted cookies
    # return an unbraced SWID that ESPN rejects on later espn-api League() loads
    # even though the lighter connect_league HTTP check succeeded.
    if espn_s2 or swid:
        espn_s2 = _clean_secret(espn_s2 or "") or None
        swid = _normalize_swid(swid or "") or None
    return espn_s2, swid


def _authenticated_league_cached(
    season: int, league_id: str, espn_s2: str, swid: str,
) -> League:
    """Return a TTL-cached League built with the given credentials."""
    espn_s2 = _clean_secret(espn_s2 or "")
    swid = _normalize_swid(swid or "")
    if not (espn_s2 and swid):
        raise ESPNAccessDenied("ESPN denied authenticated access to this league.")
    key = _league_key(season, league_id)
    fp = _cred_fingerprint(espn_s2, swid)
    auth_key = (key[0], key[1], fp)
    now = time.time()
    cached = _auth_cache_or_denied(auth_key, now)
    if cached is not None:
        return cached
    lock = _load_lock_for(key)
    with lock:
        now = time.time()
        # Re-check under the load lock: a sibling dashboard task (league/users/
        # rosters/drafts fan out in parallel) may have populated the cache or
        # recorded the denial while this waiter blocked on the lock.
        cached = _auth_cache_or_denied(auth_key, now)
        if cached is not None:
            return cached
        try:
            league = League(
                league_id=int(league_id),
                year=int(season),
                espn_s2=espn_s2,
                swid=swid,
            )
        except Exception as exc:
            # [espn-diag] Credentials WERE resolved (this path is only reached with
            # both cookies present), yet the full espn-api League() load failed.
            # Log the credential shape (never the values) and the failure type so a
            # future dashboard 403 tells us "cookies present, League() rejected"
            # versus the no-credentials case logged in _league_cached below.
            logger.warning(
                "[espn-diag] authenticated League() load failed league_id=%s season=%s "
                "exc_type=%s swid_len=%s swid_braced=%s s2_len=%s access_denied=%s",
                league_id, season, type(exc).__name__,
                len(swid or ""),
                bool(swid and swid.startswith("{") and swid.endswith("}")),
                len(espn_s2 or ""), _is_espn_access_denied(exc),
            )
            # [espn-diag] The lightweight connect probe (mSettings+mTeam) accepts
            # these same cookies, but espn-api's League() asks for the heavier view
            # set and was denied. Re-issue the heavy views directly with the same
            # cookies and log ONLY the status. If this returns 200, ESPN grants the
            # heavy views and the fault is espn-api's fetch path (fix in our code);
            # if it also returns 401/403, ESPN limits this account to settings/teams
            # for this league (a real permission boundary, not a bug).
            try:
                _diag = requests.get(
                    ESPN_FFL_LEAGUE_URL.format(season=int(season), league_id=int(league_id)),
                    params=(("view", "mTeam"), ("view", "mRoster"), ("view", "mMatchup"),
                            ("view", "mSettings"), ("view", "mStandings")),
                    cookies={"SWID": swid, "espn_s2": espn_s2},
                    headers=_ESPN_BROWSER_HEADERS,
                    timeout=ESPN_REQUEST_TIMEOUT,
                )
                logger.warning(
                    "[espn-diag] heavy-view direct probe league_id=%s season=%s status=%s",
                    league_id, season, _diag.status_code,
                )
            except Exception as _probe_exc:
                logger.warning(
                    "[espn-diag] heavy-view direct probe errored league_id=%s season=%s exc_type=%s",
                    league_id, season, type(_probe_exc).__name__,
                )
            if _is_espn_access_denied(exc):
                # Memoize before raising so the remaining parallel dashboard
                # tasks (and later requests within the window) short-circuit
                # instead of re-issuing the same doomed load + diagnostic probe.
                _mark_authenticated_denied(auth_key)
                try:
                    from flask import has_request_context, session
                    _acct = session.get("account_id") if has_request_context() else None
                    if not _acct:
                        # No session (cron/background thread): resolve the
                        # owning account(s) from the league itself so the
                        # connection is still flagged for the banner.
                        from dashboard_services.accounts import account_ids_for_league
                        _ids = account_ids_for_league(
                            "espn", str(league_id), int(season),
                        )
                        _acct = _ids[0] if _ids else None
                    if _acct:
                        from dashboard_services.accounts import mark_espn_connection_status
                        mark_espn_connection_status(
                            int(_acct), str(league_id), int(season),
                            "reauth_required", "espn_auth_rejected",
                        )
                except Exception:
                    pass
                raise ESPNAccessDenied(
                    "ESPN denied authenticated access to this league."
                ) from None
            raise
        _store_auth_league(auth_key, league)
        return league


def _league_cached(season: int, league_id: str) -> League:
    """Load a league anonymously when possible, then fall back to credentials.

    ESPN cookies identify one account.  Sending them on every request can make
    ESPN scope the request to that account, which prevents otherwise-public
    leagues belonging to other users from loading.  Anonymous-first therefore
    supports every public league; the configured cookies remain a fallback for
    private leagues that the configured account may access.

    ESPN does not offer OAuth for this API.  Consequently, an arbitrary private
    league still cannot be read unless its owner makes it public or supplies
    credentials for an account that belongs to it.

    After anonymous access is denied once, subsequent loads for the same
    (season, league_id) skip the anonymous attempt for ``_ANON_DENIED_TTL`` and
    reuse a credential-scoped League cache so private-league pages (and the
    player modal's scoring sync) do not pay a failed ESPN round-trip each time.

    Linked private leagues (cookies stored on this league row, or staged during
    connect) skip anonymous entirely -- switching into those rooms used to wait
    on a 401 before the credentialed ``League()`` that actually succeeds.
    """
    key = _league_key(season, league_id)
    access_denied: Optional[Exception] = None
    skip_anonymous = _anonymous_denied(key) or _has_bound_espn_credentials(
        league_id, season,
    )

    if not skip_anonymous:
        try:
            return _public_league_cached(season, league_id)
        except Exception as exc:
            # Do not hide invalid IDs, bad seasons, or network/library errors behind
            # a second request. Only an access denial can be fixed by authentication.
            if not _is_espn_access_denied(exc):
                raise
            # Do not retain the third-party exception: some espn-api versions put
            # cookie values in ESPNAccessDenied messages. Keep all later logs safe.
            access_denied = ESPNAccessDenied(
                "ESPN denied anonymous access to this league."
            )
            _mark_anonymous_denied(key, via_attr_error=isinstance(exc, AttributeError))
    else:
        access_denied = ESPNAccessDenied(
            "ESPN denied anonymous access to this league."
        )

    espn_s2, swid = _resolve_espn_request_creds(league_id, season)
    if not (espn_s2 and swid):
        # [espn-diag] No usable credentials reached the dashboard load. For a user
        # who just connected and picked a team, this means the cookies never made
        # it from onboarding into storage (or were dropped when read back) -- the
        # persistence branch. Contrast with the "authenticated League() load
        # failed" line above, which means cookies were present but rejected.
        logger.warning(
            "[espn-diag] no credentials resolved for dashboard load league_id=%s "
            "season=%s has_s2=%s has_swid=%s",
            league_id, season, bool(espn_s2), bool(swid),
        )
        raise access_denied
    return _authenticated_league_cached(season, league_id, espn_s2, swid)


_league_cached.cache_clear = lambda: clear_espn_league_caches()  # type: ignore[attr-defined]


def _league(season: int, league_id: str) -> League:
    return _league_cached(season, league_id)


def connect_league(
    season: int,
    league_id: str,
    *,
    swid: Optional[str] = None,
    espn_s2: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate and normalize a public or explicitly authenticated league."""
    return ESPNFantasyClient(swid=swid, espn_s2=espn_s2).get_league(league_id, season)


def espn_swid_owns_team(info: dict, swid: str) -> Optional[bool]:
    """Whether the SWID owns a team in the league, from a connect_league result.

    Returns None when the payload carries no owner data at all (fail-open:
    never block a reconnect on a missing field). Returns False only when
    owners are present and the SWID matches none of them -- i.e. this ESPN
    account is authenticated but is not a member of the league.
    """
    want = _normalize_swid(swid or "").lower()
    if not want:
        return None
    seen_any = False
    for t in (info or {}).get("teams") or []:
        owners = (t or {}).get("owners") or []
        if owners:
            seen_any = True
        for o in owners:
            if _normalize_swid(str(o)).lower() == want:
                return True
    return False if seen_any else None


def espn_member_views_ok(season: int, league_id: str, swid: str, espn_s2: str) -> Optional[bool]:
    """Whether ESPN grants the member-only views to these cookies.

    The light connect probe (mSettings+mTeam) can succeed for sessions ESPN
    will not grant the private views to (a non-member account, or a limited
    OneID guest session): same cookies, 200 on settings, 401 on rosters.
    Probing mRoster+mMatchup directly catches that before a reconnect
    redirects to a dashboard that is doomed to 403.

    Returns None on network errors (fail-open: the dashboard remains the
    backstop); True/False only on ESPN's definitive verdict.
    """
    swid = _normalize_swid(swid or "")
    espn_s2 = _clean_secret(espn_s2 or "")
    if not (swid and espn_s2):
        return None
    try:
        response = requests.get(
            ESPN_FFL_LEAGUE_URL.format(season=int(season), league_id=int(league_id)),
            params=(("view", "mRoster"), ("view", "mMatchup")),
            cookies={"SWID": swid, "espn_s2": espn_s2},
            headers=_ESPN_BROWSER_HEADERS,
            timeout=ESPN_REQUEST_TIMEOUT,
        )
    except requests.RequestException:
        return None
    if response.status_code in (401, 403):
        return False
    return True


@lru_cache(maxsize=1)
def _players_index_cached() -> Dict[str, Dict[str, Any]]:
    return load_players_index()


@lru_cache(maxsize=1)
def _espn_to_canon_cached() -> Dict[str, str]:
    return build_espn_to_canonical(_players_index_cached())


# Box scores change during live games, so they must NOT be cached for the
# whole process lifetime (the old @lru_cache served stale scores until redeploy).
# Use a short TTL instead.
_BOX_SCORE_TTL = 90  # seconds
_box_score_cache: Dict[Tuple[int, str, int], Tuple[float, Any]] = {}
_box_score_lock = threading.Lock()
# A build fetches box scores for every week (1-17), and each entry's
# BoxScore objects reference the league's full Team/roster graphs, so an
# uncapped cache pins several MB per (league, week) for the worker's
# whole life. 128 entries covers ~7 leagues' full seasons; beyond that
# the oldest weeks are evicted (they simply refetch on demand). This
# unbounded growth was part of the 2026-11-08 OOM restarts: ESPN league
# builds were the largest single RSS steps in the production logs.
_BOX_SCORE_CACHE_MAX = 128


def _store_box_scores(key, scores) -> None:
    with _box_score_lock:
        _box_score_cache[key] = (time.time(), scores)
        while len(_box_score_cache) > _BOX_SCORE_CACHE_MAX:
            oldest = min(_box_score_cache.items(), key=lambda kv: kv[1][0])[0]
            _box_score_cache.pop(oldest, None)


def _box_scores_cached(
    season: int, league_id: str, week: int, *, max_age: float | None = None,
):
    key = (int(season), str(league_id), int(week))
    now = time.time()
    with _box_score_lock:
        hit = _box_score_cache.get(key)
        effective_ttl = (
            _BOX_SCORE_TTL if max_age is None
            else min(_BOX_SCORE_TTL, max(0.0, float(max_age)))
        )
        if hit and (now - hit[0]) < effective_ttl:
            return hit[1]
    # Fetch outside the lock so a slow ESPN call doesn't block other keys.
    # espn-api's League.box_scores() intentionally substitutes the league's
    # *current* scoring and matchup periods whenever ``week`` is in the future.
    # That is useful for its historical-boxscore API, but is disastrous for a
    # season schedule: every future request returns today's opponent.  Issue the
    # same ESPN request ourselves so the requested scoring period is always
    # preserved and translate it to the enclosing matchup period (playoff
    # matchups may span more than one scoring period).
    lg = _league(season, league_id)
    scoring_period = int(week)
    matchup_period = scoring_period
    for period_id, scoring_periods in (getattr(lg.settings, "matchup_periods", None) or {}).items():
        if scoring_period in scoring_periods:
            matchup_period = int(period_id)
            break
    params = {"view": ["mMatchupScore", "mScoreboard"],
              "scoringPeriodId": scoring_period}
    filters = {"schedule": {"filterMatchupPeriodIds": {"value": [matchup_period]}}}
    data = lg.espn_request.league_get(
        params=params, headers={"x-fantasy-filter": json.dumps(filters)},
    )
    schedule = data.get("schedule") or []
    pro_schedule = lg._get_pro_schedule(scoring_period)
    positional_rankings = lg._get_positional_ratings(scoring_period)
    scores = []
    teams = {_safe_int(getattr(t, "team_id", None) or getattr(t, "id", None)): t
             for t in (lg.teams or [])}
    for raw in schedule:
        score = BoxScore(raw, pro_schedule, positional_rankings, scoring_period, int(season))
        score.home_team = teams.get(_safe_int(score.home_team), score.home_team)
        score.away_team = teams.get(_safe_int(score.away_team), score.away_team)
        winner = str(raw.get("winner") or "").upper()
        score._br_finalized = winner in {"HOME", "AWAY", "TIE"}
        raw_status = str(raw.get("status") or "").lower()
        has_live_totals = any("totalPointsLive" in (raw.get(side) or {})
                              for side in ("home", "away"))
        score._br_status = "live" if raw_status in {"in", "live", "in_progress"} or has_live_totals else (
            "final" if score._br_finalized else "scheduled"
        )
        scores.append(score)
    _store_box_scores(key, scores)
    return scores


@lru_cache(maxsize=16)
def _playoff_schedule_cached(season: int, league_id: str) -> List[Dict[str, Any]]:
    lg = _league(season, league_id)
    # mMatchupScore, NOT mMatchup: the mMatchup view's schedule entries
    # carry no playoffTierType at all (verified on real payloads --
    # league 252353, 2024/2025/2026: mMatchup entries have exactly
    # away/home/id/matchupPeriodId/winner), so a bracket filter keyed
    # on the tier silently never fired and every ESPN league fell back
    # to "all games after the regular season", sweeping the
    # consolation ladder into the winners bracket. mMatchupScore
    # serves the same schedule WITH the tier on every entry (NONE /
    # WINNERS_BRACKET / WINNERS_CONSOLATION_LADDER /
    # LOSERS_CONSOLATION_LADDER).
    data = lg.espn_request.league_get(params={"view": "mMatchupScore"})
    return data.get("schedule") or []


# ============================================================
# Public API
# ============================================================

def _normalize_league(lg: League, league_id: str, season: int) -> Dict[str, Any]:
    name = (
            getattr(getattr(lg, "settings", None), "name", None)
            or getattr(lg, "name", None)
            or "ESPN League"
    )
    return {
        "league_id": str(league_id),
        "season": int(season),
        "name": name,
    }


def get_league(season: int, league_id: str) -> Dict[str, Any]:
    return _normalize_league(_league(season, league_id), league_id, season)


def get_users(season: int, league_id: str) -> List[Dict[str, Any]]:
    lg = _league(season, league_id)
    _, swid = _espn_creds()
    swid = swid or ""

    out: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for t in lg.teams or []:
        team_name = getattr(t, "team_name", None) or getattr(t, "name", None)
        logo = getattr(t, "logo_url", None) or getattr(t, "logo", None)
        owners = getattr(t, "owners", None) or []

        for o in owners:
            oid = str(o.get("id") or "").strip()
            if not oid or oid in seen:
                continue
            seen.add(oid)

            display = (
                    o.get("displayName")
                    or o.get("firstName")
                    or f"User {oid}"
            )

            out.append({
                "avatar": logo,
                "display_name": display,
                "is_bot": False,
                "is_owner": (swid == oid) if swid else None,
                "league_id": str(league_id),
                "metadata": {"team_name": team_name} if team_name else {},
                "settings": None,
                "user_id": oid,
            })

    return out


def get_teams(season: int, league_id: str) -> List[Dict[str, Any]]:
    """Lightweight team list for the "which team is yours?" link picker.

    ESPN membership isn't tied to our identity, so linking an ESPN league means
    the user selects their team by hand; this returns the choices as
    ``{team_id, name}``. ``is_mine`` is set when the signed-in account's stored
    SWID owns the team (falling back to server-level cookies).
    """
    lg = _league(season, league_id)
    swid = ""
    try:
        from flask import has_request_context, session
        if has_request_context() and session.get("account_id"):
            from dashboard_services.accounts import get_espn_league_credentials
            stored = get_espn_league_credentials(session["account_id"], league_id, season) or {}
            swid = str(stored.get("swid") or "").strip()
    except Exception:
        swid = ""
    if not swid:
        _, env_swid = _espn_creds()
        swid = (env_swid or "").strip()
    from utils.scorezone_user import owner_id_variants
    swid_ids = owner_id_variants(swid)
    out: List[Dict[str, Any]] = []
    for t in lg.teams or []:
        tid = _safe_int(getattr(t, "team_id", None) or getattr(t, "id", None))
        if tid is None:
            continue
        name = getattr(t, "team_name", None) or getattr(t, "name", None) or f"Team {tid}"
        owners = getattr(t, "owners", None) or []
        owner_ids = {str(o.get("id") or "").strip() for o in owners if isinstance(o, dict)}
        out.append({
            "team_id": str(tid),
            "name": str(name),
            "is_mine": bool(swid_ids and owner_ids & swid_ids),
        })
    return out


def _espn_current_scoring_week(lg) -> int:
    """ESPN scoring period for the live roster / start-sit lineup."""
    for attr in ("current_week", "scoringPeriodId", "nfl_week"):
        try:
            week = int(getattr(lg, attr, None) or 0)
        except (TypeError, ValueError):
            week = 0
        if week > 0:
            return week
    return 0


def _ensure_current_week_roster(lg) -> None:
    """Reload mRoster for the current scoring period.

    ``League()`` fetches bulk ``mRoster`` without ``scoringPeriodId``. ESPN
    often omits or zeroes ``lineupSlotId`` on that payload (the same class of
    bug Yahoo already guards: bulk roster drops live lineup slots). Start/Sit
    then has an empty ``starters`` list and can only show the computed
    optimal lineup, which will not match the ESPN app.
    """
    week = _espn_current_scoring_week(lg)
    if week <= 0:
        return
    if getattr(lg, "_br_roster_week", None) == week:
        return
    loader = getattr(lg, "load_roster_week", None)
    if not callable(loader):
        return
    try:
        loader(week)
        setattr(lg, "_br_roster_week", week)
    except Exception:
        logger.debug("[espn] load_roster_week failed week=%s", week, exc_info=True)


def _raw_espn_lineup_slot_ids(lg, week: int) -> Dict[int, int]:
    """Map ESPN playerId → lineupSlotId from week-scoped mRoster JSON.

    Reads both the entry-level id and the nested ``playerPoolEntry`` copy so
    a 2026 payload shape still yields starters. Returns {} on any failure.
    """
    if week <= 0:
        return {}
    req = getattr(lg, "espn_request", None)
    if req is None or not hasattr(req, "league_get"):
        return {}
    try:
        data = req.league_get(params={"view": "mRoster", "scoringPeriodId": week})
    except Exception:
        logger.debug("[espn] raw mRoster lineup slots unavailable week=%s", week, exc_info=True)
        return {}
    if not isinstance(data, dict):
        return {}
    out: Dict[int, int] = {}
    for team in data.get("teams") or []:
        if not isinstance(team, dict):
            continue
        entries = ((team.get("roster") or {}).get("entries") or [])
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            pid = entry.get("playerId")
            ppe = entry.get("playerPoolEntry")
            if pid is None and isinstance(ppe, dict):
                pid = ppe.get("id") or (ppe.get("player") or {}).get("id")
            slot_id = entry.get("lineupSlotId")
            if slot_id is None and isinstance(ppe, dict):
                slot_id = ppe.get("lineupSlotId")
            try:
                pid_i = int(pid)
                slot_i = int(slot_id)
            except (TypeError, ValueError):
                continue
            out[pid_i] = slot_i
    return out


def _starters_look_undetected(players: List[str], starters: List[str]) -> bool:
    """True when ESPN gave us a roster but no usable starting lineup."""
    if not players:
        return False
    if not starters:
        return True
    # Everyone "starting" on a full roster means slots were missing/zeroed.
    return len(starters) >= len(players) and len(players) > 9


def _split_espn_roster_players(
        roster_players,
        espn_to_canon: Dict[str, str],
        slot_id_by_espn_pid: Optional[Dict[int, int]] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """Return (players, starters, reserve) using live ESPN lineup slots."""
    players: List[str] = []
    starters: List[str] = []
    reserve: List[str] = []
    slot_ids = slot_id_by_espn_pid or {}

    for p in roster_players or []:
        pid = getattr(p, "playerId", None)
        if pid is None:
            continue
        # Same D/ST + skill-player path as matchups -- negative ESPN defense
        # ids are never in the espnID crosswalk and must be team abbreviations.
        cp = resolve_espn_player_id(pid, espn_to_canon, player=p)
        if not cp:
            continue

        players.append(cp)
        slot = _espn_slot_name(p)
        if not _espn_slot_is_assigned(slot):
            try:
                pid_i = int(pid)
            except (TypeError, ValueError):
                pid_i = None
            if pid_i is not None and pid_i in slot_ids:
                slot = _espn_slot_label_from_id(slot_ids[pid_i])

        if _espn_is_reserve_slot(slot):
            reserve.append(cp)
        elif _espn_is_starter_slot(slot):
            starters.append(cp)

    return players, starters, reserve


def get_rosters(season: int, league_id: str) -> List[Dict[str, Any]]:
    lg = _league(season, league_id)
    _ensure_current_week_roster(lg)
    espn_to_canon = _espn_to_canon_cached()
    week = _espn_current_scoring_week(lg)
    slot_id_by_espn_pid: Optional[Dict[int, int]] = None

    rosters: List[Dict[str, Any]] = []

    for t in lg.teams or []:
        roster_id = _safe_int(getattr(t, "team_id", None))
        owners = getattr(t, "owners", None) or []
        owner_id = None
        if owners and isinstance(owners[0], dict):
            owner_id = str(owners[0].get("id") or "").strip() or None
        # Secondary owners (co-managers): keep their member ids so
        # per-owner notifications can reach a co-manager's device too --
        # the primary owner alone left co-managed teams unalertable.
        co_owners = [
            str(o.get("id") or "").strip()
            for o in owners[1:]
            if isinstance(o, dict) and str(o.get("id") or "").strip()
        ] or None
        team_name = getattr(t, "team_name", None) or getattr(t, "name", None)

        wins = _safe_int(getattr(t, "wins", None))
        losses = _safe_int(getattr(t, "losses", None))
        ties = _safe_int(getattr(t, "ties", None))
        streak = _streak_from_outcomes(getattr(t, "outcomes", None))

        fpts, fpts_dec = _split_points(getattr(t, "points_for", None))
        fpa, fpa_dec = _split_points(getattr(t, "points_against", None))

        players, starters, reserve = _split_espn_roster_players(
            getattr(t, "roster", None), espn_to_canon, slot_id_by_espn_pid,
        )
        if _starters_look_undetected(players, starters) and week:
            if slot_id_by_espn_pid is None:
                slot_id_by_espn_pid = _raw_espn_lineup_slot_ids(lg, week)
            if slot_id_by_espn_pid:
                players, starters, reserve = _split_espn_roster_players(
                    getattr(t, "roster", None), espn_to_canon, slot_id_by_espn_pid,
                )

        meta: Dict[str, Any] = {"record": f"{wins}-{losses}", "streak": streak}
        if team_name:
            meta["team_name"] = team_name

        # ESPN teams carry division_id / division_name when the league uses
        # divisions; surface them on roster.settings so standings can split.
        div_id = _safe_int(
            getattr(t, "division_id", None)
            or getattr(t, "divisionId", None)
        )
        div_name = getattr(t, "division_name", None) or getattr(t, "divisionName", None)
        settings: Dict[str, Any] = {
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "fpts": fpts,
            "fpts_decimal": fpts_dec,
            "fpts_against": fpa,
            "fpts_against_decimal": fpa_dec,
            "ppts": 0,
            "ppts_decimal": 0,
            "total_moves": 0,
            "waiver_budget_used": 0,
            "waiver_position": 0,
        }
        if div_id:
            settings["division"] = div_id
        if div_name:
            meta["division_name"] = str(div_name)

        rosters.append({
            "co_owners": co_owners,
            "keepers": None,
            "league_id": str(league_id),
            "metadata": meta,
            "owner_id": owner_id,
            "player_map": None,
            "players": players,
            "reserve": reserve,
            "roster_id": roster_id,
            "settings": settings,
            "starters": starters,
            "taxi": None,
        })

    return rosters


# Put this near the top of the module
STARTER_SLOT_ORDER = {
    "QB": 0,
    "RB": 1,
    "WR": 2,
    "TE": 3,
    "RB/WR/TE": 4,
    "FLEX": 4,  # some leagues label it this way
    "OP": 4,  # offensive player flex in some formats
    "K": 5,
    "D/ST": 6,
    "DST": 6,
    "DEF": 6,
}

# ESPN's common proTeamId -> abbrev mapping (covers modern NFL)
ESPN_PROTEAMID_TO_ABBR = {
    0: "FA",
    1: "ATL", 2: "BUF", 3: "CHI", 4: "CIN", 5: "CLE", 6: "DAL", 7: "DEN", 8: "DET",
    9: "GB", 10: "TEN", 11: "IND", 12: "KC", 13: "LV", 14: "LAR", 15: "MIA", 16: "MIN",
    17: "NE", 18: "NO", 19: "NYG", 20: "NYJ", 21: "PHI", 22: "ARI", 23: "PIT", 24: "LAC",
    25: "SF", 26: "SEA", 27: "TB", 28: "WAS", 29: "CAR", 30: "JAX",
    33: "BAL", 34: "HOU",
}


def _norm_slot(slot: Any) -> str:
    s = (str(slot or "").strip().upper())
    if s in ("D/ST", "D-ST", "DEFENSE"):
        return "D/ST"
    if s in ("DST",):
        return "DST"
    if s in ("FLEX", "RB/WR/TE", "RBWRTE"):
        return "RB/WR/TE"
    return s


def _slot_rank(slot: Any) -> int:
    return STARTER_SLOT_ORDER.get(_norm_slot(slot), 999)


def _dst_canonical_id(bp: Any, pid_raw: int) -> Optional[str]:
    """Map an ESPN D/ST player to a Sleeper-style team abbreviation (e.g. JAX).

    ESPN defenses use negative playerIds (``-16000 - proTeamId``). Roster and
    box-score objects may expose either a numeric ``proTeamId`` or a string
    ``proTeam`` abbreviation; accept both, then fall back to the -160xx math.
    """
    pro_raw = None
    if bp is not None:
        pro_raw = (
            getattr(bp, "proTeamId", None)
            or getattr(bp, "pro_team_id", None)
            or getattr(bp, "proTeam", None)
        )

    # String abbreviations from espn-api (e.g. "JAX", "WSH") are usable as-is.
    if isinstance(pro_raw, str):
        abbr = pro_raw.strip().upper()
        if abbr == "WSH":
            abbr = "WAS"
        if abbr and abbr != "FA" and abbr in ESPN_PROTEAMID_TO_ABBR.values():
            return abbr
        pro_raw = None

    pro_id = pro_raw
    # Fallback: derive from ESPN -1600x convention
    if pro_id is None and isinstance(pid_raw, int) and pid_raw < 0:
        pro_id = abs(pid_raw) - 16000  # -16009 -> 9

    try:
        pro_id = int(pro_id) if pro_id is not None else None
    except Exception:
        pro_id = None

    abbr = ESPN_PROTEAMID_TO_ABBR.get(pro_id) if pro_id is not None else None
    if not abbr or abbr == "FA":
        return None
    return abbr


def resolve_espn_player_id(
        espn_pid: Any,
        espn_to_canon: Dict[str, str],
        player: Any = None,
) -> Optional[str]:
    """Canonical sleeper/team id for an ESPN playerId (skill players + D/ST)."""
    if espn_pid is None:
        return None
    try:
        pid_int = int(espn_pid)
    except Exception:
        pid_int = None

    if pid_int is not None and pid_int < 0:
        return _dst_canonical_id(player, pid_int)
    return canon_pid(str(espn_pid), espn_to_canon)


def get_matchups(
    season: int, league_id: str, week: int, *, cache_ttl: float | None = None,
) -> List[Dict[str, Any]]:
    espn_to_canon = _espn_to_canon_cached()
    if cache_ttl is None:
        # Keep the ordinary call signature compatible with tests and callers
        # that replace the long-standing three-argument cache helper.
        box_scores = _box_scores_cached(season, league_id, week)
    else:
        box_scores = _box_scores_cached(
            season, league_id, week, max_age=cache_ttl,
        )

    out: List[Dict[str, Any]] = []
    matchup_id = 0

    for bs in box_scores:
        home = getattr(bs, "home_team", None)
        away = getattr(bs, "away_team", None)
        if not home or not away:
            continue  # bye week

        matchup_id += 1

        def build_side(team, lineup, score, projected):
            players: List[str] = []
            players_points: Dict[str, float] = {}

            starter_entries: List[Tuple[int, int, str, float]] = []
            # (rank, original_index, pid, pts) so ties preserve lineup order

            for i, bp in enumerate(lineup or []):
                pid_raw = getattr(bp, "playerId", None) or getattr(bp, "player_id", None)
                if pid_raw is None:
                    continue

                cp = resolve_espn_player_id(pid_raw, espn_to_canon, player=bp)
                if not cp:
                    continue

                pts = safe_float(getattr(bp, "points", None))
                slot = _espn_slot_name(bp)

                players.append(cp)
                players_points[cp] = pts

                if _espn_is_starter_slot(slot):
                    starter_entries.append((_slot_rank(slot), i, cp, pts))

            starter_entries.sort(key=lambda t: (t[0], t[1]))
            starters = [cp for _, _, cp, _ in starter_entries]
            starters_points = [pts for _, _, _, pts in starter_entries]

            return {
                "points": safe_float(score),
                "players": players,
                "roster_id": _safe_int(getattr(team, "team_id", None) or getattr(team, "id", None)),
                "custom_points": None,
                "matchup_id": matchup_id,
                "starters": starters,
                "starters_points": starters_points,
                "players_points": players_points,
                "projected_points": safe_float(projected) if projected is not None and projected >= 0 else None,
                "status": getattr(bs, "_br_status", None),
                "finalized": bool(getattr(bs, "_br_finalized", False)),
            }

        out.append(build_side(home, getattr(bs, "home_lineup", None), getattr(bs, "home_score", None), getattr(bs, "home_projected", None)))
        out.append(build_side(away, getattr(bs, "away_lineup", None), getattr(bs, "away_score", None), getattr(bs, "away_projected", None)))

    return out


def espn_get_bracket_like(
        league_id: str,
        season: int,
        kind: str,
) -> List[Dict[str, Any]]:
    """Sleeper-shaped bracket from ESPN's schedule (mMatchupScore).

    ESPN tags every playoff game with playoffTierType: WINNERS_BRACKET
    for the championship bracket, WINNERS_CONSOLATION_LADDER for the
    placement games between bracket losers (3rd Place, ...), and
    LOSERS_BRACKET / LOSERS_CONSOLATION_LADDER for the consolation
    ladder the non-qualifiers play. The winners bracket is built from
    the WINNERS_BRACKET games alone -- the earlier version of this
    function read the schedule from the mMatchup view, whose entries
    carry no tier at all, so its tier filter never fired and the
    matchup-period fallback swept the whole league (consolation ladder
    included) into a single "Finals" round.

    ESPN materializes each round only once the previous one finishes,
    so mid-playoffs only the early rounds exist in the schedule. The
    served games are therefore completed against the seeded field
    (utils.standings.complete_bracket_with_games): real games keep
    their teams and winners, unposted rounds project with Winner-of
    links, and the byes come from the field size -- the same bracket
    shape every other platform serves.
    """
    schedule = _playoff_schedule_cached(season, league_id)
    kind = kind.lower()

    try:
        _lg = _league(season, league_id)
        _settings = getattr(_lg, "settings", None)
    except Exception:
        _lg = None
        _settings = None
    _reg_season_count = _safe_int(getattr(_settings, "reg_season_count", None))
    _playoff_team_count = _safe_int(getattr(_settings, "playoff_team_count", None))

    # The field in ESPN's own seed order: each team's playoffSeed is
    # its final regular-season rank, and the winners bracket is the
    # top playoff_team_count of them.
    _seed_ids: List[int] = []
    try:
        _seeded = []
        for _t in (getattr(_lg, "teams", None) or []):
            _tid = _safe_int(getattr(_t, "team_id", None)
                             or getattr(_t, "id", None))
            _seed = _safe_int(getattr(_t, "standing", None))
            if _tid is not None and _seed:
                _seeded.append((_seed, _tid))
        _seed_ids = [tid for _, tid in sorted(_seeded)]
    except Exception:
        _seed_ids = []
    _field = _seed_ids[:_playoff_team_count] \
        if _playoff_team_count and _playoff_team_count >= 2 else []

    def _tier(g):
        return str(g.get("playoffTierType") or "").upper()

    _tiered = any(_tier(g) for g in schedule)

    def _family(g):
        """winners / placement / losers / None (regular season)."""
        t = _tier(g)
        if not t or t == "NONE":
            return None
        if "CONSOLATION" in t or "LOSERS" in t:
            return "placement" if "WINNERS" in t else "losers"
        if "WINNERS" in t:
            return "winners"
        return None

    def _winner_loser(g):
        """Extract (winner, loser) team IDs from ESPN matchup data."""
        h, a = g["home"], g["away"]
        t1 = _safe_int(h.get("teamId"))
        t2 = _safe_int(a.get("teamId"))
        # Prefer ESPN's explicit winner field when present.
        winner = str(g.get("winner") or "").upper()
        if winner == "HOME":
            return t1, t2
        if winner == "AWAY":
            return t2, t1
        if winner == "TIE":
            return None, None
        if winner:
            # UNDECIDED / NONE_YET: the game is not final, however the
            # live points stand. Do NOT fall back to comparing points
            # (a two-week round in progress would crown its leader).
            return None, None
        # No winner field at all (older payloads): compare total
        # points for completed games.
        try:
            h_pts = float(h.get("totalPoints") or 0)
            a_pts = float(a.get("totalPoints") or 0)
        except (TypeError, ValueError):
            return None, None
        if h_pts == 0 and a_pts == 0:
            return None, None  # not played yet
        if h_pts > a_pts:
            return t1, t2
        if a_pts > h_pts:
            return t2, t1
        return None, None  # tie

    def _matches(games):
        """Schedule games -> Sleeper-shaped matches, rounds numbered
        by the family's own matchup periods in order."""
        periods = sorted({_safe_int(g.get("matchupPeriodId")) for g in games})
        rmap = {mp: i + 1 for i, mp in enumerate(periods)}
        out = []
        for g in games:
            h, a = g["home"], g["away"]
            w, l = _winner_loser(g)
            out.append({
                "r": rmap.get(_safe_int(g.get("matchupPeriodId")), 1),
                "m": _safe_int(g.get("id")),
                "t1": _safe_int(h.get("teamId")),
                "t2": _safe_int(a.get("teamId")),
                "t1_from": None,
                "t2_from": None,
                "w": w,
                "l": l,
            })
        return sorted(out, key=lambda x: (x["r"], x["m"]))

    def _wire_links(matches, link_key):
        """Fill t1_from/t2_from by team matching: a team appearing in
        round r+1 whose previous-round match records it under
        ``link_key`` ("w" for advancement, "l" for placement games)
        is fed by that match. Exact -- ESPN posts a round only once
        its participants are set, so the recorded w/l of the earlier
        round names the feeder unambiguously."""
        by_round: Dict[int, list] = {}
        for m in matches:
            by_round.setdefault(m["r"], []).append(m)
        for m in matches:
            prev = by_round.get(m["r"] - 1, [])
            if not prev:
                continue
            for side in ("t1", "t2"):
                rid = m.get(side)
                if rid is None:
                    continue
                for pm in prev:
                    if pm.get(link_key) is not None \
                            and _safe_int(pm.get(link_key)) == rid:
                        m[f"{side}_from"] = {link_key: pm["m"]}
                        break
        return matches

    playable = [g for g in schedule if g.get("home") and g.get("away")
                and _safe_int((g.get("home") or {}).get("teamId"))
                and _safe_int((g.get("away") or {}).get("teamId"))]

    if not _tiered:
        # No tier anywhere in the payload (pre-mMatchupScore seasons):
        # playoff games are the matchup periods after the regular
        # season. Without tiers the consolation games cannot be told
        # apart, so only the winners bracket gets the fallback, as
        # before.
        if not _reg_season_count or kind != "winners":
            return []
        games = [g for g in playable
                 if _safe_int(g.get("matchupPeriodId")) > _reg_season_count]
        return _matches(games)

    if kind == "losers":
        return _wire_links(
            _matches([g for g in playable if _family(g) == "losers"]), "w")

    win_matches = _matches([g for g in playable if _family(g) == "winners"])
    if not win_matches:
        return []

    placement = _matches([g for g in playable if _family(g) == "placement"])
    if placement:
        # Placement rounds share the winners bracket's periods:
        # renumber them onto the winners round numbering.
        _win_periods = sorted({_safe_int(g.get("matchupPeriodId"))
                               for g in playable if _family(g) == "winners"})
        _place_periods = sorted({_safe_int(g.get("matchupPeriodId"))
                                 for g in playable if _family(g) == "placement"})
        _pmap = {}
        for mp in _place_periods:
            _pmap[mp] = (_win_periods.index(mp) + 1) if mp in _win_periods \
                else len(_win_periods) + _place_periods.index(mp) + 1
        _period_by_match = {_safe_int(g.get("id")): _safe_int(g.get("matchupPeriodId"))
                            for g in playable if _family(g) == "placement"}
        for pm in placement:
            pm["r"] = _pmap.get(_period_by_match.get(pm["m"]), pm["r"])

    def _finish_placement(base_matches, base_max_m):
        """Wire placement games against the matches they render
        beside (their m ids must reference THAT set), renumber their
        own m above it, and stamp the overall placement on every
        DECISIVE consolation game.

        Every consolation-ladder game is marked ``placement_family``
        so bracket consumers (postseason_card_info, bracket_next_step,
        the matchup preview) never count one as a main-path round --
        the unstamped 5th Place game used to count as one, which made
        a multi-game last round unidentifiable as a final and left
        its teams reading "Round 3". Decisive games (no later
        placement game is fed by them) also get ``p``: the overall
        place their winner takes, derived from the ladder structure
        alone -- where the game's teams entered the ladder (the
        winners round whose losers feed it, or the placement round
        whose winners / losers feed it), never a league or team name.
        Non-decisive games (their winner / loser plays on in the
        ladder) stamp no place: they decide nothing yet.
        """
        if not placement:
            return []
        for _i, pm in enumerate(placement):
            pm["m"] = base_max_m + 1 + _i
            pm["placement_family"] = True
        all_matches = list(base_matches) + list(placement)
        by_m = {m["m"]: m for m in all_matches}
        base_ids = {m["m"] for m in base_matches}
        # Wire each side to the previous-round match (winners OR
        # placement) that recorded this team as its winner / loser.
        for pm in placement:
            for side in ("t1", "t2"):
                rid = pm.get(side)
                if rid is None:
                    continue
                for cand in all_matches:
                    if cand["r"] != pm["r"] - 1:
                        continue
                    if cand.get("w") is not None \
                            and _safe_int(cand.get("w")) == rid:
                        pm[f"{side}_from"] = {"w": cand["m"]}
                        break
                    if cand.get("l") is not None \
                            and _safe_int(cand.get("l")) == rid:
                        pm[f"{side}_from"] = {"l": cand["m"]}
                        break
        # A placement game another placement game feeds off is not
        # decisive: its teams play on in the ladder.
        referenced = set()
        for pm in placement:
            for side in ("t1", "t2"):
                spec = pm.get(f"{side}_from")
                if isinstance(spec, dict):
                    for _k in ("w", "l"):
                        if spec.get(_k) is not None:
                            referenced.add(spec[_k])
        total_win_rounds = max(m["r"] for m in base_matches)
        entry_cache: dict = {}

        def _entry_place(pm):
            """Best overall place this game's teams can still take,
            from the ladder structure, or None when underivable."""
            mid = pm["m"]
            if mid in entry_cache:
                return entry_cache[mid]
            entry_cache[mid] = None  # cycle guard
            specs = []
            for side in ("t1", "t2"):
                spec = pm.get(f"{side}_from")
                if not (isinstance(spec, dict) and spec):
                    return None
                key = "w" if spec.get("w") is not None else "l"
                src = by_m.get(spec.get(key))
                if src is None:
                    return None
                specs.append((key, src))
            if len(specs) != 2:
                return None
            (k1, s1), (k2, s2) = specs
            if k1 != k2:
                return None
            val = None
            if s1["m"] in base_ids and s2["m"] in base_ids:
                if k1 != "l":
                    return None
                # Fed by the losers of winners round Rw: those teams
                # fill the places from 2 ** (total - Rw) + 1 down --
                # semifinal losers (Rw = total - 1) play for 3rd,
                # quarterfinal losers in an 8-team field for 5th.
                if s1["r"] != s2["r"]:
                    return None
                val = 2 ** (total_win_rounds - int(s1["r"])) + 1
            elif k1 == "w":
                # Winners of earlier placement games keep the best
                # place they entered that round playing for.
                e1, e2 = _entry_place(s1), _entry_place(s2)
                val = e1 if e1 is not None and e1 == e2 else None
            else:
                # Losers of earlier placement games: every winner of
                # that placement round finishes ahead of them.
                e1, e2 = _entry_place(s1), _entry_place(s2)
                if e1 is not None and e1 == e2:
                    ahead = sum(1 for m in placement
                                if m["r"] == s1["r"]
                                and _entry_place(m) == e1)
                    val = e1 + ahead
            entry_cache[mid] = val
            return val

        for pm in placement:
            if pm["m"] in referenced:
                continue
            place = _entry_place(pm)
            if place and place > 1:
                pm["p"] = place
        return placement

    if _field:
        from utils.standings import complete_bracket_with_games
        merged = complete_bracket_with_games(_field, win_matches)
        if merged is not None:
            if placement:
                # A served placement game replaces the scaffold's
                # projected placement match; otherwise an eight-plus
                # team field would render the 3rd-place game twice.
                merged = [m for m in merged if not m.get("p")]
            _max_m = max(m["m"] for m in merged)
            return sorted(merged + _finish_placement(merged, _max_m),
                          key=lambda x: (x["r"], x["m"]))
    _wire_links(win_matches, "w")
    _max_m = max(m["m"] for m in win_matches)
    return sorted(win_matches + _finish_placement(win_matches, _max_m),
                  key=lambda x: (x["r"], x["m"]))


@lru_cache(maxsize=32)
def _all_transactions_cached(season: int, league_id: str) -> Dict[int, List[Dict[str, Any]]]:
    """
    Fetch all transactions for a season from ESPN's mTransactions2 view and
    return them keyed by scoring-period (week) number.

    Cached per season+league so the 18 per-week calls in build_week_activity
    only hit the ESPN API once.
    """
    try:
        lg = _league(season, league_id)
        data = lg.espn_request.league_get(params={"view": "mTransactions2"})
    except Exception as exc:
        print(f"[ESPN] _all_transactions_cached failed: {exc}")
        return {}

    raw_txs = data.get("transactions") or []
    espn_to_canon = _espn_to_canon_cached()

    _TYPE_MAP = {
        "WAIVER": "waiver",
        "WAIVER_RESOLUTION": "waiver",
        "FREE_AGENT": "free_agent",
        "TRADE_ACCEPT": "trade",
        "TRADE_ACCEPTED": "trade",
    }

    by_week: Dict[int, List[Dict[str, Any]]] = {}

    for tx in raw_txs:
        tx_type_raw = (tx.get("type") or "").upper()
        tx_type = _TYPE_MAP.get(tx_type_raw)
        if not tx_type:
            continue

        # Only fully-executed transactions
        exec_type = (tx.get("executionType") or "").upper()
        if exec_type not in ("EXECUTE", "EXECUTED", "PROCESS"):
            continue

        scoring_period = int(tx.get("scoringPeriodId") or 0)
        process_ms = tx.get("processDate") or tx.get("proposedDate") or 0

        adds: Dict[str, int] = {}
        drops: Dict[str, int] = {}
        roster_ids: set = set()

        for item in tx.get("items") or []:
            item_type = (item.get("type") or "").upper()
            player_id = item.get("playerId")
            from_team = item.get("fromTeamId")
            to_team = item.get("toTeamId")

            if not player_id or int(player_id) <= 0:
                continue

            cp = canon_pid(str(player_id), espn_to_canon)
            if not cp:
                continue

            if item_type in ("ADDED", "WAIVER_ADDED", "PICKED_UP"):
                if to_team:
                    adds[cp] = int(to_team)
                    roster_ids.add(int(to_team))
            elif item_type in ("DROPPED", "WAIVER_DROPPED"):
                if from_team:
                    drops[cp] = int(from_team)
                    roster_ids.add(int(from_team))
            elif item_type == "TRADED_TO":
                if to_team:
                    adds[cp] = int(to_team)
                    roster_ids.add(int(to_team))
            elif item_type == "TRADED_FROM":
                if from_team:
                    drops[cp] = int(from_team)
                    roster_ids.add(int(from_team))

        if not adds and not drops:
            continue

        entry = {
            "type": tx_type,
            "adds": adds or None,
            "drops": drops or None,
            "roster_ids": sorted(roster_ids),
            "draft_picks": [],
            "status": "complete",
            "created": int(process_ms),
            "status_updated": int(process_ms),
            "leg": scoring_period,
            "transaction_id": str(tx.get("id") or ""),
            "consenter_ids": [],
            "metadata": {},
        }

        by_week.setdefault(scoring_period, []).append(entry)

    return by_week


def get_transactions(season: int, league_id: str, week: int) -> List[Dict[str, Any]]:
    """Return transactions for a specific week, fetching the full season once."""
    return _all_transactions_cached(season, league_id).get(week, [])


_draft_meta_cache: Dict[Tuple[int, str], Tuple[float, Tuple[Optional[int], Optional[bool]]]] = {}
_draft_meta_lock = threading.Lock()
_DRAFT_META_TTL = 300  # 5 minutes -- the scheduled draft date barely changes.


def clear_espn_league_caches(league_id: Optional[str] = None, season: Optional[int] = None,
                             weeks: Optional[Iterable[int]] = None) -> None:
    """Drop cached ESPN League / draft-meta objects so the next fetch is live.

    Call from refresh-league / full page refresh after a draft completes so Teams
    pick up ESPN roster assignments instead of empty pre-draft shells.

    When ``league_id`` (and optionally ``season``) is provided, only that
    league's entries are evicted -- switching leagues used to wipe every ESPN
    cache on the worker and force a cold rebuild of unrelated leagues.

    ``weeks`` (Phase 1 incremental refresh): when given, box-score entries
    are evicted only for those weeks -- the weeks a rebuild will actually
    re-fetch. Finalized weeks are reused from the ctx stash, so evicting
    their box scores buys nothing. League / globals / draft-meta entries
    are still evicted in full: the rebuild re-fetches the league core.
    """
    with _public_league_lock:
        if league_id is None:
            _public_league_cache.clear()
            _anon_denied_until.clear()
        else:
            lid = str(league_id)
            drop = [
                key for key in _public_league_cache
                if str(key[1]) == lid and (season is None or int(key[0]) == int(season))
            ]
            for key in drop:
                _public_league_cache.pop(key, None)
            # Keep _anon_denied_until. It is an access-mode hint ("this room is
            # private"), not roster data. Switching leagues used to wipe it and
            # force another doomed anonymous ESPN round-trip on the next load.
    with _auth_league_lock:
        if league_id is None:
            _auth_league_cache.clear()
            _auth_denied_until.clear()
        else:
            lid = str(league_id)
            drop = [
                key for key in _auth_league_cache
                if str(key[1]) == lid and (season is None or int(key[0]) == int(season))
            ]
            for key in drop:
                _auth_league_cache.pop(key, None)
            # Keep _auth_denied_until on a targeted clear, mirroring
            # _anon_denied_until: it is an access-mode hint ("these cookies
            # can't read this league"), not roster data, and a reconnect
            # supplies fresh cookies under a new fingerprint that bypasses it.
    with _league_globals_lock:
        if league_id is None:
            _league_globals_cache.clear()
        else:
            lid = str(league_id)
            drop = [
                key for key in _league_globals_cache
                if str(key[1]) == lid and (season is None or int(key[0]) == int(season))
            ]
            for key in drop:
                _league_globals_cache.pop(key, None)
    with _draft_meta_lock:
        if league_id is None:
            _draft_meta_cache.clear()
        else:
            lid = str(league_id)
            drop = [
                key for key in _draft_meta_cache
                if str(key[1]) == lid and (season is None or int(key[0]) == int(season))
            ]
            for key in drop:
                _draft_meta_cache.pop(key, None)
    # Box scores are week-scoped; drop matching league entries so live scores
    # still refresh without nuking every other league on the worker.
    with _box_score_lock:
        if league_id is None:
            _box_score_cache.clear()
        else:
            lid = str(league_id)
            week_set = None if weeks is None else {int(w) for w in weeks}
            drop = [
                key for key in _box_score_cache
                if str(key[1]) == lid and (season is None or int(key[0]) == int(season))
                and (week_set is None or int(key[2]) in week_set)
            ]
            for key in drop:
                _box_score_cache.pop(key, None)
    try:
        if league_id is None:
            _playoff_schedule_cached.cache_clear()
    except Exception:
        pass


def _espn_draft_meta(season: int, league_id: str) -> Tuple[Optional[int], Optional[bool], Optional[str]]:
    """Return (scheduled_draft_date_ms, drafted_bool, draft_type) from ESPN.

    ESPN carries the scheduled draft time at settings.draftSettings.date (epoch
    ms) and whether it has happened at draftDetail.drafted. Reading these lets the
    dashboard show a real pre-draft countdown instead of assuming the draft is
    already done. Cached briefly so the 30s countdown poll doesn't hammer ESPN.

    ``draft_type`` is ``\"auction\"`` or ``\"snake\"`` when detectable, else None.
    """
    key = (int(season), str(league_id))
    now = time.time()
    with _draft_meta_lock:
        hit = _draft_meta_cache.get(key)
        if hit and (now - hit[0]) < _DRAFT_META_TTL:
            val = hit[1]
            # Back-compat: older cache tuples were length 2.
            if isinstance(val, tuple) and len(val) == 2:
                return val[0], val[1], None
            if isinstance(val, tuple) and len(val) >= 3:
                return val[0], val[1], val[2]
    try:
        lg = _league(season, league_id)
        data = lg.espn_request.league_get(params={"view": "mSettings"})
    except Exception as e:
        print(f"[espn] draft meta fetch failed: {e}")
        # Auth denials must still flag the connection even though this helper
        # swallows the error (the banner on league pages reads the flag).
        if _is_espn_access_denied(e):
            try:
                from flask import has_request_context, session
                _acct = session.get("account_id") if has_request_context() else None
                _accts = [int(_acct)] if _acct else []
                if not _accts:
                    from dashboard_services.accounts import account_ids_for_league
                    _accts = account_ids_for_league(
                        "espn", str(league_id), int(season),
                    )
                if _accts:
                    from dashboard_services.accounts import mark_espn_connection_status
                    for _aid in _accts:
                        mark_espn_connection_status(
                            int(_aid), str(league_id), int(season),
                            "reauth_required", "espn_auth_rejected",
                        )
            except Exception:
                pass
        return None, None, None
    date_ms: Optional[int] = None
    drafted: Optional[bool] = None
    draft_type: Optional[str] = None
    if isinstance(data, dict):
        try:
            _ds = ((data.get("settings") or {}).get("draftSettings") or {})
            _d = _ds.get("date") if isinstance(_ds, dict) else None
            date_ms = int(_d) if _d else None
            if isinstance(_ds, dict):
                from utils.league_format import is_auction_draft
                if is_auction_draft(league={"settings": {"draftSettings": _ds}}):
                    draft_type = "auction"
                else:
                    raw = str(_ds.get("type") or _ds.get("draftType") or "").strip().lower()
                    if raw:
                        draft_type = "auction" if "auction" in raw else "snake"
        except (TypeError, ValueError):
            date_ms = None
        _dd = data.get("draftDetail")
        if isinstance(_dd, dict) and "drafted" in _dd:
            drafted = bool(_dd.get("drafted"))
    with _draft_meta_lock:
        _draft_meta_cache[key] = (now, (date_ms, drafted, draft_type))
    return date_ms, drafted, draft_type


def get_drafts(season: int, league_id: str) -> List[Dict[str, Any]]:
    """Return a single draft record for the league.

    Uses ESPN's real scheduled draft date + drafted flag when available, so an
    upcoming ESPN draft counts down correctly and a completed one reads as done.
    Falls back to a conservative Aug-1 "complete" record when ESPN doesn't report
    a date, preserving has_draft_ended() behavior for historical seasons.
    """
    from datetime import datetime
    date_ms, drafted, draft_type = _espn_draft_meta(season, league_id)
    dtype = draft_type or "snake"
    if date_ms:
        if drafted is None:
            # A missing drafted flag is not "done". Inferring complete from a
            # past date marked postponed / stale-date leagues as already drafted.
            drafted = False
        return [{
            "draft_id": f"espn_{league_id}_{season}",
            "league_id": str(league_id),
            "season": int(season),
            "season_type": "regular",
            "start_time": date_ms,
            "status": "complete" if drafted else "pre_draft",
            "type": dtype,
        }]
    # Fallback: no date from ESPN -- treat as a completed draft (Aug 1) so
    # has_draft_ended() and historical seasons behave as before.
    start_ts_ms = int(datetime(int(season), 8, 1).timestamp() * 1000)
    return [{
        "draft_id": f"espn_{league_id}_{season}",
        "league_id": str(league_id),
        "season": int(season),
        "season_type": "regular",
        "start_time": start_ts_ms,
        "status": "complete",
        "type": dtype,
    }]


def iter_draft_picks(season: int, league_id: str) -> List[Any]:
    """Raw ESPN draft picks (objects or dicts) for keeper-round detection.

    Prefers ``League.draft`` from espn_api; falls back to the ``mDraftDetail``
    view so a completed draft still yields player→round even when the helper
    list is empty.
    """
    try:
        lg = _league(int(season), str(league_id))
    except Exception as e:
        print(f"[espn] draft picks fetch failed: {e}")
        return []
    picks = list(getattr(lg, "draft", None) or [])
    if picks:
        return picks
    try:
        data = lg.espn_request.league_get(params={"view": "mDraftDetail"})
    except Exception as e:
        print(f"[espn] mDraftDetail fetch failed: {e}")
        return []
    if not isinstance(data, dict):
        return []
    return list(((data.get("draftDetail") or {}).get("picks") or []))


# ESPN slot name -> Sleeper roster position
_ESPN_SLOT_TO_SLEEPER: Dict[str, str] = {
    "QB": "QB", "RB": "RB", "WR": "WR", "TE": "TE",
    "FLEX": "FLEX", "RB/WR/TE": "FLEX", "RB/WR": "RB_WR", "WR/TE": "WR_TE",
    "OP": "SUPER_FLEX",
    "K": "K",
    "D/ST": "DEF", "DST": "DEF", "DEF": "DEF", "D-ST": "DEF",
    "BE": "BN", "BENCH": "BN",
    "IR": "IR",
}

# ESPN mSettings scoringItems statId -> the provider-agnostic keys consumed by
# score_stats, projections, Player Modal and Draft Room. ESPN's canonical
# reception scoring item is statId 53 ("Each reception"), not the league's
# coarse scoring_type label.
_ESPN_SCORING_STAT_KEYS: Dict[int, str] = {
    0: "pass_att", 1: "pass_cmp", 2: "pass_inc",
    3: "pass_yd", 4: "pass_td", 19: "pass_2pt", 20: "pass_int",
    23: "rush_att", 24: "rush_yd", 25: "rush_td", 26: "rush_2pt",
    42: "rec_yd", 43: "rec_td", 44: "rec_2pt", 53: "rec", 58: "rec_tgt",
    68: "fum", 72: "fum_lost",
    74: "fgm_50p", 77: "fgm_40_49", 80: "fgm_0_39", 83: "fgm",
    76: "fgmiss_50p", 79: "fgmiss_40_49", 82: "fgmiss_0_39", 85: "fgmiss",
    86: "xpm", 88: "xpmiss",
    89: "pts_allow_0", 90: "pts_allow_1_6", 91: "pts_allow_7_13",
    92: "pts_allow_14_17", 121: "pts_allow_18_21", 122: "pts_allow_22_27",
    123: "pts_allow_28_34", 124: "pts_allow_35_45", 125: "pts_allow_46p",
    95: "int", 96: "fum_rec", 97: "blk_kick", 98: "safe", 99: "sack",
    105: "def_st_td", 106: "fum_forced",
    211: "pass_fd", 212: "rush_fd", 213: "rec_fd",
}


# pointsOverrides keys are ESPN position ids (0=QB, 2=RB, 4=WR, 6=TE, 16=D/ST).
# They are exceptions for that position, not the league-wide rate. Key "16" is
# D/ST -- a PPR league commonly publishes points=1 with {"16": 0} because
# defenses don't catch passes. Treating that override as the league rec rate
# made start/sit (and every other projection consumer) show standard scoring.
_ESPN_SKILL_POS_OVERRIDE_IDS = ("0", "2", "4", "6")
_ESPN_NON_SKILL_POS_OVERRIDE_IDS = frozenset({"16", "17", "18", "19"})
_ESPN_REC_STAT_IDS = frozenset({53, 41})  # 53 = each reception; 41 = receptions
_ESPN_TE_POS_ID = "6"


def _espn_scoring_item_points(item: dict):
    """League-wide points rate. Keep explicit zeroes; ignore D/ST overrides."""
    if not isinstance(item, dict):
        return None
    if item.get("points") is not None:
        return item.get("points")
    raw_overrides = item.get("pointsOverrides") or {}
    if not isinstance(raw_overrides, dict):
        return None
    overrides = {str(k): v for k, v in raw_overrides.items()}
    for pid in _ESPN_SKILL_POS_OVERRIDE_IDS:
        if pid in overrides and overrides[pid] is not None:
            return overrides[pid]
    for key, value in overrides.items():
        if key in _ESPN_NON_SKILL_POS_OVERRIDE_IDS:
            continue
        if value is not None:
            return value
    return None


def _espn_te_reception_premium(scoring_items: List[dict]) -> float:
    """TE-premium from a TE-position reception override above the league rec rate."""
    bonus = 0.0
    for item in scoring_items or []:
        if not isinstance(item, dict) or _espn_is_threshold_bonus(item):
            continue
        try:
            stat_id = int(item.get("statId"))
        except (TypeError, ValueError):
            continue
        if stat_id not in _ESPN_REC_STAT_IDS:
            continue
        overrides = item.get("pointsOverrides") or {}
        if not isinstance(overrides, dict):
            continue
        te_val = overrides.get(_ESPN_TE_POS_ID)
        if te_val is None:
            te_val = overrides.get(6)
        if te_val is None:
            continue
        base = _espn_scoring_item_points(item)
        try:
            extra = float(te_val) - float(base or 0)
        except (TypeError, ValueError):
            continue
        if extra > bonus:
            bonus = extra
    return bonus


# Passing / rushing / receiving yards (and receptions) publish both a per-unit
# rate and a 300-yard / 9-catch extra under the same statId. DST points-allowed
# and FG distance buckets also use rangeStart/rangeEnd -- those *are* the rates.
_ESPN_MILESTONE_RATE_STAT_IDS = frozenset({3, 24, 42, 53, 41})


def _espn_is_threshold_bonus(item: dict) -> bool:
    """True for 300-yard / catch extras that must not replace per-stat rates."""
    if not isinstance(item, dict):
        return False
    try:
        stat_id = int(item.get("statId"))
    except (TypeError, ValueError):
        stat_id = None
    ranged = item.get("rangeStart") is not None or item.get("rangeEnd") is not None
    if stat_id in _ESPN_MILESTONE_RATE_STAT_IDS and (
        item.get("isBonus") is True or ranged
    ):
        return True
    if item.get("isBonus") is True and not ranged:
        return True
    return False


def normalize_espn_scoring_items(scoring_items: List[dict]) -> Dict[str, float]:
    """Normalize raw ESPN mSettings scoringItems into the shared scoring shape."""
    from utils.league_scoring import assign_scoring_rate

    normalized: Dict[str, float] = {}
    rec_fallback = None
    for item in scoring_items or []:
        if not isinstance(item, dict) or _espn_is_threshold_bonus(item):
            continue
        try:
            stat_id = int(item.get("statId"))
        except (TypeError, ValueError):
            continue
        key = _ESPN_SCORING_STAT_KEYS.get(stat_id)
        value = _espn_scoring_item_points(item)
        if stat_id == 41 and value is not None:
            rec_fallback = value
        if key is None or value is None:
            continue
        try:
            assign_scoring_rate(normalized, key, float(value))
        except (TypeError, ValueError):
            continue
    # statId 41 ("Receptions") is the same rate as 53 ("Each reception") on some
    # league templates. Prefer 53 when both exist so a leftover 41=0 cannot
    # wipe a real PPR value (assign_scoring_rate keeps the first rec write).
    if "rec" not in normalized and rec_fallback is not None:
        try:
            assign_scoring_rate(normalized, "rec", float(rec_fallback))
        except (TypeError, ValueError):
            pass
    te_bonus = _espn_te_reception_premium(scoring_items)
    if te_bonus > 0 and "bonus_rec_te" not in normalized:
        normalized["bonus_rec_te"] = te_bonus
    return normalized


# ESPN lineupSlotId → display/name used before _ESPN_SLOT_TO_SLEEPER mapping.
# Same ids as espn_draft._roster_positions_from_payload; kept here so league
# globals (Standings Proj%, playoff odds) don't depend on the draft module.
_ESPN_LINEUP_SLOT_IDS: Dict[int, str] = {
    0: "QB", 1: "TQB", 2: "RB", 3: "RB/WR", 4: "WR", 5: "WR/TE", 6: "TE", 7: "OP",
    8: "DT", 9: "DE", 10: "LB", 11: "DL", 12: "CB", 13: "S", 14: "DB", 15: "DP",
    16: "D/ST", 17: "K", 18: "P", 19: "HC",
    20: "BE", 21: "IR", 23: "RB/WR/TE", 24: "ER",
}

# Names that are not a weekly starter. "FA" is espn-api's BoxPlayer default
# when lineupSlotId is missing -- treat as unassigned, not a starter.
_ESPN_RESERVE_SLOT_NAMES = {"IR", "RES", "RESERVE", "ER"}
_ESPN_BENCH_SLOT_NAMES = {
    "BE", "BN", "BENCH", "INACTIVE", "NA", "FA", "NONE",
}
_ESPN_UNASSIGNED_SLOT_NAMES = {"", "FA", "NONE"}


def _espn_slot_label_from_id(slot_id: Any) -> str:
    """Map a numeric ESPN lineupSlotId to a display name.

    QB is id 0, so this must not go through a truthiness check.
    """
    try:
        sid = int(slot_id)
    except (TypeError, ValueError):
        return ""
    return str(_ESPN_LINEUP_SLOT_IDS.get(sid) or "")


def _espn_first_slot_value(*values: Any) -> Any:
    """First slot candidate that is actually set.

    Empty string and espn-api's ``FA`` default are skipped so a blank
    ``slot_position`` can fall through to numeric ``lineupSlotId``.
    Integer 0 (QB) is kept.
    """
    for value in values:
        if value is None or value == "":
            continue
        if isinstance(value, str) and value.strip().upper() in _ESPN_UNASSIGNED_SLOT_NAMES:
            continue
        return value
    return None


def _espn_slot_name(player: Any) -> str:
    """Canonical ESPN slot label for a roster or box-score player.

    ESPN's QB slot id is 0. Using ``attr or attr or attr`` dropped every QB
    (and anyone whose only signal was that id). Also accepts digit strings and
    a nested ``playerPoolEntry.lineupSlotId`` dict.
    """
    if player is None:
        return ""

    def _get(key: str) -> Any:
        if isinstance(player, dict):
            return player.get(key)
        return getattr(player, key, None)

    raw = _espn_first_slot_value(
        _get("slot_position"),
        _get("slotPosition"),
        _get("lineupSlot"),
        _get("lineup_slot"),
        _get("lineupSlotId"),
        _get("lineup_slot_id"),
    )
    if raw is None:
        ppe = _get("playerPoolEntry")
        if isinstance(ppe, dict):
            raw = _espn_first_slot_value(ppe.get("lineupSlotId"), ppe.get("lineup_slot_id"))

    if raw is None:
        return ""
    if isinstance(raw, bool):
        return ""
    if isinstance(raw, (int, float)):
        return _espn_slot_label_from_id(raw)
    text = str(raw).strip()
    if not text:
        return ""
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return _espn_slot_label_from_id(text)
    return text.upper()


def _espn_slot_is_assigned(slot: Any) -> bool:
    name = str(slot or "").strip().upper()
    return name not in _ESPN_UNASSIGNED_SLOT_NAMES


def _espn_is_reserve_slot(slot: Any) -> bool:
    name = str(slot or "").strip().upper()
    mapped = (_ESPN_SLOT_TO_SLEEPER.get(name) or name).upper()
    return name in _ESPN_RESERVE_SLOT_NAMES or mapped == "IR"


def _espn_is_starter_slot(slot: Any) -> bool:
    name = str(slot or "").strip().upper()
    if not _espn_slot_is_assigned(name):
        return False
    if name in _ESPN_BENCH_SLOT_NAMES or name in _ESPN_RESERVE_SLOT_NAMES:
        return False
    mapped = (_ESPN_SLOT_TO_SLEEPER.get(name) or name).upper()
    return mapped not in {"BN", "BE", "BENCH", "IR"}


def _map_espn_slot_name(slot: Any) -> Optional[str]:
    """Map an ESPN slot label to the Sleeper-style name used by lineup math."""
    if slot is None:
        return None
    raw = str(slot).upper().strip()
    if not raw:
        return None
    return _ESPN_SLOT_TO_SLEEPER.get(raw, raw)


def expand_espn_lineup_slot_counts(slot_counts: Any) -> List[str]:
    """Expand ESPN ``lineupSlotCounts`` / name→count maps into a slot list.

    Accepts either ESPN numeric lineupSlotIds (``{"0": 1, "2": 2, ...}``) or
    already-labeled counts from ``settings.position_slot_counts`` (``{"QB": 1}``).
    Bench/IR are included so consumers that care about roster depth see them;
    starting-lineup helpers already skip BN/IR via ``_BENCH_SLOTS``.

    The expanded list is emitted in canonical display order (QB, RB, WR,
    TE, FLEX, SUPER_FLEX, K, DEF, IDP slots, BN, IR), not the provider
    dict / slot-id order: ESPN slot ids put DEF (16) before K (17) and
    FLEX (23) last, which leaked into any surface reading the list in
    order. Unknown slots keep their relative order after the known ones.
    """
    if not isinstance(slot_counts, dict) or not slot_counts:
        return []
    _rank = {
        "QB": 0, "TQB": 1, "RB": 2, "RB_WR": 3, "WR": 4, "WR_TE": 5,
        "TE": 6, "FLEX": 7, "SUPER_FLEX": 8, "K": 9, "DEF": 10,
        "DT": 11, "DE": 12, "LB": 13, "DL": 14, "CB": 15, "S": 16,
        "DB": 17, "DP": 18, "P": 19, "HC": 20, "BN": 21, "IR": 22,
    }
    pairs: List[tuple] = []
    for seq, (key, count) in enumerate(slot_counts.items()):
        try:
            n = int(count)
        except (TypeError, ValueError):
            continue
        if n <= 0:
            continue
        name: Optional[str] = None
        try:
            slot_id = int(key)
        except (TypeError, ValueError):
            slot_id = None
        if slot_id is not None and str(slot_id) == str(key).strip():
            name = _ESPN_LINEUP_SLOT_IDS.get(slot_id)
        if name is None:
            name = str(key)
        mapped = _map_espn_slot_name(name)
        if not mapped:
            continue
        pairs.append((_rank.get(mapped, 90), seq, mapped, n))
    out: List[str] = []
    for _r, _s, mapped, n in sorted(pairs, key=lambda p: (p[0], p[1])):
        out.extend([mapped] * n)
    return out


def _espn_roster_positions_from_settings(settings: Any, msettings_payload: Optional[dict] = None) -> List[str]:
    """Resolve ESPN roster slots for projections / standings / playoff odds.

    ``espn_api.football.settings.Settings`` exposes ``position_slot_counts``, not
    ``roster_slots``. Reading the missing attribute left ``roster_positions``
    empty after draft, so Value Rankings Proj% and preseason playoff sims
    treated every lineup as 0 projected points.
    """
    # 1) Authoritative: raw mSettings lineupSlotCounts (numeric ESPN slot ids).
    if isinstance(msettings_payload, dict):
        raw = (((msettings_payload.get("settings") or {}).get("rosterSettings") or {})
               .get("lineupSlotCounts"))
        expanded = expand_espn_lineup_slot_counts(raw)
        if expanded:
            return expanded

    # 2) Do NOT trust espn_api's position_slot_counts. The library zips
    # POSITION_MAP.values() (mixed int→name and name→int) against
    # lineupSlotCounts.values(), which invents slots like TQB and drops FLEX.
    # Prefer an explicit list shim (tests) or leave empty for the shared
    # default-lineup guard in simulate_playoff_odds.

    # 3) Legacy/test shim: a flat list on roster_slots.
    raw_slots = getattr(settings, "roster_slots", None) or []
    if isinstance(raw_slots, dict):
        return expand_espn_lineup_slot_counts(raw_slots)
    out: List[str] = []
    for slot in raw_slots:
        mapped = _map_espn_slot_name(slot)
        if mapped:
            out.append(mapped)
    return out


def _raw_espn_msettings(lg) -> dict:
    """Fetch the mSettings view from the already credential-scoped league."""
    try:
        payload = lg.espn_request.league_get(params={"view": "mSettings"})
    except Exception as exc:
        logger.warning("[espn-scoring] mSettings unavailable: %s", type(exc).__name__)
        return {}
    return payload if isinstance(payload, dict) else {}



def get_league_globals(season: int, league_id: str) -> Dict[str, Any]:
    """
    Extract ESPN league settings in Sleeper-compatible format.
    Returns a dict with: scoring_settings, roster_positions, league_settings, total_rosters.
    Called by platform_api.sync_league_globals() to populate api.py module globals.

    Cached briefly so the player modal (and other per-request syncs) reuse the
    same scoring/roster payload instead of re-hitting ESPN mSettings every open.
    """
    key = _league_key(season, league_id)
    now = time.time()
    with _league_globals_lock:
        hit = _league_globals_cache.get(key)
        if hit and (now - hit[0]) < _LEAGUE_GLOBALS_TTL:
            return hit[1]

    try:
        lg = _league(season, league_id)
    except Exception as e:
        print(f"[espn] get_league_globals failed: {e}")
        return {}

    settings = getattr(lg, "settings", None)

    # Use ESPN's raw scoring items, not espn_api's coarse/missing scoring_type.
    # Keep defaults only for categories ESPN omitted; explicit zeroes in the
    # raw list override them below.
    scoring_settings: Dict[str, Any] = {
        "rec": 0.0,
        "pass_yd": 0.04,
        "pass_td": 4.0,
        "pass_int": -2.0,
        "rush_yd": 0.1,
        "rush_td": 6.0,
        "rec_yd": 0.1,
        "rec_td": 6.0,
        "fum_lost": -2.0,
        "2pt": 2.0,
        "fg_0_19": 3.0,
        "fg_20_29": 3.0,
        "fg_30_39": 3.0,
        "fg_40_49": 4.0,
        "fg_50p": 5.0,
        "xpt": 1.0,
    }
    # One mSettings fetch feeds scoring + lineup slots (avoids a second round-trip).
    msettings_payload = _raw_espn_msettings(lg)
    scoring_items = (((msettings_payload.get("settings") or {}).get("scoringSettings") or {})
                     .get("scoringItems") or [])
    if not isinstance(scoring_items, list):
        scoring_items = []
    normalized_scoring = normalize_espn_scoring_items(scoring_items)
    scoring_settings.update(normalized_scoring)
    from utils.league_scoring import normalize_league_scoring
    scoring_settings = normalize_league_scoring(
        "espn", scoring_settings, league_id=league_id, season=season)
    # Transitional aliases for older consumers of dashboard_services.api's
    # provider-agnostic contract. Both families carry the same value; new point
    # math uses the Sleeper-style keys above.
    scoring_settings.update({
        "pointsPerReception": scoring_settings["rec"],
        "passYards": scoring_settings["pass_yd"],
        "passTD": scoring_settings["pass_td"],
        "passInterceptions": scoring_settings["pass_int"],
        "rushYards": scoring_settings["rush_yd"],
        "rushTD": scoring_settings["rush_td"],
        "receivingYards": scoring_settings["rec_yd"],
        "receivingTD": scoring_settings["rec_td"],
        "fumbles": scoring_settings["fum_lost"],
    })
    if "rec" not in normalized_scoring:
        logger.warning("[espn-scoring] reception item statId=53 missing "
                       "platform=espn league_id=%s season=%s scoring_items=%s",
                       league_id, season, len(scoring_items))
    else:
        logger.info("[espn-scoring] platform=espn league_id=%s season=%s "
                    "normalized_rec=%s normalized_pass_td=%s scoring_items=%s",
                    league_id, season, scoring_settings["rec"],
                    scoring_settings.get("pass_td"), len(scoring_items))

    roster_positions = _espn_roster_positions_from_settings(settings, msettings_payload)
    if not roster_positions:
        logger.warning("[espn-roster] empty roster_positions platform=espn "
                       "league_id=%s season=%s", league_id, season)
    else:
        logger.info("[espn-roster] platform=espn league_id=%s season=%s "
                    "slots=%s", league_id, season, len(roster_positions))

    # League settings
    total_rosters = len(getattr(lg, "teams", None) or [])
    # Sleeper-compatible playoff_week_start: first playoff week = regular-
    # season matchup periods + 1. Without this, sims default to week 14/15
    # even when ESPN runs a 13- or 15-week regular season.
    reg_season_count = _safe_int(getattr(settings, "reg_season_count", None))
    playoff_week_start = (reg_season_count + 1) if reg_season_count and reg_season_count > 0 else None
    league_settings: Dict[str, Any] = {
        "playoff_teams": _safe_int(getattr(settings, "playoff_team_count", 4)),
        "num_teams": total_rosters,
        "type": 0,
    }
    if playoff_week_start:
        league_settings["playoff_week_start"] = playoff_week_start
    # ESPN playoff rounds can span two matchup weeks; the bracket's
    # round week spans (service.playoff_round_week_spans) key on this
    # Sleeper-style setting name. Without it a two-week-round league's
    # rounds were labelled and scored as single weeks.
    _po_len = _safe_int(getattr(settings, "playoff_matchup_period_length", None))
    if _po_len and _po_len > 0:
        league_settings["playoff_matchup_period_length"] = _po_len

    # Count ESPN divisions when teams carry division_id so standings can split.
    div_ids = set()
    for t in getattr(lg, "teams", None) or []:
        did = _safe_int(getattr(t, "division_id", None) or getattr(t, "divisionId", None))
        if did:
            div_ids.add(did)
    if len(div_ids) >= 2:
        league_settings["divisions"] = len(div_ids)

    # ESPN trade deadline is a calendar timestamp on tradeSettings.deadlineDate
    # (epoch ms). Map it so Season Hub can gate the trade-deadline card instead
    # of painting "Trade deadline: Playoff push" with no deadline context.
    trade_settings = ((msettings_payload.get("settings") or {}).get("tradeSettings") or {})
    deadline_raw = _safe_int(
        trade_settings.get("deadlineDate") if isinstance(trade_settings, dict) else None
    )
    if deadline_raw and deadline_raw > 0:
        # ESPN usually sends ms; accept seconds too.
        deadline_ts = int(deadline_raw / 1000) if deadline_raw > 10**12 else int(deadline_raw)
        league_settings["trade_deadline_ts"] = deadline_ts

    result = {
        "scoring_settings": scoring_settings,
        "roster_positions": roster_positions,
        "league_settings": league_settings,
        "total_rosters": total_rosters,
    }
    with _league_globals_lock:
        _league_globals_cache[key] = (time.time(), result)
        if len(_league_globals_cache) > 32:
            oldest = min(_league_globals_cache.items(), key=lambda kv: kv[1][0])[0]
            _league_globals_cache.pop(oldest, None)
    return result


def build_espn_to_canonical(players_index: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    """
    returns: espnId(str) -> canonical_id(str) where canonical_id is the dict key in your index
    Example index:
      "5938": {..., "espnID": "4039057"}
    => map["4039057"] = "5938"
    """
    out: Dict[str, str] = {}
    for canonical_id, info in (players_index or {}).items():
        espn_id = info.get("espnID") or info.get("espnId") or info.get("espn_id")
        if espn_id:
            out[str(espn_id)] = str(canonical_id)
    return out


def canon_pid(espn_pid: Any, espn_to_canon: Dict[str, str]) -> Optional[str]:
    if espn_pid is None:
        return None
    return espn_to_canon.get(str(espn_pid))
