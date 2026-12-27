"""One-time auth codes for the native (Capacitor) app shell.

Why this exists: Google blocks OAuth inside embedded webviews
(``disallowed_useragent``), so the app shell runs Google/Yahoo OAuth in the
system browser (ASWebAuthenticationSession / Chrome Custom Tab). That browser
has its own cookie jar, so the session cookie the OAuth callback sets there
never reaches the app's webview. Instead, when an OAuth flow was started with
``native=1``, the callback mints a single-use code here and redirects to the
app's custom scheme (``brfantasy://auth/callback?code=...``). The shell then
loads ``/auth/native/exchange?code=...`` *inside the webview*, where this
module's payload is replayed into the webview's own Flask session.

Codes are stored as SHA-256 hashes (same pattern as
``pending_provider_connections``), expire after 5 minutes, and are consumed
atomically with ``DELETE ... RETURNING`` so a code can never be replayed.
"""
from __future__ import annotations

import hashlib
import json
import logging
import secrets
from typing import Optional

logger = logging.getLogger(__name__)

_TABLES_READY = False

#: Custom-scheme URL the OAuth callbacks redirect to in the native flow.
NATIVE_CALLBACK_SCHEME = "brfantasy://auth/callback"

_CODE_TTL_MINUTES = 5


def _init_table() -> None:
    global _TABLES_READY
    if _TABLES_READY:
        return
    from dashboard_services.db import get_conn

    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS native_auth_codes (
                token_hash     TEXT PRIMARY KEY,
                account_id     INTEGER,
                email          TEXT,
                first_name     TEXT,
                provider       TEXT NOT NULL,
                next_url       TEXT,
                session_extras TEXT,
                expires_at     TIMESTAMPTZ NOT NULL,
                created_at     TIMESTAMPTZ DEFAULT now()
            )
            """
        )
        conn.commit()
    _TABLES_READY = True


def issue_native_auth_code(
    *,
    provider: str,
    account_id: Optional[int] = None,
    email: Optional[str] = None,
    first_name: Optional[str] = None,
    next_url: Optional[str] = None,
    session_extras: Optional[dict] = None,
) -> str:
    """Mint a single-use code carrying a completed sign-in's session payload.

    ``session_extras`` holds extra session keys the exchange endpoint should
    restore in the webview (e.g. ``yahoo_guid`` / ``viewer_username`` for the
    Yahoo flow, which does not by itself establish an account session).
    """
    provider = str(provider or "").strip().lower()
    if provider not in {"google", "yahoo", "apple"}:
        raise ValueError(f"Unsupported native auth provider: {provider!r}")
    code = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(code.encode()).hexdigest()
    _init_table()
    from dashboard_services.db import get_conn

    with get_conn() as conn:
        conn.execute("DELETE FROM native_auth_codes WHERE expires_at < now()")
        conn.execute(
            """INSERT INTO native_auth_codes
                   (token_hash, account_id, email, first_name, provider,
                    next_url, session_extras, expires_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, now() + interval '5 minutes')""",
            (
                token_hash,
                int(account_id) if account_id else None,
                email,
                first_name,
                provider,
                next_url,
                json.dumps(session_extras or {}),
            ),
        )
        conn.commit()
    return code


def consume_native_auth_code(code: str) -> Optional[dict]:
    """Atomically consume a code; returns its payload or ``None``.

    ``None`` covers unknown, expired, and already-consumed codes alike --
    callers must not distinguish them (no oracle for probing).
    """
    if not code:
        return None
    token_hash = hashlib.sha256(str(code).encode()).hexdigest()
    _init_table()
    from dashboard_services.db import get_conn

    with get_conn() as conn:
        row = conn.execute(
            """DELETE FROM native_auth_codes WHERE token_hash = %s
               AND expires_at >= now()
               RETURNING account_id, email, first_name, provider, next_url,
                         session_extras""",
            (token_hash,),
        ).fetchone()
        conn.commit()
    if not row:
        return None
    extras = row["session_extras"]
    if isinstance(extras, str):
        try:
            extras = json.loads(extras or "{}")
        except ValueError:
            extras = {}
    return {
        "account_id": row["account_id"],
        "email": row["email"],
        "first_name": row["first_name"],
        "provider": row["provider"],
        "next_url": row["next_url"],
        "session_extras": extras or {},
    }
