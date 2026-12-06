"""Per-user password login for the Prospect Scouting avenue (Film Room).

Exactly two named users, by password only. Users are configured
server-side through the ``FILM_ROOM_USERS`` environment variable — no
self-registration, and adding the second user later is a config change,
not a code change:

    FILM_ROOM_USERS="kaedon:scrypt:<hash>:owner;grader2:scrypt:<hash>:grader"

Each entry is ``username:password_hash:role`` where ``password_hash``
is a Werkzeug password hash (the hash itself contains ``:`` separators,
so entries are split from the RIGHT: the last field is the role and the
first is the username) and ``role`` is ``owner`` (sees both admin
avenues) or ``grader`` (Prospect Scouting only — the Analytics avenue
does not exist for them). Generate an entry with:

    python scripts/film_room_user.py <username> <role>

which prompts for the password and prints the entry to append.

This gate is deliberately separate from dashboard_services.admin_auth:
the shared ADMIN_PASSWORD / ADMIN_KEY gate keeps covering
/admin/analytics and the admin APIs exactly as before. Fail closed:
with no users configured, nobody can log in.
"""
from __future__ import annotations

import logging
import os
from functools import wraps

from flask import jsonify, redirect, request, session
from werkzeug.security import check_password_hash

log = logging.getLogger(__name__)

SCOUTING_USER_KEY = "scouting_user"
SCOUTING_ROLE_KEY = "scouting_role"

ROLE_OWNER = "owner"
ROLE_GRADER = "grader"


def configured_users() -> dict[str, dict[str, str]]:
    """Parse FILM_ROOM_USERS into {username: {hash, role}}."""
    raw = os.environ.get("FILM_ROOM_USERS", "") or ""
    users: dict[str, dict[str, str]] = {}
    for entry in raw.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":")
        if len(parts) < 3:
            log.warning("scouting_auth: malformed FILM_ROOM_USERS entry skipped")
            continue
        username = parts[0].strip()
        role = parts[-1].strip().lower()
        pw_hash = ":".join(parts[1:-1]).strip()
        if not username or not pw_hash:
            continue
        if role not in (ROLE_OWNER, ROLE_GRADER):
            role = ROLE_GRADER
        users[username] = {"hash": pw_hash, "role": role}
    return users


def verify_user(username: str, password: str) -> dict[str, str] | None:
    """Return the user record on a good username+password, else None."""
    if not username or not password:
        return None
    record = configured_users().get(username.strip())
    if not record:
        return None
    try:
        if check_password_hash(record["hash"], password):
            return {"username": username.strip(), "role": record["role"]}
    except Exception:
        log.warning("scouting_auth: unusable password hash for %s", username)
    return None


def mark_scouting_session(username: str, role: str) -> None:
    session.permanent = True
    session[SCOUTING_USER_KEY] = username
    session[SCOUTING_ROLE_KEY] = role


def clear_scouting_session() -> None:
    session.pop(SCOUTING_USER_KEY, None)
    session.pop(SCOUTING_ROLE_KEY, None)


def current_user() -> str | None:
    """The signed-in scouting username for this request, or None.

    The session is only honored while the username is still present in
    the server-side config, so removing a user from FILM_ROOM_USERS
    revokes their access on the next request.
    """
    username = session.get(SCOUTING_USER_KEY)
    if not username:
        return None
    record = configured_users().get(username)
    if not record:
        return None
    return username


def current_role() -> str | None:
    username = current_user()
    if not username:
        return None
    return configured_users()[username]["role"]


def is_owner() -> bool:
    return current_role() == ROLE_OWNER


def scouting_required(fn):
    """Restrict an API route to a signed-in scouting user (403 JSON)."""
    @wraps(fn)
    def _wrapper(*args, **kwargs):
        if current_user():
            return fn(*args, **kwargs)
        if not configured_users():
            log.warning("scouting_required: FILM_ROOM_USERS not configured; "
                        "denying %s", request.path)
            return jsonify({"error": "Film Room is not configured"}), 503
        return jsonify({"error": "Scouting sign-in required"}), 403

    return _wrapper


def scouting_page_required(fn):
    """Restrict a page route to a signed-in scouting user (login redirect)."""
    @wraps(fn)
    def _wrapper(*args, **kwargs):
        if current_user():
            return fn(*args, **kwargs)
        return redirect("/admin/scouting/login")

    return _wrapper
