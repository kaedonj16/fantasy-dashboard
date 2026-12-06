"""Per-user login for the Prospect Scouting avenue (Film Room).

Two people use the admin portal, and there are exactly two kinds of
credential:

* The OWNER (Kaedon) signs in with the site admin password — the same
  ``ADMIN_PASSWORD`` that gates /admin/analytics through
  dashboard_services.admin_auth. One password for him, everywhere in
  the portal: a successful sign-in at either login page (``/admin/login``
  or ``/admin/scouting/login``) marks BOTH the admin session and his
  scouting identity, and he sees both avenues (Analytics + Prospect
  Scouting). He needs no FILM_ROOM_USERS entry; an ``owner`` entry
  there only pins a different owner username, and its stored hash is
  never a credential.

* The second GRADER signs in with a grader password that works ONLY
  for scouting: their session never carries the admin mark, so the
  Analytics avenue does not exist for them (the routes deny it, fail
  closed). A grader can be provisioned two ways, and both are live at
  once:

  - In the portal, by the owner alone (the Graders card on the
    Prospect Scouting hub; the management API denies every non-owner
    session). Portal-added graders persist in the ``film_graders``
    table (migration 077), because the app cannot rewrite its own
    environment on Render. Hashes only — a password is never stored,
    logged, or returned in plaintext.

  - Through server-side configuration, in the ``FILM_ROOM_USERS``
    environment variable:

        FILM_ROOM_USERS="grader2:scrypt:<hash>:grader"

    Each entry is ``username:password_hash:role`` where
    ``password_hash`` is a Werkzeug password hash (the hash itself
    contains ``:`` separators, so entries are split from the RIGHT:
    the last field is the role and the first is the username).
    Generate an entry with:

        python scripts/film_room_user.py <username> grader

    which prompts for the password and prints the entry to append.

  Where both stores name the same username, the film_graders row
  wins: its hash shadows the env hash, and a row with
  ``disabled = TRUE`` (what the portal's Remove writes for an
  env-configured grader, whose env entry the app cannot delete)
  revokes that username entirely.

Fail closed: with no admin password and no grader configured in
either store, nobody can log in. A missing or unreachable
film_graders table degrades to the env store alone, never to open.
"""
from __future__ import annotations

import logging
import os
import time
from functools import wraps

from flask import jsonify, redirect, request, session
from werkzeug.security import check_password_hash, generate_password_hash

from dashboard_services.admin_auth import _configured_password, verify_admin_password
from dashboard_services.db import get_conn

log = logging.getLogger(__name__)

SCOUTING_USER_KEY = "scouting_user"
SCOUTING_ROLE_KEY = "scouting_role"

ROLE_OWNER = "owner"
ROLE_GRADER = "grader"

#: The owner's scouting username when FILM_ROOM_USERS carries no
#: ``owner`` entry to pin one.
DEFAULT_OWNER_USERNAME = "kaedon"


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


# ── Portal-managed graders (film_graders table, migration 077) ───────────────

#: Monotonic deadline until which a failed film_graders lookup is not
#: retried, so a DB outage degrades logins to the env store at once
#: instead of stalling every sign-in on a dead pool.
_db_fail_until = 0.0


def _invalidate_grader_cache() -> None:
    global _db_fail_until
    _db_fail_until = 0.0


def _db_records() -> dict[str, dict]:
    """The film_graders rows as {username: {hash, disabled}}.

    Empty when no database is configured, the table does not exist
    yet, or the lookup fails — env-configured graders are unaffected
    either way (fail closed toward the env store, never toward open).
    """
    global _db_fail_until
    if time.monotonic() < _db_fail_until:
        return {}
    if not (os.environ.get("DATABASE_URL") or "").strip():
        return {}
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT username, password_hash, disabled "
                    "FROM film_graders "
                    "ORDER BY created_at ASC, username ASC")
                rows = cur.fetchall()
    except Exception:
        log.warning("scouting_auth: film_graders lookup failed; "
                    "env-configured graders only")
        _db_fail_until = time.monotonic() + 30.0
        return {}
    out: dict[str, dict] = {}
    for r in rows:
        d = dict(r) if r else {}
        username = str(d.get("username") or "").strip()
        if username:
            out[username] = {"hash": d.get("password_hash"),
                             "disabled": bool(d.get("disabled"))}
    return out


def _effective_grader(username: str) -> dict[str, str] | None:
    """The live grader record for a username across both stores.

    A disabled film_graders row revokes the username outright; a row
    carrying a hash shadows the env hash; otherwise the env entry
    stands. The owner username is never a grader.
    """
    if not username or username == owner_username():
        return None
    db = _db_records()
    row = db.get(username)
    if row is not None:
        if row["disabled"]:
            return None
        if row["hash"]:
            return {"hash": row["hash"], "role": ROLE_GRADER}
    record = configured_users().get(username)
    if not record or record["role"] == ROLE_OWNER:
        return None
    return record


def grader_exists(username: str) -> bool:
    return _effective_grader((username or "").strip()) is not None


def list_managed_graders() -> list[dict]:
    """Every grader for the owner's management card: username, where
    the credential lives (``portal`` = film_graders row, ``config`` =
    FILM_ROOM_USERS entry), and whether it is disabled. Hashes are
    never included."""
    db = _db_records()
    out: list[dict] = []
    seen: set[str] = set()
    for username, record in configured_users().items():
        if record["role"] == ROLE_OWNER or username == owner_username():
            continue
        row = db.get(username)
        out.append({"username": username,
                    "source": "portal" if row and row["hash"] else "config",
                    "disabled": bool(row and row["disabled"])})
        seen.add(username)
    for username, row in db.items():
        if username in seen or username == owner_username():
            continue
        if row["disabled"] and not row["hash"]:
            continue  # tombstone for a username no longer configured
        out.append({"username": username, "source": "portal",
                    "disabled": bool(row["disabled"])})
    return out


def add_grader(username: str, password: str) -> str:
    """Create (or re-enable with a fresh password) a portal grader.

    Stores only the Werkzeug hash — the same hashing
    scripts/film_room_user.py uses for FILM_ROOM_USERS entries.
    Raises ValueError on an unusable username or password.
    """
    username = (username or "").strip()
    if not username or ":" in username or ";" in username \
            or len(username) > 64:
        raise ValueError("username may not be empty or contain ':' or ';'")
    if username == owner_username():
        raise ValueError("that username is the owner")
    if not password:
        raise ValueError("password may not be empty")
    pw_hash = generate_password_hash(password)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO film_graders (username, password_hash, disabled) "
                "VALUES (%s, %s, FALSE) "
                "ON CONFLICT (username) DO UPDATE "
                "SET password_hash = EXCLUDED.password_hash, "
                "disabled = FALSE, updated_at = now()",
                (username, pw_hash))
    _invalidate_grader_cache()
    return username


def remove_grader(username: str) -> bool:
    """Remove a grader so their password stops working at once.

    A portal grader's row is deleted. An env-configured grader cannot
    be deleted from inside the app, so a disabled tombstone row is
    written instead and _effective_grader honors it over the env
    entry. Returns False when the username is not a grader at all.
    """
    username = (username or "").strip()
    if not username or username == owner_username():
        raise ValueError("that username is the owner")
    db = _db_records()
    row = db.get(username)
    env = configured_users().get(username)
    env_grader = bool(env) and env["role"] != ROLE_OWNER
    if row is None and not env_grader:
        return False
    with get_conn() as conn:
        with conn.cursor() as cur:
            if env_grader:
                cur.execute(
                    "INSERT INTO film_graders "
                    "(username, password_hash, disabled) "
                    "VALUES (%s, NULL, TRUE) "
                    "ON CONFLICT (username) DO UPDATE "
                    "SET password_hash = NULL, disabled = TRUE, "
                    "updated_at = now()",
                    (username,))
            else:
                cur.execute(
                    "DELETE FROM film_graders WHERE username = %s",
                    (username,))
    _invalidate_grader_cache()
    return True


def owner_username() -> str:
    """The owner's scouting username.

    An ``owner`` entry in FILM_ROOM_USERS pins the username; without
    one it defaults to DEFAULT_OWNER_USERNAME. Either way the owner's
    credential is ADMIN_PASSWORD, never the entry's stored hash.
    """
    for username, record in configured_users().items():
        if record["role"] == ROLE_OWNER:
            return username
    return DEFAULT_OWNER_USERNAME


def auth_configured() -> bool:
    """Whether anyone can sign in: an admin password (the owner) or at
    least one configured grader in either store."""
    return bool(_configured_password()) or bool(configured_users()) \
        or bool(_db_records())


def all_graders() -> list[str]:
    """Every live grader identity, owner first: the owner plus the
    grader usernames from FILM_ROOM_USERS and the film_graders table,
    minus any the owner has disabled."""
    names = [owner_username()]
    for username in configured_users():
        if username not in names \
                and _effective_grader(username) is not None:
            names.append(username)
    for username, row in _db_records().items():
        if username not in names and not row["disabled"] and row["hash"]:
            names.append(username)
    return names


def verify_user(username: str, password: str) -> dict[str, str] | None:
    """Return the user record on a good username+password, else None.

    The owner authenticates ONLY against ADMIN_PASSWORD (via
    admin_auth.verify_admin_password); a hash stored on an owner
    entry in FILM_ROOM_USERS is never accepted. Graders authenticate
    against their effective hash (film_graders row shadowing the
    FILM_ROOM_USERS entry), and only ever as graders.
    """
    if not username or not password:
        return None
    username = username.strip()
    if username == owner_username():
        if verify_admin_password(password):
            return {"username": username, "role": ROLE_OWNER}
        return None
    record = _effective_grader(username)
    if not record:
        return None
    try:
        if check_password_hash(record["hash"], password):
            return {"username": username, "role": ROLE_GRADER}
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

    A grader's session is only honored while their username is still
    a live grader in either store, so removing a grader (portal
    Remove, or dropping their FILM_ROOM_USERS entry) revokes their
    access on the next request. The owner's session is honored
    against the owner identity itself — his credential is
    ADMIN_PASSWORD, not a config entry.
    """
    username = session.get(SCOUTING_USER_KEY)
    if not username:
        return None
    if username == owner_username():
        return username
    if _effective_grader(username) is None:
        return None
    return username


def current_role() -> str | None:
    username = current_user()
    if not username:
        return None
    if username == owner_username():
        return ROLE_OWNER
    return ROLE_GRADER


def is_owner() -> bool:
    return current_role() == ROLE_OWNER


def scouting_required(fn):
    """Restrict an API route to a signed-in scouting user (403 JSON)."""
    @wraps(fn)
    def _wrapper(*args, **kwargs):
        if current_user():
            return fn(*args, **kwargs)
        if not auth_configured():
            log.warning("scouting_required: no admin password or "
                        "FILM_ROOM_USERS configured; denying %s", request.path)
            return jsonify({"error": "Film Room is not configured"}), 503
        return jsonify({"error": "Scouting sign-in required"}), 403

    return _wrapper


def owner_required(fn):
    """Restrict an API route to the owner alone (403 JSON).

    Grader management is the owner's alone: a grader session is
    denied even though it is a valid scouting session, and an
    anonymous request is denied the same way.
    """
    @wraps(fn)
    def _wrapper(*args, **kwargs):
        if is_owner():
            return fn(*args, **kwargs)
        if not auth_configured():
            log.warning("owner_required: no admin password or "
                        "FILM_ROOM_USERS configured; denying %s", request.path)
            return jsonify({"error": "Film Room is not configured"}), 503
        return jsonify({"error": "Owner sign-in required"}), 403

    return _wrapper


def scouting_page_required(fn):
    """Restrict a page route to a signed-in scouting user (login redirect)."""
    @wraps(fn)
    def _wrapper(*args, **kwargs):
        if current_user():
            return fn(*args, **kwargs)
        return redirect("/admin/scouting/login")

    return _wrapper
