"""Password-only login for the admin portal (Analytics + Prospect Scouting).

There are no usernames. Exactly two passwords exist, and WHICH one
matches decides the role:

* The OWNER password — the site ``ADMIN_PASSWORD``, the same password
  that gates /admin/analytics through dashboard_services.admin_auth.
  One password for Kaedon, everywhere in the portal: a successful
  sign-in at either login page (``/admin/login`` or
  ``/admin/scouting/login``) marks BOTH the admin session and his
  scouting identity, and he lands on the portal hub, which presents
  the two avenues (Analytics + Prospect Scouting).

* The SECOND password: set by the owner alone, from inside the
  portal (the Passwords card on the Prospect Scouting hub). It
  works ONLY for scouting: a sign-in with it goes straight to
  Prospect Scouting, its session never carries the admin mark, and
  the Analytics avenue does not exist for it (the routes deny it,
  fail closed). It persists in the ``film_graders`` table
  (migrations 077/078) under the one fixed grader identity, because
  the app cannot rewrite its own environment on Render: a Werkzeug
  hash for verification, plus a Fernet-encrypted copy (migration
  079) so the owner can view it again from the portal. The
  encrypted copy is keyed from the server credential secret (the
  derivation dashboard_services.accounts uses for stored provider
  credentials) and is decrypted only inside the owner-only reveal
  endpoint. Password values are never logged, and never returned
  anywhere else.

Chart authorship, per-grader privacy, and the Compare unlock key off
two fixed internal identities — the owner and the grader — never off
anything typed at a login form.

Fail closed: with no admin password and no second password set,
nobody can sign in. A missing or unreachable film_graders table
means the second password simply does not authenticate; the owner's
ADMIN_PASSWORD path is unaffected.
"""
from __future__ import annotations

import base64
import hashlib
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

#: The two fixed internal identities. Chartings are authored under
#: these names; they are never typed at a login form or offered as a
#: choice anywhere in the UI.
OWNER_USERNAME = "kaedon"
GRADER_USERNAME = "grader"

#: Backwards-compatible alias (the owner's identity is a constant
#: now; nothing configures it).
DEFAULT_OWNER_USERNAME = OWNER_USERNAME


def owner_username() -> str:
    """The owner's fixed internal identity."""
    return OWNER_USERNAME


def grader_username() -> str:
    """The second password's fixed internal identity."""
    return GRADER_USERNAME


# ── The second password (film_graders table, migrations 077-079) ────────────

def _fernet():
    """The Fernet cipher for the second password's encrypted copy.

    Same pattern as the stored provider credentials in
    dashboard_services.accounts: the key is SHA-256 of the server
    credential secret (PROVIDER_CREDENTIAL_ENCRYPTION_KEY when set,
    else FLASK_SECRET_KEY), urlsafe-base64 encoded. None when no
    secret is configured, in which case no encrypted copy can be
    written or read and the reveal reports the password unavailable.
    """
    secret = (os.environ.get("PROVIDER_CREDENTIAL_ENCRYPTION_KEY")
              or os.environ.get("FLASK_SECRET_KEY") or "")
    if not secret:
        return None
    try:
        from cryptography.fernet import Fernet
    except Exception:
        return None
    key = base64.urlsafe_b64encode(
        hashlib.sha256(secret.encode("utf-8")).digest())
    return Fernet(key)


def _encrypt_password(password: str) -> str | None:
    fernet = _fernet()
    if fernet is None:
        return None
    try:
        return fernet.encrypt(password.encode("utf-8")).decode("ascii")
    except Exception:
        return None


def _decrypt_password(encrypted: str | None) -> str | None:
    if not encrypted:
        return None
    fernet = _fernet()
    if fernet is None:
        return None
    try:
        return fernet.decrypt(
            encrypted.encode("ascii")).decode("utf-8")
    except Exception:
        return None

#: Monotonic deadline until which a failed film_graders lookup is not
#: retried, so a DB outage never stalls sign-ins; while it lasts, the
#: second password simply does not authenticate (fail closed) and the
#: owner's password path is unaffected.
_db_fail_until = 0.0


def _invalidate_password_cache() -> None:
    global _db_fail_until
    _db_fail_until = 0.0


# Kept as an alias: older callers/tests reset the grader-store cache
# under this name.
_invalidate_grader_cache = _invalidate_password_cache


def _second_password_record() -> dict | None:
    """The film_graders row for the fixed grader identity, or None.

    None when no second password is set, no database is configured,
    the table does not exist yet, or the lookup fails; every one of
    those means the second password does not authenticate.
    """
    global _db_fail_until
    if time.monotonic() < _db_fail_until:
        return None
    if not (os.environ.get("DATABASE_URL") or "").strip():
        return None
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT password_hash, password_enc, disabled "
                    "FROM film_graders "
                    "WHERE username = %s", (GRADER_USERNAME,))
                row = cur.fetchone()
    except Exception:
        log.warning("scouting_auth: film_graders lookup failed; "
                    "second password unavailable")
        _db_fail_until = time.monotonic() + 30.0
        return None
    if not row:
        return None
    d = dict(row)
    return {"hash": d.get("password_hash"),
            "enc": d.get("password_enc"),
            "disabled": bool(d.get("disabled"))}


def second_password_set() -> bool:
    """Whether a usable second password currently exists."""
    record = _second_password_record()
    return bool(record and record["hash"] and not record["disabled"])


def set_second_password(password: str) -> None:
    """Set or change the second password (owner-only at the route).

    Stores the Werkzeug hash for verification plus the Fernet-
    encrypted copy the owner's reveal reads (migration 079). Raises
    ValueError on an unusable password, including the admin password
    itself, which always resolves as the owner and so can never be
    the second password.
    """
    if not password:
        raise ValueError("password may not be empty")
    if verify_admin_password(password):
        raise ValueError("that is the admin password")
    pw_hash = generate_password_hash(password)
    pw_enc = _encrypt_password(password)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO film_graders "
                "(username, password_hash, password_enc, disabled) "
                "VALUES (%s, %s, %s, FALSE) "
                "ON CONFLICT (username) DO UPDATE "
                "SET password_hash = EXCLUDED.password_hash, "
                "password_enc = EXCLUDED.password_enc, "
                "disabled = FALSE, updated_at = now()",
                (GRADER_USERNAME, pw_hash, pw_enc))
    _invalidate_password_cache()


def remove_second_password() -> bool:
    """Remove the second password so it stops working at once.

    The row is deleted outright. Returns False when no second
    password was set.
    """
    if _second_password_record() is None:
        return False
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM film_graders WHERE username = %s",
                (GRADER_USERNAME,))
    _invalidate_password_cache()
    return True


def reveal_passwords() -> dict:
    """Both passwords for the owner's reveal control (owner-only at
    the route; the values are never logged).

    The admin password is read from the environment server-side and
    stays env-managed: view only. The second password comes from its
    encrypted copy; ``password`` is None (and ``reveal_unavailable``
    True) when no encrypted copy exists, e.g. it was set before
    migration 079 or no server secret is configured.
    """
    admin_pw = _configured_password() or None
    record = _second_password_record()
    second: dict = {"set": False, "password": None,
                    "reveal_unavailable": False}
    if record and record["hash"] and not record["disabled"]:
        second["set"] = True
        second["password"] = _decrypt_password(record.get("enc"))
        second["reveal_unavailable"] = second["password"] is None
    return {"admin": {"password": admin_pw}, "second": second}


# ── Verification and session state ───────────────────────────────────────────

def auth_configured() -> bool:
    """Whether anyone can sign in: an admin password (the owner) or a
    second password set in the portal."""
    return bool(_configured_password()) or second_password_set()


def all_graders() -> list[str]:
    """Every live grader identity, owner first: the owner, plus the
    fixed grader identity while a second password is set."""
    names = [OWNER_USERNAME]
    if second_password_set():
        names.append(GRADER_USERNAME)
    return names


def verify_password(password: str) -> dict[str, str] | None:
    """Resolve a submitted password to an identity, or None.

    The admin password is checked first and always resolves as the
    owner; the second password resolves as the grader, and only as
    the grader.
    """
    if not password:
        return None
    if verify_admin_password(password):
        return {"username": OWNER_USERNAME, "role": ROLE_OWNER}
    record = _second_password_record()
    if record and record["hash"] and not record["disabled"]:
        try:
            if check_password_hash(record["hash"], password):
                return {"username": GRADER_USERNAME, "role": ROLE_GRADER}
        except Exception:
            log.warning("scouting_auth: unusable second-password hash")
    return None


def mark_scouting_session(username: str, role: str) -> None:
    session.permanent = True
    session[SCOUTING_USER_KEY] = username
    session[SCOUTING_ROLE_KEY] = role


def clear_scouting_session() -> None:
    session.pop(SCOUTING_USER_KEY, None)
    session.pop(SCOUTING_ROLE_KEY, None)


def current_user() -> str | None:
    """The signed-in scouting identity for this request, or None.

    A grader session is honored only while a second password is still
    set, so removing the second password revokes that session on its
    next request. The owner's session is honored against the owner
    identity itself — his credential is ADMIN_PASSWORD.
    """
    username = session.get(SCOUTING_USER_KEY)
    if username == OWNER_USERNAME:
        return username
    if username == GRADER_USERNAME and second_password_set():
        return username
    return None


def current_role() -> str | None:
    username = current_user()
    if not username:
        return None
    if username == OWNER_USERNAME:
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
            log.warning("scouting_required: no admin password and no "
                        "second password configured; denying %s",
                        request.path)
            return jsonify({"error": "Film Room is not configured"}), 503
        return jsonify({"error": "Scouting sign-in required"}), 403

    return _wrapper


def owner_required(fn):
    """Restrict an API route to the owner alone (403 JSON).

    Second-password management is the owner's alone: a grader session
    is denied even though it is a valid scouting session, and an
    anonymous request is denied the same way.
    """
    @wraps(fn)
    def _wrapper(*args, **kwargs):
        if is_owner():
            return fn(*args, **kwargs)
        if not auth_configured():
            log.warning("owner_required: no admin password and no "
                        "second password configured; denying %s",
                        request.path)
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
