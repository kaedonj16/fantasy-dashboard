"""Password-only login for the admin portal (Analytics + Prospect Scouting).

There are no usernames. WHICH password matches decides who you are:

* The OWNER password — the site ``ADMIN_PASSWORD``, the same password
  that gates /admin/analytics through dashboard_services.admin_auth.
  One password for Kaedon, everywhere in the portal: a successful
  sign-in at either login page (``/admin/login`` or
  ``/admin/scouting/login``) marks BOTH the admin session and his
  scouting identity, and he lands on the portal hub, which presents
  the two avenues (Analytics + Prospect Scouting).

* SCOUT passwords — one per scout, in the ``film_graders`` registry
  (migrations 077-081). The password IS the identity: each scout's
  password resolves to that scout's fixed internal key, its session
  never carries the admin mark, sign-in goes straight to Prospect
  Scouting, and the Analytics avenue does not exist for it (the
  routes deny it, fail closed). Because the password is the identity,
  no two scouts can share one, and no scout's password can be the
  admin password — both are rejected when the owner sets them.

The owner alone manages the registry, from inside the portal (the
Scouts card on the Prospect Scouting hub): add a scout (a display
LABEL plus a password), rename the label, set/change a password,
reveal passwords, remove a scout. A label is a display name for
telling scouts apart in status lists — never a credential; nothing
but the password is typed at sign-in. A scout's KEY is generated at
creation (label slug + a short suffix) and never changes afterward,
so chart authorship is stable across renames. Removal is the 077
tombstone: the row stays with ``disabled`` set and its credentials
cleared — sign-in stops at once, live sessions revoke on their next
request, and the scout's marks and completions remain (shared film
structure is unaffected). Setting a password on a disabled scout
re-enables them under the same key.

Passwords persist in the DB because the app cannot rewrite its own
environment on Render: a Werkzeug hash for verification, plus a
Fernet-encrypted copy (migration 079) so the owner can view a
password again from the portal. The encrypted copy is keyed from
the server credential secret (the derivation
dashboard_services.accounts uses for stored provider credentials)
and is decrypted only inside the owner-only reveal endpoint.
Password values are never logged, and never returned anywhere else.

The registry's first row is the old second password: migration 078
kept it under the fixed key 'grader', and migration 081 labels it
Scout 1 — its password, marks, and completions are untouched.

Fail closed: with no admin password and no scout password set,
nobody can sign in. A missing or unreachable film_graders table
means scout passwords simply do not authenticate; the owner's
ADMIN_PASSWORD path is unaffected.
"""
from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import secrets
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

#: The owner's fixed internal identity. Chartings are authored under
#: it; it is never typed at a login form or offered as a choice
#: anywhere in the UI.
OWNER_USERNAME = "kaedon"

#: The registry's first scout keeps the fixed key the second-
#: password model used (migration 078), so every mark and completion
#: authored under it carries over untouched.
FIRST_SCOUT_KEY = "grader"

#: How the owner appears in status lists (his label; scouts carry
#: owner-set labels of their own).
OWNER_LABEL = "Owner"

#: Backwards-compatible aliases (the owner's identity is a constant
#: now; nothing configures it).
DEFAULT_OWNER_USERNAME = OWNER_USERNAME


def owner_username() -> str:
    """The owner's fixed internal identity."""
    return OWNER_USERNAME


def grader_username() -> str:
    """The first scout's fixed internal identity (the old second
    password's key, kept so its authored work carries over)."""
    return FIRST_SCOUT_KEY


# ── Password encryption (the reveal copy, migration 079) ────────────────────

def _fernet():
    """The Fernet cipher for a scout password's encrypted copy.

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


# ── The scout registry (film_graders table, migrations 077-081) ─────────────

#: Monotonic deadline until which a failed film_graders lookup is not
#: retried, so a DB outage never stalls sign-ins; while it lasts,
#: scout passwords simply do not authenticate (fail closed) and the
#: owner's password path is unaffected.
_db_fail_until = 0.0


def _invalidate_password_cache() -> None:
    global _db_fail_until
    _db_fail_until = 0.0


# Kept as an alias: older callers/tests reset the grader-store cache
# under this name.
_invalidate_grader_cache = _invalidate_password_cache


def _scout_records() -> list[dict] | None:
    """Every film_graders row, registry order (oldest first):
    {key, label, hash, enc, disabled}.

    None when no database is configured, the table does not exist
    yet, or the lookup fails; every one of those means no scout
    password authenticates.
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
                    "SELECT username, label, password_hash, password_enc, "
                    "disabled FROM film_graders "
                    "ORDER BY created_at ASC, username ASC")
                rows = cur.fetchall()
    except Exception:
        log.warning("scouting_auth: film_graders lookup failed; "
                    "scout passwords unavailable")
        _db_fail_until = time.monotonic() + 30.0
        return None
    out = []
    for row in rows:
        d = dict(row)
        out.append({"key": d.get("username"),
                    "label": d.get("label"),
                    "hash": d.get("password_hash"),
                    "enc": d.get("password_enc"),
                    "disabled": bool(d.get("disabled"))})
    return out


def _scout_record(key: str) -> dict | None:
    for rec in _scout_records() or []:
        if rec["key"] == key:
            return rec
    return None


def _scout_active(key: str) -> bool:
    """Whether this scout identity can currently sign in / hold a
    session: a row exists, is not disabled, and carries a password."""
    rec = _scout_record(key)
    return bool(rec and rec["hash"] and not rec["disabled"])


def _default_label(key: str) -> str:
    if key == FIRST_SCOUT_KEY:
        return "Scout 1"
    return key


def scout_label(key: str | None) -> str:
    """The display label for an identity: the owner's is Owner; a
    scout's is the owner-set label (falling back to the migration's
    default for Scout 1, then to the key itself)."""
    if not key:
        return ""
    if key == OWNER_USERNAME:
        return OWNER_LABEL
    rec = _scout_record(key)
    if rec and (rec["label"] or "").strip():
        return rec["label"].strip()
    return _default_label(key)


def scout_labels() -> dict[str, str]:
    """{identity: display label} for the owner and every scout,
    disabled scouts included (labels are display only)."""
    labels = {OWNER_USERNAME: OWNER_LABEL}
    for rec in _scout_records() or []:
        labels[rec["key"]] = (rec["label"] or "").strip() \
            or _default_label(rec["key"])
    return labels


def list_scouts() -> list[dict]:
    """The registry for the owner's Scouts card: every scout row,
    oldest first — {key, label, has_password, disabled}. Never
    carries a hash or an encrypted copy."""
    out = []
    for rec in _scout_records() or []:
        out.append({
            "key": rec["key"],
            "label": (rec["label"] or "").strip()
                     or _default_label(rec["key"]),
            "has_password": bool(rec["hash"]),
            "disabled": bool(rec["disabled"]),
        })
    return out


def all_graders() -> list[str]:
    """Every live grading identity, owner first: the owner, plus
    each enabled scout's key (registry order)."""
    names = [OWNER_USERNAME]
    for rec in _scout_records() or []:
        if rec["hash"] and not rec["disabled"]:
            names.append(rec["key"])
    return names


def auth_configured() -> bool:
    """Whether anyone can sign in: an admin password (the owner) or
    any enabled scout password."""
    if _configured_password():
        return True
    return any(rec["hash"] and not rec["disabled"]
               for rec in _scout_records() or [])


# ── Registry management (owner-only at the routes) ───────────────────────────

def _validate_label(label: str) -> str:
    label = (label or "").strip()
    if not label:
        raise ValueError("a label is required")
    if len(label) > 60:
        raise ValueError("label is too long")
    return label


def _validate_new_password(password: str,
                           exclude_key: str | None = None) -> None:
    """The password rules, enforced at set time: non-empty, never the
    admin password (it always resolves as the owner), and never
    another scout's current password — the password IS the identity,
    so two scouts sharing one would make sign-in ambiguous."""
    if not password:
        raise ValueError("password may not be empty")
    if verify_admin_password(password):
        raise ValueError("that is the admin password")
    for rec in _scout_records() or []:
        if rec["key"] == exclude_key or not rec["hash"]:
            continue
        try:
            matched = check_password_hash(rec["hash"], password)
        except Exception:
            matched = False
        if matched:
            raise ValueError(
                "that password is already used by another scout")


def _new_scout_key(label: str, existing: set[str]) -> str:
    """A stable internal key for a new scout: the label's slug plus a
    short random suffix, so it stays unique and URL-safe. Generated
    once, at creation; renames never touch it."""
    base = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:24]
    base = base.strip("-") or "scout"
    if base == OWNER_USERNAME:
        base = "scout-" + base
    for _ in range(8):
        key = f"{base}-{secrets.token_hex(2)}"
        if key not in existing and key != OWNER_USERNAME:
            return key
    return f"{base}-{secrets.token_hex(4)}"


def add_scout(label: str, password: str) -> dict:
    """Add a scout to the registry (owner-only at the route): a
    display label plus their password. Returns the scout summary."""
    label = _validate_label(label)
    _validate_new_password(password)
    records = _scout_records() or []
    key = _new_scout_key(label, {r["key"] for r in records})
    pw_hash = generate_password_hash(password)
    pw_enc = _encrypt_password(password)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO film_graders "
                "(username, label, password_hash, password_enc, disabled) "
                "VALUES (%s, %s, %s, %s, FALSE)",
                (key, label, pw_hash, pw_enc))
    _invalidate_password_cache()
    return {"key": key, "label": label,
            "has_password": True, "disabled": False}


def set_scout_password(key: str, password: str) -> bool:
    """Set or change a scout's password (owner-only at the route):
    the Werkzeug hash for verification plus the Fernet-encrypted copy
    the owner's reveal reads (migration 079). Setting a password on
    a disabled scout re-enables them under the same key. False when
    no such scout exists."""
    if _scout_record(key) is None:
        return False
    _validate_new_password(password, exclude_key=key)
    pw_hash = generate_password_hash(password)
    pw_enc = _encrypt_password(password)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE film_graders "
                "SET password_hash = %s, password_enc = %s, "
                "disabled = FALSE, updated_at = now() "
                "WHERE username = %s", (pw_hash, pw_enc, key))
            changed = cur.rowcount
    _invalidate_password_cache()
    return bool(changed)


def rename_scout(key: str, label: str) -> bool:
    """Rename a scout's display label (owner-only at the route). The
    key — and with it all their authored work — never changes. False
    when no such scout exists."""
    label = _validate_label(label)
    if _scout_record(key) is None:
        return False
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE film_graders SET label = %s, updated_at = now() "
                "WHERE username = %s", (label, key))
            changed = cur.rowcount
    _invalidate_password_cache()
    return bool(changed)


def remove_scout(key: str) -> bool:
    """Remove a scout (owner-only at the route): the 077 tombstone —
    disabled, with the hash and encrypted copy cleared — so sign-in
    stops at once and a live session revokes on its next request,
    while the row (and all the scout's marks and completions, keyed
    by their identity elsewhere) remains. False when no such scout
    exists or no live credential was cleared."""
    rec = _scout_record(key)
    if rec is None or not rec["hash"]:
        return False
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE film_graders "
                "SET password_hash = NULL, password_enc = NULL, "
                "disabled = TRUE, updated_at = now() "
                "WHERE username = %s", (key,))
    _invalidate_password_cache()
    return True


def reveal_passwords() -> dict:
    """Every password for the owner's reveal control (owner-only at
    the route; the values are never logged).

    The admin password is read from the environment server-side and
    stays env-managed: view only. Each scout's password comes from
    its encrypted copy; ``password`` is None (and
    ``reveal_unavailable`` True) when no encrypted copy exists, e.g.
    it was set before migration 079 or no server secret is
    configured. Keyed by scout key so the manager can pair each
    value with its row.
    """
    admin_pw = _configured_password() or None
    scouts: dict[str, dict] = {}
    for rec in _scout_records() or []:
        entry = {"label": (rec["label"] or "").strip()
                 or _default_label(rec["key"]),
                 "set": bool(rec["hash"]) and not rec["disabled"],
                 "password": None, "reveal_unavailable": False}
        if entry["set"]:
            entry["password"] = _decrypt_password(rec.get("enc"))
            entry["reveal_unavailable"] = entry["password"] is None
        scouts[rec["key"]] = entry
    return {"admin": {"password": admin_pw}, "scouts": scouts}


# ── Verification and session state ───────────────────────────────────────────

def verify_password(password: str) -> dict[str, str] | None:
    """Resolve a submitted password to an identity, or None.

    The admin password is checked first and always resolves as the
    owner; a scout password resolves as that scout, and only as that
    scout. Passwords are unique across scouts by construction (the
    set-time rules), so the first match is the only match.
    """
    if not password:
        return None
    if verify_admin_password(password):
        return {"username": OWNER_USERNAME, "role": ROLE_OWNER}
    for rec in _scout_records() or []:
        if not rec["hash"] or rec["disabled"]:
            continue
        try:
            if check_password_hash(rec["hash"], password):
                return {"username": rec["key"], "role": ROLE_GRADER}
        except Exception:
            log.warning("scouting_auth: unusable scout password hash")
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

    A scout session is honored only while that scout is still
    enabled with a password set, so removing a scout revokes their
    session on its next request. The owner's session is honored
    against the owner identity itself — his credential is
    ADMIN_PASSWORD.
    """
    username = session.get(SCOUTING_USER_KEY)
    if username == OWNER_USERNAME:
        return username
    if username and _scout_active(username):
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
                        "scout password configured; denying %s",
                        request.path)
            return jsonify({"error": "Film Room is not configured"}), 503
        return jsonify({"error": "Scouting sign-in required"}), 403

    return _wrapper


def owner_required(fn):
    """Restrict an API route to the owner alone (403 JSON).

    Scout management is the owner's alone: a scout session is denied
    even though it is a valid scouting session, and an anonymous
    request is denied the same way.
    """
    @wraps(fn)
    def _wrapper(*args, **kwargs):
        if is_owner():
            return fn(*args, **kwargs)
        if not auth_configured():
            log.warning("owner_required: no admin password and no "
                        "scout password configured; denying %s",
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
