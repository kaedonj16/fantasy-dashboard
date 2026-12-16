"""Roster-first user resolution for team / manager labels.

Some providers stamp the same owner id on every roster (Yahoo returns the
caller's manager guid for all ten teams in league 1307110, or "" on
non-caller teams). Any dict keyed by user_id/owner_id -- or a first-match
owner scan -- then collapses every team onto one survivor. This is the
shared resolver behind the pattern first shipped in
dashboard_services/team_schedule.py (#3637):

* resolve a user by roster_id FIRST (users carry roster_id),
* only trust an owner_id/user_id match when that id is UNIQUE in the
  league (a shared or empty id is untrusted),
* take the team name from the roster's own metadata.team_name via
  team_label_from_user.
"""
from __future__ import annotations

from typing import Any, Iterable


def _uid(user: dict | None) -> str:
    return str((user or {}).get("user_id") or "")


def owner_id_counts(users: Iterable[dict] | None) -> dict[str, int]:
    counts: dict[str, int] = {}
    for u in users or []:
        if not isinstance(u, dict):
            continue
        uid = _uid(u)
        if uid:
            counts[uid] = counts.get(uid, 0) + 1
    return counts


def users_by_roster_id(users: Iterable[dict] | None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for u in users or []:
        if isinstance(u, dict) and u.get("roster_id") is not None:
            out[str(u.get("roster_id"))] = u
    return out


def users_by_unique_owner_id(users: Iterable[dict] | None) -> dict[str, dict]:
    """user_id -> user, keeping ONLY ids that occur exactly once."""
    users = [u for u in (users or []) if isinstance(u, dict)]
    counts = owner_id_counts(users)
    return {_uid(u): u for u in users if _uid(u) and counts.get(_uid(u), 0) == 1}


def resolve_user_for_roster(users: Iterable[dict] | None,
                            roster: dict | None) -> dict | None:
    """The user for one roster: roster_id match first, then a UNIQUE
    owner_id match. Returns None when neither is trustworthy."""
    users = [u for u in (users or []) if isinstance(u, dict)]
    roster = roster or {}
    rid = roster.get("roster_id")
    if rid is not None:
        by_roster = users_by_roster_id(users)
        if str(rid) in by_roster:
            return by_roster[str(rid)]
    owner_id = str(roster.get("owner_id") or "")
    if owner_id:
        candidate = users_by_unique_owner_id(users).get(owner_id)
        # A user who carries a DIFFERENT roster_id belongs to that roster,
        # not this one -- never borrow them through the owner id.
        if candidate is not None and candidate.get("roster_id") is not None \
                and rid is not None and str(candidate.get("roster_id")) != str(rid):
            return None
        return candidate
    return None


def resolve_user_for_owner(users: Iterable[dict] | None, owner_id: Any,
                           roster_id: Any = None) -> dict | None:
    """Resolve a user from a bare owner_id (optionally with its roster_id):
    roster_id first, owner_id only when unique."""
    if roster_id is not None:
        return resolve_user_for_roster(
            users, {"roster_id": roster_id, "owner_id": owner_id})
    oid = str(owner_id or "")
    if not oid:
        return None
    return users_by_unique_owner_id(users).get(oid)


def team_name_for_roster(roster: dict | None, users: Iterable[dict] | None = None,
                         *, fallback: str = "") -> str:
    """Team name for a roster: its own metadata.team_name first (via
    team_label_from_user), then the roster-resolved user's labels."""
    from dashboard_services.display_names import team_label_from_user
    roster = roster or {}
    user = resolve_user_for_roster(users, roster) if users is not None else None
    return team_label_from_user(user, roster, fallback=fallback)


def owner_label_for_roster(roster: dict | None,
                           users: Iterable[dict] | None) -> str:
    """Guest/owner label for a roster: the roster-resolved user's
    display_name/username first, then the roster's own team_name. (The
    start-sit / lineup-lab guest tag names the manager; when no user
    resolves for the roster -- e.g. a non-caller Yahoo team -- the
    distinct team_name is the honest label.)"""
    roster = roster or {}
    user = resolve_user_for_roster(users, roster)
    if user:
        label = str(user.get("display_name") or user.get("username") or "")
        if label:
            return label
    return str((roster.get("metadata") or {}).get("team_name") or "")


def manager_name_for_roster(roster: dict | None,
                            users: Iterable[dict] | None) -> str:
    """Manager/username sub-label for a roster, resolved roster-first."""
    from dashboard_services.display_names import username_from_user
    user = resolve_user_for_roster(users, roster)
    return username_from_user(user) if user else ""


def manager_by_roster_id(users: Iterable[dict] | None,
                         rosters: Iterable[dict] | None) -> dict[str, str]:
    """roster_id (str) -> manager display/username, roster-first."""
    out: dict[str, str] = {}
    for roster in rosters or []:
        if not isinstance(roster, dict) or roster.get("roster_id") is None:
            continue
        mgr = manager_name_for_roster(roster, users)
        if mgr:
            out[str(roster["roster_id"])] = mgr
    return out
