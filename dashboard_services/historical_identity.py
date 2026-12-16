"""Canonical fantasy-owner identity helpers.

Roster ids and team names describe a team in one league season.  Historical
ownership is instead keyed by the provider's immutable account identifier:
Sleeper ``owner_id``/``user_id`` and the ESPN owner id.

Yahoo is the exception: its payloads stamp the *fetching caller's* manager
GUID as the ``owner_id``/``user_id`` of every team in the league (and ``""``
on the non-caller teams in some shapes), so a Yahoo GUID identifies the
caller, not the roster's owner.  When one season's rosters share a single
owner id across more than one roster (or the id is empty), that id cannot
distinguish owners at all, so the owner key becomes roster-distinct for
that season: ``<owner_id>#roster:<roster_id>``, labelled from that roster's
own team name.  Owner ids that are unique within the season keep the raw
provider id unchanged, so normal cross-season identity (the same real
owner aggregating across seasons) is preserved exactly.
"""
from __future__ import annotations

from typing import Any


def shared_owner_ids(rosters: Any) -> set[str]:
    """Owner ids stamped on more than one roster in a single season.

    Such an id cannot identify an owner within that season (Yahoo stamps
    the fetching caller's GUID on every roster), so aggregations must not
    key by it directly.  Empty/missing ids are not returned here; they are
    handled as unowned per roster.
    """
    counts: dict[str, int] = {}
    for roster in rosters or []:
        raw = roster.get("owner_id")
        if raw in (None, ""):
            continue
        key = str(raw)
        counts[key] = counts.get(key, 0) + 1
    return {key for key, n in counts.items() if n > 1}


def roster_owner_keys(rosters: Any) -> dict[str, str]:
    """Return ``roster_id -> owner key`` for one season's rosters.

    The key is the raw provider owner id when that id is unique to the
    roster in this season.  When the id is shared by multiple rosters it
    becomes the roster-distinct composite ``<owner_id>#roster:<roster_id>``.
    A missing owner maps to ``""`` (callers scope it per roster/league).
    """
    shared = shared_owner_ids(rosters)
    keys: dict[str, str] = {}
    for roster in rosters or []:
        rid = str(roster.get("roster_id"))
        raw = roster.get("owner_id")
        if raw in (None, ""):
            keys[rid] = ""
        elif str(raw) in shared:
            keys[rid] = f"{raw}#roster:{rid}"
        else:
            keys[rid] = str(raw)
    return keys


def season_owner_index(ctx: dict) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``roster_id -> owner_id`` and ``owner_id -> display label``.

    All supported provider adapters normalize their stable owner identifier to
    ``rosters[].owner_id`` and users to ``users[].user_id``.  A missing owner is
    deliberately scoped to its roster/league rather than falling back to a
    mutable name (or merging two owners with identical names).  An owner id
    shared by multiple rosters in the season (Yahoo's caller GUID) is scoped
    per roster instead, with the label taken from that roster's team name.
    """
    league_key = str(ctx.get("resolved_league_id") or ctx.get("league_id") or "unknown")
    users = {str(u.get("user_id")): u for u in (ctx.get("users") or []) if u.get("user_id") is not None}
    users_by_roster: dict[str, dict] = {}
    for u in ctx.get("users") or []:
        if u.get("roster_id") is not None:
            users_by_roster.setdefault(str(u.get("roster_id")), u)
    owner_keys = roster_owner_keys(ctx.get("rosters") or [])
    roster_to_owner: dict[str, str] = {}
    labels: dict[str, str] = {}
    roster_map = ctx.get("roster_map") or {}
    for roster in ctx.get("rosters") or []:
        rid = str(roster.get("roster_id"))
        raw_owner = roster.get("owner_id")
        keyed = owner_keys.get(rid, "")
        if raw_owner in (None, ""):
            owner_id = f"unowned:{league_key}:{rid}"
            roster_scoped = True
        elif keyed != str(raw_owner):
            owner_id = keyed
            roster_scoped = True
        else:
            owner_id = str(raw_owner)
            roster_scoped = False
        roster_to_owner[rid] = owner_id
        if roster_scoped:
            # The provider user row for the shared/empty id belongs to one
            # roster (or the caller), never to this one.  Label from THIS
            # roster: its roster_map name, its own metadata team_name, then
            # the user row that carries this roster_id (Yahoo users do).
            user = users_by_roster.get(rid) or {}
            meta = user.get("metadata") or {}
            roster_meta = roster.get("metadata") or {}
            labels[owner_id] = str(
                roster_map.get(rid)
                or roster_meta.get("team_name")
                or meta.get("team_name")
                or user.get("team_name")
                or user.get("display_name")
                or user.get("username")
                or f"Team {rid}"
            )
        else:
            user = users.get(owner_id) or {}
            meta = user.get("metadata") or {}
            labels[owner_id] = str(
                roster_map.get(rid)
                or meta.get("team_name")
                or user.get("display_name")
                or user.get("username")
                or f"Team {rid}"
            )
    return roster_to_owner, labels


def canonicalize_weekly_owners(df: Any, ctx: dict):
    """Copy a weekly DataFrame and attach stable ``owner_key`` + current label."""
    if df is None or getattr(df, "empty", True):
        return df
    out = df.copy()
    roster_to_owner, labels = season_owner_index(ctx)
    if "roster_id" not in out.columns:
        # Old cache shapes cannot safely infer identity from a name. Keep rows
        # distinct within this league rather than risk cross-owner aggregation.
        league_key = str(ctx.get("resolved_league_id") or ctx.get("league_id") or "unknown")
        out["owner_key"] = [f"legacy:{league_key}:{i}" for i in out.index]
        return out
    out["owner_key"] = out["roster_id"].astype(str).map(roster_to_owner)
    out["owner_key"] = out["owner_key"].fillna(
        out["roster_id"].astype(str).map(lambda rid: f"unowned:{ctx.get('league_id', 'unknown')}:{rid}")
    )
    out["owner"] = out["owner_key"].map(labels).fillna(out.get("owner"))
    return out


def roster_id_for_owner(ctx: dict, owner_id: str) -> str | None:
    """Resolve a stable owner id to that owner's roster in this exact season."""
    wanted = str(owner_id)
    roster_to_owner, _ = season_owner_index(ctx)
    return next((rid for rid, oid in roster_to_owner.items() if oid == wanted), None)
