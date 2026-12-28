"""BR tag store: the frozen Buy / Fade / Upside Shot opinion layer.

One tag per player per edition, computed once by
``dashboard_services.br_tag_edition`` and frozen into a snapshot file
(``dashboard_services/br_tags_data/editions/<edition>.json``), with
``dashboard_services/br_tags_data/current_edition.json`` naming the
live edition and ``dashboard_services/br_tags_data/ledger.json`` the
append-only record of every call ever published (revisions and
withdrawals are new entries, never edits). The store lives inside
the package, not the repo-root ``data/`` dir: in the deployed
containers ``/app/data`` is a runtime volume that shadows committed
files, so a repo-root edition would never reach the running app
(the Impact Tracker's data ships inside its package for the same
reason).

The tag is DISPLAY ONLY. It is never an input to Pick Score, VOR,
replacement levels, recommendation ranks, cheat-sheet sort, or draft
grades. Every surface reads the same frozen field off the shared
league-players board payload (see ``league_players_board``), so the
opinion cannot disagree between the cheat sheet, the draft room, and
the Draft Database.

Vocabulary is exactly three verbs: "Fade", "Buy", "Upside Shot".
Confidence tiers: "High", "Medium", "Speculative".

This module performs no computation and no external calls: it reads
the frozen snapshot files only, and fails open to "no tags" so a
missing or malformed edition can never break a draft surface.
"""
from __future__ import annotations

import json
import os
from datetime import date
from typing import Any, Mapping, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "br_tags_data")
EDITIONS_DIR = os.path.join(DATA_DIR, "editions")
CURRENT_PATH = os.path.join(DATA_DIR, "current_edition.json")
LEDGER_PATH = os.path.join(DATA_DIR, "ledger.json")

VERBS = ("Fade", "Buy", "Upside Shot")
CONFIDENCES = ("High", "Medium", "Speculative")

_cache: dict = {"path": None, "mtime": None, "edition": None}


def _read_json(path: str) -> Optional[Any]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def load_current_edition() -> Optional[dict]:
    """The current edition dict, or None when no edition is published.

    Shape: {"edition", "season", "asOf", "expiry", "calls": [call, ...]}
    where each call carries player_id, name, position, team, verb,
    confidence, evidence[], trigger, and a current cost stamp
    (every verb, price-anchored at generation). Cached on the
    current_edition.json mtime.
    """
    try:
        mtime = os.path.getmtime(CURRENT_PATH)
    except OSError:
        _cache.update(path=None, mtime=None, edition=None)
        return None
    if _cache["path"] == CURRENT_PATH and _cache["mtime"] == mtime:
        return _cache["edition"]
    data = _read_json(CURRENT_PATH)
    edition = data if isinstance(data, dict) and isinstance(
        data.get("calls"), list) else None
    _cache.update(path=CURRENT_PATH, mtime=mtime, edition=edition)
    return edition


def _parse_date(value: Any) -> Optional[date]:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def edition_is_live(edition: Optional[Mapping[str, Any]], *,
                    today: Optional[date] = None) -> bool:
    """Live = published and not past its expiry (Week 1 for offseason
    editions). Expired editions stop rendering chips on live surfaces;
    their frozen calls stay readable via the ledger / modal."""
    if not edition:
        return False
    expiry = _parse_date(edition.get("expiry"))
    if expiry is None:
        return False
    return (today or date.today()) <= expiry


def _call_index(edition: Mapping[str, Any]) -> dict:
    out = {}
    for call in edition.get("calls") or []:
        if not isinstance(call, Mapping):
            continue
        pid = str(call.get("player_id") or "")
        if pid:
            out[pid] = call
    return out


def slim_tag(call: Mapping[str, Any], edition: Mapping[str, Any]) -> dict:
    """The payload form of a tag, exactly the spec's field shape.
    The cost stamp rides along: every call is price-anchored, and
    surfaces/modal can show the price the call was made against."""
    return {
        "verb": call.get("verb"),
        "confidence": call.get("confidence"),
        "edition": edition.get("edition"),
        "asOf": edition.get("asOf"),
        "evidence": list(call.get("evidence") or []),
        "trigger": call.get("trigger"),
        "expiry": edition.get("expiry"),
        "cost": call.get("cost"),
    }


def get_live_tag(player_id: Any) -> Optional[dict]:
    """Slim tag for one player from the live edition, or None."""
    edition = load_current_edition()
    if not edition_is_live(edition):
        return None
    call = _call_index(edition).get(str(player_id or ""))
    if not call:
        return None
    return slim_tag(call, edition)


def live_tag_map() -> dict:
    """{player_id: slim tag} for the whole live edition ({} if none)."""
    edition = load_current_edition()
    if not edition_is_live(edition):
        return {}
    return {pid: slim_tag(call, edition)
            for pid, call in _call_index(edition).items()}


def live_edition_stamp() -> Optional[dict]:
    """Edition metadata for surface headers ("BR takes: ... as of ...")."""
    edition = load_current_edition()
    if not edition_is_live(edition):
        return None
    return {
        "edition": edition.get("edition"),
        "season": edition.get("season"),
        "asOf": edition.get("asOf"),
        "expiry": edition.get("expiry"),
        "calls": len(edition.get("calls") or []),
    }


def edition_tag_map_for_season(season: int) -> dict:
    """{player_id: slim tag} for the frozen edition of ``season``,
    live or expired. This is the tag_at_pick source: a draft of that
    season is stamped with that season's edition, whenever the draft
    is graded, because the edition itself never changes."""
    candidates = []
    current = load_current_edition()
    if current:
        candidates.append(current)
    try:
        for name in sorted(os.listdir(EDITIONS_DIR), reverse=True):
            if name.endswith(".json"):
                ed = _read_json(os.path.join(EDITIONS_DIR, name))
                if isinstance(ed, dict) and ed not in candidates:
                    candidates.append(ed)
    except OSError:
        pass
    for ed in candidates:
        if ed.get("season") == season:
            return {pid: slim_tag(call, ed)
                    for pid, call in _call_index(ed).items()}
    return {}


def load_edition(edition_id: str) -> Optional[dict]:
    """A frozen edition snapshot by id (historical reads, modal)."""
    if not edition_id:
        return None
    safe = os.path.basename(str(edition_id))
    data = _read_json(os.path.join(EDITIONS_DIR, safe + ".json"))
    return data if isinstance(data, dict) else None


def load_ledger() -> dict:
    data = _read_json(LEDGER_PATH)
    if isinstance(data, dict) and isinstance(data.get("entries"), list):
        return data
    return {"entries": []}


def tag_record(player_id: Any, season: Optional[int] = None) -> Optional[dict]:
    """Full record for the player modal: the live tag when one exists,
    else the most recent frozen call (any edition, optionally pinned to
    a season), with its state (live / expired / graded + outcome when a
    grading pass has stamped one onto the ledger entry)."""
    pid = str(player_id or "")
    if not pid:
        return None
    live = get_live_tag(pid)
    if live is not None:
        return {**live, "state": "live"}
    edition = load_current_edition()
    editions = []
    if edition:
        editions.append(edition)
    try:
        for name in sorted(os.listdir(EDITIONS_DIR), reverse=True):
            if name.endswith(".json"):
                ed = _read_json(os.path.join(EDITIONS_DIR, name))
                if isinstance(ed, dict) and ed not in editions:
                    editions.append(ed)
    except OSError:
        pass
    best = None
    for ed in editions:
        if season is not None and ed.get("season") != season:
            continue
        call = _call_index(ed).get(pid)
        if call:
            best = (call, ed)
            break
    if best is None:
        return None
    call, ed = best
    record = slim_tag(call, ed)
    record["state"] = "expired"
    for entry in load_ledger().get("entries") or []:
        if (str(entry.get("player_id") or "") == pid
                and entry.get("edition") == ed.get("edition")
                and entry.get("grade")):
            record["state"] = "graded"
            record["outcome"] = entry.get("grade")
            record["outcome_reason"] = entry.get("grade_reason")
            break
    return record


def tag_for_season(player_id: Any, season: int) -> Optional[dict]:
    """The frozen call for a player from the edition of ``season``
    (the tag that was live during that season's drafts), or None."""
    record = tag_record(player_id, season=season)
    return record
