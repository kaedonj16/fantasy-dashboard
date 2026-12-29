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

SURFACING GATE: an edition's calls are forward-looking claims about
its own season, so they surface only once that season's draft season
has opened, and stop at the edition's expiry (Week 1). The gate is
enforced here, at the serving layer, so every surface goes quiet at
once with no per-surface client changes: before the window opens,
the live-tag readers return exactly what they return for a player
with no call. Editions can still be generated, frozen, and graded
while gated; the gate governs surfacing only, never the data side.
See ``edition_surface_open`` for the signal.

Vocabulary is exactly three verbs: "Fade", "Buy", "Upside Shot".
Confidence tiers: "High", "Medium", "Speculative".

This module performs no computation and no external calls: it reads
the frozen snapshot files only, and fails open to "no tags" so a
missing or malformed edition can never break a draft surface.
"""
from __future__ import annotations

import json
import os
import re
import time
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


# ── Draft-season surfacing gate ──────────────────────────────────────
#
# The calls in an edition are claims about the edition's OWN season,
# made months ahead (the 2027 edition is generated in December 2026).
# They must not render on draft surfaces until that season's draft
# season opens. The gate signal is the site's own current-season
# signal: Sleeper's NFL state, read through
# ``dashboard_services.api.get_nfl_state`` (the provider state the
# whole site keys off; ``utils.nfl_context`` documents it as
# authoritative, with calendar inference as the availability
# fallback). Sleeper rolls its state to season Y when season Y opens
# on the platform, new-season leagues and drafts included, so
# ``current season >= edition season`` is exactly "draft season for
# the edition's season has opened". An edition may instead pin its
# own opening with a ``surface_from`` date, which then governs.
# Preview override: the BR_TAGS_PREVIEW env var (checked here,
# server-side) or an explicit preview=True from a caller. The one
# HTTP caller (the modal API) passes it only for a request that is
# BOTH admin-authenticated AND explicitly asks (?preview=1): a
# bare admin session is the operator's everyday browsing state,
# and treating it as a preview made gated editions render for
# him while the public saw nothing (leak found 2026-12-29).

PREVIEW_ENV = "BR_TAGS_PREVIEW"
_SEASON_TTL_SECONDS = 900.0  # matches get_nfl_state's own 15-min TTL
_season_cache: dict = {"season": None, "at": 0.0}


def preview_enabled() -> bool:
    """True when this deployment is flagged for tag preview
    (BR_TAGS_PREVIEW=1). Default off; never set in production."""
    return (os.environ.get(PREVIEW_ENV) or "").strip().lower() in (
        "1", "true", "yes", "on")


def current_nfl_season() -> int:
    """The site's current NFL season, for the surfacing gate.

    Sleeper state via get_nfl_state (itself last-good cached), with
    this module memoizing for the same 15 minutes so payload builders
    that ask per player do not re-enter the fetch path. Falls back to
    the calendar inference in utils.nfl_context when the provider
    state is unavailable. Never raises: 0 (gate closed) if every
    source fails, because a tag that fails to surface is a quiet
    surface, while a broken board is not an option."""
    now = time.monotonic()
    cached = _season_cache.get("season")
    if cached is not None and now - float(_season_cache.get("at") or 0.0) \
            < _SEASON_TTL_SECONDS:
        return int(cached)
    season = 0
    try:
        from dashboard_services.api import get_nfl_state
        state = get_nfl_state() or {}
        season = int(state.get("season") or 0)
    except Exception:
        season = 0
    if season < 2000:
        try:
            from utils.nfl_context import calendar_nfl_season
            season = int(calendar_nfl_season())
        except Exception:
            season = 0
    _season_cache.update(season=season, at=now)
    return season


def edition_surface_open(edition: Optional[Mapping[str, Any]], *,
                         today: Optional[date] = None,
                         preview: bool = False) -> bool:
    """Whether the edition's draft-season window has opened yet.

    Per edition-season: a 2027 edition opens when the site's current
    season reaches 2027, not before, regardless of when the edition
    was generated or frozen. An explicit ``surface_from`` date on the
    edition, when present, is authoritative instead. The preview
    override opens every edition."""
    if preview or preview_enabled():
        return True
    if not edition:
        return False
    surface_from = _parse_date(edition.get("surface_from"))
    if surface_from is not None:
        return (today or date.today()) >= surface_from
    try:
        season = int(edition.get("season") or 0)
    except (TypeError, ValueError):
        return False
    if season < 2000:
        return False
    return current_nfl_season() >= season


def _edition_servable(edition: Optional[Mapping[str, Any]], *,
                      preview: bool = False) -> bool:
    """Servable = published, inside its surfacing window (draft season
    opened for its season, Week 1 expiry not passed)."""
    return bool(edition_is_live(edition)
                and edition_surface_open(edition, preview=preview))


def _call_index(edition: Mapping[str, Any]) -> dict:
    out = {}
    for call in edition.get("calls") or []:
        if not isinstance(call, Mapping):
            continue
        pid = str(call.get("player_id") or "")
        if pid:
            out[pid] = call
    return out


def _call_serving(call: Mapping[str, Any]) -> bool:
    """Whether a call currently serves. ADP-drift revalidation
    (see br_tag_edition.revalidate_edition) marks a call whose
    price premise has died ``drift.state == "dropped"`` in a
    serving revision of the edition; the call stays in the frozen
    record (and in the data-side reads below) but no surface
    renders it while the state stands. A later revision restores
    it if the price drifts back."""
    drift = call.get("drift")
    return not (isinstance(drift, Mapping)
                and drift.get("state") == "dropped")


def _serving_index(edition: Mapping[str, Any]) -> dict:
    """The live-surface index: the edition's calls minus the
    drift-dropped ones."""
    return {pid: call for pid, call in _call_index(edition).items()
            if _call_serving(call)}


# ── Modal display derivation ─────────────────────────────────────────
#
# The player modal strip is the REDRAFT treatment of a call (Buy reads
# "Target" there, as on every draft surface). Its picture is built
# from the record's own fields only: the succession pair and the
# inheritance order are parsed out of the frozen evidence lines (the
# same shapes br_tag_edition writes), the cost figures come from the
# ADP side of the cost stamp, and the projection dumbbell renders
# ONLY when a real projected positional finish rides the record
# (proj_pos_rank, stamped by the projection-spine generation pass).
# The dynasty trade-market side of the cost stamp (market_value /
# market_*_rank) never enters this block, and no number is ever
# derived from the market side.

_DEPART_RE = re.compile(
    r"^As of the \d{4} offseason: (.+?) leaves ([A-Z]{2,4}), vacating")
_ORDER_RE = re.compile(
    r"\((first|second|third|fourth) in the inheritance order\)")
_PRODUCED_RE = re.compile(r"produced [\d.]+ PPG, (QB|RB|WR|TE)(\d+) by rate")
_OUTLOOK_RE = re.compile(r"outlook (QB|RB|WR|TE)(\d+)")
_RECV_LED_RE = re.compile(r"Receiving drove \d+% of his PPR production")
_MARKET_CLAUSE_RE = re.compile(r";?\s*trade-market value[^;.]*")


def _surname(name: Any) -> str:
    parts = str(name or "").strip().split()
    return parts[-1] if parts else ""


def _clean_evidence(evidence: list) -> list:
    """Evidence lines fit for the redraft strip: generation jargon
    lines (Stage 2 translations, noise-band notes) dropped, and the
    dynasty trade-market clause cut out of any line that carries
    one. The frozen lines themselves are never edited."""
    out = []
    for raw in evidence or []:
        line = str(raw or "").strip()
        if not line:
            continue
        if line.startswith("Stage 2 Translation"):
            continue
        if "opportunity points clears the position noise band" in line:
            continue
        line = _MARKET_CLAUSE_RE.sub("", line).strip().rstrip(";").strip()
        if line:
            out.append(line)
    return out


def _display_block(call: Mapping[str, Any]) -> dict:
    """Display fields for the modal strip, derived from the frozen
    call alone. ``picture`` is None until a generation pass stamps a
    projected positional finish onto the record: without one there
    is no honest dumbbell, and the strip falls back to the cleaned
    evidence lines instead of an invented projection."""
    verb = call.get("verb")
    pos = str(call.get("position") or "")
    cost = call.get("cost") if isinstance(call.get("cost"), Mapping) else {}
    try:
        cost_rank = int(cost.get("cost_rank")) if cost.get(
            "cost_rank") is not None else None
    except (TypeError, ValueError):
        cost_rank = None
    try:
        adp = int(round(float(cost.get("adp")))) if cost.get(
            "adp") is not None else None
    except (TypeError, ValueError):
        adp = None
    evidence = [str(e) for e in call.get("evidence") or []]
    legs = [str(leg) for leg in call.get("legs") or []]

    succession = None
    headline = ""
    if evidence and any("inheritance" in leg for leg in legs):
        m = _DEPART_RE.match(evidence[0])
        if m:
            order = None
            for line in evidence[1:]:
                om = _ORDER_RE.search(line)
                if om:
                    order = om.group(1)
                    break
            succession = {
                "out_name": m.group(1),
                "out_team": m.group(2),
                "heir_name": call.get("name"),
                "order": order,
            }
            place = f"{order} in line" if order else "next in line"
            headline = (f"{_surname(m.group(1))} leaves {m.group(2)}"
                        f" - {place} for his role")
    if not headline and evidence:
        produced = None
        for line in evidence:
            produced = _PRODUCED_RE.search(line)
            if produced:
                break
        if produced and cost_rank is not None:
            headline = (f"Produced {produced.group(1)}{produced.group(2)}"
                        f" by rate - priced {pos}{cost_rank}")
        else:
            outlook = None
            for line in evidence:
                outlook = _OUTLOOK_RE.search(line)
                if outlook:
                    break
            if outlook and cost_rank is not None:
                headline = (f"Priced {pos}{cost_rank} - outlook "
                            f"{outlook.group(1)}{outlook.group(2)}")
            elif cost_rank is not None and _RECV_LED_RE.search(evidence[0]):
                headline = (f"Priced {pos}{cost_rank} on "
                            f"receiving-led production")
            else:
                headline = evidence[0].split(";")[0].strip()
    if len(headline) > 72:
        headline = headline[:72].rsplit(" ", 1)[0].strip()

    proj_raw = call.get("proj_pos_rank")
    if proj_raw is None and isinstance(call.get("cost"), Mapping):
        proj_raw = cost.get("proj_pos_rank", cost.get("proj_rank"))
    picture = None
    if proj_raw is not None and cost_rank is not None:
        try:
            proj_rank = int(proj_raw)
            picture = {
                "proj_rank": proj_rank,
                "adp_rank": cost_rank,
                "adp": adp,
                "spots": cost_rank - proj_rank,
            }
        except (TypeError, ValueError):
            picture = None

    return {
        "verb_label": "Target" if verb == "Buy" else verb,
        "headline": headline,
        "succession": succession,
        "picture": picture,
        "cost": {"adp": adp, "pos_rank": cost_rank, "pos": pos},
        "cost_line": (f"Costs {pos}{cost_rank} (ADP {adp})"
                      if cost_rank is not None and adp is not None
                      else None),
        "evidence_clean": _clean_evidence(evidence),
    }


def slim_tag(call: Mapping[str, Any], edition: Mapping[str, Any]) -> dict:
    """The payload form of a tag, exactly the spec's field shape.
    The cost stamp rides along: every call is price-anchored, and
    surfaces/modal can show the price the call was made against.
    ``display`` is the modal strip's redraft treatment, derived in
    _display_block from the same frozen call."""
    return {
        "verb": call.get("verb"),
        "confidence": call.get("confidence"),
        "edition": edition.get("edition"),
        "asOf": edition.get("asOf"),
        "evidence": list(call.get("evidence") or []),
        "trigger": call.get("trigger"),
        "expiry": edition.get("expiry"),
        "cost": call.get("cost"),
        "name": call.get("name"),
        "position": call.get("position"),
        "team": call.get("team"),
        "legs": list(call.get("legs") or []),
        "display": _display_block(call),
    }


def get_live_tag(player_id: Any, *, preview: bool = False) -> Optional[dict]:
    """Slim tag for one player from the live edition, or None.

    None while the edition's draft-season gate is closed, exactly as
    for a player with no call, unless previewing."""
    edition = load_current_edition()
    if not _edition_servable(edition, preview=preview):
        return None
    call = _serving_index(edition).get(str(player_id or ""))
    if not call:
        return None
    return slim_tag(call, edition)


def live_tag_map(*, preview: bool = False) -> dict:
    """{player_id: slim tag} for the whole live edition ({} if none
    or the draft-season gate is closed)."""
    edition = load_current_edition()
    if not _edition_servable(edition, preview=preview):
        return {}
    return {pid: slim_tag(call, edition)
            for pid, call in _serving_index(edition).items()}


def live_edition_stamp(*, preview: bool = False) -> Optional[dict]:
    """Edition metadata for surface headers ("BR takes: ... as of ...").
    None while the draft-season gate is closed."""
    edition = load_current_edition()
    if not _edition_servable(edition, preview=preview):
        return None
    return {
        "edition": edition.get("edition"),
        "season": edition.get("season"),
        "asOf": edition.get("asOf"),
        "expiry": edition.get("expiry"),
        "calls": len(_serving_index(edition)),
    }


def edition_tag_map_for_season(season: int) -> dict:
    """{player_id: slim tag} for the frozen edition of ``season``,
    live or expired. This is the tag_at_pick source: a draft of that
    season is stamped with that season's edition, whenever the draft
    is graded, because the edition itself never changes.

    Deliberately NOT behind the surfacing gate: this is the data
    side (the draft crawler freezing tag_at_pick), not a surface.
    A season's drafts happen inside that season's draft window, when
    the gate is open anyway, and freezing/grading must keep working
    while surfaces are gated."""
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


def tag_record(player_id: Any, season: Optional[int] = None, *,
               preview: bool = False) -> Optional[dict]:
    """Full record for the player modal: the live tag when one exists,
    else the most recent frozen call (any edition, optionally pinned to
    a season), with its state (live / expired / graded + outcome when a
    grading pass has stamped one onto the ledger entry).

    Editions whose draft-season gate has not opened yet are invisible
    here too: a not-yet-surfaced edition has no record, exactly as if
    the call had never been made. Older editions whose season did open
    keep their historical (expired / graded) records."""
    pid = str(player_id or "")
    if not pid:
        return None
    live = get_live_tag(pid, preview=preview)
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
        if not edition_surface_open(ed, preview=preview):
            continue
        call = _call_index(ed).get(pid)
        if call and _call_serving(call):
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


def tag_for_season(player_id: Any, season: int, *,
                   preview: bool = False) -> Optional[dict]:
    """The frozen call for a player from the edition of ``season``
    (the tag that was live during that season's drafts), or None."""
    record = tag_record(player_id, season=season, preview=preview)
    return record
