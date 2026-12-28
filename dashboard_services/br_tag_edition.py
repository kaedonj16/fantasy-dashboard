"""BR tag edition generation: the gates that mint Buy / Fade /
Upside Shot calls, run once per edition and frozen by ``br_tags``.

Every gate reads ONLY legs that already exist in the codebase:

- Fade gate 1: the TD-Propped production trait
  (``value_profiles.classify_trait``, kept in ``prod_traits``).
- Buy channel 2: the Due for More production trait (same source).
- Buy channel 1: vacated opportunity summed across ALL departures
  from a room (the Golden fix), read from the Impact Tracker's frozen
  inheritance judgements (``impact_tracker/data/calls.json``), summed
  per player across events and tested once against the Tracker's
  per-position band (``impact_tracker.engine.BAND``). The Tracker
  itself is never modified; its calls are cited as evidence.
- Upside Shot: cost gate from ADP snapshot files, youth + flash /
  clearing-room path from the same trait compute.

Shared rules (spec): healthy-sample floors (6 games / 50
opportunities) come from the trait compute itself; the veto layer
runs before any verb prints (sustained-elite cannot be a Fade, a
growing role vetoes a Fade, one tag per player per edition with
precedence Fade > Buy > Upside Shot).

A provider whose data is unavailable in the running environment
returns no candidates and a note: the edition ships with fewer calls,
never fabricated ones. Nothing here writes to any other system.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Mapping, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_POSITION_BAND_FALLBACK = {"WR": 3.29}


def _tracker_band() -> dict:
    """Per-position noise bands from the Tracker's own bands file
    (the same values impact_tracker.engine loads into BAND)."""
    path = os.path.join(BASE_DIR, "dashboard_services", "impact_tracker",
                        "data", "bands.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return {str(k): float(v) for k, v in json.load(fh).items()}
    except Exception:
        return dict(_POSITION_BAND_FALLBACK)


_SUFFIXES = (" jr", " sr", " ii", " iii", " iv", " v")


def _norm_name(name: Any) -> str:
    n = str(name or "").strip().lower().replace(".", "")
    for suffix in _SUFFIXES:
        if n.endswith(suffix):
            n = n[: -len(suffix)]
            break
    return n


def _players_index() -> dict:
    """The shared players index, loaded the light way: the committed
    cache file directly, so generation never depends on the web
    stack's import graph. Falls back to the loader when available."""
    path = os.path.join(BASE_DIR, "cache", "players_index.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and data:
            return data
    except Exception:
        pass
    try:
        from utils.utils import load_players_index
        return load_players_index() or {}
    except Exception:
        return {}


def _name_to_id() -> dict:
    """Normalized player name -> Sleeper player_id, from the shared
    players index (the same index the Draft Database resolves with)."""
    out = {}
    for pid, info in _players_index().items():
        if not isinstance(info, Mapping):
            continue
        name = _norm_name(info.get("name"))
        if name:
            out.setdefault(name, str(pid))
    return out


# ── Provider 1: production traits (Fade gate 1, Buy channel 2) ──────

def trait_candidates(notes: list) -> dict:
    """{player_id: trait-compute result} from a fresh compute, or {}
    with a note when the production inputs are unavailable here."""
    try:
        from dashboard_services.value_profiles import compute_value_profiles
        results = compute_value_profiles(store=False)
    except Exception as exc:  # DB / payload unavailable in this env
        notes.append(f"traits provider unavailable: {type(exc).__name__}")
        return {}
    out = {}
    for fmt in ("1qb", "sf"):
        for r in results.get(fmt) or []:
            out.setdefault(str(r.get("id")), r)
    if not out:
        notes.append("traits provider returned no results")
    return out


def _role_growing(result: Mapping[str, Any]) -> Optional[bool]:
    """Role trend from the trait compute's healthy snap reads:
    last-4 healthy snap share vs the healthy-season share."""
    last4 = result.get("snap_last4_h")
    season = result.get("snap_h")
    if last4 is None or season is None:
        return None
    try:
        return float(last4) > float(season) + 2.0
    except (TypeError, ValueError):
        return None


def _fade_from_traits(results: Mapping[str, dict], notes: list) -> list:
    calls = []
    for pid, r in results.items():
        if "TD-Propped" not in (r.get("prod_traits") or []):
            continue
        # Veto: sustained elite (Blue Chip with a top-3 positional PPG
        # rank) cannot be a Fade.
        if r.get("primary") == "Blue Chip" and (r.get("ppg_rank") or 99) <= 3:
            notes.append(f"fade veto (sustained elite): {r.get('name')}")
            continue
        # Veto: a growing role kills the Fade.
        if _role_growing(r):
            notes.append(f"fade veto (role growing): {r.get('name')}")
            continue
        # Corroboration: measurable healthy-sample decline.
        decay = r.get("ppg_decay_h")
        if decay is None or float(decay) > -0.05:
            notes.append(f"fade no corroboration: {r.get('name')}")
            continue
        evidence = []
        td_oe = r.get("td_oe")
        if td_oe is not None:
            evidence.append(
                f"Touchdowns ran {float(td_oe):+.1f} over expectation, "
                "top-decile at his position")
        evidence.append("Production was TD-led on a flat or shrinking role")
        evidence.append(
            f"Healthy-sample PPG already down {abs(float(decay)) * 100:.0f}% "
            "on the same role")
        calls.append({
            "player_id": pid, "name": r.get("name"),
            "position": r.get("position"), "team": r.get("team"),
            "verb": "Fade",
            "confidence": "High" if (r.get("tdoe_pct") or 0) >= 0.97
            else "Medium",
            "evidence": evidence[:3],
            "trigger": ("Changes if his role expands to a career-high share "
                        "in camp, or the TD rate normalizes while PPG "
                        "holds over the first 4 weeks"),
            "legs": ["td_propped_trait", "perf_declining"],
        })
    return calls


def _buy_from_traits(results: Mapping[str, dict], notes: list) -> list:
    calls = []
    for pid, r in results.items():
        if "Due for More" not in (r.get("prod_traits") or []):
            continue
        calls.append({
            "player_id": pid, "name": r.get("name"),
            "position": r.get("position"), "team": r.get("team"),
            "verb": "Buy",
            "confidence": "Medium",
            "evidence": [
                "His role grades well ahead of the production it has "
                "produced so far (Due for More)",
                "The expected-production gap is still open in the "
                "recent half of the sample",
            ],
            "trigger": ("Changes if the role shrinks in camp or a "
                        "teammate takes the vacated work"),
            "legs": ["due_for_more_trait"],
        })
    return calls


# ── Provider 2: Tracker inheritance, summed (Buy channel 1) ─────────

_INHERIT_RE = re.compile(r"inheritance \+([0-9]+(?:\.[0-9]+)?) pts")


def tracker_inheritance(notes: list) -> dict:
    """{name: {summed_pts, position, team, evidence[], trigger}} across
    every departure event in the Tracker's frozen calls feed."""
    path = os.path.join(BASE_DIR, "dashboard_services", "impact_tracker",
                        "data", "calls.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            feed = json.load(fh)
    except Exception as exc:
        notes.append(f"tracker feed unavailable: {type(exc).__name__}")
        return {}
    out: dict = {}
    for event in feed.get("events") or []:
        for subj in event.get("subjects") or []:
            if subj.get("role") != "departure":
                continue
            pts = None
            for line in subj.get("evidence") or []:
                m = _INHERIT_RE.search(str(line))
                if m:
                    pts = float(m.group(1))
                    break
            if pts is None:
                continue
            name = str(subj.get("name") or "")
            slot = out.setdefault(name, {
                "summed_pts": 0.0, "position": subj.get("pos"),
                "team": subj.get("team"), "evidence": [],
                "trigger": subj.get("trigger"),
                "events": 0,
            })
            slot["summed_pts"] += pts
            slot["events"] += 1
            for line in subj.get("evidence") or []:
                if "vacating" in str(line) or "inheritance" in str(line):
                    if line not in slot["evidence"]:
                        slot["evidence"].append(line)
    return out


def _buy_from_tracker(notes: list) -> list:
    band = _tracker_band()
    name_to_id = _name_to_id()
    calls = []
    for name, slot in tracker_inheritance(notes).items():
        pos = str(slot.get("position") or "").upper()
        threshold = band.get(pos)
        if threshold is None:
            notes.append(f"buy tracker: no band for {pos} ({name})")
            continue
        if slot["summed_pts"] < threshold:
            continue  # inside the noise band on the SUM: no call
        pid = name_to_id.get(_norm_name(name))
        if not pid:
            notes.append(f"buy tracker: unresolved player id for {name}")
            continue
        evidence = [str(e) for e in slot["evidence"][:2]]
        if slot["events"] > 1:
            evidence.append(
                f"Summed across {slot['events']} departures from his room: "
                f"+{slot['summed_pts']:.1f} opportunity points")
        else:
            evidence.append(
                f"Inheritance of +{slot['summed_pts']:.1f} opportunity "
                "points clears the position noise band")
        calls.append({
            "player_id": pid, "name": name, "position": pos,
            "team": slot.get("team"), "verb": "Buy",
            "confidence": "Medium",
            "evidence": evidence[:3],
            "trigger": slot.get("trigger") or (
                "Changes if the team adds a replacement who re-takes "
                "the vacated share"),
            "legs": ["tracker_inheritance_summed"],
        })
    return calls


# ── Provider 3: Upside Shot (cost + youth + ceiling/path) ───────────

def _startup_adp(notes: list) -> dict:
    """{player_id: startup ADP (avg pick)} from the newest snapshot
    file in data/ (keyed by player id, written by the ADP service)."""
    data_dir = os.path.join(BASE_DIR, "data")
    try:
        files = sorted(f for f in os.listdir(data_dir)
                       if f.startswith("league_adp_startup_1qb_"))
    except OSError:
        return {}
    if not files:
        return {}
    try:
        with open(os.path.join(data_dir, files[-1]),
                  "r", encoding="utf-8") as fh:
            rows = json.load(fh)
    except Exception:
        return {}
    out = {}
    if isinstance(rows, Mapping):
        for pid, row in rows.items():
            if isinstance(row, Mapping) and row.get("avg_pick"):
                out[str(pid)] = float(row["avg_pick"])
    return out


def _upside_from_traits(results: Mapping[str, dict], notes: list) -> list:
    adp = _startup_adp(notes)
    if not adp:
        notes.append("upside provider: no ADP snapshot file")
        return []
    calls = []
    for pid, r in results.items():
        pos = str(r.get("position") or "").upper()
        age = r.get("age")
        if age is None:
            continue
        age_cap = 25 if pos == "RB" else 26
        if float(age) > age_cap or pos not in ("RB", "WR", "TE"):
            continue
        cost = adp.get(str(pid))
        if cost is None or cost <= 120:
            continue  # cost gate: startup ADP outside the top 120
        # Ceiling evidence: healthy PPG at least 25% above his raw
        # season PPG (the _flash shape), from the trait compute.
        ppg_h, ppg_raw = r.get("ppg_cur_h"), r.get("ppg_raw")
        flash = (ppg_h is not None and ppg_raw not in (None, 0)
                 and float(ppg_h) >= 1.25 * float(ppg_raw))
        # Path: a clearing room (tracker inheritance, any size) or a
        # Next Man Up shape among his earned traits.
        path = ("Next Man Up" in (r.get("also_earned_traits") or [])
                or "Next Man Up" in (r.get("prod_traits") or []))
        if not flash and not path:
            continue
        if not flash:
            notes.append(f"upside no ceiling evidence: {r.get('name')}")
            continue
        calls.append({
            "player_id": pid, "name": r.get("name"), "position": pos,
            "team": r.get("team"), "verb": "Upside Shot",
            "confidence": "Speculative",
            "evidence": [
                f"Costs almost nothing: startup ADP {cost:.0f}, outside "
                "the top 120",
                "Healthy-sample production already flashed starter "
                "level in a smaller role",
            ],
            "trigger": ("Changes if the path closes (the starter ahead "
                        "extends, or the team drafts/signs over him) "
                        "or his cost rises out of the late band"),
            "cost": {"startup_adp": cost},
            "legs": ["cost_gate", "flash"],
        })
    return calls


# ── Edition assembly ────────────────────────────────────────────────

def generate_edition(season: int, as_of: str, expiry: str) -> dict:
    """Run every provider, apply precedence, return (edition, notes)."""
    notes: list = []
    results = trait_candidates(notes)
    if not results:
        notes.append(
            "trajectory/readiness confirmation legs unavailable in this "
            "environment: Fade, Due for More and Upside gates cannot "
            "fire, and tracker-inheritance Buys rest on the summed "
            "band test alone")
    candidates = []
    candidates += _fade_from_traits(results, notes)
    candidates += _buy_from_traits(results, notes)
    candidates += _buy_from_tracker(notes)
    candidates += _upside_from_traits(results, notes)
    precedence = {"Fade": 0, "Buy": 1, "Upside Shot": 2}
    by_player: dict = {}
    for call in sorted(candidates,
                       key=lambda c: precedence.get(c["verb"], 9)):
        by_player.setdefault(str(call["player_id"]), call)
    calls = sorted(by_player.values(),
                   key=lambda c: (precedence.get(c["verb"], 9),
                                  str(c.get("name") or "")))
    edition = {
        "edition": f"{season}-preseason",
        "season": int(season),
        "asOf": as_of,
        "expiry": expiry,
        "calls": calls,
    }
    return edition, notes


def write_edition(edition: Mapping[str, Any]) -> dict:
    """Freeze the edition snapshot, point current_edition.json at it,
    and append one ledger entry per call. Append-only: existing ledger
    entries are never edited."""
    from dashboard_services import br_tags
    os.makedirs(br_tags.EDITIONS_DIR, exist_ok=True)
    edition_id = str(edition["edition"])
    snapshot_path = os.path.join(br_tags.EDITIONS_DIR, edition_id + ".json")
    with open(snapshot_path, "w", encoding="utf-8") as fh:
        json.dump(edition, fh, indent=1)
    with open(br_tags.CURRENT_PATH, "w", encoding="utf-8") as fh:
        json.dump(edition, fh, indent=1)
    ledger = br_tags.load_ledger()
    existing = {(e.get("edition"), str(e.get("player_id")))
                for e in ledger["entries"]}
    added = 0
    for call in edition.get("calls") or []:
        key = (edition_id, str(call.get("player_id")))
        if key in existing:
            continue
        ledger["entries"].append({
            "edition": edition_id,
            "season": edition.get("season"),
            "player_id": str(call.get("player_id")),
            "name": call.get("name"), "verb": call.get("verb"),
            "confidence": call.get("confidence"),
            "evidence": call.get("evidence"),
            "trigger": call.get("trigger"),
            "cost": call.get("cost"),
            "asOf": edition.get("asOf"), "expiry": edition.get("expiry"),
            "status": "published", "grade": None, "grade_reason": None,
        })
        added += 1
    with open(br_tags.LEDGER_PATH, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=1)
    return {"edition": edition_id, "calls": len(edition.get("calls") or []),
            "ledger_added": added}
