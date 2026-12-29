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

Logic gates v2 (Kaedon directive, 2026-12-28): a call must be
predictive, evidence-backed, and NEVER obvious.

- Anti-obvious Buy gate: a player priced elite at his position
  (redraft ADP <= 24 overall, or positional cost rank <= 12, TE
  <= 8) can NEVER be a Buy; there is no edge to claim at the top.
- Consensus disagreement, all types: BR's outlook must sit at
  least one full positional tier (12 ranks) from the player's
  cost tier in the claimed direction. Agreement = no call.
- Fade targets the popular flawed: the receiving-led RB leg
  (role composition) needs at least 2 of 4 fragility signals and
  is vetoed by elite receiving efficiency; a one-leg Fade on a
  consensus-expensive player never prints.
- Price anchoring (Kaedon directive, 2026-12-28 follow-up): EVERY
  call of every type is based on the player's CURRENT draft price
  and value. Each call carries a cost stamp captured at generation
  (redraft ADP + positional cost rank from the newest Sleeper
  season file, plus Kaedon's own served value where his system
  has it), printed in the evidence and stored in the ledger. No
  cost stamp, no call. A Fade additionally must be price-relative:
  it prints only when the player is priced at least one full tier
  ABOVE his sustainability-adjusted outlook (prior PPG with the
  TD surplus removed, the backtest's adjusted rank). A flawed
  profile that is already cheap is not a Fade.
- Upside Shot elite-cost veto (Kaedon directive, 2026-12-28
  follow-up): the Upside Shot claim is cost-defined, so a player
  his own served values already price elite at his position
  (served positional value rank inside the top 12) has
  graduated out of the claim and can NEVER be an Upside Shot,
  whatever his redraft ADP or his opportunity path says. The
  veto runs in both Upside providers and again at edition
  assembly, so no path into the tag bypasses it.
- Upside Shot gate v2 (2026-12-29 discovery study, see the spec's
  "Upside Shot discovery study" section): the v1 gate required a
  6-week window AND a tracked departure path, and the two almost
  never coincide (2 players in the 2023+ replication), which is
  why the verb printed ~0 calls. The study re-ran every signal
  family on 2020-2025 transitions against two outcomes
  (starter-level production; finishing 2+ tiers above cost).
  What replicated: the 6-week flash alone (35.3% starter-level,
  n=119 graded) and Kaedon's own prospect grades - a top-10%
  grade within his draft class at his position hit 30.3%
  (n=122) and, paired with a 3-week starter-level flash, 41.8%
  (n=67, above the pool in all six transitions). What failed:
  the age-cliff heir (0/11), team changers into thin rooms
  (12.0% vs 14.5% stayers), return-from-injury at late cost
  (9.2%), and everything past ADP ~300 (pool 4.2%; even
  top-10% prospect grades went 0/21 there). Gate v2 is
  therefore: cost band ADP 109-300 (ceiling new), the age caps,
  the elite veto, and EITHER the 6-week film flash (path no
  longer required) OR the prospect crossover (top-10% class
  grade + a 3-week flash). The union graded 40.6% starter-level
  (n=69) at ~12 candidates per edition in the backtest frame.
- Backtest (2024 data -> 2025 tags, graded on 2025, see
  scripts/backtest_br_tags.py): Fade 2 hit / 2 partial / 0 miss
  vs a 37% same-cost baseline hit rate; Upside 70% vs 63%
  baseline. The two constructible Buy proxies both LOST to
  baseline, so no production-vs-price Buy leg ships: Buy remains
  Tracker-inheritance / Due-for-More only, behind the elite and
  disagreement gates, graded live in its first season.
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


def _fade_from_traits(results: Mapping[str, dict], notes: list,
                      feats: Optional[Mapping] = None,
                      cost: Optional[Mapping] = None,
                      cost_rank: Optional[Mapping] = None,
                      served: Optional[Mapping] = None) -> list:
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
        # Corroboration: measurable healthy-sample decline. The
        # decay must be a plausible fraction: values beyond -75%
        # are ratio artifacts from near-zero healthy baselines in
        # the trait compute (seen live 2026-12-28: -1653% and
        # -3095% "declines"), not evidence, and they would print
        # nonsense in the evidence line.
        decay = r.get("ppg_decay_h")
        if decay is None or float(decay) > -0.05 or float(decay) < -0.75:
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
        call = {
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
        }
        # Price anchoring: a TD-Propped profile alone is not a Fade.
        # Without the price gate's inputs the call cannot print.
        if feats is None or cost is None or cost_rank is None:
            notes.append(
                f"fade blocked (price gate inputs unavailable): "
                f"{r.get('name')}")
            continue
        if not fade_price_gate(call, feats, cost, cost_rank,
                               served or {}, notes):
            continue
        calls.append(call)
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
            "outlook_ppg": r.get("ppg_cur_h"),
        })
    return calls


# ── Provider 2: Tracker inheritance, summed (Buy channel 1) ─────────

_INHERIT_RE = re.compile(r"inheritance \+([0-9]+(?:\.[0-9]+)?) pts")
_CHART_RE = re.compile(
    r"chart (?:QB|RB|WR|TE)(\d+) -> (?:projected \S+ )?"
    r"(?:QB|RB|WR|TE)(\d+)")


def _chart_transition(lines) -> Optional[tuple]:
    """(steps_up, best_after_rank, line) from a subject's Stage 1
    chart line ('representative 2025 chart WR3 -> WR2 among the
    remaining room'), or None when no chart line parses. A step up
    means his own depth-chart rank improves into the opened room -
    the shape the 2026-12-28 pattern study (P14) found converts
    at 69.8%, vs 46.2% (a same-cost-baseline rate) for an
    incumbent whose chart rank does not move; since 2026-12-29
    only the stepping-up shape can print a Buy."""
    for line in lines or []:
        m = _CHART_RE.search(str(line))
        if m:
            before, after = int(m.group(1)), int(m.group(2))
            return (after < before, after, str(line))
    return None


def tracker_inheritance(notes: list) -> dict:
    """{name: {summed_pts, position, team, evidence[], trigger,
    step_up, chart_line}} across every departure event in the
    Tracker's frozen calls feed."""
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
                "events": 0, "step_up": False, "chart_line": None,
            })
            slot["summed_pts"] += pts
            slot["events"] += 1
            chart = _chart_transition(subj.get("evidence") or [])
            if chart is not None:
                if chart[0]:
                    slot["step_up"] = True
                if slot["chart_line"] is None:
                    slot["chart_line"] = chart[2]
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
        # Shape refinement (2026-12-28 pattern study, P14): the
        # stepping-up heir - his own chart rank improves into the
        # opened room - converted at 69.8% across the valid
        # transitions. VOLUME DISCIPLINE (2026-12-29 rate-vs-volume
        # curve, same P14 pool): an incumbent whose chart rank does
        # not move graded 46.2% against a 43.6% same-cost baseline
        # - no edge at ANY inherited size (size tranches 50.0% /
        # 36.4% / 50.0% for <25 / 25-50 / 50+ inherited opp), so
        # the old "incumbent at twice the band" route was buying
        # volume without edge and is removed: step-up only.
        # Stepping-up size tranches are flat too (72.4% / 75.0% /
        # 50.0%, the last on n=6), so no size tightening applies
        # to the heirs who remain.
        if not slot.get("step_up"):
            continue  # incumbent: no call at any inheritance size
        if slot["summed_pts"] < threshold:
            continue  # inside the noise band: no call
        pid = name_to_id.get(_norm_name(name))
        if not pid:
            notes.append(f"buy tracker: unresolved player id for {name}")
            continue
        evidence = [str(e) for e in slot["evidence"][:2]]
        if slot.get("chart_line"):
            evidence.append(
                "His chart role steps up into the opened room: "
                + str(slot["chart_line"]).split("Role: ", 1)[-1])
        elif slot["events"] > 1:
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
            "summed_pts": slot["summed_pts"],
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


def _upside_from_traits(results: Mapping[str, dict], notes: list,
                        cost: Optional[Mapping] = None,
                        cost_rank: Optional[Mapping] = None,
                        served: Optional[Mapping] = None) -> list:
    rd_cost = cost or {}
    rd_rank = cost_rank or {}
    rd_served = served or {}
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
        if upside_elite_cost_veto(pid, rd_served, notes,
                                  r.get("name"), pos):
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
            "cost": {"startup_adp": cost, **cost_stamp(
                pid, rd_cost, rd_rank, rd_served)},
            "legs": ["cost_gate", "flash"],
        })
    return calls


# ── Provider 4: prior-season stats + redraft cost (file-based) ─────
# Pure file IO (committed Sleeper weekly-stat caches + the Sleeper
# season file's real redraft ADP), so these legs run in any
# environment that has the caches, including the jobs container.

_STAT_KEYS = ("pts_ppr", "rush_att", "rush_yd", "rush_td", "rec_tgt",
              "rec", "rec_yd", "rec_td", "pass_att", "pass_yd",
              "pass_td", "pass_int", "off_snp", "tm_off_snp")


def season_stats(season: int, notes: list):
    """({pid: season aggregates}, {pid: {week: pts_ppr}}) for a full
    season. Fewer than 15 weekly files = incomplete: returns empty
    with a note rather than grading calls on a partial season."""
    import gzip
    from collections import defaultdict
    base = os.path.join(BASE_DIR, "cache", "sleeper_stats")
    agg: dict = {}
    weekly: dict = {}
    weeks = 0
    for wk in range(1, 18):
        rows = None
        for suffix, opener in ((".json.gz", gzip.open), (".json", open)):
            path = os.path.join(
                base, f"sleeper_stats_s{season}_w{wk}{suffix}")
            if os.path.exists(path):
                try:
                    with opener(path, "rt", encoding="utf-8") as fh:
                        rows = json.load(fh)
                except Exception:
                    rows = None
                break
        if not isinstance(rows, dict):
            continue
        weeks += 1
        for pid, r in rows.items():
            if not r or not r.get("pts_ppr"):
                continue
            a = agg.setdefault(str(pid), defaultdict(float))
            a["gp"] += 1
            for k in _STAT_KEYS:
                a[k] += float(r.get(k) or 0)
            weekly.setdefault(str(pid), {})[wk] = float(r["pts_ppr"])
    if weeks < 15:
        notes.append(
            f"season stats incomplete for {season}: {weeks}/17 weekly "
            "files; stats legs (receiving-led Fade, window Upside, "
            "Buy disagreement) skipped, never graded on a partial "
            "season")
        return {}, {}
    return agg, weekly


def season_health(season: int, notes: list) -> dict:
    """{pid: {gp, ppg, opp, missed}} for a full season, counting a
    game only when the weekly row's gp flag is set (fallback:
    off_snp > 0). season_stats counts a game whenever the player
    scored, which reads a scoreless active week as missed and an
    IR week with a stray target as played; the injury-discount
    leg needs the honest count. Requires >= 15 weekly files, the
    same completeness bar as season_stats."""
    import gzip
    from collections import defaultdict
    base = os.path.join(BASE_DIR, "cache", "sleeper_stats")
    acc: dict = {}
    weeks = 0
    for wk in range(1, 19):
        rows = None
        for suffix, opener in ((".json.gz", gzip.open), (".json", open)):
            path = os.path.join(
                base, f"sleeper_stats_s{season}_w{wk}{suffix}")
            if os.path.exists(path):
                try:
                    with opener(path, "rt", encoding="utf-8") as fh:
                        rows = json.load(fh)
                except Exception:
                    rows = None
                break
        if not isinstance(rows, dict):
            continue
        weeks += 1
        for pid, r in rows.items():
            if not r:
                continue
            played = r.get("gp")
            if played is None:
                played = 1 if float(r.get("off_snp") or 0) > 0 else 0
            if not played:
                continue
            a = acc.setdefault(str(pid), defaultdict(float))
            a["gp"] += 1
            a["pts"] += float(r.get("pts_ppr") or 0)
            a["opp"] += (float(r.get("rush_att") or 0)
                         + float(r.get("rec_tgt") or 0)
                         + float(r.get("pass_att") or 0))
    if weeks < 15:
        notes.append(
            f"season health incomplete for {season}: {weeks} weekly "
            "files; injury-discount leg skipped, never graded on a "
            "partial season")
        return {}
    return {pid: {"gp": int(a["gp"]),
                  "ppg": a["pts"] / a["gp"] if a["gp"] else 0.0,
                  "opp": a["opp"], "missed": weeks - int(a["gp"])}
            for pid, a in acc.items()}


def _buy_from_injury_discount(health: Mapping, index: Mapping,
                              cost_rank: Mapping, season: int,
                              notes: list) -> list:
    """Buy channel: the injury discount (Kaedon's definition: a
    player who was already in a good position, got hurt, and is
    priced for the missed time instead of the level). Entry needs
    a real role when healthy (healthy-PPG rank inside the starter
    band) and missed time; the call only prints when the market
    prices him at least one full tier below that healthy level -
    the discount IS the edge (undiscounted injured players graded
    11.7% hits in the study; the discount is what the market got
    wrong). Two paths: the main path (8+ games played) and a
    severe path (4-7 games, real opportunity, rank on the short
    sample), capped at Medium confidence - its graded n is thin.
    A discount deeper than INJURY_MAX_RANK_GAP ranks is also
    blocked: past that depth the market is pricing information,
    not missed time (the 20+ tranche graded under baseline).
    Prior injury history is deliberately NOT an input: the study
    found it does not predict next-season outcomes."""
    from collections import defaultdict
    by_pos_main: dict = defaultdict(list)
    by_pos_sev: dict = defaultdict(list)
    for pid, h in health.items():
        pos = str((index.get(pid) or {}).get("pos") or "").upper()
        if pos not in INJURY_STARTER_RANK or not h.get("gp"):
            continue
        if h["gp"] >= 6:
            by_pos_main[pos].append((pid, h))
        if h["gp"] >= 4:
            by_pos_sev[pos].append((pid, h))
    ranks: dict = {}
    for pos, group in by_pos_main.items():
        for i, (pid, _h) in enumerate(
                sorted(group, key=lambda x: -x[1]["ppg"]), 1):
            ranks.setdefault(pid, {})["main"] = i
    for pos, group in by_pos_sev.items():
        for i, (pid, _h) in enumerate(
                sorted(group, key=lambda x: -x[1]["ppg"]), 1):
            ranks.setdefault(pid, {})["sev"] = i
    calls = []
    for pid, h in health.items():
        info = index.get(pid) or {}
        pos = str(info.get("pos") or "").upper()
        band = INJURY_STARTER_RANK.get(pos)
        if band is None or h.get("missed", 0) < INJURY_MIN_MISSED:
            continue
        r = ranks.get(pid) or {}
        main = (h["gp"] >= INJURY_MAIN_MIN_GAMES
                and r.get("main") is not None and r["main"] <= band)
        severe = (not main
                  and h["gp"] <= INJURY_SEVERE_MAX_GAMES
                  and h.get("opp", 0) >= INJURY_SEVERE_MIN_OPP
                  and r.get("sev") is not None and r["sev"] <= band)
        if not (main or severe):
            continue
        healthy_rank = r["main"] if main else r["sev"]
        crank = cost_rank.get(str(pid))
        if crank is None:
            continue
        if (_tier(crank) or 9) - (_tier(healthy_rank) or 9) < 1:
            notes.append(
                f"injury buy blocked (market did not discount him a "
                f"full tier below his healthy level): "
                f"{info.get('name')} healthy {pos}{healthy_rank}, "
                f"costs {pos}{crank}")
            continue
        if crank - healthy_rank > INJURY_MAX_RANK_GAP:
            notes.append(
                f"injury buy blocked (discount too deep to read as "
                f"mispricing: priced {crank - healthy_rank} ranks "
                f"below his healthy level, past the "
                f"{INJURY_MAX_RANK_GAP}-rank ceiling where the "
                f"graded tranche falls under the same-cost "
                f"baseline): {info.get('name')} healthy "
                f"{pos}{healthy_rank}, costs {pos}{crank}")
            continue
        evidence = [
            f"Missed {h['missed']:.0f} games in {season}; in the "
            f"{h['gp']:.0f} he played he produced {h['ppg']:.1f} "
            f"PPG, {pos}{healthy_rank} by rate",
            f"The discount is the opportunity: he is priced "
            f"{pos}{crank}, a full tier below the "
            f"{pos}{healthy_rank} level he produced at when he "
            f"played",
        ]
        call = {
            "player_id": str(pid), "name": info.get("name"),
            "position": pos, "team": info.get("team"),
            "verb": "Buy", "confidence": "Medium",
            "evidence": evidence,
            "trigger": ("Changes if he is not a full participant "
                        "when camp opens, or the team adds a "
                        "replacement for his role"),
            "legs": ["injury_discount"],
            "outlook_ppg": h["ppg"],
        }
        if severe:
            call["evidence"] = evidence + [
                f"Short healthy sample ({h['gp']:.0f} games): the "
                "call is sized at Medium confidence for that reason"]
            call["confidence_cap"] = "Medium"
        calls.append(call)
    return calls


def redraft_cost(season: int, notes: list) -> dict:
    """{player_id: Sleeper redraft ADP (PPR)} from the newest season
    projection file in cache/. Real market price; {} with a note
    when the file is absent (cost gates then block, never guess)."""
    import glob
    files = sorted(glob.glob(os.path.join(
        BASE_DIR, "cache", f"sleeper_season_proj_v2_{season}_*.json")))
    if not files:
        notes.append(f"no Sleeper season file for {season}: cost "
                     "gates cannot verify, Buys blocked")
        return {}
    try:
        with open(files[-1], "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        notes.append(f"cost file unreadable: {type(exc).__name__}")
        return {}
    out = {}
    for pid, row in data.items():
        adp = ((row or {}).get("raw_stats") or {}).get("adp_ppr")
        try:
            adp = float(adp)
        except (TypeError, ValueError):
            continue
        if 0 < adp < 900:
            out[str(pid)] = adp
    return out


def redraft_cost_source(season: int) -> Optional[str]:
    """Basename of the Sleeper season file redraft_cost() reads for
    ``season`` (the newest by name, i.e. the latest-dated snapshot):
    the edition's cost basis, stamped so 'current price' is
    auditable rather than asserted."""
    import glob
    files = sorted(glob.glob(os.path.join(
        BASE_DIR, "cache", f"sleeper_season_proj_v2_{season}_*.json")))
    return os.path.basename(files[-1]) if files else None


def served_values(notes: list, as_of: Optional[str] = None):
    """({player_id: served-value row}, stamp) from Kaedon's own
    served values: ``player_value_history`` source='model', the
    FC + DynastyProcess + WLS composite the site itself serves
    (standing rule, 2026-12-28: always his data and numbers for
    claims, tags, gates and pricing, never an outside source alone
    where his exist). The snapshot is the latest on or before
    ``as_of`` (the edition's cost basis date; the newest snapshot
    when no date is given). Ranks are computed the way the site's
    own snapshot reader computes them: overall and positional
    ranks by the 1QB ``value`` column, descending, over player
    rows only (draft-pick rows in the table are not players and
    hold no rank). {} with a note when no snapshot is readable
    in this environment: served fields then stay off the cost
    stamp; they are never guessed and never backfilled from an
    outside source."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            if as_of:
                row = conn.execute(
                    "SELECT MAX(as_of_date) AS d FROM "
                    "player_value_history WHERE source = 'model' "
                    "AND as_of_date <= %s",
                    (str(as_of),)).fetchone()
            else:
                row = conn.execute(
                    "SELECT MAX(as_of_date) AS d FROM "
                    "player_value_history WHERE source = 'model'"
                ).fetchone()
            snap = row and row["d"]
            if not snap:
                notes.append(
                    "served values: no player_value_history "
                    "snapshot on or before the cost basis date: "
                    "cost stamps carry ADP only this edition")
                return {}, {}
            rows = conn.execute(
                "SELECT player_id, position, value, redraft_value "
                "FROM player_value_history WHERE source = 'model' "
                "AND as_of_date = %s AND value > 0",
                (snap,)).fetchall()
    except Exception as exc:
        notes.append(f"served values unreadable: {type(exc).__name__}")
        return {}, {}
    recs = []
    for r in rows or []:
        # Draft-pick rows sit in the same table with their own
        # values; the site's served ranks are player ranks (Golden
        # is OVR 17 among players, 28 counting pick rows), so pick
        # rows never enter the served map or either ranking.
        if str(r["position"] or "").upper() == "PICK":
            continue
        try:
            v = float(r["value"])
        except (TypeError, ValueError):
            continue
        rv = r.get("redraft_value") if hasattr(r, "get") else None
        try:
            rv = float(rv) if rv is not None else None
        except (TypeError, ValueError):
            rv = None
        recs.append({"pid": str(r["player_id"]),
                     "position": r["position"], "value": v,
                     "redraft": rv})
    recs.sort(key=lambda x: -x["value"])
    out: dict = {}
    pos_counts: dict = {}
    for i, rec in enumerate(recs, 1):
        pos = str(rec["position"] or "").upper()
        prank = None
        if pos and pos != "PICK":
            pos_counts[pos] = pos_counts.get(pos, 0) + 1
            prank = pos_counts[pos]
        out[rec["pid"]] = {
            "served_value": rec["value"],
            "served_pos_rank": prank,
            "served_overall_rank": i,
            "served_redraft_value": rec["redraft"],
        }
    stamp = {"source": "player_value_history (source='model')",
             "as_of": str(snap)}
    return out, stamp


def prospect_grades(notes: list) -> dict:
    """{player_id: {score, year, pct}} from Kaedon's own prospect
    model archive (prospect_class_archive, the same table the
    Prospects page serves): one capital-free college grade per
    drafted player, joined by sleeper_id, with ``pct`` the
    grade's percentile inside his (draft class, position) -
    the within-class ranking the discovery study tested. {}
    with a note when the DB is unreachable in this environment:
    the prospect path then cannot fire, never guesses."""
    if not os.getenv("DATABASE_URL"):
        notes.append("prospect grades unavailable: no DATABASE_URL "
                     "in this environment; prospect Upside path "
                     "cannot fire")
        return {}
    try:
        from dashboard_services.db import get_conn
        with get_conn(retries=1) as conn:
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute(
                    "SELECT sleeper_id, prospect_score, "
                    "draft_class_year, position "
                    "FROM prospect_class_archive "
                    "WHERE sleeper_id IS NOT NULL "
                    "AND prospect_score IS NOT NULL")
                rows = cur.fetchall()
    except Exception as exc:
        notes.append(f"prospect grades unavailable: "
                     f"{type(exc).__name__}; prospect Upside "
                     "path cannot fire")
        return {}
    import bisect
    from collections import defaultdict
    by_class: dict = defaultdict(list)
    raw: dict = {}
    for row in rows:
        # The app's pooled connections return dict rows; a bare
        # connection returns tuples. Read either - unpacking a
        # dict would iterate its keys and silently empty the map
        # (caught in the first container generation, 2026-12-29:
        # the path reported "no rows" on a full table).
        if isinstance(row, Mapping):
            sid, score, year, pos = (row.get("sleeper_id"),
                                     row.get("prospect_score"),
                                     row.get("draft_class_year"),
                                     row.get("position"))
        else:
            sid, score, year, pos = row
        if sid is None or score is None:
            continue
        pos = str(pos or "").upper()
        if pos not in ("QB", "RB", "WR", "TE") or year is None:
            continue
        raw[str(sid)] = {"score": float(score), "year": int(year),
                         "pos": pos}
        by_class[(int(year), pos)].append(float(score))
    for scores in by_class.values():
        scores.sort()
    out = {}
    for pid, r in raw.items():
        scores = by_class[(r["year"], r["pos"])]
        r["pct"] = bisect.bisect_right(scores, r["score"]) / len(scores)
        out[pid] = r
    if not out:
        notes.append("prospect grades returned no rows; prospect "
                     "Upside path cannot fire")
    return out


def cost_stamp(pid: str, cost: Mapping, cost_rank: Mapping,
               served: Mapping) -> dict:
    """The current-price stamp every call must carry (Kaedon
    directive): redraft ADP + positional cost rank from the newest
    Sleeper season file, plus Kaedon's own served value
    (player_value_history source='model') where his system has a
    row for the player."""
    stamp: dict = {}
    adp = cost.get(str(pid))
    if adp is not None:
        stamp["adp"] = round(float(adp), 1)
    crank = cost_rank.get(str(pid))
    if crank is not None:
        stamp["cost_rank"] = crank
    m = served.get(str(pid)) or {}
    if m.get("served_value") is not None:
        stamp["served_value"] = m["served_value"]
        stamp["served_pos_rank"] = m.get("served_pos_rank")
        stamp["served_overall_rank"] = m.get("served_overall_rank")
    return stamp


def _cost_ranks(cost: Mapping[str, float], index: Mapping) -> dict:
    from collections import defaultdict
    by_pos: dict = defaultdict(list)
    for pid, adp in cost.items():
        pos = str((index.get(pid) or {}).get("pos") or "").upper()
        if pos in ("QB", "RB", "WR", "TE"):
            by_pos[pos].append((adp, pid))
    ranks = {}
    for _pos, lst in by_pos.items():
        for i, (_adp, pid) in enumerate(sorted(lst), 1):
            ranks[pid] = i
    return ranks


def _tier(rank, width: int = 12):
    if rank is None:
        return None
    return (int(rank) - 1) // width + 1


def _pct(values: list, v: float) -> float:
    if not values:
        return 0.0
    return sum(1 for x in values if x <= v) / len(values)


def stats_features(agg: Mapping, weekly: Mapping, index: Mapping,
                   asof_year: int = 2026):
    """Per-player features + per-position PPG distributions from
    season aggregates. Mirrors scripts/backtest_br_tags.py exactly;
    the backtest tuned these gates on 2024 -> 2025."""
    import bisect
    from collections import defaultdict
    feats: dict = {}
    for pid, a in agg.items():
        info = index.get(pid) or {}
        pos = str(info.get("pos") or "").upper()
        if pos not in ("QB", "RB", "WR", "TE"):
            continue
        opp = (a["pass_att"] + a["rush_att"]) if pos == "QB" else (
            a["rush_att"] + a["rec_tgt"])
        tds = a["rush_td"] + a["rec_td"] + (a["pass_td"] if pos == "QB" else 0)
        yards = a["rush_yd"] + a["rec_yd"] + (a["pass_yd"] if pos == "QB" else 0)
        age = None
        try:
            from datetime import date
            _m, _d, _y = str(info.get("bDay") or "").split("/")
            age = (date(asof_year, 9, 1) - date(int(_y), int(_m), int(_d))).days / 365.25
        except Exception:
            age = None
        feats[str(pid)] = {
            "pos": pos, "name": info.get("name"), "team": info.get("team"),
            "age": age, "gp": a["gp"], "opp": opp, "tds": tds,
            "rush_td": a["rush_td"], "rec_td": a["rec_td"],
            "yards": yards, "ppg": a["pts_ppr"] / a["gp"] if a["gp"] else 0.0,
            "rec_share": ((a["rec"] + a["rec_yd"] * 0.1 + a["rec_td"] * 6)
                          / a["pts_ppr"]) if a["pts_ppr"] else 0.0,
            "rush_att": a["rush_att"], "rush_yd": a["rush_yd"],
            "rec_tgt": a["rec_tgt"], "rec_yd": a["rec_yd"],
            "pts_ppr": a["pts_ppr"],
        }
    by_pos: dict = defaultdict(list)
    for f in feats.values():
        if f["gp"] >= 6 and f["opp"] >= 50:
            by_pos[f["pos"]].append(f)
    for pos, group in by_pos.items():
        rate = sum(g["tds"] for g in group) / max(1.0, sum(g["opp"] for g in group))
        for g in group:
            g["td_over"] = g["tds"] - g["opp"] * rate
        overs = [g["td_over"] for g in group]
        effs = [g["yards"] / g["opp"] for g in group]
        for g in group:
            g["td_over_pct"] = _pct(overs, g["td_over"])
            g["eff_pct"] = _pct(effs, g["yards"] / g["opp"])
    team_carries: dict = defaultdict(float)
    for f in feats.values():
        if f["pos"] == "RB" and f.get("team"):
            team_carries[f["team"]] += f["rush_att"]
    ypcs = [f["rush_yd"] / f["rush_att"] for f in feats.values()
            if f["pos"] == "RB" and f["gp"] >= 6 and f["rush_att"] >= 50]
    for _p in ("RB", "WR", "TE"):
        pool = [f for f in feats.values() if f["pos"] == _p
                and f["gp"] >= 6 and f["rec_tgt"] >= 30]
        ypts = sorted(f["rec_yd"] / f["rec_tgt"] for f in pool)
        for f in pool:
            f["rec_eff_pct"] = bisect.bisect(
                ypts, f["rec_yd"] / f["rec_tgt"]) / len(ypts)
    for f in feats.values():
        if f["pos"] == "RB" and f["rush_att"] > 0:
            tc = team_carries.get(f.get("team") or "", 0)
            f["carry_share"] = f["rush_att"] / tc if tc else None
            f["ypc_pct"] = _pct(ypcs, f["rush_yd"] / f["rush_att"])
    pos_ppgs: dict = {}
    for pos in ("QB", "RB", "WR", "TE"):
        group = sorted((f for f in feats.values()
                        if f["pos"] == pos and f["gp"] >= 6),
                       key=lambda f: -f["ppg"])
        for i, f in enumerate(group, 1):
            f["finish_rank"] = i
        pos_ppgs[pos] = sorted(f["ppg"] for f in group)
    # Sustainability-adjusted outlook (the backtest's adjusted rank):
    # PPG with the TD surplus removed (a negative surplus adds back),
    # ranked within the position. This is the outlook a Fade's price
    # is tested against.
    for pos in ("QB", "RB", "WR", "TE"):
        group = [f for f in feats.values()
                 if f["pos"] == pos and f["gp"] >= 6 and "td_over" in f]
        for f in group:
            f["adj_ppg"] = f["ppg"] - f["td_over"] * 6.0 / f["gp"]
        for i, f in enumerate(sorted(group, key=lambda f: -f["adj_ppg"]), 1):
            f["adj_rank"] = i
    return feats, pos_ppgs


def _outlook_tier(outlook_ppg, pos: str, pos_ppgs: Mapping):
    """Tier of an outlook PPG inside the prior-season PPG
    distribution at the position (rank from the top)."""
    import bisect
    dist = pos_ppgs.get(pos) or []
    if not dist or outlook_ppg is None:
        return None
    rank = len(dist) - bisect.bisect_left(dist, float(outlook_ppg)) + 1
    return _tier(rank)


def best_window(weekly_pts: Mapping, n: int = 6) -> float:
    pts = [float(weekly_pts.get(w, 0.0)) for w in range(1, 18)]
    return max((sum(pts[i:i + n]) / n for i in range(len(pts) - n + 1)),
               default=0.0)


# ── Logic gates v2 ──────────────────────────────────────────────────

ELITE_ADP = 24.0          # overall redraft ADP ceiling for a Buy
ELITE_POS_RANK = {"QB": 12, "RB": 12, "WR": 12, "TE": 8}
FADE_POPULAR_RANK = 24    # top-2 positional tiers: the popular flawed
UPSIDE_ADP = 109.0        # round 10+ in a 12-team draft
UPSIDE_ADP_CEILING = 300.0  # gate v2: past ~300 the starter-level
                            # rate is noise (pool 4.2%; prospect
                            # top-10% grades 0/21) - no call lives
                            # in the deep tail, however good the
                            # profile looks
UPSIDE_PROSPECT_PCT = 0.90  # gate v2 prospect crossover: Kaedon's
                            # prospect grade inside the top 10% of
                            # his draft class at his position
                            # (prospect_class_archive percentile)
UPSIDE_ELITE_SERVED_POS_RANK = 12  # served positional value rank
                                   # (player_value_history 'model')
                                   # inside the top 12 = priced elite:
                                   # graduated out of the Upside Shot
STARTER_WINDOW = {"QB": 18.0, "RB": 13.0, "WR": 13.0, "TE": 10.0}
# Receiving-led Fade recalibration (2026-12-28 pattern study,
# Test B): the old 0.40 receiving-share entry did not separate -
# pooled next-season bad outcomes were 44.3% receiving-led vs
# 43.6% workload-led. What separates is the STACK: entry at 0.45
# plus at least 2 fragility signals, with a sustainable-base veto
# (a back who still owns >= 55% of his team's carries AND >= 5
# rushing TDs has the base Kaedon's definition requires; that
# group broke at 15.0% vs 48.1% without it). The recalibrated
# rule graded 75.0% hits on popular backs vs the 42.4% baseline
# (old rule 53.8%); see scripts/backtest_br_tag_legs.py.
RECEIVING_LED_MIN_SHARE = 0.45
SUSTAINABLE_BASE_CARRY_SHARE = 0.55
SUSTAINABLE_BASE_RUSH_TD = 5
# Injury-discount Buy (2026-12-28 pattern study, Test A): a real
# role when healthy + missed time + the market pricing him at
# least one full tier below his healthy level graded 48.9% hits
# vs a 39.1% same-cost baseline across 2020-2025 transitions.
# Prior injury HISTORY did not predict worse outcomes (hit rates
# flat across 0 / 1 / 2+ prior injury seasons), so history is
# never an input to this leg - only the current season's missed
# time and the discount it created.
INJURY_STARTER_RANK = {"QB": 24, "RB": 36, "WR": 36, "TE": 18}
INJURY_MAIN_MIN_GAMES = 8
INJURY_MIN_MISSED = 4
INJURY_SEVERE_MAX_GAMES = 7
INJURY_SEVERE_MIN_OPP = 40
# Volume discipline (2026-12-29 rate-vs-volume curve, Test A pool):
# the discount's SIZE does not graduate the edge - a 2+ tier gap
# graded worse than a 1-tier gap (31.2% vs 42.3%) - but a discount
# deeper than 19 ranks stops reading as mispricing and starts
# reading as information (role lost, severity, age): the 20+ rank
# gap tranche graded 28.6%, BELOW the 33.5% same-cost baseline,
# while gaps of 6-19 graded 46.7%. The ceiling is set where the
# marginal tranche falls under baseline.
INJURY_MAX_RANK_GAP = 19


def upside_elite_cost_veto(pid: str, served: Mapping, notes: list,
                           name: Any = None,
                           pos: Optional[str] = None) -> bool:
    """Hard elite-cost veto for every Upside Shot (Kaedon directive,
    2026-12-28): the Upside Shot claim is cost-defined (a late-cost
    player whose ceiling is the point at that price), so a player
    Kaedon's own served values already price elite at his position
    has graduated out of the claim, regardless of the redraft ADP
    path or the opportunity-inheritance path that brought him here.
    Elite = served positional value rank (player_value_history
    source='model', the FC + DynastyProcess + WLS composite the
    site serves) inside the top UPSIDE_ELITE_SERVED_POS_RANK, read
    off the same served rows the cost stamp carries. No served
    row = his system does not price him elite, no veto. Returns
    True when vetoed (with a note).

    Both Upside providers call this before a call is built, and
    edition assembly re-checks the frozen stamp, so no path into
    the tag bypasses the veto."""
    row = served.get(str(pid)) or {}
    rank = row.get("served_pos_rank")
    if rank is None or int(rank) > UPSIDE_ELITE_SERVED_POS_RANK:
        return False
    notes.append(
        f"upside veto (priced elite by served value, "
        f"{pos or ''}{int(rank)}): {name}")
    return True


def fade_price_gate(call: dict, feats: Mapping, cost: Mapping,
                    cost_rank: Mapping, served: Mapping,
                    notes: list) -> bool:
    """Price anchoring for every Fade (Kaedon directive): a Fade is
    a price-relative claim, never a profile-only one. It prints only
    when ALL of these hold, tested against the CURRENT price:

    - a verifiable cost stamp exists (ADP + positional cost rank);
    - he is priced popular: cost rank inside the top
      FADE_POPULAR_RANK at his position (a flawed profile that is
      already cheap has nothing to fade);
    - the price sits above his sustainability-adjusted outlook by
      the spec's one-full-tier margin, in either of the backtest's
      two tuned forms: (i) his TD-adjusted outlook tier (PPG with
      the TD surplus removed) is at least one full tier below his
      cost tier, or (ii) the call carries the receiving-led leg and
      his cost tier is top-2, the structural form the backtest
      validated for that leg (the fragility stack IS the
      sustainability adjustment there).

    On a pass the full cost stamp (ADP, cost rank, served value) is
    attached to the call and a price note is set for the evidence.
    """
    pid = str(call["player_id"])
    pos = str(call.get("position") or "").upper()
    adp = cost.get(pid)
    crank = cost_rank.get(pid)
    if adp is None or crank is None:
        notes.append(
            f"fade blocked (no verifiable cost): {call.get('name')}")
        return False
    if crank > FADE_POPULAR_RANK:
        notes.append(
            f"fade blocked (not priced popular, nothing to fade at "
            f"that price): {call.get('name')} {pos}{crank}")
        return False
    f = feats.get(pid) or {}
    adj_rank = f.get("adj_rank")
    ctier = _tier(crank)
    adj_tier = _tier(adj_rank)
    form_i = (adj_tier is not None and ctier is not None
              and adj_tier >= ctier + 1)
    form_ii = ("receiving_led_role" in (call.get("legs") or [])
               and ctier is not None and ctier <= 2)
    if not (form_i or form_ii):
        notes.append(
            f"fade blocked (price does not sit a full tier above "
            f"the sustainability-adjusted outlook): "
            f"{call.get('name')} cost {pos}{crank} (tier {ctier}), "
            f"adjusted outlook rank {adj_rank} (tier {adj_tier})")
        return False
    call["cost"] = cost_stamp(pid, cost, cost_rank, served)
    if form_i:
        call["price_note"] = (
            f"TD-adjusted outlook {pos}{adj_rank}, a full tier "
            f"below the price")
    else:
        call["price_note"] = (
            "a top-tier price on a receiving-led profile the "
            "rushing evidence does not support")
    return True


def buy_gate(call: dict, feats: Mapping, pos_ppgs: Mapping,
             cost: Mapping, cost_rank: Mapping, notes: list,
             served: Optional[Mapping] = None) -> bool:
    """Anti-obvious + consensus-disagreement gates for every Buy.
    Returns False (with a note) when the call may not print. The
    disagreement margin is computed against the CURRENT price: the
    cost map is the newest Sleeper season file at generation time
    (see the edition's costBasis stamp)."""
    pid = str(call["player_id"])
    pos = str(call.get("position") or "").upper()
    adp = cost.get(pid)
    crank = cost_rank.get(pid)
    if adp is None or crank is None:
        notes.append(f"buy blocked (no verifiable cost): {call.get('name')}")
        return False
    if adp <= ELITE_ADP or crank <= ELITE_POS_RANK.get(pos, 12):
        notes.append(
            f"buy veto (priced elite, no edge to claim): "
            f"{call.get('name')} ADP {adp:.0f}, {pos}{crank}")
        return False
    f = feats.get(pid)
    outlook = call.get("outlook_ppg")
    if outlook is None and f is not None and call.get("summed_pts"):
        outlook = f["ppg"] + float(call["summed_pts"])
    otier = _outlook_tier(outlook, pos, pos_ppgs)
    ctier = _tier(crank)
    if otier is None or ctier is None or otier > ctier - 1:
        notes.append(
            f"buy blocked (outlook does not disagree with price by a "
            f"full tier): {call.get('name')} outlook tier {otier}, "
            f"cost tier {ctier}")
        return False
    call["cost"] = cost_stamp(pid, cost, cost_rank, served or {})
    if otier <= ctier - 2:
        call["confidence"] = "High"
    return True


def _fade_from_stats(feats: Mapping, weekly: Mapping, cost: Mapping,
                     cost_rank: Mapping, notes: list,
                     served: Optional[Mapping] = None) -> list:
    """The receiving-led RB leg (Chase Brown archetype),
    recalibrated 2026-12-28: popular cost, receiving-led
    production (share >= RECEIVING_LED_MIN_SHARE), at least 2 of 4
    fragility signals, vetoed by elite receiving efficiency (that
    production is real, not fragile checkdowns) AND by a
    sustainable rushing base (carry share >= 0.55 with >= 5
    rushing TDs: the workload base is intact, so the receiving
    work is a bonus, not the whole profile). Every candidate then
    passes fade_price_gate: priced popular AND priced above his
    sustainability-adjusted outlook by the margin."""
    calls = []
    for pid, f in feats.items():
        if f["pos"] != "RB":
            continue
        if f["gp"] < 6 or f["opp"] < 50 \
                or f["rec_share"] < RECEIVING_LED_MIN_SHARE:
            continue
        signals = []
        if f.get("ypc_pct") is not None and f["ypc_pct"] < 0.50:
            signals.append(
                f"rushing efficiency below the RB median "
                f"({f['rush_yd'] / f['rush_att']:.1f} yards per carry)")
        if f["rec_share"] >= 0.50:
            signals.append(
                f"over half his fantasy production came as a receiver "
                f"({f['rec_share']:.0%})")
        if f.get("age") is not None and f["age"] >= 27:
            signals.append(f"age {f['age']:.0f} season for a receiving-led back")
        if f.get("carry_share") is not None and f["carry_share"] < 0.60:
            signals.append(
                f"only {f['carry_share']:.0%} of his team's RB carries")
        if len(signals) < 2:
            continue
        if f.get("rec_eff_pct") is not None and f["rec_eff_pct"] >= 0.70:
            notes.append(
                f"fade veto (elite receiving efficiency, production "
                f"is real): {f.get('name')}")
            continue
        if (f.get("carry_share") is not None
                and f["carry_share"] >= SUSTAINABLE_BASE_CARRY_SHARE
                and f.get("rush_td", 0) >= SUSTAINABLE_BASE_RUSH_TD):
            notes.append(
                f"fade veto (sustainable rushing base: "
                f"{f['carry_share']:.0%} of team carries, "
                f"{f['rush_td']:.0f} rushing TDs): {f.get('name')}")
            continue
        evidence = [
            f"Receiving drove {f['rec_share']:.0%} of his PPR "
            "production; the rushing profile does not support the price",
        ] + signals[:2]
        call = {
            "player_id": pid, "name": f.get("name"), "position": "RB",
            "team": f.get("team"), "verb": "Fade",
            "confidence": "High" if len(signals) >= 3 else "Medium",
            "evidence": evidence[:3],
            "trigger": ("Changes if his rushing role or efficiency "
                        "jumps in camp, or the receiving share falls "
                        "while production holds"),
            "legs": ["receiving_led_role"],
        }
        if not fade_price_gate(call, feats, cost, cost_rank,
                               served or {}, notes):
            continue
        calls.append(call)
    return calls


def _upside_from_stats(feats: Mapping, weekly: Mapping, cost: Mapping,
                       inherit_ids: set, notes: list,
                       cost_rank: Optional[Mapping] = None,
                       served: Optional[Mapping] = None) -> list:
    """Window-flash Upside from real weekly stats (gate v2): late
    cost inside the 109-300 band, young, and a 6-week starter-level
    window already on film. Gate v1 ALSO required a tracked
    departure path; the discovery study showed the flash alone
    replicates (35.3% starter-level, n=119 graded, six
    transitions) while flash + path coincided in 2 players in
    the whole 2023+ replication - the requirement, not the
    players, was emptying the verb. A tracked inheritance is
    still printed as evidence when it exists. The cost gate
    reads the CURRENT price map, and grading is against the same
    current-price cost band (see the backtest baselines)."""
    calls = []
    for pid, f in feats.items():
        pos = f["pos"]
        if pos not in ("RB", "WR", "TE"):
            continue
        adp = cost.get(pid)
        if (adp is None or adp < UPSIDE_ADP
                or adp > UPSIDE_ADP_CEILING):
            continue
        age_cap = 25 if pos == "RB" else 26
        if f.get("age") is None or f["age"] > age_cap or f["gp"] < 6:
            continue
        window = best_window(weekly.get(pid) or {})
        if window < STARTER_WINDOW[pos]:
            continue
        if upside_elite_cost_veto(pid, served or {}, notes,
                                  f.get("name"), pos):
            continue
        evidence = [
            f"Costs almost nothing: redraft ADP {adp:.0f}, "
            "round 10 or later",
            f"Already flashed it: a 6-week window at "
            f"{window:.1f} PPG, starter level at {pos}",
        ]
        legs = ["cost_gate", "flash_window"]
        if pid in inherit_ids:
            evidence.append(
                "His room opened up this offseason (tracked "
                "departures ahead of him)")
            legs.append("path_inheritance")
        calls.append({
            "player_id": pid, "name": f.get("name"), "position": pos,
            "team": f.get("team"), "verb": "Upside Shot",
            "confidence": "Speculative",
            "evidence": evidence,
            "trigger": ("Changes if his cost rises out of the late "
                        "band, or the team drafts or signs over "
                        "him before Week 1"),
            "cost": cost_stamp(pid, cost, cost_rank or {}, served or {}),
            "legs": legs,
        })
    return calls


def _upside_from_prospects(feats: Mapping, weekly: Mapping,
                           cost: Mapping, prospects: Mapping,
                           notes: list,
                           cost_rank: Optional[Mapping] = None,
                           served: Optional[Mapping] = None) -> list:
    """Prospect-crossover Upside (gate v2, new): Kaedon's own
    prospect grade saw the talent before the situation opened -
    a grade inside the top 10% of his draft class at his
    position (prospect_class_archive) - and a 3-week
    starter-level flash says the talent already translated in
    a burst, in whatever role he was given. This is the
    population the 6-week film gate structurally cannot see:
    no volume yet, so no 6-week window exists. Backtest
    (2020-2025 transitions): grade + 3-week flash graded 41.8%
    starter-level (n=67), above the pool in all six
    transitions; the grade alone at top-25% or on low volume
    did NOT separate, so the gate is top-10% and the flash is
    required. Same cost band and age caps as the film path;
    the sample floor is the study's gp >= 4 (the grade is the
    sample substitute - a 6-game floor would rebuild the
    blindness this path exists to fix)."""
    calls = []
    for pid, f in feats.items():
        pos = f["pos"]
        if pos not in ("RB", "WR", "TE"):
            continue
        pr = prospects.get(str(pid))
        if not pr or float(pr.get("pct") or 0) < UPSIDE_PROSPECT_PCT:
            continue
        adp = cost.get(pid)
        if (adp is None or adp < UPSIDE_ADP
                or adp > UPSIDE_ADP_CEILING):
            continue
        age_cap = 25 if pos == "RB" else 26
        if f.get("age") is None or f["age"] > age_cap or f["gp"] < 4:
            continue
        window3 = best_window(weekly.get(pid) or {}, 3)
        if window3 < STARTER_WINDOW[pos]:
            continue
        if upside_elite_cost_veto(pid, served or {}, notes,
                                  f.get("name"), pos):
            continue
        calls.append({
            "player_id": pid, "name": f.get("name"), "position": pos,
            "team": f.get("team"), "verb": "Upside Shot",
            "confidence": "Speculative",
            "evidence": [
                f"Costs almost nothing: redraft ADP {adp:.0f}, "
                "round 10 or later",
                f"The site's prospect model graded him "
                f"{float(pr['score']):.0f}, top 10% of his "
                f"{pr['year']} class at {pos}, before the "
                "situation opened",
                f"Already flashed it in a burst: a 3-week window "
                f"at {window3:.1f} PPG, starter level at {pos}",
            ],
            "trigger": ("Changes if his cost rises out of the late "
                        "band, or the team drafts or signs over "
                        "him before Week 1"),
            "cost": cost_stamp(pid, cost, cost_rank or {}, served or {}),
            "legs": ["cost_gate", "prospect_grade", "flash_window_3wk"],
        })
    return calls


# ── Edition assembly ────────────────────────────────────────────────

def _cost_evidence_line(call: Mapping) -> Optional[str]:
    """The printed price line every call carries: current cost from
    the stamp, Kaedon's served value where his system has one, and
    the gate's price note when one was set (Fade disagreement, Buy
    outlook-vs-price)."""
    stamp = call.get("cost") or {}
    pos = str(call.get("position") or "").upper()
    parts = []
    if stamp.get("adp") is not None and stamp.get("cost_rank") is not None:
        parts.append(
            f"Costs {pos}{stamp['cost_rank']} (ADP {stamp['adp']:.0f})")
    elif stamp.get("adp") is not None:
        parts.append(f"Costs ADP {stamp['adp']:.0f}")
    elif stamp.get("startup_adp") is not None:
        parts.append(
            f"Costs startup ADP {stamp['startup_adp']:.0f}")
    if stamp.get("served_value") is not None:
        mv = f"BR value {stamp['served_value']:,.0f}"
        if stamp.get("served_pos_rank") is not None:
            mv += f" ({pos}{stamp['served_pos_rank']})"
        parts.append(mv)
    if call.get("price_note"):
        parts.append(str(call["price_note"]))
    return "; ".join(parts) if parts else None


def generate_edition(season: int, as_of: str, expiry: str,
                     stats=None, cost=None, revision: int = 1,
                     health=None, surface_from: str = None,
                     prospects=None) -> dict:
    """Run every provider, apply the v2 logic gates and precedence,
    return (edition, notes). ``stats``/``cost``/``health``/
    ``prospects`` are injectable for tests: stats = (agg, weekly),
    cost = {player_id: adp}, health = the season_health map,
    prospects = the prospect_grades map.

    Price anchoring is enforced at assembly: a call that reaches
    this point without a current cost stamp (ADP or startup ADP)
    is dropped with a note, and every surviving call gets its cost
    printed as an evidence line. The Upside Shot elite-cost veto
    is also re-checked here, off the call's frozen served stamp,
    so it cannot be bypassed by any provider path. A regeneration
    with gate changes is a NEW edition (``revision`` > 1 names it
    ``<season>-preseason-rN``); frozen editions are never edited
    in place."""
    notes: list = []
    results = trait_candidates(notes)
    if not results:
        notes.append(
            "trajectory/readiness confirmation legs unavailable in this "
            "environment: trait Fade, Due for More and trait Upside "
            "gates cannot fire here")
    index = _players_index()
    if stats is None:
        agg, weekly = season_stats(season - 1, notes)
    else:
        agg, weekly = stats
    cost_source = None
    if cost is None:
        cost = redraft_cost(season - 1, notes)
        cost_source = redraft_cost_source(season - 1)
    served, served_stamp = served_values(notes, as_of)
    feats, pos_ppgs = ({}, {})
    if agg:
        feats, pos_ppgs = stats_features(agg, weekly, index,
                                         asof_year=season)
    cost_rank = _cost_ranks(cost, index) if cost else {}
    inherit_ids = set()
    name_to_id = _name_to_id()
    for nm, slot in tracker_inheritance(notes).items():
        pid = name_to_id.get(_norm_name(nm))
        if pid and slot.get("summed_pts", 0) > 0:
            inherit_ids.add(pid)
    candidates = []
    candidates += _fade_from_traits(results, notes, feats, cost,
                                    cost_rank, served)
    candidates += _fade_from_stats(feats, weekly, cost, cost_rank,
                                   notes, served)
    if health is None:
        health = season_health(season - 1, notes)
    buys = _buy_from_traits(results, notes) + _buy_from_tracker(notes)
    buys += _buy_from_injury_discount(health, index, cost_rank,
                                      season - 1, notes)
    buys = [c for c in buys
            if buy_gate(c, feats, pos_ppgs, cost, cost_rank, notes,
                        served)]
    for c in buys:
        if c.pop("confidence_cap", None):
            c["confidence"] = "Medium"
    candidates += buys
    candidates += _upside_from_traits(results, notes, cost, cost_rank,
                                      served)
    candidates += _upside_from_stats(feats, weekly, cost, inherit_ids,
                                     notes, cost_rank, served)
    if prospects is None:
        prospects = prospect_grades(notes)
    candidates += _upside_from_prospects(feats, weekly, cost, prospects,
                                         notes, cost_rank, served)
    precedence = {"Fade": 0, "Buy": 1, "Upside Shot": 2}
    by_player: dict = {}
    for call in sorted(candidates,
                       key=lambda c: precedence.get(c["verb"], 9)):
        by_player.setdefault(str(call["player_id"]), call)
    calls = []
    for call in by_player.values():
        stamp = call.get("cost") or {}
        # The Upside Shot elite-cost veto, re-checked at assembly
        # off the call's own frozen stamp: the choke point every
        # candidate from every provider passes through, so a path
        # that skipped the provider-level veto still cannot mint
        # an elite-priced Upside Shot.
        if call.get("verb") == "Upside Shot":
            mrank = stamp.get("served_pos_rank")
            if (mrank is not None
                    and int(mrank) <= UPSIDE_ELITE_SERVED_POS_RANK):
                notes.append(
                    f"upside veto at assembly (priced elite by "
                    f"served value, {call.get('position')}"
                    f"{int(mrank)}): {call.get('name')}")
                continue
        if stamp.get("adp") is None and stamp.get("startup_adp") is None:
            notes.append(
                f"call dropped at assembly (no current cost stamp): "
                f"{call.get('verb')} {call.get('name')}")
            continue
        if not any("ADP" in str(e) for e in call.get("evidence") or []):
            line = _cost_evidence_line(call)
            if line:
                call["evidence"] = list(call.get("evidence") or []) + [line]
        call.pop("price_note", None)
        call.pop("outlook_ppg", None)
        call.pop("summed_pts", None)
        calls.append(call)
    calls.sort(key=lambda c: (precedence.get(c["verb"], 9),
                              str(c.get("name") or "")))
    edition_id = f"{season}-preseason"
    if revision and int(revision) > 1:
        edition_id += f"-r{int(revision)}"
    edition = {
        "edition": edition_id,
        "season": int(season),
        "asOf": as_of,
        "expiry": expiry,
        # Optional per-edition surfacing pin: when present it governs
        # the draft-season gate in dashboard_services.br_tags (the
        # edition stays hidden from surfaces until this date). When
        # absent, the gate opens when the site's current NFL season
        # reaches the edition's season. Generation/freezing are never
        # gated either way; only surfacing is.
        **({"surface_from": surface_from} if surface_from else {}),
        "costBasis": {
            "adp_season": int(season) - 1,
            "adp_source": cost_source,
            "served": served_stamp,
        },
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
