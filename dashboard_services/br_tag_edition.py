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
  call of every type is based on the player's CURRENT draft price.
  Each call carries a cost stamp captured at generation (redraft
  ADP + positional cost rank from the newest Sleeper season
  file), printed in the evidence and stored in the ledger. No
  cost stamp, no call. A Fade additionally must be price-relative:
  it prints only when the player is priced at least one full tier
  ABOVE his sustainability-adjusted outlook (prior PPG with the
  TD surplus removed, the backtest's adjusted rank). A flawed
  profile that is already cheap is not a Fade.
- FORMAT SPLIT (Kaedon ruling, 2026-12-29, from the modal-strip
  review): these are REDRAFT tags. Every stamp, gate and evidence
  line in this module reads redraft prices only (Sleeper ADP and
  the projected-vs-ADP spine). Dynasty trade-market values (the
  old FantasyCalc stamp, and BR's own served dynasty values
  alike) never surface on a redraft record, and no redraft gate
  reads them: the elite-cost vetoes read the ADP positional rank.
  The dynasty variant (verb Buy, priced on BR's served values,
  multi-year outlook) is a SEPARATE call type with its own
  context; it is specified in the tag spec and is not built here.
- Upside Shot elite-cost veto (Kaedon directive, 2026-12-28;
  repriced to the format's own price 2026-12-29): the Upside
  Shot claim is cost-defined, so a player already priced elite
  at his position (redraft ADP positional rank inside the top
  12) has graduated out of the claim and can NEVER be an Upside
  Shot, whatever his opportunity path says. The veto runs in
  both Upside providers and again at edition assembly, so no
  path into the tag bypasses it.
- Backtest (2024 data -> 2025 tags, graded on 2025, see
  scripts/backtest_br_tags.py): Fade 2 hit / 2 partial / 0 miss
  vs a 37% same-cost baseline hit rate; Upside 70% vs 63%
  baseline. The two constructible Buy proxies both LOST to
  baseline, so no production-vs-price Buy leg ships: Buy remains
  Tracker-inheritance / Due-for-More only, behind the elite and
  disagreement gates, graded live in its first season.

Spine rebuild (Kaedon's clarified definition, 2026-12-29): a
TARGET (the Buy verb) is a player BR expects to OUTPERFORM HIS
ADP. Beating ADP is the whole claim; beating last season is not
required, and any clear gap qualifies. The engine is SPINE-FIRST:
the core signal is BR's expected production rank (projected PPG
rank at his position, from the same Sleeper season file the site
projects with and the price is read from) vs his ADP positional
rank. Situations are the EVIDENCE layer, not the signal: a Target
prints only when the gap comes with at least one situation leg
that explains it (step-up inheritance, a departure locking his
role, the injury-label discount, a team-context volume shape, or
the Due-for-More role gap). A raw projection gap with no
situation story does not ship - that discipline is what keeps
the board a call set instead of a list, and Targets are capped
at the best gaps (TARGET_MAX_CALLS, set where the spine
backtest's marginal tranche stops beating the same-band
baseline; see scripts/backtest_br_tag_spine.py). Fade is the
mirror: priced above expected production (the sustainability-
adjusted outlook, or the spine's expected rank a full tier
below the price) with a sustainability leg as its evidence.
The dynasty/startup variant is a separate call type (verb Buy,
priced on Kaedon's own served values, multi-year outlook): it
is specified in the tag spec and NOT built in this module, so
no dynasty price can bleed into a redraft record.

Band revision (Kaedon rulings, 2026-12-29, after reading the
historical boards): the verbs split by PRICE BAND, and nothing
surfaces outside the startable + bench range at a position.

- SURFACE CEILING: no call of any verb prints for a player
  priced beyond SURFACE_CEILING at his position (positional
  ADP rank). The v1 boards' tops were projection mirages -
  WRs priced 140-225 "projected WR90" whose beat-ADP grades
  were free and meaningless. The ceiling is 12-team roster
  math (starters + bench): QB 24 (12 + 12), RB 60 (five
  rostered per team), WR 96 (eight per team - the tightest
  ceiling that keeps his named Upside cases, priced WR87 and
  WR94, surfacable), TE 24 (12 + 12). Fades were already
  capped tighter (FADE_POPULAR_RANK).
- TARGET BAND: Targets are the refined, higher-ADP calls -
  overall ADP inside the top 6 rounds (<= TARGET_ADP_MAX =
  72), OR a positional price inside TARGET_POS_SEAM, the
  per-position positional rank whose overall ADP crosses 72
  on the position's actual draft curve (median of the
  2024/2025/2026 Sleeper files' crossings: QB 8, RB 26,
  WR 32, TE 7). A QB or TE can be the same caliber of call
  past pick 72 because his position drafts late; the seam is
  that equivalence, read off the files, not asserted. (The
  files refute any wider QB seam: in the 2026 file QB8's ADP
  is 77.7 and QB15's is 122.2 - a QB15 is a round-11 pick in
  1QB, and the band says so.)
- UPSIDE SHOT BAND: starts where Targets end - priced past
  the Target seam on BOTH forms (overall ADP > 72 AND
  positional rank beyond the seam), inside the surface
  ceiling, and no deeper than ADP 300 overall. The earlier
  flat ADP-90 floor is superseded by the seam rule.
- VOLUME: with the deep names gone the strict in-band pool
  is small (2 / 4 / 5 legged candidates across the 2024-2026
  backtest cycles) and the TARGET_MAX_CALLS cap never binds;
  ranking stays gap-first with leg strength as the tiebreak -
  the boards showed Watson's burial was a band problem, not a
  ranking problem, so no ranking mechanism was added.
- VOLUME FLOOR (Kaedon correction, 2026-12-29): "at least
  5" is a FLOOR, not a target size. Every verb ships at
  least EDITION_MIN_CALLS_PER_VERB calls when honest supply
  exists, and more when the strict supply is genuinely
  there. When a verb's strict supply is under the floor,
  the next evidence tier inside the same verb's logic fills
  it - for Targets, smaller clear gaps (gap 1-2, still with
  a real situation leg, still inside the band and ceiling);
  for Fades, the spine-overprice tranche at gap -1..-5 and
  the rookie shape out to gap +2; for Upside Shots, a
  3-week starter-level flash without the prospect grade.
  Floor-tier calls are marked, ranked below every strict
  call, and used only up to the floor. A leg or a gap is
  never fabricated to fill a slot: if the floor tiers are
  also short, the edition ships short and the generation
  notes name the shortfall with its supply numbers.

Fade additions (same rulings - the 2026 board had ZERO Fades
while Hampton and Rice both cratered; traced in the spec):

- spine_overprice: the spine form of the price gate moves
  from a passive form inside fade_price_gate to its own
  provider (_fade_from_spine). The structural hole: form
  (iii) only ever evaluated players who first passed a
  production leg, so the spine's largest disagreements never
  reached the gate (2026: A.J. Brown priced WR7, projected
  WR46). The provider fires at a HALF-tier spine gap
  (SPINE_FADE_MIN_GAP = 6 inside the popular top-24):
  pooled 2024-2026 that tranche graded 78.9% fade-hits vs
  the 57.3% top-24 baseline (gap <= -12: 6/6; -11..-6:
  9/13; -5..-1: 64.2%; 0..+2: 55.2%, at baseline). Kaedon's
  Fade definition includes "priced above expected
  production" as a basis; this is that basis, gated at the
  tranche the data supports.
- rookie_no_production: priced inside the popular top-24
  with NO prior-season NFL production (no stats row, no
  health row) and the projection at or below the price
  (gap <= 0) - the market is charging a starter price for a
  player with no track record whom BR's own projection does
  not even endorse. Pooled 2024-2026: 8/9 graded fade-hits
  (88.9%) vs the 57.3% baseline; widened to the top-36 it
  dilutes to 62.5%, so the leg is top-24 only. The incoming-
  class check (draft_year == the edition season when the
  index carries one) keeps a veteran returning from a lost
  season out of the leg.
- The availability Fade was investigated and NOT built:
  Sleeper's preseason files project a full season (gp 18)
  for effectively every popular player - zero top-24 priced
  players project gp <= 14 in any of the three files,
  including Rashee Rice in the 2025 file, whose six-game
  suspension was public before that season. The file does
  not encode known missed time, so the leg has no
  constructible signal and no historical examples in this
  data. (Rice's suspension was 2025, not 2026 - corrected
  trace in the spec.)
"""
from __future__ import annotations

import copy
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
                      spine: Optional[Mapping] = None) -> list:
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
                               notes, spine):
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
    at 67-71% vs 47% for an incumbent whose chart rank does not
    move."""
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
                "chart_before": None, "chart_after": None,
            })
            slot["summed_pts"] += pts
            slot["events"] += 1
            chart = _chart_transition(subj.get("evidence") or [])
            if chart is not None:
                if chart[0]:
                    slot["step_up"] = True
                if slot["chart_line"] is None:
                    slot["chart_line"] = chart[2]
                    # The chart ranks behind the transition, kept
                    # for the spine engine's role-lock leg (a
                    # chart move INTO the #1 slot is the Hubbard
                    # shape: the competition left and the role is
                    # his). Parsed from the same line _chart_
                    # transition already validated.
                    m = _CHART_RE.search(chart[2])
                    if m:
                        slot["chart_before"] = int(m.group(1))
                        slot["chart_after"] = int(m.group(2))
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
                        cost_rank: Optional[Mapping] = None) -> list:
    rd_cost = cost or {}
    rd_rank = cost_rank or {}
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
        if upside_elite_cost_veto(pid, rd_rank.get(str(pid)), notes,
                                  r.get("name"), pos):
            continue
        crank = rd_rank.get(str(pid))
        if crank is not None \
                and int(crank) > SURFACE_CEILING.get(pos, 999):
            notes.append(
                f"upside blocked (priced beyond the startable + "
                f"bench ceiling, {pos}{int(crank)}): "
                f"{r.get('name')}")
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
                pid, rd_cost, rd_rank)},
            "legs": ["cost_gate", "flash"],
            "_path_rank": 2,
            "_signal_ratio": (float(ppg_h) / float(ppg_raw)
                              if flash else 1.0),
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


def _injury_candidates(health: Mapping, index: Mapping) -> dict:
    """{player_id: {healthy_rank, severe, health, info}} for the
    injury-discount shape BEFORE any price test: missed >=
    INJURY_MIN_MISSED games with a healthy-PPG rank inside the
    starter band, on the main path (8+ games) or the severe path
    (4-7 games, real opportunity, rank on the short sample).
    Shared by the standalone injury Buy provider and the spine
    engine's situation-leg registry, so both read the same
    candidate set. Prior injury history is deliberately NOT an
    input anywhere: the study found it does not predict
    next-season outcomes."""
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
    out: dict = {}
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
        out[str(pid)] = {
            "healthy_rank": r["main"] if main else r["sev"],
            "severe": bool(severe), "health": h, "info": info,
        }
    return out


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
    Prior injury history is deliberately NOT an input: the study
    found it does not predict next-season outcomes."""
    calls = []
    for pid, cand in _injury_candidates(health, index).items():
        h = cand["health"]
        info = cand["info"]
        pos = str(info.get("pos") or "").upper()
        healthy_rank = cand["healthy_rank"]
        severe = cand["severe"]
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


# NOTE (format split, 2026-12-29): served_values() above is the
# DYNASTY price source - Kaedon's own served values. The
# redraft generation path in this module does NOT read it:
# redraft stamps and gates read ADP only. It stays here as
# the dynasty variant's loader (a separate call type, not
# yet built) and because its ranks are pinned by tests.


def _season_file_rows(season: int, notes: list) -> dict:
    """The parsed newest Sleeper season projection file for
    ``season`` ({player_id: row}), or {} with a note when absent
    or unreadable. One file is the edition's single snapshot
    basis: the price (redraft_cost) and the spine's expected
    production (season_projections) both read it, so a call's
    gap is always measured inside one consistent snapshot."""
    import glob
    files = sorted(glob.glob(os.path.join(
        BASE_DIR, "cache", f"sleeper_season_proj_v2_{season}_*.json")))
    if not files:
        notes.append(f"no Sleeper season file for {season}")
        return {}
    try:
        with open(files[-1], "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        notes.append(f"season file unreadable: {type(exc).__name__}")
        return {}
    return data if isinstance(data, dict) else {}


def redraft_cost(season: int, notes: list) -> dict:
    """{player_id: Sleeper redraft ADP (PPR)} from the newest season
    projection file in cache/. Real market price; {} with a note
    when the file is absent (cost gates then block, never guess)."""
    data = _season_file_rows(season, notes)
    if not data:
        notes.append(f"no Sleeper season file for {season}: cost "
                     "gates cannot verify, Buys blocked")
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


def season_projections(season: int, notes: list) -> dict:
    """{player_id: {proj_ppg, proj_gp, adp, pass_att, rush_att}}
    from the newest Sleeper season file for ``season`` - the
    projections the site itself serves (Sleeper-only projection
    context, data_building/fetch_projections.py), so the spine's
    expected production is the site's own projected PPG, never an
    outside source. {} with a note when the file is absent."""
    data = _season_file_rows(season, notes)
    out = {}
    for pid, row in data.items():
        if not isinstance(row, Mapping):
            continue
        raw = row.get("raw_stats") or {}
        try:
            pts = float(row.get("pts_ppr") or 0)
            gp = float(row.get("gp") or 0)
            adp = float(raw.get("adp_ppr") or 0)
        except (TypeError, ValueError):
            continue
        if pts <= 0 or gp <= 0:
            continue
        out[str(pid)] = {
            "proj_ppg": pts / gp, "proj_gp": gp,
            "adp": adp if 0 < adp < 900 else None,
            "pass_att": float(raw.get("pass_att") or 0),
            "rush_att": float(raw.get("rush_att") or 0),
        }
    if not out:
        notes.append(f"no usable projections in the season file "
                     f"for {season}: the spine cannot rank")
    return out


def spine_ranks(proj: Mapping, index: Mapping,
                cost: Optional[Mapping] = None) -> dict:
    """The redraft spine: {player_id: {expected_rank, price_rank,
    proj_ppg, adp, gap}}. Expected rank = projected-PPG rank at
    his position (over players with a real projection: projected
    gp >= SPINE_MIN_PROJ_GP). Price rank = ADP rank at his
    position, from ``cost`` when given (the edition's cost map)
    else the projection file's own ADP - in production both come
    from the same season file. gap = price_rank - expected_rank:
    positive means BR expects more than the price does (the
    Target direction); negative is the Fade direction."""
    from collections import defaultdict
    by_pos_exp: dict = defaultdict(list)
    by_pos_price: dict = defaultdict(list)
    for pid, row in proj.items():
        pos = str((index.get(pid) or {}).get("pos") or "").upper()
        if pos not in ("QB", "RB", "WR", "TE"):
            continue
        if float(row.get("proj_gp") or 0) >= SPINE_MIN_PROJ_GP \
                and float(row.get("proj_ppg") or 0) > 0:
            by_pos_exp[pos].append((pid, float(row["proj_ppg"])))
        adp = None
        if cost is not None:
            adp = cost.get(str(pid))
        if adp is None:
            adp = row.get("adp")
        if adp is not None and 0 < float(adp) < 900:
            by_pos_price[pos].append((pid, float(adp)))
    exp_rank: dict = {}
    for _pos, lst in by_pos_exp.items():
        for i, (pid, _v) in enumerate(
                sorted(lst, key=lambda x: -x[1]), 1):
            exp_rank[pid] = i
    price_rank: dict = {}
    for _pos, lst in by_pos_price.items():
        for i, (pid, _v) in enumerate(sorted(lst, key=lambda x: x[1]), 1):
            price_rank[pid] = i
    out: dict = {}
    for pid, er in exp_rank.items():
        pr = price_rank.get(pid)
        if pr is None:
            continue
        row = proj[pid]
        out[pid] = {"expected_rank": er, "price_rank": pr,
                    "proj_ppg": float(row["proj_ppg"]),
                    "adp": (cost or {}).get(pid, row.get("adp")),
                    "gap": pr - er}
    return out


def team_volume_ranks(proj: Mapping, index: Mapping) -> dict:
    """{team: {pass_rank, rush_rank}} from the season file's
    projected team volume (projected pass attempts and rush
    attempts summed over the team's players, ranked across
    teams). The team-context evidence leg reads this: a passing
    offense that projects top-10 in volume supports its
    receivers' roles (the Golden shape); a top-10 rushing
    offense supports its lead back's."""
    from collections import defaultdict
    vol: dict = defaultdict(lambda: {"pass": 0.0, "rush": 0.0})
    for pid, row in proj.items():
        team = str((index.get(pid) or {}).get("team") or "")
        if not team:
            continue
        vol[team]["pass"] += float(row.get("pass_att") or 0)
        vol[team]["rush"] += float(row.get("rush_att") or 0)
    out: dict = {t: {} for t in vol}
    for key, field in (("pass", "pass_rank"), ("rush", "rush_rank")):
        ranked = sorted(vol.items(), key=lambda kv: -kv[1][key])
        for i, (team, _v) in enumerate(ranked, 1):
            out[team][field] = i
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


def cost_stamp(pid: str, cost: Mapping, cost_rank: Mapping) -> dict:
    """The current-price stamp every call must carry (Kaedon
    directive): redraft ADP + positional cost rank from the newest
    Sleeper season file. Redraft records carry redraft prices
    only (format split, 2026-12-29): no dynasty trade-market or
    served-value fields ever ride on this stamp."""
    stamp: dict = {}
    adp = cost.get(str(pid))
    if adp is not None:
        stamp["adp"] = round(float(adp), 1)
    crank = cost_rank.get(str(pid))
    if crank is not None:
        stamp["cost_rank"] = crank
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
# Spine engine (2026-12-29 rebuild): the Target gap floor and the
# board cap. Kaedon's rule: any clear gap qualifies (no full-tier
# minimum any more). The floor is the smallest gap that beat the
# same-band baseline in every backtest cycle; the cap is his
# call-set discipline (best gaps only, never a list) - the
# backtest's tranches stayed above baseline well past it, so 15
# is a discipline choice inside the supported range, not a
# cliff the curve found (scripts/backtest_br_tag_spine.py,
# 2024-2026 cycles).
SPINE_MIN_PROJ_GP = 8     # a real projection, not a placeholder row
TARGET_MIN_GAP = 3        # positional spots of expected-vs-price gap
TARGET_MAX_CALLS = 15     # best gaps only: a call set, not a list
# Volume floor (Kaedon correction, 2026-12-29): at least this
# many calls per verb per edition when honest supply exists -
# a floor, not a target size and not a cap. Floor-tier calls
# (weaker-but-real evidence, below) fill only up to this line.
EDITION_MIN_CALLS_PER_VERB = 5
TARGET_FLOOR_MIN_GAP = 1  # the Target floor tier: any clear
                          # gap (1-2 spots) with a real leg,
                          # used only when strict supply < 5
FADE_FLOOR_MIN_GAP = 1    # the Fade floor tier: spine gap
                          # -1..-5 (the tranche graded 64.2%
                          # vs the 57.3% baseline pooled) and
                          # the rookie shape out to gap +2
                          # (81.8% in the leg study), used
                          # only when strict supply < 5
# Band revision (Kaedon rulings, 2026-12-29): the verbs split
# by price band. TARGET_ADP_MAX is the top-6-rounds line for a
# 12-team draft. TARGET_POS_SEAM is the per-position
# positional rank whose overall ADP crosses that line on the
# position's actual draft curve - the median crossing across
# the 2024 / 2025 / 2026 Sleeper season files (QB crossings
# 8/8/7, RB 22/26/27, WR 32/32/31, TE 8/6/7). A player is
# Target-priced when EITHER form holds; he is Upside-priced
# only when NEITHER does (and he is inside the ceiling and
# the ADP-300 deep bound). SURFACE_CEILING is the positional
# price rank past which NOTHING surfaces for any verb:
# 12-team startable + bench depth (QB 12 starters + 12 bench,
# RB five rostered per team, WR eight per team, TE 12 + 12).
TARGET_ADP_MAX = 72.0
TARGET_POS_SEAM = {"QB": 8, "RB": 26, "WR": 32, "TE": 7}
SURFACE_CEILING = {"QB": 24, "RB": 60, "WR": 96, "TE": 24}
SPINE_FADE_MIN_GAP = 6    # half-tier spine disagreement: the
                          # coarsest Fade gap that beat the
                          # top-24 baseline pooled (78.9% at
                          # gap <= -6 vs 57.3% baseline; the
                          # -5..-1 tranche is 64.2% and 0..+2
                          # sits at baseline, so -6 is the line)
TEAM_CONTEXT_RANK = 10    # top-10 projected team volume = context leg
UPSIDE_ADP_CEILING = 300.0  # past ~300 the starter-level rate is
                            # noise (pool 4.2% in the discovery
                            # study); the band runs from the
                            # Target seam to this ceiling (the
                            # flat ADP-90 floor Kaedon set
                            # earlier is superseded by his seam
                            # ruling: the Upside band starts
                            # where Targets end)
UPSIDE_ELITE_PRICE_POS_RANK = 12  # redraft ADP positional rank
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
# Volume discipline (PR #4031, merged 2026-12-29): the injury
# tranche priced MORE than this many ranks below its healthy
# level graded under its same-cost baseline (28.6% vs 33.5%) -
# a discount that deep is the market knowing something, not a
# mispricing. Applies to the Buy leg and to the spine engine's
# injury_discount situation leg alike.
INJURY_MAX_RANK_GAP = 19
UPSIDE_PROSPECT_PCT = 0.90  # gate v2 prospect crossover: a grade
                            # inside the top 10% of his class at
                            # his position (prospect_grades)


def _target_priced(adp, price_rank, pos: str) -> bool:
    """Inside the Target band (band revision, 2026-12-29):
    overall ADP in the top 6 rounds (<= TARGET_ADP_MAX), OR a
    positional price inside the position's seam - the
    positional rank whose overall ADP crosses that same line
    on the position's draft curve, so a late-drafting position
    (QB, TE) is judged by its own curve. Either form alone is
    enough; the seam is a fixed cross-season constant read off
    the actual ADP files, so the two forms genuinely differ."""
    if adp is not None and float(adp) <= TARGET_ADP_MAX:
        return True
    seam = TARGET_POS_SEAM.get(pos)
    return (price_rank is not None and seam is not None
            and int(price_rank) <= seam)


def _upside_priced(adp, price_rank, pos: str) -> bool:
    """Inside the Upside Shot band: past the Target seam on
    BOTH forms (the band starts where Targets end), no deeper
    than the ADP-300 bound, and inside the surface ceiling.
    With no positional price rank on file the ADP form alone
    decides - production always passes the rank; the fallback
    exists for synthetic callers."""
    if adp is None or float(adp) > UPSIDE_ADP_CEILING:
        return False
    if _target_priced(adp, price_rank, pos):
        return False
    ceiling = SURFACE_CEILING.get(pos)
    if price_rank is not None and ceiling is not None \
            and int(price_rank) > ceiling:
        return False
    return True


def upside_elite_cost_veto(pid: str, price_rank: Optional[int],
                           notes: list, name: Any = None,
                           pos: Optional[str] = None) -> bool:
    """Hard elite-cost veto for every Upside Shot (Kaedon directive,
    2026-12-28): the Upside Shot claim is cost-defined (a late-cost
    player whose ceiling is the point at that price), so a player
    already priced elite at his position has graduated out of the
    claim, regardless of the path that brought him here. Elite is
    read off THIS FORMAT'S price (format split, 2026-12-29): the
    redraft ADP positional rank inside the top
    UPSIDE_ELITE_PRICE_POS_RANK - never a dynasty trade-market or
    served-value rank, which belong to the separate dynasty call
    type. No price rank = he is not priced elite here, no veto.
    Returns True when vetoed (with a note).

    Both Upside providers call this before a call is built, and
    edition assembly re-checks the frozen stamp, so no path into
    the tag bypasses the veto."""
    if price_rank is None or int(price_rank) > UPSIDE_ELITE_PRICE_POS_RANK:
        return False
    notes.append(
        f"upside veto (priced elite by ADP rank, "
        f"{pos or ''}{int(price_rank)}): {name}")
    return True


def situation_legs(index: Mapping, health: Mapping,
                   trait_results: Mapping, proj: Mapping,
                   spine: Mapping, season: int,
                   notes: list) -> dict:
    """The evidence layer: {player_id: [{leg, strength, evidence}]}
    - every situation that explains WHY a spine gap exists, from
    the researched leg set. The spine says a gap exists; a call
    still needs one of these stories, named on the call.

    - role_lock_departure (strength 3): a Tracker chart move INTO
      his room's #1 slot - the competition left and the role is
      his (the Hubbard shape).
    - inheritance_step_up (strength 2): a stepping-up heir in the
      Tracker feed whose summed inheritance clears the position
      band (the P14 shape: 67-71% historical conversion).
    - injury_discount (strength 2; 1 on the severe short-sample
      path): missed real time with his healthy rate intact, and
      the current price sits below that healthy level by no more
      than INJURY_MAX_RANK_GAP ranks (the #4031 ceiling: deeper
      is the market knowing something) - the market is pricing
      the missed time / the injury label, not the level (the
      Watson shape). Injury history is not an input, here or
      anywhere in this module. Incumbent inheritance is NOT a
      leg: the merged step-up-only discipline (#4031) removed
      incumbents from the Buy side entirely (46.2% vs a 43.6%
      baseline at every size), so an unmoved chart rank explains
      nothing here either.
    - team_context (strength 1): his team's projected volume
      supports the role - top-10 projected pass volume for
      QB/WR/TE, top-10 projected rush volume for RB (the Golden
      shape: the room said WR2 in an offense that throws).
    - due_for_more (strength 1): the trait compute's role-vs-
      production gap is still open (role grades ahead of the
      production it has produced).
    """
    legs: dict = {}

    def add(pid, leg, strength, evidence):
        legs.setdefault(str(pid), []).append(
            {"leg": leg, "strength": strength, "evidence": evidence})

    band = _tracker_band()
    name_to_id = _name_to_id()
    for name, slot in tracker_inheritance(notes).items():
        pid = name_to_id.get(_norm_name(name))
        if not pid:
            continue
        pos = str(slot.get("position") or "").upper()
        threshold = band.get(pos)
        if threshold is None:
            continue
        summed = float(slot.get("summed_pts") or 0)
        before, after = slot.get("chart_before"), slot.get("chart_after")
        base_lines = [str(e) for e in (slot.get("evidence") or [])[:1]]
        if before is not None and after == 1 and before >= 2 \
                and summed >= threshold:
            add(pid, "role_lock_departure", 3, base_lines + [
                f"The player ahead of him is gone and his chart "
                f"role goes {pos}{before} -> {pos}1: the role is "
                f"his, not a committee guess"])
        elif slot.get("step_up") and summed >= threshold:
            lines = list(base_lines)
            if slot.get("chart_line"):
                lines.append(
                    "His chart role steps up into the opened room: "
                    + str(slot["chart_line"]).split("Role: ", 1)[-1])
            add(pid, "inheritance_step_up", 2, lines)
    for pid, cand in _injury_candidates(health, index).items():
        s = spine.get(pid) or {}
        price_rank = s.get("price_rank")
        healthy_rank = cand["healthy_rank"]
        if price_rank is None or price_rank <= healthy_rank:
            continue  # no discount at the current price: no leg
        if price_rank - healthy_rank > INJURY_MAX_RANK_GAP:
            continue  # too deep to read as mispricing (#4031)
        h = cand["health"]
        pos = str(cand["info"].get("pos") or "").upper()
        add(pid, "injury_discount", 1 if cand["severe"] else 2, [
            f"Missed {h['missed']:.0f} games in {season - 1}; in "
            f"the {h['gp']:.0f} he played he produced "
            f"{h['ppg']:.1f} PPG, {pos}{healthy_rank} by rate",
            f"He is priced {pos}{price_rank}, below the "
            f"{pos}{healthy_rank} level he produced at when he "
            f"played: the price carries the missed time, not the "
            f"level"])
    vol = team_volume_ranks(proj, index) if proj else {}
    for pid, s in spine.items():
        info = index.get(pid) or {}
        pos = str(info.get("pos") or "").upper()
        team = str(info.get("team") or "")
        ranks = vol.get(team) or {}
        if pos in ("QB", "WR", "TE") \
                and (ranks.get("pass_rank") or 99) <= TEAM_CONTEXT_RANK:
            add(pid, "team_context", 1, [
                f"{team} projects #{ranks['pass_rank']} in pass "
                f"volume: the offense's shape supports the role"])
        elif pos == "RB" \
                and (ranks.get("rush_rank") or 99) <= TEAM_CONTEXT_RANK:
            add(pid, "team_context", 1, [
                f"{team} projects #{ranks['rush_rank']} in rush "
                f"volume: the offense's shape supports the role"])
    for pid, r in (trait_results or {}).items():
        if "Due for More" in (r.get("prod_traits") or []):
            add(pid, "due_for_more", 1, [
                "His role grades well ahead of the production it "
                "has produced so far (Due for More)",
                "The expected-production gap is still open in "
                "the recent half of the sample"])
    return legs


def _targets_from_spine(spine: Mapping, legs_map: Mapping,
                        index: Mapping, cost: Mapping,
                        cost_rank: Mapping, notes: list) -> list:
    """TARGETS (the Buy verb) from the spine: expected production
    rank clearly better than the ADP price rank (gap >=
    TARGET_MIN_GAP), at least one situation leg explaining the
    gap, never priced elite (no edge to claim at the top),
    inside the surface ceiling and the Target band (top-6-round
    ADP or the position's seam rank - the band revision,
    2026-12-29: Targets are the refined, higher-ADP calls, and
    the deeper gapped names belong to the Upside band or to no
    board at all), ranked by gap with leg strength as the
    quality tiebreak, capped at TARGET_MAX_CALLS best gaps. A
    raw gap with no situation story does not ship - the
    near-misses are counted in the notes so the discipline is
    visible, not silent. The volume floor adds a reserve
    tier: candidates at a smaller clear gap (TARGET_FLOOR_
    MIN_GAP..TARGET_MIN_GAP-1) with a real leg are returned
    marked ``_floor_fill``; edition assembly spends them
    only when the final Buy count is under EDITION_MIN_
    CALLS_PER_VERB, and never above that floor."""
    ranked = []
    no_leg = []
    beyond_ceiling = []
    beyond_band = []
    for pid, s in spine.items():
        if s["gap"] < TARGET_FLOOR_MIN_GAP:
            continue
        info = index.get(pid) or {}
        pos = str(info.get("pos") or "").upper()
        if pos not in ("QB", "RB", "WR", "TE"):
            continue
        adp = cost.get(pid, s.get("adp"))
        if adp is not None and (float(adp) <= ELITE_ADP
                                or s["price_rank"]
                                <= ELITE_POS_RANK.get(pos, 12)):
            notes.append(
                f"target veto (priced elite, no edge to claim): "
                f"{info.get('name')} ADP {float(adp):.0f}, "
                f"{pos}{s['price_rank']}")
            continue
        if s["price_rank"] > SURFACE_CEILING[pos]:
            beyond_ceiling.append(str(info.get("name") or pid))
            continue
        if not _target_priced(adp, s["price_rank"], pos):
            beyond_band.append(str(info.get("name") or pid))
            continue
        legs = legs_map.get(pid) or []
        if not legs:
            no_leg.append((s["gap"], str(info.get("name") or pid)))
            continue
        ranked.append((pid, s, info, pos, legs))
    if beyond_ceiling:
        notes.append(
            f"targets blocked (priced beyond the startable + "
            f"bench ceiling, never surfaced): "
            f"{len(beyond_ceiling)} players: "
            f"{', '.join(sorted(beyond_ceiling)[:5])}")
    if beyond_band:
        notes.append(
            f"targets blocked (priced past the Target band - "
            f"the Upside seam or no call): {len(beyond_band)} "
            f"players: {', '.join(sorted(beyond_band)[:5])}")
    if no_leg:
        no_leg.sort(reverse=True)
        named = ", ".join(n for _g, n in no_leg[:5])
        notes.append(
            f"targets blocked (projection gap with no situation "
            f"leg): {len(no_leg)} players, largest gaps: {named}")
    ranked.sort(key=lambda x: (-x[1]["gap"],
                               -sum(l["strength"] for l in x[4]),
                               str(x[2].get("name") or "")))
    strict = [r for r in ranked if r[1]["gap"] >= TARGET_MIN_GAP]
    reserve = [r for r in ranked if r[1]["gap"] < TARGET_MIN_GAP]
    selected = strict[:TARGET_MAX_CALLS] \
        + reserve[:EDITION_MIN_CALLS_PER_VERB]
    calls = []
    for pid, s, info, pos, legs in selected:
        strength = sum(l["strength"] for l in legs)
        floor_fill = s["gap"] < TARGET_MIN_GAP
        evidence = [
            f"BR projects {pos}{s['expected_rank']} "
            f"({s['proj_ppg']:.1f} PPG) against a "
            f"{pos}{s['price_rank']} price (ADP "
            f"{float(s['adp']):.0f}): a {s['gap']}-spot gap"]
        if floor_fill:
            evidence.append(
                "Floor-tier call: a smaller clear gap with a "
                "real situation leg, used only when the strict "
                "supply is under five")
        for leg in sorted(legs, key=lambda l: -l["strength"])[:2]:
            evidence += leg["evidence"][:1]
        calls.append({
            "player_id": pid, "name": info.get("name"),
            "position": pos, "team": info.get("team"),
            "verb": "Buy",
            "confidence": "Medium" if floor_fill else (
                "High" if s["gap"] >= 12 or strength >= 4
                else "Medium"),
            "evidence": evidence[:3],
            "trigger": ("Changes if a signing or draft pick lands "
                        "in his room, or his ADP rises to meet the "
                        "projection before draft season"),
            "legs": ["spine_gap"] + [l["leg"] for l in legs],
            "cost": cost_stamp(pid, cost, cost_rank),
            "gap": s["gap"], "expected_rank": s["expected_rank"],
            "price_rank": s["price_rank"],
            "_floor_fill": floor_fill,
            "_rank_strength": strength,
        })
    if len(strict) > TARGET_MAX_CALLS:
        notes.append(
            f"targets capped at the {TARGET_MAX_CALLS} best gaps: "
            f"{len(strict) - TARGET_MAX_CALLS} further gapped, "
            f"legged players left off the board")
    if len(strict) < EDITION_MIN_CALLS_PER_VERB and reserve:
        notes.append(
            f"target floor reserve: {len(reserve)} smaller-gap "
            f"(gap {TARGET_FLOOR_MIN_GAP}-{TARGET_MIN_GAP - 1}) "
            f"legged candidates held for the five-call floor; "
            f"assembly spends only the shortfall")
    return calls


def fade_price_gate(call: dict, feats: Mapping, cost: Mapping,
                    cost_rank: Mapping, notes: list,
                    spine: Optional[Mapping] = None) -> bool:
    """Price anchoring for every Fade (Kaedon directive): a Fade is
    a price-relative claim, never a profile-only one. It prints only
    when ALL of these hold, tested against the CURRENT price:

    - a verifiable cost stamp exists (ADP + positional cost rank);
    - he is priced popular: cost rank inside the top
      FADE_POPULAR_RANK at his position (a flawed profile that is
      already cheap has nothing to fade);
    - the price sits above his expected production by the spec's
      one-full-tier margin, in any of the tuned forms: (i) his
      TD-adjusted outlook tier (PPG with the TD surplus removed)
      is at least one full tier below his cost tier, (ii) the
      call carries the receiving-led leg and his cost tier is
      top-2, the structural form the backtest validated for that
      leg (the fragility stack IS the sustainability adjustment
      there), (iii) the spine form: BR's expected production
      rank (projected PPG) sits at least one full tier below his
      price rank - the mirror of the Target gap, at the Fade's
      shipped one-tier margin, (iv) the spine-overprice form:
      the call carries the spine_overprice leg and the expected
      rank sits at least SPINE_FADE_MIN_GAP (6, a half tier)
      below the price rank - the tranche that beat the top-24
      baseline pooled in the 2024-2026 backtest (78.9% vs
      57.3%), shipped as its own provider (_fade_from_spine)
      because as a passive gate form it only ever saw players
      a production leg had already surfaced, or (v) the rookie
      form: the call carries the rookie_no_production leg
      (priced popular with no prior NFL production, verified by
      the provider) and the projection sits at or below the
      price (gap <= 0). Floor-tier variants of (iv) and (v)
      carry their widened line on the call itself (``_fade_
      min_gap`` / ``_rookie_max_gap``): they are generated
      only when strict Fade supply is under the five-call
      floor, and assembly spends them only up to that floor.

    On a pass the full cost stamp (ADP + positional cost rank) is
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
    s = (spine or {}).get(pid) or {}
    exp_rank = s.get("expected_rank")
    form_iii = (exp_rank is not None
                and _tier(exp_rank) is not None and ctier is not None
                and _tier(exp_rank) >= ctier + 1)
    form_iv = ("spine_overprice" in (call.get("legs") or [])
               and s.get("gap") is not None
               and int(s["gap"]) <= -int(call.get(
                   "_fade_min_gap", SPINE_FADE_MIN_GAP)))
    form_v = ("rookie_no_production" in (call.get("legs") or [])
              and s.get("gap") is not None
              and int(s["gap"]) <= int(call.get(
                  "_rookie_max_gap", 0)))
    if not (form_i or form_ii or form_iii or form_iv or form_v):
        notes.append(
            f"fade blocked (price does not sit a full tier above "
            f"the sustainability-adjusted outlook): "
            f"{call.get('name')} cost {pos}{crank} (tier {ctier}), "
            f"adjusted outlook rank {adj_rank} (tier {adj_tier}), "
            f"spine expected rank {exp_rank}")
        return False
    call["cost"] = cost_stamp(pid, cost, cost_rank)
    if (form_iii or form_iv) and not (form_i or form_ii):
        call["gap"] = crank - int(exp_rank)
        call["expected_rank"] = int(exp_rank)
        call["price_rank"] = int(crank)
        if form_iv and not form_iii:
            call["price_note"] = (
                f"BR projects {pos}{exp_rank}, "
                f"{abs(int(s['gap']))} spots below the "
                f"{pos}{crank} price: at a popular cost the "
                f"overprice itself is the claim")
        else:
            call["price_note"] = (
                f"BR projects {pos}{exp_rank}, a full tier below "
                f"the {pos}{crank} price")
    elif form_v and not (form_i or form_ii):
        call["gap"] = crank - int(exp_rank)
        call["expected_rank"] = int(exp_rank)
        call["price_rank"] = int(crank)
        call["price_note"] = (
            f"Priced {pos}{crank} with no NFL track record, and "
            f"BR's projection ({pos}{exp_rank}) does not endorse "
            f"the price")
    elif form_i:
        call["price_note"] = (
            f"TD-adjusted outlook {pos}{adj_rank}, a full tier "
            f"below the price")
    else:
        call["price_note"] = (
            "a top-tier price on a receiving-led profile the "
            "rushing evidence does not support")
    return True


def buy_gate(call: dict, feats: Mapping, pos_ppgs: Mapping,
             cost: Mapping, cost_rank: Mapping, notes: list) -> bool:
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
    call["cost"] = cost_stamp(pid, cost, cost_rank)
    if otier <= ctier - 2:
        call["confidence"] = "High"
    return True


def _fade_from_stats(feats: Mapping, weekly: Mapping, cost: Mapping,
                     cost_rank: Mapping, notes: list,
                     spine: Optional[Mapping] = None) -> list:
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
                               notes, spine):
            continue
        calls.append(call)
    return calls


def _fade_from_spine(spine: Mapping, feats: Mapping,
                     index: Mapping, cost: Mapping,
                     cost_rank: Mapping, notes: list,
                     min_gap: int = SPINE_FADE_MIN_GAP,
                     floor_fill: bool = False) -> list:
    """The spine-overprice Fade (band revision, 2026-12-29):
    priced popular (inside FADE_POPULAR_RANK) while BR's
    expected production rank sits at least SPINE_FADE_MIN_GAP
    spots below the price. This is Kaedon's second Fade basis -
    "priced above expected production" - as its own provider.
    It existed before only as price-gate form (iii) at a full
    tier, reachable solely by players a production leg had
    already surfaced; the spine's largest disagreements (2026:
    A.J. Brown priced WR7 against a WR46 projection, Josh
    Jacobs -16) never reached the gate because their profiles
    are not receiving-led or TD-propped. The half-tier line is
    the tranche the data supports: pooled 2024-2026, top-24
    priced players with gap <= -6 finished below their price
    78.9% of the time vs the 57.3% top-24 baseline (gap <= -12:
    6/6; -11..-6: 9/13); at -5..-1 the rate is 64.2% and at
    0..+2 it sits at baseline, so -6 is the line, not a rounder
    number. Every candidate still passes fade_price_gate
    (form iv), which stamps the price and sets the note. The
    floor tier (min_gap=FADE_FLOOR_MIN_GAP, floor_fill=True)
    is the same leg at the -1..-5 tranche (64.2% vs the same
    baseline): generated only when strict Fade supply is
    under five, marked, and spent only up to the floor."""
    calls = []
    for pid, s in spine.items():
        if s.get("gap") is None or int(s["gap"]) > -int(min_gap):
            continue
        crank = cost_rank.get(pid)
        if crank is None or int(crank) > FADE_POPULAR_RANK:
            continue
        info = index.get(pid) or {}
        pos = str(info.get("pos") or "").upper()
        if pos not in ("QB", "RB", "WR", "TE"):
            continue
        call = {
            "player_id": pid, "name": info.get("name"),
            "position": pos, "team": info.get("team"),
            "verb": "Fade",
            "confidence": "High" if int(s["gap"]) <= -12 else "Medium",
            "evidence": [
                f"BR projects {pos}{s['expected_rank']} "
                f"({s['proj_ppg']:.1f} PPG) against a "
                f"{pos}{int(crank)} price (ADP "
                f"{float(s['adp']):.0f}): the market is paying "
                f"for production BR does not project"],
            "trigger": ("Changes if his ADP falls to meet the "
                        "projection, or camp installs a role the "
                        "projection cannot see"),
            "legs": ["spine_overprice"],
        }
        if floor_fill:
            call["_floor_fill"] = True
            call["_fade_min_gap"] = int(min_gap)
            call["confidence"] = "Medium"
            call["evidence"] = call["evidence"] + [
                "Floor-tier call: the next spine tranche "
                "(gap -1 to -5), used only when the strict "
                "supply is under five"]
        if not fade_price_gate(call, feats, cost, cost_rank,
                               notes, spine):
            continue
        calls.append(call)
    return calls


def _age_years(info: Mapping, year: int) -> Optional[float]:
    """Age on Sept 1 of ``year`` from the index birthdate, or
    None when unparseable (the same convention stats_features
    uses)."""
    try:
        from datetime import date
        _m, _d, _y = str(info.get("bDay") or "").split("/")
        return (date(int(year), 9, 1)
                - date(int(_y), int(_m), int(_d))).days / 365.25
    except Exception:
        return None


def _fade_from_rookies(spine: Mapping, feats: Mapping,
                       health: Mapping, index: Mapping,
                       cost: Mapping, cost_rank: Mapping,
                       season: int, notes: list,
                       max_gap: int = 0,
                       floor_fill: bool = False) -> list:
    """The rookie Fade (band revision, 2026-12-29): priced
    inside the popular top-24 with NO prior-season NFL
    production and a projection at or below the price
    (gap <= 0). The market is charging a starter price for a
    player with no NFL track record whom BR's own projection
    does not even endorse at that price. Pooled 2024-2026 the
    shape graded 8/9 fade-hits (88.9%) vs the 57.3% top-24
    baseline; widened to the top-36 it dilutes to 62.5%, so
    the leg is top-24 only. No prior production means: no
    stats-features row AND no health row for the prior season.
    The incoming-class check (the index's draft_year equals
    the edition season, when the index carries one; otherwise
    an age cap) keeps a veteran returning from a fully lost
    season - who also has no prior-season rows - out of a leg
    that is specifically about an empty track record at the
    START of a career. Every candidate passes fade_price_gate
    (form v). The floor tier (max_gap=2, floor_fill=True) is
    the same shape with the projection a spot or two above
    the price - the leg study's gap <= +2 tranche graded
    81.8% - generated only when strict Fade supply is under
    five, marked, and spent only up to the floor."""
    calls = []
    for pid, s in spine.items():
        crank = cost_rank.get(pid)
        if crank is None or int(crank) > FADE_POPULAR_RANK:
            continue
        if s.get("gap") is None or int(s["gap"]) > int(max_gap):
            continue
        if pid in feats or pid in health:
            continue  # he has a prior-season record: not this leg
        info = index.get(pid) or {}
        pos = str(info.get("pos") or "").upper()
        if pos not in ("QB", "RB", "WR", "TE"):
            continue
        dy = info.get("draft_year")
        try:
            dy = int(dy) if dy is not None else None
        except (TypeError, ValueError):
            dy = None
        if dy is not None and dy != int(season):
            continue  # a veteran with no prior-season rows
        if dy is None:
            age = _age_years(info, season)
            if age is None or age > 23:
                continue
        call = {
            "player_id": pid, "name": info.get("name"),
            "position": pos, "team": info.get("team"),
            "verb": "Fade",
            "confidence": "Medium",
            "evidence": [
                f"Priced {pos}{int(crank)} (ADP "
                f"{float(s['adp']):.0f}) with no NFL production "
                f"on record, and BR projects only "
                f"{pos}{s['expected_rank']}: the price is buying "
                f"a projection the projection itself does not "
                f"make"],
            "trigger": ("Changes if camp installs him as the "
                        "clear starter and the projection follows "
                        "him up before draft season"),
            "legs": ["rookie_no_production"],
        }
        if floor_fill:
            call["_floor_fill"] = True
            call["_rookie_max_gap"] = int(max_gap)
            call["evidence"] = call["evidence"] + [
                "Floor-tier call: the rookie shape at a "
                "projection a spot or two above the price, "
                "used only when the strict supply is under "
                "five"]
        if not fade_price_gate(call, feats, cost, cost_rank,
                               notes, spine):
            continue
        calls.append(call)
    return calls


def _upside_from_stats(feats: Mapping, weekly: Mapping, cost: Mapping,
                       inherit_ids: set, notes: list,
                       cost_rank: Optional[Mapping] = None) -> list:
    """Window-flash Upside from real weekly stats (gate v2): late
    cost inside the Upside band (past the Target seam on both
    forms, inside the surface ceiling, no deeper than ADP 300 -
    the band revision, 2026-12-29), young, and a 6-week
    starter-level window already on film. Gate v1 ALSO required
    a tracked departure path; the discovery study showed the
    flash alone replicates (35.3% starter-level, n=119 graded,
    six transitions) while flash + path coincided in 2 players
    in the whole 2023+ replication - the requirement, not the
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
        if not _upside_priced(adp, (cost_rank or {}).get(pid), pos):
            continue
        age_cap = 25 if pos == "RB" else 26
        if f.get("age") is None or f["age"] > age_cap or f["gp"] < 6:
            continue
        window = best_window(weekly.get(pid) or {})
        if window < STARTER_WINDOW[pos]:
            continue
        if upside_elite_cost_veto(pid, (cost_rank or {}).get(pid),
                                  notes, f.get("name"), pos):
            continue
        evidence = [
            f"Costs almost nothing: redraft ADP {adp:.0f}, past "
            "the Target seam and inside the late band (to ADP "
            "300)",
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
            "cost": cost_stamp(pid, cost, cost_rank or {}),
            "legs": legs,
            "_path_rank": 2,
            "_signal_ratio": window / STARTER_WINDOW[pos],
        })
    return calls


def _upside_from_prospects(feats: Mapping, weekly: Mapping,
                           cost: Mapping, prospects: Mapping,
                           notes: list,
                           cost_rank: Optional[Mapping] = None) -> list:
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
        if not _upside_priced(adp, (cost_rank or {}).get(pid), pos):
            continue
        age_cap = 25 if pos == "RB" else 26
        if f.get("age") is None or f["age"] > age_cap or f["gp"] < 4:
            continue
        window3 = best_window(weekly.get(pid) or {}, 3)
        if window3 < STARTER_WINDOW[pos]:
            continue
        if upside_elite_cost_veto(pid, (cost_rank or {}).get(pid),
                                  notes, f.get("name"), pos):
            continue
        calls.append({
            "player_id": pid, "name": f.get("name"), "position": pos,
            "team": f.get("team"), "verb": "Upside Shot",
            "confidence": "Speculative",
            "evidence": [
                f"Costs almost nothing: redraft ADP {adp:.0f}, past "
                "the Target seam and inside the late band (to ADP "
                "300)",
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
            "cost": cost_stamp(pid, cost, cost_rank or {}),
            "legs": ["cost_gate", "prospect_grade", "flash_window_3wk"],
            "_path_rank": 3,
            "_signal_ratio": (window3 / STARTER_WINDOW[pos]
                              + float(pr.get("pct") or 0)),
        })
    return calls


def _upside_from_flash3(feats: Mapping, weekly: Mapping,
                        cost: Mapping, notes: list,
                        cost_rank: Optional[Mapping] = None) -> list:
    """The Upside floor tier: a 3-week starter-level flash with
    no prospect grade attached. The discovery study's flash3-
    only population graded 26.6% starter-level against the
    late pool's 16.6% (six transitions held) - a real signal,
    weaker than both gate-v2 paths (film 35.3%, prospect
    crossover 41.8%), which is exactly what a floor tier is:
    generated only when the strict Upside supply is under
    five, marked ``_floor_fill``, and spent only up to the
    floor. Same cost band, age caps and elite veto as the
    film path; the sample floor is gp >= 4, the prospect
    path's floor, because a 3-week window is the sample."""
    calls = []
    for pid, f in feats.items():
        pos = f["pos"]
        if pos not in ("RB", "WR", "TE"):
            continue
        adp = cost.get(pid)
        if not _upside_priced(adp, (cost_rank or {}).get(pid), pos):
            continue
        age_cap = 25 if pos == "RB" else 26
        if f.get("age") is None or f["age"] > age_cap or f["gp"] < 4:
            continue
        window3 = best_window(weekly.get(pid) or {}, 3)
        if window3 < STARTER_WINDOW[pos]:
            continue
        if upside_elite_cost_veto(pid, (cost_rank or {}).get(pid),
                                  notes, f.get("name"), pos):
            continue
        calls.append({
            "player_id": pid, "name": f.get("name"), "position": pos,
            "team": f.get("team"), "verb": "Upside Shot",
            "confidence": "Speculative",
            "evidence": [
                f"Costs almost nothing: redraft ADP {adp:.0f}, past "
                "the Target seam and inside the late band (to ADP "
                "300)",
                f"Floor-tier call: a 3-week starter-level burst "
                f"at {window3:.1f} PPG, used only when the "
                f"strict supply is under five",
            ],
            "trigger": ("Changes if his cost rises out of the late "
                        "band, or the team drafts or signs over "
                        "him before Week 1"),
            "cost": cost_stamp(pid, cost, cost_rank or {}),
            "legs": ["cost_gate", "flash_window_3wk_floor"],
            "_floor_fill": True,
            "_path_rank": 1,
            "_signal_ratio": window3 / STARTER_WINDOW[pos],
        })
    return calls


# ── Edition assembly ────────────────────────────────────────────────

def _cost_evidence_line(call: Mapping) -> Optional[str]:
    """The printed price line every call carries: the current
    redraft cost from the stamp, and the gate's price note when
    one was set (Fade disagreement, Buy outlook-vs-price).
    Redraft prices only (format split): no dynasty value ever
    prints on a redraft record."""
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
    if call.get("price_note"):
        parts.append(str(call["price_note"]))
    return "; ".join(parts) if parts else None


def _quality_key(call: Mapping, spine: Optional[Mapping] = None):
    """The within-verb quality order an edition ships in (and
    the order floor-tier reserves are spent in):

    - Buy (Targets): gap first, leg strength as the protection
      for strong-leg small-gap calls (the shipped rule).
    - Fade: leg/backtest strength first - rookie_no_production
      (88.9% pooled in the leg study), then receiving_led_role
      (the recalibrated stack), then td_propped_trait, then
      spine_overprice - with the leg's own severity (signal
      count / confidence, then the spine gap's size) inside
      the leg.
    - Upside Shot: gate-v2 path strength first (prospect
      crossover, then the film/trait flash paths, then the
      flash3 floor tier), then the signal's margin over the
      starter line it had to clear.
    """
    name = str(call.get("name") or "")
    verb = call.get("verb")
    if verb == "Buy":
        return (-int(call.get("gap") or 0),
                -int(call.get("_rank_strength") or 0), name)
    if verb == "Fade":
        legs = call.get("legs") or []
        gap = call.get("gap")
        if gap is None and spine:
            gap = (spine.get(str(call.get("player_id"))) or {}).get(
                "gap")
        gap = int(gap) if gap is not None else 0
        high = 1 if call.get("confidence") == "High" else 0
        if "rookie_no_production" in legs:
            score = 50 + min(max(-gap, 0), 5)
        elif "receiving_led_role" in legs:
            score = 45 + (5 if high else 2)
        elif "td_propped_trait" in legs:
            score = 35 + (5 if high else 2)
        elif "spine_overprice" in legs:
            score = 25 + min(abs(gap), 10) / 2.0
        else:
            score = 10
        return (-score, -abs(gap), name)
    if verb == "Upside Shot":
        adp = (call.get("cost") or {}).get("adp")
        return (-int(call.get("_path_rank") or 0),
                -float(call.get("_signal_ratio") or 0),
                float(adp) if adp is not None else 999.0, name)
    return (name,)


def _basis_season(season: int) -> int:
    """The season whose Sleeper season file is the edition's
    snapshot basis: the edition season's own file when one exists
    (a regeneration inside its draft season), else the prior
    season's - the market's last complete snapshot, which is what
    an offseason generation has. Price and spine both read this
    one file, and the basis is stamped on the edition."""
    import glob
    if glob.glob(os.path.join(
            BASE_DIR, "cache",
            f"sleeper_season_proj_v2_{season}_*.json")):
        return int(season)
    return int(season) - 1


def generate_edition(season: int, as_of: str, expiry: str,
                     stats=None, cost=None, revision: int = 1,
                     health=None, proj=None,
                     surface_from: str = None) -> dict:
    """Run every provider, apply the v2 logic gates and precedence,
    return (edition, notes). ``stats``/``cost``/``health`` are
    injectable for tests: stats = (agg, weekly), cost =
    {player_id: adp}, health = the season_health map. ``proj``
    injects the spine's projection map ({player_id: {proj_ppg,
    adp, ...}}, see season_projections).

    Buy minting is the spine engine (2026-12-29): Targets come
    from _targets_from_spine - a projected-vs-price gap plus at
    least one situation leg - not from the old per-leg providers,
    which survive as leg sources (and as the Fade's legs). The
    spine and the price read ONE season file (the basis season),
    stamped on the edition. Every price in this module is a
    redraft price (format split): the dynasty variant is a
    separate call type and nothing here reads dynasty values.

    Price anchoring is enforced at assembly: a call that reaches
    this point without a current cost stamp (ADP or startup ADP)
    is dropped with a note, and every surviving call gets its cost
    printed as an evidence line. The Upside Shot elite-cost veto
    is also re-checked here, off the call's frozen ADP stamp,
    so it cannot be bypassed by any provider path. The volume
    floor is enforced here too: floor-tier reserves are spent
    only up to EDITION_MIN_CALLS_PER_VERB per verb, and a verb
    still short after its reserves ships short with the
    shortfall named in the notes. A regeneration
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
    basis = _basis_season(season)
    cost_source = None
    if cost is None:
        cost = redraft_cost(basis, notes)
        cost_source = redraft_cost_source(basis)
    if proj is None:
        proj = season_projections(basis, notes)
    feats, pos_ppgs = ({}, {})
    if agg:
        feats, pos_ppgs = stats_features(agg, weekly, index,
                                         asof_year=season)
    cost_rank = _cost_ranks(cost, index) if cost else {}
    if health is None:
        health = season_health(season - 1, notes)
    spine = spine_ranks(proj, index, cost) if proj else {}
    if not spine:
        notes.append(
            "spine unavailable: no projection ranks, so no "
            "Targets can print this run (never fabricated)")
    legs_map = situation_legs(index, health, results, proj, spine,
                              season, notes) if spine else {}
    inherit_ids = set()
    name_to_id = _name_to_id()
    for nm, slot in tracker_inheritance(notes).items():
        pid = name_to_id.get(_norm_name(nm))
        if pid and slot.get("summed_pts", 0) > 0:
            inherit_ids.add(pid)
    candidates = []
    strict_fades = []
    strict_fades += _fade_from_traits(results, notes, feats, cost,
                                      cost_rank, spine)
    strict_fades += _fade_from_stats(feats, weekly, cost, cost_rank,
                                     notes, spine)
    strict_fades += _fade_from_spine(spine, feats, index, cost,
                                     cost_rank, notes)
    strict_fades += _fade_from_rookies(spine, feats, health, index,
                                       cost, cost_rank, season,
                                       notes)
    candidates += strict_fades
    if len({str(c["player_id"]) for c in strict_fades}) \
            < EDITION_MIN_CALLS_PER_VERB:
        # The Fade floor tiers: the same legs at their next
        # evidence tier (spine tranche -1..-5, rookie shape out
        # to gap +2). Marked _floor_fill; assembly spends them
        # only up to the floor, never above it.
        candidates += _fade_from_spine(
            spine, feats, index, cost, cost_rank, notes,
            min_gap=FADE_FLOOR_MIN_GAP, floor_fill=True)
        candidates += _fade_from_rookies(
            spine, feats, health, index, cost, cost_rank,
            season, notes, max_gap=2, floor_fill=True)
    candidates += _targets_from_spine(spine, legs_map, index, cost,
                                      cost_rank, notes)
    strict_upside = []
    strict_upside += _upside_from_traits(results, notes, cost,
                                         cost_rank)
    strict_upside += _upside_from_stats(feats, weekly, cost,
                                        inherit_ids, notes,
                                        cost_rank)
    strict_upside += _upside_from_prospects(
        feats, weekly, cost, prospect_grades(notes), notes,
        cost_rank)
    candidates += strict_upside
    if len({str(c["player_id"]) for c in strict_upside}) \
            < EDITION_MIN_CALLS_PER_VERB:
        candidates += _upside_from_flash3(feats, weekly, cost,
                                          notes, cost_rank)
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
        # an elite-priced Upside Shot. The stamp's rank is the
        # redraft ADP positional rank (format split).
        if call.get("verb") == "Upside Shot":
            crank = stamp.get("cost_rank")
            if (crank is not None
                    and int(crank) <= UPSIDE_ELITE_PRICE_POS_RANK):
                notes.append(
                    f"upside veto at assembly (priced elite by "
                    f"ADP rank, {call.get('position')}"
                    f"{int(crank)}): {call.get('name')}")
                continue
        # The surface ceiling, re-checked at assembly off the
        # call's frozen stamp (band revision, 2026-12-29):
        # nothing priced beyond the startable + bench range
        # surfaces for Buy or Upside Shot, whatever provider
        # minted it. Fades carry their own tighter popular cap.
        if call.get("verb") in ("Buy", "Upside Shot"):
            crank = stamp.get("cost_rank")
            ceiling = SURFACE_CEILING.get(
                str(call.get("position") or "").upper())
            if (crank is not None and ceiling is not None
                    and int(crank) > ceiling):
                notes.append(
                    f"surfacing ceiling at assembly (priced "
                    f"{call.get('position')}{int(crank)}, past "
                    f"the {ceiling} ceiling): {call.get('name')}")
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
    # The volume floor (Kaedon correction, 2026-12-29): each
    # verb ships at least EDITION_MIN_CALLS_PER_VERB calls when
    # honest supply exists, and more when strict supply is
    # genuinely there. Calls ship in the verb's quality order.
    # Floor-tier reserves (_floor_fill) are spent only up to
    # the floor and only after every strict call; if a verb is
    # still short after its reserves, it ships short and the
    # shortfall is named here with its supply numbers - a leg
    # or a gap is never fabricated to fill a slot.
    selected = []
    for verb in ("Fade", "Buy", "Upside Shot"):
        rows = [c for c in calls if c.get("verb") == verb]
        rows.sort(key=lambda c: _quality_key(c, spine))
        core = [c for c in rows if not c.get("_floor_fill")]
        reserve = [c for c in rows if c.get("_floor_fill")]
        take = core + reserve[:max(
            0, EDITION_MIN_CALLS_PER_VERB - len(core))]
        if len(take) < EDITION_MIN_CALLS_PER_VERB:
            notes.append(
                f"{verb} shortfall: only {len(take)} honest "
                f"calls ship (strict supply {len(core)}, "
                f"floor-tier supply {len(reserve)}); the "
                f"{EDITION_MIN_CALLS_PER_VERB}-call floor is "
                f"not padded with fabricated calls")
        elif reserve and len(core) < EDITION_MIN_CALLS_PER_VERB:
            notes.append(
                f"{verb} floor: {len(take) - len(core)} "
                f"floor-tier call(s) spent to reach the "
                f"{EDITION_MIN_CALLS_PER_VERB}-call floor "
                f"(strict supply {len(core)})")
        elif reserve:
            notes.append(
                f"{verb} floor reserve held back: "
                f"{len(reserve)} floor-tier candidate(s) not "
                f"needed, strict supply already at "
                f"{len(core)}")
        selected.extend(take)
    selected.sort(key=lambda c: (precedence.get(c["verb"], 9),
                                 _quality_key(c, spine)))
    for call in selected:
        for key in ("_floor_fill", "_rank_strength",
                    "_fade_min_gap", "_rookie_max_gap",
                    "_path_rank", "_signal_ratio"):
            call.pop(key, None)
    calls = selected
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
            "adp_season": basis,
            "adp_source": cost_source,
            "spine": {
                "source": cost_source,
                "season": basis,
                "definition": ("expected production rank = "
                               "projected-PPG rank at position; "
                               "price rank = ADP rank at "
                               "position; both from the one "
                               "Sleeper season snapshot named in "
                               "adp_source"),
            },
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


# ── ADP drift revalidation ─────────────────────────────────────
#
# An edition freezes its prices at generation, but ADP moves all
# offseason, and every verb is a price-relative claim: a Target is
# "our projection beats his price", a Fade is "his price sits
# above his expected production", an Upside Shot is "starter
# ceiling at a deep price". When the price moves enough, the
# claim stops being true - Kaedon's example: if Watson's ADP has
# improved since the edition froze, the gap may no longer exist
# and he should stop serving as a Target. Revalidation is the
# pass that keeps the SERVED edition honest at current prices:
#
# - It re-reads the newest Sleeper ADP snapshot for the edition's
#   basis season (the same loader generation reads) and recomputes
#   every call's price rank and gap against the call's FROZEN
#   expected rank. The projection side never moves here - only
#   the market side is re-measured.
# - A call whose price premise no longer holds is marked
#   ``drift.state == "dropped"`` in a NEW serving revision of the
#   edition (the rN pattern of write_edition): the base snapshot
#   is never edited, the dropped call stays in the revision's
#   call list carrying its drift state, and the serving readers
#   in br_tags skip dropped calls. State is a function of the
#   CURRENT price, re-evaluated every run: if ADP drifts back,
#   the next run restores the call. Nothing is one-way.
# - Every change (dropped / restored / repriced) is appended to
#   the ledger as a drift event with the old and new gap, the
#   ADP snapshot stamp, and the date. Frozen history - past
#   edition snapshots, published ledger entries, tag_at_pick
#   rows - is never rewritten.
# - A player who has vanished from the new ADP snapshot cannot
#   be repriced; his call is left exactly as served (never drop
#   on missing data) and named in the notes.
#
# Cadence: weekly, from generation until the edition's expiry,
# run by the jobs app the same way generation runs (see
# scripts/revalidate_br_tags.py). Weekly matches the speed ADP
# actually moves in the offseason; the pass is idempotent, so a
# missed or doubled run changes nothing.

_REVISION_RE = re.compile(r"^(?P<base>.+?)(?:-r(?P<n>\d+))?$")


def _next_revision_id(edition_id: str) -> str:
    """The next revision id in the edition's rN sequence:
    ``2027-preseason`` -> ``2027-preseason-r2``,
    ``2027-preseason-r7`` -> ``2027-preseason-r8``."""
    m = _REVISION_RE.match(str(edition_id or ""))
    if not m:
        return f"{edition_id}-r2"
    n = int(m.group("n") or 1) + 1
    return f"{m.group('base')}-r{n}"


def _drift_basis(call: Mapping) -> tuple:
    """(basis_gap, tier) for a spine-shaped call: the gap frozen
    at generation and the tier it was minted in. A Target minted
    strict can never quietly become a floor call as its gap
    shrinks (or vice versa), so the basis is pinned on the call
    at the first revalidation that touches it and read back on
    every later run: tier is ``floor`` when the frozen gap sat
    in the floor tier for the verb, else ``strict``."""
    drift = call.get("drift")
    if isinstance(drift, Mapping) and drift.get("basis_gap") is not None:
        return drift.get("basis_gap"), drift.get("tier")
    return call.get("gap"), None


def _target_drift(call: Mapping, new_adp, new_rank: int,
                  exp_rank: int) -> tuple:
    """(serves, reason, tier) for a Target at the current price.
    The shipped generation premises, re-checked on price alone:
    the gap floor for the call's own tier, the Target band, the
    surface ceiling, and the elite veto."""
    pos = str(call.get("position") or "").upper()
    basis_gap, tier = _drift_basis(call)
    if tier is None:
        tier = ("floor" if basis_gap is not None
                and int(basis_gap) < TARGET_MIN_GAP else "strict")
    min_gap = (TARGET_FLOOR_MIN_GAP if tier == "floor"
               else TARGET_MIN_GAP)
    new_gap = int(new_rank) - int(exp_rank)
    if (new_adp is not None and float(new_adp) <= ELITE_ADP) \
            or int(new_rank) <= ELITE_POS_RANK.get(pos, 12):
        return False, (f"priced elite at the current ADP "
                       f"({pos}{int(new_rank)}): no edge left "
                       f"to claim"), tier
    ceiling = SURFACE_CEILING.get(pos)
    if ceiling is not None and int(new_rank) > ceiling:
        return False, (f"price drifted past the surface ceiling "
                       f"({pos}{int(new_rank)} > {pos}{ceiling})"), tier
    if not _target_priced(new_adp, int(new_rank), pos):
        return False, (f"price drifted out of the Target band "
                       f"({pos}{int(new_rank)}, ADP "
                       f"{float(new_adp):.0f}): Upside-priced now, "
                       f"and Upside needs its own gates"), tier
    if new_gap < min_gap:
        return False, (f"gap closed: {int(basis_gap) if basis_gap is not None else '?'}"
                       f" -> {new_gap} at the current ADP "
                       f"({pos}{int(new_rank)} vs projected "
                       f"{pos}{int(exp_rank)}), under the "
                       f"{tier} floor of {min_gap}"), tier
    return True, None, tier


def _fade_drift(call: Mapping, new_adp, new_rank: int) -> tuple:
    """(serves, reason, new_gap_or_None, tier) for a Fade at the
    current price. Every Fade form requires a popular price, so
    drifting past FADE_POPULAR_RANK ends any of them. Spine-shaped
    Fades (they carry a frozen expected rank) also re-check their
    own leg's gap line; profile Fades (receiving-led, TD-propped)
    carry no frozen expected rank, so the popular-price premise
    is the price claim that can drift for them."""
    pos = str(call.get("position") or "").upper()
    if int(new_rank) > FADE_POPULAR_RANK:
        return False, (f"no longer priced popular "
                       f"({pos}{int(new_rank)} past the top-"
                       f"{FADE_POPULAR_RANK} cap): nothing left "
                       f"to fade at that price"), None, None
    exp_rank = call.get("expected_rank")
    if exp_rank is None:
        return True, None, None, None
    basis_gap, tier = _drift_basis(call)
    new_gap = int(new_rank) - int(exp_rank)
    legs = [str(l) for l in call.get("legs") or []]
    if "spine_overprice" in legs:
        if tier is None:
            tier = ("floor" if basis_gap is not None
                    and int(basis_gap) > -SPINE_FADE_MIN_GAP
                    else "strict")
        min_gap = (FADE_FLOOR_MIN_GAP if tier == "floor"
                   else SPINE_FADE_MIN_GAP)
        if new_gap > -min_gap:
            return False, (f"overprice gap closed: "
                           f"{int(basis_gap) if basis_gap is not None else '?'}"
                           f" -> {new_gap} at the current ADP, "
                           f"inside the {tier} line of "
                           f"-{min_gap}"), new_gap, tier
        return True, None, new_gap, tier
    if "rookie_no_production" in legs:
        if tier is None:
            tier = ("floor" if basis_gap is not None
                    and int(basis_gap) > 0 else "strict")
        max_gap = 2 if tier == "floor" else 0
        if new_gap > max_gap:
            return False, (f"the projection now endorses the "
                           f"price (gap {new_gap} > {max_gap}): "
                           f"the rookie Fade's premise is gone"), \
                new_gap, tier
        return True, None, new_gap, tier
    # Tier-form spine Fade (price-gate form iii): the expected
    # rank must stay a full tier below the price rank.
    if not (_tier(int(exp_rank)) >= _tier(int(new_rank)) + 1):
        return False, (f"price fell to the projection's tier "
                       f"({pos}{int(new_rank)} vs projected "
                       f"{pos}{int(exp_rank)}): the full-tier "
                       f"overprice is gone"), new_gap, tier
    return True, None, new_gap, tier


def _upside_drift(call: Mapping, new_adp, new_rank: int) -> tuple:
    """(serves, reason, candidate) for an Upside Shot at the
    current price: pure band membership. Rising into Target
    pricing ends the Upside claim (the deep-price premise is
    gone) but does NOT promote the call - a Target needs the
    full Target gates (gap + situation leg) at generation, so
    the riser is reported as a candidate instead. Rising into
    elite pricing, or drifting past the ADP-300 bound or the
    surface ceiling, also ends it."""
    pos = str(call.get("position") or "").upper()
    if _target_priced(new_adp, int(new_rank), pos):
        return False, (f"price rose into the Target band "
                       f"({pos}{int(new_rank)}, ADP "
                       f"{float(new_adp):.0f}): the deep-price "
                       f"premise is gone"), True
    if int(new_rank) <= UPSIDE_ELITE_PRICE_POS_RANK:
        return False, (f"priced elite at the current ADP "
                       f"({pos}{int(new_rank)}): graduated out "
                       f"of the Upside claim"), False
    if not _upside_priced(new_adp, int(new_rank), pos):
        return False, (f"price left the Upside band "
                       f"({pos}{int(new_rank)}, ADP "
                       f"{float(new_adp):.0f}): past the "
                       f"ADP-{UPSIDE_ADP_CEILING:.0f} bound or "
                       f"the surface ceiling"), False
    return True, None, False


def revalidate_edition(edition: Mapping, *, cost=None,
                       cost_source: Optional[str] = None,
                       as_of: Optional[str] = None,
                       index: Optional[Mapping] = None,
                       notes: Optional[list] = None) -> tuple:
    """Reprice the CURRENT edition against the newest ADP
    snapshot. Returns (new_edition, events, notes); new_edition
    is None when nothing changed (no revision is written for a
    no-op run). ``cost`` / ``cost_source`` / ``index`` are
    injectable for tests, exactly as in generate_edition; in
    production the cost map is re-read from the edition's basis
    season file and cost_source is that snapshot's basename -
    the stamp every drift event carries.

    The frozen expected rank on each spine call is the anchor;
    only the price side moves. Calls without a frozen expected
    rank (profile Fades) are re-checked on their price premise
    (the popular cap). Non-spine Buys cannot occur from this
    generator; one arriving from elsewhere is left as served
    and named, never silently dropped."""
    notes = notes if notes is not None else []
    if not edition or not isinstance(edition.get("calls"), list):
        notes.append("drift revalidation skipped: no current "
                     "edition to reprice")
        return None, [], notes
    season = int(edition.get("season") or 0)
    basis = _basis_season(season)
    try:
        basis = int((edition.get("costBasis") or {}).get(
            "adp_season") or basis)
    except (TypeError, ValueError):
        pass
    if cost is None:
        cost = redraft_cost(basis, notes)
        if cost_source is None:
            cost_source = redraft_cost_source(basis)
    if not cost:
        notes.append("drift revalidation skipped: no ADP "
                     "snapshot for the basis season to reprice "
                     "against (never guessed)")
        return None, [], notes
    if index is None:
        index = _players_index()
    if as_of is None:
        from datetime import date
        as_of = date.today().isoformat()
    ranks = _cost_ranks(cost, index)
    events: list = []
    candidates: list = []
    unverifiable: list = []
    new_calls: list = []
    for raw in edition.get("calls") or []:
        call = copy.deepcopy(raw)
        pid = str(call.get("player_id") or "")
        verb = call.get("verb")
        drift = call.get("drift") if isinstance(
            call.get("drift"), Mapping) else {}
        prev_state = drift.get("state") or "serving"
        new_adp = cost.get(pid)
        new_rank = ranks.get(pid)
        if new_adp is None or new_rank is None:
            unverifiable.append(str(call.get("name") or pid))
            new_calls.append(call)
            continue
        old_stamp = call.get("cost") if isinstance(
            call.get("cost"), Mapping) else {}
        old_rank = old_stamp.get("cost_rank")
        if old_rank is None:
            old_rank = call.get("price_rank")
        old_adp = old_stamp.get("adp")
        old_gap = drift.get("gap", call.get("gap"))
        new_gap = None
        tier = drift.get("tier")
        reason = None
        serves = True
        if verb == "Buy":
            exp_rank = call.get("expected_rank")
            if exp_rank is None:
                notes.append(
                    f"drift: Buy without a frozen expected rank "
                    f"left as served (not spine-shaped): "
                    f"{call.get('name')}")
                new_calls.append(call)
                continue
            serves, reason, tier = _target_drift(
                call, new_adp, int(new_rank), int(exp_rank))
            new_gap = int(new_rank) - int(exp_rank)
        elif verb == "Fade":
            serves, reason, new_gap, tier = _fade_drift(
                call, new_adp, int(new_rank))
        elif verb == "Upside Shot":
            serves, reason, is_candidate = _upside_drift(
                call, new_adp, int(new_rank))
            if is_candidate:
                candidates.append(str(call.get("name") or pid))
        else:
            new_calls.append(call)
            continue
        state = "serving" if serves else "dropped"
        price_moved = (old_rank is None
                       or int(old_rank) != int(new_rank)
                       or old_adp is None
                       or abs(float(old_adp) - float(new_adp)) > 0.05)
        if state == prev_state and not price_moved:
            new_calls.append(call)
            continue
        basis_gap, _t = _drift_basis(call)
        call["cost"] = cost_stamp(pid, cost, ranks)
        if call.get("expected_rank") is not None and new_gap is not None:
            call["gap"] = new_gap
            call["price_rank"] = int(new_rank)
        call["drift"] = {
            "state": state,
            "basis_gap": basis_gap,
            "tier": tier,
            "gap": new_gap,
            "price_rank": int(new_rank),
            "adp": round(float(new_adp), 1),
            "checked": as_of,
            "adp_source": cost_source,
            "reason": reason,
        }
        if state != prev_state:
            events.append({
                "player_id": pid, "name": call.get("name"),
                "verb": verb,
                "action": "dropped" if state == "dropped"
                else "restored",
                "old_gap": old_gap, "new_gap": new_gap,
                "old_price_rank": old_rank,
                "new_price_rank": int(new_rank),
                "old_adp": old_adp,
                "new_adp": round(float(new_adp), 1),
                "reason": reason if state == "dropped" else
                "price drifted back inside the call's premise",
            })
        elif price_moved:
            events.append({
                "player_id": pid, "name": call.get("name"),
                "verb": verb, "action": "repriced",
                "old_gap": old_gap, "new_gap": new_gap,
                "old_price_rank": old_rank,
                "new_price_rank": int(new_rank),
                "old_adp": old_adp,
                "new_adp": round(float(new_adp), 1),
                "reason": None,
            })
        new_calls.append(call)
    if unverifiable:
        notes.append(
            f"drift: {len(unverifiable)} call(s) absent from "
            f"the new ADP snapshot, left as served (never drop "
            f"on missing data): "
            f"{', '.join(sorted(unverifiable)[:5])}")
    if candidates:
        notes.append(
            f"drift: Upside Shot(s) rose into Target pricing "
            f"and left the Upside board (NOT auto-promoted - a "
            f"Target needs the full gates at generation): "
            f"{', '.join(sorted(candidates))}")
    if not events:
        notes.append("drift revalidation: every served call's "
                     "price premise still holds at the current "
                     "ADP; no revision written")
        return None, [], notes
    new_edition = copy.deepcopy(dict(edition))
    new_edition["edition"] = _next_revision_id(edition.get("edition"))
    new_edition["asOf"] = as_of
    new_edition["calls"] = new_calls
    new_edition["drift"] = {
        "base_edition": edition.get("edition"),
        "revalidated": as_of,
        "adp_season": basis,
        "adp_source": cost_source,
        "events": len(events),
        "dropped": sum(1 for e in events
                       if e["action"] == "dropped"),
        "restored": sum(1 for e in events
                        if e["action"] == "restored"),
    }
    return new_edition, events, notes


def write_revalidation(edition: Mapping, events: list) -> dict:
    """Freeze a drift revision: the new snapshot becomes the
    current edition (the base snapshot is never edited), and the
    drift events are appended to the ledger. Unlike
    write_edition this does NOT re-publish the calls: their
    publication entries live under the generation revision that
    minted them, and the drift events are the revision's ledger
    record - one entry per change, append-only like everything
    else in the ledger."""
    from dashboard_services import br_tags
    os.makedirs(br_tags.EDITIONS_DIR, exist_ok=True)
    edition_id = str(edition["edition"])
    snapshot_path = os.path.join(br_tags.EDITIONS_DIR,
                                 edition_id + ".json")
    with open(snapshot_path, "w", encoding="utf-8") as fh:
        json.dump(edition, fh, indent=1)
    with open(br_tags.CURRENT_PATH, "w", encoding="utf-8") as fh:
        json.dump(edition, fh, indent=1)
    ledger = br_tags.load_ledger()
    drift_meta = edition.get("drift") or {}
    for event in events:
        ledger["entries"].append({
            "kind": "drift",
            "edition": edition_id,
            "base_edition": drift_meta.get("base_edition"),
            "season": edition.get("season"),
            "date": drift_meta.get("revalidated"),
            "adp_season": drift_meta.get("adp_season"),
            "adp_source": drift_meta.get("adp_source"),
            **event,
        })
    with open(br_tags.LEDGER_PATH, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=1)
    return {"edition": edition_id, "events": len(events),
            "ledger_added": len(events)}
