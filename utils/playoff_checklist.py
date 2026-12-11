"""Playoff-window roster checklist (Kaedon's 2026-12-09 playoff thread).

One shared home for the playoff-run roster checks so the dashboard Next
Steps queue (and the GM brief built on it) and the Waivers K/D/ST
streaming ranker all read the same logic instead of triplicating it:

  * Set TWO defenses: pair soft schedules across the playoff weeks. A
    roster carrying one defense with a bad projected matchup in a
    playoff week gets a named partner that covers that week; two
    defenses that share the same weak week get flagged the same way.
  * Cut decoration: a second kicker, a backup QB in a 1QB league, a
    second TE behind an elite TE. Every cut names what the freed spot
    is for (the D/ST pair add, or a handcuff stash) — a drop with no
    named purpose is never emitted.
  * Settle the kicker: in the window, free-agent kickers rank by their
    SUMMED playoff-week projection instead of one week at a time.

Window: the league's own ``playoff_week_start`` (default 15, the site's
fallback) plus the site's existing run-up convention — the digest
calendar nudge (utils/digest.py ``calendar_action``) starts firing two
weeks before the playoffs, and this checklist uses the same two-week
run-up. Playoff weeks are ``playoff_week_start .. +2`` (Weeks 15-17 in
a standard league).

All inputs are plain data and every function is pure. Points come from
the caller's per-week projection maps (Sleeper weekly projections via
``load_week_projection`` + ``weekly_projection_points`` under the
league's scoring settings). Missing data means no verdict: a defense
with no projection in ANY window week produces no pair finding, and a
week with no projection at all is never called weak or strong.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

# The digest calendar nudge starts two weeks before playoff_week_start;
# the checklist shares that run-up so surfaces agree on "playoff time".
RUN_UP_WEEKS = 2
DEFAULT_PLAYOFF_WEEK_START = 15
PLAYOFF_WEEK_COUNT = 3
LAST_WEEK = 18

# A week counts as a bad projected matchup when the defense's projection
# sits in the bottom third of that week's defense projections.
WEAK_FRACTION = 1.0 / 3.0


def playoff_window(current_week, playoff_week_start=None) -> dict:
    """The playoff window for a league, or ``active: False`` outside it.

    Returns {"active", "weeks", "weeks_left", "playoff_week_start"}:
    ``weeks`` is the full playoff span, ``weeks_left`` only the weeks at
    or after ``current_week``. Active from two weeks before the playoff
    start (the site's run-up) through the last playoff week.
    """
    try:
        pws = int(playoff_week_start or 0)
    except (TypeError, ValueError):
        pws = 0
    if not 1 <= pws <= LAST_WEEK:
        pws = DEFAULT_PLAYOFF_WEEK_START
    weeks = [w for w in range(pws, min(pws + PLAYOFF_WEEK_COUNT, LAST_WEEK + 1))]
    try:
        cw = int(current_week or 0)
    except (TypeError, ValueError):
        cw = 0
    active = bool(weeks) and (pws - RUN_UP_WEEKS) <= cw <= weeks[-1]
    return {
        "active": active,
        "weeks": weeks,
        "weeks_left": [w for w in weeks if w >= cw] if cw else list(weeks),
        "playoff_week_start": pws,
    }


def _week_weak_pids(week_pts: Dict[str, Optional[float]]) -> set:
    """Pids whose projection sits in the bottom third of the week.

    Only pids with a real projection participate; a pid absent from the
    map (bye / no data) is judged by the caller, never here.
    """
    vals = sorted(v for v in week_pts.values() if v is not None)
    if len(vals) < 3:
        return set()
    weak = set()
    for pid, pts in week_pts.items():
        if pts is None:
            continue
        rank = sum(1 for v in vals if v < pts)
        if rank < len(vals) * WEAK_FRACTION:
            weak.add(pid)
    return weak


def _pair_scores(roster_pts: Dict[int, Optional[float]],
                 cand_pts: Dict[int, Optional[float]],
                 weeks: List[int]):
    """(worst-week best, summed best) for a roster/candidate pair.

    A missing projection counts as 0 for coverage math only when the
    other side has a number; a week where BOTH sides are missing is
    skipped entirely (no data, no verdict).
    """
    bests = []
    for w in weeks:
        r = roster_pts.get(w)
        c = cand_pts.get(w)
        if r is None and c is None:
            continue
        bests.append(max(r or 0.0, c or 0.0))
    if not bests:
        return None
    return (min(bests), sum(bests))


def def_pair_check(roster_def_pids: Iterable[str],
                   available_def_pids: Iterable[str],
                   weekly_def_pts: Dict[int, Dict[str, Optional[float]]],
                   weeks: List[int]) -> Optional[dict]:
    """Flag a playoff D/ST hole and name the available defense covering it.

    ``weekly_def_pts`` maps week -> {def pid: projected points or None}
    for every defense the caller could score (rostered + available).
    Fires when:
      * the roster carries exactly ONE defense and it has a weak week
        (bottom-third projection, or no projection in a week where the
        pool has projections — a bye), or
      * the roster carries TWO defenses whose best combined projection
        is still weak in some week (shared weak week / redundancy).
    The named partner maximizes the pair's worst week, then the pair's
    summed weeks. Returns None when coverage is fine or data is absent.
    """
    roster = [str(p) for p in (roster_def_pids or [])]
    available = [str(p) for p in (available_def_pids or [])
                 if str(p) not in set(roster)]
    if len(roster) not in (1, 2) or not available or not weeks:
        return None

    def pts(pid, w):
        return (weekly_def_pts.get(w) or {}).get(pid)

    # No data at all for the rostered side -> no verdict.
    if all(pts(pid, w) is None for pid in roster for w in weeks):
        return None

    weak_by_week = {w: _week_weak_pids(weekly_def_pts.get(w) or {})
                    for w in weeks}

    def is_weak(pid, w):
        p = pts(pid, w)
        if p is None:
            # No projection in a week the pool does project = bye hole.
            return any(v is not None
                       for v in (weekly_def_pts.get(w) or {}).values())
        return pid in weak_by_week[w]

    if len(roster) == 1:
        base = roster[0]
        weak_weeks = [w for w in weeks if is_weak(base, w)]
        if not weak_weeks:
            return None
        base_pts = {w: pts(base, w) for w in weeks}
        kind = "def_pair"
        drop_pid = None
    else:
        weak_weeks = []
        for w in weeks:
            pair = [pts(pid, w) for pid in roster]
            if all(p is None for p in pair):
                if any(v is not None
                       for v in (weekly_def_pts.get(w) or {}).values()):
                    weak_weeks.append(w)
                continue
            best_pid = max(roster, key=lambda pid: pts(pid, w) or 0.0)
            if is_weak(best_pid, w):
                weak_weeks.append(w)
        if not weak_weeks:
            return None
        base_pts = {}
        for w in weeks:
            pair = [pts(pid, w) for pid in roster]
            base_pts[w] = None if all(p is None for p in pair) \
                else max(p or 0.0 for p in pair)
        kind = "def_pair_redundant"
        # The drop candidate is the defense contributing less over the
        # whole window (the redundant body the partner replaces).
        sums = {pid: sum(pts(pid, w) or 0.0 for w in weeks) for pid in roster}
        drop_pid = min(roster, key=lambda pid: (sums[pid], pid))

    worst_week = min(
        weak_weeks,
        key=lambda w: (base_pts.get(w) if base_pts.get(w) is not None else 0.0, w),
    )
    best_cand = None
    best_key = None
    for cand in available:
        cand_pts = {w: pts(cand, w) for w in weeks}
        scored = _pair_scores(base_pts, cand_pts, weeks)
        if scored is None:
            continue
        # The partner must actually improve the worst week.
        cand_worst = cand_pts.get(worst_week)
        if (cand_worst or 0.0) <= (base_pts.get(worst_week) or 0.0):
            continue
        key = (scored[0], scored[1], cand)
        if best_key is None or key > best_key:
            best_key = key
            best_cand = cand
    if best_cand is None:
        return None
    return {
        "kind": kind,
        "weak_week": worst_week,
        "weak_weeks": weak_weeks,
        "add_pid": best_cand,
        "add_week_pts": pts(best_cand, worst_week),
        "roster_week_pts": base_pts.get(worst_week),
        "roster_pids": list(roster),
        "drop_pid": drop_pid,
        "pair_worst": best_key[0],
        "pair_total": best_key[1],
    }


def summed_window_points(weekly_pts: Dict[int, Dict[str, Optional[float]]],
                         pids: Iterable[str],
                         weeks: List[int]) -> Dict[str, Optional[float]]:
    """{pid: summed points over ``weeks``} from per-week point maps.

    Weeks where the pid has no projection are skipped (a bye week
    contributes nothing, which is exactly the settle-it math); a pid
    with no projection in ANY week maps to None — no data, no number.
    """
    out: Dict[str, Optional[float]] = {}
    for pid in pids or []:
        pid = str(pid)
        total = 0.0
        seen = False
        for w in weeks or []:
            v = (weekly_pts.get(w) or {}).get(pid)
            if v is None:
                continue
            total += float(v)
            seen = True
        out[pid] = round(total, 2) if seen else None
    return out


_SERIOUS_STATUSES = {"IR", "O", "OUT", "D", "DOUBTFUL", "SUS", "PUP"}
# Back-compat alias (the set gates every keeper, not just QBs).
_SERIOUS_QB_STATUSES = _SERIOUS_STATUSES


def decoration_cuts(*, roster_pids: Iterable[str],
                    positions: Dict[str, str],
                    roster_positions: Optional[Iterable[str]],
                    values: Optional[Dict[str, float]] = None,
                    forward_pts: Optional[Dict[str, float]] = None,
                    injury_status: Optional[Dict[str, str]] = None,
                    elite_te_pids: Optional[Iterable[str]] = None,
                    purpose: str = "",
                    is_dynasty: bool = False,
                    bye_weeks: Optional[Dict[str, Optional[int]]] = None,
                    coverage_weeks: Optional[Iterable[int]] = None,
                    weekly_pts: Optional[Dict[int, Dict[str, Optional[float]]]] = None) -> List[dict]:
    """Playoff-window decoration on a roster, weakest body first per kind.

    Flags (each finding names the drop and carries ``purpose`` — the
    caller states what the freed spot is for, and a cut is never
    emitted without one):
      * ``cut_second_kicker``: more than one rostered kicker.
      * ``cut_backup_qb``: a backup QB in a 1QB league. Superflex is
        read from the league's own roster_positions via
        utils.lineups.is_superflex_lineup; in SF (or with 2+ QB slots)
        two QBs is a lineup, not decoration, and nothing fires. The
        starter must be healthy — a hurt starter makes the backup real
        coverage, not decoration.
      * ``cut_second_te``: a second TE behind an elite TE, where
        ``elite_te_pids`` is derived by the caller from the site's own
        model values (top of the TE value table), never a name list.

    Dynasty guard (Kaedon, 2026-12-11): in a dynasty league the QB and
    TE cuts never fire. A QB3 or a second TE there is a multi-year
    asset, not a redraft streamer body, and trading one for a one-week
    D/ST pair or handcuff stash is bad advice. The kicker cut still
    fires — kickers carry no dynasty value.

    Coverage guard (Kaedon, 2026-12-11): a QB/TE cut never fires when
    the keeper cannot cover a week the team still has to field a
    lineup for. ``coverage_weeks`` is every remaining week from the
    current week through the last playoff week (callers pass it; the
    playoff weeks alone are NOT enough — the checklist is already
    active in the run-up, when a Week 14 bye can leave the "backup"
    as that week's starter). A keeper is unavailable in a week when
    his bye falls there (``bye_weeks``), or when ``weekly_pts`` gives
    him no projection in a week a same-position peer does have one
    (the feed's bye signature), or when every keeper at the position
    carries a serious injury status.
    """
    if not purpose:
        return []
    values = values or {}
    forward_pts = forward_pts or {}
    injury_status = injury_status or {}
    bye_weeks = bye_weeks or {}
    weekly_pts = weekly_pts or {}
    coverage = [int(w) for w in (coverage_weeks or [])]
    elite = {str(p) for p in (elite_te_pids or [])}
    roster = [str(p) for p in (roster_pids or [])]

    def _unavailable(pid, week, peers):
        try:
            bw = bye_weeks.get(pid)
            if bw is not None and int(bw) == int(week):
                return True
        except (TypeError, ValueError):
            pass
        pts_map = weekly_pts.get(week) or {}
        if pid in pts_map and pts_map.get(pid) is None:
            # No projection in a week a same-position peer has one is
            # the feed's bye/out signature; both missing is no data.
            return any(pts_map.get(p) is not None for p in peers)
        return False

    def _coverage_needed(keepers, peers):
        """True when the backup is real coverage in a remaining week."""
        if not keepers:
            return False
        if all(str(injury_status.get(k) or "").strip().upper()
               in _SERIOUS_STATUSES for k in keepers):
            return True
        return any(
            all(_unavailable(k, w, peers) for k in keepers)
            for w in coverage)

    def pos(pid):
        return str((positions or {}).get(pid) or "").upper()

    def rank_key(pid):
        # Weakest = lowest forward projection, then lowest model value.
        fp = forward_pts.get(pid)
        return (fp if fp is not None else float("inf"),
                values.get(pid) if values.get(pid) is not None
                else float("inf"), pid)

    findings: List[dict] = []

    kickers = [p for p in roster if pos(p) == "K"]
    if len(kickers) >= 2:
        drop = min(kickers, key=rank_key)
        findings.append({
            "kind": "cut_second_kicker", "drop_pid": drop,
            "keep_pids": [p for p in kickers if p != drop],
            "purpose": purpose,
        })

    try:
        from utils.lineups import count_lineup_slots, is_superflex_lineup, slot_total
        counts = count_lineup_slots(list(roster_positions or []))
        qb_slots = int(slot_total(counts, {"QB"}) or 0)
        is_sf = bool(is_superflex_lineup(list(roster_positions or [])))
    except Exception:
        qb_slots, is_sf = 1, False
    qbs = [p for p in roster if pos(p) == "QB"]
    if (len(qbs) >= 2 and not is_sf and qb_slots <= 1
            and not is_dynasty):
        starter = max(qbs, key=lambda p: (
            forward_pts.get(p) if forward_pts.get(p) is not None else -1e18,
            values.get(p) if values.get(p) is not None else -1e18))
        peers = [p for p in qbs if p != starter]
        if not _coverage_needed([starter], peers):
            drop = min(peers, key=rank_key)
            findings.append({
                "kind": "cut_backup_qb", "drop_pid": drop,
                "keep_pids": [starter], "purpose": purpose,
            })

    tes = [p for p in roster if pos(p) == "TE"]
    elite_rostered = [p for p in tes if p in elite]
    if elite_rostered and len(tes) >= 2 and not is_dynasty:
        drop = min((p for p in tes if p not in elite), key=rank_key,
                   default=None)
        if drop is not None and not _coverage_needed(
                elite_rostered, [drop]):
            findings.append({
                "kind": "cut_second_te", "drop_pid": drop,
                "keep_pids": list(elite_rostered), "purpose": purpose,
            })
    return findings
