"""Panic Meter engine: a weekly board computed from usage data.

Until 2026-12-28 the Panic Meter existed only as prose: a method guide
(``panic-meter-when-to-worry``) and one hand-authored Week 9 board, both
literal HTML in routes/guides_content.py. The claims audit (§47) found
no code, no table, and no grading mechanism behind the claim. This
module is the engine the guide describes, built to the settled doctrine:

* Only weekly starters are eligible: a player managers actually start,
  still being started on reputation (baseline production at his
  position inside the startable ranks).
* Injured players are never on the board (IR / Out / PUP / Doubtful /
  inactive in his team's latest game): there is no decision to panic
  about. A fill-in whose starter has returned is never on the board:
  his collapse is the depth chart restoring.
* A collapse that is already complete and universally known is not
  panic (the Kamara rule): backup-level usage for four-plus weeks with
  production already outside the startable ranks is a settled fact.
* Signals are ordered the way the guide orders them: volume security
  and matchup context are audited BEFORE the one-week cap is applied.
  A score of 7+ needs a three-week trend or a structural change (a
  room flip that has held two weeks, a held snap cliff, a quarterback
  change downstream of him). One bad week caps the score at 4, and
  circumstance discounts apply below the cap, never fill up to it.
* A top-five producer at his position cannot reach the Panic band on
  a slide alone; only a structural break moves him past 6.
* Every boarded player carries evidence lines built from the usage
  numbers themselves. There is no bare score.

Tuning pass of 2026-12-28 (backtest-gated on the 2026 W6-13 boards;
see the tuning notes in the claims audit): a persisted level shift
resets the baseline (the last three baseline games already at the
new level means the old level stops being the comparison), a Monitor
score with Panic-shaped evidence (usage and production both down
hard) promotes to Worry, a token appearance right after a missed
game is a failed injury return and belongs to the injury gate, and
the Relax anchor must be circumstance-explained (tough matchups or
an offense-wide slump) with efficiency intact.

The board freezes through dashboard_services.claims_history
(panic_board_snapshots) at generation, first write wins, and grades
through the same module (panic_board_grades): next-3-week PPG against
the player's own baseline and against a same-tier baseline of players
who did not board.

The core (``compute_panic_board``) is pure: it takes a normalized
weekly series per player and returns the board plus the gate audit.
Loaders adapt the site's stores (player_weekly_metrics in production,
the Sleeper week caches in the backtest) to that shape.
"""

from __future__ import annotations

import logging
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Doctrine constants (general gates only; tuned on the 2026 backtest,
# never to a name)
# ---------------------------------------------------------------------------

POSITIONS = ("QB", "RB", "WR", "TE")

# Baseline (pre-decline window) PPG rank a player must hold to count as
# a weekly starter people start on reputation.
STARTER_RANK = {"QB": 16, "RB": 36, "WR": 40, "TE": 16}
# Recent production already outside these ranks for weeks, with
# backup-level room usage, means the collapse is complete and known.
COMPLETE_RANK = {"QB": 24, "RB": 48, "WR": 55, "TE": 24}

MIN_GAMES = 6          # total games through the board week
BASELINE_MIN = 3       # games before the recent window
RECENT_N = 3           # the evidence window is always the last 3 games

ONE_WEEK_CAP = 4       # one bad game can never score above Monitor
PERSISTENCE_CAP = 6    # 7+ needs a 3-week trend or a structural change
TOP5_CAP = 6           # top-5 producer: Panic band only on structure
FULL_PANIC_CAP = 8     # 9-10 needs role + production + offense all gone

# Baseline reset: the last LEVEL_RESET_K games of the baseline window
# averaging at or under LEVEL_RESET_LEVEL of the earlier baseline's
# share means the level shift has persisted and the baseline becomes
# that tail (the same 0.75 "new level" constant the trajectory leg
# uses). K=3 keeps the reset baseline at the BASELINE_MIN game count.
LEVEL_RESET_K = 3
LEVEL_RESET_LEVEL = 0.75

# Monitor promotion: usage and production both down at least this
# hard is Panic-shaped evidence wearing a Monitor score.
PROMOTE_USAGE_MAX = 0.80
PROMOTE_PPG_MAX = 0.75

# Relax anchor: the slide must be circumstance-explained (an
# offense-wide slump at or under this team ratio, or a tough-matchup
# discount in the scoring) and efficiency must be at least this
# intact. An unexplained elite slide is not weather.
RELAX_TEAM_MAX = 0.85
RELAX_EFF_MIN = 0.85

ABSENCE_STATUSES = frozenset({
    "IR", "INJURED RESERVE", "OUT", "PUP", "NFI", "DOUBTFUL", "SUS",
    "SUSP", "SUSPENDED", "NA",
})

BANDS = (
    (9, "Full Panic", "pm-fullpanic"),
    (7, "Panic", "pm-panic"),
    (5, "Worry", "pm-worry"),
    (3, "Monitor", "pm-monitor"),
    (0, "Relax", "pm-relax"),
)


def band_for(score: int) -> Tuple[str, str]:
    for floor, name, css in BANDS:
        if score >= floor:
            return name, css
    return "Relax", "pm-relax"


def _f(v: Any) -> float:
    try:
        return float(v or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _avg(vals: Sequence[float]) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


# ---------------------------------------------------------------------------
# Series preparation
# ---------------------------------------------------------------------------

def _opportunities(row: Dict[str, Any], pos: str) -> float:
    if pos == "QB":
        return _f(row.get("pass_att")) + _f(row.get("carries"))
    return _f(row.get("targets")) + _f(row.get("carries"))


def _yards(row: Dict[str, Any], pos: str) -> float:
    if pos == "QB":
        return _f(row.get("pass_yards")) + _f(row.get("rush_yards"))
    return _f(row.get("rec_yards")) + _f(row.get("rush_yards"))


def prepare_pool(
    series_by_player: Dict[str, List[Dict[str, Any]]],
    meta_by_player: Dict[str, Dict[str, Any]],
    week: int,
) -> Dict[str, Dict[str, Any]]:
    """Enrich every player's rows (through ``week``) with the derived
    per-game fields the engine reads: opportunities, opportunity share,
    and team context. Returns {pid: {meta, rows, team_weeks}}."""
    # Team-week totals, from every player on the team that week.
    team_targets: Dict[Tuple[str, int], float] = {}
    team_carries: Dict[Tuple[str, int], float] = {}
    team_pass_att: Dict[Tuple[str, int], float] = {}
    team_points: Dict[Tuple[str, int], float] = {}
    team_weeks: Dict[str, set] = {}
    for pid, rows in series_by_player.items():
        meta = meta_by_player.get(pid) or {}
        pos = str(meta.get("pos") or meta.get("position") or "").upper()
        if pos not in POSITIONS:
            continue
        for row in rows:
            if int(row.get("week") or 0) > week:
                continue
            team = str(row.get("team") or meta.get("team") or "")
            if not team:
                continue
            wk = int(row.get("week") or 0)
            key = (team, wk)
            team_targets[key] = team_targets.get(key, 0.0) + _f(row.get("targets"))
            team_carries[key] = team_carries.get(key, 0.0) + _f(row.get("carries"))
            team_pass_att[key] = team_pass_att.get(key, 0.0) + _f(row.get("pass_att"))
            team_points[key] = team_points.get(key, 0.0) + _f(row.get("ppr_pts"))
            team_weeks.setdefault(team, set()).add(wk)

    pool: Dict[str, Dict[str, Any]] = {}
    for pid, rows in series_by_player.items():
        meta = meta_by_player.get(pid) or {}
        pos = str(meta.get("pos") or meta.get("position") or "").upper()
        if pos not in POSITIONS:
            continue
        out_rows = []
        for row in sorted(rows, key=lambda r: int(r.get("week") or 0)):
            if int(row.get("week") or 0) > week:
                continue
            team = str(row.get("team") or meta.get("team") or "")
            wk = int(row.get("week") or 0)
            r = dict(row)
            r["team"] = team
            r["opp"] = _opportunities(r, pos)
            tt = team_targets.get((team, wk), 0.0)
            tc = team_carries.get((team, wk), 0.0)
            if pos == "QB":
                tpa = team_pass_att.get((team, wk), 0.0)
                r["opp_share"] = (100.0 * _f(r.get("pass_att")) / tpa) if tpa > 0 else None
            elif pos == "RB":
                den = tt + tc
                r["opp_share"] = (100.0 * r["opp"] / den) if den > 0 else None
            else:
                r["opp_share"] = (100.0 * _f(r.get("targets")) / tt) if tt > 0 else None
            r["team_points"] = team_points.get((team, wk))
            out_rows.append(r)
        if out_rows:
            pool[pid] = {
                "meta": meta, "pos": pos, "rows": out_rows,
                "team": str(meta.get("team") or out_rows[-1].get("team") or ""),
                "team_weeks": team_weeks.get(
                    str(meta.get("team") or out_rows[-1].get("team") or ""), set()),
            }
    return pool


def _window_split(rows: List[Dict[str, Any]]):
    """(baseline_rows, recent_rows): recent is the last RECENT_N games,
    baseline is everything before them."""
    if len(rows) < MIN_GAMES:
        return None, None
    recent = rows[-RECENT_N:]
    baseline = rows[:-RECENT_N]
    if len(baseline) < BASELINE_MIN:
        return None, None
    return baseline, recent


def _series_avg(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    return _avg([_f(r.get(key)) for r in rows if r.get(key) is not None])


def _share_avg(rows: List[Dict[str, Any]]) -> Optional[float]:
    vals = [r.get("opp_share") for r in rows if r.get("opp_share") is not None]
    return _avg(vals) if vals else None


def _pos_ranks(pool: Dict[str, Dict[str, Any]], key_fn) -> Dict[str, int]:
    """Competition ranks (1 = best) per position from a per-player key."""
    by_pos: Dict[str, List[Tuple[str, float]]] = {}
    for pid, entry in pool.items():
        v = key_fn(entry)
        if v is None:
            continue
        by_pos.setdefault(entry["pos"], []).append((pid, v))
    ranks: Dict[str, int] = {}
    for pos, items in by_pos.items():
        items.sort(key=lambda t: -t[1])
        for i, (pid, _v) in enumerate(items, start=1):
            ranks[pid] = i
    return ranks


def _defense_allowance(pool: Dict[str, Dict[str, Any]], week: int,
                       schedule: Dict[int, Dict[str, str]]):
    """PPG allowed to each position by each defense through ``week``,
    from the pool's own rows and the schedule's opponent map. Returns
    {pos: {team: ppg_allowed}} and {pos: (tough_cut, soft_cut)} using
    the quartile of team allowances (lower allowed = tougher)."""
    allowed: Dict[str, Dict[str, List[float]]] = {}
    games: Dict[str, Dict[str, set]] = {}
    for entry in pool.values():
        pos = entry["pos"]
        for row in entry["rows"]:
            wk = int(row.get("week") or 0)
            opp = (schedule.get(wk) or {}).get(str(row.get("team") or ""))
            if not opp:
                continue
            allowed.setdefault(pos, {}).setdefault(opp, []).append(_f(row.get("ppr_pts")))
            games.setdefault(pos, {}).setdefault(opp, set()).add(wk)
    table: Dict[str, Dict[str, float]] = {}
    cuts: Dict[str, Tuple[float, float]] = {}
    for pos, by_team in allowed.items():
        # A defense's allowance is per opposing player-game; normalize by
        # the number of distinct opposing starters is overkill here: the
        # guide cites raw PPG allowed to the position, which is the sum
        # over the position group per game.
        per_game: Dict[str, float] = {}
        for team, pts in by_team.items():
            n_games = max(1, len(games[pos][team]))
            per_game[team] = sum(pts) / n_games
        table[pos] = per_game
        vals = sorted(per_game.values())
        if len(vals) >= 8:
            cuts[pos] = (vals[len(vals) // 4], vals[(3 * len(vals)) // 4])
    return table, cuts


# ---------------------------------------------------------------------------
# Eligibility gates
# ---------------------------------------------------------------------------

def _room_rows(pool: Dict[str, Dict[str, Any]], entry: Dict[str, Any]):
    """Same team + position group entries (the room he shares work with)."""
    team = entry["team"]
    pos = entry["pos"]
    return {
        pid: e for pid, e in pool.items()
        if e["team"] == team and e["pos"] == pos
    }


def _room_rank_series(pool: Dict[str, Dict[str, Any]], entry: Dict[str, Any],
                      pid: str) -> Dict[int, int]:
    """His rank inside his room by opportunities, per week he played."""
    room = _room_rows(pool, entry)
    ranks: Dict[int, int] = {}
    for row in entry["rows"]:
        wk = int(row.get("week") or 0)
        opps = []
        for rpid, rentry in room.items():
            rrow = next((r for r in rentry["rows"]
                         if int(r.get("week") or 0) == wk), None)
            if rrow is not None:
                opps.append((rpid, _f(rrow.get("opp"))))
        opps.sort(key=lambda t: -t[1])
        for i, (rpid, _o) in enumerate(opps, start=1):
            if rpid == pid:
                ranks[wk] = i
    return ranks


def _fill_in_returned(pool: Dict[str, Dict[str, Any]], entry: Dict[str, Any],
                      pid: str, baseline, recent) -> Optional[str]:
    """Name of the returned starter if this player is a fill-in whose
    spike came while that starter was out and the starter is back."""
    if entry["pos"] == "QB":
        return None
    room = _room_rows(pool, entry)
    my_weeks = {int(r.get("week") or 0) for r in entry["rows"]}
    latest_week = max(my_weeks) if my_weeks else 0
    base_opp = _series_avg(baseline, "opp") or 0.0
    recent_opp = _series_avg(recent, "opp") or 0.0
    if base_opp <= 0 or recent_opp < 1.3 * base_opp:
        return None  # no fill-in spike to explain away
    for rpid, rentry in room.items():
        if rpid == pid:
            continue
        rweeks = {int(r.get("week") or 0): r for r in rentry["rows"]}
        rbase, _rrecent = _window_split(rentry["rows"])
        if rbase is None:
            continue
        r_base_opp = _series_avg(rbase, "opp") or 0.0
        if r_base_opp <= base_opp:
            continue  # he was not ahead of this player before the absence
        # Absent for 2+ of the player's recent-window team games, and
        # back in the latest game at something like his old role.
        recent_weeks = sorted(my_weeks)[-RECENT_N:]
        missed = sum(1 for w in recent_weeks if w not in rweeks)
        latest = rweeks.get(latest_week)
        if missed >= 2 and latest is not None and _f(latest.get("opp")) >= 0.6 * r_base_opp:
            meta = rentry["meta"]
            return str(meta.get("name") or rpid)
    return None


def _collapse_complete(pool: Dict[str, Dict[str, Any]], entry: Dict[str, Any],
                       pid: str, recent_ppg_rank: Optional[int]) -> bool:
    """Backup-level room usage for 4+ straight games and production
    already outside the startable ranks: the collapse is a settled,
    universally known fact, not a panic decision."""
    pos = entry["pos"]
    rows = entry["rows"]
    if len(rows) < 4 or recent_ppg_rank is None:
        return False
    if recent_ppg_rank <= COMPLETE_RANK[pos]:
        return False
    last4 = rows[-4:]
    if pos == "QB":
        buried = 0
        for row in last4:
            share = row.get("opp_share")
            if share is not None and share < 60.0:
                buried += 1
        return buried >= 3
    ranks = _room_rank_series(pool, entry, pid)
    return all(ranks.get(int(r.get("week") or 0), 0) >= 3 for r in last4)


def _structural_flags(pool: Dict[str, Dict[str, Any]], entry: Dict[str, Any],
                      pid: str, baseline, recent) -> Dict[str, Any]:
    """Structural changes: the only fast lane past the persistence gate."""
    flags: Dict[str, Any] = {}
    rows = entry["rows"]
    base_snap = _series_avg(baseline, "snap_pct")
    # Room flip: a roommate now out-earns him in each of the last two
    # games after trailing him across the baseline window.
    if entry["pos"] != "QB":
        room = _room_rows(pool, entry)
        base_opp = _series_avg(baseline, "opp") or 0.0
        last2 = rows[-2:]
        for rpid, rentry in room.items():
            if rpid == pid:
                continue
            rbase, _ = _window_split(rentry["rows"])
            if rbase is None:
                continue
            if (_series_avg(rbase, "opp") or 0.0) >= base_opp:
                continue
            rmap = {int(r.get("week") or 0): r for r in rentry["rows"]}
            flipped = True
            for row in last2:
                rrow = rmap.get(int(row.get("week") or 0))
                if rrow is None or _f(rrow.get("opp")) < _f(row.get("opp")):
                    flipped = False
                    break
            if flipped and len(last2) == 2:
                flags["room_flip"] = str(rentry["meta"].get("name") or rpid)
                break
    # Snap cliff that held: snap share at least 20 points under the
    # baseline average in each of the last two games.
    if base_snap is not None and len(rows) >= 2:
        if all((r.get("snap_pct") is not None
                and _f(r.get("snap_pct")) <= base_snap - 20.0)
               for r in rows[-2:]):
            flags["snap_cliff"] = True
    # Quarterback change downstream of him: his team's pass-attempt
    # leader across the recent window is not the baseline leader.
    team = entry["team"]
    qb_by_week: Dict[int, str] = {}
    qb_base_att: Dict[str, float] = {}
    qb_recent_att: Dict[str, float] = {}
    base_weeks = {int(r.get("week") or 0) for r in baseline}
    recent_weeks = {int(r.get("week") or 0) for r in recent}
    for epid, eentry in pool.items():
        if eentry["pos"] != "QB" or eentry["team"] != team:
            continue
        for row in eentry["rows"]:
            wk = int(row.get("week") or 0)
            if wk in base_weeks:
                qb_base_att[epid] = qb_base_att.get(epid, 0.0) + _f(row.get("pass_att"))
            if wk in recent_weeks:
                qb_recent_att[epid] = qb_recent_att.get(epid, 0.0) + _f(row.get("pass_att"))
    if qb_base_att and qb_recent_att:
        base_leader = max(qb_base_att, key=qb_base_att.get)
        recent_leader = max(qb_recent_att, key=qb_recent_att.get)
        if base_leader != recent_leader and pid != recent_leader:
            if entry["pos"] == "QB" and pid == base_leader:
                flags["qb_benched"] = True
            elif entry["pos"] != "QB":
                flags["qb_change"] = True
    return flags


# ---------------------------------------------------------------------------
# Baseline reset for a persisted level shift
# ---------------------------------------------------------------------------

def _reset_baseline(baseline):
    """(baseline, reset?) with the baseline cut to its tail when the
    level shift has already persisted through it.

    A post-absence level shift looks like a fresh decline every week
    for as long as the pre-shift games anchor the baseline: the same
    drop re-boards (Aaron Jones Sr. boarded six straight weeks of the
    2026 backtest, the last three as misses while his points recovered
    at the new level). When the last LEVEL_RESET_K baseline games
    already sit at the new level (share at or under LEVEL_RESET_LEVEL
    of the earlier baseline's), the baseline becomes that tail: the
    meter measures him against the player he has been for weeks. The
    first boards at the shift still fire (the tail test needs the
    shift to predate the recent window entirely), and a further
    decline from the new level still scores against it.
    """
    if len(baseline) < LEVEL_RESET_K + 3:
        return baseline, False
    tail = baseline[-LEVEL_RESET_K:]
    head = baseline[:-LEVEL_RESET_K]
    tail_share = _share_avg(tail)
    head_share = _share_avg(head)
    if tail_share is not None and head_share:
        return (tail, True) if tail_share <= LEVEL_RESET_LEVEL * head_share else (baseline, False)
    tail_opp = _series_avg(tail, "opp")
    head_opp = _series_avg(head, "opp")
    if tail_opp is not None and head_opp:
        return (tail, True) if tail_opp <= LEVEL_RESET_LEVEL * head_opp else (baseline, False)
    return baseline, False


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _fmt(x: Optional[float], digits: int = 1) -> str:
    if x is None:
        return "0"
    s = f"{x:.{digits}f}"
    return s[:-2] if s.endswith(".0") else s


def _usage_word(pos: str) -> str:
    return {"RB": "carries and targets", "WR": "targets", "TE": "targets",
            "QB": "pass attempts"}[pos]


def _score_player(pool, entry, pid, baseline, recent, ctx) -> Dict[str, Any]:
    pos = entry["pos"]
    baseline, _level_reset = _reset_baseline(baseline)
    base_share = _share_avg(baseline)
    recent_share = _share_avg(recent)
    base_opp = _series_avg(baseline, "opp")
    recent_opp = _series_avg(recent, "opp")
    base_snap = _series_avg(baseline, "snap_pct")
    recent_snap = _series_avg(recent, "snap_pct")
    base_ppg = _series_avg(baseline, "ppr_pts")
    recent_ppg = _series_avg(recent, "ppr_pts")

    share_ratio = (recent_share / base_share) if base_share and recent_share is not None and base_share > 0 else None
    vol_ratio = (recent_opp / base_opp) if base_opp and recent_opp is not None and base_opp > 0 else None
    usage_ratio = min([r for r in (share_ratio, vol_ratio) if r is not None], default=None)
    snap_ratio = (recent_snap / base_snap) if base_snap and recent_snap is not None and base_snap > 0 else None
    ppg_ratio = (recent_ppg / base_ppg) if base_ppg and recent_ppg is not None and base_ppg > 0 else None

    # Efficiency vs expectation: yards per opportunity, recent vs base.
    # The stored weekly metrics carry no QB passing yards, so a QB's
    # efficiency leg is skipped rather than computed from rush yards
    # alone (the backtest loader supplies pass yards and it computes).
    def _ypo(rows):
        if pos == "QB" and not any(r.get("pass_yards") for r in rows):
            return None
        o = sum(_f(r.get("opp")) for r in rows)
        y = sum(_yards(r, pos) for r in rows)
        return (y / o) if o > 0 else None
    base_ypo, recent_ypo = _ypo(baseline), _ypo(recent)
    eff_ratio = (recent_ypo / base_ypo) if base_ypo and recent_ypo is not None and base_ypo > 0 else None

    flags = _structural_flags(pool, entry, pid, baseline, recent)
    structural = bool(flags.get("room_flip") or flags.get("snap_cliff")
                      or flags.get("qb_benched"))

    # 1) Volume first.
    usage_pts = 0.0
    if usage_ratio is not None:
        d = 1.0 - usage_ratio
        if d >= 0.40:
            usage_pts = 4.0
        elif d >= 0.25:
            usage_pts = 3.0
        elif d >= 0.15:
            usage_pts = 2.0
        elif d >= 0.05:
            usage_pts = 1.0
        if snap_ratio is not None and snap_ratio < 0.85 and usage_pts > 0:
            usage_pts = min(4.0, usage_pts + 0.5)

    # 2) Production, discounted when the volume is intact (finishing
    # variance is weather, not a role report).
    prod_pts = 0.0
    if ppg_ratio is not None:
        if ppg_ratio < 0.45:
            prod_pts = 2.0
        elif ppg_ratio < 0.60:
            prod_pts = 1.5
        elif ppg_ratio < 0.75:
            prod_pts = 1.0
        elif ppg_ratio < 0.90:
            prod_pts = 0.5
        if usage_ratio is not None and usage_ratio >= 0.92:
            prod_pts = min(prod_pts, 1.0)

    # 3) Efficiency.
    eff_pts = 0.0
    if eff_ratio is not None:
        if eff_ratio < 0.65:
            eff_pts = 1.0
        elif eff_ratio < 0.80:
            eff_pts = 0.5

    # 4) Structure.
    struct_pts = 2.0 if structural else 0.0
    if flags.get("qb_change") and (usage_pts > 0 or prod_pts > 0):
        struct_pts += 1.0

    # 5) Offense around him.
    base_team = _series_avg(baseline, "team_points")
    recent_team = _series_avg(recent, "team_points")
    team_ratio = (recent_team / base_team) if base_team and recent_team is not None and base_team > 0 else None
    offense_pts = 0.0
    if team_ratio is not None:
        if team_ratio < 0.70:
            offense_pts = 1.0
        elif team_ratio < 0.85:
            offense_pts = 0.5

    # 6) Matchup audit of the recent window: tough spots discount the
    # decline, soft spots amplify it. Context only, applied before caps.
    matchup_adj = 0.0
    matchup_note = None
    allowance, cuts = ctx["allowance"], ctx["cuts"]
    if pos in allowance and pos in cuts:
        tough_cut, soft_cut = cuts[pos]
        opps = []
        sched = ctx["schedule"]
        for row in recent:
            opp = (sched.get(int(row.get("week") or 0)) or {}).get(str(row.get("team") or ""))
            if opp and opp in allowance[pos]:
                opps.append(allowance[pos][opp])
        if opps:
            avg_allowed = sum(opps) / len(opps)
            if avg_allowed <= tough_cut and (usage_pts > 0 or prod_pts > 0):
                matchup_adj = -1.0
                matchup_note = ("the last three spots were among the toughest "
                                "at his position, which buys back some of this")
            elif avg_allowed >= soft_cut and (usage_pts > 0 or prod_pts > 0):
                matchup_adj = 0.5
                matchup_note = ("the last three spots were soft, "
                                f"{_fmt(avg_allowed)} a game allowed to his position")

    # 7) Trajectory inside the recent window. The meter moves when the
    # job moves, in either direction: usage that has already snapped
    # back is a recovery, not a slide, and usage that has sat flat at
    # a new lower level for three weeks has finished sliding (the
    # deterioration is a settled level, not a trajectory).
    traj_adj = 0.0
    traj_note = None
    shares = [r.get("opp_share") for r in recent]
    if all(s is not None for s in shares) and base_share:
        s1, s2, s3 = shares
        if s3 >= s2 and s3 >= 0.85 * base_share:
            traj_adj = -2.0
            traj_note = "usage has already snapped back over the last two weeks"
        elif (s3 >= s2 and base_ppg and recent
                and _f(recent[-1].get("ppr_pts")) >= 0.75 * base_ppg):
            traj_adj = -1.0
            traj_note = "the latest week snapped back in both usage and points; one week is a hint, not a trend"
        elif max(shares) - min(shares) <= 8.0 and usage_ratio is not None and usage_ratio <= 0.75:
            traj_adj = -1.0
            traj_note = "usage has sat flat at the new level for three weeks; the slide has stopped"

    raw = (usage_pts + prod_pts + eff_pts + struct_pts + offense_pts
           + matchup_adj + traj_adj)
    score = int(round(max(0.0, raw)))

    # Caps, in doctrine order.
    caps_applied: List[str] = []
    rows = entry["rows"]
    # One-week cap: only the latest game fell off.
    one_week_only = False
    if len(rows) >= 3 and base_share:
        prior = rows[-3:-1]
        prior_share = _share_avg(prior)
        last_share = rows[-1].get("opp_share")
        if (prior_share is not None and last_share is not None
                and prior_share >= 0.90 * base_share
                and last_share < 0.75 * base_share):
            one_week_only = True
    if one_week_only and not structural and score > ONE_WEEK_CAP:
        score = ONE_WEEK_CAP
        caps_applied.append("one_week")
    # Persistence gate for the Panic band.
    sustained = False
    if base_share:
        sustained = all(
            (r.get("opp_share") is not None and r["opp_share"] <= 0.90 * base_share)
            for r in recent)
    if score >= 7 and not (sustained or structural):
        score = PERSISTENCE_CAP
        caps_applied.append("persistence")
    # Top-five protection.
    if ctx["baseline_ppg_rank"].get(pid, 99) <= 5 and not structural and score > TOP5_CAP:
        score = TOP5_CAP
        caps_applied.append("top5")
    # Full Panic needs everything gone at once.
    if score >= 9:
        if not (structural and usage_ratio is not None and usage_ratio <= 0.55
                and ppg_ratio is not None and ppg_ratio <= 0.60
                and team_ratio is not None and team_ratio <= 0.90):
            score = FULL_PANIC_CAP
            caps_applied.append("full_panic_gate")

    # Monitor promotion: a Monitor score with Panic-shaped evidence
    # (usage AND production both down hard) grades like a Worry call:
    # in the 2026 backtest the boarded Monitors hit 11 of 14 at a
    # -26% mean decline, a Worry record wearing a Monitor label. The
    # shape promotes the row to the Worry floor so the band says what
    # the evidence says. A one-week-capped row never promotes: its
    # window ratios are one game's artifact, not a shape.
    if (score == 4 and "one_week" not in caps_applied
            and usage_ratio is not None and usage_ratio <= PROMOTE_USAGE_MAX
            and ppg_ratio is not None and ppg_ratio <= PROMOTE_PPG_MAX):
        score = 5
        caps_applied.append("monitor_promotion")

    evidence = _evidence(entry, baseline, recent, {
        "base_share": base_share, "recent_share": recent_share,
        "base_opp": base_opp, "recent_opp": recent_opp,
        "base_snap": base_snap, "recent_snap": recent_snap,
        "base_ppg": base_ppg, "recent_ppg": recent_ppg,
        "usage_ratio": usage_ratio, "ppg_ratio": ppg_ratio,
        "flags": flags, "matchup_note": matchup_note,
        "team_ratio": team_ratio, "traj_note": traj_note,
    })
    band, css = band_for(score)
    return {
        "player_id": pid,
        "name": str(entry["meta"].get("name") or pid),
        "team": entry["team"], "position": pos,
        "score": score, "band": band, "band_class": css,
        "evidence": evidence,
        "fields": {
            "baseline_ppg": base_ppg, "recent_ppg": recent_ppg,
            "baseline_opp_share": base_share, "recent_opp_share": recent_share,
            "baseline_opp_pg": base_opp, "recent_opp_pg": recent_opp,
            "baseline_snap_pct": base_snap, "recent_snap_pct": recent_snap,
            "usage_ratio": usage_ratio, "ppg_ratio": ppg_ratio,
            "eff_ratio": eff_ratio, "team_ratio": team_ratio,
            "structural": flags, "caps": caps_applied,
            "level_reset": _level_reset,
            "components": {
                "usage": usage_pts, "production": prod_pts,
                "efficiency": eff_pts, "structure": struct_pts,
                "offense": offense_pts, "matchup": matchup_adj,
                "trajectory": traj_adj,
            },
        },
    }


def _evidence(entry, baseline, recent, f) -> List[str]:
    pos = entry["pos"]
    lines: List[str] = []
    name_team = entry["team"]
    if pos == "QB":
        if f["base_opp"] and f["recent_opp"] is not None:
            lines.append(
                f"Pass attempts {_fmt(f['base_opp'])} a game through Week "
                f"{int(baseline[-1].get('week') or 0)}, {_fmt(f['recent_opp'])} "
                f"a game over the last three.")
    else:
        stat = "targets" if pos in ("WR", "TE") else "opportunities"
        base_pg = _series_avg(baseline, "targets" if pos in ("WR", "TE") else "opp")
        recent_pg = _series_avg(recent, "targets" if pos in ("WR", "TE") else "opp")
        if base_pg and recent_pg is not None:
            lines.append(
                f"{stat.capitalize()} {_fmt(base_pg)} a game through Week "
                f"{int(baseline[-1].get('week') or 0)}, {_fmt(recent_pg)} a game "
                f"over the last three.")
        if f["base_share"] and f["recent_share"] is not None and pos != "QB":
            lines.append(
                f"Share of the {name_team} workload: {_fmt(f['base_share'])}% "
                f"down to {_fmt(f['recent_share'])}%.")
    if f["base_snap"] and f["recent_snap"] is not None:
        lines.append(
            f"Snap share {_fmt(f['base_snap'], 0)}% down to "
            f"{_fmt(f['recent_snap'], 0)}%.")
    flags = f["flags"]
    if flags.get("room_flip"):
        lines.append(
            f"{flags['room_flip']} has out-earned him in each of the last "
            f"two games. The flip has held.")
    if flags.get("qb_change"):
        lines.append(
            "His team's quarterback changed over the last three weeks, and "
            "the work downstream of it shrank with him.")
    if flags.get("qb_benched"):
        lines.append(
            "Another quarterback on his team has taken the pass attempts "
            "in each of the last two games.")
    if f["base_ppg"] and f["recent_ppg"] is not None:
        lines.append(
            f"{_fmt(f['base_ppg'])} points a game through Week "
            f"{int(baseline[-1].get('week') or 0)}, {_fmt(f['recent_ppg'])} "
            f"over the last three.")
    if f["matchup_note"]:
        lines.append(f["matchup_note"].capitalize() + ".")
    if f.get("traj_note"):
        lines.append(f["traj_note"].capitalize() + ".")
    return lines


# ---------------------------------------------------------------------------
# Board assembly
# ---------------------------------------------------------------------------

def compute_panic_board(
    series_by_player: Dict[str, List[Dict[str, Any]]],
    meta_by_player: Dict[str, Dict[str, Any]],
    season: int,
    week: int,
    availability: Optional[Dict[str, str]] = None,
    schedule: Optional[Dict[int, Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """The board for ``season``/``week`` plus the full gate audit.

    ``availability`` maps player_id -> current status string (the live
    injury wire); ``schedule`` maps week -> {team: opponent}.
    Returns {season, week, rows, excluded} where rows are boarded
    players (score desc) and excluded carries notable players a gate
    removed, with the reason.
    """
    availability = availability or {}
    schedule = schedule or {}
    pool = prepare_pool(series_by_player, meta_by_player, week)

    for pid, entry in pool.items():
        entry["_pid"] = pid
    splits: Dict[str, Tuple[Any, Any]] = {}
    for pid, entry in pool.items():
        splits[pid] = _window_split(entry["rows"])

    baseline_rank = _pos_ranks(pool, lambda e: (
        _series_avg(splits[e["_pid"]][0], "ppr_pts")
        if splits.get(e["_pid"], (None, None))[0] else None))
    recent_rank = _pos_ranks(pool, lambda e: (
        _series_avg(splits[e["_pid"]][1], "ppr_pts")
        if splits.get(e["_pid"], (None, None))[1] else None))

    allowance, cuts = _defense_allowance(pool, week, schedule)
    ctx = {
        "baseline_ppg_rank": baseline_rank,
        "recent_ppg_rank": recent_rank,
        "allowance": allowance, "cuts": cuts, "schedule": schedule,
    }

    scored: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    for pid, entry in pool.items():
        baseline, recent = splits[pid]
        meta = entry["meta"]
        name = str(meta.get("name") or pid)

        def _exclude(reason: str, detail: str = ""):
            if baseline_rank.get(pid, 99) <= 24:
                excluded.append({
                    "player_id": pid, "name": name, "team": entry["team"],
                    "position": entry["pos"], "reason": reason,
                    "detail": detail,
                })

        if baseline is None:
            continue
        # Gate 1: availability. An injured player has no decision to
        # panic about.
        status = str(availability.get(pid) or "").strip().upper()
        if status in ABSENCE_STATUSES:
            _exclude("injured", f"status {status.title()}")
            continue
        team_weeks = entry["team_weeks"]
        latest_team_week = None
        if team_weeks:
            latest_team_week = max(w for w in team_weeks if w <= week)
            played_weeks = {int(r.get("week") or 0) for r in entry["rows"]}
            if latest_team_week not in played_weeks:
                _exclude("injured", "inactive in his team's latest game")
                continue
        # A token appearance (a snap or two) in his team's latest
        # game, right after a missed team game, is a failed injury
        # return, not a played game: the injury gate owns him. (The
        # 2026 shape: a back who missed a week, took one snap the
        # next, and sat two more boarded as a Panic 8 role collapse
        # while he was simply hurt.)
        if team_weeks and entry["rows"]:
            _last = entry["rows"][-1]
            _last_wk = int(_last.get("week") or 0)
            _snap = _last.get("snap_pct")
            if (_last_wk == latest_team_week and _snap is not None
                    and _f(_snap) < 5.0 and _f(_last.get("opp")) <= 1.0):
                _played = {int(r.get("week") or 0) for r in entry["rows"]}
                if any(w in team_weeks and w not in _played
                       for w in range(_last_wk - 3, _last_wk)):
                    _exclude("injured", "token appearance after an absence")
                    continue
        # Gate 2: weekly starter on reputation.
        brank = baseline_rank.get(pid)
        if brank is None or brank > STARTER_RANK[entry["pos"]]:
            continue
        if entry["pos"] == "QB":
            # Only the team's actual starter: he must lead his team in
            # baseline pass attempts.
            team_qbs = [e for e in pool.values()
                        if e["pos"] == "QB" and e["team"] == entry["team"]]
            leader, leader_att = None, -1.0
            for e in team_qbs:
                b, _r = splits[e["_pid"]] if "_pid" in e else (None, None)
                att = _series_avg(b, "pass_att") if b else None
                if att is not None and att > leader_att:
                    leader, leader_att = e, att
            if leader is not entry:
                continue
        # Gate 3: a fill-in whose starter returned is the depth chart
        # restoring, not a panic case.
        returned = _fill_in_returned(pool, entry, pid, baseline, recent)
        if returned:
            _exclude("fill_in_returned", f"{returned} is back")
            continue
        # Gate 4: a collapse already complete and known is not panic.
        if _collapse_complete(pool, entry, pid, recent_rank.get(pid)):
            _exclude("collapse_complete", "backup-level usage for four-plus weeks")
            continue
        scored.append(_score_player(pool, entry, pid, baseline, recent, ctx))

    board = [s for s in scored if s["score"] >= 4]
    board.sort(key=lambda s: (-s["score"],
                              ctx["baseline_ppg_rank"].get(s["player_id"], 99)))
    board = board[:12]

    # Relax anchor: the most notable eligible player whose latest game
    # was a dud on an intact role. He is the week's "do not sell over
    # weather" line, and he closes the board. The weather has to be
    # real, though: the 2026 backtest graded the original anchor a
    # coin flip (4 of 8) because an unexplained elite slide (usage,
    # efficiency, matchups, and his offense all fine) is not weather,
    # it is the start of the thing the meter exists to catch. The
    # anchor now requires the slide to be circumstance-explained
    # (tough matchups in the window, or his whole offense slumping)
    # with efficiency intact; a week with no such player gets no
    # anchor rather than a forced one.
    boarded = {s["player_id"] for s in board}
    anchor = None
    for s in sorted(scored, key=lambda s: ctx["baseline_ppg_rank"].get(s["player_id"], 99)):
        if s["player_id"] in boarded or s["score"] > 2:
            continue
        if ctx["baseline_ppg_rank"].get(s["player_id"], 99) > 12:
            break
        f = s["fields"]
        if (f.get("usage_ratio") is not None and f["usage_ratio"] >= 0.90
                and f.get("ppg_ratio") is not None and f["ppg_ratio"] < 0.75
                and f.get("eff_ratio") is not None
                and f["eff_ratio"] >= RELAX_EFF_MIN
                and ((f["components"].get("matchup") or 0.0) < 0
                     or (f.get("team_ratio") is not None
                         and f["team_ratio"] <= RELAX_TEAM_MAX))):
            anchor = s
            break
    if anchor is not None:
        board.append(anchor)

    return {"season": int(season), "week": int(week),
            "rows": board, "excluded": excluded}


# ---------------------------------------------------------------------------
# Grading: next-3-week PPG vs his baseline and vs a same-tier baseline
# ---------------------------------------------------------------------------

def grade_board_rows(board: Dict[str, Any],
                     series_by_player: Dict[str, List[Dict[str, Any]]],
                     meta_by_player: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Grade one frozen board once its next three weeks exist.

    A hit for a Worry-or-higher row (score >= 5): his next-3 PPG fell
    at least 20% from his baseline AND at least 10 points of decline
    more than the median same-tier non-boarded player. Monitor (4)
    hits on a 15% fall. The Relax anchor hits when he did NOT fall
    15%. A boarded player who plays zero of the next three weeks is
    graded 'gone' (a hit for score >= 5: the role finished going).
    """
    season, week = int(board["season"]), int(board["week"])
    pool = prepare_pool(series_by_player, meta_by_player, 99)

    def _next3(pid: str) -> Tuple[Optional[float], int]:
        rows = [r for r in (pool.get(pid) or {}).get("rows", [])
                if week < int(r.get("week") or 0) <= week + 3]
        if not rows:
            return None, 0
        return _series_avg(rows, "ppr_pts"), len(rows)

    def _baseline_ppg(pid: str) -> Optional[float]:
        entry = pool.get(pid)
        if not entry:
            return None
        base, _r = _window_split(
            [r for r in entry["rows"] if int(r.get("week") or 0) <= week])
        return _series_avg(base, "ppr_pts") if base else None

    boarded_ids = {r["player_id"] for r in board["rows"]}
    # Same-tier baseline: non-boarded players at the position whose
    # baseline PPG sits within 25% of the boarded player's.
    declines: Dict[str, float] = {}
    for pid in pool:
        if pid in boarded_ids:
            continue
        base = _baseline_ppg(pid)
        nxt, n = _next3(pid)
        if base and nxt is not None and base > 0:
            declines[pid] = nxt / base - 1.0

    out: List[Dict[str, Any]] = []
    for row in board["rows"]:
        pid = row["player_id"]
        base = (row.get("fields") or {}).get("baseline_ppg") or _baseline_ppg(pid)
        nxt, n_games = _next3(pid)
        entry = pool.get(pid) or {}
        pos = row["position"]
        tier = [d for p, d in declines.items()
                if (pool.get(p) or {}).get("pos") == pos
                and _baseline_ppg(p) and base
                and 0.75 * base <= _baseline_ppg(p) <= 1.25 * base]
        tier_median = statistics.median(tier) if len(tier) >= 5 else (
            statistics.median([d for p, d in declines.items()
                               if (pool.get(p) or {}).get("pos") == pos])
            if declines else None)
        grade: Dict[str, Any] = {
            "player_id": pid, "next3_ppg": nxt, "next3_games": n_games,
            "baseline_ppg": base, "tier_median_decline": tier_median,
        }
        if nxt is None:
            grade["decline_pct"] = None
            grade["outcome"] = "gone" if row["score"] >= 5 else "ungraded"
        elif base:
            decline = nxt / base - 1.0
            grade["decline_pct"] = decline
            if row["score"] >= 5:
                if decline <= -0.20 and (tier_median is None
                                         or decline <= tier_median - 0.10):
                    grade["outcome"] = "hit"
                elif decline <= -0.10:
                    grade["outcome"] = "partial"
                else:
                    grade["outcome"] = "miss"
            elif row["score"] == 4:
                grade["outcome"] = "hit" if decline <= -0.15 else (
                    "partial" if decline <= -0.05 else "miss")
            else:  # Relax anchor
                grade["outcome"] = "hit" if decline > -0.15 else "miss"
        else:
            grade["outcome"] = "ungraded"
        out.append(grade)
    return out


# ---------------------------------------------------------------------------
# Production loaders (player_weekly_metrics) and guide rendering
# ---------------------------------------------------------------------------

def load_series_from_metrics(season: int, through_week: int):
    """(series_by_player, meta_by_player, availability) from the
    site's stored weekly metrics. Rows are enriched with the team the
    player was on that week; availability comes from the Sleeper
    players feed's current status fields."""
    from data_building.weekly_metrics import get_weekly_series_by_player
    from data_building.external_data.player_team_history import team_for_week
    from utils.utils import load_players_index

    raw = get_weekly_series_by_player(int(season), int(through_week))
    index = load_players_index() or {}
    series: Dict[str, List[Dict[str, Any]]] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    for pid, rows in raw.items():
        m = index.get(str(pid)) or {}
        pos = str((rows[0].get("position") if rows else None)
                  or m.get("pos") or "").upper()
        if pos not in POSITIONS:
            continue
        meta[str(pid)] = {
            "name": m.get("name") or str(pid), "pos": pos,
            "team": m.get("team") or "",
        }
        out_rows = []
        for row in rows:
            r = dict(row)
            r["team"] = (team_for_week(str(pid), int(season),
                                        int(r.get("week") or 0))
                         or m.get("team") or "")
            # player_weekly_metrics carries no pass/rush yard split for
            # QBs beyond pass_att; yards fields present are used as-is.
            out_rows.append(r)
        series[str(pid)] = out_rows

    availability: Dict[str, str] = {}
    try:
        from dashboard_services.api import get_nfl_players
        feed = get_nfl_players() or {}
        for pid in series:
            rec = feed.get(str(pid)) or {}
            status = (rec.get("injury_status") or rec.get("status") or "")
            if status:
                availability[str(pid)] = str(status)
    except Exception:
        logger.debug("panic_meter: availability feed failed", exc_info=True)
    return series, meta, availability


def load_schedule(season: int, through_week: int) -> Dict[int, Dict[str, str]]:
    from data_building.weekly_metrics import week_opponent_map
    out: Dict[int, Dict[str, str]] = {}
    for wk in range(1, int(through_week) + 2):
        m = week_opponent_map(int(season), wk)
        if m:
            out[wk] = m
    return out


def generate_board(season: int, week: int) -> Optional[Dict[str, Any]]:
    """The frozen board for a week, generating and snapshotting it on
    first ask. None when the week's data is not in the store yet."""
    from dashboard_services import claims_history
    existing = claims_history.load_panic_board(int(season), int(week))
    if existing is not None:
        return existing
    try:
        series, meta, availability = load_series_from_metrics(season, week)
    except Exception:
        logger.debug("panic_meter: series load failed", exc_info=True)
        return None
    if not series:
        return None
    board = compute_panic_board(series, meta, int(season), int(week),
                                availability=availability,
                                schedule=load_schedule(season, week))
    if board["rows"]:
        claims_history.record_panic_board(board)
    return board


def grade_completed_boards(season: int) -> Dict[int, List[Dict[str, Any]]]:
    """Grade every frozen board whose next three weeks are now in the
    store, and persist the grades. Returns {week: grades}."""
    from dashboard_services import claims_history
    from data_building.weekly_metrics import latest_weekly_metrics_week
    latest = latest_weekly_metrics_week(int(season))
    if not latest:
        return {}
    out: Dict[int, List[Dict[str, Any]]] = {}
    series = meta = None
    for week in range(4, int(latest) - 2):
        board = claims_history.load_panic_board(int(season), week)
        if board is None or not board["rows"]:
            continue
        if series is None:
            series, meta, _av = load_series_from_metrics(season, latest)
        grades = grade_board_rows(board, series, meta)
        if grades:
            claims_history.record_panic_grades(int(season), week, grades)
            out[week] = grades
    return out


def _row_html(row: Dict[str, Any]) -> str:
    from html import escape as _e
    score = int(row.get("score") or 0)
    segs = "".join(
        '<span class="pm-seg on"></span>' if i < score else '<span class="pm-seg"></span>'
        for i in range(10))
    headline = (row.get("evidence") or [""])[0]
    return f"""
              <div class="pm-row {row.get('band_class') or ''}">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">{_e(str(row.get('name') or ''))}</span> <span class="pm-pos">{_e(str(row.get('position') or ''))}, {_e(str(row.get('team') or ''))}</span></div>
                  <div class="pm-score"><div class="pm-num">{score}</div><div class="pm-band">{_e(str(row.get('band') or ''))}</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true">{segs}</div>
                <p class="pm-line">{_e(str(headline))}</p>
              </div>"""


def render_board_body(board: Dict[str, Any]) -> str:
    """The article body for one generated board, in the same shared
    pm-row markup as the hand-authored Week 9 edition."""
    week = int(board.get("week") or 0)
    rows_html = "".join(_row_html(r) for r in board.get("rows") or [])
    kept_off = ""
    excluded = board.get("excluded") or []
    if excluded:
        reasons = {
            "injured": "the injury rule: a player who is out does not get a panic framing",
            "fill_in_returned": "his starter returned, so the drop is the depth chart restoring",
            "collapse_complete": "the collapse is already complete and universally known, which is a settled fact, not a panic decision",
        }
        items = "".join(
            f"<li><strong>{r.get('name')}</strong>: {reasons.get(r.get('reason') or '', '')}.</li>"
            for r in excluded[:3])
        kept_off = f"""
            <h2 class="static-section-title">Kept off on purpose</h2>
            <p>
              The gates removed a few names a box-score scan would have
              boarded. The reasons are part of the method.
            </p>
            <ul>{items}</ul>"""
    detail_sections = ""
    for r in (board.get("rows") or [])[:5]:
        from html import escape as _e
        lines = "".join(f"<li>{_e(str(x))}</li>" for x in (r.get("evidence") or []))
        if lines:
            detail_sections += f"""
            <h2 class="static-section-title">{_e(str(r.get('name') or ''))}, {int(r.get('score') or 0)}: the evidence</h2>
            <ul>{lines}</ul>"""
    return f"""
            <p>
              This is the Week {week} edition of the Panic Meter, generated
              by the engine behind our
              <a href="/guides/panic-meter-when-to-worry">Panic Meter guide</a>:
              a score needs a trend of three or more weeks or a structural
              change, circumstances are audited before the player, injured
              players and fill-ins whose starter returned are never
              boarded, and the evidence under every score cites the trend,
              not just the latest game.
            </p>
            <h2 class="static-section-title">The Week {week} board</h2>
            <div class="guide-board">{rows_html}
            </div>{kept_off}{detail_sections}
            <p>
              A Panic Meter score is triage, not a start or sit instruction:
              it tells you how hard to look. The board freezes as generated
              and grades itself on the next three weeks of production, so
              the track record is part of the claim.
            </p>
        """


def guide_for_week(season: int, week: int) -> Optional[Dict[str, Any]]:
    """A GUIDES-shaped dict for a generated board, or None."""
    board = generate_board(int(season), int(week))
    if board is None or not board.get("rows"):
        return None
    top = ", ".join(str(r.get("name") or "") for r in board["rows"][:2])
    from datetime import date
    today = date.today().isoformat()
    return {
        "title": f"Panic Meter: Week {int(week)}",
        "summary": (f"The Week {int(week)} board, generated from usage "
                    f"data: {top} headline a board built on three-week "
                    f"trends, role changes, and matchup context, with "
                    f"injured players and returned fill-ins gated out."),
        "published": today,
        "updated": today,
        "category": "Weekly Decisions",
        "body": render_board_body(board),
    }


def current_board_week(season: int) -> Optional[int]:
    """The latest week a board can be generated for: the store's
    latest week, once at least six weeks of games exist."""
    try:
        from data_building.weekly_metrics import latest_weekly_metrics_week
        latest = latest_weekly_metrics_week(int(season))
        if latest and int(latest) >= 6:
            return int(latest)
    except Exception:
        logger.debug("panic_meter: latest week lookup failed", exc_info=True)
    return None
