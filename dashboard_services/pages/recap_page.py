"""Weekly recap HTML builder.

Moved from app.py so the Flask monolith can keep shrinking. Helpers that still
live in app.py are lazy-imported inside the builder (request time).
"""
from __future__ import annotations

import logging
import math
import re
from typing import Optional

from dashboard_services.power_score import power_index

logger = logging.getLogger(__name__)



def _power_teams_from_team_stats(team_stats, owner_to_rid: dict) -> list[dict]:
    """Power rankings exactly as the standings week view renders them.

    ``team_stats`` is the week-capped frame ``build_standings_as_of_week``
    produced (the same frame ``_standings_panels`` ranks by when no blended
    list is passed): order is the performance PowerScore, PF breaking ties.
    Returns blended-shaped dicts (``roster_id`` / ``team_name`` /
    ``power_score``) sorted best-first, so the recap card, its movement
    arrows, and the AI team context all read the standings numbers.
    """
    if team_stats is None:
        return []
    if hasattr(team_stats, "to_dict"):
        try:
            records = team_stats.to_dict("records")
        except Exception:
            return []
    else:
        records = list(team_stats)

    def _num(row, key):
        try:
            value = float(row.get(key))
        except (TypeError, ValueError):
            return 0.0
        return 0.0 if math.isnan(value) else value  # NaN reads as no score

    teams = []
    for row in records:
        if not isinstance(row, dict):
            continue
        owner = str(row.get("owner") or "")
        rid = str((owner_to_rid or {}).get(owner) or "")
        if not rid or "PowerScore" not in row:
            continue
        teams.append({
            "roster_id": rid,
            "team_name": owner,
            "power_score": _num(row, "PowerScore"),
            "pf": _num(row, "PF"),
        })
    teams.sort(key=lambda t: (-t["power_score"], -t["pf"]))
    return teams


def _matchup_badges(matchups: list[dict]) -> dict[int, list[str]]:
    """Only the non-duplicative scoreboard distinction belongs on a row."""
    if not matchups:
        return {}
    highest = max(range(len(matchups)), key=lambda i: matchups[i]["w_pts"] + matchups[i]["l_pts"])
    return {highest: ["Highest-Scoring Matchup"]}


def _gotw_matchup_index(matchups: list[dict], selection: dict | None) -> int | None:
    """Index of the matchup whose two roster ids equal the cached GOTW pick.

    The GOTW selection is the pre-week AI pick; on the recap scoreboard it marks
    "the game that was GOTW". Returns None when there is no usable selection.
    """
    ids = {str(r) for r in ((selection or {}).get("roster_ids") or [])}
    if len(ids) != 2:
        return None
    for i, m in enumerate(matchups or []):
        if {str(m.get("w_rid")), str(m.get("l_rid"))} == ids:
            return i
    return None


def _usernames_by_roster_id(users: list[dict], rosters: list[dict]) -> dict[str, str]:
    """Map roster_id -> Sleeper username for the recap's @manager line.

    df_weekly's "owner" column holds the team name (roster_map), not the
    username, so resolve per roster: first by the roster's owner_id against
    users[].user_id, then by matching users[].roster_id. Sleeper's league
    /users endpoint omits "username" (only "display_name" is set), so fall
    back to display_name. Rosters with no resolvable username are left out
    so callers can fall back to the team name.
    """
    # Roster-first, unique-owner-only resolution (shared helper): a
    # provider can stamp one owner guid on every roster (Yahoo), so an
    # owner_id match is trusted only when that id is unique in the league.
    from dashboard_services.roster_resolve import manager_by_roster_id
    return manager_by_roster_id(users or [], rosters or [])


def _top_performers_by_roster(matchups: list[dict]) -> dict[str, list[dict]]:
    """Return each roster's highest-scoring actual weekly starter(s).

    The normalized Matchups data supplies provider-authoritative, league-scored
    totals. Missing values are not coerced to zero, while real zero and negative
    totals remain eligible. The historical marker blocks current-roster fallback
    data from rewriting an old lineup.
    """
    out: dict[str, list[dict]] = {}
    for matchup in matchups or []:
        for team in (matchup.get("left") or {}, matchup.get("right") or {}):
            rid = str(team.get("roster_id") or "")
            if not rid or team.get("lineup_is_historical") is not True:
                continue
            scored = []
            for player in team.get("starters") or []:
                if not player:
                    continue  # empty slot placeholder
                pts = player.get("pts")
                if isinstance(pts, (int, float)) and not isinstance(pts, bool):
                    scored.append({
                        "pid": str(player.get("pid") or ""),
                        "name": str(player.get("name") or "Unknown player"),
                        "pts": float(pts),
                    })
            if not scored:
                continue
            high = max(player["pts"] for player in scored)
            out[rid] = sorted(
                (player for player in scored if player["pts"] == high),
                key=lambda player: (player["name"].casefold(), player["pid"]),
            )
    return out


_POSITION_ORDER = ["QB", "RB", "WR", "TE", "K", "DEF"]


def _top_scorers_by_position(matchups: list[dict], limit: int = 3) -> list:
    """League-wide top scorers at each position among actual weekly starters.

    Same authority rules as _top_performers_by_roster: only historical
    lineups speak, provider points are used as-is, and missing points never
    coerce to zero (bench points never count, they did not score for anyone).
    Returns [(position, [player, ...]), ...] in display order; each player
    carries pid/name/pos/nfl/pts/rid.
    """
    by_pos: dict[str, list[dict]] = {}
    for matchup in matchups or []:
        for team in (matchup.get("left") or {}, matchup.get("right") or {}):
            rid = str(team.get("roster_id") or "")
            if not rid or team.get("lineup_is_historical") is not True:
                continue
            for player in team.get("starters") or []:
                if not player:
                    continue  # empty slot placeholder
                pts = player.get("pts")
                pos = str(player.get("pos") or "").strip().upper()
                if not pos or not isinstance(pts, (int, float)) or isinstance(pts, bool):
                    continue
                by_pos.setdefault(pos, []).append({
                    "pid": str(player.get("pid") or ""),
                    "name": str(player.get("name") or "Unknown player"),
                    "pos": pos,
                    "nfl": str(player.get("nfl") or ""),
                    "pts": float(pts),
                    "rid": rid,
                })
    ordered = [p for p in _POSITION_ORDER if p in by_pos]
    ordered += sorted(p for p in by_pos if p not in _POSITION_ORDER)
    out = []
    for pos in ordered:
        ranked = sorted(by_pos[pos],
                        key=lambda p: (-p["pts"], p["name"].casefold(), p["pid"]))
        seen: set[str] = set()
        top = []
        for player in ranked:
            if player["pid"] and player["pid"] in seen:
                continue
            seen.add(player["pid"])
            top.append(player)
            if len(top) >= limit:
                break
        if top:
            out.append((pos, top))
    return out


def _starter_player_ids(matchups: list[dict]) -> set:
    """Player ids that actually started in these (historical) lineups."""
    pids: set[str] = set()
    for matchup in matchups or []:
        for team in (matchup.get("left") or {}, matchup.get("right") or {}):
            if team.get("lineup_is_historical") is not True:
                continue
            for player in team.get("starters") or []:
                if player and player.get("pid"):
                    pids.add(str(player["pid"]))
    return pids


def _starter_points_by_pid(matchups: list[dict]) -> dict:
    """pid -> fantasy points for actual starters in these lineups.

    Same authority rules as _top_scorers_by_position: only historical
    lineups speak and missing points stay missing (never coerced to 0).
    Used as the profile signal when the Injury Report cap forces a choice
    between same-severity injuries: the starter who produced the most in
    the recap week is the bigger loss.
    """
    points: dict[str, float] = {}
    for matchup in matchups or []:
        for team in (matchup.get("left") or {}, matchup.get("right") or {}):
            if team.get("lineup_is_historical") is not True:
                continue
            for player in team.get("starters") or []:
                if not player or not player.get("pid"):
                    continue
                pts = player.get("pts")
                if isinstance(pts, (int, float)) and not isinstance(pts, bool):
                    points[str(player["pid"])] = float(pts)
    return points


_INJURY_SEVERITY = {"IR": 0, "OUT": 0, "PUP": 0, "NFI": 0,
                    "DOUBTFUL": 1, "SUSP": 2, "QUESTIONABLE": 3}
_INJURY_SEVERE = {"IR", "OUT", "PUP", "NFI", "DOUBTFUL", "SUSP"}


def _notable_injuries(injury_df, starter_pids: set, limit: int = 4,
                      starter_pts: dict | None = None) -> list[dict]:
    """Players who got injured THIS week: rostered players on the current
    injury report who started in the recap week.

    injury_df is the CURRENT report (build_injury_report over the live
    players snapshot) with no status history, so "newly injured" is read
    off the one hard fact the recap has: the player was healthy enough to
    start in the recap week, so the designation they carry now postdates
    that game -- they went down during it or in the days since. Players
    who were already out (long-term IR, multi-week absences) didn't start
    and stay off the list. Callers gate this to the latest recap week,
    where the snapshot reads as that week's injury news.

    The section lives in the recap's right rail, whose height is shared
    with Week at a Glance, so the list is capped at the highest-profile
    losses (Kaedon's call, 2026-10-20): severity first (IR/OUT family,
    then Doubtful, then Questionable), and within a severity tier the
    starters who scored the most in the recap week rank first -- a
    Questionable tail or a low-producing Out no longer pushes Lineup
    Review down the page.
    """
    if injury_df is None:
        return []
    try:
        records = injury_df.to_dict("records")
    except Exception:
        return []
    rows: list[dict] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        rid = str(rec.get("RosterID") or "")
        if not rid:
            continue  # free agents are not league news here
        status = str(rec.get("Injury") or rec.get("Status") or "").strip().upper()
        if status in ("", "ACTIVE", "ACT", "NAN"):
            continue
        pid = str(rec.get("PlayerID") or "")
        started = pid in starter_pids
        if not started:
            continue  # already injured before this week -- not new
        if status not in _INJURY_SEVERE and status != "QUESTIONABLE":
            continue

        def _clean(v) -> str:
            s = str(v or "").strip()
            return "" if s.lower() == "nan" else s

        rows.append({
            "pid": pid,
            "player": _clean(rec.get("Player")) or "Unknown player",
            "pos": _clean(rec.get("Pos")),
            "nfl": _clean(rec.get("NFL")),
            "team": _clean(rec.get("Team")),
            "rid": rid,
            "status": status,
            "body": _clean(rec.get("Body")),
            "started": started,
        })
    pts_by_pid = starter_pts or {}

    def _profile_pts(row) -> float:
        pts = pts_by_pid.get(row["pid"])
        return pts if isinstance(pts, (int, float)) else -1.0

    rows.sort(key=lambda r: (_INJURY_SEVERITY.get(r["status"], 4),
                             not r["started"], -_profile_pts(r),
                             r["player"].casefold()))
    return rows[:limit]


def _activity_profile_rank(kind: str, data: dict) -> int:
    """How headline-worthy one activity row is, lowest first.

    Trades are the week's real news and always lead. Injury items are
    player news. Waiver adds rank by the best position added: RB/WR adds
    move lineups, TE adds less often, QB adds are format-dependent, and
    K/DEF adds are routine churn that only makes the rail in a quiet
    week. Unknown kinds trail.
    """
    if kind == "trade":
        return 0
    if kind == "injury":
        return 1
    if kind == "waiver":
        positions = {str(p.get("pos") or "").strip().upper()
                     for p in (data.get("adds") or []) if isinstance(p, dict)}
        if positions & {"RB", "WR"}:
            return 2
        if "TE" in positions:
            return 3
        if "QB" in positions:
            return 4
        return 5
    return 6


def _recent_activity(activity_df, week: int, limit: int = 5) -> list[dict]:
    """One week's highest-profile rows from the canonical season activity
    table (build_week_activity: kind/week/ts/data).

    The producer sorts newest first. The section lives in the recap's
    right rail, whose height is shared with Week at a Glance, so instead
    of taking the newest 10 of everything (Kaedon's call, 2026-10-20),
    the week's rows are ranked by profile (trades, injury news, then
    waiver adds by position added) with recency breaking ties inside a
    tier, and capped at the top few.
    """
    if activity_df is None:
        return []
    try:
        records = activity_df.to_dict("records")
    except Exception:
        return []
    ranked: list[tuple[int, int, dict]] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        try:
            row_week = int(rec.get("week"))
        except (TypeError, ValueError):
            continue
        if row_week != int(week):
            continue
        kind = str(rec.get("kind") or "")
        data = rec.get("data") or {}
        ranked.append((_activity_profile_rank(kind, data), idx,
                       {"kind": kind, "ts": rec.get("ts"), "data": data}))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [row for _rank, _idx, row in ranked[:limit]]


_RECAP_INJURIES_CSS = """<style>
  .rc-inj-card { padding:6px 12px; display:grid;
                 grid-template-columns:repeat(2, minmax(0,1fr)); column-gap:20px; }
  .rc-inj-row { padding:10px 0; min-width:0; }
  .rc-inj-row:nth-child(n+3) { border-top:1px solid var(--border); }
  @media (max-width:640px) {
    .rc-inj-card { grid-template-columns:minmax(0,1fr); }
    .rc-inj-row:nth-child(2) { border-top:1px solid var(--border); }
  }
  .rc-inj-top { display:flex; align-items:center; gap:10px; min-width:0; }
  .rc-inj-status { font-size:11px; font-weight:800; letter-spacing:.05em; padding:3px 7px;
                   border-radius:var(--radius-pill); color:var(--rc-inj); flex-shrink:0;
                   background:color-mix(in srgb, var(--rc-inj) 14%, transparent); }
  .rc-inj-main { min-width:0; }
  .rc-inj-name { flex:1; min-width:0; font-size:15px; font-weight:600; white-space:normal; overflow:visible; text-overflow:clip; overflow-wrap:anywhere; }
  .rc-inj-sub { display:flex; align-items:baseline; gap:6px; min-width:0; margin-top:2px;
                font-size:11px; color:var(--muted); white-space:normal; overflow:visible; flex-wrap:wrap; }
  .rc-inj-detail { flex-shrink:0; }
  .rc-inj-team { min-width:0; font-weight:600; white-space:normal; overflow:visible; text-overflow:clip; overflow-wrap:anywhere; }
</style>"""

_RECAP_ACTIVITY_CSS = """<style>
  .rc-act-card { padding:6px 12px; display:grid;
                 grid-template-columns:repeat(2, minmax(0,1fr)); column-gap:20px; }
  .rc-act-item { padding:9px 0; min-width:0; }
  .rc-act-item:nth-child(n+3) { border-top:1px solid var(--border); }
  @media (max-width:640px) {
    .rc-act-card { grid-template-columns:minmax(0,1fr); }
    .rc-act-item:nth-child(2) { border-top:1px solid var(--border); }
  }
  .rc-act-head { display:flex; align-items:center; gap:8px; margin-bottom:5px; }
  .rc-act-kind { font-size:11px; font-weight:800; letter-spacing:.06em; text-transform:uppercase;
                 padding:3px 7px; border-radius:var(--radius-pill); }
  .rc-act-kind--trade { color:var(--accent); background:color-mix(in srgb, var(--accent) 14%, transparent); }
  .rc-act-kind--waiver { color:var(--win); background:color-mix(in srgb, var(--win) 14%, transparent); }
  .rc-act-kind--injury { color:var(--loss); background:color-mix(in srgb, var(--loss) 14%, transparent); }
  .rc-act-ts { font-size:11px; color:var(--muted); font-weight:600; }
  .rc-act-sides { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:6px 16px; }
  .rc-act-team { font-size:13px; font-weight:700; }
  .rc-act-gets { font-size:13px; color:var(--muted); margin-top:2px; }
  .rc-act-line { font-size:13px; }
  .rc-act-team-inline { font-weight:700; }
  .rc-act-asset { color:var(--text); font-weight:600; }
  .rc-act-meta { color:var(--muted); font-weight:500; font-size:11px; margin-left:4px; }
  .rc-act-impact { color:var(--win); font-weight:700; font-size:12px; }
</style>"""


_RECAP_RAIL_CARDS_CSS = """<style>
  .rc-odds-row { display:flex; align-items:center; gap:9px; padding:6px 0;
                 border-bottom:1px solid var(--border); min-width:0; }
  .rc-odds-row:last-child { border-bottom:none; }
  .rc-odds-name { flex:1; min-width:0; font-size:13px; font-weight:650;
                  white-space:normal; overflow-wrap:anywhere; }
  .rc-odds-bar { width:64px; flex-shrink:0; height:5px; border-radius:3px;
                 background:var(--border); overflow:hidden; }
  .rc-odds-bar span { display:block; height:100%; background:var(--accent); }
  .rc-odds-pct { font-size:13px; font-weight:800; font-variant-numeric:tabular-nums;
                 white-space:nowrap; min-width:52px; text-align:right; }
  .rc-odds-out { font-size:11px; font-weight:800; letter-spacing:.05em; text-transform:uppercase;
                 color:var(--text-subtle); white-space:nowrap; }
  .rc-form-row { display:flex; align-items:center; gap:9px; padding:6px 0;
                 border-bottom:1px solid var(--border); min-width:0; }
  .rc-form-row:last-child { border-bottom:none; }
  .rc-form-name { flex:1; min-width:0; font-size:13px; font-weight:650;
                  white-space:normal; overflow-wrap:anywhere; }
  .rc-form-streak { font-size:11px; font-weight:800; padding:2px 7px;
                    border-radius:var(--radius-sm); white-space:nowrap; flex-shrink:0; }
  .rc-form-streak--w { color:var(--win); background:color-mix(in srgb, var(--win) 14%, transparent); }
  .rc-form-streak--l { color:var(--loss); background:color-mix(in srgb, var(--loss) 14%, transparent); }
  .rc-form-streak--t { color:var(--muted); background:color-mix(in srgb, var(--muted) 14%, transparent); }
  .rc-form-avg { font-size:13px; font-weight:800; font-variant-numeric:tabular-nums; white-space:nowrap; }
</style>"""


def _weekly_efficiency_rows(efficiency_data: dict, selected_week: int) -> list[dict]:
    """Return complete weekly efficiency rows in deterministic rank order.

    The inputs come exclusively from ``season_efficiency``, which delegates to
    the shared legal-lineup optimizer. Missing/incomplete weeks are omitted
    instead of being presented as zero-efficiency performances.
    """
    rows = []
    for rid, season_row in (efficiency_data.get("by_rid") or {}).items():
        week_row = next(
            (row for row in (season_row.get("weeks") or [])
             if row.get("week") == selected_week),
            None,
        )
        if not week_row or week_row.get("eff") is None or week_row.get("optimal") is None:
            continue
        actual = float(week_row["actual"])
        optimal = float(week_row["optimal"])
        if optimal <= 0:
            continue
        # Clamp presentation inputs at their mathematical bounds so provider
        # rounding cannot surface -0.0 points left or >100% efficiency.
        points_left = max(0.0, optimal - actual)
        efficiency = min(100.0, max(0.0, actual / optimal * 100.0))
        rows.append({"rid": str(rid), "actual": actual, "optimal": optimal,
                     "eff": efficiency, "missed": points_left})
    return sorted(rows, key=lambda row: (-row["eff"], -row["actual"], row["rid"]))


def _recap_standings_rows(df_weekly, division_by_rid, has_divisions, *, median_match=False) -> list[dict]:
    """Standings snapshot rows for the recap card, grouped by division.

    Within a division: overall wins, then division win% (a 1-0 division
    team outranks a 0-1 team on the same overall record even with fewer
    PF), then PF. Each row carries the raw ``div_record`` tuple alongside
    the formatted ``record`` string. With ``median_match`` the weekly game
    against the league median is folded into wins/losses/ties; the division
    record stays head-to-head only, matching Sleeper.
    """
    from utils.standings_divisions import division_records, division_win_pct, format_record
    frame = df_weekly.copy()
    frame["win"] = frame["points"] > frame["points_against"]
    frame["tie"] = frame["points"] == frame["points_against"]
    _div_recs = division_records(frame, division_by_rid) if has_divisions else {}
    _median_recs = {}
    if median_match:
        from utils.standings import median_game_outcomes
        for _mo in median_game_outcomes(frame):
            try:
                _mrid = str(_mo.get("roster_id"))
            except Exception:
                continue
            _rec = _median_recs.setdefault(_mrid, [0, 0, 0])
            if _mo.get("outcome") == "W":
                _rec[0] += 1
            elif _mo.get("outcome") == "L":
                _rec[1] += 1
            else:
                _rec[2] += 1
    rows = []
    for rid, grp in frame.groupby("roster_id"):
        try:
            _rid_i = int(rid)
        except (TypeError, ValueError):
            _rid_i = None
        _div_rec = None
        if _rid_i is not None and division_by_rid.get(_rid_i):
            _div_rec = _div_recs.get(_rid_i, (0, 0, 0))
        _hw = int(grp["win"].sum())
        _ht = int(grp["tie"].sum())
        _hl = len(grp) - _hw - _ht
        _mw, _ml, _mt = _median_recs.get(str(rid), (0, 0, 0))
        _wins, _losses, _ties = _hw + _mw, _hl + _ml, _ht + _mt
        rows.append({
            "rid": str(rid), "owner": grp["owner"].iloc[0],
            "wins": _wins,
            "ties": _ties,
            "losses": _losses,
            "pf": float(grp["points"].sum()),
            "pa": float(grp["points_against"].sum()),
            "division": division_by_rid.get(int(rid)) if str(rid).isdigit() else None,
            "div_record": _div_rec,
            "record": format_record(_wins, _losses, _ties, _div_rec),
        })
    rows.sort(key=lambda x: (x.get("division") or 9999, -x["wins"],
                             -division_win_pct(x.get("div_record")), -x["pf"]))
    return rows


_PLAYOFF_PICTURE_CSS = """
<style>
  .rc-pp-card { padding:14px 16px; display:flex; flex-direction:column; gap:12px; }
  .rc-pp-counts { display:flex; flex-wrap:wrap; gap:8px; }
  .rc-pp-count { display:inline-flex; align-items:baseline; gap:6px; padding:5px 10px;
                 border:1px solid var(--border); border-radius:8px; font-size:11px;
                 font-weight:700; letter-spacing:.06em; text-transform:uppercase;
                 color:var(--muted); }
  .rc-pp-count b { font-size:16px; font-weight:800; color:var(--text); letter-spacing:0; }
  .rc-pp-group-h { display:flex; align-items:baseline; gap:8px; font-size:11px;
                   font-weight:800; letter-spacing:.07em; text-transform:uppercase;
                   color:var(--muted); }
  .rc-pp-group-h span { font-weight:600; letter-spacing:0; text-transform:none; }
  .rc-pp-row { display:flex; align-items:center; gap:10px; padding:6px 0;
               border-bottom:1px dashed var(--border); }
  .rc-pp-row:last-child { border-bottom:none; }
  .rc-pp-seed { font-size:11px; font-weight:800; color:var(--muted); width:26px; flex-shrink:0; }
  .rc-pp-name { flex:1; min-width:0; font-size:14px; font-weight:700; overflow-wrap:anywhere; }
  .rc-pp-name span { font-weight:600; color:var(--muted); font-size:12px; }
  .rc-pp-pf { font-size:12px; color:var(--muted); flex-shrink:0; font-variant-numeric:tabular-nums; }
  .rc-pp-rec { font-size:15px; font-weight:800; flex-shrink:0; font-variant-numeric:tabular-nums; }
  .rc-pp-alive { font-size:13px; color:var(--muted); line-height:1.5; }
  .rc-pp-alive b { color:var(--text); font-size:11px; letter-spacing:.07em; text-transform:uppercase; }
  .rc-pp-watch { border:1px solid var(--border); border-radius:8px; padding:9px 11px; }
  .rc-pp-watch-lead { font-size:11px; font-weight:800; letter-spacing:.07em;
                      text-transform:uppercase; color:var(--accent); }
  .rc-pp-watch-text { font-size:13px; margin-top:2px; line-height:1.45; }
</style>"""


def _playoff_picture_section_html(slide) -> str:
    """The Recap page's Playoff Picture section, rendered in the page's own
    grammar from the Weekly Wrapped slide dict
    (history_page._weekly_wrapped_playoff_slide): the counts strip, the
    CLINCHED A BYE / CLINCHED / ELIMINATED groups with seed, record and
    points for, the still-alive list and any watch items. '' when the
    helper produced no slide (outside the stretch window, or nothing
    settled yet), so the section simply does not exist those weeks."""
    import html as _html

    if not slide:
        return ""
    sections = [s for s in (slide.get("sections") or []) if s.get("rows")]
    if not sections:
        return ""
    esc = _html.escape
    counts_html = ""
    if slide.get("counts"):
        counts_html = ('<div class="rc-pp-counts">' + "".join(
            f'<span class="rc-pp-count"><b>{esc(str(c.get("num") or 0))}</b>'
            f'{esc(str(c.get("label") or ""))}</span>'
            for c in slide["counts"]) + "</div>")
    groups_html = []
    for sec in sections:
        rows = []
        for r in sec.get("rows") or []:
            mgr = (f' <span>@{esc(str(r["mgr"]))}</span>' if r.get("mgr") else "")
            rows.append(
                f'<div class="rc-pp-row"><span class="rc-pp-seed">{esc(str(r.get("k") or ""))}</span>'
                f'<div class="rc-pp-name">{esc(str(r.get("n") or ""))}{mgr}</div>'
                f'<span class="rc-pp-pf">{esc(str(r.get("vnote") or ""))}</span>'
                f'<span class="rc-pp-rec">{esc(str(r.get("v") or ""))}</span></div>')
        note = (f'<span>{esc(str(sec["note"]))}</span>' if sec.get("note") else "")
        groups_html.append(
            f'<div class="rc-pp-group"><div class="rc-pp-group-h">'
            f'{esc(str(sec.get("title") or ""))}{note}</div>{"".join(rows)}</div>')
    alive_html = ""
    if slide.get("alive"):
        alive_html = (f'<div class="rc-pp-alive"><b>Still alive</b> &middot; '
                      + " &middot; ".join(esc(str(a)) for a in slide["alive"]) + "</div>")
    watch_html = ""
    if slide.get("watch"):
        watch_html = "".join(
            f'<div class="rc-pp-watch"><div class="rc-pp-watch-lead">'
            f'{esc(str(w.get("lead") or ""))}</div>'
            f'<div class="rc-pp-watch-text">{esc(str(w.get("text") or ""))}</div></div>'
            for w in slide["watch"] if w.get("text"))
    lede = (f'<small>{esc(str(slide["lede"]))}</small>' if slide.get("lede") else "")
    return (f'<section class="recap-section recap-playoff-picture">'
            f'<div class="recap-section-heading"><h2>Playoff Picture</h2>{lede}</div>'
            f'{_PLAYOFF_PICTURE_CSS}<div class="card rc-pp-card">'
            f'{counts_html}{"".join(groups_html)}{alive_html}{watch_html}'
            f'</div></section>')


_GOTW_CARD_CSS = """
<style>
  .rc-gotw { padding:14px 16px; margin-bottom:14px; display:flex; flex-direction:column; gap:10px; }
  .rc-gotw-duel { display:grid; grid-template-columns:1fr auto 1fr; gap:10px; align-items:center; }
  .rc-gotw-team { min-width:0; }
  .rc-gotw-team:last-child { text-align:right; }
  .rc-gotw-name { font-size:16px; font-weight:800; overflow-wrap:anywhere; }
  .rc-gotw-meta { font-size:12px; color:var(--muted); font-weight:600; margin-top:2px; }
  .rc-gotw-vs { font-size:12px; font-weight:800; color:var(--muted); letter-spacing:.08em; }
  .rc-gotw-winbar { display:flex; height:22px; border-radius:8px; overflow:hidden;
                    border:1px solid var(--border); }
  .rc-gotw-winbar div { display:flex; align-items:center; justify-content:center;
                        font-size:12px; font-weight:800; min-width:0; }
  .rc-gotw-winbar-a { background:var(--accent); color:#fff; }
  .rc-gotw-winbar-b { background:var(--border); color:var(--text); }
  .rc-gotw-proj { font-size:13px; font-weight:700; color:var(--muted); text-align:center; }
  .rc-gotw-h { font-size:11px; font-weight:800; letter-spacing:.07em;
               text-transform:uppercase; color:var(--muted); }
  .rc-gotw-stake { display:flex; gap:8px; align-items:baseline; font-size:13px; padding:4px 0; }
  .rc-gotw-stake b { font-weight:700; }
  .rc-gotw-stake span { color:var(--muted); font-weight:600; }
  .rc-gotw-form { display:flex; flex-wrap:wrap; gap:8px 18px; font-size:13px; }
  .rc-gotw-form b { font-weight:700; }
  .rc-gotw-form span { color:var(--muted); font-weight:600; }
  .rc-gotw-streak { font-weight:800; color:var(--text); }
  .rc-gotw-series { font-size:13px; color:var(--muted); line-height:1.45; }
  .rc-gotw .rc-pp-watch { border:1px solid var(--border); border-radius:8px; padding:9px 11px; }
  .rc-gotw .rc-pp-watch-lead { font-size:11px; font-weight:800; letter-spacing:.07em;
                      text-transform:uppercase; color:var(--accent); }
  .rc-gotw .rc-pp-watch-text { font-size:13px; margin-top:2px; line-height:1.45; }
</style>"""


def _gotw_card_html(slide, *, full: bool = True) -> str:
    """Deterministic Game of the Week card for the Recap's Up Next section,
    from the Weekly Wrapped GOTW slide dict
    (history_page._weekly_wrapped_gotw_slide): duel teams with record/seed
    meta, the projected win-% split bar, the projected scoreline, stakes
    rows, the watch card, the form strip (last-3 average + streak) and the
    season-series line.

    ``full=False`` drops the duel / win bar / scoreline when the AI
    next-week card for the same matchup already renders them directly
    above, keeping only the furniture the AI card does not carry (stakes,
    watch, form, series). '' when there is no GOTW slide."""
    import html as _html

    if not slide:
        return ""
    teams = [str(t) for t in (slide.get("preview_teams") or [])[:2]]
    if len(teams) < 2:
        return ""
    esc = _html.escape
    parts = []
    if full:
        metas = [str(t) for t in (slide.get("duel_meta") or [])[:2]]
        duel = []
        for i, t in enumerate(teams):
            meta = (f'<div class="rc-gotw-meta">{esc(metas[i])}</div>'
                    if i < len(metas) and metas[i] else "")
            duel.append(f'<div class="rc-gotw-team"><div class="rc-gotw-name">'
                        f'{esc(t)}</div>{meta}</div>')
        parts.append(f'<div class="rc-gotw-duel">{duel[0]}'
                     f'<div class="rc-gotw-vs">VS</div>{duel[1]}</div>')
        wpa = slide.get("win_prob_a")
        if isinstance(wpa, (int, float)):
            wpi = int(round(wpa))
            parts.append(
                f'<div class="rc-gotw-winbar"><div class="rc-gotw-winbar-a" '
                f'style="width:{wpi}%;">{wpi}%</div>'
                f'<div class="rc-gotw-winbar-b" style="width:{100 - wpi}%;">'
                f'{100 - wpi}%</div></div>')
        if slide.get("scoreline"):
            parts.append(f'<div class="rc-gotw-proj">Projected '
                         f'{esc(str(slide["scoreline"]).replace("-", "–"))}</div>')
    if slide.get("stakes"):
        stake_rows = "".join(
            f'<div class="rc-gotw-stake"><b>{esc(str(a))}</b>'
            f'<span>{esc(str(b))}</span></div>'
            for a, b in slide["stakes"])
        parts.append(f'<div><div class="rc-gotw-h">What\'s at stake</div>'
                     f'{stake_rows}</div>')
    watch = slide.get("watch") or {}
    if watch.get("text"):
        parts.append(
            f'<div class="rc-pp-watch"><div class="rc-pp-watch-lead">'
            f'{esc(str(watch.get("lead") or ""))}</div>'
            f'<div class="rc-pp-watch-text">{esc(str(watch["text"]))}</div></div>')
    if slide.get("form"):
        form_rows = []
        for f in slide["form"]:
            streak = (f' <span class="rc-gotw-streak">{esc(str(f["streak"]))}</span>'
                      if f.get("streak") else "")
            form_rows.append(
                f'<div class="rc-gotw-form-row"><b>{esc(str(f.get("team") or ""))}</b> '
                f'<span>Last {int(f.get("n") or 3)} avg '
                f'{float(f.get("avg") or 0):.1f}</span>{streak}</div>')
        parts.append(f'<div><div class="rc-gotw-h">Form</div>'
                     f'<div class="rc-gotw-form">{"".join(form_rows)}</div></div>')
    if slide.get("series"):
        parts.append(f'<div class="rc-gotw-series">{esc(str(slide["series"]))}</div>')
    if not parts:
        return ""
    return (f'<div class="card rc-gotw">{_GOTW_CARD_CSS}'
            + "".join(parts) + "</div>")


def build_recap_body(ctx: dict, selected_week: Optional[int] = None,
                     viewer_snapshot: Optional[dict] = None,
                     generic: bool = False,
                     defer_activity: bool = False) -> str:
    """Build the weekly recap body.

    ``viewer_snapshot`` carries the request-thread session values the builder
    used to read from Flask ``session`` directly (viewer_roster_id,
    viewer_username, viewer_user_id, and the Google ``account_id`` the
    premium gate keys off); the builder never touches ``session``
    itself, so it can run in the session-less background build thread.

    ``generic=True`` builds the league-generic body that is cached per
    league in page_html: no viewer highlight (rows carry data-rid and the
    client adds the class from window._viewerRid), no premium AI column
    (a slot the client fills from /api/recap-ai-column), no viewer lineup
    banner, no inline activity sweep (a slot filled from
    /api/recap-activity once the background fill lands), and no League /
    My Team toggle or My Team view (an empty slot the client fills from
    /api/recap-my-team for viewers whose team is known).
    """
    from app import (  # noqa: E402  (lazy: avoids a circular import at module load)
        _build_lineup_analysis_html,
        _build_next_week_ctx,
        _face_html,
        _build_recap_preview_df,
        build_standings_as_of_week,
        _mock_lineup_analysis_html,
        ensure_activity_bits,
        ensure_injury_bits,
        has_premium_for_viewer,
        html,
        json,
        team_crest,
    )

    _snap = viewer_snapshot or {}
    _viewer_rid = str(_snap.get("viewer_roster_id") or "")

    df_weekly = ctx.get("df_weekly")
    roster_map = ctx.get("roster_map") or {}
    users = ctx.get("users") or []
    league = ctx.get("league") or {}
    settings = league.get("settings") or {}
    playoff_start = int(settings.get("playoff_week_start") or 14)
    _platform = ctx.get("platform") or "sleeper"
    _season = ctx.get("season") or ""
    _league_id = ctx.get("league_id") or ""
    history_url = f"/{_platform}/{_season}/{_league_id}/history" if _league_id else ""

    if df_weekly is None:
        history_link = f'<a class="recap-history-link" href="{history_url}">History</a>' if history_url else ""
        return (f'<main class="weekly-recap"><div class="recap-page-header"><h1 class="page-head-title">Weekly Recap</h1>'
                f'{history_link}</div><div class="card recap-data-unavailable" role="status">'
                'Weekly results could not be loaded. Try again shortly; sample results are not shown '
                'when league data is unavailable.</div></main>')

    # ── Preview mode: no finalized weeks yet → use mock data ───────────────
    preview_mode = False
    has_real_finalized = (
            df_weekly is not None
            and not df_weekly.empty
            and "finalized" in df_weekly.columns
            and bool((df_weekly["finalized"] == True).any())
    )
    if not has_real_finalized:
        preview_mode = True
        # Build mock data from real team names if available, else defaults
        if roster_map:
            team_names = [str(n) for n in roster_map.values()][:10]
            # Map mock roster_ids to real ones so avatars resolve
            real_rids = list(roster_map.keys())
            df_weekly = _build_recap_preview_df(team_names)
            # Overwrite roster_id with real ones to enable avatar lookup
            for i, rid in enumerate(df_weekly["roster_id"].tolist()):
                if i < len(real_rids):
                    df_weekly.at[i, "roster_id"] = str(real_rids[i % len(real_rids)])
        else:
            team_names = ["Dynasty Kings", "Gridiron Ghosts", "Blitz Brigade",
                          "ScoreZone Strikers", "Endzone Elite", "Pocket Protectors"]
            df_weekly = _build_recap_preview_df(team_names)
            roster_map = {str(i + 1): n for i, n in enumerate(team_names)}

    # Resolve pictures through the same roster-identity resolver used everywhere
    # else. It handles provider team art, owner art, then a generated crest.
    from dashboard_services.api import team_avatar
    roster_by_rid = {str(r.get("roster_id")): r for r in (ctx.get("rosters") or [])}
    # Division map for the "Div" badge on division-game scoreboard rows.
    from utils.standings_divisions import is_division_game, div_map_for_ctx
    _recap_div_by_rid = div_map_for_ctx(ctx)
    # username by roster_id for the @manager line (df_weekly "owner" is the
    # team name, not the username).
    username_by_rid = _usernames_by_roster_id(users, ctx.get("rosters") or [])
    avatar_by_rid = {
        rid: team_avatar(_platform, roster, users) or ""
        for rid, roster in roster_by_rid.items()
    }
    # avatar by owner name
    owner_avatar: dict = {}
    for u in users:
        name = u.get("display_name") or u.get("username") or ""
        ava = u.get("metadata", {}).get("avatar") or u.get("avatar") or ""
        if name and ava:
            if not ava.startswith("http"):
                ava = f"https://sleepercdn.com/avatars/thumbs/{ava}"
            owner_avatar[name] = ava

    # team name by roster_id
    team_by_rid: dict = {str(rid): name for rid, name in roster_map.items()}

    fin_df = df_weekly[df_weekly["finalized"] == True].copy()

    available_weeks = sorted(fin_df["week"].unique().tolist())
    reg_weeks = [w for w in available_weeks if w < playoff_start]

    if selected_week is None or selected_week not in available_weeks:
        selected_week = available_weeks[-1]

    week_df = fin_df[fin_df["week"] == selected_week].copy()
    scored_week_df = week_df[week_df["points"].notna()].copy()

    normalized_weeks = ctx.get("matchups_by_week") or {}
    normalized_matchups = (
        normalized_weeks.get(selected_week)
        or normalized_weeks.get(str(selected_week))
        or []
    )
    top_performers = {} if preview_mode else _top_performers_by_roster(normalized_matchups)
    position_scorers = [] if preview_mode else _top_scorers_by_position(normalized_matchups)
    starter_pids = set() if preview_mode else _starter_player_ids(normalized_matchups)

    # ── Matchup pairs ──────────────────────────────────────────────────────
    matchups: list[dict] = []

    def _append_pair(row_a, row_b):
        w_row, l_row = (row_a, row_b) if float(row_a["points"]) >= float(row_b["points"]) else (row_b, row_a)
        margin = float(w_row["points"]) - float(l_row["points"])
        matchups.append({
            "winner": w_row["owner"],
            "loser": l_row["owner"],
            "w_rid": str(w_row.get("roster_id", "")),
            "l_rid": str(l_row.get("roster_id", "")),
            "w_pts": float(w_row["points"]),
            "l_pts": float(l_row["points"]),
            "margin": margin,
            "tied": margin == 0,
        })

    # Playoff weeks pair by the bracket (the normalized previews above)
    # when they carry pairings, never the raw matchup_id groups: Sleeper
    # raw-groups bye teams with playing teams in playoff weeks, which put
    # non-games into this page's blowout/closest and share card.
    _po_pairs = []
    if selected_week >= playoff_start:
        from dashboard_services.matchups import preview_roster_pairs
        _po_pairs = preview_roster_pairs(normalized_matchups)
    if _po_pairs:
        _row_by_rid = {str(r.get("roster_id", "")): r
                       for _, r in scored_week_df.iterrows()}
        for _l_rid, _r_rid in _po_pairs:
            _a = _row_by_rid.get(_l_rid)
            _b = _row_by_rid.get(_r_rid)
            if _a is not None and _b is not None:
                _append_pair(_a, _b)
    else:
        for _, grp in scored_week_df.groupby("matchup_id"):
            if len(grp) != 2:
                continue
            grp = grp.sort_values("points", ascending=False)
            _append_pair(grp.iloc[0], grp.iloc[1])
    matchups.sort(key=lambda x: -x["margin"])

    # ── Highlights ─────────────────────────────────────────────────────────
    if scored_week_df.empty:
        return (f'<main class="weekly-recap"><h1 class="page-head-title">Week {selected_week} Recap</h1>'
                '<div class="card recap-data-unavailable" role="status">Final scores are unavailable for this week.</div></main>')
    high_row = scored_week_df.loc[scored_week_df["points"].idxmax()]
    low_row = scored_week_df.loc[scored_week_df["points"].idxmin()]
    decisive_matchups = [m for m in matchups if not m.get("tied")]
    blowout = decisive_matchups[0] if decisive_matchups else None
    closest = matchups[-1] if matchups else None

    league_avg = float(scored_week_df["points"].mean())
    league_total = float(scored_week_df["points"].sum())

    # Season high/low context
    from dashboard_services.recap_calculations import season_high_through
    season_high = season_high_through(
        fin_df[["week", "points"]].to_dict("records"), selected_week, float(high_row["points"]),
    )

    def ava_img(owner_name, rid="", size=32):
        ava = avatar_by_rid.get(str(rid)) or owner_avatar.get(owner_name, "")
        # Data-URI crests from team_avatar() are fragile as <img> src (CSP,
        # encoding); render the reliable inline SVG crest instead.
        if ava.startswith("data:"):
            ava = ""
        if ava:
            # visibility:hidden (not display:none) preserves the grid slot so a
            # broken avatar can't shift the team name into the 34px column.
            return f"<img src='{ava}' alt='' loading='lazy' decoding='async' style='width:{size}px;height:{size}px;border-radius:50%;object-fit:cover;flex-shrink:0;' onerror=\"this.style.visibility='hidden'\">"
        return team_crest(team_by_rid.get(rid) or owner_name or "?", size)

    def team_name(owner, rid=""):
        return html.escape(team_by_rid.get(rid) or owner or "–")

    def team_link(owner, rid="", inner=None, extra_class=""):
        """Wrap content so a click opens the fantasy team modal (delegated
        .team-clickable handler in app.js). Falls back to plain content when no
        roster id is known."""
        rid_s = str(rid or "")
        body = inner if inner is not None else team_name(owner, rid)
        if not rid_s:
            return body
        tn = html.escape(team_by_rid.get(rid) or owner or "", quote=True)
        cls = ("team-clickable " + extra_class).strip()
        return (f'<span class="{cls}" role="button" tabindex="0" '
                f'data-roster-id="{html.escape(rid_s, quote=True)}" '
                f'data-team-name="{tn}" style="cursor:pointer;">{body}</span>')

    def player_span(name, pid="") -> str:
        """Player name that opens the player modal, mirroring the scoreboard
        top-performer markup. Plain text when no player id is known."""
        safe_name = html.escape(str(name or "Unknown player"))
        if not pid:
            return safe_name
        safe_pid = html.escape(str(pid), quote=True)
        safe_name_attr = html.escape(str(name or "Unknown player"), quote=True)
        return (
            f'<span class="player-clickable" tabindex="0" role="button" '
            f'data-player-id="{safe_pid}" data-player-name="{safe_name_attr}" '
            f'data-wl-star-pid="{safe_pid}" '
            f'data-league-id="{html.escape(str(_league_id), quote=True)}" '
            f'data-platform="{html.escape(str(_platform), quote=True)}" '
            f'data-season="{html.escape(str(_season), quote=True)}" '
            f'aria-label="Open {safe_name_attr} player details">{safe_name}</span>'
        )

    # Fetch the cached, shared legal-lineup analysis once. The same selected
    # week dataset drives this page section, its award cards, and the share card.
    efficiency_rows = []
    efficiency_data = {"state": "preview"}
    if not preview_mode:
        try:
            from dashboard_services.season_efficiency import compute_league_season_efficiency
            efficiency_data = compute_league_season_efficiency(
                {**ctx, "efficiency_weeks": [int(selected_week)]})
            efficiency_rows = _weekly_efficiency_rows(efficiency_data, int(selected_week))
        except Exception as exc:
            logger.warning("weekly recap efficiency failed league=%s season=%s week=%s: %s",
                           ctx.get("league_id"), ctx.get("season"), selected_week, exc)
            efficiency_data = {"state": "loading_failure"}
            efficiency_rows = []
    best_efficiency = efficiency_rows[0] if efficiency_rows else None
    most_left = (sorted(efficiency_rows,
                        key=lambda row: (-row["missed"], -row["actual"], row["rid"]))[0]
                 if efficiency_rows else None)

    # ── Lineup analysis, computed once ─────────────────────────────────
    # The Glance totals row and the Bench Gems / Missed Opportunities
    # card both read the same authoritative analysis (bench gems, the
    # hindsight rotations, lowest-scoring starters, per-team bench
    # totals). Historical lineups only; anything unavailable stays
    # unsaid rather than dressed up.
    _analysis: dict = {}
    _bench_total_by_rid: dict = {}
    if not preview_mode:
        try:
            from dashboard_services.recap_calculations import (
                build_lineup_analysis)
            _analysis = build_lineup_analysis(
                ctx.get("matchups_by_week") or {}, selected_week,
                roster_positions=ctx.get("roster_positions") or []) or {}
        except Exception:
            _analysis = {}
        if _analysis.get("available"):
            for _t in _analysis.get("teams") or []:
                _bench_total_by_rid[str(_t.get("rid") or "")] = sum(
                    float(_p["pts"]) for _p in _t.get("bench") or []
                    if isinstance(_p.get("pts"), (int, float)))

    # ── Week selector ──────────────────────────────────────────────────────
    week_opts = "".join(
        f"<option value='{w}' {'selected' if w == selected_week else ''}>"
        f"{'Playoffs · ' if w >= playoff_start else ''}Week {w}</option>"
        for w in reversed(available_weeks)
    )
    history_banner = ""

    # Data for the client-drawn shareable recap card (static/app.js paints it
    # onto a canvas and hands it to the native share sheet).
    _card_matchups = sorted(matchups, key=lambda x: -x["w_pts"])[:6]
    _recap_share = {
        "league": str(league.get("name") or "League"),
        "week": int(selected_week),
        "season": str(_season),
        "games": [{"w": m["winner"], "l": m["loser"],
                   "ws": round(m["w_pts"], 1), "ls": round(m["l_pts"], 1)}
                  for m in _card_matchups],
        "top": {"team": str(high_row["owner"]), "pts": round(float(high_row["points"]), 1)},
        "blowout": ({"team": blowout["winner"], "margin": round(blowout["margin"], 1)}
                    if blowout else None),
        "closest": ({"team": closest["winner"], "margin": round(closest["margin"], 1)}
                    if closest else None),
        "best_lineup": ({"team": team_by_rid.get(best_efficiency["rid"], "Unknown team"),
                         "efficiency": round(best_efficiency["eff"], 1),
                         "actual": round(best_efficiency["actual"], 1),
                         "optimal": round(best_efficiency["optimal"], 1)}
                        if best_efficiency else None),
        "most_left": ({"team": team_by_rid.get(most_left["rid"], "Unknown team"),
                       "efficiency": round(most_left["eff"], 1),
                       "points_left": round(most_left["missed"], 1)}
                      if most_left else None),
    }
    _recap_share_json = json.dumps(_recap_share).replace("</", "<\\/")

    # Weekly Wrapped launcher beside the week selector (same component as the
    # weekly hub). Hidden for weeks with no completed games; the recap's week
    # selector does a full page reload, so no re-pointing JS is needed.
    _weekly_wrapped_html = ""
    try:
        from dashboard_services.pages.history_page import weekly_wrapped_launcher_html
        _weekly_wrapped_html = weekly_wrapped_launcher_html(
            ctx, _platform, _season, _league_id, selected_week)
    except Exception:
        logger.debug("recap: wrapped launcher build failed", exc_info=True)

    # The header itself is built after the bracket fetch below: it is a
    # slim navy hero carrying the title, this selector, the Wrapped
    # launcher, History and Share, plus a headline and stat strip that
    # key off the verified playoff state.

    # ── Playoff bracket, from the bracket-set week on: the site's own
    # bracket, and the verified playoff field the redesign keys off.
    # The platform bracket is the verified format: no bracket, no field,
    # and every playoff treatment below stays off (fail-closed). Fetched
    # before the headline cards because a confirmed playoff week drops
    # the scoreboard and the High/Low glance cards, and before the
    # standings rows because the standings freeze reads the field.
    _bracket_html = ""
    _playoff_field: set = set()
    _bracket_matches: list = []
    _bracket_spans: dict = {}
    if not preview_mode and selected_week >= playoff_start - 1:
        try:
            from dashboard_services.pages.history_page import _ctx_playoff_bracket
            _bracket_data = _ctx_playoff_bracket(ctx,
                                                 view_week=selected_week)
            _bracket_html = _bracket_data.get("html") or ""
            _playoff_field = _bracket_data.get("field") or set()
            _bracket_matches = _bracket_data.get("matches") or []
            _bracket_spans = _bracket_data.get("spans") or {}
        except Exception:
            _bracket_html, _playoff_field, _bracket_matches = "", set(), []
    _is_playoff_week = bool(_playoff_field) and selected_week >= playoff_start

    # ── Slim navy hero: the page's only header ─────────────────────────
    # Title, week selector, Weekly Wrapped launcher, History and Share
    # live INSIDE the hero (Kaedon, 2026-12-22: no second pale bar under
    # the site nav, and no tall hero either — one control row, a
    # headline at header size, one short line of copy, a stat strip).
    # The eyebrow carries the phase/round only: the week is already
    # stated by the title and the selector, never a third time. Round
    # names come from the shared matchup_round_name helper (last round
    # Championship, second-to-last Semifinals, earlier Round N,
    # fail-closed on an unconfirmed total). Headline, copy and stats
    # come only from data computed above; anything without data is
    # dropped, never faked. (The variable keeps its historical name:
    # the assembly-order contract keys off it.)
    _hero_eyebrow = "Regular Season"
    _hero_headline = ""
    _hero_copy = ""
    _hero_stats: list = []
    _cur_round = None
    _round_name = None
    _total_rounds = None
    if _is_playoff_week:
        for _r, _span in _bracket_spans.items():
            if _span and _span[0] <= selected_week <= _span[1]:
                _cur_round = int(_r)
                break
        _rounds_seen = [int(m.get("r")) for m in _bracket_matches
                        if isinstance(m, dict) and m.get("r")]
        _total_rounds = max(_rounds_seen) if _rounds_seen else None
        if _cur_round is not None:
            try:
                from dashboard_services.matchups import (
                    confirmed_bracket_total_rounds, matchup_round_name)
                _round_name = matchup_round_name({
                    "bracket": "winners",
                    "bracket_round": _cur_round,
                    "bracket_total_rounds":
                        confirmed_bracket_total_rounds(_bracket_matches),
                })
            except Exception:
                _round_name = None
        _hero_eyebrow = (f"Playoffs · {_round_name}" if _round_name
                         else "Playoffs")
    # Mid-round leg gate (two-week playoff rounds, #3982 PR2): when the
    # selected week is a non-final leg of the current round, the round
    # is not decided -- no champion/advance headline, no recorded loser
    # counted as out, no W/L result stat, and no winner/loser pairs in
    # the share payload. The leg's scores still render; the hero copy
    # names the round as continuing, in PR1's push language. Spans come
    # from the bracket helper (playoff_round_week_spans), so one-week
    # rounds are never mid-round and behave exactly as before.
    _mid_round_leg = False

    def _round_settled(_r):
        _sp = _bracket_spans.get(_r)
        if _sp is None and _r is not None:
            _sp = _bracket_spans.get(str(_r))
        if not _sp:
            return True
        return selected_week >= int(_sp[1])

    if _is_playoff_week and _cur_round is not None:
        _mid_round_leg = not _round_settled(_cur_round)
    _decided = []
    if _cur_round is not None and not _mid_round_leg:
        _decided = [m for m in _bracket_matches
                    if isinstance(m, dict) and m.get("r") == _cur_round
                    and m.get("w") is not None
                    and not isinstance(m.get("w"), dict)]
    if _decided:
        _by_winner = {m["w_rid"]: m for m in matchups}
        _win_names = [team_name("", str(m.get("w"))) for m in _decided]
        _score_lines = []
        for _m in _decided:
            _gm = _by_winner.get(str(_m.get("w")))
            if _gm:
                _score_lines.append(
                    f"{team_name(_gm['winner'], _gm['w_rid'])} beat "
                    f"{team_name(_gm['loser'], _gm['l_rid'])} "
                    f"{_gm['w_pts']:.1f} to {_gm['l_pts']:.1f}")
        if _total_rounds is not None and _cur_round == _total_rounds \
                and len(_win_names) == 1:
            _hero_headline = f"{_win_names[0]} wins the championship"
            _hero_copy = ". ".join(_score_lines)
            if _hero_copy:
                _hero_copy += "."
        else:
            _next_name = None
            try:
                from dashboard_services.matchups import (
                    confirmed_bracket_total_rounds, matchup_round_name)
                _next_name = matchup_round_name({
                    "bracket": "winners",
                    "bracket_round": _cur_round + 1,
                    "bracket_total_rounds":
                        confirmed_bracket_total_rounds(_bracket_matches),
                })
            except Exception:
                _next_name = None
            if len(_win_names) == 1:
                _who = _win_names[0]
            elif len(_win_names) == 2:
                _who = f"{_win_names[0]} and {_win_names[1]}"
            else:
                _who = (f"{_win_names[0]}, {_win_names[1]} and "
                        f"{len(_win_names) - 2} more")
            if _next_name in ("Semifinals", "Championship"):
                _hero_headline = f"{_who} move on to the {_next_name.lower()}"
            elif _next_name:
                _hero_headline = f"{_who} move on to {_next_name}"
            else:
                _hero_headline = f"{_who} advance"
            _lose_names = [team_name("", str(_m.get("l")))
                           for _m in _decided if _m.get("l") is not None]
            _copy_bits = []
            if _score_lines:
                _copy_bits.append(". ".join(_score_lines))
            if _lose_names:
                _copy_bits.append(
                    f"{' and '.join(_lose_names)} "
                    f"{'are' if len(_lose_names) > 1 else 'is'} done")
            _hero_copy = ". ".join(_copy_bits)
            if _hero_copy:
                _hero_copy += "."
    if not _hero_headline:
        _hero_headline = (
            f"{team_name(high_row['owner'], str(high_row.get('roster_id', '')))} "
            f"led the league with {float(high_row['points']):.1f}")
        _copy_bits = []
        if blowout:
            _copy_bits.append(
                f"Blowout: {team_name(blowout['winner'], blowout['w_rid'])} "
                f"by {blowout['margin']:.1f}")
        if closest and closest is not blowout:
            _copy_bits.append(
                f"Closest: {team_name(closest['winner'], closest['w_rid'])} "
                f"by {closest['margin']:.1f}")
        _hero_copy = " · ".join(_copy_bits)
    if _mid_round_leg:
        # The fallback headline above is leg content (who scored most,
        # leg margins); label it as a leg, never a result, and drop the
        # share payload's winner/loser game pairs for this week.
        _cont = ("This playoff round continues next week; "
                 "no result is final yet.")
        _hero_copy = f"{_hero_copy} {_cont}" if _hero_copy else _cont
        if _recap_share.get("games"):
            _recap_share["games"] = []
            _recap_share_json = json.dumps(_recap_share).replace(
                "</", "<\\/")
    _hero_stats.append(("League avg", f"{league_avg:.1f}", False))
    _hero_stats.append(("Total points", f"{league_total:.1f}", False))
    if _is_playoff_week:
        if _cur_round is not None:
            _round_games = [m for m in _bracket_matches
                            if isinstance(m, dict)
                            and m.get("r") == _cur_round]
            if _round_games:
                _hero_stats.append(("Games", str(len(_round_games)), False))
        if _playoff_field:
            _lost_rids = {str(m.get("l")) for m in _bracket_matches
                          if isinstance(m, dict) and m.get("l") is not None
                          and not isinstance(m.get("l"), dict)
                          and _round_settled(m.get("r"))}
            _alive = len([r for r in _playoff_field if r not in _lost_rids])
            _hero_stats.append(("Still alive", str(_alive), False))
    elif matchups:
        _hero_stats.append(("Games", str(len(matchups)), False))
    if not generic and _viewer_rid and not _mid_round_leg:
        for _m in matchups:
            if _m["w_rid"] == _viewer_rid:
                _hero_stats.append(
                    ("Your result", f"W {_m['w_pts']:.1f}–{_m['l_pts']:.1f}",
                     True))
                break
            if _m["l_rid"] == _viewer_rid:
                _hero_stats.append(
                    ("Your result", f"L {_m['l_pts']:.1f}–{_m['w_pts']:.1f}",
                     True))
                break
    _hero_stats_html = "".join(
        f'<div class="rc-hstat{" rc-hstat--mine" if _mine else ""}">'
        f'<span class="rc-hstat-label">{_label}</span>'
        f'<span class="rc-hstat-value">{_value}</span></div>'
        for _label, _value, _mine in _hero_stats)

    # Hero score strip: every team's score from this week's games, high
    # to low, bar vs the week's high score; losers dimmed. The viewer's
    # own row is lit client-side from window._viewerRid (the row carries
    # data-rid), so the generic cached body stays viewer-free.
    _hero_strip_html = ""
    if matchups:
        _strip_rows = []
        for _m in matchups:
            _strip_rows.append((_m["winner"], _m["w_rid"], _m["w_pts"],
                                bool(_m.get("tied"))))
            _strip_rows.append((_m["loser"], _m["l_rid"], _m["l_pts"],
                                bool(_m.get("tied"))))
        _strip_rows.sort(key=lambda r: -r[2])
        _strip_high = _strip_rows[0][2] if _strip_rows else 0.0
        _won_rids = {_m["w_rid"] for _m in matchups if not _m.get("tied")}
        _strip_bits = []
        for _nm, _rid, _pts, _tied in _strip_rows:
            _won = _tied or _rid in _won_rids
            _pct = (_pts / _strip_high * 100) if _strip_high > 0 else 0
            _strip_bits.append(
                f'<div class="rcx-hs-row{"" if _won else " rcx-hs-dim"}" '
                f'data-rid="{html.escape(str(_rid), quote=True)}">'
                f'<span class="rcx-hs-name">{team_link(_nm, _rid)}</span>'
                f'<span class="rcx-hs-bar"><i style="width:{_pct:.0f}%">'
                f'</i></span>'
                f'<span class="rcx-hs-pts">{_pts:.1f}</span></div>')
        _hero_strip_html = (
            '<div class="rcx-hstrip"><div class="rcx-hs-title">'
            'Every score, side by side</div>'
            + "".join(_strip_bits) + '</div>')

    week_selector = f"""
<header class="recap-hero">
  <div class="recap-hero-top">
    <h1 class="recap-hero-title">Week {selected_week} Recap</h1>
    <div class="recap-hero-controls">
      <select class="recap-hero-select" aria-label="Choose week" onchange="window.location.search='?week='+this.value">
        {week_opts}
      </select>
      {_weekly_wrapped_html}
      {f'<a class="recap-history-link" href="{history_url}">History</a>' if history_url else ''}
      <button type="button" id="recapShareBtn" class="recap-hero-share">
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/></svg> Share
      </button><!--recap-toggle-slot-->
      <script type="application/json" id="recapShareData">{_recap_share_json}</script>
    </div>
  </div>
  <div class="recap-hero-eyebrow">{html.escape(_hero_eyebrow)}</div>
  <div class="recap-hero-headline">{_hero_headline}</div>
  {f'<p class="recap-hero-copy">{_hero_copy}</p>' if _hero_copy else ''}
  {f'<div class="recap-hero-stats">{_hero_stats_html}</div>' if _hero_stats_html else ''}
  {_hero_strip_html}
</header>"""

    # ── Headline cards ─────────────────────────────────────────────────────
    # ── Week at a Glance: flat stat cards (mock board, 2026-12-23) ────
    # Four cards — label, big number, comparative bar, team + one-line
    # note — then a mini-stat row (bench/efficiency extremes) and the
    # Luck check strip. Playoff weeks drop the whole section: the
    # bracket is the story. Top 3 by Position is its own card in the
    # board's main column (built below), in regular and playoff weeks.
    _season_max_margin = 0.0
    try:
        _mm = (fin_df["points"] - fin_df["points_against"]).abs()
        _season_max_margin = float(_mm.max()) if len(_mm) else 0.0
    except Exception:
        _season_max_margin = 0.0

    def _glance_card(label, value, bar_pct, tone, who_html, note):
        return (
            f'<div class="rcx-gcard"><div class="rcx-glabel">{label}</div>'
            f'<div class="rcx-gbig">{value}</div>'
            f'<div class="rcx-gbar rcx-gbar--{tone}">'
            f'<i style="width:{bar_pct:.0f}%"></i></div>'
            f'<div class="rcx-gwho"><b>{who_html}</b>'
            f'<div class="rcx-gnote">{note}</div></div></div>')

    glance_html = ""
    luck_html = ""
    if not _is_playoff_week:
        _high_pts = float(high_row["points"])
        _low_pts = float(low_row["points"])
        _cards = []
        _cards.append(_glance_card(
            "High score", f"{_high_pts:.1f}", 100, "sky",
            team_link(high_row["owner"], str(high_row.get("roster_id", ""))),
            f"{_high_pts - league_avg:+.1f} vs league avg"
            + (" &middot; Season high" if season_high else "")))
        _cards.append(_glance_card(
            "Low score", f"{_low_pts:.1f}",
            (_low_pts / _high_pts * 100) if _high_pts > 0 else 0, "red",
            team_link(low_row["owner"], str(low_row.get("roster_id", ""))),
            f"{_low_pts - league_avg:+.1f} vs league avg"))
        if blowout:
            _bw_pct = (blowout["margin"] / _season_max_margin * 100) \
                if _season_max_margin > 0 else 100
            _cards.append(_glance_card(
                "Biggest win", f'+{blowout["margin"]:.1f}', _bw_pct, "gold",
                f'{team_link(blowout["winner"], blowout["w_rid"])} def. '
                f'{team_link(blowout["loser"], blowout["l_rid"])}',
                "Largest margin in the league this season"
                if _season_max_margin > 0
                and abs(blowout["margin"] - _season_max_margin) < 0.05
                else f'Margin {blowout["margin"]:.1f}'))
        if closest:
            _cl_pct = max(8.0, (closest["margin"] / _season_max_margin
                                * 100) if _season_max_margin > 0 else 8.0)
            _cards.append(_glance_card(
                "Closest game", f'{closest["margin"]:.1f}', _cl_pct, "green",
                f'{team_link(closest["winner"], closest["w_rid"])} def. '
                f'{team_link(closest["loser"], closest["l_rid"])}',
                f'Decided by {closest["margin"]:.1f}'))
        # Mini-stat row: bench and efficiency extremes, only where the
        # underlying data exists for this week.
        _tstats = []
        if _bench_total_by_rid:
            _bt_rid, _bt_val = max(_bench_total_by_rid.items(),
                                   key=lambda kv: kv[1])
            if _bt_val > 0:
                _tstats.append((
                    "Bench points &middot; league high", f"{_bt_val:.1f}",
                    team_link(team_by_rid.get(_bt_rid, ""), _bt_rid)))
        if most_left is not None:
            _ml_note = team_link(
                team_by_rid.get(most_left["rid"], ""), most_left["rid"])
            _ml_game = next((m for m in matchups
                             if most_left["rid"] in (m["w_rid"], m["l_rid"])),
                            None)
            if _ml_game is not None \
                    and _ml_game["l_rid"] == most_left["rid"] \
                    and most_left["missed"] > _ml_game["margin"]:
                _ml_note += " &middot; cost them the game"
            _tstats.append(("Most left on bench",
                            f'{most_left["missed"]:.1f}', _ml_note))
        if best_efficiency is not None:
            _tstats.append((
                "Best lineup efficiency", f'{best_efficiency["eff"]:.0f}%',
                team_link(team_by_rid.get(best_efficiency["rid"], ""),
                          best_efficiency["rid"])))
        if efficiency_rows:
            _worst = min(efficiency_rows, key=lambda r: r["eff"])
            if _worst["rid"] != (best_efficiency or {}).get("rid"):
                _tstats.append((
                    "Worst efficiency", f'{_worst["eff"]:.0f}%',
                    team_link(team_by_rid.get(_worst["rid"], ""),
                              _worst["rid"])))
        _totals_html = ""
        if _tstats:
            _totals_html = (
                '<div class="rcx-tstats">' + "".join(
                    f'<div class="rcx-tstat"><span>{_lbl}</span>'
                    f'<b>{_val}</b><small>{_who}</small></div>'
                    for _lbl, _val, _who in _tstats) + '</div>')
        glance_html = (
            '<section class="recap-section recap-glance-section '
            'recap-league-only"><div class="rcx-sec-head"><div>'
            '<div class="rcx-label">Week at a Glance</div>'
            '<h2>The edges of the week</h2></div></div>'
            f'<div class="rcx-glance">{"".join(_cards)}</div>'
            f'{_totals_html}')
        if not preview_mode and len(scored_week_df) >= 4:
            try:
                from utils.standings import all_play_analysis
                _week_scores = {}
                _week_results = {}
                for _, _r in scored_week_df.iterrows():
                    _rid = str(_r.get("roster_id", ""))
                    _pts = float(_r["points"])
                    _pa = _r.get("points_against")
                    if not _rid or _pa is None or (isinstance(_pa, float) and math.isnan(_pa)):
                        continue
                    _week_scores[_rid] = _pts
                    _week_results[_rid] = (1.0 if _pts > float(_pa)
                                           else 0.5 if _pts == float(_pa) else 0.0)
                _all_play = all_play_analysis(
                    {selected_week: _week_scores}, _week_results)
                _n_opp = max(len(_week_scores) - 1, 0)
                _unlucky = None  # lost the head-to-head, best all-play record
                _lucky = None    # won the head-to-head, worst all-play record
                for _rid, _res in _week_results.items():
                    _ap = _all_play.get(_rid) or {}
                    _apw = _ap.get("all_play_wins")
                    if _apw is None:
                        continue
                    if _res == 0.0 and (_unlucky is None or _apw > _unlucky[1]):
                        _unlucky = (_rid, _apw)
                    if _res == 1.0 and (_lucky is None or _apw < _lucky[1]):
                        _lucky = (_rid, _apw)
                _luck_bits = []
                if _unlucky is not None and _unlucky[1] >= 1:
                    _u_name = team_by_rid.get(_unlucky[0], "")
                    _u_w = int(_unlucky[1]) if float(_unlucky[1]).is_integer() else _unlucky[1]
                    _luck_bits.append(
                        f'{team_link(_u_name, _unlucky[0])} went {_u_w}-{_n_opp - _u_w} '
                        f'against the whole league and still lost')
                if _lucky is not None and _lucky[1] <= _n_opp - 1:
                    _l_name = team_by_rid.get(_lucky[0], "")
                    _l_w = int(_lucky[1]) if float(_lucky[1]).is_integer() else _lucky[1]
                    _luck_bits.append(
                        f'{team_link(_l_name, _lucky[0])} won while beating only '
                        f'{_l_w} of {_n_opp}')
                if _luck_bits:
                    luck_html = ('<div class="rc-luck"><span class="rc-luck-lbl">Luck check</span>'
                                 f'<span>{" &middot; ".join(_luck_bits)}</span></div>')
            except Exception:
                luck_html = ""
        glance_html += luck_html + '</section>'

    # ── Top 3 by position: its own card in the board's main column ────
    top3_html = ""
    if position_scorers:
        _pos_names = {"QB": "Quarterback", "RB": "Running back",
                      "WR": "Wide receiver", "TE": "Tight end",
                      "K": "Kicker", "DEF": "Defense", "DST": "Defense",
                      "FLEX": "Flex"}
        pos_cols = []
        for pos, players in position_scorers:
            _pos_top = max((p["pts"] for p in players), default=0.0)
            pos_rows = []
            for rank, p in enumerate(players, 1):
                _bar_pct = (p["pts"] / _pos_top * 100) if _pos_top > 0 else 0
                _nfl_html = (f'{html.escape(p["nfl"])} &middot; ' if p.get("nfl") else "")
                pos_rows.append(f"""
      <div class="rc-pos-row{' rc-pos-row--first' if rank == 1 else ''}">
        <span class="rc-pos-rank">{rank}</span>
        <div class="rc-pos-main">
          <div class="rc-pos-name">{player_span(p["name"], p["pid"])}</div>
          <div class="rc-pos-team">{_nfl_html}{team_name("", p["rid"])}</div>
          <div class="rc-pos-bar"><span style="width:{_bar_pct:.0f}%;"></span></div>
        </div>
        <span class="rc-pos-pts">{p["pts"]:.1f}</span>
      </div>""")
            pos_cols.append(f"""
    <div class="rc-pos-col">
      <div class="rc-pos-head"><span class="pos-badge {html.escape(pos, quote=True)}">{html.escape(pos)}</span><span class="rc-pos-title">{html.escape(_pos_names.get(pos, pos))}</span></div>
      {''.join(pos_rows)}
    </div>""")
        top3_html = f"""
<div class="card rcx-card rcx-top3">
  <div class="rcx-card-head"><div class="rcx-label">Top 3 by position &middot; Whole league</div>
  <h3>Every position, every name</h3></div>
  <div class="rc-pos-grid">{''.join(pos_cols)}
  </div>
</div>"""

    # ── Scoreboard ─────────────────────────────────────────────────────────
    def top_performer_html(rid: str) -> str:
        performers = top_performers.get(str(rid)) or []
        if not performers:
            return ('<div class="recap-top-performer">'
                    '<span class="recap-top-label"><span class="recap-top-label-long">Top performer: </span>'
                    '<span class="recap-top-label-short">Top</span></span>'
                    '<span class="recap-top-performer-players"><span class="recap-top-performer-name">N/A</span></span>'
                    '</div>')
        links = []
        for player in performers:
            safe_name = html.escape(player["name"])
            safe_name_attr = html.escape(player["name"], quote=True)
            safe_pid = html.escape(player["pid"], quote=True)
            if player["pid"]:
                links.append(
                    f'<span class="player-clickable recap-top-performer-name" tabindex="0" role="button" '
                    f'data-player-id="{safe_pid}" data-player-name="{safe_name_attr}" '
                    f'data-wl-star-pid="{safe_pid}" '
                    f'data-league-id="{html.escape(str(_league_id), quote=True)}" '
                    f'data-platform="{html.escape(str(_platform), quote=True)}" '
                    f'data-season="{html.escape(str(_season), quote=True)}" '
                    f'aria-label="Open {safe_name_attr} player details">{safe_name}</span>'
                )
            else:
                links.append(f'<span class="recap-top-performer-name">{safe_name}</span>')
        names = '<span class="recap-top-performer-players">' + ' / '.join(links) + '</span>'
        return (
            f'<div class="recap-top-performer"><span class="recap-top-label">'
            f'<span class="recap-top-label-long">Top performer: </span>'
            f'<span class="recap-top-label-short">Top</span></span>{names}'
            f'<span class="recap-top-performer-points"><span class="recap-top-points-separator"> &middot; </span>'
            f'{performers[0]["pts"]:.1f} pts</span></div>'
        )

    # ── Standings snapshot as of the selected week ─────────────────────────
    # Hoisted above the scoreboard so matchup rows can show each team's
    # record (with division record when the league uses divisions).
    # Preview mode replaces the empty provider frame with deterministic sample
    # rows. Feed that same frame into the shared historical builder rather than
    # accidentally asking it to index the original zero-column DataFrame.
    recap_ctx = dict(ctx)
    recap_ctx["df_weekly"] = fin_df
    from dashboard_services.ai.context_builders import build_power_rankings_context

    # Power rankings must match the standings page for the same week. The
    # standings page has two same-week views and the recap follows each:
    # the latest finalized week is its default load (the live blended list
    # from build_power_rankings_context), while any older week is the
    # week-selector view (the performance PowerScore in the capped
    # team_stats, the only score a past week can reconstruct faithfully:
    # the blended list reads today's rosters, injuries, and values, so it
    # cannot speak for a past week). /api/standings-week applies the same
    # split, so all three surfaces agree week for week.
    _latest_final_week = available_weeks[-1] if available_weeks else selected_week
    _power_is_live = selected_week >= _latest_final_week
    # On the live view nothing reads the capped team_stats: the standings
    # rows come from the capped df_weekly and power comes from
    # build_power_rankings_context (which never reads team_stats), so skip
    # the finalize_team_stats pass for both capped builds. Historical views
    # read the capped team_stats for power, so they keep the full build.
    historical_ctx = build_standings_as_of_week(
        recap_ctx, selected_week, include_team_stats=not _power_is_live)

    def _owner_to_rid_for(capped_ctx):
        mapping = {name: rid for rid, name in team_by_rid.items()}
        capped_df = capped_ctx.get("df_weekly")
        try:
            if capped_df is not None and "owner" in capped_df.columns \
                    and "roster_id" in capped_df.columns:
                for _owner, _rid in zip(capped_df["owner"], capped_df["roster_id"]):
                    mapping[str(_owner)] = str(_rid)
        except Exception:
            pass
        return mapping

    def _power_teams_for(capped_ctx):
        if _power_is_live:
            return (build_power_rankings_context(capped_ctx) or {}).get("teams") or []
        return _power_teams_from_team_stats(
            capped_ctx.get("team_stats"), _owner_to_rid_for(capped_ctx))

    from utils.standings_divisions import resolve_divisions
    from utils.standings import median_match_enabled
    division_info = resolve_divisions(historical_ctx) or {}
    division_by_rid = division_info.get("by_rid") or {}
    division_names = division_info.get("names") or {}
    _recap_median_match = median_match_enabled(settings)
    def _standings_rows(capped_ctx):
        return _recap_standings_rows(
            capped_ctx["df_weekly"], division_by_rid, bool(division_info),
            median_match=_recap_median_match)

    # (The playoff bracket is fetched earlier, before the headline cards:
    # see _bracket_html / _playoff_field above the Week at a Glance build.)

    # ── Playoff weeks: the standings table is the FINAL regular-season
    # table. Playoff games (and the meaningless bye-week matchups
    # Sleeper schedules for bye teams) must not move a record or a
    # points-for total once the regular season is over -- Kaedon's
    # Week 15 recap showed reg season warriors at 10-5 and I love Riley
    # at 11-4 off their Week 15 playoff/bye games. With a verified
    # field, standings rows are built from the frame capped at the
    # last regular-season week; no field, no freeze (fail-closed, the
    # same rule the Power Rankings cut line follows). The frozen rows
    # also feed the scoreboard records and the AI team context, which
    # is what those surfaces should show in the playoffs: the record
    # each team carried in.
    _frozen_final = bool(_playoff_field) and selected_week >= playoff_start
    _standings_ctx = historical_ctx
    if _frozen_final:
        _standings_ctx = build_standings_as_of_week(
            recap_ctx, playoff_start - 1, include_team_stats=False)
    standings_rows_data = _standings_rows(_standings_ctx)
    _record_by_rid = {s["rid"]: s["record"] for s in standings_rows_data}

    badge_map = _matchup_badges(matchups)
    # Game of the Week: the pre-week AI pick cached for this target week gets a
    # chip on the recap scoreboard too ("the game that was GOTW"). The cached
    # selection lives on an ephemeral disk, so when it is gone (any deploy
    # since the pick was made) reconstruct the pick from the week's historical
    # signals and persist the recovery, or the chip is lost for good.
    try:
        from dashboard_services.ai.weekly_recap import (
            compute_historical_gotw_selection,
            get_cached_gotw_selection,
            save_gotw_selection,
        )
        _gotw_selection = get_cached_gotw_selection(
            _platform, _league_id, _season, selected_week or 0)
        if _gotw_selection is None and not preview_mode:
            _recovered = compute_historical_gotw_selection(
                df_weekly, ctx.get("matchups_by_week") or {},
                selected_week or 0, team_by_rid, league)
            if _recovered:
                _gotw_selection = {
                    "platform": str(_platform or "").lower(),
                    "league_id": str(_league_id), "season": str(_season),
                    **_recovered,
                }
                save_gotw_selection(_platform, _league_id, _season, _gotw_selection)
        _gotw_idx = _gotw_matchup_index(matchups, _gotw_selection)
    except Exception:
        logger.warning("recap gotw lookup failed", exc_info=True)
        _gotw_idx = None
    if _gotw_idx is not None:
        # A recovered pick carries the same chip as a cached one.
        badge_map.setdefault(_gotw_idx, []).insert(0, "GOTW")

    def matchup_result_row(m, matchup_index):
        w_team = team_name(m["winner"], m["w_rid"])
        l_team = team_name(m["loser"], m["l_rid"])
        tied = bool(m.get("tied"))
        result = "Tied" if tied else f"Won by {m['margin']:.2f}"
        margin_html = (result if tied
                       else f'<span class="recap-margin-pill">{result}</span>')
        if tied:
            scoreline = f"{m['w_pts']:.2f} <span>\u2013</span> {m['l_pts']:.2f}"
        else:
            scoreline = (f'<span class="recap-score-w">{m["w_pts"]:.2f}</span> '
                         f"<span>\u2013</span> "
                         f'<span class="recap-score-l">{m["l_pts"]:.2f}</span>')
        def team_block(owner, rid, name, points, side, winner=False, loser=False):
            ava = team_link(owner, rid, ava_img(owner, rid, 36))
            nm = team_link(owner, rid, name, extra_class="recap-team-name-link")
            handle = username_by_rid.get(str(rid)) or owner
            _rec = _record_by_rid.get(str(rid)) or ""
            _rec_html = (f' <span class="recap-team-record">· {_rec}</span>'
                         if _rec else "")
            return f"""<div class="recap-team recap-team--{side}{' recap-team--winner' if winner else ''}{' recap-team--loser' if loser else ''}">
              <div class="recap-team-identity">{ava}
                <div class="recap-team-copy"><div class="recap-team-name">{nm}</div>
                <div class="recap-team-manager">@{html.escape(handle)}{_rec_html}</div></div>
                <strong class="recap-team-score">{points:.2f}</strong></div>
              {top_performer_html(rid)}
            </div>"""
        view_mu = (f'<a class="recap-view-matchup" '
                   f'href="/{_platform}/{_season}/{_league_id}/weekly?week={selected_week}">'
                   f'View matchup <span aria-hidden="true">&rsaquo;</span></a>')
        _div_badge = ('<span class="div-badge">Div</span>'
                      if is_division_game(m.get("w_rid"), m.get("l_rid"), _recap_div_by_rid)
                      else "")
        _badges_html = ''.join('<span class="recap-badge-gotw">' + label + '</span>' if label.startswith("GOTW") else f'<span>{label}</span>' for label in badge_map.get(matchup_index, []))
        return f"""
<article class="recap-matchup-row">
  <div class="recap-matchup-badges">{_badges_html}{_div_badge}</div>
  <div class="recap-matchup-main">
    {team_block(m['winner'], m['w_rid'], w_team, m['w_pts'], 'left', winner=not tied)}
    <div class="recap-matchup-score"><div class="recap-matchup-scoreline">{scoreline}</div>
      <div class="recap-matchup-margin">{margin_html}</div>{view_mu}</div>
    <div class="recap-matchup-vs" aria-hidden="true"><span>VS</span></div>
    {team_block(m['loser'], m['l_rid'], l_team, m['l_pts'], 'right', loser=not tied)}
    <div class="recap-matchup-footer">
      <span class="recap-matchup-margin">{margin_html}</span>{view_mu}
    </div>
  </div>
</article>"""


    # ── Scoreboard: one card per game (mock board, 2026-12-23) ────────
    # Each game is its own card: badge, winner row bold with big points,
    # loser row muted, two proportional bars, and a foot with the margin
    # pill plus each side's top performer. A navy totals tile completes
    # the grid (1 slot, stretched across 2, or a full-width strip,
    # depending on how many games the week had).
    def _score_card(m, matchup_index):
        tied = bool(m.get("tied"))
        _badges = []
        if not generic and _viewer_rid and _viewer_rid in (
                m["w_rid"], m["l_rid"]):
            _badges.append('<span class="rcx-badge rcx-badge--sky">'
                           'Your game</span>')
        for _lbl in badge_map.get(matchup_index, []):
            if _lbl.startswith("GOTW"):
                _badges.append('<span class="rcx-badge">Game of the week</span>')
            elif _lbl == "Highest-Scoring Matchup":
                _badges.append('<span class="rcx-badge">Highest scoring</span>')
            else:
                _badges.append(f'<span class="rcx-badge">{html.escape(_lbl)}</span>')
        if is_division_game(m.get("w_rid"), m.get("l_rid"),
                            _recap_div_by_rid):
            _badges.append('<span class="rcx-badge">Div</span>')
        _w_top = (top_performers.get(str(m["w_rid"])) or [None])[0]
        _l_top = (top_performers.get(str(m["l_rid"])) or [None])[0]
        _foot_bits = []
        if _w_top:
            _foot_bits.append(
                f'Top: {html.escape(str(_w_top["name"]))} '
                f'{float(_w_top["pts"]):.1f}')
        if _l_top:
            _foot_bits.append(
                f'{html.escape(str(m["loser"]))} top: '
                f'{float(_l_top["pts"]):.1f}')
        _foot = " &middot; ".join(_foot_bits)
        _max_pts = max(m["w_pts"], m["l_pts"]) or 1.0
        _pill_cls = ""
        if blowout is not None and m is blowout:
            _pill_cls = " rcx-mpill--hot"
        elif closest is not None and m is closest:
            _pill_cls = " rcx-mpill--close"
        _margin = ("Tied" if tied else f'+{m["margin"]:.1f}')
        return (
            f'<div class="rcx-score{" rcx-score--mine" if _badges and "Your game" in _badges[0] else ""}">'
            + "".join(_badges)
            + f'<div class="rcx-score-row rcx-score-row--w">'
              f'<span class="rcx-score-name">{team_link(m["winner"], m["w_rid"])}</span>'
              f'<b class="rcx-score-pts">{m["w_pts"]:.1f}</b></div>'
            + f'<div class="rcx-score-row rcx-score-row--l">'
              f'<span class="rcx-score-name">{team_link(m["loser"], m["l_rid"])}</span>'
              f'<span class="rcx-score-pts">{m["l_pts"]:.1f}</span></div>'
            + f'<div class="rcx-score-bars">'
              f'<i style="width:{m["w_pts"] / _max_pts * 100:.0f}%"></i>'
              f'<i class="rcx-bar-b" style="width:{m["l_pts"] / _max_pts * 100:.0f}%"></i></div>'
            + f'<div class="rcx-score-foot"><span class="rcx-mpill{_pill_cls}">'
              f'{_margin}</span>'
              f'<small>{_foot}</small></div></div>')

    scoreboard_rows = "".join(
        _score_card(m, i) for i, m in enumerate(matchups))
    if matchups:
        _above_avg = int((scored_week_df["points"] > league_avg).sum()) \
            if scored_week_df is not None and len(scored_week_df) else 0
        _rem = len(matchups) % 3
        _tile_span = 1 if _rem == 2 else 2 if _rem == 1 else 3
        scoreboard_rows += (
            f'<div class="rcx-totals rcx-totals--{_tile_span}">'
            f'<div class="rcx-totals-label">Week totals</div>'
            f'<div class="rcx-totals-row"><span>Highest team</span>'
            f'<b>{team_link(high_row["owner"], str(high_row.get("roster_id", "")))} '
            f'{float(high_row["points"]):.1f}</b></div>'
            f'<div class="rcx-totals-row"><span>Lowest team</span>'
            f'<b>{team_link(low_row["owner"], str(low_row.get("roster_id", "")))} '
            f'{float(low_row["points"]):.1f}</b></div>'
            f'<div class="rcx-totals-row"><span>League average</span>'
            f'<b>{league_avg:.1f}</b></div>'
            f'<div class="rcx-totals-row"><span>Spread, high to low</span>'
            f'<b>{float(high_row["points"]) - float(low_row["points"]):.1f} pts</b></div>'
            f'<div class="rcx-totals-note">{_above_avg} of '
            f'{len(matchups) * 2} teams cleared the league average.</div>'
            f'</div>')
    scoreboard_html = f"""
<section class="recap-section recap-scoreboard-section recap-league-only">
<div class="rcx-sec-head"><div><div class="rcx-label">Scoreboard</div>
<h2>All {len(matchups)} finals</h2></div>
<span class="rcx-sec-note">Winner in bold &middot; margin + top scorer on each card</span></div>
<div class="rcx-scores">{scoreboard_rows}</div></section>"""
    if _is_playoff_week:
        # Playoff weeks: the bracket at the front of the page shows every
        # game and score, so the scoreboard section is dropped entirely
        # rather than restating it below the bracket.
        scoreboard_html = ""

    # ── Lineup efficiency ─────────────────────────────────────────────────
    def efficiency_team_row(row, rank=None):
        rid = row["rid"]
        rank_html = f'<span class="recap-eff-rank">{rank}</span>' if rank is not None else ""
        return f"""<div class="recap-eff-row">
          {rank_html}{ava_img("", rid, 34)}
          <div class="recap-eff-team"><div class="recap-eff-name">{team_link("", rid)}</div>
            <div class="recap-eff-detail">{row['actual']:.1f} / {row['optimal']:.1f} possible</div></div>
          <strong class="recap-eff-percent">{row['eff']:.0f}%</strong>
        </div>"""

    # One card, every team ranked (mock board, 2026-12-23): rank, team,
    # bar, percentage. The viewer's row is lit client-side via data-rid.
    if efficiency_rows:
        _eff_rows = []
        for _rank, _row in enumerate(efficiency_rows, 1):
            _eff_rows.append(
                f'<div class="rcx-eff-row" data-rid="{_row["rid"]}">'
                f'<span class="rcx-eff-rank">{_rank}.</span>'
                f'<span class="rcx-eff-name">'
                f'{team_link(team_by_rid.get(_row["rid"], ""), _row["rid"])}</span>'
                f'<span class="rcx-eff-bar"><i style="width:'
                f'{max(0.0, min(100.0, _row["eff"])):.0f}%"></i></span>'
                f'<b class="rcx-eff-pct">{_row["eff"]:.0f}%</b></div>')
        _eff_partial = ('<div class="recap-eff-partial" role="status">'
                        'Showing teams with complete historical data; '
                        'this is not a full-league ranking.</div>'
                        if efficiency_data.get("state") == "partial"
                        else "")
        efficiency_content = (
            "".join(_eff_rows)
            + '<div class="rcx-card-note">Efficiency = your score divided '
              'by your optimal lineup score.</div>' + _eff_partial)
    else:
        state = efficiency_data.get("state")
        unavailable = ("No completed week is available yet." if state == "no_completed_week" else
                       "Lineup data is temporarily loading. Please try again shortly." if state == "loading_failure" else
                       "Historical roster, score, or position data is incomplete for this week.")
        efficiency_content = ('<div class="recap-lineup-unavailable" '
                              f'role="status">{unavailable}</div>')
    efficiency_html = f"""
<section class="recap-section recap-efficiency">
  <div class="card rcx-card">
    <div class="rcx-card-head"><div class="rcx-label">Lineup Efficiency &middot; League</div>
    <h3>Who set it best</h3></div>
    {efficiency_content}
  </div>
</section>"""

    # ── Prior-week snapshot for movement + power ───────────────────────────
    # (standings_rows_data is computed above the scoreboard so matchup rows
    # can show records)
    prior_standings = []
    prior_power_teams = []
    if selected_week > 1:
        prior_ctx = build_standings_as_of_week(
            recap_ctx, selected_week - 1, include_team_stats=not _power_is_live)
        prior_standings = _standings_rows(prior_ctx)
        if _frozen_final and playoff_start - 2 >= 1:
            # Frozen table: movement is measured through the final
            # regular-season week, so the baseline is the week before
            # it, not the week before the playoff recap.
            prior_standings = _standings_rows(build_standings_as_of_week(
                recap_ctx, playoff_start - 2, include_team_stats=False))
        # Same split as the current week (like-for-like movement): when the
        # recap week is live, standings movement also baselines on the
        # blended list capped to last week; for a historical recap both
        # weeks read the performance PowerScore.
        prior_power_teams = _power_teams_for(prior_ctx)
    from dashboard_services.recap_calculations import scoped_rank_movement
    standings_movement = scoped_rank_movement(standings_rows_data, prior_standings)

    # ── Playoff Picture slide, computed here (it used to be built after
    # the standings): the Status column below reads its settled groups,
    # and the Playoff Picture section further down renders it. The
    # helper returns None outside the stretch window or before anything
    # settles, and the section renders nothing then.
    playoff_slide = None
    playoff_html = ""
    if not preview_mode:
        try:
            from dashboard_services.pages.history_page import (
                _weekly_wrapped_playoff_slide,
            )
            playoff_slide = _weekly_wrapped_playoff_slide(ctx, selected_week)
            playoff_html = _playoff_picture_section_html(playoff_slide)
        except Exception:
            playoff_slide, playoff_html = None, ""
    if selected_week >= playoff_start - 1:
        # From the bracket-set week on there is no race left to picture:
        # the Playoff Picture section is gone, replaced by the bracket
        # itself (the scenario helper already returns no slide in these
        # weeks; this keeps the contract explicit).
        playoff_html = ""

    # ── Status column: clinch / elimination / bracket state ────────────
    # Playoff weeks: state from the verified field and bracket results
    # (a recorded loss is out; a field team that skipped the first round
    # in the opening week has the bye). Regular season: the settled
    # groups from the Playoff Picture slide, mapped back to rosters by
    # team name. Nothing settled anywhere, no column (fail-closed).
    _status_by_rid: dict = {}
    if _playoff_field and selected_week >= playoff_start - 1:
        # Recorded bracket results only count once the playoffs have
        # actually started: at the bracket-set week the raw bracket can
        # already carry w/l fields, but no game has been played, so a
        # "loss" there must not mark anyone Out (the bracket renderer
        # applies the same as-of rule to its own strikes).
        _lost_rids = ({str(m.get("l")) for m in _bracket_matches
                       if isinstance(m, dict)
                       and m.get("l") is not None
                       and not isinstance(m.get("l"), dict)
                       and _round_settled(m.get("r"))}
                      if selected_week >= playoff_start else set())
        _round1_rids = {str(m.get(s)) for m in _bracket_matches
                        if isinstance(m, dict) and m.get("r") == 1
                        for s in ("t1", "t2") if m.get(s) is not None}
        for _s in standings_rows_data:
            _rid = _s["rid"]
            if _rid not in _playoff_field or _rid in _lost_rids:
                _status_by_rid[_rid] = ("out", "Out")
            elif selected_week <= playoff_start and _rid not in _round1_rids:
                _status_by_rid[_rid] = ("bye", "Bye")
            else:
                _status_by_rid[_rid] = ("in", "In")
    elif playoff_slide:
        _name_to_rid = {name: rid for rid, name in team_by_rid.items()}
        for _sec in playoff_slide.get("sections") or []:
            _title = str(_sec.get("title") or "").upper()
            if "BYE" in _title:
                _st = ("bye", "Bye")
            elif "CLINCH" in _title:
                _st = ("in", "Clinched")
            elif "ELIMINAT" in _title:
                _st = ("out", "Out")
            else:
                continue
            for _row in _sec.get("rows") or []:
                _rid = _name_to_rid.get(str(_row.get("n") or ""))
                if _rid:
                    _status_by_rid[_rid] = _st
    _status_active = bool(_status_by_rid)

    # Current streak per team (W/L run into this week), from the same
    # finalized scores the form card reads; frozen tables stop at the
    # end of the regular season.
    _streak_by_rid: dict = {}
    try:
        _streak_src = (fin_df[fin_df["week"] < playoff_start]
                       if _is_playoff_week else fin_df)
        _seqs: dict = {}
        for _, _r in _streak_src.sort_values("week").iterrows():
            _pa = _r.get("points_against")
            if _pa is None or (isinstance(_pa, float) and math.isnan(_pa)):
                continue
            _res = ("W" if float(_r["points"]) > float(_pa)
                    else "L" if float(_r["points"]) < float(_pa) else "T")
            _seqs.setdefault(str(_r.get("roster_id", "")), []).append(_res)
        for _rid, _seq in _seqs.items():
            if _seq:
                _last = _seq[-1]
                _run = 0
                for _x in reversed(_seq):
                    if _x == _last:
                        _run += 1
                    else:
                        break
                _streak_by_rid[_rid] = f"{_last}{_run}"
    except Exception:
        _streak_by_rid = {}

    def standing_row(rank, s):
        bar_pct = s["pf"] / max(r["pf"] for r in standings_rows_data) * 100 if standings_rows_data else 0
        lead = " lead" if rank == 1 else ""
        # Eliminated teams in the standings table itself are NOT dimmed
        # or struck through: the Standings page's own rows keep them at
        # full opacity, distinguished only by the grey Out status pill
        # below the Playoff line (mock spec, verified 2026-12-29). The
        # struck-through treatment stays on the Power Rankings card,
        # mirroring the playoff-odds table's eliminated rows.
        _out_cls = ""

        def _record_html(row):
            # The Standings page's own record template: one nowrap
            # st-record span with the division record as a muted
            # st-div-rec sub-span, so "10-4 (5-3)" never wraps
            # mid-record in the narrow W-L column.
            try:
                from utils.standings_divisions import format_record_html
                return format_record_html(
                    row["wins"], row["losses"], row["ties"],
                    row.get("div_record"))
            except Exception:
                return html.escape(str(row.get("record") or ""))

        _st = _status_by_rid.get(s["rid"])
        _status_html = ""
        if _status_active:
            _status_html = (f'<span class="rc-status rc-status--{_st[0]}">{_st[1]}</span>'
                            if _st else '<span class="rc-status"></span>')
        _streak = _streak_by_rid.get(str(s["rid"]), "")
        _streak_html = (f' <span class="rcx-streak rcx-streak--{_streak[0].lower()}">'
                        f'{_streak}</span>' if _streak else "")
        return f"""
<div class="st-row rcx-srow{_out_cls}" data-rid="{s['rid']}">
  <div class="st-rank{lead}">{rank}</div>
  <div class="st-main"><div class="st-name">{team_link(s['owner'], s['rid'])}{_streak_html}</div></div>
  <div class="st-wl">{_record_html(s)}</div>
  <div class="st-pf"><span class="st-pf-num">{s['pf']:,.0f}</span><span class="st-pfbar"><i style="width:{bar_pct:.0f}%;"></i></span></div>
  <div class="st-pa-num">{s.get('pa', 0.0):,.0f}</div>
  {_status_html}
</div>"""

    standing_parts, division_rank = [], {}
    last_div = object()
    # The standings Playoff line (pp-cut), mirroring the Power card: after
    # the last verified-field team, only for a single-table (no-division)
    # standings list and only when someone sits below the line.
    _cut_after_idx = None
    if _playoff_field and not division_info:
        _field_idx = [i for i, s in enumerate(standings_rows_data)
                      if s["rid"] in _playoff_field]
        if _field_idx and max(_field_idx) < len(standings_rows_data) - 1:
            _cut_after_idx = max(_field_idx)
    for _s_idx, s in enumerate(standings_rows_data):
        div = s.get("division")
        if div != last_div and div:
            standing_parts.append(f'<div class="st-division">{html.escape(division_names.get(div) or f"Division {div}")}</div>')
        peers = [x for x in standings_rows_data if x.get("division") == div] if div else standings_rows_data
        rank = peers.index(s) + 1
        division_rank[s["rid"]] = rank if div else None
        standing_parts.append(standing_row(rank, s))
        if _cut_after_idx is not None and _s_idx == _cut_after_idx:
            standing_parts.append("<div class='pp-cut'>Playoff line</div>")
        last_div = div
    standing_rows_html = "".join(standing_parts)
    if _frozen_final:
        _stand_label = "Final Standings &middot; Regular season, frozen"
        _stand_title = "Final standings &middot; seeds locked"
    else:
        _stand_label = f"Standings &middot; After Week {selected_week}"
        _stand_title = f"Full table, all {len(standings_rows_data)} teams"
    _stand_thead = ('<div class="rcx-thead rcx-srow"><span>#</span>'
                    '<span>Team</span><span class="rcx-th-r">W-L</span>'
                    '<span class="rcx-th-r">PF</span>'
                    '<span class="rcx-th-r rcx-th-pa">PA</span>'
                    + ('<span class="rcx-th-r">Status</span>'
                       if _status_active else '') + '</div>')
    standings_html = f"""
<div class="card recap-rank-card rcx-rank-card">
  <div class="rcx-card-head"><div class="rcx-label">{_stand_label}</div>
  <h3>{_stand_title}</h3></div>
  {_stand_thead}
  {standing_rows_html}
</div>"""

    power_teams = _power_teams_for(historical_ctx)
    prior_power_rank = {str(p.get("roster_id")): i for i, p in enumerate(prior_power_teams, 1)}
    power_deltas = {
        i: prior_power_rank.get(str(p.get("roster_id")), i) - i
        for i, p in enumerate(power_teams, 1)
        if str(p.get("roster_id")) in prior_power_rank
    }
    # This week's points per team, for the power rows' sub line.
    _week_pts_by_rid: dict = {}
    try:
        _wk = fin_df[fin_df["week"] == selected_week]
        for _, _r in _wk.iterrows():
            _week_pts_by_rid[str(_r.get("roster_id", ""))] = float(_r["points"])
    except Exception:
        _week_pts_by_rid = {}
    _power_idx_max = 0.0
    for _p in power_teams:
        _sc = _p.get("power_score")
        if _sc is not None:
            try:
                _power_idx_max = max(_power_idx_max, float(power_index(_sc)))
            except Exception:
                pass
    power_rows = []
    for i, p in enumerate(power_teams, 1):
        rid = str(p.get("roster_id") or "")
        p["power_rank"] = i
        score = p.get("power_score")
        # Display-only: the z prints as the 0-100 Power Index so the recap
        # reads the same as the standings card for the same week. The
        # power_score value itself stays the z (movement, AI team context).
        _idx = None
        try:
            _idx = float(power_index(score)) if score is not None else None
        except Exception:
            _idx = None
        _bar_pct = (_idx / _power_idx_max * 100) if _idx and _power_idx_max > 0 else 0
        delta = power_deltas.get(i)
        move = (f"<span class='st-movement {'up' if delta > 0 else 'down'}'>{'↑' if delta > 0 else '↓'}{abs(delta)}</span>"
                if delta else ("<span class='st-movement flat'>—</span>" if prior_power_teams else ""))
        # No eliminated strike in this card: the Standings page's power
        # rankings carry no strike for out teams, and the recap's own
        # Standings card dropped it on Kaedon's ruling (2026-12-29), so
        # the pair reads one way. The Playoff line below still marks
        # the field cut. (The bracket's loser strike is a different,
        # shared treatment and stays.)
        _wk_pts = _week_pts_by_rid.get(rid)
        _sub = f'{_wk_pts:.1f} this week' if _wk_pts is not None else ""
        power_rows.append(
            f'<div class="st-row rcx-prow" data-rid="{rid}">'
            f'<div class="st-rank{(" lead" if i == 1 else "")}">{i}</div>'
            f'<div class="st-main"><div class="st-name">{team_link(team_by_rid.get(rid, ""), rid)}</div>'
            f'<div class="rcx-psub">{_sub}</div></div>'
            f'<div class="st-pfbar-cell"><span class="st-pfbar"><i style="width:{_bar_pct:.0f}%;"></i></span></div>'
            f'{move}</div>')
    if _playoff_field:
        # The production Playoff line (pp-cut) after the last field team
        # in power order. No line when the whole league is in the field.
        _field_ranks = [i for i, p in enumerate(power_teams, 1)
                        if str(p.get("roster_id") or "") in _playoff_field]
        if _field_ranks and max(_field_ranks) < len(power_rows):
            power_rows.insert(max(_field_ranks),
                              "<div class='pp-cut'>Playoff line</div>")
    if _frozen_final:
        _pow_label = "Power Rankings &middot; Final regular-season edition"
        _pow_title = f"Final edition, all {len(power_teams)}"
    else:
        _pow_label = f"Power Rankings &middot; Week {selected_week}"
        _pow_title = f"All {len(power_teams)}, with movement"
    power_html = (f'<div class="card recap-rank-card rcx-rank-card">'
                  f'<div class="rcx-card-head"><div class="rcx-label">{_pow_label}</div>'
                  f'<h3>{_pow_title}</h3></div>'
                  f'<div class="rcx-thead rcx-prow"><span>#</span><span>Team</span>'
                  f'<span>Form</span><span class="rcx-th-r">Move</span></div>'
                  + "".join(power_rows) + '</div>')
    _through_label = (f"Through Week {selected_week} · Final standings"
                      if _frozen_final else f"Through Week {selected_week}")
    _rank_stack_cls = " rcx-rank-stacked" if _is_playoff_week else ""
    standings_html = (f'<div class="recap-rank-grid{_rank_stack_cls}">'
                      f'{standings_html}{power_html}</div>')

    power_by_rid = {str(p.get("roster_id")): p for p in power_teams}
    recap_team_context = {}
    for overall_rank, s in enumerate(sorted(standings_rows_data, key=lambda x: (-x["wins"], -x["pf"])), 1):
        rid, power = s["rid"], power_by_rid.get(s["rid"], {})
        item = {"standing_rank": overall_rank, "division_rank": division_rank.get(rid),
                "division_name": division_names.get(s.get("division")), "points_for": round(s["pf"], 1)}
        if power:
            item.update(power_rank=power.get("power_rank"), power_score=power.get("power_score"))
        recap_team_context[rid] = {k: v for k, v in item.items() if v is not None}

    # (The Playoff Picture slide and its section HTML are built above the
    # standings now: the Status column reads the same settled groups.)

    # ── AI weekly storyline column + next-week game-of-the-week ────────────
    if preview_mode:
        from dashboard_services.ai.weekly_recap import get_weekly_ai_recap_preview
        ai_column_html, next_week_html = get_weekly_ai_recap_preview()
    elif generic:
        # The premium AI column is account-gated, so it never enters the
        # cached generic body. A slot renders here instead and the client
        # fills it from /api/recap-ai-column (see the generic slot override
        # below and the client script appended to the body).
        ai_column_html, next_week_html = "", ""
    else:
        # Build a next-week preview only when this recap is for the latest
        # finalized week overall (so the "upcoming" game is genuinely upcoming and
        # its availability is current), and that next week isn't already played.
        next_week = selected_week + 1
        next_week_ctx = None
        from dashboard_services.recap_calculations import upcoming_week_applicable
        if upcoming_week_applicable(selected_week, available_weeks):
            next_week_ctx = _build_next_week_ctx(
                ctx, next_week, playoff_start, _league_id, _season, _platform, team_by_rid,
            )

        from dashboard_services.ai.weekly_recap import get_weekly_ai_recap, get_weekly_ai_recap_teaser
        # The premium verdict must be a pure function of the snapshot:
        # the shared viewer body is cached under a digest of it, so when
        # the snapshot carries the account id (the recap section APIs
        # always capture it) the gate judges THAT account -- never the
        # live session of whoever happens to build first, whose account
        # the cache key does not capture. Snapshots without the key
        # (direct callers) keep the gate's session read.
        _prem_kwargs = {}
        if "account_id" in _snap:
            _prem_kwargs["account_id"] = _snap.get("account_id")
        _has_prem = has_premium_for_viewer(
            _snap.get("viewer_username"), _snap.get("viewer_user_id"),
            _league_id, _platform, _season,
            **_prem_kwargs,
        )
        if not _has_prem:
            ai_column_html, next_week_html = get_weekly_ai_recap_teaser()
        else:
            ai_column_html, next_week_html = get_weekly_ai_recap(
                df_weekly=df_weekly,
                matchups_by_week=ctx.get("matchups_by_week") or {},
                selected_week=selected_week,
                team_by_rid=team_by_rid,
                league=league,
                league_id=ctx.get("league_id") or "",
                season=ctx.get("season") or "",
                next_week_ctx=next_week_ctx,
                team_context=recap_team_context,
                platform=_platform,
                division_by_rid=division_by_rid,
                division_names=division_names,
            )

    # ── Bench Gems + Missed Opportunities card (mock board) ───────────
    # League-wide, visual: gems as ranked rows with a bar vs the top
    # gem; misses as Started -> Benched swap diagrams with the gain in
    # its own column and a Cost the Win flag where the swap flips the
    # result. Built from the shared analysis computed above. The card
    # hides in playoff weeks (the bracket is the story); the viewer
    # banner from the shared builder is preserved for viewer builds.
    benchmiss_html = ""
    if preview_mode:
        benchmiss_html = _mock_lineup_analysis_html(team_names)
    else:
        _banner_html = ""
        if not generic and _viewer_rid:
            try:
                _old_lineup = _build_lineup_analysis_html(
                    ctx.get("matchups_by_week") or {},
                    selected_week,
                    team_by_rid,
                    owner_avatar,
                    ctx.get("roster_positions") or [],
                    _viewer_rid,
                )
                _banner_html = _old_lineup.split(
                    "<div class='card recap-lineup-card'>")[0]
            except Exception:
                _banner_html = ""
        _card_html = ""
        if not _is_playoff_week:
            if _analysis.get("available"):
                _gems = _analysis.get("bench_gems") or []
                _missed = _analysis.get("missed_opportunities") or []
                _under = _analysis.get("underperformers") or []
                _parts = []
                if _gems:
                    _top_gem = max(float(_p["pts"]) for _p in _gems)
                    _gem_rows = []
                    for _rank, _p in enumerate(_gems, 1):
                        _meta = " &middot; ".join(
                            b for b in (str(_p.get("pos") or ""),
                                        str(_p.get("nfl") or "")) if b)
                        _pct = (float(_p["pts"]) / _top_gem * 100) \
                            if _top_gem > 0 else 0
                        _gem_rows.append(
                            f'<div class="rcx-vgem">'
                            f'<span class="rcx-vgem-rk">{_rank}</span>'
                            f'<div class="rcx-vgem-main">'
                            f'<div class="rcx-vgem-top">'
                            f'<span class="rcx-vgem-name">'
                            f'{player_span(_p.get("name"), _p.get("pid"))}</span>'
                            f'<span class="rcx-vgem-meta">{_meta}</span></div>'
                            f'<div class="rcx-vgem-bar"><i style="width:'
                            f'{_pct:.0f}%"></i></div>'
                            f'<div class="rcx-vgem-mgr">'
                            f'{team_link(str(_p.get("team") or ""), str(_p.get("rid") or ""))}</div>'
                            f'</div>'
                            f'<span class="rcx-vgem-pts">'
                            f'{float(_p["pts"]):.1f}</span></div>')
                    _parts.append(
                        '<div class="rcx-label">Bench Gems</div>'
                        f'<h3>{_top_gem:.1f} on a bench</h3>'
                        '<div class="rcx-vgem-grid">'
                        + "".join(_gem_rows) + '</div>')
                if _missed:
                    _miss_rows = []
                    for _item in _missed[:5]:
                        _mrid = str(_item.get("rid") or "")
                        _game = next(
                            (m for m in matchups
                             if _mrid in (m["w_rid"], m["l_rid"])), None)
                        _cost = ""
                        if _game is not None and _game["l_rid"] == _mrid \
                                and float(_item["gap"]) > _game["margin"]:
                            _cost = (' <span class="rcx-costpill">'
                                     'Cost the Win</span>')
                        _head = (
                            f'<div class="rcx-vmiss-head">'
                            f'<span class="rcx-vmiss-mgr">'
                            f'{team_link(str(_item.get("team") or ""), _mrid)}</span>'
                            f'{_cost}</div>')
                        _rot_in = _item.get("rotation_in") or [_item["bench_player"]]
                        _rot_out = _item.get("rotation_out") or [_item["starter"]]
                        if len(_rot_in) > 1 or len(_rot_out) > 1 or not _rot_out:
                            _ins = ", ".join(
                                str(_p.get("name") or "Bench player")
                                for _p in _rot_in)
                            _miss_rows.append(
                                f'<div class="rcx-vmiss">{_head}'
                                f'<div class="rcx-vmiss-note">Best legal '
                                f'hindsight lineup: {html.escape(_ins)} in '
                                f'(+{float(_item["gap"]):.1f}).</div></div>')
                            continue

                        def _chip(_p, _label, _tone):
                            _slot = str(_p.get("slot") or _p.get("pos")
                                        or "")
                            return (
                                f'<div class="rcx-chip rcx-chip--{_tone}">'
                                f'<div class="rcx-chip-main">'
                                f'<span class="rcx-chip-name">'
                                f'{player_span(_p.get("name"), _p.get("pid"))}</span>'
                                f'<span class="rcx-chip-sub">{_label} '
                                f'&middot; {html.escape(_slot)}</span></div>'
                                f'<span class="rcx-chip-pts">'
                                f'{float(_p["pts"]):.1f}</span></div>')

                        _miss_rows.append(
                            f'<div class="rcx-vmiss">{_head}'
                            f'<div class="rcx-vmiss-swap">'
                            + _chip(_item["starter"], "Started", "started")
                            + '<span class="rcx-swap-arrow" '
                              'aria-hidden="true">&rarr;</span>'
                            + _chip(_item["bench_player"], "Benched",
                                    "benched")
                            + f'<span class="rcx-vmiss-gain">'
                              f'+{float(_item["gap"]):.1f}</span>'
                            + '</div></div>')
                    _parts.append(
                        '<div class="rcx-label rcx-label--miss">'
                        'Missed Opportunities</div>'
                        + "".join(_miss_rows))
                if _under:
                    _under_rows = []
                    for _p in _under[:4]:
                        _meta = " &middot; ".join(
                            b for b in (str(_p.get("pos") or ""),
                                        str(_p.get("nfl") or "")) if b)
                        _under_rows.append(
                            f'<div class="rcx-vgem">'
                            f'<span class="rcx-vgem-rk"></span>'
                            f'<div class="rcx-vgem-main">'
                            f'<div class="rcx-vgem-top">'
                            f'<span class="rcx-vgem-name">'
                            f'{player_span(_p.get("name"), _p.get("pid"))}</span>'
                            f'<span class="rcx-vgem-meta">{_meta}</span></div>'
                            f'<div class="rcx-vgem-mgr">'
                            f'{team_link(str(_p.get("team") or ""), str(_p.get("rid") or ""))}</div>'
                            f'</div>'
                            f'<span class="rcx-vgem-pts">'
                            f'{float(_p["pts"]):.1f}</span></div>')
                    _parts.append(
                        '<div class="rcx-label rcx-label--miss">'
                        + html.escape(str(_analysis.get("under_title")
                                          or "Lowest-scoring starters"))
                        + '</div><div class="rcx-vgem-grid">'
                        + "".join(_under_rows) + '</div>')
                if _parts:
                    _card_html = ('<div class="card rcx-card '
                                  'rcx-benchmiss">'
                                  + "".join(_parts) + '</div>')
            else:
                _card_html = ('<div class="card recap-lineup-unavailable" '
                              'role="status">Historical lineup data is '
                              'unavailable for this week.</div>')
        benchmiss_html = _banner_html + _card_html

    preview_banner = ""
    if preview_mode:
        preview_banner = """
<div class="recap-preview-watermark" style="position:relative;margin-bottom:16px;">
  <div style="display:flex;align-items:center;gap:10px;padding:12px 16px;
              border:1px solid var(--accent);border-radius:8px;background:rgba(56,189,248,0.08);">
    <span style="font-size:18px;color:var(--accent);"><i class="fa-solid fa-eye"></i></span>
    <div style="font-size:13px;color:var(--text);">
      <strong>Preview week</strong> -- this is sample data, not your league’s results.
      Your real weekly recap will appear here after Week 1 completes.
    </div>
  </div>
  <div aria-hidden="true" style="pointer-events:none;position:absolute;inset:0;overflow:hidden;border-radius:8px;">
    <div style="position:absolute;top:50%;left:-10%;right:-10%;transform:rotate(-12deg);
                text-align:center;font-size:28px;font-weight:800;letter-spacing:.18em;
                color:rgba(18,45,75,0.18);text-transform:uppercase;">SAMPLE</div>
  </div>
</div>"""

    # ── Injury report ──────────────────────────────────────────────────────
    # build_injury_report is a CURRENT snapshot, so it only reads as this
    # week's news on the latest recap; older weeks omit the section rather
    # than dress today's statuses up as that week's. Within the section,
    # _notable_injuries keeps only players who started the recap week --
    # the newly injured -- not the full standing injury list.
    injuries_html = ""
    if not preview_mode and selected_week == available_weeks[-1]:
        try:
            ensure_injury_bits(ctx)
            notable_injuries = _notable_injuries(
                ctx.get("injury_df"), starter_pids,
                starter_pts=_starter_points_by_pid(normalized_matchups))
        except Exception as exc:
            logger.warning("weekly recap injuries failed league=%s season=%s week=%s: %s",
                           ctx.get("league_id"), ctx.get("season"), selected_week, exc)
            notable_injuries = []
        if notable_injuries:
            inj_rows = []
            for inj in notable_injuries:
                accent = ("var(--loss)" if inj["status"] in ("OUT", "IR", "PUP", "NFI")
                          else "var(--warning)")
                team_html = team_link(inj["team"], inj.get("rid"))
                _sub_bits = [b for b in (inj["pos"], inj["nfl"]) if b]
                _sub_html = html.escape(" &middot; ".join(_sub_bits))
                if _sub_html:
                    _sub_html += '<span aria-hidden="true"> &middot; </span>'
                _sub_html += (f'<span class="rc-inj-team">Roster: '
                              f'{team_html}</span>')
                if inj["body"]:
                    _sub_html += (f'<span aria-hidden="true"> &middot; </span>'
                                  f'<span class="rc-inj-detail">'
                                  f'{html.escape(inj["body"])}</span>')
                _initials = "".join(
                    _w[0] for _w in str(inj["player"]).split()[:2]
                    if _w).upper()
                inj_rows.append(f"""
    <div class="rc-inj-row">
      <span class="rcx-inj-ava" aria-hidden="true">{html.escape(_initials)}</span>
      <div class="rc-inj-main">
        <div class="rc-inj-top">
          <div class="rc-inj-name">{player_span(inj["player"], inj["pid"])}</div>
          <span class="rc-inj-status" style="--rc-inj:{accent};">{html.escape(inj["status"])}</span>
        </div>
        <div class="rc-inj-sub">{_sub_html}</div>
      </div>
    </div>""")
            injuries_html = (
                f'<section class="recap-section recap-injuries">'
                f'<div class="card rcx-card"><div class="rcx-card-head">'
                f'<div class="rcx-label">Injury Report &middot; League</div>'
                f'<h3>Who is banged up</h3></div>'
                f'<div class="rc-inj-card">{"".join(inj_rows)}</div>'
                f'</div></section>'
            )

    # ── League activity: this week's trades & waiver adds ─────────────────
    # Generic (cached) bodies never pay the deferred transactions sweep
    # inline: the section renders as a pending slot and the client fills it
    # from /api/recap-activity after the bounded background fill lands.
    activity_html = ""
    if not preview_mode and not generic and not defer_activity:
        try:
            ensure_activity_bits(ctx)
            recent_activity = _recent_activity(ctx.get("activity_df"), selected_week)
        except Exception as exc:
            logger.warning("weekly recap activity failed league=%s season=%s week=%s: %s",
                           ctx.get("league_id"), ctx.get("season"), selected_week, exc)
            recent_activity = []

        def act_ts_label(ts) -> str:
            try:
                from datetime import timezone as _tz_utc
                from zoneinfo import ZoneInfo
                t = ts
                if getattr(t, "tzinfo", None) is None:
                    t = t.replace(tzinfo=_tz_utc.utc)
                t = t.astimezone(ZoneInfo("America/New_York"))
                return f"{t.strftime('%a')} {t.hour % 12 or 12}:{t.minute:02d} {t.strftime('%p')}"
            except Exception:
                return ""

        def act_asset(p) -> str:
            meta = " · ".join(b for b in (str(p.get("pos") or ""), str(p.get("team") or "")) if b)
            meta_html = f'<span class="rc-act-meta">{html.escape(meta)}</span>' if meta else ""
            return (f'<span class="rc-act-asset">{player_span(p.get("name"), p.get("pid"))}'
                    f'{meta_html}</span>')

        def act_pick_label(dp, receiver_rid) -> str:
            yr, rnd = dp.get("season"), dp.get("round")
            label = f"{yr} Rd {rnd} pick" if yr and rnd else "Draft pick"
            orig = str(dp.get("roster_id") or "")
            via_html = ""
            if orig and orig != str(receiver_rid):
                via_html = (f" via {team_link('', orig)}" if team_by_rid.get(orig)
                            else " via another team")
            return f'<span class="rc-act-asset">{html.escape(label)}{via_html}</span>'

        # Waiver impact: what an added player actually did for the team
        # that added him in this week's (historical) lineup: started and
        # scored, or scored from the bench. Keyed by (rid, pid) off the
        # acquiring team's own side, so a player who started the week for
        # his previous team is never credited here. Unknown stays unsaid.
        _started_pts: dict = {}
        _bench_pts: dict = {}
        for _m in normalized_matchups:
            for _side in (_m.get("left") or {}, _m.get("right") or {}):
                if _side.get("lineup_is_historical") is not True:
                    continue
                _srid = str(_side.get("roster_id") or "")
                for _p in _side.get("starters") or []:
                    if _p and _p.get("pid") is not None and isinstance(_p.get("pts"), (int, float)):
                        _started_pts[(_srid, str(_p["pid"]))] = float(_p["pts"])
                for _p in _side.get("bench") or []:
                    if _p and _p.get("pid") is not None and isinstance(_p.get("pts"), (int, float)):
                        _bench_pts[(_srid, str(_p["pid"]))] = float(_p["pts"])

        def act_impact(rid, p) -> str:
            _key = (str(rid or ""), str(p.get("pid") or ""))
            if _key in _started_pts:
                return (f'<span class="rc-act-impact">Started &middot; scored '
                        f'{_started_pts[_key]:.1f}</span>')
            if _key in _bench_pts:
                return (f'<span class="rc-act-impact">Scored {_bench_pts[_key]:.1f} '
                        f'from the bench</span>')
            return ""

        def act_asset_row(p) -> str:
            _pos = str(p.get("pos") or "")
            _meta = " &middot; ".join(
                b for b in (str(p.get("team") or ""), _pos) if b)
            _badge = (f'<span class="pos-badge {_pos}">{html.escape(_pos)}</span>'
                      if _pos else "")
            return (f'<div class="rcx-asset"><div class="rcx-asset-main">'
                    f'<span class="rcx-asset-name">'
                    f'{player_span(p.get("name"), p.get("pid"))}</span>'
                    f'<span class="rcx-asset-meta">{_meta}</span></div>'
                    f'{_badge}</div>')

        def act_pick_row(dp, receiver_rid) -> str:
            yr, rnd = dp.get("season"), dp.get("round")
            label = f"{yr} Rd {rnd} pick" if yr and rnd else "Draft pick"
            orig = str(dp.get("roster_id") or "")
            via = ""
            if orig and orig != str(receiver_rid):
                via = (f" via {team_link('', orig)}" if team_by_rid.get(orig)
                       else " via another team")
            return (f'<div class="rcx-asset"><div class="rcx-asset-main">'
                    f'<span class="rcx-asset-name">{html.escape(label)}</span>'
                    f'<span class="rcx-asset-meta">{via}</span></div></div>')

        act_items = []
        for row in recent_activity:
            data = row["data"] if isinstance(row.get("data"), dict) else {}
            ts_label = act_ts_label(row.get("ts"))
            ts_html = f'<span class="rc-act-ts">{html.escape(ts_label)}</span>' if ts_label else ""
            if row["kind"] == "trade":
                picks = data.get("draft_picks") or []
                sides = []
                _team_names = []
                for tm in data.get("teams") or []:
                    rid = tm.get("roster_id")
                    _team_names.append(str(tm.get("name") or ""))
                    gets = [act_asset_row(p) for p in tm.get("gets") or []]
                    gets += [act_pick_row(dp, rid) for dp in picks
                             if str(dp.get("owner_id") or "") == str(rid)]
                    gets_html = "".join(gets) if gets else '<span class="rc-act-meta">Nothing</span>'
                    sides.append(
                        f'<div class="rcx-trade-col"><h5>'
                        f'{team_link(str(tm.get("name") or ""), rid)} receives</h5>'
                        f'{gets_html}</div>')
                if sides:
                    _versus = ' <span aria-hidden="true">&harr;</span> '.join(
                        html.escape(_n) for _n in _team_names if _n)
                    act_items.append(
                        f'<div class="rc-act-item rcx-trade">'
                        f'<div class="rcx-trade-head">'
                        f'<span class="rc-act-kind rc-act-kind--trade">Trade</span>'
                        f'<span class="rcx-trade-teams">{_versus}</span>'
                        f'{ts_html}</div>'
                        f'<div class="rcx-trade-cols">{"".join(sides)}</div></div>')
            elif row["kind"] == "waiver":
                for p in data.get("adds") or []:
                    _meta = " &middot; ".join(
                        b for b in (str(p.get("team") or ""),
                                    str(p.get("pos") or "")) if b)
                    _impact = act_impact(data.get("rid"), p)
                    _impact_html = (f'<div class="rcx-waiver-impact">'
                                    f'{_impact}</div>' if _impact else "")
                    act_items.append(
                        f'<div class="rc-act-item rcx-waiver">'
                        f'<span class="rc-act-kind rc-act-kind--waiver">Add</span>'
                        f'<div class="rcx-waiver-main">'
                        f'<div class="rcx-waiver-line">'
                        f'{team_link(str(data.get("name") or ""), data.get("rid"))} '
                        f'added {player_span(p.get("name"), p.get("pid"))}</div>'
                        f'<div class="rcx-waiver-meta">{_meta}'
                        f'{" &middot; " if _meta else ""}{html.escape(ts_label)}</div>'
                        f'{_impact_html}</div></div>')
            elif row["kind"] == "injury":
                pl = data.get("player") or {}
                pname = str(pl.get("name") or "Unknown player")
                pmeta = " ".join(x for x in (pl.get("pos"), pl.get("team")) if x)
                pmeta_html = f' <span class="rc-act-meta">{html.escape(pmeta)}</span>' if pmeta else ""
                status = str(data.get("status") or "").strip()
                body = str(data.get("body") or "").strip()
                detail = f" ({html.escape(body)})" if body else ""
                inj_rid = data.get("rid") or next(
                    (r for r, n in team_by_rid.items()
                     if n == str(data.get("team_name") or "")), "")
                act_items.append(
                    f'<div class="rc-act-item"><div class="rc-act-head">'
                    f'<span class="rc-act-kind rc-act-kind--injury">Injury</span>{ts_html}</div>'
                    f'<div class="rc-act-line"><span class="rc-act-team-inline">'
                    f'{team_link(str(data.get("team_name") or ""), inj_rid)}</span> '
                    f'{player_span(pname, pl.get("pid"))}{pmeta_html} listed '
                    f'<strong>{html.escape(status)}</strong>{detail}</div></div>')
        if act_items:
            activity_html = (
                f'<section class="recap-section recap-activity">'
                f'<div class="card rcx-card"><div class="rcx-card-head">'
                f'<div class="rcx-label">League Activity &middot; With player names</div>'
                f'<h3>Trades and moves this week</h3></div>'
                f'<div class="rc-act-card">{"".join(act_items)}</div>'
                f'</div></section>'
            )

    # ── Deterministic GOTW card for Up Next: the Wrapped GOTW slide's
    # furniture (stakes, watch, form strip, season series, and — when the
    # AI next-week card is absent — the duel, win-% split and projected
    # scoreline) for the same matchup the AI card previews. Generic
    # bodies skip it here: their Up Next slot is filled from the
    # per-viewer section API, whose viewer build includes this card.
    gotw_card_html = ""
    if not preview_mode and not generic:
        try:
            from dashboard_services.recap_calculations import upcoming_week_applicable
            if upcoming_week_applicable(selected_week, available_weeks):
                from dashboard_services.pages.history_page import (
                    _weekly_wrapped_gotw_slide,
                )
                _seeds_for_gotw = {
                    rid: item.get("standing_rank")
                    for rid, item in recap_team_context.items()
                    if item.get("standing_rank")}
                _gotw_slide = _weekly_wrapped_gotw_slide(
                    ctx, selected_week, _season,
                    playoff_slide=playoff_slide, seeds=_seeds_for_gotw)
                gotw_card_html = _gotw_card_html(
                    _gotw_slide, full=not next_week_html)
        except Exception:
            gotw_card_html = ""

    story_html = (f'<section class="recap-section recap-story">'
                  f'<div class="card rcx-card rcx-story-card">'
                  f'<div class="rcx-card-head"><div class="rcx-label">Weekly Story &middot; League</div>'
                  f'<h3>What Week {selected_week} actually decided</h3></div>'
                  f'{ai_column_html}</div></section>') if ai_column_html else ""
    up_next_html = ""
    weekly_url = f"/{_platform}/{_season}/{_league_id}/weekly?week={selected_week + 1}"
    if next_week_html:
        up_next_html = (f'<section class="recap-section recap-up-next"><div class="recap-section-heading">'
                        f'<h2>Up Next — Week {selected_week + 1}</h2></div>{gotw_card_html}{next_week_html}'
                        f'<a class="recap-next-link" href="{weekly_url}">View matchup</a></section>')
    elif gotw_card_html:
        up_next_html = (f'<section class="recap-section recap-up-next"><div class="recap-section-heading">'
                        f'<h2>Up Next — Week {selected_week + 1}</h2></div>{gotw_card_html}'
                        f'<a class="recap-next-link" href="{weekly_url}">View matchup</a></section>')
    elif not preview_mode and selected_week < available_weeks[-1]:
        up_next_html = (f'<section class="recap-section recap-up-next"><div class="recap-section-heading">'
                        f'<h2>Up Next — Week {selected_week + 1}</h2></div><div class="card recap-next-history">'
                        f'This is a historical recap. <a href="{weekly_url}">View Week {selected_week + 1} matchups</a>.'
                        f'</div></section>')
    elif not preview_mode and selected_week >= playoff_start + 2 and history_url:
        up_next_html = (f'<section class="recap-section recap-up-next"><div class="recap-section-heading">'
                        f'<h2>Season Complete</h2></div><div class="card recap-next-history">'
                        f'<a href="{history_url}">Open season history and recap</a>.</div></section>')

    # Up Next keeps its shipped content (Game of the Week + next-week
    # matchup, or the historical / season-complete fallbacks) under the
    # board's card head (mock board, 2026-12-23).
    if up_next_html:
        up_next_html = re.sub(
            r'<div class="recap-section-heading"><h2>(?:Up Next[^<]*|Season Complete)</h2></div>',
            ('<div class="rcx-card-head"><div class="rcx-label">Up Next &middot; League</div>'
             f'<h3>Week {selected_week + 1} at a glance</h3></div>'),
            up_next_html, count=1)
        up_next_html = up_next_html.replace(
            '<section class="recap-section recap-up-next">',
            '<section class="recap-section recap-up-next"><div class="card rcx-card">', 1)
        up_next_html = up_next_html.replace(
            '</section>', '</div></section>', 1)

    if generic and not preview_mode:
        # Slots the client fills per viewer (see the script appended below):
        # the activity section, the premium AI story column, and Up Next.
        activity_html = (
            '<section class="recap-section recap-activity" data-recap-activity-slot>'
            '<div class="card rcx-card"><div class="rcx-card-head">'
            '<div class="rcx-label">League Activity &middot; With player names</div>'
            '<h3>Trades and moves this week</h3></div>'
            '<div style="padding:14px 16px;color:var(--text-muted);'
            'font-size:13px;">Loading league activity...</div>'
            '</div></section>'
        )
        story_html = (
            '<section class="recap-section recap-story" data-recap-ai-slot>'
            f'<div class="card rcx-card rcx-story-card"><div class="rcx-card-head">'
            '<div class="rcx-label">Weekly Story &middot; League</div>'
            f'<h3>What Week {selected_week} actually decided</h3></div>'
            '<div style="padding:14px 16px;color:var(--text-muted);'
            'font-size:13px;">Loading analysis...</div></div></section>'
        )
        up_next_html = '<div data-recap-upnext-slot></div>'

    # ── Rail cards from existing systems (latest week only: both read
    # current-state data, so a historical recap never dresses today's
    # odds or form up as that week's). Playoff Odds comes from the
    # site's odds sim (warm cache only: a cold sim never blocks or
    # fabricates, the card simply does not render); once the playoffs
    # start it switches to Title Odds from the championship sim, with
    # eliminated teams at 0. Last 3 Form reads the same finalized
    # weekly scores the rest of the page uses.
    odds_html = ""
    form_html = ""
    # The viewer's own odds / form entries, captured while the rail cards
    # are built so the My Team view (below) can carry the same numbers
    # without re-running the sims. Viewer builds only; the generic body
    # never sees them.
    _viewer_odds = None
    _viewer_form = None
    if not preview_mode and available_weeks and selected_week == available_weeks[-1]:
        try:
            _form_src = fin_df[fin_df["week"] < playoff_start] if _is_playoff_week else fin_df
            _form_weeks = sorted(_form_src["week"].unique().tolist())[-3:]
            if _form_weeks:
                _recent = _form_src[_form_src["week"].isin(_form_weeks)]
                _avgs = (_recent.groupby("roster_id")["points"].mean()
                         .sort_values(ascending=False))
                _results_by_rid: dict = {}
                _hist = _form_src[_form_src["week"] <= max(_form_weeks)].sort_values("week")
                for _, _r in _hist.iterrows():
                    _pa = _r.get("points_against")
                    if _pa is None or (isinstance(_pa, float) and math.isnan(_pa)):
                        continue
                    _res = ("W" if float(_r["points"]) > float(_pa)
                            else "L" if float(_r["points"]) < float(_pa) else "T")
                    _results_by_rid.setdefault(str(_r.get("roster_id", "")), []).append(_res)
                # Last-3 per-team score lists, for the mini bars.
                _form_scores: dict = {}
                _form_src_sorted = _form_src.sort_values("week")
                for _, _r in _form_src_sorted[
                        _form_src_sorted["week"].isin(_form_weeks)].iterrows():
                    _form_scores.setdefault(
                        str(_r.get("roster_id", "")), []).append(
                            float(_r["points"]))
                _form_max = max(
                    (max(_v) for _v in _form_scores.values() if _v),
                    default=0.0)
                _ctx_rank = {rid: item.get("standing_rank")
                             for rid, item in recap_team_context.items()
                             if item.get("standing_rank")}
                _form_ranked = [(str(_rid), float(_avg))
                                for _rid, _avg in _avgs.items()]
                _hottest_rid = _form_ranked[0][0] if _form_ranked else ""
                _coldest_rid = _form_ranked[-1][0] if _form_ranked else ""
                _form_rows = []
                for _rid, _avg in _form_ranked:
                    _seq = _results_by_rid.get(_rid) or []
                    _streak_html = ""
                    if _seq:
                        _last = _seq[-1]
                        _run = 0
                        for _x in reversed(_seq):
                            if _x == _last:
                                _run += 1
                            else:
                                break
                        _streak_html = (f'{_last}{_run}')
                    _scores = _form_scores.get(_rid) or []
                    _bars = "".join(
                        f'<i class="{"rcx-cold" if _rid == _coldest_rid else ""}" '
                        f'style="height:{(max(22.0, _sc / _form_max * 100) if _form_max > 0 else 22.0):.0f}%"></i>'
                        for _sc in _scores)
                    if _rid == _hottest_rid:
                        _desc = "Hottest in the league"
                    elif _rid == _coldest_rid:
                        _desc = "Coldest in the league"
                    else:
                        _desc = (f'Seed {_ctx_rank[_rid]}'
                                 if _rid in _ctx_rank else "")
                    _sub_bits = [b for b in (_streak_html, _desc) if b]
                    _form_rows.append(
                        f'<div class="rcx-form-row">'
                        f'<span class="rcx-form-name">'
                        f'{team_link(team_by_rid.get(_rid, ""), _rid)}'
                        f'<span class="rcx-form-sub">'
                        f'{html.escape(" · ".join(_sub_bits))}</span></span>'
                        f'<span class="rcx-form-bars">{_bars}</span>'
                        f'<span class="rcx-form-avg-wrap">'
                        f'<span class="rcx-form-avg">{_avg:.1f}</span>'
                        f'<span class="rcx-form-cap">Last 3 avg</span>'
                        f'</span></div>')
                if _form_rows:
                    form_html = (
                        '<div class="card rcx-card rcx-form-card">'
                        '<div class="rcx-card-head">'
                        '<div class="rcx-label">Last 3 Form &middot; League</div>'
                        '<h3>Form, not just one week</h3></div>'
                        f'{"".join(_form_rows)}</div>')
                if not generic and _viewer_rid:
                    _avg_map = {str(k): float(v) for k, v in _avgs.items()}
                    if _viewer_rid in _avg_map:
                        _seq = _results_by_rid.get(_viewer_rid) or []
                        _streak = ""
                        if _seq:
                            _last = _seq[-1]
                            _run = 0
                            for _x in reversed(_seq):
                                if _x == _last:
                                    _run += 1
                                else:
                                    break
                            _streak = f"{_last}{_run}"
                        _viewer_form = (_avg_map[_viewer_rid], _streak)
        except Exception:
            form_html = ""
        try:
            from app import (
                _championship_sim_cached,
                _fmt_playoff_pct_display,
                _playoff_sim_cached,
                _playoffs_started,
            )
            _odds_rows = _playoff_sim_cached(ctx, _platform, block=False) or []
            if _odds_rows:
                _started = _playoffs_started(
                    _odds_rows, current_week=selected_week,
                    playoff_week_start=playoff_start)
                if _started:
                    _champ_rows = _championship_sim_cached(ctx, _platform, _odds_rows) or []
                    if _champ_rows:
                        _champ_rows = sorted(
                            _champ_rows,
                            key=lambda r: -(float(r.get("title_pct") or 0.0)))
                        _odds_body = []
                        for _orank, _r in enumerate(_champ_rows, 1):
                            _tpct = float(_r.get("title_pct") or 0.0)
                            _rid = str(_r.get("roster_id") or "")
                            if _tpct <= 0:
                                _pct_html = ('<span class="rc-odds-pct">0.0%</span>'
                                             '<span class="rcx-odds-status">Out</span>')
                            elif _tpct >= 99.95:
                                _pct_html = (f'<span class="rc-odds-pct">{_fmt_playoff_pct_display(_tpct)}%</span>'
                                             '<span class="rcx-odds-status rcx-odds-status--locked">Locked</span>')
                            else:
                                _pct_html = f'<span class="rc-odds-pct">{_fmt_playoff_pct_display(_tpct)}%</span>'
                            _odds_body.append(
                                f'<div class="rc-odds-row rcx-odds-row" data-rid="{_rid}">'
                                f'<span class="rcx-odds-rank">{_orank}.</span>'
                                f'<span class="rc-odds-name">'
                                f'{team_link(str(_r.get("team_name") or ""), _rid)}</span>'
                                f'<span class="rc-odds-bar"><span style="width:{_tpct:.0f}%;"></span></span>'
                                f'{_pct_html}</div>')
                        _title_label = ("Title Odds &middot; " +
                                        html.escape(_round_name or "Playoffs"))
                        odds_html = (
                            '<section class="recap-section recap-odds">'
                            '<div class="card rcx-card"><div class="rcx-card-head">'
                            f'<div class="rcx-label">{_title_label}</div>'
                            '<h3>Who wins the title</h3></div>'
                            f'{"".join(_odds_body)}</div></section>')
                        if not generic and _viewer_rid:
                            for _r in _champ_rows:
                                if str(_r.get("roster_id") or "") == _viewer_rid:
                                    _tp = float(_r.get("title_pct") or 0.0)
                                    _viewer_odds = (
                                        "Title odds",
                                        "Out" if _tp <= 0 else
                                        f"{_fmt_playoff_pct_display(_tp)}%")
                                    break
                else:
                    _sorted_odds = sorted(
                        _odds_rows,
                        key=lambda r: -(float(r.get("playoff_pct") or 0.0)))
                    _odds_body = []
                    for _orank, _r in enumerate(_sorted_odds, 1):
                        _ppct = float(_r.get("playoff_pct") or 0.0)
                        _rid = str(_r.get("roster_id") or "")
                        if _ppct <= 0:
                            _pct_html = ('<span class="rc-odds-pct">0.0%</span>'
                                         '<span class="rcx-odds-status">Out</span>')
                        elif _ppct >= 99.95:
                            _pct_html = (f'<span class="rc-odds-pct">{_fmt_playoff_pct_display(_ppct)}%</span>'
                                         '<span class="rcx-odds-status rcx-odds-status--locked">Locked</span>')
                        else:
                            _pct_html = f'<span class="rc-odds-pct">{_fmt_playoff_pct_display(_ppct)}%</span>'
                        _odds_body.append(
                            f'<div class="rc-odds-row rcx-odds-row" data-rid="{_rid}">'
                            f'<span class="rcx-odds-rank">{_orank}.</span>'
                            f'<span class="rc-odds-name">'
                            f'{team_link(str(_r.get("team_name") or ""), _rid)}</span>'
                            f'<span class="rc-odds-bar"><span style="width:{_ppct:.0f}%;"></span></span>'
                            f'{_pct_html}</div>')
                    odds_html = (
                        '<section class="recap-section recap-odds">'
                        '<div class="card rcx-card"><div class="rcx-card-head">'
                        f'<div class="rcx-label">Playoff Odds &middot; After Week {selected_week}</div>'
                        '<h3>Who makes the playoffs</h3></div>'
                        f'{"".join(_odds_body)}</div></section>')
                    if not generic and _viewer_rid:
                        for _r in _odds_rows:
                            if str(_r.get("roster_id") or "") == _viewer_rid:
                                _viewer_odds = (
                                    "Playoff odds",
                                    f"{_fmt_playoff_pct_display(float(_r.get('playoff_pct') or 0.0))}%")
                                break
        except Exception:
            odds_html = ""

    # Playoff Bracket section: the site's own bracket at full width,
    # present from the bracket-set week on (see _bracket_html above),
    # sitting above Standings & Power Rankings where the Playoff
    # Picture used to trail it.
    bracket_section_html = ""
    if _bracket_html:
        _bracket_h2 = (f"{_round_name} results" if _round_name
                       else "Playoff Bracket")
        bracket_section_html = (
            '<section class="recap-section recap-playoff-bracket recap-league-only">'
            f'<div class="rcx-sec-head"><div>'
            f'<div class="rcx-label">{_hero_eyebrow}</div>'
            f'<h2>{html.escape(_bracket_h2)}</h2></div></div>'
            f'<div class="card" style="padding:14px 16px;">{_bracket_html}</div>'
            '</section>')

    # ── My Team view (viewer builds only) ─────────────────────────────
    # The League / My Team toggle's personal view: the viewer's own cut
    # of this week, assembled only from data already computed above —
    # their matchup (the scoreboard's own row renderer), their Lineup
    # Review cut (the shared build_lineup_analysis plus their Lineup
    # Efficiency row), and their standing / status / odds / form
    # context. It never enters the generic cached body: the cached page
    # carries an empty slot and the client fills it from
    # /api/recap-my-team, whose response is built from a viewer body and
    # served private/no-store. Anything without data is omitted, never
    # faked: a bye week has no matchup card, an unsettled status shows
    # no pill, and playoff advancement claims come only from decided
    # bracket games (the same _decided set the hero headline reads).
    myteam_html = ""
    _hero_toggle_html = ""
    if not generic and not preview_mode and _viewer_rid \
            and _viewer_rid in team_by_rid:
        try:
            _mt_idx = None
            _mt_won = None
            for _i, _m in enumerate(matchups):
                if _m["w_rid"] == _viewer_rid:
                    _mt_idx, _mt_won = _i, True
                    break
                if _m["l_rid"] == _viewer_rid:
                    _mt_idx, _mt_won = _i, False
                    break
            _mt_m = matchups[_mt_idx] if _mt_idx is not None else None
            _mt_eff = next((r for r in efficiency_rows
                            if r["rid"] == _viewer_rid), None)
            _mt_standing = next((s for s in standings_rows_data
                                 if s["rid"] == _viewer_rid), None)
            _mt_gems: list = []
            _mt_missed = None
            try:
                from dashboard_services.recap_calculations import (
                    build_lineup_analysis)
                _mt_analysis = build_lineup_analysis(
                    ctx.get("matchups_by_week") or {}, selected_week,
                    roster_positions=ctx.get("roster_positions") or [])
            except Exception:
                _mt_analysis = {}
            if _mt_analysis.get("available"):
                _mt_gems = [p for p in _mt_analysis.get("bench_gems") or []
                            if str(p.get("rid") or "") == _viewer_rid][:6]
                _mt_missed = next(
                    (x for x in _mt_analysis.get("missed_opportunities") or []
                     if str(x.get("rid") or "") == _viewer_rid), None)
            # The viewer's own historical lineup (starters + bench), the
            # source for the full Lineup Review, the Weekly Story carriers
            # and the Win % Graph. Same analysis dict the league card
            # reads; nothing here is recomputed or invented.
            _mt_team = next(
                (t for t in _mt_analysis.get("teams") or []
                 if str(t.get("rid") or "") == _viewer_rid), None) \
                if _mt_analysis.get("available") else None
            _mt_starters = list(_mt_team.get("starters") or []) \
                if _mt_team else []
            _mt_bench = list(_mt_team.get("bench") or []) if _mt_team else []
            _mt_proj_ok = bool(_mt_starters) and all(
                p.get("projection_is_historical") is True
                and isinstance(p.get("projected_pts"), (int, float))
                for p in _mt_starters)
            _mt_eff_rank = next(
                (i for i, r in enumerate(efficiency_rows, 1)
                 if r["rid"] == _viewer_rid), None)
            _mt_cost_win = bool(
                _mt_missed is not None and _mt_m is not None
                and not _mt_won and not _mt_m.get("tied")
                and not _mid_round_leg
                and float(_mt_missed["gap"]) > float(_mt_m["margin"]))

            _mt_parts: list = []
            if _mt_m is not None:
                _mt_parts.append(
                    '<section class="recap-section recap-myteam-matchup">'
                    '<div class="recap-section-heading"><h2>Your Matchup</h2></div>'
                    '<div class="card recap-scoreboard-card">'
                    + matchup_result_row(_mt_m, _mt_idx)
                    + '</div></section>')

            # ── Win % Graph (My Team) ────────────────────────────────
            # Rebuilt from ScoreZone's saved plays by the same module
            # the matchup page's graph uses. Only attempted on the
            # latest week (the play store's retention window) and only
            # with real historical projections; the builder returns
            # None when no plays were captured, and the section is
            # then omitted entirely. Never a fabricated line.
            _mt_win_html = ""
            if _mt_m is not None and _mt_proj_ok \
                    and available_weeks \
                    and selected_week == available_weeks[-1]:
                try:
                    _mt_side = _mt_opp_side = None
                    for _nm in normalized_matchups:
                        for _sd in (_nm.get("left") or {},
                                    _nm.get("right") or {}):
                            if str(_sd.get("roster_id") or "") == _viewer_rid:
                                _mt_side = _sd
                            elif str(_sd.get("roster_id") or "") in (
                                    _mt_m["w_rid"], _mt_m["l_rid"]):
                                _mt_opp_side = _sd
                    if _mt_side is not None and _mt_opp_side is not None \
                            and _mt_side.get("starters") \
                            and _mt_opp_side.get("starters"):
                        from dashboard_services.win_prob_graph import (
                            build_matchup_graph)
                        _mt_proj = {}
                        for _sd in (_mt_side, _mt_opp_side):
                            for _p in _sd.get("starters") or []:
                                if _p and _p.get("projection_is_historical") is True \
                                        and isinstance(_p.get("projected_pts"), (int, float)):
                                    _mt_proj[str(_p.get("pid") or "")] = float(
                                        _p["projected_pts"])
                        _mt_series = build_matchup_graph(
                            season=_season, week=int(selected_week),
                            left_starters=_mt_side.get("starters") or [],
                            right_starters=_mt_opp_side.get("starters") or [],
                            proj_map=_mt_proj,
                            scoring_settings=(
                                ctx.get("raw_scoring_settings")
                                or ctx.get("scoring_settings")),
                            is_final=True)
                        if _mt_series and _mt_series.get("points"):
                            _mt_windows: list = []
                            _mt_by_window: dict = {}
                            for _pt in _mt_series["points"]:
                                _wn = str(_pt.get("window") or "")
                                if not _wn:
                                    continue
                                if _wn not in _mt_by_window:
                                    _mt_windows.append(_wn)
                                _mt_by_window[_wn] = _pt
                            _mt_rows = []
                            _mt_low = None
                            _mt_key = None
                            for _wn in _mt_windows:
                                _pt = _mt_by_window[_wn]
                                _lp = _pt.get("left_prob")
                                if not isinstance(_lp, (int, float)):
                                    continue
                                _pct = float(_lp) * 100.0
                                if _mt_low is None or _pct < _mt_low[1]:
                                    _mt_low = (_wn, _pct)
                                _mt_rows.append((_wn, _pct))
                            for _pt in _mt_series["points"]:
                                _k = _pt.get("key")
                                if _k and isinstance(_pt.get("swing"), (int, float)):
                                    if _mt_key is None or abs(float(_pt["swing"])) > abs(float(_mt_key.get("swing") or 0)):
                                        _mt_key = _pt
                            if _mt_rows:
                                _mt_final_pct = 100.0 if _mt_won else 0.0
                                if _mt_m.get("tied"):
                                    _mt_final_pct = 50.0
                                _mt_tl = "".join(
                                    f'<div class="rc-mt-row"><span class="rc-mt-label">'
                                    f'{html.escape(_wn)}</span>'
                                    f'<span class="rc-mt-value">{_pct:.0f}%</span></div>'
                                    for _wn, _pct in _mt_rows)
                                _mt_notes = ""
                                if _mt_low is not None:
                                    _mt_notes += (
                                        f'<div class="rc-mt-note">Low point: '
                                        f'{_mt_low[1]:.0f}% at '
                                        f'{html.escape(_mt_low[0])}</div>')
                                if _mt_key is not None:
                                    _k = _mt_key["key"]
                                    _k_txt = str(_k.get("text") or _k.get("name") or "")
                                    if _k_txt:
                                        _mt_notes += (
                                            f'<div class="rc-mt-note">Key play: '
                                            f'{html.escape(_k_txt)}</div>')
                                _mt_win_html = (
                                    '<section class="recap-section recap-myteam-winprob">'
                                    '<div class="recap-section-heading">'
                                    '<h2>Win % Graph</h2></div>'
                                    '<div class="card" style="padding:8px 14px;">'
                                    + _mt_tl
                                    + f'<div class="rc-mt-row"><span class="rc-mt-label">Final</span>'
                                      f'<span class="rc-mt-value">{_mt_final_pct:.0f}%</span></div>'
                                    + _mt_notes + '</div></section>')
                except Exception as exc:
                    logger.warning("weekly recap my-team win graph failed "
                                   "league=%s week=%s: %s",
                                   ctx.get("league_id"), selected_week, exc)
                    _mt_win_html = ""
            if _mt_win_html:
                _mt_parts.append(_mt_win_html)

            def _mt_player_name(p, fallback="Unknown player", cls="rc-name"):
                _nm = str(p.get("name") or fallback)
                _pid = str(p.get("pid") or p.get("player_id") or "")
                if not _pid:
                    return html.escape(_nm)
                return (f'<span class="{cls} player-clickable" tabindex="0" '
                        f'role="button" data-player-id="{html.escape(_pid, quote=True)}" '
                        f'data-player-name="{html.escape(_nm, quote=True)}">'
                        f'{html.escape(_nm)}</span>')

            def _mt_gem_row(p):
                _meta = " · ".join(b for b in (
                    str(p.get("pos") or ""), str(p.get("nfl") or "")) if b)
                return (f'<div class="rc-row rc-player-row rc-player-row--solo">'
                        f'{_face_html(p, "win")}<div class="rc-main">'
                        f'{_mt_player_name(p)}'
                        f'<div class="rc-meta">{html.escape(_meta)}</div></div>'
                        f'<div class="rc-score"><div class="v win">'
                        f'{float(p["pts"]):.2f}</div>'
                        f'<div class="t">GEM</div></div></div>')

            def _mt_swap_player(p, label, tone):
                _meta = " · ".join(b for b in (
                    str(p.get("pos") or ""), str(p.get("nfl") or "")) if b)
                return (f'<div class="rc-swap-player rc-swap-player--{tone}">'
                        f'{_face_html(p, tone)}<div class="rc-swap-copy">'
                        f'<span class="rc-swap-label">{label}</span>'
                        f'<span class="rc-swap-name">'
                        f'{_mt_player_name(p, cls="rc-swap-name")}</span>'
                        f'<span class="rc-meta">{html.escape(_meta)}</span></div>'
                        f'<strong class="rc-swap-points">'
                        f'{float(p["pts"]):.2f}</strong></div>')

            _mt_grid: list = []
            _mt_rail: list = []
            _mt_lineup_secs: list = []
            # ── Lineup Review, full: every starter slot ──────────────
            # Slot labels come from the shared fixed-lineup assignment
            # (providers return starters in slot order; the matcher
            # proves the seating). Proj / vs-proj render only when the
            # projections are marked historical, the same trust gate
            # build_lineup_analysis applies. Bench / optimal / left-on-
            # bench totals come from the viewer's efficiency row, so
            # they always agree with Lineup Efficiency.
            if _mt_starters:
                _mt_slot_rows = ""
                try:
                    from utils.lineups import assign_fixed_lineup
                    from utils.lineup_slots import starting_slots
                    _mt_slots = starting_slots(
                        ctx.get("roster_positions") or [])
                    _mt_positions = {
                        str(p.get("pid") or ""): str(p.get("pos") or "")
                        for p in _mt_starters if p.get("pid")}
                    _mt_assign = assign_fixed_lineup(
                        [str(p.get("pid") or "") for p in _mt_starters],
                        _mt_positions, ctx.get("roster_positions") or [])
                except Exception:
                    _mt_slots, _mt_assign = [], None
                _mt_by_pid = {str(p.get("pid") or ""): p
                              for p in _mt_starters}
                _mt_ordered = []
                if _mt_assign:
                    for _slot, _pid in zip(_mt_slots, _mt_assign):
                        if _pid and str(_pid) in _mt_by_pid:
                            _mt_ordered.append((_slot, _mt_by_pid[str(_pid)]))
                if not _mt_ordered:
                    _mt_ordered = [(str(p.get("pos") or ""), p)
                                   for p in _mt_starters]
                for _slot, _p in _mt_ordered:
                    _meta = " · ".join(b for b in (
                        str(_p.get("pos") or ""),
                        str(_p.get("nfl") or "")) if b)
                    if _slot and _slot.upper() == str(
                            _p.get("pos") or "").upper():
                        _slot = ""
                    _proj_html = ""
                    if _mt_proj_ok:
                        _proj = float(_p["projected_pts"])
                        _delta = float(_p["pts"]) - _proj
                        _tone = "win" if _delta >= 0 else "loss"
                        _proj_html = (
                            f'<span class="rc-mt-projwrap">'
                            f'<span class="rc-mt-proj">Proj {_proj:.1f}</span>'
                            f'<span class="rc-mt-delta rc-mt-delta--{_tone}">'
                            f'{"+" if _delta >= 0 else ""}{_delta:.1f} vs proj</span></span>')
                    _mt_full_meta = " · ".join(
                        b for b in (_slot, _meta) if b)
                    _mt_slot_rows += (
                        f'<div class="rc-row rc-player-row rc-player-row--solo">'
                        f'{_face_html(_p, "win" if float(_p["pts"]) >= 10 else "")}'
                        f'<div class="rc-main">{_mt_player_name(_p)}'
                        f'<div class="rc-meta">{html.escape(_mt_full_meta)}</div></div>'
                        f'{_proj_html}'
                        f'<div class="rc-score"><div class="v">'
                        f'{float(_p["pts"]):.2f}</div>'
                        f'<div class="t">PTS</div></div></div>')
                _mt_totals = ""
                if _mt_bench:
                    _bt = sum(float(p["pts"]) for p in _mt_bench
                              if isinstance(p.get("pts"), (int, float)))
                    _mt_totals += (
                        f'<div class="rc-mt-row"><span class="rc-mt-label">'
                        f'Bench total</span><span class="rc-mt-value">'
                        f'{_bt:.1f}</span></div>')
                if _mt_eff is not None:
                    _mt_totals += (
                        f'<div class="rc-mt-row"><span class="rc-mt-label">'
                        f'Optimal lineup</span><span class="rc-mt-value">'
                        f'{_mt_eff["optimal"]:.1f}</span></div>'
                        f'<div class="rc-mt-row"><span class="rc-mt-label">'
                        f'Left on bench</span><span class="rc-mt-value">'
                        f'{_mt_eff["missed"]:.1f}</span></div>')
                _mt_lineup_secs.append(
                    '<section class="rlc-section"><div class="rlc-head">'
                    '<h3>Starters</h3><span>Slot by slot, this week</span></div>'
                    '<div class="rlc-rows">' + _mt_slot_rows + '</div>'
                    + (f'<div style="padding:4px 14px 8px;">{_mt_totals}</div>'
                       if _mt_totals else '')
                    + '</section>')
            if _mt_gems:
                _mt_lineup_secs.append(
                    '<section class="rlc-section"><div class="rlc-head">'
                    '<h3>Bench Gems</h3><span>Your bench, this week</span></div>'
                    '<div class="rlc-rows">'
                    + "".join(_mt_gem_row(p) for p in _mt_gems)
                    + '</div></section>')
            if _mt_missed is not None:
                _rot_in = _mt_missed.get("rotation_in") or [_mt_missed["bench_player"]]
                _rot_out = _mt_missed.get("rotation_out") or [_mt_missed["starter"]]
                if len(_rot_in) > 1 or len(_rot_out) > 1 or not _rot_out:
                    _ins = ", ".join(
                        str(p.get("name") or "Bench player") for p in _rot_in)
                    _missed_html = (
                        '<div class="recap-lineup-empty">Best legal hindsight '
                        f'lineup: {html.escape(_ins)} in '
                        f'(+{_mt_missed["gap"]:.2f}).'
                        + (' <span class="rcx-costpill">Cost the Win</span>'
                           if _mt_cost_win else '')
                        + '</div>')
                else:
                    _pair = (
                        _mt_swap_player(_mt_missed["starter"], "Started", "loss")
                        + '<i class="fa-solid fa-arrow-right rc-swap-arrow" '
                          'aria-hidden="true"></i>'
                        + _mt_swap_player(_mt_missed["bench_player"], "Benched", "win"))
                    _missed_html = (
                        '<div class="rc-swap-row"><div class="rc-swap-team">'
                        + team_link("", _viewer_rid)
                        + '</div><div class="rc-swap-pair">' + _pair + '</div>'
                        '<div class="rc-swap-gain"><strong>'
                        f'+{_mt_missed["gap"]:.2f}</strong>'
                        '<span>Potential gain</span>'
                        + ('<span class="rcx-costpill">Cost the Win</span>'
                           if _mt_cost_win else '')
                        + '</div></div>')
                _mt_lineup_secs.append(
                    '<section class="rlc-section"><div class="rlc-head">'
                    '<h3>Missed Opportunity</h3>'
                    '<span>Best legal hindsight swap</span></div>'
                    '<div class="rlc-rows">' + _missed_html + '</div></section>')
            if _mt_lineup_secs:
                _mt_grid.append(
                    '<section class="recap-section recap-myteam-lineup">'
                    '<div class="recap-section-heading">'
                    '<h2>Your Lineup Review</h2></div>'
                    '<div class="card recap-lineup-card">'
                    + "".join(_mt_lineup_secs)
                    + '</div></section>')

            # ── Weekly Story, My Team: narrative + carrier tiles ────
            # Deterministic, from your own starters only. The story is
            # prose first (lead, support, result, the bench note when a
            # swap existed) with the top three carriers as tiles, so it
            # never reads as a second copy of the Lineup Review table.
            # No AI column, no invented stat lines. Built into a var:
            # the section lives in the rail (see the assembly below),
            # which balances the two columns against the tall Lineup
            # Review card.
            _mt_story_sec = ""
            if _mt_starters:
                _mt_carriers = sorted(
                    _mt_starters, key=lambda p: -float(p["pts"]))[:3]
                _mt_tiles = ""
                for _p in _mt_carriers:
                    _meta = " · ".join(b for b in (
                        str(_p.get("pos") or ""),
                        str(_p.get("nfl") or "")) if b)
                    _note = "PTS"
                    if _mt_proj_ok:
                        _d = float(_p["pts"]) - float(_p["projected_pts"])
                        _note = (f'{"+" if _d >= 0 else ""}{_d:.1f} vs proj')
                    _mt_tiles += (
                        f'<div class="rc-mt-carrier">'
                        f'<div class="rc-mt-carrier-name">'
                        f'{_mt_player_name(_p)}</div>'
                        f'<div class="rc-mt-carrier-meta">'
                        f'{html.escape(_meta)}</div>'
                        f'<div class="rc-mt-carrier-pts">'
                        f'{float(_p["pts"]):.2f}</div>'
                        f'<div class="rc-mt-carrier-note">'
                        f'{html.escape(_note)}</div></div>')
                _mt_lead = _mt_carriers[0]
                _mt_story_copy = (
                    f'{_mt_lead.get("name") or "Your top starter"} led your '
                    f'team with {float(_mt_lead["pts"]):.1f} points.')
                if len(_mt_carriers) > 1:
                    _mt_support = " and ".join(
                        f'{p.get("name") or "A starter"} '
                        f'({float(p["pts"]):.1f})'
                        for p in _mt_carriers[1:])
                    _mt_story_copy += f' {_mt_support} backed it up.'
                if _mt_m is not None and not _mt_m.get("tied"):
                    if _mid_round_leg:
                        _mt_story_copy += (
                            f' You {"lead" if _mt_won else "trail"} by '
                            f'{abs(float(_mt_m["margin"])):.1f} so far.')
                    else:
                        _mt_story_copy += (
                            f' You {"won" if _mt_won else "lost"} by '
                            f'{abs(float(_mt_m["margin"])):.1f}.')
                if _mt_missed is not None:
                    _bp = _mt_missed.get("bench_player") or {}
                    _sp = _mt_missed.get("starter") or {}
                    _single_swap = (
                        len(_mt_missed.get("rotation_in") or []) <= 1
                        and len(_mt_missed.get("rotation_out") or []) <= 1)
                    if _single_swap and _bp.get("name") and _sp.get("name"):
                        _mt_story_copy += (
                            f' The one that got away: {_bp["name"]} '
                            f'outscored {_sp["name"]} by '
                            f'{float(_mt_missed["gap"]):.1f} from your bench.')
                    elif float(_mt_missed.get("gap") or 0) > 0:
                        # A multi-player rotation: the gap is the whole
                        # lineup's, never one pair's, so say it plainly.
                        _mt_story_copy += (
                            f' A legal hindsight lineup would have added '
                            f'{float(_mt_missed["gap"]):.1f}.')
                _mt_story_sec = (
                    '<section class="recap-section recap-myteam-story">'
                    '<div class="recap-section-heading">'
                    '<h2>Weekly Story</h2></div>'
                    '<div class="card recap-lineup-card">'
                    f'<p class="rc-mt-story-copy">'
                    f'{html.escape(_mt_story_copy)}</p>'
                    f'<div class="rc-mt-carriers">{_mt_tiles}</div>'
                    '</div></section>')

            # ── Up Next, My Team: fail-closed on status ──────────────
            # An eliminated team gets the eliminated state only: no
            # advancement path, no title odds, no manufactured preview.
            _mt_status_pre = _status_by_rid.get(_viewer_rid)
            _mt_upnext = ""
            _mt_weekly_url = (f"/{_platform}/{_season}/{_league_id}/weekly"
                              f"?week={selected_week + 1}")
            if _mt_status_pre and _mt_status_pre[0] == "out":
                _mt_upnext = (
                    '<div class="card" style="padding:12px 14px;">'
                    'Your season is over. This team was eliminated and '
                    'plays no further games this season.</div>')
            elif _mt_status_pre and _mt_status_pre[0] == "bye":
                _mt_upnext = (
                    '<div class="card" style="padding:12px 14px;">'
                    'You are on a bye this round. Your playoff run starts '
                    f'next week. <a href="{_mt_weekly_url}">View next '
                    'week</a>.</div>')
            elif _is_playoff_week and _mt_won and not _mid_round_leg:
                _mt_upnext = (
                    '<div class="card" style="padding:12px 14px;">'
                    'You advanced. '
                    f'<a href="{_mt_weekly_url}">View next week</a>.</div>')
            elif not _is_playoff_week and selected_week < (
                    available_weeks[-1] if available_weeks else selected_week):
                _mt_upnext = ""
            elif not preview_mode:
                _mt_upnext = (
                    '<div class="card" style="padding:12px 14px;">'
                    f'<a href="{_mt_weekly_url}">View next week</a>.</div>')
            _mt_upnext_sec = ""
            if _mt_upnext:
                _mt_upnext_sec = (
                    '<section class="recap-section recap-myteam-upnext">'
                    '<div class="recap-section-heading">'
                    '<h2>Up Next</h2></div>' + _mt_upnext + '</section>')

            # ── Rail: Lineup Efficiency, Mine ────────────────────────
            if _mt_eff is not None:
                _mt_rank_txt = (
                    f' · #{_mt_eff_rank} of {len(efficiency_rows)}'
                    if _mt_eff_rank else "")
                _mt_rail.append(
                    '<section class="recap-section recap-myteam-efficiency">'
                    '<div class="recap-section-heading">'
                    '<h2>Lineup Efficiency</h2></div>'
                    '<div class="card" style="padding:8px 14px;">'
                    f'<div class="rc-mt-row"><span class="rc-mt-label">'
                    f'Efficiency</span><span class="rc-mt-value">'
                    f'{_mt_eff["eff"]:.0f}%{_mt_rank_txt}</span></div>'
                    f'<div class="rc-mt-row"><span class="rc-mt-label">'
                    f'Points left</span><span class="rc-mt-value">'
                    f'{_mt_eff["missed"]:.1f}</span></div>'
                    f'<div class="rc-mt-row"><span class="rc-mt-label">'
                    f'Scored</span><span class="rc-mt-value">'
                    f'{_mt_eff["actual"]:.1f} / {_mt_eff["optimal"]:.1f} '
                    f'possible</span></div>'
                    '</div></section>')

            _mt_ctx_rows: list = []
            if _mt_standing is not None:
                _rank = (recap_team_context.get(_viewer_rid) or {}).get(
                    "standing_rank")
                _rank_txt = f"#{_rank} · " if _rank else ""
                _mt_ctx_rows.append(
                    ("Standing", f"{_rank_txt}{_mt_standing['record']}"))
                _mt_ctx_rows.append(
                    ("Points for", f"{_mt_standing['pf']:.1f}"))
            _mt_status = _status_by_rid.get(_viewer_rid)
            if _mt_status:
                _mt_ctx_rows.append((
                    "Status",
                    f'<span class="rc-status rc-status--{_mt_status[0]}">'
                    f'{_mt_status[1]}</span>'))
            if _viewer_odds:
                _mt_ctx_rows.append(_viewer_odds)
            if _viewer_form:
                _avg, _streak = _viewer_form
                _streak_html = (
                    f' <span class="rc-form-streak '
                    f'rc-form-streak--{_streak[0].lower()}">{_streak}</span>'
                    if _streak else "")
                _mt_ctx_rows.append(
                    ("Last 3 form", f"{_avg:.1f} avg{_streak_html}"))
            if _mt_ctx_rows:
                _rows_html = "".join(
                    f'<div class="rc-mt-row"><span class="rc-mt-label">'
                    f'{html.escape(_label)}</span>'
                    f'<span class="rc-mt-value">{_value}</span></div>'
                    for _label, _value in _mt_ctx_rows)
                _mt_rail.append(
                    '<section class="recap-section recap-myteam-context">'
                    '<div class="recap-section-heading"><h2>Your Team</h2></div>'
                    f'{_RECAP_RAIL_CARDS_CSS}'
                    '<div class="card" style="padding:8px 14px;">'
                    + _rows_html + '</div></section>')

            # ── Rail: My Activity ────────────────────────────────────
            # This week's trades and adds for your team only, from the
            # same canonical activity table the league rail reads. The
            # producer carries no FAAB amount and no drop list on
            # waiver rows, so neither is shown. When the sweep has not
            # landed yet the section is omitted, never guessed; when it
            # has and your team made no moves, it says so.
            try:
                _mt_activity = None
                if ctx.get("activity_df") is not None:
                    _mt_activity = _recent_activity(
                        ctx.get("activity_df"), selected_week, limit=50)
                if _mt_activity is not None:
                    # Same row template as the league rail's activity
                    # (kind chip + player line + meta line with team,
                    # position and time), one row per added player, so
                    # a single move still reads as a finished item.
                    def _mt_ts_label(_ts) -> str:
                        try:
                            from datetime import timezone as _tz_utc
                            from zoneinfo import ZoneInfo
                            _t = _ts
                            if getattr(_t, "tzinfo", None) is None:
                                _t = _t.replace(tzinfo=_tz_utc.utc)
                            _t = _t.astimezone(ZoneInfo("America/New_York"))
                            return (f"{_t.strftime('%a')} "
                                    f"{_t.hour % 12 or 12}:{_t.minute:02d} "
                                    f"{_t.strftime('%p')}")
                        except Exception:
                            return ""

                    _mt_act_rows = []
                    for _row in _mt_activity:
                        _data = _row["data"] if isinstance(
                            _row.get("data"), dict) else {}
                        _ts = _mt_ts_label(_row.get("ts"))
                        if _row["kind"] == "waiver" and str(
                                _data.get("rid") or "") == _viewer_rid:
                            for _p in _data.get("adds") or []:
                                _meta = " · ".join(b for b in (
                                    str(_p.get("team") or ""),
                                    str(_p.get("pos") or ""), _ts) if b)
                                _mt_act_rows.append(
                                    '<div class="rc-act-item rcx-waiver">'
                                    '<span class="rc-act-kind '
                                    'rc-act-kind--waiver">Add</span>'
                                    '<div class="rcx-waiver-main">'
                                    '<div class="rcx-waiver-line">'
                                    f'{_mt_player_name(_p)}</div>'
                                    f'<div class="rcx-waiver-meta">'
                                    f'{html.escape(_meta)}</div>'
                                    '</div></div>')
                        elif _row["kind"] == "trade":
                            for _tm in _data.get("teams") or []:
                                if str(_tm.get("roster_id") or "") != _viewer_rid:
                                    continue
                                _gets = ", ".join(
                                    html.escape(str(p.get("name") or ""))
                                    for p in _tm.get("gets") or [])
                                _sends = ", ".join(
                                    html.escape(str(p.get("name") or ""))
                                    for p in _tm.get("sends") or [])
                                _bits = []
                                if _gets:
                                    _bits.append(f'Got {_gets}')
                                if _sends:
                                    _bits.append(f'Sent {_sends}')
                                if _bits:
                                    _line = html.escape(" · ".join(_bits))
                                    _mt_act_rows.append(
                                        '<div class="rc-act-item rcx-waiver">'
                                        '<span class="rc-act-kind '
                                        'rc-act-kind--trade">Trade</span>'
                                        '<div class="rcx-waiver-main">'
                                        '<div class="rcx-waiver-line">'
                                        f'{_line}</div>'
                                        f'<div class="rcx-waiver-meta">'
                                        f'{html.escape(_ts)}</div>'
                                        '</div></div>')
                    if _mt_act_rows:
                        _mt_act_body = (
                            '<div class="card" style="padding:2px 14px;">'
                            + "".join(_mt_act_rows) + '</div>')
                    else:
                        _mt_act_body = (
                            '<div class="card rc-mt-note-card">'
                            '<div class="rc-mt-note">No moves this week</div>'
                            '</div>')
                    _mt_rail.append(
                        '<section class="recap-section recap-myteam-activity">'
                        '<div class="recap-section-heading">'
                        '<h2>My Activity</h2></div>'
                        + _mt_act_body + '</section>')
            except Exception as exc:
                logger.warning("weekly recap my-team activity failed "
                               "league=%s week=%s: %s",
                               ctx.get("league_id"), selected_week, exc)

            # ── Rail: My Injuries ────────────────────────────────────
            # Your starters on the current injury report, latest week
            # only (the report is a current snapshot, the same gate
            # the league Injury Report uses). No Out starters is a
            # real state and is shown as one.
            if available_weeks and selected_week == available_weeks[-1]:
                try:
                    ensure_injury_bits(ctx)
                    _mt_pids = {str(p.get("pid") or "")
                                for p in _mt_starters if p.get("pid")}
                    _mt_inj = [r for r in _notable_injuries(
                        ctx.get("injury_df"), _mt_pids, limit=8,
                        starter_pts=_starter_points_by_pid(
                            normalized_matchups))
                        if r["rid"] == _viewer_rid]
                    if _mt_inj:
                        _mt_inj_body = (
                            '<div class="card" style="padding:8px 14px;">'
                            + "".join(
                                f'<div class="rc-mt-row"><span class="rc-mt-label">'
                                f'{html.escape(r["status"])}</span>'
                                f'<span class="rc-mt-value">'
                                f'{html.escape(r["player"])}</span></div>'
                                for r in _mt_inj) + '</div>')
                    else:
                        _mt_inj_body = (
                            '<div class="card rc-mt-note-card">'
                            '<div class="rc-mt-note">No Out starters</div>'
                            '</div>')
                    _mt_rail.append(
                        '<section class="recap-section recap-myteam-injuries">'
                        '<div class="recap-section-heading">'
                        '<h2>My Injuries</h2></div>'
                        + _mt_inj_body + '</section>')
                except Exception as exc:
                    logger.warning("weekly recap my-team injuries failed "
                                   "league=%s week=%s: %s",
                                   ctx.get("league_id"), selected_week, exc)

            # Column balance: the main column carries the tall Lineup
            # Review card; the rail carries the context cards plus the
            # Weekly Story and Up Next, so neither column ends in a
            # long empty run (the first build left the rail three short
            # cards against the full main column).
            if _mt_story_sec:
                _mt_rail.insert(2 if len(_mt_rail) >= 2 else len(_mt_rail),
                                _mt_story_sec)
            if _mt_upnext_sec:
                _mt_rail.append(_mt_upnext_sec)
            if _mt_grid or _mt_rail:
                _mt_parts.append(
                    '<div class="recap-myteam-grid">'
                    '<div class="recap-myteam-main rcx-stack">'
                    + "".join(_mt_grid) + '</div>'
                    '<div class="recap-myteam-rail rcx-stack">'
                    + "".join(_mt_rail) + '</div></div>')

            # Personal hero text: swapped in client-side when the My
            # Team view is active (the league hero stays the cached
            # default). Built from the same fail-closed sources as the
            # league headline: the viewer's matchup, and decided
            # bracket games for any advancement claim.
            _mt_eyebrow = "Playoffs · My Team" if _is_playoff_week else "My Team"
            _mt_headline = ""
            _mt_copy = ""
            if _mt_m is not None:
                _opp_rid = _mt_m["l_rid"] if _mt_won else _mt_m["w_rid"]
                _opp = team_by_rid.get(_opp_rid, "")
                _w, _l = _mt_m["w_pts"], _mt_m["l_pts"]
                if _mid_round_leg:
                    if _mt_m.get("tied"):
                        _mt_headline = f"Level with {_opp}"
                        _mt_copy = f"Level {_w:.1f} to {_l:.1f} so far."
                    elif _mt_won:
                        _mt_headline = f"You lead {_opp}"
                        _mt_copy = (f"You lead {_opp} {_w:.1f} to "
                                    f"{_l:.1f} so far.")
                    else:
                        _mt_headline = f"You trail {_opp}"
                        _mt_copy = (f"{_opp} leads {_w:.1f} to "
                                    f"{_l:.1f} so far.")
                    _mt_copy += (" This playoff round continues next "
                                 "week; no result is final yet.")
                elif _mt_m.get("tied"):
                    _mt_headline = f"You tied {_opp}"
                    _mt_copy = f"Final {_w:.1f} to {_l:.1f}."
                elif _mt_won and _is_playoff_week:
                    _my_dec = next(
                        (m for m in _decided
                         if str(m.get("w")) == _viewer_rid), None)
                    if _my_dec is not None and _total_rounds is not None \
                            and _cur_round == _total_rounds:
                        _mt_headline = "You win the championship"
                    elif _my_dec is not None:
                        _nx = None
                        try:
                            from dashboard_services.matchups import (
                                confirmed_bracket_total_rounds,
                                matchup_round_name)
                            _nx = matchup_round_name({
                                "bracket": "winners",
                                "bracket_round": _cur_round + 1,
                                "bracket_total_rounds":
                                    confirmed_bracket_total_rounds(
                                        _bracket_matches),
                            })
                        except Exception:
                            _nx = None
                        if _nx in ("Semifinals", "Championship"):
                            _mt_headline = f"You move on to the {_nx.lower()}"
                        elif _nx:
                            _mt_headline = f"You move on to {_nx}"
                        else:
                            _mt_headline = "You advance"
                    else:
                        _mt_headline = f"You beat {_opp}"
                    _mt_copy = f"You beat {_opp} {_w:.1f} to {_l:.1f}."
                elif _mt_won:
                    _mt_headline = f"You beat {_opp}"
                    _mt_copy = f"Final {_w:.1f} to {_l:.1f}."
                else:
                    _mt_headline = f"You lose to {_opp}"
                    _mt_copy = f"{_opp} won {_w:.1f} to {_l:.1f}."
            elif _is_playoff_week \
                    and _status_by_rid.get(_viewer_rid, (None,))[0] == "bye":
                _mt_headline = "You're on a bye"
                _mt_copy = "Your playoff run starts next week."
            elif _mt_standing is not None:
                _mt_headline = team_by_rid.get(_viewer_rid, "")
                _mt_copy = (f"{_mt_standing['record']} · "
                            f"{_mt_standing['pf']:.1f} points for.")
            _mt_extra = ""
            if _mt_missed is not None:
                _rot_in = _mt_missed.get("rotation_in") or [_mt_missed["bench_player"]]
                _rot_out = _mt_missed.get("rotation_out") or [_mt_missed["starter"]]
                if len(_rot_in) > 1 or len(_rot_out) > 1 or not _rot_out:
                    _ins = ", ".join(
                        str(p.get("name") or "Bench player") for p in _rot_in)
                    _mt_extra = (f"Best hindsight lineup: {_ins} in "
                                 f"(+{_mt_missed['gap']:.1f}).")
                else:
                    _mt_extra = (
                        f"Best hindsight swap: "
                        f"{_mt_missed['bench_player'].get('name') or 'Bench player'} "
                        f"for {_mt_missed['starter'].get('name') or 'starter'} "
                        f"(+{_mt_missed['gap']:.1f}).")
            elif _mt_eff is not None and _mt_eff["missed"] >= 0.05:
                _mt_extra = (f"You left {_mt_eff['missed']:.1f} points "
                             f"on the bench.")
            if _mt_extra:
                _mt_copy = (_mt_copy + " " + _mt_extra).strip()

            # Personal hero stat strip (mock My Team header): result
            # and margin, record, seed, streak, and the odds entry the
            # rail cards already computed. Same rc-hstat template as
            # the league hero. Title odds for an eliminated team reads
            # Out (the sim's own value); no movement delta is shown
            # because no stored odds-movement source covers title
            # odds. Anything missing is dropped, never faked.
            _mt_stats: list = []
            if _mt_m is not None:
                if _mt_m.get("tied"):
                    _mt_stats.append((
                        "Your result",
                        f"T {_mt_m['w_pts']:.1f} to {_mt_m['l_pts']:.1f}"))
                elif _mid_round_leg:
                    _mt_stats.append((
                        "Your result",
                        f"{'Leading' if _mt_won else 'Trailing'} by "
                        f"{float(_mt_m['margin']):.1f}"))
                elif _mt_won:
                    _mt_stats.append((
                        "Your result",
                        f"Won by {float(_mt_m['margin']):.1f}"))
                else:
                    _mt_stats.append((
                        "Your result",
                        f"Lost by {float(_mt_m['margin']):.1f}"))
            if _mt_standing is not None:
                _mt_stats.append(("Record", _mt_standing["record"]))
                _mt_seed = (recap_team_context.get(_viewer_rid) or {}).get(
                    "standing_rank")
                if _mt_seed:
                    _mt_stats.append(("Seed", f"#{_mt_seed}"))
            _mt_streak = ""
            if _viewer_form and _viewer_form[1]:
                _mt_streak = _viewer_form[1]
            elif _streak_by_rid.get(_viewer_rid):
                _mt_streak = _streak_by_rid[_viewer_rid]
            if _mt_streak:
                _mt_stats.append(("Streak", _mt_streak))
            if _viewer_odds:
                _mt_stats.append(_viewer_odds)
            _mt_stats_html = "".join(
                f'<div class="rc-hstat rc-hstat--mine">'
                f'<span class="rc-hstat-label">{html.escape(_label)}</span>'
                f'<span class="rc-hstat-value">{html.escape(_value)}</span></div>'
                for _label, _value in _mt_stats) or _hero_stats_html

            if _mt_parts:
                myteam_html = (
                    '<div class="recap-view recap-view-myteam" '
                    'data-recap-view="mine" hidden '
                    f'data-hero-eyebrow="{html.escape(_mt_eyebrow, quote=True)}" '
                    f'data-hero-headline="{html.escape(_mt_headline, quote=True)}" '
                    f'data-hero-copy="{html.escape(_mt_copy, quote=True)}">'
                    '<div class="recap-myteam-herostats" hidden>'
                    f'{_mt_stats_html}</div>'
                    + "".join(_mt_parts) + '</div>')
                _hero_toggle_html = (
                    '<!--recap-toggle-start-->'
                    '<div class="recap-view-toggle" role="group" '
                    'aria-label="Recap view">'
                    '<button type="button" data-recap-view="league" '
                    'class="is-active" aria-pressed="true">League</button>'
                    '<button type="button" data-recap-view="mine" '
                    'aria-pressed="false">My Team</button></div>'
                    '<!--recap-toggle-end-->')
        except Exception as exc:
            logger.warning(
                "weekly recap my-team view failed league=%s season=%s "
                "week=%s: %s", ctx.get("league_id"), ctx.get("season"),
                selected_week, exc)
            myteam_html = ""
            _hero_toggle_html = ""

    # Mock A layout (approved 2026-10-13): Scoreboard + Week at a Glance in
    # the main column, Lineup Efficiency / League Activity / Injury Report
    # in a 336px right rail, and Lineup Review, Weekly Story, Standings &
    # Power Rankings and Up Next full width below. Visual only: every
    # section builder above is unchanged.
    # The recap-* markers delimit the per-viewer sections the section APIs
    # extract from a viewer-built body; they are invisible HTML comments.
    # Playoff weeks: the bracket takes the front of the main column
    # (the scoreboard is already dropped above) and leaves the below
    # flow; every other week keeps the Mock A order unchanged.
    _front_bracket_html = bracket_section_html if _is_playoff_week else ""
    _below_bracket_html = "" if _is_playoff_week else bracket_section_html
    # The League / My Team toggle exists only alongside a built My Team
    # view (viewer builds); the placeholder in the hero is swapped for
    # the real control here, or removed. Generic bodies instead carry
    # the empty slot the client fills from /api/recap-my-team.
    week_selector = week_selector.replace("<!--recap-toggle-slot-->",
                                          _hero_toggle_html)
    if myteam_html:
        _myteam_placed = ('<!--recap-myteam-start-->' + myteam_html
                          + '<!--recap-myteam-end-->')
    elif generic and not preview_mode:
        _myteam_placed = '<div data-recap-myteam-slot></div>'
    else:
        _myteam_placed = ""
    # Mock board layout (2026-12-23): hero, banners, the My Team slot,
    # the front bracket (playoff weeks), scoreboard and glance full
    # width, then the two-column board: main column Top 3 by Position,
    # Standings & Power, Bench Gems + Missed Opportunities, Last 3 Form
    # and Up Next; the sticky rail carries Lineup Efficiency, League
    # Activity, Injury Report, Weekly Story and the odds card last. The
    # Playoff Picture section is gone from the page (its settled groups
    # still drive the Standings Status column); a non-playoff week's
    # bracket keeps its below-board slot.
    body = ('<main class="weekly-recap">' + week_selector + preview_banner + history_banner
            + _myteam_placed
            + _front_bracket_html
            + scoreboard_html
            + glance_html
            + '<div class="recap-layout rcx-board"><div class="recap-main rcx-stack">'
            + top3_html
            + standings_html
            + benchmiss_html
            + form_html
            + '<!--recap-upnext-start-->' + up_next_html + '<!--recap-upnext-end-->'
            + '</div><aside class="recap-rail rcx-stack">'
            + efficiency_html
            + '<!--recap-activity-start-->' + activity_html + '<!--recap-activity-end-->'
            + injuries_html
            + '<!--recap-ai-start-->' + story_html + '<!--recap-ai-end-->'
            + odds_html
            + '</aside></div>'
            + '<div class="recap-below">'
            + _below_bracket_html
            + '</div></main>')
    body += _recap_client_script(_platform, _season, _league_id, selected_week,
                                 generic=generic)
    return body


def _recap_client_script(platform, season, league_id, week, *, generic: bool) -> str:
    """Client personalization for the recap body.

    Always: add the recap-viewer-team highlight to the rows whose data-rid
    matches window._viewerRid (the highlight used to be baked server-side
    from the session, which is exactly what kept this body out of the
    per-league cache), and wire the League / My Team toggle when a My
    Team view is present. Generic bodies additionally fill the activity,
    AI-column and My Team slots from the cache-only section APIs, polling
    briefly while the server reports the section still warming.
    """
    import json as _json

    qs = (
        "platform=" + str(platform) + "&season=" + str(season)
        + "&league_id=" + str(league_id) + "&week=" + str(week or "")
    )
    fill_js = ""
    if generic:
        fill_js = f"""
      var qs = {_json.dumps(qs)};
      function swapIn(slotSel, htmlText) {{
        var slot = document.querySelector(slotSel);
        if (!slot) return;
        if (!htmlText) {{ slot.remove(); return; }}
        var t = document.createElement('div');
        t.innerHTML = htmlText;
        slot.replaceWith(t.firstElementChild || slot);
      }}
      function fill(url, tries, apply) {{
        fetch(url + '?' + qs).then(function(r) {{ return r.json(); }})
          .then(function(d) {{
            if (d && d.ready) {{ apply(d); return; }}
            if (tries < 8) setTimeout(function() {{ fill(url, tries + 1, apply); }}, 2000);
          }})
          .catch(function() {{
            if (tries < 8) setTimeout(function() {{ fill(url, tries + 1, apply); }}, 3000);
          }});
      }}
      fill('/api/recap-ai-column', 0, function(d) {{
        swapIn('[data-recap-ai-slot]', d.story_html || '');
        swapIn('[data-recap-upnext-slot]', d.upnext_html || '');
      }});
      fill('/api/recap-activity', 0, function(d) {{
        swapIn('[data-recap-activity-slot]', d.html || '');
      }});
      if (rid) {{
        fill('/api/recap-my-team', 0, function(d) {{
          var slot = document.querySelector('[data-recap-myteam-slot]');
          if (!d.has_team) {{ if (slot) slot.remove(); return; }}
          swapIn('[data-recap-myteam-slot]', d.html || '');
          if (d.toggle_html) {{
            var controls = document.querySelector('.recap-hero-controls');
            if (controls && !controls.querySelector('.recap-view-toggle')) {{
              var t = document.createElement('div');
              t.innerHTML = d.toggle_html;
              var tg = t.firstElementChild;
              if (tg) {{
                var sc = controls.querySelector('script');
                controls.insertBefore(tg, sc || null);
              }}
            }}
          }}
          wireViewToggle();
        }});
      }}"""
    return f"""
<script>
(function() {{
  var rid = window._viewerRid;
  if (rid !== undefined && rid !== null && String(rid) !== '') {{
    document.querySelectorAll('.weekly-recap [data-rid]').forEach(function(el) {{
      if (el.getAttribute('data-rid') === String(rid)) {{
        el.classList.add('recap-viewer-team');
      }}
    }});
  }}
  // Bottom-stick rail (approved mock): the CSS stick point reads
  // --rail-h, so all this script does is keep that measurement
  // current. The old version set an inline top once at load; the
  // async activity / story / odds fills then grew the rail and the
  // stale offset clipped its top card. Re-measure on resize, on the
  // timed settle passes, and whenever the rail's contents change
  // (the section fills replace slot nodes inside it).
  var rail = document.querySelector('.weekly-recap .recap-rail');
  function fitRail() {{
    if (!rail) return;
    rail.style.setProperty('--rail-h', rail.offsetHeight + 'px');
  }}
  fitRail();
  window.addEventListener('resize', fitRail);
  setTimeout(fitRail, 600);
  setTimeout(fitRail, 2500);
  if (rail && window.MutationObserver) {{
    new MutationObserver(fitRail).observe(rail, {{ childList: true, subtree: true }});
  }}
  // League / My Team toggle: present only when a My Team view exists
  // (server-rendered in viewer builds, injected by the my-team fill in
  // generic bodies). Switching hides the league layout and swaps the
  // hero's eyebrow / headline / copy / stat strip for the personal set
  // carried on the view root; switching back restores them exactly.
  var leagueHero = null;
  function wireViewToggle() {{
    var toggle = document.querySelector('.weekly-recap .recap-view-toggle');
    var mine = document.querySelector('.weekly-recap .recap-view-myteam');
    if (!toggle || !mine || toggle.__wired) return;
    toggle.__wired = true;
    var eb = document.querySelector('.recap-hero-eyebrow');
    var hd = document.querySelector('.recap-hero-headline');
    var cp = document.querySelector('.recap-hero-copy');
    var st = document.querySelector('.recap-hero-stats');
    function setView(name) {{
      var isMine = name === 'mine';
      // Inline display, not just the hidden attribute: the layout's
      // own display rules would override [hidden] and leave the league
      // view on screen under the personal one.
      document.querySelectorAll('.weekly-recap .recap-layout, .weekly-recap .recap-below, .weekly-recap .recap-league-only').forEach(function(el) {{ el.hidden = isMine; el.style.display = isMine ? 'none' : ''; }});
      mine.hidden = !isMine;
      mine.style.display = isMine ? '' : 'none';
      toggle.querySelectorAll('button').forEach(function(b) {{
        var on = b.getAttribute('data-recap-view') === name;
        b.classList.toggle('is-active', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      }});
      if (!leagueHero) {{
        leagueHero = {{
          eyebrow: eb ? eb.innerHTML : null,
          headline: hd ? hd.innerHTML : null,
          copy: cp ? cp.innerHTML : null,
          stats: st ? st.innerHTML : null
        }};
      }}
      if (isMine) {{
        if (eb) eb.textContent = mine.getAttribute('data-hero-eyebrow') || '';
        if (hd) hd.textContent = mine.getAttribute('data-hero-headline') || '';
        var copyText = mine.getAttribute('data-hero-copy') || '';
        if (!cp && copyText && hd) {{
          cp = document.createElement('p');
          cp.className = 'recap-hero-copy';
          hd.after(cp);
        }}
        if (cp) {{
          cp.textContent = copyText;
          cp.style.display = copyText ? '' : 'none';
        }}
        var hs = mine.querySelector('.recap-myteam-herostats');
        if (st && hs) st.innerHTML = hs.innerHTML;
      }} else {{
        if (eb && leagueHero.eyebrow !== null) eb.innerHTML = leagueHero.eyebrow;
        if (hd && leagueHero.headline !== null) hd.innerHTML = leagueHero.headline;
        if (cp && leagueHero.copy === null) {{ cp.remove(); cp = null; }}
        else if (cp && leagueHero.copy !== null) {{ cp.innerHTML = leagueHero.copy; cp.style.display = ''; }}
        if (st && leagueHero.stats !== null) st.innerHTML = leagueHero.stats;
      }}
      fitRail();
    }}
    toggle.querySelectorAll('button').forEach(function(b) {{
      b.addEventListener('click', function() {{ setView(b.getAttribute('data-recap-view')); }});
    }});
  }}
  wireViewToggle();
{fill_js}
}})();
</script>"""
