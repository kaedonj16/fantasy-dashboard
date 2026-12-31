from __future__ import annotations

import logging
import html
import os
import re
import threading
import time
from collections import OrderedDict
from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo
from itertools import zip_longest
from typing import Dict, List, Any, Optional

from dashboard_services.api import team_avatar, get_nfl_scores_for_date, build_team_game_lookup, \
    get_league_settings
from dashboard_services.platform_api import (
    get_league,
    get_matchups,
    get_users,
    get_rosters,
    get_bracket
)
from utils.utils import (
    load_week_schedule,
    load_teams_index,
    load_week_stats,
    normalize_name,
    from_players_map,
    game_has_started,
    normalize_game_status_from_scoreboard,
    lookup_team_map,
    team_abbr_keys,
    canon_team,
    canonical_teams_index,
    box_score_line_is_trusted,
    player_week_stat_entry,
    overlay_idp_and_k_stats_from_sleeper,
    load_sleeper_week_stats,
    merge_live_stats_into_league_week_stats,
)
from utils.matchup_schedule import lineup_from_roster, _starters_look_like_full_roster
from utils.week_proj import week_proj_map_from_bundles as _week_proj_map_from_bundles

STATUS_NOT_STARTED = "not_started"
STATUS_IN_PROGRESS = "in_progress"
STATUS_FINAL = "final"

# Injury designations (Sleeper players feed ``injury_status`` values,
# compared upper-cased) that mean the player is done for THIS game.
# Only "OUT" qualifies: Questionable / Doubtful players can still
# return, and IR / PUP / NFI are week-level designations a player
# carries into the game, not a mid-game exit. A starter ruled out
# mid-game banks the points he has and carries ZERO remaining
# projection from that moment (Kaedon, 2026-12-20): before this, the
# win-probability model kept his shrinking remaining slice until his
# NFL game went final, pricing points he would never score.
RULED_OUT_INJURY_STATUSES = frozenset({"OUT"})


def is_ruled_out(injury_by_pid, pid) -> bool:
    """True when ``pid`` carries a ruled-out-for-the-game designation
    in an injury-status map ({pid: injury_status}, Sleeper feed shape).
    Tolerant of int/str pid key drift, like the status lookups below."""
    if not injury_by_pid or pid is None:
        return False
    raw = injury_by_pid.get(pid)
    if raw is None:
        raw = injury_by_pid.get(str(pid))
    if raw is None:
        return False
    return str(raw).strip().upper() in RULED_OUT_INJURY_STATUSES


def _live_injury_map() -> dict:
    """Best-effort live {pid: injury_status} from the Sleeper players
    feed, via the shared accessor in utils.ros_rankings (which reads
    app._live_injury_status_map; the slim players index carries no
    injury_status). {} on any failure: surfaces degrade to the
    pre-injury behaviour, never to a crash. Sleeper pids key the feed;
    starters on other platforms are keyed by their Sleeper pid in the
    matchup payloads, and a starter with no feed entry simply has no
    designation, so platforms/feeds without a mid-game Out signal
    degrade to no change for that player."""
    try:
        from utils.ros_rankings import live_injury_status_map
        return live_injury_status_map() or {}
    except Exception:
        return {}

logger = logging.getLogger(__name__)


def streaks_from_matchups_by_week(matchups_by_week, last_final_week) -> dict:
    """Current W/L streak per roster_id, e.g. {'1': 'W4', '2': 'L1'}.

    Walks finalized weeks in order, pairing by (week, matchup_id) winners.
    Ties do not extend a streak. Returns {} when no finalized weeks exist.
    """
    results: dict[str, list[str]] = {}
    try:
        weeks = sorted(
            (wk for wk in (matchups_by_week or {}).keys()
             if isinstance(wk, int) and wk <= int(last_final_week)),
        )
    except (TypeError, ValueError):
        return {}
    for wk in weeks:
        for m in (matchups_by_week or {}).get(wk) or []:
            left = m.get("left") or {}
            right = m.get("right") or {}
            lp = left.get("pts_total")
            rp = right.get("pts_total")
            if not isinstance(lp, (int, float)) or not isinstance(rp, (int, float)):
                continue
            if lp == rp:
                continue
            l_rid = str(left.get("roster_id") or "")
            r_rid = str(right.get("roster_id") or "")
            if not l_rid or not r_rid:
                continue
            if lp > rp:
                results.setdefault(l_rid, []).append("W")
                results.setdefault(r_rid, []).append("L")
            else:
                results.setdefault(l_rid, []).append("L")
                results.setdefault(r_rid, []).append("W")
    streaks: dict[str, str] = {}
    for rid, res in results.items():
        if not res:
            continue
        last = res[-1]
        n = 0
        for r in reversed(res):
            if r == last:
                n += 1
            else:
                break
        streaks[rid] = f"{last}{n}"
    return streaks


def _format_final_game_line(score_str: str, prefix: str) -> str:
    """Final game line once the score is known: 'Final L 24-31 @ LV'.

    The score is the player's team first, opponent second, so the result
    letter reads straight off it (W / L, T for a tie). Falls back to a bare
    'Final' when no score is available, and to the score with no letter when
    the score cannot be parsed.
    """
    _final_tag = "<span class='mb-final-tag'>Final</span>"
    if not score_str:
        return _final_tag
    result = ""
    try:
        mine, theirs = score_str.split("-", 1)
        mine_f, theirs_f = float(mine), float(theirs)
        result = "W" if mine_f > theirs_f else "L" if mine_f < theirs_f else "T"
    except (ValueError, AttributeError):
        result = ""
    return " ".join(x for x in [_final_tag, result, score_str, prefix] if x)


def _week_stats_for_slide(season, w, ensure_sleeper: bool = False) -> dict:
    """Week stats for a matchup slide, with a lazy K/IDP/DEF overlay.

    Completed weeks that were cached before the Sleeper stats-file lookup was
    fixed hold only QB/RB/WR/TE lines, so every kicker and defense rendered as
    "Stats unavailable" and skill players missing from Footballguys had no line
    at all. Those on-disk snapshots are only rebuilt for the live week, so past
    weeks would stay broken until a manual backfill. Overlay the K/IDP/DEF (and
    any missing skill) lines from the week's Sleeper snapshot in memory when they
    are absent -- the underlying index and Sleeper reads are mtime-cached, so
    this stays cheap across the several slides on a page and is never written
    back to disk.

    When ``ensure_sleeper`` is true (the caller knows the week is fully final),
    the week's Sleeper per-player file is fetched once if absent -- finished
    weeks are immutable, so the fetch is a one-time backfill that un-breaks
    both this overlay and the per-player skill gap-fill below.
    """
    if ensure_sleeper:
        try:
            from data_building.external_data.sleeper_bulk_stats import fetch_week_stats
            fetch_week_stats(int(season), int(w))
        except Exception:
            logger.info(
                "[matchups] Sleeper week-stats backfill skipped for season=%s week=%s",
                season, w, exc_info=True,
            )
    week_stats = load_week_stats(season, w) or {}
    if not week_stats:
        return week_stats
    has_k_or_idp = any(
        isinstance(v, dict) and (v.get("K") or v.get("IDP"))
        for v in week_stats.values()
    )
    if has_k_or_idp:
        return week_stats
    try:
        overlay_idp_and_k_stats_from_sleeper(
            league_week_stats=week_stats,
            season=int(season),
            week=int(w),
            teams_index=load_teams_index() or {},
        )
    except Exception:
        logger.info(
            "[matchups] K/IDP/DEF overlay skipped for season=%s week=%s",
            season, w, exc_info=True,
        )
    return week_stats

# ── Live overlay (Matchup page freshness) ────────────────────────────────────
# The matchup slides render from the cached league context, whose points and
# stat lines can trail live games by minutes. ScoreZone stays fresh by
# re-fetching provider matchups on a 12s cache. This overlay applies the same
# freshness at render time -- provider points from that 12s re-fetch, stat
# lines from a fresh Sleeper week-stats fetch (Sleeper's stats endpoint is
# live during games) behind a short in-memory TTL -- current week only, only
# for games live/final today, so the Matchup page (initial render and
# /api/weekly-week polls alike) shows current numbers without rebuilding
# the league context.
# Fail-soft throughout: any failure renders exactly as the cached context did.
_LIVE_OVERLAY_CACHE_TTL = 12  # mirrors ScoreZone's _RZ_LIVE_CACHE_TTL

# Sleeper kicker keys beyond _SLEEPER_TO_WEEKSTATS -- the same set
# _sleeper_skill_stat_line reads when it builds a K line from the feed.
_SLEEPER_K_STAT_KEYS = ("fgm", "fga", "xpm", "xpa", "fgm_yds")

# Sleeper team-defense keys -- the same set _sleeper_skill_stat_line reads
# for a DEF line. The stats payload keys team defenses by team abbreviation
# (and Sleeper leagues use that abbreviation as the DEF starter's pid).
_SLEEPER_DEF_STAT_KEYS = (
    "sack", "int", "pts_allow", "def_td", "fum_rec", "ff", "yds_allow",
    "sack_yd",
)

_LIVE_OVERLAY_POS = ("QB", "RB", "WR", "TE", "K", "DEF", "DST")

# Sleeper's stats endpoint is live during games, but the hub polls every
# 20s per viewer: memoize the forced fetch briefly so a burst of renders
# shares one upstream call. Failures and empty payloads are NOT memoized --
# the next render retries, and the overlay falls back to snapshot lines.
_SLEEPER_LIVE_STATS_TTL = 25.0
_sleeper_live_stats_memo: Dict[tuple, tuple] = {}
# Entry cap for the memo: values are full-week per-player stat dicts and the
# TTL only gates reuse on read -- expired (season, week) entries were never
# swept, so every week ever rendered with the live overlay stayed resident
# for the life of the worker.
_SLEEPER_LIVE_STATS_MEMO_MAX = 8


def _memo_live_stats(key, now: float, data: dict) -> None:
    """Store one live-stats entry, sweeping expired entries and capping the
    memo at the freshest _SLEEPER_LIVE_STATS_MEMO_MAX weeks."""
    for old_key, (ts, _data) in list(_sleeper_live_stats_memo.items()):
        if now - ts >= _SLEEPER_LIVE_STATS_TTL:
            _sleeper_live_stats_memo.pop(old_key, None)
    _sleeper_live_stats_memo[key] = (now, data)
    while len(_sleeper_live_stats_memo) > _SLEEPER_LIVE_STATS_MEMO_MAX:
        oldest = min(
            _sleeper_live_stats_memo,
            key=lambda k: _sleeper_live_stats_memo[k][0],
        )
        _sleeper_live_stats_memo.pop(oldest, None)


def _fetch_sleeper_live_week_stats(season: Any, week: Any) -> dict:
    """Fresh Sleeper per-player stats for one week ({pid: raw stat dict}),
    behind a short in-memory TTL. Returns {} on any failure or empty
    payload so callers fall back to the snapshot lines."""
    try:
        key = (int(season), int(week))
    except (TypeError, ValueError):
        return {}
    now = time.monotonic()
    hit = _sleeper_live_stats_memo.get(key)
    if hit and (now - hit[0]) < _SLEEPER_LIVE_STATS_TTL:
        return hit[1]
    try:
        from data_building.external_data.sleeper_bulk_stats import (
            fetch_week_stats,
        )
        data = fetch_week_stats(key[0], key[1], force=True)
    except Exception:
        logger.debug(
            "[matchups] live overlay Sleeper stats fetch failed", exc_info=True,
        )
        return {}
    if not isinstance(data, dict) or not data:
        return {}
    _memo_live_stats(key, now, data)
    return data


def _sleeper_live_stat_entry(row: dict, pos: str) -> dict:
    """One player's week_stats entry from a raw Sleeper stats row, using the
    same key mapping _sleeper_skill_stat_line trusts (plus its K keys)."""
    entry: Dict[str, Any] = {}
    for src, dst in _SLEEPER_TO_WEEKSTATS.items():
        v = row.get(src)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            entry[dst] = v
    if pos == "K":
        for k in _SLEEPER_K_STAT_KEYS:
            v = row.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                entry[k] = v
    return entry


def _sleeper_live_def_entry(row: dict) -> dict:
    """A team-defense week_stats entry from the Sleeper payload's
    team-abbreviation row. Only the defensive keys are read: the row also
    carries whole-team aggregates (total yards, TDs) that are not the
    defense's line."""
    entry: Dict[str, Any] = {}
    for k in _SLEEPER_DEF_STAT_KEYS:
        v = row.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            entry[k] = v
    return entry


def _live_overlay_game_lookup(team_game_lookup) -> dict:
    """Fresh team -> game lookup for today, via the TTL-cached scores feed
    (the same call ScoreZone's collect makes). Falls back to the caller's
    (context-build-time) lookup when the fresh fetch is unavailable."""
    try:
        today_str = date.today().strftime("%Y%m%d")
        scores_body = get_nfl_scores_for_date(
            today_str, timeout=12, _cache_max_age=_LIVE_OVERLAY_CACHE_TTL,
        ) or {}
        fresh = build_team_game_lookup(scores_body) if scores_body else {}
        if fresh:
            return fresh
    except Exception:
        logger.debug("[matchups] live overlay scores fetch failed", exc_info=True)
    return team_game_lookup or {}


def apply_live_matchup_overlay(
        matchups: List[dict],
        *,
        platform: str,
        league_id: str,
        season: Any,
        week: Any,
        current_week: Any,
        team_game_lookup: Optional[dict] = None,
        scoring_settings: Optional[dict] = None,
) -> tuple[List[dict], Optional[dict]]:
    """Overlay live-fresh points + stat lines onto built matchup dicts.

    Returns ``(matchups, week_stats_overlay)``: matchup copies whose starter /
    bench ``pts`` and team ``pts_total`` come from a fresh provider re-fetch
    (12s cache, the ScoreZone collect call), plus a week_stats-shaped overlay
    of Sleeper live stat lines for ``render_matchup_slide``'s
    ``live_week_stats`` parameter. Provider points are authoritative when
    present (even 0); a player the provider has no actual for falls back to
    points derived from his live stat line with the league's scoring.
    Past/future weeks and days with no live/final game return the inputs
    untouched.
    """
    try:
        return _apply_live_matchup_overlay(
            matchups, platform=platform, league_id=league_id, season=season,
            week=week, current_week=current_week,
            team_game_lookup=team_game_lookup,
            scoring_settings=scoring_settings,
        )
    except Exception:
        logger.info("[matchups] live overlay failed; serving cached data", exc_info=True)
        return matchups, None


def _apply_live_matchup_overlay(
        matchups, *, platform, league_id, season, week, current_week,
        team_game_lookup, scoring_settings,
) -> tuple[List[dict], Optional[dict]]:
    if not matchups or int(week) != int(current_week):
        return matchups, None

    # Player identity straight off the built team blocks (name/pos/team are
    # already resolved there); first occurrence wins.
    player_meta: Dict[str, dict] = {}
    for m in matchups:
        for side_key in ("left", "right"):
            side = m.get(side_key) or {}
            for p in (side.get("starters") or []) + (side.get("bench") or []):
                if not p:
                    continue
                pid = str(p.get("pid") or "")
                if pid and pid not in player_meta:
                    player_meta[pid] = {
                        "name": p.get("name") or "",
                        "pos": str(p.get("pos") or "").upper(),
                        "nfl": str(p.get("nfl") or "").upper(),
                    }
    if not player_meta:
        return matchups, None

    game_lookup = _live_overlay_game_lookup(team_game_lookup)
    games_to_pids: Dict[str, List[str]] = {}
    for pid, meta in player_meta.items():
        if not meta["nfl"]:
            continue
        game = lookup_team_map(game_lookup, meta["nfl"]) or {}
        gid = str(game.get("gameID") or "")
        code = str(game.get("gameStatusCode") or "").strip()
        if gid and code in ("1", "2"):
            games_to_pids.setdefault(gid, []).append(pid)
    if not games_to_pids:
        return matchups, None

    # Fresh points: the exact provider re-fetch ScoreZone's collect makes.
    fresh_by_rid: Dict[str, dict] = {}
    fresh_ok = False
    try:
        rows = get_matchups(
            platform, league_id, int(week), int(season),
            cache_ttl=_LIVE_OVERLAY_CACHE_TTL,
        ) or []
        for row in rows:
            if isinstance(row, dict) and row.get("roster_id") is not None:
                fresh_by_rid[str(row["roster_id"])] = row
        fresh_ok = bool(fresh_by_rid)
    except Exception:
        logger.debug("[matchups] live overlay matchup re-fetch failed", exc_info=True)

    # Fresh stat lines: Sleeper's per-player stats for the current week
    # (the endpoint is live during games), fetched fresh behind a short
    # in-memory TTL and converted with the same mapping the slide's Sleeper
    # gap-fill trusts. Only players in live/final games today get lines.
    lines_by_pid: Dict[str, dict] = {}
    def_entry_by_team: Dict[str, dict] = {}
    if games_to_pids:
        try:
            sleeper_stats = _fetch_sleeper_live_week_stats(season, week)
        except Exception:
            logger.debug(
                "[matchups] live overlay Sleeper stats failed", exc_info=True,
            )
            sleeper_stats = {}
        if sleeper_stats:
            wanted: set = set()
            for pids in games_to_pids.values():
                wanted.update(pids)
            for pid in wanted:
                meta = player_meta[pid]
                pos = meta["pos"]
                if pos not in _LIVE_OVERLAY_POS:
                    continue
                if pos in ("DEF", "DST"):
                    # Team defenses are keyed by team abbreviation in the
                    # payload (Sleeper leagues also use it as the starter's
                    # pid, so try the pid first, then the team codes).
                    team = canon_team(meta["nfl"]) or meta["nfl"]
                    if not team:
                        continue
                    row = None
                    for key in (pid, meta["nfl"], team):
                        cand = sleeper_stats.get(key)
                        if isinstance(cand, dict):
                            row = cand
                            break
                    if row is not None:
                        entry = _sleeper_live_def_entry(row)
                        if entry:
                            def_entry_by_team[team] = entry
                    continue
                row = sleeper_stats.get(pid)
                if not isinstance(row, dict):
                    continue
                entry = _sleeper_live_stat_entry(row, pos)
                if entry:
                    lines_by_pid[pid] = entry

    if not fresh_ok and not lines_by_pid and not def_entry_by_team:
        return matchups, None

    # week_stats-shaped overlay for the slide's stat-line rendering.
    week_stats_overlay: Dict[str, Any] = {}
    for pid, entry in lines_by_pid.items():
        meta = player_meta[pid]
        team = canon_team(meta["nfl"]) or meta["nfl"]
        if not team or not meta["name"]:
            continue
        week_stats_overlay.setdefault(team, {}).setdefault(
            meta["pos"], {},
        )[normalize_name(meta["name"])] = entry
    for team, entry in def_entry_by_team.items():
        # The slide's DEF line sums the team's IDP bucket (see
        # format_player_stats); the fresh team-defense line rides in the
        # "team defense" slot the Sleeper IDP/K overlay already uses, and
        # _merge_live_week_stats swaps it in for the stale bucket sum.
        week_stats_overlay.setdefault(team, {}).setdefault(
            "IDP", {},
        )["team defense"] = entry

    def _overlay_players(players, fresh_pts, state):
        out = []
        for p in players or []:
            if not p:
                out.append(p)
                continue
            np_ = dict(p)
            pid = str(np_.get("pid") or "")
            if pid in fresh_pts:
                if np_.get("pts") != fresh_pts[pid]:
                    state["changed"] = True
                np_["pts"] = fresh_pts[pid]
            elif fresh_ok and pid in lines_by_pid:
                # Provider has no actual for this player but his game is
                # live/final and the live stats feed has him: derive the
                # points from the line with the league's scoring (the
                # shared helper the slide's stale-line guard uses).
                derived = None
                try:
                    from utils.fantasy_scoring import week_stats_line_points
                    derived = week_stats_line_points(
                        lines_by_pid[pid], scoring_settings or {},
                        np_.get("pos") or "",
                    )
                except Exception:
                    derived = None
                if derived is not None:
                    np_["pts"] = round(float(derived), 2)
                    state["changed"] = True
            out.append(np_)
        return out

    def _overlay_side(side):
        if not isinstance(side, dict):
            return side
        new_side = dict(side)
        fresh_row = fresh_by_rid.get(str(side.get("roster_id") or ""))
        fresh_pts: Dict[str, float] = {}
        if fresh_row is not None:
            for k, v in (fresh_row.get("players_points") or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    fresh_pts[str(k)] = float(v)
        state = {"changed": False}
        new_side["starters"] = _overlay_players(side.get("starters"), fresh_pts, state)
        if side.get("bench") is not None:
            new_side["bench"] = _overlay_players(side.get("bench"), fresh_pts, state)
        row_points = fresh_row.get("points") if fresh_row is not None else None
        if isinstance(row_points, (int, float)) and not isinstance(row_points, bool):
            new_side["pts_total"] = float(row_points)
        elif state["changed"]:
            starters = [p for p in new_side["starters"] if p]
            if starters and all(
                isinstance(p.get("pts"), (int, float)) and not isinstance(p.get("pts"), bool)
                for p in starters
            ):
                new_side["pts_total"] = round(
                    sum(float(p["pts"]) for p in starters), 2,
                )
        return new_side

    new_matchups = []
    for m in matchups:
        nm = dict(m)
        nm["left"] = _overlay_side(m.get("left"))
        nm["right"] = _overlay_side(m.get("right"))
        new_matchups.append(nm)
    return new_matchups, (week_stats_overlay or None)


def _merge_live_week_stats(week_stats: dict, overlay: dict) -> dict:
    """Merge a live Sleeper overlay into a slide's week_stats copy.

    The underlying week_stats dict is shared (mtime-cached), so the buckets
    the overlay touches are copied before the merge stamps its
    ``_src: "sleeper_live"`` trust marker onto the merged entries. A fresh
    team-defense entry replaces the team's whole IDP bucket: the slide's
    DEF line sums that bucket, so keeping the snapshot's stale individual
    lines alongside the fresh team total would double-count the defense.
    """
    merged = dict(week_stats or {})
    for team, pos_map in (overlay or {}).items():
        team_bucket = dict(merged.get(team) or {})
        for pos in pos_map or {}:
            if isinstance(team_bucket.get(pos), dict):
                team_bucket[pos] = dict(team_bucket[pos])
        if "team defense" in ((pos_map or {}).get("IDP") or {}):
            team_bucket["IDP"] = {}
        merged[team] = team_bucket
    merge_live_stats_into_league_week_stats(merged, overlay, src="sleeper_live")
    return merged


# NFL regulation clock: 4 quarters of 15 minutes.
_QUARTERS = 4
_QUARTER_MINUTES = 15.0
_REGULATION_MINUTES = _QUARTERS * _QUARTER_MINUTES  # 60


def _parse_quarter(period_raw: Any) -> Optional[int]:
    """Parse a game's current quarter. Returns 1-4 for regulation, 5+ for OT,
    or None when the period can't be read."""
    s = str(period_raw or "").strip().upper()
    if not s:
        return None
    if s.startswith("OT") or "OVERTIME" in s:
        return _QUARTERS + 1
    if "HALF" in s:  # "Halftime" / "Half" -> end of the 2nd quarter
        return 2
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def _parse_clock_minutes(clock_raw: Any) -> Optional[float]:
    """Minutes (as a float) left on the game clock in the current quarter, from a
    'MM:SS' string. Returns None when the clock can't be parsed."""
    s = str(clock_raw or "").strip().upper()
    if not s:
        return None
    if "HALF" in s or "END" in s:
        # Between-period text ("Halftime", "End of 2nd"): no time on the clock.
        return 0.0
    if ":" not in s:
        return None
    mm, _, ss = s.partition(":")
    try:
        minutes = int(mm)
        seconds = int("".join(ch for ch in ss if ch.isdigit()) or 0)
    except ValueError:
        return None
    return minutes + seconds / 60.0


def game_fraction_remaining(game: Optional[dict]) -> Optional[float]:
    """Fraction of NFL regulation time left in a game, in [0.0, 1.0].

    1.0 = not yet kicked off, 0.0 = final. Used to blend a player's live actual
    points with their remaining pregame projection into a live projected final:
    ``live_final = actual + pregame_proj * fraction_remaining``.

    Returns None when the game is live but its clock/quarter can't be read, so
    callers can fall back to prior behaviour instead of guessing.
    """
    if not isinstance(game, dict):
        return None
    code = str(game.get("gameStatusCode") or "").strip()
    if code == "2":  # final
        return 0.0
    if code == "0":  # scheduled / not started
        return 1.0

    # Live (code "1"), or unknown code but possibly carrying clock data.
    ls = game.get("lineScore") if isinstance(game.get("lineScore"), dict) else {}
    period = _parse_quarter(ls.get("period") or ls.get("quarter"))
    clock = _parse_clock_minutes(game.get("gameClock"))

    if period is None:
        # Live game with no usable quarter signal: don't guess.
        return None
    if period > _QUARTERS:
        # Overtime: regulation is spent; treat as essentially over.
        return 0.02

    mins_left_in_quarter = clock if clock is not None else _QUARTER_MINUTES
    mins_left_in_quarter = max(0.0, min(_QUARTER_MINUTES, mins_left_in_quarter))
    remaining = mins_left_in_quarter + (_QUARTERS - period) * _QUARTER_MINUTES
    return max(0.0, min(1.0, remaining / _REGULATION_MINUTES))


def resolve_team_game(
    nfl: Any,
    team_game_lookup: Optional[dict],
    team_schedule_lookup: Optional[dict] = None,
) -> Optional[dict]:
    """Find an NFL team's game dict, preferring the live scoreboard lookup and
    falling back to the static week schedule."""
    if not nfl:
        return None
    tc = str(nfl).upper()
    game = None
    if team_game_lookup:
        game = lookup_team_map(team_game_lookup, tc)
    if game is None and team_schedule_lookup:
        game = lookup_team_map(team_schedule_lookup, tc)
    return game


# --- Live projected-finish model -------------------------------------------
# A player's live projected final anchors on his pregame projection and
# moves by a *shrunk* version of his to-date surplus:
#
#     surplus = actual - pregame_proj * elapsed
#     final   = pregame_proj + belief(elapsed) * surplus
#
# where belief grows from 0 at kickoff to 1 at the final whistle, so an
# on-pace player sits exactly on his pregame number all game, a hot
# start lifts the finish by only part of the surplus early (more of it
# as the game proves it is real), and at fraction 0 the finish is the
# actual, exactly.
#
# This replaces the banked-plus-remaining model (actual + pregame rate
# for the time left, blended toward extrapolating the observed scoring
# pace), which systematically overshot for hot starters (Kaedon,
# 2026-12-13, Week 14 Blackedraw: Riley's four live BUF/GB starters
# projected 79.1 combined on this site vs 63.3 on Sleeper, and his team
# 174.5 vs 158.7, while the other side, with no live players, matched
# Sleeper to the decimal). That model kept every banked point *and*
# the full remaining rate, and its pace term treated banked touchdowns
# as a repeating rate, projecting a first-quarter TD a second time.
# Anchoring regresses the remaining expectation toward the pregame
# total instead: a scored TD bumps the finish a little, it is never
# re-projected. The shrink applies at every position; lumpy K/DEF
# scoring is exactly what a surplus shrink is for.
_SURPLUS_BELIEF_EXP = 0.65  # belief(elapsed) = elapsed ** this; <1 believes early surplus faster, still 0 at kickoff and 1 at the whistle


def live_final_from_frac(
    actual: float,
    pregame_proj: float,
    frac: Any,
    pos: str = "",
) -> float:
    """Live projected final points, given the fraction of regulation remaining.

    Pregame-anchored surplus shrink (see the model note above): the
    finish is the pregame projection plus belief(elapsed) times the
    to-date surplus over pregame pace. ``pos`` is accepted for call
    compatibility and no longer gates the model. An unreadable fraction
    returns the pregame projection unchanged. The finish never drops
    below the banked actual plus half the remaining pregame rate: a
    player who has lapped his projection is still on the field getting
    snaps, so his remaining expectation floors at half his pregame
    rate for the time left instead of shrinking toward zero.
    """
    try:
        r = float(frac)
    except (TypeError, ValueError):
        return float(pregame_proj or 0.0)
    r = max(0.0, min(1.0, r))
    actual = float(actual or 0.0)
    pregame_proj = float(pregame_proj or 0.0)

    elapsed = 1.0 - r
    surplus = actual - pregame_proj * elapsed
    belief = elapsed ** _SURPLUS_BELIEF_EXP if elapsed > 0.0 else 0.0
    final = pregame_proj + belief * surplus
    return max(final, actual + 0.5 * pregame_proj * r)


def live_projected_final(
    actual: float,
    pregame_proj: float,
    game: Optional[dict],
    *,
    pos: str = "",
) -> float:
    """Live projected final for a player, resolving game progress from ``game``.

    Falls back to the pregame projection when progress is unknown, and to the
    actual once the game is final (fraction 0)."""
    frac = game_fraction_remaining(game)
    if frac is None:
        return float(pregame_proj or 0.0)
    return live_final_from_frac(actual, pregame_proj, frac, pos)


def make_frac_lookup(
    team_game_lookup: Optional[dict],
    team_schedule_lookup: Optional[dict] = None,
):
    """Build a ``fn(starter_dict) -> Optional[float]`` that returns the fraction
    of regulation left in that starter's NFL game (None when undeterminable).
    Used to make live totals and win probability track games as they play."""

    def _frac(p: Optional[dict]) -> Optional[float]:
        game = resolve_team_game(
            (p or {}).get("nfl"), team_game_lookup, team_schedule_lookup,
        )
        return game_fraction_remaining(game)

    return _frac


def _game_margin_for_team(game: Optional[dict], team_code: Any) -> Optional[float]:
    """Signed NFL score margin for ``team_code`` in ``game`` (team points
    minus opponent points), or None when the game is not live or its score
    cannot be read. Only live games carry a meaningful script signal."""
    if not isinstance(game, dict):
        return None
    if str(game.get("gameStatusCode") or "").strip() != "1":
        return None
    tc = str(team_code or "").upper()
    home = str(game.get("home") or "").upper()
    away = str(game.get("away") or "").upper()
    try:
        home_pts = float(game.get("homePts"))
        away_pts = float(game.get("awayPts"))
    except (TypeError, ValueError):
        return None
    if tc and tc == home:
        return home_pts - away_pts
    if tc and tc == away:
        return away_pts - home_pts
    return None


def make_margin_lookup(
    team_game_lookup: Optional[dict],
    team_schedule_lookup: Optional[dict] = None,
):
    """Build a ``fn(starter_dict) -> Optional[float]`` that returns the signed
    NFL score margin of that starter's team in its live game (positive when
    his team leads). Companion to ``make_frac_lookup`` over the same game
    lookups; schedule-fallback games carry no live score, so they yield None.
    Used only by win probability's game-script adjustment."""

    def _margin(p: Optional[dict]) -> Optional[float]:
        game = resolve_team_game(
            (p or {}).get("nfl"), team_game_lookup, team_schedule_lookup,
        )
        return _game_margin_for_team(game, (p or {}).get("nfl"))

    return _margin


def _proj_value_for_pid(
    week_proj_map: Dict[str, Any],
    pid: Any,
    *,
    raw_week_map: Optional[Dict[str, Any]] = None,
    scoring_settings: Optional[Dict[str, Any]] = None,
    pos: str = "",
) -> float:
    """Resolve one player's weekly projection, with Scout-style raw fallback."""
    if pid is None:
        return 0.0
    key = str(pid)
    if key in week_proj_map:
        try:
            return float(week_proj_map.get(key) or 0.0)
        except (TypeError, ValueError):
            pass
    if pid in week_proj_map and pid != key:
        try:
            return float(week_proj_map.get(pid) or 0.0)
        except (TypeError, ValueError):
            pass
    if raw_week_map:
        try:
            from utils.fantasy_scoring import weekly_projection_points
            pts = weekly_projection_points(
                raw_week_map, key, scoring_settings or {}, pos or "",
            )
            if pts is not None:
                return float(pts)
        except Exception:
            logging.getLogger(__name__).debug(
                "suppressed projection fallback", exc_info=True,
            )
    return 0.0


# ── Shared slide lookups ──────────────────────────────────────────────────
# A non-compact slide needs the teams index, the offense rankings derived
# from it, and the week's team->game schedule lookup. None of them depend on
# the matchup being rendered, yet render_matchup_slide used to rebuild all
# three for every slide, and build_slide_proj_lookups rebuilt the schedule
# lookup again for each League Scores / Scout / Lineup surface (and the
# whole set repeated on every weekly-week poll). Build them once per
# (season, week, source-file state) and share: the memo is keyed on the
# teams-index and schedule file signatures, so a refreshed data file
# rebuilds exactly once, and on the builder functions themselves, so a
# swapped loader (tests monkeypatch these module functions) never reads a
# stale entry. The key must hold the function objects, not id()s: an id is
# just an address, and once a swapped-out builder is garbage-collected a
# new builder can be allocated at the same address, resurrecting the stale
# entry under a different loader (flaky CI failure of
# test_bye_metadata_still_applies_when_no_game_and_no_points, 2026-12-26:
# the slide read the previous test's schedule lookup, resolved a game for
# a bye player, and the BYE badge vanished). Holding the references keeps
# each builder alive while its entry lives, so its identity cannot be
# reused. Bounded LRU; every consumer treats the values as read-only
# (rank/lookup .get() calls only).
_SLIDE_LOOKUPS_MAX = 8
_SLIDE_LOOKUPS: "OrderedDict[tuple, tuple]" = OrderedDict()
_SLIDE_LOOKUPS_LOCK = threading.Lock()


def _slide_source_sig(path) -> Optional[tuple]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def slide_shared_lookups(season, w):
    """(teams_index, offense_ranks, team_schedule_lookup) for (season, w),
    built once per source-file state and shared by every slide render and
    slide-projection lookup in the process."""
    from utils.data_cache import path_teams_index, path_week_schedule

    teams_path = path_teams_index()
    sched_path = path_week_schedule(season, w)

    def _key():
        return (
            str(season), str(w),
            _slide_source_sig(teams_path), _slide_source_sig(sched_path),
            load_teams_index, build_offense_rankings,
            load_week_schedule, build_team_schedule_lookup,
        )

    with _SLIDE_LOOKUPS_LOCK:
        hit = _SLIDE_LOOKUPS.get(_key())
        if hit is not None:
            _SLIDE_LOOKUPS.move_to_end(_key())
            return hit
    teams_index = load_teams_index()
    offense_ranks = build_offense_rankings(teams_index)
    team_schedule_lookup = build_team_schedule_lookup(load_week_schedule(season, w))
    value = (teams_index, offense_ranks, team_schedule_lookup)
    # Re-key on the post-build signatures: load_week_schedule may have
    # fetched a missing schedule file into existence during the build.
    key = _key()
    with _SLIDE_LOOKUPS_LOCK:
        _SLIDE_LOOKUPS[key] = value
        _SLIDE_LOOKUPS.move_to_end(key)
        while len(_SLIDE_LOOKUPS) > _SLIDE_LOOKUPS_MAX:
            _SLIDE_LOOKUPS.popitem(last=False)
    return value


def build_slide_proj_lookups(
    season: Any,
    w: Any,
    proj_week: Any,
    projections: Dict[str, Any],
    team_game_lookup: Optional[dict],
    scoring_settings: Optional[Dict[str, Any]] = None,
):
    """Build the projection lookups the matchup slide uses.

    Returns ``(week_proj_map, pid_proj, frac_lookup)``:

    - ``pid_proj(pid, pos)`` is the scoring-settings-aware, position-aware
      projection lookup with the raw-weekly-file fallback (same source
      Scout uses) when the bundle is empty or a starter pid is missing.
    - ``frac_lookup(starter)`` returns the fraction of that starter's NFL
      game still to play so in-progress players blend banked points with
      remaining projection, using the week schedule as fallback.

    Shared by the matchup carousel (``render_matchup_slide``) and the
    League Scores tab (``build_league_scores_list``) so both surfaces
    always agree on live totals. Previously the League Scores embed used
    neither lookup and undercounted projections for players missing from
    the bundle or mid-game.
    """
    team_schedule_lookup = slide_shared_lookups(season, w)[2]
    # For future-week previews, today's live scores are from a different week
    # (e.g., viewing Week 5 on Tuesday shows Week 4 MNF finals). Ignore final
    # games from the live lookup so player rows fall back to the upcoming
    # matchup schedule. In-progress games are kept: they drive the live
    # projected-finish blend.
    proj = int(w or 0) > int(proj_week or 0)
    if proj and team_game_lookup:
        slide_game_lookup = {
            k: g for k, g in team_game_lookup.items()
            if str((g or {}).get("gameStatusCode") or "").strip() != "2"
        }
    else:
        slide_game_lookup = team_game_lookup
    frac_lookup = make_frac_lookup(slide_game_lookup, team_schedule_lookup)

    week_proj_map = _week_proj_map_from_bundles(projections, w)
    # Lazy raw-file fallback when the bundle is empty or a starter pid is
    # missing -- common for Yahoo where scoreboard rows omit lineups and the
    # first paint races projection hydration.
    _raw_week_proj: Optional[Dict[str, Any]] = None

    def _raw_week_map() -> Dict[str, Any]:
        nonlocal _raw_week_proj
        if _raw_week_proj is None:
            try:
                from utils.utils import load_week_projection
                _raw_week_proj = load_week_projection(int(season), int(w)) or {}
            except Exception:
                _raw_week_proj = {}
        return _raw_week_proj

    def _pid_proj(pid: Any, pos: str = "") -> float:
        mapped = _proj_value_for_pid(
            week_proj_map, pid,
            raw_week_map=None, scoring_settings=scoring_settings, pos=pos,
        )
        if mapped != 0.0 or (pid is not None and str(pid) in week_proj_map):
            return mapped
        # Bundle miss (or explicit absence): try the raw weekly file once.
        return _proj_value_for_pid(
            week_proj_map, pid,
            raw_week_map=_raw_week_map(),
            scoring_settings=scoring_settings, pos=pos,
        )

    return week_proj_map, _pid_proj, frac_lookup


def _allow_live_game_indicators(viewed_season) -> bool:
    """Live pulse/dot only during regular season or playoffs for the current NFL year."""
    from dashboard_services.api import get_nfl_state

    state = get_nfl_state() or {}
    nfl_season = int(state.get("season") or 0)
    season_type = (state.get("season_type") or "").lower()
    try:
        viewed = int(viewed_season or 0)
    except (TypeError, ValueError):
        return False
    if not nfl_season or viewed != nfl_season:
        return False
    return season_type in ("reg", "post")


def _synthetic_week_matchups(rosters: List[dict], week: int) -> List[dict]:
    from utils.matchup_schedule import synthetic_week_matchups
    return synthetic_week_matchups(rosters, week)


def _normalize_starter_slots(raw: list) -> list:
    """Normalize a provider's starter-id list, preserving empty slots.

    Empty slots (None, "", or Fleaflicker's "0") become None placeholders so
    the list stays aligned with roster_positions order. Filtering them out
    shifts every later player up a row, which misaligns the lineup-slot
    badges on the matchup card.
    """
    return [None if s is None or str(s).strip() in ("", "0") else s for s in (raw or [])]


def _canonical_slot_order(roster_positions) -> list:
    """Canonical display order for lineup slots, bench/reserve slots dropped.

    Some providers report slots in slot-id order rather than display order
    (ESPN: QB, RB, RB, WR, WR, TE, DEF, K, BN.., IR, FLEX), which put the
    FLEX chip on the wrong row and left a phantom IR slot shifting the
    K/DEF rows. This stable-sorts the non-bench slots by canonical rank
    (QB, RB, WR, TE, FLEX, K, DEF); providers that already report display
    order (Sleeper, Yahoo) are unchanged because the sort is stable.
    Self-contained: rank map lives inside the function so AST-extraction
    tests can exec it standalone.
    """
    _rank = {
        "QB": 0, "RB": 1, "WR": 2, "TE": 3,
        "FLEX": 4, "RB/WR/TE": 4, "W/R/T": 4, "RB_WR": 4, "WR_TE": 4,
        "SUPER_FLEX": 4, "SF": 4, "OP": 4,
        "K": 5, "DEF": 6, "D/ST": 6, "DST": 6,
    }
    _skip = {"BN", "BE", "BENCH", "IR", "NA", "INACTIVE", "RESERVE", "ER", "RES"}
    slots = [
        str(s).upper()
        for s in (roster_positions or [])
        if str(s).upper() not in _skip
    ]
    return sorted(slots, key=lambda s: _rank.get(s, 99))


def _realign_starters_to_slots(starters, slot_order) -> list:
    """Realign a starter list to slot order by position eligibility.

    ESPN omits empty lineup slots, so a team with an empty slot sends a
    SHORTER starter list with no placeholder; pairing it by index shifts
    every row below the gap (see _normalize_starter_slots, which only
    preserves placeholders when the provider sends them). This walks the
    canonical slot order and pops the first remaining starter whose
    position is eligible for each slot; empty slots become None. Starters
    whose position matches no slot are appended at the end (chip falls
    back to the player's own position there). Lists that already cover
    the slots (full or placeholder lists) pass through untouched.
    Self-contained: eligibility map lives inside the function so
    AST-extraction tests can exec it standalone.
    """
    starters = list(starters or [])
    slots = list(slot_order or [])
    real = [s for s in starters if s]
    if len(real) >= len(slots):
        return starters

    def _norm(x):
        return str(x or "").upper().replace(" ", "")

    _flex_pos = {"RB", "WR", "TE"}
    _def_pos = {"DEF", "D/ST", "DST"}

    def _eligible(pos, slot):
        p = _norm(pos)
        s = _norm(slot)
        if s == "QB":
            return p == "QB"
        if s == "RB":
            return p == "RB"
        if s == "WR":
            return p == "WR"
        if s == "TE":
            return p == "TE"
        if s in ("FLEX", "RB/WR/TE", "W/R/T", "RB_WR", "WR_TE"):
            return p in _flex_pos
        if s in ("SUPER_FLEX", "SF", "OP"):
            return p in _flex_pos or p == "QB"
        if s == "K":
            return p == "K"
        if s in _def_pos:
            return p in _def_pos
        return p == s and bool(p)

    remaining = list(real)
    out = []
    for slot in slots:
        hit = None
        for s in remaining:
            pos = s.get("pos") if isinstance(s, dict) else None
            if _eligible(pos, slot):
                hit = s
                break
        if hit is not None:
            remaining.remove(hit)
        out.append(hit)
    out.extend(remaining)
    return out


def _slot_chip(slot: str, left_p: str, right_p: str) -> tuple:
    """(css_class, label) for the centre-rail chip: the *lineup slot*.

    FLEX and SUPER_FLEX rows read FLEX / SF even though the two players
    in them are different positions; ordinary slots read QB/RB/WR/TE/K/
    D/ST. Unknown or missing slot data falls back to a player's real
    position (the old behaviour). Module-level (no closure state) so
    tests can assert chip output directly.
    """
    s = (slot or "").upper()
    if s == "FLEX":
        return "FLEX", "FLEX"
    if s == "SUPER_FLEX":
        return "SF", "SF"
    if s in ("QB", "RB", "WR", "TE", "K"):
        return s, s
    if s in ("DEF", "DST"):
        return "DEF", "D/ST"
    p = left_p or right_p or ""
    if p in ("DEF", "DST"):
        return "DEF", "D/ST"
    return p, p


_RAW_MATCHUPS_UNSET = object()


def build_matchup_preview(
        league_id: str,
        week: int,
        roster_map: Dict[str, str],
        players_map: Dict[str, Dict[str, str]],
        season: str,
        platform: str,
        live_cache_ttl: Optional[float] = None,
        raw_matchups=_RAW_MATCHUPS_UNSET,
        league_settings: Optional[dict] = None
) -> List[dict]:
    # live_cache_ttl is passed ONLY by the live-preview call chain
    # (routes/user_pages_bp._compute_live_matchups: Portfolio live cards +
    # League Scores). It bounds the provider read to ScoreZone's freshness
    # (12s) instead of the provider ttl_cache default (300s) that otherwise
    # leaves live totals minutes behind. Every other caller (ctx builds via
    # build_matchups_by_week, next-week recap) leaves it None, so their
    # provider reads are unchanged.
    #
    # raw_matchups is passed ONLY by build_tables' deduped provider pass
    # (via build_matchups_by_week): the caller already fetched this week's
    # raw provider rows for its weekly-scores view, so the preview is built
    # from those exact rows instead of a second get_matchups call for the
    # same week. An empty list is a real supplied value (the caller's fetch
    # failed or returned nothing -- the synthetic-matchup fallback below
    # runs exactly as it does for an empty provider response); the unset
    # sentinel means "fetch it yourself", which is every other caller.
    if raw_matchups is not _RAW_MATCHUPS_UNSET:
        mlist = list(raw_matchups or [])
    else:
        try:
            if live_cache_ttl is not None:
                mlist = get_matchups(
                    platform, league_id, week, season,
                    cache_ttl=live_cache_ttl,
                ) or []
            else:
                mlist = get_matchups(platform, league_id, week, season) or []
        except Exception as e:
            # 404s are expected for future weeks - log at debug level without traceback
            # Other errors get full warning with traceback for investigation
            is_404 = getattr(e, 'response', None) and getattr(e.response, 'status_code', None) == 404
            logger = logging.getLogger(__name__)
            if is_404:
                logger.debug(
                    "get_matchups 404 (future week) platform=%s league=%s week=%s; synthesizing",
                    platform, league_id, week,
                )
            else:
                logger.warning(
                    "get_matchups failed platform=%s league=%s week=%s; synthesizing",
                    platform, league_id, week, exc_info=True,
                )
            mlist = []

    # Pre-fetch users/rosters once instead of per team
    users = get_users(platform, league_id, season) or []
    rosters = get_rosters(platform, league_id, season) or []

    # Dynasty leagues often keep a pending rookie draft after the NFL season
    # starts. Some platforms still return an empty matchup feed for Week 1+
    # until that draft finishes. Synthesize a deterministic round-robin so the
    # Season Hub Matchups tab is never blank once the league is in-season.
    # Yahoo publishes the full-season scoreboard; inventing opponents here is
    # how Yahoo pairings drifted from the real Yahoo matchup page.
    if not mlist and rosters and str(platform or "").lower() != "yahoo":
        mlist = _synthetic_week_matchups(rosters, week)
        if not mlist:
            return []
    elif not mlist:
        return []

    # Pull league settings to find playoff start week. Callers that fan
    # this build out over a thread pool (build_matchups_by_week) pass the
    # settings explicitly: the ambient league context lives in Flask's g
    # (or a thread-local outside a request), so a worker thread reads it
    # as empty, playoff_week_start comes back 0, and the playoff branch
    # below never fires -- playoff weeks then pair by the provider's raw
    # matchup_id instead of the bracket. Fall back to the ambient read
    # only when no settings were passed (direct in-request callers).
    settings = league_settings if league_settings is not None else (get_league_settings() or {})
    playoff_week_start = int(settings.get("playoff_week_start") or 0)
    if not playoff_week_start:
        # Last resort, independent of thread state: derive the field from
        # the league object itself. The settings above are ambient (Flask
        # g / thread-local) unless a caller passed them explicitly, and
        # the dashboard build path (ensure_weekly_bits, on a local-cache
        # hit or a Redis hydrate) runs in a request thread where nothing
        # ever synced them -- so the capture in build_matchups_by_week
        # hands over {} there and the playoff branch below never fires.
        # Only providers whose get_league returns a "settings" dict
        # carrying the field contribute (Sleeper, MFL, Fleaflicker);
        # ESPN/Yahoo return no settings dict, so their behavior is
        # unchanged. Sleeper's underlying fetch is ttl-cached, so this
        # stays cheap, and it only runs when the field is missing.
        try:
            _league_obj = get_league(platform, league_id, season) or {}
            _league_settings = _league_obj.get("settings") or {}
            playoff_week_start = int(_league_settings.get("playoff_week_start") or 0)
        except Exception:
            playoff_week_start = 0

    # Brackets (always defined)
    winners_bracket: List[dict] = []
    losers_bracket: List[dict] = []
    if playoff_week_start and week >= playoff_week_start:
        winners_bracket = get_bracket(platform, league_id, "winners", season) or []
        losers_bracket = get_bracket(platform, league_id, "losers", season) or []

    # figure out league size from rosters / roster_map
    if rosters:
        num_teams = len({str(r.get("roster_id")) for r in rosters})
    else:
        num_teams = len(roster_map) if roster_map else 0

    # expected number of head-to-head games in regular season
    expected_matchups = max(1, num_teams // 2) if num_teams else None

    # Precompute maps for fast lookup
    owner_id_by_rid: Dict[str, Optional[str]] = {}
    record_by_rid: Dict[str, tuple[int, int]] = {}
    for r in rosters:
        rid_str = str(r.get("roster_id"))
        owner_id_by_rid[rid_str] = r.get("owner_id")
        r_settings = r.get("settings") or {}
        record_by_rid[rid_str] = (
            r_settings.get("wins", 0),
            r_settings.get("losses", 0),
        )

    # Standings rank (1 = best) for the matchup header meta, e.g.
    # "2-0 • @hoodiekj1 (#2)". Sorted by wins, then points-for; teams tied
    # on both share the rank (competition ranking).
    def _roster_sort_key(r: dict) -> tuple:
        s = r.get("settings") or {}
        fpts = float(s.get("fpts", 0) or 0) + float(s.get("fpts_decimal", 0) or 0) / 100.0
        return (-int(s.get("wins", 0) or 0), -fpts)

    rank_by_rid: Dict[str, int] = {}
    _prev_key: Optional[tuple] = None
    for _i, _r in enumerate(sorted(rosters, key=_roster_sort_key), start=1):
        _key = _roster_sort_key(_r)
        if _key != _prev_key:
            _rank = _i
            _prev_key = _key
        rank_by_rid[str(_r.get("roster_id"))] = _rank

    username_by_owner: Dict[str, Optional[str]] = {
        u["user_id"]: u.get("display_name") for u in users if "user_id" in u
    }
    users_by_rid: Dict[str, dict] = {
        str(u.get("roster_id")): u for u in users if u.get("roster_id") is not None
    }

    avatar_cache: Dict[str, Any] = {}
    roster_by_owner: Dict[Optional[str], dict] = {r.get("owner_id"): r for r in rosters}
    roster_by_rid: Dict[str, dict] = {str(r.get("roster_id")): r for r in rosters}

    def get_avatar_for_rid(rid: str) -> Any:
        if rid not in avatar_cache:
            avatar_cache[rid] = team_avatar(platform, roster_by_rid.get(rid), users)
        return avatar_cache[rid]

    def _to_int(x) -> Optional[int]:
        try:
            return int(x)
        except (TypeError, ValueError):
            return None


    def _pinfo(pid: str, pts_map: Dict[str, float]) -> dict:
        base = from_players_map(pid, players_map)
        pts = pts_map.get(pid) if pts_map else None
        return {
            "pid": pid,
            "name": base["name"],
            "pos": base["pos"],
            "nfl": base["nfl"],
            "pts": pts,
        }

    def _team_block_from_match_row(row: dict) -> dict:
        rid = str(row.get("roster_id"))
        # Keep empty slots as None placeholders so the list stays aligned with
        # roster_positions order (see _normalize_starter_slots).
        starters_raw = _normalize_starter_slots(row.get("starters"))
        # Exclude the None placeholders (and any other non-player entries) from
        # the historical check so unresolved boxscores don't masquerade as
        # valid lineups.
        real_starters = [s for s in starters_raw if s]
        # Keep whether the provider supplied a real weekly lineup before the
        # display-only current-roster fallback below. Historical consumers must
        # never mistake today's roster for the lineup started in an earlier week.
        lineup_is_historical = bool(real_starters) and not _starters_look_like_full_roster(
            real_starters, row.get("players") or []
        )
        starter_set = {str(s) for s in starters_raw if s}
        all_players = [str(p) for p in (row.get("players") or []) if p]
        bench_raw = [p for p in all_players if p not in starter_set]
        pts_map = {str(k): v for k, v in (row.get("players_points") or {}).items()}

        roster = roster_by_rid.get(rid) or {}
        if not roster:
            oid = owner_id_by_rid.get(rid)
            if oid:
                roster = next((r for r in rosters if str(r.get("owner_id")) == str(oid)), {})
        # A provider's week-specific player list is authoritative.  Never
        # replace an empty/malformed historical assignment with today's roster:
        # that silently turns traded players and bench slots into starters.
        if _starters_look_like_full_roster(starters_raw, all_players):
            starters_raw = []
            starter_set = set()
            bench_raw = list(all_players)
        need_roster_lineup = not starters_raw and not all_players
        if need_roster_lineup and roster:
            starters_raw, bench_raw = lineup_from_roster(roster)
            all_players = [str(p) for p in (roster.get("players") or []) if p] or all_players

        s_infos: List[dict] = [_pinfo(str(pid), pts_map) if pid else None for pid in starters_raw]
        b_infos: List[dict] = [_pinfo(str(pid), pts_map) for pid in bench_raw]
        pts_total = float(row["points"]) if isinstance(row.get("points"), (int, float)) else None
        proj_total = None
        raw_proj = row.get("projected_points")
        if isinstance(raw_proj, (int, float)):
            proj_total = float(raw_proj)

        wins, losses = record_by_rid.get(rid, (0, 0))
        owner_id = owner_id_by_rid.get(rid)
        user = users_by_rid.get(rid) or (
            next((u for u in users if u.get("user_id") == owner_id), None) if owner_id else None
        )
        username = (user or {}).get("display_name")

        return {
            "name": roster_map.get(rid, f"Roster {rid}"),
            "roster_id": rid,
            "owner_id": owner_id,
            "starters": s_infos,
            "lineup_is_historical": lineup_is_historical,
            "bench": b_infos,
            "pts_total": pts_total,
            "proj_total": proj_total,
            "avatar": get_avatar_for_rid(rid),
            "record": f"{wins}-{losses}",
            "rank": rank_by_rid.get(rid),
            "username": username,
        }

    def _team_block_tbd(rid: Optional[int | str]) -> dict:
        rid_str = str(rid) if rid is not None else None
        name = "TBD"
        record = "-"

        if rid_str and rid_str in roster_map:
            name = roster_map[rid_str]
        if rid_str and rid_str in record_by_rid:
            w, l = record_by_rid[rid_str]
            record = f"{w}-{l}"

        owner_id = owner_id_by_rid.get(rid_str)
        user = users_by_rid.get(rid_str) if rid_str else None
        return {
            "name": name,
            "roster_id": rid_str,
            "owner_id": owner_id,
            "starters": [],
            "pts_total": None,
            "avatar": get_avatar_for_rid(rid_str) if rid_str else None,
            "record": record,
            "rank": rank_by_rid.get(rid_str) if rid_str else None,
            "username": (user or {}).get("display_name") if user else (
                username_by_owner.get(owner_id) if owner_id else None
            ),
        }

    # ------------------------------------------------------------------
    # PLAYOFF BRANCH – winners + losers bracket
    # ------------------------------------------------------------------
    is_playoff_week = (
            bool(playoff_week_start)
            and week >= playoff_week_start
            and (winners_bracket or losers_bracket)
    )

    if is_playoff_week:
        # Map roster_id -> matchup row for this fantasy week
        by_rid: Dict[str, dict] = {}
        for row in mlist:
            rid_str = str(row.get("roster_id"))
            if rid_str not in by_rid:
                by_rid[rid_str] = row

        all_brackets = list(winners_bracket) + list(losers_bracket)

        # Determine which bracket rounds exist, and map fantasy week offset to a round.
        rounds_present = sorted({r for r in (_to_int(b.get("r")) for b in all_brackets) if r is not None})
        if not rounds_present:
            # Brackets exist but malformed; fall back to regular season grouping
            is_playoff_week = False
        else:
            # Week -> round via the shared span resolver: a round can
            # span two weeks (ESPN playoff_matchup_period_length 2,
            # Sleeper playoff_round_type 2 / two-week final), so the
            # old rounds[week - start] offset showed the NEXT round in
            # a round's second week. One-week leagues resolve exactly
            # as before (fail-closed one-week spans).
            _round_info = None
            try:
                from dashboard_services.service import playoff_round_for_week
                _round_info = playoff_round_for_week(
                    playoff_week_start, rounds_present, settings, week)
            except Exception:
                _round_info = None
            if _round_info is not None:
                current_round = _round_info["round"]
                _round_span = _round_info["span"]
                _round_is_final_leg = bool(_round_info["is_final_leg"])
            else:
                # Fail-closed past the last round span (2026-12-30):
                # the week is in NO confirmed round's span, so there
                # is no playoff matchup to build. The old clamp
                # re-served the last round under the new week's rows
                # -- a decided Week 16 final came back as a Week 17
                # "preview" with fresh projections (KC fantasy-yearly).
                return []

            # Other legs of this round, for cumulative totals: fetch
            # each other span week's rows once (provider reads are
            # ttl-cached, and build_matchups_by_week's per-week builds
            # share that cache). Only raw points/projections are summed
            # from the other legs; starters stay this week's.
            _leg_rows_by_rid: Dict[str, List[dict]] = {}
            if _round_span[1] > _round_span[0]:
                for _leg_week in range(_round_span[0], _round_span[1] + 1):
                    if _leg_week == week:
                        continue
                    try:
                        _leg_list = get_matchups(
                            platform, league_id, _leg_week, season) or []
                    except Exception:
                        _leg_list = []
                    for _leg_row in _leg_list:
                        _leg_rows_by_rid.setdefault(
                            str(_leg_row.get("roster_id")), []).append(_leg_row)

            def _build_round_matchups(bracket_list: List[dict], bracket_kind: str, bracket_total_rounds=None) -> List[dict]:
                # Feeder results scoped to THIS bracket list: the winners
                # and losers brackets both number their matches from 1, so
                # one shared result map keyed by match id alone lets a
                # winners-bracket slot resolve to the losers bracket's
                # winner/loser (and vice versa) in rounds 2+.
                # result_by_match[m] = {"w": roster_id or None, "l": ...}
                result_by_match: Dict[int, Dict[str, Optional[int]]] = {}
                for b in bracket_list:
                    mid_key = _to_int(b.get("m"))
                    if mid_key is None:
                        continue
                    entry = result_by_match.setdefault(mid_key, {"w": None, "l": None})
                    w_team = _to_int(b.get("w"))
                    l_team = _to_int(b.get("l"))
                    if w_team is not None:
                        entry["w"] = w_team
                    if l_team is not None:
                        entry["l"] = l_team

                def _resolve_slot(b: dict, slot_key: str, from_key: str) -> Optional[int]:
                    """
                    Resolve t1 / t2 from either a direct value or a from-spec:
                      - tX: direct roster id
                      - tX_from: {"w": match_no} or {"l": match_no}
                    """
                    direct = _to_int(b.get(slot_key))
                    if direct is not None:
                        return direct

                    from_spec = b.get(from_key)
                    if not isinstance(from_spec, dict) or not from_spec:
                        return None

                    if "w" in from_spec:
                        prev_m = _to_int(from_spec.get("w"))
                        if prev_m is None:
                            return None
                        return result_by_match.get(prev_m, {}).get("w")

                    if "l" in from_spec:
                        prev_m = _to_int(from_spec.get("l"))
                        if prev_m is None:
                            return None
                        return result_by_match.get(prev_m, {}).get("l")

                    return None

                def _placement_for(b: dict) -> Optional[int]:
                    """The overall placement this game decides, or None.

                    Winners bracket: Sleeper's ``p`` IS the overall
                    place (p=3 is the 3rd-place game, p=5 the 5th,
                    p=1 the championship), stamped verbatim. Losers
                    bracket: ``p`` counts from the BOTTOM of the
                    standings -- the loser advances toward last place,
                    so p=1 is the last-place game and a p>1 game
                    decides places (N-p) / (N+1-p), its loser taking
                    the worse one (N+1-p), which is the place the game
                    is named for (Kaedon, 2026-12-28: blackedraw's
                    losers p=3 game in a 10-team league is the 8th
                    place game, not the 3rd place game). A losers p=1
                    stamps NO placement: round naming calls that game
                    the Toilet Bowl Final. Translating needs the
                    league's roster count; without it stamp nothing
                    (fail closed, never guess a place).
                    """
                    p = _to_int(b.get("p"))
                    if p is None:
                        # An ESPN consolation game that decides no
                        # place yet (placement_family, no p) stamps
                        # nothing; matchup_round_name also refuses to
                        # round-name it, so it can never borrow the
                        # main path's Semifinal / Round N label.
                        return None
                    if bracket_kind != "losers":
                        return p
                    if p <= 1 or not num_teams:
                        return None
                    translated = num_teams + 1 - p
                    return translated if translated > 1 else None

                out_matches: List[dict] = []
                for b in bracket_list:
                    if _to_int(b.get("r")) != current_round:
                        continue

                    mid = b.get("m")  # keep original (can be str/int)
                    t1_rid = _resolve_slot(b, "t1", "t1_from")
                    t2_rid = _resolve_slot(b, "t2", "t2_from")

                    left_row = by_rid.get(str(t1_rid)) if t1_rid is not None else None
                    right_row = by_rid.get(str(t2_rid)) if t2_rid is not None else None

                    left = _team_block_from_match_row(left_row) if left_row is not None else _team_block_tbd(t1_rid)
                    right = _team_block_from_match_row(right_row) if right_row is not None else _team_block_tbd(t2_rid)

                    # Cumulative round totals: add the other legs'
                    # points / projections onto this week's block, so
                    # pts_total / proj_total (and everything derived
                    # from them, including win odds) price the whole
                    # round, not one leg. A leg with no recorded points
                    # yet contributes nothing.
                    if _leg_rows_by_rid:
                        for _blk in (left, right):
                            _extra_pts = 0.0
                            _extra_proj = 0.0
                            _saw_pts = False
                            _saw_proj = False
                            for _lr in _leg_rows_by_rid.get(
                                    str(_blk.get("roster_id")), []):
                                if isinstance(_lr.get("points"), (int, float)):
                                    _extra_pts += float(_lr["points"])
                                    _saw_pts = True
                                if isinstance(_lr.get("projected_points"), (int, float)):
                                    _extra_proj += float(_lr["projected_points"])
                                    _saw_proj = True
                            if _saw_pts:
                                _blk["pts_total"] = (
                                    float(_blk["pts_total"] or 0.0) + _extra_pts)
                            if _saw_proj:
                                _blk["proj_total"] = (
                                    float(_blk["proj_total"] or 0.0) + _extra_proj)

                    out_matches.append({
                        "matchup_id": mid,
                        # Bracket provenance for tag rendering (League
                        # Scores cards): which bracket this game belongs
                        # to, its round, and the overall placement it
                        # decides when the provider records one (see
                        # _placement_for: a winners ``p`` verbatim, a
                        # losers ``p`` translated from the bottom of
                        # the standings, e.g. 3rd/5th vs 8th Place).
                        "bracket": bracket_kind,
                        "bracket_round": current_round,
                        # Round span provenance for settlement gates
                        # downstream: a result may settle only in the
                        # span's final week; earlier legs are a
                        # cumulative lead, never a win/loss.
                        "round_span": list(_round_span),
                        "round_is_final_leg": _round_is_final_leg,
                        "round_cumulative": _round_span[1] > _round_span[0],
                        "mid_round_leg": bool(
                            _round_span[1] > _round_span[0]
                            and not _round_is_final_leg),
                        # Confirmed total rounds for THIS bracket (None
                        # when the bracket does not positively identify
                        # its own final): the shared round-name helper
                        # only names Semifinals/Championship/Final off
                        # a confirmed total, never a counted guess.
                        "bracket_total_rounds": bracket_total_rounds,
                        "placement": _placement_for(b),
                        "placement_family": bool(b.get("placement_family")),
                        "left": left,
                        "right": right,
                    })
                return out_matches

            playoff_out: List[dict] = []
            playoff_out.extend(_build_round_matchups(
                winners_bracket, "winners",
                confirmed_bracket_total_rounds(winners_bracket)))
            playoff_out.extend(_build_round_matchups(
                losers_bracket, "losers",
                confirmed_bracket_total_rounds(losers_bracket)))

            # In playoffs we want all games we can render. No capping.
            return playoff_out

    # ------------------------------------------------------------------
    # REGULAR SEASON BRANCH – existing logic
    # ------------------------------------------------------------------
    by_mid: Dict[Any, List[dict]] = {}
    for m in mlist:
        mid = m.get("matchup_id")
        by_mid.setdefault(mid, []).append(m)

    out: List[dict] = []
    for mid, rows in by_mid.items():
        if not rows:
            continue
        rows_sorted = sorted(rows, key=lambda r: str(r.get("roster_id")))
        left = _team_block_from_match_row(rows_sorted[0])
        right = (
            _team_block_from_match_row(rows_sorted[1])
            if len(rows_sorted) > 1
            else {
                "name": "TBD",
                "avatar": None,
                "starters": [],
                "pts_total": None,
                "record": "-",
                "username": None,
            }
        )
        out.append({"matchup_id": mid, "left": left, "right": right})

    if expected_matchups is not None:
        return out[:expected_matchups]
    return out


def preview_roster_pairs(previews) -> List[tuple]:
    """(left_roster_id, right_roster_id) for each game in one week's
    build_matchup_preview output, in preview order.

    This is the pairing every other surface should consume for a week:
    regular-season previews pair by the provider's matchup_id groups,
    playoff previews pair by the bracket, and bye teams simply do not
    appear. Slots without a resolved roster (TBD / unresolved feeder)
    are skipped, so every pair here is two real teams.
    """
    pairs: List[tuple] = []
    for m in previews or []:
        if not isinstance(m, dict):
            continue
        left = str((m.get("left") or {}).get("roster_id") or "")
        right = str((m.get("right") or {}).get("roster_id") or "")
        if left and right and left != right:
            pairs.append((left, right))
    return pairs


def _identity_part(value: Any) -> Optional[str]:
    """Normalize a provider id while rejecting absent/invalid id values."""
    if value is None or isinstance(value, bool):
        return None
    value = str(value).strip()
    if not value or value.lower() in {"none", "null", "nan", "undefined"}:
        return None
    return value


def normalized_matchup_identity(matchup: Optional[dict]) -> Optional[str]:
    """Return one canonical identity for a displayed matchup or GOTW record.

    Provider matchup ids are preferred.  Recap selections carry ``roster_ids``
    while rendered matchups carry ``left``/``right``; the order-independent
    team-pair key is the common fallback for all supported providers.
    """
    if not isinstance(matchup, dict):
        return None
    matchup_id = _identity_part(matchup.get("matchup_id"))
    if matchup_id is not None:
        return f"matchup:{matchup_id}"

    roster_ids = matchup.get("roster_ids")
    if not isinstance(roster_ids, (list, tuple)):
        roster_ids = [
            (matchup.get("left") or {}).get("roster_id"),
            (matchup.get("right") or {}).get("roster_id"),
        ]
    team_ids = [_identity_part(value) for value in roster_ids]
    if len(team_ids) != 2 or any(value is None for value in team_ids):
        return None
    if team_ids[0] == team_ids[1]:
        return None
    return "teams:" + ":".join(sorted(team_ids))


def gotw_identity_for_context(
        selection: Optional[dict], *, loaded: bool, platform: str,
        league_id: str, season: Any, week: int,
) -> Optional[str]:
    """Normalize a GOTW only after it is loaded and belongs to this view."""
    if not loaded or not isinstance(selection, dict):
        return None
    expected = {
        "platform": _identity_part(platform),
        "league_id": _identity_part(league_id),
        "season": _identity_part(season),
        "target_week": _identity_part(week),
    }
    for field, value in expected.items():
        actual = _identity_part(selection.get(field))
        if value is None or actual is None or actual.lower() != value.lower():
            return None
    return normalized_matchup_identity(selection)


def matchup_gotw_flags(matchups: List[dict], gotw_key: Optional[str]) -> List[bool]:
    """Return row-specific flags, defensively allowing at most one badge."""
    claimed = False
    flags = []
    for matchup in matchups:
        matchup_key = normalized_matchup_identity(matchup)
        is_game_of_week = bool(
            not claimed and gotw_key and matchup_key and gotw_key == matchup_key
        )
        flags.append(is_game_of_week)
        claimed = claimed or is_game_of_week
    return flags


def matchup_matches_gotw(matchup: dict, selection: Optional[dict]) -> bool:
    """Compatibility helper for callers that already hold a scoped selection."""
    gotw_key = normalized_matchup_identity(selection)
    matchup_key = normalized_matchup_identity(matchup)
    return bool(gotw_key and matchup_key and gotw_key == matchup_key)


def _no_matchups_html(active_week: Optional[int] = None) -> str:
    """Empty state for the matchup carousel with context."""
    week_txt = f" for Week {int(active_week)}" if active_week else ""
    return (
        "<div class='m-empty'>"
        f"No games{week_txt} - check back Sunday."
        "</div>"
    )


def render_matchup_carousel_weeks(
        slides_by_week: dict[int, str],
        dashboard: bool,
        active_week: Optional[int] = None,
        title_href: Optional[str] = None,
        gotw_selection: Optional[dict] = None,
) -> str:
    """
    Render a single matchup carousel card.

    slides_by_week: {week: "<div class='m-slide'>...</div>..."}
    active_week: which week's slides to show inside the track.
    title_href: when set, the "Matchup Preview" heading links to the full page.
    """
    from html import escape as html_escape

    if not slides_by_week:
        slides_html = _no_matchups_html(active_week)
    else:
        # pick active week if given, else first key
        if active_week is None:
            active_week = sorted(slides_by_week.keys())[0]
        slides_html = slides_by_week.get(active_week) or _no_matchups_html(active_week)

    central = "central" if dashboard else ""
    compact_cls = " matchup-carousel--compact" if dashboard else ""
    # On the Weekly Hub (non-dashboard) let the carousel fill its grid column so
    # it stretches to the stats sidebar instead of leaving a gap beside it.
    style = ""

    if title_href:
        title_html = (
            "<h2>"
            f'<a class="os-section-title-link" href="{html_escape(title_href)}">'
            "Matchup Preview"
            ' <span class="os-section-title-arrow" aria-hidden="true">&rarr;</span></a></h2>'
        )
    else:
        title_html = "<h2>Matchup Preview</h2>"

    week_context_html = ""
    if active_week is not None and not dashboard:
        week_context_html = f"<div class='m-week-context'><span>Week {int(active_week)}</span></div>"

    return f"""
      <div class="card matchup-carousel {central}{compact_cls}" data-section="matchups" style="{style} margin-bottom:30px;">
        <div class="m-nav">
          <div>{title_html}{week_context_html}</div>
          <div class="m-controls">
            <button class="m-btn m-btn-prev" type="button">‹ Prev</button>
            <button class="m-btn m-btn-next" type="button">Next ›</button>
          </div>
        </div>
        <div class="m-carousel">
          <div class="m-track">
            {slides_html}
          </div>
        </div>
      </div>
    """


def team_live_totals(
        team: dict,
        status_by_pid: dict[str, str],
        projections: dict[str, float],
        *,
        proj_lookup=None,
        frac_lookup=None,
        injury_by_pid=None,
) -> tuple[float, float]:
    """
    actual_total:
        sum of all actual points for starters (p['pts'])
    live_proj_total:
        - players not started      -> use pregame projection
                                      (unless ruled out via
                                      injury_by_pid: banked only)
        - players in progress       -> live projected final
                                       (banked points + remaining projection)
        - players final             -> use actual

    ``frac_lookup(starter) -> Optional[float]`` supplies the fraction of that
    player's game still to play; when given, in-progress starters project their
    finish instead of freezing at their current points, so the team total climbs
    with the games. When it's absent (or can't read a game), in-progress
    starters fall back to their locked actual, the prior behaviour.

    Compact dashboard slides never render starter rows, so this total is the
    only projected number the user sees. Yahoo scoreboard rows often have no
    Sleeper-mapped starter projs; fall back to Yahoo ``proj_total``.
    """
    actual_total = 0.0
    live_proj_total = 0.0
    any_locked = False
    missing_locked = False

    starters = [p for p in (team.get("starters") or []) if p]
    # Empty lineup slots are None placeholders (see _normalize_starter_slots);
    # they carry no player and must not enter the totals.
    projections = projections or {}

    for p in starters:
        pid = p.get("pid")

        status = status_by_pid.get(pid, STATUS_NOT_STARTED)
        if pid is not None and status == STATUS_NOT_STARTED:
            status = status_by_pid.get(str(pid), status)
        raw_actual = p.get("pts")
        actual_available = isinstance(raw_actual, (int, float)) and not isinstance(raw_actual, bool)
        actual = float(raw_actual) if actual_available else 0.0
        if actual_available:
            actual_total += actual
        elif status in (STATUS_FINAL, STATUS_IN_PROGRESS):
            missing_locked = True
        if proj_lookup:
            try:
                proj_val = float(proj_lookup(pid, p.get("pos") or "") or 0.0)
            except TypeError:
                proj_val = float(proj_lookup(pid) or 0.0)
        else:
            proj_val = _proj_value_for_pid(projections, pid)

        # Use == for strings, not `is`
        if status == STATUS_FINAL:
            any_locked = True
            live_proj_total += actual
        elif status == STATUS_IN_PROGRESS:
            any_locked = True
            if is_ruled_out(injury_by_pid, pid):
                # Ruled out mid-game: he banks what he scored and
                # projects no more, however much of the game is left.
                live_proj_total += actual
                continue
            frac = frac_lookup(p) if frac_lookup else None
            if frac is None:
                live_proj_total += actual
            else:
                live_proj_total += live_final_from_frac(
                    actual, proj_val, frac, p.get("pos") or "",
                )
        elif is_ruled_out(injury_by_pid, pid):
            # Ruled out before kickoff: he banks what he has (nothing,
            # pregame) and projects no more. His proj_map entry can
            # still carry a full projection, so the designation, not
            # the projection, decides -- same as the win-prob paths.
            live_proj_total += actual
        else:
            live_proj_total += proj_val

    if missing_locked:
        # Yahoo's scoreboard totals/projections are authoritative and remain
        # useful when one player-stat batch is partial. Never manufacture the
        # missing player's contribution as zero.
        try:
            if team.get("pts_total") is not None:
                actual_total = float(team["pts_total"])
        except (TypeError, ValueError):
            pass
        try:
            if team.get("proj_total") is not None:
                live_proj_total = float(team["proj_total"])
        except (TypeError, ValueError):
            pass
    elif live_proj_total == 0.0 and not any_locked:
        fallback = team.get("proj_total")
        try:
            if fallback is not None and float(fallback) > 0:
                live_proj_total = float(fallback)
        except (TypeError, ValueError):
            pass

    return actual_total, live_proj_total


# Per-position weekly sigma model for win probability: sigma = a * proj + b.
# Fit 2026-09-29 from 2023-2025 cached game logs (774 player-seasons with
# >=10 played games; fixed PPR-ish scoring; OLS of weekly std on mean ppg).
# No cached true pre-game player projections exist (the dated 2025 projection
# files are team-level scalars), so each player-season's mean PPG proxies the
# projection level; the fit is conservative where that proxy is biased.
# Fits were stable across >=10 and >=14 game cutoffs (RB/WR/TE R^2 0.56-0.71;
# QB weekly std is nearly flat, R^2 ~0.1, hence the gentle slope). K/DEF keep
# constant baselines (game-log scoring does not cover kicking/defense).
# This supersedes the old flat 0.4 * proj here; the playoff sim's _POS_STD
# baseline is steeper for RB/WR than current data supports.
_WINPROB_SIGMA: dict[str, tuple[float, float]] = {
    "QB": (0.10, 5.5),
    "RB": (0.30, 3.0),
    "WR": (0.36, 2.6),
    "TE": (0.41, 1.8),
    "K": (0.00, 4.0),
    "DEF": (0.00, 5.5),
}
_WINPROB_SIGMA_DEFAULT = (0.36, 2.6)  # WR-like; most common flex/unknown
_WINPROB_SIGMA_FLOOR = 2.0  # guardrail for degenerate tiny projections


def _winprob_sigma_raw(pos: str, proj: float) -> float:
    a, b = _WINPROB_SIGMA.get((pos or "").upper(), _WINPROB_SIGMA_DEFAULT)
    return a * max(proj, 0.0) + b


def _winprob_sigma(pos: str, proj: float) -> float:
    return max(_winprob_sigma_raw(pos, proj), _WINPROB_SIGMA_FLOOR)


# Coefficient of variation a team's remaining points are assumed to carry.
# 0.20 from two empirical cuts of 2023-2025 cached game logs: (a) a direct
# bootstrap of synthetic 7-man skill lineups (810 team-weeks, projection =
# leave-one-out season mean) gives CV 0.214, 0.193 after adding K/DEF
# analytically; (b) the fitted per-position sigmas plus empirical same-team
# QB<->pass-catcher correlations (~0.11) imply CV 0.17-0.19 for
# representative 9-starter lineups. Slightly conservative as a floor.
TEAM_CV_FLOOR = 0.20

# Empirical same-team QB<->pass-catcher correlation, from the TEAM_CV_FLOOR
# derivation above (the fitted per-position sigmas plus empirical same-team
# QB<->pass-catcher correlations (~0.11) imply CV 0.17-0.19 for representative
# 9-starter lineups). Used for the covariance term in compute_win_prob and
# as the shared-factor loading in the small-pool simulation.
_QB_CATCHER_RHO = 0.11

# --- Game script (live NFL score margin) ------------------------------------
# The live projections feeding compute_win_prob do NOT bake in the NFL score
# margin: the pregame projection is a pregame number, and
# live_final_from_frac only shrinks his to-date surplus toward his pregame
# projection -- the margin is never an input. (The surplus already reflects
# the script he has actually played under, so any margin
# adjustment must stay small to avoid double-counting the realised part.)
# What remains uncaptured is the *forward* script: a pass catcher whose NFL
# team trails big late keeps getting fed; one whose team leads big gets
# protected by the run game and clock-killing. The adjustment below is
# deliberately conservative: pass positions only (QB/WR/TE), nothing inside
# a 10-point margin, and at most +/-10% of the *remaining* slice.
_SCRIPT_POSITIONS = frozenset({"QB", "WR", "TE"})
_SCRIPT_MIN_MARGIN = 10.0
_SCRIPT_RATE = 0.004          # per NFL point of margin, on the remaining slice
_SCRIPT_MAX_ADJ = 0.10


def _script_mean_factor(margin: Optional[float], pos: str) -> float:
    """Multiplier for an in-progress player's remaining projection given his
    NFL team's signed margin (positive = his team leads). 1.0 when the
    margin is unknown, inside the deadband, or the position is not a
    pass-volume position."""
    if margin is None or (pos or "").upper() not in _SCRIPT_POSITIONS:
        return 1.0
    try:
        m = float(margin)
    except (TypeError, ValueError):
        return 1.0
    if abs(m) < _SCRIPT_MIN_MARGIN:
        return 1.0
    adj = max(-_SCRIPT_MAX_ADJ, min(_SCRIPT_MAX_ADJ, -_SCRIPT_RATE * m))
    return 1.0 + adj


# --- Small-pool tail simulation ----------------------------------------------
# With a full slate pending, summing per-player normals is fine: the bumps
# average out. With only a handful of players left it is the worst model in
# the building -- a remaining fantasy slice is not a smooth normal drip, it
# is mostly grind with a discrete TD-sized chunk in the tail, and the normal
# both invents negative points and prices "one more catch" as a 4-sigma
# event. So when the TOTAL pending pool across both teams is <= 4 players,
# compute_win_prob replaces the final normal step with a bounded,
# deterministic Monte Carlo over the pending players' remaining slices.
#
# Distribution per player (stdlib only, no profile building on this read
# path -- data_building.player_distributions profiles are NOT cheap here:
# a cache miss rebuilds them from multi-season week files plus a
# league-wide target-concentration pass, and get_player_profile needs a
# season/week this function's signature does not carry):
#   * mean >= 0.5: a lognormal matched exactly to the player's remaining
#     mean and the model's remaining sigma. Non-negative, right-skewed;
#     its tail is the one-big-play chance the normal misses.
#   * 0 < mean < 0.5: a two-point spike (0 with prob 1-q, one chunk h with
#     prob q, matched to mean/sigma) -- the late K/DEF shape: almost
#     always nothing more, occasionally one chunk (a FG, a pick-six).
# QB<->pass-catcher correlation rides in through a shared gaussian factor
# per NFL team (loading rho = _QB_CATCHER_RHO, the same empirical value the
# analytic covariance term uses; the lognormal transform attenuates the
# realised Pearson correlation slightly below rho, which is conservative).
# Each team's sampled variance is scaled to the analytic pending variance
# (per-player sum + covariance, floored by TEAM_CV_FLOOR) so the simulation
# and the analytic model agree on spread and differ only in shape.
_SMALL_POOL_MAX = 4
# The simulation prices the endgame of a real matchup: a full slate of
# starters with nearly all of them final. Partial sides (a one-player
# comparison, a hypothetical) keep the analytic contract exactly.
_SMALL_POOL_MIN_STARTERS = 8
_SMALL_POOL_SIMS = 4000
_SMALL_POOL_MAX_SCALE = 2.5
# A remaining slice cannot outscore a historic full game by much; the cap
# only trims the lognormal's absurd far tail (a 45-point *remainder*).
_SMALL_POOL_DRAW_CAP = 50.0


def _small_pool_seed(spec) -> int:
    """Deterministic seed from the exact simulation inputs, so identical
    calls return identical results and the win bar never jitters between
    polls."""
    import hashlib

    digest = hashlib.sha256(repr(spec).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _covariance_pairs(pending):
    """Yield (i, j) index pairs of pending players who are a same-NFL-team
    QB<->WR/TE pair. Both players must carry an NFL team code; unknown
    teams never pair."""
    pairs = []
    for i in range(len(pending)):
        for j in range(i + 1, len(pending)):
            a, b = pending[i], pending[j]
            nfl_a = str(a.get("nfl") or "").upper()
            nfl_b = str(b.get("nfl") or "").upper()
            if not nfl_a or nfl_a != nfl_b:
                continue
            pos_pair = {str(a.get("pos") or "").upper(),
                        str(b.get("pos") or "").upper()}
            if "QB" in pos_pair and pos_pair & {"WR", "TE"}:
                pairs.append((i, j))
    return pairs


def _qb_catcher_covariance(pending) -> float:
    """Covariance added to one team's pending variance by its same-team
    QB<->pass-catcher pending pairs: 2 * rho * sigma_i * sigma_j per pair,
    with each player's remaining sigma (full pregame, sqrt(frac)-scaled
    in progress -- exactly the sigmas already summed into pend_var)."""
    total = 0.0
    for i, j in _covariance_pairs(pending):
        total += (2.0 * _QB_CATCHER_RHO
                  * pending[i]["sigma"] * pending[j]["sigma"])
    return total


def _small_pool_win_prob(l_lock, l_pending, l_var, r_lock, r_pending, r_var):
    """Monte Carlo left-win probability for a small pending pool.

    ``l_pending`` / ``r_pending`` are lists of {pid, pos, nfl, mean, sigma}
    remaining-slice specs; ``l_var`` / ``r_var`` are the teams' analytic
    pending variances (post covariance + floor). Returns None when the
    pool is not simulatable (a degenerate mean with real variance, which
    the analytic model handles more honestly), letting the caller fall
    back to the analytic result.
    """
    import random
    from math import exp, log, sqrt

    def _prep(pending, target_var):
        entries = [e for e in pending if e["sigma"] > 0.0 or e["mean"] > 0.0]
        for e in entries:
            if e["mean"] <= 0.0:
                # Mean 0 with variance > 0 cannot be drawn from a
                # non-negative distribution; missing-projection input.
                return None
        implied = sum(e["sigma"] ** 2 for e in entries)
        implied += sum(
            2.0 * _QB_CATCHER_RHO * entries[i]["sigma"] * entries[j]["sigma"]
            for i, j in _covariance_pairs(entries)
        )
        scale = 1.0
        if implied > 1e-9 and target_var > implied:
            scale = min(_SMALL_POOL_MAX_SCALE, sqrt(target_var / implied))
        prepped = []
        for e in entries:
            mu = e["mean"]
            sd = e["sigma"] * scale
            if mu < 0.5:
                # Two-point spike: h with prob q, else 0 (mean/sd matched,
                # chunk capped so a degenerate tiny mean cannot invent a
                # 40-point remainder).
                h = min((mu * mu + sd * sd) / mu, 36.0) if mu > 0 else 0.0
                prepped.append(("spike", mu, sd, h, (mu / h) if h > 0 else 0.0))
            else:
                cv = sd / mu
                s2 = log(1.0 + cv * cv)
                prepped.append(("lognorm", mu, sd, log(mu) - s2 / 2.0, sqrt(s2)))
        return prepped

    l_prep = _prep(l_pending, l_var)
    r_prep = _prep(r_pending, r_var)
    if l_prep is None or r_prep is None:
        return None

    # Shared-factor groups: (side, nfl team) with a QB and >= 1 catcher.
    def _groups(pending):
        groups = {}
        for idx, e in enumerate(pending):
            nfl = str(e.get("nfl") or "").upper()
            pos = str(e.get("pos") or "").upper()
            if nfl and pos in ("QB", "WR", "TE"):
                groups.setdefault(nfl, []).append(idx)
        return {
            nfl: idxs for nfl, idxs in groups.items()
            if any(str(pending[i].get("pos") or "").upper() == "QB" for i in idxs)
            and len(idxs) > 1
        }

    l_groups = _groups([e for e in l_pending if e["sigma"] > 0.0 or e["mean"] > 0.0])
    r_groups = _groups([e for e in r_pending if e["sigma"] > 0.0 or e["mean"] > 0.0])

    def _spec(pending):
        return tuple(sorted(
            (str(e.get("pid")), str(e.get("pos") or "").upper(),
             str(e.get("nfl") or "").upper(),
             round(e["mean"], 4), round(e["sigma"], 4))
            for e in pending if e["sigma"] > 0.0 or e["mean"] > 0.0
        ))

    seed = _small_pool_seed((
        round(l_lock, 4), round(r_lock, 4), round(l_var, 4), round(r_var, 4),
        _spec(l_pending), _spec(r_pending),
    ))
    rng = random.Random(seed)
    gauss = rng.gauss
    rand = rng.random
    sqrt_rho = sqrt(_QB_CATCHER_RHO)
    sqrt_rest = sqrt(1.0 - _QB_CATCHER_RHO)

    def _draw_side(prepped, groups, n_entries):
        # One shared factor per correlated group, drawn once per sim.
        factors = {nfl: gauss(0.0, 1.0) for nfl in groups}
        member_of = {}
        for nfl, idxs in groups.items():
            for idx in idxs:
                member_of[idx] = nfl
        total = 0.0
        for idx in range(n_entries):
            kind, mu, sd, a, b = prepped[idx]
            if kind == "spike":
                if rand() < b:
                    total += a
                continue
            if idx in member_of:
                z = sqrt_rho * factors[member_of[idx]] + sqrt_rest * gauss(0.0, 1.0)
            else:
                z = gauss(0.0, 1.0)
            draw = exp(a + b * z)
            total += draw if draw < _SMALL_POOL_DRAW_CAP else _SMALL_POOL_DRAW_CAP
        return total

    l_entries = [e for e in l_pending if e["sigma"] > 0.0 or e["mean"] > 0.0]
    r_entries = [e for e in r_pending if e["sigma"] > 0.0 or e["mean"] > 0.0]
    wins = 0.0
    for _ in range(_SMALL_POOL_SIMS):
        l_total = l_lock + _draw_side(l_prep, l_groups, len(l_entries))
        r_total = r_lock + _draw_side(r_prep, r_groups, len(r_entries))
        if l_total > r_total:
            wins += 1.0
        elif l_total == r_total:
            wins += 0.5
    return max(0.01, min(0.99, wins / _SMALL_POOL_SIMS))


def compute_win_prob(
        left: dict,
        right: dict,
        status_by_pid: dict[str, str],
        proj_map: dict[str, float],
        *,
        frac_lookup=None,
        margin_lookup=None,
        injury_by_pid=None,
) -> float:
    """
    Returns left team win probability (0.0–1.0) based on locked scores
    and projected remaining points modelled as normal distributions.
    Variance per pending player comes from the per-position sigma model
    below (fit 2026-09-29 from 2023-2025 cached game logs: 774
    player-seasons with >=10 played games, fixed PPR-ish scoring;
    std = a * projection + b per position), and each team's pending
    variance is floored at (TEAM_CV_FLOOR * floor_basis)^2 so a
    full lineup's spread reflects real weekly team-score dispersion
    instead of the far tighter figure the independent per-player sum
    produces. For a not-yet-started player the floor basis is his full
    projection; for an in-progress player it is his full projection
    weighted by sqrt(frac), so a pregame matchup (floor_basis equal to
    the pending projection) is unchanged.

    ``frac_lookup(starter) -> Optional[float]`` supplies the fraction of that
    player's game left to play. When given, an in-progress player banks the
    points already scored and carries only the remaining slice of their
    projection as pending. The remaining variance scales with the fraction
    of the game left, so the remaining standard deviation scales with
    sqrt(frac): half a game left carries half the variance and about 0.71
    of the standard deviation, not half of it. Without the lookup,
    in-progress players are treated as fully locked at their
    current points, the prior behaviour.

    Same-team QB<->pass-catcher pending pairs add a covariance term
    (2 * rho * sigma_i * sigma_j, rho = _QB_CATCHER_RHO) to their team's
    pending variance before the floor: a QB and his catcher boom or bust
    together, so treating them as independent understates a stacked
    team's spread.

    ``margin_lookup(starter) -> Optional[float]`` supplies the signed NFL
    score margin of that starter's team in its live game. When given, an
    in-progress pass-position player's remaining mean gets the small
    game-script adjustment in _script_mean_factor (the live projections
    themselves carry no margin input; see its comment). Without it, no
    script adjustment is applied, the prior behaviour.

    ``injury_by_pid`` is an optional {pid: injury_status} map (Sleeper
    feed shape). A starter whose designation is a
    ruled-out-for-the-game status (see is_ruled_out) banks his actual
    points and carries no remaining projection or variance: he will
    not play again in this game. That holds for a not-yet-started
    starter too: a pregame Out starter used to stay in the pending
    branch on the assumption his feed projection already priced him
    at ~0, but proj_map can carry his full projection (verified: a
    pregame Out starter with a 20.0 projection was priced at the full
    20.0), so the designation now zeroes him explicitly instead of
    trusting the projection to do it. Questionable / Doubtful
    designations change nothing.

    Small-pool tail: when the total pending pool across both teams is
    <= _SMALL_POOL_MAX players (and the matchup carries a full slate of
    starters, >= _SMALL_POOL_MIN_STARTERS -- the endgame of a real
    matchup, not a partial hypothetical side), the final normal step is
    replaced by the deterministic Monte Carlo in _small_pool_win_prob,
    whose skewed per-player shapes price the one-big-play tail the
    normal misses. Any failure there falls back to the analytic result.
    Above the threshold, behaviour is exactly the analytic model.
    """
    from math import erf, sqrt

    def _stats(team: dict):
        locked = 0.0
        pend_proj = 0.0
        pend_var = 0.0
        floor_basis = 0.0
        pending = []
        for p in (team.get("starters") or []):
            if p is None:
                continue  # empty slot placeholder (see _normalize_starter_slots)
            pid = p.get("pid")
            raw_actual = p.get("pts")
            # A starter whose game has started (or finished) but who has not
            # recorded a stat can legitimately have no points entry at all:
            # Fleaflicker's boxscore omits him entirely instead of emitting
            # 0.0 the way Sleeper does. That is 0 banked points, not missing
            # data -- and his pregame projection still counts toward the
            # remaining slice below. Returning None here used to void the
            # whole team's stats, so one stat-less starter (e.g. a WR before
            # his first target) silently killed the matchup's win probability
            # and the portfolio card rendered no win bar.
            actual = (
                float(raw_actual)
                if isinstance(raw_actual, (int, float))
                and not isinstance(raw_actual, bool)
                else 0.0
            )
            status = status_by_pid.get(pid, STATUS_NOT_STARTED)
            if pid is not None and status == STATUS_NOT_STARTED:
                status = status_by_pid.get(str(pid), status)
            proj = _proj_value_for_pid(proj_map, pid)
            pos = p.get("pos") or ""
            if status == STATUS_FINAL:
                locked += actual
            elif is_ruled_out(injury_by_pid, pid):
                # Ruled out for the game, mid-game or before kickoff:
                # banked points only, no remaining slice and no
                # variance (see the docstring note).
                locked += actual
            elif status == STATUS_IN_PROGRESS:
                frac = frac_lookup(p) if frac_lookup else None
                if frac is None:
                    locked += actual
                else:
                    # Bank the points scored; carry the sharpened remaining
                    # (surplus-shrunk) projection as the pending, uncertain slice.
                    # Remaining variance scales with the fraction of the game
                    # left, so the remaining standard deviation is
                    # sqrt(frac) times the full-game sigma on the full
                    # pregame projection. At frac=1 this matches the pregame
                    # model; at frac=0 it is zero. Scaling the sigma itself
                    # by frac (or by the already-shrunken remaining
                    # projection) would shrink the variance twice and make
                    # late-game win probabilities far too extreme.
                    locked += actual
                    frac = max(0.0, min(1.0, float(frac)))
                    final = live_final_from_frac(actual, proj, frac, pos)
                    remaining_proj = max(0.0, final - actual)
                    if margin_lookup is not None:
                        # Game script: the projections carry no NFL
                        # margin input, so nudge the remaining mean for
                        # pass positions in one-sided live games. Small
                        # and capped; see _script_mean_factor.
                        try:
                            margin = margin_lookup(p)
                        except Exception:
                            margin = None
                        if margin is not None:
                            remaining_proj *= _script_mean_factor(margin, pos)
                    pend_proj += remaining_proj
                    sigma_full = _winprob_sigma(pos, proj)
                    pend_var += frac * sigma_full * sigma_full
                    floor_basis += proj * sqrt(frac)
                    pending.append({
                        "pid": pid, "pos": pos, "nfl": p.get("nfl"),
                        "mean": remaining_proj,
                        "sigma": sqrt(frac) * sigma_full,
                    })
            else:
                pend_proj += proj
                sigma = _winprob_sigma(pos, proj)
                pend_var += sigma * sigma
                floor_basis += proj
                pending.append({
                    "pid": pid, "pos": pos, "nfl": p.get("nfl"),
                    "mean": proj, "sigma": sigma,
                })
        if pend_proj == 0.0 and locked == 0.0:
            try:
                fallback = float(team.get("proj_total") or 0.0)
            except (TypeError, ValueError):
                fallback = 0.0
            if fallback > 0:
                # No starter rows: the total is a team-level figure, so model
                # it with the empirical team CV directly (the per-player
                # pseudo-player formula would imply CV ~0.36+, far above the
                # observed ~0.20 team dispersion).
                pend_proj = fallback
                pend_var = (TEAM_CV_FLOOR * fallback) ** 2
                floor_basis = fallback
                pending.append({
                    "pid": None, "pos": "", "nfl": None,
                    "mean": fallback, "sigma": TEAM_CV_FLOOR * fallback,
                })
        # Same-team QB<->pass-catcher covariance, added before the floor:
        # the pair's outcomes move together (rho from the TEAM_CV_FLOOR
        # derivation), so the independent sum understates this team's
        # spread whenever a stacked pair is still pending.
        pend_var += _qb_catcher_covariance(pending)
        # Team-level variance floor. Summing independent per-player variances
        # dilutes a full lineup's spread by ~1/sqrt(n starters); the floor
        # keeps the pending distribution matched to observed team dispersion
        # (see TEAM_CV_FLOOR). The basis carries each pending player's full
        # projection weighted by sqrt(frac) for in-progress players, so the
        # floor variance scales with the fraction of the game left (floor
        # standard deviation scales with sqrt(frac)) and fades to zero as
        # games finish. Basing it on the shrunken remaining projection alone
        # would scale it linearly with frac and understate late variance.
        floor_var = (TEAM_CV_FLOOR * floor_basis) ** 2
        if floor_var > pend_var:
            pend_var = floor_var
        return locked, pend_proj, pend_var, pending

    left_stats = _stats(left)
    right_stats = _stats(right)
    if left_stats is None or right_stats is None:
        return None
    l_lock, l_pend, l_var, l_pending = left_stats
    r_lock, r_pend, r_var, r_pending = right_stats
    l_total = l_lock + l_pend
    r_total = r_lock + r_pend
    combined_var = l_var + r_var

    if combined_var < 1e-6:
        if l_total > r_total:
            return 1.0
        if r_total > l_total:
            return 0.0
        return 0.5

    # Deterministic odds (Kaedon, 2026-12-31): a team whose score is
    # FINAL -- no pending projection and no pending variance, i.e. no
    # players left who can score -- and that has already been outscored
    # by the other team's BANKED points cannot win, no matter how many
    # players the other team still has left: fantasy scoring for the
    # other team can only add. The model (and its 0.01-0.99 clamp) must
    # never quote 1-3% for a game that is already decided. The mirror
    # state (final and ahead) is NOT decided while the opponent still
    # has players left, so it stays model-priced.
    _l_done = l_pend == 0.0 and l_var < 1e-6
    _r_done = r_pend == 0.0 and r_var < 1e-6
    if _l_done and l_lock < r_lock:
        return 0.0
    if _r_done and r_lock < l_lock:
        return 1.0

    z = (l_total - r_total) / (combined_var ** 0.5 * 2 ** 0.5)
    analytic = max(0.01, min(0.99, 0.5 * (1 + erf(z))))

    # Small-pool tail: with <= _SMALL_POOL_MAX pending players in total,
    # the normal's shape (not its mean or spread) is the problem, so price
    # the same means/spreads with skewed per-player shapes instead. Any
    # failure falls back to the analytic result.
    n_pending = (
        sum(1 for e in l_pending if e["sigma"] > 0.0 or e["mean"] > 0.0)
        + sum(1 for e in r_pending if e["sigma"] > 0.0 or e["mean"] > 0.0)
    )
    n_starters = (
        sum(1 for p in (left.get("starters") or []) if p is not None)
        + sum(1 for p in (right.get("starters") or []) if p is not None)
    )
    if 1 <= n_pending <= _SMALL_POOL_MAX and n_starters >= _SMALL_POOL_MIN_STARTERS:
        try:
            sim = _small_pool_win_prob(
                l_lock, l_pending, l_var, r_lock, r_pending, r_var,
            )
        except Exception:
            sim = None
        if sim is not None:
            return sim
    return analytic


# --- Lineup Lab simulation: win probability + the matchup line ---------------
# The carousel slide's win probability and its line (spread / moneyline /
# total) come from ONE Monte Carlo run on the Lineup Lab's model, not from
# the analytic approximation in compute_win_prob (which stays in place for
# the League Scores tab and every other caller). The Lab model lives in
# data_building.player_distributions: each player's projection is the mean
# of a distribution whose shape (std, skew_alpha, dud_risk) is fit from his
# empirical game logs, and data_building.lineup_lab ships those profiles to
# the browser, which draws skew-normal samples with a dud mixture and a
# Gaussian copula over correlation_pairs. This is the same draw, ported to
# numpy server-side:
#   * skew-normal params exactly as the Lab's wvLabSkewParams:
#     delta = alpha / sqrt(1 + alpha^2),
#     omega = std / sqrt(1 - 2*delta^2/pi), xi = mean - omega*delta*sqrt(2/pi);
#     draw = xi + omega * (delta*|u0| + sqrt(1-delta^2)*u1).
#   * dud mixture exactly as wvLabDrawPlayer: when the dud uniform falls
#     under dud_risk, the draw is xi*0.25 + omega*0.3*u1 (a lost week).
#   * u0/u1 are correlated across the whole pending pool (both teams) via
#     one Cholesky of the correlation_pairs matrix, as in wvLabBuildSamples.
# Banked points are fixed: final players contribute their actual score, and
# an in-progress player banks what he has scored and draws only his
# remaining slice (surplus-shrunk remaining mean from live_final_from_frac,
# std scaled by sqrt(frac), dud risk scaled by frac), so pregame and live
# slides run the same engine.
_LINE_SIMS = 2000
# Per-slide results are cached on the exact score state: the cache key is a
# digest of every input that can move the line (league, week, and each
# starter's status / banked points / remaining mean / fraction), so a poll
# that changes a score misses and re-sims, and an unchanged poll hits.
# Bounded size + TTL, in-memory only: no background compute on reads.
_LINE_CACHE_MAX = 256
_LINE_CACHE_TTL = 600.0
_LINE_CACHE: "OrderedDict[str, tuple]" = OrderedDict()
_LINE_CACHE_LOCK = threading.Lock()


def _round_to_half(value: float) -> float:
    """Round to the nearest 0.5 (halves away from zero)."""
    from math import floor

    v = float(value)
    sign = -1.0 if v < 0 else 1.0
    return sign * floor(abs(v) * 2.0 + 0.5) / 2.0


def _american_odds(prob: float) -> int:
    """Fair American odds for a win probability (no vig).

    The probability is clamped to [0.01, 0.99] so a near-lock still prices
    as a finite line instead of dividing by zero.
    """
    p = max(0.01, min(0.99, float(prob)))
    if p >= 0.5:
        return -int(round(100.0 * p / (1.0 - p)))
    return int(round(100.0 * (1.0 - p) / p))


def _line_pending_slices(team, status_by_pid, proj_map, frac_lookup, margin_lookup,
                         injury_by_pid=None):
    """Split one team into (locked points, pending player slices).

    Mirrors the decomposition in compute_win_prob._stats: final players
    bank their actual score; in-progress players bank their score and
    carry the surplus-shrunk remaining slice; everyone else carries his
    full projection. Each pending entry also carries the full pregame
    projection (the Lab profile is fit on the full game, then scaled
    down to the remaining slice) and the fraction of the game left.
    A starter ruled out for the game (injury_by_pid, see
    is_ruled_out), in progress or not yet started, banks his score
    and carries NO slice, exactly as in compute_win_prob, so the sim
    and the analytic fallback agree.
    """
    locked = 0.0
    pending = []
    for p in (team.get("starters") or []):
        if p is None:
            continue  # empty slot placeholder (see _normalize_starter_slots)
        pid = p.get("pid")
        raw_actual = p.get("pts")
        actual = (
            float(raw_actual)
            if isinstance(raw_actual, (int, float))
            and not isinstance(raw_actual, bool)
            else 0.0
        )
        status = status_by_pid.get(pid, STATUS_NOT_STARTED)
        if pid is not None and status == STATUS_NOT_STARTED:
            status = status_by_pid.get(str(pid), status)
        proj = _proj_value_for_pid(proj_map, pid)
        pos = p.get("pos") or ""
        if status == STATUS_FINAL:
            locked += actual
        elif is_ruled_out(injury_by_pid, pid):
            locked += actual
        elif status == STATUS_IN_PROGRESS:
            frac = frac_lookup(p) if frac_lookup else None
            if frac is None:
                locked += actual
            else:
                locked += actual
                frac = max(0.0, min(1.0, float(frac)))
                final = live_final_from_frac(actual, proj, frac, pos)
                remaining_proj = max(0.0, final - actual)
                if margin_lookup is not None:
                    try:
                        margin = margin_lookup(p)
                    except Exception:
                        margin = None
                    if margin is not None:
                        remaining_proj *= _script_mean_factor(margin, pos)
                pending.append({
                    "pid": pid, "pos": pos, "nfl": p.get("nfl"),
                    "mean": remaining_proj, "full_proj": proj, "frac": frac,
                })
        else:
            pending.append({
                "pid": pid, "pos": pos, "nfl": p.get("nfl"),
                "mean": proj, "full_proj": proj, "frac": 1.0,
            })
    return locked, pending


def simulate_matchup_line(
        left: dict,
        right: dict,
        status_by_pid: dict[str, str],
        proj_map: dict[str, float],
        *,
        season,
        week,
        league_id=None,
        frac_lookup=None,
        margin_lookup=None,
        injury_by_pid=None,
        n_sims: int = _LINE_SIMS,
        seed: Optional[int] = None,
) -> Optional[dict]:
    """Monte Carlo win probability + line for one matchup, Lab model.

    Returns {"win_prob", "spread", "total", "fav_side", "fav_ml",
    "dog_ml"} where win_prob is the LEFT team's win probability, spread
    is the favorite's line as a negative number (0.0 = pick'em), and
    total is the median combined final score. Spread and total are
    rounded to the nearest 0.5; the moneylines are the fair American
    odds of the favorite and the underdog from the sim win probability.

    Returns None when either team has no usable projection data (no
    pending slice and no banked points), when the profiles cannot be
    built, or on any engine failure: the caller then falls back to
    compute_win_prob for the win bar and renders no line.

    ``injury_by_pid`` ({pid: injury_status}) zeroes the remaining
    slice of a starter ruled out for the game, in progress or not
    yet started, exactly as compute_win_prob does; the sim's cache
    key is built from the resulting locked/pending split, so an Out
    designation re-sims instead of serving the pre-injury line.
    """
    try:
        import numpy as np

        l_lock, l_pending = _line_pending_slices(
            left, status_by_pid, proj_map, frac_lookup, margin_lookup,
            injury_by_pid)
        r_lock, r_pending = _line_pending_slices(
            right, status_by_pid, proj_map, frac_lookup, margin_lookup,
            injury_by_pid)

        def _usable(lock, pending):
            return lock > 0.0 or any(e["mean"] > 0.0 for e in pending)

        if not _usable(l_lock, l_pending) or not _usable(r_lock, r_pending):
            return None

        # Deterministic seed + cache key from the exact sim inputs, so
        # identical score states return identical lines and the win bar
        # never jitters between polls.
        spec = (
            str(league_id or ""), str(season), int(week), int(n_sims),
            None if seed is None else int(seed),
            round(l_lock, 2), round(r_lock, 2),
            tuple((str(e["pid"]), round(e["mean"], 2), round(e["frac"], 3))
                  for e in l_pending),
            tuple((str(e["pid"]), round(e["mean"], 2), round(e["frac"], 3))
                  for e in r_pending),
        )
        digest = _small_pool_seed(spec)
        cache_key = f"{digest:x}"
        now = time.time()
        with _LINE_CACHE_LOCK:
            hit = _LINE_CACHE.get(cache_key)
            if hit and now - hit[0] < _LINE_CACHE_TTL:
                _LINE_CACHE.move_to_end(cache_key)
                return hit[1]

        from data_building.player_distributions import (
            build_profiles, correlation_pairs,
        )

        pool = l_pending + r_pending
        requests = [
            {"player_id": str(e["pid"]), "pos": e["pos"],
             "mean": e["full_proj"]}
            for e in pool if e["pid"] is not None
        ]
        profiles = build_profiles(requests, int(season), int(week)) if requests else {}

        k = len(pool)
        mean = np.zeros(k, dtype=np.float64)
        std = np.zeros(k, dtype=np.float64)
        alpha = np.zeros(k, dtype=np.float64)
        dud = np.zeros(k, dtype=np.float64)
        for i, e in enumerate(pool):
            prof = profiles.get(str(e["pid"])) if e["pid"] is not None else None
            frac = e["frac"]
            if prof is not None:
                full_std = float(prof.get("std") or 0.0)
                mean[i] = e["mean"]
                std[i] = full_std * (frac ** 0.5)
                alpha[i] = float(prof.get("skew_alpha") or 0.0)
                dud[i] = float(prof.get("dud_risk") or 0.0) * frac
            else:
                # No profile (pid-less placeholder): keep the old model's
                # per-position sigma so the slice still carries spread.
                mean[i] = e["mean"]
                std[i] = _winprob_sigma(e["pos"], e["full_proj"]) * (frac ** 0.5)
                alpha[i] = 2.0
                dud[i] = 0.0

        rng = np.random.default_rng(
            digest if seed is None else int(seed))
        u0 = rng.standard_normal((n_sims, k))
        u1 = rng.standard_normal((n_sims, k))
        dud_u = rng.random((n_sims, k))

        # Gaussian copula over the full pending pool, as the Lab builds
        # it: one Cholesky, applied to both normal streams.
        if k > 1:
            try:
                pairs = correlation_pairs(
                    [str(e["pid"]) for e in pool if e["pid"] is not None],
                    int(season))
            except Exception:
                pairs = {}
            if pairs:
                idx = {str(e["pid"]): i for i, e in enumerate(pool)
                       if e["pid"] is not None}
                corr = np.eye(k)
                for (a, b), rho in pairs.items():
                    if a in idx and b in idx:
                        corr[idx[a], idx[b]] = rho
                        corr[idx[b], idx[a]] = rho
                try:
                    chol = np.linalg.cholesky(corr)
                    u0 = u0 @ chol.T
                    u1 = u1 @ chol.T
                except np.linalg.LinAlgError:
                    pass  # non-PSD pair set: independent draws

        from math import pi, sqrt

        delta = alpha / np.sqrt(1.0 + alpha * alpha)
        omega = std / np.sqrt(np.maximum(1e-6, 1.0 - 2.0 * delta * delta / pi))
        xi = mean - omega * delta * sqrt(2.0 / pi)
        w2 = np.sqrt(np.maximum(0.0, 1.0 - delta * delta))
        draws = xi + omega * (delta * np.abs(u0) + w2 * u1)
        dud_draws = xi * 0.25 + omega * 0.3 * u1
        draws = np.where(dud_u < dud, dud_draws, draws)
        draws = np.maximum(draws, 0.0)

        n_left = len(l_pending)
        l_totals = l_lock + draws[:, :n_left].sum(axis=1)
        r_totals = r_lock + draws[:, n_left:].sum(axis=1)
        margin = l_totals - r_totals
        win_prob = float(
            (margin > 0).mean() + 0.5 * (margin == 0).mean())
        median_margin = float(np.median(margin))
        median_total = float(np.median(l_totals + r_totals))

        spread_mag = abs(_round_to_half(median_margin))
        fav_side = "left" if median_margin >= 0 else "right"
        fav_prob = win_prob if fav_side == "left" else 1.0 - win_prob
        result = {
            "win_prob": win_prob,
            "spread": -spread_mag,
            "total": _round_to_half(median_total),
            "fav_side": fav_side,
            "fav_ml": _american_odds(fav_prob),
            "dog_ml": _american_odds(1.0 - fav_prob),
        }
        with _LINE_CACHE_LOCK:
            _LINE_CACHE[cache_key] = (now, result)
            _LINE_CACHE.move_to_end(cache_key)
            while len(_LINE_CACHE) > _LINE_CACHE_MAX:
                _LINE_CACHE.popitem(last=False)
        return result
    except Exception:
        logging.getLogger(__name__).debug(
            "matchup line sim failed; falling back to analytic win prob",
            exc_info=True,
        )
        return None


def render_matchup_line_html(line: Optional[dict], left: dict, right: dict) -> str:
    """The slim line centred between the team names on a slide's team row.

    On phones the team row's grid moves it to its own full-width row
    under the names (the pre-2026-12-13 mobile layout). One muted line,
    favorite's full name and the values in bold:
    ``Caleb's Casting Couch -31.5 · ML -556/+556 · O/U 258.0``. A 0.0
    spread renders as PK. No label, no sim points: the projected totals
    already sit in the score row above it.
    """
    if not line:
        return ""
    fav = left if line.get("fav_side") == "left" else right
    fav_name = html.escape(str(fav.get("name") or ""))
    spread = float(line.get("spread") or 0.0)
    spread_txt = "PK" if spread == 0.0 else f"{spread:.1f}"
    total = float(line.get("total") or 0.0)
    return (
        "<div class=\"m-line\">"
        f"<span class=\"m-line-v\"><b class=\"m-line-fav\">{fav_name}</b> "
        f"<b>{spread_txt}</b></span>"
        "<span class=\"m-line-dot\">&middot;</span>"
        f"<span class=\"m-line-v\">ML <b>{int(line.get('fav_ml') or 0):+d}/"
        f"{int(line.get('dog_ml') or 0):+d}</b></span>"
        "<span class=\"m-line-dot\">&middot;</span>"
        f"<span class=\"m-line-v\">O/U <b>{total:.1f}</b></span>"
        "</div>"
    )


def compute_team_projections_for_weeks(
        matchups_by_week: dict[int, list[dict]],
        statuses_by_week: dict[int, dict],
        projections_by_week: dict[int, dict],
        roster_map: dict[str, str],  # roster_id -> owner name
) -> dict[tuple[int, str], float]:
    """
    Returns {(week, roster_id): live_proj_total}

    Assumes:
      - statuses_by_week: {week: {"statuses": {pid: status_str}}}
      - projections_by_week: {week: {"projections": {pid: proj_val}}}
      - matchups_by_week: {week: [ { "left": {...}, "right": {...} }, ... ]}
    """
    proj_by_roster: dict[tuple[int, str], float] = {}

    # reverse: owner display name -> roster_id (fallback if roster_id missing)
    owner_to_rid = {owner: rid for rid, owner in roster_map.items()}

    for week, matchups in matchups_by_week.items():
        # per-week statuses
        week_status_bundle = statuses_by_week.get(week) or {}
        week_status_by_pid = (week_status_bundle.get("statuses") or {}) if isinstance(week_status_bundle, dict) else {}

        # per-week projections
        if isinstance(projections_by_week, dict):
            week_proj_map = _week_proj_map_from_bundles(projections_by_week, week)
        else:
            # fallback – treat as already a flat {pid: proj_val}
            week_proj_map = projections_by_week or {}

        for m in matchups:
            for side in ("left", "right"):
                team = m.get(side) or {}
                rid = team.get("roster_id")

                # fallback if roster_id not in the team obj
                if rid is None:
                    rid = owner_to_rid.get(team.get("name", ""))

                if rid is None:
                    continue

                _, live_proj_total = team_live_totals(
                    team,
                    week_status_by_pid,
                    week_proj_map,
                )
                proj_by_roster[(week, str(rid))] = live_proj_total

    return proj_by_roster


def build_team_schedule_lookup(games: List[dict]) -> Dict[str, dict]:
    """
    Given a list of game dicts from Tank01 getNFLGamesForWeek,
    build a lookup: team_abv -> that week's game dict.

    Each team appears at most once per week, so mapping is safe.
    """
    lookup: Dict[str, dict] = {}
    for g in games:
        home = (g["home"] or "").upper()
        away = (g["away"] or "").upper()

        if home:
            for key in team_abbr_keys(home):
                lookup[key] = g
        if away:
            for key in team_abbr_keys(away):
                lookup[key] = g

    return lookup


def parse_game_datetime(game_time_str: str) -> datetime:
    """
    Convert Tank01 game date/time into a real datetime object.

    game_time_str: "8:15p" or "1:00a" (Tank01 style), or ISO
        "2026-10-04T20:25Z".
    """
    time_str = game_time_str.strip()

    # ISO format: parse as UTC, return Eastern-naive for comparison with
    # now_dt (which is Eastern-naive at the call site).
    if "T" in time_str:
        iso = time_str.replace("Z", "+00:00")
        dt_utc = datetime.fromisoformat(iso)
        dt_et = dt_utc.astimezone(ZoneInfo("America/New_York"))
        return dt_et.replace(tzinfo=None)

    time_str = time_str.lower()

    # Add missing "m"
    if time_str.endswith("a") or time_str.endswith("p"):
        time_str += "m"  # "8:15p" → "8:15pm"

    dt = datetime.strptime(f"{time_str}", "%I:%M%p")
    return dt


def has_any_stats(stats: Dict[str, Any]) -> bool:
    """
    Returns True if at least one numeric stat is non-zero.
    """
    for v in stats.values():
        if isinstance(v, (int, float)) and v != 0:
            return True
    return False


def format_player_stats(
        teams_stats: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
        team: str,
        pos: str,
        player: str,
) -> Optional[str]:
    """
    Returns a compact stat line with no player name.
    Supports: QB/RB/WR/TE, K (incl PK), IDP, and combined DEF/DST.
    """
    defensive_positions = {
        "DL", "DE", "DT",
        "EDGE",
        "LB", "ILB", "OLB",
        "DB", "CB", "S", "FS", "SS",
    }

    pos_norm = (pos or "").strip().upper()

    # ---------- helpers ----------
    def phrase(v: int | float, singular: str, plural: str) -> str:
        v_int = int(v)
        return f"{v_int} {singular if v_int == 1 else plural}"

    def first_key(d: Dict[str, Any], *keys: str, default: int | float = 0):
        for k in keys:
            if k in d and d.get(k) is not None:
                return d.get(k)
        return default

    def sum_numeric_fields(objs: Dict[str, Any]) -> Dict[str, float]:
        """
        objs: {name_key: {stat: val, ...}, ...}
        returns a single dict with all numeric stats summed.
        """
        combined: Dict[str, float] = {}
        for _, st in (objs or {}).items():
            if not isinstance(st, dict):
                continue
            for k, v in st.items():
                if isinstance(v, (int, float)):
                    combined[k] = combined.get(k, 0.0) + float(v)
        return combined

    def fmt_dst_line(combined: Dict[str, Any]) -> str:
        parts: list[str] = []

        # Common DST/defense keys across various feeds
        sack = first_key(combined, "sack", "sacks", "def_sack", "def_sacks", "idp_sack", "idp_sacks", default=0)
        ints = first_key(combined, "int", "ints", "def_int", "def_ints", "idp_int", default=0)
        ff = first_key(combined, "ff", "forced_fum", "forced_fumbles", "def_ff", "idp_ff", "idp_forced_fum", default=0)
        fr = first_key(combined, "fum_rec", "fumble_recovery", "fumble_recoveries", "def_fr", "idp_fum_rec", default=0)
        td = first_key(combined, "def_td", "dst_td", "td", "tds", "def_tds", "idp_td", default=0)

        pa = first_key(combined, "pts_allow", "points_allowed", "def_pts_allow", "dst_pa", default=0)
        ya = first_key(combined, "yds_allow", "yards_allowed", "def_yds_allow", "dst_ya", default=0)

        # Points allowed is meaningful even at zero (a shutout), so it shows
        # whenever the feed reports it. Everything else is a tally, so a 0 means
        # it did not happen -- drop it rather than pad the line with empties.
        if any(k in combined for k in ("pts_allow", "points_allowed", "def_pts_allow", "dst_pa")):
            parts.append(f"{int(pa)} PA")
        if sack: parts.append(phrase(sack, "Sack", "Sacks"))
        if ints: parts.append(phrase(ints, "INT", "INTs"))
        if fr: parts.append(phrase(fr, "fr", "fr"))
        if td: parts.append(phrase(td, "td", "tds"))
        if ff: parts.append(phrase(ff, "ff", "ff"))
        if ya: parts.append(f"{int(ya)} YA")

        return ", ".join(parts)

    # ---------- pick lookup bucket ----------
    if pos_norm == "PK":
        lookup_pos = "K"
    elif pos_norm in ("DEF", "DST", "D/ST"):
        lookup_pos = "DEF"
    else:
        lookup_pos = "IDP" if pos_norm in defensive_positions or pos_norm == "IDP" else pos_norm

    teams_stats = teams_stats or {}
    team_data = lookup_team_map(teams_stats, team) or {}

    parts: list[str] = []

    def add(v, singular: str, plural: str | None = None) -> None:
        """Append ``"N label"`` only when the value is truthy. A 0 means the
        event did not happen, so it is left off the line entirely."""
        if v:
            parts.append(phrase(v, singular, plural if plural is not None else singular))

    # Flat box-score shorthand for QB/RB/WR/TE: no group labels and no
    # bullet separator, one comma-separated line where each stat carries
    # its own unit word, TDs/INTs show only when they happened, and a lost
    # fumble appends at the very end:
    #   15 car, 75 yds, 1 TD, 4/5 rec, 41 yds
    #   24/33, 327 yds, 3 TD, 1 INT, 2 car, 15 yds, 1 fum lost
    def pass_group(cmp_v, att_v, py_v, ptd_v, ints_v) -> list[str] | None:
        if not (att_v or cmp_v or py_v or ptd_v or ints_v):
            return None
        bits: list[str] = []
        if att_v or cmp_v:
            bits.append(f"{int(cmp_v)}/{int(att_v)}")
            if py_v:
                bits.append(f"{int(py_v)} yds")
        elif py_v:
            bits.append(f"{int(py_v)} yds")
        if ptd_v:
            bits.append(f"{int(ptd_v)} TD")
        if ints_v:
            bits.append(f"{int(ints_v)} INT")
        return bits

    def rush_group(ra_v, ry_v, rtd_v) -> list[str] | None:
        if not (ra_v or ry_v or rtd_v):
            return None
        bits: list[str] = []
        if ra_v:
            bits.append(f"{int(ra_v)} car")
            bits.append(f"{int(ry_v)} yds")
        elif ry_v:
            bits.append(f"{int(ry_v)} yds")
        if rtd_v:
            bits.append(f"{int(rtd_v)} TD")
        return bits

    def rec_group(rec_v, tgt_v, rec_yds_v, rec_td_v) -> list[str] | None:
        if not (rec_v or tgt_v or rec_yds_v or rec_td_v):
            return None
        bits: list[str] = []
        if tgt_v:
            # rec/tgt keeps a real 0-catch game visible: 0/3 rec, 0 yds.
            bits.append(f"{int(rec_v)}/{int(tgt_v)} rec")
            bits.append(f"{int(rec_yds_v)} yds")
        elif rec_v:
            bits.append(f"{int(rec_v)} rec")
            bits.append(f"{int(rec_yds_v)} yds")
        elif rec_yds_v:
            bits.append(f"{int(rec_yds_v)} yds")
        if rec_td_v:
            bits.append(f"{int(rec_td_v)} TD")
        return bits

    # ---------- DEF/DST combined branch ----------
    if lookup_pos == "DEF":
        if not team_data:
            return None
        if isinstance(team_data.get("IDP"), dict) and team_data.get("IDP"):
            combined = sum_numeric_fields(team_data["IDP"])
        else:
            return None

        # A reported points-allowed is a real line on its own (fmt_dst_line
        # shows it even for a shutout); the all-zero tally gate must not
        # suppress a pa-only defense whose feed reported nothing else.
        if not has_any_stats(combined) and not any(
            k in combined
            for k in ("pts_allow", "points_allowed", "def_pts_allow", "dst_pa")
        ):
            return None

        return fmt_dst_line(combined)

    # ---------- normal per-player lookup ----------
    # Use the same canonical, historical-team-aware resolver used by the raw
    # entry/trust path; formatting must not have a weaker identity lookup.
    player_stats = player_week_stat_entry(teams_stats, team, lookup_pos, player)

    if not player_stats or not has_any_stats(player_stats):
        return None

    # ---------------- QB / RB / WR / TE ----------------
    if lookup_pos == "QB":
        cmp = first_key(player_stats, "pass_cmp", "pass_comp", "cmp", "completions", default=0)
        att = first_key(player_stats, "pass_att", "att", "attempts", default=0)
        py = player_stats.get("pass_yds", 0)
        ptd = player_stats.get("pass_td", 0)
        ints = player_stats.get("int", 0)
        ra = player_stats.get("rush_att", 0)
        ry = player_stats.get("rush_yds", 0)
        rtd = player_stats.get("rush_td", 0)
        fum_lost = first_key(player_stats, "fum_lost", "fumbles_lost", "fumble_lost", default=0)

        for g in (
            pass_group(cmp, att, py, ptd, ints),
            rush_group(ra, ry, rtd),
        ):
            if g:
                parts.extend(g)
        if fum_lost:
            parts.append(f"{int(fum_lost)} fum lost")

    elif lookup_pos in {"RB", "WR", "TE"}:
        ra = player_stats.get("rush_att", 0)
        ry = player_stats.get("rush_yds", 0)
        rtd = player_stats.get("rush_td", 0)
        rec = player_stats.get("rec", 0)
        tgt = first_key(player_stats, "tgt", "targets", "rec_tgt", default=0)
        rec_yds = player_stats.get("rec_yds", 0)
        rec_td = player_stats.get("rec_td", 0)
        fum_lost = first_key(player_stats, "fum_lost", "fumbles_lost", "fumble_lost", default=0)

        # Fixed order for every position: rush before rec, fum lost last.
        for g in (
            rush_group(ra, ry, rtd),
            rec_group(rec, tgt, rec_yds, rec_td),
        ):
            if g:
                parts.extend(g)
        if fum_lost:
            parts.append(f"{int(fum_lost)} fum lost")

    # ---------------- K / PK ----------------
    elif lookup_pos == "K":
        fg_m = first_key(player_stats, "fgm", "fg_made", "field_goals_made", default=0)
        fg_a = first_key(player_stats, "fga", "fg_att", "field_goals_attempted", default=0)
        xp_m = first_key(player_stats, "xpm", "xp_made", "pat_made", "extra_points_made", default=0)
        xp_a = first_key(player_stats, "xpa", "xp_att", "pat_att", "extra_points_attempted", default=0)
        fg_long = first_key(player_stats, "fg_long", "fg_longest", "fg_lng", "lng", default=0)

        if fg_a:
            parts.append(f"{int(fg_m)}/{int(fg_a)} fg")
        elif fg_m:
            parts.append(phrase(fg_m, "fg", "fg"))

        if xp_a:
            parts.append(f"{int(xp_m)}/{int(xp_a)} xp")
        elif xp_m:
            parts.append(phrase(xp_m, "xp", "xp"))

        if fg_long: parts.append(f"long {int(fg_long)}")

    # ---------------- IDP ----------------
    elif lookup_pos == "IDP":
        tkl = player_stats.get("idp_tkl", 0)
        tkl_solo = player_stats.get("idp_tkl_solo", 0)
        tkl_ast = player_stats.get("idp_tkl_ast", 0)
        qb_hit = player_stats.get("idp_qb_hit", 0)
        ff = player_stats.get("idp_ff", 0) or player_stats.get("idp_forced_fum", 0)
        sack = player_stats.get("idp_sack") or player_stats.get("idp_sk") or player_stats.get("idp_sacks") or 0
        int_def = player_stats.get("idp_int", 0)
        pd = player_stats.get("idp_pd", 0) or player_stats.get("idp_pass_def", 0)

        if tkl:
            parts.append(phrase(tkl, "tkl", "tkl"))
            breakdown_bits = []
            if tkl_solo: breakdown_bits.append(phrase(tkl_solo, "solo", "solo"))
            if tkl_ast: breakdown_bits.append(phrase(tkl_ast, "ast", "ast"))
            if breakdown_bits:
                parts[-1] += f" ({', '.join(breakdown_bits)})"

        add(sack, "sack", "sacks")
        add(ff, "ff", "ff")
        add(qb_hit, "qb hit", "qb hits")
        add(int_def, "int", "ints")
        add(pd, "pd", "pd")

    # ---------------- fallback ----------------
    else:
        for k, v in player_stats.items():
            if isinstance(v, int) and v != 0:
                parts.append(f"{k}={v}")

    if not parts:
        return None
    return ", ".join(parts)


# Sleeper's per-player feed keys differ slightly from the Footballguys weekly
# scrape that format_player_stats reads. Map them so a Sleeper line can reuse
# the exact same formatter (flat shorthand, zero-TD suppression, and all).
_SLEEPER_TO_WEEKSTATS = {
    "pass_cmp": "pass_cmp", "pass_att": "pass_att", "pass_yd": "pass_yds",
    "pass_td": "pass_td", "pass_int": "int",
    "rush_att": "rush_att", "rush_yd": "rush_yds", "rush_td": "rush_td",
    "rec": "rec", "rec_tgt": "tgt", "rec_yd": "rec_yds", "rec_td": "rec_td",
    "fum_lost": "fum_lost",
}


def _sleeper_skill_stat_line(season, w, pid, pos, name, team_code) -> Optional[str]:
    """A QB/RB/WR/TE/K/DEF box-score line built from the Sleeper per-player feed.

    Footballguys can miss a player entirely (rookies, mid-week adds), leaving a
    starter who clearly played with no line. Sleeper's feed -- the same source
    the player-modal game log reads -- has everyone, keyed by the starter's own
    pid, so this fills the gap. The Sleeper line is this week's real data (it is
    what the points are scored from), never a stale leftover.
    """
    if pos not in ("QB", "RB", "WR", "TE", "K", "DEF") or not pid or not team_code:
        return None
    try:
        week = load_sleeper_week_stats(season, w)
    except Exception:
        return None
    row = week.get(str(pid))
    if not isinstance(row, dict) and pos == "DEF":
        # The Sleeper payload keys team defenses by team abbreviation, not by
        # a player id -- Sleeper leagues use the abbreviation as the pid, but
        # other platforms carry a numeric/None pid, so fall back to the team
        # code (canonical and raw) before giving up on the line.
        for key in (canon_team(team_code), team_code):
            if key and isinstance(week.get(str(key)), dict):
                row = week.get(str(key))
                break
    if not isinstance(row, dict):
        return None
    mapped: Dict[str, Any] = {}
    for src, dst in _SLEEPER_TO_WEEKSTATS.items():
        v = row.get(src)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            mapped[dst] = v
    # Kicker stats: Sleeper uses fgm/fga/xpm/xpa directly.
    if pos == "K":
        for k in _SLEEPER_K_STAT_KEYS:
            v = row.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                mapped[k] = v
    # Defense stats: Sleeper uses sack/int/pts_allow/def_td etc. directly.
    if pos == "DEF":
        for k in _SLEEPER_DEF_STAT_KEYS:
            v = row.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                mapped[k] = v
    if not mapped:
        return None
    # Reuse the real formatter by handing it a one-player, one-team snapshot in
    # the shape it already understands. A DEF line is the exception: the
    # formatter's DEF branch sums the team's IDP bucket (its "team defense"
    # slot), never a per-player DEF bucket -- a synthetic {DEF: {...}} entry
    # always read back as no stats, so the Sleeper gap-fill could never
    # produce a defense line and final DST rows fell to "Stats unavailable".
    if pos == "DEF":
        synthetic = {team_code: {"IDP": {"team defense": mapped}}}
    else:
        synthetic = {team_code: {pos: {normalize_name(name): mapped}}}
    return format_player_stats(synthetic, team_code, pos, name)


def build_offense_rankings(teams_index: dict) -> dict:
    """
    Returns a dictionary ranking all teams by offensive metrics:
      - rush_yds_rank  (higher rush_yds_pg = better, rank 1 is best)
      - pass_yds_rank  (higher pass_yds_pg = better, rank 1 is best)
      - total_off_rank (combined yards + TDs, rank 1 is best)

    teams_index example:
      {
        "ARI": {
          "rush_yds_pg": 100.6,
          "pass_yds_pg": 236.7,
          "rush_td_pg": 0.75,
          "pass_td_pg": 1.58,
          ...
        },
        ...
      }

    Output:
      {
        "ARI": {
          "rush_yds_rank": 14,
          "pass_yds_rank": 10,
          "total_off_rank": 8,
        },
        "ATL": {...},
        ...
      }
    """

    TD_WEIGHT = 40.0  # treat 1 TD per game ~ 40 yards; tweak if desired

    rush_list = []
    pass_list = []
    total_list = []

    teams_index = canonical_teams_index(teams_index)

    for abbr, info in teams_index.items():
        rush_yds = info.get("rush_yds_pg")
        pass_yds = info.get("pass_yds_pg")
        rush_td = info.get("rush_td_pg")
        pass_td = info.get("pass_td_pg")

        # rushing yards list
        if rush_yds is not None:
            rush_list.append((abbr, float(rush_yds)))

        # passing yards list
        if pass_yds is not None:
            pass_list.append((abbr, float(pass_yds)))

        # total offense list (need at least both yardage numbers)
        if rush_yds is not None and pass_yds is not None:
            r_y = float(rush_yds)
            p_y = float(pass_yds)
            r_td = float(rush_td) if rush_td is not None else 0.0
            p_td = float(pass_td) if pass_td is not None else 0.0

            total_yards = r_y + p_y
            tds_pg = r_td + p_td
            total_score = total_yards + TD_WEIGHT * tds_pg

            total_list.append((abbr, total_score))

    # Sort: higher is better for offense
    rush_sorted = sorted(rush_list, key=lambda x: x[1], reverse=True)
    pass_sorted = sorted(pass_list, key=lambda x: x[1], reverse=True)
    total_sorted = sorted(total_list, key=lambda x: x[1], reverse=True)

    rankings = {abbr: {} for abbr in teams_index.keys()}

    for rank, (abbr, _) in enumerate(rush_sorted, start=1):
        rankings[abbr]["rush_yds_rank"] = rank

    for rank, (abbr, _) in enumerate(pass_sorted, start=1):
        rankings[abbr]["pass_yds_rank"] = rank

    for rank, (abbr, _) in enumerate(total_sorted, start=1):
        rankings[abbr]["total_off_rank"] = rank

    return rankings


def _matchup_games_in_progress(m: dict, status_by_pid: dict) -> bool:
    """True when any starter on either side has a game currently in progress."""
    for side in ("left", "right"):
        for p in ((m.get(side) or {}).get("starters") or []):
            if p is None:
                continue  # empty slot placeholder (see _normalize_starter_slots)
            pid = p.get("pid")
            status = status_by_pid.get(pid, STATUS_NOT_STARTED)
            if pid is not None and status == STATUS_NOT_STARTED:
                status = status_by_pid.get(str(pid), status)
            if status == STATUS_IN_PROGRESS:
                return True
    return False


# ── Win % graph (expanding win bar) ─────────────────────────────────────
# The win bar grows in place into a one-line win-probability graph rebuilt
# from saved ScoreZone plays (dashboard_services.win_prob_graph, served by
# /api/matchups/win-graph). The server only renders the component shell:
# the client fetches the series on first expand and removes the component
# when the endpoint says no graph exists (outside the Thu-Tue window, or
# no captured plays), so a slide never shows a graph that has no data.
# On live/projection weeks the shell itself is gated on availability: it
# renders only once a starter in the matchup has started (captured plays
# can exist), so a pregame slide shows the plain win bar with no
# "Win % graph" hint at all.

_WPG_WINDOW_LABELS = ("Pregame", "Thu night", "Sun 1 PM", "Sun 4 PM", "Sun night", "Mon night")

_WPG_HINT_HTML = (
    '<span class="m-wpg-hint">Win % Graph</span>'
    '<span class="m-wpg-chev" aria-hidden="true">'
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none">'
    '<path d="M6 9l6 6 6-6" stroke="currentColor" stroke-width="2.4" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg></span>'
)


def _wpg_panel_html() -> str:
    labels = "".join(f"<span>{label}</span>" for label in _WPG_WINDOW_LABELS)
    return (
        '<div class="m-wpg-panel" hidden><div class="m-wpg-panel-in">'
        # Instant-open loading line: the click expands the panel at
        # once with this inside while the series fetch is in flight;
        # CSS shows it only under .m-wpg--loading (Kaedon, 2026-12-28).
        '<div class="m-wpg-loading">Loading…</div>'
        '<div class="m-wpg-stage"><div class="m-wpg-chart"></div>'
        '<div class="m-wpg-pop" hidden></div></div>'
        # Window time labels sit ABOVE the percentage row
        # (Kaedon 2026-12-17): timestamps first, then the percentages.
        # Percentages only in the legend row: the team names already
        # headline the matchup directly below the panel, so repeating
        # them here was a duplicate (Kaedon 2026-12-17).
        f'<div class="m-wpg-windows" aria-hidden="true">{labels}</div>'
        '<div class="m-wpg-legend">'
        '<div class="m-wpg-leg m-wpg-leg-l"><span class="m-wpg-leg-pct" data-wpg-leg-l></span></div>'
        '<div class="m-wpg-leg m-wpg-leg-r"><span class="m-wpg-leg-pct" data-wpg-leg-r></span></div>'
        '</div>'
        '</div></div>'
    )


def _win_graph_component_html(
        *, platform: Any, league_id: Any, season: Any, week: Any,
        left: dict, right: dict, bar_html: str, final: bool = False,
) -> str:
    """Component shell around (or, for a finalized week, in place of) the
    win bar. ``final`` components start hidden: the client fills the bar
    from the rebuilt series' last point and reveals it, or removes the
    component when no graph exists."""
    def _esc(v: Any) -> str:
        return html.escape(str(v or ""), quote=True)

    cls = "m-wpg m-wpg--final" if final else "m-wpg"
    hidden = " hidden" if final else ""
    return (
        f'<div class="{cls}" data-wpg{hidden}'
        f' data-platform="{_esc(platform)}" data-league-id="{_esc(league_id)}"'
        f' data-season="{_esc(season)}" data-week="{_esc(week)}"'
        f' data-left-rid="{_esc((left or {}).get("roster_id"))}"'
        f' data-right-rid="{_esc((right or {}).get("roster_id"))}"'
        f' data-left-name="{_esc((left or {}).get("name"))}"'
        f' data-right-name="{_esc((right or {}).get("name"))}">'
        f"{bar_html}{_wpg_panel_html()}</div>"
    )


def matchup_mid_round_leg(matchup, week=None, explicit=None) -> bool:
    """True when this matchup's week is a non-final leg of a multi-week
    playoff round, so no win/loss may be credited for it yet.

    Sources, in order: an explicit caller flag; flags a preview builder
    stamped on the matchup dict itself (``mid_round_leg`` /
    ``is_mid_round_leg`` / ``round_complete=False``); a span end stamped
    on the dict (``round_span_end`` / ``span_end`` / ``round_span`` /
    ``span`` / ``round_weeks[bracket_round]``) compared with ``week``.
    Absent every signal the answer is False (fail-closed): one-week
    rounds have span_end == week and are never mid-round.
    """
    if explicit is not None:
        return bool(explicit)
    if not isinstance(matchup, dict):
        return False
    if matchup.get("mid_round_leg") or matchup.get("is_mid_round_leg"):
        return True
    if matchup.get("round_complete") is False:
        return True
    if week is None:
        return False
    try:
        wk = int(week)
    except (TypeError, ValueError):
        return False
    end = matchup.get("round_span_end")
    if end is None:
        end = matchup.get("span_end")
    if end is None:
        for _k in ("round_span", "span"):
            _sp = matchup.get(_k)
            if isinstance(_sp, (list, tuple)) and len(_sp) >= 2:
                end = _sp[1]
                break
    if end is None:
        _rw = matchup.get("round_weeks")
        if isinstance(_rw, dict):
            _rnd = matchup.get("bracket_round")
            _sp = _rw.get(_rnd)
            if _sp is None and _rnd is not None:
                _sp = _rw.get(str(_rnd))
            if isinstance(_sp, (list, tuple)) and len(_sp) >= 2:
                end = _sp[1]
    if end is not None:
        try:
            return int(end) > wk
        except (TypeError, ValueError):
            return False
    return False


def _ambient_mid_round_leg(matchup, week, league_id=None, platform=None,
                           season=None) -> bool:
    """Best-effort mid-round check from ambient league settings + the
    provider bracket, for slides whose matchup dict carries bracket
    provenance but no stamped span. Any failure resolves to False:
    surfaces degrade to their previous behaviour, never to a guess.
    """
    try:
        if not isinstance(matchup, dict):
            return False
        if matchup.get("bracket_round") is None or not league_id or not platform:
            return False
        settings = get_league_settings() or {}
        pws = int(settings.get("playoff_week_start") or 0)
        if not pws:
            return False
        rounds = set()
        for _kind in ("winners", "losers"):
            try:
                for _b in (get_bracket(platform, league_id, _kind, season) or []):
                    if isinstance(_b, dict) and _b.get("r") is not None:
                        rounds.add(int(_b["r"]))
            except Exception:
                continue
        if not rounds:
            return False
        from dashboard_services.service import week_is_mid_round_leg
        return bool(week_is_mid_round_leg(pws, sorted(rounds), settings, week))
    except Exception:
        return False


def render_matchup_slide(
        season: str,
        m: dict,
        w: int,
        proj_week: int,
        status_by_pid: dict[str, str],
        projections: dict[str, float],
        players: dict,
        teams: dict,
        team_game_lookup: dict,
        fpts_against: Optional[dict] = None,
        viewer_roster_id: Optional[str] = None,
        compact: bool = False,
        scoring_settings: Optional[dict] = None,
        is_gotw: bool = False,
        gotw_selection: Optional[dict] = None,
        roster_positions: Optional[List[str]] = None,
        div_records: dict = None,
        league_id: Optional[str] = None,
        rzm_hub_html: str = "",
        div_by_rid: Optional[dict] = None,
        streaks: Optional[dict] = None,
        live_week_stats: Optional[dict] = None,
        win_prob_out: Optional[dict] = None,
        schedule_lookup: Optional[dict] = None,
        platform: Optional[str] = None,
        mid_round_leg: Optional[bool] = None,
        round_span_end=None,
) -> str:
    """One slide with rows like:
       [Left Name] [Left Pts/Proj] [Right Pts/Proj] [Right Name]

    roster_positions: the league's lineup slots (e.g. QB/RB/WR/TE/FLEX/
    SUPER_FLEX/K/DEF/BN). Starter lists are realigned to the canonical
    slot order by position eligibility before pairing, so providers that
    report slots in slot-id order (ESPN) or omit empty slots still render
    the right centre chip per row. Short/missing slot data falls back to
    the old player-position chip for that row.

    viewer_roster_id: when the viewer's own team wins this (current, finalized)
    week, the slide plays the bigger "final whistle" takeover instead of the
    small matchup-win pop.

    compact: dashboard slides render only m-head + m-win-bar (no starter body).

    div_records: optional {roster_id: (w, l, t)} of records vs division
    opponents; when given, the team header record renders as "2-1 (2-0)".

    streaks: optional {roster_id: 'W3'/'L2'} current streaks; when given,
    the team meta line appends the streak, e.g. "@user - 4-0 (2-0) (W4)".

    league_id: when given (and the slide is not compact), Sunday drama is
    active: live weeks compare each poll's win-probability favorite against the
    last recorded snapshot and play a lead-change moment on a flip. With
    ``platform`` also given, the win bar carries the Win % graph component
    (live weeks) and completed weeks get its final form in place of the
    retired Turning Points list.
    """
    proj = w > proj_week
    completed_week = not proj
    # A week strictly before the current/last-final week (proj_week) is fully
    # finalized: its box scores come from that week's own snapshot file
    # (load_week_stats(season, w)), which is season+week specific and cannot be
    # a "last year's Week N" leftover. The stale-leftover trust gate only needs
    # to guard the live/most-recent week, so past weeks show their real lines
    # for every position (K/DEF/IDP included) once the game has started.
    past_week = w < proj_week
    compact = bool(compact)
    allow_live = _allow_live_game_indicators(season)

    # Heavy stuff: do once per call. Compact slides skip week stats / schedule.
    _fpts_pos_cache: dict = {}
    if compact:
        offense_ranks = {}
        _fpts_data: dict = {}
        week_stats = {}
        # Compact keeps its no-loads contract (no week stats, no
        # schedule fetch): a caller that needs the compact slide's win
        # sim to match the full slide's — the dashboard — passes the
        # shared schedule lookup in explicitly via schedule_lookup.
        team_schedule_lookup = schedule_lookup or {}
    else:
        teams_index, offense_ranks, team_schedule_lookup = slide_shared_lookups(season, w)
        _fpts_data = fpts_against or {}
        week_stats = _week_stats_for_slide(season, w, ensure_sleeper=past_week)
        if live_week_stats:
            # Live stat-line overlay (current week, live/final games only;
            # built by apply_live_matchup_overlay). Sleeper-live-stamped
            # entries win over the snapshot's lines for the players the
            # fresh feed has.
            try:
                week_stats = _merge_live_week_stats(week_stats, live_week_stats)
            except Exception:
                logger.debug("[matchups] live week-stats merge failed", exc_info=True)

    # Live game progress: lets in-progress starters project their finish (banked
    # points + remaining projection) instead of freezing at their current score,
    # so team totals and the win bar track the games as they play.
    # For future-week previews, today's live scores are from a different week
    # (e.g., viewing Week 5 on Tuesday shows Week 4 MNF finals). Ignore final
    # games from the live lookup so player rows fall back to the upcoming
    # matchup schedule. In-progress games are kept: they drive the live
    # projected-finish blend.
    if proj and team_game_lookup:
        _slide_game_lookup = {
            k: g for k, g in team_game_lookup.items()
            if str((g or {}).get("gameStatusCode") or "").strip() != "2"
        }
    else:
        _slide_game_lookup = team_game_lookup
    _frac_lookup = make_frac_lookup(_slide_game_lookup, team_schedule_lookup)
    _margin_lookup = make_margin_lookup(_slide_game_lookup, team_schedule_lookup)
    # Live injury designations (Sleeper feed) for the win-probability
    # paths below: a starter ruled out mid-game banks his points and
    # carries no remaining projection. Only live/upcoming-week slides
    # resolve the feed -- a completed week's numbers must never be
    # repriced by today's designation. Fail-soft {} (no change).
    _injury_by_pid = _live_injury_map() if proj else {}

    # Live-status correction: status_by_pid is built from the on-disk week
    # schedule, whose row for a game can stay "pre" while the game is being
    # played (a flexed or mis-parsed kickoff epoch in that frozen file;
    # PIT @ PHI 2026-11-22 left every starter on both teams rendering PROJ
    # in Q2). The slide's live scoreboard lookup already paints that game's
    # Q2 clock and drive bar, so its verdict promotes a not-started status
    # here -- rows, header totals and the win bar all read this map.
    #
    # The same stale epoch can also run the other way: the frozen schedule
    # had LV @ CLE at 1:00 PM in Week 12 2026, the game moved to 8:20 PM,
    # and the epoch window flipped every CLE/LV starter to "post" at
    # 4:00 PM -- hours before kickoff -- so their rows rendered a final
    # 0.0 with no projection while their own kickoff line read 8:20 PM.
    # So a started/final status is demoted back to not-started when the
    # live scoreboard's verdict for that game is "pre" AND its kickoff
    # epoch is still in the future AND the player has banked no points:
    # that combination is proof the game has not kicked off, whatever the
    # frozen schedule's epoch said. Bye verdicts are untouched.
    _status_by_pid = status_by_pid
    if _slide_game_lookup:
        _promoted = None
        for _side in ("left", "right"):
            for _p in ((m.get(_side) or {}).get("starters") or []):
                if not _p:
                    continue
                _pid = _p.get("pid")
                _cur = status_by_pid.get(_pid) if _pid is not None else None
                if _cur not in (
                    STATUS_NOT_STARTED, STATUS_IN_PROGRESS, STATUS_FINAL,
                ):
                    continue
                _game = lookup_team_map(
                    _slide_game_lookup, str(_p.get("nfl") or "").upper())
                if _game is None:
                    continue
                _live = normalize_game_status_from_scoreboard(_game)
                if _cur == STATUS_NOT_STARTED:
                    if _live == "in":
                        _new = STATUS_IN_PROGRESS
                    elif _live == "post":
                        _new = STATUS_FINAL
                    else:
                        continue
                else:
                    if _live != "pre":
                        continue
                    _banked = _p.get("pts")
                    if (
                        isinstance(_banked, (int, float))
                        and not isinstance(_banked, bool)
                        and _banked > 0
                    ):
                        continue
                    try:
                        _kickoff = float(_game.get("gameTime_epoch"))
                    except (TypeError, ValueError):
                        continue
                    if _kickoff <= time.time():
                        continue
                    _new = STATUS_NOT_STARTED
                if _promoted is None:
                    _promoted = dict(status_by_pid)
                _promoted[_pid] = _new
        if _promoted is not None:
            _status_by_pid = _promoted

    def _get_fpts_rank(team: str, pos: str):
        if not _fpts_data:
            return None, 0.0
        if pos not in _fpts_pos_cache:
            vals = [(t, _fpts_data.get(t, {}).get(pos, 0)) for t in _fpts_data]
            vals.sort(key=lambda x: x[1], reverse=True)
            _fpts_pos_cache[pos] = {t: i + 1 for i, (t, _) in enumerate(vals)}
        rank = _fpts_pos_cache.get(pos, {}).get(team)
        fpts_val = float(_fpts_data.get(team, {}).get(pos, 0))
        return rank, fpts_val

    # Projections for this week (dict {pid: proj_val})
    week_proj_map = _week_proj_map_from_bundles(projections, w)
    # Lazy raw-file fallback (same source Scout uses) when the bundle is empty
    # or a starter pid is missing -- common for Yahoo where scoreboard rows omit
    # lineups and the first paint races projection hydration.
    _raw_week_proj: Optional[Dict[str, Any]] = None

    def _raw_week_map() -> Dict[str, Any]:
        nonlocal _raw_week_proj
        if _raw_week_proj is None:
            try:
                from utils.utils import load_week_projection
                _raw_week_proj = load_week_projection(int(season), int(w)) or {}
            except Exception:
                _raw_week_proj = {}
        return _raw_week_proj

    def _pid_proj(pid: Any, pos: str = "") -> float:
        mapped = _proj_value_for_pid(
            week_proj_map, pid,
            raw_week_map=None, scoring_settings=scoring_settings, pos=pos,
        )
        if mapped != 0.0 or (pid is not None and str(pid) in week_proj_map):
            return mapped
        # Bundle miss (or explicit absence): try the raw weekly file once.
        return _proj_value_for_pid(
            week_proj_map, pid,
            raw_week_map=_raw_week_map(),
            scoring_settings=scoring_settings,
            pos=pos,
        )

    # Cache NFL score lookups per date
    score_cache: dict[str, dict] = {}

    def get_team_game_from_scores(game_date_str: str, team_abv: str) -> Optional[dict]:
        """
        Lazily fetch scores for a given date once, then reuse for all players.
        """
        if not game_date_str:
            return None
        if game_date_str not in score_cache:
            scores_body = get_nfl_scores_for_date(game_date_str)
            score_cache[game_date_str] = build_team_game_lookup(scores_body) if scores_body else {}
        return score_cache[game_date_str].get(team_abv)

    today_str = date.today().strftime("%Y%m%d")
    now_dt = datetime.now()

    def _score_html(t, proj_mode: bool) -> tuple[str, bool]:
        """Returns (html, has_live_proj). has_live_proj=True means actual+proj stacked."""
        if not proj_mode:
            points = f"{t['pts_total']:.2f}" if isinstance(t.get("pts_total"), (int, float)) else "-"
            return f"<span class='num'>{points}</span>", False
        lineup_actual, live_proj_total = team_live_totals(
            t, _status_by_pid, week_proj_map,
            proj_lookup=_pid_proj, frac_lookup=_frac_lookup,
            injury_by_pid=_injury_by_pid,
        )

        def _trend_arrow(live) -> str:
            """Up/down arrow comparing the live projected final to the pregame
            projection, so the header shows whether the team is beating or
            missing its number in real time."""
            pregame = t.get("proj_total")
            if not isinstance(pregame, (int, float)) or not isinstance(live, (int, float)):
                return ""
            if live > pregame + 0.05:
                return ("<span class='mb-trend mb-trend-up' "
                        "aria-label='projection trending up'>&#9650;</span>")
            if live < pregame - 0.05:
                return ("<span class='mb-trend mb-trend-down' "
                        "aria-label='projection trending down'>&#9660;</span>")
            return "<span class='mb-trend mb-trend-flat' aria-hidden='true'>&#9644;</span>"

        any_started = any(
            _status_by_pid.get(p.get("pid"), STATUS_NOT_STARTED) in (STATUS_IN_PROGRESS, STATUS_FINAL)
            for p in (t.get("starters") or [])
            if p  # skip None placeholders for empty slots
        )
        # No games started yet: the "live" total is just today's summed
        # projections, so a trend arrow would only show drift between two
        # projection snapshots, not real performance. Show it once players
        # are actually on the field.
        if not any_started:
            # Provider scoreboard projection is authoritative when the
            # provider publishes one (Fleaflicker does): the site-summed
            # per-player total can diverge from it (Dec 24, league 92916:
            # feed projected 132.20/124.46 at 0-0 while the header showed
            # phantom 122-123 site sums). Fall back to the summed total
            # only when the provider gave no projection (e.g. Sleeper).
            _pregame = t.get("proj_total")
            _headline = (
                float(_pregame)
                if isinstance(_pregame, (int, float)) and _pregame > 0
                else live_proj_total
            )
            return f"<span class='num m-proj-only'>{_headline:.1f}</span>", False
        # Provider scoreboard totals remain authoritative.  A partially mapped
        # Yahoo lineup may enrich rows but must never zero the matchup header.
        actual_total = t.get("pts_total")
        if not isinstance(actual_total, (int, float)):
            starters = [p for p in (t.get("starters") or []) if p]
            lineup_complete = bool(starters) and all(
                isinstance(p.get("pts"), (int, float)) for p in starters
            )
            actual_total = lineup_actual if lineup_complete else 0.0
        return (f"<span class='num'>{actual_total:.1f}</span>"
                f"<span class='proj'>{live_proj_total:.1f}"
                f"{_trend_arrow(live_proj_total)}</span>"), True

    def _div_record_for(rid) -> Optional[tuple]:
        """(w, l, t) vs division opponents for a roster id, or None."""
        if div_records is None:
            return None
        try:
            key = int(rid)
        except (TypeError, ValueError):
            return None
        rec = div_records.get(key)
        if rec is None:
            rec = div_records.get(str(rid))
        # Divisions are active (caller passed the map); a team with no
        # division games yet shows 0-0 rather than dropping the parenthetical.
        return rec if rec is not None else (0, 0, 0)

    def _espn_avatar(t) -> str:
        """Avatar img for the ESPN score row (flanks the big scores).

        A team with no logo -- or a logo URL that fails to load -- keeps
        its avatar slot via the generated monogram crest (the same
        last-resort identity team_avatar uses). Hiding a failed img with
        display:none removes the grid item entirely: auto-placement then
        packs both scores and the surviving avatar into the middle of
        the row and leaves the right half empty, which is the lopsided
        header Kaedon screenshotted for a logo-less ESPN team.
        """
        ava = t.get("avatar") or ""
        crest = ""
        try:
            from dashboard_services.team_crest import team_crest_data_uri
            crest = team_crest_data_uri(t.get("name") or "Team")
        except Exception:
            crest = ""
        if not ava:
            if crest:
                return (f"<img class='m-espn-av' src='{crest}' alt='' "
                        f"loading='lazy' decoding='async'>")
            return "<div class='m-espn-av'></div>"
        if crest:
            return (f"<img class='m-espn-av' src='{html.escape(str(ava), quote=True)}' "
                    f"alt='' loading='lazy' decoding='async' "
                    f"onerror=\"this.onerror=null;this.src='{crest}'\">")
        return (f"<img class='m-espn-av' src='{html.escape(str(ava), quote=True)}' "
                f"alt='' loading='lazy' decoding='async'>")

    def _espn_score_block(t, side: str) -> str:
        """Big score number with a small 'proj X' line underneath (when useful)."""
        score_html, has_live = _score_html(t, proj)
        m_num = re.search(r"<span class='(num[^']*)'>([^<]+)</span>", score_html)
        big = html.escape(m_num.group(2)) if m_num else "-"
        proj_only = bool(m_num and "m-proj-only" in m_num.group(1))
        num_cls = "m-espn-num m-proj-only" if proj_only else "m-espn-num"
        proj_line = ""
        if proj:
            if has_live:
                m_proj = re.search(
                    r"<span class='proj'>([\d.]+)(<span class='mb-trend.*?</span>)?</span>",
                    score_html,
                )
                if m_proj:
                    trend = m_proj.group(2) or ""
                    proj_line = (f"<div class='m-espn-proj'>"
                                 f"proj {html.escape(m_proj.group(1))}{trend}</div>")
            else:
                pregame = t.get("proj_total")
                if isinstance(pregame, (int, float)) and m_num:
                    try:
                        same = abs(float(pregame) - float(m_num.group(2))) <= 0.05
                    except (ValueError, TypeError):
                        same = False
                    # Skip the proj line when it just repeats the big number.
                    if not same:
                        proj_line = f"<div class='m-espn-proj'>proj {pregame:.1f}</div>"
        # Compact mobile header: the win percentage rides on the projection
        # line (the bar's own end labels are hidden there). _wp_by_side is
        # filled by the win-probability block before this helper is called
        # from the slide template; it stays empty on completed weeks.
        _wp = _wp_by_side.get(side)
        if _wp:
            _wp_span = (f"<span class='m-espn-wp' style='color:{_wp[1]}'>"
                        f"&middot; {_wp[0]}%</span>")
            if proj_line:
                proj_line = proj_line[:-len("</div>")] + " " + _wp_span + "</div>"
            else:
                proj_line = f"<div class='m-espn-proj'>{_wp_span}</div>"
        align = "left" if side == "left" else "right"
        cls = "m-espn-score-l" if side == "left" else "m-espn-score-r"
        return (f"<div class='m-espn-score {cls}' style='text-align:{align}'>"
                f"<div class='{num_cls}'>{big}</div>{proj_line}</div>")

    def _espn_streak_for(rid) -> str:
        """' (W4)' / ' (L1)' span, green/red, or '' when no streak data."""
        if not streaks:
            return ""
        s = streaks.get(str(rid))
        if s is None:
            s = streaks.get(rid)
        if not s:
            return ""
        s = str(s).strip().upper()
        if len(s) < 2 or s[0] not in ("W", "L"):
            return ""
        cls = "m-streak-w" if s[0] == "W" else "m-streak-l"
        return f" <span class='{cls}'>({html.escape(s)})</span>"

    def _espn_team_info(t, side: str) -> str:
        """Team name + '@user - W-L (dW-dL) (W4)' meta line."""
        rid = t.get('roster_id', '')
        name = t.get('name') or ''
        record = t.get('record', '0-0')
        _div = _div_record_for(rid)
        div_txt = ""
        if _div is not None and record != "-":
            _dtxt = f"{_div[0]}-{_div[1]}" + (f"-{_div[2]}" if _div[2] else "")
            div_txt = f" ({html.escape(_dtxt)})"
        username = t.get('username') or ''
        user_txt = f"@{html.escape(username)}" if username else ""
        rec_txt = html.escape(record) if record else ""
        meta_bits = " &middot; ".join(b for b in (user_txt, rec_txt + div_txt) if b)
        streak_txt = _espn_streak_for(rid)
        name_el = (f"<div class='m-espn-tname team-clickable' style='cursor:pointer;' "
                   f"data-roster-id='{rid}' data-team-name='{html.escape(name, quote=True)}'>"
                   f"{html.escape(name)}</div>")
        side_cls = "m-espn-team-l" if side == "left" else "m-espn-team-r"
        return (f"<div class='m-espn-team {side_cls}'>{name_el}"
                f"<div class='m-espn-meta'>{meta_bits}{streak_txt}</div></div>")


    def format_team_game_line(team_abv: str, game: dict, pos: str, side: str) -> str:
        if not team_abv or not game:
            return ""

        home = canon_team(game.get("home")) or str(game.get("home") or "").upper()
        away = canon_team(game.get("away")) or str(game.get("away") or "").upper()
        t_up = (canon_team(team_abv) or team_abv).upper()
        home_keys = set(team_abbr_keys(home))
        away_keys = set(team_abbr_keys(away))
        if t_up not in home_keys and t_up not in away_keys:
            return ""

        is_home = t_up in home_keys
        opp = away if is_home else home
        status_code = str(game.get("gameStatusCode") or "0")  # '0' scheduled, '1' live, '2' final
        game_date = str(game.get("gameDate") or game.get("gameID", "")[:8])  # '20251204'
        game_time = str(game.get("gameTime") or "")  # '8:15p'

        # quick status correction by date
        if game_date < today_str:
            status_code = "2"
        elif game_date == today_str and game_time:
            try:
                # parse_game_datetime parses only the clock time, so its date
                # defaults to 1900 -- anchor it to today before comparing to now,
                # otherwise the kickoff is always "in the past" and a game later
                # today is never corrected back to scheduled.
                kickoff = parse_game_datetime(game_time).replace(
                    year=now_dt.year, month=now_dt.month, day=now_dt.day
                )
                if kickoff > now_dt:
                    # future kick within same date – treat as scheduled
                    status_code = "0"
                elif status_code == "0":
                    # Kickoff today is already past but the feed still
                    # reports scheduled: the game has started. The 9:30am
                    # international game sat in this state for hours
                    # (2026-10-25: PIT starters showed a pregame line and
                    # no stats beside real points). Inside the ~3h game
                    # window call it live; past it, final -- the final
                    # branch reads the real score from the scores API.
                    status_code = "2" if now_dt - kickoff >= timedelta(hours=3) else "1"
            except ValueError:
                logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

        if status_code == "0":
            dow = ""
            if game_date:
                try:
                    dt = datetime.strptime(game_date, "%Y%m%d")
                    dow = dt.strftime("%a")
                except ValueError:
                    logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

            display_time = game_time
            if display_time.endswith("p"):
                display_time = display_time[:-1] + " pm"
            elif display_time.endswith("a"):
                display_time = display_time[:-1] + " am"
            elif "T" in display_time:
                # ISO format (e.g. "2026-10-04T20:25Z") -- parse as UTC and
                # show in Eastern as "4:25 PM".
                try:
                    iso = display_time.replace("Z", "+00:00")
                    dt_utc = datetime.fromisoformat(iso)
                    et = ZoneInfo("America/New_York")
                    dt_et = dt_utc.astimezone(et)
                    # Update dow from the ET date in case UTC midnight crossover
                    dow = dt_et.strftime("%a")
                    display_time = dt_et.strftime("%-I:%M %p").lower().replace(" ", "")
                    # "4:25pm" -> "4:25 PM"
                    display_time = display_time[:-2] + " " + display_time[-2:].upper()
                except (ValueError, KeyError):
                    logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

            off_ranks = offense_ranks.get(opp, {})

            suffix = ""
            if pos in ("QB", "WR", "TE", "RB", "K"):
                fpts_pos = pos
                opp_rank, fpts_val = _get_fpts_rank(opp, fpts_pos)
                if opp_rank is not None:
                    suffix = f" (#{opp_rank})"
            elif pos == "DEF":
                opp_rank = off_ranks.get("total_off_rank")
                if opp_rank is not None:
                    suffix = f" (#{opp_rank})"
            opponent = ("@ " + opp) if not is_home else ("vs " + opp)
            # Separate semantic pieces so narrow matchup columns can wrap at
            # useful boundaries instead of clipping one long metadata string.
            return (f"<span class='m-game-kickoff'>{html.escape(' '.join(x for x in [dow, display_time] if x))}</span> "
                    f"<span class='m-game-opponent'>{html.escape(opponent)}</span> "
                    f"<span class='m-game-rank'>{html.escape(suffix.strip())}</span>").strip()

        # For live/final, pull from scores API once per date
        game_date_std = game_date  # already YYYYMMDD
        score_str = ""
        score_game = get_team_game_from_scores(game_date_std, team_abv)

        if score_game:
            if is_home:
                my_pts = score_game.get("homePts")
                opp_pts = score_game.get("awayPts")
            else:
                my_pts = score_game.get("awayPts")
                opp_pts = score_game.get("homePts")

            if my_pts is not None and opp_pts is not None:
                score_str = f"{my_pts}-{opp_pts}"

        if status_code == "1":
            line_score = game.get("lineScore") or {}
            period = line_score.get("period", "")
            clock = game.get("gameClock", "")
            prefix = "@ " + opp if not is_home else "vs " + opp
            # "Q" prefix on the quarter number: "3 5:35" -> "Q3 5:35"
            period_txt = str(period).strip()
            if period_txt.isdigit():
                period_txt = f"Q{period_txt}"
            live_clock = " ".join(str(x) for x in [period_txt, clock] if x).strip()
            rest = " ".join(x for x in [score_str, prefix] if x).strip()

            if not allow_live:
                return " ".join(x for x in [score_str, live_clock, prefix] if x).strip()

            # Live dot glued to the game clock as one non-wrapping unit, so it
            # sits with the clock instead of orphaning onto its own line once the
            # box-score text is allowed to wrap.
            live_unit = f"<span class='mb-live'><span class='live-dot'></span>{live_clock}</span>".strip()
            return f"{live_unit} {rest}".strip() if rest else live_unit

        if status_code == "2":
            prefix = "@ " + opp if not is_home else "vs " + opp
            return _format_final_game_line(score_str, prefix)

        return ""

    def player_bits(
            p,
            side: str,
            left_side: bool,
            slot: str = "",
    ):
        if not p:
            # Must match the 9-tuple success path: info, pos, actual, proj, bye,
            # not_started, stats, nfl, pid. Empty starter slots (zip_longest fill)
            # hit this branch and used to 500 the dashboard on league switch.
            # Visible placeholder instead of a blank cell + big 0.0: the name
            # reads Empty, the sub-line names the lineup slot, and actual is
            # None so _score_box renders an em dash (numeric consumers skip
            # falsy starters, so totals / win prob still count the slot as 0).
            _slot_label = _slot_chip(slot, "", "")[1] if slot else ""
            _meta = f"{_slot_label} \u2022 No starter" if _slot_label else "No starter"
            _info = (
                "<div class='mb-info mb-info--empty'>"
                "<span class='pname empty-starter-name'>Empty</span>"
                f"<span class='meta p-team mb-team empty-starter-meta'>{html.escape(_meta)}</span>"
                "</div>"
            )
            return _info, "", None, None, False, False, None, "", ""

        pid = p.get("pid")
        name = p.get("name", "")
        nfl = p.get("nfl", "")
        pos = p.get("pos")
        if pos not in ["QB", "RB", "WR", "TE", "K", "DEF"]:
            pos = "IDP"

        if pos == "IDP":
            team_stats = lookup_team_map(week_stats or {}, nfl) or {}
            pos_data = team_stats.get(pos, {})
            player_stats = pos_data.get(normalize_name(name), {})
            actual = player_stats.get('pts_idp', 0.0)
        else:
            actual = p.get("pts")

        proj_val = _pid_proj(pid, pos)
        is_bye = False

        # Resolve this player's NFL game once, up front, so the bye verdicts
        # below and the live-projection blend / game / stats lines further
        # down all share it. The schedule is the bye authority: when the
        # player's team has a game this week he is not on a bye, whatever
        # the metadata says.
        game = resolve_team_game(nfl, _slide_game_lookup, team_schedule_lookup)

        player_index = players.get(pid) or teams.get(pid)
        if player_index:
            # Metadata fallback only: the player index's byeWeek still
            # carries prior-season values in production (ARI reads week 8,
            # its 2025 bye; the real 2026 bye is week 14), and a zero
            # projection is what a mid-game injury leaves behind once the
            # feed flips the player to Out. Together they stamped BYE on
            # Jeremiyah Love's Week 8 row (2026-11-02) even though ARI
            # played DAL and he banked 2.3 pts before leaving hurt. Only
            # trust the metadata when no game resolved for his team and
            # he has no banked points this week.
            _banked = p.get("pts")
            _has_banked = (
                isinstance(_banked, (int, float))
                and not isinstance(_banked, bool)
                and _banked > 0
            )
            if (
                game is None
                and not _has_banked
                and proj_val == 0.0
                and player_index.get("byeWeek") == w
            ):
                is_bye = True

        status = _status_by_pid.get(pid)
        if status is None:
            for alt in team_abbr_keys(str(pid or "")):
                if alt in _status_by_pid:
                    status = _status_by_pid[alt]
                    break
        if status is None:
            # Historical status maps are commonly absent.  The selected week,
            # not today's player status, decides whether normalized matchup
            # points are final and whether its cached weekly box score is shown.
            status = STATUS_FINAL if completed_week else STATUS_NOT_STARTED

        if status == "BYE":
            is_bye = True

        # Schedule-based bye detection: this week's schedule loaded and the
        # player's team is not in it (and no live game resolved either), so
        # the team is on a bye. The metadata checks above miss skill players:
        # build_status_by_pid marks a gameless team FINAL, and the player
        # index does not always carry byeWeek, so a bye starter in a preview
        # rendered a big final-style 0.0 instead of BYE. Keyed off the
        # schedule (the same data the game lines below use), never the
        # projection value; an empty schedule lookup means the data is
        # unavailable and leaves the metadata verdicts above untouched.
        if (
            not is_bye
            and nfl
            and game is None
            and team_schedule_lookup
            and lookup_team_map(team_schedule_lookup, str(nfl).upper()) is None
        ):
            is_bye = True

        # decide what to show
        is_not_started = False
        if is_bye:
            display_actual = 0.0
            display_proj = None
        elif status == STATUS_NOT_STARTED:
            is_not_started = True
            display_actual = 0.0
            display_proj = proj_val
        elif status == STATUS_IN_PROGRESS:
            # Live projected finish: banked points + the slice of the pregame
            # projection still to come. Falls back to the pregame projection
            # when the game clock can't be read.
            display_actual = actual
            display_proj = (
                live_projected_final(float(actual), proj_val, game, pos=pos)
                if actual is not None else None
            )
        elif status == STATUS_FINAL:
            display_actual = actual
            display_proj = None
        else:
            display_actual = 0.0 if actual is None else actual
            display_proj = proj_val

        # game / stats
        game_line = ""
        stats = None
        if nfl:
            team_code = str(nfl).upper()
            lookup_name = name
            if game:
                game_line = format_team_game_line(team_code, game, pos, side)

            stats = format_player_stats(
                week_stats,
                team_code,
                pos,
                lookup_name,
            )

        # Only surface a box-score line once the player's game has actually
        # started. week_stats can still carry last year's Wk 1 line (Footballguys
        # keeps it until the new season plays), and WAS/WSH alias misses used to
        # mark Commanders as FINAL so the old "hide if not_started" gate never
        # fired. Keep the schedule game_line; drop the stat line until kickoff.
        #
        # Prefer the schedule row when we have one. Fall back to pid status only
        # when schedule lookup missed. Even after kickoff, hide Footballguys
        # leftovers unless Tank01 confirms live/final or the line was
        # live-overlaid (_src=tank / _src=sleeper_live).
        raw_stat_entry = None
        if stats and nfl:
            raw_stat_entry = player_week_stat_entry(
                week_stats, str(nfl).upper(), pos, lookup_name if nfl else name,
            )
        if is_bye:
            stats = None
        elif game is not None:
            # The pid status is Sleeper's verdict on THIS player and it wins
            # over a lagging schedule row: when it says the game is live or
            # final, a schedule game that still reads "not started" (the
            # 9:30am PIT game, 2026-10-25) must not suppress the box score --
            # the trust gate below still vets the line itself, and the
            # Sleeper gap fill underneath can rebuild it from the pid.
            _game_started = game_has_started(game) or status in (
                STATUS_FINAL, STATUS_IN_PROGRESS,
            )
            if not _game_started:
                stats = None
            elif not past_week and not box_score_line_is_trusted(game, raw_stat_entry):
                # Tank01's cached schedule can lag "Final" for a game that has
                # clearly already been played (game_has_started already treats
                # calendar-past as started). Rather than blanket-hiding a
                # completed game's real stats until the code catches up, trust
                # the line anyway when its implied fantasy points line up with
                # Sleeper's authoritative live/final total -- a genuine match
                # means this is this week's box score, not a stale leftover.
                rescued = False
                if (
                    pos in ("QB", "RB", "WR", "TE")
                    and isinstance(raw_stat_entry, dict)
                    and scoring_settings and "rec" in scoring_settings
                ):
                    live_pts = p.get("pts")
                    if isinstance(live_pts, (int, float)) and not isinstance(live_pts, bool):
                        try:
                            from utils.fantasy_scoring import week_stats_line_points
                            implied = week_stats_line_points(raw_stat_entry, scoring_settings, pos)
                        except Exception:
                            implied = None
                        if implied is not None:
                            tol = max(4.0, 0.4 * max(abs(implied), abs(float(live_pts))))
                            rescued = abs(implied - float(live_pts)) <= tol
                if not rescued:
                    stats = None
                    # The Footballguys entry was stale and hidden; clear it so
                    # the "Stats unavailable" gate below sees no usable data.
                    raw_stat_entry = None
        elif is_not_started:
            stats = None

        # Stale box-score guard. The points (p['pts']) are Sleeper's authoritative
        # live total; the box-score line is a separate Footballguys/Tank feed.
        # Footballguys republishes a prior week/season until its logs flip, so an
        # in-progress game can surface last week's full stat line beside this
        # week's real, low points. Live-overlaid lines (_src=tank from a Tank01
        # box score, _src=sleeper_live from the fresh Sleeper fetch) are built
        # from the current game and trusted as-is; any other line whose implied
        # score is far from the points shown is stale -- hide it so stats match
        # scoring.
        if (
            stats
            and pos in ("QB", "RB", "WR", "TE")
            and isinstance(raw_stat_entry, dict)
            and raw_stat_entry.get("_src") not in ("tank", "sleeper_live")
            and status == STATUS_IN_PROGRESS
            and scoring_settings and "rec" in scoring_settings
        ):
            live_pts = p.get("pts")
            if isinstance(live_pts, (int, float)) and not isinstance(live_pts, bool):
                try:
                    from utils.fantasy_scoring import week_stats_line_points
                    implied = week_stats_line_points(raw_stat_entry, scoring_settings, pos)
                except Exception:
                    implied = None
                if implied is not None:
                    tol = max(4.0, 0.4 * max(abs(implied), abs(float(live_pts))))
                    if abs(implied - float(live_pts)) > tol:
                        stats = None
                        # Stale line hidden; clear the entry so the
                        # "Stats unavailable" gate sees no usable data.
                        raw_stat_entry = None

        # Gap fill: a skill starter whose game has started but who has no line
        # (Footballguys missed them, or a stale leftover was just dropped) still
        # gets a box score from the Sleeper per-player feed, keyed by their pid.
        if stats is None and not is_bye and pid and nfl and pos in ("QB", "RB", "WR", "TE", "K", "DEF"):
            _played = game_has_started(game) or status in (
                STATUS_FINAL, STATUS_IN_PROGRESS,
            )
            if _played:
                stats = _sleeper_skill_stat_line(
                    season, w, pid, pos, name, str(nfl).upper(),
                )

        # Sub-line under the name: "NO • WR" (team + the player's *real*
        # position). On mobile CSS stacks it beneath the name; on desktop it
        # sits inline after the name. The centre rail chip names the lineup
        # *slot* (FLEX/SF), so the real position stays visible here.
        _pos_label_inline = "D/ST" if pos in ("DEF", "DST") else (pos or "")
        _team_txt = str(nfl or "").strip()
        if _team_txt and _pos_label_inline:
            meta_content = f"{_pos_label_inline} \u2022 {_team_txt}"
        else:
            meta_content = _pos_label_inline or _team_txt
        meta_content = html.escape(meta_content)

        # Add clickable attributes
        _safe_name = html.escape(name or "")
        _safe_pid = html.escape(str(pid or ""))
        # Display as first initial + last name (e.g. "B. Purdy")
        _name_parts = str(name or "").strip().split()
        if len(_name_parts) >= 2:
            _display_raw = f"{_name_parts[0][0]}. {' '.join(_name_parts[1:])}"
        else:
            _display_raw = str(name or "")
        # Hyphenated names must not split at the hyphen in the narrow
        # compact-board cell (Kaedon 2026-11-15: "J. Smith-" / "Njigba"):
        # the display copy uses a non-breaking hyphen so the surname drops
        # whole to the next line instead. data-player-name keeps the real
        # hyphen (_safe_name), so modal lookups are untouched.
        _display_name = html.escape(_display_raw.replace("-", "\u2011"))
        clickable_attrs = (
            f" class='pname player-clickable' style='cursor:pointer;'"
            f" data-player-id='{_safe_pid}' data-player-name='{_safe_name}'"
            if pid else " class='pname'"
        )

        team_span = f"<span class='meta p-team mb-team'>{meta_content}</span>" if meta_content else ""

        # Compact board cell: name (first initial + last) on top, POS • TEAM
        # sub-line, then the game/matchup line on its own smaller line, then
        # the box score. The position badge is NOT inline here -- it moves to
        # the shared centre rail (assembled in the row loop) so both players
        # in a slot read against one coloured chip. Left/right mirroring is
        # handled in CSS off the parent .mb-cell-r, so the markup is identical
        # either side.
        # A bye player's game slot reads BYE: there is no kickoff line to
        # show, and the .mb-info--bye class greys the whole block.
        if is_bye:
            game_line = "BYE"

        bye_cls = " mb-info--bye" if is_bye else ""
        # Final scorelines ("Final W 31-23 @ ATL") never wrap: the CSS pins
        # .mb-game--final to one line in every row, not just stat rows.
        _final_cls = " mb-game--final" if (status == STATUS_FINAL and not is_bye) else ""
        info_html = (
            f"<div class='mb-info{bye_cls}'>"
            f"<span{clickable_attrs}>{_display_name}</span>"
            f"{team_span}"
            f"<span class='meta p-game-line mb-game mb-matchup{_final_cls}'>{game_line}</span>"
            "</div>"
        )

        # Stat line content for the under-drive-bar row. Raw stats string,
        # or the "Stats unavailable" marker for final games with no line.
        # Only show the marker when the game data confirms the game has
        # started/finished: the status bundle and schedule can disagree
        # (stale gameStatusCode), and a scheduled-looking game line paired
        # with "Stats unavailable" is confusing.
        _stat_content = stats if stats else None
        _game_confirms_played = game is not None and game_has_started(game)
        _stat_unavailable = (
            status == STATUS_FINAL and not stats
            and raw_stat_entry is None and not is_bye
            and _game_confirms_played
        )
        return (
            info_html,
            pos,
            (float(display_actual) if display_actual is not None else None),
            display_proj,
            is_bye,
            is_not_started,
            (_stat_content, _stat_unavailable),
            str(nfl or "").upper(),
            str(pid or ""),
        )

    rows_html: List[str] = []

    def _score_box(actual_val, proj_val, is_bye: bool, more: bool, not_started: bool, side_cls: str = "") -> str:
        """Compact score cell: big actual on top, small live projection under it.
        The projection-only (not-started) state keeps ``m-proj-only`` so the
        existing tests and styling still find it. Final games show a larger
        centered score with no projection."""
        if is_bye:
            return f"<div class='mb-score{side_cls}'><span class='mb-a mb-bye'>BYE</span></div>"
        if not_started:
            pv = proj_val if isinstance(proj_val, (int, float)) else 0.0
            return (
                f"<div class='mb-score{side_cls}'>"
                f"<span class='mb-a mb-preproj m-proj-only'>{pv:.1f}</span>"
                "<span class='mb-preproj-label'>proj</span>"
                "</div>"
            )
        if actual_val is None:
            return (
                f"<div class='mb-score{side_cls}'>"
                "<span class='mb-a mb-na' title='Weekly fantasy points unavailable'>&mdash;</span>"
                "</div>"
            )
        # Final game: no live projection left, show the final score larger
        # and centered with no projection underneath.
        if not isinstance(proj_val, (int, float)):
            f_cls = "mb-a mb-final" + (" mb-win" if more else "")
            return f"<div class='mb-score{side_cls}'><span class='{f_cls}'>{actual_val:.1f}</span></div>"
        # Live: the points on the board are real now, not a projection,
        # so the number grows a bit (Kaedon, 2026-12-19) -- bigger than
        # the projection-only size, short of the final size.
        a_cls = "mb-a mb-live-pts" + (" mb-win" if more else "")
        proj_line = (
            f"<span class='mb-pj'>{proj_val:.1f}</span>"
            if isinstance(proj_val, (int, float)) else ""
        )
        return f"<div class='mb-score{side_cls}'><span class='{a_cls}'>{actual_val:.1f}</span>{proj_line}</div>"

    # Canonical slot order: some providers (ESPN) report slots in slot-id
    # order, e.g. QB, RB, RB, WR, WR, TE, DEF, K, IR, FLEX, which mislabels
    # the centre chips. Stable-sort to display order; bench/reserve slots
    # are dropped.
    _slot_order = _canonical_slot_order(roster_positions)
    # Realign starter lists to the slot order by position eligibility.
    # Providers that omit empty slots (ESPN) send shorter lists; pairing by
    # index would shift every row below the gap. Local lists only: the
    # m["left"]/m["right"] dicts keep their originals for win probability
    # and team totals, which don't care about row order.
    _left_starters = _realign_starters_to_slots(m["left"].get("starters", []), _slot_order)
    _right_starters = _realign_starters_to_slots(m["right"].get("starters", []), _slot_order)
    _starter_pairs = () if compact else zip_longest(
            _left_starters,
            _right_starters,
            fillvalue=None,
    )

    for _row_idx, (L, R) in enumerate(_starter_pairs):
        _slot = _slot_order[_row_idx] if _row_idx < len(_slot_order) else ""
        (left_info, left_pos, left_actual, left_proj, left_is_bye,
         left_not_started, _left_stats, left_nfl, left_pid) = player_bits(L, "left", True, slot=_slot)
        (right_info, right_pos, right_actual, right_proj, right_is_bye,
         right_not_started, _right_stats, right_nfl, right_pid) = player_bits(R, "right", False, slot=_slot)

        la = 0.0 if left_is_bye else left_actual
        ra = 0.0 if right_is_bye else right_actual

        left_more = la is not None and ra is not None and la > ra
        right_more = la is not None and ra is not None and ra > la

        left_sb = _score_box(left_actual, left_proj, left_is_bye, left_more, left_not_started, " mb-score-l")
        right_sb = _score_box(right_actual, right_proj, right_is_bye, right_more, right_not_started)

        # Shared centre rail: one coloured chip per *lineup slot*. A FLEX row
        # reads FLEX and a superflex row reads SF even though the two players
        # in it are different positions; ordinary slots read QB/RB/WR/TE/K/
        # D/ST. Reuses the site-wide .pos-badge colours (+ FLEX teal, SF blue).
        _chip_class, _chip_label = _slot_chip(_slot, left_pos, right_pos)
        pos_chip = (
            f"<span class='pos-badge {html.escape(_chip_class)}'>{html.escape(_chip_label)}</span>"
            if _chip_class else ""
        )

        # Live drive-bar mounts -- one per player, tagged with the NFL team.
        # The client fills a bar under whichever player's team currently has
        # the ball (from the shared live game feed); inert until then and only
        # for started games. Each mount is its own grid row spanning the
        # player's cell plus their points column (never past the centre).
        # Empty slots keep the (inert) mount div for grid alignment but get
        # no data-team, so the client never paints a drive bar for them.
        left_fld = (
            f"<div class='mb-fld mb-fld-span-l' data-team='{html.escape(left_nfl)}'></div>"
            if L else "<div class='mb-fld mb-fld-span-l'></div>"
        )
        right_fld = (
            f"<div class='mb-fld mb-fld-span-r' data-team='{html.escape(right_nfl)}'></div>"
            if R else "<div class='mb-fld mb-fld-span-r'></div>"
        )

        # Stat line sits UNDER the drive bar (Kaedon's call), never truncated.
        # Stats come back from player_bits as element 6; keep the
        # "Stats unavailable" fallback that player_bits already builds.
        def _stat_row(stats_tuple, span_cls, side_cls="", team="", side="left"):
            if not stats_tuple:
                return ""
            stats_val, unavailable = stats_tuple
            if unavailable:
                inner = (
                    "<span class='meta m-cell-stats mb-stat "
                    "m-cell-stats--unavailable'>Stats unavailable</span>"
                )
            elif stats_val:
                inner = (
                    "<span class='meta m-cell-stats mb-stat'>"
                    f"{html.escape(str(stats_val))}</span>"
                )
            else:
                return ""
            # A real stat line doubles as the game-sheet entry point: the
            # client resolves data-gs-team to the player's game (live OR
            # final) exactly like the drive bar's .mb-fld-link does, so a
            # tap on the stats opens the sheet with the box score. The
            # "Stats unavailable" marker and team-less rows stay inert.
            gs_attrs = ""
            gs_btn = ""
            if stats_val and not unavailable and team:
                gs_attrs = (
                    f" data-gs-team='{html.escape(str(team))}'"
                    " role='button' tabindex='0'"
                )
                # Mobile tap-target shrink: on phones the full-width row
                # is inert scroll surface and only this explicit button
                # opens the game sheet (the client handler gates stat-row
                # clicks to it at <=640px). Hidden on desktop, where the
                # whole row stays tappable. It carries no data-gs-team of
                # its own: the handler resolves the team from the row.
                # Minimal chevron (Kaedon, 2026-12-06): the button is
                # bare -- no box, border or background in the CSS, just
                # the glyph. Both sides' glyphs point inward toward the
                # centre rail: the left player's is &#8250; (right), the
                # right player's is &#8249; (left; his row is mirrored,
                # so the button sits at the centre-rail edge of his
                # stat line).
                gs_btn = (
                    "<button type='button' class='mb-gs-btn' "
                    "aria-label='Open game sheet'>"
                    "<span aria-hidden='true'>"
                    f"{'&#8249;' if side == 'right' else '&#8250;'}"
                    "</span></button>"
                )
            return (
                f"<div class='mb-stat-row {span_cls} {side_cls}'{gs_attrs}>"
                f"{inner}{gs_btn}</div>"
            )

        # Solo stat line (Kaedon, 2026-12-19): when only one side has
        # stats, that row extends across the centre column too, into the
        # vacant space beside the game-sheet chevron, instead of wrapping
        # to three lines inside its half. Both sides having stats keeps
        # the normal half spans.
        def _has_stats(stats_tuple):
            return bool(stats_tuple and (stats_tuple[0] or stats_tuple[1]))

        _left_span = "mb-fld-span-l"
        _right_span = "mb-fld-span-r"
        if _has_stats(_right_stats) and not _has_stats(_left_stats):
            _right_span += " mb-stat-span-r-solo"
        elif _has_stats(_left_stats) and not _has_stats(_right_stats):
            _left_span += " mb-stat-span-l-solo"
        left_stat_row = _stat_row(_left_stats, _left_span, team=left_nfl)
        right_stat_row = _stat_row(
            _right_stats, _right_span, "mb-cell-r", team=right_nfl,
            side="right",
        )

        rows_html.append(
            "<div class=\"mb-row\">"
            f"<div class=\"mb-cell mb-cell-l\">{left_info}</div>"
            f"{left_sb}"
            f"<div class=\"mb-pos\">{pos_chip}</div>"
            f"{right_sb}"
            f"<div class=\"mb-cell mb-cell-r\">{right_info}</div>"
            f"{left_fld}"
            f"{right_fld}"
            f"{left_stat_row}"
            f"{right_stat_row}"
            "</div>"
        )

    # Win probability: only for live/projection weeks (skip completed weeks)
    win_bar_html = ""
    line_html = ""
    # A final matchup's Win % Graph toggle: it rides the team-names
    # row's centre slot (where the game line sits on live slides),
    # never its own row (Kaedon, 2026-12-31, approved mock v3).
    wpg_toggle_html = ""
    drama_html = ""
    # Per-side win percentages for the compact mobile header, where the
    # percentage rides on the projection line instead of beside the bar
    # (filled in below when a win probability exists; the span stays
    # display:none outside the Weekly Hub's mobile layout).
    _wp_by_side: dict = {}
    if proj:
        # Win probability from the Lineup Lab simulation (the same run
        # prices the spread / moneyline / total line under the team
        # names). Any sim failure falls back to the analytic model for
        # the win bar and renders no line.
        _line = simulate_matchup_line(
            m["left"], m["right"], _status_by_pid, week_proj_map,
            season=season, week=w, league_id=league_id,
            frac_lookup=_frac_lookup, margin_lookup=_margin_lookup,
            injury_by_pid=_injury_by_pid,
        )
        if _line is not None:
            l_prob = _line["win_prob"]
            if not compact:
                line_html = render_matchup_line_html(
                    _line, m["left"], m["right"])
        else:
            l_prob = compute_win_prob(
                m["left"], m["right"], _status_by_pid, week_proj_map,
                frac_lookup=_frac_lookup, margin_lookup=_margin_lookup,
                injury_by_pid=_injury_by_pid,
            )
        if l_prob is not None:
            if win_prob_out is not None:
                # Share the exact number the win bar renders so callers
                # (the dashboard hero) never recompute a second,
                # slightly different win probability for the same game.
                win_prob_out["left_win_prob"] = float(l_prob)
            lp = round(l_prob * 100)
            rp = 100 - lp
            l_leading = l_prob >= 0.5
            win_green = "#22c55e"
            lose_fade = "rgba(148,163,184,0.35)"
            l_col = win_green if l_leading else "var(--text-muted)"
            r_col = win_green if not l_leading else "var(--text-muted)"
            l_bar = win_green if l_leading else lose_fade
            r_bar = win_green if not l_leading else lose_fade
            track_bg = f"linear-gradient(to right,{l_bar} {lp}%,{r_bar} {lp}%)"
            _wp_lname = str(m['left'].get('name') or 'left team').replace('"', '')
            _wp_rname = str(m['right'].get('name') or 'right team').replace('"', '')
            # Hide the Win % graph until it is available: the graph is
            # rebuilt from captured ScoreZone plays, so before any starter
            # in this matchup has started there is no line to show and
            # the bar stays plain (no hint, no chevron, no component).
            def _wpg_started(_p):
                _pid = (_p or {}).get("pid")
                if _pid is None:
                    return False
                _st = _status_by_pid.get(_pid)
                if _st is None:
                    _st = _status_by_pid.get(str(_pid))
                return _st in (STATUS_IN_PROGRESS, STATUS_FINAL)
            _wpg_available = any(
                _wpg_started(_p)
                for _side in ("left", "right")
                for _p in ((m.get(_side) or {}).get("starters") or [])
                if _p
            )
            _wpg_on = bool(league_id and platform and not compact and _wpg_available)
            _wpg_hint = _WPG_HINT_HTML if _wpg_on else ""
            win_bar_html = f"""<div class="m-win-bar" role="img" aria-label="Win probability: {_wp_lname} {lp} percent, {_wp_rname} {rp} percent">
  <span class="m-wp-pct" style="color:{l_col};">{lp}%</span>
  <div class="m-wp-track" style="background:{track_bg};"></div>
  <span class="m-wp-pct" style="color:{r_col};text-align:right;">{rp}%</span>{_wpg_hint}
</div>"""
            if _wpg_on:
                win_bar_html = _win_graph_component_html(
                    platform=platform, league_id=league_id, season=season,
                    week=w, left=m["left"], right=m["right"],
                    bar_html=win_bar_html,
                )
            _wp_by_side = {"left": (lp, l_col), "right": (rp, r_col)}
            # A matchup whose every starter is already final (the live
            # week just ended, before the week rolls) is a FINAL game:
            # it gets no win bar either (Kaedon, 2026-12-31) -- the
            # head keeps only the graph toggle, exactly like a
            # completed week's slide, and no percentage rides the
            # projection line. The bar above is replaced whole.
            def _wpg_final(_p):
                _pid = (_p or {}).get("pid")
                if _pid is None:
                    return False
                _st = _status_by_pid.get(_pid)
                if _st is None:
                    _st = _status_by_pid.get(str(_pid))
                return _st == STATUS_FINAL
            _all_final = all(
                _wpg_final(_p)
                for _side in ("left", "right")
                for _p in ((m.get(_side) or {}).get("starters") or [])
                if _p
            ) and any(
                _p
                for _side in ("left", "right")
                for _p in ((m.get(_side) or {}).get("starters") or [])
            )
            if _all_final and league_id and platform and not compact:
                wpg_toggle_html = (
                    f'<div class="m-wpg-toggle" data-wpg-toggle hidden>'
                    f"{_WPG_HINT_HTML}</div>")
                win_bar_html = _win_graph_component_html(
                    platform=platform, league_id=league_id, season=season,
                    week=w, left=m["left"], right=m["right"],
                    bar_html="", final=True,
                )
                line_html = ""
                _wp_by_side = {}
            # Sunday drama: while games are actually live, record this
            # poll's win probability as a snapshot for the Win % graph
            # series. No banner is rendered from it. Lazy import +
            # swallowed errors: drama must never break the slide.
            if (
                league_id and not compact and allow_live
                and _matchup_games_in_progress(m, _status_by_pid)
            ):
                try:
                    from dashboard_services import sunday_drama as _drama
                    _l_live = team_live_totals(
                        m["left"], _status_by_pid, week_proj_map,
                        proj_lookup=_pid_proj, frac_lookup=_frac_lookup,
                        injury_by_pid=_injury_by_pid,
                    )[1]
                    _r_live = team_live_totals(
                        m["right"], _status_by_pid, week_proj_map,
                        proj_lookup=_pid_proj, frac_lookup=_frac_lookup,
                        injury_by_pid=_injury_by_pid,
                    )[1]
                    # First-observation injury marks for the Win %
                    # graph: a starter this poll sees ruled out in a
                    # live game is timestamped NOW (the poll that
                    # first observed the designation), so the graph
                    # rebuild can place the moment honestly instead of
                    # inventing a time. First observation only; the
                    # store dedupes per (matchup, player).
                    _marks = []
                    for _side_name in ("left", "right"):
                        for _p in ((m.get(_side_name) or {}).get("starters") or []):
                            if not _p:
                                continue
                            _mpid = _p.get("pid")
                            _mstatus = _status_by_pid.get(_mpid)
                            if _mstatus is None and _mpid is not None:
                                _mstatus = _status_by_pid.get(str(_mpid))
                            if (
                                _mstatus == STATUS_IN_PROGRESS
                                and is_ruled_out(_injury_by_pid, _mpid)
                            ):
                                _marks.append({
                                    "pid": str(_mpid), "side": _side_name,
                                    "name": str(_p.get("name") or ""),
                                })
                    if _marks:
                        _drama.record_injury_marks(
                            league_id=str(league_id), season=str(season),
                            week=int(w),
                            matchup_key=_drama.matchup_key_for(m),
                            marks=_marks,
                        )
                    _drama_res = _drama.record_snapshot(
                        league_id=str(league_id), season=str(season), week=int(w),
                        matchup_key=_drama.matchup_key_for(m),
                        left_roster_id=str(m["left"].get("roster_id") or ""),
                        right_roster_id=str(m["right"].get("roster_id") or ""),
                        left_name=str(m["left"].get("name") or "Left team"),
                        right_name=str(m["right"].get("name") or "Right team"),
                        left_win_prob=float(l_prob),
                        left_pts=float(_l_live), right_pts=float(_r_live),
                    )
                    # No lead-change banner on the slide (Kaedon,
                    # 2026-12-19: "I'm not a fan of that"). Snapshots are
                    # still recorded above: they feed the Win % graph
                    # series, only the in-page flip banner is retired.
                except Exception:
                    logging.getLogger(__name__).debug(
                        "sunday drama flip check failed", exc_info=True,
                    )

    # Completed week: the win % graph replaces the old Turning Points
    # list (the graph's key-play markers are the turning points now). The
    # head gets the graph component in its final form. A FINAL matchup
    # renders NO win bar at all (Kaedon, 2026-12-31): the result is in
    # the scores, so the collapsed head keeps only the affordance to
    # open the graph -- the "Win % Graph" label + chevron toggle, which
    # rides the team-names row's centre slot (approved mock v3: tight,
    # centred between the two names, no separate row, no extra
    # padding) -- and the client reveals the component and the toggle
    # only when a graph actually exists for this matchup. The odds
    # live inside the opened graph, whose series ends at exactly
    # 100% / 0%.
    if (not proj) and league_id and platform and not compact:
        wpg_toggle_html = (
            f'<div class="m-wpg-toggle" data-wpg-toggle hidden>'
            f"{_WPG_HINT_HTML}</div>")
        win_bar_html = _win_graph_component_html(
            platform=platform, league_id=league_id, season=season, week=w,
            left=m["left"], right=m["right"], bar_html="", final=True,
        )

    # (scores are rendered by _espn_score_block in the return HTML below)

    # Matchup-win moment: on a completed (non-projection) week, the winning side's
    # score pops with a green glow and its team column lifts when the slide first
    # scrolls into view. Skipped for live/projection weeks and for ties.
    # Round-complete settlement gate: a non-final leg of a multi-week
    # playoff round is only a cumulative lead, never a win, so the
    # matchup-win moment / final-whistle confetti must not fire for it.
    _mid_leg = matchup_mid_round_leg(m, w, explicit=mid_round_leg)
    if not _mid_leg and round_span_end is not None:
        try:
            _mid_leg = int(round_span_end) > int(w)
        except (TypeError, ValueError):
            _mid_leg = False
    if not _mid_leg:
        _mid_leg = _ambient_mid_round_leg(
            m, w, league_id=league_id, platform=platform, season=season)
    win_attr = ""
    if not proj and not _mid_leg:
        _lp, _rp = m['left'].get('pts_total'), m['right'].get('pts_total')
        if isinstance(_lp, (int, float)) and isinstance(_rp, (int, float)) and _lp != _rp:
            _won = "left" if _lp > _rp else "right"
            win_attr = f' data-br-moment="matchupwin" data-mo-win="{_won}"'
            # Live final whistle: the viewer's own team winning the current week
            # gets a full-slide takeover with confetti, not just the score pop.
            if viewer_roster_id and w == proj_week:
                _won_rid = str(m[_won].get("roster_id"))
                if _won_rid == str(viewer_roster_id):
                    win_attr = (
                        f' data-br-moment="whistle" data-mo-win="{_won}"'
                        ' data-br-confetti="green" data-br-confetti-delay="250"'
                    )

    h2h = m.get("h2h") or {}
    h2h_l = h2h.get("left_wins", 0)
    h2h_r = h2h.get("right_wins", 0)
    h2h_html = ""
    if h2h_l + h2h_r > 0:
        h2h_html = (
            f"<div class='m-h2h'>H2H this season: "
            f"<b>{h2h_l}</b>–<b>{h2h_r}</b></div>"
        )

    # All-time rivalry line (client fills it from /api/rivalry so the heavy
    # multi-season scan stays lazy and off the initial render). Needs both
    # managers' user ids; skipped in compact slides and when either is missing.
    _riv_a = (m.get("left") or {}).get("owner_id")
    _riv_b = (m.get("right") or {}).get("owner_id")
    _riv_ln = str((m.get("left") or {}).get("name") or "")
    _riv_rn = str((m.get("right") or {}).get("name") or "")
    _riv_lu = str((m.get("left") or {}).get("username") or "")
    _riv_ru = str((m.get("right") or {}).get("username") or "")
    if (not compact) and _riv_a and _riv_b:
        h2h_html += (
            f"<div class='m-rivalry' data-riv-a=\"{html.escape(str(_riv_a), quote=True)}\" "
            f"data-riv-b=\"{html.escape(str(_riv_b), quote=True)}\" "
            f"data-riv-lname=\"{html.escape(_riv_ln, quote=True)}\" "
            f"data-riv-rname=\"{html.escape(_riv_rn, quote=True)}\" "
            f"data-riv-luser=\"{html.escape(_riv_lu, quote=True)}\" "
            f"data-riv-ruser=\"{html.escape(_riv_ru, quote=True)}\" hidden></div>"
        )

    slide_cls = "m-slide m-slide--compact" if compact else "m-slide"
    body_html = ""
    if not compact:
        body_html = f"""
      <div class="m-body">
        <div class="m-combo">
          {''.join(rows_html)}
        </div>
      </div>"""

    gotw_badge_html = ""
    if is_gotw:
        _gotw_why = str((gotw_selection or {}).get("why") or "").strip()
        _gotw_reasons = [str(r).strip() for r in ((gotw_selection or {}).get("reasons") or []) if str(r).strip()]
        _info_html = ""
        if _gotw_why:
            _reasons_li = "".join(f"<li>{html.escape(r)}</li>" for r in _gotw_reasons[:2])
            _info_html = (
                "<button type='button' class='m-gotw-info' aria-label='Why this is the game of the week' "
                "aria-expanded='false' title='Why this is the game of the week'>i</button>"
                "<div class='m-gotw-pop' role='tooltip' hidden>"
                f"<div class='m-gotw-pop-why'>{html.escape(_gotw_why)}</div>"
                + (f"<ul class='m-gotw-pop-reasons'>{_reasons_li}</ul>" if _reasons_li else "")
                + "</div>"
            )
        _mobile_line = f"<div class='m-gotw-why-mobile'>{html.escape(_gotw_why)}</div>" if _gotw_why else ""
        gotw_badge_html = (
            "<div class='m-head-badges'><span class='m-gotw-badge'>"
            "<i class='fa-solid fa-fire' aria-hidden='true'></i>GOTW</span>"
            f"{_info_html}</div>{_mobile_line}"
        )

    # Division game badge: shown when both teams are in the same division.
    div_badge_html = ""
    try:
        from utils.standings_divisions import is_division_game as _is_div_game
        _div_l = (m.get("left") or {}).get("roster_id")
        _div_r = (m.get("right") or {}).get("roster_id")
        if _is_div_game(_div_l, _div_r, div_by_rid):
            div_badge_html = "<span class='div-badge'>Divisional</span>"
    except Exception:
        div_badge_html = ""

    # Playoff banner (Kaedon, 2026-12-19, Sleeper as the example): a
    # bracket game gets a prominent full-width banner across the top of
    # the slide head, not another small badge, and it is not a
    # divisional game anymore, so the Divisional badge drops. The
    # bracket provenance is the same one League Scores tags read;
    # regular-season matchups get no banner, never a guessed one.
    playoff_banner_html = ""
    _bracket_tag = matchup_bracket_tag(m)
    if _bracket_tag:
        div_badge_html = ""
        _is_losers = m.get("bracket") == "losers"
        # The banner text is built from the SAME shared round name the
        # League Scores tag formats (matchup_round_name), so the two
        # surfaces can never disagree on what a game is called; only
        # the banner's own prefix/separator formatting differs.
        _round_name = matchup_round_name(m) or ""
        if _round_name.endswith(" Place"):
            _banner_text = f"{_round_name} Game"
        else:
            _banner_prefix = "Toilet Bowl" if _is_losers else "Playoffs"
            _banner_text = f"{_banner_prefix} · {_round_name}"
        _banner_icon = "" if _is_losers else (
            "<i class='fa-solid fa-trophy' aria-hidden='true'></i>"
        )
        playoff_banner_html = (
            f"<div class='m-playoff-banner "
            f"{'is-losers' if _is_losers else 'is-winners'}'>"
            f"{_banner_icon}<span>{html.escape(_banner_text)}</span></div>"
        )

    # Matchup Moments: the client (brInitMatchupMoments) filters the shared live
    # play feed to this slide's starters and paints a big-play strip. Starter
    # pids are emitted so an arbitrary (Prev/Next) matchup can be filtered, and
    # the mount stays hidden until the client has something live to show.
    def _starter_pids(team_block) -> str:
        pids = [str(s.get("pid")) for s in (team_block.get("starters") or [])
                if s and s.get("pid")]
        return html.escape(",".join(pids))

    moments_attrs = ""
    moments_mount = ""
    if not compact:
        # Roster ids are league data (not viewer data): they let a cached
        # generic slide be personalized client-side (viewer-first reorder,
        # win-moment upgrade) from window._viewerRid. data-mo-proj marks
        # the projected/current week, the only week the viewer win moment
        # may upgrade on.
        moments_attrs = (
            f" data-mb-left-pids='{_starter_pids(m['left'])}'"
            f" data-mb-right-pids='{_starter_pids(m['right'])}'"
            f" data-mb-left-rid='{html.escape(str((m.get('left') or {}).get('roster_id') or ''), quote=True)}'"
            f" data-mb-right-rid='{html.escape(str((m.get('right') or {}).get('roster_id') or ''), quote=True)}'"
            + (" data-mo-proj='1'" if w == proj_week else "")
        )
        moments_mount = "<div class=\"mb-moments\" hidden></div>"

    # ESPN-style badge row: GOTW on the left, DIVISIONAL on the far right.
    # The centre slot carries the head-to-head lines again for mobile
    # (Kaedon, 2026-12-13 evening: the score-row centre stack is reverted
    # on phones, desktop keeps it). CSS picks the visible copy per width:
    # desktop shows the score row's centre stack and hides this slot;
    # phones hide the stack and show this slot (the Weekly Hub's phone
    # layout hides it too and shows the .m-h2h-under copy instead).
    espn_badges_html = ""
    if gotw_badge_html or div_badge_html or h2h_html:
        espn_badges_html = (
            f"<div class='m-espn-badges'>"
            f"<div class='m-espn-badges-l'>{gotw_badge_html}</div>"
            f"<div class='m-espn-badges-c'>{h2h_html}</div>"
            f"<div class='m-espn-badges-r'>{div_badge_html}</div>"
            f"</div>"
        )

    # Slide-position dots: one container per slide, directly under the
    # preview head. The carousel template used to carry a single container
    # after the track, but a slide is the whole matchup (head + moments +
    # board), so that spot rendered under the entire board where nobody
    # sees it. Per-slide containers sit where the mock has them; the
    # client syncs every container in the card to the same active index.
    # Compact (dashboard) slides render head-only and skip the container.
    dots_html = "" if compact else '<div class="m-dots" aria-hidden="true"></div>'

    # Third home for the H2H lines: the Weekly Hub's phone layout hides
    # both centre slots and shows this copy as one small muted line under
    # the team records instead (it stays display:none at every other
    # width/surface). The rivalry node is duplicated, not moved; the
    # client hydrates every copy from its per-pair label cache, so no
    # extra fetch fires.
    h2h_under_html = ""
    if h2h_html:
        h2h_under_html = f"<div class='m-h2h-under'>{h2h_html}</div>"

    return f"""
    <div class="{slide_cls}"{win_attr}{moments_attrs}>
      <div class="m-head m-head-espn">
        {playoff_banner_html}
        {espn_badges_html}
        <div class="m-espn-score-row">
          {_espn_avatar(m['left'])}
          {_espn_score_block(m['left'], 'left')}
          <div class="m-espn-h2h">{h2h_html}</div>
          {_espn_score_block(m['right'], 'right')}
          {_espn_avatar(m['right'])}
        </div>
        {win_bar_html}
        <div class="m-espn-teams">
          {_espn_team_info(m['left'], 'left')}
          {line_html}{wpg_toggle_html}
          {_espn_team_info(m['right'], 'right')}
          {h2h_under_html}
        </div>
      </div>
      {dots_html}
      {rzm_hub_html}
      {drama_html}
      {moments_mount}
      {body_html}
    </div>
    """


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def matchup_round_name(matchup) -> Optional[str]:
    """The canonical round NAME for one bracket matchup, or None.

    THE shared label every matchup-card surface renders (Kaedon,
    2026-12-22: League Scores and the Weekly Hub carousel must always
    agree -- there is no reason they should differ). Surfaces format
    around this name (League Scores' short tag, the carousel's banner)
    but never derive their own.

    The name is dynamic, driven by the game's round within its bracket
    AND the bracket's confirmed total rounds (``bracket_total_rounds``,
    stamped by ``build_matchup_preview`` only when the provider bracket
    positively identifies its own final -- see
    ``confirmed_bracket_total_rounds``):

    - last round: "Championship" (winners) / "Final" (losers)
    - second-to-last round: "Semifinals"
    - earlier rounds: "Round N"

    Fail-closed: with no confirmed total the name stays "Round N" --
    a semifinal/final claim is never manufactured from a partial
    bracket. A recorded placement reads "3rd Place" instead and is
    never overridden by the round names. The stamp is always an
    OVERALL place: ``build_matchup_preview`` translates a losers
    bracket's from-the-bottom ``p`` before stamping (see
    ``_placement_for``), so a toilet-bowl placement game can never
    borrow a winners-bracket place.
    """
    if not isinstance(matchup, dict):
        return None
    kind = matchup.get("bracket")
    if kind not in ("winners", "losers"):
        return None
    placement = matchup.get("placement")
    if isinstance(placement, int) and not isinstance(placement, bool) and placement > 1:
        return f"{_ordinal(placement)} Place"
    if matchup.get("placement_family"):
        # A consolation-ladder game that decides no recorded place:
        # never borrow the main path's round name for it.
        return None
    rnd = matchup.get("bracket_round")
    if not isinstance(rnd, int) or isinstance(rnd, bool) or rnd < 1:
        return None
    total = matchup.get("bracket_total_rounds")
    if isinstance(total, int) and not isinstance(total, bool) and total >= rnd:
        if rnd == total:
            return "Championship" if kind == "winners" else "Final"
        if rnd == total - 1:
            return "Semifinals"
    return f"Round {rnd}"


def matchup_bracket_tag(matchup) -> Optional[str]:
    """Bracket/context tag for one preview matchup, or None.

    Reads the bracket provenance ``build_matchup_preview`` stamps on
    playoff-week matchups (``bracket`` / ``bracket_round`` /
    ``bracket_total_rounds`` / ``placement`` from the provider's
    winners/losers brackets) and formats the shared round name from
    ``matchup_round_name`` in League Scores' short tag style:
    winners-bracket games read "Playoffs Rd N" for numbered rounds and
    the round name itself ("Semifinals" / "Championship") for the
    named rounds, losers-bracket games "Toilet Bowl Rd N" /
    "Toilet Bowl Semifinals" / "Toilet Bowl Final", and a recorded
    placement reads "3rd Place" instead. Regular-season matchups and
    any matchup without bracket data get no tag -- never a guessed one.
    """
    name = matchup_round_name(matchup)
    if name is None:
        return None
    if name.endswith(" Place"):
        return name
    kind = matchup.get("bracket")
    rnd = matchup.get("bracket_round")
    if name == f"Round {rnd}":
        return f"Playoffs Rd {rnd}" if kind == "winners" else f"Toilet Bowl Rd {rnd}"
    return name if kind == "winners" else f"Toilet Bowl {name}"


def confirmed_bracket_total_rounds(bracket_list) -> Optional[int]:
    """Total rounds of one provider bracket, or None when unconfirmed.

    Fail-closed (Kaedon, 2026-12-21): a total is returned only when
    the bracket positively identifies its own final -- the last
    round's lone match, or a last-round match carrying the provider's
    final placement (``p == 1``) -- the same gate
    ``utils.standings.postseason_card_info`` puts on named rounds.
    A partially materialized bracket (ESPN posts rounds as they are
    played) yields None, so callers keep numbered round labels rather
    than manufacturing a semifinal/final out of a counted total.
    Placement games (``p`` > 1) never count as rounds.
    """
    matches = []
    for b in bracket_list or []:
        if not isinstance(b, dict):
            continue
        p = b.get("p")
        if isinstance(p, int) and not isinstance(p, bool) and p > 1:
            continue
        if b.get("placement_family"):
            continue
        matches.append(b)
    rounds = sorted({r for r in (_bracket_round_of(b) for b in matches)
                     if r is not None})
    if not rounds:
        return None
    last_matches = [b for b in matches if _bracket_round_of(b) == rounds[-1]]
    if len(last_matches) == 1:
        return len(rounds)
    if any(isinstance(b.get("p"), int) and not isinstance(b.get("p"), bool)
           and b.get("p") == 1 for b in last_matches):
        return len(rounds)
    return None


def _bracket_round_of(bracket_match) -> Optional[int]:
    try:
        r = int(bracket_match.get("r"))
    except (TypeError, ValueError):
        return None
    return r if r >= 1 else None


def league_scores_seed_map(rosters, div_by_rid=None, div_records=None):
    """``{str(roster_id): 1-based playoff seed}`` from roster settings.

    Uses the site's own seed order (``assign_playoff_seeds``: division
    winners ahead of wild cards, then wins, division win%, PF, PA) -- the
    same order the standings and Playoff Picture use. Returns {} when the
    roster data cannot support seeds, so callers stamp nothing rather
    than a guessed seed.
    """
    try:
        from utils.standings import assign_playoff_seeds
    except Exception:
        return {}
    teams: List[dict] = []
    rids: List[str] = []
    for r in rosters or []:
        if not isinstance(r, dict):
            continue
        rid = r.get("roster_id")
        if rid is None:
            continue
        s = r.get("settings") or {}

        def _f(key):
            try:
                return float(s.get(key) or 0)
            except (TypeError, ValueError):
                return 0.0

        div = 0
        for key in (rid, str(rid)):
            try:
                div = int((div_by_rid or {}).get(key) or 0)
            except (TypeError, ValueError):
                div = 0
            if div:
                break
        if not div:
            try:
                div = int(s.get("division") or 0)
            except (TypeError, ValueError):
                div = 0
        drec = None
        if div_records:
            for key in (rid, str(rid)):
                drec = div_records.get(key)
                if drec is not None:
                    break
            if drec is None:
                try:
                    drec = div_records.get(int(rid))
                except (TypeError, ValueError):
                    drec = None
        teams.append({
            "wins": _f("wins"),
            "ties": _f("ties"),
            "pf": _f("fpts") + _f("fpts_decimal") / 100.0,
            "pa": _f("fpts_against") + _f("fpts_against_decimal") / 100.0,
            "division": div,
            "div_record": drec,
        })
        rids.append(str(rid))
    if len(teams) < 2:
        return {}
    try:
        seeds = assign_playoff_seeds(teams)
    except Exception:
        return {}
    return {rid: int(seed) for rid, seed in zip(rids, seeds) if seed}


def build_league_scores_list(matchups, viewer_rid, status_by_pid, proj_map, proj_lookup=None, frac_lookup=None, margin_lookup=None, league_id=None, season=None, week=None, gotw_flags=None, div_by_rid=None, seed_by_rid=None, injury_by_pid=None, mid_round_leg=None, round_span_end=None):
    """Build the League Scores payload from already-computed matchup data.

    The Weekly Hub carousel and the League Scores tab show the same numbers
    (live scores, projections, win probability). This reuses the carousel's
    inputs so the tab can render instantly from embedded data instead of
    making a separate /api/matchup/league-scores fetch that recomputes
    everything.

    ``proj_lookup`` / ``frac_lookup`` are the slide-style lookups built by
    ``build_slide_proj_lookups`` (scoring-aware projections with raw-file
    fallback, schedule-backed live-game fraction). Passing them keeps the
    tab's totals identical to the carousel's; without them bundle misses
    and in-progress players undercount.

    ``injury_by_pid`` ({pid: injury_status}) zeroes a mid-game
    ruled-out starter's remaining projection in both the totals and
    the win probability, matching the slides; when omitted it is
    resolved from the live Sleeper feed (this payload is by
    construction the live week), fail-soft to no change.
    """
    if injury_by_pid is None:
        injury_by_pid = _live_injury_map()

    def _side(team):
        actual, proj = team_live_totals(
            team, status_by_pid, proj_map,
            proj_lookup=proj_lookup, frac_lookup=frac_lookup,
            injury_by_pid=injury_by_pid,
        )
        rid = str(team.get("roster_id") or "")
        seed = None
        if seed_by_rid:
            seed = seed_by_rid.get(rid)
            if seed is None:
                try:
                    seed = seed_by_rid.get(int(rid))
                except (TypeError, ValueError):
                    seed = None
        return {
            "name": team.get("name") or "",
            "avatar": team.get("avatar") or "",
            "roster_id": rid,
            # Per-side viewer flag: the League Scores client marks the
            # viewer's own team with a star (no badge text). Viewer-free
            # builds (viewer_rid="") leave this False on every side and
            # the client stamps it from window._viewerRid instead.
            "is_you": bool(viewer_rid) and rid == str(viewer_rid),
            "score": round(float(actual or 0.0), 1),
            "proj": round(float(proj or 0.0), 1),
            # Card meta the preview team blocks already carry: season
            # record and standings rank, plus the caller's playoff seed
            # in playoff weeks. Absent data stays absent (None / "").
            "record": team.get("record") or "",
            "rank": team.get("rank"),
            "seed": int(seed) if seed else None,
        }

    def _status_label(pids, _matchup=None):
        seen = [
            status_by_pid.get(p) or status_by_pid.get(str(p)) or STATUS_NOT_STARTED
            for p in pids if p is not None
        ]
        if not seen:
            return "pre"
        if all(s == STATUS_FINAL for s in seen):
            # Mid-round leg: this week's NFL games are done but the
            # playoff round is not -- the matchup is not final, only
            # the leg is. Keep the existing live vocabulary ("in")
            # rather than inventing a status clients do not know.
            _mid = matchup_mid_round_leg(_matchup, week, explicit=mid_round_leg)
            if not _mid and round_span_end is not None and week is not None:
                try:
                    _mid = int(round_span_end) > int(week)
                except (TypeError, ValueError):
                    _mid = False
            return "in" if _mid else "final"
        if any(s in (STATUS_IN_PROGRESS, STATUS_FINAL) for s in seen):
            return "in"
        return "pre"

    out = []
    for _idx, m in enumerate(matchups or []):
        left = m.get("left") or {}
        right = m.get("right") or {}
        left_side = _side(left)
        right_side = _side(right) if right.get("roster_id") else None
        win_prob = None
        if right_side:
            try:
                # ONE win sim: the League Scores tab prices games with
                # the same Lineup Lab simulation the slides' win bar
                # uses (same inputs, same seeded cache), falling back
                # to the analytic model only when the sim has no line —
                # exactly the slide builder's order. (This payload used
                # to run the analytic model unconditionally, so the tab
                # quoted different odds from the carousel above it.)
                _line = simulate_matchup_line(
                    left, right, status_by_pid, proj_map,
                    frac_lookup=frac_lookup, margin_lookup=margin_lookup,
                    injury_by_pid=injury_by_pid,
                    league_id=league_id, season=season, week=week,
                ) if week is not None else None
                if _line is not None:
                    win_prob = round(float(_line["win_prob"]) * 100.0, 1)
                else:
                    win_prob = round(compute_win_prob(
                        left, right, status_by_pid, proj_map, frac_lookup=frac_lookup,
                        margin_lookup=margin_lookup, injury_by_pid=injury_by_pid,
                    ) * 100.0, 1)
            except Exception:
                win_prob = None
        pids = [p.get("pid") for p in (left.get("starters") or []) if p]
        if right_side:
            pids += [p.get("pid") for p in (right.get("starters") or []) if p]
        # Fail closed: an unresolved viewer (empty rid) matches
        # NOTHING - the naive equality made "" == "" true for a side
        # with a missing roster id, stamping a viewer's matchup where
        # there was no viewer at all.
        is_you = bool(viewer_rid) and (
            str(left.get("roster_id") or "") == str(viewer_rid)
            or str(right.get("roster_id") or "") == str(viewer_rid))
        # Card tags: bracket context from the matchup's own bracket
        # provenance, GOTW only from the caller's flags (the site's
        # actual pick, aligned with the input order), Div game only
        # when the caller's division map puts both teams in one
        # division. Every tag is absent when its data is absent.
        is_div_game = False
        _bracket_tag = matchup_bracket_tag(m)
        if div_by_rid and right_side and not _bracket_tag:
            # A bracket game is not a divisional game anymore, even when
            # both teams share a division (Kaedon, 2026-12-19): the Div
            # tag drops in the playoffs so the card head stays uncrowded
            # and the bracket tag carries the context.
            try:
                from utils.standings import is_division_game as _is_div_game
                is_div_game = bool(_is_div_game(
                    left.get("roster_id"), right.get("roster_id"), div_by_rid,
                ))
            except Exception:
                is_div_game = False
        out.append({
            "left": left_side,
            "right": right_side,
            "win_prob": win_prob,
            "status": _status_label(pids, m),
            "is_you": is_you,
            "bracket_tag": _bracket_tag,
            "is_gotw": bool(gotw_flags[_idx]) if gotw_flags and _idx < len(gotw_flags) else False,
            "is_div_game": is_div_game,
        })

    # Viewer's matchup first, then by total points descending.
    out.sort(key=lambda x: (
        0 if x["is_you"] else 1,
        -((x["left"]["score"] or 0) + ((x["right"] or {}).get("score") or 0)),
    ))
    return out


_BRACKET_LABEL_ORDER = {
    "Championship": 0, "3rd Place": 1, "5th Place": 2, "7th Place": 3,
    "9th Place": 4, "11th Place": 5,
}
_BRACKET_LABEL_TEXT = {
    "Championship": "Champion", "3rd Place": "3rd place",
    "5th Place": "5th place", "7th Place": "7th place",
    "9th Place": "9th place", "11th Place": "11th place",
}


def build_playoff_bracket_summary(matchups_by_week, last_final_week,
                                  playoff_week_start):
    """Placement outcomes for the Weekly Hub rail's Playoff Bracket
    block (approved mock, Kaedon 2026-12-30): one line per decided or
    in-progress placement game (Champion / 3rd place / 5th place /
    ...), derived only from matchups carrying real bracket provenance
    (``matchup_bracket_tag`` - the provider's winners bracket, never a
    guessed pairing).

    A game spread over a two-week round aggregates both weeks'
    points, matching the site's round accounting. A line is "final"
    only when its last leg week is finalized; a game with no points
    yet contributes no line. Fail closed: no confirmed placement
    games, empty list (the block is omitted, never invented).
    """
    try:
        pws = int(playoff_week_start or 0)
    except (TypeError, ValueError):
        return []
    if not pws or not matchups_by_week:
        return []
    games: dict = {}
    for wk, wk_matchups in (matchups_by_week or {}).items():
        try:
            wk_i = int(wk)
        except (TypeError, ValueError):
            continue
        if wk_i < pws:
            continue
        for m in wk_matchups or []:
            tag = matchup_bracket_tag(m)
            if tag not in _BRACKET_LABEL_ORDER:
                continue
            left = m.get("left") or {}
            right = m.get("right") or {}
            lrid = str(left.get("roster_id") or "")
            rrid = str(right.get("roster_id") or "")
            if not lrid or not rrid:
                continue
            key = (tag, frozenset((lrid, rrid)))
            g = games.get(key)
            if g is None:
                g = games[key] = {
                    "tag": tag, "last_week": wk_i,
                    "sides": {
                        lrid: {"name": left.get("name") or "", "pts": 0.0},
                        rrid: {"name": right.get("name") or "", "pts": 0.0},
                    },
                }
            g["last_week"] = max(g["last_week"], wk_i)
            for rid, side in ((lrid, left), (rrid, right)):
                try:
                    g["sides"][rid]["pts"] += float(side.get("pts_total") or 0.0)
                except (TypeError, ValueError):
                    pass
                if side.get("name"):
                    g["sides"][rid]["name"] = side.get("name")
    out = []
    for g in games.values():
        sides = sorted(g["sides"].values(), key=lambda s: -s["pts"])
        lead, trail = sides[0], sides[1]
        if g["last_week"] <= int(last_final_week or 0):
            status = "final"
        elif lead["pts"] > 0 or trail["pts"] > 0:
            status = "in"
        else:
            continue  # not started: no line yet
        if status == "final" and lead["pts"] == trail["pts"]:
            continue  # a tie decides nothing; never crown a winner
        out.append({
            "label": _BRACKET_LABEL_TEXT[g["tag"]],
            "status": status,
            "winner": lead["name"],
            "loser": trail["name"],
            "wscore": round(lead["pts"], 1),
            "lscore": round(trail["pts"], 1),
            "_ord": _BRACKET_LABEL_ORDER[g["tag"]],
        })
    out.sort(key=lambda x: x["_ord"])
    for o in out:
        o.pop("_ord", None)
    return out
