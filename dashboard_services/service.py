from __future__ import annotations

import html
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, date
from typing import Dict, Any, Iterable, Tuple, Optional, List, Union

import numpy as np
import pandas as pd

from dashboard_services.api import (
    get_nfl_state,
    team_avatar,
)
from dashboard_services.display_names import public_owner_label
from dashboard_services.matchups import build_matchup_preview
from dashboard_services.platform_api import get_matchups, get_transactions as platform_get_transactions
from dashboard_services.players import build_roster_display_maps
from dashboard_services.providers.base import ProviderUnavailableError
from utils.utils import safe_owner_name

logger = logging.getLogger(__name__)

_NFL_CITY: dict[str, str] = {
    "ARI": "Arizona", "ATL": "Atlanta", "BAL": "Baltimore", "BUF": "Buffalo",
    "CAR": "Carolina", "CHI": "Chicago", "CIN": "Cincinnati", "CLE": "Cleveland",
    "DAL": "Dallas", "DEN": "Denver", "DET": "Detroit", "GB": "Green Bay",
    "HOU": "Houston", "IND": "Indianapolis", "JAX": "Jacksonville",
    "KC": "Kansas City", "LAC": "LA Chargers", "LAR": "LA Rams",
    "LV": "Las Vegas", "MIA": "Miami", "MIN": "Minnesota",
    "NE": "New England", "NO": "New Orleans", "NYG": "NY Giants", "NYJ": "NY Jets",
    "PHI": "Philadelphia", "PIT": "Pittsburgh", "SEA": "Seattle",
    "SF": "San Francisco", "TB": "Tampa Bay", "TEN": "Tennessee",
    "WAS": "Washington", "WSH": "Washington",
}

def _team_city(abbr: str) -> str:
    return _NFL_CITY.get((abbr or "").upper(), abbr)


def matchup_cards_last_week(
        league_id: str,
        df_weekly: pd.DataFrame,
        roster_map: dict,
        players_map: dict,
        rosters: list,
        users: list,
        platform: str,
        season: str,
        roster_positions: list = None,
        top_n: int = 3,
) -> tuple[int, str, dict]:
    """
    Returns: (week_number, html_for_matchup_cards, top_by_pos_dict)
      top_by_pos_dict: {'QB': [ {name, pts, nfl, team, owner}, ... up to
      top_n ], ...} — top_n defaults to 3; the Weekly Hub Scorers panel
      asks for 5. The matchup cards HTML never reads top_by_pos.
    """
    last_week = int(df_weekly["week"].max())
    try:
        raw = get_matchups(platform, league_id, last_week, season) or []
    except ProviderUnavailableError:
        # A blocked/failed scoreboard fetch must not 503 the whole weekly hub;
        # the top-scorers section just renders empty, like build_matchup_preview.
        logger.warning(
            "matchup_cards_last_week: get_matchups failed platform=%s league=%s week=%s; degrading",
            platform, league_id, last_week,
        )
        return last_week, "", {}

    # group rows per matchup_id
    by_mid: dict[Any, list] = defaultdict(list)
    for r in raw:
        by_mid[r.get("matchup_id")].append(r)

    # precompute quick lookups
    roster_by_id = {str(r.get("roster_id")): r for r in rosters}
    user_by_id = {u["user_id"]: u for u in users}
    display_name_by_owner = {uid: u.get("display_name") for uid, u in user_by_id.items()}

    # record + avatar lookups by roster_id string
    record_by_rid: dict[str, tuple[int, int]] = {}
    avatar_by_rid: dict[str, Optional[str]] = {}
    for r in rosters:
        rid = str(r.get("roster_id"))
        settings = r.get("settings") or {}
        record_by_rid[rid] = (
            settings.get("wins") or 0,
            settings.get("losses") or 0,
        )
        # Team picture (roster- or user-level) -> crest -> profile picture.
        avatar_by_rid[rid] = team_avatar(platform, r, users)

    buckets: dict[str, list] = defaultdict(list)

    def pmeta(pid: str):
        p = players_map.get(str(pid), {})
        getp = p.get
        name = getp("name") or str(pid)
        nfl = getp("team") or "FA"
        pos = getp("pos") or (getp("fantasy_positions") or [""])[0]
        if pid.isalpha() and 2 <= len(pid) <= 3 and not pos:
            pos, name, nfl = "DEF", f"{pid} D/ST", pid
        return name, nfl, pos

    cards = []
    for mid, rows in by_mid.items():
        if not rows or mid is None or mid == 0:
            continue
        rows = sorted(rows, key=lambda r: str(r.get("roster_id")))
        L = rows[0]
        R = rows[1] if len(rows) > 1 else {}

        ridL = str(L.get("roster_id"))
        ridR = str(R.get("roster_id"))

        ownerL = roster_by_id.get(ridL, {}).get("owner_id")
        ownerR = roster_by_id.get(ridR, {}).get("owner_id")

        username = display_name_by_owner.get(ownerL)
        username2 = display_name_by_owner.get(ownerR)

        ln = safe_owner_name(roster_map, L.get("roster_id"))
        rn = safe_owner_name(roster_map, R.get("roster_id"))
        lp = float(L.get("points") or 0.0)
        rp = float(R.get("points") or 0.0)

        avatar = avatar_by_rid.get(ridL)
        avatar2 = avatar_by_rid.get(ridR)

        winsL, lossesL = record_by_rid.get(ridL, (0, 0))
        winsR, lossesR = record_by_rid.get(ridR, (0, 0))

        def harvest(row, owner_name: str):
            starters = [s for s in (row.get("starters") or []) if s]
            spts = row.get("starters_points") or []
            players_points = row.get("players_points") or {}
            for i, pid in enumerate(starters):
                pid_s = str(pid)
                if i < len(spts) and spts[i] is not None:
                    pts = float(spts[i])
                elif pid_s in players_points and players_points[pid_s] is not None:
                    pts = float(players_points[pid_s])
                else:
                    # Missing Yahoo player scoring is unknown, not a zero-score
                    # performance, and must not enter positional rankings.
                    continue
                name, nfl, pos = pmeta(pid_s)
                if pos:
                    buckets[pos].append(
                        {
                            "name": name,
                            "pts": pts,
                            "nfl": nfl,
                            "owner": owner_name,
                            "pid": pid_s,
                        }
                    )

        harvest(L, ln)
        if R:
            harvest(R, rn)

        l_cls = "win" if lp > rp else "loss" if rp > lp else "tie"
        r_cls = "win" if rp > lp else "loss" if lp > rp else "tie"

        cards.append(
            f"""
        <div class="mu-card">
          <div class="mu-row">
            <div class="mu-team {l_cls}">
              <div style="display: flex; align-items: center; gap: 5px;">
                <img class="avatar" src="{avatar}" alt="" loading="lazy" decoding="async" onerror="this.style.display='none'">
                <div class="mu-name left"><div style="display: flex; justify-content: flex-start;">{ln}</div><div style="font-weight: 400; font-size: small;">{winsL}-{lossesL} • @{username}</div></div>
              </div>
              <div class="mu-score">{lp:.2f}</div>
            </div>
            <div class="mu-vs">vs</div>
            <div class="mu-team {r_cls}">
              <div class="mu-score">{rp:.2f}</div>
              <div style="display: flex; align-items: center; justify-content: flex-end; gap: 5px;">
                <div class="mu-name right"><div style="display: flex; justify-content: flex-end;">{rn}</div><div style="font-weight: 400; font-size: small">@{username2} • {winsR}-{lossesR}</div></div>
                <img class="avatar" src="{avatar2}" alt="" loading="lazy" decoding="async" onerror="this.style.display='none'">
              </div>
            </div>
          </div>
        </div>
        """
        )

    _base_positions = ["QB", "RB", "WR", "TE", "K", "DEF"]
    rp_set = set(roster_positions or [])
    want_positions = [
        p for p in _base_positions
        if p not in ("K", "DEF") or p in rp_set
    ]
    top_by_pos = {}
    for pos in want_positions:
        pool = sorted(buckets.get(pos, []), key=lambda x: x["pts"], reverse=True)[:top_n]
        top_by_pos[pos] = pool

    return last_week, "".join(cards), top_by_pos


def fantasy_team_and_roster_for_player(pid: str, rosters: list, roster_map: dict) -> tuple[str, str]:
    """
    Returns (team_name, roster_id) for a player.
    Returns ("Free Agent", "") if player is not rostered.
    """
    for r in rosters:
        if pid in (r.get("players") or []):
            rid = str(r["roster_id"])
            team_name = roster_map.get(rid, f"Roster {rid}")
            return team_name, rid
    return "Free Agent", ""


_TOP_THREE_POS_NAMES = {
    "QB": "Quarterbacks", "RB": "Running backs", "WR": "Wide receivers",
    "TE": "Tight ends", "K": "Kickers", "DEF": "Defenses",
}


# Position hues for the Scorers panel: solid (points bar) + soft tint
# (#1 row only). Mirrors the .pos-badge palette (QB blue / RB green /
# WR amber / TE purple / K pink / DEF slate).
_SCORER_POS_COLORS = {
    "QB": ("#2563eb", "rgba(37, 99, 235, 0.07)"),
    "RB": ("#22c55e", "rgba(34, 197, 94, 0.08)"),
    "WR": ("#f59e0b", "rgba(245, 158, 11, 0.09)"),
    "TE": ("#8b5cf6", "rgba(139, 92, 246, 0.08)"),
    "K": ("#c92c68", "rgba(201, 44, 104, 0.07)"),
    "DEF": ("#475569", "rgba(71, 85, 105, 0.08)"),
}

_ESPN_HEADSHOT_PATH_RE = re.compile(
    r"espncdn\.com(/i/headshots/[^?]+\.(?:png|jpg|jpeg))", re.IGNORECASE)


def _scorer_headshot_url(row: dict) -> str:
    """Canonical ESPN headshot URL for a scorer row, or "" when the player
    has none. Rows built by the hub chain carry only a pid, so resolve the
    stored espnHeadshot / espnID from the players index exactly like
    _stamp_espn_headshot does for the league-players payloads, then apply
    the same combiner transform as app.py's _hires_headshot_url (the
    combiner serves the native 600x436 source; nothing is upscaled)."""
    pid = str(row.get("pid") or "")
    espn = str(row.get("espnHeadshot") or row.get("headshot") or "").strip()
    espn_id = str(row.get("espnID") or row.get("espn_id") or "").strip()
    if not espn and pid:
        try:
            from utils.utils import load_players_index
            meta = (load_players_index() or {}).get(pid) or {}
            espn = str(meta.get("espnHeadshot") or "").strip()
            if not espn_id:
                espn_id = str(meta.get("espnID") or "").strip()
        except Exception:
            pass
    if not espn and espn_id:
        espn = f"https://a.espncdn.com/i/headshots/nfl/players/full/{espn_id}.png"
    if not espn:
        return ""
    if "/combiner/" in espn:
        return espn
    m = _ESPN_HEADSHOT_PATH_RE.search(espn)
    if not m:
        return espn
    return (f"https://a.espncdn.com/combiner/i?img={m.group(1)}"
            f"&w=160&scale=crop&cquality=100")


def _scorer_team_badge(team) -> str:
    """Her two-tone NFL team badge, server-side mirror of
    window.brTeamBadge (static/app.js): rounded rect in the team primary
    (var --badge-primary), secondary-colour stripe on the left edge
    (.team-badge::before), bold white abbreviation. Colours come from
    utils.rb_usage.TEAM_COLORS, whose primary/secondary pairs are
    identical to BR_TEAM_COLORS for all 32 teams."""
    abbr = ""
    try:
        from utils.nfl import canon_team
        abbr = canon_team(team) or ""
    except Exception:
        abbr = str(team or "").strip().upper()
    if not abbr:
        return ""
    try:
        from utils.rb_usage import TEAM_COLORS
        colors = TEAM_COLORS.get(abbr) or ["#334155", "#64748b"]
    except Exception:
        colors = ["#334155", "#64748b"]
    return (f'<span class="team-badge team-badge-md wk-badge" '
            f'style="--badge-primary:{colors[0]};--badge-secondary:{colors[1]}" '
            f'aria-label="{abbr}">{abbr}</span>')


def _scorer_initials(name: str) -> str:
    """First alphanumeric char of each of the first two words, so a
    name like "Jaxon Smith-Njigba" reads JS."""
    chars = []
    for w in str(name or "").split():
        ch = next((c for c in w if c.isalnum()), "")
        if ch:
            chars.append(ch.upper())
        if len(chars) == 2:
            break
    return "".join(chars) or "?"


def _scorer_identity_html(pos: str, row: dict, team: str) -> str:
    """Identity slot for one scorer row: the player's real headshot
    bust (Kaedon, 2026-12-30 live review: "replace the circles with
    initials back to the headshots like it was" - the initials disc
    round is reverted). The bust renders at the rail's compact size
    via .wk-face; the initials disc survives ONLY as the image's
    load-failure fallback (hidden until the img errors, then swapped
    in by the inline onerror). A DEF row has no person, so it keeps
    the two-tone team badge; a player row with no headshot URL
    anywhere gets the initials disc directly (there is no image to
    fail), and a row with no name at all falls back to the badge."""
    name = row.get("name") or ""
    if pos != "DEF":
        url = _scorer_headshot_url(row)
        if url:
            disc = ""
            if name:
                disc = (f"<span class='wk-ava' style='display:none' aria-hidden='true'>"
                        f"{html.escape(_scorer_initials(name))}</span>")
            return (f"<img class='wk-face' src='{html.escape(url, quote=True)}' "
                    f"alt='' loading='lazy' decoding='async' "
                    f"onerror=\"this.style.display='none';"
                    f"var d=this.nextElementSibling;"
                    f"if(d)d.style.display='inline-flex';\">" + disc)
        if name:
            return (f"<span class='wk-ava' aria-hidden='true'>"
                    f"{html.escape(_scorer_initials(name))}</span>")
    return _scorer_team_badge(team or row.get("pid") or "")


def _scorer_name_fit_class(name: str) -> str:
    """Length tier for a scorer-row player name (Kaedon, 2026-12-30
    round 3: "make the font size shrink as it is bigger like JSN").
    Long names step DOWN a size in the hub's Scorers rows so they
    stay on one line instead of wrapping and growing the row; the
    size steps themselves live in the hub-scoped CSS (.wk-nm-s1 /
    .wk-nm-s2 under .wk-hub-three for the desktop rail and under
    #weeklyLeftTabs:not(.wk-desktop) for the mobile panel),
    floored at 11px. Short names carry no tier and keep the
    standard size."""
    n = len(str(name or "").strip())
    if n >= 19:
        return " wk-nm-s2"
    if n >= 17:
        return " wk-nm-s1"
    return ""


def render_top_three(top_by_pos: dict, rosters, roster_map, positions: list = None,
                     note: str = None) -> str:
    """Per-position scorers for the Weekly Hub Scorers tab: ONE unified
    panel (.wk-scorers-panel) holding a .wk-pos-section per position
    (pos-badge chip + full position name header, one .wk-srow per
    scorer on a shared rank | identity | name+meta | points grid, the
    points column carrying a bar scaled to the position leader).
    Renders however many rows each position list in top_by_pos carries
    (the hub's pool builders pass the top 5; the shared default depth
    is 3). The #1 row of each section steps up (taller, bigger bust,
    name and points) on a soft position-colour tint. On desktop the
    hub CSS fills the panel height and shares it evenly across rows;
    on mobile the panel is a single column of natural-height rows.
    """
    def card(pos, rows):
        title = _TOP_THREE_POS_NAMES.get(pos, pos)
        color, tint = _SCORER_POS_COLORS.get(pos, ("#64748b", "rgba(100, 116, 139, 0.08)"))
        head = (f"<div class='wk-pos-head'><span class='pos-badge {pos}'>{pos}</span>"
                f"<h3>{title}</h3></div>")
        if not rows:
            return (f"<section class='wk-pos-section' style='--wk-pos:{color};--wk-tint:{tint}'>"
                    f"{head}"
                    f"<div class='wk-pos-rows'><div class='wk-nodata'>No data</div></div></section>")
        leader = 0.0
        for r in rows:
            try:
                leader = max(leader, float(r.get("pts") or r.get("points") or 0.0))
            except (TypeError, ValueError):
                pass
        lis = []
        for i, r in enumerate(rows, start=1):
            team = r.get("nfl") or r.get("team", "")
            pts = r.get("pts") or r.get("points", 0.0)
            if not r.get("owner_id"):
                owner, roster_id = fantasy_team_and_roster_for_player(r["pid"], rosters, roster_map)
            else:
                owner = "Unknown"
                roster_id = ""

            # Make player name clickable
            pid = r.get("pid", "")
            player_name = r['name']
            fit_cls = _scorer_name_fit_class(player_name)
            clickable_attrs = f" class='wk-nm{fit_cls} player-clickable' style='cursor:pointer;' data-player-id='{pid}' data-player-name='{player_name}'" if pid else f" class='wk-nm{fit_cls}'"

            # Make team name clickable
            team_clickable = f"<span class='team-clickable' style='cursor:pointer;' data-roster-id='{roster_id}' data-team-name='{owner}'>{owner}</span>" if roster_id else owner

            try:
                bar_pct = (float(pts) / leader * 100.0) if leader > 0 else 0.0
            except (TypeError, ValueError):
                bar_pct = 0.0
            top_attr = " data-top='1'" if i == 1 else ""
            identity = _scorer_identity_html(pos, r, team)

            lis.append(
                f"<div class='wk-srow'{top_attr}>"
                f"  <span class='wk-rk'>{i}</span>"
                f"  <span class='wk-id'>{identity}</span>"
                f"  <span class='wk-who'>"
                f"    <span{clickable_attrs}>{player_name}</span>"
                f"    <span class='wk-tm'>{team} · {team_clickable}</span>"
                f"  </span>"
                f"  <span class='wk-pts'><span class='wk-pt'>{pts:.1f}</span>"
                f"  <span class='wk-sbar'><span class='wk-sbar-fill' style='width:{bar_pct:.1f}%'></span></span></span>"
                f"</div>"
            )
        return (f"<section class='wk-pos-section' style='--wk-pos:{color};--wk-tint:{tint}'>"
                f"{head}<div class='wk-pos-rows'>{''.join(lis)}</div></section>")

    _render_positions = positions if positions else ["QB", "RB", "WR", "TE", "K", "DEF"]
    blocks = [card(pos, top_by_pos.get(pos, [])) for pos in _render_positions]
    note_html = (f"<div class='wk-scorers-note'>{note}</div>" if note else "")
    return ("<div class='wk-scorers-panel'>" + note_html
            + "<div class='wk-scorers-grid'>"
            + "".join(blocks) + "</div></div>")


def _seed_zero_standings(owner_avatar: dict) -> pd.DataFrame:
    """0-0 / 0 PF rows for every known team when no weeks are finalized yet.

    Week 1 (and any stretch before the first finalized leg) used to leave
    ``team_stats`` empty, which painted Standings as "No standings data
    available" even though rosters and Season Hub were live. Seeding keeps the
    table present; Value & Production Share already treats PF==0 as projected.
    """
    owners = [o for o in (owner_avatar or {}) if o]
    if not owners:
        return pd.DataFrame()
    rows = []
    for owner in owners:
        rows.append({
            "owner": owner,
            "Wins": 0,
            "Losses": 0,
            "Ties": 0,
            "G": 0,
            "Win%": 0.0,
            "PF": 0.0,
            "PA": 0.0,
            "AVG": 0.0,
            "MAX": 0.0,
            "MIN": 0.0,
            "STD": 0.0,
            "Record": "0-0",
            "Last3": 0.0,
            "Z_WinPercentage": 0.0,
            "Z_Avg": 0.0,
            "Z_Last3": 0.0,
            "Z_Consistency": 0.0,
            "Z_Ceiling": 0.0,
            "PowerScore": 0.0,
            "StreakType": "",
            "StreakLen": 0,
            "Streak": "",
            "avatar": (owner_avatar or {}).get(owner),
        })
    return pd.DataFrame(rows)


def regular_season_length(settings: dict | None = None) -> int:
    """Regular-season week count from league settings (playoff_week_start - 1).

    Falls back to the request-scoped league settings, then to 14 (Sleeper's
    default 15-week playoff start). Playoff weeks must not leak into SOS.
    """
    src = settings if isinstance(settings, dict) else None
    if not src:
        try:
            from dashboard_services.api import get_league_settings
            src = get_league_settings() or {}
        except Exception:
            src = {}
    try:
        pws = int((src or {}).get("playoff_week_start") or 15)
    except (TypeError, ValueError):
        pws = 15
    if pws <= 1:
        return 14
    return pws - 1


def finalize_team_stats(
        df_finalized: pd.DataFrame,
        owner_avatar: dict,
        matchups_by_week: dict,
        users: list[dict],
        last_week: int,
        regular_season_weeks: int | None = None,
        median_match: bool = False,
) -> pd.DataFrame:
    """Build the full standings/power team_stats table from finalized weekly
    rows (records, PF/PA/AVG, shared performance PowerScore (incl. past SoS), strength of schedule, and
    current streaks).

    Shared by the season builder (build_tables) and the standings week-selector,
    so a "through week N" view is produced by simply passing a week-capped
    ``df_finalized`` and ``last_week=N`` here -- both paths agree by construction.
    """
    if df_finalized is None or getattr(df_finalized, "empty", True):
        seeded = _seed_zero_standings(owner_avatar)
        if not seeded.empty:
            return seeded

    records = _compute_team_records(df_finalized.copy(), median_match=median_match)
    team_stats = _aggregate_team_stats(df_finalized.copy(), records)

    if team_stats.empty:
        seeded = _seed_zero_standings(owner_avatar)
        if not seeded.empty:
            return seeded

    team_stats = team_stats.merge(
        pd.Series(owner_avatar, name="avatar", dtype="object"),
        left_on="owner",
        right_index=True,
        how="left",
    )

    last3 = (
        df_finalized.sort_values(["owner", "week"])
        .groupby("owner")["points"]
        .apply(lambda s: s.tail(3).mean() if len(s) else 0.0)
        .rename("Last3")
        .reset_index()
    )
    team_stats = team_stats.merge(last3, on="owner", how="left")
    team_stats["Last3"] = team_stats["Last3"].fillna(0.0)

    def _z(series):
        s = pd.Series(series, dtype="float64")
        sd = float(s.std(ddof=0))
        if sd == 0 or np.isnan(sd):
            return pd.Series(0.0, index=s.index)
        return (s - s.mean()) / sd

    if "Win%" in team_stats.columns:
        win_pct = team_stats["Win%"].fillna(0.0)
    else:
        if "Ties" in team_stats.columns:
            ties = team_stats["Ties"].fillna(0.0)
        else:
            ties = 0.0
        win_pct = ((team_stats["Wins"] + 0.5 * ties) / team_stats["G"].replace(0, np.nan)).fillna(0.0)

    avg_pts = team_stats.get("AVG", pd.Series(0.0, index=team_stats.index)).fillna(0.0)
    _std_col = team_stats["STD"] if "STD" in team_stats.columns else pd.Series(0.0, index=team_stats.index)
    cons_inv = -_std_col.fillna(_std_col.mean() if len(_std_col) else 0.0)
    ceiling = team_stats.get("MAX", pd.Series(0.0, index=team_stats.index)).fillna(0.0)
    last3_series = team_stats["Last3"].fillna(0.0)

    team_stats["Z_WinPercentage"] = _z(win_pct)
    team_stats["Z_Avg"] = _z(avg_pts)
    team_stats["Z_Last3"] = _z(last3_series)
    team_stats["Z_Consistency"] = _z(cons_inv)
    team_stats["Z_Ceiling"] = _z(ceiling)

    team_stats["Win%"] = win_pct
    # PowerScore is applied after SOS so past_sos can enter the blend.

    all_play = all_play_pct_by_owner(df_finalized)
    sos = build_team_strength(team_stats, all_play_pct=all_play)
    # Future SOS rates remaining opponents on a recency-tilted scoring
    # estimate (season AVG with the last 3 weeks counted a second time, a
    # 3-game prior in reverse) instead of the plain season line, so a
    # remaining opponent is priced closer to the team it is now. The
    # all-play record component stays the season figure for stability.
    future_sos = None
    if all_play and "G" in team_stats.columns:
        _g = team_stats["G"].fillna(0.0).astype(float)
        _fut_stats = team_stats[["owner"]].copy()
        _fut_stats["AVG"] = (
            ((_g * avg_pts) + 3.0 * last3_series) / (_g + 3.0)
        ).where(_g > 0, avg_pts)
        future_sos = build_team_strength(_fut_stats, all_play_pct=all_play)
    _reg_weeks = (
        regular_season_length()
        if regular_season_weeks is None
        else int(regular_season_weeks)
    )
    sos_dict = compute_sos_by_team(
        matchups_by_week,
        sos,
        last_week,
        users,
        regular_season_weeks=_reg_weeks,
        past_pairs=owner_pairs_from_weekly(df_finalized),
        future_strength=future_sos,
    )
    sos_df = (
        pd.DataFrame.from_dict(sos_dict, orient="index")
        .reset_index()
        .rename(columns={"index": "owner"})
    )
    team_stats = team_stats.merge(sos_df, on="owner", how="left")
    for _col in ("past_sos", "ros_sos", "past_cnt", "ros_cnt"):
        if _col in team_stats.columns:
            team_stats[_col] = team_stats[_col].fillna(0.0)

    # Shared performance PowerScore (results + past SoS when present).
    from dashboard_services.power_score import performance_power_scores
    _past = None
    if "past_sos" in team_stats.columns and team_stats["past_sos"].notna().any():
        _past = team_stats["past_sos"].fillna(100.0).astype(float).tolist()
    team_stats["PowerScore"] = performance_power_scores(
        win_pct=win_pct.tolist(),
        avg=avg_pts.tolist(),
        last3=last3_series.tolist(),
        consistency=cons_inv.tolist(),
        ceiling=ceiling.tolist(),
        past_sos=_past,
    )


    streaks_df = compute_streaks(df_finalized.copy())
    team_stats = team_stats.merge(streaks_df, on="owner", how="left")

    team_stats["StreakType"] = team_stats["StreakType"].fillna("")
    team_stats["StreakLen"] = team_stats["StreakLen"].fillna(0).astype(int)
    team_stats["Streak"] = team_stats["Streak"].fillna("")

    return team_stats


# Synthetic matchup_id base for bracket-paired playoff rows in df_weekly.
# Raw provider matchup ids are small per-week ints; bracket pair keys sit
# far above them (and groupby always includes the week), while unpaired
# playoff rows (byes, eliminated teams) get unique negative ids so every
# (week, matchup_id) consumer sees them as singleton groups -- no pairing,
# no points_against, no W/L result -- instead of a fake raw-feed opponent.
_PLAYOFF_PAIR_KEY_BASE = 900_000


def _playoff_week_start_for(
        league_id: str,
        season,
        platform: str,
        league_settings: dict | None = None,
) -> int:
    """playoff_week_start for the df build, never from ambient state alone.

    Resolution order: the caller's explicit league settings, then the
    ambient league settings, then the league object itself via the
    provider API -- the same last-resort derivation build_matchup_preview
    uses. The ctx build paths run in threads where the ambient read is
    empty (the #3677 trap), so stopping at the ambient read would leave
    the weekly frame pairing playoff weeks by raw matchup_id.
    """
    candidates: list[dict] = []
    if isinstance(league_settings, dict):
        candidates.append(league_settings)
    try:
        from dashboard_services.api import get_league_settings
        candidates.append(get_league_settings() or {})
    except Exception:
        pass
    for src in candidates:
        try:
            pws = int((src or {}).get("playoff_week_start") or 0)
        except (TypeError, ValueError):
            pws = 0
        if pws:
            return pws
    try:
        from dashboard_services.platform_api import get_league as _platform_get_league
        league_obj = _platform_get_league(platform, league_id, season) or {}
        return int((league_obj.get("settings") or {}).get("playoff_week_start") or 0)
    except Exception:
        return 0


def _bracket_pairs_for_week(previews: list, valid_rids: set) -> list[tuple[str, str]]:
    """(roster_id, roster_id) pairs from one week's matchup previews.

    Only pairs whose BOTH rosters have a weekly row this week count: a
    preview slot that resolves to a roster with no row (or to no roster
    at all -- an undecided feeder) is not a game the frame can score.
    """
    pairs: list[tuple[str, str]] = []
    seen: set = set()
    for m in previews or []:
        if not isinstance(m, dict):
            continue
        left = (m.get("left") or {}).get("roster_id")
        right = (m.get("right") or {}).get("roster_id")
        if left is None or right is None:
            continue
        a, b = str(left), str(right)
        if a == b or a in seen or b in seen:
            continue
        if a not in valid_rids or b not in valid_rids:
            continue
        seen.add(a)
        seen.add(b)
        pairs.append((a, b))
    return pairs


def _repair_playoff_pairing(
        df_weekly: pd.DataFrame,
        matchups_by_week: dict,
        playoff_week_start: int,
) -> pd.DataFrame:
    """Re-pair playoff weeks of the weekly frame by the bracket.

    The raw provider feed groups playoff-week rows by a matchup_id that
    does not follow the bracket (it pairs a 3 seed with a bye team), and
    every (week, matchup_id) consumer of this frame -- points_against,
    team records, weekly results, owner pairs -- inherits the fake
    opponent. For each week at/after playoff_week_start whose previews
    carry bracket pairings, rewrite the frame's matchup_id: paired
    rosters share a synthetic pair key, unpaired rosters (byes,
    eliminated teams) get a unique negative id so they form singleton
    groups and collect no points_against and no W/L result. A playoff
    week with no usable previews keeps its raw pairing rather than
    dropping data, and a week whose bracket pairing is identical to the
    raw grouping is left byte-identical (that is also what a preview
    built from the raw fallback produces when no bracket exists).
    Regular-season weeks are never touched.
    """
    if not playoff_week_start or df_weekly is None or df_weekly.empty:
        return df_weekly
    if "week" not in df_weekly.columns or "matchup_id" not in df_weekly.columns:
        return df_weekly
    unpaired_seq = 0
    for week in sorted({int(w) for w in df_weekly["week"].unique()}):
        if week < playoff_week_start:
            continue
        previews = (matchups_by_week or {}).get(week) or []
        if not previews:
            continue
        week_idx = df_weekly.index[df_weekly["week"] == week].tolist()
        rid_by_idx = {i: str(df_weekly.at[i, "roster_id"]) for i in week_idx}
        pairs = _bracket_pairs_for_week(previews, set(rid_by_idx.values()))
        if not pairs:
            continue
        raw_groups: dict = {}
        for i in week_idx:
            raw_groups.setdefault(df_weekly.at[i, "matchup_id"], []).append(
                rid_by_idx[i])
        raw_pairs = {frozenset(v) for v in raw_groups.values() if len(v) == 2}
        if {frozenset(p) for p in pairs} == raw_pairs:
            continue
        pair_key: dict[str, int] = {}
        for pair_no, (a, b) in enumerate(pairs):
            key = _PLAYOFF_PAIR_KEY_BASE + pair_no
            pair_key[a] = key
            pair_key[b] = key
        for i in week_idx:
            rid = rid_by_idx[i]
            if rid in pair_key:
                df_weekly.at[i, "matchup_id"] = pair_key[rid]
            else:
                unpaired_seq += 1
                df_weekly.at[i, "matchup_id"] = -unpaired_seq
    return df_weekly


def build_tables(
        league_id: str,
        max_week: int,
        players: dict,
        users: list[dict],
        rosters: list[dict],
        season,
        platform,
        league_settings: dict | None = None,
        cached_raw_by_week: dict | None = None,
        cached_finalized_through: int = 0,
        build_out: dict | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Fetch and process league data into DataFrames.

    Incremental-refresh reuse (Phase 1): finalized weeks are immutable, so
    when the caller supplies the previous build's raw provider rows
    (``cached_raw_by_week``) plus the watermark through which those rows
    were finalized at their build time (``cached_finalized_through``),
    weeks at or below the watermark are reused instead of re-fetched --
    only the current week (and any week that was not yet final at the
    previous build) hits the provider. ``build_out``, when given, is
    populated with this build's ``raw_by_week``, the ``matchups_by_week``
    previews derived from it, and the new ``finalized_through`` watermark
    so the caller can stash them on the ctx for the next rebuild. Any
    missing/short cache falls back to the full fetch; reuse never fails
    the build.
    """

    user_by_id = {u["user_id"]: u for u in users}

    user_fallback = {
        u["user_id"]: public_owner_label(
            (u.get("metadata") or {}).get("team_name"),
            u.get("display_name"),
            u.get("username"),
            fallback=str(u["user_id"]),
        )
        for u in users
    }

    roster_map: dict[str, str] = {}
    for r in rosters:
        rid = str(r["roster_id"])
        owner_id = r.get("owner_id")
        roster_map[rid] = public_owner_label(
            (r.get("metadata") or {}).get("team_name"),
            user_fallback.get(owner_id),
            fallback=f"Roster {rid}",
        )

    # ── One provider pass for both weekly views (Batch 3 / F-1) ──────────
    # This build used to fan out over the provider TWICE per cold build:
    # build_matchups_by_week(range(1, 18)) for the matchup previews, then a
    # second parallel pass over 1..max_week calling get_matchups again for
    # the weekly scores frame. Both passes read the same per-week provider
    # rows, so they are now ONE pass: each week's raw rows are fetched once
    # and feed both the weekly-rows derivation below and (via raw_by_week)
    # build_matchup_preview, which otherwise re-fetches the identical week.
    #
    # Week range: the previews built here are consumed ONLY by
    # finalize_team_stats -> compute_sos_by_team, which reads past weeks
    # (<= regular_season_weeks, and only as a fallback when df-derived past
    # pairs exist) and rest-of-season weeks up to regular_season_weeks.
    # Playoff weeks beyond the regular season never enter SOS, so the
    # preview range is 1..max(max_week, regular_season_weeks), capped at
    # the old hardcoded 17 -- NOT 1..max_week alone: capping at max_week
    # (the current week mid-season) would drop the future pairings the
    # rest-of-season SOS is computed from and change team_stats output.
    try:
        _reg_weeks = int(regular_season_length())
    except Exception:
        _reg_weeks = 0
    preview_end = min(17, max(int(max_week or 0), _reg_weeks, 1))
    weeks_to_fetch = list(range(1, max(preview_end, int(max_week or 0)) + 1))

    def _fetch_raw_week(week: int) -> tuple[int, list]:
        try:
            return week, get_matchups(platform, league_id, week, season) or []
        except Exception as exc:
            # Log it: a silent swallow here can hide a broken matchup feed
            # behind a seeded 0-0 standings table for a whole league.
            logger.warning(
                "[build_tables] get_matchups failed platform=%s league=%s "
                "week=%s season=%s: %s",
                platform, league_id, week, season, exc,
            )
            return week, []

    # Finalized-week reuse: seed raw_by_week from the previous build's
    # stash for weeks that were already final then, and fetch only the
    # rest. A cached week is trusted only at/below the watermark the
    # previous build stamped, so a week that was live at that build is
    # always re-fetched once (its rows may have been incomplete).
    raw_by_week: dict[int, list] = {}
    try:
        _reuse_through = int(cached_finalized_through or 0)
    except (TypeError, ValueError):
        _reuse_through = 0
    if cached_raw_by_week:
        for _w in weeks_to_fetch:
            if _w <= _reuse_through and _w in cached_raw_by_week:
                raw_by_week[_w] = cached_raw_by_week[_w]
    _weeks_to_fetch_now = [w for w in weeks_to_fetch if w not in raw_by_week]
    if _weeks_to_fetch_now:
        with ThreadPoolExecutor(max_workers=min(len(_weeks_to_fetch_now), 8)) as pool:
            futures = {pool.submit(_fetch_raw_week, w): w for w in _weeks_to_fetch_now}
            for fut in as_completed(futures):
                _w, _rows = fut.result()
                raw_by_week[_w] = _rows

    # Playoff start for the weekly frame, resolved from explicit/ctx
    # settings or the league object -- never ambient thread state alone
    # (see _playoff_week_start_for). The previews and the frame must agree
    # on it, so hand the previews a settings dict carrying the resolved
    # value when no caller-supplied dict already does.
    _pws = _playoff_week_start_for(league_id, season, platform, league_settings)
    _preview_settings = league_settings
    if _pws and not int((league_settings or {}).get("playoff_week_start") or 0):
        _preview_settings = dict(league_settings or {})
        _preview_settings["playoff_week_start"] = _pws

    matchups_by_week = build_matchups_by_week(
        league_id, range(1, preview_end + 1), roster_map, players, season,
        platform, raw_by_week=raw_by_week, league_settings=_preview_settings,
    )

    if build_out is not None:
        # Hand the caller this build's raw rows + previews so the ctx can
        # stash them: the next rebuild reuses the finalized weeks' rows
        # (above) and surfaces that need previews (ensure_weekly_bits)
        # reuse these instead of rebuilding them.
        build_out["raw_by_week"] = raw_by_week
        build_out["matchups_by_week"] = matchups_by_week

    # precompute owner_avatar using user_by_id only (no extra scan over users)
    owner_avatar: dict[str, Union[str, None]] = {}
    for r in rosters:
        rid = str(r["roster_id"])
        owner_id = r.get("owner_id")
        display = roster_map.get(rid, f"Roster {rid}")

        # Team picture (roster- or user-level) -> crest -> profile picture.
        owner_avatar[display] = team_avatar(platform, r, users)

    weekly_rows: list[dict] = []
    for week in range(1, int(max_week or 0) + 1):
        for m in raw_by_week.get(week) or []:
            rid = str(m.get("roster_id"))
            weekly_rows.append({
                "week": week,
                "matchup_id": m.get("matchup_id"),
                "roster_id": rid,
                "owner": roster_map.get(rid, f"Roster {rid}"),
                # Providers may carry points=None for a team-week with no
                # published total yet (Yahoo's contract: None means "no
                # score provided", e.g. the current week before kickoff).
                # float(None) raised TypeError and killed the whole build,
                # finalized weeks included; a scoreless week is 0.0 here.
                "points": float(m.get("points") or 0.0),
            })

    df_weekly = pd.DataFrame(weekly_rows)
    if df_weekly.empty:
        print("Warning: No matchup data found.")
        # Still seed 0-0 standings from rosters so Week 1 ESPN/Yahoo leagues
        # with a delayed schedule feed aren't a blank Standings page.
        seeded = _seed_zero_standings(owner_avatar)
        return pd.DataFrame(), seeded, roster_map
        # raise SystemExit("No matchup data found. Check league ID and weeks.")

    # Root playoff-pairing fix: re-pair playoff weeks by the bracket
    # BEFORE points_against is derived, so PA / records / results / owner
    # pairs all read the real opponent (or no opponent for byes and
    # eliminated teams) instead of the raw feed's grouping.
    _repair_playoff_pairing(df_weekly, matchups_by_week, _pws)

    df_weekly["points_against"] = np.nan
    for (_, _mid), grp in df_weekly.groupby(["week", "matchup_id"]):
        if len(grp) == 2:
            i1, i2 = grp.index.tolist()
            p1, p2 = df_weekly.loc[i1, "points"], df_weekly.loc[i2, "points"]
            df_weekly.loc[i1, "points_against"] = p2
            df_weekly.loc[i2, "points_against"] = p1

    if "owner" in df_weekly.columns:
        df_weekly["avatar"] = df_weekly["owner"].map(owner_avatar)
    else:
        df_weekly["avatar"] = None

    _state = get_nfl_state() or {}
    state_season_type = (_state.get("season_type") or "").lower()
    live_season = int(_state.get("season") or datetime.now().year)
    current_leg = int(_state.get("leg") or _state.get("week") or 0)

    if season < live_season:
        df_weekly["finalized"] = True
    elif season == live_season and state_season_type == "off":
        df_weekly["finalized"] = True
    else:
        df_weekly["finalized"] = df_weekly["week"] < current_leg

    finalized_mask = df_weekly["finalized"] == True
    df_finalized = df_weekly[finalized_mask].copy()

    if build_out is not None:
        # Watermark for the NEXT build's reuse, using the same finalized
        # rule as the frame above: a past season (or an "off" state) is
        # final through every fetched week; otherwise weeks before the
        # current leg are final.
        if season < live_season or state_season_type == "off":
            build_out["finalized_through"] = max(weeks_to_fetch) if weeks_to_fetch else 0
        else:
            build_out["finalized_through"] = max(0, current_leg - 1)

    # SOS Past is "games already played": use the last *finalized* week, not
    # the max week in df_weekly (which includes the in-progress current week).
    if not df_finalized.empty and "week" in df_finalized.columns:
        last_week = int(df_finalized["week"].max())
    else:
        last_week = 0
    # Median game: same request-scoped settings fallback as regular_season_length.
    try:
        from dashboard_services.api import get_league_settings
        _bt_settings = get_league_settings() or {}
    except Exception:
        _bt_settings = {}
    from utils.standings import median_match_enabled
    # Standings records/PF are REGULAR-SEASON numbers: the hero and every
    # other surface present team_stats as the final regular-season line
    # ("Playoff mode: the record and PF are final regular-season numbers").
    # df_finalized includes finalized PLAYOFF weeks once they are played,
    # so feeding it whole inflated records/PF with postseason games (the
    # Dec 24 Fleaflicker 92916 case: feed 8-6 / PF 1,751.85 showed as
    # 9-6 / PF 1,877 after the quarterfinal win was folded in). Cap the
    # frame at the regular-season boundary resolved for this league.
    try:
        _reg_cap = (int(_pws) - 1) if _pws else int(regular_season_length())
    except (TypeError, ValueError):
        _reg_cap = 0
    # Live season only: archived seasons keep their historical
    # full-frame team_stats (pinned by the Batch-3 parity tests and
    # consumed by history surfaces as built at the time).
    if season != live_season:
        _reg_cap = 0
    _stats_frame = df_finalized
    _stats_last_week = last_week
    if _reg_cap and not df_finalized.empty and "week" in df_finalized.columns:
        _stats_frame = df_finalized[df_finalized["week"] <= _reg_cap].copy()
        _stats_last_week = min(last_week, _reg_cap)
    team_stats = finalize_team_stats(
        _stats_frame, owner_avatar, matchups_by_week, users, _stats_last_week,
        regular_season_weeks=(_reg_cap or None),
        median_match=median_match_enabled(_bt_settings),
    )

    return df_weekly, team_stats, roster_map


def _compute_team_records(df: pd.DataFrame, *, median_match: bool = False) -> pd.DataFrame:
    wins = defaultdict(int)
    losses = defaultdict(int)
    ties = defaultdict(int)
    games_played = defaultdict(int)

    for (_, _mid), group in df.groupby(["week", "matchup_id"]):
        matchups = list(group.to_dict("records"))
        if len(matchups) != 2:
            continue
        team1, team2 = matchups
        owner1, owner2 = team1["owner"], team2["owner"]
        points1 = float(team1.get("points", 0.0))
        points2 = float(team2.get("points", 0.0))

        games_played[owner1] += 1
        games_played[owner2] += 1

        if points1 > points2:
            wins[owner1] += 1
            losses[owner2] += 1
        elif points2 > points1:
            wins[owner2] += 1
            losses[owner1] += 1
        else:
            ties[owner1] += 1
            ties[owner2] += 1

    if median_match:
        # League-average-match leagues play an extra game each week against
        # the league median; Sleeper's official record includes it.
        from utils.standings import median_game_outcomes
        for _mo in median_game_outcomes(df):
            _owner = _mo.get("owner")
            if _owner is None:
                continue
            games_played[_owner] += 1
            _outcome = _mo.get("outcome")
            if _outcome == "W":
                wins[_owner] += 1
            elif _outcome == "L":
                losses[_owner] += 1
            else:
                ties[_owner] += 1

    results = []
    owners = sorted(set(df["owner"])) if "owner" in df.columns else []
    for owner in owners:
        w = wins[owner]
        l = losses[owner]
        t = ties[owner]
        g = games_played[owner]
        results.append(
            {
                "owner": owner,
                "Wins": w,
                "Losses": l,
                "Ties": t,
                "G": g,
                "Win%": (w + 0.5 * t) / g if g else 0.0,
            }
        )
    # Always return the expected schema so downstream merges on "owner" work even
    # in the preseason when there are no games played yet (empty results).
    return pd.DataFrame(results, columns=["owner", "Wins", "Losses", "Ties", "G", "Win%"])


def _aggregate_team_stats(df_weekly: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    stats = (
        df_weekly.groupby("owner")
        .agg(
            PF=("points", "sum"),
            PA=("points_against", "sum"),
            AVG=("points", "mean"),
            MAX=("points", "max"),
            MIN=("points", "min"),
            STD=("points", "std"),
        )
        .reset_index()
    )

    team_stats = stats.merge(records, on="owner", how="left")

    # Owners with no games yet (preseason) come through the left-merge as NaN.
    for _col in ("Wins", "Losses", "Ties", "G"):
        if _col in team_stats.columns:
            team_stats[_col] = team_stats[_col].fillna(0)

    team_stats["Record"] = team_stats[["Wins", "Losses", "Ties"]].apply(
        lambda r: f"{int(r.Wins)}-{int(r.Losses)}"
                  + (f"-{int(r.Ties)}" if r.Ties else ""),
        axis=1,
    ) if not team_stats.empty else pd.Series(dtype=str)

    return team_stats


def build_matchups_by_week(league_id, weeks, roster_map, players_map, season, platform, raw_by_week=None, league_settings=None):
    week_list = list(weeks)

    # Capture the league settings HERE, in the calling thread, and hand
    # them to every worker: the pool threads have no Flask app context
    # and an empty thread-local league state, so the preview's ambient
    # settings read returns {} there and its playoff (bracket) pairing
    # never fires -- playoff weeks fall back to raw matchup_id pairing.
    # An explicit league_settings (the ctx paths: ensure_weekly_bits and
    # the refresh section carry the league's own settings on the ctx)
    # wins over the ambient capture, which on the dashboard path reads
    # {} because nothing in that request thread synced the globals.
    if league_settings is not None:
        _league_settings = league_settings
    else:
        try:
            from dashboard_services.api import get_league_settings
            _league_settings = get_league_settings() or {}
        except Exception:
            _league_settings = {}

    def _fetch(w: int) -> tuple[int, list]:
        try:
            if raw_by_week is not None and w in raw_by_week:
                return w, build_matchup_preview(
                    league_id=league_id,
                    week=w,
                    roster_map=roster_map,
                    players_map=players_map,
                    season=season,
                    platform=platform,
                    raw_matchups=raw_by_week[w],
                    league_settings=_league_settings,
                ) or []
            return w, build_matchup_preview(
                league_id=league_id,
                week=w,
                roster_map=roster_map,
                players_map=players_map,
                season=season,
                platform=platform,
                league_settings=_league_settings,
            ) or []
        except Exception:
            return w, []

    by_week: dict[int, list] = {}
    with ThreadPoolExecutor(max_workers=min(len(week_list), 8)) as pool:
        for w, matchups in pool.map(_fetch, week_list):
            by_week[w] = matchups
    return by_week


def _weekly_results_from_df(df_weekly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (_, mid), g in df_weekly.groupby(["week", "matchup_id"]):
        g = g.sort_values("roster_id")
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        pa, pb = float(a.get("points", 0.0)), float(b.get("points", 0.0))
        if pa > pb:
            rows.append({"owner": a["owner"], "week": int(a["week"]), "result": "W"})
            rows.append({"owner": b["owner"], "week": int(b["week"]), "result": "L"})
        elif pb > pa:
            rows.append({"owner": b["owner"], "week": int(b["week"]), "result": "W"})
            rows.append({"owner": a["owner"], "week": int(a["week"]), "result": "L"})
        else:
            rows.append({"owner": a["owner"], "week": int(a["week"]), "result": "T"})
            rows.append({"owner": b["owner"], "week": int(b["week"]), "result": "T"})
    return pd.DataFrame(rows)


def _current_streak(series_results: list[str]) -> tuple[str, int]:
    if not series_results:
        return ("", 0)
    last = series_results[-1]
    n = 1
    for r in reversed(series_results[:-1]):
        if r == last:
            n += 1
        else:
            break
    return (last, n)


def compute_streaks(df_weekly: pd.DataFrame) -> pd.DataFrame:
    res = _weekly_results_from_df(df_weekly)
    if res.empty:
        return pd.DataFrame(columns=["owner", "StreakType", "StreakLen", "Streak"])

    out = []
    for owner, g in res.sort_values("week").groupby("owner"):
        typ, length = _current_streak(g["result"].tolist())
        label = f"{typ}{length}" if typ and length else ""
        out.append(
            {"owner": owner, "StreakType": typ, "StreakLen": int(length), "Streak": label}
        )
    return pd.DataFrame(out)


# Short-TTL cache for the per-week transaction scan. Callers such as the
# player modal's league-trades/acquisition endpoints walk every season in a
# league's history chain, re-fetching the same weeks on every modal open;
# transactions for a league-week change rarely, so reuse them briefly.
# Partial results (any week failed) are never cached, so a transient
# provider error retries on the next call instead of sticking.
_TX_BY_WEEK_CACHE: dict = {}  # (platform, league_id, season, weeks) -> (ts, results)
_TX_BY_WEEK_TTL = 300.0
_TX_BY_WEEK_MAX = 256
_TX_BY_WEEK_LOCK = threading.Lock()


def get_transactions_by_week(
        league_id: str,
        season_weeks: list[int],
        platform: str = "sleeper",
        season: int = 0,
) -> dict[int, list[dict]]:
    weeks = list(season_weeks)
    cache_key = (str(platform), str(league_id), int(season), tuple(weeks))
    with _TX_BY_WEEK_LOCK:
        hit = _TX_BY_WEEK_CACHE.get(cache_key)
        if hit and time.time() - hit[0] < _TX_BY_WEEK_TTL:
            return {w: list(txns) for w, txns in hit[1].items()}

    results: dict[int, list[dict]] = {}

    def _fetch(w: int):
        tx = platform_get_transactions(platform=platform, league_id=league_id, week=w, season=season)
        return w, tx if isinstance(tx, list) else []

    failures: list[tuple[int, Exception]] = []
    with ThreadPoolExecutor(max_workers=min(len(weeks), 8)) as pool:
        futures = {pool.submit(_fetch, w): w for w in weeks}
        for fut in as_completed(futures):
            w = futures[fut]
            try:
                week, tx = fut.result()
                results[week] = tx
            except Exception as e:
                failures.append((w, e))
                results[w] = []

    if failures:
        logger.warning(
            "[transactions] %s week(s) failed for league %s: %s",
            len(failures), league_id, failures[0][1],
        )
    else:
        with _TX_BY_WEEK_LOCK:
            _TX_BY_WEEK_CACHE[cache_key] = (
                time.time(), {w: list(txns) for w, txns in results.items()})
            if len(_TX_BY_WEEK_CACHE) > _TX_BY_WEEK_MAX:
                oldest = min(_TX_BY_WEEK_CACHE, key=lambda k: _TX_BY_WEEK_CACHE[k][0])
                del _TX_BY_WEEK_CACHE[oldest]
    return results


def _activity_sweep_weeks(season) -> list[int]:
    """Weeks worth sweeping for transactions in build_week_activity.

    Weeks beyond the current NFL week cannot contain transactions yet, so
    during a plain in-season week only weeks 1..current_week are swept.
    Anything ambiguous keeps the full 1..18 sweep -- never drop a week that
    could hold transactions:

    - the state is stale (last-known-good fallback) or calendar-classified
      rather than provider-reported,
    - the league's season is not the live NFL season,
    - the phase is anything but "regular" (pre / post / off),
    - the week is outside 1..18, or the state cannot be read at all.
    """
    full = list(range(1, 19))
    try:
        target_season = int(season or 0)
    except (TypeError, ValueError):
        return full
    try:
        state = get_nfl_state() or {}
        freshness = state.get("freshness") or {}
        if freshness.get("stale") or freshness.get("classification") != "live":
            return full
        state_season = int(state.get("season") or 0)
        season_type = (state.get("season_type") or "").lower()
        week = int(state.get("week") or 0)
    except Exception:
        return full
    if state_season == target_season and season_type == "regular" and 1 <= week <= 18:
        return list(range(1, week + 1))
    return full


# Serious injury designations worth showing in the activity feed.
# Mirrors utils.lineup_issues.SERIOUS_INJURY_STATUSES (kept local to avoid
# a heavy import in this module).
_INJURY_FEED_STATUSES = {"OUT", "DOUBTFUL", "IR", "PUP", "SUS", "SUSP", "NA", "NFI"}


def _append_injury_rows(rows: list, injury_df, roster_name: dict, season) -> None:
    """Append 'injury' rows to the activity list from a build_injury_report
    DataFrame. Only players with serious designations are included. Each row
    is dated by the report's Last Updated timestamp and assigned to the
    current NFL week (the report is a live snapshot)."""
    try:
        records = injury_df.to_dict("records")
    except Exception:
        return
    if not records:
        return

    # Current NFL week for week assignment (snapshot reads as this week's news)
    try:
        state = get_nfl_state() or {}
        cur_week = int(state.get("week") or 0)
        cur_season = int(state.get("season") or 0)
    except Exception:
        cur_week, cur_season = 0, 0
    try:
        season_int = int(season)
    except Exception:
        season_int = 0
    if not cur_week or (cur_season and season_int and cur_season != season_int):
        return

    for rec in records:
        if not isinstance(rec, dict):
            continue
        rid = str(rec.get("RosterID") or "")
        if not rid:
            continue  # free agents are not league news here
        status = str(rec.get("Injury") or rec.get("Status") or "").strip().upper()
        if status not in _INJURY_FEED_STATUSES:
            continue

        # Timestamp from Last Updated (may be datetime or NaT)
        ts = rec.get("Last Updated")
        try:
            ts_dt = pd.to_datetime(ts, utc=True)
            if pd.isna(ts_dt):
                continue
            ts_dt = ts_dt.to_pydatetime()
        except Exception:
            continue

        def _clean(v) -> str:
            s = str(v or "").strip()
            return "" if s.lower() == "nan" else s

        pid = str(rec.get("PlayerID") or "")
        rows.append(
            {
                "kind": "injury",
                "week": cur_week,
                "ts": ts_dt,
                "data": {
                    "player": {
                        "name": _clean(rec.get("Player")) or "Unknown player",
                        "pos": _clean(rec.get("Pos")),
                        "team": _clean(rec.get("NFL")),
                        "pid": pid,
                    },
                    "status": status,
                    "body": _clean(rec.get("Body")),
                    "rid": rid,
                    "team_name": roster_name.get(rid, f"Roster {rid}"),
                },
            }
        )


def build_week_activity(
        league_id: str,
        platform,
        season,
        players_map: Optional[Dict[str, Dict[str, str]]] = None,
        users: Optional[list[dict]] = None,
        rosters: Optional[list[dict]] = None,
        injury_df=None,
        weeks=None,
) -> pd.DataFrame:
    """
    Builds a season-long activity table with:
        kind: 'trade' | 'waiver' | 'injury'
        week: int
        ts: datetime (UTC)
        data: structured payload for HTML
    Optimized to minimize repeated lookups and work.

    injury_df (optional): DataFrame from build_injury_report. When provided,
    players with serious injury designations (Out/Doubtful/IR/etc.) are added
    as 'injury' rows dated by their Last Updated timestamp, assigned to the
    current NFL week (the report is a live snapshot, so injuries only read
    as news for the current week).
    """

    # Sweep only weeks that can contain transactions (see _activity_sweep_weeks).
    # An explicit weeks list (e.g. the all-time history build, which needs
    # week 0 for offseason trades) overrides the default sweep verbatim.
    season_weeks = list(weeks) if weeks is not None else _activity_sweep_weeks(season)

    try:
        roster_name, roster_avatar = build_roster_display_maps(
            league_id, platform, season, users=users, rosters=rosters,
        )
    except Exception as e:
        logger.warning("[build_week_activity] roster display maps failed: %s", e)
        return pd.DataFrame(columns=["kind", "week", "ts", "data"])
    tx_by_week = get_transactions_by_week(league_id, season_weeks, platform=platform, season=int(season)) or {}
    rows: list[dict] = []

    # Fast path: no transactions at all
    if not tx_by_week:
        return pd.DataFrame(columns=["kind", "week", "ts", "data"])

    players_map = players_map or {}
    pmap_get = players_map.get
    rows_append = rows.append

    # Memoize pinfo per player id so we don't rebuild dicts repeatedly
    pinfo_cache: Dict[str, Dict[str, Any]] = {}

    def pinfo(pid: str) -> dict[str, Any]:
        pid_str = str(pid)
        cached = pinfo_cache.get(pid_str)
        if cached is not None:
            return cached

        p = pmap_get(pid_str) or {}
        gp = p.get
        info = {
            "name": gp("name", pid_str),
            "pos": gp("pos", ""),
            "team": gp("team", "FA"),
            "age": gp("age", None),
            "pid": pid_str,
        }
        pinfo_cache[pid_str] = info
        return info

    # Iterate only over weeks that actually have transactions
    for week, txs in tx_by_week.items():
        if not txs:
            continue

        for t in txs:
            ttype = t.get("type")

            # Skip failed transactions (e.g. outbid waiver claims). Sleeper
            # marks unsuccessful waiver claims with status "failed"; only
            # "complete" (or absent status) means the add actually happened.
            if str(t.get("status") or "").lower() == "failed":
                continue

            # Compute timestamp once, cheaply
            ts_raw = t.get("status_updated") or t.get("created")
            if ts_raw:
                ts = datetime.fromtimestamp(ts_raw / 1000.0, tz=timezone.utc)
            else:
                ts = None

            # ---------- WAIVERS ----------
            if ttype in ("waiver", "waiver_add", "free_agent"):
                # Handle Sleeper's free_agent format
                if ttype == "free_agent":
                    adds = t.get("adds")
                    # Only process actual waiver adds, not drops
                    if not isinstance(adds, dict) or not adds:
                        continue

                    by_rid: dict[str, list[dict]] = defaultdict(list)
                    for pid, rid in adds.items():
                        by_rid[str(rid)].append(pinfo(pid))
                else:
                    # Original format for other platforms
                    adds = t.get("adds")
                    if not isinstance(adds, dict) or not adds:
                        continue

                    by_rid: dict[str, list[dict]] = defaultdict(list)
                    for pid, rid in adds.items():
                        by_rid[str(rid)].append(pinfo(pid))

                for rid, players in by_rid.items():
                    rows_append(
                        {
                            "kind": "waiver",
                            "week": week,
                            "ts": ts,
                            "data": {
                                "rid": rid,
                                "name": roster_name.get(rid, f"Roster {rid}"),
                                "avatar": roster_avatar.get(rid),
                                "adds": players,
                            },
                        }
                    )
                continue

            # ---------- TRADES ----------
            if ttype == "trade":
                adds = t.get("adds") or {}
                drops = t.get("drops") or {}
                draft_picks = t.get("draft_picks") or []

                # If absolutely nothing happened, skip
                if not adds and not drops and not draft_picks:
                    continue

                # Collect all team IDs involved in this trade
                base_rosters = set(map(str, t.get("roster_ids") or []))
                rec_teams = {str(v) for v in adds.values()} if adds else set()
                send_teams = {str(v) for v in drops.values()} if drops else set()

                team_ids = base_rosters | rec_teams | send_teams
                if not team_ids:
                    continue

                team_objs = []
                team_objs_append = team_objs.append

                for rid in sorted(team_ids):
                    gets = [pinfo(pid) for pid, to_rid in adds.items() if str(to_rid) == rid] if adds else []
                    sends = [pinfo(pid) for pid, from_rid in drops.items() if str(from_rid) == rid] if drops else []

                    try:
                        rid_int = int(rid)
                    except Exception:
                        rid_int = None

                    team_objs_append(
                        {
                            "rid": rid,
                            "roster_id": rid_int,
                            "name": roster_name.get(rid, f"Roster {rid}"),
                            "avatar": roster_avatar.get(rid),
                            "gets": gets,
                            "sends": sends,
                        }
                    )

                rows_append(
                    {
                        "kind": "trade",
                        "week": week,
                        "ts": ts,
                        "data": {
                            "teams": team_objs,
                            "draft_picks": draft_picks,
                        },
                    }
                )

    # ---------- INJURIES ----------
    # Append serious injury designations from the live injury report.
    # The report is a current snapshot, so injuries are assigned to the
    # current NFL week and only read as news there.
    if injury_df is not None:
        try:
            _append_injury_rows(rows, injury_df, roster_name, season)
        except Exception as e:
            logger.warning("[build_week_activity] injury rows failed: %s", e)

    if not rows:
        return pd.DataFrame(columns=["kind", "week", "ts", "data"])

    df = pd.DataFrame(rows)

    # ts is already datetime, but this makes us robust if any None snuck in
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    df = df.sort_values("ts", ascending=False).reset_index(drop=True)
    return df


def compute_week_opponents(matchups_week: Iterable[Dict[str, Any]]) -> List[Tuple[Any, Any]]:
    if isinstance(matchups_week, dict):
        matchups_week = [matchups_week]

    pairs: List[Tuple[Any, Any]] = []
    matchups_list = list(matchups_week)

    new_shape = any(("left" in m and "right" in m) for m in matchups_list)

    if new_shape:
        for m in matchups_list:
            if "left" not in m or "right" not in m:
                continue
            L = m["left"] or {}
            R = m["right"] or {}
            # Prefer owner display name -- team_strength / standings are keyed by it.
            a = L.get("name") or L.get("username") or L.get("roster_id")
            b = R.get("name") or R.get("username") or R.get("roster_id")
            if a is not None and b is not None:
                pairs.append((a, b))
        return pairs

    by_id: Dict[Any, List[Any]] = {}
    for m in matchups_list:
        mid = m.get("matchup_id")
        rid = m.get("roster_id")
        if mid is None or rid is None:
            continue
        by_id.setdefault(mid, []).append(rid)

    for rids in by_id.values():
        if len(rids) == 2:
            pairs.append((rids[0], rids[1]))

    return pairs


def owner_pairs_from_weekly(df: pd.DataFrame) -> List[Tuple[int, str, str]]:
    """(week, owner_a, owner_b) for each head-to-head in a weekly scores frame.

    Uses the same owner keys as team_stats, so past SOS does not depend on
    matchup preview identity fields matching.
    """
    if df is None or getattr(df, "empty", True):
        return []
    if "owner" not in df.columns or "week" not in df.columns:
        return []

    pairs: List[Tuple[int, str, str]] = []

    def _unique_owners(values) -> List[str]:
        seen: List[str] = []
        for raw in values:
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                continue
            owner = str(raw)
            if owner and owner not in seen:
                seen.append(owner)
        return seen

    if "matchup_id" in df.columns:
        for (week, _mid), grp in df.groupby(["week", "matchup_id"], sort=False):
            owners = _unique_owners(grp["owner"].tolist())
            if len(owners) != 2:
                continue
            try:
                w = int(week)
            except (TypeError, ValueError):
                continue
            pairs.append((w, owners[0], owners[1]))
        return pairs

    if "opponent" in df.columns:
        seen_keys: set[tuple] = set()
        for _, row in df.iterrows():
            owners = _unique_owners([row.get("owner"), row.get("opponent")])
            if len(owners) != 2:
                continue
            try:
                w = int(row["week"])
            except (TypeError, ValueError):
                continue
            key = (w, tuple(sorted(owners)))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            pairs.append((w, owners[0], owners[1]))
    return pairs


def _z_series(series) -> pd.Series:
    """Population z-scores; all zeros when the series has no spread."""
    s = pd.Series(series, dtype="float64")
    if not len(s):
        return s
    mu = float(s.mean())
    sd = float(s.std(ddof=0))
    if not np.isfinite(mu) or not np.isfinite(sd) or sd == 0:
        return pd.Series(0.0, index=s.index)
    return (s - mu) / sd


def all_play_pct_by_owner(df_finalized: pd.DataFrame) -> Dict[str, float]:
    """Season all-play win rate per owner from finalized weekly rows.

    For each week an owner earns the fraction of the *other* teams it
    outscored that week (ties count half), averaged over its weeks. Unlike
    head-to-head Win%, no single opponent can move this much: the game
    against any one team is one of (n-1) comparisons per week, so a team's
    SOS rating no longer drops just because it beat the team rating it.
    """
    if df_finalized is None or getattr(df_finalized, "empty", True):
        return {}
    if not {"owner", "week", "points"}.issubset(df_finalized.columns):
        return {}
    try:
        weekly = (
            df_finalized.groupby(["week", "owner"])["points"]
            .sum()
            .reset_index()
        )
    except Exception:
        return {}
    totals: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for _week, grp in weekly.groupby("week"):
        pts = {
            str(owner): float(points)
            for owner, points in zip(grp["owner"], grp["points"])
            if owner is not None
        }
        if len(pts) < 2:
            continue
        for owner, mine in pts.items():
            others = [p for o, p in pts.items() if o != owner]
            if not others:
                continue
            score = sum(1.0 if mine > p else 0.5 if mine == p else 0.0 for p in others)
            totals[owner] = totals.get(owner, 0.0) + score / len(others)
            counts[owner] = counts.get(owner, 0) + 1
    return {
        owner: totals[owner] / counts[owner]
        for owner in totals
        if counts.get(owner)
    }


def build_team_strength(
        team_stats: pd.DataFrame,
        all_play_pct: Optional[Dict[str, float]] = None,
) -> dict[str, float]:
    """Opponent strength weights for SOS, as z-score blends.

    Strength is season scoring (AVG) blended 50/50 with all-play win rate
    when the caller supplies it, falling back to head-to-head Win% only
    when all-play is unavailable. Z-scores (not min-max) so one extreme
    team does not compress everyone else's spacing. More stable than
    PowerScore, which already mixes Last3 recency and would make schedule
    difficulty chase hot/cold streaks. The values are only ever compared
    inside ``compute_sos_by_team``, which centers them per team, so their
    absolute scale carries no meaning of its own.
    """
    if team_stats is None or getattr(team_stats, "empty", True):
        return {}
    if "owner" not in team_stats.columns:
        return {}

    owners = [
        None if (o is None or (isinstance(o, float) and np.isnan(o))) else str(o)
        for o in team_stats["owner"].tolist()
    ]

    parts: List[pd.Series] = []
    weights: List[float] = []
    if "AVG" in team_stats.columns:
        parts.append(_z_series(team_stats["AVG"].fillna(0.0)))
        weights.append(0.5)
    record = None
    if all_play_pct:
        aligned = [all_play_pct.get(o) if o is not None else None for o in owners]
        if any(v is not None for v in aligned):
            record = pd.Series(
                [float(v) if v is not None else np.nan for v in aligned],
                index=team_stats.index,
                dtype="float64",
            )
            record = record.fillna(record.mean())
    if record is not None:
        parts.append(_z_series(record))
        weights.append(0.5)
    elif "Win%" in team_stats.columns:
        parts.append(_z_series(team_stats["Win%"].fillna(0.0)))
        weights.append(0.5)
    if not parts and "PowerScore" in team_stats.columns:
        parts.append(_z_series(team_stats["PowerScore"].astype(float)))
        weights.append(1.0)
    if not parts:
        parts.append(pd.Series(0.0, index=team_stats.index))
        weights.append(1.0)

    wsum = sum(weights) or 1.0
    blended = sum(w * p for w, p in zip(weights, parts)) / wsum

    strength_by_owner: dict[str, float] = {}
    for idx, owner in zip(team_stats.index, owners):
        if owner is None:
            continue
        strength_by_owner[owner] = float(blended.loc[idx])
    return strength_by_owner


def _sos_alias_map(
        team_strength: Dict[str, float],
        users: Any,
        all_matchups: Optional[Dict[int, List[dict]]] = None,
) -> Dict[str, str]:
    """Map roster_id / username / display_name / team_name → owner key."""
    aliases: Dict[str, str] = {}
    owner_set = set(team_strength)
    owner_lower = {str(o).lower(): o for o in owner_set}

    def _bind(alias: Any, owner: str) -> None:
        if alias is None or owner not in owner_set:
            return
        key = str(alias).strip()
        if not key:
            return
        aliases[key] = owner
        aliases[key.lower()] = owner

    for owner in owner_set:
        _bind(owner, owner)

    for week_ms in (all_matchups or {}).values():
        if isinstance(week_ms, dict):
            week_ms = [week_ms]
        for m in week_ms or []:
            if not isinstance(m, dict):
                continue
            for side in ("left", "right"):
                team = m.get(side) or {}
                name = team.get("name")
                owner = name if name in owner_set else owner_lower.get(str(name or "").lower())
                if not owner:
                    continue
                _bind(team.get("roster_id"), owner)
                _bind(team.get("username"), owner)
                _bind(name, owner)

    if isinstance(users, dict):
        user_iter = users.values()
    else:
        user_iter = users or []
    for u in user_iter:
        if not isinstance(u, dict):
            continue
        team_name = (u.get("metadata") or {}).get("team_name") or u.get("display_name")
        owner = None
        for cand in (team_name, u.get("display_name"), u.get("username")):
            if cand in owner_set:
                owner = cand
                break
            if cand is not None:
                owner = owner_lower.get(str(cand).lower())
                if owner:
                    break
        if not owner:
            continue
        _bind(u.get("display_name"), owner)
        _bind(u.get("username"), owner)
        _bind(team_name, owner)

    return aliases


def _sos_accumulate(
        out: dict,
        team_strength: Dict[str, float],
        a: Optional[str],
        b: Optional[str],
        bucket: str,
) -> None:
    if not a or not b or a == b or a not in out or b not in out:
        return
    out[a][f"{bucket}_sos"] += team_strength[b]
    out[a][f"{bucket}_cnt"] += 1
    out[b][f"{bucket}_sos"] += team_strength[a]
    out[b][f"{bucket}_cnt"] += 1


def _sos_centered_index(
        out: dict,
        bucket: str,
        strength: Dict[str, float],
) -> None:
    """Turn accumulated opponent-strength sums into a centered SOS index.

    A team's raw opponent average is compared against the average strength
    of every *other* team -- the draw it would expect given it can never
    play itself. Without that centering the strongest team always reads
    "easy" (it removed the #1 opponent from its own pool) and the weakest
    always reads "hard", even in a perfectly balanced round robin. The
    advantage is then scaled by the standard deviation of an equally sized
    random draw (strength sigma / sqrt(games)), so near-even schedules
    stay near 100 instead of being stretched to fill a fixed spread, and
    the z is capped at +/-3 (index 70-130).
    """
    vals = [float(v) for v in strength.values()]
    n_teams = len(vals)
    total = sum(vals)
    if n_teams >= 2:
        mu = total / n_teams
        sigma = (sum((v - mu) ** 2 for v in vals) / n_teams) ** 0.5
    else:
        sigma = 0.0
    for owner, v in out.items():
        cnt = int(v.get(f"{bucket}_cnt") or 0)
        key = f"{bucket}_sos"
        if not cnt:
            v[key] = 0.0
            continue
        raw = float(v[key]) / cnt
        if n_teams < 2 or sigma <= 0:
            v[key] = 100.0
            continue
        expected = (total - float(strength.get(owner, 0.0))) / (n_teams - 1)
        advantage = raw - expected
        draw_sd = sigma / (cnt ** 0.5)
        z = advantage / draw_sd if draw_sd > 0 else 0.0
        z = max(-3.0, min(3.0, z))
        v[key] = 100.0 + 10.0 * z


def compute_sos_by_team(
        all_matchups: Dict[int, List[dict]],
        team_strength: Dict[str, float],
        weeks_past: int,
        users: Any = None,
        regular_season_weeks: int = 14,
        past_pairs: Optional[Iterable[tuple]] = None,
        future_strength: Optional[Dict[str, float]] = None,
) -> Dict[str, dict]:
    """Past / rest-of-season SOS, centered per team and indexed to 100.

    100 = the schedule a team would expect to draw given it can never play
    itself; higher = a tougher draw than that expectation (see
    ``_sos_centered_index``). Regular-season only: playoff weeks in
    ``all_matchups`` are ignored. ``past_pairs`` (from weekly scores) is the
    preferred source for games already played because those rows share owner
    keys with ``team_strength``. ``future_strength`` optionally rates
    remaining opponents on a forward-looking strength (e.g. recency-tilted
    scoring) instead of the season strength used for past opponents; the
    rest-of-season index is centered and scaled on that same future map.
    """
    out: dict[str, dict[str, Any]] = {
        str(owner): {"past_sos": 0.0, "past_cnt": 0, "ros_sos": 0.0, "ros_cnt": 0}
        for owner in team_strength
    }
    strength = {str(k): float(v) for k, v in team_strength.items()}
    ros_strength = dict(strength)
    if future_strength:
        ros_strength.update({str(k): float(v) for k, v in future_strength.items()})
    aliases = _sos_alias_map(strength, users, all_matchups)

    def _resolve(token: Any) -> Optional[str]:
        if token is None:
            return None
        key = str(token)
        if key in aliases:
            return aliases[key]
        return aliases.get(key.lower())

    try:
        past_end = min(max(0, int(weeks_past)), int(regular_season_weeks))
        ros_end = int(regular_season_weeks)
    except (TypeError, ValueError):
        past_end, ros_end = 0, 14

    used_past_pairs = False
    if past_pairs is not None:
        for item in past_pairs:
            if item is None:
                continue
            week = None
            if len(item) >= 3:
                week, a_raw, b_raw = item[0], item[1], item[2]
            elif len(item) == 2:
                a_raw, b_raw = item
            else:
                continue
            if week is not None:
                try:
                    w = int(week)
                except (TypeError, ValueError):
                    continue
                if w < 1 or w > past_end:
                    continue
            a, b = _resolve(a_raw), _resolve(b_raw)
            _sos_accumulate(out, strength, a, b, "past")
            used_past_pairs = True

    if not used_past_pairs:
        for w in range(1, past_end + 1):
            for a_raw, b_raw in compute_week_opponents((all_matchups or {}).get(w, [])):
                _sos_accumulate(out, strength, _resolve(a_raw), _resolve(b_raw), "past")

    matchups = all_matchups or {}
    for w in range(past_end + 1, ros_end + 1):
        for a_raw, b_raw in compute_week_opponents(matchups.get(w, [])):
            _sos_accumulate(out, ros_strength, _resolve(a_raw), _resolve(b_raw), "ros")

    _sos_centered_index(out, "past", strength)
    _sos_centered_index(out, "ros", ros_strength)

    return out


def _matchup_field(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(key, default)
    return getattr(row, key, default)


SOS_PROJECTION_PRIOR_GAMES = 4.0


def _positive_proj_map(raw: Optional[Dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, val in (raw or {}).items():
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        if num > 0:
            out[str(key)] = num
    return out


def sos_shrink_avg(
        actual: float,
        games: int,
        projected: Optional[float],
        prior_games: float = SOS_PROJECTION_PRIOR_GAMES,
) -> float:
    """Blend actual PPG toward a preseason projection as a virtual sample.

    ``prior_games=4`` matches the live-ranking early-season window: week 0 is
    pure projection, week 4 is 50/50, and later weeks keep fading the prior.
    """
    try:
        proj = float(projected) if projected is not None else 0.0
    except (TypeError, ValueError):
        proj = 0.0
    n = max(0, int(games or 0))
    if proj <= 0:
        return float(actual or 0.0)
    try:
        prior = float(prior_games)
    except (TypeError, ValueError):
        prior = SOS_PROJECTION_PRIOR_GAMES
    if prior <= 0:
        return float(actual or 0.0) if n else proj
    return (prior * proj + n * float(actual or 0.0)) / (prior + n)


def sos_shrink_win_pct(
        wins: float,
        losses: float,
        ties: float,
        *,
        has_projection: bool,
        prior_games: float = SOS_PROJECTION_PRIOR_GAMES,
) -> float:
    """Shrink win rate toward .500 when a preseason projection is in play."""
    decided = float(wins or 0.0) + float(losses or 0.0) + float(ties or 0.0)
    actual = ((float(wins or 0.0) + 0.5 * float(ties or 0.0)) / decided) if decided else 0.0
    if not has_projection:
        return actual
    try:
        prior = float(prior_games)
    except (TypeError, ValueError):
        prior = SOS_PROJECTION_PRIOR_GAMES
    if prior <= 0:
        return actual if decided else 0.5
    return (prior * 0.5 + float(wins or 0.0) + 0.5 * float(ties or 0.0)) / (prior + decided)


def remaining_schedule_strength(
        rosters: Iterable[dict],
        matchups_by_week: Dict[int, List[Any]],
        current_week: int,
        regular_season_weeks: int,
        roster_names: Optional[Dict[str, str]] = None,
        projected_avg_by_rid: Optional[Dict[str, float]] = None,
) -> tuple[list[dict], str]:
    """Teams-page remaining-schedule rows using standings SOS Future.

    Opponent weights are the standings strength blend (scoring average
    with all-play win rate), centered per team so 100 is the remaining
    draw a team would expect given it cannot play itself. Playoff weeks
    are ignored via ``regular_season_weeks``. Projected starter PPG (when
    provided) is a 4-game prior that fades as real results accumulate.
    Returns ``(rows, source)`` where source is ``actual``, ``projected``,
    ``blended``, or ``even``.
    """
    names = roster_names or {}
    roster_list = [r for r in (rosters or []) if isinstance(r, dict)]
    rids = [str(r.get("roster_id") or "") for r in roster_list]
    rids = [rid for rid in rids if rid]

    weekly_pts: dict[str, list[float]] = {rid: [] for rid in rids}
    wins = {rid: 0.0 for rid in rids}
    losses = {rid: 0.0 for rid in rids}
    ties = {rid: 0.0 for rid in rids}
    ap_sum = {rid: 0.0 for rid in rids}
    ap_cnt = {rid: 0 for rid in rids}

    try:
        past_end = min(max(0, int(current_week)), int(regular_season_weeks))
    except (TypeError, ValueError):
        past_end = 0

    for w in range(1, past_end + 1):
        week_ms = matchups_by_week.get(w) or []
        pts_by_rid: dict[str, float] = {}
        by_mid: dict[Any, list[str]] = {}
        for m in week_ms:
            rid = str(_matchup_field(m, "roster_id") or "")
            if not rid:
                continue
            pts = float(_matchup_field(m, "points") or 0.0)
            pts_by_rid[rid] = pts
            mid = _matchup_field(m, "matchup_id")
            if mid is not None:
                by_mid.setdefault(mid, []).append(rid)
        if len(pts_by_rid) >= 2 and any(p > 0.0 for p in pts_by_rid.values()):
            for rid, mine in pts_by_rid.items():
                if rid not in ap_sum:
                    continue
                others = [p for o, p in pts_by_rid.items() if o != rid]
                if not others:
                    continue
                ap_sum[rid] += sum(
                    1.0 if mine > p else 0.5 if mine == p else 0.0 for p in others
                ) / len(others)
                ap_cnt[rid] += 1
        for pair in by_mid.values():
            if len(pair) != 2:
                continue
            a, b = pair[0], pair[1]
            pa, pb = pts_by_rid.get(a, 0.0), pts_by_rid.get(b, 0.0)
            if pa == 0.0 and pb == 0.0:
                continue
            if a in weekly_pts:
                weekly_pts[a].append(pa)
            if b in weekly_pts:
                weekly_pts[b].append(pb)
            if pa > pb:
                if a in wins:
                    wins[a] += 1
                if b in losses:
                    losses[b] += 1
            elif pb > pa:
                if b in wins:
                    wins[b] += 1
                if a in losses:
                    losses[a] += 1
            else:
                if a in ties:
                    ties[a] += 1
                if b in ties:
                    ties[b] += 1

    proj = _positive_proj_map(projected_avg_by_rid)
    rows = []
    scored_teams = 0
    for rid in rids:
        pts_list = weekly_pts.get(rid) or []
        n = len(pts_list)
        actual_avg = (sum(pts_list) / n) if n else 0.0
        if n:
            scored_teams += 1
        projected = proj.get(rid)
        avg = sos_shrink_avg(actual_avg, n, projected)
        win_pct = sos_shrink_win_pct(
            wins[rid], losses[rid], ties[rid], has_projection=bool(proj),
        )
        rows.append({"owner": rid, "AVG": avg, "Win%": win_pct})

    if scored_teams == 0 and proj:
        source = "projected"
    elif scored_teams == 0:
        source = "even"
    elif proj:
        source = "blended"
    else:
        source = "actual"

    team_stats = pd.DataFrame(rows)
    all_play = {
        rid: ap_sum[rid] / ap_cnt[rid] for rid in rids if ap_cnt.get(rid)
    }
    strength = build_team_strength(team_stats, all_play_pct=all_play or None)
    sos = compute_sos_by_team(
        matchups_by_week,
        strength,
        weeks_past=past_end,
        users=[],
        regular_season_weeks=int(regular_season_weeks) if regular_season_weeks else 14,
    )
    avg_by_rid = {row["owner"]: row["AVG"] for row in rows}

    results = []
    for rid in rids:
        row = sos.get(rid) or {}
        results.append({
            "roster_id": rid,
            "team_name": names.get(rid, f"Roster {rid}"),
            "games_remaining": int(row.get("ros_cnt") or 0),
            "avg_opp_points": round(float(row.get("ros_sos") or 0.0), 2),
            "my_avg_points": round(float(avg_by_rid.get(rid) or 0.0), 2),
        })
    results.sort(key=lambda x: x["avg_opp_points"], reverse=True)
    return results, source


from collections import defaultdict


def playoff_round_week_spans(playoff_week_start, rounds, settings=None):
    """{round: (first_week, last_week)} for a playoff bracket's rounds.

    Round lengths come from the league's own settings, following the
    conventions data_building.simulate_playoff_bracket already uses:
    Sleeper playoff_round_type 2 = two weeks per round, 1 = a two-week
    final only (its other rounds stay one week); ESPN
    playoff_matchup_period_length 2 = two weeks per round. Settings
    carrying neither field (the Yahoo / Fleaflicker / MFL payloads)
    establish nothing about round length, so every round keeps the
    one-week span the bracket has always derived from
    playoff_week_start. Returns {} without a start week or rounds.
    """
    if not playoff_week_start or not rounds:
        return {}
    settings = settings or {}

    def _int(key):
        try:
            return int(settings.get(key))
        except (TypeError, ValueError):
            return None

    round_type = _int("playoff_round_type")
    per_round = 2 if (round_type == 2
                      or _int("playoff_matchup_period_length") == 2) else 1
    final_len = 2 if (per_round == 2 or round_type == 1) else 1
    ordered = sorted({int(r) for r in rounds if r is not None})
    spans: dict = {}
    wk = int(playoff_week_start)
    for i, r in enumerate(ordered):
        n = final_len if i == len(ordered) - 1 else per_round
        spans[r] = (wk, wk + n - 1)
        wk += n
    return spans


def playoff_round_for_week(playoff_week_start, rounds, settings, week):
    """Resolve a fantasy week to its playoff round via the span map.

    The shared week-to-round resolver for every surface that used to
    derive the round as ``rounds[week - playoff_week_start]`` (one week
    per round). Returns None when the week is not in a known round's
    span (pre-playoffs, or no span can be established); otherwise a
    dict with:

    - ``round``: the bracket round number containing ``week``
    - ``span``: (first_week, last_week) of that round
    - ``leg_index``: 0-based week index inside the span
    - ``is_final_leg``: True only in the round's last week -- the only
      week a result may settle
    - ``round_complete``: same condition, named for settlement gates

    Fail-closed: settings establishing no round length yield one-week
    spans, so one-week leagues resolve exactly as the old offset did.
    """
    try:
        wk = int(week)
    except (TypeError, ValueError):
        return None
    spans = playoff_round_week_spans(playoff_week_start, rounds, settings)
    for r in sorted(spans):
        first, last = spans[r]
        if first <= wk <= last:
            return {
                "round": r,
                "span": (first, last),
                "leg_index": wk - first,
                "is_final_leg": wk >= last,
                "round_complete": wk >= last,
            }
    return None


def week_is_mid_round_leg(playoff_week_start, rounds, settings, week):
    """True when ``week`` is a non-final leg of a multi-week round.

    Computed from playoff_round_week_spans: the week lies inside a
    round span whose end is after it. One-week rounds (the fail-closed
    default when settings establish no round length) are never
    mid-round, so regular leagues behave exactly as before. False
    when no span covers the week or spans cannot be derived.
    """
    try:
        wk = int(week)
    except (TypeError, ValueError):
        return False
    spans = playoff_round_week_spans(playoff_week_start, rounds, settings)
    for _r, span in (spans or {}).items():
        try:
            start, end = int(span[0]), int(span[1])
        except (TypeError, ValueError, IndexError):
            continue
        if start <= wk <= end:
            return wk < end
    return False


def playoff_bracket(
        winners_bracket,
        roster_name_map,
        roster_avatar_map,
        match_scores=None,
        seed_map=None,
        losers_bracket=None,
        losers_match_scores=None,
        team_meta=None,
        playoff_week_start=None,
        loser_advances=False,
        round_weeks=None,
        as_of_week=None,
        anim_week=None,
        show_placement=True,
):
    """Render the Playoff Picture bracket as a true tree.

    Round columns run left to right with 30px SVG connector columns between
    them (hairline elbows, vector-effect="non-scaling-stroke" so the 1.5px
    weight stays honest inside the vertically stretched SVG). Byes are a pill
    in the semifinal head, never a fake Round 1 match. Placement games (fed
    by loser links) render as a one-line strip under the tree. When a losers
    bracket is provided it renders as a second, dashed tree (Toilet Bowl).

    match_scores / losers_match_scores: {match_id: {"t1_score": float,
    "t2_score": float}} for the winners and losers trees respectively.
    Match ids are numbered per bracket, so the two maps must stay
    separate; a losers game whose id matches a winners game would
    otherwise render the winners score.
    team_meta: {roster_id: {"record": "5-1", "pf": 998.9}} for row sub-lines.
    playoff_week_start: first playoff week; round r shows
    start + (r - first round of that bracket).
    loser_advances: the losers bracket advances the LOSER of each match
    (Sleeper's toilet-bowl recording: its "w" is the points-loser who
    moves on). Slot labels then read "Loser of ..." on winner links and
    "Winner of ..." on loser links; the advancing team itself is still
    resolved from the recorded w/l fields.
    round_weeks: {round: (first_week, last_week)} when the league's
    rounds span known weeks (see playoff_round_week_spans). Round
    labels then show the span ("Weeks 15-16"), and with as_of_week (the
    latest week with results) a recorded winner only strikes/advances
    once its round is complete: mid-round of a two-week round nothing
    is decided yet, however the feed recorded it. Either argument
    missing keeps the recorded w/l fields as the only decision input,
    exactly as before. When both arguments are present and the feed
    recorded no w/l for a winners-tree match whose round is complete,
    the result is derived from that match's own final scores (both
    present, unequal) instead of leaving the game undecided forever;
    the losers tree never derives (it can be loser-advances).
    anim_week: the week a Recap / Weekly Wrapped surface is FOR, passed
    only by those two surfaces. It changes nothing about the static
    render (decided games still strike/advance exactly as above); it
    only adds the progression-animation hooks (see pb-anim in
    dashboard.css / app.js): data attributes on the matches that went
    final in that week, a hidden champion veil when the champion was
    decided in that week, and no champion card at all while no
    champion exists. Callers that pass no anim_week (History, the
    Standings tab) get byte-identical output.
    show_placement: the placement strip (3rd Place, 5th Place, ...)
    under each tree. Default True, the long-standing render; the
    Recap / Weekly Wrapped surfaces pass False -- Kaedon (2026-12-15)
    cut the placement games from those two surfaces only. History
    and every other caller keep the strip, byte-identical.
    """
    if not winners_bracket:
        return "<div class='po-empty'>No playoff bracket available.</div>"

    if anim_week is not None:
        try:
            anim_week = int(anim_week)
        except (TypeError, ValueError):
            anim_week = None
    # Set by the winners build_tree when the champion was decided in
    # the viewed week: the hidden champion veil markup for the wrap.
    anim_state: dict = {"champ_veil": ""}

    match_scores = match_scores or {}
    # Match ids are numbered per bracket (Sleeper's winners m=1 and
    # losers m=1 are different games), so the losers tree must read its
    # own score map: sharing the winners map stamped the winners
    # scores onto the same-numbered Toilet Bowl games.
    losers_match_scores = losers_match_scores or {}
    seed_map = seed_map or {}
    team_meta = team_meta or {}

    # --- display-seed normalization -----------------------------------
    # A platform-supplied bracket decides the FIELD (who is in), but the
    # caller's seed_map numbers teams by the site's standings order over
    # the whole league. When the platform's field disagrees with that
    # order at the cut line (Blackedraw 2026: Sleeper seeds on PF, the
    # site breaks the 4-win tie on division record, so Sleeper's 6 seed
    # is the site's 7 seed), the raw map stamps a playoff team with a
    # seed outside the field ("7" in a 6-team bracket, playing the 3
    # seed) while the site's 6 seed appears only in the losers tree.
    # Renumber for display: seeded bracket-field teams first, in
    # seed_map order, then the remaining seeded teams in seed_map
    # order, so winners pills run 1..field-size and every seed stays
    # unique across both trees. Teams with no seed_map entry stay
    # seedless (the Wins/PF fallback map only ever seeded the top 6).
    if seed_map and winners_bracket:
        def _seed_val(rid):
            s = seed_map.get(str(rid))
            if s is None and str(rid).isdigit():
                s = seed_map.get(int(rid))
            try:
                return int(s) if s is not None else None
            except (TypeError, ValueError):
                return None

        _field = []
        for _m in winners_bracket:
            if isinstance(_m, dict):
                for _side in ("t1", "t2"):
                    _rid = _m.get(_side)
                    if _rid is not None and str(_rid) not in _field:
                        _field.append(str(_rid))
        _seeded_field = [r for r in _field if _seed_val(r) is not None]
        if _seeded_field:
            _rest = [str(k) for k in seed_map
                     if str(k) not in _field and _seed_val(k) is not None]
            _ordered = (sorted(_seeded_field, key=_seed_val)
                        + sorted(_rest, key=_seed_val))
            seed_map = {rid: i + 1 for i, rid in enumerate(_ordered)}

    def _k(x):
        return str(x) if x is not None else None

    roster_name = {_k(k): v for k, v in (roster_name_map or {}).items()}
    avatar_by_name = dict(roster_avatar_map or {})

    def name_of(rid):
        key = _k(rid)
        return roster_name.get(key) or f"Roster {key}"

    def seed_of(rid):
        if rid is None:
            return None
        s = seed_map.get(str(rid))
        if s is None and str(rid).isdigit():
            s = seed_map.get(int(rid))
        try:
            return int(s) if s is not None else None
        except (TypeError, ValueError):
            return None

    def meta_of(rid):
        if rid is None:
            return None
        m = team_meta.get(str(rid))
        if m is None and str(rid).isdigit():
            m = team_meta.get(int(rid))
        return m if isinstance(m, dict) else None

    def winner_rid_of(match):
        """Winner roster id, or None. Some producers store w as a
        {'m': next_match} progression dict instead of a roster id; that is a
        link, not a decided winner."""
        if not isinstance(match, dict):
            return None
        w = match.get("w")
        if w is None or isinstance(w, dict):
            return None
        return w

    def loser_rid_of(match):
        if not isinstance(match, dict):
            return None
        l = match.get("l")
        if l is None or isinstance(l, dict):
            return None
        return l

    def from_spec(match, side):
        spec = match.get(f"{side}_from")
        if isinstance(spec, dict) and spec:
            return next(iter(spec.items()))
        return None

    def ordinal(n):
        if 10 <= n % 100 <= 20:
            suf = "th"
        else:
            suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        return f"{n}{suf}"

    def initials_of(name):
        letters = []
        for word in str(name).split():
            for ch in word:
                if ch.isalpha():
                    letters.append(ch.upper())
                    break
            if len(letters) == 2:
                break
        return "".join(letters) or "?"

    def score_text(match, side, scores=None):
        if scores is None:
            scores = match_scores
        mid = match.get("m")
        sc = None
        if mid is not None:
            sc = scores.get(mid)
            if sc is None:
                sc = scores.get(str(mid))
        if not isinstance(sc, dict):
            # No score recorded for this match at all (a projected
            # "if playoffs started today" bracket, or an unplayed
            # round): render nothing instead of a placeholder dash in
            # every row's corner.
            return ""
        v = sc.get(f"{side}_score")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return "&ndash;"
        return f"{v:.2f}"

    def score_span(match, side, scores=None):
        txt = score_text(match, side, scores)
        return f"<span class='pb-tscore'>{txt}</span>" if txt else ""

    def score_value(match, side, scores=None):
        """The numeric score for one side of a match, or None when no
        numeric score is recorded (unplayed round, or that side has not
        scored yet in a partially recorded match)."""
        if scores is None:
            scores = match_scores
        mid = match.get("m")
        sc = None
        if mid is not None:
            sc = scores.get(mid)
            if sc is None:
                sc = scores.get(str(mid))
        if not isinstance(sc, dict):
            return None
        v = sc.get(f"{side}_score")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        return float(v)

    # ------------------------------------------------------------------ tree
    def build_tree(bracket, champ_label, final_name, losers=False):
        tree_scores = losers_match_scores if losers else match_scores
        entries = []
        for i, m in enumerate(bracket or []):
            if isinstance(m, dict) and m.get("r") is not None:
                mid = m.get("m")
                entries.append((mid if mid is not None else f"idx{i}", m))
        if not entries:
            return ""
        by_id = {k: m for k, m in entries}
        order_index = {k: i for i, (k, _) in enumerate(entries)}
        # In a loser-advances losers bracket the words swap: a winner link
        # carries the match's loser, a loser link its winner.
        invert_words = bool(losers and loser_advances)
        # Animation hooks belong to the winners tree of the Recap /
        # Wrapped surfaces only; the losers tree never carries them.
        anim_on = anim_week is not None and not losers

        def kind_word(fs_kind):
            is_winner_link = (fs_kind == "w") != invert_words
            return "Winner" if is_winner_link else "Loser"

        # Round labels adapt to the bracket's own span (as the old renderer).
        total_rounds = max(m.get("r") for _, m in entries)
        field_size = len({
            rid for _, m in entries
            for rid in (m.get("t1"), m.get("t2")) if rid is not None
        })

        def round_label(r):
            if total_rounds == 1:
                return "Finals"
            if r == total_rounds:
                return "Finals"
            if total_rounds == 2:
                return "Semifinals"
            if total_rounds == 3:
                if r == total_rounds - 1:
                    return "Semifinals"
                return "Quarterfinals" if field_size >= 8 else "Round 1"
            if r == total_rounds - 1:
                return "Semifinals"
            if r == total_rounds - 2:
                return "Quarterfinals"
            return f"Round {r}"

        bracket_first_round = min(m.get("r") for _, m in entries)

        def _round_span(r):
            if not round_weeks or r is None:
                return None
            span = round_weeks.get(r)
            if span is None:
                span = round_weeks.get(str(r))
            return span

        def _span_label(r):
            """The round's week label: the span when round_weeks knows
            it ("Week 15" / "Weeks 15-16"), else the long-standing
            single-week derivation from playoff_week_start."""
            span = _round_span(r)
            if span:
                a, b = int(span[0]), int(span[1])
                return f"Weeks {a}-{b}" if b > a else f"Week {a}"
            if not playoff_week_start or r is None:
                return ""
            return f"Week {playoff_week_start + (r - bracket_first_round)}"

        def _round_complete(match):
            """A match's recorded result counts only once its round is
            complete (its final week played). Without span or as-of
            data the recorded w/l fields decide, exactly as before."""
            if round_weeks is None or as_of_week is None:
                return True
            span = _round_span(match.get("r"))
            if not span:
                return True
            return as_of_week >= int(span[1])

        def _derived_result(match):
            """(winner, loser) derived from the match's own final scores
            when the bracket feed recorded neither: some feeds leave w/l
            null long after the round is final (Sleeper, Blackedraw
            2026: Week 15 finals in the scores, w/l still null on
            Dec 22), which froze advancement and the progression
            animation on the Recap / Wrapped surfaces. Derivation is
            fail-closed: winners tree only (the losers tree can be
            loser-advances, where the higher score does NOT advance),
            only with a known round span that has ended by as_of_week,
            only for a match with two direct teams, and only when both
            scores are present and unequal. Callers that pass no
            round_weeks / as_of_week (History, Standings) never derive.
            """
            if losers or round_weeks is None or as_of_week is None:
                return None, None
            if not _round_span(match.get("r")) \
                    or not _round_complete(match):
                return None, None
            t1, t2 = match.get("t1"), match.get("t2")
            if t1 is None or t2 is None:
                return None, None
            s1 = score_value(match, "t1", tree_scores)
            s2 = score_value(match, "t2", tree_scores)
            if s1 is None or s2 is None or s1 == s2:
                return None, None
            return (t1, t2) if s1 > s2 else (t2, t1)

        def decided_winner(match):
            w = winner_rid_of(match)
            if w is not None:
                return w if _round_complete(match) else None
            return _derived_result(match)[0]

        def decided_loser(match):
            l = loser_rid_of(match)
            if l is not None:
                return l if _round_complete(match) else None
            if winner_rid_of(match) is not None:
                return None
            return _derived_result(match)[1]

        def _span_of(r):
            """The round's (first, last) week: the known span, else the
            one-week derivation from playoff_week_start the labels use."""
            span = _round_span(r)
            if span:
                return int(span[0]), int(span[1])
            if playoff_week_start and r is not None:
                wk = int(playoff_week_start) + (int(r) - bracket_first_round)
                return wk, wk
            return None

        def animates(match):
            """The match went final in the viewed week: it is decided
            (its round complete) and its round's final week IS
            anim_week. Games from earlier rounds stay settled, games
            from later rounds are not decided yet, and a multi-week
            round animates only in its final week."""
            if not anim_on or decided_winner(match) is None:
                return False
            span = _span_of(match.get("r"))
            return bool(span and span[1] == anim_week)

        def _anim_bits(k, m):
            """(data attributes, FINAL pill) for a match card/pair that
            animates in the viewed week; empty strings otherwise."""
            if not animates(m):
                return "", ""
            w = decided_winner(m)
            l = decided_loser(m)
            if l is None:
                # Winner recorded without a loser: the other side.
                for _s in ("t1", "t2"):
                    if m.get(_s) is not None and _k(m.get(_s)) != _k(w):
                        l = m.get(_s)
            attrs = (f" data-pb-anim-match='{k}'"
                     f" data-pb-round='{m.get('r')}'"
                     f" data-pb-winner='{_k(w)}'"
                     f" data-pb-loser='{_k(l)}'")
            pill = ("<span class='pb-final-pill' data-pb-final-pill "
                    "hidden>FINAL</span>")
            return attrs, pill

        # First round each roster appears in (drives the BYE pill + ctx).
        first_seen = {}
        for _, m in entries:
            r = m.get("r")
            for side in ("t1", "t2"):
                rid = m.get(side)
                if rid is not None:
                    kk = _k(rid)
                    if kk not in first_seen or r < first_seen[kk]:
                        first_seen[kk] = r
        bye_rids = {rid for rid, r in first_seen.items()
                    if r > bracket_first_round}
        num_byes = len(bye_rids)

        # --- split main tree vs placement --------------------------------
        referenced = set()
        has_links = False
        for _, m in entries:
            for side in ("t1", "t2"):
                fs = from_spec(m, side)
                if fs:
                    has_links = True
                    referenced.add(fs[1])

        def is_loser_fed(m):
            return any((from_spec(m, s) or (None, None))[0] == "l"
                       for s in ("t1", "t2"))

        max_round = total_rounds
        cands = [k for k, m in entries
                 if m.get("r") == max_round and not is_loser_fed(m)
                 and k not in referenced]
        if not cands:
            cands = [k for k, m in entries
                     if m.get("r") == max_round and not is_loser_fed(m)]
        if not cands:
            cands = [k for k, m in entries if m.get("r") == max_round]
        final_key = sorted(cands, key=lambda k: order_index[k])[0]

        if has_links:
            main = set()
            stack = [final_key]
            while stack:
                k = stack.pop()
                if k in main or k not in by_id:
                    continue
                main.add(k)
                for side in ("t1", "t2"):
                    fs = from_spec(by_id[k], side)
                    if fs and fs[0] == "w":
                        stack.append(fs[1])
        else:
            # No progression links at all (derived brackets): every match is
            # a main-tree match in its round column.
            main = set(by_id)
        placement_keys = [k for k, _ in entries if k not in main]

        # --- columns ------------------------------------------------------
        main_entries = [(k, m) for k, m in entries if k in main]
        cols = []
        for r in sorted({m.get("r") for _, m in main_entries}):
            col = [(k, m) for k, m in main_entries if m.get("r") == r]
            col.sort(key=lambda km: order_index[km[0]])
            cols.append((r, col))
        # Order each column so feeders sit next to the match they feed.
        for ci in range(len(cols) - 2, -1, -1):
            consumer = {}
            for j, (_, nm) in enumerate(cols[ci + 1][1]):
                for side in ("t1", "t2"):
                    fs = from_spec(nm, side)
                    if fs and fs[0] == "w":
                        consumer[fs[1]] = j
            col = cols[ci][1]
            col.sort(key=lambda km: (consumer.get(km[0], 999),
                                     order_index[km[0]]))
            cols[ci] = (cols[ci][0], col)

        # --- match names --------------------------------------------------
        names = {}
        for ci, (r, col) in enumerate(cols):
            for j, (k, _m) in enumerate(col):
                if k == final_key:
                    names[k] = final_name
                elif ci == 0:
                    names[k] = f"Game {j + 1}"
                elif len(col) > 1:
                    lab = round_label(r)
                    sing = lab[:-1] if lab.endswith("s") else lab
                    names[k] = f"{sing} {j + 1}"
                else:
                    lab = round_label(r)
                    names[k] = lab[:-1] if lab.endswith("s") else lab
        for n, k in enumerate(placement_keys, 1):
            p = by_id[k].get("p")
            if isinstance(p, int) and not isinstance(p, bool) and p > 0:
                names[k] = f"{ordinal(p)} Place"
            else:
                names[k] = f"Placement Game {n}"

        # --- slots --------------------------------------------------------
        def direct_teams(m):
            return [m.get(s) for s in ("t1", "t2") if m.get(s) is not None]

        def team_row(match, side, rid, bare=False, slot_for=None):
            winner = decided_winner(match)
            is_win = (not bare and winner is not None
                      and _k(winner) == _k(rid))
            nm = name_of(rid)
            s = seed_of(rid)
            pill = ""
            if s is not None:
                top = " top" if s <= num_byes else ""
                pill = f"<span class='pb-seed{top}'>{s}</span>"
            initials = initials_of(nm)
            av_url = avatar_by_name.get(nm)
            if av_url:
                av = (f"<span class='pb-av'>{initials}"
                      f"<img src='{av_url}' alt='' loading='lazy' "
                      f"onerror=\"this.remove()\"></span>")
            else:
                av = f"<span class='pb-av'>{initials}</span>"
            click = (f"<span class='team-name team-clickable' "
                     f"data-roster-id='{_k(rid)}' data-team-name='{nm}'>"
                     f"{nm}</span>")
            sub = ""
            meta = meta_of(rid)
            if meta:
                parts = []
                if meta.get("record"):
                    parts.append(str(meta["record"]))
                if meta.get("pf") is not None:
                    try:
                        parts.append(f"{float(meta['pf']):,.1f} PF")
                    except (TypeError, ValueError):
                        pass
                if parts:
                    sub = (f"<div class='pb-tsub'>"
                           f"{' &middot; '.join(parts)}</div>")
            tseed = (f"<span class='pb-tseed'>{s}</span>"
                     if s is not None else "")
            # A decided match marks both rows: the winner bold (pb-trow--
            # winner) and the loser in the site's eliminated treatment
            # (pb-trow--loser mirrors .po-row-eliminated in the CSS: the
            # row dims and the name/record strike through). The bare bye
            # rows never mark: their match has not been played.
            is_loss = (not bare and winner is not None
                       and _k(winner) != _k(rid))
            # An undecided match with scores is LIVE: the leading side
            # marks pb-trow--lead, the trailing side pb-trow--trail, and
            # its score carries the live dot. "Undecided" is the
            # renderer's own decision state (decided_winner): a recorded
            # winner only counts once its round is complete, so a
            # mid-round score never reads as final. The phone tile CSS
            # styles these; the desktop tree keeps its plain score.
            live = False
            is_lead = is_trail = False
            if not bare and winner is None:
                s_this = score_value(match, side, tree_scores)
                if s_this is not None:
                    live = True
                    s_opp = score_value(
                        match, "t2" if side == "t1" else "t1", tree_scores)
                    if s_opp is not None:
                        is_lead = s_this > s_opp
                        is_trail = s_this < s_opp
            cls = "pb-trow"
            if is_win:
                cls += " pb-trow--winner"
            elif is_loss:
                cls += " pb-trow--loser"
            elif is_lead:
                cls += " pb-trow--lead"
            elif is_trail:
                cls += " pb-trow--trail"
            score = ""
            if not bare:
                txt = score_text(match, side, tree_scores)
                if txt:
                    # The dot rides INSIDE the score span, after the
                    # number: the Wrapped slide strips an unplayed
                    # game's "0.00" span by exact match, and the anim
                    # fade (.pb-anim-scores-off) keys on the span too.
                    dot = ("<span class='pb-live-dot'></span>"
                           if live else "")
                    score = f"<span class='pb-tscore'>{txt}{dot}</span>"
            attrs = ""
            if anim_on and not bare:
                attrs = f" data-pb-team='{_k(rid)}'"
                if slot_for is not None:
                    attrs += f" data-pb-slot-for='{slot_for}'"
            return (f"<div class='{cls}'{attrs}>{pill}{av}"
                    f"<div class='pb-tmain'>"
                    f"<div class='pb-tname'>{tseed}{click}</div>{sub}</div>"
                    f"{score}"
                    f"</div>")

        def from_subline(src_m):
            teams = direct_teams(src_m)
            if len(teams) >= 2:
                parts = []
                for rid in teams[:2]:
                    s = seed_of(rid)
                    nm = name_of(rid)
                    parts.append(f"#{s} {nm}" if s is not None else nm)
                return " or ".join(parts), True
            if len(teams) == 1:
                return f"{name_of(teams[0])} side", False
            return None, False

        def tbd_row(match, side, kind_word):
            label = "TBD"
            sub = ""
            fs = from_spec(match, side)
            if fs:
                src_m = by_id.get(fs[1])
                label = f"{kind_word} of {names.get(fs[1], 'TBD')}"
                if src_m is not None:
                    txt, wrap = from_subline(src_m)
                    if txt:
                        wcls = " wrap" if wrap else ""
                        sub = f"<div class='pb-tsub{wcls}'>{txt}</div>"
            pill = ("<span class='pb-seed pb-seed--ghost'></span>"
                    if seed_map else "")
            letter = {"Winner": "W", "Loser": "L"}.get(kind_word, "T")
            return (f"<div class='pb-trow'>{pill}"
                    f"<span class='pb-av pb-av--tbd'>{letter}</span>"
                    f"<div class='pb-tmain'>"
                    f"<div class='pb-tname pb-tname--tbd'>{label}</div>{sub}"
                    f"</div>"
                    f"{score_span(match, side, tree_scores)}"
                    f"</div>")

        def slot_row(match, side):
            rid = match.get(side)
            if rid is not None:
                return team_row(match, side, rid)
            fs = from_spec(match, side)
            if fs:
                src_m = by_id.get(fs[1])
                if src_m is not None:
                    decided = (decided_winner(src_m) if fs[0] == "w"
                               else decided_loser(src_m))
                    if decided is not None:
                        # An advanced winner's slot row links back to
                        # its feeder match; the animation derives the
                        # Winner-of placeholder it replaced from that
                        # match's own card at play time.
                        return team_row(match, side, decided,
                                        slot_for=fs[1] if fs[0] == "w"
                                        else None)
                return tbd_row(match, side, kind_word(fs[0]))
            return tbd_row(match, side, None)

        def slot_side_text(match, side):
            rid = match.get(side)
            if rid is not None:
                return name_of(rid)
            fs = from_spec(match, side)
            if fs:
                src_m = by_id.get(fs[1])
                if src_m is not None:
                    decided = (decided_winner(src_m) if fs[0] == "w"
                               else decided_loser(src_m))
                    if decided is not None:
                        return name_of(decided)
                return f"{kind_word(fs[0])} of {names.get(fs[1], 'TBD')}"
            return "TBD"

        # --- match cards --------------------------------------------------
        def week_text(r):
            lab = _span_label(r)
            return f"<span class='pb-wk'>{lab}</span>" if lab else ""

        def match_card(k, m):
            r = m.get("r")
            bye = ""
            if r is not None and r > bracket_first_round:
                for side in ("t1", "t2"):
                    rid = m.get(side)
                    if rid is not None and first_seen.get(_k(rid)) == r:
                        bye = "<span class='pb-hb'>BYE</span>"
                        break
            wk = week_text(r) if r is not None else ""
            right = (f"<span class='pb-mright'>{bye}{wk}</span>"
                     if (bye or wk) else "")
            dashed = " pb-match--dashed" if losers else ""
            anim_attrs, pill = _anim_bits(k, m)
            return (f"<div class='pb-match{dashed}'{anim_attrs}>{pill}"
                    f"<div class='pb-mhead'><span>{names.get(k, '')}</span>"
                    f"{right}</div>"
                    f"{slot_row(m, 't1')}{slot_row(m, 't2')}</div>")

        def champ_slot():
            fm = by_id[final_key]
            _wk_lab = _span_label(fm.get("r"))
            wk = f" &middot; {_wk_lab}" if _wk_lab else ""
            w = decided_winner(fm)
            if w is not None:
                nm = name_of(w)
                av_url = avatar_by_name.get(nm)
                if av_url:
                    ring = (f"<div class='pb-ring'>"
                            f"<img src='{av_url}' alt=''></div>")
                else:
                    ring = "<div class='pb-ring'>&#9733;</div>"
                return (f"<div class='pb-champ'>{ring}"
                        f"<div class='pb-cname'>{nm}</div>"
                        f"<div class='pb-csub'>{champ_label}{wk}</div></div>")
            return (f"<div class='pb-champ'>"
                    f"<div class='pb-ring'>&#9733;</div>"
                    f"<div class='pb-cname'>{champ_label}</div>"
                    f"<div class='pb-csub'>TBD{wk}</div></div>")

        def _champ_veil(fm, w):
            """The champion reveal for the animation surfaces: a hidden
            veil over the bracket carrying one production pb-champ
            card, dropped in place at center screen by app.js when the
            final went final in the viewed week. Hidden (and absent
            everywhere else) until then; without JS the in-tree champ
            slot above still names the champion."""
            nm = name_of(w)
            av_url = avatar_by_name.get(nm)
            if av_url:
                ring = (f"<div class='pb-ring'>"
                        f"<img src='{av_url}' alt=''></div>")
            else:
                ring = "<div class='pb-ring'>&#9733;</div>"
            _wk_lab = _span_label(fm.get("r"))
            wk = f" &middot; {_wk_lab}" if _wk_lab else ""
            return (f"<div class='pb-champ-veil' data-pb-champ-veil hidden>"
                    f"<div class='pb-champ pb-champ--veil'>{ring}"
                    f"<div class='pb-cname'>{nm}</div>"
                    f"<div class='pb-csub'>{champ_label}{wk}</div>"
                    f"</div></div>")

        # --- connectors ---------------------------------------------------
        def connector(left_col, right_col, champ_dest=False):
            lines = []
            n_left = len(left_col)
            for j, (rk, rm) in enumerate(right_col):
                dest = (50.0 if champ_dest
                        else (2 * j + 1) / (2 * len(right_col)) * 100)
                feeders = []
                if champ_dest:
                    for i, (lk, _lm) in enumerate(left_col):
                        if lk == rk:
                            feeders.append(
                                (2 * i + 1) / (2 * n_left) * 100)
                else:
                    for side in ("t1", "t2"):
                        fs = from_spec(rm, side)
                        if fs and fs[0] == "w":
                            for i, (lk, _lm) in enumerate(left_col):
                                if lk == fs[1]:
                                    feeders.append(
                                        (2 * i + 1) / (2 * n_left) * 100)
                feeders = sorted(set(feeders))
                if not feeders:
                    continue
                for f in feeders:
                    lines.append(
                        f"<line x1='0' y1='{f:.2f}' x2='15' y2='{f:.2f}' "
                        f"vector-effect='non-scaling-stroke'/>")
                lo = min(feeders + [dest])
                hi = max(feeders + [dest])
                if hi - lo > 0.01:
                    lines.append(
                        f"<line x1='15' y1='{lo:.2f}' x2='15' y2='{hi:.2f}' "
                        f"vector-effect='non-scaling-stroke'/>")
                lines.append(
                    f"<line x1='15' y1='{dest:.2f}' x2='30' y2='{dest:.2f}' "
                    f"vector-effect='non-scaling-stroke'/>")
            if not lines:
                return "<div class='pb-conn'></div>"
            return ("<div class='pb-conn'>"
                    "<svg viewBox='0 0 30 100' preserveAspectRatio='none'>"
                    + "".join(lines) + "</svg></div>")

        # --- assemble -----------------------------------------------------
        _final_match = by_id[final_key]
        _champ_rid = decided_winner(_final_match)
        # Animation surfaces: no champion card exists until a champion
        # is decided (History, anim_week unset, keeps its TBD slot).
        show_champ = (len(cols) >= 2
                      and not (anim_on and _champ_rid is None))
        if anim_on and _champ_rid is not None \
                and animates(_final_match):
            anim_state["champ_veil"] = _champ_veil(_final_match,
                                                   _champ_rid)
        head_parts = []
        col_parts = []
        for ci, (r, col) in enumerate(cols):
            _wk_lab = _span_label(r)
            wk_html = (f"<span class='pb-head-wk'>{_wk_lab}</span>"
                       if _wk_lab else "")
            head_parts.append(
                f"<div class='pb-head'><span class='pb-head-rd'>"
                f"{round_label(r)}</span>{wk_html}</div>")
            col_parts.append(
                "<div class='pb-col'>"
                + "".join(match_card(k, m) for k, m in col) + "</div>")
            if ci < len(cols) - 1:
                head_parts.append("<div class='pb-head-sp'></div>")
                col_parts.append(connector(col, cols[ci + 1][1]))
            elif show_champ:
                head_parts.append("<div class='pb-head-sp'></div>")
                head_parts.append(
                    f"<div class='pb-head pb-head--champ'>{champ_label}</div>")
                col_parts.append(connector(
                    col, [(final_key, by_id[final_key])], champ_dest=True))
                col_parts.append(
                    f"<div class='pb-col pb-col--champ'>{champ_slot()}</div>")
        scroll_cls = "pb-scroll pb-scroll--losers" if losers else "pb-scroll"
        tree_html = (
            f"<div class='{scroll_cls}'><div class='pb-scroll-inner'>"
            f"<div class='pb-heads'>{''.join(head_parts)}</div>"
            f"<div class='pb-cols'>{''.join(col_parts)}</div>"
            f"</div></div>")

        # --- phone box tree ---------------------------------------------
        # A second, phone-only tree (CSS swaps it in at <=768px) for
        # brackets of 4 rounds or fewer; bigger fields keep the
        # sideways-scrolling tree on phones too. Every team is its own
        # box, a bye is its own box in the round before the team enters,
        # and the finals column carries the championship label instead
        # of a fifth champion column, so the whole bracket fits one
        # screen wide. The 4-round variant carries a dense class: a
        # fourth column leaves each box ~77px, so its type steps down.
        # Pairs are ordered so each sits next to the pair it feeds, and
        # connector fractions use pair centers exactly like the desktop
        # tree uses match centers.
        def mobile_tree():
            if len(cols) > 4:
                return ""
            pair_cols = []
            for ci, (r, col) in enumerate(cols):
                pairs = {}
                for k, m in col:
                    body = (f"{slot_row(m, 't1')}{slot_row(m, 't2')}")
                    if k == final_key:
                        body = (
                            f"<div class='pb-mchamp'>"
                            f"<span class='pb-mchamp-star'>&#9733;</span> "
                            f"{final_name}</div>" + body)
                    _m_attrs, _m_pill = _anim_bits(k, m)
                    pairs[k] = (f"<div class='pb-mpair'{_m_attrs}>"
                                f"{_m_pill}{body}</div>")
                pair_cols.append(pairs)
            # ordered[ci] = [(target pair index in col ci+1 or None, html)]
            ordered = [None] * len(cols)
            last = cols[-1][1]
            ordered[-1] = [(None, pair_cols[-1][k]) for k, _ in last]
            for ci in range(len(cols) - 2, -1, -1):
                nxt = cols[ci + 1][1]
                nxt_pair_idx = {}
                for k2, _m2 in nxt:
                    for pos, (_t, html) in enumerate(ordered[ci + 1]):
                        if html is pair_cols[ci + 1][k2]:
                            nxt_pair_idx[k2] = pos
                            break
                byes = {}
                for k2, m2 in nxt:
                    r2 = m2.get("r")
                    for side in ("t1", "t2"):
                        rid = m2.get(side)
                        if rid is not None and first_seen.get(_k(rid)) == r2:
                            byes.setdefault(k2, []).append(
                                "<div class='pb-mpair pb-mpair--bye'>"
                                + team_row(m2, side, rid, bare=True)
                                + "<div class='pb-trow pb-mbye'>"
                                  "<span>BYE</span></div></div>")
                consumer = {}
                for k2, nm in nxt:
                    for side in ("t1", "t2"):
                        fs = from_spec(nm, side)
                        if fs and fs[0] == "w":
                            consumer[fs[1]] = k2
                seq = []
                used = set()
                for k2, _m2 in nxt:
                    tgt = nxt_pair_idx.get(k2)
                    for bp in byes.get(k2, []):
                        seq.append((tgt, bp))
                    for k, _m in cols[ci][1]:
                        if consumer.get(k) == k2 and k not in used:
                            seq.append((tgt, pair_cols[ci][k]))
                            used.add(k)
                for k, _m in cols[ci][1]:
                    if k not in used:
                        seq.append((None, pair_cols[ci][k]))
                ordered[ci] = seq

            def m_connector(ci):
                left = ordered[ci]
                right = ordered[ci + 1]
                n_left, n_right = len(left), len(right)
                groups = {}
                for i, (tgt, _html) in enumerate(left):
                    if tgt is not None:
                        groups.setdefault(tgt, []).append(
                            (2 * i + 1) / (2 * n_left) * 100)
                lines = []
                for tgt, feeders in sorted(groups.items()):
                    dest = (2 * tgt + 1) / (2 * n_right) * 100
                    feeders = sorted(set(feeders))
                    for f in feeders:
                        lines.append(
                            f"<line x1='0' y1='{f:.2f}' x2='7' y2='{f:.2f}' "
                            f"vector-effect='non-scaling-stroke'/>")
                    lo = min(feeders + [dest])
                    hi = max(feeders + [dest])
                    if hi - lo > 0.01:
                        lines.append(
                            f"<line x1='7' y1='{lo:.2f}' x2='7' "
                            f"y2='{hi:.2f}' "
                            f"vector-effect='non-scaling-stroke'/>")
                    lines.append(
                        f"<line x1='7' y1='{dest:.2f}' x2='14' "
                        f"y2='{dest:.2f}' "
                        f"vector-effect='non-scaling-stroke'/>")
                if not lines:
                    return "<div class='pb-mconn'></div>"
                return ("<div class='pb-mconn'>"
                        "<svg viewBox='0 0 14 100' preserveAspectRatio='none'>"
                        + "".join(lines) + "</svg></div>")

            mhead_parts = []
            mcol_parts = []
            for ci, (r, col) in enumerate(cols):
                _wk_lab = _span_label(r)
                wk_html = (f"<span class='pb-head-wk'>{_wk_lab}</span>"
                           if _wk_lab else "")
                mhead_parts.append(
                    f"<div class='pb-mhead-col'><span class='pb-head-rd'>"
                    f"{round_label(r)}</span>{wk_html}</div>")
                mcol_parts.append(
                    "<div class='pb-mcol'>"
                    + "".join(html for _t, html in ordered[ci]) + "</div>")
                if ci < len(cols) - 1:
                    mhead_parts.append("<div class='pb-mhead-sp'></div>")
                    mcol_parts.append(m_connector(ci))
            dense = " pb-mtree--dense" if len(cols) == 4 else ""
            return (f"<div class='pb-mtree{dense}'>"
                    f"<div class='pb-mheads'>{''.join(mhead_parts)}</div>"
                    f"<div class='pb-mcols'>{''.join(mcol_parts)}</div>"
                    f"</div>")

        mobile_html = mobile_tree()

        # --- placement strip ----------------------------------------------
        strip_html = ""
        if placement_keys and show_placement:
            def _strip_key(k):
                p = by_id[k].get("p")
                if isinstance(p, int) and not isinstance(p, bool) and p > 0:
                    return (0, p, order_index[k])
                return (1, 0, order_index[k])

            items = []
            for k in sorted(placement_keys, key=_strip_key):
                m = by_id[k]
                s1 = slot_side_text(m, "t1")
                s2 = slot_side_text(m, "t2")
                wk = _span_label(m.get("r"))
                p = m.get("p")
                if isinstance(p, int) and not isinstance(p, bool) and p > 0:
                    teams = f"{s1} vs <b>{s2}</b>"
                    if wk:
                        teams += f" &middot; {wk}"
                    items.append(
                        f"<div class='pb-place'>"
                        f"<span class='pb-plab'>{ordinal(p)} Place</span>"
                        f"<span class='pb-pteams'>{teams}</span></div>")
                else:
                    lab = f"{s1} vs {s2}"
                    wk_html = (f"<span class='pb-pteams'>{wk}</span>"
                               if wk else "")
                    items.append(
                        f"<div class='pb-place pb-place--long'>"
                        f"<span class='pb-plab'>{lab}</span>{wk_html}</div>")
            strip_html = f"<div class='pb-places'>{''.join(items)}</div>"

        return tree_html + mobile_html + strip_html

    winners_html = build_tree(winners_bracket, "Champion", "Championship")
    if not winners_html:
        return "<div class='po-empty'>No playoff bracket available.</div>"

    # Context line (dashboard only: needs team_meta).
    ctx_html = ""
    if team_meta:
        field_rids = {
            m.get(s) for m in winners_bracket if isinstance(m, dict)
            for s in ("t1", "t2") if m.get(s) is not None
        }
        rounds_present = [m.get("r") for m in winners_bracket
                          if isinstance(m, dict) and m.get("r") is not None]
        first_round = min(rounds_present) if rounds_present else None
        first_seen = {}
        for m in winners_bracket:
            if not isinstance(m, dict) or m.get("r") is None:
                continue
            for s in ("t1", "t2"):
                rid = m.get(s)
                if rid is not None:
                    kk = _k(rid)
                    if kk not in first_seen or m["r"] < first_seen[kk]:
                        first_seen[kk] = m["r"]
        bye_seeds = sorted(
            s for s in (
                seed_of(rid)
                for rid, r in first_seen.items()
                if first_round is not None and r > first_round
            )
            if s is not None
        )
        ctx_segs = [f"{len(field_rids)} playoff teams"]
        if bye_seeds and bye_seeds == list(range(1, len(bye_seeds) + 1)):
            ctx_segs.append(f"Top {len(bye_seeds)} get a bye")
        any_winner = any(
            isinstance(m, dict) and winner_rid_of(m) is not None
            for m in winners_bracket)
        if not any_winner and not match_scores:
            ctx_segs.insert(0, "<b>If playoffs started today</b>")
        ctx_text = " &middot; ".join(
            f"<span class='pb-ctx-seg'>{s}</span>" for s in ctx_segs)
        ctx_html = f"<div class='pb-ctx'>{ctx_text}</div>"

    losers_html = ""
    if losers_bracket:
        tree = build_tree(losers_bracket, "Toilet Bowl Champ",
                          "Toilet Bowl Final", losers=True)
        if tree:
            sub = ""
            if team_meta:
                lfield = len({
                    m.get(s) for m in losers_bracket if isinstance(m, dict)
                    for s in ("t1", "t2") if m.get(s) is not None
                })
                sub = (f"<div class='pb-tb-sub'>{lfield} teams that missed "
                       f"the playoffs</div>")
            losers_html = (
                "<div class='pb-tb'><div class='pb-tb-head'>"
                "<span class='pb-tb-title'>Toilet Bowl</span>"
                "<span class='pb-tb-badge'>Consolation</span></div>"
                f"{sub}{tree}</div>")

    # data-br-moment="bracket": the columns build in left-to-right when the
    # bracket first scrolls into view (see the big-moment CSS in dashboard.css).
    _wrap_cls = "pb-wrap pb-wrap--anim" if anim_week is not None else "pb-wrap"
    _wrap_attrs = (f" data-pb-anim-week='{anim_week}'"
                   if anim_week is not None else "")
    return (f"<div class='{_wrap_cls}' data-br-moment='bracket'{_wrap_attrs}>"
            f"{ctx_html}{winners_html}{anim_state['champ_veil']}"
            f"{losers_html}</div>")

def seed_top_n_from_team_stats(team_stats, roster_map, playoff_size: int = 6):
    """
    Build a seed_map {roster_id: seed} for the top N teams (N = playoff_size)
    based on Wins, PF, PA, owner name tiebreak.

    This works for:
      - 4-team playoffs (playoff_size=4)
      - 6-team (playoff_size=6)
      - 8-team (playoff_size=8)
      - etc.
    """
    if playoff_size <= 0:
        raise ValueError("playoff_size must be positive")

    required_cols = {"owner", "Wins", "PF", "PA"}
    missing = required_cols - set(team_stats.columns)
    if missing:
        raise ValueError(f"team_stats missing required columns: {missing}")
    if not isinstance(roster_map, dict) or not roster_map:
        raise ValueError("roster_map must be a non-empty dict of {roster_id: team_name}")

    # Map normalized owner name -> roster_id
    name_to_rid: dict[str, str] = {}
    for rid, name in roster_map.items():
        if isinstance(name, str):
            key = name.strip()
            if key:
                name_to_rid[key] = str(rid).strip()

    df = team_stats.copy()
    df["owner_norm"] = df["owner"].astype(str).str.strip()

    df_sorted = (
        df.sort_values(
            by=["Wins", "PF", "PA", "owner_norm"],
            ascending=[False, False, True, True],
        )
        .reset_index(drop=True)
    )

    seed_map: dict[str, int] = {}
    seed = 1
    for _, row in df_sorted.iterrows():
        owner_name = row["owner_norm"]
        rid = name_to_rid.get(owner_name)
        if not rid:
            continue
        if rid in seed_map:
            continue
        seed_map[rid] = seed
        seed += 1
        if seed > playoff_size:
            break

    return seed_map


# Backwards-compatible wrapper if you still use the old function name anywhere
def seed_top6_from_team_stats(team_stats, roster_map):
    return seed_top_n_from_team_stats(team_stats, roster_map, playoff_size=6)


def render_teams_sidebar(teams: List[dict]) -> str:
    if not teams:
        return ""

    pill_buttons = []
    for idx, t in enumerate(teams):
        active_class = " active" if idx == 0 else ""
        label = html.escape(t.get("name") or t.get("username") or f"Team {t['roster_id']}")
        pill_buttons.append(
            f"<button class='manager-pill{active_class}' "
            f"data-team-id='{t['roster_id']}'>{label}</button>"
        )
    header_html = (
            "<div class='manager-pills-carousel'>"
            "<button class='pill-arrow pill-arrow-left' type='button'>&lsaquo;</button> "
            "<div class='manager-pills-row'>"
            + "".join(pill_buttons)
            + "</div><button class='pill-arrow pill-arrow-right' type='button'>&rsaquo;</button></div>"
    )

    panel_html_parts = []

    for idx, t in enumerate(teams):
        active_class = " active" if idx == 0 else ""

        def render_player_list(title: str, players: List[dict], extra_class: str = "") -> str:
            out: list[str] = []
            out.append("<div class='team-section'>")
            out.append(f"<div class='team-section-title'>{title}</div>")
            out.append("<div class='player-list'>")
            if players:
                for p in players:
                    # Empty starter slot: a None placeholder, or the
                    # provider's "0" id with no real name. Render the same
                    # visible placeholder as the matchup board (Empty /
                    # No starter, muted, not clickable) instead of a bare
                    # "Empty" / "Unknown" row -- and never crash on None.
                    _p_name = p.get("name") if isinstance(p, dict) else None
                    _p_pid = p.get("pid") if isinstance(p, dict) else None
                    if str(_p_pid or "") in ("", "0") and str(_p_name or "").strip() in ("", "0", "Empty"):
                        _slot = ""
                        if isinstance(p, dict):
                            _slot = str(p.get("slot") or p.get("pos") or "").strip()
                        _meta = f"{html.escape(_slot)} \u2022 No starter" if _slot else "No starter"
                        out.append(
                            "<div class='player-row empty empty-starter'>"
                            "<span class='pname empty-starter-name' style='color:var(--text-muted);'>Empty</span>"
                            f"<span class='meta empty-starter-meta'>{_meta}</span>"
                            "</div>"
                        )
                        continue
                    row_cls = "player-row"
                    if extra_class:
                        row_cls += f" {extra_class}"
                    pos = p.get("pos")
                    pos_badge = f"<span class='pos-badge {pos}'>{pos}</span>" if pos else ""
                    nfl = p.get("nfl")
                    pos = p.get("pos")
                    nfl_html = f"<span class='meta'>{nfl}</span>" if nfl and nfl != "FA" else ""

                    # Make player name clickable; unknown/DEF players are not clickable
                    pid = p.get("pid", "")
                    player_name = p['name']
                    is_unknown = not player_name or player_name in ("Unknown", "0", "Empty") or str(player_name).isdigit()
                    if pos == "DEF" and nfl:
                        city = _team_city(nfl)
                        player_name = player_name.replace(nfl, city) if nfl in player_name else city
                        clickable_attrs = " class='pname'"
                    elif is_unknown or pid == "0":
                        player_name = f"Unknown {pos}" if pos and str(player_name).isdigit() else (player_name or "Unknown")
                        clickable_attrs = " class='pname' style='color:var(--text-muted);'"
                    else:
                        clickable_attrs = f" class='pname player-clickable' style='cursor:pointer;' data-player-id='{pid}' data-player-name='{player_name}'"

                    out.append(
                        f"<div class='{row_cls}'>"
                        f"{pos_badge}"
                        f"<span{clickable_attrs}>{player_name}</span>"
                        f"{nfl_html}"
                        "</div>"
                    )
            else:
                out.append("<div class='player-row empty'>None</div>")
            out.append("</div></div>")
            return "".join(out)

        sections = []
        if t["starters"]:
            sections.append(render_player_list("Starters", t["starters"]))
        if t["bench"]:
            sections.append(render_player_list("Bench", t["bench"]))
        if t.get("ir"):
            sections.append(render_player_list("IR", t["ir"], extra_class="ir"))
        if t["taxi"]:
            sections.append(render_player_list("Taxi", t["taxi"], extra_class="taxi"))

        picks = t.get("picks") or []
        picks_out: list[str] = []
        if picks:
            picks_out.append("<div class='team-section'>")
            picks_out.append("<div class='team-section-title'>Picks</div>")
            picks_out.append("<div class='player-list picks-list'>")
            for pk in picks:
                season = pk.get("season", "")
                rnd = pk.get("round", "")
                via = pk.get("original_owner")
                via_txt = f" (via {via})" if via else ""
                picks_out.append(
                    f"<div class='pick-row'>{season} • Round {rnd}{via_txt}</div>"
                )
            picks_out.append("</div></div>")

        body_html = (
                "<div class='team-body'>"
                + "".join(sections)
                + "".join(picks_out)
                + "</div>"
        )

        panel_html_parts.append(
            f"<div class='team-panel{active_class}' data-team-id='{t['roster_id']}'>"
            f"{body_html}"
            "</div>"
        )

    panels_html = "<div class='team-panels'>" + "".join(panel_html_parts) + "</div>"

    card_html = (
        "<div class='card teams-card' data-section='overview'>"
        f"{header_html}"
        f"{panels_html}"
        "</div>"
    )
    return card_html


def render_predraft_sidebar(
        platform: str,
        season,
        league_id: str,
        preview: Optional[List[dict]] = None,
) -> str:
    """Roster-sidebar stand-in when the league has not drafted yet.

    Empty team shells used to render an empty manager-pill card. Replace that
    with the cheat sheet (preview + link) so the right column is useful.
    """
    plat = html.escape(str(platform or "sleeper"))
    seas = html.escape(str(season or ""))
    lid = html.escape(str(league_id or ""))
    sheet_href = f"/{plat}/{seas}/{lid}/draft/cheat-sheet"
    room_href = f"/{plat}/{seas}/{lid}/draft"

    rows = []
    for i, p in enumerate(preview or [], start=1):
        pos = html.escape(str(p.get("pos") or ""))
        name = html.escape(str(p.get("name") or "Player"))
        pid = html.escape(str(p.get("id") or ""))
        if pid:
            name_html = (
                f"<span class='pname player-clickable' style='cursor:pointer;' "
                f"data-player-id='{pid}' data-player-name='{name}'>{name}</span>"
            )
        else:
            name_html = f"<span class='pname'>{name}</span>"
        pos_badge = f"<span class='pos-badge {pos}'>{pos}</span>" if pos else ""
        rows.append(
            f"<div class='player-row'>"
            f"<span class='os-draft-prep-rk'>{i}</span>"
            f"{pos_badge}{name_html}"
            f"</div>"
        )
    list_html = (
        f"<div class='player-list os-draft-prep-list'>{''.join(rows)}</div>"
        if rows else
        "<p class='os-draft-prep-empty'>Open the cheat sheet to rank this league's board.</p>"
    )
    return (
        "<div class='card teams-card os-draft-prep' data-section='draft-prep'>"
        "<div class='os-section-head'>"
        "<div class='os-section-head-content'>"
        "<h2 class='os-section-title'>Draft Cheat Sheet</h2>"
        "<div class='os-section-subtitle'>Rosters aren't set yet. Rank the board before you draft.</div>"
        "</div></div>"
        f"{list_html}"
        "<div class='os-draft-prep-actions'>"
        f"<a class='os-draft-prep-primary' href='{sheet_href}'>Open cheat sheet</a>"
        f"<a class='os-draft-prep-secondary' href='{room_href}'>Draft Room</a>"
        "</div></div>"
    )


def render_dashboard_teams_sidebar(
        ctx: dict,
        teams: List[dict],
        filled_label: str = "Roster",
):
    """Roster sidebar, or the cheat-sheet stand-in when the league is undrafted.

    Returns ``(html, jump_nav_label)``.
    """
    from utils.league_payload import startup_draft_pending, top_board_preview
    from utils.lineup_slots import canonicalize_slot

    rosters = (ctx or {}).get("rosters") or []
    if startup_draft_pending(
        (ctx or {}).get("league"),
        (ctx or {}).get("latest_draft"),
        rosters,
    ):
        rp = (ctx or {}).get("roster_positions") or []
        is_sf = any(canonicalize_slot(s) == "SUPER_FLEX" for s in rp)
        html_out = render_predraft_sidebar(
            platform=(ctx or {}).get("platform") or "sleeper",
            season=(ctx or {}).get("season") or (ctx or {}).get("current_season"),
            league_id=str((ctx or {}).get("league_id") or ""),
            preview=top_board_preview(
                (ctx or {}).get("model_value_table") or [], is_sf=is_sf,
            ),
        )
        return html_out, "Cheat Sheet"
    return render_teams_sidebar(teams), filled_label


def build_picks_by_roster(
        num_future_seasons: int = 3,
        league: dict = None,
        rosters: List[dict] = None,
        traded: List[dict] = None,
        draft_ended: bool = False,
) -> Dict[str, List[dict]]:
    current_season = int((league or {}).get("season") or 0)
    if not current_season:
        return {}
    num_rounds = int((league or {}).get("settings", {}).get("draft_rounds", 4))
    start_offset = 1 if draft_ended else 0

    all_picks: List[dict] = []
    roster_ids = [int(r["roster_id"]) for r in rosters]

    for offset in range(start_offset, start_offset + num_future_seasons):
        season = current_season + offset
        for rid in roster_ids:
            for rnd in range(1, num_rounds + 1):
                all_picks.append(
                    {
                        "season": season,
                        "round": rnd,
                        "original_roster_id": rid,
                        "owner_roster_id": rid,
                    }
                )

    traded = traded or []
    for tp in traded:
        try:
            season = int(tp["season"])
            rnd = int(tp["round"])
            original = int(tp["roster_id"])
            new_owner = int(tp["owner_id"])
        except (KeyError, ValueError, TypeError):
            continue

        for p in all_picks:
            if (
                    p["season"] == season
                    and p["round"] == rnd
                    and p["original_roster_id"] == original
            ):
                p["owner_roster_id"] = new_owner

    picks_by_roster: Dict[str, List[dict]] = {}
    for p in all_picks:
        owner_key = str(p["owner_roster_id"])
        picks_by_roster.setdefault(owner_key, []).append(
            {
                "season": p["season"],
                "round": p["round"],
                "original_owner": str(p["original_roster_id"]),
            }
        )

    for rid in picks_by_roster:
        picks_by_roster[rid].sort(key=lambda x: (x["season"], x["round"]))

    return picks_by_roster


def age_from_bday(bday: Optional[str]) -> Optional[float]:
    if not bday:
        return None
    try:
        parts = bday.split("T")[0].split("/")
        month, day, year = map(int, parts[:3])
        dob = date(year, month, day)
        as_of = date.today()
        days = (as_of - dob).days
        age = days / 365.25
        # Floor-truncate to 1 decimal so a player 4 days from their 30th birthday
        # shows 29.9, not 30.0 (round() would push 29.98 → 30.0).
        import math
        return math.floor(age * 10) / 10
    except Exception:
        return None


def pill(s):
    return f"<span class='badge'>{s}</span>"


def build_standings_map(team_stats, roster_map, division_by_rid=None,
                        division_records_by_rid=None) -> dict[int, int]:
    """``roster_id -> playoff seed`` (1 = best).

    When ``division_by_rid`` maps roster ids onto 2+ divisions, seeds follow
    division winners then wild cards; otherwise overall wins / PF. When
    ``division_records_by_rid`` supplies per-team ``(w, l, t)`` division
    records, seeding breaks overall-record ties by division win% before PF,
    matching the standings tables.

    The owner join is whitespace-insensitive on both sides: a Sleeper team
    name can carry a trailing space ("I Chase Brown Kids ") while the
    team_stats owner for the same team is stripped, and an exact-string join
    silently dropped both such teams from the seed map in League of
    Greatness (Rebuild from Hell read 8th instead of its true 9th). A row
    that still matches nothing is logged, never silently skipped.
    """
    owner_to_rid = {
        str(owner).strip(): rid
        for rid, owner in roster_map.items()
        if owner is not None
    }
    if team_stats is None or getattr(team_stats, "empty", True):
        return {}

    teams = []
    owners = []
    for _, row in team_stats.iterrows():
        owner = row["owner"]
        rid = owner_to_rid.get(str(owner).strip()) if owner is not None else None
        if rid is None:
            logger.warning(
                "[standings_map] no roster match for owner %r; "
                "team left out of the seed map",
                owner,
            )
            continue
        try:
            rid_int = int(rid)
        except (TypeError, ValueError):
            rid_int = rid
        div = 0
        if division_by_rid:
            div = (
                division_by_rid.get(rid_int)
                or division_by_rid.get(str(rid))
                or division_by_rid.get(rid)
                or 0
            )
        div_rec = None
        if division_records_by_rid:
            div_rec = (
                division_records_by_rid.get(rid_int)
                or division_records_by_rid.get(str(rid))
                or division_records_by_rid.get(rid)
            )
        teams.append({
            "wins": float(row.get("Wins", 0) or 0),
            "ties": float(row.get("Ties", 0) or 0),
            "pf": float(row.get("PF", 0) or 0),
            "pa": float(row.get("PA", 0) or 0),
            "division": int(div or 0),
            "div_record": div_rec,
        })
        owners.append(rid_int)

    if not teams:
        return {}

    from utils.standings_divisions import assign_playoff_seeds
    seeds = assign_playoff_seeds(teams)
    return {rid: seed for rid, seed in zip(owners, seeds)}
