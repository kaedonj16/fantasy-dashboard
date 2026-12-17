from __future__ import annotations

import html
from datetime import datetime
from typing import Dict
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import pandas as pd

from .players import get_league_rostered_player_ids

INJURY_STATUSES = {"IR", "OUT", "DOUBTFUL", "QUESTIONABLE", "PUP", "NFI", "SUSP"}
INJURY_SHORT_STATUSES = {"Q", "D", "O", "IR"}


def build_player_news_url(name: str, nfl_team: str | None = None) -> str:
    """
    Build a generic 'news / injury' search URL for a player.
    You can swap this out for a real news API later.
    """
    if nfl_team:
        query = f"{name} {nfl_team} injury"
    else:
        query = f"{name} injury"

    q = quote_plus(query)
    return f"https://www.google.com/search?q={q}"


def build_injury_report(
        league_id: str,
        players: dict[str, dict[str, str]],
        roster_map: dict[str, str],
        rosters: dict[str, dict[str, str]],
        local_tz: str = "America/New_York",
        include_free_agents: bool = False,

) -> pd.DataFrame:
    """
    Build an injury table for the league:
      columns: Team, Player, Pos, NFL, Status, Injury, Body, Last Updated, NewsUrl
    """

    rostered = get_league_rostered_player_ids(league_id, rosters)

    tz_local = ZoneInfo(local_tz)
    tz_utc = ZoneInfo("UTC")

    rows: list[dict] = []

    # --- De-dupe fix (1): build reverse index with SETS so a player isn't repeated per roster ---
    pid_to_rids: Dict[str, set[str]] = {}
    for rid, pids in rostered.items():
        rid_s = str(rid)
        for pid in pids:
            pid_to_rids.setdefault(str(pid), set()).add(rid_s)

    for pid, p in players.items():
        pid_s = str(pid)

        # core identity
        first_name = p.get("first_name")
        last_name = p.get("last_name")
        full_name = p.get("full_name")
        if full_name:
            name = full_name
        else:
            if first_name or last_name:
                name = " ".join(x for x in (first_name, last_name) if x)
            else:
                name = pid_s

        fantasy_positions = p.get("fantasy_positions") or [None]
        pos = p.get("position") or fantasy_positions[0] or ""
        nfl_team = p.get("team") or "FA"

        status = p.get("status") or ""  # e.g., Active, IR, Out, Questionable
        inj = p.get("injury_status") or ""  # e.g., Out, Questionable
        body = p.get("injury_body_part") or ""
        news_url = build_player_news_url(name, nfl_team)

        lm = p.get("last_modified")
        last_mod_local = None
        if isinstance(lm, (int, float)) and lm > 0:
            # timestamp is ms from epoch
            last_mod_local = datetime.fromtimestamp(lm / 1000.0, tz=tz_utc).astimezone(tz_local)

        status_upper = status.upper()
        inj_upper = inj.upper()

        # filter: only include clearly flagged injuries unless include_free_agents is True
        is_flagged = (status_upper in INJURY_STATUSES) or (inj_upper in INJURY_STATUSES)
        if not is_flagged and not include_free_agents:
            if pid_s not in pid_to_rids:
                continue
            if not (inj or body or status_upper in INJURY_SHORT_STATUSES):
                continue

        rids = pid_to_rids.get(pid_s, set())

        # Free agents (when requested)
        if include_free_agents and not rids:
            rows.append(
                {
                    "RosterID": "",
                    "Team": "Free Agent",
                    "Player": name,
                    "Pos": pos,
                    "NFL": nfl_team,
                    "PlayerID": pid_s,
                    "Status": status,
                    "Injury": inj,
                    "Body": body,
                    "Last Updated": last_mod_local,
                    "NewsUrl": news_url,
                }
            )
            continue

        # Normal rostered rows (sets already prevent duplicates)
        for rid in sorted(rids):
            rows.append(
                {
                    "RosterID": str(rid),
                    "Team": roster_map.get(rid, f"Roster {rid}"),
                    "PlayerID": pid_s,
                    "Player": name,
                    "Pos": pos,
                    "NFL": nfl_team,
                    "Status": status,
                    "Injury": inj,
                    "Body": body,
                    "Last Updated": last_mod_local,
                    "NewsUrl": news_url,
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df[
            [
                "RosterID",
                "Team",
                "PlayerID",
                "Player",
                "Pos",
                "NFL",
                "Status",
                "Injury",
                "Body",
                "Last Updated",
                "NewsUrl",
            ]
        ]

        # --- De-dupe fix (2): if a player appears multiple times for same team, keep most severe, latest ---
        sev_rank = {"IR": 4, "OUT": 3, "DOUBTFUL": 2, "QUESTIONABLE": 1}
        inj_upper_series = df["Injury"].str.upper()
        df["__sev"] = inj_upper_series.map(sev_rank).fillna(0).astype(int)
        df["__ts"] = pd.to_datetime(df["Last Updated"], errors="coerce")

        df = (
            df.sort_values(["__sev", "__ts"], ascending=[False, False])
            .drop_duplicates(subset=["Team", "Player"], keep="first")
            .drop(columns=["__sev", "__ts"])
        )

        # Final display sort (IR > OUT > DOUBTFUL > QUESTIONABLE > others)
        priority = {"IR": 0, "OUT": 1, "DOUBTFUL": 2, "QUESTIONABLE": 3}
        inj_upper_series = df["Injury"].str.upper()
        df["__pri"] = inj_upper_series.map(priority).fillna(9)
        df = (
            df.sort_values(["__pri", "Team", "Player"])
            .drop(columns="__pri")
            .reset_index(drop=True)
        )

    return df


# Reuse the shared player-badge injury styles (theme-aware, and paired with the
# warning triangle in the markup below) so these chips match the injury badges
# shown on rosters and in the player modal.
_INJ_SEV_CLASS = {
    "IR":           "player-badge-inj-out",
    "OUT":          "player-badge-inj-out",
    "DOUBTFUL":     "player-badge-inj-d",
    "QUESTIONABLE": "player-badge-inj-q",
    "PUP":          "player-badge-inj-out",
    "NFI":          "player-badge-inj-out",
    "SUSP":         "player-badge-inj-out",
}

# Severity -> accent color (theme-aware CSS var) for the row's left bar.
_INJ_ACCENT = {
    "IR":           "var(--loss)",
    "OUT":          "var(--loss)",
    "PUP":          "var(--loss)",
    "NFI":          "var(--loss)",
    "SUSP":         "var(--loss)",
    "DOUBTFUL":     "var(--orange)",
    "QUESTIONABLE": "var(--inj-q)",
}



# Injury-status -> (dot color class, filter keyword the Activity injury filter
# matches on). PUP/NFI/SUSP read as out-for-a-while, so they group under IR.
_INJ_CAT = {
    "IR": "ir", "PUP": "ir", "NFI": "ir", "SUSP": "ir",
    "OUT": "out", "DOUBTFUL": "dbt", "QUESTIONABLE": "q",
}
_INJ_CAT_RANK = {"ir": 0, "out": 1, "dbt": 2, "q": 3, "note": 4}
_INJ_CAT_FILTER = {"ir": "IR", "out": "OUT", "q": "QUESTIONABLE"}


def render_injury_watch(df_inj: pd.DataFrame) -> str:
    """Compact per-team injury watch for the Activity rail (League Pulse).

    One row per team, ranked by injury load: the team, a severity-colored dot
    per injured player, a load bar, and the count. Each row also carries hidden
    ``.chip`` status keywords so the Activity injury filter (All / IR / Out / Q)
    shows only the teams that have a matching injury."""
    if df_inj is None or df_inj.empty:
        return ""

    def _cat(status) -> str:
        return _INJ_CAT.get(str(status or "").strip().upper(), "note")

    _has_rid = "RosterID" in df_inj.columns
    rows = []
    for team, g in df_inj.groupby("Team"):
        cats = [_cat(r.get("Injury") or r.get("Status")) for _, r in g.iterrows()]
        cats.sort(key=lambda c: _INJ_CAT_RANK.get(c, 9))
        count = len(g)
        worst = min((_INJ_CAT_RANK.get(c, 9) for c in cats), default=9)
        dots = "".join(f"<span class='act-injdot {c}'></span>" for c in cats[:8])
        keys = "".join(
            f"<span class='chip'>{w}</span>"
            for w in sorted({_INJ_CAT_FILTER[c] for c in cats if c in _INJ_CAT_FILTER})
        )
        rid = str(g["RosterID"].iloc[0]) if _has_rid and not g.empty else ""
        rows.append((count, worst, str(team), dots, keys, rid))

    max_count = max((r[0] for r in rows), default=1) or 1
    rows.sort(key=lambda r: (-r[0], r[1], r[2].lower()))

    items = []
    for count, _worst, team, dots, keys, rid in rows:
        pct = max(16, round(count / max_count * 100))
        # Open the team modal like every other team name (skip free agents,
        # which have no roster).
        if rid and team != "Free Agent":
            team_html = (
                f"<span class='act-injteam team-clickable' style='cursor:pointer;' "
                f"data-roster-id='{html.escape(rid, quote=True)}' "
                f"data-team-name='{html.escape(team, quote=True)}'>{html.escape(team)}</span>"
            )
        else:
            team_html = f"<span class='act-injteam'>{html.escape(team)}</span>"
        items.append(
            "<div class='inj-row act-injrow'>"
            "  <div class='act-injrow-l'>"
            f"    {team_html}"
            f"    <div class='act-injmeter'><i style='width:{pct}%'></i></div>"
            "  </div>"
            "  <div class='act-injrow-r'>"
            f"    <span class='act-injdots' aria-hidden='true'>{dots}</span>"
            f"    <span class='act-injcount'>{count}</span>"
            "  </div>"
            f"  <span class='act-injkeys' hidden>{keys}</span>"
            "</div>"
        )

    return (
        "<div class='card small act-injwatch' data-section='activity'>"
        "  <div class='card-header'><h3>Injury watch</h3></div>"
        f"  <div class='act-injwatch-list'>{''.join(items)}</div>"
        "</div>"
    )
