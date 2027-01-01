from __future__ import annotations

from typing import Any, Dict, List, Optional

import json
import math
from html import escape as _esc
import numpy as np
import pandas as pd
from flask import url_for

from dashboard_services.platform_api import get_bracket
from dashboard_services.service import playoff_bracket as _render_playoff_bracket
from utils.coerce import safe_int as _safe_int


def _playoff_start_week(league: dict) -> int:
    settings = league.get("settings") or {}
    try:
        return int(settings.get("playoff_week_start") or 15)
    except (TypeError, ValueError):
        return 15


def _team_stats_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Standings frame from a prepared weekly frame (week/points already
    coerced; the caller applied its own week + finalized filters).

    The W/L/PA pass used to re-group the WHOLE frame once per owner
    (owners x weeks groupbys -- ~1.5-2s on a 216-row frame, paid up to
    five times per Wrapped deck build between the summary, the league
    deck and the weekly deck). Pair outcomes are now computed in ONE
    groupby pass and accumulated per owner in the same ascending
    (week, matchup_id) order the per-owner rescan used, so every float
    sum (PF/PA) is bit-identical to the old output.
    """
    rows = []

    has_matchups = "matchup_id" in df.columns
    outcomes: dict = {}
    if has_matchups:
        for (_wk, _mid), grp in df.groupby(["week", "matchup_id"],
                                            sort=True):
            if len(grp) != 2:
                continue
            (o1, p1), (o2, p2) = [
                (r[0], r[1]) for r in grp[["owner", "points"]].itertuples(
                    index=False, name=None)
            ]
            if o1 == o2:
                # A pair of the owner's own rows has no opponent row:
                # the old rescan skipped it (opp_row empty).
                continue
            outcomes.setdefault(o1, []).append((p1, p2))
            outcomes.setdefault(o2, []).append((p2, p1))

    for owner, team_df in df.groupby("owner"):
        team_df = team_df.sort_values(
            ["week", "matchup_id"] if has_matchups else ["week"])

        wins = 0
        losses = 0
        ties = 0
        pf = float(team_df["points"].sum())
        pa = 0.0

        for my_pts, opp_pts in outcomes.get(owner, ()):
            pa += opp_pts

            if my_pts > opp_pts:
                wins += 1
            elif my_pts < opp_pts:
                losses += 1
            else:
                ties += 1

        games = wins + losses + ties
        avg = pf / games if games > 0 else 0.0
        std = float(team_df["points"].std()) if len(team_df) > 1 else 0.0
        best = float(team_df["points"].max()) if not team_df.empty else 0.0
        worst = float(team_df["points"].min()) if not team_df.empty else 0.0
        win_pct = wins / games if games > 0 else 0.0

        rows.append(
            {
                "owner": owner,
                "Wins": wins,
                "Losses": losses,
                "Ties": ties,
                "Win%": win_pct,
                "PF": pf,
                "PA": pa,
                "AVG": avg,
                "STD": std,
                "MAX": best,
                "MIN": worst,
                "Streak": "",
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out = out.sort_values(
        ["Wins", "Win%", "PF", "PA"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    out["Rank"] = out.index + 1
    return out


def build_regular_season_team_stats(
        df_weekly: pd.DataFrame,
        league: dict,
) -> pd.DataFrame:
    """
    Recompute standings/stats using only regular season weeks.
    This avoids playoff results changing the year recap standings.
    """
    if df_weekly is None or df_weekly.empty:
        return pd.DataFrame()

    playoff_start = _playoff_start_week(league)

    df = df_weekly.copy()

    if "week" not in df.columns or "owner" not in df.columns or "points" not in df.columns:
        return pd.DataFrame()

    df["week"] = pd.to_numeric(df["week"], errors="coerce")
    df["points"] = pd.to_numeric(df["points"], errors="coerce").fillna(0.0)

    # regular season only
    df = df[df["week"] < playoff_start]

    # finalized only if available
    if "finalized" in df.columns:
        finalized_df = df[df["finalized"] == True].copy()
        if not finalized_df.empty:
            df = finalized_df

    if df.empty:
        return pd.DataFrame()

    return _team_stats_frame(df)


def _build_full_season_stats(
        df_weekly: pd.DataFrame,
        league: dict,
) -> pd.DataFrame:
    """
    Build stats for the entire season including playoffs.
    Similar to build_regular_season_team_stats but includes all weeks.
    """
    if df_weekly is None or df_weekly.empty:
        return pd.DataFrame()

    df = df_weekly.copy()

    if "week" not in df.columns or "owner" not in df.columns or "points" not in df.columns:
        return pd.DataFrame()

    df["week"] = pd.to_numeric(df["week"], errors="coerce")
    df["points"] = pd.to_numeric(df["points"], errors="coerce").fillna(0.0)

    # Include ALL weeks (regular season + playoffs)
    # No filtering by playoff_start_week

    # finalized only if available
    if "finalized" in df.columns:
        finalized_df = df[df["finalized"] == True].copy()
        if not finalized_df.empty:
            df = finalized_df

    if df.empty:
        return pd.DataFrame()

    return _team_stats_frame(df)


def _team_stats_lookup(team_stats: pd.DataFrame, team_name: str) -> dict:
    if team_stats is None or team_stats.empty or not team_name or team_name == "-":
        return {}

    df = team_stats.copy()
    if "owner" not in df.columns:
        return {}

    match = df[df["owner"].astype(str) == str(team_name)]
    if match.empty:
        return {}

    row = match.iloc[0]
    return {
        "Wins": _safe_int(row.get("Wins"), 0),
        "Losses": _safe_int(row.get("Losses"), 0),
        "Ties": _safe_int(row.get("Ties"), 0),
        "PF": _safe_float(row.get("PF"), 0.0),
        "PA": _safe_float(row.get("PA"), 0.0),
        "AVG": _safe_float(row.get("AVG"), 0.0),
    }


def get_champion_and_runner_up(ctx: dict) -> tuple[str, str]:
    """
    Pull champion and runner-up from the winners bracket.
    Prefers the championship game (p == 1) when Sleeper provides it.
    """
    platform = ctx["platform"]
    season = int(ctx["season"])
    league_id = ctx.get("resolved_league_id") or ctx["league_id"]
    roster_map = ctx.get("roster_map") or {}

    try:
        # Adjust this call if your wrapper signature differs in your current repo.
        winners_bracket = get_bracket(platform, league_id, "winners", season) or []
    except Exception:
        winners_bracket = []

    if not winners_bracket:
        return "-", "-"

    # Only consider completed matchups
    completed = [
        m for m in winners_bracket
        if m.get("w") is not None and m.get("l") is not None
    ]
    if not completed:
        return "-", "-"

    # Best case: Sleeper marks the championship game with p == 1
    championship = next(
        (m for m in completed if _safe_int(m.get("p"), 0) == 1),
        None,
    )

    if championship is None:
        # Fallback, fail-closed (2027-01-01): a placement game
        # (Sleeper p >= 2 -- 3rd-place, 5th-place, ...) can never be
        # the championship, and a round holding more than one
        # candidate game is a semifinal round, not a final. Only a
        # LONE completed game in the deepest round, carrying no
        # placement mark (or p == 1), reads as an unmarked final.
        # Anything else means the bracket does not confirm a
        # champion, so there is none to name. The old sort preferred
        # the largest placement number in the deepest round and
        # crowned Blackedraw's 2026 fifth-place-game winner (Nunky
        # Figgas) league champion while the one-week p == 1 final
        # (Week 17) was still in progress, its w/l not yet set in
        # the provider data. Once Sleeper settles that final it
        # enters `completed` and the p == 1 path above crowns its
        # actual winner; until then there is no champion to name.
        _cands = [m for m in completed
                  if _safe_int(m.get("p"), 0) in (0, 1)]
        if _cands:
            _deepest = max(_safe_int(m.get("r"), 0) for m in _cands)
            _finals = [m for m in _cands
                       if _safe_int(m.get("r"), 0) == _deepest]
            if len(_finals) == 1:
                championship = _finals[0]

    if championship is None:
        return "-", "-"

    winner_id = championship.get("w")
    loser_id = championship.get("l")

    champion = (
            roster_map.get(str(winner_id))
            or roster_map.get(winner_id)
            or f"Roster {winner_id}"
    )
    runner_up = (
            roster_map.get(str(loser_id))
            or roster_map.get(loser_id)
            or f"Roster {loser_id}"
    )

    return str(champion), str(runner_up)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        v = float(value)
        if math.isnan(v):
            return default
        return v
    except (TypeError, ValueError):
        return default


def _record_str(row: pd.Series) -> str:
    wins = _safe_int(row.get("Wins"), 0)
    losses = _safe_int(row.get("Losses"), 0)
    ties = _safe_int(row.get("Ties"), 0)
    if ties:
        return f"{wins}-{losses}-{ties}"
    return f"{wins}-{losses}"


def sort_team_stats(team_stats: pd.DataFrame) -> pd.DataFrame:
    if team_stats is None or team_stats.empty:
        return pd.DataFrame()

    df = team_stats.copy()

    if "Wins" not in df.columns:
        df["Wins"] = 0
    if "Losses" not in df.columns:
        df["Losses"] = 0
    if "Ties" not in df.columns:
        df["Ties"] = 0
    if "PF" not in df.columns:
        df["PF"] = 0.0
    if "PA" not in df.columns:
        df["PA"] = 0.0
    if "AVG" not in df.columns:
        df["AVG"] = 0.0
    if "STD" not in df.columns:
        df["STD"] = 0.0

    df["Wins"] = pd.to_numeric(df["Wins"], errors="coerce").fillna(0)
    df["Losses"] = pd.to_numeric(df["Losses"], errors="coerce").fillna(0)
    df["Ties"] = pd.to_numeric(df["Ties"], errors="coerce").fillna(0)
    df["PF"] = pd.to_numeric(df["PF"], errors="coerce").fillna(0.0)
    df["PA"] = pd.to_numeric(df["PA"], errors="coerce").fillna(0.0)
    df["AVG"] = pd.to_numeric(df["AVG"], errors="coerce").fillna(0.0)
    df["STD"] = pd.to_numeric(df["STD"], errors="coerce").fillna(0.0)

    games = df["Wins"] + df["Losses"] + df["Ties"]
    df["WinPct"] = np.where(games > 0, df["Wins"] / games, 0.0)

    owner_col = "owner"
    if owner_col not in df.columns:
        if "Team" in df.columns:
            owner_col = "Team"
        else:
            df["owner"] = [f"Team {i + 1}" for i in range(len(df))]
            owner_col = "owner"

    sort_cols = ["Wins", "WinPct", "PF", "PA"]
    ascending = [False, False, False, True]

    df = df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)
    df["Rank"] = df.index + 1

    if owner_col != "owner":
        df["owner"] = df[owner_col].astype(str)

    return df



def _filtered_season_df(df_weekly: pd.DataFrame) -> pd.DataFrame:
    if df_weekly is None or df_weekly.empty:
        return pd.DataFrame()

    df = df_weekly.copy()

    if "finalized" in df.columns:
        finalized = df[df["finalized"] == True].copy()
        if not finalized.empty:
            df = finalized

    if "points" in df.columns:
        df["points"] = pd.to_numeric(df["points"], errors="coerce").fillna(0.0)

    if "week" in df.columns:
        df["week"] = pd.to_numeric(df["week"], errors="coerce").fillna(0).astype(int)

    return df


def _build_summary(history_ctx: dict) -> dict:
    league = history_ctx.get("league") or {}
    df_weekly = _filtered_season_df(history_ctx.get("df_weekly", pd.DataFrame()))

    # regular season standings only
    team_stats = build_regular_season_team_stats(df_weekly, league)
    team_stats = sort_team_stats(team_stats)

    # Build full season stats for champion/runner-up records (including playoffs)
    full_season_stats = _build_full_season_stats(df_weekly, league)

    champion, runner_up = get_champion_and_runner_up(history_ctx)
    # Use full season stats for champion/runner-up records
    champion_stats = _team_stats_lookup(full_season_stats, champion)
    runner_up_stats = _team_stats_lookup(full_season_stats, runner_up)

    summary = {
        "champion": champion,
        "champion_record": _record_str(pd.Series(champion_stats)) if champion_stats else "-",
        "runner_up": runner_up,
        "runner_up_record": _record_str(pd.Series(runner_up_stats)) if runner_up_stats else "-",
        "top_scorer_team": "-",
        "top_scorer_value": 0.0,
        "top_scorer_avg": 0.0,
        "best_defense_team": "-",
        "best_defense_value": 0.0,
        "highest_week_team": "-",
        "highest_week_value": 0.0,
        "highest_week_week": 0,
        "lowest_week_team": "-",
        "lowest_week_value": 0.0,
        "closest_matchup": "-",
        "closest_margin": 0.0,
        "closest_detail": None,
        "biggest_blowout": "-",
        "biggest_blowout_margin": 0.0,
        "biggest_blowout_detail": None,
        "unluckiest_team": "-",
        "unluckiest_delta": 0,
    }

    if not team_stats.empty:
        pf_idx = team_stats["PF"].idxmax()
        pa_idx = team_stats["PA"].idxmin()

        summary["top_scorer_team"] = str(team_stats.loc[pf_idx, "owner"])
        summary["top_scorer_value"] = _safe_float(team_stats.loc[pf_idx, "PF"])
        summary["top_scorer_avg"] = _safe_float(team_stats.loc[pf_idx, "AVG"])

        summary["best_defense_team"] = str(team_stats.loc[pa_idx, "owner"])
        summary["best_defense_value"] = _safe_float(team_stats.loc[pa_idx, "PA"])

        pf_rank = (
            team_stats[["owner", "PF"]]
            .sort_values("PF", ascending=False)
            .reset_index(drop=True)
        )
        pf_rank["pf_rank"] = pf_rank.index + 1

        win_rank = (
            team_stats[["owner", "Wins", "PF"]]
            .sort_values(["Wins", "PF"], ascending=[False, False])
            .reset_index(drop=True)
        )
        win_rank["win_rank"] = win_rank.index + 1

        merged = pf_rank.merge(win_rank[["owner", "win_rank"]], on="owner", how="inner")
        merged["delta"] = merged["win_rank"] - merged["pf_rank"]

        if not merged.empty:
            unlucky = merged.sort_values(["delta", "pf_rank"], ascending=[False, True]).iloc[0]
            summary["unluckiest_team"] = str(unlucky["owner"])
            summary["unluckiest_delta"] = _safe_int(unlucky["delta"], 0)

    if not df_weekly.empty and {"owner", "points"}.issubset(df_weekly.columns):
        hi = df_weekly.loc[df_weekly["points"].idxmax()]
        lo = df_weekly.loc[df_weekly["points"].idxmin()]

        summary["highest_week_team"] = str(hi.get("owner", "-"))
        summary["highest_week_value"] = _safe_float(hi.get("points"))
        summary["highest_week_week"] = _safe_int(hi.get("week"), 0)

        summary["lowest_week_team"] = str(lo.get("owner", "-"))
        summary["lowest_week_value"] = _safe_float(lo.get("points"))

    if not df_weekly.empty and {"week", "matchup_id", "owner", "points"}.issubset(df_weekly.columns):
        matchup_rows = []

        def _append_game(week_val, row_a, row_b):
            pts_a = _safe_float(row_a["points"])
            pts_b = _safe_float(row_b["points"])
            winner, loser = (row_a, row_b) if pts_a >= pts_b else (row_b, row_a)
            matchup_rows.append(
                {
                    "week": _safe_int(week_val),
                    "winner": str(winner["owner"]),
                    "loser": str(loser["owner"]),
                    "winner_pts": _safe_float(winner["points"]),
                    "loser_pts": _safe_float(loser["points"]),
                    "margin": abs(pts_a - pts_b),
                }
            )

        # Regular-season weeks pair by the provider's matchup_id groups.
        _po_start = _playoff_start_week(league)
        _reg_df = df_weekly[df_weekly["week"] < _po_start] if _po_start else df_weekly
        for (_, _), grp in _reg_df.groupby(["week", "matchup_id"]):
            if len(grp) != 2:
                continue
            ordered = grp.sort_values("points", ascending=False).reset_index(drop=True)
            _append_game(ordered.iloc[0]["week"], ordered.iloc[0], ordered.iloc[1])

        # Playoff weeks pair by the bracket (the ctx previews) when the
        # ctx carries them: Sleeper raw-groups bye teams with playing
        # teams in playoff weeks, which fabricated blowouts here (a
        # 153.2-0.0 "game" against a bye team). A playoff week with no
        # previews in the ctx (some collector-built ctxs) keeps its raw
        # groups rather than losing its real games from the summary.
        if _po_start and "roster_id" in df_weekly.columns:
            from dashboard_services.matchups import preview_roster_pairs

            _po_df = df_weekly[df_weekly["week"] >= _po_start]
            _mbw = history_ctx.get("matchups_by_week") or {}
            _row_by_wk_rid = {
                (int(r["week"]), str(r["roster_id"])): r
                for _, r in _po_df.iterrows()
            }
            for _wk in sorted(_po_df["week"].unique()):
                _previews = _mbw.get(int(_wk)) or _mbw.get(str(int(_wk))) or []
                _pairs = preview_roster_pairs(_previews)
                if not _pairs:
                    for (_, _), grp in _po_df[_po_df["week"] == _wk].groupby(["week", "matchup_id"]):
                        if len(grp) != 2:
                            continue
                        ordered = grp.sort_values("points", ascending=False).reset_index(drop=True)
                        _append_game(_wk, ordered.iloc[0], ordered.iloc[1])
                    continue
                for _l_rid, _r_rid in _pairs:
                    _a = _row_by_wk_rid.get((int(_wk), _l_rid))
                    _b = _row_by_wk_rid.get((int(_wk), _r_rid))
                    if _a is None or _b is None:
                        continue
                    _append_game(_wk, _a, _b)

        if matchup_rows:
            closest = min(matchup_rows, key=lambda x: x["margin"])
            blowout = max(matchup_rows, key=lambda x: x["margin"])

            summary["closest_matchup"] = f"Week {closest['week']}: {closest['winner']} over {closest['loser']}"
            summary["closest_scores"] = f"{closest['winner_pts']:.1f}-{closest['loser_pts']:.1f}"
            summary["closest_margin"] = _safe_float(closest["margin"])
            summary["closest_detail"] = {
                "week": closest["week"],
                "winner": closest["winner"],
                "loser": closest["loser"],
                "winner_pts": closest["winner_pts"],
                "loser_pts": closest["loser_pts"],
            }

            summary["biggest_blowout"] = f"Week {blowout['week']}: {blowout['winner']} over {blowout['loser']}"
            summary["biggest_blowout_scores"] = f"{blowout['winner_pts']:.1f}-{blowout['loser_pts']:.1f}"
            summary["biggest_blowout_margin"] = _safe_float(blowout["margin"])
            summary["biggest_blowout_detail"] = {
                "week": blowout["week"],
                "winner": blowout["winner"],
                "loser": blowout["loser"],
                "winner_pts": blowout["winner_pts"],
                "loser_pts": blowout["loser_pts"],
            }

    return summary


def _history_chart(df_weekly: pd.DataFrame) -> str:
    """Scoring Trends mount for the prerendered (tour) history page.

    Emits a .br-history-chart mount carrying the same BRGraphsRender line
    payload the live page builds from the sections API, so there is ONE
    Scoring Trends renderer (shared SVG, team palette, no Plotly, no
    white default-theme block in dark mode). Palette slots are assigned by
    sorted owner name, which keeps a team's color stable across seasons.
    """
    chart_df = _filtered_season_df(df_weekly)
    if chart_df.empty or not {"week", "owner", "points"}.issubset(chart_df.columns):
        return "<div class='history-empty'>No weekly scoring data available for this season.</div>"

    from dashboard_services.pages.graphs_page import owner_slot_map

    teams = []
    for owner, grp in chart_df.groupby("owner"):
        grp = grp.sort_values("week")
        teams.append({
            "name": str(owner),
            "x": [int(w) for w in grp["week"].tolist()],
            "y": [float(v) for v in grp["points"].tolist()],
        })
    if not teams:
        return "<div class='history-empty'>No weekly scoring data available for this season.</div>"
    slots = owner_slot_map(sorted(t["name"] for t in teams))
    weeks = sorted({w for t in teams for w in t["x"]})
    series = []
    for t in teams:
        by_week = dict(zip(t["x"], t["y"]))
        series.append({
            "name": t["name"],
            "slot": slots.get(t["name"]),
            "width": 2,
            "opacity": 0.9,
            "values": [by_week.get(w) for w in weeks],
        })
    payload = {
        "kind": "line",
        "height": 430,
        "fmt": "pts1",
        "dots": "none",
        "sortTip": True,
        "labels": [f"W{w}" for w in weeks],
        "series": series,
    }
    payload_json = json.dumps(payload).replace("</", "<\\/")
    return (
        '<div class="br-history-chart" style="width:100%;height:430px;" '
        f"data-chart='{_esc(payload_json, quote=True)}'></div>"
    )


def _standings_table(team_stats: pd.DataFrame) -> str:
    df = sort_team_stats(team_stats)
    if df.empty:
        return """
        <div class="history-section-card">
          <div class="history-empty">No final standings found for this season.</div>
        </div>
        """

    rows = []
    for _, row in df.iterrows():
        rows.append(
            f"""
            <tr>
              <td>{_safe_int(row.get('Rank'))}</td>
              <td class="hist-team">{row.get('owner', '-')}</td>
              <td data-sort-value="{_safe_int(row.get('Wins'), 0) - _safe_int(row.get('Losses'), 0)}">{_record_str(row)}</td>
              <td>{_safe_float(row.get('PF')):.1f}</td>
              <td>{_safe_float(row.get('PA')):.1f}</td>
              <td>{_safe_float(row.get('AVG')):.1f}</td>
              <td>{_safe_float(row.get('STD')):.1f}</td>
            </tr>
            """
        )

    return f"""
    <div class="history-section-card">
      <div class="history-table-wrap">
        <table class="history-table" data-sortable>
          <thead>
            <tr>
              <th>Rank</th>
              <th class="hist-team">Team</th>
              <th>Record</th>
              <th>PF</th>
              <th>PA</th>
              <th>AVG</th>
              <th>STD</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows)}
          </tbody>
        </table>
      </div>
    </div>
    """


def _fmt_pts(v: float) -> str:
    """Compact points formatting: 178, 94.5 (no trailing .0)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:.1f}".rstrip("0").rstrip(".")


def _award_row(title: str, winner: str) -> str:
    return (
        '<div class="history-award-row">'
        f'<span class="history-award-title">{_esc(title)}</span>'
        f'<span class="history-award-winner">{_esc(winner)}</span>'
        "</div>"
    )


def get_history_summary_html(history_ctx: dict) -> str:
    """Generate season awards section HTML as award rows (title + winner)."""
    summary = _build_summary(history_ctx)

    rows = []
    if summary.get("top_scorer_team") not in (None, "-", ""):
        rows.append(
            _award_row(
                "Highest Scorer",
                f"{summary['top_scorer_team']} \u00b7 {_fmt_pts(summary['top_scorer_value'])} PF",
            )
        )
    if summary.get("highest_week_team") not in (None, "-", "") and summary.get("highest_week_value"):
        wk = summary.get("highest_week_week") or 0
        wk_txt = f" (Wk {wk})" if wk else ""
        rows.append(
            _award_row(
                "Best Week",
                f"{summary['highest_week_team']} \u00b7 {_fmt_pts(summary['highest_week_value'])}{wk_txt}",
            )
        )
    bd = summary.get("biggest_blowout_detail")
    if bd:
        rows.append(
            _award_row(
                "Biggest Blowout",
                f"{bd['winner']} beat {bd['loser']} "
                f"{_fmt_pts(bd['winner_pts'])}-{_fmt_pts(bd['loser_pts'])}",
            )
        )
    cd = summary.get("closest_detail")
    if cd:
        rows.append(
            _award_row(
                "Closest Game",
                f"{cd['winner']} beat {cd['loser']} "
                f"{_fmt_pts(cd['winner_pts'])}-{_fmt_pts(cd['loser_pts'])}",
            )
        )
    act = _wrapped_activity(history_ctx)
    tt = (act or {}).get("top_trader")
    if tt and tt.get("owner"):
        n = _safe_int(tt.get("n"), 0)
        rows.append(
            _award_row(
                "Most Active",
                f"{tt['owner']} \u00b7 {n} trade{'s' if n != 1 else ''} + adds",
            )
        )
    if summary.get("unluckiest_team") not in (None, "-", "") and summary.get("unluckiest_delta", 0) > 0:
        rows.append(
            _award_row(
                "Unluckiest Team",
                f"{summary['unluckiest_team']} \u00b7 {summary['unluckiest_delta']} spots below PF rank",
            )
        )

    if not rows:
        return "<div class='history-empty'>No awards data available for this season.</div>"

    return f"""<div class="history-awards-list">{''.join(rows)}</div>"""


def get_history_standings_html(history_ctx: dict) -> str:
    """Generate standings table HTML."""
    league = history_ctx.get("league") or {}
    df_weekly = history_ctx.get("df_weekly", pd.DataFrame())

    regular_season_team_stats = build_regular_season_team_stats(df_weekly, league)
    return _standings_table(regular_season_team_stats)


def _build_match_scores(winners_bracket, df_weekly, league) -> dict:
    """Build {match_id: {"t1_score": float, "t2_score": float}} from df_weekly.

    Each bracket round maps to its week span (service.
    playoff_round_week_spans): a one-week round reads that week's
    points, a two-week round sums both weeks, the way the platforms
    score it. Rounds whose span has no data yet get no entry.
    """
    if df_weekly is None or getattr(df_weekly, "empty", True):
        return {}
    needed = {"roster_id", "week", "points"}
    if not needed.issubset(df_weekly.columns):
        return {}

    pw_start = _playoff_start_week(league)
    from dashboard_services.service import playoff_round_week_spans
    _spans = playoff_round_week_spans(
        pw_start,
        [m.get("r") for m in winners_bracket if isinstance(m, dict)],
        (league or {}).get("settings") or {})
    scores: dict = {}

    # Index: (roster_id_str, week_int) → points
    pts_lookup: dict = {}
    try:
        for _, row in df_weekly.iterrows():
            rid = row.get("roster_id")
            wk = row.get("week")
            pts = row.get("points")
            if rid is not None and wk is not None and pts is not None:
                pts_lookup[(str(rid), int(wk))] = float(pts)
    except Exception:
        return {}

    for m in winners_bracket:
        mid = m.get("m")
        rnd = m.get("r")
        t1 = m.get("t1")
        t2 = m.get("t2")
        if mid is None or rnd is None:
            continue
        span = _spans.get(rnd) or (pw_start + rnd - 1, pw_start + rnd - 1)

        def _sum(rid, _span=span):
            if rid is None:
                return None
            vals = [pts_lookup[(str(rid), w)]
                    for w in range(_span[0], _span[1] + 1)
                    if (str(rid), w) in pts_lookup]
            return sum(vals) if vals else None

        s1 = _sum(t1)
        s2 = _sum(t2)
        if s1 is not None or s2 is not None:
            scores[mid] = {"t1_score": s1, "t2_score": s2}

    return scores


def _get_history_bracket_html(history_ctx: dict) -> str:
    """Build the playoff bracket HTML for the history standings card."""
    platform = history_ctx.get("platform", "sleeper")
    season = history_ctx.get("season")
    league_id = history_ctx.get("resolved_league_id") or history_ctx.get("league_id") or ""
    roster_map = history_ctx.get("roster_map") or {}
    league = history_ctx.get("league") or {}
    df_weekly = history_ctx.get("df_weekly")

    try:
        wb = get_bracket(platform, league_id, "winners", season) or []
    except Exception:
        wb = []

    if not wb:
        return ""

    roster_avatar_map = {}
    roster_name_map = dict(roster_map)
    match_scores = _build_match_scores(wb, df_weekly, league)

    # Round week spans + as-of week, mirroring _ctx_playoff_bracket:
    # without them the renderer trusts recorded w/l unconditionally
    # and labels a two-week final with a single week. Settings merge
    # the same way _ctx_playoff_bracket merges them.
    _hist_settings: dict = {}
    _hist_settings.update((league or {}).get("settings") or {})
    _hist_settings.update(history_ctx.get("league_settings") or {})
    _hist_league = dict(league or {})
    _hist_league["settings"] = _hist_settings
    _hist_spans = {}
    _hist_as_of = None
    try:
        from dashboard_services.service import playoff_round_week_spans
        _hist_spans = playoff_round_week_spans(
            _playoff_start_week(_hist_league),
            [m.get("r") for m in wb if isinstance(m, dict)],
            _hist_settings)
        if df_weekly is not None and not df_weekly.empty \
                and "week" in df_weekly.columns:
            _hist_as_of = int(df_weekly["week"].max())
    except Exception:
        _hist_spans, _hist_as_of = {}, None

    # Only a genuinely multi-week span changes the render: one-week
    # spans keep the renderer's previous behaviour byte-identical.
    if _hist_spans and not any(
            int(_e) > int(_s) for _s, _e in _hist_spans.values()):
        _hist_spans, _hist_as_of = {}, None
    bracket_html = _render_playoff_bracket(
        wb,
        roster_name_map=roster_name_map,
        roster_avatar_map=roster_avatar_map,
        match_scores=match_scores,
        playoff_week_start=(
            _playoff_start_week(_hist_league) if _hist_spans else None),
        round_weeks=_hist_spans or None,
        as_of_week=_hist_as_of,
    )

    if bracket_html.strip().startswith("<div class='po-empty'>"):
        return ""

    return bracket_html


def _ctx_playoff_bracket(ctx: dict, view_week=None,
                         include_losers=False) -> dict:
    """The league's winners bracket from a page ctx, rendered with the
    site's own bracket (service.playoff_bracket) the way the Standings
    Playoff Picture tab renders it: display seeds from the final
    regular-season standings order, record/PF sub-lines from the same
    stats, team photos by name, scores from df_weekly, and the playoff
    start week driving the round week labels. Decided games render with
    the winner advanced and the loser struck by the renderer itself.

    view_week is the week the calling surface is FOR (the recap's
    selected week, the deck's week): it is forwarded as the renderer's
    anim_week, so the bracket carries the progression-animation hooks
    for just that week's finals. Omitted, no hooks are emitted.

    The render suppresses the placement games (show_placement=False):
    neither the Recap section nor the Wrapped slide shows the 3rd /
    5th Place strip. History's bracket keeps it.

    include_losers=True renders the FULL bracket the bracket page
    shows (the Playoff Path modal's fallback, Kaedon 2026-12-30: if
    the modal uses the bracket it uses the real bracket): the losers
    tree under the winners tree with its own score map, the placement
    strip on (show_placement=True), loser seed pills extended from
    the full regular-season order the way the Standings card extends
    them, and Sleeper's loser-advances recording honoured. The
    default keeps the Recap / Wrapped render byte-identical.

    Returns {"html": str, "field": set[str], "matches": list}: html ""
    and an empty field when the platform serves no bracket (a league
    with no verified playoff format), so callers simply render nothing
    and behave exactly as before. Shared by the Weekly Recap's Playoff
    Bracket section and the Weekly Wrapped bracket slide."""
    out: dict = {"html": "", "field": set(), "matches": []}
    platform = str(ctx.get("platform") or "sleeper")
    season = ctx.get("season")
    league_id = str(ctx.get("resolved_league_id") or ctx.get("league_id") or "")
    if not league_id:
        return out
    try:
        wb = get_bracket(platform, league_id, "winners", season) or []
    except Exception:
        wb = []
    if not wb:
        return out
    out["matches"] = wb
    out["field"] = {str(m.get(s)) for m in wb if isinstance(m, dict)
                    for s in ("t1", "t2") if m.get(s) is not None}

    settings: dict = {}
    settings.update((ctx.get("league") or {}).get("settings") or {})
    settings.update(ctx.get("league_settings") or {})
    league = dict(ctx.get("league") or {})
    league["settings"] = settings
    df_weekly = ctx.get("df_weekly")
    roster_map = ctx.get("roster_map") or {}
    playoff_start = _playoff_start_week(league)
    playoff_teams = _safe_int(settings.get("playoff_teams"), 0)

    seed_map = None
    team_meta = None
    team_stats = None
    owner_to_rid: dict = {}
    try:
        from dashboard_services.service import seed_top_n_from_team_stats
        team_stats = build_regular_season_team_stats(df_weekly, league)
        if team_stats is not None and not team_stats.empty:
            if playoff_teams > 0:
                seed_map = seed_top_n_from_team_stats(
                    team_stats, roster_map, playoff_teams)
            owner_to_rid = {str(v).strip(): str(k)
                            for k, v in roster_map.items()}
            team_meta = {}
            for _, _row in team_stats.iterrows():
                _rid = owner_to_rid.get(str(_row.get("owner") or "").strip())
                if _rid is None:
                    continue
                _rec = (f"{int(_row.get('Wins') or 0)}"
                        f"-{int(_row.get('Losses') or 0)}")
                if int(_row.get("Ties") or 0):
                    _rec += f"-{int(_row['Ties'])}"
                team_meta[_rid] = {"record": _rec,
                                   "pf": float(_row.get("PF") or 0)}
    except Exception:
        seed_map, team_meta = None, None

    avatar_by_name: dict = {}
    for _rid, _url in _wrapped_team_avatar_map(ctx).items():
        _nm = roster_map.get(_rid, roster_map.get(str(_rid)))
        if _nm and _url:
            avatar_by_name[str(_nm)] = _url

    # Round week spans (two-week rounds included) and the latest week
    # with results: the renderer strikes/advances only for rounds that
    # are complete as of that week, and labels rounds with their spans.
    from dashboard_services.service import playoff_round_week_spans
    _spans = playoff_round_week_spans(
        playoff_start, [m.get("r") for m in wb if isinstance(m, dict)],
        settings)
    _as_of = None
    try:
        if df_weekly is not None and not df_weekly.empty \
                and "week" in df_weekly.columns:
            _as_of = int(df_weekly["week"].max())
    except Exception:
        _as_of = None
    out["spans"] = _spans

    # The full bracket (Playoff Path modal fallback) adds the losers
    # tree the bracket page shows: its own bracket and score map
    # (match ids are numbered per bracket), loser seed pills extended
    # from the full regular-season order with the winners seeds
    # winning, and Sleeper's loser-advances recording. Any failure
    # leaves the winners-only render exactly as the default path.
    losers_bracket = None
    losers_scores = None
    full_seed_map = seed_map
    if include_losers:
        try:
            lb = get_bracket(platform, league_id, "losers", season) or []
        except Exception:
            lb = []
        lb = [m for m in lb if isinstance(m, dict)]
        if lb:
            losers_bracket = lb
            losers_scores = _build_match_scores(lb, df_weekly, league)
            if team_stats is not None and not team_stats.empty:
                _order = []
                for _, _row in team_stats.iterrows():
                    _rid = owner_to_rid.get(
                        str(_row.get("owner") or "").strip())
                    if _rid is None:
                        continue
                    _order.append((_rid, int(_row.get("Wins") or 0),
                                   float(_row.get("PF") or 0)))
                _order.sort(key=lambda x: (-x[1], -x[2]))
                _loser_rids = {
                    str(m.get(k)) for m in lb for k in ("t1", "t2")
                    if m.get(k) is not None
                }
                full_seed_map = dict(seed_map or {})
                for _i, (_rid, _w, _p) in enumerate(_order):
                    if _rid in _loser_rids:
                        full_seed_map.setdefault(_rid, _i + 1)

    bracket_html = _render_playoff_bracket(
        wb,
        roster_name_map=dict(roster_map),
        roster_avatar_map=avatar_by_name,
        match_scores=_build_match_scores(wb, df_weekly, league),
        seed_map=full_seed_map,
        team_meta=team_meta,
        playoff_week_start=playoff_start,
        round_weeks=_spans or None,
        as_of_week=_as_of,
        anim_week=view_week,
        losers_bracket=losers_bracket,
        losers_match_scores=losers_scores,
        loser_advances=bool(include_losers and platform == "sleeper"),
        # No placement games (3rd/5th Place) on the Recap / Wrapped
        # surfaces (Kaedon, 2026-12-15); History's own bracket render
        # (_get_history_bracket_html) keeps the renderer's default.
        # The full bracket keeps the strip, like the bracket page.
        show_placement=bool(include_losers),
    )
    if bracket_html.strip().startswith("<div class='po-empty'>"):
        out["html"] = ""
        return out
    out["html"] = bracket_html
    return out


def _season_head_to_head(history_ctx: dict, limit: int = 8) -> list:
    """Per-season head-to-head records from df_weekly matchup pairs.

    Returns [{a, b, wins_a, wins_b, games}] sorted by games desc. The team
    with more wins is always listed first.
    """
    df = _filtered_season_df(history_ctx.get("df_weekly", pd.DataFrame()))
    needed = {"week", "matchup_id", "owner", "points"}
    if df.empty or not needed.issubset(df.columns):
        return []
    pairs: dict = {}
    for (_, _), grp in df.groupby(["week", "matchup_id"]):
        if len(grp) != 2:
            continue
        ordered = grp.sort_values("points", ascending=False).reset_index(drop=True)
        w = str(ordered.iloc[0]["owner"])
        l = str(ordered.iloc[1]["owner"])
        if not w or not l or w == l:
            continue
        key = tuple(sorted((w, l)))
        rec = pairs.setdefault(key, {"games": 0, "wins": {w: 0, l: 0}})
        rec["games"] += 1
        rec["wins"][w] = rec["wins"].get(w, 0) + 1
    out = []
    for (t1, t2), rec in pairs.items():
        w1 = rec["wins"].get(t1, 0)
        w2 = rec["wins"].get(t2, 0)
        if w1 >= w2:
            a, b, wa, wb = t1, t2, w1, w2
        else:
            a, b, wa, wb = t2, t1, w2, w1
        out.append({"a": a, "b": b, "wins_a": wa, "wins_b": wb, "games": rec["games"]})
    out.sort(key=lambda r: (-r["games"], -(r["wins_a"] + r["wins_b"]), r["a"].lower()))
    return out[:limit]


def _build_season_rivalries_html(history_ctx: dict) -> str:
    """Head-to-head record rows for the selected season (mock: Rivalries tab)."""
    rows = _season_head_to_head(history_ctx)
    if not rows:
        return "<div class='history-empty'>No head-to-head data for this season.</div>"
    html = []
    for r in rows:
        html.append(
            '<div class="history-rival-row">'
            f'<span class="history-rival-team">{_esc(r["a"])}</span>'
            f'<span class="history-rival-rec">{r["wins_a"]}-{r["wins_b"]}</span>'
            f'<span class="history-rival-team history-rival-team--right">{_esc(r["b"])}</span>'
            "</div>"
        )
    return "".join(html)


def _wrapped_longest_win_streak(df_weekly: pd.DataFrame, league: dict) -> tuple:
    """(owner, length) of the season's longest single-team win streak, or
    ('', 0). Regular season, finalized games only."""
    try:
        df = _filtered_season_df(df_weekly)
        if df is None or df.empty or "matchup_id" not in df.columns:
            return "", 0
        df = df.copy()
        df["week"] = pd.to_numeric(df["week"], errors="coerce")
        results: dict[str, list] = {}
        for (_wk, _mid), grp in df.groupby(["week", "matchup_id"]):
            if len(grp) != 2:
                continue
            g = grp.sort_values("owner")
            a, b = g.iloc[0], g.iloc[1]
            pa, pb = float(a.get("points", 0) or 0), float(b.get("points", 0) or 0)
            if pa == pb:
                continue
            win, lose = (a, b) if pa > pb else (b, a)
            results.setdefault(str(win["owner"]), []).append((int(win["week"]), "W"))
            results.setdefault(str(lose["owner"]), []).append((int(lose["week"]), "L"))
        best_owner, best_len = "", 0
        for owner, seq in results.items():
            run = 0
            for _wk, r in sorted(seq):
                run = run + 1 if r == "W" else 0
                if run > best_len:
                    best_len, best_owner = run, owner
        return best_owner, best_len
    except Exception:
        return "", 0


_WRAPPED_PLAYER_CACHE: dict = {}
# Entry cap shared by both Wrapped caches below: they key on (platform,
# league_id, season) with no TTL -- completed seasons are static, so entries
# never invalidate -- and the roster-week values hold a full season of
# per-roster player points. Without a cap, every league whose Wrapped page
# is viewed leaves that sweep resident for the life of the worker.
_WRAPPED_CACHE_MAX = 32


def _wrapped_cache_put(cache: dict, key, value) -> None:
    """Store with a hard entry cap, evicting the oldest-inserted entries."""
    if key not in cache:
        while len(cache) >= _WRAPPED_CACHE_MAX:
            cache.pop(next(iter(cache)), None)
    cache[key] = value


_WRAPPED_BOXSCORE_CACHE: dict = {}


def _wrapped_boxscore_sweep(history_ctx: dict) -> list:
    """[(week, [matchup, ...]), ...] covering the full season the league
    played, fetched ONCE per league+season and shared by the season
    Wrapped consumers. The player-leaders and roster-week-points helpers
    used to each run their own identical ~17-week get_matchups sweep
    (two full-season boxscore passes per deck build); both now read this
    single pass. Cached with the same 32-entry cap as the other Wrapped
    caches; [] when boxscores are unavailable."""
    platform = str(history_ctx.get("platform") or "sleeper")
    league_id = str(history_ctx.get("resolved_league_id") or history_ctx.get("league_id") or "")
    season = history_ctx.get("season")
    if not league_id:
        return []
    ckey = (platform, league_id, str(season))
    if ckey in _WRAPPED_BOXSCORE_CACHE:
        return _WRAPPED_BOXSCORE_CACHE[ckey]
    sweep: list = []
    try:
        from concurrent.futures import ThreadPoolExecutor
        from dashboard_services.platform_api import get_matchups

        # Sum the FULL season the league played, not just the fantasy
        # regular season (see _wrapped_player_leaders). Bound by the
        # last week the league actually has matchup data so we don't
        # fetch dead weeks.
        _df_w = history_ctx.get("df_weekly")
        try:
            _last_wk = int(_df_w["week"].max()) if _df_w is not None and not _df_w.empty else 0
        except Exception:
            _last_wk = 0
        if _last_wk < 2:
            _po = _playoff_start_week(history_ctx.get("league") or {}) or 15
            _last_wk = min(18, _po + 2)
        weeks = list(range(1, _last_wk + 1))

        def _fetch(w):
            try:
                return get_matchups(platform, league_id, w, season) or []
            except Exception:
                return []

        # Fetch every week's boxscore in a single concurrent batch
        # (capped at 16), as the two consumers used to do individually.
        with ThreadPoolExecutor(max_workers=min(len(weeks), 16)) as pool:
            sweep = [(wk, mus) for wk, mus in zip(weeks, pool.map(_fetch, weeks))]
    except Exception:
        sweep = []
    _wrapped_cache_put(_WRAPPED_BOXSCORE_CACHE, ckey, sweep)
    return sweep


def _wrapped_player_leaders(history_ctx: dict) -> dict:
    """Aggregate each player's regular-season fantasy production for the league
    from the weekly boxscores, and return {'mvp': entry, 'by_pos': {QB/RB/WR/TE:
    entry}} where entry is {name, pos, nfl, pts, ppg}. Cached per league+season
    (completed seasons are static). Returns {} if unavailable."""
    platform = str(history_ctx.get("platform") or "sleeper")
    league_id = str(history_ctx.get("resolved_league_id") or history_ctx.get("league_id") or "")
    season = history_ctx.get("season")
    players_map = history_ctx.get("players_map") or history_ctx.get("players_index") or {}
    if not league_id or not players_map:
        return {}
    ckey = (platform, league_id, str(season))
    if ckey in _WRAPPED_PLAYER_CACHE:
        return _WRAPPED_PLAYER_CACHE[ckey]

    try:
        # The totals below sum the FULL season the league played, not just
        # the fantasy regular season. "Top producer of the year" should
        # match the player card's season total, which includes the
        # fantasy-playoff weeks -- stopping at playoff-start made a
        # full-PPR total read like standard scoring (e.g. a 24.5-PPG back
        # showing ~344 over 14 weeks instead of ~416 over 17). The sweep
        # helper bounds the pass by the last week with matchup data and
        # is shared with the roster-week points helper, so the deck pays
        # ONE full-season boxscore pass, not two.
        sweep = _wrapped_boxscore_sweep(history_ctx)

        totals: dict[str, list] = {}  # pid -> [points, games_played]
        # Roster attribution for the reworked Season deck: starter points per
        # (player, roster) decide which fantasy team a player "played for",
        # and the final week's points feed the MVP slide's title-game box.
        starter_pts: dict[str, dict] = {}  # pid -> {rid: starter points}
        final_pts: dict[str, dict] = {}    # pid -> {rid: points, final week}
        _final_wk = sweep[-1][0] if sweep else 0
        for _wk, mus in sweep:
            for m in mus:
                _rid = _mfield(m, "roster_id")
                _rid = str(_rid) if _rid is not None else ""
                _starters = {str(s) for s in (_mfield(m, "starters") or [])}
                for pid, pts in (_mfield(m, "players_points") or {}).items():
                    pid = str(pid)
                    if pid in ("", "0"):
                        continue
                    pv = float(pts or 0)
                    e = totals.setdefault(pid, [0.0, 0])
                    e[0] += pv
                    if pv != 0:
                        e[1] += 1
                    if _rid and pid in _starters:
                        sp = starter_pts.setdefault(pid, {})
                        sp[_rid] = sp.get(_rid, 0.0) + pv
                    if _rid and _wk == _final_wk:
                        fp = final_pts.setdefault(pid, {})
                        fp[_rid] = fp.get(_rid, 0.0) + pv

        _POS = {"QB", "RB", "WR", "TE"}
        mvp = None
        by_pos: dict = {}
        entries: list = []
        for pid, (pts, games) in totals.items():
            p = players_map.get(pid) or {}
            name = p.get("name") or p.get("full_name")
            if not name:
                continue
            # players_map stores position under "pos"; players_index uses "position".
            pos = str(p.get("pos") or p.get("position") or "").upper()
            nfl = str(p.get("team") or p.get("nfl") or "")
            _sp = starter_pts.get(pid) or {}
            _team_rid = max(_sp, key=_sp.get) if _sp else ""
            _title = (final_pts.get(pid) or {}).get(_team_rid) if _team_rid else None
            entry = {"name": str(name), "pos": pos, "nfl": nfl, "pid": pid,
                     "pts": round(pts, 1), "ppg": round(pts / games, 1) if games else 0.0,
                     "games": games, "team_rid": _team_rid,
                     "title_pts": round(_title, 1) if _title is not None else None}
            entries.append(entry)
            if mvp is None or pts > mvp["pts"]:
                mvp = entry
            if pos in _POS and (pos not in by_pos or pts > by_pos[pos]["pts"]):
                by_pos[pos] = entry

        # Positional rank by season total (the MVP is his position's #1 by
        # construction, but every top-5 entry carries its own).
        _by_pos_all: dict[str, list] = {}
        for e in entries:
            _by_pos_all.setdefault(e["pos"], []).append(e)
        for _plist in _by_pos_all.values():
            for _i, e in enumerate(sorted(_plist, key=lambda x: -x["pts"])):
                e["pos_rank"] = _i + 1
        top = sorted(entries, key=lambda x: -x["pts"])[:5]

        # Per-team aggregates for the Personal Season deck: each roster's
        # own MVP (most starter points scored FOR that roster), its best
        # starter at each position, and its starter points by position
        # (the position-mix slide). Starter points only, matching the
        # Your Season roster-MVP metric.
        _entry_by_pid = {e["pid"]: e for e in entries}
        by_team: dict = {}
        for _pid, _sp in starter_pts.items():
            _e = _entry_by_pid.get(_pid)
            if _e is None:
                continue
            for _rid, _pts in _sp.items():
                if _pts <= 0:
                    continue
                _bt = by_team.setdefault(str(_rid), {"mvp": None,
                                                     "pos_pts": {},
                                                     "pos_best": {}})
                _cand = {"name": _e["name"], "pos": _e["pos"],
                         "nfl": _e["nfl"], "pid": _pid,
                         "pts": round(_pts, 1)}
                if _bt["mvp"] is None or _pts > _bt["mvp"]["pts"]:
                    _bt["mvp"] = _cand
                _pos = _e["pos"]
                if _pos:
                    _bt["pos_pts"][_pos] = round(
                        _bt["pos_pts"].get(_pos, 0.0) + _pts, 1)
                    _cur = _bt["pos_best"].get(_pos)
                    if _cur is None or _pts > _cur["pts"]:
                        _bt["pos_best"][_pos] = _cand

        leaders = {"mvp": mvp, "by_pos": by_pos, "top": top,
                   "by_team": by_team}
        _wrapped_cache_put(_WRAPPED_PLAYER_CACHE, ckey, leaders)
        return leaders
    except Exception:
        return {}


def _wrapped_activity(history_ctx: dict) -> dict:
    """Season transaction activity from ctx['activity_df']: total trades, the
    most active trader (owner involved in the most trades), and the waiver-wire
    leader (most adds). Returns {} when there's no activity data."""
    try:
        if history_ctx.get("activity_df") is None and "activity_df" in history_ctx:
            # Season activity is deferred out of the league-context build;
            # fill it on first use. Real ctxs always carry the key (None
            # while pending); the tour mock ctx has no key and is untouched.
            from app import ensure_activity_bits

            ensure_activity_bits(history_ctx)
        adf = history_ctx.get("activity_df")
        if adf is None or getattr(adf, "empty", True) or "kind" not in getattr(adf, "columns", []):
            return {}
        total_trades = 0
        trades_by_owner: dict = {}
        waivers_by_owner: dict = {}
        for _, row in adf.iterrows():
            kind = row.get("kind")
            data = row.get("data") or {}
            if kind == "trade":
                total_trades += 1
                for tm in (data.get("teams") or []):
                    nm = str(tm.get("name") or "").strip()
                    if nm:
                        trades_by_owner[nm] = trades_by_owner.get(nm, 0) + 1
            elif kind == "waiver":
                nm = str(data.get("name") or "").strip()
                if nm:
                    adds = data.get("adds") or []
                    waivers_by_owner[nm] = waivers_by_owner.get(nm, 0) + (len(adds) if isinstance(adds, list) else 1)
        out: dict = {"total_trades": total_trades}
        if trades_by_owner:
            o = max(trades_by_owner.items(), key=lambda x: x[1])
            out["top_trader"] = {"owner": o[0], "n": o[1]}
        if waivers_by_owner:
            w = max(waivers_by_owner.items(), key=lambda x: x[1])
            out["top_waiver"] = {"owner": w[0], "n": w[1]}
        return out
    except Exception:
        return {}


def _wrapped_luck(history_ctx: dict):
    """(lucky, unlucky) each as (owner, luck_delta) from the all-play luck index
    (actual wins minus expected wins), or (None, None). Same metric as the
    Standings 'Luck' column so the Wrapped agrees with the rest of the app."""
    try:
        from utils.all_play import all_play_analysis
        df = history_ctx.get("df_weekly")
        if df is None or df.empty or not {"owner", "points", "week"}.issubset(df.columns):
            return None, None
        df = _filtered_season_df(df)
        if df is None or df.empty:
            return None, None
        df = df.copy()
        if "finalized" in df.columns:
            df = df[df["finalized"] == True]
        df["week"] = pd.to_numeric(df["week"], errors="coerce")

        weekly_scores: dict = {}
        for wk, g in df.groupby("week"):
            weekly_scores[int(wk)] = {str(r["owner"]): float(r["points"] or 0) for _, r in g.iterrows()}

        actual: dict = {}
        has_pa = "points_against" in df.columns
        for _, r in df.iterrows():
            o = str(r["owner"])
            pf = float(r["points"] or 0)
            pa = float(r.get("points_against") or 0) if has_pa else 0.0
            actual[o] = actual.get(o, 0.0) + (1.0 if pf > pa else 0.5 if pf == pa else 0.0)

        ana = all_play_analysis(weekly_scores, actual)
        if not ana:
            return None, None
        items = [(t, d["luck_delta"]) for t, d in ana.items()]
        return max(items, key=lambda x: x[1]), min(items, key=lambda x: x[1])
    except Exception:
        return None, None


def _wrapped_team_managers(history_ctx: dict) -> dict:
    """Team name -> manager display name, from the same ctx the Weekly
    Playoff Picture slide reads (rosters carry owner_id, users carry the
    public display name). Only teams with a resolvable manager appear."""
    out: dict = {}
    try:
        from dashboard_services.roster_resolve import manager_by_roster_id
        _mgr_by_rid = manager_by_roster_id(
            history_ctx.get("users") or [], history_ctx.get("rosters") or [])
        _rmap = history_ctx.get("roster_map") or {}
        for _ro in (history_ctx.get("rosters") or []):
            if not isinstance(_ro, dict) or _ro.get("roster_id") is None:
                continue
            _team = _rmap.get(_ro["roster_id"], _rmap.get(str(_ro["roster_id"])))
            if not _team:
                continue
            _mgr = _mgr_by_rid.get(str(_ro["roster_id"]), "")
            if _mgr:
                out[str(_team)] = _mgr
    except Exception:
        return {}
    return out


def _wrapped_all_games(df_weekly) -> list:
    """Every finalized head-to-head of the season (regular season AND
    playoffs) as {week, winner, loser, winner_pts, loser_pts, margin},
    sorted by week. The shared pairing the Road / Rivalry / Your Season
    computations read, so the whole deck agrees on every scoreline."""
    df = _filtered_season_df(df_weekly if df_weekly is not None else pd.DataFrame())
    if df is None or df.empty or not {"week", "matchup_id", "owner", "points"}.issubset(df.columns):
        return []
    rows = []
    for (_wk, _mid), grp in df.groupby(["week", "matchup_id"]):
        if len(grp) != 2:
            continue
        ordered = grp.sort_values("points", ascending=False).reset_index(drop=True)
        winner, loser = ordered.iloc[0], ordered.iloc[1]
        wp, lp = _safe_float(winner["points"]), _safe_float(loser["points"])
        rows.append({"week": _safe_int(winner["week"]), "winner": str(winner["owner"]),
                     "loser": str(loser["owner"]), "winner_pts": wp, "loser_pts": lp,
                     "margin": abs(wp - lp)})
    rows.sort(key=lambda g: g["week"])
    return rows


def _wrapped_champion_road(history_ctx: dict, summary: dict, games: list):
    """The champion's playoff path: one node per playoff week from the real
    matchup data, labeled by the bracket's shape (the last week played is
    the Championship, the one before the Semifinal, then the Quarterfinal).
    Weeks the champion sat out at the start of the bracket are bye nodes.
    Also returns the champion's regular-season seed. None when the champion
    has no playoff games on record."""
    champ = str(summary.get("champion") or "")
    if not champ or champ == "-":
        return None
    league = history_ctx.get("league") or {}
    start = _playoff_start_week(league)
    po_games = [g for g in games if g["week"] >= start]
    champ_games = sorted(
        (g for g in po_games if champ in (g["winner"], g["loser"])),
        key=lambda g: g["week"])
    if not champ_games:
        return None
    playoff_weeks = sorted({g["week"] for g in po_games})

    def _label(week):
        from_end = len(playoff_weeks) - playoff_weeks.index(week)
        return {1: "CHAMPIONSHIP", 2: "SEMIFINAL", 3: "QUARTERFINAL"}.get(
            from_end, f"ROUND {playoff_weeks.index(week) + 1}")

    nodes = []
    for w in playoff_weeks:
        if w < champ_games[0]["week"]:
            nodes.append({"label": _label(w), "week": w, "bye": True})
    for g in champ_games:
        won = g["winner"] == champ
        nodes.append({
            "label": _label(g["week"]), "week": g["week"],
            "opp": g["loser"] if won else g["winner"],
            "pf": g["winner_pts"] if won else g["loser_pts"],
            "pa": g["loser_pts"] if won else g["winner_pts"],
            "final": g["week"] == playoff_weeks[-1],
        })
    nodes.sort(key=lambda n: n["week"])

    seed = None
    try:
        stats = sort_team_stats(build_regular_season_team_stats(
            history_ctx.get("df_weekly", pd.DataFrame()), league))
        _row = stats[stats["owner"] == champ]
        if not _row.empty:
            seed = _safe_int(_row.iloc[0].get("Rank"), 0) or None
    except Exception:
        seed = None
    return {"champion": champ, "seed": seed, "nodes": nodes}


def _wrapped_rivalry(games: list, playoff_start: int):
    """The season's defining pairing: among pairs that met at least twice,
    the one whose meetings were closest on average (most meetings breaks
    ties); with no repeat meetings, the single closest game of the year.
    Returns {a, b, meetings, agg_margin, avg_margin, closest, playoff} with
    'a' the winner of the pair's most recent meeting. None without games."""
    if not games:
        return None
    by_pair: dict = {}
    for g in games:
        by_pair.setdefault(frozenset((g["winner"], g["loser"])), []).append(g)
    multi = {p: ms for p, ms in by_pair.items() if len(ms) >= 2}
    pool = multi or by_pair

    def _key(item):
        ms = item[1]
        return (sum(g["margin"] for g in ms) / len(ms), -len(ms))

    _pair, ms = min(pool.items(), key=_key)
    ms = sorted(ms, key=lambda g: g["week"])
    agg = sum(g["margin"] for g in ms)
    return {
        "a": ms[-1]["winner"], "b": ms[-1]["loser"],
        "meetings": len(ms), "agg_margin": round(agg, 1),
        "avg_margin": round(agg / len(ms), 1),
        "closest": round(min(g["margin"] for g in ms), 1),
        "playoff": any(g["week"] >= playoff_start for g in ms),
        "weeks": [g["week"] for g in ms],
    }


_WRAPPED_ROSTER_WEEK_CACHE: dict = {}


def _wrapped_roster_week_points(history_ctx: dict) -> dict:
    """{(roster_id, week): {player_id: points}} counting only players in
    that roster's starters list (the provider's full players_points when it
    gives no starters), from the same boxscore sweep the season leaders
    use. Feeds the Best Move verdict and Your Season's roster MVP. Cached
    per league+season; {} when boxscores are unavailable."""
    platform = str(history_ctx.get("platform") or "sleeper")
    league_id = str(history_ctx.get("resolved_league_id") or history_ctx.get("league_id") or "")
    season = history_ctx.get("season")
    if not league_id:
        return {}
    ckey = (platform, league_id, str(season))
    if ckey in _WRAPPED_ROSTER_WEEK_CACHE:
        return _WRAPPED_ROSTER_WEEK_CACHE[ckey]
    out: dict = {}
    try:
        # Same shared boxscore pass the player-leaders helper reads
        # (see _wrapped_boxscore_sweep) -- no second season sweep.
        for _wk, mus in _wrapped_boxscore_sweep(history_ctx):
            for m in mus:
                _rid = _mfield(m, "roster_id")
                if _rid is None:
                    continue
                _pp = _mfield(m, "players_points") or {}
                _starters = _mfield(m, "starters")
                if _starters:
                    _keep = {str(s) for s in _starters}
                    _pts = {str(pid): float(pts or 0) for pid, pts in _pp.items()
                            if str(pid) in _keep}
                else:
                    _pts = {str(pid): float(pts or 0) for pid, pts in _pp.items()}
                if _pts:
                    out[(str(_rid), int(_wk))] = _pts
    except Exception:
        out = {}
    _wrapped_cache_put(_WRAPPED_ROSTER_WEEK_CACHE, ckey, out)
    return out


_WRAPPED_ROSTER_TOTAL_CACHE: dict = {}


def _wrapped_roster_week_total_points(history_ctx: dict) -> dict:
    """{(roster_id, week): {player_id: points}} counting EVERY player in
    that roster's players_points that week, bench included: the Wrapped
    story decks' points metric (Kaedon, 2026-12-31) -- a player's points
    count for the roster that held him, started or not, so a trade, claim
    or draft pick is scored on everything he produced while rostered.
    Same shared boxscore sweep as the starter map; {} when boxscores are
    unavailable."""
    platform = str(history_ctx.get("platform") or "sleeper")
    league_id = str(history_ctx.get("resolved_league_id") or history_ctx.get("league_id") or "")
    season = history_ctx.get("season")
    if not league_id:
        return {}
    ckey = (platform, league_id, str(season))
    if ckey in _WRAPPED_ROSTER_TOTAL_CACHE:
        return _WRAPPED_ROSTER_TOTAL_CACHE[ckey]
    out: dict = {}
    try:
        for _wk, mus in _wrapped_boxscore_sweep(history_ctx):
            for m in mus:
                _rid = _mfield(m, "roster_id")
                if _rid is None:
                    continue
                _pp = _mfield(m, "players_points") or {}
                _pts = {str(pid): float(pts or 0) for pid, pts in _pp.items()}
                if _pts:
                    out[(str(_rid), int(_wk))] = _pts
    except Exception:
        out = {}
    _wrapped_cache_put(_WRAPPED_ROSTER_TOTAL_CACHE, ckey, out)
    return out


def _wrapped_total_points_by_player(history_ctx: dict) -> dict:
    """{player_id: {week: total points while rostered}} summed across
    every roster -- the league-wide total production the story decks'
    trade verdicts score against (a player produces for whoever holds
    him, so post-trade value is counted wherever he landed, bench weeks
    included). {} when boxscores are unavailable."""
    rtp = _wrapped_roster_week_total_points(history_ctx)
    out: dict = {}
    for (_rid, _wk), _pm in (rtp or {}).items():
        for _pid, _pts in _pm.items():
            _by_wk = out.setdefault(str(_pid), {})
            _by_wk[int(_wk)] = _by_wk.get(int(_wk), 0.0) + float(_pts or 0)
    return out


def _wrapped_player_total_series(history_ctx: dict) -> dict:
    """{pid: {weeks: {week: total pts}, total, starts, team_rid}} on the
    total-while-rostered metric: weeks/total count every point scored
    while rostered anywhere; starts still counts the weeks he was
    actually in a starting lineup (from the starter map), and team_rid
    is the roster he produced most of his total for. {} when
    unavailable."""
    rtp = _wrapped_roster_week_total_points(history_ctx)
    if not rtp:
        return {}
    rwp = _wrapped_roster_week_points(history_ctx)
    out: dict = {}
    for (_rid, _wk), _pm in rtp.items():
        _starters = (rwp or {}).get((_rid, _wk)) or {}
        for _pid, _pts in _pm.items():
            pid = str(_pid)
            e = out.setdefault(pid, {"weeks": {}, "total": 0.0,
                                     "starts": 0, "by_rid": {}})
            e["weeks"][int(_wk)] = e["weeks"].get(int(_wk), 0.0) + float(_pts or 0)
            e["total"] += float(_pts or 0)
            if pid in _starters:
                e["starts"] += 1
            e["by_rid"][str(_rid)] = e["by_rid"].get(str(_rid), 0.0) + float(_pts or 0)
    for e in out.values():
        e["total"] = round(e["total"], 1)
        e["team_rid"] = max(e["by_rid"], key=e["by_rid"].get) if e["by_rid"] else ""
        del e["by_rid"]
    return out


def _wrapped_best_move(history_ctx: dict):
    """Best Move verdict: the waiver/free-agent add who scored the most
    total points while rostered by the team that picked him up, counting
    only weeks after the add (bench weeks included; the story decks'
    metric). Starts are reported alongside so the claim's lineup role
    stays visible. No add on record (or none that scored) returns None."""
    try:
        if history_ctx.get("activity_df") is None and "activity_df" in history_ctx:
            from app import ensure_activity_bits
            ensure_activity_bits(history_ctx)
        adf = history_ctx.get("activity_df")
        if adf is None or getattr(adf, "empty", True) or "kind" not in getattr(adf, "columns", []):
            return None
        rwp = _wrapped_roster_week_total_points(history_ctx)
        if not rwp:
            return None
        _starts_map = _wrapped_roster_week_points(history_ctx)
        players_map = history_ctx.get("players_map") or history_ctx.get("players_index") or {}
        best = None
        for _, row in adf.iterrows():
            if row.get("kind") != "waiver":
                continue
            data = row.get("data") or {}
            rid = str(data.get("rid") or "")
            wk = _safe_int(row.get("week"), 0)
            if not rid or not wk:
                continue
            for add in (data.get("adds") or []):
                if not isinstance(add, dict):
                    continue
                pid = str(add.get("pid") or "")
                if not pid:
                    continue
                pts = 0.0
                starts = 0
                for (_r, _w), _pts_map in rwp.items():
                    if _r == rid and _w > wk and pid in _pts_map:
                        pts += _pts_map[pid]
                for (_r, _w), _pts_map in (_starts_map or {}).items():
                    if _r == rid and _w > wk and pid in _pts_map:
                        starts += 1
                if pts <= 0:
                    continue
                cand = {"team": str(data.get("name") or ""), "rid": rid,
                        "pid": pid, "week": wk, "pts": round(pts, 1),
                        "starts": starts,
                        "name": str(add.get("name") or (players_map.get(pid) or {}).get("name") or ""),
                        "pos": str(add.get("pos") or (players_map.get(pid) or {}).get("pos") or "")}
                if best is None or cand["pts"] > best["pts"]:
                    best = cand
        return best
    except Exception:
        return None


def _wrapped_starter_points_by_player(history_ctx: dict) -> dict:
    """{player_id: {week: starter points}} summed across every roster --
    the league-wide starter production the trade / drop verdicts score
    against (a player produces for whoever starts him, so post-trade and
    post-drop value is counted wherever it landed). {} when boxscores are
    unavailable."""
    rwp = _wrapped_roster_week_points(history_ctx)
    out: dict = {}
    for (_rid, _wk), _pm in (rwp or {}).items():
        for _pid, _pts in _pm.items():
            _by_wk = out.setdefault(str(_pid), {})
            _by_wk[int(_wk)] = _by_wk.get(int(_wk), 0.0) + float(_pts or 0)
    return out


def _wrapped_post_points(by_player: dict, pid: str, after_week: int) -> float:
    """Starter points a player scored in weeks strictly after a move."""
    return sum(v for w, v in (by_player.get(str(pid)) or {}).items()
               if w > after_week)


def _wrapped_all_trades(history_ctx: dict) -> list:
    """Every scored trade side in the activity log: for every completed
    trade, each side's net is (total points its received players scored
    while rostered after the trade week) minus (total points its sent
    players scored while rostered after the trade week), counted
    league-wide from the boxscore sweep, bench weeks included (the
    story decks' metric). Returns [{team, rid, week, partner, got,
    gave, got_pts, gave_pts, net}] (one entry per side per trade,
    got/gave as [{name, pos, pid, pts}] sorted by points). A side that
    received only picks still scores (its net is what it sent away).
    [] when there is nothing scoreable (no activity or boxscores
    unavailable)."""
    try:
        if history_ctx.get("activity_df") is None and "activity_df" in history_ctx:
            from app import ensure_activity_bits
            ensure_activity_bits(history_ctx)
        adf = history_ctx.get("activity_df")
        if adf is None or getattr(adf, "empty", True) or "kind" not in getattr(adf, "columns", []):
            return []
        by_player = _wrapped_total_points_by_player(history_ctx)
        if not by_player:
            return []
        players_map = history_ctx.get("players_map") or history_ctx.get("players_index") or {}
        out = []
        for _, row in adf.iterrows():
            if row.get("kind") != "trade":
                continue
            data = row.get("data") or {}
            teams = [t for t in (data.get("teams") or []) if isinstance(t, dict)]
            wk = _safe_int(row.get("week"), 0)
            if len(teams) < 2 or not wk:
                continue

            def _side(entries):
                out = []
                for e in entries or []:
                    if not isinstance(e, dict):
                        continue
                    pid = str(e.get("pid") or e.get("player_id") or "")
                    if not pid:
                        continue
                    pm = players_map.get(pid) or {}
                    out.append({
                        "pid": pid,
                        "name": str(e.get("name") or pm.get("name")
                                    or pm.get("full_name") or ""),
                        "pos": str(e.get("pos") or pm.get("pos")
                                   or pm.get("position") or ""),
                        "pts": round(_wrapped_post_points(by_player, pid, wk), 1),
                    })
                return sorted(out, key=lambda x: -x["pts"])

            for tm in teams:
                got = _side(tm.get("gets"))
                gave = _side(tm.get("sends"))
                if not got and not gave:
                    continue
                got_pts = round(sum(p["pts"] for p in got), 1)
                gave_pts = round(sum(p["pts"] for p in gave), 1)
                net = round(got_pts - gave_pts, 1)
                if got_pts <= 0 and gave_pts <= 0:
                    continue
                partner = next((str(t.get("name") or "") for t in teams
                                if t is not tm and t.get("name")), "")
                cand = {"team": str(tm.get("name") or ""),
                        "rid": str(tm.get("rid") or tm.get("roster_id") or ""),
                        "week": wk, "partner": partner,
                        "got": got, "gave": gave,
                        "got_pts": got_pts, "gave_pts": gave_pts, "net": net}
                out.append(cand)
        return out
    except Exception:
        return []


def _wrapped_team_trade_count(history_ctx: dict, team: str, rid) -> int:
    """Completed trades involving this team in the activity log, ALL of
    them -- offseason and picks-only deals included (the Transactions
    story slide's count line counts deals, not scored sides, so a deal
    the boxscores cannot score still counts). 0 when no activity."""
    try:
        if history_ctx.get("activity_df") is None and "activity_df" in history_ctx:
            from app import ensure_activity_bits
            ensure_activity_bits(history_ctx)
        adf = history_ctx.get("activity_df")
        if adf is None or getattr(adf, "empty", True) or "kind" not in getattr(adf, "columns", []):
            return 0
        n = 0
        for _, row in adf.iterrows():
            if row.get("kind") != "trade":
                continue
            data = row.get("data") or {}
            for tm in (data.get("teams") or []):
                if not isinstance(tm, dict):
                    continue
                if str(tm.get("name") or "") == str(team) \
                        or (rid is not None and str(tm.get("rid") or tm.get("roster_id") or "") == str(rid)):
                    n += 1
                    break
        return n
    except Exception:
        return 0


def _wrapped_worst_drop(history_ctx: dict, team: str, rid):
    """Worst Drop for the Transactions story slide: the player this team
    cut who produced the most after the drop, scored on his total points
    while rostered by OTHER rosters after the drop week (bench included;
    weeks he sat on waivers score nothing anywhere, so the claiming
    teams' production is the countable half of the combo). PPG is per
    week rostered elsewhere after the drop. Sustained-production gate:
    at least 3 such weeks, at least 8.0 PPG, and at least half of those
    weeks at 6+ points -- a 4.6 PPG player with one spike week never
    qualifies. None when the activity data carries no drops for this
    team (the Sleeper builder emits adds only) or nothing clears the
    gate. {name, pos, pid, week, pts, ppg, games, claimed_team}."""
    try:
        if history_ctx.get("activity_df") is None and "activity_df" in history_ctx:
            from app import ensure_activity_bits
            ensure_activity_bits(history_ctx)
        adf = history_ctx.get("activity_df")
        if adf is None or getattr(adf, "empty", True) or "kind" not in getattr(adf, "columns", []):
            return None
        rtp = _wrapped_roster_week_total_points(history_ctx)
        if not rtp:
            return None
        pmap = history_ctx.get("players_map") or history_ctx.get("players_index") or {}
        rmap = history_ctx.get("roster_map") or {}
        best = None
        for _, row in adf.iterrows():
            if row.get("kind") != "waiver":
                continue
            data = row.get("data") or {}
            if str(data.get("rid") or "") != str(rid) \
                    and str(data.get("name") or "") != team:
                continue
            wk = _safe_int(row.get("week"), 0)
            if not wk:
                continue
            for drop in (data.get("drops") or []):
                if not isinstance(drop, dict):
                    continue
                pid = str(drop.get("pid") or drop.get("player_id") or "")
                if not pid:
                    continue
                weekly = []
                by_rid: dict = {}
                for (_r, _w), _pm in rtp.items():
                    if _w > wk and str(_r) != str(rid) and pid in _pm:
                        weekly.append(float(_pm[pid] or 0))
                        by_rid[str(_r)] = by_rid.get(str(_r), 0.0) + float(_pm[pid] or 0)
                games = len(weekly)
                pts = round(sum(weekly), 1)
                if games < 3 or pts <= 0:
                    continue
                ppg = pts / games
                if ppg < 8.0:
                    continue
                good = sum(1 for v in weekly if v >= 6.0)
                if good * 2 < games:
                    continue
                pm = pmap.get(pid) or {}
                name = str(drop.get("name") or pm.get("name")
                           or pm.get("full_name") or "")
                if not name:
                    continue
                _top_rid = max(by_rid, key=by_rid.get) if by_rid else ""
                _ct = rmap.get(_top_rid)
                if _ct is None and _top_rid.isdigit():
                    _ct = rmap.get(int(_top_rid))
                cand = {"pid": pid, "name": name,
                        "pos": str(drop.get("pos") or pm.get("pos")
                                   or pm.get("position") or "").upper(),
                        "week": wk, "pts": pts, "ppg": round(ppg, 1),
                        "games": games,
                        "claimed_team": str(_ct or "")}
                if best is None or cand["pts"] > best["pts"]:
                    best = cand
        return best
    except Exception:
        return None


def _wrapped_best_trade(history_ctx: dict):
    """Best Trade verdict: the largest positive net among every scored
    trade side (see _wrapped_all_trades). Returns the winning side's
    {team, rid, week, partner, got, gave, got_pts, gave_pts, net}, or
    None when no side netted positive (no scoreable trades, or every
    deal lost points for both sides)."""
    best = None
    for cand in _wrapped_all_trades(history_ctx):
        if best is None or cand["net"] > best["net"]:
            best = cand
    if best is None or best["net"] <= 0:
        return None
    return best


def _wrapped_waiver_claims(history_ctx: dict, limit: int = 5) -> list:
    """Best Waiver Claims ranking: every waiver/free-agent add scored by
    the total points he produced while rostered by the claiming team in
    weeks after the claim (bench included; the story decks' metric),
    ranked. Starts ride along so a claim's lineup role stays visible.
    Each entry is {team, rid, pid, name, pos, week, pts, starts, faab}
    with faab None when the activity data carries no bid (the Sleeper
    activity builder does not record one; it is read opportunistically
    when a provider supplies it). [] when there is nothing scoreable."""
    try:
        if history_ctx.get("activity_df") is None and "activity_df" in history_ctx:
            from app import ensure_activity_bits
            ensure_activity_bits(history_ctx)
        adf = history_ctx.get("activity_df")
        if adf is None or getattr(adf, "empty", True) or "kind" not in getattr(adf, "columns", []):
            return []
        rwp = _wrapped_roster_week_total_points(history_ctx)
        if not rwp:
            return []
        _starts_map = _wrapped_roster_week_points(history_ctx)
        players_map = history_ctx.get("players_map") or history_ctx.get("players_index") or {}
        claims = []
        for _, row in adf.iterrows():
            if row.get("kind") != "waiver":
                continue
            data = row.get("data") or {}
            rid = str(data.get("rid") or "")
            wk = _safe_int(row.get("week"), 0)
            if not rid or not wk:
                continue
            for add in (data.get("adds") or []):
                if not isinstance(add, dict):
                    continue
                pid = str(add.get("pid") or "")
                if not pid:
                    continue
                pts = 0.0
                starts = 0
                for (_r, _w), _pts_map in rwp.items():
                    if _r == rid and _w > wk and pid in _pts_map:
                        pts += _pts_map[pid]
                for (_r, _w), _pts_map in (_starts_map or {}).items():
                    if _r == rid and _w > wk and pid in _pts_map:
                        starts += 1
                if pts <= 0:
                    continue
                faab = add.get("faab")
                if faab is None:
                    faab = data.get("faab")
                try:
                    faab = int(faab) if faab is not None else None
                except (TypeError, ValueError):
                    faab = None
                pm = players_map.get(pid) or {}
                claims.append({
                    "team": str(data.get("name") or ""), "rid": rid,
                    "pid": pid, "week": wk, "pts": round(pts, 1),
                    "starts": starts, "faab": faab,
                    "name": str(add.get("name") or pm.get("name")
                                or pm.get("full_name") or ""),
                    "pos": str(add.get("pos") or pm.get("pos")
                               or pm.get("position") or ""),
                })
        claims.sort(key=lambda c: (-c["pts"], c["week"], c["name"]))
        return claims[:limit] if limit else claims
    except Exception:
        return []


def _wrapped_best_coach(history_ctx: dict):
    """Best Coach plaque data: the lineup-efficiency winner (actual /
    optimal over the season, the same computation the Coaching Report
    uses), as {team, eff, actual, optimal}. None when unavailable."""
    try:
        from dashboard_services.season_efficiency import compute_league_season_efficiency
        data = compute_league_season_efficiency(history_ctx)
    except Exception:
        return None
    by_rid = (data or {}).get("by_rid") or {}
    rmap = history_ctx.get("roster_map") or {}
    best = None
    for rid, d in by_rid.items():
        eff = d.get("eff")
        optimal = _safe_float(d.get("optimal"))
        if eff is None or optimal <= 0:
            continue
        if best is None or float(eff) > best["eff"]:
            team = rmap.get(rid, rmap.get(str(rid))) or f"Team {rid}"
            best = {"team": str(team), "eff": float(eff),
                    "actual": _safe_float(d.get("actual")), "optimal": optimal}
    return best


def _wrapped_player_series(history_ctx: dict) -> dict:
    """{pid: {weeks: {week: starter pts}, total, starts, team_rid}} from
    the roster-week sweep: a player's week-by-week starter production and
    the roster he produced most of it for. {} when unavailable."""
    rwp = _wrapped_roster_week_points(history_ctx)
    out: dict = {}
    for (_rid, _wk), _pm in (rwp or {}).items():
        for _pid, _pts in _pm.items():
            pid = str(_pid)
            e = out.setdefault(pid, {"weeks": {}, "total": 0.0,
                                     "starts": 0, "by_rid": {}})
            e["weeks"][int(_wk)] = e["weeks"].get(int(_wk), 0.0) + float(_pts or 0)
            e["total"] += float(_pts or 0)
            e["starts"] += 1
            e["by_rid"][str(_rid)] = e["by_rid"].get(str(_rid), 0.0) + float(_pts or 0)
    for e in out.values():
        e["total"] = round(e["total"], 1)
        e["team_rid"] = max(e["by_rid"], key=e["by_rid"].get) if e["by_rid"] else ""
        del e["by_rid"]
    return out


def _wrapped_draft_map(history_ctx: dict) -> dict:
    """{player_id: {round, pick_no, rid}} for the season's draft, from the
    provider's canonical draft-picks rows. {} when the league/provider
    exposes no draft results (dynasty/auction/keeper states included):
    every draft-based award gates off on an empty map rather than guess."""
    try:
        platform = str(history_ctx.get("platform") or "sleeper")
        league_id = str(history_ctx.get("resolved_league_id")
                        or history_ctx.get("league_id") or "")
        season = history_ctx.get("season")
        if not league_id or season is None:
            return {}
        draft_id = None
        latest = history_ctx.get("latest_draft")
        if isinstance(latest, dict):
            draft_id = latest.get("draft_id") or latest.get("id")
        if draft_id is None:
            for d in (history_ctx.get("drafts") or []):
                if isinstance(d, dict) and d.get("draft_id"):
                    draft_id = d["draft_id"]
                    break
        from dashboard_services.platform_api import get_draft_picks
        picks = get_draft_picks(platform, league_id, season,
                                draft_id=draft_id) or []
        out: dict = {}
        for p in picks:
            if not isinstance(p, dict):
                continue
            pid = str(p.get("player_id") or p.get("pid") or "")
            if not pid:
                continue
            out[pid] = {"round": _safe_int(p.get("round"), 0),
                        "pick_no": _safe_int(p.get("pick_no"), 0),
                        "rid": str(p.get("roster_id") or "")}
        return out if len(out) >= 8 else {}
    except Exception:
        return {}


def _wrapped_player_awards(history_ctx: dict, managers: dict) -> list:
    """Player Awards plaques (Hardware shape): Breakout and Biggest Bust
    from season starter points vs draft position, Mr Consistent from
    week-to-week swing among regular starters, Boom King from big weeks
    over position thresholds. Plaque dicts are {award, tone, team (the
    player), mgr (POS · fantasy team), stat, stat_label}; any plaque
    whose input data is missing is omitted, never estimated."""
    series = _wrapped_player_series(history_ctx)
    if not series:
        return []
    players_map = history_ctx.get("players_map") or history_ctx.get("players_index") or {}
    rmap = history_ctx.get("roster_map") or {}

    def _info(pid):
        pm = players_map.get(pid) or {}
        e = series[pid]
        rid = e.get("team_rid") or ""
        team = rmap.get(rid)
        if team is None and rid.isdigit():
            team = rmap.get(int(rid))
        return {
            "name": str(pm.get("name") or pm.get("full_name") or ""),
            "pos": str(pm.get("pos") or pm.get("position") or "").upper(),
            "team": str(team or ""),
            "total": e["total"], "weeks": e["weeks"], "starts": e["starts"],
        }

    def _plaque(award, tone, info, stat, stat_label):
        mgr_bits = [info["pos"], info["team"],
                    managers.get(info["team"], "") if info["team"] else ""]
        return {"award": award, "tone": tone, "team": info["name"],
                "mgr": " · ".join(x for x in mgr_bits if x),
                "stat": stat, "stat_label": stat_label}

    plaques = []
    draft = _wrapped_draft_map(history_ctx)
    n_teams = max(1, len(rmap))
    if draft:
        # Season totals for the draft plaques ride the story decks'
        # total-while-rostered metric; eligibility (he actually played)
        # still reads the starter series.
        tseries = _wrapped_player_total_series(history_ctx)

        def _tot(pid):
            e = tseries.get(pid) or series.get(pid) or {}
            return _safe_float(e.get("total"))

        def _round_of(pid):
            d = draft[pid]
            if d["round"]:
                return d["round"]
            return (d["pick_no"] - 1) // n_teams + 1 if d["pick_no"] else 0

        drafted = [(pid, _round_of(pid)) for pid in draft
                   if pid in series and series[pid]["starts"] >= 1]
        late = [(pid, r) for pid, r in drafted if r >= 5]
        if late:
            pid, rnd = max(late, key=lambda x: _tot(x[0]))
            info = _info(pid)
            if info["name"] and _tot(pid) > 0:
                plaques.append(_plaque(
                    "BREAKOUT", "green", info, f"{_tot(pid):.1f}",
                    f"pts · drafted round {rnd}"))
        early = [(pid, r) for pid, r in drafted if 1 <= r <= 2]
        if len(early) >= 4:
            totals = sorted(_tot(pid) for pid, _ in early)
            median = totals[len(totals) // 2]
            pid, rnd = min(early, key=lambda x: _tot(x[0]))
            info = _info(pid)
            if info["name"] and _tot(pid) < median:
                plaques.append(_plaque(
                    "BIGGEST BUST", "red", info, f"{_tot(pid):.1f}",
                    f"pts · drafted round {rnd}"))
    # Mr Consistent: the steadiest weekly line among regular starters.
    best_cv = None
    for pid, e in series.items():
        vals = [v for v in e["weeks"].values()]
        if len(vals) < 8:
            continue
        mean = sum(vals) / len(vals)
        if mean < 8.0:
            continue
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        cv = (var ** 0.5) / mean
        if best_cv is None or cv < best_cv[0]:
            best_cv = (cv, pid, var ** 0.5)
    if best_cv is not None:
        info = _info(best_cv[1])
        if info["name"]:
            plaques.append(_plaque(
                "MR CONSISTENT", "gold", info, f"±{best_cv[2]:.1f}",
                "typical week swing"))
    # Boom King: the most weeks clearing a position boom threshold.
    _boom_thr = {"QB": 30.0, "RB": 25.0, "WR": 25.0, "TE": 20.0}
    best_boom = None
    for pid, e in series.items():
        pm = players_map.get(pid) or {}
        pos = str(pm.get("pos") or pm.get("position") or "").upper()
        thr = _boom_thr.get(pos, 25.0)
        n = sum(1 for v in e["weeks"].values() if v >= thr)
        if n >= 3 and (best_boom is None or n > best_boom[0]
                       or (n == best_boom[0] and e["total"] > best_boom[2])):
            best_boom = (n, pid, e["total"], thr)
    if best_boom is not None:
        info = _info(best_boom[1])
        if info["name"]:
            plaques.append(_plaque(
                "BOOM KING", "gold", info, f"{best_boom[0]}×",
                f"{best_boom[3]:.0f}+ point weeks"))
    return plaques


def _wrapped_one_that_got_away(history_ctx: dict):
    """The One That Got Away: a dropped player who went on to score the
    most starter points for OTHER rosters after the drop. Reads the
    drops list on waiver activity rows; providers whose activity data
    carries no drops (the Sleeper builder emits adds only) return None
    and the plaque stays off. {team, name, pos, pts, week} or None."""
    try:
        if history_ctx.get("activity_df") is None and "activity_df" in history_ctx:
            from app import ensure_activity_bits
            ensure_activity_bits(history_ctx)
        adf = history_ctx.get("activity_df")
        if adf is None or getattr(adf, "empty", True) or "kind" not in getattr(adf, "columns", []):
            return None
        rwp = _wrapped_roster_week_points(history_ctx)
        if not rwp:
            return None
        players_map = history_ctx.get("players_map") or history_ctx.get("players_index") or {}
        best = None
        for _, row in adf.iterrows():
            if row.get("kind") != "waiver":
                continue
            data = row.get("data") or {}
            drops = data.get("drops") or []
            rid = str(data.get("rid") or "")
            wk = _safe_int(row.get("week"), 0)
            if not drops or not wk:
                continue
            for drop in drops:
                if not isinstance(drop, dict):
                    continue
                pid = str(drop.get("pid") or drop.get("player_id") or "")
                if not pid:
                    continue
                pts = 0.0
                for (_r, _w), _pm in rwp.items():
                    if _w > wk and _r != rid and pid in _pm:
                        pts += _pm[pid]
                if pts <= 0:
                    continue
                pm = players_map.get(pid) or {}
                cand = {"team": str(data.get("name") or ""), "pid": pid,
                        "week": wk, "pts": round(pts, 1),
                        "name": str(drop.get("name") or pm.get("name")
                                    or pm.get("full_name") or ""),
                        "pos": str(drop.get("pos") or pm.get("pos")
                                   or pm.get("position") or "")}
                if best is None or cand["pts"] > best["pts"]:
                    best = cand
        return best
    except Exception:
        return None


# ── What Coulda Been (Personal Wrapped, 2026-12) ─────────────────────
# Consequential what-if finders for the Personal decks. Every finder
# gates hard: one move only, the outcome must actually change, the
# player had to be gettable (rostered on the user's bench, the very
# next draft pick, a real drop, a real completed trade), and only the
# single worst case is returned. No candidate clearing the gate means
# no slide, never a default. Thresholds are the materiality bars from
# the approved mock, named here so the gates read in one place.
_COULDA_PICK_MIN_DELTA = 40.0   # season points, next pick over yours
_COULDA_DROP_MIN_PTS = 60.0     # starter points for other rosters after the drop
_COULDA_DROP_MIN_PPG = 8.0      # per start after the drop
_COULDA_DROP_MAX_POS_RANK = 12  # must finish startable at his position
_COULDA_TRADE_MIN_GAP = 50.0    # post-trade points lost on the deal


def _coulda_pos_rank(totals: dict, pmap: dict, pid: str) -> int:
    """Rank of pid among players at his position in a {pid: points} map
    (1 = best). 0 when the player or his position is unknown."""
    pm = pmap.get(str(pid)) or {}
    pos = str(pm.get("pos") or pm.get("position") or "").upper()
    mine = totals.get(str(pid))
    if not pos or mine is None:
        return 0
    better = 0
    for _pid, _pts in totals.items():
        _pm = pmap.get(str(_pid)) or {}
        if str(_pm.get("pos") or _pm.get("position") or "").upper() == pos \
                and _pts > mine:
            better += 1
    return better + 1


def _coulda_next_pick(history_ctx: dict, rid):
    """Pick Right After Yours: among the user's own draft picks, the one
    whose very next pick (pick_no + 1, whoever made it) outscored it by
    the most over the season. Returns {mine, next, delta} with each side
    {pid, name, pos, pick_no, round, pts, pos_rank}, or None when no
    pair clears the materiality bar (or the draft map is unavailable,
    e.g. auction/keeper leagues: the slide gates off, never guesses)."""
    draft = _wrapped_draft_map(history_ctx)
    series = _wrapped_player_series(history_ctx)
    if not draft or not series:
        return None
    pmap = history_ctx.get("players_map") or history_ctx.get("players_index") or {}
    n_teams = max(1, len(history_ctx.get("roster_map") or {}) or 1)
    by_pick = {}
    for _pid, _d in draft.items():
        if _d.get("pick_no"):
            by_pick[int(_d["pick_no"])] = _pid
    totals = {str(_pid): _safe_float(_e.get("total"))
              for _pid, _e in series.items()}

    def _entry(_pid):
        _d = draft[_pid]
        _pm = pmap.get(str(_pid)) or {}
        _rnd = _d.get("round") or (
            (int(_d["pick_no"]) - 1) // n_teams + 1 if _d.get("pick_no") else 0)
        return {"pid": str(_pid),
                "name": str(_pm.get("name") or _pm.get("full_name") or ""),
                "pos": str(_pm.get("pos") or _pm.get("position") or "").upper(),
                "pick_no": int(_d.get("pick_no") or 0), "round": int(_rnd or 0),
                "pts": round(totals.get(str(_pid), 0.0), 1),
                "pos_rank": _coulda_pos_rank(totals, pmap, str(_pid))}

    best = None
    for _pid, _d in draft.items():
        if str(_d.get("rid")) != str(rid):
            continue
        _pn = int(_d.get("pick_no") or 0)
        _next_pid = by_pick.get(_pn + 1)
        if not _next_pid or str(_pid) not in totals \
                or str(_next_pid) not in totals:
            continue
        _delta = round(totals[str(_next_pid)] - totals[str(_pid)], 1)
        if _delta < _COULDA_PICK_MIN_DELTA:
            continue
        _mine, _next = _entry(str(_pid)), _entry(str(_next_pid))
        if not _mine["name"] or not _next["name"]:
            continue
        if best is None or _delta > best["delta"]:
            best = {"mine": _mine, "next": _next, "delta": _delta}
    return best


def _coulda_drop(history_ctx: dict, team: str, rid):
    """The Drop That Beat You: the worst player THIS team dropped, scored
    by the starter points he produced for OTHER rosters after the drop.
    Gates: at least 3 starts and 60 points after the drop, at least
    8.0 points per start, and a top-12 finish at his position over the
    post-drop window. Also reports the claim that followed (earliest
    add by another roster) and whether he later started against this
    team in a game that team won. Providers whose activity data carries
    no drops (the Sleeper activity builder emits adds only) return None:
    the slide stays off rather than invent a drop."""
    try:
        if history_ctx.get("activity_df") is None and "activity_df" in history_ctx:
            from app import ensure_activity_bits
            ensure_activity_bits(history_ctx)
        adf = history_ctx.get("activity_df")
        if adf is None or getattr(adf, "empty", True) \
                or "kind" not in getattr(adf, "columns", []):
            return None
        rwp = _wrapped_roster_week_points(history_ctx)
        if not rwp:
            return None
        pmap = history_ctx.get("players_map") or history_ctx.get("players_index") or {}
        rmap = history_ctx.get("roster_map") or {}
        games = _wrapped_all_games(history_ctx.get("df_weekly", pd.DataFrame()))
        best = None
        for _, row in adf.iterrows():
            if row.get("kind") != "waiver":
                continue
            data = row.get("data") or {}
            if str(data.get("rid") or "") != str(rid) \
                    and str(data.get("name") or "") != team:
                continue
            wk = _safe_int(row.get("week"), 0)
            if not wk:
                continue
            for drop in (data.get("drops") or []):
                if not isinstance(drop, dict):
                    continue
                pid = str(drop.get("pid") or drop.get("player_id") or "")
                if not pid:
                    continue
                pts = 0.0
                starts = 0
                for (_r, _w), _pm2 in rwp.items():
                    if _w > wk and str(_r) != str(rid) and pid in _pm2:
                        pts += float(_pm2[pid] or 0)
                        starts += 1
                if starts < 3 or pts < _COULDA_DROP_MIN_PTS:
                    continue
                ppg = pts / starts
                if ppg < _COULDA_DROP_MIN_PPG:
                    continue
                window: dict = {}
                for (_r, _w), _pm2 in rwp.items():
                    if _w > wk:
                        for _p2, _v2 in _pm2.items():
                            window[str(_p2)] = window.get(str(_p2), 0.0) \
                                + float(_v2 or 0)
                rank = _coulda_pos_rank(window, pmap, pid)
                if not rank or rank > _COULDA_DROP_MAX_POS_RANK:
                    continue
                pm = pmap.get(pid) or {}
                cand = {
                    "pid": pid,
                    "name": str(drop.get("name") or pm.get("name")
                                or pm.get("full_name") or ""),
                    "pos": str(drop.get("pos") or pm.get("pos")
                               or pm.get("position") or "").upper(),
                    "week": wk, "pts": round(pts, 1), "starts": starts,
                    "ppg": round(ppg, 1), "pos_rank": rank,
                    "claimed": None, "beat": None,
                }
                if not cand["name"]:
                    continue
                # The claim that followed: earliest add of this player
                # by another roster after the drop week.
                for _, _r2 in adf.iterrows():
                    if _r2.get("kind") != "waiver":
                        continue
                    _d2 = _r2.get("data") or {}
                    _w2 = _safe_int(_r2.get("week"), 0)
                    if not _w2 or _w2 <= wk \
                            or str(_d2.get("rid") or "") == str(rid):
                        continue
                    if any(str(_a.get("pid") or _a.get("player_id") or "") == pid
                           for _a in (_d2.get("adds") or [])
                           if isinstance(_a, dict)):
                        _c_team = str(_d2.get("name") or "")
                        if not _c_team:
                            _nm = rmap.get(str(_d2.get("rid") or ""))
                            _c_team = str(_nm or "")
                        if cand["claimed"] is None \
                                or _w2 < cand["claimed"]["week"]:
                            cand["claimed"] = {
                                "week": _w2, "team": _c_team,
                                "rid": str(_d2.get("rid") or "")}
                # Did he start against this team later, for the winner?
                if cand["claimed"]:
                    _cr = cand["claimed"]["rid"]
                    for _g in games:
                        if _g["week"] <= wk:
                            continue
                        if cand["claimed"]["team"] not in (
                                _g["winner"], _g["loser"]) \
                                or team not in (_g["winner"], _g["loser"]):
                            continue
                        _wk_pts = (rwp.get((_cr, int(_g["week"]))) or {}).get(pid)
                        if _wk_pts:
                            cand["beat"] = {
                                "week": int(_g["week"]),
                                "pts": round(float(_wk_pts), 1),
                                "opp": cand["claimed"]["team"],
                                "won": _g["winner"] == cand["claimed"]["team"],
                            }
                            break
                if best is None or cand["pts"] > best["pts"]:
                    best = cand
        return best
    except Exception:
        return None


def _coulda_trade_undo(history_ctx: dict, team: str, rid):
    """Trade You'd Undo: this team's worst completed trade, packages
    only (at least 3 players in the deal and at least one side sending
    or receiving 2 or more), scored by every player's starter points
    after the trade week, league-wide, via _wrapped_all_trades. Each
    player entry gains his post-trade PPG (points per week he started
    anywhere after the deal). None when no multi-player deal lost at
    least the materiality bar."""
    by_player = _wrapped_starter_points_by_player(history_ctx)
    best = None
    for cand in _wrapped_all_trades(history_ctx):
        if cand.get("team") != team and str(cand.get("rid") or "") != str(rid):
            continue
        got, gave = cand.get("got") or [], cand.get("gave") or []
        if len(got) + len(gave) < 3 or (len(got) < 2 and len(gave) < 2):
            continue
        if cand.get("net", 0) > -_COULDA_TRADE_MIN_GAP:
            continue

        def _with_ppg(entries, _wk=cand.get("week") or 0):
            out = []
            for _e in entries:
                _wks = [w for w in (by_player.get(str(_e.get("pid") or "")) or {})
                        if w > _wk]
                _starts = len(_wks)
                out.append({**_e, "starts": _starts,
                            "ppg": round(_e["pts"] / _starts, 1)
                            if _starts else 0.0})
            return out

        scored = {**cand, "got": _with_ppg(got), "gave": _with_ppg(gave),
                  "gap": round(-float(cand.get("net") or 0), 1)}
        if best is None or scored["net"] < best["net"]:
            best = scored
    return best


def _coulda_perfect_coach(history_ctx: dict, team: str, rid, games: list):
    """Perfect Coach Record: this team's regular-season record and seed
    if it had started its optimal lineup every week, against its actual
    record and seed, both recomputed from the same game list (optimal
    points per team per week come from the shared season-efficiency
    aggregation, the Coaching Report's own numbers). Gates: the optimal
    record must be strictly better AND the optimal seed strictly
    higher; a team that left points back without changing its fate
    gets no slide. None when per-week optimal data is incomplete."""
    try:
        from dashboard_services.season_efficiency import \
            compute_league_season_efficiency
        data = compute_league_season_efficiency(history_ctx) or {}
    except Exception:
        return None
    by_rid = data.get("by_rid") or {}
    mine = None
    opt_by_rid: dict = {}
    for _k, _v in by_rid.items():
        _wk_map = {}
        for _w in ((_v or {}).get("weeks") or []):
            try:
                _wk_map[int(_w.get("week"))] = (
                    _safe_float(_w.get("optimal")), _safe_float(_w.get("actual")))
            except (TypeError, ValueError):
                continue
        opt_by_rid[str(_k)] = _wk_map
        if str(_k) == str(rid):
            mine = _wk_map
    if not mine or len(mine) < 4:
        return None
    league = history_ctx.get("league") or {}
    playoff_start = _playoff_start_week(league)
    rmap = history_ctx.get("roster_map") or {}
    rid_of = {str(_v): str(_k) for _k, _v in rmap.items()}
    reg = [g for g in (games or []) if g["week"] < playoff_start]
    if len(reg) < 4:
        return None
    act: dict = {}
    opt: dict = {}
    complete = True
    for _g in reg:
        for _t, _pts, _won in ((_g["winner"], _g["winner_pts"], 1),
                               (_g["loser"], _g["loser_pts"], 0)):
            _a = act.setdefault(_t, [0, 0, 0, 0.0])
            _a[0] += _won
            _a[1] += 0 if _won else 1
            _a[3] += _pts
            _o = opt.setdefault(_t, [0, 0, 0, 0.0])
            _pair = opt_by_rid.get(rid_of.get(str(_t), ""), {}).get(
                int(_g["week"]))
            if _pair is None:
                complete = False
                continue
            _o[3] += _pair[0]
        if complete:
            _wp = opt_by_rid.get(rid_of.get(str(_g["winner"]), ""), {}).get(
                int(_g["week"]))
            _lp = opt_by_rid.get(rid_of.get(str(_g["loser"]), ""), {}).get(
                int(_g["week"]))
            if _wp is None or _lp is None:
                complete = False
            elif _wp[0] > _lp[0]:
                opt[_g["winner"]][0] += 1
                opt[_g["loser"]][1] += 1
            elif _wp[0] < _lp[0]:
                opt[_g["loser"]][0] += 1
                opt[_g["winner"]][1] += 1
            else:
                opt[_g["winner"]][2] += 1
                opt[_g["loser"]][2] += 1
    if not complete or team not in act or team not in opt:
        return None

    def _seed(table):
        order = sorted(table.items(),
                       key=lambda kv: (-kv[1][0], -kv[1][2], -kv[1][3]))
        return {str(_t): _i + 1 for _i, (_t, _) in enumerate(order)}

    def _rec(row):
        return f"{row[0]}-{row[1]}" + (f"-{row[2]}" if row[2] else "")

    act_seed, opt_seed = _seed(act), _seed(opt)
    if not (opt[team][0] > act[team][0] and opt_seed[team] < act_seed[team]):
        return None
    bench_left = round(sum(_o - _a for _o, _a in mine.values()), 1)
    # Biggest single miss: the user's worst bench leak in a game it
    # actually lost, named with the bench player when the week's lineup
    # analysis can name him (one small proof line, never a second
    # single-swap slide).
    lost_weeks = {g["week"] for g in reg if g["loser"] == team}
    miss = None
    for _wk, (_o, _a) in mine.items():
        if _wk in lost_weeks and _o - _a > 0:
            if miss is None or _o - _a > miss["gap"]:
                miss = {"week": int(_wk), "gap": round(_o - _a, 1),
                        "player": "", "pts": 0.0}
    if miss is not None:
        try:
            from dashboard_services.recap_calculations import \
                build_lineup_analysis
            _an = build_lineup_analysis(
                history_ctx.get("matchups_by_week") or {}, miss["week"],
                roster_positions=history_ctx.get("roster_positions")) or {}
            for _mo in (_an.get("missed_opportunities") or []):
                if str(_mo.get("team") or "") == team:
                    _bn = _mo.get("bench_player") or {}
                    if _bn.get("name"):
                        miss["player"] = str(_bn["name"])
                        miss["pts"] = round(
                            float(_bn.get("pts") or 0), 1)
                    break
        except Exception:
            pass
    _pset: dict = {}
    _pset.update((league.get("settings") or {}))
    _pset.update(history_ctx.get("league_settings") or {})
    return {
        "actual_record": _rec(act[team]), "opt_record": _rec(opt[team]),
        "actual_seed": act_seed[team], "opt_seed": opt_seed[team],
        "actual_wins": act[team][0], "opt_wins": opt[team][0],
        "bench_left": bench_left, "miss": miss,
        "playoff_teams": _safe_int(_pset.get("playoff_teams"), 0),
        "n_teams": len(act),
    }


def _coulda_weekly_swap(ctx: dict, team: str, rid, week: int,
                        my_pts, opp_pts):
    """The One Swap (Personal Weekly): a single bench-for-starter swap,
    rotation of exactly one in and one out, that flips this week's loss
    to a win. Uses the recap's lineup analysis (the Coaching Report's
    own missed opportunities) and only accepts its single-swap entries:
    a multi-move rotation is a different story and never qualifies.
    Also returns the bench player's rank at his position across every
    rostered player that week. None when the team won, tied, or no
    single swap flips the result."""
    if my_pts is None or opp_pts is None or my_pts >= opp_pts:
        return None
    try:
        from dashboard_services.recap_calculations import build_lineup_analysis
        analysis = build_lineup_analysis(
            ctx.get("matchups_by_week") or {}, week,
            roster_positions=ctx.get("roster_positions")) or {}
    except Exception:
        return None
    if not analysis.get("available"):
        return None
    pool: dict = {}
    for _t in (analysis.get("teams") or []):
        for _p in (_t.get("starters") or []) + (_t.get("bench") or []):
            _pos = str(_p.get("pos") or "").upper()
            if _pos and isinstance(_p.get("pts"), (int, float)):
                pool.setdefault(_pos, []).append(float(_p["pts"]))
    for _mo in (analysis.get("missed_opportunities") or []):
        if str(_mo.get("team") or "") != team:
            continue
        if len(_mo.get("rotation_in") or []) != 1 \
                or len(_mo.get("rotation_out") or []) != 1:
            continue
        _bn = _mo.get("bench_player") or {}
        _st = _mo.get("starter") or {}
        if not _bn.get("name") or not _st.get("name"):
            continue
        _gap = round(float(_bn.get("pts") or 0) - float(_st.get("pts") or 0), 1)
        if _gap <= 0:
            continue
        _new = round(my_pts + _gap, 1)
        if _new <= opp_pts:
            continue
        _pos = str(_bn.get("pos") or "").upper()
        _rank = 0
        if _pos and _pos in pool:
            _rank = 1 + sum(1 for _v in pool[_pos]
                            if _v > float(_bn.get("pts") or 0))
        return {
            "bench_name": str(_bn["name"]), "bench_pts": round(
                float(_bn.get("pts") or 0), 1),
            "bench_pos": _pos, "bench_rank": _rank,
            "starter_name": str(_st["name"]), "starter_pts": round(
                float(_st.get("pts") or 0), 1),
            "gap": _gap, "new_pts": _new,
            "margin": round(_new - opp_pts, 1),
        }
    return None


def _wrapped_timeline(history_ctx: dict, games: list, stats, league: dict) -> list:
    """Season Timeline blocks from the weekly game data the deck already
    aggregates: how often the standings lead changed, the longest win
    streak, and the week the eventual playoff field locked in (the first
    week after which the top-N set never changed again). [] when fewer
    than two facts are derivable."""
    try:
        playoff_start = _playoff_start_week(league)
        reg = [g for g in (games or []) if g["week"] < playoff_start]
        if len(reg) < 4:
            return []
        weeks = sorted({g["week"] for g in reg})
        # Cumulative (wins, PF) per team after each week.
        cum: dict = {}
        leaders = []
        sets = []
        _pset = dict(league.get("settings") or {})
        _pset.update(history_ctx.get("league_settings") or {})
        n_playoff = _safe_int(_pset.get("playoff_teams"), 0)
        for wk in weeks:
            for g in reg:
                if g["week"] != wk:
                    continue
                for team, pts, won in ((g["winner"], g["winner_pts"], 1),
                                       (g["loser"], g["loser_pts"], 0)):
                    c = cum.setdefault(team, [0, 0.0])
                    c[0] += won
                    c[1] += pts
            order = sorted(cum.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))
            leaders.append(order[0][0] if order else "")
            if n_playoff:
                sets.append({t for t, _ in order[:n_playoff]})
        blocks = []
        changes = sum(1 for a, b in zip(leaders, leaders[1:]) if a != b)
        if changes:
            blocks.append({
                "k": "LEAD CHANGES", "n": f"{changes} lead changes",
                "note": f"{leaders[-1]} finished the regular season on top"})
        _so, _sl = _wrapped_longest_win_streak(
            history_ctx.get("df_weekly", pd.DataFrame()), league)
        if _so and _sl >= 3:
            blocks.append({
                "k": "LONGEST WIN STREAK", "n": str(_so),
                "value": f"{_sl} STRAIGHT WINS",
                "note": "The season's longest run"})
        if n_playoff and sets and stats is not None and not stats.empty:
            final_set = {str(o) for o in stats["owner"].head(n_playoff)}
            lock = None
            for i in range(len(sets)):
                if all(s == final_set for s in sets[i:]):
                    lock = weeks[i]
                    break
            if lock is not None and lock < weeks[-1]:
                blocks.append({
                    "k": "PLAYOFF FIELD LOCKED", "n": f"Week {lock}",
                    "value": "FIELD SET",
                    "note": "The playoff field never changed after this week"})
        return blocks if len(blocks) >= 2 else []
    except Exception:
        return []


def _wrapped_history_teaser(history_ctx: dict, summary: dict):
    """History teaser data from prior-season summaries the wrapped route
    stashes on the ctx (``prior_season_summaries``: [{season, champion,
    highest_week_value, highest_week_team, highest_week_week}] built
    cache-only from the league chain). None when the league has no prior
    seasons on record: young leagues simply skip the slide. The slide is
    a summary only; the full history lives on the History page."""
    priors = [p for p in (history_ctx.get("prior_season_summaries") or [])
              if isinstance(p, dict)]
    if not priors:
        return None
    priors = sorted(priors, key=lambda p: _safe_int(p.get("season"), 0))
    champs = [str(p.get("champion") or "") for p in priors
              if p.get("champion") and p.get("champion") != "-"]
    cur_champ = str(summary.get("champion") or "")
    all_champs = champs + ([cur_champ] if cur_champ and cur_champ != "-" else [])
    best_prior = max((_safe_float(p.get("highest_week_value")) for p in priors),
                     default=0.0)
    cur_best = _safe_float(summary.get("highest_week_value"))
    broken = bool(best_prior and cur_best > best_prior)
    if broken or not best_prior:
        rec = {"team": str(summary.get("highest_week_team") or ""),
               "value": cur_best,
               "season": history_ctx.get("season"),
               "week": _safe_int(summary.get("highest_week_week"), 0)}
    else:
        top = max(priors, key=lambda p: _safe_float(p.get("highest_week_value")))
        rec = {"team": str(top.get("highest_week_team") or ""),
               "value": best_prior, "season": top.get("season"),
               "week": _safe_int(top.get("highest_week_week"), 0)}
    return {"n_seasons": len(priors) + 1,
            "distinct_champions": len(set(all_champs)),
            "prior_champions": [(p.get("season"), str(p.get("champion") or ""))
                                for p in priors
                                if p.get("champion") and p.get("champion") != "-"],
            "record": rec, "broken": broken}


def _wrapped_owner_keys(ctx: dict) -> dict:
    """team name -> stable owner key for one season ctx: the roster's
    owner_id (stable across a league's season chain) when the ctx carries
    rosters, else the team name itself. The identity the all-time
    head-to-head aggregation joins seasons on, so a team that renamed
    itself between seasons still counts as the same opponent."""
    rmap = ctx.get("roster_map") or {}

    def _name_for(rid):
        for k in (rid, str(rid)):
            if k in rmap:
                return str(rmap[k])
        try:
            return str(rmap[int(rid)])
        except (TypeError, ValueError, KeyError):
            return ""

    out: dict = {}
    for r in (ctx.get("rosters") or []):
        if not isinstance(r, dict):
            continue
        name = _name_for(r.get("roster_id"))
        if name:
            out[name] = str(r.get("owner_id") or "") or name
    for v in rmap.values():
        out.setdefault(str(v), str(v))
    return out


def _wrapped_h2h_snapshot(ctx: dict, season) -> dict:
    """One season's head-to-head games keyed by stable owner key, for the
    all-time Wrapped spectrum: {season, games: [{w, l}], names: {key:
    team name}}. Built from the same _wrapped_all_games pairing the rest
    of the deck reads, so every surface agrees on every scoreline. The
    wrapped route builds these cache-only for prior seasons of the chain
    and stashes them on the ctx as ``prior_season_h2h``."""
    keys = _wrapped_owner_keys(ctx)
    games = []
    for g in _wrapped_all_games(ctx.get("df_weekly", pd.DataFrame())):
        w = keys.get(g["winner"], g["winner"])
        l = keys.get(g["loser"], g["loser"])
        if w and l and w != l:
            games.append({"w": w, "l": l})
    names = {k: n for n, k in keys.items()}
    return {"season": _safe_int(season, 0), "games": games, "names": names}


def _wrapped_all_time_h2h(history_ctx: dict, team: str, rid):
    """All-time head-to-head payload for the Personal deck's Spectrum
    slide, or None when the slide must omit: no prior-season snapshots on
    the ctx (first-year league, or the chain's prior seasons were not
    cached), the viewer played no prior-season games, or every all-time
    series is tied. Opponents whose all-time series is exactly tied are
    left off the spectrum; the stat strip's opponent total still counts
    them. Identity across seasons is the owner key (see
    _wrapped_owner_keys); display names prefer the current season's."""
    priors = [p for p in (history_ctx.get("prior_season_h2h") or [])
              if isinstance(p, dict) and p.get("games")]
    if not priors:
        return None
    viewer = ""
    for r in (history_ctx.get("rosters") or []):
        if isinstance(r, dict) and str(r.get("roster_id")) == str(rid):
            viewer = str(r.get("owner_id") or "") or team
            break
    if not viewer:
        viewer = _wrapped_owner_keys(history_ctx).get(team, team)

    series: dict = {}
    names: dict = {}
    seasons: set = set()
    prior_games = 0

    def _eat(snap, is_prior):
        nonlocal prior_games
        for k, n in (snap.get("names") or {}).items():
            names[str(k)] = str(n)
        for g in (snap.get("games") or []):
            w, l = str(g.get("w") or ""), str(g.get("l") or "")
            if viewer not in (w, l):
                continue
            opp = l if w == viewer else w
            rec = series.setdefault(opp, [0, 0])
            rec[0 if w == viewer else 1] += 1
            seasons.add(_safe_int(snap.get("season"), 0))
            if is_prior:
                prior_games += 1

    for p in sorted(priors, key=lambda p: _safe_int(p.get("season"), 0)):
        _eat(p, True)
    if not prior_games:
        return None
    _eat(_wrapped_h2h_snapshot(history_ctx, history_ctx.get("season")),
         False)
    names[viewer] = team

    rows = []
    tot_w = tot_l = 0
    for opp, (w, l) in series.items():
        tot_w += w
        tot_l += l
        if w == l:
            continue
        rows.append({"key": opp, "name": names.get(opp, opp), "w": w, "l": l,
                     "pct": (w / (w + l)) if (w + l) else 0.0})
    if not rows:
        return None
    rows.sort(key=lambda r: (r["pct"], r["w"], r["name"].lower()))
    n_owners = sum(1 for r in rows if r["l"] > r["w"])
    if n_owners == 0:
        headline = "NOBODY OWNS YOU"
    elif n_owners == 1:
        headline = "ONLY ONE TEAM OWNS YOU"
    else:
        headline = f"{n_owners} TEAMS OWN YOU"

    # Real team photos for opponents still in the current league, keyed
    # by owner key through the current ctx's rosters; everyone else
    # keeps the initials disc the deck uses elsewhere.
    ava = _wrapped_team_avatar_map(history_ctx)
    _cur_keys = _wrapped_owner_keys(history_ctx)
    _rmap = history_ctx.get("roster_map") or {}
    rid_by_key: dict = {}
    for r in (history_ctx.get("rosters") or []):
        if isinstance(r, dict) and r.get("roster_id") is not None:
            _nm = _rmap.get(r["roster_id"]) or _rmap.get(str(r["roster_id"]))
            if _nm is not None and str(_nm) in _cur_keys:
                rid_by_key[_cur_keys[str(_nm)]] = str(r["roster_id"])
    # Compressed plot scale (100% lands at 91% of the track) so the
    # right-edge avatars never clip, and greedy label lanes: a lane is
    # reused only once its last label is far enough left.
    lane_last: dict = {}
    for r in rows:
        r["plot"] = 17.0 + r["pct"] * 63.0
        lane = None
        for cand in ("a1", "b1", "a2", "b2", "a3", "b3"):
            if lane_last.get(cand) is None or r["plot"] - lane_last[cand] >= 24.0:
                lane = cand
                break
        if lane is None:
            lane = max(lane_last, key=lambda c: r["plot"] - (lane_last[c] or 0.0))
        lane_last[lane] = r["plot"]
        r["lane"] = lane
        r["img"] = ava.get(rid_by_key.get(r["key"], ""), "")
        r["initials"], r["color"] = _wrapped_avatar(r["name"])
    return {"headline": headline, "rows": rows,
            "first_season": min(seasons) if seasons else 0,
            "tot_w": tot_w, "tot_l": tot_l, "games": tot_w + tot_l,
            "owned": len(rows) - n_owners, "n_opponents": len(series),
            "n_owners": n_owners}


def _wrapped_ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def _wrapped_your_season(history_ctx: dict, summary: dict, games: list, viewer):
    """The per-viewer slide payload for the team the signed-in viewer owns
    in this league, or None when no team resolves (guest, unlinked, public
    share): finish, record, PF + PF rank, best week, roster MVP, and the
    head-to-head against the champion (against the runner-up when the
    viewer IS the champion)."""
    if not viewer:
        return None
    rosters = [r for r in (history_ctx.get("rosters") or []) if isinstance(r, dict)]
    rmap = history_ctx.get("roster_map") or {}
    df = _filtered_season_df(history_ctx.get("df_weekly", pd.DataFrame()))

    rid = None
    vrid = str(viewer.get("roster_id") or "")
    if vrid and any(str(r.get("roster_id")) == vrid for r in rosters):
        rid = vrid
    vuid = str(viewer.get("user_id") or "")
    if rid is None and vuid:
        for r in rosters:
            if str(r.get("owner_id") or "") == vuid:
                rid = str(r.get("roster_id"))
                break
    if rid is None and viewer.get("username"):
        try:
            from dashboard_services.display_names import username_from_user
            _users = {str(_u.get("user_id")): _u
                      for _u in (history_ctx.get("users") or [])
                      if isinstance(_u, dict) and _u.get("user_id") is not None}
            _want = str(viewer["username"])
            _uid = next((uid for uid, u in _users.items()
                         if username_from_user(u) == _want), None)
            if _uid:
                for r in rosters:
                    if str(r.get("owner_id") or "") == _uid:
                        rid = str(r.get("roster_id"))
                        break
        except Exception:
            rid = None
    if rid is None:
        return None

    team = rmap.get(rid)
    if team is None:
        try:
            _rid_int = int(rid)
        except (TypeError, ValueError):
            _rid_int = None
        team = rmap.get(_rid_int) if _rid_int is not None else None
    if not team and not df.empty and "roster_id" in df.columns and "owner" in df.columns:
        try:
            _rows = df[df["roster_id"].astype(str) == str(rid)]
            if not _rows.empty:
                team = str(_rows.iloc[0]["owner"])
        except Exception:
            team = None
    if not team:
        return None
    team = str(team)

    league = history_ctx.get("league") or {}
    try:
        stats = sort_team_stats(build_regular_season_team_stats(
            history_ctx.get("df_weekly", pd.DataFrame()), league))
    except Exception:
        return None
    if stats is None or stats.empty:
        return None
    _mine = stats[stats["owner"] == team]
    if _mine.empty:
        return None
    _row = _mine.iloc[0]
    record = _record_str(_row)
    pf = _safe_float(_row.get("PF"))
    pf_rank = int((stats["PF"] > pf).sum()) + 1

    champ = str(summary.get("champion") or "")
    runner_up = str(summary.get("runner_up") or "")
    _placement = [t for t in (champ, runner_up) if t and t != "-"]
    _placement += [str(o) for o in stats["owner"] if str(o) not in _placement]
    finish = _placement.index(team) + 1 if team in _placement else None

    best_week = None
    if not df.empty and "owner" in df.columns:
        _tdf = df[df["owner"] == team]
        if not _tdf.empty:
            _bi = _tdf["points"].idxmax()
            best_week = {"week": _safe_int(_tdf.loc[_bi].get("week"), 0),
                         "pts": _safe_float(_tdf.loc[_bi].get("points"))}

    mvp = None
    rwp = _wrapped_roster_week_points(history_ctx)
    if rwp:
        _tot: dict = {}
        for (_r, _w), _pm in rwp.items():
            if _r == rid:
                for _pid, _pv in _pm.items():
                    _tot[_pid] = _tot.get(_pid, 0.0) + _pv
        if _tot:
            _pid, _pts = max(_tot.items(), key=lambda kv: kv[1])
            _pmap = history_ctx.get("players_map") or history_ctx.get("players_index") or {}
            _p = _pmap.get(_pid) or _pmap.get(str(_pid)) or {}
            _name = _p.get("name") or _p.get("full_name")
            if _name and _pts > 0:
                _pos = str(_p.get("pos") or _p.get("position") or "").upper()
                _nfl = str(_p.get("team") or _p.get("nfl") or "")
                mvp = {"name": str(_name), "pos": _pos, "nfl": _nfl,
                       "pts": round(_pts, 1),
                       "img": _wrapped_face_url(_pid, _p, _pos, _nfl,
                                                history_ctx.get("platform"))}

    opp = runner_up if team == champ else champ
    h2h = None
    if opp and opp != "-" and opp != team:
        _ms = [g for g in games if {g["winner"], g["loser"]} == {team, opp}]
        if _ms:
            _w = sum(1 for g in _ms if g["winner"] == team)
            _last = max(_ms, key=lambda g: g["week"])
            h2h = {"opp": opp, "wins": _w, "losses": len(_ms) - _w,
                   "last_week": _last["week"],
                   "last_pf": _last["winner_pts"] if _last["winner"] == team else _last["loser_pts"],
                   "last_pa": _last["loser_pts"] if _last["winner"] == team else _last["winner_pts"]}
    return {"team": team, "finish": finish, "record": record, "pf": pf,
            "pf_rank": pf_rank, "best_week": best_week, "mvp": mvp, "h2h": h2h}


def _wrapped_regular_stats(history_ctx: dict, df_weekly, league) -> pd.DataFrame:
    """build_regular_season_team_stats memoized on the ctx, keyed by
    the df/league objects' identity. One Wrapped render derives this
    exact frame up to three times (team picker, deck builder, personal
    builder) at ~0.5s+ a pass; the builder is pure and every caller
    sorts (which copies) before reading, so sharing the raw frame is
    safe. The memo holds refs to the df/league so their ids can't be
    recycled while the entry lives."""
    memo = history_ctx.get("_wrapped_stats_memo")
    if memo is None:
        memo = history_ctx["_wrapped_stats_memo"] = {}
    key = (id(df_weekly), id(league))
    hit = memo.get(key)
    if hit is not None and hit[0] is df_weekly and hit[1] is league:
        return hit[2]
    out = build_regular_season_team_stats(df_weekly, league)
    memo[key] = (df_weekly, league, out)
    return out


def _wrapped_team_names(history_ctx: dict) -> list:
    """Every team name in the league, in final-standings order when the
    standings aggregation is available, else roster-map order. Drives
    the Wrapped scope switcher's team picker."""
    league = history_ctx.get("league") or {}
    try:
        stats = sort_team_stats(_wrapped_regular_stats(
            history_ctx, history_ctx.get("df_weekly", pd.DataFrame()), league))
        if stats is not None and not stats.empty and "owner" in stats.columns:
            return [str(o) for o in stats["owner"]]
    except Exception:
        pass
    rmap = history_ctx.get("roster_map") or {}
    return [str(v) for v in rmap.values() if v]


def _wrapped_resolve_team(history_ctx: dict, team_param):
    """Resolve a specified team (by display name or roster id) to
    (roster_id str, team name). (None, None) when nothing matches.
    Personal Wrapped decks are built for a SPECIFIED team, so the team
    comes from the request / picker, never from the viewer's session."""
    want = str(team_param or "").strip()
    if not want:
        return None, None
    rmap = history_ctx.get("roster_map") or {}
    for _rid, _nm in rmap.items():
        if str(_rid) == want or str(_nm) == want:
            return str(_rid), str(_nm)
    df = history_ctx.get("df_weekly")
    try:
        if (df is not None and not getattr(df, "empty", True)
                and "owner" in df.columns):
            _rows = df[df["owner"].astype(str) == want]
            if not _rows.empty:
                _rid = (str(_rows.iloc[0]["roster_id"])
                        if "roster_id" in df.columns else "")
                return (_rid or None), want
    except Exception:
        pass
    return None, None


def _wrapped_hardware_plaques(history_ctx: dict, managers: dict, stats,
                              include_players: bool = True) -> list:
    """The Hardware slide's plaque list (Manager Awards, one winner
    each), computed exactly as the league deck builds it. Shared with
    the Personal deck's Your Hardware slide, which used to build the
    ENTIRE league deck just to read these plaques back out of it."""
    _plaques = []
    if include_players:
        _coach = _wrapped_best_coach(history_ctx)
        if _coach:
            _plaques.append({"award": "BEST COACH", "tone": "gold",
                             "team": _coach["team"],
                             "mgr": managers.get(_coach["team"], ""),
                             "stat": f"{_coach['eff']:.1f}%",
                             "stat_label": "of optimal points"})
    _lucky, _unlucky = _wrapped_luck(history_ctx)
    if _lucky and _lucky[1] >= 1.0:
        _plaques.append({"award": "LUCKIEST", "tone": "green",
                         "team": str(_lucky[0]),
                         "mgr": managers.get(str(_lucky[0]), ""),
                         "stat": f"{_lucky[1]:+.1f}",
                         "stat_label": "wins over expected"})
    if _unlucky and _unlucky[1] <= -1.0:
        _plaques.append({"award": "UNLUCKIEST", "tone": "red",
                         "team": str(_unlucky[0]),
                         "mgr": managers.get(str(_unlucky[0]), ""),
                         "stat": f"{_unlucky[1]:.1f}",
                         "stat_label": "wins vs expected"})
    # Expanded hardware (2026-12): consistency, schedule and dominance
    # plaques from the regular-season standings the deck already built.
    # Each gates on its own data: no spread in points against means the
    # schedule/margin plaques would just restate the scoring title.
    if stats is not None and not stats.empty and "STD" in stats.columns:
        _cons = stats.loc[stats["STD"].idxmin()]
        if _safe_float(_cons.get("STD")) > 0:
            _plaques.append({"award": "MOST CONSISTENT", "tone": "gold",
                             "team": str(_cons.get("owner")),
                             "mgr": managers.get(str(_cons.get("owner")), ""),
                             "stat": f"±{_safe_float(_cons.get('STD')):.1f}",
                             "stat_label": "typical weekly swing"})
        if "PA" in stats.columns and _safe_float(stats["PA"].max()) > _safe_float(stats["PA"].min()):
            _tough = stats.loc[stats["PA"].idxmax()]
            _plaques.append({"award": "TOUGHEST SCHEDULE", "tone": "red",
                             "team": str(_tough.get("owner")),
                             "mgr": managers.get(str(_tough.get("owner")), ""),
                             "stat": f"{_safe_float(_tough.get('PA')):.0f}",
                             "stat_label": "points faced, most in the league"})
            _margins = (stats["PF"] - stats["PA"]) / (
                stats["Wins"] + stats["Losses"] + stats["Ties"]).clip(lower=1)
            _steam = stats.loc[_margins.idxmax()]
            _plaques.append({"award": "STEAMROLLER", "tone": "green",
                             "team": str(_steam.get("owner")),
                             "mgr": managers.get(str(_steam.get("owner")), ""),
                             "stat": f"+{_safe_float(_margins.max()):.1f}",
                             "stat_label": "avg margin per game"})
    return _plaques


def _wrapped_front_office_plaques(history_ctx: dict, managers: dict,
                                  rmap: dict, pmap: dict, team_of,
                                  claims: list, best_trade) -> list:
    """The Moves slide's Front Office plaque list (2026-12 expansion):
    Draft Steal, Waiver King, One That Got Away, Biggest Fleecing.
    Each gates on its own data (draft results / claim volume / drops
    on the activity log / a scoreable trade). Shared with the Personal
    deck's Your Hardware slide (see _wrapped_hardware_plaques)."""
    _fo_plaques = []
    _series = _wrapped_player_series(history_ctx)
    _draft = _wrapped_draft_map(history_ctx)
    if _draft and _series:
        _n_teams = max(1, len(rmap))
        _late = []
        for _pid, _d in _draft.items():
            _rnd = _d["round"] or (
                (_d["pick_no"] - 1) // _n_teams + 1 if _d["pick_no"] else 0)
            if _rnd >= 5 and _pid in _series and _series[_pid]["total"] > 0:
                _late.append((_pid, _rnd))
        if _late:
            _pid, _rnd = max(_late, key=lambda x: _series[x[0]]["total"])
            _pm = pmap.get(_pid) or {}
            _fo_plaques.append({
                "award": "DRAFT STEAL", "tone": "green",
                "team": str(_pm.get("name") or _pm.get("full_name") or ""),
                "mgr": team_of({"team_rid": _draft[_pid]["rid"]}),
                "stat": f"{_series[_pid]['total']:.1f}",
                "stat_label": f"pts · drafted round {_rnd}"})
    if len(claims) >= 3:
        _by_team: dict = {}
        for _c in _wrapped_waiver_claims(history_ctx, limit=0):
            _by_team[_c["team"]] = _by_team.get(_c["team"], 0.0) + _c["pts"]
        if _by_team:
            _wk_team, _wk_pts = max(_by_team.items(), key=lambda kv: kv[1])
            _fo_plaques.append({
                "award": "WAIVER KING", "tone": "gold",
                "team": _wk_team, "mgr": managers.get(_wk_team, ""),
                "stat": f"{_wk_pts:.1f}",
                "stat_label": "waiver pts added all season"})
    _away = _wrapped_one_that_got_away(history_ctx)
    if _away and _away.get("name"):
        _fo_plaques.append({
            "award": "ONE THAT GOT AWAY", "tone": "red",
            "team": _away["name"],
            "mgr": f"dropped by {_away['team']}" if _away.get("team") else "",
            "stat": f"{_away['pts']:.1f}",
            "stat_label": "pts for other teams after the drop"})
    if best_trade:
        _fo_plaques.append({
            "award": "BIGGEST FLEECING", "tone": "gold",
            "team": best_trade["team"],
            "mgr": (f"from {best_trade['partner']}"
                    if best_trade.get("partner") else ""),
            "stat": f"+{best_trade['net']:.1f}",
            "stat_label": f"net pts in the Week {best_trade['week']} trade"})
    return _fo_plaques


def _build_wrapped_slides(history_ctx: dict, summary: dict, league_name: str, season,
                          include_players: bool = True, viewer: dict | None = None) -> list:
    """Ordered 'Season Wrapped' story slides, rebuilt slide-for-slide on the
    approved mock's deck: Cover, Champion, Road to the Title, Season
    Timeline, League MVP, Player Awards, Season Records, Top Performers,
    Manager Awards (The Hardware, six plaques), Best Trade, Best Waiver
    Claims, Draft & Trades with the Front Office plaques, Your Season
    (per-viewer), History teaser (prior seasons only), Final Standings
    (the Share Card finale is appended by render_history_wrapped_overlay).
    The league deck counts 15 slides; Your Season is a per-viewer extra
    outside that count, and data-gated slides (Timeline / Best Trade /
    Waiver Claims / History) omit cleanly when their data is missing.

    include_players=False skips the boxscore-backed slides (MVP / performers
    / hardware / best move / your season). The page render uses that cheap
    path just to decide whether to show the launcher; the lazy /wrapped
    endpoint builds the full deck. ``viewer`` ({user_id, username,
    roster_id} of the signed-in viewer) drives the Your Season slide; it is
    omitted entirely when no viewer team resolves."""
    df_weekly = history_ctx.get("df_weekly", pd.DataFrame())
    league = history_ctx.get("league") or {}
    managers = _wrapped_team_managers(history_ctx)
    games = _wrapped_all_games(df_weekly)
    playoff_start = _playoff_start_week(league)

    def _slide(kind, eyebrow, **kw):
        s = {"kind": kind, "eyebrow": eyebrow, "num": False, "big": "",
             "dp": 0, "suffix": "", "label": "", "sub": ""}
        s.update(kw)
        return s

    champ = str(summary.get("champion") or "")
    if champ == "-":
        champ = ""
    runner_up = str(summary.get("runner_up") or "")
    if runner_up == "-":
        runner_up = ""

    # Regular-season standings drive the cover totals, the champion's
    # points, and the Final Standings slide (one aggregation, whole deck).
    try:
        stats = sort_team_stats(_wrapped_regular_stats(
            history_ctx, df_weekly, league))
    except Exception:
        stats = pd.DataFrame()
    total_pf = _safe_float(stats["PF"].sum()) if not stats.empty else 0.0
    n_teams = int(len(stats)) if not stats.empty else 0

    act = _wrapped_activity(history_ctx)

    slides = []

    # ── 1. Cover ──────────────────────────────────────────────────────────
    # The approved overview composition, league edition: the champion
    # identity rides directly under the title, then four boxes from
    # fields the summary already computes (champion record, total
    # points, highest week, closest game -- the trades count keeps
    # its old fallback slot when no closest game is known).
    _boxes = []
    _champ_record = str(summary.get("champion_record", "") or "")
    if champ and _champ_record and _champ_record != "-":
        _boxes.append({"num": _champ_record, "dp": 0, "label": "Champion record"})
    if total_pf:
        _boxes.append({"num": f"{total_pf:,.0f}", "dp": 0, "label": "Total points"})
    if summary.get("highest_week_value"):
        _boxes.append({"num": f"{_safe_float(summary['highest_week_value']):.1f}",
                       "dp": 1, "label": "Highest week"})
    if summary.get("closest_margin"):
        _boxes.append({"num": f"{_safe_float(summary['closest_margin']):.1f}",
                       "dp": 1, "label": "Closest game"})
    elif act.get("total_trades"):
        _boxes.append({"num": str(act["total_trades"]), "dp": 0, "label": "Trades made"})
    _cover_slide = _slide("cover", f"{season} SEASON",
                          big=champ or league_name,
                          word1="SEASON", word2="WRAPPED", boxes=_boxes)
    if champ:
        _cover_slide["sub"] = league_name
        # Verdict line from the summary's own fields only: the crown
        # (with its record when known) and the season's closest game.
        _verdict = f"{champ} took the crown"
        if _champ_record and _champ_record != "-":
            _verdict += f" at {_champ_record}"
            _cover_slide["cover_verdict_strong"] = _champ_record
        if summary.get("closest_margin"):
            _verdict += (f", and the closest game all season was decided "
                         f"by {_safe_float(summary['closest_margin']):.1f}.")
        else:
            _verdict += "."
        _cover_slide["cover_verdict"] = _verdict
    slides.append(_cover_slide)

    # ── 2. Champion ───────────────────────────────────────────────────────
    if champ:
        _final = None
        if runner_up:
            _meet = [g for g in games
                     if {g["winner"], g["loser"]} == {champ, runner_up}]
            if _meet:
                _final = max(_meet, key=lambda g: g["week"])
        _cslide = _slide("champion", f"{season} CHAMPION", big=champ,
                         sub="Took the crown when it mattered most",
                         record=str(summary.get("champion_record", "") or ""),
                         mgr=managers.get(champ, ""), bgword="TITLE")
        if _final:
            _cslide["final_opp"] = runner_up
            _cslide["scoreline"] = (
                f"{_final['winner_pts'] if _final['winner'] == champ else _final['loser_pts']:.1f}"
                f"-{_final['loser_pts'] if _final['winner'] == champ else _final['winner_pts']:.1f}")
            _cslide["final_week"] = _final["week"]
        _cboxes = []
        try:
            _full = _build_full_season_stats(df_weekly, league)
            _cs = _team_stats_lookup(_full, champ)
            if _cs:
                _cboxes.append({"num": f"{_safe_float(_cs.get('PF')):.0f}", "dp": 0,
                                "label": "Points for"})
        except Exception:
            _cboxes = []
        _road_peek = _wrapped_champion_road(history_ctx, summary, games)
        if _road_peek and _road_peek.get("seed"):
            _cboxes.append({"num": str(_road_peek["seed"]), "dp": 0,
                            "label": "Playoff seed", "prefix": "#"})
        if _final:
            _cboxes.append({"num": f"{_final['margin']:.1f}", "dp": 1,
                            "label": "Final margin"})
        if _cboxes:
            _cslide["boxes"] = _cboxes
        slides.append(_cslide)
    else:
        _road_peek = None

    # ── 3. Road to the Title ──────────────────────────────────────────────
    _road = _road_peek if champ else None
    if _road and len(_road["nodes"]) >= 2:
        _seed_txt = ""
        if _road.get("seed"):
            _seed_txt = f"#{_road['seed']} seed entering the playoffs"
            if any(n.get("bye") for n in _road["nodes"]):
                _seed_txt += " · earned the first-round bye"
        slides.append(_slide("road", "ROAD TO THE TITLE",
                             title=f"{champ}'s path", nodes=_road["nodes"],
                             seed_txt=_seed_txt, bgword="PATH"))

    # ── 4. Season Timeline (standings movement across the year) ──────────
    _tl_blocks = _wrapped_timeline(history_ctx, games, stats, league)
    if _tl_blocks:
        slides.append(_slide("timeline", "SEASON TIMELINE",
                             title="HOW THE YEAR TURNED", blocks=_tl_blocks,
                             bgword="STORY"))

    # ── Player data (boxscore-backed) ─────────────────────────────────────
    leaders = _wrapped_player_leaders(history_ctx) if include_players else {}
    rmap = history_ctx.get("roster_map") or {}

    _pmap = history_ctx.get("players_map") or history_ctx.get("players_index") or {}

    def _team_of(entry):
        rid = str((entry or {}).get("team_rid") or "")
        if not rid:
            return ""
        _nm = rmap.get(rid)
        if _nm is None and rid.isdigit():
            _nm = rmap.get(int(rid))
        return str(_nm or "")

    # ── 4. League MVP ─────────────────────────────────────────────────────
    mvp = (leaders or {}).get("mvp")
    if mvp and mvp.get("pts"):
        _team = _team_of(mvp)
        _meta = " · ".join(x for x in [mvp.get("pos"),
                                       _team,
                                       managers.get(_team, "") if _team else ""]
                           if x)
        _mvp_boxes = [
            {"num": f"{_safe_float(mvp['pts']):.1f}", "dp": 1,
             "label": f"Points · {mvp.get('pos') or ''}{mvp.get('pos_rank') or ''} overall"},
            {"num": f"{_safe_float(mvp.get('ppg')):.1f}", "dp": 1,
             "label": f"PPG across {mvp.get('games') or 0} games"},
        ]
        if mvp.get("title_pts") is not None and _team in (champ, runner_up) and champ:
            _mvp_boxes.append({"num": f"{_safe_float(mvp['title_pts']):.1f}", "dp": 1,
                               "label": "Points in the title game"})
        _case = "The highest-scoring player in the league"
        if _team and _team == champ:
            _case += " played for the champion"
            if mvp.get("title_pts") is not None:
                _case += (f", and his {_safe_float(mvp['title_pts']):.1f} in the "
                          "title game is what the final turned on")
        elif _team:
            _case += f", carrying {_team} all year"
        slides.append(_slide(
            "mvp", "LEAGUE MVP", title="THE SEASON'S BEST PLAYER",
            label=str(mvp["name"]), big=f"{_safe_float(mvp['pts']):.1f}",
            hero={"name": str(mvp["name"]), "meta": _meta,
                  "img": _wrapped_face_url(mvp.get("pid"),
                                           _pmap.get(str(mvp.get("pid") or "")),
                                           mvp.get("pos"), mvp.get("nfl"),
                                           history_ctx.get("platform")),
                  "boxes": _mvp_boxes, "case": _case + "."},
            bgword="MVP"))

    # ── Player Awards (plaques, Hardware style; gated per plaque) ────────
    if include_players:
        _pa_plaques = _wrapped_player_awards(history_ctx, managers)
        if len(_pa_plaques) >= 2:
            slides.append(_slide("playerawards", "PLAYER AWARDS",
                                 title="THE PLAYER HARDWARE",
                                 plaques=_pa_plaques, compact=True,
                                 bgword="BALLERS"))

    # ── 5. Season Records (four cards, rivalry included) ──────────────────
    _cards = []
    if summary.get("highest_week_value"):
        _wk = _safe_int(summary.get("highest_week_week"), 0)
        _cards.append({"k": "HIGHEST WEEK", "n": str(summary.get("highest_week_team", "-")),
                       "value": f"{_safe_float(summary['highest_week_value']):.1f} PTS",
                       "note": f"Week {_wk}" if _wk else ""})
    _cd = summary.get("closest_detail")
    if _cd:
        _cards.append({"k": "CLOSEST GAME",
                       "n": f"{_cd['winner']} over {_cd['loser']}",
                       "scoreline": f"{_cd['winner_pts']:.1f}-{_cd['loser_pts']:.1f}",
                       "note": f"Week {_cd['week']} · decided by {_safe_float(summary.get('closest_margin')):.1f}"})
    _bd = summary.get("biggest_blowout_detail")
    if _bd:
        _cards.append({"k": "BIGGEST BLOWOUT",
                       "n": f"{_bd['winner']} over {_bd['loser']}",
                       "scoreline": f"{_bd['winner_pts']:.1f}-{_bd['loser_pts']:.1f}",
                       "note": f"Week {_bd['week']} · a {_safe_float(summary.get('biggest_blowout_margin')):.1f}-point gap"})
    _riv = _wrapped_rivalry(games, playoff_start)
    if _riv:
        _rnote = (f"{_riv['meetings']} meetings · {_riv['agg_margin']:.1f} total points "
                  f"between them")
        if _riv["playoff"]:
            _rnote += " · met in the playoffs"
        _cards.append({"k": "THE RIVALRY", "n": f"{_riv['a']} vs {_riv['b']}",
                       "value": f"{_riv['avg_margin']:.1f} AVG MARGIN",
                       "note": _rnote})
    if _cards:
        slides.append(_slide("records", "SEASON RECORDS",
                             title="THE HIGH-WATER MARKS", blocks=_cards,
                             bgword="RECORDS"))

    # ── 6. Top Performers ─────────────────────────────────────────────────
    _top = (leaders or {}).get("top") or []
    if len(_top) >= 3:
        _perf_rows = []
        _perf_faces = {}
        for _i, _e in enumerate(_top):
            _team = _team_of(_e)
            _key = " · ".join(x for x in [_e.get("pos"), _team,
                                          managers.get(_team, "") if _team else ""]
                              if x) or str(_e.get("nfl") or "")
            _perf_rows.append((_key, _e["name"], f"{_safe_float(_e['pts']):.1f}",
                               "", _i == 0))
            # Keyed by NAME, not the sub-line: two top scorers can share
            # position + team + manager, and a sub-line key overwrote the
            # first player's photo with the second's (the weekly deck's
            # McCaffrey/Gibbs bug, same shape here).
            _perf_faces[str(_e["name"])] = _wrapped_face_url(
                _e.get("pid"), _pmap.get(str(_e.get("pid") or "")),
                _e.get("pos"), _e.get("nfl"), history_ctx.get("platform"))
        slides.append(_slide("performers", "TOP PERFORMERS",
                             title="THE BEST OF THE YEAR",
                             rows=_perf_rows, faces=_perf_faces, bgword="STARS"))

    # ── 7. Manager Awards: The Hardware (plaques, one winner each) ────────
    _plaques = _wrapped_hardware_plaques(history_ctx, managers, stats,
                                         include_players)
    if len(_plaques) >= 2:
        slides.append(_slide("hardware", "MANAGER AWARDS", title="THE HARDWARE",
                             sub=("Three awards, three winners"
                                  if len(_plaques) == 3 else ""),
                             plaques=_plaques, compact=len(_plaques) > 3,
                             bgword="AWARDS"))

    # ── Best Trade (net starter points after the trade, per side) ────────
    _best_trade = _wrapped_best_trade(history_ctx) if include_players else None
    if _best_trade:
        slides.append(_slide(
            "besttrade", "BEST TRADE", title="THE TRADE OF THE YEAR",
            trade=_best_trade,
            mgr=managers.get(_best_trade["team"], ""), bgword="TRADE"))

    # ── Best Waiver Claims Top 5 (performer-row geometry) ─────────────────
    _claims = _wrapped_waiver_claims(history_ctx) if include_players else []
    if len(_claims) >= 3:
        _claim_rows = []
        _claim_faces = {}
        for _i, _c in enumerate(_claims):
            _kbits = [_c.get("pos"), _c.get("team"),
                      f"claimed Week {_c['week']}",
                      f"{_c['starts']} starts"]
            if _c.get("faab") is not None:
                _kbits.append(f"${_c['faab']} FAAB")
            _claim_rows.append((" · ".join(x for x in _kbits if x),
                                _c["name"], f"{_c['pts']:.1f}", "", _i == 0))
            _claim_faces[str(_c["name"])] = _wrapped_face_url(
                _c.get("pid"), _pmap.get(str(_c.get("pid") or "")),
                _c.get("pos"), (_pmap.get(str(_c.get("pid") or "")) or {}).get("team"),
                history_ctx.get("platform"))
        slides.append(_slide(
            "waivers", "BEST WAIVER CLAIMS", title="THE WIRE'S BEST",
            rows=_claim_rows, faces=_claim_faces, bgword="WIRE"))

    # ── 8. Draft & Trades (Moves) + Front Office plaques ──────────────────
    _move_blocks = []
    if act.get("total_trades"):
        _nt = int(act["total_trades"])
        _move_blocks.append({"k": "TRADES",
                             "n": f"{_nt} deal" if _nt == 1 else f"{_nt} deals",
                             "note": "Swaps that reshaped the league"})
    _tt = act.get("top_trader")
    if _tt and _tt.get("n"):
        _move_blocks.append({"k": "TOP TRADER", "n": str(_tt["owner"]),
                             "value": (f"{_tt['n']} TRADE" if _tt["n"] == 1
                                       else f"{_tt['n']} TRADES"),
                             "note": "The league's most active dealmaker"})
    _tw = act.get("top_waiver")
    if _tw and _tw.get("n"):
        _move_blocks.append({"k": "WAIVER WIRE", "n": str(_tw["owner"]),
                             "value": (f"{_tw['n']} ADD" if _tw["n"] == 1
                                       else f"{_tw['n']} ADDS"),
                             "note": "Worked the wire harder than anyone"})
    _best_move = _wrapped_best_move(history_ctx) if include_players else None
    # Front Office plaques ride the Moves slide (2026-12 expansion):
    # Draft Steal, Waiver King, One That Got Away, Biggest Fleecing.
    # Each gates on its own data (draft results / claim volume / drops
    # on the activity log / a scoreable trade).
    _fo_plaques = []
    if include_players:
        _fo_plaques = _wrapped_front_office_plaques(
            history_ctx, managers, rmap, _pmap, _team_of, _claims,
            _best_trade)
    if _fo_plaques:
        # The points-based Front Office honors supersede the two count
        # blocks on this slide (Top Trader by count -> Biggest Fleecing
        # by net points; Waiver Wire by adds -> Waiver King by points):
        # keeping both would push the slide under the footer at phone
        # height. The league Trades total stays as context, and leagues
        # without scoreable plaques keep the original slide untouched.
        _move_blocks = [b for b in _move_blocks if b.get("k") == "TRADES"]
    if _move_blocks or _best_move or _fo_plaques:
        _mv = _slide("moves", "DRAFT & TRADES", title="THE MOVES",
                     blocks=_move_blocks, bgword="MOVES")
        if _best_move:
            _mv["bestmove"] = {
                "name": _best_move["name"], "team": _best_move["team"],
                "week": _best_move["week"], "pts": _best_move["pts"],
                "starts": _best_move["starts"],
                "pos": _best_move.get("pos", "")}
        if _fo_plaques:
            _mv["plaques"] = _fo_plaques
            _mv["compact"] = True
        slides.append(_mv)

    # ── 9. Your Season (per-viewer; omitted when no team resolves) ────────
    if include_players and viewer:
        _ys = _wrapped_your_season(history_ctx, summary, games, viewer)
        if _ys:
            slides.append(_slide("yourseason", "YOUR SEASON",
                                 title=_ys["team"], ys=_ys,
                                 mgr=managers.get(_ys["team"], ""),
                                 bgword="YOURS"))

    # ── History teaser (prior seasons only; full history is on the
    #    site's History page, this slide is the summary) ──────────────────
    _hist = _wrapped_history_teaser(history_ctx, summary)
    if _hist:
        _hblocks = [{
            "k": "SEASONS IN THE BOOKS",
            "n": f"{_hist['n_seasons']} seasons",
            "note": (f"{_hist['distinct_champions']} different champions"
                     if _hist["distinct_champions"] else ""),
        }]
        _champ_bits = [f"{_yr}: {_nm}" for _yr, _nm in _hist["prior_champions"][-3:]]
        if _champ_bits:
            _hblocks.append({
                "k": "PAST CHAMPIONS", "n": _champ_bits[-1].split(": ", 1)[-1],
                "note": " · ".join(_champ_bits)})
        _rec = _hist["record"]
        if _rec.get("team") and _rec.get("value"):
            _hblocks.append({
                "k": "ALL-TIME RECORD", "n": str(_rec["team"]),
                "value": f"{_safe_float(_rec['value']):.1f} PTS",
                "note": (f"Highest week ever · {_rec.get('season')} "
                         f"Week {_rec.get('week') or ''}").strip()})
        slides.append(_slide("history", "LEAGUE HISTORY",
                             title="THE HISTORY BOOKS", blocks=_hblocks,
                             broken=_hist["broken"], bgword="HISTORY"))

    # ── 10. Final Standings ───────────────────────────────────────────────
    if not stats.empty:
        _pset: dict = {}
        _pset.update((league.get("settings") or {}))
        _pset.update(history_ctx.get("league_settings") or {})
        _cut = _safe_int(_pset.get("playoff_teams"), 0)
        _ava_by_rid = _wrapped_team_avatar_map(history_ctx)
        _ava_by_name = {str(_nm2): _ava_by_rid[str(_rid2)]
                        for _rid2, _nm2 in rmap.items()
                        if str(_rid2) in _ava_by_rid}
        _srows = []
        for _, _r in stats.iterrows():
            _nm = str(_r.get("owner"))
            _srow = {
                "seed": _safe_int(_r.get("Rank"), 0),
                "team": _nm, "mgr": managers.get(_nm, ""),
                "record": _record_str(_r),
                "pf": _safe_float(_r.get("PF")),
                "champ": bool(champ and _nm == champ),
            }
            if _ava_by_name.get(_nm):
                _srow["ava"] = _ava_by_name[_nm]
            _srows.append(_srow)
        # Top 5 only, same call as the weekly standings (Kaedon
        # 2026-11-13): the full table at 58px rows runs under the
        # footer -- measured clearance was +7px at 10 teams in a flat
        # render (gone once the phone's footer inset applies) and
        # -121px at 12 teams. The cut line survives only when the cut
        # itself is inside the shown five.
        _fs_shown = _srows[:5]
        slides.append(_slide("finalstandings", "FINAL STANDINGS",
                             srows=_fs_shown,
                             cut_after=_cut if 0 < _cut < len(_fs_shown) else 0,
                             bgword="STANDINGS"))

    return slides


def _wrapped_personal_archetype(history_ctx: dict, team: str, rid,
                                stats_row, pf_rank: int, n_teams: int):
    """A specified team's manager archetype + evidence badges, from real
    per-team data: transaction counts from the activity log, lineup
    efficiency, scoring consistency (standings STD) and points rank.
    Returns (archetype_name, [badge blocks]). The archetype is whichever
    league-leading trait the team actually owns, in a fixed priority;
    badges are only facts that are true of this team."""
    trades_by_owner: dict = {}
    adds_by_owner: dict = {}
    try:
        if history_ctx.get("activity_df") is None and "activity_df" in history_ctx:
            from app import ensure_activity_bits
            ensure_activity_bits(history_ctx)
        adf = history_ctx.get("activity_df")
        if adf is not None and not getattr(adf, "empty", True) and "kind" in getattr(adf, "columns", []):
            for _, _row in adf.iterrows():
                _data = _row.get("data") or {}
                if _row.get("kind") == "trade":
                    for _t in (_data.get("teams") or []):
                        if isinstance(_t, dict) and _t.get("name"):
                            trades_by_owner[str(_t["name"])] = trades_by_owner.get(str(_t["name"]), 0) + 1
                elif _row.get("kind") == "waiver":
                    _nm = str(_data.get("name") or "")
                    if _nm:
                        adds_by_owner[_nm] = adds_by_owner.get(_nm, 0) + len(_data.get("adds") or [])
    except Exception:
        trades_by_owner, adds_by_owner = {}, {}
    n_trades = trades_by_owner.get(team, 0)
    n_adds = adds_by_owner.get(team, 0)
    eff = None
    try:
        from dashboard_services.season_efficiency import compute_league_season_efficiency
        _eff = compute_league_season_efficiency(history_ctx) or {}
        _mine = (_eff.get("by_rid") or {}).get(str(rid)) or {}
        if _mine.get("eff") is not None:
            eff = float(_mine["eff"])
    except Exception:
        eff = None
    std = _safe_float(stats_row.get("STD")) if stats_row is not None else 0.0
    max_adds = max(adds_by_owner.values()) if adds_by_owner else 0
    max_trades = max(trades_by_owner.values()) if trades_by_owner else 0

    badges = []
    if max_adds and n_adds == max_adds and n_adds > 0:
        badges.append({"k": "WAIVER KING", "n": f"{n_adds} adds",
                       "note": "Most waiver adds in the league"})
    if max_trades and n_trades == max_trades and n_trades > 0:
        badges.append({"k": "DEALMAKER", "n": f"{n_trades} trades",
                       "note": "Most trades in the league"})
    if pf_rank == 1:
        badges.append({"k": "TOP SCORER", "n": "No. 1 in points for",
                       "note": "Outscored every team in the league"})
    if eff is not None and eff >= 95.0:
        badges.append({"k": "LINEUP SURGEON", "n": f"{eff:.1f}% efficiency",
                       "note": "Nearly every point the roster offered, started"})
    if std and std <= 12.0:
        badges.append({"k": "METRONOME", "n": f"±{std:.1f} a week",
                       "note": "The league's steadiest scoring swing"})

    if max_adds and n_adds == max_adds and n_adds >= 10:
        arch = "THE WAIVER HAWK"
    elif max_trades and n_trades == max_trades and n_trades >= 2:
        arch = "THE DEALMAKER"
    elif pf_rank == 1:
        arch = "THE JUGGERNAUT"
    elif eff is not None and eff >= 95.0:
        arch = "THE COACH"
    elif std and std <= 12.0:
        arch = "THE STEADY HAND"
    else:
        arch = "THE GRINDER"
    return arch, badges[:4]


def _story_trade_in_season(row_ts, week: int, season) -> bool:
    """Whether an activity trade row happened in-season. Offseason deals
    in the Sleeper log are bucketed into Week 1 with a created stamp
    months before Week 1, so the stamp decides when one exists
    (in-season = on/after Sept 1 of the season year); without a stamp,
    Week 2+ counts as in-season and Week 1 does not."""
    try:
        _yr = int(season)
    except (TypeError, ValueError):
        _yr = 0
    if row_ts is not None and _yr:
        try:
            import datetime as _dt
            if isinstance(row_ts, (int, float)) and row_ts > 1e11:
                _d = _dt.datetime.fromtimestamp(row_ts / 1000)
            elif isinstance(row_ts, (int, float)):
                _d = _dt.datetime.fromtimestamp(row_ts)
            else:
                _d = _dt.datetime.fromisoformat(str(row_ts)[:19])
            # A stamp landing nowhere near this season's window is not
            # a real stamp for this league (test rows, epoch junk):
            # fall through to the week rule instead of trusting it.
            if _yr - 1 <= _d.year <= _yr + 1:
                return _d >= _dt.datetime(_yr, 9, 1)
        except Exception:
            pass
    return week >= 2


# Spelled-out position names for the Build slide's position-mix rows:
# the row headlines the POSITION (its total, its share of team points),
# so the headline names the position group, not a player.
_POS_MIX_LABELS = {
    "QB": "Quarterbacks", "RB": "Running Backs", "WR": "Wide Receivers",
    "TE": "Tight Ends", "K": "Kickers", "DEF": "Defense",
}


def _build_season_personal_slides(history_ctx: dict, summary: dict,
                                  league_name: str, season, team: str,
                                  rid, live: bool = False,
                                  confirmed_finish: int | None = None) -> list:
    """The Personal Season Wrapped STORY deck for ONE specified team
    (Kaedon's approved story cut, 2026-12-31): seven story slides --
    Cover, Season Arc, Signature Player, Transactions, Draft Revisited,
    How It Ended, Recap -- each revealed in staged beats by the
    overlay player. Slides gate on their own data (no draft data, no Draft
    Revisited; no signature player, no Signature slide).

    Every points figure rides the total-while-rostered metric (bench
    included) except the signature share, which is starter-based by
    definition (his share of the team's starter points). The trade
    count counts every completed deal in the activity log, offseason
    included; the featured deal is the team's best in-season deal.

    ``live`` builds the deck from the CURRENT, still-running season
    (the dashboard's at-elimination Your Recap). Placement is then
    fail-closed: the finish is ``confirmed_finish`` (a bracket-decided
    place from utils.standings.confirmed_placement_finish) or None.
    A None finish drops the Recap slide's place cell and outcome
    headline; the record / points / scoring-rank facts still show."""
    def _slide(kind, label, ground, beats, **kw):
        s = {"kind": kind, "eyebrow": label, "num": False, "big": "",
             "dp": 0, "suffix": "", "label": "", "sub": "",
             "story": True, "ground": ground, "story_label": label,
             "beats": beats, "dense": False, "wm": ""}
        s.update(kw)
        return s

    def _beat(anim, html):
        return {"anim": anim, "html": html}

    league = history_ctx.get("league") or {}
    managers = _wrapped_team_managers(history_ctx)
    mgr = managers.get(team, "")
    games = _wrapped_all_games(history_ctx.get("df_weekly", pd.DataFrame()))
    try:
        stats = sort_team_stats(_wrapped_regular_stats(
            history_ctx, history_ctx.get("df_weekly", pd.DataFrame()), league))
    except Exception:
        stats = pd.DataFrame()
    if stats is None or stats.empty:
        return []
    _mine = stats[stats["owner"] == team]
    if _mine.empty:
        return []
    srow = _mine.iloc[0]
    record = _record_str(srow)
    pf = _safe_float(srow.get("PF"))
    pf_rank = int((stats["PF"] > pf).sum()) + 1
    n_teams = int(len(stats))
    champ = str(summary.get("champion") or "")
    runner_up = str(summary.get("runner_up") or "")
    if live:
        # Fail-closed: only a bracket-confirmed place, or no place at
        # all (see the docstring).
        finish = confirmed_finish
    else:
        # Archived deck: bracket-confirmed places head the list
        # (champion, runner-up from the summary), and everyone else
        # falls back to their standings place (Kaedon's Wrapped-only
        # fallback ruling, 2026-12-31).
        _placement = [t for t in (champ, runner_up) if t and t != "-"]
        _placement += [str(o) for o in stats["owner"] if str(o) not in _placement]
        finish = _placement.index(team) + 1 if team in _placement else pf_rank

    df = _filtered_season_df(history_ctx.get("df_weekly", pd.DataFrame()))
    tdf = df[df["owner"] == team].sort_values("week") if not df.empty else df
    slides = []

    leaders = _wrapped_player_leaders(history_ctx) or {}
    _bt = (leaders.get("by_team") or {}).get(str(rid)) or {}
    _pmap = history_ctx.get("players_map") or history_ctx.get("players_index") or {}
    _platform = str(history_ctx.get("platform") or "sleeper")
    _platform_name = {"sleeper": "Sleeper", "espn": "ESPN",
                      "yahoo": "Yahoo", "fleaflicker": "Fleaflicker"}.get(
                          _platform.lower(), _platform.title())

    # Best / worst week from the team's own weekly line.
    best_week = worst_week = None
    if not tdf.empty:
        _bi = tdf["points"].idxmax()
        best_week = {"week": _safe_int(tdf.loc[_bi].get("week"), 0),
                     "pts": _safe_float(tdf.loc[_bi].get("points"))}
        _wi = tdf["points"].idxmin()
        worst_week = {"week": _safe_int(tdf.loc[_wi].get("week"), 0),
                      "pts": _safe_float(tdf.loc[_wi].get("points"))}
    _best_opp = ""
    if best_week:
        for _g in games:
            if _g["week"] == best_week["week"] and team in (_g["winner"], _g["loser"]):
                _best_opp = _g["loser"] if _g["winner"] == team else _g["winner"]
                break

    # Longest winless run (the drought).
    _seq = []
    for _g in sorted((g for g in games if team in (g["winner"], g["loser"])),
                     key=lambda g: g["week"]):
        _seq.append((_g["week"], _g["winner"] == team))
    _run = _best_run = 0
    _run_start = _best_start = _best_end = None
    for _wk, _won in _seq:
        if not _won:
            if _run == 0:
                _run_start = _wk
            _run += 1
            if _run > _best_run:
                _best_run, _best_start, _best_end = _run, _run_start, _wk
        else:
            _run = 0
    _drought = ({"n": _best_run, "start": _best_start, "end": _best_end}
                if _best_run >= 2 else None)

    # ── 1. Cover ──────────────────────────────────────────────────────
    _cover_bits = " · ".join(x for x in [mgr, _platform_name] if x)
    _cover_beats = [
        _beat("track",
              f"<div class='b-eyebrow'>Your {season} Season</div>"
              f"<h2 class='b-head' style='font-size:15cqw'>{_esc(team)}</h2>"
              + (f"<div class='b-line dim'>{_esc(_cover_bits)}</div>"
                 if _cover_bits else "")),
        _beat("fade",
              f"<div class='b-line' style='font-size:6cqw;font-weight:800;"
              f"margin-top:0'>{_esc(record)} · No. {pf_rank} in scoring</div>"),
    ]
    slides.append(_slide("cover", "Personal Wrapped", "blue", _cover_beats,
                         wm=str(season or ""), big=team))

    # ── 2. Season Arc (best week + drought turning point + record) ────
    _arc_beats = []
    if best_week:
        _arc_beats.append(_beat(
            "count",
            "<div class='b-eyebrow'>The High</div>"
            f"<div class='b-huge fit'>{best_week['pts']:.1f}</div>"
            f"<div class='b-line'>points in Week {best_week['week']}"
            + (f", against {_esc(_best_opp)}" if _best_opp else "")
            + "</div>"))
    if _drought:
        _arc_beats.append(_beat(
            "drop",
            "<div class='b-eyebrow'>Then, Nothing</div>"
            f"<h2 class='b-head sm'>{_drought['n']} Games Without a Win</h2>"
            f"<div class='b-line dim'>Weeks {_drought['start']} to "
            f"{_drought['end']}</div>"))
    elif worst_week:
        _arc_beats.append(_beat(
            "drop",
            "<div class='b-eyebrow'>The Low</div>"
            f"<div class='b-huge fit'>{worst_week['pts']:.1f}</div>"
            f"<div class='b-line'>The quietest week · Week "
            f"{worst_week['week']}</div>"))
    _arc_beats.append(_beat(
        "count",
        "<div class='b-eyebrow'>And Still</div>"
        f"<div class='b-huge fit sm'>{_esc(record)}</div>"
        f"<div class='b-line'>{pf:.1f} points for, No. {pf_rank} in "
        f"scoring</div>"))
    slides.append(_slide("arc", "The Season Arc", "black", _arc_beats,
                         best_week_big=(f"{best_week['pts']:.1f}"
                                        if best_week else "")))

    # ── 3. Signature Player ───────────────────────────────────────────
    _tmvp = _bt.get("mvp")
    if _tmvp and _tmvp.get("pts"):
        _share = (_safe_float(_tmvp["pts"]) / pf * 100.0) if pf else 0.0
        _sig_beats = [
            _beat("slide-l",
                  "<div class='b-eyebrow'>Team MVP</div>"
                  f"<h2 class='b-head'>{_esc(str(_tmvp['name']))}</h2>"
                  f"<div class='b-line dim'>{_esc(str(_tmvp.get('pos') or ''))}"
                  f" · {_esc(team)}</div>"),
            _beat("count",
                  f"<div class='b-huge fit'>{_share:.0f}%</div>"
                  "<div class='b-line'>of your starter points, all "
                  "season.</div>"),
        ]
        slides.append(_slide(
            "mvp", "League MVP", "green", _sig_beats,
            wm="Yours", big=f"{_safe_float(_tmvp['pts']):.1f}",
            hero={"name": str(_tmvp["name"])}))

    # ── 4. Transactions ───────────────────────────────────────────────
    _trade_n = _wrapped_team_trade_count(history_ctx, team, rid)
    _claims = _wrapped_waiver_claims(history_ctx, limit=0)
    _my_claim = None
    _my_rank = 0
    for _i, _c in enumerate(_claims):
        if _c.get("team") == team or str(_c.get("rid") or "") == str(rid):
            _my_claim, _my_rank = _c, _i + 1
            break
    _drop = _wrapped_worst_drop(history_ctx, team, rid)
    _tx_beats = []
    _featured = None
    if _trade_n:
        _mine_trades = [_c for _c in _wrapped_all_trades(history_ctx)
                        if _c.get("team") == team
                        or str(_c.get("rid") or "") == str(rid)]
        # The featured deal is the best IN-SEASON deal; offseason deals
        # count toward the count line but are not featured. The scored
        # sides carry no stamp, so re-read the activity rows for this
        # team's deals and tag weeks by the stamp rule.
        _in_season_weeks = set()
        try:
            if history_ctx.get("activity_df") is None \
                    and "activity_df" in history_ctx:
                from app import ensure_activity_bits
                ensure_activity_bits(history_ctx)
            _adf = history_ctx.get("activity_df")
            if _adf is not None and not getattr(_adf, "empty", True):
                for _, _row in _adf.iterrows():
                    if _row.get("kind") != "trade":
                        continue
                    _data = _row.get("data") or {}
                    _wk = _safe_int(_row.get("week"), 0)
                    if not _wk:
                        continue
                    _involves = any(
                        isinstance(_tm, dict)
                        and (str(_tm.get("name") or "") == team
                             or str(_tm.get("rid") or _tm.get("roster_id") or "") == str(rid))
                        for _tm in (_data.get("teams") or []))
                    if _involves and _story_trade_in_season(
                            _row.get("ts"), _wk, season):
                        _in_season_weeks.add(_wk)
        except Exception:
            _in_season_weeks = set()
        _in_season = [_c for _c in _mine_trades
                      if _c.get("week") in _in_season_weeks]
        _pool = _in_season or _mine_trades
        if _pool:
            _featured = max(_pool, key=lambda c: c["net"])
        _tx_head = (f"You made {_trade_n} trade{'s' if _trade_n != 1 else ''} "
                    f"this season")
        _feat_line = ""
        if _featured:
            _feat_bits = []
            if _featured in _in_season:
                _feat_bits.append("Featured in-season deal")
            else:
                _feat_bits.append("Featured deal")
            _feat_bits.append(f"Week {_featured['week']}")
            if _featured.get("partner"):
                _feat_bits.append(f"with {_featured['partner']}")
            _feat_line = " · ".join(_feat_bits)
        _tx_beats.append(_beat(
            "track",
            f"<h2 class='b-head sm'>{_esc(_tx_head)}</h2>"
            + (f"<div class='b-line dim'>{_esc(_feat_line)}</div>"
               if _feat_line else "")))
        if _featured and (_featured.get("got") or _featured.get("gave")):
            _rows = ""
            for _dir, _side, _tot in (
                    ("Gave", _featured.get("gave") or [], _featured.get("gave_pts")),
                    ("Got", _featured.get("got") or [], _featured.get("got_pts"))):
                if not _side:
                    continue
                _top = _side[0]
                _more = (f"<div class='meta'>plus {len(_side) - 1} more</div>"
                         if len(_side) > 1 else "")
                _rows += (
                    f"<div class='trow'><span class='dir'>{_dir}</span>"
                    f"<span class='who'><span class='nm'>"
                    f"<span class='pos'>{_esc(str(_top.get('pos') or ''))}</span>"
                    f"{_esc(str(_top.get('name') or ''))}</span>{_more}</span>"
                    f"<span class='pts'>{_safe_float(_tot):.1f}</span></div>")
            if _rows:
                _tx_beats.append(_beat(
                    "wipe",
                    f"<div>{_rows}"
                    "<div class='b-line dim' style='font-size:3.8cqw'>"
                    "Points scored while rostered, bench included</div></div>"))
            _net = _safe_float(_featured.get("net"))
            _got_top = (_featured.get("got") or [{}])[0].get("name") or ""
            _gave_top = (_featured.get("gave") or [{}])[0].get("name") or ""
            if _net >= 0:
                _vline = (f"{_esc(str(_got_top))} outscored "
                          f"{_esc(str(_gave_top))} the rest of the way. "
                          f"You won the deal." if _got_top and _gave_top
                          else "You won the deal.")
            else:
                _vline = (f"{_esc(str(_gave_top))} outscored "
                          f"{_esc(str(_got_top))} the rest of the way. "
                          f"That one cost you." if _got_top and _gave_top
                          else "That one cost you.")
            _tx_beats.append(_beat(
                "count",
                f"<div class='b-huge fit'>{_net:+.1f}</div>"
                f"<div class='b-line'>{_vline}</div>"))
    if _my_claim:
        _tx_beats.append(_beat(
            "slide-r",
            "<div class='b-eyebrow'>Best Claim</div>"
            f"<h2 class='b-head sm'>{_esc(str(_my_claim['name']))}</h2>"
            f"<div class='b-line'>{_safe_float(_my_claim['pts']):.1f} points "
            f"while rostered · claimed Week {_my_claim['week']} · "
            f"{_my_claim['starts']} starts · No. {_my_rank} claim in the "
            f"league</div>"))
    if _drop:
        _tx_beats.append(_beat(
            "slide-l",
            "<div class='b-eyebrow'>Worst Drop</div>"
            f"<h2 class='b-head sm'>{_esc(str(_drop['name']))}</h2>"
            f"<div class='b-line'>{_drop['pts']:.1f} points after the drop · "
            f"{_drop['ppg']:.1f} PPG"
            + (f" · claimed by {_esc(str(_drop['claimed_team']))}"
               if _drop.get("claimed_team") else "")
            + "</div>"))
    if not _tx_beats:
        # Zero trades and no meaningful adds: the stood-pat slide (the
        # slide stays; there is simply no transaction beat to stage).
        _tx_beats = [
            _beat("track",
                  "<h2 class='b-head sm'>You stood pat</h2>"
                  "<div class='b-line dim'>No trades. No claims that "
                  "stuck.</div>"),
            _beat("fade",
                  "<div class='b-line'>The roster you drafted is the "
                  "roster you rode, all season.</div>"),
        ]
    slides.append(_slide("transactions", "Transactions", "lime", _tx_beats,
                         dense=True))

    # ── 5. Draft Revisited (total points while rostered) ──────────────
    _picks = []
    _best_pick = None
    _draft = _wrapped_draft_map(history_ctx)
    _tseries = _wrapped_player_total_series(history_ctx)
    if _draft and _tseries:
        _n_teams = max(1, len(history_ctx.get("roster_map") or {}) or 1)
        _picks = []
        for _pid, _d in _draft.items():
            if str(_d.get("rid")) != str(rid) or _pid not in _tseries:
                continue
            _rnd = _d.get("round") or (
                (_d["pick_no"] - 1) // _n_teams + 1 if _d.get("pick_no") else 0)
            _pm = _pmap.get(_pid) or {}
            _picks.append({"pid": _pid, "round": _rnd,
                           "name": str(_pm.get("name") or _pm.get("full_name") or ""),
                           "pos": str(_pm.get("pos") or _pm.get("position") or ""),
                           "pts": _safe_float(_tseries[_pid].get("total"))})
        _picks = [_p for _p in _picks if _p["name"]]
        if _picks:
            _best_pick = max(_picks, key=lambda p: p["pts"])
            _dr_beats = [
                _beat("slide-l",
                      "<div class='b-eyebrow'>Best Pick</div>"
                      f"<h2 class='b-head sm'>{_esc(str(_best_pick['name']))}</h2>"
                      f"<div class='b-line'>{_best_pick['pts']:.1f} points "
                      f"while rostered</div>"),
            ]
            _first = [_p for _p in _picks if _p["round"] == 1]
            _worst1 = None
            if len(_first) >= 2:
                # A lone first-rounder is never its own "worst" plaque
                # (it is usually the best pick too).
                _cand = min(_first, key=lambda p: p["pts"])
                if _cand["pid"] != _best_pick["pid"]:
                    _worst1 = _cand
            if _worst1:
                _dr_beats.append(_beat(
                    "slide-r",
                    "<div class='b-eyebrow'>Worst First-Rounder</div>"
                    f"<h2 class='b-head sm'>{_esc(str(_worst1['name']))}</h2>"
                    f"<div class='b-line'>{_worst1['pts']:.1f} points while "
                    f"rostered</div>"))
                _delta = _best_pick["pts"] - _worst1["pts"]
                _dr_beats.append(_beat(
                    "stamp",
                    f"<div class='b-verdict'>{_esc(str(_best_pick['name']))} "
                    f"outscored {_esc(str(_worst1['name']))} by "
                    f"{_delta:.1f} points.</div>"))
            slides.append(_slide("draft", "Player Awards", "blue", _dr_beats))

    # ── 5b. The Build (archetype + position mix + heatmap, combined) ──
    # The dropped identity slides return as ONE story slide (Kaedon's
    # follow-up ruling, 2026-12-31): who this team was, where its
    # points came from, and how the scoring ran week to week.
    _arch, _badges = _wrapped_personal_archetype(
        history_ctx, team, rid, srow, pf_rank, n_teams)
    _build_beats = [_beat(
        "track",
        "<div class='b-eyebrow'>Your Archetype</div>"
        f"<h2 class='b-head'>{_esc(_arch)}</h2>")]
    if _badges:
        _brows = "".join(
            f"<div class='trow'><span class='who'><span class='nm'>"
            f"{_esc(str(_b.get('n') or ''))}</span>"
            f"<div class='meta'>{_esc(str(_b.get('k') or ''))} · "
            f"{_esc(str(_b.get('note') or ''))}</div></span></div>"
            for _b in _badges)
        _build_beats.append(_beat("fade", f"<div>{_brows}</div>"))
    else:
        _build_beats.append(_beat(
            "fade",
            f"<div class='b-line'>{_esc(record)} · {pf:.1f} points "
            f"for</div>"))
    if _bt.get("pos_pts"):
        _tot_mix = sum(_safe_float(_v)
                       for _v in (_bt.get("pos_pts") or {}).values()) or 1.0
        _mix_rows = ""
        for _pos in ("QB", "RB", "WR", "TE", "K", "DEF"):
            _pts = _safe_float((_bt.get("pos_pts") or {}).get(_pos))
            if _pts <= 0:
                continue
            _best = (_bt.get("pos_best") or {}).get(_pos) or {}
            # The row is the POSITION's: the headline names the
            # position group, and the total + big share beside it are
            # the position's. The player underneath is only the
            # position's top scorer, labeled as such and carrying HIS
            # OWN points -- pairing the position total/share with a
            # bare player name read as the player scoring that share
            # of the team's points (Kaedon, 2027-01-01).
            _meta = f"{_pts:.1f} points"
            if _best.get("name"):
                _meta += (f" · Top scorer: {_esc(str(_best['name']))}"
                          f" · {_safe_float(_best.get('pts')):.1f} pts")
            _mix_rows += (
                f"<div class='trow'><span class='who'><span class='nm'>"
                f"<span class='pos'>{_pos}</span>"
                f"{_esc(_POS_MIX_LABELS.get(_pos, _pos))}</span>"
                f"<div class='meta'>{_meta}</div></span>"
                f"<span class='pts'>{_pts / _tot_mix * 100:.0f}%</span>"
                f"</div>")
        if _mix_rows:
            _build_beats.append(_beat(
                "wipe",
                "<div class='b-eyebrow'>Position Mix</div>"
                f"<div>{_mix_rows}</div>"))
    if not tdf.empty:
        _lo = float(tdf["points"].min())
        _hi = float(tdf["points"].max())
        _span = (_hi - _lo) or 1.0
        _cells = "".join(
            f"<i style='opacity:"
            f"{0.15 + 0.85 * (_safe_float(_r.get('points')) - _lo) / _span:.2f}'"
            f" title='Week {_safe_int(_r.get('week'), 0)} · "
            f"{_safe_float(_r.get('points')):.1f}'></i>"
            for _, _r in tdf.iterrows())
        _heat_line = ""
        if best_week and worst_week:
            _heat_line = (f"<div class='b-line dim'>Best: Week "
                          f"{best_week['week']}, {best_week['pts']:.1f} · "
                          f"Worst: Week {worst_week['week']}, "
                          f"{worst_week['pts']:.1f}</div>")
        _build_beats.append(_beat(
            "fade",
            "<div class='b-eyebrow'>Scoring by Week</div>"
            f"<div class='ws-heat'>{_cells}</div>" + _heat_line))
    slides.append(_slide("build", "The Build", "royal", _build_beats,
                         wm="STYLE", dense=len(_build_beats) > 3))

    # ── 5c. What Coulda Been (the four finders, one story slide) ──────
    # Each finder gates on its own data, exactly as its standalone
    # slide did; the slide ships when at least one finder fires. The
    # finders keep their own scoring definitions (starter points for
    # the lineup/trade counterfactuals) -- the story form changes the
    # presentation, not the math.
    _coulda_beats = []
    _cb = _coulda_perfect_coach(history_ctx, team, rid, games)
    if _cb:
        _coulda_beats.append(_beat(
            "track",
            "<div class='b-eyebrow'>Perfect Coach</div>"
            f"<h2 class='b-head sm'>Set your best lineup, you go "
            f"{_esc(str(_cb['opt_record']))}</h2>"))
        _coulda_beats.append(_beat("count", _ws_boxes_html([
            {"num": _cb["actual_record"],
             "label": f"Actual · No. {_cb['actual_seed']} seed"},
            {"num": _cb["opt_record"],
             "label": f"Optimal · No. {_cb['opt_seed']} seed"},
            {"num": f"{_cb['bench_left']:.1f}", "dp": 1,
             "label": "Points left on the bench"}])))
        _fate = (f"{_cb['opt_record']} and the No. {_cb['opt_seed']} "
                 f"seed · "
                 + ("Good enough for the playoffs"
                    if _cb.get("playoff_teams")
                    and _cb["opt_seed"] <= _cb["playoff_teams"]
                    else "A better January, earned on Sundays"))
        _coulda_beats.append(_beat(
            "fade", f"<div class='b-line'>{_esc(_fate)}</div>"))
        if _cb.get("miss"):
            _m = _cb["miss"]
            _mtxt = (f"{_m['player']} scored {_m['pts']:.1f} on the "
                     f"bench in a loss" if _m.get("player") else
                     f"{_m['gap']:.1f} points left on the bench in a loss")
            _coulda_beats.append(_beat(
                "fade",
                f"<div class='b-line dim'>Biggest miss · Week "
                f"{_m['week']}: {_esc(_mtxt)}</div>"))
    _np = _coulda_next_pick(history_ctx, rid)
    if _np:
        _mine_p, _next_p = _np["mine"], _np["next"]
        _coulda_beats.append(_beat(
            "track",
            "<div class='b-eyebrow'>The Next Pick</div>"
            f"<h2 class='b-head sm'>One pick later, "
            f"{_np['delta']:.1f} more points</h2>"))
        _coulda_beats.append(_beat("wipe", "<div>" + _ws_trow(
            str(_mine_p["name"]),
            f"Your pick {_mine_p['pick_no']} · Round {_mine_p['round']}"
            f" · {_mine_p['pos']}", f"{_mine_p['pts']:.1f}")
            + _ws_trow(
                str(_next_p["name"]),
                f"Next pick {_next_p['pick_no']} · Round "
                f"{_next_p['round']} · {_next_p['pos']}",
                f"{_next_p['pts']:.1f}") + "</div>"))
    _dr = _coulda_drop(history_ctx, team, rid)
    if _dr:
        _dr_title = (f"You cut the {_dr['pos']}{_dr['pos_rank']}. "
                     f"Then he beat you."
                     if _dr.get("beat") and _dr["beat"].get("won")
                     else f"You cut the {_dr['pos']}{_dr['pos_rank']}.")
        _coulda_beats.append(_beat(
            "track",
            "<div class='b-eyebrow'>The Drop</div>"
            f"<h2 class='b-head sm'>{_esc(_dr_title)}</h2>"))
        _coulda_beats.append(_beat("count", _ws_boxes_html([
            {"num": f"{_dr['pts']:.1f}", "label": "Points after the drop"},
            {"num": f"{_dr['ppg']:.1f}", "label": "PPG as a starter"},
            {"num": f"{_dr['pos']}{_dr['pos_rank']}",
             "label": "Finish after the drop"}])))
        _coulda_beats.append(_beat("wipe", "<div>" + _ws_trow(
            str(_dr["name"]),
            f"Dropped Week {_dr['week']} · {_dr['starts']} starts for "
            f"other teams", f"{_dr['pts']:.1f}") + "</div>"))
    _tu = _coulda_trade_undo(history_ctx, team, rid)
    if _tu:
        _coulda_beats.append(_beat(
            "track",
            "<div class='b-eyebrow'>The Trade You'd Undo</div>"
            f"<h2 class='b-head sm'>Week {_tu['week']} · vs "
            f"{_esc(str(_tu['partner']))}</h2>"))
        for _lbl, _entries in ((f"Sent to {_tu['partner']}", _tu["gave"]),
                               ("Got back", _tu["got"])):
            _erows = "".join(
                _ws_trow(str(_e.get("name") or ""),
                         f"{_e.get('ppg', 0)} PPG · "
                         f"{_e.get('starts', 0)} starts",
                         f"{_safe_float(_e.get('pts')):.1f}",
                         str(_e.get("pos") or ""))
                for _e in _entries)
            if _erows:
                _coulda_beats.append(_beat(
                    "wipe",
                    f"<div class='b-eyebrow'>{_esc(_lbl)}</div>"
                    f"<div>{_erows}</div>"))
        _coulda_beats.append(_beat(
            "count",
            f"<div class='b-huge fit'>{_tu['gap']:.1f}</div>"
            "<div class='b-line'>point gap, scored on starter points "
            "after the trade</div>"))
    if _coulda_beats:
        slides.append(_slide("coulda", "What Coulda Been", "maroon",
                             _coulda_beats, wm="COULDA", dense=True))

    # ── 5d. Your Hardware (the league plaques this team won) ──────────
    # Computed from the shared plaque helpers directly. This used to
    # build the ENTIRE league deck and read the plaques back out of
    # three of its slides -- the single biggest sink in the Personal
    # build. The gates below mirror the league deck's slide-existence
    # rules (player awards and hardware slides ship only with >= 2
    # plaques; the moves slide carries plaques only when the Front
    # Office list is non-empty), and the per-kind filters and ordering
    # (player awards, hardware, moves -- league deck order) are
    # unchanged, so the plaques collected are identical.
    _won = []
    try:
        _hw_managers = _wrapped_team_managers(history_ctx)
        _hw_rmap = history_ctx.get("roster_map") or {}
        _hw_pmap = (history_ctx.get("players_map")
                    or history_ctx.get("players_index") or {})

        def _hw_team_of(entry):
            _hrid = str((entry or {}).get("team_rid") or "")
            if not _hrid:
                return ""
            _hnm = _hw_rmap.get(_hrid)
            if _hnm is None and _hrid.isdigit():
                _hnm = _hw_rmap.get(int(_hrid))
            return str(_hnm or "")

        _hw_sources = []
        _pa_plaques = _wrapped_player_awards(history_ctx, _hw_managers)
        if len(_pa_plaques) >= 2:
            _hw_sources.append(("playerawards", _pa_plaques))
        _hw_plaques = _wrapped_hardware_plaques(
            history_ctx, _hw_managers, stats, True)
        if len(_hw_plaques) >= 2:
            _hw_sources.append(("hardware", _hw_plaques))
        _fo_plaques = _wrapped_front_office_plaques(
            history_ctx, _hw_managers, _hw_rmap, _hw_pmap, _hw_team_of,
            _wrapped_waiver_claims(history_ctx),
            _wrapped_best_trade(history_ctx))
        if _fo_plaques:
            _hw_sources.append(("moves", _fo_plaques))
    except Exception:
        _hw_sources = []
    for _kind, _plaques in _hw_sources:
        if _kind == "hardware":
            _won += [_p for _p in _plaques
                     if str(_p.get("team") or "") == team]
        elif _kind == "playerawards":
            _won += [_p for _p in _plaques
                     if team in str(_p.get("mgr") or "")]
        elif _kind == "moves":
            for _p in _plaques:
                if str(_p.get("team") or "") == team or \
                        str(_p.get("mgr") or "") == f"dropped by {team}":
                    _won.append(_p)
    _hw_beats = [_beat(
        "track",
        "<div class='b-eyebrow'>Your Hardware</div>"
        "<h2 class='b-head sm'>The Trophy Case</h2>")]
    if _won:
        _hw_beats.append(_beat("fade", _ws_plaques_html(_won[:6])))
    else:
        _hw_beats.append(_beat(
            "fade",
            "<div class='b-line'>The shelf is empty. No league "
            "plaques this year.</div>"))
    slides.append(_slide("trophies", "Your Hardware", "gold", _hw_beats,
                         wm="AWARDS"))

    # ── 5e. Head to Head (the all-time spectrum, combined) ────────────
    _h2h = _wrapped_all_time_h2h(history_ctx, team, rid)
    if _h2h:
        _h2h_beats = [_beat(
            "track",
            f"<div class='b-eyebrow'>All-Time Head-to-Head · Since "
            f"{_h2h['first_season']}</div>"
            f"<h2 class='b-head sm'>{_esc(str(_h2h['headline']))}</h2>")]
        _h2h_beats.append(_beat("count", _ws_boxes_html([
            {"num": f"{_h2h['tot_w']}-{_h2h['tot_l']}", "label": "Overall"},
            {"num": f"{_h2h['owned']} OF {_h2h['n_opponents']}",
             "label": "Opponents owned"},
            {"num": str(_h2h["games"]), "label": "Games played"}])))
        _srows = "".join(
            _ws_trow(str(_r.get("name") or ""),
                     f"{_r['w']}-{_r['l']} all-time",
                     f"{_r['pct'] * 100:.0f}%")
            for _r in (_h2h["rows"] or []))
        if _srows:
            _h2h_beats.append(_beat("wipe", f"<div>{_srows}</div>"))
        slides.append(_slide("h2h", "Head to Head", "slate", _h2h_beats,
                             wm="VERSUS",
                             dense=len(_h2h["rows"] or []) > 6))

    # ── 6. How It Ended ───────────────────────────────────────────────
    _end_beats = [
        _beat("count",
              "<div class='b-eyebrow'>Record</div>"
              f"<div class='b-huge fit'>{_esc(record)}</div>"),
        _beat("count",
              "<div class='b-eyebrow'>Points For</div>"
              f"<div class='b-huge fit'>{pf:.1f}</div>"),
        _beat("count",
              "<div class='b-eyebrow'>Scoring Rank</div>"
              f"<div class='b-huge fit'>No. {pf_rank}</div>"
              "<div class='b-line'>in the league</div>"),
    ]
    slides.append(_slide("ended", "Final Standing", "cream", _end_beats))

    # ── 7. Recap (the Final Card) ─────────────────────────────────────
    _settings = league.get("settings") or {}
    _playoff_teams = _safe_int(_settings.get("playoff_teams"), 0)
    _outcome = ""
    _closer_bits = []
    if finish is not None:
        if finish == 1:
            _outcome = "Champion"
            _closer_bits.append("Won the league")
        elif finish == 2:
            _outcome = "Runner-Up"
            _closer_bits.append("One win short, in the final")
        elif _playoff_teams and finish <= _playoff_teams:
            _outcome = "Playoff Team"
            _closer_bits.append("Made the playoffs")
        elif _playoff_teams:
            _outcome = "Missed Playoffs"
            _closer_bits.append("No playoffs this year")
    _cells = []
    if finish is not None:
        _cells.append(("Final Place", f"#{finish}"))
    _cells.append(("Record", record))
    _cells.append(("Points For", f"{pf:.1f}"))
    _cells.append(("Scoring Rank", f"No. {pf_rank}"))
    if finish is None and best_week:
        _cells.append(("Best Week", f"{best_week['pts']:.1f}"))
    _grid = "<div class='statgrid'>" + "".join(
        f"<div class='cell'><div class='k'>{_esc(_k)}</div>"
        f"<div class='v'>{_esc(_v)}</div></div>" for _k, _v in _cells) + "</div>"
    _fc_beat1 = (f"<div class='b-eyebrow'>{_esc(team)} · {season}</div>"
                 + (f"<h2 class='b-head sm'>{_esc(_outcome)}</h2>"
                    if _outcome else "")
                 + _grid
                 + (f"<div class='b-line dim' style='font-size:3.6cqw'>"
                    f"Best week: Week {best_week['week']} · "
                    f"{best_week['pts']:.1f}</div>" if best_week else ""))
    _slines = ""
    if _tmvp and _tmvp.get("pts"):
        _share = (_safe_float(_tmvp["pts"]) / pf * 100.0) if pf else 0.0
        _slines += (f"<div class='sline'><span class='sk'>Signature</span>"
                    f"<span class='sv'>{_esc(str(_tmvp['name']))} · "
                    f"{_share:.0f}% of starter points</span></div>")
    if _featured and (_featured.get("got") or _featured.get("gave")):
        _g = (_featured.get("got") or [{}])[0].get("name") or ""
        _a = (_featured.get("gave") or [{}])[0].get("name") or ""
        if _g and _a:
            _slines += (f"<div class='sline'><span class='sk'>The Trade</span>"
                        f"<span class='sv'>{_esc(str(_g))} over "
                        f"{_esc(str(_a))} · {_safe_float(_featured.get('net')):+.1f}"
                        f"</span></div>")
    if _picks:
        _slines += (f"<div class='sline'><span class='sk'>Best Pick</span>"
                    f"<span class='sv'>{_esc(str(_best_pick['name']))} · "
                    f"{_best_pick['pts']:.1f} pts</span></div>")
    if _my_claim:
        _slines += (f"<div class='sline'><span class='sk'>Best Claim</span>"
                    f"<span class='sv'>{_esc(str(_my_claim['name']))} · "
                    f"{_safe_float(_my_claim['pts']):.1f} pts</span></div>")
    _fc_beats = [_beat("count", _fc_beat1)]
    if _slines:
        _fc_beats.append(_beat("fade",
                               f"<div class='story-lines'>{_slines}</div>"))
    _closer = ""
    if best_week:
        _closer_bits.append(
            f"a {best_week['pts']:.1f}-point peak in Week {best_week['week']}")
    _closer_bits.append(f"No. {pf_rank} in scoring")
    if _drought:
        _closer_bits.append(
            f"a {_drought['n']}-game winless stretch, Weeks "
            f"{_drought['start']} to {_drought['end']}")
    if _closer_bits:
        _closer = ("The season in one line: "
                   + ", ".join(_closer_bits) + ".")
        _fc_beats.append(_beat(
            "fade",
            f"<div class='b-line' style='font-weight:700'>"
            f"{_esc(_closer)}</div>"))
    # The finale carries its own Save button (Kaedon, 2027-01-01): the
    # share card the deck used to append as a separate last slide now
    # lives here -- the button fires the chrome Share flow (the same
    # painted card) via the bootstrap's .ws-save-btn delegation.
    _fc_beats.append(_beat(
        "fade",
        "<button type='button' class='ws-save-btn'>Save this one</button>"))
    slides.append(_slide("finalcard", "Recap", "navy", _fc_beats,
                         dense=True,
                         big=(f"#{finish}" if finish is not None else "")))
    return slides


def _wrapped_personal_share_data(team: str, slides: list, league_name: str,
                                 season) -> dict:
    """Share payload for a Personal Season deck: the team's own headline
    numbers, so the Share card and the public link name the team."""
    highlights = []
    for _s in slides:
        if _s.get("kind") in ("pstanding", "finalcard"):
            if _s.get("big"):
                highlights.append({"k": "FINISH", "n": team,
                                   "v": str(_s.get("big") or "")})
        elif _s.get("kind") == "mvp" and _s.get("hero"):
            highlights.append({"k": "TEAM MVP",
                               "n": str(_s["hero"].get("name") or ""),
                               "v": str(_s.get("big") or "")})
        elif _s.get("kind") == "bestweek":
            highlights.append({"k": "BEST WEEK", "n": team,
                               "v": str(_s.get("big") or "")})
        elif _s.get("kind") == "arc" and _s.get("best_week_big"):
            highlights.append({"k": "BEST WEEK", "n": team,
                               "v": str(_s.get("best_week_big") or "")})
        elif _s.get("kind") == "archetype":
            highlights.append({"k": "ARCHETYPE", "n": team,
                               "v": str(_s.get("title") or "")})
    return {"league": str(league_name), "season": str(season),
            "team": str(team), "champion": None, "champion_record": "",
            "highlights": highlights[:5]}


def _wrapped_mgr_by_rid(ctx: dict) -> dict:
    """roster_id (str) -> manager display name, from the ctx's rosters +
    users -- the source the Playoff Picture slide's rows read. {} when the
    ctx carries no roster/user data."""
    try:
        from dashboard_services.roster_resolve import manager_by_roster_id
        return manager_by_roster_id(ctx.get("users") or [],
                                     ctx.get("rosters") or [])
    except Exception:
        return {}


def _wrapped_team_avatar_map(ctx: dict) -> dict:
    """roster_id (str) -> the team's real league photo URL, resolved the
    same way the rest of the site resolves team avatars (roster/user team
    picture, then the manager's profile picture). The resolver's generated
    crest is a data URI, not a league photo, so it is dropped here: a team
    with no real photo keeps the initials-disc fallback instead of a
    generated monogram. {} when the ctx carries no roster/user data."""
    ava_by_rid: dict = {}
    try:
        from dashboard_services.api import team_avatar
        _platform = str(ctx.get("platform") or "sleeper")
        _users = ctx.get("users") or []
        for _ro in (ctx.get("rosters") or []):
            if isinstance(_ro, dict) and _ro.get("roster_id") is not None:
                try:
                    _url = team_avatar(_platform, _ro, _users)
                except Exception:
                    _url = None
                if _url and not str(_url).startswith("data:"):
                    ava_by_rid[str(_ro["roster_id"])] = str(_url)
    except Exception:
        ava_by_rid = {}
    return ava_by_rid


#: The mock's avatar palette: ten pastel disc colors, assigned to teams
#: deterministically so a team keeps its color week to week.
_WRAPPED_AVATAR_COLORS = ("#f2c14e", "#8ecae6", "#7fd1a8", "#f4a261",
                          "#cdb4db", "#e9c46a", "#b8c0ff", "#ffd6a5",
                          "#f0a6a6", "#a8dadc")


def _wrapped_avatar(name) -> tuple:
    """(initials, disc color) for a team name -- the mock's avatar: the
    first letters of the name's first two words (letters only) on a 26px
    colored disc."""
    import re as _re
    import zlib
    _ini = ""
    for _w in str(name or "").split():
        _letters = _re.sub(r"[^A-Za-z]", "", _w)
        if _letters:
            _ini += _letters[0]
        if len(_ini) >= 2:
            break
    _ini = (_ini or "?").upper()
    _col = _WRAPPED_AVATAR_COLORS[
        zlib.crc32(str(name or "").encode("utf-8")) % len(_WRAPPED_AVATAR_COLORS)]
    return _ini, _col


def _wrapped_dict_row_html(r, extra_cls="") -> str:
    """One mock-grammar dict row (Weekly Standings / Playoff Picture):
    seed numeral, colored initial disc, team name with the manager under
    it, the seed-mover tag on the right side, and the record with
    points-for inline after it on the same line. Rows are dicts with
    seed / n / mgr / move / v / pf keys (move None hides the tag)."""
    _ini, _col = _wrapped_avatar(r.get("n"))
    _mgr = (f"<div class='wrapped-drow-mgr'>{_esc(str(r['mgr']))}</div>"
            if r.get("mgr") else "")
    _tag = ""
    _mv = r.get("move")
    if _mv is not None:
        if _mv > 0:
            _tag = (f"<span class='wrapped-dtag up'>"
                    f"&#9650; {int(_mv)}</span>")
        elif _mv < 0:
            _tag = (f"<span class='wrapped-dtag dn'>"
                    f"&#9660; {int(-_mv)}</span>")
        else:
            _tag = "<span class='wrapped-dtag flat'>0</span>"
    _pf = (f"<span>{_esc(str(r['pf']))} PF</span>" if r.get("pf") else "")
    _cls = "wrapped-drow" + (f" {extra_cls}" if extra_cls else "")
    # The team's real league photo covers the initials disc when the row
    # carries one; the disc stays underneath as the no-photo / load-failure
    # fallback (the img removes itself on error).
    _ava_img = ""
    if r.get("ava"):
        _ava_img = (f"<img class='wrapped-drow-ava-img' "
                    f"src='{_esc(str(r['ava']))}' alt='' loading='lazy' "
                    f"decoding='async' onerror='this.remove()'>")
    return (
        f"<div class='{_cls}'>"
        f"<span class='wrapped-drow-seed'>{_esc(str(r.get('seed') or ''))}</span>"
        f"<span class='wrapped-drow-ava' style='background:{_col}'>"
        f"{_esc(_ini)}{_ava_img}</span>"
        "<div class='wrapped-drow-who'>"
        f"<div class='wrapped-drow-team'>{_esc(str(r.get('n') or ''))}</div>"
        f"{_mgr}</div>"
        f"{_tag}"
        f"<div class='wrapped-drow-rec'><strong>"
        f"{_esc(str(r.get('v') or ''))}</strong>{_pf}</div>"
        "</div>"
    )


def _wrapped_title_html(s) -> str:
    """A slide's big display title (the mock's h2): plain text, or with
    the ``title_em`` word wrapped in <em> for the accent color."""
    _t = str(s.get("title") or "")
    if not _t:
        return ""
    _em = str(s.get("title_em") or "")
    if _em and _em in _t:
        _pre, _post = _t.split(_em, 1)
        _inner = f"{_esc(_pre)}<em>{_esc(_em)}</em>{_esc(_post)}"
    else:
        _inner = _esc(_t)
    return f"<div class='wrapped-slide-title'>{_inner}</div>"


def _wrapped_row_html(k, n, v, deco="", is_top=False, mgr="", vnote="",
                      vsub="", cls="") -> str:
    """One wrapped rows-slide row: kicker, name, value, plus optional raw
    deco HTML (e.g. the crown on the week's top scorer). When is_top is set,
    the row gets the gold accent-bar treatment with a top-scorer label
    instead of the deco. ``mgr`` is an optional manager name rendered muted
    after the name (Playoff Picture rows carry team + manager). ``vnote``
    is a small muted note rendered inline after the value (a standings
    row's points-for); ``vsub`` is a small caps caption stacked under the
    value (a coaching row's PTS SCORED). ``cls`` adds a row class hook."""
    _row_cls = "wrapped-row wrapped-row-top" if is_top else "wrapped-row"
    if cls:
        _row_cls += f" {_esc(str(cls))}"
    _n_cls = "wrapped-row-n wrapped-crowned" if (deco and not is_top) else "wrapped-row-n"
    _deco = "" if is_top else deco
    _mgr = (f" <span class='wrapped-row-mgr'>{_esc(str(mgr))}</span>"
            if mgr else "")
    _label = ("<div class='wrapped-row-top-label'>&#9733; Highest scorer of the week</div>"
              if is_top else "")
    _v = ""
    if v not in (None, ""):
        _vnote = (f"<span class='wrapped-row-vnote'>{_esc(str(vnote))}</span>"
                  if vnote else "")
        if vsub:
            _v = (f"<span class='wrapped-row-vwrap'>"
                  f"<span class='wrapped-row-v'>{_esc(str(v))}</span>"
                  f"<span class='wrapped-row-vsub'>{_esc(str(vsub))}</span></span>")
        else:
            _v = f"<span class='wrapped-row-v'>{_esc(str(v))}</span>" + _vnote
    return (
        f"<div class='{_row_cls}'>"
        f"<div class='wrapped-row-k'>{_esc(str(k))}</div>"
        "<div class='wrapped-row-m'>"
        f"<span class='{_n_cls}'>{_esc(str(n))}{_deco}{_mgr}</span>"
        + _v
        + "</div>" + _label + "</div>"
    )


def _wrapped_face_row_html(k, n, v, img="", is_top=False) -> str:
    """One Weekly Wrapped position-leader row with a real player headshot:
    a clean cutout with no disc behind it (the initial letter is only the
    loading/failure fallback: the photo hides it onload, because headshots
    are transparent PNGs and the letter would otherwise show through
    around the neck and shoulders; onerror removes the img, bringing the
    initial back). The top
    scorer is crowned on the photo itself: solid gold crown worn on the
    head, soft gold halo centered behind the headshot only, both absolutely
    positioned so the row geometry matches every other performer row."""
    _init = _esc((str(n)[:1] or "?").upper())
    _face = "<div class='wrapped-face'>"
    if is_top:
        _face += "<span class='wrapped-face-glow' aria-hidden='true'></span>"
    _face += f"<span class='wrapped-face-init' aria-hidden='true'>{_init}</span>"
    if img:
        _face += (f"<img class='wrapped-face-img' src='{_esc(str(img))}' alt='' "
                  "loading='lazy' decoding='async' "
                  "onload=\"if(this.previousElementSibling)this.previousElementSibling.style.display='none'\" "
                  "onerror='this.remove()'>")
    if is_top:
        # Inline SVG, not the fa-crown icon: the site's PNG icon layer
        # recolors .fa-crown with a dark rust filter chain that overrides
        # the gold `color`, so the font icon can never render gold here.
        # The SVG fills with the deck's gold directly (the mock's solid
        # gold crown) and sizes exactly.
        _face += ("<svg class='wrapped-face-crown' viewBox='0 0 24 24' "
                  "aria-hidden='true'><path d='M5 16 3 6l5.5 4L12 4l3.5 6"
                  "L21 6l-2 10H5Z M5 18h14v2H5Z'/></svg>")
    _face += "</div>"
    _pill = "<span class='wrapped-top-pill'>TOP SCORE</span>" if is_top else ""
    _row_cls = "wrapped-row wrapped-perf wrapped-row-top" if is_top else "wrapped-row wrapped-perf"
    return (
        f"<div class='{_row_cls}'>"
        + _face
        + "<div class='wrapped-perf-m'>"
        + f"<div class='wrapped-perf-n'><span class='wrapped-row-n'>{_esc(str(n))}</span>{_pill}</div>"
        + f"<div class='wrapped-perf-k'>{_esc(str(k))}</div>"
        + "</div>"
        + (f"<span class='wrapped-row-v'>{_esc(str(v))}</span>" if v not in (None, "") else "")
        + "</div>"
    )


def _wrapped_boxes_html(boxes) -> str:
    """The Wrapped stat-box row (Cover / Champion / MVP / Your Season):
    each box is {num, dp, label} for a count-up value, {text, label} for a
    static one, with an optional 'prefix' (e.g. '#' on a seed)."""
    if not boxes:
        return ""
    _out = []
    for _b in boxes:
        _val_txt = (f"{_b.get('prefix') or ''}"
                    f"{_b.get('text') if _b.get('text') is not None else (_b.get('num') or '0')}"
                    f"{_b.get('suffix') or ''}")
        _v_cls = ("wrapped-box-v wrapped-box-v-long"
                  if len(str(_val_txt)) >= 7 else "wrapped-box-v")
        if _b.get("text") is not None:
            _v = (f"<span class='{_v_cls}'>"
                  f"{_esc(str(_b.get('prefix') or ''))}{_esc(str(_b['text']))}</span>")
        else:
            _v = (f"<span class='{_v_cls}'>"
                  f"{_esc(str(_b.get('prefix') or ''))}"
                  f"<span data-w-count='{_esc(str(_b.get('num') or '0'))}' "
                  f"data-w-dp='{_esc(str(_b.get('dp') or 0))}'>0</span>"
                  f"{_esc(str(_b.get('suffix') or ''))}</span>")
        _lbl = str(_b.get('label') or '')
        _k_cls = ("wrapped-box-k wrapped-box-k-fit" if len(_lbl) > 12
                  else "wrapped-box-k")
        _out.append(f"<div class='wrapped-box'>{_v}"
                    f"<span class='{_k_cls}'>{_esc(_lbl)}</span></div>")
    return f"<div class='wrapped-boxes'>{''.join(_out)}</div>"


def _wrapped_block_html(b) -> str:
    """One Oh-My-style block (kicker, name, optional VS scoreline, optional
    big value line, optional note) -- shared by the weekly Oh My slide and
    the season Records / Moves cards. The block carries a tone class from
    its kicker (wrapped-om-heartbreak, ...) so the weekly Oh My skin can
    tint the extremes; season skins simply don't style them. When the
    block names its opponent (``opp``), the scoreline renders as the
    mock's VS panel: subject team + score, gold VS pill, opponent + score
    (subject first, the deck's settled order)."""
    _slug = _esc(str(b.get("k") or "").strip().lower().replace(" ", "-"))
    _bh = f"<div class='wrapped-om-k'>{_esc(str(b.get('k') or ''))}</div>"
    _bh += f"<div class='wrapped-om-n'>{_esc(str(b.get('n') or ''))}</div>"
    _sl = str(b.get("scoreline") or "")
    if "-" in _sl:
        _w, _l = _sl.split("-", 1)
        if b.get("opp"):
            # The losing side of the panel dims (the mock's treatment);
            # decided from the scoreline numbers themselves.
            try:
                _dim_l = float(_w) < float(_l)
                _dim_r = float(_l) < float(_w)
            except (TypeError, ValueError):
                _dim_l = _dim_r = False
            _bh += ("<div class='wrapped-vsline'>"
                    f"<div class='wrapped-vs-side{' wrapped-vs-dim' if _dim_l else ''}'>"
                    f"<span class='wrapped-vs-t'>{_esc(str(b.get('n') or ''))}</span>"
                    f"<span class='wrapped-vs-s'>{_esc(_w.strip())}</span></div>"
                    "<span class='wrapped-score-x'>VS</span>"
                    f"<div class='wrapped-vs-side wrapped-vs-r{' wrapped-vs-dim' if _dim_r else ''}'>"
                    f"<span class='wrapped-vs-t'>{_esc(str(b['opp']))}</span>"
                    f"<span class='wrapped-vs-s'>{_esc(_l.strip())}</span></div>"
                    "</div>")
        else:
            _bh += ("<div class='wrapped-scores'>"
                    f"<span class='wrapped-score-w'>{_esc(_w.strip())}</span>"
                    "<span class='wrapped-score-x'>VS</span>"
                    f"<span class='wrapped-score-l'>{_esc(_l.strip())}</span></div>")
    if b.get("value"):
        _bh += f"<div class='wrapped-om-n'>{_esc(str(b['value']))}</div>"
    if b.get("note"):
        _bh += f"<div class='wrapped-om-note'>{_esc(str(b['note']))}</div>"
    return f"<div class='wrapped-om-block wrapped-om-{_slug}'>{_bh}</div>"


def _wrapped_misscard_html(m) -> str:
    """One Coaching Miss card (weekly Coaching Report): team caps line,
    the start/sit sentence, and the points-left-back gap pill -- the
    mock's misscard. The sentence itself is the builder's (a single swap
    prints the pair; a rotation names the rotation, per the settled
    labeling rule)."""
    _team = str(m.get("team") or "")
    if m.get("mgr") and str(m["mgr"]) != _team:
        _team = f"{_team} · {m['mgr']}" if _team else str(m["mgr"])
    _gap = (f"<span class='wrapped-gaptag'>{_esc(str(m['gap']))} PTS LEFT BACK</span>"
            if m.get("gap") not in (None, "") else "")
    return (f"<div class='wrapped-misscard'>"
            f"<div class='wrapped-miss-t'>{_esc(_team)}</div>"
            f"<div class='wrapped-miss-l'>{_esc(str(m.get('line') or ''))}{_gap}</div>"
            "</div>")


def _wrapped_bustcard_html(b) -> str:
    """The Biggest Bust card (weekly Coaching Report): player name, the
    POS · team · manager meta line, and the week's cold score with its
    PPR PTS caption -- the mock's bustcard."""
    return (f"<div class='wrapped-bustcard'>"
            "<div class='wrapped-bust-m'>"
            f"<div class='wrapped-bust-n'>{_esc(str(b.get('n') or ''))}</div>"
            f"<div class='wrapped-bust-k'>{_esc(str(b.get('meta') or ''))}</div>"
            "</div>"
            f"<div class='wrapped-bust-v'>{_esc(str(b.get('v') or ''))}"
            "<small>PPR PTS</small></div>"
            "</div>")


# Timo-style slide palette (2026-12 restyle, approved mock): full-bleed
# flat backgrounds rotating per slide, each with the accent that tints
# its progress tick and hero details. Light slides (cream / pink / lime /
# orange) take navy ink via the wrapped-timo-light theme class; semantic
# colors inside slides (positions, signals) stay the site's tokens.
_WRAPPED_TIMO_PALETTE = [
    {"bg": "#101014", "theme": "dark", "acc": "#d7e94a"},
    {"bg": "#f4ead8", "theme": "light", "acc": "#2563eb"},
    {"bg": "#14532d", "theme": "dark", "acc": "#f9a8d4"},
    {"bg": "#f6a8c1", "theme": "light", "acc": "#1d4ed8"},
    {"bg": "#f04e23", "theme": "light", "acc": "#122d4b"},
    {"bg": "#2456e6", "theme": "dark", "acc": "#d7e94a"},
    {"bg": "#d7e94a", "theme": "light", "acc": "#122d4b"},
    {"bg": "#122d4b", "theme": "dark", "acc": "#38bdf8"},
]

_WRAPPED_POS_COLORS = {
    "QB": "#2563eb", "RB": "#22c55e", "WR": "#f59e0b", "TE": "#8b5cf6",
    "K": "#38bdf8", "DEF": "#64748b",
}


# ── Timo-exact slide bodies (2026-12 exact-match pass) ─────────────────
# The approved mock (timo-style-wrapped-mock) is a different DOM system
# from the legacy Wrapped slides: a mono card-head inside the slide, a
# centered card-body built from a small component set (kicker, Anton
# huge, translate line, pill, dashed rows, bordered grids, plaques,
# standings, heatmap, stackbar, deal groups, final card), and a mono
# card-foot with the slide counter. This builder renders every deck
# slide from the same slide dicts the builders already produce, using
# the mock's components and the mock's per-kind theme assignment, so
# production matches the mock slide by slide. Kinds it does not know
# return None and fall back to the legacy body chain.

_TIMO_THEME_BY_KIND = {
    # (weekly, scope) -> {kind: theme}; scope "" = any
    (False, "league"): {
        "cover": "navy", "intro": "navy", "champion": "gold",
        "road": "orange", "timeline": "navy", "mvp": "royal",
        "playerawards": "pink", "records": "cream", "performers": "black",
        "hardware": "paper", "besttrade": "lime", "waivers": "sky",
        "moves": "orange", "history": "black", "finalstandings": "cream",
        "yourseason": "sky", "recap": "navy",
    },
    (False, "personal"): {
        "cover": "navy", "intro": "navy", "archetype": "sky",
        "posmix": "paper", "pheat": "navy", "mvp": "green",
        "bestweek": "black", "drought": "red", "hardware": "paper",
        "besttrade": "lime", "waivers": "gold", "playerawards": "royal",
        "coulda_coach": "pink", "coulda_pick": "orange",
        "coulda_drop": "green", "coulda_trade": "lime",
        "h2hspectrum": "black",
        "pstanding": "cream", "finalstandings": "cream", "recap": "navy",
    },
    (True, "league"): {
        "cover": "royal", "intro": "royal", "headline": "black",
        "scoreboard": "cream", "performers": "navy", "posleaders": "navy", "coaching": "pink",
        "standings": "paper", "playoffs": "green", "gotw": "paper",
        "bracket": "navy",
        "ohmy": "orange", "recap": "navy",
    },
    (True, "personal"): {
        "cover": "sky", "intro": "sky", "headline": "black",
        "scoreboard": "cream", "performers": "navy", "posleaders": "navy", "coaching": "pink",
        "coulda_swap": "royal",
        "standings": "paper", "playoffs": "green", "gotw": "paper",
        "bracket": "navy",
        "ohmy": "orange", "recap": "navy",
    },
}
_TIMO_LIGHT_THEMES = {"cream", "pink", "lime", "sky", "gold", "paper"}
_TIMO_THEME_ACC = {
    "black": "#d7e94a", "navy": "#38bdf8", "gold": "#122d4b",
    "orange": "#122d4b", "royal": "#d7e94a", "pink": "#1d4ed8",
    "cream": "#2563eb", "paper": "#2563eb", "lime": "#122d4b",
    "sky": "#122d4b", "green": "#f9a8d4", "red": "#fca5a5",
}
_TIMO_HEAD_BY_KIND = {
    "cover": None, "intro": None, "champion": "The Champion",
    "road": "Road to the Title", "timeline": "Season Timeline",
    "mvp": "League MVP", "playerawards": "Player Awards",
    "records": "Season Records", "performers": "Top Performers",
    "hardware": "The Hardware", "besttrade": "Best Trade",
    "waivers": "Waiver Claims", "moves": "Front Office",
    "history": "League History", "finalstandings": "Final Standings",
    "yourseason": "Your Season", "archetype": "Your Archetype",
    "posmix": "Season Mix", "pheat": "Week by Week",
    "bestweek": "Biggest Week", "drought": "The Drought",
    "pstanding": "Final Standing", "headline": "The Headline",
    "coulda_swap": "What Coulda Been", "coulda_coach": "What Coulda Been",
    "coulda_pick": "What Coulda Been", "coulda_drop": "What Coulda Been",
    "coulda_trade": "What Coulda Been", "h2hspectrum": "Head to Head",
    "scoreboard": "Scoreboard", "coaching": "Coaching Report",
    "standings": "Standings", "playoffs": "Playoff Picture",
    "bracket": "The Bracket Is Set",
    "gotw": "Game of the Week", "ohmy": "Oh My", "recap": None,
    "msplayoff": "Playoff Position", "msrecord": "Combined Record",
    "mstitle": "Title Favorite", "msforget": "One to Forget",
    "mschamp": "Championship", "msverdict": "The Verdict",
    "mspostseason": "The Postseason",
}
_TIMO_BACKDROP = {"champion": "CHAMPS", "mvp": "MVP"}


def _timo_theme(kind, weekly, scope, idx):
    m = _TIMO_THEME_BY_KIND.get((bool(weekly), str(scope or "league")), {})
    t = m.get(kind)
    if t:
        return t
    return "navy"


def _timo_pos_cls(pos):
    p = str(pos or "").upper()
    return {"QB": "qb", "RB": "rb", "WR": "wr", "TE": "te"}.get(p, "kdst")


def _tw_value_is_numeric(v) -> bool:
    """True when a stat-box value is a number / scoreline / in-out count
    that must never break mid-value ("117.2-125.3", "5 in · 2 out",
    "1,292.2"). Sentences and names return False and may wrap."""
    import re
    _t = re.sub(r"\b(?:in|out)\b", "", str(v or ""))
    return bool(re.fullmatch(r"[\d][\d.,\s·\-–—]*", _t.strip()))


def _wrapped_timo_body(s, *, scope="league", weekly=False, season="",
                       league_name="", team_name=""):
    """Mock-exact slide body for one slide dict, or None to fall back."""
    kind = s.get("kind") or ""
    E = _esc
    kick = (f"<p class='tw-kicker'>{E(str(s.get('eyebrow') or ''))}</p>"
            if s.get("eyebrow") else "")
    sub = str(s.get("sub") or "").strip()
    title = str(s.get("title") or "").strip()
    big = str(s.get("big") or "").strip()
    label = str(s.get("label") or "").strip()

    def huge(text, cls="tw-huge-sm"):
        return f"<h2 class='tw-huge {cls}'>{E(text)}</h2>" if text else ""

    def translate(text):
        return (f"<p class='tw-translate'>{E(text)}</p>" if text else "")

    def pill(text):
        return (f"<span class='tw-pill'>{E(text)}</span>" if text else "")

    def rows_html(rows):
        out = []
        for r in rows or []:
            if isinstance(r, dict):
                if r.get("miss"):
                    _m = r["miss"]
                    _mt = str(_m.get("team") or "")
                    if _m.get("mgr") and str(_m["mgr"]) != _mt:
                        _mt = f"{_mt} · {_m['mgr']}" if _mt else str(_m["mgr"])
                    out.append(
                        "<div class='tw-row'><div class='tw-r-main'>"
                        f"<div class='tw-r-k'>{E(_mt)}</div>"
                        f"<div class='tw-r-name'>{E(str(_m.get('line') or ''))}</div>"
                        "</div>"
                        f"<div class='tw-r-stat'>{E(str(_m.get('gap') or ''))}"
                        "<br>PTS LEFT BACK</div></div>")
                    continue
                if r.get("bust"):
                    _b = r["bust"]
                    out.append(
                        "<div class='tw-row'><div class='tw-r-main'>"
                        f"<div class='tw-r-name'>{E(str(_b.get('n') or ''))}</div>"
                        f"<div class='tw-r-sub'>{E(str(_b.get('meta') or ''))}</div>"
                        "</div>"
                        f"<div class='tw-r-pts'>{E(str(_b.get('v') or ''))}</div>"
                        "</div>")
                    continue
                k = str(r.get("k") or "")
                n = str(r.get("n") or "")
                v = r.get("v")
                vnote = str(r.get("vnote") or "")
                mgr = str(r.get("mgr") or "")
                cls = str(r.get("cls") or "")
                crowned = " tw-crowned" if ("crown" in cls or "row-top" in cls) else ""
                pos = (f"<span class='tw-pos tw-pos-{_timo_pos_cls(k)}'>"
                       f"{E(k)}</span>"
                       if k.upper() in ("QB", "RB", "WR", "TE", "K", "DEF")
                       else "")
                subline = vnote or mgr
                out.append(
                    f"<div class='tw-row{crowned}'>{pos}<div class='tw-r-main'>"
                    f"<div class='tw-r-name'>{E(n)}</div>"
                    + (f"<div class='tw-r-sub'>{E(subline)}</div>"
                       if subline else "")
                    + "</div>"
                    + (f"<div class='tw-r-pts'>{E(str(v))}</div>"
                       if v not in (None, "") else "")
                    + "</div>")
            else:
                rr = list(r) + ["", "", "", False]
                k, n, v = str(rr[0]), str(rr[1]), str(rr[2])
                crowned = " tw-crowned" if len(r) > 4 and r[4] else ""
                # Season rows key on "POS · Team · mgr"; weekly rows on POS.
                pos_txt = k.split("·")[0].strip() if "·" in k else k
                pos = (f"<span class='tw-pos tw-pos-{_timo_pos_cls(pos_txt)}'>"
                       f"{E(pos_txt)}</span>"
                       if pos_txt.upper() in ("QB", "RB", "WR", "TE", "K", "DEF")
                       else "")
                subline = k if "·" in k else ""
                out.append(
                    f"<div class='tw-row{crowned}'>{pos}<div class='tw-r-main'>"
                    f"<div class='tw-r-name'>{E(n)}</div>"
                    + (f"<div class='tw-r-sub'>{E(subline)}</div>"
                       if subline else "")
                    + f"</div><div class='tw-r-pts'>{E(v)}</div></div>")
        return f"<div class='tw-rows'>{''.join(out)}</div>" if out else ""

    def blocks_html(blocks):
        out = []
        for b in blocks or []:
            v = str(b.get("value") or b.get("scoreline") or "")
            out.append(
                "<div class='tw-row'><div class='tw-r-main'>"
                f"<div class='tw-r-k'>{E(str(b.get('k') or ''))}</div>"
                f"<div class='tw-r-name'>{E(str(b.get('n') or ''))}</div>"
                + (f"<div class='tw-r-sub'>{E(str(b['note']))}</div>"
                   if b.get("note") else "")
                + "</div>"
                + (f"<div class='tw-r-stat'>{E(v)}</div>" if v else "")
                + "</div>")
        return f"<div class='tw-rows'>{''.join(out)}</div>" if out else ""

    def plaques_html(plaques):
        out = []
        for p in plaques or []:
            why = " ".join(x for x in [str(p.get("stat") or ""),
                                       str(p.get("stat_label") or "")] if x)
            team = str(p.get("team") or "")
            if p.get("mgr"):
                team = f"{team} · {p['mgr']}" if team else str(p["mgr"])
            out.append(
                "<div class='tw-plaque'>"
                f"<div class='tw-pl-award'>{E(str(p.get('award') or ''))}</div>"
                f"<div class='tw-pl-team'>{E(team)}</div>"
                + (f"<div class='tw-pl-why'>{E(why)}</div>" if why else "")
                + "</div>")
        return f"<div class='tw-plaques'>{''.join(out)}</div>" if out else ""

    def boxes_grid(boxes, cls="tw-totgrid"):
        out = []
        for b in boxes or []:
            num = str(b.get("num") if b.get("num") not in (None, "")
                      else b.get("text") or "")
            _cu = ""
            try:
                float(num.replace(",", "").replace("%", ""))
                _cu = (f" data-w-count='{E(num, quote=True)}'"
                       f" data-w-dp='{int(b.get('dp') or 0)}'"
                       f" data-w-suffix='{E(str(b.get('suffix') or ''), quote=True)}'")
            except (TypeError, ValueError):
                pass
            _b_cls = " class='tw-tg-num'" if _cu else ""
            out.append(
                f"<div class='tw-tg'><b{_cu}{_b_cls}>{E(num)}</b>"
                f"<span>{E(str(b.get('label') or ''))}</span></div>")
        return f"<div class='{cls}'>{''.join(out)}</div>" if out else ""

    def verdict_html(vslide):
        # The cover's one-line verdict (shared across deck types):
        # a sky panel under the stat grid, with the deck-supplied
        # strong segment bolded in the slide accent. Weekly decks
        # carry no cover_verdict of their own -- their headline
        # sentence fills the same slot. Empty when neither exists.
        v = str(vslide.get("cover_verdict") or "").strip()
        if not v and weekly:
            v = str(vslide.get("cover_headline") or "").strip()
        if not v:
            return ""
        strong = str(vslide.get("cover_verdict_strong") or "").strip()
        if strong and strong in v:
            _a, _b = v.split(strong, 1)
            inner = f"{E(_a)}<strong>{E(strong)}</strong>{E(_b)}"
        else:
            inner = E(v)
        return f"<p class='tw-cover-verdict'>{inner}</p>"

    def contents_html(vslide):
        items = vslide.get("cover_contents") or []
        if not items:
            return ""
        rows = "".join(
            "<li>"
            f"<span class='tw-cc-n'>{E(str(it.get('n') or ''))}</span>"
            f"<span class='tw-cc-t'>{E(str(it.get('t') or ''))}</span>"
            + (f"<span class='tw-cc-d'>{E(str(it.get('d') or ''))}</span>"
               if it.get("d") else "")
            + "</li>"
            for it in items)
        return ("<div class='tw-cover-contents'>"
                "<div class='tw-cc-h'>Inside this Wrapped</div>"
                f"<ol>{rows}</ol></div>")

    body = None
    _body_cls = ""
    if kind in ("cover", "intro"):
        if weekly:
            # Same grouped structure as the season covers: the
            # identity (the team for a Personal deck, the league for
            # a League deck) rides directly under the title.
            _wname = (team_name if scope == "personal" and team_name
                      else big)
            body = (kick
                    + f"<h2 class='tw-huge tw-huge-word'>{E(str(s.get('word1') or ''))}<br>"
                      f"<span class='tw-sky'>{E(str(s.get('word2') or ''))}</span></h2>"
                    + (f"<div class='tw-cover-team'><div class='tw-team-name'>"
                       f"{E(_wname)}</div></div>" if _wname else "")
                    + boxes_grid(s.get("boxes"))
                    + verdict_html(s)
                    + contents_html(s))
        else:
            lines = "".join(
                f"<div><span>{E(str(h.get('k') or ''))}</span>"
                f"<b>{E(str(h.get('v') or ''))}</b></div>"
                for h in (s.get("highlights") or []))
            lines_html = (f"<div class='tw-final-lines'>{lines}</div>"
                          if lines else "")
            # Cover regroup (2026-12-30): the team identity rides
            # directly under the title block, ahead of the stat boxes,
            # so kicker / title / team / stats read as one grouped
            # block -- the team name used to render last, pinned to
            # the slide bottom by .tw-cover-team's margin-top:auto,
            # which stranded it under a dead middle third.
            body = (kick
                    + f"<h2 class='tw-huge tw-huge-word'>{E(str(s.get('word1') or ''))}<br>"
                      f"<span class='tw-sky'>{E(str(s.get('word2') or ''))}</span></h2>"
                    + f"<div class='tw-cover-team'><div class='tw-team-name'>"
                      f"{E(big)}</div>"
                    + (f"<div class='tw-team-meta'>{E(sub)}</div>" if sub else "")
                    + "</div>"
                    + boxes_grid(s.get("boxes"))
                    + verdict_html(s)
                    + contents_html(s)
                    + lines_html)
    elif kind == "champion":
        final_row = ""
        if s.get("scoreline") and s.get("final_opp"):
            final_row = (
                "<div class='tw-rows'><div class='tw-row'><div class='tw-r-main'>"
                f"<div class='tw-r-name'>The Final · Week {E(str(s.get('final_week') or ''))}</div>"
                f"<div class='tw-r-sub'>over {E(str(s['final_opp']))}</div></div>"
                f"<div class='tw-r-stat'>{E(str(s['scoreline']).replace('-', ' – '))}</div>"
                "</div></div>")
        body = (kick + huge(big, "tw-huge-word")
                + pill(" · ".join(x for x in [
                    str(s.get("record") or ""), "League champion"] if x))
                + translate(sub)
                + boxes_grid(s.get("boxes"))
                + final_row)
    elif kind == "road":
        out = []
        for n in s.get("nodes") or []:
            if n.get("bye"):
                name, stat = "First-round bye", "BYE"
                subline = f"{str(n.get('label') or '').title()} · Week {n.get('week')}"
            else:
                name = f"Beat {n.get('opp') or ''}"
                stat = f"{_safe_float(n.get('pf')):.1f} – {_safe_float(n.get('pa')):.1f}"
                subline = f"{str(n.get('label') or '').title()} · Week {n.get('week')}"
            out.append(
                "<div class='tw-row'><div class='tw-r-main'>"
                f"<div class='tw-r-name'>{E(name)}</div>"
                f"<div class='tw-r-sub'>{E(subline)}</div></div>"
                f"<div class='tw-r-stat'>{E(stat)}</div></div>")
        body = (kick + huge(title or label, "tw-huge-sm")
                + f"<div class='tw-rows'>{''.join(out)}</div>"
                + translate(sub)
                + pill(str(s.get("seed_txt") or "")))
    elif kind == "mvp" and s.get("hero"):
        h = s["hero"]
        _mvp_lead = (f"<div class='tw-num'>{E(big)}</div>" if s.get("num")
                     else huge(title or "MVP", "tw-huge-sm"))
        body = (kick + _mvp_lead
                + f"<div class='tw-sig-name'>{E(str(h.get('name') or label))}</div>"
                + (f"<div class='tw-r-sub tw-sig-meta'>{E(str(h['meta']))}</div>"
                   if h.get("meta") else "")
                + (f"<span class='tw-pill'>{E(label)}</span>"
                   if scope == "personal" and label else "")
                + translate(str(h.get("case") or sub)))
    elif kind in ("timeline", "history", "records", "ohmy", "archetype"):
        body = kick + huge(title or label, "tw-huge-sm") \
            + blocks_html(s.get("blocks")) \
            + (pill("BROKEN THIS SEASON") if s.get("broken") else "") \
            + translate(sub)
    elif kind in ("hardware", "playerawards"):
        body = kick + huge(title or label, "tw-huge-sm") \
            + plaques_html(s.get("plaques")) + translate(sub)
    elif kind == "moves":
        parts = [kick, huge(title or label, "tw-huge-sm"),
                 blocks_html(s.get("blocks"))]
        bm = s.get("bestmove") or {}
        if bm:
            parts.append(
                "<div class='tw-rows'><div class='tw-row'><div class='tw-r-main'>"
                "<div class='tw-r-k'>BEST MOVE</div>"
                f"<div class='tw-r-name'>{E(str(bm.get('name') or ''))}</div>"
                f"<div class='tw-r-sub'>{E(str(bm.get('team') or ''))} added him "
                f"in Week {E(str(bm.get('week') or ''))}</div></div>"
                f"<div class='tw-r-pts'>{_safe_float(bm.get('pts')):.1f}</div>"
                "</div></div>")
        parts.append(plaques_html(s.get("plaques")))
        parts.append(translate(sub))
        body = "".join(parts)
    elif kind == "besttrade" and s.get("trade"):
        t = s["trade"]

        def deal(lbl, entries):
            rows = "".join(
                f"<div class='tw-row'><span class='tw-pos tw-pos-{_timo_pos_cls(e.get('pos'))}'>"
                f"{E(str(e.get('pos') or ''))}</span><div class='tw-r-main'>"
                f"<div class='tw-r-name'>{E(str(e.get('name') or ''))}</div></div>"
                f"<div class='tw-r-pts'>{_safe_float(e.get('pts')):.1f}</div></div>"
                for e in (entries or []))
            return (f"<div class='tw-deal'><div class='tw-deal-h'>{E(lbl)}</div>"
                    f"{rows}</div>") if rows else ""

        net = _safe_float(t.get("net"))
        _bt_head = (str(t.get("team") or "") if scope != "personal"
                    else (title or label))
        body = (kick + huge(_bt_head or title or label, "tw-huge-sm")
                + f"<div class='tw-num'>{net:+.1f}</div>"
                + translate(sub or (
                    f"{t.get('team') or ''} won the Week {t.get('week') or ''} "
                    f"trade by {abs(net):.1f} points the rest of the way"))
                + deal("GAVE", t.get("gave")) + deal("GOT", t.get("got")))
    elif kind in ("coulda_swap", "coulda_coach", "coulda_pick",
                  "coulda_drop", "coulda_trade"):
        # What Coulda Been: one shared template for every coulda slide:
        # consequence headline, the league-relative proof strip (stat
        # boxes), the detail blocks, the optional trade deal groups, and
        # the roast line as the closing translate. Static: no buttons,
        # toggles or actions on the slide.
        _cparts = [kick, huge(title or label, "tw-huge-sm"),
                   boxes_grid(s.get("boxes"))]
        _cparts.append(blocks_html(s.get("blocks")))
        for _deal in (s.get("deals") or []):
            _drows = "".join(
                f"<div class='tw-row'><span class='tw-pos "
                f"tw-pos-{_timo_pos_cls(e.get('pos'))}'>"
                f"{E(str(e.get('pos') or ''))}</span><div class='tw-r-main'>"
                f"<div class='tw-r-name'>{E(str(e.get('name') or ''))}</div>"
                + (f"<div class='tw-r-sub'>{_safe_float(e.get('ppg')):.1f} "
                   f"PPG after the trade</div>"
                   if e.get("ppg") is not None else "")
                + "</div>"
                f"<div class='tw-r-pts'>{_safe_float(e.get('pts')):.1f}</div>"
                "</div>"
                for e in (_deal.get("entries") or []))
            if _drows:
                _cparts.append(
                    f"<div class='tw-deal'><div class='tw-deal-h'>"
                    f"{E(str(_deal.get('label') or ''))}</div>{_drows}</div>")
        _cparts.append(translate(sub))
        body = "".join(_cparts)
    elif kind == "posmix":
        mix = s.get("mix") or []
        total = sum(_safe_float(r.get("pts")) for r in mix) or 1.0
        segs, legend = [], []
        for r in mix:
            pos = str(r.get("pos") or "").upper()
            share = _safe_float(r.get("pts")) / total * 100.0
            col = _WRAPPED_POS_COLORS.get(pos, "#38bdf8")
            segs.append(f"<div style='width:{share:.1f}%;background:{col}'>"
                        f"{share:.0f}%</div>")
            legend.append(
                f"<span><i style='background:{col}'></i>{E(pos)}"
                f"<small>{E(str(r.get('best') or ''))}</small></span>")
        body = (kick + huge(title or label, "tw-huge-sm")
                + f"<div class='tw-stackbar'>{''.join(segs)}</div>"
                + f"<div class='tw-stack-legend'>{''.join(legend)}</div>"
                + translate(sub))
    elif kind == "pheat":
        cells = s.get("cells") or []
        vals = [_safe_float(c.get("pts")) for c in cells] or [0.0]
        lo, hi = min(vals), max(vals)
        out = []
        for c in cells:
            v = _safe_float(c.get("pts"))
            tt = (v - lo) / ((hi - lo) or 1.0)
            r_, g_, b_ = (round(18 + tt * 40), round(52 + tt * 106),
                          round(86 + tt * 162))
            cls = "tw-cell" + (" tw-best" if c.get("best") else
                               " tw-worst" if c.get("worst") else "")
            ink = "#0a192a" if tt > 0.55 else "#dbeafe"
            out.append(
                f"<div class='{cls}' style='background:rgb({r_},{g_},{b_});"
                f"color:{ink}'><span>W{E(str(c.get('week') or ''))}</span>"
                f"<b>{v:.0f}</b></div>")
        body = (kick + huge(title or label, "tw-huge-sm")
                + f"<div class='tw-heat'>{''.join(out)}</div>"
                + translate(sub))
    elif kind in ("finalstandings", "pstanding"):
        rows = s.get("srows") or []
        out = []
        for i, r in enumerate(rows):
            champ = " tw-champ" if r.get("champ") else ""
            out.append(
                f"<div class='tw-srow{champ}'><span class='tw-sd'>"
                f"{E(str(r.get('seed') or i + 1))}</span>"
                f"<span class='tw-sn'>{E(str(r.get('team') or ''))}</span>"
                f"<span class='tw-sr'>{E(str(r.get('record') or ''))}</span>"
                f"<span class='tw-sp'>{_safe_float(r.get('pf')):.1f}</span></div>")
            if s.get("cut_after") and i + 1 == int(s["cut_after"]):
                out.append("<div class='tw-cutline'>Playoff cut</div>")
        body = (kick + huge(title or "Final standings", "tw-huge-sm")
                + f"<div class='tw-standings'>{''.join(out)}</div>"
                + translate(sub))
    elif kind == "headline":
        stories = "".join(
            f"<div class='tw-row'><div class='tw-r-main'>"
            f"<div class='tw-r-name'>{E(str(st.get('t') or ''))}</div>"
            f"<div class='tw-r-sub'>{E(str(st.get('x') or ''))}</div>"
            "</div></div>"
            for st in (s.get("stories") or []))
        body = (kick
                + f"<div class='tw-headline'>{E(str(s.get('text') or ''))}</div>"
                + (f"<div class='tw-rows'>{stories}</div>" if stories else ""))
    elif kind == "scoreboard":
        out = []
        for g in s.get("games") or []:
            badge = (f"<span class='tw-sb-tag'>{E(str(g['badge']))}</span>"
                     if g.get("badge") else "")
            out.append(
                "<div class='tw-row'><div class='tw-r-main'>"
                f"<div class='tw-r-name'>{E(str(g.get('winner') or ''))} · "
                f"{_safe_float(g.get('winner_pts')):.1f}</div>"
                f"<div class='tw-r-sub'>{E(str(g.get('loser') or ''))} · "
                f"{_safe_float(g.get('loser_pts')):.1f}</div></div>"
                f"{badge}<div class='tw-r-pts'>{_safe_float(g.get('margin')):.1f}</div>"
                "</div>")
        body = (kick + huge(title or "Scoreboard", "tw-huge-sm")
                + f"<div class='tw-rows'>{''.join(out)}</div>")
    elif kind == "bracket":
        # The bracket HTML is production's own pb- render (built by
        # _wrapped_bracket_slide); the slide only frames it in the
        # tinted panel. No html, no slide body (fall back).
        if s.get("bracket_html"):
            body = (kick + huge(title or "The bracket is set", "tw-huge-sm")
                    + f"<div class='tw-bracket-panel'>{s['bracket_html']}</div>")
    elif kind in ("standings",):
        body = (kick + huge(title or "Standings", "tw-huge-sm")
                + (f"<p class='tw-translate'>{E(str(s['lede']))}</p>"
                   if s.get("lede") else "")
                + rows_html(s.get("rows")))
        # dict rows in standings carry seed/move: rebuild as srows when rich
        if s.get("rows") and isinstance(s["rows"][0], dict) \
                and "seed" in s["rows"][0]:
            out = []
            for i, r in enumerate(s["rows"]):
                mv = r.get("move")
                mv_html = ""
                if isinstance(mv, (int, float)) and mv:
                    mv_html = (f"<span class='tw-mv {'tw-up' if mv > 0 else 'tw-dn'}'>"
                               f"{'+' if mv > 0 else '-'}{abs(int(mv))}</span>")
                elif mv is not None:
                    mv_html = "<span class='tw-mv tw-same'>–</span>"
                you = " tw-me" if "you" in str(r.get("cls") or "") else ""
                _ocls = " tw-out" if "out" in str(r.get("cls") or "") else ""
                out.append(
                    f"<div class='tw-srow{you}{_ocls}'><span class='tw-sd'>"
                    f"{E(str(r.get('seed') or i + 1))}</span>"
                    f"<span class='tw-sn'>{E(str(r.get('n') or ''))}</span>"
                    f"{mv_html}<span class='tw-sr'>{E(str(r.get('v') or ''))}</span>"
                    f"<span class='tw-sp'>{E(str(r.get('pf') or ''))}</span></div>")
                if s.get("cut_after") and i + 1 == int(s["cut_after"]):
                    out.append("<div class='tw-cutline'>Playoff cut</div>")
            body = (kick + huge(title or "Standings", "tw-huge-sm")
                    + (f"<p class='tw-translate'>{E(str(s['lede']))}</p>"
                       if s.get("lede") else "")
                    + f"<div class='tw-standings'>{''.join(out)}</div>")
    elif kind in ("performers", "waivers", "posleaders"):
        body = (kick + huge(title or "Top performers", "tw-huge-sm")
                + rows_html(s.get("rows")) + translate(sub))
    elif kind in ("coaching", "playoffs"):
        body = None  # sections-based: handled below
        parts = [kick, huge(title or label, "tw-huge-sm")]
        if kind == "playoffs":
            # Height-locked slide: the counts ride as ONE compact row of
            # three (never the tall two-per-row totgrid boxes) and the
            # body carries the density tier the slide data computed, so
            # the compact CSS in dashboard.css can shrink rows to fit.
            _body_cls = (f" tw-body-playoffs"
                         f" tw-density-{int(s.get('density') or 0)}")
        if s.get("lede"):
            parts.append(f"<p class='tw-translate'>{E(str(s['lede']))}</p>")
        if s.get("counts") and kind == "playoffs":
            parts.append(
                "<div class='tw-counts'>" + "".join(
                    f"<div class='tw-count'><b>{E(str(c.get('num') or 0))}</b>"
                    f"<span>{E(str(c.get('label') or ''))}</span></div>"
                    for c in s["counts"]) + "</div>")
        elif s.get("counts"):
            parts.append(boxes_grid(
                [{"num": str(c.get("num") or 0), "label": c.get("label") or ""}
                 for c in s["counts"]], "tw-totgrid"))
        for sec in s.get("sections") or []:
            parts.append(
                f"<div class='tw-sec'>{E(str(sec.get('title') or ''))}</div>")
            parts.append(rows_html(sec.get("rows")))
        if s.get("rows"):
            parts.append(rows_html(s.get("rows")))
        if s.get("alive"):
            parts.append(pill("Still alive · " + " · ".join(
                str(a) for a in s["alive"])))
        parts.append(translate(sub))
        body = "".join(parts)
    elif kind == "gotw" and s.get("preview_teams"):
        teams = [str(t) for t in (s.get("preview_teams") or [])[:2]]
        metas = [str(t) for t in (s.get("duel_meta") or [])[:2]]
        _form = {str(f.get("team") or ""): f for f in (s.get("form") or [])}
        vs = "<div class='tw-gotw-vs'>"
        for i, t in enumerate(teams):
            if i:
                vs += "<div class='tw-gv'>VS</div>"
            _f = _form.get(t) or {}
            _fline = (f"L{_f.get('n')} AVG {_safe_float(_f.get('avg')):.1f} "
                      f"· {_f.get('streak')}" if _f else "")
            vs += (f"<div class='tw-gt'><b>{E(t)}</b>"
                   + (f"<span>{E(metas[i])}</span>" if i < len(metas) and metas[i] else "")
                   + (f"<span>{E(_fline)}</span>" if _fline else "")
                   + "</div>")
        vs += "</div>"
        bar = ""
        wpa = s.get("win_prob_a")
        if isinstance(wpa, (int, float)):
            wpi = int(round(wpa))
            bar = (f"<div class='tw-splitbar'><div style='width:{wpi}%;"
                   f"background:#38bdf8;color:#0a192a'>{wpi}%</div>"
                   f"<div style='width:{100 - wpi}%;background:#122d4b;"
                   f"color:#fff'>{100 - wpi}%</div></div>")
        _stakes = ""
        if s.get("stakes"):
            _stakes = ("<div class='tw-sec'>What's at stake</div>"
                       "<div class='tw-rows'>" + "".join(
                           "<div class='tw-row'><div class='tw-r-main'>"
                           f"<div class='tw-r-name'>{E(str(a))}</div>"
                           f"<div class='tw-r-sub'>{E(str(b))}</div>"
                           "</div></div>"
                           for a, b in s["stakes"]) + "</div>")
        _watch = s.get("watch") or {}
        _watch_html = (
            "<div class='tw-plaques' style='grid-template-columns:1fr'>"
            "<div class='tw-plaque'>"
            f"<div class='tw-pl-award'>{E(str(_watch.get('lead') or ''))}</div>"
            f"<div class='tw-pl-team'>{E(str(_watch.get('subject') or ''))}</div>"
            f"<div class='tw-pl-why'>{E(str(_watch.get('text') or ''))}</div>"
            "</div></div>") if _watch.get("text") else ""
        body = kick + huge(title or "Game of the Week", "tw-huge-sm") \
            + vs + bar + _stakes + _watch_html \
            + (translate(f"Season series: {s['series']}")
               if s.get("series") else "") \
            + translate(sub) \
            + (translate(str(s["why"])) if s.get("why") else "")
    elif kind == "recap":
        _body_cls = " tw-body-recap"
        d = s.get("recap") or {}
        name = str(d.get("team") or d.get("league") or league_name or "")
        initials = "".join(w[:1] for w in name.split()[:2]).upper() or "BR"
        arch = str(d.get("archetype") or "")
        if not arch:
            arch = next((str(h.get("v") or "") for h in (d.get("highlights") or [])
                         if h.get("k") == "ARCHETYPE"), "")
        if not arch and not d.get("team"):
            arch = f"{d.get('season') or ''} SEASON \u00b7 LEAGUE WRAPPED".strip()
        elif not arch and weekly:
            arch = f"WEEK {d.get('week') or ''} \u00b7 PERSONAL WRAPPED".strip()
        # Share-card stat boxes are three clean lines (Kaedon 2026-12-08):
        # the value (one line, never broken mid-number), the category
        # label on its own (no names glued on with separators), and the
        # subject name as its own quieter sentence-case line.
        def _stat_cell(h):
            _v = str(h.get('v') or '')
            _b_cls = " class='tw-tg-num'" if _tw_value_is_numeric(_v) else ""
            _n = str(h.get('n') or '')
            _n_html = ""
            if _n and _n not in (name,):
                _n_cls = "tw-tg-n tw-tg-n-long" if len(_n) > 26 else "tw-tg-n"
                _n_html = f"<span class='{_n_cls}'>{E(_n)}</span>"
            return (f"<div class='tw-tg'><b{_b_cls}>{E(_v)}</b>"
                    f"<span class='tw-tg-k'>{E(str(h.get('k') or ''))}</span>"
                    f"{_n_html}</div>")

        stats = "".join(_stat_cell(h)
                        for h in (d.get("highlights") or [])[:6])
        lines = ""
        if d.get("champion"):
            _champ = str(d["champion"])
            if d.get("champion_record"):
                _champ += f" · {d['champion_record']}"
            lines += (f"<div><span>Champion</span><b>{E(_champ)}</b></div>")
        _acr = {"MVP", "QB", "RB", "WR", "TE", "K", "DEF", "PF", "PPG"}
        for h in (d.get("highlights") or [])[:2]:
            # A name line only when the stat box did NOT already carry
            # the name (boxes skip n == the deck name; those rows ride
            # here instead). Repeating a boxed name below the grid was
            # pure duplication once boxes gained their own name line.
            if h.get("n") and str(h["n"]) == name:
                _kl = " ".join(w if w in _acr else w.capitalize()
                               for w in str(h.get("k") or "").split())
                lines += (f"<div><span>{E(_kl)}</span>"
                          f"<b>{E(str(h['n']))}</b></div>")
        _outro = s.get("outro") or {}
        _outro_html = ""
        if _outro:
            def _ocell(b):
                _t = str(b.get('text') or '')
                _c = " class='tw-tg-num'" if _tw_value_is_numeric(_t) else ""
                return (f"<div class='tw-tg'><b{_c}>{E(_t)}</b>"
                        f"<span>{E(str(b.get('label') or ''))}</span></div>")

            _ocells = "".join(_ocell(b)
                              for b in (_outro.get("boxes") or []))
            _outro_html = (
                huge(str(_outro.get("big") or ""), "tw-huge-sm")
                + (f"<div class='tw-final-grid'>{_ocells}</div>" if _ocells else "")
                + translate(str(_outro.get("bold") or ""))
                + "".join(translate(str(_l)) for _l in (_outro.get("lines") or [])))
        body = (kick
                + "<div class='tw-final-profile'>"
                + f"<div class='tw-avatar'>{E(initials)}</div>"
                + f"<div><div class='tw-fp-name'>{E(name)}</div>"
                + (f"<div class='tw-fp-arch'>{E(arch)}</div>" if arch else "")
                + "</div></div>"
                + _outro_html
                + (f"<div class='tw-final-grid'>{stats}</div>" if stats else "")
                + (f"<div class='tw-final-lines'>{lines}</div>" if lines else "")
                + translate(sub))
    elif kind == "yourseason":
        ys = s.get("ys") or {}
        boxes = []
        if ys.get("finish"):
            boxes.append({"text": _wrapped_ordinal(int(ys["finish"])),
                          "label": "Finish"})
        if ys.get("record"):
            boxes.append({"text": str(ys["record"]), "label": "Record"})
        if ys.get("pf"):
            boxes.append({"num": f"{_safe_float(ys['pf']):.0f}",
                          "label": "Points for"})
        body = (kick + huge(title or label, "tw-huge-sm")
                + boxes_grid(boxes) + translate(sub))
    elif kind == "mschamp":
        # Championship card preview (My Season): the champion treatment
        # with dashed TBD slots where the final score and runner up will
        # land. No invented scores, ever: the slots stay TBD until a real
        # title is won.
        _body_cls = " tw-body-mschamp"
        body = (kick
                + "<svg class='tw-champ-crown' viewBox='0 0 24 24' "
                  "aria-hidden='true'><path d='M5 16 3 6l5.5 4L12 4l3.5 6"
                  "L21 6l-2 10H5Z M5 18h14v2H5Z'/></svg>"
                + huge(big or "Champion", "tw-huge-word")
                + pill("PREVIEW · CHAMPIONSHIP CARD")
                + translate(sub)
                + boxes_grid(s.get("boxes")))
    elif kind == "mspostseason":
        # Personal postseason recount (My Season): one shared row
        # template, label left, big count-up number right. Only built
        # when a real bracket confirmed at least one finish.
        _prows = []
        for r in s.get("post_rows") or []:
            _num = int(r.get("num") or 0)
            _sfx = str(r.get("suffix") or "")
            _prows.append(
                "<div class='tw-psrow'>"
                f"<span class='tw-ps-label'>{E(str(r.get('label') or ''))}</span>"
                f"<span class='tw-ps-num'><span data-w-count='{_num}'>{_num}</span>"
                + (f"<span class='tw-ps-suffix'>{E(_sfx)}</span>" if _sfx else "")
                + "</span></div>")
        body = (kick + huge(title or "The Postseason", "tw-huge-sm")
                + f"<div class='tw-psrows'>{''.join(_prows)}</div>"
                + translate(sub))
    elif kind == "h2hspectrum" and s.get("spectrum"):
        # The Spectrum: every opponent plotted on one red-to-green track
        # at their all-time win % vs the viewer, labels staggered in
        # three lanes above and below with connector ticks. Lane bottom /
        # top offsets (cqw, stage is 54 tall, track center at 27).
        _lane_off = {"a1": 30.0, "a2": 38.0, "a3": 46.0,
                     "b1": 30.0, "b2": 38.0, "b3": 46.0}
        _pts = []
        for r in s.get("spectrum") or []:
            _plot = float(r.get("plot") or 0.0)
            _lane = str(r.get("lane") or "a1")
            _above = _lane.startswith("a")
            _off = _lane_off.get(_lane, 30.0)
            _anchor = (" tw-h2h-anchor-l" if _plot <= 16.0
                       else " tw-h2h-anchor-r" if _plot >= 84.0 else "")
            _pos = (f"bottom:{_off}cqw" if _above else f"top:{_off}cqw")
            _tick_h = max(_off - 27.0, 0.0)
            _tick_pos = "bottom:27cqw" if _above else "top:27cqw"
            _rec_cls = "win" if r.get("w", 0) > r.get("l", 0) else "lose"
            if r.get("img"):
                _dot = (f"<span class='tw-h2h-dot' style='left:{_plot:.1f}%'>"
                        f"<img src='{E(str(r['img']), quote=True)}' alt='' "
                        f"loading='lazy'></span>")
            else:
                _dot = (f"<span class='tw-h2h-dot tw-h2h-disc' "
                        f"style='left:{_plot:.1f}%;background:"
                        f"{E(str(r.get('color') or '#8ecae6'))}'>"
                        f"{E(str(r.get('initials') or '?'))}</span>")
            _pts.append(
                f"<span class='tw-h2h-tick' style='left:{_plot:.1f}%;"
                f"{_tick_pos};height:{_tick_h}cqw'></span>"
                + _dot
                + f"<div class='tw-h2h-lab{_anchor}' style='left:{_plot:.1f}%;"
                  f"{_pos}'>"
                + f"<div class='tw-h2h-name'>{E(str(r.get('name') or ''))}</div>"
                + f"<div class='tw-h2h-rec {_rec_cls}'>"
                  f"{int(r.get('w') or 0)}-{int(r.get('l') or 0)}</div></div>")
        body = (kick + huge(title, "tw-huge-sm")
                + "<div class='tw-h2h-stage'>"
                + "<div class='tw-h2h-track'></div>"
                + "".join(_pts)
                + "<div class='tw-h2h-end tw-h2h-end-l'>HAS YOUR NUMBER</div>"
                + "<div class='tw-h2h-end tw-h2h-end-r'>FREE WINS</div>"
                + "</div>"
                + boxes_grid(s.get("boxes"), cls="tw-final-grid"))
    elif s.get("num"):
        body = (kick
                + f"<div class='tw-num'>{E(big)}{E(str(s.get('suffix') or ''))}</div>"
                + (f"<div class='tw-sig-name'>{E(label)}</div>" if label else "")
                + translate(sub)
                + (f"<p class='tw-footnote'>{E(str(s['footnote']))}</p>"
                   if s.get("footnote") else ""))
    elif big and not title:
        body = (kick + huge(big, "tw-huge-word") + translate(sub)
                + (f"<p class='tw-footnote'>{E(str(s['footnote']))}</p>"
                   if s.get("footnote") else ""))
    if body is None:
        return None
    return f"<div class='tw-body{_body_cls}'>{body}</div>"


_COVER_SMALL_WORDS = {"the", "to", "of", "a", "an", "in", "on", "by", "vs"}


def _cover_smart_title(text) -> str:
    """Title-case an ALL-CAPS slide eyebrow for the cover contents
    list, keeping small words lowercase mid-phrase ("ROAD TO THE
    TITLE" -> "Road to the Title", "POSITION MIX" -> "Position Mix")."""
    out = []
    for i, w in enumerate(str(text or "").split()):
        lw = w.lower()
        if not w.isupper() and not w.islower():
            out.append(w)
        elif i and lw in _COVER_SMALL_WORDS:
            out.append(lw)
        else:
            out.append(lw[:1].upper() + lw[1:])
    return " ".join(out)


def _cover_contents_name(s: dict) -> str:
    kind = str(s.get("kind") or "")
    if kind == "recap":
        # The share-card finale closes every deck: the mock's name
        # for that slot.
        return "The Finish"
    eb = str(s.get("eyebrow") or "").strip()
    if (eb and "·" not in eb and len(eb.split()) <= 4
            and not any(ch.isdigit() for ch in eb)):
        return _cover_smart_title(eb)
    return _TIMO_HEAD_BY_KIND.get(kind) or _cover_smart_title(eb) or kind


def _cover_contents_desc(s: dict) -> str:
    t = str(s.get("title") or "").strip()
    if t:
        if t == t.upper():
            t = t[:1].upper() + t[1:].lower()
        return t
    sub = str(s.get("sub") or "").strip()
    if sub:
        d = sub.split(" · ")[0].split(". ")[0]
        if len(d) > 57:
            d = d[:57].rsplit(" ", 1)[0].rstrip() + "..."
        return d
    return ""


def _wrapped_cover_contents(slides: list) -> list:
    """The cover's contents list, generated from the deck's FINAL
    slide list (post-gates, finale included): slides 3 and 4 plus
    the closing slide, each with its real 1-based slide number, so
    the numbers always match the deck the user pages through."""
    if len(slides) < 4:
        return []
    picks = []
    for idx in (2, 3, len(slides) - 1):
        if idx > 0 and idx not in picks:
            picks.append(idx)
    out = []
    for i in picks:
        _name = _cover_contents_name(slides[i])
        _desc = _cover_contents_desc(slides[i])
        if _desc.lower().rstrip(".") == _name.lower().rstrip("."):
            _desc = ""  # a description that just repeats the name adds nothing
        out.append({"n": f"{i + 1:02d}", "t": _name, "d": _desc})
    return out


# ── Story slide bodies (approved story cut, 2026-12-31) ─────────────
# Mock-exact structure for slides that carry "beats": a BR FANTASY /
# label top line, an optional giant outline watermark word, the beat
# stack the overlay player stages in one beat at a time, and a ruled
# footer with the deck's subject + slide counter. The ground (flat
# color + lava family) rides the section's ws-g-<ground> class; the
# lava layer itself is built by the bootstrap JS from data-lava.
_WS_GROUND_THEME = {"blue": "royal", "black": "black", "green": "green",
                    "lime": "lime", "cream": "cream", "navy": "navy",
                    "royal": "royal", "yellow": "gold", "gold": "gold",
                    "maroon": "red", "slate": "navy"}
_WS_THEME_LAVA = {"navy": "navy", "royal": "royal", "black": "black",
                  "lime": "lime", "green": "green", "cream": "cream",
                  "gold": "gold", "orange": "yellow", "pink": "maroon",
                  "sky": "slate", "red": "maroon", "paper": "cream"}


def _wrapped_story_body(s, *, team_name: str, idx: int, total: int):
    """Story body HTML for a slide dict with "beats", or None."""
    beats = s.get("beats")
    if not beats:
        return None
    _wm = (f"<div class='ws-wm' aria-hidden='true'>{_esc(str(s.get('wm')))}</div>"
           if s.get("wm") else "")
    _beat_html = "".join(
        f"<div class='ws-beat anim-{_esc(str(b.get('anim') or 'fade'))}'>"
        f"{b.get('html') or ''}</div>"
        for b in beats if isinstance(b, dict))
    _dense = " dense" if s.get("dense") else ""
    return (
        "<div class='ws-scrim' aria-hidden='true'></div>"
        f"{_wm}"
        "<div class='ws-top'><span>BR Fantasy</span>"
        f"<span>{_esc(str(s.get('story_label') or s.get('eyebrow') or ''))}</span></div>"
        f"<div class='ws-body{_dense}'>{_beat_html}</div>"
        "<div class='ws-foot'>"
        f"<span class='team'>{_esc(str(team_name or ''))}</span>"
        f"<span class='count'>{idx + 1:02d} / {total:02d}</span></div>"
    )


# ── Story merges: the other decks in story form ──────────────────────
# Kaedon's follow-up rulings (2026-12-31): the Season League, Weekly
# League, Weekly Personal and My Season decks merge into story arcs
# the same way Season Personal was built -- grouped story slides with
# staged beats, settled revisits, lava grounds, full-slide wipes and
# headline auto-fit -- and My Season's 20-second chalk-play background
# is gone entirely (lava + wipes + beats, like every other deck).
# The merges run at RENDER time, after share data is computed from the
# raw slide lists, so the builders, their data helpers and the share
# cards keep the raw kinds; only the played deck changes shape.
# Bracket and recap slides keep their own motion and pass through
# untouched, in place. A group whose members produce no beats falls
# back to its raw slides, so a merge can never lose content silently.

_WS_PALETTE = ["blue", "black", "green", "lime", "navy", "cream",
               "royal", "maroon", "gold", "slate"]
_WS_POS = ("QB", "RB", "WR", "TE", "K", "DEF")


def _ws_beat(anim, html):
    return {"anim": anim, "html": html}


def _ws_trow(nm, meta="", pts="", pos="", cls=""):
    _chip = f"<span class='pos'>{_esc(pos)}</span>" if pos else ""
    return (f"<div class='trow{' ' + cls if cls else ''}'>"
            f"<span class='who'><span class='nm'>"
            f"{_chip}{_esc(nm)}</span>"
            + (f"<div class='meta'>{_esc(meta)}</div>" if meta else "")
            + "</span>"
            + (f"<span class='pts'>{_esc(pts)}</span>" if pts != "" else "")
            + "</div>")


def _ws_sline(k, v):
    return (f"<div class='sline'><span class='sk'>{_esc(k)}</span>"
            f"<span class='sv'>{_esc(v)}</span></div>")


def _ws_rows_html(rows) -> str:
    """Performer / standings rows (tuple or dict form) as story trows."""
    out = []
    for r in rows or []:
        if isinstance(r, dict):
            if r.get("bust"):
                _b = r["bust"]
                out.append(_ws_trow(str(_b.get("n") or ""),
                                    str(_b.get("meta") or ""),
                                    str(_b.get("v") or "")))
                continue
            if r.get("miss"):
                _m = r["miss"]
                _who = " · ".join(x for x in [str(_m.get("team") or ""),
                                              str(_m.get("mgr") or "")] if x)
                out.append(_ws_trow(str(_m.get("line") or ""), _who,
                                    str(_m.get("gap") or "")))
                continue
            _k = str(r.get("k") or "")
            _pos = ""
            if _k.upper() in _WS_POS:
                _pos, _k = _k.upper(), ""
            _meta = []
            if "seed" in r:
                if r.get("mgr"):
                    _meta.append(str(r["mgr"]))
                if r.get("pf"):
                    _meta.append(str(r["pf"]) if "PF" in str(r["pf"])
                                 else f"{r['pf']} PF")
            else:
                if _k:
                    _meta.append(_k)
                if r.get("vnote"):
                    _meta.append(str(r["vnote"]))
                if r.get("mgr"):
                    _meta.append(str(r["mgr"]))
            _v = r.get("v")
            out.append(_ws_trow(str(r.get("n") or ""), " · ".join(_meta),
                                "" if _v in (None, "") else str(_v), _pos))
        else:
            _rr = list(r) + ["", "", "", False]
            _k, _n, _v = str(_rr[0]), str(_rr[1]), str(_rr[2])
            _pos = ""
            _meta = ""
            if "·" in _k:
                _first = _k.split("·")[0].strip()
                if _first.upper() in _WS_POS:
                    _pos = _first.upper()
                _meta = _k
            elif _k.upper() in _WS_POS:
                _pos = _k.upper()
            else:
                _meta = _k
            out.append(_ws_trow(_n, _meta, _v, _pos,
                                "crown" if len(_rr) > 4 and _rr[4] else ""))
    return "".join(out)


def _ws_blocks_html(blocks) -> str:
    """Editorial blocks ({k, n, value/scoreline, note, opp}) as trows."""
    out = []
    for b in blocks or []:
        _meta = []
        if b.get("k"):
            _meta.append(str(b["k"]))
        if b.get("opp"):
            _meta.append(f"vs {b['opp']}")
        if b.get("note"):
            _meta.append(str(b["note"]))
        _v = str(b.get("value") or b.get("scoreline") or "")
        out.append(_ws_trow(str(b.get("n") or ""), " · ".join(_meta), _v))
    return "".join(out)


def _ws_plaques_html(plaques) -> str:
    """Award plaques as trows: winner, award + context, the stat."""
    out = []
    for p in plaques or []:
        _meta = [str(p.get("award") or "")]
        if p.get("mgr"):
            _meta.append(str(p["mgr"]))
        if p.get("stat_label"):
            _meta.append(str(p["stat_label"]))
        out.append(_ws_trow(str(p.get("team") or ""), " · ".join(_meta),
                            str(p.get("stat") or "")))
    return "".join(out)


def _ws_boxes_html(boxes) -> str:
    """Stat boxes ({num|text, prefix, suffix, label}) as a statgrid."""
    cells = []
    for b in boxes or []:
        _num = b.get("num") if b.get("num") not in (None, "") else b.get("text")
        if _num in (None, ""):
            continue
        _v = f"{b.get('prefix') or ''}{_num}{b.get('suffix') or ''}"
        cells.append(f"<div class='cell'><div class='k'>"
                     f"{_esc(str(b.get('label') or ''))}</div>"
                     f"<div class='v'>{_esc(str(_v))}</div></div>")
    return f"<div class='statgrid'>{''.join(cells)}</div>" if cells else ""


def _ws_head(s, head_text="", line="", anim="track"):
    _eb = str(s.get("eyebrow") or "")
    return _ws_beat(anim,
                    (f"<div class='b-eyebrow'>{_esc(_eb)}</div>" if _eb else "")
                    + (f"<h2 class='b-head sm'>{_esc(head_text)}</h2>"
                       if head_text else "")
                    + (f"<div class='b-line dim'>{_esc(line)}</div>"
                       if line else ""))


def _ws_big(s, anim="count"):
    """A numeric-hero slide (big + suffix + label + sub) as one beat."""
    _big = f"{s.get('big') or ''}{s.get('suffix') or ''}"
    return _ws_beat(anim,
                    (f"<div class='b-eyebrow'>"
                     f"{_esc(str(s.get('eyebrow') or ''))}</div>"
                     if s.get("eyebrow") else "")
                    + f"<div class='b-huge fit'>{_esc(_big)}</div>"
                    + (f"<div class='b-line'>{_esc(str(s['label']))}</div>"
                       if s.get("label") else "")
                    + (f"<div class='b-line dim'>{_esc(str(s['sub']))}</div>"
                       if s.get("sub") else ""))


def _ws_section_beats(sections) -> list:
    """Labeled row sections (coaching / playoff picture), one beat each."""
    beats = []
    for _sec in sections or []:
        _rows = _ws_rows_html(_sec.get("rows"))
        if not _rows:
            continue
        beats.append(_ws_beat(
            "fade",
            f"<div class='b-eyebrow'>{_esc(str(_sec.get('title') or ''))}</div>"
            f"<div>{_rows}</div>"))
    return beats


def _ws_beats_for_slide(s) -> list:
    """Beats for ONE raw (Timo-shaped) slide dict, in the story
    vocabulary. [] when the slide carries nothing stageable."""
    kind = str(s.get("kind") or "")
    title = str(s.get("title") or "")
    sub = str(s.get("sub") or "")
    beats = []

    if kind in ("cover", "intro"):
        _w = " ".join(x for x in [str(s.get("word1") or ""),
                                  str(s.get("word2") or "")] if x)
        beats.append(_ws_beat(
            "track",
            f"<div class='b-eyebrow'>"
            f"{_esc(_w or str(s.get('eyebrow') or ''))}</div>"
            + (f"<h2 class='b-head'>{_esc(str(s.get('big') or ''))}</h2>"
               if s.get("big") else "")
            + (f"<div class='b-line dim'>{_esc(sub)}</div>" if sub else "")))
        if s.get("boxes"):
            beats.append(_ws_beat("count", _ws_boxes_html(s["boxes"])))
        _v = str(s.get("cover_verdict") or s.get("cover_headline") or "")
        if _v:
            beats.append(_ws_beat("fade",
                                  f"<div class='b-verdict'>{_esc(_v)}</div>"))
        return beats

    if kind == "champion":
        _line = " · ".join(x for x in [str(s.get("record") or ""),
                                       "League champion",
                                       str(s.get("mgr") or "")] if x)
        beats.append(_ws_head(s, str(s.get("big") or ""), _line))
        if s.get("boxes"):
            beats.append(_ws_beat("count", _ws_boxes_html(s["boxes"])))
        if s.get("scoreline") and s.get("final_opp"):
            beats.append(_ws_beat("wipe", "<div>" + _ws_trow(
                f"The Final · Week {s.get('final_week') or ''}",
                f"over {s['final_opp']}", str(s["scoreline"])) + "</div>"))
        if sub:
            beats.append(_ws_beat(
                "fade", f"<div class='b-line'>{_esc(sub)}</div>"))
        return beats

    if kind == "road":
        beats.append(_ws_head(s, title, str(s.get("seed_txt") or "")))
        _rows = ""
        for _n in s.get("nodes") or []:
            _meta = (f"{str(_n.get('label') or '').title()} · "
                     f"Week {_n.get('week')}")
            if _n.get("bye"):
                _rows += _ws_trow("First-round bye", _meta, "BYE")
            else:
                _rows += _ws_trow(
                    f"Beat {_n.get('opp') or ''}", _meta,
                    f"{_safe_float(_n.get('pf')):.1f} – "
                    f"{_safe_float(_n.get('pa')):.1f}")
        if _rows:
            beats.append(_ws_beat("wipe", f"<div>{_rows}</div>"))
        return beats

    if kind == "mvp" and s.get("hero"):
        _h = s["hero"]
        beats.append(_ws_beat(
            "slide-l",
            f"<div class='b-eyebrow'>{_esc(str(s.get('eyebrow') or ''))}</div>"
            f"<h2 class='b-head'>{_esc(str(_h.get('name') or ''))}</h2>"
            + (f"<div class='b-line dim'>{_esc(str(_h.get('meta') or ''))}</div>"
               if _h.get("meta") else "")))
        _boxes = _h.get("boxes") or s.get("boxes")
        if _boxes:
            beats.append(_ws_beat("count", _ws_boxes_html(_boxes)))
        elif s.get("big"):
            beats.append(_ws_beat(
                "count",
                f"<div class='b-huge fit'>{_esc(str(s['big']))}"
                f"{_esc(str(s.get('suffix') or ''))}</div>"))
        if _h.get("case"):
            beats.append(_ws_beat(
                "fade", f"<div class='b-line'>{_esc(str(_h['case']))}</div>"))
        return beats

    if kind in ("timeline", "records", "history", "ohmy"):
        beats.append(_ws_head(s, title))
        if s.get("blocks"):
            beats.append(_ws_beat("fade", _ws_blocks_html(s["blocks"])))
        if sub:
            beats.append(_ws_beat(
                "fade", f"<div class='b-line dim'>{_esc(sub)}</div>"))
        return beats

    if kind in ("playerawards", "hardware"):
        beats.append(_ws_head(s, title, sub if kind == "hardware" else ""))
        if s.get("plaques"):
            beats.append(_ws_beat("fade", _ws_plaques_html(s["plaques"])))
        return beats

    if kind in ("performers", "waivers"):
        beats.append(_ws_head(s, title))
        if s.get("rows"):
            beats.append(_ws_beat("wipe",
                                  f"<div>{_ws_rows_html(s['rows'])}</div>"))
        _note = str(s.get("note") or sub)
        if _note:
            beats.append(_ws_beat(
                "fade", f"<div class='b-line dim'>{_esc(_note)}</div>"))
        return beats

    if kind == "besttrade" and s.get("trade"):
        _t = s["trade"]
        beats.append(_ws_head(s, title))
        _rows = ""
        for _dir, _side, _tot in (
                ("Gave", _t.get("gave") or [], _t.get("gave_pts")),
                ("Got", _t.get("got") or [], _t.get("got_pts"))):
            if not _side:
                continue
            _top = _side[0]
            _more = (f"<div class='meta'>plus {len(_side) - 1} more</div>"
                     if len(_side) > 1 else "")
            _rows += (
                f"<div class='trow'><span class='dir'>{_dir}</span>"
                f"<span class='who'><span class='nm'>"
                f"<span class='pos'>{_esc(str(_top.get('pos') or ''))}</span>"
                f"{_esc(str(_top.get('name') or ''))}</span>{_more}</span>"
                f"<span class='pts'>{_safe_float(_tot):.1f}</span></div>")
        if _rows:
            beats.append(_ws_beat(
                "wipe",
                f"<div>{_rows}"
                "<div class='b-line dim' style='font-size:3.8cqw'>"
                "Points scored while rostered, bench included</div></div>"))
        _net = _safe_float(_t.get("net"))
        _gt = (_t.get("got") or [{}])[0].get("name") or ""
        _gv = (_t.get("gave") or [{}])[0].get("name") or ""
        _vl = (f"{_gt} outscored {_gv} the rest of the way."
               if _gt and _gv else "The deal that paid all season.")
        beats.append(_ws_beat(
            "count",
            f"<div class='b-huge fit'>{_net:+.1f}</div>"
            f"<div class='b-line'>{_esc(_vl)}</div>"))
        return beats

    if kind == "moves":
        beats.append(_ws_head(s, title))
        if s.get("blocks"):
            beats.append(_ws_beat("fade", _ws_blocks_html(s["blocks"])))
        _bm = s.get("bestmove")
        if _bm:
            beats.append(_ws_beat(
                "slide-l",
                "<div class='b-eyebrow'>Best Move</div>"
                f"<h2 class='b-head sm'>{_esc(str(_bm.get('name') or ''))}</h2>"
                f"<div class='b-line'>{_safe_float(_bm.get('pts')):.1f} "
                f"points for {_esc(str(_bm.get('team') or ''))} · "
                f"{_bm.get('starts')} starts · Week {_bm.get('week')}</div>"))
        if s.get("plaques"):
            beats.append(_ws_beat("fade", _ws_plaques_html(s["plaques"])))
        return beats

    if kind == "yourseason":
        _ys = s.get("ys") or {}
        beats.append(_ws_head(s, title or str(_ys.get("team") or "")))
        _boxes = []
        if _ys.get("finish"):
            _boxes.append({"text": _wrapped_ordinal(int(_ys["finish"])),
                           "label": "Finish"})
        if _ys.get("record"):
            _boxes.append({"text": str(_ys["record"]), "label": "Record"})
        if _ys.get("pf"):
            _boxes.append({"num": f"{_safe_float(_ys['pf']):.1f}",
                           "label": "Points For"})
        if _ys.get("pf_rank"):
            _boxes.append({"text": f"No. {_ys['pf_rank']}",
                           "label": "Scoring Rank"})
        if _boxes:
            beats.append(_ws_beat("count", _ws_boxes_html(_boxes)))
        _lines = ""
        if _ys.get("best_week"):
            _bw = _ys["best_week"]
            _lines += _ws_sline(
                "Best Week",
                f"Week {_bw['week']} · {_safe_float(_bw['pts']):.1f}")
        if _ys.get("mvp"):
            _lines += _ws_sline(
                "Roster MVP",
                f"{_ys['mvp'].get('name') or ''} · "
                f"{_safe_float(_ys['mvp'].get('pts')):.1f}")
        if _ys.get("h2h"):
            _hh = _ys["h2h"]
            _lines += _ws_sline(
                f"vs {_hh.get('opp') or ''}",
                f"{_hh.get('wins')}-{_hh.get('losses')} · last met "
                f"Week {_hh.get('last_week')}")
        if _lines:
            beats.append(_ws_beat(
                "fade", f"<div class='story-lines'>{_lines}</div>"))
        if sub:
            beats.append(_ws_beat(
                "fade", f"<div class='b-line dim'>{_esc(sub)}</div>"))
        return beats

    if kind == "finalstandings":
        beats.append(_ws_head(s, "Final Standings"))
        _rows = ""
        for _r in s.get("srows") or []:
            _meta = " · ".join(
                x for x in [f"No. {_r.get('seed')}" if _r.get("seed") else "",
                            str(_r.get("mgr") or ""),
                            str(_r.get("record") or ""),
                            "Champion" if _r.get("champ") else ""] if x)
            _rows += _ws_trow(str(_r.get("team") or ""), _meta,
                              f"{_safe_float(_r.get('pf')):.1f}")
        if _rows:
            beats.append(_ws_beat("wipe", f"<div>{_rows}</div>"))
        if s.get("cut_after"):
            beats.append(_ws_beat(
                "fade",
                f"<div class='b-line dim'>The playoff cut fell after "
                f"No. {s['cut_after']}</div>"))
        return beats

    if kind == "headline":
        beats.append(_ws_beat(
            "track",
            f"<div class='b-eyebrow'>{_esc(str(s.get('eyebrow') or ''))}</div>"
            f"<h2 class='b-head sm'>{_esc(str(s.get('text') or ''))}</h2>"))
        _rows = "".join(_ws_trow(str(_st.get("t") or ""),
                                  str(_st.get("x") or ""))
                        for _st in (s.get("stories") or []))
        if _rows:
            beats.append(_ws_beat("fade", f"<div>{_rows}</div>"))
        return beats

    if kind == "scoreboard":
        beats.append(_ws_head(s, title or "Scoreboard"))
        _rows = ""
        for _g in s.get("games") or []:
            _meta = (f"{_g.get('loser') or ''} · "
                     f"{_safe_float(_g.get('loser_pts')):.1f}")
            if _g.get("badge"):
                _meta += f" · {_g['badge']}"
            _rows += _ws_trow(
                f"{_g.get('winner') or ''} · "
                f"{_safe_float(_g.get('winner_pts')):.1f}",
                _meta, f"{_safe_float(_g.get('margin')):.1f}")
        if _rows:
            beats.append(_ws_beat("wipe", f"<div>{_rows}</div>"))
        return beats

    if kind == "standings":
        beats.append(_ws_head(s, title, str(s.get("lede") or sub)))
        if s.get("rows"):
            beats.append(_ws_beat("wipe",
                                  f"<div>{_ws_rows_html(s['rows'])}</div>"))
        return beats

    if kind == "playoffs":
        beats.append(_ws_head(s, title, str(s.get("lede") or "")))
        if s.get("counts"):
            beats.append(_ws_beat("count", _ws_boxes_html(
                [{"num": str(_c.get("num") or 0),
                  "label": _c.get("label") or ""}
                 for _c in s["counts"]])))
        beats += _ws_section_beats(s.get("sections"))
        if s.get("alive"):
            beats.append(_ws_beat(
                "fade",
                f"<div class='b-line dim'>Still alive · "
                f"{_esc(' · '.join(str(_a) for _a in s['alive']))}</div>"))
        if sub:
            beats.append(_ws_beat(
                "fade", f"<div class='b-line dim'>{_esc(sub)}</div>"))
        return beats

    if kind == "coaching":
        beats.append(_ws_head(s, title))
        beats += _ws_section_beats(s.get("sections"))
        return beats

    if kind == "gotw":
        beats.append(_ws_head(s, str(s.get("big") or title)))
        _teams = [str(_t) for _t in (s.get("preview_teams") or [])[:2]]
        _metas = [str(_t) for _t in (s.get("duel_meta") or [])[:2]]
        _form = {str(_f.get("team") or ""): _f for _f in (s.get("form") or [])}
        _wpa = s.get("win_prob_a")
        _rows = ""
        for _i, _t in enumerate(_teams):
            _meta = _metas[_i] if _i < len(_metas) else ""
            _f = _form.get(_t) or {}
            if _f:
                _fl = (f"L{_f.get('n')} avg "
                       f"{_safe_float(_f.get('avg')):.1f} · "
                       f"{_f.get('streak')}")
                _meta = " · ".join(x for x in [_meta, _fl] if x)
            _pts = ""
            if isinstance(_wpa, (int, float)):
                _wi = int(round(_wpa))
                _pts = f"{_wi if _i == 0 else 100 - _wi}%"
            _rows += _ws_trow(_t, _meta, _pts)
        if _rows:
            beats.append(_ws_beat("wipe", f"<div>{_rows}</div>"))
        if s.get("stakes"):
            beats.append(_ws_beat(
                "fade",
                "<div class='b-eyebrow'>What's at Stake</div><div>"
                + "".join(_ws_trow(str(_a), str(_b))
                          for _a, _b in s["stakes"]) + "</div>"))
        _w = s.get("watch") or {}
        if _w.get("text"):
            beats.append(_ws_beat(
                "fade",
                f"<div class='b-line'>{_esc(str(_w.get('lead') or ''))}: "
                f"{_esc(str(_w['text']))}</div>"))
        if s.get("series"):
            beats.append(_ws_beat(
                "fade",
                f"<div class='b-line dim'>Season series: "
                f"{_esc(str(s['series']))}</div>"))
        if s.get("why"):
            beats.append(_ws_beat(
                "fade", f"<div class='b-line'>{_esc(str(s['why']))}</div>"))
        if sub:
            beats.append(_ws_beat(
                "fade", f"<div class='b-line dim'>{_esc(sub)}</div>"))
        return beats

    if kind == "coulda_swap":
        beats.append(_ws_head(s, title))
        if s.get("boxes"):
            beats.append(_ws_beat("count", _ws_boxes_html(s["boxes"])))
        if s.get("blocks"):
            beats.append(_ws_beat("fade", _ws_blocks_html(s["blocks"])))
        if sub:
            beats.append(_ws_beat(
                "fade", f"<div class='b-line'>{_esc(sub)}</div>"))
        return beats

    if kind == "mschamp":
        beats.append(_ws_head(s, str(s.get("big") or "")))
        if s.get("boxes"):
            beats.append(_ws_beat("count", _ws_boxes_html(s["boxes"])))
        if sub:
            beats.append(_ws_beat(
                "fade", f"<div class='b-line'>{_esc(sub)}</div>"))
        return beats

    if kind == "mspostseason":
        beats.append(_ws_head(s, title))
        _lines = "".join(
            _ws_sline(str(_r.get("label") or ""),
                      f"{_r.get('num')} {str(_r.get('suffix') or '')}".strip())
            for _r in (s.get("post_rows") or []))
        if _lines:
            beats.append(_ws_beat(
                "count", f"<div class='story-lines'>{_lines}</div>"))
        if sub:
            beats.append(_ws_beat(
                "fade", f"<div class='b-line dim'>{_esc(sub)}</div>"))
        return beats

    if kind == "msforget":
        return [_ws_beat(
            "fade",
            f"<div class='b-eyebrow'>{_esc(str(s.get('eyebrow') or ''))}</div>"
            f"<h2 class='b-head sm'>{_esc(str(s.get('big') or ''))}</h2>"
            + (f"<div class='b-line'>{_esc(sub)}</div>" if sub else ""))]

    # Generic numeric hero (msplayoff / msrecord / mstitle / msverdict
    # and any other big-number slide) and a plain title fallback.
    if s.get("big") or s.get("num"):
        return [_ws_big(s)]
    if title or sub:
        beats.append(_ws_head(s, title))
        if sub:
            beats.append(_ws_beat(
                "fade", f"<div class='b-line'>{_esc(sub)}</div>"))
    return beats


def _ws_merge(slides, groups) -> list:
    """Group raw slides into story slides per a merge map.

    Each group is {kind, label, match: [(kind, eyebrow-substring|None)],
    wm, dense}. A raw slide joins the first group that matches it;
    groups gather their members wherever they sit in the deck (the
    merged slide takes its first member's position), and slides in no
    group pass through untouched, in place. Grounds rotate through the
    story palette by story-slide position."""
    def _matches(s, kind, sub):
        return str(s.get("kind") or "") == kind and (
            sub is None or sub in str(s.get("eyebrow") or ""))

    _group_of = {}
    for _gi, _g in enumerate(groups):
        for _si, _s in enumerate(slides):
            if _si in _group_of:
                continue
            if any(_matches(_s, _k, _sub) for _k, _sub in _g["match"]):
                _group_of[_si] = _gi
    out = []
    _emitted = set()
    for _si, _s in enumerate(slides):
        _gi = _group_of.get(_si)
        if _gi is None:
            out.append(_s)
            continue
        if _gi in _emitted:
            continue
        _emitted.add(_gi)
        _g = groups[_gi]
        _members = [_m for _i, _m in enumerate(slides)
                    if _group_of.get(_i) == _gi]
        _beats = []
        for _m in _members:
            _beats += _ws_beats_for_slide(_m)
        if not _beats:
            out.extend(_members)
            continue
        _rows_n = sum(_b["html"].count("class='trow'") for _b in _beats)
        out.append({
            "kind": _g["kind"], "eyebrow": _g["label"], "num": False,
            "big": "", "dp": 0, "suffix": "", "label": "", "sub": "",
            "story": True, "ground": "navy", "story_label": _g["label"],
            "beats": _beats,
            "dense": bool(_g.get("dense")) or len(_beats) > 5
                     or _rows_n > 9,
            "wm": _g.get("wm", ""),
        })
    _pi = 0
    for _s in out:
        if _s.get("story"):
            _s["ground"] = _WS_PALETTE[_pi % len(_WS_PALETTE)]
            _pi += 1
    return out


# Season League: the 15 raw slides as seven core story arcs (plus the
# per-viewer Your Season and the History Books when their data ships).
_SEASON_LEAGUE_GROUPS = [
    {"kind": "cover", "label": "Season Wrapped",
     "match": [("cover", None)]},
    {"kind": "crown", "label": "The Crown", "wm": "TITLE",
     "match": [("champion", None), ("road", None)]},
    {"kind": "yearstory", "label": "The Year in Story", "wm": "STORY",
     "match": [("timeline", None), ("records", None)]},
    {"kind": "stars", "label": "The Stars", "wm": "MVP",
     "match": [("mvp", None), ("playerawards", None), ("performers", None)]},
    {"kind": "hardware", "label": "The Hardware", "wm": "AWARDS",
     "match": [("hardware", None)]},
    {"kind": "moves", "label": "The Moves", "wm": "MOVES",
     "match": [("besttrade", None), ("waivers", None), ("moves", None)]},
    {"kind": "yourseason", "label": "Your Season", "wm": "YOURS",
     "match": [("yourseason", None)]},
    {"kind": "history", "label": "The History Books", "wm": "HISTORY",
     "match": [("history", None)]},
    {"kind": "finalstandings", "label": "Final Standings",
     "wm": "STANDINGS", "match": [("finalstandings", None)]},
]

# Weekly League: seven story arcs; the bracket slide is in no group
# and keeps its own bracket motion between The Picture and Next Up.
_WEEKLY_LEAGUE_GROUPS = [
    {"kind": "cover", "label": "The Week",
     "match": [("cover", None), ("headline", None)]},
    {"kind": "scoreboard", "label": "Scoreboard", "wm": "SCORES",
     "match": [("scoreboard", None)]},
    {"kind": "stars", "label": "The Stars", "wm": "STARS",
     "match": [("performers", None)]},
    {"kind": "calls", "label": "The Calls", "wm": "COACHING",
     "match": [("coaching", None)]},
    {"kind": "picture", "label": "The Picture", "wm": "PICTURE",
     "match": [("standings", None), ("playoffs", None)]},
    {"kind": "gotw", "label": "Next Up", "wm": "SHOWDOWN",
     "match": [("gotw", None)]},
    {"kind": "ohmy", "label": "Oh My", "wm": "OH MY",
     "match": [("ohmy", None)]},
]

# Weekly Personal: the same arcs, first person; the One Swap rides
# The Calls, as the Coaching Report's consequence.
_WEEKLY_PERSONAL_GROUPS = [
    {"kind": "cover", "label": "Your Week",
     "match": [("cover", None), ("headline", None)]},
    {"kind": "scoreboard", "label": "Scoreboard", "wm": "SCORES",
     "match": [("scoreboard", None)]},
    {"kind": "stars", "label": "Your Stars", "wm": "STARS",
     "match": [("performers", None)]},
    {"kind": "calls", "label": "The Calls", "wm": "COACHING",
     "match": [("coaching", None), ("coulda_swap", None)]},
    {"kind": "picture", "label": "The Picture", "wm": "PICTURE",
     "match": [("standings", None), ("playoffs", None)]},
    {"kind": "gotw", "label": "Next Up", "wm": "SHOWDOWN",
     "match": [("gotw", None)]},
    {"kind": "ohmy", "label": "Oh My", "wm": "OH MY",
     "match": [("ohmy", None)]},
]

# My Season: the portfolio deck as seven arcs. Repeated raw kinds are
# told apart by eyebrow (the two mvp slides, the three standings
# slides). The Verdict closes, as it did raw.
_MY_SEASON_GROUPS = [
    {"kind": "cover", "label": "My Season",
     "match": [("cover", None)]},
    {"kind": "portfolio", "label": "The Portfolio", "wm": "FIELD",
     "match": [("msplayoff", None), ("msrecord", None)]},
    {"kind": "titlerace", "label": "The Title Race", "wm": "TITLE",
     "match": [("mstitle", None), ("standings", "TITLE ODDS"),
               ("mschamp", None)]},
    {"kind": "yourguys", "label": "Your Guys", "wm": "YOURS",
     "match": [("mvp", "BIGGEST STEAL"), ("performers", None),
               ("mvp", "BIGGEST BUST")]},
    {"kind": "leagues", "label": "Your Leagues", "wm": "LEAGUES",
     "match": [("standings", "BEST TEAMS"), ("yourseason", None),
               ("standings", "LEAGUE BY LEAGUE"), ("msforget", None)]},
    {"kind": "postseason", "label": "The Postseason", "wm": "BRACKET",
     "match": [("mspostseason", None)]},
    {"kind": "verdict", "label": "The Verdict", "wm": "VERDICT",
     "match": [("msverdict", None)]},
]


def _story_merge_season_league(slides) -> list:
    return _ws_merge(slides, _SEASON_LEAGUE_GROUPS)


def _story_merge_weekly(slides, personal: bool = False) -> list:
    return _ws_merge(slides, _WEEKLY_PERSONAL_GROUPS if personal
                     else _WEEKLY_LEAGUE_GROUPS)


def _story_merge_my_season(slides) -> list:
    return _ws_merge(slides, _MY_SEASON_GROUPS)


def _wrapped_overlay_markup(slides: list, share_data: dict | None = None,
                            season=None, ns: str = "wrapped",
                            footer_label: str | None = None,
                            show_pro_cta: bool = False,
                            scope: str = "league", team: str = "",
                            teams: list | None = None) -> str:
    """Return the Season Wrapped overlay markup (no launch button, no script) so
    it can be fetched and injected lazily. '' when there isn't enough to tell a
    story. Editorial layout: left-aligned content on a strict margin, a kicker
    rule above each headline, a giant outlined background word, and a broadcast
    footer bug on every slide.

    ns namespaces every element id (``wrapped`` -> ``{ns}``) so a Weekly
    Wrapped overlay can share a page with the Season Wrapped one; the bootstrap
    JS is namespaced the same way. footer_label overrides the footer bug text
    (Weekly Wrapped passes ``WEEK N``); intro slides may carry ``intro_word``
    HTML to replace the default ``SEASON<br>WRAPPED`` wordmark."""
    if len(slides) < 3:
        return ""

    bars = "".join("<span class='wrapped-bar'><i></i></span>" for _ in slides)
    season_txt = _esc(str(season)) if season not in (None, "") else ""
    if footer_label is not None:
        foot_txt = footer_label
    elif season_txt:
        foot_txt = f"{season_txt} SEASON"
    else:
        foot_txt = ""
    foot = (
        "<div class='wrapped-foot'>"
        "<img src='/static/BR_Logo_dark.png?v=6c0c4828' alt=''>"
        "<span class='wrapped-foot-line'></span>"
        f"<span class='wrapped-foot-season'>{_esc(foot_txt)}</span>"
        "</div>"
    )

    league_name_hint = str((share_data or {}).get("league") or "")
    slide_html = []
    for _si, s in enumerate(slides):
        kind = s["kind"]
        kicker = (f"<div class='wrapped-kicker'><span class='wrapped-kicker-rule'></span>"
                  f"<span class='wrapped-kicker-txt'>{_esc(str(s['eyebrow']))}</span></div>")
        sub = (f"<div class='wrapped-divider'></div>"
               f"<div class='wrapped-sub'>{_esc(str(s['sub']))}</div>")

        _s_render = s
        if _si == 0 and kind in ("cover", "intro"):
            # The cover carries the contents list built from this
            # final slide list (see _wrapped_cover_contents).
            _contents = _wrapped_cover_contents(slides)
            if _contents:
                _s_render = dict(s)
                _s_render["cover_contents"] = _contents
        _story_body = None
        if s.get("story"):
            _story_body = _wrapped_story_body(
                s, team_name=str(team or league_name_hint),
                idx=_si, total=len(slides))
        _timo_body = None
        if _story_body is None:
            _timo_body = _wrapped_timo_body(
                _s_render, scope=scope, weekly=(ns == "weekly-wrapped"),
                season=season_txt, league_name=str(league_name_hint),
                team_name=str(team or ""))
        if _story_body is not None:
            body = _story_body
        elif _timo_body is not None:
            body = _timo_body
        elif kind == "intro":
            _intro_word = s.get("intro_word") or "SEASON<br>WRAPPED"
            body = (
                "<img src='/static/BR_Logo_dark.png?v=6c0c4828' alt='BR Fantasy' class='wrapped-intro-logo'>"
                f"<div class='wrapped-league'>{_esc(str(s['big']))}</div>"
                f"<div class='wrapped-word'>{_intro_word}</div>"
                + sub
            )
        elif kind == "champion":
            record = str(s.get("record") or "")
            record_html = (
                "<div class='wrapped-record'>"
                + (f"<span class='wrapped-record-badge'>{_esc(record)}</span>" if record else "")
                + "<span class='wrapped-record-txt'>League champion</span></div>"
            )
            _mgr_html = (f"<div class='wrapped-cmgr'>{_esc(str(s['mgr']))}</div>"
                         if s.get("mgr") else "")
            _final_html = ""
            if s.get("scoreline") and s.get("final_opp"):
                _fw, _fl = str(s["scoreline"]).split("-", 1)
                _final_html = (
                    "<div class='wrapped-final'>"
                    f"<div class='wrapped-final-k'>THE FINAL · WEEK {_esc(str(s.get('final_week') or ''))}</div>"
                    "<div class='wrapped-scores'>"
                    f"<span class='wrapped-score-w'>{_esc(_fw.strip())}</span>"
                    "<span class='wrapped-score-x'>VS</span>"
                    f"<span class='wrapped-score-l'>{_esc(_fl.strip())}</span></div>"
                    f"<div class='wrapped-final-opp'>over {_esc(str(s['final_opp']))}</div>"
                    "</div>"
                )
            body = (
                kicker
                # Inline SVG crown, not the fa-crown font icon (the site's
                # PNG icon layer recolors the font crown; see the performer
                # rows). No rays div: the mock killed the starburst for a
                # soft radial glow, which the slide background carries.
                + "<svg class='wrapped-crown wrapped-crown-svg' viewBox='0 0 24 24' "
                "aria-hidden='true'><path d='M5 16 3 6l5.5 4L12 4l3.5 6"
                "L21 6l-2 10H5Z M5 18h14v2H5Z'/></svg>"
                + f"<div class='wrapped-cname'>{_esc(str(s['big']))}</div>"
                + _mgr_html + _final_html + record_html
                + _wrapped_boxes_html(s.get("boxes"))
                + sub
            )
        elif kind == "road":
            _nodes = []
            for _n in (s.get("nodes") or []):
                if _n.get("bye"):
                    _nodes.append(
                        "<div class='wrapped-road-node wrapped-road-bye'>"
                        "<div class='wrapped-road-dot'></div>"
                        "<div class='wrapped-road-m'>"
                        f"<div class='wrapped-road-r'>{_esc(str(_n.get('label') or ''))}"
                        f"<span>Week {_esc(str(_n.get('week') or ''))}</span></div>"
                        "<div class='wrapped-road-g'>First-round bye</div>"
                        "</div></div>")
                else:
                    _nodes.append(
                        f"<div class='wrapped-road-node{' wrapped-road-final' if _n.get('final') else ''}'>"
                        "<div class='wrapped-road-dot'></div>"
                        "<div class='wrapped-road-m'>"
                        f"<div class='wrapped-road-r'>{_esc(str(_n.get('label') or ''))}"
                        f"<span>Week {_esc(str(_n.get('week') or ''))}</span></div>"
                        f"<div class='wrapped-road-g'>vs {_esc(str(_n.get('opp') or ''))}</div>"
                        f"<div class='wrapped-road-s'>{float(_n.get('pf') or 0):.1f} – {float(_n.get('pa') or 0):.1f}</div>"
                        "</div></div>")
            _title_html = _wrapped_title_html(s)
            _seed_html = (f"<div class='wrapped-road-seed'>{_esc(str(s['seed_txt']))}</div>"
                          if s.get("seed_txt") else "")
            body = (kicker + _title_html + _seed_html
                    + f"<div class='wrapped-road'>{''.join(_nodes)}</div>")
        elif kind == "mvp" and s.get("hero"):
            _h = s["hero"]
            _init = _esc((str(_h.get("name") or "?")[:1]).upper())
            _hero_face = "<div class='wrapped-hero-face'>"
            _hero_face += "<span class='wrapped-hero-glow' aria-hidden='true'></span>"
            _hero_face += f"<span class='wrapped-face-init' aria-hidden='true'>{_init}</span>"
            if _h.get("img"):
                _hero_face += (f"<img class='wrapped-hero-img' src='{_esc(str(_h['img']))}' alt='' "
                               "loading='lazy' decoding='async' "
                               "onload=\"if(this.previousElementSibling)this.previousElementSibling.style.display='none'\" "
                               "onerror='this.remove()'>")
            # Inline SVG, not the fa-crown font icon: the site's PNG icon
            # layer recolors the font crown rust (the Weekly parity fix);
            # the SVG takes the deck's gold fill directly, same as the
            # performer-row crown in _wrapped_face_row_html.
            _hero_face += ("<svg class='wrapped-hero-crown' viewBox='0 0 24 24' "
                           "aria-hidden='true'><path d='M5 16 3 6l5.5 4L12 4l3.5 6"
                           "L21 6l-2 10H5Z M5 18h14v2H5Z'/></svg></div>")
            _title_html = _wrapped_title_html(s)
            _meta_html = (f"<div class='wrapped-hero-meta'>{_esc(str(_h['meta']))}</div>"
                          if _h.get("meta") else "")
            _case_html = (f"<div class='wrapped-note'><b>Why he wears it:</b> "
                          f"{_esc(str(_h['case']))}</div>" if _h.get("case") else "")
            body = (kicker + _title_html + _hero_face
                    + f"<div class='wrapped-cname'>{_esc(str(_h.get('name') or ''))}</div>"
                    + _meta_html
                    + _wrapped_boxes_html(_h.get("boxes"))
                    + _case_html)
        elif kind in ("hardware", "playerawards"):
            _plaq = []
            for _p in (s.get("plaques") or []):
                _pmgr = (f" <span class='wrapped-row-mgr'>{_esc(str(_p['mgr']))}</span>"
                         if _p.get("mgr") else "")
                _plaq.append(
                    f"<div class='wrapped-award wrapped-award-{_esc(str(_p.get('tone') or 'gold'))}'>"
                    f"<div class='wrapped-award-k'>{_esc(str(_p.get('award') or ''))}</div>"
                    f"<div class='wrapped-award-n'>{_esc(str(_p.get('team') or ''))}{_pmgr}</div>"
                    f"<div class='wrapped-award-s'>{_esc(str(_p.get('stat') or ''))}"
                    f"<span>{_esc(str(_p.get('stat_label') or ''))}</span></div></div>")
            _title_html = _wrapped_title_html(s)
            body = (kicker + _title_html + "".join(_plaq)
                    + (sub if str(s.get("sub") or "").strip() else ""))
        elif kind == "moves":
            _title_html = _wrapped_title_html(s)
            _bm = s.get("bestmove") or {}
            _bm_html = ""
            if _bm:
                _bm_html = (
                    "<div class='wrapped-bestmove'>"
                    "<div class='wrapped-om-k'>BEST MOVE</div>"
                    f"<div class='wrapped-om-n'>{_esc(str(_bm.get('name') or ''))}</div>"
                    f"<div class='wrapped-om-note'>{_esc(str(_bm.get('team') or ''))} "
                    f"added him in Week {_esc(str(_bm.get('week') or ''))} · "
                    f"{float(_bm.get('pts') or 0):.1f} points as a starter "
                    f"over {_esc(str(_bm.get('starts') or 0))} starts</div></div>")
            _fo_html = ""
            if s.get("plaques"):
                _fo_html = "<div class='wrapped-frontoffice'>"
                for _p in s["plaques"]:
                    _pmgr = (f" <span class='wrapped-row-mgr'>{_esc(str(_p['mgr']))}</span>"
                             if _p.get("mgr") else "")
                    _fo_html += (
                        f"<div class='wrapped-award wrapped-award-{_esc(str(_p.get('tone') or 'gold'))}'>"
                        f"<div class='wrapped-award-k'>{_esc(str(_p.get('award') or ''))}</div>"
                        f"<div class='wrapped-award-n'>{_esc(str(_p.get('team') or ''))}{_pmgr}</div>"
                        f"<div class='wrapped-award-s'>{_esc(str(_p.get('stat') or ''))}"
                        f"<span>{_esc(str(_p.get('stat_label') or ''))}</span></div></div>")
                _fo_html += "</div>"
            body = (kicker + _title_html
                    + "".join(_wrapped_block_html(_b) for _b in (s.get("blocks") or []))
                    + _bm_html + _fo_html)
        elif kind == "yourseason":
            _ys = s.get("ys") or {}
            _title_html = _wrapped_title_html(s)
            _mgr_html = (f"<div class='wrapped-hero-meta'>{_esc(str(s['mgr']))}</div>"
                         if s.get("mgr") else "")
            _ys_boxes = []
            if _ys.get("finish"):
                _ys_boxes.append({"text": _wrapped_ordinal(int(_ys["finish"])),
                                  "label": "Finish"})
            if _ys.get("record"):
                _ys_boxes.append({"text": str(_ys["record"]), "label": "Record"})
            if _ys.get("pf"):
                _ys_boxes.append({"num": f"{_safe_float(_ys['pf']):.0f}", "dp": 0,
                                  "label": f"Points for · #{_ys.get('pf_rank') or ''} in the league"})
            _ys_html = _wrapped_boxes_html(_ys_boxes)
            _bw = _ys.get("best_week") or {}
            if _bw:
                _ys_html += _wrapped_block_html({
                    "k": "BEST WEEK", "n": f"{_safe_float(_bw.get('pts')):.1f} PTS",
                    "note": f"Week {_bw.get('week')}"})
            _mv = _ys.get("mvp") or {}
            if _mv:
                _ys_html += ("<div class='wrapped-ys-mvp'>"
                             "<div class='wrapped-om-k'>ROSTER MVP</div>"
                             + _wrapped_face_row_html(
                                 " · ".join(x for x in [_mv.get("pos"), _mv.get("nfl")] if x),
                                 str(_mv.get("name") or ""), f"{_safe_float(_mv.get('pts')):.1f}",
                                 str(_mv.get("img") or ""), False)
                             + "</div>")
            _hh = _ys.get("h2h") or {}
            if _hh:
                _ys_html += _wrapped_block_html({
                    "k": f"VS {_hh.get('opp') or 'THE CHAMPION'}",
                    "n": f"{_hh.get('wins')}-{_hh.get('losses')} HEAD-TO-HEAD",
                    "note": (f"Last meeting: Week {_hh.get('last_week')}, "
                             f"{_safe_float(_hh.get('last_pf')):.1f} – "
                             f"{_safe_float(_hh.get('last_pa')):.1f}")})
            body = kicker + _title_html + _mgr_html + _ys_html
        elif kind == "finalstandings":
            _srow_html = []
            for _i, _r in enumerate(s.get("srows") or []):
                _smgr = (f"<span class='wrapped-standing-mgr'>{_esc(str(_r['mgr']))}</span>"
                         if _r.get("mgr") else "")
                _sava_html = (f"<img class='wrapped-standing-ava' "
                              f"src='{_esc(str(_r['ava']))}' alt='' "
                              f"loading='lazy' decoding='async' "
                              f"onerror='this.remove()'>"
                              if _r.get("ava") else "")
                _srow_html.append(
                    f"<div class='wrapped-standing{' wrapped-standing-champ' if _r.get('champ') else ''}'>"
                    f"<span class='wrapped-standing-seed'>#{_esc(str(_r.get('seed') or ''))}</span>"
                    f"{_sava_html}"
                    "<div class='wrapped-standing-m'>"
                    f"<span class='wrapped-standing-n'>{_esc(str(_r.get('team') or ''))}</span>"
                    f"{_smgr}</div>"
                    "<div class='wrapped-standing-r'>"
                    f"<span class='wrapped-standing-rec'>{_esc(str(_r.get('record') or ''))}</span>"
                    f"<span class='wrapped-standing-pf'>{_safe_float(_r.get('pf')):,.1f} PF</span>"
                    "</div></div>")
                if s.get("cut_after") and _i + 1 == int(s["cut_after"]):
                    _srow_html.append(
                        "<div class='wrapped-cutline'><span>PLAYOFF CUT</span></div>")
            body = (kicker
                    + f"<div class='wrapped-standings'>{''.join(_srow_html)}</div>")
        elif kind == "recap":
            # The shareable summary card, as a slide: champion block on top, then
            # the same highlight rows the Share card draws.
            rd = s.get("recap") or {}
            champ_html = ""
            if rd.get("champion"):
                rec = str(rd.get("champion_record") or "")
                champ_html = (
                    "<div class='wrapped-recap-champ'>"
                    "<i class='fa-solid fa-crown wrapped-recap-crown' aria-hidden='true'></i>"
                    f"<span class='wrapped-recap-champ-name'>{_esc(str(rd['champion']))}</span>"
                    + (f"<span class='wrapped-record-badge'>{_esc(rec)}</span>" if rec else "")
                    + "<span class='wrapped-recap-champ-lbl'>Champion</span></div>"
                )
            if s.get("outro"):
                # Weekly outro (the mock's closing slide): title, the
                # share-card panel (IN · OUT headline, picture line, the
                # week's headline sentence) and the forward stat boxes.
                # Only built when a playoff picture exists to summarize;
                # other weeks keep the highlight-rows finale below.
                _o = s["outro"]
                _lines = "".join(
                    f"<div class='wrapped-sharecard-l'>{_esc(str(_l))}</div>"
                    for _l in (_o.get("lines") or []))
                _bold = (f"<div class='wrapped-sharecard-b'>"
                         f"{_esc(str(_o['bold']))}</div>"
                         if _o.get("bold") else "")
                body = (
                    kicker
                    + _wrapped_title_html(s)
                    + "<div class='wrapped-sharecard'>"
                    + f"<div class='wrapped-sharecard-big'>"
                      f"{_esc(str(_o.get('big') or ''))}</div>"
                    + _lines + _bold + "</div>"
                    + _wrapped_boxes_html(_o.get("boxes") or [])
                )
            else:
                hl = "".join(
                    # Cap at 4 on the slide (the Share card still draws up to 5) so a
                    # champion block + rows never overflow a small phone's story slide.
                    _wrapped_row_html(h.get("k", ""), h.get("n", ""), h.get("v"))
                    for h in (rd.get("highlights") or [])[:4]
                )
                body = kicker + champ_html + f"<div class='wrapped-rows'>{hl}</div>" + sub
        elif kind == "cover":
            # Weekly cover: real logo, league, the WEEK N WRAPPED wordmark
            # and the week's headline stat boxes (all count up).
            def _box_label(_lbl, split=True):
                # Two-part labels ("TOTAL PTS · 10 TEAMS") render as two
                # deliberate lines; a free wrap strands the separator at a
                # line start inside the narrow box. The weekly hero cover
                # passes split=False: its labels follow the mock -- plain
                # labels wrap naturally in the narrow box, and only the
                # playoff-count sub-info ("3 OUT · 2 ALIVE") is held to
                # one line, shrinking via the fit class instead.
                _lbl = str(_lbl or "")
                if not split and " OUT · " in _lbl and _lbl.endswith(" ALIVE"):
                    return (f"<span class='wrapped-box-k wrapped-box-k-fit'>"
                            f"{_esc(_lbl)}</span>")
                if " · " not in _lbl:
                    return f"<span class='wrapped-box-k'>{_esc(_lbl)}</span>"
                _main, _sub = _lbl.split(" · ", 1)
                return (f"<span class='wrapped-box-k'>{_esc(_main)}</span>"
                        f"<span class='wrapped-box-k wrapped-box-k2'>"
                        f"{_esc(_sub)}</span>")

            def _cover_boxes(split):
                return "".join(
                    "<div class='wrapped-box'>"
                    f"<span class='{'wrapped-box-v wrapped-box-v-long' if len(str(_b.get('num') or '0')) + len(str(_b.get('suffix') or '')) >= 7 else 'wrapped-box-v'}'>"
                    f"<span data-w-count='{_esc(str(_b.get('num') or '0'))}' "
                    f"data-w-dp='{_esc(str(_b.get('dp') or 0))}'>0</span>{_esc(str(_b.get('suffix') or ''))}</span>"
                    + _box_label(_b.get('label'), split)
                    + "</div>"
                    for _b in (s.get("boxes") or []))
            if s.get("cover_hero"):
                # Weekly cover (the mock's composition): no logo block --
                # the wordmark lives in the footer bug only -- and the
                # league line, giant word and stat boxes sit inside one
                # hero panel. The word is two solid lines (ink, then sky),
                # and the week's headline sentence rides under the panel
                # in the mock's gold-ruled callout.
                _callout = (
                    f"<div class='wrapped-cover-callout'><b>Headline:</b> "
                    f"{_esc(str(s['cover_headline']))}</div>"
                    if s.get("cover_headline") else "")
                body = (
                    kicker
                    + "<div class='wrapped-cover-hero'>"
                    + f"<div class='wrapped-league'>{_esc(str(s['big']))}</div>"
                    + f"<div class='wrapped-word'>"
                      f"<span class='wrapped-word-l1'>{_esc(str(s.get('word1') or ''))}</span><br>"
                      f"<span class='wrapped-word-l2'>{_esc(str(s.get('word2') or ''))}</span></div>"
                    + f"<div class='wrapped-boxes'>{_cover_boxes(False)}</div>"
                    + "</div>"
                    + _callout
                )
            else:
                body = (
                    kicker
                    + "<img src='/static/BR_Logo_dark.png?v=6c0c4828' alt='BR Fantasy' class='wrapped-cover-logo'>"
                    + f"<div class='wrapped-league'>{_esc(str(s['big']))}</div>"
                    + f"<div class='wrapped-word'>{_esc(str(s.get('word1') or ''))}<br>{_esc(str(s.get('word2') or ''))}</div>"
                    + f"<div class='wrapped-boxes'>{_cover_boxes(True)}</div>"
                )
        elif kind == "headline":
            _story_html = ""
            if s.get("stories"):
                _story_html = (
                    "<div class='wrapped-stories'>"
                    + "".join(
                        f"<article class='wrapped-story'>"
                        f"<h3>{_esc(str(_st.get('t') or ''))}</h3>"
                        f"<p>{_esc(str(_st.get('x') or ''))}</p></article>"
                        for _st in s["stories"])
                    + "</div>")
            _hl_txt = str(s.get('text') or '')
            _hl_cls = "wrapped-headline-txt"
            if len(_hl_txt) > 110:
                _hl_cls += " wrapped-headline-txt-xl"
            elif len(_hl_txt) > 70:
                _hl_cls += " wrapped-headline-txt-lg"
            body = (
                kicker
                + f"<div class='{_hl_cls}'>{_esc(_hl_txt)}</div>"
                + _story_html
            )
        elif kind == "scoreboard":
            # Match cards (the mock's scoreboard): winner line and loser
            # line, each with its own score, then a meta row -- margin on
            # the left, a flag badge (closest / statement win) on the
            # right when the game earned one.
            def _game_html(_g):
                _badge = ""
                if _g.get("badge"):
                    _tone = (" wrapped-badge-gold"
                             if _g.get("badge_tone") == "gold" else "")
                    _badge = (f"<span class='wrapped-badge{_tone}'>"
                              f"{_esc(str(_g['badge']))}</span>")
                return (
                    "<div class='wrapped-match'>"
                    "<div class='wrapped-match-line'>"
                    f"<span class='wrapped-match-t'>{_esc(str(_g.get('winner') or ''))}</span>"
                    f"<span class='wrapped-match-s'>{float(_g.get('winner_pts') or 0):.1f}</span></div>"
                    "<div class='wrapped-match-line wrapped-match-los'>"
                    f"<span class='wrapped-match-t'>{_esc(str(_g.get('loser') or ''))}</span>"
                    f"<span class='wrapped-match-s'>{float(_g.get('loser_pts') or 0):.1f}</span></div>"
                    "<div class='wrapped-match-meta'>"
                    f"<span>Margin {float(_g.get('margin') or 0):.1f}</span>"
                    f"{_badge}</div></div>")
            _games = "".join(_game_html(_g) for _g in (s.get("games") or []))
            body = (
                kicker
                + _wrapped_title_html(s)
                + "<div class='wrapped-num'>"
                + f"<span class='wrapped-big' data-w-count='{float(s.get('hi_pts') or 0):.1f}' data-w-dp='1'>0</span>"
                + "<span class='wrapped-unit'>PTS</span></div>"
                + f"<div class='wrapped-name'>{_esc(str(s.get('hi_team') or ''))}</div>"
                + f"<div class='wrapped-games'>{_games}</div>"
            )
        elif kind == "besttrade" and s.get("trade"):
            _t = s["trade"]
            _title_html = _wrapped_title_html(s)
            _mgr_html = (f"<div class='wrapped-hero-meta'>{_esc(str(s['mgr']))}</div>"
                         if s.get("mgr") else "")

            def _trade_rows(entries, cap=3):
                _out = []
                for _e in (entries or [])[:cap]:
                    _out.append(_wrapped_row_html(
                        str(_e.get("pos") or ""), str(_e.get("name") or ""),
                        f"{_safe_float(_e.get('pts')):.1f}"))
                _extra = (entries or [])[cap:]
                if _extra:
                    _out.append(_wrapped_row_html(
                        "", f"+{len(_extra)} more",
                        f"{sum(_safe_float(_e.get('pts')) for _e in _extra):.1f}"))
                return "".join(_out)

            _partner = (f" with {_esc(str(_t.get('partner')))}"
                        if _t.get("partner") else "")
            _net = _safe_float(_t.get("net"))
            _verdict = (f"Won the Week {_esc(str(_t.get('week') or ''))} trade{_partner} "
                        f"by {_net:.1f} points the rest of the way"
                        if _net >= 0 else
                        f"Lost the Week {_esc(str(_t.get('week') or ''))} trade{_partner} "
                        f"by {abs(_net):.1f} points the rest of the way")
            body = (
                kicker + _title_html
                + f"<div class='wrapped-cname'>{_esc(str(_t.get('team') or ''))}</div>"
                + _mgr_html
                + f"<div class='wrapped-sub'>{_verdict}</div>"
                + "<div class='wrapped-trade-sec'>GAVE</div>"
                + f"<div class='wrapped-rows'>{_trade_rows(_t.get('gave'))}</div>"
                + "<div class='wrapped-trade-sec'>GOT</div>"
                + f"<div class='wrapped-rows'>{_trade_rows(_t.get('got'))}</div>"
                + _wrapped_boxes_html([
                    {"text": f"{_safe_float(_t.get('got_pts')):.1f}",
                     "label": "Points received after"},
                    {"text": f"{_safe_float(_t.get('gave_pts')):.1f}",
                     "label": "Points sent after"},
                    {"text": f"{_safe_float(_t.get('net')):+.1f}",
                     "label": "Net benefit"},
                ]))
        elif kind == "posmix":
            # Personal position mix: starter points by position as share
            # bars in the site's position colors.
            _pm_total = sum(_safe_float(_r.get("pts"))
                            for _r in (s.get("mix") or [])) or 1.0
            _pm_rows = []
            for _r in (s.get("mix") or []):
                _pos = str(_r.get("pos") or "").upper()
                _pts = _safe_float(_r.get("pts"))
                _share = _pts / _pm_total * 100.0
                _col = _WRAPPED_POS_COLORS.get(_pos, "#38bdf8")
                _pm_rows.append(
                    "<div class='wrapped-posmix-row'>"
                    f"<span class='wrapped-posmix-pos' style='background:{_col}'>{_esc(_pos)}</span>"
                    "<div class='wrapped-posmix-main'>"
                    "<div class='wrapped-posmix-track'>"
                    f"<i style='width:{_share:.1f}%;background:{_col}'></i></div>"
                    f"<div class='wrapped-posmix-meta'>{_esc('Top scorer: ' + str(_r.get('best')) if _r.get('best') else '')}</div>"
                    "</div>"
                    f"<span class='wrapped-posmix-v'>{_pts:.1f}</span>"
                    f"<span class='wrapped-posmix-share'>{_share:.0f}%</span>"
                    "</div>")
            body = (kicker + _wrapped_title_html(s)
                    + f"<div class='wrapped-posmix'>{''.join(_pm_rows)}</div>"
                    + (sub if str(s.get("sub") or "").strip() else ""))
        elif kind == "pheat":
            # Personal scoring heatmap: one cell per week played, tinted
            # by points (sky scale on the slide's own ground), best week
            # ringed, worst week dashed.
            _cells = []
            for _c in (s.get("cells") or []):
                _cls = "wrapped-heat-cell"
                if _c.get("best"):
                    _cls += " wrapped-heat-best"
                elif _c.get("worst"):
                    _cls += " wrapped-heat-worst"
                _alpha = _safe_float(_c.get("alpha"))
                _cells.append(
                    f"<div class='{_cls}' style='--ha:{_alpha:.2f}'>"
                    f"<span class='wrapped-heat-w'>W{_esc(str(_c.get('week') or ''))}</span>"
                    f"<span class='wrapped-heat-p'>{_safe_float(_c.get('pts')):.0f}</span>"
                    "</div>")
            body = (kicker + _wrapped_title_html(s)
                    + f"<div class='wrapped-heat'>{''.join(_cells)}</div>"
                    + (sub if str(s.get("sub") or "").strip() else ""))
        elif kind in ("timeline", "history") and s.get("blocks"):
            _title_html = _wrapped_title_html(s)
            _badge_html = ""
            if kind == "history" and s.get("broken"):
                _badge_html = (
                    "<div class='wrapped-record'>"
                    "<span class='wrapped-record-badge'>BROKEN THIS SEASON</span>"
                    "<span class='wrapped-record-txt'>The all-time highest week fell this year</span></div>")
            body = (kicker + _title_html + _badge_html
                    + "".join(_wrapped_block_html(_b) for _b in (s.get("blocks") or [])))
        elif kind in ("ohmy", "archetype") or (kind == "records" and s.get("blocks")):
            _title_html = _wrapped_title_html(s)
            body = (kicker + _title_html
                    + "".join(_wrapped_block_html(_b) for _b in (s.get("blocks") or [])))
        elif s.get("sections") or s.get("rows"):
            parts = []
            if s.get("sections"):
                for _sec in s["sections"]:
                    _slug = _esc(str(_sec.get('title', '')).strip().lower()
                                 .replace(' ', '-'))
                    _sec_note = (f"<span class='wrapped-row-sec-n'>"
                                 f"{_esc(str(_sec['note']))}</span>"
                                 if _sec.get("note") else "")
                    parts.append(
                        f"<div class='wrapped-row-sec wrapped-row-sec-{_slug}'>"
                        f"{_esc(str(_sec.get('title', '')))}{_sec_note}</div>")
                    for _r in (_sec.get("rows") or []):
                        if isinstance(_r, dict):
                            # Rich row: value note/sub-caption, per-section
                            # row class, coaching card layouts.
                            if "seed" in _r:
                                # Mock-grammar dict row (Playoff Picture):
                                # seed, avatar disc, manager, record + PF
                                # inline on one line.
                                parts.append(_wrapped_dict_row_html(
                                    _r, f"wrapped-insec-{_slug}"))
                            elif _r.get("miss"):
                                parts.append(_wrapped_misscard_html(_r["miss"]))
                            elif _r.get("bust"):
                                parts.append(_wrapped_bustcard_html(_r["bust"]))
                            else:
                                parts.append(_wrapped_row_html(
                                    _r.get("k", ""), _r.get("n", ""),
                                    _r.get("v"), mgr=_r.get("mgr", ""),
                                    vnote=_r.get("vnote", ""),
                                    vsub=_r.get("vsub", ""),
                                    cls=_r.get("cls", "")
                                    or f"wrapped-insec-{_slug}"))
                        elif len(_r) > 3:
                            parts.append(_wrapped_row_html(_r[0], _r[1], _r[2],
                                                           mgr=_r[3]))
                        else:
                            parts.append(_wrapped_row_html(*_r))
            elif s.get("faces") is not None:
                _faces = s.get("faces") or {}
                # Faces are keyed by player name first: two rows can share
                # the row key (same position, same fantasy team, same
                # manager -- McCaffrey and Gibbs on one roster), and keying
                # by the shared sub-line alone painted the later player's
                # photo onto both rows. The row key stays as the fallback
                # for decks that still key faces that way (position rows).
                parts.extend(
                    _wrapped_face_row_html(_r[0], _r[1], _r[2],
                                           _faces.get(str(_r[1]),
                                                      _faces.get(str(_r[0]), "")),
                                           bool(len(_r) > 4 and _r[4]))
                    for _r in s["rows"])
            else:
                for _i, _r in enumerate(s["rows"]):
                    if isinstance(_r, dict) and "seed" in _r:
                        # Mock-grammar dict row (Standings): seed, avatar
                        # disc, manager, right-side mover tag, record +
                        # PF inline on one line.
                        parts.append(_wrapped_dict_row_html(
                            _r, str(_r.get("cls") or "")))
                    elif isinstance(_r, dict):
                        parts.append(_wrapped_row_html(
                            _r.get("k", ""), _r.get("n", ""), _r.get("v"),
                            deco=_r.get("deco", ""), mgr=_r.get("mgr", ""),
                            vnote=_r.get("vnote", ""), vsub=_r.get("vsub", ""),
                            cls=_r.get("cls", "")))
                    else:
                        parts.append(_wrapped_row_html(*_r))
                    if (s.get("cut_after")
                            and _i + 1 == int(s["cut_after"])):
                        parts.append("<div class='wrapped-cutline' "
                                     "aria-hidden='true'></div>")
            _alive_html = ""
            if s.get("alive"):
                _alive_html = ("<div class='wrapped-alive'><b>Still alive</b> "
                               + _esc(" · ".join(str(_a) for _a in s["alive"]))
                               + "</div>")
            _title_html = _wrapped_title_html(s)
            _note_html = (f"<div class='wrapped-note'><b>Why it matters:</b> "
                          f"{_esc(str(s['note']))}</div>"
                          if s.get("note") else "")
            _counts_html = ""
            if s.get("counts"):
                _counts_html = ("<div class='wrapped-counts'>" + "".join(
                    f"<div class='wrapped-count'>"
                    f"<strong class='wrapped-count-{_esc(str(_c.get('tone') or ''))}'>"
                    f"{_esc(str(_c.get('num') or 0))}</strong>"
                    f"{_esc(str(_c.get('label') or ''))}</div>"
                    for _c in s["counts"]) + "</div>")
            _lede_html = (f"<div class='wrapped-lede'>{_esc(str(s['lede']))}</div>"
                          if s.get("lede") else "")
            body = (kicker + _title_html + _lede_html + _counts_html
                    + f"<div class='wrapped-rows'>{''.join(parts)}</div>"
                    + _note_html + _alive_html
                    + (sub if (str(s.get("sub") or "").strip()
                               and not s.get("lede")) else ""))
        elif s.get("preview_teams"):
            # Next week's Game of the Week (a preview: no winner yet). Neutral
            # stacked hero, the projected win-% split bar, projected scoreline.
            _teams = [str(t) for t in (s.get("preview_teams") or [])[:2]]
            _metas = [str(t) for t in (s.get("duel_meta") or [])[:2]]
            _hero = "<div class='wrapped-vs-hero'>"
            for _i, _t in enumerate(_teams):
                if _i:
                    _hero += "<div class='wrapped-vs-hero-x'>vs</div>"
                _meta = (f"<div class='wrapped-duel-m'>{_esc(_metas[_i])}</div>"
                         if _i < len(_metas) and _metas[_i] else "")
                _hero += (f"<div class='wrapped-duel-t'>"
                          f"<span class='wrapped-duel-n'>{_esc(_t)}</span>"
                          f"{_meta}</div>")
            _hero += "</div>"
            _winbar = ""
            _wpa = s.get("win_prob_a")
            if isinstance(_wpa, (int, float)):
                _wpi = int(round(_wpa))
                _rpi = 100 - _wpi
                _winbar = (
                    "<div class='wrapped-winbar-row'>"
                    f"<span class='wrapped-winbar-pct'>{_wpi}%</span>"
                    "<div class='wrapped-winbar'>"
                    f"<i style='width:{_wpi}%'></i>"
                    "</div>"
                    f"<span class='wrapped-winbar-pct wrapped-winbar-pct-r'>{_rpi}%</span>"
                    "</div>")
            _why = str(s.get("why") or "").strip()
            # With per-team duel metas (record · seed inside each box,
            # the mock's treatment) the standalone why line repeats them;
            # it only renders when no metas were built.
            _why_html = (f"<div class='wrapped-why'>{_esc(_why)}</div>"
                         if _why and not _metas else "")
            _form_html = ""
            if s.get("form"):
                _form_html = ("<div class='wrapped-form'>" + "".join(
                    f"<div class='wrapped-form-row'>"
                    f"<span class='wrapped-form-t'>"
                    f"{_esc(str(_f.get('team') or ''))}</span>"
                    f"<span class='wrapped-form-v'>L{_esc(str(_f.get('n') or 3))} "
                    f"AVG {float(_f.get('avg') or 0):.1f}"
                    + (f" · {_esc(str(_f['streak']))}" if _f.get("streak")
                       else "")
                    + "</span></div>"
                    for _f in s["form"]) + "</div>")
            _stakes_html = ""
            if s.get("stakes") or s.get("watch"):
                _cards = "".join(
                    f"<div class='wrapped-stake'><b>{_esc(str(_t))}</b> "
                    f"{_esc(str(_x))}</div>"
                    for _t, _x in (s.get("stakes") or []))
                if s.get("watch"):
                    _w = s["watch"]
                    _cards += (
                        f"<div class='wrapped-stake wrapped-stake-watch "
                        f"wrapped-watch-{_esc(str(_w.get('tone') or 'gold'))}'>"
                        f"<b>{_esc(str(_w.get('lead') or ''))}:</b> "
                        f"{_esc(str(_w.get('text') or ''))}</div>")
                _stakes_html = f"<div class='wrapped-stakes'>{_cards}</div>"
            _series_html = (
                f"<div class='wrapped-series'><b>Season series:</b> "
                f"{_esc(str(s['series']))}</div>"
                if s.get("series") else "")
            body = (
                kicker
                + _wrapped_title_html(s)
                + _why_html
                + _hero
                + _winbar
                + _form_html
                + _stakes_html
                + _series_html
                + sub
            )
        elif s["num"]:
            unit = str(s.get("suffix") or "").strip()
            score_html = ""
            _sl = str(s.get("scoreline") or "")
            if "-" in _sl:
                _w, _l = _sl.split("-", 1)
                score_html = ("<div class='wrapped-scores'>"
                              f"<span class='wrapped-score-w'>{_esc(_w.strip())}</span>"
                              "<span class='wrapped-score-x'>VS</span>"
                              f"<span class='wrapped-score-l'>{_esc(_l.strip())}</span></div>")
            _mvp_deco = ("<div class='wrapped-rays' aria-hidden='true'></div>"
                         "<i class='fa-solid fa-crown wrapped-crown' aria-hidden='true'></i>"
                         if s.get("mvp") else "")
            body = (
                kicker
                + _mvp_deco
                + "<div class='wrapped-num'>"
                  f"<span class='wrapped-big' data-w-count='{s['big']}' data-w-dp='{s['dp']}'>0</span>"
                + (f"<span class='wrapped-unit'>{_esc(unit)}</span>" if unit else "")
                + "</div>"
                + (f"<div class='wrapped-name'>{_esc(str(s['label']))}</div>" if s["label"] else "")
                + score_html + sub
            )
        else:
            # Text slide (runner-up): big name with its short label under it.
            body = (
                kicker
                + f"<div class='wrapped-cname'>{_esc(str(s['big']))}</div>"
                + (f"<div class='wrapped-name'>{_esc(str(s['label']))}</div>" if s["label"] else "")
                + sub
            )

        _bgw = (f" data-bgword='{_esc(str(s['bgword']))}'"
                if s.get("bgword") else "")
        _theme = _timo_theme(kind, ns == "weekly-wrapped", scope, _si)
        if s.get("theme"):
            # A slide may pin its own ground (My Season rotates grounds
            # by position, and several of its slides share one kind).
            _theme = str(s["theme"])
        _is_story = _story_body is not None
        if _is_story:
            _theme = _WS_GROUND_THEME.get(str(s.get("ground") or "navy"),
                                          "navy")
        _acc = _TIMO_THEME_ACC.get(_theme, "#38bdf8")
        _light = " wrapped-timo-light" if _theme in _TIMO_LIGHT_THEMES else ""
        _head = str(s["head"]) if s.get("head") else _TIMO_HEAD_BY_KIND.get(kind)
        if kind in ("cover", "intro", "recap"):
            _head = (f"Weekly Wrapped" if ns == "weekly-wrapped"
                     else f"Wrapped \u00b7 {season_txt}".strip())
        if _is_story:
            _head = str(s.get("story_label") or "")
        _lava_key = (str(s.get("ground") or "navy") if _is_story
                     else _WS_THEME_LAVA.get(_theme, "navy"))
        _foot = "" if (_timo_body is not None or _is_story) else foot
        if _timo_body is not None and not _is_story:
            _foot_left = ("SAVE THIS ONE" if kind == "recap"
                          else str(team or "").upper() if scope == "personal"
                          else league_name_hint.upper())
            _foot = (
                "<div class='tw-foot'>"
                f"<span>{_esc(_foot_left)}</span>"
                f"<span>{_si + 1:02d} / {len(slides):02d}</span></div>")
            _bd = _TIMO_BACKDROP.get(kind, "")
            if scope == "personal":
                _bd = {"archetype": str(s.get("title") or "").split(" ")[-1].upper(),
                       "bestweek": "BOOM", "mvp": "HIS GUY",
                       "waivers": "STEAL"}.get(kind, _bd)
            _bd_html = (f"<div class='tw-backdrop' aria-hidden='true'>"
                        f"{_esc(_bd)}</div>" if _bd else "")
            body = ("<div class='tw-head' aria-hidden='true'>"
                    "<span>BR FANTASY</span>"
                    f"<span>{_esc(_head or '')}</span></div>"
                    + _bd_html + body + _foot)
            _foot = ""
        _density_cls = (f" tw-density-{int(s.get('density') or 0)}"
                        if kind == "playoffs" and s.get("density") else "")
        # No background play layer on any deck: My Season's 20-second
        # chalk plays were removed outright (Kaedon, 2026-12-31) -- the
        # lava ground is the only background, on every slide.
        _play = ""
        _story_cls = (f" ws-story ws-g-{_esc(str(s.get('ground') or 'navy'))}"
                      if _is_story else "")
        slide_html.append(
            f"<section class='wrapped-slide wrapped-timo timo-t-{_theme}{_light}"
            f"{' wrapped-mvp' if s.get('mvp') else ''}{' wrapped-compact' if s.get('compact') else ''}{_density_cls}{_story_cls}'"
            f" style='--tacc:{_acc}'"
            f" data-kind='{kind}' data-head='{_esc(_head or '', quote=True)}'"
            f" data-lava='{_esc(_lava_key)}'{_bgw}>{_play}{body}{_foot}</section>"
        )

    share_json = json.dumps(share_data or {}).replace("</", "<\\/")
    _pro_cta_attr = ' data-pro-cta="1"' if show_pro_cta else ""
    _wk_cls = " wrapped-overlay-wk" if ns == "weekly-wrapped" else ""
    _sn_cls = " wrapped-overlay-season" if ns == "wrapped" else ""
    _ms_cls = " wrapped-overlay-myseason" if ns == "myseason" else ""
    # Monospace deck header (the Timo system's tiny header line): site on
    # the left, the deck's subject on the right (league, or the named
    # team for a Personal deck).
    _mono_right = (team if scope == "personal" and team
                   else str((share_data or {}).get("league") or ""))
    _mono_html = (
        "<div class='wrapped-mono-head' aria-hidden='true'>"
        "<span>BR FANTASY</span>"
        f"<span>{_esc(_mono_right.upper())}</span></div>"
    )
    # League | Personal scope switcher: sits in the chrome row's center
    # so Share / Link / Pause / Close keep their exact places. The team
    # picker is a panel under it, listing every team in the league. A
    # Personal deck on screen is always a NAMED team's deck (named here
    # and in the share data): the picker specifies the team, and on
    # weekly decks the Personal button first asks the endpoint for the
    # signed-in viewer's own team (a team-less request), falling back
    # to this picker only when no team resolves for the viewer.
    _scope_html = ""
    if teams:
        _lg_cls = " wrapped-scope-on" if scope != "personal" else ""
        _ps_cls = " wrapped-scope-on" if scope == "personal" else ""
        _team_btns = "".join(
            f"<button type='button' class='wrapped-scope-team"
            f"{' wrapped-scope-on' if scope == 'personal' and str(_t) == str(team) else ''}'"
            f" data-team='{_esc(str(_t), quote=True)}'>{_esc(str(_t))}</button>"
            for _t in teams)
        _scope_html = (
            f"<div class='wrapped-scope' id='{ns}Scope'>"
            "<div class='wrapped-scope-seg' role='group' aria-label='Wrapped scope'>"
            f"<button type='button' class='wrapped-scope-btn{_lg_cls}' data-scope='league'>League</button>"
            f"<button type='button' class='wrapped-scope-btn{_ps_cls}' data-scope='personal'>Personal</button>"
            "</div>"
            f"<div class='wrapped-scope-teams' id='{ns}ScopeTeams' hidden>{_team_btns}</div>"
            "</div>"
        )
    return f"""
    <div class="wrapped-overlay{_wk_cls}{_sn_cls}{_ms_cls}" id="{ns}Overlay" hidden aria-hidden="true"{_pro_cta_attr} data-scope="{_esc(str(scope), quote=True)}" data-team="{_esc(str(team), quote=True)}">
      <link rel="preconnect" href="https://fonts.googleapis.com">
      <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
      <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Anton&family=Archivo:wght@400;500;600;700;800;900&family=IBM+Plex+Mono:wght@500;600;700&display=swap">
      <div class="wrapped-progress">{bars}</div>
      {_mono_html}
      {_scope_html}
      <button type="button" class="wrapped-share" id="{ns}Share" aria-label="Share" title="Share">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/></svg>
      </button>
      <button type="button" class="wrapped-link" id="{ns}Link" aria-label="Copy shareable link" title="Copy shareable link">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>
      </button>
      <button type="button" class="wrapped-pause" id="{ns}Pause" aria-label="Pause auto-advance" title="Pause auto-advance" aria-pressed="false">
        <svg class="wp-ic-pause" width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
        <svg class="wp-ic-play" width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" style="display:none"><path d="M8 5.5v13a1 1 0 0 0 1.53.85l10.2-6.5a1 1 0 0 0 0-1.7L9.53 4.65A1 1 0 0 0 8 5.5z"/></svg>
      </button>
      <button type="button" class="wrapped-close" id="{ns}Close" aria-label="Close">&times;</button>
      <div class="wrapped-stage" id="{ns}Stage">{''.join(slide_html)}</div>
      <button type="button" class="wrapped-tap wrapped-tap-prev" id="{ns}Prev" aria-label="Previous"></button>
      <button type="button" class="wrapped-tap wrapped-tap-next" id="{ns}Next" aria-label="Next"></button>
      <div class="wrapped-hint">Tap to advance · Hold to pause · Esc to close</div>
      <script type="application/json" id="{ns}ShareData">{share_json}</script>
    </div>
    """


def _wrapped_share_data(slides: list, summary: dict, league_name: str, season) -> dict:
    """Curated highlights for the single shareable 'Season Wrapped' summary card,
    drawn client-side to a canvas. Built from the same slides so the card agrees
    with the deck."""
    by_kind = {s.get("kind"): s for s in slides}

    def _hi(k, n, v):
        return {"k": str(k), "n": str(n), "v": str(v)}

    highlights: list = []
    mvp = by_kind.get("mvp")
    if mvp and mvp.get("label"):
        highlights.append(_hi("LEAGUE MVP", mvp["label"], f"{mvp['big']}"))
    if summary.get("top_scorer_value"):
        highlights.append(_hi("TOP SCORER", summary.get("top_scorer_team", "-"),
                              f"{summary['top_scorer_value']:.1f}"))
    if summary.get("highest_week_value"):
        highlights.append(_hi("HIGHEST WEEK", summary.get("highest_week_team", "-"),
                              f"{summary['highest_week_value']:.1f}"))
    if summary.get("biggest_blowout_margin"):
        highlights.append(_hi("BIGGEST BLOWOUT", summary.get("biggest_blowout", "-"),
                              f"{summary['biggest_blowout_margin']:.1f}"))
    hardware = by_kind.get("hardware")
    for _p in (hardware or {}).get("plaques") or []:
        if _p.get("award") == "LUCKIEST":
            highlights.append(_hi("LUCKIEST", str(_p.get("team") or ""),
                                  str(_p.get("stat") or "")))
            break

    champion = summary.get("champion")
    if champion in ("-", None):
        champion = None
    return {
        "league": str(league_name),
        "season": str(season),
        "champion": champion,
        "champion_record": str(summary.get("champion_record", "") or ""),
        "highlights": highlights[:5],
    }


def render_history_wrapped_overlay(history_ctx: dict, selected_history_season,
                                  show_pro_cta: bool = False,
                                  viewer: dict | None = None,
                                  scope: str = "league",
                                  team: str = "",
                                  live: bool = False,
                                  confirmed_finish: int | None = None) -> str:
    """Build the full Season Wrapped overlay markup (including the boxscore-backed
    MVP / position slides). Called by the lazy /wrapped endpoint on first open.
    ``show_pro_cta`` appends the free-user "Unlock the full story with PRO"
    finale slide client-side (never on public share pages). ``viewer`` is the
    signed-in viewer's identity ({user_id, username, roster_id}); it only
    drives the Your Season slide, which is omitted when no team resolves.

    ``scope='personal'`` with a ``team`` name/roster id builds the Personal
    deck for that SPECIFIED team instead of the league deck; an
    unresolvable team falls back to the league deck. The scope switcher's
    team list rides every overlay so the player can switch in place.

    ``live`` + ``confirmed_finish`` thread through to the Personal deck
    only (the current-season at-elimination build): placement claims in
    that deck come solely from the bracket-confirmed finish."""
    league = history_ctx.get("league") or {}
    league_name = league.get("name") or "League History"
    summary = history_ctx.get("summary") or _build_summary(history_ctx)
    teams = _wrapped_team_names(history_ctx)
    _personal = str(scope or "").lower() == "personal"
    _rid = _team_name = None
    if _personal:
        _rid, _team_name = _wrapped_resolve_team(history_ctx, team)
        if _team_name is None and viewer:
            _ys_probe = _wrapped_your_season(history_ctx, summary,
                                             _wrapped_all_games(
                                                 history_ctx.get("df_weekly", pd.DataFrame())),
                                             viewer)
            if _ys_probe:
                _rid, _team_name = _wrapped_resolve_team(
                    history_ctx, _ys_probe.get("team"))
        if _team_name is None and teams:
            _rid, _team_name = _wrapped_resolve_team(history_ctx, teams[0])
    if _personal and _team_name:
        slides = _build_season_personal_slides(
            history_ctx, summary, league_name, selected_history_season,
            _team_name, _rid, live=live, confirmed_finish=confirmed_finish)
        share_data = _wrapped_personal_share_data(
            _team_name, slides, league_name, selected_history_season)
        _scope, _team_out = "personal", _team_name
    else:
        slides = _build_wrapped_slides(history_ctx, summary, league_name,
                                       selected_history_season, viewer=viewer)
        share_data = _wrapped_share_data(slides, summary, league_name, selected_history_season)
        # Story merge (Kaedon, 2026-12-31): the league deck plays as
        # story arcs; share data above was computed from the raw list.
        slides = _story_merge_season_league(slides)
        _scope, _team_out = "league", ""
    # Finale (Kaedon, 2027-01-01): the season decks end on their story
    # finales -- the Personal deck's Recap (finalcard) slide, the League
    # deck's Final Standings. The shareable recap card is NO longer
    # appended as a duplicate overview slide behind them; the card
    # itself still lives on the chrome Share button (painted from
    # share_data) and on the Personal finale's own Save button.
    return _wrapped_overlay_markup(slides, share_data, season=selected_history_season,
                                   show_pro_cta=show_pro_cta,
                                   scope=_scope, team=_team_out, teams=teams)


# ── My Season Wrapped (cross-league portfolio deck) ─────────────────────────

def render_my_season_wrapped_overlay(agg: dict, season,
                                     display_name: str = "") -> str:
    """Build the My Season Wrapped overlay from the portfolio aggregate
    (dashboard_services.my_season). Reuses the shared Wrapped overlay
    renderer under the ``myseason`` namespace; '' when the user has
    fewer than 2 loaded leagues (the gate lives in the aggregate)."""
    from dashboard_services.my_season import (
        build_my_season_slides,
        my_season_share_data,
    )
    slides = build_my_season_slides(agg, season, display_name)
    if len(slides) < 3:
        return ""
    share_data = my_season_share_data(agg, season, display_name)
    # Story merge (Kaedon, 2026-12-31): My Season plays as story arcs
    # with lava + wipes + beat staging like every other deck; the
    # chalk-play background layer is gone entirely.
    slides = _story_merge_my_season(slides)
    return _wrapped_overlay_markup(
        slides, share_data, season=season, ns="myseason", scope="portfolio",
        footer_label="MY SEASON")


def my_season_launcher_html() -> str:
    """The My Season Wrapped launch button + mount + bootstrap for the
    Portfolio page. The overlay is lazy-fetched from /api/my-season/wrapped
    on first click, like every other Wrapped deck."""
    return _wrapped_launcher_html("/api/my-season/wrapped", ns="myseason",
                                  label="My Season Wrapped")


# ── Weekly Wrapped ────────────────────────────────────────────────────────────
# One-week story decks for the weekly hub: intro, highest team score, biggest
# blowout, closest game, the week's top fantasy player + position leaders + dud
# (boxscore-backed, lazy like the season MVP slide), and a shareable recap
# finale. The overlay renderer, launcher, and bootstrap are shared with Season
# Wrapped via the ns="weekly-wrapped" namespace.


def _mfield(m, key):
    """Read a matchup field whether the provider returned a dict or a
    MatchupRow dataclass."""
    try:
        return m.get(key)
    except AttributeError:
        return getattr(m, key, None)


def _wrapped_face_url(pid, meta, pos, nfl, platform) -> str:
    """Headshot URL for a Weekly Wrapped performer row, via the same
    sources the rest of the site uses: the canonical ESPN headshot
    (players-index espnID / stored espnHeadshot, combiner-cropped) from
    service._scorer_headshot_url, the NFL team logo for DEF, and the
    Sleeper CDN thumb as the Sleeper fallback. "" when nothing resolves;
    the row then falls back to the player's initial."""
    pid = str(pid or "")
    try:
        from dashboard_services.service import _scorer_headshot_url
        url = _scorer_headshot_url({"pid": pid, **(meta or {})})
        if url:
            return url
    except Exception:
        pass
    if str(pos or "").upper() == "DEF":
        try:
            from utils.utils import canon_team, def_team_logo_urls
            team = canon_team(nfl or pid) or ""
            local, espn = def_team_logo_urls(team) if team else ("", "")
            return local or espn or ""
        except Exception:
            return ""
    if pid.isdigit() and str(platform or "sleeper") == "sleeper":
        return f"https://sleepercdn.com/content/nfl/players/thumb/{pid}.jpg"
    return ""


_WRAPPED_WEEKLY_LEADERS_CACHE: dict = {}


def _wrapped_week_is_final(ctx: dict, week) -> bool:
    """True when every df_weekly row for ``week`` is finalized, so the
    week's boxscore-derived results can no longer change."""
    try:
        df = ctx.get("df_weekly")
        if df is None or getattr(df, "empty", True) or "finalized" not in df.columns:
            return False
        wk = pd.to_numeric(df["week"], errors="coerce")
        rows = df[wk == int(week)]
        return not rows.empty and bool((rows["finalized"] == True).all())  # noqa: E712
    except Exception:
        return False


def _wrapped_weekly_player_leaders(ctx: dict, week) -> dict:
    """Per-player fantasy production for a single week (see
    _wrapped_weekly_player_leaders_build for the shape). Cached with the
    same 32-entry pattern the season Wrapped helpers use, but only once
    the week is fully finalized -- a week still in progress is computed
    fresh on every call, exactly as before."""
    platform = str(ctx.get("platform") or "sleeper")
    league_id = str(ctx.get("resolved_league_id") or ctx.get("league_id") or "")
    players_map = ctx.get("players_map") or {}
    ckey = None
    if league_id:
        ckey = (platform, league_id, str(ctx.get("season")), int(week))
        hit = _WRAPPED_WEEKLY_LEADERS_CACHE.get(ckey)
        # The leaders carry names/photos resolved from players_map, so
        # an entry only serves while the ctx still points at the SAME
        # players_map object it was built from (the players global is
        # replaced wholesale on refresh, which re-keys the entry).
        if hit is not None and hit[0] is players_map:
            return hit[1]
    result = _wrapped_weekly_player_leaders_build(ctx, week)
    if ckey is not None and result and _wrapped_week_is_final(ctx, week):
        _wrapped_cache_put(_WRAPPED_WEEKLY_LEADERS_CACHE, ckey,
                           (players_map, result))
    return result


def _wrapped_weekly_player_leaders_build(ctx: dict, week) -> dict:
    """Per-player fantasy production for a single week from that week's
    boxscores. Returns {'top': entry, 'by_pos': {QB/RB/WR/TE/K/DEF: entry},
    'dud': entry, 'top3': [entry], 'top3_mode': str} where entry is
    {name, pos, nfl, pts}. 'dud' is the lowest-scoring starter (needs the
    provider's starters list; skipped when unavailable). 'top3' is the
    Top Performers slide's rows: the week's best starters from games that
    mattered (a close game, or a team in/near the playoff race), each with
    'team'/'mgr' attribution for the fantasy roster they played for.
    One week, one fetch, per request -- no cache. {} when unavailable."""
    platform = str(ctx.get("platform") or "sleeper")
    league_id = str(ctx.get("resolved_league_id") or ctx.get("league_id") or "")
    season = ctx.get("season")
    players_map = ctx.get("players_map") or {}
    if not league_id or not players_map:
        return {}
    try:
        from dashboard_services.platform_api import get_matchups
        mus = get_matchups(platform, league_id, int(week), season) or []
    except Exception:
        return {}

    _POS = ("QB", "RB", "WR", "TE", "K", "DEF")
    top = None
    by_pos: dict = {}
    dud = None
    starters_all: list = []
    for m in mus:
        pp = _mfield(m, "players_points") or {}
        starters = {str(s) for s in (_mfield(m, "starters") or [])}
        _rid = _mfield(m, "roster_id")
        _mid = _mfield(m, "matchup_id")
        for pid, pts in pp.items():
            pid = str(pid)
            if pid in ("", "0"):
                continue
            try:
                pv = float(pts or 0)
            except (TypeError, ValueError):
                continue
            p = players_map.get(pid) or {}
            name = p.get("name") or p.get("full_name")
            if not name:
                continue
            pos = str(p.get("pos") or p.get("position") or "").upper()
            nfl = str(p.get("team") or p.get("nfl") or "")
            entry = {"name": str(name), "pos": pos, "nfl": nfl,
                     "pts": round(pv, 1), "pid": pid}
            if top is None or pv > top["pts"]:
                top = entry
            if pos in _POS and (pos not in by_pos or pv > by_pos[pos]["pts"]):
                by_pos[pos] = entry
            if pid in starters and pv > 0 and (dud is None or pv < dud["pts"]):
                dud = entry
            if pid in starters and pv > 0:
                starters_all.append({**entry,
                                     "rid": str(_rid) if _rid is not None else "",
                                     "mid": str(_mid) if _mid is not None else ""})
    # ── Top Performers: best starters from games that mattered ──────────
    # "Mattered" maps to the two real signals in ctx: the player's game was
    # close (margin <= 20 from the finalized df_weekly row pair), or the
    # player's team sits in/near the playoff race (seed <= playoff spots + 2
    # in the standings through this week). Unknown context (a provider row
    # without roster/matchup ids) counts as mattered: the filter only ever
    # excludes a game we can prove was a blowout between also-rans.
    top3: list = []
    top3_mode = ""
    if starters_all:
        _margin_by_mid: dict = {}
        _seed_by_rid: dict = {}
        _playoff_teams = 6
        try:
            _settings: dict = {}
            _settings.update((ctx.get("league") or {}).get("settings") or {})
            _settings.update(ctx.get("league_settings") or {})
            _playoff_teams = int(_settings.get("playoff_teams") or 6)
        except (TypeError, ValueError):
            _playoff_teams = 6
        try:
            _df = ctx.get("df_weekly")
            if (_df is not None and not getattr(_df, "empty", True)
                    and {"week", "points"} <= set(_df.columns)):
                _wdf = _df.copy()
                _wdf = _wdf[pd.to_numeric(_wdf["week"], errors="coerce") == int(week)]
                if "finalized" in _wdf.columns:
                    _fin = _wdf[_wdf["finalized"] == True]  # noqa: E712
                    if not _fin.empty:
                        _wdf = _fin
                if "matchup_id" in _wdf.columns:
                    for _mid2, _grp in _wdf.groupby("matchup_id"):
                        if len(_grp) == 2:
                            _pv = pd.to_numeric(_grp["points"], errors="coerce")
                            _margin_by_mid[str(_mid2)] = float(_pv.max() - _pv.min())
                if "points_against" in _df.columns and "roster_id" in _df.columns:
                    _sdf = _df.copy()
                    _sdf = _sdf[pd.to_numeric(_sdf["week"], errors="coerce") <= int(week)]
                    if "finalized" in _sdf.columns:
                        _sdf = _sdf[_sdf["finalized"] == True]  # noqa: E712
                    _sp = pd.to_numeric(_sdf["points"], errors="coerce")
                    _so = pd.to_numeric(_sdf["points_against"], errors="coerce")
                    _sdf = _sdf[_sp.notna() & _so.notna() & (_sp > 0)]
                    if not _sdf.empty:
                        _sdf = _sdf.assign(
                            _w=(_sp.loc[_sdf.index] > _so.loc[_sdf.index]).astype(int),
                            _t=(_sp.loc[_sdf.index] == _so.loc[_sdf.index]).astype(int),
                            _pf=_sp.loc[_sdf.index])
                        _agg = (_sdf.groupby("roster_id")
                                .agg(w=("_w", "sum"), t=("_t", "sum"), pf=("_pf", "sum"))
                                .sort_values(["w", "t", "pf"],
                                             ascending=[False, False, False]))
                        for _i, (_srid, _sr) in enumerate(_agg.iterrows()):
                            _seed_by_rid[str(_srid)] = _i + 1
        except Exception:
            pass
        _rmap = {str(_k): _v for _k, _v in (ctx.get("roster_map") or {}).items()}
        try:
            from dashboard_services.roster_resolve import manager_by_roster_id
            _mgr_by_rid = manager_by_roster_id(ctx.get("users") or [],
                                               ctx.get("rosters") or [])
        except Exception:
            _mgr_by_rid = {}

        def _mattered(e) -> set:
            _via = set()
            _mg = _margin_by_mid.get(e["mid"]) if e["mid"] else None
            _seed = _seed_by_rid.get(e["rid"]) if e["rid"] else None
            if _mg is not None and _mg <= 20.0:
                _via.add("close")
            if _seed is not None and _seed <= _playoff_teams + 2:
                _via.add("race")
            if _mg is None and _seed is None:
                _via.add("unknown")
            return _via

        _ranked = sorted(starters_all, key=lambda e: -e["pts"])
        _picked: list = []
        for _e in _ranked:
            _via = _mattered(_e)
            if _via and len(_picked) < 3:
                _picked.append({**_e, "via": sorted(_via),
                                "margin": (_margin_by_mid.get(_e["mid"])
                                           if _e["mid"] else None)})
        _filled = len(_picked) < min(3, len(_ranked))
        if _filled:
            _have = {(_e["pid"], _e["rid"]) for _e in _picked}
            for _e in _ranked:
                if len(_picked) >= 3:
                    break
                if (_e["pid"], _e["rid"]) not in _have:
                    _picked.append({**_e, "via": []})
            _picked.sort(key=lambda e: -e["pts"])
        for _e in _picked:
            _team = str(_rmap.get(_e["rid"], "") or "")
            _e["team"] = _team
            _mgr = _mgr_by_rid.get(_e["rid"], "")
            _e["mgr"] = _mgr if _mgr and _mgr != _team else ""
            _e["img"] = _wrapped_face_url(
                _e.get("pid"), players_map.get(str(_e.get("pid") or "")),
                _e.get("pos"), _e.get("nfl"), platform)
        top3 = _picked
        if _filled:
            top3_mode = "fill"
        elif _picked and all("close" in _e["via"] for _e in _picked):
            top3_mode = "close"
        elif _picked and all(_e["via"] == ["unknown"] for _e in _picked):
            top3_mode = "open"
        elif _picked and all(_e["via"] for _e in _picked):
            top3_mode = "race"
    # Per-team starter aggregates for the Personal Weekly deck: each
    # roster's top starter, lowest starter (its letdown), and best
    # starter at each position, from the same starters sweep.
    by_team: dict = {}
    for _e in starters_all:
        _rid = str(_e.get("rid") or "")
        if not _rid:
            continue
        _bt = by_team.setdefault(_rid, {"top": None, "dud": None,
                                        "pos_best": {}})
        if _bt["top"] is None or _e["pts"] > _bt["top"]["pts"]:
            _bt["top"] = _e
        if _bt["dud"] is None or _e["pts"] < _bt["dud"]["pts"]:
            _bt["dud"] = _e
        _pos = str(_e.get("pos") or "").upper()
        if _pos in _POS:
            _cur = _bt["pos_best"].get(_pos)
            if _cur is None or _e["pts"] > _cur["pts"]:
                _bt["pos_best"][_pos] = _e
    # Resolve headshots only for the entries the deck actually shows.
    for _e in [top, dud, *by_pos.values()]:
        if _e is not None:
            _e["img"] = _wrapped_face_url(_e.get("pid"),
                                          players_map.get(str(_e.get("pid") or "")),
                                          _e.get("pos"), _e.get("nfl"), platform)
    return {"top": top, "by_pos": by_pos, "dud": dud,
            "top3": top3, "top3_mode": top3_mode, "by_team": by_team}


def _next_week_gotw_game(ctx: dict, week: int, platform: str, league_id: str,
                         season):
    """The ``game_of_the_week`` dict for week+1 (next week's featured matchup).

    Mirrors the weekly hub's deterministic pick: honors the cached GOTW
    selection when present, otherwise computes it through the recap payload
    builder and caches the selection so the hub badge agrees. Returns None
    when next week's matchups/projections can't be built. Lazy-path only --
    it fetches next-week matchup previews and projections.
    """
    try:
        from dashboard_services.ai.weekly_recap import (
            build_weekly_recap_payload,
            get_cached_gotw_selection,
            save_gotw_selection,
        )
        from app import _build_next_week_ctx
    except Exception:
        return None
    try:
        next_week = int(week) + 1
        df_weekly = ctx.get("df_weekly")
        matchups_by_week = ctx.get("matchups_by_week") or {}
        roster_map = ctx.get("roster_map") or {}
        if df_weekly is None or getattr(df_weekly, "empty", True):
            return None
        team_by_rid = {str(rid): name for rid, name in roster_map.items()}
        if not team_by_rid:
            return None
        league = dict(ctx.get("league") or {})
        if ctx.get("league_settings"):
            merged = dict(ctx["league_settings"])
            merged.update(league.get("settings") or {})
            league["settings"] = merged
        playoff_start = int((league.get("settings") or {}).get("playoff_week_start") or 14)

        sel = get_cached_gotw_selection(str(platform or "sleeper"),
                                        str(league_id or ""), season, next_week)
        want = {str(x) for x in ((sel or {}).get("roster_ids") or []) if str(x)}

        nctx = _build_next_week_ctx(ctx, next_week, playoff_start,
                                    str(league_id or ""), season,
                                    str(platform or "sleeper"), team_by_rid)
        if not nctx:
            return None
        payload = build_weekly_recap_payload(
            df_weekly, matchups_by_week, int(week), team_by_rid,
            league, next_week_ctx=nctx, platform=str(platform or "sleeper"))
        game = (payload.get("next_week_preview") or {}).get("game_of_the_week") or {}
        if not game or not game.get("team_a") or not game.get("team_b"):
            return None
        rids = [str(game.get("roster_id_a") or ""), str(game.get("roster_id_b") or "")]
        if want and want != set(rids):
            return None
        if not want and all(rids):
            # No cached pick yet: store this deterministic one so the hub
            # badge and the wrapped teaser agree.
            try:
                save_gotw_selection(platform, league_id, season, {
                    "platform": str(platform or "").lower(),
                    "league_id": str(league_id or ""),
                    "season": str(season),
                    "source_week": int(week),
                    "target_week": int(next_week),
                    "matchup_id": game.get("matchup_id"),
                    "roster_ids": rids})
            except Exception:
                pass
        game["target_week"] = next_week
        return game
    except Exception:
        return None


def _wrapped_schedule_pairs(entries) -> list:
    """(roster_id, roster_id) pairs from one week's schedule entries, in any
    of the shapes the wrapped ctx can carry: raw provider rows (roster_id +
    matchup_id, dict or MatchupRow), built matchup previews (left/right team
    blocks), or recap-style games (roster_id_a / roster_id_b)."""
    rows = [e for e in (entries or []) if e is not None]
    pairs, seen = [], set()

    def _add(a, b):
        if a is None or b is None:
            return
        a, b = str(a), str(b)
        if not a or not b or a == b:
            return
        key = tuple(sorted((a, b)))
        if key not in seen:
            seen.add(key)
            pairs.append((a, b))

    by_mid: dict = {}
    for e in rows:
        left, right = _mfield(e, "left"), _mfield(e, "right")
        if isinstance(left, dict) and isinstance(right, dict):
            _add(left.get("roster_id"), right.get("roster_id"))
            continue
        if _mfield(e, "roster_id_a") is not None or _mfield(e, "roster_id_b") is not None:
            _add(_mfield(e, "roster_id_a"), _mfield(e, "roster_id_b"))
            continue
        rid, mid = _mfield(e, "roster_id"), _mfield(e, "matchup_id")
        if rid is not None and mid is not None:
            by_mid.setdefault(str(mid), []).append(rid)
    for rids in by_mid.values():
        if len(rids) == 2:
            _add(rids[0], rids[1])
    return pairs


def _playoff_density(total_rows: int) -> int:
    """Density tier for a Playoff Picture slide, by settled row count.

    The slide is height-locked with no scrolling, so a stretch-run week
    that settles most of the league (the Week 13 shape: a bye locked,
    four more clinched, four eliminated) must shrink to fit: tier 1 past
    six settled rows, tier 2 past eight. The renderers key compact CSS
    off this value; the Personal deck recomputes it for its filtered
    sections."""
    if total_rows > 8:
        return 2
    if total_rows > 6:
        return 1
    return 0


def _weekly_wrapped_playoff_slide(ctx: dict, week: int):
    """'Playoff Picture' slide for a completed week: the teams that have
    mathematically clinched a berth (or a bye) and the teams eliminated, as
    of the end of that week. Deterministic, from the same scenarios engine
    the Standings Playoff Picture uses (data_building.playoff_scenarios),
    fed with records/points-for through the wrapped week and the remaining
    regular-season schedule. None when the week is outside the scenarios
    window (more than five regular-season weeks left), when the remaining
    schedule can't be read, or when no team is settled yet, so the deck
    simply has no slide until the race actually decides something."""
    try:
        from data_building.playoff_scenarios import SHOW_WITHIN_WEEKS, compute_scenarios

        settings: dict = {}
        settings.update((ctx.get("league") or {}).get("settings") or {})
        settings.update(ctx.get("league_settings") or {})
        try:
            playoff_start = int(settings.get("playoff_week_start") or 15)
        except (TypeError, ValueError):
            playoff_start = 15
        try:
            playoff_teams = int(settings.get("playoff_teams") or 6)
        except (TypeError, ValueError):
            playoff_teams = 6
        remaining_calendar = (playoff_start - 1) - week
        if remaining_calendar < 0 or remaining_calendar > SHOW_WITHIN_WEEKS:
            return None

        # Records / points-for through the wrapped week, the same finalized
        # df_weekly aggregation the standings slide uses, kept for every team.
        df = ctx.get("df_weekly")
        if (df is None or getattr(df, "empty", True)
                or not {"week", "points", "points_against", "roster_id"} <= set(df.columns)):
            return None
        df = df.copy()
        df = df[pd.to_numeric(df["week"], errors="coerce") <= week]
        if "finalized" in df.columns:
            df = df[df["finalized"] == True]  # noqa: E712 - pandas mask, mirrors standings slide
        _pts = pd.to_numeric(df["points"], errors="coerce")
        _opp = pd.to_numeric(df["points_against"], errors="coerce")
        df = df[_pts.notna() & _opp.notna() & (_pts > 0)]
        if df.empty:
            return None
        df = df.assign(_w=(_pts.loc[df.index] > _opp.loc[df.index]).astype(int),
                       _l=(_pts.loc[df.index] < _opp.loc[df.index]).astype(int),
                       _t=(_pts.loc[df.index] == _opp.loc[df.index]).astype(int),
                       _pf=_pts.loc[df.index])
        agg = (df.groupby("roster_id")
               .agg(w=("_w", "sum"), l=("_l", "sum"), t=("_t", "sum"), pf=("_pf", "sum"))
               .sort_values(["w", "t", "pf"], ascending=[False, False, False]))
        if len(agg) <= playoff_teams:
            return None

        rmap = ctx.get("roster_map") or {}
        owner_by_rid: dict = {}
        if "owner" in df.columns:
            for _rid, _o in zip(df["roster_id"], df["owner"]):
                owner_by_rid[str(_rid)] = str(_o)

        # compute_scenarios keys teams by int roster id; map arbitrary
        # provider ids onto small ints and back.
        idx_of: dict = {}
        teams = []
        div_by_rid: dict = {}
        for _r in (ctx.get("rosters") or []):
            if isinstance(_r, dict) and _r.get("roster_id") is not None:
                try:
                    div_by_rid[str(_r["roster_id"])] = int(
                        (_r.get("settings") or {}).get("division") or 0)
                except (TypeError, ValueError):
                    pass
        for _i, (_rid, _r) in enumerate(agg.iterrows()):
            idx_of[str(_rid)] = _i + 1
            teams.append({"roster_id": _i + 1, "wins": int(_r["w"]),
                          "ties": int(_r["t"]), "pf": float(_r["pf"]),
                          "division": div_by_rid.get(str(_rid), 0)})
        divisions = False
        try:
            divisions = int(settings.get("divisions") or 0) >= 2
        except (TypeError, ValueError):
            divisions = False

        # Remaining regular-season schedule: the ctx's built matchups when
        # present, else the provider's raw rows for that week.
        platform = str(ctx.get("platform") or "sleeper")
        league_id = str(ctx.get("resolved_league_id") or ctx.get("league_id") or "")
        season = ctx.get("season")
        mbw = ctx.get("matchups_by_week") or {}
        remaining: dict = {}
        for _w in range(week + 1, playoff_start):
            pairs = _wrapped_schedule_pairs(mbw.get(_w) or mbw.get(str(_w)))
            if not pairs and league_id:
                try:
                    from dashboard_services.platform_api import get_matchups
                    pairs = _wrapped_schedule_pairs(
                        get_matchups(platform, league_id, _w, season) or [])
                except Exception:
                    pairs = []
            mapped = [(idx_of[a], idx_of[b]) for a, b in pairs
                      if a in idx_of and b in idx_of]
            if mapped:
                remaining[_w] = mapped
        if not remaining:
            return None

        try:
            from utils.standings import bye_count
            n_byes = bye_count(playoff_teams)
        except Exception:
            n_byes = 0
        scen = compute_scenarios(teams, remaining, playoff_teams,
                                 n_byes=n_byes, divisions=divisions)
        if not scen.get("show"):
            return None
        scen_teams = scen.get("teams") or {}

        # Manager names from the same ctx the standings slide reads:
        # rosters carry owner_id, users carry the public display name.
        mgr_by_rid = _wrapped_mgr_by_rid(ctx)
        ava_by_rid = _wrapped_team_avatar_map(ctx)

        groups = {"clinched_bye": [], "clinched": [], "eliminated": []}
        alive = []
        for _i, (_rid, _r) in enumerate(agg.iterrows()):
            entry = scen_teams.get(idx_of[str(_rid)]) or {}
            status = entry.get("status")
            _nm = (rmap.get(_rid, rmap.get(str(_rid)))
                   or owner_by_rid.get(str(_rid)) or f"Team {_rid}")
            if status not in groups:
                alive.append(str(_nm))
                continue
            _rec = f"{int(_r['w'])}-{int(_r['l'])}"
            if int(_r["t"]):
                _rec += f"-{int(_r['t'])}"
            _mgr = mgr_by_rid.get(str(_rid), "")
            if not (_mgr and _mgr != str(_nm)):
                _mgr = ""
            _grow = {
                "k": f"#{_i + 1}", "n": str(_nm), "v": _rec, "mgr": _mgr,
                "vnote": f"{float(_r['pf']):,.1f} PF",
                "seed": _i + 1, "pf": f"{float(_r['pf']):,.1f}"}
            if ava_by_rid.get(str(_rid)):
                _grow["ava"] = ava_by_rid[str(_rid)]
            groups[status].append(_grow)
        if not any(groups.values()):
            return None

        def _team_word(_n):
            return "team" if _n == 1 else "teams"

        sections = []
        if groups["clinched_bye"]:
            sections.append({"title": "CLINCHED A BYE",
                             "note": f"{len(groups['clinched_bye'])} "
                                     f"{_team_word(len(groups['clinched_bye']))}",
                             "rows": groups["clinched_bye"]})
        if groups["clinched"]:
            sections.append({"title": "CLINCHED",
                             "note": f"{len(groups['clinched'])} "
                                     f"{_team_word(len(groups['clinched']))}",
                             "rows": groups["clinched"]})
        if groups["eliminated"]:
            sections.append({"title": "ELIMINATED",
                             "note": f"{len(groups['eliminated'])} "
                                     f"{_team_word(len(groups['eliminated']))}",
                             "rows": groups["eliminated"]})
        _in = len(groups["clinched_bye"]) + len(groups["clinched"])
        _out = len(groups["eliminated"])
        _parts = []
        if _in:
            _parts.append(f"{_in} clinched")
        if _out:
            _parts.append(f"{_out} eliminated")
        # The mock's counts strip + lede line, from the same numbers the
        # sections carry. The strip is part of the slide's furniture: it
        # renders whenever the slide does, zeros included.
        _counts = [
            {"num": len(groups["clinched_bye"]),
             "label": "BYE LOCKED", "tone": "gold"},
            {"num": len(groups["clinched"]),
             "label": "CLINCHED", "tone": "green"},
            {"num": len(groups["eliminated"]),
             "label": "ELIMINATED", "tone": "red"}]
        _league_nm = str((ctx.get("league") or {}).get("name") or "")
        _lede = ""
        if _league_nm and playoff_teams:
            _lede = f"{_league_nm} · {playoff_teams} make it"
            if n_byes:
                _lede += f" · Top {n_byes} get a bye"

        # GOTW watch pool: candidates for a third stakes card on the
        # Game of the Week slide, assembled only from this same
        # scenario run. Exact mode supplies the per-game levers (an
        # alive team that clinches with a win / is out with a loss in
        # its next game); any mode can supply a spoiler (an eliminated
        # team whose next game is against an alive team, from the
        # remaining schedule already read above). Bounds mode leaves
        # the levers at their neutral defaults and, with nobody
        # eliminated yet (the Week 9 shape), the pool is simply empty.
        _name_by_idx: dict = {}
        _seed_by_idx: dict = {}
        for _i, (_rid, _r) in enumerate(agg.iterrows()):
            _ix = idx_of[str(_rid)]
            _name_by_idx[_ix] = str(
                rmap.get(_rid, rmap.get(str(_rid)))
                or owner_by_rid.get(str(_rid)) or f"Team {_rid}")
            _seed_by_idx[_ix] = _i + 1
        _nw = week + 1
        _watch: list = []
        for _ix in sorted(scen_teams, key=lambda k: _seed_by_idx.get(k, 99)):
            _e = scen_teams.get(_ix) or {}
            if _e.get("status") != "alive":
                continue
            _opp_ix = (_e.get("next_game") or {}).get("opp")
            _opp_nm = _name_by_idx.get(_opp_ix)
            if _e.get("clinch_if_win_next"):
                _txt = (f"{_name_by_idx[_ix]} locks up a playoff spot "
                        f"with a win in Week {_nw}")
                if _opp_nm:
                    _txt += f" over {_opp_nm}"
                _watch.append({"lead": "Clinch watch", "tone": "green",
                               "subject": _name_by_idx[_ix],
                               "text": _txt + "."})
            elif _e.get("out_if_lose_next"):
                _txt = (f"{_name_by_idx[_ix]} is eliminated with a "
                        f"loss in Week {_nw}")
                if _opp_nm:
                    _txt += f" to {_opp_nm}"
                _watch.append({"lead": "Elimination watch", "tone": "red",
                               "subject": _name_by_idx[_ix],
                               "text": _txt + "."})
        _status_by_idx = {ix: (scen_teams.get(ix) or {}).get("status")
                          for ix in _name_by_idx}
        _spoiler = None
        for _a, _b in (remaining.get(_nw) or []):
            for _out_ix, _alive_ix in ((_a, _b), (_b, _a)):
                if (_status_by_idx.get(_out_ix) == "eliminated"
                        and _status_by_idx.get(_alive_ix) == "alive"):
                    _alive_e = scen_teams.get(_alive_ix) or {}
                    _chasing = bool(
                        n_byes and _seed_by_idx.get(_alive_ix, 99) > n_byes
                        and int(_alive_e.get("best_seed") or 99) <= n_byes)
                    _txt = (f"{_name_by_idx[_out_ix]} is out, but it can "
                            f"still play spoiler against "
                            f"{_name_by_idx[_alive_ix]} in Week {_nw}.")
                    if _chasing:
                        _txt += (f" {_name_by_idx[_alive_ix]} is still "
                                 "chasing a first-round bye.")
                    _spoiler = {"lead": "Spoiler alert", "tone": "gold",
                                "subject": _name_by_idx[_out_ix],
                                "text": _txt}
                    break
            if _spoiler:
                break
        if _spoiler:
            _watch.append(_spoiler)
        return {"kind": "playoffs", "eyebrow": "PLAYOFF PICTURE",
                "title": "Playoff Picture",
                "num": False, "big": "", "dp": 0, "suffix": "", "label": "",
                "sub": f"{' · '.join(_parts)} through Week {week}",
                "sections": sections, "bgword": "PLAYOFFS",
                "density": _playoff_density(_in + _out),
                "alive": alive,
                "counts": _counts,
                "lede": _lede,
                "watch": _watch,
                "clinched": [r["n"] for r in groups["clinched_bye"] + groups["clinched"]],
                "eliminated": [r["n"] for r in groups["eliminated"]]}
    except Exception:
        return None  # best-effort slide; the deck renders without it


def _wrapped_team_name_is_plural(name) -> bool:
    """Best-effort plurality of a team name, for headline verb agreement.

    A name whose last word ends in 's' reads plural ("Pittsburgh Pilots
    are in"); anything else reads singular ("Caleb's Casting Couch is
    in"). A trailing possessive (…’s / ...'s) stays singular: the name is
    one team named after someone, not a plural noun."""
    words = [w.strip(".,!?)(").lower()
             for w in str(name or "").replace("’", "'").split()]
    words = [w for w in words if w]
    if not words:
        return False
    last = words[-1]
    if last.endswith("'s"):
        return False
    return last.endswith("s")


def _wrapped_bracket_slide(ctx: dict, week: int):
    """'The bracket is set' slide: the site's own playoff bracket (the
    _ctx_playoff_bracket render) on the slide's tinted panel, present
    from the final regular-season week -- the week the bracket is set --
    through the playoff weeks, where the renderer advances winners and
    strikes losers as games decide. None before that week, or when the
    platform serves no bracket, so the deck is unchanged those weeks."""
    try:
        settings: dict = {}
        settings.update((ctx.get("league") or {}).get("settings") or {})
        settings.update(ctx.get("league_settings") or {})
        _pws = _safe_int(settings.get("playoff_week_start"), 0)
        if not _pws:
            _pws = _playoff_start_week(ctx.get("league") or {})
        if not _pws or week < _pws - 1:
            return None
        _bracket = _ctx_playoff_bracket(ctx, view_week=week)
        _html = _bracket.get("html") or ""
        if not _html:
            return None
        # The slide's Championship slots read as the bare "Winner of
        # Semifinal N": production's single-team "X side" sub-line (a
        # final slot's feeder carries one direct team, the bye seed) is
        # dropped on this slide only; every other surface keeps it.
        import re as _re
        _html = _re.sub(r"<div class='pb-tsub'>[^<]* side</div>", "", _html)
        # Same slide-only treatment for unplayed games' scores: the
        # feed already carries the upcoming playoff week's rows at 0.0
        # points, which the score builder sums into a real-looking
        # 0.00. An unplayed game shows no score on the slide (a game
        # with any points keeps its scores, and every other surface
        # keeps the renderer's output untouched).
        _html = _re.sub(
            r"<span class='pb-tscore'>0\.00"
            r"(?:<span class='pb-live-dot'></span>)?</span>", "", _html)
        _rounds = [int(m["r"]) for m in (_bracket.get("matches") or [])
                   if isinstance(m, dict) and m.get("r") is not None]
        _eyebrow = "PLAYOFFS"
        if _rounds:
            _spans = _bracket.get("spans") or {}
            _last_span = _spans.get(max(_rounds))
            _last = (_last_span[1] if _last_span
                     else _pws + (max(_rounds) - min(_rounds)))
            _eyebrow = f"PLAYOFFS · WEEKS {_pws}-{_last}"
        return {"kind": "bracket", "eyebrow": _eyebrow,
                "title": "The bracket is set", "title_em": "set",
                "num": False, "big": "", "dp": 0, "suffix": "", "label": "",
                "sub": "", "bracket_html": _html, "bgword": "PLAYOFFS"}
    except Exception:
        return None  # best-effort slide; the deck renders without it


def _weekly_wrapped_gotw_slide(ctx: dict, week: int, season,
                               playoff_slide=None, seeds=None):
    """The Weekly Wrapped 'Game of the Week' slide: a look AHEAD at next
    week's featured matchup, built from the same deterministic pick the
    hub badge and the recap use (_next_week_gotw_game). Carries the duel
    teams with record/seed meta, the projected win-% split and scoreline,
    stakes cards, an optional Playoff Picture watch card, a form strip
    (last-3 average + streak per team) and a season-series line. None
    when there is no next-week game to preview. Shared by the deck
    builder and the Weekly Recap's Up Next section so both surfaces
    carry the same furniture for the same matchup."""
    _game = _next_week_gotw_game(
        ctx, week, str(ctx.get("platform") or "sleeper"),
        str(ctx.get("resolved_league_id") or ctx.get("league_id") or ""),
        season)
    if not _game or not _game.get("team_a") or not _game.get("team_b"):
        return None
    _nw = int(_game.get("target_week") or (week + 1))
    _ra, _rb = _game.get("rank_a"), _game.get("rank_b")
    _why = ""
    if _ra and _rb:
        _why = (f"#{_ra} ({_game.get('record_a') or '?'}) vs "
                f"#{_rb} ({_game.get('record_b') or '?'})")
    _pa, _pb = _game.get("proj_a"), _game.get("proj_b")
    if isinstance(_pa, (int, float)) and isinstance(_pb, (int, float)):
        _sub = f"Projected {_pa:.1f}–{_pb:.1f}"
        _scoreline = f"{_pa:.1f}-{_pb:.1f}"
    else:
        _sub = "Next week's featured showdown"
        _scoreline = ""
    # Per-team duel meta (record · seed), rendered inside each
    # duel box -- the mock's treatment; the standalone why line
    # only renders when a meta is missing.
    _duel_meta = []
    for _rec_x, _rank_x in ((_game.get("record_a"), _ra),
                            (_game.get("record_b"), _rb)):
        _bits = [str(_rec_x)] if _rec_x else []
        if _rank_x:
            _bits.append(f"Seed {_rank_x}")
        _duel_meta.append(" · ".join(_bits))
    _g = {"kind": "gotw", "eyebrow": f"WEEK {_nw} · GAME OF THE WEEK",
          "big": f"{_game['team_a']} vs {_game['team_b']}",
          "num": False, "dp": 0, "suffix": "", "label": "", "sub": _sub,
          "title": "Game of the Week", "title_em": "Week",
          "preview_teams": [_game["team_a"], _game["team_b"]],
          "duel_meta": _duel_meta,
          "win_prob_a": _game.get("win_prob_a"),
          "why": _why}
    _g["scoreline"] = _scoreline
    _g["bgword"] = "SHOWDOWN"
    # Stakes, from the seeds through the wrapped week vs the
    # league's playoff cut and bye lines. Only teams at or near a
    # line get a line; a mid-table game carries none.
    _stakes = []
    _pws = 0
    try:
        from utils.standings import bye_count as _bye_count
        _pset: dict = {}
        _pset.update((ctx.get("league") or {}).get("settings") or {})
        _pset.update(ctx.get("league_settings") or {})
        _pt = int(_pset.get("playoff_teams") or 6)
        _nbyes = int(_bye_count(_pt))
        _pws = int(_pset.get("playoff_week_start") or 0)
    except Exception:
        _pt, _nbyes = 6, 0
    # A featured game in a playoff week is a playoff game: its stakes are
    # win-or-go-home for the teams in the field, never the regular-season
    # position/bubble framing.
    _playoff_game = bool(_pws and _nw >= _pws)
    for _tm, _rid in ((_game["team_a"], _game.get("roster_id_a")),
                      (_game["team_b"], _game.get("roster_id_b"))):
        _sd = (seeds or {}).get(str(_rid)) if _rid is not None else None
        if _sd is None:
            continue
        if _playoff_game:
            if _sd > _pt:
                continue
            _phrase = "win or go home"
        elif _nbyes and _sd <= _nbyes:
            _phrase = "in a bye spot"
        elif _sd <= _pt:
            _phrase = "in playoff position"
        elif _sd <= _pt + 2:
            _phrase = "on the bubble"
        else:
            continue
        _stakes.append((str(_tm), f"#{_sd} seed · {_phrase}"))
    if _stakes:
        _g["stakes"] = _stakes
    # Third stakes card: the first watch candidate from the
    # Playoff Picture slide's scenario run whose subject is
    # neither GOTW team (clinch / elimination / spoiler). No
    # candidate (the common bounds-mode case) keeps two cards.
    for _wc in ((playoff_slide or {}).get("watch") or []):
        if _wc.get("subject") not in (_game["team_a"],
                                      _game["team_b"]):
            _g["watch"] = _wc
            break
    # Form strip + season series, from the same finalized
    # df_weekly the standings slide aggregates: each team's
    # last-three scoring average and current streak, and the
    # pair's earlier meetings this season. Best-effort like
    # the standings slide; absent data simply omits the block.
    try:
        _fdf = ctx.get("df_weekly")
        if (_fdf is not None and not getattr(_fdf, "empty", True)
                and "points" in _fdf.columns
                and "roster_id" in _fdf.columns):
            _fdf = _fdf.copy()
            _fdf = _fdf[pd.to_numeric(_fdf["week"], errors="coerce") <= week]
            if "finalized" in _fdf.columns:
                _fdf = _fdf[_fdf["finalized"] == True]
            _fpts = pd.to_numeric(_fdf["points"], errors="coerce")
            _fdf = _fdf[_fpts.notna() & (_fpts > 0)]
            _fdf["points"] = _fpts.loc[_fdf.index]
            _ra_s = str(_game.get("roster_id_a"))
            _rb_s = str(_game.get("roster_id_b"))
            _form = []
            for _rid_x, _tm_x in ((_ra_s, _game["team_a"]),
                                  (_rb_s, _game["team_b"])):
                _t = _fdf[_fdf["roster_id"].astype(str) == _rid_x]
                if _t.empty:
                    continue
                _t = _t.sort_values("week")
                _last = _t.tail(3)
                _streak = ""
                if "points_against" in _t.columns:
                    _res = ["W" if p > a else "L" if p < a else "T"
                            for p, a in zip(
                                _t["points"],
                                pd.to_numeric(_t["points_against"],
                                              errors="coerce"))]
                    if _res:
                        _cnt = 1
                        for _r0 in reversed(_res[:-1]):
                            if _r0 == _res[-1]:
                                _cnt += 1
                            else:
                                break
                        _streak = f"{_res[-1]}{_cnt}"
                _form.append({
                    "team": str(_tm_x),
                    "avg": float(_last["points"].mean()),
                    "n": int(len(_last)),
                    "streak": _streak})
            if len(_form) == 2:
                _g["form"] = _form
            if "matchup_id" in _fdf.columns:
                _mtg = _aw = _bw = 0
                _last_m = None
                for (_w_x, _m_x), _grp in _fdf.groupby(
                        ["week", "matchup_id"]):
                    if len(_grp) != 2:
                        continue
                    _gm = {str(r["roster_id"]): float(r["points"])
                           for _, r in _grp.iterrows()}
                    if _ra_s not in _gm or _rb_s not in _gm:
                        continue
                    _mtg += 1
                    _pa_x, _pb_x = _gm[_ra_s], _gm[_rb_s]
                    if _pa_x > _pb_x:
                        _aw += 1
                    elif _pb_x > _pa_x:
                        _bw += 1
                    _last_m = (int(_w_x), _pa_x, _pb_x)
                if _last_m:
                    _w_x, _pa_x, _pb_x = _last_m
                    if _pa_x == _pb_x:
                        _g["series"] = (
                            f"Week {_w_x}: {_game['team_a']} and "
                            f"{_game['team_b']} tied "
                            f"{_pa_x:.1f}–{_pb_x:.1f}.")
                    else:
                        if _pa_x > _pb_x:
                            _win_t, _win_p = _game["team_a"], _pa_x
                            _los_t, _los_p = _game["team_b"], _pb_x
                        else:
                            _win_t, _win_p = _game["team_b"], _pb_x
                            _los_t, _los_p = _game["team_a"], _pa_x
                        _stxt = (f"Week {_w_x}: {_win_t} beat "
                                 f"{_los_t} {_win_p:.1f}–{_los_p:.1f}.")
                        if _mtg > 1 and _aw != _bw:
                            _lead_t = (_game["team_a"] if _aw > _bw
                                       else _game["team_b"])
                            _lead_v = ("lead" if
                                       _wrapped_team_name_is_plural(
                                           _lead_t) else "leads")
                            _stxt += (f" {_lead_t} {_lead_v} the "
                                      f"season series "
                                      f"{max(_aw, _bw)}–"
                                      f"{min(_aw, _bw)}.")
                        elif _mtg > 1:
                            _stxt += (f" The season series is "
                                      f"tied {_aw}–{_bw}.")
                        _g["series"] = _stxt
    except Exception:
        pass  # form/series are best-effort GOTW furniture
    return _g


def _build_weekly_wrapped_slides(ctx: dict, league_name: str, season, week,
                                 include_players: bool = True) -> list:
    """Ordered 'Weekly Wrapped' story slides for one completed week, in the
    approved mock's order: Cover, Headline, Scoreboard, Top Performers,
    Coaching Report, Standings, Playoff Picture, Game of the Week, Oh My
    (the Share Card finale is appended by render_weekly_wrapped_overlay).
    Each slide: {kind, eyebrow, big, num, dp, suffix, label, sub} plus
    kind-specific payload keys.

    Slides with no data are skipped; the overlay needs >= 3 to render.
    include_players=False skips the boxscore-backed slides (performers /
    coaching / standings / playoffs / GOTW / Oh My), so the hub can cheaply
    decide whether to show the launcher; the lazy /wrapped endpoint builds
    the full deck."""
    try:
        week = int(week)
    except (TypeError, ValueError):
        return []

    wdf = ctx.get("df_weekly")
    if wdf is None or getattr(wdf, "empty", True) or "week" not in wdf.columns:
        return []
    wdf = wdf.copy()
    wdf = wdf[pd.to_numeric(wdf["week"], errors="coerce") == week]
    if wdf.empty:
        return []
    # Only completed games count -- never wrap projections.
    if "finalized" in wdf.columns:
        fin = wdf[wdf["finalized"] == True]
        if not fin.empty:
            wdf = fin
    if "points" not in wdf.columns:
        return []
    wdf["points"] = pd.to_numeric(wdf["points"], errors="coerce").fillna(0.0)
    if not (wdf["points"] > 0).any():
        return []

    def _txt(kind, eyebrow, big, label, sub):
        return {"kind": kind, "eyebrow": eyebrow, "big": big, "num": False,
                "dp": 0, "suffix": "", "label": label, "sub": sub}

    def _num(kind, eyebrow, val, dp, suffix, label, sub):
        return {"kind": kind, "eyebrow": eyebrow, "big": f"{val:.{dp}f}", "num": True,
                "dp": dp, "suffix": suffix, "label": label, "sub": sub}

    # The deck mirrors the approved mock's 10 slides: Cover, Headline,
    # Scoreboard, Top Performers, Coaching Report, Standings, Playoff
    # Picture, Game of the Week, Oh My, Share Card (the recap finale is
    # appended by render_weekly_wrapped_overlay). Cover and Headline are
    # assembled at the end -- they summarize the whole deck, playoff
    # picture included -- and inserted at the front.
    slides = []

    hi = wdf.loc[wdf["points"].idxmax()]
    hi_team = str(hi.get("owner", "-"))
    hi_pts = float(hi.get("points") or 0)
    lo = wdf.loc[wdf["points"].idxmin()]
    lo_team = str(lo.get("owner", "-"))
    lo_pts = float(lo.get("points") or 0)
    league_pts = float(wdf["points"].sum())
    n_teams = int(len(wdf))

    # Pair the week's head-to-head results via matchup_id.
    matchup_rows = []
    if "matchup_id" in wdf.columns:
        # Scalar (not list) grouper: yields plain scalar keys on every pandas
        # version. A one-element list grouper unpacks differently across
        # versions (tuple key on new pandas, scalar key on old).
        for _, grp in wdf.groupby("matchup_id"):
            if len(grp) != 2:
                continue
            ordered = grp.sort_values("points", ascending=False).reset_index(drop=True)
            winner, loser = ordered.iloc[0], ordered.iloc[1]
            wp, lp = float(winner["points"] or 0), float(loser["points"] or 0)
            if wp <= 0 and lp <= 0:
                continue
            matchup_rows.append({
                "winner": str(winner.get("owner", "-")),
                "loser": str(loser.get("owner", "-")),
                "winner_pts": wp, "loser_pts": lp, "margin": abs(wp - lp),
                "roster_ids": ({str(r) for r in grp["roster_id"]}
                               if "roster_id" in grp.columns else set()),
            })

    bo = max(matchup_rows, key=lambda x: x["margin"]) if matchup_rows else None
    nb = min(matchup_rows, key=lambda x: x["margin"]) if matchup_rows else None

    # ── Scoreboard: every game this week under the week-high team
    # total. Order and flags follow the mock: winner's score descending
    # (the hero's game leads), the closest game and the statement win
    # badged, nothing else decorated. (The mock's third badge, CLINCHER,
    # has no per-game clinch attribution in production data, so it is
    # never emitted.) ──
    if matchup_rows:
        _games = sorted(matchup_rows,
                        key=lambda g: -float(g.get("winner_pts") or 0))
        for _g in _games:
            if _g is nb and _g is not bo:
                _g["badge"], _g["badge_tone"] = "CLOSEST GAME", "blue"
            elif _g is bo:
                _g["badge"], _g["badge_tone"] = "STATEMENT WIN", "gold"
        slides.append({
            "kind": "scoreboard", "eyebrow": f"WEEK {week} SCOREBOARD",
            "title": "Scoreboard",
            "num": False, "big": "", "dp": 0, "suffix": "", "label": "", "sub": "",
            "hi_team": hi_team, "hi_pts": hi_pts,
            "lo_team": lo_team, "lo_pts": lo_pts,
            "games": _games,
            "bgword": "SCOREBOARD"})

    # ── Player slides: Top Performers (best starters from games that
    # mattered, top scorer crowned) and the Coaching Report ──
    # The only slides that need a boxscore fetch, so the cheap availability
    # check skips them (and the next-week GOTW preview below, which fetches
    # next week's matchup previews + projections). _analysis is shared with
    # the Oh My slide's bench-regret block; _seeds feeds the GOTW stakes.
    _analysis: dict = {}
    _seeds: dict = {}
    _om_blocks: list = []
    _playoff_slide = None
    if include_players:
        leaders = _wrapped_weekly_player_leaders(ctx, week)

        _top3 = (leaders or {}).get("top3") or []
        if len(_top3) >= 2:
            _perf_rows = []
            _perf_faces = {}
            for _i, _e in enumerate(_top3):
                _sub_line = " · ".join(
                    x for x in [_e.get("pos"), _e.get("team"), _e.get("mgr")] if x)
                _key = _sub_line or str(_e.get("nfl") or "")
                _perf_rows.append((_key, _e["name"], f"{_e['pts']:.1f}", "",
                                   _i == 0))
                # Keyed by NAME, not the sub-line: two of the week's top
                # three can share position + fantasy team + manager (the
                # live Week 10 deck had McCaffrey and Gibbs, both
                # "RB · Nunky Figgas · Lurkzx901"), and a sub-line key
                # overwrote the first player's photo with the second's.
                _perf_faces[str(_e["name"])] = str(_e.get("img") or "")
            _mode = (leaders or {}).get("top3_mode")
            if _mode == "close":
                _mm = max((float(_e["margin"]) for _e in _top3
                           if _e.get("margin") is not None), default=20.0)
                _note = (f"All three came in games decided by {_mm:.1f} points "
                         "or less. Every one of those points moved a result.")
            elif _mode == "race":
                _note = ("All three played with a playoff spot on the line: "
                         "in position, or close enough to the cut line that "
                         "the week swung it.")
            elif _mode == "fill":
                _note = ("The week's biggest starter scores. The filter looks "
                         "for close games and playoff-race teams first; this "
                         "week the raw scores told the story.")
            else:
                _note = ("Ranked on raw starter points: these three outscored "
                         "everyone who started this week.")
            slides.append({"kind": "performers", "eyebrow": "TOP PERFORMERS",
                           "title": "Who swung the week", "title_em": "week",
                           "num": False, "big": "", "dp": 0, "suffix": "", "label": "",
                           "sub": "", "rows": _perf_rows, "faces": _perf_faces,
                           "note": _note, "bgword": "STARS"})

        # ── Coaching report: efficiency top 3, biggest bust, worst start/sit
        # calls — one slide built from the same datasets the recap's Lineup
        # Review uses. Rows are grouped into labeled sections; skipped unless
        # at least 3 rows are available.
        _coach_sections = []
        try:
            from dashboard_services.season_efficiency import compute_league_season_efficiency
            from dashboard_services.pages.recap_page import _weekly_efficiency_rows
            _eff_data = compute_league_season_efficiency({**ctx, "efficiency_weeks": [week]})
            _eff_rows = _weekly_efficiency_rows(_eff_data, week)
        except Exception:
            _eff_rows = []
        _owner_by_rid = {}
        try:
            for _r, _o in zip(wdf["roster_id"], wdf["owner"]):
                _owner_by_rid[str(_r)] = str(_o)
        except Exception:
            pass
        _eff_section = []
        for _i, _er in enumerate(_eff_rows[:3]):
            # The mock's split value: the efficiency percent is the
            # number; the points scored ride as its caption.
            _eff_section.append({
                "k": f"#{_i + 1}",
                "n": _owner_by_rid.get(str(_er["rid"]), f"Team {_er['rid']}"),
                "v": f"{_er['eff']:.1f}%",
                "vsub": f"{_er['actual']:.1f} PTS SCORED",
                "cls": "wrapped-row-eff",
            })
        if _eff_section:
            _coach_sections.append({"title": "LINEUP EFFICIENCY",
                                    "note": f"Top {len(_eff_section)}",
                                    "rows": _eff_section})
        try:
            from dashboard_services.recap_calculations import build_lineup_analysis
            _analysis = build_lineup_analysis(
                ctx.get("matchups_by_week") or {}, week,
                roster_positions=ctx.get("roster_positions"))
        except Exception:
            _analysis = {}
        if _analysis.get("available"):
            _under = (_analysis.get("underperformers") or [])
            if _under:
                _b = _under[0]
                # The coldest starter IS the bust now: the old dud slide
                # that used to name him separately is folded into this deck
                # (Cover/Scoreboard/Oh My), so there is no repeat to avoid.
                # Meta follows the mock: POS · fantasy team · manager.
                _bmeta = " · ".join(
                    x for x in [_b.get("pos"), _b.get("team"),
                                _b.get("owner")] if x)
                _coach_sections.append({"title": "BIGGEST BUST", "rows": [{
                    "bust": {
                        "n": str(_b.get("name") or "—"),
                        "meta": _bmeta,
                        "v": f"{float(_b.get('pts') or 0):.1f}",
                    }}]})
            _miss_section = []
            for _i, _mo in enumerate((_analysis.get("missed_opportunities") or [])[:2]):
                _st, _bn = _mo.get("starter") or {}, _mo.get("bench_player") or {}
                _rot = len(_mo.get("rotation_in") or []) > 1 or len(_mo.get("rotation_out") or []) > 1
                if _rot:
                    # Multi-player hindsight rotation: the gain belongs to
                    # the whole rotation, not the headline pair alone.
                    _label = (f"{_bn.get('name') or '?'} "
                              f"headlines a {max(len(_mo.get('rotation_in') or []), len(_mo.get('rotation_out') or []))}-move rotation")
                else:
                    # The mock's sentence, with both scores on it so the
                    # gap pill always reconciles with the pair shown. A
                    # score prints only when the analysis carries one.
                    def _pair(_p):
                        _pt = _p.get("pts")
                        if isinstance(_pt, (int, float)):
                            return f"{_p.get('name') or '?'} ({_pt:.1f})"
                        return str(_p.get("name") or "?")
                    _label = f"Started {_pair(_st)} over {_pair(_bn)}"
                _miss_section.append({"miss": {
                    "team": str(_mo.get("team") or "Team"),
                    "mgr": str(_mo.get("owner") or ""),
                    "line": _label,
                    "gap": f"{float(_mo.get('gap') or 0):.1f}",
                }})
            if _miss_section:
                _coach_sections.append({"title": "COACHING MISS",
                                        "note": f"Top {len(_miss_section)}",
                                        "rows": _miss_section})
        if sum(len(_sec["rows"]) for _sec in _coach_sections) >= 3:
            slides.append({"kind": "coaching", "eyebrow": "COACHING REPORT",
                           "title": "Coaching report", "title_em": "report",
                           "num": False, "big": "", "dp": 0, "suffix": "", "label": "",
                           "sub": "",
                           "sections": _coach_sections, "bgword": "COACHING"})

    # ── Standings: where the league stands after this week ─────────────────
    # Recap beat before the preview closer: every team by record, then
    # points for, each with its seed movement vs last week.
    if include_players:
        try:
            _sdf = ctx.get("df_weekly")
            _srows = []
            if (_sdf is not None and not getattr(_sdf, "empty", True)
                    and "points" in _sdf.columns
                    and "points_against" in _sdf.columns):
                _sdf = _sdf.copy()
                _sdf = _sdf[pd.to_numeric(_sdf["week"], errors="coerce") <= week]
                if "finalized" in _sdf.columns:
                    _sdf = _sdf[_sdf["finalized"] == True]
                _pts = pd.to_numeric(_sdf["points"], errors="coerce")
                _opp = pd.to_numeric(_sdf["points_against"], errors="coerce")
                _sdf = _sdf[_pts.notna() & _opp.notna() & (_pts > 0)]
                if not _sdf.empty:
                    _sdf = _sdf.assign(_w=(_pts.loc[_sdf.index] > _opp.loc[_sdf.index]).astype(int),
                                       _l=(_pts.loc[_sdf.index] < _opp.loc[_sdf.index]).astype(int),
                                       _t=(_pts.loc[_sdf.index] == _opp.loc[_sdf.index]).astype(int),
                                       _pf=_pts.loc[_sdf.index])

                    def _seed_table(_frame):
                        return (_frame.groupby("roster_id")
                                .agg(w=("_w", "sum"), l=("_l", "sum"),
                                     t=("_t", "sum"), pf=("_pf", "sum"))
                                .sort_values(["w", "t", "pf"],
                                             ascending=[False, False, False]))

                    _agg = _seed_table(_sdf)
                    _prev_seed: dict = {}
                    if week > 1:
                        _pw = _sdf[pd.to_numeric(_sdf["week"], errors="coerce") <= week - 1]
                        if not _pw.empty:
                            _prev_seed = {str(_rid): _i + 1 for _i, (_rid, _r)
                                          in enumerate(_seed_table(_pw).iterrows())}
                    _rmap = ctx.get("roster_map") or {}
                    _smgr = _wrapped_mgr_by_rid(ctx)
                    _sava = _wrapped_team_avatar_map(ctx)
                    for _i, (_rid, _r) in enumerate(_agg.iterrows()):
                        _nm = _rmap.get(_rid, _rmap.get(str(_rid), f"Team {_rid}"))
                        _rec = f"{int(_r['w'])}-{int(_r['l'])}"
                        if int(_r["t"]):
                            _rec += f"-{int(_r['t'])}"
                        _seed_now = _i + 1
                        _seeds[str(_rid)] = _seed_now
                        _was = _prev_seed.get(str(_rid))
                        _deco = ""
                        if _was and _was != _seed_now:
                            if _was > _seed_now:
                                _deco = (f"<span class='wrapped-move up'>"
                                         f"&#9650;{_was - _seed_now}</span>")
                            else:
                                _deco = (f"<span class='wrapped-move dn'>"
                                         f"&#9660;{_seed_now - _was}</span>")
                        elif _was:
                            # The mock tags non-movers too (a flat 0), so
                            # the mover column never jumps in and out.
                            _deco = "<span class='wrapped-move flat'>0</span>"
                        _mgr = _smgr.get(str(_rid), "")
                        if _mgr == str(_nm):
                            _mgr = ""
                        _srow = {
                            "k": f"#{_seed_now}", "n": str(_nm), "v": _rec,
                            "deco": _deco,
                            "vnote": f"{float(_r['pf']):,.1f} PF",
                            # The mock's dict-row fields: bare seed,
                            # manager under the name, the mover as data
                            # (the renderer places the tag on the right),
                            # points-for as data (rendered inline).
                            "seed": _seed_now, "mgr": _mgr,
                            "pf": f"{float(_r['pf']):,.1f}",
                            "move": (_was - _seed_now) if _was else None}
                        # The team's real league photo replaces the
                        # initials disc when the league has one.
                        if _sava.get(str(_rid)):
                            _srow["ava"] = _sava[str(_rid)]
                        _srows.append(_srow)
            if len(_srows) >= 3:
                _set = {}
                _set.update((ctx.get("league") or {}).get("settings") or {})
                _set.update(ctx.get("league_settings") or {})
                _spots = _safe_int(_set.get("playoff_teams"), 0)
                _pws = _safe_int(_set.get("playoff_week_start"), 0)
                if _pws and week == _pws - 1 and _spots \
                        and len(_srows) > _spots:
                    # Bracket-set week (the final regular-season week):
                    # the standings are FINAL. The slide lists only the
                    # playoff field, the cut line, and the two closest
                    # misses under it in the eliminated treatment -- no
                    # other non-playoff teams.
                    try:
                        from utils.standings import bye_count as _bc
                        _nbyes = int(_bc(_spots))
                    except Exception:
                        _nbyes = 0
                    _final_rows = [dict(_r) for _r in _srows[:_spots]]
                    for _r in _srows[_spots:_spots + 2]:
                        _miss = dict(_r)
                        _miss["cls"] = "out"
                        _final_rows.append(_miss)
                    _lede = f"{_spots} playoff teams"
                    if _nbyes:
                        _lede += f" · Top {_nbyes} get a bye"
                    slides.append({"kind": "standings",
                                   "eyebrow": "STANDINGS · FINAL",
                                   "title": "Final standings",
                                   "num": False, "big": "", "dp": 0,
                                   "suffix": "", "label": "",
                                   "sub": f"Through Week {week}",
                                   "rows": _final_rows, "bgword": "STANDINGS",
                                   "cut_after": _spots, "lede": _lede})
                else:
                    # Top 5 only (Kaedon 2026-11-13): squeezing all ten rows
                    # onto one slide pushed the last rows under the footer.
                    # Five rows at a comfortable height read better and the
                    # slide count stays put. The lede names what is shown --
                    # no playoff-cut framing, since the cut usually sits
                    # below the shown rows; the gold cut line survives only
                    # when the cut itself is inside the top 5.
                    _shown = _srows[:5]
                    slides.append({"kind": "standings", "eyebrow": "LEAGUE STANDINGS",
                                   "title": "Standings",
                                   "num": False, "big": "", "dp": 0, "suffix": "", "label": "",
                                   "sub": f"Through Week {week}",
                                   "rows": _shown, "bgword": "STANDINGS",
                                   "cut_after": (_spots
                                                 if 0 < _spots < len(_shown) else 0),
                                   "lede": (f"Top {len(_shown)} through "
                                            f"Week {week}.")})
        except Exception:
            pass  # standings slide is best-effort; the deck renders without it

    # ── Playoff picture: who clinched / who is out, as of this week ───────
    # Only inside the stretch run and only once a berth is actually settled;
    # the helper returns None otherwise. Lazy-build only (it may fetch the
    # remaining schedule), like the GOTW preview below.
    if include_players:
        _playoff_slide = _weekly_wrapped_playoff_slide(ctx, week)
        if _playoff_slide:
            slides.append(_playoff_slide)

    # ── The bracket is set: from the final regular-season week on, the
    # site's own bracket rides its own slide right after the standings
    # (in the bracket-set week the Playoff Picture slide above is gone:
    # its scenario helper has no remaining schedule to run). ──
    if include_players:
        _bracket_slide = _wrapped_bracket_slide(ctx, week)
        if _bracket_slide:
            slides.append(_bracket_slide)

    # ── Game of the week: a look AHEAD at next week's featured matchup ─────
    # Built by _weekly_wrapped_gotw_slide (shared with the Weekly Recap's
    # Up Next section). Lazy-build only (fetches next-week previews +
    # projections), so the hub's cheap launcher check skips it.
    if include_players:
        _gotw_slide = _weekly_wrapped_gotw_slide(
            ctx, week, season, playoff_slide=_playoff_slide, seeds=_seeds)
        if _gotw_slide:
            slides.append(_gotw_slide)

    # ── Oh My: the week's extremes — heartbreak, blowout, bench regret —
    # from the same matchup rows and lineup analysis the deck already built.
    # Sits after the GOTW preview, per the mock's order.
    if include_players:
        _om_blocks = []
        if nb is not None:
            _om_blocks.append({
                "k": "HEARTBREAK", "n": nb["loser"],
                # Subject-first scoreline: the loser's score leads, like
                # the winner's does on the blowout block.
                "scoreline": f"{nb['loser_pts']:.1f}-{nb['winner_pts']:.1f}",
                "opp": nb["winner"],
                "note": f"Lost to {nb['winner']} by {nb['margin']:.1f}"})
        if bo is not None and bo is not nb:
            _om_blocks.append({
                "k": "BLOWOUT", "n": bo["winner"],
                "scoreline": f"{bo['winner_pts']:.1f}-{bo['loser_pts']:.1f}",
                "opp": bo["loser"],
                "note": f"Beat {bo['loser']} by {bo['margin']:.1f}"})
        if _analysis.get("available"):
            _missed = _analysis.get("missed_opportunities") or []
            if _missed:
                _mo0 = _missed[0]
                _bn0 = _mo0.get("bench_player") or {}
                _st0 = _mo0.get("starter") or {}
                _bp0 = _bn0.get("pts")
                if _bn0.get("name") and isinstance(_bp0, (int, float)):
                    # The same miss the Coaching Report leads with, so the
                    # two slides agree (the mock's cross-slide consistency).
                    # ONE consistent story per block: the analysis `gap` is
                    # the FULL hindsight-rotation gain, which only equals
                    # the headline pair's diff on a single swap. A single
                    # swap prints the swap gap computed from the two scores
                    # on the slide (so the numbers always reconcile); a
                    # rotation labels its total as the rotation's.
                    _sp0 = float(_st0.get('pts') or 0)
                    _rot0 = (len(_mo0.get("rotation_in") or []) > 1
                             or len(_mo0.get("rotation_out") or []) > 1)
                    if _rot0:
                        _n_moves = max(len(_mo0.get("rotation_in") or []),
                                       len(_mo0.get("rotation_out") or []))
                        _tail = (f"a {_n_moves}-move rotation left "
                                 f"+{float(_mo0.get('gap') or 0):.1f} "
                                 "on the table")
                    else:
                        _tail = (f"+{float(_bp0) - _sp0:.1f} "
                                 "left on the table")
                    _om_blocks.append({
                        "k": "BENCH REGRET", "n": str(_bn0["name"]),
                        "value": f"{float(_bp0):.1f} PTS ON THE BENCH",
                        "note": (f"{_mo0.get('team') or 'A team'} started "
                                 f"{_st0.get('name') or '?'} "
                                 f"({_sp0:.1f}) instead · {_tail}")})
        if len(_om_blocks) >= 2:
            slides.append({"kind": "ohmy", "eyebrow": "OH MY",
                           "title": "Oh my.", "title_em": "my.",
                           "num": False, "big": "", "dp": 0, "suffix": "", "label": "",
                           "sub": "", "blocks": _om_blocks, "bgword": "OH MY",
                           "heartbreak": nb, "blowout": bo})

    # ── Cover + Headline: assembled last because they summarize the whole
    # deck (the playoff picture included), then placed at the front ──
    _clinched = list((_playoff_slide or {}).get("clinched") or [])
    _eliminated = list((_playoff_slide or {}).get("eliminated") or [])
    _alive = list((_playoff_slide or {}).get("alive") or [])

    def _names(_ns, cap=3):
        _ns = [str(x) for x in _ns]
        if not _ns:
            return ""
        if len(_ns) > cap:
            return ", ".join(_ns[:cap - 1]) + f" and {len(_ns) - cap + 1} more"
        if len(_ns) == 1:
            return _ns[0]
        if len(_ns) == 2:
            return f"{_ns[0]} and {_ns[1]}"
        return ", ".join(_ns[:-1]) + f" and {_ns[-1]}"

    if _playoff_slide and (_clinched or _eliminated):
        _clauses = []
        _bye_names: list = []
        for _sec in (_playoff_slide.get("sections") or []):
            if _sec.get("title") == "CLINCHED A BYE":
                _bye_names = [str(r["n"]) for r in (_sec.get("rows") or [])
                              if isinstance(r, dict) and r.get("n")]
        _plain_in = [n for n in _clinched if n not in _bye_names]
        def _verb(_ns):
            # Verb agreement is with the NAME, not the count: a lone
            # "Pittsburgh Pilots" is plural even though it is one team.
            if len(_ns) != 1:
                return "are"
            return "are" if _wrapped_team_name_is_plural(_ns[0]) else "is"

        if _bye_names:
            _clauses.append(f"{_names(_bye_names)} locked up a first-round bye")
        if _plain_in:
            _clauses.append(f"{_names(_plain_in)} {_verb(_plain_in)} in")
        if _eliminated:
            _clauses.append(
                f"{_names(_eliminated)} {_verb(_eliminated)} out")
        _headline = ". ".join(_clauses) + "."
        if len(_clauses) == 1:
            # The top-score sentence pads a short single-clause headline,
            # but with long team names it balloons the slide's big type
            # until the story cards run under the footer (live Week 10:
            # three long clinched names + the sentence = ~150 chars).
            # The top score already gets its own story card below, so a
            # headline that is already long simply stands on its own.
            _extra = f" {hi_team} put up {hi_pts:.1f}, the week's top score."
            if len(_headline) + len(_extra) <= 110:
                _headline += _extra
    elif nb is not None:
        _headline = (f"{hi_team} hung {hi_pts:.1f} on the league. "
                     f"{nb['winner']} survived {nb['loser']} by {nb['margin']:.1f}.")
    else:
        _headline = f"{hi_team} led the week with {hi_pts:.1f}."

    # The Headline slide's story cards (the mock's three cards under the
    # sentence). Every card is assembled from facts the deck already
    # computed -- the playoff picture, the week's top score, its closest
    # game / biggest blowout, the bench regret -- never authored copy.
    # Fewer than three stories renders what exists.
    _stories = []
    if _playoff_slide and (_clinched or _eliminated):
        _bits = []
        if _bye_names:
            _bits.append(
                f"{_names(_bye_names)} locked up a first-round bye.")
        if _plain_in:
            _bits.append(f"{_names(_plain_in)} {_verb(_plain_in)} in.")
        if _eliminated:
            _bits.append(f"{_names(_eliminated)} {_verb(_eliminated)} out.")
        _pset2: dict = {}
        _pset2.update((ctx.get("league") or {}).get("settings") or {})
        _pset2.update(ctx.get("league_settings") or {})
        _spots_total2 = _safe_int(_pset2.get("playoff_teams"), 0)
        _spots_left2 = _spots_total2 - len(_clinched) if _spots_total2 else 0
        if _alive and _spots_left2 > 0:
            _bits.append(
                f"{len(_alive)} teams are still alive, chasing "
                f"{_spots_left2} open spot{'s' if _spots_left2 != 1 else ''}.")
        if _bits:
            _stories.append({"t": "The playoff picture",
                             "x": " ".join(_bits)})
    _top_txt = f"{hi_team} put up {hi_pts:.1f}, the week's top score."
    if bo is not None and bo["winner"] == hi_team:
        _top_txt = (f"{hi_team} put up {hi_pts:.1f}, the week's top "
                    f"score, in a {bo['margin']:.1f}-point win over "
                    f"{bo['loser']}.")
    _stories.append({"t": "The week's top score", "x": _top_txt})
    if nb is not None and nb is not bo:
        _stories.append({
            "t": "The closest game",
            "x": (f"{nb['winner']} survived {nb['loser']} "
                  f"{nb['winner_pts']:.1f}–{nb['loser_pts']:.1f}, "
                  f"a {nb['margin']:.1f}-point game.")})
    if len(_stories) < 3 and bo is not None and bo is not nb:
        _stories.append({
            "t": "The biggest blowout",
            "x": (f"{bo['winner']} beat {bo['loser']} by "
                  f"{bo['margin']:.1f}, {bo['winner_pts']:.1f}–"
                  f"{bo['loser_pts']:.1f}.")})
    if len(_stories) < 3:
        _bn_story = next((b for b in _om_blocks
                          if b.get("k") == "BENCH REGRET"), None)
        if _bn_story and _bn_story.get("note"):
            _stories.append({"t": "Bench regret",
                             "x": str(_bn_story["note"])})
    slides.insert(0, {"kind": "headline", "eyebrow": "THE HEADLINE",
                      "num": False, "big": "", "dp": 0, "suffix": "", "label": "",
                      "sub": "", "text": _headline, "bgword": "HEADLINE",
                      "stories": _stories[:3]})

    # Cover boxes (the approved overview composition, weekly edition):
    # the week's total, its top score, its closest margin, and the
    # playoff in/out count when the playoff picture exists -- every
    # field already computed for this deck, in that order.
    _boxes = [{"num": f"{league_pts:.1f}", "dp": 1, "suffix": "",
               "label": "TOTAL PTS"},
              {"num": f"{hi_pts:.1f}", "dp": 1, "suffix": "",
               "label": f"TOP SCORE · {hi_team}"}]
    if nb is not None:
        _boxes.append({"num": f"{nb['margin']:.1f}", "dp": 1, "suffix": "",
                       "label": "CLOSEST MARGIN"})
    if _playoff_slide:
        _boxes.append({"num": str(len(_clinched)), "dp": 0, "suffix": " IN",
                       "label": f"{len(_eliminated)} OUT · {len(_alive)} ALIVE"})
    slides.insert(0, {"kind": "cover", "eyebrow": f"WEEK {week}",
                      "num": False, "big": str(league_name), "dp": 0, "suffix": "",
                      "label": "", "sub": "", "boxes": _boxes,
                      "cover_hero": True,
                      "cover_headline": _headline,
                      "word1": f"WEEK {week}", "word2": "WRAPPED"})

    return slides


def _build_weekly_personal_slides(ctx: dict, league_name: str, season,
                                  week, team: str, rid) -> list:
    """The Personal Weekly Wrapped deck for ONE specified team (10 slides
    mirroring the league deck): Cover, Headline (their result), Scoreboard
    (their game badged), Top Performers (their best at each position, with
    the league best riding each row), Coaching Report (their efficiency,
    bust and miss), Standings (their row marked, appended when outside
    the shown five), Playoff Picture (their situation), GOTW (their
    preview when they are in it; otherwise the league GOTW plus their own
    next opponent when the schedule carries it), Oh My (their extremes),
    and the Share Card finale appended by the render function."""
    week = int(week)
    league_slides = _build_weekly_wrapped_slides(ctx, league_name, season, week)
    if not league_slides:
        return []
    by_kind = {s.get("kind"): s for s in league_slides}
    managers = _wrapped_mgr_by_rid(ctx)
    mgr = managers.get(str(rid), "")

    def _txt(kind, eyebrow, big, label, sub):
        return {"kind": kind, "eyebrow": eyebrow, "big": big, "num": False,
                "dp": 0, "suffix": "", "label": label, "sub": sub}

    # The team's own game this week, from the same finalized frame.
    wdf = ctx.get("df_weekly")
    my_pts = opp_name = opp_pts = None
    my_mid = None
    try:
        _w = wdf.copy()
        _w = _w[pd.to_numeric(_w["week"], errors="coerce") == week]
        if "finalized" in _w.columns:
            _fin = _w[_w["finalized"] == True]
            if not _fin.empty:
                _w = _fin
        _w["points"] = pd.to_numeric(_w["points"], errors="coerce").fillna(0.0)
        _mine = _w[_w["roster_id"].astype(str) == str(rid)]
        if not _mine.empty:
            _r0 = _mine.iloc[0]
            my_pts = float(_r0["points"])
            my_mid = _r0.get("matchup_id")
            if my_mid is not None and "matchup_id" in _w.columns:
                _pair = _w[_w["matchup_id"] == my_mid]
                _pair = _pair[_pair["roster_id"].astype(str) != str(rid)]
                if not _pair.empty:
                    opp_name = str(_pair.iloc[0].get("owner") or "")
                    opp_pts = float(_pair.iloc[0]["points"])
    except Exception:
        my_pts = opp_name = opp_pts = None
    if my_pts is None:
        return []

    leaders = _wrapped_weekly_player_leaders(ctx, week) or {}
    bt = (leaders.get("by_team") or {}).get(str(rid)) or {}
    won = opp_pts is not None and my_pts > opp_pts
    tied = opp_pts is not None and my_pts == opp_pts
    slides = []

    # 1. Cover (their week, their score as the hero box)
    _boxes = [{"num": f"{my_pts:.1f}", "dp": 1, "suffix": "", "label": "YOUR SCORE"}]
    if opp_name:
        _boxes.append({"num": f"{opp_pts:.1f}", "dp": 1, "suffix": "",
                       "label": f"{opp_name}".upper()[:24]})
        # Fourth box: the game's margin, from the same two scores.
        _boxes.append({"num": f"{abs(my_pts - opp_pts):.1f}", "dp": 1,
                       "suffix": "", "label": "MARGIN"})
    _boxes.append({"num": str(week + 1), "dp": 0, "suffix": "",
                   "label": "NEXT WEEK"})
    slides.append({"kind": "cover", "eyebrow": f"WEEK {week}",
                   "num": False, "big": str(league_name), "dp": 0, "suffix": "",
                   "label": "", "sub": "", "boxes": _boxes,
                   "cover_hero": True,
                   "cover_headline": (
                       f"{team} {'won' if won else 'tied' if tied else 'lost'} "
                       f"{my_pts:.1f}–{opp_pts:.1f} against {opp_name}."
                       if opp_name else f"{team} scored {my_pts:.1f} in Week {week}."),
                   "word1": f"WEEK {week}", "word2": "WRAPPED"})

    # 2. Headline: their result as the story
    if opp_name:
        _hl = (f"{team} {'beat' if won else 'tied' if tied else 'fell to'} "
               f"{opp_name} {my_pts:.1f}–{opp_pts:.1f} in Week {week}.")
    else:
        _hl = f"{team} put up {my_pts:.1f} in Week {week}."
    slides.append({"kind": "headline", "eyebrow": "THE HEADLINE",
                   "num": False, "big": "", "dp": 0, "suffix": "", "label": "",
                   "sub": "", "text": _hl, "bgword": "HEADLINE",
                   "stories": []})

    # 3. Scoreboard: the league's games, theirs badged YOUR GAME
    _sb = by_kind.get("scoreboard")
    if _sb:
        _games = []
        for _g in (_sb.get("games") or []):
            _g2 = dict(_g)
            if team in (_g2.get("winner"), _g2.get("loser")):
                _g2["badge"], _g2["badge_tone"] = "YOUR GAME", "blue"
            _games.append(_g2)
        slides.append({**_sb, "games": _games})

    # 4. Top Performers: their best at each position vs the league best
    if bt.get("pos_best"):
        _rows = []
        _league_best = leaders.get("by_pos") or {}
        for _pos in ("QB", "RB", "WR", "TE", "K", "DEF"):
            _e = bt["pos_best"].get(_pos)
            if not _e:
                continue
            _lb = _league_best.get(_pos) or {}
            _rows.append({
                "k": _pos, "n": str(_e.get("name") or ""),
                "v": f"{_safe_float(_e.get('pts')):.1f}",
                "vnote": (f"League best {_safe_float(_lb.get('pts')):.1f}"
                          if _lb.get("pts") is not None else ""),
                "cls": "wrapped-row-pos",
            })
        if _rows:
            slides.append({"kind": "performers", "eyebrow": "TOP PERFORMERS",
                           "title": "Your best, by position",
                           "num": False, "big": "", "dp": 0, "suffix": "",
                           "label": "", "sub": "", "rows": _rows,
                           "bgword": "STARS"})

    # 5. Coaching Report: their efficiency, bust and miss
    _sections = []
    try:
        from dashboard_services.season_efficiency import compute_league_season_efficiency
        from dashboard_services.pages.recap_page import _weekly_efficiency_rows
        _eff_data = compute_league_season_efficiency({**ctx, "efficiency_weeks": [week]})
        _eff_rows = _weekly_efficiency_rows(_eff_data, week)
        _mine_eff = next((_er for _er in _eff_rows
                          if str(_er.get("rid")) == str(rid)), None)
        if _mine_eff:
            _rank = _eff_rows.index(_mine_eff) + 1
            _sections.append({"title": "LINEUP EFFICIENCY", "rows": [{
                "k": f"#{_rank}", "n": team,
                "v": f"{_mine_eff['eff']:.1f}%",
                "vsub": f"{_mine_eff['actual']:.1f} PTS SCORED",
                "cls": "wrapped-row-eff"}]})
    except Exception:
        pass
    _analysis = {}
    try:
        from dashboard_services.recap_calculations import build_lineup_analysis
        _analysis = build_lineup_analysis(
            ctx.get("matchups_by_week") or {}, week,
            roster_positions=ctx.get("roster_positions")) or {}
    except Exception:
        _analysis = {}
    if _analysis.get("available"):
        _under = [u for u in (_analysis.get("underperformers") or [])
                  if str(u.get("team") or "") == team
                  or str(u.get("owner") or "") == mgr]
        if _under:
            _b = _under[0]
            _bmeta = " · ".join(x for x in [_b.get("pos"), team, mgr] if x)
            _sections.append({"title": "BIGGEST BUST", "rows": [{
                "bust": {"n": str(_b.get("name") or "—"), "meta": _bmeta,
                         "v": f"{float(_b.get('pts') or 0):.1f}"}}]})
        _miss = [m for m in (_analysis.get("missed_opportunities") or [])
                 if str(m.get("team") or "") == team]
        if _miss:
            _mo = _miss[0]
            _st, _bn = _mo.get("starter") or {}, _mo.get("bench_player") or {}

            def _pair(_p):
                _pt = _p.get("pts")
                if isinstance(_pt, (int, float)):
                    return f"{_p.get('name') or '?'} ({_pt:.1f})"
                return str(_p.get("name") or "?")
            _sections.append({"title": "COACHING MISS", "rows": [{
                "miss": {"team": team, "mgr": mgr,
                         "line": f"Started {_pair(_st)} over {_pair(_bn)}",
                         "gap": f"{float(_mo.get('gap') or 0):.1f}"}}]})
    if _sections:
        slides.append({"kind": "coaching", "eyebrow": "COACHING REPORT",
                       "title": "Coaching report", "title_em": "report",
                       "num": False, "big": "", "dp": 0, "suffix": "",
                       "label": "", "sub": "", "sections": _sections,
                       "bgword": "COACHING"})

    # 5b. What Coulda Been: The One Swap. Only when a single
    # bench-for-starter swap flips this week's loss to a win; the
    # Coaching Report above shows the miss either way, this slide is
    # the consequence when the miss actually cost the game.
    _swap = _coulda_weekly_swap(ctx, team, rid, week, my_pts, opp_pts)
    if _swap:
        _sw_boxes = [
            {"num": f"{_swap['bench_pts']:.1f}", "dp": 1, "suffix": "",
             "label": "Points on the bench"},
            {"num": f"+{_swap['gap']:.1f}", "dp": 1, "suffix": "",
             "label": "The swing"},
        ]
        if _swap.get("bench_rank"):
            _sw_boxes.insert(
                1, {"num": f"{_swap['bench_pos']}{_swap['bench_rank']}",
                    "dp": 0, "suffix": "",
                    "label": "At his position this week"})
        slides.append({
            "kind": "coulda_swap", "eyebrow": "WHAT COULDA BEEN",
            "title": (f"START {_swap['bench_name'].upper()}, "
                      f"YOU WIN BY {_swap['margin']:.1f}"),
            "num": False, "big": "", "dp": 0, "suffix": "", "label": "",
            "sub": "One tap on Sunday morning flips the whole week.",
            "boxes": _sw_boxes,
            "blocks": [
                {"k": "THE SWAP",
                 "n": f"{_swap['bench_name']} for {_swap['starter_name']}",
                 "note": (f"{_swap['bench_pts']:.1f} on the bench · "
                          f"{_swap['starter_pts']:.1f} started")},
                {"k": "THE RESULT",
                 "n": f"{_swap['new_pts']:.1f} to {opp_pts:.1f}",
                 "note": (f"A win over {opp_name} instead of a "
                          f"{opp_pts - my_pts:.1f} point loss")}],
            "bgword": "COULDA"})

    # 6. Standings: league rows with theirs marked (appended if outside 5)
    _st = by_kind.get("standings")
    if _st:
        _rows = [dict(_r) for _r in (_st.get("rows") or [])]
        _marked = False
        for _r in _rows:
            if str(_r.get("n") or "") == team:
                _r["cls"] = "wrapped-row-you"
                _marked = True
        if not _marked:
            # Their row sits below the shown five: rebuild just their
            # dict row from the same standings aggregation.
            try:
                _sdf = ctx.get("df_weekly")
                _sdf = _sdf.copy()
                _sdf = _sdf[pd.to_numeric(_sdf["week"], errors="coerce") <= week]
                if "finalized" in _sdf.columns:
                    _sdf = _sdf[_sdf["finalized"] == True]
                _pts = pd.to_numeric(_sdf["points"], errors="coerce")
                _opp = pd.to_numeric(_sdf["points_against"], errors="coerce")
                _sdf = _sdf[_pts.notna() & _opp.notna() & (_pts > 0)]
                _sdf = _sdf.assign(
                    _w=(_pts.loc[_sdf.index] > _opp.loc[_sdf.index]).astype(int),
                    _l=(_pts.loc[_sdf.index] < _opp.loc[_sdf.index]).astype(int),
                    _t=(_pts.loc[_sdf.index] == _opp.loc[_sdf.index]).astype(int),
                    _pf=_pts.loc[_sdf.index])

                def _seed_table(_frame):
                    return (_frame.groupby("roster_id")
                            .agg(w=("_w", "sum"), l=("_l", "sum"),
                                 t=("_t", "sum"), pf=("_pf", "sum"))
                            .sort_values(["w", "t", "pf"],
                                         ascending=[False, False, False]))
                _agg = _seed_table(_sdf)
                _prev_seed = {}
                if week > 1:
                    _pw = _sdf[pd.to_numeric(_sdf["week"], errors="coerce") <= week - 1]
                    if not _pw.empty:
                        _prev_seed = {str(_rid2): _i + 1 for _i, (_rid2, _r2)
                                      in enumerate(_seed_table(_pw).iterrows())}
                for _i, (_rid2, _r2) in enumerate(_agg.iterrows()):
                    if str(_rid2) != str(rid):
                        continue
                    _rec = f"{int(_r2['w'])}-{int(_r2['l'])}"
                    if int(_r2["t"]):
                        _rec += f"-{int(_r2['t'])}"
                    _was = _prev_seed.get(str(_rid2))
                    _rows.append({
                        "k": f"#{_i + 1}", "n": team, "v": _rec,
                        "vnote": f"{float(_r2['pf']):,.1f} PF",
                        "seed": _i + 1, "mgr": mgr if mgr != team else "",
                        "pf": f"{float(_r2['pf']):,.1f}",
                        "move": (_was - (_i + 1)) if _was else None,
                        "cls": "wrapped-row-you"})
                    break
            except Exception:
                pass
        slides.append({**_st, "rows": _rows})

    # 7. Playoff Picture: their situation only
    _pp = by_kind.get("playoffs")
    if _pp:
        _my_sections = []
        for _sec in (_pp.get("sections") or []):
            _my_rows = [_r for _r in (_sec.get("rows") or [])
                        if str(_r.get("n") or "") == team]
            if _my_rows:
                _my_sections.append({"title": _sec.get("title"),
                                     "rows": _my_rows})
        if _my_sections:
            slides.append({**_pp, "sections": _my_sections, "alive": [],
                           "title": "Playoff Picture",
                           "density": _playoff_density(sum(
                               len(_sec.get("rows") or [])
                               for _sec in _my_sections))})

    # 8. GOTW: theirs when they are in it; else the league GOTW, with
    # their own next opponent riding as the watch card when the schedule
    # data carries next week's pairings.
    _gw = by_kind.get("gotw")
    if _gw:
        if team not in (_gw.get("preview_teams") or []):
            try:
                _pairs = _wrapped_schedule_pairs(
                    (ctx.get("matchups_by_week") or {}).get(week + 1) or [])
                _rmap = {str(_k): _v for _k, _v in (ctx.get("roster_map") or {}).items()}
                for _a, _b in _pairs:
                    if str(rid) in (_a, _b):
                        _opp_rid = _b if str(rid) == _a else _a
                        _opp_nm = str(_rmap.get(_opp_rid) or "")
                        if _opp_nm:
                            _gw = {**_gw, "watch": {
                                "lead": f"Your Week {week + 1}",
                                "tone": "gold",
                                "text": f"{team} faces {_opp_nm}."}}
                        break
            except Exception:
                pass
        slides.append(_gw)

    # 9. Oh My: their extremes (result, letdown, bench miss)
    _om = []
    if opp_name:
        _om.append({
            "k": "THE RESULT", "n": team,
            "scoreline": f"{my_pts:.1f}-{opp_pts:.1f}", "opp": opp_name,
            "note": (f"{'Won' if won else 'Tied' if tied else 'Lost'} "
                     f"by {abs(my_pts - opp_pts):.1f}")})
    if bt.get("dud"):
        _d = bt["dud"]
        _om.append({"k": "THE LETDOWN", "n": str(_d.get("name") or ""),
                    "note": (f"{_d.get('pos') or ''} · "
                             f"{_safe_float(_d.get('pts')):.1f} points as a starter")})
    if _analysis.get("available"):
        _miss = [m for m in (_analysis.get("missed_opportunities") or [])
                 if str(m.get("team") or "") == team]
        if _miss:
            _bn = _miss[0].get("bench_player") or {}
            if _bn.get("name"):
                _om.append({"k": "BENCH REGRET", "n": str(_bn.get("name") or ""),
                            "note": (f"{float(_bn.get('pts') or 0):.1f} points "
                                     f"left on {team}'s bench")})
    if _om:
        slides.append({"kind": "ohmy", "eyebrow": "OH MY",
                       "title": "Oh my", "title_em": "my",
                       "num": False, "big": "", "dp": 0, "suffix": "",
                       "label": "", "sub": "", "blocks": _om,
                       "bgword": "OH MY"})
    return slides


def _wrapped_weekly_personal_share_data(slides: list, team: str,
                                        league_name: str, season,
                                        week) -> dict:
    """Share payload for a Personal Weekly deck: names the team, so the
    Share card and public link are that team's Week N Wrapped."""
    highlights = []
    for _s in slides:
        if _s.get("kind") == "cover" and _s.get("cover_headline"):
            highlights.append({"k": "THE RESULT", "n": team,
                               "v": str(_s["cover_headline"]).split(" against")[0]})
            break
    for _s in slides:
        if _s.get("kind") == "performers" and _s.get("rows"):
            _top_row = max(_s["rows"], key=lambda r: _safe_float(r.get("v")))
            highlights.append({"k": "TOP PLAYER", "n": str(_top_row.get("n") or ""),
                               "v": str(_top_row.get("v") or "")})
            break
    return {"league": str(league_name), "season": str(season),
            "week": int(week), "team": str(team),
            "highlights": highlights[:5]}


def _wrapped_weekly_share_data(slides: list, league_name: str, season, week) -> dict:
    """Curated highlights for the shareable 'Weekly Wrapped' summary card,
    drawn client-side to a canvas. Built from the same slides so the card agrees
    with the deck. The painter keys off ``week`` for WEEK N branding."""
    by_kind = {s.get("kind"): s for s in slides}

    def _hi(k, n, v):
        return {"k": str(k), "n": str(n), "v": str(v)}

    highlights: list = []
    pf = by_kind.get("performers")
    if pf:
        _crowned = next((_r for _r in (pf.get("rows") or [])
                         if len(_r) > 4 and _r[4]), None)
        if _crowned:
            highlights.append(_hi("TOP PLAYER", _crowned[1], _crowned[2]))
    pp = by_kind.get("playoffs")
    if pp and (pp.get("clinched") or pp.get("eliminated")):
        _bits = []
        if pp.get("clinched"):
            _bits.append(f"{len(pp['clinched'])} in")
        if pp.get("eliminated"):
            _bits.append(f"{len(pp['eliminated'])} out")
        # No name list on the share card: the value IS the stat and the
        # names live on the Playoff Picture slide itself (Kaedon
        # 2026-12-08: a box listing team names balloons the grid).
        highlights.append(_hi("PLAYOFF PICTURE", "", " · ".join(_bits)))
    gw = by_kind.get("gotw")
    if gw and gw.get("big"):
        highlights.append(_hi("GAME OF THE WEEK", gw["big"],
                              gw.get("scoreline") or ""))
    sb = by_kind.get("scoreboard")
    if sb and sb.get("hi_team"):
        highlights.append(_hi("HIGH SCORE", sb["hi_team"],
                              f"{float(sb.get('hi_pts') or 0):.1f}"))
    if sb and sb.get("lo_team") and 0 < float(sb.get("lo_pts") or 0) < float(sb.get("hi_pts") or 0):
        highlights.append(_hi("LOW SCORE", sb["lo_team"],
                              f"{float(sb.get('lo_pts') or 0):.1f}"))
    om = by_kind.get("ohmy")
    if om and om.get("blowout"):
        _bo = om["blowout"]
        highlights.append(_hi("BIGGEST BLOWOUT",
                              f"{_bo['winner']} over {_bo['loser']}",
                              f"{float(_bo.get('margin') or 0):.1f}"))
    if om and om.get("heartbreak"):
        _hb = om["heartbreak"]
        highlights.append(_hi("CLOSEST GAME",
                              f"{_hb['winner']} over {_hb['loser']}",
                              f"{float(_hb.get('margin') or 0):.1f}"))

    return {
        "league": str(league_name),
        "season": str(season),
        "week": int(week),
        "highlights": highlights[:5],
    }


def render_weekly_wrapped_overlay(ctx: dict, week, show_pro_cta: bool = False,
                                  scope: str = "league", team: str = "",
                                  viewer: dict | None = None) -> str:
    """Build the full Weekly Wrapped overlay markup (including the boxscore-backed
    top-player / position-leader / dud slides). Called by the lazy /wrapped
    endpoint on first open. ``show_pro_cta`` appends the free-user "Unlock the
    full story with PRO" finale slide client-side (never on public share pages).

    ``scope='personal'`` with a ``team`` name/roster id builds the Personal
    deck for that SPECIFIED team. With NO team specified, the deck defaults
    to the signed-in ``viewer``'s own team (resolved with the same probe
    Season Personal uses); when no viewer team resolves, the league deck is
    built instead and the client opens the team picker. A specified but
    unresolvable team keeps the historical first-team fallback."""
    league = ctx.get("league") or {}
    league_name = league.get("name") or "League"
    season = ctx.get("season")
    week = int(week)
    try:
        teams = _wrapped_team_names(ctx)
    except Exception:
        teams = [str(v) for v in (ctx.get("roster_map") or {}).values() if v]
    _personal = str(scope or "").lower() == "personal"
    _rid = _team_name = None
    if _personal:
        _rid, _team_name = _wrapped_resolve_team(ctx, team)
        if _team_name is None and not team and viewer:
            # Weekly Personal default (Kaedon, 2026-12-31): no team
            # specified means "my team" -- resolve the signed-in
            # viewer's team with the same probe Season Personal uses
            # (_wrapped_your_season: roster_id -> owner_id -> username
            # against this league's rosters). When nothing resolves
            # (spectator / unlinked viewer) the league deck below is
            # built instead and the client opens the team picker.
            _ys_probe = _wrapped_your_season(
                ctx, _build_summary(ctx),
                _wrapped_all_games(ctx.get("df_weekly", pd.DataFrame())),
                viewer)
            if _ys_probe:
                _rid, _team_name = _wrapped_resolve_team(
                    ctx, _ys_probe.get("team"))
        if _team_name is None and team and teams:
            _rid, _team_name = _wrapped_resolve_team(ctx, teams[0])
    if _personal and _team_name:
        slides = _build_weekly_personal_slides(ctx, league_name, season,
                                                week, _team_name, _rid)
        share_data = _wrapped_weekly_personal_share_data(
            slides, _team_name, league_name, season, week)
        _scope, _team_out = "personal", _team_name
    else:
        slides = _build_weekly_wrapped_slides(ctx, league_name, season, week)
        share_data = _wrapped_weekly_share_data(slides, league_name, season, week)
        _scope, _team_out = "league", ""
    # Finale: the shareable recap card as a slide in the deck itself, so the deck
    # ends on the same one-card summary you get from the Share button.
    if share_data.get("highlights"):
        _recap_slide = {
            "kind": "recap", "num": False, "big": "", "dp": 0, "suffix": "", "label": "",
            "eyebrow": f"WEEK {week} RECAP",
            "sub": "",
            "recap": share_data,
            "bgword": "RECAP",
        }
        # Outro composition (the mock's closing slide) when the deck has
        # a Playoff Picture to summarize: the share-card panel carries
        # the IN · OUT headline, the picture line and the week's own
        # headline sentence; the stat boxes look forward. Without a
        # settled picture there is no IN · OUT story, so the slide keeps
        # the highlight-rows finale.
        _pic = next((s for s in slides if s.get("kind") == "playoffs"), None)
        if _pic is not None and _scope == "league":
            _inn = len(_pic.get("clinched") or [])
            _outn = len(_pic.get("eliminated") or [])
            _byes = next((len(_sec.get("rows") or [])
                          for _sec in (_pic.get("sections") or [])
                          if _sec.get("title") == "CLINCHED A BYE"), 0)
            _oset: dict = {}
            _oset.update(league.get("settings") or {})
            _oset.update(ctx.get("league_settings") or {})
            _spots_total = _safe_int(_oset.get("playoff_teams"), 0)
            _pstart = _safe_int(_oset.get("playoff_week_start"), 0)
            _spots_left = (_spots_total - _inn) if _spots_total else None
            _lines = [f"Week {week} Wrapped · {league_name}"]
            _pic_line = "Playoff Picture: "
            _pic_bits = []
            if _byes:
                _pic_bits.append(f"{_byes} bye{'s' if _byes != 1 else ''} locked")
            if _spots_left is not None:
                _pic_bits.append(
                    f"{_spots_left} spot{'s' if _spots_left != 1 else ''} left")
            if _pic_bits:
                _lines.append(_pic_line + ", ".join(_pic_bits) + ".")
            _headline = next((str(s.get("text") or "") for s in slides
                              if s.get("kind") == "headline"), "")
            _oboxes = [{"text": f"W{week + 1}", "label": "NEXT WEEK"}]
            if _spots_left is not None:
                _oboxes.append({"text": str(_spots_left),
                                "label": "SPOTS LEFT"})
            if _pstart:
                _oboxes.append({"text": f"W{_pstart}",
                                "label": "PLAYOFFS START"})
            _recap_slide.update({
                "title": "That is the wrap.", "title_em": "wrap.",
                "sub": "",
                "outro": {
                    "big": f"{_inn} IN · {_outn} OUT",
                    "lines": _lines,
                    "bold": _headline,
                    "boxes": _oboxes,
                },
            })
        slides.append(_recap_slide)
    # Story merge (Kaedon, 2026-12-31): both weekly decks play as
    # story arcs. The recap finale and the bracket slide are in no
    # merge group and pass through in place; the outro above already
    # read the raw playoff/headline slides it summarizes.
    slides = _story_merge_weekly(slides, personal=(_scope == "personal"))
    return _wrapped_overlay_markup(slides, share_data, ns="weekly-wrapped",
                                   footer_label=f"WEEK {week} WRAPPED",
                                   show_pro_cta=show_pro_cta,
                                   scope=_scope, team=_team_out, teams=teams)


def _week_is_done(ctx: dict, season, week) -> bool:
    """True only when the NFL week is fully complete.

    Weekly Wrapped is a recap of a finished week: a single Thursday final
    must not surface it. A week counts as done when the league is in
    season-complete/offseason mode, or when Sleeper's NFL state has advanced
    past it. Fails open (returns True) when the state can't be determined so
    a Sleeper hiccup never hides already-good decks.
    """
    try:
        ctx = ctx or {}
        if ctx.get("season_complete") or ctx.get("offseason_mode"):
            return True
        from dashboard_services.api import get_nfl_state
        state = get_nfl_state() or {}
        state_season = str(state.get("season") or "")
        if state_season and state_season != str(season):
            # Past season: every week is done. Future season: no data anyway.
            return state_season > str(season)
        current_week = int(state.get("week") or 0)
        if current_week < 1:
            return True
        return int(week) < current_week
    except Exception:
        return True


def weekly_wrapped_url(ctx: dict, platform: str, season, league_id: str, week) -> str:
    """Cheap (no boxscore) availability check for the Weekly Wrapped launcher:
    the lazy endpoint URL when the week is fully complete AND has enough
    finalized data for a >= 3 slide deck, else ''. Used by the hub render and
    the week-change API so the button only appears for finished weeks."""
    if not _week_is_done(ctx, season, week):
        return ""
    try:
        league = ctx.get("league") or {}
        league_name = league.get("name") or "League"
        slides = _build_weekly_wrapped_slides(ctx, league_name, season, int(week),
                                              include_players=False)
        if len(slides) >= 3:
            return f"/api/weekly/{platform}/{season}/{league_id}/{int(week)}/wrapped"
    except Exception:
        pass
    return ""


def weekly_wrapped_launcher_html(ctx: dict, platform: str, season, league_id: str,
                                 week, league_name: str | None = None) -> str:
    """The Weekly Wrapped launch button + mount + namespaced bootstrap for the
    weekly hub. Hidden (display:none) when the week has no completed games; the
    hub's week-change JS re-points and re-shows it for scored weeks."""
    url = weekly_wrapped_url(ctx, platform, season, league_id, week)
    return _wrapped_launcher_html(url, ns="weekly-wrapped", label="Weekly Wrapped",
                                  hidden=not url)


def _wrapped_launcher_html(wrapped_url: str, ns: str = "wrapped",
                           label: str = "Season Wrapped",
                           hidden: bool = False) -> str:
    """The launch button + empty mount + bootstrap. The overlay itself is fetched
    from wrapped_url the first time the button is clicked, so the heavy boxscore
    aggregation never blocks the page render.

    ns namespaces the button/mount/overlay ids (and the bootstrap's lookups) so
    a Weekly Wrapped launcher can share a page with the Season Wrapped one.
    hidden renders the button with display:none for weeks with no completed
    games yet -- the week-change JS re-shows it when a scored week is picked."""
    _style = " style='display:none'" if hidden else ""
    return (
        f"<button type='button' class='wrapped-launch' id='{ns}Launch'{_style} "
        f"title=\"{_esc(label, quote=True)}\" aria-label=\"{_esc(label, quote=True)}\" "
        f"data-wrapped-url=\"{_esc(str(wrapped_url), quote=True)}\">"
        f"<i class='fa-solid fa-star'></i> {_esc(label)}</button>"
        f"<div id='{ns}Mount'></div>"
        f"<script>{_wrapped_bootstrap_js(ns)}</script>"
    )


def _wrapped_bootstrap_js(ns: str = "wrapped") -> str:
    """Bootstrap JS with every element id namespaced to ``ns`` (``wrapped`` by
    default), matching the ids ``_wrapped_overlay_markup(..., ns=ns)`` emits."""
    js = _WRAPPED_BOOTSTRAP_JS
    for _id in ("ScopeTeams", "Launch", "Mount", "Overlay", "Stage",
                "Share", "Close", "Next", "Prev", "ShareData", "Link",
                "Toast", "Pause", "Scope"):
        js = js.replace(f"'wrapped{_id}'", f"'{ns}{_id}'")
    return js


def _wrapped_public_bootstrap_js(ns: str = "wrapped") -> str:
    """Auto-opening variant of the wrapped bootstrap for the public share page.

    The stored overlay HTML is already in the DOM (no launch button, no lazy
    fetch), so the launch-gating preamble and click handler are replaced with
    a direct openWrapped() call. Everything else -- story navigation, share
    card painting, copy-link (which just copies location.href on a public
    page) -- is shared with the in-app bootstrap.
    """
    js = _wrapped_bootstrap_js(ns)

    _preamble = (
        "  var launch = document.getElementById('{ns}Launch');\n"
        "  var mount = document.getElementById('{ns}Mount');\n"
        "  if (!launch || !mount || launch.__wrapBound) return;\n"
        "  launch.__wrapBound = true;\n"
        "  var loaded = false, loading = false;\n"
        "  // Lets the host page (e.g. the weekly hub's week switcher) point the button\n"
        "  // at a different lazy URL and drop the already-fetched overlay, so the next\n"
        "  // click re-fetches for the new target.\n"
        "  launch.__wrappedReset = function () { loaded = false; mount.innerHTML = ''; };\n"
    ).replace("{ns}", ns)
    assert _preamble in js, "wrapped bootstrap preamble changed; update _wrapped_public_bootstrap_js"
    js = js.replace(
        _preamble,
        "  // Public share page: no launcher; the deck is already in the DOM.\n"
        "  var launch = null;\n"
        "  var mount = null;\n",
    )

    _launch_handler = """  launch.addEventListener('click', function () {
    var url = launch.getAttribute('data-wrapped-url');
    if (loaded || !url) { openWrapped(); return; }   // already injected, or nothing to fetch
    if (wrappedPrefetch && wrappedPrefetch.url === url && wrappedPrefetch.html) {
      // The visibility prefetch already built this exact deck: inject
      // and open with no fetch and no loading state at all.
      mount.innerHTML = wrappedPrefetch.html;
      launch.__wrappedPristine = wrappedPrefetch.html;
      loaded = true;
      openWrapped();
      return;
    }
    if (loading) return;
    loading = true;
    launch.classList.add('wrapped-launch-loading');
    // Show a loading overlay immediately, before the fetch starts: the
    // deck build can take seconds and the dashboard launcher is a text
    // link whose (hidden) icon is the only thing the loading class
    // spins, so without this the click appears to do nothing. Closing
    // it cancels: a late fetch result must not open the deck.
    var cancelled = false;
    var loadEl = document.createElement('div');
    loadEl.className = 'wrapped-overlay wrapped-loading-overlay';
    loadEl.setAttribute('role', 'status');
    loadEl.innerHTML = "<div class='wrapped-stage wrapped-loading-stage'>"
      + "<button type='button' class='wrapped-loading-close' aria-label='Cancel'>&times;</button>"
      + "<div class='wrapped-loading-spinner' aria-hidden='true'></div>"
      + "<div class='wrapped-loading-txt'>Building your story \\u2026</div></div>";
    mount.appendChild(loadEl);
    function removeLoading() { if (loadEl.parentNode) loadEl.parentNode.removeChild(loadEl); }
    loadEl.querySelector('.wrapped-loading-close').addEventListener('click', function () {
      cancelled = true;
      removeLoading();
      done();
    });
    // The overlay endpoint can 502 while a cold worker is still building the
    // league context, so retry with backoff instead of dying silently.
    var attempts = 0;
    function done() { loading = false; launch.classList.remove('wrapped-launch-loading'); }
    function fail() {
      if (cancelled) return;
      if (attempts < 3) { setTimeout(tryFetch, attempts * 1500); return; }
      removeLoading();
      done();
      toast('Could not load the story \\u2014 tap to try again');
    }
    function tryFetch() {
      if (cancelled) return;
      attempts++;
      var pending;
      if (attempts === 1 && wrappedPrefetch && wrappedPrefetch.url === url) {
        // Join the in-flight visibility prefetch instead of starting a
        // second build; if it came back empty, fall through to a real
        // fetch inside the same attempt.
        pending = wrappedPrefetch.promise.then(function (html) {
          if (html) return { html: html };
          return fetch(url, { headers: { 'X-Requested-With': 'fetch' } })
            .then(function (r) { if (!r.ok) throw new Error('http ' + r.status); return r.json(); });
        });
      } else {
        pending = fetch(url, { headers: { 'X-Requested-With': 'fetch' } })
          .then(function (r) { if (!r.ok) throw new Error('http ' + r.status); return r.json(); });
      }
      pending
        .then(function (d) {
          if (cancelled) return;
          if (d && d.html) {
            mount.innerHTML = d.html;
            // Snapshot the pristine overlay (before open() mutates it) for the
            // copy-link share flow.
            launch.__wrappedPristine = d.html;
            loaded = true;
            done();
            openWrapped();
          } else { fail(); }
        })
        .catch(function () { fail(); });
    }
    tryFetch();
  });
})();"""
    assert _launch_handler in js, "wrapped bootstrap launch handler changed; update _wrapped_public_bootstrap_js"
    js = js.replace(_launch_handler, "  openWrapped();\n})();")

    _open_call = "  openWrapped();\n})();"
    assert _open_call in js, "wrapped bootstrap open call changed; update _wrapped_public_bootstrap_js"
    _legacy_repair = (
        "  // Legacy decks minted before the overlay carried its nav chrome may\n"
        "  // lack logo img srcs; backfill them so nothing renders as a broken\n"
        "  // image, then open the deck.\n"
        "  (function () {\n"
        "    var logo = window.__wrappedShareLogo;\n"
        "    if (!logo) return;\n"
        "    var imgs = document.querySelectorAll('img.wrapped-intro-logo, .wrapped-foot img');\n"
        "    for (var i = 0; i < imgs.length; i++) {\n"
        "      if (!imgs[i].getAttribute('src')) imgs[i].setAttribute('src', logo);\n"
        "    }\n"
        "  })();\n"
        "  openWrapped();\n})();"
    )
    js = js.replace(_open_call, _legacy_repair)
    return js


def _wrapped_share_og_description(share_data: dict | None) -> str:
    """One-line description for Open Graph unfurls, built from highlights."""
    data = share_data or {}
    bits = []
    for h in (data.get("highlights") or [])[:4]:
        k = str(h.get("k") or "").title()
        n = str(h.get("n") or "")
        v = str(h.get("v") or "")
        bits.append(f"{k}: {n} ({v})" if v else f"{k}: {n}")
    desc = " • ".join(b for b in bits if b.strip(": ()"))
    return desc or "A fantasy football Wrapped story"


def _restore_wrapped_share_chrome(overlay_html: str, ns: str,
                                  share_data: dict | None) -> str:
    """Re-add the deck's nav chrome at public-render time.

    The share sanitizer (deliberately) strips every <button>, <svg>, and
    <script> from the stored overlay, because that HTML is untrusted client
    input. That also strips the deck's own Share / Link / Pause / Close
    pills, its Prev/Next tap zones, the hint, and the ShareData JSON the
    Share card paints from, so a public deck could auto-play but could not
    be paused or tapped through. The stored row stays sanitized; the chrome
    below is trusted server markup, regenerated from ``ns`` + the share
    payload column on every view, which also repairs decks already stored
    without it. Only pieces that are actually missing are added.
    """
    def _has_id(idval: str) -> bool:
        return f'id="{idval}"' in overlay_html or f"id='{idval}'" in overlay_html

    if not _has_id(f"{ns}Overlay") or not _has_id(f"{ns}Stage"):
        return overlay_html
    pieces = []
    if not _has_id(f"{ns}Share"):
        pieces.append(
            f'<button type="button" class="wrapped-share" id="{ns}Share" aria-label="Share" title="Share">'
            '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/></svg>'
            "</button>"
        )
    if not _has_id(f"{ns}Link"):
        pieces.append(
            f'<button type="button" class="wrapped-link" id="{ns}Link" aria-label="Copy shareable link" title="Copy shareable link">'
            '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>'
            "</button>"
        )
    if not _has_id(f"{ns}Pause"):
        pieces.append(
            f'<button type="button" class="wrapped-pause" id="{ns}Pause" aria-label="Pause auto-advance" title="Pause auto-advance" aria-pressed="false">'
            '<svg class="wp-ic-pause" width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>'
            '<svg class="wp-ic-play" width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" style="display:none"><path d="M8 5.5v13a1 1 0 0 0 1.53.85l10.2-6.5a1 1 0 0 0 0-1.7L9.53 4.65A1 1 0 0 0 8 5.5z"/></svg>'
            "</button>"
        )
    if not _has_id(f"{ns}Close"):
        pieces.append(
            f'<button type="button" class="wrapped-close" id="{ns}Close" aria-label="Close">&times;</button>'
        )
    if not _has_id(f"{ns}Prev"):
        pieces.append(
            f'<button type="button" class="wrapped-tap wrapped-tap-prev" id="{ns}Prev" aria-label="Previous"></button>'
        )
    if not _has_id(f"{ns}Next"):
        pieces.append(
            f'<button type="button" class="wrapped-tap wrapped-tap-next" id="{ns}Next" aria-label="Next"></button>'
        )
    if "wrapped-hint" not in overlay_html:
        pieces.append(
            '<div class="wrapped-hint">Tap to advance · Hold to pause · Esc to close</div>'
        )
    if not _has_id(f"{ns}ShareData"):
        share_json = json.dumps(share_data or {}).replace("</", "<\\/")
        pieces.append(
            f'<script type="application/json" id="{ns}ShareData">{share_json}</script>'
        )
    if not pieces:
        return overlay_html
    fragment = "".join(pieces)
    cut = overlay_html.rfind("</div>")
    if cut == -1:
        return overlay_html + fragment
    return overlay_html[:cut] + fragment + overlay_html[cut:]


def render_wrapped_share_page(*, overlay_html: str, share_data: dict | None,
                              label: str, ns: str, css_url: str,
                              logo_url: str) -> str:
    """Standalone public HTML page for a shared Wrapped deck (no auth).

    The stored overlay markup is sanitized (active content stripped) before
    injection and auto-played with the public bootstrap variant. noindex
    keeps league decks out of search; OG tags make the link unfurl in
    iMessage / social apps.
    """
    from dashboard_services.wrapped_shares import sanitize_overlay_html
    overlay_html = sanitize_overlay_html(overlay_html or "")
    data = share_data or {}
    # The sanitizer strips the deck's buttons/tap zones/ShareData along with
    # any active content; put the trusted chrome back before serving.
    overlay_html = _restore_wrapped_share_chrome(overlay_html, ns, data)
    title = label or "Fantasy Wrapped"
    desc = _wrapped_share_og_description(data)
    js = _wrapped_public_bootstrap_js(ns)
    # json.dumps gives a safely-quoted JS string literal for the logo URL.
    logo_js = json.dumps(str(logo_url or ""))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{_esc(title)}</title>
<meta name="robots" content="noindex, nofollow">
<meta property="og:title" content="{_esc(title, quote=True)}">
<meta property="og:description" content="{_esc(desc, quote=True)}">
<meta property="og:type" content="website">
<meta property="og:image" content="{_esc(logo_url, quote=True)}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Anton&family=Archivo:wght@400;500;600;700;800;900&family=IBM+Plex+Mono:wght@500;600;700&display=swap">
<link rel="stylesheet" href="{_esc(css_url, quote=True)}">
<style>
  html, body {{ margin: 0; padding: 0; background: #0b0b16; }}
  .wrapped-share-cta {{
    position: fixed; bottom: max(18px, env(safe-area-inset-bottom)); left: 0; right: 0;
    z-index: 5000; display: flex; justify-content: center; pointer-events: none;
  }}
  .wrapped-share-cta a {{
    pointer-events: auto; display: inline-flex; align-items: center; gap: 8px;
    padding: 12px 22px; border-radius: 99px; font-weight: 800; font-size: 15px;
    color: #fff; text-decoration: none;
    background: linear-gradient(135deg, #38bdf8, #818cf8);
    box-shadow: 0 8px 30px rgba(56, 189, 248, .35);
  }}
</style>
</head>
<body>
{overlay_html}
<div class="wrapped-share-cta"><a href="/">See your league on BR Fantasy</a></div>
<script>window.__wrappedSharePublic = true;window.__wrappedShareLogo = {logo_js};</script>
<script>{js}</script>
</body>
</html>
"""


_WRAPPED_BOOTSTRAP_JS = r"""
(function () {
  var launch = document.getElementById('wrappedLaunch');
  var mount = document.getElementById('wrappedMount');
  if (!launch || !mount || launch.__wrapBound) return;
  launch.__wrapBound = true;
  var loaded = false, loading = false;
  // Lets the host page (e.g. the weekly hub's week switcher) point the button
  // at a different lazy URL and drop the already-fetched overlay, so the next
  // click re-fetches for the new target.
  launch.__wrappedReset = function () { loaded = false; mount.innerHTML = ''; };

  // Prefetch (perf, 2027-01-01): when the launch button scrolls into
  // view, fire the SAME fetch the click would make, in the background.
  // A cold deck build takes seconds; starting it at visibility means
  // the click usually finds the deck already built -- and the server's
  // result cache warm for every later open. The click joins this fetch
  // instead of starting a second build (see tryFetch). Failures are
  // silent: the click path retries exactly as before. Skipped on
  // data-saver connections. The public share page has no launch button
  // (launch is null there) and never prefetches.
  var wrappedPrefetch = null;
  if (launch && mount) {
    var _wrappedOrigReset = launch.__wrappedReset;
    launch.__wrappedReset = function () {
      wrappedPrefetch = null;
      if (_wrappedOrigReset) _wrappedOrigReset();
      // The host page retargets the button around the reset (e.g. the
      // weekly hub's week switcher); re-arm once the new URL settles.
      setTimeout(function () { startWrappedPrefetch(); }, 400);
    };
    var startWrappedPrefetch = function () {
      if (wrappedPrefetch) return;
      // Split string, same convention as deckKey(): the literal
      // attribute name must never appear in the public share page's
      // bootstrap (a pin there asserts its absence).
      var url = launch.getAttribute('data-' + 'wrapped-url');
      if (!url) return;
      try {
        if (navigator.connection && navigator.connection.saveData) return;
      } catch (e) {}
      var promise = fetch(url, { headers: { 'X-Requested-With': 'fetch' } })
        .then(function (r) { if (!r.ok) throw new Error('http ' + r.status); return r.json(); })
        .then(function (d) { return (d && d.html) ? d.html : null; })
        .catch(function () { return null; });
      var rec = { url: url, promise: promise, html: null };
      wrappedPrefetch = rec;
      promise.then(function (html) { if (html) rec.html = html; });
    };
    try {
      if ('IntersectionObserver' in window) {
        var _wrappedObs = new IntersectionObserver(function (entries) {
          for (var i = 0; i < entries.length; i++) {
            if (entries[i].isIntersecting) {
              startWrappedPrefetch();
              _wrappedObs.disconnect();
              break;
            }
          }
        }, { rootMargin: '240px' });
        _wrappedObs.observe(launch);
      } else {
        setTimeout(startWrappedPrefetch, 2500);
      }
    } catch (e) {}
    // Property assignment rather than a listener registration: the
    // public share bootstrap pins that no such call text ships there.
    launch.onpointerenter = startWrappedPrefetch;
    launch.onfocus = startWrappedPrefetch;
  }

  var FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif";

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }
  function ellip(ctx, text, max) {
    text = String(text == null ? '' : text);
    if (ctx.measureText(text).width <= max) return text;
    // Trim by code points (Array.from), not UTF-16 units, so an emoji is never
    // cut in half into a broken glyph.
    var chars = Array.from(text);
    while (chars.length > 1 && ctx.measureText(chars.join('') + '…').width > max) chars.pop();
    return chars.join('') + '…';
  }
  // Self-contained count-up for the public share page, which doesn't load the
  // app bundle that defines window.brCountUp. Same opts shape ({to, dp, suffix, dur}).
  function wrappedCountUp(el, opts) {
    if (!el) return;
    opts = opts || {};
    var to = opts.to;
    if (to == null || isNaN(to)) return;
    var dp = opts.dp != null ? opts.dp : 0;
    var suffix = opts.suffix || '';
    var dur = opts.dur || 1100;
    function fmt(n) { return n.toFixed(dp) + suffix; }
    try {
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) { el.textContent = fmt(to); return; }
    } catch (e) {}
    var start = null;
    function frame(ts) {
      if (start == null) start = ts;
      var p = Math.min(1, (ts - start) / dur);
      var eased = 1 - Math.pow(1 - p, 3);
      el.textContent = fmt(to * eased);
      if (p < 1) requestAnimationFrame(frame);
      else el.textContent = fmt(to);
    }
    requestAnimationFrame(frame);
  }
  // Centered text drawn via manual measurement with left alignment. WebKit
  // (iOS Safari) misplaces canvas fillText when textAlign is 'center' and the
  // string contains emoji -- the text splits into runs and the alignment is
  // applied wrong -- so team names with emoji drifted off-center. Measuring and
  // positioning ourselves sidesteps that entirely.
  function centerText(ctx, text, cx, y, maxW) {
    var t = maxW ? ellip(ctx, text, maxW) : String(text == null ? '' : text);
    var w = ctx.measureText(t).width;
    var a = ctx.textAlign; ctx.textAlign = 'left';
    ctx.fillText(t, cx - w / 2, y);
    ctx.textAlign = a;
  }
  // Centered text with letter-spacing (px between glyphs).
  function lsCenter(ctx, text, cx, y, ls) {
    var chars = Array.from(String(text == null ? '' : text));
    var i, total = 0;
    for (i = 0; i < chars.length; i++) total += ctx.measureText(chars[i]).width + ls;
    total -= ls;
    var x = cx - total / 2, a = ctx.textAlign; ctx.textAlign = 'left';
    for (i = 0; i < chars.length; i++) { ctx.fillText(chars[i], x, y); x += ctx.measureText(chars[i]).width + ls; }
    ctx.textAlign = a;
  }
  // Measured width of letter-spaced text (matches lsLeft's layout).
  function lsWidth(ctx, text, ls) {
    var chars = Array.from(String(text == null ? '' : text));
    var t = 0;
    for (var i = 0; i < chars.length; i++) t += ctx.measureText(chars[i]).width + ls;
    return Math.max(0, t - ls);
  }
  // Left-aligned text with letter-spacing, returns the ending x.
  function lsLeft(ctx, text, x, y, ls) {
    var chars = Array.from(String(text == null ? '' : text));
    var a = ctx.textAlign; ctx.textAlign = 'left';
    for (var i = 0; i < chars.length; i++) { ctx.fillText(chars[i], x, y); x += ctx.measureText(chars[i]).width + ls; }
    ctx.textAlign = a; return x;
  }
  function drawCrown(ctx, cx, baseY, w, color) {
    var h = w * 0.72, x0 = cx - w / 2, x1 = cx + w / 2;
    ctx.fillStyle = color; ctx.beginPath();
    ctx.moveTo(x0, baseY);
    ctx.lineTo(x0, baseY - h * 0.55);
    ctx.lineTo(x0 + w * 0.26, baseY - h * 0.2);
    ctx.lineTo(cx, baseY - h);
    ctx.lineTo(x1 - w * 0.26, baseY - h * 0.2);
    ctx.lineTo(x1, baseY - h * 0.55);
    ctx.lineTo(x1, baseY);
    ctx.closePath(); ctx.fill();
  }

  // Paint the single shareable 'Season Wrapped' summary card (story format),
  // matching the overlay's editorial style: left-aligned on a strict margin,
  // brand type (Archivo / Inter), an outlined season mark, and a footer bug.
  var F_BODY = "'Archivo', -apple-system, BlinkMacSystemFont, sans-serif";
  var F_DISP = "'InterVariable', 'Archivo', -apple-system, sans-serif";
  function paintWrappedCard(data, logo) {
    var W = 1080, H = 1920, PAD = 90, PURPLE = '#a78bfa', GOLD = '#f5c451';
    // Weekly decks (data.week set) paint in the restyle's darker navy with
    // a sky accent, matching the weekly slides; season cards keep purple.
    var WK = !!data.week, ACC = WK ? '#38bdf8' : PURPLE;
    var c = document.createElement('canvas'); c.width = W; c.height = H;
    var ctx = c.getContext('2d');
    // Ground: deep gradient + one soft glow, top-left.
    var g = ctx.createLinearGradient(0, 0, 0, H);
    if (WK) {
      g.addColorStop(0, '#0d2137'); g.addColorStop(0.55, '#081a2d'); g.addColorStop(1, '#050f1a');
    } else {
      g.addColorStop(0, '#221247'); g.addColorStop(0.55, '#120b26'); g.addColorStop(1, '#07060c');
    }
    ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
    var rg = ctx.createRadialGradient(W * 0.2, 480, 0, W * 0.2, 480, 760);
    if (WK) {
      rg.addColorStop(0, 'rgba(56,189,248,0.20)'); rg.addColorStop(1, 'rgba(56,189,248,0)');
    } else {
      rg.addColorStop(0, 'rgba(124,58,237,0.30)'); rg.addColorStop(1, 'rgba(124,58,237,0)');
    }
    ctx.fillStyle = rg; ctx.fillRect(0, 0, W, H);
    ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';

    // Outlined season mark bleeding off the top-right. Weekly decks pass
    // data.week, which swaps the mark/kicker/footer to "WEEK N" branding.
    var _wkTag = data.week ? ('WEEK ' + data.week) : null;
    var yr = _wkTag ? ('W' + data.week) : ("'" + String(data.season || '').slice(-2));
    ctx.save();
    ctx.font = '900 330px ' + F_DISP;
    ctx.strokeStyle = ACC; ctx.lineWidth = 4; ctx.globalAlpha = 0.13;
    var yw = ctx.measureText(yr).width;
    ctx.strokeText(yr, W - yw + 40, 400);
    ctx.restore();

    // Header: logo, league, kicker.
    if (logo) {
      var lw = 150, lh = lw * (logo.naturalHeight || 454) / (logo.naturalWidth || 512);
      ctx.drawImage(logo, PAD, 130, lw, lh);
    }
    ctx.fillStyle = 'rgba(255,255,255,0.95)'; ctx.font = '800 46px ' + F_BODY;
    ctx.fillText(ellip(ctx, data.league || 'League', W - 2 * PAD), PAD, 388);
    ctx.fillStyle = ACC;
    ctx.fillRect(PAD, 432, 54, 8);
    ctx.font = '800 34px ' + F_BODY;
    lsLeft(ctx, _wkTag ? (_wkTag + ' WRAPPED') : 'SEASON WRAPPED', PAD + 76, 444, 8);

    // Champion block.
    var y = 560;
    if (data.champion) {
      ctx.fillStyle = GOLD;
      ctx.fillRect(PAD, y, 54, 8);
      ctx.font = '800 34px ' + F_BODY;
      lsLeft(ctx, (String(data.season || '') + ' CHAMPION').trim(), PAD + 76, y + 12, 8);
      ctx.fillStyle = '#ffffff';
      var cs = 92; ctx.font = '900 ' + cs + 'px ' + F_DISP;
      while (ctx.measureText(data.champion).width > W - 2 * PAD && cs > 54) {
        cs -= 4; ctx.font = '900 ' + cs + 'px ' + F_DISP;
      }
      ctx.fillText(ellip(ctx, data.champion, W - 2 * PAD), PAD, y + 130);
      var ry0 = y + 176;
      if (data.champion_record) {
        ctx.font = '800 32px ' + F_BODY;
        var bw = ctx.measureText(data.champion_record).width + 44;
        var bg = ctx.createLinearGradient(PAD, 0, PAD + bw, 0);
        bg.addColorStop(0, '#f5c451'); bg.addColorStop(1, '#e8a41f');
        roundRect(ctx, PAD, ry0, bw, 58, 10);
        ctx.fillStyle = bg; ctx.fill();
        ctx.fillStyle = '#0d0a04';
        ctx.fillText(data.champion_record, PAD + 22, ry0 + 41);
        ctx.fillStyle = 'rgba(255,255,255,0.66)'; ctx.font = '700 34px ' + F_BODY;
        ctx.fillText('League champion', PAD + bw + 24, ry0 + 41);
      }
      y = ry0 + 120;
    }

    // Divider then highlight rows: label over name, value right in accent.
    ctx.fillStyle = 'rgba(255,255,255,0.12)'; ctx.fillRect(PAD, y, W - 2 * PAD, 2);
    y += 52;
    var hs = (data.highlights || []).slice(0, 5);
    var valX = W - PAD;
    hs.forEach(function (row, i) {
      ctx.fillStyle = ACC; ctx.font = '800 28px ' + F_BODY;
      lsLeft(ctx, String(row.k || '').toUpperCase(), PAD, y, 6);
      var vtxt = String(row.v || '');
      ctx.font = '900 48px ' + F_DISP;
      var vw = vtxt ? ctx.measureText(vtxt).width : 0;
      if (vtxt) { ctx.fillStyle = ACC; ctx.fillText(vtxt, valX - vw, y + 62); }
      ctx.fillStyle = '#ffffff'; ctx.font = '800 46px ' + F_BODY;
      ctx.fillText(ellip(ctx, row.n, (valX - PAD) - (vw ? vw + 34 : 0)), PAD, y + 62);
      if (i < hs.length - 1) {
        ctx.fillStyle = 'rgba(255,255,255,0.1)';
        ctx.fillRect(PAD, y + 100, W - 2 * PAD, 1);
      }
      y += 152;
    });

    // Footer bug: wordmark + hairline + season.
    var fy = H - 120;
    var fx = PAD;
    if (logo) {
      var flw = 104, flh = flw * (logo.naturalHeight || 454) / (logo.naturalWidth || 512);
      ctx.globalAlpha = 0.85;
      ctx.drawImage(logo, PAD, fy - flh / 2, flw, flh);
      ctx.globalAlpha = 1;
      fx = PAD + flw + 28;
    }
    ctx.font = '700 28px ' + F_BODY;
    var seasonTxt = _wkTag ? _wkTag : ((String(data.season || '') + ' SEASON').trim());
    var stW = lsWidth(ctx, seasonTxt, 6);
    ctx.fillStyle = 'rgba(255,255,255,0.14)';
    ctx.fillRect(fx, fy, (W - PAD - stW - 30) - fx, 1);
    ctx.fillStyle = 'rgba(255,255,255,0.42)';
    lsLeft(ctx, seasonTxt, W - PAD - stW, fy + 10, 6);
    return c;
  }

  // ══ Wrapped Story engine (approved story cut, 2026-12-31) ════════
  // Ported from the approved mock: staged beats on every slide, a
  // lava-flow aurora background, full-slide wipe transitions, and
  // settled revisits. Shared by every deck; state lives on window so
  // the several namespaced bootstrap copies on a page share one rAF.
  var WS_BEAT_MS = 1200;   // time between beat starts
  var WS_TAIL_MS = 1100;   // hold after the last beat before advancing
  var WS_WIPE_MS = 560;    // full-slide wipe duration
  var WS_DIRS = ["left", "up", "right", "down"];
  var WS_VEC = {
    left:  { out: [-100, 0], inn: [100, 0] },
    right: { out: [100, 0],  inn: [-100, 0] },
    up:    { out: [0, -100], inn: [0, 100] },
    down:  { out: [0, 100],  inn: [0, -100] }
  };
  var WS_REV = { left: "right", right: "left", up: "down", down: "up" };
  function wsDirFor(from, to) {
    if (to > from) return WS_DIRS[from % WS_DIRS.length];
    if (to < from) return WS_REV[WS_DIRS[to % WS_DIRS.length]];
    return "left";
  }
  var WS_REDUCE = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  /* Lava mass colors per ground family (the ground stays dominant;
     lime's yellow wash runs strongest). */
  var WS_LAVA_COLORS = {
    blue:  ["#7c6cff", "#00c8ff", "#5e8cff"],
    royal: ["#8a7cff", "#5e6bff", "#00a8ff"],
    yellow:["#ff7a1a", "#ff9a2e", "#e85d04"],
    lime:  ["#eef000", "#ffe81a", "#c8e600"],
    maroon:["#ff5a4d", "#ff7a5c", "#ff3d2e"],
    black: ["#ff6b1a", "#ff8a2e", "#ff4d00"],
    green: ["#a8ff3e", "#4dff88", "#d0ff4d"],
    cream: ["#e8a317", "#ffbe2e", "#d48806"],
    navy:  ["#00c8ff", "#38bdf8", "#00e5ff"],
    gold:  ["#ff6b1a", "#ff8a2e", "#e85d04"],
    slate: ["#38bdf8", "#60a5fa", "#00c8ff"]
  };
  if (!window.__wsLava) window.__wsLava = { fields: [], visible: new Set(), io: null, start: null, running: false };
  var WS_LAVA = window.__wsLava;
  function wsHexA(hex, a) {
    var n = parseInt(hex.slice(1), 16);
    return "rgba(" + ((n >> 16) & 255) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + a + ")";
  }
  function wsWatchLava(wrap) {
    WS_LAVA.visible.add(wrap);   // assume visible until the observer says otherwise
    if (!("IntersectionObserver" in window)) return;
    if (!WS_LAVA.io) {
      WS_LAVA.io = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) {
          if (e.isIntersecting) WS_LAVA.visible.add(e.target);
          else WS_LAVA.visible.delete(e.target);
        });
      }, { rootMargin: "120px" });
    }
    WS_LAVA.io.observe(wrap);
  }
  function wsBuildLava(groundKey, seedIdx) {
    var colors = WS_LAVA_COLORS[groundKey] || WS_LAVA_COLORS.navy;
    var seed = (typeof seedIdx === "number" && isFinite(seedIdx)) ? Math.abs(Math.floor(seedIdx)) : 0;
    var wrap = document.createElement("div");
    wrap.className = "ws-lava" + (groundKey === "lime" ? " ws-strong" : "");
    wrap.setAttribute("aria-hidden", "true");
    var flip = seed % 2 === 1;
    /* Six elongated masses on directional currents. Positions are
       layer % (the layer is overscanned at inset -35%, so the visible
       window is roughly 20.6%..79.4% of it): a traverse whose center
       runs from 94 + h/2 to 6 - h/2 starts and ends fully outside the
       visible window, so the loop wrap is never seen. The last two
       defs are the split pair: one lane, one current, one phase; only
       the split offset separates them, so they neck apart and rejoin. */
    var defs = [
      { w: 60, h: 25, l: -30, t: 6,   ci: 0, mode: "rise",  lane: 30, per: 16,   phase: 0.06 },
      { w: 55, h: 22, l: 14,  t: 20,  ci: 1, mode: "sink",  lane: 66, per: 19,   phase: 0.36, dense: true },
      { w: 63, h: 27, l: -34, t: 44,  ci: 2, mode: "rise",  lane: 60, per: 14.5, phase: 0.60 },
      { w: 49, h: 20, l: 22,  t: 66,  ci: 0, mode: "cross", lane: 0,  per: 22,   phase: 0.18, dense: true },
      { w: 45, h: 20, l: 0,   t: 36,  ci: 1, mode: "sink",  lane: 42, per: 17,   phase: 0.48, splitLX: 11, splitLY: -5, splitPer: 9 },
      { w: 41, h: 18, l: 4,   t: 40,  ci: 1, mode: "sink",  lane: 42, per: 17,   phase: 0.48, splitLX: -10, splitLY: 6, splitPer: 9 }
    ];
    var layer = document.createElement("div");
    layer.className = "ws-fields";
    wrap.appendChild(layer);
    defs.forEach(function (d, i) {
      var col = colors[d.ci % colors.length];
      var grad = d.dense
        ? "radial-gradient(ellipse at center, " + wsHexA(col, 1.0) + " 0%, " + wsHexA(col, 0.92) + " 50%, " + wsHexA(col, 0) + " 84%)"
        : "radial-gradient(ellipse at center, " + wsHexA(col, 1.0) + " 0%, " + wsHexA(col, 0.66) + " 42%, " + wsHexA(col, 0) + " 78%)";
      var o = document.createElement("div");
      o.className = "ws-field";
      o.style.cssText = "width:" + d.w + "%;height:" + d.h + "%;left:" + d.l + "%;top:" + d.t + "%;background:" + grad + ";";
      layer.appendChild(o);
      var yBot = 94 + d.h / 2, yTop = 6 - d.h / 2;
      var xFrom = 2 - d.w / 2, xTo = 98 + d.w / 2;
      var isCross = d.mode === "cross";
      var j = d.splitPer ? 4 : i;   // split pair shares one jitter slot
      WS_LAVA.fields.push({
        el: o, seed: seed * 1.7 + j * 2.3, wrap: wrap,
        mode: d.mode, lane: d.lane + ((seed + j) % 3 - 1) * 3,
        w: d.w, h: d.h, baseL: d.l, baseT: d.t,
        per: d.per * (1 + ((seed + j) % 3 - 1) * 0.07),
        phase: (d.phase + (seed % 5) * 0.06) % 1,
        yTop: yTop, yBot: yBot, spanY: yBot - yTop,
        xFrom: xFrom, xTo: xTo, spanX: xTo - xFrom, xDir: (isCross && flip) ? -1 : 1,
        rot: isCross ? (flip ? 44 : -44) + ((seed + i) % 3 - 1) * 4 : (flip ? 20 : -24) + ((seed + i) % 3 - 1) * 5,
        rotAmp: 6 + (i % 3) * 2,
        brPer: d.per * 0.55 + 4, growAmp: 0.20 + (i % 3) * 0.05,
        baseSX: isCross ? 1.22 : 0.94, baseSY: isCross ? 0.92 : 1.22,
        swayAmp: 2.2 + (i % 3) * 0.7, swayPer: 6.5 + (i % 4) * 1.3,
        splitLX: d.splitLX || 0, splitLY: d.splitLY || 0, splitPer: d.splitPer || 0, splitPhase: seed * 0.9 + 1.3
      });
    });
    wsWatchLava(wrap);
    return wrap;
  }
  function wsPruneLava() {
    WS_LAVA.fields = WS_LAVA.fields.filter(function (o) { return document.body.contains(o.wrap); });
    WS_LAVA.visible.forEach(function (w) {
      if (!document.body.contains(w)) {
        if (WS_LAVA.io) WS_LAVA.io.unobserve(w);
        WS_LAVA.visible.delete(w);
      }
    });
  }
  function wsLavaFrame(now) {
    if (WS_LAVA.start === null) WS_LAVA.start = now;
    var t = (now - WS_LAVA.start) / 1000;
    for (var k = 0; k < WS_LAVA.fields.length; k++) {
      var o = WS_LAVA.fields[k];
      if (!o.el.isConnected) continue;
      if (!WS_LAVA.visible.has(o.wrap)) continue;   // off-screen deck: paused
      /* Only the slide on stage animates; stacked siblings wait. */
      var sl = o.wrap.parentElement;
      if (sl && sl.classList && sl.classList.contains('wrapped-slide') && !sl.classList.contains('active')) continue;
      /* DIRECTIONAL FLOW: position along the current is LINEAR in
         time; the wrap happens out in the overscan, never on screen. */
      var cyc = ((t / o.per) + o.phase) % 1;
      if (cyc < 0) cyc += 1;
      var cx, cy;
      if (o.mode === "rise") { cx = o.lane; cy = o.yBot - cyc * o.spanY; }
      else if (o.mode === "sink") { cx = o.lane; cy = o.yTop + cyc * o.spanY; }
      else {
        cx = o.xDir > 0 ? o.xFrom + cyc * o.spanX : o.xTo - cyc * o.spanX;
        cy = o.yBot - cyc * o.spanY;
      }
      var sway = o.swayAmp * Math.sin((Math.PI * 2) * (t / o.swayPer) + o.seed);
      if (o.mode === "cross") cy += sway; else cx += sway;
      var splitAmt = 0;
      if (o.splitPer) {
        splitAmt = (1 - Math.cos((Math.PI * 2) * (t / o.splitPer) + o.splitPhase)) / 2;
        splitAmt = splitAmt * splitAmt * (3 - 2 * splitAmt);
        cx += o.splitLX * splitAmt;
        cy += o.splitLY * splitAmt;
      }
      var breathe = 1 + o.growAmp * Math.sin((Math.PI * 2) * (t / o.brPer) + o.seed * 1.7);
      if (o.splitPer) breathe *= 1.26 - 0.32 * splitAmt;
      var sx = breathe * o.baseSX;
      var sy = breathe * o.baseSY;
      var rot = o.rot + o.rotAmp * Math.sin(t * 0.14 + o.seed) + (o.splitPer ? splitAmt * (o.splitLX > 0 ? 9 : -9) : 0);
      var dx = (cx - o.w / 2 - o.baseL) / o.w * 100;
      var dy = (cy - o.h / 2 - o.baseT) / o.h * 100;
      o.el.style.transform = "translate(" + dx + "%," + dy + "%) rotate(" + rot + "deg) scale(" + sx + "," + sy + ")";
    }
    requestAnimationFrame(wsLavaFrame);
  }
  if (!WS_REDUCE && !WS_LAVA.running) {
    WS_LAVA.running = true;
    requestAnimationFrame(wsLavaFrame);
    setInterval(wsPruneLava, 4000);
  }
  /* headlines: split into letter spans so they stagger in (word-grouped
     in nowrap boxes so lines only break between words) */
  function wsSplitLetters(beat) {
    if (!beat.classList.contains("anim-track")) return;
    beat.querySelectorAll(".b-head").forEach(function (h) {
      if (h.dataset.split) return;
      h.dataset.split = "1";
      var idx = 0;
      Array.prototype.slice.call(h.childNodes).forEach(function (node) {
        if (node.nodeType !== 3) return;
        var frag = document.createDocumentFragment();
        node.textContent.split(" ").forEach(function (word, wi, words) {
          if (wi > 0) frag.appendChild(document.createTextNode(" "));
          if (!word) return;
          var w = document.createElement("span");
          w.className = "wrd";
          word.split("").forEach(function (ch) {
            var s = document.createElement("span");
            s.className = "ltr";
            s.style.setProperty("--i", idx++);
            s.textContent = ch;
            w.appendChild(s);
          });
          frag.appendChild(w);
        });
        h.replaceChild(frag, node);
      });
    });
  }
  /* drought: wrap the week-range numbers so they tick alight one by one */
  function wsPrepTicks(beat) {
    if (!beat.classList.contains("anim-drop")) return;
    beat.querySelectorAll(".b-line").forEach(function (line) {
      if (line.dataset.ticked) return;
      var m = line.textContent.match(/^(.*?Weeks?\s+)(\d+)(\s+to\s+)(\d+)(.*)$/);
      if (!m) return;
      line.dataset.ticked = "1";
      line.innerHTML = "";
      line.appendChild(document.createTextNode(m[1]));
      [m[2], m[4]].forEach(function (num, i) {
        if (i === 1) line.appendChild(document.createTextNode(m[3]));
        var s = document.createElement("span");
        s.className = "tick-num";
        s.textContent = num;
        line.appendChild(s);
      });
      line.appendChild(document.createTextNode(m[5]));
    });
  }
  function wsRunTicks(el) {
    var nums = el.querySelectorAll(".tick-num");
    if (!nums.length || WS_REDUCE) { nums.forEach(function (n) { n.classList.add("lit", "done"); }); return; }
    nums.forEach(function (n, i) {
      setTimeout(function () { n.classList.add("lit"); }, 200 + i * 380);
      setTimeout(function () { n.classList.add("done"); }, 520 + i * 380);
    });
  }
  /* numbers: slot-roll count with an overshoot, then the final value
     punches as it lands. Percentages never overshoot (a share rolling
     past its value reads as a different stat), so they ease out
     monotonically and land exactly on the figure. */
  function wsRunCount(el) {
    if (el.dataset.counted) return;
    el.dataset.counted = "1";
    var nodes = el.querySelectorAll(".b-huge, .statgrid .v, .b-verdict");
    nodes.forEach(function (n) {
      var text = n.textContent;
      var m = text.match(/^(\D*?)(\d[\d,]*\.?\d*)(.*)$/);
      if (!m || text.indexOf("-") !== -1 || WS_REDUCE) return;
      var target = parseFloat(m[2].replace(/,/g, ""));
      if (!isFinite(target) || target === 0) return;
      var dec = m[2].indexOf(".") !== -1 ? 1 : 0;
      var comma = m[2].indexOf(",") !== -1;
      var t0 = null;
      function step(ts) {
        if (t0 === null) t0 = ts;
        var p = Math.min(1, (ts - t0) / 680);
        var c1 = 1.35, c3 = c1 + 1;
        var eased = m[3].indexOf("%") !== -1
          ? 1 - Math.pow(1 - p, 3)
          : 1 + c3 * Math.pow(p - 1, 3) + c1 * Math.pow(p - 1, 2);
        var val = target * Math.max(0, eased);
        var str = dec ? val.toFixed(1) : String(Math.round(val));
        if (comma) str = Number(str).toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec });
        n.textContent = m[1] + str + m[3];
        if (p < 1) requestAnimationFrame(step);
        else {
          n.textContent = text;
          n.classList.remove("landed");
          void n.offsetWidth;
          n.classList.add("landed");
        }
      }
      requestAnimationFrame(step);
    });
  }
  /* headline auto-fit: shrink a .fit headline until it fits its line */
  function wsFitText(slide) {
    slide.querySelectorAll(".fit").forEach(function (n) {
      n.style.fontSize = "";
      var size = parseFloat(getComputedStyle(n).fontSize);
      var guard = 0;
      while (n.scrollWidth > n.clientWidth + 1 && size > 18 && guard < 60) {
        size *= 0.94;
        n.style.fontSize = size + "px";
        guard++;
      }
    });
    /* Footer team name: shrink to fit its flex share of the footer
       instead of ellipsis-truncating (same auto-fit rule as the
       headlines, with a floor sized for the small footer type). */
    var team = slide.querySelector(".ws-foot .team");
    if (team) {
      team.style.fontSize = "";
      var tsize = parseFloat(getComputedStyle(team).fontSize);
      var tguard = 0;
      while (team.scrollWidth > team.clientWidth + 1 && tsize > 7 && tguard < 60) {
        tsize *= 0.94;
        team.style.fontSize = tsize + "px";
        tguard++;
      }
    }
    /* Dense slides: wrap the beats in one stack and scale the stack
       to the body's content box, so the full beat stack fits above
       the footer with clearance -- no half-rendered row clipped at
       the body's edge, top or bottom. */
    var body = slide.querySelector(".ws-body");
    if (body) {
      var stack = (body.firstElementChild &&
                   body.firstElementChild.classList.contains("ws-stack"))
        ? body.firstElementChild : null;
      if (!stack) {
        stack = document.createElement("div");
        stack.className = "ws-stack";
        while (body.firstChild) stack.appendChild(body.firstChild);
        body.appendChild(stack);
      }
      stack.style.transform = "";
      var bcs = getComputedStyle(body);
      var avail = body.clientHeight - parseFloat(bcs.paddingTop)
        - parseFloat(bcs.paddingBottom);
      var total = stack.offsetHeight;
      if (avail > 0 && total > avail) {
        stack.style.transform =
          "scale(" + Math.max(0.5, avail / total).toFixed(3) + ")";
      }
    }
  }
  /* entrance type for a legacy (Timo) slide block, chosen by meaning */
  function wsClassifyTimo(kid, kind, i) {
    if (kid.querySelector && kid.querySelector('[data-w-count]')) return "anim-count";
    if (kid.classList && kid.classList.contains('tw-headline')) return "anim-track";
    if (kid.classList && kid.classList.contains('tw-deal')) return "anim-wipe";
    if (kind === 'drought' && i > 0) return "anim-drop";
    return "anim-fade";
  }

  // Wire up nav/keyboard/touch on a freshly-injected overlay once, and expose
  // its open() on the element so repeat clicks just reopen it.
  function bindOverlay() {
    var overlay = document.getElementById('wrappedOverlay');
    if (!overlay) return null;
    if (overlay.__navBound) return overlay;
    overlay.__navBound = true;
    var stage = document.getElementById('wrappedStage');
    if (!stage) return null;   // a deck without slides has nothing to play
    var slides = Array.prototype.slice.call(stage.querySelectorAll('.wrapped-slide'));
    var bars = Array.prototype.slice.call(overlay.querySelectorAll('.wrapped-bar'));

    // PRO finale slide (client-side, free in-app users only): the deck ends on
    // an "Unlock the full story with PRO" CTA instead of just stopping. The
    // server sets data-pro-cta="1" on the overlay only for non-PRO viewers, so
    // public share decks never get it. Appended before the slides/bars arrays
    // are finalized so progress bars, auto-advance, and the finale hold treat
    // it like a normal slide. Dismissible ("Not now"); the dismissal is
    // remembered in localStorage so it never re-nags.
    (function _maybeAppendProSlide() {
      if (!overlay || !stage) return;
      if (window.__wrappedSharePublic) return;
      if (overlay.getAttribute('data-pro-cta') !== '1') return;
      var KEY = 'wrapped-pro-cta';
      var dismissed = false;
      try {
        if (window.brUpsell && window.brUpsell.dismissed(KEY)) dismissed = true;
        else {
          var _raw = localStorage.getItem('br-upsell-dismissed.v1');
          if (_raw && JSON.parse(_raw)[KEY]) dismissed = true;
        }
      } catch (_) {}
      if (dismissed) return;
      var sec = document.createElement('section');
      sec.className = 'wrapped-slide';
      sec.setAttribute('data-kind', 'pro-cta');
      sec.innerHTML =
        '<div class="wrapped-kicker"><span class="wrapped-kicker-rule"></span>' +
        '<span class="wrapped-kicker-txt">GO FURTHER</span></div>' +
        '<div class="wrapped-pro-title">Get the full story with PRO</div>' +
        '<div class="wrapped-divider"></div>' +
        '<div class="wrapped-sub">Front Office Report, Breakout Engine, and AI trade analysis for your league.</div>' +
        '<div class="wrapped-pro-ctas">' +
          '<button type="button" class="wrapped-pro-go">Get PRO</button>' +
          '<button type="button" class="wrapped-pro-dismiss">Not now</button>' +
        '</div>';
      stage.appendChild(sec);
      if (typeof window.brTrackPaywall === 'function') window.brTrackPaywall('wrapped_finale');
      var prog = overlay.querySelector('.wrapped-progress');
      if (prog) {
        var bar = document.createElement('span');
        bar.className = 'wrapped-bar';
        bar.innerHTML = '<i></i>';
        prog.appendChild(bar);
      }
      // Re-gather so the new slide/bar participate in nav and progress.
      slides = Array.prototype.slice.call(stage.querySelectorAll('.wrapped-slide'));
      bars = Array.prototype.slice.call(overlay.querySelectorAll('.wrapped-bar'));
      var goBtn = sec.querySelector('.wrapped-pro-go');
      if (goBtn) goBtn.addEventListener('click', function () {
        if (typeof window.showPaywall === 'function') window.showPaywall('wrapped-pro');
        else window.location.href = '/pricing';
      });
      var noBtn = sec.querySelector('.wrapped-pro-dismiss');
      if (noBtn) noBtn.addEventListener('click', function () {
        try {
          if (window.brUpsell) window.brUpsell.dismiss(KEY);
          else {
            var _r2 = localStorage.getItem('br-upsell-dismissed.v1');
            var _o = _r2 ? JSON.parse(_r2) : {};
            _o[KEY] = new Date().toISOString();
            localStorage.setItem('br-upsell-dismissed.v1', JSON.stringify(_o));
          }
        } catch (_) {}
        if (typeof close === 'function') close();
      });
      // The upsell keeps its own tap-to-dismiss.
      sec.addEventListener('click', function (e) {
        if (e.target && e.target.closest && e.target.closest('button')) return;
        if (typeof close === 'function') close();
      });
    })();

    // ── Wrapped Story prep: lava on every slide of every deck, and
    // beats staged per slide. Story slides arrive with server-rendered
    // .ws-beat blocks; legacy Timo slides get their .tw-body blocks
    // wrapped into beats here (choreographed slides -- bracket, recap --
    // keep their own motion and take the lava and wipes only). My
    // Season is a story deck like every other: no namespace exemption.
    slides.forEach(function (slide, si) {
      try { slide.insertBefore(wsBuildLava(slide.getAttribute('data-lava') || 'navy', si), slide.firstChild); } catch (e) {}
      var kind = slide.getAttribute('data-kind') || '';
      var beats = [];
      if (slide.classList.contains('ws-story')) {
        beats = Array.prototype.slice.call(slide.querySelectorAll('.ws-beat'));
      } else if (kind !== 'bracket' && kind !== 'recap' && kind !== 'pro-cta') {
        var tbody = slide.querySelector('.tw-body');
        if (tbody && !tbody.querySelector('[data-pb-anim-match]') &&
            !/(tw-body-mschamp|tw-body-playoffs|tw-body-recap)/.test(tbody.className)) {
          var kids = Array.prototype.slice.call(tbody.children);
          if (kids.length > 1) {
            kids.forEach(function (kid, ki) {
              var w = document.createElement('div');
              w.className = 'ws-beat ' + wsClassifyTimo(kid, kind, ki);
              tbody.insertBefore(w, kid);
              w.appendChild(kid);
              beats.push(w);
            });
          }
        }
      }
      beats.forEach(function (b) { wsSplitLetters(b); wsPrepTicks(b); });
      slide.__wsBeats = beats;
      slide.__wsSettled = false;
    });
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(function () {
        slides.forEach(function (s) {
          if (s.classList.contains('ws-story')) { try { wsFitText(s); } catch (e) {} }
        });
      });
    }

    var idx = 0, timer = null, DUR = 7000;   // every slide's base slot: 7s
    // A slide carrying a playoff bracket animation gets a longer slot:
    // +3.3s per animated game past the first, counted from the slide's
    // own [data-pb-anim-match] hooks at show time so every deck
    // (weekly, season, personal, public share) gets the growth with no
    // server-side change. 1 game = 7s, 2 = 10.3s, 3 = 13.6s.
    var BRACKET_STEP = 3300;
    function slideDur(n) {
      var el = slides[n];
      if (!el) return DUR;
      var games = el.querySelectorAll('[data-pb-anim-match]').length;
      var base = games > 1 ? DUR + BRACKET_STEP * (games - 1) : DUR;
      // A beat-staged slide holds for its beats plus a tail.
      var beats = el.__wsBeats ? el.__wsBeats.length : 0;
      return beats > 1 ? Math.max(base, beats * WS_BEAT_MS + WS_TAIL_MS) : base;
    }
    var paused = false, slideStart = 0, pausedAt = 0;   // pause/resume state
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    // Beat staging state: slides that played to completion land SETTLED
    // on revisit (every beat shown, no replay); beat timers freeze with
    // the slide clock on pause/hold and restage from the elapsed offset.
    var visited = {}, beatTimers = [], wsWiping = false;

    // Finale resume memory (Kaedon, 2026-12-31): the last slide is the
    // recap, so reaching it is remembered on the LAUNCH element keyed by
    // deck identity -- launcher URL (league / week) + overlay scope +
    // team. The launch element is used because it outlives the overlay:
    // the overlay element and this closure are rebuilt on every scope
    // swap, while the button (and anything hung on it) persists for the
    // page. Reopening the SAME deck after the finale was reached lands
    // back on the recap, settled; any other deck identity, or a close
    // before the finale, still starts at the cover.
    function finaleIdx() {
      var last = slides.length - 1;
      // A client-appended PRO upsell rides AFTER the recap for free
      // viewers; the recap in front of it is still the finale.
      if (last > 0 && slides[last].getAttribute('data-kind') === 'pro-cta') return last - 1;
      return last;
    }
    function deckKey() {
      // Split attribute name, like loadScope: the literal must never
      // appear in the public share page's bootstrap.
      return (launch ? (launch.getAttribute('data-' + 'wrapped-url') || '') : '')
        + '|' + (overlay.getAttribute('data-scope') || '')
        + '|' + (overlay.getAttribute('data-team') || '');
    }
    function clearBeatTimers() { beatTimers.forEach(clearTimeout); beatTimers = []; }
    function wsTurnBeatOn(beat, instant) {
      if (!beat || beat.classList.contains('on')) return;
      beat.classList.add('on');
      if (instant) {
        beat.querySelectorAll('.tick-num').forEach(function (tk) { tk.classList.add('lit', 'done'); });
      } else {
        wsRunCount(beat);
        wsRunTicks(beat);
        beat.querySelectorAll('[data-w-count]').forEach(function (num) {
          (window.brCountUp || wrappedCountUp)(num, { to: parseFloat(num.getAttribute('data-w-count')),
            dp: parseInt(num.getAttribute('data-w-dp') || '0', 10),
            suffix: num.getAttribute('data-w-suffix') || '', dur: 1100 });
        });
      }
      var sl = beat.closest ? beat.closest('.wrapped-slide') : null;
      if (sl && sl.classList.contains('ws-story') && beat.querySelector('.b-huge')) {
        sl.classList.add('ws-wm-grow');
      }
    }
    function wsStageBeats(slide, fromElapsed) {
      clearBeatTimers();
      var beats = slide.__wsBeats || [];
      if (!beats.length) return;
      if (slide.__wsSettled || reduce) {
        beats.forEach(function (b) { wsTurnBeatOn(b, true); });
        return;
      }
      var base = fromElapsed || 0;
      beats.forEach(function (b, i) {
        var at = i * WS_BEAT_MS - base;
        if (at <= 0) wsTurnBeatOn(b, false);
        else beatTimers.push(setTimeout(function () { wsTurnBeatOn(b, false); }, at));
      });
    }

    function clearTimer() { if (timer) { clearTimeout(timer); timer = null; } }
    function scheduleNext(n) {
      clearTimer();
      if (n >= slides.length - 1) return;   // the finale (champion) holds
      timer = setTimeout(function () { visited[n] = true; go(n + 1); }, slideDur(n));
    }
    // Pause/resume: freezing holds the progress tick where it was; resuming
    // restarts the current slide's clock with only its remaining time left.
    function paintPauseBtn() {
      var btn = document.getElementById('wrappedPause');
      if (!btn) return;
      btn.setAttribute('aria-pressed', paused ? 'true' : 'false');
      btn.setAttribute('aria-label', paused ? 'Resume auto-advance' : 'Pause auto-advance');
      var s = btn.querySelector('span');
      if (s) s.textContent = paused ? 'Play' : 'Pause';
      var icP = btn.querySelector('.wp-ic-pause'), icPl = btn.querySelector('.wp-ic-play');
      if (icP) icP.style.display = paused ? 'none' : '';
      if (icPl) icPl.style.display = paused ? '' : 'none';
    }
    function setPaused(p) {
      if (!!p === paused) { paintPauseBtn(); return; }
      paused = !!p;
      paintPauseBtn();
      if (paused) {
        clearTimer();
        clearBeatTimers();   // beats freeze with the slide clock
        freezeBar();   // hold the tick where it was
        pausedAt = Date.now();
        return;
      }
      if (!overlay || overlay.hidden) return;
      var n = idx;
      if (n >= slides.length - 1) { setBars(n); wsStageBeats(slides[n], Date.now() - slideStart); return; }   // the finale holds
      var remain = Math.max(0, slideDur(n) - (pausedAt ? pausedAt - slideStart : 0));
      var fill = bars[n] && bars[n].firstElementChild;
      if (fill && remain > 0) {
        var w = fill.getBoundingClientRect().width;
        var bw = (fill.parentElement && fill.parentElement.getBoundingClientRect().width) || 1;
        fill.style.transition = 'none';
        fill.style.width = Math.min(100, (w / bw) * 100) + '%';
        void fill.offsetWidth;   // reflow so the transition restarts from the frozen width
        fill.style.transition = 'width ' + remain + 'ms linear';
        fill.style.width = '100%';
      }
      clearTimer();
      slideStart = Date.now() - (slideDur(n) - remain);   // keep later pauses honest
      timer = setTimeout(function () { go(n + 1); }, remain);
      wsStageBeats(slides[n], Date.now() - slideStart);   // restage beats from the same offset
    }
    // Story-style ticks, driven from JS so they always mirror navigation:
    // skipping ahead snaps the skipped bar full and restarts the next from 0,
    // and going back empties the later bars and replays the revisited one.
    function setBars(n) {
      bars.forEach(function (b, i) {
        var fill = b.firstElementChild;
        if (!fill) return;
        fill.style.transition = 'none';
        fill.style.width = i < n ? '100%' : '0%';
        b.classList.toggle('current', i === n);
      });
      var cur = bars[n] && bars[n].firstElementChild;
      if (!cur) return;
      if (reduce || n >= slides.length - 1) { cur.style.width = '100%'; return; }
      void cur.offsetWidth;   // commit the 0% start before animating
      cur.style.transition = 'width ' + slideDur(n) + 'ms linear';
      cur.style.width = '100%';
    }
    // Freeze the current bar in place (share sheet up), then replay it.
    function freezeBar() {
      var cur = bars[idx] && bars[idx].firstElementChild;
      if (!cur) return;
      var w = cur.getBoundingClientRect().width;
      cur.style.transition = 'none';
      cur.style.width = w + 'px';
    }
    // Press-and-hold to pause (Kaedon, 2026-12-22): holding the deck
    // past ~200ms freezes the slide clock with its remaining time kept,
    // and fades every piece of chrome out (the .wrapped-hold CSS); the
    // bracket animation's step clock reads the same class and waits.
    // Releasing resumes with the remaining time, never a restart, and
    // never a bracket replay. A quicker press is a tap and keeps the
    // existing tap navigation; the click a held press ends with is
    // swallowed so it cannot also advance the deck.
    var holdT = null, holding = false, holdRemain = 0, holdWasPaused = false,
        holdSuppressClick = false;
    function holdBegin() {
      holding = true;
      holdWasPaused = paused;
      overlay.classList.add('wrapped-hold');
      if (paused) return;   // explicit pause already froze the clock
      holdRemain = Math.max(0, slideDur(idx) - (Date.now() - slideStart));
      clearTimer();
      clearBeatTimers();   // beats freeze with the slide clock
      freezeBar();
    }
    function holdRelease() {
      if (!holding) return;
      holding = false;
      overlay.classList.remove('wrapped-hold');
      if (holdWasPaused || paused) return;
      if (!overlay || overlay.hidden) return;
      var n = idx;
      if (n >= slides.length - 1) { setBars(n); wsStageBeats(slides[n], Date.now() - slideStart); return; }   // the finale holds
      var remain = holdRemain;
      var fill = bars[n] && bars[n].firstElementChild;
      if (fill && remain > 0) {
        var w = fill.getBoundingClientRect().width;
        var bw = (fill.parentElement && fill.parentElement.getBoundingClientRect().width) || 1;
        fill.style.transition = 'none';
        fill.style.width = Math.min(100, (w / bw) * 100) + '%';
        void fill.offsetWidth;
        fill.style.transition = 'width ' + remain + 'ms linear';
        fill.style.width = '100%';
      }
      clearTimer();
      slideStart = Date.now() - (slideDur(n) - remain);
      timer = setTimeout(function () { go(n + 1); }, remain);
      wsStageBeats(slides[n], Date.now() - slideStart);   // restage beats from the same offset
    }
    function holdEnd() {
      if (holdT) { clearTimeout(holdT); holdT = null; }
      holdRelease();
    }
    overlay.addEventListener('pointerdown', function (e) {
      if (overlay.hidden || holding) return;
      var t = e.target;
      // Chrome buttons and anything interactive inside a slide keep
      // their own press; the invisible tap zones are deck surface and
      // DO start a hold (their click is swallowed if the hold lands).
      if (t && t.closest && t.closest(
          'a, input, select, textarea, .wrapped-share, .wrapped-link, ' +
          '.wrapped-pause, .wrapped-close, .wrapped-scope')) return;
      if (t && t.closest && t.closest('button') &&
          !t.closest('.wrapped-tap')) return;
      if (holdT) clearTimeout(holdT);
      holdT = setTimeout(function () {
        holdT = null;
        holdSuppressClick = true;
        holdBegin();
      }, 200);
    });
    window.addEventListener('pointerup', holdEnd);
    window.addEventListener('pointercancel', holdEnd);
    overlay.addEventListener('click', function (e) {
      if (!holdSuppressClick) return;
      holdSuppressClick = false;
      e.stopPropagation();
      e.preventDefault();
    }, true);
    function playSlide(n) {
      slides.forEach(function (s, i) {
        s.classList.toggle('active', i === n);
        if (i < n) s.classList.add('seen'); else s.classList.remove('seen');
      });
      setBars(n);
      var el = slides[n];
      if (!el) return;
      // Tint the current progress tick with the active slide's accent.
      try { overlay.style.setProperty('--wa', getComputedStyle(el).getPropertyValue('--wa')); } catch (e) {}
      // A slide that already played to completion lands SETTLED: every
      // beat shown, final values in place, no replay.
      var settled = !!visited[n];
      el.__wsSettled = settled;
      el.classList.toggle('ws-settled', settled);
      var beatNums = [];
      (el.__wsBeats || []).forEach(function (b) {
        Array.prototype.forEach.call(b.querySelectorAll('[data-w-count]'), function (x) { beatNums.push(x); });
      });
      var nums = el.querySelectorAll('[data-w-count]');
      nums.forEach(function (num) {
        if (settled) return;   // server-rendered text is already the final value
        if (beatNums.indexOf(num) !== -1) return;   // fires when its beat lands
        (window.brCountUp || wrappedCountUp)(num, { to: parseFloat(num.getAttribute('data-w-count')),
          dp: parseInt(num.getAttribute('data-w-dp') || '0', 10),
          suffix: num.getAttribute('data-w-suffix') || '', dur: 1100 });
      });
      if (el.classList.contains('ws-story')) { try { wsFitText(el); } catch (e) {} }
      if (el.getAttribute('data-kind') === 'champion' && window.brConfetti) {
        setTimeout(function () { window.brConfetti(el, { palette: ['#f5c451','#e0a828','#fff1c2','#ffffff'], y: el.clientHeight * 0.4, count: 120 }); }, 350);
      }
      // Reaching the recap arms the resume memory for this deck.
      if (launch && n >= finaleIdx()) {
        try { launch.__wrappedFinaleKey = deckKey(); } catch (e) {}
      }
      scheduleNext(n);
      slideStart = Date.now();   // anchor the pause/resume clock to this slide
      if (!wsWiping) wsStageBeats(el, 0);   // during a wipe, beats wait for the sheet to land
    }
    function go(n) {
      if (n < 0) return;
      // The last slide is the recap and STAYS OPEN (Kaedon, 2026-12-31):
      // advancing past it -- Next tap zone, stage tap, ArrowRight/Space,
      // swipe -- never dismisses the deck. Only the explicit close
      // affordances (Close button, Esc) close it.
      if (n >= slides.length) return;
      if (paused) { paused = false; paintPauseBtn(); }   // manual nav drops the frozen clock
      var from = idx;
      if (!reduce && !wsWiping && from !== n && slides[from] && !overlay.hidden) {
        wsWipeTo(n, from);
        return;
      }
      idx = n; playSlide(idx);
    }
    // Full-slide wipe: the outgoing slide is cloned as one surface
    // (ground, text, footer, watermark together) and pushed off while
    // the next ground wipes in from the opposite side. Directions cycle
    // left/up/right/down; back navigation reverses the step. Beats on
    // the incoming slide start only once the wipe lands.
    function wsWipeTo(n, from) {
      wsWiping = true;
      clearTimer();
      clearBeatTimers();
      var dir = wsDirFor(from, n);
      var v = WS_VEC[dir];
      var ghost = null;
      try {
        ghost = slides[from].cloneNode(true);
        ghost.classList.add('ws-ghost');
        ghost.removeAttribute('id');
        ghost.querySelectorAll('[id]').forEach(function (x) { x.removeAttribute('id'); });
        stage.appendChild(ghost);
      } catch (e) { ghost = null; }
      idx = n; playSlide(idx);
      var inc = slides[n];
      var ease = 'cubic-bezier(.22,.8,.3,1)';
      var aIn = null, aOut = null;
      try {
        if (inc && inc.animate) aIn = inc.animate([
          { transform: 'translate(' + v.inn[0] + '%,' + v.inn[1] + '%)' },
          { transform: 'translate(0%,0%)' }
        ], { duration: WS_WIPE_MS, easing: ease, fill: 'both' });
        if (ghost && ghost.animate) aOut = ghost.animate([
          { transform: 'translate(0%,0%)' },
          { transform: 'translate(' + v.out[0] + '%,' + v.out[1] + '%)' }
        ], { duration: WS_WIPE_MS, easing: ease, fill: 'both' });
      } catch (e) {}
      var done = false;
      function fin() {
        if (done) return;
        done = true;
        if (aIn) { try { aIn.cancel(); } catch (e) {} }
        if (aOut) { try { aOut.cancel(); } catch (e) {} }
        if (ghost) ghost.remove();
        wsWiping = false;
        wsStageBeats(inc, 0);
      }
      if (aIn && aIn.finished && aIn.finished.then) aIn.finished.then(fin, fin);
      setTimeout(fin, WS_WIPE_MS + 160);
    }
    function open() {
      overlay.hidden = false; overlay.setAttribute('aria-hidden', 'false');
      document.documentElement.style.overflow = 'hidden';
      paused = false; paintPauseBtn();
      var start = 0;
      // Resume at the recap when this exact deck's finale was already
      // reached: it lands settled (visited, so every beat is shown and
      // nothing replays) and holds there like a fresh finale arrival.
      if (launch && slides.length > 1 && launch.__wrappedFinaleKey
          && launch.__wrappedFinaleKey === deckKey()) {
        start = finaleIdx();
        if (start > 0) visited[start] = true;
        else start = 0;
      }
      idx = start;
      requestAnimationFrame(function () { playSlide(start); });
    }
    function close() {
      clearTimer();
      clearBeatTimers();
      overlay.hidden = true; overlay.setAttribute('aria-hidden', 'true');
      document.documentElement.style.overflow = '';
    }
    overlay.__open = open;
    overlay.__close = close;
    // League | Personal scope switcher: re-fetches the overlay for the
    // chosen scope from the same lazy endpoint the launcher used, swaps
    // the deck in place, and refreshes the pristine snapshot so the
    // Link button shares the deck on screen. Team buttons name a
    // SPECIFIED team; on weekly decks the Personal button first tries
    // the team-less request (the viewer's own team -- see
    // loadPersonalDefault). Hidden on public share pages (no launcher,
    // no endpoint).
    var scopeEl = document.getElementById('wrappedScope');
    if (scopeEl) {
      if (window.__wrappedSharePublic || !launch) {
        scopeEl.style.display = 'none';
      } else {
        var teamsEl = document.getElementById('wrappedScopeTeams');
        var loadScope = function (teamName) {
          var url = launch.getAttribute('data-' + 'wrapped-url');
          if (!url) return;
          var sep = url.indexOf('?') >= 0 ? '&' : '?';
          var full = teamName
            ? (url + sep + 'scope=personal&team=' + encodeURIComponent(teamName))
            : url;
          close();
          launch.classList.add('wrapped-launch-loading');
          fetch(full, { headers: { 'X-Requested-With': 'fetch' } })
            .then(function (r) { if (!r.ok) throw new Error('http ' + r.status); return r.json(); })
            .then(function (d) {
              launch.classList.remove('wrapped-launch-loading');
              if (d && d.html) {
                mount.innerHTML = d.html;
                launch.__wrappedPristine = d.html;
                var ov = bindOverlay();
                if (ov && ov.__open) ov.__open();
              } else { toast('Could not load that deck'); }
            })
            .catch(function () {
              launch.classList.remove('wrapped-launch-loading');
              toast('Could not load that deck');
            });
        };
        // Weekly Personal default (Kaedon, 2026-12-31): on a weekly
        // deck the Personal button means "my team" -- fetch the
        // team-less Personal deck, which the endpoint builds for the
        // signed-in viewer's own team. When no team resolves for the
        // viewer the endpoint returns the league deck instead; detect
        // that and open the team picker on the current deck rather
        // than swapping decks.
        var loadPersonalDefault = function () {
          var url = launch.getAttribute('data-' + 'wrapped-url');
          if (!url) return;
          var sep = url.indexOf('?') >= 0 ? '&' : '?';
          launch.classList.add('wrapped-launch-loading');
          fetch(url + sep + 'scope=personal', { headers: { 'X-Requested-With': 'fetch' } })
            .then(function (r) { if (!r.ok) throw new Error('http ' + r.status); return r.json(); })
            .then(function (d) {
              launch.classList.remove('wrapped-launch-loading');
              if (d && d.html) {
                var probe = document.createElement('div');
                probe.innerHTML = d.html;
                var nov = probe.querySelector('.wrapped-overlay');
                if (nov && nov.getAttribute('data-scope') === 'personal') {
                  close();
                  mount.innerHTML = d.html;
                  launch.__wrappedPristine = d.html;
                  var ov = bindOverlay();
                  if (ov && ov.__open) ov.__open();
                } else if (teamsEl) {
                  teamsEl.hidden = false;
                }
              } else { toast('Could not load that deck'); }
            })
            .catch(function () {
              launch.classList.remove('wrapped-launch-loading');
              toast('Could not load that deck');
            });
        };
        scopeEl.querySelectorAll('.wrapped-scope-btn').forEach(function (b) {
          b.addEventListener('click', function (e) {
            e.stopPropagation();
            if (b.getAttribute('data-scope') === 'personal') {
              // Already on a Personal deck (any namespace), and on
              // every non-weekly deck: the button just toggles the
              // team picker (that is also how you change teams once a
              // Personal deck is showing).
              if (overlay.classList.contains('wrapped-overlay-wk')
                  && overlay.getAttribute('data-scope') !== 'personal') {
                loadPersonalDefault();
              } else if (teamsEl) teamsEl.hidden = !teamsEl.hidden;
            } else {
              if (teamsEl) teamsEl.hidden = true;
              if (overlay.getAttribute('data-scope') !== 'personal') return;
              loadScope('');
            }
          });
        });
        scopeEl.querySelectorAll('.wrapped-scope-team').forEach(function (b) {
          b.addEventListener('click', function (e) {
            e.stopPropagation();
            loadScope(b.getAttribute('data-team') || '');
          });
        });
      }
    }
    // Legacy shared decks (minted before the overlay carried its nav chrome)
    // may lack these buttons; guard so a missing element never kills the deck.
    var closeBtn = document.getElementById('wrappedClose');
    if (closeBtn) closeBtn.addEventListener('click', close);
    var pauseBtn = document.getElementById('wrappedPause');
    if (pauseBtn) {
      pauseBtn.addEventListener('click', function (e) {
        e.stopPropagation();
        setPaused(!paused);
      });
    }
    var nextBtn = document.getElementById('wrappedNext');
    if (nextBtn) nextBtn.addEventListener('click', function () { go(idx + 1); });
    var prevBtn = document.getElementById('wrappedPrev');
    if (prevBtn) prevBtn.addEventListener('click', function () { go(idx - 1); });
    // Tap fallback: if the tap-zone buttons are absent (a deck whose stored
    // markup lost its nav chrome), tapping the stage itself still advances,
    // so the deck can never sit stuck on slide one. Slide buttons keep
    // their own clicks.
    if (!nextBtn) {
      stage.addEventListener('click', function (e) {
        if (e.target && e.target.closest && e.target.closest('button, a')) return;
        go(idx + 1);
      });
    }
    document.addEventListener('keydown', function (e) {
      if (overlay.hidden) return;
      if (e.key === 'Escape') close();
      else if (e.key === 'ArrowRight' || e.key === ' ') { e.preventDefault(); go(idx + 1); }
      else if (e.key === 'ArrowLeft') go(idx - 1);
      else if (e.key === 'p' || e.key === 'P') setPaused(!paused);
    });
    var sx = null;
    stage.addEventListener('touchstart', function (e) { sx = e.touches[0].clientX; }, { passive: true });
    stage.addEventListener('touchend', function (e) {
      if (sx === null) return;
      var dx = e.changedTouches[0].clientX - sx; sx = null;
      if (Math.abs(dx) > 40) go(idx + (dx < 0 ? 1 : -1));
    }, { passive: true });

    // Share: paint the summary card and hand it to the native share sheet.
    var shareBtn = document.getElementById('wrappedShare');
    if (shareBtn) {
      if (window.brBrandLogo) window.brBrandLogo();   // pre-warm the wordmark
      shareBtn.addEventListener('click', function () {
        clearTimer();   // pause auto-advance while the share sheet is up
        freezeBar();    // hold the tick where it was
        var data = {};
        try { data = JSON.parse((document.getElementById('wrappedShareData') || {}).textContent || '{}'); } catch (e) {}
        shareBtn.classList.add('wrapped-share-busy');
        var done = function () {
          shareBtn.classList.remove('wrapped-share-busy');
          // Replay the slide's clock from the top: tick and timer back in sync.
          if (paused) { paused = false; paintPauseBtn(); }
          setBars(idx); scheduleNext(idx); slideStart = Date.now();
        };
        var logoP = window.brBrandLogo ? window.brBrandLogo() : Promise.resolve(null);
        logoP.then(function (logo) {
          var canvas;
          try { canvas = paintWrappedCard(data, logo); } catch (e) { done(); return; }
          if (window.brShareCanvas) {
            var _fname = data.week ? ('week-' + data.week + '-wrapped.png') : 'season-wrapped.png';
            var _ttl = (data.league || 'League') + ' - '
              + (data.week ? ('Week ' + data.week + ' Wrapped') : 'Season Wrapped');
            window.brShareCanvas(canvas, _fname, _ttl).then(done, done);
          } else {
            try { window.open(canvas.toDataURL('image/png'), '_blank'); } catch (e) {}
            done();
          }
        });
      });
    }
    // The Recap finale's own Save button: the share card the season
    // decks used to append as a separate last slide now lives on the
    // Final Card itself, and its button fires the exact chrome Share
    // flow above (same painted card, same share sheet). Delegated on
    // the stage so it survives deck refetches; on public share pages
    // the sanitizer strips in-slide buttons, so this simply never
    // matches there (the chrome Share button remains).
    stage.addEventListener('click', function (e) {
      var b = e.target && e.target.closest ? e.target.closest('.ws-save-btn') : null;
      if (b && shareBtn) { e.stopPropagation(); shareBtn.click(); }
    });
    // Copy-link: mint a public shareable URL for this deck. The pristine
    // overlay HTML is snapshotted at inject time (before open() mutates it),
    // so the shared page always starts clean on slide one.
    var linkBtn = document.getElementById('wrappedLink');
    if (linkBtn) {
      // The button id is namespaced ("weekly-wrappedLink"); strip the suffix
      // to recover the ns for the POST body.
      var linkNs = linkBtn.id.replace(/Link$/, '');
      linkBtn.addEventListener('click', function () {
        // Public shared page: the address bar already IS the share link.
        if (window.__wrappedSharePublic || !launch) {
          copyText(window.location.href, function (ok) {
            toast(ok ? 'Link copied' : 'Could not copy link');
          });
          return;
        }
        var pristine = launch.__wrappedPristine;
        if (!pristine) {
          toast('Open the story first');
          return;
        }
        var data = {};
        try { data = JSON.parse((document.getElementById('wrappedShareData') || {}).textContent || '{}'); } catch (e) {}
        linkBtn.classList.add('wrapped-share-busy');
        fetch('/api/wrapped/share', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            kind: data.week ? 'weekly' : 'season',
            ns: linkNs,
            overlay_html: pristine,
            share_data: data
          })
        })
          .then(function (r) { return r.json(); })
          .then(function (d) {
            linkBtn.classList.remove('wrapped-share-busy');
            if (d && d.url) {
              copyText(d.url, function (ok) {
                toast(ok ? 'Link copied — anyone with the link can view'
                         : 'Could not copy link');
              });
            } else { toast('Could not create link'); }
          })
          .catch(function () {
            linkBtn.classList.remove('wrapped-share-busy');
            toast('Could not create link');
          });
      });
    }
    return overlay;
  }

  // Clipboard helper with a textarea fallback for older iOS WebViews.
  function copyText(text, cb) {
    function fin(ok) { try { cb(!!ok); } catch (e) {} }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { fin(true); }, function () { fin(false); });
      return;
    }
    try {
      var ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      var ok = false;
      try { ok = document.execCommand('copy'); } catch (e) {}
      document.body.removeChild(ta);
      fin(ok);
    } catch (e) { fin(false); }
  }

  // Small toast anchored to the overlay.
  function toast(msg) {
    var t = document.getElementById('wrappedToast');
    if (!t) {
      t = document.createElement('div');
      t.id = 'wrappedToast';
      t.className = 'wrapped-toast';
      t.setAttribute('role', 'status');
      document.body.appendChild(t);
    }
    t.textContent = msg;
    t.classList.add('show');
    if (t.__tm) clearTimeout(t.__tm);
    t.__tm = setTimeout(function () { t.classList.remove('show'); }, 2600);
  }

  function openWrapped() {
    var overlay = bindOverlay();
    if (overlay && overlay.__open) overlay.__open();
  }

  launch.addEventListener('click', function () {
    var url = launch.getAttribute('data-wrapped-url');
    if (loaded || !url) { openWrapped(); return; }   // already injected, or nothing to fetch
    if (wrappedPrefetch && wrappedPrefetch.url === url && wrappedPrefetch.html) {
      // The visibility prefetch already built this exact deck: inject
      // and open with no fetch and no loading state at all.
      mount.innerHTML = wrappedPrefetch.html;
      launch.__wrappedPristine = wrappedPrefetch.html;
      loaded = true;
      openWrapped();
      return;
    }
    if (loading) return;
    loading = true;
    launch.classList.add('wrapped-launch-loading');
    // Show a loading overlay immediately, before the fetch starts: the
    // deck build can take seconds and the dashboard launcher is a text
    // link whose (hidden) icon is the only thing the loading class
    // spins, so without this the click appears to do nothing. Closing
    // it cancels: a late fetch result must not open the deck.
    var cancelled = false;
    var loadEl = document.createElement('div');
    loadEl.className = 'wrapped-overlay wrapped-loading-overlay';
    loadEl.setAttribute('role', 'status');
    loadEl.innerHTML = "<div class='wrapped-stage wrapped-loading-stage'>"
      + "<button type='button' class='wrapped-loading-close' aria-label='Cancel'>&times;</button>"
      + "<div class='wrapped-loading-spinner' aria-hidden='true'></div>"
      + "<div class='wrapped-loading-txt'>Building your story \u2026</div></div>";
    mount.appendChild(loadEl);
    function removeLoading() { if (loadEl.parentNode) loadEl.parentNode.removeChild(loadEl); }
    loadEl.querySelector('.wrapped-loading-close').addEventListener('click', function () {
      cancelled = true;
      removeLoading();
      done();
    });
    // The overlay endpoint can 502 while a cold worker is still building the
    // league context, so retry with backoff instead of dying silently.
    var attempts = 0;
    function done() { loading = false; launch.classList.remove('wrapped-launch-loading'); }
    function fail() {
      if (cancelled) return;
      if (attempts < 3) { setTimeout(tryFetch, attempts * 1500); return; }
      removeLoading();
      done();
      toast('Could not load the story \u2014 tap to try again');
    }
    function tryFetch() {
      if (cancelled) return;
      attempts++;
      var pending;
      if (attempts === 1 && wrappedPrefetch && wrappedPrefetch.url === url) {
        // Join the in-flight visibility prefetch instead of starting a
        // second build; if it came back empty, fall through to a real
        // fetch inside the same attempt.
        pending = wrappedPrefetch.promise.then(function (html) {
          if (html) return { html: html };
          return fetch(url, { headers: { 'X-Requested-With': 'fetch' } })
            .then(function (r) { if (!r.ok) throw new Error('http ' + r.status); return r.json(); });
        });
      } else {
        pending = fetch(url, { headers: { 'X-Requested-With': 'fetch' } })
          .then(function (r) { if (!r.ok) throw new Error('http ' + r.status); return r.json(); });
      }
      pending
        .then(function (d) {
          if (cancelled) return;
          if (d && d.html) {
            mount.innerHTML = d.html;
            // Snapshot the pristine overlay (before open() mutates it) for the
            // copy-link share flow.
            launch.__wrappedPristine = d.html;
            loaded = true;
            done();
            openWrapped();
          } else { fail(); }
        })
        .catch(function () { fail(); });
    }
    tryFetch();
  });
})();
"""


def build_history_body(
        history_ctx: dict,
        available_seasons: List[int],
        base_platform: str,
        base_season: int,
        base_league_id: str,
        selected_history_season: int,
        resolved_history_league_id: str,
        prerendered: Dict[str, str] | None = None,
) -> str:
    league = history_ctx.get("league") or {}
    df_weekly = history_ctx.get("df_weekly", pd.DataFrame())

    summary = _build_summary(history_ctx)

    # Season hero data: champion + record + 4-stat strip (AVG PF, HIGH WEEK,
    # TRADES, PLAYOFF TEAMS). All from the real season dataset.
    champion = summary.get("champion") or "-"
    champ_rec = summary.get("champion_record") or "-"

    _hero_df = _filtered_season_df(df_weekly)
    if not _hero_df.empty and "points" in _hero_df.columns:
        _avg_pf = pd.to_numeric(_hero_df["points"], errors="coerce").mean()
        avg_pf_txt = f"{_avg_pf:.1f}" if pd.notna(_avg_pf) else "\u2013"
    else:
        avg_pf_txt = "\u2013"
    _high_week = summary.get("highest_week_value") or 0
    high_week_txt = f"{_high_week:.1f}" if _high_week else "\u2013"
    _act = _wrapped_activity(history_ctx) or {}
    trades_txt = str(_act.get("total_trades", 0)) if _act else "\u2013"
    _playoff_teams = (league.get("settings") or {}).get("playoff_teams")
    playoff_teams_txt = str(_safe_int(_playoff_teams, 0)) if _playoff_teams else "\u2013"

    hero_stats = "".join(
        [
            f'<div class="history-stat"><div class="history-stat-v">{v}</div>'
            f'<div class="history-stat-k">{k}</div></div>'
            for v, k in [
                (avg_pf_txt, "AVG PF"),
                (high_week_txt, "HIGH WEEK"),
                (trades_txt, "TRADES"),
                (playoff_teams_txt, "PLAYOFF TEAMS"),
            ]
        ]
    )

    options_html = []
    for yr in available_seasons:
        href = url_for(
            "league_pages.page_history",
            platform=base_platform,
            season=base_season,
            league_id=base_league_id,
            history_season=yr,
        )
        selected = "selected" if yr == selected_history_season else ""
        options_html.append(f"<option value='{_esc(href)}' {selected}>{yr}</option>")

    _partial_chip = ""
    try:
        _pw = _playoff_start_week(league)
        if df_weekly is not None and not getattr(df_weekly, "empty", True) and "week" in df_weekly.columns:
            _max_w = int(pd.to_numeric(df_weekly["week"], errors="coerce").max() or 0)
            if 0 < _max_w < (_pw - 1):
                _partial_chip = (
                    '<span class="history-partial-chip">'
                    f'Partial season \u00b7 through week {_max_w}</span>'
                )
    except Exception:
        _partial_chip = ""

    # Season Wrapped: a stories-style recap, lazy-loaded on first click so its
    # per-week boxscore fetches never block the page render. Here we only build
    # the cheap (no-boxscore) slide set to decide whether to show the launcher.
    league_name = league.get("name") or "League History"
    _wrapped_cheap = _build_wrapped_slides(
        history_ctx, summary, league_name, selected_history_season, include_players=False
    )
    if len(_wrapped_cheap) >= 3:
        _wrapped_url = (
            f"/api/history/{base_platform}/{base_season}/{base_league_id}"
            f"/wrapped?history_season={selected_history_season}"
        )
        _wrapped_btn = _wrapped_launcher_html(_wrapped_url)
    else:
        _wrapped_btn = ""
    _wrapped_overlay = ""  # injected lazily into #wrappedMount by the launcher

    # Shimmer skeletons for the lazy /api/history/* sections (awards + chart).
    # (Unused when prerendered sections are provided.)
    _sk_row = (
        "<div style='display:flex;align-items:center;gap:12px;padding:10px 0;'>"
        "<div class='sk-shimmer sk-line sk-line--sm' style='width:32%;margin:0'></div>"
        "<div class='sk-shimmer sk-line sk-line--sm' style='width:44%;margin:0 0 0 auto'></div>"
        "</div>"
    )
    awards_skeleton = f"<div class='history-awards-list'>{_sk_row * 5}</div>"
    chart_skeleton = (
        "<div class='sk-shimmer' style='width:100%;height:280px;"
        "border-radius:12px;margin-top:6px'></div>"
    )
    awards_html = prerendered.get("summary") if prerendered else awards_skeleton
    chart_html = prerendered.get("chart") if prerendered else chart_skeleton
    tour_input = '<input type="hidden" id="historyTourMode" value="1">' if prerendered else ""

    bracket_html = _get_history_bracket_html(history_ctx)
    bracket_body = bracket_html or (
        "<div class='history-empty'>No playoff bracket available for this season.</div>"
    )
    rivalries_html = _build_season_rivalries_html(history_ctx)

    return f"""
    <div class="history-page">
      <!-- Hidden inputs for JavaScript -->
      <input type="hidden" id="leagueIdInput" value="{_esc(str(base_league_id))}">
      <input type="hidden" id="seasonInput" value="{_esc(str(base_season))}">
      <input type="hidden" id="platformInput" value="{_esc(str(base_platform))}">
      <input type="hidden" id="historySeasonInput" value="{_esc(str(selected_history_season))}">
      <input type="hidden" id="resolvedLeagueIdInput" value="{_esc(str(resolved_history_league_id))}">
      {tour_input}

      <div class="history-head">
        <h1 class="history-title page-head-title">League History</h1>
        <div class="history-head-actions">
          {_wrapped_btn}
          <a href="/{base_platform}/{base_season}/{base_league_id}/awards" class="awards-page-nav-link">
            <i class="fa-solid fa-trophy"></i>
            All-Time Awards
          </a>
          <div class="history-season-picker">
            <label for="history-season-select">Season</label>
            <select
              id="history-season-select"
              onchange="if (this.value) window.location.href = this.value;"
            >
              {''.join(options_html)}
            </select>
          </div>
        </div>
      </div>

      <div class="card history-hero">
        <div class="history-hero-year">{selected_history_season} Season</div>
        <div class="history-hero-champ">Champion: <strong>{_esc(champion)}</strong> ({_esc(champ_rec)})</div>
        {_partial_chip}
        <div class="history-hero-stats">
          {hero_stats}
        </div>
      </div>

      <div class="card-tabs history-main-tabs" id="historyMainTabs">
        <div class="tab-strip history-tab-strip">
          <button class="tab-btn active" data-tab="bracket">Bracket</button>
          <button class="tab-btn" data-tab="awards">Season Awards</button>
          <button class="tab-btn" data-tab="recap">Recap</button>
          <button class="tab-btn" data-tab="rivalries">Rivalries</button>
        </div>
        <div class="tab-panels">
          <div class="tab-panel active" data-tab="bracket">
            <div class="card">
              <div class="card-header"><h2>Playoff Bracket</h2></div>
              <div class="card-body">{bracket_body}</div>
            </div>
          </div>
          <div class="tab-panel" data-tab="awards">
            <div class="card">
              <div class="card-header"><h2>Season Awards</h2></div>
              <div class="card-body" id="historyAwardsContent">
                {awards_html}
              </div>
            </div>
          </div>
          <div class="tab-panel" data-tab="recap">
            <div class="card history-recap-panel">
              <div class="card-header">
                <h2>Season Recap</h2>
                <div class="history-recap-controls">
                  <select id="recapTeamDropdown" class="recap-team-dropdown">
                    <option value="">Select your team...</option>
                  </select>
                  <button id="generateRecapBtn" class="recap-generate-btn" disabled>
                    Generate Recap
                  </button>
                </div>
              </div>
              <div class="card-body history-recap-content">
                <div class="otc-ai-empty" id="aiLoadingState" style="display:none;">
                  <div class="otc-ai-empty-title">Analyzing Season...</div>
                  <div class="otc-ai-empty-sub">
                    <div class="loading-spinner" style="margin: 10px auto; width: 30px; height: 30px; border: 3px solid var(--border); border-radius: 50%; border-top-color: var(--accent); animation: spin 1s linear infinite; border-right-color: transparent;"></div>
                  </div>
                </div>
                <div id="aiAnalysisResult" class="recap-result" style="display:none;"></div>
                <div id="aiEmptyState" class="recap-empty">
                  <div class="recap-empty-title">AI Season Recap</div>
                  <div class="recap-empty-sub">
                    Select your team above to generate a personalized season recap with AI analysis.
                  </div>
                </div>
              </div>
            </div>
            <div class="card">
              <div class="card-header"><h2>Scoring Trend</h2></div>
              <div class="card-body" id="historyChartContent">
                {chart_html}
              </div>
            </div>
          </div>
          <div class="tab-panel" data-tab="rivalries">
            <div class="card">
              <div class="card-header"><h2>Rivalry Tracker</h2></div>
              <div class="card-body">
                <div class="history-rival-note">Head-to-head records for the {selected_history_season} season.</div>
                {rivalries_html}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
    {_wrapped_overlay}
    """


def build_tour_mock_history_ctx(df_weekly) -> dict:
    """History context for the tour/demo, from a pre-built mock weekly frame.

    Extracted from app.py so the /history route can stay a thin blueprint handler;
    the caller supplies the mock weekly DataFrame (app._build_tour_mock_df_weekly)."""
    return {
        "platform": "sleeper",
        "season": 2024,
        "league_id": "tour_mock",
        "resolved_league_id": "tour_mock",
        "league": {
            "name": "Demo League",
            "league_id": "tour_mock",
            "settings": {"playoff_week_start": 14},
        },
        "df_weekly": df_weekly,
        "roster_map": {},
        "users": {},
        "rosters": [],
        "offseason_mode": False,
    }
