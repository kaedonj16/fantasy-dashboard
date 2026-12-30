from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import re
from math import sqrt

import pandas as pd

from dashboard_services.ai.cache import AI_CACHE_DIR, save_cached_ai_text
from dashboard_services.ai.client import (
    AIRateLimitError,
    AIUnavailableError,
    clean_ai_text,
    get_ai_client,
)
from dashboard_services.ai.prompts import OPENAI_MODEL
from dashboard_services.ai.renderer import ai_available
from utils.all_play import all_play_analysis

logger = logging.getLogger(__name__)

_CLOSE_PROBABILITY_MIN = 45
_CLOSE_PROBABILITY_MAX = 55


def _load_recap_no_ttl(cache_key: str) -> str | None:
    """Load a cached weekly recap without applying the global TTL.
    The cache key includes the league/season/week, so once a week's
    recap is written it remains valid until that week regenerates."""
    path = AI_CACHE_DIR / f"{cache_key}.json"
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj.get("content")
    except Exception:
        return None


def _recap_cache_key(league_id: str, season, source_week: int,
                     platform: str = "sleeper", score_revision: str = "") -> str:
    """Platform/version/revision-aware identity for the stable historical story."""
    suffix = f"_{score_revision}" if score_revision else ""
    return f"weekly_recap_{str(platform).lower()}_{league_id}_{season}_w{source_week}_v14_story{suffix}"


def _gotw_cache_key(platform: str, league_id: str, season, target_week: int) -> str:
    return f"weekly_gotw_{str(platform).lower()}_{league_id}_{season}_w{target_week}_v2"


def _narrative_cache_key(platform, league_id, season, target_week, game: dict) -> str:
    """Key prose by stable, material facts; live projections remain uncached HTML."""
    fields = ("matchup_id", "roster_id_a", "roster_id_b", "team_a", "team_b",
              "record_a", "record_b", "rank_a", "rank_b", "streak_a", "streak_b",
              "h2h", "why")
    context = {key: game.get(key) for key in fields}
    for key in ("out_a", "out_b", "maybe_a", "maybe_b", "bye_a", "bye_b"):
        context[key] = [(p.get("name"), p.get("status")) for p in game.get(key) or []]
    digest = hashlib.sha256(json.dumps(context, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return (f"weekly_gotw_narrative_{str(platform).lower()}_{league_id}_{season}_"
            f"w{target_week}_v3_{digest}")


def _fallback_preview(game: dict) -> str:
    """Build restrained, factual prose without treating absent projections as tied."""
    a, b = str(game.get("team_a") or "Team A"), str(game.get("team_b") or "Team B")
    sentences = [f"{a} and {b} meet in a matchup with a real reason to watch."]
    wp = game.get("win_prob_a")
    if isinstance(wp, (int, float)) and _CLOSE_PROBABILITY_MIN <= wp <= _CLOSE_PROBABILITY_MAX:
        sentences.append("The projections have it close enough that either lineup could swing it.")
    elif (game.get("h2h") or {}).get("meetings"):
        sentences.append("They have already met this season, so this is a chance to revisit that result.")
    elif game.get("streak_a", "").startswith("W") or game.get("streak_b", "").startswith("W"):
        hot = a if str(game.get("streak_a", "")).startswith("W") else b
        sentences.append(f"{hot} comes in with some recent momentum.")
    concerns = [p.get("name") for side in ("out_a", "out_b", "maybe_a", "maybe_b")
                for p in game.get(side) or [] if p.get("name")]
    if concerns:
        sentences.append(f"Keep an eye on {concerns[0]}'s availability before lineups lock.")
    return " ".join(sentences[:4])


def _validate_gotw_selection(selection, platform: str, league_id: str, season,
                             target_week: int) -> dict | None:
    if not isinstance(selection, dict):
        return None
    expected = {"platform": str(platform or "").lower(), "league_id": str(league_id),
                "season": str(season), "target_week": int(target_week)}
    if any(str(selection.get(k, "")).lower() != str(v).lower() for k, v in expected.items()):
        return None
    ids = selection.get("roster_ids")
    return selection if isinstance(ids, list) and len(ids) == 2 and all(str(x) for x in ids) else None


# ── Durable GOTW selection store ─────────────────────────────────────────────
# The AI file cache lives on the web service's ephemeral disk, so a selection
# written during the previous week vanishes on the next deploy -- and with it
# every after-the-fact reader (the recap scoreboard's GOTW chip can only be
# resolved once the week has been played). Redis is already provisioned for
# the league-context store and survives deploys, so it holds the durable copy;
# the file remains the fast local copy. Fail-soft throughout, mirroring
# espn_draft_relay: Redis down or unconfigured degrades to file-only behavior.

def _gotw_redis_key(cache_key: str) -> str:
    return f"gotw_selection:{cache_key}"


def _gotw_redis_client():
    url = (os.environ.get("REDIS_URL") or "").strip()
    if not url:
        return None
    try:
        import redis  # type: ignore
        return redis.from_url(url, socket_timeout=1.5, socket_connect_timeout=1.5)
    except Exception:
        return None


def _gotw_selection_from_redis(cache_key: str) -> dict | None:
    client = _gotw_redis_client()
    if client is None:
        return None
    try:
        raw = client.get(_gotw_redis_key(cache_key))
    except Exception:
        return None
    if not raw:
        return None
    try:
        selection = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return selection if isinstance(selection, dict) else None


def save_gotw_selection(platform: str, league_id: str, season, selection: dict) -> None:
    """Persist a GOTW selection to the file cache AND Redis (the durable copy).

    Selections are permanent facts about a week, so the Redis copy carries no
    TTL. Never raises: a failed save just leaves the chip to the historical
    recovery path.
    """
    if not isinstance(selection, dict) or selection.get("target_week") is None:
        return
    try:
        cache_key = _gotw_cache_key(platform, league_id, season, int(selection["target_week"]))
    except (TypeError, ValueError):
        return
    try:
        save_cached_ai_text(cache_key, "", metadata={"gotw_selection": selection})
    except Exception:
        logger.debug("[gotw] file save skipped", exc_info=True)
    client = _gotw_redis_client()
    if client is None:
        return
    try:
        client.set(_gotw_redis_key(cache_key), json.dumps(selection))
    except Exception:
        logger.debug("[gotw] redis save skipped", exc_info=True)


def get_cached_gotw_selection(platform: str, league_id: str, season, target_week: int) -> dict | None:
    """Return the deterministic selection shared with the Matchups badge.

    File cache first, then the durable Redis copy (backfilling the file so
    later reads on this disk stay local).
    """
    cache_key = _gotw_cache_key(platform, league_id, season, target_week)
    path = AI_CACHE_DIR / f"{cache_key}.json"
    selection = None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        selection = (obj.get("metadata") or {}).get("gotw_selection")
    except (OSError, ValueError, TypeError):
        selection = None
    validated = _validate_gotw_selection(selection, platform, league_id, season, target_week)
    if validated is not None:
        return validated
    validated = _validate_gotw_selection(
        _gotw_selection_from_redis(cache_key), platform, league_id, season, target_week)
    if validated is not None:
        try:
            save_cached_ai_text(cache_key, "", metadata={"gotw_selection": validated})
        except Exception:
            logger.debug("[gotw] file backfill skipped", exc_info=True)
        return validated
    return None


def compute_historical_gotw_selection(
        df_weekly: pd.DataFrame,
        matchups_by_week: dict,
        target_week: int,
        team_by_rid: dict,
        league: dict,
) -> dict | None:
    """Reconstruct the GOTW pick for an already-played week.

    Recovery path for when the cached selection is gone (the file cache does
    not survive deploys, and a completed week's pick can never be re-cached by
    the preview writers). Runs the SAME picker as the pre-week preview using
    the signals that remain knowable after the fact -- all-play strength,
    records/ranks/streaks entering the week, prior meetings, playoff stakes --
    with no projection context: projected closeness and availability drama are
    unknowable historically and score 0 for every game, so they cannot distort
    the ranking. Returns a selection dict (marked recovered) or None.
    """
    try:
        target_week = int(target_week)
    except (TypeError, ValueError):
        return None
    source_week = target_week - 1
    if source_week < 1 or df_weekly is None or getattr(df_weekly, "empty", True):
        return None
    raw = ((matchups_by_week or {}).get(target_week)
           or (matchups_by_week or {}).get(str(target_week)) or [])
    if not raw:
        return None
    try:
        storylines = _build_team_storylines(df_weekly, source_week, team_by_rid)
        if not storylines:
            return None
        settings = (league or {}).get("settings") or {}
        playoff_start = int(settings.get("playoff_week_start") or 14)
        playoff_teams = int(settings.get("playoff_teams") or 6)
        nctx = {
            "matchups": raw,
            "is_playoff": target_week >= playoff_start,
            "playoff_round_label": "Playoff game",
        }
        preview = _build_next_week_preview(
            df_weekly, {str(s["rid"]): s for s in storylines}, source_week,
            playoff_start, playoff_teams, len(storylines), nctx,
            is_dynasty=_league_is_dynasty(league))
    except Exception:
        logger.warning("[gotw] historical recovery failed", exc_info=True)
        return None
    game = (preview or {}).get("game_of_the_week") or {}
    roster_ids = [str(game.get("roster_id_a") or ""), str(game.get("roster_id_b") or "")]
    if not all(roster_ids):
        return None
    return {"source_week": source_week, "target_week": target_week,
            "matchup_id": game.get("matchup_id"), "roster_ids": roster_ids,
            "recovered": True}


def _streak_for(results: list[str]) -> str:
    """Compute current streak like 'W3' or 'L2' from a list of 'W'/'L' results."""
    if not results:
        return "-"
    last = results[-1]
    n = 1
    for r in reversed(results[:-1]):
        if r == last:
            n += 1
        else:
            break
    return f"{last}{n}"


_STREAK_WORDS = {"W": "win", "L": "losing", "T": "tie"}


def _streak_phrase(code) -> str:
    """Human wording for a streak code: 'W3' -> '3-game win streak'.

    The code is data, never prose. Returns '' for anything that is not a
    streak code (including the '-' no-games placeholder).
    """
    m = re.fullmatch(r"([WLT])(\d{1,2})", str(code or "").strip())
    if not m:
        return ""
    return f"{int(m.group(2))}-game {_STREAK_WORDS[m.group(1)]} streak"


def _humanize_streak_codes(text: str) -> str:
    """Rewrite streak codes in prose as natural streak wording.

    The model sometimes copies the payload's raw codes verbatim, producing
    'the W3 run has them looking steady' instead of 'the 3-game win streak
    has them looking steady'. Covers the shapes it actually produces:
    'on W3', 'W3 run/streak/skid', a parenthesised '(W3)', and a bare code.
    """
    if not text:
        return text
    # "Team on W3" needs the article: "Team on a 3-game win streak".
    t = re.sub(r"\bon (?:a |an )?([WLT]\d{1,2})\b",
               lambda m: f"on a {_streak_phrase(m.group(1))}", text)
    # A code followed by its own noun collapses into the phrase alone.
    t = re.sub(r"\b([WLT]\d{1,2})\s+(?:run|streak|skid|slide|stretch)\b",
               lambda m: _streak_phrase(m.group(1)), t)
    # Any remaining bare code.
    t = re.sub(r"\b([WLT]\d{1,2})\b",
               lambda m: _streak_phrase(m.group(1)), t)
    return t


def _build_team_storylines(
        df_weekly: pd.DataFrame,
        selected_week: int,
        team_by_rid: dict,
        unsettled_weeks: set | None = None,
) -> list[dict]:
    """For each team, compute record/rank/streak before and after the selected week.

    ``unsettled_weeks`` are weeks whose games are not decided results
    (a non-final leg of a multi-week playoff round, #3982 PR2): their
    rows are excluded from the W/L sequences exactly like no-game
    rows, so records, streaks and ranks do not move on a leg. The
    week's own points still surface via week_result below, with the
    won flag left None.
    """
    fin_df = df_weekly[(df_weekly["finalized"] == True) & (df_weekly["week"] <= selected_week)].copy()
    if fin_df.empty:
        return []

    fin_df["win"] = fin_df["points"] > fin_df["points_against"]
    _unsettled = {int(w) for w in (unsettled_weeks or set())}

    # Build per-team history sorted by week
    teams: dict[str, dict] = {}
    for rid, grp in fin_df.groupby("roster_id"):
        # Rows with no points_against are weeks with no game (a playoff
        # bye / eliminated team since the df root pairing fix): they must
        # not fabricate a result -- the W/L/T derivation below would read
        # the NaN comparison as a tie. Played rows always carry a number.
        if "points_against" in grp.columns:
            grp = grp[grp["points_against"].notna()]
        if _unsettled:
            grp = grp[~grp["week"].astype(int).isin(_unsettled)]
        if grp.empty:
            continue
        grp = grp.sort_values("week")
        results = ["W" if float(row["points"]) > float(row["points_against"]) else
                   "L" if float(row["points"]) < float(row["points_against"]) else "T"
                   for _, row in grp.iterrows()]
        # Snapshot through selected_week
        owner = str(grp["owner"].iloc[0])
        _av = ""
        if "avatar" in grp.columns:
            _av0 = grp["avatar"].iloc[0]
            _av = str(_av0) if pd.notna(_av0) else ""
        teams[str(rid)] = {
            "rid": str(rid),
            "team": team_by_rid.get(str(rid), owner),
            "owner": owner,
            "avatar": _av,
            "results": results,
            "weeks": [int(w) for w in grp["week"].tolist()],
            "pts_by_week": [float(p) for p in grp["points"].tolist()],
        }

    # Compute snapshots BEFORE selected_week
    snap_before: dict[str, dict] = {}
    snap_after: dict[str, dict] = {}
    for rid, t in teams.items():
        # Before this week: only weeks < selected_week
        before_idx = [i for i, w in enumerate(t["weeks"]) if w < selected_week]
        wins_b = sum(1 for i in before_idx if t["results"][i] == "W")
        losses_b = sum(1 for i in before_idx if t["results"][i] == "L")
        ties_b = sum(1 for i in before_idx if t["results"][i] == "T")
        pf_b = sum(t["pts_by_week"][i] for i in before_idx)
        snap_before[rid] = {
            "wins": wins_b, "losses": losses_b, "ties": ties_b, "pf": pf_b,
            "streak": _streak_for([t["results"][i] for i in before_idx]),
        }
        # After (through this week, inclusive)
        wins_a = sum(1 for r in t["results"] if r == "W")
        losses_a = sum(1 for r in t["results"] if r == "L")
        ties_a = sum(1 for r in t["results"] if r == "T")
        pf_a = sum(t["pts_by_week"])
        snap_after[rid] = {
            "wins": wins_a, "losses": losses_a, "ties": ties_a, "pf": pf_a,
            "streak": _streak_for(t["results"]),
        }

    # Compute rank (1 = best) by wins then PF
    def _rank(snap_map):
        items = list(snap_map.items())
        items.sort(key=lambda x: (-x[1]["wins"], -x[1]["pf"]))
        return {rid: i + 1 for i, (rid, _s) in enumerate(items)}

    rank_before = _rank(snap_before)
    rank_after = _rank(snap_after)

    # This-week result per team
    week_df = df_weekly[(df_weekly["week"] == selected_week) & (df_weekly["finalized"] == True)]
    week_result_by_rid: dict[str, dict] = {}
    for _, row in week_df.iterrows():
        rid = str(row.get("roster_id"))
        week_result_by_rid[rid] = {
            "pts": float(row["points"]) if pd.notna(row.get("points")) else None,
            "opp_pts": float(row["points_against"]) if pd.notna(row.get("points_against")) else None,
            "won": (bool(row["points"] > row["points_against"])
                    if pd.notna(row.get("points")) and pd.notna(row.get("points_against"))
                    and selected_week not in _unsettled else None),
        }

    storylines = []
    for rid, t in teams.items():
        wr = week_result_by_rid.get(rid, {})
        before = snap_before[rid]
        after = snap_after[rid]

        season_weeks = [
            {
                "week": t["weeks"][i],
                "result": t["results"][i],
                "pts": round(t["pts_by_week"][i], 1),
            }
            for i in range(len(t["weeks"]))
        ]

        storylines.append({
            "rid": rid,
            "team": t["team"],
            "owner": t["owner"],
            "avatar": t.get("avatar", ""),
            "this_week_pts": wr.get("pts"),
            "opp_pts": wr.get("opp_pts"),
            "won_this_week": wr.get("won"),
            "record_before": f"{before['wins']}-{before['losses']}" + (f"-{before['ties']}" if before['ties'] else ""),
            "record_after": f"{after['wins']}-{after['losses']}" + (f"-{after['ties']}" if after['ties'] else ""),
            "rank_before": rank_before.get(rid),
            "rank_after": rank_after.get(rid),
            "rank_change": (rank_before.get(rid) or 0) - (rank_after.get(rid) or 0),  # +ve = moved up
            "streak": after["streak"],
            "streak_before": before["streak"],
            "pf_after": round(after["pf"], 1),
            "season_weeks": season_weeks,
        })

    storylines.sort(key=lambda x: x["rank_after"] or 99)
    return storylines


def _parse_record(text) -> tuple[int, int, int]:
    """'6-1' / '6-1-1' -> (wins, losses, ties)."""
    parts = str(text or "0-0").split("-")
    try:
        wins = int(parts[0])
        losses = int(parts[1])
        ties = int(parts[2]) if len(parts) > 2 else 0
    except (ValueError, IndexError):
        return 0, 0, 0
    return wins, losses, ties


def _division_record_text(rec) -> str:
    """(wins, losses, ties) division record as '2-1' (ties only when > 0),
    matching the division half of utils.standings.format_record."""
    if not rec:
        return "0-0"
    w, l, t = (int(x or 0) for x in rec)
    text = f"{w}-{l}"
    if t:
        text += f"-{t}"
    return text


def _build_division_races(
        df_weekly: pd.DataFrame,
        storylines: list[dict],
        selected_week: int,
        division_by_rid: dict | None,
        division_names: dict | None,
) -> list[dict]:
    """Division standings for the story payload, in leagues with divisions.

    Ordered exactly like the recap page's own standings card (overall wins,
    then division win%, then PF) with division records from
    utils.standings.division_records on the same week-capped frame, so every
    fact the story can cite matches the standings shown on the page. Returns
    [] when the league has no active divisions (fewer than two assigned
    division ids, or fewer than two divisions with 2+ teams): division-less
    leagues keep today's payload byte for byte.
    """
    if not division_by_rid or not storylines or df_weekly is None or df_weekly.empty:
        return []
    by_rid: dict[int, int] = {}
    for rid, div in division_by_rid.items():
        try:
            by_rid[int(rid)] = int(div or 0)
        except (TypeError, ValueError):
            continue
    if len({d for d in by_rid.values() if d}) < 2:
        return []

    from utils.standings import division_records, division_win_pct

    capped = df_weekly[(df_weekly["finalized"] == True) & (df_weekly["week"] <= selected_week)]
    div_recs = division_records(capped, by_rid)
    names: dict[int, str] = {}
    for div, name in (division_names or {}).items():
        try:
            if name:
                names[int(div)] = str(name)
        except (TypeError, ValueError):
            continue

    grouped: dict[int, list[dict]] = {}
    for s in storylines:
        try:
            rid_i = int(s["rid"])
        except (TypeError, ValueError):
            continue
        div = by_rid.get(rid_i) or 0
        if not div:
            continue
        wins, losses, _ties = _parse_record(s.get("record_after"))
        grouped.setdefault(div, []).append({
            "team": s["team"],
            "wins": wins, "losses": losses,
            "record": s["record_after"],
            "division_record": _division_record_text(div_recs.get(rid_i, (0, 0, 0))),
            "_div_rec": div_recs.get(rid_i, (0, 0, 0)),
            "overall_rank": s.get("rank_after"),
            "pf": s.get("pf_after") or 0.0,
        })

    races = []
    for div in sorted(grouped):
        teams = grouped[div]
        if len(teams) < 2:
            continue
        teams.sort(key=lambda x: (-x["wins"], -division_win_pct(x["_div_rec"]), -x["pf"]))
        leader = teams[0]
        rows = []
        for i, tm in enumerate(teams, 1):
            games_back = ((leader["wins"] - tm["wins"]) + (tm["losses"] - leader["losses"])) / 2.0
            rows.append({
                "team": tm["team"],
                "record": tm["record"],
                "division_record": tm["division_record"],
                "division_rank": i,
                "overall_rank": tm["overall_rank"],
                "games_back": games_back,
            })
        races.append({
            "name": names.get(div) or f"Division {div}",
            "leader": leader["team"],
            "leader_record": leader["record"],
            "leader_division_record": leader["division_record"],
            "leader_leads_league": leader["overall_rank"] == 1,
            "tight": len(rows) > 1 and rows[1]["games_back"] <= 1.0,
            "teams": rows,
        })
    return races if len(races) >= 2 else []


def _build_matchup_context(
        df_weekly: pd.DataFrame,
        selected_week: int,
        team_by_rid: dict,
        division_by_rid: dict | None = None,
        division_names: dict | None = None,
        week_pairs: list | None = None,
        unsettled: bool = False,
) -> list[dict]:
    """For each matchup this week, compute h2h record and prior meetings this season.

    ``unsettled`` marks this week's games as not decided (a non-final
    leg of a multi-week playoff round): the entry keeps both teams'
    points but names no winner.
    """
    fin_df = df_weekly[(df_weekly["finalized"] == True) & (df_weekly["week"] <= selected_week)].copy()
    if fin_df.empty:
        return []

    # (week, matchup_id) -> [(rid, pts)]
    pairs: dict[tuple, list] = {}
    for _, row in fin_df.iterrows():
        key = (int(row["week"]), int(row.get("matchup_id") or 0))
        pairs.setdefault(key, []).append((str(row["roster_id"]), float(row["points"])))

    this_week = {k: v for k, v in pairs.items() if k[0] == selected_week and len(v) == 2}

    if week_pairs is not None:
        # Playoff week: the raw matchup_id groups pair bye teams with
        # playing teams, so the week's games come from the bracket
        # pairings the caller derived from the matchup previews; points
        # still come from the finalized df rows.
        pts_by_rid = {
            str(row["roster_id"]): float(row["points"])
            for _, row in fin_df[fin_df["week"] == selected_week].iterrows()
        }
        this_week = {}
        for i, (rid_a, rid_b) in enumerate(week_pairs):
            if rid_a in pts_by_rid and rid_b in pts_by_rid:
                this_week[(selected_week, -1 - i)] = [
                    (rid_a, pts_by_rid[rid_a]), (rid_b, pts_by_rid[rid_b])]

    # Same-division annotation for the story payload (division games move
    # the division race directly). Only added when the league has divisions,
    # so division-less payloads stay byte-identical.
    div_by_team: dict[str, int] = {}
    div_names: dict[int, str] = {}
    if division_by_rid:
        for rid, div in division_by_rid.items():
            try:
                div_i = int(div or 0)
            except (TypeError, ValueError):
                continue
            name = team_by_rid.get(str(rid))
            if name and div_i:
                div_by_team[name] = div_i
        for div, name in (division_names or {}).items():
            try:
                if name:
                    div_names[int(div)] = str(name)
            except (TypeError, ValueError):
                continue

    result = []
    for (_w, _mid), sides in this_week.items():
        rid_a, pts_a = sides[0]
        rid_b, pts_b = sides[1]
        team_a = team_by_rid.get(rid_a, rid_a)
        team_b = team_by_rid.get(rid_b, rid_b)

        prior = []
        for (w, _m), s in pairs.items():
            if w >= selected_week or len(s) != 2:
                continue
            if {s[0][0], s[1][0]} == {rid_a, rid_b}:
                a_side = next(x for x in s if x[0] == rid_a)
                b_side = next(x for x in s if x[0] == rid_b)
                prior.append({
                    "week": w,
                    "a_pts": round(a_side[1], 1),
                    "b_pts": round(b_side[1], 1),
                    "winner": (team_a if a_side[1] > b_side[1] else team_b if b_side[1] > a_side[1] else None),
                })

        prior.sort(key=lambda x: x["week"])
        a_wins = sum(1 for p in prior if p["winner"] == team_a)
        b_wins = sum(1 for p in prior if p["winner"] == team_b)

        entry: dict = {
            "team_a": team_a,
            "team_b": team_b,
            "team_a_pts": round(pts_a, 1),
            "team_b_pts": round(pts_b, 1),
            "winner": (None if unsettled else
                       team_a if pts_a > pts_b else
                       team_b if pts_b > pts_a else None),
        }
        if div_by_team:
            div_a = div_by_team.get(team_a)
            if div_a and div_a == div_by_team.get(team_b):
                entry["division_game"] = True
                entry["division_name"] = div_names.get(div_a) or f"Division {div_a}"
        if prior:
            entry["h2h"] = {
                "team_a_wins": a_wins,
                "team_b_wins": b_wins,
                "prior_meetings": prior,
            }
        result.append(entry)

    return result


# Statuses that keep a starter out of a lineup. QUESTIONABLE is handled
# separately as a "will he play?" watch, not a hard miss.
_OUT_STATUSES = {"OUT", "IR", "DOUBTFUL", "PUP", "NFI", "SUSP"}
_MAYBE_STATUSES = {"QUESTIONABLE", "Q"}

# How the seven signals combine into the game-of-the-week score. Every signal
# is normalized to 0-1 first (below), so these weights -- not raw scales --
# decide what wins. Stakes and closeness lead: what's on the line and whether
# it'll be close is the heart of a great game.
_SIGNAL_WEIGHTS = {
    "stakes":    1.10,
    "closeness": 1.00,
    "strength":  0.90,
    "rivalry":   0.60,
    "drama":     0.60,
    "heat":      0.50,
    "division":  0.40,
}
# Projected points at risk (missing + half of questionable/bye) that saturate
# the drama / star-watch signal.
_DRAMA_FULL = 22.0
# Rough dynasty-value → weekly-points proxy, used only when neither a live
# weekly projection nor a typical-week average is available.
_VALUE_TO_PPG = 300.0


def _prior_series(
        df_weekly: pd.DataFrame,
        rid_a: str,
        rid_b: str,
        upto_week: int,
) -> tuple[int, int, int, float | None]:
    """Season head-to-head between two rosters through ``upto_week`` (inclusive):
    (meetings, rid_a wins, rid_b wins, margin of the most recent meeting)."""
    fin = df_weekly[(df_weekly["finalized"] == True) & (df_weekly["week"] <= upto_week)]
    meetings = a_wins = b_wins = 0
    last_margin: float | None = None
    for (_w, _mid), g in fin.groupby(["week", "matchup_id"]):
        if len(g) != 2:
            continue
        rids = [str(r) for r in g["roster_id"].tolist()]
        if str(rid_a) not in rids or str(rid_b) not in rids:
            continue
        ga = g[g["roster_id"].astype(str) == str(rid_a)].iloc[0]
        gb = g[g["roster_id"].astype(str) == str(rid_b)].iloc[0]
        meetings += 1
        last_margin = abs(float(ga["points"]) - float(gb["points"]))
        if float(ga["points"]) > float(gb["points"]):
            a_wins += 1
        elif float(gb["points"]) > float(ga["points"]):
            b_wins += 1
    return meetings, a_wins, b_wins, last_margin


def _all_play_strength(df_weekly: pd.DataFrame, upto_week: int) -> dict:
    """{rid: all-play win pct in [0,1]} through ``upto_week`` -- a
    schedule-independent strength rating, far steadier than a W-L seed early in
    the year. A team that would beat most of the league every week rates high
    even if its head-to-head luck has been bad."""
    fin = df_weekly[(df_weekly["finalized"] == True) & (df_weekly["week"] <= upto_week)]
    weekly_scores: dict = {}
    for _, r in fin.iterrows():
        weekly_scores.setdefault(int(r["week"]), {})[str(r["roster_id"])] = float(r.get("points") or 0.0)
    ap = all_play_analysis(weekly_scores, {})
    return {rid: v["all_play_pct"] for rid, v in ap.items()}


def _proj_win_prob(starters_a: list, starters_b: list, proj_by_pid: dict) -> float:
    """Team A's win probability from projections alone.

    Delegates to the matchup page's ``compute_win_prob``
    (``dashboard_services/matchups.py``) — the per-position sigma model fit
    2026-09-29 plus the team CV floor. This used to be a private copy with
    a flat ``sigma = max(0.4 * proj, 4.0)`` and no floor, which read the
    same 120 vs 110 game at ~67% where the matchup page says ~62%, so the
    recap's GOTW closeness signal disagreed with the page by ~5 points.

    A faithful call is possible with what the recap already has: starters
    carry ``pid``/``pos``, ``proj_by_pid`` is exactly the projection map,
    and for an upcoming week every starter is not-yet-started — which is
    ``compute_win_prob``'s default for pids missing from the status map,
    so an empty status map invents nothing.
    """
    from dashboard_services.matchups import compute_win_prob

    prob = compute_win_prob(
        {"starters": starters_a or []},
        {"starters": starters_b or []},
        {},
        proj_by_pid or {},
    )
    return 0.5 if prob is None else float(prob)


def _team_proj_total(starters: list, proj_by_pid: dict) -> float:
    # Empty lineup slots are None placeholders; they carry no projection.
    return sum(float(proj_by_pid.get(str(p.get("pid") or ""), 0.0) or 0.0) for p in (starters or []) if p)


def _full_roster_pool(team_block: dict) -> list:
    """The whole roster (starters + bench), deduped by player id.

    Next week's lineups are not final mid-week and managers already bench
    their bye-week players, so scanning only the slotted starters makes the
    notable-outs section (and the drama signal) blind to exactly the players
    a fan would ask about.
    """
    pool: list[dict] = []
    seen: set[str] = set()
    for p in (team_block.get("starters") or []) + (team_block.get("bench") or []):
        if not p:
            continue  # empty slot placeholder
        pid = str(p.get("pid") or "")
        if not pid or pid in seen:
            continue
        seen.add(pid)
        pool.append(p)
    return pool


def _starter_flags(
        players: list,
        player_index: dict,
        proj_by_pid: dict,
        value_by_pid: dict,
        playing_teams: set,
        avg_proj_by_pid: dict | None = None,
) -> tuple[list, list, list, float]:
    """Categorize a team's key players into out / questionable / on-bye,
    each carrying its projected impact (the real 'how much does losing them
    hurt' measure): the live weekly projection, else the player's typical
    weekly projection this season (bye-week and ruled-out players carry no
    live line), else dynasty value as a last resort. Returns
    (out, questionable, bye, points_at_risk). The risk total weights
    QUESTIONABLE players fully -- a star who might miss the game is the
    suspense -- while confirmed outs and byes count half: the player is
    simply gone, which removes intrigue instead of adding it."""
    out: list[dict] = []
    maybe: list[dict] = []
    byes: list[dict] = []
    risk = 0.0
    for p in (players or []):
        if not p:
            continue  # empty slot placeholder
        pid = str(p.get("pid") or "")
        info = player_index.get(pid) or {}
        raw = str(info.get("injury_status") or info.get("status") or "").strip().upper()
        proj = float(proj_by_pid.get(pid, 0.0) or 0.0)
        avg = float((avg_proj_by_pid or {}).get(pid, 0.0) or 0.0)
        if proj > 0:
            impact = proj
        elif avg > 0:
            impact = avg
        else:
            impact = (value_by_pid.get(pid, 0.0) or 0.0) / _VALUE_TO_PPG
        nfl = str(p.get("nfl") or "").upper()
        entry = {
            "pid": pid,
            "name": p.get("name"), "pos": p.get("pos"),
            "proj": round(proj, 1), "value": value_by_pid.get(pid, 0.0),
            "impact": round(impact, 1),
            # Typical-week average = the player's PPG; used for the outs
            # section. None when only the dynasty-value fallback exists.
            "ppg": round(avg, 1) if avg > 0 else None,
        }
        if raw in _OUT_STATUSES:
            out.append({**entry, "status": raw})
            risk += impact * 0.5
        elif raw in _MAYBE_STATUSES:
            maybe.append({**entry, "status": "QUESTIONABLE"})
            risk += impact
        elif playing_teams and nfl and nfl not in playing_teams:
            byes.append({**entry, "status": "BYE"})
            risk += impact * 0.5

    out.sort(key=lambda x: (x["proj"], x["value"] or 0.0), reverse=True)
    maybe.sort(key=lambda x: (x["proj"], x["value"] or 0.0), reverse=True)
    byes.sort(key=lambda x: (x["proj"], x["value"] or 0.0), reverse=True)
    return out, maybe, byes, risk


def _regular_stakes(
        rank_a: int,
        rank_b: int,
        playoff_teams: int,
        weeks_left_after: int,
        has_bye_seed: bool,
) -> tuple[float, str | None]:
    """Normalized [0,1] playoff stakes for a regular-season game, plus a label
    for why it matters. Stakes ramp up as the field tightens near the cutline."""
    if not playoff_teams:
        return 0.0, None
    # Playoff stakes only ramp up over the last ~6 weeks; earlier than that the
    # standings are too fluid for a single game to be a "decider".
    urgency = max(0.0, min(1.0, 1.0 - weeks_left_after / 6.0))
    if urgency <= 0.0:
        return 0.0, None
    cut = playoff_teams
    prox_a = max(0.0, 1.0 - abs(rank_a - cut) / 3.0)
    prox_b = max(0.0, 1.0 - abs(rank_b - cut) / 3.0)
    value = urgency * (prox_a + prox_b) / 2.0
    label: str | None = None

    # Both teams straddling the cutline -- a direct bubble game (weight by urgency).
    if abs(rank_a - cut) <= 1 and abs(rank_b - cut) <= 1:
        value = max(value, urgency * (1.0 if weeks_left_after == 0 else 0.75))
        label = "Win-and-in" if weeks_left_after == 0 else "Playoff bubble decider"

    # #1 seed / first-round bye on the line between two of the best.
    if has_bye_seed and rank_a <= 2 and rank_b <= 2:
        seed_val = urgency * 0.9
        if seed_val >= value:
            value, label = seed_val, "Top seed & first-round bye on the line"

    return min(1.0, value), label


def _league_is_dynasty(league: dict | None, platform: str | None = None) -> bool:
    """True when the league's draft order next season is a real prize.

    Mirrors app._league_is_redraft's classification, inverted: ESPN and
    Yahoo are redraft products, Sleeper/Fleaflicker type 2 (or a 'dynasty'
    league_type) is dynasty, type 0/1 and keeper/redraft strings are not.
    A missing type on a non-ESPN/Yahoo league defaults to dynasty, the
    same default the rest of the site uses."""
    league = league or {}
    platform = str(platform or league.get("platform") or "").strip().lower()
    if platform in ("espn", "yahoo"):
        return False
    settings = league.get("settings") or {}
    try:
        t = settings.get("type")
        if t is not None and int(t) in (0, 1):
            return False
        if t is not None and int(t) == 2:
            return True
    except (TypeError, ValueError, AttributeError):
        pass
    lt = str(settings.get("league_type") or "").strip().lower()
    if lt in ("redraft", "keeper", "re-draft", "redraft_keeper"):
        return False
    if "dynasty" in lt:
        return True
    return True


def _last_place_stakes(
        rank_a: int,
        rank_b: int,
        wins_a: int | None,
        wins_b: int | None,
        num_teams: int,
        weeks_left_after: int,
        is_dynasty: bool,
) -> tuple[float, str | None]:
    """Normalized [0,1] stakes at the BOTTOM of the table, plus a label.

    The mirror of _regular_stakes: late in the season a game between the
    last teams decides who finishes last, and in a dynasty/keeper league
    who gets the 1.01. Only fires in the last three regular-season weeks,
    only when both teams sit in the bottom three, and only while last
    place is still mathematically live between them: the win gap must be
    closable in the games that remain (this head-to-head included). A
    team already locked into last by two games in the finale scores 0,
    because that game decides nothing."""
    if not num_teams or num_teams < 4:
        return 0.0, None
    if weeks_left_after > 2:
        return 0.0, None
    worst = num_teams
    if rank_a < worst - 2 or rank_b < worst - 2:
        return 0.0, None
    if wins_a is not None and wins_b is not None:
        if abs(wins_a - wins_b) > weeks_left_after + 1:
            return 0.0, None
    # Bottom races only crystallize late: 2 left -> 1/3, 1 left -> 2/3,
    # finale -> full urgency.
    urgency = 1.0 - weeks_left_after / 3.0
    prox_a = max(0.0, 1.0 - (worst - rank_a) / 2.0)
    prox_b = max(0.0, 1.0 - (worst - rank_b) / 2.0)
    value = urgency * (prox_a + prox_b) / 2.0
    label: str | None = None

    # The exact decider: last vs second-last in the final week.
    if {rank_a, rank_b} == {worst, worst - 1} and weeks_left_after == 0:
        value = 1.0
        label = "Loser locks up the 1.01" if is_dynasty else "Loser finishes last"
    elif rank_a == worst or rank_b == worst:
        value = max(value, urgency * 0.8)
        label = ("Last place and the 1.01 on the line" if is_dynasty
                 else "Last place on the line")
    elif value > 0.0:
        label = "Last-place race" if not is_dynasty else "The race for the 1.01"

    return min(1.0, value), label


def _reason_bits(
        top_factor: str | None,
        *,
        sa: dict, sb: dict, rank_a: int, rank_b: int, num_teams: int,
        win_prob: float, meetings: int, stakes_label: str | None,
        is_playoff: bool, round_label: str, top_star: dict | None,
        division_top: bool = False,
) -> str:
    """A short, specific headline explaining why THIS is the game of the week,
    drawn from the dominant scoring factor."""
    top_third = max(2, round(num_teams / 3))

    if top_factor == "stakes":
        return round_label if is_playoff else (stakes_label or "Playoff seeding on the line")
    if top_factor == "closeness":
        pct_a = round(win_prob * 100)
        if _CLOSE_PROBABILITY_MIN <= pct_a <= _CLOSE_PROBABILITY_MAX:
            return "Dead heat on paper"
        return "Projections add an interesting angle"
    if top_factor == "strength":
        if rank_a <= 2 and rank_b <= 2:
            return "Two of the top teams, head to head"
        if rank_a <= top_third and rank_b <= top_third:
            return "Two of the league's best"
        return "Heavyweight matchup"
    if top_factor == "rivalry":
        return "The rubber match" if meetings >= 2 else "A rematch with a score to settle"
    if top_factor == "division":
        return "Division rivals at the top" if division_top else "A division battle"
    if top_factor == "heat":
        hot = [s for s in (sa, sb) if str(s.get("streak") or "").startswith("W")
               and int(str(s.get("streak"))[1:] or 0) >= 2]
        if len(hot) == 2:
            return "Two red-hot teams collide"
        if hot:
            return f"{hot[0]['team']} is rolling ({_streak_phrase(hot[0]['streak'])})"
        cold = [s for s in (sa, sb) if str(s.get("streak") or "").startswith("L")
                and int(str(s.get("streak"))[1:] or 0) >= 2]
        if len(cold) == 2:
            return "Two teams desperate to stop the slide"
        if cold:
            return f"{cold[0]['team']} is desperate to stop the slide"
        return "A momentum swing game"
    if top_factor == "drama" and top_star:
        return f"Star on the shelf: {top_star['name']} ({top_star['status']})"
    return "The week's headline matchup"


def _build_next_week_preview(
        df_weekly: pd.DataFrame,
        storyline_by_rid: dict,
        selected_week: int,
        playoff_start: int,
        playoff_teams: int,
        num_teams: int,
        nctx: dict,
        pin_pair: tuple | None = None,
        is_dynasty: bool = False,
) -> dict | None:
    """Score each of next week's matchups on seven normalized signals --
    playoff stakes, projected closeness, team strength (all-play), a rivalry
    angle, star-availability drama, momentum, and division stakes -- combine
    them with intentional weights, and pick the game of the week. Records
    which signal drove the pick so the card and the AI can say *why*.
    Deterministic and data-grounded; the AI only narrates the choice.

    ``pin_pair`` (a roster-id pair with an already-saved selection) forces
    that matchup to the top regardless of score: a GOTW pick, once made and
    saved, never changes just because projections moved mid-week."""
    matchups = (nctx or {}).get("matchups") or []
    if not matchups:
        return None

    next_week = selected_week + 1
    is_playoff = bool((nctx or {}).get("is_playoff"))
    weeks_left_after = max(0, playoff_start - 1 - next_week)
    proj_by_pid = (nctx or {}).get("proj_by_pid") or {}
    avg_proj_by_pid = (nctx or {}).get("avg_proj_by_pid") or {}
    player_index = (nctx or {}).get("player_index") or {}
    value_by_pid = (nctx or {}).get("value_by_pid") or {}
    playing_teams = (nctx or {}).get("playing_teams") or set()
    round_label = (nctx or {}).get("playoff_round_label") or "Playoff game"
    strength = _all_play_strength(df_weekly, selected_week)
    has_bye_seed = bool(playoff_teams) and playoff_teams not in (2, 4, 8, 16)

    games: list[dict] = []
    for m in matchups:
        left = m.get("left") or {}
        right = m.get("right") or {}
        rid_a = str(left.get("roster_id") or "")
        rid_b = str(right.get("roster_id") or "")
        sa = storyline_by_rid.get(rid_a)
        sb = storyline_by_rid.get(rid_b)
        if not sa or not sb:
            continue

        rank_a = sa["rank_after"] or num_teams
        rank_b = sb["rank_after"] or num_teams
        # Stakes, computed before the signals: the bottom-stakes result
        # also feeds desperation heat below, and the stakes signal itself
        # is the max of the playoff race and the last-place race.
        wins_a, _la, _ta = _parse_record(sa.get("record_after"))
        wins_b, _lb, _tb = _parse_record(sb.get("record_after"))
        if is_playoff:
            stakes_val, stakes_label = 1.0, round_label
            bottom_val = 0.0
        else:
            stakes_val, stakes_label = _regular_stakes(
                rank_a, rank_b, playoff_teams, weeks_left_after, has_bye_seed)
            bottom_val, bottom_label = _last_place_stakes(
                rank_a, rank_b, wins_a, wins_b, num_teams,
                weeks_left_after, is_dynasty)
            if bottom_val > stakes_val:
                stakes_val, stakes_label = bottom_val, bottom_label
        meetings, a_wins, b_wins, last_margin = _prior_series(df_weekly, rid_a, rid_b, selected_week)
        out_a, maybe_a, bye_a, risk_a = _starter_flags(
            _full_roster_pool(left), player_index, proj_by_pid, value_by_pid,
            playing_teams, avg_proj_by_pid)
        out_b, maybe_b, bye_b, risk_b = _starter_flags(
            _full_roster_pool(right), player_index, proj_by_pid, value_by_pid,
            playing_teams, avg_proj_by_pid)

        # ── Seven signals, each normalized to [0, 1] ───────────────────────────
        signals: dict[str, float] = {}

        # Team strength: geometric mean of the two all-play win pcts. Unlike
        # the arithmetic mean, one elite team cannot carry a weak opponent:
        # 0.95 vs 0.30 scores ~0.53 while two 0.62 teams score 0.62, so the
        # signal prefers games where BOTH teams are strong.
        signals["strength"] = sqrt(max(0.0, strength.get(rid_a, 0.5))
                                   * max(0.0, strength.get(rid_b, 0.5)))

        # Closeness: projected win prob near 50/50. Only trust it when both teams
        # actually have projections, else an empty slate reads as a false 50/50.
        have_proj = _team_proj_total(left.get("starters"), proj_by_pid) > 0 and \
            _team_proj_total(right.get("starters"), proj_by_pid) > 0
        win_prob = _proj_win_prob(left.get("starters"), right.get("starters"), proj_by_pid) if have_proj else 0.5
        signals["closeness"] = max(0.0, 1.0 - 2.0 * abs(win_prob - 0.5)) if have_proj else 0.0

        # Momentum: combined win-streak heat. When the last-place race is
        # live in this game, long losing streaks count as desperation heat
        # instead: two teams on skids colliding with last place on the
        # line is a storyline, not a cold game.
        def _hot(s):
            st = str(s.get("streak") or "")
            n = int(st[1:] or 0) if st.startswith("W") else 0
            return n if n >= 2 else 0

        def _cold(s):
            st = str(s.get("streak") or "")
            n = int(st[1:] or 0) if st.startswith("L") else 0
            return n if n >= 2 else 0
        signals["heat"] = min(1.0, (_hot(sa) + _hot(sb)) / 8.0)
        if bottom_val > 0.0:
            signals["heat"] = max(
                signals["heat"], min(1.0, (_cold(sa) + _cold(sb)) / 8.0))

        # Rivalry: a season series already underway, sharpened by how the
        # last meeting went -- a one-score rematch is a grudge game, a
        # blowout rematch is a formality.
        rivalry = 0.0 if meetings == 0 else (0.6 if meetings == 1 else 1.0)
        if last_margin is not None:
            if last_margin <= 5.0:
                rivalry += 0.25
            elif last_margin >= 28.0:
                rivalry -= 0.2
        signals["rivalry"] = max(0.0, min(1.0, rivalry))

        # Division: same-division games swing the tiebreaker and the
        # division race directly; two division leaders meeting is the
        # strongest version. Zero in leagues without divisions.
        div_a = str(sa.get("division_name") or "")
        div_b = str(sb.get("division_name") or "")
        if div_a and div_a == div_b:
            dr_a = int(sa.get("division_rank") or 99)
            dr_b = int(sb.get("division_rank") or 99)
            signals["division"] = (1.0 if (dr_a <= 2 and dr_b <= 2)
                                   else 0.75 if (dr_a <= 3 and dr_b <= 3) else 0.55)
        else:
            signals["division"] = 0.0

        # Drama: projected points at risk from missing / questionable / bye stars.
        signals["drama"] = min(1.0, (risk_a + risk_b) / _DRAMA_FULL)

        # Stakes: playoff picture, the bubble race, or the last-place
        # race, whichever is biggest (computed above the signals).
        signals["stakes"] = stakes_val

        # ── Weighted score + which factor drove it ─────────────────────────────
        contrib = {k: _SIGNAL_WEIGHTS[k] * v for k, v in signals.items()}
        score = sum(contrib.values())
        top_factor = max(contrib, key=lambda k: contrib[k]) if score > 1e-9 else None

        all_stars = out_a + out_b + maybe_a + maybe_b
        top_star = max(all_stars, key=lambda x: (x.get("impact") or 0.0, x["proj"],
                                                x["value"] or 0.0)) if all_stars else None
        headline = _reason_bits(
            top_factor, sa=sa, sb=sb, rank_a=rank_a, rank_b=rank_b, num_teams=num_teams,
            win_prob=win_prob, meetings=meetings, stakes_label=stakes_label,
            is_playoff=is_playoff, round_label=round_label, top_star=top_star,
            division_top=signals["division"] >= 1.0,
        )

        # Ordered supporting reasons (every meaningfully-firing factor, best first).
        phrase = {
            "stakes": stakes_label or ("elimination game" if is_playoff else None),
            "closeness": "projects as a coin flip" if have_proj and
                         _CLOSE_PROBABILITY_MIN <= round(win_prob * 100) <= _CLOSE_PROBABILITY_MAX else None,
            "strength": "two of the league's best" if signals["strength"] >= 0.55 else None,
            "rivalry": ("rubber match" if meetings >= 2 else "a rematch") if meetings else None,
            "division": ("division lead on the line" if signals["division"] >= 1.0
                         else "a division game") if signals["division"] else None,
            "drama": f"{top_star['name']} ({top_star['status']}) in doubt" if top_star else None,
            "heat": (f"{sa['team']} on a {_streak_phrase(sa['streak'])}" if _hot(sa) >= _hot(sb) and _hot(sa)
                     else (f"{sb['team']} on a {_streak_phrase(sb['streak'])}" if _hot(sb) else
                           (f"{sa['team']} on a {_streak_phrase(sa['streak'])}" if bottom_val > 0.0 and _cold(sa) >= _cold(sb) and _cold(sa)
                            else (f"{sb['team']} on a {_streak_phrase(sb['streak'])}" if bottom_val > 0.0 and _cold(sb) else None)))),
        }
        reasons = [phrase[k] for k in sorted(contrib, key=lambda k: -contrib[k])
                   if phrase.get(k) and contrib[k] > 0.05]

        games.append({
            "matchup_id": m.get("matchup_id"),
            "roster_id_a": rid_a, "roster_id_b": rid_b,
            "team_a": sa["team"], "team_b": sb["team"],
            "avatar_a": sa.get("avatar", ""), "avatar_b": sb.get("avatar", ""),
            "record_a": sa["record_after"], "record_b": sb["record_after"],
            "rank_a": rank_a, "rank_b": rank_b,
            "power_rank_a": sa.get("power_rank"), "power_rank_b": sb.get("power_rank"),
            "power_score_a": sa.get("power_score"), "power_score_b": sb.get("power_score"),
            "division_rank_a": sa.get("division_rank"), "division_rank_b": sb.get("division_rank"),
            "division_name_a": sa.get("division_name"), "division_name_b": sb.get("division_name"),
            "streak_a": sa.get("streak"), "streak_b": sb.get("streak"),
            "streak_label_a": _streak_phrase(sa.get("streak")) or None,
            "streak_label_b": _streak_phrase(sb.get("streak")) or None,
            "win_prob_a": round(win_prob * 100) if have_proj else None,
            "proj_a": round(_team_proj_total(left.get("starters"), proj_by_pid), 1) if have_proj else None,
            "proj_b": round(_team_proj_total(right.get("starters"), proj_by_pid), 1) if have_proj else None,
            "h2h": {"meetings": meetings, "a_wins": a_wins, "b_wins": b_wins,
                    "last_margin": last_margin} if meetings else None,
            "out_a": out_a, "maybe_a": maybe_a, "bye_a": bye_a,
            "out_b": out_b, "maybe_b": maybe_b, "bye_b": bye_b,
            "why": headline, "top_factor": top_factor,
            "reasons": reasons,
            "score": round(score, 3),
        })

    if not games:
        return None

    games.sort(key=lambda g: -g["score"])
    if pin_pair:
        # A saved selection outranks a fresh score: the pick was already
        # shown to the league, so the card must keep showing that game.
        want = {str(pin_pair[0]), str(pin_pair[1])}
        for i, g in enumerate(games):
            if {g["roster_id_a"], g["roster_id_b"]} == want:
                if i:
                    games.insert(0, games.pop(i))
                break
    top = games[0]
    # A quiet slate (nothing scored high) is framed honestly rather than hyped.
    quiet_week = top["score"] < 0.9
    # A near-tied runner-up is surfaced as a co-headliner.
    close_second = len(games) > 1 and games[1]["score"] >= top["score"] * 0.9

    return {
        "next_week": next_week,
        "is_playoff": is_playoff,
        "round_label": round_label if is_playoff else None,
        "weeks_left_after": weeks_left_after,
        "quiet_week": quiet_week,
        "close_second": close_second,
        "as_of": (nctx or {}).get("as_of"),
        "game_of_the_week": top,
        "also_watch": [
            {"team_a": g["team_a"], "team_b": g["team_b"], "why": g["why"],
             "roster_id_a": g.get("roster_id_a"), "roster_id_b": g.get("roster_id_b")}
            for g in games[1:3]
        ],
    }


def build_weekly_recap_payload(
    df_weekly: pd.DataFrame,
    matchups_by_week: dict,
    selected_week: int,
    team_by_rid: dict,
    league: dict,
    next_week_ctx: dict | None = None,
    team_context: dict | None = None,
    gotw_pin_pair: tuple | None = None,
    division_by_rid: dict | None = None,
    division_names: dict | None = None,
    platform: str | None = None,
) -> dict:
    settings = (league or {}).get("settings") or {}
    # Mid-round leg gate (#3982 PR2): a non-final leg of a multi-week
    # playoff round is only a cumulative lead, never a result. Resolved
    # through the shared span resolver; the round count follows the
    # derivation app.py uses for its playoff framing (ceil(log2 of the
    # playoff field)). Fail-closed: settings establishing no round
    # length yield one-week spans, so the week always settles and
    # one-week leagues build exactly the payload they built before.
    _mid_round_leg = False
    if selected_week >= int(settings.get("playoff_week_start") or 14):
        try:
            import math as _math
            from dashboard_services.service import playoff_round_for_week
            _po_teams_pre = int(settings.get("playoff_teams") or 6)
            _rounds_n = (max(1, _math.ceil(_math.log2(_po_teams_pre)))
                         if _po_teams_pre > 1 else 1)
            _ri = playoff_round_for_week(
                int(settings.get("playoff_week_start") or 14),
                list(range(1, _rounds_n + 1)), settings, selected_week)
            _mid_round_leg = bool(_ri and not _ri["round_complete"])
        except Exception:
            _mid_round_leg = False
    storylines = _build_team_storylines(
        df_weekly, selected_week, team_by_rid,
        unsettled_weeks={selected_week} if _mid_round_leg else None)
    for storyline in storylines:
        storyline.update((team_context or {}).get(str(storyline["rid"]), {}))
    # Division races for the story, present only in leagues with divisions.
    # Empty list (and no payload keys anywhere) for division-less leagues;
    # the matchup annotation below keys off the same activeness test, so a
    # map without 2+ real divisions changes nothing at all.
    division_races = _build_division_races(
        df_weekly, storylines, selected_week, division_by_rid, division_names)

    settings = (league or {}).get("settings") or {}
    playoff_start = int(settings.get("playoff_week_start") or 14)
    playoff_teams = int(settings.get("playoff_teams") or 6)
    league_name = (league or {}).get("name") or "the league"

    weeks_until_playoffs = max(0, playoff_start - 1 - selected_week)

    week_matchups_raw = matchups_by_week.get(selected_week) or matchups_by_week.get(str(selected_week)) or []
    # Playoff weeks: the matchup context pairs from the bracket previews,
    # not the df's raw matchup_id groups (which pair bye teams with
    # playing teams). Regular weeks keep the raw groups.
    _ctx_week_pairs = None
    if selected_week >= playoff_start:
        from dashboard_services.matchups import preview_roster_pairs
        _ctx_week_pairs = preview_roster_pairs(week_matchups_raw) or None
    matchup_context = _build_matchup_context(
        df_weekly, selected_week, team_by_rid,
        division_by_rid=division_by_rid if division_races else None,
        division_names=division_names,
        week_pairs=_ctx_week_pairs,
        unsettled=_mid_round_leg)
    div_rec_by_team = {row["team"]: row["division_record"]
                       for race in division_races for row in race["teams"]}

    # Identify upsets (lower-ranked-before beats higher-ranked-before).
    # Mid-round leg: no game this week is decided, so there is no upset
    # and no blowout winner to name -- the loop is skipped entirely and
    # both stay empty, like a week with no games.
    upsets = []
    biggest_blowout = None
    for m in (week_matchups_raw if not _mid_round_leg else []):
        l = m.get("left") or {}
        r = m.get("right") or {}
        l_rid = str(l.get("roster_id") or "")
        r_rid = str(r.get("roster_id") or "")
        l_pts = float(l.get("pts_total") or 0)
        r_pts = float(r.get("pts_total") or 0)
        if l_pts == r_pts:
            continue
        winner_rid, loser_rid = (l_rid, r_rid) if l_pts > r_pts else (r_rid, l_rid)
        winner_pts, loser_pts = (l_pts, r_pts) if l_pts > r_pts else (r_pts, l_pts)
        winner = next((s for s in storylines if s["team"] == team_by_rid.get(winner_rid)
                       or s["owner"] == (l.get("username") if winner_rid == l_rid else r.get("username"))), None)
        loser = next((s for s in storylines if s["team"] == team_by_rid.get(loser_rid)
                      or s["owner"] == (l.get("username") if loser_rid == l_rid else r.get("username"))), None)
        margin = winner_pts - loser_pts
        if winner and loser and winner["rank_before"] and loser["rank_before"]:
            if winner["rank_before"] > loser["rank_before"] + 2:
                upsets.append({
                    "winner": winner["team"], "loser": loser["team"],
                    "winner_rank_before": winner["rank_before"],
                    "loser_rank_before": loser["rank_before"],
                    "margin": round(margin, 1),
                })
        if biggest_blowout is None or margin > biggest_blowout["margin"]:
            biggest_blowout = {
                "winner": team_by_rid.get(winner_rid, "Unknown"),
                "loser": team_by_rid.get(loser_rid, "Unknown"),
                "winner_pts": round(winner_pts, 1),
                "loser_pts": round(loser_pts, 1),
                "margin": round(margin, 1),
            }

    # Playoff race tightness: gap between cutline team and just-outside team
    playoff_race = None
    if storylines and playoff_teams and len(storylines) > playoff_teams:
        cutline = storylines[playoff_teams - 1]
        bubble = storylines[playoff_teams]
        wins_gap = (cutline["record_after"].split("-")[0] != bubble["record_after"].split("-")[0])
        playoff_race = {
            "cutline_team": cutline["team"],
            "cutline_record": cutline["record_after"],
            "bubble_team": bubble["team"],
            "bubble_record": bubble["record_after"],
            "tight": not wins_gap,
        }

    # Bracket-set week (the final regular-season week): the race above is
    # over, so it leaves the payload and the final picture replaces it --
    # the seeds in final standings order, the bye teams, the first-round
    # pairings (non-bye seeds paired high vs low, how the bracket is
    # built), and the first two teams out. Everything is read off the
    # storylines this builder already computed; nothing is authored.
    bracket_set = None
    if selected_week == playoff_start - 1 and playoff_teams \
            and len(storylines) > playoff_teams:
        from utils.standings import bye_count
        n_byes = bye_count(playoff_teams)
        seeds = [{"seed": i + 1, "team": s["team"],
                  "record": s["record_after"]}
                 for i, s in enumerate(storylines[:playoff_teams])]
        _non_bye = seeds[n_byes:]
        first_round = [
            {"seed_a": _non_bye[i]["seed"], "team_a": _non_bye[i]["team"],
             "seed_b": _non_bye[-1 - i]["seed"], "team_b": _non_bye[-1 - i]["team"]}
            for i in range(len(_non_bye) // 2)
        ]
        bracket_set = {
            "seeds": seeds,
            "byes": [s["team"] for s in seeds[:n_byes]],
            "first_round": first_round,
            "first_two_out": [
                {"team": s["team"], "record": s["record_after"]}
                for s in storylines[playoff_teams:playoff_teams + 2]
            ],
        }
        playoff_race = None

    # Notable highlights
    high_scorer = max(storylines, key=lambda x: x["this_week_pts"] or 0) if storylines else None
    low_scorer = min(storylines, key=lambda x: x["this_week_pts"] if x["this_week_pts"] is not None else 1e9) if storylines else None
    hot_streaks = [s for s in storylines if s["streak"].startswith("W") and int(s["streak"][1:] or 0) >= 3]
    cold_streaks = [s for s in storylines if s["streak"].startswith("L") and int(s["streak"][1:] or 0) >= 2]
    big_movers = sorted([s for s in storylines if abs(s["rank_change"]) >= 2],
                        key=lambda x: -abs(x["rank_change"]))[:3]

    num_teams = len(storylines)
    storyline_by_rid = {str(s["rid"]): s for s in storylines}
    next_week_preview = _build_next_week_preview(
        df_weekly,
        storyline_by_rid,
        selected_week,
        playoff_start,
        playoff_teams,
        num_teams,
        next_week_ctx or {},
        pin_pair=gotw_pin_pair,
        is_dynasty=_league_is_dynasty(league, platform),
    )

    return {
        "league_name": league_name,
        "week": selected_week,
        "weeks_until_playoffs": weeks_until_playoffs,
        "playoff_teams": playoff_teams,
        "teams": [
            {
                "team": s["team"],
                "rank_before": s["rank_before"],
                "rank_after": s["rank_after"],
                "record_after": s["record_after"],
                "streak": s["streak"],
                "streak_label": _streak_phrase(s["streak"]) or None,
                "won": s["won_this_week"],
                "pts": round(s["this_week_pts"], 1) if s["this_week_pts"] is not None else None,
                "opp_pts": round(s["opp_pts"], 1) if s["opp_pts"] is not None else None,
                "rank_change": s["rank_change"],
                "season_weeks": s["season_weeks"],
                **(team_context or {}).get(str(s["rid"]), {}),
                **({"rank_gap": s["rank_after"] - (team_context or {}).get(str(s["rid"]), {}).get("power_rank")}
                   if (team_context or {}).get(str(s["rid"]), {}).get("power_rank") is not None else {}),
                **({"division_record": div_rec_by_team[s["team"]]}
                   if s["team"] in div_rec_by_team else {}),
            } for s in storylines
        ],
        **({"divisions": division_races} if division_races else {}),
        "high_scorer": {"team": high_scorer["team"], "pts": round(high_scorer["this_week_pts"], 1)} if high_scorer and high_scorer["this_week_pts"] else None,
        "low_scorer":  {"team": low_scorer["team"],  "pts": round(low_scorer["this_week_pts"], 1)} if low_scorer and low_scorer["this_week_pts"] else None,
        "biggest_blowout": biggest_blowout,
        "upsets": upsets,
        "hot_streaks": [{"team": s["team"], "streak": s["streak"],
                         "streak_label": _streak_phrase(s["streak"]) or None} for s in hot_streaks],
        "cold_streaks": [{"team": s["team"], "streak": s["streak"],
                          "streak_label": _streak_phrase(s["streak"]) or None} for s in cold_streaks],
        "big_movers": [
            {"team": s["team"], "from": s["rank_before"], "to": s["rank_after"]}
            for s in big_movers
        ],
        "playoff_race": playoff_race,
        **({"mid_round_leg": True} if _mid_round_leg else {}),
        **({"bracket_set": bracket_set} if bracket_set else {}),
        "matchups": matchup_context,
        "next_week_preview": next_week_preview,
    }


def _generate_ai_storyline(payload: dict) -> dict:
    """Call OpenAI to generate the weekly recap column."""
    client = get_ai_client()

    schema = {
        "type": "object",
        "properties": {
            "headline": {"type": "string", "description": "Punchy headline (max 80 chars) for the week."},
            "paragraphs": {
                "type": "array",
                "items": {"type": "string"},
                "description": "2-4 paragraphs of league-wide storytelling. Each paragraph should be 2-4 sentences.",
            },
            "looking_ahead": {
                "type": "string",
                "description": "One coherent 3-4 sentence spoken-style preview of the selected game. Empty if no preview data is given.",
            },
        },
        "required": ["headline", "paragraphs", "looking_ahead"],
        "additionalProperties": False,
    }

    system_prompt = """
You are someone in a long-running fantasy football group chat writing a quick Tuesday recap. Casual, low-key, matter-of-fact. Like a friend who watched the games and has a few things to say - not performing, just talking.

Voice:
- Plain and direct. Say what happened, add a short take if it's worth it.
- Occasional slang is fine if it comes naturally - "ngl", "lowkey", "#noticing" - but use it once or twice at most. Don't chase it.
- No punchlines, no bits. Just observations.
- Contractions and fragments are fine. Short sentences are fine.
- Use team names and specific numbers - scores, records, streaks. That's the substance.

Hard rules:
- 2-4 paragraphs, 2-4 sentences each.
- DO NOT invent facts, scores, or players not in the data.
- Do not use the em dash character "—". Use a comma, period, colon, semicolon, or rewrite it. This does NOT apply to regular hyphens in compound words (follow-up, all-play, top-tier) or in records (2-0); keep those hyphenated as normal.
- No markdown, bullets, or headers.
- Don't open with filler ("What a week", "Here's your recap"). Start with the actual news.
- Grounded tone - not mean, not hype, just real.
- Format records naturally as 2-0, never as tuples or "2, 0". Use a normal hyphen (-) for records.
- Streak values like "W3" or "L2" are data codes, never prose. Never write them, and never write things like "the W3 run". Translate them, or use the supplied streak_label wording: W3 is "3-game win streak", L2 is "2-game losing streak", so write "and the 3-game win streak has them looking steady".
""".strip()

    # Division framing block: present only when the payload carries division
    # races (leagues with divisions). Empty for division-less leagues, which
    # keeps their prompt byte-identical to before.
    divisions = payload.get("divisions") or []
    divisions_block = ""
    if divisions:
        divisions_block = f"""

Division races (this league has divisions; where a division race and the overall table tell different stories, the division race is the standings story):
{json.dumps(divisions, indent=2)}

Division framing rules for this league:
- Name division leaders as division leaders ("leads the West"), with their division record where it matters. Never call a team the league leader, the top team, or first place overall unless leader_leads_league is true for that team in the division data above.
- A team that leads its division without leading the league is a division leader: frame its race inside its division (the team behind it and the games_back), not as chasing the overall leader.
- When a division entry says tight, call it a close division race.
- Matchups flagged division_game in this week's matchups are division games. When one involves a division leader or the team right behind them, frame it as a division game that moved that division race.
- Division records count division games only. Never present a division record as an overall record, or an overall record as a division record."""

    # Bracket-set block: present only in the final regular-season week,
    # when the payload carries the set bracket. Empty every other week,
    # which keeps those prompts byte-identical to before.
    bracket_set = payload.get("bracket_set") or {}
    bracket_block = ""
    if bracket_set:
        bracket_block = f"""

The regular season is OVER and the playoff bracket is set. Final seeds, byes, first-round pairings, and the first teams out:
{json.dumps(bracket_set, indent=2)}

Bracket framing rules for this week:
- Write the story as the bracket being set: who earned which seed and the byes, and what this week's results did to lock that in.
- The seeds above are FINAL. Never describe any team as on the bubble, chasing a spot, in playoff position, or still alive for a spot. The first_two_out teams are out.
- The first round is win-or-go-home. Frame the pairings that way, including in looking_ahead."""

    # Mid-round block: present only when the payload marks this week a
    # non-final leg of a multi-week playoff round. Empty every other
    # week, which keeps those prompts byte-identical to before.
    mid_round_block = ""
    if payload.get("mid_round_leg"):
        mid_round_block = """

This week is a non-final leg of a two-week playoff round. The scores in this week's matchups are only a cumulative lead: no team has won, lost, advanced, or been eliminated, and this playoff round continues next week.

Mid-round framing rules for this week:
- Never say a team won, lost, beat, advanced, moved on, or was eliminated based on this week's scores. Name the higher score as leading, up by the margin, so far.
- The records and streaks above do not include this week; do not add it to any team's record or streak.
- Frame the week as the round's first half: who leads, by how much, and what the trailing team needs next week."""

    user_prompt = f"""
Write a weekly recap column for {payload['league_name']}, Week {payload['week']}.

Weeks until playoffs: {payload['weeks_until_playoffs']} (playoffs start week {payload['week'] + payload['weeks_until_playoffs'] + 1 if payload['weeks_until_playoffs'] else payload['week']})

This week's matchups with head-to-head season history (a_pts/b_pts in prior_meetings correspond to team_a/team_b):
{json.dumps(payload['matchups'], indent=2)}

Standings (sorted by rank after this week). season_weeks shows every game this season so you can reference scoring trends and see if a team has been consistent, improving, or declining:
{json.dumps(payload['teams'], indent=2)}

High scorer: {json.dumps(payload['high_scorer'])}
Low scorer: {json.dumps(payload['low_scorer'])}
Biggest blowout: {json.dumps(payload['biggest_blowout'])}
Upsets (lower-seeded beat higher-seeded by 3+ ranks): {json.dumps(payload['upsets'])}
Hot streaks (3+ wins in a row): {json.dumps(payload['hot_streaks'])}
Cold streaks (2+ losses in a row): {json.dumps(payload['cold_streaks'])}
Big movers (rank moved 2+ spots): {json.dumps(payload['big_movers'])}
Playoff race: {json.dumps(payload['playoff_race'])}{divisions_block}{bracket_block}{mid_round_block}

Use the h2h and season_weeks data where it adds something real to the story - rematches, revenge games, scoring trends, a team peaking or fading. Lead with the most compelling storyline. Explain two or three meaningful developments only: unlucky losses, scoring trends, rivalry results, or a real standings-versus-power discrepancy. Do not recap the award cards, list every score, or repeat the scoreboard.

Standings describe what has happened and playoff or division stakes. Power rank describes how strong a team looks. Never equate W-L standing with quality, walk down the standings table, or dump power scores. Look for useful standing_rank versus power_rank disagreement, using rank_gap only when it adds a real storyline. Division name and division rank are preferable to meaningless overall-rank chatter. In Weeks 1-2 prioritize power rank, weekly output, all-play strength, projections, then record, with standing rank last. In Weeks 3-5 blend standings and power. From Week 6 onward, divisions, records, and playoff stakes may carry more weight. Never declare a contender or playoff team from one game. Avoid cliches including statement win, sent a message, put the league on notice, marquee matchup, and heavyweight clash.

Next week's game of the week (already picked for you). The "why" field is the single biggest reason it was chosen (playoff stakes, a projected coin-flip, two top teams, a rivalry rematch, a missing star, or momentum); "reasons" lists the supporting angles; out_a/out_b/maybe_a/maybe_b/bye_a/bye_b are missing, questionable, and on-bye starters with their projections:
{json.dumps(payload.get('next_week_preview'))}

For "looking_ahead": if next_week_preview is null, return an empty string. Otherwise write one coherent paragraph of 3-4 concise, conversational sentences that discusses exactly the selected teams. Lead with their actual storyline, explain why it is interesting using only supplied facts, and close naturally. Format records naturally as 1-0. Use % rather than the word percent, but do not repeat projections or win percentages because the card shows them. Never invent a rivalry, injury, stakes, performance, or prior result. In Weeks 1-2 keep claims proportionate to the small sample. Do not call it "the most interesting game", "the marquee matchup", a "heavyweight clash", or "heavyweight test".
""".strip()

    resp = client.responses.create(
        model=OPENAI_MODEL,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "weekly_recap",
                "schema": schema,
            }
        },
    )
    
    raw = clean_ai_text(resp.output_text.strip())
    
    if not raw:
        import logging
        logger = logging.getLogger(__name__)
        logger.error("[ai weekly_recap] Empty response from OpenAI API. Response object: %s", resp)
        raise ValueError("OpenAI API returned empty response for weekly_recap")

    data = json.loads(raw)
    # Sanitize prose fields: the model sometimes leaks JSON structure
    # (e.g. `next_week":"...`) or garbage tokens into string values.
    data["headline"] = _sanitize_ai_prose(data.get("headline") or "")
    data["paragraphs"] = [_sanitize_ai_prose(p) for p in (data.get("paragraphs") or [])]
    data["looking_ahead"] = _sanitize_ai_prose(data.get("looking_ahead") or "")
    return data


_RECORD_COMMA_RE = re.compile(r"\b(\d{1,2}),\s+(\d{1,2})\b")


def _fix_record_commas(text: str) -> str:
    """The AI occasionally writes records like "2, 0" instead of "2-0". Repair it."""
    return _RECORD_COMMA_RE.sub(r"\1-\2", text)


_JSON_KEY_PREFIX_RE = re.compile(r'^[\s"\{\[]*[A-Za-z_][\w]*"\s*:\s*"')
_JSON_CLOSER_RUN_RE = re.compile(r'["\}\]]{2,}')
# Keep ASCII printable, Latin accents, curly quotes, en/em dashes, ellipsis.
# Anything else (CJK brackets, Tamil script, stray braces) is AI garbage.
_PROSE_CHAR_RE = re.compile(r'[^\x20-\x7E\u00A0-\u024F\u2013\u2014\u2018\u2019\u201C\u201D\u2026]')


def _sanitize_ai_prose(text: str) -> str:
    """Strip JSON leakage and garbage tokens from AI-generated prose.

    The model occasionally echoes JSON structure into string fields, e.g.
    `next_week":"Caleb's ... are the game of the week..."}}]}]`, sometimes
    followed by multilingual garbage tokens. This keeps only the
    human-readable prose so raw JSON never reaches the page.
    """
    if not text:
        return ""
    t = str(text).strip()
    # 1. Strip a leading JSON key fragment like `"next_week":"` or `next_week":"`
    t = _JSON_KEY_PREFIX_RE.sub("", t).strip()
    # 2. If a run of JSON closers appears, keep only the prose before it
    m = _JSON_CLOSER_RUN_RE.search(t)
    if m:
        t = t[:m.start()].rstrip().rstrip('"').strip()
    # 3. Drop non-prose characters (CJK brackets, non-Latin scripts, stray braces)
    t = _PROSE_CHAR_RE.sub("", t)
    # 4. Streak codes are data, not prose: 'the W3 run' -> 'the 3-game win streak'
    t = _humanize_streak_codes(t)
    # 5. Collapse whitespace
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _render_recap_html(result: dict) -> str:
    headline = html.escape(_fix_record_commas(_sanitize_ai_prose(str(result.get("headline") or "Week Recap")).replace("—", ",")))
    paragraphs = result.get("paragraphs") or []
    paragraphs_html = "\n".join(
        f"<p style='margin:0 0 10px 0;'>{html.escape(_fix_record_commas(_sanitize_ai_prose(str(p)).replace('—', ',')))}</p>"
        for p in paragraphs[:4] if _sanitize_ai_prose(str(p)).strip()
    )

    return f"""
<div class="card" style="padding:18px 20px;margin-bottom:20px;">
  <div style="font-size:11px;font-weight:800;letter-spacing:.1em;color:var(--accent);margin-bottom:6px;">FROM THE GROUP CHAT</div>
  <div style="font-size:18px;font-weight:800;margin-bottom:12px;line-height:1.25;">{headline}</div>
  <div style="font-size:13px;line-height:1.55;color:var(--text);" data-br-reveal-text>
    {paragraphs_html}
  </div>
</div>
"""


def _render_next_week_html(preview: dict, looking_ahead: str,
                           platform: str = None, season=None, league_id: str = None) -> str:
    """Render the 'Game of the Week' look-ahead card: a banner header, the
    matchup (with a projected win-prob bar when projections are available), the
    AI blurb (which carries the reason it was picked), availability chips (out /
    questionable / bye) with a freshness stamp, and an also-worth-watching row.
    Returns '' when there's nothing to show."""
    if not preview or not preview.get("game_of_the_week"):
        return ""

    g = preview["game_of_the_week"]
    wk = preview.get("next_week")

    def _team_span(team, rid) -> str:
        """Team name that opens the team modal via the delegated
        .team-clickable handler. Plain text when no roster id is known."""
        esc = html.escape(str(team))
        rid_s = str(rid or "")
        if not rid_s:
            return esc
        return (f"<span class='team-clickable' role='button' tabindex='0' "
                f"data-roster-id='{html.escape(rid_s, quote=True)}' "
                f"data-team-name='{html.escape(str(team), quote=True)}' "
                f"style='cursor:pointer;'>{esc}</span>")

    def _player_span(name, pid) -> str:
        """Player name that opens the player modal via the delegated
        .player-clickable handler. Plain text without a player id or a
        league context to open the modal against."""
        esc = html.escape(str(name or ""))
        pid_s = str(pid or "")
        if not pid_s or not league_id:
            return esc
        return (f"<span class='player-clickable' tabindex='0' role='button' "
                f"data-player-id='{html.escape(pid_s, quote=True)}' "
                f"data-player-name='{html.escape(str(name or ''), quote=True)}' "
                f"data-league-id='{html.escape(str(league_id), quote=True)}' "
                f"data-platform='{html.escape(str(platform or ''), quote=True)}' "
                f"data-season='{html.escape(str(season or ''), quote=True)}'>{esc}</span>")
    title_lead = preview.get("round_label") if preview.get("is_playoff") else "Game of the Week"
    # Centered title only; the surrounding section header already carries the week.
    header_html = (
        "<div class='br-gotw-head br-gotw-head-c'>"
        f"<span class='br-gotw-title'><i class='fa-solid fa-fire' aria-hidden='true'></i>"
        f"<span>{html.escape(str(title_lead))}</span></span>"
        "</div>"
    )

    def _side(team: str, record: str, rank, avatar, proj, cls: str, rid="") -> str:
        rank_str = f"#{rank}" if rank else ""
        meta = " · ".join(x for x in [record, rank_str] if x)
        if avatar:
            av = (
                f"<img class='br-gotw-av' src='{html.escape(str(avatar), quote=True)}' alt='' "
                "loading='lazy' decoding='async' onerror=\"this.style.display='none'\">"
            )
        else:
            # Initial-crest fallback so the layout stays balanced without a picture.
            initial = html.escape((str(team).strip()[:1] or "?").upper())
            av = f"<div class='br-gotw-av br-gotw-av-ph'>{initial}</div>"
        proj_html = (
            f"<div class='br-gotw-proj-hero'>{proj:.1f}</div>"
            "<div class='br-gotw-proj-label'>Projected</div>"
            if isinstance(proj, (int, float)) else ""
        )
        return (
            f"<div class='{cls} br-gotw-side'>"
            f"{av}"
            f"<div class='br-gotw-name'>{_team_span(team, rid)}</div>"
            f"<div class='br-gotw-meta'>{html.escape(meta)}</div>"
            f"{proj_html}"
            "</div>"
        )

    matchup_row = (
        "<div class='br-gotw-matchup'>"
        + _side(g["team_a"], g["record_a"], g["rank_a"], g.get("avatar_a"), g.get("proj_a"), "br-gotw-l", g.get("roster_id_a"))
        + "<div class='br-gotw-vs'>VS</div>"
        + _side(g["team_b"], g["record_b"], g["rank_b"], g.get("avatar_b"), g.get("proj_b"), "br-gotw-r", g.get("roster_id_b"))
        + "</div>"
    )

    # Projected win-probability bar (only when projections were available):
    # a two-color split with the percentages below.
    wp = g.get("win_prob_a")
    winbar_html = ""
    if wp is not None:
        rp = 100 - wp
        winbar_html = (
            "<div class='br-gotw-winbar'>"
            f"<div class='br-gotw-winbar-fill' style='background:linear-gradient(to right,"
            f"var(--accent) {wp}%, #ea580c {wp}%);'></div>"
            "</div>"
            f"<div class='br-gotw-winbar-pcts'><span>{wp}%</span><span>{rp}%</span></div>"
        )

    blurb_html = ""
    if looking_ahead and str(looking_ahead).strip():
        blurb_html = (
            f"<p class='br-gotw-blurb'>"
            f"{html.escape(_sanitize_ai_prose(str(looking_ahead)).replace('—', ','))}</p>"
        )

    # Notable outs: key players who are out, doubtful/questionable, or on bye
    # for the two featured teams, split into one column per side. Only
    # starter-quality players are shown; the section is hidden entirely when
    # neither team has notable outs.
    def _notable_outs_cols():
        cols = []
        for side, team in (("a", g.get("team_a")), ("b", g.get("team_b"))):
            cands = []
            seen = set()
            for key, badge_cls, label in (
                ("out", "br-gotw-out-st-out", None),
                ("maybe", "br-gotw-out-st-q", "Questionable"),
                ("bye", "br-gotw-out-st-bye", "Bye"),
            ):
                for p in (g.get(f"{key}_{side}") or []):
                    name = str(p.get("name") or "")
                    if name in seen:
                        continue
                    seen.add(name)
                    proj = p.get("proj") or 0
                    value = p.get("value") or 0
                    # Bye-week (and most OUT) players carry no weekly
                    # projection, so judge notability by projected impact:
                    # live projection, else typical-week average, else dynasty
                    # value. Without this, bye players can never clear the bar.
                    impact = p.get("impact")
                    if impact is None:
                        impact = proj if proj > 0 else value / _VALUE_TO_PPG
                    # Only starter-quality players count as "notable".
                    if impact < 8.0:
                        continue
                    status = label or str(p.get("status") or "").title()
                    cands.append({
                        "name": p.get("name"), "pos": p.get("pos"), "pid": p.get("pid"),
                        "status": status, "cls": badge_cls, "impact": impact,
                        "ppg": p.get("ppg"),
                    })
            cands.sort(key=lambda r: -r["impact"])
            rows = [{k: r.get(k) for k in ("name", "pos", "status", "cls", "ppg", "pid")} for r in cands[:3]]
            if rows:
                cols.append({"team": team, "side": side, "rows": rows,
                             "rid": g.get("roster_id_a") if side == "a" else g.get("roster_id_b")})
        return cols

    outs_cols = _notable_outs_cols()
    outs_html = ""
    if outs_cols:
        def _out_row(r, side):
            ppg_html = (f"<span class='br-gotw-out-ppg'>{r['ppg']:.1f} PPG</span>"
                        if r.get("ppg") else "")
            pos_html = (f"<span class='br-gotw-out-pos'>"
                        f"{html.escape(str(r['pos'] or ''))}</span>")
            name_html = _player_span(r['name'], r.get('pid'))
            # Dot separator between pos and PPG, only when PPG is shown.
            sep_html = "<span class='br-gotw-out-sep'>·</span>" if r.get("ppg") else ""
            if side == "a":
                inner = f"{name_html}{pos_html}{sep_html}{ppg_html}"
            else:
                # Right column mirrors fully: "15.2 PPG · QB Bryce Young".
                inner = (f"{ppg_html}{sep_html}{pos_html}"
                         f"<span class='br-gotw-out-nm'>{name_html}</span>")
            return (
                "<div class='br-gotw-out'>"
                f"<span class='br-gotw-out-name'>{inner}</span>"
                f"<span class='br-gotw-out-st {r['cls']}'>{html.escape(r['status'])}</span>"
                "</div>"
            )

        col_html = "".join(
            f"<div class='br-gotw-outs-col br-gotw-outs-{c['side']}'>"
            f"<div class='br-gotw-outs-title'>{_team_span(c['team'], c.get('rid'))} outs</div>"
            + "".join(_out_row(r, c["side"]) for r in c["rows"])
            + "</div>"
            for c in outs_cols
        )
        outs_html = f"<div class='br-gotw-outs-grid'>{col_html}</div>"

    # Also-worth-watching, each with its own one-word why. A near-tied runner-up
    # is flagged as a co-headliner.
    also = preview.get("also_watch") or []
    also_html = ""
    if also:
        label = "Co-game of the week" if preview.get("close_second") else "Also worth watching"
        items = " &nbsp;·&nbsp; ".join(
            f"{_team_span(a['team_a'], a.get('roster_id_a'))} vs {_team_span(a['team_b'], a.get('roster_id_b'))} "
            f"<span style='opacity:.75;'>({html.escape(str(a.get('why') or ''))})</span>"
            for a in also
        )
        also_html = (
            f"<div class='br-gotw-also'>{label}: {items}</div>"
        )

    # Deep link to the exact Matchups week so the whole card is actionable.
    link_html = ""
    if platform and season and league_id and wk:
        link_html = (
            f"<a class='br-gotw-link' href='/{platform}/{season}/{league_id}/weekly?week={wk}'>"
            f"View this matchup <span aria-hidden='true'>&rsaquo;</span></a>"
        )

    return f"""
<div class="card br-gotw" data-br-moment="gotw" style="padding:18px 20px;margin-bottom:20px;">
  <div class="br-gotw-flash" aria-hidden="true"></div>
  {header_html}
  {matchup_row}
  {winbar_html}
  {blurb_html}
  {outs_html}
  {also_html}
  {link_html}
</div>
"""


def get_weekly_ai_recap(
        df_weekly: pd.DataFrame, matchups_by_week: dict, selected_week: int,
        team_by_rid: dict, league: dict, league_id: str, season,
        next_week_ctx: dict | None = None, team_context: dict | None = None,
        platform: str = "sleeper",
        division_by_rid: dict | None = None, division_names: dict | None = None,
) -> tuple[str, str]:
    """Return a stable historical story plus a freshly rendered upcoming card.

    Score revisions change the narrative key. Upcoming projections and
    availability are rebuilt on each request from the existing hydrated cache,
    without another AI call.
    """
    if df_weekly is None or df_weekly.empty:
        return "", ""
    # Write-once: a GOTW selection already saved for next week is the pick,
    # full stop. Pin the preview to it and never overwrite it below -- a
    # mid-week projection or injury swing must not quietly change the game
    # the league was already shown (the retroactive-GOTW complaint).
    existing_selection = None
    try:
        existing_selection = get_cached_gotw_selection(
            platform, league_id, season, int(selected_week) + 1)
    except Exception:
        existing_selection = None
    pin_pair = None
    if existing_selection:
        _ids = [str(x) for x in (existing_selection.get("roster_ids") or []) if str(x)]
        if len(_ids) == 2:
            pin_pair = (_ids[0], _ids[1])
    try:
        payload = build_weekly_recap_payload(
            df_weekly, matchups_by_week, selected_week, team_by_rid, league,
            next_week_ctx=next_week_ctx, team_context=team_context,
            gotw_pin_pair=pin_pair,
            division_by_rid=division_by_rid, division_names=division_names,
            platform=platform)
    except Exception as exc:
        logger.warning("[weekly-recap] payload build failed: %s", exc)
        return "", ""

    scored = df_weekly[(df_weekly["finalized"] == True) & (df_weekly["week"] <= selected_week)]
    revision_raw = scored[["week", "roster_id", "points"]].sort_values(["week", "roster_id"]).to_json()
    revision = hashlib.sha256(revision_raw.encode()).hexdigest()[:12]
    if payload.get("divisions"):
        # Division-framed stories key apart from the overall-framed ones
        # cached before this payload existed, so divisions leagues
        # regenerate once; division-less leagues keep their existing key.
        revision = f"{revision}div"
    if payload.get("mid_round_leg"):
        # Mid-round-leg payloads key apart from the settled framing
        # cached before the gate existed, so a leg week's story
        # regenerates once with the no-result framing.
        revision = f"{revision}midleg"
    cache_key = _recap_cache_key(league_id, season, selected_week, platform, revision)
    recap_html = _load_recap_no_ttl(cache_key) or ""
    preview = payload.get("next_week_preview")
    game = (preview or {}).get("game_of_the_week") or {}
    narrative_key = (_narrative_cache_key(platform, league_id, season, preview["next_week"], game)
                     if preview and game else "")
    looking_ahead = _load_recap_no_ttl(narrative_key) if narrative_key else ""
    # Sanitize on load: a corrupt generation may already be cached (e.g. JSON
    # leakage like `next_week":"...`). Clean it here so the page never renders
    # raw JSON, and an emptied blurb falls back to the deterministic preview.
    looking_ahead = _sanitize_ai_prose(looking_ahead)
    # One response can fill either independently-versioned artifact. Legacy
    # story-only entries therefore self-heal once, not on every request.
    if (not recap_html or (game and not looking_ahead)) and ai_available():
        try:
            result = _generate_ai_storyline(payload)
            if not recap_html:
                recap_html = _render_recap_html(result)
                save_cached_ai_text(cache_key, recap_html)
            generated = str(result.get("looking_ahead") or "").strip()
            if game and generated:
                looking_ahead = generated
                save_cached_ai_text(narrative_key, looking_ahead)
        except (AIRateLimitError, AIUnavailableError) as exc:
            logger.warning("[weekly-recap] AI unavailable: %s", exc)
        except Exception as exc:
            logger.warning("[weekly-recap] AI error: %s", exc)

    if preview and game:
        if not looking_ahead:
            looking_ahead = _fallback_preview(game)
        roster_ids = [str(game.get("roster_id_a") or ""), str(game.get("roster_id_b") or "")]
        if all(roster_ids) and existing_selection is None:
            selection = {"platform": str(platform or "").lower(), "league_id": str(league_id),
                         "season": str(season), "source_week": int(selected_week),
                         "target_week": int(preview["next_week"]),
                         "matchup_id": game.get("matchup_id"), "roster_ids": roster_ids}
            save_gotw_selection(platform, league_id, season, selection)
    return recap_html, _render_next_week_html(
        preview, looking_ahead, platform=platform, season=season, league_id=league_id)


def get_weekly_ai_recap_teaser() -> tuple[str, str]:
    """Free-user stand-in: no LLM call. The scoreboard still renders above."""
    recap_html = """
<div class="card" style="margin-bottom:20px;">
  <div class="card-header"><h3>Weekly recap</h3></div>
  <div class="card-body" style="font-size:13px;color:var(--muted);line-height:1.45;">
    The AI weekly storyline is a PRO feature.
    <div style="margin-top:10px;">
      <button type="button" onclick="showPaywall('weekly-recap')" style="padding:8px 18px;background:linear-gradient(135deg,#f59e0b,#d97706);color:#fff;border:none;border-radius:8px;font-size:13px;font-weight:700;cursor:pointer;">Upgrade to PRO</button>
    </div>
  </div>
</div>"""
    return recap_html, ""


def get_weekly_ai_recap_preview() -> tuple[str, str]:
    """Static sample for preview mode: the recap column plus a game-of-the-week card."""
    recap_html = _render_recap_html({
        "headline": "Gridiron Ghosts got the rematch and it went worse than the first time",
        "paragraphs": [
            "Gridiron Ghosts lost to Dynasty Kings again. Week 7 rematch, same result, bigger margin this time. They're 0-2 against them on the season and the two losses account for the entire gap between their records. Not ideal.",
            "Slim Reaper Lemonade is doing that thing where they keep putting up big scores and losing anyway. Top-three scorer three weeks in a row, 1-2 in that stretch. Their points total is second in the league and they're sitting at 3-4. At some point that has to even out.",
            "Three teams are tied at 4-3 with five weeks left and two of them play each other in Week 8. Someone's going to separate. The bubble is real and a couple people in this league haven't fully processed that yet.",
            "Also JiggyJay30 scored 98 this week after putting up 134 last week. No notes. Fantasy is what it is.",
        ],
    })
    next_html = _render_next_week_html(
        {
            "next_week": 8,
            "is_playoff": False,
            "round_label": None,
            "weeks_left_after": 5,
            "quiet_week": False,
            "close_second": False,
            "as_of": "Tue Nov 4",
            "game_of_the_week": {
                "team_a": "Dynasty Kings", "team_b": "Blitz Brigade",
                "record_a": "6-1", "record_b": "5-2",
                "rank_a": 1, "rank_b": 3,
                "streak_a": "W4", "streak_b": "W2",
                "win_prob_a": 58,
                "h2h": {"meetings": 1, "a_wins": 1, "b_wins": 0},
                "out_a": [], "maybe_a": [], "bye_a": [],
                "out_b": [{"name": "Bijan Robinson", "pos": "RB", "status": "OUT", "proj": 19.4, "value": 8000}],
                "maybe_b": [], "bye_b": [],
                "why": "Two of the top teams, head to head", "top_factor": "strength",
                "reasons": ["two of the league's best", "a rematch", "Bijan Robinson (OUT) in doubt"],
                "score": 2.31,
            },
            "also_watch": [
                {"team_a": "ScoreZone Strikers", "team_b": "Endzone Elite",
                 "why": "Dead heat on paper (51-49)"},
            ],
        },
        "Top two teams next week, and Dynasty Kings already have the head-to-head after taking the first one. "
        "Blitz Brigade draws it without Bijan Robinson (OUT), so they're hunting for points somewhere. "
        "Kings haven't lost since that first meeting, and if Blitz can't cover the gap the top of the standings starts to run away.",
    )
    return recap_html, next_html
