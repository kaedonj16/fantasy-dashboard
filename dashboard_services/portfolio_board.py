"""Portfolio Front Office board: done states, verification, grading, helpers.

Powers the cross-league "Front Office" board on My Leagues (the v25 redesign):

- Pure helpers shared by the page renderer, the board API and the tests:
  receipts tags/tiles, posture, weakest room, heatmap tiers, the client
  move-key derivation (must match the JS pfKey/pfHash in app.py), board
  grouping with global ranks, and lock timing.
- The per-account Done store (``portfolio_move_states``), in the same family
  as ``user_action_dismissals``: a Done click is verified against a platform
  read-back where one exists (Sleeper roster/IR state), and only then is the
  move labelled Verified. Anything else is stored as marked with an honest
  reason, never as verified.
- Board snapshots + self-grading (``portfolio_board_snapshots`` /
  ``portfolio_board_grades``), mirroring start_sit_tracking.py: the served
  board is snapshotted per account/week, and after the week completes the
  gradeable moves (lineup swaps, whose actuals live in the provider matchup
  row's ``players_points``, already in league scoring) are graded. Moves
  that cannot be graded stay ungraded, never faked.

DB access mirrors dashboard_services.playoff_odds_history: the driver is
imported lazily so importing this module never requires psycopg.
"""
from __future__ import annotations

import json
import logging
from contextlib import nullcontext
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

TOSSUP_BAND = 3.0
POSITIONS = ("QB", "RB", "WR", "TE")
_PLAT_LABELS = {
    "sleeper": "Sleeper", "yahoo": "Yahoo", "espn": "ESPN",
    "mfl": "MFL", "fleaflicker": "Fleaflicker",
}


def get_conn():
    """Lazy DB handle (see playoff_odds_history.get_conn)."""
    from dashboard_services.db import get_conn as _get_conn
    return _get_conn()


# ── Receipts (summary projected tile) ────────────────────────────────────────

def receipt_tag(my_proj, opp_proj) -> Optional[str]:
    """W / L / Toss-up for one projected matchup. Toss-up is a projected
    margin within TOSSUP_BAND points; the receipts panel header states the
    band so the tag reads as math, not opinion."""
    try:
        mine = float(my_proj)
        theirs = float(opp_proj)
    except (TypeError, ValueError):
        return None
    if abs(mine - theirs) <= TOSSUP_BAND:
        return "Toss-up"
    return "W" if mine > theirs else "L"


def receipts_tile(rows) -> Dict[str, int]:
    """Aggregate W-L-Tossup counts for the projected tile. Only rows with a
    computable tag count, so the tile always reconciles to the panel."""
    out = {"w": 0, "l": 0, "t": 0}
    for row in rows or []:
        tag = row.get("tag") if isinstance(row, dict) else None
        if tag == "W":
            out["w"] += 1
        elif tag == "L":
            out["l"] += 1
        elif tag == "Toss-up":
            out["t"] += 1
    return out


def tile_str(tile: Dict[str, int]) -> str:
    return f"{tile.get('w', 0)}-{tile.get('l', 0)}"


# ── League card helpers ──────────────────────────────────────────────────────

def posture_for(odds_pct=None, wins=None, losses=None, is_redraft=False):
    """(label, css-class) DEGRADED fallback posture, used only when the
    Teams-parity window inputs (league value table) are unavailable.

    Dynasty: Contend / Fringe / Rebuild on playoff odds, else win rate.
    Redraft: the Teams redraft labels (Contend / Bubble / Long Shot) on
    the same inputs -- a one-year league can never be labelled Rebuild,
    on any path."""
    pct = None
    try:
        if odds_pct is not None:
            pct = float(odds_pct)
    except (TypeError, ValueError):
        pct = None
    if is_redraft:
        from dashboard_services.ai.context_builders import redraft_window_label
        if pct is not None:
            label = redraft_window_label(playoff_pct=pct)
        else:
            try:
                w = float(wins or 0)
                l = float(losses or 0)
            except (TypeError, ValueError):
                return (None, "")
            if w + l <= 0:
                return (None, "")
            label = redraft_window_label(playoff_pct=(w / (w + l)) * 100.0)
        if not label:
            return (None, "")
        return (label, _REDRAFT_POSTURE_CLS.get(label, ""))
    if pct is not None:
        if pct >= 55:
            return ("Contend", "contend")
        if pct >= 30:
            return ("Fringe", "fringe")
        return ("Rebuild", "rebuild")
    try:
        w = float(wins or 0)
        l = float(losses or 0)
    except (TypeError, ValueError):
        return (None, "")
    if w + l <= 0:
        return (None, "")
    rate = w / (w + l)
    if rate >= 0.55:
        return ("Contend", "contend")
    if rate >= 0.40:
        return ("Fringe", "fringe")
    return ("Rebuild", "rebuild")


# ── Teams-parity window posture ─────────────────────────────────────────────
# The Teams page's window accent colors (teams_page._WINDOW_COLORS), keyed
# by the exact classifier labels. Keep in step with that map.
WINDOW_COLORS = {
    "Contend": "#22c55e", "Bubble": "#f59e0b", "Out": "#94a3b8",
    "Long Shot": "#94a3b8",
    "Powerhouse": "#ca8a04", "Contender": "#22c55e", "Win-Now": "#f59e0b",
    "Contender Window": "#3b82f6", "Rising": "#8b5cf6",
    "Crossroads": "#64748b", "Treadmill": "#78716c", "Retooling": "#f97316",
    "Rebuilding": "#ef4444", "Full Rebuild": "#b91c1c",
}

_REDRAFT_POSTURE_CLS = {
    "Contend": "contend", "Bubble": "bubble", "Long Shot": "longshot",
}

_WINDOW_CORE_POS = ("QB", "RB", "WR", "TE")


def _window_float(value) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def window_posture_for(ctx, rosters, values, viewer_roster_id, odds_pct=None):
    """Teams-page window posture for the viewer's roster.

    Returns {"label", "cls", "color", "shape"} or None when the window
    inputs are unavailable (no value table, viewer roster missing, or no
    valued players), leaving the caller on the degraded fallback.

    Dynasty/keeper-as-dynasty leagues get the win-window classifier's
    label via calculate_roster_grade with league context, computed from
    the same per-league pass the summary already runs (league-wide value
    axes, percentiles, capital context, positional ranks) -- the full
    Teams-page grader is never invoked per league. Redraft leagues (and
    keepers, which the Teams page also grades as redraft) get the Teams
    redraft label set: Contend / Bubble / Long Shot, playoff odds first,
    exactly like teams_page. Shape is the grade's roster_shape tag.
    """
    if not ctx or not values or viewer_roster_id in (None, ""):
        return None
    try:
        from dashboard_services.ai.context_builders import (
            _team_value_axes, calculate_roster_grade, ctx_scoring_type,
            league_capital_context, redraft_window_label,
        )
        from utils.lineup_slots import is_superflex_lineup

        vid = str(viewer_roster_id)
        scoring = ctx_scoring_type(ctx)
        is_redraft = scoring == "redraft"
        roster_positions = (
            ctx.get("roster_positions")
            or (ctx.get("league") or {}).get("roster_positions")
            or []
        )
        is_sf = is_superflex_lineup(roster_positions)
        redraft_key = "redraft_value_sf" if is_sf else "redraft_value_1qb"

        name_to_age = {}
        for row in ctx.get("model_value_table") or []:
            if not isinstance(row, dict):
                continue
            age = row.get("age")
            if age is None:
                continue
            for key in (row.get("search_name"), row.get("name")):
                name = str(key or "").strip().lower()
                if name and name not in name_to_age:
                    try:
                        name_to_age[name] = float(age)
                    except (TypeError, ValueError):
                        pass

        def _age_for(row):
            for key in (row.get("search_name"), row.get("name")):
                age = name_to_age.get(str(key or "").strip().lower())
                if age is not None:
                    return age
            raw = row.get("age")
            try:
                return float(raw) if raw is not None else None
            except (TypeError, ValueError):
                return None

        dynasty_totals: Dict[str, float] = {}
        redraft_totals: Dict[str, float] = {}
        dr_ratios: Dict[str, float] = {}
        viewer_roster = None
        for roster in rosters or []:
            rid_raw = roster.get("roster_id")
            if rid_raw is None:
                continue
            rid = str(rid_raw)
            if rid == vid:
                viewer_roster = roster
            pairs = []
            for pid in roster.get("players") or []:
                row = values.get(str(pid)) or {}
                pos = str(row.get("position") or row.get("pos") or "").upper()
                if pos not in _WINDOW_CORE_POS:
                    continue
                pairs.append((_window_float(row.get("value")),
                              _window_float(row.get(redraft_key))))
            d_total, r_total, dr = _team_value_axes(pairs)
            dynasty_totals[rid] = d_total
            redraft_totals[rid] = r_total
            dr_ratios[rid] = dr
        if viewer_roster is None:
            return None

        def _pct_fn(totals):
            ordered = sorted(totals.values())
            n = max(len(ordered) - 1, 1)

            def _pct(rid):
                total = totals.get(rid, 0.0)
                return sum(1 for v in ordered if v < total) / n
            return _pct

        dynasty_pct = _pct_fn(dynasty_totals)(vid)
        redraft_pct = _pct_fn(redraft_totals)(vid)

        flat_players = []
        for pid in viewer_roster.get("players") or []:
            row = values.get(str(pid)) or {}
            pos = str(row.get("position") or row.get("pos") or "").upper()
            if pos not in _WINDOW_CORE_POS:
                continue
            flat_players.append({
                "position": pos,
                "value": _window_float(row.get("value")),
                "age": _age_for(row),
            })
        flat_players.sort(key=lambda p: p["value"], reverse=True)
        if not flat_players or sum(p["value"] for p in flat_players) <= 0:
            return None

        # Positional ranks for the viewer, same helper + slots the Teams
        # page and the summary's strength section use.
        position_ranks = None
        try:
            from utils.roster_strength import (
                rank_rosters_by_position, roster_pos_value_lists,
            )
            try:
                from app import count_roster_positions
                slots = count_roster_positions(roster_positions)
            except Exception:
                slots = {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "FLEX": 1}
            pos_values = roster_pos_value_lists(
                rosters, values,
                players_index=ctx.get("players_index") or {}, rid_cast=str,
            )
            _strengths, _ranks = rank_rosters_by_position(pos_values, slots)
            ranks = {
                pos: (_ranks.get(pos) or {}).get(vid)
                for pos in _WINDOW_CORE_POS
            }
            if any(v is not None for v in ranks.values()):
                position_ranks = ranks
        except Exception:
            position_ranks = None

        picks_by_roster = (
            {} if is_redraft or not ctx.get("draft_capital_available", True)
            else (ctx.get("picks_by_roster") or {})
        )
        capital_pct, surplus_firsts = league_capital_context(picks_by_roster)
        num_teams = int(ctx.get("total_rosters") or len(rosters or []) or 12)
        grade = calculate_roster_grade(
            flat_players,
            [] if is_redraft else picks_by_roster.get(vid, []),
            position_ranks=position_ranks,
            num_teams=num_teams,
            dynasty_pct_val=dynasty_pct,
            redraft_pct_val=redraft_pct,
            dr_ratio=dr_ratios.get(vid, 1.0),
            capital_pct_val=None if is_redraft else capital_pct.get(vid),
            surplus_firsts_val=None if is_redraft else surplus_firsts.get(vid),
            scoring_type=scoring,
        )
        if is_redraft:
            label = redraft_window_label(
                playoff_pct=odds_pct, redraft_pct=redraft_pct,
            ) or grade.get("win_window") or ""
            cls = _REDRAFT_POSTURE_CLS.get(label, "")
        else:
            label = grade.get("win_window") or ""
            cls = "win" if label else ""
        if not label:
            return None
        return {
            "label": label,
            "cls": cls,
            "color": WINDOW_COLORS.get(label, "#94a3b8"),
            "shape": grade.get("roster_shape") or "",
        }
    except Exception:
        logger.debug("window_posture_for failed", exc_info=True)
        return None


def weakest_room(pos_ranks: dict, total_teams) -> Optional[dict]:
    """The user's worst in-league position rank, for the card's weakest line.

    Highest rank number is weakest; ties break toward the later position in
    QB/RB/WR/TE order so the answer is deterministic."""
    try:
        total = int(total_teams)
    except (TypeError, ValueError):
        total = 0
    best = None
    for idx, pos in enumerate(POSITIONS):
        raw = (pos_ranks or {}).get(pos)
        try:
            rank = int(raw)
        except (TypeError, ValueError):
            continue
        if rank <= 0:
            continue
        key = (rank, idx)
        if best is None or key > best[0]:
            best = (key, {"pos": pos, "rank": rank, "total": total or None})
    return best[1] if best else None


def strongest_room(pos_ranks: dict, total_teams) -> Optional[dict]:
    """The user's best in-league position rank, for the card's Best column.

    Reads the same per-position rank dict weakest_room scans (populated
    from rank_rosters_by_position), so the strongest room is the mirror
    image of the weakest, never a separate computation. Lowest rank
    number is strongest; ties break toward the earlier position in
    QB/RB/WR/TE order so the answer is deterministic."""
    try:
        total = int(total_teams)
    except (TypeError, ValueError):
        total = 0
    best = None
    for idx, pos in enumerate(POSITIONS):
        raw = (pos_ranks or {}).get(pos)
        try:
            rank = int(raw)
        except (TypeError, ValueError):
            continue
        if rank <= 0:
            continue
        key = (rank, idx)
        if best is None or key < best[0]:
            best = (key, {"pos": pos, "rank": rank, "total": total or None})
    return best[1] if best else None


def tier_for_rank(rank, total) -> str:
    """good / mid / weak by thirds, matching the card strength strip."""
    try:
        r = int(rank)
        n = int(total)
    except (TypeError, ValueError):
        return "mid"
    if n <= 1 or r <= 0:
        return "mid"
    frac = (r - 1) / (n - 1)
    if frac <= 1 / 3 + 1e-9:
        return "good"
    if frac >= 2 / 3 - 1e-9:
        return "weak"
    return "mid"


def heatmap_rows(leagues) -> List[dict]:
    """Leagues x positions rank rows for the Positional Strength heatmap.

    Input rows are league summary dicts (name + pos_user_rank + total_teams);
    leagues without any rank data are skipped rather than padded with
    placeholder ranks."""
    rows = []
    for lg in leagues or []:
        ranks = lg.get("pos_user_rank") or {}
        total = lg.get("total_teams")
        cells = {}
        for pos in POSITIONS:
            raw = ranks.get(pos)
            try:
                rank = int(raw)
            except (TypeError, ValueError):
                rank = None
            if rank is None or rank <= 0:
                cells[pos] = None
            else:
                cells[pos] = {"rank": rank, "tier": tier_for_rank(rank, total)}
        if any(cells.values()):
            rows.append({"name": lg.get("name") or "", "cells": cells})
    return rows


# ── Move keys (must match the client pfKey/pfHash derivation) ───────────────

def _js_hash(text: str) -> str:
    """Replicates the client's pfHash: h = ((h << 5) - h + code) | 0 over
    UTF-16 code units, rendered as unsigned base-36."""
    h = 0
    data = str(text or "").encode("utf-16-le", "surrogatepass")
    units = [data[i] | (data[i + 1] << 8) for i in range(0, len(data), 2)]
    for unit in units:
        h = ((h << 5) - h + unit) & 0xFFFFFFFF
        if h >= 0x80000000:
            h -= 0x100000000
    u = h & 0xFFFFFFFF
    if u == 0:
        return "0"
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    out = ""
    while u:
        out = digits[u % 36] + out
        u //= 36
    return out


def _kind_key(kind) -> str:
    import re
    return re.sub(r"[^a-z0-9_-]", "", str(kind or "").lower()) or "action"


def move_key(action: dict) -> str:
    """The board's stable per-move key: the generator's dismiss_key when it
    set one, else the same kind+title hash the client derives.

    Keys are sanitized to the dismissal store's item_key alphabet
    ([A-Za-z0-9:._+-]) so a key round-trips through both stores: the swap
    factory's "swap:<out>><in>" becomes "swap:<out>-<in>"."""
    import re
    dk = str((action or {}).get("dismiss_key") or "")
    if dk:
        return re.sub(r"[^A-Za-z0-9:._+-]", "-", dk)[:96]
    kind = str((action or {}).get("kind") or "")
    title = str((action or {}).get("title") or "")
    return f"pf:{_kind_key(kind)}:{_js_hash(kind + '|' + title)}"


# ── Timing / locked state ────────────────────────────────────────────────────

def _fmt_et_time(epoch) -> str:
    try:
        from zoneinfo import ZoneInfo
        dt = datetime.fromtimestamp(float(epoch), ZoneInfo("America/New_York"))
    except Exception:
        return ""
    return dt.strftime("%-I:%M %p")


def timing_for(action: dict, now_ts: float) -> dict:
    """Timing label + lock state for one board move.

    The scan stamps ``lock_epoch`` when it knows the relevant kickoff (the
    involved players' earliest game, else the week's first Sunday kickoff).
    A move locks when that time passes; waiver/calendar/trade moves have no
    kickoff lock and never render locked."""
    kind = str((action or {}).get("kind") or "")
    lock_epoch = (action or {}).get("lock_epoch")
    try:
        lock_epoch = float(lock_epoch) if lock_epoch else None
    except (TypeError, ValueError):
        lock_epoch = None
    if kind == "waiver":
        return {"label": "Before waivers", "locked": False, "lock_label": ""}
    if kind in ("calendar", "trade"):
        return {"label": "This week", "locked": False, "lock_label": ""}
    if kind in ("injury", "roster"):
        label = "Do now"
    else:
        label = "Before Sunday"
    if lock_epoch is not None:
        when = _fmt_et_time(lock_epoch)
        if now_ts >= lock_epoch:
            return {"label": label, "locked": True,
                    "lock_label": f"Locked · {when}" if when else "Locked"}
        # Same-day future kickoff reads as a lock countdown, per the mock.
        try:
            from zoneinfo import ZoneInfo
            now_d = datetime.fromtimestamp(now_ts, ZoneInfo("America/New_York")).date()
            lock_d = datetime.fromtimestamp(lock_epoch, ZoneInfo("America/New_York")).date()
        except Exception:
            now_d = lock_d = None
        if when and now_d is not None and now_d == lock_d:
            return {"label": f"Locks {when}", "locked": False, "lock_label": ""}
    return {"label": label, "locked": False, "lock_label": ""}


# ── Playoff mode: posture / order run on alive status + title odds ────────

def playoff_posture_for(alive=None, title_pct=None):
    """Playoff-mode posture (label, css-class) from alive status and
    title odds, replacing the regular-season playoff-odds driver once
    a league's playoffs have started (those odds saturate at 100 for
    every playoff team, so they classify nothing).

    Alive with a real title shot reads Contend, a live but long shot
    reads Fringe / Long Shot; eliminated reads Eliminated. Returns
    None when neither input is known, leaving the caller on its
    existing posture.
    """
    if alive is False:
        return ("Eliminated", "longshot")
    if alive is None and title_pct is None:
        return None
    try:
        title = float(title_pct) if title_pct is not None else None
    except (TypeError, ValueError):
        title = None
    if title is not None:
        if title >= 20:
            return ("Contend", "contend")
        if title >= 5:
            return ("Fringe", "fringe")
        if title > 0:
            return ("Long Shot", "longshot")
        # Title odds at zero with a CONFIRMED live bracket state is
        # not elimination: a losers-bracket team (toilet-bowl bye,
        # live consolation game) has no title path by construction
        # but is still playing. Alive is the bracket's own verdict
        # and wins; zero title odds alone only eliminate a team whose
        # alive status is not positively alive.
        if alive is True:
            return ("Alive", "contend")
        return ("Eliminated", "longshot")
    return ("Alive", "contend")


def championship_week_reached(fmt, playoff_week_start, current_week) -> bool:
    """True when ``current_week`` has reached the league's championship
    week. Pure: the championship week is derived from the verified
    bracket format exactly as the championship sim derives its rounds
    (bracket size = next power of two over the playoff field, one round
    per ``weeks_per_round`` weeks from the playoff start). Unknown
    format / start week / current week never fires, so no stage is
    ever invented from a hardcoded week."""
    if not fmt:
        return False
    try:
        teams = int(fmt.get("playoff_teams") or 0)
        pws = int(playoff_week_start or 0)
        cw = int(current_week or 0)
        wpr = int(fmt.get("weeks_per_round") or 1)
    except (TypeError, ValueError):
        return False
    if teams < 2 or not pws or not cw:
        return False
    size = 1
    while size < teams:
        size *= 2
    rounds = size.bit_length() - 1
    champ_start = pws + (rounds - 1) * max(1, wpr)
    return cw >= champ_start


def playoff_race_reached(fmt, weeks_remaining) -> bool:
    """True in the playoff race: a verified bracket format and at most
    5 regular-season weeks left. The same gate the Title % column uses
    (``_championship_flags`` page visibility), so the summary card
    escalates on exactly the signal the rest of the site already
    trusts. Unknown format or week count never fires."""
    if not fmt or weeks_remaining is None:
        return False
    try:
        return int(weeks_remaining) <= 5
    except (TypeError, ValueError):
        return False


def _bracket_final_unidentified(winners, losers) -> bool:
    """True when neither bracket positively identifies its final
    (the lone last-round match, or a last-round p == 1 match) -- the
    diagnostic behind postseason_unknown_reason "no_final"."""
    try:
        from utils.standings import bracket_final_match
        for bracket in (winners, losers):
            matches = [b for b in (bracket or []) if isinstance(b, dict)]
            matches = [b for b in matches
                       if (b.get("p") is None or b.get("p") == 1)
                       and not b.get("placement_family")]
            if matches and bracket_final_match(matches) is not None:
                return False
    except Exception:
        pass
    return True


def playoff_state_for_ctx(ctx: dict, platform: str, roster_id,
                          account_id=None) -> Dict[str, object]:
    """{playoffs_started, alive, title_pct, race, championship_week}
    for one league, warm-only.

    Mirrors odds_for_ctx: every read is the block=False warm-cache
    pattern, so a cold sim backgrounds and the fields stay unknown
    (alive/title None) rather than blocking a card. Alive comes from
    the real winners bracket when it determines one; otherwise from
    the championship sim's title row (an exact 0 is an eliminated
    team); otherwise unknown.

    ``account_id`` is the league owner's account, passed by session-less
    callers (portfolio summary builds run on a background thread pool).
    For ESPN it is bound around the bracket fetch so the owner's stored
    cookies resolve: without it a private ESPN league's bracket read
    fails anonymous-only and alive silently devolves to the title
    fallback.

    ``race`` / ``championship_week`` are the summary card's escalation
    signals (see playoff_stage_for): race is the Title % gate
    (verified format, <= 5 regular-season weeks left, playoffs not yet
    started); championship_week means the league's own bracket has
    reached its final week.
    """
    out: Dict[str, object] = {
        "playoffs_started": False, "alive": None, "title_pct": None,
        "race": False, "championship_week": False,
        # Postseason card fields (Priority 2): bracket kind/round, seed,
        # bye + final placement, from the real brackets below. All stay
        # at their empty defaults until the brackets determine them --
        # never guessed from the week number alone.
        "postseason_kind": None, "postseason_round": None,
        "postseason_round_label": None, "playoff_seed": None,
        "postseason_is_bye": False, "postseason_placement": None,
        # "Postseason unknown" is NOT "no postseason": when the sim is
        # cold (or the brackets cannot be read at all) the fields above
        # are undetermined, and the summary layer must not store them
        # as a final answer -- see postseason_unknown handling in
        # build_league_summary and _cached_summary_fresh.
        "postseason_unknown": False,
        # Why the postseason state is unknown, when it is: "cold_sim"
        # (sim cold, brackets unread), "no_bracket" (playoffs started
        # per the sim but no bracket could be read), "no_final"
        # (brackets read but their final is not positively
        # identified), "future_only" (the team's only appearance is a
        # future / feeder-resolved match with no confirmed state).
        # Stored on the summary so a missing banner is diagnosable
        # per league instead of silent (2026-12-30).
        "postseason_unknown_reason": None,
    }
    if not ctx or roster_id in (None, ""):
        return out
    try:
        from app import (
            _championship_sim_cached, _playoff_sim_cached, _playoffs_started,
        )
        rows = _playoff_sim_cached(ctx, str(platform or "sleeper"),
                                   block=False) or []
        _sim_cold = not rows
        if _sim_cold:
            # Cold sim (the read above backgrounds the build). The
            # postseason KIND / ROUND / PLACEMENT do not need the sim
            # at all -- they come from the brackets, which are read
            # below either way (2026-12-30, bracket-first): the sim
            # only prices title %. The old early return here made a
            # cold sim suppress the banner even with warm brackets,
            # and a summary built in that window stored "no
            # postseason" as its answer. Now the bracket read runs;
            # only if the brackets cannot confirm a state either does
            # this stay unknown (reason "cold_sim"), and the fields
            # the sim alone owns (title %, race) stay unset.
            out["postseason_unknown"] = True
            out["postseason_unknown_reason"] = "cold_sim"
        settings = ctx.get("league_settings") or {}
        pws = 0
        for src in ((ctx.get("_league_rules") or {}), settings):
            try:
                pws = int(src.get("playoff_week_start")
                          or src.get("playoff_start_week") or 0)
            except (TypeError, ValueError):
                pws = 0
            if pws:
                break
        _cw = int(ctx.get("current_week") or 0)
        _fmt = None
        try:
            from data_building.simulate_playoff_bracket import bracket_format
            _fmt = bracket_format(ctx, str(platform or "sleeper"))
        except Exception:
            _fmt = None
        _started = bool(rows) and _playoffs_started(
            rows, current_week=_cw, playoff_week_start=pws or None)
        if not _started and _sim_cold:
            # No sim rows to say the playoffs started -- but the
            # bracket window itself can: a current week at/after the
            # playoff start with brackets that confirm a state for
            # this team (checked in the bracket block below) IS a
            # started postseason. Anything else stays unknown.
            _started = bool(pws and _cw and _cw >= pws)
        if not _started:
            # Playoff race (stage 2 signal): verified format and the
            # regular-season weeks remaining from the sim's own rows,
            # the same count the Title % gate uses.
            if _fmt and pws and rows:
                try:
                    from data_building.simulate_playoff_odds import (
                        remaining_regular_season_weeks,
                    )
                    _wr = remaining_regular_season_weeks(
                        rows, pws, current_week=_cw)
                except Exception:
                    _wr = None
                out["race"] = playoff_race_reached(_fmt, _wr)
            return out
        out["playoffs_started"] = True
        out["championship_week"] = championship_week_reached(_fmt, pws, _cw)
        rid = str(roster_id)
        champ = _championship_sim_cached(
            ctx, str(platform or "sleeper"), rows) or []
        for crow in champ:
            if str((crow or {}).get("roster_id")) == rid:
                try:
                    out["title_pct"] = float(crow.get("title_pct"))
                except (TypeError, ValueError):
                    out["title_pct"] = None
                break
        _brackets_seen = False
        _info = None
        wb = []
        lb = []
        try:
            from dashboard_services.platform_api import get_bracket
            from utils.standings import bracket_alive_rids
            # espn_account_scope is a @contextmanager generator: the
            # manager it returns is SINGLE-USE and cannot be re-entered.
            # The winners fetch and the losers fetch below each need a
            # FRESH one -- reusing the first manager for the second
            # ``with`` raises AttributeError, which the inner except
            # swallowed, leaving _brackets_seen False and the card
            # bannerless with reason no_bracket even though the winners
            # bracket had loaded (pinned live 2026-12-30 on Revenge of
            # the Picks / Gibbs It To Me, ESPN 1152061929, and on The
            # Gridiron: every ESPN summary with an account_id hit it).
            def _mk_scope():
                if str(platform or "").lower() == "espn" and account_id:
                    from dashboard_services.providers.espn_api import (
                        espn_account_scope,
                    )
                    return espn_account_scope(account_id)
                return nullcontext()

            with _mk_scope():
                wb = get_bracket(
                    str(platform or "sleeper"),
                    str(ctx.get("resolved_league_id") or ctx.get("league_id") or ""),
                    "winners", int(ctx.get("season") or 0),
                ) or []
            alive_set = bracket_alive_rids(wb)
            if alive_set is not None:
                out["alive"] = rid in alive_set
            # Postseason card state: kind/round/bye/placement from the
            # winners + losers brackets, seed from the site's own seed
            # order. The current bracket round comes from the week
            # offset into the playoffs, mapped onto the rounds the
            # brackets actually carry (same mapping as the matchup
            # preview builder).
            try:
                from dashboard_services.platform_api import get_bracket as _gb
                from utils.standings import postseason_card_info
                with _mk_scope():
                    lb = _gb(
                        str(platform or "sleeper"),
                        str(ctx.get("resolved_league_id") or ctx.get("league_id") or ""),
                        "losers", int(ctx.get("season") or 0),
                    ) or []
                _brackets_seen = bool(wb) or bool(lb)
                _rounds = sorted({
                    int(b.get("r")) for b in list(wb) + list(lb)
                    if isinstance(b, dict) and str(b.get("r") or "").isdigit()
                })
                _cur_round = None
                if _rounds and pws:
                    # Shared span resolver (two-week rounds): the old
                    # week-offset mapping named the next round in a
                    # round's second week.
                    try:
                        from dashboard_services.service import (
                            playoff_round_for_week as _prfw,
                        )
                        _ri = _prfw(pws, _rounds, settings,
                                    int(ctx.get("current_week") or 0))
                    except Exception:
                        _ri = None
                    if _ri is not None:
                        _cur_round = _ri["round"]
                    else:
                        # Fail-closed, no clamp (2026-12-30): a week
                        # past the last round span reads the LAST
                        # round (its decided final is where placements
                        # live); a week before the spans leaves the
                        # round unset. The old week-offset clamp
                        # re-read the final round as the CURRENT
                        # round for every later week.
                        try:
                            from dashboard_services.service import (
                                playoff_round_week_spans as _spans_for,
                            )
                            _spans = _spans_for(pws, _rounds, settings)
                            _last_end = max(
                                (span[1] for span in _spans.values()),
                                default=None)
                        except Exception:
                            _last_end = None
                        if (_last_end is not None
                                and int(ctx.get("current_week") or 0)
                                > _last_end):
                            _cur_round = _rounds[-1]
                _info = postseason_card_info(wb, lb, rid, _cur_round)
                if _info:
                    out["postseason_kind"] = _info.get("kind")
                    out["postseason_round"] = _info.get("round")
                    out["postseason_round_label"] = _info.get("round_label")
                    out["postseason_is_bye"] = bool(_info.get("is_bye"))
                    out["postseason_placement"] = _info.get("placement")
                    # One consistent postseason state: the bracket
                    # state above and alive/posture must never be
                    # derived independently. bracket_alive_rids reads
                    # the WINNERS bracket only, so a team alive in
                    # the losers bracket (a toilet-bowl bye, a live
                    # consolation game) read Eliminated while its own
                    # strip said otherwise, and the strip gate then
                    # suppressed the strip itself. The confirmed
                    # bracket state wins: a live state (current match
                    # or bye, no placement) is alive; a confirmed
                    # elimination is out. A final placement leaves
                    # alive to the existing paths (the render treats
                    # placements separately from the eliminated dim).
                    if _info.get("placement"):
                        pass
                    elif _info.get("eliminated"):
                        out["alive"] = False
                    else:
                        out["alive"] = True
                try:
                    from dashboard_services.matchups import league_scores_seed_map
                    from utils.standings_divisions import (
                        div_map_for_ctx, division_records_for_ctx,
                    )
                    _div = div_map_for_ctx(ctx)
                    _smap2 = league_scores_seed_map(
                        ctx.get("rosters"), div_by_rid=_div,
                        div_records=division_records_for_ctx(ctx),
                    ) or {}
                    _seed = _smap2.get(rid)
                    if _seed:
                        out["playoff_seed"] = int(_seed)
                except Exception:
                    pass
            except Exception:
                pass
        except Exception:
            pass
        if _info:
            # Bracket-first (2026-12-30): a confirmed bracket state
            # is a first-class answer even when the sim is cold --
            # the sim only owned title %, which stays None until it
            # warms. The persisted summary therefore carries the
            # banner fields from first paint instead of locking in
            # "no postseason" behind a cold sim.
            out["postseason_unknown"] = False
            out["postseason_unknown_reason"] = None
        elif _sim_cold:
            # Nothing confirmed the postseason at all: started stays
            # unclaimed (the strip gate needs a kind anyway) and the
            # state stays unknown with its reason.
            out["playoffs_started"] = False
            out["postseason_unknown"] = True
            if not _brackets_seen:
                out["postseason_unknown_reason"] = "cold_sim"
            elif out["postseason_unknown_reason"] in (None, "cold_sim"):
                out["postseason_unknown_reason"] = (
                    "no_final" if _bracket_final_unidentified(wb, lb)
                    else "future_only")
        elif _brackets_seen and out["postseason_kind"] is None:
            # Warm sim, brackets read, but no confirmed state for
            # this team: record WHY when the team appears in the
            # brackets at all (a team absent from loaded brackets is
            # a known state and keeps reason None).
            _appears = False
            for _b in list(wb or []) + list(lb or []):
                if not isinstance(_b, dict):
                    continue
                for _side in ("t1", "t2"):
                    if _b.get(_side) is not None \
                            and str(_b.get(_side)) == rid:
                        _appears = True
            if _appears:
                out["postseason_unknown"] = True
                out["postseason_unknown_reason"] = (
                    "no_final" if _bracket_final_unidentified(wb, lb)
                    else "future_only")
        if out["postseason_kind"] is None and not _brackets_seen:
            # The playoffs have started (the sim rows say so) but no
            # bracket could be read at all, so the card fields are
            # undetermined rather than "no postseason" -- the same
            # unknown marker as the cold-sim return above. (A team
            # absent from brackets that DID load is a known state:
            # kind stays None and this does not fire.)
            out["postseason_unknown"] = True
            if not _sim_cold:
                out["postseason_unknown_reason"] = "no_bracket"
        if out["alive"] is None:
            # Deterministic elimination, ahead of the title fallback:
            # once the regular season is complete, the viewer's own
            # final state settles it -- a 0.0 playoff pct on their sim
            # row, or a final seed outside the playoff field, means out.
            # A championship-sim row can be staler than the completed
            # regular-season sim, and its leftover title pct must never
            # resurrect an eliminated team.
            mine = next(
                (r for r in rows
                 if str((r or {}).get("roster_id")) == rid),
                None,
            )
            season_complete = bool(
                (rows and (rows[0] or {}).get("is_complete"))
                or (pws and int(ctx.get("current_week") or 0) >= pws)
            )
            if mine is not None and season_complete:
                try:
                    _ppct = float(mine.get("playoff_pct"))
                except (TypeError, ValueError):
                    _ppct = None
                if _ppct is not None and _ppct <= 0:
                    out["alive"] = False
                else:
                    seed = None
                    _smap = ctx.get("standings_map") or {}
                    _entry = _smap.get(rid)
                    if _entry is None and rid.isdigit():
                        _entry = _smap.get(int(rid))
                    if isinstance(_entry, dict):
                        seed = _entry.get("seed")
                    elif _entry is not None:
                        seed = _entry
                    try:
                        seed = int(seed) if seed is not None else None
                    except (TypeError, ValueError):
                        seed = None
                    pteams = 0
                    for src in ((ctx.get("_league_rules") or {}), settings):
                        try:
                            pteams = int(
                                src.get("playoff_teams")
                                or src.get("playoff_team_count") or 0
                            )
                        except (TypeError, ValueError):
                            pteams = 0
                        if pteams:
                            break
                    if seed and pteams and seed > pteams:
                        out["alive"] = False
        if out["alive"] is None and out["title_pct"] is not None:
            out["alive"] = bool(out["title_pct"] > 0)
        return out
    except Exception:
        logger.debug("playoff_state_for_ctx failed", exc_info=True)
        return out


def alive_count_line(leagues) -> str:
    """'Still alive in X of N leagues' over the leagues whose playoff
    status is actually known, or "" when none is known."""
    known = [
        lg for lg in (leagues or [])
        if isinstance(lg, dict) and lg.get("playoffs_started")
        and lg.get("playoff_alive") is not None
    ]
    if not known:
        return ""
    alive = sum(1 for lg in known if lg.get("playoff_alive"))
    return f"Still alive in {alive} of {len(known)} leagues"


def playoff_picture_counts(leagues, total=None) -> Dict[str, int]:
    """Playoff-picture counts across ALL of the user's leagues.

    Buckets, from the per-league fields the summary attach already
    computes (playoffs_started / playoff_alive):
      in      -- playoffs started and the team is still alive (it is
                 in the playoffs, playing on);
      out     -- playoffs started and the team is eliminated;
      alive   -- summary known, playoffs not started yet, so the run
                 is undecided (still alive, e.g. a league whose
                 playoffs begin next week);
      unknown -- no usable status yet (cold/loading summary, or a
                 started league whose alive flag never landed).
    ``total`` is the portfolio's league count (the Leagues cell);
    leagues not present in ``leagues`` (still loading at first paint)
    count as unknown, so a warm-only subset can never shrink the
    picture to itself (the old "1 of 1" bug: alive_count_line was fed
    only the warm leagues and used the known subset as denominator).
    """
    counts = {"in": 0, "out": 0, "alive": 0, "unknown": 0}
    seen = 0
    for lg in leagues or []:
        if not isinstance(lg, dict):
            continue
        seen += 1
        started = lg.get("playoffs_started")
        alive = lg.get("playoff_alive")
        if started and alive is True:
            counts["in"] += 1
        elif started and alive is False:
            counts["out"] += 1
        elif started is False:
            counts["alive"] += 1
        else:
            counts["unknown"] += 1
    try:
        total_n = int(total) if total is not None else seen
    except (TypeError, ValueError):
        total_n = seen
    if total_n > seen:
        counts["unknown"] += total_n - seen
    counts["total"] = max(total_n, seen)
    counts["decided"] = counts["in"] + counts["out"]
    return counts


def _picture_segments(counts) -> List[str]:
    """The playoff-picture line's segments, in order. Shared shape
    with the client recompute in static/app.js (updatePlayoffPicture);
    the two must stay word-for-word in step."""
    total = counts["total"]
    unknown = counts["unknown"]
    segments = []
    if counts["in"]:
        n = counts["in"]
        if unknown:
            segments.append(
                f"In the playoffs in {n} league" + ("s" if n != 1 else ""))
        else:
            segments.append(f"In the playoffs in {n} of {total} leagues")
    if counts["alive"]:
        segments.append(f"{counts['alive']} still alive")
    if counts["out"]:
        segments.append(f"{counts['out']} eliminated")
    return segments


def playoff_picture_line(leagues, total=None) -> str:
    """The header's playoff-picture line, built from real counts.

    Renders only once at least one league's playoff fate is decided
    (in or out); before that there is no picture to report and the
    line stays empty, as the old line did in the regular season. The
    "of {total}" denominator is used only when every league's status
    is known; while some are still unknown the counts are phrased
    plainly so the line never claims a completeness it does not have.
    Client hydration recomputes the same line from the cards as they
    land (updatePlayoffPicture in static/app.js).
    """
    counts = playoff_picture_counts(leagues, total)
    if not counts["decided"]:
        return ""
    return " · ".join(_picture_segments(counts))


def playoff_stage_for(leagues, total=None) -> Dict[str, object]:
    """The summary card's playoff stage, furthest reached, monotonic:
    regular < race < playoffs < championship.

    Signals are the per-league fields playoff_state_for_ctx already
    computes; no new data. ``title`` counts ALIVE leagues in their
    championship week (the stage-4 lead line). An eliminated-only
    portfolio still reports the playoffs stage (its furthest stage)
    but with title == 0, and the caller keeps it calm: chip at most
    "Playoffs", no championship treatment, no title wording.
    """
    counts = playoff_picture_counts(leagues, total)
    any_race = any_started = False
    title = 0
    for lg in leagues or []:
        if not isinstance(lg, dict):
            continue
        if lg.get("playoffs_started"):
            any_started = True
            if lg.get("championship_week") and lg.get("playoff_alive"):
                title += 1
        elif lg.get("playoff_race"):
            any_race = True
    if title:
        stage = "championship"
    elif any_started:
        stage = "playoffs"
    elif any_race:
        stage = "race"
    else:
        stage = "regular"
    return {"stage": stage, "counts": counts, "title": title}


def playoff_header_line(leagues, total=None) -> str:
    """The header status line for the current stage: the title line
    in championship week (when someone alive is playing for it), the
    playoff-picture line once fates are decided, else "".

    Stage-gated (Kaedon, Dec 16): at the Playoff race stage the ONLY
    escalation is the chip, so this returns "" there even if counts
    exist; the counts line first appears at the Playoffs stage."""
    info = playoff_stage_for(leagues, total)
    if info["stage"] in ("regular", "race"):
        return ""
    counts = info["counts"]
    if info["stage"] == "championship" and info["title"]:
        n = info["title"]
        if counts["unknown"]:
            lead = (f"Playing for the title in {n} league"
                    + ("s" if n != 1 else ""))
        else:
            lead = f"Playing for the title in {n} of {counts['total']} leagues"
        rest = []
        if counts["alive"]:
            rest.append(f"{counts['alive']} still alive")
        if counts["out"]:
            rest.append(f"{counts['out']} eliminated")
        return " · ".join([lead] + rest)
    if not counts["decided"]:
        return ""
    return " · ".join(_picture_segments(counts))


# ── Board grouping ───────────────────────────────────────────────────────────

def group_actions(actions, meta_by_key: Optional[dict] = None) -> List[dict]:
    """Group ranked actions into league groups with global rank numbers.

    ``actions`` arrive priority-ranked (rank_cross_league_actions order);
    ranks are assigned globally in that order, groups keep first-appearance
    order. ``meta_by_key`` maps "platform|league_id" to league header meta
    (record line, odds, posture, proj tag); missing meta degrades to the
    action's own league_name."""
    groups: List[dict] = []
    by_key: Dict[str, dict] = {}
    rank = 0
    for action in actions or []:
        if not isinstance(action, dict) or not action.get("title"):
            continue
        rank += 1
        plat = str(action.get("platform") or "sleeper").lower()
        lid = str(action.get("league_id") or "")
        key = f"{plat}|{lid}"
        group = by_key.get(key)
        if group is None:
            meta = dict((meta_by_key or {}).get(key) or {})
            group = {
                "key": key,
                "platform": plat,
                "league_id": lid,
                "season": action.get("season"),
                "league_name": meta.get("league_name") or action.get("league_name") or lid,
                "meta": meta,
                "moves": [],
            }
            by_key[key] = group
            groups.append(group)
        move = dict(action)
        move["rank"] = rank
        move["move_key"] = move_key(action)
        group["moves"].append(move)
    return groups


# ── Done-state verification ──────────────────────────────────────────────────

def verify_done(action: dict, roster: Optional[dict]) -> Dict[str, object]:
    """Decide whether a Done claim can be Verified from a roster read-back.

    ``roster`` is the viewer's current roster row from the (cached) league
    context: players / starters / reserve pid lists. Only checks with an
    actual read-back verify; everything else returns an honest marked
    reason. Never claims verified without the check passing."""
    plat = _PLAT_LABELS.get(str((action or {}).get("platform") or "sleeper").lower(),
                            "the platform")
    spec = (action or {}).get("verify") or {}
    vtype = str(spec.get("type") or "")
    if roster is None:
        return {"verified": False, "label": "League data unavailable for read-back"}
    players = {str(p) for p in (roster.get("players") or []) if p}
    starters = {str(p) for p in (roster.get("starters") or []) if p}
    reserve = {str(p) for p in (roster.get("reserve") or []) if p}
    if vtype == "swap":
        in_pid = str(spec.get("in") or "")
        out_pid = str(spec.get("out") or "")
        if in_pid and in_pid in starters and (not out_pid or out_pid not in starters):
            return {"verified": True, "label": f"Lineup set in {plat}"}
        return {"verified": False, "label": "Read-back does not show the swap yet"}
    if vtype == "ir":
        pid = str(spec.get("pid") or "")
        if pid and pid in reserve:
            return {"verified": True, "label": f"IR slot set in {plat}"}
        return {"verified": False, "label": "Read-back does not show the IR move yet"}
    if vtype == "activate":
        pid = str(spec.get("pid") or "")
        if pid and pid in players and pid not in reserve:
            return {"verified": True, "label": f"Player active in {plat}"}
        return {"verified": False, "label": "Read-back does not show the activation yet"}
    if vtype == "drop":
        pid = str(spec.get("pid") or "")
        if pid and pid not in players:
            return {"verified": True, "label": f"Player dropped in {plat}"}
        return {"verified": False, "label": "Read-back still shows the player rostered"}
    if vtype == "claim":
        return {"verified": False, "label": "Claims have not processed yet"}
    return {"verified": False, "label": "No read-back available for this move"}


# ── Done store ───────────────────────────────────────────────────────────────

_DONE_TABLE_READY = False


def _ensure_done_table() -> bool:
    global _DONE_TABLE_READY
    if _DONE_TABLE_READY:
        return True
    try:
        with get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS portfolio_move_states (
                    user_key     TEXT NOT NULL,
                    platform     TEXT NOT NULL,
                    league_id    TEXT NOT NULL,
                    season       INTEGER NOT NULL,
                    week         INTEGER NOT NULL,
                    move_key     TEXT NOT NULL,
                    verified     BOOLEAN NOT NULL DEFAULT FALSE,
                    verify_label TEXT NOT NULL DEFAULT '',
                    done_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (user_key, platform, league_id, season, week, move_key)
                )
                """
            )
            conn.commit()
        _DONE_TABLE_READY = True
    except Exception:
        logger.debug("portfolio_board: done table init failed", exc_info=True)
    return _DONE_TABLE_READY


def load_done_states(user_key: str, season: int, week: int) -> Dict[tuple, dict]:
    """{(platform, league_id, move_key): {verified, label, done_at}} for a week."""
    if not user_key or not _ensure_done_table():
        return {}
    try:
        with get_conn() as conn:
            rows = conn.execute(
                """
                SELECT platform, league_id, move_key, verified, verify_label, done_at
                FROM portfolio_move_states
                WHERE user_key = %s AND season = %s AND week = %s
                """,
                (str(user_key), int(season), int(week)),
            ).fetchall()
    except Exception:
        logger.debug("portfolio_board: done load failed", exc_info=True)
        return {}
    out: Dict[tuple, dict] = {}
    for row in rows or []:
        d = row if isinstance(row, dict) else {
            "platform": row[0], "league_id": row[1], "move_key": row[2],
            "verified": row[3], "verify_label": row[4], "done_at": row[5],
        }
        done_at = d.get("done_at")
        out[(str(d["platform"]), str(d["league_id"]), str(d["move_key"]))] = {
            "verified": bool(d.get("verified")),
            "label": str(d.get("verify_label") or ""),
            "done_at": done_at.isoformat() if hasattr(done_at, "isoformat") else str(done_at or ""),
        }
    return out


def set_done(user_key: str, platform: str, league_id: str, season: int,
             week: int, key: str, verified: bool, label: str) -> bool:
    if not user_key or not _ensure_done_table():
        return False
    try:
        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO portfolio_move_states
                    (user_key, platform, league_id, season, week, move_key,
                     verified, verify_label, done_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (user_key, platform, league_id, season, week, move_key)
                DO UPDATE SET verified = EXCLUDED.verified,
                              verify_label = EXCLUDED.verify_label,
                              done_at = NOW()
                """,
                (str(user_key), str(platform).lower(), str(league_id),
                 int(season), int(week), str(key), bool(verified), str(label or "")),
            )
            conn.commit()
        return True
    except Exception:
        logger.debug("portfolio_board: set_done failed", exc_info=True)
        return False


def clear_done(user_key: str, platform: str, league_id: str, season: int,
               week: int, key: str) -> bool:
    if not user_key or not _ensure_done_table():
        return False
    try:
        with get_conn() as conn:
            conn.execute(
                """
                DELETE FROM portfolio_move_states
                WHERE user_key = %s AND platform = %s AND league_id = %s
                  AND season = %s AND week = %s AND move_key = %s
                """,
                (str(user_key), str(platform).lower(), str(league_id),
                 int(season), int(week), str(key)),
            )
            conn.commit()
        return True
    except Exception:
        logger.debug("portfolio_board: clear_done failed", exc_info=True)
        return False


# ── Playoff odds for one league (cache-only) ─────────────────────────────────

def odds_for_ctx(ctx: dict, platform: str, roster_id) -> Dict[str, object]:
    """{pct, delta} for the viewer's roster from the sim cache.

    block=False throughout: a cold sim backgrounds and this returns Nones,
    so a card or board header simply shows odds on a later load (the
    Front Office report's convention). ``delta`` is points of movement vs
    the most recent earlier daily snapshot in playoff_odds_daily."""
    out: Dict[str, object] = {"pct": None, "delta": None}
    if not ctx or roster_id in (None, ""):
        return out
    try:
        from app import _playoff_sim_cached
        rows = _playoff_sim_cached(ctx, str(platform or "sleeper"), block=False) or []
    except Exception:
        return out
    mine = None
    for row in rows:
        if str(row.get("roster_id")) == str(roster_id):
            mine = row
            break
    if not mine or mine.get("playoff_pct") is None:
        return out
    try:
        out["pct"] = round(float(mine["playoff_pct"]), 1)
    except (TypeError, ValueError):
        return out
    try:
        from dashboard_services.playoff_odds_history import record_daily_and_movement
        movement = record_daily_and_movement(
            str(ctx.get("league_id") or ""), int(ctx.get("season") or 0),
            rows, write=False,
        ) or {}
        d = movement.get(str(roster_id))
        if d is not None:
            out["delta"] = round(float(d), 1)
    except Exception:
        pass
    return out


# ── Board snapshots + self-grading ───────────────────────────────────────────

_SNAP_TABLE_READY = False


def _ensure_snap_tables() -> bool:
    global _SNAP_TABLE_READY
    if _SNAP_TABLE_READY:
        return True
    try:
        with get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS portfolio_board_snapshots (
                    user_key   TEXT NOT NULL,
                    season     INTEGER NOT NULL,
                    week       INTEGER NOT NULL,
                    payload    TEXT NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (user_key, season, week)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS portfolio_board_grades (
                    user_key     TEXT NOT NULL,
                    season       INTEGER NOT NULL,
                    week         INTEGER NOT NULL,
                    followed     INTEGER NOT NULL,
                    total        INTEGER NOT NULL,
                    delta_pts    DECIMAL(6,1),
                    skipped_cost DECIMAL(6,1),
                    graded_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (user_key, season, week)
                )
                """
            )
            conn.commit()
        _SNAP_TABLE_READY = True
    except Exception:
        logger.debug("portfolio_board: snapshot table init failed", exc_info=True)
    return _SNAP_TABLE_READY


def save_board_snapshot(user_key: str, season: int, week: int,
                        groups: List[dict]) -> bool:
    """Persist the served board (move keys + verify specs) for later grading.

    Only what grading needs is stored: per move, its scope, key, kind and
    verify spec. Done/dismissed state is read from the stores at grade time."""
    if not user_key or not _ensure_snap_tables():
        return False
    moves = []
    for group in groups or []:
        for move in group.get("moves") or []:
            moves.append({
                "platform": group.get("platform") or move.get("platform") or "sleeper",
                "league_id": group.get("league_id") or move.get("league_id") or "",
                "move_key": move.get("move_key") or move_key(move),
                "kind": move.get("kind") or "",
                "verify": move.get("verify") or {},
                "roster_id": (group.get("meta") or {}).get("roster_id") or "",
            })
    if not moves:
        return False
    try:
        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO portfolio_board_snapshots (user_key, season, week, payload, updated_at)
                VALUES (%s, %s, %s, %s, NOW())
                ON CONFLICT (user_key, season, week)
                DO UPDATE SET payload = EXCLUDED.payload, updated_at = NOW()
                """,
                (str(user_key), int(season), int(week), json.dumps({"moves": moves})),
            )
            conn.commit()
        return True
    except Exception:
        logger.debug("portfolio_board: snapshot save failed", exc_info=True)
        return False


def _load_snapshot(user_key: str, season: int, week: int) -> Optional[dict]:
    if not _ensure_snap_tables():
        return None
    try:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT payload FROM portfolio_board_snapshots "
                "WHERE user_key = %s AND season = %s AND week = %s",
                (str(user_key), int(season), int(week)),
            ).fetchone()
    except Exception:
        return None
    if not row:
        return None
    payload = row["payload"] if isinstance(row, dict) else row[0]
    try:
        return json.loads(payload) if isinstance(payload, str) else payload
    except (TypeError, ValueError):
        return None


def grade_snapshot_moves(moves: List[dict], done_keys: set,
                         points_by_scope: Dict[tuple, dict]) -> Optional[dict]:
    """Pure grading core. ``points_by_scope`` maps (platform, league_id) to
    the viewer's provider matchup row ``players_points`` (league scoring).

    Only swap moves grade: delta = actual(in) - actual(out). Followed swaps
    sum into ``delta_pts`` (what following the board was worth vs leaving
    the lineup as it was); skipped swaps with a positive delta sum into
    ``skipped_cost``. Returns None when nothing on the board is gradeable,
    so an ungradeable week never renders a fabricated grade."""
    followed = 0
    gradeable = 0
    delta_pts = 0.0
    skipped_cost = 0.0
    for move in moves or []:
        key = (str(move.get("platform") or "sleeper"),
               str(move.get("league_id") or ""), str(move.get("move_key") or ""))
        is_done = key in done_keys
        if is_done:
            followed += 1
        spec = move.get("verify") or {}
        if str(spec.get("type") or "") != "swap":
            continue
        points = points_by_scope.get((key[0], key[1])) or {}
        in_pid, out_pid = str(spec.get("in") or ""), str(spec.get("out") or "")
        if in_pid not in points or out_pid not in points:
            continue
        try:
            delta = float(points[in_pid]) - float(points[out_pid])
        except (TypeError, ValueError):
            continue
        gradeable += 1
        if is_done:
            delta_pts += delta
        elif delta > 0:
            skipped_cost += delta
    if not gradeable:
        return None
    return {
        "followed": followed,
        "total": len(moves or []),
        "delta_pts": round(delta_pts, 1),
        "skipped_cost": round(skipped_cost, 1),
        "gradeable": gradeable,
    }


def grade_board_week(user_key: str, season: int, week: int,
                     points_loader=None) -> Optional[dict]:
    """Grade one snapshotted board week; persist and return the grade.

    ``points_loader(platform, league_id, season, week, roster_id)`` must
    return the viewer's matchup-row players_points (or None). Defaults to
    the provider matchup fetch start_sit_tracking grades from."""
    if not user_key or not _ensure_snap_tables():
        return None
    existing = load_board_grade(user_key, season, week)
    if existing:
        return existing
    snap = _load_snapshot(user_key, season, week)
    if not snap:
        return None
    moves = snap.get("moves") or []
    if not moves:
        return None
    if points_loader is None:
        def points_loader(platform, league_id, season_, week_, roster_id):
            try:
                from dashboard_services.platform_api import get_matchups
                rows = get_matchups(platform, league_id, int(week_), int(season_)) or []
            except Exception:
                return None
            for row in rows:
                if str(row.get("roster_id")) == str(roster_id):
                    return row.get("players_points") or {}
            return None
    scopes = {(str(m.get("platform") or "sleeper"), str(m.get("league_id") or ""))
              for m in moves if (m.get("verify") or {}).get("type") == "swap"}
    points_by_scope: Dict[tuple, dict] = {}
    roster_by_scope = {}
    for m in moves:
        roster_by_scope[(str(m.get("platform") or "sleeper"),
                         str(m.get("league_id") or ""))] = m.get("roster_id") or ""
    for scope in scopes:
        pts = points_loader(scope[0], scope[1], season, week, roster_by_scope.get(scope, ""))
        if pts is not None:
            points_by_scope[scope] = {str(k): v for k, v in pts.items()}
    done = load_done_states(user_key, season, week)
    done_keys = set(done.keys())
    grade = grade_snapshot_moves(moves, done_keys, points_by_scope)
    if grade is None:
        return None
    grade["week"] = int(week)
    try:
        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO portfolio_board_grades
                    (user_key, season, week, followed, total, delta_pts, skipped_cost, graded_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (user_key, season, week) DO NOTHING
                """,
                (str(user_key), int(season), int(week), grade["followed"],
                 grade["total"], grade["delta_pts"], grade["skipped_cost"]),
            )
            conn.commit()
    except Exception:
        logger.debug("portfolio_board: grade save failed", exc_info=True)
    return grade


def load_board_grade(user_key: str, season: int, week: int) -> Optional[dict]:
    if not user_key or not _ensure_snap_tables():
        return None
    try:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT followed, total, delta_pts, skipped_cost "
                "FROM portfolio_board_grades "
                "WHERE user_key = %s AND season = %s AND week = %s",
                (str(user_key), int(season), int(week)),
            ).fetchone()
    except Exception:
        return None
    if not row:
        return None
    d = row if isinstance(row, dict) else {
        "followed": row[0], "total": row[1], "delta_pts": row[2], "skipped_cost": row[3],
    }
    return {
        "week": int(week),
        "followed": int(d["followed"] or 0),
        "total": int(d["total"] or 0),
        "delta_pts": float(d["delta_pts"]) if d["delta_pts"] is not None else None,
        "skipped_cost": float(d["skipped_cost"]) if d["skipped_cost"] is not None else None,
    }


def grade_line(grade: Optional[dict]) -> str:
    """The board's self-grade footer line, or "" when there is no grade."""
    if not grade:
        return ""
    week = grade.get("week")
    line = (f"Week {week} board: you followed {grade.get('followed', 0)} of "
            f"{grade.get('total', 0)} moves")
    delta = grade.get("delta_pts")
    if delta is not None:
        line += f" · worth {delta:+.1f} pts vs leaving the lineups as they were."
    else:
        line += "."
    skipped = grade.get("skipped_cost")
    if skipped:
        line += f" The moves you skipped cost {skipped:.1f}."
    return line
