"""Compact /api/league-players payload for the Draft Cheat Sheet.

The full league-players blob is shared with Rankings and the Draft Room and
carries dynasty-size values, provenance, actuals, picks, and K/DEF. The cheat
sheet only ranks QB/RB/WR/TE by VOR and paints a handful of columns, so this
view drops everything else. Replacement level is computed in the browser from
every skill player with a value, so 0-value and non-skill rows are safe to omit.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional


SKILL_POSITIONS = {"QB", "RB", "WR", "TE"}
VALUE_KEYS = ("redraft_value_1qb", "redraft_value_sf", "value", "sf_value")
ADP_AXES = ("avg_pick", "sf_avg_pick", "redraft_avg_pick", "sf_redraft_avg_pick")
PLAYER_KEYS = (
    "id",
    "name",
    "position",
    "age",
    "value",
    "sf_value",
    "redraft_value_1qb",
    "redraft_value_sf",
    "avg_pick",
    "sf_avg_pick",
    "redraft_avg_pick",
    "sf_redraft_avg_pick",
    "proj_ppg",
    "proj_ppg_by",
    "projection",
    "projected_offense_rank",
    "market_vs_adp",
    "market_expected_adp",
    "market_confidence",
    "market_confidence_label",
    "market_basis",
    "historical",
    "adp_by_source",
)


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _has_board_value(player: Mapping[str, Any]) -> bool:
    return any(_num(player.get(key)) > 0 for key in VALUE_KEYS)


def _slim_adp_by_source(by_source: Any) -> Optional[dict]:
    if not isinstance(by_source, Mapping):
        return None
    out = {}
    for source, block in by_source.items():
        if not isinstance(block, Mapping):
            continue
        slim_block = {
            axis: block[axis]
            for axis in ADP_AXES
            if block.get(axis) is not None
        }
        if slim_block:
            out[str(source)] = slim_block
    return out or None


def _market_vs_adp_of(player: Mapping[str, Any], *, is_superflex: bool) -> Any:
    if is_superflex:
        if player.get("sf_market_vs_adp") is not None:
            return player.get("sf_market_vs_adp")
    elif player.get("market_vs_adp_1qb") is not None:
        return player.get("market_vs_adp_1qb")
    return player.get("market_vs_adp")


def _slim_proj_ppg_by(by_variant: Any) -> Optional[dict]:
    """Keep scoring-variant PPG so the sheet can retarget PPR / TEP / 6-pt TD
    without waiting on a projection overlay rebuild."""
    if not isinstance(by_variant, Mapping):
        return None
    out = {}
    for key, value in by_variant.items():
        try:
            num = float(value)
        except (TypeError, ValueError):
            continue
        if num:
            out[str(key)] = num
    return out or None


def _slim_projection(projection: Any) -> Optional[dict]:
    """Keep the canonical PPG stamp plus the variant it was scored for."""
    if not isinstance(projection, Mapping):
        return None
    compact = {
        key: projection[key]
        for key in ("ppg", "unit", "projection_type", "scoring_variant")
        if projection.get(key) is not None
    }
    if compact.get("ppg") is None:
        return None
    return compact


def _br_tag_for(player: Mapping[str, Any]) -> Optional[dict]:
    """The player's live BR tag (Buy / Fade / Upside Shot), or None.

    Display only: the tag is read here, at payload slimming, and is
    never fed back into value, VOR, or rank computation anywhere.
    Fails open to None so the tag layer can never break the board.
    """
    try:
        from dashboard_services.br_tags import get_live_tag
        return get_live_tag(player.get("id"))
    except Exception:
        return None


def slim_board_player(player: Mapping[str, Any], *, is_superflex: bool) -> Optional[dict]:
    """One cheat-sheet row, or None when the player cannot appear on the board."""
    pos = str(player.get("position") or "").upper()
    if pos not in SKILL_POSITIONS or not _has_board_value(player):
        return None
    row = {}
    for key in PLAYER_KEYS:
        if key == "adp_by_source":
            by_source = _slim_adp_by_source(player.get("adp_by_source"))
            if by_source:
                row[key] = by_source
            continue
        if key == "market_vs_adp":
            value = _market_vs_adp_of(player, is_superflex=is_superflex)
        elif key == "historical":
            value = player.get("historical")
            if not isinstance(value, Mapping) or not value:
                continue
            value = dict(value)
        elif key == "projection":
            value = _slim_projection(player.get("projection"))
        elif key == "proj_ppg_by":
            value = _slim_proj_ppg_by(player.get("proj_ppg_by"))
        else:
            value = player.get(key)
        if value is not None:
            row[key] = value
    if player.get("id") is not None:
        row["id"] = player.get("id")
    row["position"] = pos
    tag = _br_tag_for(player)
    if tag is not None:
        row["br_tag"] = tag
    return row


def slim_board_payload(payload: Mapping[str, Any], *, is_superflex: bool) -> dict:
    """Return a cheat-sheet-sized copy. Does not mutate ``payload``."""
    players = []
    for player in payload.get("players") or []:
        if not isinstance(player, Mapping):
            continue
        row = slim_board_player(player, is_superflex=is_superflex)
        if row is not None:
            players.append(row)
    out = {"players": players}
    try:
        from dashboard_services.br_tags import live_edition_stamp
        stamp = live_edition_stamp()
    except Exception:
        stamp = None
    if stamp is not None:
        out["br_tag_edition"] = stamp
    options = payload.get("adp_source_options")
    if options:
        out["adp_source_options"] = options
    out["market_vs_adp_available"] = any(
        player.get("market_vs_adp") is not None for player in players
    )
    out["historical_available"] = payload.get("historical_available") is True
    return out


# ── Trade calculator view ──────────────────────────────────────────────────
# The trade calculator needs ~500 players (QB/RB/WR/TE + PICKs) with the value
# fields it actually reads, plus the per-player metadata it currently fetches
# via two extra round-trips (/api/player-deltas, /api/player-indicators).
# Folding those into this payload drops the calc from 3 requests to 1.

TRADE_PLAYER_KEYS = (
    "id",
    "name",
    "team",
    "position",
    "age",
    "value",
    "sf_value",
    "value_8",
    "value_12",
    "value_14",
    "sf_value_8",
    "sf_value_12",
    "sf_value_14",
    "redraft_value_1qb",
    "redraft_value_sf",
    "redraft_value_8",
    "redraft_value_12",
    "redraft_value_14",
    "redraft_sf_value_8",
    "redraft_sf_value_12",
    "redraft_sf_value_14",
    "pos_rank_label",
    "sf_pos_rank_label",
    "is_rookie",
    "search_name",
    "espnHeadshot",
)

TRADE_POSITIONS = {"QB", "RB", "WR", "TE", "PICK"}


def slim_trade_player(player: Mapping[str, Any]) -> Optional[dict]:
    """One trade-calculator row, or None when the player is not tradeable."""
    pos = str(player.get("position") or "").upper()
    if pos not in TRADE_POSITIONS:
        return None
    row = {}
    for key in TRADE_PLAYER_KEYS:
        value = player.get(key)
        if value is not None:
            row[key] = value
    row["position"] = pos
    return row


def slim_trade_payload(
    payload: Mapping[str, Any],
    *,
    delta_map: Optional[Mapping[str, float]] = None,
    indicator_sets: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Return a trade-calculator-sized copy. Does not mutate ``payload``.

    ``delta_map`` is player_id -> 7-day delta; ``indicator_sets`` has
    breakouts/elites/prospects id lists. Both are folded in per-player so the
    client needs no extra round-trips.
    """
    delta_map = delta_map or {}
    indicator_sets = indicator_sets or {}
    breakouts = set(str(x) for x in (indicator_sets.get("breakouts") or []))
    elites = set(str(x) for x in (indicator_sets.get("elites") or []))
    prospects = set(str(x) for x in (indicator_sets.get("prospects") or []))

    players = []
    for player in payload.get("players") or []:
        if not isinstance(player, Mapping):
            continue
        row = slim_trade_player(player)
        if row is None:
            continue
        pid = str(row.get("id") or "")
        if pid and pid in delta_map:
            try:
                row["delta_7d"] = float(delta_map[pid])
            except (TypeError, ValueError):
                pass
        if pid in breakouts:
            row["is_breakout"] = True
        if pid in elites:
            row["is_elite"] = True
        if pid in prospects:
            row["is_prospect"] = True
        players.append(row)

    out = {"players": players}
    if payload.get("tier_thresholds") is not None:
        out["tier_thresholds"] = payload["tier_thresholds"]
    if payload.get("tier_thresholds_redraft") is not None:
        out["tier_thresholds_redraft"] = payload["tier_thresholds_redraft"]
    return out


# ── Nav-search view ───────────────────────────────────────────────────────────
# The nav player search needs only a few fields per player (id, name,
# position, team, headshot, plus search_name and value so the shared
# brNameMatch matcher can normalize and rank) and skips picks. Still far
# smaller than the trade view. proj_ppg rides along so the mobile search
# empty state can order its "Top players" suggestions; it is stamped on
# base payload rows by the payload builder (Sleeper season projections),
# before the search view short-circuits ahead of the scoring overlays.
SEARCH_PLAYER_KEYS = ("id", "name", "position", "team", "espnHeadshot", "search_name", "value", "proj_ppg")


def slim_search_player(player: Mapping[str, Any]) -> Optional[dict]:
    """One nav-search row, or None when the player is a pick."""
    pos = str(player.get("position") or "").upper()
    pid = str(player.get("id") or "")
    if pos == "PICK" or pid.startswith("pick_"):
        return None
    row = {}
    for key in SEARCH_PLAYER_KEYS:
        value = player.get(key)
        if value is not None:
            row[key] = value
    row["position"] = pos
    return row


def slim_search_payload(payload: Mapping[str, Any]) -> dict:
    """Return a nav-search-sized copy. Does not mutate ``payload``."""
    players = []
    for player in payload.get("players") or []:
        if not isinstance(player, Mapping):
            continue
        row = slim_search_player(player)
        if row is not None:
            players.append(row)
    return {"players": players}


# ── Rankings view ─────────────────────────────────────────────────────────
# The Player Rankings board (static/rankings.js) maps every payload row
# through a fixed whitelist and discards the rest, so the full view ships
# ~2.3MB of per-player JSON the page parses and immediately throws away
# (historical, projection, VORP columns, calibration provenance). This
# view keeps exactly the fields that whitelist reads, for every row
# (the board filters positions client-side, rookies included), and keeps
# the top-level blocks (tier thresholds, ADP source metadata) intact.
# Measured on the 2026-10-30 production payload: players 4.31MB -> 1.95MB.
RANKINGS_PLAYER_KEYS = (
    "id", "name", "full_name", "team", "position", "bDay", "espnHeadshot",
    "age",
    "value", "value_8", "value_12", "value_14",
    "sf_value", "sf_value_8", "sf_value_12", "sf_value_14",
    "redraft_value_1qb", "redraft_value_sf",
    "redraft_value_8", "redraft_value_12", "redraft_value_14",
    "redraft_sf_value_8", "redraft_sf_value_12", "redraft_sf_value_14",
    "avg_pick", "sf_avg_pick", "redraft_avg_pick", "sf_redraft_avg_pick",
    "rookie_avg_pick", "sf_rookie_avg_pick",
    "adp_by_source",
    "sf_rank_change_7d", "rank_change_7d",
    "pos_rank_label", "sf_pos_rank_label", "pos_rank", "sf_pos_rank",
    "search_name", "is_rookie", "years_exp",
    "ppg", "total_pts", "ppg_raw", "total_pts_raw",
    "ppg_rank", "total_pts_rank", "ppg_ovr_rank", "total_pts_ovr_rank",
    "ppg_season",
    "ros_ppg", "ros_total", "ros_games", "ros_sched_rank", "ros_pos_rank",
    "ros_score", "ros_weekly",
    "ros_stretch_ppg", "ros_stretch_total", "ros_stretch_games",
    "ros_stretch_pos_rank", "ros_stretch_weekly",
    "ros_playoff_ppg", "ros_playoff_total", "ros_playoff_games",
    "ros_playoff_pos_rank", "ros_playoff_weekly",
)


def slim_rankings_player(player: Mapping[str, Any]) -> dict:
    """One rankings row: only the fields the board's whitelist reads."""
    row = {}
    for key in RANKINGS_PLAYER_KEYS:
        value = player.get(key)
        if value is not None:
            row[key] = value
    return row


def slim_rankings_payload(payload: Mapping[str, Any]) -> dict:
    """Return a rankings-sized copy. Does not mutate ``payload``."""
    out = dict(payload)
    players = []
    for player in payload.get("players") or []:
        if not isinstance(player, Mapping):
            continue
        players.append(slim_rankings_player(player))
    out["players"] = players
    return out


# ── Draft Room view ───────────────────────────────────────────────────────────
# The Draft Room (static/draft_room.js + draft_board_core.js) used to fetch
# the FULL league-players view with cache:'no-store': the dynasty-size blob
# (provenance, actuals, pick assets, every ROS slice) parsed on every draft
# open and every setup change, with no ETag reuse. This view keeps exactly
# the fields those two files read from a player row -- value axes for every
# league size, every ADP axis plus the per-source map, projection variants,
# market-vs-ADP in all three formats, and the draft-only context fields
# (bye week, injury, prospect/breakout stamps) -- for EVERY row, K/DEF and
# picks included: the room filters positions and pool membership itself, so
# dropping rows server-side would change its behavior. Top-level blocks
# (tier thresholds, ADP source metadata, forward ADP) pass through intact,
# mirroring the rankings view.
DRAFT_PLAYER_KEYS = (
    "id", "name", "full_name", "team", "position", "bDay", "espnHeadshot",
    "age", "years_exp", "bye_week", "injury",
    "value", "value_8", "value_12", "value_14",
    "sf_value", "sf_value_8", "sf_value_12", "sf_value_14",
    "redraft_value_1qb", "redraft_value_sf",
    "redraft_value_8", "redraft_value_12", "redraft_value_14",
    "redraft_sf_value_8", "redraft_sf_value_12", "redraft_sf_value_14",
    "avg_pick", "sf_avg_pick", "redraft_avg_pick", "sf_redraft_avg_pick",
    "rookie_avg_pick", "sf_rookie_avg_pick",
    "adp_n", "sf_adp_n", "rookie_adp_n",
    "adp_by_source",
    "proj_ppg", "proj_ppg_by", "projection", "projected_offense_rank",
    "market_vs_adp", "market_vs_adp_1qb", "sf_market_vs_adp",
    "market_expected_adp", "market_confidence", "market_confidence_label",
    "market_basis",
    "historical", "prospect_score", "prospect_tier", "breakout_score",
    "projected_role",
    "rank_change_7d", "sf_rank_change_7d",
    "pos_rank_label", "sf_pos_rank_label", "pos_rank", "sf_pos_rank",
    "search_name", "is_rookie",
    "ppg", "total_pts", "ppg_raw", "total_pts_raw",
    "ppg_rank", "total_pts_rank", "ppg_ovr_rank", "total_pts_ovr_rank",
    "ppg_season",
    "ros_ppg", "ros_total", "ros_games", "ros_sched_rank", "ros_pos_rank",
    "ros_score", "ros_weekly",
    "ros_stretch_ppg", "ros_stretch_total", "ros_stretch_games",
    "ros_stretch_pos_rank", "ros_stretch_weekly",
    "ros_playoff_ppg", "ros_playoff_total", "ros_playoff_games",
    "ros_playoff_pos_rank", "ros_playoff_weekly",
)


def slim_draft_player(player: Mapping[str, Any]) -> dict:
    """One Draft Room row: only the fields the room's code reads."""
    row = {}
    for key in DRAFT_PLAYER_KEYS:
        value = player.get(key)
        if value is not None:
            row[key] = value
    tag = _br_tag_for(player)
    if tag is not None:
        row["br_tag"] = tag
    return row


def slim_draft_payload(payload: Mapping[str, Any]) -> dict:
    """Return a Draft-Room-sized copy. Does not mutate ``payload``."""
    out = dict(payload)
    players = []
    for player in payload.get("players") or []:
        if not isinstance(player, Mapping):
            continue
        players.append(slim_draft_player(player))
    out["players"] = players
    return out
