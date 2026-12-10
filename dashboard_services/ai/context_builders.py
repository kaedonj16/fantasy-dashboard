from __future__ import annotations

from typing import Any

from utils.all_play import all_play_analysis
from utils.coerce import safe_float as _safe_float
from utils.coerce import safe_int as _safe_int

# Core fantasy positions used for scarcity analysis
_SCARCITY_POSITIONS = {"QB", "RB", "WR", "TE"}


def _ctx_is_sf(ctx: dict) -> bool:
    """Return True if the league context indicates a SuperFlex format."""
    from utils.lineup_slots import is_superflex_lineup
    rp = ctx.get("roster_positions") or []
    if isinstance(rp, list):
        return is_superflex_lineup(rp)
    return False


def _standings_map_lookup(standings_map: dict, roster_id) -> Any:
    """Look up a standings_map entry tolerating int/str key mismatch."""
    if not standings_map:
        return None
    rid_str = str(roster_id)
    if rid_str in standings_map:
        return standings_map[rid_str]
    if rid_str.isdigit():
        rid_int = int(rid_str)
        if rid_int in standings_map:
            return standings_map[rid_int]
    return standings_map.get(roster_id)


def _standing_dict(standings_map: dict, roster_id) -> dict:
    """Production ``standings_map`` is ``{roster_id: seed:int}``.

    Some fixtures still pass a dict of record fields; tolerate both so callers
    can safely ``.get`` without crashing on seed ints.
    """
    val = _standings_map_lookup(standings_map, roster_id)
    return val if isinstance(val, dict) else {}


def _record_win_pct(wins: float, losses: float, ties: float) -> float:
    """Win percentage with ties counting half a win: (W + 0.5T) / (W+L+T).

    The old denominators in this module used W+L only, so a tied team was
    scored as if the tie were a loss (5-1-1 read .714 instead of .786).
    """
    games = (wins or 0) + (losses or 0) + (ties or 0)
    if games <= 0:
        return 0.0
    return ((wins or 0) + 0.5 * (ties or 0)) / games


def _ppg_games(wins: float, losses: float, ties: float, *,
               median_match: bool = False,
               weeks_played: float | None = None) -> float:
    """Actual games a team's PF was scored over, for a PPG denominator.

    PF accumulates once per week, but the record counts results: in a
    median league (Sleeper ``league_average_match``) each week produces TWO
    record results (head-to-head + median game), so dividing PF by W+L+T
    halves PPG. Prefer a counted ``weeks_played`` when the caller has the
    weekly scores; otherwise derive weeks from the record, halving the
    record-game count in median leagues.
    """
    if weeks_played:
        return float(weeks_played)
    games = (wins or 0) + (losses or 0) + (ties or 0)
    if median_match and games > 0:
        return games / 2.0
    return float(games)


def _roster_map_owner(roster_map: dict, roster_id) -> Any:
    if not roster_map:
        return None
    rid_str = str(roster_id)
    if rid_str in roster_map:
        return roster_map[rid_str]
    if rid_str.isdigit():
        rid_int = int(rid_str)
        if rid_int in roster_map:
            return roster_map[rid_int]
    return roster_map.get(roster_id)


def _parse_record_games(record) -> int:
    """Games played (W+L+T) implied by a "W-L" / "W-L-T" record string."""
    parts = str(record or "").replace("–", "-").split("-")
    total = 0
    seen = False
    for part in parts[:3]:
        part = part.strip()
        if not part:
            continue
        try:
            total += int(float(part))
            seen = True
        except (TypeError, ValueError):
            return 0
    return total if seen else 0


def _record_candidates(ctx: dict, roster_id: str, roster: dict | None = None) -> list:
    """Whole-record candidates from every snapshot a ctx carries.

    Each candidate is ``{record, pf, pa, games, source}`` taken ENTIRELY
    from one source (standings_map entry, team_stats row, or the
    roster's own settings). Iteration 5: surfaces used to mix fields
    per-field (a stale standings_map's wins with fresher settings'
    losses), and different page ctxs carry snapshots of different
    weeks, so one league showed 5-6, 6-6 and 7-6 in a single visit.
    Callers pick the candidate with the most games played: the
    freshest snapshot wins whole, never a blend.
    """
    cands: list = []

    def _fmt(w, l, t):
        return f"{w}-{l}" + (f"-{t}" if t else "")

    standing = _standing_dict(ctx.get("standings_map") or {}, roster_id)
    if standing:
        record = (
            standing.get("record")
            or standing.get("display_record")
            or standing.get("Record")
            or ""
        )
        w = _safe_int(standing.get("wins"))
        l = _safe_int(standing.get("losses"))
        t = _safe_int(standing.get("ties"))
        if not record and (standing.get("wins") is not None or standing.get("losses") is not None):
            record = _fmt(w, l, t)
        games = (w + l + t) or _parse_record_games(record)
        pf = _safe_float(standing.get("PF") if standing.get("PF") is not None else standing.get("pf"))
        pa = _safe_float(standing.get("PA") if standing.get("PA") is not None else standing.get("pa"))
        # Key presence counts too: a genuine 0-0 record (season not
        # started) is still a record, not an absence of one.
        if record or games or pf or pa or standing.get("wins") is not None \
                or standing.get("losses") is not None:
            cands.append({"record": str(record or ""), "pf": float(pf or 0.0),
                          "pa": float(pa or 0.0), "games": int(games),
                          "source": "standings_map"})

    owner = _roster_map_owner(ctx.get("roster_map") or {}, roster_id)
    ts = ctx.get("team_stats")
    try:
        if owner is not None and ts is not None and hasattr(ts, "empty") and not ts.empty and "owner" in ts.columns:
            row = ts[ts["owner"] == owner]
            if not row.empty:
                r0 = row.iloc[0]
                w = int(r0.get("Wins", 0) or 0)
                l = int(r0.get("Losses", 0) or 0)
                t = int(r0.get("Ties", 0) or 0) if "Ties" in ts.columns else 0
                record = str(r0.get("Record") or "") or _fmt(w, l, t)
                games = (w + l + t) or _parse_record_games(record)
                pf = _safe_float(r0.get("PF"))
                pa = _safe_float(r0.get("PA"))
                if record or games or pf or pa:
                    cands.append({"record": str(record or ""), "pf": float(pf or 0.0),
                                  "pa": float(pa or 0.0), "games": int(games),
                                  "source": "team_stats"})
    except Exception:
        pass

    if roster is None:
        roster = next(
            (r for r in (ctx.get("rosters") or []) if str(r.get("roster_id")) == str(roster_id)),
            None,
        ) or {}
    settings = roster.get("settings") or {}
    if settings:
        w = _safe_int(settings.get("wins"))
        l = _safe_int(settings.get("losses"))
        t = _safe_int(settings.get("ties"))
        pf = (
            _safe_float(settings.get("fpts"))
            + _safe_float(settings.get("fpts_decimal")) / 100.0
        )
        pa = (
            _safe_float(settings.get("fpts_against"))
            + _safe_float(settings.get("fpts_against_decimal")) / 100.0
        )
        if w or l or t or pf or pa or "wins" in settings or "losses" in settings:
            cands.append({"record": _fmt(w, l, t), "pf": float(pf or 0.0),
                          "pa": float(pa or 0.0), "games": int(w + l + t),
                          "source": "settings"})
    return cands


def _freshest_record(ctx: dict, roster_id: str, roster: dict | None = None) -> dict:
    """The freshest whole-record candidate for a roster (see
    ``_record_candidates``). Ties on games keep the historical source
    preference (standings_map, then team_stats, then settings). PF/PA
    are filled from the freshest candidate that carries them ONLY when
    the winning snapshot carries none at all: a missing PF is a fill,
    a different PF is a different snapshot and is never blended in."""
    best = {"record": "", "pf": 0.0, "pa": 0.0, "games": 0, "source": ""}
    cands = _record_candidates(ctx, roster_id, roster)
    for cand in cands:
        # Most games wins; at equal games (including a genuine 0-0
        # before the season starts) the first candidate in source
        # preference order stands, so a real 0-0 record is served
        # instead of an empty string.
        if cand["games"] > best["games"] or not best["source"]:
            best = dict(cand)
    if best["games"]:
        for field in ("pf", "pa"):
            if not best[field]:
                fill, fill_games = 0.0, -1
                for cand in cands:
                    if cand[field] and cand["games"] >= fill_games:
                        fill, fill_games = cand[field], cand["games"]
                best[field] = fill
    return best


def record_data_week(ctx: dict) -> int:
    """The freshest record week a ctx can prove: the max games played
    over every roster's freshest candidate. 0 when the ctx carries no
    record data at all."""
    week = 0
    for r in (ctx or {}).get("rosters") or []:
        rid = str(r.get("roster_id") or "")
        if not rid:
            continue
        games = _freshest_record(ctx, rid, r)["games"]
        if games > week:
            week = games
    return week


def record_stamp(ctx: dict, roster_id=None, roster: dict | None = None) -> str | None:
    """ "through Week N" when the record a surface would serve lags
    the league's current week, else None.

    A record is current when its games played reach the week before
    the current (upcoming) week. Anything older must be stamped, per
    the cache-read-path honesty rule: never paint a stale snapshot as
    current. ``roster_id`` scopes the check to one roster; without it
    the league-wide freshest week is used.
    """
    try:
        current_week = int((ctx or {}).get("current_week") or (ctx or {}).get("week") or 0)
    except (TypeError, ValueError):
        current_week = 0
    if current_week < 2:
        return None
    if roster_id is not None:
        games = _freshest_record(ctx, str(roster_id), roster)["games"]
    else:
        games = record_data_week(ctx)
    if games and games < current_week - 1:
        return f"through Week {games}"
    return None


def _record_pf_pa_for_roster(ctx: dict, roster_id: str, roster: dict | None = None) -> tuple[str, float, float]:
    """Best-effort (record, PF, PA) for a roster.

    Fresher-source-wins (iteration 5): the whole record comes from the
    single snapshot with the most games played among the standings_map
    entry, the team_stats row, and the roster's own settings, so a
    rebuilt ctx's fresh settings beat another surface's stale
    standings_map instead of blending with it field by field.
    """
    best = _freshest_record(ctx, roster_id, roster)
    return str(best["record"] or ""), float(best["pf"] or 0.0), float(best["pa"] or 0.0)


def share_card_header_fields(
    ctx: dict,
    roster: dict | None,
    roster_id,
    *,
    owner_name: str = "",
    user: dict | None = None,
) -> tuple[str, str, float, float]:
    """(team_name, record, pf, pa) for the share card.

    Production ``standings_map`` is ``{roster_id: seed:int}``. Treating those
    values as record dicts 500'd ``/share-card`` with:
    ``AttributeError: 'int' object has no attribute 'get'``.
    """
    from dashboard_services.display_names import team_label_from_user

    std = _standing_dict(ctx.get("standings_map") or {}, roster_id)
    roster = roster or {}
    mapped = _roster_map_owner(ctx.get("roster_map") or {}, roster_id)
    team_name = str(
        std.get("team_name")
        or team_label_from_user(user, roster, fallback="")
        or mapped
        or owner_name
        or f"Roster {roster_id}"
    )
    rec, pf, pa = _record_pf_pa_for_roster(ctx, str(roster_id), roster)
    record = (rec or "0-0").replace("-", "–")
    return team_name, record, round(float(pf or 0), 1), round(float(pa or 0), 1)


def portfolio_record_and_rank(lctx, rid, viewer_roster):
    """Wins/losses/PF/standings-rank for My Leagues.

    Rank is the same seed the Standings page uses: ``build_standings_map``
    sorts every team by wins, then points for. Production stores
    ``{roster_id: seed:int}``. Older fixtures pass dicts with wins/pf --
    accept both without 500'ing ``.get``. When the map has no entry, rank
    falls back to sorting ``rosters`` by the same wins-then-PF key.
    """
    standings_map = lctx.get("standings_map") or {}
    std_raw = _standings_map_lookup(standings_map, rid)
    settings = (viewer_roster or {}).get("settings") or {}

    if isinstance(std_raw, dict):
        # Whole-source choice (iteration 5): the per-field ``or``
        # fallback used to blend a stale standings_map entry's wins
        # with the fresher settings' losses, so Portfolio showed 5-6
        # while the league was 7-6. The snapshot with more games
        # played supplies every field; the other only fills a PF the
        # winner does not carry at all.
        _std_games = (int(std_raw.get("wins") or 0) + int(std_raw.get("losses") or 0)
                      + int(std_raw.get("ties") or 0))
        _set_games = (int(settings.get("wins") or 0) + int(settings.get("losses") or 0)
                      + int(settings.get("ties") or 0))
        _set_pf = (
            float(settings.get("fpts") or 0)
            + float(settings.get("fpts_decimal") or 0) / 100.0
        )
        if _set_games > _std_games:
            wins = int(settings.get("wins") or 0)
            losses = int(settings.get("losses") or 0)
            ties = int(settings.get("ties") or 0)
            pf = _set_pf or float(std_raw.get("pf") or std_raw.get("PF") or 0)
        else:
            wins = int(std_raw.get("wins") or 0)
            losses = int(std_raw.get("losses") or 0)
            ties = int(std_raw.get("ties") or 0)
            pf = float(std_raw.get("pf") or std_raw.get("PF") or 0) or _set_pf
    else:
        record, pf, _pa = _record_pf_pa_for_roster(lctx, str(rid), viewer_roster)
        parts = str(record or "").replace("–", "-").split("-")
        try:
            wins = int(parts[0]) if parts and parts[0] else 0
            losses = int(parts[1]) if len(parts) > 1 and parts[1] else 0
            ties = int(parts[2]) if len(parts) > 2 and parts[2] else 0
        except (TypeError, ValueError):
            wins = losses = ties = 0

    if isinstance(std_raw, int):
        rank = std_raw
    elif isinstance(std_raw, dict) and std_raw.get("rank") is not None:
        rank = std_raw.get("rank")
    else:

        def _sort_key(item):
            k, val = item
            if isinstance(val, dict):
                return (
                    -int(val.get("wins") or 0),
                    -float(val.get("pf") or val.get("PF") or 0),
                )
            if isinstance(val, int):
                return (0, val)
            r = next(
                (x for x in (lctx.get("rosters") or []) if str(x.get("roster_id")) == str(k)),
                None,
            )
            s = (r or {}).get("settings") or {}
            w = int(s.get("wins") or 0)
            p = float(s.get("fpts") or 0) + float(s.get("fpts_decimal") or 0) / 100.0
            return (-w, -p)

        all_std = sorted(standings_map.items(), key=_sort_key)
        rank = next((i + 1 for i, (k, _) in enumerate(all_std) if str(k) == str(rid)), "?")

    if rank == "?" and (lctx.get("rosters") or []):
        def _roster_key(r):
            s = (r or {}).get("settings") or {}
            w = int(s.get("wins") or 0)
            p = float(s.get("fpts") or 0) + float(s.get("fpts_decimal") or 0) / 100.0
            return (-w, -p)

        ordered = sorted(lctx.get("rosters") or [], key=_roster_key)
        rank = next(
            (i + 1 for i, r in enumerate(ordered) if str(r.get("roster_id")) == str(rid)),
            "?",
        )

    return wins, losses, ties, pf, rank


def ctx_scoring_type(ctx: dict) -> str:
    """``redraft`` for ESPN (always), Yahoo unless dynasty, and type 0/1.

    ESPN fantasy football is redraft-only, so platform alone is enough. Yahoo
    has no dynasty product either -- treat a missing/unknown type as redraft so
    trade suggestions use the same columns the calculator already does.
    Other platforms that publish type 0/1 (Fleaflicker adapters, Sleeper
    redraft/keeper) also classify as redraft. Mirrors app._league_is_redraft.
    Honors string ``league_type`` when numeric ``type`` is missing (MFL).
    """
    platform = str(ctx.get("platform") or "").strip().lower()
    if platform == "espn":
        return "redraft"
    settings = (
        ctx.get("league_settings")
        or (ctx.get("league") or {}).get("settings")
        or ctx.get("settings")
        or {}
    )
    try:
        t = settings.get("type")
        if t is not None and int(t) in (0, 1):
            return "redraft"
        if t is not None and int(t) == 2:
            return "dynasty"
    except (TypeError, ValueError, AttributeError):
        pass
    lt = str(settings.get("league_type") or "").strip().lower()
    if lt in ("redraft", "keeper", "re-draft", "redraft_keeper"):
        return "redraft"
    if "dynasty" in lt:
        return "dynasty"
    # Yahoo does not publish an explicit dynasty flag. Default redraft, matching
    # app._league_is_redraft, so a settings miss cannot silently use dynasty values.
    if platform == "yahoo":
        return "redraft"
    return "dynasty"


def build_model_value_lookup(
    model_value_table: list[dict],
    is_sf: bool = False,
    scoring_type: str = "dynasty",
) -> dict[str, dict]:
    """Return pid→row lookup with ``value`` rewritten for format.

    Redraft leagues use ``redraft_value_*``; dynasty SF uses ``sf_value``.
    """
    st = str(scoring_type or "dynasty").strip().lower()
    out: dict[str, dict] = {}
    for row in model_value_table or []:
        pid = str(row.get("id") or row.get("player_id") or "")
        if not pid:
            continue
        if st == "redraft":
            rd_key = "redraft_value_sf" if is_sf else "redraft_value_1qb"
            rd_val = row.get(rd_key)
            if rd_val is None and is_sf:
                rd_val = row.get("redraft_value_1qb")
            if rd_val is not None:
                row = {**row, "value": rd_val}
        elif is_sf and row.get("sf_value") is not None:
            row = {**row, "value": row["sf_value"]}
        out[pid] = row
    return out


def league_format_value_lookup(
    ctx: dict,
    _cache: dict | None = None,
    force_scoring_type: str | None = None,
) -> dict[str, dict]:
    """pid → value row with ``value`` rewritten for this league's type.

    Numbers match the player-modal hero: Superflex vs 1QB, redraft vs dynasty,
    PPR/half/std, and TE premium on the 10-team ``value`` / ``sf_value`` (or
    redraft twin) columns. Size overlays (``sf_value_12``, …) are a trade-calc
    board and are not what the modal shows. Shared by My Leagues and the Teams
    page so a WR5 on one surface cannot read as WR6 on the other.

    Pass a per-request ``_cache`` dict to memoize by scoring signature: the
    output depends only on league type settings, not the viewer, so N leagues
    with the same settings share one computation instead of re-walking the
    entire value table per league.

    ``force_scoring_type`` ("dynasty" / "redraft") prices the table as the
    other format without changing the league: the Teams page Dynasty /
    This Season toggle uses it to grade a dynasty league's rosters on
    redraft values. The SF, scoring-format, and TE-premium axes still come
    from the league itself.
    """
    from utils.lineup_slots import is_superflex_lineup
    from utils.trade_value import player_trade_value
    from utils.value_helpers import (
        format_rank_label_key,
        row_format_rank_label,
        scoring_format_from_settings,
        te_premium_from_settings,
    )

    model_vals = ctx.get("model_value_table") or []
    roster_positions = (
        ctx.get("roster_positions")
        or (ctx.get("league") or {}).get("roster_positions")
        or []
    )
    is_sf = is_superflex_lineup(roster_positions)
    forced = str(force_scoring_type or "").strip().lower()
    if forced in ("dynasty", "redraft"):
        scoring = forced
    else:
        scoring = ctx_scoring_type(ctx)
    is_redraft = scoring == "redraft"
    settings = (
        ctx.get("scoring_settings")
        or (ctx.get("league") or {}).get("scoring_settings")
        or {}
    )
    scoring_format = scoring_format_from_settings(settings)
    tep = te_premium_from_settings(settings)
    rank_label_key = format_rank_label_key(is_redraft=is_redraft, is_sf=is_sf)

    # Memoize by scoring signature when a per-request cache is provided.
    # The output depends only on league type settings + the value table, not
    # the viewer, so same-type leagues share one computation.
    cache_key = None
    if _cache is not None:
        cache_key = (is_sf, scoring, scoring_format, tep, id(model_vals))
        cached = _cache.get(cache_key)
        if cached is not None:
            return cached

    out: dict[str, dict] = {}
    for row in model_vals:
        if not isinstance(row, dict):
            continue
        pid = str(row.get("id") or row.get("player_id") or "")
        if not pid:
            continue
        val = player_trade_value(
            row,
            league_type="sf" if is_sf else "1qb",
            # Player modal always shows 10-team columns, not size overlays.
            league_size=10,
            scoring_format=scoring_format,
            scoring_type=scoring,
            te_premium=tep,
        )
        out[pid] = {
            **row,
            "value": val,
            "pos_rank_label": row_format_rank_label(row, rank_label_key),
        }
    if _cache is not None and cache_key is not None:
        _cache[cache_key] = out
    return out


def positional_room_ranks(ctx: dict) -> dict:
    """The one positional room-rank computation every surface reads.

    Returns ``{"ranks": {pos: {roster_id_str: rank}},
    "strengths": {roster_id_str: {pos: score}}, "of": n_teams}`` from
    :func:`league_format_value_lookup` + ``roster_pos_value_lists`` +
    ``rank_rosters_by_position`` — the exact input chain the My
    Leagues card (portfolio_summary) already used. Front Office
    grades previously bucketed ``build_model_value_lookup`` values
    (a different format resolution: no TE premium / scoring-format
    pass), so the same QB room read 11th of 12 on the card and 12 of
    12 in the report (iteration 2, item 7). Surfaces must call this
    instead of re-bucketing values themselves.
    """
    from utils.roster_strength import (
        rank_rosters_by_position,
        roster_pos_value_lists,
    )
    from utils.utils import count_roster_positions

    rosters = ctx.get("rosters") or []
    values = league_format_value_lookup(ctx)
    pos_values = roster_pos_value_lists(
        rosters, values,
        players_index=ctx.get("players_index") or {}, rid_cast=str,
    )
    slot_counts = count_roster_positions(ctx.get("roster_positions") or [])
    strengths, ranks = rank_rosters_by_position(
        pos_values, slot_counts, positions=["QB", "RB", "WR", "TE"])
    return {"ranks": ranks, "strengths": strengths, "of": len(rosters)}


def summarize_roster_players(
        roster: dict,
        players_index: dict,
        players_map: dict,
        model_value_lookup: dict[str, dict],
) -> list[dict]:
    out: list[dict] = []
    for pid in roster.get("players") or []:
        spid = str(pid)
        meta = players_index.get(spid) or players_map.get(spid) or {}
        mv = model_value_lookup.get(spid) or {}

        name = meta.get("full_name") or meta.get("name") or mv.get("name") or "Unknown"
        pos = meta.get("position") or meta.get("pos") or mv.get("position") or "?"
        team = meta.get("team") or mv.get("team") or "FA"
        age = meta.get("age") or mv.get("age")
        value = _safe_float(mv.get("value") or mv.get("sf_value") or mv.get("model_value") or mv.get("trade_value"), 0.0)

        out.append({
            "id": spid,
            "name": name,
            "position": pos,
            "team": team,
            "age": age,
            "value": round(value, 1),
        })

    out.sort(key=lambda x: x["value"], reverse=True)
    return out


def group_position_strength(players: list[dict]) -> dict[str, dict]:
    buckets: dict[str, list[float]] = {}
    for p in players:
        pos = p.get("position") or "?"
        buckets.setdefault(pos, []).append(_safe_float(p.get("value")))

    out: dict[str, dict] = {}
    for pos, vals in buckets.items():
        vals = sorted(vals, reverse=True)
        out[pos] = {
            "count": len(vals),
            "top_3_sum": round(sum(vals[:3]), 1),
            "top_5_sum": round(sum(vals[:5]), 1),
            "best": round(vals[0], 1) if vals else 0.0,
        }
    return out


def _record_wins_losses(record) -> tuple[int, int]:
    """(wins, losses) parsed from a "W-L" / "W-L-T" record string."""
    parts = str(record or "").strip().split("-")
    if len(parts) < 2:
        return 0, 0
    return _safe_int(parts[0]), _safe_int(parts[1])


def detect_team_direction(
    players: list[dict],
    future_picks: list[dict],
    scoring_type: str = "dynasty",
    *,
    playoff_pct=None,
    playoff_status: str = "",
    wins=None,
    losses=None,
    pf_rank=None,
    num_teams=None,
) -> str:
    ages = [
        _safe_float(p.get("age"))
        for p in players
        if p.get("age") not in (None, "")
    ]
    avg_age = sum(ages) / len(ages) if ages else 0.0

    elite_assets = sum(1 for p in players if _safe_float(p.get("value")) >= 750)
    strong_assets = sum(1 for p in players if _safe_float(p.get("value")) >= 550)
    is_redraft = str(scoring_type or "").strip().lower() == "redraft"

    if is_redraft:
        # This-season lean only. Never rebuild/retool -- those are dynasty words.
        if elite_assets >= 3 or (elite_assets >= 2 and strong_assets >= 5):
            return "contend"
        if elite_assets >= 1 and strong_assets >= 4:
            return "contend"
        if strong_assets <= 2:
            return "out"
        return "bubble"

    firsts = sum(1 for p in future_picks if "1." in str(p.get("display") or ""))

    # Contention window first (dynasty): when in-season evidence exists --
    # playoff odds/status, record, PF rank -- it decides contender vs
    # rebuild before age/assets are consulted. The old age-only read called
    # an 8-2, league-high-PF team a youth-preservation project because its
    # core was young, and the Trade Analyst then declined a +226 value win
    # on "young dynasty insulation" grounds (Week 11 2026, Blackedraw).
    # Age/assets below only break ties or speak when there is no season
    # evidence (preseason / no standings).
    _pct = None
    try:
        _pct = float(playoff_pct) if playoff_pct is not None else None
    except (TypeError, ValueError):
        _pct = None
    _status = str(playoff_status or "").strip().lower()
    _w = _safe_int(wins) if wins is not None else 0
    _l = _safe_int(losses) if losses is not None else 0
    _games = _w + _l
    _win_pct = (_w / _games) if _games else None
    _pf_top_third = bool(
        pf_rank is not None and num_teams
        and _safe_int(pf_rank) >= 1
        and _safe_int(pf_rank) <= max(1, -(-int(num_teams) // 3))
    )
    _has_window_evidence = bool(
        _status or _pct is not None or _games or pf_rank is not None)
    if _has_window_evidence:
        if (
            _status == "contend"
            or (_pct is not None and _pct >= 70)
            or (_win_pct is not None and _win_pct >= 0.65 and _pf_top_third)
        ):
            return "contender"
        _window_out = (
            _status == "out"
            or (_pct is not None and _pct < 35
                and (_win_pct is None or _win_pct < 0.5))
            or (_win_pct is not None and _win_pct <= 0.35 and not _pf_top_third)
        )
        if _window_out:
            # Losing teams split on what they hold: pick capital or a
            # barren roster is a rebuild; real assets on a losing team is
            # a retool, not a contender.
            if firsts >= 2 or strong_assets <= 3:
                return "rebuild"
            return "retool"
        # Bubble / middle window: fall through to the asset read.

    if avg_age and avg_age <= 28.5:
        if elite_assets >= 3:
            return "contender"
        if elite_assets >= 2 and strong_assets >= 5:
            return "contender"
    if firsts >= 2 and avg_age and avg_age >= 26.8 and elite_assets < 2:
        return "retool"
    if firsts >= 3 and strong_assets <= 3:
        return "rebuild"
    return "balanced"


def team_value_age_rows(ctx: dict) -> list[dict]:
    """Per-team roster snapshot: total dynasty value and average player age.

    Drives the graphs-page / team-modal "Dynasty value vs age" scatter. One row
    per roster: {owner, total_value, avg_age, n}. avg_age is a plain mean over
    players with a known age; total_value sums the format-correct model value.
    Empty list when there are no rosters (safe for callers to iterate).
    """
    rosters = ctx.get("rosters") or []
    if not rosters:
        return []
    roster_map = ctx.get("roster_map") or {}
    model_value_lookup = build_model_value_lookup(
        ctx.get("model_value_table") or [],
        is_sf=_ctx_is_sf(ctx),
        scoring_type=ctx_scoring_type(ctx),
    )
    players_index = ctx.get("players_index") or {}
    players_map = ctx.get("players_map") or {}

    rows: list[dict] = []
    for r in rosters:
        rid = str(r.get("roster_id"))
        owner = roster_map.get(rid) or f"Roster {rid}"
        players = summarize_roster_players(r, players_index, players_map, model_value_lookup)
        total_value = sum(_safe_float(p.get("value")) for p in players)
        ages = [
            _safe_float(p.get("age"))
            for p in players
            if p.get("age") not in (None, "")
        ]
        avg_age = sum(ages) / len(ages) if ages else 0.0
        rows.append({
            "owner": owner,
            "total_value": round(total_value, 1),
            "avg_age": round(avg_age, 1),
            "n": len(players),
        })
    return rows


def build_team_gm_context(ctx: dict, viewer_roster_id: str) -> dict | None:
    rosters = ctx.get("rosters") or []
    roster = next((r for r in rosters if str(r.get("roster_id")) == str(viewer_roster_id)), None)
    if not roster:
        return None

    roster_map = ctx.get("roster_map") or {}
    team_name = roster_map.get(str(viewer_roster_id)) or f"Roster {viewer_roster_id}"
    scoring_type = ctx_scoring_type(ctx)
    is_redraft = scoring_type == "redraft"

    model_value_lookup = build_model_value_lookup(
        ctx.get("model_value_table") or [],
        is_sf=_ctx_is_sf(ctx),
        scoring_type=scoring_type,
    )
    roster_players = summarize_roster_players(
        roster=roster,
        players_index=ctx.get("players_index") or {},
        players_map=ctx.get("players_map") or {},
        model_value_lookup=model_value_lookup,
    )

    position_strength = group_position_strength(roster_players)
    # Redraft has no tradeable future capital; omit so the model cannot invent
    # rebuild/pick narratives from leftover dynasty pick payloads.
    future_picks = [] if is_redraft else (
        ctx.get("picks_by_roster", {}).get(str(viewer_roster_id), [])
    )

    top_assets = roster_players[:8]
    aging_assets = []
    if not is_redraft:
        aging_assets = [
            p for p in roster_players
            if p.get("age") not in (None, "")
            and _safe_float(p.get("age")) >= 28
            and _safe_float(p.get("value")) >= 300
        ][:5]

    # standings_map is {roster_id: seed:int} in production -- resolve record/PF/PA
    # from team_stats / roster.settings (dict fixtures still work via helper).
    record, pf, pa = _record_pf_pa_for_roster(ctx, str(viewer_roster_id), roster)
    week = ctx.get("current_week")
    season_phase = _season_phase(week, record)
    weakest_positions = _weakest_core_positions(position_strength)

    playoff = _playoff_snapshot(ctx, str(viewer_roster_id))

    # Contention window feeds direction (dynasty too, not just redraft):
    # playoff odds/status, record, and PF rank across the league.
    _wins, _losses = _record_wins_losses(record)
    _pf_rank = None
    if pf:
        _league_pfs = []
        for _r in rosters:
            _rpf = _record_pf_pa_for_roster(
                ctx, str(_r.get("roster_id")), _r)[1]
            if _rpf:
                _league_pfs.append(_rpf)
        if len(_league_pfs) > 1:
            _pf_rank = 1 + sum(1 for _x in _league_pfs if _x > pf)

    direction = detect_team_direction(
        roster_players, future_picks, scoring_type=scoring_type,
        playoff_pct=playoff.get("playoff_pct"),
        playoff_status=playoff.get("playoff_status") or "",
        wins=_wins or None,
        losses=_losses or None,
        pf_rank=_pf_rank,
        num_teams=len(rosters) or None,
    )
    if is_redraft and playoff.get("playoff_status"):
        direction = playoff["playoff_status"]

    out = {
        "league_id": ctx.get("league_id"),
        "season": ctx.get("current_season"),
        "week": week,
        "season_phase": season_phase,
        "viewer_roster_id": str(viewer_roster_id),
        "team_name": team_name,
        "scoring_type": scoring_type,
        "record": record,
        "points_for": round(pf, 1),
        "points_against": round(pa, 1),
        "direction": direction,
        "weakest_positions": weakest_positions,
        "top_assets": top_assets,
        "aging_assets": aging_assets,
        "future_picks": future_picks,
        "position_strength": position_strength,
        "roster_size": len(roster_players),
    }
    out.update(playoff)
    grade = _viewer_draft_grade(ctx, str(viewer_roster_id))
    if grade:
        out["draft_grade"] = grade
    return out


def _season_phase(week, record) -> str:
    rec = str(record or "").strip()
    try:
        wk = int(week or 0)
    except (TypeError, ValueError):
        wk = 0
    if wk <= 0 or rec in ("", "0-0", "0-0-0"):
        return "preseason"
    return "in_season"


def _weakest_core_positions(position_strength: dict) -> list[str]:
    scored = []
    for pos in ("QB", "RB", "WR", "TE"):
        info = (position_strength or {}).get(pos) or {}
        scored.append((
            pos,
            _safe_int(info.get("count")),
            _safe_float(info.get("top_3_sum")),
        ))
    scored.sort(key=lambda x: (x[1] == 0, x[2], x[1]))
    return [pos for pos, _count, _top in scored[:2]]


def _playoff_status(pct, rank, playoff_teams: int) -> str:
    if pct is not None:
        if pct >= 70:
            return "contend"
        if pct >= 35:
            return "bubble"
        return "out"
    if rank is not None and playoff_teams:
        if rank <= max(1, playoff_teams // 2):
            return "contend"
        if rank <= playoff_teams:
            return "bubble"
        return "out"
    return ""


_REDRAFT_WINDOW_DISPLAY = {
    "contend": "Contend",
    "bubble": "Bubble",
    # Display "Long Shot" (not "Out") -- "Out" is reserved for mathematical
    # elimination on the playoff picture. This band is under 35% playoff odds.
    "out": "Long Shot",
}


def redraft_window_label(playoff_pct=None, redraft_pct=None) -> str:
    """Teams-page / share-card label for a redraft league.

    Prefer playoff odds (0–100). If those are missing, fall back to this
    league's redraft-value percentile (0–1) with the same 70 / 35 bands.
    Never returns dynasty window words (Retooling, Contender Window, …).
    """
    status = ""
    if playoff_pct is not None:
        try:
            status = _playoff_status(float(playoff_pct), None, 6)
        except (TypeError, ValueError):
            status = ""
    if not status and redraft_pct is not None:
        try:
            status = _playoff_status(float(redraft_pct) * 100.0, None, 6)
        except (TypeError, ValueError):
            status = ""
    return _REDRAFT_WINDOW_DISPLAY.get(status, "")


def _playoff_rows(ctx: dict) -> list:
    """Use odds already on the league ctx. Callers that have the sim cache
    should attach ``playoff_odds`` before building GM / rankings context so
    this module never imports ``app``."""
    rows = ctx.get("playoff_odds")
    return rows if isinstance(rows, list) else []


def _playoff_snapshot(ctx: dict, roster_id: str) -> dict:
    rows = _playoff_rows(ctx)
    if not rows:
        return {}
    ordered = sorted(rows, key=lambda r: float((r or {}).get("playoff_pct") or 0), reverse=True)
    settings = ctx.get("league_settings") or {}
    try:
        spots = int(settings.get("playoff_teams") or 6)
    except (TypeError, ValueError):
        spots = 6
    snap = {"playoff_teams": spots}
    for i, row in enumerate(ordered, start=1):
        if str((row or {}).get("roster_id")) != str(roster_id):
            continue
        try:
            pct = float(row.get("playoff_pct"))
        except (TypeError, ValueError):
            pct = None
        snap["playoff_pct"] = round(pct, 1) if pct is not None else None
        snap["playoff_rank"] = i
        snap["playoff_status"] = _playoff_status(pct, i, spots)
        return snap
    return snap


def _viewer_draft_grade(ctx: dict, roster_id: str) -> str:
    grades = ctx.get("team_grades") or {}
    raw = grades.get(roster_id)
    if raw is None:
        try:
            raw = grades.get(int(roster_id))
        except (TypeError, ValueError):
            raw = None
    if isinstance(raw, dict):
        return str(raw.get("grade") or "").strip()
    return str(raw or "").strip()


def _safe_str(v, default: str = "") -> str:
    if v is None:
        return default
    return str(v).strip() or default


def _format_pick_display(pk: str) -> str:
    """
    Converts:
      2026_1_04 -> 2026 1.04
      2026_1_early -> 2026 Early 1st
      fallback -> original string
    """
    raw = _safe_str(pk)
    if not raw:
        return ""

    parts = raw.split("_")
    if len(parts) == 3:
        year, rnd, slot = parts
        if slot.isdigit():
            return f"{year} {rnd}.{slot.zfill(2)}"
        bucket_label = slot.capitalize()
        suffix = {1: "1st", 2: "2nd", 3: "3rd"}.get(_safe_int(rnd), f"{rnd}th")
        return f"{year} {suffix} ({bucket_label})"

    if len(parts) == 2:
        year, rnd = parts
        suffix = {1: "1st", 2: "2nd", 3: "3rd"}.get(_safe_int(rnd), f"{rnd}th")
        return f"{year} {suffix} (Mid)"

    return raw


def _top_position_edges(position_strength: dict[str, dict]) -> tuple[str, str]:
    if not position_strength:
        return "Unknown", "Unknown"

    scored = []
    for pos, meta in position_strength.items():
        scored.append((pos, _safe_float(meta.get("top_3_sum")), _safe_float(meta.get("best"))))

    scored.sort(key=lambda x: (x[1], x[2]), reverse=True)
    best = scored[0][0]
    worst = scored[-1][0]
    return best, worst


# ──────────────────────────────────────────────────────────────────────────────
# Roster Grade
# ──────────────────────────────────────────────────────────────────────────────

_GRADE_THRESHOLDS = [
    (90, "A+"), (82, "A"), (74, "A-"),
    (67, "B+"), (60, "B"), (52, "B-"),
    (44, "C+"), (36, "C"), (28, "C-"),
    (0, "D"),
]

def _team_value_axes(pairs) -> tuple[float, float, float]:
    """(dynasty_total, redraft_total, dr_ratio) for one roster's value pairs.

    ``pairs`` is a list of (dynasty_value, redraft_value) for the roster's
    core-position players. Each axis total sums its OWN top 8: the redraft
    total is the top 8 by redraft value, not the redraft values of the
    dynasty top 8 (that understated redraft percentile for veteran
    win-now rosters, whose best scorers carry low dynasty value).

    dr_ratio is the MEDIAN of the per-player dynasty/redraft ratios over
    the top 10 by dynasty value (players with either value > 50), each
    ratio capped to [0.25, 3.0]. The old uncapped MEAN let one deep stash
    (e.g. 300 dynasty / 20 redraft = 15x) drag a whole roster's ratio and
    flip its window classification.
    """
    pairs = [(float(d or 0), float(r or 0)) for d, r in pairs]
    by_dynasty = sorted(pairs, reverse=True)
    by_redraft = sorted(pairs, key=lambda p: p[1], reverse=True)
    dynasty_total = sum(d for d, _ in by_dynasty[:8])
    redraft_total = sum(r for _, r in by_redraft[:8])
    ratios = []
    for d, r in by_dynasty[:10]:
        if d > 50 or r > 50:
            ratios.append(min(3.0, max(0.25, d / max(r, 1))))
    if ratios:
        ratios.sort()
        mid = len(ratios) // 2
        dr = ratios[mid] if len(ratios) % 2 else (ratios[mid - 1] + ratios[mid]) / 2.0
    else:
        dr = 1.0
    return dynasty_total, redraft_total, round(dr, 3)


_AGE_SCORE_ANCHORS = [(23, 95), (25, 85), (27, 70), (28.5, 55), (30, 38), (32, 22)]


def _age_score_for(avg_age: float) -> float:
    """Smooth age score: linear interpolation through _AGE_SCORE_ANCHORS.

    Replaces the old step function, where an average age of 27.0 scored 70
    and 27.1 scored 55: a 2+ point grade swing on a birthday at 15%
    weight. Scores at the anchor ages equal the old step values exactly.
    """
    pts = _AGE_SCORE_ANCHORS
    if avg_age <= pts[0][0]:
        return float(pts[0][1])
    if avg_age >= pts[-1][0]:
        return float(pts[-1][1])
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= avg_age <= x1:
            return round(y0 + (y1 - y0) * (avg_age - x0) / (x1 - x0), 1)
    return float(pts[-1][1])


def _powerhouse_rooms_ok(
    position_ranks: dict | None,
    num_teams: int,
    elite_count: int,
) -> bool:
    """Weakest-room gate for Powerhouse: no core room in the bottom half.

    Every core position (QB/RB/WR/TE) must rank in the league's top half.
    Without positional ranks, only a very deep elite core (5+) passes;
    anything else fails closed, because Powerhouse is meant to be rare.
    """
    if not position_ranks:
        return elite_count >= 5
    try:
        n = int(num_teams or 12)
    except (TypeError, ValueError):
        n = 12
    gate = (n + 1) // 2  # ceil(n / 2)
    for pos in ("QB", "RB", "WR", "TE"):
        rank = position_ranks.get(pos)
        if rank is None or rank > gate:
            return False
    return True


def _pick_round(pk: dict) -> int:
    """Round of a future pick, parsed exactly as the grade always has:
    from the pick id ("2027_1_03" -> parts[1]), with the display string
    ("2027 1st" / "2027 1.01") as fallback. Unparseable -> 3."""
    display = str(pk.get("display") or pk.get("id") or "")
    raw = str(pk.get("id") or "")
    parts = raw.split("_") if "_" in raw else []
    try:
        return int(parts[1]) if len(parts) >= 2 else (
            1 if "1st" in display or "1." in display else 2
        )
    except Exception:
        return 3


def _pick_capital_total(future_picks: list[dict]) -> tuple[int, int]:
    """(weighted capital total, firsts) for one team's future picks.

    Weights: 1st = 100, 2nd = 40, later rounds = 10. This is the single
    source for both capital_score (total / 3, capped at 100) and the
    league-wide capital percentile, so the two can never drift apart.
    """
    capital = 0
    firsts = 0
    for pk in future_picks:
        rnd = _pick_round(pk)
        if rnd == 1:
            capital += 100
            firsts += 1
        elif rnd == 2:
            capital += 40
        else:
            capital += 10
    return capital, firsts


def _pick_season(pk: dict) -> int | None:
    """Future season a pick belongs to: the explicit ``season`` field
    (provider rows), else the pick id's first segment ("2027_1_03"),
    else a 4-digit year in the display string. None when unknown."""
    season = pk.get("season")
    if season not in (None, ""):
        try:
            return int(season)
        except (TypeError, ValueError):
            pass
    raw = str(pk.get("id") or "")
    parts = raw.split("_") if "_" in raw else []
    if parts:
        try:
            return int(parts[0])
        except (TypeError, ValueError):
            pass
    display = str(pk.get("display") or "").replace(".", " ").replace("_", " ")
    for tok in display.split():
        if len(tok) == 4 and tok.isdigit() and tok[:2] in ("19", "20"):
            return int(tok)
    return None


def _pick_is_first(pk: dict) -> bool:
    """True for a 1st-round pick. The explicit ``round`` field (provider
    rows) wins; otherwise the id/display parse the grade has always used."""
    rnd = pk.get("round")
    if rnd not in (None, ""):
        try:
            return int(rnd) == 1
        except (TypeError, ValueError):
            pass
    return _pick_round(pk) == 1


def league_pick_baseline(picks_by_roster: dict) -> int:
    """Baseline future 1sts every team starts with: one per distinct
    future season present anywhere in the league's pick map."""
    seasons: set[int] = set()
    for picks in (picks_by_roster or {}).values():
        for pk in picks or []:
            season = _pick_season(pk)
            if season is not None:
                seasons.add(season)
    return len(seasons)


def league_capital_context(picks_by_roster: dict) -> tuple[dict, dict]:
    """League-relative capital inputs for calculate_roster_grade.

    Returns (capital_pct_by_key, surplus_firsts_by_key), keyed like
    picks_by_roster. capital_pct is the fraction of teams with a strictly
    smaller weighted capital total (n-1 denominator), the same formula as
    the dynasty/redraft percentiles. surplus_firsts is a team's 1sts
    minus the league baseline (one per future season), so a team holding
    only its own untouched picks has surplus 0 no matter how many
    seasons of picks it holds.
    """
    totals: dict = {}
    surplus: dict = {}
    baseline = league_pick_baseline(picks_by_roster)
    for key, picks in (picks_by_roster or {}).items():
        picks = picks or []
        totals[key] = _pick_capital_total(picks)[0]
        surplus[key] = sum(1 for pk in picks if _pick_is_first(pk)) - baseline
    ordered = sorted(totals.values())
    n = max(len(ordered) - 1, 1)
    pct = {
        key: sum(1 for v in ordered if v < total) / n
        for key, total in totals.items()
    }
    return pct, surplus


def _compute_win_window(
    avg_age: float,
    firsts: int,
    dynasty_pct: float,
    redraft_pct: float,
    dr_ratio: float,
    *,
    elite_count: int = 0,
    capital_score: float = 0,
    cliff_share: float = 0.0,
    position_ranks: dict | None = None,
    num_teams: int = 12,
    capital_pct: float | None = None,
    surplus_firsts: int | None = None,
) -> str:
    """
    Classify a team's competitive window purely from roster construction.

    No current-season results (wins, PF, standings) are used - those are noisy
    and miss the point of a dynasty window. Signals:

    dynasty_pct  – 0-1 percentile of total dynasty value vs league (long-term strength)
    redraft_pct  – 0-1 percentile of total redraft value vs league (scoring projection NOW)
    dr_ratio     – median(dynasty / redraft) for top starters, capped [0.25, 3.0]
                   >=1.2 = future-heavy (young, upside not yet realized)
                   <=0.9 = win-now (aging/peaking, redraft ≥ dynasty)
    avg_age      – top-2-weighted average age of top-8 players
    firsts       – future 1st round picks owned
    elite_count  – players worth >= 700
    capital_score – 0-100 draft-capital score from the grade (pick depth, not just 1sts)
    cliff_share  – share of top-8 value held by players aged 29+
    capital_pct  – 0-1 percentile of weighted pick capital vs the league
                   (None = no league capital context)
    surplus_firsts – future 1sts beyond the one-per-future-season baseline
                   every team starts with (None = not provided)

    Exactly 10 labels, decided in order (first match wins): Full Rebuild,
    Retooling, Rebuilding, Powerhouse, Win-Now, Contender, Contender
    Window, Rising, Treadmill, Crossroads (the fallback).
    """
    young  = avg_age <= 26.5
    prime  = 26.5 < avg_age <= 28.5
    aging  = avg_age > 28.5

    # Capital tests. With league context (capital_pct given) they are
    # LEAGUE-RELATIVE: raw totals inflate every team that simply kept its
    # own picks (one untouched season of picks already scores 53, three
    # max the absolute score), so "loaded" has to mean surplus vs the
    # league. Without league context the original absolute branches apply
    # verbatim - fallback parity for the AI renderer / trade surfaces is
    # a settled carve-out, do not "fix" it here.
    if capital_pct is not None:
        _surplus = surplus_firsts if surplus_firsts is not None else 0
        _full_rebuild_capital = _surplus >= 2 or capital_pct >= 0.85
        _retooling_capital = _surplus >= 1 or capital_pct >= 0.65
        _treadmill_no_capital = capital_pct < 0.40
    else:
        _full_rebuild_capital = firsts >= 3 or capital_score >= 80
        _retooling_capital = firsts >= 2 or capital_score >= 50
        _treadmill_no_capital = capital_score < 34

    # ── Transitional / negative ───────────────────────────────────────────────

    # Full Rebuild - deliberate asset accumulation: pick capital + weak current roster
    if dynasty_pct <= 0.45 and _full_rebuild_capital:
        return "Full Rebuild"

    # Retooling - have picks AND aging/declining profile (trading away the peak)
    if _retooling_capital and (aging or (prime and dr_ratio <= 0.90)):
        return "Retooling"

    # Rebuilding - weak on both dynasty and projected scoring, no tank capital
    if dynasty_pct <= 0.35 and redraft_pct <= 0.40:
        return "Rebuilding"

    # ── The ceiling ───────────────────────────────────────────────────────────

    # Powerhouse - the league's clear top team on BOTH axes, with stars, a
    # young-enough core, no age cliff, and no weak room. Deliberately super
    # hard to get: most leagues have zero.
    if (
        dynasty_pct >= 0.92
        and redraft_pct >= 0.88
        and elite_count >= 4
        and avg_age <= 27.5
        and cliff_share < 0.25
        and _powerhouse_rooms_ok(position_ranks, num_teams, elite_count)
    ):
        return "Powerhouse"

    # ── Win-now tier (projecting well NOW, window is short) ───────────────────

    # Win-Now - strong-to-elite scoring on a short clock (aging profile,
    # win-now value mix, or a real age cliff in the core)
    if dynasty_pct >= 0.40 and (aging or dr_ratio <= 0.90 or cliff_share >= 0.40) and (
        redraft_pct >= 0.70 or (redraft_pct >= 0.55 and cliff_share >= 0.40)
    ):
        return "Win-Now"

    # ── Prime contender tier (strong on both axes) ────────────────────────────

    # Contender - elite dynasty AND strong projected scoring (best of both worlds)
    if dynasty_pct >= 0.70 and redraft_pct >= 0.55:
        return "Contender"

    # ── Building toward peak (dynasty strong, scoring still developing) ───────

    # Contender Window - elite dynasty + young/prime core that is not already
    # priced as win-now; peak scoring is coming
    if (dynasty_pct >= 0.70 and (young or prime) and dr_ratio > 0.90) or (
        dynasty_pct >= 0.55 and redraft_pct >= 0.42 and young
    ):
        return "Contender Window"

    # Rising - solid dynasty base, future-heavy or young, still accumulating
    if (dynasty_pct >= 0.55 and (dr_ratio >= 1.20 or young)) or (
        dynasty_pct >= 0.40 and young and dr_ratio >= 1.20
    ):
        return "Rising"

    # ── The middle, split by whether the team has a way out ───────────────────

    # Treadmill - aging, no elite core, no pick capital, not good enough:
    # stuck in the middle with no clear way up
    if aging and elite_count == 0 and _treadmill_no_capital and dynasty_pct < 0.55:
        return "Treadmill"

    # Crossroads - everything else: average across the board, but holding a
    # lever (pick capital or a young core) to pick a direction
    return "Crossroads"


def calculate_roster_grade(
    players: list[dict],
    future_picks: list[dict],
    position_ranks: dict | None = None,
    num_teams: int = 12,
    # League-context signals - passed from the team page when available
    dynasty_pct_val: float = -1.0,   # 0-1 percentile of team's dynasty value (-1 = not provided)
    redraft_pct_val: float = 0.5,    # 0-1 percentile of team's redraft value (scoring projection)
    dr_ratio: float = 1.0,           # median(dynasty/redraft) for top starters
    capital_pct_val: float | None = None,   # 0-1 percentile of weighted pick capital vs league (None = no league capital context)
    surplus_firsts_val: int | None = None,  # future 1sts beyond the one-per-season baseline (None = not provided)
    # Deprecated season-result params kept for call-site compatibility but not used in window logic
    pf_pct_val: float = 0.5,
    win_rate: float | None = None,
    standings_rank: int = 0,
    offseason: bool = False,
    scoring_type: str = "dynasty",
) -> dict:
    """
    Score a roster and compute a competitive window label.

    Dynasty window is based on roster construction:
      dynasty_pct_val  - long-term value percentile vs league
      redraft_pct_val  - projected scoring percentile vs league (not actual PF)
      dr_ratio         - dynasty/redraft spread (future-heavy vs win-now)
      avg_age          - top-2-weighted age of top-8 players
      firsts           - future first-round picks

    Redraft grades ignore age and draft capital. They are this-season
    starter rooms plus value (redraft percentile, positional rank, elite).

    When called without league context (AI renderer, trade strategy), falls back
    to age/depth/capital/elite scoring with positional rank proxy (dynasty)
    or rank/elite/depth (redraft).

    The returned dict includes ``formula_id`` (one of "dynasty_ctx",
    "dynasty_ranks", "dynasty_base", "redraft_ctx_ranks", "redraft_ctx",
    "redraft_ranks", "redraft_base") and ``formula_weights`` so callers can
    disclose which blend produced the grade. Only "dynasty_ctx" matches the
    documented 40/25/15/12/8 legend; the fallback variants weight the same
    components differently because league percentiles aren't available.
    """
    is_redraft = str(scoring_type or "dynasty").strip().lower() == "redraft"
    top8 = players[:8]

    # Age - weight the top-2 players at 2× since they define the window
    ages_all = [_safe_float(p.get("age")) for p in top8 if p.get("age") not in (None, "")]
    if ages_all:
        weights = [2.0 if i < 2 else 1.0 for i in range(len(ages_all))]
        avg_age = sum(a * w for a, w in zip(ages_all, weights)) / sum(weights)
    else:
        avg_age = 28.0
    age_score = _age_score_for(avg_age)

    # Depth Score - positions with 2+ players worth ≥350
    pos_counts: dict[str, int] = {}
    for p in players:
        if _safe_float(p.get("value")) >= 350:
            pos = str(p.get("position") or "?").upper()
            if pos in ("QB", "RB", "WR", "TE"):
                pos_counts[pos] = pos_counts.get(pos, 0) + 1
    deep_positions = sum(1 for cnt in pos_counts.values() if cnt >= 2)
    depth_score = min(deep_positions * 25, 100)

    # Capital Score - future picks weighted (single source: the helper
    # also feeds the league capital percentile, so they cannot drift)
    capital, firsts = _pick_capital_total(future_picks)
    capital_score = min(int(capital / 3), 100)

    # Elite Core Score - players above 700
    elite_count = sum(1 for p in players if _safe_float(p.get("value")) >= 700)
    elite_score = min(elite_count * 33, 100)

    # Cliff share + top-3 concentration over the top 8 (by value, as the
    # callers sort): how much of the core's value is aged 29+, and how much
    # sits in the top 3 players. Feed the window classifier (Powerhouse
    # gate, Win-Now cliff test, Treadmill) and the roster shape tag.
    _top8_vals = [(_safe_float(p.get("value")), _safe_float(p.get("age"))) for p in top8]
    _top8_total = sum(v for v, _a in _top8_vals)
    if _top8_total > 0:
        cliff_share = sum(v for v, a in _top8_vals if a >= 29) / _top8_total
        top3_share = sum(sorted((v for v, _a in _top8_vals), reverse=True)[:3]) / _top8_total
    else:
        cliff_share = 0.0
        top3_share = 0.0

    # Roster shape tag - at most one, first match wins. Descriptive only;
    # it does not feed the grade or the window. PICK-LOADED follows the
    # same split as the window's capital tests: with league context it
    # needs a top-quartile capital percentile AND at least one surplus
    # 1st (raw totals tag every team that kept its own picks); without
    # league context the legacy absolute rule applies verbatim.
    if capital_pct_val is not None:
        _surplus_firsts = surplus_firsts_val if surplus_firsts_val is not None else 0
        _pick_loaded = capital_pct_val >= 0.75 and _surplus_firsts >= 1
    else:
        _pick_loaded = capital_score >= 67
    if _pick_loaded:
        roster_shape = "PICK-LOADED"
    elif cliff_share >= 0.40:
        roster_shape = "CLIFF RISK"
    elif top3_share >= 0.55:
        roster_shape = "TOP-HEAVY"
    elif deep_positions >= 3 and top3_share < 0.45:
        roster_shape = "DEEP"
    else:
        roster_shape = ""

    # Rank Score (used only in fallback grade when no league context)
    rank_score = 50.0
    if position_ranks and num_teams > 1:
        ranks = [v for v in position_ranks.values() if v is not None]
        if ranks:
            avg_rank = sum(ranks) / len(ranks)
            rank_score = round(100.0 * (1.0 - (avg_rank - 1.0) / (num_teams - 1.0)), 1)
            rank_score = max(0.0, min(100.0, rank_score))

    # ── Grade score ──────────────────────────────────────────────────────────────
    has_league_ctx = dynasty_pct_val >= 0.0
    dynasty_score = (dynasty_pct_val * 100) if has_league_ctx else 0.0
    redraft_score = (redraft_pct_val * 100) if has_league_ctx else 0.0
    # Each branch records its formula_id + weights so surfaces can disclose
    # WHICH formula produced a grade. "dynasty_ctx" is the documented
    # 40/25/15/12/8 blend the Teams page legend describes; the fallback
    # variants (used by the AI renderer / trade strategy without league
    # context) weight the same components differently.
    _scores = {
        "dynasty_score": dynasty_score,
        "redraft_score": redraft_score,
        "age_score": age_score,
        "elite_score": elite_score,
        "capital_score": capital_score,
        "rank_score": rank_score,
        "depth_score": depth_score,
    }
    if is_redraft:
        # This-season construction only. Age and capital do not move the letter.
        if has_league_ctx and position_ranks:
            formula_id = "redraft_ctx_ranks"
            formula_weights = {"redraft_score": 0.55, "rank_score": 0.25, "elite_score": 0.20}
        elif has_league_ctx:
            formula_id = "redraft_ctx"
            formula_weights = {"redraft_score": 0.65, "elite_score": 0.20, "depth_score": 0.15}
        elif position_ranks:
            formula_id = "redraft_ranks"
            formula_weights = {"rank_score": 0.55, "elite_score": 0.25, "depth_score": 0.20}
        else:
            formula_id = "redraft_base"
            formula_weights = {"elite_score": 0.45, "depth_score": 0.55}
    elif has_league_ctx:
        formula_id = "dynasty_ctx"  # the documented 40/25/15/12/8 formula
        formula_weights = {
            "dynasty_score": 0.40,   # long-term roster quality
            "redraft_score": 0.25,   # projected scoring NOW
            "age_score": 0.15,       # window length
            "elite_score": 0.12,     # franchise-player quality
            "capital_score": 0.08,   # rebuild resources
        }
    elif position_ranks:
        formula_id = "dynasty_ranks"
        formula_weights = {
            "age_score": 0.18,
            "depth_score": 0.13,
            "capital_score": 0.07,
            "elite_score": 0.12,
            "rank_score": 0.50,
        }
    else:
        formula_id = "dynasty_base"
        formula_weights = {
            "age_score": 0.36,
            "depth_score": 0.26,
            "capital_score": 0.14,
            "elite_score": 0.24,
        }
    total = round(sum(_scores[k] * w for k, w in formula_weights.items()), 1)

    grade = "D"
    for threshold, letter in _GRADE_THRESHOLDS:
        if total >= threshold:
            grade = letter
            break

    # ── Win window ───────────────────────────────────────────────────────────────
    if is_redraft:
        win_window = redraft_window_label(
            playoff_pct=None,
            redraft_pct=redraft_pct_val if has_league_ctx else (rank_score / 100.0),
        )
    elif has_league_ctx:
        win_window = _compute_win_window(
            avg_age=avg_age,
            firsts=firsts,
            dynasty_pct=dynasty_pct_val,
            redraft_pct=redraft_pct_val,
            dr_ratio=dr_ratio,
            elite_count=elite_count,
            capital_score=capital_score,
            cliff_share=cliff_share,
            position_ranks=position_ranks,
            num_teams=num_teams,
            capital_pct=capital_pct_val,
            surplus_firsts=surplus_firsts_val,
        )
    else:
        # Fallback for callers without league context (AI renderer, trade strategy)
        # Approximate using positional rank score as a redraft proxy
        _young = avg_age <= 27.0
        _aging = avg_age > 28.5
        _dr = dr_ratio  # may still carry meaning even in fallback
        _firsts = firsts
        # Map rank_score (0-100) to 0-1 percentile proxy
        _rank_pct = rank_score / 100.0
        win_window = _compute_win_window(
            avg_age=avg_age,
            firsts=_firsts,
            dynasty_pct=_rank_pct,    # positional rank as dynasty proxy
            redraft_pct=_rank_pct,    # same proxy for both axes in fallback
            dr_ratio=_dr,
            elite_count=elite_count,
            capital_score=capital_score,
            cliff_share=cliff_share,
            position_ranks=position_ranks,
            num_teams=num_teams,
        )

    return {
        "score": total,
        "grade": grade,
        "win_window": win_window,
        "roster_shape": roster_shape,
        "formula_id": formula_id,
        "formula_weights": dict(formula_weights),
        "breakdown": {
            "age_score": age_score,
            "depth_score": depth_score,
            "capital_score": capital_score,
            "capital_pct": round(capital_pct_val, 3) if capital_pct_val is not None else None,
            "surplus_firsts": surplus_firsts_val,
            "elite_score": elite_score,
            "rank_score": rank_score,
            "avg_age": round(avg_age, 1),
            "elite_count": elite_count,
            "cliff_share": round(cliff_share, 3),
            "top3_share": round(top3_share, 3),
            "roster_shape": roster_shape,
            "deep_positions": deep_positions,
            "dynasty_pct": round(dynasty_pct_val, 3) if has_league_ctx else None,
            "redraft_pct": round(redraft_pct_val, 3) if has_league_ctx else None,
            "dr_ratio": round(dr_ratio, 3) if has_league_ctx else None,
            "scoring_type": "redraft" if is_redraft else "dynasty",
        },
    }


# ──────────────────────────────────────────────────────────────────────────────
# Roster Depth Warning (replaces league-wide positional scarcity)
# ──────────────────────────────────────────────────────────────────────────────

# Starter-caliber thresholds now live in utils.roster_strength (shared with the
# consolidate/distribute engine so they can't drift). Aliased here to keep the
# existing private names below unchanged.
from utils.roster_strength import (
    STARTER_THRESHOLD as _STARTER_THRESHOLD,
)
from utils.roster_strength import (
    dedicated_starter_counts as _dedicated_starter_counts,
)
from utils.roster_strength import (
    derive_league_thresholds as _derive_league_thresholds,
)

# Fraction of the starter threshold at which a player's "starter weight" ramps
# from 0 up to 1. 0.80 => a player at 80% of the bar counts as nothing, at 100%
# counts fully, linear in between (see _starter_weight).
_STARTER_RAMP_FLOOR = 0.80


def _starter_weight(val: float, threshold: float) -> float:
    """Soft 'is this a starter?' membership in [0, 1] instead of a hard cutoff.

    A player at/above the threshold counts as a full starter (1.0); one within
    the ramp band just below it counts partially; below the band, 0. This keeps
    a player one point under the line from silently counting as nothing (the old
    hard >= cliff), so borderline rosters don't get jarringly binary warnings.
    """
    if threshold <= 0:
        return 1.0 if val > 0 else 0.0
    soft = threshold * _STARTER_RAMP_FLOOR
    if val >= threshold:
        return 1.0
    if val <= soft:
        return 0.0
    return (val - soft) / (threshold - soft)


def calculate_roster_depth_warning(
        viewer_roster: dict,
        model_value_lookup: dict[str, dict],
        sending_assets: list[dict],
        receiving_assets: list[dict],
        roster_positions: list[str] | None = None,
        num_teams: int = 12,
        is_sf: bool = False,
        for_partner: bool = False,
) -> dict[str, dict]:
    """
    Warn when a trade leaves the viewer dangerously thin at a position.

    With for_partner=True the same simulation runs on the trade partner's
    roster and the warning is worded in the third person ("They'll have
    no...", "Leaves them only...") so the partner panel never reads as if
    it were about the viewer.

    Simulates the post-trade roster: removes sent players, adds received players,
    then counts starter-caliber players at each affected position.

    "Starter-caliber" is judged by REDRAFT value, not dynasty value: dynasty
    value bakes in future outlook (rookie hype up, aging vets down), which is the
    wrong yardstick for "can this player start and score THIS season". Redraft
    value sits on the same 0-999.9 scale and already folds in projected points +
    role, so a productive vet counts even with low dynasty value, and a hype
    rookie with no role doesn't. Falls back to dynasty value only if the roster
    has no redraft coverage at all (e.g. before the redraft feed populates).

    Only warns when the trade both reduces depth at a position AND leaves you
    unable to fill your DEDICATED starting slots there (FLEX is fungible, so a
    WR-rich -> RB swap that still covers your WR slots stays quiet).

    Returns {pos: {before, after, need, warning, severity}} for the positions
    that trip that bar. severity: 'danger' | 'caution'
    """
    # Derive league-specific thresholds (league size + superflex aware). These
    # were previously computed and then ignored in favour of the 12-team 1QB
    # defaults; now they actually drive the counts.
    if roster_positions:
        starter_threshold, _ = _derive_league_thresholds(roster_positions, num_teams, is_sf=is_sf)
    else:
        starter_threshold = dict(_STARTER_THRESHOLD)

    # How many startable bodies you must field at each position to fill your
    # DEDICATED (position-locked) slots. FLEX is fungible and deliberately not
    # attributed here, so a lateral swap -- e.g. trading a surplus WR for an RB
    # you'll start -- stays quiet as long as you can still fill your locked WR
    # slots. Superflex counts toward QB.
    dedicated_need = _dedicated_starter_counts(roster_positions or [])

    _rd_field = "redraft_value_sf" if is_sf else "redraft_value_1qb"

    # Use redraft value when the roster has any redraft coverage; otherwise the
    # feed isn't populated, so degrade to dynasty value rather than flag the whole
    # roster as having zero startable players.
    _roster_pids = [str(p) for p in (viewer_roster.get("players") or [])]
    _use_redraft = any(
        _safe_float((model_value_lookup.get(p) or {}).get(_rd_field)) > 0
        for p in _roster_pids
    )

    def _startable_val(mv: dict) -> float:
        if _use_redraft:
            rv = _safe_float(mv.get(_rd_field))
            if rv > 0:
                return rv
            return 0.0  # tracked roster, but this player has no redraft market
        return _safe_float(mv.get("value") or mv.get("model_value") or mv.get("trade_value"))

    # Build current roster value map
    roster_values: dict[str, dict] = {}
    for spid in _roster_pids:
        mv = model_value_lookup.get(spid) or {}
        pos = str(mv.get("position") or "").upper()
        val = _startable_val(mv)
        if pos in starter_threshold and val > 0:
            roster_values[spid] = {"pos": pos, "val": val, "name": str(mv.get("name") or spid)}

    sending_ids = {str(a.get("id") or "") for a in sending_assets if a.get("id")}
    receiving_map: dict[str, dict] = {}
    for a in receiving_assets:
        pid = str(a.get("id") or "")
        pos = str(a.get("position") or "").upper()
        # Value the incoming player from the same redraft source as the roster so
        # both sides of the swap are measured on one scale; fall back to the
        # payload's value only when the player isn't in the lookup.
        mv = model_value_lookup.get(pid)
        val = _startable_val(mv) if mv else _safe_float(a.get("value"))
        if pid and pos in starter_threshold and val > 0:
            receiving_map[pid] = {"pos": pos, "val": val, "name": str(a.get("name") or pid)}

    # Identify positions actually touched by this trade
    touched_positions: set[str] = set()
    for a in sending_assets:
        pos = str(a.get("position") or "").upper()
        if pos in starter_threshold:
            touched_positions.add(pos)
    for a in receiving_assets:
        pos = str(a.get("position") or "").upper()
        if pos in starter_threshold:
            touched_positions.add(pos)

    result: dict[str, dict] = {}
    for pos in touched_positions:
        threshold = starter_threshold[pos]
        need = dedicated_need.get(pos, 0)

        # Soft starter counts (fractional near the threshold)
        before = sum(
            _starter_weight(info["val"], threshold)
            for info in roster_values.values() if info["pos"] == pos
        )

        # Simulate: remove sent, add received
        post_roster = {
            pid: info for pid, info in roster_values.items()
            if pid not in sending_ids
        }
        for pid, info in receiving_map.items():
            if info["pos"] == pos:
                post_roster[pid] = info

        after = sum(
            _starter_weight(info["val"], threshold)
            for info in post_roster.values() if info["pos"] == pos
        )

        # Only warn when THIS trade actually reduces depth at the position.
        # Acquiring (or not touching) a position never triggers a depth warning.
        if after >= before - 1e-9:
            continue

        # ...and only when you can no longer fill your DEDICATED starting slots
        # at that position. If you still have enough startable bodies to cover
        # your locked slots (e.g. 2 WR left for 2 WR slots after moving a third),
        # the trade is a lateral position swap, not a depth loss -- stay quiet.
        # The FLEX that would otherwise inflate the need is fungible and can be
        # filled by the player you acquired.
        if need <= 0 or after >= need:
            continue

        before_n = int(round(before))
        after_n = int(round(after))

        # Pre-existing thinness isn't this trade's fault: if you didn't have a
        # full starter-caliber body here to begin with, trading the marginal one
        # away (usually for value) shouldn't raise a depth alarm.
        if before_n <= 0:
            continue

        _slots = "slot" if need == 1 else "slots"
        if after_n <= 0:
            _who = "They'll" if for_partner else "You'll"
            warning = f"{_who} have no starter-caliber {pos} for {need} starting {_slots}"
            severity = "danger"
        else:
            _whom = "them" if for_partner else "you"
            warning = f"Leaves {_whom} only {after_n} starter-caliber {pos} for {need} starting {_slots}"
            severity = "caution"

        result[pos] = {
            "before": before_n,
            "after": after_n,
            "need": need,
            "warning": warning,
            "severity": severity,
        }

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Trade Suggestions Context
# ──────────────────────────────────────────────────────────────────────────────

def build_trade_suggestions_context(
        ctx: dict,
        viewer_roster_id: str,
) -> dict | None:
    """
    Build context for proactive trade suggestions.

    Identifies the viewer's positional needs/surplus, then finds leaguemates
    with complementary surpluses/needs and specific player targets.
    """
    rosters = ctx.get("rosters") or []
    roster = next((r for r in rosters if str(r.get("roster_id")) == str(viewer_roster_id)), None)
    if not roster:
        return None

    scoring_type = ctx_scoring_type(ctx)
    is_redraft = scoring_type == "redraft"
    model_value_lookup = build_model_value_lookup(
        ctx.get("model_value_table") or [],
        is_sf=_ctx_is_sf(ctx),
        scoring_type=scoring_type,
    )
    roster_map = ctx.get("roster_map") or {}
    # Draft picks are not tradable in redraft. Provider ctx often still carries
    # synthesized future-pick rows (Sleeper builds them for every league).
    picks_by_roster = {} if is_redraft else (ctx.get("picks_by_roster") or {})

    def _roster_pos_totals(r: dict) -> dict[str, float]:
        totals: dict[str, float] = {pos: 0.0 for pos in _SCARCITY_POSITIONS}
        for pid in r.get("players") or []:
            spid = str(pid)
            mv = model_value_lookup.get(spid) or {}
            pos = str(mv.get("position") or "").upper()
            if pos in _SCARCITY_POSITIONS:
                totals[pos] += _safe_float(mv.get("value") or mv.get("model_value") or mv.get("trade_value"))
        return totals

    def _roster_top_players(r: dict, pos: str, exclude_ids: set[str] | None = None) -> list[dict]:
        out = []
        for pid in r.get("players") or []:
            spid = str(pid)
            mv = model_value_lookup.get(spid) or {}
            p_pos = str(mv.get("position") or "").upper()
            if p_pos != pos:
                continue
            if exclude_ids and spid in exclude_ids:
                continue
            val = _safe_float(mv.get("value") or mv.get("model_value") or mv.get("trade_value"))
            if val > 0:
                out.append({
                    "id": spid, "name": str(mv.get("name") or spid),
                    "value": round(val, 1), "position": pos, "age": mv.get("age"),
                })
        return sorted(out, key=lambda x: x["value"], reverse=True)

    n_teams = max(len(rosters), 1)
    viewer_totals = _roster_pos_totals(roster)
    viewer_player_ids = {str(pid) for pid in roster.get("players") or []}

    # Rank every roster by positional total (1 = best)
    roster_totals_map = {str(r.get("roster_id") or ""): _roster_pos_totals(r) for r in rosters}

    # Project the viewer's upcoming picks to actual rookies using the live rankings table.
    # Pick slot = standings rank of original owner (worst record = 1.01, etc.).
    # Supports both 1QB (value_1qb) and SF (value_sf).
    viewer_rid = str(viewer_roster_id)
    # Keeper legality (iteration 2): a designated keeper is
    # untradeable, so he can never fund a suggestion package or a
    # gate repair on this surface either. The Trade Hub archetype
    # engine shipped this bug (locked players offered from its own
    # pools); here the pools and the repair list are filtered, with a
    # hard backstop where each partner's deal is assembled. Fail
    # closed when this is a limited-keeper format whose designations
    # cannot be resolved: no packages are built at all.
    _locked_viewer_ids: set = set()
    _locked_by_rid2: dict = {}
    _keeper_fail_closed = False
    try:
        from utils.league_rules import keeper_locked_by_roster as _klbr2
        from dashboard_services.keeper_core import keeper_limit as _klimit2
        _locked_map2 = _klbr2(ctx) or {}
        _locked_viewer_ids = {
            str(p) for p in (_locked_map2.get(viewer_rid) or ())}
        # Iteration 3: partner-side locks for GET-side legality.
        _locked_by_rid2 = {
            str(rid): {str(p) for p in (ids or ())}
            for rid, ids in _locked_map2.items()}
        if _klimit2(ctx) is not None and not _locked_map2:
            _keeper_fail_closed = True
    except Exception:
        _locked_viewer_ids, _keeper_fail_closed = set(), False
        _locked_by_rid2 = {}
    viewer_picks_list = picks_by_roster.get(viewer_rid, [])
    from datetime import datetime as _dt
    _cur_yr = _dt.now().year
    _league_type = str(ctx.get("league_type") or "1qb").lower()

    # Sorted rookie rankings from ctx (already ordered by overall_rank asc)
    _rookie_rankings: list[dict] = sorted(
        ctx.get("rookie_rankings") or [],
        key=lambda r: int(r.get("overall_rank") or 999),
    )
    # For SF use sf value, otherwise 1qb value
    _val_key = "value_sf" if _league_type == "sf" else "value_1qb"

    # Build pick-slot map: for each season+round, rank original owners by record
    # (worst record = slot 1 = earliest pick in that round)
    _standings_map = ctx.get("standings_map") or {}

    def _win_pct(rid: str) -> float:
        s = _standing_dict(_standings_map, rid)
        w = _safe_float(s.get("wins") or s.get("W") or s.get("Wins") or 0)
        l = _safe_float(s.get("losses") or s.get("L") or s.get("Losses") or 0)
        t = _safe_float(s.get("ties") or s.get("T") or s.get("Ties") or 0)
        if (w + l + t) <= 0:
            # Production standings_map is seed ints -- fall back to roster settings.
            rec, _, _ = _record_pf_pa_for_roster(ctx, str(rid))
            parts = str(rec or "").replace("–", "-").split("-")
            try:
                w = float(parts[0]) if parts else 0.0
                l = float(parts[1]) if len(parts) > 1 else 0.0
                t = float(parts[2]) if len(parts) > 2 else 0.0
            except (TypeError, ValueError):
                w = l = t = 0.0
        # Ties count half a win; the old W/(W+L) read a tie as a loss.
        return _record_win_pct(w, l, t) if (w + l + t) > 0 else 0.5

    # Group all picks (across all rosters) by season+round to assign slots
    _all_picks_flat: list[dict] = []
    for _rid, _plist in picks_by_roster.items():
        for _pk in _plist:
            _all_picks_flat.append({**_pk, "current_owner": _rid})

    _slot_cache: dict[tuple, dict[str, int]] = {}  # (season,round) -> {original_owner: slot}

    def _get_slot(season: int, rnd: int, original_owner: str) -> int:
        key = (season, rnd)
        if key not in _slot_cache:
            picks_for_rnd = [p for p in _all_picks_flat
                             if p.get("season") == season and p.get("round") == rnd]
            unique_owners = list({str(p.get("original_owner", "")) for p in picks_for_rnd})
            # Sort worst record first → they get the earliest pick slot
            unique_owners.sort(key=lambda r: _win_pct(r))
            _slot_cache[key] = {o: i + 1 for i, o in enumerate(unique_owners)}
        return _slot_cache[key].get(str(original_owner), len(rosters))

    _pick_pos_credits: dict[str, float] = {}
    _projected_picks: list[dict] = []
    for _rnd in [1, 2]:
        _rnd_picks = sorted(
            [p for p in viewer_picks_list
             if p.get("round") == _rnd and int(p.get("season", 0)) <= _cur_yr + 1],
            key=lambda p: (p.get("season", 9999), _get_slot(
                int(p.get("season", _cur_yr)), _rnd, p.get("original_owner", "")
            )),
        )
        for _pk in _rnd_picks:
            _season = int(_pk.get("season", _cur_yr))
            _slot   = _get_slot(_season, _rnd, _pk.get("original_owner", ""))
            # For R1 the rookie index = slot-1; for R2 offset past all R1 rookies
            _rookie_base = 0 if _rnd == 1 else len(rosters)
            _rookie_idx  = _rookie_base + _slot - 1
            if _rookie_idx < len(_rookie_rankings):
                _proj = _rookie_rankings[_rookie_idx]
                _pos  = str(_proj.get("position", "")).upper()
                _val  = float(_proj.get(_val_key) or _proj.get("value_1qb") or 0)
                if _pos in _SCARCITY_POSITIONS:
                    _pick_pos_credits[_pos] = _pick_pos_credits.get(_pos, 0.0) + _val
                _projected_picks.append({
                    "season":    _season,
                    "round":     _rnd,
                    "slot":      _slot,
                    "proj_name": _proj.get("name", ""),
                    "proj_pos":  _pos,
                    "proj_val":  round(_val, 1),
                })
            else:
                _projected_picks.append({"season": _season, "round": _rnd, "slot": _slot})

    if _pick_pos_credits:
        viewer_totals = {
            pos: viewer_totals.get(pos, 0.0) + _pick_pos_credits.get(pos, 0.0)
            for pos in _SCARCITY_POSITIONS
        }
        roster_totals_map[viewer_rid] = viewer_totals
    pos_rank_map: dict[str, dict[str, int]] = {}  # rid -> {pos -> rank}
    for pos in _SCARCITY_POSITIONS:
        sorted_rids = sorted(
            roster_totals_map.keys(),
            key=lambda rid: roster_totals_map[rid].get(pos, 0.0),
            reverse=True,
        )
        for i, rid in enumerate(sorted_rids, start=1):
            pos_rank_map.setdefault(rid, {})[pos] = i

    viewer_ranks = pos_rank_map.get(viewer_rid, {})  # kept for ordering / context only

    # ── Starter-gap need model ─────────────────────────────────────────────────
    # A position is a NEED when you can't field your starters there (fewer
    # startable players than the league's starting slots), and a tradeable
    # SURPLUS when you roster a startable player beyond your slots. This matches
    # how managers think ("I need a starting RB") far better than ranking
    # positional value *totals*, which flex depth inflates - a team with three
    # flex WRs and no starter now correctly reads as a WR need, not a surplus.
    from utils.player_tiers import (
        roster_position_counts,
        startable_surplus,
        starter_gap_needs,
    )
    _ng_starter_thr, _ng_depth_floor = _derive_league_thresholds(ctx.get("roster_positions") or [], n_teams)

    def _roster_counts(r: dict) -> dict:
        return roster_position_counts(
            (
                (str((model_value_lookup.get(str(pid)) or {}).get("position") or ""),
                 _safe_float((model_value_lookup.get(str(pid)) or {}).get("value")))
                for pid in (r.get("players") or [])
            ),
            _ng_starter_thr,
        )

    _counts_by_rid = {str(r.get("roster_id") or ""): _roster_counts(r) for r in rosters}
    viewer_counts = _counts_by_rid.get(viewer_rid) or _roster_counts(roster)
    viewer_needs = starter_gap_needs(viewer_counts, _ng_depth_floor)
    viewer_surplus = startable_surplus(viewer_counts, _ng_depth_floor)

    # ── Wave 2 PR 3: shared trade-partner model ─────────────────────
    # The October sole-starter closure is replaced by
    # dashboard_services.trade_partner_checks (spec 3.2 checks 1,2,3,5,6
    # + 3.3 conditioned acceptance): surplus-by-format, partner
    # viability with QB-back repair, headline caliber, contention
    # against the true playoff line, and the bye-collision flag. Role
    # states / projections are consumed fail-soft: absent layers fall
    # back to the value bars above (the pre-Wave-2 definition).
    from dashboard_services import trade_partner_checks as _tpc

    _tp_positions = ("QB", "RB", "WR", "TE")
    _tp_requirements = {
        pos: int(_ng_depth_floor.get(pos, 0)) for pos in _tp_positions
    }
    _tp_value_bars = {
        pos: float(_ng_starter_thr.get(pos, 350)) for pos in _tp_positions
    }
    try:
        _tp_week = int(ctx.get("current_week") or ctx.get("week") or 0)
    except (TypeError, ValueError):
        _tp_week = 0
    _tp_role_states: dict = {}
    _tp_projections: dict = {}
    try:
        from utils.role_state import _week_projections as _rs_week_proj
        from utils.role_state import get_role_states as _rs_get
        _tp_role_states = _rs_get(ctx, _tp_week) or {}
        _tp_projections = _rs_week_proj(ctx, _tp_week) or {}
    except Exception:
        _tp_role_states, _tp_projections = {}, {}
    _tp_players_payload = ctx.get("players") or {}

    def _tp_infos(r: dict) -> list:
        out = []
        for pid in (r or {}).get("players") or []:
            spid = str(pid)
            mv = model_value_lookup.get(spid) or {}
            pos = str(mv.get("position") or "").upper()
            if pos not in _tp_positions:
                continue
            _meta = _tp_players_payload.get(spid) or {}
            out.append({
                "id": spid, "player_id": spid,
                "name": str(mv.get("name") or spid),
                "position": pos,
                "value": _safe_float(
                    mv.get("value") or mv.get("model_value")
                    or mv.get("trade_value")),
                "age": mv.get("age"),
                "team": str(_meta.get("team") or mv.get("team") or ""),
            })
        return out

    _tp_infos_by_rid = {
        str(r.get("roster_id") or ""): _tp_infos(r) for r in rosters
    }
    _tp_viewer_infos = _tp_infos_by_rid.get(viewer_rid) or _tp_infos(roster)
    # Repair candidates exclude designated keepers: a repair that
    # spends a locked player is not a repair (iteration 2).
    _tp_repair_infos = [
        i for i in _tp_viewer_infos
        if str(i.get("id")) not in _locked_viewer_ids
    ]
    _tp_bye_by_team: dict = {}
    for _pid2, _meta2 in _tp_players_payload.items():
        if not isinstance(_meta2, dict):
            continue
        _tm = str(_meta2.get("team") or "").upper()
        _bw = _meta2.get("bye_week") or _meta2.get("byeWeek")
        if _tm and _bw:
            try:
                _tp_bye_by_team[_tm] = int(_bw)
            except (TypeError, ValueError):
                pass
    _tp_rules = ctx.get("_league_rules") or {}
    _tp_contention_by_rid: dict = {}

    def _tp_contention(rid: str, r: dict) -> dict:
        """Partner contention class (check 5), cached per roster."""
        if rid in _tp_contention_by_rid:
            return _tp_contention_by_rid[rid]
        try:
            _rec, _pf, _pa = _record_pf_pa_for_roster(ctx, rid, r)
            _all_pf = []
            for _r2 in rosters:
                _rec2, _pf2, _pa2 = _record_pf_pa_for_roster(
                    ctx, str(_r2.get("roster_id") or ""), _r2)
                _all_pf.append((_pf2, _rec2))
            _pct = (
                sum(1 for _v, _ in _all_pf if _v <= _pf) / len(_all_pf)
                if _all_pf else 0.5
            )
            _seed = None
            _gb = None
            _pt = _tp_rules.get("playoff_teams")
            _src = str(_tp_rules.get("source") or "")
            if _pt and _src and _src != "default_unverified":
                _stand = sorted(
                    _all_pf,
                    key=lambda t: (
                        _tpc.parse_record(t[1])[0]
                        + 0.5 * _tpc.parse_record(t[1])[2],
                        t[0]),
                    reverse=True,
                )
                _my_w = (_tpc.parse_record(_rec)[0]
                         + 0.5 * _tpc.parse_record(_rec)[2])
                for _i, (_pf3, _rec3) in enumerate(_stand):
                    if (_tpc.parse_record(_rec3)[0]
                            + 0.5 * _tpc.parse_record(_rec3)[2] == _my_w
                            and _pf3 == _pf):
                        _seed = _i + 1
                        break
                _cut_i = min(int(_pt), len(_stand)) - 1
                if _cut_i >= 0:
                    _cut_w = (_tpc.parse_record(_stand[_cut_i][1])[0]
                              + 0.5 * _tpc.parse_record(_stand[_cut_i][1])[2])
                    _gb = max(0.0, _cut_w - _my_w)
            _cls = _tpc.classify_contention(
                record=_rec, pf=_pf, pf_percentile=_pct, seed=_seed,
                games_behind_cut=_gb,
                playoff_teams=(int(_pt) if _pt else None),
                rules_source=_src or None,
            )
        except Exception:
            _cls = {"class": "bubble", "win_pct": 0.5,
                    "pf_percentile": 0.5, "basis": "record_pf"}
        _tp_contention_by_rid[rid] = _cls
        return _cls

    def _tp_evaluate(partner_roster: dict, target: dict, package: list) -> dict:
        return _tpc.evaluate_package(
            partner_players=_tp_infos_by_rid.get(
                str(partner_roster.get("roster_id") or ""), []),
            viewer_players=_tp_viewer_infos,
            send=list(package or []),
            receive=[target],
            requirements=_tp_requirements,
            role_states=_tp_role_states or None,
            projections=_tp_projections or None,
            value_bars=_tp_value_bars,
            is_dynasty_or_keeper=not is_redraft,
        )

    def _tp_gate(partner_roster: dict, target: dict, package: list):
        """Checks 1-3 as a gate with QB-back repair (check 2).

        Returns (ok, package): a failing package whose only shortfall
        is at the target's own position is repaired with the viewer's
        cheapest spare startable there; the repaired package must stay
        inside the fairness band or the deal is dropped, never pitched
        broken.
        """
        if _keeper_fail_closed:
            return False, package
        # A package already carrying a designated keeper fails before
        # any evaluation runs (the ban is never fail-soft).
        if any(str(p.get("id")) in _locked_viewer_ids
               for p in (package or [])):
            return False, package
        # GET-side (iteration 3): the target himself is a designated
        # keeper on the partner's roster — untradeable, deal fails.
        _partner_locked = _locked_by_rid2.get(
            str(partner_roster.get("roster_id") or ""), ())
        if str(target.get("id") or target.get("player_id") or "") \
                in _partner_locked:
            return False, package
        try:
            _ev = _tp_evaluate(partner_roster, target, package)
        except Exception:
            return True, package  # fail soft: never block on a bug here
        if _ev["viable"] and _ev["headline_ok"] \
                and _ev.get("give_caliber_ok", True):
            return True, package
        # Give-side caliber (check 3b) is not repairable and must be
        # consulted here exactly as gate_package consults it
        # (iteration 5): this gate used to check only viable +
        # headline_ok, so a Kyren Williams + DJ Moore package for
        # Matthew Golden passed on this surface while the shared gate
        # dropped the same shape everywhere else.
        if not _ev.get("give_caliber_ok", True):
            return False, package
        _tpos = str(target.get("position") or "").upper()
        if set(_ev["shortfalls"].keys()) != {_tpos}:
            return False, package
        try:
            _repair = _tpc.find_repair_player(
                viewer_players=_tp_repair_infos,
                send=list(package or []), position=_tpos,
                viewer_requirements=_tp_requirements,
                role_states=_tp_role_states or None,
                projections=_tp_projections or None,
                value_bars=_tp_value_bars,
            )
        except Exception:
            _repair = None
        if _repair is None:
            return False, package
        if is_redraft and _serious_injury(str(_repair.get("id"))):
            return False, package
        _repaired = list(package or []) + [{
            "id": _repair["player_id"], "name": _repair.get("name", ""),
            "value": _repair["value"], "position": _repair["position"],
            "age": _repair.get("age"),
        }]
        try:
            _ev2 = _tp_evaluate(partner_roster, target, _repaired)
        except Exception:
            return False, package
        if not (_ev2["viable"] and _ev2["headline_ok"]
                and _ev2.get("give_caliber_ok", True)):
            return False, package
        _give = sum(_safe_float(p.get("value")) for p in _repaired)
        _get = _safe_float(target.get("value"))
        if _give <= 0 or _get <= 0:
            return False, package
        if not (_tpc.FAIR_BAND_MIN
                <= _tpc.fairness_ratio(_give, _get)
                and _give / _get <= _tpc.FAIR_BAND_MAX):
            return False, package
        return True, _repaired

    def _serious_injury(pid: str) -> bool:
        """True when the player's current status means he cannot play any
        time soon (IR/PUP/NFI/suspended/OUT/DOUBTFUL). Seriously-injured
        players are never trade targets here: pricing a deal on full
        value for a player who cannot play is bad advice on every surface
        that reads this context. First non-empty status wins, scanning
        the same sources the Front Office injury map uses."""
        for src in (ctx.get("players") or {}, ctx.get("players_index") or {},
                    ctx.get("players_map") or {}):
            if not isinstance(src, dict):
                continue
            info = src.get(str(pid)) or {}
            if not isinstance(info, dict):
                continue
            raw = str(info.get("injury_status") or info.get("status") or "").strip().upper()
            if raw:
                return raw in (
                    "IR", "PUP", "NFI", "SUSP", "SUS", "OUT", "DOUBTFUL", "NA", "O", "D",
                )
        return False

    # League averages for context only
    league_avg: dict[str, float] = {}
    for pos in _SCARCITY_POSITIONS:
        vals = [roster_totals_map[rid].get(pos, 0.0) for rid in roster_totals_map]
        league_avg[pos] = sum(vals) / len(vals) if vals else 0.0

    # Viewer's competitive direction -- used to bias which targets fit. Computed
    # once up front (also reused for the return payload) so the partner loop can
    # reward direction-appropriate acquisitions.
    viewer_team_ctx = build_team_gm_context(ctx, viewer_roster_id) or {}
    viewer_direction = viewer_team_ctx.get("direction") or "balanced"

    def _direction_age_fit(direction: str, targets: list[dict]) -> float:
        """A small (+/-1) nudge on the suggestion score based on how well the age
        profile of what the viewer would ACQUIRE fits their window. Contenders
        want proven now (raw youth pays off too slowly); rebuilders want youth.
        Neutral when direction is balanced or ages are unknown."""
        ages = [_safe_float(t.get("age")) for t in targets if t.get("age") not in (None, "", 0)]
        if not ages:
            return 0.0
        avg_age = sum(ages) / len(ages)
        d = (direction or "").lower()
        if "rebuild" in d or "sell" in d:
            return max(-1.0, min(1.0, (26.0 - avg_age) * 0.20))   # younger = better
        if "contend" in d or "win" in d or "buy" in d:
            return max(-1.0, min(0.5, (avg_age - 23.0) * 0.15))    # penalize raw youth
        return 0.0

    # Roster-aware consolidation ceiling, shared with the archetype engine so both
    # suggestion surfaces steer a flex-only team to a pure starter (never an
    # unrealistic elite reach) and a starter-rich team to an elite.
    from utils.player_tiers import (
        ceiling_needs,
        consolidate_target_allowed,
        pos_category,
        positional_ranks,
    )
    _pt_ranks = positional_ranks(model_value_lookup)
    _pt_starter_thr = _ng_starter_thr  # same thresholds as the need model
    _pt_viewer_best: dict[str, tuple[int, float]] = {}
    for _vp in (roster.get("players") or []):
        _mv = model_value_lookup.get(str(_vp)) or {}
        _vpos = str(_mv.get("position") or "").upper()
        _vrk = _pt_ranks.get(str(_vp))
        if _vpos in _SCARCITY_POSITIONS and _vrk and (_vpos not in _pt_viewer_best or _vrk < _pt_viewer_best[_vpos][0]):
            _pt_viewer_best[_vpos] = (_vrk, _safe_float(_mv.get("value")))

    # Ceiling needs (tiered): positions where the viewer fields a starter but has
    # no elite - a "want an upgrade" for contenders, distinct from a roster hole.
    _viewer_best_cat = {
        _p: pos_category(_p, _b[0], _b[1], _pt_starter_thr) for _p, _b in _pt_viewer_best.items()
    }
    viewer_ceiling_needs = ceiling_needs(viewer_counts, _viewer_best_cat, _ng_depth_floor)

    def _target_tier_ok(target: dict) -> bool:
        """Apply the shared consolidation ceiling to a candidate acquisition."""
        _tpos = str(target.get("position") or "").upper()
        _tcat = pos_category(_tpos, _pt_ranks.get(str(target.get("id"))), target.get("value"), _pt_starter_thr)
        _best = _pt_viewer_best.get(_tpos)
        _bcat = pos_category(_tpos, _best[0], _best[1], _pt_starter_thr) if _best else "depth"
        return consolidate_target_allowed(_tcat, _bcat)

    def _cheap_partner_direction(pr: dict, prid: str) -> str:
        """Partner's competitive direction without a full GM-context build.
        Reuses the already-built model value lookup so this stays cheap inside
        the per-partner loop."""
        try:
            _pp = summarize_roster_players(
                roster=pr,
                players_index=ctx.get("players_index") or {},
                players_map=ctx.get("players_map") or {},
                model_value_lookup=model_value_lookup,
            )
            _ppicks = (picks_by_roster or {}).get(prid, [])
            _pset = pr.get("settings") or {}
            return detect_team_direction(
                _pp, _ppicks, scoring_type=scoring_type,
                wins=_safe_int(_pset.get("wins")) or None,
                losses=_safe_int(_pset.get("losses")) or None,
            )
        except Exception:
            return "balanced"

    def _gettability_score(t: dict, partner_roster: dict, pos: str, partner_direction: str) -> float:
        """0-1 score for how likely the partner is to move this player.
        Depth pieces move; cornerstones don't. Rebuilding teams move veterans;
        contenders hold win-now pieces and discount raw youth coming back."""
        _ordered = _roster_top_players(partner_roster, pos)
        _rank = next(
            (i + 1 for i, pl in enumerate(_ordered) if str(pl.get("id")) == str(t.get("id"))),
            len(_ordered) + 1,
        )
        score = min(1.0, 0.2 + (_rank - 1) * 0.267)  # 1st=0.2 … 4th+=1.0
        _age = t.get("age")
        try:
            _age_f = float(_age) if _age not in (None, "") else None
        except (TypeError, ValueError):
            _age_f = None
        _d = (partner_direction or "").lower()
        _rebuilding = any(k in _d for k in ("rebuild", "retool", "sell"))
        _contending = any(k in _d for k in ("contend", "win", "buy"))
        if _age_f is not None:
            if _rebuilding and _age_f >= 28:
                score += 0.3
            elif _contending and _age_f <= 24:
                score -= 0.2
        # Contention window (check 5): sellers move starters,
        # contenders hold them — read against the true playoff line
        # when the Wave 1 record is verified.
        _cont = _tp_contention_by_rid.get(
            str(partner_roster.get("roster_id") or ""))
        if _cont:
            score += _tpc.contention_gettability_adj(_cont)
        return max(0.0, min(1.0, score))

    def _assign_target_tier(t: dict, partner_roster: dict) -> str:
        """elite = their best at the position; buy_low = falling in the
        rankings (7d rank change); realistic = everything else."""
        _tpos = str(t.get("position") or "").upper()
        _ordered = _roster_top_players(partner_roster, _tpos)
        if _ordered and str(_ordered[0].get("id")) == str(t.get("id")):
            return "elite"
        _mv = model_value_lookup.get(str(t.get("id"))) or {}
        try:
            _rc = _mv.get("rank_change_7d")
            if _rc is not None and float(_rc) < -2:
                return "buy_low"
        except (TypeError, ValueError):
            pass
        return "realistic"

    def _score_candidates(pool6: list, partner_roster: dict, pos: str, partner_direction: str) -> list:
        """Expand the target pool (top 6 by value) and rank by gettability:
        60% how movable the player is, 40% normalized value. Returns
        [(score, player)] sorted best-first. The gettability score is
        stamped onto the player dict so partner ranking can use it too
        (previously computed here and then thrown away)."""
        _pmax = max([_safe_float(t.get("value")) for t in pool6], default=0.0)
        _scored: list = []
        for t in pool6:
            _g = _gettability_score(t, partner_roster, pos, partner_direction)
            t["gettability"] = round(_g, 3)
            _nv = (_safe_float(t.get("value")) / _pmax) if _pmax > 0 else 0.0
            _scored.append((0.6 * _g + 0.4 * _nv, t))
        _scored.sort(key=lambda x: x[0], reverse=True)
        return _scored

    # Frontier 8 (owner pricing memory): when the caller stamped
    # the owner's account key on the ctx (the assistant does), her
    # remembered pricing statements bind this build: never-offer
    # players veto any package that spends them, and named players
    # reprice at her stated premium/discount. No key, no signals:
    # the site's own surfaces price on the model alone.
    _owner_signals = {"never_offer": {}, "boost": {}, "discount": {}}
    try:
        _acct = ctx.get("owner_account_key")
        if _acct:
            from dashboard_services.assistant.store import (
                list_preferences as _list_prefs,
            )
            from utils.owner_pricing import (
                parse_owner_pricing as _parse_owner,
            )
            _name_map = {}
            for _opid, _omv in (model_value_lookup or {}).items():
                _oname = str((_omv or {}).get("name") or "").strip().lower()
                if _oname:
                    _name_map[_oname] = str(_opid)
            _owner_signals = _parse_owner(
                _list_prefs(_acct), _name_map,
                league_id=ctx.get("resolved_league_id"))
    except Exception:
        _owner_signals = {"never_offer": {}, "boost": {}, "discount": {}}

    # Find best trade partners
    partners = []
    _direction_by_rid: dict = {}
    _record_by_rid: dict = {}
    for r in rosters:
        rid = str(r.get("roster_id") or "")
        if rid == viewer_rid:
            continue

        partner_counts = _counts_by_rid.get(rid) or _roster_counts(r)
        partner_needs = starter_gap_needs(partner_counts, _ng_depth_floor)
        partner_surplus = startable_surplus(partner_counts, _ng_depth_floor)

        # Score compatibility: viewer's surplus matches partner's need and vice versa
        match_score = 0
        mutual_surplus_need = []
        for pos in viewer_surplus:
            if pos in partner_needs:
                match_score += 2
                mutual_surplus_need.append(pos)
        for pos in partner_surplus:
            if pos in viewer_needs:
                match_score += 2

        if match_score == 0:
            continue

        # ---- Logical trade construction: cheapest sufficient, not best-for-best.
        # A GM fills a need at the lowest cost: the cheapest partner player who
        # actually solves the problem, paid for with the cheapest fair package
        # assembled from bench surplus. The starting lineup is never gutted to
        # fund a trade: only players beyond the dedicated starting slots move.
        def _startable(players: list, pos: str) -> list:
            bar = _ng_starter_thr.get(pos, 350)
            # In redraft a seriously-injured player is not a trade chip:
            # no partner pays for a player who cannot play this season.
            return [
                pl for pl in players
                if pl.get("value", 0) >= bar
                and not (is_redraft and _serious_injury(str(pl.get("id"))))
            ]

        def _bench_pool(positions) -> list:
            """Startable players beyond the starting slots, cheapest first.

            Designated keepers are excluded before the surplus count:
            an untradeable player is not sendable depth, and counting
            him would both offer him (when cheapest) and shrink the
            pool by crediting his slot to the tradeable surplus.
            """
            if _keeper_fail_closed:
                return []
            pool: list = []
            for pos in positions:
                slots = _ng_depth_floor.get(pos, 1)
                starters = [
                    pl for pl in _startable(_roster_top_players(roster, pos), pos)
                    if str(pl.get("id")) not in _locked_viewer_ids
                ]
                n_sendable = max(0, len(starters) - slots)
                pool.extend(sorted(starters, key=lambda pl: pl["value"])[:n_sendable])
            return sorted(pool, key=lambda pl: pl["value"])

        def _fairest_package(pool: list, target_val: float, max_pieces: int = 3):
            """Cheapest-first prefixes; keep the one closest to fair value."""
            best: list = []
            best_fair = 0.0
            running = 0.0
            for i, pl in enumerate(pool):
                if i >= max_pieces:
                    break
                running += pl["value"]
                if running <= 0 or target_val <= 0:
                    continue
                fair = min(running, target_val) / max(running, target_val)
                if fair > best_fair:
                    best_fair, best = fair, pool[: i + 1]
            return best, round(best_fair, 3)

        is_package_trade = False
        deal = None  # (fairness, target, package)

        # Path 1: fill a real starter-gap need. Most urgent need first; at each,
        # rank the partner's top-6 by gettability (how movable the player is)
        # blended with value, and take the first one a fair bench package can
        # buy. Never default to their best player when a gettable one solves it.
        partner_direction = _cheap_partner_direction(r, rid)
        _direction_by_rid[rid] = partner_direction
        _tp_contention(rid, r)
        _prec, _, _ = _record_pf_pa_for_roster(ctx, rid, r)
        _record_by_rid[rid] = _prec
        need_pool = _bench_pool([p for p in viewer_surplus if p in partner_needs])
        if need_pool:
            for pos in viewer_needs:
                if pos not in partner_surplus:
                    continue
                _pool6 = _roster_top_players(r, pos, exclude_ids=viewer_player_ids)[:6]
                _bar = _ng_starter_thr.get(pos, 350)
                _cands = [
                    t for t in _pool6
                    if _safe_float(t.get("value")) >= _bar and _target_tier_ok(t)
                    and not _serious_injury(str(t.get("id")))
                ]
                for _, cand in _score_candidates(_cands, r, pos, partner_direction)[:3]:
                    package, fair = _fairest_package(need_pool, cand["value"])
                    if fair >= 0.80:
                        _ok, package = _tp_gate(r, cand, package)
                        if not _ok:
                            continue
                        deal = (fair, cand, package)
                        break
                if deal is not None:
                    break

        # Path 2: surplus liquidation. No gap need, but the viewer holds surplus
        # the partner can use: target the cheapest genuine upgrade at a weaker
        # position (better than what the viewer already starts), funded from
        # bench surplus across all surplus positions.
        if deal is None and mutual_surplus_need:
            weaker_positions = sorted(
                [pos for pos in _SCARCITY_POSITIONS if pos not in viewer_surplus],
                key=lambda pos: viewer_ranks.get(pos, n_teams), reverse=True,
            )
            if not weaker_positions:
                weaker_positions = list(_SCARCITY_POSITIONS)
            pool = _bench_pool(list(viewer_surplus))
            if pool:
                upgrade_cands: list = []
                for pos in weaker_positions:
                    vbest = _pt_viewer_best.get(pos)
                    viewer_best_val = vbest[1] if vbest else 0.0
                    _pool6 = _roster_top_players(r, pos, exclude_ids=viewer_player_ids)[:6]
                    _ok = [
                        t for t in _pool6
                        if t.get("value", 0) >= 350
                        and _target_tier_ok(t)
                        and t["value"] > viewer_best_val
                        and not _serious_injury(str(t.get("id")))
                    ]
                    upgrade_cands.extend(_score_candidates(_ok, r, pos, partner_direction)[:3])
                for _, cand in sorted(upgrade_cands, key=lambda x: x[0], reverse=True):
                    package, fair = _fairest_package(pool, cand["value"])
                    if fair >= 0.80:
                        _ok, package = _tp_gate(r, cand, package)
                        if not _ok:
                            continue
                        deal = (fair, cand, package)
                        is_package_trade = True
                        break

        # Path 3: ceiling upgrade. No starter hole and no mutual surplus
        # match, but the viewer fields no elite at a position where this
        # partner holds surplus: pay from bench surplus (any position)
        # for the cheapest genuine upgrade over the viewer's best there.
        # Ceiling needs were previously computed and never used. Sellers
        # and rebuilders are skipped: this is a contender's move.
        if deal is None and viewer_ceiling_needs and partner_surplus:
            _vd = (viewer_direction or "").lower()
            if "rebuild" not in _vd and "sell" not in _vd:
                _ceil_pool = _bench_pool(list(viewer_surplus))
                if _ceil_pool:
                    _ceil_cands: list = []
                    for pos in viewer_ceiling_needs:
                        if pos not in partner_surplus:
                            continue
                        _vbest = _pt_viewer_best.get(pos)
                        _vbest_val = _vbest[1] if _vbest else 0.0
                        _pool6c = _roster_top_players(r, pos, exclude_ids=viewer_player_ids)[:6]
                        _okc = [
                            t for t in _pool6c
                            if t.get("value", 0) > _vbest_val
                            and _target_tier_ok(t)
                            and not _serious_injury(str(t.get("id")))
                        ]
                        _ceil_cands.extend(_score_candidates(_okc, r, pos, partner_direction)[:3])
                    for _, candc in sorted(_ceil_cands, key=lambda x: x[0], reverse=True):
                        packagec, fairc = _fairest_package(_ceil_pool, candc["value"])
                        if fairc >= 0.80:
                            _ok, packagec = _tp_gate(r, candc, packagec)
                            if not _ok:
                                continue
                            deal = (fairc, candc, packagec)
                            is_package_trade = True
                            break

        # Second deal with the same partner, for a different need, paid
        # from what the primary package did not use. Surfaced as alt_deal
        # on the partner entry so existing consumers (one entry per
        # partner) are undisturbed; the Front Office renders it as its
        # own card.
        alt_deal = None
        if deal is not None and need_pool:
            _used_ids = {str(pl.get("id")) for pl in deal[2]}
            _remaining = [pl for pl in need_pool if str(pl.get("id")) not in _used_ids]
            if _remaining:
                for pos in viewer_needs:
                    if pos == str(deal[1].get("position") or "").upper():
                        continue
                    if pos not in partner_surplus:
                        continue
                    _pool6b = _roster_top_players(r, pos, exclude_ids=viewer_player_ids)[:6]
                    _barb = _ng_starter_thr.get(pos, 350)
                    _candsb = [
                        t for t in _pool6b
                        if _safe_float(t.get("value")) >= _barb
                        and _target_tier_ok(t)
                        and not _serious_injury(str(t.get("id")))
                    ]
                    for _, candb in _score_candidates(_candsb, r, pos, partner_direction)[:3]:
                        packageb, fairb = _fairest_package(_remaining, candb["value"])
                        if fairb >= 0.80:
                            _ok, packageb = _tp_gate(r, candb, packageb)
                            if not _ok:
                                continue
                            alt_deal = (fairb, candb, packageb)
                            break
                    if alt_deal is not None:
                        break

        # No logical, fair deal exists with this partner: skip rather than
        # force a bad trade (avoids TBD suggestions and fleece-level packages).
        if deal is None:
            continue
        _deal_fair, _deal_target, _deal_package = deal
        targets_they_have = [_deal_target]
        targets_viewer_sends = _deal_package

        # Tier each acquisition target: elite / buy_low / realistic.
        for _t in targets_they_have:
            _t["tier"] = _assign_target_tier(_t, r)

        # Only include partners where both sides have named players (avoids TBD suggestions)
        if not targets_they_have or not targets_viewer_sends:
            continue

        # Frontier 8 hard rule: a package that spends a player the
        # owner said never to offer is not a suggestion at all.
        if _owner_signals.get("never_offer") and any(
                str(p.get("id")) in _owner_signals["never_offer"]
                for p in targets_viewer_sends):
            continue

        # Keeper legality backstop (iteration 2): no assembled deal
        # may spend a designated keeper, whatever path built it.
        if any(str(p.get("id")) in _locked_viewer_ids
               for p in targets_viewer_sends):
            continue
        if alt_deal is not None and any(
                str(p.get("id")) in _locked_viewer_ids
                for p in alt_deal[2]):
            alt_deal = None

        # Compute value sums and classify the trade type
        value_you_get = round(sum(p["value"] for p in targets_they_have[:3]), 1)
        value_you_give = round(sum(p["value"] for p in targets_viewer_sends[:3]), 1)

        # Parity 3 (form pricing): price the target the way the
        # trade page's acquire packages do — a target buried on his
        # own roster (depth rank 3+) or benched is NOT priced as a
        # starter (the Daniel Jones case from Wave 2 PR 4). Fairness
        # and acceptance below run on the adjusted price; the raw
        # sum and the pricing evidence ride on the entry.
        _form_pricing = None
        try:
            from dashboard_services.trade_acquire_packages import (
                form_adjusted_focus_value as _fafv,
            )
            _t0 = targets_they_have[0]
            _tpos = str(_t0.get("position") or "").upper()
            _ranked = _roster_top_players(r, _tpos) if _tpos else []
            _depth_rank = next(
                (i + 1 for i, p in enumerate(_ranked)
                 if str(p.get("id")) == str(_t0.get("id"))), None)
            _rstate = str(((_tp_role_states or {}).get(
                str(_t0.get("id"))) or {}).get("state") or "") or None
            _adj_get, _pricing = _fafv(
                value_you_get, depth_rank=_depth_rank,
                role_state=_rstate)
            if _pricing.get("factor") not in (None, 1.0):
                _form_pricing = {
                    "factor": _pricing.get("factor"),
                    "reasons": _pricing.get("reasons") or [],
                    "raw_value": value_you_get,
                    "adjusted_value": _adj_get,
                }
                value_you_get = _adj_get
        except Exception:
            _form_pricing = None

        # Frontier 8: the owner's own stated pricing on the target
        # (remembered preference) reprices the get side by a bounded
        # 10%, stamped with the preference that caused it.
        _owner_pricing = None
        try:
            from utils.owner_pricing import owner_factor as _ofactor

            _of, _otext = _ofactor(_owner_signals,
                                   targets_they_have[0].get("id"))
            if _of != 1.0:
                _owner_pricing = {
                    "factor": _of, "preference": _otext,
                    "raw_value": value_you_get,
                    "adjusted_value": round(value_you_get * _of, 1),
                }
                value_you_get = _owner_pricing["adjusted_value"]
        except Exception:
            _owner_pricing = None

        if value_you_give > 0 and value_you_get / value_you_give >= 1.20:
            trade_type_hint = "up_tier"
        elif value_you_get > 0 and value_you_give / value_you_get >= 1.20:
            trade_type_hint = "down_tier"
        else:
            trade_type_hint = "swap"

        # Value fairness: how even the two sides are (1.0 = perfectly balanced).
        # A suggestion is only realistic if BOTH managers would plausibly ink it,
        # so anything more than ~25% lopsided in either direction never gets
        # surfaced: an overpay is bad advice, an underpay is a fantasy the
        # partner would reject. A modest premium is normal when consolidating
        # depth into one stud, so the band is 0.80 rather than 1.00.
        _hi = max(value_you_get, value_you_give)
        _lo = min(value_you_get, value_you_give)
        fairness = round(_lo / _hi, 3) if _hi > 0 else 0.0
        if fairness < 0.80:
            continue

        # Post-trade depth check on the engine's own deal, using the
        # warning helper that already lives in this module but was never
        # run here: a deal that leaves the viewer unable to field a
        # position is never surfaced; a caution rides along on the entry
        # so the card can say so.
        depth_warnings: list = []
        depth_checked = False
        try:
            _dw = calculate_roster_depth_warning(
                roster, model_value_lookup,
                targets_viewer_sends, targets_they_have,
                roster_positions=ctx.get("roster_positions") or [],
                num_teams=n_teams, is_sf=_ctx_is_sf(ctx),
            )
            depth_checked = True
            if any(v.get("severity") == "danger" for v in _dw.values()):
                continue
            depth_warnings = [
                str(v.get("warning") or "") for v in _dw.values() if v.get("warning")
            ]
        except Exception:
            pass

        # Bye collision (check 6): flag + rank/acceptance penalty,
        # never a block. Computed before acceptance so the penalty
        # prices into both.
        _bye_flag = None
        try:
            _tgt_meta = _tp_players_payload.get(
                str(targets_they_have[0].get("id") or "")) or {}
            _tgt_bye = _tgt_meta.get("bye_week") or _tgt_meta.get("byeWeek")
            if _tgt_bye:
                _bye_flag = _tpc.bye_collision_flag(
                    {**targets_they_have[0], "bye_week": _tgt_bye},
                    _tp_viewer_infos, _tp_bye_by_team, _tp_requirements,
                    from_week=_tp_week or 1,
                )
        except Exception:
            _bye_flag = None

        # Frontier 4 (partner memory): this manager's own completed
        # trade history in THIS league conditions the estimate —
        # QB appetite, 2-for-1 shape history, value tilt. Bounded
        # and sample-gated inside utils.partner_memory; no history
        # (or a thin one) leaves the estimate exactly as before.
        _pm_adj, _pm_history = 0, None
        try:
            from utils.partner_memory import (
                fetch_profiles as _pm_fetch,
                partner_acceptance_adj as _pm_adj_for,
            )
            _pm_profile = (_pm_fetch(ctx) or {}).get(str(rid))
            if _pm_profile:
                _pm_adj, _pm_notes = _pm_adj_for(
                    _pm_profile,
                    partner_receives_positions=[
                        (p or {}).get("position")
                        for p in targets_viewer_sends],
                    partner_sends_count=len(targets_they_have or []),
                    partner_receives_count=len(
                        targets_viewer_sends or []),
                )
                if _pm_notes:
                    _pm_history = {
                        "sample": _pm_profile.get("sample"),
                        "notes": _pm_notes,
                    }
        except Exception:
            _pm_adj, _pm_history = 0, None

        # Acceptance estimate from the partner's perspective: the
        # shared conditioned acceptance (spec 3.3) — logistic on the
        # value ratio, fit restricted to pieces that start for the
        # partner (check 3), plus surplus-match and contention terms.
        _deal_eval = None
        try:
            _deal_eval = _tp_evaluate(r, targets_they_have[0],
                                      targets_viewer_sends)
            _afit = _tpc.acceptance_fit_restricted(
                targets_viewer_sends, set(partner_needs),
                set(partner_surplus), _deal_eval.get("starting_pieces"))
            acceptance_rate, _acc_basis = _tpc.conditioned_acceptance(
                value_you_give, value_you_get, fit=_afit,
                evaluation=_deal_eval,
                contention=_tp_contention_by_rid.get(rid),
                extra_adj=(-3 if _bye_flag else 0) + _pm_adj,
            )
        except Exception:
            acceptance_rate = None

        # Composite ranking: positional fit still matters most, but a fair,
        # mutually beneficial deal now outranks a lopsided same-fit one, a deal
        # where the viewer isn't overpaying gets a small nudge, and the age
        # profile of the acquisition is nudged toward the viewer's window.
        # Rework: the acceptance estimate and the target's gettability now
        # actually count. Both were computed and then ignored, so a deal the
        # partner would reject could outrank one they would take.
        direction_fit = _direction_age_fit(viewer_direction, targets_they_have)
        _acc = (acceptance_rate or 0) / 100.0
        _get = _safe_float((targets_they_have[0] or {}).get("gettability"))
        suggestion_score = round(
            match_score + fairness * 3.0 + _acc * 2.0 + _get * 1.0
            + (0.5 if value_you_get >= value_you_give else 0.0)
            + direction_fit
            - (0.3 if _bye_flag else 0.0),
            3,
        )

        # Alt deal payload (second deal, different need): same acceptance
        # and depth treatment as the primary. Dropped when it would leave
        # the viewer unable to field a position.
        alt_payload = None
        if alt_deal is not None:
            _a_fair, _a_target, _a_package = alt_deal
            _a_target = {**_a_target, "tier": _assign_target_tier(_a_target, r)}
            _a_get = round(sum(p["value"] for p in [_a_target]), 1)
            _a_give = round(sum(p["value"] for p in _a_package), 1)
            try:
                _a_eval = _tp_evaluate(r, _a_target, _a_package)
                _a_afit = _tpc.acceptance_fit_restricted(
                    _a_package, set(partner_needs), set(partner_surplus),
                    _a_eval.get("starting_pieces"))
                _a_acc, _a_basis = _tpc.conditioned_acceptance(
                    _a_give, _a_get, fit=_a_afit, evaluation=_a_eval,
                    contention=_tp_contention_by_rid.get(rid))
            except Exception:
                _a_acc = None
            _a_warnings: list = []
            _a_checked = False
            _a_danger = False
            try:
                _a_dw = calculate_roster_depth_warning(
                    roster, model_value_lookup,
                    _a_package, [_a_target],
                    roster_positions=ctx.get("roster_positions") or [],
                    num_teams=n_teams, is_sf=_ctx_is_sf(ctx),
                )
                _a_checked = True
                _a_danger = any(v.get("severity") == "danger" for v in _a_dw.values())
                _a_warnings = [
                    str(v.get("warning") or "") for v in _a_dw.values() if v.get("warning")
                ]
            except Exception:
                pass
            if not _a_danger:
                alt_payload = {
                    "gets": [_a_target],
                    "gives": _a_package,
                    "fairness": _a_fair,
                    "acceptance_rate": _a_acc,
                    "depth_warnings": _a_warnings,
                    "depth_checked": _a_checked,
                }

        partners.append({
            "roster_id": rid,
            "team_name": roster_map.get(rid) or f"Team {rid}",
            "match_score": match_score,
            "suggestion_score": suggestion_score,
            "fairness": fairness,
            "acceptance_rate": acceptance_rate,
            "gettability": _get,
            "depth_warnings": depth_warnings,
            "depth_checked": depth_checked,
            "alt_deal": alt_payload,
            "partner_needs": partner_needs,
            "partner_surplus": partner_surplus,
            "partner_direction": partner_direction,
            "partner_record": _record_by_rid.get(rid) or "",
            "partner_contention": (
                _tp_contention_by_rid.get(rid) or {}).get("class"),
            "partner_check_notes": (
                _deal_eval.get("notes") if _deal_eval else []),
            "partner_history": _pm_history,
            "form_pricing": _form_pricing,
            "owner_pricing": _owner_pricing,
            "bye_flag": _bye_flag,
            "targets_they_have": targets_they_have[:3],
            "targets_viewer_sends": targets_viewer_sends[:3],
            "value_you_get": value_you_get,
            "value_you_give": value_you_give,
            "trade_type_hint": trade_type_hint,
            "is_package_trade": is_package_trade,
        })

    partners.sort(key=lambda x: (x["suggestion_score"], x["match_score"]), reverse=True)

    # Parity 3 extras: coverage justification (the brief's hole map),
    # asset conflicts across the list, counter ladders with
    # sweetener ceilings and refuse-outright rules, and race /
    # deadline weighting on the true field (rules record). One
    # post-pass; any layer that cannot be computed honestly is
    # absent rather than approximated.
    try:
        from dashboard_services.trade_suggestion_extras import (
            annotate_suggestions as _annotate_suggestions,
        )
        _annotate_suggestions(ctx, partners, roster,
                              model_value_lookup)
    except Exception:
        pass   # extras are annotation-only; never sink the list

    # Pick-for-player suggestions: viewer offers a pick instead of a player.
    # Don't require partner_surplus - any team with a good player at a needed
    # position could be a pick trade target.
    pick_trade_partners = []
    if viewer_needs:
        # Include all upcoming picks as potential offers (with or without
        # rookie projection). The season cap matches the fallback branch
        # below: an offer may not reach past next season's picks (the
        # live 92916 pitch paired a 2027 1st with a 2029 2nd).
        all_picks_as_offers = [
            p for p in _projected_picks
            if p.get("round") in (1, 2)
            and int(p.get("season") or _cur_yr) <= _cur_yr + 1
        ] or [
            {"season": pk.get("season"), "round": pk.get("round"), "proj_name": "TBD", "proj_pos": "TBD", "proj_val": 0}
            for pk in viewer_picks_list
            if pk.get("round") in (1, 2) and int(pk.get("season", 0)) <= _cur_yr + 1
        ]
        if all_picks_as_offers:
            for r in rosters:
                rid = str(r.get("roster_id") or "")
                if rid == viewer_rid:
                    continue
                targets = []
                for pos in viewer_needs:
                    top = _roster_top_players(r, pos, exclude_ids=viewer_player_ids)[:1]
                    # Same guards as the player-package paths: never a
                    # seriously-injured target, and check 1 (surplus-by-
                    # format): a pick returns no player, so the partner
                    # must still field the position after the deal.
                    targets.extend(
                        p for p in top
                        if p.get("value", 0) >= 250
                        and not _serious_injury(str(p.get("id")))
                        and _tpc.surplus_ok(
                            partner_players=_tp_infos_by_rid.get(rid, []),
                            target=p, requirements=_tp_requirements,
                            role_states=_tp_role_states or None,
                            projections=_tp_projections or None,
                            value_bars=_tp_value_bars)
                    )
                # Pick sanity: the offered package is the top-2 picks
                # below (picks_you_offer), so its combined projected
                # value is what the partner is actually being offered.
                # A picks-only package must sit inside the shared
                # fairness band against the target (FAIR_BAND_MIN on
                # totals, trade_partner_checks): the old 0.35x floor on
                # the single best pick pitched a lone early 1st for a
                # Superflex QB1 with no QB coming back.
                _offer_val = sum(
                    _safe_float(p.get("proj_val"))
                    for p in all_picks_as_offers[:2]
                )
                if _offer_val > 0:
                    targets = [
                        t for t in targets
                        if _offer_val >= _tpc.FAIR_BAND_MIN
                        * _safe_float(t.get("value"))
                    ]
                if not targets:
                    continue
                for t in targets:
                    t["tier"] = _assign_target_tier(t, r)
                if rid not in _direction_by_rid:
                    _direction_by_rid[rid] = _cheap_partner_direction(r, rid)
                    _pr, _, _ = _record_pf_pa_for_roster(ctx, rid, r)
                    _record_by_rid[rid] = _pr
                _pd = _direction_by_rid.get(rid) or ""
                for t in targets:
                    t["gettability"] = round(
                        _gettability_score(t, r, str(t.get("position") or ""), _pd), 3
                    )
                pick_trade_partners.append({
                    "roster_id":         rid,
                    "team_name":         roster_map.get(rid) or f"Team {rid}",
                    "partner_direction": _direction_by_rid.get(rid) or "",
                    "partner_record":    _record_by_rid.get(rid) or "",
                    "targets_they_have": targets[:2],
                    "picks_you_offer":   all_picks_as_offers[:2],
                })
        # Rank by how gettable the best target is, not by his value: the
        # old value sort put the least movable name first.
        pick_trade_partners.sort(
            key=lambda x: (
                max((t.get("gettability", 0) for t in x["targets_they_have"]), default=0),
                max((t.get("value", 0) for t in x["targets_they_have"]), default=0),
            ),
            reverse=True,
        )
        pick_trade_partners = pick_trade_partners[:3]

    return {
        "viewer_team": viewer_team_ctx.get("team_name") or f"Roster {viewer_roster_id}",
        "viewer_direction": viewer_direction,
        "viewer_needs": viewer_needs,
        "viewer_surplus": viewer_surplus,
        "viewer_ceiling_needs": viewer_ceiling_needs,
        "viewer_starter_counts": {p: viewer_counts.get(p, {}) for p in _SCARCITY_POSITIONS},
        "viewer_pos_ranks": {pos: viewer_ranks.get(pos, n_teams) for pos in _SCARCITY_POSITIONS},
        "league_size": n_teams,
        "scoring_type": scoring_type,
        "season_phase": viewer_team_ctx.get("season_phase"),
        "playoff_pct": viewer_team_ctx.get("playoff_pct"),
        "playoff_status": viewer_team_ctx.get("playoff_status"),
        "playoff_rank": viewer_team_ctx.get("playoff_rank"),
        "picks_tradable": not is_redraft,
        "viewer_pos_totals": {pos: round(v, 1) for pos, v in viewer_totals.items()},
        "league_avg_pos_totals": {pos: round(v, 1) for pos, v in league_avg.items()},
        "top_partners": partners[:5],
        # Frontier 8: which remembered owner rules bound this build
        # (empty unless the caller stamped an account key and the
        # owner's preferences named rostered players).
        "owner_rules": {
            kind: sorted({str((model_value_lookup.get(pid) or {})
                               .get("name") or pid)
                          for pid in pids})
            for kind, pids in _owner_signals.items() if pids
        },
        "projected_picks": [] if is_redraft else _projected_picks,
        "pick_trade_partners": [] if is_redraft else pick_trade_partners,
        # Viewer roster player IDs (sorted) so the renderer can hash the
        # actual roster into the suggestion cache key: trading a player for a
        # different player at the same position changes names but not
        # needs/surplus, and the cache must not serve the stale card.
        "viewer_roster_ids": sorted(str(pid) for pid in (roster.get("players") or [])),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Power Rankings Context
# ──────────────────────────────────────────────────────────────────────────────

# ── Static (df-independent) power-rankings inputs ──────────────────────────
# build_power_rankings_context runs once per standings/recap render for the
# current week and again on week-capped ctx copies (previous week on the
# standings page and its week endpoint, prior week on the recap). Those
# copies are shallow: they share the SAME rosters, model table, players
# index/map and picks objects, and everything derived purely from those
# objects (the value lookup, dynasty/redraft totals, draft capital, and each
# roster's value/age/grade profile) is identical between the passes. This
# bundle memoizes exactly that work on the source objects' identities; only
# the df_weekly-derived terms (all-play, momentum, SoS, ROS ease, PPG,
# blended scores) are computed per call. Strong refs to the key objects are
# held so their ids cannot be recycled while the entry lives. One entry is
# enough: a request's passes all share one league snapshot.
_POWER_STATIC_CACHE: dict = {"key": None, "refs": None, "data": None}


def _power_pct_fn(totals: dict):
    _sorted = sorted(totals.values())
    _n = max(len(_sorted) - 1, 1)

    def _pct(rid_int) -> float:
        t = totals.get(rid_int, 0.0)
        return sum(1 for v in _sorted if v < t) / _n

    return _pct


def _power_static_bundle(ctx: dict, rosters: list, *, scoring_type: str,
                         is_sf: bool, roster_positions: list) -> dict:
    model_table = ctx.get("model_value_table") or []
    players_index = ctx.get("players_index") or {}
    players_map = ctx.get("players_map") or {}
    picks_by_roster = ctx.get("picks_by_roster") or {}
    key = (
        id(rosters), id(model_table), id(players_index), id(players_map),
        id(picks_by_roster), tuple(roster_positions or ()),
        scoring_type, bool(is_sf),
        int(ctx.get("season") or ctx.get("current_season") or 0),
        int(ctx.get("current_week") or 0),
        int((ctx.get("league_settings") or {}).get("playoff_week_start") or 0),
    )
    if _POWER_STATIC_CACHE["key"] == key:
        return _POWER_STATIC_CACHE["data"]

    from dashboard_services.power_score import (
        available_starter_lineup_points,
        available_starter_lineup_value,
        starter_lineup_value,
    )

    is_redraft = scoring_type == "redraft"
    redraft_key = "redraft_value_sf" if is_sf else "redraft_value_1qb"
    _CORE_POS = {"QB", "RB", "WR", "TE"}

    model_value_lookup = build_model_value_lookup(
        model_table, is_sf=is_sf, scoring_type=scoring_type,
    )

    # ── Dynasty totals, redraft totals, and dynasty/redraft ratios ──
    team_dynasty_total: dict = {}
    team_redraft_total: dict = {}
    team_dr_ratio: dict = {}
    for roster in rosters:
        rid_int = roster.get("roster_id")
        if rid_int is None:
            continue
        _pairs: list = []
        for pid in (roster.get("players") or []):
            row = model_value_lookup.get(str(pid)) or {}
            pos = str(row.get("position") or "").upper()
            if pos not in _CORE_POS:
                continue
            dval = _safe_float(row.get("value") or 0)
            rval = _safe_float(row.get(redraft_key) or 0)
            _pairs.append((dval, rval))
        _dtot, _rtot, _drr = _team_value_axes(_pairs)
        team_dynasty_total[rid_int] = _dtot
        team_redraft_total[rid_int] = _rtot
        team_dr_ratio[rid_int] = _drr

    dynasty_pct_fn = _power_pct_fn(team_dynasty_total)
    redraft_pct_fn = _power_pct_fn(team_redraft_total)

    # League-relative draft capital for the window classifier (see
    # league_capital_context). Redraft leagues carry no tradeable picks.
    cap_pct_by_roster, surplus_by_roster = league_capital_context(
        {} if is_redraft else picks_by_roster
    )

    # ── Projected lineup points per remaining week (the points term) ──
    # Sleeper weekly projections in this league's scoring, the same maps the
    # playoff sim builds (disk-cached there). Only in-season: preseason
    # ranks on value, and with no games played there is no current week to
    # anchor the remaining slate. Any failure leaves _week_ppg_maps None
    # and every profile's points term None, so the blend falls back to the
    # legacy value term instead of inventing points.
    _week_ppg_maps: dict | None = None
    _games_played_static = 0
    for _r in rosters:
        _s = _r.get("settings") or {}
        _games_played_static = max(
            _games_played_static,
            _safe_int(_s.get("wins")) + _safe_int(_s.get("losses")),
        )
    if _games_played_static > 0:
        try:
            from data_building.simulate_playoff_odds import (
                _build_week_ppg_maps,
                build_ppg_map,
            )

            _season = int(ctx.get("season") or ctx.get("current_season") or 0)
            if _season > 0:
                _season_ppg_map, _pos_map = build_ppg_map(ctx)
                _cur_wk = max(1, int(ctx.get("current_week") or 1))
                _pws = int((ctx.get("league_settings") or {}).get("playoff_week_start") or 15)
                _weeks = list(range(_cur_wk, max(_pws, _cur_wk + 1)))
                _maps = _build_week_ppg_maps(
                    _season, _weeks, ctx.get("raw_scoring_settings") or {},
                    _pos_map, _season_ppg_map,
                )
                _usable = {w: m for w, m in (_maps or {}).items() if m}
                _week_ppg_maps = _usable or None
        except Exception:
            _week_ppg_maps = None

    profiles: dict = {}
    for roster in rosters:
        rid = str(roster.get("roster_id") or "")
        rid_int = roster.get("roster_id")
        roster_players = roster.get("players") or []

        roster_players_vals = []
        for pid in roster_players:
            mv = model_value_lookup.get(str(pid)) or {}
            val = _safe_float(mv.get("value") or mv.get("model_value") or mv.get("trade_value"))
            roster_players_vals.append(val)
        avg_value = (
            sum(roster_players_vals) / len(roster_players_vals)
            if roster_players_vals else 0.0
        )

        # Slot-legal win-now starter strength (falls back to top-8 redraft).
        starter_value = starter_lineup_value(
            roster_players,
            model_value_lookup,
            redraft_key=redraft_key,
            roster_positions=roster_positions,
        )
        # True-strength term inputs: injury designations ride on the Sleeper
        # player feed (players_index / players_map).
        _injury_by_pid = {}
        for _pid in roster_players:
            _spid = str(_pid)
            _meta = players_index.get(_spid) or players_map.get(_spid) or {}
            _injury_by_pid[_spid] = _meta.get("injury_status") or ""
        starter_value_available = available_starter_lineup_value(
            roster_players,
            model_value_lookup,
            redraft_key=redraft_key,
            roster_positions=roster_positions,
            injury_by_pid=_injury_by_pid,
        )
        # Points term: this roster's injury-adjusted optimal lineup,
        # projected per remaining week and averaged. A player with no
        # projection that week (bye) cannot be picked, so the bench refills
        # the slot, exactly like the value fill above.
        starter_ppg_available = None
        if _week_ppg_maps:
            _wk_vals: list[float] = []
            for _wmap in _week_ppg_maps.values():
                _pts_by_pid = {
                    _pid: _safe_float((_e or {}).get("ppg"))
                    for _pid, _e in _wmap.items()
                }
                _pos_by_pid = {
                    _pid: str((_e or {}).get("pos") or (model_value_lookup.get(_pid) or {}).get("position") or "")
                    for _pid, _e in _wmap.items()
                }
                _wk_vals.append(available_starter_lineup_points(
                    roster_players,
                    _pts_by_pid,
                    _pos_by_pid,
                    roster_positions=roster_positions,
                    injury_by_pid=_injury_by_pid,
                ))
            if _wk_vals and any(v > 0 for v in _wk_vals):
                starter_ppg_available = round(sum(_wk_vals) / len(_wk_vals), 2)

        players_summary = summarize_roster_players(
            roster=roster,
            players_index=players_index,
            players_map=players_map,
            model_value_lookup=model_value_lookup,
        )
        future_picks = [] if is_redraft else (ctx.get("picks_by_roster") or {}).get(rid, [])
        _rec, _pf_r, _pa_r = _record_pf_pa_for_roster(ctx, rid, roster)
        _w_r, _l_r = _record_wins_losses(_rec)
        _snap_r = _playoff_snapshot(ctx, rid)
        _pf_rank_r = None
        if _pf_r:
            _all_pf = [
                _record_pf_pa_for_roster(ctx, str(_or.get("roster_id")), _or)[1]
                for _or in rosters
            ]
            _all_pf = [x for x in _all_pf if x]
            if len(_all_pf) > 1:
                _pf_rank_r = 1 + sum(1 for x in _all_pf if x > _pf_r)
        direction = detect_team_direction(
            players_summary, future_picks, scoring_type=scoring_type,
            playoff_pct=_snap_r.get("playoff_pct"),
            playoff_status=_snap_r.get("playoff_status") or "",
            wins=_w_r or None,
            losses=_l_r or None,
            pf_rank=_pf_rank_r,
            num_teams=len(rosters) or None,
        )
        pos_strength = group_position_strength(players_summary)

        ages = [_safe_float(p.get("age")) for p in players_summary if p.get("age") not in (None, "")]
        avg_age = round(sum(ages) / len(ages), 1) if ages else None
        first_round_picks = sum(1 for p in future_picks if "1." in str(p.get("display") or ""))

        # Win window using league-context percentiles (same as teams page).
        try:
            grade_data = calculate_roster_grade(
                players_summary,
                future_picks,
                dynasty_pct_val=dynasty_pct_fn(rid_int),
                redraft_pct_val=redraft_pct_fn(rid_int),
                dr_ratio=team_dr_ratio.get(rid_int, 1.0),
                capital_pct_val=cap_pct_by_roster.get(rid),
                surplus_firsts_val=surplus_by_roster.get(rid),
                num_teams=len(rosters),
                scoring_type=scoring_type,
            )
            win_window = grade_data.get("win_window") or direction
        except Exception:
            win_window = direction

        profiles[rid] = {
            "avg_value": avg_value,
            "starter_value": starter_value,
            "starter_value_available": starter_value_available,
            "starter_ppg_available": starter_ppg_available,
            "players_summary": players_summary,
            "future_picks": future_picks,
            "direction": direction,
            "pos_strength": pos_strength,
            "avg_age": avg_age,
            "first_round_picks": first_round_picks,
            "win_window": win_window,
        }

    data = {
        "lookup": model_value_lookup,
        "dynasty_total": team_dynasty_total,
        "redraft_total": team_redraft_total,
        "dr_ratio": team_dr_ratio,
        "cap_pct": cap_pct_by_roster,
        "surplus": surplus_by_roster,
        "profiles": profiles,
    }
    _POWER_STATIC_CACHE["key"] = key
    _POWER_STATIC_CACHE["refs"] = (
        rosters, model_table, players_index, players_map, picks_by_roster,
    )
    _POWER_STATIC_CACHE["data"] = data
    return data


def build_power_rankings_context(ctx: dict) -> dict:
    """
    Build context for AI-generated power rankings.

    PowerScore comes from ``dashboard_services.power_score.blended_team_scores``.
    In-season blends all-play win % (0.60) with the current roster's
    projected lineup points (0.40), PPG as the tie-break. The points term
    (``starter_ppg_available``, computed in ``_power_static_bundle``) is the
    injury-adjusted optimal lineup's Sleeper-projected points in league
    scoring, averaged over the remaining regular-season weeks, so a trade
    moves the ranking before the new roster plays. When projection maps are
    unavailable the blend falls back to 0.80 all-play + 0.20 injury-adjusted
    starter value. Momentum, consistency, SoS, ROS ease, and playoff odds
    are still computed for chips / narrative; they do not vote on in-season
    order. Preseason remains value-weighted, on the injury-adjusted value
    so an IR'd starter no longer counts at full.
    Starter value fills real lineup slots when ``roster_positions`` are known.
    """

    rosters = ctx.get("rosters") or []
    standings_map = ctx.get("standings_map") or {}
    roster_map = ctx.get("roster_map") or {}
    scoring_type = ctx_scoring_type(ctx)
    is_redraft = scoring_type == "redraft"
    is_sf = _ctx_is_sf(ctx)
    playoff_by_rid = {
        str((row or {}).get("roster_id")): row
        for row in _playoff_rows(ctx)
        if (row or {}).get("roster_id") is not None
    }
    try:
        playoff_teams = int((ctx.get("league_settings") or {}).get("playoff_teams") or 6)
    except (TypeError, ValueError):
        playoff_teams = 6
    season_phase = _season_phase(ctx.get("current_week"), "")

    from dashboard_services.power_score import (
        blended_team_scores,
        season_phase_from_progress,
    )
    roster_positions = ctx.get("roster_positions") or []

    # ── Static inputs shared with this request's other power pass ──
    # Value lookup, dynasty/redraft totals, draft capital and the per-roster
    # value/grade profiles derive only from the rosters / model table /
    # players index objects, which a week-capped ctx shares with the base
    # ctx, so _power_static_bundle computes them once per league snapshot.
    _static = _power_static_bundle(
        ctx, rosters, scoring_type=scoring_type, is_sf=is_sf,
        roster_positions=roster_positions,
    )
    _redraft_pct_fn = _power_pct_fn(_static["redraft_total"])
    _profiles = _static["profiles"]

    # ── All-play win % per roster (the in-season rank signal) ──────────────────
    # Actual record is heavily schedule-luck-driven. All-play -- how you'd fare
    # against every other team each week -- is the live ranking. Falls back to
    # actual win% if weekly scores aren't available (offseason / preseason).
    # Form / schedule chips are derived from the same weekly scores for display:
    #   momentum    -- recent all-play (last ~3 wk) minus season all-play
    #   consistency -- negative coefficient of variation of weekly points
    #   sos         -- average season all-play of opponents actually faced
    _all_play_pct: dict[str, float] = {}
    _momentum: dict[str, float] = {}
    _consistency: dict[str, float] = {}
    _sos: dict[str, float] = {}
    _weeks_played_by_rid: dict[str, int] = {}
    try:
        from utils.standings import median_match_enabled as _mme
        _is_median_league = bool(_mme(ctx.get("league_settings") or {}))
    except Exception:
        _is_median_league = False
    try:
        _dfw = ctx.get("df_weekly")
        if _dfw is not None and getattr(_dfw, "empty", True) is False and "roster_id" in _dfw.columns:
            _fin = _dfw[_dfw["finalized"] == True] if "finalized" in _dfw.columns else _dfw
            _has_mid = "matchup_id" in _fin.columns
            _weekly_scores: dict[int, dict[str, float]] = {}
            _matchup_rosters: dict[tuple, list[str]] = {}
            for _, _row in _fin.iterrows():
                _wk = int(_row["week"])
                _weekly_scores.setdefault(_wk, {})[str(_row["roster_id"])] = float(_row["points"] or 0.0)
                if _has_mid and _row.get("matchup_id") is not None:
                    _matchup_rosters.setdefault((_wk, _row.get("matchup_id")), []).append(str(_row["roster_id"]))
            _actual_wins = {
                str(r.get("roster_id")): _safe_float((r.get("settings") or {}).get("wins"))
                for r in rosters
            }
            _ap = all_play_analysis(_weekly_scores, _actual_wins)
            _all_play_pct = {t: v["all_play_pct"] for t, v in _ap.items()}

            # Strength of schedule: average season all-play strength of the
            # opponents each roster actually faced (opponents share a matchup_id).
            _opp_strengths: dict[str, list[float]] = {}
            for _rids in _matchup_rosters.values():
                if len(_rids) == 2:
                    a, b = _rids
                    _opp_strengths.setdefault(a, []).append(_all_play_pct.get(b, 0.5))
                    _opp_strengths.setdefault(b, []).append(_all_play_pct.get(a, 0.5))
            _sos = {rid: round(sum(s) / len(s), 4) for rid, s in _opp_strengths.items() if s}

            # Momentum: recent-form all-play (last 3 finalized weeks) vs season.
            _weeks_sorted = sorted(_weekly_scores.keys())
            if len(_weeks_sorted) >= 4:  # need a season baseline to compare against
                _recent = {w: _weekly_scores[w] for w in _weeks_sorted[-3:]}
                _recent_ap = all_play_analysis(_recent, _actual_wins)
                _momentum = {
                    t: round(_recent_ap.get(t, {}).get("all_play_pct", 0.0) - _all_play_pct.get(t, 0.0), 4)
                    for t in _all_play_pct
                }

            # Consistency: -(std/mean) of weekly points per roster.
            _pts_by_rid: dict[str, list[float]] = {}
            for _wk_scores in _weekly_scores.values():
                for _rid_s, _pts in _wk_scores.items():
                    _pts_by_rid.setdefault(_rid_s, []).append(_pts)
            # Actual weeks each roster posted a score — the honest PPG
            # denominator (record W+L+T double-counts weeks in median
            # leagues, where each week yields two record results).
            _weeks_played_by_rid = {
                _rid_s: len(_arr) for _rid_s, _arr in _pts_by_rid.items()
            }
            for _rid_s, _arr in _pts_by_rid.items():
                if len(_arr) >= 2:
                    _m = sum(_arr) / len(_arr)
                    _sd = (sum((x - _m) ** 2 for x in _arr) / len(_arr)) ** 0.5
                    _consistency[_rid_s] = round(-(_sd / _m), 4) if _m > 0 else 0.0
    except Exception:
        _all_play_pct = {}
        _momentum = {}
        _consistency = {}
        _sos = {}


    # Rest-of-season schedule ease: 1 - mean(opponent season all-play). Higher =
    # easier remaining path. Uses matchups_by_week when present.
    _ros_ease: dict[str, float] = {}
    try:
        _mbw = ctx.get("matchups_by_week") or {}
        _cur_wk = int(ctx.get("current_week") or 0)
        _weeks_done = set()
        _dfw_ros = ctx.get("df_weekly")
        if _dfw_ros is not None and getattr(_dfw_ros, "empty", True) is False and "week" in getattr(_dfw_ros, "columns", []):
            _fin_ros = _dfw_ros[_dfw_ros["finalized"] == True] if "finalized" in _dfw_ros.columns else _dfw_ros
            if not _fin_ros.empty:
                _weeks_done = set(int(w) for w in _fin_ros["week"].tolist())
                _cur_wk = max(_cur_wk, max(_weeks_done) if _weeks_done else _cur_wk)
        _remaining_opp: dict[str, list[float]] = {}
        if _mbw and _all_play_pct:
            for _wk, _ms in _mbw.items():
                try:
                    _wki = int(_wk)
                except (TypeError, ValueError):
                    continue
                if _wki <= _cur_wk:
                    continue
                for _m in (_ms or []):
                    if not isinstance(_m, dict):
                        continue
                    _left = _m.get("left") or {}
                    _right = _m.get("right") or {}
                    _a = str(_left.get("roster_id") or _left.get("name") or "")
                    _b = str(_right.get("roster_id") or _right.get("name") or "")
                    if not _a or not _b:
                        continue
                    # Map owner names → roster ids via roster_map inverse when needed.
                    _remaining_opp.setdefault(_a, []).append(_all_play_pct.get(_b, 0.5))
                    _remaining_opp.setdefault(_b, []).append(_all_play_pct.get(_a, 0.5))
            # Also try matching via roster_map values (owner names as keys).
            _name_to_rid = {str(v): str(k) for k, v in (roster_map or {}).items()}
            _resolved: dict[str, list[float]] = {}
            for _key, _opps in _remaining_opp.items():
                _rid_key = _key if _key in _all_play_pct else _name_to_rid.get(_key, _key)
                _resolved.setdefault(_rid_key, []).extend(_opps)
            _ros_ease = {
                rid: round(1.0 - (sum(opps) / len(opps)), 4)
                for rid, opps in _resolved.items() if opps
            }
    except Exception:
        _ros_ease = {}


    team_data = []
    for roster in rosters:
        rid = str(roster.get("roster_id") or "")
        rid_int = roster.get("roster_id")
        settings = roster.get("settings") or {}
        wins = _safe_int(settings.get("wins"))
        losses = _safe_int(settings.get("losses"))
        ties = _safe_int(settings.get("ties"))
        # Ties count half a win and are real games: W+L alone read a tie as
        # a loss in win% and dropped it from the PPG denominator entirely.
        win_pct = _record_win_pct(wins, losses, ties)

        fpts = _safe_float(settings.get("fpts")) + _safe_float(settings.get("fpts_decimal")) / 100.0
        standing = _standing_dict(standings_map, rid)
        pf = _safe_float(standing.get("PF") or fpts)
        # PPG divides by actual weeks played, not record results: in median
        # leagues W+L+T is twice the weeks, which halved PPG.
        ppg_games = _ppg_games(
            wins, losses, ties,
            median_match=_is_median_league,
            weeks_played=_weeks_played_by_rid.get(rid),
        )
        avg_ppg = (pf / ppg_games) if ppg_games > 0 else pf

        # Record term for PowerScore: all-play when weekly scores exist.
        # Mixing in actual win% made the live rank worse than raw all-play at
        # predicting rest-of-season results (actual W-L is schedule luck).
        ap_pct = _all_play_pct.get(rid)
        luck_adj_win = ap_pct if ap_pct is not None else win_pct

        # Recent form + steadiness (default neutral when no weekly data).
        momentum = _momentum.get(rid, 0.0)
        consistency = _consistency.get(rid, 0.0)
        momentum_label = "Heating up" if momentum >= 0.12 else ("Cooling off" if momentum <= -0.12 else "Steady")
        # Strength of schedule faced (league-average all-play ≈ 0.5).
        sos = _sos.get(rid, 0.5)
        sos_label = "Brutal" if sos >= 0.56 else ("Soft" if sos <= 0.44 else "Average")

        # Roster value / grade profile: computed once per league snapshot by
        # _power_static_bundle and shared with this request's other power
        # pass (see above). Only the redraft playoff overrides below and the
        # df-derived terms above are per-call.
        _prof = _profiles.get(rid) or {}
        avg_value = _prof.get("avg_value", 0.0)
        starter_value = _prof.get("starter_value")
        starter_value_available = _prof.get("starter_value_available")
        starter_ppg_available = _prof.get("starter_ppg_available")
        players_summary = _prof.get("players_summary") or []
        future_picks = _prof.get("future_picks") or []
        direction = _prof.get("direction")
        pos_strength = _prof.get("pos_strength") or {}
        avg_age = _prof.get("avg_age")
        first_round_picks = _prof.get("first_round_picks", 0)
        win_window = _prof.get("win_window") or direction

        po_row = playoff_by_rid.get(rid) or {}
        try:
            playoff_pct = float(po_row.get("playoff_pct"))
        except (TypeError, ValueError):
            playoff_pct = None
        playoff_status = _playoff_status(playoff_pct, None, playoff_teams)
        if is_redraft:
            rd_window = redraft_window_label(playoff_pct, _redraft_pct_fn(rid_int))
            if rd_window:
                win_window = rd_window
            if playoff_status:
                direction = playoff_status

        team_data.append({
            "roster_id": rid,
            "team_name": roster_map.get(rid) or f"Team {rid}",
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "win_pct": win_pct,
            "playoff_pct": round(playoff_pct, 1) if playoff_pct is not None else None,
            "playoff_status": playoff_status,
            "playoff_teams": playoff_teams,
            "luck_adj_win": round(luck_adj_win, 4),
            "all_play_pct": round(ap_pct, 4) if ap_pct is not None else None,
            "pf": pf,
            "avg": round(avg_ppg, 2),
            "avg_value": round(avg_value, 1),
            "starter_value": starter_value,
            "starter_value_available": starter_value_available,
            "starter_ppg_available": starter_ppg_available,
            "momentum": momentum,
            "momentum_label": momentum_label,
            "consistency": consistency,
            "sos": sos,
            "sos_label": sos_label,
            "ros_ease": _ros_ease.get(rid),
            "avg_age": avg_age,
            "win_window": win_window,
            "direction": direction,
            "top_assets": players_summary[:5],
            "future_picks": future_picks[:4],
            "first_round_picks": first_round_picks,
            "position_strengths": {
                pos: {"top3": s["top_3_sum"], "best": s["best"], "count": s["count"]}
                for pos, s in pos_strength.items()
                if pos in ("QB", "RB", "WR", "TE")
            },
        })

    if not team_data:
        return {"teams": []}

    # Canonical PowerScore (shared engine: in-season all-play + current
    # lineup points, legacy value fallback, preseason injury-adjusted value).
    _games_played = max((t["wins"] + t["losses"] for t in team_data), default=0)
    _phase = season_phase_from_progress(
        games_played=_games_played,
        current_week=ctx.get("current_week"),
    )
    team_data = blended_team_scores(team_data, phase=_phase)
    season_phase = _phase if _games_played > 0 else season_phase




    return {
        "season": ctx.get("current_season"),
        "week": ctx.get("current_week"),
        "season_phase": season_phase,
        "scoring_type": scoring_type,
        "playoff_teams": playoff_teams,
        "teams": team_data,
    }
