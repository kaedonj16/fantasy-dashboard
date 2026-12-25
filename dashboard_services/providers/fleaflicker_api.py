"""Read-only Fleaflicker API provider.

Raw upstream names stay in this module. Public methods return the existing
Sleeper-compatible dictionaries consumed by BR Fantasy.

Public leagues need no auth. Private leagues use the undocumented ``/api/Login``
token, passed in the ``Authorization`` header. Passwords are never stored --
only the returned token is retained (encrypted by the accounts layer).
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import date, datetime, timedelta
from typing import Any, Optional
from zoneinfo import ZoneInfo

from .base import (
    BRACKET, DRAFTS, DRAFT_RESULTS, FUTURE_PICKS, HISTORY, LEAGUE, MATCHUPS,
    ROSTERS, ROSTER_SETTINGS, SCORING_SETTINGS, STANDINGS, STARTERS,
    TRADED_PICKS, TRANSACTIONS, TRADES, USERS, LeagueNotFoundError,
    ProviderAdapter, ProviderAuthenticationError, ProviderMetadata,
    ProviderUnavailableError,
)

logger = logging.getLogger(__name__)
BASE_URL = "https://www.fleaflicker.com/api"
SPORT = "NFL"
TIMEOUT = (5, 20)
# Draft board, per-team picks, and lineup detail are optional for a 200 page.
# A hung FetchLeagueDraftBoard used to stall /teams for the full 20s read
# timeout, then cache that failure for the success TTL (up to an hour).
OPTIONAL_TIMEOUT = (3, 6)
_FAIL_TTL = 30
_OPTIONAL_FAIL_TTL = 30
# Per-league circuit breaker. The per-key fail cache above only coalesces
# repeats of the SAME call; a league context build fans out over ~100
# distinct calls (17 scoreboards + boxscores + rosters + ...), so during a
# genuine Fleaflicker outage every build kept paying the (5, 20)s timeout
# on fresh keys for minutes, and the rebuild churn inflated even cache-hit
# reads site-wide (2026-12-20: Fleaflicker card context_ms 4,499 during a
# ProviderUnavailableError outage). After one host-level failure for a
# league (network error / timeout / 5xx -- the same shapes that trip the
# host breaker), further live calls for THAT league raise the remembered
# error immediately for this cooldown, so builds fall back to the stale /
# pending machinery instead of re-paying the fan-out. 60s is long enough
# to absorb an outage's rebuild storm and short enough that a recovered
# provider is picked up on the next poll cycle; an explicit refresh
# (clear_fleaflicker_league_caches) resets it immediately.
_LEAGUE_BREAKER_COOLDOWN_S = 60.0
_LEAGUE_BREAKER: dict[str, tuple[float, Exception]] = {}
# Transient Fleaflicker blips (dropped connection, read timeout, brief 5xx)
# used to 503 a league page on the first failure. One quick retry absorbs
# the blip; a genuine outage still fails fast through the normal path.
_TRANSIENT_RETRY_ATTEMPTS = 2
_TRANSIENT_RETRY_SLEEP = 0.75
_OPTIONAL_METHODS = frozenset({
    "FetchLeagueDraftBoard",
    "FetchTeamPicks",
    "FetchLeagueBoxscore",
    "FetchRoster",
    "FetchLeagueTransactions",
    "FetchTrades",
    "FetchLeagueActivity",
})
# Browser-like UA: some Fleaflicker edge configs are picky about obvious bots.
_UA = (
    "Mozilla/5.0 (compatible; BR-Fantasy/1.0; +https://www.brfantasyfootball.com) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_HEADERS = {
    "User-Agent": _UA,
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.fleaflicker.com/",
}
# Endpoints whose OpenAPI signatures do not take ``season``. Passing one
# returns HTML 400, which we used to surface as a generic outage -- and
# ``get_transactions_by_week`` then printed that error 18 times.
_NO_SEASON = frozenset({
    "FetchLeagueRules",
    "FetchLeagueTransactions",
    "FetchTrades",
    "FetchTeamPicks",
    "FetchLeagueActivity",
    "FetchLeagueBoxscore",
})
_CACHE: dict[tuple, tuple[float, dict]] = {}
_CACHE_MAX = 512
_CACHE_STALE_SECONDS = 3600.0
_FAIL_CACHE: dict[tuple, tuple[float, Exception]] = {}
_OPTIONAL_FAIL: dict[str, tuple[float, Exception]] = {}
_HOST_FAIL = _OPTIONAL_FAIL  # any unavailable error trips every subsequent _call
_XWALK: dict[tuple, tuple[float, Optional[dict]]] = {}
_XWALK_TTL = 300
_XWALK_WARN_TS = 0.0
_KEY_LOCKS: dict[tuple, threading.Lock] = {}
_KEY_LOCKS_GUARD = threading.Lock()
_KEY_LOCKS_MAX = 256
_TX_PAGE_CAP = 25
_TRADE_PAGE_CAP = 15
_TX_BY_WEEK: dict[tuple, tuple] = {}
_TX_BY_WEEK_TTL = 300
_TX_BY_WEEK_MAX = 64
_ET = ZoneInfo("America/New_York")

# players_index uses ``pos``; a few overlays still use ``position``.
_SKILL_POS = frozenset({"QB", "RB", "WR", "TE", "K", "DEF", "DST", "PK"})
_IDP_POS = frozenset({
    "CB", "DB", "S", "FS", "SS", "LB", "ILB", "OLB",
    "DL", "DE", "DT", "EDGE", "IDP",
})
_START_GROUPS = frozenset({"START", "STARTERS", "STARTING"})
_BENCH_GROUPS = frozenset({"BENCH", "BN", "RESERVE_BENCH"})
_IR_GROUPS = frozenset({"INJURED", "IR", "INJURED_RESERVE", "RESERVE"})
_TAXI_GROUPS = frozenset({"TAXI", "TAXI_SQUAD", "PRACTICE"})
# Keep local so this module still collects in the slim CI job (no utils.utils).
_TEAM_ABBR_ALIASES = {
    "WAS": "WSH", "WSH": "WAS",
    "JAC": "JAX", "JAX": "JAC",
    "LA": "LAR", "LAR": "LA",
}
# (group label, category abbreviation) -> Sleeper scoring key.
# Bare TD/Yd without a group is ambiguous (pass/rush/rec) and must not map.
_FLEA_STAT_BY_GROUP_ABBREV = {
    ("passing", "yd"): "pass_yd",
    ("passing", "py"): "pass_yd",
    ("passing", "td"): "pass_td",
    ("passing", "int"): "pass_int",
    ("passing", "2pc"): "pass_2pt",
    ("passing", "fd"): "pass_fd",
    ("rushing", "yd"): "rush_yd",
    ("rushing", "ry"): "rush_yd",
    ("rushing", "td"): "rush_td",
    ("rushing", "2pc"): "rush_2pt",
    ("rushing", "fd"): "rush_fd",
    ("receiving", "yd"): "rec_yd",
    ("receiving", "rey"): "rec_yd",
    ("receiving", "td"): "rec_td",
    ("receiving", "rec"): "rec",
    ("receiving", "recs"): "rec",
    ("receiving", "rec."): "rec",
    ("receiving", "catch"): "rec",
    ("receiving", "c"): "rec",
    ("receiving", "2pc"): "rec_2pt",
    ("receiving", "fd"): "rec_fd",
    ("misc", "fum"): "fum_lost",
    ("misc", "lost"): "fum_lost",
    ("defense", "int"): "def_int",
    ("defense", "sack"): "sack",
    ("kicking", "fg"): "fgm",
    ("kicking", "xpt"): "xpm",
    ("kicking", "xp"): "xpm",
    ("kicking", "pat"): "xpm",
}
_FLEA_STAT_BY_NAME = {
    "passing yard": "pass_yd",
    "passing td": "pass_td",
    "2 pt conversion passing": "pass_2pt",
    "passing first down": "pass_fd",
    "rushing yard": "rush_yd",
    "rushing td": "rush_td",
    "2 pt conversion rushing": "rush_2pt",
    "rushing first down": "rush_fd",
    "receiving yard": "rec_yd",
    "receiving td": "rec_td",
    "catch": "rec",
    "catches": "rec",
    "reception": "rec",
    "receptions": "rec",
    "rec": "rec",
    "recs": "rec",
    "2 pt conversion receiving": "rec_2pt",
    "receiving first down": "rec_fd",
    "fumble": "fum_lost",
}


def _lock_for(key: tuple) -> threading.Lock:
    """Serialize identical in-flight Fleaflicker GETs (18 weeks used to stampede)."""
    with _KEY_LOCKS_GUARD:
        lock = _KEY_LOCKS.get(key)
        if lock is None:
            if len(_KEY_LOCKS) >= _KEY_LOCKS_MAX:
                _KEY_LOCKS.clear()
            lock = threading.Lock()
            _KEY_LOCKS[key] = lock
        return lock


def _cached_failure(cache: dict, key, ttl: float):
    hit = cache.get(key)
    if hit and time.monotonic() - hit[0] < ttl:
        return hit[1]
    return None


def _prune_payload_cache() -> None:
    """Bound ``_CACHE``: entries used to live forever (the TTL was only
    checked when the exact key was re-read; nothing was ever evicted), so
    every distinct league a worker built pinned its raw payloads for the
    worker's whole life -- roughly 120 payloads per Fleaflicker league
    (17 scoreboards + ~100 boxscores + league/rosters/standings calls).
    That unbounded growth was a primary driver of the 2026-11-08 OOM
    restarts. Drop stale entries first, then the oldest, until within
    the cap. Eviction is always safe: reads re-check the TTL and simply
    refetch on a miss."""
    if len(_CACHE) <= _CACHE_MAX:
        return
    cutoff = time.monotonic() - _CACHE_STALE_SECONDS
    for stale, (ts, _) in list(_CACHE.items()):
        if ts < cutoff:
            _CACHE.pop(stale, None)
    if len(_CACHE) > _CACHE_MAX:
        excess = len(_CACHE) - _CACHE_MAX
        for stale, _ in sorted(_CACHE.items(), key=lambda kv: kv[1][0])[:excess]:
            _CACHE.pop(stale, None)


def _remember_failure(key: tuple, exc: Exception) -> None:
    now = time.monotonic()
    _FAIL_CACHE[key] = (now, exc)
    if len(_FAIL_CACHE) > 256:
        cutoff = now - _FAIL_TTL
        for stale, (ts, _) in list(_FAIL_CACHE.items()):
            if ts < cutoff:
                _FAIL_CACHE.pop(stale, None)


def _league_breaker_failure(league_id: str):
    """The remembered outage error for this league while its breaker
    cooldown is open, else None. Expired entries are dropped on read."""
    hit = _LEAGUE_BREAKER.get(str(league_id))
    if hit is None:
        return None
    if time.monotonic() - hit[0] < _LEAGUE_BREAKER_COOLDOWN_S:
        return hit[1]
    _LEAGUE_BREAKER.pop(str(league_id), None)
    return None


def _trip_league_breaker(league_id: str, exc: Exception) -> None:
    now = time.monotonic()
    _LEAGUE_BREAKER[str(league_id)] = (now, exc)
    if len(_LEAGUE_BREAKER) > 256:
        cutoff = now - _LEAGUE_BREAKER_COOLDOWN_S
        for stale, (ts, _) in list(_LEAGUE_BREAKER.items()):
            if ts < cutoff:
                _LEAGUE_BREAKER.pop(stale, None)


def clear_fleaflicker_league_caches(
    league_id: Optional[str] = None, season: Optional[int] = None,
) -> None:
    """Drop cached Fleaflicker payloads so the next fetch is live.

    Call from refresh-league / the ctx rebuild path: ``_call`` serves
    league payloads from ``_CACHE`` for the per-method TTL (rosters /
    trades 300s, scoreboard 600s default, standings 1800s, rules /
    draft board 3600s) and nothing evicted them, so an explicit Refresh
    Data could silently serve up-to-30-minute-old standings even though
    the league context rebuilt around it.

    Scoped: only entries keyed to THIS league are evicted -- ``_CACHE``
    / ``_FAIL_CACHE`` keys are (method, league_id, season, ...) and
    ``_TX_BY_WEEK`` keys are (league_id, season, ...) -- never a global
    flush; unrelated leagues keep their cached payloads. Seasonless
    ``_CACHE`` entries (season slot 0, the ``_NO_SEASON`` methods) are
    the league's across seasons and are evicted with it. The player
    crosswalk (``_XWALK``) is an ID mapping, not league payload data,
    and is kept. ``league_id=None`` clears all three caches (tests /
    ops only).
    """
    if league_id is None:
        _CACHE.clear()
        _FAIL_CACHE.clear()
        _TX_BY_WEEK.clear()
        _LEAGUE_BREAKER.clear()
        return
    lid = str(league_id)
    # An explicit refresh is the user asking for live data NOW: reset the
    # league's circuit breaker too, or the refresh would keep re-raising
    # the remembered outage for the rest of the cooldown.
    _LEAGUE_BREAKER.pop(lid, None)
    season_i: Optional[int] = None
    if season is not None:
        try:
            season_i = int(season)
        except (TypeError, ValueError):
            season_i = None
    for cache in (_CACHE, _FAIL_CACHE):
        drop = []
        for key in list(cache):
            if len(key) < 3 or str(key[1]) != lid:
                continue
            if season_i is not None:
                try:
                    if int(key[2]) not in (season_i, 0):
                        continue
                except (TypeError, ValueError):
                    continue
            drop.append(key)
        for key in drop:
            cache.pop(key, None)
    drop = []
    for key in list(_TX_BY_WEEK):
        if len(key) < 2 or str(key[0]) != lid:
            continue
        if season_i is not None:
            try:
                if int(key[1]) != season_i:
                    continue
            except (TypeError, ValueError):
                continue
        drop.append(key)
    for key in drop:
        _TX_BY_WEEK.pop(key, None)


def _optional_fail_key(auth: Optional[str]) -> str:
    return auth or ""


def _raise_if_host_down(auth: Optional[str]) -> None:
    exc = _cached_failure(_HOST_FAIL, _optional_fail_key(auth), _OPTIONAL_FAIL_TTL)
    if exc is not None:
        raise exc


def _trip_host_down(auth: Optional[str], exc: Exception) -> None:
    _HOST_FAIL[_optional_fail_key(auth)] = (time.monotonic(), exc)


def _warn_crosswalk_once(exc: Exception) -> None:
    global _XWALK_WARN_TS
    now = time.monotonic()
    if now - _XWALK_WARN_TS < _OPTIONAL_FAIL_TTL:
        logger.debug("Fleaflicker player crosswalk unavailable error=%s", type(exc).__name__)
        return
    _XWALK_WARN_TS = now
    logger.warning("Fleaflicker player crosswalk unavailable error=%s", type(exc).__name__)


def _fantasy_week_from_ms(ts_ms: Optional[int], season: int) -> Optional[int]:
    """Map an epoch-milli timestamp onto NFL regular-season week 1-18.

    Fantasy weeks start the Tuesday after Labor Day (first Monday in September).
    Activity from the two months before week 1 lands in week 1 so waiver/FA
    adds still show on the activity page. Older seasons return None.
    """
    if not ts_ms:
        return None
    try:
        when = datetime.fromtimestamp(ts_ms / 1000.0, tz=_ET).date()
        year = int(season)
    except (OSError, OverflowError, TypeError, ValueError):
        return None
    sep1 = date(year, 9, 1)
    labor = sep1 + timedelta(days=(0 - sep1.weekday()) % 7)
    week1_tue = labor + timedelta(days=1)
    delta = (when - week1_tue).days
    if delta < -90:
        return None
    if delta < 0:
        return 1
    week = delta // 7 + 1
    if week > 22:
        return None
    return min(18, week)


def _activity_tx_kind(tx: dict) -> str:
    """Protobuf omits the default ``TRANSACTION_ADD`` from JSON."""
    kind = str(_get(tx or {}, "type", "transactionType", "transaction_type") or "").upper()
    if kind:
        return kind
    return "TRANSACTION_ADD" if tx else ""


def _index_pos(info: dict) -> str:
    return str((info or {}).get("pos") or (info or {}).get("position") or "").upper()


def _index_team(info: dict) -> str:
    return str((info or {}).get("team") or "").upper()


def _team_keys(team: str) -> set[str]:
    t = (team or "").strip().upper()
    if not t:
        return set()
    alt = _TEAM_ABBR_ALIASES.get(t)
    return {t, alt} if alt else {t}


def _flea_pro_team(pro: dict) -> str:
    """NFL team from a Fleaflicker ``proPlayer`` (abbrev or nested proTeam)."""
    if not isinstance(pro, dict):
        return ""
    direct = _get(pro, "proTeamAbbreviation", "pro_team_abbreviation")
    if direct:
        return str(direct).upper()
    team = _get(pro, "proTeam", "pro_team")
    if isinstance(team, dict):
        return str(_get(team, "abbreviation") or "").upper()
    if isinstance(team, str):
        return team.upper()
    return ""


_FLEA_DEF_POS = frozenset({"D/ST", "DST", "DEF", "D-ST", "DEFENSE"})


def _flea_is_defense(pro: dict) -> bool:
    """True when a Fleaflicker ``proPlayer`` is a team defense (D/ST)."""
    if not isinstance(pro, dict):
        return False
    return str(_get(pro, "position") or "").upper().strip() in _FLEA_DEF_POS


def _flea_dst_canonical(pro: dict) -> Optional[str]:
    """Sleeper-style DEF id (team code like ``SF``) for a Fleaflicker D/ST.

    App-wide the canonical id for a defense is its NFL team code (WAS, JAX,
    LAR) -- the same key ``teams_index`` and the team logos use. Fleaflicker
    joins by ``proPlayer.id`` / full name, which never matches a Sleeper
    defense entry, so plain name resolution dropped every D/ST from matchups
    and rosters. Map the team directly instead, the same way ESPN does.
    """
    try:
        from utils.utils import NFL_TEAMS, TEAM_ABBR_ALIASES, canon_team
    except Exception:
        # Slim CI has no ``requests``; fall back to name resolution.
        return None
    canon = canon_team(_flea_pro_team(pro)) or canon_team(
        _get(pro, "nameFull", "name_full") or ""
    )
    if not canon:
        return None
    canon = canon.upper()
    if canon in NFL_TEAMS:
        return canon
    # Feeds still sending JAC / WSH / LA: fold onto the site canonical code.
    alt = TEAM_ABBR_ALIASES.get(canon)
    return alt if alt in NFL_TEAMS else canon


def _flea_player_designation(pro: dict) -> Optional[dict]:
    """Provider-native designation for one ``proPlayer`` (Wave 2 PR 1).

    Real shape, captured live from league 92916 on 2026-11-05:

    * ``proPlayer.injury`` (FetchLeagueRosters, FetchRoster and
      FetchPlayerListing alike): ``{"typeAbbreviaition": "IR"`` (the
      feed's own misspelling), ``"description": "Thumb"`` (body part),
      ``"severity": "OUT"``, ``"typeFull": "Injured Reserve"``.
    * ``proPlayer.news`` (FetchRoster / FetchPlayerListing only; the bulk
      roster list carries none): a list of ``{"timeEpochMilli",
      "contents", "analysis"?, "title"?, "url"?}`` items.

    Returns a compact structured designation, or None when the player
    carries neither. The news side is captured as the latest item's
    title + timestamp only: news text is a display signal, never a
    role-state input in v1 (Wave 2 spec section 2.1 / open question 1).
    """
    if not isinstance(pro, dict):
        return None
    out: dict = {}
    injury = _get(pro, "injury")
    if isinstance(injury, dict) and injury:
        severity = str(_get(injury, "severity") or "").strip().upper()
        type_full = str(_get(injury, "typeFull", "type_full") or "").strip()
        if severity:
            out["injury_severity"] = severity
        if type_full:
            out["injury_type"] = type_full
        abbrev = _get(injury, "typeAbbreviaition", "typeAbbreviation",
                      "type_abbreviation")
        if abbrev:
            out["injury_abbrev"] = str(abbrev).strip()
        description = _get(injury, "description")
        if description:
            out["injury_description"] = str(description).strip()
        # Sleeper-shaped status so existing consumers (Start/Sit avail,
        # role state) can read the fresher Fleaflicker designation
        # without learning a second vocabulary. An Injured Reserve
        # typeFull is IR even though its severity reads OUT.
        if "INJURED RESERVE" in type_full.upper():
            out["injury_status"] = "IR"
        elif severity == "OUT":
            out["injury_status"] = "Out"
        elif severity == "QUESTIONABLE":
            out["injury_status"] = "Questionable"
        elif severity == "DOUBTFUL":
            out["injury_status"] = "Doubtful"
        elif severity:
            out["injury_status"] = severity.title()
    news = _get(pro, "news")
    if isinstance(news, list) and news:
        # Most recent item that carries a title wins (some items are
        # title-less link posts); the timestamp is that item's.
        best_title = ""
        best_ts = 0
        for item in news:
            if not isinstance(item, dict):
                continue
            title = str(_get(item, "title") or "").strip()
            if not title:
                continue
            try:
                ts = int(_get(item, "timeEpochMilli", "time_epoch_milli") or 0)
            except (TypeError, ValueError):
                ts = 0
            if not best_title or ts >= best_ts:
                best_title, best_ts = title, ts
        if best_title:
            out["news_title"] = best_title
            if best_ts > 0:
                out["news_time_epoch_milli"] = best_ts
    return out or None


def _flea_group_family(group_label: str) -> str:
    """Normalize 'Receiving Stats' / 'Passing' onto the family used in the map."""
    group = str(group_label or "").strip().lower()
    for family in ("receiving", "rushing", "passing", "kicking", "defense", "misc"):
        if family in group:
            return family
    return group


def _flea_stat_key(group_label: str, category: dict) -> Optional[str]:
    """Sleeper key for one Fleaflicker scoring category, or None if ambiguous."""
    cat = category if isinstance(category, dict) else {}
    group = _flea_group_family(group_label)
    abbrev = str(_get(cat, "abbreviation") or "").strip().lower().rstrip(".")
    name = str(
        _get(cat, "nameSingular", "name_singular", "namePlural", "name_plural") or ""
    ).strip().lower()
    if group and abbrev:
        mapped = _FLEA_STAT_BY_GROUP_ABBREV.get((group, abbrev))
        if mapped:
            return mapped
    if name:
        mapped = _FLEA_STAT_BY_NAME.get(name)
        if mapped:
            return mapped
        if "interception" in name:
            if "pass" in group:
                return "pass_int"
            if "defense" in group or group in {"dst", "d/st"}:
                return "def_int"
            return None
    return None


_FLEA_SKILL_POS = frozenset({"QB", "RB", "WR", "TE", "FB"})


def _flea_rule_positions(rule: dict) -> Optional[set[str]]:
    """Positions a Fleaflicker rule applies to, or None when it is league-wide."""
    if _get(rule, "applyToAll", "apply_to_all"):
        return None
    raw = _get(rule, "applyTo", "apply_to")
    if not raw:
        return None
    positions: set[str] = set()
    rows = raw if isinstance(raw, list) else [raw]
    for item in rows:
        if isinstance(item, str):
            label = item.strip().upper()
        elif isinstance(item, dict):
            label = str(item.get("label") or item.get("name") or "").strip().upper()
        else:
            continue
        if label:
            positions.add(label)
    return positions or None


def _flea_is_threshold_bonus(rule: dict) -> bool:
    """True for milestone extras, not per-stat rates.

    Fleaflicker lists both ``1 point for every 10 Receiving Yards`` and
    ``1 extra point when total Receiving Yards >= 150`` under the same
    ``Yd`` abbreviation. Treating the extra as a rate scored 83-yard
    games as 83 points and 9-catch bonuses as 2-PPR.
    """
    if not isinstance(rule, dict):
        return False
    if _get(rule, "boundLower", "bound_lower") is not None:
        return True
    if _get(rule, "boundUpper", "bound_upper") is not None:
        return True
    text = f"{rule.get('description') or ''} {rule.get('template') or ''}".lower()
    if "extra point" in text or "when total" in text:
        return True
    return False


def _flea_points_per(rule: dict) -> Optional[float]:
    """Per-stat rate. Prefer ``pointsPer`` (already 0.04 / yard) over raw points."""
    if not isinstance(rule, dict):
        return None
    pper = _get(rule, "pointsPer", "points_per")
    if pper is not None:
        return _num(pper)
    pts_raw = _get(rule, "points")
    if pts_raw is None:
        return None
    pts = _num(pts_raw)
    every = _get(rule, "forEvery", "for_every")
    if every is not None:
        ev = _num(every)
        if ev and ev != 1.0:
            return pts / ev
    return pts


def _name_index_from_players(index: dict, normalize_name) -> dict:
    """name -> [(pos, team, canonical_id), ...] so namesakes stay distinct."""
    by_name: dict[str, list[tuple[str, str, str]]] = {}
    for canonical, info in (index or {}).items():
        if not isinstance(info, dict):
            continue
        name = normalize_name(info.get("full_name") or info.get("name") or "")
        if not name:
            continue
        entry = (_index_pos(info), _index_team(info), str(canonical))
        bucket = by_name.setdefault(name, [])
        if entry not in bucket:
            bucket.append(entry)
    return by_name


# First-name diminutives the feeds disagree on: Fleaflicker lists
# "Kenny Gainwell" while the player index carries "Kenneth Gainwell", and
# exact-name resolution dropped him from rosters and matchup boards
# entirely (his starting slot rendered as a blank 0.0). Consulted only
# when the exact name has no candidate at all, so a real namesake with
# the literal name always wins.
_FIRST_NAME_VARIANTS: dict[str, frozenset] = {}
for _group in (
    {"kenneth", "kenny", "ken"},
    {"joshua", "josh"},
    {"michael", "mike"},
    {"matthew", "matt"},
    {"christopher", "chris"},
    {"nicholas", "nick"},
    {"william", "will", "willie", "billy"},
    {"robert", "rob", "bobby"},
    {"richard", "rick", "rich"},
    {"james", "jim", "jimmy"},
    {"john", "johnny"},
    {"joseph", "joe", "joey"},
    {"daniel", "dan", "danny"},
    {"david", "dave"},
    {"thomas", "tom", "tommy"},
    {"charles", "charlie", "chuck"},
    {"edward", "ed", "eddie"},
    {"anthony", "tony"},
    {"andrew", "andy", "drew"},
    {"benjamin", "ben"},
    {"samuel", "sam", "sammy"},
    {"nathaniel", "nathan", "nate"},
    {"zachary", "zach", "zack"},
    {"alexander", "alex"},
    {"jonathan", "jon"},
    {"patrick", "pat"},
    {"timothy", "tim"},
    {"steven", "stephen", "steve"},
    {"gabriel", "gabe"},
    {"mitchell", "mitch"},
    {"cameron", "cam"},
):
    for _token in _group:
        _FIRST_NAME_VARIANTS[_token] = frozenset(_group - {_token})
del _group, _token


def _norm_name_candidate(cand) -> tuple[str, str, Any]:
    """Accept (pos, id), (pos, team, id), or a bare id."""
    if isinstance(cand, (list, tuple)):
        if len(cand) >= 3:
            return str(cand[0] or "").upper(), str(cand[1] or "").upper(), cand[2]
        if len(cand) == 2:
            return str(cand[0] or "").upper(), "", cand[1]
        if len(cand) == 1:
            return "", "", cand[0]
    return "", "", cand


def _pick_canonical(
    by_name: dict, name: str, flea_pos: str = "", flea_team: str = "",
) -> Optional[str]:
    """Resolve a Fleaflicker name/pos/team onto a Sleeper id.

    ``players_index`` has duplicate names (Lamar Jackson QB BAL vs CB ATL,
    DeVonta Smith WR PHI vs CB CAR, Josh Allen QB BUF vs DE JAX). Prefer
    exact position + NFL team, then position, then the matching team --
    never the IDP namesake that used to paint Lamar as IDP / FA.
    """
    if not name:
        return None
    # Legacy {(name, pos): id} map from older tests / callers.
    if by_name and isinstance(next(iter(by_name.keys()), None), tuple):
        pos = (flea_pos or "").upper()
        hit = by_name.get((name, pos))
        if hit:
            return hit
        return next((v for (n, _), v in by_name.items() if n == name), None)

    candidates = [_norm_name_candidate(c) for c in (by_name.get(name) or [])]
    candidates = [c for c in candidates if c[2] is not None]
    if not candidates:
        # Exact name missed: retry with a diminutive first name swapped in
        # (same surname), e.g. "kenny gainwell" -> "kenneth gainwell". The
        # position/team preference below still arbitrates the result.
        parts = str(name or "").split(" ", 1)
        if len(parts) == 2:
            for variant in sorted(_FIRST_NAME_VARIANTS.get(parts[0], ())):
                alt = [_norm_name_candidate(c) for c in (by_name.get(f"{variant} {parts[1]}") or [])]
                alt = [c for c in alt if c[2] is not None]
                if alt:
                    candidates = alt
                    break
    if not candidates:
        return None
    pos = (flea_pos or "").upper()
    team_keys = _team_keys(flea_team)

    def team_ok(cand_team: str) -> bool:
        return bool(team_keys and (_team_keys(cand_team) & team_keys))

    def first(rows: list[tuple[str, str, Any]]) -> Optional[str]:
        if not rows:
            return None
        if team_keys:
            matched = [c for c in rows if team_ok(c[1])]
            if matched:
                return matched[0][2]
        return rows[0][2]

    if pos:
        exact = [c for c in candidates if c[0] == pos]
        hit = first(exact)
        if hit:
            return hit
    if team_keys:
        skill_team = [c for c in candidates if c[0] in _SKILL_POS and team_ok(c[1])]
        if skill_team:
            return skill_team[0][2]
        any_team = [c for c in candidates if team_ok(c[1])]
        if any_team:
            return any_team[0][2]
    if pos in _SKILL_POS or not pos:
        skill = [c for c in candidates if c[0] in _SKILL_POS]
        hit = first(skill)
        if hit:
            return hit
    if pos in _SKILL_POS:
        non_idp = [c for c in candidates if c[0] not in _IDP_POS]
        hit = first(non_idp)
        if hit:
            return hit
    return candidates[0][2]


def _request_get(url: str, **kwargs):
    import requests
    for attempt in range(_TRANSIENT_RETRY_ATTEMPTS):
        try:
            return requests.get(url, **kwargs)
        except (requests.Timeout, requests.ConnectionError) as exc:
            if attempt + 1 >= _TRANSIENT_RETRY_ATTEMPTS:
                raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.") from exc
            logger.debug(
                "Fleaflicker GET %s on attempt %d; retrying",
                type(exc).__name__, attempt + 1,
            )
            time.sleep(_TRANSIENT_RETRY_SLEEP)
        except requests.RequestException as exc:
            raise ProviderUnavailableError("Fleaflicker returned an invalid response.") from exc
    raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.")


def _request_post(url: str, **kwargs):
    import requests
    for attempt in range(_TRANSIENT_RETRY_ATTEMPTS):
        try:
            return requests.post(url, **kwargs)
        except (requests.Timeout, requests.ConnectionError) as exc:
            if attempt + 1 >= _TRANSIENT_RETRY_ATTEMPTS:
                raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.") from exc
            logger.debug(
                "Fleaflicker POST %s on attempt %d; retrying",
                type(exc).__name__, attempt + 1,
            )
            time.sleep(_TRANSIENT_RETRY_SLEEP)
        except requests.RequestException as exc:
            raise ProviderUnavailableError("Fleaflicker returned an invalid response.") from exc
    raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.")


def _raise_for_status(response) -> None:
    """Translate checked HTTP failures without importing requests at collection.

    Successful mocked responses must not require ``requests`` so the lightweight
    unit-test job (pytest only) can exercise provider auth paths.
    """
    status = getattr(response, "status_code", None)
    try:
        if status is not None and 200 <= int(status) < 400:
            return
    except (TypeError, ValueError):
        pass
    import requests
    try:
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.") from exc


def _response_looks_like_html(response) -> bool:
    content_type = str((getattr(response, "headers", None) or {}).get("Content-Type") or "").lower()
    if "text/html" in content_type or "application/xhtml" in content_type:
        return True
    text = (getattr(response, "text", None) or "")[:200].lstrip().lower()
    return text.startswith("<!doctype html") or text.startswith("<html")


def _classify_http_error(response, method: str, league_id: str):
    """Map upstream HTTP failures to provider errors without leaking bodies."""
    status = getattr(response, "status_code", None)
    log = logger.debug if status == 400 else logger.warning
    log(
        "Fleaflicker HTTP failure method=%s league=%s status=%s content_type=%s html=%s",
        method, league_id, status,
        (getattr(response, "headers", None) or {}).get("Content-Type"),
        _response_looks_like_html(response),
    )
    # Edge/WAF HTML blocks are infrastructure, not "private league" auth.
    if status in (401, 403) and _response_looks_like_html(response):
        raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.")
    if status in (401, 403):
        raise ProviderAuthenticationError(
            "This Fleaflicker league is private or requires authentication."
        )
    if status == 404:
        raise LeagueNotFoundError("No Fleaflicker league was found for that ID and season.")
    raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.")


def _num(value, default=0.0):
    """Read a number that may be absent (omitted zero) or wrapped as {value}."""
    if isinstance(value, dict):
        value = value.get("value")
        if isinstance(value, dict):
            value = value.get("value")
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _optional_num(value):
    """Return a published numeric value, without turning absence into zero."""
    if isinstance(value, dict):
        value = value.get("value")
        if isinstance(value, dict):
            value = value.get("value")
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value, default=0):
    try:
        return int(_num(value, default))
    except (TypeError, ValueError):
        return default


def _get(data: dict, *keys, default=None):
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


def normalize_auth_token(token: Optional[str]) -> str:
    """Return a clean Authorization token; strip an optional Bearer prefix."""
    value = str(token or "").strip()
    if value.lower().startswith("bearer "):
        value = value[7:].strip()
    return value


def login(email: str, password: str) -> str:
    """Exchange email/password for a session token. Does not persist the password.

    Fleaflicker's undocumented ``/api/Login`` expects ``loginId`` (typically the
    account email), not ``email``. Sending ``email`` returns an HTML 400.
    """
    email = str(email or "").strip()
    password = str(password or "")
    if not email or not password:
        raise ProviderAuthenticationError("Fleaflicker email and password are required.")
    try:
        response = _request_post(
            f"{BASE_URL}/Login",
            params={"sport": SPORT},
            json={"loginId": email, "password": password},
            timeout=TIMEOUT,
            headers={**_HEADERS, "Content-Type": "application/json"},
        )
        # Bad request bodies used to be HTML 400 and looked like an outage.
        if response.status_code >= 400:
            if response.status_code in (401, 403) and not _response_looks_like_html(response):
                raise ProviderAuthenticationError("Fleaflicker rejected that email or password.")
            if _response_looks_like_html(response) or response.status_code >= 500:
                logger.warning(
                    "Fleaflicker Login HTTP failure status=%s content_type=%s html=%s",
                    response.status_code,
                    (getattr(response, "headers", None) or {}).get("Content-Type"),
                    _response_looks_like_html(response),
                )
                raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.")
            raise ProviderAuthenticationError("Fleaflicker rejected that email or password.")
        if _response_looks_like_html(response):
            raise ProviderUnavailableError("Fleaflicker returned an invalid login response.")
        payload = response.json()
    except (ProviderAuthenticationError, ProviderUnavailableError):
        raise
    except ValueError as exc:
        raise ProviderUnavailableError("Fleaflicker returned an invalid login response.") from exc
    if not isinstance(payload, dict):
        raise ProviderUnavailableError("Fleaflicker returned an invalid login response.")
    failure = payload.get("failure")
    if failure:
        # LOGIN_CAPTCHA_REQUIRED / unknown ids still mean the user cannot proceed
        # with password auth -- surface as auth, not as a generic outage.
        raise ProviderAuthenticationError("Fleaflicker rejected that email or password.")
    user = payload.get("user") or {}
    token = normalize_auth_token(user.get("token") if isinstance(user, dict) else "")
    if not token:
        raise ProviderAuthenticationError("Fleaflicker login did not return a session token.")
    owner_id = _get(user, "id") if isinstance(user, dict) else None
    return {
        "token": token,
        "user_id": str(owner_id) if owner_id is not None else None,
    }


def _epoch_ms(value) -> Optional[int]:
    """Parse Fleaflicker int64 epoch-milli fields (often returned as strings)."""
    if value is None or value == "":
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _draft_time_ms(league: dict) -> Optional[int]:
    """Scheduled live-draft start from the league payload, if set."""
    if not isinstance(league, dict):
        return None
    return _epoch_ms(
        _get(
            league,
            "draft_live_time_epoch_milli",
            "draftLiveTimeEpochMilli",
        )
    )


def _fleaflicker_sleeper_league_type(max_keepers: int, team_count: int) -> tuple[int, str]:
    """Map Fleaflicker keeper limits to Sleeper settings.type + league_type.

    Fleaflicker publishes ``max_keepers`` on the league object from
    FetchLeagueStandings. ffscrapr treats ``max_keepers * team_count > 250`` as
    dynasty (whole-roster retention); smaller positive limits are keeper leagues.
    """
    keepers = max(0, int(max_keepers or 0))
    teams = max(1, int(team_count or 1))
    if keepers <= 0:
        return 0, "redraft"
    if keepers * teams > 250:
        return 2, "dynasty"
    return 1, "keeper"


def _fleaflicker_draft_status(league: Optional[dict]) -> str:
    """Read FetchLeagueStandings ``draft_status``.

    The protobuf default is ``NOT_YET_DRAFTED`` and is omitted from JSON, so a
    league that has not drafted yet arrives with no field. Treat that as
    pre-draft -- never as an empty string that later looks like ``complete``.
    """
    raw = _get(league or {}, "draft_status", "draftStatus")
    status = str(raw or "").strip().upper()
    return status or "NOT_YET_DRAFTED"


def _normalize_fleaflicker_draft_status(
    flea_status: Optional[str],
    *,
    is_in_progress: bool = False,
    pick_count: int = 0,
) -> str:
    """Map Fleaflicker draft state to Sleeper-compatible status strings."""
    status = str(flea_status or "").strip().upper() or "NOT_YET_DRAFTED"
    if is_in_progress or status == "DRAFT_IN_PROGRESS":
        return "drafting"
    if status == "POST_DRAFT":
        return "complete"
    if status == "NOT_YET_DRAFTED":
        return "pre_draft"
    # Unknown leftover labels only. Omitted / pre-draft status used to fall
    # through to this and treat last year's draft-board rows as complete.
    if pick_count > 0:
        return "complete"
    return "pre_draft"


def resolve_fleaflicker_team_id(
    users: list[dict],
    *,
    team_id: Optional[str] = None,
    flea_user_id: Optional[str] = None,
) -> Optional[str]:
    """Map an explicit team id or Fleaflicker owner id to a league roster id."""
    if team_id:
        wanted = str(team_id)
        for user in users or []:
            roster_id = str(user.get("roster_id") or user.get("user_id") or "")
            if roster_id == wanted or str(user.get("user_id") or "") == wanted:
                return roster_id or wanted
        return wanted
    if not flea_user_id:
        return None
    wanted_owner = str(flea_user_id)
    for user in users or []:
        meta = user.get("metadata") or {}
        if str(meta.get("flea_owner_id") or "") == wanted_owner:
            return str(user.get("roster_id") or user.get("user_id") or "") or None
    return None


def resolve_credentials(
    league_id: str, season: int, *, token: Optional[str] = None,
) -> Optional[str]:
    """Prefer an explicit token, then account-stored / staged private credentials."""
    explicit = normalize_auth_token(token)
    if explicit:
        return explicit
    try:
        from flask import has_request_context, session
        if not has_request_context():
            return None
        account_id = session.get("account_id")
        if account_id:
            from dashboard_services.accounts import get_provider_league_credentials
            stored = get_provider_league_credentials(
                int(account_id), "fleaflicker", league_id, season,
            ) or {}
            return normalize_auth_token(stored.get("token"))
        pending = session.get("pending_provider_connection_token")
        if pending:
            from dashboard_services.accounts import peek_private_provider_connection
            staged = peek_private_provider_connection(
                pending, "fleaflicker", league_id, season,
            ) or {}
            return normalize_auth_token(staged.get("token"))
    except Exception:
        logger.debug("Fleaflicker credential lookup failed", exc_info=True)
    return None


class FleaflickerProvider(ProviderAdapter):
    metadata = ProviderMetadata(
        "fleaflicker", "Fleaflicker", "league_id", capabilities=frozenset({
            LEAGUE, USERS, ROSTERS, STARTERS, MATCHUPS, STANDINGS,
            TRANSACTIONS, TRADES, DRAFTS, DRAFT_RESULTS, TRADED_PICKS,
            FUTURE_PICKS, HISTORY, SCORING_SETTINGS, ROSTER_SETTINGS, BRACKET,
        }),
    )

    def _call(
        self, method: str, league_id: str, season: int, *, ttl=300,
        token: Optional[str] = None, include_season: Optional[bool] = None, **params,
    ) -> dict:
        league_id = str(league_id).strip()
        if not league_id.isdigit() or not (2000 <= _int(season) <= 2100):
            raise LeagueNotFoundError("Invalid Fleaflicker league ID or season.")
        auth = resolve_credentials(league_id, season, token=token)
        if include_season is None:
            include_season = method not in _NO_SEASON
        key = (
            method, league_id, int(season) if include_season else 0,
            auth or "", include_season, tuple(sorted(params.items())),
        )
        optional = method in _OPTIONAL_METHODS
        cached = _CACHE.get(key)
        if cached and time.monotonic() - cached[0] < ttl:
            return cached[1]
        _raise_if_host_down(auth)
        # Per-league circuit breaker: while this league's cooldown is open,
        # fail immediately with the remembered outage error instead of
        # paying another live fan-out (see _LEAGUE_BREAKER_COOLDOWN_S).
        # Cached payloads above still serve; only live calls are gated.
        breaker_exc = _league_breaker_failure(league_id)
        if breaker_exc is not None:
            raise breaker_exc
        failed = _cached_failure(_FAIL_CACHE, key, _FAIL_TTL)
        if failed is not None:
            raise failed
        with _lock_for(key):
            cached = _CACHE.get(key)
            if cached and time.monotonic() - cached[0] < ttl:
                return cached[1]
            _raise_if_host_down(auth)
            breaker_exc = _league_breaker_failure(league_id)
            if breaker_exc is not None:
                raise breaker_exc
            failed = _cached_failure(_FAIL_CACHE, key, _FAIL_TTL)
            if failed is not None:
                raise failed
            query = {"sport": SPORT, "league_id": int(league_id), **params}
            if include_season:
                query["season"] = int(season)
            headers = dict(_HEADERS)
            if auth:
                headers["Authorization"] = auth
            try:
                response = None
                for attempt in range(_TRANSIENT_RETRY_ATTEMPTS):
                    response = _request_get(
                        f"{BASE_URL}/{method}",
                        params=query,
                        timeout=OPTIONAL_TIMEOUT if optional else TIMEOUT,
                        headers=headers,
                    )
                    if response.status_code < 500 or attempt + 1 >= _TRANSIENT_RETRY_ATTEMPTS:
                        break
                    logger.debug(
                        "Fleaflicker HTTP %s on attempt %d method=%s; retrying",
                        response.status_code, attempt + 1, method,
                    )
                    time.sleep(_TRANSIENT_RETRY_SLEEP)
                if response.status_code >= 400:
                    _classify_http_error(response, method, league_id)
                if _response_looks_like_html(response):
                    logger.warning(
                        "Fleaflicker non-JSON body method=%s league=%s status=%s",
                        method, league_id, response.status_code,
                    )
                    raise ProviderUnavailableError("Fleaflicker returned an invalid response.")
                payload = response.json()
            except (ProviderAuthenticationError, LeagueNotFoundError, ProviderUnavailableError) as exc:
                _remember_failure(key, exc)
                # Optional detail endpoints fail independently in practice.  A
                # single game boxscore must not poison the league-wide host
                # breaker and prevent the next game's boxscore from loading.
                # A 4xx means the host answered: method-specific edge/WAF blocks
                # (e.g. an HTML 403 on FetchLeagueScoreboard while standings
                # succeed) must not trip the host-wide breaker either.  Only
                # network failures and 5xx trip it.
                status = response.status_code if response is not None else None
                host_might_be_down = status is None or status >= 500
                if (isinstance(exc, ProviderUnavailableError)
                        and method != "FetchLeagueBoxscore"
                        and host_might_be_down):
                    _trip_host_down(auth, exc)
                    # Same host-level failure, scoped to this league: open
                    # its circuit breaker so the rest of this build (and
                    # any rebuild inside the cooldown) falls back to stale
                    # / pending instead of paying the fan-out per key.
                    _trip_league_breaker(league_id, exc)
                raise
            except ValueError as exc:
                logger.warning(
                    "Fleaflicker call failed method=%s league=%s error=%s",
                    method, league_id, type(exc).__name__,
                )
                raise ProviderUnavailableError("Fleaflicker returned an invalid response.") from exc
            if not isinstance(payload, dict):
                raise ProviderUnavailableError("Fleaflicker returned an invalid response.")
            error = payload.get("error")
            if error:
                message = str(error.get("message") if isinstance(error, dict) else error).lower()
                if any(x in message for x in ("private", "auth", "login", "permission", "forbidden")):
                    raise ProviderAuthenticationError(
                        "This Fleaflicker league is private or requires authentication."
                    )
                if "not found" in message:
                    raise LeagueNotFoundError("No Fleaflicker league was found for that ID and season.")
                logger.warning(
                    "Fleaflicker API error method=%s league=%s message=%s",
                    method, league_id, message[:120],
                )
                raise ProviderUnavailableError("Fleaflicker returned an invalid response.")
            _CACHE[key] = (time.monotonic(), payload)
            _prune_payload_cache()
            return payload

    def connect_league(self, league_id: str, season: int, *, token: Optional[str] = None) -> dict:
        """Validate access and return a minimal league summary for connect flows."""
        league = self.get_league(league_id, season, token=token)
        return {"name": league.get("name"), "league_id": league.get("league_id"),
                "season": league.get("season"), "total_rosters": league.get("total_rosters")}

    def get_league(self, league_id, season, *, token: Optional[str] = None):
        standings = None
        try:
            standings = self._call(
                "FetchLeagueStandings", league_id, season, ttl=1800, token=token,
            )
        except LeagueNotFoundError:
            standings = None
        league = (standings or {}).get("league") or {}
        teams = self._teams_from_standings(standings or {})
        # Early / rolled season: season-specific standings can 404 or come back
        # empty before Fleaflicker opens that year -- retry without season.
        if not league and not teams:
            standings = self._call(
                "FetchLeagueStandings", league_id, season, ttl=1800, token=token,
                include_season=False,
            )
            league = standings.get("league") or {}
            teams = self._teams_from_standings(standings)
        if not league and not teams:
            raise LeagueNotFoundError("No Fleaflicker league was found for that ID and season.")
        # Rules are optional for connect/preview: standings alone identifies the league.
        # FetchLeagueRules does not take season; never fail the whole connect on rules.
        rules: dict = {}
        try:
            rules = self._call(
                "FetchLeagueRules", league_id, season, ttl=3600, token=token,
                include_season=False,
            )
        except Exception:
            logger.warning(
                "Fleaflicker rules unavailable league=%s season=%s", league_id, season,
                exc_info=True,
            )
        total_rosters = _int(_get(league, "size")) or len(teams)
        max_keepers = _int(_get(league, "max_keepers", "maxKeepers"))
        sleeper_type, league_type = _fleaflicker_sleeper_league_type(
            max_keepers, total_rosters,
        )
        playoff_week_start = (
            _int(_get(league, "playoff_week_start", "playoffStartWeek", "playoff_start_week"))
            or _int(_get(rules, "playoff_week_start", "playoffStartWeek"))
            or 15
        )
        playoff_teams = (
            _int(_get(league, "playoff_teams", "playoffTeams", "num_playoff_teams"))
            or _int(_get(rules, "playoff_teams", "playoffTeams"))
            or 6
        )
        settings: dict[str, Any] = {
            "type": sleeper_type,
            "league_type": league_type,
            "draft_status": _fleaflicker_draft_status(league),
            "playoff_week_start": playoff_week_start,
            "playoff_teams": playoff_teams,
            # Fleaflicker's API never publishes playoff settings, so the
            # two values above are unverified defaults. Say so explicitly
            # (Wave 1): the league-rules record resolves the real format
            # via derivation or user confirmation, and the championship
            # gate reads this flag.
            "playoff_format_verified": False,
        }
        if max_keepers > 0:
            settings["max_keepers"] = max_keepers
        # Division play is published only as the standings payload's
        # divisions[] grouping: expose the count on settings and the
        # names as league metadata division_N (division_name_map reads
        # both). Flat leagues (single bucket) stay division-free.
        div_names = self._divisions_from_standings(standings or {})["names"]
        metadata: dict[str, Any] = {"provider": "fleaflicker"}
        if len(div_names) >= 2:
            settings["divisions"] = len(div_names)
            for idx in sorted(div_names):
                metadata[f"division_{idx}"] = div_names[idx]
        return {
            "league_id": str(_get(league, "id") or league_id),
            "season": int(_get(standings or {}, "season") or season),
            "name": _get(league, "name") or f"Fleaflicker League {league_id}",
            "total_rosters": total_rosters,
            "draft_day": _draft_time_ms(league),
            "settings": settings,
            "scoring_settings": self._scoring(rules),
            "roster_positions": self._positions(rules, league=league),
            "metadata": metadata,
        }

    def get_users(self, league_id, season, *, token: Optional[str] = None):
        standings = self._call("FetchLeagueStandings", league_id, season, ttl=1800, token=token)
        out = []
        for team in self._teams_from_standings(standings):
            owners = team.get("owners") or []
            owner = owners[0] if owners else {}
            team_id = _get(team, "id")
            if team_id is None:
                continue
            display = (
                _get(owner, "displayName", "display_name")
                or _get(team, "name")
                or f"Team {team_id}"
            )
            team_name = _get(team, "name") or f"Team {team_id}"
            owner_id = _get(owner, "id")
            out.append({
                # Align with rosters.owner_id (team id), same pattern as MFL franchises.
                "user_id": str(team_id),
                "roster_id": _int(team_id),
                "display_name": display,
                "avatar": _get(owner, "avatarUrl", "avatar_url"),
                "league_id": str(league_id),
                "metadata": {
                    "team_name": team_name,
                    "provider_team_id": str(team_id),
                    "flea_owner_id": str(owner_id) if owner_id is not None else None,
                },
            })
        return out

    @staticmethod
    def _build_name_index() -> dict:
        # utils.utils imports requests at module load. The unit-test CI job does
        # not install that stack, so fail soft and let xwalk handle IDs.
        try:
            from utils.utils import load_players_index, normalize_name
            return _name_index_from_players(load_players_index() or {}, normalize_name)
        except Exception as exc:
            logger.debug("Fleaflicker name index unavailable error=%s", type(exc).__name__)
            return {}

    @staticmethod
    def _canonical_lookup(pro: dict, xwalk: dict, by_name: dict) -> Optional[str]:
        # Team defenses never match a Sleeper player id or name, so resolve
        # them to their NFL team code before the id/name paths drop them.
        if _flea_is_defense(pro):
            did = _flea_dst_canonical(pro)
            if did:
                return did
        pid = _get(pro, "id")
        if pid is not None:
            cached = xwalk.get(str(pid))
            if cached:
                return cached
        try:
            from utils.utils import normalize_name
            name = normalize_name(_get(pro, "nameFull", "name_full") or "")
        except Exception:
            return None
        pos = str(_get(pro, "position") or "").upper()
        if not name:
            return None
        return _pick_canonical(by_name, name, pos, _flea_pro_team(pro))

    @staticmethod
    def _slot_group_label(group_label: str, slot: dict) -> str:
        pos = slot.get("position") or {}
        group = str(_get(pos, "group") or group_label or "").upper()
        if group:
            return group
        # FetchLeagueBoxscore's bench group arrives with no group label at
        # either level (verified live, league 92916 Week 15 2026): the group
        # dict omits "group" entirely and each slot's position carries only
        # its display label, e.g. {"label": "BN", "max": 10}. Without this
        # fallback the bucket is "" and _starters_from_boxscore skips every
        # bench slot, so a team with no IR/taxi players ends up with
        # players == starters and the matchup builder mistakes its real
        # lineup for a full-roster dump and deletes it (opponent shows
        # 0.0). Fall back to the label only when it names a known bucket;
        # starter slots carry position labels (QB, RB, ...) that are in no
        # bucket set, so they are unaffected.
        label = str(_get(pos, "label") or "").upper()
        if label in (_START_GROUPS | _BENCH_GROUPS | _IR_GROUPS | _TAXI_GROUPS):
            return label
        return ""

    def _parse_fetch_roster_groups(
        self, detail: dict, xwalk: dict, by_name: dict,
    ) -> tuple[list[str], list[str], list[str], list[str], set[str],
               list[str], bool, dict]:
        players, starters, reserve, taxi = [], [], [], []
        keepers: list[str] = []
        keeper_seen = False
        designations: dict = {}
        seen: set[str] = set()
        for group in detail.get("groups") or []:
            group_label = str(group.get("group") or "").upper()
            for slot in group.get("slots") or []:
                lp = slot.get("leaguePlayer") or slot.get("league_player") or {}
                pro = lp.get("proPlayer") or lp.get("pro_player") or {}
                bucket = self._slot_group_label(group_label, slot)
                # Designated-keeper truth (Wave 1): the flag rides on
                # leaguePlayer in every group (starters, bench, IR) but
                # is only present when true in this feed. Any slot
                # carrying the key means the league supplied designation
                # data for this roster.
                is_keeper = lp.get("isKeeper")
                if is_keeper is None:
                    is_keeper = lp.get("is_keeper")
                if is_keeper is not None:
                    keeper_seen = True
                if _get(pro, "id") is None:
                    if bucket in _START_GROUPS:
                        starters.append("0")
                    continue
                cid = self._canonical_lookup(pro, xwalk, by_name)
                if not cid:
                    if bucket in _START_GROUPS:
                        starters.append("0")
                    continue
                if cid in seen:
                    continue
                seen.add(cid)
                players.append(cid)
                designation = _flea_player_designation(pro)
                if designation:
                    designations[cid] = designation
                if is_keeper:
                    keepers.append(cid)
                if bucket in _START_GROUPS:
                    starters.append(cid)
                elif bucket in _IR_GROUPS:
                    reserve.append(cid)
                elif bucket in _TAXI_GROUPS:
                    taxi.append(cid)
        return (players, starters, reserve, taxi, seen, keepers,
                keeper_seen, designations)

    def _canonical_map(self, league_id, season, *, token: Optional[str] = None):
        auth = resolve_credentials(str(league_id), season, token=token) or ""
        cache_key = (str(league_id), int(season), auth)
        hit = _XWALK.get(cache_key)
        if hit:
            ts, payload = hit
            ttl = _FAIL_TTL if payload is None else _XWALK_TTL
            if time.monotonic() - ts < ttl:
                return payload or {}
        try:
            _raise_if_host_down(auth)
        except ProviderUnavailableError:
            return {}
        try:
            # Name index is optional (slim CI has no requests). Still hit
            # FetchLeagueRosters so an upstream outage trips the host breaker.
            by_name = self._build_name_index()
            try:
                from utils.utils import normalize_name
            except Exception:
                def normalize_name(value):
                    return str(value or "").strip().lower()
            out = {}
            raw = self._call("FetchLeagueRosters", league_id, season, ttl=300, token=token)
            for roster in raw.get("rosters") or []:
                for player in roster.get("players") or []:
                    pro = player.get("proPlayer") or player.get("pro_player") or {}
                    pid = _get(pro, "id")
                    if pid is None:
                        continue
                    if _flea_is_defense(pro):
                        did = _flea_dst_canonical(pro)
                        if did:
                            out[str(pid)] = did
                        continue
                    name = normalize_name(_get(pro, "nameFull", "name_full") or "")
                    pos = str(_get(pro, "position") or "").upper()
                    if not name:
                        continue
                    canonical = _pick_canonical(by_name, name, pos, _flea_pro_team(pro))
                    if canonical:
                        out[str(pid)] = canonical
            _XWALK[cache_key] = (time.monotonic(), out)
            return out
        except Exception as exc:
            _XWALK[cache_key] = (time.monotonic(), None)
            _warn_crosswalk_once(exc)
            return {}

    @staticmethod
    def _settings_from_standings_team(team: dict) -> dict:
        """Sleeper-shaped roster settings from a standings team row.

        FetchLeagueStandings carries each team's recordOverall, pointsFor /
        pointsAgainst and waiverPosition. get_rosters used to keep only the
        team name and ship ``settings: {}``, so every downstream record read
        (matchup preview headers, standings rank sort) saw 0-0 for every
        Fleaflicker team all season.
        """
        def _stat(blob, *keys) -> float:
            if isinstance(blob, dict):
                for key in keys:
                    val = _optional_num(_get(blob, key))
                    if val is not None:
                        return val
                return 0.0
            return _optional_num(blob) or 0.0

        record = team.get("recordOverall") or team.get("record_overall") or {}
        points_for = _stat(team.get("pointsFor") or team.get("points_for"), "value")
        points_against = _stat(
            team.get("pointsAgainst") or team.get("points_against"), "value",
        )
        pf_whole = int(points_for)
        pa_whole = int(points_against)
        return {
            "wins": _int(_get(record, "wins")),
            "losses": _int(_get(record, "losses")),
            "ties": _int(_get(record, "ties")),
            "fpts": pf_whole,
            "fpts_decimal": int(round((points_for - pf_whole) * 100)),
            "fpts_against": pa_whole,
            "fpts_against_decimal": int(round((points_against - pa_whole) * 100)),
            "ppts": 0,
            "ppts_decimal": 0,
            "total_moves": 0,
            "waiver_budget_used": 0,
            "waiver_position": _int(
                _get(team, "waiverPosition", "waiver_position")
            ),
        }

    def get_rosters(self, league_id, season, *, token: Optional[str] = None):
        raw = self._call("FetchLeagueRosters", league_id, season, ttl=300, token=token)
        by_name = self._build_name_index()
        xwalk = self._canonical_map(league_id, season, token=token)
        team_names = {}
        team_settings = {}
        team_divisions = {}
        try:
            standings = self._call(
                "FetchLeagueStandings", league_id, season, ttl=1800, token=token,
            )
            team_divisions = self._divisions_from_standings(standings)["by_team"]
            for team in self._teams_from_standings(standings):
                tid = _get(team, "id")
                if tid is not None:
                    team_names[str(tid)] = _get(team, "name") or f"Team {tid}"
                    team_settings[str(tid)] = self._settings_from_standings_team(team)
                    # Division play lives only in the standings payload's
                    # divisions[] grouping; stamp it here or standings
                    # render flat (resolve_divisions reads settings).
                    div = team_divisions.get(str(tid))
                    if div:
                        team_settings[str(tid)]["division"] = div[0]
        except Exception:
            logger.debug("Fleaflicker standings unavailable for roster names", exc_info=True)
        out = []
        roster_detail_unavailable = False
        for roster in raw.get("rosters") or []:
            team = roster.get("team") or {}
            team_id = _get(team, "id")
            if team_id is None:
                continue
            team_name = team_names.get(str(team_id)) or _get(team, "name") or f"Team {team_id}"
            entries = roster.get("players") or []
            players, starters, reserve, taxi = [], [], [], []
            keepers: list[str] = []
            keeper_seen = False
            designations: dict = {}
            seen: set[str] = set()
            mapped_flat = 0
            # FetchRoster carries START/BENCH groups; the bulk roster list does not.
            # One upstream outage used to sequentially timeout every team.
            if not roster_detail_unavailable:
                try:
                    detail = self._call(
                        "FetchRoster", league_id, season, ttl=300, token=token,
                        team_id=int(team_id),
                    )
                    (players, starters, reserve, taxi, seen,
                     keepers, keeper_seen,
                     designations) = self._parse_fetch_roster_groups(
                        detail, xwalk, by_name,
                    )
                except ProviderUnavailableError:
                    roster_detail_unavailable = True
                    logger.debug(
                        "Fleaflicker FetchRoster unavailable league=%s; "
                        "using bulk roster list for remaining teams",
                        league_id,
                    )
                except Exception:
                    logger.debug("Fleaflicker FetchRoster lineup parse failed", exc_info=True)
            starter_set = set(starters)
            for player in entries:
                pro = player.get("proPlayer") or player.get("pro_player") or {}
                if _get(pro, "id") is None:
                    continue
                cid = self._canonical_lookup(pro, xwalk, by_name)
                if not cid:
                    continue
                mapped_flat += 1
                # Keeper flags on bulk entries too (same leaguePlayer
                # shape); when the bulk payload carries none, designations
                # come only from the FetchRoster path above.
                entry_keeper = player.get("isKeeper")
                if entry_keeper is None:
                    entry_keeper = player.get("is_keeper")
                if entry_keeper is None:
                    nested_lp = player.get("leaguePlayer") \
                        or player.get("league_player") or {}
                    entry_keeper = nested_lp.get("isKeeper") \
                        if isinstance(nested_lp, dict) else None
                if entry_keeper is not None:
                    keeper_seen = True
                    if entry_keeper and cid not in keepers:
                        keepers.append(cid)
                # Designations on bulk entries too (injury rides on
                # proPlayer there; news does not). FetchRoster's richer
                # capture wins: only fill gaps it left.
                if cid not in designations:
                    bulk_designation = _flea_player_designation(pro)
                    if bulk_designation:
                        designations[cid] = bulk_designation
                if cid not in seen:
                    seen.add(cid)
                    players.append(cid)
                display = str(_get(player, "display_group", "displayGroup") or "").lower()
                if cid not in starter_set and "start" in display:
                    starters.append(cid)
                    starter_set.add(cid)
            roster_metadata = {
                "unmapped_player_count": max(0, len(entries) - mapped_flat),
                "provider_team_id": str(team_id),
                "team_name": team_name,
            }
            div = team_divisions.get(str(team_id))
            if div:
                # division_name_map reads the label off roster metadata.
                roster_metadata["division_name"] = div[1]
            out.append({
                "league_id": str(league_id), "roster_id": _int(team_id),
                "owner_id": str(team_id), "players": players,
                "starters": starters, "reserve": reserve, "taxi": taxi,
                "settings": team_settings.get(str(team_id)) or {
                    "wins": 0, "losses": 0, "ties": 0,
                    "fpts": 0, "fpts_decimal": 0,
                    "fpts_against": 0, "fpts_against_decimal": 0,
                    "ppts": 0, "ppts_decimal": 0, "total_moves": 0,
                    "waiver_budget_used": 0, "waiver_position": 0,
                }, "metadata": roster_metadata,
            })
            # "keepers" is present only when the feed supplied
            # designation data for this roster (Wave 1): key presence is
            # the known/unknown signal downstream enforcement reads.
            if keeper_seen:
                out[-1]["keepers"] = keepers
            # Provider-native injury/news designations per canonical
            # player id (Wave 2 PR 1), present only when the feed
            # supplied at least one for this roster. Role state reads
            # these off the ctx rosters at serve time.
            if designations:
                out[-1]["player_designations"] = designations
        return out

    @staticmethod
    def _actual_points(player: dict) -> Optional[float]:
        """Fantasy points Fleaflicker published for one boxscore entry.

        ``viewingActualPoints`` normally carries a numeric ``value``, but
        the protobuf JSON omits zero-valued fields: a player who scored
        exactly 0.0 arrives as ``{"formatted": "0"}`` with no value at all,
        and one who recorded no stats in a finished game arrives as
        ``{"formatted": "—"}``. A player on his NFL team's bye gets no
        points object at all; his requestedGames entry is flagged
        ``isBye`` instead. Reading only ``value`` filed all three as
        unavailable, which marked the whole team-week "Incomplete scoring
        data" in the Lineup Lab (Week 8 2026: Zay Flowers 0-for-5 targets
        and Nick Folk 0-for-1 FG, both real zeroes, plus three started
        bye players whose teams' official totals reconcile only at 0).
        The formatted string is the provider's own published number, so
        parse it; a dash counts as 0.0 only when the player's NFL game is
        final, and an isBye flag is 0.0 outright. A missing
        viewingActualPoints for a scheduled game stays None.
        """
        raw = player.get("viewingActualPoints")
        if raw is None:
            raw = player.get("viewing_actual_points")
        actual = _optional_num(raw)
        if actual is not None:
            return actual
        requested = player.get("requestedGames") or player.get("requested_games") or []
        for req in requested:
            if (req or {}).get("isBye") or (req or {}).get("is_bye"):
                return 0.0
        if not isinstance(raw, dict):
            return None
        formatted = str(raw.get("formatted") or "").strip()
        if not formatted:
            return None
        try:
            return float(formatted.replace(",", ""))
        except ValueError:
            pass
        if formatted in {"—", "–", "-"}:
            for req in requested:
                game = (req or {}).get("game") or {}
                status = str(_get(game, "status") or "").upper()
                if "FINAL" in status or status in {"COMPLETE", "COMPLETED", "POST"}:
                    return 0.0
        return None

    def _starters_from_boxscore(
        self, lineups: list, side: str, xwalk: dict, by_name: dict,
    ) -> dict:
        """Parse the complete official weekly lineup for one boxscore side."""
        starters: list[str] = []
        bench_slots: list[str] = []
        reserve: list[str] = []
        taxi: list[str] = []
        players: list[str] = []
        points: dict[str, float] = {}
        unavailable_points: list[str] = []
        slot_diagnostics: list[dict] = []
        seen: set[str] = set()
        for group in lineups or []:
            group_label = str(group.get("group") or "").upper()
            for slot in group.get("slots") or []:
                bucket = self._slot_group_label(group_label, slot)
                if bucket not in (_START_GROUPS | _BENCH_GROUPS | _IR_GROUPS | _TAXI_GROUPS):
                    continue
                player = slot.get(side) or {}
                if not isinstance(player, dict):
                    player = {}
                pro = player.get("proPlayer") or player.get("pro_player") or {}
                if _get(pro, "id") is None:
                    if bucket in _START_GROUPS:
                        starters.append("0")
                    elif bucket in _BENCH_GROUPS:
                        bench_slots.append("0")
                    continue
                cid = self._canonical_lookup(pro, xwalk, by_name)
                if not cid:
                    if bucket in _START_GROUPS:
                        starters.append("0")
                    elif bucket in _BENCH_GROUPS:
                        bench_slots.append("0")
                    slot_diagnostics.append({
                        "group": bucket, "slot": len(starters) - 1 if bucket in _START_GROUPS else len(bench_slots) - 1,
                        "status": "occupied_unresolved", "provider_player_id": str(_get(pro, "id")),
                    })
                    continue
                if cid not in seen:
                    seen.add(cid)
                    players.append(cid)
                if bucket in _START_GROUPS:
                    starters.append(cid)
                elif bucket in _BENCH_GROUPS:
                    bench_slots.append(cid)
                elif bucket in _IR_GROUPS:
                    reserve.append(cid)
                else:
                    taxi.append(cid)
                actual = self._actual_points(player)
                if actual is None:
                    unavailable_points.append(cid)
                else:
                    points[cid] = actual
        return {
            "starters": starters, "bench_slots": bench_slots,
            "bench": [p for p in bench_slots if p != "0"],
            "reserve": reserve, "taxi": taxi, "players": players,
            "players_points": points, "unavailable_points": unavailable_points,
            "slot_diagnostics": slot_diagnostics,
        }

    def get_matchups(self, league_id, season, week, *, token: Optional[str] = None, cache_ttl=None):
        live_ttl = min(600, max(0, float(cache_ttl))) if cache_ttl is not None else 600
        raw = self._call(
            "FetchLeagueScoreboard", league_id, season, ttl=live_ttl, token=token,
            scoring_period=int(week),
        )
        by_name = self._build_name_index()
        xwalk = {}
        try:
            xwalk = self._canonical_map(league_id, season, token=token)
        except Exception:
            logger.debug("Fleaflicker matchup crosswalk unavailable", exc_info=True)
        out = []
        for mid, game in enumerate(raw.get("games") or [], 1):
            game_id = _get(game, "id")
            lineups: list = []
            lineup_available = False
            if game_id is not None:
                try:
                    box = self._call(
                        "FetchLeagueBoxscore", league_id, season, ttl=min(300, live_ttl),
                        token=token,
                        scoring_period=int(week),
                        fantasy_game_id=int(game_id),
                    )
                    lineups = box.get("lineups") or []
                    lineup_available = bool(lineups)
                except ProviderAuthenticationError:
                    raise
                except Exception:
                    logger.debug(
                        "Fleaflicker FetchLeagueBoxscore failed game=%s week=%s; continuing",
                        game_id, week, exc_info=True,
                    )
            for side, score_key in (("home", "homeScore"), ("away", "awayScore")):
                team = game.get(side) or {}
                team_id = _get(team, "id")
                if team_id is None:
                    continue
                score_block = game.get(score_key) or game.get(
                    "home_score" if side == "home" else "away_score"
                ) or {}
                if not isinstance(score_block, dict):
                    score_block = {"score": score_block}
                points = _num(score_block.get("score"))
                # Scoreboard publishes team projected totals (same role as Yahoo
                # team_projected_points). Boxscore slots are often empty before
                # kickoff, so Sleeper player joins miss and headers painted 0.0
                # unless we carry this through as projected_points / proj_total.
                projected_points = None
                if score_block.get("projected") is not None:
                    projected_points = _num(score_block.get("projected"))
                lineup = self._starters_from_boxscore(
                    lineups, side, xwalk, by_name,
                )
                starters = lineup["starters"]
                players_points = lineup["players_points"]
                out.append({
                    "matchup_id": mid, "roster_id": _int(team_id),
                    "points": points,
                    "projected_points": projected_points,
                    "players": lineup["players"],
                    "starters": starters,
                    "starters_points": [players_points.get(pid) if pid != "0" else None for pid in starters],
                    "players_points": players_points,
                    "bench": lineup["bench"], "bench_slots": lineup["bench_slots"],
                    "reserve": lineup["reserve"], "taxi": lineup["taxi"],
                    "week": int(week), "custom_points": None,
                    "metadata": {
                        "provider_game_id": str(_get(game, "id") or ""),
                        "lineup_available": lineup_available,
                        "lineup_state": "available" if lineup_available else "unavailable",
                        "unavailable_points": lineup["unavailable_points"],
                        "slot_diagnostics": lineup["slot_diagnostics"],
                    },
                })
        return out

    def get_transactions(self, league_id, season, week, *, token: Optional[str] = None):
        """Return this week's adds/claims/drops/trades.

        ``FetchLeagueTransactions`` has no season or scoring_period. The old
        path sent ``season`` (HTML 400) and ignored ``week``, so
        ``get_transactions_by_week`` fired 18 identical failing requests.
        Fetch once, paginate, and bucket by fantasy week.
        """
        try:
            want = int(week)
        except (TypeError, ValueError):
            want = 1
        try:
            by_week = self._transactions_by_week(league_id, season, token=token)
        except ProviderUnavailableError:
            return []
        return list(by_week.get(want) or [])

    def _paginate_items(
        self, method: str, league_id, season, *, token: Optional[str] = None,
        list_keys: tuple[str, ...] = ("items",), max_pages: int = _TX_PAGE_CAP,
        extra: Optional[dict] = None,
    ) -> list:
        items: list = []
        offset = None
        params = dict(extra or {})
        for _ in range(max(1, int(max_pages))):
            page_params = dict(params)
            if offset is not None:
                page_params["result_offset"] = int(offset)
            raw = self._call(
                method, league_id, season, ttl=300, token=token, **page_params,
            )
            chunk = []
            for key in list_keys:
                found = raw.get(key) if isinstance(raw, dict) else None
                if isinstance(found, list) and found:
                    chunk = found
                    break
            if not chunk:
                break
            items.extend(chunk)
            nxt = _get(raw, "resultOffsetNext", "result_offset_next")
            if nxt is None:
                break
            try:
                nxt_i = int(nxt)
            except (TypeError, ValueError):
                break
            if offset is not None and nxt_i == int(offset):
                break
            offset = nxt_i
        return items

    def _tx_canonical_player(self, blob, xwalk: dict, by_name: dict) -> Optional[str]:
        if not isinstance(blob, dict):
            return None
        pro = blob.get("proPlayer") or blob.get("pro_player") or blob
        if not isinstance(pro, dict) or _get(pro, "id") is None:
            return None
        cid = self._canonical_lookup(pro, xwalk, by_name)
        if cid:
            return cid
        return str(_get(pro, "id"))

    def _transactions_by_week(
        self, league_id, season, *, token: Optional[str] = None,
    ) -> dict[int, list]:
        auth = resolve_credentials(str(league_id), season, token=token) or ""
        cache_key = (str(league_id), int(season), auth)
        hit = _TX_BY_WEEK.get(cache_key)
        if hit and time.monotonic() - hit[0] < (hit[2] if len(hit) > 2 else _TX_BY_WEEK_TTL):
            return hit[1]
        with _lock_for(("tx-by-week",) + cache_key):
            hit = _TX_BY_WEEK.get(cache_key)
            if hit and time.monotonic() - hit[0] < (hit[2] if len(hit) > 2 else _TX_BY_WEEK_TTL):
                return hit[1]
            try:
                assembled = self._assemble_transactions_by_week(
                    league_id, season, token=token,
                )
                ttl = _TX_BY_WEEK_TTL
            except ProviderUnavailableError:
                assembled = {}
                ttl = _FAIL_TTL
            if len(_TX_BY_WEEK) >= _TX_BY_WEEK_MAX:
                _TX_BY_WEEK.clear()
            _TX_BY_WEEK[cache_key] = (time.monotonic(), assembled, ttl)
            return assembled

    def _assemble_transactions_by_week(
        self, league_id, season, *, token: Optional[str] = None,
    ) -> dict[int, list]:
        xwalk = {}
        try:
            xwalk = self._canonical_map(league_id, season, token=token)
        except Exception:
            logger.debug("Fleaflicker transaction crosswalk unavailable", exc_info=True)
        by_name = self._build_name_index()
        by_week: dict[int, list] = {}
        seen: set[str] = set()

        items = self._paginate_items(
            "FetchLeagueTransactions", league_id, season, token=token,
            list_keys=("items", "transactions"), max_pages=_TX_PAGE_CAP,
        )
        for item in items:
            row = self._normalize_activity_transaction(item, season, xwalk, by_name)
            if not row:
                continue
            tid = str(row.get("transaction_id") or "")
            if tid and tid in seen:
                continue
            if tid:
                seen.add(tid)
            by_week.setdefault(int(row["leg"]), []).append(row)

        try:
            for row in self._completed_trades(
                league_id, season, token=token, xwalk=xwalk, by_name=by_name,
            ):
                tid = str(row.get("transaction_id") or "")
                if tid and tid in seen:
                    continue
                if tid:
                    seen.add(tid)
                by_week.setdefault(int(row["leg"]), []).append(row)
        except Exception:
            logger.debug("Fleaflicker completed trades unavailable", exc_info=True)
        return by_week

    def _normalize_activity_transaction(
        self, item, season, xwalk: dict, by_name: dict,
    ) -> Optional[dict]:
        if not isinstance(item, dict):
            return None
        tx = item.get("transaction") or {}
        if not isinstance(tx, dict) or not tx:
            return None
        kind = _activity_tx_kind(tx)
        if kind in {"TRANSACTION_DRAFT", "TRANSACTION_IMPORT"} or "TRADE" in kind:
            return None
        ts = _epoch_ms(
            _get(item, "timeEpochMilli", "time_epoch_milli", "timestamp")
        ) or _epoch_ms(_get(tx, "timestamp", "timeEpochMilli", "time_epoch_milli"))
        week = _fantasy_week_from_ms(ts, season)
        if week is None:
            return None
        team = tx.get("team") or {}
        team_id = _int(_get(team, "id")) if isinstance(team, dict) else 0
        cid = self._tx_canonical_player(tx.get("player") or {}, xwalk, by_name)
        adds: dict[str, int] = {}
        drops: dict[str, int] = {}
        if cid and team_id:
            if "DROP" in kind:
                drops[cid] = team_id
            else:
                adds[cid] = team_id
        if not adds and not drops:
            return None
        normalized = "waiver" if ("CLAIM" in kind or "WAIVER" in kind) else "free_agent"
        metadata: dict[str, Any] = {"provider_type": kind}
        # Waiver resolutions (iteration 4): a processed claim carries
        # every team that claimed the player, the losers flagged as
        # such. The normalized row above only records the WINNER's
        # add, which made a lost claim invisible downstream (the
        # player simply never appeared, and the site never said the
        # claim was lost). Preserve the resolution so surfaces can
        # report the outcome honestly.
        resolution = tx.get("waiverResolutionTeams")
        if isinstance(resolution, list) and resolution:
            losers: list[dict] = []
            winner_pos = None
            for entry in resolution:
                if not isinstance(entry, dict):
                    continue
                eteam = entry.get("team") or {}
                eid = _int(_get(eteam, "id")) if isinstance(eteam, dict) else 0
                if not eid:
                    continue
                try:
                    epos = int(entry.get("waiverPosition"))
                except (TypeError, ValueError):
                    epos = None
                if entry.get("loser"):
                    losers.append({
                        "team_id": eid,
                        "team_name": _get(eteam, "name") or "",
                        "waiver_position": epos,
                    })
                elif eid == team_id:
                    winner_pos = epos
            if losers:
                metadata["waiver_resolution"] = {
                    "winner_team_id": team_id,
                    "winner_team_name": _get(team, "name") or "",
                    "winner_position": winner_pos,
                    "losers": losers,
                }
        return {
            "transaction_id": str(
                _get(tx, "id") or f"flea-{season}-{ts}-{team_id}-{cid}"
            ),
            "type": normalized,
            "status": "complete",
            "created": ts or 0,
            "roster_ids": [team_id] if team_id else [],
            "adds": adds,
            "drops": drops,
            "draft_picks": [],
            "leg": week,
            "metadata": metadata,
        }

    def _completed_trades(
        self, league_id, season, *, token, xwalk: dict, by_name: dict,
    ) -> list[dict]:
        out: list[dict] = []
        offset = None
        for _ in range(_TRADE_PAGE_CAP):
            params: dict[str, Any] = {"filter": "TRADES_COMPLETED"}
            if offset is not None:
                params["result_offset"] = int(offset)
            raw = self._call(
                "FetchTrades", league_id, season, ttl=300, token=token, **params,
            )
            page = raw.get("trades") if isinstance(raw, dict) else None
            if not isinstance(page, list) or not page:
                break
            hit_older = False
            for trade in page:
                row = self._normalize_completed_trade(trade, season, xwalk, by_name)
                if row:
                    out.append(row)
                    continue
                ts = _epoch_ms(_get(
                    trade if isinstance(trade, dict) else {},
                    "approvedOn", "approved_on", "proposedOn", "proposed_on",
                ))
                if ts and _fantasy_week_from_ms(ts, season) is None:
                    hit_older = True
            if hit_older:
                break
            nxt = _get(raw, "resultOffsetNext", "result_offset_next")
            if nxt is None:
                break
            try:
                nxt_i = int(nxt)
            except (TypeError, ValueError):
                break
            if offset is not None and nxt_i == int(offset):
                break
            offset = nxt_i
        return out

    def _normalize_completed_trade(
        self, trade, season, xwalk: dict, by_name: dict,
    ) -> Optional[dict]:
        if not isinstance(trade, dict):
            return None
        status = str(_get(trade, "status") or "").upper()
        if any(x in status for x in ("VETO", "REJECT", "CANCEL", "OPEN", "REVIEW", "PROPOSE")):
            return None
        ts = _epoch_ms(_get(
            trade, "approvedOn", "approved_on",
            "tentativeExecutionTime", "tentative_execution_time",
            "proposedOn", "proposed_on",
        ))
        week = _fantasy_week_from_ms(ts, season)
        if week is None:
            return None
        adds: dict[str, int] = {}
        roster_ids: list[int] = []
        draft_picks: list[dict] = []
        for side in trade.get("teams") or []:
            if not isinstance(side, dict):
                continue
            team = side.get("team") or {}
            team_id = _int(_get(team, "id")) if isinstance(team, dict) else 0
            if not team_id:
                continue
            roster_ids.append(team_id)
            for player in side.get("playersObtained") or side.get("players_obtained") or []:
                cid = self._tx_canonical_player(player, xwalk, by_name)
                if cid:
                    adds[cid] = team_id
            for pick in side.get("picksObtained") or side.get("picks_obtained") or []:
                if not isinstance(pick, dict):
                    continue
                slot = pick.get("slot") or {}
                rnd = _int(_get(slot, "round") if isinstance(slot, dict) else None) or _int(
                    _get(pick, "round")
                )
                orig = pick.get("originalOwner") or pick.get("original_owner") or {}
                orig_id = _int(_get(orig, "id")) if isinstance(orig, dict) else 0
                draft_picks.append({
                    "season": str(_get(pick, "season", "year") or season),
                    "round": rnd,
                    "roster_id": orig_id or team_id,
                    "owner_id": team_id,
                    "previous_owner_id": orig_id or None,
                })
        drops: dict[str, int] = {}
        if len(roster_ids) == 2:
            a, b = roster_ids[0], roster_ids[1]
            for pid, to in adds.items():
                drops[pid] = b if int(to) == int(a) else a
        if not adds and not draft_picks:
            return None
        trade_id = _get(trade, "id", "tradeId", "trade_id")
        return {
            "transaction_id": str(trade_id or f"flea-trade-{season}-{ts}"),
            "type": "trade",
            "status": "complete",
            "created": ts or 0,
            "roster_ids": roster_ids,
            "adds": adds,
            "drops": drops,
            "draft_picks": draft_picks,
            "leg": week,
            "metadata": {"provider_type": "TRADE"},
        }

    def get_drafts(self, league_id, season, *, token: Optional[str] = None):
        standings = self._call(
            "FetchLeagueStandings", league_id, season, ttl=1800, token=token,
        )
        league = (standings or {}).get("league") or {}
        draft_ts_ms = _draft_time_ms(league)
        flea_status = _fleaflicker_draft_status(league)
        raw = self._call("FetchLeagueDraftBoard", league_id, season, ttl=3600, token=token)
        picks = []
        overall = 0
        for row in raw.get("rows") or []:
            for cell in row.get("cells") or []:
                overall += 1
                team = cell.get("team") or {}
                drafted = cell.get("player") or {}
                pro = drafted.get("proPlayer") or drafted.get("pro_player") or drafted
                if not _get(pro, "id"):
                    continue
                picks.append({
                    "round": _int(row.get("round")),
                    "pick_no": overall,
                    "roster_id": _int(_get(team, "id")),
                    "player_id": str(_get(pro, "id") or ""),
                    "picked_by": str(_get(team, "id") or ""),
                    "metadata": {
                        "player_name": _get(pro, "nameFull", "name_full"),
                        "position": _get(pro, "position"),
                    },
                })
        status = _normalize_fleaflicker_draft_status(
            flea_status,
            is_in_progress=bool(raw.get("is_in_progress") or raw.get("isInProgress")),
            pick_count=len(picks),
        )
        # Last year's board can still have cells after the season rolls. An
        # official pre-draft status means this year's draft has no picks yet.
        if status == "pre_draft":
            picks = []
        return [{
            "draft_id": f"fleaflicker:{season}:{league_id}",
            "league_id": str(league_id), "season": str(season),
            "status": status,
            "type": "snake",
            "start_time": draft_ts_ms,
            "metadata": {"name": "Fleaflicker Draft"}, "settings": {},
            "draft_order": {}, "slot_to_roster_id": {}, "last_picked": 0,
            "picks": picks,
        }]

    def get_draft_picks(self, league_id, season, draft_id=None):
        """Canonical pick rows from the draft board get_drafts embeds.

        Pick player ids are Fleaflicker ids on the board; map them through
        the same crosswalk get_rosters uses so consumers see canonical
        (Sleeper-keyed) ids. Unmapped ids keep their Fleaflicker id (they
        simply cannot match site player data)."""
        drafts = self.get_drafts(league_id, season) or []
        xwalk = self._canonical_map(league_id, season)
        rows = []
        for d in drafts:
            for p in (d or {}).get("picks") or []:
                row = dict(p)
                raw_pid = str(row.get("player_id") or "")
                if raw_pid and xwalk.get(raw_pid):
                    row["player_id"] = xwalk[raw_pid]
                rows.append(row)
        rows.sort(key=lambda r: _int(r.get("pick_no")))
        return rows

    def get_traded_picks(self, league_id, season, *, token: Optional[str] = None):
        # Future picks are per-team; aggregate from standings team ids.
        standings = self._call("FetchLeagueStandings", league_id, season, ttl=1800, token=token)
        out = []
        picks_unavailable = False
        for team in self._teams_from_standings(standings):
            team_id = _get(team, "id")
            if team_id is None:
                continue
            if picks_unavailable:
                break
            try:
                raw = self._call(
                    "FetchTeamPicks", league_id, season, ttl=1800, token=token,
                    team_id=int(team_id),
                )
            except ProviderUnavailableError:
                # Same host outage will fail every team; don't pay N timeouts.
                picks_unavailable = True
                continue
            except Exception:
                continue
            for pick in raw.get("picks") or raw.get("futurePicks") or raw.get("future_picks") or []:
                out.append({
                    "season": str(_get(pick, "season", "year") or season),
                    "round": _int(_get(pick, "round")),
                    "roster_id": _int(_get(pick, "originalOwner", "original_owner", "ownedBy", "owned_by")
                                      or team_id),
                    "owner_id": _int(_get(pick, "owner", "currentOwner", "current_owner") or team_id),
                    "previous_owner_id": None,
                })
        return out

    def _playoff_seeds(self, league_id, season, *, token: Optional[str] = None) -> list[int]:
        """Team ids in the site's standings seed order (best first).

        Same order the Standings table prints (utils.standings
        playoff_seed_order): division winners first, then wins ->
        division win% -> PF -> PA. FetchLeagueStandings carries every
        input per team: recordOverall, recordDivision, pointsFor /
        pointsAgainst, plus the divisions[] grouping. Fleaflicker's own
        ``rank`` is NOT the seed order (it is PF-first among tied
        records: in 92916 it put Fearless #1 where the standings seed
        is #3), so it is only the fallback when the seed inputs are
        missing from the payload.
        """
        try:
            standings = self._call(
                "FetchLeagueStandings", league_id, season, ttl=1800, token=token,
            )
        except Exception:
            return []
        div_by_team = self._divisions_from_standings(standings)["by_team"]
        teams = []
        ranked = []
        for i, team in enumerate(self._teams_from_standings(standings), 1):
            team_id = _get(team, "id")
            if team_id is None:
                continue
            rec = team.get("recordOverall") or team.get("record_overall") or team.get("record") or {}
            if not isinstance(rec, dict):
                rec = {}
            try:
                rank = int(_get(team, "rank", "seed") or _get(rec, "rank", "seed") or i)
            except (TypeError, ValueError):
                rank = i
            ranked.append((rank, _int(team_id)))
            stats = self._settings_from_standings_team(team)
            div_rec = team.get("recordDivision") or team.get("record_division") or {}
            if not isinstance(div_rec, dict):
                div_rec = {}
            div = div_by_team.get(str(team_id))
            teams.append({
                "_tid": _int(team_id),
                "wins": stats.get("wins", 0),
                "ties": stats.get("ties", 0),
                "pf": (stats.get("fpts", 0) or 0)
                      + (stats.get("fpts_decimal", 0) or 0) / 100.0,
                "pa": (stats.get("fpts_against", 0) or 0)
                      + (stats.get("fpts_against_decimal", 0) or 0) / 100.0,
                "division": div[0] if div else 0,
                "div_record": (
                    (_int(_get(div_rec, "wins")), _int(_get(div_rec, "losses")),
                     _int(_get(div_rec, "ties")))
                    if div_rec else None
                ),
            })
        if len(teams) >= 2 and any(t["wins"] or t["pf"] for t in teams):
            try:
                from utils.standings import playoff_seed_order
                order = playoff_seed_order(teams)
                return [teams[i]["_tid"] for i in order if teams[i]["_tid"]]
            except Exception:
                logger.debug(
                    "Fleaflicker playoff seed order failed; using provider rank",
                    exc_info=True,
                )
        ranked.sort(key=lambda x: x[0])
        return [tid for _, tid in ranked if tid]

    def get_bracket(self, league_id, season, kind):
        """Derive a winners bracket from playoff-week scoreboards, or project seeds."""
        from utils.playoff_bracket import derive_or_project_bracket

        if str(kind or "winners").lower() != "winners":
            return []
        try:
            league = self.get_league(league_id, season)
        except Exception:
            league = {}
        settings = (league or {}).get("settings") or {}
        start = _int(settings.get("playoff_week_start"), 15)
        playoff_teams = _int(settings.get("playoff_teams"), 6)
        # The settings above carry unverified defaults (Fleaflicker
        # publishes no playoff format, so get_league defaults to 6).
        # The league-rules record is the same source the Standings page
        # reads; a resolved format (confirmed / feed / derived) wins so
        # the Picture shows the real field (92916: 8 teams, no byes).
        try:
            from utils.league_rules import resolved_playoff_format
            _fmt = resolved_playoff_format(
                "fleaflicker", league_id, season,
                provider_settings=settings,
                total_rosters=_int((league or {}).get("total_rosters")) or None,
            )
        except Exception:
            _fmt = None
        if _fmt:
            playoff_teams = _fmt["playoff_teams"]
            if _fmt.get("playoff_week_start"):
                start = _fmt["playoff_week_start"]
        # Round length (two-week rounds): only what a source actually
        # publishes or confirms. The trusted league-rules record (_fmt)
        # wins; raw settings are read in case a future payload carries
        # the field. Fleaflicker publishes neither today, so this stays
        # 1 (fail-closed) until a record confirms a length.
        # playoff_round_type 2 follows the spans helper's convention
        # (two weeks per round); type 1 is a two-week final only, not a
        # uniform round length, so it does not set this.
        _len = None
        if _fmt:
            _len = _fmt.get("playoff_matchup_period_length")
            if _len is None and _int(_fmt.get("playoff_round_type")) == 2:
                _len = 2
        if _len is None:
            _len = settings.get("playoff_matchup_period_length")
            if _len is None and _int(settings.get("playoff_round_type")) == 2:
                _len = 2
        weeks_per_round = 2 if _int(_len) == 2 else 1
        by_week: dict[int, list] = {}
        for week in range(start, start + 4 * weeks_per_round):
            try:
                rows = self.get_matchups(league_id, season, week) or []
            except Exception:
                rows = []
            if rows:
                by_week[week] = rows
        return derive_or_project_bracket(
            matchups_by_week=by_week,
            playoff_week_start=start,
            seed_roster_ids=self._playoff_seeds(league_id, season),
            playoff_teams=playoff_teams,
            kind=kind,
            weeks_per_round=weeks_per_round,
        )

    @staticmethod
    def _teams_from_standings(standings: dict) -> list[dict]:
        teams = []
        for division in standings.get("divisions") or []:
            for team in division.get("teams") or []:
                if isinstance(team, dict):
                    teams.append(team)
        if not teams:
            for team in standings.get("teams") or []:
                if isinstance(team, dict):
                    teams.append(team)
        return teams

    @staticmethod
    def _divisions_from_standings(standings: dict) -> dict:
        """Division assignments from the standings payload.

        Returns ``{"by_team": {team_id_str: (index, name)}, "names":
        {index: name}}`` with 1-based indexes in payload order, or an
        empty by_team/names when the league is flat. Fleaflicker groups
        standings teams under ``divisions[]`` (92916: "Division 1/2/3"
        x 4 teams); a flat league arrives as a single bucket (or the
        bare ``teams[]`` fallback), which is NOT division play and must
        stay division-free, so anything short of two populated buckets
        yields no divisions.
        """
        empty = {"by_team": {}, "names": {}}
        divisions = [
            d for d in (standings or {}).get("divisions") or []
            if isinstance(d, dict)
        ]
        if len(divisions) < 2:
            return empty
        by_team: dict = {}
        names: dict = {}
        for idx, division in enumerate(divisions, 1):
            name = _get(division, "name")
            name = str(name).strip() if name else f"Division {idx}"
            names[idx] = name
            for team in division.get("teams") or []:
                if not isinstance(team, dict):
                    continue
                tid = _get(team, "id")
                if tid is not None:
                    by_team[str(tid)] = (idx, name)
        if len({idx for idx, _ in by_team.values()}) < 2:
            return empty
        return {"by_team": by_team, "names": names}

    @staticmethod
    def _roster_position_rows(rules: dict, league: Optional[dict] = None) -> list:
        """Rules first; standings ``rosterRequirements.positions`` as fallback."""
        blobs = [rules or {}]
        if isinstance(league, dict):
            blobs.append(league)
        for blob in blobs:
            for key in ("rosterPositions", "roster_positions"):
                rows = blob.get(key)
                if isinstance(rows, list) and rows:
                    return rows
            req = blob.get("rosterRequirements") or blob.get("roster_requirements") or {}
            if isinstance(req, dict):
                rows = req.get("positions") or []
                if isinstance(rows, list) and rows:
                    return rows
        return []

    @staticmethod
    def _fleaflicker_slot_name(pos: dict) -> str:
        """Map a Fleaflicker roster-position row onto a Sleeper-style slot.

        Fleaflicker labels flex ``RB/WR/TE``, superflex ``QB/RB/WR/TE``,
        restricted flex ``RB/WR`` / ``WR/TE`` / ``RB/TE``, and defense ``D/ST``.
        Downstream draft-room / lineup math only counts canonical names, so
        those must be mapped here (same idea as MFL). A generic ``FLEX`` label
        uses ``eligibility`` so WR/RB-only spots stay distinct from RB/WR/TE.
        """
        from utils.lineup_slots import canonicalize_slot, normalize_slot_name

        # Canonical tokens we trust the label to name directly. Anything else the
        # label normalizes to (an unrecognized or oddly-ordered multi-position
        # name) must defer to the eligibility set, not be returned verbatim.
        known = {
            "QB", "RB", "WR", "TE", "K", "DEF",
            "FLEX", "SUPER_FLEX", "RB_WR", "WR_TE", "RB_TE", "BN", "IR",
        }
        skill = {"QB", "RB", "WR", "TE"}

        label = str(_get(pos, "label") or "").strip()
        mapped = canonicalize_slot(label)

        def _elig_token(e) -> str:
            # Eligibility entries are usually strings ("QB") but Fleaflicker also
            # returns position objects ({"label": "QB"} / {"name": ...}); pull a
            # name out either way before normalizing.
            if isinstance(e, dict):
                e = e.get("label") or e.get("name") or e.get("position") or ""
            return normalize_slot_name(e)

        elig = {tok for tok in (_elig_token(e) for e in (pos.get("eligibility") or [])) if tok}
        # A superflex/flex slot is often only distinguishable from its listed
        # eligible positions, and Fleaflicker orders them inconsistently. Fold the
        # skill-position tokens embedded in the label into the eligibility set so
        # "QB/RB/WR/TE" is recognized as superflex regardless of ordering, even
        # when that exact permutation isn't in the canonical alias table.
        elig |= {tok for tok in normalize_slot_name(label).split("_") if tok in skill}
        refined = FleaflickerProvider._slot_from_eligibility(elig)

        if mapped == "FLEX":
            # Eligibility decides whether this "flex" actually starts a QB.
            return refined or "FLEX"
        if mapped in known:
            return mapped
        # Unrecognized / permuted label: trust the eligibility we parsed.
        return refined or mapped

    @staticmethod
    def _slot_from_eligibility(elig: set) -> str:
        """Map a Fleaflicker eligibility set onto a canonical flex slot."""
        skill = {"QB", "RB", "WR", "TE"}
        if not elig:
            return ""
        if "QB" in elig and (elig & {"RB", "WR", "TE"}):
            return "SUPER_FLEX"
        if elig >= skill:
            return "SUPER_FLEX"
        if elig == {"RB", "WR"}:
            return "RB_WR"
        if elig == {"WR", "TE"}:
            return "WR_TE"
        if elig == {"RB", "TE"}:
            return "RB_TE"
        if elig == {"RB", "WR", "TE"}:
            return "FLEX"
        if elig <= {"RB", "WR", "TE"} and len(elig) >= 2:
            return "FLEX"
        return ""

    @staticmethod
    def _positions(rules: dict, league: Optional[dict] = None) -> list[str]:
        """Expand Fleaflicker roster rules into Sleeper-style starting slots.

        Only START-group rows (or rows with a positive ``start`` count) become
        lineup slots. Bench / IR / taxi are dropped. Protobuf omits zero-valued
        ``start``, so a START row whose ``start`` is missing is a slot only
        when the row carries no roster cap either: the captured rules payload
        lists the whole position universe (P, CB, S, EDR, IL, LB) as
        START-group rows with a ``max`` cap but no ``start``, and those
        positions never start in this league. Counting them painted six
        phantom 0.0 rows under every Fleaflicker matchup board.
        """
        from utils.lineup_slots import BENCH_SLOT_NAMES

        positions = FleaflickerProvider._roster_position_rows(rules, league)
        out: list[str] = []
        for pos in positions:
            if not isinstance(pos, dict):
                continue
            group = str(_get(pos, "group") or "").upper()
            if group in {"BENCH", "INJURED", "IR", "INJURED_RESERVE", "TAXI"}:
                continue
            mapped = FleaflickerProvider._fleaflicker_slot_name(pos)
            if not mapped or mapped in BENCH_SLOT_NAMES:
                continue
            raw_start = _get(pos, "start")
            if raw_start is None:
                starts = 1 if group == "START" and _get(pos, "max") is None else 0
            else:
                starts = _int(raw_start)
            if starts <= 0:
                continue
            out.extend([mapped] * starts)
        if not out:
            logger.warning(
                "[fleaflicker-roster] empty roster_positions platform=fleaflicker"
            )
        return out

    @staticmethod
    def _scoring(rules: dict) -> dict:
        """Map Fleaflicker group+abbrev rules onto Sleeper scoring keys.

        Passing/Rushing/Receiving all use ``TD`` / ``Yd``. Storing those
        abbreviations last-write-wins, so ``projection_points`` never saw
        ``pass_yd`` / ``rec`` and every starter painted 0.0.
        """
        from utils.league_scoring import assign_scoring_rate

        out = {}
        rec_by_pos: dict[str, float] = {}
        for group in rules.get("groups") or []:
            group_label = str(group.get("label") or group.get("name") or "").strip()
            for rule in group.get("scoringRules") or group.get("scoring_rules") or []:
                if not isinstance(rule, dict):
                    continue
                if _flea_is_threshold_bonus(rule):
                    continue
                cat = rule.get("category") or {}
                key = _flea_stat_key(group_label, cat)
                if not key:
                    continue
                rate = _flea_points_per(rule)
                if rate is None:
                    continue
                positions = _flea_rule_positions(rule)
                if positions and not (positions & _FLEA_SKILL_POS):
                    # D/ST / K exceptions are not the league reception rate --
                    # same class of bug as ESPN pointsOverrides["16"].
                    continue
                if key == "rec":
                    skill = (positions & _FLEA_SKILL_POS) if positions else set(_FLEA_SKILL_POS)
                    specific = len(skill) == 1
                    for pos in skill:
                        if specific or pos not in rec_by_pos:
                            rec_by_pos[pos] = rate
                    continue
                assign_scoring_rate(out, key, rate)
        rec = next(
            (rec_by_pos[pos] for pos in ("WR", "RB", "QB", "TE", "FB") if pos in rec_by_pos),
            None,
        )
        if rec is not None:
            out["rec"] = rec
            te_rate = rec_by_pos.get("TE")
            if te_rate is not None and te_rate > rec:
                out["bonus_rec_te"] = te_rate - rec
        else:
            # Fleaflicker publishes one rule per scoring category, so NO
            # reception rule is an authoritative standard (0 PPR) league —
            # state it explicitly. normalize_league_scoring defaults a
            # *missing* rec to PPR for providers whose settings are merely
            # partial; relying on absence here would flip every standard
            # Fleaflicker league to PPR.
            out["rec"] = 0.0
        return out

    def get_league_globals(self, league_id, season, *, token: Optional[str] = None):
        league = self.get_league(league_id, season, token=token)
        return {
            "scoring_settings": league.get("scoring_settings"),
            "roster_positions": league.get("roster_positions"),
            "league_settings": league.get("settings"),
            "total_rosters": league.get("total_rosters"),
        }
