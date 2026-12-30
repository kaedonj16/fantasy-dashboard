"""Read-only MyFantasyLeague export API provider.

Raw MFL names remain in this module. Public methods return the existing
Sleeper-compatible dictionaries consumed by BR Fantasy.

Public leagues need no auth. Private leagues accept the official login cookie
(``MFL_USER_ID``) and/or a league ``APIKEY``. Passwords used only to obtain a
cookie are never stored -- accounts persist the cookie and/or APIKEY encrypted.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Optional

from .base import (
    BRACKET, DRAFTS, DRAFT_RESULTS, FUTURE_PICKS, HISTORY, LEAGUE, MATCHUPS,
    ROSTERS, ROSTER_SETTINGS, SCORING_SETTINGS, STANDINGS, STARTERS,
    TRADED_PICKS, TRANSACTIONS, TRADES, USERS, LeagueNotFoundError,
    ProviderAdapter, ProviderAuthenticationError, ProviderMetadata,
    ProviderUnavailableError,
)

logger = logging.getLogger(__name__)
BASE_URL = "https://api.myfantasyleague.com/{season}/export"
LOGIN_URL = "https://api.myfantasyleague.com/{season}/login"
TIMEOUT = (4, 15)
_CACHE: dict[tuple, tuple[float, dict]] = {}
_CACHE_MAX = 256
_CACHE_STALE_SECONDS = 3600.0


def _prune_payload_cache() -> None:
    """Bound ``_CACHE``: entries used to live forever (the TTL was only
    checked when the exact key was re-read; nothing was ever evicted), so
    every distinct league a worker built pinned its raw export payloads
    for the worker's whole life -- the same unbounded-growth pattern
    behind the 2026-11-08 OOM restarts on the Fleaflicker side. Drop
    stale entries first, then the oldest, until within the cap.
    Eviction is always safe: reads re-check the TTL and simply refetch
    on a miss."""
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


def clear_mfl_league_caches(
    league_id: Optional[str] = None, season: Optional[int] = None,
) -> None:
    """Drop cached MFL export payloads so the next fetch is live.

    Call from refresh-league / the ctx rebuild paths: ``_export`` serves
    every payload from ``_CACHE`` for the per-call TTL (league /
    standings 1800s, draft results 3600s, most others 300s) and nothing
    evicted it, so an explicit Refresh Data could silently serve
    up-to-an-hour-old MFL data even though the league context rebuilt
    around it -- the same defect the Yahoo / Fleaflicker clearers fixed
    for those platforms.

    Scoped: only entries keyed to THIS league are evicted -- ``_CACHE``
    keys are (export_type, league_id, season, cookie, apikey, params) --
    never a global flush; unrelated leagues keep their cached payloads.
    With ``season`` given, only that season's entries go; without it,
    every season of the league. ``league_id=None`` clears the whole
    cache (tests / ops only).
    """
    if league_id is None:
        _CACHE.clear()
        return
    lid = str(league_id)
    season_i: Optional[int] = None
    if season is not None:
        try:
            season_i = int(season)
        except (TypeError, ValueError):
            season_i = None
    for key in list(_CACHE):
        if len(key) < 3 or str(key[1]) != lid:
            continue
        if season_i is not None and key[2] != season_i:
            continue
        _CACHE.pop(key, None)


_MFL_COOKIE_RE = re.compile(r"MFL_USER_ID\s*=\s*([^\s;]+)", re.IGNORECASE)


def _mfl_sleeper_league_type(raw_type: str) -> tuple[int, str]:
    """Map MFL's string league type onto Sleeper ``settings.type`` + label.

    MFL publishes values like ``Redraft``, ``Keeper``, ``Dynasty`` (casing
    varies). Without a numeric ``type``, ``_league_is_redraft`` used to treat
    missing type as dynasty -- so typical MFL redraft leagues got dynasty values.
    """
    t = str(raw_type or "redraft").strip().lower()
    if "dynasty" in t or t in ("d", "dyn"):
        return 2, "dynasty"
    if "keeper" in t or t in ("k",):
        return 1, "keeper"
    return 0, "redraft"


def _request_get(url: str, **kwargs):
    """Import requests only when performing I/O.

    The repository's lightweight CI job intentionally installs only pytest.
    Keeping the optional HTTP dependency out of module import time lets mocked
    provider and registry tests run there, while the full application job uses
    requests from requirements.txt.
    """
    import requests
    try:
        return requests.get(url, **kwargs)
    except (requests.Timeout, requests.ConnectionError) as exc:
        raise ProviderUnavailableError("MyFantasyLeague is temporarily unavailable.") from exc
    except requests.RequestException as exc:
        raise ProviderUnavailableError("MyFantasyLeague returned an invalid response.") from exc


def _request_post(url: str, **kwargs):
    import requests
    try:
        return requests.post(url, **kwargs)
    except (requests.Timeout, requests.ConnectionError) as exc:
        raise ProviderUnavailableError("MyFantasyLeague is temporarily unavailable.") from exc
    except requests.RequestException as exc:
        raise ProviderUnavailableError("MyFantasyLeague returned an invalid response.") from exc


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
        raise ProviderUnavailableError("MyFantasyLeague is temporarily unavailable.") from exc


def _seat_starters_in_slot_order(starters, roster_positions, pos_by_pid):
    """Seat a starter list into the league's slot order by eligibility.

    MFL flags starters in weeklyResults but returns them in its own
    player order, not lineup-slot order, while index-based consumers
    pair starters with roster_positions by list position -- the same
    failure shape as Yahoo's raw roster order. Returns
    (ordered_starters, starters_slots); starters_slots is empty when no
    legal seating exists, in which case the input order is returned
    unchanged.
    """
    raw = [str(s) for s in starters or [] if s]
    if not raw or len(set(raw)) != len(raw) or not roster_positions or not pos_by_pid:
        return list(starters or []), []
    try:
        from utils.optimal_lineup import assign_fixed_lineup, starting_slots

        slots = starting_slots(roster_positions)
        assignment = assign_fixed_lineup(raw, pos_by_pid, roster_positions)
    except Exception:
        return list(starters or []), []
    if not assignment:
        return list(starters or []), []
    pairs = [(slot, pid) for slot, pid in zip(slots, assignment) if pid]
    if len(pairs) != len(raw):
        return list(starters or []), []
    return [pid for _, pid in pairs], [slot for slot, _ in pairs]


def _items(value: Any, singular: str) -> list[dict]:
    if isinstance(value, list):
        return [x for x in value if isinstance(x, dict)]
    if isinstance(value, dict):
        nested = value.get(singular)
        if isinstance(nested, list): return [x for x in nested if isinstance(x, dict)]
        if isinstance(nested, dict): return [nested]
        return [value] if singular in value else []
    return []


def _num(value, default=0.0):
    try: return float(value)
    except (TypeError, ValueError): return default


def _mfl_text(value) -> str:
    """Unwrap MFL JSON-from-XML ``{"$t": "CC"}`` nodes."""
    if isinstance(value, dict) and "$t" in value:
        value = value.get("$t")
    if value is None:
        return ""
    return str(value).strip()


def _mfl_parse_points(raw) -> tuple[Optional[float], bool]:
    """Return (rate, is_per_unit) for MFL points like ``*1``, ``0.04``, ``1/25``."""
    text = _mfl_text(raw).replace(" ", "")
    if not text:
        return None, False
    per_unit = text.startswith("*") or "/" in text
    if text.startswith("*"):
        text = text[1:]
    if "/" in text:
        left, _, right = text.partition("/")
        try:
            num, den = float(left), float(right)
        except (TypeError, ValueError):
            return None, False
        if den == 0:
            return None, False
        return num / den, True
    try:
        return float(text), per_unit
    except (TypeError, ValueError):
        return None, False


def _mfl_range_start(raw) -> Optional[float]:
    text = _mfl_text(raw)
    if not text:
        return None
    match = re.match(r"^(-?\d+(?:\.\d+)?)-(-?\d+(?:\.\d+)?)$", text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except (TypeError, ValueError):
        return None


# Offensive counting/yardage events used by Start/Sit. Length-of-TD and
# kicker/IDP rules stay unmapped so they cannot overwrite rec / pass_yd.
_MFL_EVENT_KEYS = {
    "CC": "rec",
    "CY": "rec_yd",
    "#C": "rec_td",
    "C2": "rec_2pt",
    "1C": "rec_fd",
    "#P": "pass_td",
    "PY": "pass_yd",
    "IN": "pass_int",
    "PC": "pass_cmp",
    "PA": "pass_att",
    "P2": "pass_2pt",
    "#R": "rush_td",
    "RY": "rush_yd",
    "R2": "rush_2pt",
    "1R": "rush_fd",
    "FL": "fum_lost",
    "FLO": "fum_lost",
}
_MFL_SKILL_POS = frozenset({"QB", "RB", "WR", "TE", "FB"})


def _mfl_positions(raw) -> set[str]:
    text = _mfl_text(raw).upper().replace(",", "|")
    return {part.strip() for part in text.split("|") if part.strip()}


def _mfl_rule_rows(group: dict) -> list[dict]:
    if not isinstance(group, dict):
        return []
    nested = group.get("rule")
    if isinstance(nested, list):
        return [row for row in nested if isinstance(row, dict)]
    if isinstance(nested, dict):
        return [nested]
    if group.get("event") or group.get("id"):
        return [group]
    return []


def _mfl_position_groups(lg, rules_raw=None) -> list[dict]:
    """Prefer TYPE=rules; league export usually omits scoring entirely."""
    blobs = []
    if isinstance(rules_raw, dict):
        blobs.append(rules_raw)
    if isinstance(lg, dict):
        blobs.append({"rules": lg.get("rules")} if lg.get("rules") is not None else lg)
    for blob in blobs:
        if not isinstance(blob, dict):
            continue
        rules = blob.get("rules") if isinstance(blob.get("rules"), dict) else blob
        if not isinstance(rules, dict):
            continue
        node = rules.get("positionRules") or rules.get("positionRule")
        groups = _items(node, "positionRules") or _items(node, "positionRule")
        if groups:
            return groups
    return []


def _int(value, default=0):
    try: return int(value)
    except (TypeError, ValueError): return default


def normalize_mfl_cookie(cookie: Optional[str]) -> str:
    """Accept a raw cookie value or a ``MFL_USER_ID=…`` cookie header fragment."""
    value = str(cookie or "").strip()
    if not value:
        return ""
    match = _MFL_COOKIE_RE.search(value)
    if match:
        return match.group(1).strip()
    if value.lower().startswith("mfl_user_id="):
        return value.split("=", 1)[1].strip()
    return value


def login(username: str, password: str, season: int) -> str:
    """Official MFL login → ``MFL_USER_ID`` cookie. Password is not retained."""
    username = str(username or "").strip()
    password = str(password or "")
    if not username or not password:
        raise ProviderAuthenticationError("MFL username and password are required.")
    if not (2000 <= _int(season) <= 2100):
        raise LeagueNotFoundError("Invalid MFL season.")
    try:
        response = _request_post(
            LOGIN_URL.format(season=int(season)),
            data={"USERNAME": username, "PASSWORD": password, "XML": 1},
            timeout=TIMEOUT,
            headers={"User-Agent": "BR-Fantasy/1.0"},
        )
        if response.status_code in (401, 403):
            raise ProviderAuthenticationError("MFL rejected that username or password.")
        _raise_for_status(response)
    except (ProviderAuthenticationError, ProviderUnavailableError):
        raise
    cookie = ""
    try:
        cookie = (response.cookies or {}).get("MFL_USER_ID") or ""
    except Exception:
        cookie = ""
    if not cookie:
        # Some responses only expose the Set-Cookie header / XML status attribute.
        cookie = normalize_mfl_cookie(response.headers.get("Set-Cookie", ""))
    if not cookie:
        text = response.text or ""
        match = re.search(r'cookie_name="MFL_USER_ID"[^>]*cookie_value="([^"]+)"', text)
        if not match:
            match = re.search(r'MFL_USER_ID["\s:=]+([A-Za-z0-9+/=_-]+)', text)
        cookie = match.group(1) if match else ""
    cookie = normalize_mfl_cookie(cookie)
    if not cookie:
        raise ProviderAuthenticationError("MFL login did not return a session cookie.")
    return cookie


def resolve_credentials(
    league_id: str, season: int, *, cookie: Optional[str] = None, apikey: Optional[str] = None,
) -> dict:
    """Merge explicit auth with account-stored / staged private credentials."""
    out = {
        "cookie": normalize_mfl_cookie(cookie),
        "apikey": str(apikey or "").strip(),
    }
    if out["cookie"] or out["apikey"]:
        return out
    try:
        from flask import has_request_context, session
        if not has_request_context():
            return out
        account_id = session.get("account_id")
        stored = None
        if account_id:
            from dashboard_services.accounts import get_provider_league_credentials
            stored = get_provider_league_credentials(
                int(account_id), "mfl", league_id, season,
            )
        elif session.get("pending_provider_connection_token"):
            from dashboard_services.accounts import peek_private_provider_connection
            stored = peek_private_provider_connection(
                session["pending_provider_connection_token"], "mfl", league_id, season,
            )
        if stored:
            out["cookie"] = normalize_mfl_cookie(stored.get("cookie") or stored.get("mfl_user_id"))
            out["apikey"] = str(stored.get("apikey") or "").strip()
    except Exception:
        logger.debug("MFL credential lookup failed", exc_info=True)
    return out


class MFLProvider(ProviderAdapter):
    metadata = ProviderMetadata(
        "mfl", "MyFantasyLeague", "league_id", capabilities=frozenset({
            LEAGUE, USERS, ROSTERS, STARTERS, MATCHUPS, STANDINGS,
            TRANSACTIONS, TRADES, DRAFTS, DRAFT_RESULTS, TRADED_PICKS,
            FUTURE_PICKS, HISTORY, SCORING_SETTINGS, ROSTER_SETTINGS, BRACKET,
        }),
    )

    def _export(
        self, export_type: str, league_id: str, season: int, *, ttl=300,
        cookie: Optional[str] = None, apikey: Optional[str] = None, **params,
    ) -> dict:
        league_id = str(league_id).strip()
        if not league_id.isdigit() or not (2000 <= _int(season) <= 2100):
            raise LeagueNotFoundError("Invalid MFL league ID or season.")
        creds = resolve_credentials(league_id, season, cookie=cookie, apikey=apikey)
        key = (
            export_type, league_id, int(season),
            creds.get("cookie") or "", creds.get("apikey") or "",
            tuple(sorted(params.items())),
        )
        cached = _CACHE.get(key)
        if cached and time.monotonic() - cached[0] < ttl:
            return cached[1]
        query = {"TYPE": export_type, "L": league_id, "JSON": 1, **params}
        if creds.get("apikey"):
            query["APIKEY"] = creds["apikey"]
        headers = {"User-Agent": "BR-Fantasy/1.0"}
        cookies = {"MFL_USER_ID": creds["cookie"]} if creds.get("cookie") else None
        try:
            response = _request_get(
                BASE_URL.format(season=int(season)), params=query,
                timeout=TIMEOUT, headers=headers, cookies=cookies,
            )
            if response.status_code in (401, 403):
                raise ProviderAuthenticationError("This MFL league is private or requires authentication.")
            if response.status_code == 404:
                raise LeagueNotFoundError("No MFL league was found for that ID and season.")
            _raise_for_status(response)
            payload = response.json()
        except (ProviderAuthenticationError, LeagueNotFoundError):
            raise
        except ProviderUnavailableError:
            raise
        except ValueError as exc:
            logger.warning("MFL export failed type=%s league=%s error=%s", export_type, league_id, type(exc).__name__)
            raise ProviderUnavailableError("MyFantasyLeague returned an invalid response.") from exc
        if not isinstance(payload, dict):
            raise ProviderUnavailableError("MyFantasyLeague returned an invalid response.")
        error = payload.get("error") or payload.get("errors")
        if error:
            message = str(error).lower()
            if "private" in message or "login" in message or "password" in message:
                raise ProviderAuthenticationError("This MFL league is private or requires authentication.")
            raise LeagueNotFoundError("No MFL league was found for that ID and season.")
        _CACHE[key] = (time.monotonic(), payload)
        _prune_payload_cache()
        return payload

    def connect_league(
        self, league_id: str, season: int, *, cookie: Optional[str] = None, apikey: Optional[str] = None,
    ) -> dict:
        league = self.get_league(league_id, season, cookie=cookie, apikey=apikey)
        return {"name": league.get("name"), "league_id": league.get("league_id"),
                "season": league.get("season"), "total_rosters": league.get("total_rosters")}

    def get_league(self, league_id, season, *, cookie: Optional[str] = None, apikey: Optional[str] = None):
        raw = self._export("league", league_id, season, ttl=1800, cookie=cookie, apikey=apikey)
        lg = raw.get("league") or {}
        if not isinstance(lg, dict) or not lg:
            raise LeagueNotFoundError("No MFL league was found for that ID and season.")
        franchises = _items((lg.get("franchises") or {}).get("franchise", []), "franchise")
        raw_type = str(lg.get("type") or "redraft").strip().lower()
        sleeper_type, league_type_label = _mfl_sleeper_league_type(raw_type)
        # League export does not include scoring. TYPE=rules is the analog of
        # ESPN mSettings / Yahoo stat_modifiers; without it rec falls back to 0.
        rules_raw = None
        try:
            rules_raw = self._export(
                "rules", league_id, season, ttl=1800, cookie=cookie, apikey=apikey,
            )
        except Exception as exc:
            logger.warning("MFL rules export unavailable league=%s error=%s",
                           league_id, type(exc).__name__)
        return {
            "league_id": str(lg.get("id") or league_id), "season": int(season),
            "name": lg.get("name") or "MyFantasyLeague League",
            "total_rosters": _int(lg.get("size") or len(franchises)),
            "settings": {
                "playoff_week_start": _int(lg.get("lastRegularSeasonWeek"), 14) + 1,
                "playoff_teams": _int(lg.get("playoffTeams") or lg.get("playoff_teams"), 6),
                # Whether playoffTeams actually came from the payload, so
                # the league-rules record (Wave 1) can tell a feed value
                # from the `or 6` fallback above.
                "playoff_teams_from_feed": bool(
                    lg.get("playoffTeams") or lg.get("playoff_teams")
                ),
                "draft_rounds": _int(lg.get("draftRounds") or lg.get("draft_rounds"), 4),
                "type": sleeper_type,
                "league_type": league_type_label,
            },
            "scoring_settings": self._scoring(lg, rules_raw),
            "roster_positions": self._positions(lg),
            "metadata": {"divisions": lg.get("divisions"), "conferences": lg.get("conferences")},
        }

    def _franchises(self, league_id, season):
        lg = (self._export("league", league_id, season, ttl=1800).get("league") or {})
        return _items((lg.get("franchises") or {}).get("franchise", []), "franchise")

    def get_users(self, league_id, season):
        return [{"user_id": str(f.get("id")), "roster_id": _int(f.get("id")),
                 "display_name": f.get("owner_name") or f.get("name") or f"Team {f.get('id')}",
                 "avatar": f.get("icon") or f.get("logo"), "league_id": str(league_id),
                 "metadata": {"team_name": f.get("name") or f"Team {f.get('id')}",
                              "provider_franchise_id": str(f.get("id"))}}
                for f in self._franchises(league_id, season) if f.get("id") is not None]

    def _canonical_map(self, league_id, season):
        raw = self._export("players", league_id, season, ttl=86400, DETAILS=1)
        players = _items((raw.get("players") or {}).get("player", []), "player")
        try:
            from utils.utils import load_players_index, normalize_name
            index = load_players_index() or {}
            by_name = {}
            for canonical, info in index.items():
                name = normalize_name(info.get("full_name") or info.get("name") or "")
                pos = str(info.get("position") or "").upper()
                if name: by_name[(name, pos)] = str(canonical)
            out = {}
            for p in players:
                name = normalize_name(p.get("name") or "")
                pos = str(p.get("position") or "").upper()
                canonical = by_name.get((name, pos)) or next((v for (n, _), v in by_name.items() if n == name), None)
                if canonical: out[str(p.get("id"))] = canonical
            return out
        except Exception as exc:
            logger.warning("MFL player crosswalk unavailable error=%s", type(exc).__name__)
            return {}

    def _seating_context(self, league_id, season):
        """(roster_positions, pos_by_pid) for slot seating, fail-soft.

        League slots come from the cached league export; positions come
        from the shared player index. Any failure yields empties and the
        caller keeps the provider's raw starter order.
        """
        slots: list = []
        pos_by_pid: dict = {}
        try:
            lg = self.get_league(league_id, season)
            slots = lg.get("roster_positions") or []
        except Exception:
            slots = []
        if slots:
            try:
                from utils.utils import load_players_index

                index = load_players_index() or {}
                pos_by_pid = {
                    str(pid): str((info or {}).get("position") or (info or {}).get("pos") or "").upper()
                    for pid, info in index.items()
                }
            except Exception:
                pos_by_pid = {}
        return slots, pos_by_pid

    def get_rosters(self, league_id, season):
        raw = self._export("rosters", league_id, season, ttl=300)
        rosters = _items((raw.get("rosters") or {}).get("franchise", []), "franchise")
        xwalk = self._canonical_map(league_id, season)
        # MFL rosters carry no lineup, so derive each team's starters from the most
        # recent scored week (weeklyResults flags starter/nonstarter per player).
        starters_by_fid = self._latest_starters(league_id, season, xwalk)
        slots, pos_by_pid = ([], {})
        if rosters:
            slots, pos_by_pid = self._seating_context(league_id, season)
        out = []
        for r in rosters:
            entries = _items(r.get("player", []), "player")
            mapped = [(xwalk.get(str(p.get("id"))), str(p.get("status") or "")) for p in entries]
            players = [p for p, _ in mapped if p]
            reserve = [p for p, status in mapped if p and status.upper() in {"INJURED_RESERVE", "TAXI_SQUAD"}]
            starters = starters_by_fid.get(str(r.get("id")), [])
            if not starters and players and slots:
                from utils.starter_lineup import derive_starters_from_slots
                starters = derive_starters_from_slots(players, slots, pos_by_pid)
            starters_slots: list = []
            if starters and slots and pos_by_pid:
                starters, starters_slots = _seat_starters_in_slot_order(
                    starters, slots, pos_by_pid,
                )
            out.append({"league_id": str(league_id), "roster_id": _int(r.get("id")),
                        "owner_id": str(r.get("id")), "players": players,
                        "starters": starters, "starters_slots": starters_slots,
                        "reserve": reserve, "taxi": None,
                        "settings": {}, "metadata": {"unmapped_player_count": len(entries)-len(players)}})
        return out

    def _starter_ids(self, franchise: dict, xwalk: dict) -> list[str]:
        """Canonical ids flagged as starters on one weeklyResults franchise block."""
        starters: list[str] = []
        for p in _items((franchise.get("players") or {}).get("player", franchise.get("player", [])), "player"):
            status = str(p.get("status") or "").lower()
            if status == "starter" or str(p.get("shouldStart") or "") == "1":
                cid = xwalk.get(str(p.get("id")))
                if cid:
                    starters.append(cid)
        return starters

    def _starters_from_weekly_block(self, block: dict, xwalk) -> dict:
        out: dict = {}
        for matchup in _items((block or {}).get("matchup", []), "matchup"):
            for team in _items(matchup.get("franchise", []), "franchise"):
                ids = self._starter_ids(team, xwalk)
                if ids:
                    out[str(team.get("id"))] = ids
        return out

    def _latest_starters(self, league_id, season, xwalk) -> dict:
        """{franchise_id: [canonical starter ids]} from the most recent scored
        week. weeklyResults with no W returns the current/most-recent week.
        If that week has no starter flags, walk backward so in-season boards
        still get a real lineup."""
        try:
            block = self._export("weeklyResults", league_id, season, ttl=600).get("weeklyResults") or {}
            out = self._starters_from_weekly_block(block, xwalk)
            if out:
                return out
            # Current-week export already returned the latest week. If that
            # week has matchups but no starter flags (pre-game / offseason),
            # walking 18 more identical weeks just repeats the same empty.
            if _items((block or {}).get("matchup", []), "matchup"):
                return {}
        except Exception:
            logger.debug("MFL latest starters unavailable", exc_info=True)
        for week in range(18, 0, -1):
            try:
                block = self._export(
                    "weeklyResults", league_id, season, ttl=600, W=int(week),
                ).get("weeklyResults") or {}
                out = self._starters_from_weekly_block(block, xwalk)
                if out:
                    return out
            except Exception:
                continue
        return {}

    def get_matchups(self, league_id, season, week, *, cache_ttl=None):
        ttl = min(600, max(0, float(cache_ttl))) if cache_ttl is not None else 600
        raw = self._export("weeklyResults", league_id, season, ttl=ttl, W=int(week))
        block = raw.get("weeklyResults") or {}
        matchups = _items(block.get("matchup", []), "matchup")
        # weeklyResults carries each franchise's per-player lines (id, score, and a
        # starter/nonstarter status). Map those MFL ids to canonical (Sleeper) ids
        # via the same crosswalk the rosters use, so matchup-driven features
        # (weekly hub, optimal lineup, live ScoreZone) have real player lists.
        xwalk = self._canonical_map(league_id, season)
        slots, pos_by_pid = self._seating_context(league_id, season)
        out = []
        for mid, matchup in enumerate(matchups, 1):
            franchises = _items(matchup.get("franchise", []), "franchise")
            for team in franchises:
                players: list[str] = []
                starters: list[str] = []
                starters_points: list[float] = []
                players_points: dict[str, float] = {}
                for p in _items((team.get("players") or {}).get("player", team.get("player", [])), "player"):
                    cid = xwalk.get(str(p.get("id")))
                    if not cid:
                        continue
                    pts = _num(p.get("score"))
                    players.append(cid)
                    players_points[cid] = pts
                    # MFL flags lineup role via `status` ("starter"/"nonstarter"),
                    # occasionally `shouldStart`; treat an explicit starter as one.
                    status = str(p.get("status") or "").lower()
                    if status == "starter" or str(p.get("shouldStart") or "") == "1":
                        starters.append(cid)
                        starters_points.append(pts)
                starters_slots: list = []
                if starters and slots and pos_by_pid:
                    ordered, starters_slots = _seat_starters_in_slot_order(
                        starters, slots, pos_by_pid,
                    )
                    if starters_slots:
                        pts_by_pid = dict(zip(starters, starters_points))
                        starters = ordered
                        starters_points = [pts_by_pid.get(pid, 0.0) for pid in ordered]
                    else:
                        starters_slots = []
                out.append({"matchup_id": mid, "roster_id": _int(team.get("id")),
                            "points": _num(team.get("score")), "players": players,
                            "starters": starters, "starters_points": starters_points,
                            "starters_slots": starters_slots,
                            "players_points": players_points, "week": int(week),
                            "custom_points": None})
        return out

    @staticmethod
    def _parse_mfl_gave_up(gave_up, giver, receiver, season, xwalk):
        """Parse one side's ``franchiseN_gave_up`` string into unified assets.

        Tokens are comma-separated (trailing comma): numeric MFL player ids,
        ``FP_<origFranchise>_<year>_<round>`` future picks (actual round),
        ``DP_<rr>_<pp>`` current-year picks (round/pick one LESS than actual),
        ``BB_<amount>`` blind-bid dollars (skipped: no money asset type).
        A player given up by ``giver`` is received by ``receiver``:
        adds[canon]=receiver, drops[canon]=giver. Unmapped MFL player ids are
        skipped -- raw provider ids are never stored as canonical ids.
        Returns (adds, drops, draft_picks).
        """
        adds: dict = {}
        drops: dict = {}
        draft_picks: list = []
        for token in str(gave_up or "").split(","):
            token = token.strip()
            if not token:
                continue
            if token.startswith("FP_"):
                parts = token.split("_")
                if len(parts) >= 4 and parts[2].isdigit() and parts[3].isdigit():
                    draft_picks.append({
                        "season": int(parts[2]),
                        "round": int(parts[3]),
                        "roster_id": parts[1],
                        "owner_id": receiver,
                        "previous_owner_id": parts[1],
                    })
                continue
            if token.startswith("DP_"):
                parts = token.split("_")
                if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
                    draft_picks.append({
                        "season": int(season),
                        "round": int(parts[1]) + 1,
                        "order": int(parts[2]) + 1,
                        "roster_id": giver,
                        "owner_id": receiver,
                        "previous_owner_id": giver,
                    })
                continue
            if token.startswith("BB_"):
                continue
            canon = (xwalk or {}).get(token)
            if canon:
                adds[canon] = receiver
                drops[canon] = giver
        return adds, drops, draft_picks

    def get_transactions(self, league_id, season, week):
        raw = self._export("transactions", league_id, season, ttl=300)
        txs = _items((raw.get("transactions") or {}).get("transaction", []), "transaction")
        out = []
        xwalk = None  # lazy: only fetched when a trade lists player tokens
        for i, tx in enumerate(txs):
            kind = str(tx.get("type") or "").upper()
            normalized = "trade" if "TRADE" in kind else ("waiver" if "WAIVER" in kind else "free_agent")
            # MFL timestamps are epoch SECONDS; every other adapter emits ms.
            ts_s = _int(tx.get("timestamp"))
            created = ts_s * 1000 if ts_s else 0
            # ``franchise`` is side 1 (older fakes join both parties into it);
            # ``franchise2`` is side 2 in the real export shape.
            franchise_parts = [p.strip() for p in str(tx.get("franchise") or "").split(",") if p.strip()]
            side1 = franchise_parts[0] if franchise_parts else ""
            side2 = str(tx.get("franchise2") or "").strip() or (
                franchise_parts[1] if len(franchise_parts) > 1 else ""
            )
            roster_ids = list(dict.fromkeys(
                [p for p in franchise_parts + ([side2] if side2 else []) if p]
            ))
            adds: dict = {}
            drops: dict = {}
            draft_picks: list = []
            gave1 = tx.get("franchise1_gave_up") or ""
            gave2 = tx.get("franchise2_gave_up") or ""
            if normalized == "trade" and (gave1 or gave2) and side1 and side2:
                if xwalk is None:
                    try:
                        xwalk = self._canonical_map(league_id, season) or {}
                    except Exception:
                        xwalk = {}
                a1, d1, p1 = self._parse_mfl_gave_up(gave1, side1, side2, season, xwalk)
                a2, d2, p2 = self._parse_mfl_gave_up(gave2, side2, side1, season, xwalk)
                adds = {**a1, **a2}
                drops = {**d1, **d2}
                draft_picks = p1 + p2
            out.append({"transaction_id": str(tx.get("id") or f"mfl-{season}-{ts_s}-{i}"),
                        "type": normalized, "status": "complete", "created": created,
                        "roster_ids": roster_ids,
                        "adds": adds, "drops": drops, "draft_picks": draft_picks,
                        "metadata": {"provider_type": kind, "provider_data": tx.get("transaction"),
                                     "franchise1_gave_up": gave1, "franchise2_gave_up": gave2}})
        return out

    def get_drafts(self, league_id, season):
        raw = self._export("draftResults", league_id, season, ttl=3600)
        picks = _items((raw.get("draftResults") or {}).get("draftUnit", []), "draftUnit")
        pick_rows = [{
            "round": _int(p.get("round")), "pick_no": _int(p.get("pick")),
            "roster_id": _int(p.get("franchise")),
            "player_id": str(p.get("player") or ""), "picked_by": str(p.get("franchise") or ""),
            "metadata": {"timestamp": p.get("timestamp"), "auction_amount": p.get("amount")},
        } for p in picks]
        filled = [pr for pr in pick_rows if str(pr.get("player_id") or "").strip()]
        pending = len(pick_rows) - len(filled)
        # MFL has no draft_status field. Empty / unpicked rows are the board
        # before the draft; always-complete used to mark keeper leagues drafted
        # while last year's roster was still sitting there.
        if not filled:
            status = "pre_draft"
        elif pending > 0:
            status = "drafting"
        else:
            status = "complete"
        is_auction = any(
            (pr.get("metadata") or {}).get("auction_amount") not in (None, "", 0, "0")
            for pr in filled
        )
        return [{"draft_id": f"mfl:{season}:{league_id}", "league_id": str(league_id),
                 "season": str(season), "status": status,
                 "type": "auction" if is_auction else "snake",
                 "metadata": {"name": "MFL Draft"}, "settings": {},
                 "draft_order": {}, "slot_to_roster_id": {}, "last_picked": 0,
                 "picks": filled}]

    def get_draft_picks(self, league_id, season, draft_id=None):
        """Canonical pick rows from the draftResults payload get_drafts embeds.

        Pick player ids are MFL ids in the raw export; map them through the
        same name crosswalk get_rosters uses so consumers see canonical
        (Sleeper-keyed) ids. Unmapped ids keep their MFL id (they simply
        cannot match site player data)."""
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

    def get_traded_picks(self, league_id, season):
        raw = self._export("futureDraftPicks", league_id, season, ttl=1800)
        picks = _items((raw.get("futureDraftPicks") or {}).get("futureDraftPick", []), "futureDraftPick")
        return [{"season": str(p.get("year") or season), "round": _int(p.get("round")),
                 "roster_id": _int(p.get("originalPickFor") or p.get("original_franchise")),
                 "owner_id": _int(p.get("currentPickFor") or p.get("franchise")),
                 "previous_owner_id": _int(p.get("previousPickFor")) or None}
                for p in picks]

    def _playoff_seeds(self, league_id, season) -> list[int]:
        """Roster ids in the site's standings seed order (best first).

        Same order the Standings table prints (utils.standings
        playoff_seed_order): division winners first, then wins ->
        division win% -> PF -> PA, using the record fields the
        leagueStandings export carries (h2hw/h2hl/h2ht, pf, pa,
        division, divw/divl/divt) when present. The export's own rank
        order is only the fallback when those fields are absent, so a
        payload without them behaves exactly as before.
        """
        try:
            raw = self._export("leagueStandings", league_id, season, ttl=1800)
        except Exception:
            return []
        block = raw.get("leagueStandings") or raw.get("standings") or raw
        franchises = _items(
            (block.get("franchise") if isinstance(block, dict) else None) or [],
            "franchise",
        )
        ranked = []
        teams = []
        for i, fr in enumerate(franchises, 1):
            fid = _int(fr.get("id"))
            if not fid:
                continue
            try:
                rank = int(fr.get("rank") or fr.get("seed") or i)
            except (TypeError, ValueError):
                rank = i
            ranked.append((rank, fid))

            def _f(*keys):
                for key in keys:
                    val = fr.get(key)
                    if val is not None:
                        try:
                            return float(val)
                        except (TypeError, ValueError):
                            continue
                return None

            wins = _f("h2hw", "wins")
            if wins is None:
                continue
            div_w, div_l, div_t = _f("divw"), _f("divl"), _f("divt")
            teams.append({
                "_fid": fid,
                "wins": wins,
                "ties": _f("h2ht", "ties") or 0,
                "pf": _f("pf", "pointsFor") or 0,
                "pa": _f("pa", "pointsAgainst") or 0,
                "division": _int(fr.get("division") or fr.get("div") or 0),
                "div_record": (
                    (int(div_w or 0), int(div_l or 0), int(div_t or 0))
                    if div_w is not None or div_l is not None else None
                ),
            })
        if len(teams) >= 2 and len(teams) == len(ranked) and any(
            t["wins"] or t["pf"] for t in teams
        ):
            try:
                from utils.standings import playoff_seed_order
                order = playoff_seed_order(teams)
                return [teams[i]["_fid"] for i in order if teams[i]["_fid"]]
            except Exception:
                logger.debug(
                    "MFL playoff seed order failed; using provider rank",
                    exc_info=True,
                )
        ranked.sort(key=lambda x: x[0])
        return [fid for _, fid in ranked]

    def get_bracket(self, league_id, season, kind):
        """Derive a winners bracket from playoff-week matchups, or project seeds."""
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
        # The settings above can carry the adapter's `or 6` fallback
        # when the payload published no playoff field. The league-rules
        # record is the same source the Standings page reads; a resolved
        # format (confirmed / feed / derived) wins.
        try:
            from utils.league_rules import resolved_playoff_format
            _fmt = resolved_playoff_format(
                "mfl", league_id, season,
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
        # the field. MFL publishes neither today, so this stays 1
        # (fail-closed) until a record confirms a length.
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
    def _positions(lg):
        """Parse MFL ``starters`` CSV into lineup slots.

        Never fall back to ``rosterSize`` -- that is often a bare number like
        ``"20"``, which becomes a fake slot and zeros out Proj% the same way
        empty ESPN ``roster_positions`` did.
        """
        from utils.lineup_slots import canonicalize_slot

        raw = str(lg.get("starters") or "").strip()
        if not raw:
            logger.warning("[mfl-roster] empty starters platform=mfl league_id=%s",
                           lg.get("id"))
            return []
        out = []
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            # Reject pure numeric tokens (rosterSize leaked into starters).
            if token.isdigit():
                continue
            mapped = canonicalize_slot(token) or token.upper()
            out.append(mapped)
        if not out:
            logger.warning("[mfl-roster] no usable starter slots platform=mfl "
                           "league_id=%s starters=%r", lg.get("id"), raw)
        return out

    @staticmethod
    def _scoring(lg, rules_raw=None):
        """Map MFL event codes onto Sleeper keys used by Start/Sit.

        League export omits ``rules``, and JSON wraps values as ``{"$t": "CC"}``.
        Storing those raw events left ``normalize_league_scoring`` with no
        ``rec``, so every MFL PPR league painted standard (0 PPR).
        """
        from utils.league_scoring import assign_scoring_rate

        out: dict[str, float] = {}
        rec_by_pos: dict[str, float] = {}
        for group in _mfl_position_groups(lg, rules_raw):
            positions = _mfl_positions(group.get("positions") or group.get("position"))
            skill_positions = positions & _MFL_SKILL_POS if positions else set(_MFL_SKILL_POS)
            if positions and not skill_positions:
                continue
            for row in _mfl_rule_rows(group):
                event = _mfl_text(row.get("event") or row.get("id")).upper()
                key = _MFL_EVENT_KEYS.get(event)
                if not key:
                    continue
                rate, per_unit = _mfl_parse_points(row.get("points"))
                if rate is None:
                    continue
                start = _mfl_range_start(row.get("range"))
                # Catch / yardage extras (5-9 rec = 6 pts, 300-yard bonus) are
                # not the per-stat rate. Per-unit rows use ``*`` or ``/``.
                if not per_unit and start is not None and start > 0:
                    continue
                if per_unit and start is not None and start > 0 and key != "rec":
                    continue
                if key == "rec" and skill_positions:
                    specific = len(skill_positions) == 1
                    for pos in skill_positions:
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
        return out

    def get_league_globals(self, league_id, season):
        league = self.get_league(league_id, season)
        return {"scoring_settings": league.get("scoring_settings"),
                "roster_positions": league.get("roster_positions"),
                "league_settings": league.get("settings"), "total_rosters": league.get("total_rosters")}
