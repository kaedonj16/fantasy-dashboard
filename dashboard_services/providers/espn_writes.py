"""ESPN write client for Autopilot: lineup + waiver transactions.

Productionizes the Phase 0 probe (~/workspace/autopilot-probe/espn_probe.py,
proven live 2026-11-24 on league 887776065): POST a ROSTER transaction with
LINEUP items to lm-api-writes, success = HTTP 2xx + body status "EXECUTED",
verify by re-reading the roster from lm-api-reads.

Phase 1.5 adds the waiver family, ported shape-for-shape from the
waiver probe (~/workspace/autopilot-probe/espn_waiver_probe.py, proven
live 2026-12-02 on leagues 2129982245 and 887776065):

- ``submit_free_agent_add``: type FREEAGENT, a single ADD item,
  bidAmount 0. Executed immediately (HTTP 200, status EXECUTED).
- ``submit_drop``: a standalone drop is type ROSTER with a single DROP
  item. A drop-only FREEAGENT transaction is rejected by ESPN with
  409 TRAN_INVALID_ITEM_TYPE_COUNT (its validator demands exactly one
  ADD item), so the drop never rides that type.
- ``submit_waiver_claim``: type WAIVER, items ADD-then-DROP (the DROP
  item is omitted when the roster has an open slot for the claim),
  bidAmount null in priority leagues and the bid in FAAB leagues.
  Placement returns status PENDING with a transaction id.
- ``cancel_claim``: type WAIVER, executionType CANCEL with
  relatedTransactionId, NO items key and NO bidAmount key. Returned
  status CANCELED in the probe.

There is no trade transaction function here, and there never will be
(guardrail 1). The one additional read family, ``read_free_agent_pool``
plus the pending-transaction and acquisition-settings parsers, is
read-only: the plan builder uses the pool to rank pickup targets for
coverage gaps, and the waiver cascade reads pending claims to detect
claim outcomes after a processing run.
- Credentials resolve ONLY for the acting account: the caller passes an
  explicit ``account_id`` and resolution goes through
  ``accounts.get_espn_league_credentials(account_id, ...)`` with the
  same-account fallback ``accounts.get_any_espn_account_credentials``,
  mirroring ``espn_api._resolve_espn_request_creds``. There is no env
  fallback and no cross-account scan: writing with another league member's
  stored cookies is a hard failure, never a fallback.
- A rejected write raises :class:`EspnWriteRejected` with ESPN's status and
  messages verbatim. Nothing in this module retries a write. (The probe's
  revert-retry existed to undo a test swap; Phase 1 never writes
  speculatively, so no revert concept exists here.)
- Reads are direct lm-api-reads calls with the acting account's cookies:
  no espn_api League-object caching sits between a write and its verify
  re-read, so verification always sees post-write reality.

Transport is injectable (``transport=``) so tests run against fakes shaped
from the captured real traffic; the default transport uses ``requests``
exactly like the probe.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

READ_URL = (
    "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/"
    "seasons/{season}/segments/0/leagues/{league_id}"
)
WRITE_URL = (
    "https://lm-api-writes.fantasy.espn.com/apis/v3/games/ffl/"
    "seasons/{season}/segments/0/leagues/{league_id}/transactions/"
)

BENCH_SLOT = 20
IR_SLOT = 21
FLEX_SLOT = 23

# Same browser fingerprint espn_api.py sends, plus the x-fantasy-* headers
# the real ESPN web client sends (probe-proven set).
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
    "Referer": "https://fantasy.espn.com/",
}
WRITE_HEADERS = {
    "Content-Type": "application/json",
    "x-fantasy-source": "kona",
    "x-fantasy-platform": "kona-PROD",
}

REQUEST_TIMEOUT = 15

#: ESPN defaultPositionId -> site position name.
ESPN_POSITION_NAMES = {
    1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "DEF",
    23: "QB",  # TQB leagues roster a team QB; treat as QB for planning
}


class AutopilotCredentialError(Exception):
    """The acting account has no usable ESPN credentials for this league."""


class EspnWriteRejected(Exception):
    """ESPN refused a lineup write. Carries the verbatim status/messages."""

    def __init__(self, http_status: int, body: Dict[str, Any]):
        self.http_status = http_status
        self.body = body or {}
        self.espn_status = self.body.get("status")
        super().__init__(describe_rejection(http_status, self.body))


class EspnReadError(Exception):
    """A roster read failed or the acting account's team was unresolvable."""


def describe_rejection(http_status: int, body: Dict[str, Any]) -> str:
    parts = [f"HTTP {http_status}", f"status={body.get('status')!r}"]
    for msg in body.get("messages") or []:
        parts.append(f"message: {msg}")
    for det in body.get("details") or []:
        if isinstance(det, dict):
            parts.append(
                f"detail[{det.get('type')}]: {det.get('message') or det.get('shortMessage')}"
            )
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Credentials: acting account only, ever.
# ---------------------------------------------------------------------------

def resolve_account_credentials(account_id, league_id, season) -> Dict[str, str]:
    """Resolve espn_s2 + SWID for THIS account and league, or raise.

    Mirrors espn_api._resolve_espn_request_creds minus the session and env
    paths: league-attached credentials first, then any ESPN login on the
    same account. Never another account's credentials.
    """
    if not account_id:
        raise AutopilotCredentialError("No acting account given for ESPN write.")
    from dashboard_services.accounts import (
        get_any_espn_account_credentials,
        get_espn_league_credentials,
    )

    creds = get_espn_league_credentials(int(account_id), str(league_id), int(season)) or {}
    if not (creds.get("espn_s2") and creds.get("swid")):
        creds = get_any_espn_account_credentials(int(account_id)) or {}
    espn_s2 = str(creds.get("espn_s2") or "").strip()
    swid = str(creds.get("swid") or "").strip()
    if not (espn_s2 and swid):
        raise AutopilotCredentialError(
            f"No ESPN credentials stored for account {account_id} "
            f"(league {league_id}). Autopilot cannot write for this league."
        )
    return {"espn_s2": espn_s2, "swid": swid}


def _normalize_swid(swid: str) -> str:
    """Match accounts.normalize_espn_swid: strip braces, uppercase."""
    s = str(swid or "").strip()
    if len(s) >= 2 and s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    return s.strip("{}").upper()


def _braced_swid(swid: str) -> str:
    s = str(swid or "").strip()
    if s and not (s.startswith("{") and s.endswith("}")):
        s = "{" + s.strip("{}") + "}"
    return s


# ---------------------------------------------------------------------------
# Transport (default: requests, like the probe; tests inject a fake)
# ---------------------------------------------------------------------------

class EspnTransport:
    """Direct lm-api-reads / lm-api-writes transport for one credential set."""

    def __init__(self, espn_s2: str, swid: str):
        import requests

        self._requests = requests
        self._cookies = {"SWID": _braced_swid(swid), "espn_s2": espn_s2}

    def get_league(self, season: int, league_id: str, params,
                   extra_headers: Optional[dict] = None) -> dict:
        url = READ_URL.format(season=int(season), league_id=int(league_id))
        headers = dict(BROWSER_HEADERS)
        if extra_headers:
            headers.update(extra_headers)
        resp = self._requests.get(
            url,
            params=params,
            cookies=self._cookies,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code in (401, 403):
            raise EspnReadError(
                f"ESPN denied the roster read (HTTP {resp.status_code}). "
                "The stored session is likely expired; reconnect the league."
            )
        if not resp.ok:
            raise EspnReadError(f"ESPN roster read failed (HTTP {resp.status_code}).")
        data = resp.json()
        if not isinstance(data, dict):
            raise EspnReadError("ESPN roster read returned a non-object payload.")
        return data

    def get_free_agents(self, season: int, league_id: str, filter_obj: dict) -> dict:
        """kona_player_info read: this league's free-agent pool.

        Same view + X-Fantasy-Filter pattern global_adp.py uses against
        leaguedefaults and the Phase 1.5 waiver probe uses against the
        league URL, so statuses reflect this league's rosters and
        waiver state. Read-only; never part of any write path.
        """
        params = [("view", "kona_player_info")]
        return self.get_league(
            season, league_id, params,
            extra_headers={"X-Fantasy-Filter": json.dumps(filter_obj)},
        )

    def post_transaction(self, season: int, league_id: str, payload: dict):
        """Return (http_status, body_dict). Never raises for HTTP errors:
        the caller must see ESPN's rejection verbatim."""
        url = WRITE_URL.format(season=int(season), league_id=int(league_id))
        headers = dict(BROWSER_HEADERS)
        headers.update(WRITE_HEADERS)
        resp = self._requests.post(
            url,
            data=json.dumps(payload),
            cookies=self._cookies,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        try:
            body = resp.json()
        except ValueError:
            body = {"messages": [f"Non-JSON response body (HTTP {resp.status_code})"]}
        if not isinstance(body, dict):
            body = {"messages": [str(body)]}
        return resp.status_code, body


def _transport_for(account_id, league_id, season, transport=None):
    """Return (transport, creds); resolves creds for the acting account."""
    creds = resolve_account_credentials(account_id, league_id, season)
    if transport is None:
        transport = EspnTransport(creds["espn_s2"], creds["swid"])
    return transport, creds


# ---------------------------------------------------------------------------
# Roster parsing: shapes follow espn_api.py's own parsing of mRoster/mTeam
# (and the probe): teams[].roster.entries[] carry playerId + lineupSlotId,
# playerPoolEntry.player{id,fullName,eligibleSlots,defaultPositionId,
# injuryStatus}; ownership is teams[].owners (SWID strings); the current
# period is the payload's top-level scoringPeriodId.
# ---------------------------------------------------------------------------

def current_scoring_period(payload: dict) -> int:
    period = payload.get("scoringPeriodId")
    try:
        period = int(period)
    except (TypeError, ValueError):
        period = 0
    if period <= 0:
        status = payload.get("status") or {}
        cmp_ = status.get("currentMatchupPeriod") or {}
        try:
            period = int(cmp_.get("id") or 0)
        except (TypeError, ValueError):
            period = 0
    return period


def find_team(payload: dict, swid: str) -> dict:
    """Resolve the acting account's team by SWID ownership."""
    mine = _normalize_swid(swid)
    for team in payload.get("teams") or []:
        if not isinstance(team, dict):
            continue
        owners = [str(o) for o in (team.get("owners") or []) if o]
        if any(_normalize_swid(o) == mine for o in owners):
            return team
    raise EspnReadError(
        "Could not resolve the acting account's team: no team's owners list "
        "contains the stored SWID."
    )


def team_name(team: dict) -> str:
    name = str(team.get("name") or "").strip()
    if name:
        return name
    loc = str(team.get("location") or "").strip()
    nick = str(team.get("nickname") or "").strip()
    return f"{loc} {nick}".strip()


def parse_entries(team: dict) -> List[Dict[str, Any]]:
    entries = []
    for entry in ((team.get("roster") or {}).get("entries") or []):
        if not isinstance(entry, dict):
            continue
        ppe = entry.get("playerPoolEntry") or {}
        player = ppe.get("player") or {}
        pid = entry.get("playerId")
        if pid is None:
            pid = ppe.get("id") or player.get("id")
        slot = entry.get("lineupSlotId")
        if slot is None:
            slot = ppe.get("lineupSlotId")
        try:
            pid_i, slot_i = int(pid), int(slot)
        except (TypeError, ValueError):
            continue
        locked = entry.get("lineupLocked")
        if locked is None:
            locked = ppe.get("lineupLocked")
        eligible = []
        for s in player.get("eligibleSlots") or []:
            try:
                eligible.append(int(s))
            except (TypeError, ValueError):
                continue
        pos_id = player.get("defaultPositionId")
        try:
            pos_id = int(pos_id)
        except (TypeError, ValueError):
            pos_id = None
        entries.append({
            "player_id": pid_i,
            "name": str(player.get("fullName") or f"player {pid_i}"),
            "slot": slot_i,
            "locked": bool(locked),
            "eligible_slots": eligible,
            "position_id": pos_id,
            "position": ESPN_POSITION_NAMES.get(pos_id) if pos_id is not None else None,
            "injury_status": str(player.get("injuryStatus") or ""),
            "team": str(player.get("proTeamId") or ""),
        })
    return entries


def snapshot_of(entries: Sequence[Dict[str, Any]]) -> Dict[int, int]:
    return {e["player_id"]: e["slot"] for e in entries}


# ---------------------------------------------------------------------------
# The two operations
# ---------------------------------------------------------------------------

def read_league_payload(
    account_id, league_id, season, *, views=("mTeam", "mSettings", "mRoster"),
    scoring_period_id: Optional[int] = None, transport=None,
) -> Tuple[dict, Dict[str, str]]:
    """Raw league payload read with the acting account's credentials."""
    transport, creds = _transport_for(account_id, league_id, season, transport)
    params = [("view", v) for v in views]
    if scoring_period_id:
        params.append(("scoringPeriodId", int(scoring_period_id)))
    payload = transport.get_league(int(season), str(league_id), params)
    if str(payload.get("id") or "") not in ("", str(league_id)):
        raise EspnReadError(
            f"League payload id {payload.get('id')!r} != requested {league_id}."
        )
    return payload, creds


def read_lineup_state(
    account_id, league_id, season, *, scoring_period_id: Optional[int] = None,
    transport=None,
) -> Dict[str, Any]:
    """The acting account's current lineup state for one scoring period.

    Returns {team_id, team_name, scoring_period_id, entries, snapshot}.
    The read is week-scoped (an unscoped bulk mRoster read can zero
    lineupSlotId values; espn_api documents the same hazard).
    """
    payload, creds = read_league_payload(
        account_id, league_id, season, transport=transport,
    )
    period = int(scoring_period_id or 0) or current_scoring_period(payload)
    if period <= 0:
        raise EspnReadError("Could not determine the current scoring period.")
    scoped, _ = read_league_payload(
        account_id, league_id, season, scoring_period_id=period,
        transport=transport,
    )
    team = find_team(scoped, creds["swid"])
    entries = parse_entries(team)
    if not entries:
        team = find_team(payload, creds["swid"])
        entries = parse_entries(team)
    if not entries:
        raise EspnReadError("Roster read returned no entries for the acting account's team.")
    return {
        "team_id": int(team.get("id")),
        "team_name": team_name(team),
        "scoring_period_id": period,
        "entries": entries,
        "snapshot": snapshot_of(entries),
        "payload": scoped,
    }


def build_lineup_payload(team_id: int, swid: str, scoring_period_id: int,
                         moves: Sequence[Dict[str, Any]]) -> dict:
    """The ONLY transaction this module builds: ROSTER / LINEUP moves.

    moves: [{player_id, from_slot, to_slot}, ...]. Shape is the captured
    real traffic the probe proved (envelope type ROSTER, items type LINEUP).
    """
    return {
        "isLeagueManager": False,
        "teamId": int(team_id),
        "type": "ROSTER",
        "memberId": _braced_swid(swid),
        "scoringPeriodId": int(scoring_period_id),
        "executionType": "EXECUTE",
        "items": [
            {
                "playerId": int(m["player_id"]),
                "type": "LINEUP",
                "fromLineupSlotId": int(m["from_slot"]),
                "toLineupSlotId": int(m["to_slot"]),
            }
            for m in moves
        ],
    }


def submit_lineup(
    account_id, league_id, season, team_id: int, scoring_period_id: int,
    moves: Sequence[Dict[str, Any]], *, transport=None,
) -> Dict[str, Any]:
    """POST one ROSTER/LINEUP transaction. Raises EspnWriteRejected on any
    refusal (non-2xx or status != EXECUTED); never retries."""
    if not moves:
        raise ValueError("submit_lineup requires at least one move")
    transport, creds = _transport_for(account_id, league_id, season, transport)
    payload = build_lineup_payload(team_id, creds["swid"], scoring_period_id, moves)
    http_status, body = transport.post_transaction(int(season), str(league_id), payload)
    if not (200 <= http_status < 300 and body.get("status") == "EXECUTED"):
        raise EspnWriteRejected(http_status, body)
    return {
        "http_status": http_status,
        "status": body.get("status"),
        "transaction_id": body.get("id"),
        "payload": payload,
    }


# ---------------------------------------------------------------------------
# Waiver transactions (Phase 1.5): envelopes ported from the proven probe
# ---------------------------------------------------------------------------

def _envelope(team_id: int, swid: str, scoring_period_id: int,
              tx_type: str) -> dict:
    """The transaction envelope every proven shape shares."""
    return {
        "isLeagueManager": False,
        "teamId": int(team_id),
        "type": tx_type,
        "memberId": _braced_swid(swid),
        "scoringPeriodId": int(scoring_period_id),
        "executionType": "EXECUTE",
    }


def build_add_payload(team_id: int, swid: str, scoring_period_id: int,
                      add_player_id: int, bid: int = 0) -> dict:
    """FREEAGENT add of one player (probe-proven shape).

    Exactly one ADD item; bidAmount rides the envelope (0 in the
    probe's priority league, and the standing value for instant adds:
    FAAB caps bind claims, not free-agent pickups).
    """
    payload = _envelope(team_id, swid, scoring_period_id, "FREEAGENT")
    payload["items"] = [
        {"playerId": int(add_player_id), "type": "ADD",
         "toTeamId": int(team_id)},
    ]
    payload["bidAmount"] = int(bid)
    return payload


def build_drop_payload(team_id: int, swid: str, scoring_period_id: int,
                       drop_player_id: int) -> dict:
    """Standalone drop of one player: a ROSTER transaction (see the
    module docstring for why FREEAGENT cannot carry it). Mirrors the
    proven lineup envelope's key set exactly: no bidAmount."""
    payload = _envelope(team_id, swid, scoring_period_id, "ROSTER")
    payload["items"] = [
        {"playerId": int(drop_player_id), "type": "DROP",
         "fromTeamId": int(team_id)},
    ]
    return payload


def build_claim_payload(team_id: int, swid: str, scoring_period_id: int,
                        add_player_id: int,
                        drop_player_id: Optional[int] = None,
                        bid: Optional[int] = None) -> dict:
    """WAIVER claim (probe-proven shape): ADD item first, then the
    DROP item when the claim needs one. bidAmount is null in priority
    leagues and the integer bid in FAAB leagues."""
    payload = _envelope(team_id, swid, scoring_period_id, "WAIVER")
    items = [
        {"playerId": int(add_player_id), "type": "ADD",
         "toTeamId": int(team_id)},
    ]
    if drop_player_id is not None:
        items.append(
            {"playerId": int(drop_player_id), "type": "DROP",
             "fromTeamId": int(team_id)}
        )
    payload["items"] = items
    payload["bidAmount"] = None if bid is None else int(bid)
    return payload


def build_cancel_payload(team_id: int, swid: str, scoring_period_id: int,
                         transaction_id: str) -> dict:
    """Cancel a pending claim (probe-proven shape): executionType
    CANCEL + relatedTransactionId, NO items key, NO bidAmount key."""
    payload = _envelope(team_id, swid, scoring_period_id, "WAIVER")
    payload["executionType"] = "CANCEL"
    payload["relatedTransactionId"] = str(transaction_id)
    return payload


def _submit(account_id, league_id, season, payload: dict,
            accepted_statuses: Sequence[str], *, transport=None) -> Dict[str, Any]:
    """POST one transaction. Raises EspnWriteRejected on any refusal
    (non-2xx, or a status outside ``accepted_statuses``); never retries."""
    transport, _creds = _transport_for(account_id, league_id, season, transport)
    http_status, body = transport.post_transaction(
        int(season), str(league_id), payload)
    if not (200 <= http_status < 300 and body.get("status") in accepted_statuses):
        raise EspnWriteRejected(http_status, body)
    return {
        "http_status": http_status,
        "status": body.get("status"),
        "transaction_id": body.get("id"),
        "payload": payload,
    }


def submit_free_agent_add(
    account_id, league_id, season, team_id: int, scoring_period_id: int,
    add_player_id: int, *, bid: int = 0, transport=None,
) -> Dict[str, Any]:
    """POST one FREEAGENT add. Executes immediately; success is
    status EXECUTED. Raises EspnWriteRejected on any refusal."""
    transport, creds = _transport_for(account_id, league_id, season, transport)
    payload = build_add_payload(
        team_id, creds["swid"], scoring_period_id, add_player_id, bid=bid)
    return _submit(account_id, league_id, season, payload,
                   ("EXECUTED",), transport=transport)


def submit_drop(
    account_id, league_id, season, team_id: int, scoring_period_id: int,
    drop_player_id: int, *, transport=None,
) -> Dict[str, Any]:
    """POST one standalone ROSTER drop. Success is status EXECUTED.
    Raises EspnWriteRejected on any refusal."""
    transport, creds = _transport_for(account_id, league_id, season, transport)
    payload = build_drop_payload(
        team_id, creds["swid"], scoring_period_id, drop_player_id)
    return _submit(account_id, league_id, season, payload,
                   ("EXECUTED",), transport=transport)


def submit_waiver_claim(
    account_id, league_id, season, team_id: int, scoring_period_id: int,
    add_player_id: int, drop_player_id: Optional[int] = None, *,
    bid: Optional[int] = None, transport=None,
) -> Dict[str, Any]:
    """POST one WAIVER claim. Placement success is status PENDING
    (EXECUTED is also accepted: a league that processes instantly
    reports the claim already done, and the caller's outcome check
    reads the roster either way). The returned transaction_id is the
    pending claim's id. Raises EspnWriteRejected on any refusal."""
    transport, creds = _transport_for(account_id, league_id, season, transport)
    payload = build_claim_payload(
        team_id, creds["swid"], scoring_period_id, add_player_id,
        drop_player_id, bid=bid)
    return _submit(account_id, league_id, season, payload,
                   ("PENDING", "EXECUTED"), transport=transport)


def cancel_claim(
    account_id, league_id, season, team_id: int, scoring_period_id: int,
    transaction_id: str, *, transport=None,
) -> Dict[str, Any]:
    """Cancel one pending claim. Success is status CANCELED. Raises
    EspnWriteRejected on any refusal; callers verify by re-reading
    the pending list."""
    transport, creds = _transport_for(account_id, league_id, season, transport)
    payload = build_cancel_payload(
        team_id, creds["swid"], scoring_period_id, transaction_id)
    return _submit(account_id, league_id, season, payload,
                   ("CANCELED",), transport=transport)


# ---------------------------------------------------------------------------
# Pending transactions + acquisition settings (read-only parsers)
# ---------------------------------------------------------------------------

def parse_pending_transactions(payload: dict, team_id: int) -> List[Dict[str, Any]]:
    """One team's pending transactions from a league payload (the
    probe's parser): [{id, type, status, adds, drops, bid_amount}].
    The stored past-tense item forms (ADDED / DROPPED) are accepted
    alongside ADD / DROP, defensively, exactly as the probe did."""
    out: List[Dict[str, Any]] = []
    for tx in (payload or {}).get("pendingTransactions") or []:
        if not isinstance(tx, dict):
            continue
        try:
            tid = int(tx.get("teamId") or 0)
        except (TypeError, ValueError):
            continue
        if tid != int(team_id):
            continue
        adds: List[int] = []
        drops: List[int] = []
        for item in tx.get("items") or []:
            if not isinstance(item, dict):
                continue
            itype = str(item.get("type") or "").upper()
            try:
                pid = int(item.get("playerId"))
            except (TypeError, ValueError):
                continue
            if itype in ("ADD", "ADDED"):
                adds.append(pid)
            elif itype in ("DROP", "DROPPED"):
                drops.append(pid)
        out.append({
            "id": str(tx.get("id") or ""),
            "type": str(tx.get("type") or ""),
            "status": str(tx.get("status") or ""),
            "adds": adds,
            "drops": drops,
            "bid_amount": tx.get("bidAmount"),
        })
    return out


def read_pending_transactions(
    account_id, league_id, season, team_id: int, *, transport=None,
) -> List[Dict[str, Any]]:
    """The acting account's pending transactions, fresh from
    lm-api-reads (the mPendingTransactions view rides the payload's
    top-level pendingTransactions list)."""
    payload, _creds = read_league_payload(
        account_id, league_id, season,
        views=("mTeam", "mSettings", "mRoster", "mPendingTransactions"),
        transport=transport,
    )
    return parse_pending_transactions(payload, team_id)


def parse_acquisition_settings(payload: dict) -> Dict[str, Any]:
    """Waiver system facts from settings.acquisitionSettings (the
    probe's parser, plus waiverProcessHour): {system: "faab" |
    "priority" | "unknown", budget, minimum_bid, waiver_process_days,
    waiver_process_hour, acquisition_limit, acquisition_type,
    waiver_order_reset, raw}. The raw block rides along so callers
    never invent a field name."""
    settings = (payload or {}).get("settings") or {}
    acq = settings.get("acquisitionSettings") or {}
    info: Dict[str, Any] = {"raw": acq if isinstance(acq, dict) else {}}
    if not isinstance(acq, dict) or not acq:
        info["system"] = "unknown"
        return info
    using_budget = acq.get("isUsingAcquisitionBudget")
    if using_budget is True:
        info["system"] = "faab"
    elif using_budget is False:
        info["system"] = "priority"
    else:
        info["system"] = "unknown"
    for key, out_key in (
        ("acquisitionBudget", "budget"),
        ("minimumBid", "minimum_bid"),
        ("waiverProcessDays", "waiver_process_days"),
        ("waiverProcessHour", "waiver_process_hour"),
        ("acquisitionLimit", "acquisition_limit"),
        ("acquisitionType", "acquisition_type"),
        ("waiverOrderReset", "waiver_order_reset"),
    ):
        if acq.get(key) is not None:
            info[out_key] = acq.get(key)
    return info


def team_faab_state(team: dict) -> Dict[str, Any]:
    """A team's FAAB spend / acquisitions / waiver rank from its
    mTeam fields, when present (the probe's parser)."""
    out: Dict[str, Any] = {}
    counter = (team or {}).get("transactionCounter") or {}
    if isinstance(counter, dict):
        spent = counter.get("acquisitionBudgetSpent")
        if spent is not None:
            out["faab_spent"] = spent
        if counter.get("acquisitions") is not None:
            out["acquisitions"] = counter.get("acquisitions")
    if (team or {}).get("waiverRank") is not None:
        out["waiver_rank"] = team.get("waiverRank")
    return out


#: How many pool entries the coverage-gap target read asks ESPN for,
#: most-owned first. Mirrors the Phase 1.5 waiver probe's pool read.
POOL_LIMIT = 100


def free_agent_pool_filter() -> dict:
    """X-Fantasy-Filter for the pool read: free agents + players on
    waivers, most-owned first (the shape the waiver probe uses)."""
    return {
        "players": {
            "filterStatus": {"value": ["FREEAGENT", "WAIVERS"]},
            "limit": POOL_LIMIT,
            "sortPercOwned": {"sortPriority": 1, "sortAsc": False},
        }
    }


def parse_free_agent_pool(payload: dict) -> List[Dict[str, Any]]:
    """Pool entries from a kona_player_info payload.

    Entry shape follows the waiver probe's parser (status and
    waiverProcessDate at entry level per the captured ESPN model, with
    fallbacks into the player object and to onTeamId), extended with
    eligibleSlots and the player's team. A shape surprise degrades the
    affected entry, never the whole read.
    """
    players = (payload or {}).get("players")
    if isinstance(players, dict):
        players = list(players.values())
    out: List[Dict[str, Any]] = []
    for entry in players or []:
        if not isinstance(entry, dict):
            continue
        player = entry.get("player") if isinstance(entry.get("player"), dict) else {}
        pid = entry.get("id")
        if pid is None:
            pid = player.get("id")
        try:
            pid_i = int(pid)
        except (TypeError, ValueError):
            continue
        status = str(entry.get("status") or player.get("status") or "").upper()
        on_team = entry.get("onTeamId")
        if on_team is None:
            on_team = player.get("onTeamId")
        try:
            on_team_i = int(on_team)
        except (TypeError, ValueError):
            on_team_i = 0
        if not status:
            status = "ONTEAM" if on_team_i else "FREEAGENT"
        elif on_team_i:
            status = "ONTEAM"
        if status == "ONTEAM":
            continue  # rostered by someone; not a pickup target
        clear_ms = entry.get("waiverProcessDate")
        if clear_ms is None:
            clear_ms = player.get("waiverProcessDate")
        pos_id = player.get("defaultPositionId")
        try:
            pos_id = int(pos_id)
        except (TypeError, ValueError):
            pos_id = None
        eligible = []
        for s in player.get("eligibleSlots") or []:
            try:
                eligible.append(int(s))
            except (TypeError, ValueError):
                continue
        out.append({
            "player_id": pid_i,
            "name": str(player.get("fullName") or f"player {pid_i}"),
            "status": status,
            "waiver_clear_ms": clear_ms,
            "position_id": pos_id,
            "position": ESPN_POSITION_NAMES.get(pos_id) if pos_id is not None else None,
            "eligible_slots": eligible,
            "injury_status": str(player.get("injuryStatus") or ""),
            "team": str(player.get("proTeamId") or ""),
        })
    return out


def read_free_agent_pool(
    account_id, league_id, season, *, transport=None,
) -> List[Dict[str, Any]]:
    """Read-only free-agent pool for the acting account's league.

    Used by the plan builder to rank pickup targets for coverage gaps;
    builds no transaction and writes nothing. Raises EspnReadError
    when the transport cannot serve the pool read (callers that treat
    targets as best-effort catch it).
    """
    transport, _creds = _transport_for(account_id, league_id, season, transport)
    getter = getattr(transport, "get_free_agents", None)
    if getter is None:
        raise EspnReadError("This transport cannot read the free-agent pool.")
    payload = getter(int(season), str(league_id), free_agent_pool_filter())
    if not isinstance(payload, dict):
        raise EspnReadError("ESPN free-agent pool read returned a non-object payload.")
    return parse_free_agent_pool(payload)


def verify_lineup(
    account_id, league_id, season, expected_snapshot: Dict[int, int], *,
    scoring_period_id: Optional[int] = None, transport=None,
) -> Tuple[bool, Dict[int, int]]:
    """Re-read the roster and compare against the intended snapshot.

    Returns (matches, actual_snapshot). Only the players named in
    ``expected_snapshot`` are compared when it is a partial expectation;
    callers pass the full intended snapshot for an exact check.
    """
    state = read_lineup_state(
        account_id, league_id, season,
        scoring_period_id=scoring_period_id, transport=transport,
    )
    actual = state["snapshot"]
    expected = {int(k): int(v) for k, v in (expected_snapshot or {}).items()}
    if set(expected) == set(actual):
        return actual == expected, actual
    subset_ok = all(actual.get(pid) == slot for pid, slot in expected.items())
    return subset_ok, actual
