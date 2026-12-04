"""Autopilot access gates.

Autopilot (spec: ~/workspace/autopilot-spec.md) is a PRO-gated feature.
THE gate is autopilot_access() further down (PRO + data-driven league
usability), and every surface consults it through
autopilot_surface_mode(). All checks fail closed.

The session-based preview check below was the gate for the original
in-site UI mock. Visibility for the mock is granted when ANY of these
holds for the current request:

1. The session is admin-authenticated (``dashboard_services.admin_auth``,
   the same mechanism the /admin surfaces use).
2. The signed-in account id is listed in ``AUTOPILOT_PREVIEW_ACCOUNT_IDS``
   (comma-separated).
3. The signed-in account email is listed in ``AUTOPILOT_PREVIEW_EMAILS``
   (comma-separated, case-insensitive; the web service sets this to the
   owner's email in render.yaml).

On top of identity, the mock is scoped to the one proven pilot league
(ESPN 887776065, where the 2026-11-24 probe proved lineup writes). The
mock helpers no longer gate any real surface: since the all-PRO launch
(Kaedon, 2026-12-03) every real surface goes through autopilot_access.
"""
from __future__ import annotations

import os

#: The pilot league the mock is scoped to (the probe league).
PILOT_PLATFORM = "espn"
PILOT_LEAGUE_ID = "887776065"

#: Sample mode the indicators report for the pilot league. The page mock
#: opens in Approve; the badge/chip name that mode.
SAMPLE_MODE_LABEL = "Approve"


def _env_set(name: str) -> frozenset:
    raw = os.environ.get(name, "") or ""
    return frozenset(p.strip().lower() for p in raw.split(",") if p.strip())


def autopilot_preview_allowed() -> bool:
    """Whether the current viewer may see the Autopilot mock surfaces."""
    try:
        from dashboard_services.admin_auth import is_admin

        if is_admin():
            return True
    except Exception:
        pass
    try:
        from flask import session

        account_id = session.get("account_id")
        email = (session.get("account_email") or "").strip().lower()
    except Exception:
        return False
    if account_id is not None and str(account_id) in _env_set(
        "AUTOPILOT_PREVIEW_ACCOUNT_IDS"
    ):
        return True
    if email and email in _env_set("AUTOPILOT_PREVIEW_EMAILS"):
        return True
    return False


def autopilot_page_visible(platform, league_id) -> bool:
    """Gate for the Autopilot tab and page: pilot league + preview viewer."""
    if str(platform or "").lower() != PILOT_PLATFORM:
        return False
    if str(league_id or "") != PILOT_LEAGUE_ID:
        return False
    return autopilot_preview_allowed()


def autopilot_indicator_mode(platform, league_id):
    """Sample Autopilot mode label for status indicators, or None.

    Used by the Portfolio card badge, the league dashboard header chip, and
    the /api/my-leagues payload. None means: render no indicator.
    """
    if autopilot_page_visible(platform, league_id):
        return SAMPLE_MODE_LABEL
    return None


# ---------------------------------------------------------------------------
# Real access seam (backend).
#
# autopilot_access(account_id, platform, league_id, season) is THE gate
# every Autopilot path consults. It is the conjunction of:
#
# 1. PRO: subscriptions.has_premium_access for the account + league
#    (Kaedon's decision 2026-11-24: Autopilot is PRO-gated at every mode).
# 2. Usable league, data-driven: the platform is ESPN, a user_leagues row
#    links THIS account to the league, and ESPN credentials resolve for
#    this account (league-attached or same-account fallback). Sleeper and
#    Yahoo leagues are never usable and resolve False, so they render no
#    Autopilot surface at all.
#
# The pilot rollout check that used to sit in front of this gate (site
# admin session, AUTOPILOT_PREVIEW_ACCOUNT_IDS, AUTOPILOT_PREVIEW_EMAILS)
# was removed at the all-PRO launch (Kaedon, 2026-12-03).
# ---------------------------------------------------------------------------

def league_is_autopilot_usable(account_id, platform, league_id, season) -> bool:
    """Data-driven usability: ESPN + linked to this account + credentials
    resolve for this account. Any doubt resolves False (fail closed)."""
    if not account_id or str(platform or "").lower() != "espn":
        return False
    try:
        from dashboard_services.db import get_conn

        with get_conn() as conn:
            row = conn.execute(
                """SELECT id FROM user_leagues
                   WHERE account_id = %s AND platform = 'espn'
                     AND league_id = %s AND season = %s""",
                (int(account_id), str(league_id), int(season)),
            ).fetchone()
        if not row:
            return False
    except Exception:
        return False
    try:
        from dashboard_services.accounts import (
            get_any_espn_account_credentials,
            get_espn_league_credentials,
        )

        creds = get_espn_league_credentials(
            int(account_id), str(league_id), int(season)
        ) or {}
        if not (creds.get("espn_s2") and creds.get("swid")):
            creds = get_any_espn_account_credentials(int(account_id)) or {}
        return bool(creds.get("espn_s2") and creds.get("swid"))
    except Exception:
        return False


def autopilot_access(account_id, platform, league_id, season) -> bool:
    """The single gate: PRO AND usable league."""
    if not league_is_autopilot_usable(account_id, platform, league_id, season):
        return False
    try:
        from dashboard_services.subscriptions import has_premium_access

        return bool(
            has_premium_access(
                None, str(league_id), str(platform or "espn"),
                account_id=int(account_id),
            )
        )
    except Exception:
        return False


def other_usable_leagues(account_id, platform, league_id, season):
    """The account's OTHER Autopilot-usable leagues, as a list of
    (platform, league_id, season) tuples with the named league
    excluded.

    The enumeration behind the guardrails "Apply to all my leagues"
    action: the account's linked leagues (user_leagues via
    list_user_leagues) for the same season, ESPN only, each passing
    the same autopilot_access gate every other surface uses (which
    includes league_is_autopilot_usable). Sleeper/Yahoo/unusable
    leagues are absent, exactly as they are absent from every
    Autopilot surface. Fails closed: any error returns [].
    """
    try:
        from dashboard_services.accounts import list_user_leagues

        rows = list_user_leagues(int(account_id)) or []
    except Exception:
        return []
    source = (str(platform or "").lower(), str(league_id), int(season))
    out = []
    seen = set()
    for row in rows:
        try:
            key = (
                str(row.get("platform") or "").lower(),
                str(row.get("league_id") or ""),
                int(row.get("season") or 0),
            )
        except (TypeError, ValueError):
            continue
        if key == source or key in seen:
            continue
        if key[0] != "espn" or key[2] != source[2] or not key[1]:
            continue
        seen.add(key)
        try:
            if autopilot_access(account_id, key[0], key[1], key[2]):
                out.append(key)
        except Exception:
            continue
    return out


def autopilot_surface_mode(platform, league_id, season):
    """Stored Autopilot mode for indicator/control surfaces, or None.

    The one helper every surface consults (Weekly dropdown + More sheet
    visibility is the boolean form; the My Leagues card control, the
    dashboard hero chip, and the /api/my-leagues payload all read the
    mode from here): returns the league's stored mode ("off" /
    "approve" / "auto") when the current session's account passes
    autopilot_access for the league, else None, which every surface
    renders as: no Autopilot element at all (Kaedon, 2026-11-24:
    leagues that can't use it show nothing).

    Signed-out viewers return None before any database work. Fails
    closed on any error.
    """
    try:
        from flask import session

        account_id = session.get("account_id")
    except Exception:
        return None
    if not account_id:
        return None
    try:
        if not autopilot_access(account_id, platform, league_id, season):
            return None
        from dashboard_services import autopilot_store

        settings = autopilot_store.get_settings(
            account_id, platform, league_id, season
        )
        mode = str(settings.get("mode") or "off")
        return mode if mode in ("off", "approve", "auto") else "off"
    except Exception:
        return None


def autopilot_surface_visible(platform, league_id, season) -> bool:
    """Boolean form of autopilot_surface_mode for nav surfaces."""
    return autopilot_surface_mode(platform, league_id, season) is not None
