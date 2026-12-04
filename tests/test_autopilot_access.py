"""Gate-matrix tests for the access seam (autopilot_preview).

autopilot_access = PRO AND usable league. (The pilot rollout check that
used to sit in front of the gate was removed at the all-PRO launch,
2026-12-03.) Usability is data-driven (ESPN + user_leagues link +
resolvable credentials), so any PRO account's ESPN leagues work and
Sleeper/Yahoo never do.
"""
import pytest

from dashboard_services import autopilot_preview as pv

ACCOUNT = 42
SEASON = 2026


class _Cursor:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


class _Conn:
    def __init__(self, linked):
        self._linked = linked

    def execute(self, sql, params=None):
        return _Cursor({"id": 1} if self._linked else None)


class _Ctx:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self._conn

    def __exit__(self, *exc):
        return False


@pytest.fixture
def gate_env(monkeypatch):
    env = {"linked": True, "creds": True, "premium": True, "usable": True}
    monkeypatch.setattr(
        "dashboard_services.db.get_conn",
        lambda: _Ctx(_Conn(env["linked"])))
    monkeypatch.setattr(
        "dashboard_services.accounts.get_espn_league_credentials",
        lambda *a: {"espn_s2": "s2", "swid": "{S}"} if env["creds"] else {})
    monkeypatch.setattr(
        "dashboard_services.accounts.get_any_espn_account_credentials",
        lambda *a: {"espn_s2": "s2", "swid": "{S}"} if env["creds"] else {})
    monkeypatch.setattr(
        "dashboard_services.subscriptions.has_premium_access",
        lambda *a, **k: env["premium"])
    monkeypatch.setattr(
        pv, "league_is_autopilot_usable", lambda *a: env["usable"])
    return env


def test_access_requires_pro_and_usable(gate_env):
    assert pv.autopilot_access(ACCOUNT, "espn", "887776065", SEASON) is True
    for key in ("usable", "premium"):
        gate_env[key] = False
        assert pv.autopilot_access(ACCOUNT, "espn", "887776065", SEASON) is False, key
        gate_env[key] = True


def test_access_open_to_any_pro_account_no_allowlist(gate_env, monkeypatch):
    """Launch (2026-12-03): no pilot allowlist stands in front of the
    gate. With the preview allowlist envs unset entirely, a PRO account
    with a usable league passes; a free (non-PRO) account still fails."""
    monkeypatch.delenv("AUTOPILOT_PREVIEW_EMAILS", raising=False)
    monkeypatch.delenv("AUTOPILOT_PREVIEW_ACCOUNT_IDS", raising=False)
    assert pv.autopilot_access(ACCOUNT, "espn", "887776065", SEASON) is True
    gate_env["premium"] = False
    assert pv.autopilot_access(ACCOUNT, "espn", "887776065", SEASON) is False


def test_usable_league_matrix(monkeypatch):
    env = {"linked": True, "creds": True}
    monkeypatch.setattr(
        "dashboard_services.db.get_conn", lambda: _Ctx(_Conn(env["linked"])))
    monkeypatch.setattr(
        "dashboard_services.accounts.get_espn_league_credentials",
        lambda *a: {"espn_s2": "s2", "swid": "{S}"} if env["creds"] else {})
    monkeypatch.setattr(
        "dashboard_services.accounts.get_any_espn_account_credentials",
        lambda *a: {"espn_s2": "s2", "swid": "{S}"} if env["creds"] else {})

    usable = pv.league_is_autopilot_usable
    # Both of the owner's ESPN leagues are usable: data-driven, not the
    # mock's single hardcoded pilot league.
    assert usable(ACCOUNT, "espn", "887776065", SEASON) is True
    assert usable(ACCOUNT, "espn", "2129982245", SEASON) is True
    # Other platforms never usable in Phase 1.
    assert usable(ACCOUNT, "sleeper", "1234567890", SEASON) is False
    assert usable(ACCOUNT, "yahoo", "1307110", SEASON) is False
    # Unlinked league: not usable.
    env["linked"] = False
    assert usable(ACCOUNT, "espn", "887776065", SEASON) is False
    # Linked but no credentials on the account: not usable.
    env["linked"] = True
    env["creds"] = False
    assert usable(ACCOUNT, "espn", "887776065", SEASON) is False


def test_scheduler_candidates_cover_new_pro_accounts(monkeypatch):
    """Cron enumeration is account-generic (autopilot_settings rows with
    mode not Off), and the per-league pass re-checks the real
    autopilot_access: a PRO account that was never on any pilot list is
    served, a free account's league is rejected as no_access."""
    from dashboard_services import autopilot_schedule as sched

    rows = [
        {"account_id": 42, "platform": "espn", "league_id": "111",
         "season": SEASON},
        {"account_id": 77, "platform": "espn", "league_id": "222",
         "season": SEASON},
    ]

    class _SchedCursor:
        def __init__(self, sql):
            self._sql = sql

        def fetchall(self):
            return rows if "autopilot_settings" in self._sql else []

        def fetchone(self):
            return {"id": 1}

    class _SchedConn:
        def execute(self, sql, params=None):
            return _SchedCursor(sql)

    monkeypatch.setattr(sched.store, "init_autopilot_tables", lambda: None)
    monkeypatch.setattr(
        "dashboard_services.db.get_conn", lambda: _Ctx(_SchedConn()))
    monkeypatch.setattr(
        "dashboard_services.accounts.get_espn_league_credentials",
        lambda *a: {"espn_s2": "s2", "swid": "{S}"})
    monkeypatch.setattr(
        "dashboard_services.accounts.get_any_espn_account_credentials",
        lambda *a: {"espn_s2": "s2", "swid": "{S}"})
    monkeypatch.setattr(
        "dashboard_services.subscriptions.has_premium_access",
        lambda *a, **k: k.get("account_id") == 42)
    monkeypatch.setattr(
        sched.store, "get_settings", lambda *a: {"mode": "off"})
    monkeypatch.delenv("AUTOPILOT_PREVIEW_EMAILS", raising=False)
    monkeypatch.delenv("AUTOPILOT_PREVIEW_ACCOUNT_IDS", raising=False)

    candidates = sched._candidate_leagues()
    assert {(c["account_id"], c["league_id"]) for c in candidates} == {
        (42, "111"), (77, "222")}
    # PRO account 42 passes the access re-check (mode Off ends the pass);
    # free account 77 is excluded by it.
    assert sched.run_league_pass(42, "espn", "111", SEASON)["outcome"] == "off"
    assert sched.run_league_pass(77, "espn", "222", SEASON)["outcome"] == "no_access"
