"""Default league storage, opening resolution, the /api/default-league
endpoint, and the signed-in index route's picker behavior.

The account helpers are exercised against a fake connection (the suite's
established pattern in test_account_league_resolution.py); the route
tests use the offline full-app client.
"""
from contextlib import contextmanager

import pytest

pytest.importorskip("flask")
pytest.importorskip("requests")
pytest.importorskip("pandas")

from dashboard_services import accounts


class _Conn:
    """Minimal stand-in for the psycopg connection the helpers use."""

    def __init__(self, account_row=None, owned_rows=None):
        self.account_row = account_row
        self.owned_rows = owned_rows or []
        self.writes = []
        self._sql = ""

    def execute(self, sql, args=()):
        self._sql = sql
        self.writes.append((sql, args))
        return self

    def fetchone(self):
        if "FROM user_leagues" in self._sql:
            return self.owned_rows[0] if self.owned_rows else None
        return self.account_row

    def fetchall(self):
        return self.owned_rows

    def commit(self):
        pass


def _patch_db(monkeypatch, conn):
    @contextmanager
    def _get_conn():
        yield conn

    monkeypatch.setattr(accounts, "init_accounts_tables", lambda: None)
    monkeypatch.setattr("dashboard_services.db.get_conn", _get_conn)


_LEAGUES = [
    {"platform": "sleeper", "league_id": "A", "season": 2026, "name": "Alpha"},
    {"platform": "espn", "league_id": "B", "season": 2026, "name": "Beta"},
]


# ── set / clear ──────────────────────────────────────────────────────────────

def test_set_default_league_requires_ownership(monkeypatch):
    conn = _Conn(owned_rows=[])
    _patch_db(monkeypatch, conn)
    assert accounts.set_default_league(7, "sleeper", "nope", 2026) is False
    assert not any("UPDATE accounts" in sql for sql, _ in conn.writes)


def test_set_default_league_stores_the_owned_rows_season(monkeypatch):
    conn = _Conn(owned_rows=[{"season": 2026}, {"season": 2025}])
    _patch_db(monkeypatch, conn)
    assert accounts.set_default_league(7, "sleeper", "A", 0) is True
    update = next(args for sql, args in conn.writes if "UPDATE accounts" in sql)
    assert update == ("sleeper", "A", 2026, 7)


def test_set_default_league_honors_a_matching_caller_season(monkeypatch):
    conn = _Conn(owned_rows=[{"season": 2026}, {"season": 2025}])
    _patch_db(monkeypatch, conn)
    assert accounts.set_default_league(7, "sleeper", "A", 2025) is True
    update = next(args for sql, args in conn.writes if "UPDATE accounts" in sql)
    assert update[2] == 2025


def test_clear_default_league_nulls_the_columns(monkeypatch):
    conn = _Conn()
    _patch_db(monkeypatch, conn)
    assert accounts.clear_default_league(7) is True
    sql = next(sql for sql, _ in conn.writes if "UPDATE accounts" in sql)
    assert "default_league_id=NULL" in sql


# ── resolution ───────────────────────────────────────────────────────────────

def test_default_resolution_ignores_a_league_no_longer_owned(monkeypatch):
    conn = _Conn(account_row={
        "default_platform": "sleeper", "default_league_id": "gone",
        "default_season": 2026,
    })
    _patch_db(monkeypatch, conn)
    assert accounts.get_default_league(7, _LEAGUES) is None
    assert accounts.resolve_opening_league(7, _LEAGUES) is None


def test_default_resolution_survives_a_season_rollover(monkeypatch):
    conn = _Conn(account_row={
        "default_platform": "espn", "default_league_id": "B",
        "default_season": 2025,
    })
    _patch_db(monkeypatch, conn)
    chosen = accounts.get_default_league(7, _LEAGUES)
    assert chosen is not None and chosen["league_id"] == "B"


# ── post-login destination ───────────────────────────────────────────────────

def _destination(monkeypatch, default_row):
    conn = _Conn(account_row=default_row)
    _patch_db(monkeypatch, conn)
    monkeypatch.setattr(accounts, "resolve_account_leagues", lambda _id: list(_LEAGUES))
    return accounts.get_post_login_destination(7)


def test_destination_default_beats_everything_else(monkeypatch):
    dest = _destination(monkeypatch, {
        "default_platform": "espn", "default_league_id": "B",
        "default_season": 2026,
    })
    assert dest == "/espn/2026/B/dashboard"


def test_destination_multi_league_no_default_is_the_picker(monkeypatch):
    dest = _destination(monkeypatch, {
        "default_platform": None, "default_league_id": None,
        "default_season": None,
    })
    assert dest == "/"


def test_destination_single_league_goes_straight_in(monkeypatch):
    conn = _Conn(account_row={
        "default_platform": None, "default_league_id": None,
        "default_season": None,
    })
    _patch_db(monkeypatch, conn)
    monkeypatch.setattr(accounts, "resolve_account_leagues",
                        lambda _id: [dict(_LEAGUES[0])])
    assert accounts.get_post_login_destination(7) == "/sleeper/2026/A/dashboard"


def test_destination_no_leagues_is_none(monkeypatch):
    conn = _Conn(account_row=None)
    _patch_db(monkeypatch, conn)
    monkeypatch.setattr(accounts, "resolve_account_leagues", lambda _id: [])
    assert accounts.get_post_login_destination(7) is None


# ── /api/default-league ──────────────────────────────────────────────────────

def _api_client(monkeypatch, set_result=True):
    import flask

    from routes.league_meta_bp import league_meta_bp

    calls = []
    monkeypatch.setattr(
        accounts, "set_default_league",
        lambda *a: calls.append(("set", a)) or set_result)
    monkeypatch.setattr(
        accounts, "clear_default_league",
        lambda *a: calls.append(("clear", a)) or True)
    monkeypatch.setattr(
        accounts, "get_default_league",
        lambda _id: {"platform": "espn", "league_id": "B", "season": 2026})
    app = flask.Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(league_meta_bp)
    return app.test_client(), calls


def test_api_default_league_requires_sign_in(monkeypatch):
    client, _calls = _api_client(monkeypatch)
    resp = client.post("/api/default-league", json={"platform": "espn", "league_id": "B"})
    assert resp.status_code == 401


def test_api_default_league_set_owned(monkeypatch):
    client, calls = _api_client(monkeypatch)
    with client.session_transaction() as session:
        session["account_id"] = 7
    resp = client.post(
        "/api/default-league",
        json={"platform": "espn", "league_id": "B", "season": 2026})
    assert resp.status_code == 200
    assert resp.get_json()["default"]["league_id"] == "B"
    assert calls and calls[0][0] == "set"


def test_api_default_league_set_unowned_is_404(monkeypatch):
    client, _calls = _api_client(monkeypatch, set_result=False)
    with client.session_transaction() as session:
        session["account_id"] = 7
    resp = client.post(
        "/api/default-league",
        json={"platform": "espn", "league_id": "not-mine", "season": 2026})
    assert resp.status_code == 404


def test_api_default_league_clear(monkeypatch):
    client, calls = _api_client(monkeypatch)
    with client.session_transaction() as session:
        session["account_id"] = 7
    resp = client.post("/api/default-league", json={})
    assert resp.status_code == 200
    assert resp.get_json()["default"] is None
    assert calls and calls[0][0] == "clear"


# ── index route ──────────────────────────────────────────────────────────────

def _index_setup(monkeypatch, leagues, default):
    monkeypatch.setattr(accounts, "resolve_account_leagues",
                        lambda _id: list(leagues))
    monkeypatch.setattr(accounts, "get_default_league",
                        lambda _id, _leagues=None: default)


def _signed_in(client, **session_values):
    with client.session_transaction() as session:
        session["account_id"] = 42
        for key, value in session_values.items():
            session[key] = value


def test_index_multi_league_no_default_serves_picker(offline_client, monkeypatch):
    _index_setup(monkeypatch, _LEAGUES, None)
    _signed_in(offline_client, last_league_id="A",
               last_platform="sleeper", last_season=2026)
    resp = offline_client.get("/")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "lp-backdrop" in body
    assert "Alpha" in body and "Beta" in body


def test_index_with_default_redirects_to_it(offline_client, monkeypatch):
    _index_setup(monkeypatch, _LEAGUES, dict(_LEAGUES[1]))
    _signed_in(offline_client, last_league_id="A",
               last_platform="sleeper", last_season=2026)
    resp = offline_client.get("/")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/espn/2026/B/dashboard")


def test_index_single_league_goes_straight_in(offline_client, monkeypatch):
    _index_setup(monkeypatch, [_LEAGUES[0]], None)
    _signed_in(offline_client)
    resp = offline_client.get("/")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/sleeper/2026/A/dashboard")


def test_index_next_wins_over_picker_and_default(offline_client, monkeypatch):
    _index_setup(monkeypatch, _LEAGUES, dict(_LEAGUES[1]))
    _signed_in(offline_client)
    resp = offline_client.get("/?next=/portfolio")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/portfolio")


# ── default persistence: the full user story ─────────────────────────────────
#
# Kaedon, 2026-12-08: "I'm setting a default and opening the league but
# then next time I come in there is no default set." The write path was
# walked end to end against a STATEFUL fake connection (the canned
# _Conn above cannot catch a persistence loss because it stores
# nothing): set via the real API handler exactly as the picker posts
# it, open the league (render_page's set_last_active_league call), then
# re-read the way a fresh visit does. Storage, the API, and the
# resolution all hold up -- the default is never lost server-side.
# What lies is the READ side in the browser: the service worker's page
# cache stores the picker document under "/" and paints it on the next
# launch whenever the network loses its 3.5s race (the network has to
# follow the redirect and cold-build the league dashboard), so the
# user is shown the picker as it was rendered BEFORE the default
# existed. The tests after this story lock the fix: the picker
# document is marked so the SW never caches it and never paints a
# cached copy of it.


class _StatefulConn:
    """A fake connection that actually stores what the helpers write."""

    def __init__(self, state):
        self.state = state
        self._result = None
        self.rowcount = 0

    def execute(self, sql, args=()):
        norm = " ".join(str(sql).split())
        st = self.state
        if norm.startswith("SELECT season FROM user_leagues"):
            acct, plat, lid = args
            rows = [r for r in st["leagues"]
                    if r["account_id"] == acct and r["platform"] == plat
                    and r["league_id"] == lid]
            rows.sort(key=lambda r: -(r["season"] or 0))
            self._result = [{"season": r["season"]} for r in rows]
        elif norm.startswith("SELECT 1 FROM user_leagues"):
            acct, plat, lid, season = args
            hit = any(r["account_id"] == acct and r["platform"] == plat
                      and r["league_id"] == lid and r["season"] == season
                      for r in st["leagues"])
            self._result = {"?column?": 1} if hit else None
        elif "FROM user_leagues l" in norm:  # list_user_leagues
            acct = args[0]
            self._result = [dict(r) for r in st["leagues"]
                            if r["account_id"] == acct]
        elif norm.startswith("SELECT default_platform"):
            self._result = st["accounts"].get(args[0])
        elif norm.startswith("UPDATE accounts SET default_platform=%s"):
            plat, lid, season, acct = args
            st["accounts"][acct].update({
                "default_platform": plat, "default_league_id": lid,
                "default_season": season})
            self.rowcount = 1
            self._result = None
        elif norm.startswith("UPDATE accounts SET default_platform=NULL"):
            st["accounts"][args[0]].update({
                "default_platform": None, "default_league_id": None,
                "default_season": None})
            self.rowcount = 1
            self._result = None
        elif norm.startswith("UPDATE accounts SET last_active"):
            plat, lid, season, acct = args
            st["accounts"][acct].update({
                "last_active_platform": plat, "last_active_league_id": lid,
                "last_active_season": season})
            self.rowcount = 1
            self._result = None
        else:
            raise AssertionError(f"unhandled SQL: {norm}")
        return self

    def fetchone(self):
        if isinstance(self._result, list):
            return self._result[0] if self._result else None
        return self._result

    def fetchall(self):
        return self._result if isinstance(self._result, list) else []

    def commit(self):
        pass


def _stateful_league(acct, plat, lid, season, name):
    return {
        "account_id": acct, "platform": plat, "league_id": lid,
        "season": season, "team_id": "t1", "name": name,
        "is_favorite": False, "favorited_at": None,
        "connection_status": "connected", "last_synced_at": None,
        "last_successful_sync_at": None, "last_error_code": None,
    }


def test_default_survives_set_open_and_a_fresh_visit(monkeypatch):
    state = {
        "accounts": {7: {
            "default_platform": None, "default_league_id": None,
            "default_season": None, "last_active_platform": None,
            "last_active_league_id": None, "last_active_season": None,
        }},
        "leagues": [
            _stateful_league(7, "sleeper", "A", 2026, "Alpha"),
            _stateful_league(7, "espn", "B", 2026, "Beta"),
        ],
    }
    conn = _StatefulConn(state)

    @contextmanager
    def _get_conn():
        yield conn

    monkeypatch.setattr(accounts, "init_accounts_tables", lambda: None)
    monkeypatch.setattr("dashboard_services.db.get_conn", _get_conn)

    import flask

    from routes.league_meta_bp import league_meta_bp

    app = flask.Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(league_meta_bp)
    client = app.test_client()
    with client.session_transaction() as session:
        session["account_id"] = 7

    # Set the default with the exact payload the picker posts.
    resp = client.post("/api/default-league", json={
        "platform": "sleeper", "league_id": "A", "season": 2026})
    assert resp.status_code == 200
    assert resp.get_json()["default"]["league_id"] == "A"
    assert state["accounts"][7]["default_league_id"] == "A"

    # Open the league: the account-touching call a dashboard render makes.
    assert accounts.set_last_active_league(7, "sleeper", "A", 2026) is True

    # A fresh visit must still resolve the stored default.
    assert accounts._default_ref(7)["league_id"] == "A"
    assert accounts.get_post_login_destination(7) == "/sleeper/2026/A/dashboard"


# ── the picker document must never become a cached SW shell ─────────────────

def test_index_picker_response_is_marked_for_the_sw(offline_client, monkeypatch):
    _index_setup(monkeypatch, _LEAGUES, None)
    _signed_in(offline_client)
    resp = offline_client.get("/")
    assert resp.status_code == 200
    assert "lp-backdrop" in resp.get_data(as_text=True)
    # The SW keys on this header: a picker document is a snapshot of a
    # state (no default yet) that setting a default invalidates, so it
    # must never be stored in or painted from the SW page cache.
    assert resp.headers.get("X-BR-Opening-Picker") == "1"


def test_sw_never_caches_or_paints_a_picker_document():
    from pathlib import Path

    sw = (Path(__file__).resolve().parent.parent / "static" / "sw.js").read_text()
    nav = sw[sw.index("async function handleNavigate"):]
    # The worker recognizes picker documents by the server header, and
    # (for entries cached before the header existed) by the sheet's
    # own marker in the body.
    assert "X-BR-Opening-Picker" in sw
    assert "lpBackdrop" in sw
    assert "isPickerShell" in sw
    # A fresh picker response is returned but never written to the
    # page cache.
    assert "cache.put(request, clean.clone())" in nav
    put_at = nav.index("cache.put(request, clean.clone())")
    assert "pickerHeader" in nav[max(0, put_at - 200):put_at]
    # A cached picker document is discarded before the paint decision,
    # not returned as the shell for "/".
    discard_at = nav.index("cached = null")
    assert "isPickerShell" in nav[max(0, discard_at - 200):discard_at]
    assert discard_at < nav.index("if (cached) {")
    # The offline/home fallback must not resurrect the picker either:
    # it applies the same filter to its own cache match for "/".
    fallback = sw[sw.index("async function navigationFallback"):]
    fallback = fallback[:fallback.index("async function handleNavigate")]
    assert "isPickerShell" in fallback


# ── picker row markup ────────────────────────────────────────────────────────

def _picker_row(**overrides):
    row = {
        "platform": "sleeper", "league_id": "A", "season": 2026,
        "name": "Blackedraw", "team_name": "Caleb's Casting Couch",
        "title": "Caleb's Casting Couch", "record": "9-3", "rank": 3,
        "total_teams": 12, "posture": "Contend", "posture_cls": "contend",
        "is_favorite": True, "is_default": False, "needs_reconnect": False,
        "url": "/sleeper/2026/A/dashboard",
    }
    row.update(overrides)
    return row


def test_picker_rows_are_icon_free_two_line_rows():
    from dashboard_services.league_picker import render_picker_html

    out = render_picker_html([_picker_row()], "/portfolio")
    # Picker rows carry no icons at all: no crest tile, no favorite
    # star, no kebab or its menu (those controls live on My Leagues,
    # the switcher, and Settings, not here).
    for gone in ("lp-crest", "lp-fav", "lp-kebab", "lp-menu",
                 "&#9733;", "&vellip;"):
        assert gone not in out
    # Two stacked lines: the title line up top, the meta line below it
    # on its own full-width row.
    assert ".lp-row{display:flex;flex-direction:column;gap:4px" in out
    assert ".lp-top{display:flex;align-items:center;gap:6px" in out
    assert (".lp-meta{display:flex;align-items:center;gap:5px;width:100%;"
            "font-size:12px") in out
    rows_html = out[out.index("id='lpList'"):]
    assert rows_html.index("lp-top") < rows_html.index("lp-meta")
    # The title stays 15px/800, and the right cluster is just the
    # record pill and the default checkbox grouped tight together.
    assert ".lp-name{font-size:15px" in out
    assert (".lp-right{margin-left:auto;flex:0 0 auto;display:flex;"
            "align-items:center;gap:6px;}") in out
    assert ".lp-rec{flex:0 0 auto;font-size:12.5px;padding:5px 8px" in out
    assert ".lp-check{flex:0 0 auto;width:28px;height:28px" in out
    assert rows_html.index("lp-rec") < rows_html.index("lp-check")


def test_picker_meta_bits_are_whole_or_absent_never_clipped():
    from dashboard_services.league_picker import render_picker_html

    out = render_picker_html([_picker_row()], "/portfolio")
    # Every meta bit is flex-none, the league name included: each one
    # renders whole or not at all, never squeezed mid-word. The meta
    # line has the full row width, and at the narrowest widths it steps
    # down a size, then drops the status whole under ~340px.
    assert ".lp-meta-league{flex:0 0 auto;}" in out
    assert ".lp-meta-plat{flex:0 0 auto;}" in out
    assert ".lp-posture{flex:0 0 auto;font-weight:700;}" in out
    assert "@media (max-width:480px){.lp-meta{font-size:11px" in out
    assert ("@media (max-width:339px){.lp-posture,.lp-reconnect-bit"
            "{display:none;}}") in out
    assert "<span class='lp-meta-league'>Blackedraw" in out
    assert "<span class='lp-meta-plat'>Sleeper" in out
    assert "<span class='lp-posture contend'>Contend</span>" in out
    # No stray leading separator: the dot leads straight into the first
    # meta bit, and separators ride inside the bit they follow.
    assert "lp-dot'" in out
    assert "></span><span class='lp-meta-league'>Blackedraw" in out
    assert "Blackedraw<span class='lp-sep'" in out


def test_picker_reconnect_row_marks_meta_and_routes_the_tap():
    from dashboard_services.league_picker import render_picker_html

    out = render_picker_html(
        [_picker_row(needs_reconnect=True, record="")], "/portfolio")
    rows_html = out[out.index("id='lpList'"):]
    # The reconnect state lives in the meta line now that the kebab is
    # gone, and the record pill stays off a reconnect row.
    assert "<span class='lp-reconnect-bit'>Needs reconnect</span>" in out
    assert "data-reconnect='1'" in out
    assert "<span class='lp-rec'>" not in rows_html
    # A tap on a reconnect row goes to My Leagues, the destination the
    # old kebab Reconnect action used; normal rows use their own url.
    assert "data-reconnect')==='1'?'/portfolio':url" in out


def test_picker_default_line_renders_only_when_a_default_is_set():
    from dashboard_services.league_picker import render_picker_html

    out = render_picker_html([_picker_row()], "/portfolio")
    # The line's element is always in the sheet, hidden while no
    # default is set: paintDefault reveals it by toggling the hidden
    # flag after an in-picker set, so the element cannot be omitted
    # here (see the tap-wiring regression tests below).
    assert "id='lpNotice' hidden>" in out
    assert "id='lpClearDefault'" in out

    out = render_picker_html([_picker_row(is_default=True)], "/portfolio")
    # One quiet line: muted label, the league name in semibold, and a
    # small Clear button at the right over a hairline divider. No
    # banner background, no explanatory sentence, no second action.
    assert ".lp-default-line{display:flex;align-items:center;gap:6px" in out
    assert "border-bottom:1px solid var(--border);font-size:12px" in out
    assert ("<div class='lp-default-line' id='lpNotice'><span>Default</span>"
            "<strong id='lpNoticeName'>Blackedraw</strong>") in out
    assert "<button type='button' id='lpClearDefault'>Clear</button>" in out
    assert "Opening the site goes straight there" not in out
    assert "Ask me every time" not in out
    assert "lp-notice" not in out
    # The default row still carries its marker beside the title, as a
    # plain text label (no pill: no background, border, padding, radius).
    assert "<span class='lp-badge'>Default</span>" in out
    assert (".lp-badge{flex:0 0 auto;font-size:11px;font-weight:600;"
            "color:var(--text-muted);}") in out
    assert "border-radius:var(--radius-pill);background:var(--accent)" not in out


# ── picker default tap wiring (regression) ───────────────────────────────────
#
# Kaedon, 2026-12-07: on the live picker, tapping a row's default
# checkbox did nothing. The handlers were attached to each row node,
# the slim default line's element only existed when a default was
# already stored (so an in-picker set could never reveal it or its
# Clear button), and the clear path repainted success without ever
# checking the server's response. The wiring below is the contract
# that keeps the tap alive: one delegated listener on the backdrop
# (the pattern the rest of the app uses because page-root DOM nodes
# get swapped in place by the refresh machinery), an always-present
# default line, and response-checked paints.

def _picker_js():
    from dashboard_services.league_picker import render_picker_html

    out = render_picker_html([_picker_row()], "/portfolio")
    return out[out.index("<script>"):]


def test_picker_taps_are_delegated_from_the_backdrop():
    js = _picker_js()
    # One delegated click listener on the backdrop resolves the tap
    # target at event time, so replacing row nodes (a page-root or
    # section swap) cannot orphan the visible rows' handlers the way
    # per-row addEventListener attachments are orphaned.
    assert "backdrop.addEventListener('click'" in js
    assert "closest('.lp-check')" in js
    assert "chk.addEventListener" not in js
    assert "row.addEventListener('click'" not in js
    # The set call still posts the endpoint's payload keys.
    assert "post('/api/default-league',{platform:platform,league_id:lid,season:season})" in js


def test_picker_clear_only_paints_after_an_ok_response():
    js = _picker_js()
    clear = js[js.index("function clearDefault()"):]
    clear = clear[:clear.index("paintDefault();")]
    # Clearing used to repaint unconditionally inside the .then, so a
    # rejected clear still wiped the local state and the picker lied
    # until the next open bounced back to the stored default.
    assert "d.ok" in clear


def test_picker_set_paints_the_default_line_from_row_data():
    js = _picker_js()
    # paintDefault fills the line's name from the defaulted row, which
    # is what makes the always-rendered (but hidden) line useful the
    # moment a set succeeds.
    assert "noticeName.textContent=row.getAttribute('data-name')" in js
    assert "notice.hidden=!any" in js


def test_picker_meta_without_league_bit_starts_with_platform():
    from dashboard_services.league_picker import render_picker_html

    row = _picker_row(team_name="", title="Alpha", name="Alpha")
    out = render_picker_html([row], "/portfolio")
    assert "<span class='lp-meta-plat'>Sleeper" in out
    assert "lp-meta-league" not in out.split("lp-list")[1]


# ── What's New toast deferral on the picker ──────────────────────────────────

def test_changelog_toast_never_auto_opens_over_the_picker():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "static" / "app.js").read_text()
    toast_at = src.index('_showNotifToast(changelogData[0])')
    gate_region = src[max(0, toast_at - 1600):toast_at]
    # The toast block is gated on the picker being absent, and the gate
    # sits before the changelog_toast_last write, so skipping the block
    # defers the entry instead of consuming it.
    assert 'document.getElementById("lpBackdrop")' in gate_region
    assert "!pickerOpen" in gate_region
    assert gate_region.index("!pickerOpen") < gate_region.index(
        'localStorage.setItem("changelog_toast_last"')


def test_picker_markup_itself_has_no_toast_trigger():
    from dashboard_services.league_picker import render_picker_html

    out = render_picker_html([_picker_row()], "/portfolio")
    assert "_showNotifToast" not in out
    assert "changelog_toast_last" not in out


# ── Settings "Opening league" control ────────────────────────────────────────

def _app_js_opening_block():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "static" / "app.js").read_text()
    start = src.index("Opening league (default league) settings control")
    end = src.index("Global utilities", start)
    return src[start:end]


def test_settings_opening_row_lives_in_league_section(offline_client, monkeypatch):
    _index_setup(monkeypatch, _LEAGUES, None)
    _signed_in(offline_client)
    resp = offline_client.get("/")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    # The control renders for signed-in accounts, as a CSD select whose
    # first (server-rendered) option is "Ask every time".
    assert "id='openingLeagueSelect'" in body
    assert "class='opening-league-select'" in body
    assert "<option value=''>Ask every time</option>" in body
    # It sits inside the League section with the switcher (after its
    # heading, before Preferences): it is a league choice, and it
    # shares the switcher's row template.
    league = body.index("settings-menu-heading'>League")
    prefs = body.index("settings-menu-heading'>Preferences")
    row = body.index("settings-opening-row")
    assert league < row < prefs
    # Billing and Sign Out close the menu under an Account heading,
    # not trailing the Help section.
    help_at = body.index("settings-menu-heading'>Help")
    account = body.index("settings-menu-heading'>Account")
    assert help_at < account
    assert account < body.index("settings-menu-logout")


def test_opening_loader_is_not_gated_on_a_bubbling_click():
    block = _app_js_opening_block()
    # Regression: the loader used to hang off a bubble-phase document
    # click, but the gear button and the CSD trigger both stop their
    # clicks from bubbling, so opening Settings (or tapping the select)
    # never reached it and the options were never fetched. The sync
    # triggers must listen in the capture phase, which runs before any
    # stopPropagation, and must cover the mobile sheet's account toggle
    # as well as the desktop gear.
    assert "addEventListener('click', function (e) {" in block
    capture_at = block.index("}, true);")
    assert block.index("#settingsGearBtn") < capture_at
    assert block.index("#brSheetAcctToggle") < capture_at
    # No one-shot latch: every open re-syncs, so a default changed in
    # the switcher or the picker (or a league added later) shows up the
    # next time Settings opens.
    assert "if (loaded ||" not in block
    assert "loaded = true" not in block
    # A sync rebuilds the league options around the pinned first
    # option instead of only ever appending to an empty select.
    assert "sel.remove(" in block
    assert "window.brSyncOpeningLeague" in block


def test_opening_select_fit_matches_the_settings_menu():
    from pathlib import Path

    css = (Path(__file__).resolve().parent.parent / "static"
           / "dashboard.css").read_text()
    # The row shares the Switch league row template (.ls-toggle): same
    # 13px/16px padding, one row, hairline separator under it.
    row_at = css.index(".settings-opening-row {")
    row_rule = css[row_at:css.index("}", row_at)]
    assert "padding: 13px 16px" in row_rule
    assert "align-items: center" in row_rule
    assert "border-bottom: 0.5px solid var(--border)" in row_rule
    # The select is borderless and transparent, so the CSD trigger it
    # hands its metrics to renders as just the muted current value +
    # chevron at the row's right edge, exactly like the switcher row.
    sel_at = css.index(".opening-league-select {")
    sel_rule = css[sel_at:css.index("}", sel_at)]
    assert "width: 100%" in sel_rule
    assert "padding: 0" in sel_rule
    assert "font-size: 13px" in sel_rule
    assert "font-weight: 600" in sel_rule
    assert "border: 0" in sel_rule
    assert "background: transparent" in sel_rule
    assert "color: var(--text-muted)" in sel_rule
    trig_at = css.index(".settings-opening-row .csd-trigger {")
    trig_rule = css[trig_at:css.index("}", trig_at)]
    assert "background: transparent" in trig_rule
    assert "border: 0" in trig_rule
    assert "justify-content: flex-end" in trig_rule
    val_at = css.index(".settings-opening-row .csd-value {")
    val_rule = css[val_at:css.index("}", val_at)]
    assert "color: var(--text-muted)" in val_rule
    assert "font-weight: 600" in val_rule
    # The row label is a real <label>, so the global label rule would
    # paint it muted gray and small; the label rule pins the shared
    # row-label look (15px/600 --text) explicitly.
    lab_at = css.index(".settings-opening-label {")
    lab_rule = css[lab_at:css.index("}", lab_at)]
    assert "color: var(--text)" in lab_rule
    assert "font-size: 15px" in lab_rule
    assert "font-weight: 600" in lab_rule
