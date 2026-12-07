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
    assert "id='lpNotice'" not in out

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


# ── Chrome switcher default-change animation ─────────────────────────────

def test_switcher_default_animation_css_exists_with_reduced_motion_guard():
    from pathlib import Path

    css = (Path(__file__).resolve().parent.parent / "static" / "dashboard.css").read_text()
    for token in ("@keyframes brCtxLabelIn", "@keyframes brCtxFadeOut",
                  "@keyframes brCtxCheckIn", "@keyframes brCtxPulseAccent",
                  "@keyframes brCtxPulseMuted",
                  ".br-ctx-default-label.br-ctx-label-in",
                  ".br-ctx-default-label.br-ctx-label-out",
                  ".br-ctx-check.br-ctx-check-in", ".br-ctx-check.br-ctx-check-out",
                  ".br-ctx-league.br-ctx-pulse-accent", ".br-ctx-league.br-ctx-pulse-muted"):
        assert token in css, token
    # The Default marker is a plain text label, not a pill: 11px,
    # semibold, muted, with no background, border, padding, or radius.
    label_rule = css[css.index(".br-ctx-default-label {"):css.index(".br-ctx-kebab {")]
    assert "font-size: 11px" in label_rule
    assert "font-weight: 600" in label_rule
    assert "color: var(--text-muted)" in label_rule
    for banned in ("background", "border", "padding", "border-radius"):
        assert banned not in label_rule, banned
    assert ".br-ctx-badge" not in css
    # The settings league list carries the same plain label treatment.
    ls_rule = css[css.index(".ls-item-badge {"):css.index(".settings-opening-row {")]
    assert "background" not in ls_rule
    assert "border-radius" not in ls_rule
    assert "color: var(--text-muted)" in ls_rule
    # The animation classes sit under a reduced-motion guard that kills
    # the animation outright.
    guard_at = css.index("@media (prefers-reduced-motion: reduce)", css.index("brCtxPulseMuted"))
    guard_block = css[guard_at:guard_at + 700]
    assert ".br-ctx-pulse-accent" in guard_block
    assert "animation: none" in guard_block
    # No banned pill radius rides along with the new styles.
    anim_block = css[css.index("@keyframes brCtxLabelIn"):guard_at]
    assert "border-radius: 999px" not in anim_block


def test_switcher_default_animation_is_armed_only_on_api_success():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "static" / "app.js").read_text()
    # Arming happens inside the postDefaultLeague success branch, after
    # the d.ok check, so a failed call never animates.
    post_at = src.index("function postDefaultLeague")
    block = src[post_at:post_at + 1600]
    assert block.index("d.ok") < block.index("animateDefaultChange(")
    # The kebab action is the switcher entry point that keeps the menu
    # open for the result.
    assert "postDefaultLeague(isDef ? null : lg, { fromKebab: true })" in src
    # The render consumes the armed state exactly once.
    fill_at = src.index("function fillLeagueChromeMenu")
    fill_block = src[fill_at:fill_at + 1600]
    assert "pendingDefaultAnim = null" in fill_block
