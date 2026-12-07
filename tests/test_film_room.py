"""Film Room tests: scouting login gating, avenue scoping, grader
privacy, mark persistence with cross-game pooling, complete locking,
and grade math.

Builds a minimal Flask app with just the film-room blueprint (no app.py
import) and a dict-backed fake for dashboard_services.db.get_conn, so
the CRUD SQL paths run without a real Postgres.
"""
import pytest

pytest.importorskip("flask")

import datetime
import json
from contextlib import contextmanager

from flask import Flask
from werkzeug.security import generate_password_hash

from dashboard_services import film_room as fr
from dashboard_services import scouting_auth as sa
from routes.film_room_bp import film_room_bp


# ── Grade math (pure) ────────────────────────────────────────────────────────

def test_trait_grade_conversion():
    # mean +1 -> 5 + 2.5 = 7.5
    g = fr.trait_grade([1] * 25)
    assert g["plays_charted"] == 25 and g["grade"] == 7.5
    assert g["band"] == "NFL starter" and g["qualifying"] is True
    # mean -2 -> clamped to 0
    assert fr.trait_grade([-2] * 30)["grade"] == 0.0
    assert fr.trait_grade([-2] * 30)["band"] == "Liability"
    # mean +2 -> clamped to 10, elite band
    g = fr.trait_grade([2] * 25)
    assert g["grade"] == 10.0 and g["band"] == "Elite NFL level"
    # mean 0 -> 5.0 Backup
    g = fr.trait_grade([0] * 25)
    assert g["grade"] == 5.0 and g["band"] == "Backup"


def test_under_25_plays_no_grade():
    g = fr.trait_grade([2] * 24)
    assert g["grade"] is None and g["band"] is None
    assert g["qualifying"] is False
    assert g["status"] == "Not enough evidence"
    assert fr.trait_grade([])["status"] == "Not enough evidence"


def test_compute_grades_qualifying_film_grade():
    traits = fr.TRAITS["QB"]
    plays = []
    for i in range(25):
        plays.append({traits[0]: 2, traits[1]: 0})  # 10.0 and 5.0
    plays.append({traits[2]: 2})  # only 1 play: not qualifying
    out = fr.compute_grades("QB", plays)
    assert out["qualifying_count"] == 2
    assert out["trait_count"] == 6
    assert out["film_grade"] == 7.5
    by_name = {t["trait"]: t for t in out["traits"]}
    assert by_name[traits[2]]["grade"] is None
    assert by_name[traits[2]]["status"] == "Not enough evidence"
    # Closest-trait bookkeeping for the status line.
    assert out["closest_trait"] == traits[2]
    assert out["closest_remaining"] == 24
    # Blank / missing marks never count.
    out2 = fr.compute_grades("QB", [{traits[0]: None}, {}, {traits[0]: ""}])
    assert out2["film_grade"] is None and out2["qualifying_count"] == 0
    assert out2["closest_remaining"] is None


def test_traits_and_vocabularies_exact():
    assert fr.TRAITS["QB"] == [
        "Processing and reads", "Pocket movement and pressure response",
        "Accuracy and placement", "Decision-making", "Arm talent",
        "Playmaking and mobility"]
    assert fr.TRAITS["RB"] == [
        "Vision and decisions", "Burst and long speed",
        "Contact balance and finish", "Elusiveness", "Receiving",
        "Pass protection"]
    assert fr.TRAITS["WR"] == [
        "Release", "Route craft and separation", "Hands and contested catch",
        "Yards after catch", "Ball tracking and body control", "Blocking"]
    assert fr.TRAITS["TE"] == [
        "Inline blocking", "Route running and separation",
        "Hands and contested catch", "Yards after catch",
        "Versatility and alignment usage"]
    assert fr.SITUATIONS == [
        "Standard", "Play-action", "RPO", "Screen", "Deep shot",
        "Red zone", "Goal line", "Two-minute"]
    assert fr.FILM_SOURCES == [
        "Catapult Film Room", "Patreon film library", "Broadcast",
        "Every-play cutup", "Other"]
    assert fr.RESULTS_BY_POSITION["TE"] == fr.RESULTS_BY_POSITION["WR"]
    assert "Carry: 15+ yards" in fr.RESULTS_BY_POSITION["RB"]
    assert "Sack taken" in fr.RESULTS_BY_POSITION["QB"]


def test_validate_play_fields():
    clean = fr.validate_play_fields("WR", {
        "down": 2, "distance": "7", "situation": "Red zone",
        "play_result": "Target: caught", "notes": "x"})
    assert clean == {"down": 2, "distance": "7", "situation": "Red zone",
                     "play_result": "Target: caught", "notes": "x"}
    assert fr.validate_play_fields("QB", {"down": ""}) == {"down": None}
    assert fr.validate_play_fields("QB", {"distance": "Goal"}) == {
        "distance": "Goal"}
    with pytest.raises(ValueError):
        fr.validate_play_fields("WR", {"play_result": "Complete"})
    with pytest.raises(ValueError):
        fr.validate_play_fields("QB", {"situation": "Shotgun"})
    with pytest.raises(ValueError):
        fr.validate_play_fields("QB", {"down": 5})
    with pytest.raises(ValueError):
        fr.validate_play_fields("QB", {"distance": "31"})


# ── Scouting auth (pure) ─────────────────────────────────────────────────────

def test_scouting_auth_password_only(monkeypatch):
    # Password-only: exactly two passwords, two fixed identities, no
    # usernames anywhere. The second password's hash lives in the
    # film_graders store (wired here through the same fake DB).
    monkeypatch.setenv("ADMIN_PASSWORD", "admin-pw")
    monkeypatch.setenv("DATABASE_URL", "postgres://fake")
    st = {"second_pw_hash": generate_password_hash("pw-two")}

    @contextmanager
    def fake_get_conn(*a, **k):
        yield _Conn(st)

    monkeypatch.setattr(sa, "get_conn", fake_get_conn)
    sa._invalidate_password_cache()
    assert sa.owner_username() == "kaedon"
    assert sa.grader_username() == "grader"
    assert sa.all_graders() == ["kaedon", "grader"]
    # The admin password resolves as the owner, and only as the owner.
    assert sa.verify_password("admin-pw") == {
        "username": "kaedon", "role": "owner"}
    # The second password resolves as the grader, and only as the
    # grader — the admin password never signs in AS the grader.
    assert sa.verify_password("pw-two") == {
        "username": "grader", "role": "grader"}
    assert sa.verify_password("wrong") is None
    assert sa.verify_password("") is None
    # No second password set: the owner alone remains.
    st["second_pw_hash"] = None
    assert sa.all_graders() == ["kaedon"]
    assert sa.verify_password("pw-two") is None
    assert sa.verify_password("admin-pw")["role"] == "owner"
    # Fail closed when nothing is configured.
    monkeypatch.setenv("ADMIN_PASSWORD", "")
    assert sa.verify_password("admin-pw") is None
    assert sa.auth_configured() is False


# ── Dict-backed fake DB ──────────────────────────────────────────────────────

def _as_date(v):
    if isinstance(v, str) and v:
        return datetime.date.fromisoformat(v)
    return v


class _Cursor:
    def __init__(self, store):
        self.store = store
        self._rows = []
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)

    def _charting_by_id(self, cid):
        return next((c for c in self.store["chartings"].values()
                     if c["id"] == cid), None)

    def _player_by_id(self, pid):
        return next(p for p in self.store["players"].values()
                    if p["id"] == pid)

    def execute(self, sql, params=()):
        s = " ".join(sql.split())
        st = self.store
        self._rows = []
        self.rowcount = 0
        now = datetime.datetime.now(datetime.timezone.utc)
        if "FROM film_graders" in s:
            # The second password's single row (fixed grader identity).
            h = st.get("second_pw_hash")
            if s.startswith("SELECT") and h and params \
                    and params[0] == "grader":
                self._rows = [{"password_hash": h, "disabled": False}]
            elif s.startswith("INSERT INTO film_graders"):
                st["second_pw_hash"] = params[1]
                self.rowcount = 1
            elif s.startswith("DELETE FROM film_graders"):
                self.rowcount = 1 if st.get("second_pw_hash") else 0
                st["second_pw_hash"] = None
        elif "FROM rookie_prospects" in s and "ILIKE" in s:
            q = params[0].strip("%").lower()
            self._rows = [r for r in st["live"] if q in r["name"].lower()]
        elif "FROM prospect_class_archive" in s and "ILIKE" in s:
            q = params[0].strip("%").lower()
            self._rows = [r for r in st["archive"]
                          if q in r["player_name"].lower()]
        elif "FROM prospect_class_archive WHERE id" in s:
            self._rows = [r for r in st["archive"] if r["id"] == params[0]]
        elif "FROM rookie_prospects WHERE player_id" in s:
            self._rows = [r for r in st["live"] if r["player_id"] == params[0]]
        elif s.startswith("SELECT DISTINCT school FROM rookie_prospects"):
            self._rows = [{"school": r["school"]} for r in st["live"]]
        elif s.startswith("SELECT DISTINCT school FROM prospect_class_archive"):
            self._rows = [{"school": r["school"]} for r in st["archive"]]
        elif "FROM rookie_prospect_source_data" in s:
            self._rows = [dict(r) for r in
                          st["source_data"].get(params[0], [])]
        elif "FROM cfbd_response_cache" in s:
            self._rows = [{"response": r} for r in st["cfbd"]]
        elif s.startswith("INSERT INTO film_players"):
            ref = params[0]
            if ref not in st["players"]:
                st["players"][ref] = {
                    "id": st["next_id"](), "player_ref": ref,
                    "prospect_player_id": params[1], "archive_id": params[2],
                    "sleeper_id": params[3], "player_name": params[4],
                    "record_position": params[5], "school": params[6],
                    "draft_class_year": params[7]}
            self._rows = [{"id": st["players"][ref]["id"]}]
            self.rowcount = 1
        elif s.startswith("INSERT INTO film_chartings"):
            key = (params[0], params[1], params[2])
            if key not in st["chartings"]:
                st["chartings"][key] = {
                    "id": st["next_id"](), "film_player_id": params[0],
                    "charted_position": params[1], "grader": params[2]}
                self._rows = [{"id": st["chartings"][key]["id"]}]
            self.rowcount = 1
        elif s.startswith("SELECT id, charted_position FROM film_chartings"):
            row = st["chartings"].get((params[0], params[1], params[2]))
            self._rows = [dict(row)] if row else []
        elif s.startswith("SELECT id FROM film_chartings WHERE"):
            row = st["chartings"].get((params[0], params[1], params[2]))
            self._rows = [{"id": row["id"]}] if row else []
        elif s.startswith("SELECT c.id FROM film_chartings c"):
            self._rows = [{"id": c["id"]} for c in st["chartings"].values()
                          if c["grader"] == params[0]]
        elif "FROM film_chartings c" in s and "JOIN film_players" in s \
                and "WHERE c.grader" in s:
            out = []
            for c in st["chartings"].values():
                if c["grader"] != params[0]:
                    continue
                p = self._player_by_id(c["film_player_id"])
                out.append({
                    "charting_id": c["id"],
                    "charted_position": c["charted_position"],
                    "grader": c["grader"],
                    "film_player_id": p["id"], "player_ref": p["player_ref"],
                    "player_name": p["player_name"],
                    "record_position": p["record_position"],
                    "school": p["school"],
                    "draft_class_year": p["draft_class_year"],
                    "sleeper_id": p["sleeper_id"]})
            self._rows = out
        elif s.startswith("SELECT id, film_player_id, charted_position, "
                          "grader FROM film_chartings"):
            ids = set(params[0])
            self._rows = [dict(c) for c in st["chartings"].values()
                          if c["film_player_id"] in ids]
        elif s.startswith("SELECT id FROM film_players WHERE player_ref"):
            player = next((p for p in st["players"].values()
                           if p["player_ref"] == params[0]), None)
            self._rows = [{"id": player["id"]}] if player else []
        elif "FROM film_chartings c" in s and "JOIN film_players" in s:
            ch = self._charting_by_id(params[0])
            if ch:
                p = self._player_by_id(ch["film_player_id"])
                self._rows = [{
                    "charting_id": ch["id"],
                    "charted_position": ch["charted_position"],
                    "grader": ch["grader"],
                    "film_player_id": p["id"], "player_ref": p["player_ref"],
                    "player_name": p["player_name"],
                    "record_position": p["record_position"],
                    "school": p["school"],
                    "draft_class_year": p["draft_class_year"],
                    "sleeper_id": p["sleeper_id"]}]
        elif s.startswith("SELECT id, opponent, game_date"):
            cid = params[0]
            self._rows = [dict(g) for g in st["games"].values()
                          if g["charting_id"] == cid]
        elif s.startswith("SELECT id, game_id, play_number") \
                and "ANY" in s:
            gids = set(params[0])
            self._rows = [dict(p) for p in sorted(
                (p for p in st["plays"].values() if p["game_id"] in gids),
                key=lambda p: p["play_number"])]
        elif s.startswith("SELECT id, play_number, down, distance"):
            gid = params[0]
            self._rows = [dict(p) for p in sorted(
                (p for p in st["plays"].values() if p["game_id"] == gid),
                key=lambda p: p["play_number"])]
        elif s.startswith("SELECT g.charting_id AS charting_id, pl.marks"):
            cids = set(params[0])
            gid_to_cid = {g["id"]: g["charting_id"]
                          for g in st["games"].values()}
            self._rows = [
                {"charting_id": gid_to_cid[p["game_id"]],
                 "marks": dict(p["marks"])}
                for p in st["plays"].values()
                if gid_to_cid.get(p["game_id"]) in cids]
        elif s.startswith("SELECT charting_id, COUNT(*) AS n"):
            out = []
            for cid in params[0]:
                games = [g for g in st["games"].values()
                         if g["charting_id"] == cid]
                if games:
                    out.append({"charting_id": cid, "n": len(games),
                                "done": sum(1 for g in games
                                            if g["is_complete"])})
            self._rows = out
        elif s.startswith("SELECT pl.marks FROM film_plays pl"):
            cid = params[0]
            gids = [g["id"] for g in st["games"].values()
                    if g["charting_id"] == cid]
            self._rows = [{"marks": dict(p["marks"])}
                          for p in st["plays"].values()
                          if p["game_id"] in gids]
        elif "SUM(CASE WHEN is_complete" in s:
            cid = params[0]
            games = [g for g in st["games"].values()
                     if g["charting_id"] == cid]
            self._rows = [{"n": len(games),
                           "done": sum(1 for g in games if g["is_complete"])}]
        elif s.startswith("SELECT COUNT(*) AS n FROM film_games"):
            cid = params[0]
            self._rows = [{"n": sum(1 for g in st["games"].values()
                                    if g["charting_id"] == cid)}]
        elif s.startswith("SELECT g.id, g.charting_id"):
            game = st["games"].get(params[0])
            if game:
                ch = self._charting_by_id(game["charting_id"])
                self._rows = [{"id": game["id"],
                               "charting_id": game["charting_id"],
                               "is_complete": game["is_complete"],
                               "grader": ch["grader"],
                               "charted_position": ch["charted_position"]}]
        elif s.startswith("SELECT pl.id, pl.game_id"):
            play = st["plays"].get(params[0])
            if play:
                game = st["games"][play["game_id"]]
                ch = self._charting_by_id(game["charting_id"])
                self._rows = [{"id": play["id"], "game_id": play["game_id"],
                               "is_complete": game["is_complete"],
                               "grader": ch["grader"],
                               "charted_position": ch["charted_position"]}]
        elif s.startswith("INSERT INTO film_games"):
            gid = st["next_id"]()
            st["games"][gid] = {
                "id": gid, "charting_id": params[0], "opponent": params[1],
                "game_date": _as_date(params[2]), "film_source": params[3],
                "is_complete": False, "updated_at": now}
            self._rows = [{"id": gid}]
            self.rowcount = 1
        elif "SET is_complete" in s:
            game = st["games"].get(params[1])
            if game:
                game["is_complete"] = params[0]
                game["updated_at"] = now
                self._rows = [{"updated_at": now}]
                self.rowcount = 1
        elif s.startswith("UPDATE film_chartings SET updated_at"):
            self.rowcount = 1
        elif s.startswith("UPDATE film_games SET updated_at"):
            game = st["games"].get(params[0])
            if game:
                game["updated_at"] = now
                self.rowcount = 1
        elif s.startswith("UPDATE film_games"):
            game = st["games"].get(params[-1])
            if not game:
                self.rowcount = 0
                return
            cols = [c.split("=")[0].strip() for c in
                    s.split("SET", 1)[1].split("WHERE")[0].split(",")]
            for col, val in zip(cols, params[:-1]):
                if col == "updated_at":
                    continue
                game[col] = _as_date(val) if col == "game_date" else val
            game["updated_at"] = now
            self.rowcount = 1
        elif s.startswith("DELETE FROM film_games"):
            gid = params[0]
            if st["games"].pop(gid, None):
                for pid in [p["id"] for p in st["plays"].values()
                            if p["game_id"] == gid]:
                    st["plays"].pop(pid, None)
                self.rowcount = 1
        elif "COALESCE(MAX(play_number)" in s:
            nums = [p["play_number"] for p in st["plays"].values()
                    if p["game_id"] == params[0]]
            self._rows = [{"n": (max(nums) + 1) if nums else 1}]
        elif s.startswith("INSERT INTO film_plays"):
            pid = st["next_id"]()
            st["plays"][pid] = {
                "id": pid, "game_id": params[0], "play_number": params[1],
                "down": None, "distance": "", "situation": "Standard",
                "play_result": "", "marks": {}, "notes": ""}
            self._rows = [{"id": pid}]
            self.rowcount = 1
        elif s.startswith("UPDATE film_plays"):
            pid = params[-1]
            play = st["plays"].get(pid)
            if not play:
                self.rowcount = 0
                return
            cols = [c.split("=")[0].strip() for c in
                    s.split("SET", 1)[1].split("WHERE")[0].split(",")]
            for col, val in zip(cols, params[:-1]):
                if col == "updated_at":
                    continue
                play[col] = json.loads(val) if col == "marks" else val
            self.rowcount = 1
        elif s.startswith("SELECT id, game_id, play_number"):
            play = st["plays"].get(params[0])
            self._rows = [dict(play)] if play else []
        elif s.startswith("DELETE FROM film_plays"):
            self.rowcount = 1 if st["plays"].pop(params[0], None) else 0
        else:  # pragma: no cover
            raise AssertionError(f"fake DB: unhandled SQL: {s}")


class _Conn:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def cursor(self):
        return _Cursor(self.store)


@pytest.fixture()
def store(monkeypatch):
    counter = {"n": 100}

    def next_id():
        counter["n"] += 1
        return counter["n"]

    st = {
        "live": [{"player_id": "p1", "name": "Test Quarterback",
                  "position": "QB", "school": "State U",
                  "draft_class_year": 2027, "sleeper_id": None}],
        "archive": [{"id": 7, "player_name": "Old Prospect",
                     "position": "WR", "school": "Old U",
                     "draft_class_year": 2020, "sleeper_id": None}],
        "players": {}, "chartings": {}, "games": {}, "plays": {},
        "cfbd": [], "source_data": {},
        "next_id": next_id,
    }

    @contextmanager
    def fake_get_conn(*a, **k):
        yield _Conn(st)

    monkeypatch.setattr(fr, "get_conn", fake_get_conn)
    return st


@pytest.fixture()
def users(monkeypatch):
    # Password-only: the owner's password is ADMIN_PASSWORD; the
    # second password ("pw-two") is a hash in the film_graders store,
    # wired into scouting_auth through the same fake DB classes.
    monkeypatch.setenv("ADMIN_PASSWORD", "admin-pw")
    monkeypatch.setenv("DATABASE_URL", "postgres://fake")
    pw_store = {"second_pw_hash": generate_password_hash("pw-two")}

    @contextmanager
    def fake_get_conn(*a, **k):
        yield _Conn(pw_store)

    monkeypatch.setattr(sa, "get_conn", fake_get_conn)
    sa._invalidate_password_cache()
    return pw_store


@pytest.fixture()
def app(store, users):
    # extensions.limiter is a process-wide singleton whose limit()
    # decorator enforces through the singleton itself once any app in
    # the process initializes it (the real app does, via conftest).
    # Two rules keep this fixture from poisoning the suite:
    #   * init_app with DEFAULT config only — setting
    #     RATELIMIT_ENABLED=False here flips the singleton's enabled
    #     flag for every later test (init_app setdefaults it).
    #   * limiter.reset() per test, so this file's many login POSTs
    #     start from a fresh bucket instead of tripping the login
    #     route's 10/minute cap partway through the file.
    from extensions import limiter
    flask_app = Flask(__name__)
    flask_app.secret_key = "test-secret"
    limiter.init_app(flask_app)
    limiter.reset()
    flask_app.register_blueprint(film_room_bp)
    return flask_app


def _login(app, password):
    client = app.test_client()
    resp = client.post("/admin/scouting/login",
                       data={"password": password})
    assert resp.status_code == 302, resp.status_code
    return client


# ── Gating + avenue scoping ──────────────────────────────────────────────────

def test_anonymous_denied(app):
    client = app.test_client()
    resp = client.get("/admin/scouting")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/admin/scouting/login")
    for path in ("/api/film-room/players", "/api/film-room/search?q=te",
                 "/api/film-room/export.csv",
                 "/api/film-room/schedule?player_ref=p1"):
        assert client.get(path).status_code == 403
    assert client.post("/api/film-room/chartings",
                       json={"player_ref": "p1"}).status_code == 403
    # A site admin session alone does NOT open the scouting gate.
    with client.session_transaction() as sess:
        sess["is_admin"] = True
    assert client.get("/api/film-room/players").status_code == 403


def test_unconfigured_fails_closed(app, monkeypatch):
    # Nothing configured at all: no admin password (the owner's
    # credential) and no second password reachable (no database).
    monkeypatch.setenv("ADMIN_PASSWORD", "")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    client = app.test_client()
    assert client.get("/api/film-room/players").status_code == 503
    resp = client.post("/admin/scouting/login",
                       data={"password": "admin-pw"})
    assert resp.status_code == 200  # login page with generic error
    assert client.get("/api/film-room/players").status_code == 503


def test_login_wrong_password(app):
    client = app.test_client()
    # The login form takes a password only — no username field.
    body = client.get("/admin/scouting/login").get_data(as_text=True)
    assert 'name="password"' in body and 'name="username"' not in body
    resp = client.post("/admin/scouting/login",
                       data={"password": "nope"})
    assert resp.status_code == 200
    assert b"Incorrect password" in resp.data
    assert client.get("/api/film-room/players").status_code == 403
    # A username field, if one is submitted anyway, changes nothing:
    # only the password is read.
    resp = client.post("/admin/scouting/login",
                       data={"username": "kaedon", "password": "nope"})
    assert resp.status_code == 200
    assert b"Incorrect password" in resp.data
    assert client.get("/api/film-room/players").status_code == 403


def test_avenue_scoping_in_portal_header(app):
    owner = _login(app, "admin-pw")
    body = owner.get("/admin/scouting").get_data(as_text=True)
    assert "/admin/analytics" in body  # owner sees both avenues
    grader = _login(app, "pw-two")
    body2 = grader.get("/admin/scouting").get_data(as_text=True)
    assert "Prospect Scouting" in body2
    assert "/admin/analytics" not in body2  # avenue does not exist


def test_scouting_page_has_no_site_dock(app):
    # The admin portal is its own shell: the main site's bottom dock
    # (.br-tabbar) never renders on the scouting page, and with no
    # dock there is no .has-tabbar wrapper reserving dock space at
    # the bottom either. Both roles get the dock-free page.
    for password in ("admin-pw", "pw-two"):
        client = _login(app, password)
        body = client.get("/admin/scouting").get_data(as_text=True)
        # Element markup, not the bare string: the inlined critical
        # CSS carries .br-tabbar rules even when no dock renders.
        assert "class='br-tabbar'" not in body
        assert "id='brMoreSheet'" not in body
        assert "class='has-tabbar'" not in body


def test_owner_signs_in_with_admin_password_alone(app, monkeypatch):
    # No second password set at all: Kaedon's current (admin)
    # password still signs him into scouting, as the owner.
    monkeypatch.delenv("DATABASE_URL", raising=False)
    client = _login(app, "admin-pw")
    assert client.get("/admin/scouting").status_code == 200
    assert client.get("/api/film-room/players").status_code == 200


def _add_analytics_stub(app):
    """A stand-in for /admin/analytics behind the real is_admin()
    gate, exactly as routes/internal_bp.py wires the real page."""
    from flask import redirect

    from dashboard_services.admin_auth import is_admin as _is_admin

    @app.route("/admin/analytics")
    def _analytics_stub():
        if not _is_admin():
            return redirect("/admin/login")
        return "analytics"


def test_analytics_gate_follows_scouting_identity(app):
    _add_analytics_stub(app)
    # The grader's password opens scouting only: Analytics denies the
    # session, as if the avenue did not exist for them.
    grader = _login(app, "pw-two")
    resp = grader.get("/admin/analytics")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/admin/login")
    # The owner's admin password opens BOTH avenues from the scouting
    # sign-in: the same session carries the admin mark.
    owner = _login(app, "admin-pw")
    assert owner.get("/admin/analytics").status_code == 200


def test_login_landings_owner_to_hub_grader_straight_to_scouting(app):
    # The owner's sign-in lands on the portal hub (both avenues); the
    # second password goes straight to Prospect Scouting.
    client = app.test_client()
    resp = client.post("/admin/scouting/login",
                       data={"password": "admin-pw"})
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/admin")
    client2 = app.test_client()
    resp = client2.post("/admin/scouting/login",
                        data={"password": "pw-two"})
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/admin/scouting")


def test_grader_login_drops_any_admin_mark(app):
    _add_analytics_stub(app)
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["is_admin"] = True
    assert client.get("/admin/analytics").status_code == 200
    # Signing in as the grader re-identifies the session: scouting
    # only, the admin mark is gone, Analytics denies it.
    resp = client.post("/admin/scouting/login",
                       data={"password": "pw-two"})
    assert resp.status_code == 302
    resp = client.get("/admin/analytics")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/admin/login")
    assert client.get("/api/film-room/players").status_code == 200


# ── Persistence, pooling, locking ────────────────────────────────────────────

def _chart(client, plays_per_game, mark=1):
    """Chart the test QB: returns (charting_id, [game_ids])."""
    charting = client.post(
        "/api/film-room/chartings", json={"player_ref": "p1"}).get_json()
    cid = charting["charting"]["charting_id"]
    trait = fr.TRAITS["QB"][0]
    game_ids = []
    for n in plays_per_game:
        game = client.post(f"/api/film-room/chartings/{cid}/games", json={
            "opponent": "Rival U", "game_date": "2026-09-05",
            "film_source": "Broadcast"}).get_json()["game"]
        game_ids.append(game["id"])
        # A new game arrives with one blank row already in the grid;
        # the first charted play fills that starter row (as a scout
        # would), the rest are appended.
        starter = (game.get("plays") or [None])[0]
        for i in range(n):
            if i == 0 and starter:
                play = starter
            else:
                play = client.post(
                    f"/api/film-room/games/{game['id']}/plays",
                    json={}).get_json()["play"]
            resp = client.patch(f"/api/film-room/plays/{play['id']}", json={
                "down": 2, "distance": "7", "situation": "Play-action",
                "play_result": "Complete", "marks": {trait: mark},
                "notes": "quick read"})
            assert resp.status_code == 200
    return cid, game_ids


def test_marks_persist_pool_and_reload(app, store):
    client = _login(app, "admin-pw")
    results = client.get("/api/film-room/search?q=test").get_json()["results"]
    assert results and results[0]["player_ref"] == "p1"

    cid, _ = _chart(client, [13, 12])  # 25 plays pooled across two games
    detail = client.get(f"/api/film-room/chartings/{cid}").get_json()
    detail = detail["charting"]
    assert detail["plays_charted"] == 25
    assert detail["games_charted"] == 2
    saved_play = detail["games"][0]["plays"][0]
    trait = fr.TRAITS["QB"][0]
    assert saved_play["marks"] == {trait: 1}
    assert saved_play["down"] == 2 and saved_play["distance"] == "7"
    assert saved_play["situation"] == "Play-action"
    assert saved_play["play_result"] == "Complete"
    grades = {t["trait"]: t for t in detail["grades"]["traits"]}
    # Neither game alone reaches 25; pooled they qualify at mean +1.
    assert grades[trait]["grade"] == 7.5
    assert detail["grades"]["film_grade"] == 7.5

    index = client.get("/api/film-room/players").get_json()["players"]
    assert index[0]["film_grade"] == 7.5 and index[0]["plays_charted"] == 25
    assert index[0]["my_status"] == "In progress"
    assert index[0]["other_status"] == "Not started"
    csv_text = client.get("/api/film-room/export.csv").get_data(as_text=True)
    assert "Test Quarterback" in csv_text and "7.5" in csv_text

    # Out-of-vocabulary selectable values are refused.
    play_id = detail["games"][0]["plays"][0]["id"]
    resp = client.patch(f"/api/film-room/plays/{play_id}",
                        json={"play_result": "Target: caught"})
    assert resp.status_code == 400  # WR result on a QB charting


def test_complete_locks_server_side_and_never_changes_grades(app, store):
    client = _login(app, "admin-pw")
    cid, game_ids = _chart(client, [25])
    gid = game_ids[0]
    before = client.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    assert before["grades"]["film_grade"] == 7.5
    play_id = before["games"][0]["plays"][0]["id"]

    resp = client.post(f"/api/film-room/games/{gid}/complete", json={})
    assert resp.status_code == 200
    assert resp.get_json()["game"]["is_complete"] is True

    # Locked: no play edits, no new plays, no metadata edits, no deletes.
    assert client.patch(f"/api/film-room/plays/{play_id}",
                        json={"notes": "x"}).status_code == 409
    assert client.post(f"/api/film-room/games/{gid}/plays",
                       json={}).status_code == 409
    assert client.patch(f"/api/film-room/games/{gid}",
                        json={"opponent": "Other"}).status_code == 409
    assert client.delete(
        f"/api/film-room/plays/{play_id}").status_code == 409

    after = client.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    assert after["grades"] == before["grades"]  # completion changes nothing
    assert after["games"][0]["is_complete"] is True
    assert after["games"][0]["last_edited"]

    # Reopen restores editing.
    assert client.post(f"/api/film-room/games/{gid}/reopen",
                       json={}).status_code == 200
    assert client.patch(f"/api/film-room/plays/{play_id}",
                        json={"notes": "again"}).status_code == 200


# ── Cross-grader privacy + Compare unlock ────────────────────────────────────

def test_graders_are_private_and_compare_unlocks(app, store):
    kaedon = _login(app, "admin-pw")
    cid_k, games_k = _chart(kaedon, [25], mark=1)   # film grade 7.5
    grader2 = _login(app, "pw-two")

    # Grader 2 cannot see or touch Kaedon's charting at all.
    assert grader2.get(f"/api/film-room/chartings/{cid_k}").status_code == 404
    assert grader2.get("/api/film-room/players").get_json()["players"] == []
    gid_k = games_k[0]
    assert grader2.post(f"/api/film-room/games/{gid_k}/plays",
                        json={}).status_code == 404

    # Kaedon sees grader 2 only as a status word; Compare stays locked.
    detail = kaedon.get(
        f"/api/film-room/chartings/{cid_k}").get_json()["charting"]
    assert detail["other_grader"] == "grader"
    assert detail["other_status"] == "Not started"
    assert detail["compare"] is None

    # Grader 2 charts the same player independently (different marks).
    cid_g, games_g = _chart(grader2, [25], mark=2)  # film grade 10.0
    assert cid_g != cid_k
    detail_g = grader2.get(
        f"/api/film-room/chartings/{cid_g}").get_json()["charting"]
    assert detail_g["grades"]["film_grade"] == 10.0
    assert detail_g["compare"] is None  # neither side complete yet

    # Both complete every game -> Compare unlocks on both sides.
    kaedon.post(f"/api/film-room/games/{gid_k}/complete", json={})
    grader2.post(f"/api/film-room/games/{games_g[0]}/complete", json={})
    detail = kaedon.get(
        f"/api/film-room/chartings/{cid_k}").get_json()["charting"]
    assert detail["other_status"] == "Complete"
    cmp_ = detail["compare"]
    assert cmp_ is not None and cmp_["other_grader"] == "grader"
    assert cmp_["my_film_grade"] == 7.5
    assert cmp_["their_film_grade"] == 10.0
    assert cmp_["film_delta"] == -2.5
    trait0 = fr.TRAITS["QB"][0]
    row = next(r for r in cmp_["traits"] if r["trait"] == trait0)
    assert row["mine"] == 7.5 and row["theirs"] == 10.0
    assert row["delta"] == -2.5
    # Grader 2's CSV carries only their own grades.
    csv_g = grader2.get("/api/film-room/export.csv").get_data(as_text=True)
    assert "10.0" in csv_g and "7.5" not in csv_g


def test_create_response_carries_other_status(app, store):
    kaedon = _login(app, "admin-pw")
    _chart(kaedon, [3])  # started, not complete
    grader2 = _login(app, "pw-two")
    created = grader2.post(
        "/api/film-room/chartings",
        json={"player_ref": "p1"}).get_json()["charting"]
    assert created["other_grader"] == "kaedon"
    assert created["other_status"] == "In progress"
    assert created["compare"] is None


# ── Schedule endpoint: cached CFBD games, else team fallback ─────────────────

def test_schedule_from_cfbd_cache_and_fallback(app, store):
    client = _login(app, "admin-pw")
    sched = client.get(
        "/api/film-room/schedule?player_ref=p1").get_json()["schedule"]
    assert sched["games"] == []  # nothing cached yet
    assert "State U" in sched["teams"] and "Old U" in sched["teams"]

    store["cfbd"] = [[
        {"home_team": "State U", "away_team": "Rival U",
         "start_date": "2026-09-05T12:00:00.000Z", "season": 2026},
        {"home_team": "Other U", "away_team": "State U",
         "start_date": "2026-09-12T12:00:00.000Z", "season": 2026},
        {"home_team": "State U", "away_team": "Rival U",
         "start_date": "2025-09-06T12:00:00.000Z", "season": 2025},
    ]]
    sched = client.get(
        "/api/film-room/schedule?player_ref=p1").get_json()["schedule"]
    # 2027 class -> 2026 season only; both directions resolved.
    assert [(g["opponent"], g["game_date"]) for g in sched["games"]] == [
        ("Rival U", "2026-09-05"), ("Other U", "2026-09-12")]


def test_school_key_established_mappings():
    # The record-spelling / CFBD-spelling pairs the site's alias
    # standard (recruiting_matcher.school_key) bridges; the schedule
    # matcher must land both sides on the same key.
    pairs = [
        ("Mississippi", "Ole Miss"), ("Louisiana State", "LSU"),
        ("Southern California", "USC"), ("Texas Christian", "TCU"),
        ("Central Florida", "UCF"), ("Brigham Young", "BYU"),
        ("Massachusetts", "UMass"), ("Connecticut", "UConn"),
        ("Pittsburgh", "Pitt"), ("North Carolina State", "NC State"),
        ("Miami (FL)", "Miami"),
        ("UL Monroe", "Louisiana Monroe"),
        ("Southern Mississippi", "Southern Miss"),
        ("Florida International", "FIU"), ("Nevada-Las Vegas", "UNLV"),
        ("Texas-El Paso", "UTEP"), ("Texas-San Antonio", "UTSA"),
        ("Alabama-Birmingham", "UAB"), ("Southern Methodist", "SMU"),
        ("Louisiana-Lafayette", "Louisiana"),
        ("Middle Tennessee State", "Middle Tennessee"),
    ]
    for record_name, cfbd_name in pairs:
        assert fr._school_key(record_name) == fr._school_key(cfbd_name), \
            (record_name, cfbd_name)
    # Near names stay distinct: Mississippi State is not Ole Miss,
    # and Miami (Ohio) is not Miami.
    assert fr._school_key("Mississippi") != fr._school_key(
        "Mississippi State")
    assert fr._school_key("Miami (OH)") != fr._school_key("Miami")
    # The spaced key alone splits the pilot seed's "N.C. State" into
    # "n c state"; the squash bridge is what joins it to "NC State".
    assert fr._school_key("N.C. State") != fr._school_key("NC State")
    assert fr._school_squash("N.C. State") == fr._school_squash("NC State")


def _season_row(season, team, source="cfbd", **stats):
    row = {"season": season, "team": team, "source": source,
           "pass_yards": 0, "rush_yards": 0, "receiving_yards": 0,
           "receptions": 0, "rush_attempts": 0, "pass_attempts": 0}
    row.update(stats)
    return row


def test_schedule_reads_real_seasons_and_resolves_ole_miss(app, store):
    # Jaxson Dart as the archive carries him: record school is the
    # transfer history "Mississippi; USC" (class 2025). His stored
    # season lines name the team he actually played for each season,
    # in CFBD's spelling.
    store["archive"].append({
        "id": 42, "player_name": "Jaxson Dart", "position": "QB",
        "school": "Mississippi; USC", "draft_class_year": 2025,
        "sleeper_id": None})
    store["source_data"]["ROOKIE_2025_JAXSON_DART"] = [
        _season_row(2020, "Ole Miss", source="rookie_eval",
                    pass_yards=500),  # eval artifact: not a season
        _season_row(2021, "USC", pass_yards=1353, pass_attempts=189),
        _season_row(2022, "Ole Miss", pass_yards=2974, pass_attempts=362),
        _season_row(2023, "Ole Miss", pass_yards=3364, pass_attempts=358),
        _season_row(2024, "Ole Miss", pass_yards=4279, pass_attempts=398),
        _season_row(2025, "Ole Miss"),  # placeholder: no counting stats
    ]
    store["cfbd"] = [[
        {"home_team": "USC", "away_team": "UCLA",
         "start_date": "2021-11-20T20:00:00.000Z", "season": 2021},
        {"home_team": "Alabama", "away_team": "Ole Miss",
         "start_date": "2023-09-23T19:30:00.000Z", "season": 2023},
        {"home_team": "Ole Miss", "away_team": "Georgia Southern",
         "start_date": "2024-09-21T23:45:00.000Z", "season": 2024},
        {"home_team": "LSU", "away_team": "Ole Miss",
         "start_date": "2024-10-12T23:30:00.000Z", "season": 2024},
        {"home_team": "Ole Miss", "away_team": "Georgia",
         "start_date": "2024-11-09T20:30:00.000Z", "season": 2024},
        {"home_team": "Mississippi State", "away_team": "Ole Miss",
         "start_date": "2024-11-29T20:30:00.000Z", "season": 2024},
        # Decoys: a Mississippi State game Ole Miss is not in, an
        # Egg Bowl under the record's spelling in an eval-only
        # season, and a 2025 game in his placeholder season.
        {"home_team": "Mississippi State", "away_team": "Georgia",
         "start_date": "2024-10-12T20:15:00.000Z", "season": 2024},
        {"home_team": "Mississippi", "away_team": "Alabama",
         "start_date": "2020-10-10T23:00:00.000Z", "season": 2020},
        {"home_team": "Ole Miss", "away_team": "LSU",
         "start_date": "2025-09-27T23:30:00.000Z", "season": 2025},
    ]]
    client = _login(app, "admin-pw")
    sched = client.get(
        "/api/film-room/schedule?player_ref=ARCHIVE_42"
    ).get_json()["schedule"]
    assert sched["school"] == "Mississippi"
    assert sched["seasons"] == [2021, 2022, 2023, 2024]
    # Before the fix this list was empty (exact-name matching found
    # no "Mississippi" in the payloads) and the form fell back to
    # the full team list with a pre-filled wrong date.
    assert [(g["opponent"], g["game_date"], g["season"], g["home"])
            for g in sched["games"]] == [
        ("UCLA", "2021-11-20", 2021, True),
        ("Alabama", "2023-09-23", 2023, False),
        ("Georgia Southern", "2024-09-21", 2024, True),
        ("LSU", "2024-10-12", 2024, False),
        ("Georgia", "2024-11-09", 2024, True),
        ("Mississippi State", "2024-11-29", 2024, False),
    ]


def test_new_game_starts_with_one_blank_play(app, store):
    client = _login(app, "admin-pw")
    cid = client.post("/api/film-room/chartings",
                      json={"player_ref": "p1"}
                      ).get_json()["charting"]["charting_id"]
    game = client.post(f"/api/film-room/chartings/{cid}/games", json={
        "opponent": "Rival U", "game_date": "2026-09-05",
        "film_source": "Broadcast"}).get_json()["game"]
    # The grid opens ready to chart: one blank row, no extra tap.
    assert len(game["plays"]) == 1
    starter = game["plays"][0]
    assert starter["play_number"] == 1 and starter["marks"] == {}
    assert starter["situation"] == "Standard"
    detail = client.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    assert detail["plays_charted"] == 1
    assert len(detail["games"][0]["plays"]) == 1
    # Add row still appends beneath it as play 2.
    play = client.post(f"/api/film-room/games/{game['id']}/plays",
                       json={}).get_json()["play"]
    assert play["play_number"] == 2


def test_page_renders_and_rubric_sheet(app):
    client = _login(app, "admin-pw")
    resp = client.get("/admin/scouting")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "Prospect Scouting" in body
    assert "frIndexBody" in body and "frGameGrid" in body
    # Games card organization: chips + one Add game button; the form
    # lives in a hidden section below the button, not wedged between
    # the chips and the selected game.
    assert 'id="frShowAddGame"' in body
    assert 'class="fr-add-game-section" id="frAddGameSection" hidden' in body
    assert "frToggleAddGame" in body
    # Add row renders under the grid (its own bar), not in the game
    # bar's action cluster.
    assert "fr-add-row-bar" in body
    bar = body.split('class="fr-gb-actions"', 1)[1].split("</span>", 1)[0]
    assert "frAddRow" not in bar and "frDelGame" in bar
    # Rubric sheet carries the document's anchor content.
    assert "Joe Burrow" in body and "Christian McCaffrey" in body
    assert "Recorded for context only" in body or \
        "recorded for context only" in body


def test_rubric_matches_traits():
    from dashboard_services.film_rubric import RUBRIC
    assert set(RUBRIC) == set(fr.TRAITS)
    for pos, traits in fr.TRAITS.items():
        assert list(RUBRIC[pos]) == traits
        for trait in traits:
            entry = RUBRIC[pos][trait]
            assert entry["description"] and entry["anchors"]
            assert list(entry["marks"]) == ["+2", "+1", "0", "-1", "-2"]
            assert all(entry["marks"].values())


# ── Opening a player is not scouting them ──────────────────────────


def test_preview_creates_nothing(app, store):
    client = _login(app, "admin-pw")
    resp = client.get("/api/film-room/charting?player_ref=p1")
    assert resp.status_code == 200
    charting = resp.get_json()["charting"]
    assert charting["charting_id"] is None
    assert charting["games"] == [] and charting["games_charted"] == 0
    assert charting["player_name"] == "Test Quarterback"
    assert charting["grades"]["film_grade"] is None
    # Nothing was written: no film player, no charting, and the hub
    # list stays empty.
    assert store["players"] == {} and store["chartings"] == {}
    assert client.get("/api/film-room/players").get_json()["players"] == []


def test_preview_of_existing_charting_returns_the_real_one(app, store):
    client = _login(app, "admin-pw")
    created = client.post("/api/film-room/chartings",
                          json={"player_ref": "p1"})
    cid = created.get_json()["charting"]["charting_id"]
    game = client.post(f"/api/film-room/chartings/{cid}/games", json={
        "opponent": "Rival U", "game_date": "2026-09-05",
        "film_source": "Broadcast"})
    assert game.status_code == 201
    resp = client.get("/api/film-room/charting?player_ref=p1")
    charting = resp.get_json()["charting"]
    assert charting["charting_id"] == cid
    assert charting["games_charted"] == 1


def test_charting_without_a_game_is_not_on_the_scouted_list(app, store):
    client = _login(app, "admin-pw")
    # The ensure POST alone (no game yet) must not list the player:
    # a charting record with zero games is an opened player.
    resp = client.post("/api/film-room/chartings",
                       json={"player_ref": "p1"})
    assert resp.status_code == 201
    assert client.get("/api/film-room/players").get_json()["players"] == []
    # The first game is the first real work; then the player lists.
    cid = resp.get_json()["charting"]["charting_id"]
    game = client.post(f"/api/film-room/chartings/{cid}/games", json={
        "opponent": "Rival U", "game_date": "2026-09-05",
        "film_source": "Broadcast"})
    assert game.status_code == 201
    players = client.get("/api/film-room/players").get_json()["players"]
    assert [p["name"] for p in players] == ["Test Quarterback"]
