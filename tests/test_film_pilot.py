"""Blind Pilot tests: the seeded set (51 players, no alternates),
serve-time resolution, the server-side charting gate while the pilot
is active, owner-only complete/reopen, and cross-grader status words.

The fake DB seeds film_pilot_players by parsing migration 076 itself,
so the count checks run against the shipped seed, and builds the
archive store from those same identities (plus a non-pilot archive
player and a live 2027 player) so resolution is exercised for real.
"""
import pytest

pytest.importorskip("flask")

import datetime
import json
import re
from contextlib import contextmanager
from pathlib import Path

from flask import Flask
from werkzeug.security import generate_password_hash

from dashboard_services import film_room as fr
from routes.film_room_bp import film_room_bp

MIGRATION = (Path(__file__).resolve().parent.parent
             / "migrations" / "076_film_pilot.sql")


def _seed_entries():
    text = MIGRATION.read_text()
    out = []
    pat = re.compile(
        r"^\s+\('((?:[^']|'')+)', (\d+), '([A-Z]+)', "
        r"'((?:[^']|'')+)', \d+\)", re.M)
    for name, year, pos, school in pat.findall(text):
        out.append({"player_name": name.replace("''", "'"),
                    "draft_class_year": int(year), "position": pos,
                    "school": school.replace("''", "'")})
    return out


SEED = _seed_entries()
ALTERNATE_NAMES = {"Kyle Monangai", "Bhayshul Tuten", "RJ Harvey",
                   "Mason Taylor", "Woody Marks", "Garrett Nussmeier",
                   "Kaytron Allen", "Malachi Fields"}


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
        if "FROM film_pilot_state" in s:
            self._rows = [dict(st["pilot_state"])]
        elif s.startswith("INSERT INTO film_pilot_state"):
            st["pilot_state"] = {
                "is_complete": params[0], "completed_by": params[1],
                "completed_at": now if params[2] else None}
            self.rowcount = 1
        elif "FROM film_pilot_players" in s:
            self._rows = [dict(e) for e in st["pilot_entries"]]
        elif "FROM rookie_prospects" in s and " OR " in s:
            out = []
            for i in range(0, len(params), 3):
                name, year, pos = params[i:i + 3]
                out.extend(dict(r) for r in st["live"]
                           if r["name"] == name
                           and r["draft_class_year"] == year
                           and r["position"] == pos)
            self._rows = out
        elif "FROM prospect_class_archive" in s and " OR " in s:
            out = []
            for i in range(0, len(params), 3):
                name, year, pos = params[i:i + 3]
                out.extend(dict(r) for r in st["archive"]
                           if r["player_name"] == name
                           and r["draft_class_year"] == year
                           and r["position"] == pos)
            self._rows = out
        elif "FROM rookie_prospects" in s and "WHERE name =" in s:
            self._rows = [r for r in st["live"]
                          if r["name"] == params[0]
                          and r["draft_class_year"] == params[1]
                          and r["position"] == params[2]]
        elif "FROM prospect_class_archive" in s and "WHERE player_name =" in s:
            self._rows = [r for r in st["archive"]
                          if r["player_name"] == params[0]
                          and r["draft_class_year"] == params[1]
                          and r["position"] == params[2]]
        elif "FROM prospect_class_archive WHERE id" in s:
            self._rows = [r for r in st["archive"] if r["id"] == params[0]]
        elif "FROM rookie_prospects WHERE player_id" in s:
            self._rows = [r for r in st["live"]
                          if r["player_id"] == params[0]]
        elif s.startswith("SELECT c.id FROM film_chartings c"):
            player = next((p for p in st["players"].values()
                           if p["player_ref"] == params[0]), None)
            row = None
            if player:
                row = st["chartings"].get(
                    (player["id"], params[1], params[2]))
            self._rows = [{"id": row["id"]}] if row else []
        elif s.startswith("SELECT p.player_ref FROM film_chartings c"):
            ch = self._charting_by_id(params[0])
            if ch:
                p = self._player_by_id(ch["film_player_id"])
                self._rows = [{"player_ref": p["player_ref"]}]
        elif s.startswith("SELECT id FROM film_players WHERE player_ref"):
            player = next((p for p in st["players"].values()
                           if p["player_ref"] == params[0]), None)
            self._rows = [{"id": player["id"]}] if player else []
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
        elif s.startswith("SELECT id, player_ref FROM film_players"):
            refs = set(params[0])
            self._rows = [{"id": p["id"], "player_ref": p["player_ref"]}
                          for p in st["players"].values()
                          if p["player_ref"] in refs]
        elif s.startswith("SELECT id, film_player_id, charted_position, "
                          "grader FROM film_chartings"):
            ids = set(params[0])
            self._rows = [dict(c) for c in st["chartings"].values()
                          if c["film_player_id"] in ids]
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
                           "done": sum(1 for g in games
                                       if g["is_complete"])}]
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
        elif s.startswith("INSERT INTO film_games"):
            gid = st["next_id"]()
            st["games"][gid] = {
                "id": gid, "charting_id": params[0], "opponent": params[1],
                "game_date": _as_date(params[2]), "film_source": params[3],
                "is_complete": False, "updated_at": now}
            self._rows = [{"id": gid}]
            self.rowcount = 1
        elif s.startswith("INSERT INTO film_plays"):
            pid = st["next_id"]()
            st["plays"][pid] = {
                "id": pid, "game_id": params[0], "play_number": params[1],
                "down": None, "distance": "", "situation": "Standard",
                "play_result": "", "marks": {}, "notes": ""}
            self._rows = [{"id": pid}]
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

    archive = [{"id": 1000 + i, "player_name": e["player_name"],
                "position": e["position"], "school": e["school"],
                "draft_class_year": e["draft_class_year"],
                "sleeper_id": None}
               for i, e in enumerate(SEED)]
    archive.append({"id": 7, "player_name": "Old Prospect",
                    "position": "WR", "school": "Old U",
                    "draft_class_year": 2020, "sleeper_id": None})
    st = {
        "live": [{"player_id": "p1", "name": "Test Quarterback",
                  "position": "QB", "school": "State U",
                  "draft_class_year": 2027, "sleeper_id": None}],
        "archive": archive,
        "pilot_entries": [dict(e) for e in SEED],
        "pilot_state": {"is_complete": False, "completed_by": None,
                        "completed_at": None},
        "players": {}, "chartings": {}, "games": {}, "plays": {},
        "next_id": next_id,
    }

    @contextmanager
    def fake_get_conn(*a, **k):
        yield _Conn(st)

    monkeypatch.setattr(fr, "get_conn", fake_get_conn)
    return st


@pytest.fixture()
def app(store, monkeypatch):
    # Password-only auth model: the owner authenticates ONLY against
    # ADMIN_PASSWORD ("pw-one" here); the second password ("pw-two")
    # is a hash in the film_graders store, wired into scouting_auth
    # through a minimal fake connection.
    monkeypatch.setenv("ADMIN_PASSWORD", "pw-one")
    monkeypatch.setenv("DATABASE_URL", "postgres://fake")
    from dashboard_services import scouting_auth as sa

    pw_hash = generate_password_hash("pw-two")

    class _PwCursor:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def fetchone(self):
            return {"password_hash": pw_hash, "disabled": False}

        def fetchall(self):
            return []

        def execute(self, sql, params=()):
            assert "FROM film_graders" in " ".join(sql.split())

    class _PwConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def cursor(self):
            return _PwCursor()

    @contextmanager
    def fake_sa_conn(*a, **k):
        yield _PwConn()

    monkeypatch.setattr(sa, "get_conn", fake_sa_conn)
    sa._invalidate_password_cache()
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


def _pilot(client):
    return client.get("/api/film-room/pilot").get_json()["pilot"]


def _ref(pilot, name):
    row = next(r for r in pilot["players"] if r["name"] == name)
    assert row["resolved"] and row["player_ref"]
    return row["player_ref"]


# ── The set ──────────────────────────────────────────────────────────────────

def test_seed_is_51_no_alternates():
    assert len(SEED) == 51
    assert sum(1 for e in SEED if e["draft_class_year"] == 2025) == 26
    assert sum(1 for e in SEED if e["draft_class_year"] == 2026) == 25
    assert not ({e["player_name"] for e in SEED} & ALTERNATE_NAMES)


def test_pilot_lists_exactly_the_resolved_set(app):
    owner = _login(app, "pw-one")
    pilot = _pilot(owner)
    assert pilot["player_count"] == 51
    assert pilot["resolved_count"] == 51
    assert {r["name"] for r in pilot["players"]} == \
        {e["player_name"] for e in SEED}
    assert pilot["is_complete"] is False and pilot["active"] is True
    assert pilot["can_manage"] is True
    assert all(r["my_status"] == "Not started" for r in pilot["players"])
    assert all(r["other_status"] == "Not started"
               for r in pilot["players"])


# ── The gate ─────────────────────────────────────────────────────────────────

def test_non_pilot_charting_rejected_while_active(app):
    owner = _login(app, "pw-one")
    resp = owner.post("/api/film-room/chartings", json={"player_ref": "p1"})
    assert resp.status_code == 403  # live 2027 player: non-pilot
    resp = owner.post("/api/film-room/chartings",
                      json={"player_ref": "ARCHIVE_7"})
    assert resp.status_code == 403  # archive non-pilot
    grader = _login(app, "pw-two")
    resp = grader.post("/api/film-room/chartings",
                       json={"player_ref": "p1"})
    assert resp.status_code == 403  # gate binds every grader


def test_alternate_is_non_pilot(app, store):
    store["archive"].append(
        {"id": 4242, "player_name": "RJ Harvey", "position": "RB",
         "school": "UCF", "draft_class_year": 2025, "sleeper_id": None})
    owner = _login(app, "pw-one")
    pilot = _pilot(owner)
    assert "RJ Harvey" not in {r["name"] for r in pilot["players"]}
    resp = owner.post("/api/film-room/chartings",
                      json={"player_ref": "ARCHIVE_4242"})
    assert resp.status_code == 403


def test_pilot_player_charts_and_game_gate(app):
    owner = _login(app, "pw-one")
    pilot = _pilot(owner)
    dart = _ref(pilot, "Jaxson Dart")
    created = owner.post("/api/film-room/chartings",
                         json={"player_ref": dart})
    assert created.status_code == 201
    cid = created.get_json()["charting"]["charting_id"]
    game = owner.post(f"/api/film-room/chartings/{cid}/games", json={
        "opponent": "Alabama", "game_date": "2024-09-14",
        "film_source": "Patreon film library"})
    assert game.status_code == 201

    # Unlock, chart a non-pilot player, relock: adding him a game is
    # rejected, while the pilot player's games still work.
    owner.post("/api/film-room/pilot/complete", json={})
    other = owner.post("/api/film-room/chartings",
                       json={"player_ref": "p1"})
    assert other.status_code == 201
    ocid = other.get_json()["charting"]["charting_id"]
    owner.post("/api/film-room/pilot/reopen", json={})
    resp = owner.post(f"/api/film-room/chartings/{ocid}/games", json={
        "opponent": "Rival U", "game_date": "2026-09-05",
        "film_source": "Broadcast"})
    assert resp.status_code == 403
    resp = owner.post(f"/api/film-room/chartings/{cid}/games", json={
        "opponent": "Georgia", "game_date": "2024-10-19",
        "film_source": "Patreon film library"})
    assert resp.status_code == 201
    # The pre-existing non-pilot charting itself is untouched/readable.
    assert owner.get(f"/api/film-room/chartings/{ocid}").status_code == 200


# ── Complete / reopen ────────────────────────────────────────────────────────

def test_owner_only_complete_and_reopen(app):
    grader = _login(app, "pw-two")
    assert grader.post("/api/film-room/pilot/complete",
                       json={}).status_code == 403
    assert grader.post("/api/film-room/pilot/reopen",
                       json={}).status_code == 403
    pilot = _pilot(grader)
    assert pilot["can_manage"] is False
    assert pilot["is_complete"] is False

    owner = _login(app, "pw-one")
    resp = owner.post("/api/film-room/pilot/complete", json={})
    assert resp.status_code == 200
    assert resp.get_json()["pilot"]["is_complete"] is True
    # Completed pilot unlocks the full picker, 2027 included.
    created = owner.post("/api/film-room/chartings",
                         json={"player_ref": "p1"})
    assert created.status_code == 201
    pilot = _pilot(owner)
    assert pilot["is_complete"] is True
    assert pilot["player_count"] == 51  # the record stays viewable

    resp = owner.post("/api/film-room/pilot/reopen", json={})
    assert resp.status_code == 200
    assert resp.get_json()["pilot"]["active"] is True
    resp = owner.post("/api/film-room/chartings",
                      json={"player_ref": "ARCHIVE_7"})
    assert resp.status_code == 403  # gate binds again


# ── Cross-grader status words ────────────────────────────────────────────────

def test_other_grader_status_word_only(app):
    owner = _login(app, "pw-one")
    pilot = _pilot(owner)
    dart = _ref(pilot, "Jaxson Dart")
    created = owner.post("/api/film-room/chartings",
                         json={"player_ref": dart}).get_json()["charting"]
    cid = created["charting_id"]
    game = owner.post(f"/api/film-room/chartings/{cid}/games", json={
        "opponent": "Alabama", "game_date": "2024-09-14",
        "film_source": "Patreon film library"}).get_json()["game"]
    owner.post(f"/api/film-room/games/{game['id']}/complete", json={})

    mine = next(r for r in _pilot(owner)["players"]
                if r["name"] == "Jaxson Dart")
    assert mine["my_status"] == "Complete"
    assert mine["games_charted"] == 1

    grader = _login(app, "pw-two")
    theirs = next(r for r in _pilot(grader)["players"]
                  if r["name"] == "Jaxson Dart")
    # The grader sees the owner's status as a word, and nothing else:
    # no counts, no grades for the other side.
    assert theirs["other_grader"] == "kaedon"
    assert theirs["other_status"] == "Complete"
    assert theirs["my_status"] == "Not started"
    assert theirs["games_charted"] == 0 and theirs["plays_charted"] == 0
    assert theirs["film_grade"] is None
    other_keys = {k for k in theirs if k.startswith("other")}
    assert other_keys == {"other_grader", "other_status"}
    assert json.dumps(theirs)  # payload stays serializable


def test_preview_does_not_move_pilot_status(app, store):
    client = _login(app, "pw-one")
    pilot = _pilot(client)
    name = pilot["players"][0]["name"]
    ref = _ref(pilot, name)
    resp = client.get(f"/api/film-room/charting?player_ref={ref}")
    assert resp.status_code == 200
    assert resp.get_json()["charting"]["charting_id"] is None
    assert store["players"] == {} and store["chartings"] == {}
    row = next(p for p in _pilot(client)["players"] if p["name"] == name)
    assert row["my_status"] == "Not started"
    assert row["games_charted"] == 0
