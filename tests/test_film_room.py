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
    assert fr.PLAY_TYPES == [
        "Standard", "Play-action", "RPO", "Screen", "Deep shot",
        "Broken play"]
    assert fr.PLAY_CONTEXTS == [
        "Open field", "Red zone", "Goal line", "Two-minute"]
    assert fr.FILM_SOURCES == [
        "Catapult Film Room", "Patreon film library", "Broadcast",
        "Every-play cutup", "Other"]
    assert fr.RESULTS_BY_POSITION["TE"] == fr.RESULTS_BY_POSITION["WR"]
    assert "Carry: 15+ yards" in fr.RESULTS_BY_POSITION["RB"]
    assert "Sack taken" in fr.RESULTS_BY_POSITION["QB"]


def test_validate_play_fields():
    clean = fr.validate_play_fields("WR", {
        "down": 2, "distance": "7", "play_type": "Play-action",
        "play_context": "Red zone",
        "play_result": "Target: caught", "notes": "x"})
    assert clean == {"down": 2, "distance": "7",
                     "play_type": "Play-action",
                     "play_context": "Red zone",
                     "play_result": "Target: caught", "notes": "x"}
    # The two axes validate independently: a context value is not
    # a type, and a type value is not a context.
    assert fr.validate_play_fields("QB", {"down": ""}) == {"down": None}
    assert fr.validate_play_fields("QB", {"distance": "Goal"}) == {
        "distance": "Goal"}
    with pytest.raises(ValueError):
        fr.validate_play_fields("WR", {"play_result": "Complete"})
    with pytest.raises(ValueError):
        fr.validate_play_fields("QB", {"play_type": "Shotgun"})
    with pytest.raises(ValueError):
        fr.validate_play_fields("QB", {"play_type": "Red zone"})
    with pytest.raises(ValueError):
        fr.validate_play_fields("QB", {"play_context": "Play-action"})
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
        if "film_graders" in s:
            # The scout registry behind scouting_auth.
            registry = st.get("scouts")
            if registry is not None:
                # Multi-row registry store (the multi-scout tests):
                # a {key: row} dict served as the whole registry.
                if s.startswith("SELECT"):
                    self._rows = [
                        {"username": key, "label": row["label"],
                         "password_hash": row["password_hash"],
                         "password_enc": row.get("password_enc"),
                         "disabled": row.get("disabled", False)}
                        for key, row in registry.items()]
                elif s.startswith("INSERT INTO film_graders"):
                    registry[params[0]] = {
                        "label": params[1],
                        "password_hash": params[2],
                        "password_enc": params[3], "disabled": False}
                    self.rowcount = 1
                elif s.startswith("UPDATE film_graders"):
                    row = registry.get(params[-1])
                    if row is not None:
                        if "password_hash = %s" in s:
                            row["password_hash"] = params[0]
                            row["password_enc"] = params[1]
                            row["disabled"] = False
                            self.rowcount = 1
                        elif "password_hash = NULL" in s:
                            if row["password_hash"]:
                                row["password_hash"] = None
                                row["password_enc"] = None
                                row["disabled"] = True
                                self.rowcount = 1
                        elif "SET label" in s:
                            row["label"] = params[0]
                            self.rowcount = 1
                return
            # Single-row model: scout #1 (the fixed 'grader' key),
            # present when a hash is set.
            h = st.get("second_pw_hash")
            if s.startswith("SELECT"):
                self._rows = ([{"username": "grader",
                                "label": "Scout 1",
                                "password_hash": h, "password_enc": None,
                                "disabled": False}] if h else [])
            elif s.startswith("INSERT INTO film_graders"):
                # add_scout: (username, label, password_hash,
                # password_enc)
                st["second_pw_hash"] = params[2]
                self.rowcount = 1
            elif s.startswith("UPDATE film_graders"):
                if "password_hash = %s" in s:
                    st["second_pw_hash"] = params[0]
                elif "password_hash = NULL" in s:
                    st["second_pw_hash"] = None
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
            by_key = st.get("cfbd_by_key")
            if by_key is not None:
                # Key-aware mode: only the exact-key read serves
                # rows, and only under the requested canonical keys;
                # the probe and unscoped reads serve nothing, so a
                # schedule that resolves proves the primary path.
                if "cache_key = ANY" in s:
                    self._rows = [{"response": by_key[k]}
                                  for k in params[0] if k in by_key]
                else:
                    self._rows = []
            else:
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
        elif s.startswith("SELECT id, film_player_id, charted_position, "
                          "opponent"):
            pids = set(params[0])
            rows = [dict(g) for g in st["games"].values()
                    if g["film_player_id"] in pids]
            rows.sort(key=lambda g: (g["game_date"] is None,
                                     g["game_date"] or datetime.date.min,
                                     g["id"]))
            self._rows = rows
        elif s.startswith("SELECT id, game_id, play_number") \
                and "ANY" in s:
            gids = set(params[0])
            self._rows = [dict(p) for p in sorted(
                (p for p in st["plays"].values() if p["game_id"] in gids),
                key=lambda p: p["play_number"])]
        elif s.startswith("SELECT pm.play_id"):
            gids = set(params[0])
            self._rows = [
                {"play_id": pid, "grader": grader,
                 "marks": dict(rec["marks"]), "notes": rec["notes"],
                 "game_id": st["plays"][pid]["game_id"]}
                for (pid, grader), rec in st["play_marks"].items()
                if st["plays"][pid]["game_id"] in gids]
        elif s.startswith("SELECT game_id, grader FROM "
                          "film_game_completions"):
            gids = set(params[0])
            self._rows = [{"game_id": gid, "grader": grader}
                          for (gid, grader) in st["completions"]
                          if gid in gids]
        elif s.startswith("SELECT g.id, g.film_player_id"):
            game = st["games"].get(params[0])
            if game:
                p = self._player_by_id(game["film_player_id"])
                self._rows = [{"id": game["id"],
                               "film_player_id": game["film_player_id"],
                               "charted_position": game["charted_position"],
                               "added_by": game["added_by"],
                               "opponent": game["opponent"],
                               "player_ref": p["player_ref"]}]
        elif s.startswith("SELECT pl.id, pl.game_id"):
            play = st["plays"].get(params[0])
            if play:
                game = st["games"][play["game_id"]]
                row = dict(play)
                row["film_player_id"] = game["film_player_id"]
                row["charted_position"] = game["charted_position"]
                self._rows = [row]
        elif s.startswith("SELECT marks, notes FROM film_play_marks"):
            rec = st["play_marks"].get((params[0], params[1]))
            self._rows = [dict(rec)] if rec else []
        elif s.startswith("SELECT play_id, grader, marks, notes FROM "
                          "film_play_marks"):
            pids, other = set(params[0]), params[1]
            self._rows = [
                {"play_id": pid, "grader": grader,
                 "marks": dict(rec["marks"]), "notes": rec["notes"]}
                for (pid, grader), rec in st["play_marks"].items()
                if pid in pids and grader != other]
        elif s.startswith("SELECT player_ref FROM film_players"):
            p = self._player_by_id(params[0])
            self._rows = [{"player_ref": p["player_ref"]}] if p else []
        elif s.startswith("SELECT id FROM film_plays WHERE game_id"):
            self._rows = [{"id": p["id"]} for p in st["plays"].values()
                          if p["game_id"] == params[0]]
        elif s.startswith("INSERT INTO film_games"):
            gid = st["next_id"]()
            st["games"][gid] = {
                "id": gid, "film_player_id": params[0],
                "charted_position": params[1], "added_by": params[2],
                "opponent": params[3], "game_date": _as_date(params[4]),
                "film_source": params[5], "updated_at": now}
            self._rows = [{"id": gid}]
            self.rowcount = 1
        elif s.startswith("INSERT INTO film_game_completions"):
            st["completions"].add((params[0], params[1]))
            self.rowcount = 1
        elif s.startswith("DELETE FROM film_game_completions"):
            st["completions"].discard((params[0], params[1]))
            self.rowcount = 1
        elif s.startswith("INSERT INTO film_play_marks"):
            marks = json.loads(params[2]) if isinstance(params[2], str) \
                else params[2]
            st["play_marks"][(params[0], params[1])] = {
                "marks": marks, "notes": params[3]}
            self.rowcount = 1
        elif s.startswith("UPDATE film_chartings SET updated_at"):
            self.rowcount = 1
        elif s.startswith("UPDATE film_games SET updated_at"):
            game = st["games"].get(params[0])
            if game:
                game["updated_at"] = now
                if "RETURNING" in s:
                    self._rows = [{"updated_at": now}]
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
                    for key in [k for k in st["play_marks"]
                                if k[0] == pid]:
                        st["play_marks"].pop(key, None)
                st["completions"] = {
                    c for c in st["completions"] if c[0] != gid}
                self.rowcount = 1
        elif "COALESCE(MAX(play_number)" in s:
            nums = [p["play_number"] for p in st["plays"].values()
                    if p["game_id"] == params[0]]
            self._rows = [{"n": (max(nums) + 1) if nums else 1}]
        elif s.startswith("SELECT id, play_number, game_number "
                          "FROM film_plays"):
            self._rows = [
                {"id": p["id"], "play_number": p["play_number"],
                 "game_number": p.get("game_number")}
                for p in sorted(
                    (p for p in st["plays"].values()
                     if p["game_id"] == params[0]),
                    key=lambda p: p["play_number"])]
        elif s.startswith("INSERT INTO film_plays"):
            pid = st["next_id"]()
            st["plays"][pid] = {
                "id": pid, "game_id": params[0], "play_number": params[1],
                "game_number": params[2],
                "down": None, "distance": "",
                "play_type": params[3], "play_context": params[4],
                "play_result": "", "added_by": params[5]}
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
            if st["plays"].pop(params[0], None):
                for key in [k for k in st["play_marks"]
                            if k[0] == params[0]]:
                    st["play_marks"].pop(key, None)
                self.rowcount = 1
            else:
                self.rowcount = 0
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
        "play_marks": {}, "completions": set(),
        "cfbd": [], "cfbd_by_key": None, "source_data": {},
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
        # The site's top header/nav bar never renders here either:
        # the portal's own in-content header (avenue tabs, role,
        # sign out) is the page's only header.
        assert "<nav class='top-nav" not in body
        assert "id='navPills'" not in body
        assert 'id="linkModal"' not in body
        # The floating assistant launcher and Discord pill are
        # JS-injected; the shell stamps its admin decision into
        # __brctx so their mount points never create them here.
        assert "adminShell:true" in body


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
                "down": 2, "distance": "7", "play_type": "Play-action",
                "play_context": "Open field",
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
    assert saved_play["play_type"] == "Play-action"
    assert saved_play["play_context"] == "Open field"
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

    # My completion locks MY rating and freezes the structure: no
    # marks/notes edits, no structure edits, no metadata edits, no
    # deletes. Adding a row is still allowed — a fresh shared row
    # carries no marks, and my lock governs only my rating of it.
    assert client.patch(f"/api/film-room/plays/{play_id}",
                        json={"notes": "x"}).status_code == 409
    assert client.patch(f"/api/film-room/plays/{play_id}",
                        json={"down": 3}).status_code == 409
    assert client.patch(f"/api/film-room/games/{gid}",
                        json={"opponent": "Other"}).status_code == 409
    assert client.delete(
        f"/api/film-room/plays/{play_id}").status_code == 409
    added = client.post(f"/api/film-room/games/{gid}/plays", json={})
    assert added.status_code == 201

    after = client.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    assert after["grades"] == before["grades"]  # completion changes nothing
    assert after["games"][0]["is_complete"] is True
    assert after["games"][0]["structure_frozen"] is True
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

    # Grader 2 cannot open Kaedon's charting record, and the shared
    # structure alone does not put the player on their Scouted list.
    assert grader2.get(f"/api/film-room/chartings/{cid_k}").status_code == 404
    assert grader2.get("/api/film-room/players").get_json()["players"] == []
    gid_k = games_k[0]

    # The structure IS shared, though: grader 2 can add a play row
    # to Kaedon's game, and it shows up in Kaedon's grid (blank row,
    # no marks for anyone).
    added = grader2.post(f"/api/film-room/games/{gid_k}/plays", json={})
    assert added.status_code == 201
    detail = kaedon.get(
        f"/api/film-room/chartings/{cid_k}").get_json()["charting"]
    assert len(detail["games"][0]["plays"]) == 26
    assert detail["grades"]["film_grade"] == 7.5  # blank row changes nothing

    # Kaedon sees grader 2 only as a status word; Compare stays locked.
    assert detail["other_grader"] == "grader"
    assert detail["other_status"] == "Not started"
    assert detail["compare"] is None

    # Grader 2 charts the same player with their own game (shared
    # structure grows) and their own marks (film grade 10.0).
    cid_g, games_g = _chart(grader2, [25], mark=2)
    assert cid_g != cid_k
    detail_g = grader2.get(
        f"/api/film-room/chartings/{cid_g}").get_json()["charting"]
    assert detail_g["grades"]["film_grade"] == 10.0
    assert detail_g["compare"] is None  # neither side complete yet
    # Their view of Kaedon's game carries NONE of his marks.
    g1 = next(g for g in detail_g["games"] if g["id"] == gid_k)
    assert all(p["marks"] == {} and p["notes"] == "" for p in g1["plays"])

    # Both scouts complete EVERY shared game -> Compare unlocks.
    for gid in (gid_k, games_g[0]):
        kaedon.post(f"/api/film-room/games/{gid}/complete", json={})
        grader2.post(f"/api/film-room/games/{gid}/complete", json={})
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


# ── Shared structure, per-scout ratings (migration 080) ─────────────────────

def test_second_scout_sees_shared_structure_with_empty_marks(app, store):
    kaedon = _login(app, "admin-pw")
    cid, game_ids = _chart(kaedon, [3], mark=1)
    gid = game_ids[0]
    trait = fr.TRAITS["QB"][0]

    grader2 = _login(app, "pw-two")
    # The preview (no charting of their own) shows Kaedon's game and
    # plays — the shared structure — with an EMPTY rating layer.
    preview = grader2.get(
        "/api/film-room/charting?player_ref=p1").get_json()["charting"]
    assert preview["charting_id"] is None
    assert preview["games_charted"] == 1
    game = preview["games"][0]
    assert game["id"] == gid and game["opponent"] == "Rival U"
    assert game["is_complete"] is False
    assert len(game["plays"]) == 3
    for p in game["plays"]:
        assert p["down"] == 2 and p["play_result"] == "Complete"
        assert p["marks"] == {} and p["notes"] == ""
    assert preview["grades"]["film_grade"] is None
    assert preview["other_status"] == "In progress"  # Kaedon, as a word
    # Structure alone is not THEIR work: still off their Scouted list.
    assert grader2.get("/api/film-room/players").get_json()["players"] == []

    # Grader 2 rates a play; Kaedon's layer is untouched by it.
    play_id = game["plays"][0]["id"]
    resp = grader2.patch(f"/api/film-room/plays/{play_id}",
                         json={"marks": {trait: -2}, "notes": "late"})
    assert resp.status_code == 200
    assert resp.get_json()["play"]["marks"] == {trait: -2}
    mine = kaedon.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    p0 = mine["games"][0]["plays"][0]
    assert p0["marks"] == {trait: 1} and p0["notes"] == "quick read"
    # And grader 2's own grades now count only their marks.
    players = grader2.get("/api/film-room/players").get_json()["players"]
    assert len(players) == 1 and players[0]["plays_charted"] == 1
    assert players[0]["my_status"] == "In progress"


def test_complete_locks_only_the_completing_scouts_marks(app, store):
    kaedon = _login(app, "admin-pw")
    cid, game_ids = _chart(kaedon, [2], mark=1)
    gid = game_ids[0]
    detail = kaedon.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    play_id = detail["games"][0]["plays"][0]["id"]
    trait = fr.TRAITS["QB"][0]

    kaedon.post(f"/api/film-room/games/{gid}/complete", json={})
    grader2 = _login(app, "pw-two")
    # The other scout rates on: Kaedon's completion is not their lock.
    resp = grader2.patch(f"/api/film-room/plays/{play_id}",
                         json={"marks": {trait: 2}})
    assert resp.status_code == 200
    # But the structure is frozen for BOTH while a completion stands.
    resp = grader2.patch(f"/api/film-room/plays/{play_id}",
                         json={"down": 4})
    assert resp.status_code == 409
    resp = kaedon.patch(f"/api/film-room/plays/{play_id}",
                        json={"down": 4})
    assert resp.status_code == 409
    # Grader 2's payload still shows the game open FOR THEM.
    preview = grader2.get(
        "/api/film-room/charting?player_ref=p1").get_json()["charting"]
    assert preview["games"][0]["is_complete"] is False
    assert preview["games"][0]["structure_frozen"] is True
    # Kaedon's reopen unfreezes the structure for both.
    kaedon.post(f"/api/film-room/games/{gid}/reopen", json={})
    resp = grader2.patch(f"/api/film-room/plays/{play_id}",
                         json={"down": 4})
    assert resp.status_code == 200
    assert resp.get_json()["play"]["down"] == 4


def test_delete_blocked_when_other_scout_has_marks(app, store):
    kaedon = _login(app, "admin-pw")
    cid, game_ids = _chart(kaedon, [2], mark=1)
    gid = game_ids[0]
    detail = kaedon.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    play_a, play_b = (detail["games"][0]["plays"][0]["id"],
                      detail["games"][0]["plays"][1]["id"])
    trait = fr.TRAITS["QB"][0]
    grader2 = _login(app, "pw-two")
    grader2.patch(f"/api/film-room/plays/{play_a}",
                  json={"marks": {trait: 0}})

    # Kaedon cannot delete the play (or the game) carrying grader
    # 2's marks; his own marks never block his own delete.
    assert kaedon.delete(
        f"/api/film-room/plays/{play_a}").status_code == 409
    assert kaedon.delete(f"/api/film-room/games/{gid}").status_code == 409
    assert kaedon.delete(
        f"/api/film-room/plays/{play_b}").status_code == 200
    # Play A also carries KAEDON's marks from _chart, so grader 2 is
    # blocked too — the rule is symmetric. Once Kaedon clears his
    # layer, grader 2 (whose marks are the only ones left) can
    # delete it, and then the game deletes cleanly.
    assert grader2.delete(
        f"/api/film-room/plays/{play_a}").status_code == 409
    resp = kaedon.patch(f"/api/film-room/plays/{play_a}",
                        json={"marks": {}, "notes": ""})
    assert resp.status_code == 200
    assert grader2.delete(
        f"/api/film-room/plays/{play_a}").status_code == 200
    assert kaedon.delete(f"/api/film-room/games/{gid}").status_code == 200


def test_grades_use_only_own_marks_over_shared_plays(app, store):
    kaedon = _login(app, "admin-pw")
    cid, game_ids = _chart(kaedon, [25], mark=1)   # 25 plays at +1
    gid = game_ids[0]
    detail = kaedon.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    trait = fr.TRAITS["QB"][0]
    grader2 = _login(app, "pw-two")
    # Grader 2 rates the SAME 25 shared plays at +2.
    for p in detail["games"][0]["plays"]:
        resp = grader2.patch(f"/api/film-room/plays/{p['id']}",
                             json={"marks": {trait: 2}})
        assert resp.status_code == 200
    preview = grader2.get(
        "/api/film-room/charting?player_ref=p1").get_json()["charting"]
    assert preview["grades"]["film_grade"] == 10.0
    assert preview["plays_charted"] == 25  # the shared rows
    mine = kaedon.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    assert mine["grades"]["film_grade"] == 7.5  # unchanged by their marks
    rows = {r["name"]: r for r in
            grader2.get("/api/film-room/players").get_json()["players"]}
    assert rows["Test Quarterback"]["film_grade"] == 10.0
    assert rows["Test Quarterback"]["plays_charted"] == 25


def test_migration_carry_shape_serves_both_scouts(app, store):
    # The store seeded here in exactly the shape migration 080's
    # carry produces from a pre-existing per-author charting: the
    # game/play became shared structure (added_by = original
    # author), the completion became the author's completion row,
    # and the play's marks/notes became the author's marks row.
    pid = store["next_id"]()
    store["players"]["p1"] = {
        "id": pid, "player_ref": "p1", "prospect_player_id": "p1",
        "archive_id": None, "sleeper_id": None,
        "player_name": "Test Quarterback", "record_position": "QB",
        "school": "State U", "draft_class_year": 2027}
    cid = store["next_id"]()
    store["chartings"][(pid, "QB", "kaedon")] = {
        "id": cid, "film_player_id": pid, "charted_position": "QB",
        "grader": "kaedon"}
    gid = store["next_id"]()
    now = datetime.datetime.now(datetime.timezone.utc)
    store["games"][gid] = {
        "id": gid, "film_player_id": pid, "charted_position": "QB",
        "added_by": "kaedon", "opponent": "Rival U",
        "game_date": datetime.date(2026, 9, 5),
        "film_source": "Broadcast", "updated_at": now}
    play_id = store["next_id"]()
    store["plays"][play_id] = {
        "id": play_id, "game_id": gid, "play_number": 1, "down": 2,
        "distance": "7", "play_type": "Standard",
        "play_context": "Open field",
        "play_result": "Complete", "added_by": "kaedon"}
    trait = fr.TRAITS["QB"][0]
    store["play_marks"][(play_id, "kaedon")] = {
        "marks": {trait: 1}, "notes": "quick read"}
    store["completions"].add((gid, "kaedon"))

    kaedon = _login(app, "admin-pw")
    detail = kaedon.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    game = detail["games"][0]
    assert game["is_complete"] is True and game["structure_frozen"] is True
    assert game["plays"][0]["marks"] == {trait: 1}
    assert game["plays"][0]["notes"] == "quick read"
    row = kaedon.get("/api/film-room/players").get_json()["players"][0]
    assert row["my_status"] == "Complete" and row["games_charted"] == 1

    grader2 = _login(app, "pw-two")
    preview = grader2.get(
        "/api/film-room/charting?player_ref=p1").get_json()["charting"]
    game2 = preview["games"][0]
    assert game2["plays"][0]["down"] == 2  # structure carried over
    assert game2["plays"][0]["marks"] == {}
    assert game2["plays"][0]["notes"] == ""
    assert game2["is_complete"] is False  # the completion was Kaedon's
    assert preview["other_status"] == "Complete"


def test_game_chip_play_count_pluralizes(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    assert "g.plays.length===1?' play':' plays'" in body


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
    # A new game has no preceding play: no carry-forward, both axes
    # start blank.
    assert starter["play_type"] == "" and starter["play_context"] == ""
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
    assert "frIndexBody" in body and "frGamesList" in body
    # Games card organization: one Add game button at the top with
    # the form in a hidden section below it; then a single list
    # where each game appears once, as a header row — no chip strip
    # above and no second game bar repeating the selected game.
    assert 'id="frShowAddGame"' in body
    assert 'class="fr-add-game-section" id="frAddGameSection" hidden' in body
    assert "frToggleAddGame" in body
    assert "fr-game-head" in body and "frGamesStrip" not in body
    assert "fr-game-bar" not in body
    # Add row renders under the grid (its own bar), not in the game
    # actions cluster; Delete game lives in those actions.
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


def test_popover_rubric_text_is_pinned():
    # The trait popovers render RUBRIC verbatim; pin one full entry
    # so any drift in the shared text fails loudly.
    from dashboard_services.film_rubric import RUBRIC
    entry = RUBRIC["WR"]["Release"]
    assert entry["description"] == (
        "Beating press coverage and clean releases off the line: "
        "using hands, feet, and leverage to get into the route on "
        "time without being rerouted, held up, or pushed to the "
        "sideline.")
    assert entry["marks"]["0"] == (
        "No release tested: free release against off coverage, "
        "motion into the snap, or a run play away from him.")
    assert entry["anchors"].startswith(
        "Davante Adams and Justin Jefferson define the top end")


def test_rubric_sheet_has_position_tabs(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # Four position tabs, QB active first.
    for pos in ("QB", "RB", "WR", "TE"):
        assert f'data-rtab="{pos}"' in body
    assert 'class="fr-rtab active" data-rtab="QB"' in body
    assert "frRubricTab" in body
    # Four panels, exactly one visible: QB renders open, the rest
    # carry the hidden attribute.
    assert 'data-rpanel="QB">' in body
    for pos in ("RB", "WR", "TE"):
        assert f'data-rpanel="{pos}" hidden>' in body
    # Each panel carries its position's traits: 6/6/6/5 trait cards.
    panels = body.split('class="fr-rubric-panel"')[1:]
    assert len(panels) == 4
    counts = [p.count('class="fr-rubric-trait"') for p in panels]
    assert counts == [6, 6, 6, 5]


def test_mark_tip_descriptors_served_from_film_rubric(app):
    # The mark-value tooltip reads the rubric embedded in the page;
    # pin that the embedded copy IS film_rubric.RUBRIC, so all
    # 23 traits x 5 values of descriptors come from the single
    # source and none are invented at render time.
    import json as _json

    from dashboard_services.film_rubric import RUBRIC
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    start = body.index("const _r=") + len("const _r=")
    embedded, _ = _json.JSONDecoder().raw_decode(body[start:])
    assert embedded == RUBRIC
    n = sum(len(e["marks"]) for traits in RUBRIC.values()
            for e in traits.values())
    assert n == 23 * 5
    assert all(v for traits in RUBRIC.values() for e in traits.values()
               for v in e["marks"].values())


def test_mark_tip_hover_and_long_press_wiring(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # The tooltip element and its show/hide machinery ship.
    assert 'id="frMarkTip"' in body
    assert "frShowMarkTip" in body and "frHideMarkTip" in body
    assert "frBindMarkTip(group)" in body
    # Hover preview on desktop, long-press preview on touch, and
    # the long-press click swallow so a preview never selects.
    assert "mouseenter" in body and "pointerdown" in body
    assert "frLpSuppress" in body
    assert "contextmenu" in body


def test_grid_scrollbar_hidden_but_scroll_intact(app):
    # The play grid keeps its internal horizontal scroll (the
    # sticky header sync reads scrollLeft) but renders no visible
    # scrollbar of its own.
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    assert ".fr-game-body .fr-play-wrap::-webkit-scrollbar{display:none}" in body
    assert "scrollbar-width:none" in body


def test_rubric_guidance_comes_from_film_rubric(app):
    import html as _html

    from dashboard_services.film_rubric import CHARTING_CALLS, METHOD_LINES
    assert set(CHARTING_CALLS) == {"global", "QB", "RB", "WR", "TE"}
    assert all(CHARTING_CALLS.values()) and METHOD_LINES
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # Every method line and every charting-calls line, global and
    # per position, is rendered on the sheet from the source.
    for line in METHOD_LINES:
        assert _html.escape(line) in body
    for lines in CHARTING_CALLS.values():
        for line in lines:
            assert _html.escape(line) in body
    # Per-position calls sit inside their own method section
    # (data-mcalls): the method follows the active tab, so the
    # calls live there now, exactly one list per position, and
    # never inside the tab panels (traits only).
    assert body.count('class="fr-calls"') == 6  # method, global, 4 positions
    sections = body.split('class="fr-rubric-mcalls"')
    assert len(sections) == 5
    for i, pos in enumerate(("QB", "RB", "WR", "TE"), start=1):
        assert f'data-mcalls="{pos}"' in sections[i][:40]
        for line in CHARTING_CALLS[pos]:
            assert _html.escape(line) in sections[i]
    # Each position's distinctive opening call renders once.
    for pos in ("QB", "RB", "WR", "TE"):
        first = _html.escape(CHARTING_CALLS[pos][0])
        assert body.count(f"<li>{first}</li>") == 1
    panels = body.split('class="fr-rubric-panel"')
    for i, pos in enumerate(("QB", "RB", "WR", "TE"), start=1):
        for line in CHARTING_CALLS[pos]:
            assert _html.escape(line) not in panels[i]


def test_rubric_opens_on_the_charted_position(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # One method section per position; the server render opens
    # the first (QB), the rest hidden — the same default the
    # tabs render with.
    assert 'data-mcalls="QB">' in body
    for pos in ("RB", "WR", "TE"):
        assert f'data-mcalls="{pos}" hidden>' in body
    assert "QB charting calls" in body and "WR charting calls" in body
    # Entry wiring: from a charting view the rubric preselects
    # the charting's position (the position switcher's current
    # value rides the charting payload); the hub entry falls
    # back to the first tab.
    assert "frCharting.charted_position" in body
    assert "frRubricTab(pos)" in body
    # A tab switch moves the method's calls with the tab.
    assert "p.dataset.mcalls!==pos" in body


def test_rubric_calls_behind_toggles(app):
    import html as _html

    from dashboard_services.film_rubric import CHARTING_CALLS, METHOD_LINES
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # The 5 method lines stay visible: they render before the
    # first calls toggle, outside any collapsible wrap.
    first_toggle = body.index('class="fr-calls-toggle"')
    for line in METHOD_LINES:
        assert body.index(_html.escape(line)) < first_toggle
    # One toggle per calls list (global + 4 positions), each
    # rendered collapsed: aria-expanded=false over a wrap that
    # starts with the collapsed class, list still in the DOM.
    assert body.count('class="fr-calls-toggle"') == 5
    assert body.count('aria-expanded="false" '
                      'onclick="frToggleCalls(this)"') == 5
    assert body.count('class="fr-collapsible collapsed"') == 5
    # Header rows carry the label and the source call count.
    assert "<span>Charting calls</span>" in body
    for pos in ("QB", "RB", "WR", "TE"):
        assert f"<span>{pos} charting calls</span>" in body
    assert (f'<span class="fr-calls-count">'
            f'{len(CHARTING_CALLS["global"])}</span>') in body
    assert (f'<span class="fr-calls-count">'
            f'{len(CHARTING_CALLS["WR"])}</span>') in body
    # Wiring: a tap toggles; entry collapses both disclosures;
    # a tab switch restarts the position disclosure collapsed.
    assert "function frToggleCalls(btn)" in body
    assert "frCollapseCalls('.fr-rubric-method .fr-calls-toggle')" in body
    assert "frCollapseCalls('.fr-rubric-mcalls .fr-calls-toggle')" in body


def test_pilot_list_starts_collapsed_behind_its_toggle(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # The header stays at the top of the hub with the title, the
    # progress slot and the owner controls; the 51-player list
    # starts collapsed behind the header toggle, still in the DOM.
    assert "<h2>Blind Pilot</h2>" in body
    assert 'id="frPilotCount"' in body
    assert ('id="frPilotToggle" aria-expanded="false" '
            'aria-label="Expand"') in body
    assert 'class="fr-play-wrap fr-collapsible collapsed" id="frPilotWrap"' \
        in body
    assert body.index('id="frPilotWrap"') < body.index('id="frPilotBody"')
    # The owner controls (Mark pilot complete / Reopen) live in
    # the header, outside the collapsible region, so they stay
    # visible and usable in both states.
    assert body.index('id="frPilotControls"') < body.index('id="frPilotWrap"')
    assert "frPilot.is_complete ? 'Reopen pilot' : 'Mark pilot complete'" \
        in body
    # Wiring: the toggle flips the pilot wrap through the shared
    # collapse machinery, and the pilot's default is collapsed in
    # both states (active: the rows bury the hub; complete: the
    # section is a finished record and stays shut).
    assert "onclick=\"frToggleCollapse('pilot')\"" in body
    assert "function frToggleCollapse(which)" in body
    assert "frApplyCollapse('pilot')" in body
    assert "if(which==='pilot') return false;" in body
    # The header carries the requesting scout's progress, counted
    # off the same my_status words the list rows carry; the
    # completed record keeps the bare count it has always shown.
    assert "p.my_status==='Complete'" in body
    assert "p.my_status!=='Not started'" in body
    assert "' charted · '" in body and "' complete of '" in body
    assert "frPilot.is_complete || !players.length" in body
    # The completed state's own rendering is untouched: the
    # Complete tag still keys off is_complete alone.
    assert "frPilot.is_complete ? 'Complete' : ''" in body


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


# ── Multi-scout registry: N identities over the shared structure ────────────

def _seed_registry(users):
    users["scouts"] = {
        "grader": {"label": "Scout 1",
                   "password_hash": generate_password_hash("pw-two"),
                   "password_enc": None, "disabled": False},
        "scout-b": {"label": "Scout B",
                    "password_hash": generate_password_hash("pw-bee"),
                    "password_enc": None, "disabled": False},
    }


def test_three_identities_marks_stay_isolated(app, store, users):
    _seed_registry(users)
    # Each password resolves to its own identity, and only its own.
    assert sa.verify_password("pw-two") == {"username": "grader",
                                            "role": "grader"}
    assert sa.verify_password("pw-bee") == {"username": "scout-b",
                                            "role": "grader"}
    assert sa.all_graders() == ["kaedon", "grader", "scout-b"]

    owner = _login(app, "admin-pw")
    cid, game_ids = _chart(owner, [3], mark=1)
    gid = game_ids[0]
    trait = fr.TRAITS["QB"][0]
    detail = owner.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    play_id = detail["games"][0]["plays"][0]["id"]

    scout_a = _login(app, "pw-two")
    scout_b = _login(app, "pw-bee")
    # Scout A rates the shared play; scout B's layer stays empty and
    # the owner's layer is untouched.
    resp = scout_a.patch(f"/api/film-room/plays/{play_id}",
                         json={"marks": {trait: 2}, "notes": "a note"})
    assert resp.status_code == 200
    preview_b = scout_b.get(
        "/api/film-room/charting?player_ref=p1").get_json()["charting"]
    p_b = preview_b["games"][0]["plays"][0]
    assert p_b["marks"] == {} and p_b["notes"] == ""
    assert preview_b["grades"]["film_grade"] is None
    mine = owner.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    assert mine["games"][0]["plays"][0]["marks"] == {trait: 1}

    # Every other scout appears as label + status word only — no
    # counts, marks, notes, or grades ride along.
    others = {o["grader"]: o for o in preview_b["others"]}
    assert set(others) == {"kaedon", "grader"}
    assert others["kaedon"] == {"grader": "kaedon",
                                "status": "In progress",
                                "label": "Owner"}
    assert others["grader"] == {"grader": "grader",
                                "status": "In progress",
                                "label": "Scout 1"}
    assert preview_b["compares"] == {}
    # Scout B's Scouted list shows both other scouts the same way.
    rows_b = scout_b.get("/api/film-room/players").get_json()["players"]
    assert rows_b == []  # structure alone is not scout B's work
    scout_b.patch(f"/api/film-room/plays/{play_id}",
                  json={"marks": {trait: -1}})
    rows_b = scout_b.get("/api/film-room/players").get_json()["players"]
    assert len(rows_b) == 1
    others = {o["grader"]: o for o in rows_b[0]["others"]}
    assert others["kaedon"]["label"] == "Owner"
    assert others["grader"]["label"] == "Scout 1"
    assert all(set(o) == {"grader", "status", "label"}
               for o in rows_b[0]["others"])


def test_compare_unlocks_per_scout_pair(app, store, users):
    _seed_registry(users)
    owner = _login(app, "admin-pw")
    scout_a = _login(app, "pw-two")
    scout_b = _login(app, "pw-bee")

    cid_o, games_o = _chart(owner, [25], mark=1)     # film grade 7.5
    cid_a, games_a = _chart(scout_a, [25], mark=2)   # film grade 10.0
    cid_b, games_b = _chart(scout_b, [25], mark=0)   # film grade 5.0
    all_games = games_o + games_a + games_b

    # Nobody has completed: no Compare for anyone.
    detail = owner.get(
        f"/api/film-room/chartings/{cid_o}").get_json()["charting"]
    assert detail["compares"] == {} and detail["compare"] is None

    # Owner + scout A complete every shared game: the owner's
    # Compare unlocks against A only; B is still just a status word.
    for gid in all_games:
        owner.post(f"/api/film-room/games/{gid}/complete", json={})
        scout_a.post(f"/api/film-room/games/{gid}/complete", json={})
    detail = owner.get(
        f"/api/film-room/chartings/{cid_o}").get_json()["charting"]
    assert set(detail["compares"]) == {"grader"}
    cmp_a = detail["compares"]["grader"]
    assert cmp_a["other_label"] == "Scout 1"
    assert cmp_a["my_film_grade"] == 7.5
    assert cmp_a["their_film_grade"] == 10.0
    # The legacy single-other fields track the first other scout.
    assert detail["compare"]["other_grader"] == "grader"
    statuses = {o["grader"]: o["status"] for o in detail["others"]}
    assert statuses == {"grader": "Complete", "scout-b": "In progress"}

    # Scout B completes too: now the owner has a Compare per pair,
    # each carrying that scout's own grades.
    for gid in all_games:
        scout_b.post(f"/api/film-room/games/{gid}/complete", json={})
    detail = owner.get(
        f"/api/film-room/chartings/{cid_o}").get_json()["charting"]
    assert set(detail["compares"]) == {"grader", "scout-b"}
    cmp_b = detail["compares"]["scout-b"]
    assert cmp_b["other_label"] == "Scout B"
    assert cmp_b["their_film_grade"] == 5.0
    assert cmp_b["film_delta"] == 2.5
    # And from scout B's seat, both pairs are available as well.
    detail_b = scout_b.get(
        f"/api/film-room/chartings/{cid_b}").get_json()["charting"]
    assert set(detail_b["compares"]) == {"kaedon", "grader"}
    assert detail_b["compares"]["kaedon"]["their_film_grade"] == 7.5
    assert detail_b["compares"]["grader"]["their_film_grade"] == 10.0


# ── Schedule: live players + the REAL CFBD /games payload shape ─────────────
#
# Regression coverage for the picker serving the generic team list
# for KC Concepcion (live class 2026) in production. The Dart test
# above seeds snake_case payloads (home_team / start_date) — the
# shape the first build ASSUMED. The real CFBD /games API answers
# camelCase (homeTeam / awayTeam / startDate), verified against a
# captured live response (3,793 games, December 2026 cache probe);
# the store only holds /games rows once seeded
# (scripts/seed_cfbd_games_cache.py), because no pipeline path
# fetches that endpoint. These tests pin the reader against the
# real shape, for a live player whose season lines span two schools.

def _cfbd_game(game_id, season, week, home, away, date,
               season_type="regular"):
    """One game in the real CFBD /games payload shape (camelCase),
    carrying the fields a captured live response carries."""
    return {"id": game_id, "season": season, "week": week,
            "seasonType": season_type,
            "startDate": f"{date}T17:00:00.000Z", "startTimeTBD": False,
            "completed": True, "neutralSite": False,
            "homeTeam": home, "awayTeam": away,
            "homePoints": 30, "awayPoints": 20}


def test_schedule_live_player_real_cfbd_shape(app, store):
    # KC Concepcion as production carries him: live record (class
    # 2026, final school Texas A&M), season lines keyed on his live
    # player_id — NC State 2023 + 2024, Texas A&M 2025.
    store["live"].append({
        "player_id": "ROOKIE_2026_KC_CONCEPCION",
        "name": "KC Concepcion", "position": "WR",
        "school": "Texas A&M", "draft_class_year": 2026,
        "sleeper_id": None})
    store["source_data"]["ROOKIE_2026_KC_CONCEPCION"] = [
        _season_row(2023, "NC State", receiving_yards=767,
                    receptions=71),
        _season_row(2024, "NC State", receiving_yards=460,
                    receptions=53),
        _season_row(2025, "Texas A&M", receiving_yards=919,
                    receptions=61),
    ]
    games = [
        # His real 2025 Texas A&M schedule.
        _cfbd_game(1, 2025, 1, "Texas A&M", "UTSA", "2025-08-30"),
        _cfbd_game(2, 2025, 2, "Texas A&M", "Utah State", "2025-09-06"),
        _cfbd_game(3, 2025, 3, "Notre Dame", "Texas A&M", "2025-09-13"),
        _cfbd_game(4, 2025, 5, "Texas A&M", "Auburn", "2025-09-27"),
        _cfbd_game(5, 2025, 6, "Texas A&M", "Mississippi State",
                   "2025-10-04"),
        _cfbd_game(6, 2025, 7, "Texas A&M", "Florida", "2025-10-11"),
        _cfbd_game(7, 2025, 8, "Arkansas", "Texas A&M", "2025-10-18"),
        _cfbd_game(8, 2025, 9, "LSU", "Texas A&M", "2025-10-25"),
        _cfbd_game(9, 2025, 11, "Missouri", "Texas A&M", "2025-11-08"),
        _cfbd_game(10, 2025, 12, "Texas A&M", "South Carolina",
                   "2025-11-15"),
        _cfbd_game(11, 2025, 13, "Texas A&M", "Samford", "2025-11-22"),
        _cfbd_game(12, 2025, 14, "Texas", "Texas A&M", "2025-11-28"),
        _cfbd_game(13, 2025, 16, "Texas A&M", "Miami", "2025-12-20",
                   "postseason"),
        # His NC State seasons.
        _cfbd_game(14, 2023, 2, "NC State", "Notre Dame", "2023-09-09"),
        _cfbd_game(15, 2023, 13, "NC State", "North Carolina",
                   "2023-11-25"),
        _cfbd_game(16, 2024, 4, "Clemson", "NC State", "2024-09-21"),
        _cfbd_game(17, 2024, 11, "NC State", "Duke", "2024-11-09"),
        _cfbd_game(18, 2024, 13, "Georgia Tech", "NC State",
                   "2024-11-21"),
        _cfbd_game(19, 2024, 14, "North Carolina", "NC State",
                   "2024-11-30"),
        # Decoys: right school, wrong season (he was at the other
        # school both years); a same-season game neither of his
        # teams is in; a season he has no lines for.
        _cfbd_game(20, 2025, 4, "NC State", "Duke", "2025-09-20"),
        _cfbd_game(21, 2024, 9, "Texas A&M", "LSU", "2024-10-26"),
        _cfbd_game(22, 2025, 8, "Texas", "Georgia", "2025-10-18"),
        _cfbd_game(23, 2026, 6, "Texas A&M", "Arkansas", "2026-10-03"),
    ]
    store["cfbd"] = [games]
    client = _login(app, "admin-pw")
    sched = client.get(
        "/api/film-room/schedule?player_ref=ROOKIE_2026_KC_CONCEPCION"
    ).get_json()["schedule"]
    assert sched["school"] == "Texas A&M"
    assert sched["seasons"] == [2023, 2024, 2025]
    assert [(g["opponent"], g["game_date"], g["season"], g["home"])
            for g in sched["games"]] == [
        ("Notre Dame", "2023-09-09", 2023, True),
        ("North Carolina", "2023-11-25", 2023, True),
        ("Clemson", "2024-09-21", 2024, False),
        ("Duke", "2024-11-09", 2024, True),
        ("Georgia Tech", "2024-11-21", 2024, False),
        ("North Carolina", "2024-11-30", 2024, False),
        ("UTSA", "2025-08-30", 2025, True),
        ("Utah State", "2025-09-06", 2025, True),
        ("Notre Dame", "2025-09-13", 2025, False),
        ("Auburn", "2025-09-27", 2025, True),
        ("Mississippi State", "2025-10-04", 2025, True),
        ("Florida", "2025-10-11", 2025, True),
        ("Arkansas", "2025-10-18", 2025, False),
        ("LSU", "2025-10-25", 2025, False),
        ("Missouri", "2025-11-08", 2025, False),
        ("South Carolina", "2025-11-15", 2025, True),
        ("Samford", "2025-11-22", 2025, True),
        ("Texas", "2025-11-28", 2025, False),
        ("Miami", "2025-12-20", 2025, True),
    ]


def test_games_probe_matches_real_payload_fields():
    # The containment probes (now the fallback behind the exact-key
    # primary read) must name the fields the real payloads carry
    # (homeTeam / awayTeam), or the probe can never match a stored
    # /games row and every lookup pays the full scan. A recording
    # stub stands in for the cursor; its exact-key read finds
    # nothing, so the probes are what serve the row.
    calls = []

    class _StubCursor:
        def execute(self, sql, params=()):
            calls.append((sql, params))
            self._rows = ([] if "cache_key = ANY" in sql
                          else [{"response": []}])

        def fetchall(self):
            return self._rows

    rows = fr._games_payload_rows(_StubCursor(), [(2025, "Texas A&M")])
    assert rows == [{"response": []}]
    assert len(calls) == 2  # exact-key miss, then the probe hit
    probes = [json.loads(p)[0] for p in calls[1][1]]
    assert {"homeTeam": "Texas A&M", "season": 2025} in probes
    assert {"awayTeam": "Texas A&M", "season": 2025} in probes
    # The reader only ever reads '/games|...' rows — the prefix the
    # seed script's store keys carry.
    assert "cache_key LIKE '/games|%%'" in calls[1][0]


def test_games_payload_rows_exact_key_read_is_primary():
    # When the seeded per-season payloads exist under their
    # canonical keys, one exact-key lookup returns them and the
    # containment probes (~0.8s each in production) never run.
    calls = []
    payload = [{"season": 2025, "homeTeam": "Texas A&M",
                "awayTeam": "UTSA"}]

    class _StubCursor:
        def execute(self, sql, params=()):
            calls.append((sql, params))
            self._rows = ([{"response": payload}]
                          if "cache_key = ANY" in sql else [])

        def fetchall(self):
            return self._rows

    probes = [(2025, "Texas A&M"), (2025, "TEXAS A&M"),
              (2024, "NC State")]
    rows = fr._games_payload_rows(_StubCursor(), probes)
    assert rows == [{"response": payload}]
    assert len(calls) == 1
    sql, params = calls[0]
    assert "cache_key = ANY(%s)" in sql
    assert "@>" not in sql  # no containment probe was issued
    # Distinct seasons only, under the canonical store keys
    # ingestion._cfbd_store_key('/games', {'year': season}) writes.
    assert params == (['/games|{"year":2024}',
                       '/games|{"year":2025}'],)


def test_games_payload_rows_probe_fallback_when_exact_key_empty():
    # No rows under the exact keys (key-format drift, unseeded
    # store): the containment-probe read runs exactly as before.
    calls = []

    class _StubCursor:
        def execute(self, sql, params=()):
            calls.append((sql, params))
            self._rows = ([] if "cache_key = ANY" in sql
                          else [{"response": ["scoped"]}])

        def fetchall(self):
            return self._rows

    rows = fr._games_payload_rows(_StubCursor(), [(2025, "Texas A&M")])
    assert rows == [{"response": ["scoped"]}]
    assert len(calls) == 2
    assert "cache_key = ANY" in calls[0][0]
    assert "response @> %s::jsonb" in calls[1][0]


def test_games_payload_rows_probe_fallback_when_exact_key_raises():
    # A failing exact-key read rolls back and falls through to the
    # probes rather than failing the schedule.
    calls = []
    rolled_back = []

    class _StubConn:
        def rollback(self):
            rolled_back.append(True)

    class _StubCursor:
        connection = _StubConn()

        def execute(self, sql, params=()):
            calls.append(sql)
            if "cache_key = ANY" in sql:
                raise RuntimeError("boom")
            self._rows = [{"response": ["scoped"]}]

        def fetchall(self):
            return self._rows

    rows = fr._games_payload_rows(_StubCursor(), [(2025, "Texas A&M")])
    assert rows == [{"response": ["scoped"]}]
    assert len(calls) == 2
    assert rolled_back == [True]


def test_schedule_two_school_player_via_exact_key_read(app, store):
    # End to end through the exact-key primary read: the fake cache
    # serves rows ONLY for the exact-key query, under the canonical
    # keys the seed writes (see the _Cursor cfbd branch), so Dart's
    # two-school schedule resolving at all proves the primary path
    # served it — the probe and unscoped reads return nothing here.
    from data_building.rookie_pipeline import ingestion as ing

    store["archive"].append({
        "id": 42, "player_name": "Jaxson Dart", "position": "QB",
        "school": "Mississippi; USC", "draft_class_year": 2025,
        "sleeper_id": None})
    store["source_data"]["ROOKIE_2025_JAXSON_DART"] = [
        _season_row(2021, "USC", pass_yards=1353, pass_attempts=189),
        _season_row(2024, "Ole Miss", pass_yards=4279,
                    pass_attempts=398),
    ]
    store["cfbd_by_key"] = {
        ing._cfbd_store_key("/games", {"year": 2021}): [
            _cfbd_game(1, 2021, 12, "USC", "UCLA", "2021-11-20")],
        ing._cfbd_store_key("/games", {"year": 2024}): [
            _cfbd_game(2, 2024, 4, "Ole Miss", "Georgia Southern",
                       "2024-09-21"),
            _cfbd_game(3, 2024, 8, "LSU", "Ole Miss", "2024-10-12")],
        # A season he never played: never probed, never served.
        ing._cfbd_store_key("/games", {"year": 2022}): [
            _cfbd_game(4, 2022, 4, "Ole Miss", "Kentucky",
                       "2022-10-01")],
    }
    client = _login(app, "admin-pw")
    sched = client.get(
        "/api/film-room/schedule?player_ref=ARCHIVE_42"
    ).get_json()["schedule"]
    assert [(g["opponent"], g["game_date"], g["season"], g["home"])
            for g in sched["games"]] == [
        ("UCLA", "2021-11-20", 2021, True),
        ("Georgia Southern", "2024-09-21", 2024, True),
        ("LSU", "2024-10-12", 2024, False),
    ]


# ── Schedule: the pipeline self-seed ends the fallback ──────────────────────
#
# The production failure behind the self-seed: the reader and the
# seed script agreed from the start, but the seed was a MANUAL step
# that never ran, so the store held zero /games rows and the picker
# fell back for everyone. The staged pipeline now runs
# ingestion.ensure_cfbd_games_cache as Stage 0. This test drives
# the whole chain with fakes: unseeded store -> fallback; the seed
# fetches each season once and stores it under the canonical key;
# the same payloads then serve Concepcion's real games.

class _SeedCursor:
    """ingestion._persist_connect fake (cfbd_response_cache only)."""

    def __init__(self, store):
        self.store = store
        self._row = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        norm = " ".join(sql.split()).upper()
        if norm.startswith("CREATE TABLE"):
            return
        if norm.startswith("SELECT RESPONSE FROM CFBD_RESPONSE_CACHE"):
            key = params[0]
            self._row = (self.store[key],) if key in self.store else None
            return
        if norm.startswith("INSERT INTO CFBD_RESPONSE_CACHE"):
            self.store[params[0]] = json.loads(params[1])
            return
        raise AssertionError(f"unexpected SQL: {sql}")

    def fetchone(self):
        return self._row


class _SeedConn:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def cursor(self):
        return _SeedCursor(self.store)


class _SeedResp:
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200
        self.reason = "OK"
        self.headers = {}

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_schedule_serves_concepcion_after_self_seed(app, store,
                                                    monkeypatch):
    from data_building.rookie_pipeline import ingestion as ing

    store["live"].append({
        "player_id": "ROOKIE_2026_KC_CONCEPCION",
        "name": "KC Concepcion", "position": "WR",
        "school": "Texas A&M", "draft_class_year": 2026,
        "sleeper_id": None})
    store["source_data"]["ROOKIE_2026_KC_CONCEPCION"] = [
        _season_row(2023, "NC State", receiving_yards=767,
                    receptions=71),
        _season_row(2024, "NC State", receiving_yards=460,
                    receptions=53),
        _season_row(2025, "Texas A&M", receiving_yards=919,
                    receptions=61),
    ]
    client = _login(app, "admin-pw")
    sched = client.get(
        "/api/film-room/schedule?player_ref=ROOKIE_2026_KC_CONCEPCION"
    ).get_json()["schedule"]
    assert sched["games"] == []  # unseeded store: the fallback state

    by_year = {
        2023: [_cfbd_game(14, 2023, 2, "NC State", "Notre Dame",
                          "2023-09-09"),
               _cfbd_game(15, 2023, 13, "NC State", "North Carolina",
                          "2023-11-25")],
        2024: [_cfbd_game(16, 2024, 4, "Clemson", "NC State",
                          "2024-09-21"),
               _cfbd_game(17, 2024, 11, "NC State", "Duke",
                          "2024-11-09")],
        2025: [_cfbd_game(1, 2025, 1, "Texas A&M", "UTSA", "2025-08-30"),
               _cfbd_game(2, 2025, 2, "Texas A&M", "Utah State",
                          "2025-09-06"),
               _cfbd_game(3, 2025, 3, "Notre Dame", "Texas A&M",
                          "2025-09-13"),
               _cfbd_game(10, 2025, 12, "Texas A&M", "South Carolina",
                          "2025-11-15"),
               _cfbd_game(12, 2025, 14, "Texas", "Texas A&M",
                          "2025-11-28")],
    }
    calls = []

    def fake_get(url, headers=None, params=None, timeout=None):
        calls.append(params["year"])
        return _SeedResp(by_year[params["year"]])

    persisted: dict = {}
    monkeypatch.setattr(ing, "_persist_connect",
                        lambda: _SeedConn(persisted))
    monkeypatch.setattr(ing.requests, "get", fake_get)
    monkeypatch.setattr(ing.time, "sleep", lambda _s: None)
    monkeypatch.setattr(ing, "CFBD_NETWORK_CALLS", 0)
    monkeypatch.setattr(ing, "CFBD_STORE_HITS", 0)
    monkeypatch.setattr(ing, "_PERSIST_TABLE_READY", False)
    ing._CFBD_CACHE.clear()
    monkeypatch.setenv("DATABASE_URL", "postgres://fake")
    monkeypatch.delenv("CFBD_PERSIST_STORE", raising=False)
    monkeypatch.delenv("CFBD_CALL_BUDGET", raising=False)

    out = ing.ensure_cfbd_games_cache([2023, 2024, 2025])
    assert {s: v["status"] for s, v in out.items()} == {
        2023: "fetched", 2024: "fetched", 2025: "fetched"}
    assert sorted(calls) == [2023, 2024, 2025]  # one call per season

    # What the seed stored is exactly what the reader reads.
    store["cfbd"] = [
        persisted[ing._cfbd_store_key("/games", {"year": y})]
        for y in (2023, 2024, 2025)]
    sched = client.get(
        "/api/film-room/schedule?player_ref=ROOKIE_2026_KC_CONCEPCION"
    ).get_json()["schedule"]
    assert [(g["opponent"], g["game_date"], g["season"], g["home"])
            for g in sched["games"]] == [
        ("Notre Dame", "2023-09-09", 2023, True),
        ("North Carolina", "2023-11-25", 2023, True),
        ("Clemson", "2024-09-21", 2024, False),
        ("Duke", "2024-11-09", 2024, True),
        ("UTSA", "2025-08-30", 2025, True),
        ("Utah State", "2025-09-06", 2025, True),
        ("Notre Dame", "2025-09-13", 2025, False),
        ("South Carolina", "2025-11-15", 2025, True),
        ("Texas", "2025-11-28", 2025, False),
    ]

    # A second seed run is all store hits: no season is ever rebought.
    calls.clear()
    out = ing.ensure_cfbd_games_cache([2023, 2024, 2025])
    assert {s: v["status"] for s, v in out.items()} == {
        2023: "stored", 2024: "stored", 2025: "stored"}
    assert calls == []


# ── Drag reorder (adds class; play_number is the serving order) ──

def _play_ids(client, cid):
    detail = client.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    return [p["id"] for p in detail["games"][0]["plays"]]


def test_reorder_persists_and_renumbers(app, store):
    client = _login(app, "admin-pw")
    cid, game_ids = _chart(client, [3])
    gid = game_ids[0]
    ids = _play_ids(client, cid)
    assert len(ids) == 3
    new_order = [ids[2], ids[0], ids[1]]
    resp = client.post(f"/api/film-room/games/{gid}/plays/reorder",
                       json={"play_ids": new_order})
    assert resp.status_code == 200, resp.get_json()
    assert [p["id"] for p in resp.get_json()["plays"]] == new_order
    assert [p["play_number"] for p in resp.get_json()["plays"]] == [1, 2, 3]
    # The stored rows renumbered, and the charting serves the new order.
    assert [store["plays"][pid]["play_number"] for pid in new_order] == [1, 2, 3]
    assert _play_ids(client, cid) == new_order


def test_reorder_serves_the_same_order_to_both_scouts(app, store):
    kaedon = _login(app, "admin-pw")
    cid, game_ids = _chart(kaedon, [3])
    gid = game_ids[0]
    ids = _play_ids(kaedon, cid)
    resp = kaedon.post(f"/api/film-room/games/{gid}/plays/reorder",
                       json={"play_ids": [ids[1], ids[2], ids[0]]})
    assert resp.status_code == 200
    grader2 = _login(app, "pw-two")
    preview = grader2.get(
        "/api/film-room/charting?player_ref=p1").get_json()["charting"]
    served = [p["id"] for p in preview["games"][0]["plays"]]
    assert served == [ids[1], ids[2], ids[0]]
    assert [p["play_number"] for p in preview["games"][0]["plays"]] == [1, 2, 3]


def test_reorder_allowed_under_completion_while_edit_stays_frozen(
        app, store):
    kaedon = _login(app, "admin-pw")
    cid, game_ids = _chart(kaedon, [3])
    gid = game_ids[0]
    ids = _play_ids(kaedon, cid)
    resp = kaedon.post(f"/api/film-room/games/{gid}/complete", json={})
    assert resp.status_code == 200
    grader2 = _login(app, "pw-two")
    # The carve-out: reordering is in the adds class — it succeeds
    # for the other scout even with Kaedon's completion standing.
    resp = grader2.post(f"/api/film-room/games/{gid}/plays/reorder",
                        json={"play_ids": [ids[2], ids[1], ids[0]]})
    assert resp.status_code == 200, resp.get_json()
    # A content edit under the same completion still 409s.
    resp = grader2.patch(f"/api/film-room/plays/{ids[0]}",
                         json={"down": 3})
    assert resp.status_code == 409
    # And the completer can reorder too.
    resp = kaedon.post(f"/api/film-room/games/{gid}/plays/reorder",
                       json={"play_ids": ids})
    assert resp.status_code == 200


def test_reorder_rejects_partial_foreign_and_unknown(app, store):
    kaedon = _login(app, "admin-pw")
    cid, game_ids = _chart(kaedon, [2, 2])
    gid, gid2 = game_ids
    ids = _play_ids(kaedon, cid)
    other = kaedon.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    other_ids = [p["id"] for p in other["games"][1]["plays"]]
    # A subset of the game's plays.
    resp = kaedon.post(f"/api/film-room/games/{gid}/plays/reorder",
                       json={"play_ids": ids[:1]})
    assert resp.status_code == 400
    # A play from another game mixed in.
    resp = kaedon.post(f"/api/film-room/games/{gid}/plays/reorder",
                       json={"play_ids": ids + other_ids[:1]})
    assert resp.status_code == 400
    # A duplicate.
    resp = kaedon.post(f"/api/film-room/games/{gid}/plays/reorder",
                       json={"play_ids": [ids[0], ids[0]]})
    assert resp.status_code == 400
    # Unknown game.
    resp = kaedon.post("/api/film-room/games/999999/plays/reorder",
                       json={"play_ids": ids})
    assert resp.status_code == 404
    # Nothing moved.
    assert _play_ids(kaedon, cid) == ids


def test_charting_header_is_one_line(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # The "charting as" suffix is gone from the title entirely.
    assert "charting as" not in body
    # Name, meta, position switcher and the save state share one
    # header line inside the player card.
    assert '<div class="fr-player-line">' in body
    line = body.split('<div class="fr-player-line">', 1)[1]
    line = line.split("</section>", 1)[0]
    assert 'id="frPlayerTitle"' in line
    assert 'id="frPlayerMeta"' in line
    assert 'class="fr-pos-switch"' in line
    assert 'id="frSaved"' in line
    # The title carries the name only; the meta is built by the
    # shared helper (charted position, live counts, pluralized).
    assert "$('#frPlayerTitle').textContent=c.player_name;" in body
    assert "function frMetaText(c){" in body
    assert "$('#frPlayerMeta').textContent=frMetaText(c);" in body
    assert "$('#frPlayerMeta').textContent=frMetaText(frCharting);" \
        in body


def test_charting_header_phone_two_rows(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # On the phone the one-line header becomes two compact rows in
    # the same block (name + Saved, then meta + switcher) instead of
    # crushing every part below legibility: the name keeps the
    # card-head size untruncated and nothing drops under 11px.
    phone = body.split("@media (max-width:640px)", 1)[1]
    assert "grid-template-areas:'name saved' 'meta switch'" in phone
    assert ".fr-player-name{font-size:16px;grid-area:name" in phone
    assert ".fr-player-meta{font-size:11px" in phone
    assert ".fr-pos-btn{padding:8px 6px;font-size:11px}" in phone
    assert ".fr-saved{font-size:12px;grid-area:saved" in phone
    # The crushed one-line phone sizes are gone.
    assert "font-size:9.5px" not in body
    assert ".fr-player-meta{font-size:10px" not in body
    assert ".fr-saved{font-size:10px}" not in body


def test_charting_page_carries_undo_and_drag(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    assert 'id="frUndoBtn"' in body
    # Exactly one Undo button, and it renders inside the play
    # grid's first header cell (the pinned zone), not the player
    # card — the card's saved row carries no button anymore.
    assert body.count('id="frUndoBtn"') == 1
    assert '<th><button type="button" class="fr-undo-chip" ' \
        'id="frUndoBtn"' in body
    assert "frUndoStack" in body
    assert "frStartDrag" in body
    assert 'class="fr-drag"' in body  # the grip handle, in the row template
    assert "/plays/reorder" in body
    # The Distance list leads with Goal (after the blank), from the
    # DISTANCES constant the page injects.
    assert fr.DISTANCES[:2] == ["", "Goal"]
    assert fr.DISTANCES[-1] == "30"


# ── Custom dropdowns (CSD port) ─────────────────────────────────────
#
# The charting page does not load app.js, so the site's custom
# select component is ported into the page: the native select stays
# as the hidden value store inside .csd-wrap, and the trigger + the
# fixed-position list carry the interaction for the seven dropdown
# fields (Down, Distance, Type, Context, Result on every play row;
# Opponent and Film source on the game header).

def test_charting_controls_render_custom_dropdowns(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # The ported enhancer and its stylesheet are on the page.
    assert "__brCustomSelectInstalled" in body
    assert "window.initCustomSelects" in body
    assert "csd-trigger" in body and "csd-list" in body
    # The native select is never the visible control: it is hidden
    # inside its wrap, and the menu layer is fixed-positioned so the
    # grid's scroll window can never clip it.
    assert ".csd-wrap > select{display:none!important" in body
    assert ".csd-list{position:fixed" in body
    # The seven fields: the five play-row selects (built per row)
    # and the two game-header selects.
    for field in ("down", "distance", "play_type", "play_context",
                  "play_result"):
        assert f"selHtml('{field}'" in body
    assert 'id="frOpp"' in body and 'id="frSource"' in body
    # Rows are enhanced in place after every grid render.
    assert "window.initCustomSelects(wrap)" in body
    # A pick writes the select's value and fires its own change
    # event, so the autosave path is the native one, unchanged.
    assert "sel.dispatchEvent(new Event('change',{bubbles:true}))" in body
    assert "tr.querySelectorAll('select')" in body  # change binding
    assert "tr.querySelectorAll('select,input')" in body  # payload
    # The menu closes on scroll/resize rather than trailing its row.
    assert "openWrap._csdClose(true)" in body
    # The grid's per-field widths ride on the wraps, so the columns
    # keep their exact sizes with the selects hidden.
    assert '.fr-play-table .csd-wrap:has(> select[data-field="down"])' \
        '{width:72px}' in body
    assert '.fr-play-table .csd-wrap:has(> select[data-field=' \
        '"play_result"]){width:198px}' in body
    # The add-game fields are full-width wraps, like the site's
    # full-width CSD contexts.
    assert ".fr-field .csd-wrap{display:block;width:100%}" in body


def test_custom_dropdown_locks_disable_the_trigger(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # Locked rows still render their selects disabled (the lock
    # inputs are unchanged) ...
    assert "(locked?' disabled':'')" in body
    # ... and the enhancer mirrors the disabled state onto the
    # visible trigger, closing any open menu.
    assert "trigger.disabled=!!sel.disabled" in body
    assert ".csd-trigger:disabled{cursor:not-allowed;opacity:.55}" in body
    # The locked / frozen dimming lands on the trigger too.
    assert ".fr-play-table tr.fr-locked .csd-trigger" in body
    assert ".fr-play-table tr.fr-frozen .csd-trigger" in body
    # Undo restores the select's value and re-syncs the trigger's
    # label through the wrap.
    assert "cw._csdSync()" in body
    assert "wrap._csdSync=sync" in body


def test_marks_group_has_no_native_title_tooltip(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # The marks group carried title="<trait>", so hovering a mark
    # showed the browser's native tooltip next to the custom
    # descriptor tooltip. The title is gone; the trait name rides
    # as the group's aria-label instead (it is the keyboard focus
    # target for mark entry).
    assert "data-trait=\"'+esc(t)+'\" title=" not in body
    assert "data-trait=\"'+esc(t)+'\" aria-label=\"'+esc(t)+'\"" in body
    # The custom descriptor tooltip wiring is untouched: the tip
    # element, its binder on every marks group, and the show path.
    assert 'id="frMarkTip"' in body
    assert "frBindMarkTip(group)" in body
    assert "frShowMarkTip" in body
    # Unrelated titles stay: the renumber button has no competing
    # custom tooltip.
    assert 'title="Set the game number for this play"' in body


# ── Game-number anchor (migration 082) ─────────────────────────────
#
# Rows are anchored to the game's real sequence: every play carries
# its game number, the grid displays it, and the holes between
# charted numbers are visible to every scout as "not charted" gaps.

def _numbers(client, cid, game_idx=0):
    detail = client.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    return [(p["id"], p["game_number"], p["play_number"])
            for p in detail["games"][game_idx]["plays"]]


def _chart_gapped(client):
    """One game charted at game numbers 1, 2, 5 — the first scout
    skipped 3 and 4 (the player was out). Returns (cid, gid, ids)
    with ids in game-number order."""
    charting = client.post(
        "/api/film-room/chartings", json={"player_ref": "p1"}).get_json()
    cid = charting["charting"]["charting_id"]
    game = client.post(f"/api/film-room/chartings/{cid}/games", json={
        "opponent": "Rival U", "game_date": "2026-09-05",
        "film_source": "Broadcast"}).get_json()["game"]
    gid = game["id"]
    starter = game["plays"][0]
    assert starter["game_number"] == 1 and starter["play_number"] == 1
    p2 = client.post(f"/api/film-room/games/{gid}/plays",
                     json={}).get_json()["play"]
    assert p2["game_number"] == 2  # suggested: highest charted + 1
    p5 = client.post(f"/api/film-room/games/{gid}/plays",
                     json={"game_number": 5}).get_json()["play"]
    assert p5["game_number"] == 5
    return cid, gid, [starter["id"], p2["id"], p5["id"]]


def test_migration_082_backfill_shape():
    # The migration adds the column, backfills from the play_number
    # ORDER within each game (a dense rank, so a pre-migration
    # delete leaves no phantom gap), and hardens one-number-per-
    # game with a unique index.
    import pathlib
    sql = (pathlib.Path(__file__).resolve().parent.parent
           / "migrations" / "082_film_game_number.sql").read_text()
    assert "ADD COLUMN IF NOT EXISTS game_number INTEGER" in sql
    assert "ROW_NUMBER() OVER" in sql
    assert "PARTITION BY game_id" in sql
    assert "ORDER BY play_number ASC, id ASC" in sql
    assert "p.game_number IS NULL" in sql
    assert "UNIQUE INDEX IF NOT EXISTS idx_film_plays_game_number" in sql
    assert "ON film_plays (game_id, game_number)" in sql


def test_migration_084_situation_split_backfill():
    # The migration adds the two axis columns and maps every stored
    # situation value onto exactly one (Type, Context) pair: type
    # values keep their Type with Context Open field; zone/clock
    # values become Type Standard with the value as Context. The
    # old column stays (never dropped, never written again).
    import pathlib
    sql = (pathlib.Path(__file__).resolve().parent.parent
           / "migrations" / "084_film_situation_split.sql").read_text()
    assert "ADD COLUMN IF NOT EXISTS play_type TEXT NOT NULL DEFAULT ''" in sql
    assert "ADD COLUMN IF NOT EXISTS play_context TEXT NOT NULL DEFAULT ''" in sql
    type_map = {"Standard": "Standard", "Play-action": "Play-action",
                "RPO": "RPO", "Screen": "Screen",
                "Deep shot": "Deep shot", "Red zone": "Standard",
                "Goal line": "Standard", "Two-minute": "Standard"}
    ctx_map = {"Standard": "Open field", "Play-action": "Open field",
               "RPO": "Open field", "Screen": "Open field",
               "Deep shot": "Open field", "Red zone": "Red zone",
               "Goal line": "Goal line", "Two-minute": "Two-minute"}
    for old, new in type_map.items():
        assert f"WHEN '{old}' THEN '{new}'" in sql
    for old, new in ctx_map.items():
        assert f"WHEN '{old}' THEN '{new}'" in sql
    # Blank stays blank in both, and a re-run never clobbers rows
    # the split (or a scout since) already filled.
    assert "WHERE situation IS NOT NULL AND situation <> ''" in sql
    assert "AND play_type = '' AND play_context = ''" in sql
    assert "DROP COLUMN" not in sql


def test_create_play_suggestion_gap_fill_and_order(app, store):
    client = _login(app, "admin-pw")
    cid, gid, ids = _chart_gapped(client)
    # Serving order is game-number order, play_number the dense rank.
    assert _numbers(client, cid) == [
        (ids[0], 1, 1), (ids[1], 2, 2), (ids[2], 5, 3)]
    # No body: the suggestion is the next number after the highest.
    p6 = client.post(f"/api/film-room/games/{gid}/plays",
                     json={}).get_json()["play"]
    assert p6["game_number"] == 6 and p6["play_number"] == 4
    # A typed gap number lands IN the gap, in place.
    resp = client.post(f"/api/film-room/games/{gid}/plays",
                       json={"game_number": 3})
    assert resp.status_code == 201, resp.get_json()
    p3 = resp.get_json()["play"]
    assert p3["game_number"] == 3 and p3["play_number"] == 3
    assert _numbers(client, cid) == [
        (ids[0], 1, 1), (ids[1], 2, 2), (p3["id"], 3, 3),
        (ids[2], 5, 4), (p6["id"], 6, 5)]
    # Stored rows agree.
    assert store["plays"][ids[2]]["game_number"] == 5
    assert store["plays"][ids[2]]["play_number"] == 4


def test_create_play_duplicate_and_invalid_numbers_rejected(app, store):
    client = _login(app, "admin-pw")
    cid, gid, ids = _chart_gapped(client)
    resp = client.post(f"/api/film-room/games/{gid}/plays",
                       json={"game_number": 2})
    assert resp.status_code == 400
    assert "Play 2 is already charted in this game" \
        in resp.get_json()["error"]
    for bad in (0, -3, "four", 2.5, True):
        resp = client.post(f"/api/film-room/games/{gid}/plays",
                           json={"game_number": bad})
        assert resp.status_code == 400, bad
    # Nothing was added by the rejected posts.
    assert len(_numbers(client, cid)) == 3


def test_create_play_carry_forward(app, store):
    client = _login(app, "admin-pw")
    cid, gid, ids = _chart_gapped(client)
    # Plays charted at 1, 2, 5. Set distinct axes on 2 and 5.
    assert client.patch(f"/api/film-room/plays/{ids[1]}", json={
        "play_type": "Play-action", "play_context": "Red zone"}
    ).status_code == 200
    assert client.patch(f"/api/film-room/plays/{ids[2]}", json={
        "play_type": "Screen", "play_context": "Two-minute"}
    ).status_code == 200
    # Append (no number): carries from the highest charted play (5).
    p6 = client.post(f"/api/film-room/games/{gid}/plays",
                     json={}).get_json()["play"]
    assert p6["game_number"] == 6
    assert p6["play_type"] == "Screen"
    assert p6["play_context"] == "Two-minute"
    # Gap fill at 3: carries from the play BEFORE the gap (2), not
    # from the play after it (5).
    p3 = client.post(f"/api/film-room/games/{gid}/plays",
                     json={"game_number": 3}).get_json()["play"]
    assert p3["play_type"] == "Play-action"
    assert p3["play_context"] == "Red zone"
    # The carried values are stored, not just returned.
    assert store["plays"][p3["id"]]["play_type"] == "Play-action"
    assert store["plays"][p3["id"]]["play_context"] == "Red zone"
    # And they are only starting values: the scout can change them,
    # and the change does not reach back to the source play.
    resp = client.patch(f"/api/film-room/plays/{p3['id']}", json={
        "play_type": "Broken play", "play_context": "Goal line"})
    assert resp.status_code == 200
    play = resp.get_json()["play"]
    assert play["play_type"] == "Broken play"
    assert play["play_context"] == "Goal line"
    assert store["plays"][ids[1]]["play_type"] == "Play-action"
    # The charting payload serves the new fields on every play.
    detail = client.get(
        f"/api/film-room/chartings/{cid}").get_json()["charting"]
    served = {p["id"]: p for p in detail["games"][0]["plays"]}
    assert served[p3["id"]]["play_type"] == "Broken play"
    assert served[p3["id"]]["play_context"] == "Goal line"
    assert "situation" not in served[p3["id"]]


def test_create_play_no_preceding_play_starts_blank(app, store):
    client = _login(app, "admin-pw")
    cid, gid, ids = _chart_gapped(client)
    # A fresh game on the same charting: its starter has no
    # preceding play in ITS game, so nothing carries across games.
    game2 = client.post(f"/api/film-room/chartings/{cid}/games", json={
        "opponent": "Other U", "game_date": "2026-09-12",
        "film_source": "Broadcast"}).get_json()["game"]
    starter2 = game2["plays"][0]
    assert starter2["play_type"] == "" and starter2["play_context"] == ""


def test_play_axes_validation_over_the_api(app, store):
    client = _login(app, "admin-pw")
    cid, gid, ids = _chart_gapped(client)
    # Each axis rejects the other axis's values and off-vocabulary
    # values, with the same 400 the old situation validation gave.
    for bad in ({"play_type": "Red zone"}, {"play_type": "Shotgun"},
                {"play_context": "Play-action"},
                {"play_context": "Midfield"}):
        resp = client.patch(f"/api/film-room/plays/{ids[0]}", json=bad)
        assert resp.status_code == 400, bad
    # The new Broken play type is accepted.
    resp = client.patch(f"/api/film-room/plays/{ids[0]}", json={
        "play_type": "Broken play", "play_context": "Open field"})
    assert resp.status_code == 200
    assert resp.get_json()["play"]["play_type"] == "Broken play"


def test_renumber_moves_the_play_and_resequences(app, store):
    client = _login(app, "admin-pw")
    cid, gid, ids = _chart_gapped(client)
    # Move the play charted at 5 back to 4: order and ranks follow.
    resp = client.patch(f"/api/film-room/plays/{ids[2]}",
                        json={"game_number": 4})
    assert resp.status_code == 200, resp.get_json()
    play = resp.get_json()["play"]
    assert play["game_number"] == 4 and play["play_number"] == 3
    assert _numbers(client, cid) == [
        (ids[0], 1, 1), (ids[1], 2, 2), (ids[2], 4, 3)]
    # Renumbering to the number it already has is a no-op save.
    resp = client.patch(f"/api/film-room/plays/{ids[2]}",
                        json={"game_number": 4})
    assert resp.status_code == 200


def test_renumber_rejects_duplicates_and_bad_values(app, store):
    client = _login(app, "admin-pw")
    cid, gid, ids = _chart_gapped(client)
    resp = client.patch(f"/api/film-room/plays/{ids[0]}",
                        json={"game_number": 5})
    assert resp.status_code == 400
    assert "Play 5 is already charted in this game" \
        in resp.get_json()["error"]
    for bad in (0, -1, "x", None):
        resp = client.patch(f"/api/film-room/plays/{ids[0]}",
                            json={"game_number": bad})
        assert resp.status_code == 400, bad
    assert _numbers(client, cid) == [
        (ids[0], 1, 1), (ids[1], 2, 2), (ids[2], 5, 3)]


def test_renumber_is_frozen_under_a_completion(app, store):
    kaedon = _login(app, "admin-pw")
    cid, gid, ids = _chart_gapped(kaedon)
    resp = kaedon.post(f"/api/film-room/games/{gid}/complete", json={})
    assert resp.status_code == 200
    grader2 = _login(app, "pw-two")
    # A renumber is a structure edit: frozen for BOTH scouts while
    # any completion stands, exactly like a down/distance edit.
    resp = grader2.patch(f"/api/film-room/plays/{ids[2]}",
                         json={"game_number": 4})
    assert resp.status_code == 409
    resp = kaedon.patch(f"/api/film-room/plays/{ids[2]}",
                        json={"game_number": 4})
    assert resp.status_code == 409
    # The completer's reopen unfreezes it.
    resp = kaedon.post(f"/api/film-room/games/{gid}/reopen", json={})
    assert resp.status_code == 200
    resp = grader2.patch(f"/api/film-room/plays/{ids[2]}",
                         json={"game_number": 4})
    assert resp.status_code == 200, resp.get_json()
    assert _numbers(kaedon, cid) == [
        (ids[0], 1, 1), (ids[1], 2, 2), (ids[2], 4, 3)]


def test_drag_preserves_the_game_number_set(app, store):
    client = _login(app, "admin-pw")
    cid, gid, ids = _chart_gapped(client)
    # Drag the play at game 5 to the front: the plays exchange
    # slots, the number SET {1, 2, 5} never changes.
    resp = client.post(f"/api/film-room/games/{gid}/plays/reorder",
                       json={"play_ids": [ids[2], ids[0], ids[1]]})
    assert resp.status_code == 200, resp.get_json()
    plays = resp.get_json()["plays"]
    assert [(p["id"], p["play_number"], p["game_number"])
            for p in plays] == [
        (ids[2], 1, 1), (ids[0], 2, 2), (ids[1], 3, 5)]
    assert sorted(store["plays"][pid]["game_number"] for pid in ids) \
        == [1, 2, 5]
    # Served order is the new game-number order.
    assert _numbers(client, cid) == [
        (ids[2], 1, 1), (ids[0], 2, 2), (ids[1], 5, 3)]


def test_second_scout_sees_identical_numbers_and_gaps(app, store):
    kaedon = _login(app, "admin-pw")
    cid, gid, ids = _chart_gapped(kaedon)
    grader2 = _login(app, "pw-two")
    preview = grader2.get(
        "/api/film-room/charting?player_ref=p1").get_json()["charting"]
    served = [(p["id"], p["game_number"])
              for p in preview["games"][0]["plays"]]
    assert served == [(ids[0], 1), (ids[1], 2), (ids[2], 5)]
    # The gap the second scout must see — plays 3 and 4 uncharted —
    # is exactly the hole in the served numbers.
    nums = [n for _pid, n in served]
    gaps = [(a + 1, b - 1) for a, b in zip([0] + nums, nums)
            if b - a > 1]
    assert gaps == [(3, 4)]


def test_charting_page_carries_the_anchor_ui(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # Gap lines: singular and plural wording, an add affordance at
    # the first missing number, and no trailing-gap concept.
    assert "frGapRowHtml" in body
    assert "'Play '+from+' not charted'" in body
    assert "'Plays '+from+" in body and "not charted" in body
    assert 'class="fr-gap-add"' in body
    assert "Add play '+from+'" in body
    # The # cell shows the game number and is the renumber control.
    assert 'data-renum="' in body
    assert "frStartRenumber" in body
    assert "game_number" in body
    # The Add play bar carries the editable suggested number.
    assert 'id="frAddNum"' in body


# ── Type/Context rep counts (grade context in the grades panel) ─────

def test_compute_grades_axes_breakdown():
    pos = "WR"
    t0, t1 = fr.TRAITS["WR"][0], fr.TRAITS["WR"][1]
    marks = [
        {t0: 1}, {t0: 1}, {t0: 0},        # Standard x3
        {t0: 2}, {t0: -1},                # Play-action x2
        {t0: 1},                          # Broken play x1
        {t0: 1},                          # blank both axes: pool only
        {t1: 1},                          # other trait only
        {t0: 5},                          # out of range: excluded
        {t0: 1},                          # no axes recorded: pool only
        {t0: 1},                          # off-vocabulary: pool only
    ]
    axes = [("Standard", "Open field"), ("Standard", "Open field"),
            ("Standard", "Red zone"), ("Play-action", "Open field"),
            ("Play-action", "Goal line"), ("Broken play", "Two-minute"),
            ("", ""), ("Screen", "Open field"),
            ("Standard", "Open field"), None, ("Shotgun", "Mars")]
    out = fr.compute_grades(pos, marks, axes)
    rows = {t["trait"]: t for t in out["traits"]}
    # Exact per-axis counts, canonical PLAY_TYPES / PLAY_CONTEXTS
    # order, zero-count values omitted; the blank, unrecorded, and
    # off-vocabulary plays and the out-of-range mark count toward
    # nothing here, and the other trait's play never enters this
    # trait's breakdown. The two axes count independently: a
    # Play-action play in the Goal line buckets on both.
    assert rows[t0]["play_types"] == [
        {"play_type": "Standard", "count": 3},
        {"play_type": "Play-action", "count": 2},
        {"play_type": "Broken play", "count": 1},
    ]
    assert rows[t0]["play_contexts"] == [
        {"play_context": "Open field", "count": 3},
        {"play_context": "Red zone", "count": 1},
        {"play_context": "Goal line", "count": 1},
        {"play_context": "Two-minute", "count": 1},
    ]
    assert rows[t0]["plays_charted"] == 9  # 6 bucketed + 3 unbucketed
    # A trait marked on one play shows single-entry lines.
    assert rows[t1]["play_types"] == [{"play_type": "Screen", "count": 1}]
    assert rows[t1]["play_contexts"] == [
        {"play_context": "Open field", "count": 1}]
    assert rows[t1]["plays_charted"] == 1
    # A trait with no marks carries empty breakdowns.
    assert rows[fr.TRAITS["WR"][2]]["play_types"] == []
    assert rows[fr.TRAITS["WR"][2]]["play_contexts"] == []
    # Grades are byte-identical to the no-axes call: the breakdowns
    # are added keys on each trait row, nothing else.
    base = fr.compute_grades(pos, marks)
    assert all("play_types" not in t and "play_contexts" not in t
               for t in base["traits"])
    stripped = [{k: v for k, v in t.items()
                  if k not in ("play_types", "play_contexts")}
                for t in out["traits"]]
    assert stripped == base["traits"]
    assert {k: v for k, v in out.items() if k != "traits"} == \
        {k: v for k, v in base.items() if k != "traits"}


def test_axes_breakdown_is_per_scout(app, store):
    owner = _login(app, "admin-pw")
    trait, other = fr.TRAITS["QB"][0], fr.TRAITS["QB"][1]
    cid = owner.post("/api/film-room/chartings",
                     json={"player_ref": "p1"}).get_json()["charting"]["charting_id"]
    game = owner.post(f"/api/film-room/chartings/{cid}/games", json={
        "opponent": "Rival U", "game_date": "2026-09-05",
        "film_source": "Broadcast"}).get_json()["game"]
    gid = game["id"]
    starter = (game.get("plays") or [None])[0]
    plan = [(("Standard", "Open field"), {trait: 1}),
            (("Standard", "Open field"), {trait: 1}),
            (("Standard", "Red zone"), {trait: 0}),
            (("Screen", "Open field"), {other: 2})]
    play_ids = []
    for i, ((ptype, pctx), mk) in enumerate(plan):
        if i == 0 and starter:
            play = starter
        else:
            play = owner.post(f"/api/film-room/games/{gid}/plays",
                              json={}).get_json()["play"]
        play_ids.append(play["id"])
        resp = owner.patch(f"/api/film-room/plays/{play['id']}",
                           json={"play_type": ptype,
                                 "play_context": pctx, "marks": mk})
        assert resp.status_code == 200
    # The second scout marks two of the same plays: the breakdowns
    # must stay separate, each scout seeing only his own pool.
    scout = _login(app, "pw-two")
    assert scout.patch(f"/api/film-room/plays/{play_ids[0]}",
                       json={"marks": {trait: -2}}).status_code == 200
    assert scout.patch(f"/api/film-room/plays/{play_ids[3]}",
                       json={"marks": {trait: 2}}).status_code == 200

    mine = owner.get(f"/api/film-room/chartings/{cid}").get_json()["charting"]
    rows = {t["trait"]: t for t in mine["grades"]["traits"]}
    assert rows[trait]["plays_charted"] == 3
    assert rows[trait]["play_types"] == [
        {"play_type": "Standard", "count": 3}]
    assert rows[trait]["play_contexts"] == [
        {"play_context": "Open field", "count": 2},
        {"play_context": "Red zone", "count": 1},
    ]
    assert rows[other]["play_types"] == [
        {"play_type": "Screen", "count": 1}]
    assert rows[other]["play_contexts"] == [
        {"play_context": "Open field", "count": 1}]

    theirs = scout.get("/api/film-room/charting?player_ref=p1").get_json()["charting"]
    rows2 = {t["trait"]: t for t in theirs["grades"]["traits"]}
    assert rows2[trait]["plays_charted"] == 2
    assert rows2[trait]["play_types"] == [
        {"play_type": "Standard", "count": 1},
        {"play_type": "Screen", "count": 1},
    ]
    assert rows2[trait]["play_contexts"] == [
        {"play_context": "Open field", "count": 2}]
    assert rows2[other]["plays_charted"] == 0
    assert rows2[other]["play_types"] == []
    assert rows2[other]["play_contexts"] == []


def test_grades_panel_renders_the_axes_lines(app):
    client = _login(app, "admin-pw")
    body = client.get("/admin/scouting").get_data(as_text=True)
    # The muted breakdown lines under each trait's grade/count, one
    # per axis, built from the payload's per-trait counts in order,
    # entries joined exactly as "Standard 18 · Play-action 4".
    assert ".fr-trait-sits{font-size:12px" in body
    assert "'<div class=\"fr-trait-sits\">'" in body
    assert "t.play_types.map(s=>esc(s.play_type)+' '+s.count)" in body
    assert "t.play_contexts.map(s=>esc(s.play_context)+' '+s.count)" in body
    assert ".join(' · ')" in body
