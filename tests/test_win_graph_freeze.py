"""Win % graph forever freeze (Kaedon, 2026-12-29).

A finished matchup's graph must survive Sleeper's Tuesday state-week
rollover and the ScoreZone play store's 7-day prune. The endpoint
freezes the first successful FINAL build (payload-shaped, keyed by
platform/league/season/week/both roster ids); while plays still exist a
rebuild overwrites the freeze, once they are gone the freeze serves,
and live graphs are never frozen.

Endpoint tests reuse the test_win_prob_graph harness shape: the play
payloads match utils.scorezone.extract_pbp_plays rows, scoring runs
through the real model, and the freeze store is an in-memory fake
patched onto dashboard_services.win_graph_freeze.
"""
from __future__ import annotations

import datetime
import json

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

from zoneinfo import ZoneInfo

from dashboard_services import win_graph_freeze as freeze
from dashboard_services import win_prob_graph as wpg

_ET = ZoneInfo("America/New_York")

SCORING = {
    "pass_yd": 0.04, "pass_td": 4, "pass_int": -2,
    "rush_yd": 0.1, "rush_td": 6,
    "rec": 1, "rec_yd": 0.1, "rec_td": 6,
}


def _ts(day: int, hour: int, minute: int) -> float:
    return datetime.datetime(2026, 9, day, hour, minute, tzinfo=_ET).timestamp()


def _starter(pid, name, pos, nfl):
    return {"pid": pid, "name": name, "pos": pos, "nfl": nfl}


LEFT = [
    _starter("LQB", "Left QB", "QB", "KC"),
    _starter("LRB", "Left RB", "RB", "KC"),
    _starter("LWR", "Left WR", "WR", "KC"),
    _starter("LTE", "Left TE", "TE", "KC"),
]
RIGHT = [
    _starter("RQB", "Right QB", "QB", "BUF"),
    _starter("RRB", "Right RB", "RB", "BUF"),
    _starter("RWR", "Right WR", "WR", "BUF"),
    _starter("RTE", "Right TE", "TE", "BUF"),
]
PROJ = {p["pid"]: v for p, v in zip(LEFT + RIGHT, [20, 15, 14, 10, 20, 15, 14, 10])}

_GAME = "20260927_KC@BUF"


def _play(play_id, seq, ts, quarter, clock, pid, name, team, stat_line,
          text="play", is_td=False):
    return {
        "play_id": play_id, "seq": seq, "game_id": _GAME,
        "quarter": quarter, "clock": clock, "down": "1", "distance": "10",
        "yard_line": "BUF 25", "play_text": text, "pid": pid, "name": name,
        "team": team, "stat_line": stat_line, "is_td": is_td,
        "_observed_ts": ts,
    }


def _comeback_plays():
    return [
        _play("p1", 1, _ts(27, 13, 2), "1", "13:00", "LQB", "Left QB", "KC",
              {"pass_yds": 12, "pass_cmp": 1, "pass_att": 1}, "complete 12"),
        _play("p1", 1, _ts(27, 13, 2), "1", "13:00", "LWR", "Left WR", "KC",
              {"rec": 1, "rec_yds": 12}, "complete 12"),
        _play("p2", 2, _ts(27, 15, 50), "3", "2:00", "RQB", "Right QB", "BUF",
              {"pass_yds": 40, "pass_td": 1, "pass_cmp": 1, "pass_att": 1},
              "deep TD pass", is_td=True),
        _play("p2", 2, _ts(27, 15, 50), "3", "2:00", "RWR", "Right WR", "BUF",
              {"rec": 1, "rec_yds": 40, "rec_td": 1}, "deep TD pass", is_td=True),
        _play("p3", 3, _ts(27, 16, 14), "4", "0:10", "LQB", "Left QB", "KC",
              {"pass_yds": 60, "pass_td": 1, "pass_cmp": 1, "pass_att": 1},
              "bomb TD", is_td=True),
        _play("p3", 3, _ts(27, 16, 14), "4", "0:10", "LWR", "Left WR", "KC",
              {"rec": 1, "rec_yds": 60, "rec_td": 1}, "bomb TD", is_td=True),
    ]


# ── freeze store fake ───────────────────────────────────────────────────

class _FakeStore:
    def __init__(self):
        self.rows = {}

    def get(self, platform, league_id, season, week, left_rid, right_rid):
        return self.rows.get(
            (platform, str(league_id), int(season), int(week),
             str(left_rid), str(right_rid)))

    def put(self, platform, league_id, season, week, left_rid, right_rid,
            payload):
        if not isinstance(payload, dict) or not payload.get("available"):
            return False
        if payload.get("live"):
            return False
        self.rows[(platform, str(league_id), int(season), int(week),
                   str(left_rid), str(right_rid))] = payload
        return True


@pytest.fixture()
def fake_store(monkeypatch):
    store = _FakeStore()
    monkeypatch.setattr(freeze, "get_freeze", store.get)
    monkeypatch.setattr(freeze, "put_freeze", store.put)
    return store


# ── freeze module guards (no DB needed: refusals happen pre-query) ─────

def test_put_freeze_refuses_live_and_unavailable_payloads():
    key = ("sleeper", "L1", 2026, 4, "1", "2")
    assert freeze.put_freeze(*key, {"available": True, "live": True}) is False
    assert freeze.put_freeze(*key, {"available": False, "points": []}) is False
    assert freeze.put_freeze(*key, None) is False
    assert freeze.put_freeze("sleeper", "", 2026, 4, "1", "2",
                             {"available": True}) is False


def test_freeze_module_roundtrip_with_fake_conn(monkeypatch):
    rows = {}

    class FakeResult:
        def __init__(self, row=None):
            self._row = row

        def fetchone(self):
            return self._row

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            if sql.strip().upper().startswith("CREATE TABLE"):
                return FakeResult()
            if sql.strip().upper().startswith("INSERT"):
                rows[params[:6]] = params[6]
                return FakeResult()
            if sql.strip().upper().startswith("SELECT"):
                raw = rows.get(params)
                return FakeResult((raw,) if raw is not None else None)
            raise AssertionError(sql)

    monkeypatch.setattr(freeze, "_get_conn", lambda: FakeConn())
    monkeypatch.setattr(freeze, "_TABLE_READY", False)
    payload = {"available": True, "live": False, "points": [{"x": 0.0}]}
    assert freeze.put_freeze("sleeper", "L1", 2026, 4, "1", "2", payload)
    got = freeze.get_freeze("sleeper", "L1", 2026, 4, "1", "2")
    assert got == payload
    # Payload shape survives the JSONB round trip as the endpoint sent it.
    assert json.loads(rows[("sleeper", "L1", 2026, 4, "1", "2")]) == payload
    assert freeze.get_freeze("sleeper", "L1", 2026, 4, "9", "2") is None


# ── endpoint harness ────────────────────────────────────────────────────

def _client(monkeypatch, plays, *, state_week=4, final=False):
    from flask import Flask

    import routes.user_pages_bp as bp

    monkeypatch.setattr(
        bp, "get_nfl_state",
        lambda *a, **k: {"season_type": "reg", "season": 2026,
                         "week": state_week, "leg": state_week},
    )
    monkeypatch.setattr(
        bp, "get_league_ctx_from_cache",
        lambda *a, **k: {
            "resolved_league_id": "L1",
            "raw_scoring_settings": SCORING,
            "players_index": {},
        },
    )

    def fake_matchups(platform, league_id, season, week, ctx):
        left = {"roster_id": "1", "name": "Left Team", "starters": LEFT}
        right = {"roster_id": "2", "name": "Right Team", "starters": RIGHT}
        statuses = ({p["pid"]: "final" for p in LEFT + RIGHT}
                    if final else {})
        return ([{"left": left, "right": right}], statuses, PROJ)

    monkeypatch.setattr(bp, "_build_live_matchups", fake_matchups)
    monkeypatch.setattr(
        "utils.scorezone_store.get_plays_for_pids",
        lambda season, pids, **k: plays,
    )
    # The current-week Thu-Tue wall-clock gate is unit-tested in
    # test_win_prob_graph; pin it open here so these tests exercise the
    # freeze paths, not the clock.
    monkeypatch.setattr(wpg, "graph_window_open", lambda *a, **k: True)
    bp._WIN_GRAPH_CACHE.clear()

    app = Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(bp.user_pages_bp)
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["viewer_username"] = "tester"
        sess["viewer_user_id"] = "u1"
    return client


_URL = ("/api/matchups/win-graph?platform=sleeper&league_id=L1"
        "&season=2026&week=4&left_rid=1&right_rid=2")
_KEY = ("sleeper", "L1", 2026, 4, "1", "2")


def test_final_build_freezes_payload(monkeypatch, fake_store):
    client = _client(monkeypatch, _comeback_plays(), final=True)
    body = client.get(_URL).get_json()
    assert body["available"] is True
    assert body["live"] is False
    frozen = fake_store.rows.get(_KEY)
    assert frozen is not None
    # The freeze is the endpoint payload itself: same shape the client
    # renders, points carrying swing, teams named.
    assert frozen["available"] is True
    assert frozen["live"] is False
    assert frozen["teams"]["left"]["name"] == "Left Team"
    assert frozen["points"] == body["points"]
    assert all("swing" in p for p in frozen["points"])
    keys = [p["key"] for p in frozen["points"] if p.get("key")]
    assert keys and keys[0]["name"]


def test_live_build_is_not_frozen(monkeypatch, fake_store):
    client = _client(monkeypatch, _comeback_plays(), final=False)
    body = client.get(_URL).get_json()
    assert body["available"] is True
    assert body["live"] is True
    assert fake_store.rows == {}


def test_frozen_served_after_rollover_and_play_prune(monkeypatch, fake_store):
    # Week 4 final graph is frozen while Week 4 is current...
    client = _client(monkeypatch, _comeback_plays(), state_week=4, final=True)
    body = client.get(_URL).get_json()
    assert body["available"] is True
    # ...then Sleeper rolls to Week 5 and the play store is pruned. The
    # rebuilt client even has a ctx that would fail: the freeze fast
    # path must answer before any of that matters.
    client2 = _client(monkeypatch, [], state_week=5, final=True)
    import routes.user_pages_bp as bp
    monkeypatch.setattr(
        bp, "get_league_ctx_from_cache",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ctx gone")))
    body2 = client2.get(_URL).get_json()
    assert body2["available"] is True
    assert body2["points"] == body["points"]
    assert body2["teams"] == body["teams"]


def test_rebuild_overwrites_freeze_while_plays_exist(monkeypatch, fake_store):
    stale = {"available": True, "live": False, "points": [{"x": 0.0}],
             "teams": {"left": {"name": "Stale"}, "right": {"name": "Stale"}}}
    fake_store.rows[_KEY] = stale
    client = _client(monkeypatch, _comeback_plays(), state_week=4, final=True)
    body = client.get(_URL).get_json()
    assert body["available"] is True
    assert body["points"] != stale["points"]
    # The freeze now holds the fresh rebuild, not the stale copy.
    assert fake_store.rows[_KEY]["points"] == body["points"]


def test_no_freeze_and_no_plays_stays_unavailable(monkeypatch, fake_store):
    client = _client(monkeypatch, [], state_week=5, final=True)
    body = client.get(_URL).get_json()
    assert body["available"] is False
    assert body["points"] == []
