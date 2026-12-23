"""Focused tests for the Draft Database (routes/draft_db_bp.py,
utils/draft_db_grades.py, crawler metadata extraction).

The API tests run the real blueprint on a bare Flask app with a fake
DB connection, following the stubbed-deps pattern of the trade-database
tests. The board YOU rule is asserted both ways: a viewer who owns a
slot gets markers, a viewer who does not gets none.
"""
from __future__ import annotations

import pytest

pytest.importorskip("pandas")

from flask import Flask

import routes.draft_db_bp as ddb
from utils.draft_db_grades import build_grade_summary, headline_superlatives


@pytest.fixture(autouse=True)
def _clear_adp_segment_cache():
    # The ADP endpoint now reads adp_service's 600s segment cache; each
    # test installs its own fake connection, so start from a cold cache.
    from dashboard_services import adp_service
    adp_service._SEGMENT_CACHE.clear()
    yield
    adp_service._SEGMENT_CACHE.clear()


# ── Fake DB ─────────────────────────────────────────────────────────────────

class _Cursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _FakeConn:
    """Routes execute() by SQL substring to canned rows."""

    def __init__(self, drafts, picks=None, adp_rows=None, recent=0,
                 segment_drafts=None, hi_lo=None, recent_xsize=None,
                 raw_picks=None):
        self.drafts = drafts
        self.picks = picks or []
        self.adp_rows = adp_rows or []
        self.recent = recent
        self.segment_drafts = segment_drafts
        self.hi_lo = hi_lo or {}
        # player_id -> [pick_no, ...] for adp_service's raw-picks
        # season fallback (the aggregate-cannot-serve path).
        self.raw_picks = raw_picks or {}
        # Recent-window count when the query carries NO exact size
        # (the cross-size segment); None means "same as recent".
        self.recent_xsize = recent_xsize
        self.queries = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, query, params=()):
        self.queries.append((query, list(params or ())))
        q = " ".join(query.split())
        if ("COUNT(*) AS n FROM draft_adp_drafts d" in q
                and "make_interval" in q):
            # The recent-window count only; other aliased counts
            # (e.g. the raw fallback's season count) fall through to
            # the generic count branch below.
            return _Cursor([{"n": len(self.drafts)}])
        if "FROM draft_adp_drafts d" in q and "ORDER BY" in q:
            limit = params[-2]
            offset = params[-1]
            return _Cursor(self.drafts[offset:offset + limit])
        if "SELECT * FROM draft_adp_drafts" in q:
            did = params[0]
            return _Cursor([d for d in self.drafts
                            if d["draft_id"] == did])
        if "FROM draft_adp_picks WHERE draft_id" in q:
            return _Cursor(self.picks)
        if "COUNT(*) AS n FROM draft_adp_drafts" in q:
            if "draft_started_at" not in q:
                # Season-aggregate segment count (no recent-window cut).
                n = self.segment_drafts
                if n is None:
                    n = max((int(r.get("drafts") or 0)
                             for r in self.adp_rows), default=len(self.drafts))
                return _Cursor([{"n": n}])
            if "num_teams = %s" not in q and self.recent_xsize is not None:
                # Cross-size window count (no exact size pinned).
                return _Cursor([{"n": self.recent_xsize}])
            return _Cursor([{"n": self.recent}])
        if "FROM draft_adp " in q or "FROM draft_adp\n" in q:
            rows = self.adp_rows
            if "sample_size >= %s" in q or "SUM(sample_size) >= %s" in q:
                # Floor param sits just before the trailing LIMIT param.
                # (The cross-size aggregate floors on SUM(sample_size)
                # in its HAVING clause; same param position.)
                floor = params[-2] if "LIMIT %s" in q else params[-1]
                rows = [r for r in rows
                        if int(r.get("sample_size") or 0) >= floor]
            return _Cursor(rows)
        if "percentile_disc" in q and "ANY(%s)" in q:
            # Season-view high/low (percentile) lookup over raw picks,
            # restricted to the returned player ids (last param).
            ids = params[-1]
            return _Cursor([{"player_id": pid, **self.hi_lo[pid]}
                            for pid in ids if pid in self.hi_lo])
        if "make_interval" in q and "GROUP BY" in q:
            # adp_service live-segment aggregation over raw picks; the
            # per-player floor is the second-to-last param (LIMIT last).
            rows = self.adp_rows
            if "HAVING COUNT(*) >= %s" in q:
                floor = params[-2]
                rows = [r for r in rows
                        if int(r.get("sample_size") or 0) >= floor]
            return _Cursor(rows)
        if ("GROUP BY" in q and "draft_adp_picks" in q
                and "ANY(%s)" not in q):
            # adp_service raw-picks season fallback, computed from
            # per-player pick lists with the scaled floor
            # (second-to-last param, LIMIT last).
            import math as _math
            floor = params[-2]

            def _pdisc(vals, frac):
                return vals[max(1, _math.ceil(frac * len(vals))) - 1]

            out = []
            for pid, vals in self.raw_picks.items():
                if len(vals) < floor:
                    continue
                svals = sorted(vals)
                out.append({
                    "player_id": pid,
                    "avg_pick": round(sum(vals) / len(vals), 2),
                    "std_pick": 1.0,
                    "avg_round": round(sum(vals) / len(vals) / 12, 2),
                    "high_pick": _pdisc(svals, 0.05),
                    "low_pick": _pdisc(svals, 0.95),
                    "drafts": len(vals),
                    "sample_size": len(vals),
                })
            out.sort(key=lambda r: r["avg_pick"])
            return _Cursor(out)
        return _Cursor([])


def _draft(**kw):
    base = {
        "draft_id": "d1", "league_id": "L1", "league_name": "Alpha League",
        "season": 2026, "draft_type": "startup", "league_format": "dynasty",
        "scoring_type": "ppr", "is_superflex": True, "num_teams": 12,
        "rounds": 15, "total_picks": 180, "draft_started_at": None,
        "grade_summary": None, "roster_names": {"1": "Team One", "2": "Team Two"},
        "roster_owners": {"1": "user-me", "2": "user-other"},
        "slot_to_roster_id": {"1": "1", "2": "2"},
        "draft_order_type": "snake",
    }
    base.update(kw)
    return base


def _app(monkeypatch, conn, session_vals=None):
    app = Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(ddb.draft_db_bp)
    import dashboard_services.db as dbmod
    monkeypatch.setattr(dbmod, "get_conn", lambda: conn)
    monkeypatch.setattr(ddb, "_players_map", lambda: {
        "p1": {"name": "Player One", "pos": "WR", "team": "KC", "espnID": "111"},
        "p2": {"name": "Player Two", "pos": "RB", "team": "SF", "espnID": "222"},
        "p3": {"name": "Player Three", "pos": "QB", "team": "BUF"},
    })
    ddb._COUNT_CACHE.clear()
    ddb._BOARD_CACHE.clear()
    client = app.test_client()
    if session_vals is not None:
        with client.session_transaction() as s:
            s.update(session_vals)
    return client


# ── Filter parsing / SQL ────────────────────────────────────────────────────

def test_parse_filters_defaults_and_caps():
    f = ddb.parse_filters({"limit": "500", "page": "-3"})
    assert f["limit"] == 50
    assert f["page"] == 0
    assert f["sort"] == "recent"
    assert f["draft_type"] == "all"


def test_parse_filters_rejects_unknown_values():
    f = ddb.parse_filters({"draft_type": "auction", "format": "bestball",
                           "league_type": "2qb", "sort": "random"})
    assert f["draft_type"] == "all"
    assert f["format"] == "all"
    assert f["league_type"] == "all"
    assert f["sort"] == "recent"


def test_build_filter_sql_null_format_never_matches():
    f = ddb.parse_filters({"format": "keeper", "league_type": "sf",
                           "num_teams": "10", "season": "2025"})
    where, params = ddb.build_filter_sql(f)
    assert "d.league_format = %s" in where
    assert "d.is_superflex = TRUE" in where
    assert "d.num_teams = %s" in where
    assert params == [2025, "keeper", 10]


def test_build_filter_sql_q_player_probe():
    f = ddb.parse_filters({"q": "one"})
    where, params = ddb.build_filter_sql(f, match_ids=["p1"])
    assert "league_name ILIKE" in where
    assert "draft_adp_picks" in where
    assert params == ["%one%", ["p1"]]


# ── List API ────────────────────────────────────────────────────────────────

def test_list_api_pagination_shape(monkeypatch):
    drafts = [_draft(draft_id=f"d{i}", league_name=f"League {i}")
              for i in range(3)]
    conn = _FakeConn(drafts)
    client = _app(monkeypatch, conn)
    data = client.get("/api/draft-database?limit=2&page=0").get_json()
    assert data["total"] == 3
    assert len(data["drafts"]) == 2
    assert data["has_more"] is True
    assert data["pagination"]["total_pages"] == 2
    assert data["drafts"][0]["league_name"] == "League 0"


def test_list_api_unnamed_league_fallback(monkeypatch):
    conn = _FakeConn([_draft(league_name=None)])
    client = _app(monkeypatch, conn)
    d = client.get("/api/draft-database").get_json()["drafts"][0]
    assert d["league_name"] == "League L1"
    assert d["league_name_known"] is False


def test_list_api_count_uses_cache(monkeypatch):
    conn = _FakeConn([_draft()])
    client = _app(monkeypatch, conn)
    client.get("/api/draft-database")
    client.get("/api/draft-database")
    counts = [q for q, _ in conn.queries if "COUNT(*)" in q]
    assert len(counts) == 1  # second request served from the fingerprint cache


def test_list_api_superlatives_label_family(monkeypatch):
    summary = {
        "at_draft": {
            "family": "at_draft",
            "best_draft": {"roster_id": "1", "team": "Team One",
                           "grade": "A", "avg_adp_diff": 9.0,
                           "graded_picks": 15},
            "biggest_steal": {"player_id": "p1", "pick_no": 48, "round": 4,
                              "roster_id": "1", "team": "Team One",
                              "grade": "A", "adp_diff": 30.0},
            "biggest_bust": {"player_id": "p2", "pick_no": 5, "round": 1,
                             "roster_id": "2", "team": "Team Two",
                             "grade": "F", "adp_diff": -20.0},
        },
        "performance": None, "performance_note": None, "per_pick": {},
    }
    conn = _FakeConn([_draft(grade_summary=summary)])
    client = _app(monkeypatch, conn)
    d = client.get("/api/draft-database").get_json()["drafts"][0]
    assert d["superlative_family"] == "at_draft"
    assert d["best_draft_family"] == "at_draft"
    assert d["biggest_steal"]["name"] == "Player One"
    # Headshots go through ESPN's combiner at 2x rail width (the
    # _hires_headshot_url transform), not the raw /full PNG.
    assert "/111.png" in d["biggest_steal"]["headshot"]
    assert "combiner" in d["biggest_steal"]["headshot"]


# ── Board API + YOU rule ────────────────────────────────────────────────────

_PICKS = [
    {"player_id": "p1", "pick_no": 1, "round": 1, "pick_in_round": 1, "roster_id": "1"},
    {"player_id": "p2", "pick_no": 2, "round": 1, "pick_in_round": 2, "roster_id": "2"},
    {"player_id": "p3", "pick_no": 3, "round": 2, "pick_in_round": 2, "roster_id": "2"},
]


def test_board_viewer_in_draft_gets_you_markers(monkeypatch):
    conn = _FakeConn([_draft()], picks=_PICKS)
    client = _app(monkeypatch, conn, session_vals={"viewer_user_id": "user-me"})
    data = client.get("/api/draft-database/d1/board").get_json()
    assert data["viewer_in_draft"] is True
    you_teams = [t for t in data["teams"] if t["is_you"]]
    assert len(you_teams) == 1 and you_teams[0]["roster_id"] == "1"
    cells = [c for row in data["rounds"] for c in row["cells"] if c]
    assert any(c["is_you"] for c in cells)
    assert not any(c["is_you"] for c in cells if c["roster_id"] == "2")


def test_board_viewer_not_in_draft_gets_no_you(monkeypatch):
    conn = _FakeConn([_draft()], picks=_PICKS)
    client = _app(monkeypatch, conn,
                  session_vals={"viewer_user_id": "someone-else"})
    data = client.get("/api/draft-database/d1/board").get_json()
    assert data["viewer_in_draft"] is False
    assert all(not t["is_you"] for t in data["teams"])
    cells = [c for row in data["rounds"] for c in row["cells"] if c]
    assert all(not c["is_you"] for c in cells)


def test_board_guest_gets_no_you(monkeypatch):
    conn = _FakeConn([_draft()], picks=_PICKS)
    client = _app(monkeypatch, conn)
    data = client.get("/api/draft-database/d1/board").get_json()
    assert data["viewer_in_draft"] is False


def test_board_snake_second_round_reverses(monkeypatch):
    conn = _FakeConn([_draft()], picks=_PICKS)
    client = _app(monkeypatch, conn)
    data = client.get("/api/draft-database/d1/board").get_json()
    r2 = [row for row in data["rounds"] if row["round"] == 2][0]
    # Snake: round 2 runs slot 2 -> slot 1, so roster 2's cell leads and
    # roster 1's (empty) slot trails.
    assert r2["cells"][0]["player_id"] == "p3"
    assert r2["cells"][1] is None


def test_board_missing_draft_404(monkeypatch):
    conn = _FakeConn([])
    client = _app(monkeypatch, conn)
    assert client.get("/api/draft-database/nope/board").status_code == 404


def test_board_headshot_fallback_when_no_espn_id(monkeypatch):
    conn = _FakeConn([_draft()], picks=_PICKS)
    client = _app(monkeypatch, conn)
    data = client.get("/api/draft-database/d1/board").get_json()
    cells = {c["player_id"]: c for row in data["rounds"]
             for c in row["cells"] if c}
    assert "/111.png" in cells["p1"]["headshot"]
    assert "w=264" in cells["p1"]["headshot"]
    assert cells["p3"]["headshot"] is None  # initials fallback in the UI


# ── ADP basis ───────────────────────────────────────────────────────────────

def test_choose_adp_basis_threshold():
    assert ddb.choose_adp_basis(ddb.ADP_LIVE_MIN_DRAFTS) == "live"
    assert ddb.choose_adp_basis(ddb.ADP_LIVE_MIN_DRAFTS - 1) == "season_aggregate"
    assert ddb.choose_adp_basis(0) == "season_aggregate"


def test_adp_floors_live_in_adp_service():
    # The floors/window are owned by adp_service (the rankings page's
    # ADP module), never re-declared in the endpoint: season floor 20
    # (fetch_crawler_adp), Live floor 5 over a 7-day window
    # (fetch_crawler_adp_live).
    from dashboard_services import adp_service
    assert adp_service.BRFANTASY_LIVE_DAYS == 14
    assert adp_service.BRFANTASY_LIVE_MIN_SAMPLES == 5
    assert not hasattr(ddb, "ADP_SEASON_MIN_SAMPLES")
    assert not hasattr(ddb, "ADP_LIVE_MIN_SAMPLES")
    assert not hasattr(ddb, "ADP_LIVE_WINDOW_DAYS")


def test_adp_api_fallback_labels_season_aggregate(monkeypatch):
    adp_rows = [{"player_id": "p1", "avg_pick": 3.5, "std_pick": 1.2,
                 "avg_round": 1.0, "sample_size": 40, "drafts": 25}]
    conn = _FakeConn([], adp_rows=adp_rows, recent=2,
                     hi_lo={"p1": {"high_pick": 1, "low_pick": 9}})
    client = _app(monkeypatch, conn)
    data = client.get("/api/draft-database/adp?season=2026").get_json()
    assert data["basis"] == "season_aggregate"
    assert "Season aggregate" in data["basis_line"]
    assert "last 14 days had only 2 drafts" in data["basis_line"]
    assert "minimum 10 to quote Live ADP" in data["basis_line"]
    assert data["items"][0]["name"] == "Player One"
    assert data["items"][0]["adp"] == 3.5
    assert data["items"][0]["high_pick"] == 1
    assert data["items"][0]["low_pick"] == 9


def test_adp_api_raw_fallback_when_aggregate_under_floor(monkeypatch):
    # The 2027 1QB startup failure, reproduced: the stored
    # aggregate's rows sit under the display floor (sample_size 1-2
    # from a lagging compute_adp), the Live window is thin (2), but
    # the segment has 28 real drafts. The endpoint must serve ADP
    # computed from the raw picks, not an empty list, and the basis
    # line must still say exactly what it is: a season aggregate
    # over the segment's 28 drafts.
    junk = [{"player_id": pid, "avg_pick": 99.0, "std_pick": 1.0,
             "avg_round": 9.0, "sample_size": 1}
            for pid in ("p1", "p2", "p3")]
    raw = {"p1": [2] * 25, "p3": [3] * 23, "p2": [4] * 22}
    conn = _FakeConn([], adp_rows=junk, recent=2, segment_drafts=28,
                     raw_picks=raw)
    client = _app(monkeypatch, conn)
    data = client.get(
        "/api/draft-database/adp?season=2027&league_type=1qb").get_json()
    assert data["basis"] == "season_aggregate"
    assert data["segment_drafts"] == 28
    assert "based on 28 drafts" in data["basis_line"]
    assert [it["name"] for it in data["items"]] == [
        "Player One", "Player Three", "Player Two"]
    assert [it["adp"] for it in data["items"]] == [2.0, 3.0, 4.0]
    assert data["items"][0]["drafts"] == 28


def test_adp_api_excludes_one_draft_flukes(monkeypatch):
    # A player drafted once at pick 1 must not top the list ahead of a
    # player drafted in nearly every draft in the segment.
    adp_rows = [
        {"player_id": "p1", "avg_pick": 1.0, "std_pick": 0.0,
         "avg_round": 1.0, "sample_size": 1, "drafts": 1516},
        {"player_id": "p2", "avg_pick": 3.6, "std_pick": 1.5,
         "avg_round": 1.0, "sample_size": 1421, "drafts": 1516},
    ]
    conn = _FakeConn([], adp_rows=adp_rows, recent=0, segment_drafts=1516,
                     hi_lo={"p2": {"high_pick": 1, "low_pick": 14}})
    client = _app(monkeypatch, conn)
    data = client.get("/api/draft-database/adp?season=2026").get_json()
    assert data["basis"] == "season_aggregate"
    assert data["segment_drafts"] == 1516
    assert [it["name"] for it in data["items"]] == ["Player Two"]
    assert data["items"][0]["high_pick"] == 1
    assert data["items"][0]["low_pick"] == 14


def test_adp_api_excludes_unmapped_player_ids(monkeypatch):
    # IDs missing from the players index must never render as a raw
    # numeric "name" on the ADP view, however big their sample is.
    adp_rows = [
        {"player_id": "6629", "avg_pick": 6.0, "std_pick": 0.0,
         "avg_round": 1.0, "sample_size": 900, "drafts": 1000},
        {"player_id": "p1", "avg_pick": 3.5, "std_pick": 1.2,
         "avg_round": 1.0, "sample_size": 900, "drafts": 1000},
    ]
    conn = _FakeConn([], adp_rows=adp_rows, recent=0, segment_drafts=1000)
    client = _app(monkeypatch, conn)
    data = client.get("/api/draft-database/adp?season=2026").get_json()
    assert [it["name"] for it in data["items"]] == ["Player One"]
    assert all(it["player_id"] != "6629" for it in data["items"])


def test_adp_api_live_window_also_floored(monkeypatch):
    # Live basis: a player with fewer than BRFANTASY_LIVE_MIN_SAMPLES
    # (5) picks in the window is excluded even at avg pick 1.0, and the
    # surviving rows carry their in-window high/low picks.
    adp_rows = [
        {"player_id": "p1", "avg_pick": 1.0, "std_pick": 0.0,
         "avg_round": 1.0, "sample_size": 1, "drafts": 1,
         "high_pick": 1, "low_pick": 1},
        {"player_id": "p2", "avg_pick": 4.0, "std_pick": 1.0,
         "avg_round": 1.0, "sample_size": 18, "drafts": 18,
         "high_pick": 2, "low_pick": 7},
    ]
    conn = _FakeConn([], adp_rows=adp_rows, recent=20)
    client = _app(monkeypatch, conn)
    data = client.get("/api/draft-database/adp?season=2026").get_json()
    assert data["basis"] == "live"
    assert data["basis_line"].startswith(
        "Live ADP: based on 20 drafts from the last 14 days")
    assert [it["name"] for it in data["items"]] == ["Player Two"]
    assert data["items"][0]["high_pick"] == 2
    assert data["items"][0]["low_pick"] == 7


def test_adp_api_live_window_counts_recent_drafts_without_size_filter(
        monkeypatch):
    # The Dec 23 bug: with no size chosen, the route pinned the Live
    # window's segment to exactly 12 teams, so a segment whose recent
    # drafts ran at other sizes reported "0 drafts in the last 14
    # days" and silently served the stale season aggregate. Here the
    # exact-12 window is EMPTY (recent=0) but the cross-size window
    # holds 20 drafts: the view must go Live on them.
    adp_rows = [
        {"player_id": "p2", "avg_pick": 4.0, "std_pick": 1.0,
         "avg_round": 1.0, "sample_size": 18, "drafts": 18,
         "high_pick": 2, "low_pick": 7},
    ]
    conn = _FakeConn([], adp_rows=adp_rows, recent=0, recent_xsize=20,
                     segment_drafts=1516)
    client = _app(monkeypatch, conn)
    data = client.get(
        "/api/draft-database/adp?season=2026&draft_type=startup"
        "&league_type=sf").get_json()
    assert data["basis"] == "live"
    assert data["segment_drafts"] == 20
    assert [it["name"] for it in data["items"]] == ["Player Two"]


def test_adp_api_explicit_size_does_not_widen_the_window(monkeypatch):
    # A size the user DID choose stays exact: recent 12-team drafts
    # are 0, so the honest fallback is that segment's aggregate even
    # though other sizes drafted recently.
    adp_rows = [{"player_id": "p1", "avg_pick": 3.5, "std_pick": 1.2,
                 "avg_round": 1.0, "sample_size": 40, "drafts": 25}]
    conn = _FakeConn([], adp_rows=adp_rows, recent=0, recent_xsize=20,
                     segment_drafts=1516)
    client = _app(monkeypatch, conn)
    data = client.get(
        "/api/draft-database/adp?season=2026&draft_type=startup"
        "&league_type=sf&num_teams=12").get_json()
    assert data["basis"] == "season_aggregate"
    assert data["segment_drafts"] == 1516


def test_adp_api_matches_adp_service_rows(monkeypatch):
    # The endpoint must serve exactly the numbers the shared service
    # computes for the same segment (single source of truth).
    from dashboard_services import adp_service
    adp_rows = [
        {"player_id": "p1", "avg_pick": 3.5, "std_pick": 1.2,
         "avg_round": 1.0, "sample_size": 40, "drafts": 25},
        {"player_id": "p2", "avg_pick": 9.25, "std_pick": 2.5,
         "avg_round": 1.5, "sample_size": 33, "drafts": 25},
    ]
    hi_lo = {"p1": {"high_pick": 1, "low_pick": 9},
             "p2": {"high_pick": 4, "low_pick": 18}}
    conn = _FakeConn([], adp_rows=adp_rows, recent=0, segment_drafts=25,
                     hi_lo=hi_lo)
    client = _app(monkeypatch, conn)
    data = client.get(
        "/api/draft-database/adp?season=2026&draft_type=startup"
        "&league_type=sf&num_teams=12").get_json()
    svc = adp_service.fetch_crawler_adp_segment(
        2026, True, "startup", num_teams=12)
    assert [it["player_id"] for it in data["items"]] == \
        [r["player_id"] for r in svc]
    for item, row in zip(data["items"], svc):
        assert item["adp"] == row["adp"]
        assert item["avg_round"] == row["avg_round"]
        assert item["std_pick"] == row["std_pick"]
        assert item["high_pick"] == row["high_pick"]
        assert item["low_pick"] == row["low_pick"]
        assert item["sample_size"] == row["sample_size"]


# ── ADP page CSS / chrome ───────────────────────────────────────────────────

def test_adp_table_fits_phone_without_horizontal_scroll():
    src = open("routes/draft_db_bp.py").read()
    # No wide min-width forcing the table past a phone card.
    assert "min-width: 600px" not in src
    assert ".ddb-adp-table { width: 100%; border-collapse: collapse; min-width: 0; }" in src
    assert ".ddb-adp-scroll { overflow-x: hidden; }" in src
    assert ".ddb-adp-table { table-layout: fixed; }" in src
    assert ".ddb-adp-opt { display: none; }" in src
    # Player names wrap whole on phones (Kaedon's override of the old
    # ellipsis pin): the player cell leaves the nowrap row, and no
    # ellipsis truncation survives anywhere on the page.
    assert ".ddb-adp-table td.ddb-adp-player { white-space: normal; overflow: visible; }" in src
    assert "text-overflow: ellipsis" not in src
    # The third column is spelled out, never a clipped "AVG".
    assert '<th class="ddb-adp-opt">Avg round</th>' in ddb._PAGE_JS
    # High/Low columns exist and stay visible on phones (not in the
    # hidden-on-phone opt set), with fixed widths in the phone layout.
    assert "<th>High</th>" in ddb._PAGE_JS
    assert "<th>Low</th>" in ddb._PAGE_JS
    assert ".ddb-adp-table th:nth-child(4), .ddb-adp-table td:nth-child(4) { width: 44px; }" in src
    assert ".ddb-adp-table th:nth-child(5), .ddb-adp-table td:nth-child(5) { width: 44px; }" in src
    assert "999px" not in src


def test_filter_sheet_sits_above_dock_and_assistant():
    src = open("routes/draft_db_bp.py").read()
    # In static/dashboard.css the mobile bottom dock (.br-tabbar) sits
    # at --z-chrome (9999) and the assistant launcher at 9995; the sheet
    # and its backdrop must clear both, at the --z-modal tier (10000).
    assert "z-index: var(--z-modal, 10000); background: rgba(10,25,42,.45)" in src
    assert "z-index: calc(var(--z-modal, 10000) + 1)" in src
    # The old page-local values that left the sheet behind the dock.
    assert "z-index: 210" not in src
    assert "z-index: 200;" not in src
    # Apply footer clearance: the sheet keeps its safe-area bottom pad.
    assert "calc(14px + env(safe-area-inset-bottom))" in src


def test_sort_control_hidden_on_adp_view():
    src = open("routes/draft_db_bp.py").read()
    assert 'id="ddbSortGroup"' in src
    assert ".ddb-sort-group[hidden] { display: none; }" in src
    assert "document.getElementById('ddbSortGroup').hidden = (t === 'adp');" in ddb._PAGE_JS


# ── Grade summary builder ───────────────────────────────────────────────────

def _summary_picks():
    return [
        {"player_id": "p1", "pick_no": 40, "round": 4, "roster_id": "1", "team": "Team One"},
        {"player_id": "p2", "pick_no": 3, "round": 1, "roster_id": "2", "team": "Team Two"},
        {"player_id": "p3", "pick_no": 10, "round": 1, "roster_id": "1", "team": "Team One"},
    ]


def test_grade_summary_at_draft_family():
    adp = {"p1": 12.0, "p2": 25.0, "p3": 11.0}
    pos = {"p1": "WR", "p2": "RB", "p3": "QB"}
    s = build_grade_summary(_summary_picks(), adp, pos, num_teams=12,
                            draft_type="startup")
    ad = s["at_draft"]
    assert ad["family"] == "at_draft"
    # p1 fell 28 picks past ADP: the steal. p2 went 22 early: the bust.
    assert ad["biggest_steal"]["player_id"] == "p1"
    assert ad["biggest_bust"]["player_id"] == "p2"
    assert ad["best_draft"] is not None
    assert s["performance"] is None
    head = headline_superlatives(s)
    assert head["family"] == "at_draft"


def test_grade_summary_performance_family_wins_headline():
    adp = {"p1": 12.0, "p2": 25.0, "p3": 11.0}
    pos = {"p1": "WR", "p2": "RB", "p3": "QB"}
    # p2 (RB, drafted RB1) finishes as the only RB with a big PPG edge is
    # not how ranks work with one RB; give every position two players by
    # adding picks instead: simpler - p1 WR class rank moves via PPG.
    picks = _summary_picks() + [
        {"player_id": "p4", "pick_no": 50, "round": 5, "roster_id": "2", "team": "Team Two"},
    ]
    pos["p4"] = "WR"
    adp["p4"] = 55.0
    ppg = {"p1": 5.0, "p4": 20.0, "p2": 15.0, "p3": 18.0}
    # Redraft: the draft preceded the season being graded, so the
    # performance family applies and wins the headline.
    s = build_grade_summary(picks, adp, pos, num_teams=12,
                            draft_type="redraft", ppg_by_player=ppg)
    perf = s["performance"]
    assert perf is not None and perf["family"] == "performance"
    # p4 was the 2nd WR drafted but finished WR1: delta +1... p1 was WR1
    # drafted, finished WR2: delta -1. Steal = max delta.
    assert perf["biggest_steal"]["player_id"] == "p4"
    assert s["per_pick"]["p4"]["verdict"] in ("Hit", "As drafted", "Steal")
    head = headline_superlatives(s)
    assert head["family"] == "performance"


def test_grade_summary_startup_never_performance_graded():
    # A startup draft is for the seasons ahead (Kaedon's Dec 2026
    # startup graded on 2026 numbers: a top prospect at 2.08 read as
    # an F Bust). Even with a full PPG map supplied, a startup keeps
    # the at-draft family only: no performance block, no performance
    # verdicts, and per-pick letters identical to the no-PPG build.
    adp = {"p1": 12.0, "p2": 25.0, "p3": 11.0, "p4": 55.0}
    pos = {"p1": "WR", "p2": "RB", "p3": "QB", "p4": "WR"}
    picks = _summary_picks() + [
        {"player_id": "p4", "pick_no": 50, "round": 5, "roster_id": "2", "team": "Team Two"},
    ]
    ppg = {"p1": 5.0, "p4": 20.0, "p2": 15.0, "p3": 18.0}
    s = build_grade_summary(picks, adp, pos, num_teams=12,
                            draft_type="startup", ppg_by_player=ppg)
    assert s["performance"] is None
    assert s["performance_note"] is None
    base = build_grade_summary(picks, adp, pos, num_teams=12,
                               draft_type="startup")
    for pid, entry in s["per_pick"].items():
        assert entry["verdict"] is None
        assert entry["score"] is None
        assert entry["grade"] == base["per_pick"][pid]["grade"]
    head = headline_superlatives(s)
    assert head["family"] == "at_draft"


def test_grade_summary_rookie_pending_note():
    s = build_grade_summary(_summary_picks(), {"p1": 12.0}, {"p1": "WR"},
                            draft_type="rookie")
    assert s["performance"] is None
    assert s["performance_note"] == "Performance grades land after Week 18."


# ── Page header count + improved list chrome ────────────────────────────────

def test_corpus_count_uses_default_filters(monkeypatch):
    import dashboard_services.db as dbmod
    conn = _FakeConn([_draft(), _draft(draft_id="d2")])
    monkeypatch.setattr(dbmod, "get_conn", lambda: conn)
    ddb._COUNT_CACHE.clear()
    assert ddb._corpus_count() == 2


def test_corpus_count_returns_none_when_db_down(monkeypatch):
    import dashboard_services.db as dbmod

    def _boom():
        raise RuntimeError("no db")

    monkeypatch.setattr(dbmod, "get_conn", _boom)
    assert ddb._corpus_count() is None


def test_page_renders_count_server_side():
    src = open("routes/draft_db_bp.py").read()
    assert "_corpus_count()" in src
    assert "<span data-draft-count>{_count_label}</span>" in src


def test_page_toolbar_is_compact_with_filter_panel():
    src = open("routes/draft_db_bp.py").read()
    for marker in ('id="ddbFiltersBtn"', 'id="ddbFilterPanel"',
                   'id="ddbActiveChips"', 'id="ddbSheetBackdrop"',
                   'id="ddbApplyFilters"', 'id="ddbClearFilters"',
                   ">Show drafts<"):
        assert marker in src, marker
    # The old always-open stacked filter row is gone.
    assert "ddb-filter-row" not in src
    assert "ddb-search-row" not in src


def test_page_js_has_loading_and_error_states():
    src = open("routes/draft_db_bp.py").read()
    for marker in ("renderSkeletons", "showListError", "ddbListError",
                   "ddbRetryBtn", "refreshFilterChrome", "openPanel",
                   "closePanel"):
        assert marker in src, marker
    # The bare status-text failure mode (blank page, one small line) is gone.
    assert "Error loading drafts" not in src


def test_page_js_escapes_survive_python_string():
    # _PAGE_JS lives inside a Python triple-quoted string: a lone \'
    # in the source is eaten by Python, and the browser then receives
    # an unescaped quote that kills the whole page script (the board
    # headshot onerror shipped exactly that bug, so the page's JS never
    # ran at all). The runtime string must carry the backslash.
    # (The board headshot onerror is back with the Photo Ledger
    # cells, but it is quote-free (this.remove()); the grade-note
    # sentence is the same escaping pattern.)
    assert "pick\\'s finish" in ddb._PAGE_JS
    assert "Couldn\\'t load drafts" in ddb._PAGE_JS


# ── Performance grade model (unified letter + verdict) ─────────────────────

from utils.draft_recap import performance_grade  # noqa: E402

_TIER_LETTERS = {"Steal": {"A+", "A"}, "Hit": {"B"}, "As drafted": {"C"},
                 "Reach": {"D"}, "Bust": {"F"}}


def test_performance_grade_anchor_minus_three_is_as_drafted():
    # Kaedon's anchor: three spots early is NOT a Reach.
    g = performance_grade(10, 13, 40, "WR")
    assert g["verdict"] == "As drafted"
    assert g["letter"] == "C"
    # Same guard at a scarce position with a shallow pool.
    g = performance_grade(4, 7, 14, "TE")
    assert g["verdict"] == "As drafted"


def test_performance_grade_anchor_elite_finish_floors_to_steal():
    # Kaedon's anchor (the JSN case): taken as the 8th WR (pick 1.07)
    # and finished WR1 / a top overall scorer. The raw delta is only
    # +7, which the old bands shrugged at; the elite floor makes it a
    # Steal with a top letter.
    g = performance_grade(8, 1, 40, "WR", overall_finish_rank=2, pick_no=7)
    assert g["verdict"] == "Steal"
    assert g["letter"] in ("A", "A+")
    # Top-6 finish floors at Hit when the pick cost more than that.
    g = performance_grade(15, 5, 40, "WR", pick_no=30)
    assert g["verdict"] in ("Hit", "Steal")


def test_performance_grade_letter_verdict_coherence_sweep():
    # For every reachable combination, the letter must be the letter OF
    # the verdict's tier -- the pair can never contradict.
    for pos in ("QB", "RB", "WR", "TE"):
        for pool in (10, 16, 24, 40, 60):
            for draft_rank in range(1, pool + 1, 3):
                for finish_rank in range(1, pool + 1, 3):
                    for sf in (False, True):
                        g = performance_grade(
                            draft_rank, finish_rank, pool, pos,
                            is_superflex=sf,
                            overall_finish_rank=finish_rank,
                            pick_no=draft_rank * 2)
                        assert g["letter"] in _TIER_LETTERS[g["verdict"]], (
                            pos, pool, draft_rank, finish_rank, sf, g)


def test_grade_summary_performance_pairs_are_coherent():
    # Eight WRs; the sixth one drafted finishes first. Every per-pick
    # pair in the persisted summary must agree.
    picks = [
        {"player_id": "w%d" % i, "pick_no": pn, "round": 1,
         "roster_id": "1", "team": "T1"}
        for i, pn in enumerate([5, 12, 24, 36, 48, 60, 72, 84], start=1)
    ]
    pos = {"w%d" % i: "WR" for i in range(1, 9)}
    adp = {"w%d" % i: float(pn + 1) for i, pn in
           enumerate([5, 12, 24, 36, 48, 60, 72, 84], start=1)}
    ppg = {"w1": 15.0, "w2": 12.0, "w3": 11.0, "w4": 10.0, "w5": 9.0,
           "w6": 22.0, "w7": 8.0, "w8": 7.0}
    s = build_grade_summary(picks, adp, pos, num_teams=10,
                            draft_type="redraft", ppg_by_player=ppg)
    for pid, entry in s["per_pick"].items():
        if entry["verdict"]:
            assert entry["grade"] in _TIER_LETTERS[entry["verdict"]], (pid, entry)
    # w6 was drafted sixth of the eight and finished first: a steal.
    assert s["per_pick"]["w6"]["verdict"] == "Steal"
    assert s["per_pick"]["w6"]["grade"] in ("A", "A+")
    assert s["performance"]["biggest_steal"]["player_id"] == "w6"


# ── Board cache + legacy coherence guard ───────────────────────────────────

def test_board_second_open_uses_cache(monkeypatch):
    conn = _FakeConn([_draft()], picks=_PICKS)
    client = _app(monkeypatch, conn)
    first = client.get("/api/draft-database/d1/board").get_json()
    n_queries = len(conn.queries)
    second = client.get("/api/draft-database/d1/board").get_json()
    assert len(conn.queries) == n_queries  # cache hit: no new queries
    assert first == second


def test_board_cache_never_leaks_you_markers(monkeypatch):
    # The cached payload is viewer-independent: a signed-in viewer's
    # open populates it, and a guest hitting the same cache must not
    # inherit the YOU markers.
    conn = _FakeConn([_draft()], picks=_PICKS)
    app = Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(ddb.draft_db_bp)
    import dashboard_services.db as dbmod
    monkeypatch.setattr(dbmod, "get_conn", lambda: conn)
    monkeypatch.setattr(ddb, "_players_map", lambda: {
        "p1": {"name": "Player One", "pos": "WR", "team": "KC", "espnID": "111"},
        "p2": {"name": "Player Two", "pos": "RB", "team": "SF", "espnID": "222"},
        "p3": {"name": "Player Three", "pos": "QB", "team": "BUF"},
    })
    ddb._BOARD_CACHE.clear()
    viewer = app.test_client()
    with viewer.session_transaction() as s:
        s["viewer_user_id"] = "user-me"
    data = viewer.get("/api/draft-database/d1/board").get_json()
    assert data["viewer_in_draft"] is True
    guest = app.test_client()  # same app + cache, no session cookie
    data2 = guest.get("/api/draft-database/d1/board").get_json()
    assert data2["viewer_in_draft"] is False
    assert all(not t["is_you"] for t in data2["teams"])
    cells = [c for row in data2["rounds"] for c in row["cells"] if c]
    assert all(not c["is_you"] for c in cells)


def test_board_coherence_guard_fixes_legacy_pairs(monkeypatch):
    summary = {"per_pick": {
        "p1": {"grade": "A+", "verdict": "Bust", "adp_diff": 5.0,
               "delta_pick": -20},
        "p2": {"grade": "A", "verdict": "Steal", "adp_diff": -1.0,
               "delta_pick": 12},
        "p3": {"grade": "B", "verdict": None, "adp_diff": 2.0,
               "delta_pick": None},
    }}
    conn = _FakeConn([_draft(grade_summary=summary)], picks=_PICKS)
    client = _app(monkeypatch, conn)
    data = client.get("/api/draft-database/d1/board").get_json()
    cells = {c["player_id"]: c for row in data["rounds"]
             for c in row["cells"] if c}
    # The contradicting legacy pair is rewritten to the verdict's tier.
    assert cells["p1"]["grade"] == "F"
    assert cells["p1"]["verdict"] == "Bust"
    # A coherent pair and an at-draft-only letter pass through untouched.
    assert cells["p2"]["grade"] == "A"
    assert cells["p3"]["grade"] == "B"
    assert cells["p3"]["verdict"] is None


# ── Metadata line ───────────────────────────────────────────────────────────

def test_meta_line_dedupes_redraft_and_orders_facts():
    from datetime import datetime as _dt
    line = ddb._meta_line({
        "season": 2026, "draft_started_at": _dt(2026, 9, 4),
        "num_teams": 10, "is_superflex": False, "league_format": "redraft",
        "draft_type": "redraft", "scoring_type": "std", "rounds": 15})
    assert line == "2026 · Sep 4, 2026 · 10-team · 1QB · Redraft · Standard · 15 rounds"


def test_meta_line_drops_date_that_contradicts_season():
    from datetime import datetime as _dt
    line = ddb._meta_line({
        "season": 2026, "draft_started_at": _dt(2027, 9, 4),
        "num_teams": 10, "is_superflex": False, "league_format": "redraft",
        "draft_type": "redraft", "scoring_type": "std", "rounds": 15})
    assert "2027" not in line
    assert line.startswith("2026 · 10-team")


def test_list_api_items_carry_meta(monkeypatch):
    conn = _FakeConn([_draft(league_format="redraft", draft_type="redraft")])
    client = _app(monkeypatch, conn)
    item = client.get("/api/draft-database").get_json()["drafts"][0]
    assert item["meta"].count("Redraft") == 1


# ── Crawler roster names ────────────────────────────────────────────────────

def test_roster_names_prefers_roster_metadata_team_name():
    from data_building.trade_intel.draft_adp_crawler import _roster_names
    users = [{"user_id": "u1", "display_name": "Some Dude",
              "username": "kzilch0", "metadata": {}}]
    rosters = [{"roster_id": 3, "owner_id": "u1",
                "metadata": {"team_name": "Real Team Name"}}]
    assert _roster_names(users, rosters) == {"3": "Real Team Name"}
    # Without a roster team name the user label is the fallback.
    rosters[0]["metadata"] = {}
    assert _roster_names(users, rosters) == {"3": "Some Dude"}


# ── Page: search removal, chrome, icons, pagination, board ─────────────────

def test_page_has_no_search_input():
    src = open("routes/draft_db_bp.py").read()
    assert 'id="ddbSearch"' not in src
    assert "ddb-search" not in src
    assert "state.q" not in ddb._PAGE_JS
    # The list endpoint keeps its q param; only the UI went away.
    assert '"q": (args.get("q") or "").strip()' in src


def test_page_board_hides_list_chrome():
    src = open("routes/draft_db_bp.py").read()
    assert 'id="ddbChrome"' in src
    assert "document.getElementById('ddbChrome').style.display = 'none';" in ddb._PAGE_JS
    assert "document.getElementById('ddbChrome').style.display = '';" in ddb._PAGE_JS


def test_page_icons_do_not_rely_on_fa_glyphs():
    src = open("routes/draft_db_bp.py").read()
    # fa-sliders has no mapping anywhere in the site's icon system and
    # fa-xmark only has the PNG-swap mapping that fails on iOS; the
    # filters button uses the chrome's inline-SVG style and the sheet
    # close a text multiplication sign (the OTP modal's pattern).
    assert "fa-sliders" not in src
    assert "fa-xmark" not in src
    assert 'class="ddb-panel-close-x"' in src
    assert "&times;" in src
    assert 'stroke="currentColor"' in src  # inline SVG sliders icon


def test_page_pagination_is_styled_and_stacks():
    src = open("routes/draft_db_bp.py").read()
    assert ".ti-pagination { display: flex;" in src
    assert ".ti-page-number.active" in src
    # Phone: the count line and the controls stack instead of colliding.
    assert ".ti-pagination { flex-direction: column; align-items: stretch; }" in src


def test_page_no_ellipsis_truncation_on_cards():
    src = open("routes/draft_db_bp.py").read()
    for sel in (".ddb-card-title {", ".ddb-card-meta {", ".ddb-sum-v {"):
        block = src[src.index(sel):src.index("}", src.index(sel))]
        assert "text-overflow: ellipsis" not in block, sel
        assert "overflow-wrap: anywhere" in block, sel


def test_page_board_uses_redesigned_cells_and_prefetch():
    assert "ddb-bcell" in ddb._PAGE_JS
    assert "ddb-board-scroll" in ddb._PAGE_JS
    assert ".ddb-bcell-pick" in open("routes/draft_db_bp.py").read()
    assert "prefetchBoard" in ddb._PAGE_JS
    assert "requestIdleCallback" in ddb._PAGE_JS


def test_page_board_cells_are_hybrid_photo_ledger():
    src = open("routes/draft_db_bp.py").read()
    # Photo Ledger columns (Kaedon's approved hybrid look,
    # 2026-12-11): each team is its own column card under a navy
    # header, columns separated top to bottom, and every cell runs
    # ONE shared template: a headshot rail filling the cell's full
    # height at its left edge, the name block centered beside it,
    # and the grade as a colored strip at the cell's bottom.
    assert ".ddb-col { flex: none; width: 168px;" in src
    assert ".ddb-colh {" in src and "background: #122d4b;" in src
    assert ".ddb-bcell { position: relative; height: 96px;" in src
    assert ".ddb-bcell-photo { position: relative; flex: none; width: 64px;" in src
    assert (".ddb-bcell-photo img { position: absolute; inset: 0; "
            "width: 100%; height: 100%; object-fit: cover; "
            "object-position: center top; }") in src
    assert ".ddb-bcell-strip {" in src
    assert "border-top: 2px solid var(--gc, #64748b);" in src
    assert 'class="ddb-bcell-pos" style="--pos:' in src
    # No initials anywhere: no initials layer in the template, and a
    # headshot that fails to load removes itself, leaving the rail
    # clean and blank.
    assert "ddb-bcell-init" not in src
    assert "ddb-bcell-stripe" not in src
    assert 'onerror="this.remove()"' in ddb._PAGE_JS
    # The position word carries the canonical POS_COLORS from
    # utils/draft_recap.py (the page JS mirrors them).
    assert "WR: '#f97316'" in ddb._PAGE_JS
    assert "TE: '#a855f7'" in ddb._PAGE_JS
    # Geometry from the approved mock: 168px desktop columns on a
    # 34px rail with 4px gaps; phones get 108px columns on a 28px
    # rail, 3px gaps, 36px photo rails and taller 108px cells, and
    # the board still bleeds toward the card edge.
    assert ".ddb-cols { display: flex; gap: 4px;" in src
    assert ".ddb-cols { gap: 3px; padding: 6px; }" in src
    assert ".ddb-railcol { flex: none; width: 34px;" in src
    assert ".ddb-railcol { width: 28px; }" in src
    assert ".ddb-col { width: 108px; }" in src
    assert ".ddb-bcell-photo { width: 36px; }" in src
    assert ".ddb-bcell { height: 108px; }" in src
    assert "margin-left: -18px; margin-right: -18px;" in src


def test_page_board_sticky_headers_cover_scrolled_cells():
    src = open("routes/draft_db_bp.py").read()
    # No padding on the scroll box itself (it left a window above the
    # stuck headers / left of the stuck rail where cells showed
    # through); the inset lives on .ddb-cols and the headers stick
    # over it, fully opaque, above the cells.
    assert ".ddb-board-scroll { overflow: auto; min-width: 0; max-height: min(88vh, 846px);" in src
    assert "border-radius: 12px; padding: 0;" in src
    assert ".ddb-cols { display: flex; gap: 4px; width: max-content; min-width: 100%; padding: 10px;" in src
    assert ".ddb-colh { position: sticky; top: -10px; z-index: 10;" in src
    assert ".ddb-railcol { flex: none; width: 34px; position: sticky; left: 0; z-index: 11;" in src
    assert ".ddb-railh { height: 46px; position: sticky; top: -10px; z-index: 12;" in src
    # Every rail cell carries the solid rail background so picks can
    # never bleed through behind the R labels.
    assert ".ddb-railcell { height: 96px; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 12px; color: var(--text); background: var(--bg-alt); }" in src
    # Height math: 846px cap = 46px header + 8 rounds x 96px + insets.
    assert "max-height: min(85vh, 720px);" in src  # phone: 46 + 6 x 108 + inset


def test_page_board_open_widens_card():
    src = open("routes/draft_db_bp.py").read()
    assert ".ddb-page-card.ddb-board-open { max-width: none; }" in src
    assert "classList.add('ddb-board-open')" in ddb._PAGE_JS
    assert "classList.remove('ddb-board-open')" in ddb._PAGE_JS
    # Startup boards explain the at-draft grading basis.
    assert "Startup grades are at-draft grades" in ddb._PAGE_JS


def test_page_toolbar_is_one_clean_card():
    src = open("routes/draft_db_bp.py").read()
    # Tabs live inside the toolbar card, above the Filters/Sort row.
    assert (src.index('class="ddb-toolbar"') < src.index('class="ddb-tabs"')
            < src.index('class="ddb-toolbar-row"'))
    # No stacked small-caps label over the Sort select (the Filters
    # button carries no label either); the select keeps an aria-label.
    assert 'for="ddbSort"' not in src
    assert '<select id="ddbSort" class="ddb-select" aria-label="Sort">' in src
    # Compact card padding, controls vertically centered in one row.
    assert "border-radius: 14px; padding: 12px;" in src
    assert ".ddb-toolbar-row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }" in src


# ── Stale-summary refresh (board serves the current grading model) ──────

from utils.draft_db_grades import (  # noqa: E402
    GRADE_SUMMARY_VERSION, rebuild_summary_from_persisted)
from utils.draft_recap import verdict_for  # noqa: E402


def _eight_wr_fixture():
    picks = [
        {"player_id": "w%d" % i, "pick_no": pn, "round": i,
         "roster_id": "1" if i % 2 else "2", "team": "T"}
        for i, pn in enumerate([5, 12, 24, 36, 48, 60, 72, 84], start=1)
    ]
    pos = {"w%d" % i: "WR" for i in range(1, 9)}
    ppg = {"w1": 15.0, "w2": 12.0, "w3": 11.0, "w4": 10.0, "w5": 9.0,
           "w6": 22.0, "w7": 8.0, "w8": 7.0}
    return picks, pos, ppg


def _stale_summary(picks, ppg):
    """A version-1 summary the way the pre-rethink model persisted it:
    verdicts from the raw-delta bands (verdict_for), at-draft letters
    passed through the board's coherence guard."""
    from utils.draft_recap import rank_values
    finish = rank_values(ppg)
    per_pick = {}
    for i, p in enumerate(picks, start=1):
        delta = i - finish[p["player_id"]]
        label, _ = verdict_for(delta)
        letter = {"Steal": "A", "Hit": "B", "As drafted": "C",
                  "Reach": "D", "Bust": "F"}[label]
        per_pick[p["player_id"]] = {
            "grade": letter, "adp_diff": 1.0, "verdict": label,
            "delta_pick": delta, "score": None}
    return {"version": 1, "at_draft": {"family": "at_draft"},
            "performance": {"family": "performance", "graded_picks": 8},
            "performance_note": None, "per_pick": per_pick}


def test_rebuild_summary_from_persisted_regrades_with_current_model():
    picks, pos, ppg = _eight_wr_fixture()
    stale = _stale_summary(picks, ppg)
    # w6 was drafted 6th of 8 WRs and finished 1st: the old bands call
    # a +5 delta a Hit; the current model calls it a Steal.
    assert stale["per_pick"]["w6"]["verdict"] == "Hit"
    rebuilt = rebuild_summary_from_persisted(
        stale, picks, pos, ppg, num_teams=10, draft_type="redraft")
    assert rebuilt is not None
    assert rebuilt["version"] == GRADE_SUMMARY_VERSION
    assert rebuilt["per_pick"]["w6"]["verdict"] == "Steal"
    assert rebuilt["per_pick"]["w6"]["grade"] in ("A", "A+")
    # A current summary is not rebuilt.
    assert rebuild_summary_from_persisted(
        rebuilt, picks, pos, ppg, num_teams=10,
        draft_type="redraft") is None


def test_rebuild_startup_summary_drops_performance_family():
    # A stale summary for a STARTUP draft rebuilds without the
    # performance family even though PPG is supplied: the rebuilt
    # picks carry at-draft letters and no verdicts.
    picks, pos, ppg = _eight_wr_fixture()
    stale = _stale_summary(picks, ppg)
    rebuilt = rebuild_summary_from_persisted(
        stale, picks, pos, ppg, num_teams=10, draft_type="startup")
    assert rebuilt is not None
    assert rebuilt["version"] == GRADE_SUMMARY_VERSION
    assert rebuilt["performance"] is None
    assert all(e["verdict"] is None for e in rebuilt["per_pick"].values())


def test_performance_grade_jsn_anchor_wr3_pick7_overall3_is_steal():
    # The Any Given Sunday anchor, at the shared model's own inputs:
    # JSN was the 3rd WR taken (pick 1.07), finished WR2, and was the
    # #3 overall scorer by PPG (#2 on total points). The raw positional
    # delta is only +1, which the old bands read as "As drafted"; the
    # elite-finish floor (overall top-3 taken after pick 3) makes it a
    # Steal.
    g = performance_grade(3, 2, 40, "WR", overall_finish_rank=3,
                          pick_no=7)
    assert g["verdict"] == "Steal"
    assert g["letter"] in ("A", "A+")


class _PpgConn(_FakeConn):
    """Fake conn that also serves season-PPG rows."""

    def __init__(self, drafts, picks=None, ppg_rows=None):
        super().__init__(drafts, picks=picks)
        self.ppg_rows = ppg_rows or []

    def execute(self, query, params=()):
        if "FROM player_weekly_metrics" in " ".join(query.split()):
            self.queries.append((query, list(params or ())))
            return _Cursor(self.ppg_rows)
        return super().execute(query, params)


def test_board_regrades_stale_summary_with_shared_model(monkeypatch):
    picks, pos, ppg = _eight_wr_fixture()
    stale = _stale_summary(picks, ppg)
    board_picks = [
        {"player_id": p["player_id"], "pick_no": p["pick_no"],
         "round": p["round"], "pick_in_round": 1,
         "roster_id": p["roster_id"]}
        for p in picks
    ]
    conn = _PpgConn(
        [_draft(grade_summary=stale, draft_type="redraft",
                league_format="redraft", is_superflex=False)],
        picks=board_picks,
        ppg_rows=[{"player_id": pid, "ppg": v} for pid, v in ppg.items()])
    client = _app(monkeypatch, conn)
    monkeypatch.setattr(ddb, "_players_map", lambda: {
        "w%d" % i: {"name": "Wide %d" % i, "pos": "WR", "team": "KC"}
        for i in range(1, 9)})
    data = client.get("/api/draft-database/d1/board").get_json()
    cells = {c["player_id"]: c for row in data["rounds"]
             for c in row["cells"] if c}
    # The board no longer serves the stale Hit for the 6th-drafted WR
    # who finished first: the shared model grades him a Steal.
    assert cells["w6"]["verdict"] == "Steal"
    assert cells["w6"]["grade"] in ("A", "A+")
    # And the WR drafted first who finished second is not punished
    # (in this 8-man pool he is also a top-3 overall scorer, so the
    # elite-finish floors may lift him; he can never grade down).
    assert cells["w1"]["verdict"] in ("As drafted", "Hit", "Steal")


def test_page_board_cells_use_hybrid_template():
    src = open("routes/draft_db_bp.py").read()
    # One shared cell template: the name block reserves two lines
    # and sits vertically centered beside the photo rail, so
    # one-line names land at the same offsets as two-line names,
    # and the grade strip anchors the cell's bottom in normal
    # flow, never stranded by margin-top: auto and never a pill
    # row floating mid-cell over a pocket of dead white space.
    assert "min-height: 32px" in src
    assert ".ddb-bcell-id { flex: 1; min-width: 0; align-self: center;" in src
    assert "margin-top: auto; padding-top: 3px" not in src
    assert ".ddb-bcell-bottom" not in src
    # Names wrap by word, never ellipsis-truncated mid-word.
    assert ".ddb-bcell-name { font-size: 13.5px;" in src
    assert "overflow-wrap: break-word" in src
    # Scroll cue: edge shadows that appear only while columns sit
    # off that side, plus the sideways-scroll hint in the board
    # markup.
    assert "background-attachment: local, local, scroll, scroll" in src
    assert ".ddb-board-hint" in src
    assert "Scroll sideways for all" in ddb._PAGE_JS


# ── List cards serve the same grades as the board (Batch 1A) ─────────────

class _ListPpgConn(_PpgConn):
    """_PpgConn plus draft_id stamping on the list's batched picks
    query (prod rows carry draft_id; the shared fake picks do not)."""

    def execute(self, query, params=()):
        q = " ".join(query.split())
        if "FROM draft_adp_picks" in q and "ANY(%s)" in q:
            self.queries.append((query, list(params or ())))
            ids = [str(x) for x in (params[0] or [])]
            return _Cursor([{**p, "draft_id": ids[0]} for p in self.picks
                            if ids])
        return super().execute(query, params)


def _wr_players_map(monkeypatch):
    monkeypatch.setattr(ddb, "_players_map", lambda: {
        "w%d" % i: {"name": "Wide %d" % i, "pos": "WR", "team": "KC"}
        for i in range(1, 9)})


def _board_cells(client, draft_id="d1"):
    data = client.get(f"/api/draft-database/{draft_id}/board").get_json()
    return {c["player_id"]: c for row in data["rounds"]
            for c in row["cells"] if c}


def test_list_card_matches_board_for_stale_redraft_summary(monkeypatch):
    # Gate: card grade == board grade for a pre-v3 summary. The stale
    # v1 summary has no performance superlatives at all, so a card
    # serving it verbatim could never name the performance steal the
    # board shows; after the list refresh both surfaces agree.
    picks, pos, ppg = _eight_wr_fixture()
    stale = _stale_summary(picks, ppg)
    board_picks = [
        {"player_id": p["player_id"], "pick_no": p["pick_no"],
         "round": p["round"], "pick_in_round": 1,
         "roster_id": p["roster_id"]}
        for p in picks
    ]
    conn = _ListPpgConn(
        [_draft(grade_summary=stale, draft_type="redraft",
                league_format="redraft", is_superflex=False)],
        picks=board_picks,
        ppg_rows=[{"player_id": pid, "ppg": v} for pid, v in ppg.items()])
    client = _app(monkeypatch, conn)
    _wr_players_map(monkeypatch)
    card = client.get("/api/draft-database").get_json()["drafts"][0]
    assert card["superlative_family"] == "performance"
    assert card["biggest_steal"]["player_id"] == "w6"
    cells = _board_cells(client)
    assert card["biggest_steal"]["grade"] == cells["w6"]["grade"]
    assert card["biggest_steal"]["verdict"] == cells["w6"]["verdict"] == "Steal"
    assert card["biggest_bust"]["grade"] == \
        cells[card["biggest_bust"]["player_id"]]["grade"]


def test_list_card_matches_board_for_december_startup_stale(monkeypatch):
    # A December startup persisted at v2, when the performance family
    # was (wrongly) applied to startups: per-pick letters are the
    # performance letters and the headline family is performance.
    # The list refresh runs the same _refreshed_summary path as the
    # board, fallback guard included, so card and board cannot
    # diverge on this draft either.
    from datetime import datetime
    picks, pos, ppg = _eight_wr_fixture()
    diffs = {"w1": -20.0, "w2": -5.0, "w3": 0.0, "w4": 3.0,
             "w5": 6.0, "w6": 30.0, "w7": 10.0, "w8": 12.0}
    adp_map = {p["player_id"]: p["pick_no"] - diffs[p["player_id"]]
               for p in picks}
    perf = build_grade_summary(picks, adp_map, pos, is_superflex=False,
                               num_teams=10, draft_type="redraft",
                               ppg_by_player=ppg)
    v2 = build_grade_summary(picks, adp_map, pos, is_superflex=False,
                             num_teams=10, draft_type="startup")
    v2["version"] = 2
    v2["performance"] = perf["performance"]
    v2["per_pick"] = perf["per_pick"]
    board_picks = [
        {"player_id": p["player_id"], "pick_no": p["pick_no"],
         "round": p["round"], "pick_in_round": 1,
         "roster_id": p["roster_id"]}
        for p in picks
    ]
    conn = _ListPpgConn(
        [_draft(grade_summary=v2, draft_type="startup",
                league_format="dynasty", is_superflex=False,
                season=2025, draft_started_at=datetime(2025, 12, 8))],
        picks=board_picks,
        ppg_rows=[{"player_id": pid, "ppg": v} for pid, v in ppg.items()])
    client = _app(monkeypatch, conn)
    _wr_players_map(monkeypatch)
    card = client.get("/api/draft-database").get_json()["drafts"][0]
    cells = _board_cells(client)
    for key in ("biggest_steal", "biggest_bust"):
        entry = card[key]
        assert entry is not None
        assert entry["grade"] == cells[entry["player_id"]]["grade"]
    assert card["best_draft"]["grade"] is not None


def test_list_current_summary_served_verbatim_no_refresh_queries(monkeypatch):
    # A current (v3) summary must not trigger any refresh work: no
    # batched picks query, no PPG query -- list latency stays flat.
    picks, pos, ppg = _eight_wr_fixture()
    current = build_grade_summary(
        picks, {p["player_id"]: float(p["pick_no"]) for p in picks}, pos,
        is_superflex=False, num_teams=10, draft_type="redraft",
        ppg_by_player=ppg)
    assert current["version"] == GRADE_SUMMARY_VERSION
    conn = _ListPpgConn([_draft(grade_summary=current, draft_type="redraft",
                                league_format="redraft", is_superflex=False)],
                        picks=[], ppg_rows=[])
    client = _app(monkeypatch, conn)
    _wr_players_map(monkeypatch)
    card = client.get("/api/draft-database").get_json()["drafts"][0]
    assert card["superlative_family"] == "performance"
    assert not any("ANY(%s)" in " ".join(q.split()) and "draft_adp_picks" in q
                   for q, _ in conn.queries)
    assert not any("player_weekly_metrics" in q for q, _ in conn.queries)


def test_list_refresh_is_one_batched_picks_query_per_page(monkeypatch):
    # Bounded per page: two stale drafts on one page cost ONE batched
    # picks query, not one per card.
    picks, pos, ppg = _eight_wr_fixture()
    stale = _stale_summary(picks, ppg)
    board_picks = [
        {"player_id": p["player_id"], "pick_no": p["pick_no"],
         "round": p["round"], "pick_in_round": 1,
         "roster_id": p["roster_id"]}
        for p in picks
    ]
    drafts = [
        _draft(draft_id="d1", grade_summary=stale, draft_type="redraft",
               league_format="redraft", is_superflex=False),
        _draft(draft_id="d2", league_id="L2", grade_summary=dict(stale),
               draft_type="redraft", league_format="redraft",
               is_superflex=False),
    ]
    conn = _ListPpgConn(
        drafts, picks=board_picks,
        ppg_rows=[{"player_id": pid, "ppg": v} for pid, v in ppg.items()])
    client = _app(monkeypatch, conn)
    _wr_players_map(monkeypatch)
    client.get("/api/draft-database")
    batched = [q for q, _ in conn.queries
               if "draft_adp_picks" in q and "ANY(%s)" in " ".join(q.split())]
    assert len(batched) == 1
# ── Batch 4: rookie team score is slot-adjusted efficiency ──────────────

def _rookie_picks_and_maps():
    picks = [
        {"player_id": "a1", "pick_no": 1, "round": 1, "roster_id": "1", "team": "Team One"},
        {"player_id": "a2", "pick_no": 24, "round": 2, "roster_id": "1", "team": "Team One"},
        {"player_id": "b1", "pick_no": 2, "round": 1, "roster_id": "2", "team": "Team Two"},
        {"player_id": "b2", "pick_no": 23, "round": 2, "roster_id": "2", "team": "Team Two"},
    ]
    adp = {"a1": 1.0, "a2": 24.0, "b1": 2.0, "b2": 23.0}
    pos = {"a1": "RB", "a2": "RB", "b1": "RB", "b2": "RB"}
    return picks, adp, pos


def test_rookie_best_draft_uses_slot_adjusted_efficiency():
    picks, adp, pos = _rookie_picks_and_maps()
    # Team Two's picks massively out-produce Team One's at the same slots.
    ppg = {"a1": 8.0, "a2": 6.0, "b1": 22.0, "b2": 18.0}
    s = build_grade_summary(picks, adp, pos, num_teams=12,
                            draft_type="rookie", ppg_by_player=ppg)
    bd = s["at_draft"]["best_draft"]
    assert bd["team"] == "Team Two"
    assert bd["basis"] == "slot_adjusted_efficiency_position_curve"
    assert bd["efficiency"] > 1.0
    assert bd["grade"] in ("A+", "A", "B", "C")


def test_rookie_efficiency_volume_neutral():
    # A team with MORE total production spread over MORE premium slots
    # must not win the rookie team score on volume: efficiency divides
    # by the slot expectation of every pick owned (the old
    # total-production label rewarded owning more/earlier picks).
    from utils.draft_db_grades import rookie_team_efficiency
    rows = [
        {"roster_id": "1", "team": "Hoarder", "pos": "RB", "round": 1, "ppg": 15.0},
        {"roster_id": "1", "team": "Hoarder", "pos": "RB", "round": 1, "ppg": 15.0},
        {"roster_id": "1", "team": "Hoarder", "pos": "RB", "round": 1, "ppg": 15.0},
        {"roster_id": "2", "team": "Sniper", "pos": "RB", "round": 1, "ppg": 20.0},
    ]
    out = rookie_team_efficiency(rows, is_superflex=False)
    # Hoarder produced 45 total PPG to Sniper's 20, yet Sniper wins:
    # per-slot efficiency, not volume.
    assert out[0]["team"] == "Sniper"
    assert out[0]["efficiency"] > out[1]["efficiency"]


def test_startup_best_draft_still_letter_mean_no_efficiency_basis():
    picks, adp, pos = _rookie_picks_and_maps()
    ppg = {"a1": 8.0, "a2": 6.0, "b1": 22.0, "b2": 18.0}
    s = build_grade_summary(picks, adp, pos, num_teams=12,
                            draft_type="startup", ppg_by_player=ppg)
    bd = s["at_draft"]["best_draft"]
    # Batch 4's point stands: no rookie EFFICIENCY basis on a startup.
    # Batch 5A records the startup basis explicitly; with no dynasty
    # values loaded this draft is letter-average based.
    assert bd.get("basis") != "slot_adjusted_efficiency_position_curve"
    assert bd["basis"] == "letter_average"
    assert s["performance"] is None
# ── Startup composite team grades (Batch 5A) ────────────────────────────────

def _startup_composite_fixture():
    """4-team, 12-picks-per-team startup. ADP is neutral (avg_pick ==
    pick_no) so the letter average cannot separate the teams; dynasty
    values can: roster 1 drafted a 1.3x-value roster, roster 4 a 0.7x
    one. PPG tracks value so the Starters term agrees."""
    cycle = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "RB", "WR", "QB",
             "RB", "WR"]
    mult = {"1": 1.3, "2": 1.05, "3": 0.95, "4": 0.7}
    picks, adp, pos, vals, ppg = [], {}, {}, {}, {}
    pn = 0
    for rnd in range(12):
        order = ["1", "2", "3", "4"] if rnd % 2 == 0 else ["4", "3", "2", "1"]
        for rid in order:
            pn += 1
            pid = "t%sp%d" % (rid, rnd)
            picks.append({"player_id": pid, "pick_no": pn,
                          "round": rnd + 1, "roster_id": rid,
                          "team": "Team %s" % rid})
            adp[pid] = float(pn)
            pos[pid] = cycle[rnd]
            v = max(50.0, (3200.0 - pn * 55.0)) * mult[rid]
            vals[pid] = v
            ppg[pid] = v / 220.0
    return picks, adp, pos, vals, ppg


def test_grade_summary_startup_composite_basis_with_values():
    picks, adp, pos, vals, ppg = _startup_composite_fixture()
    s = build_grade_summary(picks, adp, pos, num_teams=4,
                            draft_type="startup", ppg_by_player=ppg,
                            values_by_player=vals)
    ad = s["at_draft"]
    assert ad["basis"] == "startup_composite"
    tg = ad["team_grades"]
    assert len(tg) == 4
    # Sorted desc by score; the value-loaded roster wins, the thin one last.
    assert [t["score"] for t in tg] == sorted(
        (t["score"] for t in tg), reverse=True)
    assert tg[0]["roster_id"] == "1"
    assert tg[-1]["roster_id"] == "4"
    # best_draft IS the composite winner, carrying score + basis.
    bd = ad["best_draft"]
    assert bd["roster_id"] == "1"
    assert bd["basis"] == "startup_composite"
    assert bd["score"] == tg[0]["score"]
    assert bd["grade"] == tg[0]["grade"]
    # Startup still never takes the performance family.
    assert s["performance"] is None


def test_grade_summary_startup_falls_back_without_values():
    picks, adp, pos, vals, ppg = _startup_composite_fixture()
    s = build_grade_summary(picks, adp, pos, num_teams=4,
                            draft_type="startup", ppg_by_player=ppg)
    ad = s["at_draft"]
    assert ad["basis"] == "letter_average"
    assert "team_grades" not in ad
    assert ad["best_draft"]["basis"] == "letter_average"
    # The fallback IS the pre-composite summary: same best_draft grade
    # as a build that never heard of values.
    base = build_grade_summary(picks, adp, pos, num_teams=4,
                               draft_type="startup")
    assert ad["best_draft"]["grade"] == base["at_draft"]["best_draft"]["grade"]


def test_grade_summary_startup_falls_back_on_thin_value_coverage():
    picks, adp, pos, vals, ppg = _startup_composite_fixture()
    thin = {pid: v for i, (pid, v) in enumerate(vals.items()) if i % 4 == 0}
    s = build_grade_summary(picks, adp, pos, num_teams=4,
                            draft_type="startup", ppg_by_player=ppg,
                            values_by_player=thin)
    assert s["at_draft"]["basis"] == "letter_average"
    assert "team_grades" not in s["at_draft"]


def test_grade_summary_non_startup_ignores_values():
    picks, adp, pos, vals, ppg = _startup_composite_fixture()
    s = build_grade_summary(picks, adp, pos, num_teams=4,
                            draft_type="redraft", ppg_by_player=ppg,
                            values_by_player=vals)
    assert "basis" not in s["at_draft"]
    assert "team_grades" not in s["at_draft"]
# ── Startup horizon split (Batch 5B) ────────────────────────────────────

def test_grade_summary_startup_horizon_split_fields():
    from utils.draft_grade import dr_grade_letter
    picks, adp, pos, vals, ppg = _startup_composite_fixture()
    s = build_grade_summary(picks, adp, pos, num_teams=4,
                            draft_type="startup", ppg_by_player=ppg,
                            values_by_player=vals)
    ad = s["at_draft"]
    assert ad["basis"] == "startup_composite"
    for t in ad["team_grades"]:
        # Compete IS the headline composite: same number, and the
        # headline letter is still the letter of that number.
        assert t["compete"] == t["score"]
        assert t["grade"] == dr_grade_letter(t["compete"])
        # Outlook is additive and on the same 0-100 scale.
        assert "outlook" in t
        assert 0.0 <= t["outlook"] <= 100.0
    bd = ad["best_draft"]
    assert bd["compete"] == ad["team_grades"][0]["compete"]
    assert bd["outlook"] == ad["team_grades"][0]["outlook"]
    assert bd["grade"] == ad["team_grades"][0]["grade"]
    assert bd["score"] == bd["compete"]


def test_grade_summary_startup_horizon_absent_on_letter_average():
    picks, adp, pos, vals, ppg = _startup_composite_fixture()
    s = build_grade_summary(picks, adp, pos, num_teams=4,
                            draft_type="startup", ppg_by_player=ppg)
    bd = s["at_draft"]["best_draft"]
    assert bd["basis"] == "letter_average"
    # No composite, no horizon split: never invent sub-scores.
    assert "compete" not in bd
    assert "outlook" not in bd


def _rebuild_shaped_fixture():
    """2-team startup. Roster Y drafted the high-value young core
    (values 1.3x) whose players barely score yet (PPG near zero next
    to value); roster V drafted a mid-value win-now core (0.85x) with
    full PPG. Y's Starters term is the weak leg; its Value and
    Construction are strong."""
    cycle = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "RB", "WR", "QB",
             "RB", "WR"]
    picks, adp, pos, vals, ppg = [], {}, {}, {}, {}
    pn = 0
    for rnd in range(12):
        for rid in ("Y", "V"):
            pn += 1
            pid = "t%sp%d" % (rid, rnd)
            picks.append({"player_id": pid, "pick_no": pn,
                          "round": rnd + 1, "roster_id": rid,
                          "team": "Team %s" % rid})
            adp[pid] = float(pn)
            pos[pid] = cycle[rnd]
            base = max(50.0, 3200.0 - pn * 55.0)
            if rid == "Y":
                vals[pid] = base * 1.3
                ppg[pid] = base / 2200.0
            else:
                vals[pid] = base * 0.85
                ppg[pid] = base / 200.0
    return picks, adp, pos, vals, ppg


def test_horizon_split_rebuild_reads_higher_on_outlook():
    picks, adp, pos, vals, ppg = _rebuild_shaped_fixture()
    s = build_grade_summary(picks, adp, pos, num_teams=2,
                            draft_type="startup", ppg_by_player=ppg,
                            values_by_player=vals)
    tg = {t["roster_id"]: t for t in s["at_draft"]["team_grades"]}
    young = tg["Y"]
    # The whole point of 5B: the rebuild's headline stays the plain
    # composite, but its Outlook (no Starters term) reads higher.
    assert young["outlook"] > young["compete"]
