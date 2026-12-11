"""Tests for the four board sources added 2026-12-11 (cbs,
tankathon, thebigboard, walter): parsers run against REAL captured
pages in tests/fixtures/ (trimmed of page chrome; the board tables
and rows verbatim, fetched live 2026-12-11), the {year}-only URL
templating, name matching through market_blend's index, and a
save/read round-trip. The named acceptance case throughout is
Jackson Harris (WR, LSU): a top-30 talent the original five boards
barely priced, ranked 19/34/24/25 by the four new ones."""

from collections import namedtuple
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("bs4")

from data_building.rookie_pipeline import draft_board_snapshots as B  # noqa: E402
from data_building.rookie_pipeline import market_blend as MB  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


def _fixture(name):
    return (FIXTURES / name).read_text()


def _by_name(parsed):
    return {r["player_name"]: r for r in parsed["rows"]}


class TestCbs:
    def test_full_board_fields(self):
        p = B.parse_cbs(_fixture("cbs_2027.html"))
        assert p["draft_year"] == 2027 and len(p["rows"]) == 200
        r = p["rows"][0]
        assert (r["player_name"], r["board_rank"], r["position"],
                r["school"]) == ("Jeremiah Smith", 1, "WR", "Ohio State")
        tail = p["rows"][-1]
        assert (tail["player_name"], tail["board_rank"]) == \
            ("Samuel Gbatu Jr.", 200)

    def test_harris_and_simmons_ranks(self):
        by = _by_name(B.parse_cbs(_fixture("cbs_2027.html")))
        h = by["Jackson Harris"]
        assert (h["board_rank"], h["position"], h["school"]) == \
            (19, "WR", "LSU")
        assert h["extra"]["pos_rank"] == 3
        assert by["Austin Simmons"]["board_rank"] == 10
        # The other Harris on the board is a different player.
        assert by["Reed Harris"]["board_rank"] == 33

    def test_analysis_rows_are_skipped(self):
        # The real table interleaves a stats/analysis row under
        # every player row; only the 200 player rows parse.
        p = B.parse_cbs(_fixture("cbs_2027.html"))
        ranks = [r["board_rank"] for r in p["rows"]]
        assert ranks == list(range(1, 201))


class TestTankathon:
    def test_ranked_board_fields(self):
        p = B.parse_tankathon(_fixture("tankathon_2027.html"))
        assert p["draft_year"] == 2027 and len(p["rows"]) == 165
        r = p["rows"][0]
        assert (r["player_name"], r["board_rank"], r["position"],
                r["school"]) == ("Jeremiah Smith", 1, "WR", "Ohio State")
        assert (p["rows"][-1]["player_name"],
                p["rows"][-1]["board_rank"]) == ("Xavier Chaplin", 165)

    def test_harris_and_simmons_ranks(self):
        by = _by_name(B.parse_tankathon(_fixture("tankathon_2027.html")))
        h = by["Jackson Harris"]
        assert (h["board_rank"], h["position"], h["school"]) == \
            (34, "WR", "LSU")
        assert by["Austin Simmons"]["board_rank"] == 18

    def test_future_class_watch_rows_stop_the_board(self):
        # Past rank 165 the container lists 2028/2029 watch rows
        # whose pick cell holds the class year, not a rank.
        p = B.parse_tankathon(_fixture("tankathon_2027.html"))
        assert [r["board_rank"] for r in p["rows"]] == list(range(1, 166))
        assert "Harlem Berry" not in _by_name(p)  # a 2028 watch name


class TestTheBigBoard:
    def test_full_board_fields(self):
        p = B.parse_thebigboard(_fixture("thebigboard_2027.html"))
        assert p["draft_year"] == 2027 and len(p["rows"]) == 322
        r = p["rows"][0]
        assert (r["player_name"], r["board_rank"], r["position"],
                r["school"]) == ("Jeremiah Smith", 1, "WR", "Ohio State")
        assert (p["rows"][-1]["player_name"],
                p["rows"][-1]["board_rank"]) == ("Javien Toviano", 322)

    def test_mock_average_lands_in_mock_adp(self):
        by = _by_name(B.parse_thebigboard(_fixture("thebigboard_2027.html")))
        h = by["Jackson Harris"]
        assert h["board_rank"] == 24 and h["mock_adp"] == 25.6
        assert h["n_sources"] == 25 and h["extra"]["mocks"] == 25
        # implied_pick prefers the mock average over the raw rank.
        assert B.implied_pick(h) == 25.6
        s = by["Austin Simmons"]
        assert s["board_rank"] == 44 and s["mock_adp"] == 82.6


class TestWalter:
    def test_top_100_fields(self):
        p = B.parse_walter(_fixture("walter_2027.html"))
        assert p["draft_year"] == 2027 and len(p["rows"]) == 100
        assert [r["board_rank"] for r in p["rows"]] == list(range(1, 101))
        r = p["rows"][0]
        assert (r["player_name"], r["position"], r["school"]) == \
            ("Jeremiah Smith", "WR", "Ohio State")

    def test_harris_ranked_simmons_absent(self):
        by = _by_name(B.parse_walter(_fixture("walter_2027.html")))
        h = by["Jackson Harris"]
        assert (h["board_rank"], h["position"], h["school"]) == \
            (25, "WR", "LSU")
        assert by["Reed Harris"]["board_rank"] == 17
        assert "Austin Simmons" not in by

    def test_year_only_template(self, monkeypatch):
        asked = []

        def fetch(url):
            asked.append(url)
            return _fixture("walter_2027.html")

        p = B.snapshot_source("walter", fetch=fetch, pause=0)
        assert len(p["rows"]) == 100 and p["draft_year"] == 2027
        year = B._upcoming_draft_year()
        assert asked == [f"https://walterfootball.com/"
                         f"nfldraftbigboard{year}.php"]


class TestRegistry:
    def test_every_source_has_parser_and_floor(self):
        for src in (list(B.SOURCES) + list(B.PAGE_TEMPLATES)
                    + list(B.YEAR_TEMPLATES)):
            assert src in B.PARSERS, src
            assert src in B.MIN_ROWS, src

    def test_new_sources_registered(self):
        assert set(B.SOURCES) >= {"cbs", "tankathon", "thebigboard"}
        assert set(B.YEAR_TEMPLATES) == {"walter"}
        assert B.MIN_ROWS["cbs"] == 150
        assert B.MIN_ROWS["tankathon"] == 150
        assert B.MIN_ROWS["thebigboard"] == 250
        assert B.MIN_ROWS["walter"] == 80

    def test_run_fails_soft_per_source(self):
        def fetch(url):
            if "walterfootball" in url:
                raise ConnectionError("down")
            return _fixture("cbs_2027.html")

        saved = []
        res = B.run_board_snapshots(
            sources=["cbs", "walter"], fetch=fetch,
            save=lambda s, p: saved.append(s) or len(p["rows"]), pause=0)
        assert res["ok"]["cbs"]["rows"] == 200
        assert "walter" in res["failed"]
        assert saved == ["cbs"]


def _market(source, parsed):
    return {r["player_key"]: {source: r} for r in parsed["rows"]}


class TestMatcher:
    @pytest.mark.parametrize("source,fixture,rank", [
        ("cbs", "cbs_2027.html", 19),
        ("tankathon", "tankathon_2027.html", 34),
        ("thebigboard", "thebigboard_2027.html", 24),
        ("walter", "walter_2027.html", 25),
    ])
    def test_jackson_harris_matches_every_new_board(
            self, source, fixture, rank):
        idx = MB._MarketIndex(_market(source, B.PARSERS[source](
            _fixture(fixture))))
        hit = idx.lookup({"name": "Jackson Harris", "school": "LSU",
                          "position": "WR"})
        assert hit[source]["board_rank"] == rank

    def test_suffix_forms_fold(self):
        # CBS lists "Samuel Gbatu Jr."; the stored prospect drops
        # the suffix. Tankathon's "Jermaine Mathews Jr." likewise.
        idx = MB._MarketIndex(_market(
            "cbs", B.parse_cbs(_fixture("cbs_2027.html"))))
        hit = idx.lookup({"name": "Samuel Gbatu", "school": "UC-Davis",
                          "position": "WR"})
        assert hit["cbs"]["board_rank"] == 200
        idx = MB._MarketIndex(_market(
            "tankathon", B.parse_tankathon(_fixture("tankathon_2027.html"))))
        hit = idx.lookup({"name": "Jermaine Mathews", "school": "Ohio State",
                          "position": "CB"})
        assert hit["tankathon"]["board_rank"] == 160

    def test_namesakes_do_not_cross_match(self):
        # Reed Harris (Arizona State) must not satisfy a lookup for
        # the LSU receiver, and vice versa.
        idx = MB._MarketIndex(_market(
            "cbs", B.parse_cbs(_fixture("cbs_2027.html"))))
        hit = idx.lookup({"name": "Reed Harris",
                          "school": "Arizona State", "position": "WR"})
        assert hit["cbs"]["board_rank"] == 33


# ── Save/read round-trip against an in-memory fake of get_conn ──────

_Col = namedtuple("Col", ["name"])
_LATEST_COLS = ["source", "player_key", "player_name", "position",
                "school", "board_rank", "proj_round", "avg_rank",
                "mock_adp", "n_sources", "snapshot_date"]


class _FakeCur:
    def __init__(self, store):
        self.store = store
        self.description = None
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        if "INSERT INTO prospect_board_snapshots" in sql:
            (source, d, year, key, name, pos, school, rank, rnd,
             avg, adp, n, _extra) = params
            self.store[(source, key)] = {
                "snapshot_date": d, "draft_year": year, "player_name": name,
                "position": pos, "school": school, "board_rank": rank,
                "proj_round": rnd, "avg_rank": avg, "mock_adp": adp,
                "n_sources": n}
        elif "FROM prospect_board_snapshots" in sql:
            year, positions, unassigned, _age, _un2 = params
            best = {}
            for (source, key), r in self.store.items():
                if r["draft_year"] != year:
                    continue
                pos = r["position"]
                if pos is not None and pos not in positions \
                        and pos.upper() not in unassigned:
                    continue
                cur = best.get((source, key))
                if cur is None or r["snapshot_date"] > cur["snapshot_date"]:
                    best[(source, key)] = r
            self.description = [_Col(c) for c in _LATEST_COLS]
            self._rows = [
                dict(zip(_LATEST_COLS,
                         (src, key, r["player_name"], r["position"],
                          r["school"], r["board_rank"], r["proj_round"],
                          r["avg_rank"], r["mock_adp"], r["n_sources"],
                          r["snapshot_date"])))
                for (src, key), r in best.items()]

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def cursor(self):
        return _FakeCur(self.store)

    def commit(self):
        pass


@pytest.fixture
def fake_db(monkeypatch):
    store = {}
    conn = _FakeConn(store)

    @contextmanager
    def _cm():
        yield conn

    monkeypatch.setattr("dashboard_services.db.get_conn", lambda: _cm())
    return store


class TestRoundTrip:
    def test_thebigboard_mock_adp_reaches_the_market(self, fake_db):
        parsed = B.parse_thebigboard(_fixture("thebigboard_2027.html"))
        n = B.save_snapshot("thebigboard", parsed,
                            snapshot_date=date(2026, 12, 11))
        assert n == 322
        market = B.latest_market(2027)
        row = market["jacksonharris"]["thebigboard"]
        assert row["board_rank"] == 24 and row["mock_adp"] == 25.6
        assert MB.market_pick(market["jacksonharris"])["pick"] == 25.6
