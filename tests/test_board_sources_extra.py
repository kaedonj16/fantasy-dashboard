"""Tests for the three added board sources (pfn_board, drafttek,
nfldraftbuzz): parsers run against REAL captured pages in
tests/fixtures/ (trimmed of page chrome; tables and data payloads
verbatim -- PFN and DraftTek fetched live 2026-12-04, NFL Draft Buzz
from a web.archive.org capture of the live page, since the site
answers plain HTTP clients with a Cloudflare challenge), pagination,
name matching through market_blend's index, a save/read round-trip
per source, and the two-deep-board below-board semantics."""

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


class TestPfnBoard:
    def test_payload_parse_full_board(self):
        p = B.parse_pfn_board(_fixture("pfn_board_2027.html"))
        assert p["draft_year"] == 2027
        assert len(p["rows"]) == 384
        r = p["rows"][0]
        assert (r["player_name"], r["board_rank"], r["position"],
                r["school"]) == ("Jeremiah Smith", 1, "WR", "Ohio State")
        assert r["avg_rank"] == 1.0 and r["mock_adp"] == 2.0
        assert r["n_sources"] == 2 and r["extra"]["score"] == 96.1
        tail = p["rows"][-1]
        assert (tail["player_name"], tail["board_rank"]) == ("Kip Lewis", 384)
        # Unrated by either analyst in the payload: no invented score.
        assert tail["extra"]["score"] is None

    def test_table_fallback_when_payload_absent(self):
        html = _fixture("pfn_board_2027.html")
        start = html.find("<script")
        html = html[:start] + "</body></html>"  # drop the payload script
        p = B.parse_pfn_board(html)
        assert len(p["rows"]) == 6  # the fixture's rendered rows
        r = p["rows"][0]
        assert r["player_name"] == "Jeremiah Smith"
        assert r["extra"]["score"] == 96.1 and r["mock_adp"] == 2.0
        assert r["avg_rank"] == 1.0


class TestDraftTek:
    def test_page_one_fields(self):
        p = B.parse_drafttek(_fixture("drafttek_2027_p1.html"))
        assert p["draft_year"] == 2027 and len(p["rows"]) == 150
        r = p["rows"][0]
        assert (r["player_name"], r["board_rank"], r["position"],
                r["school"]) == ("Jeremiah Smith", 1, "WR", "Ohio State")
        assert p["rows"][-1]["player_name"] == "Leroy Harris III"
        assert p["rows"][-1]["board_rank"] == 150

    def test_slot_wr_normalizes_to_wr(self):
        p = B.parse_drafttek(_fixture("drafttek_2027_p1.html"))
        craver = next(r for r in p["rows"]
                      if r["player_name"] == "Mario Craver")
        assert craver["position"] == "WR"  # the page lists him as WRS

    def test_last_page_ranks(self):
        p = B.parse_drafttek(_fixture("drafttek_2027_p4.html"))
        assert len(p["rows"]) == 150
        assert p["rows"][0]["board_rank"] == 451
        assert p["rows"][-1]["board_rank"] == 600


class TestNflDraftBuzz:
    def test_page_fields(self):
        p = B.parse_nfldraftbuzz(_fixture("nfldraftbuzz_2027_p1.html"))
        assert p["draft_year"] == 2027 and len(p["rows"]) == 12
        r = p["rows"][0]
        assert (r["player_name"], r["board_rank"], r["position"],
                r["school"]) == ("Jeremiah Smith", 1, "WR", "Ohio State")
        # AVG OVR RANK is the All Scouts Average -> avg_rank.
        assert r["avg_rank"] == 2.0 and r["extra"]["rating"] == 94.0
        assert r["extra"]["avg_pos_rank"] == 1.0

    def test_second_page_continues_ranks(self):
        p = B.parse_nfldraftbuzz(_fixture("nfldraftbuzz_2027_p2.html"))
        assert [r["board_rank"] for r in p["rows"]] == list(range(13, 25))


class _Http404(Exception):
    def __init__(self):
        super().__init__("404")
        self.response = namedtuple("R", ["status_code"])(404)


class TestPagination:
    def test_drafttek_walks_pages_until_404(self, monkeypatch):
        monkeypatch.setitem(B.MIN_ROWS, "drafttek", 100)
        pages = {1: _fixture("drafttek_2027_p1.html"),
                 2: _fixture("drafttek_2027_p4.html")}
        asked = []

        def fetch(url):
            asked.append(url)
            page = int(url.rsplit("Page-", 1)[1].split(".")[0])
            if page not in pages:
                raise _Http404()
            return pages[page]

        p = B.snapshot_source("drafttek", fetch=fetch, pause=0)
        assert len(p["rows"]) == 300 and p["draft_year"] == 2027
        assert len(asked) == 3  # two good pages + the 404 that ends it
        assert str(B._upcoming_draft_year()) in asked[0]

    def test_drafttek_first_page_error_aborts(self, monkeypatch):
        monkeypatch.setitem(B.MIN_ROWS, "drafttek", 100)
        with pytest.raises(_Http404):
            B.snapshot_source("drafttek", fetch=lambda u: (_ for _ in ())
                              .throw(_Http404()), pause=0)

    def test_drafttek_mid_board_error_aborts_not_truncates(
            self, monkeypatch):
        monkeypatch.setitem(B.MIN_ROWS, "drafttek", 100)
        good = _fixture("drafttek_2027_p1.html")

        def fetch(url):
            if "Page-1" in url:
                return good
            raise ConnectionError("reset")

        with pytest.raises(ConnectionError):
            B.snapshot_source("drafttek", fetch=fetch, pause=0)

    def test_nfldraftbuzz_stops_when_pages_wrap(self, monkeypatch):
        monkeypatch.setitem(B.MIN_ROWS, "nfldraftbuzz", 10)
        pages = {1: _fixture("nfldraftbuzz_2027_p1.html"),
                 2: _fixture("nfldraftbuzz_2027_p2.html")}

        def fetch(url):
            page = int(url.split("/ALL/")[1].split("/")[0])
            return pages.get(page, pages[1])  # past the end: page 1 again

        p = B.snapshot_source("nfldraftbuzz", fetch=fetch, pause=0)
        assert len(p["rows"]) == 24
        assert p["rows"][-1]["board_rank"] == 24

    def test_nfldraftbuzz_bot_challenge_is_named(self, monkeypatch):
        monkeypatch.setitem(B.MIN_ROWS, "nfldraftbuzz", 10)
        challenge = ('<html><head><title>Just a moment...</title></head>'
                     '<body><script src="https://challenges.cloudflare.com'
                     '/x.js"></script></body></html>')
        with pytest.raises(B.BoardLayoutError, match="bot-challenge"):
            B.snapshot_source("nfldraftbuzz", fetch=lambda u: challenge,
                              pause=0)

    def test_run_fails_soft_per_source(self, monkeypatch):
        monkeypatch.setitem(B.MIN_ROWS, "drafttek", 100)
        monkeypatch.setitem(B.MIN_ROWS, "nfldraftbuzz", 10)
        pages = {1: _fixture("drafttek_2027_p1.html")}

        def fetch(url):
            if "nfldraftbuzz" in url:
                raise ConnectionError("blocked")
            page = int(url.rsplit("Page-", 1)[1].split(".")[0])
            if page not in pages:
                raise _Http404()
            return pages[page]

        saved = []
        res = B.run_board_snapshots(
            sources=["drafttek", "nfldraftbuzz"], fetch=fetch,
            save=lambda s, p: saved.append(s) or len(p["rows"]), pause=0)
        assert res["ok"]["drafttek"]["rows"] == 150
        assert "nfldraftbuzz" in res["failed"]
        assert saved == ["drafttek"]


def _market(source, parsed):
    return {r["player_key"]: {source: r} for r in parsed["rows"]}


class TestMatcher:
    def test_pfn_board_apostrophe_and_suffix(self):
        idx = MB._MarketIndex(_market(
            "pfn_board", B.parse_pfn_board(_fixture("pfn_board_2027.html"))))
        hit = idx.lookup({"name": "Trey'Dez Green", "school": "LSU",
                          "position": "TE"})
        assert hit["pfn_board"]["board_rank"] == 43
        # The board's "Ellis Robinson IV" keys like the bare name.
        hit = idx.lookup({"name": "Ellis Robinson", "school": "Georgia",
                          "position": "CB"})
        assert hit["pfn_board"]["board_rank"] == 10

    def test_drafttek_suffix(self):
        idx = MB._MarketIndex(_market(
            "drafttek", B.parse_drafttek(_fixture("drafttek_2027_p1.html"))))
        hit = idx.lookup({"name": "Leroy Harris", "school": "Kansas",
                          "position": "EDGE"})
        assert hit["drafttek"]["board_rank"] == 150

    def test_nfldraftbuzz_punctuation(self):
        parsed = B.parse_nfldraftbuzz(_fixture("nfldraftbuzz_2027_p2.html"))
        idx = MB._MarketIndex(_market("nfldraftbuzz", parsed))
        hit = idx.lookup({"name": "JayVion Cole", "school": "Arizona",
                          "position": "CB"})
        assert hit["nfldraftbuzz"]["board_rank"] == 22
        # Loose match: a different first name still finds T.J. Moore by
        # last name + school + position.
        hit = idx.lookup({"name": "Thomas Moore", "school": "Clemson",
                          "position": "WR"})
        assert hit["nfldraftbuzz"]["player_name"] == "T.J. Moore"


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
            # Production get_conn uses row_factory=dict_row, so rows
            # arrive as {column: value} dicts — the fake must too, or
            # latest_market's dict(rec) blows up on tuple rows.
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
    @pytest.mark.parametrize("source,fixture,expect_pick", [
        ("pfn_board", "pfn_board_2027.html", 2.0),       # mock ADP
        ("drafttek", "drafttek_2027_p1.html", 1.0),     # board rank
        ("nfldraftbuzz", "nfldraftbuzz_2027_p1.html", 2.0),  # avg rank
    ])
    def test_save_then_latest_market(self, fake_db, source, fixture,
                                     expect_pick):
        parser = B.PARSERS[source]
        n = B.save_snapshot(source, parser(_fixture(fixture)),
                            snapshot_date=date(2026, 12, 4))
        assert n > 0
        market = B.latest_market(2027)
        row = market["jeremiahsmith"][source]
        assert row["board_rank"] == 1 and row["position"] == "WR"
        assert MB.market_pick(market["jeremiahsmith"])["pick"] == expect_pick


class TestTwoDeepBoards:
    def _apply(self, market, monkeypatch):
        monkeypatch.setenv(MB.MARKET_BLEND_ENV, "1")
        pros = [{"player_id": "g", "name": "Ghost Guy", "position": "WR",
                 "school": "Nowhere"}]
        sc = [{"player_id": "g", "prospect_score": 80.0}]
        m = MB.apply_market(sc, pros, 2027, load_market=lambda y: market)
        return sc, m

    def test_deep_boards_are_both_designated(self):
        assert set(MB.DEEP_BOARD_SOURCES) == {"sticktothemodel", "drafttek"}

    def test_drafttek_alone_arms_below_board(self, monkeypatch):
        # Stick to the Model stale/absent, DraftTek fresh: a player no
        # board lists is still priced below the board.
        market = {"someone": {"drafttek": {"board_rank": 40,
                                           "player_name": "Someone"}}}
        sc, m = self._apply(market, monkeypatch)
        assert m["below_board"] == 1
        assert sc[0]["market_pick"] == MB.BELOW_BOARD_PICK

    def test_player_on_drafttek_only_is_covered(self, monkeypatch):
        market = {"ghostguy": {"drafttek": {
            "player_name": "Ghost Guy", "school": "Nowhere",
            "position": "WR", "board_rank": 300}}}
        sc, m = self._apply(market, monkeypatch)
        assert m["below_board"] == 0 and m["matched"] == 1
        assert sc[0]["market_pick"] == 300.0

    def test_player_on_neither_deep_board_is_below_board(
            self, monkeypatch):
        market = {
            "a": {"sticktothemodel": {"board_rank": 10,
                                      "player_name": "A"}},
            "b": {"drafttek": {"board_rank": 20, "player_name": "B"}}}
        sc, m = self._apply(market, monkeypatch)
        assert m["below_board"] == 1
        assert sc[0]["market_pick"] == MB.BELOW_BOARD_PICK

    def test_no_fresh_deep_board_no_penalty(self, monkeypatch):
        # Both deep boards stale (latest_market returns neither): a
        # shallow-board-only market never prices absence.
        market = {"someone": {"pfn_board": {"board_rank": 5,
                                            "player_name": "Someone"},
                              "nfldraftbuzz": {"avg_rank": 7.0,
                                               "player_name": "Someone"}}}
        sc, m = self._apply(market, monkeypatch)
        assert m["below_board"] == 0
        assert "market_pick" not in sc[0]
        assert sc[0]["prospect_score"] == 80.0
