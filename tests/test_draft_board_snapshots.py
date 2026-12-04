"""Tests for the weekly draft big-board snapshots: parsers on
synthetic pages shaped like each source, the layout-change floor,
de-duplication, and the run loop's keep-going behaviour."""

import pytest

pytest.importorskip("bs4")

from data_building.rookie_pipeline import draft_board_snapshots as B  # noqa: E402


def _stm_page(n=3, year=2027):
    tiers = ["Generational", "Second round", "Undrafted"]
    rows = []
    for i in range(1, n + 1):
        tier = tiers[(i - 1) % 3]
        rows.append(
            f'<tr data-rank="{i}" data-pos="{"WR" if i % 2 else "S"}" '
            f'data-ht="74" data-wt="200" data-model="88.0" data-start="50">'
            f'<td class="cmp"></td><td class="rk col-rank">{i}</td>'
            f'<td class="nm"><a href="/player/p{i}">Player {chr(64 + i)} Jr.</a></td>'
            f'<td>WR</td><td>School {i}</td><td>88.0</td>'
            f'<td class="col-tier"><span class="tier">{tier}</span></td></tr>')
    return (f"<html><head><title>{year} NFL Draft Big Board | {n} Prospects"
            f"</title></head><body><table><thead><tr><th>Rank</th></tr>"
            f"</thead><tbody>{''.join(rows)}</tbody></table></body></html>")


def _pfn_page(n=3):
    heads = ["# Rank", "Player", "Pos Position", "Avg", "PFN", "CBS",
             "ESPN", "Foster", "Athletic", "The Ringer", "Yahoo",
             "Mock ADP", "Spread", "Details"]
    body = []
    for i in range(1, n + 1):
        cells = [str(i),
                 f'<a href="/p{i}">Guy {chr(64 + i)}</a><span class="max-sm:hidden">'
                 f'Uni {i}</span>',
                 "SAF2" if i == 2 else "RB1", f"{i + 0.5}", str(i),
                 "Not ranked", str(i + 1), str(i), "Not ranked",
                 str(i), str(i), "Not ranked" if i == 3 else f"{i * 2.0}",
                 "1", ""]
        body.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells)
                    + "</tr>")
    th = "".join(f"<th>{h}</th>" for h in heads)
    return ("<html><head><title>Industry Consensus Big Board - 2027 NFL "
            "Draft Rankings</title></head><body><table><thead><tr>"
            f"{th}</tr></thead><tbody>{''.join(body)}</tbody></table>"
            "</body></html>")


class TestParsers:
    def test_stm_fields(self):
        p = B.parse_sticktothemodel(_stm_page())
        assert p["draft_year"] == 2027
        r1, r2, r3 = p["rows"]
        assert (r1["board_rank"], r1["player_name"], r1["position"],
                r1["school"]) == (1, "Player A Jr.", "WR", "School 1")
        assert r1["player_key"] == "playera"
        assert r1["proj_round"] == 1
        assert r2["proj_round"] == 2 and r2["position"] == "S"
        assert r3["proj_round"] is None
        assert r1["extra"]["tier"] == "Generational"

    def test_pfn_fields(self):
        p = B.parse_pfn_consensus(_pfn_page())
        assert p["draft_year"] == 2027
        r1, r2, r3 = p["rows"]
        assert r1["avg_rank"] == 1.5 and r1["mock_adp"] == 2.0
        assert r1["school"] == "Uni 1"
        # "Not ranked" outlets are absent, not zero.
        assert r1["n_sources"] == 5
        assert "CBS" not in r1["extra"]["outlet_ranks"]
        assert r2["position"] == "S"  # SAF2 -> S
        assert r3["mock_adp"] is None

    def test_pfn_missing_table_is_empty(self):
        p = B.parse_pfn_consensus("<html><title>2027 NFL Draft</title></html>")
        assert p["rows"] == []


class TestSnapshot:
    def test_floor_catches_layout_change(self):
        with pytest.raises(B.BoardLayoutError):
            B.snapshot_source("sticktothemodel", html=_stm_page(5))

    def test_dedupe_keeps_best_rank(self, monkeypatch):
        monkeypatch.setitem(B.MIN_ROWS, "sticktothemodel", 1)
        page = _stm_page(3).replace("Player C Jr.", "Player A")
        p = B.snapshot_source("sticktothemodel", html=page)
        keys = [r["player_key"] for r in p["rows"]]
        assert keys.count("playera") == 1
        assert p["rows"][0]["board_rank"] == 1

    def test_run_keeps_going_when_one_source_fails(self, monkeypatch):
        monkeypatch.setitem(B.MIN_ROWS, "sticktothemodel", 1)
        monkeypatch.setitem(B.MIN_ROWS, "pfn_consensus", 1)

        def fetch(url):
            if "sticktothemodel" in url:
                raise OSError("down")
            return _pfn_page()

        saved = []
        res = B.run_board_snapshots(
            fetch=fetch, save=lambda s, p: saved.append(s) or len(p["rows"]),
            pause=0)
        assert "sticktothemodel" in res["failed"]
        assert res["ok"]["pfn_consensus"]["rows"] == 3
        assert res["ok"]["pfn_consensus"]["skill_rows"] == 2
        assert saved == ["pfn_consensus"]


def test_implied_pick_prefers_mock_adp():
    assert B.implied_pick({"mock_adp": 12.5, "board_rank": 20}) == 12.5
    assert B.implied_pick({"mock_adp": None, "board_rank": 20}) == 20.0


# ─────────────────────────────────────────────────────────────────────
# latest_market against the REAL load path (regression, 2026-12-03)
#
# The backtest audit found latest_market zipping cur.description
# column names against rows from get_conn, which connects with
# row_factory=dict_row: iterating a dict yields its keys, so every
# row became {colname: colname} and the whole market collapsed to one
# bogus 'player_key' entry — a shipped-path scoring run blended 0 of
# 143 players while every unit test injected a fake loader. The fake
# connection below reproduces the production row shape faithfully:
# fetchall() returns a list of plain dicts (dict_row), and rows are
# written through the production save_snapshot path.
# ─────────────────────────────────────────────────────────────────────

from contextlib import contextmanager  # noqa: E402
from datetime import date, timedelta  # noqa: E402


class _Col:
    def __init__(self, name):
        self.name = name


_SELECT_COLS = ["source", "player_key", "player_name", "position",
                "school", "board_rank", "proj_round", "avg_rank",
                "mock_adp", "n_sources", "snapshot_date"]


class _FakeCursor:
    def __init__(self, store):
        self._store = store
        self.description = None
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        s = " ".join(sql.split()).upper()
        if s.startswith(("CREATE TABLE", "CREATE INDEX")):
            return
        if s.startswith("INSERT INTO PROSPECT_BOARD_SNAPSHOTS"):
            (source, d, year, key, name, pos, school, rank, rnd, avg,
             adp, n, _extra) = params
            self._store[(source, d, key)] = {
                "source": source, "snapshot_date": d, "draft_year": year,
                "player_key": key, "player_name": name, "position": pos,
                "school": school, "board_rank": rank, "proj_round": rnd,
                "avg_rank": avg, "mock_adp": adp, "n_sources": n}
            return
        if "FROM PROSPECT_BOARD_SNAPSHOTS" in s:
            year, positions, unassigned, max_age, _un2 = params
            cutoff = date.today() - timedelta(days=int(max_age))

            def _unassigned(row):
                pos = row["position"]
                return pos is None or pos.upper() in unassigned

            best = {}
            for row in self._store.values():
                if row["draft_year"] != year:
                    continue
                if row["position"] is not None \
                        and row["position"] not in positions \
                        and not _unassigned(row):
                    continue
                if row["snapshot_date"] < cutoff:
                    continue
                k = (row["source"], row["player_key"])
                cur = best.get(k)
                # DISTINCT ON ... classified beats unassigned, then
                # freshest wins (the production ORDER BY).
                if cur is None or (
                        (_unassigned(cur) and not _unassigned(row))
                        or (_unassigned(cur) == _unassigned(row)
                            and row["snapshot_date"]
                            > cur["snapshot_date"])):
                    best[k] = row
            self.description = [_Col(c) for c in _SELECT_COLS]
            # dict_row shape: a list of {column: value} dicts.
            self._rows = [{c: r[c] for c in _SELECT_COLS}
                          for r in best.values()]
            return
        raise AssertionError(f"unexpected SQL in fake DB: {s[:60]}")

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, store):
        self._store = store

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def cursor(self):
        return _FakeCursor(self._store)

    def commit(self):
        pass


@pytest.fixture
def board_db(monkeypatch):
    store = {}

    @contextmanager
    def fake_get_conn(*a, **k):
        yield _FakeConn(store)

    monkeypatch.setattr("dashboard_services.db.get_conn", fake_get_conn)
    return store


def _row(key, name, pos, rank, adp=None, avg=None, school="Ohio State"):
    return {"player_key": key, "player_name": name, "position": pos,
            "school": school, "board_rank": rank, "proj_round": None,
            "avg_rank": avg, "mock_adp": adp, "n_sources": None,
            "extra": {}}


def _save(source, rows, when, year=2027):
    return B.save_snapshot(source, {"draft_year": year, "rows": rows},
                           snapshot_date=when)


class TestLatestMarketRealLoadPath:
    def test_reads_dict_rows_not_column_names(self, board_db):
        _save("sticktothemodel",
              [_row("jeremiahsmith", "Jeremiah Smith", "WR", 3),
               _row("archmanning", "Arch Manning", "QB", 12)],
              date.today())
        _save("pfn_consensus",
              [_row("jeremiahsmith", "Jeremiah Smith", "WR", 1,
                    adp=2.0, avg=1.5)],
              date.today())
        market = B.latest_market(2027)
        # The defect collapsed this to {"player_key": {...}}.
        assert "player_key" not in market
        assert set(market) == {"jeremiahsmith", "archmanning"}
        stm = market["jeremiahsmith"]["sticktothemodel"]
        assert stm["board_rank"] == 3 and stm["player_name"] == "Jeremiah Smith"
        pfn = market["jeremiahsmith"]["pfn_consensus"]
        assert pfn["mock_adp"] == 2.0 and pfn["avg_rank"] == 1.5
        assert market["archmanning"]["sticktothemodel"]["board_rank"] == 12

    def test_freshest_wins_and_stale_is_dropped(self, board_db):
        today = date.today()
        _save("sticktothemodel",
              [_row("jeremiahsmith", "Jeremiah Smith", "WR", 9)],
              today - timedelta(days=10))
        _save("sticktothemodel",
              [_row("jeremiahsmith", "Jeremiah Smith", "WR", 3)],
              today)
        _save("sticktothemodel",
              [_row("oldprospect", "Old Prospect", "RB", 40)],
              today - timedelta(days=30))
        market = B.latest_market(2027)
        assert market["jeremiahsmith"]["sticktothemodel"]["board_rank"] == 3
        assert "oldprospect" not in market

    def test_shipped_path_blends_through_real_loader(self, board_db,
                                                      monkeypatch):
        from data_building.rookie_pipeline import market_blend as MB
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        _save("sticktothemodel",
              [_row("jeremiahsmith", "Jeremiah Smith", "WR", 3)],
              date.today())
        _save("pfn_consensus",
              [_row("jeremiahsmith", "Jeremiah Smith", "WR", 1,
                    adp=2.0, avg=1.5)],
              date.today())
        prospects = [
            {"player_id": "a", "name": "Jeremiah Smith",
             "position": "WR", "school": "Ohio State"},
            {"player_id": "b", "name": "Nobody Listed",
             "position": "RB", "school": "Nowhere"}]
        scores = [{"player_id": "a", "prospect_score": 90.0},
                  {"player_id": "b", "prospect_score": 70.0}]
        # No load_market argument: apply_market must pull the real
        # latest_market, which reads the rows just written.
        m = MB.apply_market(scores, prospects, 2027)
        assert m["error"] is None and m["matched"] == 1
        assert m["blended"] == 2 and m["below_board"] == 1
        assert scores[0]["market_pick"] == pytest.approx(2.4, abs=0.1)
        assert scores[0]["prospect_score"] != 90.0
        assert scores[1]["market_pick"] == MB.BELOW_BOARD_PICK

    def test_unassigned_position_rows_are_admitted(self, board_db):
        # The 2026-12-04 census defect: Stick to the Model lists
        # real skill prospects in its unclassified tail with the
        # literal position "NA"; the skill filter dropped the rows
        # before the matcher ran and the players priced at 262.
        _save("sticktothemodel",
              [_row("beaubrungard", "Beau Brungard", "NA", 560,
                    school="NA")],
              date.today())
        market = B.latest_market(2027)
        row = market["beaubrungard"]["sticktothemodel"]
        assert row["board_rank"] == 560 and row["position"] == "NA"

    def test_classified_row_beats_unassigned_any_date(self, board_db):
        today = date.today()
        # Fresher unassigned must not displace an older classified
        # read of the same player (the read that matched before the
        # tail was admitted).
        _save("sticktothemodel",
              [_row("eligillman", "Eli Gillman", "RB", 510,
                    school="Montana")],
              today - timedelta(days=3))
        _save("sticktothemodel",
              [_row("eligillman", "Eli Gillman", "NA", 562,
                    school="NA")],
              today)
        market = B.latest_market(2027)
        row = market["eligillman"]["sticktothemodel"]
        assert row["board_rank"] == 510 and row["position"] == "RB"
        # Reverse: a fresher classified read displaces an older
        # unassigned one.
        _save("sticktothemodel",
              [_row("beaubrungard", "Beau Brungard", "NA", 560,
                    school="NA")],
              today - timedelta(days=3))
        _save("sticktothemodel",
              [_row("beaubrungard", "Beau Brungard", "QB", 400,
                    school="Youngstown State")],
              today)
        market = B.latest_market(2027)
        row = market["beaubrungard"]["sticktothemodel"]
        assert row["board_rank"] == 400 and row["position"] == "QB"

    def test_unassigned_row_blends_end_to_end(self, board_db,
                                              monkeypatch):
        from data_building.rookie_pipeline import market_blend as MB
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        _save("sticktothemodel",
              [_row("beaubrungard", "Beau Brungard", "NA", 560,
                    school="NA")],
              date.today())
        prospects = [{"player_id": "a", "name": "Beau Brungard",
                      "position": "QB", "school": "Youngstown State"}]
        scores = [{"player_id": "a", "prospect_score": 70.0}]
        m = MB.apply_market(scores, prospects, 2027)
        assert m["error"] is None and m["matched"] == 1
        assert scores[0]["market_pick"] == 560.0


def test_cron_registers_the_step():
    import ast
    src = open("cron_daily.py").read()
    tree = ast.parse(src)
    steps = next(n.value for n in ast.walk(tree)
                 if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "CRON_STEPS")
    assert "prospect_board_snapshots" in ast.literal_eval(steps)
    assert '"prospect_board_snapshots", timeout=600' in src
