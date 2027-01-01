"""Stage 5b: the PFN draft-declarations returner sweep.

Built from the 2027-01-01 manual cleanup, where 27 PFN-confirmed
returners were moved out of the 2027 pool into the 2028 class by
hand. The stage fetches Pro Football Network's declarations
tracker, matches Returning entries to stored prospects on
name + position + documented school, advances a matched prospect
one class, deletes his old-class rankings rows, and renumbers the
board with the model's restamp convention.

The stage is fail-closed: a fetch failure, a page-shape change, a
wrong-cycle page, zero parsed Returning entries, an ambiguous
match, a status conflict, or a matched share over the sanity cap
all change nothing. These tests pin each of those behaviors plus
the parser against a saved fixture of the real page.

Synthetic data only; the DB is an in-memory fake mirroring the
psycopg dict-row cursor API.
"""

import os
import sys
from datetime import date

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data_building"))

from data_building.rookie_pipeline.declarations import (  # noqa: E402
    DeclarationsParseError,
    apply_returner_moves,
    match_returners,
    parse_declarations,
    run_declarations_stage,
)

FIXTURE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "fixtures", "pfn_declarations_2027.html")

TODAY = date(2027, 1, 1)  # upcoming class on this date is 2027


def _fixture_html():
    with open(FIXTURE, encoding="utf-8") as f:
        return f.read()


def _page(entries, year=2027):
    """Minimal synthetic tracker page with the real table shape.
    entries: (name, status, position, school) tuples."""
    rows = "".join(
        "<tr><td><span>{}</span></td><td>{}</td><td>{}</td>"
        "<td>{}</td><td>Jr.</td></tr>".format(n, s, p, sc)
        for n, s, p, sc in entries)
    return (
        "<!DOCTYPE html><html><head><title>{} NFL Draft Declarations "
        "Tracker: Who Has Declared | PFN</title></head><body>"
        "<table><tr><th>Player</th><th>Status</th><th>Pos Position</th>"
        "<th>School</th><th>Class</th></tr>{}</table>"
        "</body></html>").format(year, rows)


def _prospect(pid, name, position, school, year=2027, transfer_history=None):
    return {
        "player_id": pid, "name": name, "position": position,
        "school": school, "draft_class_year": year,
        "transfer_history": transfer_history,
    }


# ── Parser ───────────────────────────────────────────────────────────

class TestParseRealPage:
    def test_counts_match_the_live_page(self):
        parsed = parse_declarations(_fixture_html())
        assert parsed["draft_year"] == 2027
        assert len(parsed["declared"]) == 122
        assert len(parsed["returning"]) == 472
        assert len(parsed["all_star"]) == 7

    def test_entries_carry_name_position_school(self):
        parsed = parse_declarations(_fixture_html())
        amare = [e for e in parsed["returning"]
                 if e["name"] == "Amare Thomas"]
        assert amare == [{"name": "Amare Thomas", "position": "WR",
                          "school": "Houston"}]
        assert all(e["name"] and e["position"] and e["school"]
                   for e in parsed["returning"])

    def test_linked_and_unlinked_name_cells_both_parse(self):
        # Cody Sigler's name cell is a profile link; Ben Cooper's is
        # a bare span. Both must land in their status lists.
        parsed = parse_declarations(_fixture_html())
        assert any(e["name"] == "Cody Sigler"
                   for e in parsed["declared"])
        assert any(e["name"] == "Ben Cooper"
                   for e in parsed["returning"])


class TestParseFailClosed:
    def test_no_table_raises(self):
        with pytest.raises(DeclarationsParseError):
            parse_declarations(
                "<html><head><title>2027 NFL Draft X</title></head>"
                "<body><p>nothing here</p></body></html>")

    def test_no_year_in_title_raises(self):
        with pytest.raises(DeclarationsParseError):
            parse_declarations(
                "<html><head><title>Declarations Tracker</title></head>"
                "<body><table><tr><th>Player</th><th>Status</th></tr>"
                "</table></body></html>")

    def test_empty_input_raises(self):
        with pytest.raises(DeclarationsParseError):
            parse_declarations("")


# ── Matcher ──────────────────────────────────────────────────────────

def _parsed(returning=(), declared=(), all_star=()):
    return {"declared": list(declared), "returning": list(returning),
            "all_star": list(all_star)}


def _entry(name, position, school, status="Returning"):
    return {"name": name, "position": position, "school": school}


class TestMatcher:
    def test_exact_match(self):
        pool = [_prospect("P1", "Cole Tabb", "RB", "Cincinnati")]
        moves, amb, conf = match_returners(pool, _parsed(
            returning=[_entry("Cole Tabb", "RB", "Cincinnati")]))
        assert [p["player_id"] for p in moves] == ["P1"]
        assert amb == [] and conf == []

    def test_generational_suffix_variant_matches(self):
        pool = [_prospect("P1", "Bryant Wesco", "WR", "Clemson")]
        moves, _, _ = match_returners(pool, _parsed(
            returning=[_entry("Bryant Wesco Jr.", "WR", "Clemson")]))
        assert [p["player_id"] for p in moves] == ["P1"]

    def test_school_name_variant_is_bridged(self):
        # PFN spells it out; the store carries the acronym. The
        # codebase's _team_key alias map bridges the two.
        pool = [_prospect("P1", "Test Player", "QB", "LSU")]
        moves, _, _ = match_returners(pool, _parsed(
            returning=[_entry("Test Player", "QB", "Louisiana State")]))
        assert [p["player_id"] for p in moves] == ["P1"]

    def test_transfer_history_school_matches(self):
        # A portal returner: PFN lists the school he is documented
        # at in transfer_history, not his listed school.
        pool = [_prospect("P1", "Portal Back", "RB", "Texas",
                          transfer_history=["SMU"])]
        moves, _, _ = match_returners(pool, _parsed(
            returning=[_entry("Portal Back", "RB", "SMU")]))
        assert [p["player_id"] for p in moves] == ["P1"]

    def test_same_name_two_schools_matches_only_the_right_one(self):
        pool = [
            _prospect("P1", "Alex Smith", "QB", "Utah"),
            _prospect("P2", "Alex Smith", "QB", "Texas"),
        ]
        moves, amb, _ = match_returners(pool, _parsed(
            returning=[_entry("Alex Smith", "QB", "Texas")]))
        assert [p["player_id"] for p in moves] == ["P2"]
        assert amb == []

    def test_duplicate_profiles_are_ambiguous_and_skipped(self):
        # The store carries known duplicate profiles; a Returning
        # entry that matches two stored rows is never guessed.
        pool = [
            _prospect("P1", "Jaxon Potter", "WR", "Murray State"),
            _prospect("P2", "Jaxon Potter", "WR", "Murray State"),
        ]
        moves, amb, _ = match_returners(pool, _parsed(
            returning=[_entry("Jaxon Potter", "WR", "Murray State")]))
        assert moves == []
        assert len(amb) == 1 and "Jaxon Potter" in amb[0]

    def test_position_mismatch_never_matches(self):
        pool = [_prospect("P1", "Two Way", "WR", "Clemson")]
        moves, _, _ = match_returners(pool, _parsed(
            returning=[_entry("Two Way", "CB", "Clemson")]))
        assert moves == []

    def test_school_mismatch_never_matches(self):
        pool = [_prospect("P1", "Cole Tabb", "RB", "Cincinnati")]
        moves, _, _ = match_returners(pool, _parsed(
            returning=[_entry("Cole Tabb", "RB", "Ohio State")]))
        assert moves == []

    def test_status_conflict_is_skipped(self):
        pool = [_prospect("P1", "Cole Tabb", "RB", "Cincinnati")]
        moves, _, conf = match_returners(pool, _parsed(
            returning=[_entry("Cole Tabb", "RB", "Cincinnati")],
            declared=[_entry("Cole Tabb", "RB", "Cincinnati",
                             status="Declared")]))
        assert moves == []
        assert len(conf) == 1 and "Cole Tabb" in conf[0]


# ── Fake DB ──────────────────────────────────────────────────────────

class _FakeCursor:
    """In-memory stand-in for the psycopg dict-row cursor, covering
    exactly the statements the stage issues."""

    def __init__(self, store):
        self._store = store
        self._rows = []
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        flat = " ".join(str(sql).split()).upper()
        store = self._store
        if flat.startswith("SELECT PLAYER_ID, NAME, POSITION, SCHOOL"):
            (year,) = params
            self._rows = [dict(p) for p in store["prospects"].values()
                          if p["draft_class_year"] == year]
            self.rowcount = len(self._rows)
        elif flat.startswith("UPDATE ROOKIE_PROSPECTS"):
            new_year, old_year, ids = params
            self.rowcount = 0
            for pid in ids:
                p = store["prospects"].get(pid)
                if p and p["draft_class_year"] == old_year:
                    p["draft_class_year"] = new_year
                    self.rowcount += 1
        elif flat.startswith("DELETE FROM ROOKIE_RANKINGS"):
            year, ids = params
            before = len(store["rankings"])
            store["rankings"] = [
                r for r in store["rankings"]
                if not (r["draft_class_year"] == year
                        and r["player_id"] in ids)]
            self.rowcount = before - len(store["rankings"])
        elif "FROM ROOKIE_RANKINGS R" in flat:
            (year,) = params
            self._rows = [
                {"player_id": r["player_id"],
                 "position": store["prospects"][r["player_id"]]["position"],
                 "prospect_score": r["prospect_score"],
                 "overall_rank": r["overall_rank"]}
                for r in store["rankings"]
                if r["draft_class_year"] == year]
            self.rowcount = len(self._rows)
        else:
            raise AssertionError(f"unexpected SQL: {flat[:80]}")

    def executemany(self, sql, seq):
        flat = " ".join(str(sql).split()).upper()
        assert flat.startswith("UPDATE ROOKIE_RANKINGS")
        self.rowcount = 0
        by_key = {(r["draft_class_year"], r["player_id"]): r
                  for r in self._store["rankings"]}
        for overall, pos_rank, year, pid in seq:
            row = by_key.get((year, pid))
            if row is not None:
                row["overall_rank"] = overall
                row["position_rank"] = pos_rank
                self.rowcount += 1

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, store):
        self._store = store

    def cursor(self):
        return _FakeCursor(self._store)


def _store_with_pool(n=10, returner_idx=0):
    """A pool of n prospects, each with a rankings row; distinct
    grades so the restamp order is fully determined."""
    prospects = {}
    rankings = []
    positions = ["QB", "RB", "WR", "TE"]
    for i in range(n):
        pid = f"P{i + 1}"
        prospects[pid] = _prospect(
            pid, f"Player {i + 1}", positions[i % 4], f"School {i + 1}")
        rankings.append({
            "player_id": pid, "draft_class_year": 2027,
            "prospect_score": 90.0 - i, "overall_rank": i + 1,
            "position_rank": 0})
    # position ranks consistent with the grade order
    counters = {}
    for r in rankings:
        pos = prospects[r["player_id"]]["position"]
        counters[pos] = counters.get(pos, 0) + 1
        r["position_rank"] = counters[pos]
    return {"prospects": prospects, "rankings": rankings}


# ── Stage: fail-closed paths ─────────────────────────────────────────

class TestStageFailClosed:
    def test_fetch_error_changes_nothing(self):
        store = _store_with_pool()
        before = {pid: p["draft_class_year"]
                  for pid, p in store["prospects"].items()}

        def boom(url):
            raise ConnectionError("no route")

        out = run_declarations_stage(
            2027, _FakeConn(store), fetch=boom, today=TODAY)
        assert out["status"] == "skipped"
        assert out["moved"] == 0
        assert {pid: p["draft_class_year"]
                for pid, p in store["prospects"].items()} == before
        assert len(store["rankings"]) == 10

    def test_garbage_page_changes_nothing(self):
        store = _store_with_pool()
        out = run_declarations_stage(
            2027, _FakeConn(store),
            fetch=lambda url: "<html><body>oops</body></html>",
            today=TODAY)
        assert out["status"] == "skipped"
        assert out["moved"] == 0
        assert len(store["rankings"]) == 10

    def test_zero_returning_aborts(self):
        store = _store_with_pool()
        html = _page([("Player 1", "Declared", "QB", "School 1")])
        out = run_declarations_stage(
            2027, _FakeConn(store), fetch=lambda url: html, today=TODAY)
        assert out["status"] == "aborted"
        assert out["moved"] == 0
        assert all(p["draft_class_year"] == 2027
                   for p in store["prospects"].values())

    def test_wrong_cycle_page_aborts(self):
        store = _store_with_pool()
        html = _page([("Player 1", "Returning", "QB", "School 1")],
                     year=2028)
        out = run_declarations_stage(
            2027, _FakeConn(store), fetch=lambda url: html, today=TODAY)
        assert out["status"] == "aborted"
        assert out["moved"] == 0

    def test_over_cap_aborts(self):
        # 3 of a 10-man pool "returning" is 30% — over the 20% cap,
        # the signature of a misparsed page.
        store = _store_with_pool(n=10)
        entries = [(f"Player {i}", "Returning",
                    store["prospects"][f"P{i}"]["position"],
                    f"School {i}") for i in (1, 2, 3)]
        out = run_declarations_stage(
            2027, _FakeConn(store),
            fetch=lambda url: _page(entries), today=TODAY)
        assert out["status"] == "aborted"
        assert out["matched"] == 3
        assert out["moved"] == 0
        assert all(p["draft_class_year"] == 2027
                   for p in store["prospects"].values())
        assert len(store["rankings"]) == 10

    def test_draft_complete_skips(self):
        store = _store_with_pool()
        out = run_declarations_stage(
            2027, _FakeConn(store), draft_complete=True,
            fetch=lambda url: _fixture_html(), today=TODAY)
        assert out["status"] == "skipped"
        assert out["moved"] == 0

    def test_not_upcoming_class_skips(self):
        store = _store_with_pool()
        out = run_declarations_stage(
            2026, _FakeConn(store),
            fetch=lambda url: _fixture_html(), today=TODAY)
        assert out["status"] == "skipped"
        assert out["moved"] == 0

    def test_kill_switch_skips(self, monkeypatch):
        monkeypatch.setenv("PROSPECT_DECLARATIONS_SWEEP", "0")
        store = _store_with_pool()
        out = run_declarations_stage(
            2027, _FakeConn(store),
            fetch=lambda url: _fixture_html(), today=TODAY)
        assert out["status"] == "skipped"
        assert "disabled" in out["reason"]


# ── Stage: the move itself ───────────────────────────────────────────

class TestStageMove:
    def _run_one_returner(self, store):
        p1 = store["prospects"]["P1"]
        html = _page([(p1["name"], "Returning", p1["position"],
                       p1["school"])])
        return run_declarations_stage(
            2027, _FakeConn(store), fetch=lambda url: html, today=TODAY)

    def test_move_deletes_rankings_and_renumbers(self):
        store = _store_with_pool(n=10)
        out = self._run_one_returner(store)
        assert out["status"] == "ok"
        assert out["matched"] == 1 and out["moved"] == 1

        # The returner advanced a class; everyone else stayed.
        assert store["prospects"]["P1"]["draft_class_year"] == 2028
        assert all(p["draft_class_year"] == 2027
                   for pid, p in store["prospects"].items()
                   if pid != "P1")

        # His 2027 rankings row is gone; the board renumbered to a
        # gapless 1..9 in stored-grade order, position ranks too.
        rows = [r for r in store["rankings"]
                if r["draft_class_year"] == 2027]
        assert len(rows) == 9
        assert all(r["player_id"] != "P1" for r in rows)
        by_rank = sorted(rows, key=lambda r: r["overall_rank"])
        assert [r["overall_rank"] for r in by_rank] == list(range(1, 10))
        assert [r["prospect_score"] for r in by_rank] == sorted(
            (r["prospect_score"] for r in rows), reverse=True)
        for pos in ("QB", "RB", "WR", "TE"):
            prs = sorted(r["position_rank"] for r in rows
                         if store["prospects"][r["player_id"]]["position"]
                         == pos)
            assert prs == list(range(1, len(prs) + 1))

    def test_second_run_is_a_noop(self):
        store = _store_with_pool(n=10)
        first = self._run_one_returner(store)
        assert first["moved"] == 1
        snapshot = {pid: p["draft_class_year"]
                    for pid, p in store["prospects"].items()}
        ranks_snapshot = sorted(
            (r["player_id"], r["overall_rank"], r["position_rank"])
            for r in store["rankings"])
        second = self._run_one_returner(store)
        assert second["status"] == "ok"
        assert second["matched"] == 0 and second["moved"] == 0
        assert {pid: p["draft_class_year"]
                for pid, p in store["prospects"].items()} == snapshot
        assert sorted(
            (r["player_id"], r["overall_rank"], r["position_rank"])
            for r in store["rankings"]) == ranks_snapshot

    def test_already_moved_players_are_not_rescanned(self):
        # The 27 moved by hand on 2027-01-01 sit in the 2028 class;
        # the stage scans only the upcoming class, so even with the
        # real page naming one of them Returning (Cole Tabb, RB2 on
        # the morning of the manual sweep), nothing happens.
        store = _store_with_pool(n=10)
        tabb = store["prospects"]["P1"]
        tabb.update({"name": "Cole Tabb", "position": "RB",
                     "school": "Cincinnati",
                     "draft_class_year": 2028})
        out = run_declarations_stage(
            2027, _FakeConn(store),
            fetch=lambda url: _fixture_html(), today=TODAY)
        assert out["matched"] == 0 and out["moved"] == 0
        assert store["prospects"]["P1"]["draft_class_year"] == 2028

    def test_apply_with_no_moves_touches_nothing(self):
        store = _store_with_pool(n=5)
        assert apply_returner_moves(_FakeConn(store), 2027, []) == 0
        assert len(store["rankings"]) == 5
