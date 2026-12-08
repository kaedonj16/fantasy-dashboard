"""Film-to-notes pipe tests: a scout's charted film earns a
scouting-note bullet on the prospect profile only at real evidence
(25+ charted plays on the trait, the Film Room's own minimum) in an
extreme band, computed at serve time from the film tables through
the Film Room's own pooled grade math.

The film store is a dict-backed fake for dashboard_services.db
.get_conn in the shape of the other film suites (players keyed by
player_ref, shared games/plays, per-scout play marks), seeded
directly in the post-migration-080 shape. The archive detail test
runs rookie_api._archive_detail end to end over the same fake.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)
pytest.importorskip("flask")

import inspect
import re
from contextlib import contextmanager
from pathlib import Path

from dashboard_services import film_room as fr
from dashboard_services import rookie_api as ra


# ── Fake film store ─────────────────────────────────────────────────────────

class _Cursor:
    def __init__(self, store):
        self.store = store
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)

    def execute(self, sql, params=()):
        s = " ".join(sql.split())
        st = self.store
        self._rows = []
        if s.startswith("SELECT id FROM film_players WHERE player_ref"):
            player = next((p for p in st["players"].values()
                           if p["player_ref"] == params[0]), None)
            self._rows = [{"id": player["id"]}] if player else []
        elif s.startswith("SELECT id, film_player_id, charted_position, "
                          "opponent"):
            pids = set(params[0])
            self._rows = [dict(g) for g in st["games"].values()
                          if g["film_player_id"] in pids]
        elif s.startswith("SELECT id, game_id, play_number") \
                and "ANY" in s:
            gids = set(params[0])
            self._rows = [dict(p) for p in st["plays"].values()
                          if p["game_id"] in gids]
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
        elif "FROM prospect_class_archive" in s \
                and "player_name = %s" in s:
            # film_room._exact_match_map: (name, year, position)
            # triples batched into one WHERE.
            out = []
            for i in range(0, len(params) - 2, 3):
                name, year, pos = params[i], params[i + 1], params[i + 2]
                out.extend(
                    dict(r) for r in st["archive"]
                    if r["player_name"] == name
                    and r["draft_class_year"] == year
                    and r["position"] == pos)
            self._rows = out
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
    counter = {"n": 1000}

    def next_id():
        counter["n"] += 1
        return counter["n"]

    st = {
        "players": {}, "games": {}, "plays": {}, "play_marks": {},
        "completions": set(),
        "archive": [{"id": 7, "player_name": "Old Prospect",
                     "position": "WR", "school": "Old U",
                     "draft_class_year": 2020, "sleeper_id": None}],
        "next_id": next_id,
    }

    @contextmanager
    def fake_get_conn(*a, **k):
        yield _Conn(st)

    monkeypatch.setattr(fr, "get_conn", fake_get_conn)
    return st


def _chart(st, ref, position, grader, trait_marks, games=1):
    """Seed one scout's charting in the shared-structure shape:
    trait_marks {trait: [mark, ...]}, the plays spread across
    `games` shared games, the scout's marks layered per play."""
    player = st["players"].setdefault(
        ref, {"id": st["next_id"](), "player_ref": ref})
    pid = player["id"]
    n = max((len(v) for v in trait_marks.values()), default=0)
    per = (n + games - 1) // games if games else 0
    idx = 0
    for g in range(games):
        gid = st["next_id"]()
        st["games"][gid] = {
            "id": gid, "film_player_id": pid,
            "charted_position": position, "opponent": f"Opp {g}",
            "game_date": None, "film_source": "Broadcast",
            "added_by": grader, "updated_at": None}
        for j in range(per):
            if idx >= n:
                break
            play_id = st["next_id"]()
            st["plays"][play_id] = {
                "id": play_id, "game_id": gid, "play_number": j + 1,
                "down": 1, "distance": "10", "play_type": "Standard",
                "play_context": "Open field",
                "play_result": "", "added_by": grader}
            marks = {t: v[idx] for t, v in trait_marks.items()
                     if idx < len(v)}
            if marks:
                st["play_marks"][(play_id, grader)] = {
                    "marks": marks, "notes": ""}
            idx += 1


# Mark sets with exact pooled reads (25 plays unless noted):
#   sum 35 -> mean 1.40 -> 8.5 (the elite threshold itself)
#   sum 34 -> mean 1.36 -> 8.4 (just under it)
#   sum 40 -> mean 1.60 -> 9.0
#   sum 50 -> mean 2.00 -> 10.0
#   sum -13 -> mean -0.52 -> 3.7 (under the liability line)
#   sum -10 -> mean -0.40 -> 4.0 (the line itself: not under it)
ELITE_EDGE = [2] * 10 + [1] * 15
JUST_UNDER = [2] * 9 + [1] * 16
STRONG = [2] * 20 + [0] * 5
PERFECT = [2] * 25
LIABILITY = [-1] * 13 + [0] * 12
AT_LINE = [-1] * 10 + [0] * 15

RELEASE_S, RELEASE_W = ra._FILM_TRAIT_NOTES["Release"]
ROUTE_S = ra._FILM_TRAIT_NOTES["Route craft and separation"][0]
BLOCKING_W = ra._FILM_TRAIT_NOTES["Blocking"][1]


# ── Qualification ───────────────────────────────────────────────────────────

class TestQualification:
    def test_strength_fires_at_25_plays_and_threshold(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Release": ELITE_EDGE})
        d = {"key_reasons": "• Stored line."}
        ra._with_film_notes(d, "ROOKIE_2027_A")
        assert d["key_reasons"] == "• " + RELEASE_S + "\n• Stored line."

    def test_no_bullet_at_24_plays(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Release": [2] * 24})
        assert ra._film_note_bullets("ROOKIE_2027_A") == []

    def test_no_bullet_just_under_threshold(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Release": JUST_UNDER})
        assert ra._film_note_bullets("ROOKIE_2027_A") == []

    def test_weakness_fires_under_the_line(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Blocking": LIABILITY})
        assert ra._film_note_bullets("ROOKIE_2027_A") == [BLOCKING_W]

    def test_no_weakness_at_the_line_itself(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Blocking": AT_LINE})
        assert ra._film_note_bullets("ROOKIE_2027_A") == []

    def test_marks_pool_across_games(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Release": ELITE_EDGE}, games=2)
        assert ra._film_note_bullets("ROOKIE_2027_A") == [RELEASE_S]

    def test_pooled_grades_carry_each_scout_separately(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Release": PERFECT})
        _chart(store, "ROOKIE_2027_A", "WR", "grader",
               {"Release": AT_LINE})
        pooled = fr.pooled_grades_by_scout("ROOKIE_2027_A")
        by_grader = {g: {t["trait"]: t for t in payload["traits"]}
                     for (_pos, g), payload in pooled.items()}
        assert by_grader["kaedon"]["Release"]["grade"] == 10.0
        assert by_grader["grader"]["Release"]["grade"] == 4.0


class TestCrossScoutRules:
    def test_opposite_directions_suppress_the_trait(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Release": PERFECT})
        _chart(store, "ROOKIE_2027_A", "WR", "grader",
               {"Release": LIABILITY})
        assert ra._film_note_bullets("ROOKIE_2027_A") == []

    def test_same_direction_two_scouts_one_bullet(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Release": STRONG})
        _chart(store, "ROOKIE_2027_A", "WR", "grader",
               {"Release": ELITE_EDGE})
        assert ra._film_note_bullets("ROOKIE_2027_A") == [RELEASE_S]

    def test_cap_two_strongest_strength_clearest_weakness(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Release": STRONG,
                "Route craft and separation": PERFECT,
                "Blocking": LIABILITY})
        bullets = ra._film_note_bullets("ROOKIE_2027_A")
        assert bullets == [ROUTE_S, BLOCKING_W]

    def test_two_strengths_still_one_strength_slot(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Release": STRONG,
                "Route craft and separation": PERFECT})
        assert ra._film_note_bullets("ROOKIE_2027_A") == [ROUTE_S]


class TestUnchartedUnchanged:
    def test_no_film_row_byte_identical(self, store):
        d = {"key_reasons": "• One.\n• Two."}
        ra._with_film_notes(d, "ROOKIE_2027_NOBODY")
        assert d["key_reasons"] == "• One.\n• Two."

    def test_charted_nothing_qualifying_byte_identical(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Release": [2] * 24, "Blocking": [0] * 30})
        d = {"key_reasons": "• One.\n• Two."}
        ra._with_film_notes(d, "ROOKIE_2027_A")
        assert d["key_reasons"] == "• One.\n• Two."

    def test_no_notes_key_stays_absent(self, store):
        d = {}
        ra._with_film_notes(d, "ROOKIE_2027_NOBODY")
        assert "key_reasons" not in d

    def test_bullets_create_notes_when_none_stored(self, store):
        _chart(store, "ROOKIE_2027_A", "WR", "kaedon",
               {"Release": PERFECT})
        d = {}
        ra._with_film_notes(d, "ROOKIE_2027_A")
        assert d["key_reasons"] == "• " + RELEASE_S


# ── Wording lint (the notes voice rules) ────────────────────────────────────

class TestWordingLint:
    GRADE_WORD = re.compile(r"\bgrad\w*", re.IGNORECASE)
    MECHANISM = re.compile(
        r"\b(priced|pricing|docked|docking|blend\w*|points?)\b",
        re.IGNORECASE)

    def test_every_charted_trait_has_wording(self):
        for traits in fr.TRAITS.values():
            for trait in traits:
                assert trait in ra._FILM_TRAIT_NOTES, trait

    def test_all_bullets_pass_the_notes_lint(self):
        for trait, (strength, weakness) in ra._FILM_TRAIT_NOTES.items():
            for text in (strength, weakness):
                assert not self.GRADE_WORD.search(text), (trait, text)
                assert not self.MECHANISM.search(text), (trait, text)
                assert "—" not in text, (trait, text)
                assert not re.search(r"\d", text), (trait, text)


# ── Archive detail, end to end ──────────────────────────────────────────────

def _patch_archive(monkeypatch, rows):
    monkeypatch.setattr(ra, "_archive_store_rows",
                        lambda year=None: list(rows))
    monkeypatch.setattr(ra, "reference_population",
                        lambda pos, ref_rows=None: {
                            "values": {}, "drivers": {}, "n": 0})
    monkeypatch.setattr(ra, "_reference_rows", lambda pos: [])
    monkeypatch.setattr(ra, "_source_data_seasons", lambda pid: [])


def _archive_store_row(**over):
    row = {"player_name": "Old Prospect", "position": "WR",
           "draft_class_year": 2020, "school": "Old U",
           "actual_pick": 24, "prospect_score": 88.0,
           "production_score": 90.0, "efficiency_score": 85.0,
           "breakout_profile_score": 80.0, "competition_score": 70.0,
           "model_version": "3.27", "sleeper_id": None,
           "key_reasons": "• Stored archive line."}
    row.update(over)
    return row


class TestArchiveDetail:
    def test_archive_detail_carries_the_film_bullet(
            self, store, monkeypatch):
        _patch_archive(monkeypatch, [_archive_store_row()])
        _chart(store, "ARCHIVE_7", "WR", "kaedon",
               {"Release": PERFECT})
        pid = ra.archive_player_id(2020, "WR", "Old Prospect")
        detail = ra._archive_detail(pid)
        assert detail is not None
        assert detail["key_reasons"] == (
            "• " + RELEASE_S + "\n• Stored archive line.")

    def test_archive_detail_uncharted_byte_identical(
            self, store, monkeypatch):
        _patch_archive(monkeypatch, [_archive_store_row()])
        pid = ra.archive_player_id(2020, "WR", "Old Prospect")
        detail = ra._archive_detail(pid)
        assert detail is not None
        assert detail["key_reasons"] == "• Stored archive line."

    def test_resolve_archive_ref_exact_match_rule(self, store):
        assert fr.resolve_archive_player_ref(
            "Old Prospect", 2020, "WR") == "ARCHIVE_7"
        assert fr.resolve_archive_player_ref(
            "Old Prospect", 2021, "WR") is None
        assert fr.resolve_archive_player_ref(
            "Nobody", 2020, "WR") is None


# ── Call-site pins ──────────────────────────────────────────────────────────

class TestCallSites:
    def test_live_detail_route_attaches(self):
        src = inspect.getsource(ra.player_detail)
        assert "_with_film_notes(player_data, player_id)" in src

    def test_standard_modal_deferred_path_attaches(self):
        text = Path(ra.__file__).resolve().parent.parent.joinpath(
            "app.py").read_text()
        start = text.index("def _prospect_data_for_player")
        end = text.index("def api_player_details", start)
        assert ("_with_film_notes(prospect_data, "
                "found_row.get(\"player_id\"))") in text[start:end]
