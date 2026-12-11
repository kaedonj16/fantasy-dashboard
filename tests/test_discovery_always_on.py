"""Always-on CFBD discovery (2026-12-11 fix).

Covers the three defects that hid Jackson Harris (WR, LSU 2026,
57/871/9, zero prospect rows) from the prospect intake:

1. Discovery ran only when Sportradar returned nothing — now the
   pipeline merges it into every intake (Stage 1a), additively.
2. The scan stopped at the top 30 per category; Harris was the
   #46 receiver. It now scans the top 50, and the additions cap is
   per category instead of one global cap the passing scan could
   exhaust before the receiving scan ran.
3. Eligibility trusted the CFBD roster class year, which reads 1
   for proven seniors who changed schools (Harris, and even for
   non-transfer Jadan Baugh in the real 2026 payload). A recorded
   stat line two-plus seasons back is now equal proof.

Fixture shapes mirror the real cached payloads (category-split
season stats + combined prior-season stats + the roster payload).
"""
import copy

import pytest

import data_building.rookie_pipeline.ingestion as ing


def _receiving_rows():
    """50 WR YDS rows with Jackson Harris at rank 46 — past the old
    top-30 scan width, inside the new top-50."""
    rows = []

    def add(name, stat, team="Kansas", position="WR"):
        rows.append({"player": name, "position": position, "team": team,
                     "statType": "YDS", "stat": stat})

    add("Victor Veteran", 1500, "Ohio State")
    add("Freddy Freshman", 1400, "Alabama")
    add("KC Concepcion", 1350, "Texas A&M")
    add("Filler Receiver 01", 1340)
    add("Sam Sophomore", 1300, "Georgia")
    add("Filler Receiver 02", 1290)
    add("Filler Receiver 03", 1280)
    add("Jimmy Junior", 1200)
    stat = 1190
    for i in range(4, 41):
        add(f"Filler Receiver {i:02d}", stat)
        stat -= 10
    add("Jackson Harris", 871, "LSU")
    for i, s in enumerate((860, 850, 840, 830)):
        add(f"Filler Receiver {41 + i:02d}", s)
    assert len(rows) == 50
    return rows


def _roster_rows():
    def row(first, last, year, team):
        return {"firstName": first, "lastName": last, "year": year, "team": team}
    return [
        row("Victor", "Veteran", 4, "Ohio State"),
        row("Freddy", "Freshman", 1, "Alabama"),
        row("KC", "Concepcion", 4, "Texas A&M"),
        row("Sam", "Sophomore", 2, "Georgia"),
        row("Jimmy", "Junior", 3, "Kansas"),
        # The Harris case: a senior transfer whose roster year reads 1.
        row("Jackson", "Harris", 1, "LSU"),
        row("Veteran", "Passer", 4, "Kansas"),
        row("Workhorse", "Back", 1, "Memphis"),
    ]


def _fake_cfbd(path, params=None, retries=2):
    params = params or {}
    if path == "/roster":
        return _roster_rows()
    if path == "/stats/player/season":
        category = params.get("category")
        if category == "receiving":
            return _receiving_rows()
        if category == "passing":
            return [{"player": "Veteran Passer", "position": "QB",
                     "team": "Kansas", "statType": "YDS", "stat": 3200}]
        if category == "rushing":
            return [{"player": "Workhorse Back", "position": "RB",
                     "team": "Memphis", "statType": "YDS", "stat": 1100}]
        # Combined prior-season payloads (no category param).
        if params.get("year") == 2024:
            return [
                {"player": "Jackson Harris", "position": "WR",
                 "team": "Stanford", "statType": "YDS", "stat": 19},
                {"player": "Workhorse Back", "position": "RB",
                 "team": "Memphis", "statType": "YDS", "stat": 640},
            ]
        return []
    return []


@pytest.fixture
def fake_store_off(monkeypatch):
    """Deterministic unit-test mode: no persistent store, so payloads
    come straight from the mocked _cfbd_get."""
    monkeypatch.setattr(ing, "_persist_store_enabled", lambda: False)
    monkeypatch.setattr(ing, "CFBD_KEY", "test")
    monkeypatch.setattr(ing, "_cfbd_get", _fake_cfbd)


class TestDiscoveryScan:
    def test_harris_shaped_transfer_caught(self, fake_store_off):
        rows = _receiving_rows()
        harris_rank = [r["player"] for r in rows].index("Jackson Harris") + 1
        assert harris_rank == 46  # fixture sanity: past the old top-30
        found = ing.discover_breakout_prospects(
            2027, {"Victor Veteran", "K.C. Concepcion"})
        names = [p["name"] for p in found]
        # Category order passing -> rushing -> receiving; within
        # receiving, rank order (Junior #8 before Harris #46).
        assert names == [
            "Veteran Passer", "Workhorse Back", "Jimmy Junior", "Jackson Harris",
        ]
        harris = found[-1]
        assert harris["player_id"] == "ROOKIE_2027_JACKSON_HARRIS"
        assert harris["position"] == "WR"
        assert harris["school"] == "LSU"
        assert harris["draft_class_year"] == 2027
        assert harris["source"] == "cfbd_discovery"
        assert names.count("Jackson Harris") == 1

    def test_underclassmen_without_history_excluded(self, fake_store_off):
        found = ing.discover_breakout_prospects(2027, set())
        names = {p["name"] for p in found}
        # Freshman (roster yr 1, no prior stats) and sophomore (yr 2,
        # no stats two seasons back) stay out even as top-5 producers.
        assert "Freddy Freshman" not in names
        assert "Sam Sophomore" not in names
        # Roster-year proof alone still works (Junior: yr 3, no priors).
        assert "Jimmy Junior" in names

    def test_existing_name_variant_not_rediscovered(self, fake_store_off):
        found = ing.discover_breakout_prospects(2027, {"K.C. Concepcion"})
        assert "KC Concepcion" not in {p["name"] for p in found}

    def test_cap_is_per_category(self, fake_store_off):
        found = ing.discover_breakout_prospects(2027, set(), max_new=1)
        names = [p["name"] for p in found]
        # One per category — the old global cap would have stopped
        # after the first category entirely. (Receiving's one slot
        # goes to its top eligible leader, Victor Veteran.)
        assert names == ["Veteran Passer", "Workhorse Back", "Victor Veteran"]

    def test_budget_zero_runs_cache_only_and_logs_gaps(self, monkeypatch, capsys):
        payloads = {
            ing._cfbd_store_key("/roster", {"year": 2026}): _roster_rows(),
            ing._cfbd_store_key(
                "/stats/player/season",
                {"year": 2026, "seasonType": "both", "category": "passing"}):
                [{"player": "Veteran Passer", "position": "QB",
                  "team": "Kansas", "statType": "YDS", "stat": 3200}],
            ing._cfbd_store_key(
                "/stats/player/season",
                {"year": 2026, "seasonType": "both", "category": "rushing"}):
                [{"player": "Workhorse Back", "position": "RB",
                  "team": "Memphis", "statType": "YDS", "stat": 1100}],
            ing._cfbd_store_key(
                "/stats/player/season",
                {"year": 2026, "seasonType": "both", "category": "receiving"}):
                _receiving_rows(),
        }
        monkeypatch.setattr(ing, "_persist_store_enabled", lambda: True)
        monkeypatch.setattr(
            ing, "_persist_lookup",
            lambda key: payloads.get(key, ing._STORE_MISS))
        monkeypatch.setattr(ing, "CFBD_KEY", "test")
        monkeypatch.setenv("ROOKIE_DISCOVERY_CALL_BUDGET", "0")

        def _no_live(*args, **kwargs):
            raise AssertionError("live CFBD fetch attempted over budget")
        monkeypatch.setattr(ing, "_cfbd_get", _no_live)

        found = ing.discover_breakout_prospects(2027, set())
        names = {p["name"] for p in found}
        # Roster-year proof survives cache-only; the two transfers
        # whose only proof is prior-season stats are lost to the gap,
        # and the gap is logged, not silent.
        assert "Jimmy Junior" in names
        assert "Veteran Passer" in names
        assert "Jackson Harris" not in names
        assert "Workhorse Back" not in names
        out = capsys.readouterr().out
        assert "cache-only" in out


class TestPipelineMerge:
    def _existing(self):
        return [
            {"name": "KC Concepcion", "position": "WR", "school": "Texas A&M",
             "player_id": "ROOKIE_2027_KC_CONCEPCION", "source": "sportradar"},
            {"name": "Some Veteran", "position": "QB", "school": "Kansas",
             "player_id": "ROOKIE_2027_SOME_VETERAN", "source": "sportradar"},
        ]

    def _mock_discovery(self, monkeypatch, found):
        monkeypatch.setattr(
            ing, "discover_breakout_prospects", lambda year, names: found)
        monkeypatch.setattr(
            ing, "_enrich_bio_from_cfbd_roster",
            lambda prospects, draft_year: prospects)

    def test_merge_is_additive_only(self, monkeypatch):
        from data_building.rookie_pipeline import pipeline as pl
        existing = self._existing()
        snapshot = copy.deepcopy(existing)
        found = [
            {"name": "K.C. Concepcion", "position": "WR", "school": "Texas A&M",
             "source": "cfbd_discovery"},
            {"name": "Jackson Harris", "position": "WR", "school": "LSU",
             "source": "cfbd_discovery"},
        ]
        self._mock_discovery(monkeypatch, found)
        merged = pl._merge_discovered_prospects(existing, 2027)
        assert [p["name"] for p in merged] == [
            "KC Concepcion", "Some Veteran", "Jackson Harris"]
        # Existing records pass through untouched — same objects,
        # same contents; the variant folds away, no duplicate profile.
        assert merged[0] is existing[0] and merged[1] is existing[1]
        assert existing == snapshot

    def test_merge_is_idempotent(self, monkeypatch):
        from data_building.rookie_pipeline import pipeline as pl
        found = [{"name": "Jackson Harris", "position": "WR",
                  "school": "LSU", "source": "cfbd_discovery"}]
        self._mock_discovery(monkeypatch, found)
        once = pl._merge_discovered_prospects(self._existing(), 2027)
        twice = pl._merge_discovered_prospects(once, 2027)
        assert [p["name"] for p in twice] == [p["name"] for p in once]
        assert len(twice) == len(once)

    def test_merge_fail_soft(self, monkeypatch):
        from data_building.rookie_pipeline import pipeline as pl

        def _boom(year, names):
            raise RuntimeError("cfbd down")
        monkeypatch.setattr(ing, "discover_breakout_prospects", _boom)
        existing = self._existing()
        assert pl._merge_discovered_prospects(existing, 2027) is existing
