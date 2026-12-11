"""ESPN roster matcher: full team map + exact-first school resolution.

Two bugs shipped in the original matcher (proven live 2026-12-11):

1. Pagination — the teams endpoint returns one 50-team page of 763 by
   default; the builder took that page and its ?limit=200 fallback only
   fired on a completely empty map, so a partial map suppressed it
   forever. 74 of 89 schools in the 2027 class could never resolve.
2. Substring fallback — on an exact-match miss the matcher took any
   team whose name substring-matched the school, so "florida state"
   searched Florida's roster and "iowa" searched Iowa State's.

Fixtures are real captured payloads (trimmed team/athlete lists, shape
preserved): espn_teams_page1.json is the genuine default page,
espn_teams_full.json a subset of the ?limit=1000 list, and the roster
files are the real Illinois / Florida State rosters.
"""
import json
import os

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from data_building.rookie_pipeline import espn_scraper  # noqa: E402

_FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")

DIXON_URL = ("https://a.espncdn.com/i/headshots/college-football/"
             "players/full/4923226.png")
ROBINSON_URL = ("https://a.espncdn.com/i/headshots/college-football/"
                "players/full/4870922.png")


def _load(name):
    with open(os.path.join(_FIXTURES, name)) as f:
        return json.load(f)


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


def _full_map(monkeypatch):
    monkeypatch.setattr(
        espn_scraper, "_get",
        lambda url, params=None, headers=None, **kw: _Resp(_load("espn_teams_full.json")))
    return espn_scraper._fetch_espn_team_id_map()


# ── Team map completeness ────────────────────────────────────────────

def test_partial_page_triggers_limit_escalation(monkeypatch):
    # Shrink the start limit to the genuine page size: a response that
    # fills the requested limit exactly may be truncated, so the
    # builder must ask for more instead of treating 50 teams as all.
    monkeypatch.setattr(espn_scraper, "_ESPN_TEAMS_LIMIT_START", 50)
    calls = []

    def fake_get(url, params=None, headers=None, **kw):
        limit = int(url.rsplit("limit=", 1)[-1])
        calls.append(limit)
        if limit <= 50:
            return _Resp(_load("espn_teams_page1.json"))  # exactly 50
        return _Resp(_load("espn_teams_full.json"))       # 30 < limit

    monkeypatch.setattr(espn_scraper, "_get", fake_get)
    team_map = espn_scraper._fetch_espn_team_id_map()
    assert calls == [50, 100]
    # Schools absent from page 1 resolve from the completed map.
    assert espn_scraper._resolve_espn_team_id(team_map, "Illinois") == "356"
    assert espn_scraper._resolve_espn_team_id(team_map, "Iowa") == "2294"


def test_full_response_needs_one_call(monkeypatch):
    calls = []

    def fake_get(url, params=None, headers=None, **kw):
        calls.append(int(url.rsplit("limit=", 1)[-1]))
        return _Resp(_load("espn_teams_full.json"))

    monkeypatch.setattr(espn_scraper, "_get", fake_get)
    espn_scraper._fetch_espn_team_id_map()
    assert calls == [1000]


# ── School resolution ────────────────────────────────────────────────

def test_florida_state_resolves_to_seminoles_not_gators(monkeypatch):
    team_map = _full_map(monkeypatch)
    assert espn_scraper._resolve_espn_team_id(team_map, "Florida State") == "52"
    assert espn_scraper._resolve_espn_team_id(team_map, "Florida") == "57"


def test_iowa_resolves_to_hawkeyes_not_iowa_state(monkeypatch):
    team_map = _full_map(monkeypatch)
    assert espn_scraper._resolve_espn_team_id(team_map, "Iowa") == "2294"
    assert espn_scraper._resolve_espn_team_id(team_map, "Iowa State") == "66"


def test_word_boundary_last_resort_needs_exactly_one_team():
    # No exact key for "pittsburgh"; it appears as a whole word in
    # exactly one team's name, so the last resort may fire.
    team_map = {"pittsburgh panthers": "221", "pitt": "221"}
    assert espn_scraper._resolve_espn_team_id(team_map, "Pittsburgh") == "221"
    # Two candidate teams -> no match; a guess between the two Miamis
    # would be a coin flip, and an honest miss beats a wrong roster.
    miamis = {"miami hurricanes": "2390", "miami (oh) redhawks": "193"}
    assert espn_scraper._resolve_espn_team_id(miamis, "Miami") is None


def test_unmatched_school_stays_unmatched(monkeypatch):
    team_map = _full_map(monkeypatch)
    # Stored parenthetical disambiguator has no ESPN counterpart.
    assert espn_scraper._resolve_espn_team_id(team_map, "Miami (FL)") is None
    assert espn_scraper._resolve_espn_team_id(team_map, "Not A School") is None


# ── End to end through the roster matcher ────────────────────────────

def _roster_router(url, params=None, headers=None, **kw):
    if url.startswith(espn_scraper._ESPN_TEAMS_URL + "?"):
        return _Resp(_load("espn_teams_full.json"))
    if url.startswith(espn_scraper._ESPN_ROSTER_URL.format(id="356")):
        return _Resp(_load("espn_roster_illinois.json"))
    if url.startswith(espn_scraper._ESPN_ROSTER_URL.format(id="52")):
        return _Resp(_load("espn_roster_florida_state.json"))
    return None


def test_dixon_resolves_to_athlete_4923226(monkeypatch):
    monkeypatch.setattr(espn_scraper, "_get", _roster_router)
    out = espn_scraper.fetch_espn_headshots_via_roster(
        [{"name": "Collin Dixon", "school": "Illinois"}], delay=0)
    assert out == {"collin dixon": DIXON_URL}


def test_florida_state_prospect_searches_florida_state_roster(monkeypatch):
    # Regression for the substring era: Duce Robinson is on Florida
    # State's roster; the old matcher searched Florida's and matched 0.
    monkeypatch.setattr(espn_scraper, "_get", _roster_router)
    out = espn_scraper.fetch_espn_headshots_via_roster(
        [{"name": "Duce Robinson", "school": "Florida State"}], delay=0)
    assert out == {"duce robinson": ROBINSON_URL}


def test_roster_page_boundary_does_not_hide_players(monkeypatch):
    # The roster endpoint paginates too (default page = 100 athletes;
    # Texas carries 111). Build a 101-man roster from genuine Illinois
    # entries with Dixon at index 100 — past the default page, where
    # the old single fetch could never see him.
    illinois = _load("espn_roster_illinois.json")
    entries = [p for g in illinois["athletes"] for p in g.get("items", [])]
    dixon = next(p for p in entries if p["fullName"] == "Collin Dixon")
    filler = next(p for p in entries if p["fullName"] != "Collin Dixon")
    import copy
    items = []
    for i in range(100):
        f = copy.deepcopy(filler)
        f["fullName"] = f"Filler Player {i}"
        items.append(f)
    items.append(dixon)
    roster = {"athletes": [{"items": items}]}
    monkeypatch.setattr(espn_scraper, "_ESPN_ROSTER_LIMIT_START", 100)
    calls = []

    def fake_get(url, params=None, headers=None, **kw):
        if url.startswith(espn_scraper._ESPN_TEAMS_URL + "?"):
            return _Resp(_load("espn_teams_full.json"))
        limit = int(url.rsplit("limit=", 1)[-1])
        calls.append(limit)
        page = {"athletes": [{"items": items[:limit]}]}
        return _Resp(page if limit < len(items) else roster)

    monkeypatch.setattr(espn_scraper, "_get", fake_get)
    out = espn_scraper.fetch_espn_headshots_via_roster(
        [{"name": "Collin Dixon", "school": "Illinois"}], delay=0)
    assert calls == [100, 200]
    assert out == {"collin dixon": DIXON_URL}
