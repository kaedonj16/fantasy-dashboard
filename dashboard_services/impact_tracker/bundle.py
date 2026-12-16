"""Data bundle access for the Impact Tracker engine.

The bundle in ``data/`` was generated on 2026-12-15 from the validated
backtest harness (~/workspace/impact-tracker-backtest), whose inputs are
nflverse weekly stats, play-by-play, rosters, depth charts and draft
picks (CC-BY). Every table the engine reads at call time was computed
by the harness's own code, so the numbers here are the numbers the
system was validated on:

- season_agg.csv.gz: per player-season aggregates (opportunity share,
  PPR points per game) from common.build_aggregates.
- drafts.csv.gz: draft picks (capital priors).
- qb_lines.json / qb_profiles.json: qb_mechanism.passing_line and
  qb_mechanism.qb_profile for every QB and as-of season.
- lead_rb.json: qb_mechanism.lead_receiving_rb per team-season.
- contract_states.json: contract_lib.contract_state for every WR and
  event season (read only by the path-to-targets leg, as an internal
  input; never displayed).
- depth_charts.json / rep_charts.json / environment.json /
  carry_profiles.json / coaches.json / oline_ratings_by_season.json:
  the harness's JSON inputs, copied verbatim.
- bands.json: the run-5 control bands (band_B).
- names.json: full display names by GSIS id.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _json(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def season_agg():
    import pandas as pd
    return pd.read_csv(os.path.join(DATA, "season_agg.csv.gz"))


@lru_cache(maxsize=1)
def drafts():
    import pandas as pd
    return pd.read_csv(os.path.join(DATA, "drafts.csv.gz"))


@lru_cache(maxsize=1)
def depth_charts():
    return _json("depth_charts.json")


@lru_cache(maxsize=1)
def rep_charts():
    return _json("rep_charts.json")["charts"]


@lru_cache(maxsize=1)
def environment():
    return _json("environment.json")


@lru_cache(maxsize=1)
def carry_profiles():
    return _json("carry_profiles.json")


@lru_cache(maxsize=1)
def coaches():
    return _json("coaches.json")


@lru_cache(maxsize=1)
def bands():
    return _json("bands.json")


@lru_cache(maxsize=1)
def names():
    return _json("names.json")


@lru_cache(maxsize=1)
def _contract_states():
    return _json("contract_states.json")


def contract_state(gsis, event_season):
    """Internal contract-state read for the path-to-targets leg.

    Returns {"state": ..., "commitment": ...}; unknown when the bundle
    has no row (the leg then makes no call, exactly as in the harness).
    """
    row = _contract_states().get(f"{gsis}|{event_season}")
    if row is None:
        return {"state": "unknown", "commitment": None}
    return row


@lru_cache(maxsize=1)
def _oline():
    return _json("oline_ratings_by_season.json")


OLINE_TEAM_MAP = {"LA": "LAR", "LV": "LVR", "OAK": "LVR", "SD": "LAC", "STL": "LAR"}


def oline_rating(season, team):
    entry = _oline().get(str(season))
    if not entry:
        return None
    ratings = entry["ratings"]
    if team in ratings:
        return ratings[team]
    mapped = OLINE_TEAM_MAP.get(team)
    return ratings.get(mapped) if mapped else None


@lru_cache(maxsize=1)
def _qb_lines():
    return _json("qb_lines.json")


@lru_cache(maxsize=1)
def _qb_profiles():
    return _json("qb_profiles.json")


@lru_cache(maxsize=1)
def _lead_rb():
    return _json("lead_rb.json")


def qb_line(gsis, asof):
    if gsis is None:
        return None
    return _qb_lines().get(f"{gsis}|{asof}")


def qb_profile(gsis, asof):
    if gsis is None:
        return None
    return _qb_profiles().get(f"{gsis}|{asof}")


def lead_receiving_rb(team, season):
    return _lead_rb().get(f"{season}|{team}")
