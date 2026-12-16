"""Coach/QB tendency machinery (run 5, Addendum I.4): tendency
profiles, noise bands, and the Section 6b portability test.

Ported from the backtest harness's tendency_lib.py; reads the bundle's
environment.json and coaches.json so the definitions are the ones the
system was validated with.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import bundle

TEND = {"pace": "pace_pg", "pass_rate": "pass_rate",
        "tgt_wr": "tgtshare_wr", "tgt_te": "tgtshare_te",
        "tgt_rb": "tgtshare_rb", "committee": "rb_top_carry_share",
        "qb_run": "qb_run_share", "rz_wr": "rz_tgt_wr",
        "rz_te": "rz_tgt_te", "rz_rb": "rz_tgt_rb", "rz_qb": "rz_qb_run"}
SEASONS = list(range(2018, 2026))


def team_tend(season, team, tend):
    row = bundle.environment().get(f"{season}|{team}")
    if not row:
        return None
    return row.get(TEND[tend])


def caller(season, team):
    row = bundle.coaches().get(f"{season}|{team}")
    if not row:
        return None
    return row.get("play_caller") or row.get("hc")


def caller_uncertain(season, team):
    row = bundle.coaches().get(f"{season}|{team}")
    return bool(row) and row.get("oc_confidence") == "uncertain"


def league_median(season, tend):
    env = bundle.environment()
    vals = [team_tend(season, t, tend) for t in
            {k.split("|")[1] for k in env if k.startswith(f"{season}|")}]
    vals = [v for v in vals if v is not None]
    return float(np.median(vals)) if vals else None


def noise_bands():
    """Median |YoY change| per tendency among team-seasons with NO caller
    change (the program's band convention: a full-era control statistic,
    like the Section 3 control bands)."""
    env = bundle.environment()
    out = {}
    teams = sorted({k.split("|")[1] for k in env})
    for tend in TEND:
        diffs = []
        for E in range(2019, 2026):
            for t in teams:
                if caller(E, t) is None or caller(E, t) != caller(E - 1, t):
                    continue
                a, b = team_tend(E - 1, t, tend), team_tend(E, t, tend)
                if a is not None and b is not None:
                    diffs.append(abs(b - a))
        out[tend] = float(np.median(diffs)) if diffs else None
    return out


def caller_history(name, before_season):
    """[(season, team, {tend: value})] for seasons < before_season where
    `name` was the play-caller."""
    out = []
    for s in SEASONS:
        if s >= before_season:
            continue
        for key, row in bundle.coaches().items():
            season, team = key.split("|")
            if int(season) == s and (row.get("play_caller") or row.get("hc")) == name:
                out.append((s, team, {t: team_tend(s, team, t) for t in TEND}))
    return out


def portable_value(name, tend, E):
    """(value, portable) per Section 6b: the tendency is portable iff the
    caller showed it on the same side of the league median in >= 2 prior
    team-seasons, or at >= 2 different teams (same side at each)."""
    hist = caller_history(name, E)
    sides = []
    vals = []
    teams = set()
    for s, team, tt in hist:
        v = tt.get(tend)
        med = league_median(s, tend)
        if v is None or med is None:
            continue
        sides.append(1 if v > med else -1 if v < med else 0)
        vals.append(v)
        teams.add(team)
    nz = [s for s in sides if s != 0]
    if len(nz) >= 2 and len(set(nz)) == 1:
        return float(np.median(vals)), True
    if len(teams) >= 2:
        per_team = defaultdict(list)
        for (s, team, tt), sd in zip(hist, sides):
            if sd != 0:
                per_team[team].append(sd)
        team_signs = {t: (1 if np.mean(v) > 0 else -1) for t, v in per_team.items() if v}
        if len(team_signs) >= 2 and len(set(team_signs.values())) == 1:
            return float(np.median(vals)), True
    return None, False
