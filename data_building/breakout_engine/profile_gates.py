"""
Library profile gates — named-test qualification paths for the season engine.

Implements Steps 2 and 2b of breakout_engine_test_legs_brief_2026-12-25.md,
drawing on named_tests_library_2026-12-25.md. A second-year (exp-2) or
rookie (exp-1) player whose just-finished season passes his position's
library test qualifies on profile beside the opportunity/readiness gates in
phases.py, even with a modest opportunity_opened score: the passing profile
IS the readiness evidence, measured on role (targets / shares), not on
production.

Doctrine constraints baked in:
  * Shares are the ADJUSTED (games-played) definitions. The library showed
    the full-season definition loses on coverage and failer rate; a missing
    adjusted field means the leg cannot pass — never a silent fallback.
  * No PPG / production legs anywhere in the exp-2 path. The exp-1 WR and
    RB carry pairs use per-game volume legs exactly as the brief's Step 2b
    addendum specifies (they were backtested on the engine's own outcome
    before shipping); RB variants that leaned on a PPG leg in the library
    are NOT carried.
  * TE passes are watchlist flags only, never gate-effective (Step 6: the
    TE validation era contains exactly one hit).
  * QB: no gate. The library is empty at QB after 109,330 combinations.
  * Year 3 frame: not carried (persistence/incumbency, not step-change).

RB exp-2 carries two tests: the incumbent 60/10 (snap + adjusted target
share) and 55/7 (snap >= 55% + yards per reception >= 7.0, library R2).
55/7 is evaluated only when 60/10 does not pass; a 55/7 pass is reported
under its own test name and is gate-effective identically. Its ypr leg
inherits the library's population floor: RB seasons under 10 games have
no library ypr, so the leg stays dark there.

evaluate_library_profile returns a dict:
  {
    "path": "exp2" | "exp1" | None,
    "test": "WR 22/25" | ... | None,
    "passed": bool,          # gate-effective pass (WR/RB only)
    "watchlist_pass": bool,  # TE flag-only pass
    "legs": {leg_name: {"value": float|None, "min": float, "ok": bool}},
    "data_missing": bool,    # a required leg had no adjusted data
  }
"""

from __future__ import annotations

from typing import Optional

from data_building.breakout_engine.config import (
    PROFILE_GATE_ENABLED,
    PROFILE_GATE_EXP1_ENABLED,
    PROFILE_GATE_EXP2_ENABLED,
    PROFILE_GATE_RB_557_ENABLED,
    PROFILE_WR_ADJ_TARGET_MIN,
    PROFILE_WR_ADJ_AIR_MIN,
    PROFILE_RB_SNAP_MIN,
    PROFILE_RB_ADJ_TARGET_MIN,
    PROFILE_RB_557_SNAP_MIN,
    PROFILE_RB_YPR_MIN,
    PROFILE_RB_557_MIN_GAMES,
    PROFILE_TE_ADJ_TARGET_MIN,
    PROFILE_TE_ADJ_AIR_MIN,
    PROFILE_EXP1_WR_REC_YDS_PG_MIN,
    PROFILE_EXP1_WR_YPT_MIN,
    PROFILE_EXP1_RB_ADJ_TARGET_MIN,
    PROFILE_EXP1_RB_ADJ_REC_YD_MIN,
    PROFILE_EXP1_RB_ADJ_CARRY_MIN,
    PROFILE_EXP1_RB_RUSH_YDS_PG_MIN,
)


def _leg(value, minimum):
    return {
        "value": (float(value) if value is not None else None),
        "min": float(minimum),
        "ok": bool(value is not None and float(value) >= float(minimum)),
    }


def _yards_per_reception(prev_usage):
    """Receiving yards / receptions, the library's ypr definition.

    Mirrors components.calculate_player_readiness_score's RB receiving leg
    (receiving_yards with a rec_yards fallback, over receptions). The 55/7
    library population was RB seasons with >= 10 games played, so a shorter
    season has no library ypr at all: return None (leg dark, cannot pass)
    rather than a rate the test never measured. ypr is likewise undefined
    with zero receptions.
    """
    try:
        games = float(prev_usage.get("games") or 0)
    except (TypeError, ValueError):
        games = 0.0
    if games < PROFILE_RB_557_MIN_GAMES:
        return None
    rec_yards = prev_usage.get("receiving_yards",
                               prev_usage.get("rec_yards"))
    receptions = prev_usage.get("receptions")
    if rec_yards is None or not receptions:
        return None
    try:
        return float(rec_yards) / float(receptions)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _shortfall(legs):
    return sum(max(0.0, leg["min"] - (leg["value"] or 0.0)) / leg["min"]
               for leg in legs.values())


def _result(path, test, legs, gate_effective):
    data_missing = any(leg["value"] is None for leg in legs.values())
    all_ok = bool(legs) and all(leg["ok"] for leg in legs.values())
    return {
        "path": path,
        "test": test,
        "passed": bool(all_ok and gate_effective),
        "watchlist_pass": bool(all_ok and not gate_effective),
        "legs": legs,
        "data_missing": data_missing,
    }


_EMPTY = {"path": None, "test": None, "passed": False,
          "watchlist_pass": False, "legs": {}, "data_missing": False}


def evaluate_library_profile(position: str,
                             years_exp,
                             prev_usage: Optional[dict]) -> dict:
    """Evaluate the library profile tests for one player.

    years_exp is the player's experience entering the target season
    (1 = just finished his rookie year, 2 = just finished Year 2), matching
    the convention in components.calculate_player_readiness_score.
    prev_usage is the just-finished season's usage dict.
    """
    if not PROFILE_GATE_ENABLED or not prev_usage:
        return dict(_EMPTY)
    try:
        exp = int(years_exp or 0)
    except (TypeError, ValueError):
        return dict(_EMPTY)
    pos = (position or "").upper()

    if exp == 2 and PROFILE_GATE_EXP2_ENABLED:
        if pos == "WR":
            legs = {
                "adj_target_share": _leg(prev_usage.get("adj_target_share"),
                                         PROFILE_WR_ADJ_TARGET_MIN),
                "adj_air_share": _leg(prev_usage.get("adj_air_share"),
                                      PROFILE_WR_ADJ_AIR_MIN),
            }
            return _result("exp2", "WR 22/25", legs, gate_effective=True)
        if pos == "RB":
            legs_6010 = {
                "snap_share": _leg(prev_usage.get("snap_share"),
                                   PROFILE_RB_SNAP_MIN),
                "adj_target_share": _leg(prev_usage.get("adj_target_share"),
                                         PROFILE_RB_ADJ_TARGET_MIN),
            }
            r_6010 = _result("exp2", "RB 60/10", legs_6010,
                             gate_effective=True)
            if r_6010["passed"] or not PROFILE_GATE_RB_557_ENABLED:
                return r_6010
            # RB 55/7 (library R2): the strongest RB test by validation
            # (6/6, pooled 72%) and the one that catches the split-
            # backfield shape 60/10's snap bar structurally misses
            # (Gibbs passes 55/7, fails 60/10). Same gate treatment as
            # 60/10 — phases.py caps profile-only qualifiers identically
            # regardless of which test opened Path C.
            legs_557 = {
                "snap_share": _leg(prev_usage.get("snap_share"),
                                   PROFILE_RB_557_SNAP_MIN),
                "yards_per_reception": _leg(
                    _yards_per_reception(prev_usage), PROFILE_RB_YPR_MIN),
            }
            r_557 = _result("exp2", "RB 55/7", legs_557, gate_effective=True)
            if r_557["passed"]:
                return r_557
            # Neither passed: report the nearer test's legs for context.
            return (r_6010 if _shortfall(legs_6010) <= _shortfall(legs_557)
                    else r_557)
        if pos == "TE":
            legs = {
                "adj_target_share": _leg(prev_usage.get("adj_target_share"),
                                         PROFILE_TE_ADJ_TARGET_MIN),
                "adj_air_share": _leg(prev_usage.get("adj_air_share"),
                                      PROFILE_TE_ADJ_AIR_MIN),
            }
            # Step 6: TE legs are context flags, never gates.
            return _result("exp2", "TE 15/15", legs, gate_effective=False)
        return dict(_EMPTY)

    if exp == 1 and PROFILE_GATE_EXP1_ENABLED:
        games = float(prev_usage.get("games") or 0)
        # Usage dicts name the yardage totals receiving_yards/rushing_yards
        # on the nflverse path and rec_yards/rush_yards on the live path.
        _rec_yards = prev_usage.get("receiving_yards", prev_usage.get("rec_yards"))
        _rush_yards = prev_usage.get("rushing_yards", prev_usage.get("rush_yards"))
        if pos == "WR":
            rec_yds_pg = (float(_rec_yards or 0) / games
                          if games > 0 and _rec_yards is not None else None)
            legs = {
                "rec_yards_per_game": _leg(rec_yds_pg,
                                           PROFILE_EXP1_WR_REC_YDS_PG_MIN),
                "yards_per_target": _leg(prev_usage.get("yards_per_target"),
                                         PROFILE_EXP1_WR_YPT_MIN),
            }
            return _result("exp1", "WR Y1 volume+efficiency", legs,
                           gate_effective=True)
        if pos == "RB":
            rush_yds_pg = (float(_rush_yards or 0) / games
                           if games > 0 and _rush_yards is not None else None)
            receiving = {
                "adj_target_share": _leg(prev_usage.get("adj_target_share"),
                                         PROFILE_EXP1_RB_ADJ_TARGET_MIN),
                "adj_rec_yd_share": _leg(prev_usage.get("adj_rec_yd_share"),
                                         PROFILE_EXP1_RB_ADJ_REC_YD_MIN),
            }
            if all(leg["ok"] for leg in receiving.values()):
                return _result("exp1", "RB Y1 receiving pair", receiving,
                               gate_effective=True)
            coverage = {
                "adj_carry_share": _leg(prev_usage.get("adj_carry_share"),
                                        PROFILE_EXP1_RB_ADJ_CARRY_MIN),
                "rush_yards_per_game": _leg(rush_yds_pg,
                                            PROFILE_EXP1_RB_RUSH_YDS_PG_MIN),
            }
            if all(leg["ok"] for leg in coverage.values()):
                return _result("exp1", "RB Y1 carry coverage pair", coverage,
                               gate_effective=True)
            # Report the closer pair's legs for near-miss context.
            nearer = receiving if _shortfall(receiving) <= _shortfall(coverage) \
                else coverage
            name = ("RB Y1 receiving pair" if nearer is receiving
                    else "RB Y1 carry coverage pair")
            return _result("exp1", name, nearer, gate_effective=True)
        # TE exp-1: the library's Year 1 TE tests are production pairs,
        # which the doctrine bars from gates; no adjusted-share TE test was
        # validated at the exp-1 frame. No evaluation.
        return dict(_EMPTY)

    return dict(_EMPTY)
