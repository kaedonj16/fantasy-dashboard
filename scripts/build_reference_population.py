#!/usr/bin/env python3
"""
Build the graded reference population for prospect percentiles.

The board/modal percentiles are computed within position against a
reference population of graded prospects. The stored classes alone
are a thin pool (classes 2025-2027, ~34 WRs), so the best player in
the pool prints 100 on every component. This script grades the
DRAFTED classes 2016-2024 through the CURRENT production model (the
model is imported from main at runtime; no version is pinned here)
and persists one reference row per drafted QB/RB/WR/TE into
prospect_reference_population (migration 050): component scores plus
the advanced marks, season rates, and testing marks the percentile
surfaces pool over. Rows are REFERENCE ONLY: percentile anchors,
never prospects; no board/values/rankings query reads them.

The same run also persists the past-class archive
(prospect_class_archive, migration 058): the full grade
(prospect_score) plus school and the component scores, one row per
drafted skill player. The archive is what the Prospects page's
past-class boards and the combined all-classes board read; it is a
separate surface and the reference table's guard is untouched.
Archive years run 2016-2026 so the stored classes the archive board
combines with (2025, 2026) are graded by the same run and model as
the historical classes; pass them explicitly, e.g.
--years 2016 2017 ... 2026, one season at a time on a small database.

Machinery is reused, not reimplemented: draft classes, combine
athleticism, and CFBD college stats come from the backtest loaders
(scripts/backtest_prospect_model.py, which fetches through the
pipeline's own ingestion), scoring is score_all_prospects followed
by the realized-capital blend (market_blend.apply_realized_market,
model 3.24: every class this script grades is a completed draft, so
the blend prices actual picks; PROSPECT_MARKET_BLEND=0 leaves the
talent grades standing), and the
advanced marks / season rates are computed by the same functions the
live modal uses (dashboard_services.rookie_api._build_advanced_metrics
and _season_primary_rate), so a stored mark can never drift from the
definition the modal renders.

Resumable per class year: a year whose stored row count already
covers its drafted skill class is skipped unless --force. Re-runs
upsert on (position, draft_class_year, player_name).

Targets note: CFBD targets come from parsing play-by-play text
(fetch_cfbd_targets_from_plays), which 400s / crawls on old seasons
(the established backtest wrapper disables it for the same reason).
It is disabled here by default so the run takes backtest time, not
targets-backfill time (hours); pass --targets to enable it. With
--targets the sweep runs SCOPED: the stats load first runs with the
sweep stubbed, then the sweep runs only over the drafted class's
own (team, season) pairs (the stats fetch's internal sweep would
crawl every team in the CFBD stats feed, ~216 teams per season,
for players the pool never uses). Consequence when disabled: the
Tgt/Gm and Catch% marks carry only whatever the structured season
fetch provides, and those two distributions stay thin (the
percentile surfaces hide thin metrics rather than fake them).

Usage (Render web shell, after migrations 050 and 058 have run):
    python scripts/run_migrations.py            # applies 050 + 058
    nohup python scripts/build_reference_population.py \
        > /tmp/refpop.log 2>&1 &
    tail -f /tmp/refpop.log                     # per-year progress
Then restart / redeploy the web service so its per-process
population caches pick up the enlarged pool.

    python scripts/build_reference_population.py --years 2020 2021
    python scripts/build_reference_population.py --force
    python scripts/build_reference_population.py --dry-run   # fixtures only

Fails closed (exit 2, nothing written) when CFBD_API_KEY or
DATABASE_URL is missing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "tests"))

DEFAULT_YEARS = list(range(2016, 2025))
# Years the past-class archive (migration 058) can hold: the
# reference classes plus the drafted classes the live pipeline also
# stores, so every class on the combined board is graded by the same
# run and model. --years accepts any of these (or any other year the
# loaders can resolve); the reference writes above keep their own
# behavior regardless of the year.
ARCHIVE_YEARS = list(range(2016, 2027))
SKILL_POS = {"QB", "RB", "WR", "TE"}
# Testing fields the modal's Testing table pools over (rookie_api
# _TEST_SPECS keys), as carried in the combine loader's dicts.
_TEST_FIELDS = ("forty_yard", "vertical_inches", "broad_jump_in",
                "three_cone", "short_shuttle", "bench_reps", "ras_score")

_UPSERT_SQL = """
INSERT INTO prospect_reference_population (
    player_name, position, draft_class_year, actual_pick,
    production_score, efficiency_score, breakout_profile_score,
    competition_score, athleticism_score, tested,
    advanced_marks, season_rates, testing_marks, model_version,
    data_quality, updated_at)
VALUES (
    %(player_name)s, %(position)s, %(draft_class_year)s, %(actual_pick)s,
    %(production_score)s, %(efficiency_score)s, %(breakout_profile_score)s,
    %(competition_score)s, %(athleticism_score)s, %(tested)s,
    %(advanced_marks)s::jsonb, %(season_rates)s::jsonb,
    %(testing_marks)s::jsonb, %(model_version)s, %(data_quality)s, NOW())
ON CONFLICT (position, draft_class_year, player_name) DO UPDATE SET
    actual_pick            = EXCLUDED.actual_pick,
    production_score       = EXCLUDED.production_score,
    efficiency_score       = EXCLUDED.efficiency_score,
    breakout_profile_score = EXCLUDED.breakout_profile_score,
    competition_score      = EXCLUDED.competition_score,
    athleticism_score      = EXCLUDED.athleticism_score,
    tested                 = EXCLUDED.tested,
    advanced_marks         = EXCLUDED.advanced_marks,
    season_rates           = EXCLUDED.season_rates,
    data_quality           = EXCLUDED.data_quality,
    testing_marks          = EXCLUDED.testing_marks,
    model_version          = EXCLUDED.model_version,
    updated_at             = NOW()
"""


_ARCHIVE_UPSERT_SQL = """
INSERT INTO prospect_class_archive (
    player_name, position, draft_class_year, school, actual_pick,
    prospect_score, production_score, efficiency_score,
    breakout_profile_score, competition_score, model_version,
    key_reasons, sleeper_id, updated_at)
VALUES (
    %(player_name)s, %(position)s, %(draft_class_year)s, %(school)s,
    %(actual_pick)s, %(prospect_score)s, %(production_score)s,
    %(efficiency_score)s, %(breakout_profile_score)s,
    %(competition_score)s, %(model_version)s, %(key_reasons)s,
    %(sleeper_id)s, NOW())
ON CONFLICT (position, draft_class_year, player_name) DO UPDATE SET
    school                 = EXCLUDED.school,
    actual_pick            = EXCLUDED.actual_pick,
    prospect_score         = EXCLUDED.prospect_score,
    production_score       = EXCLUDED.production_score,
    efficiency_score       = EXCLUDED.efficiency_score,
    breakout_profile_score = EXCLUDED.breakout_profile_score,
    competition_score      = EXCLUDED.competition_score,
    model_version          = EXCLUDED.model_version,
    key_reasons            = EXCLUDED.key_reasons,
    sleeper_id             = COALESCE(EXCLUDED.sleeper_id,
                                      prospect_class_archive.sleeper_id),
    updated_at             = NOW()
"""


_GSIS_TO_SLEEPER_CACHE: Optional[Dict[str, str]] = None


def _gsis_to_sleeper_map() -> Dict[str, str]:
    """The nflverse gsis_id -> sleeper_id crosswalk, built once per
    process (the prospect_accuracy_report pattern). Fail-soft: {}
    when the crosswalk is unavailable, in which case archive rows
    simply carry no sleeper_id this run — the upsert's COALESCE
    keeps any id a previous run (or the backfill script) stored."""
    global _GSIS_TO_SLEEPER_CACHE
    if _GSIS_TO_SLEEPER_CACHE is None:
        try:
            from data_building.external_data.nflverse_metrics import (
                _gsis_to_sleeper,
            )
            _GSIS_TO_SLEEPER_CACHE = _gsis_to_sleeper() or {}
        except Exception:
            _GSIS_TO_SLEEPER_CACHE = {}
    return _GSIS_TO_SLEEPER_CACHE


# ── Pure row assembly (shared by the real run, the dry run, tests) ──

def _season_passes_floor(s: Dict, include_inseason: bool = False) -> bool:
    """The GP/volume floor _season_rates has always applied: games
    played present and at least _SEASON_MIN_GP; _season_rates also
    excludes the in-progress season (a partial season's rate is not
    final). _advanced_marks uses the GP floor only: the modal's own
    marks path takes bests across ALL seasons including the current
    one, and the floor's job there is fragment exclusion, not
    finality."""
    from dashboard_services.rookie_api import _SEASON_MIN_GP, is_in_season
    gp = s.get("games_played")
    try:
        gp = float(gp) if gp is not None else None
    except (TypeError, ValueError):
        gp = None
    if not gp or gp < _SEASON_MIN_GP:
        return False
    if include_inseason:
        return True
    return not is_in_season(s.get("season"), gp)


def _advanced_marks(position: str, seasons: List[Dict],
                    athleticism: Dict, row: Dict) -> Dict[str, float]:
    """{label: value} from the live modal's own advanced-metrics code
    path; component-score rows and valueless rows are excluded, exactly
    as the stored-prospects distribution builder excludes them.

    v3.8 (M1): the seasons pass through the GP/volume floor
    _season_rates applies (its in-season exclusion is a rates-
    finality rule and does not apply to best-of marks). Fragment
    seasons (a game or two of a career, stored as if complete) used
    to set the pools' per-game ceilings - a 195.0 Scrim Yds/Gm pool
    maximum derived from one fragment season of a 3,400-yard
    career."""
    from dashboard_services.rookie_api import _build_advanced_metrics
    floored = [s for s in (seasons or [])
               if _season_passes_floor(s, include_inseason=True)]
    out: Dict[str, float] = {}
    for a in _build_advanced_metrics(position, floored, athleticism,
                                     row, wepa_score=None):
        if a.get("component") or a.get("value") is None:
            continue
        try:
            out[a["label"]] = float(a["value"])
        except (TypeError, ValueError):
            continue
    return out


def _season_rates(position: str, seasons: List[Dict]) -> List[float]:
    """Completed-season primary per-game rates, by the modal's own
    definitions (_season_primary_rate, GP floor, in-season excluded)."""
    from dashboard_services.rookie_api import _season_primary_rate
    rates: List[float] = []
    for s in seasons or []:
        if not _season_passes_floor(s):
            continue
        rate = _season_primary_rate(position, s)
        if rate is not None:
            rates.append(rate)
    return sorted(rates)


def _data_quality(position: str, seasons: List[Dict]) -> str:
    """v3.8 validity screen (under-rating audit M1, pool classes
    P1-P4). 'truncated' rows stay stored and displayable but are
    quarantined out of every percentile pool at read time: their
    component scores and marks describe fragments, not players.

    Rules (re-runnable, all read off the stored profile itself):
      (a) no season carries counting stats - the no-seasons class
          whose neutral-default legs were stored as if measured;
      (b) stray-season signature: exactly one real season and it
          holds < 15 touches (rush attempts + receptions; pass
          attempts for QBs) - an identity truncation, not a career;
      (c) Rule F-severe: dominator_rating missing in >= 99% of
          stored seasons (exactly coextensive with team totals
          missing - the FCS hole) while career volume is
          fragment-sized (< 1,000 scrimmage yards; < 1,000 pass
          yards for QBs).
    A single None leg does NOT flag a row: a leg-None row can still
    anchor the other components' pools honestly.
    """
    from data_building.rookie_pipeline.prospect_model import (
        _safe, season_has_counting_stats)
    seasons = seasons or []
    real = [s for s in seasons if season_has_counting_stats(s)]
    if not real:
        return "truncated"
    if len(real) == 1:
        s = real[0]
        if position == "QB":
            touches = _safe(s.get("pass_attempts"))
        else:
            touches = (_safe(s.get("rush_attempts"))
                       + _safe(s.get("receptions")))
        if touches < 15:
            return "truncated"
    n_dom_missing = sum(
        1 for s in seasons if s.get("dominator_rating") is None)
    if seasons and n_dom_missing / len(seasons) >= 0.99:
        if position == "QB":
            volume = sum(_safe(s.get("pass_yards")) for s in seasons)
        else:
            volume = sum(_safe(s.get("rush_yards"))
                         + _safe(s.get("receiving_yards"))
                         for s in seasons)
        if volume < 1000:
            return "truncated"
    return "ok"


def build_reference_rows(
    draft_year: int,
    draft_class: List[Dict[str, Any]],
    prospects: List[Dict[str, Any]],
    scores: List[Dict[str, Any]],
    model_version: str,
) -> List[Dict[str, Any]]:
    """Assemble prospect_reference_population rows for one class.

    draft_class / prospects / scores are the backtest machinery's own
    shapes (_load_draft_class, _build_prospect_dicts,
    score_all_prospects). One row per drafted skill player who was
    scored. The athleticism score is stored ONLY for players with
    recorded testing (forty or RAS): an untested player's model score
    is a floor, and floors never anchor the athleticism scale.
    """
    dc_by_id = {
        (p["gsis_id"] or p["name"].lower().replace(" ", "-")): p
        for p in draft_class
    }
    p_by_id = {p["player_id"]: p for p in prospects}
    rows: List[Dict[str, Any]] = []
    for sc in scores:
        pid = sc.get("player_id")
        p = p_by_id.get(pid, {})
        dc = dc_by_id.get(pid, {})
        pos = (sc.get("position") or p.get("position") or "").upper()
        if pos not in SKILL_POS:
            continue
        name = (p.get("name") or dc.get("name") or "").strip()
        if not name:
            continue
        ath = p.get("athleticism") or {}
        tested = (ath.get("forty_yard") is not None
                  or ath.get("ras_score") is not None)
        testing = {f: ath[f] for f in _TEST_FIELDS if ath.get(f) is not None}
        marks_row = {
            "age": p.get("age"),
            "weight_lbs": p.get("weight_lbs"),
            "efficiency_score": sc.get("efficiency_score"),
            "production_score": sc.get("production_score"),
        }
        seasons = p.get("seasons") or []
        pick = dc.get("draft_pick") or None
        rows.append({
            "player_name": name,
            "position": pos,
            "draft_class_year": int(draft_year),
            "actual_pick": int(pick) if pick else None,
            "production_score": sc.get("production_score"),
            "efficiency_score": sc.get("efficiency_score"),
            "breakout_profile_score": sc.get("breakout_profile_score"),
            "competition_score": sc.get("competition_score"),
            "athleticism_score": (sc.get("athleticism_score")
                                  if tested else None),
            "tested": tested,
            "advanced_marks": _advanced_marks(pos, seasons, ath, marks_row),
            "season_rates": _season_rates(pos, seasons),
            "testing_marks": testing,
            "model_version": model_version,
            "data_quality": _data_quality(pos, seasons),
        })
    return rows


def build_archive_rows(
    draft_year: int,
    draft_class: List[Dict[str, Any]],
    prospects: List[Dict[str, Any]],
    scores: List[Dict[str, Any]],
    model_version: str,
    gsis_to_sleeper: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Assemble prospect_class_archive rows for one class.

    Same inputs and one-row-per-scored-skill-player rule as
    build_reference_rows, but the archive keeps the overall grade:
    prospect_score is the board's rank key, so a player the model did
    not score (no prospect_score) has no archive row. School comes
    from the prospect dict the backtest builder assembled (its
    "school"), falling back to the draft-class loader's "college".

    sleeper_id (migration 074) resolves from the player's gsis_id —
    the prospect dicts' player_id IS the gsis_id — through the
    gsis->sleeper crosswalk when one is supplied. Never name-matched:
    a player the crosswalk does not carry stays None.
    """
    dc_by_id = {
        (p["gsis_id"] or p["name"].lower().replace(" ", "-")): p
        for p in draft_class
    }
    p_by_id = {p["player_id"]: p for p in prospects}
    rows: List[Dict[str, Any]] = []
    for sc in scores:
        pid = sc.get("player_id")
        p = p_by_id.get(pid, {})
        dc = dc_by_id.get(pid, {})
        pos = (sc.get("position") or p.get("position") or "").upper()
        if pos not in SKILL_POS:
            continue
        name = (p.get("name") or dc.get("name") or "").strip()
        if not name:
            continue
        grade = sc.get("prospect_score")
        if grade is None:
            continue
        pick = dc.get("draft_pick") or None
        rows.append({
            "player_name": name,
            "position": pos,
            "draft_class_year": int(draft_year),
            "school": (p.get("school") or dc.get("college")
                       or p.get("college") or ""),
            "actual_pick": int(pick) if pick else None,
            "prospect_score": grade,
            "production_score": sc.get("production_score"),
            "efficiency_score": sc.get("efficiency_score"),
            "breakout_profile_score": sc.get("breakout_profile_score"),
            "competition_score": sc.get("competition_score"),
            # The scouting notes the scorer built for this grade
            # (migration 071): persisted, not discarded, so the
            # past-class modal renders the same Scouting Notes the
            # live classes store in rookie_rankings.key_reasons.
            "key_reasons": sc.get("key_reasons"),
            "model_version": model_version,
            # Migration 074: pid is the gsis_id (see docstring);
            # a slug-keyed player (no gsis) simply misses the map.
            "sleeper_id": (gsis_to_sleeper or {}).get(pid),
        })
    return rows


def year_is_complete(stored_count: int, expected_count: int) -> bool:
    """Resumability rule: a year is done when its stored rows already
    cover every drafted skill player in it."""
    return expected_count > 0 and stored_count >= expected_count


# ── DB side ─────────────────────────────────────────────────────────

def _load_comp_pool(draft_year: int):
    """The historical comparables pool for the notes' comp line:
    the same table and columns the modal's comparables rail
    reads, bounded to classes before the year being built.
    Fail-soft: any failure returns None and the notes carry no
    comparables line."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            rows = conn.execute(
                """
                SELECT player_id, name, position, draft_class_year,
                       school, prospect_score,
                       production_score, efficiency_score,
                       breakout_profile_score, competition_score,
                       athleticism_score, age_score,
                       draft_capital_score, actual_pick
                FROM historical_prospect_grades
                WHERE draft_class_year < %s
                """,
                (int(draft_year),),
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return None


def _stored_count(draft_year: int) -> int:
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM prospect_reference_population "
            "WHERE draft_class_year = %s",
            (draft_year,),
        ).fetchone()
    return int(row["n"]) if row else 0


def _upsert_rows(rows: List[Dict[str, Any]]) -> int:
    from dashboard_services.db import get_conn
    written = 0
    with get_conn() as conn:
        with conn.cursor() as cur:
            for r in rows:
                cur.execute(_UPSERT_SQL, {
                    **r,
                    "advanced_marks": json.dumps(r["advanced_marks"]),
                    "season_rates": json.dumps(r["season_rates"]),
                    "testing_marks": json.dumps(r["testing_marks"]),
                })
                written += 1
        conn.commit()
    return written


def _stored_archive_count(draft_year: int) -> int:
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM prospect_class_archive "
            "WHERE draft_class_year = %s",
            (draft_year,),
        ).fetchone()
    return int(row["n"]) if row else 0


def _upsert_archive_rows(rows: List[Dict[str, Any]]) -> int:
    from dashboard_services.db import get_conn
    written = 0
    with get_conn() as conn:
        with conn.cursor() as cur:
            for r in rows:
                cur.execute(_ARCHIVE_UPSERT_SQL,
                            {**r, "sleeper_id": r.get("sleeper_id")})
                written += 1
        conn.commit()
    return written


# ── Per-year run ────────────────────────────────────────────────────

def _disable_plays_targets():
    """Skip the play-by-play targets parse (400s / crawls on old
    seasons; the backtest wrapper disables it identically).

    Returns the original function so the scoped --targets path can
    restore it for its own fetch after the stats load."""
    try:
        from data_building.rookie_pipeline import ingestion
        orig = ingestion.fetch_cfbd_targets_from_plays
        ingestion.fetch_cfbd_targets_from_plays = lambda *a, **k: {}
        return orig
    except Exception:
        return None


def _restore_plays_targets(orig) -> None:
    if orig is None:
        return
    try:
        from data_building.rookie_pipeline import ingestion
        ingestion.fetch_cfbd_targets_from_plays = orig
    except Exception:
        pass


def _scoped_targets_pairs(college_stats) -> set:
    """The (team, season) pairs the drafted class actually played,
    from the matched prospect season dicts themselves (CFBD team
    spellings, so scope matching downstream is exact)."""
    pairs = set()
    for seasons in (college_stats or {}).values():
        for s in seasons or []:
            team = s.get("team")
            yr = s.get("season")
            if team and yr:
                try:
                    pairs.add((team, int(yr)))
                except (TypeError, ValueError):
                    continue
    return pairs


def _clear_stranded_targets(draft_year: int, pairs) -> int:
    """Clear killed-run targets tracking for this class's pairs.

    The plays fetch composes player targets in memory only; this
    script writes its rows at the very end of a class. A run killed
    mid-class therefore leaves week marks + team totals behind with
    NO stored player targets, and a re-run trusting those marks
    would skip the marked weeks and undercount permanently (the
    stranded state the daily fill heals for itself). Clear exactly
    those pairs - but never a pair ANY class has stored player
    targets for: those marks are load-bearing for that class's
    composed totals.
    """
    from dashboard_services.db import get_conn
    from data_building.rookie_pipeline.ingestion import (
        clear_target_team_season_tracking,
        detect_stranded_target_team_seasons,
    )
    by_season: Dict[int, List[str]] = {}
    for team, yr in pairs:
        by_season.setdefault(int(yr), []).append(team)
    if not by_season:
        return 0
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT DISTINCT season, team "
                    "FROM rookie_prospect_source_data "
                    "WHERE targets IS NOT NULL AND season = ANY(%s)",
                    (sorted(by_season),),
                )
                protected = {(int(r["season"]), r["team"])
                             for r in cur.fetchall()}
    except Exception as exc:
        print(f"[refpop] stranded-clear: could not check stored "
              f"targets ({type(exc).__name__}: {exc}); clearing "
              f"nothing.")
        return 0
    cleared = 0
    for season, teams in sorted(by_season.items()):
        stranded = detect_stranded_target_team_seasons(
            draft_year, season, sorted(set(teams)))
        for team in stranded:
            if (season, team) in protected:
                continue
            clear_target_team_season_tracking(season, team)
            cleared += 1
    if cleared:
        print(f"[refpop] cleared stranded targets tracking for "
              f"{cleared} team-season(s) (killed-run leftovers with "
              f"no stored player targets anywhere)")
    return cleared


def _merge_scoped_targets(draft_year: int, draft_class, college_stats) -> int:
    """Run the play-by-play targets fetch scoped to the drafted
    class's own (team, season) pairs and merge the totals into the
    matched season dicts, mirroring ingestion's own merge (canonical
    name keys; only carried values overwrite)."""
    from data_building.rookie_pipeline.ingestion import (
        _rekey_by_canonical, canonical_prospect_key,
        fetch_cfbd_targets_from_plays,
    )
    pairs = _scoped_targets_pairs(college_stats)
    if not pairs:
        print("[refpop] scoped targets: no (team, season) pairs in "
              "the matched college stats; skipping the targets fetch.")
        return 0
    _clear_stranded_targets(draft_year, pairs)
    teams_by_year: Dict[int, set] = {}
    for team, yr in pairs:
        teams_by_year.setdefault(yr, set()).add(team)
    teams_by_year = {yr: sorted(ts)
                     for yr, ts in sorted(teams_by_year.items())}
    print(f"[refpop] scoped targets: {len(pairs)} (team, season) "
          f"pairs across {len(teams_by_year)} seasons for the "
          f"{draft_year} class")
    targets_map = fetch_cfbd_targets_from_plays(
        draft_year, teams_by_year, team_seasons=pairs)
    if not targets_map:
        print("[refpop] scoped targets: fetch returned no targets.")
        return 0
    targets_by_key = _rekey_by_canonical(targets_map)
    # Fallback lookup under the backtest's name normalizer, for
    # players whose nflverse spelling canonicalizes differently
    # than the CFBD roster spelling the targets map is keyed by.
    from scripts.backtest_prospect_model import _normalize_name
    targets_by_norm: Dict[str, Dict] = {}
    for key, by_year in targets_by_key.items():
        targets_by_norm.setdefault(_normalize_name(key), by_year)
    name_by_pid = {
        (p["gsis_id"] or p["name"].lower().replace(" ", "-")): p["name"]
        for p in draft_class
    }
    merged = 0
    for pid, seasons in college_stats.items():
        name = name_by_pid.get(pid)
        if not name:
            continue
        t_by_year = targets_by_key.get(canonical_prospect_key(name))
        if not t_by_year:
            t_by_year = targets_by_norm.get(_normalize_name(name))
        if not t_by_year:
            continue
        for s in seasons:
            t = t_by_year.get(s.get("season"))
            if not t:
                continue
            if t.get("targets") is not None:
                s["targets"] = t["targets"]
            if t.get("target_share") is not None:
                s["target_share"] = t["target_share"]
            merged += 1
    print(f"[refpop] scoped targets: merged targets/target_share "
          f"for {merged} player-seasons")
    return merged


def _realized_pick_map(draft_class: List[Dict[str, Any]]) -> Dict[str, Any]:
    """player_id -> ACTUAL draft pick for the realized-capital blend
    (model 3.24). Keys match the prospect dicts' player_id exactly as
    _build_prospect_dicts derives it (gsis_id, else the name slug) -
    the same keying build_archive_rows uses for its draft-class
    lookup. Players with no pick in the record are absent from the
    map: they were not drafted, and apply_realized_market prices
    absence at pick 262."""
    return {
        (p["gsis_id"] or p["name"].lower().replace(" ", "-")):
            p["draft_pick"]
        for p in draft_class if p.get("draft_pick")
    }


def _run_year(draft_year: int, force: bool = False,
              scoped_targets: bool = False) -> int:
    from scripts.backtest_prospect_model import (
        _build_prospect_dicts, _load_cfbd_college_stats,
        _load_combine_athleticism, _load_draft_class,
    )
    from data_building.rookie_pipeline.prospect_model import (
        MODEL_VERSION, score_all_prospects,
    )

    print(f"\n[refpop] ── {draft_year} ─────────────────────────────")
    draft_class = _load_draft_class(draft_year)
    if not draft_class:
        print(f"[refpop] {draft_year}: no nflverse draft class, skipping.")
        return 0
    expected = len(draft_class)
    if not force:
        stored = _stored_count(draft_year)
        try:
            arch_stored = _stored_archive_count(draft_year)
        except Exception:
            arch_stored = -1  # archive table unreachable: never skip
        if (year_is_complete(stored, expected)
                and year_is_complete(arch_stored, expected)):
            print(f"[refpop] {draft_year}: {stored} rows stored, covering "
                  f"all {expected} drafted skill players; skipping "
                  f"(pass --force to re-grade).")
            return stored
        if stored:
            print(f"[refpop] {draft_year}: {stored}/{expected} rows "
                  f"stored; completing the year.")

    athleticism = _load_combine_athleticism(draft_year)
    if scoped_targets:
        # Two-pass: load the stats with the plays sweep stubbed (its
        # internal sweep would crawl every team in the CFBD stats
        # feed), then run the sweep scoped to this class's own
        # (team, season) pairs and merge the totals in.
        _orig_fetch = _disable_plays_targets()
        try:
            college_stats = _load_cfbd_college_stats(
                draft_year, draft_class, fetch_games_played=True,
                gp_stateless=True)
        finally:
            _restore_plays_targets(_orig_fetch)
        if college_stats:
            _merge_scoped_targets(draft_year, draft_class, college_stats)
    else:
        college_stats = _load_cfbd_college_stats(
            draft_year, draft_class, fetch_games_played=True,
            gp_stateless=True)
    prospects, consensus_map = _build_prospect_dicts(
        draft_class, athleticism, draft_year, college_stats)
    n_stats = sum(1 for p in prospects if p.get("seasons"))
    print(f"[refpop] {draft_year}: scoring {len(prospects)} drafted "
          f"skill players ({n_stats} with college stats) with the "
          f"current model (version {MODEL_VERSION})…")
    scores = score_all_prospects(prospects, consensus_map,
                                 skip_sagarin=True)
    # Realized capital (model 3.24): this build grades completed
    # drafts, so the market blend prices each player's ACTUAL pick
    # from the draft-class record; a scored player with no pick in
    # the record was not drafted and prices at 262, the live
    # design's no-read rule. PROSPECT_MARKET_BLEND=0 disables it
    # (talent grades stand). The reference rows discard the overall
    # grade, so in practice this moves the archive rows' grades.
    from data_building.rookie_pipeline.market_blend import (
        apply_realized_market,
    )
    m = apply_realized_market(scores, prospects,
                              _realized_pick_map(draft_class))
    print(f"[refpop] {draft_year}: realized capital: {m['matched']} "
          f"drafted, {m['below_board']} below board, {m['blended']} "
          f"blended (enabled={m['enabled']})")
    # Notes v5 scout facts + scouting context: appended after
    # the realized blend, exactly as the live pipeline appends
    # them after its market layers, so regenerated archive notes
    # carry the same facts, pool ranks and comparables. Text
    # only; no grade field changes.
    from data_building.rookie_pipeline.prospect_model import (
        append_scout_facts, append_scouting_context,
    )
    append_scout_facts(scores)
    append_scouting_context(
        scores, prospects, comp_pool=_load_comp_pool(draft_year))
    rows = build_reference_rows(draft_year, draft_class, prospects,
                                scores, MODEL_VERSION)
    written = _upsert_rows(rows)
    by_pos: Dict[str, int] = {}
    for r in rows:
        by_pos[r["position"]] = by_pos.get(r["position"], 0) + 1
    print(f"[refpop] {draft_year}: wrote {written} reference rows "
          f"({', '.join(f'{k} {v}' for k, v in sorted(by_pos.items()))}).")
    # The past-class archive rides the same scores: the full grade the
    # reference rows discard, plus school. A failure here never loses
    # the reference write above, but it is loud: without archive rows
    # the year's board simply does not exist.
    arch_rows = build_archive_rows(draft_year, draft_class, prospects,
                                   scores, MODEL_VERSION,
                                   gsis_to_sleeper=_gsis_to_sleeper_map())
    try:
        arch_written = _upsert_archive_rows(arch_rows)
        print(f"[refpop] {draft_year}: wrote {arch_written} archive "
              f"rows (prospect_class_archive).")
    except Exception as exc:
        print(f"[refpop] {draft_year}: WARNING archive upsert failed "
              f"({type(exc).__name__}: {exc}); the year's past-class "
              f"board was NOT written. Run the pending migrations "
              f"(058, 071, 074) and re-run this year.")
    return written


# ── Dry run: the same assembly over the repo fixtures, no DB/key ────

def run_dry_run() -> List[Dict[str, Any]]:
    import copy

    try:
        import test_prospect_v32 as fx
    except BaseException as exc:  # fixture module skips without pandas
        sys.exit(f"--dry-run needs the repo test fixtures importable "
                 f"(tests/test_prospect_v32.py): {exc!r}")
    from data_building.rookie_pipeline.prospect_model import (
        MODEL_VERSION, score_all_prospects,
    )
    from data_building.rookie_pipeline.mock_draft_consensus import (
        pick_to_draft_capital_score,
    )

    picks = {"T_smith": 2, "T_green": 20, "T_mestemaker": 8}
    fixtures = [copy.deepcopy(fx.SMITH), copy.deepcopy(fx.GREEN),
                copy.deepcopy(fx.MESTEMAKER)]
    consensus_map = {}
    draft_class = []
    for p in fixtures:
        pick = picks[p["player_id"]]
        pos = p["position"]
        consensus_map[p["player_id"]] = {
            "projected_pick": pick,
            "projected_round": ((pick - 1) // 32) + 1,
            "projected_draft_capital_score":
                pick_to_draft_capital_score(pick, pos),
            "num_mocks_used": 5,
            "is_actual_pick": True,
        }
        draft_class.append({
            "name": p["name"], "position": pos, "gsis_id": p["player_id"],
            "draft_pick": pick, "college": "", "birth_date": "",
        })
    scores = score_all_prospects(fixtures, consensus_map,
                                 skip_sagarin=True)
    # Realized capital (model 3.24), same as _run_year: the fixture
    # consensus entries are actual picks (is_actual_pick=True).
    from data_building.rookie_pipeline.market_blend import (
        apply_realized_market,
    )
    apply_realized_market(scores, fixtures,
                          _realized_pick_map(draft_class))
    from data_building.rookie_pipeline.prospect_model import (
        append_scout_facts, append_scouting_context,
    )
    append_scout_facts(scores)
    append_scouting_context(scores, fixtures, comp_pool=None)
    rows = build_reference_rows(2027, draft_class, fixtures, scores,
                                MODEL_VERSION)
    for r in rows:
        print(f"  [DRY] {r['player_name']:<22} {r['position']:>2}  "
              f"pick={r['actual_pick']}  prod={r['production_score']}  "
              f"eff={r['efficiency_score']}  marks={len(r['advanced_marks'])}"
              f"  rates={len(r['season_rates'])}  tested={r['tested']}")
    arch_rows = build_archive_rows(2027, draft_class, fixtures, scores,
                                   MODEL_VERSION)
    for r in arch_rows:
        print(f"  [DRY-ARCHIVE] {r['player_name']:<22} "
              f"{r['position']:>2}  pick={r['actual_pick']}  "
              f"grade={r['prospect_score']}  "
              f"school={r['school'] or '-'}")
    print(f"[refpop] dry run: {len(rows)} fixture rows assembled "
          f"({len(arch_rows)} archive rows); nothing written "
          f"(no DB, no key needed).")
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the graded reference population (drafted "
                    "classes 2016-2024) for prospect percentiles, "
                    "plus the past-class archive boards "
                    "(prospect_class_archive, classes 2016-2026).")
    parser.add_argument("--years", nargs="+", type=int,
                        default=DEFAULT_YEARS,
                        help="Draft years to process (default: "
                             "2016-2024; the archive spans 2016-2026, "
                             "pass 2025/2026 explicitly to grade them "
                             "with this same run and model)")
    parser.add_argument("--force", action="store_true",
                        help="Re-grade years already fully stored")
    parser.add_argument("--targets", action="store_true",
                        help="Run the play-by-play targets parse, "
                             "scoped to each class's own (team, "
                             "season) pairs (slow on old seasons)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate the machinery on repo fixtures; "
                             "no DB writes, no CFBD key needed")
    args = parser.parse_args(argv)

    if args.dry_run:
        run_dry_run()
        return 0

    missing = [k for k in ("CFBD_API_KEY", "DATABASE_URL")
               if not os.environ.get(k)]
    if missing:
        print(f"[refpop] FAIL CLOSED: {', '.join(missing)} not set in "
              f"the environment; nothing was written. Run where both "
              f"are present (the Render web shell), or use --dry-run.")
        return 2

    if not args.targets:
        _disable_plays_targets()

    total = 0
    for year in sorted(args.years):
        total += _run_year(year, force=args.force,
                           scoped_targets=args.targets)
    print(f"\n[refpop] Done: {total} reference rows across "
          f"{len(set(args.years))} class year(s). Restart / redeploy "
          f"the web service so its population caches pick up the "
          f"enlarged pool.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
