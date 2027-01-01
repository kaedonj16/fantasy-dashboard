"""
Rookie pipeline orchestration.

Run the full pipeline:
    1. Determine active draft class year
    2. Load / refresh prospect data (ingestion)
    3. Build mock draft consensus
    4. Score all prospects (prospect_model)
    5. Translate scores to dynasty values (value_translation)
    6. Upsert everything to the database
    7. Snapshot value history

Entry point:
    run_rookie_pipeline(draft_year=None)   # None = auto-detect active class

Individual steps are also exported for targeted refreshes.
"""
from __future__ import annotations

import logging
import os
from datetime import date
from typing import Any, Dict, List, Optional, Set, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Prospect model selection (v4 go-live wiring)
# ─────────────────────────────────────────────────────────────────────────────
# One explicit switch decides which model grades a run:
#   1. the PROSPECT_MODEL environment variable ("v3", "v4" or "v5"),
#      else
#   2. DEFAULT_PROSPECT_MODEL below.
# v4 is not a silent upgrade path: when v4 is selected, a run refuses
# to start unless the recorded reference artifact
# (data_building/rookie_pipeline/v4_reference.json, produced by
# scripts/derive_v4_reference.py on Render) is present and recorded
# (never the fixture sample). There is no mid-run fallback to v3:
# a v4 run that cannot load its anchors fails loudly at startup.
# v5 (prospect_model_v5, a learned model) follows the same rule: it
# grades only with the trained artifact stored in Postgres
# (prospect_v5_model_artifact, migration 057), and fails closed
# without one. Selecting v5 never changes the default.

PROSPECT_MODEL_ENV = "PROSPECT_MODEL"
# The production grader is the incumbent prospect_model (3.x). The
# default was "v4" from the go-live PR, which left production on 3.x
# only through an env var set outside the repo: had that var been lost,
# runs would have graded with v4 silently, since the recorded
# v4_reference.json is committed and passes the startup gate.
# render.yaml now also pins PROSPECT_MODEL=v3 on the services that
# run the pipeline.
DEFAULT_PROSPECT_MODEL = "v3"

# Rank basis stamped onto rookie_value_history rows (migration 072).
# "final" means the row's overall_rank / position_rank were stamped
# on the FINAL published prospect_score (post market blend), by the
# restamp at the end of _score_prospects (or, under v4/v5, by the
# scorer itself, which stamps on its final grade). Rows written
# before the restamp carry NULL: their ranks describe the pre-blend
# talent grade while their prospect_score is the blended grade, so
# rank-delta lookups must never use them as baselines. If rank
# semantics ever change again, change this literal in step with
# rookie_api._RANK_BASIS (the two must match).
RANK_BASIS_FINAL = "final"

# Test/dev-only escape hatch: allow the committed fixture sample to
# satisfy the v4 reference check. Production never sets this.
_V4_ALLOW_FIXTURE_ENV = "PROSPECT_V4_ALLOW_FIXTURE"


def selected_prospect_model() -> str:
    """The model selected for scoring runs: "v3" (incumbent,
    prospect_model), "v4" (prospect_model_v4) or "v5"
    (prospect_model_v5). Raises ValueError on an unrecognized
    selection so a typo fails loudly instead of silently grading
    with the wrong model."""
    raw = (os.environ.get(PROSPECT_MODEL_ENV)
           or DEFAULT_PROSPECT_MODEL).strip().lower()
    if raw in ("v3", "3", "3.4"):
        return "v3"
    if raw in ("v4", "4", "4.0", "4.1"):
        return "v4"
    if raw in ("v5", "5", "5.0"):
        return "v5"
    raise ValueError(
        f"Unrecognized {PROSPECT_MODEL_ENV}={raw!r}: "
        "expected 'v3', 'v4' or 'v5'.")


def _v4_reference_or_raise():
    """The recorded v4 reference artifact, or a loud failure.

    Raises prospect_model_v4.V4ReferenceError when the artifact is
    missing, anchorless, or fixture-provenance. Called at run
    startup (assert_scorer_ready) and again at scoring time, so a
    v4-selected run can never reach grading without its anchors."""
    from .prospect_model_v4 import load_reference_strict
    return load_reference_strict(
        allow_fixture=os.environ.get(_V4_ALLOW_FIXTURE_ENV) == "1")


# The loaded v5 artifact, cached per process: the trained models
# are loaded from Postgres once, not per scoring call.
_V5_ARTIFACT_CACHE = None


def _v5_artifact_or_raise():
    """The stored v5 model artifact, or a loud failure.

    Raises prospect_model_v5.V5ArtifactError when no trained
    artifact is stored (or DATABASE_URL is unset). Called at run
    startup (assert_scorer_ready) and again at scoring time, so a
    v5-selected run can never reach grading untrained, and never
    falls back to another model."""
    global _V5_ARTIFACT_CACHE
    if _V5_ARTIFACT_CACHE is None:
        from .prospect_model_v5 import load_artifact_from_db
        _V5_ARTIFACT_CACHE = load_artifact_from_db()
    return _V5_ARTIFACT_CACHE


def assert_scorer_ready() -> str:
    """Validate the selected model can grade, before a run does any
    ingestion work. Returns the selection ("v3" / "v4" / "v5").
    Under v4 and v5 this is the hard startup gate: artifact present
    and recorded, or the run does not start."""
    model = selected_prospect_model()
    if model == "v4":
        _v4_reference_or_raise()
    if model == "v5":
        _v5_artifact_or_raise()
    return model


def _adapt_v4_scores(
    prospects: List[Dict[str, Any]],
    scores: List[Dict[str, Any]],
    consensus_map: Optional[Dict[str, Dict]] = None,
    draft_year: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Stamp the storage/display fields the v4 result does not carry
    but upsert_rankings and the surfaces expect, mirroring how the
    incumbent model stamps them inside score_prospect:
    draft_class_year (upsert requires it), the archetype label set
    (the archetype module stays; labels only, never grade inputs),
    key_reasons in the incumbent's bullet-string format, and
    fantasy_translation_score."""
    from .prospect_model import POSITION_FANTASY_MULT
    try:
        from .prospect_archetypes import classify_archetype
    except Exception:
        classify_archetype = None
    consensus_map = consensus_map or {}
    by_id = {p.get("player_id"): p for p in prospects}
    for s in scores:
        p = by_id.get(s.get("player_id")) or {}
        pos = (s.get("position") or p.get("position") or "WR").upper()
        # The v4/v5 scorers stamp ranks on their final grade and no
        # post-scoring layer mutates prospect_score, so their ranks
        # already carry the final basis (see RANK_BASIS_FINAL).
        s["rank_basis"] = RANK_BASIS_FINAL
        if not s.get("draft_class_year"):
            s["draft_class_year"] = int(
                p.get("draft_class_year") or draft_year or 0) or None
        ath = p.get("athleticism") or {}
        if classify_archetype is not None:
            try:
                arch = classify_archetype(
                    pos, p.get("seasons") or [],
                    production_score=s.get("production_score"),
                    profile={
                        "weight_lbs": ath.get("weight_lbs")
                        or p.get("weight_lbs"),
                        "forty_yard": ath.get("forty_yard"),
                        # v3.7: no projected_pick - the labeler reads
                        # no draft capital on any path (it ignores the
                        # key regardless; consensus stays out entirely).
                        "age": p.get("age"),
                    })
            except Exception:
                arch = {"archetype": None, "archetype_receipt": None,
                        "archetype_confidence": None}
        else:
            arch = {"archetype": None, "archetype_receipt": None,
                    "archetype_confidence": None}
        s["archetype"] = arch.get("archetype")
        s["archetype_receipt"] = arch.get("archetype_receipt")
        s["archetype_confidence"] = arch.get("archetype_confidence")
        s["key_reasons"] = "\n".join(f"• {r}" for r in (s.get("reasons") or []))
        ps = s.get("prospect_score")
        s["fantasy_translation_score"] = (
            None if ps is None else round(
                POSITION_FANTASY_MULT.get(pos, 1.0) * float(ps), 2))
    return scores


def _load_comp_pool(draft_year: Optional[int]):
    """The historical comparables pool for the notes' comp line:
    the same table and columns the modal's comparables rail
    reads (historical_prospect_grades), bounded to classes
    before the class being scored. Fail-soft: any failure (no
    DB, no table, no year) returns None and the notes simply
    carry no comparables line."""
    if not draft_year:
        return None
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
                       draft_capital_score
                FROM historical_prospect_grades
                WHERE draft_class_year < %s
                """,
                (int(draft_year),),
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return None


def _score_prospects(
    prospects: List[Dict[str, Any]],
    consensus_map: Optional[Dict[str, Dict]] = None,
    position_weights_override: Optional[Dict[str, Dict[str, float]]] = None,
    active_season_year: Optional[int] = None,
    draft_year: Optional[int] = None,
    run_date: Optional[date] = None,
) -> List[Dict[str, Any]]:
    """Score a run's prospects through the SELECTED model.

    The incumbent path is the pre-go-live call, unchanged. The v4
    path loads the recorded reference strictly (a missing or
    fixture artifact raises here rather than grading anchorless)
    and adapts the results for storage. position_weights_override
    is an incumbent-model calibration input; v4's weights live in
    prospect_model_v4's calibration tables, so an override passed
    under v4 is ignored with a printed notice."""
    if selected_prospect_model() == "v5":
        from .prospect_model_v5 import score_all_v5
        if position_weights_override:
            print("[pipeline] NOTE: position_weights_override ignored "
                  "under v5 (learned model; no weight tables)")
        artifact = _v5_artifact_or_raise()
        scores = score_all_v5(
            prospects, consensus_map or {}, model_artifact=artifact,
            active_season_year=active_season_year)
        return _adapt_v4_scores(prospects, scores, consensus_map, draft_year)
    if selected_prospect_model() == "v4":
        from .prospect_model_v4 import score_all_v4
        if position_weights_override:
            print("[pipeline] NOTE: position_weights_override ignored "
                  "under v4 (weights live in prospect_model_v4)")
        reference = _v4_reference_or_raise()
        scores = score_all_v4(
            prospects, consensus_map or {}, reference=reference,
            active_season_year=active_season_year)
        return _adapt_v4_scores(prospects, scores, consensus_map, draft_year)
    from .prospect_model import restamp_ranks, score_all_prospects
    scores = score_all_prospects(
        prospects, consensus_map,
        position_weights_override=position_weights_override,
        active_season_year=active_season_year,
        # v3.9: the run date rides along so the in-season shrink can
        # price season progress (_season_games_elapsed). Callers that
        # pass an active season year pass the same calendar they
        # derived it from; None keeps the pre-3.9 GP-only shrink.
        _today=run_date)
    # Market layer (market_blend.py, model 3.22): attaches the weekly
    # board read to every row and post-blends prospect_score with the
    # board-implied capital score at the canonical weights, unless
    # PROSPECT_MARKET_BLEND is explicitly set off. Fail-soft.
    from .market_blend import apply_market
    m = apply_market(scores, prospects, draft_year)
    print(f"[pipeline] Market layer: {m['matched']} matched "
          f"({m.get('consensus', 0)} via mock consensus), "
          f"{m['below_board']} below board, {m['blended']} blended "
          f"(enabled={m['enabled']})"
          + (f", error={m['error']}" if m["error"] else ""))
    for line in m["unmatched_high"]:
        print(f"[pipeline]   not on any board (check the name): {line}")
    # Realized capital (market_blend.py, model 3.24): once the class's
    # draft is complete, the consensus map carries actual picks - the
    # draft-complete overlay in build_consensus_from_db_entries is the
    # only writer of is_actual_pick entries - and realized capital
    # supersedes the board read above: drafted players price at their
    # actual pick, and every other scored player in the class prices
    # below the board (pick 262), exactly as the historical build
    # prices its classes. The realized blend recomputes from
    # talent_score, so no grade is ever blended twice. Pre-draft
    # classes (no is_actual_pick entries) are untouched.
    realized_picks = {
        pid: c.get("projected_pick")
        for pid, c in (consensus_map or {}).items()
        if c.get("is_actual_pick") and c.get("projected_pick")
    }
    if realized_picks:
        from .market_blend import apply_realized_market
        r = apply_realized_market(scores, prospects, realized_picks)
        print(f"[pipeline] Realized capital: {r['matched']} drafted, "
              f"{r['below_board']} below board, {r['blended']} blended "
              f"(enabled={r['enabled']})")
    # Notes v5 scout facts: appended only now, after both market
    # layers, because the draft fact reads the market fields
    # (actual pick or board reads) alongside the talent-stage
    # receipts the scores carry (split-room, missing legs,
    # stature). Then the scouting context: pool ranks computed
    # from this batch, and comparables from the historical pool
    # (fail-soft: no pool, no line). Text only: no grade field
    # changes, so the rank restamp below still runs on the same
    # numbers.
    from .prospect_model import append_scout_facts
    append_scout_facts(scores)
    from .prospect_model import append_scouting_context
    append_scouting_context(
        scores, prospects,
        comp_pool=_load_comp_pool(draft_year))
    # Rank restamp (board rank/grade alignment): apply_market has
    # overwritten prospect_score with the blended grade, so the ranks
    # score_all_prospects stamped describe the TALENT grade while
    # every surface (GRADE column, band dividers, position ranks)
    # reads the blended one. Restamp on the final scores — grades do
    # not change, ranks only. This must stay the LAST step of the
    # scoring sequence: any future layer that mutates prospect_score
    # (e.g. a realized-capital blend) belongs ABOVE this block, never
    # below it. The basis stamp tells upsert_rankings these rows'
    # history snapshots are final-grade ranks (see RANK_BASIS_FINAL).
    restamp_ranks(scores, prospects)
    for s in scores:
        s["rank_basis"] = RANK_BASIS_FINAL
    return scores


# ─────────────────────────────────────────────────────────────────────────────
# Active class detection
# ─────────────────────────────────────────────────────────────────────────────

_active_class_cache: dict = {}  # {date_str: year}

def get_active_rookie_class(today: Optional[date] = None) -> int:
    """
    Return the draft class year for rookie PROSPECTS.

    The class turns over around week 4 of the college season (Sept 20): from
    then through April the prospects are the next draft's class, and before
    that they are the most recently drafted class (dynasty rookie-draft
    season). Waiting until week 4 means the new class has a good bit of CFB
    data before it becomes the prospect class.
    """
    if today is None:
        today = date.today()

    _key = today.isoformat()
    if _key in _active_class_cache:
        return _active_class_cache[_key]

    year = today.year + 1 if (today.month, today.day) >= (9, 20) else today.year
    _active_class_cache[_key] = year
    return year


# ─────────────────────────────────────────────────────────────────────────────
# DB helpers
# ─────────────────────────────────────────────────────────────────────────────

def _db_available() -> bool:
    db_url = os.getenv("DATABASE_URL", "").strip()
    if not db_url:
        print("[_db_available] DATABASE_URL environment variable is not set")
        return False
    if any(t in db_url for t in ("USER", "PASSWORD", "HOST")):
        print("[_db_available] DATABASE_URL contains placeholder values (USER, PASSWORD, or HOST)")
        return False
    return True


def ensure_prospect_headshots(prospects: List[Dict], conn=None) -> int:
    """Fill missing headshot_url values on prospect dicts, in place.

    Every pathway that persists a prospect funnels through
    upsert_prospects (full pipeline ingestion, mock-draft creation,
    the evaluation pipeline's seed upserts, the API's single-prospect
    adds), so resolving here covers them all: a prospect who reaches
    the board through any of them gets the same ESPN roster lookup
    the pipeline's own Stage 2 fill does. Before this lived only in
    the pipeline run, prospects added by the other paths (Collin
    Dixon, 2027, via the stats/featured path) kept a NULL
    headshot_url forever and their modal fell back to initials even
    though ESPN carries their photo.

    Best-effort by design: a prospect whose DB row already has a URL
    is refilled from the DB instead of re-scraping, any lookup failure
    leaves the URL unset, and nothing here can block the write.
    PROSPECT_HEADSHOT_RESOLVE=0 disables resolution entirely.
    Returns how many dicts gained a URL.
    """
    if os.getenv("PROSPECT_HEADSHOT_RESOLVE", "1") == "0":
        return 0
    missing = [p for p in prospects if not p.get("headshot_url")]
    if not missing:
        return 0
    filled = 0
    if conn is not None:
        try:
            ids = [p.get("player_id") for p in missing if p.get("player_id")]
            if ids:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT player_id, headshot_url FROM rookie_prospects "
                        "WHERE player_id = ANY(%s) AND headshot_url IS NOT NULL",
                        (ids,),
                    )
                    known = {row["player_id"]: row["headshot_url"]
                             for row in cur.fetchall()}
                for p in missing:
                    url = known.get(p.get("player_id"))
                    if url:
                        p["headshot_url"] = url
                        filled += 1
                missing = [p for p in missing if not p.get("headshot_url")]
        except Exception as exc:
            print(f"[pipeline] Headshot DB refill skipped - "
                  f"{type(exc).__name__}: {exc}")
    if missing:
        try:
            from .espn_scraper import fetch_espn_headshots
            hs_map = fetch_espn_headshots(
                [p.get("name") or "" for p in missing],
                prospects_meta=missing,
            )
            for p in missing:
                url = (hs_map.get((p.get("name") or "").lower().strip())
                       or hs_map.get(p.get("name") or ""))
                if url:
                    p["headshot_url"] = url
                    filled += 1
        except Exception as exc:
            print(f"[pipeline] Headshot resolution skipped - "
                  f"{type(exc).__name__}: {exc}")
    return filled


def upsert_prospects(prospects: List[Dict], conn) -> int:
    from .ingestion import derive_season_dominator as _derive_season_dominator

    # Headshots for every pathway: resolve any missing URL before the
    # write (see ensure_prospect_headshots); the upsert's COALESCE
    # then never has to carry a stale NULL forward.
    ensure_prospect_headshots(prospects, conn)

    saved = 0
    with conn.cursor() as cur:
        for p in prospects:
            cur.execute(
                """
                INSERT INTO rookie_prospects
                    (player_id, sleeper_id, name, position, school, age,
                     height_inches, weight_lbs, hometown, state,
                     draft_class_year, early_declare, transfer_history,
                     headshot_url, updated_at)
                VALUES
                    (%(player_id)s, %(sleeper_id)s, %(name)s, %(position)s,
                     %(school)s, %(age)s, %(height_inches)s, %(weight_lbs)s,
                     %(hometown)s, %(state)s, %(draft_class_year)s,
                     %(early_declare)s, %(transfer_history)s,
                     %(headshot_url)s, NOW())
                ON CONFLICT (player_id) DO UPDATE SET
                    sleeper_id       = EXCLUDED.sleeper_id,
                    name             = EXCLUDED.name,
                    position         = EXCLUDED.position,
                    school           = EXCLUDED.school,
                    age              = COALESCE(EXCLUDED.age, rookie_prospects.age),
                    height_inches    = EXCLUDED.height_inches,
                    weight_lbs       = EXCLUDED.weight_lbs,
                    early_declare    = EXCLUDED.early_declare,
                    transfer_history = EXCLUDED.transfer_history,
                    headshot_url     = COALESCE(EXCLUDED.headshot_url, rookie_prospects.headshot_url),
                    updated_at       = NOW()
                """,
                {
                    "player_id":       p["player_id"],
                    "sleeper_id":      p.get("sleeper_id"),
                    "name":            p["name"],
                    "position":        p["position"],
                    "school":          p.get("school"),
                    "age":             p.get("age"),
                    "height_inches":   p.get("height_inches"),
                    "weight_lbs":      p.get("weight_lbs"),
                    "hometown":        p.get("hometown"),
                    "state":           p.get("state"),
                    "draft_class_year":p["draft_class_year"],
                    "early_declare":   p.get("early_declare", False),
                    "transfer_history":p.get("transfer_history"),
                    "headshot_url":    p.get("headshot_url"),
                },
            )
            saved += 1

            # Source data (seasons)
            for s in p.get("seasons") or []:
                # Repair on write: a season dict carrying its inputs
                # (player lines + team totals) but no dominator gets
                # the rating derived before it is persisted, so the
                # stored row never lacks a computable dominator.
                _derive_season_dominator(s, p.get("position"))
                cur.execute(
                    """
                    INSERT INTO rookie_prospect_source_data
                        (player_id, season, games_played,
                         pass_yards, pass_tds, pass_attempts, completions, interceptions,
                         rush_attempts, rush_yards, rush_tds,
                         receptions, targets, receiving_yards, receiving_tds,
                         dominator_rating, market_share_yards, market_share_tds,
                         yds_per_carry, yds_per_reception, yds_per_attempt,
                         completion_pct, td_int_ratio, team, conference,
                         team_pass_rate, team_total_yards, team_total_tds,
                         team_pass_yards, team_pass_tds, sagarin_team_rating,
                         partial_coverage, source)
                    VALUES
                        (%(player_id)s, %(season)s, %(games_played)s,
                         %(pass_yards)s, %(pass_tds)s, %(pass_attempts)s,
                         %(completions)s, %(interceptions)s,
                         %(rush_attempts)s, %(rush_yards)s, %(rush_tds)s,
                         %(receptions)s, %(targets)s, %(receiving_yards)s, %(receiving_tds)s,
                         %(dominator_rating)s, %(market_share_yards)s, %(market_share_tds)s,
                         %(yds_per_carry)s, %(yds_per_reception)s, %(yds_per_attempt)s,
                         %(completion_pct)s, %(td_int_ratio)s, %(team)s, %(conference)s,
                         %(team_pass_rate)s, %(team_total_yards)s, %(team_total_tds)s,
                         %(team_pass_yards)s, %(team_pass_tds)s, %(sagarin_team_rating)s,
                         %(partial_coverage)s, %(source)s)
                    ON CONFLICT (player_id, season, source) DO UPDATE SET
                        games_played         = COALESCE(EXCLUDED.games_played, rookie_prospect_source_data.games_played),
                        pass_yards           = EXCLUDED.pass_yards,
                        pass_tds             = EXCLUDED.pass_tds,
                        pass_attempts        = EXCLUDED.pass_attempts,
                        completions          = EXCLUDED.completions,
                        interceptions        = EXCLUDED.interceptions,
                        rush_attempts        = EXCLUDED.rush_attempts,
                        rush_yards           = EXCLUDED.rush_yards,
                        rush_tds             = EXCLUDED.rush_tds,
                        receptions           = EXCLUDED.receptions,
                        targets              = COALESCE(EXCLUDED.targets, rookie_prospect_source_data.targets),
                        receiving_yards      = EXCLUDED.receiving_yards,
                        receiving_tds        = EXCLUDED.receiving_tds,
                        dominator_rating     = COALESCE(EXCLUDED.dominator_rating, rookie_prospect_source_data.dominator_rating),
                        market_share_yards   = EXCLUDED.market_share_yards,
                        market_share_tds     = EXCLUDED.market_share_tds,
                        yds_per_carry        = EXCLUDED.yds_per_carry,
                        yds_per_reception    = EXCLUDED.yds_per_reception,
                        yds_per_attempt      = EXCLUDED.yds_per_attempt,
                        completion_pct       = EXCLUDED.completion_pct,
                        td_int_ratio         = EXCLUDED.td_int_ratio,
                        team_pass_rate       = EXCLUDED.team_pass_rate,
                        team                 = EXCLUDED.team,
                        conference           = EXCLUDED.conference,
                        team_total_yards     = COALESCE(NULLIF(EXCLUDED.team_total_yards, 0), rookie_prospect_source_data.team_total_yards),
                        team_total_tds       = COALESCE(NULLIF(EXCLUDED.team_total_tds, 0), rookie_prospect_source_data.team_total_tds),
                        team_pass_yards      = EXCLUDED.team_pass_yards,
                        team_pass_tds        = EXCLUDED.team_pass_tds,
                        sagarin_team_rating  = EXCLUDED.sagarin_team_rating,
                        partial_coverage     = EXCLUDED.partial_coverage
                    """,
                    {
                        "player_id":           p["player_id"],
                        "season":              s.get("season"),
                        "games_played":        s.get("games_played"),
                        "pass_yards":          s.get("pass_yards"),
                        "pass_tds":            s.get("pass_tds"),
                        "pass_attempts":       s.get("pass_attempts"),
                        "completions":         s.get("completions"),
                        "interceptions":       s.get("interceptions"),
                        "rush_attempts":       s.get("rush_attempts"),
                        "rush_yards":          s.get("rush_yards"),
                        "rush_tds":            s.get("rush_tds"),
                        "receptions":          s.get("receptions"),
                        "targets":             s.get("targets"),
                        "receiving_yards":     s.get("receiving_yards"),
                        "receiving_tds":       s.get("receiving_tds"),
                        "dominator_rating":    s.get("dominator_rating"),
                        "market_share_yards":  s.get("market_share_yards"),
                        "market_share_tds":    s.get("market_share_tds"),
                        "yds_per_carry":       s.get("yds_per_carry"),
                        "yds_per_reception":   s.get("yds_per_reception"),
                        "yds_per_attempt":     s.get("yds_per_attempt"),
                        "completion_pct":      s.get("completion_pct"),
                        "td_int_ratio":        s.get("td_int_ratio"),
                        "team":                s.get("team"),
                        "conference":          s.get("conference"),
                        "team_pass_rate":      s.get("team_pass_rate"),
                        "team_total_yards":    s.get("team_total_yards"),
                        "team_total_tds":      s.get("team_total_tds"),
                        "team_pass_yards":     s.get("team_pass_yards"),
                        "team_pass_tds":       s.get("team_pass_tds"),
                        "sagarin_team_rating": s.get("sagarin_team_rating"),
                        "partial_coverage":    bool(s.get("partial_coverage")),
                        "source":              s.get("source", "cfbd"),
                    },
                )

            # Athleticism
            ath = p.get("athleticism") or {}
            if ath:
                cur.execute(
                    """
                    INSERT INTO rookie_prospect_athleticism
                        (player_id, forty_yard, vertical_inches, broad_jump_in,
                         three_cone, short_shuttle, bench_reps,
                         speed_score, ras_score, source, updated_at)
                    VALUES
                        (%(player_id)s, %(forty_yard)s, %(vertical_inches)s,
                         %(broad_jump_in)s, %(three_cone)s, %(short_shuttle)s,
                         %(bench_reps)s, %(speed_score)s, %(ras_score)s,
                         %(source)s, NOW())
                    ON CONFLICT (player_id) DO UPDATE SET
                        forty_yard       = EXCLUDED.forty_yard,
                        vertical_inches  = EXCLUDED.vertical_inches,
                        broad_jump_in    = EXCLUDED.broad_jump_in,
                        three_cone       = EXCLUDED.three_cone,
                        short_shuttle    = EXCLUDED.short_shuttle,
                        bench_reps       = EXCLUDED.bench_reps,
                        speed_score      = EXCLUDED.speed_score,
                        ras_score        = EXCLUDED.ras_score,
                        updated_at       = NOW()
                    """,
                    {
                        "player_id":       p["player_id"],
                        "forty_yard":      ath.get("forty_yard"),
                        "vertical_inches": ath.get("vertical_inches"),
                        "broad_jump_in":   ath.get("broad_jump_in"),
                        "three_cone":      ath.get("three_cone"),
                        "short_shuttle":   ath.get("short_shuttle"),
                        "bench_reps":      ath.get("bench_reps"),
                        "speed_score":     ath.get("speed_score"),
                        "ras_score":       ath.get("ras_score"),
                        "source":          ath.get("source", "seed"),
                    },
                )
    return saved


def upsert_prospect_source_data(prospects: List[Dict], cfbd_stats: Dict, draft_year: int, conn) -> int:
    """
    Save college stats to rookie_prospect_source_data.

    Args:
        prospects: List of prospect dicts with player_id
        cfbd_stats: Dict of {name_key: [season_dicts]}.  Keys are
            re-keyed through ingestion.canonical_prospect_key here, and
            each prospect is looked up by the same key, so stats attach
            regardless of which spelling variant produced them
            ("Ryan Williams" stats land on the seeded
            "Ryan Coleman-Williams" row; "C.J. Carr" == "CJ Carr").
        draft_year: Draft year
        conn: Database connection
    """
    from .ingestion import canonical_prospect_key, derive_season_dominator

    # Canonical view of the stats dict; season lists that arrive under
    # two spellings of one player are merged by season year.
    stats_by_key: Dict[str, List] = {}
    for raw_key, seasons_in in (cfbd_stats or {}).items():
        ck = canonical_prospect_key(raw_key)
        if ck in stats_by_key:
            have = {s.get("season") for s in stats_by_key[ck]}
            stats_by_key[ck] = stats_by_key[ck] + [
                s for s in seasons_in if s.get("season") not in have
            ]
        else:
            stats_by_key[ck] = list(seasons_in)

    saved = 0
    with conn.cursor() as cur:
        for prospect in prospects:
            name_key = canonical_prospect_key(prospect["name"])
            seasons = stats_by_key.get(name_key, [])

            for season_data in seasons:
                # Repair on write (see upsert_prospects): derive the
                # dominator from the season's own inputs when missing.
                derive_season_dominator(season_data, prospect.get("position"))
                try:
                    # Use savepoint to allow rollback on individual errors
                    cur.execute("SAVEPOINT save_stats")
                    cur.execute(
                        """
                        INSERT INTO rookie_prospect_source_data
                            (player_id, season, games_played, pass_yards, pass_tds, pass_attempts,
                             completions, interceptions, rush_attempts, rush_yards, rush_tds,
                             receptions, targets, receiving_yards, receiving_tds,
                             dominator_rating, market_share_yards, market_share_tds,
                             yds_per_carry, yds_per_reception, yds_per_attempt,
                             completion_pct, td_int_ratio, team, conference, team_pass_rate,
                             team_total_yards, team_total_tds,
                             team_pass_yards, team_pass_tds, sagarin_team_rating,
                             partial_coverage, source)
                        VALUES
                            (%(player_id)s, %(season)s, %(games_played)s, %(pass_yards)s, %(pass_tds)s,
                             %(pass_attempts)s, %(completions)s, %(interceptions)s, %(rush_attempts)s,
                             %(rush_yards)s, %(rush_tds)s, %(receptions)s, %(targets)s,
                             %(receiving_yards)s, %(receiving_tds)s, %(dominator_rating)s,
                             %(market_share_yards)s, %(market_share_tds)s, %(yds_per_carry)s,
                             %(yds_per_reception)s, %(yds_per_attempt)s, %(completion_pct)s,
                             %(td_int_ratio)s, %(team)s, %(conference)s, %(team_pass_rate)s,
                             %(team_total_yards)s, %(team_total_tds)s,
                             %(team_pass_yards)s, %(team_pass_tds)s, %(sagarin_team_rating)s,
                             %(partial_coverage)s, %(source)s)
                        ON CONFLICT (player_id, season, source) DO UPDATE SET
                            games_played        = COALESCE(EXCLUDED.games_played, rookie_prospect_source_data.games_played),
                            pass_yards          = EXCLUDED.pass_yards,
                            pass_tds            = EXCLUDED.pass_tds,
                            pass_attempts       = EXCLUDED.pass_attempts,
                            completions         = EXCLUDED.completions,
                            interceptions       = EXCLUDED.interceptions,
                            rush_attempts       = EXCLUDED.rush_attempts,
                            rush_yards          = EXCLUDED.rush_yards,
                            rush_tds            = EXCLUDED.rush_tds,
                            receptions          = EXCLUDED.receptions,
                            targets             = COALESCE(EXCLUDED.targets, rookie_prospect_source_data.targets),
                            receiving_yards     = EXCLUDED.receiving_yards,
                            receiving_tds       = EXCLUDED.receiving_tds,
                            dominator_rating    = COALESCE(EXCLUDED.dominator_rating, rookie_prospect_source_data.dominator_rating),
                            market_share_yards  = EXCLUDED.market_share_yards,
                            market_share_tds    = EXCLUDED.market_share_tds,
                            yds_per_carry       = EXCLUDED.yds_per_carry,
                            yds_per_reception   = EXCLUDED.yds_per_reception,
                            yds_per_attempt     = EXCLUDED.yds_per_attempt,
                            completion_pct      = EXCLUDED.completion_pct,
                            td_int_ratio        = EXCLUDED.td_int_ratio,
                            team                = EXCLUDED.team,
                            conference          = EXCLUDED.conference,
                            team_pass_rate      = EXCLUDED.team_pass_rate,
                            team_total_yards    = COALESCE(NULLIF(EXCLUDED.team_total_yards, 0), rookie_prospect_source_data.team_total_yards),
                            team_total_tds      = COALESCE(NULLIF(EXCLUDED.team_total_tds, 0), rookie_prospect_source_data.team_total_tds),
                            team_pass_yards     = EXCLUDED.team_pass_yards,
                            team_pass_tds       = EXCLUDED.team_pass_tds,
                            sagarin_team_rating = EXCLUDED.sagarin_team_rating,
                            partial_coverage    = EXCLUDED.partial_coverage
                        """,
                        {
                            "player_id":           prospect["player_id"],
                            "season":              season_data.get("season"),
                            "games_played":        season_data.get("games_played"),
                            "pass_yards":          season_data.get("pass_yards"),
                            "pass_tds":            season_data.get("pass_tds"),
                            "pass_attempts":       season_data.get("pass_attempts"),
                            "completions":         season_data.get("completions"),
                            "interceptions":       season_data.get("interceptions"),
                            "rush_attempts":       season_data.get("rush_attempts"),
                            "rush_yards":          season_data.get("rush_yards"),
                            "rush_tds":            season_data.get("rush_tds"),
                            "receptions":          season_data.get("receptions"),
                            "targets":             season_data.get("targets"),
                            "receiving_yards":     season_data.get("receiving_yards"),
                            "receiving_tds":       season_data.get("receiving_tds"),
                            "dominator_rating":    season_data.get("dominator_rating"),
                            "market_share_yards":  season_data.get("market_share_yards"),
                            "market_share_tds":    season_data.get("market_share_tds"),
                            "yds_per_carry":       season_data.get("yds_per_carry"),
                            "yds_per_reception":   season_data.get("yds_per_reception"),
                            "yds_per_attempt":     season_data.get("yds_per_attempt"),
                            "completion_pct":      season_data.get("completion_pct"),
                            "td_int_ratio":        season_data.get("td_int_ratio"),
                            "team":                season_data.get("team"),
                            "conference":          season_data.get("conference"),
                            "team_pass_rate":      season_data.get("team_pass_rate"),
                            "team_total_yards":    season_data.get("team_total_yards"),
                            "team_total_tds":      season_data.get("team_total_tds"),
                            "team_pass_yards":     season_data.get("team_pass_yards"),
                            "team_pass_tds":       season_data.get("team_pass_tds"),
                            "sagarin_team_rating": season_data.get("sagarin_team_rating"),
                            "partial_coverage":    bool(season_data.get("partial_coverage")),
                            "source":              "cfbd",
                        }
                    )
                    cur.execute("RELEASE SAVEPOINT save_stats")
                    saved += 1
                except Exception as exc:
                    cur.execute("ROLLBACK TO SAVEPOINT save_stats")
                    print(f"[pipeline] Failed to save stats for {prospect['name']} season {season_data.get('season')}: {exc}")
    return saved


def upsert_prospect_athleticism(prospects: List[Dict], combine_data: Dict, conn) -> int:
    """
    Save combine data to rookie_prospect_athleticism.

    Args:
        prospects: List of prospect dicts with player_id
        combine_data: Dict of {name_lower: {athleticism: {...}, height_inches, weight_lbs}}
        conn: Database connection
    """
    saved = 0
    with conn.cursor() as cur:
        for prospect in prospects:
            name_key = prospect["name"].lower()
            data = combine_data.get(name_key, {})
            ath = data.get("athleticism", {})

            if not ath:
                continue  # Skip if no athleticism data

            try:
                # Use savepoint to allow rollback on individual errors
                cur.execute("SAVEPOINT save_combine")
                cur.execute(
                    """
                    INSERT INTO rookie_prospect_athleticism
                        (player_id, forty_yard, vertical_inches, broad_jump_in,
                         three_cone, short_shuttle, bench_reps, ras_score, source)
                    VALUES
                        (%(player_id)s, %(forty_yard)s, %(vertical_inches)s, %(broad_jump_in)s,
                         %(three_cone)s, %(short_shuttle)s, %(bench_reps)s, %(ras_score)s, 'nflverse')
                    ON CONFLICT (player_id) DO UPDATE SET
                        forty_yard = EXCLUDED.forty_yard,
                        vertical_inches = EXCLUDED.vertical_inches,
                        broad_jump_in = EXCLUDED.broad_jump_in,
                        three_cone = EXCLUDED.three_cone,
                        short_shuttle = EXCLUDED.short_shuttle,
                        bench_reps = EXCLUDED.bench_reps,
                        ras_score = EXCLUDED.ras_score,
                        updated_at = now()
                    """,
                    {
                        "player_id": prospect["player_id"],
                        "forty_yard": ath.get("forty_yard"),
                        "vertical_inches": ath.get("vertical_inches"),
                        "broad_jump_in": ath.get("broad_jump_in"),
                        "three_cone": ath.get("three_cone"),
                        "short_shuttle": ath.get("short_shuttle"),
                        "bench_reps": ath.get("bench_reps"),
                        "ras_score": ath.get("ras_score"),
                    }
                )
                cur.execute("RELEASE SAVEPOINT save_combine")
                saved += 1
            except Exception as exc:
                cur.execute("ROLLBACK TO SAVEPOINT save_combine")
                print(f"[pipeline] Failed to save combine data for {prospect['name']}: {exc}")
    return saved


def upsert_prospect_recruiting(
    recruits: List[Dict[str, Any]], prospects: List[Dict], conn, draft_year: int
) -> int:
    """
    Match 247 Composite recruits to prospects with the verified
    matcher (recruiting_matcher.py - the December standard) and save
    the matched entry per prospect to rookie_prospect_recruiting.

    Through 3.24 this was a bare exact-name join: no school check
    (namesake exposure) and no name-form handling (it missed
    Nicholas Singleton, recruited as "Nick Singleton", entirely).
    The matcher verifies identity - exact name key plus school /
    season-team corroboration, alias and punctuation-squash keys -
    and leaves the genuinely dark (JUCO routes, unrated players)
    unmatched: missing recruiting data is neutral in the model,
    never punitive, and never guessed.
    """
    from .recruiting_matcher import RecruitingMatcher, national_rank

    matcher = RecruitingMatcher(recruits, draft_year)
    saved = 0
    with conn.cursor() as cur:
        for prospect in prospects:
            best, _how = matcher.match(prospect)
            if best is None:
                continue
            try:
                cur.execute("SAVEPOINT save_recruit")
                cur.execute(
                    """
                    INSERT INTO rookie_prospect_recruiting
                        (player_id, draft_class_year, stars, composite_rating,
                         national_rank, position_rank, recruit_class_year,
                         committed_school, updated_at)
                    VALUES
                        (%(player_id)s, %(draft_class_year)s, %(stars)s, %(composite_rating)s,
                         %(national_rank)s, %(position_rank)s, %(recruit_class_year)s,
                         %(committed_school)s, now())
                    ON CONFLICT (player_id) DO UPDATE SET
                        stars              = EXCLUDED.stars,
                        composite_rating   = EXCLUDED.composite_rating,
                        national_rank      = EXCLUDED.national_rank,
                        position_rank      = EXCLUDED.position_rank,
                        recruit_class_year = EXCLUDED.recruit_class_year,
                        committed_school   = EXCLUDED.committed_school,
                        updated_at         = now()
                    """,
                    {
                        "player_id": prospect["player_id"],
                        "draft_class_year": draft_year,
                        "stars": best.get("stars"),
                        "composite_rating": best.get("rating"),
                        "national_rank": national_rank(best),
                        "position_rank": best.get("_position_rank"),
                        "recruit_class_year": best.get("recruit_year"),
                        "committed_school": best.get("committed_school")
                        or best.get("committed_to"),
                    },
                )
                cur.execute("RELEASE SAVEPOINT save_recruit")
                saved += 1
            except Exception as exc:
                cur.execute("ROLLBACK TO SAVEPOINT save_recruit")
                print(f"[pipeline] Failed to save recruiting data for {prospect.get('name')}: {exc}")
    return saved


# ─────────────────────────────────────────────────────────────────────────────
# Recruiting coverage (model 3.25, the systemic half of the R fix)
#
# Why this exists: through 3.24 the recruiting attach (Stage 2b)
# only ever ran inside a staged run for the ACTIVE class, and it
# skipped whenever any row already existed for the class. The 2026
# class was built in April 2026, before the current Stage 2b form
# existed; after the September rollover no run ever targeted it
# again, and nothing anywhere verified that a class actually HAS
# recruiting rows - so all 189 of its prospects were graded with
# the recruiting leg dark and nobody was told. The functions below
# make the attach runnable for any class, check coverage for every
# class that has rankings, and make a zero-row attach for a
# populated class raise instead of failing soft.
# ─────────────────────────────────────────────────────────────────────────────

RECRUITING_COVERAGE_FLOOR = 0.5


def attach_recruiting_for_class(
    draft_year: int, prospects: List[Dict], conn
) -> int:
    """Fetch (widened draft-7..-3 window) and attach recruiting for
    ONE class - any class, not just the active one. Returns the
    rows saved.

    Raises RuntimeError when the class has prospects but the attach
    saves zero rows: a silent zero-row attach is exactly how the
    2026 class went dark, so it is loud now."""
    from .ingestion import fetch_cfbd_recruiting

    recruits = fetch_cfbd_recruiting(draft_year)
    saved = upsert_prospect_recruiting(recruits, prospects, conn, draft_year)
    if prospects and saved == 0:
        raise RuntimeError(
            f"[pipeline] Recruiting attach for class {draft_year} saved "
            f"0 rows for {len(prospects)} prospects "
            f"({len(recruits)} recruits fetched) - refusing to let the "
            f"class grade with the recruiting leg silently dark")
    print(f"[pipeline] Recruiting attach for class {draft_year}: "
          f"saved {saved} rows for {len(prospects)} prospects")
    return saved


def recruiting_coverage(draft_year: int, conn) -> tuple:
    """(covered, total) for a class: rookie_prospect_recruiting
    rows over rookie_prospects rows."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) AS count FROM rookie_prospects "
            "WHERE draft_class_year = %s",
            (draft_year,),
        )
        total = cur.fetchone()["count"]
        cur.execute(
            "SELECT COUNT(*) AS count FROM rookie_prospect_recruiting "
            "WHERE draft_class_year = %s",
            (draft_year,),
        )
        covered = cur.fetchone()["count"]
    return covered, total


def ensure_recruiting_coverage(conn) -> Dict[int, int]:
    """Coverage sweep: every class WITH rankings but recruiting
    coverage below RECRUITING_COVERAGE_FLOOR gets the attach run
    for it - prospects loaded from the DB, so season-team
    corroboration has its full evidence - however old the class
    is. Returns {draft_year: rows_saved} for the classes topped
    up. A zero-row attach raises (see attach_recruiting_for_class);
    the sweep does not swallow it."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT draft_class_year FROM rookie_rankings "
            "ORDER BY draft_class_year")
        years = [row["draft_class_year"] for row in cur.fetchall()]
    topped_up: Dict[int, int] = {}
    for year in years:
        covered, total = recruiting_coverage(year, conn)
        if not total:
            continue
        if covered / total >= RECRUITING_COVERAGE_FLOOR:
            continue
        print(f"[pipeline] Recruiting coverage for class {year}: "
              f"{covered}/{total} below the "
              f"{RECRUITING_COVERAGE_FLOOR:.0%} floor - running attach")
        prospects = load_prospects_from_db(year, conn)
        topped_up[year] = attach_recruiting_for_class(year, prospects, conn)
    return topped_up


def upsert_prospect_wepa(
    wepa_data: Dict[str, Dict[int, Dict[str, Any]]], prospects: List[Dict], conn
) -> int:
    """
    Save opponent-adjusted WEPA metrics to rookie_prospect_wepa, matched by
    normalized name. Raw payloads are stored as JSONB for inspection; the
    normalized adj_efficiency_score (when present) feeds the efficiency blend.
    """
    import json as _json
    from .ingestion import normalize_name

    saved = 0
    by_name = {normalize_name(p.get("name", "")): p["player_id"] for p in prospects}

    with conn.cursor() as cur:
        for name_lower, by_year in wepa_data.items():
            player_id = by_name.get(name_lower)
            if not player_id:
                continue
            for season, rec in by_year.items():
                try:
                    cur.execute("SAVEPOINT save_wepa")
                    cur.execute(
                        """
                        INSERT INTO rookie_prospect_wepa
                            (player_id, season, wepa_type, adj_efficiency_score, metrics)
                        VALUES
                            (%(player_id)s, %(season)s, %(wepa_type)s,
                             %(adj_efficiency_score)s, %(metrics)s)
                        ON CONFLICT (player_id, season, wepa_type) DO UPDATE SET
                            adj_efficiency_score = EXCLUDED.adj_efficiency_score,
                            metrics              = EXCLUDED.metrics
                        """,
                        {
                            "player_id": player_id,
                            "season": season,
                            "wepa_type": rec.get("wepa_type"),
                            "adj_efficiency_score": rec.get("adj_efficiency_score"),
                            "metrics": _json.dumps(rec.get("raw") or {}),
                        },
                    )
                    cur.execute("RELEASE SAVEPOINT save_wepa")
                    saved += 1
                except Exception as exc:
                    cur.execute("ROLLBACK TO SAVEPOINT save_wepa")
                    print(f"[pipeline] Failed to save WEPA data for {name_lower} {season}: {exc}")
    return saved


def upsert_team_context(
    context: Dict[tuple, Dict[str, Any]], conn
) -> int:
    """
    Save per-school/per-season SP+ and 247 Team Talent Composite to
    rookie_team_context. Keyed {(school_lower, season)}; the API's school
    name is stored verbatim and matched case-insensitively at read time.
    """
    saved = 0
    with conn.cursor() as cur:
        for (school, season), vals in context.items():
            try:
                cur.execute("SAVEPOINT save_tctx")
                cur.execute(
                    """
                    INSERT INTO rookie_team_context
                        (school, season, sp_rating, sp_offense, sp_defense,
                         sp_sos, talent_composite)
                    VALUES
                        (%(school)s, %(season)s, %(sp_rating)s, %(sp_offense)s,
                         %(sp_defense)s, %(sp_sos)s, %(talent_composite)s)
                    ON CONFLICT (school, season) DO UPDATE SET
                        sp_rating        = EXCLUDED.sp_rating,
                        sp_offense       = EXCLUDED.sp_offense,
                        sp_defense       = EXCLUDED.sp_defense,
                        sp_sos           = EXCLUDED.sp_sos,
                        talent_composite = EXCLUDED.talent_composite
                    """,
                    {
                        "school": school,
                        "season": season,
                        "sp_rating": vals.get("sp_rating"),
                        "sp_offense": vals.get("sp_offense"),
                        "sp_defense": vals.get("sp_defense"),
                        "sp_sos": vals.get("sp_sos"),
                        "talent_composite": vals.get("talent"),
                    },
                )
                cur.execute("RELEASE SAVEPOINT save_tctx")
                saved += 1
            except Exception as exc:
                cur.execute("ROLLBACK TO SAVEPOINT save_tctx")
                print(f"[pipeline] Failed to save team context for {school} {season}: {exc}")
    return saved


def upsert_mock_entries_from_scraped(scraped_picks: List[Dict], draft_year: int, conn) -> int:
    """
    Save scraped mock draft entries to rookie_mock_draft_entries.

    Args:
        scraped_picks: List of dicts from scraper with player_name, position, etc.
        draft_year: Draft year
        conn: Database connection
    """
    from .mock_draft_consensus import player_id_for

    saved = 0
    skipped = 0

    with conn.cursor() as cur:
        # Resolve minted ids to the store's own id per player: the
        # EXISTS gate below compares exact strings, and a class
        # seeded in another id dialect (2027's lowercase seed ids)
        # otherwise has every entry silently skipped.
        try:
            resolve = _stored_id_resolver(cur, draft_year)
        except Exception as exc:
            print(f"[pipeline] Mock entry id resolution unavailable - "
                  f"{type(exc).__name__}: {exc}; using minted ids")
            resolve = lambda pid: pid  # noqa: E731
        for pick in scraped_picks:
            player_name = pick.get("player_name", "").strip()
            if not player_name:
                continue

            # Generate player_id, resolved to the stored form
            player_id = resolve(player_id_for(draft_year, player_name))
            if player_id is None:
                skipped += 1
                continue

            try:
                # Use savepoint to allow rollback on individual errors
                cur.execute("SAVEPOINT save_mock")
                cur.execute(
                    """
                    INSERT INTO rookie_mock_draft_entries
                        (player_id, draft_class_year, source_name, source_url,
                         projected_round, projected_pick, mock_date, analyst_name)
                    SELECT %(player_id)s, %(draft_class_year)s, %(source_name)s, %(source_url)s,
                           %(projected_round)s, %(projected_pick)s, %(mock_date)s, %(analyst_name)s
                    WHERE EXISTS (
                        SELECT 1 FROM rookie_prospects WHERE player_id = %(player_id)s
                    )
                    ON CONFLICT DO NOTHING
                    """,
                    {
                        "player_id": player_id,
                        "draft_class_year": draft_year,
                        "source_name": pick.get("source", "Unknown"),
                        "source_url": pick.get("source_url"),
                        "projected_round": pick.get("projected_round"),
                        "projected_pick": pick.get("projected_pick"),
                        "mock_date": pick.get("mock_date"),
                        "analyst_name": pick.get("analyst_name"),
                    },
                )
                if cur.rowcount > 0:
                    saved += 1
                else:
                    skipped += 1
                cur.execute("RELEASE SAVEPOINT save_mock")
            except Exception as exc:
                cur.execute("ROLLBACK TO SAVEPOINT save_mock")
                print(f"[pipeline] Failed to save mock entry for {player_name}: {exc}")
                skipped += 1

    if skipped > 0:
        print(f"[pipeline] Skipped {skipped} mock entries (player not in prospects table)")

    return saved


def upsert_mock_entries(draft_year: int, conn) -> int:
    """Write mock draft entries to rookie_mock_draft_entries.

    Scrapes individual mocks from CBS Sports and other sources, then upserts to DB.
    Only inserts entries whose player_id already exists in rookie_prospects
    (FK constraint) - players not yet persisted are silently skipped.
    """
    from .mock_draft_consensus import get_seed_mocks
    from .mock_draft_scraper import scrape_individual_mocks
    from .pfn_scraper import scrape_pfn_mock_consensus

    # Get seed mocks (if any)
    seed_entries = get_seed_mocks(draft_year)

    # Scrape individual analyst mocks
    scraped_picks = scrape_individual_mocks(draft_year)
    
    # Scrape PFN position consensus data
    pfn_picks = scrape_pfn_mock_consensus(draft_year)
    scraped_picks.extend(pfn_picks)

    # Convert scraped picks to entry format with player_ids
    from .mock_draft_consensus import player_id_for
    scraped_entries = []
    for pick in scraped_picks:
        player_name = pick.get("player_name", "").strip()
        if not player_name:
            continue

        # Generate player_id using same format as prospects
        player_id = player_id_for(draft_year, player_name)

        scraped_entries.append({
            "player_id": player_id,
            "source_name": pick.get("source", "Unknown"),
            "source_url": pick.get("source_url"),
            "projected_round": pick.get("projected_round"),
            "projected_pick": pick.get("projected_pick"),
            "mock_date": pick.get("mock_date"),
            "analyst_name": pick.get("analyst_name"),
        })

    # Combine seed and scraped entries
    all_entries = seed_entries + scraped_entries
    print(f"[pipeline] Upserting {len(all_entries)} mock entries ({len(seed_entries)} seed + {len(scraped_entries)} scraped)")

    saved = 0
    skipped = 0

    with conn.cursor() as cur:
        # Resolve minted ids to the store's own id per player: the
        # EXISTS gate below compares exact strings, and a class
        # seeded in another id dialect (2027's lowercase seed ids)
        # otherwise has every entry silently skipped.
        try:
            resolve = _stored_id_resolver(cur, draft_year)
        except Exception as exc:
            print(f"[pipeline] Mock entry id resolution unavailable - "
                  f"{type(exc).__name__}: {exc}; using minted ids")
            resolve = lambda pid: pid  # noqa: E731
        for e in all_entries:
            stored_pid = resolve(e["player_id"])
            if stored_pid is None:
                skipped += 1
                continue
            e = {**e, "player_id": stored_pid}
            try:
                cur.execute(
                    """
                    INSERT INTO rookie_mock_draft_entries
                        (player_id, draft_class_year, source_name, source_url,
                         projected_round, projected_pick, mock_date, analyst_name)
                    SELECT %(player_id)s, %(draft_class_year)s, %(source_name)s, %(source_url)s,
                           %(projected_round)s, %(projected_pick)s, %(mock_date)s, %(analyst_name)s
                    WHERE EXISTS (
                        SELECT 1 FROM rookie_prospects WHERE player_id = %(player_id)s
                    )
                    ON CONFLICT DO NOTHING
                    """,
                    {
                        "player_id":        e["player_id"],
                        "draft_class_year": draft_year,
                        "source_name":      e.get("source_name", "Unknown"),
                        "source_url":       e.get("source_url"),
                        "projected_round":  e.get("projected_round"),
                        "projected_pick":   e.get("projected_pick"),
                        "mock_date":        e.get("mock_date"),
                        "analyst_name":     e.get("analyst_name"),
                    },
                )
                if cur.rowcount > 0:
                    saved += 1
                else:
                    skipped += 1
            except Exception as exc:
                print(f"[pipeline] Failed to insert mock entry for {e.get('player_id')}: {exc}")
                skipped += 1
                continue

    if skipped > 0:
        print(f"[pipeline] Skipped {skipped} mock entries (player not in prospects table)")

    return saved


# ─────────────────────────────────────────────────────────────────────────────
# Post-draft: actual pick data
# ─────────────────────────────────────────────────────────────────────────────

def is_draft_complete(draft_year: int, conn=None) -> bool:
    """
    Return True if the NFL Draft for draft_year has already occurred.

    Priority:
    1. rookie_active_class.draft_date (explicit DB record)
    2. rookie_prospects table has any draft_confirmed=TRUE rows
    3. Fallback: today > April 28 of draft_year (typical draft end)
    """
    today = date.today()

    if conn is not None:
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT draft_date FROM rookie_active_class WHERE draft_class_year = %s",
                    (draft_year,),
                )
                row = cur.fetchone()
            if row and row["draft_date"]:
                draft_date = row["draft_date"]
                if isinstance(draft_date, str):
                    from datetime import datetime as _dt
                    draft_date = _dt.strptime(draft_date[:10], "%Y-%m-%d").date()
                return today >= draft_date
        except Exception:
            logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

        # Check if any actual picks are already stored
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM rookie_prospects WHERE draft_class_year = %s AND draft_confirmed = TRUE LIMIT 1",
                    (draft_year,),
                )
                if cur.fetchone():
                    return True
        except Exception:
            logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

    # Fallback: NFL Draft starts late April and lasts ~2 days (rounds 1-7)
    # April 26 is a safe cutoff - the draft is over by then in any recent year.
    typical_draft_end = date(draft_year, 4, 26)
    return today >= typical_draft_end


def fetch_nflverse_draft_picks(draft_year: int) -> List[Dict[str, Any]]:
    """
    Fetch actual NFL draft picks from nflverse open-data CSV.

    Returns list of dicts with keys:
        player_name, position, pick, round, nfl_team, season
    Returns [] on failure so the pipeline degrades gracefully.
    """
    import csv
    import io
    try:
        import urllib.request
        url = "https://github.com/nflverse/nflverse-data/releases/download/draft_picks/draft_picks.csv"
        with urllib.request.urlopen(url, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
    except Exception as exc:
        print(f"[pipeline] Could not fetch nflverse draft CSV: {exc}")
        return []

    picks = []
    reader = csv.DictReader(io.StringIO(raw))
    for row in reader:
        try:
            season = int(row.get("season") or 0)
        except (ValueError, TypeError):
            continue
        if season != draft_year:
            continue

        try:
            pick_num = int(row.get("pick") or 0)
            rnd      = int(row.get("round") or 0)
        except (ValueError, TypeError):
            continue

        if pick_num <= 0:
            continue

        picks.append({
            "player_name": (row.get("full_name") or row.get("pfr_player_name") or "").strip(),
            "position":    (row.get("position") or "").upper().strip(),
            "pick":        pick_num,
            "round":       rnd,
            "nfl_team":    (row.get("team") or "").strip(),
            "season":      season,
        })

    print(f"[pipeline] Fetched {len(picks)} actual {draft_year} draft picks from nflverse")
    return picks


def upsert_actual_draft_picks(picks: List[Dict[str, Any]], draft_year: int, conn) -> int:
    """
    Write actual draft results into rookie_prospects
    (actual_pick, actual_round, actual_nfl_team, draft_confirmed).

    Matches on name fuzzy-equality (lowercased, suffix-stripped).
    Only updates prospects already in rookie_prospects for this draft class.
    """
    import re

    def _norm(name: str) -> str:
        n = name.lower().strip()
        n = re.sub(r"[\s,]+(jr\.?|sr\.?|ii|iii|iv|v\.?)$", "", n).strip()
        return re.sub(r"[^a-z\s]", "", n).strip()

    # Load existing prospects so we can match by name
    with conn.cursor() as cur:
        cur.execute(
            "SELECT player_id, name FROM rookie_prospects WHERE draft_class_year = %s",
            (draft_year,),
        )
        existing = {_norm(row["name"]): row["player_id"] for row in cur.fetchall()}

    updated = 0
    with conn.cursor() as cur:
        for pick in picks:
            norm = _norm(pick["player_name"])
            pid  = existing.get(norm)
            if not pid:
                continue   # not a tracked prospect - skip (undrafted / other class)

            cur.execute(
                """
                UPDATE rookie_prospects
                SET actual_pick      = %(pick)s,
                    actual_round     = %(round)s,
                    actual_nfl_team  = %(nfl_team)s,
                    draft_confirmed  = TRUE,
                    updated_at       = NOW()
                WHERE player_id = %(player_id)s
                """,
                {
                    "pick":      pick["pick"],
                    "round":     pick["round"],
                    "nfl_team":  pick["nfl_team"],
                    "player_id": pid,
                },
            )
            updated += cur.rowcount

    print(f"[pipeline] Updated actual draft picks for {updated} prospects")
    return updated


def load_actual_picks_from_db(draft_year: int, conn) -> Dict[str, Dict[str, Any]]:
    """
    Return a map of player_id → actual pick info for all prospects with confirmed picks.
    Only returns rows where draft_confirmed = TRUE.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT player_id, position, name,
                   actual_pick, actual_round, actual_nfl_team
            FROM   rookie_prospects
            WHERE  draft_class_year = %s
              AND  draft_confirmed  = TRUE
              AND  actual_pick IS NOT NULL
            """,
            (draft_year,),
        )
        rows = cur.fetchall()

    result: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        result[row["player_id"]] = {
            "player_id":   row["player_id"],
            "position":    row["position"] or "WR",
            "name":        row["name"],
            "actual_pick": int(row["actual_pick"]),
            "actual_round":int(row["actual_round"] or ((int(row["actual_pick"]) - 1) // 32) + 1),
            "nfl_team":    row["actual_nfl_team"],
        }

    return result


def _stored_id_resolver(cur, draft_year: int):
    """Resolve candidate player_ids to the prospect store's own id
    for that player, for one draft class.

    The store's id dialect is whatever the player's original writer
    used: the 2027 seed class carries the bundled seed file's
    lowercase ids, while intake/discovery write the canonical
    uppercase mint. A candidate matching a stored id exactly wins;
    otherwise a case-insensitive match on the full id resolves to
    the stored form; anything else resolves to None (no such
    player). Writers of prospect-keyed rows (mock entries,
    consensus) resolve through this so a row can never be persisted
    under an id that joins to nobody — the failure mode that
    silently dropped every scraped mock entry for the 2027 seed
    class (its EXISTS gate compared the uppercase mint against
    lowercase stored ids and skipped every one)."""
    import re
    cur.execute(
        "SELECT player_id FROM rookie_prospects WHERE draft_class_year = %s",
        (draft_year,))
    exact = set()
    folded = {}
    squashed = {}
    squashed_collisions = set()
    for row in cur.fetchall():
        pid = row["player_id"] if isinstance(row, dict) else row[0]
        if not pid:
            continue
        exact.add(pid)
        folded.setdefault(str(pid).lower(), pid)
        # Punctuation-insensitive fold: the seed dialect also drops
        # apostrophes the canonical slug splits on (the seed stores
        # 'treydez_green'; the mint produces 'TREY_DEZ_GREEN'). A
        # squashed key that two stored ids share is dropped from
        # the map rather than resolved arbitrarily.
        key = re.sub(r"[^a-z0-9]", "", str(pid).lower())
        if key in squashed and squashed[key] != pid:
            squashed_collisions.add(key)
        else:
            squashed[key] = pid
    for key in squashed_collisions:
        squashed.pop(key, None)

    def resolve(player_id):
        if not player_id:
            return None
        if player_id in exact:
            return player_id
        hit = folded.get(str(player_id).lower())
        if hit:
            return hit
        return squashed.get(re.sub(r"[^a-z0-9]", "", str(player_id).lower()))

    return resolve


def build_seed_consensus(prospects: List[Dict]) -> Dict[str, Dict]:
    """
    Fallback draft-capital consensus from the bundled seed's projected picks.
    Used when no mock data exists (e.g. Sportradar trial, no Playwright).
    DB-built consensus always wins; this only fills gaps. Marked clearly as
    seed-derived with low confidence.

    Model 3.29: seed entries are RUN-LOCAL ONLY. They carry
    num_mocks_used = 0, and upsert_mock_consensus never persists
    them: a player with no real mock entries gets NO consensus row,
    so a seed pick can never be displayed as a projection or priced
    as a market read (market_blend.latest_consensus_picks filters
    to entry-backed rows for the same reason).
    """
    from .mock_draft_consensus import pick_to_draft_capital_score, player_id_for
    consensus: Dict[str, Dict] = {}
    for p in prospects:
        pick = p.get("projected_pick")
        if not pick:
            continue
        # Mint the key from name + class year; never trust the seed
        # file's stored player_id verbatim. The file's id dialect is
        # its own (the 2027 seed writes lowercase ids), and a copied
        # key unjoins the moment the file's dialect and the prospect
        # store's diverge. The minted key is resolved to the store's
        # own id before scoring and persisting
        # (build_consensus_from_db_entries / upsert_mock_consensus).
        pid = None
        if p.get("name") and p.get("draft_class_year"):
            try:
                pid = player_id_for(int(p["draft_class_year"]), p["name"])
            except (TypeError, ValueError):
                pid = None
        if not pid:
            pid = (p.get("player_id") or "").strip() or None
        if not pid:
            continue
        try:
            pick = int(pick)
        except (TypeError, ValueError):
            continue
        position = (p.get("position") or "WR").upper()
        consensus[pid] = {
            "player_name": p.get("name") or pid,
            "position": position,
            "school": p.get("school") or "",
            "projected_round": ((pick - 1) // 32) + 1,
            "projected_pick": pick,
            "projected_pick_low": pick,
            "projected_pick_high": pick,
            "projected_draft_capital_score": pick_to_draft_capital_score(pick, position),
            "num_mocks_used": 0,
            "consensus_confidence": 40.0,
            "mock_sources": ["seed_consensus"],
            "is_actual_pick": False,
        }
    if consensus:
        print(f"[pipeline] Seed consensus: {len(consensus)} prospects with projected picks")
    return consensus


def build_consensus_from_db_entries(draft_year: int, conn) -> Dict[str, Dict]:
    """
    Aggregate per-analyst rows from rookie_mock_draft_entries into a consensus
    map.  If the draft is complete, actual picks overlay the mock consensus
    with full confidence (100) and is_actual_pick=True.

    Pre-draft: uses mock medians + stdev-based confidence.
    Post-draft: actual picks replace projections for drafted players; undrafted
    prospects remain at their final mock consensus with is_actual_pick=False.

    Returns {} if no data exists at all.
    """
    from .mock_draft_consensus import pick_to_draft_capital_score

    # ── Step 1: build mock consensus from stored entries ──────────────────────
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                e.player_id,
                e.draft_class_year,
                p.name,
                p.position,
                p.school,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY e.projected_pick) AS median_pick,
                MIN(e.projected_pick)  AS pick_low,
                MAX(e.projected_pick)  AS pick_high,
                COUNT(*)               AS num_mocks,
                STDDEV(e.projected_pick) AS pick_stdev,
                ARRAY_AGG(DISTINCT COALESCE(e.analyst_name, e.source_name)
                          ORDER BY COALESCE(e.analyst_name, e.source_name)) AS sources
            FROM rookie_mock_draft_entries e
            JOIN rookie_prospects p ON p.player_id = e.player_id
            WHERE e.draft_class_year = %(year)s
            GROUP BY e.player_id, e.draft_class_year, p.name, p.position, p.school
            """,
            {"year": draft_year},
        )
        rows = cur.fetchall()

    def _int(v, default=0):
        try:
            return int(round(float(v))) if v is not None else default
        except (TypeError, ValueError):
            return default

    def _float(v, default=0.0):
        try:
            return float(v) if v is not None else default
        except (TypeError, ValueError):
            return default

    consensus_map: Dict[str, Dict] = {}
    for row in rows:
        pid         = row["player_id"]
        median_pick = _int(row["median_pick"], 300)
        pick_low    = _int(row["pick_low"],    median_pick)
        pick_high   = _int(row["pick_high"],   median_pick)
        num_mocks   = _int(row["num_mocks"],   1)
        stdev       = _float(row["pick_stdev"], 0.0)
        sources     = [s for s in (row["sources"] or []) if s]

        if num_mocks >= 2 and stdev > 0:
            confidence = round(max(40.0, 100.0 - stdev * 5.0), 1)
        elif num_mocks == 1:
            confidence = 55.0
        else:
            confidence = 100.0

        position = row["position"] or "WR"
        consensus_map[pid] = {
            "player_name":                  row["name"] or pid,
            "position":                     position,
            "school":                       row["school"] or "",
            "projected_round":              ((median_pick - 1) // 32) + 1,
            "projected_pick":               median_pick,
            "projected_pick_low":           pick_low,
            "projected_pick_high":          pick_high,
            "projected_draft_capital_score": pick_to_draft_capital_score(median_pick, position),
            "num_mocks_used":               num_mocks,
            "consensus_confidence":         confidence,
            "mock_sources":                 sources,
            "is_actual_pick":               False,
        }

    # ── Step 2: overlay actual picks post-draft ────────────────────────────
    if is_draft_complete(draft_year, conn):
        actual_picks = load_actual_picks_from_db(draft_year, conn)
        n_actual = 0
        for pid, ap in actual_picks.items():
            position = ap["position"]
            pick     = ap["actual_pick"]
            rnd      = ap["actual_round"]
            dc_score = pick_to_draft_capital_score(pick, position)

            # Overlay on top of mock entry (or create new entry if player
            # wasn't in any mock - e.g. undrafted players won't appear here)
            existing = consensus_map.get(pid, {})
            consensus_map[pid] = {
                "player_name":                  ap["name"],
                "position":                     position,
                "school":                       existing.get("school", ""),
                "projected_round":              rnd,
                "projected_pick":               pick,
                "projected_pick_low":           pick,   # exact - no range
                "projected_pick_high":          pick,
                "projected_draft_capital_score": dc_score,
                "num_mocks_used":               existing.get("num_mocks_used", 0),
                "consensus_confidence":         100.0,  # actual pick = certainty
                "mock_sources":                 existing.get("mock_sources", []),
                "is_actual_pick":               True,
                "actual_nfl_team":              ap.get("nfl_team"),
            }
            n_actual += 1

        if n_actual:
            print(f"[pipeline] Post-draft: overlaid {n_actual} actual picks (draft complete)")

    # ── Step 3: seed fallback (pre-draft only) ─────────────────────────────
    # When no mock data exists (no Playwright, Sportradar trial), fill gaps
    # from the bundled seed's consensus projected picks. DB entries win.
    # The fill is run-local (notes/context only): seed entries carry
    # num_mocks_used = 0 and upsert_mock_consensus drops them, so no
    # seed pick is ever persisted as a consensus row (model 3.29).
    if not is_draft_complete(draft_year, conn):
        try:
            from .ingestion import get_seed_prospects
            seed_consensus = build_seed_consensus(get_seed_prospects(draft_year))
            added = 0
            for pid, entry in seed_consensus.items():
                if pid not in consensus_map:
                    consensus_map[pid] = entry
                    added += 1
            if added:
                print(f"[pipeline] Seed consensus filled {added} prospects with projected picks")
        except Exception as exc:
            print(f"[pipeline] Seed consensus fallback failed - {type(exc).__name__}: {exc}")

    # ── Step 4: resolve every key to the prospect store's own id ──
    # Entry-derived and actual-pick keys already carry stored ids
    # (they come from a join / the prospects table), so they pass
    # through untouched; seed-fallback keys were minted from names
    # and may sit in the other id dialect. A minted key whose
    # resolved form is already present loses (real data — entries
    # or actual picks — outranks the seed fallback). An
    # unresolvable key is left in place here; upsert_mock_consensus
    # drops it with a warning rather than persisting a row that
    # joins to nobody.
    try:
        with conn.cursor() as cur:
            resolve = _stored_id_resolver(cur, draft_year)
        remapped: Dict[str, Dict] = {}
        for pid, entry in consensus_map.items():
            stored = resolve(pid)
            if stored is None or stored == pid:
                remapped.setdefault(pid, entry)
            elif stored not in consensus_map and stored not in remapped:
                remapped[stored] = entry
        consensus_map = remapped
    except Exception as exc:
        print(f"[pipeline] Consensus id resolution failed - {type(exc).__name__}: {exc}")

    return consensus_map


def upsert_mock_consensus(consensus_map: Dict[str, Dict], draft_year: int, conn) -> int:
    import json as _json
    from decimal import Decimal as _Decimal

    def _safe_dumps(obj):
        if isinstance(obj, _Decimal):
            return int(obj) if obj == obj.to_integral_value() else float(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    saved = 0
    skipped = 0
    skipped_seed = 0
    with conn.cursor() as cur:
        # Final write guard: persist every row under the prospect
        # store's own id for that player, and drop any key that
        # resolves to no stored prospect. A consensus row under an
        # unresolved id joins to nobody and silently suppresses the
        # player's projected pick everywhere it is displayed.
        try:
            resolve = _stored_id_resolver(cur, draft_year)
        except Exception as exc:
            print(f"[pipeline] Consensus id resolution unavailable - "
                  f"{type(exc).__name__}: {exc}; writing keys as given")
            resolve = lambda pid: pid  # noqa: E731
        for pid, c in consensus_map.items():
            # Model 3.29: a seed-fallback entry (no mock entries
            # behind it, and not an actual pick) is never persisted:
            # a player with no entries gets NO consensus row, so a
            # seed pick can never be displayed or priced as a market
            # read. Actual-pick overlays carry is_actual_pick=True
            # and persist regardless of their mock count.
            if not c.get("is_actual_pick") and not (c.get("num_mocks_used") or 0):
                skipped_seed += 1
                continue
            stored_pid = resolve(pid)
            if stored_pid is None:
                print(f"[pipeline] Dropping consensus for {pid}: no matching "
                      f"prospect in the {draft_year} store")
                skipped += 1
                continue
            pid = stored_pid
            try:
                cur.execute("SAVEPOINT save_consensus")
                cur.execute(
                    """
                    INSERT INTO rookie_mock_draft_consensus
                        (player_id, draft_class_year, projected_round, projected_pick,
                         projected_pick_low, projected_pick_high,
                         projected_draft_capital_score, num_mocks_used,
                         consensus_confidence, mock_sources, calculated_at)
                    VALUES
                        (%(player_id)s, %(draft_class_year)s, %(projected_round)s,
                         %(projected_pick)s, %(projected_pick_low)s, %(projected_pick_high)s,
                         %(projected_draft_capital_score)s, %(num_mocks_used)s,
                         %(consensus_confidence)s, %(mock_sources)s::jsonb, NOW())
                    ON CONFLICT (player_id) DO UPDATE SET
                        projected_round               = EXCLUDED.projected_round,
                        projected_pick                = EXCLUDED.projected_pick,
                        projected_pick_low            = EXCLUDED.projected_pick_low,
                        projected_pick_high           = EXCLUDED.projected_pick_high,
                        projected_draft_capital_score = EXCLUDED.projected_draft_capital_score,
                        num_mocks_used                = EXCLUDED.num_mocks_used,
                        consensus_confidence          = EXCLUDED.consensus_confidence,
                        mock_sources                  = EXCLUDED.mock_sources::jsonb,
                        calculated_at                 = NOW()
                    """,
                    {
                        "player_id":                    pid,
                        "draft_class_year":             draft_year,
                        "projected_round":              c.get("projected_round"),
                        "projected_pick":               c.get("projected_pick"),
                        "projected_pick_low":           c.get("projected_pick_low"),
                        "projected_pick_high":          c.get("projected_pick_high"),
                        "projected_draft_capital_score":c.get("projected_draft_capital_score"),
                        "num_mocks_used":               c.get("num_mocks_used"),
                        "consensus_confidence":         c.get("consensus_confidence"),
                        "mock_sources":                 _json.dumps(c.get("mock_sources") or [], default=_safe_dumps),
                    },
                )
                row_count = cur.rowcount
                cur.execute("RELEASE SAVEPOINT save_consensus")
                saved += max(row_count, 1)  # rowcount=1 insert or update; treat 0 as 1 for upserts
            except Exception as exc:
                cur.execute("ROLLBACK TO SAVEPOINT save_consensus")
                print(f"[pipeline] Failed to upsert consensus for {pid}: {exc}")
                skipped += 1

    if skipped:
        print(f"[pipeline] Skipped {skipped} consensus entries (see errors above)")
    if skipped_seed:
        print(f"[pipeline] Skipped {skipped_seed} seed-only consensus "
              f"entries (never persisted, model 3.29)")
    return saved


_HISTORY_RANK_BASIS_CACHE: Dict[str, bool] = {}


def _history_rank_basis_supported(cur) -> bool:
    """Whether rookie_value_history has the rank_basis column yet
    (migration 072). Probed once per process, following the repo's
    pre-migration fallback pattern (cf. migration 071): on a database
    that has not reached 072 the history INSERT keeps its legacy
    shape and the rows simply stay basis-less (NULL), which the
    rank-delta lookup treats as unusable baselines — the safe side.
    """
    if "ok" not in _HISTORY_RANK_BASIS_CACHE:
        try:
            cur.execute(
                """SELECT 1 FROM information_schema.columns
                   WHERE table_name = 'rookie_value_history'
                     AND column_name = 'rank_basis'""")
            _HISTORY_RANK_BASIS_CACHE["ok"] = cur.fetchone() is not None
        except Exception:
            _HISTORY_RANK_BASIS_CACHE["ok"] = False
    return _HISTORY_RANK_BASIS_CACHE["ok"]


def upsert_rankings(scores: List[Dict], values: List[Dict], conn) -> int:
    """Merge score + value dicts and upsert into rookie_rankings.

    Priority: model_values > calculated rookie values > fallback values
    """
    
    value_by_pid = {v["player_id"]: v for v in values}
    saved = 0
    
    # Load model values to check for existing player values
    model_values = {}
    name_to_model_values = {}  # For rookie ID name matching
    try:
        from utils.utils import load_model_value_table
        model_table = load_model_value_table() or []
        for player in model_table:
            if isinstance(player, dict) and player.get("id"):
                pid = str(player["id"])
                model_values[pid] = {
                    "rookie_value": player.get("value", 0),
                    "rookie_sf_value": player.get("sf_value", 0),
                    "rookie_value_8": player.get("value_8", 0),
                    "rookie_value_12": player.get("value_12", 0),
                    "rookie_value_14": player.get("value_14", 0),
                    "rookie_sf_value_8": player.get("sf_value_8", 0),
                    "rookie_sf_value_12": player.get("sf_value_12", 0),
                    "rookie_sf_value_14": player.get("sf_value_14", 0),
                }
                
                # Also create name lookup for rookie ID matching
                name = player.get("name", "").lower().strip()
                if name:
                    name_to_model_values[name] = model_values[pid]
        
    except Exception as e:
        print(f"[upsert_rankings] Could not load model values: {e}")
    
    with conn.cursor() as cur:
        history_basis = _history_rank_basis_supported(cur)
        for s in scores:
            pid = s["player_id"]
            # Debug: Check if scores have tier information
            # Priority 1: Use model values if available (by player_id)
            if pid in model_values:
                v = model_values[pid]
                # Add tier information from scores
                if s.get("tier") is not None:
                    v["tier"] = s.get("tier")
                if s.get("tier_label") is not None:
                    v["tier_label"] = s.get("tier_label")
            # Priority 1.5: Use model values by name matching (for rookie IDs like "ROOKIE_2026_JEREMIYAH_LOVE")
            elif pid.startswith("ROOKIE_"):
                # Extract name from rookie ID
                name_parts = pid.split("_")
                if len(name_parts) >= 4:
                    name = "_".join(name_parts[2:]).replace("_", " ").title()
                    name_lower = name.lower().strip()
                    if name_lower in name_to_model_values:
                        v = name_to_model_values[name_lower]
                        # Add tier information from scores
                        if s.get("tier") is not None:
                            v["tier"] = s.get("tier")
                        if s.get("tier_label") is not None:
                            v["tier_label"] = s.get("tier_label")
                    else:
                        # Name matching failed, try calculated values
                        if pid in value_by_pid:
                            v = value_by_pid.get(pid, {})
                        else:
                            v = {}
                else:
                    # Name extraction failed, try calculated values
                    if pid in value_by_pid:
                        v = value_by_pid.get(pid, {})
                    else:
                        v = {}

            # Priority 2: Use calculated rookie values
            elif pid in value_by_pid:
                v = value_by_pid.get(pid, {})
                # Ensure calculated values have tier information from scores if not present
                if "tier" not in v and s.get("tier") is not None:
                    v["tier"] = s.get("tier")
                if "tier_label" not in v and s.get("tier_label") is not None:
                    v["tier_label"] = s.get("tier_label")
            # Priority 3: Use empty values (already initialized as {})
            else:
                v = {}
                # Ensure fallback values have tier information from scores
                if s.get("tier") is not None:
                    v["tier"] = s.get("tier")
                if s.get("tier_label") is not None:
                    v["tier_label"] = s.get("tier_label")
                print(f"[upsert_rankings] No values found for player {pid}, using defaults")
            
            cur.execute(
                """
                INSERT INTO rookie_rankings
                    (player_id, draft_class_year, overall_rank, position_rank,
                     production_score, efficiency_score, age_score,
                     breakout_profile_score, athleticism_score,
                     competition_score, environment_adjustment,
                     durability_score, projected_draft_capital_score,
                     fantasy_translation_score, confidence_score,
                     prospect_score, rookie_value, rookie_sf_value,
                     rookie_value_8, rookie_value_12, rookie_value_14,
                     rookie_sf_value_8, rookie_sf_value_12, rookie_sf_value_14,
                     tier, tier_label, key_reasons, model_version,
                     recruiting_score, calculated_at,
                     archetype, archetype_receipt, archetype_confidence,
                     talent_score, capital_delta, in_season)
                VALUES
                    (%(player_id)s, %(draft_class_year)s, %(overall_rank)s, %(position_rank)s,
                     %(production_score)s, %(efficiency_score)s, %(age_score)s,
                     %(breakout_profile_score)s, %(athleticism_score)s,
                     %(competition_score)s, %(environment_adjustment)s,
                     %(durability_score)s, %(projected_draft_capital_score)s,
                     %(fantasy_translation_score)s, %(confidence_score)s,
                     %(prospect_score)s, %(rookie_value)s, %(rookie_sf_value)s,
                     %(rookie_value_8)s, %(rookie_value_12)s, %(rookie_value_14)s,
                     %(rookie_sf_value_8)s, %(rookie_sf_value_12)s, %(rookie_sf_value_14)s,
                     %(tier)s, %(tier_label)s, %(key_reasons)s, %(model_version)s,
                     %(recruiting_score)s, NOW(),
                     %(archetype)s, %(archetype_receipt)s, %(archetype_confidence)s,
                     %(talent_score)s, %(capital_delta)s, %(in_season)s)
                ON CONFLICT (player_id, draft_class_year) DO UPDATE SET
                    overall_rank                  = EXCLUDED.overall_rank,
                    position_rank                 = EXCLUDED.position_rank,
                    production_score              = EXCLUDED.production_score,
                    efficiency_score              = EXCLUDED.efficiency_score,
                    age_score                     = EXCLUDED.age_score,
                    breakout_profile_score        = EXCLUDED.breakout_profile_score,
                    athleticism_score             = EXCLUDED.athleticism_score,
                    competition_score             = EXCLUDED.competition_score,
                    environment_adjustment        = EXCLUDED.environment_adjustment,
                    durability_score              = EXCLUDED.durability_score,
                    projected_draft_capital_score = EXCLUDED.projected_draft_capital_score,
                    fantasy_translation_score     = EXCLUDED.fantasy_translation_score,
                    confidence_score              = EXCLUDED.confidence_score,
                    prospect_score                = EXCLUDED.prospect_score,
                    rookie_value                  = EXCLUDED.rookie_value,
                    rookie_sf_value               = EXCLUDED.rookie_sf_value,
                    rookie_value_8                = EXCLUDED.rookie_value_8,
                    rookie_value_12               = EXCLUDED.rookie_value_12,
                    rookie_value_14               = EXCLUDED.rookie_value_14,
                    rookie_sf_value_8             = EXCLUDED.rookie_sf_value_8,
                    rookie_sf_value_12            = EXCLUDED.rookie_sf_value_12,
                    rookie_sf_value_14            = EXCLUDED.rookie_sf_value_14,
                    tier                          = EXCLUDED.tier,
                    tier_label                    = EXCLUDED.tier_label,
                    key_reasons                   = EXCLUDED.key_reasons,
                    model_version                 = EXCLUDED.model_version,
                    recruiting_score              = EXCLUDED.recruiting_score,
                    archetype                     = EXCLUDED.archetype,
                    archetype_receipt             = EXCLUDED.archetype_receipt,
                    archetype_confidence          = EXCLUDED.archetype_confidence,
                    talent_score                  = EXCLUDED.talent_score,
                    capital_delta                 = EXCLUDED.capital_delta,
                    in_season                     = EXCLUDED.in_season,
                    calculated_at                 = NOW()
                """,
                {
                    "player_id":                    pid,
                    "draft_class_year":             s["draft_class_year"],
                    "overall_rank":                 s.get("overall_rank"),
                    "position_rank":                s.get("position_rank"),
                    "production_score":             s.get("production_score"),
                    "efficiency_score":             s.get("efficiency_score"),
                    "age_score":                    s.get("age_score"),
                    "breakout_profile_score":       s.get("breakout_profile_score"),
                    "athleticism_score":            s.get("athleticism_score"),
                    "competition_score":            s.get("competition_score"),
                    "environment_adjustment":       s.get("environment_adjustment"),
                    "durability_score":             s.get("durability_score"),
                    "projected_draft_capital_score":s.get("projected_draft_capital_score"),
                    "fantasy_translation_score":    s.get("fantasy_translation_score"),
                    "confidence_score":             s.get("confidence_score"),
                    "prospect_score":               s.get("prospect_score"),
                    "rookie_value":                 v.get("rookie_value"),
                    "rookie_sf_value":              v.get("rookie_sf_value"),
                    "rookie_value_8":               v.get("rookie_value_8"),
                    "rookie_value_12":              v.get("rookie_value_12"),
                    "rookie_value_14":              v.get("rookie_value_14"),
                    "rookie_sf_value_8":            v.get("rookie_sf_value_8"),
                    "rookie_sf_value_12":           v.get("rookie_sf_value_12"),
                    "rookie_sf_value_14":           v.get("rookie_sf_value_14"),
                    "tier":                         v.get("tier"),
                    "tier_label":                   v.get("tier_label"),
                    "key_reasons":                  s.get("key_reasons"),
                    "model_version":                s.get("model_version"),
                    "recruiting_score":             s.get("recruiting_score"),
                    "archetype":                    s.get("archetype"),
                    "archetype_receipt":            s.get("archetype_receipt"),
                    "archetype_confidence":        s.get("archetype_confidence"),
                    "talent_score":                 s.get("talent_score"),
                    "capital_delta":                s.get("capital_delta"),
                    "in_season":                    bool(s.get("in_season")),
                },
            )
            saved += 1

            # Snapshot value history. rank_basis (migration 072)
            # records the basis the row's ranks were stamped on so
            # rank-delta lookups never compare across the restamp's
            # basis change; scores that never passed through
            # _score_prospects carry no stamp and stay NULL.
            today = date.today()
            if history_basis:
                cur.execute(
                    """
                    INSERT INTO rookie_value_history
                        (player_id, draft_class_year, snapshot_date,
                         overall_rank, position_rank,
                         rookie_value, rookie_sf_value, prospect_score,
                         rank_basis)
                    VALUES
                        (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (player_id, snapshot_date) DO UPDATE SET
                        overall_rank    = EXCLUDED.overall_rank,
                        position_rank   = EXCLUDED.position_rank,
                        rookie_value    = EXCLUDED.rookie_value,
                        rookie_sf_value = EXCLUDED.rookie_sf_value,
                        prospect_score  = EXCLUDED.prospect_score,
                        rank_basis      = EXCLUDED.rank_basis
                    """,
                    (
                        pid, s["draft_class_year"], today,
                        s.get("overall_rank"), s.get("position_rank"),
                        v.get("rookie_value"), v.get("rookie_sf_value"),
                        s.get("prospect_score"), s.get("rank_basis"),
                    ),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO rookie_value_history
                        (player_id, draft_class_year, snapshot_date,
                         overall_rank, position_rank,
                         rookie_value, rookie_sf_value, prospect_score)
                    VALUES
                        (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (player_id, snapshot_date) DO UPDATE SET
                        overall_rank    = EXCLUDED.overall_rank,
                        position_rank   = EXCLUDED.position_rank,
                        rookie_value    = EXCLUDED.rookie_value,
                        rookie_sf_value = EXCLUDED.rookie_sf_value,
                        prospect_score  = EXCLUDED.prospect_score
                    """,
                    (
                        pid, s["draft_class_year"], today,
                        s.get("overall_rank"), s.get("position_rank"),
                        v.get("rookie_value"), v.get("rookie_sf_value"),
                        s.get("prospect_score"),
                    ),
                )
    return saved


# A class run may sweep stale rankings rows only when it graded a sane
# share of its universe; a degenerate run must never wipe the board.
_SWEEP_MIN_GRADED = 20
_SWEEP_MIN_SHARE = 0.6


def sweep_stale_rankings(
    draft_year: int,
    scored_player_ids,
    universe_size: int,
    conn,
) -> int:
    """
    Delete rookie_rankings rows for `draft_year` whose player was NOT
    scored in this run.  upsert_rankings only ever inserts/updates, so a
    player who leaves the prospect universe keeps his last row - with
    its fossil overall_rank and old model_version - on the board
    forever (the stale 2.0 rows that presented a 47.02 as the #1 2027
    prospect).  This sweep is the reconciliation pass.

    Guard: runs only when the run graded at least _SWEEP_MIN_GRADED
    players AND at least _SWEEP_MIN_SHARE of the loaded universe, so a
    broken partial run can never delete the board.  Returns rows deleted.
    """
    keep = sorted({pid for pid in scored_player_ids if pid})
    if len(keep) < _SWEEP_MIN_GRADED:
        print(f"[pipeline] Stale-rankings sweep skipped for {draft_year}: "
              f"only {len(keep)} graded (< {_SWEEP_MIN_GRADED})")
        return 0
    if universe_size and len(keep) < _SWEEP_MIN_SHARE * universe_size:
        print(f"[pipeline] Stale-rankings sweep skipped for {draft_year}: "
              f"graded {len(keep)} of {universe_size} universe "
              f"(< {int(_SWEEP_MIN_SHARE * 100)}%)")
        return 0
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM rookie_rankings
            WHERE draft_class_year = %s AND NOT (player_id = ANY(%s))
            """,
            (draft_year, keep),
        )
        deleted = cur.rowcount or 0
    print(f"[pipeline] Stale-rankings sweep for {draft_year}: "
          f"deleted {deleted} rows not scored in this run")
    return deleted


def _print_age_coverage(prospects: List[Dict[str, Any]], draft_year: int):
    """
    Print the class age-coverage line (x of y prospects with an age) so
    missing ages are visible in run logs instead of silently printing as
    the model's neutral 50.0 age score.  Returns (with_age, total).
    """
    total = len(prospects)
    with_age = sum(1 for p in prospects if p.get("age"))
    print(f"[pipeline] Age coverage: {with_age} of {total} prospects "
          f"in the {draft_year} class have an age")
    return with_age, total


# ─────────────────────────────────────────────────────────────────────────────
# Public API - in-memory path (no DB required)
# ─────────────────────────────────────────────────────────────────────────────

def _norm_name(name: str) -> str:
    """
    Normalize a player name for dedup comparison.
    Lowercases, strips punctuation, removes common generational suffixes
    so 'Harold Fannin Jr.' == 'Harold Fannin Jr' == 'Harold Fannin'.
    Also handles period normalization: 'K.C. Concepcion' == 'KC Concepcion' == 'K C Concepcion'.
    """
    import re
    n = name.lower().strip()
    # Remove periods from initials (K.C. -> KC, K. C. -> K C)
    n = re.sub(r'\.', '', n)
    # Remove trailing generational suffixes (jr, sr, ii, iii, iv, v)
    n = re.sub(r'[\s,]+(jr\.?|sr\.?|ii|iii|iv|v\.?)$', '', n).strip()
    # Strip any remaining punctuation except spaces
    n = re.sub(r'[^a-z\s]', '', n).strip()
    # Normalize multiple spaces to single space
    n = re.sub(r'\s+', ' ', n)
    # Remove spaces between single-letter initials (K C -> KC)
    n = re.sub(r'\b([a-z])\s+([a-z])\b', r'\1\2', n)
    return n


def _merge_discovered_prospects(
    prospects: List[Dict[str, Any]],
    draft_year: int,
) -> List[Dict[str, Any]]:
    """
    Stage 1a: merge the always-on CFBD discovery results into the intake.

    Additive only, by construction: a discovered player is appended
    only when his canonical_prospect_key matches NO prospect already
    in the intake, so a name variant of an existing player (the
    comps-dedupe lesson: "K.C. Concepcion" vs "KC Concepcion") folds
    away instead of minting a duplicate profile, and every existing
    record passes through untouched — Sportradar-selected players
    keep their existing intake path exactly as it was. Running the
    merge twice over the same inputs adds nobody the second time:
    the first run's additions are part of the intake the second run
    checks against. Every addition is logged by name. Fail-soft: any
    error returns the intake unchanged.
    """
    try:
        from .ingestion import (
            canonical_prospect_key,
            discover_breakout_prospects,
            _enrich_bio_from_cfbd_roster,
        )

        existing = {canonical_prospect_key(p.get("name", "")) for p in prospects}
        existing.discard("")
        found = discover_breakout_prospects(
            draft_year, {p.get("name", "") for p in prospects})
        new = [
            p for p in found
            if canonical_prospect_key(p.get("name", "")) not in existing
        ]
        if not new:
            print("[pipeline] Discovery merge: no new prospects")
            return prospects
        new = _enrich_bio_from_cfbd_roster(new, draft_year)
        for p in new:
            print(f"[pipeline] Discovery added prospect: {p.get('name')} "
                  f"({p.get('position')}, {p.get('school')})")
        print(f"[pipeline] Discovery merge: +{len(new)} new prospects "
              f"({len(prospects)} -> {len(prospects) + len(new)})")
        return prospects + new
    except Exception as exc:
        print(f"[pipeline] Discovery merge failed (non-fatal): "
              f"{type(exc).__name__}: {exc}")
        return prospects


def _canonical_priority(p: Dict[str, Any]):
    """Canonical-record priority for duplicate merging: draft capital
    first, then a seeded record, then the most complete record."""
    has_capital = 1 if p.get("projected_pick") else 0
    is_seed = 1 if str(p.get("source") or "").startswith("seed") else 0
    completeness = sum(
        1 for value in p.values()
        if value is not None and value != "" and value != [])
    return (has_capital, is_seed, completeness)


def _school_history_clusters(
    group: List[Dict[str, Any]],
) -> List[List[Dict[str, Any]]]:
    """
    Cluster one canonical-name group by documented school history.

    Two records belong to the same cluster when their documented school
    histories overlap - directly, or through a bridging record (a
    transfer whose history touches both). The histories are
    ingestion._prospect_school_keys: the listed school plus any school
    named in transfer_history, the same attendance sets the Stage 2
    school-attendance guard uses to attach stat lines. A record with
    no documented school history cannot be told apart from anyone, so
    it joins the first cluster - the pre-guard merge behavior.
    """
    from .ingestion import _prospect_school_keys

    clusters: List[List[Dict[str, Any]]] = []
    cluster_keys: List[Set[str]] = []
    for record in group:
        keys = _prospect_school_keys(record)
        if not keys:
            if clusters:
                clusters[0].append(record)
            else:
                clusters.append([record])
                cluster_keys.append(set())
            continue
        hits = [i for i, ks in enumerate(cluster_keys) if ks & keys]
        if not hits:
            clusters.append([record])
            cluster_keys.append(set(keys))
            continue
        target = hits[0]
        clusters[target].append(record)
        cluster_keys[target] |= keys
        # A record bridging two clusters proves they are one person:
        # fold the bridged clusters into the first hit.
        for i in reversed(hits[1:]):
            clusters[target].extend(clusters.pop(i))
            cluster_keys[target] |= cluster_keys.pop(i)
    return clusters


def _namesake_player_id(record: Dict[str, Any], taken: Set[str]) -> str:
    """
    School-suffixed player_id for a namesake split out of a duplicate
    group (the identity-repair convention: the Holy Cross running back
    keeps ROOKIE_2027_JOSEPH_WILLIAMS, the Colorado receiver is
    ROOKIE_2027_JOSEPH_WILLIAMS_COLORADO). The suffix comes from the
    record's listed school, else its most recent season's team.
    """
    from .ingestion import _slug

    base = record.get("player_id") or ""
    school = record.get("school") or record.get("college") or ""
    if not school:
        seasons = [s for s in record.get("seasons") or []
                   if isinstance(s, dict) and s.get("team")]
        if seasons:
            school = max(seasons, key=lambda s: s.get("season") or 0)["team"]
    suffix = _slug(school) if school else "ALT"
    candidate = f"{base}_{suffix}" if base else suffix
    n = 2
    while candidate in taken:
        candidate = f"{base}_{suffix}_{n}" if base else f"{suffix}_{n}"
        n += 1
    return candidate


def _deduplicate_prospects(prospects: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove duplicate prospects that have name variations.

    Grouping uses ingestion.canonical_prospect_key, so alias variants
    merge too: a discovered "Ryan Williams" row folds into the seeded
    "Ryan Coleman-Williams" row instead of grading as a second player.
    The merge keeps the canonical record (seed data / draft capital wins)
    and fills its gaps, including seasons, from the duplicates.

    Namesake guard: when one name group holds records whose documented
    school histories are DISJOINT, they are different people (the two
    Joseph Williamses and two Jaxon Potters the 2026-12-11 identity
    repair had to un-merge by hand) and must not dedupe into one
    profile. Such a group is clustered by school history
    (_school_history_clusters), each cluster merges internally as
    before, and every non-primary cluster keeps its own identity under
    a school-suffixed player_id. Groups whose histories overlap - and
    records with no school context at all - merge exactly as before.
    """
    from .ingestion import canonical_prospect_key

    # Group prospects by canonical name key
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for prospect in prospects:
        norm_name = canonical_prospect_key(prospect.get("name", ""))
        if not norm_name:
            continue
        groups.setdefault(norm_name, []).append(prospect)

    # Find duplicates and merge them
    deduped = []
    duplicates_found = 0
    taken_ids = {p.get("player_id") for p in prospects if p.get("player_id")}

    for norm_name, group in groups.items():
        if len(group) == 1:
            # No duplicate, keep as-is
            deduped.append(group[0])
            continue
        clusters = _school_history_clusters(group)
        if len(clusters) == 1:
            # Found duplicates, merge them
            duplicates_found += len(group) - 1
            merged = _merge_duplicate_prospects(group)
            deduped.append(merged)
            continue
        # Namesakes with disjoint school histories: distinct prospects.
        duplicates_found += sum(len(c) - 1 for c in clusters)
        merged_records = [
            _merge_duplicate_prospects(cluster) if len(cluster) > 1 else cluster[0]
            for cluster in clusters
        ]
        primary = max(range(len(merged_records)),
                      key=lambda i: _canonical_priority(merged_records[i]))
        for i, record in enumerate(merged_records):
            if i != primary:
                record = dict(record)
                record["player_id"] = _namesake_player_id(record, taken_ids)
                taken_ids.add(record["player_id"])
            deduped.append(record)
        print(f"[pipeline] Namesake split: {group[0].get('name')} kept as "
              f"{len(clusters)} distinct prospects (disjoint school histories)")

    return deduped


def _merge_duplicate_prospects(duplicates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Merge multiple prospect records for the same player.

    Strategy: the canonical record wins - an entry carrying draft capital
    (projected_pick) first, then a seeded entry, then the most complete
    record - and missing fields (including seasons) are filled in from
    the other records.  Deterministic: the sort is stable, so ties keep
    input order (seed entries precede discovered ones in the run list).
    """
    if not duplicates:
        return {}

    sorted_duplicates = sorted(duplicates, key=_canonical_priority, reverse=True)
    merged = dict(sorted_duplicates[0])  # Start with the canonical record
    
    # Fill in missing fields from other records
    for other in sorted_duplicates[1:]:
        for key, value in other.items():
            if key == "name":
                # Keep the original name from the most complete record
                continue
            elif merged.get(key) in [None, "", []] and value not in [None, "", []]:
                merged[key] = value
            elif key == "seasons" and isinstance(value, list):
                # Merge seasons data
                existing_seasons = merged.get("seasons", [])
                merged_seasons = existing_seasons.copy()
                for season in value:
                    season_year = season.get("season")
                    if season_year and not any(s.get("season") == season_year for s in existing_seasons):
                        merged_seasons.append(season)
                merged["seasons"] = merged_seasons
            elif key == "athleticism" and isinstance(value, dict):
                # Merge athleticism data
                existing_ath = merged.get("athleticism", {})
                merged_ath = dict(existing_ath)
                for ath_key, ath_value in value.items():
                    if ath_value is not None and existing_ath.get(ath_key) is None:
                        merged_ath[ath_key] = ath_value
                merged["athleticism"] = merged_ath
    
    return merged



def _drop_placeholder_seasons(seasons):
    """v3.8 (M1): remove placeholder season rows - a stored season with
    every counting stat NULL (the eval pipeline writes one for the
    draft year, e.g. season=2027). They are storage artifacts, not
    seasons: dropped here, at the assembly layer that reads the store,
    so no downstream consumer can read one as a real season. A prospect
    left with zero real seasons scores through the model's empty-list
    neutral paths and is flagged data_quality="truncated"."""
    from .prospect_model import season_has_counting_stats
    return [s for s in (seasons or []) if season_has_counting_stats(s)]


def load_prospects_from_db(draft_year: int, conn) -> List[Dict[str, Any]]:
    """
    Load complete prospect data from database including seasons and athleticism.

    Returns prospects in the format expected by the scoring model:
    {
        "player_id": str,
        "name": str,
        "position": str,
        "age": float,
        "draft_class_year": int,
        "seasons": [...],
        "athleticism": {...}
    }
    """
    with conn.cursor() as cur:
        # Load base prospect data
        cur.execute("""
            SELECT player_id, name, position, school, age, height_inches, weight_lbs,
                   draft_class_year, early_declare
            FROM rookie_prospects
            WHERE draft_class_year = %s
        """, (draft_year,))
        prospects_rows = cur.fetchall()

        if not prospects_rows:
            print(f"[pipeline] No prospects found in database for {draft_year}")
            return []

        prospects = []
        for row in prospects_rows:
            prospect = dict(row)
            prospect.setdefault("seasons", [])
            prospect.setdefault("athleticism", {})
            prospects.append(prospect)

        print(f"[pipeline] Loaded {len(prospects)} base prospects from database")

        # Load season stats for all prospects
        cur.execute("""
            SELECT player_id, season, games_played,
                   pass_yards, pass_tds, pass_attempts, completions, interceptions,
                   rush_attempts, rush_yards, rush_tds,
                   receptions, targets, receiving_yards, receiving_tds,
                   dominator_rating, market_share_yards, market_share_tds,
                   yds_per_carry, yds_per_reception, yds_per_attempt,
                   completion_pct, td_int_ratio, team, conference, team_pass_rate,
                   team_pass_yards, team_pass_tds, sagarin_team_rating,
                   team_total_yards, team_total_tds,
                   eval_snap_counts,
                   yards_after_catch, yards_after_catch_per_reception,
                   avg_depth_of_target, contested_catch_rate, avoided_tackles,
                   drop_rate, slot_rate, wide_rate, inline_rate,
                   pass_block_rate, grades_offense, grades_pass_block,
                   explosive_runs_10_plus, breakaway_percentage, elusive_rating,
                   pff_rushing_grade, pff_passing_grade, big_time_throw_rate,
                   adjusted_completion_rate, pressure_to_sack_rate, nfl_passer_rating,
                   pbp_rush_att, pbp_team_games, pbp_exp12_rate, pbp_exp20_rate,
                   pbp_stuff_ctx,
                   room_games, room_mate_all_yds, room_mate_rec_yds
            FROM rookie_prospect_source_data
            WHERE player_id IN (
                SELECT player_id FROM rookie_prospects WHERE draft_class_year = %s
            )
            AND source != 'rookie_eval'
            ORDER BY player_id, season
        """, (draft_year,))
        stats_rows = cur.fetchall()

        # Group stats by player_id
        stats_by_player: Dict[str, List[Dict]] = {}
        for stat_row in stats_rows:
            stat_dict = dict(stat_row)
            player_id = stat_dict.pop("player_id")
            stats_by_player.setdefault(player_id, []).append(stat_dict)

        print(f"[pipeline] Loaded {len(stats_rows)} season stat records")

        # Load athleticism for all prospects
        cur.execute("""
            SELECT player_id, forty_yard, vertical_inches, broad_jump_in,
                   three_cone, short_shuttle, bench_reps, speed_score, ras_score
            FROM rookie_prospect_athleticism
            WHERE player_id IN (
                SELECT player_id FROM rookie_prospects WHERE draft_class_year = %s
            )
        """, (draft_year,))
        ath_rows = cur.fetchall()

        # Map athleticism by player_id
        ath_by_player: Dict[str, Dict] = {}
        for ath_row in ath_rows:
            ath_dict = dict(ath_row)
            player_id = ath_dict.pop("player_id")
            ath_by_player[player_id] = ath_dict

        print(f"[pipeline] Loaded {len(ath_rows)} athleticism records")

        # ── Load eval metrics (primary: snapshots; fallback: per-season rows) ──
        player_ids_for_class = [p["player_id"] for p in prospects]
        cur.execute("""
            SELECT DISTINCT ON (player_id)
                player_id,
                profile_json -> 'rookie_profile' -> 'metrics' AS eval_metrics
            FROM rookie_profiles_snapshots
            WHERE draft_class_year = %s
              AND player_id = ANY(%s)
            ORDER BY player_id, snapshot_date DESC
        """, (draft_year, player_ids_for_class))
        snapshot_rows = cur.fetchall()

        eval_by_player: Dict[str, Dict] = {}
        players_with_snapshot = set()
        for snap_row in snapshot_rows:
            pid = snap_row["player_id"]
            raw = snap_row["eval_metrics"]
            if isinstance(raw, dict) and raw:
                eval_by_player[pid] = raw
                players_with_snapshot.add(pid)

        # Fallback: for players without a snapshot, merge per-season JSONB rows
        players_needing_fallback = [
            p["player_id"] for p in prospects
            if p["player_id"] not in players_with_snapshot
        ]
        if players_needing_fallback:
            cur.execute("""
                SELECT player_id, season, rookie_eval_metrics
                FROM rookie_prospect_source_data
                WHERE player_id = ANY(%s)
                  AND rookie_eval_metrics IS NOT NULL
                ORDER BY player_id, season ASC
            """, (players_needing_fallback,))
            fallback_rows = cur.fetchall()

            fallback_by_player: Dict[str, Dict] = {}
            for fb_row in fallback_rows:
                pid = fb_row["player_id"]
                season_metrics = fb_row["rookie_eval_metrics"]
                if isinstance(season_metrics, dict):
                    fallback_by_player.setdefault(pid, {}).update(season_metrics)
            eval_by_player.update(fallback_by_player)

        n_eval = sum(1 for v in eval_by_player.values() if v)
        print(f"[pipeline] Loaded eval metrics for {n_eval}/{len(prospects)} prospects "
              f"({len(players_with_snapshot)} from snapshots, "
              f"{n_eval - len(players_with_snapshot)} from fallback rows)")

        # Attach stats, athleticism, and eval metrics to prospects.
        # v3.8 (M1): drop placeholder season rows at assembly (see
        # _drop_placeholder_seasons) so the stored profile itself is
        # clean for every consumer, not just the scorer.
        _n_phantom = 0
        for prospect in prospects:
            player_id = prospect["player_id"]
            _raw_seasons = stats_by_player.get(player_id, [])
            prospect["seasons"] = _drop_placeholder_seasons(_raw_seasons)
            _n_phantom += len(_raw_seasons) - len(prospect["seasons"])
            prospect["athleticism"] = ath_by_player.get(player_id, {})
            eval_metrics = eval_by_player.get(player_id)
            if eval_metrics:
                prospect["_eval_metrics"] = eval_metrics
        if _n_phantom:
            print(f"[pipeline] Dropped {_n_phantom} placeholder season "
                  f"row(s) (no counting stats) at profile assembly")

        # ── Model v2.0 sources: recruiting pedigree, WEPA, team context ──
        cur.execute(
            """
            SELECT player_id, stars, composite_rating, national_rank,
                   position_rank, recruit_class_year, committed_school
            FROM rookie_prospect_recruiting
            WHERE player_id = ANY(%s)
            """,
            (player_ids_for_class,),
        )
        recruit_by_player = {}
        for rr in cur.fetchall():
            d = dict(rr)
            pid = d.pop("player_id")
            recruit_by_player[pid] = d
        print(f"[pipeline] Loaded recruiting data for {len(recruit_by_player)}/{len(prospects)} prospects")

        cur.execute(
            """
            SELECT player_id, season, wepa_type, adj_efficiency_score
            FROM rookie_prospect_wepa
            WHERE player_id = ANY(%s)
            """,
            (player_ids_for_class,),
        )
        wepa_by_player: Dict[str, Dict] = {}
        for wr in cur.fetchall():
            pid = wr["player_id"]
            wepa_by_player.setdefault(pid, {})[(wr["season"], wr["wepa_type"])] = {
                "adj_efficiency_score": (
                    float(wr["adj_efficiency_score"])
                    if wr["adj_efficiency_score"] is not None else None
                ),
            }
        print(f"[pipeline] Loaded WEPA data for {len(wepa_by_player)}/{len(prospects)} prospects")

        cur.execute(
            """
            SELECT school, season, sp_rating, sp_offense, sp_defense,
                   sp_sos, talent_composite
            FROM rookie_team_context
            """
        )
        team_context: Dict[tuple, Dict] = {}
        for tr in cur.fetchall():
            d = dict(tr)
            school = (d.pop("school") or "").lower().strip()
            season = d.pop("season")
            team_context[(school, season)] = {
                k: (float(v) if v is not None else None) for k, v in d.items()
            }
        print(f"[pipeline] Loaded team context for {len(team_context)} school-seasons")

        for prospect in prospects:
            pid = prospect["player_id"]
            if pid in recruit_by_player:
                prospect["recruiting"] = recruit_by_player[pid]
            if pid in wepa_by_player:
                prospect["wepa"] = wepa_by_player[pid]
            if team_context:
                prospect["team_context"] = team_context

        return prospects


# ─────────────────────────────────────────────────────────────────────────────
# DB-only scoring path (used when ingestion APIs are unavailable)
# ─────────────────────────────────────────────────────────────────────────────

def _score_from_db(
    draft_year: int,
    get_conn_fn,
    position_weights_override: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Score prospects using data already persisted in the DB.

    Called when Sportradar is unreachable (no key, 403, etc.) but the DB
    already has prospects, stats, athleticism, and eval metrics from a prior
    evaluation pipeline run.  Runs Stages 5-6 only:
      5. Build mock-draft consensus from existing rookie_mock_draft_entries
      6. Load prospects + eval metrics → score → translate → upsert rankings
    """
    from .prospect_model import active_season_year_for_run
    from .value_translation import translate_all

    # v4 go-live gate: a v4-selected run fails here, before any
    # stage runs, when the recorded reference artifact is unusable.
    assert_scorer_ready()

    print("[pipeline] ====== DB-ONLY SCORING: checking existing prospects ======")

    # Declarations returner sweep (fail-soft, fail-closed): the
    # DB-only path grades the same stored pool, so confirmed
    # returners are moved out before the load below, exactly as in
    # the staged run's Stage 5b (see declarations.py).
    try:
        from .declarations import run_declarations_stage
        with get_conn_fn() as conn:
            _draft_done = is_draft_complete(draft_year, conn)
        with get_conn_fn() as conn:
            run_declarations_stage(
                draft_year, conn, draft_complete=_draft_done)
    except Exception as exc:
        print(f"[pipeline] Declarations sweep failed (non-fatal): "
              f"{type(exc).__name__}: {exc}")

    # Stage 4: Scrape mock drafts (including PFN) even in DB-only mode
    print("[pipeline] ====== STAGE 4: Scrape Mock Drafts ======")
    with get_conn_fn() as conn:
        n_mock_entries = upsert_mock_entries(draft_year, conn)
    print(f"[pipeline] STAGE 4 COMPLETE: Saved {n_mock_entries} mock entries to rookie_mock_draft_entries")

    with get_conn_fn() as conn:
        existing_prospects = load_prospects_from_db(draft_year, conn)

    if not existing_prospects:
        print(f"[pipeline] No prospects in DB for {draft_year} - cannot score. "
              "Run evaluation pipeline and ensure prospects are seeded first.")
        return {}

    print(f"[pipeline] Found {len(existing_prospects)} prospects in DB for {draft_year}")
    n_with_eval = sum(1 for p in existing_prospects if p.get("_eval_metrics"))
    print(f"[pipeline] Eval metrics loaded from DB: {n_with_eval}/{len(existing_prospects)} prospects")
    if n_with_eval == 0:
        print("[pipeline] WARNING: No eval metrics in DB. Run evaluation pipeline first to populate them.")

    # Stage 5: build consensus from stored mock entries
    print("[pipeline] ====== STAGE 5: Build Mock Draft Consensus ======")
    with get_conn_fn() as conn:
        consensus_map = build_consensus_from_db_entries(draft_year, conn)

    print(f"[pipeline] Built consensus from {len(consensus_map)} players")
    if consensus_map:
        sample = list(consensus_map.items())[:3]
        for pid, c in sample:
            print(f"[pipeline]   sample: {pid} pick={c.get('projected_pick')} mocks={c.get('num_mocks_used')}")

    with get_conn_fn() as conn:
        n_consensus = upsert_mock_consensus(consensus_map, draft_year, conn)
    print(f"[pipeline] STAGE 5 COMPLETE: Saved {n_consensus} consensus records")

    # Stage 6: score + translate + save rankings
    print("[pipeline] ====== STAGE 6: Calculate Rookie Values ======")
    # v3.4: the active season year comes from the RUN CALENDAR, computed
    # once per run (never derived from a player's class; see
    # prospect_model.active_season_year_for_run).
    scores = _score_prospects(
        existing_prospects,
        consensus_map,
        position_weights_override=position_weights_override,
        active_season_year=active_season_year_for_run(),
        draft_year=draft_year,
        run_date=date.today(),
    )
    print(f"[pipeline] Scored {len(scores)} prospects")

    values = translate_all(scores, existing_prospects, consensus_map)
    print(f"[pipeline] Calculated values for {len(values)} prospects")

    with get_conn_fn() as conn:
        n_rankings = upsert_rankings(scores, values, conn)
        sweep_stale_rankings(
            draft_year,
            [s["player_id"] for s in scores],
            len(existing_prospects),
            conn,
        )
    print(f"[pipeline] STAGE 6 COMPLETE: Saved {n_rankings} rankings to rookie_rankings")

    print("[pipeline] ====== DB-ONLY SCORING COMPLETE ======")

    return {
        "draft_year": draft_year,
        "prospects": existing_prospects,
        "consensus": consensus_map,
        "scores": scores,
        "values": values,
    }


# Stage 2's play-by-play targets sweep gets a hard wall-clock budget
# inside the weekly run: on 2026-11-22 the sweep (behind the
# season-stat fetches) burned the step's whole 3h timeout while CFBD
# was rate-limiting, and no grades were written for the third Sunday
# running. 30 minutes leaves the rest of Stage 2 and Stages 2b-6
# ample room inside the step budget; targets already stored stay in
# force (the targets merge is additive).
_STAGE2_TARGETS_TIME_BUDGET_S = 1800


def _stage2_live_stats(
    draft_year: int,
    prospects: List[Dict],
    season_complete: bool,
) -> Tuple[Dict[str, List[Dict]], bool]:
    """
    Stage 2's live CFBD fetch, bounded and fail-soft.

    Returns (cfbd_stats, usable). usable is False when the fetch
    raised, returned nothing, or returned no rows for the in-progress
    season (draft_year - 1) while that season is still being played -
    the 2026-11-22 signature, where /stats/player/season loaded 0
    players for both live seasons. In every one of those cases the
    caller skips the stats write entirely and grades from the season
    stats already stored in the DB instead: stored rows are never
    overwritten by an empty or partial fetch, and the refresh still
    completes. On a healthy fetch nothing changes - the same call,
    the same upsert.
    """
    from .ingestion import fetch_cfbd_college_stats

    try:
        stats = fetch_cfbd_college_stats(
            draft_year,
            fetch_games_played=True,
            player_ids=[p["player_id"] for p in prospects],
            targets_time_budget_s=_STAGE2_TARGETS_TIME_BUDGET_S,
            prospects=prospects,
        ) or {}
    except Exception as exc:
        print(f"[pipeline] STAGE 2: live CFBD fetch raised "
              f"{type(exc).__name__}: {exc}")
        return {}, False
    if not stats:
        return stats, False
    if season_complete:
        return stats, True
    current_season = draft_year - 1
    usable = any(
        s.get("season") == current_season
        for seasons in stats.values()
        for s in seasons
    )
    return stats, usable


# ─────────────────────────────────────────────────────────────────────────────
# Public API - full DB path
# ─────────────────────────────────────────────────────────────────────────────

def run_rookie_pipeline_staged(
    draft_year: Optional[int] = None,
    position_weights_override: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Staged pipeline with DB saves after each step:
    1. Fetch prospects + bio data → save to rookie_prospects
    2. Fetch stats → save to rookie_prospect_source_data
    3. Fetch combine data → save to rookie_prospect_athleticism
    4. Scrape mock drafts → save to rookie_mock_draft_entries
    5. Calculate consensus → save to rookie_mock_draft_consensus
    6. Calculate values → save to rookie_rankings
    """
    from dashboard_services.db import get_conn
    from .ingestion import (
        fetch_sportradar_prospects,
        fetch_local_combine_csv,
    )
    from .mock_draft_scraper import scrape_consensus_mock_draft, scrape_individual_mocks
    from .prospect_model import active_season_year_for_run
    from .value_translation import translate_all

    # v4 go-live gate: fail at startup, before any ingestion stage,
    # when v4 is selected but its recorded reference is unusable.
    assert_scorer_ready()

    if draft_year is None:
        draft_year = get_active_rookie_class()

    if not _db_available():
        print("[pipeline] DATABASE_URL not configured - cannot run staged pipeline")
        return {}

    # STAGE 0 (fail-soft): seed the CFBD /games schedule cache the
    # Film Room opponent picker reads. No other pipeline path fetches
    # /games, so without this the picker falls back to the generic
    # team list for every player. One network call per missing
    # chartable season, ever; stored seasons are skipped. Any failure
    # is logged and the run continues — the schedule cache must never
    # break the daily run.
    try:
        from .ingestion import ensure_cfbd_games_cache
        _games_seed = ensure_cfbd_games_cache()
        print(f"[pipeline] CFBD /games schedule cache seed: {_games_seed}")
    except Exception as exc:
        print(f"[pipeline] CFBD /games schedule cache seed failed "
              f"(non-fatal): {type(exc).__name__}: {exc}")

    # STAGE 0 (fail-soft): seed the CFBD /stats/player/season cache
    # the archive reader (fetch_cfbd_college_stats) grades historical
    # classes from. The store holds the combined payloads only for
    # 2012-2015; without this the archive build re-buys 2016-2026 (or
    # grades without them once the quota is gone). The payloads are
    # multi-MB, so the fetch has to happen here, in the pipeline's
    # own environment. One network call per missing chartable
    # season, ever; stored seasons are skipped.
    try:
        from .ingestion import ensure_cfbd_season_stats_cache
        _sps_seed = ensure_cfbd_season_stats_cache()
        print(f"[pipeline] CFBD /stats/player/season cache seed: {_sps_seed}")
    except Exception as exc:
        print(f"[pipeline] CFBD /stats/player/season cache seed failed "
              f"(non-fatal): {type(exc).__name__}: {exc}")

    print("[pipeline] ====== STAGE 1: Fetch Prospects + Bio Data ======")

    # Check for required API keys
    import os
    _has_sr_key = bool(os.getenv("SPORTRADAR_API_KEY"))
    if not _has_sr_key:
        print("[pipeline] SPORTRADAR_API_KEY not set - attempting to use cached data")

    # Fetch prospects from Sportradar; fall back to the bundled seed whenever
    # Sportradar yields nothing (no key, trial key without the draft endpoint,
    # or any other empty result). The seed is the reliable prospect universe.
    if _has_sr_key:
        sr_prospects = fetch_sportradar_prospects(draft_year)
    else:
        sr_prospects = []
    if not sr_prospects:
        try:
            from .ingestion import get_seed_prospects, _enrich_bio_from_cfbd_roster
            sr_prospects = _enrich_bio_from_cfbd_roster(get_seed_prospects(draft_year), draft_year)
            print(f"[pipeline] Loaded {len(sr_prospects)} prospects from bundled seed data")
        except Exception as exc:
            print(f"[pipeline] Failed to load seed prospects: {exc}")
            sr_prospects = []
    if not sr_prospects:
        print("[pipeline] No prospects from Sportradar, attempting to create from mock data")
        try:
            from .ingestion import prospects_from_mock_draft
            from .mock_draft_scraper import scrape_consensus_mock_draft

            mock_picks = scrape_consensus_mock_draft(draft_year)
            sr_prospects = prospects_from_mock_draft(mock_picks, draft_year)
            print(f"[pipeline] Created {len(sr_prospects)} prospects from mock draft data")
        except Exception as exc:
            print(f"[pipeline] Failed to create prospects from mock data: {exc}")
            return {}

        if not sr_prospects:
            print("[pipeline] No prospects from Sportradar or mock data, cannot continue")
            return {}
        if _has_sr_key:
            print("[pipeline] No prospects from Sportradar - falling back to DB-only scoring")

        # Persist mock-created prospects so Stage 4 can link their picks (FK constraint).
        # Without this upsert, all 194 scraped mock entries are skipped because the
        # player_ids don't exist in rookie_prospects yet.
        try:
            from .ingestion import normalize_prospect
            normalized = [normalize_prospect(p) for p in sr_prospects]
            with get_conn() as conn:
                n_saved = upsert_prospects(normalized, conn)
                conn.commit()
            print(f"[pipeline] Saved {n_saved} mock-created prospects to DB")
        except Exception as exc:
            print(f"[pipeline] Failed to save mock prospects to DB (non-fatal): {exc}")

        # Fall back: score from the DB - now includes the newly inserted prospects
        return _score_from_db(
            draft_year,
            get_conn,
            position_weights_override=position_weights_override,
        )

    # STAGE 1a (fail-soft): always-on CFBD discovery merge. Discovery
    # used to run only inside the seed fallback above, so whenever
    # Sportradar returned a list — every normal run — a productive
    # player its selection missed was invisible forever (Jackson
    # Harris, WR LSU 2026: 57/871/9, zero prospect rows). It now runs
    # against every intake; the merge is additive only (see
    # _merge_discovered_prospects).
    sr_prospects = _merge_discovered_prospects(sr_prospects, draft_year)

    print(f"[pipeline] Loaded {len(sr_prospects)} prospects")

    # Deduplicate prospects with name variations (e.g., "K.C. Concepcion" == "KC Concepcion")
    sr_prospects = _deduplicate_prospects(sr_prospects)

    # Estimate ages from experience (SR/JR/SO/FR) - rough fallback when ESPN fails
    from .ingestion import _estimate_age
    for p in sr_prospects:
        experience = p.get("_experience")
        if not p.get("age") and experience:
            p["age"] = _estimate_age(experience, draft_year)

    ages_from_exp = sum(1 for p in sr_prospects if p.get("age"))
    print(f"[pipeline] Estimated ages for {ages_from_exp}/{len(sr_prospects)} prospects from experience")

    # Age lookup - ESPN first, PlayerProfiler fallback.
    # Only fetches for prospects that don't already have an age in the DB.
    print("[pipeline] ====== STAGE 1b: Age Lookup (ESPN → PlayerProfiler) ======")

    # Pre-populate ages from DB so we skip prospects we already know
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT name, age FROM rookie_prospects "
                "WHERE draft_class_year = %s AND age IS NOT NULL",
                (draft_year,),
            )
            _db_ages = {row["name"].lower().strip(): row["age"] for row in cur.fetchall()}

    _preloaded = 0
    for p in sr_prospects:
        # A stored exact age also overrides a roster-year ESTIMATE filled
        # by _enrich_bio_from_cfbd_roster (flagged _age_estimated); the
        # estimate only stands when no exact age is on record.
        if not p.get("age") or p.get("_age_estimated"):
            db_age = _db_ages.get(p["name"].lower().strip())
            if db_age is not None:
                p["age"] = db_age
                p.pop("_age_estimated", None)
                _preloaded += 1
    print(f"[pipeline] Pre-loaded {_preloaded} ages from DB ({len(_db_ages)} total on record)")

    _missing = [p["name"] for p in sr_prospects if not p.get("age")]
    print(f"[pipeline] {len(_missing)} prospects still need age lookup")

    if len(_missing) > 70:
        try:
            print("[pipeline] Retrieving PlayerProfiler ages")
            from .playerprofiler_scraper import fetch_playerprofiler_ages
            age_map = fetch_playerprofiler_ages(_missing)

            _resolved = 0
            for p in sr_prospects:
                key = p["name"].lower().strip()
                if key in age_map:
                    p["age"] = age_map[key]
                    _resolved += 1
            print(f"[pipeline] Resolved {_resolved}/{len(_missing)} missing ages")
        except Exception as exc:
            print(f"[pipeline] Age lookup failed - {type(exc).__name__}: {exc} (continuing without ages)")

    ages_total = sum(1 for p in sr_prospects if p.get("age"))
    print(f"[pipeline] Total prospects with age set: {ages_total}/{len(sr_prospects)}")
    _print_age_coverage(sr_prospects, draft_year)

    # Headshots: ESPN college headshots (Sleeper CDN only has NFL players).
    # Only fetches for prospects missing one in the DB.
    print(f"[pipeline] Resolving ESPN headshots for {len(sr_prospects)} prospects")
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT name FROM rookie_prospects "
                    "WHERE draft_class_year = %s AND headshot_url IS NOT NULL",
                    (draft_year,),
                )
                _hs_known = {row["name"].lower().strip() for row in cur.fetchall()}
        _hs_missing = [p for p in sr_prospects if p["name"].lower().strip() not in _hs_known]
        if _hs_missing:
            from .espn_scraper import fetch_espn_headshots
            hs_map = fetch_espn_headshots(
                [p["name"] for p in _hs_missing],
                draft_year,
                prospects_meta=_hs_missing,
            )
            _hs_set = 0
            for p in _hs_missing:
                url = hs_map.get(p["name"].lower().strip()) or hs_map.get(p["name"])
                if url:
                    p["headshot_url"] = url
                    _hs_set += 1
            print(f"[pipeline] ESPN headshots resolved for {_hs_set}/{len(_hs_missing)} prospects")
        else:
            print("[pipeline] All prospects already have headshots in DB")
    except Exception as exc:
        print(f"[pipeline] Headshot lookup failed - {type(exc).__name__}: {exc} (continuing without)")

    # Save prospects to DB (age reflects ESPN DOB where available, else experience estimate)
    with get_conn() as conn:
        n_prospects = upsert_prospects(sr_prospects, conn)
        # Let context manager handle commit

    # Check after transaction completes
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) as count FROM rookie_prospects WHERE draft_class_year = %s", (draft_year,))
            count_in_db = cur.fetchone()["count"]
            print(f"[pipeline] DEBUG: Database shows {count_in_db} prospects after transaction")

    print(f"[pipeline] STAGE 1 COMPLETE: Saved {n_prospects} prospects to rookie_prospects")

    # ──────────────────────────────────────────────────────────────────────────
    print("[pipeline] ====== STAGE 2: Fetch College Stats ======")

    # Skip CFBD fetch if we already have non-zero stats in the DB for this class.
    # CFBD has a strict rate limit (~600 req/hr); completed-season stats don't
    # change, so there's no value in re-fetching those. But the in-progress
    # season (the one right before the draft year) changes weekly - always
    # refresh it so per-game rates reflect the current point in the year.
    from datetime import date as _date
    _season_complete = _date.today() >= _date(draft_year, 1, 15)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*) as count FROM rookie_prospect_source_data rsd
                JOIN rookie_prospects rp ON rsd.player_id = rp.player_id
                WHERE rp.draft_class_year = %s
                  AND (rsd.receiving_yards > 0 OR rsd.rush_yards > 0 OR rsd.pass_yards > 0)
                """,
                (draft_year,),
            )
            existing_stats = cur.fetchone()["count"]

    stats_fallback = False
    if existing_stats > 0 and _season_complete:
        print(f"[pipeline] STAGE 2 SKIPPED: {existing_stats} non-zero stat records already in DB for {draft_year}")
        n_stats = 0
    else:
        if existing_stats > 0:
            print(f"[pipeline] STAGE 2: refreshing in-progress season stats ({existing_stats} records exist)")
        # fetch_games_played=True: exact games-played counts via /games/players
        # (~51 API calls) so per-game rates are accurate mid-season instead of
        # defaulting to 12 games. The fetch is bounded and fail-soft (see
        # _stage2_live_stats): an unusable live result never reaches the
        # upsert, and the run grades from stored stats instead of dying
        # with the fetch (2026-11-22: three Sundays stale).
        cfbd_stats, stats_usable = _stage2_live_stats(
            draft_year, sr_prospects, _season_complete)
        if stats_usable:
            print(f"[pipeline] Fetched stats for {len(cfbd_stats)} players")

            with get_conn() as conn:
                n_stats = upsert_prospect_source_data(sr_prospects, cfbd_stats, draft_year, conn)

            print(f"[pipeline] STAGE 2 COMPLETE: Saved {n_stats} stat records to rookie_prospect_source_data")
        else:
            stats_fallback = True
            n_stats = 0
            print(f"[pipeline] STAGE 2 FALLBACK: live CFBD fetch produced no usable "
                  f"stats for {draft_year} - grading from the season stats already "
                  f"stored in the DB ({existing_stats} non-zero records on file)")

    # ──────────────────────────────────────────────────────────────────────────
    print("[pipeline] ====== STAGE 2b: Recruiting Pedigree + WEPA + Team Context ======")

    # v3.25: the skip is coverage-based, not any-row-based. The old
    # guard skipped whenever ANY recruiting row existed for the
    # class, so a partial attach was never topped up - and it only
    # ever ran for the active class, so the 2026 class (built
    # before this stage's current form existed, never re-targeted
    # after the September rollover) sat at zero rows while every
    # other stage ran. Below the coverage floor the attach runs,
    # and a zero-row attach for a populated class raises inside
    # attach_recruiting_for_class instead of failing soft.
    with get_conn() as conn:
        _rec_covered, _rec_total = recruiting_coverage(draft_year, conn)
    _rec_coverage = (_rec_covered / _rec_total) if _rec_total else 1.0

    if _rec_covered > 0 and _rec_coverage >= RECRUITING_COVERAGE_FLOOR:
        print(f"[pipeline] STAGE 2b SKIPPED: recruiting coverage "
              f"{_rec_covered}/{_rec_total} for {draft_year} is at or "
              f"above the {RECRUITING_COVERAGE_FLOOR:.0%} floor")
        n_recruiting = n_wepa = n_tctx = 0
    else:
        from .ingestion import (
            fetch_cfbd_wepa,
            fetch_cfbd_team_context,
        )
        wepa_data = fetch_cfbd_wepa(draft_year)
        print(f"[pipeline] Fetched WEPA data for {len(wepa_data)} players")
        team_context = fetch_cfbd_team_context(draft_year)
        print(f"[pipeline] Fetched team context for {len(team_context)} school-seasons")

        with get_conn() as conn:
            n_recruiting = attach_recruiting_for_class(
                draft_year, sr_prospects, conn)
            n_wepa = upsert_prospect_wepa(wepa_data, sr_prospects, conn)
            n_tctx = upsert_team_context(team_context, conn)

        print(f"[pipeline] STAGE 2b COMPLETE: Saved {n_recruiting} recruiting, "
              f"{n_wepa} WEPA, {n_tctx} team-context records")

    # ──────────────────────────────────────────────────────────────────────────
    print("[pipeline] ====== STAGE 3: Fetch Combine Data ======")

    combine_data = fetch_local_combine_csv(draft_year)
    print(f"[pipeline] Fetched combine data for {len(combine_data)} players")

    # Back-fill ages for prospects ESPN missed using NFLVerse combine birthdate
    # Also copy height and weight from combine data if not already present
    from datetime import date as _date
    from .espn_scraper import parse_dob_and_calculate_age as _parse_dob
    _ref = _date(draft_year, 4, 25)
    _combine_ages = 0
    _combine_height = 0
    _combine_weight = 0
    for p in sr_prospects:
        key = p["name"].lower().strip()
        combine = combine_data.get(key) or {}
        
        # Back-fill age if missing
        if not p.get("age"):
            bd = combine.get("birthdate")
            if bd:
                _, age = _parse_dob(bd, _ref)
                if age:
                    p["age"] = age
                    _combine_ages += 1
        
        # Copy height from combine if missing
        if not p.get("height_inches"):
            height = combine.get("height_inches")
            if height:
                p["height_inches"] = height
                _combine_height += 1
        
        # Copy weight from combine if missing
        if not p.get("weight_lbs"):
            weight = combine.get("weight_lbs")
            if weight:
                p["weight_lbs"] = weight
                _combine_weight += 1
    
    if _combine_ages or _combine_height or _combine_weight:
        print(f"[pipeline] Resolved {_combine_ages} ages, {_combine_height} heights, {_combine_weight} weights from combine data")
        with get_conn() as conn:
            upsert_prospects(sr_prospects, conn)
    else:
        print("[pipeline] No additional data from combine")

    # Save combine data to DB
    with get_conn() as conn:
        n_combine = upsert_prospect_athleticism(sr_prospects, combine_data, conn)

    print(f"[pipeline] STAGE 3 COMPLETE: Saved {n_combine} records to rookie_prospect_athleticism")

    # ──────────────────────────────────────────────────────────────────────────
    print("[pipeline] ====== STAGE 4: Scrape Mock Drafts ======")

    # Check if draft is complete before scraping mocks
    with get_conn() as conn:
        draft_done = is_draft_complete(draft_year, conn)

    all_mock_picks: List[Dict] = []
    n_mock_entries = 0  # Initialize to avoid UnboundLocalError when draft is complete
    n_consensus = 0     # Initialize to avoid UnboundLocalError when draft is complete

    if not draft_done:
        # 4a - CBS Sports: individual analyst mocks
        individual_mocks = scrape_individual_mocks(draft_year)
        print(f"[pipeline] Scraped {len(individual_mocks)} CBS individual mock entries")
        all_mock_picks.extend(individual_mocks)

        # 4b - FantasyPros: consensus mock (counts as one analyst "source")
        fantasypros_picks = scrape_consensus_mock_draft(draft_year)
        print(f"[pipeline] Scraped {len(fantasypros_picks)} FantasyPros consensus picks")
        for pick in fantasypros_picks:
            pick.setdefault("source", "FantasyPros")
            pick.setdefault("analyst_name", "FantasyPros Consensus")
        all_mock_picks.extend(fantasypros_picks)

        # Save all entries to DB (CBS + FantasyPros in one pass)
        with get_conn() as conn:
            n_mock_entries = upsert_mock_entries_from_scraped(all_mock_picks, draft_year, conn)

        print(f"[pipeline] STAGE 4 COMPLETE: Saved {n_mock_entries} mock entries to rookie_mock_draft_entries")
    else:
        print(f"[pipeline] Draft complete for {draft_year} - skipping mock draft scraping")

    # ──────────────────────────────────────────────────────────────────────────
    print("[pipeline] ====== STAGE 4b: Actual Draft Results (post-draft only) ======")

    with get_conn() as conn:
        draft_done = is_draft_complete(draft_year, conn)

    if draft_done:
        print(f"[pipeline] Draft complete - fetching actual {draft_year} picks from nflverse")
        actual_picks = fetch_nflverse_draft_picks(draft_year)
        if actual_picks:
            with get_conn() as conn:
                n_actual = upsert_actual_draft_picks(actual_picks, draft_year, conn)
            print(f"[pipeline] STAGE 4b COMPLETE: Stored actual picks for {n_actual} prospects")
        else:
            print("[pipeline] STAGE 4b: No actual picks fetched (nflverse data not yet available)")
    else:
        print(f"[pipeline] Draft not yet complete for {draft_year} - skipping actual pick fetch")

    # ──────────────────────────────────────────────────────────────────────────
    print("[pipeline] ====== STAGE 5: Build Mock Draft Consensus ======")

    # Build consensus only if draft is not complete
    if not draft_done:
        # Aggregate all stored entries (CBS analysts + FantasyPros) into one consensus.
        # Median pick, spread, and confidence are computed across all sources.
        with get_conn() as conn:
            consensus_map = build_consensus_from_db_entries(draft_year, conn)

        if consensus_map:
            print(f"[pipeline] Built consensus from {len(consensus_map)} players across all sources")

        # Save consensus to DB
        with get_conn() as conn:
            n_consensus = upsert_mock_consensus(consensus_map, draft_year, conn)

        print(f"[pipeline] STAGE 5 COMPLETE: Saved {n_consensus} consensus records to rookie_mock_draft_consensus")
    else:
        print(f"[pipeline] Draft complete for {draft_year} - skipping mock consensus building (will use actual picks)")
        # When draft is complete, we still need to build consensus from actual picks
        with get_conn() as conn:
            consensus_map = build_consensus_from_db_entries(draft_year, conn)
        print(f"[pipeline] Built consensus from {len(consensus_map)} actual draft picks")

    # ──────────────────────────────────────────────────────────────────────────
    print("[pipeline] ====== STAGE 5b: Draft Declarations (Returner Sweep) ======")

    # PFN's declarations tracker names the underclassmen RETURNING
    # to school; a confirmed returner is not draft-eligible this
    # cycle and must leave the pool before Stage 6 loads and grades
    # it (he is advanced one class instead — see declarations.py).
    # Fail-closed and fail-soft: any page problem changes nothing
    # and never breaks the run. Built from the 2027-01-01 manual
    # sweep that moved 27 returners out of the 2027 class by hand.
    if not draft_done:
        try:
            from .declarations import run_declarations_stage
            with get_conn() as conn:
                _decl_summary = run_declarations_stage(draft_year, conn)
            print(f"[pipeline] STAGE 5b COMPLETE: {_decl_summary['status']} "
                  f"- {_decl_summary['reason']}")
        except Exception as exc:
            print(f"[pipeline] STAGE 5b FAILED (non-fatal): "
                  f"{type(exc).__name__}: {exc}")
    else:
        print(f"[pipeline] Draft complete for {draft_year} - skipping declarations sweep")

    # ──────────────────────────────────────────────────────────────────────────
    print("[pipeline] ====== STAGE 6: Calculate Rookie Values ======")

    # Load complete prospect data from database (with seasons and athleticism)
    with get_conn() as conn:
        complete_prospects = load_prospects_from_db(draft_year, conn)

    print(f"[pipeline] Loaded {len(complete_prospects)} complete prospects from database")

    # ── Eval metrics were loaded from DB by load_prospects_from_db ─────────
    # run_rookie_evaluation_pipeline must have been called before this pipeline
    # (see scripts/populate_rookie_data.py) so metrics are already in the DB.
    n_with_eval = sum(1 for p in complete_prospects if p.get("_eval_metrics"))
    print(f"[pipeline] Eval metrics loaded from DB: {n_with_eval}/{len(complete_prospects)} prospects")
    if n_with_eval == 0:
        print("[pipeline] WARNING: No eval metrics in DB. Run evaluation pipeline first to populate them.")

    # Score prospects through the selected model (see the model
    # selection switch at the top of this module).
    # v3.4: active season year from the run calendar, once per run.
    scores = _score_prospects(
        complete_prospects,
        consensus_map,
        position_weights_override=position_weights_override,
        active_season_year=active_season_year_for_run(),
        draft_year=draft_year,
        run_date=date.today(),
    )
    print(f"[pipeline] Scored {len(scores)} prospects")

    # Translate to values
    values = translate_all(scores, complete_prospects, consensus_map)
    print(f"[pipeline] Calculated values for {len(values)} prospects")

    # Save rankings to DB
    with get_conn() as conn:
        n_rankings = upsert_rankings(scores, values, conn)
        sweep_stale_rankings(
            draft_year,
            [s["player_id"] for s in scores],
            len(complete_prospects),
            conn,
        )

    print(f"[pipeline] STAGE 6 COMPLETE: Saved {n_rankings} rankings to rookie_rankings")

    # v3.25 recruiting coverage sweep: this run graded ONE class,
    # but the attach defect was never about the active class - it
    # was that no path re-checked the classes nobody targets
    # anymore. Every class with rankings but recruiting coverage
    # below the floor gets its attach here, so a just-drafted class
    # cannot fall off the schedule at the rollover again. A
    # zero-row attach raises out of the sweep (loud, by design).
    with get_conn() as conn:
        _topped_up = ensure_recruiting_coverage(conn)
    if _topped_up:
        print(f"[pipeline] Recruiting coverage sweep topped up: "
              f"{_topped_up}")

    # ──────────────────────────────────────────────────────────────────────────
    print("[pipeline] ====== PIPELINE COMPLETE ======")
    print(f"[pipeline] Summary: {n_prospects} prospects, {n_stats} stats, {n_combine} combine, {n_mock_entries} mock entries, {n_consensus} consensus, {n_rankings} rankings")

    return {
        "draft_year": draft_year,
        "prospects": complete_prospects,
        "consensus": consensus_map,
        "scores": scores,
        "values": values,
        "stats_fallback": stats_fallback,
    }


def run_rookie_pipeline(
    draft_year: Optional[int] = None,
    position_weights_override: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Full pipeline: ingest → score → translate → persist to DB.

    Caller-supplied position_weights_override is used as-is.
    To apply calibrated weights, pass them explicitly via
    historical_calibration.get_calibrated_weights().
    """
    return run_rookie_pipeline_staged(
        draft_year,
        position_weights_override=position_weights_override,
    )


def get_rookie_rankings_from_db(draft_year: int, filter_undrafted: bool = False) -> List[Dict[str, Any]]:
    """
    Fetch persisted rankings from the database.  Returns an empty list if no
    data exists for the requested year - does not auto-run the pipeline.

    Priority: Model values table > rookie_rankings table > calculated values

    filter_undrafted: when True, exclude prospects where draft_confirmed IS NOT TRUE
                      (used after the NFL draft ends to hide players who went undrafted).
    """
    # Ensure draft_year is an integer
    draft_year = int(draft_year)
    
    # First, check if player exists in model values table
    model_values = {}
    try:
        from utils.utils import load_model_value_table
        model_table = load_model_value_table() or []
        for player in model_table:
            player_id = str(player.get('id'))
            if player_id:
                model_values[player_id] = {
                    "rookie_value": float(player.get('value', 0)),
                    "rookie_sf_value": float(player.get('sf_value', player.get('value', 0))),
                    "rookie_value_8": float(player.get('value_8', player.get('value', 0))),
                    "rookie_value_12": float(player.get('value_12', player.get('value', 0))),
                    "rookie_value_14": float(player.get('value_14', player.get('value', 0))),
                    "rookie_sf_value_8": float(player.get('sf_value_8', player.get('sf_value', player.get('value', 0)))),
                    "rookie_sf_value_12": float(player.get('sf_value_12', player.get('sf_value', player.get('value', 0)))),
                    "rookie_sf_value_14": float(player.get('sf_value_14', player.get('sf_value', player.get('value', 0)))),
                }
        print(f"[get_rookie_rankings] Found {len(model_values)} players in model values table")
    except Exception as e:
        print(f"[get_rookie_rankings] Could not load model values: {e}")
    
    if _db_available():
        try:
            from dashboard_services.db import get_conn
            with get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT
                            rr.player_id, rr.draft_class_year,
                            rp.sleeper_id, rp.draft_confirmed,
                            rp.name, rp.position, rp.school, rp.age,
                            rp.height_inches, rp.weight_lbs,
                            rp.early_declare, rp.transfer_history,
                            rp.headshot_url,
                            rr.overall_rank, rr.position_rank,
                            rr.prospect_score, rr.rookie_value, rr.rookie_sf_value,
                            rr.rookie_value_8, rr.rookie_value_12, rr.rookie_value_14,
                            rr.rookie_sf_value_8, rr.rookie_sf_value_12, rr.rookie_sf_value_14,
                            rr.tier, rr.tier_label, rr.key_reasons,
                            rr.production_score, rr.efficiency_score, rr.age_score,
                            rr.breakout_profile_score, rr.athleticism_score,
                            rr.competition_score, rr.projected_draft_capital_score,
                            rr.confidence_score, rr.calculated_at,
                            rr.recruiting_score, rr.model_version,
                            rr.archetype, rr.archetype_receipt,
                            rr.archetype_confidence,
                            rr.talent_score, rr.capital_delta,
                            rr.in_season,
                            rpr.stars AS recruit_stars,
                            rpr.composite_rating AS recruit_composite_rating,
                            rpr.national_rank AS recruit_national_rank,
                            rpr.position_rank AS recruit_position_rank,
                            rmc.projected_round, rmc.projected_pick,
                            rmc.projected_pick_low, rmc.projected_pick_high,
                            rmc.num_mocks_used, rmc.consensus_confidence,
                            rpa.forty_yard, rpa.ras_score,
                            pv.rank_change_7d
                        FROM   rookie_rankings rr
                        JOIN   rookie_prospects rp  ON rp.player_id = rr.player_id
                        LEFT   JOIN rookie_mock_draft_consensus rmc ON rmc.player_id = rr.player_id
                        LEFT   JOIN rookie_prospect_athleticism rpa ON rpa.player_id = rr.player_id
                        LEFT   JOIN rookie_prospect_recruiting rpr ON rpr.player_id = rr.player_id
                        LEFT   JOIN player_values pv ON pv.player_id = rp.sleeper_id
                        WHERE  rr.draft_class_year = %s
                          AND  (%s = FALSE OR rp.draft_confirmed = TRUE)
                        ORDER  BY rr.prospect_score DESC NULLS LAST, rr.overall_rank ASC
                        """,
                        (draft_year, filter_undrafted),
                    )
                    rows = cur.fetchall()

            if rows:
                return rows

            print(f"[pipeline] No rankings in DB for draft_year={draft_year}")
            return []
        except Exception as exc:
            print(f"[pipeline] Error loading rankings: {exc}")
            return []

    return []


def _merge_inmemory_result(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Merge in-memory pipeline output into a flat list of row dicts."""

    prospects_by_id = {p["player_id"]: p for p in result["prospects"]}
    values_by_id    = {v["player_id"]: v for v in result["values"]}
    consensus       = result["consensus"]

    rows = []
    for s in result["scores"]:
        pid = s["player_id"]
        p   = prospects_by_id.get(pid, {})
        v   = values_by_id.get(pid, {})
        dc  = consensus.get(pid, {})

        rows.append({
            "player_id":                    pid,
            "draft_class_year":             s["draft_class_year"],
            "name":                         p.get("name", pid),
            "position":                     p.get("position"),
            "school":                       p.get("school"),
            "age":                          p.get("age"),
            "height_inches":               p.get("height_inches"),
            "weight_lbs":                  p.get("weight_lbs"),
            "early_declare":               p.get("early_declare"),
            "transfer_history":            p.get("transfer_history"),
            "overall_rank":                s.get("overall_rank"),
            "position_rank":               s.get("position_rank"),
            "prospect_score":              s.get("prospect_score"),
            "rookie_value":                v.get("rookie_value"),
            "rookie_sf_value":             v.get("rookie_sf_value"),
            "tier":                        v.get("tier"),
            "tier_label":                  v.get("tier_label"),
            "key_reasons":                 s.get("key_reasons"),
            "production_score":            s.get("production_score"),
            "efficiency_score":            s.get("efficiency_score"),
            "age_score":                   s.get("age_score"),
            "breakout_profile_score":      s.get("breakout_profile_score"),
            "athleticism_score":           s.get("athleticism_score"),
            "competition_score":           s.get("competition_score"),
            "projected_draft_capital_score": s.get("projected_draft_capital_score"),
            "confidence_score":            s.get("confidence_score"),
            "archetype":                   s.get("archetype"),
            "archetype_receipt":           s.get("archetype_receipt"),
            "archetype_confidence":        s.get("archetype_confidence"),
            "talent_score":                s.get("talent_score"),
            "capital_delta":               s.get("capital_delta"),
            "in_season":                   bool(s.get("in_season")),
            "calculated_at":               None,
            "projected_round":             dc.get("projected_round"),
            "projected_pick":              dc.get("projected_pick"),
            "projected_pick_low":          dc.get("projected_pick_low"),
            "projected_pick_high":         dc.get("projected_pick_high"),
            "num_mocks_used":              dc.get("num_mocks_used"),
            "consensus_confidence":        dc.get("consensus_confidence"),
            "forty_yard":                  (p.get("athleticism") or {}).get("forty_yard"),
            "ras_score":                   (p.get("athleticism") or {}).get("ras_score"),
        })
    return rows
