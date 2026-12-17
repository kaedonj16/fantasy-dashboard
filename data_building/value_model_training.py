# dashboard_services/value_model_training.py

from __future__ import annotations

import logging
import json
import os
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from dashboard_services.api import get_nfl_state
from dashboard_services.picks import is_dead_pick, load_pick_value_table
from data_building.external_data.player_history import load_player_history_df, build_player_history_features
from data_building.external_data.player_investment import load_player_investment_context
from data_building.value_guardrails import basket_mean, blend_wls_value, breaker_cap, ema_anchor_scale, headroom_capped, joint_clamp_pair, move_directions_agree, overmarket_capped, qb_te_fc_capped, quantile_map_to_reference, scarcity_curve_correct, sf_nonqb_floor
from utils.paths import DATA_DIR
from utils.utils import load_teams_index, bucket_for_slot, normalize_name, load_players_index, load_model_value_table
from utils.coerce import safe_int as _safe_int

# ------------------------------------------------
# Paths / constants
# ------------------------------------------------

DYNASTYPROCESS_VALUES_PATH = DATA_DIR / "dynastyprocess_values.csv"
FANTASYCALC_VALUES_PATH    = DATA_DIR / "fantasycalc_api_values.csv"

# Cache file that persists the smoothed 1QB normalization scale across runs.
# NOTE: Render's web/cron services run on an ephemeral filesystem (no persistent
# disk in render.yaml), so this file is wiped on every deploy/restart and the
# two services never share it. The scale is therefore persisted in Postgres
# (pipeline_state table) as the durable source of truth; the file is kept only
# as a local-dev / DB-unavailable fallback. Losing the smoothed scale forces a
# fall back to the raw scale, which makes the whole player pool jump in value
# whenever the top non-QB anchor drifts — the bug this persistence prevents.
_SCALE_CACHE_PATH = DATA_DIR.parent / "cache" / "value_scale_1qb.json"
_SCALE_STATE_KEY = "value_scale_1qb"
# Weight given to TODAY's raw scale when blending with yesterday's smoothed scale.
# 0.15 means a true 10% shift in the top player's value only moves the scale ~1.5%
# today; it takes ~2 weeks to fully propagate — preventing overnight team-value swings.
_SCALE_EMA_ALPHA = 0.15

# --- 1QB ceiling anchor (basket) -------------------------------------------
# The 1QB scale pins the top non-QB to 999.9. Anchoring to a SINGLE player (the
# max) means that player's day-to-day drift drags every other player inversely:
# when the anchor ticks up, the scale shrinks and the whole board declines even
# though nothing about those players changed. To break that, the anchor is a
# basket — the mean of the top N non-QBs — so one player moving shifts it ~N×
# less. A separate slowly-moving "headroom" ratio (top-1 / basket) keeps the #1
# sitting at ~999.9 without letting the #1 re-introduce single-player sensitivity.
_ANCHOR_BASKET_N        = 5
_BASKET_STATE_KEY       = "value_basket_1qb"      # smoothed basket mean
_HEADROOM_STATE_KEY     = "value_headroom_1qb"    # smoothed top1/basket ratio
_ANCHOR_SCALE_1QB_STATE_KEY = "value_anchor_scale_1qb"  # EMA-smoothed 1QB anchor scale factor
_ANCHOR_SCALE_SF_STATE_KEY  = "value_anchor_scale_sf"   # EMA-smoothed SF anchor scale factor
_BASKET_EMA_ALPHA       = 0.15   # basket tracks genuine tier drift over ~2 weeks
_HEADROOM_EMA_ALPHA     = 0.04   # headroom is near-fixed: a #1 pulling away just
                                 # rides the 999.9 cap rather than compressing all


def _load_persisted_scale() -> float:
    """Return the last smoothed 1QB normalization scale.

    Prefers the durable Postgres store (survives deploys and is shared by the
    web + cron services); falls back to the ephemeral file cache only when the
    DB is unavailable (local dev / outage). Returns 0.0 when no prior scale
    exists, which signals the caller to use today's raw scale unsmoothed.
    """
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pipeline_state (
                    key TEXT PRIMARY KEY,
                    value DOUBLE PRECISION,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            row = conn.execute(
                "SELECT value FROM pipeline_state WHERE key = %s",
                (_SCALE_STATE_KEY,),
            ).fetchone()
        if row and row.get("value"):
            return float(row["value"])
    except Exception:
        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
    try:
        return float(json.loads(_SCALE_CACHE_PATH.read_text()).get("scale", 0) or 0)
    except Exception:
        return 0.0


def _persist_scale(scale: float) -> None:
    """Persist the smoothed scale durably to Postgres and to the file fallback."""
    rounded = round(float(scale), 6)
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pipeline_state (
                    key TEXT PRIMARY KEY,
                    value DOUBLE PRECISION,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            conn.execute(
                """
                INSERT INTO pipeline_state (key, value, updated_at)
                VALUES (%s, %s, NOW())
                ON CONFLICT (key) DO UPDATE
                    SET value = excluded.value, updated_at = NOW()
                """,
                (_SCALE_STATE_KEY, rounded),
            )
    except Exception:
        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
    try:
        _SCALE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _SCALE_CACHE_PATH.write_text(json.dumps({"scale": rounded}))
    except Exception:
        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)


def _load_state(key: str) -> float:
    """Read a single durable float from pipeline_state. Returns 0.0 if absent."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pipeline_state (
                    key TEXT PRIMARY KEY,
                    value DOUBLE PRECISION,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            row = conn.execute(
                "SELECT value FROM pipeline_state WHERE key = %s", (key,)
            ).fetchone()
        if row and row.get("value"):
            return float(row["value"])
    except Exception:
        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
    return 0.0


def _save_state(key: str, value: float) -> None:
    """Write a single durable float to pipeline_state (best-effort)."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pipeline_state (
                    key TEXT PRIMARY KEY,
                    value DOUBLE PRECISION,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            conn.execute(
                """
                INSERT INTO pipeline_state (key, value, updated_at)
                VALUES (%s, %s, NOW())
                ON CONFLICT (key) DO UPDATE
                    SET value = excluded.value, updated_at = NOW()
                """,
                (key, round(float(value), 6)),
            )
    except Exception:
        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

def _load_prev_board_from_db() -> dict[str, dict]:
    """Load yesterday's player values from player_value_history (durable Postgres store).

    Returns a dict keyed by player_id with the same value keys as model_values.json
    so the ±10%/day per-player move clamp has a reliable baseline even on Render's
    ephemeral cron containers where model_values.json is the committed (stale) file.
    """
    try:
        from datetime import date as _date
        from dashboard_services.db import get_conn as _get_conn
        _today = _date.today().isoformat()
        with _get_conn() as _conn:
            _row = _conn.execute(
                """
                SELECT MAX(as_of_date) AS d
                FROM player_value_history
                WHERE source = 'model' AND as_of_date < %s
                """,
                (_today,),
            ).fetchone()
            if not _row or not _row["d"]:
                return {}
            _prev_date = str(_row["d"])
            _rows = _conn.execute(
                """
                SELECT player_id, value, sf_value, team,
                       value_8, value_12, value_14,
                       sf_value_8, sf_value_12, sf_value_14
                FROM player_value_history
                WHERE source = 'model' AND as_of_date = %s
                """,
                (_prev_date,),
            ).fetchall()
        result: dict[str, dict] = {}
        for _r in _rows:
            result[str(_r["player_id"])] = {
                "value":       float(_r["value"]       or 0),
                "sf_value":    float(_r["sf_value"]    or 0),
                "value_8":     float(_r["value_8"]     or 0),
                "value_12":    float(_r["value_12"]    or 0),
                "value_14":    float(_r["value_14"]    or 0),
                "sf_value_8":  float(_r["sf_value_8"]  or 0),
                "sf_value_12": float(_r["sf_value_12"] or 0),
                "sf_value_14": float(_r["sf_value_14"] or 0),
                # Yesterday's NFL team, for the move-cap event breaker's
                # team-change signal (trade / FA signing since the last
                # snapshot). May be absent on older history rows.
                "team":        str(_r["team"] or ""),
            }
        print(f"[rewrite_value_table] prev board from DB: {len(result)} players (as_of={_prev_date})")
        return result
    except Exception as _e:
        print(f"[rewrite_value_table] prev board DB load failed: {_e}")
        return {}


def reset_basket_state() -> None:
    """Reset basket/headroom pipeline state to 0 so the next model run uses the raw basket.

    Call this before build_daily_model_values() when historical DB state is
    contaminated (e.g. from old max-anchor runs that stored basket ≈ 999.9).
    After the reset, _load_state returns 0.0, which makes the basket-smoothing
    code skip EMA blending and use only the current run's raw basket — giving
    an immediate correct _1qb_scale instead of waiting weeks for EMA decay.
    """
    _save_state(_BASKET_STATE_KEY, 0.0)
    _save_state(_HEADROOM_STATE_KEY, 0.0)
    _save_state(_ANCHOR_SCALE_1QB_STATE_KEY, 0.0)
    _save_state(_ANCHOR_SCALE_SF_STATE_KEY, 0.0)
    print("[value_model] Basket/headroom pipeline state reset to 0 — next run uses raw basket")


FANTASYCALC_URL = (
    "https://api.fantasycalc.com/values/current"
    "?isDynasty=true&numQbs=1&numTeams=10&ppr=1"
)

CORE_POSITIONS = {"QB", "RB", "WR", "TE"}


# ------------------------------------------------
# Small helpers
# ------------------------------------------------

def _safe_float(x, default: float = 0.0) -> float:
    try:
        if x is None:
            return float(default)
        if isinstance(x, str) and not x.strip():
            return float(default)
        if pd.isna(x):
            return float(default)
        return float(x)
    except Exception:
        return float(default)


def _current_season_from_state() -> int:
    state = get_nfl_state() or {}
    season = state.get("season")
    if season is None:
        return date.today().year
    return _safe_int(season, date.today().year)


def _pick_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


# ------------------------------------------------
# Season helpers
# ------------------------------------------------

def get_training_seasons(current_season: int, num_past_seasons: int = 2) -> list[int]:
    current_season = int(current_season)
    start = current_season - num_past_seasons
    return list(range(start, current_season + 1))


# ------------------------------------------------
# History feature loader
# ------------------------------------------------

def load_history_feature_df(current_season: int) -> pd.DataFrame:
    seasons = get_training_seasons(current_season, 2)

    frames = []
    for season in seasons:
        try:
            season_df = load_player_history_df(season)
            if season_df is not None and not season_df.empty:
                frames.append(season_df)
        except FileNotFoundError:
            continue

    if not frames:
        return pd.DataFrame()

    history_df = pd.concat(frames, ignore_index=True)
    return build_player_history_features(history_df)


def load_player_investment_df() -> pd.DataFrame:
    df = load_player_investment_context()
    if df is None or df.empty:
        return pd.DataFrame()

    keep_cols = [
        "sleeper_id",
        "draft_year",
        "draft_round",
        "draft_pick",
        "draft_capital_score",
        "draft_capital_pos_pct",
        "contract_total_value",
        "contract_apy",
        "guaranteed_money",
        "fully_guaranteed_money",
        "guaranteed_pct",
        "contract_score",
        "team_investment_score",
        "years_to_fa",
        "contract_apy_pos_pct",
        "guaranteed_money_pos_pct",
        "guaranteed_pct_pos_pct",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]

    out = df[keep_cols].copy()
    if "sleeper_id" in out.columns:
        out["sleeper_id"] = out["sleeper_id"].astype(str)
    return out


# ------------------------------------------------
# Advanced metrics loader
# ------------------------------------------------

def load_advanced_metrics_df() -> pd.DataFrame:
    """
    Load advanced efficiency metrics from the database.

    Returns dataframe with player_id (renamed to sleeper_id) and all metrics.
    Uses most recent available data (current or previous season).
    Falls back to empty dataframe if metrics aren't available.
    """
    try:
        from data_building.advanced_metrics import get_player_metrics
        from dashboard_services.db import get_conn

        with get_conn() as conn:
            # Get latest date with metrics (regardless of season)
            latest = conn.execute("""
                SELECT MAX(as_of_date) as max_date
                FROM player_advanced_metrics
            """).fetchone()

            if not latest or not latest["max_date"]:
                print("[value_model] No advanced metrics available yet")
                return pd.DataFrame()

            latest_date = latest["max_date"]

            # Load all metrics for latest date, including rookie evaluation columns.
            # rookie_eval_* columns are null for established NFL players (default 0 in model)
            # and populated for current draft-class prospects.
            rows = conn.execute("""
                SELECT
                    player_id,
                    yards_per_target,
                    catch_rate,
                    yards_per_reception,
                    target_quality_score,
                    yards_per_carry,
                    yards_per_touch,
                    rush_td_rate,
                    yards_per_attempt,
                    completion_pct,
                    td_rate,
                    int_rate,
                    snap_share,
                    opportunity_share,
                    red_zone_usage,
                    role_score,
                    usage_trend,
                    efficiency_trend,
                    -- Rookie evaluation columns (null for non-rookies; filled with 0 below)
                    rookie_eval_routes_run,
                    rookie_eval_yprr,
                    rookie_eval_tprr,
                    rookie_eval_yac_per_att,
                    rookie_eval_mtf_per_att,
                    rookie_eval_explosive_run_rate,
                    rookie_eval_adjusted_comp_pct,
                    rookie_eval_twp_rate,
                    rookie_eval_player_level_sos,
                    rookie_eval_perf_vs_top_def,
                    CASE WHEN rookie_eval_true_early_declare THEN 1 ELSE 0 END
                        AS rookie_eval_true_early_declare_flag,
                    rookie_eval_draft_class_year,
                    rookie_eval_completeness,
                    rookie_eval_prospect_score,
                    CASE WHEN rookie_eval_is_rookie THEN 1 ELSE 0 END
                        AS rookie_eval_is_rookie_flag
                FROM player_advanced_metrics
                WHERE as_of_date = %s
            """, (latest_date,)).fetchall()

            df = pd.DataFrame([dict(row) for row in rows])

            if df.empty:
                print("[value_model] Advanced metrics table is empty")
                return pd.DataFrame()

            # Rename player_id to sleeper_id for joining
            df = df.rename(columns={"player_id": "sleeper_id"})
            df["sleeper_id"] = df["sleeper_id"].astype(str)

            # Check if metrics are from previous season
            from datetime import datetime, date as dt_date
            today = dt_date.today()
            metrics_date = datetime.strptime(str(latest_date), "%Y-%m-%d").date()
            days_old = (today - metrics_date).days

            if days_old > 30:
                print(
                    f"[value_model] Using advanced metrics from {latest_date} ({days_old} days old - likely previous season)")
            else:
                print(f"[value_model] Loaded {len(df)} players with current advanced metrics")

            return df

    except Exception as e:
        print(f"[value_model] Failed to load advanced metrics: {e}")
        return pd.DataFrame()


# ------------------------------------------------
# Internal stats loader
# ------------------------------------------------

def load_internal_stats_df() -> pd.DataFrame:
    value_path = DATA_DIR / "usage_table.json"
    if not value_path.exists():
        raise FileNotFoundError(f"No internal value table found at {value_path}")

    with value_path.open("r", encoding="utf-8") as f:
        players = json.load(f)

    df = pd.json_normalize(players)

    rename_map = {
        "id": "sleeper_id",
        "value": "internal_value_raw",
        "usage.games": "games",
        "usage.avg_off_snap_pct": "avg_off_snap_pct",
        "usage.avg_off_snaps": "avg_off_snaps",
        "usage.avg_targets": "avg_targets",
        "usage.avg_receptions": "avg_receptions",
        "usage.avg_rec_yards": "avg_rec_yards",
        "usage.avg_rec_tds": "avg_rec_tds",
        "usage.avg_carries": "avg_carries",
        "usage.avg_rush_yards": "avg_rush_yards",
        "usage.avg_rush_tds": "avg_rush_tds",
        "usage.ppr_ppg": "ppr_ppg",
        "usage.half_ppr_ppg": "half_ppr_ppg",
        "usage.std_scoring_ppg": "std_scoring_ppg",
        "usage.std_ppg": "std_ppg",
        "usage.rec_rz_tgt_pg": "rec_rz_tgt_pg",
        "usage.rush_rz_att_pg": "rush_rz_att_pg",
        "usage.avg_pass_att": "avg_pass_att",
        "usage.avg_pass_cmp": "avg_pass_cmp",
        "usage.avg_pass_yds": "avg_pass_yds",
        "usage.avg_pass_tds": "avg_pass_tds",
        "usage.avg_pass_int": "avg_pass_int",
        "usage.target_share": "target_share",
        "usage.target_share_pct": "target_share_pct",
        "usage.total_targets": "total_targets",
    }

    df = df.rename(columns=rename_map)

    if "sleeper_id" not in df.columns:
        raise ValueError("usage_table is missing 'id'/'sleeper_id'")

    df["sleeper_id"] = df["sleeper_id"].astype(str)
    df["internal_value"] = df.get("internal_value_raw", np.nan)

    teams_index = load_teams_index() or {}

    team_rows = []
    for abbr, meta in teams_index.items():
        team_rows.append(
            {
                "team": abbr,
                "team_pass_att_pg": meta.get("pass_att_pg"),
                "team_off_snaps_pg": meta.get("off_snaps_pg"),
                "team_games_tracked": meta.get("games_tracked"),
                "team_rush_att_pg": meta.get("rush_att_pg"),
                "team_rush_yds_pg": meta.get("rush_yds_pg"),
                "team_pass_yds_pg": meta.get("pass_yds_pg"),
            }
        )

    team_df = pd.DataFrame(team_rows)
    internal_df = df.merge(team_df, on="team", how="left")

    return internal_df


# ------------------------------------------------
# FantasyCalc loader
# ------------------------------------------------

def load_fantasycalc_df(path: Path = FANTASYCALC_VALUES_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected FantasyCalc CSV at {path}. "
            "Export api data into fantasycalc_api_values.csv first."
        )

    df_raw = pd.read_csv(path)

    sid_col = _pick_col(df_raw, [
        "sleeper_id", "id", "player_id", "sleeperId", "player.sleeperId"
    ])
    val_col = _pick_col(df_raw, [
        "fc_value", "value", "dynasty_value", "player_value"
    ])

    if sid_col is None or val_col is None:
        raise ValueError(
            f"Could not find sleeper_id/value columns in {path}. "
            f"Columns present: {list(df_raw.columns)}"
        )

    name_col = _pick_col(df_raw, ["name", "player", "player_name", "player.name"])
    pos_col = _pick_col(df_raw, ["position", "pos", "player.position"])
    team_col = _pick_col(df_raw, ["team", "maybeTeam", "player.team"])
    rank_col = _pick_col(df_raw, ["fc_rank", "overallRank", "rank", "overall_rank"])
    age_col = _pick_col(df_raw, ["fc_age", "maybeAge", "age", "player_age"])

    rows = []
    for _, r in df_raw.iterrows():
        sid = r.get(sid_col)
        if pd.isna(sid):
            continue

        rows.append(
            {
                "sleeper_id": str(sid),
                "name": r.get(name_col) if name_col else None,
                "position": r.get(pos_col) if pos_col else None,
                "team": r.get(team_col) if team_col else None,
                "fc_value": r.get(val_col),
                "fc_rank": r.get(rank_col) if rank_col else None,
                "fc_age": r.get(age_col) if age_col else None,
            }
        )

    df = pd.DataFrame(rows)
    return df


# ------------------------------------------------
# DynastyProcess loader
# ------------------------------------------------

def _suffix(rnd: int) -> str:
    if rnd == 1:
        return "st"
    if rnd == 2:
        return "nd"
    if rnd == 3:
        return "rd"
    return "th"


def load_dynastyprocess_df(
        path: Path = DYNASTYPROCESS_VALUES_PATH,
        pick_value_lookup: Dict[str, float] = None,
        years=(2025, 2026, 2027, 2028),
        rounds=(1, 2, 3),
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing DP CSV at {path}")

    df = pd.read_csv(path)

    dp_value_col = "value_1qb"
    if dp_value_col not in df.columns:
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if not numeric_cols:
            raise ValueError(f"No numeric value columns found in {path}")
        dp_value_col = "value" if "value" in numeric_cols else numeric_cols[0]

    name_col = "player" if "player" in df.columns else (
        "Player" if "Player" in df.columns else df.columns[0]
    )
    pos_col = "pos" if "pos" in df.columns else (
        "position" if "position" in df.columns else None
    )
    team_col = "team" if "team" in df.columns else None

    names = df[name_col].astype(str)
    positions = df[pos_col].astype(str) if pos_col else pd.Series([""] * len(df))

    def looks_like_pick(name: str):
        s = name.lower().strip()
        return bool(re.match(r"^\d{4}\s+(early|mid|late)\s+\d+(st|nd|rd|th)$", s))

    pick_mask = names.apply(looks_like_pick)
    positions = positions.where(~pick_mask, other="PICK")

    out = pd.DataFrame({
        "dp_name": names,
        "dp_position": positions,
        "dp_team": df[team_col] if team_col else None,
        "dp_value_raw": df[dp_value_col],
    })

    synthetic_rows = []
    if pick_value_lookup is None:
        pick_value_lookup = {}

    for yr in years:
        for rnd in rounds:
            for tier in ("Early", "Mid", "Late"):
                pick_name = f"{yr} {tier} {rnd}{_suffix(rnd)}"
                synthetic_rows.append({
                    "dp_name": pick_name,
                    "dp_position": "PICK",
                    "dp_team": None,
                    "dp_value_raw": float(pick_value_lookup.get(pick_name, 0.0)),
                })

    picks_df = pd.DataFrame(synthetic_rows)
    out = pd.concat([out, picks_df], ignore_index=True)

    return out


# ------------------------------------------------
# DynastyProcess staleness (2026-10-29)
# ------------------------------------------------
# DP is an expert-consensus feed that updates roughly weekly. When the
# loaded scrape is old, its board lags the live market (e.g. the
# 2026-10-23 scrape still ranked Bijan Robinson over Jahmyr Gibbs days
# after Gibbs' value had moved), so the 1QB market blend halves DP's
# weight until a fresher scrape lands.
DP_FRESH_WEIGHT = 0.20   # normal DynastyProcess weight in the 1QB blend
DP_STALE_WEIGHT = 0.10   # weight when the newest scrape is stale
DP_STALE_DAYS = 5        # scrape age (days) beyond which DP counts as stale


# ------------------------------------------------
# Second market source matching (KTC primary, DP fallback)
# ------------------------------------------------
# KeepTradeCut is the primary second source in the dynasty market blend;
# DynastyProcess fills only the players KTC does not cover (or the whole
# board when the KTC file is missing/stale). Neither source carries
# Sleeper IDs, so both match on (name, team). The match must be
# canonicalized on BOTH sides: DP spells names with suffixes the site
# drops ("Kenneth Walker III", "Patrick Mahomes II", "Marvin Harrison
# Jr.") and uses "JAC" where the site uses "JAX" — the old exact-match
# lookup silently missed 13 of DP's top 100, leaving those players
# effectively FC-only.
# Team spellings also differ by source: DP uses "JAC" for the site's
# "JAX", and KTC uses its own 3-letter forms (KCC, GBP, NEP, NOS, SFO,
# TBB, LVR) for the site's KC/GB/NE/NO/SF/TB/LV. (Verified against the
# live KTC dataset 2026-10-30: without these, every Chief, Packer,
# Patriot, Saint, 49er, Buccaneer and Raider silently missed KTC.)
_MARKET_TEAM_CANON = {
    "JAC": "JAX", "WSH": "WAS", "LA": "LAR",
    "KCC": "KC", "GBP": "GB", "NEP": "NE", "NOS": "NO",
    "SFO": "SF", "TBB": "TB", "LVR": "LV",
}

# Weight the second source carries when KTC supplies the value (the same
# slot DP held: 0.20 in the 1QB blend; SF uses its own 0.30 below).
KTC_FRESH_WEIGHT = 0.20

# Minority weight the (curve-corrected) second source carries for QB/TE
# on the 1QB board, against FC's 0.40 — a 20% share of the two-source
# blend instead of 33%, so the flatter second-source curve cannot lead
# 1QB QB/TE pricing (see market_blend_value).
QB_TE_SECOND_WEIGHT = 0.10


def market_match_key(name, team) -> tuple[str, str]:
    """Canonical (name, team) key for name-matched market sources.

    normalize_name strips suffixes (Jr/Sr/II/III/IV/V), periods,
    apostrophes and hyphens, so "Kenneth Walker III" (DP/KTC spelling)
    and "Kenneth Walker" (site spelling) land on the same key.
    """
    team_key = str(team or "").strip().upper()
    team_key = _MARKET_TEAM_CANON.get(team_key, team_key)
    return (normalize_name(str(name or "")), team_key)


def market_map_lookup(value_map: dict, key) -> float:
    """Look a player up in a name+team keyed market map.

    Exact key first. When the team leg misses (a mid-season trade one
    source has registered and the other has not), fall back to the name
    alone, but ONLY when that name is unambiguous in the map: a shared
    name (Josh Allen the QB vs Josh Allen the LB) never guesses.
    """
    if key in value_map:
        return float(value_map[key])
    name = key[0]
    vals = [v for (n, _t), v in value_map.items() if n == name]
    return float(vals[0]) if len(vals) == 1 else 0.0


def second_source_pick(ktc_norm: float, dp_norm: float) -> tuple[float, bool]:
    """Pick the second-source normalized value for one player.

    Returns (value, from_ktc): KTC wins when it covers the player,
    otherwise DP fills in, otherwise 0.0 (absent; the blend renormalizes
    over present sources).
    """
    if ktc_norm and float(ktc_norm) > 0:
        return float(ktc_norm), True
    if dp_norm and float(dp_norm) > 0:
        return float(dp_norm), False
    return 0.0, False


def market_blend_value(fc_val: float, ktc_norm: float, dp_norm: float,
                       *, dp_weight: float,
                       position: str | None = None) -> tuple[float, float]:
    """The 1QB market blend for one player.

    FantasyCalc at 0.40 plus the second source at 0.20, renormalized over
    the sources that cover the player. KTC supplies the second source at
    the full weight when present; a DP fill carries DP's staleness-aware
    weight instead, so with no fresh KTC anywhere this is exactly the
    old FC+DP blend. Returns (blended_value, second_source_value_used).

    QB/TE pricing (2026-11-30): QBs and TEs stay a genuine multi-source
    blend — no position is ever priced from a single source — but the
    second source enters differently than for RB/WR, because its curve
    is far flatter at those positions and systematically lifted 1QB
    QB/TE values (QB1 reached #6 overall, TE1 #5). Two general
    corrections apply to every QB/TE identically: (1) the second-source
    read is steepened by scarcity_curve_correct toward the 1QB scarcity
    shape, and (2) it carries a minority weight (QB_TE_SECOND_WEIGHT
    against FC's 0.40), so FC's trade-priced 1QB scarcity leads while
    the second source and, downstream, the WLS trade market still move
    the value. When FC does not cover a QB/TE, the (corrected) second
    source remains as the only signal rather than zeroing the player.
    """
    sec_val, from_ktc = second_source_pick(ktc_norm, dp_norm)
    if (position or "").upper() in ("QB", "TE"):
        sec_val = scarcity_curve_correct(sec_val)
        w_sec = QB_TE_SECOND_WEIGHT
        weighted_sum = 0.0
        total_weight = 0.0
        if fc_val and float(fc_val) > 0:
            weighted_sum += 0.40 * float(fc_val)
            total_weight += 0.40
        if sec_val > 0:
            weighted_sum += w_sec * sec_val
            total_weight += w_sec
        blended = weighted_sum / total_weight if total_weight > 0 else 0.0
        return blended, sec_val
    w_sec = KTC_FRESH_WEIGHT if from_ktc else dp_weight
    weighted_sum = 0.0
    total_weight = 0.0
    if fc_val and float(fc_val) > 0:
        weighted_sum += 0.40 * float(fc_val)
        total_weight += 0.40
    if sec_val > 0:
        weighted_sum += w_sec * sec_val
        total_weight += w_sec
    blended = weighted_sum / total_weight if total_weight > 0 else 0.0
    return blended, sec_val


# Minimum players with both an FC 1QB and an FC SF value before a
# position's SF factor is trusted; below that the position falls back
# to factor 1.0 (see sf_prior_value).
SF_FACTOR_MIN_PLAYERS = 3


def fc_sf_position_factors(fc_1qb_raw: dict, fc_sf_raw: dict) -> dict[str, float]:
    """Per-position Superflex factors from FantasyCalc's own two boards.

    ``fc_1qb_raw`` / ``fc_sf_raw`` map player_id -> (position, raw FC
    value). FC's SF board is its 1QB board scaled by a per-position
    factor (verified on the stored snapshot: QB ~1.85, RB ~0.91,
    WR ~0.99, TE ~1.08, with zero non-QB reordering), so the factor for
    a position is the median SF/1QB ratio over the players present on
    both boards that run. Positions with fewer than
    SF_FACTOR_MIN_PLAYERS paired players are omitted; callers fall
    back to 1.0 for them.
    """
    import statistics

    ratios: dict[str, list[float]] = {}
    for pid, (pos, val_1qb) in (fc_1qb_raw or {}).items():
        sf_entry = (fc_sf_raw or {}).get(pid)
        if not sf_entry:
            continue
        pos_sf, val_sf = sf_entry
        position = str(pos or pos_sf or "").strip().upper()
        if not position:
            continue
        try:
            v1, vsf = float(val_1qb), float(val_sf)
        except (TypeError, ValueError):
            continue
        if v1 > 0 and vsf > 0:
            ratios.setdefault(position, []).append(vsf / v1)
    return {
        pos: float(statistics.median(rs))
        for pos, rs in ratios.items()
        if len(rs) >= SF_FACTOR_MIN_PLAYERS and float(statistics.median(rs)) > 0
    }


def sf_prior_value(blend_1qb_value: float, position: str | None,
                   factors: dict[str, float]) -> float:
    """The Superflex prior for one player (Option A, 2026-12-16).

    Built from the SAME 1QB market blend as the 1QB prior, scaled by
    the player's per-position FC SF factor. Within a position every
    player is multiplied by the same positive factor, so the SF
    prior's within-position order is the 1QB prior's order by
    construction; only QBs (and, mildly, TEs) change level, via their
    factor. The old SF prior blended in the KTC-Superflex / DP-2QB
    boards, whose independent non-QB order imported positional flips
    that were never intended (the SF boards were adopted only for the
    QB premium). A position missing from ``factors`` (no usable FC SF
    data that run) falls back to factor 1.0: the player keeps his 1QB
    blend value rather than being zeroed.
    """
    if not blend_1qb_value or float(blend_1qb_value) <= 0:
        return 0.0
    factor = (factors or {}).get(str(position or "").strip().upper(), 1.0)
    return float(blend_1qb_value) * float(factor)


def dp_effective_weight(dp_frame=None, *, today: date | None = None) -> tuple[float, Optional[date]]:
    """Effective DynastyProcess weight for the 1QB market blend.

    Reads the newest ``scrape_date`` in the loaded (raw) DP frame: more
    than DP_STALE_DAYS before `today` -> DP_STALE_WEIGHT, otherwise
    DP_FRESH_WEIGHT. A missing/unparseable scrape_date (or no frame)
    keeps DP_FRESH_WEIGHT - absence of evidence is not staleness.
    Returns (weight, newest_scrape_date_seen_or_None).
    """
    newest: Optional[date] = None
    try:
        if dp_frame is not None and "scrape_date" in getattr(dp_frame, "columns", []):
            parsed = pd.to_datetime(dp_frame["scrape_date"], errors="coerce")
            parsed = parsed.dropna()
            if len(parsed):
                newest = parsed.max().date()
    except Exception:
        newest = None
    if newest is None:
        return DP_FRESH_WEIGHT, None
    if ((today or date.today()) - newest).days > DP_STALE_DAYS:
        return DP_STALE_WEIGHT, newest
    return DP_FRESH_WEIGHT, newest


# ------------------------------------------------
# Engine loader
# ------------------------------------------------

# ------------------------------------------------
# Draft values helpers
# ------------------------------------------------

# ------------------------------------------------
# Training data builder
# ------------------------------------------------

# ------------------------------------------------
# Target normalization helper
# ------------------------------------------------

# ------------------------------------------------
# Model training
# ------------------------------------------------

# ------------------------------------------------
# Inference helpers
# ------------------------------------------------

def build_inference_dataframe() -> pd.DataFrame:
    current_season = _current_season_from_state()

    internal_df = load_internal_stats_df()
    history_features_df = load_history_feature_df(current_season)
    investment_df = load_player_investment_df()
    advanced_metrics_df = load_advanced_metrics_df()

    df = internal_df.copy()

    if history_features_df is not None and not history_features_df.empty:
        history_features_df = history_features_df.copy()
        history_features_df["sleeper_id"] = history_features_df["sleeper_id"].astype(str)
        df = df.merge(
            history_features_df,
            on="sleeper_id",
            how="left",
            suffixes=("", "_hist"),
        )

    if investment_df is not None and not investment_df.empty:
        df = df.merge(investment_df, on="sleeper_id", how="left")

    # ADVANCED METRICS: Merge efficiency metrics
    if advanced_metrics_df is not None and not advanced_metrics_df.empty:
        df = df.merge(advanced_metrics_df, on="sleeper_id", how="left")

    if "age" not in df.columns:
        if "fc_age" in df.columns:
            df["age"] = pd.to_numeric(df["fc_age"], errors="coerce")
        elif "age" in df.columns:
            df["age"] = pd.to_numeric(df["age"], errors="coerce")

    return df


# ------------------------------------------------
# Rewrite usage table with model outputs
# ------------------------------------------------

def _daily_move_cap() -> float:
    """Max fractional day-over-day move for a board value.

    Defaults to ±10%/day (raised from ±2%/day on 2026-10-16, Kaedon's call:
    at 2%/day the board took weeks to converge to the fresh market blend
    after a shock). VALUE_MOVE_CAP_OVERRIDE lets a one-off run bypass the
    clamp for an intentional board reset (set e.g. "50" ≈ unclamped for one
    run, then unset). Since 2026-12-16 this is the ONLY player-value clamp:
    the WLS write layer no longer clamps calibrated values (two 10% clamps
    in series capped a move twice). The pick clamp in trade_value_model
    still reads the same env var for its own track.
    """
    return float(os.environ.get("VALUE_MOVE_CAP_OVERRIDE", "0.10"))


def _clamp_board_value(cur: float, old: float, cap: float) -> float:
    """Bound a new board value to ±cap of yesterday's stored value."""
    _lo = old * (1.0 - cap)
    _hi = old * (1.0 + cap)
    return round(min(max(float(cur), _lo), _hi), 1)


def _load_ir_pids() -> set:
    """Player ids with an IR / season-ending designation in the ESPN injury
    cache the pipeline already maintains (dashboard_services.injury_return,
    refreshed daily by cron). Disk cache only, stale allowed: this feeds
    the move-cap event breaker, so a day-old designation is fine and a
    fetch must never block or fail the board build. Empty on any problem.
    """
    try:
        from dashboard_services.injury_return import _load_disk
        rows = _load_disk(allow_stale=True) or {}
    except Exception:
        return set()
    out = set()
    for pid, row in rows.items():
        status = str((row or {}).get("status") or "").upper()
        if "INJURED RESERVE" in status or status == "IR" or "SEASON" in status:
            out.add(str(pid))
    return out


def rewrite_value_table_with_model() -> Path:
    source_path = DATA_DIR / "usage_table.json"
    if not source_path.exists():
        raise FileNotFoundError(f"No usage table file at {source_path}")

    with source_path.open("r", encoding="utf-8") as f:
        players = json.load(f)

    inference_df = build_inference_dataframe()

    # Load WLS calibrated SF values (produced by trade_value_model.py).
    # These are market-derived QB SF values from real dynasty trades.
    # Used instead of a hardcoded boost so QB SF values reflect actual trade markets.
    # Confidence-weighted WLS blend inputs: the market-derived 1QB/SF values plus
    # each player's trade "backing" (decayed trade weight). Players with heavy
    # trade history lean fully on WLS; thin-data players lean on the vendor/engine
    # blend. Missing columns/rows degrade gracefully (weight 0 → vendor blend).
    wls_1qb_values: dict[str, float] = {}
    wls_sf_values: dict[str, float] = {}
    wls_backing: dict[str, float] = {}
    wls_backing_sf: dict[str, float] = {}
    try:
        from dashboard_services.db import get_conn as _get_conn
        with _get_conn() as _conn:
            _wls_rows = _conn.execute(
                "SELECT player_id, calibrated_value_1qb, calibrated_value_sf, "
                "       calibration_backing, calibration_backing_sf "
                "FROM player_values"
            ).fetchall()
        for _r in _wls_rows:
            _pid = str(_r["player_id"])
            _v1  = _r.get("calibrated_value_1qb")
            _vsf = _r.get("calibrated_value_sf")
            _b1  = _r.get("calibration_backing")
            _bsf = _r.get("calibration_backing_sf")
            if _v1 is not None and float(_v1) > 0:
                wls_1qb_values[_pid] = float(_v1)
            if _vsf is not None and float(_vsf) > 0:
                wls_sf_values[_pid] = float(_vsf)
            if _b1 is not None:
                wls_backing[_pid] = max(0.0, float(_b1))
            if _bsf is not None:
                wls_backing_sf[_pid] = max(0.0, float(_bsf))
        print(f"[rewrite_value_table] Loaded WLS values: {len(wls_1qb_values)} 1QB, "
              f"{len(wls_sf_values)} SF; backing for {len(wls_backing)} players")
    except Exception as _wls_err:
        print(f"[rewrite_value_table] WLS load skipped: {_wls_err}")

    # Native-segment backing + newest native trade age, for the move-cap
    # event breaker (signal (c) in value_guardrails.breaker_cap). Separate
    # best-effort load: the native columns are written by the WLS run and
    # may not exist until its first post-2026-12-16 run; absence just means
    # the trade-evidence breaker cannot fire yet.
    wls_backing_native: dict[str, float] = {}
    wls_backing_native_sf: dict[str, float] = {}
    wls_newest_age: dict[str, float] = {}
    try:
        from dashboard_services.db import get_conn as _get_conn2
        with _get_conn2() as _conn2:
            _nat_rows = _conn2.execute(
                "SELECT player_id, calibration_backing_native, "
                "       calibration_backing_native_sf, "
                "       calibration_newest_trade_age_days "
                "FROM player_values"
            ).fetchall()
        for _r in _nat_rows:
            _pid = str(_r["player_id"])
            if _r["calibration_backing_native"] is not None:
                wls_backing_native[_pid] = max(0.0, float(_r["calibration_backing_native"]))
            if _r["calibration_backing_native_sf"] is not None:
                wls_backing_native_sf[_pid] = max(0.0, float(_r["calibration_backing_native_sf"]))
            if _r["calibration_newest_trade_age_days"] is not None:
                wls_newest_age[_pid] = float(_r["calibration_newest_trade_age_days"])
        print(f"[rewrite_value_table] WLS native backing for "
              f"{len(wls_backing_native)} players (move-cap breaker)")
    except Exception as _nat_err:
        print(f"[rewrite_value_table] WLS native backing load skipped: {_nat_err}")

    # Event-breaker hard signals resolved once per run: IR / season-ending
    # designations from the ESPN injury cache. The team-change signal is
    # resolved per player in the build loop (current team vs yesterday's
    # snapshot team in _prev_board).
    _ir_pids = _load_ir_pids()
    _breaker_pids: set = set()

    # Previous board values (for the ±10% per-player day-over-day move clamp).
    # Primary source: player_value_history DB (durable across Render's ephemeral
    # cron containers). Fallback: model_values.json (local dev / DB unavailable).
    _prev_board: dict[str, dict] = _load_prev_board_from_db()
    if not _prev_board:
        # Fallback: JSON file (valid in local dev; on Render this is the committed
        # stale file, but it's better than no clamp at all on first run).
        try:
            _prev_raw = load_model_value_table(apply_calibration=False)
            if isinstance(_prev_raw, dict):
                _prev_board = {str(k): v for k, v in _prev_raw.items() if isinstance(v, dict)}
            elif isinstance(_prev_raw, list):
                _prev_board = {str(a.get("id")): a for a in _prev_raw if isinstance(a, dict) and a.get("id") is not None}
            if _prev_board:
                print(f"[rewrite_value_table] prev board from JSON: {len(_prev_board)} players (±10% clamp fallback)")
        except Exception as _pb_err:
            print(f"[rewrite_value_table] previous board load skipped: {_pb_err}")

    # Trade backing at which WLS earns 50% of the blend. Larger K = need more
    # trade history before WLS dominates. Matches the SF blend's half-weight idea.
    _WLS_BLEND_K = 6.0
    # Over-market guardrail: pull a player down when the model value sits
    # drastically above BOTH external markets (a stale / declining player whose
    # market crashed, e.g. an injured FA the engine still rates on past usage).
    # Conservative — only extreme, agreed cases — so the model keeps its
    # intentional above-market upside picks (where at least one source rates the
    # player). A player simply missing from a source counts as a low signal.
    _OVERMARKET_TRIGGER = 2.5    # model must be >= 2.5x the external consensus to act
    _OVERMARKET_MIN_GAP = 100.0  # ...and at least this many points above it (skip low-stakes)
    # Max day-over-day move per player (the only smoothing on this board).
    # ±10%/day: a player mid-re-rating converges to the fresh blend in ~a week
    # instead of the ~7 weeks ±2%/day took after a shock, while still bounding
    # any single day's swing. Since 2026-12-16 the served calibrated track
    # is written unclamped by the WLS layer and blends into this board, so
    # this clamp is the single cap on the served value. VALUE_MOVE_CAP_OVERRIDE
    # (read by _daily_move_cap) bypasses the clamp for a one-off reset run.
    _MAX_DAILY_MOVE = _daily_move_cap()

    # CRITICAL FIX: Load vendor values to use directly when available
    fc_df = load_fantasycalc_df()
    dp_df = load_dynastyprocess_df()

    # Build vendor value lookup for 1QB
    vendor_values: dict[str, float] = {}
    # Raw (unnormalized) FC values by player, kept alongside the
    # normalized lookup so the SF per-position factors below are
    # measured on FC's own scale, not on two independently
    # min-max-normalized scales.
    fc_1qb_raw: dict[str, tuple] = {}

    # Get FC values normalized to a 0-999.9 scale (lowest FC player → 0, highest → 999.9)
    if not fc_df.empty and "fc_value" in fc_df.columns and "sleeper_id" in fc_df.columns:
        fc_values_nonzero = fc_df["fc_value"][fc_df["fc_value"] > 0]
        fc_max = fc_values_nonzero.max()
        fc_min = fc_values_nonzero.min()
        fc_range = max(fc_max - fc_min, 1.0)

        for _, row in fc_df.iterrows():
            pid = str(row.get("sleeper_id"))
            fc_val = row.get("fc_value")
            if pid and pd.notna(fc_val) and float(fc_val) > 0:
                # Min-max normalization to 0-999.9. FC is the reference
                # distribution: the second sources are quantile-mapped
                # onto this scale below, not min-max stretched themselves.
                vendor_values[pid] = (float(fc_val) - fc_min) / fc_range * 999.9
                fc_1qb_raw[pid] = (row.get("position"), float(fc_val))
    else:
        print("[DEBUG] vendor_values section SKIPPED due to missing conditions")

    # Load FC SF (numQbs=2) values — gives QBs their proper SF market premium.
    # Min-max normalized to 0-999.9 (same scale as the 1QB FC values).
    fc_sf_by_sid: dict[str, float] = {}
    fc_sf_raw_by_sid: dict[str, tuple] = {}
    try:
        from data_building.external_data.external_values_scraper import load_fantasycalc_sf_api_values
        _fc_sf_rows = load_fantasycalc_sf_api_values() or []
        if _fc_sf_rows:
            _fc_sf_vals = [float(r["value"]) for r in _fc_sf_rows if r.get("value") and float(r["value"]) > 0]
            if _fc_sf_vals:
                _fc_sf_max = max(_fc_sf_vals)
                _fc_sf_min = min(_fc_sf_vals)
                _fc_sf_range = max(_fc_sf_max - _fc_sf_min, 1.0)
                for _r in _fc_sf_rows:
                    _sid = str(_r.get("sleeper_id") or "").strip()
                    _v = _r.get("value")
                    if _sid and _v and float(_v) > 0:
                        fc_sf_by_sid[_sid] = (float(_v) - _fc_sf_min) / _fc_sf_range * 999.9
                        fc_sf_raw_by_sid[_sid] = (_r.get("position"), float(_v))
            print(f"[rewrite_value_table] Loaded {len(fc_sf_by_sid)} FC SF values (numQbs=2)")
        else:
            print("[rewrite_value_table] FC SF CSV missing — SF position factors fall back to 1.0")
    except Exception as _e:
        print(f"[rewrite_value_table] FC SF load failed: {_e}")

    # Superflex prior (Option A): the SAME 1QB market blend, scaled per
    # position by factors measured this run from FC's SF/1QB boards
    # (see sf_prior_value). The SF prior is computed per player in the
    # main loop below, off that player's own 1QB blend.
    sf_pos_factors = fc_sf_position_factors(fc_1qb_raw, fc_sf_raw_by_sid)
    print(f"[rewrite_value_table] FC SF position factors: "
          f"{ {k: round(v, 3) for k, v in sorted(sf_pos_factors.items())} }")
    for _pos in ("QB", "RB", "WR", "TE"):
        if _pos not in sf_pos_factors:
            print(f"[rewrite_value_table] No FC SF factor for {_pos} — "
                  f"SF prior falls back to factor 1.0 for that position")

    # Per-league-size FantasyCalc values drive the market-based league-size curve
    # (value_n = base * FC@n / FC@10), replacing the retired usage engine. These
    # come from data/fantasycalc_size_values.csv (written by the vendor scrape).
    # {size: {sleeper_id: fc_value_at_that_size}} for 1QB and SF.
    LEAGUE_SIZES = [8, 10, 12, 14]
    fc_size_map: dict[int, dict[str, float]] = {n: {} for n in LEAGUE_SIZES}
    fc_sf_size_map: dict[int, dict[str, float]] = {n: {} for n in LEAGUE_SIZES}
    try:
        from data_building.external_data.external_values_scraper import (
            FANTASYCALC_SIZE_VALUES_PATH as _FC_SIZE_PATH,
        )
        if _FC_SIZE_PATH.exists():
            _fc_size_df = pd.read_csv(_FC_SIZE_PATH)
            for _, row in _fc_size_df.iterrows():
                pid = str(row.get("sleeper_id"))
                if not pid or pid == "nan":
                    continue
                for n in LEAGUE_SIZES:
                    v1 = row.get(f"value_{n}")
                    vsf = row.get(f"sf_value_{n}")
                    if pd.notna(v1) and float(v1) > 0:
                        fc_size_map[n][pid] = float(v1)
                    if pd.notna(vsf) and float(vsf) > 0:
                        fc_sf_size_map[n][pid] = float(vsf)
            print(f"[rewrite_value_table] Loaded FC size values for "
                  f"{len(fc_size_map[10])} players (1QB@10)")
        else:
            print("[rewrite_value_table] fantasycalc_size_values.csv missing — "
                  "league-size columns will fall back to the base value (ratio 1.0)")
    except Exception as e:
        print(f"[ERROR] Failed to load FantasyCalc size values: {e}")

    # Load value_2qb from dynastyprocess (need to match by name+team)
    dp_2qb_map: dict[tuple[str, str], float] = {}  # (name, team) -> value_2qb
    dp_df_full = pd.DataFrame()  # Full DP dataframe for outlier detection
    # Always try to load DP dataframe for outlier detection
    try:
        dp_raw = pd.read_csv(DATA_DIR / "dynastyprocess_values.csv")
        if "player" in dp_raw.columns and "value_1qb" in dp_raw.columns:
            dp_df_full = dp_raw
    except Exception as e:
        print(f"[ERROR] Failed to load dp_df_full: {e}")

    # NOTE: dp_df_full intentionally kept from the load above - it is used below
    # to look up per-player DP value_1qb for vendor consensus.  Do NOT reset it here.
    # Canonical-keyed DP maps for both formats (see market_match_key: the
    # old exact name+team match silently missed suffixed names and JAC).
    dp_1qb_map: dict[tuple[str, str], float] = {}
    try:
        dp_raw = pd.read_csv(DATA_DIR / "dynastyprocess_values.csv")
        dp_df_full = dp_raw.copy()  # Populate dp_df_full with the actual data
        if "player" in dp_raw.columns:
            for _, row in dp_raw.iterrows():
                key = market_match_key(row.get("player", ""), row.get("team", ""))
                if not key[0]:
                    continue
                if "value_2qb" in dp_raw.columns:
                    val_2qb = row.get("value_2qb")
                    if pd.notna(val_2qb) and float(val_2qb) > 0:
                        dp_2qb_map.setdefault(key, float(val_2qb))
                if "value_1qb" in dp_raw.columns:
                    val_1qb = row.get("value_1qb")
                    if pd.notna(val_1qb) and float(val_1qb) > 0:
                        dp_1qb_map.setdefault(key, float(val_1qb))
    except Exception as e:
        print(f"[ERROR] Failed to load DP value maps from dynastyprocess: {e}")

    # Load KeepTradeCut values (primary second source; DP is the fallback).
    # load_keeptradecut_values returns None when the CSV is missing or
    # older than 48h, in which case every player falls back to DP below.
    ktc_1qb_map: dict[tuple[str, str], float] = {}
    ktc_sf_map: dict[tuple[str, str], float] = {}
    try:
        from data_building.external_data.external_values_scraper import (
            load_keeptradecut_values,
        )
        _ktc_rows = load_keeptradecut_values() or []
        for _r in _ktc_rows:
            _key = market_match_key(_r.get("name", ""), _r.get("team", ""))
            if not _key[0]:
                continue
            try:
                _v1 = float(_r.get("value_1qb_blend") or 0)
            except (TypeError, ValueError):
                _v1 = 0.0
            try:
                _vsf = float(_r.get("value_sf_blend") or 0)
            except (TypeError, ValueError):
                _vsf = 0.0
            if _v1 > 0:
                ktc_1qb_map.setdefault(_key, _v1)
            if _vsf > 0:
                ktc_sf_map.setdefault(_key, _vsf)
        if ktc_1qb_map or ktc_sf_map:
            print(f"[rewrite_value_table] Loaded KTC values: "
                  f"{len(ktc_1qb_map)} 1QB, {len(ktc_sf_map)} SF "
                  f"(DP fills gaps)")
        else:
            print("[rewrite_value_table] No fresh KTC values — "
                  "second source is DynastyProcess throughout")
    except Exception as _e:
        print(f"[rewrite_value_table] KTC load failed (DP fallback): {_e}")

    # ── Second-source normalization: quantile-map onto the FC distribution ──
    # FC stays the reference scale (its linear min-max values above are the
    # board's native units). KTC and DP publish on differently-shaped
    # scales — KTC's is far flatter by rank — so the old linear min-max
    # stretch of every source to 0-999.9 systematically inflated the flat
    # source's mid-tier players (2026-11-03: Terrance Ferguson, FC TE15 /
    # KTC TE14, normalized to 126 from FC but 351 from KTC and landed at
    # board TE8). Instead, each second source is mapped through the FC
    # distribution by rank (see quantile_map_to_reference in
    # value_guardrails): a player's second-source read is the FC value at
    # his rank in that source, so only the source's ORDER carries across.
    _fc_ref_1qb = sorted(vendor_values.values(), reverse=True)

    def _quantile_map_dict(raw_map: dict, reference: list[float]) -> dict:
        if not raw_map or not reference:
            return {}
        _keys = list(raw_map.keys())
        _mapped = quantile_map_to_reference(
            [raw_map[_k] for _k in _keys], reference)
        return {_k: _m for _k, _m in zip(_keys, _mapped) if _m > 0}

    ktc_1qb_qmap = _quantile_map_dict(ktc_1qb_map, _fc_ref_1qb)
    dp_1qb_qmap = _quantile_map_dict(dp_1qb_map, _fc_ref_1qb)

    def _ktc_1qb_norm(key) -> float:
        return market_map_lookup(ktc_1qb_qmap, key)

    # DynastyProcess staleness: halve DP's 1QB blend weight when the loaded
    # scrape is more than DP_STALE_DAYS old (see dp_effective_weight). This
    # weight now applies only where DP fills in for a missing KTC value;
    # KTC-supplied players carry KTC_FRESH_WEIGHT instead.
    _DP_WEIGHT, _DP_SCRAPE_SEEN = dp_effective_weight(dp_df_full)
    print(f"[rewrite_value_table] DynastyProcess weight={_DP_WEIGHT} "
          f"(newest scrape_date={_DP_SCRAPE_SEEN})")

    df_by_id: dict[str, pd.Series] = {}
    for _, row in inference_df.iterrows():
        pid = str(row.get("sleeper_id"))
        if pid:
            df_by_id[pid] = row

    cleaned_assets: list[dict] = []
    # Per-player external market refs (normalized FC / second source /
    # FC-SF / SF second source), retained so the guardrail can be
    # re-applied AFTER the anchor + day-over-day clamp at the end of the
    # build (see the final market-sanity pass below). Since Option A the
    # SF prior derives from the 1QB blend, so the SF second-source ref
    # IS the 1QB leg's second-source value (see sf_sec_val below).
    _mkt_refs: dict[str, tuple[float, float, float, float]] = {}

    for player in players:
        pid = str(player.get("id"))
        row = df_by_id.get(pid)

        # Gather the value sources, now all on the FC 0-999.9 scale:
        #   FC directly, the second source (KTC, DP fallback) quantile-
        #   mapped onto the FC distribution. They are combined with
        # the fixed weighted blend below (renormalized when a source
        # is missing); there is no separate outlier rule.
        player_position = str(player.get("position") or "").upper()

        # Resolve the second-source value for this player. KTC and DP
        # carry no Sleeper ID, so both match on the canonical name+team
        # key (suffix-stripped, JAC->JAX). KTC wins when it covers the
        # player; DP fills the gap. (The old per-player exact-match frame
        # filter silently missed suffixed DP names entirely.)
        player_row = df_by_id.get(pid)
        if player_row is not None:
            p_name = str(player_row.get('name', '') or player.get('name', ''))
            p_team = str(player_row.get('team', '') or player.get('team', ''))
        else:
            p_name = str(player.get('name', ''))
            p_team = str(player.get('team', ''))
        _key = market_match_key(p_name, p_team)
        # DP's read for this player, quantile-mapped onto the FC
        # distribution (see the second-source normalization block above).
        dp_norm = market_map_lookup(dp_1qb_qmap, _key)

        fc_val  = vendor_values.get(pid, 0.0)
        # Market-consensus blend: FantasyCalc + second source (KTC, DP
        # fallback), weighted 2:1 and renormalized over the present
        # sources (the usage engine's former 40% term was removed — the
        # board is now purely market-derived). The math lives in
        # market_blend_value; with no fresh KTC the second leg is the
        # quantile-mapped DP read at DP's staleness-aware weight.
        # Neither source covering the player means no signal: value 0.
        final_value, sec_val = market_blend_value(
            fc_val, _ktc_1qb_norm(_key), dp_norm, dp_weight=_DP_WEIGHT,
            position=player_position)
        # The pure 1QB market blend, before WLS / guardrails move the
        # 1QB value: this is the base the SF prior is built from.
        _market_blend_1qb = final_value

        # Confidence-weighted WLS blend (1QB): lean on the trade market in
        # proportion to how much trade history backs this player. Heavy backing →
        # ~pure WLS; thin/none → keep the vendor blend. WLS may only adjust a
        # market price: with no vendor value it is NOT adopted outright
        # (see blend_wls_value — the outright adoption was the phantom leak).
        _vendor_1qb = final_value  # pre-WLS vendor blend, for the breaker
        final_value = blend_wls_value(
            final_value, wls_1qb_values.get(pid), wls_backing.get(pid, 0.0),
            k=_WLS_BLEND_K)

        # Over-market guardrail (1QB). Reuses the same trusted external reads the
        # blend uses: fc_val (normalized FC) and sec_val (normalized second
        # source: KTC when it covers the player, else DP). See
        # data_building/value_guardrails.py.
        if player_position != "PICK":
            final_value = overmarket_capped(
                final_value, fc_val, sec_val,
                trigger=_OVERMARKET_TRIGGER, min_gap=_OVERMARKET_MIN_GAP)

        # 1QB QB/TE structural cap: the over-market guardrail above only
        # fires at 2.5x both markets, which a heavily traded QB/TE never
        # reaches — the WLS blend can still push one far above the FC 1QB
        # read that prices 1QB scarcity directly. Cap QB/TE at 1.25x the
        # FC read (see qb_te_fc_capped); re-applied after anchoring below.
        if player_position in ("QB", "TE"):
            final_value = qb_te_fc_capped(final_value, fc_val)

        # Superflex value: the same 1QB market blend, scaled by the
        # player's per-position FC SF factor (Option A — see
        # sf_prior_value). WLS blend and guardrails below then apply
        # to SF exactly as before.
        sf_value = sf_prior_value(_market_blend_1qb, player_position,
                                  sf_pos_factors)
        # The SF value's second-source support: Option A derives the SF
        # prior from the 1QB blend, whose second leg is sec_val — so
        # sec_val is the second market read standing behind the SF
        # value too (used by the SF over-market cap here and in the
        # final sanity pass via _mkt_refs).
        sf_sec_val = sec_val

        position = player.get("position")
        # Confidence-weighted WLS blend (SF): same idea as the 1QB blend, using the
        # SF-specific trade backing so the SF board is market-driven too. Same
        # no-outright-adoption rule as 1QB.
        _vendor_sf = sf_value  # pre-WLS vendor blend, for the breaker
        sf_value = blend_wls_value(
            sf_value, wls_sf_values.get(pid), wls_backing_sf.get(pid, 0.0),
            k=_WLS_BLEND_K)
        # Over-market guardrail (SF). The second reference is the same
        # second-source read that backs the 1QB blend (sf_sec_val):
        # since Option A the SF prior is derived FROM that blend, so a
        # player KTC/DP rates but FC SF misses must not be judged
        # against FC SF alone (the Christian Kirk tail collapse: FC SF
        # had no read, the hardcoded 0.0 second ref let the cap crush a
        # legitimately priced SF value). The cap's consensus is max()
        # of the refs, so the extra ref can only raise the bar the
        # value must clear — it can never tank a player FC SF rates.
        if player_position != "PICK":
            sf_value = overmarket_capped(
                sf_value, fc_sf_by_sid.get(pid, 0.0), sf_sec_val,
                trigger=_OVERMARKET_TRIGGER, min_gap=_OVERMARKET_MIN_GAP)
        # Non-QBs are relatively LESS valuable in SF (QBs absorb value), so keep
        # the market SF blend — only floor at a fraction of the 1QB value as a
        # safety net against a bad/missing DP-2QB read, never up to the full 1QB
        # value (which inverts the market and inflates the SF board).
        if position != "QB":
            sf_value = sf_nonqb_floor(sf_value, final_value)

        # ── Move-cap event breaker (see value_guardrails.breaker_cap) ──
        # Hard signals: (a) IR / season-ending designation, (b) NFL team
        # change since yesterday's snapshot (trade / FA signing), or
        # (c) native trade backing >= 10 with a fresh native trade and the
        # uncapped move agreeing in direction across the vendor blend and
        # both WLS format solves (all measured vs yesterday's board).
        _prev_a = _prev_board.get(pid) or {}
        _hard = pid in _ir_pids
        if not _hard and _prev_a:
            try:
                from data_building.external_data.player_current_team import (
                    normalize_nfl_team as _norm_team,
                )
            except Exception:
                def _norm_team(t):
                    return str(t or "").strip().upper()
            _old_team = _norm_team(_prev_a.get("team"))
            _new_team = _norm_team(player.get("team") or p_team)
            _hard = bool(_old_team and _new_team and _old_team != _new_team)
        if not _hard and _prev_a:
            _pv = float(_prev_a.get("value") or 0)
            _psf = float(_prev_a.get("sf_value") or 0)
            _w1 = wls_1qb_values.get(pid)
            _wsf = wls_sf_values.get(pid)
            if _pv > 0 and _psf > 0 and _w1 is not None and _wsf is not None:
                _agree = move_directions_agree(
                    _vendor_1qb - _pv, _vendor_sf - _psf,
                    float(_w1) - _pv, float(_wsf) - _psf)
                _nat = max(wls_backing_native.get(pid, 0.0),
                           wls_backing_native_sf.get(pid, 0.0))
                if breaker_cap(
                        _MAX_DAILY_MOVE, native_backing=_nat,
                        newest_trade_age_days=wls_newest_age.get(pid),
                        directions_agree=_agree) > _MAX_DAILY_MOVE:
                    _hard = True
        if _hard:
            _breaker_pids.add(pid)

        _mkt_refs[pid] = (fc_val, sec_val, fc_sf_by_sid.get(pid, 0.0),
                          sf_sec_val)

        age = player.get("age")
        if age is None and row is not None:
            if "age" in row and not pd.isna(row["age"]):
                age = row["age"]
            elif "fc_age" in row and not pd.isna(row["fc_age"]):
                age = row["fc_age"]

        name = player.get("name")

        # Per-league-size values (market-based curve): scale the blended value by
        # the ratio of FantasyCalc's own values between the target size and the
        # default 10-team size. This replaces the retired engine's size ratios with
        # a pure-market scarcity adjustment (FC computes values per numTeams).
        fc_base = fc_size_map[10].get(pid) or 0.0
        sf_fc_base = fc_sf_size_map[10].get(pid) or 0.0
        size_values: dict[str, float] = {}
        sf_size_values: dict[str, float] = {}
        for n in LEAGUE_SIZES:
            if n == 10:
                continue
            fc_n = fc_size_map[n].get(pid) or 0.0
            sf_fc_n = fc_sf_size_map[n].get(pid) or 0.0
            # A missing size-specific FC value means "no scarcity data," which
            # should leave the player unadjusted (ratio 1.0) — not zero them out.
            # Guard the numerator too, else fc_n == 0 collapses value_{n} to 0.
            ratio = (fc_n / fc_base) if (fc_base > 0 and fc_n > 0) else 1.0
            sf_ratio = (sf_fc_n / sf_fc_base) if (sf_fc_base > 0 and sf_fc_n > 0) else 1.0
            # No 999.9 cap here — the top-5 anchor below sets the ceiling and lets
            # the very top float above 999.9.
            size_values[f"value_{n}"] = round(float(final_value) * ratio, 1)
            sf_size_values[f"sf_value_{n}"] = round(float(sf_value) * sf_ratio, 1)

        asset = {
            "id": player.get("id"),
            "name": name,
            "team": player.get("team"),
            "position": player.get("position"),
            "age": age,
            "value": round(float(final_value), 1),
            "sf_value": round(float(sf_value), 1),
            # Vendor components behind the blend (normalized 0-999.9, pre-
            # anchor), persisted into player_value_history so a future
            # value slide can be attributed to a source instead of guessed
            # at. None when the source does not cover the player.
            "fc_value": round(float(fc_val), 1) if fc_val and fc_val > 0 else None,
            "second_value": round(float(sec_val), 1) if sec_val and sec_val > 0 else None,
            "search_name": normalize_name(name) if name else "",
            "pos_rank": None,
            "pos_rank_label": None,
            "sf_pos_rank": None,
            "sf_pos_rank_label": None,
            "rank_change_7d": None,
            "pos_rank_change_7d": None,
        }
        asset.update(size_values)
        asset.update(sf_size_values)
        cleaned_assets.append(asset)

    pick_values = load_pick_value_table() or {}
    # SF pick values come from the SF axis of the same table (the WLS
    # SF solve, anchored on DynastyProcess 2QB bucket priors). Writing
    # sf_value = value here used to serve every bucket at an SF/1QB
    # ratio of exactly 1.00 regardless of what the SF solve produced.
    pick_values_sf = load_pick_value_table(is_sf=True) or {}

    # Dead-pick cutoff: picks from the current season or earlier belong
    # to a completed draft (they are players now), so they never enter
    # the model table. Mirrors the league-players payload cutoff in
    # app.py. The pick table itself stays unfiltered — trade-intel
    # historical pricing still needs older picks.
    pick_values = {k: v for k, v in pick_values.items()
                   if not is_dead_pick(k)}

    # Track which (year, round) pairs have slot entries (YYYY_R_NN where NN is numeric).
    # For those pairs, skip bucket picks — slots are more precise.
    # Also track bucket pairs to skip redundant plain YYYY_R generic keys.
    slot_pairs: set[tuple[int, int]] = set()
    bucket_pairs: set[tuple[int, int]] = set()
    for key in pick_values:
        parts = key.split("_")
        if len(parts) == 3:
            try:
                yr, rnd = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if parts[2].isdigit():
                slot_pairs.add((yr, rnd))
            else:
                bucket_pairs.add((yr, rnd))

    for key, val in pick_values.items():
        parts = key.split("_")
        # SF value for this pick from the SF pick table; fall back to
        # the 1QB value only when the SF table has no entry for the key.
        val_sf = pick_values_sf.get(key, val)

        name = None

        # Exact slotted pick format: YYYY_R_PP  ->  2026 1.01
        if len(parts) == 3 and parts[2].isdigit():
            try:
                year, rnd, pick_in_round = int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                continue
            if rnd > 5:
                continue
            name = f"{year} {rnd}.{pick_in_round:02d}"

        # Bucketed format: YYYY_R_bucket  ->  2027 1st (Early)
        # Skip if slot picks already exist for this year/round (slots are more precise)
        elif len(parts) == 3:
            try:
                year, rnd = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if rnd > 5:
                continue
            if (year, rnd) in slot_pairs:
                continue
            suffix = {1: "st", 2: "nd", 3: "rd"}.get(rnd, "th")
            name = f"{year} {rnd}{suffix} ({parts[2].capitalize()})"

        # Plain round-only format: YYYY_R — skip if slot or bucket entries exist for this pair
        elif len(parts) == 2:
            try:
                year, rnd = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if rnd > 5:
                continue
            if (year, rnd) in slot_pairs or (year, rnd) in bucket_pairs:
                continue
            suffix = {1: "st", 2: "nd", 3: "rd"}.get(rnd, "th")
            name = f"{year} {rnd}{suffix}"

        else:
            continue

        pick_asset = {
            "id": key,
            "name": name,
            "team": "Pick",
            "position": "PICK",
            "age": None,
            "value": float(val),
            "sf_value": float(val_sf),
            "search_name": normalize_name(name),
            "pos_rank": None,
            "pos_rank_label": None,
            "sf_pos_rank": None,
            "sf_pos_rank_label": None,
            "rank_change_7d": None,
            "pos_rank_change_7d": None,
        }
        # Draft picks are not scarcity-sensitive to league size - same value in all sizes
        for n in LEAGUE_SIZES:
            if n != 10:
                pick_asset[f"value_{n}"] = float(val)
                pick_asset[f"sf_value_{n}"] = float(val_sf)
        cleaned_assets.append(pick_asset)

    # ── Anchor each board so the TOP-5 average = 999.9 ───────────────────────
    # The scale factor (999.9 / top-5 basket mean) is EMA-smoothed across
    # runs (alpha 0.3, value_guardrails.ema_anchor_scale; persisted factor in
    # pipeline_state): recomputing it fresh every day meant a rising basket
    # mechanically dragged every mid-board value down that day even when
    # nothing about those players changed. A genuine scale shift still fully
    # lands - over a few runs instead of one - and the per-player ±10% move
    # clamp applied afterwards bounds any single day's step, including the
    # first run after a state reset (no persisted factor = today's raw
    # scale, the pre-EMA behavior).
    #   • 1QB board anchors to the top-5 RB/WR average (QBs aren't premium in
    #     1QB, and TEs are out of the basket since 2026-11-30: an inflated
    #     TE1 inside the basket raised the scale it was measured against).
    #   • SF board anchors to the top-5 overall average (QBs are premium in SF).
    _SKILL_POS   = {"QB", "RB", "WR", "TE"}
    _ANCHOR_POS_1QB = {"RB", "WR"}
    _1qb_keys    = ["value", "value_8", "value_12", "value_14"]
    _sf_keys     = ["sf_value", "sf_value_8", "sf_value_12", "sf_value_14"]

    def _anchor_scale(vals: list[float]) -> float:
        top = sorted(vals, reverse=True)[:_ANCHOR_BASKET_N]
        if not top:
            return 1.0
        basket = sum(top) / len(top)
        return (999.9 / basket) if basket > 0 else 1.0

    _1qb_scale = ema_anchor_scale(
        _anchor_scale([
            float(a.get("value") or 0) for a in cleaned_assets
            if str(a.get("position") or "").upper() in _ANCHOR_POS_1QB
        ]),
        _load_state(_ANCHOR_SCALE_1QB_STATE_KEY))
    _save_state(_ANCHOR_SCALE_1QB_STATE_KEY, _1qb_scale)
    _sf_scale = ema_anchor_scale(
        _anchor_scale([
            float(a.get("sf_value") or 0) for a in cleaned_assets
            if str(a.get("position") or "").upper() in _SKILL_POS
        ]),
        _load_state(_ANCHOR_SCALE_SF_STATE_KEY))
    _save_state(_ANCHOR_SCALE_SF_STATE_KEY, _sf_scale)
    _persist_scale(_1qb_scale)  # kept for back-compat / external tooling
    for _a in cleaned_assets:
        if str(_a.get("position") or "").upper() not in _SKILL_POS:
            continue
        for _k in _1qb_keys:
            if _a.get(_k) is not None:
                _a[_k] = round(float(_a[_k]) * _1qb_scale, 1)
        for _k in _sf_keys:
            if _a.get(_k) is not None:
                _a[_k] = round(float(_a[_k]) * _sf_scale, 1)

    # ── Headroom cap: #1 may float at most HEADROOM_CAP_RATIO × the basket ──
    # The basket mean sits at 999.9 after scaling, but the top player used to
    # float without limit (Gibbs reached 1.31x the basket mean, stretching
    # his lead over #2 to +26% where the market's own spread is low-teens).
    # Cap the float per board; size variants move with the base value's cap
    # ratio so every league-size board keeps the same shape.
    for _base_key, _keys, _basket_pos in (
        ("value", _1qb_keys, _ANCHOR_POS_1QB),
        ("sf_value", _sf_keys, _SKILL_POS),
    ):
        _basket = basket_mean([
            float(a.get(_base_key) or 0) for a in cleaned_assets
            if str(a.get("position") or "").upper() in _basket_pos
        ], n=_ANCHOR_BASKET_N)
        if _basket <= 0:
            continue
        for _a in cleaned_assets:
            if str(_a.get("position") or "").upper() not in _SKILL_POS:
                continue
            _base = _a.get(_base_key)
            if _base is None or float(_base) <= 0:
                continue
            _capped = headroom_capped(float(_base), _basket)
            if _capped < float(_base):
                _ratio = _capped / float(_base)
                for _k in _keys:
                    if _a.get(_k) is not None:
                        _a[_k] = round(float(_a[_k]) * _ratio, 1)

    # ── Per-player day-over-day move clamp (joint-format, breaker-aware) ──
    # A player's value may move at most ±10% vs. yesterday's stored value;
    # within that band it moves freely. Prevents a single hot trade from
    # swinging the board overnight; the anchor-scale EMA above damps
    # board-wide scale drift, this clamp bounds each player's own step.
    # New players (no prior) are left as-is. This is the ONLY player clamp
    # (the WLS write layer no longer clamps, so a move is never capped
    # twice). Two refinements from the 2026-12-16 WLS audit:
    #   * Joint-format: each (1QB, SF) key pair is clamped together via
    #     joint_clamp_pair — when either format's move exceeds the cap,
    #     both are scaled by the same factor, so the clamp cannot create
    #     a 1QB-vs-SF positional flip. Size variants pair up the same way.
    #   * Event breaker: players in _breaker_pids (hard signal resolved in
    #     the build loop) get breaker_cap's 50% cap for this run.
    if _prev_board:
        _clamp_pairs = list(zip(_1qb_keys, _sf_keys))
        for _a in cleaned_assets:
            _pid = str(_a.get("id") or "")
            _prev = _prev_board.get(_pid)
            if not _prev:
                continue
            _cap = breaker_cap(_MAX_DAILY_MOVE, hard_signal=_pid in _breaker_pids)
            for _k1, _ksf in _clamp_pairs:
                _cur1, _cursf = _a.get(_k1), _a.get(_ksf)
                _old1, _oldsf = _prev.get(_k1), _prev.get(_ksf)
                if _cur1 is not None and _cursf is not None \
                        and _old1 and _oldsf \
                        and float(_old1) > 0 and float(_oldsf) > 0:
                    _n1, _nsf = joint_clamp_pair(
                        _cur1, _old1, _cursf, _oldsf, _cap)
                    _a[_k1] = round(float(_n1), 1)
                    _a[_ksf] = round(float(_nsf), 1)
                else:
                    # Only one format has usable history: clamp that one
                    # on its own (the pre-joint behavior for that format).
                    for _k, _cur, _old in ((_k1, _cur1, _old1),
                                           (_ksf, _cursf, _oldsf)):
                        if _cur is None or _old is None:
                            continue
                        _old = float(_old)
                        if _old <= 0:
                            continue
                        _a[_k] = _clamp_board_value(_cur, _old, _cap)

    # ── Final market-sanity pass (after anchor + clamp) ─────────────────────
    # The clamp's baseline is yesterday's stored history, which the calibrated
    # snapshot overwrites nightly — so when the stored value IS the phantom,
    # the clamp floor resurrects what the guardrail already rejected and the
    # board can only fall 10%/day for weeks (the Mafah unwind). Re-apply the
    # guardrail to the finished board so a shipped value never sits
    # drastically above BOTH external markets, whatever the smoothing did.
    # Market refs are scaled by the same anchor factors as the board itself;
    # size variants move with their base value's cap ratio.
    # The headroom cap is re-applied here too: the day-over-day clamp above
    # measures against yesterday's (possibly over-cap) board and would
    # otherwise resurrect a capped #1 at 90% of its inflated prior.
    _sanity_basket_1qb = basket_mean([
        float(a.get("value") or 0) for a in cleaned_assets
        if str(a.get("position") or "").upper() in _ANCHOR_POS_1QB
    ], n=_ANCHOR_BASKET_N)
    _sanity_basket_sf = basket_mean([
        float(a.get("sf_value") or 0) for a in cleaned_assets
        if str(a.get("position") or "").upper() in _SKILL_POS
    ], n=_ANCHOR_BASKET_N)
    for _a in cleaned_assets:
        _refs = _mkt_refs.get(str(_a.get("id") or ""))
        if _refs is None:
            continue
        _fc_r, _dp_r, _fcsf_r, _sfsec_r = _refs
        for _base_key, _keys, _fc_x, _dp_x, _scale in (
            ("value", _1qb_keys, _fc_r, _dp_r, _1qb_scale),
            ("sf_value", _sf_keys, _fcsf_r, _sfsec_r, _sf_scale),
        ):
            _base = _a.get(_base_key)
            if _base is None or float(_base) <= 0:
                continue
            _capped = overmarket_capped(
                float(_base), _fc_x * _scale, _dp_x * _scale,
                trigger=_OVERMARKET_TRIGGER, min_gap=_OVERMARKET_MIN_GAP)
            # Same 1QB QB/TE structural cap as the build loop, on the
            # finished board: anchoring and the day-over-day clamp must not
            # resurrect a QB/TE value above 1.25x its (scaled) FC 1QB read.
            if _base_key == "value" and str(
                    _a.get("position") or "").upper() in ("QB", "TE"):
                _capped = min(_capped, qb_te_fc_capped(
                    float(_base), _fc_x * _scale))
            # Headroom cap on the finished board (see note above the loop).
            _sanity_basket = (_sanity_basket_1qb if _base_key == "value"
                              else _sanity_basket_sf)
            if _sanity_basket > 0:
                _capped = min(_capped, headroom_capped(
                    float(_base), _sanity_basket))
            if _capped < float(_base):
                _ratio = _capped / float(_base)
                for _k in _keys:
                    if _a.get(_k) is not None:
                        _a[_k] = round(float(_a[_k]) * _ratio, 1)

    # ── Re-apply the non-QB SF floor AFTER the sanity pass ─────────────────
    # The build loop floors each non-QB's SF value at 0.85x its 1QB value,
    # but the sanity pass above runs after it and could cap a floored SF
    # value back down (to 2.5x FC SF, or zero it when FC SF has no read)
    # with nothing restoring the floor — the served tail collapse. The
    # floor is the last word for non-QBs: re-apply it to the base SF
    # value and every size variant, each against its own 1QB variant.
    for _a in cleaned_assets:
        if str(_a.get("position") or "").upper() in ("QB", "PICK", ""):
            continue
        for _k1, _ksf in zip(_1qb_keys, _sf_keys):
            if _a.get(_ksf) is not None:
                _a[_ksf] = round(sf_nonqb_floor(
                    float(_a[_ksf]), float(_a.get(_k1) or 0.0)), 1)

    pos_to_indices: dict[str, list[int]] = {}

    for idx, asset in enumerate(cleaned_assets):
        pos = str(asset.get("position") or "").upper()
        if not pos or pos == "PICK":
            continue
        pos_to_indices.setdefault(pos, []).append(idx)

    for pos, indices in pos_to_indices.items():
        indices.sort(key=lambda i: float(cleaned_assets[i].get("value") or 0.0), reverse=True)

        rank = 1
        for i in indices:
            cleaned_assets[i]["pos_rank"] = rank
            cleaned_assets[i]["pos_rank_label"] = f"{pos}{rank}"
            rank += 1

    # Calculate Superflex position ranks based on sf_value
    sf_pos_to_indices: dict[str, list[int]] = {}

    for idx, asset in enumerate(cleaned_assets):
        pos = str(asset.get("position") or "").upper()
        if not pos or pos == "PICK":
            continue
        sf_pos_to_indices.setdefault(pos, []).append(idx)

    for pos, indices in sf_pos_to_indices.items():
        indices.sort(key=lambda i: float(cleaned_assets[i].get("sf_value") or 0.0), reverse=True)

        rank = 1
        for i in indices:
            cleaned_assets[i]["sf_pos_rank"] = rank
            cleaned_assets[i]["sf_pos_rank_label"] = f"{pos}{rank}"
            rank += 1

    # Calculate 7-day rank changes before writing JSON. Both ranks are computed
    # over the INTERSECTION of today's pool and the snapshot pool with
    # competition tie handling on both sides, so pool growth and mass ties
    # at 0 can't manufacture phantom "down N spots" moves.
    from data_building.update_player_values_with_rankings import (
        _load_historical_ranks,
        rank_change_vs_snapshot,
    )

    _SKILL_POSITIONS = ("QB", "RB", "WR", "TE")
    seven_days_ago = date.today() - timedelta(days=7)
    hist_ranks = _load_historical_ranks(seven_days_ago)
    _hist_vals = {
        pid: float(h["value"]) for pid, h in hist_ranks.items()
        if isinstance(h, dict) and h.get("value") is not None
    }

    _cur_vals = {}
    _cur_pos_vals = {}
    for asset in cleaned_assets:
        if asset.get("position") not in _SKILL_POSITIONS:
            continue
        pid = asset.get("id")
        if not pid:
            continue
        pid = str(pid)
        _v = float(asset.get("value") or 0.0)
        _cur_vals[pid] = _v
        _cur_pos_vals.setdefault(asset.get("position"), {})[pid] = _v

    _overall_changes = rank_change_vs_snapshot(_cur_vals, _hist_vals)
    _pos_changes = {}
    for _pos, _pv in _cur_pos_vals.items():
        _pos_changes.update(
            rank_change_vs_snapshot(
                _pv, {pid: _hist_vals[pid] for pid in _pv if pid in _hist_vals}
            )
        )

    # Add rank changes to all assets
    for asset in cleaned_assets:
        pid = str(asset.get("id") or "")
        if asset.get("position") == "PICK":
            # Draft picks don't have rank changes
            asset["rank_change_7d"] = None
            asset["pos_rank_change_7d"] = None
        else:
            # Positive = moved up (lower rank number is better). Players
            # absent from the 7-day-ago snapshot get None (no trend yet).
            asset["rank_change_7d"] = _overall_changes.get(pid)
            asset["pos_rank_change_7d"] = _pos_changes.get(pid)

    out_path = DATA_DIR / "model_values.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(cleaned_assets, f, ensure_ascii=False, indent=2)

    return out_path
