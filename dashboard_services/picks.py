# picks.py

from __future__ import annotations

import json
import glob
import logging
import os
import re
import threading
from datetime import date
from typing import Dict

from utils.paths import DATA_DIR

logger = logging.getLogger(__name__)


# ── Dead-pick cutoff ────────────────────────────────────────────────────────
# A pick id encodes its draft year ("2027_1_mid"); once that year is the
# current NFL season, the draft has already happened and the pick has
# become players, so it must never be offered, snapshotted, or shown as a
# mover (FantasyCalc drops the completed class's picks entirely, for the
# same reason). The model build (value_model_training) and the history
# snapshot / movers path (player_value_history) share this helper so every
# surface applies the same cutoff. load_pick_value_table itself is
# deliberately NOT filtered: trade-intel historical pricing calls it
# season-aware and still needs older picks.
_PICK_ID_RE = re.compile(r"^(\d{4})_(\d+)(?:_(.+))?$")


def pick_id_year(player_id) -> int | None:
    """Draft year encoded in a pick id ("2027_1_mid" -> 2027), else None."""
    m = _PICK_ID_RE.match(str(player_id or ""))
    if not m:
        return None
    return int(m.group(1))


def current_pick_cutoff_year() -> int:
    """Current NFL season: picks from this year or earlier are dead.

    Mirrors app.py's league-players cutoff: the season from Sleeper's NFL
    state, falling back to today's calendar year when the state is
    unavailable. get_nfl_state is imported lazily so importing this module
    never risks an import cycle with dashboard_services.api.
    """
    try:
        from dashboard_services.api import get_nfl_state

        season = int((get_nfl_state() or {}).get("season") or 0)
    except Exception:
        season = 0
    return season or date.today().year


def is_dead_pick(player_id, cutoff_year: int | None = None) -> bool:
    """True when player_id is a pick from a completed draft."""
    year = pick_id_year(player_id)
    if year is None:
        return False
    if cutoff_year is None:
        cutoff_year = current_pick_cutoff_year()
    return year <= cutoff_year


# ── mtime-guarded cache for load_pick_value_table ────────────────────────────
# The table is built from a fixed set of DATA_DIR files (WLS pick values,
# model values, calibration scale, FantasyCalc dumps). Callers across the app
# used to re-read and re-parse all of them on every call. The cache below is
# keyed on (league_teams, current_year, is_sf) and validated against the
# (mtime, size) signature of those source files, so a rebuilt input file
# invalidates it immediately. Bound: at most _PICK_TABLE_CACHE_MAX entries
# (the league-size x axis combos actually in play), pruned oldest-first.
_PICK_TABLE_CACHE: Dict[tuple, tuple] = {}
_PICK_TABLE_CACHE_LOCK = threading.Lock()
_PICK_TABLE_CACHE_MAX = 16


def _resolve_wls_path():
    """The WLS pick-values file load_pick_value_table reads, or the newest
    dated fallback when the 'latest' file is absent."""
    wls_path = DATA_DIR / "pick_values_wls_latest.json"
    if not wls_path.exists():
        candidates = sorted(
            glob.glob(str(DATA_DIR / "pick_values_wls_*.json")), reverse=True
        )
        candidates = [c for c in candidates if "latest" not in c]
        if candidates:
            from pathlib import Path

            wls_path = Path(candidates[0])
    return wls_path


def _pick_table_source_signature(wls_path) -> tuple:
    parts = []
    for p in (
        wls_path,
        DATA_DIR / "model_values.json",
        DATA_DIR / "market_calibration_scale.json",
        DATA_DIR / "fantasycalc_api_values.csv",
        DATA_DIR / "fantasycalc_sf_api_values.csv",
    ):
        try:
            st = os.stat(p)
            parts.append((str(p), st.st_mtime_ns, st.st_size))
        except OSError:
            parts.append((str(p), None, None))
    return tuple(parts)


def _load_fc_slot_pick_values(current_year: int, *, is_sf: bool = False) -> Dict[str, float]:
    """
    Load FantasyCalc slot pick values for the current draft year, normalized
    to the model's 0-999.9 scale using the top-player ratio.

    Returns keys like "2026_1_01", values in model scale.
    Uses the SF FantasyCalc dump when ``is_sf`` so SF boards aren't stuck on
    1QB pick prices.
    """
    try:
        import pandas as pd
        import json as _json

        fc_path = (
            DATA_DIR / "fantasycalc_sf_api_values.csv"
            if is_sf
            else DATA_DIR / "fantasycalc_api_values.csv"
        )
        # Fall back to the 1QB dump if the SF file is missing.
        if is_sf and not fc_path.exists():
            fc_path = DATA_DIR / "fantasycalc_api_values.csv"
        model_path = DATA_DIR / "model_values.json"
        if not fc_path.exists() or not model_path.exists():
            return {}

        fc = pd.read_csv(fc_path)
        model_data = _json.loads(model_path.read_text(encoding="utf-8"))

        value_key = "sf_value" if is_sf else "value"
        model_players = [
            p for p in model_data
            if str(p.get("position", "")).upper() not in ("PICK", "")
        ]
        if not model_players:
            return {}
        model_top = max(
            float(p.get(value_key) or p.get("value") or 0) for p in model_players
        )
        if model_top <= 0:
            return {}

        fc_players = fc[~fc["name"].str.contains("Pick|1st|2nd|3rd|4th", na=False)]
        fc_top = float(fc_players["value"].max())
        if fc_top <= 0:
            return {}

        ratio = model_top / fc_top

        year_str = str(current_year)
        fc_slots = fc[
            fc["sleeper_id"].str.startswith("DP_", na=False) &
            fc["name"].str.contains(year_str, na=False)
        ]

        result: Dict[str, float] = {}
        for _, row in fc_slots.iterrows():
            sid = str(row["sleeper_id"])  # e.g. DP_0_0
            parts = sid.split("_")
            if len(parts) != 3:
                continue
            try:
                rnd = int(parts[1]) + 1
                slot = int(parts[2]) + 1
                key = f"{year_str}_{rnd}_{slot:02d}"
                result[key] = round(float(row["value"]) * ratio, 1)
            except (ValueError, TypeError):
                continue

        return result
    except Exception:
        return {}


_BUCKET_NAMES = ("early", "mid", "late")

# The forced year-over-year step for bucket picks (Kaedon ruling,
# 2026-12-21): within a (round, bucket), a later year is never the
# same price as the year before -- "a 2027 second and a 2028 second
# wouldn't be the same price." The step is 2% of the earlier year's
# (already adjusted) value, floored at 0.1 so even deep-round dust
# separates at the table's one-decimal precision.
_YEAR_STEP_FRACTION = 0.02
_YEAR_STEP_MIN = 0.1


def _year_step_down(prev: float) -> float:
    """The most a later-year pick may price at, given the adjusted
    earlier-year value ``prev``: strictly below it by the forced
    step. Cascades by construction -- each year steps off the
    adjusted value of the year before it, never the raw one."""
    step = max(_YEAR_STEP_MIN, round(prev * _YEAR_STEP_FRACTION, 1))
    stepped = round(prev - step, 1)
    if stepped >= prev:  # rounding guard: never hand back a tie
        stepped = round(prev - _YEAR_STEP_MIN, 1)
    return max(stepped, 0.0)


def _enforce_bucket_monotonicity(table: Dict[str, float]) -> Dict[str, float]:
    """Cap bucket pick values so the served table is monotone.

    Three orderings, enforced on bucket entries only (numeric slot
    picks keep their existing behavior exactly, including the
    FantasyCalc current-year override):
      - cross-year, per (round, bucket): a later year's pick prices
        STRICTLY below the same round+bucket in the year before.
        Where the data already discounts, the discount stands; where
        it would tie or invert, the later year is stepped down off
        the adjusted earlier year by _year_step_down. (The first
        version of this pass only capped at the earlier year's
        level, leaving flat spots -- 4th Mids at 12.3 across all
        three years, early 2nds tied at 123.6.)
      - cross-round, per (year, bucket): 1st > 2nd > 3rd > 4th > 5th.
      - cross-bucket, per (year, round): early >= mid >= late. The
        WLS raw buckets invert this in places (a mid 4th above the
        early 4th, SF mid 1sts above early 1sts); it stayed hidden
        while the model_values override -- which only replaces
        FUTURE years' buckets, with monotone values -- covered the
        forward year. On Jan 1 the forward year became the current
        year, the override stopped covering it, and the Draft Room's
        forward bundle (rounds 1-4 summed per slot) came out
        non-monotone across slots.

    The WLS solve, the Dec-18 re-band/clamp and the model_values
    override each police only their own slice of the table, so the
    merged result carried inversions none of them could see (a 2029
    early 4th above every early 3rd, 5ths priced like 3rds, early
    1sts inverted by year, early 2nds flat by year). Every pass only
    ever lowers a value (the round and bucket passes copy the
    capping entry's value verbatim, mirroring the slot pass in
    _finalize_wls_axis), but a cap in one ordering can disturb
    another -- lowering one bucket can re-invert its year chain --
    so the three passes repeat until the table is stable. Each pass
    that changes anything lowers at least one entry by at least the
    0.1 table precision and values never go below zero, so the loop
    terminates; the iteration cap is only a belt-and-braces bound.
    All three orderings are pinned by test on the built table.
    """
    parsed: Dict[str, tuple] = {}
    for key in table:
        parts = key.split("_")
        if len(parts) != 3 or parts[2].lower() not in _BUCKET_NAMES:
            continue
        try:
            parsed[key] = (int(parts[0]), int(parts[1]),
                           parts[2].lower())
        except ValueError:
            continue
    if not parsed:
        return table
    out = dict(table)
    year_chains: Dict[tuple, list] = {}
    for key, (year, rnd, bkt) in parsed.items():
        year_chains.setdefault((rnd, bkt), []).append((year, key))
    round_chains: Dict[tuple, list] = {}
    for key, (year, rnd, bkt) in parsed.items():
        round_chains.setdefault((year, bkt), []).append((rnd, key))
    bucket_chains: Dict[tuple, list] = {}
    for key, (year, rnd, bkt) in parsed.items():
        bucket_chains.setdefault((year, rnd), []).append(
            (_BUCKET_NAMES.index(bkt), key))
    for _pass in range(20):
        before = dict(out)
        for chain in bucket_chains.values():
            run = float("inf")
            for _bkt_idx, key in sorted(chain):
                run = min(run, out[key])
                out[key] = run
        for chain in year_chains.values():
            prev = None
            for _year, key in sorted(chain):
                if prev is not None and out[key] >= prev:
                    out[key] = _year_step_down(prev)
                prev = out[key]
        for chain in round_chains.values():
            run = float("inf")
            for _rnd, key in sorted(chain):
                run = min(run, out[key])
                out[key] = run
        if out == before:
            break
    return out


def _finalize_wls_axis(
    wls_axis: dict,
    *,
    current_year: int,
    is_sf: bool,
) -> Dict[str, float]:
    """Normalize one WLS axis (1qb or sf) into the model pick-value table."""
    _MAX_ROUND = 5
    wls_final: Dict[str, float] = {}
    for key, val in (wls_axis or {}).items():
        if not val or float(val) <= 0:
            continue
        parts = key.split("_")
        # Skip bare YYYY_R keys (no slot/bucket suffix)
        if len(parts) < 3:
            continue
        try:
            if int(parts[1]) > _MAX_ROUND:
                continue
        except (ValueError, IndexError):
            logger.debug("suppressed exception", exc_info=True)
        wls_final[key] = float(val)
    if not wls_final:
        return {}

    # Enforce monotonic ordering for slot picks within each (year, round).
    from collections import defaultdict
    slot_groups: Dict[str, list] = defaultdict(list)
    bucket_entries: Dict[str, float] = {}
    for key, val in wls_final.items():
        parts = key.split("_")
        try:
            int(parts[2])  # slot picks have numeric third part
            slot_groups[f"{parts[0]}_{parts[1]}"].append((int(parts[2]), key, val))
        except (ValueError, IndexError):
            bucket_entries[key] = val

    fixed: Dict[str, float] = {}
    for _group_key, slots in slot_groups.items():
        slots.sort(key=lambda x: x[0])
        running_max = float("inf")
        for _slot_num, key, val in slots:
            capped = min(val, running_max)
            fixed[key] = round(capped, 1)
            running_max = capped
    fixed.update(bucket_entries)

    # Override current-year slot picks with FC-normalized values.
    fc_slots = _load_fc_slot_pick_values(current_year, is_sf=is_sf)
    if fc_slots:
        for k, v in fc_slots.items():
            if v > 0:
                fixed[k] = v
        from collections import defaultdict as _dd2
        slot_groups2: Dict[str, list] = _dd2(list)
        for key, val in list(fixed.items()):
            p2 = key.split("_")
            try:
                int(p2[2])
                slot_groups2[f"{p2[0]}_{p2[1]}"].append((int(p2[2]), key, val))
            except (ValueError, IndexError):
                logger.debug("suppressed exception", exc_info=True)
        for _gk, sl in slot_groups2.items():
            sl.sort(key=lambda x: x[0])
            rm = float("inf")
            for _sn, k2, v2 in sl:
                capped2 = min(v2, rm)
                fixed[k2] = round(capped2, 1)
                rm = capped2

    # Override future-year bucket picks with model_values.json values.
    _BUCKET_KW = {"early", "mid", "late"}
    _model_val_key = "sf_value" if is_sf else "value"
    try:
        _mp = DATA_DIR / "model_values.json"
        if _mp.exists():
            _mdata = json.loads(_mp.read_text(encoding="utf-8"))
            for _mp_entry in _mdata:
                if str(_mp_entry.get("position", "")).upper() != "PICK":
                    continue
                _mid = str(_mp_entry.get("id") or "")
                _mparts = _mid.split("_")
                if len(_mparts) != 3:
                    continue
                _mbkt = _mparts[2].lower()
                if _mbkt not in _BUCKET_KW:
                    continue
                try:
                    _myr = int(_mparts[0])
                except ValueError:
                    continue
                if _myr <= current_year:
                    continue
                _mv = float(
                    _mp_entry.get(_model_val_key) or _mp_entry.get("value") or 0
                )
                if _mv > 0:
                    fixed[_mid] = _mv
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    # The override above writes bucket values back unexamined; the
    # bucket monotonicity pass runs over the finished table so the
    # WLS entries and the model-file entries are policed together.
    return _enforce_bucket_monotonicity(fixed)


def load_pick_value_table(
    league_teams: int = 10,
    current_year: int | None = None,
    *,
    is_sf: bool = False,
    use_wls_overlay: bool = True,
    **_kwargs,
) -> Dict[str, float]:
    """
    Build a draft pick value table from WLS trade data.

    Reads from pick_values_wls_latest.json (slot picks like 2026_1_01
    and bucket picks like 2026_1_early) and normalizes with
    market_calibration_scale.json.

    When ``is_sf`` is True, uses the WLS/FantasyCalc SF axis so SF trade and
    draft boards don't price picks with 1QB capital.

    ``use_wls_overlay=False`` skips the WLS file entirely and builds the
    table from the remaining sources (the trade_intel_pick_stats DB
    fallback, with the market-calibration scale applied). The trade WLS
    solve passes False for its pick prior: the prior must be external,
    never the solve's own previous output — feeding the WLS file back as
    its own prior let pick values compound on themselves (the December
    2026 pick inflation). Default behavior is unchanged.

    Keys: "{season}_{round}_{slot_or_bucket}"
      e.g. "2026_1_01", "2026_1_early", "2027_2_mid"

    Values are in the same normalized 0–999.9 scale as player values.

    Results are memoized on the (mtime, size) signature of the source files
    (see _PICK_TABLE_CACHE). Only the file-driven path is cached: when no
    WLS file exists the DB fallback runs uncached, exactly as before.
    """
    if current_year is None:
        current_year = date.today().year

    wls_path = _resolve_wls_path() if use_wls_overlay else None
    cache_key = None
    signature = None
    try:
        wls_exists = wls_path.exists() if wls_path is not None else False
    except Exception:
        wls_exists = False
    if wls_exists:
        cache_key = (league_teams, current_year, bool(is_sf))
        signature = _pick_table_source_signature(wls_path)
        with _PICK_TABLE_CACHE_LOCK:
            hit = _PICK_TABLE_CACHE.get(cache_key)
            if hit and hit[0] == signature:
                return dict(hit[1])

    result = _load_pick_value_table_uncached(
        league_teams=league_teams, current_year=current_year,
        is_sf=is_sf, wls_path=wls_path, use_wls_overlay=use_wls_overlay,
    )

    if cache_key is not None:
        with _PICK_TABLE_CACHE_LOCK:
            _PICK_TABLE_CACHE[cache_key] = (signature, dict(result))
            while len(_PICK_TABLE_CACHE) > _PICK_TABLE_CACHE_MAX:
                _PICK_TABLE_CACHE.pop(next(iter(_PICK_TABLE_CACHE)))
    return result


def _load_pick_value_table_uncached(
    league_teams: int = 10,
    current_year: int | None = None,
    *,
    is_sf: bool = False,
    wls_path=None,
    use_wls_overlay: bool = True,
) -> Dict[str, float]:
    if current_year is None:
        current_year = date.today().year

    final: Dict[str, float] = {}
    axis = "sf" if is_sf else "1qb"

    # Primary source: WLS latest file (has both slot and bucket picks).
    # Skipped entirely when use_wls_overlay is False (see
    # load_pick_value_table): the table then comes only from the DB
    # fallback below, never from the WLS solve's own previous output.
    if wls_path is None and use_wls_overlay:
        wls_path = _resolve_wls_path()

    if use_wls_overlay and wls_path is not None and wls_path.exists():
        try:
            wls_data = json.loads(
                wls_path.read_text(encoding="utf-8")
                if hasattr(wls_path, "read_text")
                else open(wls_path, encoding="utf-8").read()
            )
            # Prefer the requested axis; fall back to 1qb if SF is empty.
            wls_axis = wls_data.get(axis) or {}
            if is_sf and not wls_axis:
                wls_axis = wls_data.get("1qb", {})
            fixed = _finalize_wls_axis(
                wls_axis, current_year=current_year, is_sf=is_sf
            )
            if fixed:
                return fixed
        except Exception:
            logger.warning(
                "picks: failed to build pick table from market calibration file",
                exc_info=True,
            )

    # Fallback: DB bucket picks (trade_intel_pick_stats)
    if not final:
        try:
            from dashboard_services.db import get_conn
            value_col = (
                "weighted_market_value_sf"
                if is_sf
                else "weighted_market_value_1qb"
            )
            with get_conn() as conn:
                rows = conn.execute(f"""
                    SELECT pick_season, pick_round, pick_bucket,
                           {value_col} AS mkt_val
                    FROM trade_intel_pick_stats
                    WHERE season = (
                        SELECT MAX(season) FROM trade_intel_pick_stats
                        WHERE trade_count >= 10
                    )
                      AND trade_count >= 10
                      AND {value_col} IS NOT NULL
                    ORDER BY pick_season, pick_round, pick_bucket
                """).fetchall()
            for r in rows:
                key = f"{r['pick_season']}_{r['pick_round']}_{r['pick_bucket']}"
                final[key] = float(r["mkt_val"])
        except Exception:
            logger.warning(
                "picks: failed to load pick values from trade_intel_pick_stats",
                exc_info=True,
            )

    # Apply normalization scale for the matching axis
    try:
        _scale_path = DATA_DIR / "market_calibration_scale.json"
        if _scale_path.exists():
            _scale_data = json.loads(_scale_path.read_text(encoding="utf-8"))
            _scale_key = "scale_sf" if is_sf else "scale_1qb"
            _scale = float(
                _scale_data.get(_scale_key)
                or _scale_data.get("scale_1qb", 1.0)
            )
            if _scale and _scale != 1.0:
                final = {k: round(v * _scale, 1) for k, v in final.items()}
    except Exception:
        logger.warning("picks: failed to apply normalization scale", exc_info=True)

    # The DB fallback serves bucket picks too; they get the same
    # monotonicity pass as the WLS path (inside _finalize_wls_axis).
    return _enforce_bucket_monotonicity(final)
