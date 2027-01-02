"""
Rookie prospect data ingestion.

Primary source: Sportradar NFL Draft API (requires SPORTRADAR_API_KEY env var).
Fallback:       Curated seed dataset for 2025 and 2026 draft classes so the
                page works immediately without any external credentials.

Sportradar endpoint (Draft API v1, separate from the main NFL v6 API):
    GET https://api.sportradar.com/draft/nfl/{access_level}/v1/en/{year}/prospects.json
        ?api_key={key}
    OR  x-api-key: {key}  header

    access_level = "trial" | "production"  (matches your key tier)

What this endpoint provides:
    id, name, first_name, last_name, position,
    height (inches), weight (lbs),
    team_name (college), conference {name, alias},
    experience (SR/JR/SO/FR), birth_place (city/state string),
    top_prospect (bool)

What it does NOT provide:
    - Age / birth date  (birth_place is a city string, not a DOB)
    - Combine measurements (40-time, vertical, bench, etc.)
    - College stats

Age, combine data, and stats come from the seed dataset and are preserved
for any player matched by name between Sportradar and the seed.

Normalization contract - every player dict returned by this module has:
    player_id, name, position, school, age, height_inches, weight_lbs,
    draft_class_year, early_declare, transfer_history,
    seasons: [ { season, games_played, rush/rec/pass stats, team, conference,
                  dominator_rating, market_share_yards, market_share_tds,
                  yds_per_carry, yds_per_reception, yds_per_attempt,
                  completion_pct, td_int_ratio, team_pass_rate } ]
    athleticism: { forty_yard, vertical_inches, broad_jump_in, three_cone,
                   short_shuttle, bench_reps, speed_score, ras_score }
"""
from __future__ import annotations

import logging
import csv
import datetime
import hashlib
import io
import json
import os
import re
import time
import warnings
from typing import Any, Dict, List, Optional, Set, Tuple

import unicodedata
from collections import OrderedDict

import requests
def normalize_name(name: str) -> str:
    """
    THE canonical player-name key for name joins in this pipeline.

    Unicode-folds diacritics to ASCII ("Estimé" -> "Estime": the accent
    is folded, not deleted, so the key keeps the letter); lowercases;
    unifies punctuation variants (periods and apostrophes are
    dropped, hyphens and any other punctuation become spaces); collapses
    whitespace; drops generational suffix tokens (Jr./Sr./II/III/IV/V); and
    collapses spaced single-letter initials ("K C" -> "KC").  Both sides of
    a join must pass through here so spelling variants of one player land
    on the same key: "C.J. Carr" == "CJ Carr", "Trey'Dez Green" ==
    "Treydez Green", "Ryan Coleman-Williams" == "Ryan Coleman Williams".
    """
    _SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", str(name))
    s = s.encode("ascii", "ignore").decode("ascii")
    s = s.lower()
    s = s.replace(".", "").replace("'", "").replace("\u2019", "")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    parts = [p for p in s.split() if p not in _SUFFIXES]
    s = " ".join(parts)
    # Collapse spaced single-letter initials: "k c concepcion" -> "kc concepcion"
    s = re.sub(r"\b([a-z])\s([a-z])\b", r"\1\2", s)
    return s.strip()
from .sagarin import get_team_rating as _sagarin_get_team_rating
from .school_classification import (
    school_competition_level as _school_competition_level,
)

# Suppress urllib3 SSL warning for LibreSSL compatibility
warnings.filterwarnings('ignore', message='.*urllib3 v2 only supports OpenSSL.*')

SPORTRADAR_KEY    = os.getenv("SPORTRADAR_API_KEY", "")
SPORTRADAR_ACCESS = os.getenv("SPORTRADAR_ACCESS_LEVEL", "trial")   # "trial" or "production"
_SR_BASE          = "https://api.sportradar.com/draft/nfl"

# Supplementary sources
CFBD_KEY  = os.getenv("CFBD_API_KEY", "")                           # college stats
CFBD_BASE = "https://api.collegefootballdata.com"
_NFLVERSE_COMBINE_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/combine/combine.csv"
)

# CFBD API caching.  Bounded LRU: the cache used to grow for the
# life of the process, and in a long-lived process (the jobs app, a
# multi-hour backfill) every distinct response ever fetched stayed
# resident - one of the largest discretionary memory holders on a
# memory-tight host.  Entries are response payloads keyed by request
# with a 1-hour TTL; callers already tolerate a TTL miss (they just
# refetch), so evicting the least-recently-used entry past the cap
# is behavior-neutral apart from that refetch - and under
# CFBD_PERSIST_STORE=1 the refetch is a store hit, not a quota call.
_CFBD_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()  # {cache_key: {"data": data, "timestamp": timestamp}}
_CFBD_CACHE_TTL = 3600  # 1 hour cache TTL for CFBD data
_CFBD_CACHE_MAX_ENTRIES = 512

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _slug(name: str) -> str:
    """Convert 'Travis Hunter' → 'TRAVIS_HUNTER'. Strips periods so 'K.C.' → 'KC'."""
    return re.sub(r"[^A-Z0-9]+", "_", name.upper().replace(".", "")).strip("_")


def _safe(v, default=None):
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _safe_int(v, default=None):
    try:
        return int(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _sportradar_get(path: str, retries: int = 3) -> Optional[Any]:
    """
    GET from Sportradar Draft API with retry/backoff.
    Sends the API key as both query param and header (Sportradar accepts both).
    Returns parsed JSON or None on failure.
    """
    url = f"{_SR_BASE}/{SPORTRADAR_ACCESS}/v1/en/{path}"
    headers = {"x-api-key": SPORTRADAR_KEY, "Accept": "application/json"}
    params  = {"api_key": SPORTRADAR_KEY}

    last_error = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=20)
            resp.raise_for_status()
            return resp.json()
        except requests.Timeout as exc:
            last_error = f"Timeout after 20s"
            wait = 2 ** attempt
            print(f"[sportradar] {path} attempt {attempt + 1}/{retries}: TIMEOUT - retrying in {wait}s")
            time.sleep(wait)
        except requests.HTTPError as exc:
            last_error = f"HTTP {exc.response.status_code}: {exc.response.reason}"
            if exc.response.status_code == 401:
                print(f"[sportradar] {path} FAILED: Authentication error (401) - check SPORTRADAR_API_KEY")
                return None
            elif exc.response.status_code == 403:
                print(f"[sportradar] {path} FAILED: Forbidden (403) - check API key permissions or access level (current: {SPORTRADAR_ACCESS})")
                return None
            elif exc.response.status_code == 404:
                print(f"[sportradar] {path} FAILED: Not found (404) - invalid path or year")
                return None
            elif exc.response.status_code == 429:
                wait = 2 ** attempt
                print(f"[sportradar] {path} attempt {attempt + 1}/{retries}: RATE LIMITED (429) - retrying in {wait}s")
                time.sleep(wait)
            else:
                wait = 2 ** attempt
                print(f"[sportradar] {path} attempt {attempt + 1}/{retries}: HTTP {exc.response.status_code} - retrying in {wait}s")
                time.sleep(wait)
        except requests.RequestException as exc:
            last_error = f"Request failed: {type(exc).__name__}: {exc}"
            wait = 2 ** attempt
            print(f"[sportradar] {path} attempt {attempt + 1}/{retries}: {type(exc).__name__} - retrying in {wait}s")
            time.sleep(wait)
        except Exception as exc:
            last_error = f"Unexpected error: {type(exc).__name__}: {exc}"
            print(f"[sportradar] {path} attempt {attempt + 1}/{retries}: UNEXPECTED ERROR - {last_error}")
            return None
    
    print(f"[sportradar] {path} FAILED after {retries} attempts - Last error: {last_error}")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Supplementary source 1 - NFLVerse combine.csv  (no auth required)
# Provides: forty_yard, vertical_inches, broad_jump_in, bench_reps,
#           three_cone, short_shuttle, height, weight, school
# URL: https://github.com/nflverse/nflverse-data/releases/download/combine/combine.csv
# ─────────────────────────────────────────────────────────────────────────────

def _nflverse_broad_jump_in(raw) -> Optional[float]:
    """Decode an nflverse broad_jump value to inches.

    The feed's column is a feet/inches concatenation, not a
    decimal: 1002 means 10 ft 2 in (122 in), 911 means 9 ft
    11 in. Read as a bare number it stored 78 live 2026 rows
    at 800-1100 "inches" (a silent data bug: the stored value
    graded as the pool's best jump ever for every carrier).
    Decode rule: feet = v // 100, inches = v % 100, applied
    only when the inches part is a legal inches value (<= 11)
    and the total is in the concatenated range (>= 200);
    anything else is already inches and passes through.
    """
    if raw is None:
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    if v >= 200 and (v % 100) <= 11:
        return (v // 100) * 12 + (v % 100)
    return v


def fetch_nflverse_combine(draft_year: int) -> Dict[str, Dict[str, Any]]:
    """
    Download the NFLVerse combine CSV and return a name-keyed dict of
    combine measurements for prospects from `draft_year`.

    Returns {player_name_lower: athleticism_dict}  where athleticism_dict has:
        forty_yard, vertical_inches, broad_jump_in, bench_reps,
        three_cone, short_shuttle
    Also includes height_inches and weight_lbs as fallback bio fields.
    """
    print(f"[nflverse] Starting combine data fetch for draft year {draft_year}")
    print(f"[nflverse] URL: {_NFLVERSE_COMBINE_URL}")
    
    try:
        print("[nflverse] Downloading combine.csv from NFLVerse")
        resp = requests.get(_NFLVERSE_COMBINE_URL, timeout=30)
        resp.raise_for_status()
        print(f"[nflverse] Downloaded {len(resp.text)} bytes")
    except requests.Timeout:
        print("[nflverse] FAILED: Download timeout after 30s - NFLVerse may be slow or unreachable")
        return {}
    except requests.HTTPError as exc:
        print(f"[nflverse] FAILED: HTTP {exc.response.status_code} ({exc.response.reason}) - URL may have changed or GitHub rate limit")
        return {}
    except requests.RequestException as exc:
        print(f"[nflverse] FAILED: Network error - {type(exc).__name__}: {exc}")
        return {}
    except Exception as exc:
        print(f"[nflverse] FAILED: Unexpected error - {type(exc).__name__}: {exc}")
        return {}

    results: Dict[str, Dict[str, Any]] = {}
    reader = csv.DictReader(io.StringIO(resp.text))
    total_rows = 0
    matching_rows = 0
    parse_errors = 0
    
    try:
        for row in reader:
            total_rows += 1
            # draft_year column is the year they were drafted
            try:
                row_year = _safe_int(row.get("draft_year") or row.get("season"))
            except Exception as exc:
                print(f"[nflverse] Parse error for draft_year in row {total_rows}: {exc}")
                parse_errors += 1
                continue
                
            if row_year != draft_year:
                continue

            matching_rows += 1
            name = (row.get("player_name") or "").strip().lower()
            if not name:
                print(f"[nflverse] Skipping row {total_rows}: no player_name")
                continue

            try:
                def _csv_float(col):
                    v = row.get(col, "").strip()
                    return _safe(v) if v and v != "NA" else None

                def _csv_int(col):
                    v = row.get(col, "").strip()
                    return _safe_int(v) if v and v != "NA" else None

                ath: Dict[str, Any] = {}
                if (v := _csv_float("forty"))        is not None: ath["forty_yard"]      = v
                if (v := _csv_float("vertical"))     is not None: ath["vertical_inches"] = v
                if (v := _csv_float("broad_jump"))   is not None: ath["broad_jump_in"]   = _nflverse_broad_jump_in(v)
                if (v := _csv_int("bench"))          is not None: ath["bench_reps"]      = v
                if (v := _csv_float("cone"))         is not None: ath["three_cone"]      = v
                if (v := _csv_float("shuttle"))      is not None: ath["short_shuttle"]   = v

                # Height is "6-2" format in nflverse; weight is integer lbs
                height = _parse_height(row.get("ht"))
                weight = _csv_int("wt")

                raw_bd = (row.get("birthdate") or row.get("birth_date") or "").strip()
                birthdate = raw_bd if raw_bd and raw_bd not in ("NA", "na", "") else None

                results[name] = {
                    "athleticism":    ath,
                    "height_inches":  height,
                    "weight_lbs":     weight,
                    "birthdate":      birthdate,
                }
            except Exception as exc:
                print(f"[nflverse] Parse error for player '{name or 'UNKNOWN'}' in row {total_rows}: {exc}")
                parse_errors += 1
                continue
    except csv.Error as exc:
        print(f"[nflverse] FAILED: CSV parsing error at row {total_rows} - {exc}")
        return results  # Return what we have so far
    except Exception as exc:
        print(f"[nflverse] FAILED: Unexpected error during CSV processing - {type(exc).__name__}: {exc}")
        return results

    print(f"[nflverse] Loaded combine data for {len(results)} prospects for {draft_year} ({total_rows} total rows, {parse_errors} parse errors)")
    print(f"[nflverse] Found {matching_rows} matching rows for {draft_year} in combine data")
    return results


def fetch_local_combine_csv(draft_year: int) -> Dict[str, Dict[str, Any]]:
    """
    Process the local combine CSV file and return a name-keyed dict of
    combine measurements for prospects from `draft_year`.

    Returns {player_name_lower: athleticism_dict}  where athleticism_dict has:
        forty_yard, vertical_inches, broad_jump_in, bench_reps,
        three_cone, short_shuttle
    Also includes height_inches and weight_lbs as fallback bio fields.
    """
    import pandas as pd
    import re
    import time
    from pathlib import Path
    
    print(f"[local_combine] Processing local combine CSV for draft year {draft_year}")
    
    csv_dir = Path(__file__).parent.parent.parent / "cache"
    csv_path = csv_dir / "athleticism" / f"{draft_year}.csv"
    if not csv_path.exists():
        csv_path = csv_dir / f"Official Times & Measurements - {draft_year}.csv"
    
    if not csv_path.exists():
        print(f"[local_combine] ERROR: CSV file not found at {csv_path}")
        return {}
    mtime = csv_path.stat().st_mtime
    print(f"[local_combine] Using {csv_path} (mtime {mtime})")
    stale_days = 400
    if (time.time() - mtime) > stale_days * 86400:
        print(f"[local_combine] WARNING: athleticism CSV is older than {stale_days} days")
    
    try:
        # Read the CSV file with proper header handling
        df = pd.read_csv(csv_path, header=2)
        df = df.dropna(axis=1, how='all').dropna(how='all')
        
        # Filter for target positions (QB, RB, WR, TE)
        target_positions = ['QB', 'RB', 'WR', 'TE']
        filtered_df = df[df['POS'].isin(target_positions)].copy()
        
        results: Dict[str, Dict[str, Any]] = {}
        total_rows = len(filtered_df)
        matching_rows = 0
        parse_errors = 0
        
        for _, row in filtered_df.iterrows():
            try:
                player_name = str(row['PLAYER']).strip()
                if not player_name or player_name == 'nan':
                    parse_errors += 1
                    continue
                
                # Clean player name (remove suffixes, convert to lowercase for key)
                clean_name = re.sub(r'\s+(Jr\.|Sr\.|II|III|IV)$', '', player_name)
                name_key = clean_name.lower().strip()
                
                # Extract combine measurements
                athleticism = {}
                
                # 40-yard dash
                forty = row.get('40 (O)')
                if pd.notna(forty) and forty != '':
                    try:
                        athleticism['forty_yard'] = float(forty)
                    except (ValueError, TypeError):
                        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
                
                # Vertical jump (inches)
                vertical = row.get('VERT')
                if pd.notna(vertical) and vertical != '':
                    try:
                        vert_val = float(vertical)
                        if vert_val.is_integer():
                            athleticism['vertical_inches'] = int(vert_val)
                        else:
                            athleticism['vertical_inches'] = vert_val
                    except (ValueError, TypeError):
                        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
                
                # Broad jump (inches)
                broad = row.get('BROAD')
                if pd.notna(broad) and broad != '':
                    try:
                        athleticism['broad_jump_in'] = int(float(broad))
                    except (ValueError, TypeError):
                        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
                
                # 3-cone drill
                three_cone = row.get('3 CONE')
                if pd.notna(three_cone) and three_cone != '':
                    try:
                        athleticism['three_cone'] = float(three_cone)
                    except (ValueError, TypeError):
                        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
                
                # Short shuttle
                shuttle = row.get('SHUTTLE')
                if pd.notna(shuttle) and shuttle != '':
                    try:
                        athleticism['short_shuttle'] = float(shuttle)
                    except (ValueError, TypeError):
                        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
                
                # Bench press
                bench = row.get('BENCH')
                if pd.notna(bench) and bench != '':
                    try:
                        athleticism['bench_reps'] = int(float(bench))
                    except (ValueError, TypeError):
                        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
                
                # Height (convert NFL format to inches)
                height = row.get('HEIGHT')
                if pd.notna(height) and height != '':
                    try:
                        height_str = str(int(float(height)))  # Convert to string without decimal
                        if len(height_str) == 4 and height_str.isdigit():
                            # NFL format: first digit = feet, next two digits = inches, last digit = eighths
                            feet = int(height_str[0])
                            inches = int(height_str[1:3])
                            eighths = int(height_str[3])
                            total_inches = feet * 12 + inches + eighths / 8
                            athleticism['height_inches'] = total_inches
                    except (ValueError, TypeError):
                        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
                
                # Weight
                weight = row.get('WEIGHT')
                if pd.notna(weight) and weight != '':
                    try:
                        athleticism['weight_lbs'] = int(float(weight))
                    except (ValueError, TypeError):
                        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
                
                # RAS (Relative Athletic Score)
                ras = row.get('RAS')
                if pd.notna(ras) and ras != '':
                    try:
                        athleticism['ras_score'] = float(ras)
                    except (ValueError, TypeError):
                        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
                
                # Only add if we have at least one measurement
                if athleticism:
                    # Structure the data as expected by upsert_prospect_athleticism
                    results[name_key] = {
                        "athleticism": athleticism,
                        "height_inches": athleticism.get("height_inches"),
                        "weight_lbs": athleticism.get("weight_lbs")
                    }
                    matching_rows += 1
                
            except Exception as exc:
                parse_errors += 1
                print(f"[local_combine] Parse error for row: {exc}")
                continue
        
        print(f"[local_combine] Processed combine data for {len(results)} prospects for {draft_year} ({total_rows} total rows, {parse_errors} parse errors)")
        print(f"[local_combine] Found {matching_rows} matching rows with measurements for {draft_year}")
        return results
        
    except Exception as exc:
        print(f"[local_combine] ERROR: Failed to process CSV file - {type(exc).__name__}: {exc}")
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Supplementary source 2 - CFBD college stats  (requires CFBD_API_KEY)
# Provides: per-season receiving/rushing/passing stats, games_played,
#           team, conference, market share, dominator rating
# ─────────────────────────────────────────────────────────────────────────────

_CFBD_THROTTLE_S = 4.0   # 600 req/hr = 1 per 6s; 4s sleep + ~0.5s latency ≈ 720/hr (safe)

def _get_cache_key(path: str, params: Optional[Dict[str, Any]] = None) -> str:
    """Generate a unique cache key for CFBD API requests."""
    key_data = f"{path}:{str(params or {})}"
    return hashlib.md5(key_data.encode()).hexdigest()


def _is_cache_valid(timestamp: float) -> bool:
    """Check if cached data is still valid based on TTL."""
    return time.time() - timestamp < _CFBD_CACHE_TTL


# ─────────────────────────────────────────────────────────────────────
# Persistent CFBD response store (opt-in: CFBD_PERSIST_STORE=1)
#
# The in-memory cache above lives for one process and one hour, so
# every retry of the derive / reference-population build / backtest
# re-bought the same historical responses until the monthly CFBD
# allowance was gone. Past-season CFBD data is immutable: with
# CFBD_PERSIST_STORE=1, _cfbd_get consults a Postgres store
# (cfbd_response_cache) before any network call and writes every
# successful, NON-EMPTY response back to it, so a given endpoint +
# params is fetched exactly once, ever, across all processes and runs.
# Failures and empty responses are never stored (no poisoning), and
# any store error degrades to a normal live fetch - a fetch must never
# crash over the store. With the flag off, _cfbd_get behaves exactly
# as it always has; the live pipeline is untouched.
#
# CFBD_CALL_BUDGET (integer, unset = unlimited) caps the actual
# network calls this process may make while the flag is on; the call
# that would exceed it raises CfbdBudgetExhausted BEFORE fetching, so
# a budgeted run stops cleanly with all progress already durable. The
# retry ladder also collapses under the flag (max 2 attempts, short
# sleeps): a quota wall must stop a run fast, not burn minutes of
# back-off per endpoint.
# ─────────────────────────────────────────────────────────────────────

class CfbdBudgetExhausted(Exception):
    """The next CFBD network call would exceed CFBD_CALL_BUDGET."""


CFBD_NETWORK_CALLS = 0  # actual HTTP calls made by this process
CFBD_STORE_HITS = 0     # responses served from the persistent store

# Fetch-failure registry: _cfbd_get fails soft to None, so without
# this a caller cannot tell a complete fold from one built on
# rate-limited (429) or otherwise failed fetches.  Every _cfbd_get
# call that gives up (immediate 4xx return, unexpected error, or
# retries exhausted) records exactly one entry here.  The prospect
# maps backfill snapshots the count around a class and refuses to
# write or mark the class done when it moved: a partial fold must
# never pass for a complete one.
#
# RECOVERY: a failure is keyed on the request identity (the store
# key: endpoint + canonical params).  When a later _cfbd_get call
# for the SAME request is served - persistent-store hit, TTL-cache
# hit, or a live success - the payload demonstrably arrived, so the
# failure is marked recovered and stops counting against the class
# (the 2027-01-01 Louisiana case: one /plays call timed out, the
# payload later served from the store, the composition completed -
# yet the raw count would have voided the whole class).  A failure
# whose payload never arrived stays unrecovered and blocks exactly
# as before.  Records for unrecovered failures are never pruned;
# recovered ones are capped.
CFBD_FETCH_FAILURES = 0
CFBD_FETCH_FAILURE_LOG: List = []  # (seq, "path: reason"), newest last
_FETCH_FAILURE_LOG_CAP = 200
# seq -> {"key": request identity or None, "entry": str,
#         "recovered": bool}
CFBD_FETCH_FAILURE_RECORDS: Dict[int, Dict[str, Any]] = {}
_RECOVERED_RECORD_CAP = 1000


def _note_fetch_failure(path: str, reason: str,
                        request_key: Optional[str] = None) -> None:
    global CFBD_FETCH_FAILURES
    CFBD_FETCH_FAILURES += 1
    entry = f"{path}: {reason}"
    CFBD_FETCH_FAILURE_LOG.append((CFBD_FETCH_FAILURES, entry))
    if len(CFBD_FETCH_FAILURE_LOG) > _FETCH_FAILURE_LOG_CAP:
        del CFBD_FETCH_FAILURE_LOG[:len(CFBD_FETCH_FAILURE_LOG)
                                   - _FETCH_FAILURE_LOG_CAP]
    CFBD_FETCH_FAILURE_RECORDS[CFBD_FETCH_FAILURES] = {
        "key": request_key, "entry": entry, "recovered": False}
    if len(CFBD_FETCH_FAILURE_RECORDS) > 2 * _RECOVERED_RECORD_CAP:
        # Prune only recovered records (oldest first); an
        # unrecovered record is the guard's memory and stays.
        recovered = [seq for seq, rec
                     in CFBD_FETCH_FAILURE_RECORDS.items()
                     if rec["recovered"]]
        for seq in recovered[:len(recovered) - _RECOVERED_RECORD_CAP]:
            del CFBD_FETCH_FAILURE_RECORDS[seq]


def _note_fetch_recovery(request_key: Optional[str]) -> None:
    """Mark every outstanding failure for this exact request as
    recovered: the payload was subsequently served (store hit,
    cache hit, or live success through _cfbd_get), so the data the
    failed call was after demonstrably arrived in this process."""
    if not request_key:
        return
    for rec in CFBD_FETCH_FAILURE_RECORDS.values():
        if not rec["recovered"] and rec["key"] == request_key:
            rec["recovered"] = True


def cfbd_fetch_failure_count() -> int:
    """Failed _cfbd_get calls so far in this process (one per call
    that returned None, not per retry attempt)."""
    return CFBD_FETCH_FAILURES


def cfbd_fetch_failures_since(count: int) -> List[str]:
    """Failure entries recorded after a cfbd_fetch_failure_count
    snapshot (best-effort: the retained log is capped, the count
    itself is exact)."""
    return [entry for seq, entry in CFBD_FETCH_FAILURE_LOG
            if seq > count]


def cfbd_unrecovered_failures_since(count: int) -> List[str]:
    """Entries for failures recorded after a cfbd_fetch_failure_count
    snapshot whose payload was never subsequently served.  This is
    the backfill guard's basis: recovered failures (the same request
    later served) do not block a class; unrecovered ones do."""
    return [rec["entry"]
            for seq, rec in CFBD_FETCH_FAILURE_RECORDS.items()
            if seq > count and not rec["recovered"]]


def cfbd_unrecovered_failure_count_since(count: int) -> int:
    """Count of cfbd_unrecovered_failures_since(count)."""
    return len(cfbd_unrecovered_failures_since(count))

_PERSIST_MAX_ATTEMPTS = 2     # retry cap while the store flag is on
_PERSIST_MAX_SLEEP_S = 5      # back-off cap while the store flag is on
_PERSIST_TABLE_READY = False  # cfbd_response_cache ensured in-process
_PERSIST_NO_DB_WARNED = False


def _persist_store_enabled() -> bool:
    """True when CFBD_PERSIST_STORE=1 AND DATABASE_URL is set. Checked
    at call time so the env can be toggled without a reimport. Flag on
    but no DATABASE_URL: warn once, behave as flag-off."""
    global _PERSIST_NO_DB_WARNED
    if (os.environ.get("CFBD_PERSIST_STORE") or "").strip() != "1":
        return False
    if os.environ.get("DATABASE_URL"):
        return True
    if not _PERSIST_NO_DB_WARNED:
        _PERSIST_NO_DB_WARNED = True
        print("[cfbd] CFBD_PERSIST_STORE=1 but DATABASE_URL is unset - "
              "persistent store disabled (fetching live)")
    return False


def _cfbd_store_key(path: str, params: Optional[Dict[str, Any]] = None) -> str:
    """Store key: endpoint + canonical (sorted) params, so the same
    request always maps to the same row regardless of dict order."""
    canonical = json.dumps(params or {}, sort_keys=True, default=str,
                           separators=(",", ":"))
    return f"{path}|{canonical}"


def _persist_connect():
    import psycopg

    return psycopg.connect(os.environ["DATABASE_URL"])


def _persist_ensure_table(cur) -> None:
    global _PERSIST_TABLE_READY
    if _PERSIST_TABLE_READY:
        return
    cur.execute(
        "CREATE TABLE IF NOT EXISTS cfbd_response_cache ("
        "cache_key text PRIMARY KEY, "
        "response jsonb, "
        "fetched_at timestamptz DEFAULT now())"
    )
    _PERSIST_TABLE_READY = True


_STORE_MISS = object()


def _persist_lookup(store_key: str):
    """The stored response for store_key, or _STORE_MISS. Any store
    error degrades to a miss; the live fetch then proceeds as normal."""
    try:
        with _persist_connect() as conn:
            with conn.cursor() as cur:
                _persist_ensure_table(cur)
                cur.execute(
                    "SELECT response FROM cfbd_response_cache "
                    "WHERE cache_key = %s",
                    (store_key,),
                )
                row = cur.fetchone()
        return _STORE_MISS if row is None else row[0]
    except Exception as exc:
        print(f"[cfbd] persistent store lookup failed "
              f"({type(exc).__name__}: {exc}) - fetching live")
        return _STORE_MISS


def _persist_save(store_key: str, data: Any) -> None:
    """Store a successful, non-empty response. A store failure is a
    warning only; the fetched data still returns to the caller."""
    try:
        with _persist_connect() as conn:
            with conn.cursor() as cur:
                _persist_ensure_table(cur)
                cur.execute(
                    "INSERT INTO cfbd_response_cache (cache_key, response) "
                    "VALUES (%s, %s) ON CONFLICT (cache_key) DO NOTHING",
                    (store_key, json.dumps(data)),
                )
    except Exception as exc:
        print(f"[cfbd] WARNING: persistent store save failed "
              f"({type(exc).__name__}: {exc}) - response not stored")


def _cfbd_call_budget() -> Optional[int]:
    raw = (os.environ.get("CFBD_CALL_BUDGET") or "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        print(f"[cfbd] CFBD_CALL_BUDGET={raw!r} is not an integer - ignoring")
        return None


def _note_store_hit() -> None:
    global CFBD_STORE_HITS
    CFBD_STORE_HITS += 1


def _note_network_call(path: str) -> None:
    """Count one actual network call. Under CFBD_CALL_BUDGET, the call
    that would exceed the budget raises CfbdBudgetExhausted BEFORE
    any request is made."""
    global CFBD_NETWORK_CALLS
    budget = _cfbd_call_budget()
    if budget is not None and CFBD_NETWORK_CALLS >= budget:
        raise CfbdBudgetExhausted(
            f"CFBD call budget exhausted ({CFBD_NETWORK_CALLS}/{budget} "
            f"network calls) before {path}"
        )
    CFBD_NETWORK_CALLS += 1


def _response_storable(data: Any) -> bool:
    """Only successful, NON-EMPTY responses are stored: an empty
    payload from a starved or partial window must never poison the
    store the way empty TTL-cache entries did."""
    if data is None:
        return False
    if isinstance(data, (list, dict, str)) and len(data) == 0:
        return False
    return True


def _cfbd_get(path: str, params: Dict[str, Any] = None, retries: int = 5) -> Optional[Any]:
    # The request identity keys the failure registry's recovery
    # tracking: a later serve of this exact request (any path
    # below) recovers an earlier failure for it.
    request_key = _cfbd_store_key(path, params)
    persist = _persist_store_enabled()
    store_key = None
    if persist:
        store_key = request_key
        stored = _persist_lookup(store_key)
        if stored is not _STORE_MISS:
            _note_store_hit()
            _note_fetch_recovery(request_key)
            print(f"[cfbd] {path} STORE HIT")
            return stored

    # Check cache first
    cache_key = _get_cache_key(path, params)
    cached_entry = _CFBD_CACHE.get(cache_key)

    if cached_entry and _is_cache_valid(cached_entry["timestamp"]):
        _CFBD_CACHE.move_to_end(cache_key)
        _note_fetch_recovery(request_key)
        print(f"[cfbd] {path} CACHE HIT")
        return cached_entry["data"]

    url = f"{CFBD_BASE}{path}"
    headers = {"Accept": "application/json", "Authorization": f"Bearer {CFBD_KEY}"}

    time.sleep(_CFBD_THROTTLE_S)  # global throttle before every call

    # Under the persistent-store flag the retry ladder collapses: a
    # quota wall must stop the run fast, not burn minutes per endpoint.
    max_attempts = min(retries, _PERSIST_MAX_ATTEMPTS) if persist else retries

    def _sleep(wait):
        if persist:
            wait = min(wait, _PERSIST_MAX_SLEEP_S)
        time.sleep(wait)

    last_error = None
    for attempt in range(max_attempts):
        if persist:
            _note_network_call(path)  # may raise CfbdBudgetExhausted
        try:
            resp = requests.get(url, headers=headers, params=params or {}, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            # Persist successful, non-empty responses so this exact
            # request is never bought again (flag-gated; failures and
            # empties are never stored).
            if persist and _response_storable(data):
                _persist_save(store_key, data)

            # Cache the successful response (bounded LRU: evict the
            # least-recently-used entries past the cap).
            _CFBD_CACHE[cache_key] = {
                "data": data,
                "timestamp": time.time()
            }
            _CFBD_CACHE.move_to_end(cache_key)
            while len(_CFBD_CACHE) > _CFBD_CACHE_MAX_ENTRIES:
                _CFBD_CACHE.popitem(last=False)
            _note_fetch_recovery(request_key)
            print(f"[cfbd] {path} CACHED (TTL: {_CFBD_CACHE_TTL}s)")
            return data
        except requests.Timeout:
            last_error = "Timeout after 15s"
            wait = 2 ** attempt
            _sleep(wait)
        except requests.HTTPError as exc:
            last_error = f"HTTP {exc.response.status_code}: {exc.response.reason}"
            if exc.response.status_code == 401:
                print(f"[cfbd] {path} FAILED: Authentication error (401) - check CFBD_API_KEY is valid")
                _note_fetch_failure(path, "HTTP 401", request_key)
                return None
            elif exc.response.status_code == 403:
                print(f"[cfbd] {path} FAILED: Forbidden (403) - API key may not have required permissions")
                _note_fetch_failure(path, "HTTP 403", request_key)
                return None
            elif exc.response.status_code == 404:
                print(f"[cfbd] {path} FAILED: Not found (404) - invalid endpoint or parameters: {params}")
                _note_fetch_failure(path, "HTTP 404", request_key)
                return None
            elif exc.response.status_code == 400:
                print(f"[cfbd] {path} FAILED: Bad Request (400) - invalid parameters: {params}")
                _note_fetch_failure(path, "HTTP 400", request_key)
                return None
            elif exc.response.status_code == 429:
                # Respect Retry-After header if present, else exponential back-off
                retry_after = exc.response.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait = int(retry_after) + 1
                    except (ValueError, TypeError):
                        wait = 15 * (2 ** attempt)
                else:
                    wait = 15 * (2 ** attempt)   # 15s, 30s, 60s, 120s, 240s
                if persist:
                    wait = min(wait, _PERSIST_MAX_SLEEP_S)
                print(f"[cfbd] {path} attempt {attempt + 1}/{max_attempts}: RATE LIMITED (429) - backing off {wait}s")
                _sleep(wait)
            else:
                wait = 2 ** attempt
                print(f"[cfbd] {path} attempt {attempt + 1}/{max_attempts}: HTTP {exc.response.status_code} - retrying in {wait}s")
                _sleep(wait)
        except requests.RequestException as exc:
            last_error = f"Request failed: {type(exc).__name__}"
            wait = 2 ** attempt
            print(f"[cfbd] {path} attempt {attempt + 1}/{max_attempts}: {type(exc).__name__} - retrying in {wait}s")
            _sleep(wait)
        except Exception as exc:
            last_error = f"Unexpected error: {type(exc).__name__}: {exc}"
            print(f"[cfbd] {path} FAILED: UNEXPECTED ERROR - {last_error}")
            _note_fetch_failure(path, last_error, request_key)
            return None

    print(f"[cfbd] {path} FAILED after {max_attempts} attempts - Last error: {last_error}")
    _note_fetch_failure(
        path, f"after {max_attempts} attempts: {last_error}", request_key)
    return None


# ─────────────────────────────────────────────────────────────────────
# CFBD /games schedule cache seed (Film Room picker)
#
# The Film Room's Add Game opponent picker reads a player's real
# schedule from the /games responses in the persistent store, under
# '/games|{"year":YYYY}' keys. Nothing else in the pipeline fetches
# /games, so unless something seeds those rows the picker falls back
# to the generic team list for EVERY player. This is that seed,
# shared by the pipeline (run_rookie_pipeline_staged calls it as a
# fail-soft Stage 0, so the manual step can never be skipped again)
# and the manual CLI (scripts/seed_cfbd_games_cache.py): for each
# chartable season, one /games fetch through _cfbd_get — which
# writes through the store — the first time the season is missing,
# and never again. Stored seasons are skipped without a network
# call, and past-season schedules are immutable, so a stored row
# never goes stale.
# ─────────────────────────────────────────────────────────────────────

def chartable_seasons() -> List[int]:
    """Every season present in rookie_prospect_source_data — exactly
    the seasons chartable players have stored lines for, so the
    /games seed covers every season the Film Room picker can be
    asked about and no others."""
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT season FROM rookie_prospect_source_data "
                "WHERE season IS NOT NULL ORDER BY season")
            return [int(r["season"] if isinstance(r, dict) else r[0])
                    for r in cur.fetchall()]


def ensure_cfbd_games_cache(
    seasons: Optional[List[int]] = None,
    write: bool = True,
) -> Dict[int, Dict[str, Any]]:
    """Make sure the persistent store holds a /games row for every
    chartable season. Returns {season: {"status": ..., "games": n}}:

    - "stored":  the row was already in the store; no network call.
    - "fetched": the season was missing and this call fetched and
      stored it (one network call for that season, ever).
    - "missing": write=False (dry run) and the season is not stored.
    - "failed":  the fetch came back empty or raised; the season
      stays missing and a later run retries it.
    - "skipped": the persistent store cannot hold anything in this
      process (no DATABASE_URL), so no fetch was bought.

    Fail-soft by contract: this function never raises. The schedule
    cache must never break the pipeline run that carries it, so
    every failure is logged and reported, not thrown. The persistent
    store is switched on for the duration of the call (and restored
    afterwards) so the fetch writes through to the store under the
    canonical key no matter how the caller process is configured.
    """
    out: Dict[int, Dict[str, Any]] = {}
    try:
        if seasons is None:
            seasons = chartable_seasons()
        seasons = sorted({int(s) for s in seasons if s})
        if not seasons:
            return out
        if not os.environ.get("DATABASE_URL"):
            print("[cfbd] /games seed skipped: DATABASE_URL is unset, "
                  "so the persistent store cannot hold the responses")
            return {s: {"status": "skipped", "games": None}
                    for s in seasons}
        prev_flag = os.environ.get("CFBD_PERSIST_STORE")
        os.environ["CFBD_PERSIST_STORE"] = "1"
        try:
            for season in seasons:
                key = _cfbd_store_key("/games", {"year": season})
                try:
                    stored = _persist_lookup(key)
                    if stored is not _STORE_MISS:
                        out[season] = {
                            "status": "stored",
                            "games": (len(stored)
                                      if isinstance(stored, list)
                                      else None)}
                        continue
                    if not write:
                        out[season] = {"status": "missing", "games": None}
                        continue
                    data = _cfbd_get("/games", {"year": season})
                    if data:
                        out[season] = {"status": "fetched",
                                       "games": len(data)}
                    else:
                        out[season] = {"status": "failed", "games": None}
                        print(f"[cfbd] /games seed: season {season} "
                              "fetch returned nothing; it stays "
                              "missing and a later run retries it")
                except Exception as exc:
                    out[season] = {"status": "failed", "games": None}
                    print(f"[cfbd] /games seed: season {season} failed "
                          f"({type(exc).__name__}: {exc}); continuing")
        finally:
            if prev_flag is None:
                os.environ.pop("CFBD_PERSIST_STORE", None)
            else:
                os.environ["CFBD_PERSIST_STORE"] = prev_flag
    except Exception as exc:
        print(f"[cfbd] /games seed aborted (non-fatal): "
              f"{type(exc).__name__}: {exc}")
    return out


# ─────────────────────────────────────────────────────────────────────
# CFBD /stats/player/season cache seed (archive season stats)
#
# fetch_cfbd_college_stats — the read the reference-population /
# archive build grades historical classes from — pulls each season's
# combined player season stats through
# _cfbd_get("/stats/player/season", {"year": yr, "seasonType":
# "both"}), which consults the persistent store first. The store
# only ever holds what some run actually fetched with the store on,
# and the combined payloads for 2016-2026 were never among them:
# only the 2012-2015 rows are stored, so grading an archive class
# re-buys a decade of immutable payloads (or, quota gone, grades
# without them). This is the same self-seed as the /games one above,
# shared by the pipeline (Stage 0 of run_rookie_pipeline_staged)
# and the manual CLI (scripts/seed_cfbd_season_stats_cache.py): one
# fetch per missing season, through _cfbd_get so it writes through
# the store under the canonical key, and never again. The payloads
# are multi-MB, which is exactly why the fetch must happen here, in
# the pipeline's own environment, and not from a remote client.
# ─────────────────────────────────────────────────────────────────────

def ensure_cfbd_season_stats_cache(
    seasons: Optional[List[int]] = None,
    write: bool = True,
) -> Dict[int, Dict[str, Any]]:
    """Make sure the persistent store holds a combined
    /stats/player/season row for every chartable season. Returns
    {season: {"status": ..., "rows": n}}:

    - "stored":  the row was already in the store; no network call.
    - "fetched": the season was missing and this call fetched and
      stored it (one network call for that season, ever).
    - "missing": write=False (dry run) and the season is not stored.
    - "failed":  the fetch came back empty or raised; the season
      stays missing and a later run retries it.
    - "skipped": the persistent store cannot hold anything in this
      process (no DATABASE_URL), so no fetch was bought.

    Fail-soft by contract, exactly like ensure_cfbd_games_cache:
    this function never raises. The season-stats cache must never
    break the pipeline run that carries it, so every failure is
    logged and reported, not thrown. The persistent store is
    switched on for the duration of the call (and restored
    afterwards) so the fetch writes through to the store under the
    canonical key no matter how the caller process is configured.
    """
    out: Dict[int, Dict[str, Any]] = {}
    try:
        if seasons is None:
            seasons = chartable_seasons()
        seasons = sorted({int(s) for s in seasons if s})
        if not seasons:
            return out
        if not os.environ.get("DATABASE_URL"):
            print("[cfbd] /stats/player/season seed skipped: "
                  "DATABASE_URL is unset, so the persistent store "
                  "cannot hold the responses")
            return {s: {"status": "skipped", "rows": None}
                    for s in seasons}
        prev_flag = os.environ.get("CFBD_PERSIST_STORE")
        os.environ["CFBD_PERSIST_STORE"] = "1"
        try:
            for season in seasons:
                params = {"year": season, "seasonType": "both"}
                key = _cfbd_store_key("/stats/player/season", params)
                try:
                    stored = _persist_lookup(key)
                    if stored is not _STORE_MISS:
                        out[season] = {
                            "status": "stored",
                            "rows": (len(stored)
                                     if isinstance(stored, list)
                                     else None)}
                        continue
                    if not write:
                        out[season] = {"status": "missing", "rows": None}
                        continue
                    data = _cfbd_get("/stats/player/season", params)
                    if data:
                        out[season] = {"status": "fetched",
                                       "rows": len(data)}
                    else:
                        out[season] = {"status": "failed", "rows": None}
                        print(f"[cfbd] /stats/player/season seed: "
                              f"season {season} fetch returned "
                              "nothing; it stays missing and a later "
                              "run retries it")
                except Exception as exc:
                    out[season] = {"status": "failed", "rows": None}
                    print(f"[cfbd] /stats/player/season seed: season "
                          f"{season} failed ({type(exc).__name__}: "
                          f"{exc}); continuing")
        finally:
            if prev_flag is None:
                os.environ.pop("CFBD_PERSIST_STORE", None)
            else:
                os.environ["CFBD_PERSIST_STORE"] = prev_flag
    except Exception as exc:
        print(f"[cfbd] /stats/player/season seed aborted (non-fatal): "
              f"{type(exc).__name__}: {exc}")
    return out


def _compute_depth_ranks(by_name: Dict[int, Dict[str, List]], years: List[int]) -> Dict:
    """
    Infer positional depth chart ranks from CFBD raw stat rows.

    For each (year, team, position) group, players are ranked by primary volume
    metric descending.  depth_rank=1 is the starter/alpha; depth_rank=2 is the
    clear backup; etc.

    Returns {(name_lower, yr): {"depth_rank": int, "position_group_size": int}}
    """
    _PRIMARY_CAT_STAT = {
        "WR": ("receiving", "YDS"),
        "TE": ("receiving", "YDS"),
        "RB": ("rushing",   "YDS"),
        "QB": ("passing",   "YDS"),
    }

    depth_ranks: Dict = {}

    for yr in years:
        # {(team, position): {name_lower: volume}}
        group_vols: Dict = {}

        for name_lower, rows in (by_name.get(yr) or {}).items():
            for row in rows:
                pos = (row.get("position") or "").upper()
                if pos not in _PRIMARY_CAT_STAT:
                    continue
                cat_want, stat_want = _PRIMARY_CAT_STAT[pos]
                cat = (row.get("category") or "").lower()
                stat_type = row.get("statType", "")
                if cat != cat_want or stat_type != stat_want:
                    continue
                team = (row.get("team") or "").strip()
                if not team:
                    continue
                val = float(row.get("stat") or 0)
                key = (team, pos)
                group_vols.setdefault(key, {})
                group_vols[key][name_lower] = group_vols[key].get(name_lower, 0.0) + val

        for (team, pos), player_vols in group_vols.items():
            sorted_players = sorted(player_vols.items(), key=lambda x: x[1], reverse=True)
            group_size = len(sorted_players)
            for rank, (name_lower, _) in enumerate(sorted_players, start=1):
                depth_ranks[(name_lower, yr)] = {
                    "depth_rank": rank,
                    "position_group_size": group_size,
                }

    return depth_ranks


def compute_dominator_rating(rec_yards, rush_yards, rec_tds, rush_tds,
                             team_total_yards, team_total_tds,
                             position=None, team_pass_yards=None,
                             team_pass_tds=None):
    """The pipeline's dominator formula: 0.65 * yard share + 0.35 *
    TD share, each term counted only when its team total is positive.
    Returns None when neither team total exists - the inputs are
    missing, which is NOT a zero (a player with team totals present
    and no production of his own legitimately computes to 0.0).

    The BASIS depends on position (model v3.5):
    - WR/TE: RECEIVING share - receiving yards/TDs over the team's
      passing totals (team_pass_yards / team_pass_tds). The total-
      offense basis structurally taxed pass catchers (their
      denominator included rushing production they cannot touch):
      Jeremiah Smith's 2024 stored 0.208 on the old basis vs 0.345
      on this one, and the model's breakout anchors (0.35 saturation,
      0.4877 recorded best) were always receiving-basis numbers.
    - RB (and any call without a position): SCRIMMAGE share -
      receiving+rushing over total-offense totals, byte-identical to
      the pre-v3.5 formula.
    A WR/TE call NEVER falls back to the total-offense totals: mixed
    bases in one stored column are the defect this change removes.
    When neither passing total exists the rating is None."""
    pos = (position or "").upper()
    if pos in ("WR", "TE"):
        p_yds = team_pass_yards or 0
        p_tds = team_pass_tds or 0
        if not (p_yds or p_tds):
            return None
        dom = 0.0
        if p_yds > 0:
            dom += ((rec_yards or 0) / p_yds) * 0.65
        if p_tds > 0:
            dom += ((rec_tds or 0) / p_tds) * 0.35
        return round(dom, 4)
    t_yds = team_total_yards or 0
    t_tds = team_total_tds or 0
    if not (t_yds or t_tds):
        return None
    dom = 0.0
    if t_yds > 0:
        dom += (((rec_yards or 0) + (rush_yards or 0)) / t_yds) * 0.65
    if t_tds > 0:
        dom += (((rec_tds or 0) + (rush_tds or 0)) / t_tds) * 0.35
    return round(dom, 4)


def derive_season_dominator(season: Dict, position=None) -> bool:
    """Fill season["dominator_rating"] from the season's OWN inputs
    (player receiving/rushing lines + team totals, all carried on the
    season dict / stored row) when the rating is missing but the
    inputs are present. Returns True when a value was derived.

    This is the write-path repair for the stored-data defect where a
    season row was persisted without a dominator (team totals absent
    from the in-memory fetch map at build time) and then never
    recomputed: every writer that persists a season row runs the row
    through here first, so any row whose inputs exist carries the
    rating. A season whose inputs are genuinely absent keeps
    dominator None - missing stays missing, never fabricated.

    The basis follows compute_dominator_rating: the position comes
    from the explicit argument first, then the season dict's own
    "position" key when it carries one (WR/TE derive on the receiving
    basis from team_pass_yards / team_pass_tds; anything else on the
    scrimmage basis from the total-offense totals)."""
    if not isinstance(season, dict):
        return False
    if season.get("dominator_rating") is not None:
        return False
    dom = compute_dominator_rating(
        season.get("receiving_yards"), season.get("rush_yards"),
        season.get("receiving_tds"), season.get("rush_tds"),
        season.get("team_total_yards"), season.get("team_total_tds"),
        position=position or season.get("position"),
        team_pass_yards=season.get("team_pass_yards"),
        team_pass_tds=season.get("team_pass_tds"))
    if dom is None:
        return False
    season["dominator_rating"] = dom
    return True


def _build_cfbd_season(raw_stats: List[Dict], team_stats: Dict, season: int,
                       games: Optional[int], skip_sagarin: bool = False) -> Dict:
    """Fold CFBD stat rows for one player-season into a single normalized dict."""
    row: Dict[str, Any] = {
        "season": season, "games_played": games,
        "pass_yards": 0, "pass_tds": 0, "pass_attempts": 0,
        "completions": 0, "interceptions": 0,
        "rush_attempts": 0, "rush_yards": 0, "rush_tds": 0,
        "receptions": 0, "targets": None, "receiving_yards": 0, "receiving_tds": 0,
        "team": None, "conference": None,
    }
    # CFBD API uses abbreviated statType values (e.g., "YDS", "TD", "REC")
    # NOT full names like "passingYards" or "receivingYards"
    stat_map = {
        # Passing stats (category: "passing")
        "YDS": "pass_yards",
        "TD": "pass_tds",
        "ATT": "pass_attempts",
        "COMPLETIONS": "completions",
        "INT": "interceptions",
        # Rushing stats (category: "rushing")
        "CAR": "rush_attempts",
        # Receiving stats (category: "receiving")
        "REC": "receptions",
    }

    # Track stats by category to handle duplicate stat types (e.g., "YDS" exists for passing/rushing/receiving)
    for s in raw_stats:
        category = s.get("category", "").lower()
        stat_type = s.get("statType", "")  # CFBD uses "statType" (camelCase), not "stat_type"
        stat_value = _safe_int(s.get("stat")) or 0

        # Map stat_type to our field, considering category for ambiguous types
        if stat_type == "YDS":
            if category == "passing":
                row["pass_yards"] = (row.get("pass_yards") or 0) + stat_value
            elif category == "rushing":
                row["rush_yards"] = (row.get("rush_yards") or 0) + stat_value
            elif category == "receiving":
                row["receiving_yards"] = (row.get("receiving_yards") or 0) + stat_value
        elif stat_type == "TD":
            if category == "passing":
                row["pass_tds"] = (row.get("pass_tds") or 0) + stat_value
            elif category == "rushing":
                row["rush_tds"] = (row.get("rush_tds") or 0) + stat_value
            elif category == "receiving":
                row["receiving_tds"] = (row.get("receiving_tds") or 0) + stat_value
        elif stat_type in stat_map:
            row[stat_map[stat_type]] = (row.get(stat_map[stat_type]) or 0) + stat_value

        # Always capture team/conference from any record
        row["team"]       = row["team"]       or s.get("team")
        row["conference"] = row["conference"] or s.get("conference")

    team_name = row.get("team", "")
    ts = team_stats.get(team_name, {})

    rush_att = row["rush_attempts"] or 0
    rush_yds = row["rush_yards"]    or 0
    rec_yds  = row["receiving_yards"] or 0
    rec_tds  = row["receiving_tds"]   or 0
    rush_tds = row["rush_tds"]        or 0
    pass_att = row["pass_attempts"]   or 0
    pass_yds = row["pass_yards"]      or 0
    comp     = row["completions"]     or 0
    ints     = row["interceptions"]   or 0

    row["yds_per_carry"]     = round(rush_yds / rush_att, 2) if rush_att > 0 else None
    row["yds_per_reception"] = round(rec_yds / max(row["receptions"] or 1, 1), 2) if rec_yds > 0 else None
    row["yds_per_attempt"]   = round(pass_yds / pass_att, 2) if pass_att > 0 else None
    row["completion_pct"]    = round(comp / pass_att * 100, 1) if pass_att > 0 else None
    row["td_int_ratio"]      = round(row["pass_tds"] / max(ints, 1), 2) if row["pass_tds"] else None

    t_yds = (ts.get("netPassingYards", 0) or 0) + (ts.get("rushingYards", 0) or 0)
    t_tds = (ts.get("passingTDs", 0) or 0) + (ts.get("rushingTDs", 0) or 0)
    p_yds = rec_yds + rush_yds
    p_tds = rec_tds + rush_tds

    row["market_share_yards"] = round(p_yds / t_yds, 3) if t_yds > 0 else None
    row["market_share_tds"]   = round(p_tds / t_tds, 3) if t_tds > 0 else None
    row["team_total_yards"]   = _safe_int(t_yds)
    row["team_total_tds"]     = _safe_int(t_tds)
    row["team_pass_rate"]     = ts.get("pass_rate")
    row["team_pass_yards"]    = int(ts.get("netPassingYards") or 0)
    row["team_pass_tds"]      = int(ts.get("passingTDs") or 0)
    row["sagarin_team_rating"] = (None if skip_sagarin
                                  else _sagarin_get_team_rating(team_name, season))

    # The player's CFBD position rows decide the dominator basis
    # (v3.5): WR/TE price on receiving share of the passing totals,
    # everyone else on scrimmage share of total offense.
    _position = None
    for _r in raw_stats:
        if _r.get("position"):
            _position = str(_r.get("position")).upper()
            break
    row["dominator_rating"] = compute_dominator_rating(
        rec_yds, rush_yds, rec_tds, rush_tds, t_yds, t_tds,
        position=_position,
        team_pass_yards=row["team_pass_yards"],
        team_pass_tds=row["team_pass_tds"])
    return row


# ─────────────────────────────────────────────────────────────────────────────
# Incremental fetch state (games played + targets)
#
# rookie_prospect_source_data keys on player_id (e.g. ROOKIE_2027_jeremiah_smith);
# it has NO draft_class_year and NO name column, so every "already have data"
# check must key on the player_id prefix.  Which CFBD weeks have already been
# folded into the stored season totals is tracked in rookie_stat_fetched_weeks
# (kind = 'gp' or 'targets'; team is '' for GP, the team name for targets), so
# each run fetches only the next unprocessed week(s) and ADDS their counts to
# the stored totals.  Weeks are disjoint, so adding per-week counts can never
# double count, and a run's written totals are always stored + new, never a
# partial slice.
# ─────────────────────────────────────────────────────────────────────────────

_FETCHED_WEEKS_DDL = """
CREATE TABLE IF NOT EXISTS rookie_stat_fetched_weeks (
    kind TEXT NOT NULL,
    season INT NOT NULL,
    week INT NOT NULL,
    team TEXT NOT NULL DEFAULT '',
    fetched_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (kind, season, week, team)
)
"""

# Per-(season, team) accumulated team target totals: the denominator for
# target_share.  Targets themselves live on the player rows; the team total
# has to persist separately so incremental runs can add new weeks to it.
_TEAM_TARGETS_DDL = """
CREATE TABLE IF NOT EXISTS rookie_targets_team_totals (
    season INT NOT NULL,
    team TEXT NOT NULL,
    team_targets INT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (season, team)
)
"""


def _today() -> datetime.date:
    """Current date (isolated so tests can pin the season clock)."""
    return datetime.date.today()


def _estimated_current_week(today: datetime.date) -> int:
    """Rough CFB week number for `today` (week 1 starts ~Aug 25, capped at 17)."""
    season_start = datetime.date(today.year, 8, 25)
    if today < season_start:
        return 1
    return min((today - season_start).days // 7 + 1, 17)


def _candidate_weeks(year: int, today: datetime.date) -> List[int]:
    """
    Weeks that may legitimately be fetched for `year`:
    - Past seasons: weeks 1-17 (the season is final).
    - Current season: weeks 1..estimated current week.  Weeks that have not
      happened yet are NEVER candidates.
    """
    if year < today.year:
        return list(range(1, 18))
    if year > today.year:
        return []
    return list(range(1, _estimated_current_week(today) + 1))


def _player_id_prefix(draft_year: int) -> str:
    return f"ROOKIE_{draft_year}_"


def _name_key_from_player_id(player_id: str, draft_year: int) -> Optional[str]:
    """'ROOKIE_2027_jeremiah_smith' -> 'jeremiah smith' (inverse of _slug)."""
    prefix = _player_id_prefix(draft_year)
    if not player_id or not player_id.startswith(prefix):
        return None
    name = player_id[len(prefix):].replace("_", " ").strip().lower()
    return name or None


def _name_keyed_get(mapping: Dict[str, Any], name: Any) -> Optional[Any]:
    """Look a name up in a {name key: value} map under the raw key
    form first, then the normalize_name form.  Composed maps are keyed
    by raw roster spellings ("k.c. concepcion", "audric estimé") while
    stored-data maps are keyed by the _name_key_from_player_id
    inversion ("kc concepcion", "audric estime"); both sides of a join
    must try both forms or punctuation/diacritic names silently miss."""
    if not mapping or not name:
        return None
    raw = str(name).strip().lower()
    if raw in mapping:
        return mapping[raw]
    return mapping.get(normalize_name(raw))


def _stored_player_id_resolver(cur, draft_year: int,
                               season: int) -> Dict[str, str]:
    """
    {name key: actual stored player_id} for one season of the class,
    built from the stored source rows themselves.

    The composed target / zone / PBP maps are keyed by lowercase roster
    name, but stored player_ids are NOT that slug: they are built by
    _slug() - UPPERCASE, punctuation stripped (ROOKIE_2027_JEREMIAH_SMITH)
    - so a writer that constructs prefix + name_lower.replace(" ", "_")
    produces a lowercase id that matches no stored row, and the write
    silently lands nowhere (the live-class targets disease found by
    the December 2026 program: class 2026 ids are 189/189
    uppercase-suffixed, class 2027 81/143).  Resolve the real ids by
    inverting the stored ones through _name_key_from_player_id, the
    same inversion the readers use, and index each id under both its
    raw inverted key and its normalize_name form so roster spellings
    with punctuation or diacritics resolve too.  A key that two
    distinct stored ids claim is ambiguous and dropped: writing to a
    guessed id is worse than skipping the player.

    Apostrophe names need one more index form (the December 2026
    targets-sweep residuals): _slug() turns the apostrophe in
    "Que'Sean" into a word boundary (QUE_SEAN), so the inversion is
    "que sean brown", while normalize_name DELETES the apostrophe
    outright, so the roster form "que'sean brown" normalizes to
    "quesean brown" - a key the inversion never produces.  Index
    each id under every one-space-deleted variant of its keys too,
    so the collapsed form resolves; the ambiguity drop above keeps
    a variant two ids claim from resolving to either.
    """
    prefix = _player_id_prefix(draft_year)
    cur.execute("""
        SELECT player_id FROM rookie_prospect_source_data
        WHERE player_id LIKE %s AND season = %s
    """, (prefix + "%", int(season)))
    resolver: Dict[str, str] = {}
    ambiguous: Set[str] = set()
    for _row in cur.fetchall():
        pid = _row["player_id"]
        raw_key = _name_key_from_player_id(pid, draft_year)
        if not raw_key:
            continue
        keys = {raw_key, normalize_name(raw_key)}
        for base in list(keys):
            for i, ch in enumerate(base):
                if ch == " ":
                    keys.add(base[:i] + base[i + 1:])
        for key in keys:
            if not key:
                continue
            if key in resolver and resolver[key] != pid:
                ambiguous.add(key)
            else:
                resolver[key] = pid
    for key in ambiguous:
        resolver.pop(key, None)
    return resolver


def _resolve_player_id(resolver: Dict[str, str],
                       name: Any) -> Optional[str]:
    """A composed map's name key -> the stored player_id, or None
    when the name is not a stored prospect of the season (or its key
    is ambiguous).  See _stored_player_id_resolver."""
    return _name_keyed_get(resolver, name)


def _get_existing_games_played(draft_year: int, years: List[int]) -> Dict[str, Dict[int, int]]:
    """Get existing games_played from DB: {name_lower: {year: count}}"""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT player_id, season, games_played
                    FROM rookie_prospect_source_data
                    WHERE player_id LIKE %s AND season = ANY(%s)
                    AND games_played IS NOT NULL
                """, (_player_id_prefix(draft_year) + "%", years))
                result: Dict[str, Dict[int, int]] = {}
                for _row in cur.fetchall():
                    player_id, season, gp = _row["player_id"], _row["season"], _row["games_played"]
                    name = _name_key_from_player_id(player_id, draft_year)
                    if not name:
                        continue
                    gp_int = int(gp)
                    prev = result.setdefault(name, {}).get(season)
                    # Defensive: if two ids collapse to one name key, keep
                    # the larger stored total rather than an arbitrary one.
                    if prev is None or gp_int > prev:
                        result[name][season] = gp_int
                return result
    except Exception:
        return {}


def _get_existing_targets(draft_year: int, years: List[int]) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Stored targets from DB: {name_lower: {year: {"targets": int, "team": str}}}"""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT player_id, season, targets, team
                    FROM rookie_prospect_source_data
                    WHERE player_id LIKE %s AND season = ANY(%s)
                    AND targets IS NOT NULL
                """, (_player_id_prefix(draft_year) + "%", years))
                result: Dict[str, Dict[int, Dict[str, Any]]] = {}
                for _row in cur.fetchall():
                    player_id, season, targets, team = _row["player_id"], _row["season"], _row["targets"], _row["team"]
                    name = _name_key_from_player_id(player_id, draft_year)
                    if not name:
                        continue
                    t_int = int(targets)
                    prev = result.setdefault(name, {}).get(season)
                    if prev is None or t_int > prev["targets"]:
                        result[name][season] = {"targets": t_int, "team": team or ""}
                return result
    except Exception:
        return {}


def _get_team_targets_baselines(years: List[int]) -> Dict[Tuple[int, str], int]:
    """Accumulated team target totals: {(season, team): team_targets}."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(_TEAM_TARGETS_DDL)
                cur.execute("""
                    SELECT season, team, team_targets FROM rookie_targets_team_totals
                    WHERE season = ANY(%s)
                """, (years,))
                return {(int(_r["season"]), _r["team"]): int(_r["team_targets"]) for _r in cur.fetchall()}
    except Exception:
        return {}


def _record_team_targets(season: int, team: str, team_targets: int) -> None:
    """Persist the accumulated team target total for (season, team)."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(_TEAM_TARGETS_DDL)
                cur.execute("""
                    INSERT INTO rookie_targets_team_totals (season, team, team_targets)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (season, team) DO UPDATE
                    SET team_targets = EXCLUDED.team_targets, updated_at = NOW()
                """, (season, team, int(team_targets)))
    except Exception as exc:
        print(f"[targets] WARNING: could not record team total for {team} {season}: {exc}")


def _get_existing_receptions(draft_year: int, years: List[int]) -> Dict[str, Dict[int, int]]:
    """Stored receptions from DB: {name_lower: {year: receptions}}."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT player_id, season, receptions
                    FROM rookie_prospect_source_data
                    WHERE player_id LIKE %s AND season = ANY(%s)
                    AND receptions IS NOT NULL
                """, (_player_id_prefix(draft_year) + "%", years))
                result: Dict[str, Dict[int, int]] = {}
                for _row in cur.fetchall():
                    name = _name_key_from_player_id(_row["player_id"], draft_year)
                    if not name:
                        continue
                    rec_int = int(_row["receptions"])
                    prev = result.setdefault(name, {}).get(int(_row["season"]))
                    if prev is None or rec_int > prev:
                        result[name][int(_row["season"])] = rec_int
                return result
    except Exception:
        return {}


def detect_stranded_target_team_seasons(
    draft_year: int, season: int, teams: List[str],
) -> List[str]:
    """
    Team-seasons stranded by a killed targets run: the fetch persisted
    week marks and/or an accumulated team total (team_targets > 0), but
    the end-of-run player write never happened, so ZERO players have
    stored targets for that team-season.  A rerun trusting those marks
    would skip the weeks and undercount permanently, so these must be
    cleared and refetched.  Team-seasons with any stored player targets
    are never stranded, however partial they look.
    """
    stored = _get_existing_targets(draft_year, [season])
    teams_with_targets = {
        (entry.get("team") or "")
        for yrs in stored.values()
        for entry in [yrs.get(season)] if entry
    }
    tracked = _get_fetched_weeks("targets", [season]).get(season, {})
    baselines = _get_team_targets_baselines([season])
    stranded = []
    for team in teams:
        if team in teams_with_targets:
            continue
        has_marks = bool(tracked.get(team))
        has_total = baselines.get((season, team), 0) > 0
        if has_marks or has_total:
            stranded.append(team)
    return stranded


def clear_target_team_season_tracking(season: int, team: str) -> None:
    """Clear ONLY one team-season's targets tracking (marks + team total)."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    DELETE FROM rookie_stat_fetched_weeks
                    WHERE kind = 'targets' AND season = %s AND team = %s
                """, (int(season), team))
                cur.execute(_TEAM_TARGETS_DDL)
                cur.execute("""
                    DELETE FROM rookie_targets_team_totals
                    WHERE season = %s AND team = %s
                """, (int(season), team))
    except Exception as exc:
        print(f"[targets] WARNING: could not clear stranded tracking for "
              f"{team} {season}: {exc}")


def _write_player_targets(
    draft_year: int,
    season: int,
    totals_by_name: Dict[str, int],
    receptions_by_name: Optional[Dict[str, Dict[int, int]]] = None,
) -> Tuple[int, int]:
    """
    Write one team-season's composed player targets NOW (its own commit).

    Sanity guard: a composed total below the player's stored receptions
    is impossible (targets >= receptions by definition) and marks a bad
    parse/composition, so it is logged and skipped rather than written.

    Returns (rows_updated, rows_skipped_by_guard).
    """
    from dashboard_services.db import get_conn

    updated = 0
    skipped = 0
    with get_conn() as conn:
        with conn.cursor() as cur:
            resolver = _stored_player_id_resolver(cur, draft_year, season)
            for name_lower, targets in totals_by_name.items():
                if not name_lower or targets is None:
                    continue
                rec = ((_name_keyed_get(receptions_by_name or {}, name_lower)
                        or {}).get(season))
                if rec is not None and int(targets) < int(rec):
                    print(f"[targets] GUARD: skipping {name_lower} {season}: "
                          f"targets {targets} < receptions {rec}")
                    skipped += 1
                    continue
                player_id = _resolve_player_id(resolver, name_lower)
                if player_id is None:
                    continue
                cur.execute("""
                    UPDATE rookie_prospect_source_data
                    SET targets = %s
                    WHERE player_id = %s AND season = %s
                """, (int(targets), player_id, int(season)))
                updated += cur.rowcount or 0
        conn.commit()
    return updated, skipped


# ── Target zone storage (migrations 064 + 069) ────────────────────
# Zone splits compose per team-season from validated games exactly
# like target counts, and a composition REPLACES the player-season's
# rows (delete + insert), so a recomposition can never double-add.
# Coverage (validated games composed, classified of total derived
# targets) is stored alongside, counted at write time.
#
# Migration 069 adds the per-cell parity fields the Roles target map
# consumes: receptions, receiving touchdowns, 20+ yard catches and
# air yards per cell, plus the team-season air-yards totals (the
# air-yards-share denominator).  The parity columns are NULLABLE and
# stay NULL on rows composed before 069: NULL means "this composition
# predates the fields", never zero, and a composition that adopts a
# NULL-parity stored cell keeps the composed cell's parity fields
# NULL (unknown stays unknown) until a full recomposition fills them.

_TARGET_ZONES_DDL = (
    """
    CREATE TABLE IF NOT EXISTS rookie_prospect_target_zones (
        player_id   TEXT    NOT NULL,
        season      INTEGER NOT NULL,
        depth       TEXT    NOT NULL,
        direction   TEXT    NOT NULL,
        targets     INTEGER NOT NULL DEFAULT 0,
        yards       INTEGER NOT NULL DEFAULT 0,
        receptions  INTEGER,
        touchdowns  INTEGER,
        big_catches INTEGER,
        air_yards   INTEGER,
        PRIMARY KEY (player_id, season, depth, direction)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS rookie_prospect_target_zone_coverage (
        player_id          TEXT    NOT NULL,
        season             INTEGER NOT NULL,
        games_covered      INTEGER NOT NULL DEFAULT 0,
        classified_targets INTEGER NOT NULL DEFAULT 0,
        total_targets      INTEGER NOT NULL DEFAULT 0,
        updated_at         TIMESTAMPTZ DEFAULT NOW(),
        PRIMARY KEY (player_id, season)
    )
    """,
    """
    ALTER TABLE rookie_prospect_target_zones
        ADD COLUMN IF NOT EXISTS receptions INTEGER
    """,
    """
    ALTER TABLE rookie_prospect_target_zones
        ADD COLUMN IF NOT EXISTS touchdowns INTEGER
    """,
    """
    ALTER TABLE rookie_prospect_target_zones
        ADD COLUMN IF NOT EXISTS big_catches INTEGER
    """,
    """
    ALTER TABLE rookie_prospect_target_zones
        ADD COLUMN IF NOT EXISTS air_yards INTEGER
    """,
    """
    CREATE TABLE IF NOT EXISTS rookie_prospect_target_zone_team_totals (
        season    INT NOT NULL,
        team      TEXT NOT NULL,
        air_yards INT NOT NULL DEFAULT 0,
        updated_at TIMESTAMPTZ DEFAULT NOW(),
        PRIMARY KEY (season, team)
    )
    """,
)

# Zone cell fields in storage order: (targets, yards, receptions,
# touchdowns, big_catches, air_yards).  The first two are always
# known; the parity fields may be None (see the 069 note above).
_ZONE_CELL_FIELDS = ("targets", "yards", "receptions", "touchdowns",
                     "big_catches", "air_yards")


def _zone_cell6(value) -> Tuple:
    """Normalize a zone cell value to the 6-field form.  Short
    values (a pre-069 (targets, yards) pair) pad the parity fields
    with None - unknown, never a fabricated zero."""
    vals = list(value or ())
    vals += [None] * (6 - len(vals))
    out = [int(vals[0] or 0), int(vals[1] or 0)]
    out += [None if v is None else int(v) for v in vals[2:6]]
    return tuple(out)


def _ensure_target_zone_tables(cur) -> None:
    for stmt in _TARGET_ZONES_DDL:
        cur.execute(stmt)


def _get_existing_target_zones(
    draft_year: int, years: List[int],
) -> Dict[str, Dict[int, Dict[Tuple[str, str], Tuple]]]:
    """Stored zone splits: {name_lower: {season: {(depth, direction):
    (targets, yards, receptions, touchdowns, big_catches, air_yards)}}}
    with the parity fields None on pre-069 rows.  Empty when the
    tables do not exist yet."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                _ensure_target_zone_tables(cur)
                cur.execute("""
                    SELECT player_id, season, depth, direction, targets,
                           yards, receptions, touchdowns, big_catches,
                           air_yards
                    FROM rookie_prospect_target_zones
                    WHERE player_id LIKE %s AND season = ANY(%s)
                """, (_player_id_prefix(draft_year) + "%", years))
                result: Dict[str, Dict[int, Dict[Tuple[str, str], Tuple]]] = {}
                for _row in cur.fetchall():
                    name = _name_key_from_player_id(_row["player_id"], draft_year)
                    if not name:
                        continue
                    result.setdefault(name, {}).setdefault(
                        int(_row["season"]), {})[
                        (_row["depth"], _row["direction"])] = _zone_cell6((
                            _row["targets"], _row["yards"],
                            _row["receptions"], _row["touchdowns"],
                            _row["big_catches"], _row["air_yards"]))
                return result
    except Exception:
        return {}


def _get_team_zone_air_totals(years: List[int]) -> Dict[Tuple[int, str], int]:
    """Composed team-season air-yards totals (migration 069):
    {(season, team): air_yards} over every classified target in the
    team-season's validated games, roster-wide - the denominator
    for a player's air-yards share.  Only team-seasons a parity-era
    composition has recorded appear; absence means unknown."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                _ensure_target_zone_tables(cur)
                cur.execute("""
                    SELECT season, team, air_yards
                    FROM rookie_prospect_target_zone_team_totals
                    WHERE season = ANY(%s)
                """, (years,))
                return {(int(_r["season"]), _r["team"]): int(_r["air_yards"])
                        for _r in cur.fetchall()}
    except Exception:
        return {}


def _record_team_zone_air_totals(season: int, team: str,
                                 air_yards: int) -> None:
    """Persist the composed team-season air-yards total."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                _ensure_target_zone_tables(cur)
                cur.execute("""
                    INSERT INTO rookie_prospect_target_zone_team_totals
                        (season, team, air_yards)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (season, team) DO UPDATE
                    SET air_yards = EXCLUDED.air_yards, updated_at = NOW()
                """, (season, team, int(air_yards)))
    except Exception as exc:
        print(f"[targets-plays] WARNING: could not record team zone "
              f"air total for {team} {season}: {exc}")


def _get_existing_target_zone_coverage(
    draft_year: int, years: List[int],
) -> Dict[str, Dict[int, Dict[str, int]]]:
    """Stored zone coverage: {name_lower: {season: {"games_covered": n,
    "classified": n, "total": n}}}.  "team" is carried from the stored
    targets entry by callers that need it, not stored here."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                _ensure_target_zone_tables(cur)
                cur.execute("""
                    SELECT player_id, season, games_covered,
                           classified_targets, total_targets
                    FROM rookie_prospect_target_zone_coverage
                    WHERE player_id LIKE %s AND season = ANY(%s)
                """, (_player_id_prefix(draft_year) + "%", years))
                result: Dict[str, Dict[int, Dict[str, int]]] = {}
                for _row in cur.fetchall():
                    name = _name_key_from_player_id(_row["player_id"], draft_year)
                    if not name:
                        continue
                    result.setdefault(name, {})[int(_row["season"])] = {
                        "games_covered": int(_row["games_covered"]),
                        "classified": int(_row["classified_targets"]),
                        "total": int(_row["total_targets"]),
                    }
                return result
    except Exception:
        return {}


def _stored_zone_row_count(cur, table: str, player_id: str,
                           season: int) -> Optional[int]:
    """Rows already stored for one player-season in a zone table,
    or None when the count cannot be read.  Backs the writers'
    non-destructive guard: a recomposition built from a partial
    fetch (e.g. a CFBD quota wall) must never replace a fuller
    stored composition with a smaller one."""
    try:
        cur.execute(f"""
            SELECT COUNT(*) FROM {table}
            WHERE player_id = %s AND season = %s
        """, (player_id, int(season)))
        rows = cur.fetchall()
    except Exception:
        return None
    if not rows:
        return 0
    row = rows[0]
    if isinstance(row, dict):
        val = row.get("count", next(iter(row.values()), 0))
    else:
        val = row[0]
    try:
        return int(val or 0)
    except (TypeError, ValueError):
        return None


def _write_player_target_zones(
    draft_year: int,
    season: int,
    zones_by_name: Dict[str, Dict[Tuple[str, str], Tuple]],
    coverage_by_name: Dict[str, Dict[str, int]],
) -> int:
    """
    Write one team-season's composed zone splits NOW (its own commit).

    REPLACE semantics per player-season: the player's existing zone
    rows for the season are deleted and the composed cells inserted,
    so a recomposition never double-adds - with one guard: when the
    new composition has FEWER zone rows than what is already stored
    for that player-season (or the stored count cannot be read),
    the player is skipped and reported instead of shrunk.  A partial
    fold (quota wall, outage) therefore cannot overwrite fuller
    stored rows.  Only players with a stored
    source row for the season are written (a roster name that is not
    a prospect of this class has nowhere to land).  Coverage is
    upserted from the same composition.  Cell values are the 6-field
    form (targets, yards, receptions, touchdowns, big_catches,
    air_yards); a short or None-parity value writes NULL parity
    fields (pre-069 semantics: unknown, never zero).  Returns
    players written.
    """
    from dashboard_services.db import get_conn

    names = set(zones_by_name or {}) | set(coverage_by_name or {})
    if not names:
        return 0
    written = 0
    skipped: List[str] = []
    with get_conn() as conn:
        with conn.cursor() as cur:
            _ensure_target_zone_tables(cur)
            resolver = _stored_player_id_resolver(cur, draft_year, season)
            for name_lower in sorted(names):
                if not name_lower:
                    continue
                player_id = _resolve_player_id(resolver, name_lower)
                if player_id is None:
                    continue
                new_cells = [
                    (key, _zone_cell6(cell))
                    for key, cell in sorted(
                        (zones_by_name.get(name_lower) or {}).items())
                    if _zone_cell6(cell)[0] > 0
                ]
                existing = _stored_zone_row_count(
                    cur, "rookie_prospect_target_zones",
                    player_id, season)
                if existing is None or len(new_cells) < existing:
                    # Non-destructive guard: never shrink a stored
                    # composition (see docstring).
                    skipped.append(
                        f"{name_lower} (new {len(new_cells)} rows vs "
                        f"stored {existing})")
                    continue
                cur.execute("""
                    DELETE FROM rookie_prospect_target_zones
                    WHERE player_id = %s AND season = %s
                """, (player_id, int(season)))
                for (depth, direction), (t, y, rec, td, big, air) \
                        in new_cells:
                    cur.execute("""
                        INSERT INTO rookie_prospect_target_zones
                            (player_id, season, depth, direction, targets,
                             yards, receptions, touchdowns, big_catches,
                             air_yards)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """, (player_id, int(season), depth, direction,
                          t, y, rec, td, big, air))
                cov = (coverage_by_name or {}).get(name_lower)
                if cov is not None:
                    cur.execute("""
                        INSERT INTO rookie_prospect_target_zone_coverage
                            (player_id, season, games_covered,
                             classified_targets, total_targets)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (player_id, season) DO UPDATE
                        SET games_covered = EXCLUDED.games_covered,
                            classified_targets = EXCLUDED.classified_targets,
                            total_targets = EXCLUDED.total_targets,
                            updated_at = NOW()
                    """, (player_id, int(season),
                          int(cov.get("games_covered", 0)),
                          int(cov.get("classified", 0)),
                          int(cov.get("total", 0))))
                written += 1
        conn.commit()
    if skipped:
        print(f"[targets-plays] WARNING: non-destructive guard "
              f"skipped {len(skipped)} player-season(s) in class "
              f"{draft_year} season {season} (new composition smaller "
              f"than stored): {'; '.join(skipped[:10])}")
    return written


# ── Rush zones (the run map) ───────────────────────────────────────
# The rush-direction analogue of the target zones above: per
# player-season, carries and yards split by rush direction
# (left / middle / right - "middle" is the interior bucket), folded
# ONLY from games whose derived rushing reconciles with the
# box-score rushing CAR/YDS exactly (the rush validation in
# fetch_cfbd_targets_from_plays, the analogue of the REC gate for
# targets).  The reconciliation speaks the box's NCAA accounting:
# sacks fold back onto the sacked player's line and kneel-downs
# onto the box's TEAM line, both derived from the plays themselves
# (see _SACK_JERSEY_RE); every player's own carries and yards
# still match exactly, and a game that cannot be reconciled
# exactly contributes nothing.  Coverage (validated games composed, classified of
# total derived carries) is stored alongside, counted at write
# time, with the same honesty rules: a carry with no direction word
# in its play text is unclassified, never placed.

_RUSH_ZONES_DDL = (
    """
    CREATE TABLE IF NOT EXISTS rookie_prospect_rush_zones (
        player_id   TEXT    NOT NULL,
        season      INTEGER NOT NULL,
        direction   TEXT    NOT NULL,
        carries     INTEGER NOT NULL DEFAULT 0,
        yards       INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (player_id, season, direction)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS rookie_prospect_rush_zone_coverage (
        player_id         TEXT    NOT NULL,
        season            INTEGER NOT NULL,
        games_covered     INTEGER NOT NULL DEFAULT 0,
        classified_carries INTEGER NOT NULL DEFAULT 0,
        total_carries     INTEGER NOT NULL DEFAULT 0,
        updated_at        TIMESTAMPTZ DEFAULT NOW(),
        PRIMARY KEY (player_id, season)
    )
    """,
)


def _ensure_rush_zone_tables(cur) -> None:
    for stmt in _RUSH_ZONES_DDL:
        cur.execute(stmt)


def _get_existing_rush_zones(
    draft_year: int, years: List[int],
) -> Dict[str, Dict[int, Dict[str, Tuple[int, int]]]]:
    """Stored rush splits: {name_lower: {season: {direction:
    (carries, yards)}}}.  Empty when the tables do not exist yet."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                _ensure_rush_zone_tables(cur)
                cur.execute("""
                    SELECT player_id, season, direction, carries, yards
                    FROM rookie_prospect_rush_zones
                    WHERE player_id LIKE %s AND season = ANY(%s)
                """, (_player_id_prefix(draft_year) + "%", years))
                result: Dict[str, Dict[int, Dict[str, Tuple[int, int]]]] = {}
                for _row in cur.fetchall():
                    name = _name_key_from_player_id(_row["player_id"], draft_year)
                    if not name:
                        continue
                    result.setdefault(name, {}).setdefault(
                        int(_row["season"]), {})[_row["direction"]] = (
                            int(_row["carries"] or 0),
                            int(_row["yards"] or 0))
                return result
    except Exception:
        return {}


def _get_existing_rush_zone_coverage(
    draft_year: int, years: List[int],
) -> Dict[str, Dict[int, Dict[str, int]]]:
    """Stored rush coverage: {name_lower: {season: {"games_covered": n,
    "classified": n, "total": n}}}.  Mirrors the target-zone coverage
    reader."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                _ensure_rush_zone_tables(cur)
                cur.execute("""
                    SELECT player_id, season, games_covered,
                           classified_carries, total_carries
                    FROM rookie_prospect_rush_zone_coverage
                    WHERE player_id LIKE %s AND season = ANY(%s)
                """, (_player_id_prefix(draft_year) + "%", years))
                result: Dict[str, Dict[int, Dict[str, int]]] = {}
                for _row in cur.fetchall():
                    name = _name_key_from_player_id(_row["player_id"], draft_year)
                    if not name:
                        continue
                    result.setdefault(name, {})[int(_row["season"])] = {
                        "games_covered": int(_row["games_covered"]),
                        "classified": int(_row["classified_carries"]),
                        "total": int(_row["total_carries"]),
                    }
                return result
    except Exception:
        return {}


def _write_player_rush_zones(
    draft_year: int,
    season: int,
    zones_by_name: Dict[str, Dict[str, Tuple[int, int]]],
    coverage_by_name: Dict[str, Dict[str, int]],
) -> int:
    """
    Write one team-season's composed rush splits NOW (its own commit).

    REPLACE semantics per player-season, exactly like the target-zone
    writer: the player's existing rush rows for the season are
    deleted and the composed cells inserted, so a recomposition
    never double-adds - with the same non-destructive guard: when
    the new composition has FEWER rush rows than what is already
    stored for that player-season (or the stored count cannot be
    read), the player is skipped and reported instead of shrunk.
    Only players with a stored source row for
    the season are written.  Coverage is upserted from the same
    composition.  Returns players written.
    """
    from dashboard_services.db import get_conn

    names = set(zones_by_name or {}) | set(coverage_by_name or {})
    if not names:
        return 0
    written = 0
    skipped: List[str] = []
    with get_conn() as conn:
        with conn.cursor() as cur:
            _ensure_rush_zone_tables(cur)
            resolver = _stored_player_id_resolver(cur, draft_year, season)
            for name_lower in sorted(names):
                if not name_lower:
                    continue
                player_id = _resolve_player_id(resolver, name_lower)
                if player_id is None:
                    continue
                new_cells = [
                    (direction, int(cell[0] or 0), int(cell[1] or 0))
                    for direction, cell in sorted(
                        (zones_by_name.get(name_lower) or {}).items())
                    if int(cell[0] or 0) > 0
                ]
                existing = _stored_zone_row_count(
                    cur, "rookie_prospect_rush_zones",
                    player_id, season)
                if existing is None or len(new_cells) < existing:
                    # Non-destructive guard: never shrink a stored
                    # composition (see docstring).
                    skipped.append(
                        f"{name_lower} (new {len(new_cells)} rows vs "
                        f"stored {existing})")
                    continue
                cur.execute("""
                    DELETE FROM rookie_prospect_rush_zones
                    WHERE player_id = %s AND season = %s
                """, (player_id, int(season)))
                for direction, carries, yards in new_cells:
                    cur.execute("""
                        INSERT INTO rookie_prospect_rush_zones
                            (player_id, season, direction, carries, yards)
                        VALUES (%s, %s, %s, %s, %s)
                    """, (player_id, int(season), direction,
                          carries, yards))
                cov = (coverage_by_name or {}).get(name_lower)
                if cov is not None:
                    cur.execute("""
                        INSERT INTO rookie_prospect_rush_zone_coverage
                            (player_id, season, games_covered,
                             classified_carries, total_carries)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (player_id, season) DO UPDATE
                        SET games_covered = EXCLUDED.games_covered,
                            classified_carries = EXCLUDED.classified_carries,
                            total_carries = EXCLUDED.total_carries,
                            updated_at = NOW()
                    """, (player_id, int(season),
                          int(cov.get("games_covered", 0)),
                          int(cov.get("classified", 0)),
                          int(cov.get("total", 0))))
                written += 1
        conn.commit()
    if skipped:
        print(f"[rush-zones] WARNING: non-destructive guard skipped "
              f"{len(skipped)} player-season(s) in class {draft_year} "
              f"season {season} (new composition smaller than "
              f"stored): {'; '.join(skipped[:10])}")
    return written


# ── Play-by-play derived metrics (migration 065) ───────────────────
# Per player-season aggregates derived from the SAME validated games
# as the target counts and zone splits (see _derive_game_targets and
# fetch_cfbd_targets_from_plays): red-zone / goal-line usage with
# team denominators, third-down usage, the air-yards vs YAC split,
# game-script splits, and chunk dependency.  Display only - nothing
# here ever feeds a prospect score.
_PBP_DERIVED_DDL = (
    """
    CREATE TABLE IF NOT EXISTS rookie_prospect_pbp_derived (
        player_id          TEXT    NOT NULL,
        season             INTEGER NOT NULL,
        team               TEXT,
        games_covered      INTEGER NOT NULL DEFAULT 0,
        plays_targets      INTEGER NOT NULL DEFAULT 0,
        plays_carries      INTEGER NOT NULL DEFAULT 0,
        tgt_rz             INTEGER NOT NULL DEFAULT 0,
        team_tgt_rz        INTEGER NOT NULL DEFAULT 0,
        car_rz             INTEGER NOT NULL DEFAULT 0,
        team_car_rz        INTEGER NOT NULL DEFAULT 0,
        car_inside5        INTEGER NOT NULL DEFAULT 0,
        tgt_3rd            INTEGER NOT NULL DEFAULT 0,
        team_tgt_3rd       INTEGER NOT NULL DEFAULT 0,
        car_3rd            INTEGER NOT NULL DEFAULT 0,
        team_car_3rd       INTEGER NOT NULL DEFAULT 0,
        air_classified     INTEGER NOT NULL DEFAULT 0,
        air_excluded       INTEGER NOT NULL DEFAULT 0,
        air_yards          INTEGER NOT NULL DEFAULT 0,
        air_rec_yards      INTEGER NOT NULL DEFAULT 0,
        tgt_lead           INTEGER NOT NULL DEFAULT 0,
        tgt_trail          INTEGER NOT NULL DEFAULT 0,
        tgt_tied           INTEGER NOT NULL DEFAULT 0,
        tgt_script_missing INTEGER NOT NULL DEFAULT 0,
        tgt_yds_lead       INTEGER NOT NULL DEFAULT 0,
        tgt_yds_trail      INTEGER NOT NULL DEFAULT 0,
        car_lead           INTEGER NOT NULL DEFAULT 0,
        car_trail          INTEGER NOT NULL DEFAULT 0,
        car_tied           INTEGER NOT NULL DEFAULT 0,
        car_script_missing INTEGER NOT NULL DEFAULT 0,
        car_yds_lead       INTEGER NOT NULL DEFAULT 0,
        car_yds_trail      INTEGER NOT NULL DEFAULT 0,
        rec_yds_total      INTEGER NOT NULL DEFAULT 0,
        rec_top3           JSONB   NOT NULL DEFAULT '[]'::jsonb,
        rush_yds_total     INTEGER NOT NULL DEFAULT 0,
        rush_top3          JSONB   NOT NULL DEFAULT '[]'::jsonb,
        updated_at         TIMESTAMPTZ DEFAULT NOW(),
        PRIMARY KEY (player_id, season)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS rookie_prospect_pbp_game_logs (
        player_id   TEXT    NOT NULL,
        season      INTEGER NOT NULL,
        games       JSONB   NOT NULL DEFAULT '[]'::jsonb,
        updated_at  TIMESTAMPTZ DEFAULT NOW(),
        PRIMARY KEY (player_id, season)
    )
    """,
)

# Integer counters on rookie_prospect_pbp_derived, in column order.
# rec_top3 / rush_top3 ride alongside as JSON lists (see below).
_PBP_COUNTER_KEYS = (
    "games_covered", "plays_targets", "plays_carries",
    "tgt_rz", "team_tgt_rz", "car_rz", "team_car_rz", "car_inside5",
    "tgt_3rd", "team_tgt_3rd", "car_3rd", "team_car_3rd",
    "air_classified", "air_excluded", "air_yards", "air_rec_yards",
    "tgt_lead", "tgt_trail", "tgt_tied", "tgt_script_missing",
    "tgt_yds_lead", "tgt_yds_trail",
    "car_lead", "car_trail", "car_tied", "car_script_missing",
    "car_yds_lead", "car_yds_trail",
    "rec_yds_total", "rush_yds_total",
)


def _ensure_pbp_derived_tables(cur) -> None:
    for stmt in _PBP_DERIVED_DDL:
        cur.execute(stmt)


def _top3_merge(*lists) -> List[int]:
    """The 3 largest values across any number of top-3 lists (exact:
    the season top 3 is always the top 3 of the merged game top-3s)."""
    merged: List[int] = []
    for lst in lists:
        merged.extend(int(v) for v in (lst or []))
    return sorted(merged, reverse=True)[:3]


def _get_existing_pbp_derived(
    draft_year: int, years: List[int],
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Stored PBP aggregates: {name_lower: {season: row}} where row
    carries every counter plus "team", "rec_top3", "rush_top3".
    Empty when the table does not exist yet."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                _ensure_pbp_derived_tables(cur)
                cur.execute("""
                    SELECT * FROM rookie_prospect_pbp_derived
                    WHERE player_id LIKE %s AND season = ANY(%s)
                """, (_player_id_prefix(draft_year) + "%", years))
                result: Dict[str, Dict[int, Dict[str, Any]]] = {}
                for _row in cur.fetchall():
                    name = _name_key_from_player_id(_row["player_id"],
                                                    draft_year)
                    if not name:
                        continue
                    row: Dict[str, Any] = {
                        k: int(_row[k] or 0) for k in _PBP_COUNTER_KEYS}
                    row["team"] = _row.get("team")
                    for key in ("rec_top3", "rush_top3"):
                        raw = _row.get(key)
                        if isinstance(raw, str):
                            try:
                                raw = json.loads(raw)
                            except Exception:
                                raw = []
                        row[key] = [int(v) for v in (raw or [])]
                    result.setdefault(name, {})[int(_row["season"])] = row
                return result
    except Exception:
        return {}


def _write_player_pbp_derived(
    draft_year: int,
    season: int,
    rows_by_name: Dict[str, Dict[str, Any]],
) -> int:
    """
    Write one team-season's composed PBP aggregates NOW (own commit).

    REPLACE semantics per player-season, exactly like the zone
    writer: the player's existing row for the season is deleted and
    the composed row inserted, so a recomposition never double-adds -
    with the same non-destructive guard, keyed on games_covered
    (the one-row-per-player-season analogue of the zone row count):
    a composition covering FEWER games than the stored row is
    skipped and reported instead of replacing it.  Only players
    with a stored source row for the season are written.
    Returns players written.
    """
    from dashboard_services.db import get_conn

    if not rows_by_name:
        return 0
    written = 0
    skipped: List[str] = []
    cols = ", ".join(_PBP_COUNTER_KEYS)
    placeholders = ", ".join(["%s"] * (len(_PBP_COUNTER_KEYS) + 5))
    with get_conn() as conn:
        with conn.cursor() as cur:
            _ensure_pbp_derived_tables(cur)
            resolver = _stored_player_id_resolver(cur, draft_year, season)
            for name_lower in sorted(rows_by_name):
                if not name_lower:
                    continue
                player_id = _resolve_player_id(resolver, name_lower)
                if player_id is None:
                    continue
                row = rows_by_name[name_lower] or {}
                try:
                    cur.execute("""
                        SELECT games_covered
                        FROM rookie_prospect_pbp_derived
                        WHERE player_id = %s AND season = %s
                    """, (player_id, int(season)))
                    _stored_rows = cur.fetchall()
                except Exception:
                    _stored_rows = None
                if _stored_rows is None:
                    skipped.append(f"{name_lower} (stored coverage "
                                   f"unreadable)")
                    continue
                if _stored_rows:
                    _sr = _stored_rows[0]
                    _stored_gc = int((_sr.get("games_covered", 0)
                                       if isinstance(_sr, dict)
                                       else _sr[0]) or 0)
                    if int(row.get("games_covered") or 0) < _stored_gc:
                        skipped.append(
                            f"{name_lower} (new "
                            f"{int(row.get('games_covered') or 0)} games "
                            f"vs stored {_stored_gc})")
                        continue
                cur.execute("""
                    DELETE FROM rookie_prospect_pbp_derived
                    WHERE player_id = %s AND season = %s
                """, (player_id, int(season)))
                cur.execute(f"""
                    INSERT INTO rookie_prospect_pbp_derived
                        (player_id, season, team, {cols},
                         rec_top3, rush_top3)
                    VALUES ({placeholders})
                """, (player_id, int(season), row.get("team"),
                      *[int(row.get(k) or 0) for k in _PBP_COUNTER_KEYS],
                      json.dumps(_top3_merge(row.get("rec_top3"))),
                      json.dumps(_top3_merge(row.get("rush_top3")))))
                written += 1
        conn.commit()
    if skipped:
        print(f"[pbp-derived] WARNING: non-destructive guard skipped "
              f"{len(skipped)} player-season(s) in class {draft_year} "
              f"season {season} (new composition covers fewer games "
              f"than stored): {'; '.join(skipped[:10])}")
    return written


def _get_existing_game_logs(
    draft_year: int, years: List[int],
) -> Dict[str, Dict[int, List[Dict[str, Any]]]]:
    """Stored game logs: {name_lower: {season: [line, ...]}}.
    Empty when the table does not exist yet."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                _ensure_pbp_derived_tables(cur)
                cur.execute("""
                    SELECT player_id, season, games
                    FROM rookie_prospect_pbp_game_logs
                    WHERE player_id LIKE %s AND season = ANY(%s)
                """, (_player_id_prefix(draft_year) + "%", years))
                result: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
                for _row in cur.fetchall():
                    name = _name_key_from_player_id(_row["player_id"],
                                                    draft_year)
                    if not name:
                        continue
                    games = _row.get("games")
                    if isinstance(games, str):
                        try:
                            games = json.loads(games)
                        except Exception:
                            games = []
                    result.setdefault(name, {})[int(_row["season"])] = (
                        games or [])
                return result
    except Exception:
        return {}


def _write_player_game_logs(
    draft_year: int,
    season: int,
    logs_by_name: Dict[str, List[Dict[str, Any]]],
) -> int:
    """
    Merge one season's derived game lines into the stored logs.

    Lines are keyed by game id: a re-derived game REPLACES its stored
    line, a new game appends, so the write is idempotent and never
    double-counts a game.  Only players with a stored source row for
    the season are written.  Returns players written.
    """
    from dashboard_services.db import get_conn

    if not logs_by_name:
        return 0
    existing = _get_existing_game_logs(draft_year, [int(season)])
    written = 0
    with get_conn() as conn:
        with conn.cursor() as cur:
            _ensure_pbp_derived_tables(cur)
            resolver = _stored_player_id_resolver(cur, draft_year, season)
            for name_lower in sorted(logs_by_name):
                if not name_lower:
                    continue
                player_id = _resolve_player_id(resolver, name_lower)
                if player_id is None:
                    continue
                # Stored logs are keyed by the stored id's own inverted
                # name; the composed map may spell it differently.
                stored_key = _name_key_from_player_id(player_id, draft_year)
                existing_for = _name_keyed_get(existing, name_lower)
                if existing_for is None and stored_key:
                    existing_for = existing.get(stored_key)
                merged: Dict[Any, Dict[str, Any]] = {}
                for line in ((existing_for or {}).get(int(season))
                             or []):
                    if line.get("g") is not None:
                        merged[line["g"]] = line
                for line in logs_by_name[name_lower] or []:
                    if line.get("g") is not None:
                        old = merged.get(line["g"])
                        if (old is not None and "targets" in old
                                and "targets" not in line):
                            # Targets are a play-by-play-owned field
                            # merged in separately; a box re-derivation
                            # replaces the box fields only and must
                            # never wipe a merged target count.
                            line = {**line, "targets": old["targets"]}
                        merged[line["g"]] = line
                games = [merged[k] for k in sorted(merged, key=str)]
                cur.execute("""
                    INSERT INTO rookie_prospect_pbp_game_logs
                        (player_id, season, games)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (player_id, season) DO UPDATE
                    SET games = EXCLUDED.games, updated_at = NOW()
                """, (player_id, int(season), json.dumps(games)))
                written += 1
        conn.commit()
    return written


def _get_fetched_weeks(kind: str, years: List[int]) -> Dict[int, Dict[str, Set[int]]]:
    """Weeks already folded into stored totals: {season: {team: {week, ...}}}."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(_FETCHED_WEEKS_DDL)
                cur.execute("""
                    SELECT season, team, week FROM rookie_stat_fetched_weeks
                    WHERE kind = %s AND season = ANY(%s)
                """, (kind, years))
                result: Dict[int, Dict[str, Set[int]]] = {}
                for _row in cur.fetchall():
                    season, team, week = _row["season"], _row["team"], _row["week"]
                    result.setdefault(int(season), {}).setdefault(team or "", set()).add(int(week))
                return result
    except Exception:
        return {}


def _mark_weeks_fetched(kind: str, season: int, team: str, weeks: List[int]) -> None:
    """Record weeks as processed so later runs never request them again."""
    if not weeks:
        return
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(_FETCHED_WEEKS_DDL)
                for week in weeks:
                    cur.execute("""
                        INSERT INTO rookie_stat_fetched_weeks (kind, season, week, team)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (kind, season, week, team) DO NOTHING
                    """, (kind, season, int(week), team or ""))
    except Exception as exc:
        print(f"[ingestion] WARNING: could not record fetched {kind} weeks for {season}: {exc}")


def _fetch_games_played_stateless(years: List[int],
                                  today: datetime.date) -> Dict[str, Dict[int, int]]:
    """
    Stateless GP counts: fetch every candidate week for `years` live
    and count distinct game ids per player per season. No DB reads,
    no week marks, no stored totals - the caller owns the result and
    nothing persists. Used by the v4 derive / gate backtest, whose
    population is historical drafted classes: the tracked path's
    stored totals are keyed to the live pipeline's current-class
    rows, so for historical players the tracker can only ever report
    "already fetched" over an empty store (the derive v1.3 failure:
    weeks marked by a run whose in-memory totals died with it).
    Counting mirrors the tracked path exactly (same payload walk,
    same distinct-game-id semantics, same 3-empty-week early stop
    on finished seasons, same light sleep between week calls).
    """
    result: Dict[str, Dict[int, int]] = {}   # name_lower → {yr: count}
    for yr in years:
        player_games: Dict[str, set] = {}   # name_lower → set of game_ids
        empty_streak = 0
        for week in _candidate_weeks(yr, today):
            try:
                data = _cfbd_get(
                    "/games/players",
                    {"year": yr, "week": week, "seasonType": "both"},
                    retries=2,
                )
            except Exception as exc:
                print(f"[cfbd_gp] Week {week} error: {exc}")
                continue

            if data is None:
                # API failure (after retries): counts for this week
                # stay missing; nothing is recorded anywhere.
                print(f"[cfbd_gp] {yr} week {week}: fetch failed (stateless)")
                continue

            if not data:
                empty_streak += 1
                if empty_streak >= 3 and yr < today.year:
                    # 3 consecutive empty weeks on a finished season =
                    # the season has ended; stop early, as tracked.
                    break
                continue

            empty_streak = 0
            for game_obj in data:
                game_id = game_obj.get("id")
                if not game_id:
                    continue
                for team in (game_obj.get("teams") or []):
                    for category in (team.get("categories") or []):
                        for stat_type in (category.get("types") or []):
                            for athlete in (stat_type.get("athletes") or []):
                                a_name = (athlete.get("name") or "").lower().strip()
                                if a_name:
                                    player_games.setdefault(a_name, set()).add(game_id)

            time.sleep(0.2)   # light rate-limiting between week calls

        for player_name, game_ids in player_games.items():
            if game_ids:
                result.setdefault(player_name, {})[yr] = len(game_ids)
    return result


def fetch_cfbd_games_played(draft_year: int,
                            stateless: bool = False) -> Dict[str, Dict[int, int]]:
    """
    Fetch exact games played per player per season via CFBD /games/players.

    Week-incremental and idempotent: rookie_stat_fetched_weeks records which
    (season, week) pairs have already been folded into the stored totals, so a
    run fetches only the next unprocessed week(s) and ADDS their unique game
    counts to the stored season totals.  Weeks are disjoint (a game belongs to
    exactly one week), so adding can never double count.  The returned map
    always carries full season totals (stored + newly fetched), never just
    the new weeks' counts.

    Weeks that have not happened yet are never requested: current-season
    candidates stop at the estimated current week, and a candidate week whose
    fetch comes back empty at that boundary is left unmarked so it is retried
    on the next run once games exist.  When in doubt, a week is NOT marked.

    stateless=True bypasses the tracker entirely (see
    _fetch_games_played_stateless): every candidate week is fetched
    live, counts are returned in memory only, and NO week is marked
    and NO stored total is read. The derive / backtest path needs
    this: its totals are never persisted, so the tracked path's
    marks would claim weeks whose counts no longer exist anywhere.

    Returns:
        {player_name_lower: {year: games_played_total}}
    """
    if not CFBD_KEY:
        print("[cfbd_gp] No CFBD_API_KEY - skipping games-played lookup")
        return {}

    years  = [draft_year - 1, draft_year - 2, draft_year - 3]
    result: Dict[str, Dict[int, int]] = {}   # name_lower → {yr: total count}
    today  = _today()

    if stateless:
        return _fetch_games_played_stateless(years, today)

    # Stored season totals + which weeks produced them.
    db_games = _get_existing_games_played(draft_year, years)
    tracked  = _get_fetched_weeks("gp", years)

    for yr in years:
        candidates = _candidate_weeks(yr, today)
        done: Set[int] = set(tracked.get(yr, {}).get("", set()))
        has_db_data = any(yr in counts for counts in db_games.values())

        # Legacy bootstrap: stored totals exist but no week tracking (they
        # came from the old full-fetch code or a backfill, so they are
        # complete for every candidate week).  Adopt the candidate weeks as
        # fetched so the first incremental run does not re-fetch a whole
        # season that is already in the DB.
        if not done and has_db_data and candidates:
            _mark_weeks_fetched("gp", yr, "", candidates)
            done = set(candidates)
            print(f"[cfbd_gp] {yr}: adopted existing GP totals; "
                  f"weeks {candidates[0]}-{candidates[-1]} marked fetched (bootstrap)")

        # Seed with stored totals; newly fetched weeks add on top below.
        for name_lower, yr_counts in db_games.items():
            if yr in yr_counts:
                result.setdefault(name_lower, {})[yr] = yr_counts[yr]

        weeks_to_fetch = [w for w in candidates if w not in done]
        if not weeks_to_fetch:
            print(f"[cfbd_gp] Skipping {yr} - all candidate weeks already fetched")
            continue

        player_games: Dict[str, set] = {}   # name_lower → set of game_ids
        fetched_ok: List[int] = []
        empty_streak = 0

        for week in weeks_to_fetch:
            try:
                data = _cfbd_get(
                    "/games/players",
                    {"year": yr, "week": week, "seasonType": "both"},
                    retries=2,
                )
            except Exception as exc:
                print(f"[cfbd_gp] Week {week} error: {exc}")
                continue

            if data is None:
                # API failure (after retries): leave the week unmarked so it
                # is retried next run; never mistake a failure for "no games".
                print(f"[cfbd_gp] {yr} week {week}: fetch failed, will retry next run")
                continue

            if not data:
                empty_streak += 1
                # An empty week may be recorded as processed ONLY when it is
                # safely in the past: any week of a finished season, or a week
                # strictly before the estimated current week (a season-data
                # quirk).  An empty week at the current boundary most likely
                # has not been played yet, so leave it unmarked.
                if yr < today.year or week < _estimated_current_week(today):
                    fetched_ok.append(week)
                if empty_streak >= 3:
                    # 3 consecutive empty weeks = season has ended; stop early
                    if yr < today.year:
                        # Finished season: the remaining weeks are final too.
                        fetched_ok.extend(w for w in weeks_to_fetch if w > week)
                    break
                continue

            empty_streak = 0
            fetched_ok.append(week)

            # Each element in `data` is one game.  Structure:
            # { "id": <game_id>, "teams": [ { "categories": [
            #     { "name": "receiving", "types": [
            #         { "athletes": [ { "name": "Travis Hunter", ... } ] }
            #     ]}
            # ]}]}
            for game_obj in data:
                game_id = game_obj.get("id")
                if not game_id:
                    continue
                for team in (game_obj.get("teams") or []):
                    for category in (team.get("categories") or []):
                        for stat_type in (category.get("types") or []):
                            for athlete in (stat_type.get("athletes") or []):
                                a_name = (athlete.get("name") or "").lower().strip()
                                if a_name:
                                    player_games.setdefault(a_name, set()).add(game_id)

            time.sleep(0.2)   # light rate-limiting between week calls

        if fetched_ok:
            _mark_weeks_fetched("gp", yr, "", fetched_ok)

        # Accumulate: stored total + unique games from the newly fetched
        # weeks (disjoint from the weeks behind the stored total).
        for player_name, game_ids in player_games.items():
            base = db_games.get(player_name, {}).get(yr, 0)
            result.setdefault(player_name, {})[yr] = base + len(game_ids)

    return result



# Name mapping: {cfbd_name: desired_display_name}
CFBD_NAME_MAPPINGS = {
    "kevin concepcion": "K.C. Concepcion",
    # Alabama WR, ONE player under two names: he changed his last
    # name to Coleman-Williams; CFBD still files his stats as
    # "Ryan Williams" while seeds/listings use the new name. Stats
    # under either spelling are his. Do NOT split these into two
    # players (a 2026-11-20 change did exactly that on the false
    # inference that no CFBD "Coleman-Williams" rows meant a second
    # person; it was reverted the same day).
    "ryan williams": "Ryan Coleman-Williams",
    # Diminutive / legal-name variants verified against the stored
    # CFBD payloads (matcher-repair scope, 2026-11-29): CFBD files
    # these players under a different name form than every prospect
    # listing, so without an alias their seasons die at the name join.
    "mitch trubisky": "Mitchell Trubisky",
    "nathaniel dell": "Tank Dell",
    "chatarius atwell": "Tutu Atwell",
    # Name-variant failures found by the December 2026 matcher
    # backfill: CFBD carries these players ONLY under these spellings
    # (a misspelling, a legal middle name, a birth name), so without
    # an alias their seasons die at the name join exactly like the
    # diminutives above.
    "isaih pacheco": "Isiah Pacheco",
    "skylar john thompson": "Skylar Thompson",
    "mar'keise irving": "Bucky Irving",
    # Name-form residuals from the December 2026 targets sweep
    # (adjudicated 2026-12-02 against the cached CFBD roster and
    # box-score payloads): CFBD files these players under a name form
    # whose raw spelling - a generational suffix, punctuated initials,
    # an apostrophe, a hyphen - the stored player_id slug strips, so
    # a composition keyed by the raw roster form missed the stored
    # row under exact-match resolution and their targets never wrote
    # (coverage/zones landed through the normalizing resolver; the
    # targets column stayed NULL).  Each pair below is the payload
    # form exactly as CFBD carries it, verified against the player's
    # own team-season composition (targets/coverage reproduced from
    # the cached payloads) - no pair is a guess.
    "bryant wesco jr.": "Bryant Wesco",
    "t.j. moore": "TJ Moore",
    "trey'dez green": "Trey'Dez Green",
    "lynn wyche-el": "Lynn Wyche-El",
    "que'sean brown": "Que'Sean Brown",
    "emmanuel henderson jr.": "Emmanuel Henderson Jr.",
    "kevin coleman jr.": "Kevin Coleman Jr.",
    "chris hilton jr.": "Chris Hilton Jr.",
    "dae'quan wright": "Dae'Quan Wright",
    "de'zhaun stribling": "De'Zhaun Stribling",
    "e.j. williams jr.": "E.J. Williams Jr.",
    "omar cooper jr.": "Omar Cooper Jr.",
    "ja'kobi lane": "Ja'Kobi Lane",
    # Miami's ROSTER payload carries him as "CJ Daniels" but its
    # BOX-SCORE payloads file him as "C.J. Daniels" (verified in the
    # cached /games/players payloads: 7 REC / 74 YDS in the sampled
    # 2025 game) - the two CFBD feeds disagree, and the box form is
    # the one the targets composition validates against.
    "c.j. daniels": "CJ Daniels",
    # Add more mappings as needed
    # "cfbd_name": "Display Name"
}


_ALIAS_TO_CANONICAL: Optional[Dict[str, str]] = None


def _alias_to_canonical() -> Dict[str, str]:
    """
    {normalized alias: normalized canonical name} built from
    CFBD_NAME_MAPPINGS in both directions, so a name resolves to the same
    key whether it arrives in the CFBD spelling or the display spelling.
    """
    global _ALIAS_TO_CANONICAL
    if _ALIAS_TO_CANONICAL is None:
        table: Dict[str, str] = {}
        for cfbd_name, display_name in CFBD_NAME_MAPPINGS.items():
            canonical = normalize_name(display_name)
            table[normalize_name(cfbd_name)] = canonical
            table[canonical] = canonical
        _ALIAS_TO_CANONICAL = table
    return _ALIAS_TO_CANONICAL


def canonical_prospect_key(name: str) -> str:
    """
    The join key for a prospect's stats: normalize_name plus alias
    resolution from CFBD_NAME_MAPPINGS.  "Ryan Williams" and
    "Ryan Coleman-Williams" share one key, so seasons filed under either
    spelling attach to the same (seeded) prospect instead of splitting
    across a duplicate row.
    """
    key = normalize_name(name)
    return _alias_to_canonical().get(key, key)


def _rekey_by_canonical(mapping: Dict[str, Any]) -> Dict[str, Any]:
    """
    Re-key a {name: {year: ...}} side map (games played, PPA, targets)
    through canonical_prospect_key so it joins against canonical stat
    keys.  When two raw spellings land on one canonical key, their year
    dicts are merged instead of one overwriting the other.
    """
    out: Dict[str, Any] = {}
    for raw_key, value in (mapping or {}).items():
        ck = canonical_prospect_key(raw_key)
        if ck in out and isinstance(out[ck], dict) and isinstance(value, dict):
            merged = dict(out[ck])
            merged.update(value)
            out[ck] = merged
        else:
            out[ck] = value
    return out


def fetch_cfbd_player_ppa(draft_year: int) -> Dict[str, Dict[int, Dict[str, float]]]:
    """
    Fetch per-player Predicted Points Added (PPA) from CFBD for the 3 seasons
    before `draft_year`. PPA is the best free proxy for PFF's 0-100 film grades.

    Endpoint: GET /ppa/players/season?year=X&seasonType=regular
    Returns per-player averagePPA broken down by play type.

    Returns:
        {player_name_lower: {year: {"passing_ppa": float, "rushing_ppa": float,
                                     "receiving_ppa": float, "overall_ppa": float}}}
    Returns {} silently if CFBD_API_KEY is not set or the fetch fails.
    Fail-soft: missing PPA data must never break the pipeline.
    """
    if not CFBD_KEY:
        print("[cfbd_ppa] No CFBD_API_KEY - skipping PPA fetch")
        return {}

    years = [draft_year - 1, draft_year - 2, draft_year - 3]
    result: Dict[str, Dict[int, Dict[str, float]]] = {}

    for yr in years:
        try:
            data = _cfbd_get(
                "/ppa/players/season",
                {"year": yr, "seasonType": "both"},
                retries=2,
            ) or []
        except Exception as exc:
            print(f"[cfbd_ppa] Year {yr} error: {exc}")
            continue

        count = 0
        for row in data:
            try:
                name = (row.get("player") or "").strip().lower()
                if not name:
                    continue
                # averagePPA is a dict like {"passing": 0.25, "rushing": 0.12, ...}
                # or a flat number depending on API version; handle both
                avg_ppa = row.get("averagePPA") or {}
                if isinstance(avg_ppa, dict):
                    passing = float(avg_ppa.get("passing") or 0.0)
                    rushing = float(avg_ppa.get("rushing") or 0.0)
                    receiving = float(avg_ppa.get("receiving") or 0.0)
                else:
                    # Flat number: treat as overall
                    passing = rushing = receiving = 0.0
                overall = float(row.get("averagePPA") or 0.0) if not isinstance(avg_ppa, dict) else (passing + rushing + receiving)
                result.setdefault(name, {})[yr] = {
                    "passing_ppa": round(passing, 4),
                    "rushing_ppa": round(rushing, 4),
                    "receiving_ppa": round(receiving, 4),
                    "overall_ppa": round(overall, 4),
                }
                count += 1
            except (TypeError, ValueError, AttributeError):
                continue
        print(f"[cfbd_ppa] Loaded PPA for {yr}: {count} players")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# New CFBD sources (model v2.0): recruiting pedigree, WEPA, team context
# ─────────────────────────────────────────────────────────────────────────────

def fetch_cfbd_recruiting(draft_year: int) -> List[Dict[str, Any]]:
    """
    Fetch 247 Composite recruiting rankings from CFBD.

    Endpoint: GET /recruiting/players?year={recruit_year}
    A draft class is fed by recruiting classes ~3-5 years earlier, so we pull
    all three and match prospects to their best (highest-rated) entry.

    v3.25: the window is draft-7..draft-3, not draft-5..draft-3.
    COVID-era seniors signed 6-7 years before their draft and the
    old window structurally excluded them (33 of the 2026 class's
    verified matches live in draft-7/draft-6). The matcher
    (recruiting_matcher.py) keeps the strict pool at draft-5..-3
    and uses the wider years only with school corroboration.

    Returns a list of:
        {name, name_lower, position, stars, rating, ranking,
         committed_school, committed_to, cfbd_id, recruit_year}
    (committed_to is the RAW commitment, None when CFBD carries
    none - the matcher corroborates against it, never against the
    merged committed_school fallback.)
    Returns [] silently if CFBD_API_KEY is not set or the fetch fails.
    Fail-soft: missing recruiting data must never break the pipeline.
    (The pipeline's attach layer is where a zero-row attach for a
    populated class is loud - see pipeline.attach_recruiting_for_class.)
    """
    if not CFBD_KEY:
        print("[cfbd_recruit] No CFBD_API_KEY - skipping recruiting fetch")
        return []

    recruit_years = [draft_year - 7, draft_year - 6, draft_year - 5,
                     draft_year - 4, draft_year - 3]
    recruits: List[Dict[str, Any]] = []

    for yr in recruit_years:
        try:
            data = _cfbd_get("/recruiting/players", {"year": yr}, retries=2) or []
        except Exception as exc:
            print(f"[cfbd_recruit] Year {yr} error: {exc}")
            continue

        count = 0
        for row in data:
            try:
                name = (row.get("name") or "").strip()
                if not name:
                    continue
                recruits.append({
                    "name":             name,
                    "name_lower":       normalize_name(name),
                    "position":         (row.get("position") or "").strip().upper(),
                    "stars":            row.get("stars"),
                    "rating":           row.get("rating"),      # 247 Composite, ~0.70-1.00
                    "ranking":          row.get("ranking"),     # national rank
                    "committed_school": row.get("committedTo") or row.get("school"),
                    "committed_to":     row.get("committedTo"),
                    "cfbd_id":          str(row.get("id") or ""),
                    "recruit_year":     yr,
                })
                count += 1
            except (TypeError, ValueError, AttributeError):
                continue
        print(f"[cfbd_recruit] Loaded {count} recruits for class of {yr}")

    return recruits


def _wepa_metric_value(raw: Dict[str, Any]) -> Optional[float]:
    """
    Best-effort extraction of a single per-play efficiency number from a WEPA
    player record. CFBD's WEPA field naming is not pinned by our key tier, so
    we try a prioritized candidate list and return None when nothing matches.
    A None here makes the whole WEPA blend a no-op downstream - never a guess.
    """
    candidates = (
        "averagePPA", "ppa", "predictedPointsAdded", "expectedPointsAdded",
        "epa", "adjEPA", "pointsAdded", "wepa",
    )
    for key in candidates:
        val = raw.get(key)
        if isinstance(val, dict):
            # e.g. {"passing": 0.25, "rushing": 0.12} - take the max play-type
            nums = [v for v in val.values() if isinstance(v, (int, float))]
            if nums:
                return float(max(nums))
            continue
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _percentile_rank(sorted_vals: List[float], x: float) -> float:
    """Percentile rank of x within sorted_vals, scaled 0-100."""
    if not sorted_vals:
        return 50.0
    import bisect
    idx = bisect.bisect_left(sorted_vals, x)
    return round(idx / len(sorted_vals) * 100.0, 2)


def fetch_cfbd_wepa(draft_year: int) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """
    Fetch opponent-adjusted WEPA player metrics from CFBD.

    Endpoints (Patreon-tier key required - free-tier keys get 403 and this
    returns {} gracefully):
        GET /wepa/players/passing?year=X
        GET /wepa/players/rushing?year=X

    Returns:
        {name_lower: {year: {"wepa_type": "passing"|"rushing",
                             "adj_efficiency_score": 0-100 percentile | None,
                             "raw": <full record>}}}
    Only seasons with a recognized efficiency field get a score; everything
    else is stored raw for inspection. Fail-soft: never breaks the pipeline.
    """
    if not CFBD_KEY:
        print("[cfbd_wepa] No CFBD_API_KEY - skipping WEPA fetch")
        return {}

    years = [draft_year - 1, draft_year - 2, draft_year - 3]
    result: Dict[str, Dict[int, Dict[str, Any]]] = {}

    for wepa_type in ("passing", "rushing"):
        for yr in years:
            try:
                data = _cfbd_get(
                    f"/wepa/players/{wepa_type}", {"year": yr}, retries=2
                ) or []
            except Exception as exc:
                print(f"[cfbd_wepa] {wepa_type} {yr} error: {exc}")
                continue

            # First pass: extract raw efficiency values for percentile ranking
            scored: List[Tuple[str, float, Dict]] = []
            for row in data:
                try:
                    name = (row.get("name") or row.get("player") or "").strip()
                    if not name:
                        continue
                    val = _wepa_metric_value(row)
                    if val is None:
                        continue
                    scored.append((normalize_name(name), val, row))
                except (TypeError, ValueError, AttributeError):
                    continue

            if not scored and data:
                sample_keys = sorted({k for row in data[:5] for k in row.keys()})
                print(f"[cfbd_wepa] {wepa_type} {yr}: {len(data)} rows but no "
                      f"recognized efficiency field (saw keys: {sample_keys[:12]}) - "
                      f"storing raw only")

            vals_sorted = sorted(v for _, v, _ in scored)
            for name_lower, val, row in scored:
                score = _percentile_rank(vals_sorted, val)
                result.setdefault(name_lower, {})[yr] = {
                    "wepa_type": wepa_type,
                    "adj_efficiency_score": score,
                    "raw": row,
                }
            print(f"[cfbd_wepa] Loaded {wepa_type} for {yr}: "
                  f"{len(scored)} scored / {len(data)} rows")

    return result


def fetch_cfbd_team_context(draft_year: int) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """
    Fetch per-team context for the competition adjustment:
      - SP+ ratings:      GET /ratings/sp?year=X  (rating, offense, defense, sos)
      - 247 Team Talent:  GET /talent?year=X      (composite talent points)

    Returns:
        {(school_lower, year): {"sp_rating": float|None, "sp_offense": ...,
                                "sp_defense": ..., "sp_sos": ..., "talent": ...}}
    Returns {} silently if CFBD_API_KEY is not set or the fetch fails.
    """
    if not CFBD_KEY:
        print("[cfbd_ctx] No CFBD_API_KEY - skipping team-context fetch")
        return {}

    years = [draft_year - 1, draft_year - 2, draft_year - 3]
    context: Dict[Tuple[str, int], Dict[str, Any]] = {}

    def _f(v):
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    for yr in years:
        try:
            sp_data = _cfbd_get("/ratings/sp", {"year": yr}, retries=2) or []
        except Exception as exc:
            print(f"[cfbd_ctx] SP+ {yr} error: {exc}")
            sp_data = []
        for row in sp_data:
            try:
                team = (row.get("team") or "").strip().lower()
                if not team:
                    continue
                off = row.get("offense") or {}
                deff = row.get("defense") or {}
                entry = context.setdefault((team, yr), {})
                entry["sp_rating"]  = _f(row.get("rating"))
                entry["sp_offense"] = _f(off.get("rating") if isinstance(off, dict) else None)
                entry["sp_defense"] = _f(deff.get("rating") if isinstance(deff, dict) else None)
                entry["sp_sos"]     = _f(row.get("sos"))
            except (TypeError, ValueError, AttributeError):
                continue

        try:
            talent_data = _cfbd_get("/talent", {"year": yr}, retries=2) or []
        except Exception as exc:
            print(f"[cfbd_ctx] talent {yr} error: {exc}")
            talent_data = []
        for row in talent_data:
            try:
                school = (row.get("school") or "").strip().lower()
                if not school:
                    continue
                context.setdefault((school, yr), {})["talent"] = _f(row.get("talent"))
            except (TypeError, ValueError, AttributeError):
                continue

        n_yr = sum(1 for (s, y) in context if y == yr)
        print(f"[cfbd_ctx] Loaded team context for {yr}: {n_yr} teams")

    return context


def _filter_years_needing_fetch(
    all_years: List[int],
    draft_year: int,
    player_ids: Optional[List[str]] = None,
) -> List[int]:
    """
    Incremental fetch logic: past seasons only need to be fetched once -
    but for the WHOLE class, per player.  Returns the subset of all_years
    that actually need API calls:
    - Always includes the current season (all_years[0]) for fresh data
    - Includes a past season when ANY player in the run lacks a stored row
      for it.  (The old gate was class-wide: one player's missed season
      stayed missing forever because his teammates had rows for that year.)
    - Skips a past season only when every player in the run has it stored.

    player_ids: the current run's prospect ids.  When omitted, the class
    roster is read from rookie_prospects.  When coverage cannot be
    determined (no roster on record, DB error), falls back to fetching
    everything (safe).
    """
    if not all_years:
        return []

    current_season = all_years[0]
    past_seasons = all_years[1:]
    if not past_seasons:
        return [current_season]

    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                roster = [pid for pid in (player_ids or []) if pid]
                if not roster:
                    cur.execute(
                        "SELECT player_id FROM rookie_prospects "
                        "WHERE draft_class_year = %s",
                        (draft_year,),
                    )
                    roster = [row["player_id"] for row in cur.fetchall()]
                if not roster:
                    # No roster to check coverage against: fetch all (safe).
                    return sorted(all_years)
                # The source table keys on player_id (ROOKIE_<draft_year>_...);
                # it has no draft_class_year column.
                cur.execute(
                    """
                    SELECT player_id, season FROM rookie_prospect_source_data
                    WHERE player_id = ANY(%s) AND season = ANY(%s)
                    """,
                    (roster, past_seasons),
                )
                have: Dict[str, Set[int]] = {}
                for row in cur.fetchall():
                    have.setdefault(row["player_id"], set()).add(row["season"])
    except Exception:
        # If DB check fails, fall back to fetching everything (safe)
        return sorted(all_years)

    needed = [current_season]  # Always refresh current season
    for yr in past_seasons:
        missing = [pid for pid in roster if yr not in have.get(pid, set())]
        if missing:
            print(f"[cfbd] Fetching {yr} - {len(missing)} of {len(roster)} "
                  f"prospects lack stored data for it")
            needed.append(yr)
        else:
            print(f"[cfbd] Skipping {yr} - all {len(roster)} prospects have it in DB")

    return sorted(needed)


_SKILL_POSITIONS = {"QB", "RB", "WR", "TE"}


# School spellings that differ across sources for the SAME school,
# keyed by their _team_key form: nflverse lists the full formal
# name where CFBD files the short form. Exact-key matches only -
# "mississippi" is the University of Mississippi (Ole Miss);
# "mississippi state" is a different school and a different key.
#
# The pairs below were derived from the 2026-12-16 census of every
# archive class's rebuild inputs (2016-2025): each nflverse college
# string was compared against the CFBD team spellings on the stored
# season lines of that school's drafted players, and a pair was
# admitted only where the two spellings demonstrably denote one
# school (the formal string's players carry their lines under the
# short string, across multiple players and seasons). The safety
# rule is absolute: an alias may equate two spellings of ONE school,
# never two schools. Standing counterexample: CFBD misfiles a few
# New Mexico State athletes under "New Mexico" - no alias bridges
# "new mexico state" to "new mexico", because those are two
# different schools and the attendance guard must keep rejecting
# the misfiled rows. The same rule keeps "miami" (Florida) apart
# from "miami oh", and "northwestern state" apart from
# "northwestern".
_SCHOOL_KEY_ALIASES = {
    "southern mississippi": "southern miss",
    "mississippi": "ole miss",
    # Formal name -> acronym/short form CFBD files.
    "louisiana state": "lsu",
    "texas christian": "tcu",
    "southern california": "usc",
    "brigham young": "byu",
    "north carolina state": "nc state",
    "central florida": "ucf",
    "southern methodist": "smu",
    "alabama birmingham": "uab",
    "texas san antonio": "utsa",
    "texas el paso": "utep",
    "nevada las vegas": "unlv",
    "connecticut": "uconn",
    "tennessee martin": "ut martin",
    "louisiana monroe": "ul monroe",
    # Formal name -> the name form CFBD files.
    "louisiana lafayette": "louisiana",
    "appalachian state": "app state",
    "miami fla": "miami",
    "miami o": "miami oh",
    "miami ohio": "miami oh",
    "northwestern state louisiana": "northwestern state",
    "northwestern state la": "northwestern state",
    "north carolina charlotte": "charlotte",
    "ohio u": "ohio",
    "southeast missouri": "southeast missouri state",
    "monmouth n j": "monmouth",
    "southeastern louisiana": "se louisiana",
    "albany n y": "ualbany",
    "albany": "ualbany",
    "bowling green state": "bowling green",
    "nicholls state": "nicholls",
    "stephen f austin st": "stephen f austin",
    "central connecticut state": "central connecticut",
    "grambling state": "grambling",
    "cal poly s l o": "cal poly",
    "california davis": "uc davis",
    "sam houston state": "sam houston",
    "prairie view": "prairie view a and m",
    "middle tennessee state": "middle tennessee",
    # Diacritic / punctuation artifacts of the CFBD spelling:
    # "San José State" keys with the accented vowel split out, and
    # "Hawai'i" with the apostrophe split out.
    "san jose state": "san jos state",
    "hawaii": "hawai i",
    # The nflverse roster CSV carries two schools HTML-escaped.
    "florida a and amp m": "florida a and m",
    "william and amp mary": "william and mary",
}


def _team_key(team) -> str:
    """Comparison key for school/team names across sources (CFBD team
    vs Sportradar team_name vs nflverse college): case, punctuation
    and the common university prefixes/suffixes are not identity.
    Both sides of a comparison pass through here."""
    s = str(team or "").strip().lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for pre in ("university of ", "the "):
        if s.startswith(pre):
            s = s[len(pre):]
    for suf in (" university", " college"):
        if s.endswith(suf):
            s = s[:-len(suf)]
    s = s.strip()
    return _SCHOOL_KEY_ALIASES.get(s, s)


def _prospect_school_keys(prospect: Dict) -> Set[str]:
    """Every school a prospect is documented at, as _team_key values:
    his listed school plus any school named in transfer_history (a
    list of school names, or a string of names separated by arrows
    or commas)."""
    keys: Set[str] = set()
    school = prospect.get("school") or prospect.get("college")
    if school:
        keys.add(_team_key(school))
    th = prospect.get("transfer_history")
    names: List[str] = []
    if isinstance(th, list):
        names = [str(x) for x in th]
    elif isinstance(th, str):
        names = re.split(r"→|->|,", th)
    for n in names:
        k = _team_key(n)
        if k:
            keys.add(k)
    keys.discard("")
    return keys


def _attach_unknown_position_rows(
    by_name: Dict[int, Dict[str, List]],
    unknown_by_name: Dict[int, Dict[str, List]],
    prospects: List[Dict],
    draft_year: int,
    years: List[int],
) -> Tuple[int, int]:
    """
    Gated attach for CFBD rows whose position string is unknown
    ("?" / blank). CFBD's roster data carries no position for a large
    slice of early-2010s skill players, and the fetch used to drop
    those rows outright - the matcher-repair scope's Georgia cluster
    (Chubb / Michel / Marshall filed as "?") never reached the index.

    A player-year's rows attach only under the identity standard -
    a wrong-player attach is worse than an empty file:
      1. the rows' canonical name key matches a prospect in this run;
      2. the rows' CFBD team equals that prospect's school or a
         documented transfer school (transfer_history);
      3. the season year is inside the fetched college window
         (draft_year-5 .. draft_year-1 - structural to this fetch,
         re-checked here);
      4. the prospect's known position is a skill position
         (QB/RB/WR/TE).
    Attached rows are copied into by_name with their position set to
    the prospect's known position, so depth ranks, the dominator
    basis and season building treat them exactly like rows CFBD
    filed with a real position. Rows that fail any gate stay
    unattached. Returns (attached_player_years, refused_player_years).
    """
    by_key: Dict[str, List[Dict]] = {}
    for p in prospects or []:
        name = p.get("name")
        if not name:
            continue
        by_key.setdefault(canonical_prospect_key(name), []).append(p)

    attached = refused = 0
    for yr in years:
        if yr < draft_year - 5 or yr > draft_year - 1:
            continue
        for key, rows in (unknown_by_name.get(yr) or {}).items():
            # A player-year can carry rows from two teams (a mid-year
            # transfer); each team group is gated on its own team.
            groups: Dict[str, List] = {}
            for r in rows:
                groups.setdefault(_team_key(r.get("team")), []).append(r)
            for team_key, grows in groups.items():
                passing = set()
                for p in by_key.get(key, []):
                    pos = (p.get("position") or "").upper()
                    if pos not in _SKILL_POSITIONS:
                        continue
                    if team_key and team_key in _prospect_school_keys(p):
                        passing.add(pos)
                if len(passing) != 1:
                    refused += 1
                    continue
                pos = passing.pop()
                dest = by_name.setdefault(yr, {}).setdefault(key, [])
                dest.extend({**r, "position": pos} for r in grows)
                attached += 1
    return attached, refused


def _filter_rows_to_attended_schools(
    by_name: Dict[int, Dict[str, List]],
    prospects: List[Dict],
    years: List[int],
) -> Tuple[int, int]:
    """
    School-attendance guard on the name index (the Joseph Williams
    rule, 2026-12-11). fetch_cfbd_college_stats keys every season by
    canonical NAME only, so when two different players share a name,
    _build_cfbd_season folds both men's rows into one season line:
    the 2027 intake graded the Holy Cross RB Joseph Williams on a
    file whose rushing was his and whose receiving belonged to the
    Colorado WR of the same name (Tulsa / Colorado lines under an
    RB profile, talent 90.06 for a player whose own lines price at
    66.00). The unknown-position attach above has always gated on
    school; the main index never did.

    For every name key that matches a prospect in this run, rows
    whose CFBD team is not one of that prospect's documented schools
    (his listed school plus his full transfer_history, via
    _prospect_school_keys - the pipeline's own school normalization)
    are removed from the index BEFORE depth ranks, team-game counts
    and season building consume it, and each rejection is logged by
    name. Transfers keep every attended school eligible; the
    CFBD_NAME_MAPPINGS alias pairs are unaffected (they resolve in
    the canonical key space, and attendance is judged on the
    prospect's own school record - the Southern Miss Michael Thomas
    keeps his Southern Miss rows and loses the Ohio State ones).

    Names with no prospect in the run are untouched (the index also
    serves players nobody is grading), and a matched prospect with
    no documented school at all keeps his rows - there is nothing to
    verify against, and an unverifiable file beats a deleted one.
    Returns (rows_kept, rows_rejected).
    """
    by_key: Dict[str, List[Dict]] = {}
    for p in prospects or []:
        name = p.get("name")
        if name:
            by_key.setdefault(canonical_prospect_key(name), []).append(p)

    kept = rejected = 0
    for yr in years:
        index = by_name.get(yr) or {}
        for key, rows in list(index.items()):
            matches = by_key.get(key)
            if not matches:
                continue
            attended: Set[str] = set()
            for p in matches:
                attended |= _prospect_school_keys(p)
            if not attended:
                continue
            surviving = []
            rejected_teams: Dict[str, int] = {}
            for r in rows:
                tk = _team_key(r.get("team"))
                if tk and tk in attended:
                    surviving.append(r)
                else:
                    rejected += 1
                    rejected_teams[r.get("team") or "?"] = (
                        rejected_teams.get(r.get("team") or "?", 0) + 1)
            kept += len(surviving)
            if rejected_teams:
                display = matches[0].get("name") or key
                for team, n in sorted(rejected_teams.items()):
                    print(f"[cfbd] identity guard: rejected {n} row(s) "
                          f"for '{display}' {yr} at '{team}' (not an "
                          f"attended school)")
            if surviving:
                index[key] = surviving
            else:
                del index[key]
    return kept, rejected


# ─────────────────────────────────────────────────────────────────────
# Alias name-form attach (the Round 4 rules, R1-R7 + token subset)
#
# CFBD files a slice of players under a name form no listing uses -
# a legal first name ("Cameron Ward"), a middle-name form ("Devin
# Lewis Fuller"), a misspelling ("Jhurell Pressley"), a nickname
# ("P.J. Walker" for Phillip Walker). Their rows sit in the index
# under the payload spelling while the prospect looks himself up
# under the listing spelling, so his seasons die at the name join
# and he grades on an empty file. The December 2026 Round 4 fold-in
# attached 134 such seasons by hand under fixed adjudication rules;
# this pass teaches the fetch the same rules so a re-derivation
# (the reference-population build above all) reproduces them.
#
# The rules classify the relation between the prospect's canonical
# key and the payload key (both already passed through
# normalize_name, so punctuation, suffixes and spaced initials are
# folded before classification):
#   R1  first and last tokens equal, the middle differs (a middle
#       name carried or dropped, one half of a hyphenated surname
#       carried or dropped: "Jacory Merritt" for Jacory
#       Croskey-Merritt, "Jalen Cropper" for Jalen Moreno-Cropper)
#   R2  first-token prefix, either direction, min length 3
#       (Cam/Cameron, Josh/Joshua, Ced/Cedrick)
#   R3  edit distance 1 on the full name or the first token
#       (Jhurrell/Jhurell, Manasseh/Manassah)
#   R4  the prospect's first token is a suffix of the payload's
#       (Bisi/Olabisi, Dre/Andre)
#   R5  a standard diminutive pair (Mike/Michael, Nate/Nathan)
#   SUBSET  the payload's token set is a strict subset of the
#       prospect's under the same first token (the surname-part
#       drop: "Marcus Rosemy" for Marcus Rosemy-Jacksaint,
#       "Keandre Lambert" for KeAndre Lambert-Smith)
#   R7  no name relation at all: a nickname or initials form,
#       admitted only when exactly one payload name carries the
#       prospect's last token at the school, the rows' filed
#       position agrees with the prospect's, and no other prospect
#       claims the rows (P.J. Walker, Donnel Pumphrey for DJ
#       Pumphrey, Asim Rose for A.J. Rose, Alton Howard for Pig
#       Howard, Davontavean Martin for Tay Martin)
#
# Every attach is gated the way the adjudication gated it - a
# wrong-player attach is worse than an empty file:
#   * school: rows move per (year, team) group, and only groups at
#     one of the prospect's documented schools (listed school plus
#     transfer_history, via _prospect_school_keys) move at all. A
#     prospect with no documented school gets no alias attach -
#     there is nothing to verify against.
#   * no stacking: a group never lands on a (year, team) the
#     prospect's own key already covers; alias rows fill gaps, they
#     never fold onto existing rows.
#   * competing claimants: a (payload, year, team) group claimed by
#     two prospects in the run goes to neither.
#   * cross-owner: when the payload key is itself another prospect's
#     exact key, only groups at schools that owner does not attend
#     may be claimed (the two Thomases: "Michael Thomas" the payload
#     key belongs to the Ohio State prospect, but its Southern Miss
#     groups belong to Mike Thomas, and the school rule is what
#     tells them apart).
# The pass runs BEFORE the school-attendance guard: the guard would
# delete the Southern Miss groups from the Ohio State prospect's key
# before an alias claim could rescue them.
# ─────────────────────────────────────────────────────────────────────

_CFBD_DIMINUTIVES = {
    ("mike", "michael"), ("michael", "mike"), ("nate", "nathan"),
    ("nathan", "nate"), ("jeff", "jeffery"), ("jeffery", "jeff"),
    ("jeff", "jeffrey"), ("jeffrey", "jeff"), ("will", "william"),
    ("bill", "william"), ("bob", "robert"), ("rob", "robert"),
    ("chris", "christopher"), ("matt", "matthew"), ("dan", "daniel"),
    ("joe", "joseph"), ("tom", "thomas"), ("jim", "james"),
    ("ben", "benjamin"), ("sam", "samuel"), ("nick", "nicholas"),
    ("zach", "zachary"), ("jake", "jacob"), ("steve", "steven"),
    ("dave", "david"), ("alex", "alexander"), ("tony", "anthony"),
    ("tim", "timothy"), ("greg", "gregory"), ("jon", "jonathan"),
    ("jonathan", "jon"), ("ed", "edward"), ("ted", "edward"),
    ("ron", "ronald"), ("don", "donald"), ("ken", "kenneth"),
    ("larry", "lawrence"), ("ray", "raymond"), ("fred", "frederick"),
}


def _edit_distance_one(a: str, b: str) -> bool:
    """True when a and b differ by exactly one insertion, deletion
    or substitution (the Round 4 R3 test)."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) == 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diff = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diff += 1
            j += 1
        if diff > 1:
            return False
    return True


def _cfbd_alias_rule(census_key: str, payload_key: str) -> Optional[str]:
    """
    Classify the name-form relation between a prospect's canonical
    key and a payload canonical key under the Round 4 rules (see the
    block comment above). Returns the rule name, or None when no
    R1-R5/subset relation holds (the caller then decides whether the
    pair is an R7 candidate). Exact equality is not an alias.
    """
    if not census_key or not payload_key or census_key == payload_key:
        return None
    ct, pt = census_key.split(), payload_key.split()
    if not ct or not pt:
        return None
    if ct[-1] == pt[-1]:
        cf, pf = ct[0], pt[0]
        if cf == pf:
            return "R1-middle"
        if ((cf.startswith(pf) or pf.startswith(cf))
                and min(len(cf), len(pf)) >= 3):
            return "R2-prefix"
        if (_edit_distance_one(census_key, payload_key)
                or _edit_distance_one(cf, pf)):
            return "R3-edit1"
        if len(pf) > len(cf) and pf.endswith(cf):
            return "R4-suffix"
        if (cf, pf) in _CFBD_DIMINUTIVES:
            return "R5-diminutive"
    if (pt[0] == ct[0] and len(pt) >= 2
            and set(pt) < set(ct)):
        return "SUBSET-surname-part"
    return None


def _attach_alias_name_rows(
    by_name: Dict[int, Dict[str, List]],
    prospects: List[Dict],
    years: List[int],
) -> Tuple[int, int, Dict[str, str]]:
    """
    Move CFBD rows filed under an alias name form into the owning
    prospect's canonical key, under the Round 4 adjudication rules
    and gates (see the block comment above). Mutates by_name.
    Returns (groups_attached, groups_refused, alias_map) where
    alias_map is {payload_key: prospect_key} for every payload key
    at least one group moved from - the caller uses it to fold the
    games-played side map, which is keyed by the same name forms.
    """
    entries: List[Dict] = []
    owner_schools: Dict[str, Set[str]] = {}
    for p in prospects or []:
        name = p.get("name")
        if not name:
            continue
        key = canonical_prospect_key(name)
        schools = _prospect_school_keys(p)
        pos = (p.get("position") or "").upper()
        if pos == "FB":
            pos = "RB"
        entries.append({"key": key, "name": name, "pos": pos,
                        "schools": schools})
        owner_schools.setdefault(key, set()).update(schools)
    if not entries:
        return 0, 0, {}

    # R7 uniqueness evidence: for each last token, the payload keys
    # carrying it and the team keys their rows cover, across the
    # whole window - a nickname form is admissible only when it is
    # the ONLY name with that surname at the claimed school.
    last_token_keys: Dict[str, Set[str]] = {}
    last_token_teams: Dict[str, Dict[str, Set[str]]] = {}
    for yr in years:
        for key, rows in (by_name.get(yr) or {}).items():
            toks = key.split()
            if not toks:
                continue
            last_token_keys.setdefault(toks[-1], set()).add(key)
            teams = last_token_teams.setdefault(toks[-1], {})
            for r in rows:
                tk = _team_key(r.get("team"))
                if tk:
                    teams.setdefault(key, set()).add(tk)

    # Collect claims first; conflicts are resolved before any row
    # moves, so a refused claim leaves the index untouched.
    claims: Dict[Tuple[str, int, str], List[Dict]] = {}
    for yr in years:
        index = by_name.get(yr) or {}
        if not index:
            continue
        by_first: Dict[str, List[str]] = {}
        by_last: Dict[str, List[str]] = {}
        for key in index:
            toks = key.split()
            if not toks:
                continue
            by_first.setdefault(toks[0], []).append(key)
            by_last.setdefault(toks[-1], []).append(key)
        for e in entries:
            if not e["schools"]:
                continue
            toks = e["key"].split()
            if not toks:
                continue
            candidates = (set(by_last.get(toks[-1], ()))
                          | set(by_first.get(toks[0], ())))
            for pk in sorted(candidates):
                if pk == e["key"]:
                    continue
                rule = _cfbd_alias_rule(e["key"], pk)
                if rule is None:
                    if pk.split()[-1] != toks[-1]:
                        continue
                    rule = "R7-unique-nickname"
                groups: Dict[str, List] = {}
                for r in index.get(pk, []):
                    groups.setdefault(_team_key(r.get("team")),
                                      []).append(r)
                for tk, grows in sorted(groups.items()):
                    if tk not in e["schools"]:
                        continue
                    if rule == "R7-unique-nickname":
                        rivals = {
                            k for k in last_token_keys.get(toks[-1], ())
                            if tk in last_token_teams.get(
                                toks[-1], {}).get(k, set())}
                        if rivals != {pk}:
                            continue
                        positions = {(r.get("position") or "").upper()
                                     for r in grows}
                        if positions != {e["pos"]}:
                            continue
                    claims.setdefault((pk, yr, tk), []).append(
                        {"entry": e, "rule": rule, "rows": grows})

    attached = refused = 0
    alias_map: Dict[str, str] = {}
    for (pk, yr, tk), claimants in sorted(claims.items()):
        claimants_by_key = {c["entry"]["key"]: c for c in claimants}
        if len(claimants_by_key) != 1:
            refused += 1
            display = claimants[0]["entry"]["name"]
            print(f"[cfbd] alias attach: refused '{pk}' {yr} at "
                  f"'{tk}' - claimed by {len(claimants_by_key)} "
                  f"prospects (e.g. '{display}')")
            continue
        claim = claimants[0]
        e = claim["entry"]
        if pk in owner_schools and pk != e["key"]:
            # The payload key is another prospect's exact key: only
            # groups at schools that owner does not attend may move.
            if not owner_schools[pk] or tk in owner_schools[pk]:
                refused += 1
                print(f"[cfbd] alias attach: refused '{pk}' {yr} at "
                      f"'{tk}' for '{e['name']}' - the key belongs "
                      f"to another prospect in the run")
                continue
        index = by_name.get(yr) or {}
        existing_teams = {_team_key(r.get("team"))
                          for r in index.get(e["key"], [])}
        if tk in existing_teams:
            refused += 1
            print(f"[cfbd] alias attach: refused '{pk}' {yr} at "
                  f"'{tk}' for '{e['name']}' - his own key already "
                  f"covers that team-season (no stacking)")
            continue
        rows = index.get(pk, [])
        moving = [r for r in rows if _team_key(r.get("team")) == tk]
        if not moving:
            continue
        index[e["key"]] = index.get(e["key"], []) + moving
        remaining = [r for r in rows if _team_key(r.get("team")) != tk]
        if remaining:
            index[pk] = remaining
        else:
            del index[pk]
        alias_map[pk] = e["key"]
        attached += 1
        team_display = moving[0].get("team") or tk
        print(f"[cfbd] alias attach: '{moving[0].get('player')}' "
              f"{yr} at '{team_display}' -> prospect '{e['name']}' "
              f"({claim['rule']})")
    return attached, refused, alias_map


def fetch_cfbd_college_stats(
    draft_year: int,
    fetch_games_played: bool = False,
    skip_sagarin: bool = False,
    player_ids: Optional[List[str]] = None,
    gp_stateless: bool = False,
    targets_time_budget_s: Optional[float] = None,
    prospects: Optional[List[Dict]] = None,
) -> Dict[str, List[Dict]]:
    """
    Fetch college stats from CFBD for the 5 seasons before `draft_year`.
    Returns {canonical_prospect_key: [season_dict, ...]} sorted
    oldest→newest; look seasons up with canonical_prospect_key(name).
    Requires CFBD_API_KEY env var; returns {} silently if not set.

    Args:
        fetch_games_played: If True, fetch exact games-played counts via the
            /games/players endpoint (51 extra API calls per draft class).
            Default False to conserve rate-limit budget; per-game rates fall
            back to assuming 12 games when disabled.
        gp_stateless: Forwarded to fetch_cfbd_games_played; only
            meaningful with fetch_games_played=True. Stateless GP
            ignores the DB week tracker (no reads, no marks) - the
            derive / backtest mode, whose GP totals are never
            persisted. Default False = the live pipeline's tracked,
            week-incremental behavior.
        targets_time_budget_s: Forwarded to
            fetch_cfbd_targets_from_plays as its time budget for the
            play-by-play targets sweep at the end of this fetch.
            Default None = unbounded (historical behavior).
        prospects: The run's prospect dicts (name / school / position,
            transfer_history when known). Used to gate the attach
            of unknown-position ("?") CFBD rows under the identity
            standard in _attach_unknown_position_rows, to run the
            alias name-form attach (_attach_alias_name_rows) that
            rescues seasons CFBD filed under a legal / middle-name /
            nickname form, and to run the school-attendance guard
            (_filter_rows_to_attended_schools) that keeps a same-name
            namesake's rows out of a prospect's seasons. Default
            None: unknown-position rows are counted and left
            unattached, the alias attach and the attendance guard do
            not run - without prospect context there is nothing to
            verify against, and an empty file beats a wrong-player
            attach.
    """

    if not CFBD_KEY:
        print("[cfbd] No CFBD_API_KEY set - skipping college stats")
        return {}

    # Lookback window: the five seasons before the draft year. It was
    # four through the 2026-12-11 intake; the provenance audit that
    # day found eight of the 43 discovery additions missing their
    # earliest stored season because it sat at draft_year-5 (the
    # 2022 seasons of Chalk / Bowick / Freeman / Gant / Warren /
    # Messer / Singleton-era lines), so the window widened by the
    # one year. Careers longer than five seasons (Cornelious Brown,
    # 2019-2026) still start mid-career - no fixed window covers an
    # eight-year career, and each added year costs a full payload
    # fetch per class until coverage completes.
    all_years = [draft_year - i for i in range(1, 6)]
    # Incremental fetch: past seasons are fetched until EVERY player in
    # the run has them stored (per-player gate), then skipped.  Old data
    # doesn't change, so don't waste API calls re-fetching covered years.
    years = _filter_years_needing_fetch(all_years, draft_year, player_ids=player_ids)

    try:
        # Team season totals for market share / dominator calculation
        team_stats: Dict[int, Dict] = {}
        for yr in years:
            data = _cfbd_get("/stats/season", {"year": yr, "seasonType": "both"})
            if not data:
                print(f"[cfbd] No team stats data for {yr}")
                team_stats[yr] = {}
                continue
            try:
                teams: Dict[str, Dict] = {}
                for row in data:
                    t = row.get("team", "")
                    teams.setdefault(t, {})[row.get("statName", "")] = _safe(row.get("statValue"), 0)
                for t, s in teams.items():
                    pa = s.get("passAttempts", 0) or 0
                    ra = s.get("rushingAttempts", 0) or 0
                    total = pa + ra
                    s["pass_rate"] = round(pa / total, 3) if total > 0 else 0.5
                team_stats[yr] = teams
            except Exception as exc:
                print(f"[cfbd] ERROR processing team stats for {yr} - {type(exc).__name__}: {exc}")
                team_stats[yr] = {}

        # Games-played lookup - skipped by default to conserve rate-limit budget.
        # It adds 51 API calls per draft class (17 weeks × 3 years) but only
        # improves per-game rate accuracy; total yards/TDs/dominator_rating are
        # unaffected.  Pass fetch_games_played=True to enable.
        games_played_map: Dict[str, Dict[int, int]] = {}
        if fetch_games_played:
            print("[cfbd] Fetching games played from /games/players endpoint")
            try:
                games_played_map = fetch_cfbd_games_played(
                    draft_year, stateless=gp_stateless)
                print(f"[cfbd] Games played resolved for {len(games_played_map)} players")
            except Exception as exc:
                print(f"[cfbd] WARNING: games-played fetch failed ({exc}), will default to None")
                games_played_map = {}
        else:
            print("[cfbd] Skipping games-played lookup (saves 51 API calls; per-game rates default to 12 games)")

        # Player season stats - indexed by name and by player ID
        print("[cfbd] Fetching player season stats")
        by_name: Dict[int, Dict[str, List]] = {}   # {yr: {name_lower: [rows]}}
        by_id:   Dict[int, Dict[int, List]] = {}   # {yr: {player_id: [rows]}}
        unknown_by_name: Dict[int, Dict[str, List]] = {}  # {yr: {name: [rows]}}
        for yr in years:
            print(f"[cfbd] Fetching player stats for {yr}")
            try:
                data = _cfbd_get("/stats/player/season",
                                 {"year": yr, "seasonType": "both"}) or []
                bn: Dict[str, List] = {}
                bi: Dict[int, List] = {}
                unk: Dict[str, List] = {}
                for row in data:
                    n  = canonical_prospect_key(row.get("player") or "")
                    pid = _safe_int(row.get("playerId"))
                    position = (row.get("position") or "").upper()

                    if position == "FB":
                        # CFBD files fullbacks as their own position;
                        # they are running backs for this pipeline.
                        row = {**row, "position": "RB"}
                        position = "RB"

                    if position in {"QB", "WR", "RB", "TE"}:
                        if n:   bn.setdefault(n, []).append(row)
                        if pid: bi.setdefault(pid, []).append(row)
                    elif position in {"?", ""}:
                        # Unknown-position rows are NOT dropped: they
                        # go to a secondary index and attach only under
                        # the gated identity standard below (see
                        # _attach_unknown_position_rows). Without
                        # prospect context they stay unattached.
                        if n:   unk.setdefault(n, []).append(row)
                    # Rows with a known non-skill position (OL, DB,
                    # ...) are dropped, as before.
                by_name[yr] = bn
                by_id[yr]   = bi
                unknown_by_name[yr] = unk
                print(f"[cfbd] Loaded player stats for {yr}: {len(bn)} players")
            except Exception as exc:
                print(f"[cfbd] ERROR loading player stats for {yr} - {type(exc).__name__}: {exc}")
                by_name[yr] = {}
                by_id[yr] = {}
                unknown_by_name[yr] = {}

        # Gated attach of unknown-position ("?") rows: only when the
        # caller supplied the run's prospects can a row be verified
        # against the identity standard; otherwise the rows stay
        # unattached (an empty file beats a wrong-player attach).
        unknown_rows = sum(len(rows) for yr_map in unknown_by_name.values()
                           for rows in yr_map.values())
        if unknown_rows:
            if prospects:
                n_attached, n_refused = _attach_unknown_position_rows(
                    by_name, unknown_by_name, prospects, draft_year, years)
                print(f"[cfbd] Unknown-position rows: attached "
                      f"{n_attached} player-years under the identity "
                      f"standard, refused {n_refused}")
            else:
                print(f"[cfbd] {unknown_rows} unknown-position rows left "
                      f"unattached (no prospect context to verify against)")

        # Alias name-form attach (the Round 4 rules): rows filed
        # under a legal / middle-name / nickname form move into the
        # owning prospect's key, gated on school, position (R7),
        # claimant uniqueness and the no-stacking rule. Runs BEFORE
        # the attendance guard below on purpose: the guard would
        # delete a cross-owned key's unattended-school groups (the
        # Southern Miss rows under "Michael Thomas") before an alias
        # claim could rescue them. See _attach_alias_name_rows.
        alias_map: Dict[str, str] = {}
        if prospects:
            n_att, n_ref, alias_map = _attach_alias_name_rows(
                by_name, prospects, years)
            if n_att or n_ref:
                print(f"[cfbd] Alias name-form attach: {n_att} "
                      f"player-year-team group(s) attached under "
                      f"the Round 4 rules, {n_ref} refused")

        # School-attendance guard (2026-12-11): with the run's
        # prospects in hand, a name-shared namesake's rows are removed
        # from the index before anything downstream (depth ranks,
        # team-game counts, season building) can fold them into the
        # wrong player's seasons. See _filter_rows_to_attended_schools.
        if prospects:
            n_kept, n_rejected = _filter_rows_to_attended_schools(
                by_name, prospects, years)
            if n_rejected:
                print(f"[cfbd] Identity guard: kept {n_kept} row(s), "
                      f"rejected {n_rejected} namesake row(s)")

        # Compute depth chart ranks before building season summaries
        print("[cfbd] Computing depth chart ranks")
        try:
            depth_ranks = _compute_depth_ranks(by_name, years)
            print(f"[cfbd] Depth rank computed for {len(depth_ranks)} player-year combinations")
        except Exception as exc:
            print(f"[cfbd] WARNING: depth rank computation failed ({exc}), skipping")
            depth_ranks = {}

        # Fetch per-player PPA (replaces PFF film grades with a free objective metric)
        print("[cfbd] Fetching player PPA")
        try:
            ppa_map = fetch_cfbd_player_ppa(draft_year)
            print(f"[cfbd] PPA loaded for {len(ppa_map)} players")
        except Exception as exc:
            print(f"[cfbd] WARNING: PPA fetch failed ({exc}), continuing without PPA")
            ppa_map = {}

        # Collapse into per-player season lists keyed by canonical name.
        # The GP / PPA side maps arrive keyed by their own raw name
        # spellings, so re-key them through the same canonical function
        # before joining.
        gp_by_key = _rekey_by_canonical(games_played_map)
        ppa_by_key = _rekey_by_canonical(ppa_map)

        # Games played for alias-attached players arrives under the
        # payload name form (the box payloads file "Cameron Ward",
        # not "Cam Ward"): fold it into the prospect's key, his own
        # entries winning. Skipped when the payload key is itself
        # another prospect's exact key - two men's games share that
        # box name and cannot be separated (the two Thomases), so
        # those seasons honestly carry no GP rather than a merged
        # count. (The PPA map needs no such fold: the model never
        # reads the cfbd_*_ppa season fields.)
        if alias_map:
            run_keys = {canonical_prospect_key(p.get("name") or "")
                        for p in prospects or [] if p.get("name")}
            for payload_key, prospect_key in alias_map.items():
                if payload_key in run_keys:
                    continue
                extra = gp_by_key.get(payload_key)
                if not extra:
                    continue
                merged = dict(extra)
                merged.update(gp_by_key.get(prospect_key) or {})
                gp_by_key[prospect_key] = merged

        # Team games per (year, team) from the GP map: the denominator
        # for the fragment coverage gate below. Only available when
        # games played was fetched.
        team_games: Dict[int, Dict[str, int]] = {}
        if games_played_map:
            for yr in years:
                tg: Dict[str, int] = {}
                for name_key, rows in by_name.get(yr, {}).items():
                    gp = (gp_by_key.get(name_key) or {}).get(yr)
                    if not gp:
                        continue
                    team = next((r.get("team") for r in rows
                                 if r.get("team")), None)
                    tk = _team_key(team)
                    if tk:
                        tg[tk] = max(tg.get(tk, 0), gp)
                team_games[yr] = tg

        print("[cfbd] Building player season summaries")
        all_names: set = set()
        for yr in years:
            all_names.update(by_name[yr].keys())

        result: Dict[str, List[Dict]] = {}
        for name in all_names:
            try:
                seasons = []
                for yr in years:
                    rows = by_name.get(yr, {}).get(name, [])
                    if not rows:
                        continue
                    try:
                        gp = (gp_by_key.get(name) or {}).get(yr)
                        season_dict = _build_cfbd_season(rows, team_stats.get(yr, {}), yr, gp,
                                                         skip_sagarin=skip_sagarin)
                        dr_info = depth_ranks.get((name, yr), {})
                        season_dict["depth_rank"] = dr_info.get("depth_rank")
                        season_dict["position_group_size"] = dr_info.get("position_group_size")
                        # Fragment coverage gate: CFBD's FCS coverage
                        # is game-partial, so an FCS season whose GP
                        # covers an implausibly small share of the
                        # team's games is flagged partial instead of
                        # being silently stored as a complete season
                        # (the Robinson / Wentz stored shape). The
                        # stats stay as fetched; the flag marks the
                        # row for the repair pass to verify against
                        # Sports Reference before it is trusted.
                        gp_val = season_dict.get("games_played")
                        tg = team_games.get(yr, {}).get(
                            _team_key(season_dict.get("team")))
                        if (gp_val and tg and tg >= 8 and gp_val <= 2
                                and gp_val * 4 <= tg
                                and _school_competition_level(
                                    season_dict.get("team")) == "FCS"):
                            season_dict["partial_coverage"] = True
                        # Merge PPA data (free replacement for PFF film grades)
                        ppa_info = (ppa_by_key.get(name) or {}).get(yr, {})
                        if ppa_info:
                            season_dict["cfbd_passing_ppa"] = ppa_info.get("passing_ppa")
                            season_dict["cfbd_rushing_ppa"] = ppa_info.get("rushing_ppa")
                            season_dict["cfbd_receiving_ppa"] = ppa_info.get("receiving_ppa")
                            season_dict["cfbd_overall_ppa"] = ppa_info.get("overall_ppa")
                        seasons.append(season_dict)
                    except Exception as exc:
                        print(f"[cfbd] ERROR building season for '{name}' year {yr} - {type(exc).__name__}: {exc}")
                if seasons:
                    seasons.sort(key=lambda s: s["season"])
                    # `name` is already the canonical key (by_name was
                    # keyed through canonical_prospect_key, which applies
                    # CFBD_NAME_MAPPINGS), so it is the storage key as-is.
                    result[name] = seasons
            except Exception as exc:
                print(f"[cfbd] ERROR processing player '{name}' - {type(exc).__name__}: {exc}")

        print(f"[cfbd] COMPLETE: Loaded stats for {len(result)} players (draft class {draft_year})")

        # Targets parsed from CFBD play-by-play TEXT (/plays) by
        # fetch_cfbd_targets_from_plays: the structured "Target" stat type
        # is tagged on only a small subset of plays (verified 2026-10-13:
        # Ohio State vs Ball State had ~35 pass attempts but only 5 Target
        # rows, while Reception rows were complete at 31), and neither CFBD
        # nor ESPN box scores carry targets - so the old /plays/stats merge
        # (fetch_cfbd_targets) stays disconnected. Play text names the
        # intended receiver on nearly every pass play, and every parsed
        # game is validated against the box score (derived receptions must
        # match REC exactly, >= 85% of pass plays must name a receiver) or
        # discarded. Best-effort: skips silently when unavailable.
        try:
            teams_by_year: Dict[int, set] = {}
            for seasons in result.values():
                for s in seasons:
                    yr = s.get("season")
                    team = s.get("team")
                    if yr and team:
                        teams_by_year.setdefault(yr, set()).add(team)
            teams_by_year = {yr: sorted(teams) for yr, teams in teams_by_year.items()}
            targets_map = fetch_cfbd_targets_from_plays(
                draft_year, teams_by_year,
                time_budget_s=targets_time_budget_s)
            if targets_map:
                targets_by_key = _rekey_by_canonical(targets_map)
                merged = 0
                for name, seasons in result.items():
                    t_by_year = targets_by_key.get(name)
                    if not t_by_year:
                        continue
                    for s in seasons:
                        yr = s.get("season")
                        t = t_by_year.get(yr) if yr else None
                        if t:
                            # Totals from the targets fetch are stored+new
                            # (additive); only overwrite when it carries a
                            # value so a partial entry can never blank a stat.
                            if t.get("targets") is not None:
                                s["targets"] = t["targets"]
                            if t.get("target_share") is not None:
                                s["target_share"] = t["target_share"]
                            merged += 1
                print(f"[cfbd] Merged targets/target_share for {merged} player-seasons")
        except Exception as exc:
            print(f"[cfbd] Target merge failed - {type(exc).__name__}: {exc}")

        return result
        
    except Exception as exc:
        print(f"[cfbd] FAILED: Unexpected error fetching college stats for {draft_year} - {type(exc).__name__}: {exc}")
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Supplementary source 3 - ESPN athlete search  (no auth required)
# Provides: dateOfBirth → exact age at draft
#
# Endpoint: https://site.api.espn.com/apis/common/v3/search
#   ?query={name}&sport=football&type=athlete&limit=3
#
# Response shape (relevant portion):
#   { "results": [{ "contents": [{ "type": "athlete",
#                                   "displayName": "Travis Hunter",
#                                   "dateOfBirth": "2004-12-15",
#                                   "league": {"name": "College Football"}, ... }] }] }
#
# We match on normalized display name and pick the college-football entry when
# multiple sport entries are returned (e.g. the same name in NFL + CFB).
# ─────────────────────────────────────────────────────────────────────────────

_ESPN_SEARCH_URL = "https://site.api.espn.com/apis/common/v3/search"


_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


# ─────────────────────────────────────────────────────────────────────────────
# Age fallback - estimation from Sportradar experience field
# Used only when ESPN lookup fails.
# ─────────────────────────────────────────────────────────────────────────────

# Typical age at draft by college class (position-neutral)
_EXP_AGE: Dict[str, float] = {
    "SR":  22.7,   # 4-year senior; many are 22–23 at April draft
    "JR":  21.5,   # 3-year junior / early declare
    "SO":  20.5,   # 2-year sophomore (rare early declare)
    "FR":  19.5,   # true freshman (extremely rare)
}


def _estimate_age(experience: Optional[str], draft_year: int) -> Optional[float]:
    """
    Estimate age at the draft from Sportradar's experience field.
    Returns a float or None if experience is unknown.
    """
    if not experience:
        return None
    return _EXP_AGE.get(experience.upper())


# ─────────────────────────────────────────────────────────────────────────────
# Sportradar ingestion
# ─────────────────────────────────────────────────────────────────────────────

def _parse_height(raw) -> Optional[int]:
    """
    Convert height to total inches.
    Handles integer inches (74), '6-2', "6'2", '6 2'.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return int(raw)
    s = str(raw).strip().replace('"', '')
    for sep in ("-", "'", " "):
        if sep in s:
            parts = s.split(sep, 1)
            try:
                return int(parts[0]) * 12 + int(parts[1])
            except (ValueError, IndexError):
                logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
    try:
        return int(s)
    except ValueError:
        return None



def _parse_sportradar_prospect(raw: Dict, draft_year: int) -> Optional[Dict]:
    """
    Convert a single Sportradar Draft API prospect object to our normalized format.

    Actual Sportradar fields (Draft API v1):
        name, first_name, last_name - player name
        position                    - e.g. "WR", "RB"
        height                      - integer, total inches
        weight                      - integer, pounds
        team_name                   - college team name string
        conference                  - object: {name, alias}
        experience                  - "SR" / "JR" / "SO" / "FR"
        birth_place                 - city/state string e.g. "Suwanee, GA, USA"
        top_prospect                - boolean

    NOT present: age/DOB, combine measurements, college stats.
    Those come from the seed dataset when a name match is found.
    """
    try:
        name = (
            raw.get("name") or
            " ".join(filter(None, [raw.get("first_name"), raw.get("last_name")]))
        ).strip()
        if not name:
            print(f"[sportradar] Skipping prospect: no name found (raw keys: {list(raw.keys())})")
            return None

        position = (raw.get("position") or "").upper()

        # Fullbacks are running backs for this pipeline; a prospect
        # listed FB must still seed (as RB) or he never exists here.
        if position == "FB":
            position = "RB"

        # Filter to only include QB, RB, WR, TE positions
        if position not in {"QB", "RB", "WR", "TE"}:
            return None
        
        school = raw.get("team_name")

        conf_obj = raw.get("conference") or {}
        conference = conf_obj.get("name") if isinstance(conf_obj, dict) else conf_obj

        # birth_place is "City, ST, USA" - no DOB available from this endpoint
        birth_place = raw.get("birth_place") or ""
        state = None
        if birth_place:
            parts = [p.strip() for p in birth_place.split(",")]
            if len(parts) >= 2:
                state = parts[1]   # e.g. "GA"

        height = _safe_int(raw.get("height"))
        weight = _safe_int(raw.get("weight"))
        experience = raw.get("experience")

        return {
            "player_id":        f"ROOKIE_{draft_year}_{_slug(name)}",
            "name":             name,
            "position":         position,
            "school":           school,
            "age":              None,   # filled from combine or estimated from experience
            "height_inches":    height,
            "weight_lbs":       weight,
            "state":            state,
            "draft_class_year": draft_year,
            "early_declare":    False,
            "seasons":          [],     # filled from CFBD stats or seed
            "athleticism":      {},     # filled from NFLVerse combine or seed
            "source":           "sportradar",
            # Internal fields used during merge - stripped before normalization
            "_conference":      conference,
            "_experience":      experience,  # SR/JR/SO/FR for age estimation
        }
    except Exception as exc:
        print(f"[sportradar] ERROR parsing prospect: {raw.get('name', 'UNKNOWN')} - {type(exc).__name__}: {exc}")
        return None


def fetch_sportradar_prospects(draft_year: int) -> List[Dict[str, Any]]:
    """
    Fetch the full NFL prospect list for `draft_year` from Sportradar.

    Endpoint: GET /draft/nfl/{access_level}/v1/en/{year}/prospects.json
    Returns a list of partially-normalized prospect dicts (bio only).
    Age, combine, and stats are not provided by this endpoint and must be
    merged from the seed dataset or other sources.
    """
    print(f"[sportradar] Starting prospect fetch for draft year {draft_year}")
    print(f"[sportradar] API key present: {'YES' if SPORTRADAR_KEY else 'NO'}")
    print(f"[sportradar] Access level: {SPORTRADAR_ACCESS}")
    
    if not SPORTRADAR_KEY:
        print("[sportradar] FAILED: No SPORTRADAR_API_KEY set - cannot fetch prospects")
        return []

    if SPORTRADAR_ACCESS == "trial":
        # Verified 2026-10-09: trial keys get 403 on the draft-prospects
        # endpoint, even for completed drafts. Skip the doomed call.
        print("[sportradar] SKIP: trial access has no draft-prospects endpoint - using seed data")
        return []

    try:
        data = _sportradar_get(f"{draft_year}/prospects.json")
    except Exception as exc:
        print(f"[sportradar] FAILED: Unexpected error fetching prospects for {draft_year} - {type(exc).__name__}: {exc}")
        return []
        
    if not data:
        print(f"[sportradar] FAILED: No data returned for {draft_year} - API may be down or key invalid")
        return []

    raw_list = data.get("prospects") or (data if isinstance(data, list) else [])
    if not raw_list:
        print(f"[sportradar] FAILED: Empty prospects list for {draft_year} - response format may have changed")
        print(f"[sportradar] Response keys: {list(data.keys()) if isinstance(data, dict) else 'N/A (not dict)'}")
        return []

    print(f"[sportradar] Processing {len(raw_list)} raw prospects from API")
    results = []
    filtered_count = 0
    parse_errors = 0
    
    for i, raw in enumerate(raw_list):
        try:
            prospect = _parse_sportradar_prospect(raw, draft_year)
            if prospect:
                results.append(prospect)
            else:
                filtered_count += 1
        except Exception as exc:
            print(f"[sportradar] ERROR parsing prospect at index {i} - {type(exc).__name__}: {exc}")
            parse_errors += 1
        
        if (i + 1) % 100 == 0:
            print(f"[sportradar] Processed {i + 1}/{len(raw_list)} raw prospects ({len(results)} kept, {filtered_count} filtered, {parse_errors} errors)")

    print(f"[sportradar] COMPLETE: {len(results)} prospects for {draft_year} (filtered {filtered_count} non-QB/RB/WR/TE, {parse_errors} parse errors)")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Curated seed dataset
# Each entry represents one prospect with multi-year production.
# Stats are approximate/historical for illustration; replace with live CFBD data
# when CFBD_API_KEY is configured.
#
# Weights:  production (per-game), efficiency, context are what matter to the model.
# The seed focuses on the 2026 draft class (active as of April 2026).
# 2025 class data is included as the "prior year" class.
# ─────────────────────────────────────────────────────────────────────────────


def fetch_cfbd_targets(
    draft_year: int,
    teams_by_year: Dict[int, List[str]],
    adopt_stored: bool = True,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """
    Target counts + target share from CFBD play-by-play stats (free, no PFF).

    Week-incremental, same discipline as the games-played fetch:
    rookie_stat_fetched_weeks (kind='targets', tracked per team) records which
    (season, week, team) slices are already folded into the stored totals, so
    a run fetches only unprocessed weeks and ADDS their counts.  Weeks are
    disjoint, so written totals are always stored + new, never a partial
    slice; a run with zero new weeks returns the stored totals unchanged.

    - Current season: per-week fetches (/plays/stats accepts a week param),
      capped at the estimated current week.  A team-week that comes back
      empty at that boundary is left unmarked and retried next run.
    - Past seasons are final, so one season-level call per team is exact:
      fetched that way once, then all weeks are marked.  Stored totals with
      no tracking (legacy) are adopted instead of re-fetched; one
      season-level call per team then only establishes the share denominator.

    Team target totals (the share denominator) persist in
    rookie_targets_team_totals so incremental runs add to them.

    Returns {name_lower: {year: {"targets": int, "target_share": float, "team": str}}}.
    Returns {} on any failure - the pipeline continues without targets
    (the model falls back to receptions-based proxies).

    Args:
        draft_year: The draft class year (for logging)
        teams_by_year: {season_year: [team names]} - teams to fetch per season
        adopt_stored: When False (standalone backfill), never adopt stored
            totals: fetch complete data for every requested season/team so
            players whose stored targets are missing actually get filled.
    """
    if not CFBD_KEY or not teams_by_year:
        if not CFBD_KEY:
            print("[targets] No CFBD_API_KEY - skipping")
        return {}

    try:
        types = _cfbd_get("/plays/stats/types", retries=2) or []
        print(f"[targets] Got {len(types)} stat types from API")
    except Exception as exc:
        print(f"[targets] stat-types lookup failed - {type(exc).__name__}: {exc}")
        return {}
    target_type_id = None
    for t in types:
        tname = str(t.get("name") or t.get("statType") or t.get("stat_type") or "").lower()
        if "target" in tname:
            target_type_id = t.get("id") or t.get("statTypeId") or t.get("stat_type_id")
            print(f"[targets] using stat type '{t.get('name')}' (id={target_type_id})")
            break
    if not target_type_id:
        print("[targets] no targets stat type in /plays/stats/types - skipping")
        print(f"[targets] Available types: {[str(t.get('name'))[:30] for t in types[:10]]}")
        return {}

    def _fetch_rows(season_year: int, team: str, week: Optional[int] = None):
        """One /plays/stats call; None signals an API failure (retry later)."""
        params: Dict[str, Any] = {"year": season_year, "team": team,
                                  "statTypeId": target_type_id}
        if week is not None:
            params["week"] = week
        try:
            return _cfbd_get("/plays/stats", params, retries=2)
        except Exception as exc:
            print(f"[targets] {team} {season_year} failed - {type(exc).__name__}: {exc}")
            return None

    def _aggregate(rows) -> Tuple[Dict[str, int], int]:
        by_athlete: Dict[str, int] = {}
        team_total = 0
        for r in rows or []:
            name = str(
                r.get("athleteName") or r.get("athlete") or r.get("player") or r.get("name") or ""
            ).strip()
            count = _safe_int(r.get("stat") or r.get("count") or r.get("value")) or 0
            if not name or count <= 0:
                continue
            by_athlete[name.lower()] = by_athlete.get(name.lower(), 0) + count
            team_total += count
        return by_athlete, team_total

    today = _today()
    seasons = sorted(teams_by_year)
    stored = _get_existing_targets(draft_year, seasons)
    tracked = _get_fetched_weeks("targets", seasons)
    baselines = _get_team_targets_baselines(seasons)
    result: Dict[str, Dict[int, Dict[str, Any]]] = {}

    def _put(name: str, season_year: int, targets: int, team: str) -> None:
        denom = baselines.get((season_year, team), 0)
        result.setdefault(name, {})[season_year] = {
            "targets": targets,
            "target_share": round(targets / denom, 4) if denom else 0.0,
            "team": team,
        }

    def _seed_stored(season_year: int) -> None:
        """Return stored totals unchanged (zero-new-weeks no-op path)."""
        for name, yrs in stored.items():
            entry = yrs.get(season_year)
            if entry:
                _put(name, season_year, entry["targets"], entry.get("team") or "")

    def _establish_denominator(season_year: int, team: str) -> None:
        """One season-level call whose only job is the share denominator."""
        rows = _fetch_rows(season_year, team)
        if rows is not None:
            _, team_total = _aggregate(rows)
            baselines[(season_year, team)] = team_total
            _record_team_targets(season_year, team, team_total)

    for season_year in seasons:
        teams = sorted(set(teams_by_year[season_year]))
        if not teams:
            continue
        candidates = _candidate_weeks(season_year, today)
        season_tracked = tracked.get(season_year, {})
        has_stored = any(season_year in yrs for yrs in stored.values())
        print(f"[targets] Fetching {season_year} for {len(teams)} teams")

        if season_year < today.year:
            # ── Finished season: season-level fetch is exact and cheap ──
            all_done = bool(candidates) and adopt_stored and all(
                set(candidates) <= season_tracked.get(t, set()) for t in teams)
            if all_done:
                _seed_stored(season_year)
                continue
            if adopt_stored and not season_tracked and has_stored:
                # Bootstrap: adopt stored totals; never re-fetch player data.
                for team in teams:
                    _establish_denominator(season_year, team)
                    _mark_weeks_fetched("targets", season_year, team, candidates)
                _seed_stored(season_year)
                continue
            for team in teams:
                rows = _fetch_rows(season_year, team)
                if rows is None:
                    continue  # failure: leave unmarked, retried next run
                by_athlete, team_total = _aggregate(rows)
                baselines[(season_year, team)] = team_total
                _record_team_targets(season_year, team, team_total)
                _mark_weeks_fetched("targets", season_year, team, candidates)
                for name, tgts in by_athlete.items():
                    _put(name, season_year, tgts, team)
            continue

        # ── Current season: per-week incremental per team ──
        if adopt_stored and not season_tracked and has_stored:
            # Bootstrap: adopt stored totals; establish denominators only.
            for team in teams:
                _establish_denominator(season_year, team)
                _mark_weeks_fetched("targets", season_year, team, candidates)
            _seed_stored(season_year)
            continue

        est = _estimated_current_week(today)
        additions: Dict[str, Tuple[int, str]] = {}   # name → (added targets, team)
        for team in teams:
            # Backfill mode (adopt_stored=False) ignores prior tracking and
            # stored baselines: it fetches every candidate week so the totals
            # it produces are complete, never a partial slice.
            done = set(season_tracked.get(team, set())) if adopt_stored else set()
            weeks_to_fetch = [w for w in candidates if w not in done]
            if not weeks_to_fetch:
                continue
            fetched_ok: List[int] = []
            new_team_total = 0
            team_complete = True
            for week in weeks_to_fetch:
                rows = _fetch_rows(season_year, team, week=week)
                if rows is None:
                    team_complete = False
                    continue  # failure: leave this team-week unmarked
                if not rows:
                    # Empty team-week (bye / no data): record it only when it
                    # is strictly before the current-week boundary; at the
                    # boundary it may simply not have been played yet.
                    if week < est:
                        fetched_ok.append(week)
                    else:
                        team_complete = False
                    continue
                fetched_ok.append(week)
                wk_athletes, wk_total = _aggregate(rows)
                for n, c in wk_athletes.items():
                    prev_add, _ = additions.get(n, (0, team))
                    additions[n] = (prev_add + c, team)
                new_team_total += wk_total
                time.sleep(0.15)   # light rate-limiting between calls
            if not adopt_stored and not team_complete:
                # Backfill must never write a partial slice as a season
                # total: drop this team's additions entirely.
                additions = {n: v for n, v in additions.items() if v[1] != team}
                new_team_total = 0
            if fetched_ok and (adopt_stored or team_complete):
                # In backfill mode an incomplete team's weeks stay unmarked:
                # nothing was persisted from them, so normal runs must still
                # treat them as unprocessed.
                _mark_weeks_fetched("targets", season_year, team, fetched_ok)
            if new_team_total:
                team_base = baselines.get((season_year, team), 0) if adopt_stored else 0
                team_total_all = team_base + new_team_total
                baselines[(season_year, team)] = team_total_all
                _record_team_targets(season_year, team, team_total_all)

        # Merge: stored totals for everyone, additions on top for players
        # with newly fetched weeks.  Nothing fetched → totals identical to
        # what is already stored (pure no-op, never zeros).  Backfill mode
        # skips the stored base entirely: its totals come from the complete
        # fetch above.
        if adopt_stored:
            _seed_stored(season_year)
        for name, (add, team) in additions.items():
            base = ((stored.get(name, {}).get(season_year) or {}).get("targets", 0)
                    if adopt_stored else 0)
            _put(name, season_year, base + add, team)

    total_athletes = len(result)
    print(f"[targets] collected targets for {total_athletes} athletes across {len(teams_by_year)} seasons")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Targets parsed from play-by-play TEXT (/plays), validated per game
#
# The structured sources are all dead ends for college targets (verified
# 2026-10-13): the /plays/stats "Target" stat type is tagged on only a small
# subset of plays (~5 of ~35 attempts in Ohio State vs Ball State), CFBD box
# scores (/games/players) have no targets stat type, and ESPN college box
# scores omit targets too.  Play TEXT, however, names the intended receiver
# on nearly every pass play:
#   completion:  "... pass complete short right to #32 I.West caught at ..."
#   incomplete:  "... pass incomplete short middle to #89 N.Lautar thrown ..."
# Receiver identity in the text is "#<jersey> <FirstInitial>.<LastName>".
# Because text parsing can silently lie, every game is VALIDATED before its
# targets are used (see fetch_cfbd_targets_from_plays): derived receptions
# must equal the box-score REC line exactly, and >= 85% of the team's pass
# plays must name their receiver, or the game is discarded entirely.
# ─────────────────────────────────────────────────────────────────────────────

_PLAY_TARGET_MIN_COVERAGE = 0.85

# Finished-season coverage fallback floor (see _validate_game): a feed
# that records incompletions without naming a target ("QB pass
# incomplete") can push a sound parse's named coverage well under the
# gate; for a FINISHED season the exact box-score REC equality is the
# stronger proof and may override the gate - but never below this
# floor, so a degenerate payload cannot ride a coincidental match.
_PLAY_TARGET_COVERAGE_FLOOR = 0.5

# Scoring-summary lines ride along in /plays payloads in a different format
# ("Legend Bey 25 Yd pass from Luke Fahey (Connor Hawkins Kick)").  They are
# never counted as plays outright: live verification (Ohio State 2026) showed
# some completions exist ONLY as a summary line (the detailed entry is
# missing), while others duplicate a detailed entry.  So summary PASS lines
# are collected as per-player CANDIDATES and used only to fill the gap
# between derived receptions and the box score, capped at the box total
# (see _validate_game) - never beyond it, so a duplicate can never overshoot.
_SCORING_SUMMARY_RE = re.compile(r"\bYd\s+(?:pass|run)\s+from\b", re.IGNORECASE)
_SCORING_SUMMARY_PASS_RE = re.compile(
    r"^\s*(.+?)\s+\d+\s+Yd\s+pass\s+from\b", re.IGNORECASE)

# Anchored on the pass verb so the parenthetical tackler "(#2 Q.Scandrett)"
# can never be mistaken for the receiver: the receiver is the FIRST
# "to #<jersey> <I>.<Name>" after "pass complete|incomplete", before any "(".
_PLAY_TARGET_JERSEY_RE = re.compile(
    r"pass\s+(?:complete|incomplete)\b[^()]*?"
    r"(?:\bto|\bintended\s+for)\s+#(\d+)\s+([A-Za-z])\."
    r"([A-Za-z][A-Za-z'.\-]*(?:\s+[A-Za-z][A-Za-z'.\-]*){0,2})",
    re.IGNORECASE,
)
# Fallback for texts that name the receiver without a jersey number.
_PLAY_TARGET_NAME_RE = re.compile(
    r"pass\s+(?:complete|incomplete)\b[^()]*?\bto\s+"
    r"([A-Z][a-zA-Z'\-]+)\s+([A-Z][a-zA-Z'\-]+)",
)


def _norm_last_name(raw: str) -> str:
    """'St. Clair' -> 'stclair'; 'Thompson Jr.' -> 'thompson'."""
    tokens = re.findall(r"[A-Za-z]+", raw or "")
    while tokens and tokens[-1].lower() in _NAME_SUFFIXES:
        tokens.pop()
    return "".join(tokens).lower()


def _canonical_name_key(name: str) -> Tuple[str, str]:
    """
    Validation-only comparison key: (first-name initial, normalized surname
    with suffix tokens stripped).  The box score and the roster do not always
    spell a player the same way (box "Max LeBlanc" vs roster "Maxence
    LeBlanc"), so derived-vs-box REC counts are compared on this key, summed
    per key on both sides - two players sharing a key are summed together,
    never mismatched against each other.  Stored data keeps full names.
    """
    tokens = re.findall(r"[A-Za-z]+", str(name or "").lower())
    while tokens and tokens[-1] in _NAME_SUFFIXES:
        tokens.pop()
    if not tokens:
        return ("", "")
    last = _norm_last_name(" ".join(tokens[1:])) if len(tokens) > 1 else tokens[0]
    return (tokens[0][0], last)


def _canon_sums(counts: Dict[str, int]) -> Dict[Tuple[str, str], int]:
    """Sum a {full_name: n} dict onto canonical comparison keys."""
    out: Dict[Tuple[str, str], int] = {}
    for n, c in counts.items():
        k = _canonical_name_key(n)
        out[k] = out.get(k, 0) + c
    return out


def _build_roster_maps(roster_rows) -> Tuple[Dict, Dict, Set[str]]:
    """
    Receiver-resolution maps for ONE team-season from CFBD /roster rows:
    - by_jersey: {(jersey, last_norm, first_initial): name_lower}
    - by_name:   {(last_norm, first_initial): name_lower} - kept only where
      the key is unique on the roster (ambiguous keys are dropped)
    - all_names: every roster player's name_lower (box-score fallback use)
    """
    by_jersey: Dict[Tuple[int, str, str], str] = {}
    counts: Dict[Tuple[str, str], int] = {}
    names: Dict[Tuple[str, str], str] = {}
    all_names: Set[str] = set()
    for row in roster_rows or []:
        first = str(row.get("firstName") or "").strip()
        last = str(row.get("lastName") or "").strip()
        if not first or not last:
            continue
        name_lower = f"{first} {last}".lower()
        all_names.add(name_lower)
        last_norm = _norm_last_name(last)
        initial = first[0].lower()
        if not last_norm or not initial:
            continue
        jersey = _safe_int(row.get("jersey"))
        if jersey is not None:
            by_jersey[(jersey, last_norm, initial)] = name_lower
        key = (last_norm, initial)
        counts[key] = counts.get(key, 0) + 1
        names[key] = name_lower
    by_name = {k: v for k, v in names.items() if counts[k] == 1}
    return by_jersey, by_name, all_names


def _resolve_receiver(jersey, initial, last_span, by_jersey, by_name,
                      first_full=None, roster_names=None) -> Optional[str]:
    """
    Resolve a parsed receiver mention to a roster name_lower, or None.

    `last_span` is the raw text captured after the initial - up to 3 tokens
    that may include trailing play words ("West caught at ...").  Progressively
    shorter surname candidates are tried against the roster maps, longest
    first, so multi-token surnames ("St. Clair") win over their first token.

    When the play text carried the receiver's FULL first name (the
    no-jersey text form, "pass complete to Kaleb Jackson"), an exact
    full-name roster hit wins first: two teammates can share a surname
    AND a first initial (LSU 2023: Kaleb and Kylin Jackson), which makes
    the (surname, initial) map unusable for both, while the text itself
    was never ambiguous.
    """
    if not initial:
        return None
    initial = str(initial).lower()
    tokens = re.findall(r"[A-Za-z][A-Za-z'.\-]*", last_span or "")
    if first_full and roster_names:
        first = str(first_full).strip().lower()
        for k in range(len(tokens), 0, -1):
            cand = f"{first} {' '.join(tokens[:k])}".lower()
            if cand in roster_names:
                return cand
    jersey_int = _safe_int(jersey) if jersey is not None else None
    for k in range(len(tokens), 0, -1):
        last_norm = _norm_last_name(" ".join(tokens[:k]))
        if not last_norm:
            continue
        if jersey_int is not None:
            hit = by_jersey.get((jersey_int, last_norm, initial))
            if hit:
                return hit
        hit = by_name.get((last_norm, initial))
        if hit:
            return hit
    return None


def _summary_receiver_name(text, by_jersey, by_name, all_names) -> Optional[str]:
    """
    Receiver name_lower for a scoring-summary PASS line ("Legend Bey 25 Yd
    pass from Luke Fahey ..."), or None when the line is not a pass summary
    or the receiver cannot be resolved to this team's roster.  Summary lines
    carry the FULL name (no jersey/initial abbreviation), so resolution is
    an exact full-name hit first, then the (surname, initial) roster map.
    """
    m = _SCORING_SUMMARY_PASS_RE.match(text or "")
    if not m:
        return None
    raw = " ".join(m.group(1).split()).lower()
    if raw in (all_names or set()):
        return raw
    tokens = re.findall(r"[A-Za-z][A-Za-z'.\-]*", m.group(1))
    if len(tokens) < 2:
        return None
    return _resolve_receiver(None, tokens[0][0], " ".join(tokens[1:]),
                             by_jersey, by_name)


def _play_text(play: Dict[str, Any]) -> str:
    return str(play.get("playText") or play.get("play_text") or "")


def _play_offense(play: Dict[str, Any]) -> str:
    for key in ("offense", "offenseTeam", "offense_team"):
        v = play.get(key)
        if v:
            return str(v).strip()
    return ""


def _pass_attempt_info(play: Dict[str, Any]):
    """
    Classify one /plays row.

    Returns (is_pass_attempt, is_completion, receiver_mention) where
    receiver_mention is (jersey|None, first_initial, last_name_span,
    full_first_name|None) or None when the play names no receiver
    (thrown away, intercepted, ...).  The full first name is carried
    only by the no-jersey text form, which spells it out.
    Scoring-summary lines and non-pass plays return (False, False, None).
    """
    text = _play_text(play)
    if not text or _SCORING_SUMMARY_RE.search(text):
        return (False, False, None)
    tl = text.lower()
    ptype = str(play.get("playType") or play.get("play_type") or "").lower()
    verb = None
    if "pass complete" in tl:
        verb = "complete"
    elif "pass incomplete" in tl:
        verb = "incomplete"
    elif "pass intercepted" in tl or ptype == "interception":
        verb = "intercepted"
    if verb is None and "pass" not in ptype:
        return (False, False, None)
    mention = None
    if verb in ("complete", "incomplete"):
        m = _PLAY_TARGET_JERSEY_RE.search(text)
        if m:
            mention = (_safe_int(m.group(1)), m.group(2), m.group(3), None)
        else:
            m2 = _PLAY_TARGET_NAME_RE.search(text)
            if m2:
                mention = (None, m2.group(1)[0], m2.group(2), m2.group(1))
    return (True, verb == "complete", mention)


# ── Target zones: where a receiver's targets come from ─────────────
# Each targeted play in a VALIDATED game (see fetch_cfbd_targets_from_
# plays) is also classified into a depth x direction cell for the
# prospect profile's target map.  Direction comes from the play text's
# own descriptor ("pass complete short left to ...").  Depth comes
# from air yards when derivable - line of scrimmage from the play's
# yardsToGoal, target point from the "caught at" / "thrown to" yard
# line in the text - else from the descriptor (short -> short, screen
# -> behind, deep -> deep).  A target that yields neither is simply
# not classified: it still counts in the game's target total, and the
# gap between classified and total is reported as coverage, never
# papered over.  Per game, sum(zone targets) + unclassified == derived
# targets for every player (the summary-line fill in _validate_game
# adds targets with no play location, so it lands in the unclassified
# remainder by construction).
_TARGET_ZONE_DEPTHS = ("deep", "intermediate", "short", "behind")
_TARGET_ZONE_DIRECTIONS = ("left", "middle", "right")

_ZONE_DESCRIPTOR_RE = re.compile(
    r"pass\s+(?:complete|incomplete)\b[^()]*?"
    r"\b(short|deep|screen)\s+(left|middle|right)\b",
    re.IGNORECASE,
)
_ZONE_TARGET_POINT_RE = re.compile(
    r"\b(?:caught at|thrown to)\s+([A-Za-z]+?)(\d{1,2})\b",
    re.IGNORECASE,
)


def _zone_abbr_side(abbr, offense, defense):
    """
    Which team's goal line a text yard-line abbreviation ("Maryla44")
    references: "offense", "defense", or None when it matches neither
    team unambiguously.  CFBD abbreviations are the squished team name
    truncated ("Maryla" for Maryland, "OhioSt" for Ohio State), so a
    prefix test on the letters-only name is the honest match; a prefix
    of BOTH names is ambiguous and resolves to None.
    """
    a = re.sub(r"[^a-z]", "", str(abbr or "").lower())
    if len(a) < 3:
        return None
    hits = []
    for side, name in (("offense", offense), ("defense", defense)):
        squished = re.sub(r"[^a-z]", "", str(name or "").lower())
        if squished and squished.startswith(a):
            hits.append(side)
    return hits[0] if len(hits) == 1 else None


def _play_air_yards(play):
    """
    Air yards of one pass play, or None when not derivable: the play's
    yardsToGoal is the line of scrimmage in yards to the defense's
    goal; the text's target point ("caught at Maryla44") converts to
    the same frame (an offense-side yard line flips through 100).
    """
    raw = play.get("yardsToGoal")
    try:
        ytg = float(raw) if raw is not None else None
    except (TypeError, ValueError):
        ytg = None
    if ytg is None:
        return None
    m = _ZONE_TARGET_POINT_RE.search(_play_text(play))
    if not m:
        return None
    side = _zone_abbr_side(m.group(1), _play_offense(play),
                           play.get("defense"))
    if side is None:
        return None
    v = int(m.group(2))
    target_y2g = v if side == "defense" else 100 - v
    return ytg - target_y2g


def _is_receiving_td(play) -> bool:
    """
    True when a completed pass play scored, on the feed's own
    signals: typed "Passing Touchdown" or flagged scoring.  The
    play TEXT is deliberately not a signal - a TD nullified by
    penalty still reads "... to the Mich00 TOUCHDOWN nullified by
    penalty" while the feed types it "Penalty" with scoring false
    (real Ohio State-Michigan 2026 payload), and the box score
    sides with the feed.
    """
    ptype = str(play.get("playType") or play.get("play_type") or "").lower()
    if ptype == "passing touchdown":
        return True
    return bool(play.get("scoring"))


def _classify_target_zone(play):
    """
    (depth, direction) for one targeted play, or None when the play
    text carries no direction descriptor (the cell cannot be placed).
    Air yards decide depth when derivable; the descriptor is the
    fallback.  Buckets: behind (<0), short (0-9), intermediate
    (10-19), deep (20+).
    """
    m = _ZONE_DESCRIPTOR_RE.search(_play_text(play))
    if not m:
        return None
    descriptor = m.group(1).lower()
    direction = m.group(2).lower()
    air = _play_air_yards(play)
    if air is not None:
        depth = ("behind" if air < 0 else
                 "short" if air < 10 else
                 "intermediate" if air < 20 else "deep")
    elif descriptor == "deep":
        depth = "deep"
    elif descriptor == "screen":
        depth = "behind"
    else:
        depth = "short"
    return (depth, direction)


# Rush direction (the run map): the detailed CFBD rush text names a
# direction word directly after "rush" - "rush middle", "rush left",
# "rush right", and the gap-suffixed forms "rush left guard",
# "rush right tackle", "rush left end" (the direction is the first
# word; the gap word is NOT read - it appears inconsistently across
# text forms, so a guard/tackle/end split is not honestly derivable
# and is never attempted).  "middle" is the interior bucket.  A rush
# with no direction word (the scoring-summary form "Bo Jackson 25 Yd
# Run" carries none) stays unclassified: per player per game,
# classified + unclassified == derived carries, always.
_RUSH_DIRECTION_RE = re.compile(
    r"\brush\s+(?:up\s+the\s+)?(left|middle|right)\b",
    re.IGNORECASE,
)


def _classify_rush_direction(play):
    """
    "left" / "middle" / "right" for one rush play, or None when the
    play text carries no direction word after "rush".
    """
    m = _RUSH_DIRECTION_RE.search(_play_text(play))
    if not m:
        return None
    return m.group(1).lower()


# ── Play-by-play derived metrics: usage, air/YAC, script, chunk ────
# The same validated games that produce target counts and zone
# splits also carry everything these aggregates need, in the play
# rows themselves: yardsToGoal (line of scrimmage), down, the feed's
# own offense/defense score fields, and yardsGained.  Conventions,
# all counted - never estimated:
#   * Red zone: yardsToGoal <= 20 (the ball snapped at the 20 is the
#     first red-zone yard line); inside the 5: yardsToGoal <= 5.
#   * Carries are the plays the feed types as Rush / Rushing
#     Touchdown, rusher resolved to the roster like a receiver.  A
#     carry that ends in a fumble recovery can be typed by its
#     recovery instead - the feed's classification stands, it is not
#     adjusted.  Sacks are typed separately by the feed (a pass play
#     by design) and are not carries here.
#   * Air yards come from _play_air_yards (the zone build's target
#     point derivation).  A completion with no derivable target
#     point - including scoring-summary completions, which exist
#     only as a summary line - is EXCLUDED from the air/YAC split
#     and counted in air_excluded; its yards still count toward the
#     receiving totals and the chunk lists, because the completion
#     itself is real (the box-score fill in _validate_game proves
#     the same completions against REC).
#   * Splits (red zone, third down, script) describe DETAILED plays
#     only: a summary-line completion has no down/field-position
#     attribution in the parse, so it lands in none of them.
#   * Game script reads the play's own offenseScore/defenseScore
#     (the score state at the play, from the offense's perspective).
#     A play missing either field counts in the script_missing
#     remainder, never guessed.
# Per player per game the invariants hold by construction:
#   tgt_rz + tgt_non_rz == plays_targets (detailed targets),
#   tgt_lead + tgt_trail + tgt_tied + tgt_script_missing ==
#     plays_targets, and the same shapes for carries;
#   air_classified + air_excluded == detailed completions +
#     summary completions.
_RUSH_JERSEY_RE = re.compile(
    r"#(\d+)\s+([A-Za-z])\."
    r"([A-Za-z][A-Za-z'.\-]*(?:\s+[A-Za-z][A-Za-z'.\-]*){0,2})"
    r"\s+rush\b",
    re.IGNORECASE,
)
_RUSH_NAME_RE = re.compile(
    r"\b([A-Z][a-zA-Z'\-]+)\s+([A-Z][a-zA-Z'\-]+)\s+rush\b")
_SCORING_SUMMARY_RUSH_RE = re.compile(
    r"^\s*(.+?)\s+\d+\s+Yd\s+Run\b", re.IGNORECASE)

# NCAA box-score accounting the play parse deliberately does NOT
# mirror in its carry counters, reconciled exactly per player in
# _validate_rush_players instead: the box counts a sack as a rushing
# attempt for the sacked QB (real form, Ohio State vs Miami 2025:
# playType "Sack", "#10 J.Sayin sacked for loss of 10 yards ..." -
# Sayin's box line for that game is exactly his 5 sacks, 5 CAR for
# -42 YDS), and credits kneel-downs to a "Team" pseudo-rusher (real
# form: playType "Rush", "Kneel down by #11 C.Beck at MIA30 for
# loss of 1 yard" - Miami's box " Team" line is exactly Beck's two
# kneels, 2 CAR for -2 YDS).  Both play kinds are identifiable in
# the play data itself, so the derivation counts them in their own
# buckets (never as carries: the PBP conventions above stand) and
# the rush gate folds them back onto the box's terms.
_SACK_JERSEY_RE = re.compile(
    r"#(\d+)\s+([A-Za-z])\."
    r"([A-Za-z][A-Za-z'.\-]*(?:\s+[A-Za-z][A-Za-z'.\-]*){0,2})"
    r"\s+sacked\b",
    re.IGNORECASE,
)
_SACK_NAME_RE = re.compile(
    r"\b([A-Z][a-zA-Z'\-]+)\s+([A-Z][a-zA-Z'\-]+)\s+sacked\b")
_KNEEL_JERSEY_RE = re.compile(
    r"kneel\s+down\s+by\s+#(\d+)\s+([A-Za-z])\."
    r"([A-Za-z][A-Za-z'.\-]*(?:\s+[A-Za-z][A-Za-z'.\-]*){0,2})",
    re.IGNORECASE,
)

# Per-player counters a single game can produce (composition-level
# fields - games_covered and the team denominators - live on the
# composed row, not here).
_PBP_PLAY_KEYS = tuple(
    k for k in _PBP_COUNTER_KEYS
    if k not in ("games_covered", "team_tgt_rz", "team_car_rz",
                 "team_tgt_3rd", "team_car_3rd"))


def _pbp_entry(pbp: Dict[str, Dict[str, Any]], name: str) -> Dict[str, Any]:
    entry = pbp.get(name)
    if entry is None:
        entry = {k: 0 for k in _PBP_PLAY_KEYS}
        entry["rec_top"] = []
        entry["rush_top"] = []
        pbp[name] = entry
    return entry


def _script_state(play) -> Optional[str]:
    """"lead" / "trail" / "tied" for the offense on one play, from
    the feed's own score fields; None when either is absent."""
    off = play.get("offenseScore")
    dfn = play.get("defenseScore")
    if off is None or dfn is None:
        return None
    try:
        off = float(off)
        dfn = float(dfn)
    except (TypeError, ValueError):
        return None
    if off > dfn:
        return "lead"
    if off < dfn:
        return "trail"
    return "tied"


def _resolve_rusher(play, by_jersey, by_name, roster_names) -> Optional[str]:
    """
    Rusher name_lower for one rush play, or None.  The detailed text
    form ("#25 B.Jackson rush middle for ...") resolves through the
    same roster maps as a receiver; the scoring-summary form ("Bo
    Jackson 25 Yd Run ...") resolves by full name, exactly like a
    summary completion; a bare full-name form is the last resort.
    """
    text = _play_text(play)
    if not text:
        return None
    m = _RUSH_JERSEY_RE.search(text)
    if m:
        return _resolve_receiver(
            _safe_int(m.group(1)), m.group(2), m.group(3),
            by_jersey, by_name, roster_names=roster_names)
    m = _SCORING_SUMMARY_RUSH_RE.match(text)
    if m:
        raw = " ".join(m.group(1).split()).lower()
        if raw in (roster_names or set()):
            return raw
        tokens = re.findall(r"[A-Za-z][A-Za-z'.\-]*", m.group(1))
        if len(tokens) >= 2:
            return _resolve_receiver(
                None, tokens[0][0], " ".join(tokens[1:]),
                by_jersey, by_name)
        return None
    m = _RUSH_NAME_RE.search(text)
    if m:
        return _resolve_receiver(
            None, m.group(1)[0], m.group(2), by_jersey, by_name,
            first_full=m.group(1), roster_names=roster_names)
    return None


def _resolve_sacked(play, by_jersey, by_name, roster_names) -> Optional[str]:
    """
    Name_lower of the player sacked on one play, or None.  The real
    CFBD text form is the jersey form ("Shotgun #10 J.Sayin sacked
    for loss of 10 yards to the OSU17 (#3 A.Mesidor)"); a bare
    full-name form is the fallback, mirroring _resolve_rusher.
    """
    text = _play_text(play)
    if not text:
        return None
    m = _SACK_JERSEY_RE.search(text)
    if m:
        return _resolve_receiver(
            _safe_int(m.group(1)), m.group(2), m.group(3),
            by_jersey, by_name, roster_names=roster_names)
    m = _SACK_NAME_RE.search(text)
    if m:
        return _resolve_receiver(
            None, m.group(1)[0], m.group(2), by_jersey, by_name,
            first_full=m.group(1), roster_names=roster_names)
    return None


def _resolve_kneeler(play, by_jersey, by_name, roster_names) -> Optional[str]:
    """
    Name_lower of the player who knelt on one play, or None.  The
    real CFBD text form is "Kneel down by #11 C.Beck at MIA30 for
    loss of 1 yard" (typed Rush, but with no "rush" word for
    _resolve_rusher to read, so kneels never counted as carries).
    """
    m = _KNEEL_JERSEY_RE.search(_play_text(play))
    if not m:
        return None
    return _resolve_receiver(
        _safe_int(m.group(1)), m.group(2), m.group(3),
        by_jersey, by_name, roster_names=roster_names)


def _derive_game_targets(plays, team, by_jersey, by_name, roster_names=None):
    """
    Parse one game's plays for `team`'s offense.

    Returns {"targets": {name: n}, "receptions": {name: n},
             "summary": {name: n}, "attempts": int, "named": int,
             "zones": {name: {(depth, direction): {"targets": n,
             "yards": n, "receptions": n, "touchdowns": n,
             "big_catches": n, "air_yards": n}}},
             "rush_zones": {name: {direction: {"carries": n,
             "yards": n}}},
             "sacks": {name: {"carries": n, "yards": n}},
             "kneels": {name: {"carries": n, "yards": n}},
             "sack_kneel_unresolved": int,
             "pbp": {name: {counter: n, ..., "rec_top": [yds],
             "rush_top": [yds]}}} - or None
    when the payload carries no offense field at all, in which case plays
    cannot be safely attributed to this team (a /plays response mixes BOTH
    teams' plays).  A receiver mention that resolves to no roster player
    counts as an attempt but not as named (conservative for the coverage
    gate).  "summary" holds scoring-summary-line completions per receiver:
    candidates for the box-score gap fill in _validate_game, NOT counted in
    targets/receptions here (some summary lines duplicate detailed plays).
    "pbp" carries the play-by-play derived metrics for the same game
    (red-zone / third-down / script splits, air vs YAC, chunk lists -
    see the conventions block above _RUSH_JERSEY_RE); it is computed
    from the detailed parse, so the summary fill in _validate_game
    never changes it.  "sacks" / "kneels" carry the two NCAA
    box-score accounting plays in their own buckets (see the block
    above _SACK_JERSEY_RE): they are NOT carries in the pbp counters,
    they exist so _validate_rush_game can reconcile the box's terms
    exactly; a sack or kneel whose player resolves to no roster
    player increments "sack_kneel_unresolved" instead; the
    per-player reconciliation then fails that player's own line
    (his box line carries a play the parse cannot attribute), and
    his alone.
    """
    plays = plays or []
    if not any(_play_offense(p) for p in plays):
        return None
    targets: Dict[str, int] = {}
    receptions: Dict[str, int] = {}
    summary: Dict[str, int] = {}
    zones: Dict[str, Dict[Tuple[str, str], Dict[str, int]]] = {}
    rush_zones: Dict[str, Dict[str, Dict[str, int]]] = {}
    sacks: Dict[str, Dict[str, int]] = {}
    kneels: Dict[str, Dict[str, int]] = {}
    sack_kneel_unresolved = 0
    pbp: Dict[str, Dict[str, Any]] = {}
    attempts = 0
    named = 0
    seen_play_ids: Set[Any] = set()
    for play in plays:
        pid = play.get("id")
        if pid is not None:
            if pid in seen_play_ids:
                continue  # same play listed twice must never double count
            seen_play_ids.add(pid)
        if _play_offense(play).lower() != team.lower():
            continue
        sname = _summary_receiver_name(_play_text(play), by_jersey, by_name,
                                       roster_names)
        if sname:
            summary[sname] = summary.get(sname, 0) + 1
            # A summary-line completion is a real completion with no
            # charted throw point: it counts toward the receiving
            # totals / chunk lists and the air exclusion count, and
            # toward none of the splits (no down or field position
            # is attributable in the parse).
            sentry = _pbp_entry(pbp, sname)
            sentry["air_excluded"] += 1
            syds = _safe_int(play.get("yardsGained")) or 0
            sentry["rec_yds_total"] += syds
            sentry["rec_top"] = _top3_merge(sentry["rec_top"], [syds])
            continue
        is_pass, completed, mention = _pass_attempt_info(play)
        if not is_pass:
            ptype = str(play.get("playType") or "").lower()
            if ptype == "sack":
                # Sacks are typed separately by the feed and are NOT
                # carries in the pbp counters - but the NCAA box
                # counts them as rushing attempts for the sacked
                # player, so they are bucketed here for the rush
                # gate's exact reconciliation (see _SACK_JERSEY_RE).
                sname2 = _resolve_sacked(play, by_jersey, by_name,
                                         roster_names)
                if sname2:
                    sentry2 = sacks.setdefault(
                        sname2, {"carries": 0, "yards": 0})
                    sentry2["carries"] += 1
                    sentry2["yards"] += (
                        _safe_int(play.get("yardsGained")) or 0)
                else:
                    sack_kneel_unresolved += 1
                continue
            # Carries: the plays the feed types as a rush (plus the
            # summary-text form), rusher resolved to the roster.
            if ptype in ("rush", "rushing touchdown") or \
                    _SCORING_SUMMARY_RUSH_RE.match(_play_text(play)):
                if _KNEEL_JERSEY_RE.search(_play_text(play)):
                    # A kneel-down is typed Rush but names no "rush"
                    # for the rusher resolver, and the box credits
                    # kneels to a TEAM pseudo-rusher, not the
                    # kneeler: bucket it for the gate's TEAM-line
                    # reconciliation, never as a carry.
                    kname = _resolve_kneeler(play, by_jersey, by_name,
                                             roster_names)
                    if kname:
                        kentry = kneels.setdefault(
                            kname, {"carries": 0, "yards": 0})
                        kentry["carries"] += 1
                        kentry["yards"] += (
                            _safe_int(play.get("yardsGained")) or 0)
                    else:
                        sack_kneel_unresolved += 1
                    continue
                rname = _resolve_rusher(play, by_jersey, by_name,
                                        roster_names)
                if rname:
                    rentry = _pbp_entry(pbp, rname)
                    ryds = _safe_int(play.get("yardsGained")) or 0
                    rentry["plays_carries"] += 1
                    rentry["rush_yds_total"] += ryds
                    rdirection = _classify_rush_direction(play)
                    if rdirection is not None:
                        rcell = rush_zones.setdefault(rname, {}).setdefault(
                            rdirection, {"carries": 0, "yards": 0})
                        rcell["carries"] += 1
                        rcell["yards"] += ryds
                    rentry["rush_top"] = _top3_merge(
                        rentry["rush_top"], [ryds])
                    rytg = _safe_int(play.get("yardsToGoal"))
                    if rytg is not None:
                        if rytg <= 20:
                            rentry["car_rz"] += 1
                        if rytg <= 5:
                            rentry["car_inside5"] += 1
                    if _safe_int(play.get("down")) == 3:
                        rentry["car_3rd"] += 1
                    rstate = _script_state(play)
                    if rstate is None:
                        rentry["car_script_missing"] += 1
                    else:
                        rentry[f"car_{rstate}"] += 1
                        if rstate in ("lead", "trail"):
                            rentry[f"car_yds_{rstate}"] += ryds
            continue
        attempts += 1
        if mention is None:
            continue
        name = _resolve_receiver(mention[0], mention[1], mention[2],
                                 by_jersey, by_name,
                                 first_full=mention[3] if len(mention) > 3 else None,
                                 roster_names=roster_names)
        if not name:
            continue
        named += 1
        targets[name] = targets.get(name, 0) + 1
        if completed:
            receptions[name] = receptions.get(name, 0) + 1
        zone = _classify_target_zone(play)
        if zone is not None:
            # Per-cell parity fields (migration 069): receptions,
            # receiving TDs and 20+ yard catches ride the same
            # classified play, and air yards accumulate over every
            # classified target whose target point is derivable
            # (completions and incompletions alike - the aDOT basis;
            # the PBP pack's air_yards is completions-only, a
            # per-catch basis that cannot serve aDOT).
            cell = zones.setdefault(name, {}).setdefault(
                zone, {"targets": 0, "yards": 0, "receptions": 0,
                       "touchdowns": 0, "big_catches": 0,
                       "air_yards": 0})
            cell["targets"] += 1
            air = _play_air_yards(play)
            if air is not None:
                cell["air_yards"] += int(round(air))
            if completed:
                cell["receptions"] += 1
                gyds = _safe_int(play.get("yardsGained")) or 0
                cell["yards"] += gyds
                if gyds >= 20:
                    cell["big_catches"] += 1
                if _is_receiving_td(play):
                    cell["touchdowns"] += 1
        # Derived metrics for this targeted play (detailed parse
        # only; see the conventions block above _RUSH_JERSEY_RE).
        pentry = _pbp_entry(pbp, name)
        pentry["plays_targets"] += 1
        pytg = _safe_int(play.get("yardsToGoal"))
        if pytg is not None and pytg <= 20:
            pentry["tgt_rz"] += 1
        if _safe_int(play.get("down")) == 3:
            pentry["tgt_3rd"] += 1
        pstate = _script_state(play)
        if pstate is None:
            pentry["tgt_script_missing"] += 1
        else:
            pentry[f"tgt_{pstate}"] += 1
        if completed:
            pyds = _safe_int(play.get("yardsGained")) or 0
            if pstate in ("lead", "trail"):
                pentry[f"tgt_yds_{pstate}"] += pyds
            air = _play_air_yards(play)
            if air is None:
                pentry["air_excluded"] += 1
            else:
                pentry["air_classified"] += 1
                pentry["air_yards"] += int(round(air))
                pentry["air_rec_yards"] += pyds
            pentry["rec_yds_total"] += pyds
            pentry["rec_top"] = _top3_merge(pentry["rec_top"], [pyds])
    return {"targets": targets, "receptions": receptions,
            "summary": summary, "attempts": attempts, "named": named,
            "zones": zones, "rush_zones": rush_zones, "pbp": pbp,
            "sacks": sacks, "kneels": kneels,
            "sack_kneel_unresolved": sack_kneel_unresolved}


def _box_receptions(box_payload, game_id, team, roster_names):
    """
    {name_lower: receptions} for `team` in one game from a /games/players
    payload (receiving category, REC type - the box-score ground truth), or
    None when the game/team cannot be located in the payload.
    """
    for game_obj in box_payload or []:
        if str(game_obj.get("id")) != str(game_id):
            continue
        entries = []
        for t in game_obj.get("teams") or []:
            tname = ""
            for key in ("team", "school", "name"):
                if t.get(key):
                    tname = str(t[key]).strip()
                    break
            rec: Dict[str, int] = {}
            for category in t.get("categories") or []:
                if str(category.get("name") or "").lower() != "receiving":
                    continue
                for stat_type in category.get("types") or []:
                    if str(stat_type.get("name") or "").upper() != "REC":
                        continue
                    for athlete in stat_type.get("athletes") or []:
                        a_name = str(athlete.get("name") or "").lower().strip()
                        if a_name:
                            rec[a_name] = _safe_int(athlete.get("stat")) or 0
            entries.append((tname, rec))
        for tname, rec in entries:
            if tname and tname.lower() == team.lower():
                return rec
        # Fallback: the entry whose receivers sit on this team's roster.
        best, best_overlap = None, 0
        for _tname, rec in entries:
            overlap = len(set(rec) & roster_names)
            if overlap > best_overlap:
                best, best_overlap = rec, overlap
        return best
    return None


def _box_rushing(box_payload, game_id, team, roster_names):
    """
    {name_lower: {"carries": n, "yards": n}} for `team` in one game
    from a /games/players payload (rushing category, CAR + YDS types
    - the box-score ground truth the rush derivation validates
    against), or None when the game/team cannot be located in the
    payload.  Mirrors _box_receptions' team resolution, including
    the roster-overlap fallback.
    """
    for game_obj in box_payload or []:
        if str(game_obj.get("id")) != str(game_id):
            continue
        entries = []
        for t in game_obj.get("teams") or []:
            tname = ""
            for key in ("team", "school", "name"):
                if t.get(key):
                    tname = str(t[key]).strip()
                    break
            rush: Dict[str, Dict[str, int]] = {}
            for category in t.get("categories") or []:
                if str(category.get("name") or "").lower() != "rushing":
                    continue
                for stat_type in category.get("types") or []:
                    sname = str(stat_type.get("name") or "").upper()
                    if sname not in ("CAR", "YDS"):
                        continue
                    field = "carries" if sname == "CAR" else "yards"
                    for athlete in stat_type.get("athletes") or []:
                        a_name = str(athlete.get("name") or "").lower().strip()
                        if a_name:
                            rush.setdefault(
                                a_name, {"carries": 0, "yards": 0})[field] = (
                                _safe_int(athlete.get("stat")) or 0)
            entries.append((tname, rush))
        for tname, rush in entries:
            if tname and tname.lower() == team.lower():
                return rush
        # Fallback: the entry whose rushers sit on this team's roster.
        best, best_overlap = None, 0
        for _tname, rush in entries:
            overlap = len(set(rush) & roster_names)
            if overlap > best_overlap:
                best, best_overlap = rush, overlap
        return best
    return None


def _box_game_lines(game_obj):
    """
    {team_name: {player_lower: stats}} for one /games/players game
    object, across the passing / rushing / receiving categories.

    Yards and TDs built the lines originally; the Game Log parity
    pass adds the box's own volume counts so a per-game line can
    show the full standard line: passing C/ATT (completions and
    attempts) and INT, rushing CAR (carries), receiving REC
    (receptions - the same REC type _box_receptions treats as the
    validation ground truth).  The box carries no targets; per-game
    targets join the stored lines from the play-by-play derivation
    instead (see _persist_game_log_targets).  A player enters the
    map when any captured type lists him, and every captured field
    is a counted value (absence from a type's list is a real zero
    in a complete box), matching the yards/TD convention.
    """
    def _blank():
        return {"pass_yds": 0, "pass_td": 0, "rush_yds": 0,
                "rush_td": 0, "rec_yds": 0, "rec_td": 0,
                "pass_att": 0, "pass_cmp": 0, "pass_int": 0,
                "rush_att": 0, "receptions": 0}

    out: Dict[str, Dict[str, Dict[str, int]]] = {}
    for t in game_obj.get("teams") or []:
        tname = ""
        for key in ("team", "school", "name"):
            if t.get(key):
                tname = str(t[key]).strip()
                break
        if not tname:
            continue
        players: Dict[str, Dict[str, int]] = {}
        for category in t.get("categories") or []:
            field = {"passing": "pass", "rushing": "rush",
                     "receiving": "rec"}.get(
                         str(category.get("name") or "").lower())
            if not field:
                continue
            for stat_type in category.get("types") or []:
                sname = str(stat_type.get("name") or "").upper()
                if sname in ("YDS", "TD"):
                    suffix = "yds" if sname == "YDS" else "td"
                    for athlete in stat_type.get("athletes") or []:
                        aname = str(athlete.get("name") or "").lower().strip()
                        if not aname:
                            continue
                        stats = players.setdefault(aname, _blank())
                        stats[f"{field}_{suffix}"] += (
                            _safe_int(athlete.get("stat")) or 0)
                elif sname == "C/ATT" and field == "pass":
                    # "completions/attempts", e.g. "12/20".
                    for athlete in stat_type.get("athletes") or []:
                        aname = str(athlete.get("name") or "").lower().strip()
                        if not aname:
                            continue
                        parts = str(athlete.get("stat") or "").split("/")
                        if len(parts) != 2:
                            continue
                        cmp_n = _safe_int(parts[0])
                        att_n = _safe_int(parts[1])
                        if cmp_n is None or att_n is None:
                            continue
                        stats = players.setdefault(aname, _blank())
                        stats["pass_cmp"] += cmp_n
                        stats["pass_att"] += att_n
                elif sname == "INT" and field == "pass":
                    key = "pass_int"
                    for athlete in stat_type.get("athletes") or []:
                        aname = str(athlete.get("name") or "").lower().strip()
                        if not aname:
                            continue
                        stats = players.setdefault(aname, _blank())
                        stats[key] += (_safe_int(athlete.get("stat")) or 0)
                elif sname == "CAR" and field == "rush":
                    for athlete in stat_type.get("athletes") or []:
                        aname = str(athlete.get("name") or "").lower().strip()
                        if not aname:
                            continue
                        stats = players.setdefault(aname, _blank())
                        stats["rush_att"] += (
                            _safe_int(athlete.get("stat")) or 0)
                elif sname == "REC" and field == "rec":
                    for athlete in stat_type.get("athletes") or []:
                        aname = str(athlete.get("name") or "").lower().strip()
                        if not aname:
                            continue
                        stats = players.setdefault(aname, _blank())
                        stats["receptions"] += (
                            _safe_int(athlete.get("stat")) or 0)
        if players:
            out[tname] = players
    return out


def _top_defenses(season: int, limit: int = 10):
    """
    The season's top defenses by yards allowed per game, from CFBD
    team season stats (totalYardsOpponent / games on /stats/season) -
    real counted team stats, the same feed family as everything else
    here.  Returns a set of team names, or None when the payload is
    unavailable or too thin to rank honestly (fewer than `limit`
    teams with at least 8 recorded games).
    """
    try:
        rows = _cfbd_get("/stats/season",
                         {"year": int(season), "seasonType": "both"},
                         retries=2)
    except Exception:
        return None
    if not rows:
        return None
    per_team: Dict[str, Dict[str, float]] = {}
    for r in rows:
        team = str(r.get("team") or "").strip()
        if not team:
            continue
        entry = per_team.setdefault(team, {})
        try:
            value = float(r.get("statValue"))
        except (TypeError, ValueError):
            continue
        if r.get("statName") == "totalYardsOpponent":
            entry["allowed"] = value
        elif r.get("statName") == "games":
            entry["games"] = value
    ranked = sorted(
        ((t, e["allowed"] / e["games"]) for t, e in per_team.items()
         if e.get("allowed") is not None and (e.get("games") or 0) >= 8),
        key=lambda kv: kv[1])
    if len(ranked) < limit:
        return None
    return {t for t, _rate in ranked[:limit]}


def derive_pbp_game_logs(
    draft_year: int,
    teams_by_year: Dict[int, List[str]],
    name_keys: Optional[Set[str]] = None,
) -> Dict[str, Dict[int, List[Dict[str, Any]]]]:
    """
    Per-game box-score lines for a class's prospects: {name_lower:
    {season: [line]}} where a line is {"g": game_id, "opp": name,
    "vs_top10": bool|None, "pass_yds": n, "pass_td": n,
    "pass_att": n, "pass_cmp": n, "pass_int": n, "rush_yds": n,
    "rush_td": n, "rush_att": n, "rec_yds": n, "rec_td": n,
    "receptions": n}.  Per-game targets are NOT a box stat: they
    join the stored lines later from the play-by-play derivation
    (see _persist_game_log_targets), under a "targets" key that a
    box re-derivation never carries and never wipes.

    Source: the /games/players weekly payloads - the same box scores
    that ground games-played counting and target validation.  A game
    appears when the box score records the player in it; the opponent
    is the game's other team.  vs_top10 flags games against the
    season's top-10 defenses by yards allowed per game (see
    _top_defenses); it stays None when that ranking cannot be built,
    so the profile can omit the split rather than guess it.  Only
    team-seasons in teams_by_year are read, and only players in
    name_keys when a set is passed.
    """
    if not CFBD_KEY or not teams_by_year:
        return {}
    today = _today()
    result: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    for season_year in sorted(teams_by_year):
        teams_lower = {str(t).lower()
                       for t in teams_by_year[season_year] or []}
        if not teams_lower:
            continue
        top = _top_defenses(season_year)
        top_lower = {t.lower() for t in top} if top else None
        for week in _candidate_weeks(season_year, today):
            try:
                payload = _cfbd_get(
                    "/games/players",
                    {"year": season_year, "week": week,
                     "seasonType": "both"},
                    retries=2)
            except Exception:
                payload = None
            if not payload:
                continue
            for game_obj in payload:
                gid = game_obj.get("id")
                if gid is None:
                    continue
                entries = _box_game_lines(game_obj)
                team_names = list(entries)
                for tname, players in entries.items():
                    if tname.lower() not in teams_lower:
                        continue
                    opp = next((o for o in team_names if o != tname),
                               None)
                    for pname, stats in players.items():
                        if name_keys is not None and pname not in name_keys:
                            continue
                        line = {"g": gid, "opp": opp,
                                "vs_top10": (
                                    None if (top_lower is None
                                             or opp is None)
                                    else opp.lower() in top_lower)}
                        line.update(stats)
                        result.setdefault(pname, {}).setdefault(
                            season_year, []).append(line)
    return result


def _group_plays_by_game(rows):
    """[(game_id, [plays], week|None)] from a /plays payload, order kept."""
    groups: Dict[Any, List[Dict[str, Any]]] = {}
    order: List[Any] = []
    for p in rows or []:
        gid = p.get("gameId") or p.get("game_id")
        if gid is None:
            continue
        if gid not in groups:
            groups[gid] = []
            order.append(gid)
        groups[gid].append(p)
    out = []
    for gid in order:
        plays = groups[gid]
        week = None
        for p in plays:
            w = _safe_int(p.get("week"))
            if w:
                week = w
                break
        out.append((gid, plays, week))
    return out


def _normalize_team_key(team: Any) -> str:
    """Comparison key for team names across sources: casefolded,
    punctuation dropped, whitespace collapsed. Used ONLY to match a
    requested scope pair against the crawl list - the crawl itself
    always fetches under the crawl list's own spelling."""
    text = str(team or "").lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _scope_teams_by_year(
    teams_by_year: Dict[int, List[str]],
    team_seasons: Set[Tuple[str, int]],
) -> Dict[int, List[str]]:
    """
    Filter a targets crawl list to the requested (team, season) pairs.

    Matching is by normalized team key (see _normalize_team_key), but
    the crawl keeps the crawl list's own team spellings. FALLBACK
    INCLUSION: if any requested team for a season matches no crawl
    team that season (a naming variant the normalizer cannot bridge),
    the WHOLE season stays unscoped - a needed pair is never silently
    dropped over a name. Seasons with no requested pairs are dropped
    (their stored totals are not seeded either: out of scope means
    out of scope). Logs requested / matched / crawling counts.
    """
    requested: Dict[int, Set[str]] = {}
    for team, yr in team_seasons:
        try:
            requested.setdefault(int(yr), set()).add(team)
        except (TypeError, ValueError):
            continue
    unscoped_total = sum(len(v or []) for v in teams_by_year.values())
    crawl_seasons = {int(s) for s in teams_by_year}
    scoped: Dict[int, List[str]] = {}
    matched = 0
    for season, teams in teams_by_year.items():
        season = int(season)
        want = requested.get(season)
        if not want:
            continue
        crawl_by_key: Dict[str, str] = {}
        for t in teams or []:
            crawl_by_key.setdefault(_normalize_team_key(t), t)
        keep: List[str] = []
        missing: List[str] = []
        for t in want:
            hit = crawl_by_key.get(_normalize_team_key(t))
            if hit is not None:
                keep.append(hit)
            else:
                missing.append(t)
        if missing:
            print(f"[targets-plays] SCOPE FALLBACK {season}: "
                  f"{len(missing)} requested team(s) match no crawl "
                  f"team ({', '.join(sorted(missing)[:3])}) - crawling "
                  f"all {len(teams or [])} teams for the season rather "
                  f"than dropping a needed pair over a naming variant")
            scoped[season] = list(teams or [])
            matched += len(want) - len(missing)
        else:
            scoped[season] = sorted(set(keep))
            matched += len(want)
    absent = sum(1 for yr in requested if yr not in crawl_seasons)
    if absent:
        print(f"[targets-plays] SCOPE NOTE: requested pairs name "
              f"{absent} season(s) absent from the crawl list "
              f"(nothing to fetch for them)")
    print(f"[targets-plays] team_seasons scope: requested "
          f"{len(team_seasons)} pairs, matched {matched}, crawling "
          f"{sum(len(v) for v in scoped.values())} team-seasons "
          f"(unscoped {unscoped_total})")
    return scoped


def fetch_cfbd_targets_from_plays(
    draft_year: int,
    teams_by_year: Dict[int, List[str]],
    adopt_stored: bool = True,
    on_team_season=None,
    on_team_season_begin=None,
    time_budget_s: Optional[float] = None,
    team_seasons: Optional[Set[Tuple[str, int]]] = None,
    zone_sink=None,
    pbp_sink=None,
    game_targets_sink=None,
    rush_sink=None,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """
    Target counts + target share parsed from CFBD play-by-play TEXT.

    Same return shape and week-incremental discipline as fetch_cfbd_targets
    (rookie_stat_fetched_weeks, kind='targets', tracked per team): a run
    fetches only unprocessed team-weeks and ADDS their counts to the stored
    totals; a run with zero new weeks returns the stored totals unchanged.

    - Current season: per-week /plays calls, capped at the estimated current
      week.  A week is marked only when EVERY game in it validates.
    - Past seasons: per-week /plays calls per team (CFBD's /plays
      endpoint requires a week parameter - a week-less season-level
      call 400s); plays are grouped and validated per game, and
      only weeks whose game passed validation are marked - games in
      already-tracked weeks are never re-added (no double counting).

    VALIDATION (per game, mandatory): derived receptions per player must
    EQUAL the /games/players box-score REC for that player-game, and named
    receiver coverage (pass plays naming a resolvable receiver / all pass
    plays: complete + incomplete + intercepted) must be >= 0.85.  One
    scoped exception: for a FINISHED season, a game under the coverage
    gate still validates when its REC equality holds exactly and coverage
    stays at or above a 0.5 floor - some feeds record incompletions
    without naming a target ("QB pass incomplete"), which fails coverage
    even though every completion is named and box-proven.  Current
    seasons get no exception.
    Completions that exist only as scoring-summary lines first fill the
    derived-vs-box gap per player (capped at the box total), and the REC
    comparison runs on canonical (initial, surname) keys so roster/box
    spelling variants cannot false-flag.  A game
    failing either check is discarded whole: nothing is written for it and
    its week stays unmarked.  A provably pass-less game (no pass plays in
    the text AND an empty box-score REC line) validates with zero targets.

    target_share denominator = sum of derived targets for the team-season
    (named receivers only, so numerator and denominator are consistent),
    accumulated in rookie_targets_team_totals exactly like the old fetcher.

    on_team_season (optional): callable(season, team, {name_lower: total})
    invoked the moment a team-season finishes (weeks marked, team total
    recorded), with that team-season's composed totals (stored + new when
    adopt_stored).  It lets a caller persist player targets per team-season
    instead of only at the very end of a multi-hour sweep: a kill mid-run
    then loses at most the in-flight team-season.  Callback exceptions are
    logged, never fatal to the fetch.

    on_team_season_begin (optional): callable(season, team) invoked the
    moment a team-season's composition STARTS, before any of its fetches
    (the roster call included), in both the finished-season and
    current-season branches.  Team-seasons compose strictly sequentially,
    so a caller can attribute the fetch-failure registry per team-season:
    everything recorded between one team-season's begin and the next
    team-season's begin belongs to the first.  The maps backfills use it
    to flush (or block) each team-season as the next one begins instead
    of holding a whole class hostage to one failure.  Callback exceptions
    are logged, never fatal to the fetch.

    zone_sink (optional): callable(season, team, zones_by_name,
    coverage_by_name) invoked alongside on_team_season for every
    team-season this run actually derived games for, carrying the
    COMPOSED target-zone splits (stored + new when adopt_stored and
    the stored composition does not overlap this run's fold, fresh
    on a recomposition): when the stored splits cover games this run
    re-derived (their weeks lost their marks while the splits
    survived), summing would double-count them, so the fresh
    composition replaces the stored one and a warning logs.
    zones_by_name is {name_lower: {(depth,
    direction): (targets, yards, receptions, touchdowns, big_catches,
    air_yards)}} - the parity fields None where an adopted pre-069
    stored composition leaves them unknown (migration 069) - and
    coverage_by_name is
    {name_lower: {"games_covered": n, "classified": n, "total": n}} -
    games the composition covers, targets classifiable into a zone,
    and derived targets overall (their difference is the honestly
    unclassifiable remainder).  Zones derive from the same validated
    games as the counts, so the two can never disagree about which
    games are in.  Callback exceptions are logged, never fatal.

    pbp_sink (optional): callable(season, team, rows_by_name) invoked
    alongside zone_sink for every team-season this run actually
    derived games for, carrying the COMPOSED play-by-play derived
    aggregates (see _derive_game_targets' "pbp" and migration 065):
    rows_by_name is {name_lower: row} with every counter on
    rookie_prospect_pbp_derived, the team denominators composed the
    same way (including the zones' overlap guard: an overlapping
    stored composition is replaced, never summed), and games_covered
    counted from the validated game set.
    Same validated games as the counts and zones, by construction.
    Callback exceptions are logged, never fatal.

    game_targets_sink (optional): callable(season, team,
    {name_lower: {game_id: targets}}) invoked alongside pbp_sink
    for every team-season this run actually derived games for,
    carrying the PER-GAME target counts of exactly the games this
    run validated (no stored composition: per-game counts merge
    into the stored game-log lines by game id with replace
    semantics, so a game a run skips as already tracked keeps the
    count its original run merged).  Callers collect these and
    persist them with _persist_game_log_targets AFTER the box
    game logs land (_persist_derived_game_logs), so every count
    has a stored line to land on.  Callback exceptions are logged,
    never fatal.

    rush_sink (optional): callable(season, team, zones_by_name,
    coverage_by_name) invoked alongside zone_sink for every
    team-season this run actually derived games for, carrying the
    COMPOSED rush-direction splits (the run map: {name_lower:
    {direction: (carries, yards)}} for direction in left / middle /
    right) and their coverage ({name_lower: {"games_covered": n,
    "classified": n, "total": n}} - rush-validated games composed,
    direction-classified carries, derived carries overall).  Rush
    splits fold ONLY from games that pass the RUSH validation on
    top of the game's target validation: derived per-player carries
    and rushing yards must reconcile with the box score's CAR/YDS
    exactly (canonical name keys, the same discipline as the REC
    gate), where the reconciliation folds derived sacks back onto
    the sacked player's box line and derived kneel-downs onto the
    box's TEAM line - the two NCAA accounting differences, both
    proven from the plays themselves.  A
    game failing the rush gate still counts for targets / zones /
    PBP exactly as before - it contributes no rush splits, so the
    run map never carries a game its own totals cannot prove.
    Callback exceptions are logged, never fatal.

    time_budget_s (optional): wall-clock budget for the whole sweep.
    When it expires the fetch stops starting new team-seasons and weeks,
    and returns the stored totals plus every addition validated so far -
    the same additive composition as a complete run, just partial.
    Unset (the default) means no budget: the backfill and daily-fill
    callers keep their historical run-to-completion behavior.  The
    weekly pipeline passes a budget so a CFBD outage (429s, timeouts)
    cannot let this sweep consume the step's whole timeout.

    team_seasons (optional): a set of (team, season) pairs restricting
    the crawl to just those team-seasons (see _scope_teams_by_year for
    the matching and fallback-inclusion rules).  Unset (the default)
    means the crawl list is used exactly as passed: every existing
    caller, including the weekly pipeline's Stage 2 sweep, is
    unaffected.  The reference-population backfill passes it so a
    class rebuild crawls only its own draftees' team-seasons instead
    of every team in the stats feed.

    Returns {} on any failure - the pipeline continues without targets.
    """
    if not CFBD_KEY or not teams_by_year:
        if not CFBD_KEY:
            print("[targets-plays] No CFBD_API_KEY - skipping")
        return {}

    if team_seasons is not None:
        teams_by_year = _scope_teams_by_year(teams_by_year, team_seasons)
        if not teams_by_year:
            print("[targets-plays] team_seasons scope matched no "
                  "team-seasons - nothing to fetch")
            return {}

    today = _today()
    seasons = sorted(teams_by_year)
    _budget_start = time.monotonic()
    _budget_logged = False

    def _over_budget() -> bool:
        nonlocal _budget_logged
        if time_budget_s is None:
            return False
        if (time.monotonic() - _budget_start) <= time_budget_s:
            return False
        if not _budget_logged:
            _budget_logged = True
            print(f"[targets-plays] TIME BUDGET EXCEEDED "
                  f"({time_budget_s:.0f}s) - stopping new work and "
                  f"returning stored totals plus validated additions "
                  f"so far")
        return True

    stored = _get_existing_targets(draft_year, seasons)
    tracked = _get_fetched_weeks("targets", seasons)
    baselines = _get_team_targets_baselines(seasons)
    stored_zones = (_get_existing_target_zones(draft_year, seasons)
                    if zone_sink is not None else {})
    stored_zone_air = (_get_team_zone_air_totals(seasons)
                       if zone_sink is not None else {})
    stored_zone_cov = (_get_existing_target_zone_coverage(draft_year, seasons)
                       if zone_sink is not None else {})
    stored_pbp = (_get_existing_pbp_derived(draft_year, seasons)
                  if pbp_sink is not None else {})
    stored_rush = (_get_existing_rush_zones(draft_year, seasons)
                   if rush_sink is not None else {})
    stored_rush_cov = (_get_existing_rush_zone_coverage(draft_year, seasons)
                       if rush_sink is not None else {})
    result: Dict[str, Dict[int, Dict[str, Any]]] = {}

    def _put(name: str, season_year: int, targets: int, team: str) -> None:
        denom = baselines.get((season_year, team), 0)
        result.setdefault(name, {})[season_year] = {
            "targets": targets,
            "target_share": round(targets / denom, 4) if denom else 0.0,
            "team": team,
        }

    def _seed_stored(season_year: int) -> None:
        """Return stored totals unchanged (zero-new-weeks no-op path)."""
        for name, yrs in stored.items():
            entry = yrs.get(season_year)
            if entry:
                _put(name, season_year, entry["targets"], entry.get("team") or "")

    def _note_team_season_begin(season_year: int, team: str) -> None:
        """Fire the caller's per-team-season begin hook (see the
        docstring): the composition of this team-season starts here,
        before any of its fetches."""
        if on_team_season_begin is None:
            return
        try:
            on_team_season_begin(season_year, team)
        except Exception as exc:
            print(f"[targets-plays] WARNING: on_team_season_begin "
                  f"callback failed for {team} {season_year}: {exc}")

    # ── Roster maps per (season, team), fetched once per run ──
    roster_cache: Dict[Tuple[int, str], Optional[Tuple[Dict, Dict, Set[str]]]] = {}

    def _roster(season_year: int, team: str):
        key = (season_year, team)
        if key not in roster_cache:
            try:
                rows = _cfbd_get("/roster", {"year": season_year, "team": team},
                                 retries=2)
            except Exception as exc:
                print(f"[targets-plays] roster {team} {season_year} failed - "
                      f"{type(exc).__name__}: {exc}")
                rows = None
            roster_cache[key] = _build_roster_maps(rows) if rows is not None else None
        return roster_cache[key]

    # ── Box-score payloads per (season, week), shared across teams ──
    box_cache: Dict[Tuple[int, int], Optional[list]] = {}

    def _box_payload(season_year: int, week: int):
        key = (season_year, week)
        if key not in box_cache:
            try:
                box_cache[key] = _cfbd_get(
                    "/games/players",
                    {"year": season_year, "week": week, "seasonType": "both"},
                    retries=2)
            except Exception:
                box_cache[key] = None
        return box_cache[key]

    def _validate_game(season_year, week_hint, game_id, team, roster_names, derived):
        """
        (ok, week): `derived` must survive the box-score truth checks.
        The game is located in the hint week's box payload when a hint is
        given, else by scanning candidate weeks (payloads are cached).

        Before the REC comparison, scoring-summary candidates fill any
        per-player gap between derived and box receptions - some
        completions exist only as a summary line - capped at the box total
        so a summary line duplicating a detailed play adds nothing.  The
        comparison itself runs on canonical name keys, so roster/box
        spelling variants ("Maxence LeBlanc" vs "Max LeBlanc") do not
        false-flag; the fill mutates `derived` so callers store the
        filled receptions/targets.
        """
        if derived is None:
            return (False, week_hint)
        if derived["attempts"] > 0:
            coverage = derived["named"] / derived["attempts"]
            if coverage < _PLAY_TARGET_MIN_COVERAGE:
                # Finished seasons only: some feeds record incompletions
                # without naming a target at all ("Jayden Daniels pass
                # incomplete"), so a sound parse - every completion
                # named - still fails this gate.  For a finished season
                # the box score is final truth, and the exact REC
                # equality below is the stronger proof: let it decide
                # instead of discarding the game whole, subject to a
                # coverage floor so a degenerate payload cannot ride a
                # coincidental match.  Current seasons keep the strict
                # gate (their box scores are not yet final), so their
                # behavior is unchanged.
                if not (season_year < today.year
                        and coverage >= _PLAY_TARGET_COVERAGE_FLOOR):
                    return (False, week_hint)
        if week_hint:
            weeks_to_try = [week_hint]
        else:
            weeks_to_try = _candidate_weeks(season_year, today)
        for wk in weeks_to_try:
            payload = _box_payload(season_year, wk)
            if not payload:
                continue
            rec = _box_receptions(payload, game_id, team, roster_names)
            if rec is None:
                continue  # game not in this week's payload; keep looking
            if derived["attempts"] == 0:
                # Provably pass-less game: no targets exist to get wrong.
                return (len(rec) == 0, wk)
            derived_c = _canon_sums(derived["receptions"])
            box_c = _canon_sums(rec)
            summary_c = _canon_sums(derived.get("summary") or {})
            for key, box_n in box_c.items():
                gap = box_n - derived_c.get(key, 0)
                if gap <= 0:
                    continue
                fill = min(gap, summary_c.get(key, 0))
                if fill <= 0:
                    continue
                # Attribute the fill to one full name under this key:
                # prefer a name the detailed parse already credited, else
                # the summary line's own resolved name.
                target_name = None
                for n in derived["targets"]:
                    if _canonical_name_key(n) == key:
                        target_name = n
                        break
                if target_name is None:
                    for n in (derived.get("summary") or {}):
                        if _canonical_name_key(n) == key:
                            target_name = n
                            break
                if target_name is None:
                    continue
                derived["receptions"][target_name] = (
                    derived["receptions"].get(target_name, 0) + fill)
                derived["targets"][target_name] = (
                    derived["targets"].get(target_name, 0) + fill)
                derived_c[key] = derived_c.get(key, 0) + fill
            keys = set(derived_c) | set(box_c)
            ok = all(derived_c.get(k, 0) == box_c.get(k, 0) for k in keys)
            return (ok, wk)
        return (False, week_hint)

    def _validate_rush_players(season_year, week_hint, game_id, team,
                               roster_names, derived):
        """
        Per-player box-score truth check for the game's derived
        rushing, compared on canonical name keys like the REC gate.

        Returns None when the game cannot be judged at all (no
        derivation, or the game is not locatable in any candidate
        week's box payload): it contributes no rush splits and is
        not counted as rush-seen.  Otherwise returns the SET of
        canonical name keys whose own line reconciles EXACTLY with
        the box - only those players' rush splits bank from this
        game; a mismatch taints only the mismatching player, never
        the whole game.  (The pre-2027-01-01 whole-game gate failed
        every one of ~1,000 games in a class run on single-carry
        parse gaps, so the rush sink never received a row; the
        truth standard for every BANKED player is unchanged -
        exact, no tolerances, no partial lines.)

        The comparison reconciles the two NCAA accounting
        differences the play data itself proves, per player:

          * The box counts SACKS as rushing attempts for the sacked
            player; the parse counts sacks in their own bucket
            (derived["sacks"]), so a player's derived sack
            carries/yards fold back onto his line before comparing:
            (derived carries + derived sacks) and (derived yards +
            derived sack yards) must equal his box CAR/YDS exactly.
            An unresolved sack lands in the sacked player's box
            line with no derived counterpart, so his own key fails
            and he alone is excluded.
          * The box credits KNEEL-DOWNS to a "team" pseudo-rusher;
            the parse resolves kneels to the kneeling player
            (derived["kneels"]).  The team line is an aggregate, so
            it is checked in aggregate: it must equal the game's
            total derived kneels exactly.  When it does not, the
            kneel attribution cannot be trusted and every player
            with derived kneels in the game is excluded; players
            with no kneels bank on their own exact check (kneels
            never enter a player's carry counters, so their lines
            are untouched by the discrepancy).

        A provably rush-less game (no derived carries, sacks or
        kneels AND an empty box rushing line) returns an empty set:
        located and judged, with nothing to bank.
        """
        if derived is None:
            return None
        derived_car: Dict[str, int] = {}
        derived_yds: Dict[str, int] = {}
        for n, entry in (derived.get("pbp") or {}).items():
            car = int(entry.get("plays_carries") or 0)
            if car:
                derived_car[n] = car
                derived_yds[n] = int(entry.get("rush_yds_total") or 0)
        sack_c = _canon_sums(
            {n: int(v.get("carries") or 0)
             for n, v in (derived.get("sacks") or {}).items()})
        sack_y = _canon_sums(
            {n: int(v.get("yards") or 0)
             for n, v in (derived.get("sacks") or {}).items()})
        kneel_c = _canon_sums(
            {n: int(v.get("carries") or 0)
             for n, v in (derived.get("kneels") or {}).items()})
        kneel_y = _canon_sums(
            {n: int(v.get("yards") or 0)
             for n, v in (derived.get("kneels") or {}).items()})
        kneel_car = sum(kneel_c.values())
        kneel_yds = sum(kneel_y.values())
        kneel_keys = {k for k, v in kneel_c.items() if v}
        if week_hint:
            weeks_to_try = [week_hint]
        else:
            weeks_to_try = _candidate_weeks(season_year, today)
        for wk in weeks_to_try:
            payload = _box_payload(season_year, wk)
            if not payload:
                continue
            rush = _box_rushing(payload, game_id, team, roster_names)
            if rush is None:
                continue  # game not in this week's payload; keep looking
            if not derived_car and not sack_c and not kneel_car:
                # Provably rush-less game: located, nothing to bank.
                return set()
            der_c = _canon_sums(derived_car)
            der_y = _canon_sums(derived_yds)
            box_c = _canon_sums(
                {n: int(v.get("carries") or 0) for n, v in rush.items()})
            box_y = _canon_sums(
                {n: int(v.get("yards") or 0) for n, v in rush.items()})
            # The box's "team" pseudo-rusher line (kneel-downs) is
            # not a player: it must equal the derived kneel totals
            # exactly, and it leaves the per-player comparison.
            team_key = _canonical_name_key("team")
            team_ok = (box_c.pop(team_key, 0) == kneel_car
                       and box_y.pop(team_key, 0) == kneel_yds)
            keys = (set(der_c) | set(der_y) | set(box_c) | set(box_y)
                    | set(sack_c) | set(sack_y))
            banked = {
                k for k in keys
                if der_c.get(k, 0) + sack_c.get(k, 0) == box_c.get(k, 0)
                and der_y.get(k, 0) + sack_y.get(k, 0) == box_y.get(k, 0)}
            if not team_ok:
                # The kneel aggregate cannot be reconciled: the
                # kneeling players' involvement is unverifiable, so
                # they sit this game out; nobody else is tainted.
                banked -= kneel_keys
            return banked
        return None

    def _fetch_plays(season_year: int, team: str, week: Optional[int] = None):
        """One /plays call; None signals an API failure (retry later)."""
        params: Dict[str, Any] = {"year": season_year, "team": team}
        if week is not None:
            params["week"] = week
        try:
            return _cfbd_get("/plays", params, retries=2)
        except Exception as exc:
            print(f"[targets-plays] {team} {season_year} failed - "
                  f"{type(exc).__name__}: {exc}")
            return None

    for season_year in seasons:
        if _over_budget():
            # Budget gone: no new fetches for this or any later season.
            # Seed the stored totals so the return still carries them,
            # exactly like a zero-new-weeks run for these seasons.
            if adopt_stored:
                _seed_stored(season_year)
            continue
        teams = sorted(set(teams_by_year[season_year]))
        if not teams:
            continue
        candidates = _candidate_weeks(season_year, today)
        season_tracked = tracked.get(season_year, {})
        has_stored = any(season_year in yrs for yrs in stored.values())
        print(f"[targets-plays] Fetching {season_year} for {len(teams)} teams")
        additions: Dict[str, Tuple[int, str]] = {}   # name → (added, team)
        team_additions: Dict[str, Dict[str, int]] = {}  # team → name → added

        # Distinct validated games this run has SEEN per team (folded
        # or skipped as already tracked), and whether that count
        # enumerates the team-season's validated games completely.
        # A count is complete only when the run fetched every
        # candidate week of the team-season itself (the finished-
        # season branch sets seen_complete on exactly that case);
        # any already-tracked or missed week leaves it partial.  The
        # zone/PBP overlap guard (_stored_overlap) decides on
        # complete counts only.
        validated_seen: Dict[str, int] = {}
        seen_complete: Dict[str, bool] = {}

        def _add_targets(tgts: Dict[str, int], team: str) -> None:
            for n, c in tgts.items():
                prev_add, _ = additions.get(n, (0, team))
                additions[n] = (prev_add + c, team)
                per_team = team_additions.setdefault(team, {})
                per_team[n] = per_team.get(n, 0) + c

        # Zone accumulators, folded ONLY from games that passed the
        # same validation as the counts above: team → name → cell →
        # [targets, yards, receptions, touchdowns, big_catches,
        # air_yards], team → name → derived targets folded
        # (classified + unclassified), team → validated games folded,
        # team → air yards folded (roster-wide, the air-share
        # denominator).
        zone_additions: Dict[str, Dict[str, Dict[Tuple[str, str], List[int]]]] = {}
        zone_derived: Dict[str, Dict[str, int]] = {}
        zone_games: Dict[str, int] = {}
        zone_team_air: Dict[str, int] = {}

        def _add_zones(derived: Dict[str, Any], team: str) -> None:
            zone_games[team] = zone_games.get(team, 0) + 1
            per_team = zone_additions.setdefault(team, {})
            derived_per = zone_derived.setdefault(team, {})
            zones = derived.get("zones") or {}
            for n, total in (derived.get("targets") or {}).items():
                derived_per[n] = derived_per.get(n, 0) + total
                for cell_key, cell in (zones.get(n) or {}).items():
                    acc = per_team.setdefault(n, {}).setdefault(
                        cell_key, [0, 0, 0, 0, 0, 0])
                    for i, field in enumerate(_ZONE_CELL_FIELDS):
                        acc[i] += int(cell.get(field) or 0)
                    zone_team_air[team] = (
                        zone_team_air.get(team, 0)
                        + int(cell.get("air_yards") or 0))

        def _stored_overlap(team: str, stored_games: int,
                            new_games: int) -> bool:
            """True when adopting the stored zone/PBP composition for
            this team-season would double-count: the stored splits
            cover games this run re-derived (their weeks lost their
            marks while the splits survived), so stored + fresh would
            count those games twice.  Decidable only when this run
            enumerated the team-season's validated games completely
            (a finished season whose every candidate week fetched
            cleanly): then stored games + new games must equal the
            validated games seen, and any excess is overlap.  When
            the guard fires, the emit replaces the stored composition
            with the fresh fold instead of summing onto it (the
            writers are already replace-semantics; this merge is the
            only additive step).
            """
            if not adopt_stored or stored_games <= 0:
                return False
            if not seen_complete.get(team):
                return False
            return (stored_games + new_games) > validated_seen.get(team, 0)

        def _emit_zones(team: str) -> None:
            """Compose and hand off the team-season's zone splits."""
            if zone_sink is None:
                return
            new_games = zone_games.get(team, 0)
            if not new_games:
                return  # nothing derived this run; stored splits stand
            per_team_zones = zone_additions.get(team) or {}
            per_team_derived = zone_derived.get(team) or {}
            # Adopt the stored composition only when it does not
            # overlap this run's fold; on overlap the fresh fold
            # replaces it wholesale (never a sum over re-derived
            # games - the Texas / Texas A&M doubling).
            stored_games = 0
            if adopt_stored:
                for n, yrs in stored_zone_cov.items():
                    entry = (stored.get(n, {}).get(season_year) or {})
                    if season_year in yrs and entry.get("team") == team:
                        stored_games = max(
                            stored_games,
                            int((yrs.get(season_year) or {}).get(
                                "games_covered", 0)))
            adopt_zones = adopt_stored and not _stored_overlap(
                team, stored_games, new_games)
            if adopt_stored and not adopt_zones:
                print(f"[targets-plays] WARNING: stored zone composition "
                      f"for {team} {season_year} overlaps this run's fold "
                      f"(stored {stored_games} games + {new_games} new > "
                      f"{validated_seen.get(team, 0)} validated games seen) "
                      f"- replacing the stored splits with the fresh "
                      f"composition instead of summing (double-count guard)")
            player_names = set(per_team_zones) | set(per_team_derived)
            if adopt_zones:
                # Stored compositions join only for players whose
                # stored targets belong to THIS team-season (a
                # transfer's splits stay with the team that made them).
                for n, yrs in stored_zones.items():
                    entry = (stored.get(n, {}).get(season_year) or {})
                    if season_year in yrs and entry.get("team") == team:
                        player_names.add(n)
                for n, yrs in stored_zone_cov.items():
                    entry = (stored.get(n, {}).get(season_year) or {})
                    if season_year in yrs and entry.get("team") == team:
                        player_names.add(n)
            composed_zones: Dict[str, Dict[Tuple[str, str], Tuple]] = {}
            composed_cov: Dict[str, Dict[str, int]] = {}
            for n in player_names:
                cells: Dict[Tuple[str, str], List] = {}
                if adopt_zones:
                    for k, v in ((stored_zones.get(n, {}).get(
                            season_year) or {}).items()):
                        cells[k] = list(_zone_cell6(v))
                for k, v in (per_team_zones.get(n) or {}).items():
                    fresh = _zone_cell6(v)
                    if k not in cells:
                        cells[k] = list(fresh)
                        continue
                    acc = cells[k]
                    acc[0] += fresh[0]
                    acc[1] += fresh[1]
                    for i in range(2, 6):
                        # A stored cell whose parity fields are NULL
                        # (a pre-069 composition) keeps them NULL:
                        # the fresh fold cannot speak for games it
                        # did not derive, so unknown stays unknown
                        # until a full recomposition fills it.
                        if acc[i] is not None:
                            acc[i] += fresh[i]
                composed_zones[n] = {
                    k: tuple(v) for k, v in cells.items() if v[0] > 0}
                base_cov = ((stored_zone_cov.get(n, {}).get(season_year)
                             if adopt_zones else None) or {})
                composed_cov[n] = {
                    "games_covered": (int(base_cov.get("games_covered", 0))
                                      + new_games),
                    "classified": sum(
                        v[0] for v in composed_zones[n].values()),
                    "total": (int(base_cov.get("total", 0))
                              + int(per_team_derived.get(n, 0))),
                }
            # Composition invariant: the composed targets total (the
            # targets path's own stored + fresh composition for this
            # team-season) must equal the composed coverage total -
            # both count the same validated derived targets.  A
            # mismatch means the stored state was already asymmetric
            # (e.g. splits doubled by an additive write the targets
            # column never took); log it loudly rather than letting
            # the write pass silently.
            per_team_adds = team_additions.get(team) or {}
            for n, cov in composed_cov.items():
                comp_targets = (
                    ((stored.get(n, {}).get(season_year) or {}).get(
                        "targets", 0) if adopt_stored else 0)
                    + int(per_team_adds.get(n, 0)))
                if int(cov.get("total", 0)) != int(comp_targets):
                    print(f"[targets-plays] WARNING: composition "
                          f"invariant violated for {n} ({team} "
                          f"{season_year}): composed targets "
                          f"{comp_targets} != coverage total "
                          f"{cov.get('total', 0)} - stored splits and "
                          f"stored targets disagree; inspect before "
                          f"trusting either")
            # The team air-yards total (the air-yards-share
            # denominator) composes with the same adopt discipline
            # as the splits: stored + fresh when adopting onto a
            # recorded total, fresh alone on a replacement, an
            # overlap-guard firing, or a first composition (nothing
            # stored, so the fold is the whole total).  The one
            # unknown: adopting a pre-069 stored composition, which
            # recorded no team total - record nothing rather than a
            # partial sum.
            fold_air = int(zone_team_air.get(team, 0))
            stored_air = stored_zone_air.get((season_year, team))
            if not adopt_zones:
                team_air = fold_air
            elif stored_air is not None:
                team_air = int(stored_air) + fold_air
            elif stored_games > 0:
                team_air = None
            else:
                team_air = fold_air
            sink_ok = True
            try:
                zone_sink(season_year, team, composed_zones, composed_cov)
            except Exception as exc:
                sink_ok = False
                print(f"[targets-plays] WARNING: zone_sink callback failed "
                      f"for {team} {season_year}: {exc}")
            if sink_ok and team_air is not None:
                _record_team_zone_air_totals(season_year, team, team_air)

        # PBP derived-metric accumulators, folded ONLY from games
        # that passed the same validation as the counts and zones:
        # team → name → counters, team → denominator sums (over every
        # named roster player, so shares use the same named-only
        # discipline as target_share), team → validated games folded.
        pbp_additions: Dict[str, Dict[str, Dict[str, Any]]] = {}
        pbp_denoms: Dict[str, Dict[str, int]] = {}
        pbp_games: Dict[str, int] = {}

        def _add_pbp(derived: Dict[str, Any], team: str) -> None:
            pbp_games[team] = pbp_games.get(team, 0) + 1
            per_team = pbp_additions.setdefault(team, {})
            denoms = pbp_denoms.setdefault(
                team, {"tgt_rz": 0, "car_rz": 0, "tgt_3rd": 0,
                       "car_3rd": 0})
            for n, entry in (derived.get("pbp") or {}).items():
                acc = per_team.get(n)
                if acc is None:
                    acc = {k: 0 for k in _PBP_PLAY_KEYS}
                    acc["rec_top"] = []
                    acc["rush_top"] = []
                    per_team[n] = acc
                for k in _PBP_PLAY_KEYS:
                    acc[k] += int(entry.get(k) or 0)
                acc["rec_top"] = _top3_merge(acc["rec_top"],
                                              entry.get("rec_top"))
                acc["rush_top"] = _top3_merge(acc["rush_top"],
                                               entry.get("rush_top"))
                denoms["tgt_rz"] += int(entry.get("tgt_rz") or 0)
                denoms["car_rz"] += int(entry.get("car_rz") or 0)
                denoms["tgt_3rd"] += int(entry.get("tgt_3rd") or 0)
                denoms["car_3rd"] += int(entry.get("car_3rd") or 0)

        # Per-game target counts for the Game Log, folded ONLY from
        # games that passed the same validation as the counts above:
        # team → name → {game_id: targets}.  Unlike the aggregates
        # these are per-game facts with replace-by-game-id semantics
        # at the stored line, so no stored composition is adopted:
        # the sink receives exactly the games THIS run validated,
        # and games a run skips as already tracked keep the counts
        # the run that folded them already merged.
        game_target_additions: Dict[str, Dict[str, Dict[Any, int]]] = {}

        def _add_game_targets(derived: Dict[str, Any], team: str,
                              game_id) -> None:
            if game_id is None:
                return
            per_team = game_target_additions.setdefault(team, {})
            for n, c in (derived.get("targets") or {}).items():
                per_team.setdefault(n, {})[game_id] = int(c or 0)

        def _emit_game_targets(team: str) -> None:
            """Hand this run's validated per-game targets to the sink."""
            if game_targets_sink is None:
                return
            per_team = game_target_additions.get(team) or {}
            if not per_team:
                return
            try:
                game_targets_sink(
                    season_year, team,
                    {n: dict(games) for n, games in per_team.items()})
            except Exception as exc:
                print(f"[targets-plays] WARNING: game_targets_sink "
                      f"callback failed for {team} {season_year}: {exc}")

        def _emit_pbp(team: str) -> None:
            """Compose and hand off the team-season's PBP aggregates."""
            if pbp_sink is None:
                return
            new_games = pbp_games.get(team, 0)
            if not new_games:
                return  # nothing derived this run; stored rows stand
            per_team = pbp_additions.get(team) or {}
            denoms_new = pbp_denoms.get(team) or {}
            player_names = set(per_team)
            stored_rows: Dict[str, Dict[str, Any]] = {}
            if adopt_stored:
                # Stored compositions join only for players whose
                # stored aggregates belong to THIS team-season (a
                # transfer's rows stay with the team that made them).
                for n, yrs in stored_pbp.items():
                    srow = yrs.get(season_year)
                    if srow and srow.get("team") == team:
                        player_names.add(n)
                        stored_rows[n] = srow
            # Same overlap guard as the zones: when the stored rows
            # cover games this run re-derived, the fresh fold replaces
            # them (and their team denominators) instead of summing.
            if stored_rows and _stored_overlap(
                    team,
                    max(int(r.get("games_covered") or 0)
                        for r in stored_rows.values()),
                    new_games):
                print(f"[targets-plays] WARNING: stored pbp composition "
                      f"for {team} {season_year} overlaps this run's fold "
                      f"- replacing the stored aggregates with the fresh "
                      f"composition instead of summing (double-count guard)")
                player_names = set(per_team)
                stored_rows = {}
            # Team denominators as stored: every row of this
            # team-season carries them in full, so any stored row
            # supplies them.
            stored_denoms = {"tgt_rz": 0, "car_rz": 0, "tgt_3rd": 0,
                             "car_3rd": 0}
            for srow in stored_rows.values():
                stored_denoms = {
                    "tgt_rz": int(srow.get("team_tgt_rz") or 0),
                    "car_rz": int(srow.get("team_car_rz") or 0),
                    "tgt_3rd": int(srow.get("team_tgt_3rd") or 0),
                    "car_3rd": int(srow.get("team_car_3rd") or 0),
                }
                break
            composed: Dict[str, Dict[str, Any]] = {}
            for n in player_names:
                row: Dict[str, Any] = {k: 0 for k in _PBP_COUNTER_KEYS}
                row["rec_top"] = []
                row["rush_top"] = []
                srow = stored_rows.get(n) or {}
                for k in _PBP_PLAY_KEYS:
                    row[k] = int(srow.get(k) or 0)
                row["rec_top"] = list(srow.get("rec_top") or [])
                row["rush_top"] = list(srow.get("rush_top") or [])
                add = per_team.get(n)
                if add:
                    for k in _PBP_PLAY_KEYS:
                        row[k] += int(add.get(k) or 0)
                    row["rec_top"] = _top3_merge(row["rec_top"],
                                                  add.get("rec_top"))
                    row["rush_top"] = _top3_merge(row["rush_top"],
                                                   add.get("rush_top"))
                row["games_covered"] = (
                    int(srow.get("games_covered") or 0) + new_games)
                row["team_tgt_rz"] = (stored_denoms["tgt_rz"]
                                      + int(denoms_new.get("tgt_rz") or 0))
                row["team_car_rz"] = (stored_denoms["car_rz"]
                                      + int(denoms_new.get("car_rz") or 0))
                row["team_tgt_3rd"] = (stored_denoms["tgt_3rd"]
                                       + int(denoms_new.get("tgt_3rd") or 0))
                row["team_car_3rd"] = (stored_denoms["car_3rd"]
                                       + int(denoms_new.get("car_3rd") or 0))
                row["team"] = team
                composed[n] = row
            try:
                pbp_sink(season_year, team, composed)
            except Exception as exc:
                print(f"[targets-plays] WARNING: pbp_sink callback failed "
                      f"for {team} {season_year}: {exc}")

        # Rush-direction accumulators, folded ONLY from games that
        # passed the target validation, and within those games ONLY
        # from players whose own line passed the per-player rush
        # validation (derived carries/yards + sacks == his box
        # CAR/YDS, see _validate_rush_players): team → name →
        # direction → [carries, yards], team → name → derived
        # carries folded (classified + unclassified), team →
        # games in which at least one player banked, team → name →
        # games THAT PLAYER banked (his coverage basis).
        rush_additions: Dict[str, Dict[str, Dict[str, List[int]]]] = {}
        rush_derived: Dict[str, Dict[str, int]] = {}
        rush_games: Dict[str, int] = {}
        rush_player_games: Dict[str, Dict[str, int]] = {}
        # Rush games SEEN this run in which at least one player
        # banked (folded or skipped as already tracked) - the rush
        # overlap guard's basis, counted separately from
        # validated_seen because a game can pass the target gate
        # and bank nobody on the rush side.
        rush_seen: Dict[str, int] = {}

        def _rush_fold_names(derived: Dict[str, Any],
                             banked_keys) -> List[str]:
            """Derived names whose carries bank from this game: the
            player has derived carries AND his canonical key is in
            the per-player validation's banked set."""
            if not banked_keys:
                return []
            return [n for n, entry in (derived.get("pbp") or {}).items()
                    if int(entry.get("plays_carries") or 0)
                    and _canonical_name_key(n) in banked_keys]

        def _add_rush(derived: Dict[str, Any], team: str,
                      banked_keys) -> None:
            fold = _rush_fold_names(derived, banked_keys)
            if not fold:
                return  # nobody banked; the game folds no rush splits
            fold_set = set(fold)
            rush_games[team] = rush_games.get(team, 0) + 1
            per_team = rush_additions.setdefault(team, {})
            derived_per = rush_derived.setdefault(team, {})
            player_games = rush_player_games.setdefault(team, {})
            for n in fold:
                player_games[n] = player_games.get(n, 0) + 1
                derived_per[n] = (
                    derived_per.get(n, 0)
                    + int(derived["pbp"][n].get("plays_carries") or 0))
            for n, cells in (derived.get("rush_zones") or {}).items():
                if n not in fold_set:
                    continue
                for direction, cell in cells.items():
                    acc = per_team.setdefault(n, {}).setdefault(
                        direction, [0, 0])
                    acc[0] += int(cell.get("carries") or 0)
                    acc[1] += int(cell.get("yards") or 0)

        def _emit_rush(team: str) -> None:
            """Compose and hand off the team-season's rush splits."""
            if rush_sink is None:
                return
            new_games = rush_games.get(team, 0)
            if not new_games:
                return  # nothing rush-validated; stored splits stand
            per_team_rush = rush_additions.get(team) or {}
            per_team_derived = rush_derived.get(team) or {}
            # Same adopt / overlap discipline as the zones: adopt
            # the stored composition only when it does not overlap
            # this run's fold; on overlap the fresh fold replaces it.
            stored_games = 0
            if adopt_stored:
                for n, yrs in stored_rush_cov.items():
                    entry = (stored.get(n, {}).get(season_year) or {})
                    if season_year in yrs and entry.get("team") == team:
                        stored_games = max(
                            stored_games,
                            int((yrs.get(season_year) or {}).get(
                                "games_covered", 0)))
            # The zone guard (_stored_overlap) counts target-validated
            # games; the rush guard needs the rush-validated count, so
            # it is spelled out here on the same terms: decidable only
            # on a complete enumeration (finished season), where
            # stored + new must equal the rush-validated games seen.
            rush_overlap = (
                adopt_stored and stored_games > 0
                and bool(seen_complete.get(team))
                and (stored_games + new_games) > rush_seen.get(team, 0))
            adopt_rush = adopt_stored and not rush_overlap
            if adopt_stored and not adopt_rush:
                print(f"[targets-plays] WARNING: stored rush composition "
                      f"for {team} {season_year} overlaps this run's fold "
                      f"(stored {stored_games} games + {new_games} new > "
                      f"{rush_seen.get(team, 0)} rush-validated games seen) "
                      f"- replacing the stored splits with the fresh "
                      f"composition instead of summing (double-count guard)")
            player_names = set(per_team_rush) | set(per_team_derived)
            if adopt_rush:
                for n, yrs in stored_rush.items():
                    entry = (stored.get(n, {}).get(season_year) or {})
                    if season_year in yrs and entry.get("team") == team:
                        player_names.add(n)
                for n, yrs in stored_rush_cov.items():
                    entry = (stored.get(n, {}).get(season_year) or {})
                    if season_year in yrs and entry.get("team") == team:
                        player_names.add(n)
            composed_rush: Dict[str, Dict[str, Tuple[int, int]]] = {}
            composed_cov: Dict[str, Dict[str, int]] = {}
            for n in player_names:
                cells: Dict[str, List[int]] = {}
                if adopt_rush:
                    for direction, v in ((stored_rush.get(n, {}).get(
                            season_year) or {}).items()):
                        cells[direction] = [int(v[0]), int(v[1])]
                for direction, v in (per_team_rush.get(n) or {}).items():
                    if direction not in cells:
                        cells[direction] = [int(v[0]), int(v[1])]
                        continue
                    cells[direction][0] += int(v[0])
                    cells[direction][1] += int(v[1])
                composed_rush[n] = {
                    d: (v[0], v[1]) for d, v in cells.items() if v[0] > 0}
                base_cov = ((stored_rush_cov.get(n, {}).get(season_year)
                             if adopt_rush else None) or {})
                composed_cov[n] = {
                    # Per-player coverage: the stored base plus the
                    # games THIS player banked this run - never the
                    # team-level game count, which would credit him
                    # with games his own line failed or sat out.
                    "games_covered": (
                        int(base_cov.get("games_covered", 0))
                        + int((rush_player_games.get(team) or {}).get(
                            n, 0))),
                    "classified": sum(
                        v[0] for v in composed_rush[n].values()),
                    "total": (int(base_cov.get("total", 0))
                              + int(per_team_derived.get(n, 0))),
                }
            try:
                rush_sink(season_year, team, composed_rush, composed_cov)
            except Exception as exc:
                print(f"[targets-plays] WARNING: rush_sink callback failed "
                      f"for {team} {season_year}: {exc}")

        def _emit_team_season(team: str) -> None:
            """Persist-as-you-go hook: fire once a team-season is complete."""
            _emit_zones(team)
            _emit_pbp(team)
            _emit_rush(team)
            _emit_game_targets(team)
            if on_team_season is None:
                return
            per_team = team_additions.get(team) or {}
            if not per_team:
                return
            totals: Dict[str, int] = {}
            for n, add in per_team.items():
                base = ((stored.get(n, {}).get(season_year) or {}).get("targets", 0)
                        if adopt_stored else 0)
                totals[n] = base + add
            try:
                on_team_season(season_year, team, totals)
            except Exception as exc:
                print(f"[targets-plays] WARNING: on_team_season callback failed "
                      f"for {team} {season_year}: {exc}")

        # Legacy bootstrap (mirrors GP / old targets): stored totals exist
        # but no week tracking at all - adopt them as complete for every
        # candidate week instead of re-parsing a whole season.
        if adopt_stored and not season_tracked and has_stored:
            for team in teams:
                _mark_weeks_fetched("targets", season_year, team, candidates)
            _seed_stored(season_year)
            continue

        if season_year < today.year:
            # ── Finished season: per-week /plays calls per team ──
            # CFBD's /plays endpoint requires a week parameter: the
            # week-less season-level call 400s on every team-season
            # (verified live 2027-01-01), and _cfbd_get records each
            # 400 as a fetch failure - which tripped the backfill's
            # class guard even though the weekly payloads compose
            # identically (the store holds weekly payloads only, so
            # these calls are store hits in practice).  Finished
            # seasons therefore fetch per week: every candidate week
            # is enumerated (tracked weeks validate and count but
            # never re-fold), same per-game validation, weeks marked
            # only for validated games.
            for team in teams:
                if _over_budget():
                    break
                _note_team_season_begin(season_year, team)
                done = set(season_tracked.get(team, set())) if adopt_stored else set()
                if adopt_stored and candidates and set(candidates) <= done:
                    continue  # every week already folded into stored totals
                maps = _roster(season_year, team)
                if maps is None:
                    continue
                by_jersey, by_name, roster_names = maps
                games = []
                # EVERY candidate week is fetched, tracked weeks
                # included: their games are validated and counted
                # below but never re-folded (the game loop skips
                # tracked weeks), so the validated-games count
                # enumerates the team-season COMPLETELY - the
                # zone/PBP overlap guard's basis, the same count the
                # old season-level payload produced in one call.
                # The count stays partial (seen_complete unset) when
                # any fetch failed or the time budget cut the
                # enumeration short.
                complete = True
                for wk in candidates:
                    if _over_budget():
                        complete = False
                        break
                    wk_rows = _fetch_plays(season_year, team, week=wk)
                    if wk_rows is None:
                        # Genuine weekly failure: the failure registry
                        # already recorded it (the backfill guard
                        # counts it), and the week stays unmarked.
                        complete = False
                        continue
                    games.extend(
                        (gid, gp, w or wk)
                        for gid, gp, w in _group_plays_by_game(wk_rows))
                    time.sleep(0.15)
                if complete and games:
                    seen_complete[team] = True
                team_total_new = 0
                ok_weeks: Set[int] = set()
                for gid, gplays, wk_hint in games:
                    derived = _derive_game_targets(gplays, team, by_jersey,
                                                   by_name, roster_names)
                    ok, wk = _validate_game(season_year, wk_hint, gid, team,
                                            roster_names, derived)
                    if not ok or wk is None:
                        continue  # discarded whole; week stays unmarked
                    validated_seen[team] = validated_seen.get(team, 0) + 1
                    banked_rush: Set[Tuple[str, str]] = set()
                    if rush_sink is not None:
                        banked_rush = _validate_rush_players(
                            season_year, wk, gid, team, roster_names,
                            derived) or set()
                        if _rush_fold_names(derived, banked_rush):
                            rush_seen[team] = rush_seen.get(team, 0) + 1
                    if adopt_stored and wk in done:
                        continue  # already folded in; never double count
                    _add_targets(derived["targets"], team)
                    _add_zones(derived, team)
                    _add_pbp(derived, team)
                    if banked_rush:
                        _add_rush(derived, team, banked_rush)
                    _add_game_targets(derived, team, gid)
                    team_total_new += sum(derived["targets"].values())
                    ok_weeks.add(wk)
                if ok_weeks:
                    _mark_weeks_fetched("targets", season_year, team, sorted(ok_weeks))
                if team_total_new:
                    base = baselines.get((season_year, team), 0) if adopt_stored else 0
                    total_all = base + team_total_new
                    baselines[(season_year, team)] = total_all
                    _record_team_targets(season_year, team, total_all)
                _emit_team_season(team)
        else:
            # ── Current season: per-week incremental per team ──
            est = _estimated_current_week(today)
            for team in teams:
                if _over_budget():
                    break
                _note_team_season_begin(season_year, team)
                done = set(season_tracked.get(team, set())) if adopt_stored else set()
                weeks_to_fetch = [w for w in candidates if w not in done]
                if not weeks_to_fetch:
                    continue
                maps = _roster(season_year, team)
                if maps is None:
                    continue
                by_jersey, by_name, roster_names = maps
                team_total_new = 0
                fetched_ok: List[int] = []
                for week in weeks_to_fetch:
                    if _over_budget():
                        break
                    rows = _fetch_plays(season_year, team, week=week)
                    if rows is None:
                        continue  # failure: leave unmarked, retried next run
                    if not rows:
                        # Empty team-week (bye / not played): record it only
                        # when strictly before the current-week boundary.
                        if week < est:
                            fetched_ok.append(week)
                        continue
                    games = _group_plays_by_game(rows)
                    if not games:
                        continue  # plays without game ids cannot validate
                    week_derived: List[Any] = []
                    week_ok = True
                    for gid, gplays, _wk in games:
                        derived = _derive_game_targets(gplays, team,
                                                       by_jersey, by_name,
                                                       roster_names)
                        ok, _found_wk = _validate_game(
                            season_year, week, gid, team, roster_names, derived)
                        if not ok:
                            week_ok = False
                            break
                        banked_rush = set()
                        if rush_sink is not None:
                            banked_rush = _validate_rush_players(
                                season_year, week, gid, team,
                                roster_names, derived) or set()
                        week_derived.append((gid, derived, banked_rush))
                    if not week_ok:
                        continue  # whole week unmarked; retried next run
                    validated_seen[team] = (validated_seen.get(team, 0)
                                            + len(week_derived))
                    for gid, der, banked_rush in week_derived:
                        _add_targets(der["targets"], team)
                        _add_zones(der, team)
                        _add_pbp(der, team)
                        if _rush_fold_names(der, banked_rush):
                            rush_seen[team] = rush_seen.get(team, 0) + 1
                            _add_rush(der, team, banked_rush)
                        _add_game_targets(der, team, gid)
                        team_total_new += sum(der["targets"].values())
                    fetched_ok.append(week)
                    time.sleep(0.15)   # light rate-limiting between calls
                if fetched_ok:
                    _mark_weeks_fetched("targets", season_year, team, fetched_ok)
                if team_total_new:
                    base = baselines.get((season_year, team), 0) if adopt_stored else 0
                    total_all = base + team_total_new
                    baselines[(season_year, team)] = total_all
                    _record_team_targets(season_year, team, total_all)
                _emit_team_season(team)

        # Merge: stored totals for everyone, additions on top.  Nothing
        # validated → totals identical to what's stored (pure no-op).
        if adopt_stored:
            _seed_stored(season_year)
        for name, (add, team) in additions.items():
            base = ((stored.get(name, {}).get(season_year) or {}).get("targets", 0)
                    if adopt_stored else 0)
            _put(name, season_year, base + add, team)

    total_athletes = len(result)
    print(f"[targets-plays] collected targets for {total_athletes} athletes "
          f"across {len(teams_by_year)} seasons")
    return result


def _class_prospect_name_keys(draft_year: int) -> Set[str]:
    """Name keys of every prospect with a stored source row in the
    class (the game-log derivation's player filter)."""
    from dashboard_services.db import get_conn

    names: Set[str] = set()
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT DISTINCT player_id "
                    "FROM rookie_prospect_source_data "
                    "WHERE player_id LIKE %s",
                    (_player_id_prefix(draft_year) + "%",))
                for row in cur.fetchall():
                    pid = row["player_id"] if isinstance(row, dict) else row[0]
                    name = _name_key_from_player_id(pid, draft_year)
                    if name:
                        names.add(name)
    except Exception:
        return set()
    return names


def _persist_derived_game_logs(draft_year: int,
                               teams_by_year: Dict[int, List[str]]) -> int:
    """Derive and store game logs for the given team-seasons.
    Best-effort: a failure here never breaks the targets flow that
    called it.  Returns player-seasons written."""
    try:
        logs = derive_pbp_game_logs(
            draft_year, teams_by_year,
            name_keys=_class_prospect_name_keys(draft_year))
        by_season: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
        for name, yrs in (logs or {}).items():
            for season_year, lines in yrs.items():
                by_season.setdefault(int(season_year), {})[name] = lines
        written = 0
        for season_year in sorted(by_season):
            written += _write_player_game_logs(
                draft_year, season_year, by_season[season_year])
        return written
    except Exception as exc:
        print(f"[pbp-derived] game-log derivation failed for class "
              f"{draft_year}: {type(exc).__name__}: {exc}")
        return 0


def _persist_game_log_targets(
    draft_year: int,
    collected: Dict[int, Dict[str, Dict[Any, int]]],
) -> int:
    """
    Merge validated per-game target counts into the stored game-log
    lines: collected is {season: {name_lower: {game_id: targets}}}
    as gathered by a fetch_cfbd_targets_from_plays game_targets_sink
    collector during the run that validated those games.

    A target count lands only on a stored line for the same game id
    (the box persist runs first in every caller, so the lines
    exist); a game with no box line has nowhere honest to carry the
    count and is skipped.  The write rides _write_player_game_logs'
    own merge (the patched lines replace their stored selves by
    game id), so it is idempotent and cannot double-count.  Returns
    player-seasons patched.
    """
    if not collected:
        return 0
    from dashboard_services.db import get_conn

    patched = 0
    for season in sorted(collected):
        by_name = collected.get(season) or {}
        if not by_name:
            continue
        existing = _get_existing_game_logs(draft_year, [int(season)])
        # Resolve names through the writer's own resolver: the
        # stored-logs map is keyed by the stored ids' inverted
        # names ("ja marr chase"), which a roster spelling with
        # punctuation ("ja'marr chase") cannot reach through
        # _name_keyed_get alone - the resolver's space-deleted
        # index forms exist for exactly this gap.
        try:
            with get_conn() as conn:
                with conn.cursor() as cur:
                    resolver = _stored_player_id_resolver(
                        cur, draft_year, int(season))
        except Exception:
            resolver = {}
        write: Dict[str, List[Dict[str, Any]]] = {}
        for name_lower, per_game in by_name.items():
            if not per_game:
                continue
            stored_for = _name_keyed_get(existing, name_lower)
            if stored_for is None and resolver:
                player_id = _resolve_player_id(resolver, name_lower)
                stored_key = (
                    _name_key_from_player_id(player_id, draft_year)
                    if player_id else None)
                if stored_key:
                    stored_for = existing.get(stored_key)
            lines = (stored_for or {}).get(int(season)) or []
            if not lines:
                continue
            new_lines = []
            touched = False
            for line in lines:
                gid = line.get("g")
                if gid in per_game:
                    line = {**line, "targets": int(per_game[gid])}
                    touched = True
                new_lines.append(line)
            if touched:
                write[name_lower] = new_lines
        if write:
            patched += _write_player_game_logs(
                draft_year, int(season), write)
    return patched


class _TeamSeasonWindows:
    """Fetch-failure attribution per team-season for the maps backfills.

    Team-seasons compose strictly sequentially inside
    fetch_cfbd_targets_from_plays, so the failure registry's sequence
    numbers partition cleanly into per-team-season windows: a
    team-season's window opens at the frontier where the previous
    team-season was decided (or at the run's start snapshot) and
    closes when the team-season is decided - which the backfills do
    at the next team-season's begin hook or at fetch end, always
    BEFORE any later team-season's fetches.  Every recorded failure
    therefore lands in exactly one window, and a team-season is
    flushed only when its own window holds zero UNRECOVERED failures
    at decision time (recovered = the same request later served; see
    CFBD_FETCH_FAILURE_RECORDS).  This is the class-level guard of
    2026-12-14 re-scoped to the unit that actually fails: one
    team-season's dead payload discards that team-season's buffered
    writes, never the whole class's.
    """

    def __init__(self, start_seq: int):
        self._frontier = start_seq
        self.open_key: Optional[Tuple[int, str]] = None
        self._window_start = start_seq

    def begin(self, season: int, team: str) -> Optional[Tuple[int, str]]:
        """Open (season, team)'s window.  Returns the previously open
        team-season key - the one now due its flush/block decision -
        or None when nothing was open."""
        prev = self.open_key
        self.open_key = (int(season), team)
        self._window_start = self._frontier
        return prev

    def failures(self) -> List[str]:
        """Unrecovered failure entries recorded inside the open
        window so far."""
        return cfbd_unrecovered_failures_since(self._window_start)

    def close(self) -> None:
        """Mark the open team-season decided: the frontier advances
        past every failure recorded so far, so the next window starts
        clean."""
        self._frontier = cfbd_fetch_failure_count()
        self.open_key = None


def backfill_cfbd_targets_from_plays(
    draft_year: int,
    skip_team_seasons: Optional[Set[Tuple[int, str]]] = None,
    on_team_season_done=None,
) -> Dict[str, Any]:
    """
    One-time backfill: fill `targets` in rookie_prospect_source_data for
    EVERY stored season of the class, parsed from CFBD play-by-play text.

    Why this exists: fetch_cfbd_college_stats builds its teams_by_year from
    the seasons it (re)fetched, and _filter_years_needing_fetch drops past
    seasons once their source rows exist - so a normal pipeline run only
    ever derives play-text targets for the current season.  This entry
    point instead reads the team set from the stored source rows
    themselves and runs fetch_cfbd_targets_from_plays over all of them
    with adopt_stored=False: every sink (targets, zones, PBP, rush
    zones) receives
    a fresh from-scratch composition of the validated games, and the
    replace-semantics writers overwrite any stored composition
    wholesale.  An adopt-mode run could instead sum a fresh fold onto
    stored splits whose weeks lost their marks, doubling them (the
    Texas / Texas A&M zone state); a backfill recomposes, it does not
    increment.  Week tracking, per-game box-score validation and
    team-totals bookkeeping apply unchanged.

    Persisted by resolving each name in the targets map to the
    prospect's ACTUAL stored player_id (see _stored_player_id_resolver:
    stored ids are _slug() output, not the lowercase name slug, so a
    constructed id matches nothing).  A name that resolves to no stored
    row updates nothing.  Only the `targets` column is ever written.

    FAILURE GUARD, PER TEAM-SEASON: each team-season's sink writes
    are buffered only until that team-season is decided - at the
    next team-season's begin hook or at fetch end - and flushed to
    the DB at that point when the team-season's own window of the
    fetch-failure registry holds zero UNRECOVERED failures (see
    _TeamSeasonWindows: _cfbd_get fails soft to None, so a quota
    wall otherwise looks exactly like a thin class; a failure is
    recovered when the same request was subsequently served -
    store hit, cache hit, or live success - so its payload
    demonstrably arrived; only failures whose payload never
    arrived block).  A team-season with an unrecovered failure in
    its window has its buffered writes discarded, is recorded in
    the summary's blocked_team_seasons (never as done), and is
    retried on the next run; every other team-season flushes
    normally.  This replaced the 2026-12-14 class-wide guard after
    the 2027-01-02 OOM diagnosis: buffering a whole class in memory
    made each host memory kill cost the entire class pass.  Per
    team-season, a kill now loses at most the in-flight team-season,
    and one dead payload voids only its own team-season.
    (The writers themselves are also non-destructive per
    player-season as a second line of defence.)

    skip_team_seasons (optional): a set of (season, team) pairs to
    exclude from this run entirely - the driver passes the
    team-seasons its progress file already records complete, so a
    restart resumes instead of recomposing the class from zero.

    on_team_season_done (optional): callable(season, team, outcome)
    invoked the moment a team-season is decided, outcome "flushed"
    or "blocked", so the driver can persist progress per team-season
    the moment it is durable.  Callback exceptions are logged, never
    fatal.

    Returns {"updated": total_rows, "teams": team_seasons in scope
             this run, "by_season": {season: rows},
             "fetch_failures": unrecovered failures attributed to
             blocked team-seasons, "flushed_team_seasons":
             [[season, team], ...], "blocked_team_seasons":
             [[season, team], ...], "skipped_team_seasons": n,
             "blocked": "fetch_failures" when any team-season
             blocked}.
    """
    from dashboard_services.db import get_conn

    prefix = _player_id_prefix(draft_year)
    summary: Dict[str, Any] = {"updated": 0, "teams": 0, "by_season": {},
                               "fetch_failures": 0,
                               "flushed_team_seasons": [],
                               "blocked_team_seasons": [],
                               "skipped_team_seasons": 0,
                               "unattempted_team_seasons": []}
    failures_at_start = cfbd_fetch_failure_count()

    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT DISTINCT season, team
                    FROM rookie_prospect_source_data
                    WHERE player_id LIKE %s AND team IS NOT NULL
                    """,
                    (prefix + "%",),
                )
                rows = cur.fetchall()
    except Exception as exc:
        print(f"[targets-plays] backfill: could not load stored teams - "
              f"{type(exc).__name__}: {exc}")
        return summary

    teams_by_year: Dict[int, set] = {}
    for r in rows:
        season = r["season"] if isinstance(r, dict) else r[0]
        team = r["team"] if isinstance(r, dict) else r[1]
        if season is None or not team:
            continue
        teams_by_year.setdefault(int(season), set()).add(team)
    if not teams_by_year:
        print(f"[targets-plays] backfill: no stored teams for class {draft_year}")
        return summary
    teams_by_year = {yr: sorted(ts) for yr, ts in sorted(teams_by_year.items())}
    # Resume support: team-seasons the caller already recorded
    # complete (the driver's progress file) leave the scope entirely,
    # so a restart picks up exactly where the last run stopped.
    if skip_team_seasons:
        skipped = 0
        kept: Dict[int, List[str]] = {}
        for yr, ts in teams_by_year.items():
            remaining = [t for t in ts
                         if (yr, t) not in skip_team_seasons]
            skipped += len(ts) - len(remaining)
            if remaining:
                kept[yr] = remaining
        teams_by_year = kept
        summary["skipped_team_seasons"] = skipped
        if skipped:
            print(f"[targets-plays] backfill: skipping {skipped} "
                  f"team-season(s) already recorded complete")
    summary["teams"] = sum(len(ts) for ts in teams_by_year.values())
    in_scope = {(yr, t) for yr, ts in teams_by_year.items() for t in ts}

    # Per-team-season flush discipline (see the docstring's FAILURE
    # GUARD): sink writes buffer only until their team-season is
    # decided - at the next team-season's begin hook or at fetch
    # end - then flush (clean window) or discard (unrecovered
    # failure in the window).  Buffers are dropped at the decision,
    # so peak memory is one team-season's composition plus the
    # current one, never a whole class.
    windows = _TeamSeasonWindows(failures_at_start)
    buckets: Dict[Tuple[int, str], Dict[str, Any]] = {}
    flushed_keys: List[Tuple[int, str]] = []
    blocked_keys: List[Tuple[int, str]] = []

    def _empty_bucket() -> Dict[str, Any]:
        return {"zones": [], "pbp": [], "rush": [],
                "game_targets": {}, "totals": {}}

    def _bucket_for(season_year, team) -> Dict[str, Any]:
        key = (int(season_year), team)
        if windows.open_key is not None and windows.open_key != key:
            # The previous team-season's composition is complete
            # (this call precedes any of the new team-season's
            # fetches), so it is due its decision first; deciding it
            # advances the frontier the new window opens from.
            _decide(windows.open_key)
        if windows.open_key != key:
            windows.begin(int(season_year), team)
        return buckets.setdefault(key, _empty_bucket())

    def _report_done(season_year: int, team: str, outcome: str) -> None:
        if on_team_season_done is None:
            return
        try:
            on_team_season_done(season_year, team, outcome)
        except Exception as exc:
            print(f"[targets-plays] WARNING: on_team_season_done "
                  f"callback failed for {team} {season_year}: {exc}")

    def _block(key, bad_entries, discarded=True) -> None:
        season_year, team = key
        summary["fetch_failures"] += len(bad_entries)
        blocked_keys.append(key)
        fate = ("its buffered writes were discarded"
                if discarded else
                "its maps are durable but its game logs and "
                "targets update are not trusted")
        print(f"[targets-plays] backfill: BLOCKED team-season "
              f"{team} {season_year} - {len(bad_entries)} CFBD "
              f"fetch(es) failed and were never recovered, so "
              f"{fate}; it stays retryable for the next run. "
              f"First failures: {bad_entries[:3]}")
        _report_done(season_year, team, "blocked")
        windows.close()

    # The targets column: composed totals merge per season as
    # team-seasons flush, and every decision writes the season's
    # accumulated totals for the names whose value changed, so a
    # flushed team-season's targets are durable the moment it is
    # recorded - not at class end.  (A player with source rows
    # under two teams in one season is summed correctly within a
    # run, exactly as the old class-end write summed him.)
    pending_totals: Dict[int, Dict[str, int]] = {}
    written_totals: Dict[int, Dict[str, int]] = {}

    def _write_pending_targets(season_year: int) -> None:
        pending = pending_totals.get(season_year) or {}
        written = written_totals.setdefault(season_year, {})
        delta = {n: t for n, t in pending.items()
                 if written.get(n) != t}
        if not delta:
            return
        try:
            rows, _skipped = _write_player_targets(
                draft_year, season_year, delta)
        except Exception as exc:
            print(f"[targets-plays] WARNING: targets update failed "
                  f"for season {season_year}: {exc}")
            return
        written.update(delta)
        summary["by_season"][season_year] = (
            summary["by_season"].get(season_year, 0) + rows)
        summary["updated"] += rows

    def _decide(key) -> None:
        season_year, team = key
        bucket = buckets.pop(key, None) or _empty_bucket()
        bad = windows.failures()
        if bad:
            # FAILURE GUARD (per team-season): a fetch for this
            # team-season failed and its payload never arrived, so
            # its composition may be partial and its
            # replace-semantics writes could shrink fuller stored
            # rows - discard the buffered writes, persist nothing
            # for it, and record it blocked (retryable), exactly as
            # the old guard voided a class.  Other team-seasons are
            # unaffected.
            _block(key, bad)
            return
        # Clean window: flush this team-season's buffered sink
        # writes NOW, in completion order.  A single write failure
        # is logged, never fatal - the same discipline the fetch
        # applies to sink callbacks.
        for _season, _team, zones_by_name, coverage_by_name \
                in bucket["zones"]:
            try:
                n = _write_player_target_zones(
                    draft_year, season_year, zones_by_name,
                    coverage_by_name)
            except Exception as exc:
                print(f"[targets-plays] WARNING: target-zone flush "
                      f"failed for {team} {season_year}: {exc}")
                continue
            print(f"[targets-plays] backfill: persisted target zones "
                  f"for {team} {season_year}: {n} players")
        for _season, _team, rows_by_name in bucket["pbp"]:
            try:
                n = _write_player_pbp_derived(
                    draft_year, season_year, rows_by_name)
            except Exception as exc:
                print(f"[targets-plays] WARNING: pbp flush failed "
                      f"for {team} {season_year}: {exc}")
                continue
            print(f"[targets-plays] backfill: persisted pbp derived "
                  f"for {team} {season_year}: {n} players")
        for _season, _team, zones_by_name, coverage_by_name \
                in bucket["rush"]:
            try:
                n = _write_player_rush_zones(
                    draft_year, season_year, zones_by_name,
                    coverage_by_name)
            except Exception as exc:
                print(f"[targets-plays] WARNING: rush-zone flush "
                      f"failed for {team} {season_year}: {exc}")
                continue
            print(f"[targets-plays] backfill: persisted rush zones "
                  f"for {team} {season_year}: {n} players")
        # The game-log stage makes its own CFBD calls; it runs
        # inside this team-season's decision so its failures land
        # in this team-season's window, not a neighbour's.
        game_log_snapshot = cfbd_fetch_failure_count()
        _persist_derived_game_logs(draft_year, {season_year: [team]})
        _persist_game_log_targets(
            draft_year, {season_year: bucket["game_targets"]})
        late = cfbd_unrecovered_failures_since(game_log_snapshot)
        if late:
            # The maps above are durable, but the game logs may be
            # partial: record the team-season blocked (retryable)
            # rather than complete, and withhold its targets update,
            # mirroring the old class-level late-failure rule.
            _block(key, late, discarded=False)
            return
        totals = bucket["totals"]
        if totals:
            pending = pending_totals.setdefault(season_year, {})
            for name_lower, total in totals.items():
                if total is not None:
                    pending[name_lower] = (
                        pending.get(name_lower, 0) + int(total))
            _write_pending_targets(season_year)
        flushed_keys.append(key)
        _report_done(season_year, team, "flushed")
        windows.close()

    def _persist_zones(season_year, team, zones_by_name,
                       coverage_by_name):
        _bucket_for(season_year, team)["zones"].append(
            (int(season_year), team, zones_by_name, coverage_by_name))
        print(f"[targets-plays] backfill: composed target zones for "
              f"{team} {season_year}: "
              f"{len(set(zones_by_name or {}) | set(coverage_by_name or {}))} "
              f"players (flush at its guard check)")

    def _persist_pbp(season_year, team, rows_by_name):
        _bucket_for(season_year, team)["pbp"].append(
            (int(season_year), team, rows_by_name))
        print(f"[targets-plays] backfill: composed pbp derived for "
              f"{team} {season_year}: {len(rows_by_name or {})} "
              f"players (flush at its guard check)")

    def _persist_rush_zones(season_year, team, zones_by_name,
                            coverage_by_name):
        _bucket_for(season_year, team)["rush"].append(
            (int(season_year), team, zones_by_name, coverage_by_name))
        print(f"[targets-plays] backfill: composed rush zones for "
              f"{team} {season_year}: "
              f"{len(set(zones_by_name or {}) | set(coverage_by_name or {}))} "
              f"players (flush at its guard check)")

    def _collect_game_targets(season_year, team, per_game_by_name):
        bucket = _bucket_for(season_year, team)
        for name, per_game in (per_game_by_name or {}).items():
            bucket["game_targets"].setdefault(name, {}).update(per_game)

    def _record_totals(season_year, team, totals):
        _bucket_for(season_year, team)["totals"] = dict(totals or {})

    def _begin_team_season(season_year, team):
        # Opening this team-season's window decides the previous
        # one: all of its fetches are done, none of this one's have
        # started, so the registry frontier is exactly its window's
        # end.
        _bucket_for(season_year, team)

    fetch_cfbd_targets_from_plays(
        draft_year, teams_by_year, adopt_stored=False,
        zone_sink=_persist_zones, pbp_sink=_persist_pbp,
        game_targets_sink=_collect_game_targets,
        rush_sink=_persist_rush_zones,
        on_team_season=_record_totals,
        on_team_season_begin=_begin_team_season)

    # Decide the last team-season, then reconcile honestly: any
    # in-scope team-season that was never opened (a time budget cut
    # the crawl short - the driver passes none, so this is a
    # backstop) is neither flushed nor blocked, and the summary
    # says so instead of letting the class pass for complete.
    if windows.open_key is not None:
        _decide(windows.open_key)
    decided = set(flushed_keys) | set(blocked_keys)
    unattempted = sorted(in_scope - decided)
    summary["flushed_team_seasons"] = [list(k) for k in flushed_keys]
    summary["blocked_team_seasons"] = [list(k) for k in blocked_keys]
    summary["unattempted_team_seasons"] = [list(k) for k in unattempted]
    if blocked_keys:
        summary["blocked"] = "fetch_failures"

    print(f"[targets-plays] backfill: class {draft_year}: "
          f"{len(flushed_keys)} team-season(s) flushed, "
          f"{len(blocked_keys)} blocked, "
          f"{len(unattempted)} unattempted, "
          f"{summary['skipped_team_seasons']} skipped as already "
          f"complete; updated {summary['updated']} player-season "
          f"target rows: {summary['by_season']}")
    return summary


def _class_teams_by_year(draft_year: int) -> Dict[int, List[str]]:
    """{season: [team, ...]} from the class's stored source rows -
    the team set every from-plays backfill crawls.  Empty on any
    failure (callers treat it as nothing to do)."""
    from dashboard_services.db import get_conn

    teams_by_year: Dict[int, set] = {}
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT DISTINCT season, team
                    FROM rookie_prospect_source_data
                    WHERE player_id LIKE %s AND team IS NOT NULL
                    """,
                    (_player_id_prefix(draft_year) + "%",),
                )
                rows = cur.fetchall()
    except Exception as exc:
        print(f"[rush-zones] could not load stored teams for class "
              f"{draft_year} - {type(exc).__name__}: {exc}")
        return {}
    for r in rows:
        season = r["season"] if isinstance(r, dict) else r[0]
        team = r["team"] if isinstance(r, dict) else r[1]
        if season is None or not team:
            continue
        teams_by_year.setdefault(int(season), set()).add(team)
    return {yr: sorted(ts) for yr, ts in sorted(teams_by_year.items())}


def backfill_cfbd_rush_zones_from_plays(
    draft_year: int,
    skip_team_seasons: Optional[Set[Tuple[int, str]]] = None,
    on_team_season_done=None,
) -> Dict[str, Any]:
    """
    One-time backfill: compose rookie_prospect_rush_zones for EVERY
    stored season of the class, parsed from CFBD play-by-play text.

    The rush-only sibling of backfill_cfbd_targets_from_plays: it
    drives the same fetch (same per-game target validation, plus the
    rush validation on top) with adopt_stored=False and only the
    rush sink wired, so every team-season's rush composition is a
    fresh from-scratch fold of its rush-validated games and the
    replace-semantics writer overwrites any stored composition
    wholesale.  Targets / zones / PBP are derived in-process as
    usual but land nowhere (no sinks, no targets writes): this
    entry point exists so a class whose target maps are already
    composed can gain its run maps without rewriting them.

    Same per-team-season flush + failure guard as the targets
    backfill (see its docstring): each team-season's buffered rush
    writes flush when the team-season is decided with a clean
    failure window, and are discarded - that team-season only -
    when an unrecovered failure stands in its window.
    skip_team_seasons / on_team_season_done carry the same meaning
    as there.

    Returns {"players": total player-seasons written,
             "teams": team_seasons in scope this run,
             "by_season": {season: players},
             "fetch_failures": unrecovered failures attributed to
             blocked team-seasons, "flushed_team_seasons":
             [[season, team], ...], "blocked_team_seasons":
             [[season, team], ...], "skipped_team_seasons": n,
             "blocked": "fetch_failures" when any team-season
             blocked}.
    """
    teams_by_year = _class_teams_by_year(draft_year)
    summary: Dict[str, Any] = {"players": 0, "teams": 0, "by_season": {},
                               "fetch_failures": 0,
                               "flushed_team_seasons": [],
                               "blocked_team_seasons": [],
                               "skipped_team_seasons": 0,
                               "unattempted_team_seasons": []}
    if not teams_by_year:
        print(f"[rush-zones] backfill: no stored teams for class "
              f"{draft_year}")
        return summary
    if skip_team_seasons:
        skipped = 0
        kept: Dict[int, List[str]] = {}
        for yr, ts in teams_by_year.items():
            remaining = [t for t in ts
                         if (yr, t) not in skip_team_seasons]
            skipped += len(ts) - len(remaining)
            if remaining:
                kept[yr] = remaining
        teams_by_year = kept
        summary["skipped_team_seasons"] = skipped
    summary["teams"] = sum(len(ts) for ts in teams_by_year.values())
    in_scope = {(yr, t) for yr, ts in teams_by_year.items() for t in ts}
    failures_at_start = cfbd_fetch_failure_count()
    windows = _TeamSeasonWindows(failures_at_start)
    buckets: Dict[Tuple[int, str], list] = {}
    flushed_keys: List[Tuple[int, str]] = []
    blocked_keys: List[Tuple[int, str]] = []

    def _report_done(season_year: int, team: str, outcome: str) -> None:
        if on_team_season_done is None:
            return
        try:
            on_team_season_done(season_year, team, outcome)
        except Exception as exc:
            print(f"[rush-zones] WARNING: on_team_season_done "
                  f"callback failed for {team} {season_year}: {exc}")

    def _decide(key) -> None:
        season_year, team = key
        entries = buckets.pop(key, [])
        bad = windows.failures()
        if bad:
            summary["fetch_failures"] += len(bad)
            blocked_keys.append(key)
            print(f"[rush-zones] backfill: BLOCKED team-season "
                  f"{team} {season_year} - {len(bad)} CFBD fetch(es) "
                  f"failed during its composition and were never "
                  f"recovered, so its buffered rush writes were "
                  f"discarded; it stays retryable for the next run. "
                  f"First failures: {bad[:3]}")
            _report_done(season_year, team, "blocked")
            windows.close()
            return
        for _season, _team, zones_by_name, coverage_by_name in entries:
            try:
                n = _write_player_rush_zones(
                    draft_year, season_year, zones_by_name,
                    coverage_by_name)
            except Exception as exc:
                print(f"[rush-zones] WARNING: rush-zone flush failed "
                      f"for {team} {season_year}: {exc}")
                continue
            summary["by_season"][season_year] = (
                summary["by_season"].get(season_year, 0) + n)
            summary["players"] += n
            print(f"[rush-zones] backfill: persisted rush zones for "
                  f"{team} {season_year}: {n} players")
        flushed_keys.append(key)
        _report_done(season_year, team, "flushed")
        windows.close()

    def _bucket_for(season_year, team) -> list:
        key = (int(season_year), team)
        if windows.open_key is not None and windows.open_key != key:
            _decide(windows.open_key)
        if windows.open_key != key:
            windows.begin(int(season_year), team)
        return buckets.setdefault(key, [])

    def _persist_rush_zones(season_year, team, zones_by_name,
                            coverage_by_name):
        # Buffered per team-season, flushed at its own guard check -
        # the same per-team-season FAILURE GUARD as
        # backfill_cfbd_targets_from_plays.
        _bucket_for(season_year, team).append(
            (int(season_year), team, zones_by_name, coverage_by_name))
        print(f"[rush-zones] backfill: composed rush zones for "
              f"{team} {season_year} (flush at its guard check)")

    def _begin_team_season(season_year, team):
        _bucket_for(season_year, team)

    fetch_cfbd_targets_from_plays(
        draft_year, teams_by_year, adopt_stored=False,
        rush_sink=_persist_rush_zones,
        on_team_season_begin=_begin_team_season)

    if windows.open_key is not None:
        _decide(windows.open_key)
    decided = set(flushed_keys) | set(blocked_keys)
    unattempted = sorted(in_scope - decided)
    summary["flushed_team_seasons"] = [list(k) for k in flushed_keys]
    summary["blocked_team_seasons"] = [list(k) for k in blocked_keys]
    summary["unattempted_team_seasons"] = [list(k) for k in unattempted]
    if blocked_keys:
        summary["blocked"] = "fetch_failures"
    print(f"[rush-zones] backfill: class {draft_year}: "
          f"{len(flushed_keys)} team-season(s) flushed, "
          f"{len(blocked_keys)} blocked, {len(unattempted)} "
          f"unattempted; wrote {summary['players']} player-seasons: "
          f"{summary['by_season']}")
    return summary


def run_daily_prospect_targets(draft_year: int) -> Dict[str, Any]:
    """
    Daily-job targets fill, scoped to the LATEST stored season only.

    Why latest only: the grading model reads targets only from the latest
    season (prospect_model calc_utilization_score targets/game, and the TE
    catch rate in calc_efficiency_score, both via _latest_season), so that
    season is where targets move grades.  Older seasons are a separate,
    later catch-up, not a daily cost.  A full 3-season sweep measured
    ~1,800 CFBD calls at the 4s throttle (9-10+ hours); one season is a
    fraction of that, and after the first fill the existing week marks
    make each daily run fetch only the new week.

    Resumable by construction: fetch_cfbd_targets_from_plays fires the
    on_team_season callback per completed team-season and this writes
    that team-season's player targets immediately (with the
    targets >= receptions guard), so a kill loses at most the in-flight
    team-season.  Team-seasons stranded by the Oct 2026 wiped run (marks
    and team totals persisted, zero player targets written) are detected
    and cleared for exactly that team-season before the fetch, never a
    blanket delete.

    Returns a summary dict; raises nothing on missing team data (the
    fetcher returns {}), so the cron step can record health from it.
    """
    from dashboard_services.db import get_conn

    prefix = _player_id_prefix(draft_year)
    summary: Dict[str, Any] = {
        "season": None, "team_seasons": 0, "est_plays_calls": 0,
        "healed": [], "updated": 0, "skipped_guard": 0, "athletes": 0,
    }

    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT DISTINCT season, team
                    FROM rookie_prospect_source_data
                    WHERE player_id LIKE %s AND team IS NOT NULL
                    """,
                    (prefix + "%",),
                )
                rows = cur.fetchall()
    except Exception as exc:
        print(f"[targets-daily] could not load stored teams - "
              f"{type(exc).__name__}: {exc}")
        return summary

    teams_by_season: Dict[int, set] = {}
    for r in rows:
        season = r["season"] if isinstance(r, dict) else r[0]
        team = r["team"] if isinstance(r, dict) else r[1]
        if season is None or not team:
            continue
        teams_by_season.setdefault(int(season), set()).add(team)
    if not teams_by_season:
        print(f"[targets-daily] no stored teams for class {draft_year}")
        return summary

    season = max(teams_by_season)
    teams = sorted(teams_by_season[season])
    summary["season"] = season
    summary["team_seasons"] = len(teams)

    # Self-heal stranded team-seasons before trusting any week marks.
    stranded = detect_stranded_target_team_seasons(draft_year, season, teams)
    for team in stranded:
        print(f"[targets-daily] stranded team-season detected, clearing "
              f"tracking for refetch: {team} {season}")
        clear_target_team_season_tracking(season, team)
    summary["healed"] = stranded

    # Call estimate: unmarked candidate weeks per team, plus one roster
    # call per team.  Logged so the daily cost is visible in cron output.
    candidates = _candidate_weeks(season, _today())
    tracked = _get_fetched_weeks("targets", [season]).get(season, {})
    unmarked = sum(
        len([w for w in candidates if w not in tracked.get(team, set())])
        for team in teams
    )
    est_calls = unmarked + len(teams)
    summary["est_plays_calls"] = est_calls
    print(f"[targets-daily] class {draft_year} latest season {season}: "
          f"{len(teams)} team-seasons, ~{est_calls} CFBD calls estimated "
          f"({unmarked} unmarked team-weeks + {len(teams)} rosters)")

    receptions = _get_existing_receptions(draft_year, [season])
    counters = {"updated": 0, "skipped_guard": 0}

    def _persist_team_season(season_year, team, totals_by_name):
        updated, skipped = _write_player_targets(
            draft_year, int(season_year), totals_by_name, receptions)
        counters["updated"] += updated
        counters["skipped_guard"] += skipped
        print(f"[targets-daily] persisted {team} {season_year}: "
              f"{updated} rows updated, {skipped} guard-skipped")

    def _persist_team_season_zones(season_year, team, zones_by_name,
                                   coverage_by_name):
        n = _write_player_target_zones(
            draft_year, int(season_year), zones_by_name, coverage_by_name)
        print(f"[targets-daily] persisted target zones {team} "
              f"{season_year}: {n} players")

    def _persist_team_season_pbp(season_year, team, rows_by_name):
        n = _write_player_pbp_derived(
            draft_year, int(season_year), rows_by_name)
        print(f"[targets-daily] persisted pbp derived {team} "
              f"{season_year}: {n} players")

    game_targets_collected: Dict[int, Dict[str, Dict[Any, int]]] = {}

    def _collect_game_targets(season_year, team, per_game_by_name):
        season_map = game_targets_collected.setdefault(
            int(season_year), {})
        for name, per_game in (per_game_by_name or {}).items():
            season_map.setdefault(name, {}).update(per_game)

    targets_map = fetch_cfbd_targets_from_plays(
        draft_year, {season: teams}, on_team_season=_persist_team_season,
        zone_sink=_persist_team_season_zones,
        pbp_sink=_persist_team_season_pbp,
        game_targets_sink=_collect_game_targets)
    _persist_derived_game_logs(draft_year, {season: teams})
    _persist_game_log_targets(draft_year, game_targets_collected)
    summary["updated"] = counters["updated"]
    summary["skipped_guard"] = counters["skipped_guard"]
    summary["athletes"] = len(targets_map or {})
    print(f"[targets-daily] done: {summary}")
    return summary


def backfill_cfbd_targets(draft_year: int) -> Dict[str, int]:
    """
    Standalone targets backfill: fills the `targets` column in
    rookie_prospect_source_data for ALL seasons of the class,
    without re-running the full CFBD stats fetch. Returns {"updated": n, "teams": m}.
    """
    from dashboard_services.db import get_conn

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT rp.player_id, rp.name, rsd.team, rsd.season
                FROM rookie_prospects rp
                JOIN rookie_prospect_source_data rsd ON rsd.player_id = rp.player_id
                WHERE rp.draft_class_year = %s AND rsd.team IS NOT NULL
                AND (rsd.targets IS NULL OR rsd.targets = 0)
                """,
                (draft_year,),
            )
            rows = cur.fetchall()
    if not rows:
        print(f"[targets] no prospects missing targets for {draft_year}")
        return {"updated": 0, "teams": 0}

    # Group teams by season
    teams_by_year: Dict[int, set] = {}
    for r in rows:
        season = r["season"] if isinstance(r, dict) else r[3]
        team = r["team"] if isinstance(r, dict) else r[2]
        teams_by_year.setdefault(season, set()).add(team)
    teams_by_year = {yr: sorted(teams) for yr, teams in teams_by_year.items()}

    targets_map = fetch_cfbd_targets(draft_year, teams_by_year, adopt_stored=False)
    if not targets_map:
        total_teams = sum(len(t) for t in teams_by_year.values())
        return {"updated": 0, "teams": total_teams}

    updated = 0
    with get_conn() as conn:
        with conn.cursor() as cur:
            for r in rows:
                pid = r["player_id"] if isinstance(r, dict) else r[0]
                name = r["name"] if isinstance(r, dict) else r[1]
                season = r["season"] if isinstance(r, dict) else r[3]
                t_by_year = targets_map.get(name.lower().strip())
                if not t_by_year:
                    continue
                t = t_by_year.get(season)
                if not t:
                    continue
                cur.execute(
                    """
                    UPDATE rookie_prospect_source_data
                    SET targets = %s
                    WHERE player_id = %s AND season = %s
                    """,
                    (t["targets"], pid, season),
                )
                updated += cur.rowcount
        conn.commit()
    total_teams = sum(len(t) for t in teams_by_year.values())
    print(f"[targets] backfilled targets for {updated} player-seasons ({total_teams} teams)")
    return {"updated": updated, "teams": total_teams}


def _age_from_roster_row(row: Dict[str, Any], draft_year: int) -> Tuple[Optional[float], bool]:
    """
    (exact age at the draft, is_estimate) from a CFBD /roster row; age is
    None when the row carries no date of birth.

    The roster payload as used in this codebase (see the fixtures in
    tests/test_prospect_data_sources.py) carries height, weight,
    position and academic `year` - it does NOT carry a date of birth.
    If a DOB field is ever present it wins (exact age at the April 25
    draft reference date, the ESPN convention).

    The academic `year` field is NEVER converted into an age here: in
    the 2026 roster payload it is wrong on roughly two-thirds of rows
    and reads 1 for proven seniors (Jackson Harris carried four straight
    counting-stat seasons, 2023-2026, and a roster year of 1; the
    2026-12-11 data repair corrected 37 stored ages the old derivation
    had understated). Estimated ages come from class-standing evidence
    instead - see _class_standing_experience.
    """
    dob_raw = row.get("dateOfBirth") or row.get("date_of_birth") or row.get("dob")
    if dob_raw:
        try:
            from .espn_scraper import parse_dob_and_calculate_age
            _iso, age = parse_dob_and_calculate_age(
                str(dob_raw), ref_date=datetime.date(draft_year, 4, 25)
            )
            if age is not None:
                return age, False
        except Exception:
            pass
    return None, False


def _experience_for_standing(standing: Optional[int]) -> Optional[str]:
    if standing is None:
        return None
    if standing >= 4:
        return "SR"
    if standing == 3:
        return "JR"
    if standing == 2:
        return "SO"
    if standing == 1:
        return "FR"
    return None


def _class_standing_experience(
    prospect: Dict[str, Any],
    draft_year: int,
    recruits_by_name: Dict[str, List[Dict[str, Any]]],
) -> Optional[str]:
    """
    Class-standing experience (FR/SO/JR/SR) from evidence the data
    supports - the same derivation the 2026-12-11 age repair applied to
    the stored ages this enrichment used to write. Two independent
    proofs, combined by taking the larger standing (each is a floor on
    how long the player has been in college):

    * Recruiting class year (recruits_by_name is fetch_cfbd_recruiting
      output indexed by normalized name): standing is
      draft_year - recruit_year. When a name carries more than one
      distinct recruit year (namesakes), only a row whose committed
      school sits in the prospect's attended-school set counts.
    * The prospect's own counting-stat seasons: standing is
      (draft_year - 1) - first_season + 1, the class progression the
      discovery eligibility gate uses.

    The CFBD roster `year` field is never consulted: it reads 1 for
    true seniors often enough that an age built on it is a guess
    dressed as data. Returns None when neither proof exists.
    """
    standings: List[int] = []
    rows = recruits_by_name.get(normalize_name(prospect.get("name") or "")) or []
    years = {r.get("recruit_year") for r in rows if r.get("recruit_year")}
    recruit_year = None
    if len(years) == 1:
        recruit_year = years.pop()
    elif len(years) > 1:
        keys = _prospect_school_keys(prospect)
        matched = {
            r.get("recruit_year")
            for r in rows
            if r.get("recruit_year")
            and _team_key(r.get("committed_to") or r.get("committed_school") or "") in keys
        }
        if len(matched) == 1:
            recruit_year = matched.pop()
    if recruit_year:
        standings.append(draft_year - int(recruit_year))
    counting = [
        s.get("season")
        for s in prospect.get("seasons") or []
        if isinstance(s, dict)
        and s.get("season")
        and ((s.get("pass_attempts") or 0) + (s.get("rush_attempts") or 0)
             + (s.get("receptions") or 0) + (s.get("targets") or 0)) > 0
    ]
    if counting:
        standings.append((draft_year - 1) - int(min(counting)) + 1)
    if not standings:
        return None
    return _experience_for_standing(max(standings))


def _enrich_bio_from_cfbd_roster(prospects: List[Dict[str, Any]], draft_year: int) -> List[Dict[str, Any]]:
    """
    Free replacement for Sportradar bio measurements: fill missing
    height_inches/weight_lbs (and age) from the CFBD roster endpoint
    (no extra key).  Matches by canonical player name; only fills fields
    that are currently empty - a present age is never overwritten.

    Age fills: an exact DOB on the roster row wins; otherwise the age is
    estimated from class-standing evidence (recruiting class year, else
    the prospect's own counting-stat seasons - see
    _class_standing_experience) and flagged _age_estimated so a stored
    exact age can still override it downstream. The roster's academic
    `year` field is never used for age: it reads 1 for proven seniors.
    """
    if not CFBD_KEY or not prospects:
        return prospects
    season_year = draft_year - 1  # prospects' final college season
    try:
        data = _cfbd_get("/roster", {"year": season_year}, retries=2) or []
    except Exception as exc:
        print(f"[cfbd] roster bio lookup failed - {type(exc).__name__}: {exc}")
        return prospects
    by_name: Dict[str, Dict[str, Any]] = {}
    for row in data:
        name = normalize_name(f"{row.get('firstName') or ''} {row.get('lastName') or ''}")
        if name and name not in by_name:
            by_name[name] = row
    filled = 0
    ages_filled = 0
    needs_estimate: List[Dict[str, Any]] = []
    for p in prospects:
        row = by_name.get(normalize_name(p.get("name") or ""))
        if not row:
            continue
        if not (p.get("height_inches") and p.get("weight_lbs")):
            h = _safe_int(row.get("height"))
            w = _safe_int(row.get("weight"))
            if h and not p.get("height_inches"):
                p["height_inches"] = h
                filled += 1
            if w and not p.get("weight_lbs"):
                p["weight_lbs"] = w
        if not p.get("age"):
            age, _is_estimate = _age_from_roster_row(row, draft_year)
            if age is not None:
                p["age"] = age
                ages_filled += 1
            else:
                needs_estimate.append(p)
    if needs_estimate:
        # One recruiting pull for the whole batch, only when an estimate
        # is actually needed; fail-soft (an empty map just leaves the
        # stat-season proof to carry the derivation on its own).
        recruits_by_name: Dict[str, List[Dict[str, Any]]] = {}
        try:
            for r in fetch_cfbd_recruiting(draft_year):
                key = r.get("name_lower") or normalize_name(r.get("name") or "")
                if key:
                    recruits_by_name.setdefault(key, []).append(r)
        except Exception as exc:
            print(f"[cfbd] recruiting lookup for age estimates failed - "
                  f"{type(exc).__name__}: {exc}")
        for p in needs_estimate:
            experience = _class_standing_experience(p, draft_year, recruits_by_name)
            if not experience:
                continue
            age = _estimate_age(experience, draft_year)
            if age is not None:
                p["age"] = age
                ages_filled += 1
                p["_age_estimated"] = True
                if not p.get("_experience"):
                    p["_experience"] = experience
    print(f"[cfbd] roster bio filled measurements for {filled} prospects ({season_year} rosters)")
    if ages_filled:
        print(f"[cfbd] roster bio filled ages for {ages_filled} prospects ({season_year} rosters)")
    return prospects


# ─────────────────────────────────────────────────────────────────────
# Always-on breakout discovery
#
# The scan runs on EVERY pipeline run (pipeline Stage 1a merges its
# results into whatever intake Sportradar / the seed produced), not
# only when Sportradar returns nothing: a productive player the
# Sportradar selection missed used to be invisible forever (Austin
# Simmons; Jackson Harris, WR LSU 2026: 57/871/9 and zero prospect
# rows, found 2026-12-11).
#
# Cache-first: every payload is read through the persistent CFBD
# store first (the pass arms the store for its own reads, the same
# save/restore the Stage 0 seeds use). Live fetches are budgeted
# (DISCOVERY_LIVE_CALL_BUDGET, env ROOKIE_DISCOVERY_CALL_BUDGET): a
# payload that is not stored and would exceed the budget is skipped
# and logged as a gap, so a cold cache degrades the pass instead of
# burning the CFBD quota. In the steady state every payload is a
# store hit and the pass costs zero live calls.
#
# Eligibility (draft-eligible = at least three years out of high
# school) has two independent proofs, either suffices:
#   * the CFBD roster class year is 3+ (JR/SR/GR), or
#   * the player has a recorded stat line in a season at least two
#     years before the scan season (he was producing in college
#     three seasons ago counting the current one).
# The roster year alone is NOT trusted: in the 2026 roster payload
# it reads 1 for proven seniors who changed schools (Jackson
# Harris, Reed Harris, Drew Mestemaker, Nick Marsh — and even for
# Jadan Baugh, who never transferred), so a transfers-blind gate
# built on it rejects exactly the players discovery exists to catch.
# The stat-line proof reads the combined season-stats payloads for
# the two prior seasons — the same payloads Stage 0 seeds and
# Stage 2 grades from.
# ─────────────────────────────────────────────────────────────────────

DISCOVERY_SCAN_TOP_N = 50     # per-category yardage leaders scanned (was 30)
DISCOVERY_LIVE_CALL_BUDGET = 6  # max live CFBD fetches per discovery pass


def _discovery_call_budget() -> int:
    raw = (os.environ.get("ROOKIE_DISCOVERY_CALL_BUDGET") or "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            print(f"[discovery] ROOKIE_DISCOVERY_CALL_BUDGET={raw!r} is not "
              "an integer - using the default")
    return DISCOVERY_LIVE_CALL_BUDGET


def _discovery_payload(path: str, params: Dict[str, Any],
                       state: Dict[str, Any]):
    """One payload for the discovery pass, cache-first.

    Store hit -> the stored response, zero live calls. Store miss ->
    one live fetch while the pass budget lasts (the fetch writes
    through the store, so the payload is never bought twice). Store
    miss with the budget spent -> None, and the payload's store key
    is recorded in state["gaps"] so the run log shows exactly what
    the pass could not see.
    """
    if _persist_store_enabled():
        stored = _persist_lookup(_cfbd_store_key(path, params))
        if stored is not _STORE_MISS:
            state["store_hits"] += 1
            return stored
    if state["live"] >= state["budget"]:
        key = _cfbd_store_key(path, params)
        if key not in state["gaps"]:
            state["gaps"].append(key)
        return None
    state["live"] += 1
    try:
        data = _cfbd_get(path, params, retries=2)
    except CfbdBudgetExhausted:
        data = None
    if data is None:
        key = _cfbd_store_key(path, params)
        if key not in state["gaps"]:
            state["gaps"].append(key)
    return data


def discover_breakout_prospects(
    draft_year: int,
    existing_names: Set[str],
    max_new: int = 25,
) -> List[Dict[str, Any]]:
    """
    Free auto-discovery: scan CFB stat leaders for draft-eligible players
    missing from the prospect universe. Catches breakout players the
    curated sources didn't include. Runs on every pipeline run (see the
    section header above for the cache and eligibility design).

    max_new caps the additions PER CATEGORY (it was a single global cap
    until 2026-12-11, which let the passing scan starve the receiving
    scan — the category Jackson Harris was missed in).
    """
    if not CFBD_KEY:
        return []
    season_year = draft_year - 1
    existing = {canonical_prospect_key(n) for n in existing_names if n}
    existing.discard("")

    # Arm the persistent store for this pass's reads (same save/restore
    # as the Stage 0 cache seeds). Without DATABASE_URL the store stays
    # off and the pass reads live within its budget, as before.
    prev_flag = os.environ.get("CFBD_PERSIST_STORE")
    forced = bool(os.environ.get("DATABASE_URL")) and prev_flag != "1"
    if forced:
        os.environ["CFBD_PERSIST_STORE"] = "1"
    try:
        return _discovery_scan(draft_year, season_year, existing, max_new)
    finally:
        if forced:
            if prev_flag is None:
                os.environ.pop("CFBD_PERSIST_STORE", None)
            else:
                os.environ["CFBD_PERSIST_STORE"] = prev_flag


def _discovery_scan(
    draft_year: int,
    season_year: int,
    existing: Set[str],
    max_new: int,
) -> List[Dict[str, Any]]:
    state: Dict[str, Any] = {
        "budget": _discovery_call_budget(),
        "live": 0,
        "store_hits": 0,
        "gaps": [],
    }

    roster = _discovery_payload("/roster", {"year": season_year}, state) or []
    roster_year: Dict[str, int] = {}
    for row in roster:
        name = f"{row.get('firstName') or ''} {row.get('lastName') or ''}".strip().lower()
        if name:
            yr = _safe_int(row.get("year")) or 0
            if yr > roster_year.get(name, 0):
                roster_year[name] = yr

    # Stat-line eligibility proof: any recorded stat in a season at
    # least two years before the scan season. Read the nearer season
    # first — it is the one that proves most players.
    prior_keys: Set[str] = set()
    for prior_year in (season_year - 2, season_year - 3):
        payload = _discovery_payload(
            "/stats/player/season",
            {"year": prior_year, "seasonType": "both"},
            state,
        )
        for row in payload or []:
            key = canonical_prospect_key(row.get("player") or "")
            if key:
                prior_keys.add(key)

    def _eligible(name: str) -> bool:
        if roster_year.get(name.lower(), 0) >= 3:  # 3=JR, 4=SR, 5=GR
            return True
        return canonical_prospect_key(name) in prior_keys

    discovered: List[Dict[str, Any]] = []
    seen_new: Set[str] = set()
    for category, positions in [
        ("passing", {"QB"}),
        ("rushing", {"RB"}),
        ("receiving", {"WR", "TE"}),
    ]:
        data = _discovery_payload(
            "/stats/player/season",
            {"year": season_year, "seasonType": "both", "category": category},
            state,
        ) or []
        leaders = [
            r for r in data
            if r.get("statType") == "YDS" and (r.get("position") or "").upper() in positions
        ]
        leaders.sort(key=lambda r: float(r.get("stat") or 0), reverse=True)
        added_in_category = 0
        for r in leaders[:DISCOVERY_SCAN_TOP_N]:
            if added_in_category >= max_new:
                break
            name = (r.get("player") or "").strip()
            if not name:
                continue
            key = canonical_prospect_key(name)
            if key in existing or key in seen_new or not _eligible(name):
                continue
            seen_new.add(key)
            added_in_category += 1
            discovered.append({
                "player_id": f"ROOKIE_{draft_year}_{_slug(name)}",
                "name": name,
                "position": (r.get("position") or "").upper(),
                "school": r.get("team"),
                "age": None,
                "height_inches": None,
                "weight_lbs": None,
                "state": None,
                "draft_class_year": draft_year,
                "early_declare": False,
                "seasons": [],
                "athleticism": {},
                "source": "cfbd_discovery",
            })
    print(f"[discovery] found {len(discovered)} new draft-eligible stat leaders "
          f"for {draft_year} ({state['store_hits']} store hits, "
          f"{state['live']} live CFBD calls, budget {state['budget']})")
    if state["gaps"]:
        print(f"[discovery] payloads unavailable within the live-call budget "
              f"(pass ran cache-only for these): {state['gaps']}")
    return discovered


def get_seed_prospects(draft_year: int) -> List[Dict[str, Any]]:
    """Return the curated seed dataset for a given draft year."""
    import json
    from pathlib import Path
    
    # Try to load from the most recent JSON file that has data
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / "data"
    
    profile_files = [
        data_dir / "rookie_profiles_latest.json",
    ]
    
    for file_path in profile_files:
        if file_path.exists():
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                
                # Check if this file has actual data (not empty)
                if data.get("count", 0) > 0 and data.get("profiles"):
                    # Filter by draft class year if specified
                    profiles = data["profiles"]
                    if draft_year and data.get("draft_class_year"):
                        if data["draft_class_year"] != draft_year:
                            continue
                    
                    # Add draft_class_year to each prospect record
                    file_draft_year = data.get("draft_class_year", draft_year)
                    for profile in profiles:
                        profile["draft_class_year"] = file_draft_year
                    
                    print(f"[ingestion] Loaded {len(profiles)} seed prospects from {file_path.name}")
                    return profiles
                    
            except Exception as exc:
                print(f"[ingestion] ERROR loading seed data from {file_path.name} - {type(exc).__name__}: {exc}")
                continue
    
    print(f"[ingestion] No seed data found for draft year {draft_year}")

    # Bundled fallback: curated consensus prospect list shipped with the repo
    # (used when Sportradar is unavailable and no prior run exists).
    bundled = Path(__file__).parent / "seed_data" / f"prospects_{draft_year}.json"
    if bundled.exists():
        try:
            with open(bundled, 'r') as f:
                data = json.load(f)
            profiles = data.get("profiles") or []
            if profiles:
                for profile in profiles:
                    profile["draft_class_year"] = draft_year
                print(f"[ingestion] Loaded {len(profiles)} bundled seed prospects from {bundled.name}")
                return profiles
        except Exception as exc:
            print(f"[ingestion] ERROR loading bundled seed {bundled.name} - {type(exc).__name__}: {exc}")
    return []


def prospects_from_mock_draft(mock_picks: List[Dict[str, Any]], draft_year: int) -> List[Dict[str, Any]]:
    """
    Create minimal prospect records from mock draft data.

    This is used as a fallback when no seed data or API data is available.
    """
    prospects = []
    seen_players = set()

    for pick in mock_picks:
        player_name = pick.get("player_name", "").strip()
        if not player_name or player_name in seen_players:
            continue

        seen_players.add(player_name)

        # Generate player_id
        player_id = f"ROOKIE_{draft_year}_{_slug(player_name)}"

        prospects.append({
            "player_id": player_id,
            "name": player_name,
            "position": pick.get("position", ""),
            "school": pick.get("school", ""),
            "draft_class_year": draft_year,
            "age": None,
            "height_inches": None,
            "weight_lbs": None,
            "hometown": None,
            "state": None,
            "early_declare": False,
            "transfer_history": None,
            "headshot_url": None,
        })

    print(f"[ingestion] Created {len(prospects)} prospects from mock draft data")
    return prospects

def normalize_prospect(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure every field expected downstream is present (with None defaults).
    Works on both live CFBD output and seed data.
    """
    p = dict(raw)
    p.setdefault("sleeper_id", None)
    p.setdefault("hometown", None)
    p.setdefault("state", None)
    p.setdefault("transfer_history", None)
    p.setdefault("headshot_url", None)
    p.setdefault("early_declare", False)
    p.setdefault("seasons", [])
    p.setdefault("athleticism", {})

    for s in p["seasons"]:
        s.setdefault("games_played", None)
        for fld in ("pass_yards", "pass_tds", "pass_attempts", "completions", "interceptions",
                    "rush_attempts", "rush_yards", "rush_tds",
                    "receptions", "targets", "receiving_yards", "receiving_tds",
                    "dominator_rating", "market_share_yards", "market_share_tds",
                    "yds_per_carry", "yds_per_reception", "yds_per_attempt",
                    "completion_pct", "td_int_ratio", "team_pass_rate",
                    "team_total_yards", "team_total_tds", "team", "conference",
                    "team_pass_yards", "team_pass_tds", "sagarin_team_rating",
                    "depth_rank", "position_group_size"):
            s.setdefault(fld, None)

    return p


def load_prospects_for_year(draft_year: int) -> List[Dict[str, Any]]:
    """
    Entry point: return normalized prospect list for `draft_year`.

    Merges up to five sources in priority order:

    1. Sportradar (SPORTRADAR_API_KEY)  → player list, bio, height, weight,
                                          school, conference, experience
    2. ESPN search (no key)             → exact age from dateOfBirth
    3. NFLVerse combine.csv (no key)    → forty_yard, vertical, broad_jump,
                                          bench_reps, three_cone, shuttle
    4. CFBD (CFBD_API_KEY)              → per-season college stats,
                                          games_played, market share,
                                          dominator rating
    5. Seed dataset (always available)  → fallback for any missing field;
                                          used entirely when Sportradar is
                                          not configured

    Age priority: ESPN DOB lookup → seed value → Sportradar experience estimate
    """
    print(f"[ingestion] Starting prospect loading for draft year {draft_year}")
    print(f"[ingestion] SPORTRADAR_API_KEY present: {'YES' if SPORTRADAR_KEY else 'NO'}")
    print(f"[ingestion] CFBD_API_KEY present: {'YES' if CFBD_KEY else 'NO'}")
    
    try:
        seed = get_seed_prospects(draft_year) or []
    except Exception as exc:
        print(f"[ingestion] ERROR loading seed prospects - {type(exc).__name__}: {exc}")
        seed = []
    print(f"[ingestion] Loaded {len(seed)} seed prospects")

    # Auto-discovery: catch draft-eligible breakouts the seed missed
    try:
        found = discover_breakout_prospects(draft_year, {p.get("name", "") for p in seed})
        if found:
            print(f"[ingestion] Discovery added {len(found)} prospects")
            seed = seed + found
    except Exception as exc:
        print(f"[ingestion] Discovery failed - {type(exc).__name__}: {exc}")

    # ── No Sportradar key - use seed only ────────────────────────────────────
    if not SPORTRADAR_KEY:
        print(f"[ingestion] FAILED: No SPORTRADAR_API_KEY set - returning seed data only ({len(seed)} prospects)")
        return _enrich_bio_from_cfbd_roster([normalize_prospect(p) for p in seed], draft_year)

    # ── Fetch from all live sources ───────────────────────────────────────────
    if __import__("os").getenv("DISABLE_SPORTRADAR", "").lower() in ("1", "true", "yes"):
        print(f"[ingestion] DISABLE_SPORTRADAR set - using seed data ({len(seed)} prospects)")
        return _enrich_bio_from_cfbd_roster([normalize_prospect(p) for p in seed], draft_year)
    print(f"[ingestion] Fetching Sportradar prospects for {draft_year}")
    try:
        sr_prospects = fetch_sportradar_prospects(draft_year)
    except Exception as exc:
        print(f"[ingestion] ERROR fetching Sportradar prospects - {type(exc).__name__}: {exc}")
        print(f"[ingestion] Falling back to seed data ({len(seed)} prospects)")
        return _enrich_bio_from_cfbd_roster([normalize_prospect(p) for p in seed], draft_year)
    
    if not sr_prospects:
        print(f"[ingestion] FAILED: Sportradar returned no data for {draft_year} - using seed ({len(seed)} prospects)")
        return _enrich_bio_from_cfbd_roster([normalize_prospect(p) for p in seed], draft_year)
    
    print(f"[ingestion] Sportradar returned {len(sr_prospects)} prospects")

    # ESPN age lookup - use the robust scraper (search + athlete API + HTML fallback)
    print(f"[ingestion] Starting ESPN age lookup for {len(sr_prospects)} prospects")
    try:
        from .espn_scraper import fetch_espn_ages_robust
        espn_ages = fetch_espn_ages_robust(
            [p["name"] for p in sr_prospects],
            draft_year,
            prospects_meta=sr_prospects,   # provides school + position for disambiguation
        )
    except Exception as exc:
        print(f"[ingestion] ERROR in ESPN age lookup - {type(exc).__name__}: {exc}")
        espn_ages = {}
    print(f"[ingestion] ESPN ages resolved for {len(espn_ages)} prospects")

    print(f"[ingestion] Resolving ESPN headshots for {len(sr_prospects)} prospects")
    try:
        from .espn_scraper import fetch_espn_headshots
        espn_headshots = fetch_espn_headshots(
            [p["name"] for p in sr_prospects],
            draft_year,
            prospects_meta=sr_prospects,   # provides school + position for disambiguation
        )
    except Exception as exc:
        print(f"[ingestion] ERROR in ESPN headshot lookup - {type(exc).__name__}: {exc}")
        espn_headshots = {}
    print(f"[ingestion] ESPN headshots resolved for {len(espn_headshots)} prospects")

    print(f"[ingestion] Resolving ESPN experience for {len(sr_prospects)} prospects")
    try:
        from .espn_scraper import fetch_espn_experience_via_roster
        espn_experience = fetch_espn_experience_via_roster(sr_prospects)
    except Exception as exc:
        print(f"[ingestion] ERROR in ESPN experience lookup - {type(exc).__name__}: {exc}")
        espn_experience = {}
    print(f"[ingestion] ESPN experience resolved for {len(espn_experience)} prospects")

    print(f"[ingestion] Fetching NFLverse combine data for {draft_year}")
    try:
        combine_data = fetch_nflverse_combine(draft_year)
    except Exception as exc:
        print(f"[ingestion] ERROR fetching NFLverse combine data - {type(exc).__name__}: {exc}")
        combine_data = {}
    print(f"[ingestion] NFLverse combine data loaded for {len(combine_data)} prospects")
    
    print(f"[ingestion] Fetching CFBD college stats for {draft_year}")
    try:
        cfbd_stats = fetch_cfbd_college_stats(
            draft_year, prospects=sr_prospects)
    except Exception as exc:
        print(f"[ingestion] ERROR fetching CFBD stats - {type(exc).__name__}: {exc}")
        cfbd_stats = {}
    print(f"[ingestion] CFBD stats loaded for {len(cfbd_stats)} prospects")

    try:
        seed_by_name = {p["name"].lower(): p for p in seed}
    except Exception as exc:
        print(f"[ingestion] ERROR building seed lookup - {type(exc).__name__}: {exc}")
        seed_by_name = {}
    
    print(f"[ingestion] Starting enrichment of {len(sr_prospects)} Sportradar prospects")

    enriched: List[Dict] = []
    enrichment_errors = 0
    
    for i, sr in enumerate(sr_prospects):
        try:
            name_key = sr["name"].lower()
            seed_p   = seed_by_name.get(name_key)
            nflv     = combine_data.get(name_key, {})
            cfbd_seasons = cfbd_stats.get(canonical_prospect_key(sr["name"]))

            # Start with Sportradar bio
            p: Dict[str, Any] = {
                "player_id":        sr["player_id"],
                "name":             sr["name"],
                "position":         sr["position"],
                "school":           sr["school"] or (seed_p or {}).get("school"),
                "height_inches":    sr["height_inches"] or nflv.get("height_inches") or (seed_p or {}).get("height_inches"),
                "weight_lbs":       sr["weight_lbs"]    or nflv.get("weight_lbs")    or (seed_p or {}).get("weight_lbs"),
                "state":            sr.get("state"),
                "draft_class_year": draft_year,
                "early_declare":    (seed_p or {}).get("early_declare", False),
                "transfer_history": (seed_p or {}).get("transfer_history"),
                "source":           "sportradar",
            }

            # ── Age: ESPN DOB (exact) → seed → ESPN roster experience → Sportradar experience ──
            try:
                p["age"] = (
                    espn_ages.get(name_key) or
                    (seed_p or {}).get("age") or
                    _estimate_age(espn_experience.get(name_key), draft_year) or
                    _estimate_age(sr.get("_experience"), draft_year)
                )
            except Exception as exc:
                print(f"[ingestion] ERROR calculating age for '{sr['name']}' - {type(exc).__name__}: {exc}")
                p["age"] = None

            # ── Headshot: ESPN college headshot via athlete ID ────────────────
            try:
                p["headshot_url"] = (
                    espn_headshots.get(name_key)
                    or (seed_p or {}).get("headshot_url")
                )
            except Exception as exc:
                print(f"[ingestion] ERROR setting headshot for '{sr['name']}' - {type(exc).__name__}: {exc}")
                p["headshot_url"] = None

            # ── Athleticism / combine ─────────────────────────────────────────────
            try:
                seed_ath  = (seed_p or {}).get("athleticism") or {}
                nflv_ath  = nflv.get("athleticism") or {}
                # NFLVerse is authoritative for combine; seed fills any remaining gaps
                p["athleticism"] = {**seed_ath, **nflv_ath}
            except Exception as exc:
                print(f"[ingestion] ERROR merging athleticism for '{sr['name']}' - {type(exc).__name__}: {exc}")
                p["athleticism"] = {}

            # ── College stats ─────────────────────────────────────────────────────
            try:
                if cfbd_seasons:
                    p["seasons"] = cfbd_seasons
                elif seed_p and seed_p.get("seasons"):
                    p["seasons"] = seed_p["seasons"]
                elif sr.get("_conference"):
                    # New player with no stats - inject conference so competition score works
                    p["seasons"] = [{"season": draft_year - 1, "conference": sr["_conference"]}]
                else:
                    p["seasons"] = []
            except Exception as exc:
                print(f"[ingestion] ERROR setting seasons for '{sr['name']}' - {type(exc).__name__}: {exc}")
                p["seasons"] = []

            enriched.append(p)
        except Exception as exc:
            print(f"[ingestion] ERROR enriching prospect '{sr.get('name', 'UNKNOWN')}' (index {i}) - {type(exc).__name__}: {exc}")
            enrichment_errors += 1
        
        if len(enriched) % 50 == 0:
            print(f"[ingestion] Enriched {len(enriched)}/{len(sr_prospects)} prospects ({enrichment_errors} errors)")

    # Seed players not returned by Sportradar
    try:
        sr_names  = {p["name"].lower() for p in sr_prospects}
        seed_only = [p for p in seed if p["name"].lower() not in sr_names]
        if seed_only:
            print(f"[ingestion] {len(seed_only)} seed prospects not in Sportradar - appending")
    except Exception as exc:
        print(f"[ingestion] ERROR processing seed-only prospects - {type(exc).__name__}: {exc}")
        seed_only = []

    final = enriched + seed_only
    print(
        f"[ingestion] COMPLETE: {len(final)} total prospects for {draft_year}  "
        f"(Sportradar: {len(enriched)} | combine: {sum(1 for p in enriched if p.get('athleticism'))} matched | CFBD stats: {sum(1 for p in enriched if cfbd_stats.get(canonical_prospect_key(p['name'])))} matched | seed-only: {len(seed_only)} | enrichment errors: {enrichment_errors})"
    )
    
    try:
        return [normalize_prospect(p) for p in final]
    except Exception as exc:
        print(f"[ingestion] ERROR normalizing prospects - {type(exc).__name__}: {exc}")
        # Return unnormalized data as fallback
        return final
