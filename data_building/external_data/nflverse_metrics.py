"""
Build redistributable advanced metrics from the nflverse ecosystem:

  - NGS receiving (2016+) via nfl_data_py.import_ngs_data
      avg_separation, avg_cushion, intended air yards, YAC / xYAC, catch %
  - NGS passing (2016+)
      time to throw, aggressiveness, completed air yards, CPOE, air yards to sticks
  - NGS rushing (2016+)
      RYOE, efficiency, time to LOS, 8+ defender rate
  - FTN charting (2022+) joined to play-by-play
      drop_rate, contested_catch_rate, uncatchable_tgt_rate, adj completion,
      play-action / out-of-pocket / blitz splits, stacked-box EPA
  - Play-by-play EPA family
      passing/rushing/receiving EPA, CPOE, success rates, sack/scramble,
      PACR/RACR, QB hit rate, explosive pass rate, EPA per rush/target

Unlike PFF/SumerSports, these sources are redistributable, so the derived
columns are safe to display publicly. They populate the same drop_rate /
contested_catch_rate / avg_depth_of_target columns the PFF importer uses (plus
new ngs_* columns), and the season reader coalesces all snapshot rows so these
merge with the computed + PFF snapshots for the same season.

nfl_data_py is an optional dependency; every builder degrades to {} if it (or the
underlying data) is unavailable, mirroring pfr_snap_counts.py.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# NGS / FTN player-tracking data only exists from these seasons on.
NGS_FLOOR = 2016
FTN_FLOOR = 2022

_GSIS_TO_SLEEPER: Optional[Dict[str, str]] = None


def _gsis_to_sleeper() -> Dict[str, str]:
    """Crosswalk nflverse gsis_id -> Sleeper id using nfl_data_py.import_ids().

    Cached for the life of the process. Returns {} if unavailable.
    """
    global _GSIS_TO_SLEEPER
    if _GSIS_TO_SLEEPER is not None:
        return _GSIS_TO_SLEEPER

    mapping: Dict[str, str] = {}
    try:
        import nfl_data_py as nfl  # optional dependency
        ids = nfl.import_ids()
        for _, row in ids.iterrows():
            gsis = row.get("gsis_id")
            sleeper = row.get("sleeper_id")
            if gsis is None or sleeper is None:
                continue
            gsis = str(gsis).strip()
            # sleeper_id often arrives as a float (e.g. 4034.0); normalise.
            try:
                sleeper = str(int(float(sleeper)))
            except (ValueError, TypeError):
                sleeper = str(sleeper).strip()
            if gsis and sleeper and sleeper.lower() != "nan":
                mapping[gsis] = sleeper
    except Exception as e:
        print(f"[nflverse_metrics] id crosswalk unavailable ({e})")

    _GSIS_TO_SLEEPER = mapping
    return mapping


def season_team_by_sleeper(season: int) -> Dict[str, str]:
    """{sleeper_id: team} for the team each player was ROSTERED on in `season`,
    from nfl_data_py seasonal rosters (weekly rosters as a fallback).

    Used to stamp the correct HISTORICAL team on a season's usage rows, instead of
    the player's current players_index team — otherwise a trade rewrites the past
    (a player's prior-season row shows their new team) and breaks vacated-opportunity
    detection. Returns {} when nfl_data_py or the data is unavailable, so callers can
    fall back to the current-team behavior.
    """
    xwalk = _gsis_to_sleeper()
    if not xwalk:
        return {}
    out: Dict[str, str] = {}
    try:
        import nfl_data_py as nfl  # optional dependency
        df = None
        for fn in ("import_seasonal_rosters", "import_weekly_rosters", "import_rosters"):
            f = getattr(nfl, fn, None)
            if f is None:
                continue
            try:
                df = f([season])
            except Exception:
                df = None
            if df is not None and not df.empty:
                break
        if df is None or df.empty:
            return {}
        # Weekly rosters carry a week column — keep the latest week per player so a
        # mid-season move resolves to the team they finished the year on.
        if "week" in df.columns:
            df = df.sort_values("week").groupby("player_id", as_index=False).last()
        for _, row in df.iterrows():
            gsis = row.get("player_id")
            if gsis is None:
                gsis = row.get("gsis_id")
            team = row.get("team")
            if gsis is None or team is None:
                continue
            sid = xwalk.get(str(gsis).strip())
            if not sid:
                continue
            t = str(team).strip()
            if t and t.lower() != "nan":
                out[sid] = t
    except Exception as e:
        print(f"[nflverse_metrics] season roster teams unavailable ({e})")
    return out


def _f(v) -> Optional[float]:
    """Coerce to float, treating NaN/None/blank as None."""
    if v is None:
        return None
    try:
        f = float(v)
    except (ValueError, TypeError):
        return None
    if f != f:  # NaN
        return None
    return f


# PFR advanced rushing (yards before/after contact) via the nflverse
# pfr_advstats release. Season files exist from 2018 on.
PFR_ADVSTATS_FLOOR = 2018
PFR_ADVSTATS_RUSH_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "pfr_advstats/advstats_week_rush_{season}.csv"
)
# Passing (bad throws) and receiving (drops) from the same release. Both are
# PFR human charting, not PFF. Neither file carries attempts/targets
# denominators, so callers join those from Sleeper weekly data.
PFR_ADVSTATS_PASS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "pfr_advstats/advstats_week_pass_{season}.csv"
)
PFR_ADVSTATS_REC_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "pfr_advstats/advstats_week_rec_{season}.csv"
)
# Same id file nfl_data_py uses; direct download fallback when it is missing.
_DP_PLAYERIDS_URL = (
    "https://github.com/dynastyprocess/data/raw/master/files/db_playerids.csv"
)

_PFR_TO_SLEEPER: Optional[Dict[str, str]] = None


def _download_pfr_advstats_csv(kind: str, url: str, season: int,
                               max_age_hours: float = 6.0) -> Optional[str]:
    """Cached download of one nflverse pfr_advstats weekly CSV.

    Returns the local path, or None when the download fails and no cached
    copy exists. A stale cache beats nothing: a network blip must not wipe
    the metric. Shared by the season snapshot merges and the weekly builder.
    """
    import time
    import urllib.request
    from pathlib import Path

    from utils.data_cache import CACHE_DIR

    dest = Path(CACHE_DIR) / f"pfr_advstats_week_{kind}_{season}.csv"
    try:
        if dest.exists() and (time.time() - dest.stat().st_mtime) < max_age_hours * 3600:
            return str(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            url.format(season=int(season)),
            headers={"User-Agent": "fantasy-dashboard"},
        )
        tmp = dest.with_name(dest.name + ".tmp")
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
            out.write(resp.read())
        tmp.replace(dest)
        return str(dest)
    except Exception as e:
        print(f"[nflverse_metrics] PFR advstats {kind} download failed ({e})")
        return str(dest) if dest.exists() else None


def download_pfr_advstats_rush_csv(season: int, max_age_hours: float = 6.0) -> Optional[str]:
    """Cached download of the PFR weekly advanced rushing CSV.

    Returns the local path, or None when the download fails and no cached
    copy exists. A stale cache beats nothing: a network blip must not wipe
    the metric. Shared by the season snapshot merge and the weekly builder.
    """
    return _download_pfr_advstats_csv("rush", PFR_ADVSTATS_RUSH_URL, season, max_age_hours)


def download_pfr_advstats_pass_csv(season: int, max_age_hours: float = 6.0) -> Optional[str]:
    """Cached download of the PFR weekly advanced passing CSV (bad throws)."""
    return _download_pfr_advstats_csv("pass", PFR_ADVSTATS_PASS_URL, season, max_age_hours)


def download_pfr_advstats_rec_csv(season: int, max_age_hours: float = 6.0) -> Optional[str]:
    """Cached download of the PFR weekly advanced receiving CSV (drops)."""
    return _download_pfr_advstats_csv("rec", PFR_ADVSTATS_REC_URL, season, max_age_hours)


def _pfr_to_sleeper() -> Dict[str, str]:
    """Crosswalk PFR player id -> Sleeper id.

    Prefers nfl_data_py.import_ids(); falls back to downloading the
    DynastyProcess id file directly (stdlib csv, no pandas). Cached for the
    life of the process. Returns {} when neither source is available.
    """
    global _PFR_TO_SLEEPER
    if _PFR_TO_SLEEPER is not None:
        return _PFR_TO_SLEEPER

    mapping: Dict[str, str] = {}

    def _norm_sleeper(v) -> Optional[str]:
        if v is None or v == "":
            return None
        try:
            text = str(int(float(v)))
        except (ValueError, TypeError):
            text = str(v).strip()
        if not text or text.lower() in ("nan", "none", "null"):
            return None
        return text

    try:
        import nfl_data_py as nfl  # optional dependency
        ids = nfl.import_ids()
        cols = {str(c).lower(): c for c in ids.columns}
        pfr_c = cols.get("pfr_id") or cols.get("pfr_player_id")
        slp_c = cols.get("sleeper_id")
        if pfr_c and slp_c:
            for _, row in ids.iterrows():
                pfr = str(row.get(pfr_c) or "").strip()
                slp = _norm_sleeper(row.get(slp_c))
                if pfr and pfr.lower() != "nan" and slp:
                    mapping.setdefault(pfr, slp)
    except Exception as e:
        print(f"[nflverse_metrics] pfr crosswalk via nfl_data_py unavailable ({e})")

    if not mapping:
        try:
            import csv
            import tempfile
            import urllib.request
            from pathlib import Path

            dest = Path(tempfile.gettempdir()) / "db_playerids.csv"
            if not dest.exists():
                req = urllib.request.Request(
                    _DP_PLAYERIDS_URL, headers={"User-Agent": "fantasy-dashboard"})
                with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
                    out.write(resp.read())
            with dest.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    pfr = str(row.get("pfr_id") or "").strip()
                    slp = _norm_sleeper(row.get("sleeper_id"))
                    if pfr and pfr.lower() != "nan" and slp:
                        mapping.setdefault(pfr, slp)
        except Exception as e:
            print(f"[nflverse_metrics] pfr crosswalk direct download unavailable ({e})")

    _PFR_TO_SLEEPER = mapping
    return mapping


def build_pfr_contact_yards_weekly(season: int) -> Dict[Tuple[str, int], Dict[str, float]]:
    """Per-(sleeper_id, week) yards before/after contact per carry (PFR).

    The advstats release is natively weekly, so each row already carries the
    week's carries; per-carry is that week's YBC / carries (never an average
    of averages). w_carries is the volume weight for range re-aggregation.
    Returns {} when the feed or the id crosswalk is unavailable.
    """
    out: Dict[Tuple[str, int], Dict[str, float]] = {}
    if season < PFR_ADVSTATS_FLOOR:
        return out
    csv_path = download_pfr_advstats_rush_csv(season)
    if not csv_path:
        return out
    crosswalk = _pfr_to_sleeper()
    if not crosswalk:
        print("[nflverse_metrics] PFR contact yards skipped: no id crosswalk")
        return out
    try:
        import csv

        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if str(row.get("game_type", "REG")).upper() != "REG":
                    continue
                try:
                    week = int(float(row.get("week") or 0))
                except (ValueError, TypeError):
                    continue
                if week <= 0:
                    continue
                pid = crosswalk.get(str(row.get("pfr_player_id") or "").strip())
                if not pid:
                    continue
                carries = _f(row.get("carries"))
                ybc = _f(row.get("rushing_yards_before_contact"))
                yac = _f(row.get("rushing_yards_after_contact"))
                if not carries or carries <= 0:
                    continue
                cols = out.setdefault((pid, week), {})
                cols["ybc_per_carry"] = round((ybc or 0.0) / carries, 2)
                cols["yac_per_carry"] = round((yac or 0.0) / carries, 2)
                cols["w_carries"] = round(carries, 1)
    except Exception as e:
        print(f"[nflverse_metrics] PFR contact yards weekly build failed ({e})")
    return out


def _apply_weekly_wopr(
    out: Dict[Tuple[str, int], Dict[str, float]],
    teams_by_pid: Dict[str, str],
) -> None:
    """Weekly WOPR (1.5 * target share + 0.7 * air-yards share), in place.

    Same Hermsmeyer weighting as the season snapshot, at week granularity,
    from the pbp-derived weekly targets + air yards already in each row.
    Team-week totals come from teams_by_pid (current team wins for traded
    players, same approximation as the season rollup). Rows whose team-week
    has no volume are skipped.
    """
    _team_wk_ay: Dict[Tuple[str, int], float] = {}
    _team_wk_tg: Dict[Tuple[str, int], float] = {}
    for (pid, week), cols in out.items():
        team = str(teams_by_pid.get(str(pid)) or "").upper()
        if not team:
            continue
        ay = cols.get("w_rec_air_yards") or 0.0
        tg = cols.get("w_targets") or 0.0
        if ay <= 0 and tg <= 0:
            continue
        key = (team, week)
        _team_wk_ay[key] = _team_wk_ay.get(key, 0.0) + ay
        _team_wk_tg[key] = _team_wk_tg.get(key, 0.0) + tg
    for (pid, week), cols in out.items():
        team = str(teams_by_pid.get(str(pid)) or "").upper()
        key = (team, week)
        tay = _team_wk_ay.get(key) or 0.0
        ttg = _team_wk_tg.get(key) or 0.0
        if tay <= 0 or ttg <= 0:
            continue
        ay = cols.get("w_rec_air_yards") or 0.0
        tg = cols.get("w_targets") or 0.0
        if ay <= 0 and tg <= 0:
            continue
        cols["wopr"] = round(1.5 * (tg / ttg) + 0.7 * (ay / tay), 3)


def build_pfr_broken_tackles_weekly(season: int) -> Dict[Tuple[str, int], Dict[str, float]]:
    """Per-(sleeper_id, week) broken tackles, rushing + receiving (PFR charting).

    Reads the advstats rush and rec weekly files; the rush file populates
    rushing_broken_tackles and the rec file receiving_broken_tackles (the
    cross columns are empty in each), so summing both files per player-week
    is safe. Coverage starts 2018. Returns {} when the feed or the id
    crosswalk is unavailable.
    """
    out: Dict[Tuple[str, int], Dict[str, float]] = {}
    if season < PFR_ADVSTATS_FLOOR:
        return out
    crosswalk = _pfr_to_sleeper()
    if not crosswalk:
        print("[nflverse_metrics] PFR broken tackles skipped: no id crosswalk")
        return out
    try:
        import csv

        for csv_path in (
            download_pfr_advstats_rush_csv(season),
            download_pfr_advstats_rec_csv(season),
        ):
            if not csv_path:
                continue
            with open(csv_path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if str(row.get("game_type", "REG")).upper() != "REG":
                        continue
                    try:
                        week = int(float(row.get("week") or 0))
                    except (ValueError, TypeError):
                        continue
                    if week <= 0:
                        continue
                    pid = crosswalk.get(str(row.get("pfr_player_id") or "").strip())
                    if not pid:
                        continue
                    btk = (_f(row.get("rushing_broken_tackles")) or 0.0) + (
                        _f(row.get("receiving_broken_tackles")) or 0.0
                    )
                    if btk <= 0:
                        continue
                    cols = out.setdefault((pid, week), {})
                    cols["broken_tackles"] = round(
                        cols.get("broken_tackles", 0.0) + btk, 1
                    )
    except Exception as e:
        print(f"[nflverse_metrics] PFR broken tackles weekly build failed ({e})")
    return out


def build_pfr_catchable_weekly(season: int) -> Dict[Tuple[str, int], Dict[str, float]]:
    """Per-(sleeper_id, week) bad-throw / drop counts (PFR charting).

    Reads the advstats pass file (passing_bad_throws) and rec file
    (receiving_drop). Both are PFR human charting, not PFF. Neither file
    carries attempts/targets denominators, so this returns counts only and
    the caller joins denominators (Sleeper weekly pass_att / targets, or the
    pbp w_pass_att / w_targets weights). Season aggregation must total the
    counts first, never average a pct column. A row with an explicit zero
    count is meaningful (charted, none observed) and is kept.

    The pass file pass also returns times_pressured / times_sacked counts
    (keys pressured / sacked_taken) for pressure_rate_faced; those columns
    are only read when the file actually carries them, so a renamed column
    skips loudly (warning) instead of fabricating a season of zeros.
    Returns {} when the feed or the id crosswalk is unavailable.
    """
    out: Dict[Tuple[str, int], Dict[str, float]] = {}
    if season < PFR_ADVSTATS_FLOOR:
        return out
    pass_path = download_pfr_advstats_pass_csv(season)
    rec_path = download_pfr_advstats_rec_csv(season)
    if not pass_path and not rec_path:
        return out
    crosswalk = _pfr_to_sleeper()
    if not crosswalk:
        print("[nflverse_metrics] PFR catchable pct skipped: no id crosswalk")
        return out
    try:
        import csv

        def _read(path: str, count_col: str, out_key: str) -> None:
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if count_col not in (reader.fieldnames or []):
                    print(f"[nflverse_metrics] WARNING: PFR file missing "
                          f"column {count_col}; {out_key} skipped for {season}")
                    return
                for row in reader:
                    if str(row.get("game_type", "REG")).upper() != "REG":
                        continue
                    try:
                        week = int(float(row.get("week") or 0))
                    except (ValueError, TypeError):
                        continue
                    if week <= 0:
                        continue
                    pid = crosswalk.get(str(row.get("pfr_player_id") or "").strip())
                    if not pid:
                        continue
                    try:
                        count = float(row.get(count_col) or 0)
                    except (TypeError, ValueError):
                        continue
                    cols = out.setdefault((pid, week), {})
                    cols[out_key] = cols.get(out_key, 0.0) + count

        if pass_path:
            _read(pass_path, "passing_bad_throws", "bad_throws")
            _read(pass_path, "times_pressured", "pressured")
            _read(pass_path, "times_sacked", "sacked_taken")
        if rec_path:
            _read(rec_path, "receiving_drop", "drops")
    except Exception as e:
        print(f"[nflverse_metrics] PFR catchable weekly build failed ({e})")
    return out


def _apply_catchable_weekly(
    out: Dict[Tuple[str, int], Dict[str, float]],
    counts: Dict[Tuple[str, int], Dict[str, float]],
) -> None:
    """Derive weekly catchable % in place from PFR count rows.

    catchable_pass_pct = 1 - bad_throws / w_pass_att; catchable_tgt_pct =
    1 - drops / w_targets (0-100 scale). Zero denominators are skipped. An
    explicit zero count with positive volume yields 100.0.
    """
    for (pid, week), pfr_cols in counts.items():
        row = out.setdefault((pid, week), {})
        bad = pfr_cols.get("bad_throws")
        if bad is not None:
            att = row.get("w_pass_att") or 0.0
            if att > 0:
                row["catchable_pass_pct"] = round((att - bad) / att * 100.0, 1)
        drops = pfr_cols.get("drops")
        if drops is not None:
            tgt = row.get("w_targets") or 0.0
            if tgt > 0:
                row["catchable_tgt_pct"] = round((tgt - drops) / tgt * 100.0, 1)


def _apply_pressure_weekly(
    out: Dict[Tuple[str, int], Dict[str, float]],
    counts: Dict[Tuple[str, int], Dict[str, float]],
) -> None:
    """Derive weekly pressure rate faced in place from PFR count rows.

    pressure_rate_faced = times_pressured / (pass attempts + sacks taken)
    (0-100 scale). The denominator is the pbp w_pressure_opps weight the
    weekly passer loop stored; weeks without it are skipped, never faked.
    """
    for (pid, week), pfr_cols in counts.items():
        pressured = pfr_cols.get("pressured")
        if pressured is None:
            continue
        row = out.setdefault((pid, week), {})
        denom = row.get("w_pressure_opps") or 0.0
        if denom > 0:
            row["pressure_rate_faced"] = round(pressured / denom * 100.0, 1)


def build_pfr_rec_broken_tackles_weekly(
        season: int) -> Dict[Tuple[str, int], float]:
    """Per-(sleeper_id, week) RECEIVING broken-tackle counts (PFR charting).

    Dedicated reader for rec_broken_tackles_per_reception: unlike
    build_pfr_broken_tackles_weekly (which merges rush + rec into one
    "broken_tackles" and skips zero rows), this reads only the advstats
    receiving file's receiving_broken_tackles and KEEPS explicit zero rows:
    a charted zero is a real 0.00 per reception, not missing data. Returns
    {} when the feed or crosswalk is unavailable; a file missing the
    column warns and returns {} rather than fabricating zeros.
    """
    out: Dict[Tuple[str, int], float] = {}
    if season < PFR_ADVSTATS_FLOOR:
        return out
    rec_path = download_pfr_advstats_rec_csv(season)
    if not rec_path:
        return out
    crosswalk = _pfr_to_sleeper()
    if not crosswalk:
        print("[nflverse_metrics] PFR rec broken tackles skipped: no id crosswalk")
        return out
    try:
        import csv
        with open(rec_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if "receiving_broken_tackles" not in (reader.fieldnames or []):
                print("[nflverse_metrics] WARNING: PFR rec file missing "
                      "receiving_broken_tackles; "
                      f"rec_broken_tackles_per_reception skipped for {season}")
                return {}
            for row in reader:
                if str(row.get("game_type", "REG")).upper() != "REG":
                    continue
                try:
                    week = int(float(row.get("week") or 0))
                except (ValueError, TypeError):
                    continue
                if week <= 0:
                    continue
                pid = crosswalk.get(str(row.get("pfr_player_id") or "").strip())
                if not pid:
                    continue
                try:
                    count = float(row.get("receiving_broken_tackles") or 0)
                except (TypeError, ValueError):
                    continue
                key = (pid, week)
                out[key] = out.get(key, 0.0) + count
    except Exception as e:
        print(f"[nflverse_metrics] PFR rec broken tackles read failed for {season} ({e})")
        return {}
    return out


def _apply_rec_broken_tackles_weekly(
    out: Dict[Tuple[str, int], Dict[str, float]],
    counts: Dict[Tuple[str, int], float],
) -> None:
    """Derive weekly broken tackles per reception in place.

    Value = PFR receiving broken tackles / pbp receptions (w_receptions),
    2 decimals, NOT a percentage. Weeks with no receptions are skipped.
    """
    for (pid, week), count in counts.items():
        row = out.setdefault((pid, week), {})
        recs = row.get("w_receptions") or 0.0
        if recs > 0:
            row["rec_broken_tackles_per_reception"] = round(count / recs, 2)


def _flag(v) -> float:
    """Treat bools / 0-1 flags as 0.0 or 1.0; missing/NaN → 0.0."""
    f = _f(v)
    if f is None:
        return 0.0
    return 1.0 if f else 0.0


def _rate_pct(numer: float, denom: float, digits: int = 1) -> Optional[float]:
    """(numer / denom) * 100, or None when denom is empty."""
    if denom and denom > 0:
        return round(float(numer) / float(denom) * 100.0, digits)
    return None


def _passer_rating(att: float, cmp_: float, yds: float, td: float,
                   ints: float) -> Optional[float]:
    """Standard NFL passer rating from AGGREGATE counting stats.

    The formula is non-linear in the aggregates, so callers must total the
    counting stats first and apply it once (never average per-play or
    per-week ratings). None when there are no attempts.
    """
    if not att or att <= 0:
        return None

    def _clamp(x):
        return min(max(x, 0.0), 2.375)

    a = _clamp((cmp_ / att - 0.3) * 5)
    b = _clamp((yds / att - 3) * 0.25)
    c = _clamp((td / att) * 20)
    d = _clamp(2.375 - (ints / att) * 25)
    return round((a + b + c + d) / 6 * 100, 1)


def _created_separation(sep: Optional[float], cushion: Optional[float]) -> Optional[float]:
    """Yards of separation created vs the pre-snap cushion (sep − cushion)."""
    if sep is None or cushion is None:
        return None
    return round(float(sep) - float(cushion), 2)


def _apply_created_separation(row: Dict[str, float]) -> None:
    created = _created_separation(
        row.get("ngs_avg_separation"), row.get("ngs_avg_cushion"))
    if created is not None:
        row["ngs_created_separation"] = created


def _aggregate_ngs_weekly_records(records: List[Dict[str, Any]], stat_type: str) -> List[Dict[str, Any]]:
    """Aggregate NGS record dictionaries without importing pandas."""
    weights = {
        "receiving": {
            "avg_separation": "targets", "avg_cushion": "targets",
            "avg_intended_air_yards": "targets", "catch_percentage": "targets",
            "avg_yac": "receptions", "avg_expected_yac": "receptions",
            "avg_yac_above_expectation": "receptions",
        },
        "passing": {
            "avg_time_to_throw": "attempts", "aggressiveness": "attempts",
            "avg_completed_air_yards": "attempts",
            "avg_air_yards_differential": "attempts",
            "avg_air_yards_to_sticks": "attempts",
            "completion_percentage_above_expectation": "attempts",
        },
        "rushing": {
            "rush_yards_over_expected_per_att": "rush_attempts",
            "efficiency": "rush_attempts", "avg_time_to_los": "rush_attempts",
            "percent_attempts_gte_eight_defenders": "rush_attempts",
        },
    }[stat_type]
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(str(record.get("player_gsis_id") or ""), []).append(record)
    output = []
    for gsis, group in grouped.items():
        row: Dict[str, Any] = {"player_gsis_id": gsis, "season_type": "REG", "week": 0}
        if stat_type == "rushing":
            values = [_f(r.get("rush_yards_over_expected")) for r in group]
            present = [v for v in values if v is not None]
            if present:
                row["rush_yards_over_expected"] = sum(present)
        if stat_type == "passing":
            values = [_f(r.get("max_completed_air_distance")) for r in group]
            present = [v for v in values if v is not None]
            if present:
                row["max_completed_air_distance"] = max(present)
        for metric, weight in weights.items():
            pairs = [(_f(r.get(metric)), _f(r.get(weight))) for r in group]
            valid = [(value, volume) for value, volume in pairs
                     if value is not None and volume is not None and volume > 0]
            denominator = sum(volume for _, volume in valid)
            if denominator > 0:
                row[metric] = sum(value * volume for value, volume in valid) / denominator
        output.append(row)
    return output


def _ngs_season_rows(df, stat_type: str):
    """Prefer NGS week-zero summaries; safely aggregate published weeks.

    Weekly rates are volume-weighted by their natural opportunity count.  A
    rate without a usable denominator is left null rather than averaging weekly
    percentages. Counting metrics sum and max-distance metrics take the max.
    """
    reg = df[df["season_type"] == "REG"]
    summary = reg[reg["week"] == 0]
    if not summary.empty:
        return summary
    weekly = reg[reg["week"] > 0]
    if weekly.empty:
        return weekly
    records = _aggregate_ngs_weekly_records(weekly.to_dict("records"), stat_type)
    # Intended-air-yards team share cannot be reconstructed without its team
    # denominator, so it intentionally remains null in weekly fallback.
    return type(df)(records)


def build_ngs_receiving_for_season(season: int) -> Dict[str, Dict[str, float]]:
    """Return {sleeper_id: {ngs columns}} for a season's NGS receiving data.

    Uses the NGS season-summary rows (week == 0). Also mirrors NGS intended air
    yards into avg_depth_of_target so the existing aDOT tile renders without PFF.
    """
    if season < NGS_FLOOR:
        print(f"[nflverse_metrics] {season} < NGS floor ({NGS_FLOOR}); skipping NGS")
        return {}

    try:
        import nfl_data_py as nfl
        df = nfl.import_ngs_data(stat_type="receiving", years=[season])
    except Exception as e:
        print(f"[nflverse_metrics] NGS receiving unavailable for {season} ({e})")
        return {}

    if df is None or df.empty:
        return {}

    df = _ngs_season_rows(df, "receiving")
    crosswalk = _gsis_to_sleeper()

    out: Dict[str, Dict[str, float]] = {}
    for _, r in df.iterrows():
        gsis = str(r.get("player_gsis_id") or "").strip()
        pid = crosswalk.get(gsis)
        if not pid:
            continue

        intended_ay = _f(r.get("avg_intended_air_yards"))
        row: Dict[str, float] = {}
        for src, dst in (
            ("avg_separation", "ngs_avg_separation"),
            ("avg_cushion", "ngs_avg_cushion"),
            ("avg_intended_air_yards", "ngs_avg_intended_air_yards"),
            ("percent_share_of_intended_air_yards", "ngs_pct_share_intended_air_yards"),
            ("avg_yac", "ngs_avg_yac"),
            ("avg_expected_yac", "ngs_avg_expected_yac"),
            ("avg_yac_above_expectation", "ngs_avg_yac_above_expectation"),
            ("catch_percentage", "ngs_catch_pct"),
        ):
            val = _f(r.get(src))
            if val is not None:
                row[dst] = val

        # Fill the shared aDOT column from NGS when present (yards scale matches).
        if intended_ay is not None:
            row["avg_depth_of_target"] = intended_ay

        _apply_created_separation(row)
        if row:
            out[pid] = row
    return out


def build_ngs_passing_for_season(season: int) -> Dict[str, Dict[str, float]]:
    """Return {sleeper_id: {ngs passing columns}} for a season's NGS passing data.

    Time-to-throw, aggressiveness, and air-yards differentials are the closest
    open substitutes for PFF time-to-throw / big-time-throw style QB tiles.
    """
    if season < NGS_FLOOR:
        return {}

    try:
        import nfl_data_py as nfl
        df = nfl.import_ngs_data(stat_type="passing", years=[season])
    except Exception as e:
        print(f"[nflverse_metrics] NGS passing unavailable for {season} ({e})")
        return {}

    if df is None or df.empty:
        return {}

    df = _ngs_season_rows(df, "passing")
    crosswalk = _gsis_to_sleeper()

    out: Dict[str, Dict[str, float]] = {}
    for _, r in df.iterrows():
        pid = crosswalk.get(str(r.get("player_gsis_id") or "").strip())
        if not pid:
            continue
        row: Dict[str, float] = {}
        for src, dst in (
            ("avg_time_to_throw", "ngs_avg_time_to_throw"),
            ("aggressiveness", "ngs_aggressiveness"),
            ("avg_completed_air_yards", "ngs_avg_completed_air_yards"),
            ("avg_air_yards_differential", "ngs_avg_air_yards_differential"),
            ("avg_air_yards_to_sticks", "ngs_avg_air_yards_to_sticks"),
            ("completion_percentage_above_expectation", "ngs_cpoe"),
            ("max_completed_air_distance", "ngs_max_completed_air_distance"),
        ):
            val = _f(r.get(src))
            if val is not None:
                row[dst] = round(val, 2)
        if row:
            out[pid] = row
    return out


def build_ngs_rushing_for_season(season: int) -> Dict[str, Dict[str, float]]:
    """Return {sleeper_id: {...}} of NGS rushing metrics (RYOE, efficiency).

    A free 'creation' metric for backs — the closest open equivalent to PFF's
    elusive rating (yards generated beyond what blocking/situation expected).
    """
    if season < NGS_FLOOR:
        return {}

    try:
        import nfl_data_py as nfl
        df = nfl.import_ngs_data(stat_type="rushing", years=[season])
    except Exception as e:
        print(f"[nflverse_metrics] NGS rushing unavailable for {season} ({e})")
        return {}

    if df is None or df.empty:
        return {}

    df = _ngs_season_rows(df, "rushing")
    crosswalk = _gsis_to_sleeper()

    out: Dict[str, Dict[str, float]] = {}
    for _, r in df.iterrows():
        pid = crosswalk.get(str(r.get("player_gsis_id") or "").strip())
        if not pid:
            continue
        row: Dict[str, float] = {}
        for src, dst in (
            ("rush_yards_over_expected", "ngs_rush_yards_over_expected"),
            ("rush_yards_over_expected_per_att", "ngs_rush_yards_over_expected_per_att"),
            ("efficiency", "ngs_rush_efficiency"),
            ("avg_time_to_los", "ngs_avg_time_to_los"),
            ("percent_attempts_gte_eight_defenders",
             "ngs_percent_attempts_gte_eight_defenders"),
        ):
            val = _f(r.get(src))
            if val is not None:
                row[dst] = round(val, 2)
        if row:
            out[pid] = row
    return out


def build_ftn_charting_for_season(season: int) -> Dict[str, Dict[str, float]]:
    """Return {sleeper_id: {drop_rate, contested_catch_rate,
    uncatchable_tgt_rate}} from FTN charting.

    FTN charting is play-level with no player id, so we join it to play-by-play
    on (game_id, play_id) to attribute each charted flag to the targeted
    receiver. Rates are percentages to match the existing column scale.
    """
    if season < FTN_FLOOR:
        print(f"[nflverse_metrics] {season} < FTN floor ({FTN_FLOOR}); skipping FTN")
        return {}

    try:
        import nfl_data_py as nfl
        ftn = nfl.import_ftn_data([season])
        pbp = nfl.import_pbp_data(
            [season],
            columns=[
                "game_id", "play_id", "season_type",
                "receiver_player_id", "passer_player_id", "rusher_player_id",
                "complete_pass", "pass_attempt", "rush_attempt",
                "epa", "qb_dropback", "posteam",
            ],
            downcast=True,
        )
    except Exception as e:
        print(f"[nflverse_metrics] FTN/pbp unavailable for {season} ({e})")
        return {}

    if ftn is None or ftn.empty or pbp is None or pbp.empty:
        return {}

    try:
        merged = ftn.merge(
            pbp,
            left_on=["nflverse_game_id", "nflverse_play_id"],
            right_on=["game_id", "play_id"],
            how="inner",
        )
    except Exception as e:
        print(f"[nflverse_metrics] FTN/pbp merge failed for {season} ({e})")
        return {}

    reg = merged[merged["season_type"] == "REG"]
    crosswalk = _gsis_to_sleeper()
    out: Dict[str, Dict[str, float]] = {}

    # FTN charting has no is_blitz column (verified against the 2024/2025
    # parquet files; nfl_data_py does no renaming): blitzes arrive as counts
    # in n_blitzers / n_pass_rushers. If a future FTN release renames them
    # again, warn loudly and skip the blitz outputs below instead of
    # silently storing 0.0 for every QB.
    has_blitz_col = "n_blitzers" in merged.columns
    if not has_blitz_col:
        print("[nflverse_metrics] WARNING: FTN frame missing n_blitzers; "
              "blitz_rate_faced/epa_vs_blitz will be skipped for "
              f"{season} (FTN columns may have been renamed upstream)")
    # Same fail-loud guard for the Family E flag columns: a rename must
    # skip the metric with a warning, never store a season of zeros.
    has_twp_col = "is_interception_worthy" in merged.columns
    has_screen_col = "is_screen_pass" in merged.columns
    has_contested_col = "is_contested_ball" in merged.columns
    # read_thrown codes the QB's progression on each throw: "1" = first
    # (primary) read, "DES" = designed play with no progression (screens,
    # RPOs). Validated against the released FTN files for 2023-2026 (the
    # code "1" is the modal code on targeted throws; "0" is the non-throw
    # default). In 2022 primary reads are not coded, so the read metrics
    # below are season >= 2023 only. Same fail-loud rule as the other flag
    # columns: a missing/renamed column skips them, never stores zeros.
    # first_read_pct (per passer) and first_read_share (per receiver)
    # count DESIGNED throws as first-read throws: the designed target is
    # the first look by construction. That matches the definition
    # Fantasy Points publishes, which is the version readers cross-check
    # against; first_read_tgt_pct / designed_tgt_pct stay separate so
    # the two looks can still be told apart.
    has_read_col = "read_thrown" in merged.columns
    if not has_read_col:
        print("[nflverse_metrics] WARNING: FTN frame missing read_thrown; "
              "first_read_tgt_pct/designed_tgt_pct/first_read_pct/"
              "first_read_share will be skipped for "
              f"{season} (FTN columns may have been renamed upstream)")
    # first_read_share denominators are per-posteam totals, so a missing
    # posteam column skips just that metric, with the same loud warning.
    has_posteam_col = "posteam" in merged.columns
    if not has_posteam_col:
        print("[nflverse_metrics] WARNING: pbp frame missing posteam; "
              "first_read_share will be skipped for "
              f"{season} (pbp columns may have been renamed upstream)")
    read_metrics_ok = has_read_col and season >= 2023
    for _col, _what in (("is_interception_worthy", "turnover_worthy_rate"),
                        ("is_screen_pass", "screen_target_rate"),
                        ("is_contested_ball", "contested_target_rate")):
        if _col not in merged.columns:
            print(f"[nflverse_metrics] WARNING: FTN frame missing {_col}; "
                  f"{_what} will be skipped for {season} "
                  "(FTN columns may have been renamed upstream)")

    # --- Per targeted receiver: drop rate + contested catch rate ---
    recs = reg[reg["receiver_player_id"].notna()]
    agg: Dict[str, Dict[str, float]] = {}
    # Team totals of first-read + designed targeted throws (the
    # first_read_share denominators) and per-passer targeted-throw
    # counts (for first_read_pct), accumulated in the same pass.
    team_fr_des: Dict[str, float] = {}
    qagg: Dict[str, Dict[str, float]] = {}
    for _, r in recs.iterrows():
        gsis = str(r.get("receiver_player_id") or "").strip()
        if not gsis:
            continue
        bucket = agg.setdefault(gsis, {"catchable": 0.0, "drops": 0.0,
                                       "contested": 0.0, "contested_caught": 0.0,
                                       "charted_targets": 0.0,
                                       "targets": 0.0, "screens": 0.0,
                                       "first_read": 0.0, "designed": 0.0,
                                       "tgt_by_team": {}})
        bucket["charted_targets"] += 1.0
        bucket["targets"] += 1.0
        bucket["screens"] += _flag(r.get("is_screen_pass"))
        _read = str(r.get("read_thrown") or "").strip()
        if _read == "1":
            bucket["first_read"] += 1.0
        elif _read == "DES":
            bucket["designed"] += 1.0
        _team = str(r.get("posteam") or "").strip()
        if _team:
            _tbt = bucket["tgt_by_team"]
            _tbt[_team] = _tbt.get(_team, 0.0) + 1.0
            if _read in ("1", "DES"):
                team_fr_des[_team] = team_fr_des.get(_team, 0.0) + 1.0
        _pgsis = str(r.get("passer_player_id") or "").strip()
        if _pgsis:
            _qb = qagg.setdefault(_pgsis, {"throws": 0.0, "first_or_des": 0.0})
            _qb["throws"] += 1.0
            if _read in ("1", "DES"):
                _qb["first_or_des"] += 1.0
        bucket["catchable"] += _f(r.get("is_catchable_ball")) or 0.0
        bucket["drops"] += _f(r.get("is_drop")) or 0.0
        contested = _f(r.get("is_contested_ball")) or 0.0
        bucket["contested"] += contested
        if contested and (_f(r.get("complete_pass")) or 0.0):
            bucket["contested_caught"] += 1.0
    for gsis, b in agg.items():
        pid = crosswalk.get(gsis)
        if not pid:
            continue
        row: Dict[str, float] = {}
        if b["catchable"] > 0:
            row["drop_rate"] = round(b["drops"] / b["catchable"] * 100.0, 1)
        if b["contested"] > 0:
            row["contested_catch_rate"] = round(
                b["contested_caught"] / b["contested"] * 100.0, 1)
        if b["charted_targets"] > 0:
            row["uncatchable_tgt_rate"] = round(
                (b["charted_targets"] - b["catchable"])
                / b["charted_targets"] * 100.0, 1)
        if has_contested_col and b["targets"] > 0:
            ct_rate = _rate_pct(b["contested"], b["targets"])
            if ct_rate is not None:
                row["contested_target_rate"] = ct_rate
        if has_screen_col and b["targets"] > 0:
            scr_rate = _rate_pct(b["screens"], b["targets"])
            if scr_rate is not None:
                row["screen_target_rate"] = scr_rate
        if read_metrics_ok and b["targets"] > 0:
            fr_rate = _rate_pct(b["first_read"], b["targets"])
            if fr_rate is not None:
                row["first_read_tgt_pct"] = fr_rate
            des_rate = _rate_pct(b["designed"], b["targets"])
            if des_rate is not None:
                row["designed_tgt_pct"] = des_rate
            # First-Read Share: the player's first-read + designed
            # targets over his team's first-read + designed targeted
            # throws. The numerator sums across stints; the denominator
            # is the team he took the most targets for (a mid-season
            # trade is the only case this simplifies, and it is rare).
            if has_posteam_col and b["tgt_by_team"]:
                _primary_team = max(b["tgt_by_team"],
                                    key=b["tgt_by_team"].get)
                share_rate = _rate_pct(b["first_read"] + b["designed"],
                                       team_fr_des.get(_primary_team, 0.0))
                if share_rate is not None:
                    row["first_read_share"] = share_rate
        if row:
            out.setdefault(pid, {}).update(row)

    # --- Per passer: First Read % ---
    # (first-read + designed targeted throws) / targeted throws, from
    # the qagg counts accumulated in the receiver pass above. Designed
    # throws count as first-read throws (see the read_thrown note).
    if read_metrics_ok:
        for _pgsis, _qb in qagg.items():
            _pid = crosswalk.get(_pgsis)
            if not _pid:
                continue
            _fr_pct = _rate_pct(_qb["first_or_des"], _qb["throws"])
            if _fr_pct is not None:
                out.setdefault(_pid, {})["first_read_pct"] = _fr_pct

    # --- Per passer: adjusted completion rate ---
    # (completions + drops) / (attempts - throwaways): PFF-style accuracy.
    passers = reg[reg["passer_player_id"].notna()]
    pagg: Dict[str, Dict[str, float]] = {}
    for _, r in passers.iterrows():
        gsis = str(r.get("passer_player_id") or "").strip()
        if not gsis:
            continue
        b = pagg.setdefault(gsis, {
            "att": 0.0, "cmp": 0.0, "drops": 0.0, "throwaways": 0.0,
            "plays": 0.0, "pa": 0.0, "oop": 0.0, "blitz": 0.0,
            "pa_epa_sum": 0.0, "pa_epa_n": 0.0,
            "blitz_epa_sum": 0.0, "blitz_epa_n": 0.0,
            "twp": 0.0,
        })
        b["att"] += _f(r.get("pass_attempt")) or 0.0
        b["cmp"] += _f(r.get("complete_pass")) or 0.0
        b["drops"] += _f(r.get("is_drop")) or 0.0
        b["throwaways"] += _f(r.get("is_throw_away")) or 0.0
        dropback = _f(r.get("qb_dropback")) or _f(r.get("pass_attempt")) or 0.0
        if dropback:
            b["plays"] += 1.0
            b["twp"] += _flag(r.get("is_interception_worthy"))
            pa = _flag(r.get("is_play_action"))
            oop = _flag(r.get("is_qb_out_of_pocket"))
            # No is_blitz in FTN: a dropback is blitzed when it lists at
            # least one blitzer (n_blitzers count column).
            blitz = 1.0 if (_f(r.get("n_blitzers")) or 0.0) > 0 else 0.0
            b["pa"] += pa
            b["oop"] += oop
            b["blitz"] += blitz
            epa = _f(r.get("epa"))
            if epa is not None:
                if pa:
                    b["pa_epa_sum"] += epa
                    b["pa_epa_n"] += 1.0
                if blitz:
                    b["blitz_epa_sum"] += epa
                    b["blitz_epa_n"] += 1.0
    for gsis, b in pagg.items():
        pid = crosswalk.get(gsis)
        if not pid:
            continue
        row: Dict[str, float] = {}
        denom = b["att"] - b["throwaways"]
        if denom > 0:
            row["adjusted_completion_rate"] = round(
                (b["cmp"] + b["drops"]) / denom * 100.0, 1)
        if b["plays"] > 0:
            pa_rate = _rate_pct(b["pa"], b["plays"])
            if pa_rate is not None:
                row["play_action_rate"] = pa_rate
            oop_rate = _rate_pct(b["oop"], b["plays"])
            if oop_rate is not None:
                row["out_of_pocket_rate"] = oop_rate
            if has_blitz_col:
                blitz_rate = _rate_pct(b["blitz"], b["plays"])
                if blitz_rate is not None:
                    row["blitz_rate_faced"] = blitz_rate
            if has_twp_col:
                twp_rate = _rate_pct(b["twp"], b["plays"])
                if twp_rate is not None:
                    row["turnover_worthy_rate"] = twp_rate
        if b["pa_epa_n"] > 0:
            row["play_action_epa"] = round(b["pa_epa_sum"] / b["pa_epa_n"], 3)
        if has_blitz_col and b["blitz_epa_n"] > 0:
            row["epa_vs_blitz"] = round(b["blitz_epa_sum"] / b["blitz_epa_n"], 3)
        if row:
            out.setdefault(pid, {}).update(row)

    # --- Per rusher: EPA vs 8+ in the box ---
    rushers = reg[reg["rusher_player_id"].notna()]
    ragg: Dict[str, Dict[str, float]] = {}
    for _, r in rushers.iterrows():
        gsis = str(r.get("rusher_player_id") or "").strip()
        if not gsis:
            continue
        b = ragg.setdefault(gsis, {"stacked_epa_sum": 0.0, "stacked_epa_n": 0.0})
        box = _f(r.get("n_defense_box"))
        epa = _f(r.get("epa"))
        if box is not None and box >= 8 and epa is not None:
            b["stacked_epa_sum"] += epa
            b["stacked_epa_n"] += 1.0
    for gsis, b in ragg.items():
        pid = crosswalk.get(gsis)
        if not pid or b["stacked_epa_n"] <= 0:
            continue
        out.setdefault(pid, {})["epa_vs_stacked_box"] = round(
            b["stacked_epa_sum"] / b["stacked_epa_n"], 3)

    return out


def build_pbp_metrics_for_season(season: int) -> Dict[str, Dict[str, float]]:
    """Return {sleeper_id: {...}} of EPA-family + breakaway/explosive metrics.

    All derived from open nflverse play-by-play, so fully public-safe:
      QB:      passing_epa, epa_per_play, cpoe, sack_rate, scramble_rate,
               success_rate, qb_hit_rate, explosive_pass_rate, pacr
      Rusher:  rushing_epa, rushing_epa_per_att, rushing_success_rate,
               breakaway_percentage, explosive_runs_10_plus
      Receiver: receiving_epa, receiving_epa_per_target, receiving_success_rate, racr
    Rates are stored as percentages to match the existing column conventions.
    """
    try:
        import nfl_data_py as nfl
        pbp = nfl.import_pbp_data(
            [season],
            columns=[
                "game_id", "play_id", "season_type", "play_type",
                "epa", "qb_epa", "cpoe", "success",
                "sack", "qb_scramble", "qb_hit", "rush_attempt", "pass_attempt",
                "qb_dropback", "rushing_yards", "air_yards", "yards_gained",
                "complete_pass", "yards_after_catch",
                "passing_yards", "pass_touchdown", "interception",
                "first_down_pass", "first_down_rush",
                "posteam", "yardline_100", "down", "third_down_converted",
                "passer_player_id", "rusher_player_id", "receiver_player_id",
            ],
            downcast=True,
        )
    except Exception as e:
        print(f"[nflverse_metrics] pbp unavailable for {season} ({e})")
        return {}

    if pbp is None or pbp.empty:
        return {}

    pbp = pbp[pbp["season_type"] == "REG"]
    crosswalk = _gsis_to_sleeper()
    out: Dict[str, Dict[str, float]] = {}

    def _emit(gsis, cols):
        pid = crosswalk.get(str(gsis).strip())
        if pid and cols:
            out.setdefault(pid, {}).update(cols)

    # First downs are credited per role (passer / rusher / receiver) on
    # different play sets, so the season total is the SUM across sections;
    # a play is never in two sections for the same player.
    fd_by_pid: Dict[str, float] = {}

    def _add_fd(gsis, n: float) -> None:
        pid = crosswalk.get(str(gsis).strip())
        if pid and n:
            fd_by_pid[pid] = fd_by_pid.get(pid, 0.0) + float(n)

    if "first_down_pass" not in pbp.columns or "first_down_rush" not in pbp.columns:
        print("[nflverse_metrics] WARNING: pbp frame missing "
              "first_down_pass/first_down_rush; first-down metrics will be "
              f"skipped for {season}")

    # Team goal-line opportunity totals: scrimmage plays (carry or pass
    # attempt) snapped inside the opponent 5 (yardline_100 <= 5). A player's
    # goal_line_opp_share denominator is the total of the team(s) he took
    # goal-line plays for, which is exact for non-traded players.
    gl_team_totals: Dict[str, float] = {}
    if "yardline_100" in pbp.columns and "posteam" in pbp.columns:
        _scrimmage = (pbp["rush_attempt"].fillna(0) > 0) | (
            pbp["pass_attempt"].fillna(0) > 0)
        _gl_plays = pbp[_scrimmage & (pbp["yardline_100"].fillna(999) <= 5)]
        gl_team_totals = {
            str(k).strip(): float(v)
            for k, v in _gl_plays.groupby("posteam").size().items()
        }
    else:
        print("[nflverse_metrics] WARNING: pbp frame missing "
              f"yardline_100/posteam; goal_line_opp_share skipped for {season}")

    # Goal-line opportunities are credited per role (rusher / receiver) on
    # different play sets, so the player's total is the SUM across sections;
    # a play is never in two sections for the same player (the first-downs
    # trap above). Accumulate GL plays per player along with the UNION of
    # the teams he took them for, then divide once by those teams' combined
    # GL total. Writing the share per section instead lets the receiving
    # section overwrite the rushing one (receiving-only ~0 for most backs),
    # and summing the two per-section denominators would count a single
    # team's total twice and halve the share.
    gl_by_pid: Dict[str, list] = {}

    def _add_gl(gsis, g) -> None:
        if not gl_team_totals or "yardline_100" not in g.columns \
                or "posteam" not in g.columns:
            return
        pid = crosswalk.get(str(gsis).strip())
        if not pid:
            return
        gl_rows = g[g["yardline_100"].fillna(999) <= 5]
        teams = {str(t) for t in gl_rows["posteam"].dropna().unique()} or \
            {str(t) for t in g["posteam"].dropna().unique()}
        entry = gl_by_pid.setdefault(pid, [0.0, set()])
        entry[0] += float(len(gl_rows))
        entry[1] |= teams

    # --- Passing (QB) ---
    # Scrambles are coded as run/no_play plays: passer_player_id is NULL on
    # every scramble row, so the passer-grouped frame below can never see
    # them (this is why scramble_rate was 0.0 for every QB). rusher_player_id
    # IS populated on the qb_dropback==1 subset, so count scrambles from the
    # full REG frame by rusher and look them up per passer; the denominator
    # (dropbacks per passer) still comes from the passer frame.
    scramble_counts: Dict[str, float] = {}
    if "qb_scramble" in pbp.columns and "rusher_player_id" in pbp.columns:
        scr = pbp[
            (pbp["qb_scramble"].fillna(0) > 0)
            & (pbp["qb_dropback"].fillna(0) > 0)
            & pbp["rusher_player_id"].notna()
        ]
        scramble_counts = {
            str(k).strip(): float(v)
            for k, v in scr.groupby("rusher_player_id").size().items()
        }
    else:
        print("[nflverse_metrics] WARNING: pbp frame missing qb_scramble/"
              f"rusher_player_id; scramble_rate will be 0.0 for {season}")
    passes = pbp[pbp["passer_player_id"].notna()]
    for gsis, g in passes.groupby("passer_player_id"):
        dropbacks = float(g["qb_dropback"].sum()) if "qb_dropback" in g else float(len(g))
        cols: Dict[str, float] = {}
        pe = _f(g["epa"].sum())
        if pe is not None:
            cols["passing_epa"] = round(pe, 1)
        qbepa = _f(g["qb_epa"].mean())
        if qbepa is not None:
            cols["epa_per_play"] = round(qbepa, 3)
        cpoe = _f(g["cpoe"].mean())
        if cpoe is not None:
            cols["cpoe"] = round(cpoe, 1)
        if dropbacks > 0:
            cols["sack_rate"] = round(float(g["sack"].sum()) / dropbacks * 100, 1)
            cols["scramble_rate"] = round(
                scramble_counts.get(str(gsis).strip(), 0.0) / dropbacks * 100, 1)
            if "qb_hit" in g.columns:
                hit_rate = _rate_pct(float(g["qb_hit"].fillna(0).sum()), dropbacks)
                if hit_rate is not None:
                    cols["qb_hit_rate"] = hit_rate
        sr = _f(g["success"].mean())
        if sr is not None:
            cols["success_rate"] = round(sr * 100, 1)
        if "first_down_pass" in g.columns:
            _add_fd(gsis, float(g["first_down_pass"].fillna(0).sum()))
        if "down" in g.columns:
            third = g[g["down"].fillna(0) == 3]
            if len(third) > 0:
                conv_mask = None
                for _c in ("first_down_pass", "first_down_rush",
                           "third_down_converted"):
                    if _c in third.columns:
                        _m = third[_c].fillna(0) > 0
                        conv_mask = _m if conv_mask is None else (conv_mask | _m)
                if conv_mask is not None:
                    conv_rate = _rate_pct(float(conv_mask.sum()), float(len(third)))
                    if conv_rate is not None:
                        cols["third_down_conv_rate"] = conv_rate
        # Standard NFL passer rating from box score (free, all seasons).
        att = float(g["pass_attempt"].fillna(0).sum())
        if att >= 1:
            cmp_ = float(g["complete_pass"].fillna(0).sum())
            yds = float(g["passing_yards"].fillna(0).sum())
            td = float(g["pass_touchdown"].fillna(0).sum())
            ints = float(g["interception"].fillna(0).sum())

            def _clamp(x):
                return min(max(x, 0.0), 2.375)

            a = _clamp((cmp_ / att - 0.3) * 5)
            b = _clamp((yds / att - 3) * 0.25)
            c = _clamp((td / att) * 20)
            d = _clamp(2.375 - (ints / att) * 25)
            cols["nfl_passer_rating"] = round((a + b + c + d) / 6 * 100, 1)
            explosive = float(
                ((g["complete_pass"].fillna(0) > 0) &
                 (g["passing_yards"].fillna(0) >= 16)).sum()
            )
            exp_rate = _rate_pct(explosive, att)
            if exp_rate is not None:
                cols["explosive_pass_rate"] = exp_rate
            if "air_yards" in g.columns:
                air = float(g["air_yards"].fillna(0).sum())
                if air > 0:
                    cols["pacr"] = round(yds / air, 3)
        _emit(gsis, cols)

    # --- Rushing ---
    rushes = pbp[pbp["rusher_player_id"].notna()]
    for gsis, g in rushes.groupby("rusher_player_id"):
        cols = {}
        re_ = _f(g["epa"].sum())
        if re_ is not None:
            cols["rushing_epa"] = round(re_, 1)
        ry = g["rushing_yards"].fillna(0)
        total_ry = float(ry.sum())
        if total_ry > 0:
            breakaway = float(ry[ry >= 15].sum())
            cols["breakaway_percentage"] = round(breakaway / total_ry * 100, 1)
        cols["explosive_runs_10_plus"] = int((ry >= 10).sum())
        sr = _f(g["success"].mean())
        if sr is not None:
            cols["rushing_success_rate"] = round(sr * 100, 1)
        epa_att = _f(g["epa"].mean())
        if epa_att is not None:
            cols["rushing_epa_per_att"] = round(epa_att, 3)
        if "first_down_rush" in g.columns:
            fd_rush = float(g["first_down_rush"].fillna(0).sum())
            _add_fd(gsis, fd_rush)
            carries = float(g["rush_attempt"].fillna(0).sum()) \
                if "rush_attempt" in g else 0.0
            fd_rate = _rate_pct(fd_rush, carries)
            if fd_rate is not None:
                cols["rush_first_down_rate"] = fd_rate
        if "rush_attempt" in g.columns:
            att_rows = g[g["rush_attempt"].fillna(0) > 0]
            stuffed = _rate_pct(
                float((att_rows["rushing_yards"].fillna(0) <= 0).sum()),
                float(len(att_rows)))
            if stuffed is not None:
                cols["stuffed_rate"] = stuffed
        _add_gl(gsis, g)
        _emit(gsis, cols)

    # --- Receiving ---
    recs = pbp[pbp["receiver_player_id"].notna()]
    for gsis, g in recs.groupby("receiver_player_id"):
        cols = {}
        rce = _f(g["epa"].sum())
        if rce is not None:
            cols["receiving_epa"] = round(rce, 1)
        # Yards after catch (yards_after_catch is populated on completions).
        receptions = float(g["complete_pass"].fillna(0).sum())
        total_yac = float(g["yards_after_catch"].fillna(0).sum())
        if receptions > 0:
            cols["yards_after_catch"] = round(total_yac, 0)
            cols["yards_after_catch_per_reception"] = round(total_yac / receptions, 1)
        sr = _f(g["success"].mean())
        if sr is not None:
            cols["receiving_success_rate"] = round(sr * 100, 1)
        epa_tgt = _f(g["epa"].mean())
        if epa_tgt is not None:
            cols["receiving_epa_per_target"] = round(epa_tgt, 3)
        if "yards_gained" in g.columns:
            exp_rec = _rate_pct(
                float((g["yards_gained"].fillna(0) >= 16).sum()), float(len(g)))
            if exp_rec is not None:
                cols["explosive_rec_rate"] = exp_rec
        air = float(g["air_yards"].fillna(0).sum()) if "air_yards" in g.columns else 0.0
        rec_yds = 0.0
        if "yards_gained" in g.columns:
            rec_yds = float(
                g.loc[g["complete_pass"].fillna(0) > 0, "yards_gained"].fillna(0).sum())
        elif receptions > 0:
            rec_air = float(
                g.loc[g["complete_pass"].fillna(0) > 0, "air_yards"].fillna(0).sum()
            ) if "air_yards" in g.columns else 0.0
            rec_yds = rec_air + total_yac
        if air > 0:
            cols["racr"] = round(rec_yds / air, 3)
        # QB rating on throws TARGETING this receiver: the standard passer
        # rating formula applied to the aggregate counting stats of those
        # throws (att = targets, cmp, receiving yards, TDs, INTs).
        rating = _passer_rating(
            float(len(g)), receptions, rec_yds,
            float(g["pass_touchdown"].fillna(0).sum())
            if "pass_touchdown" in g else 0.0,
            float(g["interception"].fillna(0).sum())
            if "interception" in g else 0.0,
        )
        if rating is not None:
            cols["qb_rating_when_targeted"] = rating
        if "first_down_pass" in g.columns:
            fd_rec = float(g["first_down_pass"].fillna(0).sum())
            _add_fd(gsis, fd_rec)
            fd_rate = _rate_pct(fd_rec, float(len(g)))
            if fd_rate is not None:
                cols["rec_first_down_rate"] = fd_rate
        if "air_yards" in g.columns:
            deep = _rate_pct(
                float((g["air_yards"].fillna(-1) >= 20).sum()), float(len(g)))
            if deep is not None:
                cols["deep_target_rate"] = deep
            if "yardline_100" in g.columns:
                _both = g["air_yards"].notna() & g["yardline_100"].notna()
                ez = _rate_pct(
                    float((g.loc[_both, "air_yards"]
                           >= g.loc[_both, "yardline_100"]).sum()),
                    float(len(g)))
                if ez is not None:
                    cols["end_zone_target_rate"] = ez
        _add_gl(gsis, g)
        _emit(gsis, cols)

    for pid, total in fd_by_pid.items():
        if pid in out and total > 0:
            out[pid]["total_first_downs"] = int(total)

    for pid, (gl_n, gl_teams) in gl_by_pid.items():
        if pid in out:
            denom = sum(gl_team_totals.get(t, 0.0) for t in gl_teams)
            gl_share = _rate_pct(gl_n, denom)
            if gl_share is not None:
                out[pid]["goal_line_opp_share"] = gl_share

    return out


# A "scrimmage play" for pace/volume: pass or run. Special teams, kneels,
# spikes, and penalty no-plays are excluded so the count reflects real
# offensive volume rather than clock/administrative snaps.
_SCRIMMAGE_PLAY_TYPES = frozenset({"pass", "run"})


def aggregate_team_play_volume(rows) -> Dict[str, Dict[str, float]]:
    """Aggregate {team: {play-volume aggregates}} from raw play rows.

    Pure (no pandas / nfl_data_py) so the math is unit-tested directly. ``rows``
    is any iterable of ``(game_id, defteam, posteam, week, play_type)`` tuples;
    only scrimmage plays (``play_type in {'pass','run'}``) are counted, and team
    codes are normalised to canonical abbreviations (WAS/JAX/LAR/...). Per team:

      - ``plays_faced_pg``   : scrimmage plays the DEFENSE faces per game.
      - ``plays_faced_l4_pg``: the same over the team's last four games (by week).
      - ``off_plays_pg``     : scrimmage plays the team's own OFFENSE runs/game.
      - ``games``            : games in the defensive sample (sample size).

    A team is only emitted once it has the headline defensive number.

    A pass/rush split was tried (to show the position-relevant faced count) and
    dropped: a no-leakage backtest of opponent plays-faced against next-week PPR
    found near-zero correlation for every variant (all |rho| < 0.04) and no
    consistent edge for the split over the total, so the extra fields were not
    worth the complexity. See scripts/backtest_opp_plays_faced.py.
    """
    try:
        from utils.schedule_ease import norm_sched_team as _norm
    except Exception:
        def _norm(t):
            return (str(t) or "").upper().strip()

    from collections import defaultdict

    # Per (team, game): plays faced on defense, plays run on offense, + the week
    # of each defensive game so the "last four" window can be picked by recency.
    def_by_game: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    off_by_game: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    def_game_week: Dict[str, Dict[str, int]] = defaultdict(dict)

    for gid, dt, ot, wk, ptype in rows:
        if str(ptype or "").strip().lower() not in _SCRIMMAGE_PLAY_TYPES:
            continue
        g = str(gid)
        d = _norm(dt)
        o = _norm(ot)
        if d and d.lower() != "nan":
            def_by_game[d][g] += 1
            w = _f(wk)
            if w is not None:
                def_game_week[d][g] = int(w)
        if o and o.lower() != "nan":
            off_by_game[o][g] += 1

    out: Dict[str, Dict[str, float]] = {}
    for t in set(def_by_game) | set(off_by_game):
        dg = def_by_game.get(t, {})
        og = off_by_game.get(t, {})
        row: Dict[str, float] = {}
        if dg:
            n_def = len(dg)
            row["plays_faced_pg"] = round(sum(dg.values()) / n_def, 1)
            row["games"] = n_def
            wk_map = def_game_week.get(t, {})
            last4 = sorted(dg.keys(), key=lambda g: wk_map.get(g, 0))[-4:]
            if last4:
                row["plays_faced_l4_pg"] = round(
                    sum(dg[g] for g in last4) / len(last4), 1)
        if og:
            row["off_plays_pg"] = round(sum(og.values()) / len(og), 1)
        # Only surface a team once it has the headline (total) defensive number.
        if row.get("plays_faced_pg") is not None:
            out[t] = row
    return out


def build_team_play_volume_for_season(season: int) -> Dict[str, Dict[str, float]]:
    """Return {team: {play-volume aggregates}} for a season from open pbp.

    A team-level pace / possession table (no player ids, so public-safe like the
    other builders here). See ``aggregate_team_play_volume`` for the per-team
    fields; the headline is ``plays_faced_pg`` -- the "opp plays faced" volume a
    fantasy player inherits from their weekly opponent (a high number means a
    fast, pass-happy schedule of opponents with more snaps to accrue points
    against; low the reverse). Regular season only. Returns {} when nfl_data_py
    or the data is unavailable, mirroring the other builders.

    This is DISPLAY-ONLY matchup context. It is deliberately never fed into the
    start/sit score (utils/start_sit_score.py leaves matchup/volume out on
    purpose to avoid double-counting the opponent, which weekly projections
    already reflect).
    """
    try:
        import nfl_data_py as nfl  # optional dependency
        pbp = nfl.import_pbp_data(
            [season],
            columns=[
                "game_id", "week", "season_type",
                "posteam", "defteam", "play_type",
            ],
            downcast=True,
        )
    except Exception as e:
        print(f"[nflverse_metrics] team play volume unavailable for {season} ({e})")
        return {}

    if pbp is None or pbp.empty:
        return {}

    pbp = pbp[pbp["season_type"] == "REG"]
    if pbp.empty:
        return {}

    rows = zip(
        pbp["game_id"].tolist(),
        pbp["defteam"].tolist(),
        pbp["posteam"].tolist(),
        pbp["week"].tolist(),
        pbp["play_type"].tolist(),
    )
    return aggregate_team_play_volume(rows)


def build_nflverse_metrics_for_season(season: int) -> Dict[str, Dict[str, float]]:
    """Merge NGS + FTN + pbp-derived metrics into one {sleeper_id: {columns}} map."""
    combined: Dict[str, Dict[str, float]] = {}
    for part in (build_ngs_receiving_for_season(season),
                 build_ngs_passing_for_season(season),
                 build_ngs_rushing_for_season(season),
                 build_ftn_charting_for_season(season),
                 build_pbp_metrics_for_season(season)):
        for pid, cols in part.items():
            combined.setdefault(pid, {}).update(cols)
    for row in combined.values():
        _apply_created_separation(row)
    return combined


# Per-week metric values plus the volume weights needed to re-aggregate the
# rate metrics over an arbitrary week range (same "store the components, derive
# over the range" shape the usage weekly metrics use for yards/touch etc.).
# Totals (sum over a range): passing_epa, rushing_epa, receiving_epa,
# yards_after_catch, explosive_runs_10_plus, ngs_rush_yards_over_expected.
# Everything else is a rate averaged over the range, weighted by the matching
# volume column (w_dropbacks / w_carries / w_targets / w_receptions).
def build_nflverse_weekly_metrics_for_season(
    season: int,
    teams_by_pid: Optional[Dict[str, str]] = None,
) -> Dict[Tuple[str, int], Dict[str, float]]:
    """Return {(sleeper_id, week): {metric cols + weight cols}} per game week.

    Mirrors build_nflverse_metrics_for_season but at week granularity so the
    advanced metrics can be filtered by week. NGS publishes native per-week rows
    (week > 0); play-by-play and FTN are play-level and grouped by (player, week).

    teams_by_pid, when supplied ({sleeper_id: team abbr}), enables the weekly
    WOPR computation (needs team-week air-yard / target totals).
    """
    crosswalk = _gsis_to_sleeper()
    out: Dict[Tuple[str, int], Dict[str, float]] = {}

    def _row(pid: str, week) -> Dict[str, float]:
        try:
            wk = int(week)
        except (TypeError, ValueError):
            return {}
        return out.setdefault((pid, wk), {})

    # ---------- NGS receiving (native weekly rows) ----------
    if season >= NGS_FLOOR:
        try:
            import nfl_data_py as nfl
            df = nfl.import_ngs_data(stat_type="receiving", years=[season])
            df = df[(df["season_type"] == "REG") & (df["week"] > 0)]
            for _, r in df.iterrows():
                pid = crosswalk.get(str(r.get("player_gsis_id") or "").strip())
                if not pid:
                    continue
                row = _row(pid, r.get("week"))
                for src, dst in (
                    ("avg_separation", "ngs_avg_separation"),
                    ("avg_cushion", "ngs_avg_cushion"),
                    ("avg_intended_air_yards", "ngs_avg_intended_air_yards"),
                    ("percent_share_of_intended_air_yards", "ngs_pct_share_intended_air_yards"),
                    ("avg_yac", "ngs_avg_yac"),
                    ("avg_expected_yac", "ngs_avg_expected_yac"),
                    ("avg_yac_above_expectation", "ngs_avg_yac_above_expectation"),
                    ("catch_percentage", "ngs_catch_pct"),
                ):
                    val = _f(r.get(src))
                    if val is not None:
                        row[dst] = round(val, 2)
                iay = _f(r.get("avg_intended_air_yards"))
                if iay is not None:
                    row["avg_depth_of_target"] = round(iay, 2)
                _apply_created_separation(row)
        except Exception as e:
            print(f"[nflverse_metrics] weekly NGS receiving unavailable for {season} ({e})")

    # ---------- NGS passing (native weekly rows) ----------
    if season >= NGS_FLOOR:
        try:
            import nfl_data_py as nfl
            df = nfl.import_ngs_data(stat_type="passing", years=[season])
            df = df[(df["season_type"] == "REG") & (df["week"] > 0)]
            for _, r in df.iterrows():
                pid = crosswalk.get(str(r.get("player_gsis_id") or "").strip())
                if not pid:
                    continue
                row = _row(pid, r.get("week"))
                for src, dst in (
                    ("avg_time_to_throw", "ngs_avg_time_to_throw"),
                    ("aggressiveness", "ngs_aggressiveness"),
                    ("avg_completed_air_yards", "ngs_avg_completed_air_yards"),
                    ("avg_air_yards_differential", "ngs_avg_air_yards_differential"),
                    ("avg_air_yards_to_sticks", "ngs_avg_air_yards_to_sticks"),
                    ("completion_percentage_above_expectation", "ngs_cpoe"),
                    ("max_completed_air_distance", "ngs_max_completed_air_distance"),
                ):
                    val = _f(r.get(src))
                    if val is not None:
                        row[dst] = round(val, 2)
        except Exception as e:
            print(f"[nflverse_metrics] weekly NGS passing unavailable for {season} ({e})")

    # ---------- NGS rushing (native weekly rows) ----------
    if season >= NGS_FLOOR:
        try:
            import nfl_data_py as nfl
            df = nfl.import_ngs_data(stat_type="rushing", years=[season])
            df = df[(df["season_type"] == "REG") & (df["week"] > 0)]
            for _, r in df.iterrows():
                pid = crosswalk.get(str(r.get("player_gsis_id") or "").strip())
                if not pid:
                    continue
                row = _row(pid, r.get("week"))
                ryoe = _f(r.get("rush_yards_over_expected"))
                if ryoe is not None:
                    row["ngs_rush_yards_over_expected"] = round(ryoe, 2)
                rpa = _f(r.get("rush_yards_over_expected_per_att"))
                if rpa is not None:
                    row["ngs_rush_yards_over_expected_per_att"] = round(rpa, 2)
                eff = _f(r.get("efficiency"))
                if eff is not None:
                    row["ngs_rush_efficiency"] = round(eff, 2)
                tlos = _f(r.get("avg_time_to_los"))
                if tlos is not None:
                    row["ngs_avg_time_to_los"] = round(tlos, 2)
                eight = _f(r.get("percent_attempts_gte_eight_defenders"))
                if eight is not None:
                    row["ngs_percent_attempts_gte_eight_defenders"] = round(eight, 1)
        except Exception as e:
            print(f"[nflverse_metrics] weekly NGS rushing unavailable for {season} ({e})")

    # ---------- play-by-play (EPA family) + FTN charting ----------
    try:
        import nfl_data_py as nfl
        pbp = nfl.import_pbp_data(
            [season],
            columns=[
                "game_id", "play_id", "week", "season_type", "play_type",
                "epa", "qb_epa", "cpoe", "success",
                "sack", "qb_scramble", "qb_hit", "rush_attempt", "pass_attempt",
                "qb_dropback", "rushing_yards", "air_yards", "yards_gained",
                "complete_pass", "yards_after_catch",
                "passing_yards", "pass_touchdown", "interception",
                "first_down_pass", "first_down_rush",
                "posteam", "yardline_100", "down", "third_down_converted",
                "passer_player_id", "rusher_player_id", "receiver_player_id",
            ],
            downcast=True,
        )
    except Exception as e:
        print(f"[nflverse_metrics] weekly pbp unavailable for {season} ({e})")
        pbp = None

    if pbp is not None and not pbp.empty:
        pbp = pbp[pbp["season_type"] == "REG"]

        # Team goal-line opportunities per week (scrimmage plays inside the
        # opponent 5) for goal_line_opp_share denominators / weights.
        gl_team_week: Dict[Tuple[str, int], float] = {}
        if "yardline_100" in pbp.columns and "posteam" in pbp.columns:
            _scr_w = (pbp["rush_attempt"].fillna(0) > 0) | (
                pbp["pass_attempt"].fillna(0) > 0)
            _gl_w = pbp[_scr_w & (pbp["yardline_100"].fillna(999) <= 5)]
            for (t, w), n in _gl_w.groupby(["posteam", "week"]).size().items():
                try:
                    gl_team_week[(str(t).strip(), int(w))] = float(n)
                except (TypeError, ValueError):
                    continue

        # Same sum-across-sections rule as the season builder: a player-
        # week's goal-line plays are his rusher rows plus his receiver rows
        # inside the 5 (never both on one play), over the UNION of the teams
        # he took them for that week. Accumulate here and write the combined
        # share (and its w_team_gl_opps weight) once both role sections ran;
        # writing per section lets receiving overwrite rushing.
        gl_by_pw: Dict[Tuple[str, int], list] = {}

        def _add_gl_w(gsis, g, week) -> None:
            if not gl_team_week or "yardline_100" not in g.columns \
                    or "posteam" not in g.columns:
                return
            pid = crosswalk.get(str(gsis).strip())
            if not pid:
                return
            try:
                wk = int(week)
            except (TypeError, ValueError):
                return
            gl_rows = g[g["yardline_100"].fillna(999) <= 5]
            teams = {str(t) for t in gl_rows["posteam"].dropna().unique()} or \
                {str(t) for t in g["posteam"].dropna().unique()}
            entry = gl_by_pw.setdefault((pid, wk), [0.0, set()])
            entry[0] += float(len(gl_rows))
            entry[1] |= teams

        # --- Passing (QB) per player+week ---
        # Same scramble caveat as the season builder: passer_player_id is
        # NULL on scramble rows, so count them from the full REG frame by
        # (rusher_player_id, week) and look up per passer+week.
        scramble_counts_w: Dict[Tuple[str, int], float] = {}
        if "qb_scramble" in pbp.columns and "rusher_player_id" in pbp.columns:
            scr_w = pbp[
                (pbp["qb_scramble"].fillna(0) > 0)
                & (pbp["qb_dropback"].fillna(0) > 0)
                & pbp["rusher_player_id"].notna()
            ]
            for (r_gsis, r_week), n in scr_w.groupby(
                    ["rusher_player_id", "week"]).size().items():
                try:
                    scramble_counts_w[(str(r_gsis).strip(), int(r_week))] = float(n)
                except (TypeError, ValueError):
                    continue
        else:
            print("[nflverse_metrics] WARNING: weekly pbp frame missing "
                  "qb_scramble/rusher_player_id; scramble_rate will be 0.0 "
                  f"for {season}")
        for (gsis, week), g in pbp[pbp["passer_player_id"].notna()].groupby(
                ["passer_player_id", "week"]):
            pid = crosswalk.get(str(gsis).strip())
            if not pid:
                continue
            cols = _row(pid, week)
            dropbacks = float(g["qb_dropback"].sum()) if "qb_dropback" in g else float(len(g))
            att = float(g["pass_attempt"].fillna(0).sum())
            cols["w_dropbacks"] = dropbacks
            cols["w_pass_att"] = att
            # Denominator for PFR pressure rate: attempts + sacks taken
            # (sacks are dropbacks that never became attempts).
            cols["w_pressure_opps"] = att + (
                float(g["sack"].fillna(0).sum()) if "sack" in g else 0.0)
            pe = _f(g["epa"].sum())
            if pe is not None:
                cols["passing_epa"] = round(pe, 1)
            qbepa = _f(g["qb_epa"].mean())
            if qbepa is not None:
                cols["epa_per_play"] = round(qbepa, 3)
            cpoe = _f(g["cpoe"].mean())
            if cpoe is not None:
                cols["cpoe"] = round(cpoe, 1)
            if dropbacks > 0:
                cols["sack_rate"] = round(float(g["sack"].sum()) / dropbacks * 100, 1)
                try:
                    _scr_n = scramble_counts_w.get(
                        (str(gsis).strip(), int(week)), 0.0)
                except (TypeError, ValueError):
                    _scr_n = 0.0
                cols["scramble_rate"] = round(_scr_n / dropbacks * 100, 1)
                if "qb_hit" in g.columns:
                    hit_rate = _rate_pct(float(g["qb_hit"].fillna(0).sum()), dropbacks)
                    if hit_rate is not None:
                        cols["qb_hit_rate"] = hit_rate
            sr = _f(g["success"].mean())
            if sr is not None:
                cols["success_rate"] = round(sr * 100, 1)
            if "first_down_pass" in g.columns:
                cols["first_downs"] = cols.get("first_downs", 0.0) + float(
                    g["first_down_pass"].fillna(0).sum())
            if "down" in g.columns:
                third = g[g["down"].fillna(0) == 3]
                cols["w_third_down_dropbacks"] = float(len(third))
                if len(third) > 0:
                    conv_mask = None
                    for _c in ("first_down_pass", "first_down_rush",
                               "third_down_converted"):
                        if _c in third.columns:
                            _m = third[_c].fillna(0) > 0
                            conv_mask = _m if conv_mask is None else (conv_mask | _m)
                    if conv_mask is not None:
                        conv_rate = _rate_pct(float(conv_mask.sum()), float(len(third)))
                        if conv_rate is not None:
                            cols["third_down_conv_rate"] = conv_rate
            if att >= 1:
                cmp_ = float(g["complete_pass"].fillna(0).sum())
                yds = float(g["passing_yards"].fillna(0).sum())
                td = float(g["pass_touchdown"].fillna(0).sum())
                ints = float(g["interception"].fillna(0).sum())

                def _clamp(x):
                    return min(max(x, 0.0), 2.375)

                a = _clamp((cmp_ / att - 0.3) * 5)
                b = _clamp((yds / att - 3) * 0.25)
                c = _clamp((td / att) * 20)
                d = _clamp(2.375 - (ints / att) * 25)
                cols["nfl_passer_rating"] = round((a + b + c + d) / 6 * 100, 1)
                explosive = float(
                    ((g["complete_pass"].fillna(0) > 0) &
                     (g["passing_yards"].fillna(0) >= 16)).sum()
                )
                exp_rate = _rate_pct(explosive, att)
                if exp_rate is not None:
                    cols["explosive_pass_rate"] = exp_rate
                if "air_yards" in g.columns:
                    air = float(g["air_yards"].fillna(0).sum())
                    cols["w_pass_air_yards"] = air
                    if air > 0:
                        cols["pacr"] = round(yds / air, 3)

        # --- Rushing per player+week ---
        for (gsis, week), g in pbp[pbp["rusher_player_id"].notna()].groupby(
                ["rusher_player_id", "week"]):
            pid = crosswalk.get(str(gsis).strip())
            if not pid:
                continue
            cols = _row(pid, week)
            cols["w_carries"] = float(g["rush_attempt"].fillna(0).sum()) or float(len(g))
            re_ = _f(g["epa"].sum())
            if re_ is not None:
                cols["rushing_epa"] = round(re_, 1)
            ry = g["rushing_yards"].fillna(0)
            total_ry = float(ry.sum())
            if total_ry > 0:
                cols["breakaway_percentage"] = round(float(ry[ry >= 15].sum()) / total_ry * 100, 1)
            cols["explosive_runs_10_plus"] = int((ry >= 10).sum())
            sr = _f(g["success"].mean())
            if sr is not None:
                cols["rushing_success_rate"] = round(sr * 100, 1)
            epa_att = _f(g["epa"].mean())
            if epa_att is not None:
                cols["rushing_epa_per_att"] = round(epa_att, 3)
            if "first_down_rush" in g.columns:
                fd_rush = float(g["first_down_rush"].fillna(0).sum())
                cols["first_downs"] = cols.get("first_downs", 0.0) + fd_rush
                fd_rate = _rate_pct(fd_rush, cols["w_carries"])
                if fd_rate is not None:
                    cols["rush_first_down_rate"] = fd_rate
            att_rows = g[g["rush_attempt"].fillna(0) > 0]
            stuffed = _rate_pct(
                float((att_rows["rushing_yards"].fillna(0) <= 0).sum()),
                float(len(att_rows)))
            if stuffed is not None:
                cols["stuffed_rate"] = stuffed
            _add_gl_w(gsis, g, week)

        # --- Receiving per player+week ---
        for (gsis, week), g in pbp[pbp["receiver_player_id"].notna()].groupby(
                ["receiver_player_id", "week"]):
            pid = crosswalk.get(str(gsis).strip())
            if not pid:
                continue
            cols = _row(pid, week)
            cols["w_targets"] = float(len(g))
            receptions = float(g["complete_pass"].fillna(0).sum())
            cols["w_receptions"] = receptions
            rce = _f(g["epa"].sum())
            if rce is not None:
                cols["receiving_epa"] = round(rce, 1)
            total_yac = float(g["yards_after_catch"].fillna(0).sum())
            if receptions > 0:
                cols["yards_after_catch"] = round(total_yac, 0)
                cols["yards_after_catch_per_reception"] = round(total_yac / receptions, 1)
            sr = _f(g["success"].mean())
            if sr is not None:
                cols["receiving_success_rate"] = round(sr * 100, 1)
            epa_tgt = _f(g["epa"].mean())
            if epa_tgt is not None:
                cols["receiving_epa_per_target"] = round(epa_tgt, 3)
            if "yards_gained" in g.columns:
                exp_rec = _rate_pct(
                    float((g["yards_gained"].fillna(0) >= 16).sum()), float(len(g)))
                if exp_rec is not None:
                    cols["explosive_rec_rate"] = exp_rec
            air = float(g["air_yards"].fillna(0).sum()) if "air_yards" in g.columns else 0.0
            cols["w_rec_air_yards"] = air
            rec_yds = 0.0
            if "yards_gained" in g.columns:
                rec_yds = float(
                    g.loc[g["complete_pass"].fillna(0) > 0, "yards_gained"].fillna(0).sum())
            elif receptions > 0 and "air_yards" in g.columns:
                rec_yds = float(
                    g.loc[g["complete_pass"].fillna(0) > 0, "air_yards"].fillna(0).sum()
                ) + total_yac
            if air > 0:
                cols["racr"] = round(rec_yds / air, 3)
            rating = _passer_rating(
                float(len(g)), receptions, rec_yds,
                float(g["pass_touchdown"].fillna(0).sum())
                if "pass_touchdown" in g else 0.0,
                float(g["interception"].fillna(0).sum())
                if "interception" in g else 0.0,
            )
            if rating is not None:
                cols["qb_rating_when_targeted"] = rating
            if "first_down_pass" in g.columns:
                fd_rec = float(g["first_down_pass"].fillna(0).sum())
                cols["first_downs"] = cols.get("first_downs", 0.0) + fd_rec
                fd_rate = _rate_pct(fd_rec, float(len(g)))
                if fd_rate is not None:
                    cols["rec_first_down_rate"] = fd_rate
            if "air_yards" in g.columns:
                deep = _rate_pct(
                    float((g["air_yards"].fillna(-1) >= 20).sum()), float(len(g)))
                if deep is not None:
                    cols["deep_target_rate"] = deep
                if "yardline_100" in g.columns:
                    _both = g["air_yards"].notna() & g["yardline_100"].notna()
                    ez = _rate_pct(
                        float((g.loc[_both, "air_yards"]
                               >= g.loc[_both, "yardline_100"]).sum()),
                        float(len(g)))
                    if ez is not None:
                        cols["end_zone_target_rate"] = ez
            _add_gl_w(gsis, g, week)

        # Write the combined goal-line share (and its rollup weight) now
        # that both the rushing and receiving sections have accumulated.
        for (pid, wk), (gl_n, gl_teams) in gl_by_pw.items():
            denom = sum(gl_team_week.get((t, wk), 0.0) for t in gl_teams)
            if denom > 0:
                row = _row(pid, wk)
                row["w_team_gl_opps"] = denom
                gl_val = _rate_pct(gl_n, denom)
                if gl_val is not None:
                    row["goal_line_opp_share"] = gl_val

        # --- FTN charting (drop / contested / adjusted completion) per player+week ---
        if season >= FTN_FLOOR:
            try:
                ftn = nfl.import_ftn_data([season])
                # FTN has its own 'week' column; drop it before merging so we
                # use pbp's week without pandas creating week_x / week_y suffixes.
                ftn_trimmed = ftn.drop(columns=["week"], errors="ignore")
                # posteam joins the merge only when present: it feeds
                # first_read_share alone, and one missing column must
                # not take down the whole weekly FTN block.
                _merge_cols = ["game_id", "play_id", "week",
                               "receiver_player_id", "passer_player_id",
                               "rusher_player_id", "complete_pass",
                               "pass_attempt", "epa", "qb_dropback"]
                if "posteam" in pbp.columns:
                    _merge_cols.append("posteam")
                merged = ftn_trimmed.merge(
                    pbp[_merge_cols],
                    left_on=["nflverse_game_id", "nflverse_play_id"],
                    right_on=["game_id", "play_id"],
                    how="inner",
                )
                # FTN has no is_blitz column; blitzes are the n_blitzers
                # count. Warn once (not per player) and skip blitz outputs
                # if a future FTN release renames it again.
                if "n_blitzers" not in merged.columns:
                    print("[nflverse_metrics] WARNING: weekly FTN frame "
                          "missing n_blitzers; blitz_rate_faced/epa_vs_blitz "
                          f"will be skipped for {season} (FTN columns may "
                          "have been renamed upstream)")
                for _col, _what in (("is_interception_worthy", "turnover_worthy_rate"),
                                    ("is_screen_pass", "screen_target_rate"),
                                    ("is_contested_ball", "contested_target_rate"),
                                    ("read_thrown", "first_read_tgt_pct/designed_tgt_pct/first_read_pct/first_read_share")):
                    if _col not in merged.columns:
                        print("[nflverse_metrics] WARNING: weekly FTN frame "
                              f"missing {_col}; {_what} will be skipped for "
                              f"{season} (FTN columns may have been renamed "
                              "upstream)")
                # Team-week totals of first-read + designed targeted
                # throws: the first_read_share denominators. Designed
                # throws count as first-read throws (the designed
                # target is the first look by construction; this
                # matches the definition Fantasy Points publishes).
                team_week_fr_des: Dict[Tuple[str, Any], float] = {}
                if "read_thrown" in merged.columns and "posteam" in merged.columns:
                    _tgt_all = merged[merged["receiver_player_id"].notna()]
                    _codes_all = _tgt_all["read_thrown"].astype(str).str.strip()
                    _fd_all = _tgt_all[_codes_all.isin(["1", "DES"])]
                    for (_tm, _wk), _tg in _fd_all.groupby(["posteam", "week"]):
                        team_week_fr_des[(str(_tm), _wk)] = float(len(_tg))
                elif "posteam" not in merged.columns:
                    print("[nflverse_metrics] WARNING: weekly FTN frame "
                          "missing posteam; first_read_share will be "
                          f"skipped for {season} (pbp columns may have "
                          "been renamed upstream)")
                for (gsis, week), g in merged[merged["receiver_player_id"].notna()].groupby(
                        ["receiver_player_id", "week"]):
                    pid = crosswalk.get(str(gsis).strip())
                    if not pid:
                        continue
                    cols = _row(pid, week)
                    catchable = float(g["is_catchable_ball"].fillna(0).sum())
                    drops = float(g["is_drop"].fillna(0).sum())
                    contested = float(g["is_contested_ball"].fillna(0).sum())
                    contested_caught = float(
                        ((g["is_contested_ball"].fillna(0) > 0) &
                         (g["complete_pass"].fillna(0) > 0)).sum())
                    if catchable > 0:
                        cols["drop_rate"] = round(drops / catchable * 100, 1)
                    charted_targets = float(len(g))
                    if charted_targets > 0:
                        cols["uncatchable_tgt_rate"] = round(
                            (charted_targets - catchable) / charted_targets * 100, 1)
                    if contested > 0:
                        cols["contested_catch_rate"] = round(contested_caught / contested * 100, 1)
                    charted = float(len(g))
                    if "is_contested_ball" in g.columns and charted > 0:
                        ct_rate = _rate_pct(contested, charted)
                        if ct_rate is not None:
                            cols["contested_target_rate"] = ct_rate
                    if "is_screen_pass" in g.columns and charted > 0:
                        scr_rate = _rate_pct(
                            float(g["is_screen_pass"].fillna(0).sum()), charted)
                        if scr_rate is not None:
                            cols["screen_target_rate"] = scr_rate
                    # First-read / designed target rates from FTN read_thrown
                    # ("1" = first read, "DES" = designed play). The coding
                    # is validated for 2023+ only (2022 primary reads are
                    # not coded), so both metrics are season >= 2023 only.
                    if season >= 2023 and "read_thrown" in g.columns and charted > 0:
                        _reads = g["read_thrown"].astype(str).str.strip()
                        fr_rate = _rate_pct(float((_reads == "1").sum()), charted)
                        if fr_rate is not None:
                            cols["first_read_tgt_pct"] = fr_rate
                        des_rate = _rate_pct(float((_reads == "DES").sum()), charted)
                        if des_rate is not None:
                            cols["designed_tgt_pct"] = des_rate
                        # First-Read Share for the week: the player's
                        # first-read + designed targets over his team's
                        # first-read + designed targeted throws. Numerator
                        # and denominator both use the posteam on each
                        # play, so a traded player's stints stay separate.
                        if "posteam" in g.columns and team_week_fr_des:
                            _team = str(g["posteam"].mode().iat[0])
                            _g_team = g[g["posteam"] == _team]
                            _treads = _g_team["read_thrown"].astype(str).str.strip()
                            _fd_n = float(((_treads == "1")
                                           | (_treads == "DES")).sum())
                            share_rate = _rate_pct(
                                _fd_n,
                                team_week_fr_des.get((_team, week), 0.0))
                            if share_rate is not None:
                                cols["first_read_share"] = share_rate
                for (gsis, week), g in merged[merged["passer_player_id"].notna()].groupby(
                        ["passer_player_id", "week"]):
                    pid = crosswalk.get(str(gsis).strip())
                    if not pid:
                        continue
                    cols = _row(pid, week)
                    att = float(g["pass_attempt"].fillna(0).sum())
                    throwaways = float(g["is_throw_away"].fillna(0).sum()) if "is_throw_away" in g.columns else 0.0
                    denom = att - throwaways
                    if denom > 0:
                        cmp_ = float(g["complete_pass"].fillna(0).sum())
                        drops = float(g["is_drop"].fillna(0).sum()) if "is_drop" in g.columns else 0.0
                        cols["adjusted_completion_rate"] = round((cmp_ + drops) / denom * 100, 1)
                    # First Read %: targeted throws (rows with a receiver)
                    # coded first read or designed over all targeted
                    # throws. Designed throws count as first-read throws:
                    # the designed target is the first look by
                    # construction (matches the published Fantasy Points
                    # definition). 2023+ only, like the receiver reads.
                    if season >= 2023 and "read_thrown" in g.columns:
                        _tgt_rows = g[g["receiver_player_id"].notna()]
                        if len(_tgt_rows) > 0:
                            _preads = _tgt_rows["read_thrown"].astype(str).str.strip()
                            _fr_pct = _rate_pct(
                                float(((_preads == "1")
                                       | (_preads == "DES")).sum()),
                                float(len(_tgt_rows)))
                            if _fr_pct is not None:
                                cols["first_read_pct"] = _fr_pct
                    # Match season FTN: situation rates/EPA are dropback-only.
                    db = g[g["qb_dropback"].fillna(0) > 0] if "qb_dropback" in g.columns else g
                    dropbacks = float(len(db))
                    if dropbacks > 0:
                        if "is_play_action" in db.columns:
                            pa_rate = _rate_pct(float(db["is_play_action"].fillna(0).sum()), dropbacks)
                            if pa_rate is not None:
                                cols["play_action_rate"] = pa_rate
                            pa_mask = db["is_play_action"].fillna(0) > 0
                            if pa_mask.any() and "epa" in db.columns:
                                pa_epa = _f(db.loc[pa_mask, "epa"].mean())
                                if pa_epa is not None:
                                    cols["play_action_epa"] = round(pa_epa, 3)
                        if "is_qb_out_of_pocket" in db.columns:
                            oop_rate = _rate_pct(
                                float(db["is_qb_out_of_pocket"].fillna(0).sum()), dropbacks)
                            if oop_rate is not None:
                                cols["out_of_pocket_rate"] = oop_rate
                        if "n_blitzers" in db.columns:
                            blitz_mask = db["n_blitzers"].fillna(0) > 0
                            blitz_rate = _rate_pct(float(blitz_mask.sum()), dropbacks)
                            if blitz_rate is not None:
                                cols["blitz_rate_faced"] = blitz_rate
                            if blitz_mask.any() and "epa" in db.columns:
                                blitz_epa = _f(db.loc[blitz_mask, "epa"].mean())
                                if blitz_epa is not None:
                                    cols["epa_vs_blitz"] = round(blitz_epa, 3)
                        if "is_interception_worthy" in db.columns:
                            twp_rate = _rate_pct(
                                float(db["is_interception_worthy"].fillna(0).sum()),
                                dropbacks)
                            if twp_rate is not None:
                                cols["turnover_worthy_rate"] = twp_rate
                if "rusher_player_id" in merged.columns and "n_defense_box" in merged.columns:
                    for (gsis, week), g in merged[merged["rusher_player_id"].notna()].groupby(
                            ["rusher_player_id", "week"]):
                        pid = crosswalk.get(str(gsis).strip())
                        if not pid:
                            continue
                        stacked = g["n_defense_box"].fillna(0) >= 8
                        if stacked.any() and "epa" in g.columns:
                            stacked_epa = _f(g.loc[stacked, "epa"].mean())
                            if stacked_epa is not None:
                                _row(pid, week)["epa_vs_stacked_box"] = round(stacked_epa, 3)
            except Exception as e:
                print(f"[nflverse_metrics] weekly FTN unavailable for {season} ({e})")

    # ---------- PFR advstats rushing (yards before/after contact) ----------
    # Natively weekly; merged here so contact splits support week ranges like
    # the other rushing efficiency metrics.
    try:
        for (pid, week), pfr_cols in build_pfr_contact_yards_weekly(season).items():
            if pfr_cols:
                out.setdefault((pid, week), {}).update(pfr_cols)
    except Exception as e:
        print(f"[nflverse_metrics] weekly PFR contact yards unavailable for {season} ({e})")

    # ---------- PFR advstats passing/receiving (catchable ball %) ----------
    # Count-only rows: the weekly pct is derived against the pbp volume
    # weights already in the row (w_pass_att / w_targets), so week ranges
    # re-aggregate as totals ratios via the standard weighted machinery
    # (never an average of weekly pcts). Zero denominators are skipped.
    try:
        _pfr_counts = build_pfr_catchable_weekly(season)
        _apply_catchable_weekly(out, _pfr_counts)
        _apply_pressure_weekly(out, _pfr_counts)
    except Exception as e:
        print(f"[nflverse_metrics] weekly PFR catchable pct unavailable for {season} ({e})")
    try:
        _apply_rec_broken_tackles_weekly(
            out, build_pfr_rec_broken_tackles_weekly(season))
    except Exception as e:
        print(f"[nflverse_metrics] weekly PFR rec broken tackles unavailable for {season} ({e})")

    # ---------- PFR broken tackles (rushing + receiving charting) ----------
    try:
        for (pid, week), pfr_cols in build_pfr_broken_tackles_weekly(season).items():
            if pfr_cols:
                cols = out.setdefault((pid, week), {})
                cols["broken_tackles"] = round(
                    cols.get("broken_tackles", 0.0) + pfr_cols["broken_tackles"], 1
                )
    except Exception as e:
        print(f"[nflverse_metrics] weekly PFR broken tackles unavailable for {season} ({e})")

    # ---------- Weekly WOPR (1.5 * target share + 0.7 * air-yards share) ----------
    # Skipped when no team map is supplied.
    if teams_by_pid:
        try:
            _apply_weekly_wopr(out, teams_by_pid)
        except Exception as e:
            print(f"[nflverse_metrics] weekly WOPR unavailable for {season} ({e})")

    # Drop any (pid, week) buckets that ended up with only weight columns and no
    # actual metric value (e.g. a player who only appears as a rusher weight).
    _weight_only = {
        "w_dropbacks", "w_pass_att", "w_carries", "w_targets", "w_receptions",
        "w_pass_air_yards", "w_rec_air_yards", "w_pressure_opps",
        "w_third_down_dropbacks", "w_team_gl_opps",
    }
    for row in out.values():
        _apply_created_separation(row)
    return {k: v for k, v in out.items() if v and (set(v.keys()) - _weight_only)}
