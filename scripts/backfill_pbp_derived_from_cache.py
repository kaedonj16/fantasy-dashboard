#!/usr/bin/env python3
"""
Backfill prospect play-by-play derived metrics from the CFBD
responses already sitting in the persistent store
(cfbd_response_cache) - no network.

The derivation lives inside the play-by-play targets parse
(ingestion.fetch_cfbd_targets_from_plays, pbp_sink) and the box
score game-log derivation (ingestion.derive_pbp_game_logs), and
this script drives both CACHE-ONLY: CFBD_PERSIST_STORE=1 makes
_cfbd_get consult the store before any network call, and
CFBD_CALL_BUDGET=0 makes the first would-be network call raise
before it is made, so a team-season whose plays / roster / box
scores are not all cached simply derives nothing instead of
spending quota.  Every game is held to the same validation as a
live fetch (derived receptions must equal the box score, named
coverage gate), so only honestly validated games contribute
aggregates, and game logs come from the same box scores.

Compositions here are adopt_stored=False (cache alone, from
scratch), and the fetch's targets bookkeeping writers
(_record_team_targets, _mark_weeks_fetched) are neutralized for the
run: a partial cache composition must never rewrite the stored
target totals or week marks.  Only derived-metric rows are ever
written, and only with --write; a player-season whose stored
aggregates already cover MORE games than the cache composition is
left untouched (game logs merge by game id and are idempotent).

Usage:
    DATABASE_URL=... python3 scripts/backfill_pbp_derived_from_cache.py \
        --draft-year 2027 [--draft-year 2026] [--write] [--player "jeremiah smith"]

Dry-run by default: prints how many prospect player-seasons gain
derived data from cache alone, per class and in total.
"""

import argparse
import json
import os
import statistics
import sys

# Cache-only discipline must be in place BEFORE ingestion is imported
# (CFBD_KEY is read at import time; the store flags are read per call).
os.environ["CFBD_PERSIST_STORE"] = "1"
os.environ["CFBD_CALL_BUDGET"] = "0"
os.environ.setdefault("CFBD_API_KEY", "cache-only-no-network")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_building.rookie_pipeline import ingestion  # noqa: E402


def _cached_plays_scope():
    """teams_by_year from the /plays keys present in the store."""
    teams_by_year = {}
    with ingestion._persist_connect() as conn:
        with conn.cursor() as cur:
            ingestion._persist_ensure_table(cur)
            cur.execute(
                "SELECT cache_key FROM cfbd_response_cache "
                "WHERE cache_key LIKE '/plays|%'")
            keys = [r[0] for r in cur.fetchall()]
    for key in keys:
        try:
            params = json.loads(key.split("|", 1)[1])
        except Exception:
            continue
        team = params.get("team")
        year = params.get("year")
        if team and year:
            teams_by_year.setdefault(int(year), set()).add(str(team))
    return {yr: sorted(ts) for yr, ts in sorted(teams_by_year.items())}


def _merge_row(dst, src):
    """Sum a composed team-season row into a player-season row
    (a transfer's two team-seasons land in one stored row)."""
    if dst is None:
        row = {k: int(src.get(k) or 0) for k in ingestion._PBP_COUNTER_KEYS}
        row["rec_top"] = list(src.get("rec_top") or [])
        row["rush_top"] = list(src.get("rush_top") or [])
        row["team"] = src.get("team")
        return row
    for k in ingestion._PBP_COUNTER_KEYS:
        dst[k] = int(dst.get(k) or 0) + int(src.get(k) or 0)
    dst["rec_top"] = ingestion._top3_merge(dst.get("rec_top"),
                                            src.get("rec_top"))
    dst["rush_top"] = ingestion._top3_merge(dst.get("rush_top"),
                                             src.get("rush_top"))
    if int(src.get("games_covered") or 0) >= int(dst.get("games_covered") or 0):
        dst["team"] = src.get("team")
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draft-year", type=int, action="append", required=True,
                    help="draft class year (repeatable)")
    ap.add_argument("--season", type=int, action="append", default=None,
                    help="restrict the plays scope to these college "
                         "seasons (repeatable; default: every cached "
                         "season)")
    ap.add_argument("--write", action="store_true",
                    help="persist derived rows (default: dry-run)")
    ap.add_argument("--player", default=None,
                    help="also print this player's collected aggregates "
                         "and game logs (name_lower, e.g. \"jeremiah smith\")")
    args = ap.parse_args()

    if not os.environ.get("DATABASE_URL"):
        print("DATABASE_URL is not set - the persistent store and the "
              "derived tables both live in Postgres. Aborting.")
        return 2

    scope = _cached_plays_scope()
    if args.season:
        wanted = set(args.season)
        scope = {yr: ts for yr, ts in scope.items() if yr in wanted}
    n_team_seasons = sum(len(v) for v in scope.values())
    print(f"[pbp-cache] cached /plays scope: {n_team_seasons} "
          f"team-seasons across {len(scope)} seasons "
          f"({', '.join(str(y) for y in scope)})")
    if not scope:
        print("[pbp-cache] no cached /plays payloads - nothing to derive")
        return 0

    # A partial cache composition must never touch targets bookkeeping.
    ingestion._record_team_targets = lambda *a, **k: None
    ingestion._mark_weeks_fetched = lambda *a, **k: None

    grand_plays = 0
    grand_logs = 0
    for draft_year in args.draft_year:
        collected = {}  # (name, season) -> composed row

        def _collect(season, team, rows_by_name):
            for name, row in (rows_by_name or {}).items():
                if not row:
                    continue
                key = (name, int(season))
                collected[key] = _merge_row(collected.get(key), row)

        game_targets = {}  # season -> name -> {game_id: targets}

        def _collect_game_targets(season, team, per_game_by_name):
            season_map = game_targets.setdefault(int(season), {})
            for name, per_game in (per_game_by_name or {}).items():
                season_map.setdefault(name, {}).update(per_game)

        ingestion.fetch_cfbd_targets_from_plays(
            draft_year, scope, adopt_stored=False, pbp_sink=_collect,
            game_targets_sink=_collect_game_targets)

        prospects = ingestion._class_prospect_name_keys(draft_year)
        gained = {k: v for k, v in collected.items() if k[0] in prospects}
        print(f"[pbp-cache] class {draft_year}: {len(gained)} prospect "
              f"player-seasons gain play-by-play aggregates from cache alone")
        grand_plays += len(gained)

        logs = ingestion.derive_pbp_game_logs(
            draft_year, scope, name_keys=prospects)
        log_gained = {(n, s) for n, yrs in logs.items()
                      for s, lines in yrs.items() if lines}
        print(f"[pbp-cache] class {draft_year}: {len(log_gained)} prospect "
              f"player-seasons gain game logs from cache alone")
        grand_logs += len(log_gained)

        if args.player:
            for (name, season), row in sorted(gained.items()):
                if name != args.player:
                    continue
                print(f"[pbp-cache] {name} {season}: games_covered="
                      f"{row['games_covered']} targets={row['plays_targets']} "
                      f"carries={row['plays_carries']} tgt_rz={row['tgt_rz']}/"
                      f"{row['team_tgt_rz']} car_rz={row['car_rz']}/"
                      f"{row['team_car_rz']} inside5={row['car_inside5']} "
                      f"air={row['air_yards']} on {row['air_classified']} "
                      f"charted catches ({row['air_excluded']} excluded) "
                      f"rec_yds={row['rec_yds_total']} top3={row['rec_top']} "
                      f"rush_yds={row['rush_yds_total']} top3={row['rush_top']}")
            for (name, season) in sorted(log_gained):
                if name != args.player:
                    continue
                lines = logs[name][season]
                scrim = [int(l.get("rush_yds") or 0)
                         + int(l.get("rec_yds") or 0) for l in lines]
                boom = sum(1 for v in scrim if v >= 100)
                top10 = [v for l, v in zip(lines, scrim)
                         if l.get("vs_top10") is True]
                print(f"[pbp-cache] {name} {season} game logs: "
                      f"{len(lines)} games, median scrimmage "
                      f"{statistics.median(scrim):.0f}, best {max(scrim)}, "
                      f"boom {boom}/{len(lines)}, vs top-10 defenses "
                      f"{len(top10)} games")

        if args.write:
            existing = ingestion._get_existing_pbp_derived(
                draft_year, sorted({s for _n, s in gained}))
            by_season = {}
            for (name, season), row in gained.items():
                by_season.setdefault(season, {})[name] = row
            written = skipped = 0
            for season, rows_by_name in sorted(by_season.items()):
                keep = {}
                for name, row in rows_by_name.items():
                    prev = (existing.get(name, {}).get(season) or {})
                    if int(prev.get("games_covered", 0)) > int(
                            row.get("games_covered", 0)):
                        skipped += 1
                        continue
                    keep[name] = row
                written += ingestion._write_player_pbp_derived(
                    draft_year, season, keep)
            log_written = 0
            log_by_season = {}
            for name, yrs in logs.items():
                for season, lines in yrs.items():
                    if lines:
                        log_by_season.setdefault(season, {})[name] = lines
            for season, by_name in sorted(log_by_season.items()):
                log_written += ingestion._write_player_game_logs(
                    draft_year, season, by_name)
            tgt_patched = ingestion._persist_game_log_targets(
                draft_year, game_targets)
            print(f"[pbp-cache] class {draft_year}: wrote {written} "
                  f"aggregate rows, skipped {skipped} already covered by "
                  f"more games; wrote {log_written} game-log rows; "
                  f"merged per-game targets into {tgt_patched} "
                  f"player-seasons")

    print(f"[pbp-cache] TOTAL: {grand_plays} prospect player-seasons gain "
          f"aggregates, {grand_logs} gain game logs, from cache alone"
          + ("" if args.write else " (dry-run, nothing written)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
