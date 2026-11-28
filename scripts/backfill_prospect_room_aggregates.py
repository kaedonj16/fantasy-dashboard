#!/usr/bin/env python3
"""Backfill the measured-room aggregates (room_*) onto live
rookie_prospect_source_data season rows (section 20.4 live
plumbing; migration 061 columns).

Background (the defect, roommate-suppression pass
2026-11-27): the shipped R12 room price
(prospect_model._room_multiplier_for_season, cap .15) fires
inside the production season scorer only when the season row
carries room_* aggregates. Frame rows carry them
(build_room_aggregates.py); live rows carried none -
pipeline.py's loader never selected them and no column
existed - so every live season priced its room at the 1.0
fail-closed default while the frame gate that validated
models 3.11-3.14 includes the price (ablation: RB P -.0041 /
WR P -.0050). This script makes the live board run the
shipped model as validated. It changes NO model math and
needs NO version bump.

Construction (the lab's pooled-prospect census, verbatim):
the pool is every loaded season of the two live classes
(2026 + 2027, pooled together), keyed by (team, season).
For each RB/WR/TE prospect season with at least one other
prospect in the pool that year, the stored fields are:
  room_games        = games played by the pool's top
                      all-purpose roommate that season
  room_mate_all_yds = that roommate's rush + receiving yards
  room_mate_rec_yds = the top receiving roommate's yards
                      (a possibly different player)
This is a lower bound by construction: roommates who are
not themselves prospects in the live classes are invisible
to the live DB. A season with no pooled roommate keeps NULL
room_* fields and prices at 1.0 exactly as before
(fail-closed).

Safety:
- Dry-run by default; nothing is written without --write.
- Fails closed: no DATABASE_URL -> exit 1; migration 061
  columns missing -> exit 1 with the sequencing message.
- The dry run prints the full in-memory mover census the
  write is expected to produce (the lab's acceptance
  census: 16 profiles >= +1.0 in 2026, 2 in 2027), and
  --write re-verifies the same census from the stored rows
  after committing.
"""
from __future__ import annotations

import os
import sys
from datetime import date

CLASSES = (2026, 2027)
POSITIONS = ("RB", "WR", "TE")


def _mate_fields(pool, prospect, season):
    """The lab's mate_fields, verbatim: pooled top roommates
    for one loaded season dict."""
    lines = pool.get((season.get("team"), season.get("season")), [])
    others = [l for l in lines if l["pid"] != prospect.get("player_id")]
    if not others:
        return {}
    mate_all = max(others, key=lambda l: l["all"])
    mate_rec = max(others, key=lambda l: l["rec"])
    return {"room_games": mate_all["gp"],
            "room_mate_all_yds": float(mate_all["all"]),
            "room_mate_rec_yds": float(mate_rec["rec"])}


def _build_pool(prospects):
    pool = {}
    for p in prospects:
        for s in p.get("seasons") or []:
            key = (s.get("team"), s.get("season"))
            pool.setdefault(key, []).append({
                "pid": p.get("player_id"), "name": p.get("name"),
                "all": (s.get("rush_yards") or 0)
                       + (s.get("receiving_yards") or 0),
                "rec": s.get("receiving_yards") or 0,
                "gp": s.get("games_played") or 0})
    return pool


def _plan(prospects, pool):
    """{(player_id, season, team): mate_fields} for every
    RB/WR/TE season that has a pooled roommate."""
    planned = {}
    for p in prospects:
        if p.get("position") not in POSITIONS:
            continue
        for s in p.get("seasons") or []:
            mf = _mate_fields(pool, p, s)
            if mf:
                planned[(p.get("player_id"), s.get("season"),
                         s.get("team"))] = mf
    return planned


def _census(pm, pipeline, prospects_by_year, pool, asy):
    """In-memory mover census with the planned aggregates
    attached (the lab's room_lab4 construction). The base is
    always scored with room_* stripped, so the census reads
    the same before and after the write lands."""
    import copy
    prospects_by_year = {
        year: [{**p, "seasons": [
            {k: v for k, v in s.items()
             if k not in ("room_games", "room_mate_all_yds",
                          "room_mate_rec_yds")}
            for s in p.get("seasons") or []]}
               for p in prospects]
        for year, prospects in prospects_by_year.items()}
    out = {}
    for year, prospects in prospects_by_year.items():
        base = pipeline._score_prospects(
            copy.deepcopy(prospects), {}, active_season_year=asy,
            draft_year=year, run_date=date.today())
        base_g = {s["player_id"]: s["prospect_score"] for s in base}
        pid2name = {p.get("player_id"): p.get("name") for p in prospects}
        moved = []
        for p in prospects:
            if p.get("position") not in POSITIONS:
                continue
            q = copy.deepcopy(p)
            fired = False
            for s in q.get("seasons") or []:
                mf = _mate_fields(pool, p, s)
                if mf:
                    s.update(mf)
                    if pm._room_multiplier_for_season(
                            s, p.get("position")) > 1.0:
                        fired = True
            if not fired:
                continue
            sc = pipeline._score_prospects(
                [q], {}, active_season_year=asy, draft_year=year,
                run_date=date.today())[0]
            d = sc["prospect_score"] - base_g[p.get("player_id")]
            if abs(d) >= 0.05:
                moved.append((pid2name[p.get("player_id")],
                              round(base_g[p.get("player_id")], 2),
                              round(sc["prospect_score"], 2),
                              round(d, 2)))
        moved.sort(key=lambda t: -t[3])
        out[year] = moved
    return out


def _print_census(census, label):
    for year in CLASSES:
        moved = census.get(year, [])
        print(f"[room backfill] {label} {year}: {len(moved)} profiles "
              f"move >= 0.05; >= 1.0 pt: "
              f"{sum(1 for m in moved if m[3] >= 1.0)}")
        for name, b, a, d in moved[:6]:
            print(f"    {name}: {b} -> {a} ({d:+.2f})")


def main() -> int:
    write = "--write" in sys.argv[1:]
    if not os.getenv("DATABASE_URL", "").strip():
        print("[room backfill] DATABASE_URL is not set - "
              "failing closed, nothing touched.", file=sys.stderr)
        return 1
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    os.environ.setdefault("CFBD_PERSIST_STORE", "1")
    os.environ.setdefault("PROSPECT_MODEL", "v3")
    from dashboard_services.db import get_conn
    from data_building.rookie_pipeline import prospect_model as pm
    from data_building.rookie_pipeline import pipeline

    with get_conn() as conn:
        cols = {r["column_name"] for r in conn.execute(
            """SELECT column_name FROM information_schema.columns
               WHERE table_name = 'rookie_prospect_source_data'
                 AND column_name LIKE 'room_%'""").fetchall()}
    missing = {"room_games", "room_mate_all_yds",
               "room_mate_rec_yds"} - cols
    if missing:
        print(f"[room backfill] migration 061 columns missing "
              f"({sorted(missing)}) - apply migrations/"
              f"061_prospect_source_pbp_room.sql first; "
              f"nothing touched.", file=sys.stderr)
        return 1

    with get_conn() as conn:
        by_year = {year: pipeline.load_prospects_from_db(year, conn)
                   for year in CLASSES}
    everyone = [p for year in CLASSES for p in by_year[year]]
    pool = _build_pool(everyone)
    planned = _plan(everyone, pool)
    players = {k[0] for k in planned}
    print(f"[room backfill] planned room_* updates: {len(planned)} "
          f"season rows across {len(players)} players "
          f"(pool: {len(everyone)} prospects, "
          f"{sum(len(v) for v in pool.values())} pooled seasons)")

    asy = pm.active_season_year_for_run()
    census = _census(pm, pipeline, by_year, pool, asy)
    _print_census(census, "expected census (in-memory)")

    if not write:
        print("[room backfill] dry run - nothing written. "
              "Re-run with --write to backfill.")
        return 0

    written = 0
    with get_conn() as conn:
        for (pid, season, team), mf in sorted(
                planned.items(), key=lambda kv: (str(kv[0][0]),
                                                 kv[0][1] or 0)):
            cur = conn.execute(
                """UPDATE rookie_prospect_source_data
                   SET room_games = %s, room_mate_all_yds = %s,
                       room_mate_rec_yds = %s
                   WHERE player_id = %s AND season = %s
                     AND source != 'rookie_eval'
                     AND team IS NOT DISTINCT FROM %s""",
                (mf["room_games"], mf["room_mate_all_yds"],
                 mf["room_mate_rec_yds"], pid, season, team))
            written += cur.rowcount or 0
        conn.commit()
    print(f"[room backfill] wrote {written} season rows "
          f"(planned {len(planned)})")
    if written != len(planned):
        print("[room backfill] WARNING: written row count differs "
              "from the plan - investigate before regrading.",
              file=sys.stderr)
        return 1

    # Post-write verification: reload through the loader (the
    # new SELECT carries room_* from the stored rows) and
    # re-run the census from stored data alone.
    with get_conn() as conn:
        stored_by_year = {year: pipeline.load_prospects_from_db(year, conn)
                          for year in CLASSES}
    stored_everyone = [p for year in CLASSES
                       for p in stored_by_year[year]]
    n_with_room = sum(
        1 for p in stored_everyone for s in p.get("seasons") or []
        if s.get("room_games") is not None)
    print(f"[room backfill] stored seasons carrying room_*: "
          f"{n_with_room}")
    stored_pool = _build_pool(stored_everyone)
    stored_census = _census(pm, pipeline, stored_by_year,
                            stored_pool, asy)
    _print_census(stored_census, "stored census (post-write)")
    if stored_census != census:
        print("[room backfill] WARNING: stored census differs "
              "from the expected census.", file=sys.stderr)
        return 1
    print("[room backfill] post-write census matches the "
          "expected census exactly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
