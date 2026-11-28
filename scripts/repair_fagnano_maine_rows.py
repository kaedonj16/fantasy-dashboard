#!/usr/bin/env python3
"""Repair Joe Fagnano's stored Maine season rows (QB lab,
2026-11-27; ships with model v3.15).

Background (the defect): Fagnano's four Maine seasons
(2019-2022) are stored in rookie_prospect_source_data with
team = NULL, and the 2019 row carries games_played = 4
against a full-season counting line (184 att / 1,835 yds /
17 TD). At GP 4 the 2019 season prices at 458.8 pass
yds/game - a rate no season in the pool honestly owns -
and the four unattributed rows feed his experience leg
with phantom denominators (the lab's UConn-only rescoring
prices experience 60 and his grade at 69.86 against the
stored 71.95).

The verified record (Wikipedia's season table, The
Football Database, and UConn's official bio agree; the
stored counting stats match the verified full-season
lines to the attempt):
  2019 Maine: 8 GP (stored 4 - the one wrong denominator;
    he appeared in eight games, starting six)
  2020 Maine: 4 GP (stored 4 - correct; the COVID spring
    season was four games long)
  2021 Maine: 4 GP (stored 4 - correct; a high ankle
    sprain held him to four appearances)
  2022 Maine: 11 GP (stored 11 - correct)

So the repair is: attribute all four rows to Maine, and
correct the 2019 games_played 4 -> 8. No counting stat is
touched, and no other player's row can match the guard.

Safety:
- Dry-run by default; nothing is written without --write.
- Fails closed: no DATABASE_URL -> exit 1, nothing touched.
- Each UPDATE re-states the defective state in its WHERE
  clause (player, season, team IS NULL, the stored GP), so
  a row that changed between the census and the write is
  not touched unless it still matches the defect exactly.

Run the repair together with the post-3.15 regrade: grades
stored before the repair priced the phantom 2019 rates.
"""
from __future__ import annotations

import os
import sys

_PLAYER_ID = "ROOKIE_2026_JOE_FAGNANO"

# season -> (verified team, verified games_played, stored
# defective games_played the guard expects to find)
_REPAIRS = {
    2019: ("Maine", 8, 4),
    2020: ("Maine", 4, 4),
    2021: ("Maine", 4, 4),
    2022: ("Maine", 11, 11),
}


def main() -> int:
    write = "--write" in sys.argv[1:]
    if not os.getenv("DATABASE_URL", "").strip():
        print("[fagnano repair] DATABASE_URL is not set - "
              "failing closed, nothing touched.", file=sys.stderr)
        return 1
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from dashboard_services.db import get_conn

    with get_conn() as conn:
        rows = conn.execute(
            """SELECT season, team, games_played, pass_attempts,
                      pass_yards, pass_tds
               FROM rookie_prospect_source_data
               WHERE player_id = %s AND season IN (2019, 2020, 2021, 2022)
               ORDER BY season""", (_PLAYER_ID,)).fetchall()
        print(f"[fagnano repair] {len(rows)} stored Maine-era rows "
              f"for {_PLAYER_ID}:")
        planned = []
        for r in rows:
            season = int(r["season"])
            target = _REPAIRS.get(season)
            if target is None:
                continue
            team, gp_new, gp_stored = target
            defective = (r["team"] is None
                         and int(r["games_played"]) == gp_stored)
            print(f"  {season}: team {r['team']!r} -> {team!r}, "
                  f"GP {r['games_played']} -> {gp_new} "
                  f"({r['pass_attempts']} att / {r['pass_yards']} yds / "
                  f"{r['pass_tds']} TD)"
                  f"{'' if defective else '  [GUARD MISS - skipped]'}")
            if defective:
                planned.append(season)
        if len(planned) != len(_REPAIRS):
            print(f"[fagnano repair] guard matched {len(planned)} of "
                  f"{len(_REPAIRS)} expected rows - failing closed, "
                  "nothing written.", file=sys.stderr)
            return 1
        if not write:
            print("[fagnano repair] dry run - nothing written. "
                  "Re-run with --write to repair.")
            return 0
        fixed = 0
        for season in planned:
            team, gp_new, gp_stored = _REPAIRS[season]
            cur = conn.execute(
                """UPDATE rookie_prospect_source_data
                   SET team = %s, games_played = %s
                   WHERE player_id = %s AND season = %s
                     AND team IS NULL AND games_played = %s""",
                (team, gp_new, _PLAYER_ID, season, gp_stored))
            fixed += cur.rowcount or 0
        conn.commit()
        print(f"[fagnano repair] wrote {fixed} repaired rows.")
        after = conn.execute(
            """SELECT season, team, games_played
               FROM rookie_prospect_source_data
               WHERE player_id = %s AND season IN (2019, 2020, 2021, 2022)
               ORDER BY season""", (_PLAYER_ID,)).fetchall()
        for r in after:
            print(f"  verify {r['season']}: team={r['team']!r} "
                  f"GP={r['games_played']}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
