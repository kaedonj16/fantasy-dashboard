#!/usr/bin/env python3
"""Generate (and freeze) a BR tag edition.

Usage:
    python3 scripts/generate_br_tag_edition.py --season 2027 \
        [--as-of 2026-12-28] [--expiry 2027-09-09] [--dry-run]

Providers whose data is unavailable in this environment contribute
no calls and print a note; the edition ships with what the available
legs actually produced, never fabricated calls.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--expiry", default=None,
                    help="Week 1 date of the edition season (YYYY-MM-DD)")
    ap.add_argument("--revision", type=int, default=1,
                    help="edition revision: >1 freezes a NEW edition "
                         "(<season>-preseason-rN) instead of replacing "
                         "the frozen original; use when gate changes "
                         "regenerate an existing season's edition")
    ap.add_argument("--surface-from", default=None,
                    help="YYYY-MM-DD: pin the date the edition starts "
                         "surfacing on draft surfaces (default: the "
                         "gate opens when the site's current NFL "
                         "season reaches the edition's season)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--print-json", action="store_true",
                    help="also print the full edition JSON (for "
                         "capturing a run inside the jobs container, "
                         "where the frozen files are then committed "
                         "from the printed payload)")
    args = ap.parse_args()

    from datetime import date
    as_of = args.as_of or date.today().isoformat()
    expiry = args.expiry or f"{args.season}-09-09"

    from dashboard_services.br_tag_edition import generate_edition, write_edition
    edition, notes = generate_edition(args.season, as_of, expiry,
                                      revision=args.revision,
                                      surface_from=args.surface_from)
    for note in notes:
        print(f"note: {note}")
    by_verb: dict = {}
    for call in edition["calls"]:
        by_verb[call["verb"]] = by_verb.get(call["verb"], 0) + 1
    print(json.dumps({"edition": edition["edition"], "calls": len(edition["calls"]),
                      "by_verb": by_verb}, indent=1))
    for call in edition["calls"]:
        cst = call.get("cost") or {}
        print(f"  {call['verb']:12s} {call.get('name')} ({call.get('position')}, "
              f"{call.get('team')}) [{call.get('confidence')}] "
              f"legs={','.join(call.get('legs') or [])} "
              f"cost_adp={cst.get('adp')} cost_rank={cst.get('cost_rank')} "
              f"market={cst.get('market_value')}")
    if args.print_json:
        print("EDITION_JSON_BEGIN")
        print(json.dumps(edition))
        print("EDITION_JSON_END")
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    print(json.dumps(write_edition(edition), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
