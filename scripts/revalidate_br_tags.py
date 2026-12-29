#!/usr/bin/env python3
"""BR tag ADP-drift revalidation: keep the served edition honest
at current prices.

An edition freezes its prices at generation, but every tag is a
price-relative claim and ADP moves all offseason. This pass
re-reads the newest Sleeper ADP snapshot for the current
edition's basis season, recomputes each call's price rank and
gap against its frozen expected rank, and - with --write -
freezes a new serving revision (the rN pattern) in which calls
whose price premise died are marked drift-dropped, plus one
ledger drift event per change. Dropped calls restore
automatically if the price drifts back: the state is
re-evaluated from the current price on every run. Without
--write it is a dry run: the events print, nothing is written.

Cadence: WEEKLY, from the edition's generation until its
expiry, run in the jobs app exactly like the generation runs
(a scheduled task invoking this script with --write). Weekly
matches the speed offseason ADP actually moves; the pass is
idempotent, so a missed or doubled run changes nothing. It
no-ops cleanly when there is no current edition, when the
edition has expired, or when no ADP snapshot exists.

Usage:
    python scripts/revalidate_br_tags.py [--write] [--as-of YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

from dashboard_services import br_tags  # noqa: E402
import dashboard_services.br_tag_edition as gen  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true",
                        help="freeze the drift revision and "
                             "append the ledger drift events "
                             "(default: dry run, print only)")
    parser.add_argument("--as-of", default=None,
                        help="revalidation date stamp "
                             "(default: today)")
    args = parser.parse_args()

    edition = br_tags.load_current_edition()
    if not edition:
        print("no current edition; nothing to revalidate")
        return 0
    if not br_tags.edition_is_live(edition):
        print(f"edition {edition.get('edition')} is past its "
              f"expiry ({edition.get('expiry')}); nothing serves, "
              f"nothing to revalidate")
        return 0
    new_edition, events, notes = gen.revalidate_edition(
        edition, as_of=args.as_of)
    for note in notes:
        print(f"note: {note}")
    if new_edition is None:
        print("no drift changes; the edition serves as frozen")
        return 0
    print(f"drift revision {new_edition['edition']} "
          f"(base {edition.get('edition')}): "
          f"{len(events)} change(s)")
    for event in events:
        print(f"  {event['action']:<9} {event['verb']:<12} "
              f"{event['name']}: gap {event['old_gap']} -> "
              f"{event['new_gap']}, price rank "
              f"{event['old_price_rank']} -> "
              f"{event['new_price_rank']}"
              + (f" - {event['reason']}" if event.get("reason")
                 else ""))
    if not args.write:
        print("dry run only; re-run with --write to freeze "
              "this revision")
        return 0
    result = gen.write_revalidation(new_edition, events)
    print(f"written: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
