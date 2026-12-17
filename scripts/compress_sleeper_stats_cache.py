#!/usr/bin/env python3
"""Convert shipped Sleeper weekly stat files to minified .json.gz.

The tracked ``cache/sleeper_stats/sleeper_stats_s{season}_w{week}.json``
files (2016-2025, ~99 MB of indent=2 JSON) power the historical
season-stat lines in player views, so every season and every row is
kept -- only the storage format changes. Each non-empty weekly file is
rewritten as minified JSON inside a deterministic gzip (mtime=0), and
the plain file is removed only after the decompressed content parses
to an object identical to the original.

Empty placeholder files (``{}`` -- e.g. week 18 of the 17-week seasons)
are left as plain .json on purpose: runtime code treats a tiny plain
file as "no games yet" (see _sleeper_week_cache_populated's size check
and fetch_week_stats' empty-stale refetch), and a gzipped empty dict
would defeat both checks. Redzone files are small and stay plain.

All production readers handle both formats (utils.data_cache.read_json
sniffs gzip content; glob_json_files / resolve_json_path match both
extensions), and the runtime writer keeps writing plain .json for
fetched weeks, so the directory is mixed-format by design.

Usage:
    python3 scripts/compress_sleeper_stats_cache.py [--dir cache/sleeper_stats]
    python3 scripts/compress_sleeper_stats_cache.py --verify-only
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import sys
from pathlib import Path


def _canonical_bytes(data) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _gzip_bytes(payload: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=0) as fh:
        fh.write(payload)
    return buf.getvalue()


def convert_file(path: Path) -> str:
    """Convert one weekly file; returns a status string. Verifies identity."""
    original = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(original, dict) or not original:
        return "skipped-empty"
    payload = _canonical_bytes(original)
    gz_path = path.with_suffix(path.suffix + ".gz")
    tmp = gz_path.with_suffix(gz_path.suffix + ".tmp")
    tmp.write_bytes(_gzip_bytes(payload))
    # Verify before the plain file goes anywhere: the decompressed content
    # must parse to exactly the original object.
    with gzip.open(tmp, "rt", encoding="utf-8") as fh:
        roundtrip = json.load(fh)
    if roundtrip != original:
        tmp.unlink()
        raise SystemExit(f"identity check failed for {path}; plain file kept")
    os.replace(tmp, gz_path)
    path.unlink()
    return "converted"


def verify_dir(stats_dir: Path) -> int:
    """Every .json.gz in the dir must decompress to a JSON dict."""
    bad = 0
    for gz_path in sorted(stats_dir.glob("sleeper_stats_s*_w*.json.gz")):
        try:
            with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict) or not data:
                print(f"BAD (empty/non-dict): {gz_path.name}")
                bad += 1
        except Exception as exc:  # noqa: BLE001 - report and count
            print(f"BAD (unreadable): {gz_path.name}: {exc}")
            bad += 1
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="cache/sleeper_stats")
    ap.add_argument("--verify-only", action="store_true",
                    help="only check existing .json.gz files, convert nothing")
    args = ap.parse_args()
    stats_dir = Path(args.dir)
    if not stats_dir.is_dir():
        print(f"no such directory: {stats_dir}")
        return 1

    if not args.verify_only:
        counts = {"converted": 0, "skipped-empty": 0}
        digest = hashlib.sha256()
        for path in sorted(stats_dir.glob("sleeper_stats_s*_w*.json")):
            status = convert_file(path)
            counts[status] += 1
            if status == "converted":
                gz_path = path.with_suffix(path.suffix + ".gz")
                with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
                    digest.update(_canonical_bytes(json.load(fh)))
        print(f"converted: {counts['converted']}, skipped-empty: {counts['skipped-empty']}")
        print(f"canonical-content sha256 over converted files: {digest.hexdigest()}")

    bad = verify_dir(stats_dir)
    total = sum(p.stat().st_size for p in stats_dir.iterdir() if p.is_file())
    print(f"verify: {bad} bad file(s); directory total now {total:,} bytes")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
