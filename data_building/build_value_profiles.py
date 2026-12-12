"""Daily build entry point for descriptive player value profiles.

The compute lives in dashboard_services.value_profiles (ported from the
validated prototype v2.1); this wrapper is the cron-facing entry point,
mirroring how other daily builders are invoked from cron_daily.py.
"""
from __future__ import annotations


def run_value_profiles() -> dict:
    """Compute and store value profiles for both dynasty formats.

    Returns {format: row_count} for the cron log line.
    """
    from dashboard_services.value_profiles import compute_value_profiles

    results = compute_value_profiles(store=True)
    return {fmt: len(rows or []) for fmt, rows in (results or {}).items()}


if __name__ == "__main__":
    print(run_value_profiles())
