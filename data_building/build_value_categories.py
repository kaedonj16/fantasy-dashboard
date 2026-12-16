"""Monthly snapshot entry point for player value categories.

The compute lives in dashboard_services.value_categories; this wrapper
is the cron-facing entry point for the monthly value-category-snapshot
service (render.yaml), mirroring how data_building.build_value_profiles
faces the daily cron. Categories are a monthly snapshot by design
(Kaedon, 2026-12-16): this job is deliberately NOT a step in
cron_daily.py.
"""
from __future__ import annotations


def run_value_categories() -> dict:
    """Compute and store one value-category snapshot.

    Returns the run summary ({snapshot_date, players, picks, skipped})
    for the cron log line.
    """
    from dashboard_services.value_categories import compute_value_categories

    return compute_value_categories(store=True)


if __name__ == "__main__":
    print(run_value_categories())
