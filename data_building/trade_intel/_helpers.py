"""Shared leaf helpers for the trade-intel package.

These tiny pure functions were previously copy-pasted across analytics.py,
trade_value_model.py and trade_pattern_model.py (and the diagnose_wls script).
Kept in a dependency-free module so any trade-intel module can import them
without risk of an import cycle.
"""
from __future__ import annotations

# Exponential time decay for trade weights (2026-12-01 tuning): a smooth
# half-life curve replaces the old 4-step cliff (1.0 / 0.4 / 0.1 / 0.02 at
# 14/30/60 days). The cliffs made a player's backing collapse overnight when
# his newest trades crossed a step boundary - exactly when a segment goes
# quiet - and the steps double-counted trade age alongside the (now removed)
# freshness shrink. Half-life 21 days: ~0.63 at 14d, ~0.37 at 30d, ~0.14 at
# 60d, floored at DECAY_FLOOR so the oldest in-window trades still count a
# little. Trades beyond the callers' lookback window are never loaded, so
# the floor is the effective weight at the window edge (~120d).
DECAY_HALF_LIFE_DAYS = 21.0
DECAY_FLOOR = 0.02


def _decay_weight(days_ago: float) -> float:
    if days_ago is None:
        return DECAY_FLOOR
    age = max(0.0, float(days_ago))
    return max(0.5 ** (age / DECAY_HALF_LIFE_DAYS), DECAY_FLOOR)


def _size_bucket(num_teams: int) -> str:
    """Map raw team count to one of four canonical size buckets."""
    if num_teams <= 9:
        return "8"
    if num_teams <= 11:
        return "10"
    if num_teams == 12:
        return "12"
    return "14"
