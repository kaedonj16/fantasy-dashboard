"""Grading for BR tag calls (Buy / Fade / Upside Shot) against a pick.

Pure functions, no I/O. The verdict bands are the Draft Recap's own
(``utils/draft_recap.performance_grade`` tiers: Steal / Hit /
As drafted / Reach / Bust, best to worst). Tag grading never changes a
letter or a verdict; it reads the band the performance pass already
produced for that pick and scores the frozen call against the pick's
actual cost on the same scale:

- Fade pick: hit when the return landed below cost (Reach / Bust),
  miss when it beat cost (Steal / Hit), partial at cost (As drafted).
- Buy pick: hit when the return met or beat cost (Steal / Hit),
  partial at cost, miss below cost (Reach / Bust).
- Upside Shot pick: graded on ceiling, not band parity. Hit when the
  pick returned a Steal, or a Hit whose raw positional rank delta is
  a tier jump (finish at least 6 positional ranks above cost);
  partial on any other Hit; miss at or below cost.

A pick with no performance verdict yet (season not graded, player not
in the graded pool) is "pending", never a miss. Injury-shortened
voids are decided by the caller (the performance pool already excludes
them) and arrive here as a missing verdict.
"""
from __future__ import annotations

from typing import Optional

_BANDS = ("Steal", "Hit", "As drafted", "Reach", "Bust")


def grade_tag_at_pick(verb: Optional[str], verdict: Optional[str], *,
                      delta: Optional[float] = None) -> Optional[str]:
    """hit / partial / miss for one tagged pick, or None when the pick
    has no performance verdict to grade against yet."""
    if not verb or verdict not in _BANDS:
        return None
    if verb == "Fade":
        if verdict in ("Reach", "Bust"):
            return "hit"
        if verdict in ("Steal", "Hit"):
            return "miss"
        return "partial"
    if verb == "Buy":
        if verdict in ("Steal", "Hit"):
            return "hit"
        if verdict == "As drafted":
            return "partial"
        return "miss"
    if verb == "Upside Shot":
        if verdict == "Steal":
            return "hit"
        if verdict == "Hit":
            if delta is not None and delta >= 6:
                return "hit"
            return "partial"
        if verdict == "As drafted":
            return "partial"
        return "miss"
    return None


def rollup(tag_grades) -> dict:
    """Edition roll-up from per-pick grades: {verb: {graded, hit,
    partial, miss, hit_rate}} plus an "all" row. Rates are raw counts;
    surfaces suppress display below 10 graded calls per the spec."""
    out: dict = {}
    total = {"graded": 0, "hit": 0, "partial": 0, "miss": 0}
    for verb, grade in tag_grades:
        if grade not in ("hit", "partial", "miss"):
            continue
        bucket = out.setdefault(
            verb, {"graded": 0, "hit": 0, "partial": 0, "miss": 0})
        bucket["graded"] += 1
        bucket[grade] += 1
        total["graded"] += 1
        total[grade] += 1
    for bucket in list(out.values()) + [total]:
        bucket["hit_rate"] = (
            round(bucket["hit"] / bucket["graded"], 3)
            if bucket["graded"] else None)
    out["all"] = total
    return out
