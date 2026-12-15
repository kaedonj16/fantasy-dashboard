"""Injury-vacancy prior adjustment (compute_vacancy_adjustments).

Opportunity opened by a returning teammate's absence is not earned
opportunity. These tests pin the mechanism's shape on synthetic rooms:

- a WR4 vaulted to WR1 by two returning stars is re-based toward his
  with-stars usage (targets, never snaps, are the role metric);
- a fill-in QB whose entire sample came while the starter (still on the
  target-season roster) was out builds NO starter baseline;
- a player whose predecessor LEFT (not on the target roster) is untouched:
  that vacancy is durable (the McBride/Ertz shape);
- a one-rung, short vacancy in a thin room moves the prior only slightly.
"""
import pytest

pytest.importorskip("pandas")

from data_building.breakout_engine.build_historical_scores import (
    compute_vacancy_adjustments,
)


def _weeks(pid, season, team, pos, per_week):
    """per_week: {week: (targets, carries, receptions, attempts, ppr)}"""
    return [
        {"pid": pid, "season": season, "team": team, "position": pos,
         "week": w, "targets": v[0], "carries": v[1], "receptions": v[2],
         "attempts": v[3], "ppr": v[4]}
        for w, v in sorted(per_week.items())
    ]


def _apps(season, pid, weeks):
    return {(season, pid, w) for w in weeks}


def test_wr4_vaulted_over_returning_stars_is_rebased():
    rows, apps = [], set()
    # Stars A (10 tgt/g) and B (6 tgt/g) active weeks 1-4, out weeks 5-13.
    for w in range(1, 14):
        if w <= 4:
            rows += _weeks("A", 2026, "TST", "WR", {w: (10, 0, 8, 0, 15.0)})
            rows += _weeks("B", 2026, "TST", "WR", {w: (6, 0, 4, 0, 9.0)})
            apps |= _apps(2026, "A", [w]) | _apps(2026, "B", [w])
        # Candidate: 2 tgt/g with both stars, 6 tgt/g without.
        rows += _weeks("C", 2026, "TST", "WR",
                       {w: (2, 0, 1, 0, 3.0) if w <= 4 else (6, 0, 4, 0, 9.0)})
        apps |= _apps(2026, "C", [w])
    out = compute_vacancy_adjustments(
        rows, apps, {"A": "TST", "B": "TST", "C": "TST"})
    adj = out[("C", 2026, "TST")]
    assert adj["exposure"] == pytest.approx(9 / 13, abs=0.01)
    # Raw is 4.77 tgt/g; adjusted blends toward the 2.0 with-stars rate.
    assert adj["adj_pg"]["targets"] == pytest.approx(2.85, abs=0.05)
    assert adj["adj_pg"]["targets"] < 4.0


def test_fill_in_qb_builds_no_starter_baseline():
    rows, apps = [], set()
    for w in range(1, 15):
        if w <= 9:
            rows += _weeks("S", 2026, "TST", "QB", {w: (0, 2, 0, 30, 18.0)})
            apps |= _apps(2026, "S", [w])
        else:
            rows += _weeks("Q", 2026, "TST", "QB", {w: (0, 3, 0, 35, 12.0)})
            apps |= _apps(2026, "Q", [w])
    out = compute_vacancy_adjustments(rows, apps, {"S": "TST", "Q": "TST"})
    adj = out[("Q", 2026, "TST")]
    assert adj["exposure"] == pytest.approx(1.0)
    assert adj["adj_pg"]["attempts"] == pytest.approx(0.0)
    assert adj["adj_pg"]["ppr"] == pytest.approx(0.0)


def test_departed_predecessor_leaves_prior_untouched():
    rows, apps = [], set()
    # Star ahead active weeks 1-9, gone weeks 10-17, and NOT on the
    # target-season roster: the vacancy is durable, no discount.
    for w in range(1, 18):
        if w <= 9:
            rows += _weeks("E", 2026, "TST", "TE", {w: (7, 0, 5, 0, 11.0)})
            apps |= _apps(2026, "E", [w])
        rows += _weeks("M", 2026, "TST", "TE",
                       {w: (1, 0, 1, 0, 1.5) if w <= 9 else (7, 0, 5, 0, 11.0)})
        apps |= _apps(2026, "M", [w])
    out = compute_vacancy_adjustments(rows, apps, {"M": "TST"})
    assert ("M", 2026, "TST") not in out


def test_thin_room_one_rung_vacancy_discounts_lightly():
    rows, apps = [], set()
    # WR room: A1 8 tgt/g all year; A2 5 tgt/g out weeks 5-10, returns.
    for w in range(1, 18):
        rows += _weeks("A1", 2026, "TST", "WR", {w: (8, 0, 6, 0, 12.0)})
        apps |= _apps(2026, "A1", [w])
        if w < 5 or w > 10:
            rows += _weeks("A2", 2026, "TST", "WR", {w: (5, 0, 3, 0, 7.0)})
            apps |= _apps(2026, "A2", [w])
        rows += _weeks("C", 2026, "TST", "WR",
                       {w: (3, 0, 2, 0, 4.0) if (w < 5 or w > 10)
                        else (5, 0, 3, 0, 7.0)})
        apps |= _apps(2026, "C", [w])
    out = compute_vacancy_adjustments(
        rows, apps, {"A1": "TST", "A2": "TST", "C": "TST"})
    adj = out[("C", 2026, "TST")]
    # Exposure: 6 of 17 weeks missing 5/13 of the ahead rate.
    assert adj["exposure"] == pytest.approx(6 * (5 / 13) / 17, abs=0.01)
    raw = (11 * 3 + 6 * 5) / 17
    assert raw - 0.35 < adj["adj_pg"]["targets"] < raw
