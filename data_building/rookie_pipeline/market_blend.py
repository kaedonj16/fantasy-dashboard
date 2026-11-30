"""Market blend: an optional draft-market layer over the talent grade.

The grade has been capital-free since 3.7 (the site's own talent
rankings). The 2026-11-29 gate showed draft slot predicts NFL output
better than the grade at every position, so this layer lets a
pre-draft market read (the weekly big-board snapshots,
draft_board_snapshots.py) move the published grade:

    blended = (1 - w_pos) * talent_grade + w_pos * capital_score(pick)

capital_score is the existing position pick curve
(mock_draft_consensus.pick_to_draft_capital_score), the same curve
the grade priced through v3.6.

Switched on in 3.18: MARKET_WEIGHTS are the gate-fitted set below,
and the blend applies only when the env var PROSPECT_MARKET_BLEND=1
is set (render.yaml sets it on the services that grade). Unset it to
fall back to the pure talent grade without a code change.
Either way, every score row still gets the market fields (talent_score,
market_pick, market_sources, projected_draft_capital_score) for
display, and prospect_score is untouched.

Changing the weights is a grading change: bump
prospect_model.MODEL_VERSION in the same commit.

A prospect with no market read keeps his talent grade (no market,
nothing to blend). That is honest, but it means a player the boards
ignore is never pulled down for it.
"""

from __future__ import annotations

import math
import os
from typing import Any, Callable, Dict, List, Optional

MARKET_BLEND_ENV = "PROSPECT_MARKET_BLEND"

# Fitted by scripts/prospect_gate.py --market (frame 68bd16b32fe7,
# 2026-11-30), at sigma 0.70: the weakest simulated board that still
# cleared SHIP on the tuning split at every position. The holdout
# (2019, 2022) at that sigma was NOISE everywhere with positive point
# estimates (QB +.070, RB +.050, WR +.036, TE +.067). Chosen on purpose
# over the sigma 0.35 fit (RB .45 / WR .55 / TE .50, holdout SHIP)
# because nobody has measured how close a November board sits to the
# real draft: too small a weight leaves some gain on the table, too
# large a weight on a weak board pulls grades toward noise.
# Re-fit once the weekly snapshots have lived through a draft
# (gate.board_sigma measures a real board's sigma).
MARKET_WEIGHTS: Dict[str, float] = {"QB": 0.55, "RB": 0.20, "WR": 0.30,
                                    "TE": 0.25}


def blend_enabled() -> bool:
    return (os.environ.get(MARKET_BLEND_ENV) or "").strip().lower() in (
        "1", "true", "yes", "on")


def capital_score(pick: float, position: str) -> float:
    from .mock_draft_consensus import pick_to_draft_capital_score
    return float(pick_to_draft_capital_score(max(1, int(round(pick))),
                                             position))


def blend(talent: float, pick: Optional[float], position: str,
          weight: Optional[float] = None) -> float:
    w = MARKET_WEIGHTS.get(position, 0.0) if weight is None else weight
    if pick is None or not w:
        return talent
    return round((1 - w) * talent + w * capital_score(pick, position), 2)


def market_pick(by_source: Dict[str, Dict[str, Any]]) -> Optional[Dict]:
    """One implied pick from the latest snapshot rows of each source.

    Per source: PFN mock ADP, else PFN average rank, else the board
    rank. Sources combine by geometric mean (picks are log-scale: 10 vs
    20 is a bigger gap than 110 vs 120).
    """
    picks: Dict[str, float] = {}
    for src, row in by_source.items():
        v = row.get("mock_adp") or row.get("avg_rank") or row.get("board_rank")
        if v and float(v) > 0:
            picks[src] = float(v)
    if not picks:
        return None
    g = math.exp(sum(math.log(v) for v in picks.values()) / len(picks))
    return {"pick": round(g, 1), "sources": picks}


def apply_market(scores: List[Dict[str, Any]],
                 prospects: List[Dict[str, Any]],
                 draft_year: Optional[int],
                 load_market: Optional[Callable[[int], Dict]] = None
                 ) -> Dict[str, Any]:
    """Attach market fields to each score row; blend when enabled.

    Fail-soft: a missing table or database error leaves every score as
    it was (talent grade) and reports it.
    """
    from .draft_board_snapshots import player_key
    summary = {"matched": 0, "blended": 0, "enabled": blend_enabled(),
               "error": None}
    if not scores or not draft_year:
        return summary
    try:
        if load_market is None:
            from .draft_board_snapshots import latest_market
            load_market = latest_market
        market = load_market(int(draft_year)) or {}
    except Exception as e:  # no table yet, no DB, etc.
        summary["error"] = f"{type(e).__name__}: {e}"
        return summary

    by_id = {p.get("player_id"): p for p in prospects}
    on = summary["enabled"]
    for s in scores:
        p = by_id.get(s.get("player_id")) or {}
        pos = (p.get("position") or "").upper()
        talent = s.get("talent_score", s.get("prospect_score"))
        s["talent_score"] = talent
        mp = market_pick(market.get(player_key(p.get("name") or ""), {}))
        if mp is None or pos not in MARKET_WEIGHTS:
            continue
        summary["matched"] += 1
        s["market_pick"] = mp["pick"]
        s["market_sources"] = mp["sources"]
        s["projected_draft_capital_score"] = capital_score(mp["pick"], pos)
        if on and MARKET_WEIGHTS.get(pos) and talent is not None:
            s["prospect_score"] = blend(float(talent), mp["pick"], pos)
            s["capital_delta"] = round(s["prospect_score"] - float(talent), 2)
            summary["blended"] += 1
    return summary
