"""Market blend: the draft-capital layer over the talent grade.

Since model 3.22 (Kaedon, 2026-12-03: a deliberate reversal of the
3.7 capital-free doctrine, taken with the gate and distribution
evidence in front of him) the published grade is

    blended = (1 - w_pos) * talent_grade + w_pos * capital_score(pick)

capital_score is the existing position pick curve
(mock_draft_consensus.pick_to_draft_capital_score), the same curve
the grade priced through v3.6. talent_grade is score_prospect's
output, unchanged: the blend is a post-blend over the finished
talent grade, applied in pipeline._score_prospects via
apply_market. score_prospect itself never reads a pick.

The pick is an EXPECTED capital read for live classes: the weekly
pre-draft big-board snapshots (draft_board_snapshots.py) - PFN mock
ADP / average rank and the Stick to the Model board rank - combined
by geometric mean into one implied pick (market_pick), on reads no
older than 21 days. On the historical gate frame the board is
simulated from the actual pick (sigma draws), exactly as the prior
gate runs did.

Since model 3.24 (Kaedon, 2026-12-04: "add it for the retroactive
grading") a class whose draft is complete prices REALIZED capital
instead: apply_realized_market blends the same form (same weights,
cap, and curve) off the player's ACTUAL pick, supplied by the
caller as an explicit pick map. It runs in the historical build
(scripts/build_reference_population.py, whose stored grades
previously carried no capital at all) and in the live pipeline
once the consensus map carries actual picks, where it supersedes
the board read. A scored player absent from the pick map was not
drafted and prices at pick 262 - the same no-read rule the board
path applies. The kill switch disables both forms.

History: built in 3.18 and HELD OFF (the blend applied only with
PROSPECT_MARKET_BLEND=1, and render.yaml did not set it). 3.22
flips the default: the blend is ON unless PROSPECT_MARKET_BLEND is
explicitly set to an off value (0/false/no/off), which remains the
switch for gate control runs and as a kill switch. render.yaml
sets PROSPECT_MARKET_BLEND=1 on the services that grade.

A prospect none of the deep boards lists is priced as below the
board (pick 262) when at least one deep board is fresh, so absence
never beats a low rank; with no fresh deep board, no read means the
talent grade stands. The market moves any grade by at most
MARKET_MAX_SHIFT points. Unmatched prospects graded 70+ are listed
in the run summary so a name mismatch gets noticed instead of
quietly costing a player his points. Every score row still gets
the market fields (talent_score, market_pick, market_sources,
projected_draft_capital_score) for display.

Since model 3.29 (Kaedon, 2026-12-17: "make it use the mocks and
grade based on that") a live pre-draft class prices FIRST off the
entry-backed mock consensus: a player with a consensus pick built
from real mock entries (rookie_mock_draft_consensus,
num_mocks_used > 0) is priced at that pick, and the board geomean
above is the read only for players with no entry-backed pick.
Same curve, same weights, same cap either way — only the implied
pick's source changes. Seed-fallback picks (num_mocks_used = 0)
are never a market read and never price anyone. Draft-complete
classes are untouched: latest_consensus_picks returns nothing for
them and realized capital (apply_realized_market) owns the class.

Changing the weights is a grading change: bump
prospect_model.MODEL_VERSION in the same commit.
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
#
# QB is .30 (the sigma 1.0 fit), not the sigma .70 fit of .55: the QB
# holdout was NOISE at every sigma, even with the real pick (n=48), so
# the position with the weakest evidence does not get the largest
# weight.
MARKET_WEIGHTS: Dict[str, float] = {"QB": 0.30, "RB": 0.20, "WR": 0.30,
                                    "TE": 0.25}

# The market moves a grade by at most this many points either way. The
# pick curve floors at 2 past pick 220, so uncapped a WR graded 85 at
# board rank 150 fell to 63 and a QB to 44 on one weak November read.
MARKET_MAX_SHIFT = 10.0

# A prospect none of the class's deep boards lists is priced as below
# the board, so being absent never beats being ranked low. The deep
# boards are Stick to the Model (734 deep) and DraftTek (~650 deep):
# below-board pricing keys on absence from ALL of them, so one site's
# omission is no longer enough to price a player at 262 -- but a
# player listed by either one is covered. Only when at least one deep
# board has a fresh snapshot for the class (latest_market drops stale
# rows, so presence in the market dict IS freshness); otherwise
# absence means "no market read" and the talent grade stands.
DEEP_BOARD_SOURCES = ("sticktothemodel", "drafttek")
DEEP_BOARD_SOURCE = DEEP_BOARD_SOURCES[0]
BELOW_BOARD_PICK = 262.0


# 3.22: the blend is ON by default. Only an explicit off value
# disables it (gate control runs, kill switch).
_BLEND_OFF_VALUES = ("0", "false", "no", "off")


def blend_enabled() -> bool:
    v = (os.environ.get(MARKET_BLEND_ENV) or "").strip().lower()
    return v not in _BLEND_OFF_VALUES


def capital_score(pick: float, position: str) -> float:
    from .mock_draft_consensus import pick_to_draft_capital_score
    return float(pick_to_draft_capital_score(max(1, int(round(pick))),
                                             position))


def cap_shift(talent: float, blended: float,
              max_shift: Optional[float] = MARKET_MAX_SHIFT) -> float:
    if max_shift is None:
        return blended
    return max(talent - max_shift, min(talent + max_shift, blended))


def blend(talent: float, pick: Optional[float], position: str,
          weight: Optional[float] = None,
          max_shift: Optional[float] = MARKET_MAX_SHIFT) -> float:
    w = MARKET_WEIGHTS.get(position, 0.0) if weight is None else weight
    if pick is None or not w:
        return talent
    raw = (1 - w) * talent + w * capital_score(pick, position)
    return round(cap_shift(talent, raw, max_shift), 2)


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


def latest_consensus_picks(draft_year: int) -> Dict[str, float]:
    """{player_id: projected_pick} from the entry-backed mock
    consensus for a live pre-draft class (model 3.29).

    Only rows built from real mock entries count
    (num_mocks_used > 0): a seed-fallback row is not a market read
    and is never returned. A draft-complete class returns {} —
    realized capital owns those classes (the same signals
    pipeline.is_draft_complete checks: a recorded draft date has
    passed, the class carries draft_confirmed rows, or the calendar
    is past the class's draft window). Fail-soft: any database
    problem returns {} and the board read proceeds alone.
    """
    from datetime import date
    try:
        if date.today() > date(int(draft_year), 4, 28):
            return {}
        from dashboard_services.db import get_conn
        out: Dict[str, float] = {}
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM rookie_prospects "
                    "WHERE draft_class_year = %s AND draft_confirmed "
                    "LIMIT 1",
                    (int(draft_year),))
                if cur.fetchone():
                    return {}
                cur.execute(
                    """
                    SELECT player_id, projected_pick
                    FROM rookie_mock_draft_consensus
                    WHERE draft_class_year = %s
                      AND num_mocks_used > 0
                      AND projected_pick IS NOT NULL
                    """,
                    (int(draft_year),))
                rows = cur.fetchall()
        for r in rows:
            pid = r["player_id"] if isinstance(r, dict) else r[0]
            pick = r["projected_pick"] if isinstance(r, dict) else r[1]
            try:
                out[pid] = float(pick)
            except (TypeError, ValueError):
                continue
        return out
    except Exception:
        return {}


def apply_market(scores: List[Dict[str, Any]],
                 prospects: List[Dict[str, Any]],
                 draft_year: Optional[int],
                 load_market: Optional[Callable[[int], Dict]] = None,
                 load_consensus: Optional[Callable[[int], Dict]] = None
                 ) -> Dict[str, Any]:
    """Attach market fields to each score row; blend unless disabled.

    Fail-soft: a missing table or database error leaves every score as
    it was (talent grade) and reports it.
    """
    summary = {"matched": 0, "blended": 0, "below_board": 0,
               "consensus": 0,
               "unmatched_high": [], "enabled": blend_enabled(),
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
    # Model 3.29: the entry-backed consensus read sits alongside the
    # board read. Fail-soft separately: a consensus problem must
    # never take the board read down with it.
    try:
        if load_consensus is None:
            load_consensus = latest_consensus_picks
        consensus = load_consensus(int(draft_year)) or {}
    except Exception:
        consensus = {}

    by_id = {p.get("player_id"): p for p in prospects}
    index = _MarketIndex(market)
    deep_fresh = any(src in v for v in market.values()
                     for src in DEEP_BOARD_SOURCES)
    on = summary["enabled"]
    for s in scores:
        p = by_id.get(s.get("player_id")) or {}
        pos = (p.get("position") or "").upper()
        talent = s.get("talent_score", s.get("prospect_score"))
        s["talent_score"] = talent
        if pos not in MARKET_WEIGHTS:
            continue
        s["market_realized"] = False
        # Consensus first (3.29): an entry-backed consensus pick IS
        # the implied pick when one exists — including for a player
        # no board lists, who must not fall to the below-board price
        # while real mocks project him. The board read is the
        # fallback for everyone else, unchanged.
        cpick = consensus.get(s.get("player_id"))
        if cpick:
            mp = {"pick": round(float(cpick), 1),
                  "sources": {"mock_consensus": float(cpick)}}
            summary["matched"] += 1
            summary["consensus"] += 1
        else:
            mp = market_pick(index.lookup(p))
            if mp is None and deep_fresh:
                mp = {"pick": BELOW_BOARD_PICK,
                      "sources": {"below_board": BELOW_BOARD_PICK}}
                summary["below_board"] += 1
                if talent is not None and float(talent) >= 70:
                    summary["unmatched_high"].append(
                        f"{p.get('name')} ({pos}, {p.get('school')}) "
                        f"{float(talent):.1f}")
            elif mp is not None:
                summary["matched"] += 1
        if mp is None:
            continue
        s["market_pick"] = mp["pick"]
        s["market_sources"] = mp["sources"]
        s["projected_draft_capital_score"] = capital_score(mp["pick"], pos)
        if on and MARKET_WEIGHTS.get(pos) and talent is not None:
            s["prospect_score"] = blend(float(talent), mp["pick"], pos)
            s["capital_delta"] = round(s["prospect_score"] - float(talent), 2)
            summary["blended"] += 1
    return summary


def apply_realized_market(scores: List[Dict[str, Any]],
                          prospects: List[Dict[str, Any]],
                          pick_map: Dict[str, Any]) -> Dict[str, Any]:
    """Attach realized-capital fields to each score row; blend unless
    disabled (model 3.24).

    pick_map maps player_id -> the player's ACTUAL draft pick, from
    the caller's draft record (the historical build's draft-class
    loader, or the live consensus map's actual-pick overlay). The
    caller only invokes this for a class whose draft is complete,
    so EVERY scored skill player is priced: a player absent from
    the map (or mapped to None) was not drafted and prices at
    BELOW_BOARD_PICK, exactly the board path's no-read rule.

    Same form and same display fields as apply_market
    (talent_score, market_pick, market_sources,
    projected_draft_capital_score, capital_delta), with
    market_sources {"actual": pick} for drafted players and
    {"below_board": 262.0} for the undrafted, so storage and the
    modal treat both capital forms identically. The blend always
    recomputes from talent_score, never from an already-blended
    prospect_score, so superseding a board blend is exact and no
    grade is blended twice. With the kill switch off the fields
    are still attached and the talent grade stands.
    """
    summary = {"matched": 0, "blended": 0, "below_board": 0,
               "unmatched_high": [], "enabled": blend_enabled(),
               "error": None, "realized": True}
    if not scores:
        return summary
    by_id = {p.get("player_id"): p for p in prospects}
    on = summary["enabled"]
    for s in scores:
        p = by_id.get(s.get("player_id")) or {}
        pos = (p.get("position") or s.get("position") or "").upper()
        talent = s.get("talent_score", s.get("prospect_score"))
        s["talent_score"] = talent
        if pos not in MARKET_WEIGHTS:
            continue
        s["market_realized"] = True
        raw_pick = pick_map.get(s.get("player_id"))
        try:
            pick = float(raw_pick) if raw_pick else None
        except (TypeError, ValueError):
            pick = None
        if pick is None:
            pick = BELOW_BOARD_PICK
            sources = {"below_board": BELOW_BOARD_PICK}
            summary["below_board"] += 1
        else:
            sources = {"actual": pick}
            summary["matched"] += 1
        s["market_pick"] = pick
        s["market_sources"] = sources
        s["projected_draft_capital_score"] = capital_score(pick, pos)
        if on and MARKET_WEIGHTS.get(pos) and talent is not None:
            s["prospect_score"] = blend(float(talent), pick, pos)
            s["capital_delta"] = round(s["prospect_score"]
                                        - float(talent), 2)
            summary["blended"] += 1
    return summary


class _MarketIndex:
    """Name lookup over the latest board rows, hardened to the
    December matcher standard (2026-12-04):

    1. match_key exact - the canonical normalize_name key (accents
       folded, punctuation unified, suffixes dropped) computed from
       the raw names on BOTH sides. The stored player_key deletes
       accented letters outright, so it cannot be the only key.
    2. legacy player_key exact - the stored key, for any name form
       the canonical key folds differently.
    3. loose - last name + school + position (catches "Nick" vs
       "Nicholas", "CJ" vs "Chris"), the school compared with the
       alias-aware school_key; an ambiguous loose key never matches,
       and last name alone never matches.

    Every exact candidate passes the namesake guard (_verify): a
    bare-name match is refused when the schools conflict AND the
    positions conflict - the namesake signature. A school conflict
    alone (a transfer, one side's stale school) does not refuse a
    single candidate, and placeholder board schools ("NA",
    "Transfer") count as unknown, never as conflicts. When several
    identities share a key, only a school-corroborated one may win;
    uncorroborated ambiguity is no match."""

    def __init__(self, market: Dict[str, Dict]):
        from .draft_board_snapshots import (UNASSIGNED_POSITIONS,
                                            match_key, player_key,
                                            school_key)
        from .ingestion import normalize_name
        self.exact = market
        self._pk = player_key
        self._mk = match_key
        self._sk = school_key
        self._norm = normalize_name
        self._unassigned = set(UNASSIGNED_POSITIONS)
        self.by_match: Dict[str, List[Dict]] = {}
        self.loose: Dict[tuple, List[Dict]] = {}
        for by_src in market.values():
            seen_mk, seen_loose = set(), set()
            for row in by_src.values():
                mk = match_key(row.get("player_name") or "")
                if mk and mk not in seen_mk:
                    seen_mk.add(mk)
                    self.by_match.setdefault(mk, []).append(by_src)
                for k in self._loose_keys(row.get("player_name"),
                                          row.get("school"),
                                          row.get("position")):
                    if k not in seen_loose:
                        seen_loose.add(k)
                        self.loose.setdefault(k, []).append(by_src)

    def _last_forms(self, name) -> List[str]:
        """Last-name forms for the loose key: the canonical last
        token, plus the hyphen-joined form ("Wyche-El" keys as both
        "el" and "wycheel"), so a board that squashes a hyphenated
        surname still meets a prospect that splits it."""
        parts = self._norm(name or "").split()
        if not parts:
            return []
        forms = {parts[-1]}
        raw_last = (name or "").strip().split()
        if raw_last:
            joined = self._norm(raw_last[-1]).replace(" ", "")
            if joined:
                forms.add(joined)
        return sorted(forms)

    def _loose_keys(self, name, school, pos):
        """(last name, school_key, position) keys for rows that can
        corroborate: known school and an assigned position."""
        sk = self._sk(school)
        p = (pos or "").upper()
        if not sk or not p or p in self._unassigned:
            return []
        return [(last, sk, p) for last in self._last_forms(name)]

    def _row_facts(self, by_src):
        schools, poss = set(), set()
        for r in by_src.values():
            sk = self._sk(r.get("school"))
            if sk:
                schools.add(sk)
            p = (r.get("position") or "").upper()
            if p and p not in self._unassigned:
                poss.add(p)
        return schools, poss

    def _corroborated(self, prospect, by_src) -> bool:
        psk = self._sk(prospect.get("school"))
        if not psk:
            return False
        schools, _ = self._row_facts(by_src)
        return psk in schools

    def _verify(self, prospect, by_src) -> bool:
        """The namesake guard: refuse only on the double
        contradiction (school conflicts AND position conflicts)."""
        psk = self._sk(prospect.get("school"))
        ppos = (prospect.get("position") or "").upper()
        schools, poss = self._row_facts(by_src)
        if psk and psk in schools:
            return True
        school_contra = bool(psk and schools and psk not in schools)
        pos_contra = bool(ppos and poss and ppos not in poss)
        return not (school_contra and pos_contra)

    def lookup(self, prospect: Dict[str, Any]) -> Dict[str, Dict]:
        name = prospect.get("name") or ""
        # 1. Canonical exact, guard-verified.
        cands = self.by_match.get(self._mk(name)) or []
        corr = [e for e in cands if self._corroborated(prospect, e)]
        if len(corr) == 1:
            return corr[0]
        if not corr:
            ok = [e for e in cands if self._verify(prospect, e)]
            if len(ok) == 1:
                return ok[0]
        # 2. Legacy stored-key exact, guard-verified.
        hit = self.exact.get(self._pk(name))
        if hit is not None and self._verify(prospect, hit):
            return hit
        # 3. Loose: last name + school + position, unique only.
        psk = self._sk(prospect.get("school"))
        if psk:
            ppos = (prospect.get("position") or "").upper()
            for last in self._last_forms(name):
                hits = self.loose.get((last, psk, ppos))
                if hits and len(hits) == 1:  # ambiguous loose: no match
                    return hits[0]
        return {}
