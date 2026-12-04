"""Verified recruiting matcher (the December standard), model 3.25.

Replaces the bare exact-name join that upsert_prospect_recruiting
used through 3.24. That join was weaker than the standard the
December attach had already established: it never checked schools
(namesake exposure in one direction) and it missed every name form
the exact key missed (Nicholas Singleton, recruited as "Nick
Singleton", had no row). Worse, the pipeline's Stage 2b only ever
ran for the active class and skipped whenever ANY row existed, so
the 2026 class - built before the current Stage 2b existed and
never re-targeted after the September rollover - was graded with
the recruiting leg dark for all 189 prospects. This module is the
matcher half of the systemic fix (pipeline.py carries the
coverage half).

Identity standard: exact name key plus corroboration, never a
guess. The branches, in order:

  strict (the December verify(), pool = recruit years
  draft-5..draft-3):
    school            a candidate's committed school alias-matches
                      the prospect's stored school;
    single_candidate  exactly one candidate in the pool and it does
                      not carry two contradictions (a present-but-
                      different committed school AND an incompatible
                      recruit position = likely namesake);
    same_school_multi multiple listings committed to one school
                      (reclass / double-list of one person), none
                      contradicting the stored school.
  window+school / window:single: an exact-key row in the widened
  window (draft-7..draft-3 - COVID-era seniors signed earlier)
  whose committed school matches the stored school or ANY season
  team, or the only row under that key in the whole fetched pool.
  school-season / pos-change: a strict-pool candidate verify()
  rejected (ambiguous or namesake-flagged) whose committed school
  matches a SEASON team rather than the stored school field -
  transfers verify() never saw; when the recruit position also
  differs, the match is a position change (Eli Stowers, recruited
  as a QB, stored as a TE) and is labelled as such.
  alias: a first-name alias family (Nick -> Nicholas stem rule)
  with school corroboration and a compatible position.
  squash+school: the punctuation-squash key (Al-Jay Henderson vs
  "Aljay Henderson") with school corroboration and a compatible
  position.

Everything else stays dark, honestly: JUCO routes and unrated
FCS/D2 players have no CFBD high-school row under any tested form
(38 of the 2026 class). On the 2026 class this matcher verifies
148 of 189 prospects (149 counting the squash branch), against
105 for the strict pool alone and 0 for the old production path.
Lab: prospect-runs/rb_stack_hardening_2026-12-04.log (item 3).
"""
from __future__ import annotations

import html
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from .ingestion import normalize_name


def name_key(name: Optional[str]) -> str:
    """Pipeline normalize_name plus accent folding (the December
    name-form repair, applied to both sides of the join)."""
    k = normalize_name(name or "")
    k = unicodedata.normalize("NFKD", k)
    return "".join(c for c in k if not unicodedata.combining(c))


def squash_key(name: Optional[str]) -> str:
    """The name key with every non-alphanumeric removed: the
    punctuation variants normalize_name spaces out ("al jay
    henderson") collapse onto the joined form ("aljay henderson")
    and vice versa."""
    return re.sub(r"[^a-z0-9]", "", name_key(name))


_SCHOOL_ALIASES = {
    "louisiana state": "lsu", "southern california": "usc",
    "mississippi": "ole miss", "texas christian": "tcu",
    "alabama birmingham": "uab", "miami fl": "miami",
    "north carolina state": "nc state", "central florida": "ucf",
    "brigham young": "byu", "southern methodist": "smu",
    "nevada las vegas": "unlv", "texas el paso": "utep",
    "texas san antonio": "utsa", "louisiana lafayette": "louisiana",
    "middle tennessee state": "middle tennessee",
    "florida international": "fiu", "massachusetts": "umass",
    "connecticut": "uconn", "pittsburgh": "pitt",
    "southern mississippi": "southern miss",
    "ul monroe": "louisiana monroe",
    "miami oh": "miami ohio",
}


def school_key(s: Optional[str]) -> str:
    if not s:
        return ""
    k = html.unescape(str(s)).lower()
    k = unicodedata.normalize("NFKD", k)
    k = "".join(c for c in k if not unicodedata.combining(c))
    k = re.sub(r"[^a-z0-9]+", " ", k).strip()
    k = re.sub(r"\s+", " ", k)
    return _SCHOOL_ALIASES.get(k, k)


_POS_GROUPS = {
    "QB": {"PRO", "DUAL", "QB"},
    "RB": {"RB", "APB", "FB"},
    "WR": {"WR"},
    "TE": {"TE"},
}


def pos_ok(prospect_pos: Optional[str], recruit_pos: Optional[str]) -> bool:
    if recruit_pos == "ATH":
        return True
    grp = _POS_GROUPS.get((prospect_pos or "").upper())
    if grp is None:
        return False
    return recruit_pos in grp


def national_rank(row: Dict[str, Any]) -> Optional[Any]:
    """The December national-rank hygiene: alt-vintage rows
    (cfbd_id >= 200000) carry a non-national ranking and lose it,
    and a #1 rank without a near-perfect rating is not a national
    #1."""
    rk = row.get("ranking")
    if rk is None:
        return None
    try:
        if int(row.get("cfbd_id") or 0) >= 200000:
            return None
    except (TypeError, ValueError):
        pass
    if rk == 1 and (row.get("rating") is None or row["rating"] < 0.999):
        return None
    return rk


def _map_recruit(r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    name = (r.get("name") or "").strip()
    if not name:
        return None
    return {
        "name": name,
        "key": name_key(name),
        "squash": squash_key(name),
        "position": (r.get("position") or "").strip().upper(),
        "stars": r.get("stars"),
        "rating": r.get("rating"),
        "ranking": r.get("ranking"),
        "committed_to": r.get("committed_to"),
        "committed_school": r.get("committed_school"),
        "recruit_year": r.get("recruit_year"),
        "cfbd_id": str(r.get("cfbd_id") or ""),
        "_position_rank": None,
    }


def _best(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return max(rows, key=lambda r: (r.get("rating") is not None,
                                    r.get("rating") or 0))


class RecruitingMatcher:
    """The hardened matcher over one fetched recruit pool.

    recruits: rows in fetch_cfbd_recruiting's shape. draft_year:
    the class being attached - the strict pool is recruit years
    draft-5..draft-3, the corroborated window draft-7..draft-3.
    """

    def __init__(self, recruits: List[Dict[str, Any]], draft_year: int):
        self.draft_year = int(draft_year)
        self.rows: List[Dict[str, Any]] = []
        for r in recruits:
            m = _map_recruit(r)
            if m is not None:
                self.rows.append(m)
        # Position ranks within (recruit_year, position) cohorts
        # over the fetched pool - the upsert's stored column.
        by_cohort: Dict[tuple, List[Dict[str, Any]]] = {}
        for r in self.rows:
            by_cohort.setdefault((r["recruit_year"], r["position"]),
                                 []).append(r)
        for cohort in by_cohort.values():
            cohort.sort(key=lambda r: (r.get("rating") is None,
                                       -(r.get("rating") or 0)))
            for i, r in enumerate(cohort, start=1):
                r["_position_rank"] = i
        dy = self.draft_year
        self.pool = [r for r in self.rows
                     if r["recruit_year"] in (dy - 5, dy - 4, dy - 3)]
        self._pool_by_key: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.pool:
            self._pool_by_key.setdefault(r["key"], []).append(r)
        self._all_by_key: Dict[str, List[Dict[str, Any]]] = {}
        self._all_by_squash: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.rows:
            self._all_by_key.setdefault(r["key"], []).append(r)
            self._all_by_squash.setdefault(r["squash"], []).append(r)

    # ── strict December verify(), on the pool ───────────────────
    def _verify(self, prospect: Dict[str, Any]):
        """Returns (row, how, candidates); row is None when the
        strict standard cannot verify the identity."""
        key = name_key(prospect.get("name"))
        cands = self._pool_by_key.get(key, [])
        if not cands:
            return None, "unmatched", []
        sk = school_key(prospect.get("school"))
        if sk:
            hits = [r for r in cands
                    if r["committed_to"]
                    and school_key(r["committed_to"]) == sk]
            if hits:
                return _best(hits), "school", cands
        if len(cands) == 1:
            c = cands[0]
            school_contra = bool(
                c["committed_to"] and sk
                and school_key(c["committed_to"]) != sk)
            pos_contra = not pos_ok(prospect.get("position"),
                                    c["position"])
            if school_contra and pos_contra:
                return None, "likely_namesake", cands
            return c, "single_candidate", cands
        committed_set = {school_key(r["committed_to"])
                         for r in cands if r["committed_to"]}
        if len(committed_set) <= 1:
            return _best(cands), "same_school_multi", cands
        return None, "ambiguous", cands

    def _season_school_keys(self, prospect: Dict[str, Any]) -> set:
        ks = {school_key(prospect.get("school"))}
        for s in prospect.get("seasons") or []:
            if s.get("team"):
                ks.add(school_key(s["team"]))
        return {k for k in ks if k}

    def _in_window(self, r: Dict[str, Any]) -> bool:
        yr = r["recruit_year"]
        return yr is not None and self.draft_year - 7 <= yr <= self.draft_year - 3

    def _school_corroborated(self, r: Dict[str, Any], sks: set) -> bool:
        return bool(r["committed_to"]
                    and school_key(r["committed_to"]) in sks)

    def match(self, prospect: Dict[str, Any]
              ) -> Tuple[Optional[Dict[str, Any]], str]:
        """(row, how) for a verified identity, else (None, reason).

        The row carries the December recruiting_dict fields plus
        the cohort _position_rank the upsert stores."""
        row, how, cands = self._verify(prospect)
        if row is not None:
            return row, f"strict:{how}"
        key = name_key(prospect.get("name"))
        sks = self._season_school_keys(prospect)
        # Widened window: exact key, recruit years draft-7..-3.
        for r in self._all_by_key.get(key, []):
            if not self._in_window(r):
                continue
            if self._school_corroborated(r, sks):
                return r, "window+school"
            if len(self._all_by_key[key]) == 1:
                return r, "window:single"
        # Season-team corroboration among the strict candidates
        # (transfers), including the position-change shape.
        for r in cands:
            if self._school_corroborated(r, sks):
                if pos_ok(prospect.get("position"), r["position"]):
                    return r, "school-season"
                return r, "pos-change"
        # Alias families: first-name variants (Nick -> Nicholas)
        # with school corroboration and a compatible position.
        parts = key.split()
        if len(parts) >= 2:
            first, last = parts[0], parts[-1]

            def _stem(w: str) -> str:
                return w[:4].rstrip("aeiou") or w[:3]

            for r in self.pool:
                rp = r["key"].split()
                if len(rp) < 2 or rp[-1] != last:
                    continue
                f2 = rp[0]
                close = (f2[:3] == first[:3]
                         and (_stem(f2) == _stem(first)
                              or sum(1 for a, b in zip(f2, first)
                                     if a != b) <= 1))
                if not close:
                    continue
                if self._school_corroborated(r, sks) and pos_ok(
                        prospect.get("position"), r["position"]):
                    return r, "alias"
        # Punctuation-squash key, school-corroborated.
        sq = squash_key(prospect.get("name"))
        for r in self._all_by_squash.get(sq, []):
            if r["key"] == key or not self._in_window(r):
                continue
            if self._school_corroborated(r, sks) and pos_ok(
                    prospect.get("position"), r["position"]):
                return r, "squash+school"
        return None, "dark"


def recruiting_dict(row: Dict[str, Any]) -> Dict[str, Any]:
    """The stored/payload shape for a matched row (December form)."""
    return {
        "stars": row.get("stars"),
        "composite_rating": row.get("rating"),
        "national_rank": national_rank(row),
        "position_rank": row.get("_position_rank"),
        "recruit_class_year": row.get("recruit_year"),
        "committed_school": row.get("committed_school")
        or row.get("committed_to"),
    }
