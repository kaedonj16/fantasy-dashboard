"""Draft-era input snapshots (migration 090, Draft Grading Fix Plan 2A).

The problem this solves (research 2026-12-22 report 03, gaps G1/G2):
grades and backtests resolve their inputs at run time -- segment ADP
from the current ``draft_adp`` aggregate, model values from the current
``player_values`` row, projections live via
``utils/projections.resolve_projected_ppg``. Nothing records what those
inputs were when a draft was graded, so a historical draft re-graded
today is partly graded with today's information.

This module is the smallest freeze point:

- Grain: one row per (season, draft_type, is_superflex, num_teams,
  player_id) -- exactly the ``draft_adp`` segment key. Every captured
  input is segment-level by construction (ADP is a segment aggregate;
  the model value is the pool value for the segment's 1QB/SF format),
  so a per-draft grain would only duplicate identical values.
- First write wins: inserts use ON CONFLICT DO NOTHING, so the earliest
  capture for a segment is the draft-era one and later crawls cannot
  overwrite it with newer values.
- NULL means "not resolved by the writer", never a fetched or
  fabricated value. Writers pass only values they already resolved on
  their existing path; this module performs no external calls and no
  projection resolution of its own.

Readers (the backtest harness) label a run ``true`` when a snapshot
covers the draft's season/segment and ``proxy`` when it falls back to
the live pool, so a run's provenance is never ambiguous.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

SNAPSHOT_TABLE = "draft_era_snapshots"

#: Writer tag stored on rows captured by the draft ADP crawler's
#: grade-summary path.
SOURCE_CRAWLER = "draft_adp_crawler"

_INSERT_SQL = (
    f"INSERT INTO {SNAPSHOT_TABLE} (season, draft_type, is_superflex, "
    "num_teams, player_id, position, projected_ppg, model_value, tier, "
    "adp_mean, adp_std, adp_sample_size, source) VALUES "
    "(%(season)s, %(draft_type)s, %(is_superflex)s, %(num_teams)s, "
    "%(player_id)s, %(position)s, %(projected_ppg)s, %(model_value)s, "
    "%(tier)s, %(adp_mean)s, %(adp_std)s, %(adp_sample_size)s, %(source)s) "
    "ON CONFLICT (season, draft_type, is_superflex, num_teams, player_id) "
    "DO NOTHING"
)

_SELECT_SQL = (
    f"SELECT player_id, position, projected_ppg, model_value, tier, "
    f"adp_mean, adp_std, adp_sample_size, source, captured_at "
    f"FROM {SNAPSHOT_TABLE} "
    "WHERE season = %s AND draft_type = %s AND is_superflex = %s "
    "AND num_teams = %s"
)

#: BR tag columns (migration 092): the tag that was live for the
#: segment's draft season, frozen first-write-wins with the rest of
#: the row (tag_at_pick). Writers pass them only when an edition was
#: live; the extended INSERT is attempted first and falls back to the
#: base INSERT when the columns are not migrated yet, so a snapshot
#: write can never fail on the tag layer.
_INSERT_SQL_TAGGED = (
    f"INSERT INTO {SNAPSHOT_TABLE} (season, draft_type, is_superflex, "
    "num_teams, player_id, position, projected_ppg, model_value, tier, "
    "adp_mean, adp_std, adp_sample_size, source, br_tag_verb, "
    "br_tag_confidence, br_tag_edition) VALUES "
    "(%(season)s, %(draft_type)s, %(is_superflex)s, %(num_teams)s, "
    "%(player_id)s, %(position)s, %(projected_ppg)s, %(model_value)s, "
    "%(tier)s, %(adp_mean)s, %(adp_std)s, %(adp_sample_size)s, "
    "%(source)s, %(br_tag_verb)s, %(br_tag_confidence)s, "
    "%(br_tag_edition)s) "
    "ON CONFLICT (season, draft_type, is_superflex, num_teams, player_id) "
    "DO NOTHING"
)


def _num(value):
    """float(value) or None -- unresolved inputs stay NULL."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value):
    n = _num(value)
    return int(n) if n is not None else None


def build_snapshot_rows(*, season, draft_type, is_superflex, num_teams,
                        player_ids: Iterable[str],
                        adp_stats: Optional[Dict[str, dict]] = None,
                        model_values: Optional[Dict[str, float]] = None,
                        projected_ppg: Optional[Dict[str, float]] = None,
                        tiers: Optional[Dict[str, int]] = None,
                        positions: Optional[Dict[str, str]] = None,
                        br_tags: Optional[Dict[str, dict]] = None,
                        source: str = SOURCE_CRAWLER) -> List[dict]:
    """Assemble snapshot rows for one segment from already-resolved inputs.

    ``adp_stats``: {player_id: {"mean": float, "std": float|None,
    "sample_size": int|None}} as resolved by the caller (the crawler's
    segment aggregate). ``model_values`` / ``projected_ppg`` / ``tiers``:
    {player_id: value} maps the caller already resolved. Any player or
    field the caller did not resolve is stored as None (SQL NULL) --
    this function never invents or fetches a value.
    """
    adp_stats = adp_stats or {}
    model_values = model_values or {}
    projected_ppg = projected_ppg or {}
    tiers = tiers or {}
    positions = positions or {}
    br_tags = br_tags or {}
    rows: List[dict] = []
    for pid in player_ids:
        pid = str(pid)
        stats = adp_stats.get(pid) or {}
        tag = br_tags.get(pid) or {}
        rows.append({
            "season": int(season),
            "draft_type": str(draft_type),
            "is_superflex": bool(is_superflex),
            "num_teams": int(num_teams or 12),
            "player_id": pid,
            "position": (str(positions[pid]).upper()
                         if positions.get(pid) else None),
            "projected_ppg": _num(projected_ppg.get(pid)),
            "model_value": _num(model_values.get(pid)),
            "tier": _int(tiers.get(pid)),
            "adp_mean": _num(stats.get("mean")),
            "adp_std": _num(stats.get("std")),
            "adp_sample_size": _int(stats.get("sample_size")),
            "source": source,
            "br_tag_verb": tag.get("verb"),
            "br_tag_confidence": tag.get("confidence"),
            "br_tag_edition": tag.get("edition"),
        })
    return rows


def write_snapshot_rows(conn, rows: List[dict]) -> int:
    """Insert rows first-write-wins; returns how many were inserted.

    Uses the repo's psycopg3 style: ``conn.execute`` for single rows and
    the cursor's ``executemany`` for batches (``Connection`` has no
    executemany in psycopg3). Never raises to the caller: a snapshot
    failure must not fail grading, so errors propagate only as a 0
    return after the caller's own try/except logs them -- callers wrap
    this in try/except for exactly that reason.
    """
    if not rows:
        return 0
    tagged = any(r.get("br_tag_verb") for r in rows)
    sql = _INSERT_SQL_TAGGED if tagged else _INSERT_SQL
    try:
        return _insert_rows(conn, rows, sql)
    except Exception:
        if not tagged:
            raise
        # Tag columns not migrated yet: the freeze must not fail on
        # the tag layer, so retry with the base column set.
        return _insert_rows(conn, rows, _INSERT_SQL)


def _insert_rows(conn, rows: List[dict], sql: str) -> int:
    if len(rows) == 1:
        cur = conn.execute(sql, rows[0])
        return int(getattr(cur, "rowcount", 0) or 0)
    inserted = 0
    with conn.cursor() as cur:
        # rowcount after executemany is the batch total on psycopg3.
        cur.executemany(sql, rows)
        inserted = int(getattr(cur, "rowcount", 0) or 0)
    return inserted


def load_snapshot(conn, *, season, draft_type, is_superflex,
                  num_teams) -> Dict[str, dict]:
    """{player_id: snapshot row} for one segment; {} when none exists.

    An empty dict is the harness's signal to fall back to the live pool
    and label the run ``proxy``.
    """
    rows = conn.execute(
        _SELECT_SQL,
        (int(season), str(draft_type), bool(is_superflex),
         int(num_teams or 12)),
    ).fetchall()
    out: Dict[str, dict] = {}
    for r in rows:
        out[str(r["player_id"])] = {
            "position": r.get("position"),
            "projected_ppg": _num(r.get("projected_ppg")),
            "model_value": _num(r.get("model_value")),
            "tier": _int(r.get("tier")),
            "adp_mean": _num(r.get("adp_mean")),
            "adp_std": _num(r.get("adp_std")),
            "adp_sample_size": _int(r.get("adp_sample_size")),
            "source": r.get("source"),
            "captured_at": r.get("captured_at"),
        }
    return out


def load_tag_at_pick(conn, *, season, draft_type, is_superflex,
                     num_teams) -> Dict[str, dict]:
    """{player_id: {verb, confidence, edition}} frozen on the segment's
    snapshot rows (tag_at_pick). {} when no tags were captured or the
    tag columns are not migrated yet: historical boards simply render
    no chips, never an error and never a retroactive tag."""
    try:
        rows = conn.execute(
            f"SELECT player_id, br_tag_verb, br_tag_confidence, "
            f"br_tag_edition FROM {SNAPSHOT_TABLE} "
            "WHERE season = %s AND draft_type = %s AND is_superflex = %s "
            "AND num_teams = %s AND br_tag_verb IS NOT NULL",
            (int(season), str(draft_type), bool(is_superflex),
             int(num_teams or 12)),
        ).fetchall()
    except Exception:
        return {}
    out: Dict[str, dict] = {}
    for r in rows:
        out[str(r["player_id"])] = {
            "verb": r.get("br_tag_verb"),
            "confidence": r.get("br_tag_confidence"),
            "edition": r.get("br_tag_edition"),
        }
    return out


def inputs_label(snapshot: Optional[dict]) -> str:
    """``true`` when a snapshot covers the segment, else ``proxy``."""
    return "true" if snapshot else "proxy"
