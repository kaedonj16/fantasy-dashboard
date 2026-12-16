"""Regression pin for the 2026-12-16 DB cleanup follow-up:

idx_player_value_history_date_sf_value had a cumulative production scan
count of 0 and was dropped by scripts/db_cleanup.py (PR #3707), but
data_building/player_value_history.py recreated it from its module init
DDL (CREATE INDEX IF NOT EXISTS), silently undoing the drop on any
service that imported the module. The init DDL must never create it
again. The other init indexes are used keepers and must stay.
"""
from __future__ import annotations

import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE = REPO_ROOT / "data_building" / "player_value_history.py"

DROPPED_INDEX = "idx_player_value_history_date_sf_value"

KEEPER_INDEXES = [
    "idx_player_value_history_player_date",
    "idx_player_value_history_date",
    "idx_player_value_history_date_value",
    "idx_player_value_history_player_position",
    "idx_player_value_history_source_date",
]


def _create_index_statements() -> list[str]:
    src = MODULE.read_text(encoding="utf-8")
    return re.findall(r"CREATE INDEX[^\"']*?\"", src, flags=re.DOTALL)


def test_init_ddl_does_not_create_dropped_sf_index():
    statements = _create_index_statements()
    assert statements, "expected the module init block to still create indexes"
    for stmt in statements:
        assert DROPPED_INDEX not in stmt


def test_init_ddl_keeps_used_indexes():
    statements = _create_index_statements()
    created = "\n".join(statements)
    for name in KEEPER_INDEXES:
        assert name in created, f"keeper index {name} missing from init DDL"
