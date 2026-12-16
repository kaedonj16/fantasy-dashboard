"""BR Fantasy's own contract table: reported signings only.

Compiled by hand from dated news reports of signings (each row carries
its source note). This is the site's own table, built for public
display; it is NOT scraped from Over The Cap or Spotrac, and the
OTC-derived nflverse contracts file used inside the backtest harness
stays internal and is never displayed.

Conventions (kept uniform so ranks mean the same thing on every card):
- total_m / apy_m are the deal's BASE value as reported (when reports
  split base vs maximum, the base governs; the maximum is noted).
- guaranteed_m is total guaranteed money as reported; where reporting
  distinguishes it, the fully-guaranteed-at-signing figure is noted.
- A field is null when the reports did not state it. Nothing is
  estimated and nothing is carried over from another database.

Rows come in two kinds: "feed" rows are the 2026 cycle deals the
tracker covers; "market" rows are the top veteran deals at each
position as reported entering the 2026 offseason, present so a feed
deal's pay rank has an honest universe to rank against. Ranks are
computed over this table only, and the page says so.

Pay-rank label: "#N highest-paid POS" on the governing rank. APY rank
is primary; guarantee rank governs on a material conflict (ranks 10 or
more apart, adapting the Section 6c rule from the backtest's contract
library). A label is only produced when the table's universe at the
position is deep enough to support it (at least three more ranked
deals than the rank itself) and the rank is 12 or better; otherwise
the card shows the deal terms without a rank label.
"""
from __future__ import annotations

import json
import os
import re

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "contracts.json")

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def _norm_name(name):
    """Match key tolerant of suffixes and punctuation: the engine's
    display name for the same player may drop a 'III' or 'Jr.'."""
    tokens = [t for t in re.split(r"[^a-z0-9]+", (name or "").lower()) if t]
    while tokens and tokens[-1] in _SUFFIXES:
        tokens.pop()
    return " ".join(tokens)

_LABEL_MIN_UNIVERSE_PAD = 3
_LABEL_MAX_RANK = 12
_GUARANTEE_MIN_ROWS = 5
_CONFLICT_RANK_GAP = 10


def load_contracts():
    with open(_PATH) as f:
        return json.load(f)["deals"]


def _rank(rows, key, value):
    """Competition rank: 1 + the number of rows strictly above `value`."""
    if value is None:
        return None
    return 1 + sum(1 for r in rows if r.get(key) is not None and r[key] > value)


def pay_ranks(row, deals=None):
    """(apy_rank, guarantee_rank, governing_rank, governing_metric)."""
    deals = load_contracts() if deals is None else deals
    peers = [d for d in deals if d["pos"] == row["pos"] and d.get("apy_m") is not None]
    apy_rank = _rank(peers, "apy_m", row.get("apy_m"))
    gua_rows = [d for d in peers if d.get("guaranteed_m") is not None]
    gua_rank = None
    if len(gua_rows) >= _GUARANTEE_MIN_ROWS:
        gua_rank = _rank(gua_rows, "guaranteed_m", row.get("guaranteed_m"))
    governing, metric = apy_rank, "apy"
    if (apy_rank is not None and gua_rank is not None
            and abs(apy_rank - gua_rank) >= _CONFLICT_RANK_GAP):
        governing, metric = gua_rank, "guarantee"
    return apy_rank, gua_rank, governing, metric


def pay_label(row, deals=None):
    """'#4 highest-paid RB' or None when the table cannot support one."""
    deals = load_contracts() if deals is None else deals
    apy_rank, gua_rank, governing, _metric = pay_ranks(row, deals)
    if governing is None or governing > _LABEL_MAX_RANK:
        return None
    universe = sum(1 for d in deals if d["pos"] == row["pos"] and d.get("apy_m") is not None)
    if universe < governing + _LABEL_MIN_UNIVERSE_PAD:
        return None
    return f"#{governing} highest-paid {row['pos']}"


def contract_context(player_name, deals=None):
    """Display context for one player's deal, or None if he has no row.

    Display only: contract context never originates or changes a call.
    """
    deals = load_contracts() if deals is None else deals
    want = _norm_name(player_name)
    row = next((d for d in deals if _norm_name(d["player"]) == want), None)
    if row is None:
        return None
    apy_rank, gua_rank, _gov, _metric = pay_ranks(row, deals)
    return {
        "player": row["player"], "pos": row["pos"], "team": row["team"],
        "years": row.get("years"), "total_m": row.get("total_m"),
        "apy_m": row.get("apy_m"), "guaranteed_m": row.get("guaranteed_m"),
        "signed": row.get("signed"), "source": row.get("source"),
        "apy_rank": apy_rank, "guarantee_rank": gua_rank,
        "label": pay_label(row, deals),
    }
