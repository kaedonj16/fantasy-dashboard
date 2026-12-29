#!/usr/bin/env python3
"""Multi-cycle backtest for the two legs rebuilt on Kaedon's
definitions (2026-12-28 pattern study): the injury-discount Buy
and the recalibrated receiving-led RB Fade.

Construction is the tags way: each cycle builds calls from season
Y's stats/health and season Y+1's REAL redraft ADP (the committed
historical ADP files), then grades against season Y+1's actuals,
against a same-cost baseline graded identically. A leg ships
only if it beats its baseline pooled across cycles.

Cycles: 2022->2023, 2023->2024, 2024->2025 (all data committed in
cache/). The 2025->2026 cycle needs the live 2026 weekly files
and was graded in the audit workspace instead: injury D1 48.9%
vs 39.1% baseline pooled 2020-2025; receiving-led R1 75.0% vs
42.4% pooled 2020-2025. The Tracker inheritance refinement is
backtested separately in the audit (usage-room reconstruction:
stepping-up heirs 67.4% vs incumbents 47.4%); the Tracker feed
has no historical editions to reconstruct here.

Run: python3 scripts/backtest_br_tag_legs.py
"""
import json
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dashboard_services import br_tag_edition as be  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CYCLES = [(2022, 2023), (2023, 2024), (2024, 2025)]


def hist_adp(year):
    path = os.path.join(
        ROOT, "cache", "player_history", "adp",
        f"sleeper_redraft_{year}.json")
    with open(path) as fh:
        raw = json.load(fh)
    if isinstance(raw, dict) and isinstance(raw.get("adp"), dict):
        raw = raw["adp"]  # frozen ADP snapshot wrapper
    out = {}
    for pid, adp in raw.items():
        try:
            adp = float(adp)
        except (TypeError, ValueError):
            continue
        if 0 < adp < 900:
            out[str(pid)] = adp
    return out


def buy_grade(pid, pos, crank, next_feats, medians):
    nf = next_feats.get(pid)
    if nf is None or nf["gp"] < 8 or crank is None:
        return "void"
    ct, ft = be._tier(crank), be._tier(nf.get("finish_rank"))
    if ct is None or ft is None:
        return "void"
    m = medians.get((pos, ct), 0)
    if ft <= ct - 1 or (m and nf["ppg"] >= 1.15 * m):
        return "hit"
    return "partial" if ft <= ct else "miss"


def fade_grade(f, nf):
    if nf is None or nf["gp"] < 8:
        return "void"
    decline = (f["ppg"] - nf["ppg"]) / f["ppg"] if f["ppg"] else 0
    drop = (be._tier(nf.get("finish_rank")) or 9) \
        - (be._tier(f.get("finish_rank")) or 9)
    if decline >= 0.15 or drop >= 1:
        return "hit"
    return "miss" if decline <= 0.05 else "partial"


def rate(rows):
    graded = [r for r in rows if r != "void"]
    if not graded:
        return "n=0"
    return (f"n={len(rows)} graded={len(graded)} "
            f"hit={graded.count('hit')} "
            f"({graded.count('hit') / len(graded):.1%}) "
            f"hit+partial="
            f"{(graded.count('hit') + graded.count('partial')) / len(graded):.1%} "
            f"void={rows.count('void')}")


def main():
    index = be._players_index()
    inj_leg, inj_base, fade_leg, fade_base = [], [], [], []
    for y, yn in CYCLES:
        notes = []
        agg, weekly = be.season_stats(y, notes)
        feats, pos_ppgs = be.stats_features(agg, weekly, index,
                                            asof_year=yn)
        health = be.season_health(y, notes)
        agg_n, weekly_n = be.season_stats(yn, notes)
        feats_n, _ = be.stats_features(agg_n, weekly_n, index,
                                       asof_year=yn + 1)
        cost = hist_adp(yn)
        cost_rank = be._cost_ranks(cost, index)
        medians = {}
        by_cell = defaultdict(list)
        for pid, nf in feats_n.items():
            cr = cost_rank.get(pid)
            if cr and nf["gp"] >= 8:
                by_cell[(nf["pos"], be._tier(cr))].append(nf["ppg"])
        for k, v in by_cell.items():
            if len(v) >= 4:
                medians[k] = st.median(v)

        # Injury-discount Buy leg (production functions).
        cands = be._buy_from_injury_discount(health, index,
                                             cost_rank, y, notes)
        leg_rows = []
        for c in cands:
            if be.buy_gate(c, feats, pos_ppgs, cost, cost_rank,
                           notes, {}):
                leg_rows.append(buy_grade(
                    str(c["player_id"]), c["position"],
                    cost_rank.get(str(c["player_id"])), feats_n,
                    medians))
        cells = set()
        for c in cands:
            cr = cost_rank.get(str(c["player_id"]))
            if cr:
                cells.add((c["position"], be._tier(cr)))
        base_rows = []
        for pid, f in feats.items():
            cr = cost_rank.get(pid)
            if cr and f["gp"] >= 6 \
                    and (f["pos"], be._tier(cr)) in cells:
                base_rows.append(buy_grade(pid, f["pos"], cr,
                                           feats_n, medians))
        inj_leg += leg_rows
        inj_base += base_rows
        print(f"[{y}->{yn}] injury leg: {rate(leg_rows)}")
        print(f"[{y}->{yn}]   baseline: {rate(base_rows)}")

        # Receiving-led Fade leg (production function).
        fcalls = be._fade_from_stats(feats, weekly, cost, cost_rank,
                                     notes, {})
        f_rows = [fade_grade(feats[str(c["player_id"])],
                             feats_n.get(str(c["player_id"])))
                  for c in fcalls]
        fb_rows = []
        for pid, f in feats.items():
            cr = cost_rank.get(pid)
            if f["pos"] == "RB" and cr and cr <= 24 \
                    and f["gp"] >= 6 and f["opp"] >= 50:
                fb_rows.append(fade_grade(f, feats_n.get(pid)))
        fade_leg += f_rows
        fade_base += fb_rows
        print(f"[{y}->{yn}] fade leg:   {rate(f_rows)}")
        print(f"[{y}->{yn}]   baseline: {rate(fb_rows)}")
    print()
    print(f"POOLED injury leg: {rate(inj_leg)}")
    print(f"POOLED   baseline: {rate(inj_base)}")
    print(f"POOLED fade leg:   {rate(fade_leg)}")
    print(f"POOLED   baseline: {rate(fade_base)}")


if __name__ == "__main__":
    main()
