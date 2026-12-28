#!/usr/bin/env python3
"""BR tag gate backtest: 2025 tags built from 2024 data only,
graded on 2025 outcomes, vs same-cost baselines.

Data (all local, all real):
- Features: cache/sleeper_stats/sleeper_stats_s{2024,2025}_w*.json.gz
  (Sleeper weekly stats; pts_ppr is Sleeper's own PPR line).
  Feature construction reuses production code
  (dashboard_services.br_tag_edition.stats_features).
- Cost: Sleeper's 2025 season file raw_stats.adp_ppr (actual
  Sleeper redraft ADP).
- Positions/ages: cache/players_index.json.

Gates mirror production (br_tag_edition): elite-cost Buys banned,
one-full-tier consensus disagreement, the receiving-led RB Fade
leg (>=2 of 4 fragility signals, elite-receiving-efficiency veto),
the TD-Propped shape (TD-over-expected >= 90th pct + sub-60th
efficiency + role not growing), window-flash Upside.

Results on this data (2026-12-28 run): Fade 4 calls, 2 hit /
2 partial / 0 miss vs a 37% same-cost baseline hit rate; Upside
Shot 70% hit vs 63% baseline; both constructible Buy proxies
(raw outlook-over-cost, roster-diff inheritance) LOST to their
baseline (17% and 0% vs 42%), so no production-vs-price Buy leg
ships. Run: python3 scripts/backtest_br_tags.py
"""
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dashboard_services.br_tag_edition import (  # noqa: E402
    best_window, stats_features, _tier)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSITIONS = ("QB", "RB", "WR", "TE")
STARTER_WINDOW = {"QB": 18.0, "RB": 13.0, "WR": 13.0, "TE": 10.0}


def load_index():
    with open(os.path.join(ROOT, "cache/players_index.json")) as fh:
        return {str(k): v for k, v in json.load(fh).items()
                if isinstance(v, dict)}


def load_season(year):
    agg, weekly = {}, {}
    base = os.path.join(ROOT, "cache/sleeper_stats")
    for wk in range(1, 18):
        path = os.path.join(base, f"sleeper_stats_s{year}_w{wk}.json.gz")
        if not os.path.exists(path):
            continue
        rows = json.load(gzip.open(path, "rt"))
        for pid, r in rows.items():
            if not r or not r.get("pts_ppr"):
                continue
            a = agg.setdefault(str(pid), defaultdict(float))
            a["gp"] += 1
            for k in ("pts_ppr", "rush_att", "rush_yd", "rush_td",
                      "rec_tgt", "rec", "rec_yd", "rec_td", "pass_att",
                      "pass_yd", "pass_td", "pass_int", "off_snp",
                      "tm_off_snp"):
                a[k] += float(r.get(k) or 0)
            weekly.setdefault(str(pid), {})[wk] = float(r["pts_ppr"])
    return agg, weekly


def load_cost():
    files = sorted(glob.glob(os.path.join(
        ROOT, "cache", "sleeper_season_proj_v2_2025_*.json"))) or \
        sorted(glob.glob(os.path.expanduser(
            "~/workspace/fantasy-dashboard/cache/"
            "sleeper_season_proj_v2_2025_*.json")))
    with open(files[0]) as fh:
        data = json.load(fh)
    out = {}
    for pid, row in data.items():
        adp = (row.get("raw_stats") or {}).get("adp_ppr")
        if adp and 0 < float(adp) < 900:
            out[str(pid)] = float(adp)
    return out


def add_trends(year, feats):
    base = os.path.join(ROOT, "cache/sleeper_stats")
    per = defaultdict(lambda: defaultdict(float))
    games = defaultdict(lambda: defaultdict(int))
    for wk in range(1, 18):
        path = os.path.join(base, f"sleeper_stats_s{year}_w{wk}.json.gz")
        if not os.path.exists(path):
            continue
        rows = json.load(gzip.open(path, "rt"))
        for pid, r in rows.items():
            if pid not in feats or not r:
                continue
            opp = float(r.get("rush_att") or 0) + float(r.get("rec_tgt") or 0)
            if feats[pid]["pos"] == "QB":
                opp = float(r.get("pass_att") or 0) + float(r.get("rush_att") or 0)
            bucket = "late" if wk >= 13 else "early"
            per[pid][bucket] += opp
            games[pid][bucket] += 1 if r.get("pts_ppr") else 0
    for pid, f in feats.items():
        e, l = games[pid]["early"], games[pid]["late"]
        if e >= 4 and l >= 3:
            f["trend"] = (per[pid]["late"] / l) / max(0.1, per[pid]["early"] / e)


def main():
    idx = load_index()
    agg24, wk24 = load_season(2024)
    agg25, wk25 = load_season(2025)
    f24, _ = stats_features(agg24, wk24, idx, asof_year=2025)
    f25, _ = stats_features(agg25, wk25, idx, asof_year=2026)
    add_trends(2024, f24)
    cost = load_cost()
    by_cost = defaultdict(list)
    for pid, adp in cost.items():
        pos = str((idx.get(pid) or {}).get("pos") or "").upper()
        if pos in POSITIONS:
            by_cost[pos].append((adp, pid))
    crank = {}
    for _p, lst in by_cost.items():
        for i, (_a, pid) in enumerate(sorted(lst), 1):
            crank[pid] = i
    import statistics as _st
    for feats, store, min_gp in ((f24, TIER_MEDIAN, 6), (f25, TIER_MEDIAN25, 8)):
        by = defaultdict(list)
        for pid, f in feats.items():
            if crank.get(pid) and f["gp"] >= min_gp:
                by[(f["pos"], _tier(crank[pid]))].append(f["ppg"])
        for k, v in by.items():
            if len(v) >= 4:
                store[k] = _st.median(v)

    calls = {"Fade": [], "Buy": [], "Upside Shot": []}
    for pid, f in f24.items():
        adp, cr = cost.get(pid), crank.get(pid)
        if adp is None or cr is None:
            continue
        floors = f["gp"] >= 6 and f["opp"] >= 50
        ctier = _tier(cr)
        # Fade: popular + (TD leg or receiving-led leg) + disagreement
        td_leg = (floors and f.get("td_over_pct", 0) >= 0.90
                  and f.get("eff_pct", 1) < 0.60
                  and (f.get("trend") is None or f["trend"] <= 1.10))
        signals = 0
        if f["pos"] == "RB" and floors and f["rec_share"] >= 0.40:
            signals += 1 if (f.get("ypc_pct") is not None and f["ypc_pct"] < 0.50) else 0
            signals += 1 if f["rec_share"] >= 0.50 else 0
            signals += 1 if (f.get("age") or 0) >= 27 else 0
            signals += 1 if (f.get("carry_share") is not None and f["carry_share"] < 0.60) else 0
        rec_led = (signals >= 2
                   and (f.get("rec_eff_pct") is None or f["rec_eff_pct"] < 0.70))
        adj_tier = _tier(_adj_rank(f24, pid))
        if cr <= 24 and (td_leg or rec_led) and (
                (adj_tier is not None and ctier is not None and adj_tier >= ctier + 1)
                or (rec_led and ctier is not None and ctier <= 2)):
            calls["Fade"].append((pid, "receiving_led" if rec_led and not td_leg else "td_propped"))
            continue
        # Buy proxy (rejected by this backtest; kept for the record):
        # 2024 finish tier + adjusted tier both a full tier above
        # cost tier, PPG >= 1.15x cost-tier median, draftable band.
        ftier = _tier(f.get("finish_rank"))
        med = TIER_MEDIAN.get((f["pos"], ctier), 0)
        elite = adp <= 24 or cr <= 12
        if (not elite and adp <= 156 and floors and ftier is not None
                and ctier is not None and ftier <= ctier - 1
                and adj_tier is not None and adj_tier <= ctier - 1
                and med and f["ppg"] >= 1.15 * med):
            calls["Buy"].append((pid, "outlook_over_cost"))
            continue
        # Upside: late cost, young, starter-level 6-week window
        cap = 25 if f["pos"] == "RB" else 26
        if (adp >= 109 and f.get("age") is not None and f["age"] <= cap
                and f["gp"] >= 6
                and best_window(wk24.get(pid) or {}) >= STARTER_WINDOW[f["pos"]]):
            calls["Upside Shot"].append((pid, "flash"))

    for verb, lst in calls.items():
        graded = [grade_call(verb, pid, f24, f25, crank, wk25) for pid, _l in lst]
        live = [g for g in graded if g != "void"]
        print(f"== {verb}: {len(lst)} calls, hit {live.count('hit')}, "
              f"partial {live.count('partial')}, miss {live.count('miss')}, "
              f"void {graded.count('void')}")
        for (pid, leg), g in zip(lst, graded):
            f, n = f24[pid], f25.get(pid) or {}
            print(f"   {g:7s} {f['name']:24s} {f['pos']} cost#{crank[pid]} "
                  f"leg={leg} {f['ppg']:.1f} -> {n.get('ppg', 0):.1f} PPG")
    print("baselines (same-cost bands, same hit definitions):",
          json.dumps(compute_baselines(f24, f25, cost, crank, wk25)))
    called = {pid for lst in calls.values() for pid, _l in lst}
    names = {str(v.get("name")): k for k, v in idx.items()}
    for nm in ("Jahmyr Gibbs", "Bijan Robinson", "Chase Brown"):
        pid = names.get(nm)
        print(f"AUDIT {nm}: cost#{crank.get(pid)} called={pid in called}")


TIER_MEDIAN = {}


def _adj_rank(feats, pid):
    f = feats[pid]
    group = sorted((g for g in feats.values() if g["pos"] == f["pos"]
                    and g["gp"] >= 6 and "td_over" in g),
                   key=lambda g: -(g["ppg"] - g["td_over"] * 6 / g["gp"]))
    for i, g in enumerate(group, 1):
        if g is f:
            return i
    return None


def grade_call(verb, pid, f24, f25, crank, wk25=None):
    f, n = f24[pid], f25.get(pid)
    if not n or n["gp"] < 8:
        return "void"
    if verb == "Fade":
        decline = (f["ppg"] - n["ppg"]) / f["ppg"] if f["ppg"] else 0
        drop = (_tier(n.get("finish_rank")) or 9) - (_tier(f.get("finish_rank")) or 9)
        return "hit" if decline >= 0.15 or drop >= 1 else (
            "miss" if decline <= 0.05 else "partial")
    if verb == "Buy":
        ct, ft = _tier(crank.get(pid)), _tier(n.get("finish_rank"))
        med = TIER_MEDIAN25.get((f["pos"], ct), 0)
        if (med and n["ppg"] >= 1.15 * med) or (ft and ct and ft <= ct - 1):
            return "hit"
        return "partial" if (ft and ct and ft <= ct) else "miss"
    ct, ft = _tier(crank.get(pid)), _tier(n.get("finish_rank"))
    window_hit = (wk25 is not None
                  and best_window(wk25.get(pid) or {}) >= STARTER_WINDOW[f["pos"]])
    return "hit" if window_hit or (ft and ct and ft <= ct - 1) else "miss"


def compute_baselines(f24, f25, cost, crank, wk25):
    out = {}
    pop = [f for pid, f in f24.items()
           if crank.get(pid) and crank[pid] <= 24 and f["gp"] >= 6
           and pid in f25 and f25[pid]["gp"] >= 8]
    hits = sum(1 for f in pop
               if grade_call("Fade", f_id(f24, f), f24, f25, crank) == "hit")
    out["Fade"] = f"{hits}/{len(pop)}"
    band = [f for pid, f in f24.items()
            if cost.get(pid) and 24 < cost[pid] <= 156
            and crank.get(pid) and crank[pid] > 12
            and pid in f25 and f25[pid]["gp"] >= 8]
    hits = sum(1 for f in band
               if grade_call("Buy", f_id(f24, f), f24, f25, crank) == "hit")
    out["Buy"] = f"{hits}/{len(band)}"
    late = []
    for pid, f in f24.items():
        if cost.get(pid) and cost[pid] >= 109 and f.get("age") is not None \
                and f["age"] <= (25 if f["pos"] == "RB" else 26) \
                and pid in f25 and f25[pid]["gp"] >= 8:
            late.append(f)
    hits = sum(1 for f in late
               if grade_call("Upside Shot", f_id(f24, f), f24, f25, crank, wk25) == "hit")
    out["Upside Shot"] = f"{hits}/{len(late)}"
    return out


def f_id(feats, f):
    for pid, g in feats.items():
        if g is f:
            return pid
    return None


TIER_MEDIAN25 = {}

if __name__ == "__main__":
    main()
