#!/usr/bin/env python3
"""BR tag SPINE engine backtest: Kaedon's clarified definition
(2026-12-29) built and graded on history before it ships.

The engine: TARGET (Buy) = BR's expected production rank
(projected PPG rank, Sleeper season file) clearly better than
the player's ADP positional rank (the gap), PLUS at least one
situation leg explaining the gap. FADE = the mirror (priced a
full tier above expected production) with a sustainability leg.

Cycles: tags for seasons 2024, 2025, 2026, each built ONLY from
data knowable before that season:
- Spine + price: that season's Sleeper season projection file
  (cache/sleeper_season_proj_v2_{Y}_*.json). FIDELITY: the files
  on disk are snapshots fetched Sept-Oct 2026, but their content
  is the frozen PRESEASON payload - verified in the data:
  Christian McCaffrey's 2024 row projects 277.9 pts over 18
  games at ADP 1.2 (he played 4 games in 2024); Tyreek Hill's
  2025 row projects 259.9 at ADP 27.4 (his actual 2025 cratered
  far below). Sleeper does not retro-update a past season's
  season-level projections, so the ancestor is honest. The one
  soft spot: the fetch is 2026, so any Sleeper-side restatement
  between the season and the fetch is invisible to us - the
  sanity checks above bound that risk, they do not erase it.
- Features: prior season's weekly stats (production loaders).
- Situation legs reconstructed as-of: injury discount from
  prior-season health (production _injury_candidates) + the
  current price; inheritance / role-lock from usage_rows team
  transitions (team attribution valid 2023+; for the 2026 cycle
  the "after" team is the players index's current team, the
  study's live-extract convention, disclosed); team context
  from the spine file's own projected team volume, with teams
  taken from usage_rows for that season (preseason roster
  proxy). The Due-for-More trait leg is NOT constructible
  historically (the trait compute needs the live DB) and is
  excluded here, disclosed - the backtest therefore understates
  the leg supply production will have.

Grading (the clarified claim, literally): a Target HITS when
his actual finish positional rank (PPG rank, >= 8 games) is
better than his ADP positional rank - he outperformed his ADP.
A Fade hits when the finish rank is worse than the price rank.
Void: fewer than 8 games in the outcome season. Baselines: the
beat-ADP rate of every graded player priced inside the called
set's ADP-rank band, per cycle and pooled.

Run: python3 scripts/backtest_br_tag_spine.py
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dashboard_services import br_tag_edition as be  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSITIONS = ("QB", "RB", "WR", "TE")
CYCLES = (2024, 2025, 2026)


def load_usage(year):
    path = os.path.join(ROOT, "cache", "player_history",
                        f"usage_rows_{year}.json")
    if not os.path.exists(path):
        return {}
    out = {}
    for r in json.load(open(path)):
        u = r.get("usage") or {}
        games = float(u.get("games") or 0)
        if games < 1 or not r.get("team"):
            continue
        opp = (float(u.get("avg_carries") or 0) * games
               if r["position"] == "RB"
               else float(u.get("total_targets") or 0))
        out[str(r["id"])] = {"team": r["team"], "pos": r["position"],
                             "opp": opp, "games": games}
    return out


def heir_legs(year, index):
    """{pid: {leg, strength}} from the usage transition
    year-1 -> year: rooms (team x position, >= 100 total opp,
    members >= 20 opp) lose members (team changed / absent);
    vacated >= 25 opp opens the room. Step-up: a departed
    roommate ranked above him. Role lock: he was #2 and the #1
    departed. Incumbent: he was #1 and the room opened anyway.
    For year 2026 (no usage_rows_2026) the after-team is the
    players index's current team."""
    u_prev = load_usage(year - 1)
    u_cur = load_usage(year)
    after_team = {}
    if u_cur:
        after_team = {pid: u["team"] for pid, u in u_cur.items()}
    else:
        after_team = {pid: (info or {}).get("team")
                      for pid, info in index.items()}
    rooms = defaultdict(list)
    for pid, u in u_prev.items():
        if u["pos"] in ("RB", "WR", "TE") and u["opp"] >= 20:
            rooms[(u["team"], u["pos"])].append((pid, u))
    out = {}
    for (team, pos), members in rooms.items():
        total = sum(u["opp"] for _p, u in members)
        if total < 100:
            continue
        members.sort(key=lambda x: -x[1]["opp"])
        rank_y = {pid: i + 1 for i, (pid, _u) in enumerate(members)}
        dep = {pid for pid, u in members
               if after_team.get(pid) != team}
        vacated = sum(u["opp"] for pid, u in members if pid in dep)
        if vacated < 25:
            continue
        top_gone = any(rank_y[d] == 1 for d in dep)
        for pid, u in members:
            if pid in dep:
                continue
            above_gone = any(rank_y[d] < rank_y[pid] for d in dep)
            if rank_y[pid] == 2 and top_gone:
                out[pid] = {"leg": "role_lock_departure", "strength": 3}
            elif rank_y[pid] >= 2 and above_gone:
                out[pid] = {"leg": "inheritance_step_up", "strength": 2}
            elif rank_y[pid] == 1:
                out[pid] = {"leg": "inheritance_incumbent", "strength": 1}
    return out


def finish_ranks(year, index, notes):
    """{pid: PPG finish rank} on the outcome season, ranked
    among players with >= 8 games (the grading pool), plus the
    aggregates for window grading. When BR_BT_OUTCOMES_JSON
    names a file of precomputed outcomes for the year (produced
    inside the jobs container, whose cache is complete for the
    just-finished season when a local checkout's is not), those
    are used instead - same loaders, same definitions, run
    where the data lives."""
    override = os.environ.get("BR_BT_OUTCOMES_JSON")
    if override and os.path.exists(override):
        data = (json.load(open(override)) or {}).get(str(year))
        if data:
            ranks = {pid: r["finish_rank"] for pid, r in data.items()
                     if r.get("finish_rank")}
            feats = {pid: {"gp": r["gp"], "ppg": r["ppg"],
                           "finish_rank": r.get("finish_rank"),
                           "best_window": r.get("best_window", 0.0),
                           "pos": str((index.get(pid) or {}).get(
                               "pos") or "").upper()}
                     for pid, r in data.items()}
            return ranks, feats, {}
    agg, weekly = be.season_stats(year, notes)
    feats, _ = be.stats_features(agg, weekly, index, asof_year=year + 1)
    by_pos = defaultdict(list)
    for pid, f in feats.items():
        if f["gp"] >= 8:
            by_pos[f["pos"]].append((pid, f["ppg"]))
    ranks = {}
    for _pos, lst in by_pos.items():
        for i, (pid, _v) in enumerate(sorted(lst, key=lambda x: -x[1]), 1):
            ranks[pid] = i
    return ranks, feats, weekly


def beat_rate(rows):
    graded = [r for r in rows if r["grade"] != "void"]
    if not graded:
        return (0, 0, 0.0)
    hits = sum(1 for r in graded if r["grade"] == "hit")
    return (hits, len(graded), hits / len(graded))


def main():
    notes = []
    index = be._players_index()
    all_targets, all_spine_only, all_fades = [], [], []
    all_fades_nospine = []
    all_upside = {109.0: [], 90.0: []}
    baselines = []
    per_cycle = {}
    for year in CYCLES:
        proj = be.season_projections(year, notes)
        cost = be.redraft_cost(year, notes)
        spine = be.spine_ranks(proj, index, cost)
        agg_prev, wk_prev = be.season_stats(year - 1, notes)
        feats_prev, _ = be.stats_features(agg_prev, wk_prev, index,
                                          asof_year=year)
        health = be.season_health(year - 1, notes)
        fin, _feats_y, wk_y = finish_ranks(year, index, notes)
        heirs = heir_legs(year, index)
        # Team context with as-of teams: usage_rows team for the
        # spine season (preseason roster proxy); the index team
        # for the 2026 cycle.
        u_cur = load_usage(year)
        idx_asof = dict(index)
        if u_cur:
            idx_asof = {pid: {**(info or {}),
                              "team": (u_cur.get(pid) or {}).get(
                                  "team", (info or {}).get("team"))}
                        for pid, info in index.items()}
        vol = be.team_volume_ranks(proj, idx_asof)
        inj = be._injury_candidates(health, index)

        def legs_for(pid):
            legs = []
            s = spine.get(pid) or {}
            info = index.get(pid) or {}
            pos = str(info.get("pos") or "").upper()
            if pid in heirs:
                legs.append(heirs[pid])
            cand = inj.get(pid)
            if cand and s.get("price_rank") is not None \
                    and s["price_rank"] > cand["healthy_rank"]:
                legs.append({"leg": "injury_discount",
                             "strength": 1 if cand["severe"] else 2})
            team = str((idx_asof.get(pid) or {}).get("team") or "")
            ranks = vol.get(team) or {}
            if pos in ("QB", "WR", "TE") \
                    and (ranks.get("pass_rank") or 99) <= 10:
                legs.append({"leg": "team_context", "strength": 1})
            elif pos == "RB" \
                    and (ranks.get("rush_rank") or 99) <= 10:
                legs.append({"leg": "team_context", "strength": 1})
            return legs

        def grade_target(pid):
            s = spine[pid]
            if pid not in fin:
                return {"pid": pid, "grade": "void", "gap": s["gap"],
                        "price_rank": s["price_rank"]}
            return {"pid": pid,
                    "grade": "hit" if fin[pid] < s["price_rank"]
                    else "miss",
                    "gap": s["gap"], "price_rank": s["price_rank"],
                    "finish": fin[pid]}

        cyc_targets, cyc_spine = [], []
        for pid, s in spine.items():
            if s["gap"] < 1:
                continue
            info = index.get(pid) or {}
            pos = str(info.get("pos") or "").upper()
            if pos not in POSITIONS:
                continue
            if s["adp"] is not None and (
                    float(s["adp"]) <= be.ELITE_ADP
                    or s["price_rank"] <= be.ELITE_POS_RANK.get(pos, 12)):
                continue
            g = grade_target(pid)
            g["legs"] = [l["leg"] for l in legs_for(pid)]
            g["strength"] = sum(l["strength"] for l in legs_for(pid))
            cyc_spine.append(g)
            if g["legs"]:
                cyc_targets.append(g)
        cyc_targets.sort(key=lambda r: (-r["gap"], -r["strength"]))
        cyc_spine.sort(key=lambda r: (-r["gap"], -r["strength"]))
        all_targets += [dict(r, cycle=year) for r in cyc_targets]
        all_spine_only += [dict(r, cycle=year) for r in cyc_spine]
        # The shipped configuration, per cycle: the board is the
        # top TARGET_MAX_CALLS gaps of that edition, not a pooled
        # ranking - compare the two engines at exactly that.
        ship_t = [r for r in cyc_targets
                  if r["gap"] >= be.TARGET_MIN_GAP][:be.TARGET_MAX_CALLS]
        ship_s = [r for r in cyc_spine
                  if r["gap"] >= be.TARGET_MIN_GAP][:be.TARGET_MAX_CALLS]
        st = beat_rate(ship_t)
        ss = beat_rate(ship_s)
        vt = sum(1 for r in ship_t if r["grade"] == "void")
        vs = sum(1 for r in ship_s if r["grade"] == "void")
        print(f"  shipped board top-{be.TARGET_MAX_CALLS}: "
              f"situations {st[0]}/{st[1]} = {st[2]:.1%} "
              f"({vt} void) | spine-only {ss[0]}/{ss[1]} = "
              f"{ss[2]:.1%} ({vs} void)")

        # Fade: production leg (forms i/ii) vs with the spine
        # form (iii) added. Popular price only, as shipped.
        crank = be._cost_ranks(cost, index)
        f_with = be._fade_from_stats(feats_prev, wk_prev, cost, crank,
                                     [], spine)
        f_without = be._fade_from_stats(feats_prev, wk_prev, cost,
                                        crank, [], None)

        def grade_fade(calls):
            out = []
            for c in calls:
                pid = str(c["player_id"])
                pr = crank.get(pid)
                if pid not in fin or pr is None:
                    out.append({"pid": pid, "grade": "void"})
                else:
                    out.append({"pid": pid, "grade":
                                "hit" if fin[pid] > pr else "miss"})
            return out
        all_fades += grade_fade(f_with)
        all_fades_nospine += grade_fade(f_without)
        fade_base = [{"grade": ("hit" if fin[pid] > pr else "miss")
                      if pid in fin else "void"}
                     for pid, pr in crank.items() if pr <= 24]
        fb = beat_rate(fade_base)

        # Baseline: beat-ADP rate of every graded player priced
        # inside the spine+situations candidate band.
        cand = [r for r in cyc_targets if r["gap"] >= be.TARGET_MIN_GAP]
        if cand:
            lo = min(r["price_rank"] for r in cand)
            hi = max(r["price_rank"] for r in cand)
            band = [{"grade": ("hit" if fin[pid] < s["price_rank"]
                               else "miss") if pid in fin else "void"}
                    for pid, s in spine.items()
                    if lo <= s["price_rank"] <= hi]
            baselines += band
            bh, bn, brate = beat_rate(band)
        else:
            bh, bn, brate = (0, 0, 0.0)
        th, tn, trate = beat_rate(
            [r for r in cyc_targets if r["gap"] >= be.TARGET_MIN_GAP])
        sh, sn, srate = beat_rate(
            [r for r in cyc_spine if r["gap"] >= be.TARGET_MIN_GAP])
        fh, fn, frate = beat_rate(grade_fade(f_with))
        per_cycle[year] = {
            "targets": (th, tn, trate), "spine_only": (sh, sn, srate),
            "fade": (fh, fn, frate), "fade_baseline": fb,
            "baseline": (bh, bn, brate),
            "candidates": len(cand)}

        # Upside floor comparison (production-faithful: flash +
        # path), floors 109 vs 90, ceiling 300 both.
        for floor in (109.0, 90.0):
            for pid, f in feats_prev.items():
                pos = f["pos"]
                if pos not in ("RB", "WR", "TE"):
                    continue
                adp = cost.get(pid)
                if adp is None or adp < floor or adp > 300.0:
                    continue
                cap = 25 if pos == "RB" else 26
                if f.get("age") is None or f["age"] > cap \
                        or f["gp"] < 6:
                    continue
                if be.best_window(wk_prev.get(pid) or {}) \
                        < be.STARTER_WINDOW[pos]:
                    continue
                if pid not in heirs:
                    continue
                ny = _feats_y.get(pid)
                if not ny or ny["gp"] < 8:
                    g = "void"
                else:
                    win = (ny.get("best_window")
                           or be.best_window(wk_y.get(pid) or {})) \
                        >= be.STARTER_WINDOW[pos]
                    ct = be._tier(crank.get(pid))
                    ft = be._tier(ny.get("finish_rank"))
                    g = "hit" if win or (ct and ft and ft <= ct - 1) \
                        else "miss"
                all_upside[floor].append({"pid": pid, "grade": g,
                                          "cycle": year})
        print(f"cycle {year}: targets(gap>={be.TARGET_MIN_GAP}) "
              f"{th}/{tn} = {trate:.1%} | spine-only {sh}/{sn} = "
              f"{srate:.1%} | band baseline {bh}/{bn} = {brate:.1%} "
              f"| fade {fh}/{fn} = {frate:.1%} vs base "
              f"{fb[0]}/{fb[1]} = {fb[2]:.1%}")

    print()
    print("══ POOLED (2024-2026 cycles) ══")
    bh, bn, brate = beat_rate(baselines)
    print(f"band baseline (beat-ADP rate, called band): "
          f"{bh}/{bn} = {brate:.1%}")
    for gap_min in (1, 2, 3, 5, 8, 12):
        th, tn, trate = beat_rate(
            [r for r in all_targets if r["gap"] >= gap_min])
        sh, sn, srate = beat_rate(
            [r for r in all_spine_only if r["gap"] >= gap_min])
        print(f"gap >= {gap_min:2d}: spine+situations {th}/{tn} = "
              f"{trate:.1%} | spine-only {sh}/{sn} = {srate:.1%}")
    print()
    print("rate-vs-rank curve (spine+situations, gap >= "
          f"{be.TARGET_MIN_GAP}, ranked by gap):")
    ranked = sorted((r for r in all_targets
                     if r["gap"] >= be.TARGET_MIN_GAP),
                    key=lambda r: (-r["gap"], -r["strength"]))
    ranked_spine = sorted((r for r in all_spine_only
                           if r["gap"] >= be.TARGET_MIN_GAP),
                          key=lambda r: (-r["gap"], -r["strength"]))
    for k in (5, 8, 10, 12, 15, 18, 21, 25, 30, 40):
        th, tn, trate = beat_rate(ranked[:k])
        sh, sn, srate = beat_rate(ranked_spine[:k])
        print(f"  top {k:2d}: situations {th}/{tn} = {trate:.1%} | "
              f"spine-only {sh}/{sn} = {srate:.1%}")
    print(f"  all {len(ranked)}: {beat_rate(ranked)}")
    for lo, hi in ((0, 10), (10, 15), (15, 20), (20, 30), (30, 999)):
        tr = ranked[lo:hi]
        if tr:
            h, n, rate = beat_rate(tr)
            print(f"  tranche {lo + 1}-{min(hi, len(ranked))}: "
                  f"{h}/{n} = {rate:.1%}")
    excl = [r for r in all_spine_only if r["gap"] >= be.TARGET_MIN_GAP
            and not r["legs"]]
    eh, en, erate = beat_rate(excl)
    ev = sum(1 for r in excl if r["grade"] == "void")
    print(f"excluded no-leg pool (gap >= {be.TARGET_MIN_GAP}, "
          f"spine-only minus situations): {eh}/{en} = {erate:.1%} "
          f"({ev} void of {len(excl)})")
    incl = [r for r in all_targets if r["gap"] >= be.TARGET_MIN_GAP]
    iv = sum(1 for r in incl if r["grade"] == "void")
    print(f"situations pool void share: {iv} of {len(incl)}")
    print()
    print("per-leg beat rates (spine+situations candidates, "
          "gap >= floor):")
    for leg in ("role_lock_departure", "inheritance_step_up",
                "injury_discount", "inheritance_incumbent",
                "team_context"):
        rows = [r for r in ranked if leg in r["legs"]]
        h, n, rate = beat_rate(rows)
        print(f"  {leg}: {h}/{n} = {rate:.1%}")
    multi = [r for r in ranked if len(r["legs"]) >= 2]
    h, n, rate = beat_rate(multi)
    print(f"  2+ legs: {h}/{n} = {rate:.1%}")
    fh, fn, frate = beat_rate(all_fades)
    fnh, fnn, fnrate = beat_rate(all_fades_nospine)
    print()
    print(f"FADE pooled: with spine form {fh}/{fn} = {frate:.1%} | "
          f"production forms only {fnh}/{fnn} = {fnrate:.1%}")
    for floor, rows in all_upside.items():
        h, n, rate = beat_rate(rows)
        print(f"UPSIDE floor {floor:.0f} (ceiling 300, flash+path): "
              f"{h}/{n} = {rate:.1%} on {len(rows)} candidates")
    print()
    print(f"shipped constants: TARGET_MIN_GAP={be.TARGET_MIN_GAP}, "
          f"TARGET_MAX_CALLS={be.TARGET_MAX_CALLS}")
    named = {"Christian Watson", "Chuba Hubbard", "Matthew Golden",
             "Jahmyr Gibbs", "Bijan Robinson", "Chase Brown"}
    idx_by_name = {}
    for pid, info in index.items():
        if isinstance(info, dict) and info.get("name") in named:
            idx_by_name[info["name"]] = pid
    for nm in sorted(named):
        pid = idx_by_name.get(nm)
        rows = [r for r in all_targets if r["pid"] == pid]
        print(f"ARCHETYPE {nm}: target calls "
              f"{[(r['cycle'], r['grade'], r['gap'], r['legs']) for r in rows]}")


def _cycle_context(year, index):
    """Per-cycle data assembly for the v2 boards, mirroring
    main()'s assembly line for line (same loaders, same leg
    reconstruction) so the v2 boards are the same graded run
    under the revised bands, not a re-derivation."""
    notes = []
    proj = be.season_projections(year, notes)
    cost = be.redraft_cost(year, notes)
    spine = be.spine_ranks(proj, index, cost)
    agg_prev, wk_prev = be.season_stats(year - 1, notes)
    feats_prev, _ = be.stats_features(agg_prev, wk_prev, index,
                                      asof_year=year)
    health = be.season_health(year - 1, notes)
    fin, feats_y, wk_y = finish_ranks(year, index, notes)
    heirs = heir_legs(year, index)
    u_cur = load_usage(year)
    idx_asof = dict(index)
    if u_cur:
        idx_asof = {pid: {**(info or {}),
                          "team": (u_cur.get(pid) or {}).get(
                              "team", (info or {}).get("team"))}
                    for pid, info in index.items()}
    vol = be.team_volume_ranks(proj, idx_asof)
    inj = be._injury_candidates(health, index)
    crank = be._cost_ranks(cost, index)

    def legs_for(pid):
        legs = []
        s = spine.get(pid) or {}
        info = index.get(pid) or {}
        pos = str(info.get("pos") or "").upper()
        if pid in heirs:
            legs.append(dict(heirs[pid]))
        cand = inj.get(pid)
        if cand and s.get("price_rank") is not None \
                and s["price_rank"] > cand["healthy_rank"]:
            legs.append({"leg": "injury_discount",
                         "strength": 1 if cand["severe"] else 2})
        team = str((idx_asof.get(pid) or {}).get("team") or "")
        ranks = vol.get(team) or {}
        if pos in ("QB", "WR", "TE") \
                and (ranks.get("pass_rank") or 99) <= 10:
            legs.append({"leg": "team_context", "strength": 1})
        elif pos == "RB" \
                and (ranks.get("rush_rank") or 99) <= 10:
            legs.append({"leg": "team_context", "strength": 1})
        for leg in legs:
            leg.setdefault("evidence", ["(backtest reconstruction)"])
        return legs

    # Total-points finish ranks (season-value basis), for the
    # availability/Rice accounting: from the outcome aggregates
    # where the local cache is authoritative, else ppg x gp
    # from the container outcomes (the 2026 path - the same
    # per-year override check finish_ranks makes).
    tot_rank = {}
    override = os.environ.get("BR_BT_OUTCOMES_JSON")
    has_override = False
    if override and os.path.exists(override):
        has_override = str(year) in (
            json.load(open(override)) or {})
    if has_override:
        byp = defaultdict(list)
        for pid, f in feats_y.items():
            if f.get("ppg") and f.get("gp"):
                byp[f["pos"]].append((pid, f["ppg"] * f["gp"]))
        for _p, lst in byp.items():
            for i, (pid, _v) in enumerate(
                    sorted(lst, key=lambda x: -x[1]), 1):
                tot_rank[pid] = i
    else:
        agg_y, _w = be.season_stats(year, notes)
        byp = defaultdict(list)
        for pid, a in agg_y.items():
            pos = str((index.get(pid) or {}).get("pos") or "").upper()
            if pos in POSITIONS and a["pts_ppr"] > 0:
                byp[pos].append((pid, a["pts_ppr"]))
        for _p, lst in byp.items():
            for i, (pid, _v) in enumerate(
                    sorted(lst, key=lambda x: -x[1]), 1):
                tot_rank[pid] = i
    return dict(year=year, proj=proj, cost=cost, spine=spine,
                feats_prev=feats_prev, wk_prev=wk_prev,
                health=health, fin=fin, feats_y=feats_y, wk_y=wk_y,
                heirs=heirs, legs_for=legs_for, crank=crank,
                tot_rank=tot_rank, notes=notes)


def _grade_target(ctx, pid):
    s = ctx["spine"][pid]
    if pid not in ctx["fin"]:
        return "void"
    return "hit" if ctx["fin"][pid] < s["price_rank"] else "miss"


def _grade_fade(ctx, pid):
    pr = ctx["crank"].get(pid)
    if pid not in ctx["fin"] or pr is None:
        return "void"
    return "hit" if ctx["fin"][pid] > pr else "miss"


def _tally(rows):
    return {"calls": len(rows),
            "hit": sum(1 for r in rows if r["grade"] == "hit"),
            "miss": sum(1 for r in rows if r["grade"] == "miss"),
            "void": sum(1 for r in rows if r["grade"] == "void")}


def _recv_led_verdict(f):
    """Why the receiving-led Fade leg does or does not fire on a
    prior-season RB feature row (mirrors _fade_from_stats)."""
    if f is None:
        return "no prior-season production: leg cannot evaluate"
    if f["pos"] != "RB":
        return "not an RB: leg is RB-only"
    if f["gp"] < 6 or f["opp"] < 50:
        return f"sample floor (gp {f['gp']:.0f}, opp {f['opp']:.0f})"
    if f["rec_share"] < be.RECEIVING_LED_MIN_SHARE:
        return (f"receiving share {f['rec_share']:.0%} < "
                f"{be.RECEIVING_LED_MIN_SHARE:.0%} entry")
    signals = 0
    if f.get("ypc_pct") is not None and f["ypc_pct"] < 0.50:
        signals += 1
    if f["rec_share"] >= 0.50:
        signals += 1
    if f.get("age") is not None and f["age"] >= 27:
        signals += 1
    if f.get("carry_share") is not None and f["carry_share"] < 0.60:
        signals += 1
    if signals < 2:
        return f"only {signals} fragility signal(s), needs 2"
    if f.get("rec_eff_pct") is not None and f["rec_eff_pct"] >= 0.70:
        return "vetoed: elite receiving efficiency"
    if (f.get("carry_share") is not None
            and f["carry_share"] >= be.SUSTAINABLE_BASE_CARRY_SHARE
            and f.get("rush_td", 0) >= be.SUSTAINABLE_BASE_RUSH_TD):
        return "vetoed: sustainable rushing base"
    return "LEG FIRES (then the price gate decides)"


def run_boards_v2(out_path):
    """The v2 boards: Kaedon's band revision (surface ceiling,
    Target seam band, Upside seam band, spine-overprice +
    rookie Fades) run over the same cycles. Writes a JSON dump;
    the boards file's v2 section is composed from it."""
    index = be._players_index()
    by_name = {}
    for pid, info in index.items():
        if isinstance(info, dict) and info.get("name"):
            by_name.setdefault(info["name"], pid)
    dump = {"cycles": {}, "traces": {}, "sensitivity": {}}
    for year in CYCLES:
        ctx = _cycle_context(year, index)
        spine, fin, crank = ctx["spine"], ctx["fin"], ctx["crank"]
        legs_for = ctx["legs_for"]
        cyc = {}
        # v1 board membership (before): gap >= 3 + legs + elite
        # veto, ranked by gap/strength, top TARGET_MAX_CALLS.
        v1 = []
        for pid, s in spine.items():
            if s["gap"] < be.TARGET_MIN_GAP:
                continue
            pos = str((index.get(pid) or {}).get("pos") or "").upper()
            if pos not in POSITIONS:
                continue
            if s["adp"] is not None and (
                    float(s["adp"]) <= be.ELITE_ADP
                    or s["price_rank"]
                    <= be.ELITE_POS_RANK.get(pos, 12)):
                continue
            legs = legs_for(pid)
            if not legs:
                continue
            v1.append((pid, s, legs))
        v1.sort(key=lambda x: (-x[1]["gap"],
                               -sum(l["strength"] for l in x[2])))
        v1_board = {pid for pid, _s, _l
                    in v1[:be.TARGET_MAX_CALLS]}
        # v2 Targets: the shipped provider itself, fed the
        # reconstructed legs. The provider returns strict
        # calls plus marked smaller-gap floor reserves; the
        # board spends reserves only up to the five-call
        # floor (the volume floor, 2026-12-29), exactly as
        # edition assembly does.
        legs_map = {pid: legs_for(pid) for pid in spine}
        t_calls = be._targets_from_spine(spine, legs_map, index,
                                         ctx["cost"], crank, [])
        strict_calls = [c for c in t_calls
                        if not c.get("_floor_fill")]
        reserve_calls = [c for c in t_calls
                         if c.get("_floor_fill")]
        t_selected = strict_calls + reserve_calls[:max(
            0, be.EDITION_MIN_CALLS_PER_VERB - len(strict_calls))]
        targets = []
        for c in t_selected:
            pid = str(c["player_id"])
            s = spine[pid]
            fy = ctx["feats_y"].get(pid)
            targets.append({
                "name": c["name"], "pos": c["position"],
                "adp": round(float(s["adp"]), 1),
                "price": s["price_rank"], "exp": s["expected_rank"],
                "gap": s["gap"],
                "band_form": ("adp" if float(s["adp"])
                              <= be.TARGET_ADP_MAX else "seam"),
                "legs": [l for l in c["legs"] if l != "spine_gap"],
                "finish": fin.get(pid),
                "gp": fy["gp"] if fy else 0,
                "grade": _grade_target(ctx, pid),
                "floor_fill": bool(c.get("_floor_fill")),
                "v1_board": pid in v1_board})
        cyc["targets"] = targets
        # v2 Fades: the shipped providers (production forms,
        # spine-overprice, rookie), deduped by player in
        # generate_edition's provider order.
        f_calls = []
        f_calls += be._fade_from_stats(ctx["feats_prev"],
                                       ctx["wk_prev"], ctx["cost"],
                                       crank, [], spine)
        f_calls += be._fade_from_spine(spine, ctx["feats_prev"],
                                       index, ctx["cost"], crank,
                                       [])
        f_calls += be._fade_from_rookies(spine, ctx["feats_prev"],
                                         ctx["health"], index,
                                         ctx["cost"], crank, year,
                                         [])
        # Dedupe in provider order first (that is the call
        # production assembly keeps for a dual-eligible
        # player), THEN order the kept calls by the
        # production quality order (leg / backtest strength,
        # then severity) for presentation. Strict Fade supply
        # clears the floor in every cycle, so no floor-tier
        # Fades are generated here.
        seen = set()
        f_dedup = []
        for c in f_calls:
            pid = str(c["player_id"])
            if pid in seen:
                continue
            seen.add(pid)
            f_dedup.append(c)
        f_dedup.sort(key=lambda c: be._quality_key(c, spine))
        fades = []
        for c in f_dedup:
            pid = str(c["player_id"])
            fy = ctx["feats_y"].get(pid)
            fades.append({
                "name": c["name"], "pos": c["position"],
                "price": crank.get(pid),
                "exp": (c.get("expected_rank")
                        or (spine.get(pid) or {}).get(
                            "expected_rank")),
                "gap": (c.get("gap") if c.get("gap") is not None
                        else (spine.get(pid) or {}).get("gap")),
                "legs": c["legs"], "finish": fin.get(pid),
                "gp": fy["gp"] if fy else 0,
                "grade": _grade_fade(ctx, pid)})
        cyc["fades"] = fades
        # v2 Upside (reconstruction: film path only - the
        # prospect-crossover path needs the live prospect DB
        # and is not constructible here, as in v1).
        ups = []
        for pid, f in ctx["feats_prev"].items():
            pos = f["pos"]
            if pos not in ("RB", "WR", "TE"):
                continue
            adp = ctx["cost"].get(pid)
            if not be._upside_priced(adp, crank.get(pid), pos):
                continue
            cap = 25 if pos == "RB" else 26
            if f.get("age") is None or f["age"] > cap \
                    or f["gp"] < 6:
                continue
            win6 = be.best_window(ctx["wk_prev"].get(pid) or {})
            if win6 < be.STARTER_WINDOW[pos]:
                continue
            if crank.get(pid) is not None \
                    and crank[pid] <= be.UPSIDE_ELITE_PRICE_POS_RANK:
                continue
            ny = ctx["feats_y"].get(pid)
            if not ny or ny["gp"] < 8:
                g = "void"
            else:
                win = (ny.get("best_window")
                       or be.best_window(ctx["wk_y"].get(pid)
                                         or {})) \
                    >= be.STARTER_WINDOW[pos]
                ct = be._tier(crank.get(pid))
                ft = be._tier(ny.get("finish_rank"))
                g = "hit" if win or (ct and ft and ft <= ct - 1) \
                    else "miss"
            ups.append({"name": f["name"], "pos": pos,
                        "adp": round(float(adp), 1),
                        "price": crank.get(pid),
                        "legs": ["flash_window"],
                        "window6": round(win6, 1),
                        "signal_ratio": round(
                            win6 / be.STARTER_WINDOW[pos], 3),
                        "finish": fin.get(pid),
                        "gp": ny["gp"] if ny else 0, "grade": g})
        # Ship order is the gate-v2 signal order: the film
        # path's margin over the starter line, strongest
        # first (the reconstruction carries the film path
        # only). Strict supply clears the floor every cycle.
        ups.sort(key=lambda r: (-r["signal_ratio"], r["adp"]))
        cyc["upside"] = ups
        # Volume-floor accounting per verb: strict supply vs
        # the floor-applied board (reserves spent to reach
        # five). Fades and Upside Shots ship their full strict
        # supply - the floor changes nothing there; Targets
        # are where the floor binds.
        strict_t = [t for t in targets if not t["floor_fill"]]
        cyc["volume"] = {
            "targets": {
                "strict": _tally(strict_t),
                "floor_applied": _tally(targets),
                "marginal": [
                    {"name": t["name"], "gap": t["gap"],
                     "grade": t["grade"]}
                    for t in targets if t["floor_fill"]]},
            "fades": {"strict": _tally(fades),
                      "floor_applied": _tally(fades),
                      "marginal": []},
            "upside": {"strict": _tally(ups),
                       "floor_applied": _tally(ups),
                       "marginal": []}}
        # 2026-style Fade pool accounting (all cycles): top-24
        # priced, finished >= 5 below price or void - which v2
        # Fade legs reach them.
        faded_pids = {str(c["player_id"]) for c in f_calls}
        pool = []
        for pid, pr in crank.items():
            if pr > 24:
                continue
            f = fin.get(pid)
            if f is not None and f - pr < 5:
                continue
            s = spine.get(pid) or {}
            pool.append({
                "name": (index.get(pid) or {}).get("name"),
                "pos": str((index.get(pid) or {}).get("pos")
                           or "").upper(),
                "price": pr, "exp": s.get("expected_rank"),
                "gap": s.get("gap"), "finish": f,
                "grade": _grade_fade(ctx, pid),
                "faded_v2": pid in faded_pids})
        pool.sort(key=lambda r: (r["grade"] != "void",
                                 -(r["finish"] or 0)))
        cyc["fade_pool"] = pool
        # Availability scan: does the preseason file encode ANY
        # known missed time for popular players?
        gp_top = [(ctx["proj"].get(pid) or {}).get("proj_gp")
                  for pid, pr in crank.items() if pr <= 24]
        gp_top = [g for g in gp_top if g is not None]
        cyc["availability"] = {
            "top24_min_proj_gp": min(gp_top) if gp_top else None,
            "top24_proj_gp_le14": sum(1 for g in gp_top
                                      if g <= 14),
            "top24_proj_gp_le16": sum(1 for g in gp_top
                                      if g <= 16)}
        dump["cycles"][str(year)] = cyc
        # Traces: Hampton and Rice, every leg on the table.
        for nm in ("Omarion Hampton", "Rashee Rice"):
            pid = by_name.get(nm)
            if not pid:
                continue
            s = spine.get(pid) or {}
            f = ctx["feats_prev"].get(pid)
            fy = ctx["feats_y"].get(pid)
            adj = (f or {}).get("adj_rank")
            ctier = be._tier(crank.get(pid))
            forms = {
                "i_td_adjusted": bool(
                    adj is not None and be._tier(adj) is not None
                    and ctier is not None
                    and be._tier(adj) >= ctier + 1),
                "iii_spine_tier": bool(
                    s.get("expected_rank") is not None
                    and be._tier(s["expected_rank"]) is not None
                    and ctier is not None
                    and be._tier(s["expected_rank"]) >= ctier + 1),
                "iv_spine_overprice": bool(
                    s.get("gap") is not None
                    and int(s["gap"]) <= -be.SPINE_FADE_MIN_GAP),
                "v_rookie": bool(
                    pid not in ctx["feats_prev"]
                    and pid not in ctx["health"]
                    and s.get("gap") is not None
                    and int(s["gap"]) <= 0
                    and (crank.get(pid) or 99)
                    <= be.FADE_POPULAR_RANK),
            }
            dump["traces"].setdefault(nm, {})[str(year)] = {
                "pos": str((index.get(pid) or {}).get("pos")
                           or "").upper(),
                "adp": (round(float(s["adp"]), 1)
                        if s.get("adp") is not None else None),
                "price": s.get("price_rank"),
                "exp": s.get("expected_rank"), "gap": s.get("gap"),
                "proj_gp": (ctx["proj"].get(pid) or {}).get(
                    "proj_gp"),
                "prior_gp": f["gp"] if f else 0,
                "prior_ppg": (round(f["ppg"], 1) if f else None),
                "prior_rec_share": (
                    round(f["rec_share"], 3) if f else None),
                "prior_adj_rank": adj,
                "recv_led": _recv_led_verdict(f),
                "forms": forms,
                "finish_ppg_rank": fin.get(pid),
                "finish_total_rank": ctx["tot_rank"].get(pid),
                "gp_y": fy["gp"] if fy else 0,
                "faded_v2": pid in faded_pids}
        # Named Upside reclassification checks (2026 cycle).
        if year == 2026:
            chk = {}
            for nm in ("Matthew Golden", "Devaughn Vele",
                       "Ryan Flournoy", "Christian Watson",
                       "Brock Purdy"):
                pid = by_name.get(nm)
                if not pid:
                    continue
                s = spine.get(pid) or {}
                f = ctx["feats_prev"].get(pid)
                chk[nm] = {
                    "adp": (round(float(s["adp"]), 1)
                            if s.get("adp") is not None else None),
                    "price": s.get("price_rank"),
                    "exp": s.get("expected_rank"),
                    "gap": s.get("gap"),
                    "target_priced": be._target_priced(
                        s.get("adp"), s.get("price_rank"),
                        str((index.get(pid) or {}).get("pos")
                            or "").upper()),
                    "upside_priced": be._upside_priced(
                        s.get("adp"), s.get("price_rank"),
                        str((index.get(pid) or {}).get("pos")
                            or "").upper()),
                    "prior_gp": f["gp"] if f else 0,
                    "age": (round(f["age"], 1)
                            if f and f.get("age") else None),
                    "best_window6": round(be.best_window(
                        ctx["wk_prev"].get(pid) or {}), 1),
                    "best_window3": round(be.best_window(
                        ctx["wk_prev"].get(pid) or {}, 3), 1),
                    "starter_window": be.STARTER_WINDOW.get(
                        str((index.get(pid) or {}).get("pos")
                            or "").upper()),
                    "in_v2_upside": any(
                        u["name"] == nm for u in ups),
                    "in_v2_targets": any(
                        t["name"] == nm for t in targets),
                    "v1_board": pid in v1_board}
            dump["upside_checks"] = chk
        # Sensitivity: a QB/TE seam of 15 (the Purdy carve-out
        # some might argue for) - who joins the Target pool?
        wide = dict(be.TARGET_POS_SEAM)
        wide.update({"QB": 15, "TE": 15})
        orig = be.TARGET_POS_SEAM
        be.TARGET_POS_SEAM = wide
        try:
            w_calls = be._targets_from_spine(
                spine, legs_map, index, ctx["cost"], crank, [])
        finally:
            be.TARGET_POS_SEAM = orig
        base_names = {c["name"] for c in strict_calls}
        wide_strict = [c for c in w_calls
                       if not c.get("_floor_fill")]
        dump["sensitivity"][str(year)] = {
            "added_by_qb_te_seam15": sorted(
                {c["name"] for c in wide_strict} - base_names),
            "pool_with_seam15": len(wide_strict)}
        th, tn, tr = beat_rate(
            [{"grade": t["grade"]} for t in targets])
        fh, fn, fr = beat_rate(
            [{"grade": f_["grade"]} for f_ in fades])
        uh, un, ur = beat_rate(
            [{"grade": u["grade"]} for u in ups])
        print(f"v2 cycle {year}: targets {len(targets)} "
              f"(strict {len(strict_calls)}, floor-applied; "
              f"{th}/{tn} = {tr:.1%}) | fades {len(fades)} "
              f"({fh}/{fn} = {fr:.1%}) | upside {len(ups)} "
              f"({uh}/{un} = {ur:.1%})")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(dump, fh, indent=1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--boards-v2":
        run_boards_v2(sys.argv[2])
    else:
        main()
