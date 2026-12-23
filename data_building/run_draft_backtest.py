"""Run the pick-score weight backtest against real Sleeper leagues.

This is the "real call" for data_building/draft_grade_backtest.py: it wires a
DB-backed ``value_fn`` from the app's own enriched player pool
(``_build_league_players_payload`` — the exact value/ADP/PPG/tier source the live
draft-grader scores against), pulls each league's completed draft + final
standings, and reports how well the shipped weights predict real success plus a
sweep of candidate weight tables.

It needs what the app needs: importable ``app`` (Flask), a reachable
``DATABASE_URL``, and Sleeper network access. Offline it will simply find no
valuations / no drafts and report an empty sample — it never fabricates data.

Input provenance: when a draft-era snapshot exists for a segment
(migration 090, ``draft_era_snapshots`` — values/ADP frozen when the
crawler graded drafts in that segment), the run grades from the frozen
inputs and the report header labels the segment ``true``. Otherwise it
falls back to the live pool above and labels the segment ``proxy`` —
the historical behavior, whose inputs postdate the drafts being graded.

Usage:
    # Mixed portfolio of current leagues: --history reaches prior completed
    # seasons, --auto-type grades each on its own 1QB/SF + startup/redraft/rookie
    # basis (detected from Sleeper). No need to sort leagues by format yourself.
    python -m data_building.run_draft_backtest \
        --league <id1> <id2> ... --season 2026 --history --auto-type

    # Or force one basis for all leagues, listing completed-season IDs directly:
    python -m data_building.run_draft_backtest \
        --league 123456789012345678 987654321098765432 \
        --season 2024 [--sf] [--draft-type startup] [--method spearman]

    # Sweep the shipped table's single-lever nudges (default) or a custom grid
    # by editing WEIGHT_CANDIDATES in draft_grade_backtest.py.
"""
from __future__ import annotations

import argparse
import sys
from typing import Optional

from utils.draft_grade import clamp01 as _clamp01
from utils.pick_score import PS_WEIGHTS, ps_tier_of
from utils.tier_thresholds import compute_tier_thresholds
from data_building.draft_grade_backtest import (
    calibration_bins,
    candidate_grid,
    correlate_composite_to_finish,
    correlate_facet_to_finish,
    correlate_grades_to_finish,
    letter_calibration,
    load_sleeper_samples,
    load_multiyear_samples,
    pick_score_by_round,
    sweep,
    sweep_composite_split,
    sweep_depth,
)

# Value/Starters/Construction splits to sweep for the headline composite grade.
# Live shipped: redraft (20, 50, 30), startup (35, 25, 40). We check whether a
# different split tracks outcomes better than avg-pick-score alone.
_COMPOSITE_SPLITS = (
    (35, 35, 30), (45, 35, 20), (25, 45, 30), (45, 25, 30), (30, 45, 25),
    (25, 55, 20), (35, 45, 20), (45, 40, 15), (30, 55, 15), (35, 25, 40),
    (20, 50, 30), (15, 60, 25),
)

# Depth-normalization slopes to sweep. Shipped is 0.44; steeper boosts later
# picks more, flattening the by-round curve (a "par" at-ADP pick otherwise
# declines ~35 pts across a draft). We pick the slope that best tracks outcomes.
_DEPTH_SLOPES = (0.44, 0.55, 0.62, 0.70, 0.80)


def _fmt(r) -> str:
    return "   n/a" if r is None else f"{r:+.3f}"


def _report_group(title: str, samples, method: str, seed_type=None, top: int = 8) -> None:
    """Print a group's shipped-weight correlation + a sweep seeded from the right
    table. ``seed_type`` picks the PS_WEIGHTS row to nudge around (None -> startup,
    for the mixed 'ALL' view where no single per-type table applies)."""
    n = len(samples)
    if n < 8:
        print(f"== {title}: {n} teams — too few to trust, skipping.\n")
        return
    base_r = correlate_grades_to_finish(samples, method=method)
    print(f"== {title}: {n} teams — shipped {method} r = {_fmt(base_r)}")
    seed = PS_WEIGHTS.get(seed_type or "startup", PS_WEIGHTS["startup"])
    ranked = sweep(samples, candidate_grid(seed), method=method)
    for label, _w, r in ranked[:top]:
        print(f"     {_fmt(r)}  {label}")

    # Grade-quintile calibration: is the raw grade SCALE monotonic with success?
    bins = calibration_bins(samples, n_bins=5)
    if bins:
        print("     grade quintile -> mean outcome (want it to climb):")
        for b in bins:
            print(f"       Q{b['bin']} (n={b['n']:>3}): outcome {b['outcome_mean']:.2f}")

    # Letter calibration: does the actual A-F letter (real curve, per league)
    # track outcomes? If A rows don't beat B/C, shift the curve anchor/bands.
    letters = letter_calibration(samples)
    if letters:
        print("     letter grade -> mean outcome (should fall A -> F):")
        for L in letters:
            print(f"       {L['letter']:>2} (n={L['n']:>3}): outcome {L['outcome_mean']:.2f}")

    # Per-round pick-score scale: should be roughly FLAT if depth-normalization
    # is calibrated. A slope means late rounds are under/over-scored.
    rounds = pick_score_by_round(samples)
    if rounds:
        print("     avg pick score by round (want it ~flat):")
        for R in rounds:
            bar = "#" * int(round(R["score_mean"] / 4))
            print(f"       R{R['round']:>2} (n={R['n']:>4}): {R['score_mean']:5.1f}  {bar}")

    # Depth-slope sweep: which depth-normalization slope best tracks outcomes?
    # (0.44 = shipped.) A winner that beats shipped is a real depth calibration
    # to fold into compute_pick_score AND static/pick_score.js.
    dsweep = sweep_depth(samples, _DEPTH_SLOPES, method=method)
    print("     depth-slope sweep (corr vs outcome; 0.44 = shipped):")
    for sl, r in dsweep:
        tag = " <- shipped" if abs(sl - 0.44) < 1e-9 else ""
        print(f"       slope {sl:.2f}: {_fmt(r)}{tag}")
    # First/last round mean under the best-correlating slope, to see the flattening.
    best_slope = dsweep[0][0]
    if best_slope != 0.44:
        rb = pick_score_by_round(samples, depth_slope=best_slope)
        if rb:
            print(f"     by-round under best slope {best_slope:.2f}: "
                  f"R1={rb[0]['score_mean']:.1f} .. R{rb[-1]['round']}={rb[-1]['score_mean']:.1f} "
                  f"(shipped: R1={rounds[0]['score_mean']:.1f} .. R{rounds[-1]['round']}={rounds[-1]['score_mean']:.1f})")

    # Headline COMPOSITE grade (Value/Starters/Construction) vs outcome, and a
    # sweep of candidate splits. This is the number users actually read as their
    # grade -- distinct from the avg-pick-score baseline above. Rookie uses a
    # different (letter) system, so skip it there.
    if seed_type != "rookie":
        comp_r = correlate_composite_to_finish(samples, method=method)
        print(f"     composite grade (Value/Starters/Construction) vs outcome: {_fmt(comp_r)} "
              f"[avg-pick-score baseline: {_fmt(base_r)}]")
        csweep = sweep_composite_split(samples, _COMPOSITE_SPLITS, method=method)
        print("     composite split sweep (value/starter/balance; redraft 20/50/30, startup 35/25/40):")
        for sp, r in csweep[:top]:
            tag = " <- redraft" if sp == (20, 50, 30) else (" <- startup" if sp == (35, 25, 40) else "")
            print(f"       {sp[0]:>2}/{sp[1]:>2}/{sp[2]:>2}: {_fmt(r)}{tag}")

    # Facet grades vs THIS run's outcome. Compare across a same-season run and a
    # multi-year run: win_now should lead on same-season, future on multi-year,
    # if the facets carry distinct signal (else they're cosmetic).
    print("     facet grades vs this run's outcome (win_now->same-season, "
          "future->multi-year expected):")
    for facet in ("win_now", "future", "depth"):
        fr = correlate_facet_to_finish(samples, facet, method=method)
        print(f"       {facet:<8}: {_fmt(fr)}")
    print()


def load_segment_snapshot(season, draft_type: str, is_sf: bool,
                          num_teams: int) -> dict:
    """Draft-era snapshot rows for one segment (migration 090).

    Returns {} when no snapshot exists for the segment (or the DB is
    unreachable / the table predates this deployment) -- the caller then
    falls back to the live pool and the run is labeled ``proxy``. A
    non-empty snapshot labels the run ``true``: its grades are built
    from inputs frozen at draft/crawl time instead of today's pool.
    """
    try:
        from dashboard_services.db import get_conn
        from utils.draft_snapshot import load_snapshot
        with get_conn() as conn:
            return load_snapshot(
                conn, season=season, draft_type=draft_type,
                is_superflex=is_sf, num_teams=num_teams)
    except Exception:
        return {}


def build_snapshot_value_fn(snapshot: dict, draft_type: str, is_sf: bool,
                            num_teams: int):
    """A ``value_fn`` backed only by frozen snapshot rows.

    Mirrors build_value_fn's derivations (positional replacement, PPG
    scale, tier thresholds, pool max) but computes them from the
    snapshot instead of today's live pool, so nothing in the returned
    inputs postdates the draft era. Players absent from the snapshot
    return None (ungraded), exactly like players absent from the live
    pool. Snapshot rows carry no age / rank_change_7d, so those terms
    stay unset (None) rather than being filled from current data --
    that absence is the honest cost of a true run.
    """
    pool = {str(pid): row for pid, row in (snapshot or {}).items()}

    def _val(row) -> float:
        return float(row.get("model_value") or 0)

    def _ppg(row):
        v = row.get("projected_ppg")
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    starters = ({"QB": 1.5, "RB": 2.5, "WR": 3.0, "TE": 1.0} if is_sf
                else {"QB": 1.0, "RB": 2.5, "WR": 3.0, "TE": 1.0})
    by_pos_val: dict[str, list] = {"QB": [], "RB": [], "WR": [], "TE": []}
    by_pos_ppg: dict[str, list] = {"QB": [], "RB": [], "WR": [], "TE": []}
    for row in pool.values():
        pos = str(row.get("position") or "").upper()
        if pos in by_pos_val:
            by_pos_val[pos].append(_val(row))
            pv = _ppg(row)
            if pv is not None and pv > 0:
                by_pos_ppg[pos].append(pv)

    repl_val: dict[str, float] = {}
    ppg_scale: dict[str, dict] = {}
    for pos in by_pos_val:
        arr = sorted(by_pos_val[pos], reverse=True)
        if arr:
            idx = max(0, min(int(round(num_teams * starters.get(pos, 1))) - 1,
                             len(arr) - 1))
            repl_val[pos] = arr[idx]
        parr = sorted(by_pos_ppg[pos], reverse=True)
        if parr:
            idx = max(0, min(int(round(num_teams * starters.get(pos, 1))) - 1,
                             len(parr) - 1))
            topn = max(1, min(3, len(parr)))
            ppg_scale[pos] = {"repl": parr[idx],
                              "elite": sum(parr[:topn]) / topn}

    max_val = max((_val(r) for r in pool.values()), default=0.0) or 1.0
    lt = "sf" if is_sf else "1qb"
    thresholds = compute_tier_thresholds(
        [{"position": row.get("position"), "value": _val(row),
          "sf_value": _val(row)} for row in pool.values()],
        league_type=lt, league_size=num_teams,
    )

    def value_fn(pick) -> Optional[dict]:
        pid = str(pick.get("player_id") or "")
        row = pool.get(pid)
        if not row:
            return None
        pos = (pick.get("position")
               or str(row.get("position") or "")).upper()
        if pos not in by_pos_val:
            return None
        value = _val(row)
        vor = max(0.0, value - repl_val.get(pos, 0.0))
        ppg_norm = None
        pv = _ppg(row)
        sc = ppg_scale.get(pos)
        if pv is not None and sc and sc["elite"] > sc["repl"]:
            ppg_norm = _clamp01((pv - sc["repl"]) / (sc["elite"] - sc["repl"]))
        tier = row.get("tier")
        return {
            "value": value, "vor": vor,
            "tier": tier if tier is not None else ps_tier_of(value, thresholds),
            "age": None,
            "rank_change_7d": None,
            "avg_pick": row.get("adp_mean"), "max_val": max_val,
            "ppg_norm": ppg_norm,
        }

    return value_fn


def build_value_fn(draft_type: str, is_sf: bool, num_teams: int):
    """Build a ``value_fn(pick) -> pick-score inputs`` from the live player pool.

    Mirrors the field selection the draft-grader uses (_lp_adp/_lp_ppg): value /
    sf_value, proj_ppg||ppg, per-draft-type ADP, age, rank_change_7d. Derives the
    per-pick VOR (value over positional replacement), tier (drop-based
    thresholds) and ppg_norm (replacement->0, elite->1) from the pool itself, so
    the inputs match what /api/draft-grades feeds compute_pick_score.
    """
    # Import inside the function so `--help` works without booting Flask/DB.
    try:
        from app import _build_league_players_payload  # noqa: WPS433
        payload = _build_league_players_payload(kdef=False) or {}
    except Exception as e:  # no DB/app offline -> empty pool, value_fn returns None
        print(f"[warn] could not build player pool ({e}); no valuations available.",
              file=sys.stderr)
        payload = {}
    players = payload.get("players") or []
    pool = {str(p.get("id")): p for p in players if p.get("id") is not None}

    val_key = "sf_value" if is_sf else "value"

    def _val(d) -> float:
        return float(d.get(val_key) or d.get("value") or 0)

    def _adp(d) -> Optional[float]:
        if draft_type == "rookie":
            a = d.get("sf_rookie_avg_pick") if is_sf else d.get("rookie_avg_pick")
        elif draft_type == "redraft":
            a = d.get("sf_redraft_avg_pick") if is_sf else d.get("redraft_avg_pick")
        else:
            a = d.get("sf_avg_pick") if is_sf else d.get("avg_pick")
        try:
            return float(a) if a is not None else None
        except (TypeError, ValueError):
            return None

    def _ppg(d) -> Optional[float]:
        v = d.get("proj_ppg")
        if v is None:
            v = d.get("ppg")
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    # Effective starters per position anchor the replacement index (SF splits
    # QB, FLEX splits RB/WR) — matching the grader's _ps_starter_counts intent.
    starters = ({"QB": 1.5, "RB": 2.5, "WR": 3.0, "TE": 1.0} if is_sf
                else {"QB": 1.0, "RB": 2.5, "WR": 3.0, "TE": 1.0})

    by_pos_val: dict[str, list] = {"QB": [], "RB": [], "WR": [], "TE": []}
    by_pos_ppg: dict[str, list] = {"QB": [], "RB": [], "WR": [], "TE": []}
    for d in pool.values():
        pos = str(d.get("position") or "").upper()
        if pos in by_pos_val:
            by_pos_val[pos].append(_val(d))
            pv = _ppg(d)
            if pv is not None and pv > 0:
                by_pos_ppg[pos].append(pv)

    repl_val: dict[str, float] = {}
    ppg_scale: dict[str, dict] = {}
    for pos in by_pos_val:
        arr = sorted(by_pos_val[pos], reverse=True)
        if arr:
            idx = max(0, min(int(round(num_teams * starters.get(pos, 1))) - 1, len(arr) - 1))
            repl_val[pos] = arr[idx]
        parr = sorted(by_pos_ppg[pos], reverse=True)
        if parr:
            idx = max(0, min(int(round(num_teams * starters.get(pos, 1))) - 1, len(parr) - 1))
            topn = max(1, min(3, len(parr)))
            ppg_scale[pos] = {"repl": parr[idx], "elite": sum(parr[:topn]) / topn}

    max_val = max((_val(d) for d in pool.values()), default=0.0) or 1.0
    lt = "sf" if is_sf else "1qb"
    thresholds = compute_tier_thresholds(
        [{"position": d.get("position"), "value": _val(d),
          "sf_value": float(d.get("sf_value") or _val(d))} for d in pool.values()],
        league_type=lt, league_size=num_teams,
    )

    def value_fn(pick) -> Optional[dict]:
        pid = str(pick.get("player_id") or "")
        d = pool.get(pid)
        if not d:
            return None
        pos = (pick.get("position") or str(d.get("position") or "")).upper()
        if pos not in by_pos_val:
            return None
        value = _val(d)
        vor = max(0.0, value - repl_val.get(pos, 0.0))
        ppg_norm = None
        pv = _ppg(d)
        sc = ppg_scale.get(pos)
        if pv is not None and sc and sc["elite"] > sc["repl"]:
            ppg_norm = _clamp01((pv - sc["repl"]) / (sc["elite"] - sc["repl"]))
        return {
            "value": value, "vor": vor, "tier": ps_tier_of(value, thresholds),
            "age": d.get("age"),
            "rank_change_7d": d.get("rank_change_7d"),
            "avg_pick": _adp(d), "max_val": max_val, "ppg_norm": ppg_norm,
        }

    return value_fn


def make_value_fn_factory(num_teams: int, season=None):
    """A cached ``factory(is_sf, draft_type) -> value_fn`` for mixed portfolios.

    Each (is_sf, draft_type) combo builds its own valuation basis (value column,
    positional replacement, ADP field, tier thresholds) once, reusing the app's
    memoized player pool underneath. Lets one backtest run correctly grade a mix
    of 1QB/SF and startup/redraft/rookie leagues.

    When ``season`` is given and a draft-era snapshot exists for the
    combo's segment (migration 090), the combo's value_fn is backed by
    the frozen snapshot and the factory records the label ``true`` for
    it in ``factory.labels``; combos without a snapshot keep the live
    pool and the label ``proxy``.
    """
    cache: dict = {}
    labels: dict = {}

    def factory(is_sf: bool, draft_type: str):
        key = (bool(is_sf), str(draft_type))
        if key not in cache:
            snapshot = {}
            if season is not None:
                snapshot = load_segment_snapshot(
                    season, draft_type, bool(is_sf), num_teams)
            if snapshot:
                labels[key] = "true"
                cache[key] = build_snapshot_value_fn(
                    snapshot, draft_type, bool(is_sf), num_teams)
            else:
                labels[key] = "proxy"
                cache[key] = build_value_fn(draft_type, bool(is_sf), num_teams)
        return cache[key]

    factory.labels = labels
    return factory


def _print_inputs_header(factory, season) -> None:
    """Report header naming each segment's input provenance.

    ``true`` = the segment's grades were built from a draft-era
    snapshot (migration 090, frozen at crawl time). ``proxy`` = no
    snapshot exists, so the live pool stood in -- the historical
    behavior, with its known look-ahead limitation. A run is only as
    honest as this header, so it prints before any results.
    """
    labels = getattr(factory, "labels", {}) or {}
    if not labels:
        print("Inputs: proxy (live pool — no draft-era snapshots consulted)\n")
        return
    parts = []
    for (is_sf, dtype) in sorted(labels, key=lambda k: (k[1], k[0])):
        parts.append(f"{dtype} {'SF' if is_sf else '1QB'}: {labels[(is_sf, dtype)]}")
    overall = "true" if all(v == "true" for v in labels.values()) else "proxy"
    print(f"Inputs: {overall} (season {season} segments — {'; '.join(parts)}). "
          "'true' = draft-era snapshot; 'proxy' = live pool.\n")


def _run_multiyear(args, dtype: str, decay=None) -> int:
    """Backtest one draft type against a multi-year outcome.

    ``decay=None`` (the default) lets the loader resolve the per-type
    default (rookie 0.9, startup 0.75); --multiyear-decay overrides it.
    The PRIMARY (gating) label is the points-for percentile; the
    standings-based rank_success outcome is reported as SECONDARY."""
    factory = make_value_fn_factory(args.num_teams, season=args.season)
    samples = []
    for anchor in args.league:
        samples.extend(load_multiyear_samples(
            anchor, args.season, value_fn_factory=factory, draft_types=(dtype,),
            num_teams=args.num_teams, decay=decay))
    if not samples:
        print(f"No {dtype} drafts with enough forward history found. Needs current "
              f"league ID(s) whose previous_league_id chain includes a {dtype} season "
              "with >=2 later completed seasons — and a reachable app/network/DB.")
        return 1
    _print_inputs_header(factory, args.season)
    avg_seasons = sum(s.meta.get("seasons", 0) for s in samples) / len(samples)
    print(f"Loaded {len(samples)} {dtype} teams "
          f"(avg {avg_seasons:.1f} seasons of forward outcome each) "
          f"across {len(set(s.meta.get('league_id') for s in samples))} {dtype} drafts.\n")
    _report_group(f"{dtype} vs multi-year points-for (PRIMARY label)",
                  samples, args.method, seed_type=dtype)
    # Secondary label: same grades vs the rank_success outcome.
    from data_building.draft_grade_backtest import spearman as _spearman, team_avg_ps as _avg_ps
    _gs, _rs = [], []
    for s in samples:
        ro = s.meta.get("rank_outcome")
        if ro is None:
            continue
        g = _avg_ps(s)
        if g is None:
            continue
        _gs.append(g)
        _rs.append(float(ro))
    if _gs:
        print(f"     SECONDARY label (rank_success, standings): shipped {args.method} "
              f"r = {_fmt(_spearman(_gs, _rs))} over {len(_gs)} teams "
              f"(reported only — the points-for label above gates).\n")
    print("Primary outcome = decayed mean of each manager's per-season POINTS-FOR "
          "percentile from the draft year forward (top PF 1.0, last 0.0); decay "
          "resolves per draft type (rookie 0.9, startup 0.75) unless "
          "--multiyear-decay overrides it. rank_success (final standings) is the "
          "secondary label above. A nudge that beats 'base' on the primary label "
          f"is a {dtype}-weight signal that same-season points-for couldn't see.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--league", nargs="+", required=True, metavar="LEAGUE_ID",
                    help="One or more Sleeper league IDs. With --history, pass your "
                         "CURRENT league ID(s) and prior seasons are auto-discovered.")
    ap.add_argument("--season", type=int, required=True,
                    help="Season of the --league IDs (the anchor for --history).")
    ap.add_argument("--history", action="store_true",
                    help="Walk previous_league_id from each --league ID and backtest "
                         "every PRIOR completed season (the anchor season itself is "
                         "excluded - it has no final standings yet).")
    ap.add_argument("--auto-type", action="store_true",
                    help="Detect each league's format (1QB/SF and startup/redraft/"
                         "rookie) from Sleeper and grade it on the right basis. Use "
                         "this for a MIXED portfolio; it overrides --sf/--draft-type.")
    ap.add_argument("--sf", action="store_true",
                    help="Force Superflex valuation for all leagues (ignored with --auto-type).")
    ap.add_argument("--draft-type", default="startup", choices=["startup", "redraft", "rookie"],
                    help="Force draft type for all leagues (ignored with --auto-type).")
    ap.add_argument("--num-teams", type=int, default=12)
    ap.add_argument("--method", default="spearman", choices=["spearman", "pearson"])
    ap.add_argument("--startup-multiyear", action="store_true",
                    help="Grade STARTUP drafts against a multi-year outcome (how each "
                         "manager's team finished across the draft season and every "
                         "later one) instead of noisy same-season points-for. Pass your "
                         "CURRENT --league ID(s); walks the full history itself.")
    ap.add_argument("--rookie-multiyear", action="store_true",
                    help="Same multi-year outcome, for ROOKIE drafts - a rookie class "
                         "pays off in years 2-3, so year-1 points is the wrong yardstick "
                         "(uses a higher forward decay so later seasons count more).")
    ap.add_argument("--multiyear-decay", type=float, default=None,
                    help="Override the multi-year forward decay. Default: resolved "
                         "per draft type in the loader (rookie 0.9, startup 0.75).")
    args = ap.parse_args(argv)

    if args.startup_multiyear:
        return _run_multiyear(args, "startup", decay=args.multiyear_decay)
    if args.rookie_multiyear:
        return _run_multiyear(args, "rookie", decay=args.multiyear_decay)

    league_ids = list(args.league)
    if args.history:
        try:
            from dashboard_services.api import build_league_history_map
        except Exception as e:
            print(f"--history needs a reachable app/network ({e}).", file=sys.stderr)
            return 1
        discovered: list[str] = []
        for anchor in args.league:
            hist = build_league_history_map("sleeper", anchor, args.season) or {}
            # Prior completed seasons only - drop the anchor (in-progress) season.
            for yr, lid in sorted(hist.items()):
                if int(yr) < int(args.season):
                    discovered.append(str(lid))
        # Dedup, preserve order.
        league_ids = list(dict.fromkeys(discovered))
        if not league_ids:
            print("No prior completed seasons found via previous_league_id. "
                  "This may be a first-year league, or the chain isn't set.")
            return 1
        print(f"--history expanded {len(args.league)} current league(s) -> "
              f"{len(league_ids)} prior completed season(s).\n")

    factory = None
    if args.auto_type:
        factory = make_value_fn_factory(args.num_teams, season=args.season)
        samples = load_sleeper_samples(
            league_ids, args.season, value_fn_factory=factory,
            draft_type=args.draft_type, is_sf=args.sf, num_teams=args.num_teams,
            auto_detect=True,
        )
    else:
        snapshot = load_segment_snapshot(
            args.season, args.draft_type, bool(args.sf), args.num_teams)
        if snapshot:
            inputs_label = "true"
            value_fn = build_snapshot_value_fn(
                snapshot, args.draft_type, bool(args.sf), args.num_teams)
        else:
            inputs_label = "proxy"
            value_fn = build_value_fn(args.draft_type, args.sf, args.num_teams)
        samples = load_sleeper_samples(
            league_ids, args.season, value_fn=value_fn,
            draft_type=args.draft_type, is_sf=args.sf, num_teams=args.num_teams,
        )
    if not samples:
        print("No gradeable teams found — check league IDs, network, and DATABASE_URL.")
        return 1

    if factory is not None:
        _print_inputs_header(factory, args.season)
    else:
        print(f"Inputs: {inputs_label} "
              f"({'draft-era snapshot (migration 090)' if inputs_label == 'true' else 'live pool proxy — no draft-era snapshot for this segment'})\n")

    n_picks = sum(len(s.picks) for s in samples)
    print(f"Loaded {len(samples)} teams ({n_picks} graded picks) "
          f"across {len(set(s.meta.get('league_id') for s in samples))} leagues.")
    if args.auto_type:
        sf_n = sum(1 for s in samples if s.meta.get("is_sf"))
        types = {}
        for s in samples:
            types[s.meta.get("draft_type")] = types.get(s.meta.get("draft_type"), 0) + 1
        type_str = ", ".join(f"{k}:{v}" for k, v in sorted(types.items()))
        print(f"Auto-detected: {sf_n} SF / {len(samples) - sf_n} 1QB teams; types [{type_str}].")
    print()

    _report_group("ALL leagues (mixed types share one uniform table — see note)",
                  samples, args.method, seed_type=None)

    # Per-draft-type breakdown: each type uses a different shipped weight table
    # (rookie leans on youth, startup doesn't), so a single uniform sweep across a
    # mixed pool grades against a handicapped baseline. Sweeping WITHIN a type,
    # seeded from THAT type's shipped table, is the apples-to-apples comparison
    # that can actually justify a weight change.
    by_type: dict = {}
    for s in samples:
        by_type.setdefault(s.meta.get("draft_type") or "?", []).append(s)
    if len(by_type) > 1:
        for dtype in sorted(by_type):
            _report_group(f"{dtype} leagues only", by_type[dtype], args.method, seed_type=dtype)

    print("Read: a nudge only counts if it beats that group's 'base' by a clear, "
          "consistent margin. 'base' IS the shipped table for that type, so "
          "base-at-top means the current weights are already best. Fold a real "
          "winner into PS_WEIGHTS AND static/pick_score.js (parity-pinned).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
