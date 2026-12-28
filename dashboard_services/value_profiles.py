"""Descriptive player value profiles (dynasty).

A daily, descriptive-only classification of dynasty assets built from
value-movement patterns, production, role quality/efficiency and the
injury record. No predictive forecasting (dropped by Kaedon as
untrustworthy). Two descriptors per player at most:

  Primary profile (one of): Blue Chip, Prime Core, On the Rise,
    Next Wave, Win-Now Vet, Fading Star, Fading Asset, Rising Mid,
    Bridge, Stash, Steady Piece, Core Priced, Roster Depth,
    Roster Fringe. Kaedon's rule (v2.5): every player with value > 0
    in a format is classified — Roster Fringe is the structural
    catch-all, so a primary is None only for a player with no value,
    who is outside the pool by construction. Traits stay optional.
  Displayed trait (one of, precedence Cliff Edge > Backed Pop /
    Hollow Pop / Injury Dip > Uninsulated > TD-Priced > Priced
    Behind > Roster Trap > Whipsaw; the production forms Due for
    More / TD-Propped / Wildcard are computed into prod_traits only)

Set-and-Forget (top-10 positional scoring, top-6 TE) is COMPUTED and
stored but never displayed (Kaedon ruling, 2026-12-12): as a label it
only restates the PPG rank already visible on the player.

Age is never a reason by itself: it is only an eligibility gate/veto.
Every label needs value level/trend, production level/trend and role
evidence in percentile terms relative to position and format. Decline
gates read the HEALTHY sample (documented injury Exit/Return weeks
removed), so decline measured during or around an injury does not read
as structural decline.

Logic ported faithfully from the validated prototype
(~/workspace/value-profiles-v1, v2.6). Production data sources (the same
stores the site's own API endpoints read):

  - Current values / age / team: player_values via
    load_current_values_from_db() (the /api/league-players pool source)
    for the 1QB pool, plus a direct player_values read for the
    Superflex pool: the loader's WHERE clause filters on value_1qb > 0,
    so a player valued only in Superflex never reaches it. Pools are
    built PER FORMAT (v2.5.1, Kaedon ruling): a player enters a
    format's pool iff his current value in that format is > 0, and each
    format's run uses that format's current values and history series
    throughout. SF current value = COALESCE(calibrated_value_sf,
    value_sf) — the same chain the value-history endpoint scales to —
    never the loader's sf_value, whose final fallback to the 1QB column
    would invent an SF price for a player the SF model never valued.
  - Value history: player_value_history via
    data_building.player_value_history.get_player_value_history
    (the /api/player-value-history source), per format (value_1qb /
    value_sf series from the same rows).
  - Season advanced metrics + positional ranks:
    player_advanced_metrics via get_player_metrics_by_season /
    get_player_metric_ranks (the /api/player-advanced-metrics-trend
    source).
  - Weekly usage + advanced metrics: player_weekly_metrics +
    player_weekly_advanced_metrics (the /api/player-weekly-metrics
    source), merged by week exactly like that endpoint.
  - Injury layer: nflverse weekly injury reports + weekly rosters, the
    same release files data_building.breakout_engine.reconstruction
    already downloads into the cache; schedules from the cached
    per-week schedule JSONs (utils.data_cache.path_week_schedule).

Documented substitutions vs the prototype (see PR body for detail):
  - Payload PPG (pool production ranks) is computed from
    player_weekly_metrics PPR points instead of app.py's internal
    league-players PPG map; both are Sleeper weekly PPR points, the
    weekly-metrics mean is the closest production source available to a
    cron-side compute.
  - The sleeper->GSIS crosswalk is built from the roster files' own
    sleeper_id column plus the inverted nflverse_metrics crosswalk
    (nfl_data_py import_ids); the prototype used DynastyProcess
    db_playerids.csv, the same upstream id family.
  - Schedule/team-week data comes from the site's cached schedule
    JSONs (canon team codes; roster team codes are normalized through
    canon_team to match) instead of nflverse games.csv.

Storage: player_value_profiles table (one row per player per format),
fully rebuilt by each compute run; request paths read it through the
TTL-cached loader below. Rebuild entry point:
data_building.build_value_profiles.run_value_profiles (daily cron step
build_value_profiles, after the calibrated history snapshot).
"""
from __future__ import annotations

import logging
import math
from datetime import date, timedelta

logger = logging.getLogger(__name__)

POSITIONS = ("QB", "RB", "WR", "TE")
STARTER_CUTOFF = {"QB": 12, "RB": 24, "WR": 36, "TE": 12}
# Set-and-Forget scoring-rank cutoffs (healthy-sample PPG rank). Computed
# and stored, never displayed (Kaedon ruling).
SAF_CUTOFF = {"QB": 10, "RB": 10, "WR": 10, "TE": 6}
SAF_MIN_GAMES = 4   # healthy games; the pool-wide production-rank floor

FORMATS = ("1qb", "sf")

TREND_METRICS = [
    "snap_share", "opportunity_share", "target_share", "weighted_target_share",
    "first_read_share", "first_read_tgt_pct", "first_read_pct",
    "goal_line_opp_share", "end_zone_target_rate", "deep_target_rate",
    "rz_opp_share", "rz_target_share", "td_share", "screen_target_rate",
    "expected_tds", "td_over_expected", "boom_rate", "bust_rate",
    "catch_rate", "yards_per_target", "yards_per_carry",
    "yards_after_catch_per_reception", "yac_per_carry",
    "rushing_epa_per_att", "receiving_epa_per_target",
    "rushing_success_rate", "receiving_success_rate",
    "rush_first_down_rate", "rec_first_down_rate",
    "breakaway_percentage", "stuffed_rate",
    "ngs_rush_yards_over_expected_per_att", "rec_broken_tackles_per_reception",
    "passing_epa", "epa_per_play", "cpoe", "success_rate", "sack_rate",
    "pressure_rate_faced", "turnover_worthy_rate", "scramble_rate", "racr",
]

# ---------------------------------------------------------------- helpers
def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def pct_rank(values, v, higher_better=True):
    """Percentile (0-100) of v within values list (excluding None)."""
    vals = [x for x in values if x is not None]
    if v is None or not vals:
        return None
    if higher_better:
        below = sum(1 for x in vals if x < v)
        equal = sum(1 for x in vals if x == v)
    else:
        below = sum(1 for x in vals if x > v)
        equal = sum(1 for x in vals if x == v)
    return 100.0 * (below + 0.5 * equal) / len(vals)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def std(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def trend_pct(last, prior):
    if last is None or prior is None or prior == 0:
        return None
    return 100.0 * (last - prior) / abs(prior)


def _ord(x):
    """Ordinal suffix for reason strings (71st, not 71th)."""
    n = int(round(x))
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}" + {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _fmt_trend(x):
    """Display formatting for trend values in reason strings."""
    return "n/a" if x is None else f"{x:.0f}"


# ================================================================ injury layer
# Ported from the prototype's injury.py. A missed game counts as
# INJURY-missed only when documented: report status Out, roster status
# RES (IR), or Doubtful + inactive + did not play that week. Missed games
# with no injury record are never treated as injury.

def load_injury_data(report_rows, roster_rows, game_rows, xw, seasons):
    """Build the injury data bundle from raw rows.

    report_rows / roster_rows: nflverse injuries / roster_weekly CSV rows
    (dicts, all seasons mixed). game_rows: dicts with season, week,
    home_team, away_team, gameday (date), game_type. xw: sleeper_id ->
    gsis_id crosswalk. seasons: (prior_season, current_season) — the two
    seasons records are built for.
    """
    reports = {}          # (gsis, season, week) -> row
    for r in report_rows:
        if (r.get("game_type") or r.get("season_type")) != "REG":
            continue
        try:
            reports[(r["gsis_id"], int(r["season"]), int(r["week"]))] = r
        except (TypeError, ValueError, KeyError):
            continue
    roster = {}           # (gsis, season, week) -> row
    roster_by_sleeper = {}
    roster_teams = {}     # (gsis, season) -> {week: team}
    for r in roster_rows:
        if r.get("game_type") != "REG":
            continue
        try:
            season = int(r["season"])
            wk = int(r["week"])
        except (TypeError, ValueError, KeyError):
            continue
        if season not in seasons:
            continue
        roster[(r["gsis_id"], season, wk)] = r
        if r.get("sleeper_id"):
            roster_by_sleeper[str(r["sleeper_id"])] = r["gsis_id"]
        roster_teams.setdefault((r["gsis_id"], season), {})[wk] = r["team"]
    games = {}            # (season, team, week) -> date
    team_weeks = {}       # (season, team) -> set(week)
    for r in game_rows:
        if r.get("game_type") != "REG" or not r.get("gameday"):
            continue
        season = int(r["season"])
        if season not in seasons:
            continue
        wk = int(r["week"])
        gd = r["gameday"]
        for team in (r["away_team"], r["home_team"]):
            games[(season, team, wk)] = gd
            team_weeks.setdefault((season, team), set()).add(wk)
    return dict(xw=xw, reports=reports, roster=roster,
                roster_by_sleeper=roster_by_sleeper, roster_teams=roster_teams,
                games=games, team_weeks=team_weeks, seasons=tuple(seasons))


def _group_spells(missed_weeks, team, season, data):
    """Group missed weeks into spells; a 1-week gap that is the team's bye
    (no game that week) does not break a spell."""
    weeks = sorted(missed_weeks)
    if not weeks:
        return []
    gw = data["team_weeks"].get((season, team), set())
    spells = [[weeks[0]]]
    for w in weeks[1:]:
        prev = spells[-1][-1]
        gap = w - prev
        if gap == 1 or (gap == 2 and (prev + 1) not in gw):
            spells[-1].append(w)
        else:
            spells.append([w])
    return spells


def build_record(pid, data):
    """Per-player injury record keyed by site/sleeper id. Returns None if
    the player cannot be resolved to a GSIS id at all (no coverage)."""
    gsis = data["xw"].get(str(pid)) or data["roster_by_sleeper"].get(str(pid))
    if not gsis:
        return None
    rec = dict(gsis=gsis, covered=False, seasons={})
    for season in data["seasons"]:
        teams = data["roster_teams"].get((gsis, season), {})
        team = None
        if teams:
            team = teams[sorted(teams)[len(teams) // 2]]
            rec["covered"] = True
        s = dict(team=team, missed={}, report_rows={})
        for (g, ss, wk), row in data["reports"].items():
            if g == gsis and ss == season:
                s["report_rows"][wk] = dict(
                    status=(row.get("report_status") or "").strip(),
                    practice=(row.get("practice_status") or "").strip(),
                    injury=(row.get("report_primary_injury") or "").strip())
                if s["report_rows"][wk]["status"]:
                    rec["covered"] = True
        for (g, ss, wk), row in data["roster"].items():
            if g == gsis and ss == season and row.get("status") == "RES":
                s["missed"][wk] = "IR (roster RES)"
        rec["seasons"][season] = s
    return rec


def finalize_season(rec, season, played_weeks, data):
    """Fill missed weeks that need the played set (report-Out and
    Doubtful+inactive), group spells, and tag played weeks.
    played_weeks: {week: snap_pct or None}. Mutates and returns the season
    dict with: missed, spells, tags {week: state}, healthy_weeks list."""
    s = rec["seasons"][season]
    gsis = rec["gsis"]
    for wk, row in s["report_rows"].items():
        if row["status"] == "Out":
            s["missed"][wk] = "report Out"
        elif row["status"] == "Doubtful" and wk not in played_weeks:
            rrow = data["roster"].get((gsis, season, wk))
            if rrow is not None and rrow.get("status") == "INA":
                s["missed"][wk] = "Doubtful + inactive, did not play"
    spell_weeks = _group_spells(s["missed"], s["team"], season, data)
    spells = []
    for grp in spell_weeks:
        names = sorted({s["report_rows"][w]["injury"] for w in grp
                        if w in s["report_rows"] and s["report_rows"][w]["injury"]})
        spells.append(dict(weeks=grp, injury=" / ".join(names) if names else None,
                           ir=any(s["missed"][w].startswith("IR") for w in grp)))
    s["spells"] = spells
    # ---- per-week tagging of played weeks ----
    snaps = [v for v in played_weeks.values() if v is not None]
    med = sorted(snaps)[len(snaps) // 2] if snaps else None
    missed_set = set(s["missed"])
    tags = {}
    played_sorted = sorted(played_weeks)
    for i, w in enumerate(played_sorted):
        state = "Healthy"
        row = s["report_rows"].get(w)
        if row and row["status"] in ("Questionable", "Doubtful"):
            state = "Listed"
        # Return: 1st or 2nd played week after a missed spell
        prior_missed = [m for m in missed_set if m < w]
        if prior_missed:
            last_missed = max(prior_missed)
            played_since = sum(1 for pw in played_sorted if last_missed < pw <= w)
            if played_since <= 2 and (w - last_missed) <= 5:
                state = "Return"
        # Exit: snap collapse vs own norm, with a listing that week or a
        # documented spell starting within the next 2 weeks
        snap_v = played_weeks.get(w)
        if state != "Return" and snap_v is not None and med and med > 0 \
                and snap_v <= 0.6 * med and snap_v < 70:
            listed_near = (w in s["report_rows"]) or any(
                (w + k) in missed_set or (w + k) in s["report_rows"]
                and s["report_rows"][w + k]["status"] == "Out" for k in (1, 2))
            if listed_near:
                state = "Exit"
        tags[w] = state
    s["tags"] = tags
    s["healthy_weeks"] = [w for w in played_sorted if tags[w] in ("Healthy", "Listed")]
    s["exit_weeks"] = [w for w in played_sorted if tags[w] == "Exit"]
    s["return_weeks"] = [w for w in played_sorted if tags[w] == "Return"]
    s["listed_weeks"] = [w for w in played_sorted if tags[w] == "Listed"]
    return s


def spell_windows(rec, data, season):
    """Date windows for the current season's spells (for the value-decline
    adjustment): (start_date, end_date or None if the spell is still
    open). The window starts at the exit game's date when an exit week
    directly precedes the spell, and ends 7 days after the return game's
    date."""
    s = rec["seasons"].get(season)
    if not s or not s.get("spells"):
        return []
    team = s["team"]
    out = []
    played = sorted(rec["seasons"][season].get("tags", {}))
    for spell in s["spells"]:
        first = spell["weeks"][0]
        start_wk = first
        for ew in s.get("exit_weeks", []):
            if first - 2 <= ew < first:
                start_wk = ew
        start = data["games"].get((season, team, start_wk))
        ret = [w for w in played if w > spell["weeks"][-1]]
        end = None
        if ret:
            gd = data["games"].get((season, team, ret[0]))
            if gd:
                end = gd + timedelta(days=7)
        out.append((start, end))
    return out


def record_summary(rec, seasons):
    if rec is None:
        return None
    tot_spells, tot_missed, parts = 0, 0, []
    for season in seasons:
        s = rec["seasons"][season]
        tot_spells += len(s.get("spells", []))
        tot_missed += len(s.get("missed", {}))
        for sp in s.get("spells", []):
            wks = sp["weeks"]
            parts.append(f"{season} wks {wks[0]}-{wks[-1]} ({len(wks)} missed"
                         + (f", {sp['injury']}" if sp["injury"] else ", injury not named in report data")
                         + (", IR" if sp["ir"] else "") + ")")
    return dict(gsis=rec["gsis"], covered=rec["covered"], spells_2526=tot_spells,
                missed_2526=tot_missed, spells_text="; ".join(parts))


# ================================================================ features
# Raw input shapes (the same shapes the site's API endpoints return):
#   pool: [{id, name, position, team, age, value, historical{trend_feats}}]
#         where "value" is the format's current value.
#   payload_by_id: {id: {id, position, ppg, ppg_games}} for production ranks.
#   raw[pid]: {"vh": {"history": [{as_of_date, value, value_1qb, value_sf}]},
#              "tr": {"series": {metric: [{season, value, rank, count}]}},
#              "wk": {"weeks": [...]}, "wk25": {"weeks": [...]}}
#         wk = current-season weekly rows, wk25 = prior-season rows.

def build_features(pool, raw, payload_by_id, inj_data, *, value_key="value_1qb"):
    PRI, CUR = inj_data["seasons"]
    # ---- cross-sectional value ranks at sampled dates (LOCF) ----
    all_dates = sorted({row["as_of_date"] for p in pool
                        for row in ((raw[p["id"]].get("vh") or {}).get("history") or [])})
    if not all_dates:
        raise ValueError("no value history returned for any pool player")
    latest = all_dates[-1]
    # sample weekly + endpoints
    sampled = all_dates[::7]
    if sampled[-1] != latest:
        sampled.append(latest)
    series = {}   # pid -> {date: value}
    for p in pool:
        hist = (raw[p["id"]].get("vh") or {}).get("history") or []
        s = {}
        for r in hist:
            v = r.get(value_key)
            if v is None and value_key == "value_1qb":
                v = r.get("value")
            if v is not None:
                s[r["as_of_date"]] = fnum(v)
        series[p["id"]] = s
    # LOCF value at each sampled date
    locf = {p["id"]: {} for p in pool}
    for p in pool:
        pid, s = p["id"], series[p["id"]]
        last_v, keys = None, sorted(s.keys())
        ki = 0
        for d in sampled:
            while ki < len(keys) and keys[ki] <= d:
                last_v = s[keys[ki]]
                ki += 1
            locf[pid][d] = last_v
    # positional ranks at each sampled date
    rank_at = {p["id"]: {} for p in pool}
    for d in sampled:
        for pos in POSITIONS:
            # Ties on the LOCF value break on the player's CURRENT
            # value, then name, then id -- never on the id alone.
            # Sorting (value, id) tuples descending handed the top
            # tied rank to the largest id, so a 0-value player whose
            # id is "9999" won a top-28 positional rank over every
            # other player tied at ~0 (the Will Levis path into the
            # value categories' On the Rise gate, Dec 2026 audit).
            members = [p for p in pool
                       if p["position"] == pos
                       and locf[p["id"]][d] is not None]
            ranked = sorted(
                members,
                key=lambda p: (locf[p["id"]][d],
                               fnum(p.get("value")) or 0.0,
                               str(p.get("name") or ""), str(p["id"])),
                reverse=True)
            for i, p in enumerate(ranked):
                rank_at[p["id"]][d] = i + 1

    # Best-of OVERALL value rank at each sampled date, both
    # formats, LOCF: each player's peak standing over the stored
    # history (peak_bovr), the input the value categories' peak
    # floor reads. The series are built from the history rows'
    # own format fields, not value_key -- the peak read is
    # best-of by design, like the classifier's current rank, so
    # it is the same whichever format this run is scoring.
    # Ranks are computed over this run's pool, the universe
    # every rank in this module is read against.
    def _series_for(key, fallback=None):
        out = {}
        for p in pool:
            hist = (raw[p["id"]].get("vh") or {}).get("history") or []
            s = {}
            for r in hist:
                v = r.get(key)
                if v is None and fallback:
                    v = r.get(fallback)
                if v is not None:
                    s[r["as_of_date"]] = fnum(v)
            out[p["id"]] = s
        return out

    def _locf_all(s):
        out, last_v, keys, ki = {}, None, sorted(s.keys()), 0
        for d in sampled:
            while ki < len(keys) and keys[ki] <= d:
                last_v = s[keys[ki]]
                ki += 1
            out[d] = last_v
        return out

    _peak_locf = [
        {p["id"]: _locf_all(s[p["id"]]) for p in pool}
        for s in (_series_for("value_1qb", "value"),
                  _series_for("value_sf"))
    ]
    peak_bovr = {}
    for d in sampled:
        for vals in _peak_locf:
            members = [p for p in pool if vals[p["id"]][d]]
            ranked = sorted(
                members,
                key=lambda p: (vals[p["id"]][d],
                               fnum(p.get("value")) or 0.0,
                               str(p.get("name") or ""), str(p["id"])),
                reverse=True)
            for i, p in enumerate(ranked):
                pid = p["id"]
                if pid not in peak_bovr or i + 1 < peak_bovr[pid]:
                    peak_bovr[pid] = i + 1

    y, m, dd = map(int, latest.split("-"))
    latest_date = date(y, m, dd)

    def window_dates(days):
        start = (latest_date - timedelta(days=days)).isoformat()
        return [d for d in sampled if d >= start]
    d180, d90 = window_dates(180), window_dates(90)
    # early window: sampled dates 180..60 days ago (prior-arrival / tenure use)
    _lo = (latest_date - timedelta(days=180)).isoformat()
    _hi = (latest_date - timedelta(days=60)).isoformat()
    d_early = [d for d in sampled if _lo <= d <= _hi]

    # ---- production positional ranks from the full payload ----
    prod_pool = [x for x in payload_by_id.values()
                 if x.get("position") in POSITIONS and fnum(x.get("ppg")) is not None
                 and (fnum(x.get("ppg_games")) or 0) >= 3]
    ppg_rank, ppg_pct = {}, {}
    for pos in POSITIONS:
        grp = sorted([x for x in prod_pool if x["position"] == pos],
                     key=lambda z: -fnum(z["ppg"]))
        vals = [fnum(x["ppg"]) for x in grp]
        for i, x in enumerate(grp):
            ppg_rank[x["id"]] = i + 1
            ppg_pct[x["id"]] = pct_rank(vals, fnum(x["ppg"]))

    feats = {}
    coverage = {}
    for p in pool:
        pid, pos = p["id"], p["position"]
        s = series[pid]
        cur = fnum(p.get("value"))
        dates_sorted = sorted(s.keys())
        first_date = dates_sorted[0] if dates_sorted else None
        hist_days = (latest_date - date(*map(int, first_date.split("-")))).days if first_date else 0

        def val_days_ago(days):
            target = (latest_date - timedelta(days=days)).isoformat()
            cand = [d for d in dates_sorted if d <= target]
            return s[cand[-1]] if cand else None
        v30, v90, v180 = val_days_ago(30), val_days_ago(90), val_days_ago(180)

        def chg(a):
            return (100.0 * (cur - a) / a) if (a and cur is not None) else None
        peak = max([v for v in s.values() if v is not None], default=None)
        # weekly % change volatility over 180d sampled points
        wvals = [locf[pid][d] for d in d180]
        wpcts = [100.0 * (b - a) / a for a, b in zip(wvals, wvals[1:]) if a and b is not None]
        ranks180 = [rank_at[pid][d] for d in d180 if rank_at[pid].get(d) is not None]
        ranks90 = [rank_at[pid][d] for d in d90 if rank_at[pid].get(d) is not None]
        ranks_early = [rank_at[pid][d] for d in d_early if rank_at[pid].get(d) is not None]

        # ---- season trend metrics (prior vs current) ----
        # Adapter shape: series[(metric, season)] = value, with the
        # positional rank/count for the same key in ranks/counts; the
        # percentile is derived from rank/count exactly as the trend
        # endpoint's consumers compute it.
        trd = raw[pid].get("tr") or {}
        tr_series = trd.get("series") or {}
        tr_ranks = trd.get("ranks") or {}
        tr_counts = trd.get("counts") or {}

        def tmet(metric, season):
            # fnum at the boundary, like every other input family in
            # this builder: production trend values come from numeric
            # columns, which psycopg returns as Decimal, and Decimal
            # arithmetic against float constants raises TypeError
            # downstream (the 2026-12-13 build crash in
            # classify_trait's TD-Propped share).
            v = fnum(tr_series.get((metric, season)))
            if v is None:
                return None, None
            r_ = fnum(tr_ranks.get((metric, season)))
            c_ = fnum(tr_counts.get((metric, season)))
            return v, (100.0 * (1 - (r_ - 1) / c_) if r_ and c_ else None)
        tm = {}
        for metric in TREND_METRICS:
            # Store EVERY season the trend data carries (the series reach
            # back to a player's rookie year) — the Fading Star tenure
            # gate and the Next Wave prior-arrival veto read prior seasons.
            seasons_seen = {s for (m, s) in tr_series if m == metric}
            for season in sorted(seasons_seen | {PRI, CUR}):
                v, pc = tmet(metric, season)
                tm[(metric, season)] = v
                tm[(metric, season, "pct")] = pc
                if season in (PRI, CUR):
                    key = f"{metric}@{season}"
                    coverage[key] = coverage.get(key, 0) + (1 if v is not None else 0)

        # ---- weekly current + prior season ----
        wk = (raw[pid].get("wk") or {}).get("weeks") or []
        wk = sorted([w for w in wk if fnum(w.get("ppr_pts")) is not None or fnum(w.get("snap_pct")) is not None],
                    key=lambda w: w.get("week") or 0)
        wk25 = (raw[pid].get("wk25") or {}).get("weeks") or []
        wk25 = sorted([w for w in wk25 if fnum(w.get("ppr_pts")) is not None or fnum(w.get("snap_pct")) is not None],
                      key=lambda w: w.get("week") or 0)

        # ---- injury record + per-week tags ----
        # Healthy sample = played weeks excluding Exit and Return weeks
        # (Listed-but-played weeks stay in). When a player has no injury
        # coverage (no GSIS resolution), his rows are unadjusted — no
        # injury window is ever invented.
        irec = build_record(pid, inj_data)
        if irec is not None:
            pmap = {int(w["week"]): fnum(w.get("snap_pct")) for w in wk if w.get("week") is not None}
            pmap25 = {int(w["week"]): fnum(w.get("snap_pct")) for w in wk25 if w.get("week") is not None}
            finalize_season(irec, CUR, pmap, inj_data)
            finalize_season(irec, PRI, pmap25, inj_data)

        def flavor_rows(rows, season):
            if irec is None:
                return rows
            hw = set(irec["seasons"][season].get("healthy_weeks", []))
            return [w for w in rows if w.get("week") is not None and int(w["week"]) in hw]
        wk_h = flavor_rows(wk, CUR)
        wk25_h = flavor_rows(wk25, PRI)

        games = len([w for w in wk_h if fnum(w.get("ppr_pts")) is not None])
        games_raw = len([w for w in wk if fnum(w.get("ppr_pts")) is not None])
        games_pri_h = len([w for w in wk25_h
                           if fnum(w.get("ppr_pts")) is not None])
        pts = [fnum(w.get("ppr_pts")) for w in wk_h]
        ppg_w = mean(pts)
        cv = (std(pts) / ppg_w) if (std(pts) is not None and ppg_w) else None

        def split_trend(key, pct_change=True):
            vals = [fnum(w.get(key)) for w in wk_h]
            vals = [v for v in vals if v is not None]
            if len(vals) < 6:
                return None
            last = mean(vals[-4:])
            prior = mean(vals[-8:-4]) if len(vals) >= 8 else mean(vals[:-4])
            return trend_pct(last, prior) if pct_change else (last - prior)
        snap_tr = split_trend("snap_pct", pct_change=False)
        wopr_tr = split_trend("wopr")
        frs_tr = split_trend("first_read_share")
        wopr_weeks = len([w for w in wk_h if fnum(w.get("wopr")) is not None])
        xfp_tr = split_trend("expected_ppr")
        ppg_tr = split_trend("ppr_pts")
        opp_tr = split_trend("touches") if pos != "QB" else split_trend("pass_att")
        xfp_g = mean([fnum(w.get("expected_ppr")) for w in wk_h])
        fpoe_g = mean([fnum(w.get("ppr_over_expected")) for w in wk_h])
        # Split-half expected-vs-actual gap on the healthy sample (weeks
        # carrying both values, in week order) — the Due for More
        # sustainability read: is the gap still open in the recent half,
        # or has it already closed?
        _xr = [(fnum(w.get("expected_ppr")) - fnum(w.get("ppr_pts"))) for w in wk_h
               if fnum(w.get("expected_ppr")) is not None and fnum(w.get("ppr_pts")) is not None]
        _half = len(_xr) // 2
        due_h1 = mean(_xr[:_half]) if _half >= 2 else None
        due_h2 = mean(_xr[_half:]) if len(_xr) - _half >= 2 else None

        def opp_sum(rows):
            return sum([(fnum(w.get("carries")) or 0) + (fnum(w.get("targets")) or 0) for w in rows]) \
                if pos != "QB" else sum([(fnum(w.get("pass_att")) or 0) + (fnum(w.get("carries")) or 0) for w in rows])
        season_opp = opp_sum(wk)          # raw sample (composites / Next Wave)
        season_opp_h = opp_sum(wk_h)      # healthy sample (injury-aware gates)
        # unrealized air yards / game (WR/TE): intended air yds on targets - receiving yards
        uay = None
        if pos in ("WR", "TE"):
            tot = 0.0
            n = 0
            for w in wk_h:
                iay, tg, ry = fnum(w.get("ngs_avg_intended_air_yards")), fnum(w.get("targets")), fnum(w.get("rec_yards"))
                if iay is not None and tg and ry is not None:
                    tot += max(iay * tg - ry, 0.0)
                    n += 1
            uay = (tot / n) if n >= 6 else None

        # ---- season aggregates per sample (raw / healthy) ----
        def season_agg(rows):
            p_ = [fnum(w.get("ppr_pts")) for w in rows]
            mp = mean(p_)
            return dict(ppg=mp, snap=mean([fnum(w.get("snap_pct")) for w in rows]),
                        recent=mean([fnum(w.get("ppr_pts")) for w in rows[-8:]]) if rows else None)
        agg_cur_raw, agg_cur_h = season_agg(wk), season_agg(wk_h)
        agg_pri_raw, agg_pri_h = season_agg(wk25), season_agg(wk25_h)
        # ---- role quality on the healthy sample ----
        # The season share metrics in the trend data are full-season
        # aggregates (his total / team total over EVERY team game), so
        # a player who missed games is read on a denominator that
        # includes games he never played in: the role leg taxes
        # availability, not role (Davante Adams: season target_share
        # 11.2% vs ~21-24% in the weeks he actually played; his role
        # never changed). Rebuild each role metric over the healthy
        # weekly sample -- the same sample the production legs read:
        # ratio-of-sums where the weekly rows carry both sides of the
        # share, volume-weighted mean of the weekly rate otherwise.
        # Percent scale, matching the season metrics. Red-zone shares
        # have no weekly source and keep the season read downstream.
        def _rsum(rows, key):
            vals = [fnum(w.get(key)) for w in rows]
            return (sum(v for v in vals if v is not None)
                    if any(v is not None for v in vals) else None)

        def _wmean(rows, key, wkey):
            num = den = 0.0
            for w in rows:
                v, wt = fnum(w.get(key)), fnum(w.get(wkey))
                if v is not None and wt:
                    num += v * wt
                    den += wt
            if den > 0:
                return num / den
            return mean([fnum(w.get(key)) for w in rows])

        _tg_h = _rsum(wk_h, "targets")
        _car_h = _rsum(wk_h, "carries")
        _tpa_h = _rsum(wk_h, "w_team_pass_att")
        _snaps_h = _rsum(wk_h, "snaps")
        _tsnaps_h = _rsum(wk_h, "team_snaps")
        roleq_h = {
            "snap_share": (100.0 * _snaps_h / _tsnaps_h
                           if (_snaps_h is not None and _tsnaps_h) else None),
            "target_share": (100.0 * _tg_h / _tpa_h
                             if (_tg_h is not None and _tpa_h) else
                             mean([fnum(w.get("target_share")) for w in wk_h])),
            "opportunity_share": (100.0 * (_car_h + _tg_h) / _tsnaps_h
                                  if (_car_h is not None and _tg_h is not None
                                      and _tsnaps_h) else None),
            "weighted_target_share": _wmean(wk_h, "weighted_target_share",
                                            "w_league_pass_att"),
            "first_read_share": _wmean(wk_h, "first_read_share", "w_targets"),
            "goal_line_opp_share": _wmean(wk_h, "goal_line_opp_share",
                                          "w_team_gl_opps"),
            "end_zone_target_rate": _wmean(wk_h, "end_zone_target_rate",
                                           "w_targets"),
            "deep_target_rate": _wmean(wk_h, "deep_target_rate", "w_targets"),
        }
        # opportunity-weighted weekly efficiency-family means per sample
        FAMW = {"rushing_epa_per_att": "carries", "rushing_success_rate": "carries",
                "rush_first_down_rate": "carries", "breakaway_percentage": "carries",
                "stuffed_rate": "carries", "ngs_rush_yards_over_expected_per_att": "carries",
                "yac_per_carry": "carries", "receiving_epa_per_target": "targets",
                "receiving_success_rate": "targets", "rec_first_down_rate": "targets",
                "racr": "targets", "yards_after_catch_per_reception": "receptions",
                "epa_per_play": "w_dropbacks", "cpoe": "pass_att", "success_rate": "w_dropbacks",
                "sack_rate": "w_dropbacks", "turnover_worthy_rate": "w_dropbacks"}

        def fam_means(rows):
            out = {}
            for metric, _dir in EFF_METRICS_WEEKLY[pos]:
                wkey = FAMW[metric]
                num = den = 0.0
                for w in rows:
                    v = fnum(w.get(metric))
                    wt = fnum(w.get(wkey))
                    if wt is None and pos == "QB":
                        wt = (fnum(w.get("pass_att")) or 0) + (fnum(w.get("carries")) or 0) or None
                    if v is not None and wt:
                        num += v * wt
                        den += wt
                out[metric] = (num / den) if den >= 10 else None
            return out
        fam_h = {PRI: fam_means(wk25_h), CUR: fam_means(wk_h)}
        fam_raw = {PRI: fam_means(wk25), CUR: fam_means(wk)}
        # ---- value-decline injury adjustment ----
        # Value drops inside a documented Out/IR spell window are injury
        # context, not structural decline — unless value kept falling after
        # the return window closed (>= -10% post-return counts again).
        val_inj = dict(explained=False, note=None, inj_drop=None, post_chg=None)
        if irec is not None:
            wins = spell_windows(irec, inj_data, CUR)
            if wins:
                def val_at(dt):
                    if dt is None:
                        return None
                    cand = [d for d in dates_sorted if d <= dt.isoformat()]
                    return s[cand[-1]] if cand else None
                drops = []
                for (st, en) in wins:
                    v0, v1 = val_at(st), (val_at(en) if en else cur)
                    if v0 and v1 is not None:
                        drops.append(100.0 * (v1 - v0) / v0)
                post = None
                if wins[-1][1] is not None:
                    ve = val_at(wins[-1][1])
                    if ve and cur is not None:
                        post = 100.0 * (cur - ve) / ve
                val_inj["inj_drop"] = min(drops) if drops else None
                val_inj["post_chg"] = post
                # An injury only explains a decline to the extent the
                # asset was stable BEFORE the spell. The old read was a
                # hard cliff at -15% pre-spell: an asset 14.9% off its
                # peak when the spell started was excused in full, one
                # at -16.3% (Maye) not at all, though the two pictures
                # are the same. The graduated read: the fraction of
                # the spell drop the injury can account for is full at
                # -10% pre-spell, fades linearly to none at -30%, and
                # the boolean "explained" now means the injury
                # accounts for at least half of it.
                pre_frac = 1.0
                if wins and wins[0][0] is not None:
                    st0 = wins[0][0].isoformat()
                    prior = [s[d] for d in dates_sorted if d < st0 and s[d] is not None]
                    v_start = val_at(wins[0][0])
                    if prior and v_start:
                        pre_drop = 100.0 * (v_start - max(prior)) / max(prior)
                        val_inj["pre_drop"] = pre_drop
                        if pre_drop <= -30:
                            pre_frac = 0.0
                        elif pre_drop < -10:
                            pre_frac = (pre_drop + 30.0) / 20.0
                _material = (val_inj["inj_drop"] is not None
                             and val_inj["inj_drop"] <= -12
                             and (post is None or post >= -10))
                val_inj["explained_frac"] = pre_frac if _material else 0.0
                if _material and pre_frac >= 0.5:
                    val_inj["explained"] = True
                    val_inj["note"] = (f"value {val_inj['inj_drop']:.0f}% across a documented injury spell"
                                       + (f"; post-return {post:+.0f}%" if post is not None
                                          else "; spell still open at latest snapshot"))
        # Within-season role erosion — first-4 vs last-4 HEALTHY weeks
        # snap share (season averages hide a late-season role collapse;
        # healthy weeks only, so an injury/bye dip cannot fake erosion)
        _sv = [fnum(w.get("snap_pct")) for w in wk_h if fnum(w.get("snap_pct")) is not None]
        snap_ws_drop = (mean(_sv[:4]) - mean(_sv[-4:])) if len(_sv) >= 8 else None
        # Last-4 healthy weeks' snap mean — the CURRENT role level, for
        # the Cliff Edge recency test (a season-over-season decline the
        # player has already reversed late-season is not current).
        snap_last4_h = mean(_sv[-4:]) if len(_sv) >= 4 else None
        # Weekly snap-share volatility on the healthy sample — the
        # role-stability leg of the insulation commitment read (a role
        # that swings week to week is not a committed role).
        snap_cv_h = (std(_sv) / mean(_sv)) if (std(_sv) is not None and mean(_sv)) else None
        # Value-path measures over the last 180d of sampled (weekly)
        # LOCF values: peak-to-trough range relative to the median
        # level, winsorized weekly-change dispersion (raw weekly %
        # changes explode on near-zero bases, so each weekly change is
        # capped at +/-150% before the std), the count of +/-10% ~30d
        # swings, and positional-rank range (a scale-free mobility
        # read). The Whipsaw composite and the sharp-move thresholds
        # read these.
        _nn = [v for v in wvals if v is not None]
        vrange180 = ((max(_nn) - min(_nn)) / median(_nn)) if (len(_nn) >= 6 and median(_nn)) else None
        vol180w = std([max(-150.0, min(150.0, c)) for c in wpcts]) if wpcts else None
        swings30 = (sum(1 for i in range(len(_nn) - 4)
                        if _nn[i] and abs(100.0 * (_nn[i + 4] - _nn[i]) / _nn[i]) >= 10)
                    if len(_nn) >= 6 else None)
        rankrange180 = (max(ranks180) - min(ranks180)) if len(ranks180) >= 6 else None
        # Value shape vs the player's own established level — median
        # value over the first 60 days of the window (his pre-dip
        # baseline in this data), the window trough, and where the
        # current value sits relative to both. A rise out of a deep
        # trough back TOWARD (not beyond) the established level is a
        # recovery shape; a rise to new highs above it is a surge shape.
        _vals60 = [s[d] for d in dates_sorted[:60] if s[d] is not None]
        _allv = [s[d] for d in dates_sorted if s[d] is not None]
        est_level = median(_vals60) if _vals60 else None
        trough_v = min(_allv) if _allv else None
        recov_shape = (est_level is not None and cur is not None and trough_v is not None
                       and trough_v <= 0.85 * est_level and cur <= 1.10 * est_level)
        inj_sum = record_summary(irec, (PRI, CUR))
        inj_detail = None
        if irec is not None:
            inj_detail = {str(ss): dict(missed=sorted(irec["seasons"][ss].get("missed", {})),
                                        spells=irec["seasons"][ss].get("spells", []),
                                        exit=irec["seasons"][ss].get("exit_weeks", []),
                                        ret=irec["seasons"][ss].get("return_weeks", []),
                                        listed=irec["seasons"][ss].get("listed_weeks", []))
                          for ss in (PRI, CUR)}

        feats[pid] = dict(
            id=pid, name=p["name"], position=pos, team=p.get("team"),
            age=fnum(p.get("age")), value=cur,
            cur_season=CUR, pri_season=PRI,
            value_rank=rank_at[pid].get(latest), ppg_rank=ppg_rank.get(pid),
            ppg_pct=ppg_pct.get(pid), ppg=fnum(p.get("ppg")),
            ppg_games=fnum(p.get("ppg_games")),
            hist_days=hist_days, chg30=chg(v30), chg90=chg(v90), chg180=chg(v180),
            val_90d_ago=v90, peak_bovr=peak_bovr.get(pid),
            peak=peak, off_peak=(100.0 * (cur - peak) / peak) if (peak and cur is not None) else None,
            vol180=std(wpcts), best_rank=min(ranks180) if ranks180 else None,
            sustain_top6=(sum(1 for r in ranks180 if r <= 6) / len(ranks180)) if ranks180 else None,
            sustain_top12=(sum(1 for r in ranks180 if r <= 12) / len(ranks180)) if ranks180 else None,
            best_rank_early=min(ranks_early) if ranks_early else None,
            frac_top12_early=(sum(1 for r in ranks_early if r <= 12) / len(ranks_early)) if ranks_early else None,
            rank_90ago=ranks90[0] if ranks90 else None,
            tm=tm, games=games, ppg_w=ppg_w, cv=cv,
            snap_tr=snap_tr, wopr_tr=wopr_tr, frs_tr=frs_tr, wopr_weeks=wopr_weeks,
            xfp_tr=xfp_tr, ppg_tr=ppg_tr, opp_tr=opp_tr,
            xfp_g=xfp_g, fpoe_g=fpoe_g, season_opp=season_opp, uay_g=uay,
            due_h1=due_h1, due_h2=due_h2,
            games_raw=games_raw, games_pri_h=games_pri_h,
            season_opp_h=season_opp_h,
            ppg_cur_raw=agg_cur_raw["ppg"], ppg_cur_h=agg_cur_h["ppg"],
            tot_cur_raw=sum(v for v in (fnum(w.get("ppr_pts")) for w in wk) if v is not None),
            tot_cur_h=sum(v for v in (fnum(w.get("ppr_pts")) for w in wk_h) if v is not None),
            ppg_pri_raw=agg_pri_raw["ppg"], ppg_pri_h=agg_pri_h["ppg"],
            recent_cur_raw=agg_cur_raw["recent"], recent_cur_h=agg_cur_h["recent"],
            snap_h=agg_cur_h["snap"], snap_pri_h=agg_pri_h["snap"],
            snap_cur_raw=agg_cur_raw["snap"], snap_pri_raw=agg_pri_raw["snap"],
            ppg_decay_h=trend_pct(agg_cur_h["ppg"], agg_pri_h["ppg"]),
            fam_h=fam_h, fam_raw=fam_raw,
            val_inj_explained=val_inj["explained"], val_inj_note=val_inj["note"],
            val_inj_drop=val_inj["inj_drop"], val_post_chg=val_inj["post_chg"],
            val_inj_frac=val_inj.get("explained_frac") or 0.0,
            roleq_h=roleq_h,
            val_pre_drop=val_inj.get("pre_drop"),
            inj=inj_sum, inj_detail=inj_detail, snap_ws_drop=snap_ws_drop,
            snap_last4_h=snap_last4_h, snap_cv_h=snap_cv_h,
            vrange180=vrange180, vol180w=vol180w, swings30=swings30,
            rankrange180=rankrange180,
            est_level=est_level, trough_v=trough_v, recov_shape=recov_shape,
            draft_pick=((p.get("historical") or {}).get("trend_feats") or {}).get("nfl_draft_pick"),
        )
    return feats, coverage, latest


# ------------------------------------------------------- composites
EFF_METRICS = {
    "RB": [("rushing_epa_per_att", 1), ("rushing_success_rate", 1), ("rush_first_down_rate", 1),
           ("breakaway_percentage", 1), ("stuffed_rate", -1), ("ngs_rush_yards_over_expected_per_att", 1),
           ("yac_per_carry", 1), ("receiving_epa_per_target", 1), ("yards_per_target", 1)],
    "WR": [("receiving_epa_per_target", 1), ("receiving_success_rate", 1), ("rec_first_down_rate", 1),
           ("yards_per_target", 1), ("catch_rate", 1), ("yards_after_catch_per_reception", 1), ("racr", 1)],
    "TE": [("receiving_epa_per_target", 1), ("receiving_success_rate", 1), ("rec_first_down_rate", 1),
           ("yards_per_target", 1), ("catch_rate", 1), ("yards_after_catch_per_reception", 1), ("racr", 1)],
    "QB": [("epa_per_play", 1), ("cpoe", 1), ("success_rate", 1), ("sack_rate", -1),
           ("turnover_worthy_rate", -1)],
}
# Weekly-available efficiency family (healthy composites). Subset of
# EFF_METRICS that the weekly-metrics feed actually carries per week:
# yards_per_target and catch_rate are season-only in the trend data and
# are therefore not in the healthy weekly family.
EFF_METRICS_WEEKLY = {
    "RB": [("rushing_epa_per_att", 1), ("rushing_success_rate", 1), ("rush_first_down_rate", 1),
           ("breakaway_percentage", 1), ("stuffed_rate", -1), ("ngs_rush_yards_over_expected_per_att", 1),
           ("yac_per_carry", 1), ("receiving_epa_per_target", 1), ("yards_after_catch_per_reception", 1)],
    "WR": [("receiving_epa_per_target", 1), ("receiving_success_rate", 1), ("rec_first_down_rate", 1),
           ("yards_after_catch_per_reception", 1), ("racr", 1)],
    "TE": [("receiving_epa_per_target", 1), ("receiving_success_rate", 1), ("rec_first_down_rate", 1),
           ("yards_after_catch_per_reception", 1), ("racr", 1)],
    "QB": [("epa_per_play", 1), ("cpoe", 1), ("success_rate", 1), ("sack_rate", -1),
           ("turnover_worthy_rate", -1)],
}
ROLEQ_METRICS = {
    "RB": ["opportunity_share", "weighted_target_share", "rz_opp_share", "goal_line_opp_share", "target_share"],
    "WR": ["weighted_target_share", "first_read_share", "target_share", "rz_target_share",
           "end_zone_target_rate", "deep_target_rate"],
    "TE": ["weighted_target_share", "first_read_share", "target_share", "rz_target_share",
           "end_zone_target_rate", "deep_target_rate"],
    "QB": ["snap_share"],
}


def composites(feats):
    if not feats:
        return
    _any = next(iter(feats.values()))
    PRI, CUR = _any["pri_season"], _any["cur_season"]
    for pos in POSITIONS:
        grp = [f for f in feats.values() if f["position"] == pos]
        # cross-sectional percentiles for metrics whose trend rank is missing
        # (every season present in the trend data, not just prior/current)
        all_seasons = sorted({k[1] for f in grp for k in f["tm"]
                              if isinstance(k, tuple) and len(k) == 2})
        for season in all_seasons:
            for metric in {m for m, _ in EFF_METRICS[pos]} | set(ROLEQ_METRICS[pos]):
                vals = [f["tm"].get((metric, season)) for f in grp]
                for f in grp:
                    if f["tm"].get((metric, season, "pct")) is None:
                        f["tm"][(metric, season, "pct")] = pct_rank(vals, f["tm"].get((metric, season)))
        # Raw efficiency composite for EVERY season (the tenure /
        # prior-arrival gates read prior seasons), the count of prior
        # seasons spent as an established starter, and multi-family
        # efficiency decay (how many efficiency families fell >= 10 pct
        # points prior -> current, direction-adjusted).
        for f in grp:
            f["eff_seasons"] = {}
            for season in all_seasons:
                pcts = []
                for metric, direction in EFF_METRICS[pos]:
                    pc = f["tm"].get((metric, season, "pct"))
                    if pc is not None:
                        pcts.append(pc if direction == 1 else 100.0 - pc)
                if pcts:
                    f["eff_seasons"][season] = mean(pcts)
            snap_thr = 85 if pos == "QB" else 55
            f["starter_seasons_prior"] = sum(
                1 for s in all_seasons
                if isinstance(s, int) and s < CUR
                and (lambda v: v is not None and (v * 100 if v <= 1.5 else v) >= snap_thr)(
                    f["tm"].get(("snap_share", s))))
            dec = 0
            both = 0
            for metric, direction in EFF_METRICS[pos]:
                p25 = f["tm"].get((metric, PRI, "pct"))
                p26 = f["tm"].get((metric, CUR, "pct"))
                if p25 is not None and p26 is not None:
                    both += 1
                    a25 = p25 if direction == 1 else 100.0 - p25
                    a26 = p26 if direction == 1 else 100.0 - p26
                    if a26 <= a25 - 10:
                        dec += 1
            f["fam_decay_n"] = dec
            f["fam_both_n"] = both
        # UAY percentile
        vals = [f["uay_g"] for f in grp]
        for f in grp:
            f["uay_pct"] = pct_rank(vals, f["uay_g"])
        for f in grp:
            for season in (PRI, CUR):
                pcts = []
                for metric, direction in EFF_METRICS[pos]:
                    pc = f["tm"].get((metric, season, "pct"))
                    if pc is not None:
                        pcts.append(pc if direction == 1 else 100.0 - pc)
                raw_eff = mean(pcts)
                # shrinkage toward 50 by opportunities (current season
                # only; prior uses raw)
                if season == CUR and raw_eff is not None:
                    k = 75 if pos != "QB" else 200
                    w = (f["season_opp"] or 0) / ((f["season_opp"] or 0) + k)
                    f["eff_pct"] = 50 + (raw_eff - 50) * w
                    f["eff_raw"] = raw_eff
                elif season == PRI:
                    f["eff_pct_pri"] = raw_eff
            rq = [f["tm"].get((m, CUR, "pct")) for m in ROLEQ_METRICS[pos]]
            f["roleq_pct"] = mean([x for x in rq if x is not None])
            f["eff_decay"] = (f["eff_pct"] - f["eff_pct_pri"]) if (f.get("eff_pct") is not None and f.get("eff_pct_pri") is not None) else None
        # ---- role quality re-read on the healthy sample ----
        # The season aggregates above dilute every share by games
        # missed (see build_features' roleq_h), so the percentile
        # read taxes availability at every position, not just QB
        # (pool-wide at RB/WR/TE, median roleq falls 76 -> 64 -> 55
        # across the 0 / 3-5 / 6+ missed-games buckets on identical
        # per-game roles). Percentile the healthy-sample values
        # instead, per metric, falling back to the season percentile
        # for metrics with no weekly source (red-zone shares) and
        # for players with no healthy value.
        for metric in ROLEQ_METRICS[pos]:
            hvals = [(f.get("roleq_h") or {}).get(metric) for f in grp]
            for f in grp:
                hv = (f.get("roleq_h") or {}).get(metric)
                f.setdefault("roleq_h_pct", {})[metric] = (
                    pct_rank(hvals, hv) if hv is not None else None)
        for f in grp:
            if pos == "QB" and f.get("snap_h") is not None:
                # A QB's snap share needs no percentile: the share
                # itself IS the role quality on a 0-100 scale (100 =
                # every snap when he plays, ~55 = timeshare, ~50 =
                # cameo). Percentiling it manufactures spread among
                # equals -- entrenched starters compress into
                # 0.95-1.00, so blowout rests and one-game cameos at
                # 1.00 scattered them from the 26th to the 100th
                # percentile on identical roles. Read the healthy
                # share raw, shrunk toward neutral 50 by healthy
                # opportunity volume exactly like eff_pct (k=200).
                w = (f["season_opp_h"] or 0) / ((f["season_opp_h"] or 0) + 200)
                f["roleq_pct"] = 50 + (f["snap_h"] - 50) * w
                continue
            pcts = []
            for m in ROLEQ_METRICS[pos]:
                hp = (f.get("roleq_h_pct") or {}).get(m)
                pcts.append(hp if hp is not None
                            else f["tm"].get((m, CUR, "pct")))
            hmean = mean([x for x in pcts if x is not None])
            if hmean is not None:
                f["roleq_pct"] = hmean
    # ---- healthy efficiency composites (weekly, opportunity-weighted)
    # + production flavors (rank / percentile / recent percentile /
    # points over replacement) computed separately on the raw and
    # healthy samples.
    for pos in POSITIONS:
        grp = [f for f in feats.values() if f["position"] == pos]
        for season in (PRI, CUR):
            for metric, _d in EFF_METRICS_WEEKLY[pos]:
                vals = [f["fam_h"][season].get(metric) for f in grp]
                for f in grp:
                    f.setdefault("hfam_pct", {})[(metric, season)] = \
                        pct_rank(vals, f["fam_h"][season].get(metric))
        for f in grp:
            f["eff_h"] = {}
            for season in (PRI, CUR):
                pcts = []
                for metric, direction in EFF_METRICS_WEEKLY[pos]:
                    pc = f["hfam_pct"].get((metric, season))
                    if pc is not None:
                        pcts.append(pc if direction == 1 else 100.0 - pc)
                if pcts:
                    f["eff_h"][season] = mean(pcts)
            raw_h = f["eff_h"].get(CUR)
            if raw_h is not None:
                k = 75 if pos != "QB" else 200
                w = (f["season_opp_h"] or 0) / ((f["season_opp_h"] or 0) + k)
                f["eff_pct_h"] = 50 + (raw_h - 50) * w
            else:
                f["eff_pct_h"] = None
            f["eff_decay_h"] = (f["eff_h"][CUR] - f["eff_h"][PRI]) \
                if (CUR in f["eff_h"] and PRI in f["eff_h"]) else None
            dec = 0
            for metric, direction in EFF_METRICS_WEEKLY[pos]:
                p25 = f["hfam_pct"].get((metric, PRI))
                p26 = f["hfam_pct"].get((metric, CUR))
                if p25 is not None and p26 is not None:
                    a25 = p25 if direction == 1 else 100.0 - p25
                    a26 = p26 if direction == 1 else 100.0 - p26
                    if a26 <= a25 - 10:
                        dec += 1
            f["fam_decay_h_n"] = dec
        for smp, pkey, rkey, gkey in (("raw", "ppg_cur_raw", "recent_cur_raw", "games_raw"),
                                      ("h", "ppg_cur_h", "recent_cur_h", "games")):
            elig = [f for f in grp if f[pkey] is not None and (f[gkey] or 0) >= 4]
            ranked = sorted(elig, key=lambda z: -z[pkey])
            vals = [f[pkey] for f in elig]
            idx = STARTER_CUTOFF[pos] + 12
            repl = ranked[idx][pkey] if len(ranked) > idx else (sorted(vals)[len(vals) // 4] if vals else None)
            rvals = [f[rkey] for f in elig]
            for f in grp:
                f[f"prod_rank_{smp}"] = (ranked.index(f) + 1) if f in ranked else None
                f[f"prod_pct_{smp}"] = pct_rank(vals, f[pkey]) if f in ranked else None
                f[f"recent_pct_{smp}"] = pct_rank(rvals, f[rkey]) if f in ranked else None
                f[f"por_{smp}"] = (f[pkey] - repl) if (f in ranked and repl is not None) else None
    # value volatility positional medians
    for pos in POSITIONS:
        vols = [f["vol180"] for f in feats.values() if f["position"] == pos and f["vol180"] is not None]
        med = sorted(vols)[len(vols) // 2] if vols else None
        for f in feats.values():
            if f["position"] == pos:
                f["vol_med"] = med
    # TD-over-expected positional percentile (TD-Propped reads it; the
    # raw surplus means different things in different pools — the WR
    # distribution is tight, the QB distribution is wide)
    for pos in POSITIONS:
        grp = [f for f in feats.values() if f["position"] == pos]
        tvals = [f["tm"].get(("td_over_expected", CUR)) for f in grp]
        for f in grp:
            f["tdoe_pct"] = pct_rank(tvals, f["tm"].get(("td_over_expected", CUR)))
    # Prior-season healthy-sample PPG rank within position (the Fading
    # Star QB role path reads a fall OUT of the starter band between
    # seasons; eligibility mirrors the healthy flavors: a prior-season
    # healthy PPG exists).
    for pos in POSITIONS:
        grp = [f for f in feats.values() if f["position"] == pos]
        elig = [f for f in grp if f.get("ppg_pri_h") is not None]
        ranked = sorted(elig, key=lambda z: -z["ppg_pri_h"])
        for f in grp:
            f["prod_rank_pri_h"] = (ranked.index(f) + 1) if f in ranked else None
    # Expected-production standing: percentile of healthy-sample
    # xFP/game within position (eligible: >= 6 healthy games). The
    # value-side traits price the player against THIS standing.
    for pos in POSITIONS:
        grp = [f for f in feats.values() if f["position"] == pos]
        elig = [f for f in grp if f.get("xfp_g") is not None and (f.get("games") or 0) >= 6]
        vals = [f["xfp_g"] for f in elig]
        for f in grp:
            f["xfp_pct"] = pct_rank(vals, f.get("xfp_g")) if f in elig else None
    # Value-path volatility composite (Whipsaw reads it): mean of the
    # positional percentiles of winsorized weekly-change dispersion,
    # peak-to-trough range, +/-10% 30d swing count, and rank range;
    # requires >= 3 of the 4 components.
    for pos in POSITIONS:
        grp = [f for f in feats.values() if f["position"] == pos]
        for key, out in (("vol180w", "volw_pct"), ("vrange180", "vrange_pct"),
                         ("swings30", "swings_pct"), ("rankrange180", "rankrange_pct")):
            vals = [f.get(key) for f in grp]
            for f in grp:
                f[out] = pct_rank(vals, f.get(key))
        for f in grp:
            parts = [f.get(k) for k in ("volw_pct", "vrange_pct", "swings_pct", "rankrange_pct")]
            parts = [x for x in parts if x is not None]
            f["vvol_pct"] = mean(parts) if len(parts) >= 3 else None
    # Healthy opportunity volume percentile (per healthy game) — the
    # opportunity leg of the insulation commitment read.
    for pos in POSITIONS:
        grp = [f for f in feats.values() if f["position"] == pos]
        og = [(f["season_opp_h"] / f["games"]) if (f.get("season_opp_h") is not None and f.get("games")) else None
              for f in grp]
        for i, f in enumerate(grp):
            f["opp_h_pct"] = pct_rank(og, og[i])
    # Sharp-move detection thresholds: the pool's own p90 / p10 of 90d
    # value change within position (a move is sharp relative to what
    # his position's prices normally do, not relative to a raw %).
    for pos in POSITIONS:
        grp = [f for f in feats.values() if f["position"] == pos]
        c90 = sorted(f["chg90"] for f in grp if f.get("chg90") is not None)
        hi = c90[min(len(c90) - 1, int(0.90 * len(c90)))] if c90 else None
        lo = c90[min(len(c90) - 1, int(0.10 * len(c90)))] if c90 else None
        for f in grp:
            f["chg90_hi"] = hi
            f["chg90_lo"] = lo


# ------------------------------------------------------- classification
AGE_RUNWAY = {"QB": 30.9, "RB": 25.9, "WR": 27.9, "TE": 28.9}     # Blue Chip gate
AGE_PAST_PRIME = {"QB": 32.5, "RB": 27.5, "WR": 29.5, "TE": 29.5}  # Win-Now Vet gate
AGE_CLIFF = {"QB": 34.5, "RB": 28.5, "WR": 30.5, "TE": 30.5}       # Cliff Edge risk A
AGE_WAVE = {"QB": 28.9, "RB": 25.9, "WR": 26.9, "TE": 27.9}        # Next Wave gate


def snap(f, season=None):
    if season is None:
        season = f["cur_season"]
    v = f["tm"].get(("snap_share", season))
    return v * 100 if (v is not None and v <= 1.5) else v


def had_arrived(f):
    """Prior-arrival test (Next Wave veto): the player has ALREADY been
    a top-tier asset before this window, so a current role surge is a
    rebound, not a pre-breakout. Arrival is evidenced either by value
    (sustained top-12 positional value in the 180-60d-ago window) or by
    production (top-tier efficiency composite >= 65 with a starter's
    snap share in any prior season in the trend history)."""
    CUR = f["cur_season"]
    if (f.get("best_rank_early") is not None and f["best_rank_early"] <= 12
            and f.get("frac_top12_early") is not None and f["frac_top12_early"] >= 0.30):
        return "value"
    snap_thr = 85 if f["position"] == "QB" else 55
    for s, ev in (f.get("eff_seasons") or {}).items():
        if isinstance(s, int) and s < CUR and ev is not None and ev >= 65:
            sn = snap(f, s)
            if sn is not None and sn >= snap_thr:
                return "production"
    return None


def cap_score(pick):
    """Draft-capital tier score (insulation): the team's sunk
    investment, tiered by pick. Missing pick (undrafted in the data)
    scores 15 — the lowest investment there is."""
    if pick is None:
        return 15.0
    if pick <= 32:
        return 90.0
    if pick <= 64:
        return 75.0
    if pick <= 100:
        return 60.0
    if pick <= 150:
        return 45.0
    if pick <= 250:
        return 30.0
    return 15.0


def classify(f):
    pos = f["position"]
    CUR, PRI = f["cur_season"], f["pri_season"]
    age, vr, pr = f["age"], f["value_rank"], f["ppg_rank"]
    snap_cur, snap_pri = snap(f), snap(f, PRI)
    secure = (snap_cur is not None and snap_cur >= (85 if pos == "QB" else 55))
    reasons = {}

    # --- Fading Star (most specific: decline overrides) ---
    # ALL decline dimensions must fire, on the healthy sample. The
    # tenure gate asserts an ESTABLISHED star is fading: a peak resting
    # on a single prior season as a starter is a breakout/hype peak, and
    # its correction is not a star fading. Established = starter-level
    # snap share in >= 2 seasons before the current season.
    was_elite = (f["best_rank"] is not None and f["best_rank"] <= 8)
    if not was_elite and snap(f, PRI) is not None:
        o_pri = f["tm"].get(("opportunity_share", PRI, "pct")) or f["tm"].get(("snap_share", PRI, "pct"))
        was_elite = (o_pri is not None and o_pri >= 95 and vr is not None and vr >= 20)
    # "Was elite" also = sustained top-12 positional value in the early
    # window (180-60d ago). A starter-tier star held for months is a
    # star even if his single best week ranked 9-12, not top-8.
    was_elite = was_elite or (f.get("best_rank_early") is not None and f["best_rank_early"] <= 12
                              and f.get("frac_top12_early") is not None and f["frac_top12_early"] >= 0.30)
    value_declining = (f["off_peak"] is not None and f["off_peak"] <= -30) and \
                      (f["chg180"] is not None and f["chg180"] <= -12)
    # Decline gates fire on the HEALTHY sample. Production decline =
    # healthy weekly efficiency decay plus a healthy production fall
    # (healthy PPG trend within the season, or healthy PPG down >= 10%
    # season over season, or PPG rank already below starter level).
    # Role decline = healthy-weeks snap share, not the season aggregate
    # that counts missed weeks as zeros. Value decline inside a
    # documented spell window is injury context and does not count.
    prod_declining = (f.get("eff_decay_h") is not None and f["eff_decay_h"] <= -10) and \
                     ((f["ppg_tr"] is not None and f["ppg_tr"] <= -12)
                      or (f.get("ppg_decay_h") is not None and f["ppg_decay_h"] <= -10)
                      or (pr is not None and pr > STARTER_CUTOFF[pos]))
    # Production can also decline through VOLUME/ROLE while per-touch
    # efficiency holds: healthy PPG down >= 15% season over season, with
    # the role gate below independently confirming a role decline.
    if (f.get("ppg_decay_h") is not None and f["ppg_decay_h"] <= -15):
        prod_declining = True
    role_declining = (f.get("snap_h") is not None and f.get("snap_pri_h") is not None
                      and f["snap_h"] <= f["snap_pri_h"] - 5)
    # Role decline can also be WITHIN-season: erosion = first-4 vs
    # last-4 healthy snap drop >= 8 pts, OR the late trend pair (snap
    # trend <= -6 pts AND opportunity trend <= -15%). Healthy weeks
    # only, so injury/bye dips cannot fake this.
    ws = f.get("snap_ws_drop")
    ws_erode = (ws is not None and ws >= 8) or \
               ((f["snap_tr"] is not None and f["snap_tr"] <= -6)
                and (f["opp_tr"] is not None and f["opp_tr"] <= -15))
    role_declining = role_declining or ws_erode
    if f.get("val_inj_explained"):
        value_declining = False
    # QB role path: the snap legs are structurally blind at QB. A
    # quarterback keeps taking ~every snap until he is benched, so his
    # snap share does not fall when his play does. The QB role decline
    # reads through production rank instead: a fall from a top-12
    # healthy-PPG season (prior) to below the starter band (current)
    # IS the role decline at this position. (Non-QB roles genuinely do
    # shrink, so the snap legs stay for them.)
    _qb_role_path = False
    if pos == "QB":
        _pr_pri, _pr_cur = f.get("prod_rank_pri_h"), f.get("prod_rank_h")
        if _pr_pri is not None and _pr_pri <= 12 and _pr_cur is not None \
                and _pr_cur > STARTER_CUTOFF[pos]:
            role_declining = True
            _qb_role_path = True
    tenure_ok = (f.get("starter_seasons_prior") or 0) >= 2
    if was_elite and value_declining and prod_declining and role_declining and tenure_ok:
        def _r(x, nd=0):
            return None if x is None else round(float(x), nd)
        why = (f"was #{f['best_rank']} positional value; now {f['off_peak']:.0f}% off peak, "
               f"chg90 {f['chg90']:.0f}%, eff decay {_r(f['eff_decay'])}, "
               f"snap {_r(snap_pri)}->{_r(snap_cur)}, "
               f"prior starter seasons {f.get('starter_seasons_prior')}")
        why += (f" | healthy-sample: eff decay {_r(f.get('eff_decay_h'))}, "
                f"healthy PPG decay {_r(f.get('ppg_decay_h'), 1)}%, "
                f"healthy snap {_r(f.get('snap_pri_h'))}->{_r(f.get('snap_h'))}, "
                f"within-season snap drop (first4->last4 healthy) {_r(f.get('snap_ws_drop'), 1)}")
        if f.get("inj"):
            why += f" | injury record: {f['inj']['spells_text'] or 'no documented spell'}"
        if _qb_role_path:
            why += (f" | role decline read through production rank (a QB's snap share does not "
                    f"fall when his play does): healthy PPG rank #{f.get('prod_rank_pri_h')} in the "
                    f"prior season -> #{f.get('prod_rank_h')} in the current season")
        reasons["why"] = why
        return "Fading Star", reasons

    # --- Blue Chip ---
    if (vr is not None and vr <= 5 and f["sustain_top6"] is not None and f["sustain_top6"] >= 0.75
            and f["sustain_top12"] is not None and f["sustain_top12"] >= 0.90
            and pr is not None and pr <= (6 if pos == "TE" else 8)
            and secure and (f["roleq_pct"] is None or f["roleq_pct"] >= 60)
            and (f["vol180"] is None or f["vol_med"] is None or f["vol180"] <= f["vol_med"] * 1.1)
            and age is not None and age <= AGE_RUNWAY[pos] and f["hist_days"] >= 150):
        reasons["why"] = (f"value rank #{vr}, top-6 in {f['sustain_top6']*100:.0f}% of last 180d, "
                          f"PPG rank #{pr}, snap {snap_cur:.0f}%, age {age}")
        return "Blue Chip", reasons

    # --- Win-Now Vet (production-first; production-vs-value gap drives) ---
    # Production is the headline evidence, measured on the healthy
    # sample: production rank inside the starter cutoff, PPG percentile
    # >= 75, recent-window (last 8 healthy games) percentile >= 60,
    # points over replacement >= a positional floor, and a
    # production-vs-value gap >= 10 — in positional spots OR in
    # percentile points of the positional pool (10 spots is ~24% of the
    # 41-man TE/QB pool but only ~10% of the WR pool; percentile points
    # price the discount in pool share, the position-fair unit).
    # Efficiency is only a separator vs Fading Star: not collapsed
    # (healthy eff pct >= 40), unless production is top-tier (pct
    # >= 90), where >= 25 cannot block. TD inflation vs xFP is NOTED in
    # the reason, never a silent block.
    prod_rank = f.get("prod_rank_h")
    prod_pct = f.get("prod_pct_h")
    recent_pct = f.get("recent_pct_h")
    por = f.get("por_h")
    gap_p = (vr - prod_rank) if (vr is not None and prod_rank is not None) else None
    por_min = {"QB": 3.0, "RB": 1.5, "WR": 1.5, "TE": 1.0}[pos]
    eff_flavor = f.get("eff_pct_h")
    eff_ok = (eff_flavor is not None
              and (eff_flavor >= 40 or ((prod_pct or 0) >= 90 and eff_flavor >= 25)))
    prod_ok = (prod_rank is not None and prod_rank <= STARTER_CUTOFF[pos]
               and (prod_pct or 0) >= 75 and (recent_pct or 0) >= 60
               and por is not None and por >= por_min)
    gap_pct = ((prod_pct - f["value_pct"])
               if (prod_pct is not None and f.get("value_pct") is not None) else None)
    gap_ok = (gap_p is not None and gap_p >= 10) or \
             (gap_pct is not None and gap_pct >= 10)
    # Surge cap: a 90d rise > +50% means the discount is gone — UNLESS
    # the rise is a recovery (documented Out/IR spell in the record AND
    # a rise out of a deep trough back toward, not beyond, his
    # established level) or a rebound (current value still >= 10% below
    # his established level: the rise has not taken price to new
    # territory, whether or not the preceding dip was an injury).
    recovery_ok = (f.get("recov_shape")
                   and f.get("inj") and (f["inj"].get("spells_2526") or 0) >= 1)
    level_ok = (f.get("est_level") is not None
                and f.get("value") is not None
                and f["value"] <= 0.90 * f["est_level"])
    surge_ok = (f["chg90"] is None or f["chg90"] <= 50 or recovery_ok or level_ok)
    if (gap_ok and age is not None and age >= AGE_PAST_PRIME[pos]
            and prod_ok and eff_ok and surge_ok):
        why = (f"production first: healthy-sample PPG {f['ppg_cur_h']:.1f} "
               f"(rank #{prod_rank}, pct {prod_pct:.0f}), recent-8 pct {recent_pct:.0f}, "
               f"POR {por:+.1f}; value rank #{vr} (gap {gap_p} spots / "
               f"{gap_pct:.0f} pct pts); age {age}; "
               f"efficiency separator pct {eff_flavor:.0f}")
        if recovery_ok and f["chg90"] is not None and f["chg90"] > 50:
            why += (f" | value +{f['chg90']:.0f}%/90d reads as injury recovery, not a surge: "
                    f"documented spell(s) in record, trough {f['trough_v']:.0f} vs established "
                    f"level {f['est_level']:.0f}, current {f['value']:.0f} back at that level")
        elif level_ok and f["chg90"] is not None and f["chg90"] > 50:
            why += (f" | value +{f['chg90']:.0f}%/90d is a rebound, not a surge: current value "
                    f"{f['value']:.0f} is still {100.0 * (f['est_level'] - f['value']) / f['est_level']:.0f}% below "
                    f"his established level {f['est_level']:.0f} (median, first 60d of window), "
                    f"the rise has not taken price to new territory")
        if f.get("fpoe_g") is not None and f["fpoe_g"] > 2.5:
            why += (f" | note: production runs {f['fpoe_g']:+.1f}/g over xFP "
                    f"(TD-inflated vs expected, noted, production still headline)")
        reasons["why"] = why
        return "Win-Now Vet", reasons

    # --- Prime Core ---
    near_high = (f["off_peak"] is not None and f["off_peak"] >= -15) or (f["chg90"] is not None and f["chg90"] >= -5)
    # A slow slide is not instability: a top-12 value asset whose 180d
    # change is >= -15% (a dip, not a fall) still reads as prime even if
    # the last 90d dipped more than 5%.
    near_high = near_high or (vr is not None and vr <= 12
                              and f["chg180"] is not None and f["chg180"] >= -15)
    # Prime-window ceiling: "Prime Core" asserts a player IN his prime
    # with a multi-year runway. The ceiling is the module's own
    # past-prime age per position (the same line the Win-Now Vet gate
    # uses from the other side, so the two profiles partition the
    # elite-producer space by age with no gap and no overlap). Past the
    # ceiling, an elite producer falls through to the Win-Now Vet /
    # Fading Star tests — age alone still earns him nothing there.
    prime_age_ok = (age is not None and age < AGE_PAST_PRIME[pos])
    if (vr is not None and vr <= 12 and pr is not None and pr <= 12 and secure
            and (f["roleq_pct"] is None or f["roleq_pct"] >= 50) and near_high and prime_age_ok):
        reasons["why"] = f"value rank #{vr}, PPG rank #{pr}, snap {snap_cur:.0f}%, {f['off_peak']:.0f}% off peak"
        return "Prime Core", reasons

    # --- On the Rise ---
    backing = sum(1 for t, thr in ((f["xfp_tr"], 10), (f["wopr_tr"], 10), (f["ppg_tr"], 10)) if t is not None and t >= thr) \
        + (1 if f["snap_tr"] is not None and f["snap_tr"] >= 4 else 0)
    flat_veto = all((t is None or t <= 0) for t in (f["xfp_tr"], f["snap_tr"], f["ppg_tr"]))
    # Prime-window ceiling: a past-prime player's value rising is a
    # rebound; the vet-side profiles are where he is read. The ceiling
    # is the same partition line as Prime Core's, so the stage profiles
    # partition by career stage with no gap and no overlap.
    rise_age_ok = (age is not None and age < AGE_PAST_PRIME[pos])
    if (f["chg90"] is not None and f["chg90"] >= 12 and backing >= 2 and not flat_veto
            and (f["chg30"] is None or f["chg30"] >= -5) and rise_age_ok):
        reasons["why"] = (f"value +{f['chg90']:.0f}% in 90d; xFP trend {_fmt_trend(f['xfp_tr'])}, "
                          f"WOPR trend {_fmt_trend(f['wopr_tr'])}, snap trend {_fmt_trend(f['snap_tr'])}, "
                          f"PPG trend {_fmt_trend(f['ppg_tr'])}")
        return "On the Rise", reasons

    # --- Next Wave ---
    signals = []
    if f["snap_tr"] is not None and f["snap_tr"] >= 7:
        signals.append(f"snap +{f['snap_tr']:.0f}pts late-season")
    if f["xfp_g"] is not None and f["ppg_w"] is not None and f["games"] >= 6 and (f["xfp_g"] - f["ppg_w"]) >= 2.0:
        signals.append(f"xFP {f['xfp_g']:.1f} vs actual {f['ppg_w']:.1f}")
    frs = f["tm"].get(("first_read_share", CUR, "pct"))
    if frs is not None and frs >= 70 and snap_cur is not None and snap_cur < 62:
        signals.append(f"first-read share pct {frs:.0f} on {snap_cur:.0f}% snaps")
    epa_t = f["tm"].get(("receiving_epa_per_target", CUR, "pct")) if pos != "RB" else \
        f["tm"].get(("rushing_epa_per_att", CUR, "pct"))
    if epa_t is not None and epa_t >= 72 and 25 <= (f["season_opp"] or 0) <= 110:
        signals.append(f"per-touch EPA pct {epa_t:.0f} on {f['season_opp']:.0f} opps")
    if pos in ("WR", "TE") and f.get("uay_pct") is not None and f["uay_pct"] >= 75 and f["games"] >= 6:
        signals.append(f"unrealized air yds/g pct {f['uay_pct']:.0f}")
    gl = f["tm"].get(("goal_line_opp_share", CUR, "pct"))
    if gl is not None and gl >= 70:
        signals.append(f"goal-line share pct {gl:.0f}")
    dp = f["draft_pick"]
    if dp is not None and dp <= 64 and f["snap_tr"] is not None and f["snap_tr"] >= 3:
        signals.append(f"draft pick #{dp} + snap rising")
    flat_role = (f["snap_tr"] is None or f["snap_tr"] <= 0) and (f["xfp_tr"] is None or f["xfp_tr"] <= 0)
    value_low = (vr is not None and vr > 12) or (f.get("value_pct") is not None and f["value_pct"] <= 65)
    # Prior-arrival veto: Next Wave means PRE-breakout. A player who
    # already arrived once is rebounding, not emerging.
    arrived = had_arrived(f)
    if (age is not None and age <= AGE_WAVE[pos] and vr is not None and value_low
            and (pr is None or pr > STARTER_CUTOFF[pos]) and len(signals) >= 2 and not flat_role
            and f["games"] >= 4 and not arrived):
        reasons["why"] = "; ".join(signals[:3]) + f" | value rank #{vr}, PPG rank #{pr}"
        return "Next Wave", reasons

    # --- Mid/bottom primaries ---
    # The six stage profiles above all describe elite or producer
    # arcs; most of the pool matches none of them. These tiers give
    # the pool's middle and bottom the same treatment: market-value
    # descriptors, production as evidence, age only as a gate. They
    # run AFTER Next Wave by construction, so they can never steal a
    # player an established profile claims. Precedence among the new
    # tiers: decline first (the strongest, most decision-relevant
    # signal), then rise, then present production, then pedigree,
    # then stability, then the bottom band.
    vpct = f.get("value_pct")
    prodr_h = f.get("prod_rank_h")
    ppct_h = f.get("prod_pct_h")
    gh = f.get("games") or 0
    _tr = " / ".join(x for x in (
        f"{f['chg90']:+.0f}% over 90d" if f["chg90"] is not None else None,
        f"{f['chg180']:+.0f}% over 180d" if f["chg180"] is not None else None) if x)

    # --- Fading Asset ---
    # Fading Star's sibling for the never-elite. Fading Star's
    # was-elite gate leaves a starter who was merely good with no home
    # when he declines, and that cluster is the single largest shape
    # among the unlabeled. Gates: tenure as a STARTER in >= 1 prior
    # season (a role fact — a one-off value spike is a price fact and
    # cannot qualify a player), price falling hard (180d <= -25% or
    # 90d <= -35%), healthy-sample PPG down >= 10% season over season,
    # production now below the starter band, on >= 6 healthy games.
    # Sustained-elite players are EXCLUDED on a stricter line than
    # Fading Star's was-elite (best-ever <= 5, or top-12 held >= 50%
    # of the early window): a true star's fade belongs to Fading Star
    # or to no label, never to the mid tier. Injury-explained value
    # falls do not count, exactly as in Fading Star. No snap/role leg:
    # at this level the decline claim is price + production; role loss
    # is Fading Star's completeness test, not this tier's.
    _sustained_elite = (f["best_rank"] is not None and f["best_rank"] <= 5) or \
        (f.get("best_rank_early") is not None and f["best_rank_early"] <= 12
         and f.get("frac_top12_early") is not None and f["frac_top12_early"] >= 0.50)
    _val_falling = (f["chg180"] is not None and f["chg180"] <= -25) or \
                   (f["chg90"] is not None and f["chg90"] <= -35)
    if (not _sustained_elite and (f.get("starter_seasons_prior") or 0) >= 1
            and not f.get("val_inj_explained")
            and vpct is not None and 25 <= vpct <= 85 and _val_falling
            and f.get("ppg_decay_h") is not None and f["ppg_decay_h"] <= -10
            and prodr_h is not None and prodr_h > STARTER_CUTOFF[pos]
            and gh >= 6):
        reasons["why"] = (f"was a starter ({f.get('starter_seasons_prior')} prior starter season(s)) "
                          f"but never an elite asset; healthy-sample PPG {f['ppg_decay_h']:+.0f}% season "
                          f"over season to rank #{prodr_h}, price {_tr} at the {_ord(vpct)} value percentile")
        return "Fading Asset", reasons

    # --- Rising Mid ---
    # A corroborated price rise below the On the Rise bar. The
    # boundary between the two tiers is the support leg: On the Rise
    # requires >= 2 of the four trend series improving >= 10%. Rising
    # Mid also accepts ONE improving trend alongside a real production
    # level (healthy PPG percentile >= 60), or an elite production
    # level alone (>= 85) — the shape where the rise is carried by
    # what he IS producing while the trend series, which need a
    # prior-period base that rookies and role-changers lack, have not
    # corroborated it yet. No age gate: this is a trajectory tier, not
    # a career-stage tier (a player aged out of On the Rise by its
    # prime-window ceiling can still be rising).
    _sup = backing >= 2 or (backing >= 1 and ppct_h is not None and ppct_h >= 60) \
        or (ppct_h is not None and ppct_h >= 85)
    if (f["chg90"] is not None and f["chg90"] >= 20 and _sup
            and f["chg30"] is not None and f["chg30"] >= -10
            and vpct is not None and vpct <= 88 and gh >= 4):
        reasons["why"] = (f"price {f['chg90']:+.0f}% over 90d, corroborated (trend backing "
                          f"{backing}/4, healthy PPG at the {_ord(ppct_h) if ppct_h is not None else 'n/a'} "
                          f"percentile); a real rise that has not met the On the Rise bar")
        return "Rising Mid", reasons

    # --- Bridge ---
    # Starter-level production NOW at a price that says the market
    # does not count him as an asset. Distinct from Win-Now Vet: that
    # profile is a DISCOUNT on high-end production (healthy PPG
    # percentile >= 75, a >= 10-spot/percentile production-vs-value
    # gap, past-prime age). Bridge production is merely starter-level
    # (percentile >= 55) and the price test is a LEVEL, not a gap:
    # value percentile <= 65, or <= 75 when age at the edge of the
    # past-prime line makes the discount structural. The age branch
    # uses past-prime MINUS ONE, not two: at RB the minus-2 line is
    # mid-prime and caught a featured back holding starter-band
    # production at a flat price — a Steady Piece, not a bridge. In
    # both branches the price must not exceed his production
    # standing: a player priced ABOVE what he produces is priced as
    # an asset whatever his age.
    _price_leg = vpct is not None and ppct_h is not None and vpct <= ppct_h and (
        vpct <= 65 or (age is not None and age >= AGE_PAST_PRIME[pos] - 1 and vpct <= 75))
    if (prodr_h is not None and prodr_h <= STARTER_CUTOFF[pos]
            and ppct_h is not None and ppct_h >= 55 and gh >= 5 and _price_leg):
        reasons["why"] = (f"starter-level production now (healthy PPG rank #{prodr_h}, "
                          f"{_ord(ppct_h)} percentile) at {_ord(vpct)}-percentile value; "
                          f"he produces, but he is not an asset")
        return "Bridge", reasons

    # --- Stash ---
    # Price held by pedigree and situation while production has not
    # arrived: day-1/day-2 draft capital (pick <= 100 — a team's sunk
    # investment is the objective form of "pedigree"), young (within
    # a year of the Next Wave age line), production at or below the
    # positional median or not yet measurable, and NOT featured when
    # healthy (below the insulation featured lines QB 90 / RB 62 /
    # WR 78 / TE 72, or barely on the field). Arrival guards: a
    # PRODUCTION arrival vetoes whenever there is any current-season
    # evidence to re-judge him by (at zero healthy games there is
    # nothing to re-judge: the price is a pure pedigree hold through
    # an absence; at even one game with a collapsed price the bottom
    # band gets its say), and a VALUE-path arrival vetoes too, UNLESS
    # the player has never banked a starter season and has barely
    # played (a one-game debut priced top-12 by hype has not arrived
    # at anything, while an established star's identical price shape
    # is an arrived player on an injury absence). An established
    # producer is not a stash either (banked starter seasons + a real
    # current sample). The tier also has a price CEILING (85th
    # percentile): a stash is a cheap hold; a player already priced
    # in the core band is priced as a core asset, and core-priced
    # players who miss the core gates are the residue, not stashes.
    _feat = {"QB": 90, "RB": 62, "WR": 78, "TE": 72}[pos]
    _arrived_stash = (arrived == "production" and gh > 0) or (
        arrived == "value"
        and not ((f.get("starter_seasons_prior") or 0) == 0 and gh < 6))
    _lowprod = ppct_h is None or ppct_h <= 50
    _notfeat = f.get("snap_h") is None or f["snap_h"] < _feat or gh <= 3
    _not_established = (f.get("starter_seasons_prior") or 0) == 0 or gh <= 6
    if (f.get("draft_pick") is not None and f["draft_pick"] <= 100
            and age is not None and age <= AGE_WAVE[pos] + 1.0
            and not _arrived_stash and _lowprod and _notfeat and _not_established
            and vpct is not None and 28 <= vpct <= 85):
        reasons["why"] = (f"priced on pedigree (pick #{f['draft_pick']}) at the {_ord(vpct)} value "
                          f"percentile with minimal production so far "
                          f"({'no measurable healthy sample' if ppct_h is None else 'healthy PPG at the ' + _ord(ppct_h) + ' percentile'}); "
                          f"the price is the pedigree and the situation, not the output")
        return "Stash", reasons

    # --- Steady Piece ---
    # The roster's working middle: mid value, flex-level production,
    # a real role, and a FLAT price. The value band has a ceiling
    # (80th percentile) as well as a floor: an elite-priced player who
    # missed the core gates is not a "piece", and this tier must not
    # become a consolation label for him. The 180d line is a guard,
    # not the claim — recent flatness is the claim — but a fall that
    # has already stabilized (|chg90| <= 12) reads as a completed
    # correction, not a free-fall, so it is admitted down to -55.
    _snapmin = 85 if pos == "QB" else 35
    _fall_done = f["chg180"] is None or f["chg180"] >= -45 or \
        (f["chg180"] >= -55 and f["chg90"] is not None and abs(f["chg90"]) <= 12)
    if (vpct is not None and 40 <= vpct <= 80
            and ppct_h is not None and ppct_h >= 35
            and f["chg90"] is not None and abs(f["chg90"]) <= 18
            and gh >= 6 and f.get("snap_h") is not None and f["snap_h"] >= _snapmin
            and _fall_done):
        reasons["why"] = (f"mid value ({_ord(vpct)} percentile), flex-level production (healthy PPG "
                          f"{_ord(ppct_h)} percentile) on a real role, price flat "
                          f"({f['chg90']:+.0f}% over 90d); holds his spot")
        return "Steady Piece", reasons

    # --- Core Priced (v2.5) ---
    # Kaedon's rule (v2.5): every valued player is classified; None is
    # reserved for players with no value. The audit of the 65 players
    # v2.4 left unlabeled found the largest single shape was a PRICE
    # shape, not a trajectory shape: 28 of the 65 sit at or above the
    # 76th value percentile — the band the core tiers price in — while
    # missing Blue Chip/Prime Core certification on a named leg
    # (sustain, near-high, production rank, prime-window age) or on
    # evidence (an injury season that leaves nothing to certify with).
    # This tier names that price, and only that price: a market-value
    # descriptor in the scope ruling's strictest form. It runs after
    # every established tier, so it can never steal a player a real
    # profile claims; its gate is a single price band, intrinsic and
    # order-independent.
    if vpct is not None and vpct >= 76:
        reasons["why"] = (f"priced in the core band ({_ord(vpct)}-percentile value) without "
                          f"Blue Chip/Prime Core certification; the market prices him as a "
                          f"core asset — the label names the price, not a certified standing")
        return "Core Priced", reasons

    # --- Roster Depth (v2.5) ---
    # The mid-band remainder: priced between the fringe band and the
    # core band (40th-76th percentile) with no trajectory any tier
    # above could certify — injured stars on a mid price (A.J. Brown,
    # Jacobs), price-falling/production-holding anti-declines (Meyers,
    # Shakir), thin-sample cases one leg short of a real tier
    # (Etienne, McLaurin, Pittman), micro-roles priced on situation
    # (Washington). The shared, honest fact is the band itself: he
    # holds a real roster spot at a real price, and the system has no
    # certified direction for him. Steady Piece is the certified-flat
    # subset of this band and runs earlier; this tier is what remains.
    if vpct is not None and 40 <= vpct < 76:
        reasons["why"] = (f"mid-band price ({_ord(vpct)}-percentile value) with no trajectory "
                          f"the tiers above can certify; he holds a roster spot at a real "
                          f"price, direction uncertified")
        return "Roster Depth", reasons

    # --- Roster Fringe (v2.5: the structural catch-all) ---
    # The bottom of the rosterable pool. v2.4 gated it (value < 40th
    # percentile, no live pop, >= 2 raw games) and defended the
    # fall-throughs as residue. Kaedon's v2.5 rule supersedes the
    # defense: every valued player is classified, so Fringe is now the
    # partition's structural catch-all — the unconditional final
    # return for a valued player no tier above claimed. By
    # construction every player who reaches it is bottom-band priced
    # (the bands above are intrinsic and cover vpct >= 40), so the
    # label's claim stays a price fact: whatever his story — a
    # season lost to injury (Tyreek, Conner), a pop on a one-game base
    # that left him still bottom-band (Heidenreich), no role at all —
    # the market prices him at the roster's edge. The pop's story is
    # carried by his trait (Hollow Pop), the injury's by the injury
    # layer; the primary claims the band.
    if (f.get("games_raw") or 0) < 2:
        _story = "no current-season evidence at all; the price is what remains of his history and pedigree"
    elif f["chg90"] is not None and f["chg90"] > 15:
        _story = (f"price popping ({f['chg90']:+.0f}% over 90d) but still bottom-band; "
                  f"the pop has not carried him out of the pool's bottom")
    else:
        _story = "no rising price; the first cut when a roster spot is needed"
    reasons["why"] = (f"bottom of the valued pool ({_ord(vpct) if vpct is not None else 'unranked'}"
                      f"-percentile value): {_story}")
    return "Roster Fringe", reasons


def classify_trait(f, primary):
    pos = f["position"]
    CUR, PRI = f["cur_season"], f["pri_season"]
    age, vr, pr = f["age"], f["value_rank"], f["ppg_rank"]
    snap_cur, snap_pri = snap(f), snap(f, PRI)
    earned = []
    prod_earned = []   # production-form traits, computed always and
                       # kept on the result as prod_traits; never
                       # displayed (market-value scope ruling: every
                       # displayed label describes his price).

    # --- Cliff Edge: RISK CATEGORIES, not a risk count ---
    #   A = age past the position cliff (structural, time-based)
    #   B = efficiency decay that is SUSTAINED and MULTI-FAMILY: >= 3 of
    #       the position's efficiency families down >= 10 pct points
    #       prior -> current AND composite decay <= -12, on an adequate
    #       healthy sample (season healthy opportunities >= RB 100 /
    #       WR 75 / TE 75 / QB 150). A 3-game return window cannot earn B.
    #       Deep + unanimous decay (<= -25 across >= 5 families) needs
    #       only 90% of the floor: depth and unanimity are themselves
    #       reliability evidence.
    #   C = structural role decline: healthy snap share down >= 7 pts
    #       (and still down in the last-4 healthy weeks, on a measurable
    #       healthy sample), OR role QUALITY declining together (weekly
    #       WOPR trend <= -25% AND first-read share trend <= -10% over
    #       >= 8 observed weeks).
    #   D = availability risk: >= 2 separate documented Out/IR spells
    #       AND >= 5 injury-missed games across the two seasons.
    # The stack must be ANCHORED in on-field decline (B or C); D only
    # SUPPORTS. One branch stays open: when the healthy sample is
    # essentially absent (< 25% of the B floor), B and C are
    # UNMEASURABLE rather than negative — there, age past the cliff +
    # a severe availability record (D with >= 15 missed games) still
    # earns, and the reason says so. A sustaining Blue Chip needs the
    # FULL stack (A+B+C).
    # B-extreme: near-unanimous healthy decay (>= 6 families) that is
    # deep (<= -15) on a full starter workload (>= 200 healthy opps)
    # counts as two categories.
    opp_min = {"RB": 100, "WR": 75, "TE": 75, "QB": 150}[pos]
    catA = age is not None and age >= AGE_CLIFF[pos]
    catB = ((f.get("fam_decay_h_n") or 0) >= 3
            and f.get("eff_decay_h") is not None and f["eff_decay_h"] <= -12
            and (f.get("season_opp_h") or 0) >= opp_min)
    if not catB:
        catB = ((f.get("fam_decay_h_n") or 0) >= 5
                and f.get("eff_decay_h") is not None and f["eff_decay_h"] <= -25
                and (f.get("season_opp_h") or 0) >= 0.9 * opp_min)
    snap_dec = (f.get("snap_h") is not None and f.get("snap_pri_h") is not None
                and f["snap_h"] <= f["snap_pri_h"] - 7)
    if snap_dec:
        # Recency: a season-over-season delta the player has already
        # reversed inside the current season is stale evidence; the
        # decline must still be present in the last-4 healthy weeks.
        _l4 = f.get("snap_last4_h")
        snap_dec = _l4 is not None and _l4 <= f["snap_pri_h"] - 7
    if snap_dec:
        # Measurability floor: season healthy opportunities >= 25% of
        # the B floor (the same line the unmeasurable branch uses).
        # Below it, a snap-share mean is built on cameo volume and
        # cannot carry a structural claim.
        snap_dec = (f.get("season_opp_h") or 0) >= 0.25 * opp_min
    rq_dec = (pos != "QB" and (f.get("wopr_weeks") or 0) >= 8
              and f["wopr_tr"] is not None and f["wopr_tr"] <= -25
              and f["frs_tr"] is not None and f["frs_tr"] <= -10)
    catC = snap_dec or rq_dec
    catD = False
    if f.get("inj"):
        catD = (f["inj"]["spells_2526"] >= 2 and f["inj"]["missed_2526"] >= 5)
    cats = []
    if catA:
        cats.append(f"A:age {age} past cliff")
    if catB:
        cats.append(f"B:healthy-sample eff decay {f['eff_decay_h']:.0f} across {f['fam_decay_h_n']} families on {f['season_opp_h']:.0f} healthy opps")
    if catC:
        if snap_dec:
            cats.append(f"C:role decline, healthy snap {f.get('snap_pri_h'):.0f}% (prior season) -> {f.get('snap_h'):.0f}% (current season)")
        else:
            cats.append("C:role-quality decline (WOPR + first-read)")
    if catD:
        cats.append(f"D:availability risk, {f['inj']['spells_2526']} documented Out/IR spells, "
                    f"{f['inj']['missed_2526']} injury-missed games across the two seasons ({f['inj']['spells_text']})")
    b_extreme = (catB
                 and (f.get("fam_decay_h_n") or 0) >= 6
                 and f.get("eff_decay_h") is not None and f["eff_decay_h"] <= -15
                 and (f.get("season_opp_h") or 0) >= 200)
    if primary == "Blue Chip":
        ok = catA and catB and catC
    else:
        unmeasurable = (f.get("season_opp_h") or 0) < 0.25 * opp_min
        severe_avail = catD and f.get("inj") is not None \
            and (f["inj"].get("missed_2526") or 0) >= 15
        ok = ((len(cats) + (1 if b_extreme else 0)) >= 2 and (catB or catC)) \
            or (catA and severe_avail and unmeasurable)
    if ok:
        why = "; ".join(cats)
        if primary != "Blue Chip" and not (catB or catC):
            why += (" | availability-anchored: no healthy sample exists to measure on-field "
                    "decline (healthy opportunities below a quarter of the decline floor), "
                    "so B/C are unmeasurable, not absent")
        if b_extreme:
            why += " | efficiency decay is near-unanimous across families on a full workload, so it counts double"
        earned.append(("Cliff Edge", why))

    # --- Roster Trap ---
    # A dynasty roster clogger: mid-band value, not startable, flat
    # price and flat role/production. Age >= 24 gate: pre-production
    # prospects carry high value with no NFL production yet; that is a
    # prospect price, not a trap. The not-startable leg reads the
    # HEALTHY production rank (the payload PPG rank counts injury-exit
    # games as production and can manufacture a trap out of missed
    # time). Rising profiles are excluded by primary.
    if primary not in ("On the Rise", "Next Wave"):
        vpct = f.get("value_pct")
        rt_rank = f.get("prod_rank_h")
        if (age is not None and age >= 24
                and vpct is not None and 30 <= vpct <= 78 and rt_rank is not None and rt_rank > STARTER_CUTOFF[pos]
                and f["chg90"] is not None and abs(f["chg90"]) <= 8
                and (f["snap_tr"] is None or f["snap_tr"] <= 2)
                and (f["ppg_tr"] is None or f["ppg_tr"] <= 5)):
            earned.append(("Roster Trap", f"value pct {vpct:.0f}, healthy PPG rank #{rt_rank}, chg90 {f['chg90']:+.0f}%, flat role/production"))

    # --- Wildcard (production form; internal only) ---
    # TD-over-expected ALONE is a sustainability flag, not variance; the
    # TD path needs a variance companion (CV >= 0.60 or bust >= 0.25).
    # The boom/bust and TD paths require >= 5 healthy games (season
    # rates on 2-3 games are fractions of almost nothing); the CV path
    # requires >= 7. This production fact is computed and kept in
    # prod_traits; the DISPLAYED trait is its value-side form below.
    td_oe = f["tm"].get(("td_over_expected", CUR))
    boom, bust = f["tm"].get(("boom_rate", CUR)), f["tm"].get(("bust_rate", CUR))
    td_driven = (td_oe is not None and td_oe >= 4.0
                 and ((f["cv"] is not None and f["cv"] >= 0.60) or (bust is not None and bust >= 0.25))
                 and f["games"] >= 5)
    bb_path = (boom is not None and bust is not None and boom >= 0.33 and bust >= 0.40
               and f["games"] >= 5)
    if (f["cv"] is not None and f["cv"] >= 0.90 and f["games"] >= 7) or bb_path or td_driven:
        prod_earned.append("Wildcard")

    # --- Whipsaw ---
    # The value-side form of Wildcard (market-value scope ruling): the
    # label describes VALUE volatility from his own price history, not
    # weekly scoring variance: the composite positional percentile of
    # winsorized weekly-change dispersion, peak-to-trough range,
    # +/-10% 30d swing count, and positional rank range over the last
    # 180d. Gates: composite >= 80th pct AND at least 2 of the 4
    # components >= 70th pct — a price that whipsaws on several
    # independent reads, not one noisy series.
    _comps = [f.get(k) for k in ("volw_pct", "vrange_pct", "swings_pct", "rankrange_pct")]
    if (f.get("vvol_pct") is not None and f["vvol_pct"] >= 80
            and sum(1 for c in _comps if c is not None and c >= 70) >= 2):
        _vr180 = f"{f['vrange180']:.2f}" if f.get("vrange180") is not None else "n/a"
        earned.append(("Whipsaw",
                       f"his price whipsaws: value-volatility composite at the "
                       f"{_ord(f['vvol_pct'])} percentile at {pos} (range "
                       f"{_vr180}x his median level, {f.get('swings30')} "
                       f"+/-10% 30d swings in 180d), the price, not the player, is the volatile one"))

    # --- Due for More (production form; internal only) ---
    # The expected-vs-actual ledger, negative side. Healthy-sample
    # expected production (xFP) runs >= 2.0 PPG ABOVE what he actually
    # banked, on >= 6 healthy games, the gap still open in the recent
    # half of the sample (second-half gap >= +0.5), and role quality
    # (>= 60th percentile) confirms the expected points come from a
    # real, high-value role rather than empty volume. Computed and
    # kept in prod_traits; the DISPLAYED trait is its value-side
    # form below.
    _gap = (f["xfp_g"] - f["ppg_w"]) if (f.get("xfp_g") is not None and f.get("ppg_w") is not None) else None
    prod_due = (_gap is not None and _gap >= 2.0 and f["games"] >= 6
                and (f.get("roleq_pct") or 0) >= 60
                and f.get("due_h2") is not None and f["due_h2"] >= 0.5)
    if prod_due:
        prod_earned.append("Due for More")

    # --- Priced Behind ---
    # The value-side form of Due for More. The production ledger above
    # is EVIDENCE only; the CLAIM is about his price: his expected-
    # production standing (xFP percentile, healthy sample) sits
    # >= 10 percentile points above his value standing, AND the market
    # has not already paid for it (90d value change <= +25% — a price
    # that already ran has closed the lag whatever the ledger still
    # says). A player can be production-due with a price that already
    # reflects it — he is not this trait, because the trait is the
    # price lag, not the gap.
    if prod_due:
        _sgap = (f["xfp_pct"] - f["value_pct"]) if (f.get("xfp_pct") is not None
                                                    and f.get("value_pct") is not None) else None
        if (_sgap is not None and _sgap >= 10
                and (f["chg90"] is None or f["chg90"] <= 25)):
            _run = f"{f['chg90']:+.0f}% in 90d" if f["chg90"] is not None else "no 90d price run on record"
            earned.append(("Priced Behind",
                           f"his price lags his expected production: expected-production "
                           f"standing at the {_ord(f['xfp_pct'])} percentile vs value at the "
                           f"{_ord(f['value_pct'])} (+{_sgap:.0f} pts), with the production "
                           f"ledger still open (xFP {f['xfp_g']:.1f}/g vs banked "
                           f"{f['ppg_w']:.1f}/g) and the price not yet run "
                           f"({_run}), the market has not paid for the role"))

    # --- TD-Propped (production form; internal only) ---
    # The same ledger, positive side, with the touchdown decomposition.
    # TD total at the >= 90th percentile of his positional pool above
    # expected, the TD surplus accounting for at least half of
    # everything he has scored above expectation (FPOE), and underlying
    # healthy efficiency ordinary (< 60th percentile) — so the surplus
    # is not explained by elite play. That leg keeps the label off the
    # genuinely elite over-producers. Floors: >= 6 healthy games and
    # >= 50 healthy opportunities. Descriptive: it names the
    # composition of the points he has scored, not a forecast. The
    # production fact is kept in prod_traits; the DISPLAYED trait is
    # its value-side form below.
    _tdoe = f["tm"].get(("td_over_expected", CUR))
    _share = None
    _comp = ""
    if (_tdoe is not None and (f.get("tdoe_pct") or 0) >= 90
            and f["games"] >= 6 and (f.get("season_opp_h") or 0) >= 50
            and f.get("eff_pct_h") is not None and f["eff_pct_h"] < 60
            and f.get("fpoe_g") is not None and f["fpoe_g"] >= 0.5):
        _ptd = 4.0 if pos == "QB" else 6.0
        _share = (_tdoe * _ptd) / (f["fpoe_g"] * f["games"])
        if _share >= 0.50:
            if _share >= 1.0:
                _comp = (f"his TD surplus alone exceeds his entire {f['fpoe_g']:+.1f}/g scoring over "
                         f"expectation (his non-TD play runs below expectation)")
            else:
                _comp = (f"accounting for ~{_share * 100:.0f}% of his {f['fpoe_g']:+.1f}/g scoring "
                         f"over expectation")
            prod_earned.append("TD-Propped")

    # --- TD-Priced ---
    # The value-side form of TD-Propped. The claim is about his price:
    # his value standing sits >= 15 percentile points above his
    # healthy-efficiency standing — the market is paying for
    # production whose fragile component (the TD surplus) is exactly
    # what the production ledger flags. A TD-propped player whose
    # price is already ordinary is not this trait: the trait is the
    # price paying for the fragile points, not the points themselves.
    if "TD-Propped" in prod_earned:
        _pgap = (f["value_pct"] - f["eff_pct_h"]) if (f.get("value_pct") is not None
                                                      and f.get("eff_pct_h") is not None) else None
        if _pgap is not None and _pgap >= 15:
            earned.append(("TD-Priced",
                           f"his price pays for fragile points: {_tdoe:+.1f} TDs over expected "
                           f"({_ord(f['tdoe_pct'])} percentile at {pos}), {_comp}, while value sits "
                           f"at the {_ord(f['value_pct'])} percentile vs healthy efficiency at the "
                           f"{_ord(f['eff_pct_h'])} (+{_pgap:.0f} pts), the market is paying for "
                           f"the fragile kind of points"))

    # --- Set-and-Forget (computed, never displayed) ---
    # A scoring-rank fact (Kaedon): top-10 healthy-sample PPG rank at
    # his position (top 6 at TE) is a locked-in starter. The sample
    # floor is load-bearing — on 1-3 healthy games, cameo samples fake
    # a top-10 rank. Kept in also_earned_traits and as the
    # set_and_forget result flag for surfaces without an adjacent
    # production rank; excluded from the displayed precedence below.
    prh = f.get("prod_rank_h")
    if (prh is not None and prh <= SAF_CUTOFF[pos]
            and (f.get("games") or 0) >= SAF_MIN_GAMES):
        tex = []
        if f["cv"] is not None:
            tex.append(f"weekly CV {f['cv']:.2f}")
        if snap_cur is not None:
            tex.append(f"snap {snap_cur:.0f}%")
        if f["chg90"] is not None:
            tex.append(f"value {f['chg90']:+.0f}% in 90d")
        if f["fpoe_g"] is not None:
            tex.append(f"FPOE/g {f['fpoe_g']:+.2f}")
        if f.get("inj") and (f["inj"].get("missed_2526") or 0) > 0:
            _mg = f['inj']['missed_2526']
            tex.append(f"missed {_mg} game{'s' if _mg != 1 else ''} to documented injury "
                       f"(healthy-sample rank already excludes them)")
        why = (f"healthy PPG rank #{prh} at {pos} ({f.get('ppg_cur_h'):.1f}/g over "
               f"{f.get('games')} healthy games), top-{SAF_CUTOFF[pos]} scorer, "
               f"locked-in starter")
        if tex:
            why += " | texture (not gating): " + ", ".join(tex)
        earned.append(("Set-and-Forget", why))

    # --- Sharp moves: the pop and the crash ---
    # A 90d value move is sharp relative to what his position's prices
    # normally do: >= the pool's own p90 (floored at +30%) for a spike,
    # <= the pool's p10 (floored at -30%) for a crash. Every sharp move
    # is diagnosed for support:
    #   SPIKE: Backed when the trend-backing formula (On the Rise's:
    #   xFP / WOPR / PPG trends >= +10%, snap trend >= +4 pts, count
    #   >= 2) or a LEVEL of real production (healthy PPG pct >= 75
    #   AND role-quality pct >= 60) or the ESTABLISHED-LEVEL WAIVER
    #   (v2.6: healthy production >= 90th pct on an entrenched role —
    #   healthy snap share at/above the featured line, role CV
    #   <= 0.30, within-season share erosion < 8 pts — with NO
    #   measured decline: efficiency decay > -10, PPG decay > -15)
    #   supports it, AND the price has not already run past the
    #   support (value percentile no more than 20 points above the
    #   better of expected-production and healthy-PPG standing — a
    #   pop that outran its evidence is unsupported by
    #   construction). The waiver exists because the backing count
    #   demands IMPROVEMENT: for an established elite there is
    #   nothing to improve into, and flat trends are the shape of
    #   entrenchment, not its absence (the crash side already reads
    #   the mirror image: intact = absence of deterioration). A
    #   genuinely deteriorating elite (production 90th pct but
    #   efficiency decay beyond the decline line) is NOT waived.
    #   Support must be AFFIRMATIVE: no production data = no
    #   support. Backed = the move has a floor; otherwise Hollow.
    #   CRASH: certified circumstance (the value-history injury
    #   explanation: the move sits inside a documented spell, or the
    #   post-return continuation rule) AND no healthy-sample
    #   deterioration (efficiency decay > -10, PPG decay > -15, no
    #   healthy role decline) earns Injury Dip. Absent healthy reads
    #   count as no measured deterioration — unmeasurable, not
    #   negative. Structural crashes earn nothing here: a real
    #   decline is carried by Fading Star / Cliff Edge, not by a
    #   move label.
    _chg = f.get("chg90")
    _hi = f.get("chg90_hi") if f.get("chg90_hi") is not None else 30.0
    _lo = f.get("chg90_lo") if f.get("chg90_lo") is not None else -30.0
    # Epsilon guard (Dec 2026 audit): the move traits below read a
    # PERCENTAGE, and a percentage off a near-zero base manufactures
    # a "pop" out of noise -- at displayed value 0, Will Levis
    # carried Hollow Pop and Tommy Tremble Backed Pop, and 11
    # zero-value players carried traits. A move trait requires a
    # real displayed value (>= 10, the categories' floor) AND a
    # real ABSOLUTE move (>= 25 points), not just a percentage.
    # The absolute move prefers the exported 90-day-ago value and
    # derives from the percentage when that field is absent.
    _cur_val = f.get("value") or 0
    _v90 = f.get("val_90d_ago")
    if _v90 is not None:
        _abs_move = abs(_cur_val - _v90)
    elif _chg is not None and (100 + _chg) > 0:
        _abs_move = abs(_cur_val * _chg / (100 + _chg))
    else:
        _abs_move = None
    _move_ok = (_cur_val >= 10 and _abs_move is not None
                and _abs_move >= 25)
    if _chg is not None and _chg >= max(_hi, 30.0) and _move_ok:
        _tback = sum(1 for t in (f.get("xfp_tr"), f.get("wopr_tr"), f.get("ppg_tr"))
                     if t is not None and t >= 10) \
            + (1 if f.get("snap_tr") is not None and f["snap_tr"] >= 4 else 0)
        _level = (f.get("prod_pct_h") or 0) >= 75 and (f.get("roleq_pct") or 0) >= 60
        _feat_line = {"QB": 90, "RB": 62, "WR": 78, "TE": 72}[pos]
        _est_waiver = (
            (f.get("prod_pct_h") or 0) >= 90
            and f.get("snap_h") is not None and f["snap_h"] >= _feat_line
            and (f.get("snap_cv_h") or 0) <= 0.30
            and (f.get("snap_ws_drop") or 0) < 8
            and (f.get("eff_decay_h") is None or f["eff_decay_h"] > -10)
            and (f.get("ppg_decay_h") is None or f["ppg_decay_h"] > -15))
        _refs = [x for x in (f.get("xfp_pct"), f.get("prod_pct_h")) if x is not None]
        _price_ok = bool(_refs) and f.get("value_pct") is not None \
            and f["value_pct"] - max(_refs) <= 20
        if (_tback >= 2 or _level or _est_waiver) and _price_ok:
            if _est_waiver and _tback < 2 and not _level:
                _cv_txt = (f", role CV {f['snap_cv_h']:.2f}"
                           if f.get("snap_cv_h") is not None else "")
                earned.append(("Backed Pop",
                               f"value +{_chg:.0f}% in 90d, a sharp move at {pos} (pool p90 "
                               f"{_hi:+.0f}%), backed by LEVEL, not movement: healthy "
                               f"production at the {_ord(f['prod_pct_h']) if f.get('prod_pct_h') is not None else 'n/a'} "
                               f"percentile on an entrenched role ({f['snap_h']:.0f}% healthy "
                               f"snap share{_cv_txt}), with no measured decline (healthy "
                               f"efficiency decay {_fmt_trend(f.get('eff_decay_h'))}%, healthy "
                               f"PPG decay {_fmt_trend(f.get('ppg_decay_h'))}%) and the price "
                               f"not ahead of that standing (value at the "
                               f"{_ord(f['value_pct']) if f.get('value_pct') is not None else 'n/a'} "
                               f"percentile): for an established elite, flat trends are the "
                               f"shape of entrenchment"))
            else:
                earned.append(("Backed Pop",
                               f"value +{_chg:.0f}% in 90d, a sharp move at {pos} (pool p90 "
                               f"{_hi:+.0f}%), with support: trend backing {_tback}/4, healthy "
                               f"production at the {_ord(f['prod_pct_h']) if f.get('prod_pct_h') is not None else 'n/a'} "
                               f"percentile, expected production at the "
                               f"{_ord(f['xfp_pct']) if f.get('xfp_pct') is not None else 'n/a'} percentile, "
                               f"and the price not yet past the support (value at the "
                               f"{_ord(f['value_pct']) if f.get('value_pct') is not None else 'n/a'} percentile)"))
        else:
            _why_not = []
            if not (_tback >= 2 or _level or _est_waiver):
                _why_not.append(f"trend backing only {_tback}/4 with healthy production at the "
                                f"{_ord(f['prod_pct_h']) if f.get('prod_pct_h') is not None else 'n/a'} percentile")
            if not _price_ok:
                _why_not.append(f"the price already ran past the support (value at the "
                                f"{_ord(f['value_pct']) if f.get('value_pct') is not None else 'n/a'} percentile vs "
                                f"expected production at the {_ord(f['xfp_pct']) if f.get('xfp_pct') is not None else 'n/a'})")
            earned.append(("Hollow Pop",
                           f"value +{_chg:.0f}% in 90d, a sharp move at {pos} (pool p90 "
                           f"{_hi:+.0f}%), without support: " + "; ".join(_why_not) +
                           ", the price ran without the support"))
    elif _chg is not None and _chg <= min(_lo, -30.0) and _move_ok:
        _circ = bool(f.get("val_inj_explained"))
        _det = ((f.get("eff_decay_h") is not None and f["eff_decay_h"] <= -10)
                or (f.get("ppg_decay_h") is not None and f["ppg_decay_h"] <= -15)
                or (f.get("snap_h") is not None and f.get("snap_pri_h") is not None
                    and f["snap_h"] <= f["snap_pri_h"] - 5))
        if _circ and not _det and primary != "Fading Star":
            earned.append(("Injury Dip",
                           f"value {_chg:.0f}% in 90d, a sharp drop at {pos} (pool p10 "
                           f"{_lo:+.0f}%), and the move is injury-explained: the drop sits "
                           f"inside a documented spell or the post-return continuation rule, "
                           f"with no healthy-sample deterioration (efficiency decay "
                           f"{_fmt_trend(f.get('eff_decay_h'))}%, PPG decay "
                           f"{_fmt_trend(f.get('ppg_decay_h'))}%), a circumstance, not a decline"))

    # --- Uninsulated ---
    # Value insulation: a price is insulated when the organization
    # cannot easily take the role away — sunk draft capital, a featured
    # role, a stable workload. This trait names the opposite: a real
    # price (>= 60th value percentile) resting on thin commitment:
    # capital tier <= 60 (pick > 100 or undrafted), healthy snap share
    # BELOW the featured lines (QB 90 / RB 62 / WR 78 / TE 72) on
    # >= 4 healthy games, AND at least one fragility leg: weekly snap
    # share volatility (CV >= 0.30), within-season role erosion
    # (>= 8 pts), or opportunity volume below the positional median.
    # A featured back on a thin pick is insulated BY HIS ROLE and does
    # not earn this; draft capital alone never earns it (the price
    # must be real AND the role thin). The trade-deadline-shopping
    # signal is NOT proxied: it is unmeasurable in the site's data and
    # the trait stands on capital + role alone.
    _feat_line = {"QB": 90, "RB": 62, "WR": 78, "TE": 72}[pos]
    _frag = []
    if f.get("snap_cv_h") is not None and f["snap_cv_h"] >= 0.30:
        _frag.append(f"snap share swings week to week (CV {f['snap_cv_h']:.2f})")
    if f.get("snap_ws_drop") is not None and f["snap_ws_drop"] >= 8:
        _frag.append(f"role already eroding within the season (snap -{f['snap_ws_drop']:.0f} pts)")
    if f.get("opp_h_pct") is not None and f["opp_h_pct"] < 50:
        _frag.append(f"opportunity volume only at the {_ord(f['opp_h_pct'])} percentile")
    if (f.get("value_pct") is not None and f["value_pct"] >= 60
            and (f.get("value") or 0) >= 10
            and cap_score(f.get("draft_pick")) <= 60
            and f.get("snap_h") is not None and f["snap_h"] < _feat_line
            and (f.get("games") or 0) >= 4 and _frag):
        _pk = f"pick #{f['draft_pick']}" if f.get("draft_pick") else "undrafted"
        earned.append(("Uninsulated",
                       f"value at the {_ord(f['value_pct'])} percentile resting on thin "
                       f"commitment: {_pk} (capital score {cap_score(f.get('draft_pick')):.0f}), "
                       f"healthy snap share {f['snap_h']:.0f}% (below the {_feat_line}% featured "
                       f"line), and " + "; ".join(_frag) +
                       ", one team decision can reprice him"))

    f["_prod_traits"] = prod_earned
    if not earned:
        return None, None, []
    # Displayed-trait precedence, derived from decision relevance —
    # what a manager most needs to know first about the asset. Every
    # displayed trait is a claim about his PRICE (market-value scope
    # ruling); production traits (Wildcard, Due for More, TD-Propped)
    # are computed and kept in prod_traits, never displayed.
    #   Cliff Edge    — the asset itself is at risk (age/decline/
    #                   availability stack); outranks everything.
    #   Backed Pop / Hollow Pop / Injury Dip — a sharp move, diagnosed:
    #                   the most time-sensitive price fact there is.
    #   Uninsulated   — the price rests on thin organizational
    #                   commitment; a standing fragility of the asset.
    #   TD-Priced     — the price pays for fragile (touchdown-carried)
    #                   points; corrects an overvaluation.
    #   Priced Behind — the price lags his expected production;
    #                   corrects an undervaluation.
    #   Roster Trap   — a roster-management fact (flat mid-value
    #                   asset), less urgent than either price fix.
    #   Whipsaw       — price volatility; texture, the least
    #                   asset-relevant fact of the set.
    # Set-and-Forget is earned but never displayed (Kaedon ruling).
    precedence = ["Cliff Edge", "Backed Pop", "Hollow Pop", "Injury Dip",
                  "Uninsulated", "TD-Priced", "Priced Behind", "Roster Trap", "Whipsaw"]
    earned_names = [n for n, _ in earned]
    for name in precedence:
        if name in earned_names:
            return name, dict(earned)[name], earned_names
    # Nothing displayable earned (Set-and-Forget alone) -> no trait.
    return None, None, earned_names


def run_pool(pool, payload_by_id, raw, inj_data, *, value_key="value_1qb"):
    """Compute profiles for one format's pool. Returns (results, coverage,
    latest_date). Result rows carry the labels, reason strings, and the
    feature snapshot the report/tests read."""
    feats, coverage, latest = build_features(pool, raw, payload_by_id, inj_data,
                                             value_key=value_key)
    # value percentile within position (pool)
    for pos in POSITIONS:
        vals = [f["value"] for f in feats.values() if f["position"] == pos]
        for f in feats.values():
            if f["position"] == pos:
                f["value_pct"] = pct_rank(vals, f["value"])
    composites(feats)
    results = []
    for f in feats.values():
        primary, preas = classify(f)
        trait, treas, also = classify_trait(f, primary)
        results.append(dict(
            id=f["id"], name=f["name"], position=f["position"], team=f["team"], age=f["age"],
            value=f["value"], value_rank=f["value_rank"], ppg_rank=f["ppg_rank"], ppg=f["ppg"],
            chg30=f["chg30"], chg90=f["chg90"], chg180=f["chg180"], off_peak=f["off_peak"],
            val_90d_ago=f.get("val_90d_ago"),
            eff_pct=f.get("eff_pct"), eff_decay=f["eff_decay"], roleq_pct=f.get("roleq_pct"),
            starter_seasons_prior=f.get("starter_seasons_prior"),
            fam_decay_n=f.get("fam_decay_n"), fam_both_n=f.get("fam_both_n"),
            arrived=had_arrived(f),
            inj=f.get("inj"), inj_detail=f.get("inj_detail"),
            snap_ws_drop=f.get("snap_ws_drop"), snap_last4_h=f.get("snap_last4_h"),
            eff_pct_h=f.get("eff_pct_h"), eff_decay_h=f.get("eff_decay_h"),
            eff_h_pri=(f.get("eff_h") or {}).get(f["pri_season"]),
            eff_h_cur=(f.get("eff_h") or {}).get(f["cur_season"]),
            fam_decay_h_n=f.get("fam_decay_h_n"),
            ppg_cur_h=f.get("ppg_cur_h"), ppg_pri_h=f.get("ppg_pri_h"), ppg_cur_raw=f.get("ppg_cur_raw"),
            ppg_decay_h=f.get("ppg_decay_h"), snap_h=f.get("snap_h"), snap_pri_h=f.get("snap_pri_h"),
            season_opp_h=f.get("season_opp_h"), games_h=f.get("games"),
            games_pri_h=f.get("games_pri_h"),
            games_raw=f.get("games_raw"), tot_cur_raw=f.get("tot_cur_raw"), tot_cur_h=f.get("tot_cur_h"),
            val_inj_explained=f.get("val_inj_explained"), val_inj_note=f.get("val_inj_note"),
            val_inj_drop=f.get("val_inj_drop"), val_post_chg=f.get("val_post_chg"),
            val_inj_frac=f.get("val_inj_frac"), hist_days=f.get("hist_days"),
            peak_bovr=f.get("peak_bovr"),
            prod_rank_h=f.get("prod_rank_h"), prod_pct_h=f.get("prod_pct_h"),
            recent_pct_h=f.get("recent_pct_h"), por_h=f.get("por_h"),
            prod_rank_raw=f.get("prod_rank_raw"), prod_pct_raw=f.get("prod_pct_raw"),
            recent_pct_raw=f.get("recent_pct_raw"), por_raw=f.get("por_raw"),
            val_pre_drop=f.get("val_pre_drop"),
            xfp_g=f.get("xfp_g"), ppg_w=f.get("ppg_w"), fpoe_g=f.get("fpoe_g"),
            cv=f.get("cv"), td_oe=f["tm"].get(("td_over_expected", f["cur_season"])),
            tdoe_pct=f.get("tdoe_pct"), due_h1=f.get("due_h1"), due_h2=f.get("due_h2"),
            value_pct=f.get("value_pct"), est_level=f.get("est_level"), trough_v=f.get("trough_v"),
            recov_shape=f.get("recov_shape"),
            xfp_pct=f.get("xfp_pct"), vvol_pct=f.get("vvol_pct"), snap_cv_h=f.get("snap_cv_h"),
            opp_h_pct=f.get("opp_h_pct"), draft_pick=f.get("draft_pick"),
            prod_rank_pri_h=f.get("prod_rank_pri_h"),
            primary=primary, primary_why=preas.get("why"), trait=trait, trait_why=treas,
            also_earned_traits=also, prod_traits=list(f.get("_prod_traits") or []),
            set_and_forget=("Set-and-Forget" in also),
        ))
    return results, coverage, latest


# ------------------------------------------------------- label renames
# Dec 2026 rename (Kaedon): the top primary profile was renamed
# "Cornerstone" -> "Blue Chip" to match the value_categories taxonomy
# (the Dec 15 rename had only landed in that separate system). Stored
# rows written before the rename still carry the legacy string until
# the next compute run replaces the table, so get_value_profiles()
# maps it at this one shared read layer for the consumers that still
# read profile primaries (team labels; the modal and the rankings
# payloads now surface the category snapshot as their primary, and
# read only the trait from here). Consumers that can receive a raw
# stored primary without this layer (team_labels groups) also accept
# the legacy string during the transition.
PRIMARY_LABEL_RENAMES = {"Cornerstone": "Blue Chip"}


def display_primary_label(primary):
    """Map a stored or computed primary profile to its display label."""
    if primary is None:
        return None
    return PRIMARY_LABEL_RENAMES.get(primary, primary)


# ------------------------------------------------------- storage
_PROFILES_TABLE = "player_value_profiles"
_CACHE_TTL = 300.0
_PROFILES_CACHE = {"data": None, "ts": 0.0}


def init_value_profiles_db():
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS player_value_profiles (
                    player_id TEXT NOT NULL,
                    format TEXT NOT NULL,
                    primary_profile TEXT,
                    primary_why TEXT,
                    trait TEXT,
                    trait_why TEXT,
                    also_earned_traits JSONB NOT NULL DEFAULT '[]'::jsonb,
                    set_and_forget BOOLEAN NOT NULL DEFAULT FALSE,
                    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (player_id, format)
                )
                """
            )
        conn.commit()


def store_value_profiles(results_by_format):
    """Persist one compute run. results_by_format: {format: [result dicts]}
    with format in ("1qb", "sf"). Replaces the table contents atomically
    (delete + insert in one transaction), so a rerun fully rebuilds."""
    import json as _json

    from dashboard_services.db import get_conn
    init_value_profiles_db()
    rows = []
    for fmt, results in (results_by_format or {}).items():
        for r in results or []:
            rows.append((
                str(r["id"]), fmt, r.get("primary"), r.get("primary_why"),
                r.get("trait"), r.get("trait_why"),
                _json.dumps(r.get("also_earned_traits") or []),
                bool(r.get("set_and_forget")),
            ))
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM player_value_profiles")
            if rows:
                cur.executemany(
                    """
                    INSERT INTO player_value_profiles
                        (player_id, format, primary_profile, primary_why, trait,
                         trait_why, also_earned_traits, set_and_forget, computed_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, NOW())
                    """,
                    rows,
                )
        conn.commit()
    # Claims freeze (2026-12-28): the table above keeps only the
    # latest daily compute; append the same rows to the dated history
    # table so past profile claims stay gradable. Separate
    # transaction, best-effort: a history failure never affects the
    # snapshot write or its readers.
    try:
        store_value_profiles_history(rows)
    except Exception:
        logger.debug("value profiles history write failed", exc_info=True)
    _PROFILES_CACHE["data"] = None
    _PROFILES_CACHE["ts"] = 0.0
    return len(rows)


def init_value_profiles_history_db():
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS player_value_profiles_history (
                    snap_date DATE NOT NULL,
                    player_id TEXT NOT NULL,
                    format TEXT NOT NULL,
                    primary_profile TEXT,
                    primary_why TEXT,
                    trait TEXT,
                    trait_why TEXT,
                    also_earned_traits JSONB NOT NULL DEFAULT '[]'::jsonb,
                    set_and_forget BOOLEAN NOT NULL DEFAULT FALSE,
                    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (snap_date, player_id, format)
                )
                """
            )
        conn.commit()


def store_value_profiles_history(rows, snap_date=None):
    """Append one compute run's rows (same tuple shape
    store_value_profiles builds) to the dated history table.
    Insert-only; a same-date rerun refreshes that date's rows. The
    profiles store carries no date of its own, so the stamp defaults
    to today."""
    from datetime import date as _date

    from dashboard_services.db import get_conn

    init_value_profiles_history_db()
    if not rows:
        return 0
    snap = snap_date or _date.today().isoformat()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO player_value_profiles_history
                    (snap_date, player_id, format, primary_profile,
                     primary_why, trait, trait_why, also_earned_traits,
                     set_and_forget, computed_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, NOW())
                ON CONFLICT (snap_date, player_id, format) DO UPDATE SET
                    primary_profile = EXCLUDED.primary_profile,
                    primary_why = EXCLUDED.primary_why,
                    trait = EXCLUDED.trait,
                    trait_why = EXCLUDED.trait_why,
                    also_earned_traits = EXCLUDED.also_earned_traits,
                    set_and_forget = EXCLUDED.set_and_forget,
                    computed_at = NOW()
                """,
                [(snap,) + tuple(r) for r in rows],
            )
        conn.commit()
    return len(rows)


def get_value_profiles():
    """Load all stored profiles, cached for a few minutes.
    Returns {player_id: {"1qb": {...} | None, "sf": {...} | None}}.
    Fails open to {} — profile display must never break a page."""
    import json as _json
    import time as _time

    now = _time.time()
    if _PROFILES_CACHE["data"] is not None and (now - _PROFILES_CACHE["ts"]) < _CACHE_TTL:
        return _PROFILES_CACHE["data"]
    out = {}
    try:
        from dashboard_services.db import get_conn
        init_value_profiles_db()
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT player_id, format, primary_profile, primary_why, trait,
                           trait_why, also_earned_traits, set_and_forget
                    FROM player_value_profiles
                    """
                )
                rows = cur.fetchall()
        for row in rows:
            # get_conn() cursors use psycopg's dict_row factory: rows are
            # dicts keyed by column name, never positional tuples.
            row = dict(row)
            pid = row.get("player_id")
            fmt = row.get("format")
            primary = row.get("primary_profile")
            pwhy = row.get("primary_why")
            trait = row.get("trait")
            twhy = row.get("trait_why")
            also = row.get("also_earned_traits")
            saf = row.get("set_and_forget")
            if isinstance(also, str):
                try:
                    also = _json.loads(also)
                except Exception:
                    also = []
            entry = {
                "primary": display_primary_label(primary),
                "primary_why": pwhy, "trait": trait,
                "trait_why": twhy, "also_earned_traits": also or [],
                "set_and_forget": bool(saf),
            }
            slot = out.setdefault(str(pid), {"1qb": None, "sf": None})
            slot[fmt] = entry if (primary or trait or (also or [])) else None
    except Exception:
        return {}
    _PROFILES_CACHE["data"] = out
    _PROFILES_CACHE["ts"] = now
    return out


# ------------------------------------------------------- production adapter
def _current_season():
    """Mirror the weekly-metrics endpoint's convention exactly: use the
    provider NFL state's season, and during the offseason use the most
    recently completed season."""
    from datetime import datetime

    try:
        from dashboard_services.api import get_nfl_state
        state = get_nfl_state() or {}
        season = int(state.get("season") or datetime.now().year)
        if str(state.get("season_type") or "").lower() == "off":
            season -= 1
        return season
    except Exception:
        from utils.nfl_context import calendar_nfl_season
        return int(calendar_nfl_season())


def _endpoint_valid_trend_metrics(pid, position, seasons):
    """Restrict trend metrics to what the player-details trend payload
    would serve for this player: stored leaderboard columns applicable
    to the position (the endpoint also strips premium metrics — none of
    the metrics this system reads are premium)."""
    try:
        from data_building.advanced_metrics import LEADERBOARD_METRICS
        valid = {m for m, meta in LEADERBOARD_METRICS.items()
                 if not meta.get("hidden") and "computed_sql" not in meta
                 and (not meta.get("positions") or position in meta["positions"])}
    except Exception:
        valid = set(TREND_METRICS)
    return [m for m in TREND_METRICS if m in valid]


def _production_payload(current_values):
    """Payload PPG population for the production-rank computation: the
    FULL player-values population (not just the value > 0 pool), the
    same population the league-players dynasty payload ranks. PPG is
    computed from the weekly-metrics table (the payload PPG the site
    serves comes from the same Sleeper weekly-points source; computing
    it here from stored weekly rows keeps the cron free of app.py
    internals). Entries carry id/position/ppg/ppg_games, the shape
    build_features reads."""
    from data_building.weekly_metrics import get_weekly_series_by_player

    cur = _current_season()
    series = get_weekly_series_by_player(cur, through_week=18) or {}
    payload = {}
    for row in current_values or []:
        pid = str(row.get("id") or "")
        if not pid:
            continue
        weeks = series.get(pid) or []
        pts = [w.get("ppr_pts") for w in weeks if w.get("ppr_pts") is not None]
        payload[pid] = {
            "id": pid, "position": row.get("position"),
            "ppg": round(sum(pts) / len(pts), 1) if pts else None,
            "ppg_games": len(pts),
        }
    return payload


def _production_raw(pool, seasons):
    """Assemble the raw bundle per player from production stores:
    value history (player_value_history, both formats in one call),
    trend series (player_advanced_metrics season rows + ranks),
    weekly series for both seasons (player_weekly_metrics merged with
    player_weekly_advanced_metrics, the same merge the
    /api/player-weekly-metrics endpoint serves)."""
    from data_building.advanced_metrics import (
        get_player_metric_ranks, get_player_metrics_by_season,
        get_player_weekly_adv_series)
    from data_building.player_value_history import get_player_value_history
    from data_building.weekly_metrics import get_player_weekly_series

    PRI, CUR = seasons
    raw = {}
    for p in pool:
        pid = str(p["id"])
        hist = get_player_value_history(pid, days=400, league_type="1qb",
                                        league_size=10) or []
        vh = {"history": [{"as_of_date": h.get("as_of_date"),
                           "value": h.get("value"),
                           "value_1qb": h.get("value_1qb"),
                           "value_sf": h.get("value_sf")}
                          for h in hist]}
        metrics_wanted = _endpoint_valid_trend_metrics(pid, p["position"], seasons)
        series = {}
        ranks = {}
        counts = {}
        for season in (PRI, CUR):
            row = get_player_metrics_by_season(pid, season) or {}
            r = get_player_metric_ranks(pid, season) or {}
            ranks.update({(m, season): v for m, v in (r.get("ranks") or {}).items()})
            counts.update({(m, season): v for m, v in (r.get("counts") or {}).items()})
            for m in metrics_wanted:
                series[(m, season)] = row.get(m)
        tr = {"series": series, "ranks": ranks, "counts": counts}

        def _weeks(season):
            # Replicates the /api/player-weekly-metrics merge exactly:
            # advanced rows are keyed by week, create a row when usage
            # has none, and overwrite every non-week field they carry.
            out = [dict(w) for w in (get_player_weekly_series(pid, season) or [])]
            adv = get_player_weekly_adv_series(pid, season) or []
            if adv:
                by_week = {int(w["week"]): w for w in out
                           if w.get("week") is not None}
                for adv_row in adv:
                    if adv_row.get("week") is None:
                        continue
                    wk = int(adv_row["week"])
                    target = by_week.get(wk)
                    if target is None:
                        target = {"week": wk}
                        out.append(target)
                        by_week[wk] = target
                    for key, value in adv_row.items():
                        if key != "week":
                            target[key] = value
                out.sort(key=lambda w: int(w.get("week") or 0))
            return {"weeks": out}

        raw[pid] = {"vh": vh, "tr": tr, "wk": _weeks(CUR), "wk25": _weeks(PRI)}
    return raw


def _production_injury_data(pool, seasons):
    """Injury layer from the same nflverse files the breakout engine
    already downloads into the cache dir (injury reports + weekly
    rosters), plus the site's schedule cache for game dates. Team codes
    are normalized to the canonical (Sleeper) codes the schedules use;
    the crosswalk is built from the roster files' own sleeper_id column
    with the production GSIS->Sleeper map as backfill."""
    import csv as _csv
    import os as _os
    from datetime import datetime as _dt

    from data_building.breakout_engine.reconstruction import (
        INJURIES_URL, _download_csv)
    from utils.data_cache import path_week_schedule
    from utils.nfl import canon_team

    PRI, CUR = seasons
    report_rows, roster_rows = [], []
    for season in seasons:
        # INJURIES_URL is the nflverse-data release the breakout engine
        # and nfl_game_data read; the old nflverse/nfldata repo path
        # 404s, which silently emptied the report arm of the injury
        # reconstruction (roster-only records, understated missed
        # weeks) in any environment without a warm download cache.
        ipath = _download_csv(
            INJURIES_URL.format(season=season),
            f"nflverse_injuries_{season}.csv", max_age_hours=24 * 7)
        if ipath and _os.path.exists(ipath):
            with open(ipath, newline="", encoding="utf-8") as fh:
                report_rows.extend(_csv.DictReader(fh))
        rpath = _download_csv(
            f"https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_{season}.csv",
            f"nflverse_roster_weekly_{season}.csv", max_age_hours=24 * 7)
        if rpath and _os.path.exists(rpath):
            with open(rpath, newline="", encoding="utf-8") as fh:
                roster_rows.extend(_csv.DictReader(fh))
    xw = {}
    for r in roster_rows:
        if r.get("gsis_id") and r.get("sleeper_id"):
            xw[str(r["sleeper_id"])] = r["gsis_id"]
    if len(xw) < 1000:
        try:
            from data_building.external_data.nflverse_metrics import _gsis_to_sleeper
            for g, s in (_gsis_to_sleeper() or {}).items():
                xw.setdefault(str(s), g)
        except Exception:
            pass
    game_rows = []
    seen_games = set()
    for season in seasons:
        for wk in range(1, 19):
            try:
                path = path_week_schedule(season, wk)
            except Exception:
                continue
            if not path or not _os.path.exists(path):
                continue
            try:
                import json as _json
                with open(path, encoding="utf-8") as fh:
                    games = _json.load(fh) or []
            except Exception:
                continue
            for g in games:
                key = (season, g.get("home"), g.get("away"), g.get("gameDate"))
                if key in seen_games or not g.get("gameDate"):
                    continue
                seen_games.add(key)
                try:
                    gameday = _dt.strptime(str(g["gameDate"]), "%Y%m%d").date()
                except Exception:
                    continue
                game_rows.append({"season": season, "week": wk,
                                  "home_team": g.get("home"), "away_team": g.get("away"),
                                  "gameday": gameday, "game_type": "REG"})
    # report/roster team codes are nflverse-style; canonicalize to match
    # the schedule codes used for played-week reconstruction.
    for r in report_rows:
        if r.get("team"):
            r["team"] = canon_team(r["team"]) or r["team"]
    for r in roster_rows:
        if r.get("team"):
            r["team"] = canon_team(r["team"]) or r["team"]
    for g in game_rows:
        g["home_team"] = canon_team(g["home_team"]) or g["home_team"]
        g["away_team"] = canon_team(g["away_team"]) or g["away_team"]
    return load_injury_data(report_rows, roster_rows, game_rows, xw, seasons)


def _sf_current_values():
    """Superflex current values for the full valued population:
    {player_id: {"value_sf": float, "position", "team", "age"}}.

    The current-values loader filters on value_1qb > 0 (its WHERE
    clause), so a player valued only in Superflex never reaches it;
    the SF pool needs its own read of player_values. The SF value is
    COALESCE(calibrated_value_sf, value_sf) — the chain the
    value-history endpoint scales its SF series to — with NO fallback
    to the 1QB column: a missing SF value is a gap, not a price at the
    1QB level (the history endpoint's documented stance). A stored
    calibrated 0 therefore excludes a player even when his raw model
    SF value is positive, exactly as the loader's calibrated value
    gates the 1QB pool. Fails open to {} (the SF pool then simply
    mirrors what the loader population carries)."""
    from dashboard_services.db import get_conn

    out = {}
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT player_id AS id,
                           COALESCE(calibrated_value_sf, value_sf) AS value_sf,
                           position, age, team
                    FROM player_values
                    WHERE COALESCE(calibrated_value_sf, value_sf) > 0
                      AND (position IS NULL OR position != 'PICK')
                    """
                )
                rows = cur.fetchall()
    except Exception:
        return out
    for row in rows:
        row = dict(row)
        pid = str(row.get("id") or "")
        val = fnum(row.get("value_sf"))
        if pid and val is not None and val > 0:
            out[pid] = {"value_sf": val, "position": row.get("position"),
                        "team": row.get("team"), "age": row.get("age")}
    return out


def build_production_inputs():
    """Everything run_pool needs, from production stores. Returns
    (pools, payloads, raw, inj_data, seasons) with pools / payloads
    keyed by format ("1qb" / "sf").

    Pools are built PER FORMAT (Kaedon ruling): a player enters a
    format's pool iff his current value in that format is > 0 — the
    1QB pool from the calibrated-values loader (exactly the population
    the league-players dynasty payload serves), the SF pool from
    _sf_current_values(), which also reaches players valued only in
    Superflex. Each pool row's "value" is that format's current value,
    so a format's percentiles, changes and stored rows are computed
    from its own value series end to end. The production-rank payload
    is likewise per format: the SF payload population includes the
    SF-only players. raw / inj_data are format-independent and are
    built once over the union of both pools."""
    from dashboard_services.player_value_history import load_current_values_from_db

    CUR = _current_season()
    seasons = (CUR - 1, CUR)
    current = load_current_values_from_db() or []
    sf_map = _sf_current_values()

    # One identity record per valued player, carrying both formats'
    # current values; the format pools are views over these records.
    base = {}
    for row in current:
        pos = row.get("position")
        pid = str(row.get("id") or "")
        if pos not in POSITIONS or not pid:
            continue
        base[pid] = {
            "id": pid, "name": row.get("name"), "position": pos,
            "team": row.get("team"), "age": row.get("age"),
            "value_1qb": fnum(row.get("value")),
            "value_sf": (sf_map.get(pid) or {}).get("value_sf"),
        }
    # Superflex-only players: valued in SF, absent from the
    # 1QB-filtered loader output. Identity fields mirror the loader's
    # own resolution (players index for name / team / age).
    extra_ids = [pid for pid in sf_map if pid not in base]
    if extra_ids:
        try:
            from utils.utils import load_players_index
            players_index = load_players_index() or {}
        except Exception:
            players_index = {}
        for pid in extra_ids:
            info = sf_map[pid]
            pos = info.get("position")
            if pos not in POSITIONS:
                continue
            pdata = players_index.get(pid) or {}
            age = info.get("age")
            if not age and pdata.get("bDay"):
                try:
                    from dashboard_services.service import age_from_bday
                    age = age_from_bday(pdata["bDay"])
                except Exception:
                    age = None
            base[pid] = {
                "id": pid, "name": pdata.get("name"), "position": pos,
                "team": info.get("team") or pdata.get("team"), "age": age,
                "value_1qb": None, "value_sf": info.get("value_sf"),
            }

    def _pool(fmt_key):
        pool = []
        for rec in base.values():
            val = rec[fmt_key]
            if val is None or val <= 0:
                continue
            pool.append({
                "id": rec["id"], "name": rec["name"], "position": rec["position"],
                "team": rec["team"], "age": rec["age"], "value": val,
                # The prototype's pool rows were league-players payload
                # rows and therefore carried the payload PPG fields its
                # feature builder reads directly off the pool row; they
                # are backfilled from the format's payload below.
                "ppg": None, "ppg_games": None,
            })
        return pool

    pools = {"1qb": _pool("value_1qb"), "sf": _pool("value_sf")}
    union, seen = [], set()
    for pool in pools.values():
        for row in pool:
            if row["id"] not in seen:
                seen.add(row["id"])
                union.append(row)

    payloads = {"1qb": _production_payload(current)}
    if extra_ids:
        sf_population = list(current) + [
            {"id": pid, "position": base[pid]["position"]}
            for pid in extra_ids if pid in base]
        payloads["sf"] = _production_payload(sf_population)
    else:
        payloads["sf"] = payloads["1qb"]
    for fmt, pool in pools.items():
        payload = payloads[fmt]
        for row in pool:
            entry = payload.get(row["id"]) or {}
            row["ppg"] = entry.get("ppg")
            row["ppg_games"] = entry.get("ppg_games")

    raw = _production_raw(union, seasons)
    # Draft capital for the Next Wave signal: the site's stored draft
    # history (same source the prototype's payload carried).
    try:
        import json as _json
        import os as _os

        from utils.paths import PLAYER_HISTORY_DIR
        picks_path = _os.path.join(PLAYER_HISTORY_DIR, "nfl_draft_picks.json")
        with open(picks_path, encoding="utf-8") as fh:
            picks = (_json.load(fh) or {}).get("picks") or {}
        for pool in pools.values():
            for p in pool:
                pick = picks.get(str(p["id"]))
                if pick is not None:
                    p.setdefault("historical", {}) \
                        .setdefault("trend_feats", {})["nfl_draft_pick"] = pick
    except Exception:
        pass
    inj_data = _production_injury_data(union, seasons)
    return pools, payloads, raw, inj_data, seasons


def compute_value_profiles(store=True):
    """Full compute for both formats, each on its own pool and its own
    payload population. Returns {format: results}."""
    pools, payloads, raw, inj_data, seasons = build_production_inputs()
    out = {}
    for fmt, key in (("1qb", "value_1qb"), ("sf", "value_sf")):
        results, coverage, latest = run_pool(pools[fmt], payloads[fmt], raw,
                                             inj_data, value_key=key)
        out[fmt] = results
    if store:
        store_value_profiles(out)
    return out
