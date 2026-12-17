"""Player value categories (dynasty asset classification).

A MONTHLY SNAPSHOT classification of dynasty assets: values keep
updating daily, but a player's category is frozen between snapshots
and only moves when the monthly snapshot regenerates (Kaedon ruling,
2026-12-16). Since the Dec 2026 unification this snapshot is THE
primary classification every display surface shows: the By Category
view, the player modal's Category section and the rankings payloads
all read it through get_value_categories(); the daily descriptive
value profiles (dashboard_services.value_profiles) remain only as an
internal input (team labels) and as the trait source. One category
per player for BOTH 1QB and
Superflex: the classification gates on a best-of cross-positional
overall value rank (the better of the player's 1QB and SF overall
ranks: the classification is not format-dependent, and a player who
is super valuable in Superflex is still a valuable asset in 1QB), so
format changes values and order, never the category. This
supersedes the per-format pooling of PR #3592 for the primary
category.

The twelve categories, in display order: Blue Chip, Centerpiece,
On the Rise, Next Wave, Locked-In Starter, Final Window, Fading Star,
Fading Asset, Reliable Depth, Next Man Up, Stash, Roster Fringe.

The classifier is a faithful port of the validated prototype
(~/workspace/value-profiles-v1, formula_v7 -> insulation_v9): a
3-year outlook on how secure / insulated an asset's value is, from
insulation (age curve, PPG percentile, role quality, value stability,
tenure), best-of value rank, age gates/caps, a production leg for
Blue Chip, realized-vs-open ceiling for Blue Chip vs Centerpiece,
multi-year decline legs for the Fading labels (injury-blocked: a
decline measured across 3+ missed games THIS season never counts;
the missed-games input is the clean per-season injury detail, never
a cumulative multi-season count), and a handcuff leg for Next Man Up.

Production inputs reuse the value-profiles plumbing
(build_production_inputs + run_pool), restricted to the TOP 500
players by dynasty value (Kaedon ruling, 2026-12-16): every
percentile and rank leg, in run_pool's composites and in this
classifier, is computed over that 500-player pool, the population
the gates read as their universe. Each row's SF value is attached
for the best-of rank; the healthy-sample PPG is the run's
ppg_cur_h, the same documented substitution the profiles module
makes for payload PPG. starter_seasons_prior is replaced with a
career count over every stored advanced-metrics season (see
_career_starter_seasons): build_production_inputs' trend adapter
loads only the prior/current seasons, capping the run count at 1
and starving every tenure gate, while the prototype read the trend
endpoint, which serves all stored seasons.

Draft picks are classified by the expected rookie drafted at the
slot, not by the pick's own value: when the expected player for a
pick is in the classified player pool, the pick inherits HIS
category; until then the slot mapping is the fallback (the 2027
early 1st is the Jeremiah Smith placeholder: Blue Chip until Smith
is in the data, then it ties to his actual category).

Storage: player_value_categories table, one row per asset (players
and picks), fully replaced by each snapshot run and stamped with the
snapshot date. The read path fails closed: no snapshot (or any read
error) returns {}, and the Rankings page hides the By Category view
entirely rather than painting an empty or stale classification.
Rebuild entry point: data_building.build_value_categories
.run_value_categories (monthly cron service value-category-snapshot,
NOT the daily job).
"""
from __future__ import annotations

import logging
from datetime import date

logger = logging.getLogger(__name__)

POSITIONS = ("QB", "RB", "WR", "TE")

CATEGORY_ORDER = (
    "Blue Chip", "Centerpiece", "On the Rise", "Next Wave",
    "Locked-In Starter", "Final Window", "Fading Star", "Fading Asset",
    "Reliable Depth", "Next Man Up", "Stash", "Roster Fringe",
)

_AGE_CAP = {"RB": 29, "WR": 31, "TE": 32, "QB": 36}
_FW_AGE = {"RB": 28.5, "WR": 30, "TE": 31, "QB": 34}
_CP_AGE = {"RB": 27.5, "WR": 29.5, "TE": 30.5, "QB": 32}
_AGE_CURVES = {"RB": (22, 26, 30), "WR": (22, 28, 32),
               "TE": (23, 29, 34), "QB": (23, 32, 38)}


# ------------------------------------------------------- classifier core
def _age_score(pos, age):
    lo, mid, hi = _AGE_CURVES.get(pos, (22, 28, 33))
    if age <= lo + 1:
        return 100
    if age <= mid:
        return 100 - (age - (lo + 1)) / (mid - (lo + 1)) * 25
    if age <= hi:
        return 75 - (age - mid) / (hi - mid) * 55
    return max(5, 20 - (age - hi) * 5)


def _assign_category(r, season_key):
    pos = r["position"]
    vr = r.get("value_rank") or 999
    pr = r.get("ppg_rank") or 999
    pr_known = r.get("ppg_rank") is not None
    ins = r["_ins"]
    age = r["age"]
    seasons = r.get("starter_seasons_prior") or 0
    chg90 = r.get("chg90") or 0
    off = r.get("off_peak") or 0
    chg180 = r.get("chg180") or 0
    # Clean THIS-season missed-games count from the per-season injury
    # detail; never a cumulative multi-season field.
    missed = len((((r.get("inj_detail") or {}).get(season_key) or {})
                  .get("missed")) or [])
    if pr_known and seasons >= 3 and (
            (age >= _FW_AGE[pos] and pr <= 15)
            or (age >= 32.5 and seasons >= 8 and pr <= 22 and pos != "QB")):
        return "Final Window"
    realized = seasons >= 2 or (seasons >= 1 and ins >= 84 and vr <= 5)
    prod_ok = (pr_known and pr <= 6) or (
        r.get("_hppg_rank") is not None and r["_hppg_rank"] <= 6
        and missed >= 3)
    if (ins >= 83 and r["_bovr"] <= 24 and age <= _AGE_CAP[pos]
            and realized and prod_ok):
        return "Blue Chip"
    if age <= _CP_AGE[pos] and (
            (ins >= 78 and r["_bovr"] <= 45)
            or (ins >= 75 and r["_bovr"] <= 35)
            or (ins >= 72 and r["_bovr"] <= 25)
            or (age < 25 and r["_bovr"] <= 50 and pr_known and pr <= 12)):
        return "Centerpiece"
    peak = ((r.get("value") or 0) / (1 + off / 100)) if off > -100 else 0
    if (pr_known and peak >= 300 and off <= -25 and chg180 <= -15
            and (r.get("fam_decay_n") or 0) >= 2 and ins < 72 and vr <= 30
            and age >= 25.5 and seasons >= 2 and missed < 3):
        return "Fading Star"
    if pr_known and chg90 < -8 and ins < 58 and vr <= 40 and missed < 3:
        return "Fading Asset"
    rise_cap = 29 if pos == "QB" else 27
    if age <= rise_cap and ins >= 58 and vr <= 28 and chg90 > 5:
        return "On the Rise"
    if age <= 24.5 and vr <= 38 and seasons <= 2 and ((not pr_known) or pr > 15):
        return "Next Wave"
    if (vr <= 24 and ins >= 45) or (vr <= 30 and ins >= 70):
        return "Locked-In Starter"
    if (pos == "RB" and r.get("_rb2_behind_elite") and vr >= 35
            and ins < 62 and age <= 29):
        return "Next Man Up"
    if vr <= 50 and ins >= 38:
        return "Reliable Depth"
    if age <= 25.5 and vr <= 75:
        return "Stash"
    return "Roster Fringe"


def compute_player_categories(rows, *, season_key="2026"):
    """Classify prototype-shaped player rows into value categories.

    Each row carries the feature fields the gates read (name, position,
    team, age, value, value_rank, ppg, ppg_rank, ppg26_h, roleq_pct,
    starter_seasons_prior, chg90, chg180, off_peak, fam_decay_n,
    inj_detail) plus value_sf for the best-of rank. Returns one dict
    per row: {id, name, position, team, category, insulation}.
    """
    rows = [dict(r) for r in rows]
    bypos = {}
    for r in rows:
        bypos.setdefault(r["position"], []).append(r)
    s1 = sorted(rows, key=lambda x: -(x.get("value") or 0))
    for i, r in enumerate(s1):
        r["_ovr1"] = i + 1
    s2 = sorted(rows, key=lambda x: -(x.get("value_sf") or 0))
    for i, r in enumerate(s2):
        r["_ovrsf"] = i + 1
    for r in rows:
        r["_bovr"] = min(r["_ovr1"], r["_ovrsf"])
    for pos, lst in bypos.items():
        s = sorted(lst, key=lambda x: -(x.get("ppg") or 0))
        for i, r in enumerate(s):
            r["_ppg_pct"] = 100 * (1 - i / max(1, len(s) - 1))
        sh = sorted([x for x in lst if x.get("ppg26_h")],
                    key=lambda x: -x["ppg26_h"])
        for i, x in enumerate(sh):
            x["_hppg_rank"] = i + 1
    for r in rows:
        r.setdefault("_hppg_rank", None)
    # Next Man Up leg: the RB2 by value on a team whose RB1 is a
    # top-10 value-rank back.
    rb_by_team = {}
    for r in rows:
        if r["position"] == "RB":
            rb_by_team.setdefault(r.get("team"), []).append(r)
    for lst in rb_by_team.values():
        lst.sort(key=lambda x: -(x.get("value") or 0))
        if len(lst) > 1 and (lst[0].get("value_rank") or 999) <= 10:
            lst[1]["_rb2_behind_elite"] = True
    for r in rows:
        r.setdefault("_rb2_behind_elite", False)
    for r in rows:
        a = _age_score(r["position"], r["age"])
        stab = max(0, min(100, 100 + (r.get("off_peak") or 0) * 1.6
                          + (r.get("chg180") or 0) * 0.15))
        ten = min(100, 45 + 18 * (r.get("starter_seasons_prior") or 0))
        r["_ins"] = (0.30 * a + 0.25 * r["_ppg_pct"]
                     + 0.20 * (r.get("roleq_pct") or 40)
                     + 0.15 * stab + 0.10 * ten)
    return [
        {"id": r.get("id"), "name": r["name"], "position": r["position"],
         "team": r.get("team"),
         "category": _assign_category(r, season_key),
         "insulation": round(r["_ins"], 1)}
        for r in rows
    ]


# ------------------------------------------------------- picks
# The known-headliner map: pick id -> (expected player, placeholder
# category used until that player is in the classified pool). The
# 2027 early 1st is Jeremiah Smith's pick: Blue Chip placeholder
# until Smith is in the data, then the pick ties to his category.
EXPECTED_PICK_PLAYERS = {
    "2027_1_early": ("Jeremiah Smith", "Blue Chip"),
    "2027_1_01": ("Jeremiah Smith", "Blue Chip"),
}


def pick_display_name(pick_id):
    """'2027_1_early' -> '2027 1st (Early)'; '2027_1_01' -> '2027 1.01'.
    Mirrors the league-players payload builder's pick naming."""
    parts = str(pick_id).split("_")
    if len(parts) >= 3:
        yr, rnd_s, third = parts[0], parts[1], "_".join(parts[2:])
        try:
            rnd = int(rnd_s)
            sfx = {1: "st", 2: "nd", 3: "rd"}.get(rnd, "th")
            bkt = {"early": "Early", "mid": "Mid", "late": "Late"}.get(
                third.lower())
            if bkt:
                return f"{yr} {rnd}{sfx} ({bkt})"
            return f"{yr} {rnd}.{int(third):02d}"
        except (ValueError, TypeError):
            return str(pick_id).replace("_", " ")
    return str(pick_id).replace("_", " ")


def pick_id_from_name(name):
    """'2027 1st (Early)' -> '2027_1_early'; '2027 1.01' -> '2027_1_01'.
    Inverse of pick_display_name, for pick rows that carry only the
    display name."""
    import re

    m = re.match(r"^(\d{4})\s+(\d+)(?:st|nd|rd|th)\s+\((Early|Mid|Late)\)$",
                 str(name or "").strip())
    if m:
        return f"{m.group(1)}_{m.group(2)}_{m.group(3).lower()}"
    m = re.match(r"^(\d{4})\s+(\d+)\.(\d+)$", str(name or "").strip())
    if m:
        return f"{m.group(1)}_{m.group(2)}_{int(m.group(3)):02d}"
    return None


def parse_pick_id(pick_id):
    """Pick id -> (year, round, bucket) with bucket in Early/Mid/Late,
    or None when the id is not a draft pick. Numeric slots map to
    buckets by 12-team thirds (1-4 Early, 5-8 Mid, 9+ Late); a generic
    round pick (no slot) reads as Mid."""
    parts = str(pick_id or "").split("_")
    if len(parts) < 2:
        return None
    try:
        year = int(parts[0])
        rnd = int(parts[1])
    except (ValueError, TypeError):
        return None
    if len(parts) < 3:
        return year, rnd, "Mid"
    third = parts[2].lower()
    if third in ("early", "mid", "late"):
        return year, rnd, third.capitalize()
    try:
        slot = int(third)
    except (ValueError, TypeError):
        return None
    return year, rnd, ("Early" if slot <= 4 else "Mid" if slot <= 8
                       else "Late")


def _pick_slot_category(rnd, bucket):
    """Category of the expected rookie drafted at this slot (the
    fallback until the expected player is in the data)."""
    if rnd == 1:
        return "Next Wave" if bucket == "Late" else "Centerpiece"
    if rnd == 2:
        return "Next Wave" if bucket == "Early" else "Stash"
    return "Roster Fringe"


def compute_pick_categories(picks, player_category_by_name):
    """Classify draft picks by the expected rookie at the slot.

    picks: [{id, name, value, sf_value}]. player_category_by_name:
    {player name: category} from the same snapshot's player run; when
    a pick's expected player (EXPECTED_PICK_PLAYERS) is in it, the
    pick inherits his category. Returns [{id, name, category}].
    """
    out = []
    for p in picks or []:
        pid = str(p.get("id") or pick_id_from_name(p.get("name")) or "")
        parsed = parse_pick_id(pid)
        if parsed is None:
            continue
        _, rnd, bucket = parsed
        category = _pick_slot_category(rnd, bucket)
        expected = EXPECTED_PICK_PLAYERS.get(pid)
        if expected is not None:
            player_name, placeholder = expected
            category = player_category_by_name.get(player_name, placeholder)
        out.append({"id": pid, "name": p.get("name") or pick_display_name(pid),
                    "category": category})
    return out


# ------------------------------------------------------- production adapter
# The classified pool: the top 500 players by dynasty value (Kaedon
# ruling, 2026-12-16). The first live snapshot classified the full
# ~1,275-player 1QB pool and the gates' percentile denominators moved
# under them (a mid-tier back's PPG percentile is read against every
# rostered back in the bigger pool), ballooning Centerpiece and
# shifting every boundary; the gates are tuned on a bounded pool of
# dynasty-relevant assets.
POOL_SIZE = 500


def _career_starter_seasons(cur_season, positions_by_id):
    """{player_id: prior starter seasons} counted with composites'
    exact rule (snap_share >= 85 for QBs, >= 55 for everyone else,
    fraction-or-percent normalized) over EVERY season stored in
    player_advanced_metrics before cur_season, coalescing each
    season to its newest snapshot like get_player_metrics_by_season.

    run_pool's own starter_seasons_prior cannot be used for the
    category gates: _production_raw loads trend metrics for the
    prior/current seasons only, so the count caps at 1, Final
    Window's >= 3 tenure gate can never fire, Fading Star's >= 2 is
    nearly dead, and Blue Chip's realized-ceiling leg degrades. The
    prototype's rows carried true career counts because it read the
    trend endpoint, which serves all stored seasons. Fails open to
    {} (rows then keep the run_pool count)."""
    from dashboard_services.db import get_conn
    from dashboard_services.value_profiles import fnum

    out = {}
    if not positions_by_id:
        return out
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT player_id, season, snap_share
                    FROM player_advanced_metrics
                    WHERE player_id = ANY(%s)
                      AND season IS NOT NULL AND season < %s
                      AND snap_share IS NOT NULL
                    ORDER BY player_id, season, as_of_date DESC
                    """,
                    (list(positions_by_id), int(cur_season)),
                )
                fetched = cur.fetchall()
    except Exception:
        return out
    share = {}
    for row in fetched:
        row = dict(row)
        pid = str(row.get("player_id") or "")
        season = row.get("season")
        if not pid or season is None or (pid, season) in share:
            continue  # newest snapshot per (player, season) wins
        share[(pid, season)] = fnum(row.get("snap_share"))
    counts = {}
    for (pid, _season), v in share.items():
        if v is None:
            continue
        thr = 85 if positions_by_id.get(pid) == "QB" else 55
        if (v * 100 if v <= 1.5 else v) >= thr:
            counts[pid] = counts.get(pid, 0) + 1
    return counts


def _production_rows():
    """Feature rows for the classified pool from the value-profiles
    plumbing: run_pool over the top-POOL_SIZE slice of the 1QB pool
    (by dynasty value), each row carrying its SF value for the
    best-of rank, ppg26_h mapped from the run's healthy-sample PPG,
    and starter_seasons_prior replaced by the career count. Rows
    missing age or value cannot be classified honestly and are
    skipped (counted)."""
    from dashboard_services import value_profiles as vp

    pools, payloads, raw, inj_data, seasons = vp.build_production_inputs()
    pool = sorted(pools["1qb"],
                  key=lambda r: -(r.get("value") or 0))[:POOL_SIZE]
    results, _coverage, _latest = vp.run_pool(
        pool, payloads["1qb"], raw, inj_data, value_key="value_1qb")
    sf_map = vp._sf_current_values()
    career = _career_starter_seasons(
        seasons[1], {str(r.get("id")): r.get("position")
                     for r in results or []})
    rows = []
    skipped = 0
    for r in results or []:
        if r.get("age") is None or r.get("value") is None:
            skipped += 1
            continue
        row = dict(r)
        row["ppg26_h"] = r.get("ppg_cur_h")
        row["value_sf"] = (sf_map.get(str(r.get("id"))) or {}).get("value_sf")
        if str(r.get("id")) in career:
            row["starter_seasons_prior"] = career[str(r.get("id"))]
        rows.append(row)
    return rows, str(seasons[1]), skipped


def _production_picks():
    """Live pick assets from the pick value table (both formats),
    dead picks (draft already happened) excluded."""
    from dashboard_services.picks import is_dead_pick, load_pick_value_table

    table_1qb = load_pick_value_table(is_sf=False) or {}
    table_sf = load_pick_value_table(is_sf=True) or {}
    out = []
    for pid in sorted(set(table_1qb) | set(table_sf)):
        if is_dead_pick(pid):
            continue
        v = float(table_1qb.get(pid) or 0)
        vsf = float(table_sf.get(pid) or 0)
        if v <= 0 and vsf <= 0:
            continue
        out.append({"id": pid, "name": pick_display_name(pid),
                    "value": v, "sf_value": vsf})
    return out


def compute_value_categories(store=True):
    """Full monthly snapshot run. Returns a summary dict for the
    cron log line: {snapshot_date, players, picks, skipped}."""
    rows, season_key, skipped = _production_rows()
    players = compute_player_categories(rows, season_key=season_key)
    by_name = {p["name"]: p["category"] for p in players}
    picks = compute_pick_categories(_production_picks(), by_name)
    snapshot_date = date.today().isoformat()
    if store:
        store_value_categories(players, picks, snapshot_date)
    return {"snapshot_date": snapshot_date, "players": len(players),
            "picks": len(picks), "skipped": skipped}


# ------------------------------------------------------- storage
_CATEGORIES_TABLE = "player_value_categories"
_CACHE_TTL = 300.0
_CATEGORIES_CACHE = {"data": None, "ts": 0.0}


def init_value_categories_db():
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS player_value_categories (
                    asset_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    category TEXT NOT NULL,
                    insulation DOUBLE PRECISION,
                    snapshot_date DATE NOT NULL,
                    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
        conn.commit()


def store_value_categories(players, picks, snapshot_date):
    """Persist one snapshot. Replaces the table contents atomically
    (delete + insert in one transaction), stamped with the snapshot
    date, so the read path always serves exactly one frozen snapshot."""
    from dashboard_services.db import get_conn

    init_value_categories_db()
    rows = []
    for p in players or []:
        if p.get("id") is None:
            continue
        rows.append((str(p["id"]), "player", p["category"],
                     p.get("insulation"), snapshot_date))
    for p in picks or []:
        rows.append((str(p["id"]), "pick", p["category"], None,
                     snapshot_date))
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM player_value_categories")
            if rows:
                cur.executemany(
                    """
                    INSERT INTO player_value_categories
                        (asset_id, kind, category, insulation,
                         snapshot_date, computed_at)
                    VALUES (%s, %s, %s, %s, %s, NOW())
                    """,
                    rows,
                )
        conn.commit()
    _CATEGORIES_CACHE["data"] = None
    _CATEGORIES_CACHE["ts"] = 0.0
    return len(rows)


def get_value_categories():
    """Load the current snapshot, cached for a few minutes.
    Returns {"snapshot_date": "YYYY-MM-DD",
             "categories": {asset_id: category}}.
    Fails closed to {} when no snapshot exists or on any error: the
    By Category view must never paint an empty or partial
    classification as real."""
    import time as _time

    now = _time.time()
    if (_CATEGORIES_CACHE["data"] is not None
            and (now - _CATEGORIES_CACHE["ts"]) < _CACHE_TTL):
        return _CATEGORIES_CACHE["data"]
    out = {}
    try:
        from dashboard_services.db import get_conn
        init_value_categories_db()
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT asset_id, category, snapshot_date
                    FROM player_value_categories
                    """
                )
                rows = cur.fetchall()
        categories = {}
        snapshot_date = None
        for row in rows:
            # get_conn() cursors use psycopg's dict_row factory.
            row = dict(row)
            categories[str(row.get("asset_id"))] = row.get("category")
            sd = row.get("snapshot_date")
            if sd is not None:
                snapshot_date = sd.isoformat() if hasattr(sd, "isoformat") \
                    else str(sd)
        if categories and snapshot_date:
            out = {"snapshot_date": snapshot_date, "categories": categories}
    except Exception:
        return {}
    _CATEGORIES_CACHE["data"] = out
    _CATEGORIES_CACHE["ts"] = now
    return out
