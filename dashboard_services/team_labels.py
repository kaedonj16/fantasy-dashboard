"""Descriptive team value labels for the Teams page.

Aggregates the player value profiles (dashboard_services.value_profiles)
over a league's rosters: every team's dynasty value composition (which
player tiers its value sits in, its pick capital, its bench depth) earns
one primary label and at most one displayed trait. Labels are
composition descriptors, percentile-ranked within the league; a team's
record is never an input, and total value rank alone decides nothing.

Gates are the settled prototype system (value-profiles-v1 team labels
v4 / v3.1): precedence Contender -> Aging Core -> Win-Now Window ->
Deep Roster -> Top-Heavy -> Rebuilder -> Fading Core (residual
precedence) -> Middle Pack (the honest residual). Keeper leagues get
the Young Core presentation of Rebuilder plus a keeper-core Contender
lens on the top-5 core; the Rebuilder win-now cap is settled at 8%.

Display rule (Kaedon, 2026-12-21): the primary is NOT shown on the
Teams cards. The competitive window (calculate_roster_grade's
win_window) is the card's only primary label; this module's trait is
the secondary tag beside it. Two primaries in one row contradicted
each other (a Win-Now Window label beside a Rebuilding window). The
primary is still computed and returned: the trait gates and the
fixture panel are audited against it, and it stays available to any
future single-label surface.

This module is pure computation over plain inputs so the Teams page can
compute labels per league at page-build time (the page body is cached
per league, and player profiles refresh daily, so labels never sit on
a stale snapshot). The page builder assembles the inputs from its ctx:
rosters / standings, the league-format dynasty value lookup, the
stored player profiles for the league's format, and draft-pick assets
priced with the site's pick values.

Coverage guard (fail closed): labels are only as good as the player
profiles underneath them. Each team input may carry ``total_value``
(the dynasty value of ALL its valued rostered players, profiled or
not); the profiled share of that value is the team's coverage. When
the league's coverage, or any single team's, falls below
COVERAGE_FLOOR, no label is produced for it: a missing label is
acceptable, a wrong one is not. (Shipped 2026-12-13 after the profile
table sat empty in production and every gated share collapsed to
zero, leaving the league reading Middle Pack / Rebuilder.)
"""
from __future__ import annotations

# One-line definitions, shared by the Teams page legend and the label
# popover. Market / composition framing, descriptive only.
TEAM_LABEL_DEFINITIONS = {
    "Contender": "Elite value at the top of the roster, almost nothing declining, and the scoring to match.",
    "Win-Now Window": "Producing now off veteran value, with no elite base underneath to sustain it.",
    "Rebuilder": "Value sits in young players and draft picks, built for future seasons over this one.",
    "Young Core": "The keeper version of a rebuild: value in a young core, without the multi-year teardown.",
    "Deep Roster": "Value spread through the middle of the roster, playable depth instead of one headline name.",
    "Top-Heavy": "A few players carry the roster's value, with little behind them if one goes down.",
    "Aging Core": "A real share of the roster's value is old and falling at the same time.",
    "Fading Core": "A young roster whose value is already sliding, decline without the age excuse.",
    "Middle Pack": "No dominant shape. Nothing about the build stands out in any direction.",
    "Cliff Risk": "A real share of team value sits in players carrying stacked decline risk.",
    "Hollow Value": "Part of the team's value jumped in price without production underneath it.",
    "Dead Weight": "Bottom roster spots hold value that earns nothing, with no pick stash to offset it.",
    "Loaded Bench": "A third or more of the team's value sits outside its best lineup, as depth or trade ammo.",
}

PRIMARY_LABELS = [
    "Contender", "Aging Core", "Win-Now Window", "Deep Roster",
    "Top-Heavy", "Rebuilder", "Young Core", "Fading Core", "Middle Pack",
]
TRAIT_LABELS = ["Cliff Risk", "Hollow Value", "Dead Weight", "Loaded Bench"]

# Player-primary groups, as shares of a team's roster value.
# "Cornerstone" is the legacy stored name for "Blue Chip" (renamed
# Dec 2026): get_value_profiles() maps it at the read layer, but both
# strings stay accepted here while pre-rename rows remain in the
# player_value_profiles table.
_GROUPS = {
    "elite_cert": {"Blue Chip", "Cornerstone", "Prime Core"},
    "top_priced": {"Blue Chip", "Cornerstone", "Prime Core", "Core Priced"},
    "risers": {"On the Rise", "Rising Mid"},
    "win_now": {"Win-Now Vet", "Bridge"},
    "young": {"Next Wave", "Stash"},
    "declining": {"Fading Star", "Fading Asset"},
    "mid": {"Steady Piece", "Roster Depth"},
    "bottom": {"Roster Fringe"},
}
# Player traits that mark decline risk under a price (displayed trait only).
_CLIFF_TRAITS = {"Cliff Edge", "Uninsulated"}

# Minimum share of a team's (or league's) rostered dynasty value that
# must carry a player profile before any label is computed from it.
# Healthy operation sits far above this (the unprofiled tail is
# kickers, defenses and deep stashes, a few percent of value); the
# broken state that motivated the guard measured 0%.
COVERAGE_FLOOR = 0.5

_FLEX_SLOTS = {
    "FLEX": {"RB", "WR", "TE"},
    "SUPER_FLEX": {"QB", "RB", "WR", "TE"},
    "REC_FLEX": {"WR", "TE"},
    "WRRB_FLEX": {"RB", "WR"},
}


def _pct(values, x):
    """Percentile convention: 100 * (# strictly below) / n, within league."""
    n = len(values)
    if not n:
        return 0.0
    return 100.0 * sum(1 for v in values if v < x - 1e-12) / n


def _band_for_slot(slot, n):
    """Standings-projected pick band (prototype rule): thirds of the
    league, early picks first."""
    if slot <= round(n / 3):
        return "early"
    if slot <= round(2 * n / 3):
        return "mid"
    return "late"


def _optimal_bench_value(players, roster_positions):
    """Value that cannot crack the team's own best lineup: fill the
    league's actual slots by value, position-aware (single-position
    slots first, then flexes, super-flex last)."""
    slots = []
    for pos in roster_positions or []:
        if pos in ("QB", "RB", "WR", "TE"):
            slots.append({pos})
        elif pos in _FLEX_SLOTS:
            slots.append(set(_FLEX_SLOTS[pos]))
    avail = sorted(players, key=lambda p: -(p.get("value") or 0.0))
    used = set()
    opt_val = 0.0
    for elig in sorted(slots, key=len):
        for i, p in enumerate(avail):
            if i not in used and p.get("position") in elig:
                used.add(i)
                opt_val += p.get("value") or 0.0
                break
    total = sum(p.get("value") or 0.0 for p in players)
    return total - opt_val


def _team_measures(team, pick_value):
    players = team.get("players") or []
    roster_value = sum(p.get("value") or 0.0 for p in players)
    assets = roster_value + pick_value
    groups = {}
    for gname, prims in _GROUPS.items():
        groups[gname] = sum(
            p.get("value") or 0.0 for p in players if p.get("primary") in prims)

    def share(num, den):
        return (num / den) if den else 0.0

    cliff = [p for p in players if p.get("trait") in _CLIFF_TRAITS]
    hollow = [p for p in players if p.get("trait") == "Hollow Pop"]
    backed = [p for p in players if p.get("trait") == "Backed Pop"]
    vals = sorted((p.get("value") or 0.0 for p in players), reverse=True)
    age_num = sum((p.get("value") or 0.0) * p["age"] for p in players if p.get("age"))
    age_den = sum(p.get("value") or 0.0 for p in players if p.get("age"))
    bench_val = _optimal_bench_value(players, team.get("_roster_positions"))
    # Keeper core: the top-5 players by value are what a keeper manager
    # actually keeps; the lens reads elite certification inside that core.
    by_val = sorted(players, key=lambda p: -(p.get("value") or 0.0))
    top5_players = by_val[:5]
    top5_total = sum(p.get("value") or 0.0 for p in top5_players)
    top5_elite = sum(
        p.get("value") or 0.0 for p in top5_players
        if p.get("primary") in _GROUPS["elite_cert"])
    return {
        "roster_value": roster_value,
        "pick_value": pick_value,
        "assets": assets,
        "elite_cert": share(groups["elite_cert"], roster_value),
        "top_priced": share(groups["top_priced"], roster_value),
        "risers": share(groups["risers"], roster_value),
        "win_now": share(groups["win_now"], roster_value),
        "young": share(groups["young"], roster_value),
        "declining": share(groups["declining"], roster_value),
        "mid": share(groups["mid"], roster_value),
        "bottom": share(groups["bottom"], roster_value),
        "bench": share(bench_val, roster_value),
        "pick_share": share(pick_value, assets),
        "future": share(groups["young"] + groups["risers"] + pick_value, assets),
        "cliff_share": share(sum(p.get("value") or 0.0 for p in cliff), roster_value),
        "hollow_share": share(sum(p.get("value") or 0.0 for p in hollow), roster_value),
        "fringe_assets": share(groups["bottom"], assets),
        "fringe_roster": share(groups["bottom"], roster_value),
        "core_total": roster_value,
        "pf": float(team.get("pf") or 0.0),
        "wtd_age": (age_num / age_den) if age_den else 0.0,
        "top1_share": share(vals[0], roster_value) if vals else 0.0,
        "top3_share": share(sum(vals[:3]), roster_value),
        "core5_elite": share(top5_elite, top5_total),
        "cliff_n": len(cliff),
        "hollow_n": len(hollow),
        "backed_n": len(backed),
        "fringe_n": sum(1 for p in players if p.get("primary") == "Roster Fringe"),
        "unvalued": max(int(team.get("roster_count") or len(players)) - len(players), 0),
    }


def _popover_stats(primary, trait, m, pf_rank, n_teams):
    """The 2-3 composition numbers shown in the label popover: the
    primary's own gate measures first, the trait's measure when a trait
    is displayed, points-for rank as the filler third."""
    rows = []

    def share(label, key):
        rows.append({"label": label, "value": f"{m[key] * 100:.1f}%"})

    if primary == "Contender":
        share("Elite value", "elite_cert")
        share("Declining value", "declining")
    elif primary == "Aging Core":
        share("Declining value", "declining")
        rows.append({"label": "Value-weighted age", "value": f"{m['wtd_age']:.1f}"})
    elif primary == "Win-Now Window":
        share("Win-now value", "win_now")
        share("Elite value", "elite_cert")
    elif primary == "Deep Roster":
        share("Mid-tier value", "mid")
        share("Bench value", "bench")
    elif primary == "Top-Heavy":
        share("Top-3 share", "top3_share")
        share("Top player share", "top1_share")
    elif primary in ("Rebuilder", "Young Core"):
        share("Future value", "future")
        share("Pick share", "pick_share")
    elif primary == "Fading Core":
        share("Declining value", "declining")
        rows.append({"label": "Value-weighted age", "value": f"{m['wtd_age']:.1f}"})
    else:  # Middle Pack
        share("Elite value", "elite_cert")
        share("Future value", "future")
    if trait in _TRAIT_STAT:
        label, key = _TRAIT_STAT[trait]
        if label not in {r["label"] for r in rows}:
            share(label, key)
    if len(rows) < 3:
        rows.append({"label": "Points-for rank",
                     "value": f"#{pf_rank} of {n_teams}"})
    return rows[:3]


# The one measure behind each trait, shared by the primary popover
# stats above and the trait-only stats below.
_TRAIT_STAT = {
    "Cliff Risk": ("Cliff-risk value", "cliff_share"),
    "Hollow Value": ("Hollow value", "hollow_share"),
    "Dead Weight": ("Fringe value", "fringe_roster"),
    "Loaded Bench": ("Bench value", "bench"),
}


def _trait_stats(trait, m, pf_rank, n_teams):
    """The stats shown in the trait popover on the Teams cards, where
    the trait is the only team-label element displayed (the window is
    the primary): the trait's own measure plus points-for rank."""
    if trait not in _TRAIT_STAT:
        return []
    label, key = _TRAIT_STAT[trait]
    return [
        {"label": label, "value": f"{m[key] * 100:.1f}%"},
        {"label": "Points-for rank", "value": f"#{pf_rank} of {n_teams}"},
    ]


def compute_team_labels(teams, *, league_kind="dynasty", roster_positions=None,
                        pick_values=None):
    """Compute primary + trait labels for every team in one league.

    teams: [{roster_id, wins, pf, roster_count, players, picks}] where
      players are the profile-matched rostered players only:
      {value, position, age, primary, trait} with trait the player's
      DISPLAYED trait (or None); roster_count is the full roster size
      (matched + unvalued) for the Dead Weight spot count; picks are
      {season, round, original_roster_id} assets the team owns.
      A team may also carry total_value: the dynasty value of ALL its
      valued rostered players (profiled + unprofiled). It drives the
      coverage guard; when absent, the profiled players' own value is
      the denominator (coverage reads as full, the pre-guard behavior).
    league_kind: "dynasty" | "keeper" | "redraft" (the keeper variant
      applies only to "keeper").
    pick_values: {"<season>_<round>_<band>": value} site pick prices;
      pick bands are projected from the original owner's current
      standings slot (worst record, then fewest PF, picks first).
    Returns {roster_id: {primary, trait, traits, stats, measures}}.
    """
    teams = list(teams or [])
    n = len(teams)
    if not n:
        return {}
    pick_values = pick_values or {}

    # Projected draft slots: worst team (fewest wins, then fewest PF)
    # picks first; the same projection prices every future season.
    order = sorted(teams, key=lambda t: (t.get("wins") or 0, t.get("pf") or 0.0))
    slot = {t["roster_id"]: i + 1 for i, t in enumerate(order)}

    measures = {}
    for t in teams:
        pick_value = 0.0
        for pk in t.get("picks") or []:
            orig = pk.get("original_roster_id")
            band = _band_for_slot(slot.get(orig, n), n)
            pick_value += pick_values.get(
                f"{pk.get('season')}_{pk.get('round')}_{band}", 0.0)
        tt = dict(t)
        tt["_roster_positions"] = roster_positions
        measures[t["roster_id"]] = _team_measures(tt, pick_value)

    # Coverage guard (fail closed): the profiled share of rostered
    # value, per team and league-wide. Below the floor the composition
    # shares are built on too little of the roster to mean anything,
    # so the affected teams get NO label rather than a wrong one.
    for t in teams:
        m = measures[t["roster_id"]]
        total = t.get("total_value")
        if total is None:
            total = m["roster_value"]
        m["coverage"] = (m["roster_value"] / total) if total else 0.0
        m["coverage_ok"] = bool(total) and m["coverage"] >= COVERAGE_FLOOR
    _cov_num = sum(measures[t["roster_id"]]["roster_value"] for t in teams)
    _cov_den = sum(
        (t.get("total_value")
         if t.get("total_value") is not None
         else measures[t["roster_id"]]["roster_value"])
        for t in teams)
    if not _cov_den or (_cov_num / _cov_den) < COVERAGE_FLOOR:
        return {}

    def pct_of(key, rid):
        return _pct([measures[r][key] for r in measures], measures[rid][key])

    pf_sorted = sorted(teams, key=lambda t: -(t.get("pf") or 0.0))
    pf_rank = {t["roster_id"]: i + 1 for i, t in enumerate(pf_sorted)}
    is_keeper = league_kind == "keeper"

    out = {}
    for t in teams:
        rid = t["roster_id"]
        m = measures[rid]
        if not m["coverage_ok"]:
            continue
        P = lambda key: pct_of(key, rid)  # noqa: E731
        pf_pct = P("pf")
        age_pct = P("wtd_age")
        primary = None
        # 1. Contender (keeper leagues: the keeper-core lens sits in the
        # same precedence slot; passing either gate earns it).
        if P("elite_cert") >= 70 and m["declining"] <= 0.13 and pf_pct >= 50:
            primary = "Contender"
        elif is_keeper and P("core5_elite") >= 70 and pf_pct >= 50:
            primary = "Contender"
        # 2. Aging Core
        elif (m["declining"] >= 0.12 and P("declining") >= 70
              and age_pct >= 50 and P("elite_cert") <= 60):
            primary = "Aging Core"
        # 3. Win-Now Window
        elif P("win_now") >= 70 and P("elite_cert") <= 50 and pf_pct >= 40:
            primary = "Win-Now Window"
        # 4. Deep Roster
        elif ((P("mid") >= 70 or ((m["mid"] + m["young"]) >= 0.25
               and P("top_priced") <= 50 and m["bench"] >= 0.25))
              and P("top_priced") <= 60
              and (P("core_total") >= 40 or pf_pct >= 40)):
            primary = "Deep Roster"
        # 5. Top-Heavy
        elif P("top3_share") >= 70 and m["top1_share"] >= 0.20 and P("top_priced") <= 50:
            primary = "Top-Heavy"
        # 6. Rebuilder, tier path (win-now cap settled at 8%)
        elif P("future") >= 50 and m["win_now"] <= 0.08 and pf_pct <= 40:
            primary = "Rebuilder"
        # 6b. Rebuilder, age path (stricter win-now cap)
        elif age_pct <= 30 and m["win_now"] <= 0.02 and pf_pct <= 20:
            primary = "Rebuilder"
        # 7. Fading Core: residual precedence, fires only where no gate
        # above fired (a young roster whose value is already sliding).
        elif (m["declining"] >= 0.12 and P("declining") >= 70
              and age_pct <= 50 and P("elite_cert") <= 60):
            primary = "Fading Core"
        # 8. Middle Pack: the honest residual.
        else:
            primary = "Middle Pack"
        if is_keeper and primary == "Rebuilder":
            primary = "Young Core"

        # Trait gates (audited 2026-12-14: the original legs made Cliff
        # Risk fire on half a league, Hollow Value cancel on a count
        # tie, and Dead Weight unreachable). Display precedence puts
        # the rarer, more specific defects first: Hollow Value and
        # Dead Weight qualify on a handful of rosters, Cliff Risk is
        # the broad risk signal, Loaded Bench the broad depth signal.
        # Every qualifying trait stays in `traits`; precedence only
        # picks which one displays.
        traits = []
        # Hollow Value: a real absolute share of roster value sits in
        # Hollow Pop players, league-relative high. No backed-count
        # veto: hollow and backed are separate player buckets, and a
        # roster can hold both; netting counts cancelled the trait on
        # the league's highest hollow share (9.5%, 3 vs 3 players).
        if (m["hollow_n"] >= 2 and m["hollow_share"] >= 0.05
                and P("hollow_share") >= 50):
            traits.append("Hollow Value")
        # Dead Weight: fringe share is measured against roster value,
        # not assets (pick value in the denominator diluted it below
        # any plausible floor), and the pick-stash veto sits at 20%:
        # the old 10% cap blocked every dynasty roster that met the
        # fringe leg, since baseline pick share runs 8-37%.
        if (m["fringe_roster"] >= 0.08
                and (m["fringe_n"] >= 5 or m["unvalued"] >= 6)
                and m["pick_share"] < 0.20):
            traits.append("Dead Weight")
        # Cliff Risk: the absolute share leg alone fired wherever
        # most rosters carried some cliff value; the league-relative
        # leg keeps it to the genuinely exposed top of the league.
        if (m["cliff_share"] >= 0.17 and m["cliff_n"] >= 3
                and P("cliff_share") >= 70):
            traits.append("Cliff Risk")
        if m["bench"] >= 0.30 and P("bench") >= 70:
            traits.append("Loaded Bench")

        trait = traits[0] if traits else None
        out[rid] = {
            "primary": primary,
            "trait": trait,
            "traits": traits,
            "stats": _popover_stats(primary, trait, m, pf_rank[rid], n),
            "trait_stats": _trait_stats(trait, m, pf_rank[rid], n),
            "measures": m,
        }
    return out
