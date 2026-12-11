"""Exact playoff clinch / elimination scenarios for the regular-season stretch.

The Monte Carlo simulator (``simulate_playoff_odds``) answers *how likely* a team
is to make the playoffs. This module answers the complementary, deterministic
question managers actually ask in the final weeks:

    "Am I in yet? What do I need? Can a loss knock me out?"

It enumerates every possible combination of the remaining regular-season game
results and classifies each team against the playoff cutoff:

  * **clinched**   - in the top-N in *every* remaining scenario (a berth is
    mathematically guaranteed).
  * **eliminated** - in the top-N in *no* remaining scenario.
  * **alive**      - some scenarios in, some out; we then report the concrete
    levers: does the team control its own destiny (win out => in), the magic
    number of wins that guarantees a berth, and the punchy "win this week and
    you're in" / "lose and you're out" one-game swings.

Seeding matches the simulator: order by (wins, points-for), top N make it, the
top ``n_byes`` earn first-round byes. Points-for is the standard Sleeper
tiebreaker. Seed ranges still order by today's points-for, but the CLINCH
verdict never does (iteration 5): future points-for is variable, so a rival
who can merely TIE a team's final win total can still pass it on the
tiebreak. A team is only "clinched" when no rival can catch it on wins in
any remaining branch AND no rival can tie it out of the field either; a
99.9% sim line with a live tie branch is win-and-in, not a clinch. (The
live 92916 case: 7-6 with a week left and a ~240 PF cushion read
"Clinched" because the enumerator held PF fixed; the cushion made the
sim honest, not the label.)

Enumeration is 2**G in the number of remaining games G, so it is only exact for
the end-of-season window (``G <= MAX_ENUM_GAMES``). Earlier than that, callers
should fall back to the Monte Carlo odds for a probabilistic read; this module
signals that by returning ``exact=False`` with no per-team guarantees.

Division leagues seed each division winner first, then fill remaining berths
with wild cards by record. Pass a ``division`` on each team (and ``divisions=True``)
to use that seeding; without per-team division ids we cannot tell winners from
wild cards, so we still defer to the odds.

Pure Python, no third-party dependencies: no NumPy, no network, no DB - fully
unit-testable anywhere.
"""
from __future__ import annotations

from typing import Optional

# 2**14 = 16_384 scenarios. Above this the single-pass enumeration stops being
# cheap enough to run per request, and we're past the final-two-weeks window
# (a 12-team league plays 6 games/week, so two weeks is 12 games) where exact
# per-game math (magic numbers, "win and you're in") is the interesting answer.
# Beyond it we fall back to the bounds classifier, which proves clinched /
# eliminated / controls-destiny without enumerating.
MAX_ENUM_GAMES = 14

# Only surface the outlook inside the stretch run - roughly the final five weeks,
# which is about when the first teams become mathematically eliminated. Earlier
# than this nothing is settled and every row would read "Alive", so we defer to
# the Monte Carlo odds instead (callers see show=False).
SHOW_WITHIN_WEEKS = 5

# Points-for tiebreak reachability: both teams score in the remaining
# week(s), so a PF gap bigger than this cannot realistically flip before
# the season ends. A clinch path that leans on a PF tiebreak against a
# team within this gap must say so with an explicit points condition;
# a gap beyond it is treated as locked and the path stays a pure
# results path. (Kaedon, 2026-12-08: nobody makes up 70 plus points in
# one week while both teams are scoring.)
POINTS_GAP_LIMIT = 70.0


def compute_scenarios(
    teams: "list[dict]",
    matchups: "dict[int, list]",
    playoff_teams: int,
    *,
    n_byes: int = 0,
    divisions: bool = False,
    show_weeks: int = SHOW_WITHIN_WEEKS,
) -> dict:
    """Classify every team's playoff standing across all remaining-game outcomes.

    Args:
        teams: dicts with ``roster_id``, ``wins``, ``pf`` (``ties`` optional).
        matchups: ``{week: [(rid_a, rid_b), ...]}`` of remaining regular-season
            games. Entries whose teams aren't both known are ignored.
        playoff_teams: number of playoff berths (top-N cutoff).
        n_byes: number of first-round byes (top seeds); enables "clinched bye".
        divisions: when True, seed division winners ahead of wild cards. Each
            team should carry a ``division`` id. Without those ids we cannot
            tell winners from wild cards, so we return ``exact=False``.

    Returns a dict with ``show`` (surface it at all?), ``mode`` ("exact" for the
    enumerated final ~2 weeks, "bounds" for the best/worst-case weeks 3-5, or
    None when not shown), ``exact`` (== mode == "exact", back-compat),
    ``remaining_games``, ``remaining_weeks``, and ``teams`` keyed by roster id.
    Each per-team dict carries ``status`` (clinched_bye / clinched / alive /
    eliminated), ``controls_destiny``, ``best_seed``, ``worst_seed``, and
    ``next_game``. The exact mode additionally fills the per-game levers:
    ``wins_to_clinch`` (magic number), ``clinch_if_win_next``,
    ``out_if_lose_next``, and ``needs_help``; bounds mode leaves those at
    their neutral defaults.
    """
    idx_of = {int(t["roster_id"]): i for i, t in enumerate(teams)}
    m = len(teams)

    # Flatten remaining games, keeping week order so "next game" is well defined.
    games: list[tuple[int, int, int]] = []  # (week, a_idx, b_idx)
    for wk in sorted(matchups or {}):
        for pair in matchups[wk] or []:
            if not pair or len(pair) < 2:
                continue
            a, b = int(pair[0]), int(pair[1])
            if a in idx_of and b in idx_of and a != b:
                games.append((int(wk), idx_of[a], idx_of[b]))
    g = len(games)
    remaining_weeks = len({wk for wk, _a, _b in games})

    # Each team's remaining games in week order; the first is its "next game".
    own_games: list[list[tuple[int, bool]]] = [[] for _ in range(m)]  # (game_idx, is_a)
    for gi, (_wk, a, b) in enumerate(games):
        own_games[a].append((gi, True))
        own_games[b].append((gi, False))
    next_game_idx = [og[0][0] if og else None for og in own_games]

    def _next_game(i: int) -> "Optional[dict]":
        ngi = next_game_idx[i]
        if ngi is None:
            return None
        _wk, ga, gb = games[ngi]
        opp = gb if ga == i else ga
        return {"week": _wk, "opp": int(teams[opp]["roster_id"])}

    result: dict = {
        "exact": False, "show": False, "mode": None,
        "remaining_games": g, "remaining_weeks": remaining_weeks, "teams": {},
    }
    if m == 0 or playoff_teams <= 0:
        return result
    divs = [_team_division(t) for t in teams]
    use_div = bool(divisions) and len({d for d in divs if d}) >= 2
    if divisions and not use_div:
        # League is flagged as divisional, but we don't have per-team division
        # ids — a top-N ranking would mis-seed wild cards, so defer to odds.
        return result
    if remaining_weeks > show_weeks:
        return result  # too early in the season - defer to the odds
    result["show"] = True
    result["divisions"] = use_div

    if g > MAX_ENUM_GAMES:
        result["mode"] = "bounds"
        result["teams"] = _bounds_classify(
            teams, own_games, playoff_teams, n_byes, _next_game,
            divisions=divs if use_div else None,
        )
        return result

    result["mode"] = "exact"
    result["exact"] = True
    base = [float(t.get("wins", 0)) + 0.5 * float(t.get("ties", 0)) for t in teams]
    pf = [float(t.get("pf", 0.0)) for t in teams]
    # Points-for as a sub-win tiebreak: scaled below 1 so a win always outranks
    # any points-for edge, but points-for still orders teams level on wins.
    pf_denom = (max(pf) + 1.0) if pf and max(pf) > 0 else 1.0
    base_key = [base[i] + pf[i] / pf_denom for i in range(m)]

    # Single pass over the 2**g scenarios, accumulating per-team facts.
    ever_in = [False] * m
    ever_out = [False] * m
    # Strict clinch facts (iteration 5): a rival level on final wins
    # counts as ahead, because the points-for tiebreak is future and
    # variable. Tracked alongside the PF-key facts; only the clinch /
    # bye verdicts (and the win-and-in lever) read them. Division
    # seeding keeps the PF key (winners are seeded by record within a
    # structure the strict count cannot express flatly).
    ever_strict_out = [False] * m
    ever_strict_out_bye = [False] * m
    nxt_win_strict_out = [False] * m
    worst_strict_fail_w = [-1] * m   # max own-wins in a strictly-out scenario
    best_seed = [m + 1] * m
    worst_seed = [0] * m
    worst_fail_w = [-1] * m          # max own-wins seen in a scenario where team is OUT
    ever_in_bye = [False] * m
    ever_out_bye = [False] * m
    nxt_win_seen = [False] * m       # saw a scenario where team wins its next game
    nxt_win_out = [False] * m        # ...and was out in one of them
    nxt_lose_seen = [False] * m      # saw a scenario where team loses its next game
    nxt_lose_in = [False] * m        # ...and was in in one of them

    for s in range(1 << g):
        # Final win total per team for this scenario (bit gi == 1 -> team A wins).
        added = [0] * m
        for gi, (_wk, a, b) in enumerate(games):
            if (s >> gi) & 1:
                added[a] += 1
            else:
                added[b] += 1
        key = [base_key[i] + added[i] for i in range(m)]
        seeds, in_flags = _playoff_in_and_seed(key, divs if use_div else None, playoff_teams)
        fwins = [base[i] + added[i] for i in range(m)]

        for i in range(m):
            if not use_div:
                strict_ahead = sum(
                    1 for j in range(m) if j != i and fwins[j] >= fwins[i])
                if strict_ahead >= playoff_teams:
                    ever_strict_out[i] = True
                    if added[i] > worst_strict_fail_w[i]:
                        worst_strict_fail_w[i] = added[i]
                if n_byes > 0 and strict_ahead >= n_byes:
                    ever_strict_out_bye[i] = True
            seed = seeds[i]
            is_in = in_flags[i]
            rank = seed - 1
            if seed < best_seed[i]:
                best_seed[i] = seed
            if seed > worst_seed[i]:
                worst_seed[i] = seed
            if is_in:
                ever_in[i] = True
            else:
                ever_out[i] = True
                if added[i] > worst_fail_w[i]:
                    worst_fail_w[i] = added[i]
            if n_byes > 0:
                if rank < n_byes:
                    ever_in_bye[i] = True
                else:
                    ever_out_bye[i] = True
            ngi = next_game_idx[i]
            if ngi is not None:
                is_a = games[ngi][1] == i
                won_next = (((s >> ngi) & 1) == 1) == is_a
                if won_next:
                    nxt_win_seen[i] = True
                    if not is_in:
                        nxt_win_out[i] = True
                    if not use_div and strict_ahead >= playoff_teams:
                        nxt_win_strict_out[i] = True
                else:
                    nxt_lose_seen[i] = True
                    if is_in:
                        nxt_lose_in[i] = True

    for i, t in enumerate(teams):
        rid = int(t["roster_id"])
        # Strict clinch (iteration 5): in on the PF key in every branch
        # is not enough; a branch where a rival merely ties the team's
        # win total can still flip the berth on future points-for.
        clinched = not ever_out[i] and (use_div or not ever_strict_out[i])
        eliminated = not ever_in[i]
        g_i = len(own_games[i])

        entry: dict = {
            "mode": "exact",
            "best_seed": best_seed[i],
            "worst_seed": worst_seed[i],
            "controls_destiny": False,
            "wins_to_clinch": 0 if clinched else None,
            "clinch_if_win_next": False,
            "out_if_lose_next": False,
            "needs_help": False,
            "next_game": _next_game(i),
        }

        if clinched:
            got_bye = n_byes > 0 and not ever_out_bye[i] \
                and (use_div or not ever_strict_out_bye[i])
            entry["status"] = "clinched_bye" if got_bye else "clinched"
        elif eliminated:
            entry["status"] = "eliminated"
        else:
            entry["status"] = "alive"

        if entry["status"] == "alive" and next_game_idx[i] is not None:
            entry["clinch_if_win_next"] = nxt_win_seen[i] and not nxt_win_out[i] \
                and (use_div or not nxt_win_strict_out[i])
            entry["out_if_lose_next"] = nxt_lose_seen[i] and not nxt_lose_in[i]

        if entry["status"] == "alive":
            # Magic number: fewest own wins that guarantee a berth. If a team is
            # out even when winning all its games (worst_fail_w == g_i), no number
            # of its own wins is enough -> it needs help (None). Otherwise the
            # smallest safe threshold is one past the worst losing-scenario.
            # The strict tie count feeds the same number (iteration 5): a
            # win total that only survives on today's PF does not clinch.
            _wfw = worst_fail_w[i] if use_div else max(
                worst_fail_w[i], worst_strict_fail_w[i])
            if _wfw >= g_i:
                entry["wins_to_clinch"] = None
                entry["controls_destiny"] = False
                entry["needs_help"] = True
            else:
                entry["wins_to_clinch"] = _wfw + 1
                entry["controls_destiny"] = True

        result["teams"][rid] = entry

    return result


def _team_division(team: dict) -> int:
    try:
        return int(team.get("division") or 0)
    except (TypeError, ValueError):
        return 0


def _playoff_in_and_seed(keys, divisions, playoff_teams):
    """1-based seed and in-the-field flag for every team.

    Without 2+ divisions this is the classic top-N by record (strictly more
    wins ranked ahead; ties share a seed via the same rank = count-ahead math
    the enumerator has always used). With divisions, each division winner is
    seeded 1..N by record, then remaining teams fill wild-card seeds N+1..
    """
    m = len(keys)
    seeds = [0] * m
    in_flags = [False] * m
    divs = divisions or []
    unique = {d for d in divs if d}
    if len(unique) < 2 or len(divs) != m:
        for i in range(m):
            rank = sum(1 for j in range(m) if keys[j] > keys[i])
            seeds[i] = rank + 1
            in_flags[i] = rank < playoff_teams
        return seeds, in_flags

    by_div: dict = {}
    for i, d in enumerate(divs):
        by_div.setdefault(d or 0, []).append(i)
    winners = []
    rest = []
    for idxs in by_div.values():
        # Unique winner: highest key, then lower index so a leftover PF tie
        # still produces one champion (the enumerator already baked PF into key).
        w = max(idxs, key=lambda i: (keys[i], -i))
        winners.append(w)
        rest.extend(i for i in idxs if i != w)
    winners.sort(key=lambda i: keys[i], reverse=True)
    rest.sort(key=lambda i: keys[i], reverse=True)
    for rank, i in enumerate(winners + rest):
        seeds[i] = rank + 1
        in_flags[i] = rank < playoff_teams
    return seeds, in_flags


def _bounds_classify(teams, own_games, playoff_teams, n_byes, next_game_fn,
                     divisions=None) -> dict:
    """Prove clinched / eliminated / controls-destiny from best/worst-case win
    bounds, without enumerating - used when too many games remain to brute-force.

    All three verdicts are *safe*: because rivals share games (one team's win is
    another's loss) but the bounds treat every rival as independently able to hit
    its ceiling, the "threats" are over-counted for clinch/control and the
    "guaranteed ahead" are under-counted for elimination. So a verdict here is
    never wrong, only sometimes deferred to a later week. Tiebreaks follow the
    strict rule (iteration 5): a rival who can merely tie a team's win total
    counts as a threat against a clinch (future points-for can flip the tie),
    and counts as guaranteed-ahead for elimination only with strictly more
    wins, never on today's points-for. No per-game levers (magic
    number, "win and you're in") - those need the exact path.
    """
    m = len(teams)
    base = [float(t.get("wins", 0)) + 0.5 * float(t.get("ties", 0)) for t in teams]
    pf = [float(t.get("pf", 0.0)) for t in teams]
    rem = [len(own_games[i]) for i in range(m)]
    ceil = [base[i] + rem[i] for i in range(m)]
    pf_denom = (max(pf) + 1.0) if pf and max(pf) > 0 else 1.0
    floor_key = [base[i] + pf[i] / pf_denom for i in range(m)]
    ceil_key = [ceil[i] + pf[i] / pf_denom for i in range(m)]
    use_div = bool(divisions) and len({d for d in divisions if d}) >= 2

    out: dict = {}
    for i, t in enumerate(teams):
        if use_div:
            best = list(floor_key)
            best[i] = ceil_key[i]
            worst = list(ceil_key)
            worst[i] = floor_key[i]
            even = list(ceil_key)
            seed_best, in_best = _playoff_in_and_seed(best, divisions, playoff_teams)
            seed_worst, in_worst = _playoff_in_and_seed(worst, divisions, playoff_teams)
            _se, in_even = _playoff_in_and_seed(even, divisions, playoff_teams)
            guaranteed_above = seed_best[i] - 1
            threats_floor = seed_worst[i] - 1
            eliminated = not in_best[i]
            clinched = in_worst[i]
            controls = in_even[i]
        else:
            # Rivals guaranteed to finish above i even if i wins out (i at its
            # ceiling): strictly more wins at their floor than i's ceiling.
            # A floor level with i's ceiling is NOT a guarantee (iteration
            # 5): the points-for tiebreak between them is still to be played.
            guaranteed_above = sum(
                1 for j in range(m) if j != i and base[j] > ceil[i]
            )
            # Rivals that could still finish above i if i loses out (i at its
            # floor): a ceiling that merely ties i's floor is enough, the
            # tiebreak can flip either way.
            threats_floor = sum(
                1 for j in range(m) if j != i and ceil[j] >= base[i]
            )
            # Rivals that could finish above i even when i wins out.
            threats_ceiling = sum(
                1 for j in range(m) if j != i and ceil[j] >= ceil[i]
            )
            eliminated = guaranteed_above >= playoff_teams
            clinched = threats_floor < playoff_teams
            controls = threats_ceiling < playoff_teams

        entry: dict = {
            "mode": "bounds",
            "best_seed": guaranteed_above + 1,
            "worst_seed": threats_floor + 1,
            "controls_destiny": False,
            "wins_to_clinch": None,
            "clinch_if_win_next": False,
            "out_if_lose_next": False,
            "needs_help": False,
            "next_game": next_game_fn(i),
        }

        if eliminated:
            entry["status"] = "eliminated"
        elif clinched:
            bye = n_byes > 0 and threats_floor < n_byes
            entry["status"] = "clinched_bye" if bye else "clinched"
            entry["wins_to_clinch"] = 0
        else:
            entry["status"] = "alive"
            entry["controls_destiny"] = controls

        out[int(t["roster_id"])] = entry

    return out


def _flatten_games(teams, matchups):
    """Remaining games as (week, a_idx, b_idx) in week order, plus the
    roster-id -> index map. Mirrors the flattening compute_scenarios does."""
    idx_of = {int(t["roster_id"]): i for i, t in enumerate(teams)}
    games: list = []
    for wk in sorted(matchups or {}):
        for pair in matchups[wk] or []:
            if not pair or len(pair) < 2:
                continue
            a, b = int(pair[0]), int(pair[1])
            if a in idx_of and b in idx_of and a != b:
                games.append((int(wk), idx_of[a], idx_of[b]))
    return games, idx_of


def _seed_order_for(updated_teams):
    """Seed order (indices, 1st seed first) for one scenario's team dicts.

    Uses the site's own playoff_seed_order (division winners first, then
    overall wins, division win%, PF, PA), the same helper the completed
    season path in simulate_playoff_odds uses. Falls back to this module's
    older winners-first ordering if the standings helper is unavailable
    (e.g. a minimal test environment without the web deps utils.core
    pulls in); the fallback orders by wins then PF only, so it can differ
    from the site order exactly where a division record breaks a tie.
    """
    try:
        from utils.standings import playoff_seed_order
        return playoff_seed_order(updated_teams)
    except Exception:
        keys = []
        for t in updated_teams:
            pf = float(t.get("pf", 0.0) or 0.0)
            keys.append(
                float(t.get("wins", 0) or 0) + 0.5 * float(t.get("ties", 0) or 0)
                + pf / ((max(float(x.get("pf", 0.0) or 0.0) for x in updated_teams) + 1.0) if updated_teams else 1.0)
            )
        divs = [_team_division(t) for t in updated_teams]
        seeds, _flags = _playoff_in_and_seed(keys, divs, len(updated_teams))
        return sorted(range(len(updated_teams)), key=lambda i: seeds[i])


def _scenario_team_dicts(teams, games, outcome_bits):
    """Team dicts with one enumerated outcome applied.

    ``outcome_bits`` follows the compute_scenarios convention: bit gi set
    means team A of game gi wins. Wins and (for same-division games)
    division records advance; points-for is held at today's values, so a
    tie that turns on future PF resolves in today's PF order, matching
    how the site's projected picture seeds teams. A path that only holds
    because of that held order is therefore exactly as strong as the
    projected picture, never stronger.
    """
    out = []
    for t in teams:
        rec = t.get("div_record") or (0, 0, 0)
        try:
            dw, dl, dt = (float(rec[0] or 0), float(rec[1] or 0),
                          float(rec[2] or 0))
        except (TypeError, ValueError, IndexError):
            dw, dl, dt = 0.0, 0.0, 0.0
        out.append({
            "roster_id": t.get("roster_id"),
            "wins": float(t.get("wins", 0) or 0),
            "ties": float(t.get("ties", 0) or 0),
            "pf": float(t.get("pf", 0.0) or 0.0),
            "pa": float(t.get("pa", 0.0) or 0.0),
            "division": _team_division(t),
            "div_record": (dw, dl, dt),
            "_dw": dw, "_dl": dl,
        })
    for gi, (_wk, a, b) in enumerate(games):
        winner = a if (outcome_bits >> gi) & 1 else b
        loser = b if winner == a else a
        out[winner]["wins"] += 1
        if out[a]["division"] and out[a]["division"] == out[b]["division"]:
            out[winner]["_dw"] += 1
            out[loser]["_dl"] += 1
    for t in out:
        dw, dl = t.pop("_dw"), t.pop("_dl")
        _w, _l, dt = t["div_record"]
        t["div_record"] = (dw, dl, dt)
    return out


def compute_clinch_paths(
    teams: "list[dict]",
    matchups: "dict[int, list]",
    playoff_teams: int,
    *,
    n_byes: int = 0,
    divisions: bool = False,
    show_weeks: int = SHOW_WITHIN_WEEKS,
    max_paths: int = 3,
) -> dict:
    """This week's exact clinch / elimination result combinations.

    Extends compute_scenarios: the same full enumeration of every
    remaining game, grouped by this week's results. A combination of
    this week's outcomes is listed for a target (a berth, a bye, the
    1 seed, or elimination) only when the target holds in EVERY
    completion of the later weeks, so a listed path is a guarantee, not
    a projection. Only minimal combinations are kept: no listed path
    contains a result another listed path proves unnecessary, and a
    result in the team's own game is a single game outcome, so needing
    the opponent in that game to lose never double counts (their loss
    is the team's win).

    Points honesty: a clinch path whose guarantee leans on a PF
    tiebreak against a team within POINTS_GAP_LIMIT carries an explicit
    points condition (a margin on a head to head loss, or a stay-ahead
    condition); only a PF gap beyond that limit may be treated as
    locked and assumed silently. See _pf_dependence / _annotate.

    Only exact mode can support this: in bounds mode, or outside the
    final-weeks window, the result is ``show=False`` with no paths, and
    callers hide the surface entirely rather than showing partial math.

    Returns ``show`` (at least one team can clinch something, a berth, a
    bye or the 1 seed, or be eliminated this week), ``week`` (the
    current, first remaining, week), ``teams``
    keyed by roster id with ``seed`` (today's seed) and ``status``
    (clinched_bye / clinched / alive / eliminated, derived from this
    enumeration so the status and the paths share one seeding),
    ``targets`` (per target, the minimal paths as lists of condition
    dicts), and ``eliminated_if`` paths, plus league ``counts`` and the
    ``eliminated`` roster ids (already out).
    """
    empty = {
        "show": False, "exact": False, "week": None, "teams": {},
        "counts": {"can_clinch": 0, "bye_race": 0, "can_be_eliminated": 0,
                   "already_clinched": 0},
        "eliminated": [],
    }
    gate = compute_scenarios(
        teams, matchups, playoff_teams,
        n_byes=n_byes, divisions=divisions, show_weeks=show_weeks,
    )
    if not gate.get("show") or gate.get("mode") != "exact":
        return empty
    games, _idx_of = _flatten_games(teams, matchups)
    if not games:
        return empty
    m = len(teams)
    week = games[0][0]
    week_gis = [gi for gi, g in enumerate(games) if g[0] == week]
    k = len(week_gis)
    g = len(games)
    n_prefix = 1 << k

    # Current seeds (no remaining game played), for row order.
    base_order = _seed_order_for([{
        "roster_id": t.get("roster_id"),
        "wins": float(t.get("wins", 0) or 0),
        "ties": float(t.get("ties", 0) or 0),
        "pf": float(t.get("pf", 0.0) or 0.0),
        "pa": float(t.get("pa", 0.0) or 0.0),
        "division": _team_division(t),
        "div_record": t.get("div_record") or (0, 0, 0),
    } for t in teams])
    seed_of = [0] * m
    for rank, i in enumerate(base_order):
        seed_of[i] = rank + 1

    # One pass over every completion: for each this-week prefix, whether
    # each target holds for every completion of the later weeks. Per
    # completion seeds and pre-PF keys (wins, division win%) are kept for
    # the points-dependence pass below.
    targets = ("berth", "bye", "first", "out")
    holds = {name: [[True] * m for _ in range(n_prefix)] for name in targets}
    ever_in = [False] * m
    ever_first = [False] * m
    completion_seeds: list = []
    base_pf = [float(t.get("pf", 0.0) or 0.0) for t in teams]
    base_wins = [
        float(t.get("wins", 0) or 0) + 0.5 * float(t.get("ties", 0) or 0)
        for t in teams
    ]
    base_div = []
    for t in teams:
        rec = t.get("div_record") or (0, 0, 0)
        try:
            base_div.append((float(rec[0] or 0), float(rec[1] or 0),
                             float(rec[2] or 0)))
        except (TypeError, ValueError, IndexError):
            base_div.append((0.0, 0.0, 0.0))
    div_of = [_team_division(t) for t in teams]

    own_games: list = [[] for _ in range(m)]  # (game_idx, is_a)
    for gi, (_wk, a, b) in enumerate(games):
        own_games[a].append((gi, True))
        own_games[b].append((gi, False))

    def _pre_pf_key(idx, s):
        """(win points, division win%) for a team in one completion.

        PF is the next seed key after these two, so two teams level on
        this key are ordered by PF (then PA) in that completion.
        """
        w = base_wins[idx]
        dw, dl, dt = base_div[idx]
        for gi, is_a in own_games[idx]:
            _wk, a, b = games[gi]
            winner = a if (s >> gi) & 1 else b
            if winner == idx:
                w += 1
            if div_of[a] and div_of[a] == div_of[b]:
                if winner == idx:
                    dw += 1
                else:
                    dl += 1
        total = dw + dl + dt
        pct = (dw + 0.5 * dt) / total if total > 0 else 0.0
        return (w, pct)

    completion_keys: list = []
    completion_prefix: list = []
    for s in range(1 << g):
        updated = _scenario_team_dicts(teams, games, s)
        order = _seed_order_for(updated)
        seed = [0] * m
        for rank, i in enumerate(order):
            seed[i] = rank + 1
        completion_seeds.append(seed)
        completion_keys.append([_pre_pf_key(i, s) for i in range(m)])
        prefix = 0
        for pos, gi in enumerate(week_gis):
            if (s >> gi) & 1:
                prefix |= 1 << pos
        completion_prefix.append(prefix)
        for i in range(m):
            if seed[i] <= playoff_teams:
                ever_in[i] = True
            if seed[i] == 1:
                ever_first[i] = True
            if seed[i] > playoff_teams:
                holds["berth"][prefix][i] = False
            if n_byes <= 0 or seed[i] > n_byes:
                holds["bye"][prefix][i] = False
            if seed[i] != 1:
                holds["first"][prefix][i] = False
            if seed[i] <= playoff_teams:
                holds["out"][prefix][i] = False

    def _target_holds(seed_i, name):
        if name == "berth":
            return seed_i <= playoff_teams
        if name == "bye":
            return n_byes > 0 and seed_i <= n_byes
        if name == "first":
            return seed_i == 1
        return seed_i > playoff_teams

    def _pf_dependence(name, i, subset):
        """Opponents whose PF tiebreak a path silently leans on.

        Team j qualifies when team i leads j on PF by a reachable gap
        (see POINTS_GAP_LIMIT) and some completion consistent with the
        path has the target holding for i only because i stays ahead
        of j on PF: the two are level on wins and division win% there,
        and seeding that completion with j's PF bumped just past i's
        breaks the target. A gap beyond the limit is locked, so no
        dependence is reported and the held PF order may be assumed.

        Returns {j: margin_ok}. margin_ok is True when i plays j this
        week and every witness completion has i losing that game: the
        tiebreak only comes into play through that loss, so the path
        can name the loss itself with a margin (losing by less than
        the PF gap is exactly what keeps i ahead of j on points)
        instead of a stay-ahead condition.
        """
        deps = {}
        for j in range(m):
            if j == i:
                continue
            gap = base_pf[i] - base_pf[j]
            if gap <= 0 or gap > POINTS_GAP_LIMIT:
                continue
            head_gi = None
            for gi in week_gis:
                _wk, a, b = games[gi]
                if {a, b} == {i, j}:
                    head_gi = gi
                    break
            margin_ok = head_gi is not None
            found = False
            # The subset as a (mask, value) pair over this week's
            # prefix bits, so consistency per completion is one AND.
            mask = 0
            value = 0
            for gi, w in subset.items():
                pos = week_gis.index(gi)
                mask |= 1 << pos
                if w == games[gi][1]:
                    value |= 1 << pos
            for s in range(1 << g):
                if (completion_prefix[s] & mask) != value:
                    continue
                if not _target_holds(completion_seeds[s][i], name):
                    continue
                if completion_keys[s][i] != completion_keys[s][j]:
                    continue
                updated = _scenario_team_dicts(teams, games, s)
                updated[j]["pf"] = base_pf[i] + 0.001
                order = _seed_order_for(updated)
                seed2 = [0] * m
                for rank, ix in enumerate(order):
                    seed2[ix] = rank + 1
                if not _target_holds(seed2[i], name):
                    found = True
                    if head_gi is not None:
                        _wk, a, b = games[head_gi]
                        winner = a if (s >> head_gi) & 1 else b
                        if winner != j:
                            margin_ok = False
            if found:
                deps[j] = margin_ok
        return deps

    def _secured(name, i):
        return all(holds[name][p][i] for p in range(n_prefix))

    def _minimal_paths(name, i):
        """Minimal this-week outcome subsets that guarantee ``name``."""
        if _secured(name, i):
            return []
        if not any(holds[name][p][i] for p in range(n_prefix)):
            return []  # no this-week assignment reaches the target at all
        found = []
        # Subsets by increasing size: (chosen week games, winner per game).
        from itertools import combinations
        for size in range(1, k + 1):
            level = []
            for chosen in combinations(range(k), size):
                for assign in range(1 << size):
                    subset = {}
                    for j, pos in enumerate(chosen):
                        gi = week_gis[pos]
                        subset[gi] = games[gi][1] if (assign >> j) & 1 else games[gi][2]
                    ok = True
                    for p in range(n_prefix):
                        match = True
                        for j, pos in enumerate(chosen):
                            gi = week_gis[pos]
                            winner = games[gi][1] if (p >> pos) & 1 else games[gi][2]
                            if winner != subset[gi]:
                                match = False
                                break
                        if match and not holds[name][p][i]:
                            ok = False
                            break
                    if ok:
                        items = set(subset.items())
                        # Not minimal if an already found path is a
                        # proper subset of this candidate.
                        if any(set(f.items()) <= items for f in found):
                            continue
                        level.append(subset)
            if level:
                # Prefer paths that run through the team's own result,
                # then the earliest games, for a stable, readable order.
                def _rank(subset):
                    own = [gi for gi in subset
                           if i in (games[gi][1], games[gi][2])]
                    own_win = any(subset[gi] == i for gi in own)
                    return (0 if own_win else 1 if own else 2,
                            tuple(sorted(subset)))
                level.sort(key=_rank)
                found.extend(level)
                if len(found) >= max_paths:
                    break
        return found[:max_paths]

    def _conditions(subset, i):
        conds = []
        for gi in sorted(subset, key=lambda gi: (0 if i in (games[gi][1], games[gi][2]) else 1, gi)):
            _wk, a, b = games[gi]
            winner = subset[gi]
            loser = b if winner == a else a
            if i in (a, b):
                conds.append({"kind": "self",
                              "result": "win" if winner == i else "loss"})
            else:
                conds.append({"kind": "loss",
                              "roster_id": int(teams[loser]["roster_id"])})
        return conds

    def _annotate(name, subset, i):
        """Conditions for one clinch path, with points conditions added.

        Where the path's guarantee leans on a reachable PF tiebreak
        (see _pf_dependence), the held PF order may not be assumed
        silently: the path carries an explicit points condition. When
        the tiebreak comes into play only through a head to head loss
        this week, the condition is that loss with a margin ("lose by
        less than the current PF gap" is exactly what keeps the team
        ahead on points); otherwise it is a stay-ahead condition
        naming the opponent and the current lead.
        """
        conds = _conditions(subset, i)
        for j, margin_ok in _pf_dependence(name, i, subset).items():
            gap = round(base_pf[i] - base_pf[j], 1)
            if margin_ok:
                # The path gains the head to head loss itself as a
                # condition, carrying the margin: this is the narrow
                # loss clinch, a sufficient path the held PF order
                # alone could not state honestly.
                self_cond = None
                for c in conds:
                    if c["kind"] == "self" and c["result"] == "loss":
                        self_cond = c
                        break
                if self_cond is None:
                    self_cond = {"kind": "self", "result": "loss"}
                    conds.insert(0, self_cond)
                self_cond["margin_below"] = gap
                self_cond["margin_rid"] = int(teams[j]["roster_id"])
            else:
                conds.append({"kind": "points",
                              "roster_id": int(teams[j]["roster_id"]),
                              "lead": gap})
        return conds

    out_teams: dict = {}
    counts = {"can_clinch": 0, "bye_race": 0, "can_be_eliminated": 0,
              "already_clinched": 0}
    any_target_paths = False
    eliminated_rids = []
    for i, t in enumerate(teams):
        rid = int(t["roster_id"])
        # Status comes from this enumeration, not the gate's: the gate
        # seeds by wins then PF, while this surface seeds by the site's
        # playoff_seed_order (division record before PF), and the two can
        # disagree about a team on a division record tiebreak. One
        # seeding per surface keeps the rows and the paths consistent.
        if not ever_in[i]:
            status = "eliminated"
        elif _secured("berth", i):
            status = "clinched_bye" if _secured("bye", i) else "clinched"
        else:
            status = "alive"
        team_out = {
            "seed": seed_of[i], "status": status, "targets": [],
            "eliminated_if": [], "note": None,
            # Still able to finish 1st in some completion without having
            # it secured: the renderer uses this for the honest
            # "runs through the tiebreaks" needs line when no results
            # path settles the 1 seed this week.
            "first_live": bool(ever_first[i]) and status != "eliminated",
        }
        if status == "eliminated":
            eliminated_rids.append(rid)
            out_teams[rid] = team_out
            continue
        if status in ("clinched", "clinched_bye"):
            counts["already_clinched"] += 1
        secured = {name: _secured(name, i) for name in targets}
        paths = {}
        for name in ("first", "bye", "berth"):
            if name == "bye" and n_byes <= 0:
                continue
            if secured[name]:
                continue
            found = _minimal_paths(name, i)
            if found:
                paths[name] = [_annotate(name, s, i) for s in found]
        # A berth line only adds information when it is simpler than the
        # bye line: if the same results clinch a bye, the berth is implied.
        if "bye" in paths and "berth" in paths:
            best_bye = min(len(p) for p in paths["bye"])
            best_berth = min(len(p) for p in paths["berth"])
            if best_berth >= best_bye:
                del paths["berth"]
        for name in ("first", "bye", "berth"):
            if name in paths:
                team_out["targets"].append({"kind": name, "paths": paths[name]})
        if status == "alive":
            elim = _minimal_paths("out", i)
            if elim:
                team_out["eliminated_if"] = [_conditions(s, i) for s in elim]
                counts["can_be_eliminated"] += 1
            if paths:
                counts["can_clinch"] += 1
        if status == "clinched_bye" or "bye" in paths:
            counts["bye_race"] += 1
        if paths:
            # Any live target path this week, including a bye or the
            # 1 seed for a team whose berth is already secured.
            any_target_paths = True
        if status in ("clinched", "clinched_bye") and secured["first"]:
            # Even the 1 seed cannot move this week.
            team_out["note"] = "locked"
        elif (status in ("clinched", "clinched_bye")
                and not team_out["targets"]
                and not team_out["eliminated_if"]):
            team_out["note"] = "seeding_only"
        out_teams[rid] = team_out

    show = (counts["can_clinch"] > 0 or counts["can_be_eliminated"] > 0
            or any_target_paths)
    return {
        "show": show, "exact": True, "week": week, "teams": out_teams,
        "counts": counts, "eliminated": eliminated_rids,
    }


def scenario_summary(entry: dict) -> str:
    """Short "what you need" label for a single team entry (no dashes)."""
    status = entry.get("status")
    if status == "clinched_bye":
        return "Clinched bye"
    if status == "clinched":
        return "Clinched"
    if status == "eliminated":
        return "Eliminated"
    if entry.get("clinch_if_win_next"):
        return "Win and you're in"
    if entry.get("controls_destiny"):
        n = entry.get("wins_to_clinch")
        if n:
            return f"{n} win{'s' if n != 1 else ''} to clinch"
        return "Control your destiny"
    if entry.get("out_if_lose_next"):
        return "Must win to survive"
    if entry.get("needs_help"):
        return "Alive, needs help"
    return "Alive"
