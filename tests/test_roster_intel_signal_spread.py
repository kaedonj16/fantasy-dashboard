"""Roster Intel signal spread (2026-12-16 fix).

The old _signal collapsed 71% of a real dynasty league into "Hold":
- depth_n was anchored to the total rostered count at the position
  (~RB70/WR80 in a 10-team league), so the below-replacement branch that
  produces Stash/Cut almost never fired;
- years_exp came only from a player_values DB query that returned
  nothing usable in production, so the rookie leg of Stash never fired;
- the server ADP fallback (resolve_market_adp returns overall ADP
  floats only) never produced a pos_rank, so the market legs were dead;
- elite was 30% of startable (QB elite = 3, so a QB4 read Hold) and a
  player a tenth of a year past his prime line flipped Core -> Sell
  High on age alone.

These tests pin the general mechanisms, not any player by name.
"""
from __future__ import annotations

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

import app as app_module


# ── helpers ─────────────────────────────────────────────────────────────

def _row(pid, pos, prk, age, value=100.0, rank_chg=0, redraft_value=None):
    row = {
        "id": pid,
        "name": f"Player {pid}",
        "position": pos,
        "age": age,
        "value": value,
        "pos_rank": prk,
        "pos_rank_label": f"{pos}{prk}",
        "rank_change_7d": rank_chg,
        "pos_rank_change_7d": rank_chg,
    }
    if redraft_value is not None:
        row["redraft_value_1qb"] = redraft_value
    return row


def _compute(monkeypatch, viewer_players, rows, players_index=None, fc_adp=None,
             breakout_ids=(), viewer_settings=None):
    """Run _api_roster_intel_compute for a 10-team dynasty 1QB league
    (starters QB/RB/RB/WR/WR/TE/FLEX/FLEX) and return {pid: player_dict}."""
    import dashboard_services.breakout_api as breakout_api
    import dashboard_services.db as db_module

    monkeypatch.setattr(
        breakout_api, "get_breakout_candidates",
        lambda *a, **k: {"candidates": [{"player_id": p} for p in breakout_ids]},
    )

    def _no_db(*a, **k):
        raise RuntimeError("no DB in tests")

    monkeypatch.setattr(db_module, "get_conn", _no_db)

    viewer_roster = {"roster_id": 1, "players": [p["id"] for p in viewer_players]}
    if viewer_settings is not None:
        viewer_roster["settings"] = viewer_settings
    rosters = [viewer_roster]
    for rid in range(2, 11):
        rosters.append({"roster_id": rid, "players": []})
    ctx = {
        "platform": "sleeper",
        "league": {"settings": {"type": 2}},  # dynasty
        "rosters": rosters,
        "roster_map": {"1": "Viewer"},
        "model_value_table": rows,
        "roster_positions": [
            "QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "FLEX", "K", "DEF",
        ],
        "players_index": players_index or {},
        "players": {},
    }
    with app_module.app.test_request_context():
        resp = app_module._api_roster_intel_compute(
            ctx, "1qb", "1", fc_adp or {}, season=2026
        )
    data = resp.get_json()
    out = {}
    for team in data["teams"]:
        for pos, pdata in team["positions"].items():
            for p in pdata["players"]:
                out[p["player_id"]] = p
    return out


# Blackedraw-shaped tiers under the fix: startable QB10/RB27/WR27/TE17,
# elite QB4/RB11/WR11/TE7, depth QB20/RB47/WR47/TE27.

def test_qb4_is_core_not_hold(monkeypatch):
    """Elite is 40% of startable: a QB4 in 10-team 1QB is a Core player."""
    players = [_row("qb4", "QB", 4, 26.9, value=330.0)]
    out = _compute(monkeypatch, players, players)
    assert out["qb4"]["signal"] == "Core"


def test_young_player_below_new_depth_is_stash(monkeypatch):
    """WR60 at 23 is below the WR47 depth line and young -> Stash."""
    players = [_row("wr60", "WR", 60, 23.0, value=80.0)]
    out = _compute(monkeypatch, players, players)
    assert out["wr60"]["signal"] == "Stash"


def test_rookie_from_players_index_exp_is_stash(monkeypatch):
    """years_exp sourced from the players index ("exp") fires the rookie
    leg: a 26-year-old rookie ranked below depth is a Stash, and the
    response carries his years_exp instead of None."""
    players = [_row("wr55r", "WR", 55, 26.0, value=90.0)]
    index = {"wr55r": {"name": "Player wr55r", "exp": 0}}
    out = _compute(monkeypatch, players, players, players_index=index)
    assert out["wr55r"]["signal"] == "Stash"
    assert out["wr55r"]["years_exp"] == 0


def test_depth_line_is_startable_plus_margin_not_rostered_count(monkeypatch):
    """WR47 is the last rosterable spot (Hold); WR48 is below replacement
    (Cut when not young, not past-prime-rescued, not productive)."""
    players = [
        _row("wr47", "WR", 47, 26.0, value=120.0),
        _row("wr48", "WR", 48, 26.0, value=110.0),
    ]
    out = _compute(monkeypatch, players, players)
    assert out["wr47"]["signal"] == "Hold"
    assert out["wr48"]["signal"] == "Cut"


def test_barely_past_prime_elite_rb_is_core_not_sell_high(monkeypatch):
    """RB4 at 26.1 vs a prime line of 26, flat rank change, no market
    gap: age alone must not flip Core -> Sell High."""
    players = [_row("rb4", "RB", 4, 26.1, value=650.0, rank_chg=-1)]
    out = _compute(monkeypatch, players, players)
    assert out["rb4"]["signal"] == "Core"


def test_past_prime_starter_well_past_prime_still_sell_high(monkeypatch):
    """RB10 at 29 (prime + 3) has the age second signal -> Sell High."""
    players = [_row("rb10", "RB", 10, 29.0, value=400.0, rank_chg=0)]
    out = _compute(monkeypatch, players, players)
    assert out["rb10"]["signal"] == "Sell High"


def test_past_prime_starter_with_rank_spike_still_sell_high(monkeypatch):
    """RB15 at 27 (barely past prime) but spiking +6 in 7 days has the
    spike second signal -> Sell High."""
    players = [_row("rb15", "RB", 15, 27.0, value=350.0, rank_chg=6)]
    out = _compute(monkeypatch, players, players)
    assert out["rb15"]["signal"] == "Sell High"


def test_past_prime_starter_with_market_gap_still_sell_high(monkeypatch):
    """RB15 at 27 with the market ranking him 6 spots above our model
    (fc pos_rank 9 vs our 15) has the market second signal -> Sell High,
    and the response exposes the gap."""
    players = [_row("rb15m", "RB", 15, 27.0, value=350.0, rank_chg=0)]
    fc = {"rb15m": {"pos_rank": 9, "adp_rank": 40, "position": "RB"}}
    out = _compute(monkeypatch, players, players, fc_adp=fc)
    assert out["rb15m"]["signal"] == "Sell High"
    assert out["rb15m"]["mkt_gap"] == 6


def test_sleeper_leg_fires_on_market_gap(monkeypatch):
    """Our model well above the market (fc pos_rank 30 vs our WR20),
    mid-tier, in prime -> Sleeper."""
    players = [_row("wr20", "WR", 20, 26.0, value=300.0)]
    fc = {"wr20": {"pos_rank": 30, "adp_rank": 90, "position": "WR"}}
    out = _compute(monkeypatch, players, players, fc_adp=fc)
    assert out["wr20"]["signal"] == "Sleeper"


def test_past_prime_productive_body_is_hold_not_cut(monkeypatch):
    """A past-prime WR51 who still ranks as a rosterable redraft body is
    kept for production (Hold), not cut."""
    players = [
        _row("wr51", "WR", 51, 30.0, value=140.0, redraft_value=500.0),
    ]
    out = _compute(monkeypatch, players, players)
    assert out["wr51"]["signal"] == "Hold"


# ── Upgrade: surplus starter-caliber player is a package piece ──────────

def _starters_core():
    """Eight starters who fill QB/RB/RB/WR/WR/TE/FLEX/FLEX by value."""
    return [
        _row("qb1", "QB", 1, 27.0, value=400.0),
        _row("rb1", "RB", 1, 25.0, value=900.0),
        _row("rb2", "RB", 2, 25.0, value=850.0),
        _row("wr1", "WR", 1, 26.0, value=800.0),
        _row("wr2", "WR", 2, 26.0, value=750.0),
        _row("te1", "TE", 1, 27.0, value=600.0),
        _row("rb3", "RB", 3, 24.0, value=700.0),
        _row("wr3", "WR", 3, 25.0, value=650.0),
    ]


def test_surplus_startable_qb_in_1qb_is_upgrade(monkeypatch):
    """Purdy case: a QB4 sitting behind your QB1 in a 1QB league is
    surplus starter-caliber value -> Upgrade, not Core."""
    players = _starters_core() + [_row("qb4", "QB", 4, 26.9, value=330.0)]
    out = _compute(monkeypatch, players, players)
    assert out["qb4"]["signal"] == "Upgrade"
    # The starter himself is not surplus and stays Core.
    assert out["qb1"]["signal"] == "Core"


def test_surplus_startable_wr_is_upgrade(monkeypatch):
    """Egbuka case: WR23 behind three starting WRs (incl. flex) is a
    package piece -> Upgrade."""
    players = _starters_core() + [_row("wr23", "WR", 23, 24.1, value=345.0)]
    out = _compute(monkeypatch, players, players)
    assert out["wr23"]["signal"] == "Upgrade"


def test_bench_player_below_startable_tier_is_not_upgrade(monkeypatch):
    """Nix case: a surplus QB20 is not starter-caliber league-wide, so
    there is nothing to package -> not Upgrade."""
    players = _starters_core() + [_row("qb20", "QB", 20, 26.8, value=160.0)]
    out = _compute(monkeypatch, players, players)
    assert out["qb20"]["signal"] == "Hold"


def test_past_prime_surplus_starter_is_not_upgrade(monkeypatch):
    """Identical ranks, different ages: the prime-age surplus RB15 tags
    Upgrade; the barely-past-prime one (26.5 vs RB prime 26, no sell
    signal) routes to the regular logic instead -> Hold, never Upgrade."""
    prime = _starters_core() + [_row("rb15p", "RB", 15, 25.0, value=350.0)]
    out = _compute(monkeypatch, prime, prime)
    assert out["rb15p"]["signal"] == "Upgrade"

    past = _starters_core() + [_row("rb15o", "RB", 15, 26.5, value=350.0)]
    out = _compute(monkeypatch, past, past)
    assert out["rb15o"]["signal"] == "Hold"


# ── Downgrade: value far ahead of production, with the potential guardrail ──

def _fillers(pos, n, top_redraft=5000.0):
    """Model-table-only rows that occupy redraft ranks 1..n at a position,
    so a candidate's redraft (production) rank lands at n+1."""
    return [
        _row(f"fill{pos}{i}", pos, 100 + i, 27.0, value=50.0,
             redraft_value=top_redraft - i * 10.0)
        for i in range(n)
    ]


def test_young_high_potential_is_never_downgrade(monkeypatch):
    """Guardrail: a 23yo WR15 producing like a WR35 is paying for future
    production (age is more than 2 under the WR prime of 28) -> Hold,
    never Downgrade."""
    cand = _row("wr15y", "WR", 15, 23.0, value=400.0, redraft_value=100.0)
    rows = [cand] + _fillers("WR", 34)
    out = _compute(monkeypatch, [cand], rows)
    assert out["wr15y"]["signal"] == "Hold"


def test_elite_value_veteran_is_never_downgrade(monkeypatch):
    """Guardrail: Core-tier value (WR5, elite is WR11) with a huge
    production gap stays Core, never Downgrade."""
    cand = _row("wr5", "WR", 5, 27.0, value=700.0, redraft_value=100.0)
    rows = [cand] + _fillers("WR", 39)
    out = _compute(monkeypatch, [cand], rows)
    assert out["wr5"]["signal"] == "Core"


def test_breakout_player_is_never_downgrade(monkeypatch):
    """Guardrail: a Breakout Engine player with a qualifying production
    gap tags Breakout, never Downgrade."""
    cand = _row("wr18b", "WR", 18, 27.0, value=380.0, redraft_value=100.0)
    rows = [cand] + _fillers("WR", 35)
    out = _compute(monkeypatch, [cand], rows, breakout_ids=("wr18b",))
    assert out["wr18b"]["signal"] == "Breakout"


def test_late_prime_downgrade_fires_on_big_gap(monkeypatch):
    """28yo WR18 (at his prime, so the big gap applies) producing like a
    WR33: gap 15 -> Downgrade."""
    cand = _row("wr18", "WR", 18, 28.0, value=380.0, redraft_value=100.0)
    rows = [cand] + _fillers("WR", 32)
    out = _compute(monkeypatch, [cand], rows)
    assert out["wr18"]["signal"] == "Downgrade"


def test_past_prime_downgrade_fires_on_smaller_gap(monkeypatch):
    """30yo RB15 (past the RB prime of 26, so the small gap applies)
    producing like an RB23: gap 8 -> Downgrade, and it beats the aging
    Sell High leg because it names the more specific sell."""
    cand = _row("rb15d", "RB", 15, 30.0, value=350.0, redraft_value=100.0)
    rows = [cand] + _fillers("RB", 22)
    out = _compute(monkeypatch, [cand], rows)
    assert out["rb15d"]["signal"] == "Downgrade"


def test_same_gap_at_26_needs_the_big_gap(monkeypatch):
    """Age-tier pin: a 26yo WR (pre-prime band) with only the small gap
    (8) does NOT downgrade; the big gap (15) at the same age does."""
    small = _row("wr18s", "WR", 18, 26.0, value=380.0, redraft_value=100.0)
    rows = [small] + _fillers("WR", 25)  # produces WR26, gap 8
    out = _compute(monkeypatch, [small], rows)
    assert out["wr18s"]["signal"] == "Hold"

    big = _row("wr18g", "WR", 18, 26.0, value=380.0, redraft_value=100.0)
    rows = [big] + _fillers("WR", 32)  # produces WR33, gap 15
    out = _compute(monkeypatch, [big], rows)
    assert out["wr18g"]["signal"] == "Downgrade"


def test_no_redraft_rank_is_never_downgrade(monkeypatch):
    """Missing production is unknown, never a downgrade: a 28yo WR18
    with no redraft value anywhere keeps his regular tag."""
    cand = _row("wr18n", "WR", 18, 28.0, value=380.0)
    out = _compute(monkeypatch, [cand], [cand])
    assert out["wr18n"]["signal"] == "Hold"


def test_market_sell_high_beats_downgrade(monkeypatch):
    """Both apply (market gap 9, which clears the prime-age non-elite
    bar of 8, and production gap 18): Sell High wins."""
    cand = _row("wr18m", "WR", 18, 27.0, value=380.0, redraft_value=100.0)
    rows = [cand] + _fillers("WR", 35)
    fc = {"wr18m": {"pos_rank": 9, "adp_rank": 60, "position": "WR"}}
    out = _compute(monkeypatch, [cand], rows, fc_adp=fc)
    assert out["wr18m"]["signal"] == "Sell High"


# ── Market Sell High guard: the gap bar scales with potential ───────────

def test_young_player_small_market_gap_is_not_sell_high(monkeypatch):
    """Egbuka case: WR23 at 24.1 (potential territory, WR prime 28) with
    the market 11 spots above our model. Gap 11 < the potential bar of
    15, so no Sell High -- he falls through to Upgrade (surplus behind
    the starting WRs)."""
    players = _starters_core() + [_row("wr23g", "WR", 23, 24.1, value=345.0)]
    fc = {"wr23g": {"pos_rank": 12, "adp_rank": 50, "position": "WR"}}
    out = _compute(monkeypatch, players, players, fc_adp=fc)
    assert out["wr23g"]["signal"] == "Upgrade"
    assert out["wr23g"]["mkt_gap"] == 11


def test_young_player_big_market_gap_still_sell_high(monkeypatch):
    """Same young WR23, but the market is 16 spots above our model:
    gap 16 clears the potential bar of 15 -> Sell High."""
    players = _starters_core() + [_row("wr23b", "WR", 23, 24.1, value=345.0)]
    fc = {"wr23b": {"pos_rank": 7, "adp_rank": 30, "position": "WR"}}
    out = _compute(monkeypatch, players, players, fc_adp=fc)
    assert out["wr23b"]["signal"] == "Sell High"


def test_elite_player_market_gap_is_not_sell_high(monkeypatch):
    """Achane case: RB11 is elite value (elite is RB11) at 25.1, market
    6 spots above us. Elite needs a 15-spot gap -- and since a market
    rank cannot go below 1, an RB11's largest possible gap is 10, so
    the market leg can never fire on him; he stays Core even at the
    maximum possible gap."""
    players = [_row("rb11", "RB", 11, 25.1, value=500.0)]
    fc = {"rb11": {"pos_rank": 5, "adp_rank": 20, "position": "RB"}}
    out = _compute(monkeypatch, players, players, fc_adp=fc)
    assert out["rb11"]["signal"] == "Core"

    fc_max = {"rb11": {"pos_rank": 1, "adp_rank": 5, "position": "RB"}}
    out = _compute(monkeypatch, players, players, fc_adp=fc_max)
    assert out["rb11"]["signal"] == "Core"


def test_prime_age_non_elite_market_gap_bar_is_8(monkeypatch):
    """Prime-age non-elite starter (WR18 at 27, WR prime 28): a 6-spot
    market gap no longer sells (bar is 8, up from the old flat 5);
    a 9-spot gap does."""
    players = [_row("wr18p", "WR", 18, 27.0, value=380.0)]
    fc6 = {"wr18p": {"pos_rank": 12, "adp_rank": 60, "position": "WR"}}
    out = _compute(monkeypatch, players, players, fc_adp=fc6)
    assert out["wr18p"]["signal"] == "Hold"

    fc9 = {"wr18p": {"pos_rank": 9, "adp_rank": 45, "position": "WR"}}
    out = _compute(monkeypatch, players, players, fc_adp=fc9)
    assert out["wr18p"]["signal"] == "Sell High"


def test_past_prime_market_gap_bar_stays_5(monkeypatch):
    """Past-prime starter (RB15 at 27, RB prime 26) with a 6-spot
    market gap still tags Sell High: the past-prime bar stays 5."""
    players = [_row("rb15g", "RB", 15, 27.0, value=350.0, rank_chg=0)]
    fc = {"rb15g": {"pos_rank": 9, "adp_rank": 40, "position": "RB"}}
    out = _compute(monkeypatch, players, players, fc_adp=fc)
    assert out["rb15g"]["signal"] == "Sell High"


# ── server ADP fallback: derive pos_rank from overall ADP ───────────────

def test_server_adp_fallback_derives_pos_rank(monkeypatch):
    """resolve_market_adp returns {id: overall ADP float} only. The
    roster-intel fallback must derive per-position ranks by ordering
    ADP within position, so the market legs can fire server-side."""
    import dashboard_services.adp_service as adp_service

    monkeypatch.setattr(
        adp_service, "resolve_market_adp",
        lambda *a, **k: {"p1": 10.0, "p2": 20.0, "p3": 15.0, "p4": 5.0},
    )
    monkeypatch.setattr(
        app_module, "get_players_index_global",
        lambda: {
            "p1": {"pos": "RB"}, "p2": {"pos": "RB"},
            "p3": {"pos": "WR"}, "p4": {},
        },
    )
    out = app_module._server_roster_intel_adp(2026, "1qb", scoring_type="dynasty")
    assert out["p1"]["pos_rank"] == 1
    assert out["p2"]["pos_rank"] == 2
    assert out["p3"]["pos_rank"] == 1
    assert out["p1"]["position"] == "RB"
    # Unknown position stays fail-closed: no invented pos_rank.
    assert "pos_rank" not in out["p4"]


# ── Team context: the same player is a different verdict per team ──────
# Window from the roster record: contender win_pct >= 0.6 (9-5),
# rebuilder <= 0.4 (5-9), anything else or no record = gates inert.

def test_aging_sell_high_suppressed_for_contender(monkeypatch):
    """Same aging starter (RB15 at 28, prime + 2 second signal):
    on a 9-5 contender he is a Hold for the playoff run; on a 5-9
    rebuilder he is a Sell High; at prime + 3 (29) even the contender
    sells."""
    cand = _row("rb15w", "RB", 15, 28.0, value=350.0, rank_chg=0)
    out = _compute(monkeypatch, [cand], [cand],
                   viewer_settings={"wins": 9, "losses": 5, "ties": 0})
    assert out["rb15w"]["signal"] == "Hold"

    out = _compute(monkeypatch, [cand], [cand],
                   viewer_settings={"wins": 5, "losses": 9, "ties": 0})
    assert out["rb15w"]["signal"] == "Sell High"

    older = _row("rb15w3", "RB", 15, 29.0, value=350.0, rank_chg=0)
    out = _compute(monkeypatch, [older], [older],
                   viewer_settings={"wins": 9, "losses": 5, "ties": 0})
    assert out["rb15w3"]["signal"] == "Sell High"


def test_below_depth_rookie_is_stash_even_for_contender_at_loaded_position(monkeypatch):
    """Same below-depth rookie (WR55, exp 0) behind four startable WRs
    (have 4 > need 3): Stash regardless of team window. A contender
    does NOT cut him for a win-now bench spot -- Stash only exists in
    dynasty (stashable requires not-redraft), and dynasty contenders
    still roster prospects; win-now bench pressure is a redraft idea.
    This pins the removed contender Stash-to-Cut gate against return."""
    loaded = [
        _row("wr1L", "WR", 1, 26.0, value=800.0),
        _row("wr2L", "WR", 2, 26.0, value=750.0),
        _row("wr10L", "WR", 10, 26.0, value=500.0),
        _row("wr12L", "WR", 12, 26.0, value=450.0),
    ]
    rookie = _row("wr55L", "WR", 55, 26.0, value=90.0)
    players = loaded + [rookie]
    index = {"wr55L": {"name": "Player wr55L", "exp": 0}}

    out = _compute(monkeypatch, players, players, players_index=index,
                   viewer_settings={"wins": 9, "losses": 5, "ties": 0})
    assert out["wr55L"]["signal"] == "Stash"

    out = _compute(monkeypatch, players, players, players_index=index,
                   viewer_settings={"wins": 5, "losses": 9, "ties": 0})
    assert out["wr55L"]["signal"] == "Stash"

    out = _compute(monkeypatch, players, players, players_index=index,
                   viewer_settings={"wins": 7, "losses": 7, "ties": 0})
    assert out["wr55L"]["signal"] == "Stash"


def test_cut_protection_for_last_startable_at_position(monkeypatch):
    """TE25 at 31 is a Cut case (past prime, outside startable, not
    productive) -- but when he is his team's second TE behind one
    startable (have 1 <= need 2) and still inside the depth tier, he
    floors at Hold. With three startable TEs ahead of him, the
    protection is gone and he is a Cut."""
    te25 = _row("te25", "TE", 25, 31.0, value=200.0)
    thin = [_row("te5", "TE", 5, 27.0, value=600.0), te25]
    out = _compute(monkeypatch, thin, thin)
    assert out["te25"]["signal"] == "Hold"

    deep = [
        _row("te5d", "TE", 5, 27.0, value=600.0),
        _row("te10d", "TE", 10, 27.0, value=500.0),
        _row("te12d", "TE", 12, 27.0, value=450.0),
        te25,
    ]
    out = _compute(monkeypatch, deep, deep)
    assert out["te25"]["signal"] == "Cut"


def test_downgrade_needs_cover_at_thin_position(monkeypatch):
    """Same Downgrade case (28yo WR18 producing like a WR33) on a
    contender: as his team's only startable WR (have 1 < need 3) he is
    a Hold -- you do not sell your only cover; with three startable
    WRs around him, the Downgrade fires."""
    cand = _row("wr18t", "WR", 18, 28.0, value=380.0, redraft_value=100.0)
    rows = [cand] + _fillers("WR", 32)
    out = _compute(monkeypatch, [cand], rows,
                   viewer_settings={"wins": 9, "losses": 5, "ties": 0})
    assert out["wr18t"]["signal"] == "Hold"

    cover = [
        _row("wr5t", "WR", 5, 26.0, value=700.0),
        _row("wr12t", "WR", 12, 26.0, value=500.0),
        _row("wr20t", "WR", 20, 26.0, value=420.0),
        cand,
    ]
    out = _compute(monkeypatch, cover, cover + _fillers("WR", 32),
                   viewer_settings={"wins": 9, "losses": 5, "ties": 0})
    assert out["wr18t"]["signal"] == "Downgrade"


def test_no_record_behaves_exactly_as_pre_gate(monkeypatch):
    """No settings/record on the roster: no window is invented and the
    record-based gates are inert -- the aging starter sells and the
    Thin-position Downgrade case fires, exactly as before the gates.
    A neutral 7-7 record also leaves the contender-only gate inert."""
    cand = _row("rb15n", "RB", 15, 28.0, value=350.0, rank_chg=0)
    out = _compute(monkeypatch, [cand], [cand])
    assert out["rb15n"]["signal"] == "Sell High"

    out = _compute(monkeypatch, [cand], [cand],
                   viewer_settings={"wins": 7, "losses": 7, "ties": 0})
    assert out["rb15n"]["signal"] == "Sell High"

    dg = _row("wr18nr", "WR", 18, 28.0, value=380.0, redraft_value=100.0)
    rows = [dg] + _fillers("WR", 32)
    out = _compute(monkeypatch, [dg], rows)
    assert out["wr18nr"]["signal"] == "Downgrade"


# ── source-shape guards ─────────────────────────────────────────────────

def test_compute_source_has_no_rostered_count_depth_anchor():
    from pathlib import Path

    src = Path(app_module.__file__).read_text(encoding="utf-8")
    start = src.find("def _api_roster_intel_compute")
    end = src.find("def api_trade_targets", start)
    body = src[start:end]
    assert "rostered_ct" not in body
    assert "round(_s * 0.40)" in body
    assert "sell_second" in body
