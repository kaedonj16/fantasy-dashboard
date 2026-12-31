"""My Season Wrapped: the cross-league (portfolio) deck.

Covers the pure aggregation (combined record, playoff-position count,
title odds ladder + average, most-drafted counting, steal/bust from the
viewer's own graded picks, slide omission when data is missing, the 2+
league gate) and the rendered overlay (shared Wrapped chrome, flat
grounds rotation, the chalk play layer, the single failure footnote).

The aggregation tests need no stack. The render tests follow the repo
convention: skipped when Flask/pandas aren't installed.
"""
import pytest

from dashboard_services.my_season import (
    aggregate_portfolio,
    build_my_season_slides,
    completed_nfl_week,
    my_season_available,
    my_season_unlocked,
)


def _league(name, platform="sleeper", wins=0, losses=0, ties=0, pf=1000.0,
            rank=None, total=12, spots=None, playoff=None, title=None,
            players=None, picks=None, loaded=True, team="My Team"):
    return {
        "platform": platform, "league_id": name, "season": 2026,
        "name": name, "team_name": team, "loaded": loaded,
        "wins": wins, "losses": losses, "ties": ties, "pf": pf,
        "rank": rank, "total_teams": total, "playoff_spots": spots,
        "playoff_odds": playoff, "title_odds": title,
        "roster_players": players or [], "draft_picks": picks or [],
        "next_matchup": "",
    }


def _two_leagues():
    return [
        _league("Alpha", wins=10, losses=2, pf=1859.2, rank=1, spots=6,
                playoff=99.9, title=52.3,
                players=[{"name": "James Cook", "pos": "RB"},
                         {"name": "Caleb Williams", "pos": "QB"}],
                picks=[{"name": "Christian Watson", "pos": "WR",
                        "delta_pick": 29, "round": 11, "label": "11.06",
                        "draft_pos_rank": 34, "finish_label": "WR5"},
                       {"name": "Josh Jacobs", "pos": "RB",
                        "delta_pick": -109, "round": 2, "label": "2.03",
                        "draft_pos_rank": 5, "finish_label": "RB40"}]),
        _league("Beta", platform="espn", wins=7, losses=5, pf=1500.0,
                rank=6, spots=6, playoff=63.7, title=3.2,
                players=[{"name": "James Cook", "pos": "RB"},
                         {"name": "Trey McBride", "pos": "TE"}]),
        _league("Gamma", platform="yahoo", wins=3, losses=9, pf=1100.0,
                rank=9, spots=6, playoff=0.0, title=0.4,
                players=[{"name": "James Cook", "pos": "RB"},
                         {"name": "Caleb Williams", "pos": "QB"}]),
    ]


def test_combined_record_math():
    agg = aggregate_portfolio(_two_leagues())
    assert (agg["wins"], agg["losses"], agg["ties"]) == (20, 16, 0)
    assert agg["record"] == "20-16"
    assert agg["win_pct"] == pytest.approx(20 / 36)


def test_combined_record_counts_ties_as_half_win():
    agg = aggregate_portfolio([
        _league("A", wins=5, losses=5, ties=2),
        _league("B", wins=5, losses=7, ties=0),
    ])
    assert agg["record"] == "10-12-2"
    assert agg["win_pct"] == pytest.approx(11 / 24)


def test_playoff_position_count_needs_known_cutoff():
    agg = aggregate_portfolio(_two_leagues())
    # Alpha (1st of 6 spots) and Beta (6th of 6) are in; Gamma (9th) is out.
    assert agg["playoff_in"] == 2
    assert agg["playoff_known"] == 3
    agg2 = aggregate_portfolio([
        _league("A", wins=9, losses=3, rank=1, spots=None),
        _league("B", wins=9, losses=3, rank=2, spots=None),
    ])
    # No cutoff known anywhere: the count is not determinable.
    assert agg2["playoff_known"] == 0


def test_title_ladder_ordering_and_average():
    agg = aggregate_portfolio(_two_leagues())
    assert [lg["name"] for lg in agg["title_ladder"]] == [
        "Alpha", "Beta", "Gamma"]
    assert agg["title_favorite"]["name"] == "Alpha"
    assert agg["avg_title_odds"] == pytest.approx((52.3 + 3.2 + 0.4) / 3)


def test_most_drafted_counts_across_leagues():
    agg = aggregate_portfolio(_two_leagues())
    top = agg["most_drafted"][0]
    assert top["name"] == "James Cook"
    assert len(top["leagues"]) == 3
    assert set(top["leagues"]) == {"Alpha", "Beta", "Gamma"}
    # Caleb Williams is in 2 of 3; McBride in 1 (below the >= 2 cut).
    names = [e["name"] for e in agg["most_drafted"]]
    assert names == ["James Cook", "Caleb Williams"]
    assert agg["most_drafted_total"] == 3


def test_most_drafted_dedupes_within_one_league():
    agg = aggregate_portfolio([
        _league("A", players=[{"name": "James Cook", "pos": "RB"},
                              {"name": "James Cook", "pos": "RB"}]),
        _league("B", players=[{"name": "James Cook", "pos": "RB"}]),
    ])
    assert len(agg["most_drafted"][0]["leagues"]) == 2


def test_steal_and_bust_from_graded_picks():
    agg = aggregate_portfolio(_two_leagues())
    assert agg["steal"]["name"] == "Christian Watson"
    assert agg["steal"]["delta_pick"] == 29
    assert agg["steal"]["_league"]["name"] == "Alpha"
    assert agg["bust"]["name"] == "Josh Jacobs"
    assert agg["bust"]["delta_pick"] == -109


def test_no_bust_when_every_pick_beat_its_slot():
    agg = aggregate_portfolio([
        _league("A", picks=[{"name": "X", "pos": "WR", "delta_pick": 5}]),
        _league("B", picks=[{"name": "Y", "pos": "RB", "delta_pick": 2}]),
    ])
    assert agg["steal"]["name"] == "X"
    assert agg["bust"] is None


def test_failed_league_contributes_nothing_but_its_name():
    leagues = _two_leagues() + [
        _league("Dead", platform="yahoo", loaded=False)]
    agg = aggregate_portfolio(leagues)
    assert agg["n_leagues"] == 3
    assert agg["record"] == "20-16"
    assert [lg["name"] for lg in agg["failed"]] == ["Dead"]


def test_gate_requires_two_loaded_leagues():
    assert not my_season_available(aggregate_portfolio([_league("A")]))
    assert not my_season_available(aggregate_portfolio([
        _league("A"), _league("B", loaded=False)]))
    assert my_season_available(aggregate_portfolio(_two_leagues()))
    assert build_my_season_slides(aggregate_portfolio([_league("A")]),
                                  2026, "Me") == []


def test_slides_omit_missing_data():
    # No title odds, no picks, no rosters, no cutoffs: only the slides
    # the remaining data can honestly fill.
    agg = aggregate_portfolio([
        _league("A", wins=8, losses=4, rank=2),
        _league("B", wins=6, losses=6, rank=5),
    ])
    kinds = [s["kind"] for s in build_my_season_slides(agg, 2026, "Me")]
    assert "mstitle" not in kinds
    assert "mschamp" not in kinds
    assert "msplayoff" not in kinds
    assert kinds.count("mvp") == 0  # no steal / bust slides
    assert "performers" not in kinds  # no most-drafted slide
    assert "cover" in kinds and "msrecord" in kinds


def test_full_deck_slide_order_and_grounds():
    agg = aggregate_portfolio(_two_leagues())
    slides = build_my_season_slides(agg, 2026, "Kaedon")
    assert [s["kind"] for s in slides] == [
        "cover", "msplayoff", "msrecord", "mstitle", "mvp", "standings",
        "yourseason", "performers", "standings", "mvp", "standings",
        "msforget", "mschamp", "msverdict",
    ]
    themes = [s["theme"] for s in slides]
    assert all(a != b for a, b in zip(themes, themes[1:])), themes
    assert themes[12] == "gold"  # gold only on the championship card


def test_verdict_footnote_names_failed_league_once():
    leagues = _two_leagues() + [
        _league("1307110", platform="yahoo", loaded=False)]
    agg = aggregate_portfolio(leagues)
    slides = build_my_season_slides(agg, 2026, "Kaedon")
    verdict = slides[-1]
    assert verdict["kind"] == "msverdict"
    assert verdict["footnote"].count("could not be loaded") == 1
    assert "Yahoo league 1307110" in verdict["footnote"]
    # The footnote lives on the verdict only, nowhere else in the deck.
    for s in slides[:-1]:
        assert "could not be loaded" not in str(s.get("sub") or "")
        assert "could not be loaded" not in str(s.get("footnote") or "")


def test_no_em_or_en_dashes_in_slide_copy():
    agg = aggregate_portfolio(_two_leagues())
    for s in build_my_season_slides(agg, 2026, "Kaedon"):
        for key in ("eyebrow", "big", "label", "sub", "title"):
            txt = str(s.get(key) or "")
            assert "—" not in txt and "–" not in txt, (key, txt)


# ── Rendered overlay ────────────────────────────────────────────────────────

def _render():
    pytest.importorskip("flask")
    pytest.importorskip("pandas")
    from dashboard_services.pages import history_page as H
    agg = aggregate_portfolio(_two_leagues())
    return H.render_my_season_wrapped_overlay(agg, 2026, "Kaedon")


def test_rendered_overlay_chrome_and_namespace():
    html = _render()
    assert html
    assert 'id="myseasonOverlay"' in html
    assert 'id="myseasonShare"' in html
    assert 'id="myseasonPause"' in html
    # Story form (Kaedon, 2026-12-31): the portfolio deck merges into
    # story slides with lava grounds and beat staging (six here: this
    # fixture's raw deck has no postseason slide).
    assert html.count("<section class='wrapped-slide") == 6
    assert html.count("ws-story") >= 6
    assert "My Season" in html


def test_rendered_ladder_is_editorial_rows_not_a_panel():
    html = _render()
    assert "Who can win it" in html
    assert "52.3%" in html and "3.2%" in html
    # The ladder rides The Title Race story slide as shared story
    # rows (hairline trows), no panel classes.
    assert "data-kind='titlerace'" in html
    assert "class='trow'" in html
    assert "tw-standings" not in html
    assert "teamlist" not in html


def test_rendered_story_layer_has_no_chalk_plays():
    # Kaedon's ruling (2026-12-31): the 20-second chalk-play scenes
    # are gone entirely; My Season gets lava + wipes + beat staging
    # like every other deck.
    html = _render()
    assert "ms-play" not in html
    assert "animateMotion" not in html
    assert "marker-end" not in html and "markerEnd" not in html
    assert "data-lava=" in html
    assert "ws-beat" in html


def test_rendered_championship_preview_has_tbd_slots():
    html = _render()
    # The championship card rides The Title Race story slide.
    assert "data-kind='titlerace'" in html
    assert html.count("TBD") >= 2
    assert "CHAMPIONSHIP CARD" in html


def test_launcher_uses_myseason_namespace():
    pytest.importorskip("flask")
    pytest.importorskip("pandas")
    from dashboard_services.pages import history_page as H
    html = H.my_season_launcher_html()
    assert "id='myseasonLaunch'" in html
    assert "/api/my-season/wrapped" in html
    assert "My Season Wrapped" in html


# ── Global gate: hidden until the end of NFL Week 17 ────────────────────────

def _state(week, prev=None, season=2026, stype="reg"):
    s = {"season": season, "week": week, "season_type": stype}
    if prev is not None:
        s["previous_week"] = prev
    return s


def test_completed_week_trusts_previous_week_then_week_minus_one():
    # Sleeper flips to the upcoming week and reports the finished one.
    assert completed_nfl_week(_state(18, prev=17)) == 17
    assert completed_nfl_week(_state(12, prev=11)) == 11
    # No usable previous_week: fall back to week - 1.
    assert completed_nfl_week(_state(18)) == 17
    assert completed_nfl_week(_state(2)) == 1
    # Nothing completed yet, and unknown state.
    assert completed_nfl_week(_state(1)) == 0
    assert completed_nfl_week({}) == 0
    assert completed_nfl_week(None) == 0


def test_gate_hidden_before_end_of_week_17():
    # Mid Week 17: the state is on 17, only 16 completed.
    assert not my_season_unlocked(2026, _state(17, prev=16))
    # Earlier weeks, and the preseason/offseason shapes.
    assert not my_season_unlocked(2026, _state(16, prev=15))
    assert not my_season_unlocked(2026, _state(3, prev=2))
    assert not my_season_unlocked(2026, _state(0, stype="off"))
    assert not my_season_unlocked(2026, _state(0, stype="pre"))


def test_gate_opens_once_week_17_has_ended():
    # State advanced to Week 18 with 17 completed: the deck opens.
    assert my_season_unlocked(2026, _state(18, prev=17))
    # Postseason state: Week 17 is certainly over.
    assert my_season_unlocked(2026, _state(19, prev=18, stype="post"))
    assert my_season_unlocked(2026, _state(18, stype="post"))


def test_gate_past_season_open_future_season_closed():
    # A Wrapped for a past season is always available, even mid-season
    # of the current one; a future season's never is.
    assert my_season_unlocked(2025, _state(6, prev=5, season=2026))
    assert not my_season_unlocked(2027, _state(18, prev=17, season=2026))


def test_gate_unknown_state_reads_closed():
    assert not my_season_unlocked(2026, {})
    assert not my_season_unlocked(2026, None)


def test_no_league_is_subsetted_out_once_open():
    # The gate is global, not per league: a team that missed the
    # playoffs entirely (Gamma: 9th, 0.0 playoff odds) still counts
    # fully in every aggregate once the deck opens.
    agg = aggregate_portfolio(_two_leagues())
    assert agg["n_leagues"] == 3
    assert agg["record"] == "20-16"  # Gamma's 3-9 included
    assert [lg["name"] for lg in agg["title_ladder"]] == [
        "Alpha", "Beta", "Gamma"]  # Gamma's 0.4 title odds included
    kinds = [s["kind"] for s in build_my_season_slides(agg, 2026, "Me")]
    assert "msforget" in kinds  # Gamma is the one to forget, not hidden


# ── Endpoint + launcher gate behavior ───────────────────────────────────────

def _ms_endpoint_client(offline_client, monkeypatch, state, leagues):
    pytest.importorskip("openai")
    import app as appmod
    import dashboard_services.my_season as MS
    monkeypatch.setattr(appmod, "get_nfl_state", lambda: state)
    calls = []

    def fake_collect(account_id, season, ctx_loader):
        calls.append((account_id, season))
        return leagues

    monkeypatch.setattr(MS, "collect_my_season_leagues", fake_collect)
    client = appmod.app.test_client()
    with client.session_transaction() as sess:
        sess["account_id"] = 42
    return client, calls


def test_endpoint_returns_no_deck_before_end_of_week_17(
        offline_client, monkeypatch):
    client, calls = _ms_endpoint_client(
        offline_client, monkeypatch, _state(17, prev=16), _two_leagues())
    resp = client.get("/api/my-season/wrapped")
    assert resp.status_code == 200
    assert resp.get_json()["html"] == ""
    # The gate fires before any league loading happens.
    assert calls == []


def test_endpoint_serves_full_deck_after_week_17(offline_client, monkeypatch):
    client, calls = _ms_endpoint_client(
        offline_client, monkeypatch, _state(18, prev=17), _two_leagues())
    resp = client.get("/api/my-season/wrapped")
    assert resp.status_code == 200
    html = resp.get_json()["html"]
    assert 'id="myseasonOverlay"' in html
    assert calls  # leagues were loaded
    # All three leagues in the deck, the non-playoff one included.
    assert "Gamma" in html


def test_endpoint_still_requires_two_leagues_once_open(
        offline_client, monkeypatch):
    client, _ = _ms_endpoint_client(
        offline_client, monkeypatch, _state(18, prev=17),
        [_league("Solo", wins=9, losses=3, rank=1, spots=6, title=40.0)])
    resp = client.get("/api/my-season/wrapped")
    assert resp.get_json()["html"] == ""


def _pf_league(league_id, name):
    return {
        "league_id": league_id, "name": name, "platform": "sleeper",
        "wins": 8, "losses": 5, "rank": 3, "total_teams": 12,
        "record": "8-5", "streak": ["W", "L", "W"],
        "pos_user_vals": {}, "pos_league_avgs": {}, "pos_user_rank": {},
    }


def _pf_body(offline_client):
    import app as appmod
    leagues = [_pf_league("1", "Alpha"), _pf_league("2", "Beta")]
    with offline_client.application.test_request_context("/portfolio"):
        from flask import session
        session["account_id"] = 42
        return appmod.build_portfolio_body(
            "tester", valid_leagues=leagues, all_leagues_data=leagues,
            season=2026, holdings=[], num_leagues=2, nfl_exposure=[],
            cross_pos={}, total_wins=16, total_losses=10, total_ties=0)


def test_launcher_hidden_before_end_of_week_17(offline_client):
    # offline_client's canned NFL state is the offseason (week 0).
    body = _pf_body(offline_client)
    assert "myseasonLaunch" not in body


def test_launcher_shows_after_week_17(offline_client, monkeypatch):
    pytest.importorskip("openai")
    import app as appmod
    monkeypatch.setattr(appmod, "get_nfl_state",
                        lambda: _state(18, prev=17))
    body = _pf_body(offline_client)
    assert "myseasonLaunch" in body
