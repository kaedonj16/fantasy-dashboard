"""One win sim, everywhere.

The dashboard hero, the dashboard preview slide, the Weekly Hub slide
and the League Scores tab must all quote the SAME win probability for
the same game: one Lineup Lab simulation, one set of inputs, one
seeded result. These tests pin the alignment mechanisms:

- the compact (dashboard) slide runs the sim on the full schedule
  lookup, exactly like the full slide, so compact vs full renders of
  the same pregame matchup report the identical win probability;
- the dashboard passes its league_id into the slide render (the sim
  seeds and caches on it — without it the home page drew a different
  Monte Carlo sample than the Matchups page);
- the League Scores payload prices games with simulate_matchup_line,
  not the analytic model, and both of its call sites pass the league
  identity through.
"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("flask")


def _matchups_mod():
    from dashboard_services import matchups as mmod
    return mmod


def _patch_slide_loaders(monkeypatch, m):
    monkeypatch.setattr("dashboard_services.api.get_nfl_state", lambda: {})
    monkeypatch.setattr(m, "load_week_stats", lambda *a, **k: {})
    monkeypatch.setattr(m, "load_week_schedule", lambda *a, **k: [])
    monkeypatch.setattr(m, "load_teams_index", lambda: {})
    monkeypatch.setattr(m, "build_offense_rankings", lambda *a: {})
    monkeypatch.setattr(m, "get_nfl_scores_for_date", lambda *a: None)
    monkeypatch.setattr("utils.data_cache.load_week_projection", lambda *a, **k: {})


def _pregame_matchup(m):
    def _team(rid, name, pids, total):
        per = total / len(pids)
        return {
            "roster_id": rid, "name": name, "avatar": "", "record": "10-3",
            "pts_total": 0.0, "proj_total": total,
            "starters": [
                {"pid": pid, "name": pid, "pos": "WR", "pts": 0.0, "nfl": "KC"}
                for pid in pids
            ],
        }

    left_pids = [f"l{i}" for i in range(9)]
    right_pids = [f"r{i}" for i in range(9)]
    matchup = {
        "left": _team("1", "Team A", left_pids, 124.9),
        "right": _team("2", "Team B", right_pids, 136.4),
        "h2h": {},
    }
    proj = {pid: 124.9 / 9 for pid in left_pids}
    proj.update({pid: 136.4 / 9 for pid in right_pids})
    status = {pid: m.STATUS_NOT_STARTED for pid in proj}
    return matchup, proj, status


def test_compact_and_full_slides_agree_on_win_prob(monkeypatch):
    m = _matchups_mod()
    _patch_slide_loaders(monkeypatch, m)
    matchup, proj, status = _pregame_matchup(m)
    kwargs = dict(
        status_by_pid=status,
        projections={14: {"projections": proj}},
        players={}, teams={}, team_game_lookup={},
        league_id="1312067280816832512",
    )
    out_compact: dict = {}
    m.render_matchup_slide(
        "2026", matchup, w=14, proj_week=13, compact=True,
        # The dashboard hands the compact slide the shared schedule
        # lookup explicitly (compact slides never load it themselves);
        # the full slide loads the same process-cached object.
        schedule_lookup=m.slide_shared_lookups("2026", 14)[2],
        win_prob_out=out_compact, **kwargs)
    out_full: dict = {}
    m.render_matchup_slide(
        "2026", matchup, w=14, proj_week=13, compact=False,
        win_prob_out=out_full, **kwargs)
    assert out_compact.get("left_win_prob") is not None
    assert out_full.get("left_win_prob") == out_compact["left_win_prob"]


def test_league_scores_uses_the_slide_sim(monkeypatch):
    m = _matchups_mod()
    matchup, proj, status = _pregame_matchup(m)
    monkeypatch.setattr(
        m, "simulate_matchup_line",
        lambda *a, **k: {"win_prob": 0.43})
    payload = m.build_league_scores_list(
        [matchup], "1", status, proj,
        league_id="L1", season="2026", week=14)
    assert payload[0]["win_prob"] == pytest.approx(43.0)


def test_league_scores_falls_back_to_analytic_when_sim_has_no_line(monkeypatch):
    m = _matchups_mod()
    matchup, proj, status = _pregame_matchup(m)
    monkeypatch.setattr(m, "simulate_matchup_line", lambda *a, **k: None)
    payload = m.build_league_scores_list(
        [matchup], "1", status, proj,
        league_id="L1", season="2026", week=14)
    assert payload[0]["win_prob"] is not None


def test_one_sim_source_pins():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    dash = (root / "dashboard_services" / "pages" / "dashboard_page.py").read_text()
    slide_call = dash[dash.index("_dash_preview_slide = render_matchup_slide"):]
    slide_call = slide_call[:slide_call.index("if _dash_matchups else")]
    assert "league_id=str(league_id)" in slide_call
    assert "schedule_lookup=_dash_schedule_lookup" in slide_call

    matchups = (root / "dashboard_services" / "matchups.py").read_text()
    compact_branch = matchups[matchups.index("    if compact:"):]
    compact_branch = compact_branch[:compact_branch.index("    else:")]
    assert "team_schedule_lookup = schedule_lookup or {}" in compact_branch
    assert "slide_shared_lookups" not in compact_branch

    hub = (root / "dashboard_services" / "pages" / "weekly_hub_page.py").read_text()
    assert 'league_id=str(league_id), season=season, week=default_week' in hub
    app = (root / "app.py").read_text()
    assert 'league_id=str(ctx.get("resolved_league_id") or league_id)' in app
