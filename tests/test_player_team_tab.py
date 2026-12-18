"""Player modal Team tab: /api/player-team endpoint and UI wiring."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _player_team_route_src() -> str:
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    start = src.find("def api_player_team")
    end = src.find("clean_nan_for_json = _sanitize_for_json", start)
    assert start > 0 and end > start
    return src[start:end]


def test_player_team_route_exists_and_uses_real_sources():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    start = src.find("def api_player_team")
    assert start > 0
    body = src[start:start + 5500]
    assert "get_players_index_global()" in body
    assert "load_relevant_index()" in body
    assert "get_team_full_name" in body
    assert "load_teams_index()" in body
    assert "get_players_global()" in body
    assert "_compute_team_offense_ranks" in body
    assert "build_team_schedule" in body
    assert "resolve_team_for_season" in body
    assert "schedule" in body
    assert "def api_player_team_boxscore" in src
    assert "get_shaped_boxscore" in src
    helpers = src[src.find("# ── Player modal Team tab"):start + 500]
    assert "stats_player_reg_" in helpers
    assert "fetch_season_snap_counts" in helpers
    assert "normalize_name" in helpers
    assert "_TEAM_OFFENSE_RANKS_CACHE" in helpers
    assert "_canon_team_abbr" in helpers


def test_player_modal_team_tab_ui_wiring():
    js = (ROOT / "static" / "player_modal.js").read_text(encoding="utf-8")
    assert 'id="pmTabTeam"' in js
    assert 'id="pm-panel-team"' in js
    assert "_pmBuildTeamHTML" in js
    assert "/api/player-team/" in js
    assert "pmHasTeam" in js
    assert "'team'" in js
    assert "_pmTeamAdvOpen" in js
    assert "teamNavigation:true" in js.replace(" ", "")
    assert "Back to ${_pmEsc(prev.playerName)}" in js
    assert "pmPickTeamSeason" in js
    assert "pm-team-season-pills" in js
    assert "available_seasons" in js
    assert "data_mode" in js
    # O-line lives in its own Team-tab section (not mixed into Offense Profile
    # volume ranks), with position-primary highlighting and short labels.
    assert "pm-oline-sec" in js
    assert "Offensive Line" in js
    assert "pm-tp-primary" in js
    assert "Pass Block Grade" not in js
    assert "Run Block Grade" not in js
    assert "mkOl('Pass Block'" in js
    assert "mkOl('Run Block'" in js
    assert "mkOl('Overall'" in js
    assert "oline_' + metric" in js
    # Must not append O-line rows into the Offense Profile volume block.
    assert "${profile}${olineRows}" not in js
    assert "${profile}" in js
    assert "${olineSec}" in js
    # Schedule accordion is a clean single header row (the always-visible
    # Next/Latest preview line and the Current week shortcut were removed;
    # every game stays in the collapsible body) and remains collapsed.
    assert "_pmBuildScheduleHTML" in js
    assert "Schedule &amp; Results" in js
    assert "pm-schedule-preview" not in js
    assert "pm-current-week" not in js
    assert "pm-team-schedule" in js
    assert "pm-team-sched-toggle" in js
    assert "pm-team-sched-body" in js
    assert "_pmTeamSchedOpen" in js
    assert "pm-schedule-toggle" in js
    assert "pm-boxscore" in js
    assert "/api/player-team-boxscore" in js
    assert "pmPickTeamSeason" in js
    assert "_pmCollapseAllSchedule" in js
    assert "${scheduleSec}" in js
    assert "Box score available once the game begins" in js
    # Semantic hierarchy is identical at every width: situation before context,
    # detail, and finally reference data.
    context_i = js.find('pm-team-header')
    role_i = js.find("Depth Chart / Competition")
    sched_i = js.find("${scheduleSec}")
    env_i = js.find("Offensive Environment")
    line_i = js.find("${olineSec}", env_i)
    depth_i = js.find("Full Roster / Reference")
    assert 0 < context_i < role_i < env_i < line_i < sched_i < depth_i
    assert 'aria-controls="pmTeamRosterBody"' in js
    assert 'id="pmTeamRosterBody"' in js
    assert 'Next:' in js
    assert "PPR PPG" in js
    assert "_pmTeamRequestSeq" in js
    assert "panel.dataset.pmTeamRequest !== requestId" in js
    assert "_pmLoadScheduleGame(panel, item, true)" in js
    assert "panel.onclick = function" in js
    assert "focus_pid: ''" in js
    assert ".pm-player-link[data-pid][role=\"button\"]" in js
    assert "target.closest('[data-pid][role=\"button\"]')" not in js


def test_player_modal_team_tab_css():
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    for cls in (
        ".pm-team-header", ".pm-crest", ".pm-hero-stat", ".pm-team-depth",
        ".player-badge-inj-q", ".pm-team-adv-toggle", ".pm-team-usage",
        ".pm-team-season-pills", ".pm-team-season-pill",
        ".pm-tp-primary", ".pm-tp-for", ".pm-oline-link",
        ".pm-team-schedule", ".pm-schedule-row", ".pm-schedule-toggle",
        ".pm-boxscore", ".pm-boxscore-table", ".pm-boxscore-focus",
        ".pm-boxscore-team-pill", ".pm-team-sched-toggle", ".pm-team-sched-body",
    ):
        assert cls in css, cls

    # Schedule section reuses Team-tab section chrome (padding + top border).
    assert ".pm-team-sec { padding: 14px 18px; border-top: 1px solid var(--border); }" in css
    assert "font-variant-numeric: tabular-nums" in css
    assert "prefers-reduced-motion" in css


def test_player_modal_team_tab_rework_2026_12_18():
    """The approved rework mock, built into production (Kaedon,
    2026-12-18): navy hero with a filled right side, paired stretch
    rows, rank bars, and team-color share bars. Same data throughout."""
    js = (ROOT / "static" / "player_modal.js").read_text(encoding="utf-8")
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")

    # Hero: watermark + right block (season pills and the NFL Teams page
    # link live there, not in the left text cluster / a link row below).
    assert "pm-team-wm" in js and ".pm-team-wm" in css
    assert "pm-team-headright" in js and ".pm-team-headright" in css
    assert "${seasonPills}${teamsPageLink}" in js
    assert "pm-teams-page-linkrow" not in js
    assert "background: var(--hero-surface);" in css
    assert "border-bottom: 1px solid var(--hero-border);" in css

    # Room shows the top 4 up front (focus player takes the 4th slot
    # when he sits deeper); the rest stay behind Show all.
    assert "[0, 1, 2, _roomFocusIdx]" in js
    assert "[0, 1, 2, 3]" in js

    # Second paired row: Week by Week (last 3) beside His Top Targets
    # (QB), the situational card (RB), or the target share card (WR/TE);
    # Also competing is its own full-width card below for RB/WR/TE.
    assert "pm-team-pair2" in js and "pm-pair-wbw" in js
    assert "His Top Targets" in js and "pm-pair-toptargets" in js
    assert "pm-pair-share" in js and "pm-pair-competing" in js
    assert "_ttRows.slice(0, 4)" in js or "_ttTop" in js

    # Share bars (target share + RB situational) use the team's own
    # colors from BR_TEAM_COLORS; the old blue family / position colors
    # and any "Shown in <team> colors" note are gone.
    assert "_pmTeamPalette" in js and "BR_TEAM_COLORS" in js
    assert "color-mix(in srgb, ${primary} 65%, ${secondary})" in js
    assert "color-mix(in srgb, ${primary} 45%, #ffffff)" in js
    assert "'#3b82f6', '#7aa5e8'" not in js
    assert "restrained blue family" not in js
    assert "_pmTeamUsageBars(data, focusName, team)" in js
    assert "background:${s.color}" not in js
    assert "Shown in" not in js

    # Offense profile / O-line rows are rank bars now, one shared row
    # template; the dot track and its axis header are gone.
    assert "pm-rb-track" in js and "pm-rb-fill" in js
    assert ".pm-rb-track {" in css and ".pm-rb-fill {" in css
    assert "pm-tp-dot" not in js and "_pmTeamProfileAxis" not in js
    assert "((total - rank) / Math.max(1, total - 1)) * 100" in js

    # Paired rows stretch; usage summaries are one divided two-cell row.
    pair_rule = css[css.find(".pm-team-pair { display: grid;"):]
    pair_rule = pair_rule[:pair_rule.find("}")]
    assert "align-items: stretch" in pair_rule
    assert "pm-usage-summaries" in js and ".pm-usage-sumcell" in css


@pytest.fixture
def flask_client():
    try:
        from app import app as flask_app
    except Exception as exc:
        pytest.skip(f"app not importable ({type(exc).__name__})")
    flask_app.config.update(TESTING=True)
    with flask_app.test_client() as client:
        yield client


def _mock_sleeper_players():
    return {
        "4046": {
            "full_name": "Patrick Mahomes",
            "team": "KC",
            "position": "QB",
            "depth_chart_order": 1,
            "injury_status": "",
        },
        "9991": {
            "full_name": "Backup QB",
            "team": "KC",
            "position": "QB",
            "depth_chart_order": 2,
            "injury_status": "Questionable",
        },
        "8881": {
            "full_name": "Isiah Pacheco",
            "team": "KC",
            "position": "RB",
            "depth_chart_order": 1,
            "injury_status": "IR",
        },
        "7771": {
            "full_name": "Rashee Rice",
            "team": "KC",
            "position": "WR",
            "depth_chart_order": 1,
            "depth_chart_position": "LWR",
            "injury_status": "",
        },
    }


def test_api_player_team_known_qb(flask_client, monkeypatch):
    monkeypatch.setattr("app.get_players_global", lambda: _mock_sleeper_players())
    monkeypatch.setattr("app._get_pfr_snap_counts_cached", lambda season: {})
    monkeypatch.setattr(
        "utils.player_team_schedule.build_team_schedule",
        lambda *a, **k: [
            {
                "week": 1, "week_label": "Week 1", "date": "20250905",
                "date_label": "Sep 5", "opponent": "LAC", "opponent_name": "Chargers",
                "opponent_logo": "", "is_home": False, "ha": "@", "status": "final",
                "result": "W", "team_pts": 27, "opp_pts": 21, "kickoff": "",
                "quarter": "", "clock": "", "game_id": "20250905_KC@LAC",
                "season": 2025, "season_type": "reg", "is_postseason": False,
                "bye": False, "expandable": True,
            },
            {
                "week": 10, "week_label": "Week 10", "bye": True, "expandable": False,
                "opponent": "BYE", "status": "bye", "season": 2025, "season_type": "reg",
                "is_postseason": False, "game_id": "",
            },
        ],
    )
    # Bust payload cache between monkeypatched runs.
    from app import _TEAM_PAYLOAD_CACHE, _TEAM_OFFENSE_RANKS_CACHE
    _TEAM_PAYLOAD_CACHE.clear()
    _TEAM_OFFENSE_RANKS_CACHE.clear()

    resp = flask_client.get("/api/player-team/4046?season=2025")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["available"] is True
    assert data["team"] == "KC"
    assert data["position"] == "QB"
    assert data["player_id"] == "4046"
    assert data["data_mode"] == "actual"
    assert data["scoring_label"] == "PPR PPG"
    assert data["roster_timeframe"]["label"] == "Current roster"
    assert data["usage_timeframe"]["mode"] == "actual"
    assert data["stats_season"] == 2025
    assert 2025 in data["available_seasons"]
    assert isinstance(data.get("schedule"), list)
    assert data["schedule"][0]["opponent"] == "LAC"
    assert data["schedule"][0]["result"] == "W"
    assert any(g.get("bye") for g in data["schedule"])

    ranks = data["ranks"]
    for key in ("points", "pass_yds", "pass_att", "rush_yds", "rush_att"):
        assert key in ranks, key
        entry = ranks[key]
        if entry is not None:
            assert set(entry.keys()) == {"rank", "value", "total"}
            assert entry["total"] <= 32

    qb_rows = data["depth_chart"]["QB"]
    focus = [r for r in qb_rows if r.get("is_focus")]
    assert len(focus) == 1
    assert focus[0]["id"] == "4046"

    inj_rows = [r for r in qb_rows if r.get("injury")]
    assert any(r["injury"] for r in inj_rows)

    for row in qb_rows:
        assert row.get("snap_pct_source") in ("usage", "pfr", "derived", None)
        if row["id"] == "4046" and row.get("snap_pct") is not None:
            # The depth chart is built from the season-pinned 2025 usage
            # table, which carries Mahomes' real snap share; the old code
            # labeled him "derived" because the season-less global table
            # missed him in this test environment.
            assert row["snap_pct_source"] == "usage"


def test_api_player_team_projection_season(flask_client, monkeypatch):
    """Seasons without a stats CSV should use Sleeper season projections."""
    monkeypatch.setattr("app.get_players_global", lambda: _mock_sleeper_players())
    monkeypatch.setattr("app._get_pfr_snap_counts_cached", lambda season: {})
    monkeypatch.setattr("app._has_stats_reg_csv", lambda season: False)
    # Simulate the preseason: no completed games, so the table stays in
    # projection mode instead of picking up real regular-season finals.
    monkeypatch.setattr("app._nflverse_team_games_rows", lambda: [])
    monkeypatch.setattr(
        "utils.player_team_schedule.build_team_schedule",
        lambda *a, **k: [],
    )
    monkeypatch.setattr(
        "app._sleeper_season_proj_lines",
        lambda season: {
            "4046": {
                "raw_stats": {
                    "pass_yd": 4200, "pass_att": 580, "pass_td": 32,
                    "rush_yd": 350, "rush_att": 60, "rush_td": 2,
                },
                "pts_ppr": 360,
            },
            "9991": {
                "raw_stats": {
                    "pass_yd": 200, "pass_att": 40, "pass_td": 1,
                    "rush_yd": 20, "rush_att": 5, "rush_td": 0,
                },
                "pts_ppr": 20,
            },
            "8881": {
                "raw_stats": {"rush_yd": 900, "rush_att": 220, "rush_td": 8},
                "pts_ppr": 180,
            },
            "7771": {
                "raw_stats": {"rec_yd": 1100, "rec": 90, "rec_td": 9, "rush_yd": 40, "rush_att": 8},
                "pts_ppr": 220,
            },
        },
    )
    monkeypatch.setattr(
        "app._list_team_tab_seasons",
        lambda current: [int(current), int(current) - 1],
    )
    # Preseason: no 2026 usage exists yet, so the season accessor serves
    # the prior season's table and reports 2025 as the season actually
    # used; usage_timeframe must label THAT season, not the PFR snap one.
    monkeypatch.setattr(
        "app.get_usage_table_for_season", lambda season: ({}, 2025)
    )
    from app import _TEAM_PAYLOAD_CACHE, _TEAM_OFFENSE_RANKS_CACHE
    _TEAM_PAYLOAD_CACHE.clear()
    _TEAM_OFFENSE_RANKS_CACHE.clear()

    resp = flask_client.get("/api/player-team/4046?season=2026")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["available"] is True
    assert data["data_mode"] == "projection"
    assert data["offense_timeframe"]["mode"] == "projection"
    assert data["usage_timeframe"]["season"] == 2025
    assert data["usage_timeframe"]["is_prior_season"] is True
    assert data["stats_season"] == 2026
    assert data["season"] == 2026
    assert data["available_seasons"] == [2026, 2025]
    assert data["ranks"]["pass_yds"] is not None
    # Per-game now: mocked 4200 + 200 team pass yards / 17.
    assert data["ranks"]["pass_yds"]["value"] >= 4400 / 17
    assert data["ranks_more"]["pass_rate"] is not None
    assert data.get("schedule") == []


def test_api_player_team_usage_label_follows_table_actually_used(
    flask_client, monkeypatch
):
    """usage_timeframe.season is the season of the table the accessor
    served, even when that is neither the requested season nor the PFR
    snap season (the old label came from the snap CSV and could name a
    season whose data was never shown)."""
    monkeypatch.setattr("app.get_players_global", lambda: _mock_sleeper_players())
    monkeypatch.setattr("app._get_pfr_snap_counts_cached", lambda season: {})
    monkeypatch.setattr(
        "utils.player_team_schedule.build_team_schedule", lambda *a, **k: []
    )
    seen = {}

    def fake_accessor(season):
        seen["requested"] = season
        return {}, 2024  # fallback: only a 2024 table could be served

    monkeypatch.setattr("app.get_usage_table_for_season", fake_accessor)
    from app import _TEAM_PAYLOAD_CACHE, _TEAM_OFFENSE_RANKS_CACHE
    _TEAM_PAYLOAD_CACHE.clear()
    _TEAM_OFFENSE_RANKS_CACHE.clear()

    resp = flask_client.get("/api/player-team/4046?season=2025")
    assert resp.status_code == 200
    data = resp.get_json()
    assert seen["requested"] == 2025
    assert data["usage_timeframe"]["season"] == 2024
    assert data["usage_timeframe"]["is_prior_season"] is True


def test_api_player_team_wsh_was_not_double_counted(flask_client, monkeypatch):
    monkeypatch.setattr("app.get_players_global", lambda: {})
    monkeypatch.setattr("app._get_pfr_snap_counts_cached", lambda season: {})

    from app import _compute_team_offense_ranks

    payload = _compute_team_offense_ranks(2025)
    ranks = payload["ranks"]["points"]
    assert ranks
    assert "WSH" not in ranks
    totals = {v["total"] for v in ranks.values()}
    assert max(totals) <= 32
    assert payload["data_mode"] == "actual"

def test_api_player_team_unavailable_without_team(flask_client, monkeypatch):
    monkeypatch.setattr(
        "app.get_players_index_global",
        lambda: {"99999": {"name": "Free Agent", "pos": "WR", "team": ""}},
    )
    resp = flask_client.get("/api/player-team/99999?season=2025")
    assert resp.status_code == 200
    assert resp.get_json()["available"] is False


def test_api_player_team_hidden_position_def(flask_client, monkeypatch):
    monkeypatch.setattr(
        "app.get_players_index_global",
        lambda: {"88888": {"name": "Chiefs DST", "pos": "DEF", "team": "KC"}},
    )
    resp = flask_client.get("/api/player-team/88888?season=2025")
    assert resp.status_code == 200
    assert resp.get_json()["available"] is False


def test_api_player_team_uses_historical_team(flask_client, monkeypatch):
    monkeypatch.setattr("app.get_players_global", lambda: _mock_sleeper_players())
    monkeypatch.setattr("app._get_pfr_snap_counts_cached", lambda season: {})
    monkeypatch.setattr(
        "app.get_players_index_global",
        lambda: {"4046": {"name": "Patrick Mahomes", "pos": "QB", "team": "KC"}},
    )
    monkeypatch.setattr(
        "utils.player_team_schedule.resolve_team_for_season",
        lambda pid, season, fallback="": "BUF",
    )
    seen = {}

    def _fake_sched(team, season, **kwargs):
        seen["team"] = team
        return []

    monkeypatch.setattr("utils.player_team_schedule.build_team_schedule", _fake_sched)
    from app import _TEAM_PAYLOAD_CACHE
    _TEAM_PAYLOAD_CACHE.clear()

    resp = flask_client.get("/api/player-team/4046?season=2024")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["team"] == "BUF"
    assert seen.get("team") == "BUF"


def test_api_player_team_boxscore_future_and_final(flask_client, monkeypatch):
    from app import _RZ_BOX_CACHE
    _RZ_BOX_CACHE.clear()

    def _fake_fetch(gid):
        if "FUTURE" in gid:
            return {}
        return {
            "home": "KC",
            "away": "BAL",
            "homePts": "27",
            "awayPts": "20",
            "gameStatusCode": "2",
            "gameStatus": "Final",
            "playerStats": {
                "1": {
                    "longName": "Patrick Mahomes",
                    "teamAbv": "KC",
                    "Passing": {
                        "passCompletions": "0",
                        "passAttempts": "1",
                        "passYds": "0",
                        "passTD": "0",
                        "int": "0",
                    },
                    "Rushing": {"carries": "0", "rushYds": "0", "rushTD": "0"},
                },
                "2": {
                    "longName": "Rashee Rice",
                    "teamAbv": "KC",
                    "Receiving": {
                        "targets": "2",
                        "receptions": "1",
                        "recYds": "12",
                        "recTD": "1",
                    },
                    # Cross-position production: WR throw.
                    "Passing": {
                        "passCompletions": "1",
                        "passAttempts": "1",
                        "passYds": "5",
                        "passTD": "1",
                        "int": "0",
                    },
                },
            },
        }

    monkeypatch.setattr("app._scorezone_boxscore", _fake_fetch)
    monkeypatch.setattr(
        "app.get_players_index_global",
        lambda: {
            "4046": {"name": "Patrick Mahomes", "team": "KC", "pos": "QB", "tankId": "1"},
            "7771": {"name": "Rashee Rice", "team": "KC", "pos": "WR", "tankId": "2"},
        },
    )

    future = flask_client.get(
        "/api/player-team-boxscore?game_id=20990101_FUTURE@KC&team=KC&focus_pid=4046"
    )
    assert future.status_code == 200
    fdata = future.get_json()
    assert fdata["started"] is False
    assert "Box score available once the game begins" in fdata["message"]

    final = flask_client.get(
        "/api/player-team-boxscore?game_id=20240905_BAL@KC&team=KC&focus_pid=4046"
    )
    assert final.status_code == 200
    data = final.get_json()
    assert data["started"] is True
    assert data["status"] == "final"
    assert data["home"]["pts"] == 27
    kc = data["teams"]["KC"]
    qb = next(g for g in kc["groups"] if g["pos"] == "QB")
    focus = qb["players"][0]
    assert focus["is_focus"] is True
    # Recorded zero stays 0 (not en-dash) once the Passing block exists.
    assert focus["cells"]["pass_yds"] == 0
    assert focus["cells"]["cmp_att"] == "0/1"
    wr = next(g for g in kc["groups"] if g["pos"] == "WR")
    rice = wr["players"][0]
    assert "pass_td" in rice["cells"]
    assert rice["cells"]["pass_td"] == 1
