"""ROS defenses and kickers (Kaedon, 2026-12-22).

The public ROS link gets shared in posts that tell readers to claim a
Week 17 defense, so DEF and K need real ROS pages of their own: ranked
positionally by the same forward-projection PPG as the skill boards,
kept out of the Overall VOR board, with no trade-value link (that page
404s for them) and no Sched column (matchup ratings carry no DEF/K
line). The header keeps its original single settings bar (a labeled-
groups redesign was shown and sent back the same day), and the
How to use section spans the full table width instead of its old
860px cap.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


# ── Compute gate ─────────────────────────────────────────────────────────

def _compute(position, **over):
    from utils.ros_rankings import compute_player_ros

    base = dict(
        played_games=15, season_ppg=8.0, last4_ppg=8.5, last4_games=4,
        touches_per_game=None, targets_per_game=None,
        pass_attempts_per_game=None, is_team_top=False, season_out=False,
        windows={"all": [9.0, 10.0], "stretch": [],
                 "playoffs": [9.0, 10.0]},
        sched_rank=None)
    base.update(over)
    return compute_player_ros(position, **base)


def test_def_and_k_are_ros_eligible_on_projection_alone():
    for pos in ("DEF", "K"):
        out = _compute(pos)
        assert out is not None
        assert out["ros_ppg"] == pytest.approx(9.5)
        assert out["ros_games"] == 2


def test_kicker_under_the_played_floor_stays_off():
    # A backup / just-signed kicker with two played games is not a
    # claim target; the shared 3-game floor keeps him off the board.
    assert _compute("K", played_games=2) is None
    assert _compute("DEF", played_games=2) is None


def test_def_k_season_out_still_excluded():
    assert _compute("K", season_out=True) is None
    assert _compute("DEF", season_out=True) is None


# ── End-to-end build: DEF/K flow through _build_ros_map ─────────────────

def _fixture_build(tmp_path, monkeypatch, *, index, rows_by_year, proj=9.0,
                   extra_proj_pids=()):
    """The shaped-stat-file build pattern from test_ros_rankings.py."""
    import json as _json

    from data_building import start_score_bundle as ssb
    from utils import ros_rankings as rr

    season = 2026
    cache = tmp_path / "sleeper_stats"
    cache.mkdir(exist_ok=True)
    files = []
    for yr, weeks in rows_by_year.items():
        for w, rows in weeks.items():
            p = cache / f"sleeper_stats_s{yr}_w{w}.json"
            p.write_text(_json.dumps(rows))
            if yr == season:
                files.append(str(p))
    monkeypatch.setattr("utils.utils.load_players_index", lambda: index)
    monkeypatch.setattr("utils.utils.load_week_schedule", lambda s, w: [])
    monkeypatch.setattr(ssb, "_stat_files", lambda s: files)
    ssb._DERIVE_CACHE.clear()
    monkeypatch.setattr("utils.data_cache.CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        "utils.data_cache._read_week_projection_file",
        lambda s, w: {pid: {} for pid in list(index) + list(extra_proj_pids)})
    monkeypatch.setattr(
        "utils.projections.weekly_projection_points",
        lambda week_map, p, scoring, pos: proj if str(p) in week_map else None)
    monkeypatch.setattr(rr, "live_injury_status_map", lambda: {})
    monkeypatch.setattr(rr, "live_injury_notes_map", lambda: {})
    payload = rr._build_ros_map(season, 11, "November 20, 2026")
    ssb._DERIVE_CACHE.clear()
    assert payload is not None
    return payload


def _def_line():
    # A team defense's played week: defensive snaps + counting stats,
    # points stamped as pts_ppr like the feed.
    return {"gp": 1, "gms_active": 1, "def_snp": 62, "sack": 3.0,
            "int": 1.0, "pts_allow": 17.0, "yds_allow": 300.0,
            "pts_ppr": 9.0, "position": "DEF"}


def _k_line():
    return {"gp": 1, "gms_active": 1, "fgm": 2.0, "fga": 2.0,
            "xpm": 3.0, "xpa": 3.0, "pts_ppr": 9.0, "position": "K"}


def test_identity_index_normalizes_pk_and_synthesizes_def(monkeypatch):
    # The stored index's two gaps, exactly as production carries them:
    # kickers stored as "PK", defenses absent entirely (Sleeper's
    # players payload has no DEF records).
    from utils.ros_rankings import ros_identity_index

    stored = {"pk1": {"name": "Kicker One", "team": "DEN", "pos": "PK"},
              "rb1": {"name": "Back One", "team": "DET", "pos": "RB"}}
    monkeypatch.setattr("utils.utils.load_players_index", lambda: stored)
    monkeypatch.setattr("utils.data_cache.load_teams_index",
                        lambda: {"DEN": {}, "BUF": {}})
    idx = ros_identity_index()
    assert idx["pk1"]["pos"] == "K"
    assert stored["pk1"]["pos"] == "PK"  # the stored index is not mutated
    assert idx["DEN"] == {"name": "Denver Broncos", "team": "DEN",
                          "pos": "DEF"}
    assert idx["BUF"]["name"] == "Buffalo Bills"
    assert idx["rb1"]["pos"] == "RB"


def test_build_reads_pk_kickers_and_indexless_defenses(tmp_path, monkeypatch):
    # Production shapes: the kicker's index entry says "PK" and the
    # defense has no index entry at all; only its stat rows, its
    # projections and the teams index know it exists.
    weeks = {w: {"DEN": _def_line(), "pk1": _k_line()}
             for w in range(1, 11)}
    index = {"pk1": {"pos": "PK", "team": "DEN", "name": "Kicker One"}}
    monkeypatch.setattr("utils.data_cache.load_teams_index",
                        lambda: {"DEN": {}})
    payload = _fixture_build(tmp_path, monkeypatch, index=index,
                             rows_by_year={2026: weeks},
                             extra_proj_pids=("DEN",))
    players = payload["players"]
    assert "pk1" in players
    assert "DEN" in players
    assert players["DEN"]["ros_pos_rank"] == 1


def test_build_ros_map_includes_def_and_k(tmp_path, monkeypatch):
    weeks = {w: {"DEN": _def_line(), "kden": _k_line()}
             for w in range(1, 11)}
    index = {"DEN": {"pos": "DEF", "team": "DEN"},
             "kden": {"pos": "K", "team": "DEN"}}
    payload = _fixture_build(tmp_path, monkeypatch, index=index,
                             rows_by_year={2026: weeks})
    players = payload["players"]
    assert "DEN" in players and "kden" in players
    assert players["DEN"]["ros_pos_rank"] == 1
    assert players["kden"]["ros_pos_rank"] == 1
    assert players["DEN"]["ros_ppg"] == pytest.approx(9.0)


# ── Public page body ─────────────────────────────────────────────────────

def _payload_and_table():
    players = {
        "rb1": {"ros_ppg": 20.0, "ros_total": 40.0, "ros_games": 2,
                "ros_sched_rank": 4, "ros_pos_rank": 1},
        "DEN": {"ros_ppg": 9.0, "ros_total": 18.0, "ros_games": 2,
                "ros_pos_rank": 1},
        "k1": {"ros_ppg": 8.0, "ros_total": 16.0, "ros_games": 2,
               "ros_pos_rank": 1},
    }
    table = [
        {"id": "rb1", "name": "Back One", "team": "DET", "position": "RB"},
        {"id": "DEN", "name": "Denver Broncos", "team": "DEN",
         "position": "DEF"},
        {"id": "k1", "name": "Kicker One", "team": "DEN", "position": "K"},
    ]
    return ({"players": players,
             "window": {"start_week": 16, "end_week": 17},
             "updated": "December 22, 2026"}, table)


def test_def_page_renders_defenses_without_sched_or_dead_link():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _payload_and_table()
    body = build_ros_rankings_body(payload, table, position="DEF")
    assert '<h1 class="rnk-title">ROS DEF Rankings 2026</h1>' in body
    assert "Denver Broncos" in body
    assert "ROS DEF rankings" in body  # explainer heading
    # No Sched column anywhere on the page (header or cells).
    assert "rnk-col-sched" not in body
    assert ">Sched</th>" not in body
    # No trade-value link: that page 404s for defenses.
    assert "/player/denver-broncos/trade-value" not in body
    assert "Back One" not in body and "Kicker One" not in body


def test_k_page_renders_kickers_without_sched_or_dead_link():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _payload_and_table()
    body = build_ros_rankings_body(payload, table, position="K")
    assert '<h1 class="rnk-title">ROS K Rankings 2026</h1>' in body
    assert "Kicker One" in body
    assert "rnk-col-sched" not in body
    assert "/player/kicker-one/trade-value" not in body


def test_overall_board_excludes_def_k_but_nav_links_them():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _payload_and_table()
    body = build_ros_rankings_body(payload, table)
    assert "Back One" in body
    assert "Denver Broncos" not in body
    assert "Kicker One" not in body
    assert 'href="/rankings/rest-of-season-def"' in body
    assert 'href="/rankings/rest-of-season-k"' in body
    # The skill board keeps its Sched column.
    assert "rnk-col-sched" in body


def test_settings_row_keeps_its_original_single_bar_markup():
    # Kaedon (2026-12-22) saw the labeled-groups redesign and sent it
    # back: the header goes back to how it was, one settings bar with
    # the Format / Teams labels inside it.
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _payload_and_table()
    body = build_ros_rankings_body(payload, table)
    assert ('<div class="rnk-pos-nav rnk-settings-nav" '
            'aria-label="League settings">'
            '<span class="rnk-settings-label">Format</span>') in body
    assert '<span class="rnk-settings-label">Teams</span>' in body
    assert "rnk-settings-group" not in body
    assert "rnk-settings-shell" not in body


def test_how_rankings_work_card_fits_the_table_width():
    # Kaedon (2026-12-22): the "How ROS rankings work" explainer card
    # was capped at 78ch while the table spans the full page column;
    # the cap is out of .rnk-analysis in both sheets.
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for sheet in ("dashboard.css", "seo_lite.css"):
        css = open(os.path.join(root, "static", sheet),
                   encoding="utf-8").read()
        seg = css[css.index(".rnk-analysis {"):]
        seg = seg[:seg.index("}")]
        assert "max-width" not in seg, sheet


def test_how_to_use_section_fits_the_table_width():
    # Kaedon (2026-12-22): the How to use section was capped at 860px
    # and centered under a wider table; it now spans the same width
    # as the table (the full .rnk-page column).
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _payload_and_table()
    body = build_ros_rankings_body(payload, table)
    assert ('<div class="static-section" style="margin:28px 0 0;'
            'text-align:left;">\n    <h2 class="static-section-title">'
            'How to use these ROS rankings</h2>') in body


# ── Routes ───────────────────────────────────────────────────────────────

def _stub_ros_route(monkeypatch):
    import app as app_mod

    payload, table = _payload_and_table()
    monkeypatch.setattr(
        "utils.ros_rankings.load_ros_map", lambda season=None: payload)
    monkeypatch.setattr(
        app_mod, "get_model_value_table_cached", lambda: table)
    monkeypatch.setattr(app_mod, "get_nfl_state", lambda: {"season": 2026})


def test_def_and_k_routes_render(offline_client, monkeypatch):
    _stub_ros_route(monkeypatch)

    r = offline_client.get("/rankings/rest-of-season-def")
    assert r.status_code == 200
    assert "Denver Broncos" in r.get_data(as_text=True)

    r = offline_client.get("/rankings/rest-of-season-k")
    assert r.status_code == 200
    assert "Kicker One" in r.get_data(as_text=True)
