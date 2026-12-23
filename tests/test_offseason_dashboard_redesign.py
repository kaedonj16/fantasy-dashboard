"""Offseason dashboard redesign (Dec 23): viewer-first hero, calendar
timeline, league-type draft prep, no add/claim affordances, the
right-rail Roster sidebar replaced by Roster Shape / Draft Capital /
Value Trend, and Trade Matches.

The fixture league is a 4-team dynasty league with hand-computed
values so every number the cards render can be asserted exactly:

  Alpha (viewer, rid 1): QB 5000, RB 1500, WR 7000, TE 2000 = 15,500
  Bravo (rid 2):         QB 4000, RB 5000, WR 2000, TE 1000 = 12,000
  Charlie (rid 3):       QB 3000, RB 2500, WR 6000, TE  500 = 12,000
  Delta (rid 4):         QB 2000, RB  500, WR 1500, TE 4000 =  8,000

Viewer picks: 2027 1.02 (slot-resolved, 2,700) + a 2027 2nd
(round average 825) = 3,525 pick value -> snapshot total 19,025.
Charlie holds a 2027 3rd (round average 300) -> total 12,300.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")

PLAYERS = {
    # pid: (roster_id, pos, name, value)
    "q1": (1, "QB", "Alpha QB", 5000), "r1": (1, "RB", "Alpha Back", 1000),
    "r2": (1, "RB", "Alpha Back Two", 500),
    "w1": (1, "WR", "Alpha Wideout", 4000), "w2": (1, "WR", "Alpha Wideout Two", 3000),
    "t1": (1, "TE", "Alpha Tight End", 2000),
    "q2": (2, "QB", "Bravo QB", 4000), "r3": (2, "RB", "Bravo Back", 3000),
    "r4": (2, "RB", "Bravo Back Two", 2000), "w3": (2, "WR", "Bravo Wideout", 2000),
    "t2": (2, "TE", "Bravo Tight End", 1000),
    "q3": (3, "QB", "Charlie QB", 3000), "r5": (3, "RB", "Charlie Back", 2500),
    "w4": (3, "WR", "Charlie Wideout", 5000), "w5": (3, "WR", "Charlie Wideout Two", 1000),
    "t3": (3, "TE", "Charlie Tight End", 500),
    "q4": (4, "QB", "Delta QB", 2000), "r6": (4, "RB", "Delta Back", 500),
    "w6": (4, "WR", "Delta Wideout", 1500), "t4": (4, "TE", "Delta Tight End", 3000),
    "t5": (4, "TE", "Delta Tight End Two", 1000),
}

PICK_TABLE = {
    "2027_1_01": 3000, "2027_1_02": 2700, "2027_1_03": 2400, "2027_1_04": 2100,
    "2027_2_01": 900, "2027_2_02": 850, "2027_2_03": 800, "2027_2_04": 750,
    "2027_3_01": 320, "2027_3_02": 280,
}

WEEK1_TS = int(datetime(2027, 9, 10, 20, 20, tzinfo=ET).timestamp() * 1000)


def _ctx(viewer=None, latest_draft=None):
    rosters = []
    for rid in (1, 2, 3, 4):
        rosters.append({
            "roster_id": rid,
            "players": [pid for pid, p in PLAYERS.items() if p[0] == rid],
        })
    return {
        "league": {"name": "Test League", "settings": {}},
        "platform": "sleeper", "season": 2027, "league_id": "L1",
        "rosters": rosters, "users": [],
        "roster_map": {"1": "Alpha", "2": "Bravo", "3": "Charlie", "4": "Delta"},
        "picks_by_roster": {
            "1": [{"season": 2027, "round": 1, "original_owner": 2},
                  {"season": 2027, "round": 2}],
            "3": [{"season": 2027, "round": 3}],
        },
        "players_index": {
            pid: {"pos": p[1], "name": p[2]} for pid, p in PLAYERS.items()
        },
        "players_map": {}, "teams_index": {},
        "viewer": viewer if viewer is not None else {
            "viewer_roster_id": 1, "viewer_team_name": "Alpha"},
        "df_weekly": None, "team_stats": None,
        "latest_draft": latest_draft,
        "draft_capital_available": True, "scoring_settings": {},
        "offseason_mode": True, "roster_positions": [],
    }


@pytest.fixture()
def env(monkeypatch):
    import app as appmod
    from dashboard_services.pages import offseason_dashboard_page as osp

    table = [{"id": pid, "value": p[3]} for pid, p in PLAYERS.items()]
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda: table)
    monkeypatch.setattr(appmod, "_waiver_value_keys", lambda ctx: ("value", "value"))
    monkeypatch.setattr(appmod, "_league_is_redraft", lambda ctx: False)
    monkeypatch.setattr(appmod, "load_pick_value_table", lambda: dict(PICK_TABLE))
    monkeypatch.setattr(appmod, "te_premium_from_settings", lambda s: None)
    monkeypatch.setattr(appmod, "apply_te_premium", lambda v, pos, tep: v)
    monkeypatch.setattr(appmod, "_render_season_review_card",
                        lambda ctx, rid, dfw, ts: "")
    monkeypatch.setattr(appmod, "_ranking_movement", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "_rank_move_html", lambda m: "")
    monkeypatch.setattr(appmod, "_section_title_link", lambda *a, **k: "Snapshot")
    monkeypatch.setattr(appmod, "_playoff_sim_cached", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "_playoff_tile_from_cache", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "_nfl_regular_season_kickoff_ms",
                        lambda season: WEEK1_TS)
    monkeypatch.setattr(
        appmod, "resolve_exact_pick_slot",
        lambda platform, league_id, season, pick: (
            2 if pick.get("previous_owner_id") == 2 else None))
    monkeypatch.setattr(appmod, "url_for", lambda *a, **k: "/x")

    captured = {}

    def _fake_do_next(ctx, model_value_table, **kw):
        captured["draft_prep_hrefs"] = kw.get("draft_prep_hrefs")
        return "DONEXT"

    monkeypatch.setattr(appmod, "_render_do_next_waiver_card", _fake_do_next)

    import dashboard_services.ai.league_grades as lg
    monkeypatch.setattr(
        lg, "viewer_league_context_grade",
        lambda ctx, rid: {"grade": "A-", "win_window": "Contender"})
    monkeypatch.setattr(osp, "_offseason_nfl_draft_date",
                        lambda year: date(2027, 4, 23))
    monkeypatch.setattr(osp, "_offseason_class_context_line",
                        lambda: "Strong RB class, thin at TE")
    return osp, captured


# ── Hero ────────────────────────────────────────────────────────────

def test_hero_is_viewer_first(env):
    osp, _ = env
    body = osp.build_offseason_dashboard_body(_ctx())
    assert "Alpha" in body
    assert "Your roster value" in body
    assert "19,025" in body
    assert "1st of 4 in the league" in body
    assert "Your draft capital" in body
    assert "2 picks" in body
    assert "Top pick 2027 1.02" in body
    assert "A-" in body and "Contender" in body
    # The league-trivia tiles are gone from the viewer hero.
    assert "Value leader" not in body
    assert "Draft Capital Index" not in body


def test_hero_generic_body_wraps_league_hero(env):
    osp, _ = env
    body = osp.build_offseason_dashboard_body(_ctx(), generic=True)
    assert 'data-dash-section="hero"' in body
    assert "Offseason Hub" in body
    assert "Your roster value" not in body


def test_hero_section_renderer(env):
    osp, _ = env
    out = osp.dashboard_offseason_hero_section_html(_ctx())
    assert "Your roster value" in out
    assert "19,025" in out
    # The countdown script rides INSIDE the section element: the
    # section fill keeps only the fragment's first element, so a
    # script after </section> would be dropped by the swap.
    assert out.index("<script>") < out.rindex("</section>")
    assert osp.dashboard_offseason_hero_section_html(_ctx(viewer={})) == ""
    in_season = _ctx()
    in_season["offseason_mode"] = False
    assert osp.dashboard_offseason_hero_section_html(in_season) == ""


# ── Timeline ────────────────────────────────────────────────────────

def test_timeline_proportions_are_true():
    from dashboard_services.pages import offseason_dashboard_page as osp
    events = osp._offseason_timeline_events(
        today=date(2026, 12, 23), kickoff_date=date(2027, 9, 10),
        nfl_draft_date=date(2027, 4, 23), league_draft_date=date(2027, 5, 6),
        league_draft_label="Rookie draft")
    nodes = {n["key"]: n for n in events["nodes"]}
    span = (date(2027, 9, 10) - date(2027, 1, 1)).days
    assert nodes["nfl_draft"]["pct"] == pytest.approx(
        (date(2027, 4, 23) - date(2027, 1, 1)).days / span * 100, abs=0.01)
    assert nodes["league_draft"]["pct"] == pytest.approx(
        (date(2027, 5, 6) - date(2027, 1, 1)).days / span * 100, abs=0.01)
    assert nodes["kickoff"]["pct"] == 100.0
    # The Draft-to-Kickoff gap is much larger than the FA-to-Draft
    # style gap: node order and spacing reflect the real dates.
    assert (nodes["nfl_draft"]["pct"] < nodes["league_draft"]["pct"]
            < nodes["kickoff"]["pct"])


def test_timeline_date_not_set_league_draft():
    from dashboard_services.pages import offseason_dashboard_page as osp
    events = osp._offseason_timeline_events(
        today=date(2026, 12, 23), kickoff_date=date(2027, 9, 10),
        nfl_draft_date=date(2027, 4, 23), league_draft_date=None,
        league_draft_label="Rookie draft")
    nodes = {n["key"]: n for n in events["nodes"]}
    assert nodes["league_draft"]["kind"] == "unset"
    assert nodes["league_draft"]["date"] is None


def test_timeline_renders_in_body(env):
    osp, _ = env
    body = osp.build_offseason_dashboard_body(_ctx())
    assert "Offseason Calendar" in body
    assert "NFL Draft" in body
    assert "Apr 23" in body
    assert "Week 1 kickoff" in body
    # No league draft scheduled in this ctx: dashed, honestly labeled.
    assert "date not set" in body
    assert "is-unset" in body


def test_timeline_with_scheduled_league_draft(env):
    osp, _ = env
    draft_ts = int(datetime(2027, 5, 6, 19, 0, tzinfo=ET).timestamp() * 1000)
    ctx = _ctx(latest_draft={"start_time": draft_ts, "status": "pre_draft"})
    body = osp.build_offseason_dashboard_body(ctx)
    assert "Rookie draft" in body
    assert "May 06" in body
    assert "date not set" not in body


# ── Next steps: draft prep by league type, no claim CTA ─────────────

def test_draft_prep_dynasty_gets_rookie_pair(env):
    osp, captured = env
    osp.build_offseason_dashboard_body(_ctx())
    labels = [label for label, _ in captured["draft_prep_hrefs"]]
    assert labels == ["Rookie Prospects", "Draft Room"]


def test_draft_prep_redraft_gets_full_draft_pair(env, monkeypatch):
    osp, captured = env
    import app as appmod
    monkeypatch.setattr(appmod, "_league_is_redraft", lambda ctx: True)
    osp.build_offseason_dashboard_body(_ctx())
    labels = [label for label, _ in captured["draft_prep_hrefs"]]
    assert labels == ["Draft Room", "Cheat Sheet"]


def test_do_next_card_has_no_claim_cta(monkeypatch):
    import app as appmod
    import utils.league_payload as lp
    monkeypatch.setattr(lp, "startup_draft_pending", lambda *a, **k: False)
    monkeypatch.setattr(
        appmod, "_build_waiver_targets_rows",
        lambda ctx, table, limit=10: ('<div class="os-waiver-row">x</div>', False))
    card = appmod._render_do_next_waiver_card(
        _ctx(), [], platform="sleeper", season=2027, league_id="L1",
        draft_prep_hrefs=[("Rookie Prospects", "/prospects"),
                          ("Draft Room", "/draft")])
    assert card
    assert "Claim players" not in card
    assert "os-action-cta" not in card
    # Draft prep renders as the two side-by-side buttons.
    assert card.count('class="os-do-next-draft-link"') == 2
    assert "Rookie Prospects" in card and "Draft Room" in card


# ── Roster sidebar removal ──────────────────────────────────────────

def test_roster_sidebar_gone_from_offseason(env):
    osp, _ = env
    src = (ROOT / "dashboard_services" / "pages"
           / "offseason_dashboard_page.py").read_text(encoding="utf-8")
    assert "render_dashboard_teams_sidebar" not in src
    body = osp.build_offseason_dashboard_body(_ctx())
    assert "os-sidebar-shell" not in body
    # The right rail now carries the viewer's own cards under a
    # "My Team" jump label (the panel id is unchanged).
    assert 'id="os-jump-teams"' in body
    assert "My Team" in body


# ── Roster Shape ────────────────────────────────────────────────────

def test_roster_shape_math():
    from dashboard_services.pages import offseason_dashboard_page as osp
    pos_values = {
        "1": {"QB": 5000, "RB": 1500, "WR": 7000, "TE": 2000},
        "2": {"QB": 4000, "RB": 5000, "WR": 2000, "TE": 1000},
        "3": {"QB": 3000, "RB": 2500, "WR": 6000, "TE": 500},
        "4": {"QB": 2000, "RB": 500, "WR": 1500, "TE": 4000},
    }
    rows = {r["pos"]: r for r in osp._offseason_roster_shape_rows(pos_values, 1)}
    assert rows["QB"]["rank"] == 1
    assert rows["RB"]["rank"] == 3
    assert rows["RB"]["median"] == 2000
    assert rows["RB"]["weakest"] is True
    assert rows["WR"]["weakest"] is False


def test_roster_shape_card(env):
    osp, _ = env
    out = osp.dashboard_offseason_shape_section_html(_ctx())
    assert "Roster Shape" in out
    assert "Thin behind Alpha Back" in out
    assert "3rd of 4" in out
    assert osp.dashboard_offseason_shape_section_html(_ctx(viewer={})) == ""


# ── Draft Capital ───────────────────────────────────────────────────

def test_pick_rows_resolve_and_sum(env):
    osp, _ = env
    prep = osp._offseason_prep(_ctx())
    rows = osp._offseason_viewer_pick_rows(_ctx(), prep, 1)
    assert [r["label"] for r in rows] == ["2027 1.02", "2027 2nd (Mid)"]
    assert rows[0]["value"] == 2700
    assert rows[1]["value"] == pytest.approx(825)
    assert sum(r["value"] for r in rows) == pytest.approx(3525)


def test_draft_capital_card(env):
    osp, _ = env
    out = osp.dashboard_offseason_capital_section_html(_ctx())
    assert "Draft Capital" in out
    assert "2027 1.02" in out
    assert "2,700" in out
    assert "Strong RB class, thin at TE" in out
    assert "3,525" in out  # total pick value


def test_class_context_line_derivation(monkeypatch):
    """The class line comes from real prospect grades: a class whose
    RB top-12 mean beats the prior classes by >= 2 reads strong."""
    from dashboard_services.pages import offseason_dashboard_page as osp
    import dashboard_services.db as dbmod
    import data_building.rookie_pipeline.pipeline as pipeline
    from contextlib import contextmanager

    def _rows(year, pos, grades):
        return [{"yr": year, "pos": pos, "grade": g} for g in grades]

    data = []
    for yr in (2024, 2025, 2026):
        data += _rows(yr, "RB", [80.0] * 12)
        data += _rows(yr, "TE", [80.0] * 12)
    data += _rows(2027, "RB", [86.0] * 12)   # +6 vs baseline: strong
    data += _rows(2027, "TE", [75.0] * 12)   # -5 vs baseline: thin

    class _Conn:
        def execute(self, *a, **k):
            class _Res:
                def fetchall(self):
                    return data
            return _Res()

    @contextmanager
    def _fake_conn():
        yield _Conn()

    monkeypatch.setattr(dbmod, "get_conn", _fake_conn)
    monkeypatch.setattr(pipeline, "get_active_rookie_class", lambda: 2027)
    assert osp._offseason_class_context_line() == "Strong RB class, thin at TE"

    # A flat class supports no read at all.
    data[:] = [r for r in data if r["yr"] != 2027]
    data += _rows(2027, "RB", [80.5] * 12)
    data += _rows(2027, "TE", [79.5] * 12)
    assert osp._offseason_class_context_line() == ""


# ── Value Trend ─────────────────────────────────────────────────────

def _history_rows(today):
    """Player-value snapshots: (date, pid, value) at -90/-30 days.
    Viewer players were worth 14,000 at -90 and 15,000 at -30
    (15,500 today); Bravo rises most into today, Delta falls."""
    scale = {}
    for pid, (rid, _pos, _name, val) in PLAYERS.items():
        scale[pid] = val
    d90, d30 = today - timedelta(days=90), today - timedelta(days=30)
    rows = []

    def _emit(day, totals):
        # totals: {rid: team player total on that day}; distribute
        # proportionally across the team's players.
        for rid, total in totals.items():
            cur = sum(v for p, (r, _po, _n, v) in PLAYERS.items() if r == rid)
            for pid, (r, _po, _n, v) in PLAYERS.items():
                if r == rid:
                    rows.append((day, pid, v * total / cur))

    _emit(d90, {1: 14000, 2: 11500, 3: 11900, 4: 8300})
    _emit(d30, {1: 15000, 2: 11000, 3: 11800, 4: 8500})
    return rows


def test_trend_series_math():
    from dashboard_services.pages import offseason_dashboard_page as osp
    today = date(2026, 12, 23)
    rows = _history_rows(today)
    players_by_roster = {
        str(rid): [pid for pid, p in PLAYERS.items() if p[0] == rid]
        for rid in (1, 2, 3, 4)
    }
    pos_by_id = {pid: p[1] for pid, p in PLAYERS.items()}
    series = osp._offseason_trend_series(
        rows, players_by_roster, pos_by_id, lambda v, pos: v,
        pick_totals={"1": 3525, "3": 300},
        current_totals={"1": 19025, "2": 12000, "3": 12300, "4": 8000},
        today=today)
    vpts = series["1"]
    assert vpts[0] == (today - timedelta(days=90), pytest.approx(17525))
    assert vpts[-1] == (today, 19025)  # pinned to the snapshot total
    base = osp._offseason_trend_baseline(vpts, today, 90)
    assert vpts[-1][1] - base[1] == pytest.approx(1500)


def test_value_trend_card(env, monkeypatch):
    osp, _ = env
    today = datetime.now(ET).date()
    monkeypatch.setattr(osp, "_offseason_trend_column", lambda ctx: "value")
    monkeypatch.setattr(
        osp, "_offseason_value_history_rows",
        lambda ids, column, days=95: _history_rows(today))
    out = osp.dashboard_offseason_trend_section_html(_ctx())
    assert "Value Trend" in out
    assert "19,025" in out
    assert "+1,500" in out
    assert "over 90 days" in out
    # League movers: Bravo up the most, Delta down.
    assert "Bravo" in out and "+1,000" in out
    assert "Delta" in out and "-500" in out
    assert "<polyline" in out


def test_value_trend_card_absent_without_history(env, monkeypatch):
    osp, _ = env
    monkeypatch.setattr(osp, "_offseason_trend_column", lambda ctx: "value")
    monkeypatch.setattr(
        osp, "_offseason_value_history_rows",
        lambda ids, column, days=95: [])
    assert osp.dashboard_offseason_trend_section_html(_ctx()) == ""


# ── Trade Matches ───────────────────────────────────────────────────

def test_trade_match_rows_pure():
    from dashboard_services.pages import offseason_dashboard_page as osp
    pos_values = {
        "1": {"QB": 5000, "RB": 1500, "WR": 7000, "TE": 2000},
        "2": {"QB": 4000, "RB": 5000, "WR": 2000, "TE": 1000},
        "3": {"QB": 3000, "RB": 2500, "WR": 6000, "TE": 500},
        "4": {"QB": 2000, "RB": 500, "WR": 1500, "TE": 4000},
    }
    pick_info = {rid: {"count": 0, "firsts": 0} for rid in pos_values}
    matches = osp._offseason_trade_match_rows(pos_values, 1, pick_info)
    # Only Bravo's hole (WR) is the viewer's surplus (WR), and Bravo's
    # surplus (RB) fills the viewer's hole: one honest two-way match.
    assert len(matches) == 1
    assert matches[0]["roster_id"] == "2"
    assert matches[0]["two_way"] is True
    assert "WR surplus fits their WR hole" in matches[0]["line"]
    assert "RB surplus fits your RB hole" in matches[0]["line"]


def test_trade_matches_card(env):
    osp, _ = env
    out = osp.dashboard_offseason_matches_section_html(_ctx())
    assert "Trade Matches" in out
    assert "Bravo" in out
    assert "Contender" in out  # window pill from the grade source
    assert osp.dashboard_offseason_matches_section_html(
        _ctx(viewer={})) == ""


# ── Section endpoint dispatch ───────────────────────────────────────

def test_section_endpoint_dispatches_new_offseason_sections(env, monkeypatch):
    osp, _ = env
    import app as appmod
    ctx = _ctx()
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: ctx)
    today = datetime.now(ET).date()
    monkeypatch.setattr(osp, "_offseason_trend_column", lambda c: "value")
    monkeypatch.setattr(
        osp, "_offseason_value_history_rows",
        lambda ids, column, days=95: _history_rows(today))

    def get(section):
        with appmod.app.test_request_context(
                f"/api/dashboard-section?section={section}"
                "&platform=sleeper&league_id=L1&season=2027"):
            resp = appmod.api_dashboard_section()
        return resp.get_json()

    assert "Your roster value" in get("hero")["html"]
    assert "Roster Shape" in get("os_shape")["html"]
    assert "Draft Capital" in get("os_capital")["html"]
    assert "Value Trend" in get("os_trend")["html"]
    assert "Trade Matches" in get("os_matches")["html"]
