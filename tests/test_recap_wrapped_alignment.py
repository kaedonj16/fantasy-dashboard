"""Recap / Weekly Wrapped alignment (2026-12-08).

The Recap page now carries the newer Weekly Wrapped beats: a Playoff
Picture section built from the Wrapped slide's data, a deterministic
Game of the Week card (stakes / watch / form / season series) inside
Up Next, and the closest-game card reframed as the Wrapped's loser-first
heartbreak. The Wrapped Playoff Picture slide itself gained density
tiers so a stretch-run week with many settled teams fits the
height-locked slide.
"""
import importlib
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")

ROOT = Path(__file__).resolve().parents[1]


def _prod_module(name):
    return importlib.import_module(name)


# ── Fixtures ───────────────────────────────────────────────────────────────

def _playoff_slide(n_bye=1, n_clinched=4, n_eliminated=4):
    def rows(names, start_seed):
        return [{"k": f"#{start_seed + i}", "n": n, "v": "10-3", "mgr": "",
                 "vnote": "1,999.3 PF", "seed": start_seed + i,
                 "pf": "1,999.3"} for i, n in enumerate(names)]
    sections = []
    seed = 1
    if n_bye:
        sections.append({"title": "CLINCHED A BYE", "note": f"{n_bye} team",
                         "rows": rows(["Pittsburgh Pilots"], seed)})
        seed += n_bye
    if n_clinched:
        sections.append({"title": "CLINCHED", "note": f"{n_clinched} teams",
                         "rows": rows(["Caleb's Casting Couch", "I love Riley",
                                       "Nunky Figgas", "Trustfund QBs"][:n_clinched], seed)})
        seed += n_clinched
    if n_eliminated:
        sections.append({"title": "ELIMINATED", "note": f"{n_eliminated} teams",
                         "rows": rows(["Never (Jamar) Chase a Ho!", "Jeremiah's Team",
                                       "Third Out", "Fourth Out"][:n_eliminated], seed)})
    total = n_bye + n_clinched + n_eliminated
    from dashboard_services.pages.history_page import _playoff_density
    return {"kind": "playoffs", "eyebrow": "PLAYOFF PICTURE",
            "title": "Playoff Picture", "num": False, "big": "", "dp": 0,
            "suffix": "", "label": "",
            "sub": f"{n_bye + n_clinched} clinched · {n_eliminated} eliminated through Week 13",
            "sections": sections, "bgword": "PLAYOFFS",
            "density": _playoff_density(total),
            "alive": ["Bubble Team"],
            "counts": [{"num": n_bye, "label": "BYE LOCKED", "tone": "gold"},
                       {"num": n_clinched, "label": "CLINCHED", "tone": "green"},
                       {"num": n_eliminated, "label": "ELIMINATED", "tone": "red"}],
            "lede": "Blackedraw · 6 make it · Top 2 get a bye",
            "watch": [{"lead": "Clinch watch", "tone": "green",
                       "subject": "Bubble Team",
                       "text": "Bubble Team locks up a playoff spot with a win in Week 14."}],
            "clinched": ["Pittsburgh Pilots"], "eliminated": []}


def _gotw_slide():
    return {"kind": "gotw", "eyebrow": "WEEK 14 · GAME OF THE WEEK",
            "big": "Alpha vs Bravo", "num": False, "dp": 0, "suffix": "",
            "label": "", "sub": "Projected 130.0–120.0",
            "title": "Game of the Week", "title_em": "Week",
            "preview_teams": ["Alpha", "Bravo"],
            "duel_meta": ["10-3 · Seed 1", "8-5 · Seed 4"],
            "win_prob_a": 58, "scoreline": "130.0-120.0",
            "why": "#1 (10-3) vs #4 (8-5)", "bgword": "SHOWDOWN",
            "stakes": [("Alpha", "#1 seed · in a bye spot"),
                       ("Bravo", "#4 seed · in playoff position")],
            "watch": {"lead": "Spoiler alert", "tone": "gold",
                      "subject": "Charlie",
                      "text": "Charlie is out, but it can still play spoiler against Delta in Week 14."},
            "form": [{"team": "Alpha", "avg": 131.2, "n": 3, "streak": "W3"},
                     {"team": "Bravo", "avg": 118.4, "n": 3, "streak": "L1"}],
            "series": "Week 5: Alpha beat Bravo 121.0–110.0."}


# ── Playoff Picture section (pure renderer) ────────────────────────────────

def test_playoff_picture_section_renders_slide_data():
    from dashboard_services.pages.recap_page import _playoff_picture_section_html
    out = _playoff_picture_section_html(_playoff_slide())
    assert "<h2>Playoff Picture</h2>" in out
    assert "CLINCHED A BYE" in out and "CLINCHED" in out and "ELIMINATED" in out
    assert "Pittsburgh Pilots" in out and "10-3" in out and "1,999.3 PF" in out
    assert "BYE LOCKED" in out and "Blackedraw · 6 make it" in out
    assert "Still alive" in out and "Bubble Team" in out
    assert "Clinch watch" in out


def test_playoff_picture_section_empty_without_slide():
    from dashboard_services.pages.recap_page import _playoff_picture_section_html
    assert _playoff_picture_section_html(None) == ""
    assert _playoff_picture_section_html({"sections": []}) == ""


# ── GOTW card (pure renderer) ──────────────────────────────────────────────

def test_gotw_card_full_carries_all_furniture():
    from dashboard_services.pages.recap_page import _gotw_card_html
    out = _gotw_card_html(_gotw_slide(), full=True)
    assert 'class="rc-gotw-duel"' in out and "Alpha" in out and "Bravo" in out
    assert "10-3 · Seed 1" in out
    assert 'class="rc-gotw-winbar"' in out and "58%" in out and "42%" in out
    assert "Projected 130.0–120.0" in out
    assert "What's at stake" in out
    assert "#1 seed · in a bye spot" in out
    assert "Spoiler alert" in out and "play spoiler" in out
    assert "Last 3 avg 131.2" in out and "W3" in out
    assert "Week 5: Alpha beat Bravo" in out


def test_gotw_card_compact_drops_the_duplicated_duel():
    from dashboard_services.pages.recap_page import _gotw_card_html
    out = _gotw_card_html(_gotw_slide(), full=False)
    # The AI card above already shows the duel, win bar and projection;
    # the deterministic card keeps only the furniture it lacks.
    assert 'class="rc-gotw-duel"' not in out and 'class="rc-gotw-winbar"' not in out
    assert "#1 seed · in a bye spot" in out
    assert "Last 3 avg 118.4" in out and "L1" in out
    assert "Week 5: Alpha beat Bravo" in out


def test_gotw_card_empty_without_slide():
    from dashboard_services.pages.recap_page import _gotw_card_html
    assert _gotw_card_html(None) == ""
    assert _gotw_card_html({"preview_teams": ["Solo"]}) == ""


# ── Density tiers ──────────────────────────────────────────────────────────

def test_playoff_density_tiers():
    from dashboard_services.pages.history_page import _playoff_density
    assert _playoff_density(0) == 0
    assert _playoff_density(6) == 0
    assert _playoff_density(7) == 1
    assert _playoff_density(8) == 1
    assert _playoff_density(9) == 2
    assert _playoff_density(11) == 2


def test_playoffs_slide_markup_carries_density_and_compact_counts():
    from dashboard_services.pages.history_page import _wrapped_timo_body
    body = _wrapped_timo_body(_playoff_slide(), weekly=True, scope="league")
    # 1 bye + 4 clinched + 4 eliminated = 9 settled rows -> tier 2.
    assert "tw-body-playoffs" in body and "tw-density-2" in body
    # Counts are one compact row of three, never the tall totgrid boxes.
    assert body.count("class='tw-count'") == 3
    assert "tw-totgrid" not in body
    # Every settled row renders, names untruncated.
    assert "Never (Jamar) Chase a Ho!" in body
    assert "Pittsburgh Pilots" in body and "Trustfund QBs" in body


def test_playoffs_slide_density_zero_stays_roomy():
    from dashboard_services.pages.history_page import _wrapped_timo_body
    body = _wrapped_timo_body(_playoff_slide(1, 2, 1), weekly=True, scope="league")
    assert "tw-density-0" in body


def test_playoffs_css_contract():
    css = (ROOT / "static" / "dashboard.css").read_text()
    assert ".tw-body-playoffs .tw-counts" in css
    assert "grid-template-columns: repeat(3, 1fr);" in css
    assert ".tw-body-playoffs.tw-density-1 .tw-row" in css
    assert ".tw-body-playoffs.tw-density-2 .tw-row" in css
    assert ".tw-body-playoffs .tw-row .tw-r-main" in css
    # No banned pill radius anywhere in the new block.
    block = css.split("Playoff Picture slide fit", 1)[1].split("=====", 1)[0]
    assert "999px" not in block


# ── Full recap body integration ────────────────────────────────────────────

def _recap_ctx():
    svc = _prod_module("dashboard_services.service")
    scores = {1: [100, 90, 110, 95], 2: [105, 99, 101, 88], 3: [120, 80, 90, 100]}
    rows = []
    for wk in (1, 2, 3):
        for i, rid in enumerate((1, 2, 3, 4)):
            rows.append({"week": wk, "roster_id": rid, "owner": f"Team {rid}",
                         "points": float(scores[wk][i]),
                         "points_against": float(scores[wk][3 - i]),
                         "matchup_id": (i // 2) + 1, "finalized": True, "avatar": ""})
    df = pd.DataFrame(rows)

    def side(rid, pts):
        return {"roster_id": str(rid), "name": f"Team {rid}",
                "lineup_is_historical": True, "starters": [], "bench": [],
                "pts_total": float(pts), "avatar": ""}

    mbw = {wk: [{"matchup_id": 1, "left": side(1, scores[wk][0]), "right": side(2, scores[wk][1])},
                {"matchup_id": 2, "left": side(3, scores[wk][2]), "right": side(4, scores[wk][3])}]
           for wk in (1, 2, 3)}
    return {
        "platform": "sleeper", "season": 2026, "league_id": "ALIGN-L",
        "df_weekly": df,
        "roster_map": {str(i): f"Team {i}" for i in (1, 2, 3, 4)},
        "users": [], "league": {"settings": {"playoff_week_start": 14}},
        "league_settings": {"playoff_week_start": 14},
        "rosters": [{"roster_id": i, "owner_id": str(i), "players": [], "starters": [],
                     "settings": {"wins": 2, "losses": 1, "ties": 0,
                                  "fpts": 300, "fpts_decimal": 0}} for i in (1, 2, 3, 4)],
        "matchups_by_week": mbw,
        "roster_positions": ["QB", "RB", "WR", "FLEX"],
        "players_index": {}, "players_map": {},
        "model_value_table": [],
        "team_stats": svc.finalize_team_stats(df, {}, mbw, [], 3),
        "current_week": 4,
    }


def _build_body(monkeypatch, *, playoff_slide, gotw_slide, ai_next_html=""):
    import app as appmod
    from dashboard_services.pages.recap_page import build_recap_body

    eff = _prod_module("dashboard_services.season_efficiency")
    monkeypatch.setattr(
        eff, "compute_league_season_efficiency",
        lambda ctx: {"by_rid": {}, "state": "complete",
                     "completed_weeks": [1, 2, 3], "incomplete": {}})
    hist = _prod_module("dashboard_services.pages.history_page")
    monkeypatch.setattr(hist, "_weekly_wrapped_playoff_slide",
                        lambda ctx, week: playoff_slide)
    monkeypatch.setattr(hist, "_weekly_wrapped_gotw_slide",
                        lambda ctx, week, season, playoff_slide=None, seeds=None: gotw_slide)
    wr = _prod_module("dashboard_services.ai.weekly_recap")
    monkeypatch.setattr(wr, "get_weekly_ai_recap",
                        lambda **kw: ("<p>story</p>", ai_next_html))
    monkeypatch.setattr(wr, "get_weekly_ai_recap_teaser", lambda: ("", ""))
    monkeypatch.setattr(appmod, "has_premium_for_viewer", lambda *a, **k: True)
    monkeypatch.setattr(appmod, "_build_next_week_ctx", lambda *a, **k: {})
    with appmod.app.test_request_context("/"):
        return build_recap_body(_recap_ctx(), selected_week=3)


def test_recap_body_omits_playoff_picture_section_but_keeps_status(monkeypatch):
    # Mock board (2026-12-23): the Playoff Picture section no longer
    # renders on the recap; its settled groups still drive the
    # standings Status column, and standings still precede Up Next.
    body = _build_body(monkeypatch, playoff_slide=_playoff_slide(),
                       gotw_slide=_gotw_slide())
    assert "<h2>Playoff Picture</h2>" not in body
    assert "recap-playoff-picture" not in body
    assert (body.index("Standings &middot; After Week 3")
            < body.index("Week 4 at a glance"))


def test_recap_body_omits_playoff_picture_when_helper_returns_none(monkeypatch):
    body = _build_body(monkeypatch, playoff_slide=None, gotw_slide=None)
    assert "recap-playoff-picture" not in body
    assert "<h2>Playoff Picture</h2>" not in body


def test_recap_body_gotw_card_in_up_next(monkeypatch):
    body = _build_body(monkeypatch, playoff_slide=None,
                       gotw_slide=_gotw_slide(), ai_next_html="")
    up_next = body.split("Week 4 at a glance", 1)[1]
    assert "rc-gotw" in up_next
    assert 'class="rc-gotw-winbar"' in up_next and "58%" in up_next
    assert "#1 seed · in a bye spot" in up_next
    assert "Last 3 avg 131.2" in up_next
    assert "Week 5: Alpha beat Bravo" in up_next


def test_recap_body_gotw_card_compact_beside_ai_card(monkeypatch):
    ai_html = '<div class="card br-gotw">AI GOTW CARD</div>'
    body = _build_body(monkeypatch, playoff_slide=None,
                       gotw_slide=_gotw_slide(), ai_next_html=ai_html)
    up_next = body.split("Week 4 at a glance", 1)[1]
    assert "AI GOTW CARD" in up_next
    assert "rc-gotw" in up_next
    # Compact mode: no second duel / win bar next to the AI card's own.
    assert 'class="rc-gotw-winbar"' not in up_next
    assert "Last 3 avg 131.2" in up_next
    assert "Week 5: Alpha beat Bravo" in up_next


def test_recap_body_gotw_card_absent_without_game(monkeypatch):
    body = _build_body(monkeypatch, playoff_slide=None, gotw_slide=None)
    assert 'class="card rc-gotw"' not in body


def test_recap_body_closest_game_is_loser_first_heartbreak(monkeypatch):
    body = _build_body(monkeypatch, playoff_slide=None, gotw_slide=None)
    # Week 3 closest game: Team 4 beat Team 3, 100-90 (margin 10).
    # Mock glance grammar: winner "def." loser, margin as the note.
    card = body.split("Closest game", 1)[1].split("Biggest win", 1)[0] \
        if "Biggest win" in body.split("Closest game", 1)[1] else \
        body.split("Closest game", 1)[1]
    assert card.index("Team 4") < card.index("Team 3")
    assert "Decided by 10.0" in body.split("Closest game", 1)[1]
    # The biggest-win card leads with the margin as its big number.
    biggest = body.split("Biggest win", 1)[1]
    assert "+40.0" in biggest
