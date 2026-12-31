"""Wrapped player upgrades (2026-12-22): 7s slides with bracket
growth, bracket replay on return, press-and-hold pause, and the My
Season postseason recap slide.

The player-JS tests read the shared bootstrap string (the one player
every deck uses); the bracket tests read static/app.js as text; the
counting tests exercise the pure fail-closed finish reader and the
My Season aggregation with fabricated per-league finishes.
"""
import pathlib

import pytest

from dashboard_services.my_season import (
    aggregate_portfolio,
    build_my_season_slides,
)
from utils.standings import postseason_finish

_APP_JS = (pathlib.Path(__file__).resolve().parent.parent
           / "static" / "app.js").read_text(encoding="utf-8")


def _bootstrap_js():
    pytest.importorskip("flask")
    pytest.importorskip("pandas")
    from dashboard_services.pages import history_page as H
    return H._WRAPPED_BOOTSTRAP_JS


# ── 1. Slide timing: 7s default + bracket growth ─────────────────────

def test_player_default_slide_duration_is_7s():
    js = _bootstrap_js()
    assert "DUR = 7000" in js
    assert "DUR = 5000" not in js


def test_player_bracket_slide_grows_per_animated_game():
    js = _bootstrap_js()
    assert "BRACKET_STEP = 3300" in js
    assert "function slideDur(n)" in js
    # Counted from the slide's own animation hooks at show time.
    assert "querySelectorAll('[data-pb-anim-match]')" in js
    assert "games > 1 ? DUR + BRACKET_STEP * (games - 1) : DUR" in js
    # Timer and progress bar both run on the slide's real slot length.
    assert "}, slideDur(n));" in js
    assert "'width ' + slideDur(n) + 'ms linear'" in js


def test_player_namespaced_bootstrap_keeps_growth():
    pytest.importorskip("flask")
    pytest.importorskip("pandas")
    from dashboard_services.pages import history_page as H
    js = H._wrapped_bootstrap_js("myseason")
    assert "slideDur" in js and "DUR = 7000" in js


# ── 2. Bracket replay on return (decks) / once per load (Recap) ─────

def test_bracket_reset_rewinds_all_anim_state():
    assert "function pbResetAnim(wrap)" in _APP_JS
    body = _APP_JS.split("function pbResetAnim(wrap)")[1].split("}")[0:6]
    joined = "}".join(body)
    assert "data-pb-final-pill" in joined          # pills hidden again
    assert "p.hidden = true" in joined
    assert "pb-anim-land" in joined                # landed slots reset
    assert "data-pb-champ-veil" in _APP_JS.split(
        "function pbResetAnim(wrap)")[1].split("function playBracketAnim")[0]


def test_deck_revisit_replays_bracket():
    deck = _APP_JS.split("Inside a Wrapped deck")[1].split(
        "IntersectionObserver")[0]
    assert "pbResetAnim(wrap)" in deck
    assert "wrap._pbAnimPlayed = false" in deck
    assert "wasActive" in deck


def test_recap_bracket_still_plays_once_per_load():
    recap = _APP_JS.split("function armBracketAnim")[1]
    assert "io.unobserve(wrap)" in recap
    # The one-shot guard still exists for the non-deck path.
    assert "if (wrap._pbAnimPlayed || wrap._pbAnimPlaying || reduce)" in _APP_JS


# ── 3. Hold-to-pause ─────────────────────────────────────────────────

def test_player_hold_to_pause_freezes_and_fades():
    js = _bootstrap_js()
    assert "function holdBegin()" in js
    assert "function holdRelease()" in js
    assert "overlay.classList.add('wrapped-hold')" in js
    assert "overlay.classList.remove('wrapped-hold')" in js
    # ~200ms press threshold, and the resume keeps the remaining time.
    assert "}, 200);" in js
    assert "holdRemain" in js
    # The click that ends a hold must not also advance the deck.
    assert "holdSuppressClick" in js
    # Chrome buttons are excluded from starting a hold.
    assert ".wrapped-share, .wrapped-link" in js


def test_bracket_steps_wait_out_a_hold():
    assert "function pbHeld(wrap)" in _APP_JS
    assert "classList.contains('wrapped-hold')" in _APP_JS
    assert "function pbWait(ms, wrap)" in _APP_JS


def test_hold_chrome_fade_css():
    css = (pathlib.Path(__file__).resolve().parent.parent
           / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert ".wrapped-overlay.wrapped-hold .wrapped-share" in css
    assert ".wrapped-overlay.wrapped-hold .wrapped-close" in css
    assert ".wrapped-overlay.wrapped-hold .wrapped-hint" in css


# ── 4a. postseason_finish: fail-closed counting ──────────────────────

def _m(m, r, t1, t2, w=None, l=None, **kw):
    d = {"m": m, "r": r, "t1": t1, "t2": t2, "w": w, "l": l}
    d.update(kw)
    return d


# 4-team bracket: semis r1, final r2. Team 1 wins it all.
_BRACKET_4 = [
    _m(1, 1, 1, 4, w=1, l=4),
    _m(2, 1, 2, 3, w=3, l=2),
    _m(3, 2, 1, 3, w=1, l=3),
]

# 8-team bracket: quarters r1, semis r2, final r3.
_BRACKET_8 = [
    _m(1, 1, 1, 8, w=1, l=8), _m(2, 1, 4, 5, w=5, l=4),
    _m(3, 1, 2, 7, w=2, l=7), _m(4, 1, 3, 6, w=6, l=3),
    _m(5, 2, 1, 5, w=5, l=1), _m(6, 2, 2, 6, w=2, l=6),
    _m(7, 3, 5, 2, w=2, l=5),
]


def test_finish_champion():
    fin = postseason_finish(_BRACKET_4, 1)
    assert fin["confirmed"] and fin["champion"] and fin["finalist"]
    assert fin["semifinalist"] and fin["deepest_round"] == 2


def test_finish_semifinal_loser():
    fin = postseason_finish(_BRACKET_4, 4)
    assert fin["confirmed"] and fin["semifinalist"]
    assert not fin["finalist"] and not fin["champion"]
    assert fin["deepest_round"] == 1


def test_finish_quarterfinal_loser():
    fin = postseason_finish(_BRACKET_8, 8)
    assert fin["confirmed"] and fin["deepest_round"] == 1
    assert not fin["semifinalist"] and not fin["finalist"]


def test_finish_runner_up_is_finalist_not_champion():
    fin = postseason_finish(_BRACKET_8, 5)
    assert fin["finalist"] and fin["semifinalist"]
    assert not fin["champion"]


def test_finish_missed_playoffs_is_none():
    assert postseason_finish(_BRACKET_4, 99) is None


def test_finish_unknown_bracket_is_none():
    assert postseason_finish([], 1) is None
    assert postseason_finish(None, 1) is None
    assert postseason_finish(_BRACKET_4, None) is None


def test_finish_partial_bracket_names_no_rounds():
    # Only the first round has materialized, twice over: the final is
    # not identifiable, so nothing past the appearance may be claimed.
    partial = [_m(1, 1, 1, 4, w=1, l=4), _m(2, 1, 2, 3, w=3, l=2)]
    fin = postseason_finish(partial, 1)
    assert fin["confirmed"] and fin["deepest_round"] == 1
    assert fin["final_known"] is False
    assert not fin["semifinalist"] and not fin["finalist"]
    assert not fin["champion"]


def test_finish_feeder_resolved_finalist():
    # The final's slots resolve through decided semifinal feeders.
    bracket = [
        _m(1, 1, 7, 4, w=7, l=4),
        _m(2, 1, 2, 3, w=3, l=2),
        {"m": 3, "r": 2, "t1": None, "t2": None, "w": None, "l": None,
         "t1_from": {"w": 1}, "t2_from": {"w": 2}},
    ]
    fin = postseason_finish(bracket, 7)
    assert fin["finalist"] and fin["semifinalist"]
    assert not fin["champion"]


# ── 4b. My Season aggregation + slide ────────────────────────────────

def _league(name, postseason=None, rank=None, spots=None, loaded=True):
    return {
        "platform": "sleeper", "league_id": name, "season": 2026,
        "name": name, "team_name": "My Team", "loaded": loaded,
        "wins": 9, "losses": 4, "ties": 0, "pf": 1500.0,
        "rank": rank, "total_teams": 12, "playoff_spots": spots,
        "playoff_odds": None, "title_odds": None,
        "roster_players": [], "draft_picks": [], "next_matchup": "",
        "postseason": postseason,
    }


def _fin(semi=False, final=False, champ=False):
    return {"confirmed": True, "deepest_round": 2, "total_rounds": 2,
            "final_known": True, "semifinalist": semi,
            "finalist": final, "champion": champ}


def _portfolio():
    return [
        _league("Champ", postseason=_fin(True, True, True)),
        _league("Semi", postseason=_fin(semi=True)),
        _league("Quarter", postseason=_fin()),
        _league("Missed", postseason=None, rank=9, spots=6),
        _league("InOnPosition", postseason=None, rank=2, spots=6),
    ]


def test_aggregate_postseason_counts_confirmed_only():
    agg = aggregate_portfolio(_portfolio())
    post = agg["postseason"]
    assert post is not None
    # Bracket-confirmed (3) + positively-known position (1) = 4 of 5.
    assert post["playoffs"] == 4 and post["playoffs_of"] == 5
    assert post["semifinals"] == 2
    assert post["championships"] == 1
    assert post["titles"] == 1


def test_aggregate_postseason_none_when_nothing_confirmed():
    leagues = [_league("A", rank=1, spots=6), _league("B", rank=3, spots=6)]
    agg = aggregate_portfolio(leagues)
    assert agg["postseason"] is None


def test_postseason_slide_present_with_counts():
    agg = aggregate_portfolio(_portfolio())
    slides = build_my_season_slides(agg, 2026, "Kaedon")
    kinds = [s["kind"] for s in slides]
    assert "mspostseason" in kinds
    slide = slides[kinds.index("mspostseason")]
    rows = {r["label"]: r["num"] for r in slide["post_rows"]}
    assert rows["Made the playoffs"] == 4
    assert rows["Made the semifinals"] == 2
    assert rows["Made the championship"] == 1
    assert rows["Won the championship"] == 1
    prow = slide["post_rows"][0]
    assert prow["suffix"] == "of 5"
    # Near the end: after the regular-season slides, before the verdict.
    assert kinds.index("mspostseason") > kinds.index("msrecord")
    if "msverdict" in kinds:
        assert kinds.index("mspostseason") < kinds.index("msverdict")


def test_postseason_slide_omitted_when_nothing_confirmed():
    leagues = [_league("A", rank=1, spots=6), _league("B", rank=3, spots=6)]
    agg = aggregate_portfolio(leagues)
    slides = build_my_season_slides(agg, 2026, "Kaedon")
    assert "mspostseason" not in [s["kind"] for s in slides]


def test_postseason_slide_renders_count_up_rows():
    pytest.importorskip("flask")
    pytest.importorskip("pandas")
    from dashboard_services.pages import history_page as H
    agg = aggregate_portfolio(_portfolio())
    html = H.render_my_season_wrapped_overlay(agg, 2026, "Kaedon")
    # Story form (Kaedon, 2026-12-31): the postseason rides its own
    # story slide as staged beats, counts as stat rows.
    assert "data-kind='postseason'" in html
    assert "class='trow'" in html
    assert "Made the playoffs" in html
    assert "Won the championship" in html
