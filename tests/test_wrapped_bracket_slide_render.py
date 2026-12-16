"""Weekly Wrapped bracket slide: the tree actually renders as a tree.

Kaedon, 2026-12-15 (live screenshot): the "The bracket is set" slide
showed the bracket as a flat list -- stacked round labels, plain rows,
0.00 scores on unplayed quarterfinals. Root cause: the phone box
tree's layout rules live behind the <=768px viewport media query in
dashboard.css, but the deck stage is a 460px container card on wide
viewports, where that query never fires; the slide's panel rules only
flipped the mtree to display:block, so its markup flowed as blocks.
The panel now carries the same layout rules scoped to itself. The
0.00s came from the feed's upcoming-week rows at 0.0 points, summed
into real-looking scores; the slide strips those spans, the way it
already strips the finals' "side" sub-lines -- every other surface
keeps the renderer's output untouched.

Fixture league mirrors test_playoff_bracket_set_week: 8 teams,
playoffs start Week 14, 6-team field (top 2 bye).
"""
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

from dashboard_services.pages import history_page as H  # noqa: E402

NAMES = {1: "Alpha", 2: "Bravo", 3: "Charlie", 4: "Delta",
         5: "Echo", 6: "Foxtrot", 7: "Golf", 8: "Hotel"}
BASE = {i: 130.0 - 4.0 * (i - 1) for i in range(1, 9)}
SETTINGS = {"playoff_week_start": 14, "playoff_teams": 6}


def _rr_rounds(n=8):
    arr = list(range(1, n + 1))
    rounds = []
    for _ in range(n - 1):
        rounds.append([(arr[i], arr[n - 1 - i]) for i in range(n // 2)])
        arr = [arr[0]] + [arr[-1]] + arr[1:-1]
    return rounds


ROUNDS = _rr_rounds()


def _df_weekly(with_zero_playoff_rows=False):
    rows = []
    for week in range(1, 14):
        jitter = float((week % 3) - 1)
        for mi, (a, b) in enumerate(ROUNDS[(week - 1) % 7]):
            pa, pb = BASE[a] + jitter, BASE[b] + jitter
            for rid, pts, opp in ((a, pa, pb), (b, pb, pa)):
                rows.append({"week": week, "matchup_id": mi + 1,
                             "roster_id": rid, "points": float(pts),
                             "points_against": float(opp),
                             "finalized": True, "owner": NAMES[rid]})
    if with_zero_playoff_rows:
        # The feed serves the upcoming playoff week's rows at 0.0
        # before any game is played (the live 0.00 source).
        for mid, a, b in ((1, 3, 6), (2, 4, 5)):
            for rid in (a, b):
                rows.append({"week": 14, "matchup_id": mid,
                             "roster_id": rid, "points": 0.0,
                             "points_against": 0.0,
                             "finalized": False, "owner": NAMES[rid]})
    return pd.DataFrame(rows)


def _bracket():
    return [
        {"r": 1, "m": 1, "t1": 3, "t2": 6, "t1_from": None, "t2_from": None,
         "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 4, "t2": 5, "t1_from": None, "t2_from": None,
         "w": None, "l": None},
        {"r": 2, "m": 3, "t1": 1, "t2": None, "t1_from": None,
         "t2_from": {"w": 2}, "w": None, "l": None},
        {"r": 2, "m": 4, "t1": 2, "t2": None, "t1_from": None,
         "t2_from": {"w": 1}, "w": None, "l": None},
        {"r": 3, "m": 5, "t1": None, "t2": None, "t1_from": {"w": 3},
         "t2_from": {"w": 4}, "w": None, "l": None},
    ]


def _get_bracket(platform, league_id, bracket_type, season=None):
    return _bracket() if bracket_type == "winners" else []


def _bracket_with_placement():
    """The same bracket plus Sleeper's placement games: the 5th Place
    game fed by the quarterfinal losers (round 2) and the 3rd Place
    game fed by the semifinal losers (round 3)."""
    return _bracket() + [
        {"r": 2, "m": 6, "t1": None, "t2": None, "t1_from": {"l": 1},
         "t2_from": {"l": 2}, "w": None, "l": None, "p": 5},
        {"r": 3, "m": 7, "t1": None, "t2": None, "t1_from": {"l": 3},
         "t2_from": {"l": 4}, "w": None, "l": None, "p": 3},
    ]


def _get_bracket_with_placement(platform, league_id, bracket_type,
                                season=None):
    return _bracket_with_placement() if bracket_type == "winners" else []


def _ctx(with_zero_playoff_rows=False):
    return {
        "platform": "sleeper", "season": 2026, "league_id": "BRACKET-L",
        "resolved_league_id": "BRACKET-L",
        "df_weekly": _df_weekly(with_zero_playoff_rows),
        "roster_map": dict(NAMES),
        "league": {"name": "Bracket Fixture League",
                   "settings": dict(SETTINGS)},
        "league_settings": dict(SETTINGS),
    }


def test_slide_bracket_is_mtree_structure_without_zero_scores(monkeypatch):
    monkeypatch.setattr(H, "get_bracket", _get_bracket)
    slide = H._wrapped_bracket_slide(_ctx(with_zero_playoff_rows=True), 13)
    assert slide is not None
    html = slide["bracket_html"]
    # The phone box tree's structure, not a flat list of rows: column
    # headers, connector columns, and one pair box per match / bye.
    assert "pb-mtree" in html
    assert "pb-mheads" in html and "pb-mcols" in html
    assert "pb-mconn" in html
    assert html.count("pb-mpair") >= 5
    assert "Winner of Game 1" in html
    assert "Winner of Semifinal 1" in html
    # Unplayed quarterfinals carry no score on the slide.
    assert "pb-tscore'>0.00" not in html
    assert "pb-tscore" not in html


def test_ctx_bracket_off_slide_keeps_renderer_scores(monkeypatch):
    """The 0.00 strip is slide-only: the shared ctx render (Recap,
    History) keeps the renderer's output exactly as built."""
    monkeypatch.setattr(H, "get_bracket", _get_bracket)
    html = H._ctx_playoff_bracket(_ctx(with_zero_playoff_rows=True))["html"]
    assert "pb-tscore'>0.00" in html


def test_slide_and_ctx_drop_placement_games_history_keeps_them(monkeypatch):
    """Kaedon, 2026-12-15 (live screenshot): the compact winners tree
    fit the slide, but dashed 3RD PLACE / 5TH PLACE cards trailed
    below it -- "lose the 3rd and 5th place stuff". The shared ctx
    render behind the Wrapped slide and the Recap section suppresses
    the placement strip (show_placement=False); the History page's
    own bracket render keeps it, exactly as before."""
    monkeypatch.setattr(H, "get_bracket", _get_bracket_with_placement)
    ctx = _ctx()

    slide = H._wrapped_bracket_slide(ctx, 13)
    assert slide is not None
    slide_html = slide["bracket_html"]
    assert "pb-mtree" in slide_html
    assert "Winner of Semifinal 1" in slide_html
    assert "pb-places" not in slide_html
    assert "3rd Place" not in slide_html
    assert "5th Place" not in slide_html
    assert "Loser of Semifinal 1" not in slide_html

    recap_html = H._ctx_playoff_bracket(ctx)["html"]
    assert "pb-places" not in recap_html
    assert "3rd Place" not in recap_html
    assert "5th Place" not in recap_html

    history_html = H._get_history_bracket_html(ctx)
    assert "pb-places" in history_html
    assert "3rd Place" in history_html
    assert "5th Place" in history_html


def test_bracket_panel_css_carries_the_mtree_layout():
    """The panel must supply the phone tree's layout itself: the
    deck stage is a container card, so the viewport media query that
    carries these rules on pages cannot be relied on at slide width."""
    css = (Path(__file__).resolve().parents[1]
           / "static" / "dashboard.css").read_text(encoding="utf-8")
    for selector in (".tw-bracket-panel .pb-mheads",
                     ".tw-bracket-panel .pb-mcols",
                     ".tw-bracket-panel .pb-mcol",
                     ".tw-bracket-panel .pb-mconn",
                     ".tw-bracket-panel .pb-mpair",
                     ".tw-bracket-panel .pb-mtree .pb-trow",
                     ".tw-bracket-panel .pb-mtree .pb-mbye"):
        assert selector in css, selector


def test_bracket_panel_css_is_compact_enough_to_fit_the_slide():
    """Kaedon, 2026-12-15 (live phone screenshot): the tree rendered
    but ran off the bottom of the slide -- 90px rows, a full-height
    BYE card, the last quarterfinal and the lower finals slot cut off
    behind the deck toggle. The panel now sizes the tree in its --u
    unit (min(1cqw, .543cqh)) with the approved mock's pb-slide-tree
    numbers: 12.9u rows, a 5.4u BYE row, and the mock's offset later
    columns, so the whole bracket fits inside the panel. These pins
    are the compact values; the old 90px/102px heights must not come
    back into the panel block."""
    css = (Path(__file__).resolve().parents[1]
           / "static" / "dashboard.css").read_text(encoding="utf-8")
    panel = css[css.index(".tw-bracket-panel {"):]
    panel = panel[:panel.index(".tw-bracket-panel .pb-mtree--dense")]
    assert "--u: min(1cqw, .543cqh)" in panel
    assert "height: calc(var(--u) * 12.9)" in panel
    assert "height: calc(var(--u) * 5.4)" in panel
    assert "padding-top: calc(var(--u) * 8.53)" in panel
    assert "padding-top: calc(var(--u) * 27.78)" in panel
    assert "gap: calc(var(--u) * 22.2)" in panel
    assert "height: 90px" not in panel
    assert "height: 102px" not in panel
