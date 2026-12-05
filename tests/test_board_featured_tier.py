"""Featured board tier: serve-time classification + board rendering.

The board leads with a featured pool by default; the full class is
one tap away (Kaedon, 2026-12-04). A prospect is featured when ANY
holds: (a) a fresh big board carries a real read on him (the same
latest_market lookup the market blend prices from; a below-board
262 price is NOT a read), (b) his latest stored season that names a
conference was played in a power conference on the model's own
_conf_quality pricing, (c) his pre-blend talent grade is 70+, or
(d) he was actually drafted (a known actual pick, read from the
same stored rookie_prospects picks the realized-capital overlay
prices from; inert for pre-draft classes, which store none).

Display only: grades, ranks and capital math are untouched, ranks
stay the stored class ranks in both views, and the classification
is fail-soft (an unflagged row renders as featured, so a broken
classifier degrades to the full board, never an empty one).
"""

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dashboard_services import rookie_api


def _row(pid, name, position="WR", school="State U", talent=None, **kw):
    r = {"player_id": pid, "name": name, "position": position,
         "school": school, "talent_score": talent}
    r.update(kw)
    return r


def _attach(rows, monkeypatch, matched=(), seasons=None, picks=None):
    monkeypatch.setattr(rookie_api, "_board_matched_ids",
                        lambda year, rs: set(matched))
    monkeypatch.setattr(rookie_api, "_actual_pick_map",
                        lambda year: dict(picks or {}))
    monkeypatch.setattr(rookie_api, "_get_seasons_map",
                        lambda ids: seasons or {})
    rookie_api._attach_featured(rows, 2027)
    return rows


# ── Clause (a): a real big-board read ────────────────────────────────

def _market_row(name, school, position, rank):
    return {"player_name": name, "school": school, "position": position,
            "board_rank": rank, "mock_adp": None, "avg_rank": None}


def _matched_ids(monkeypatch, market, rows, year=2027):
    from data_building.rookie_pipeline import draft_board_snapshots as dbs
    monkeypatch.setattr(dbs, "latest_market", lambda y: market)
    rookie_api._featured_match_cache.clear()
    return rookie_api._board_matched_ids(year, rows)


def test_clause_a_real_source_read_is_a_match(monkeypatch):
    from data_building.rookie_pipeline.draft_board_snapshots import player_key
    dixon = _row("P1", "Collin Dixon", school="Illinois")
    market = {player_key("Collin Dixon"): {
        "sticktothemodel": _market_row("Collin Dixon", "Illinois", "WR", 213)}}
    assert _matched_ids(monkeypatch, market, [dixon]) == {"P1"}


def test_clause_a_below_board_is_not_a_match(monkeypatch):
    # No board carries him at all: the blend would price him at the
    # below-board 262. That is the absence of a read, not a read.
    dixon = _row("P1", "Collin Dixon", school="Illinois")
    assert _matched_ids(monkeypatch, {}, [dixon]) == set()
    # Boards exist but only carry other players: still no read on him.
    from data_building.rookie_pipeline.draft_board_snapshots import player_key
    market = {player_key("Other Guy"): {
        "pfn_board": _market_row("Other Guy", "Alabama", "WR", 40)}}
    assert _matched_ids(monkeypatch, market, [dixon]) == set()


def test_clause_a_ambiguous_loose_match_is_not_a_match(monkeypatch):
    # Two different Smiths share the loose key (last name + school +
    # position); a third Smith must not inherit either read.
    from data_building.rookie_pipeline.draft_board_snapshots import player_key
    market = {
        player_key("Alpha Smith"): {
            "drafttek": _market_row("Alpha Smith", "State U", "WR", 90)},
        player_key("Beta Smith"): {
            "drafttek": _market_row("Beta Smith", "State U", "WR", 140)},
    }
    gamma = _row("P9", "Gamma Smith", school="State U")
    assert _matched_ids(monkeypatch, market, [gamma]) == set()
    # The exact read still belongs to its own player.
    alpha = _row("P8", "Alpha Smith", school="State U")
    assert _matched_ids(monkeypatch, market, [alpha]) == {"P8"}


def test_clause_a_features_the_row(monkeypatch):
    rows = _attach([_row("P1", "Some Guy", talent=40.0)], monkeypatch,
                   matched={"P1"})
    assert rows[0]["featured"] is True


# ── Clause (b): power conference on the model's own pricing ─────────

def _season(year, conf):
    return {"season": year, "conference": conf}


def test_clause_b_power_conference_features(monkeypatch):
    rows = _attach([_row("P1", "Some Guy", talent=40.0)], monkeypatch,
                   seasons={"P1": [_season(2025, "Big Ten")]})
    assert rows[0]["featured"] is True
    # The decorated long form prices through the same table.
    rows = _attach([_row("P2", "Other Guy", talent=40.0)], monkeypatch,
                   seasons={"P2": [_season(2025, "Southeastern Conference")]})
    assert rows[0]["featured"] is True


def test_clause_b_latest_season_decides(monkeypatch):
    # Each board carries a qualifying companion so the never-empty
    # guard stays out of the clause's way.
    star = _row("PX", "Companion Star", talent=85.0)
    # Transferred down: the final school's conference is what shows.
    rows = _attach([_row("P1", "Some Guy", talent=40.0), star], monkeypatch,
                   seasons={"P1": [_season(2024, "Big Ten"),
                                   _season(2025, "CAA")]})
    assert rows[0]["featured"] is False
    # Transferred up: featured.
    rows = _attach([_row("P2", "Other Guy", talent=40.0), star], monkeypatch,
                   seasons={"P2": [_season(2024, "CAA"),
                                   _season(2025, "ACC")]})
    assert rows[0]["featured"] is True


def test_clause_b_g5_and_fcs_do_not_feature(monkeypatch):
    star = _row("PX", "Companion Star", talent=85.0)
    for conf in ("American", "Mountain West", "CAA", "Missouri Valley"):
        rows = _attach([_row("P1", "Some Guy", talent=40.0), star],
                       monkeypatch, seasons={"P1": [_season(2025, conf)]})
        assert rows[0]["featured"] is False, conf
    # No conference anywhere: clause (b) cannot fire.
    rows = _attach([_row("P1", "Some Guy", talent=40.0), star], monkeypatch,
                   seasons={"P1": [{"season": 2025}]})
    assert rows[0]["featured"] is False


# ── Clause (c): the talent floor (the Dixon protection) ──────────────

def test_clause_c_talent_boundary(monkeypatch):
    star = _row("PX", "Companion Star", talent=85.0)
    rows = _attach([_row("P1", "Loved Longshot", talent=70.0)], monkeypatch)
    assert rows[0]["featured"] is True
    rows = _attach([_row("P1", "Just Under", talent=69.99), star], monkeypatch)
    assert rows[0]["featured"] is False
    rows = _attach([_row("P1", "No Talent Yet", talent=None), star],
                   monkeypatch)
    assert rows[0]["featured"] is False


def test_clause_c_small_school_star_surfaces(monkeypatch):
    # Dixon-shaped: FCS school, no board read, model loves him.
    rows = _attach(
        [_row("P1", "Small School Star", school="Monmouth", talent=91.93)],
        monkeypatch, seasons={"P1": [_season(2025, "CAA")]})
    assert rows[0]["featured"] is True


# ── Clause (d): a known actual draft pick ───────────────────────────

def test_clause_d_pick_features_when_all_else_fails(monkeypatch):
    # FCS school, no board read, talent under the floor: only the
    # actual pick can feature him, and it does.
    star = _row("PX", "Companion Star", talent=85.0)
    rows = _attach(
        [_row("P1", "Drafted Longshot", school="Monmouth", talent=41.0),
         star], monkeypatch,
        seasons={"P1": [_season(2025, "CAA")]}, picks={"P1": 187})
    assert rows[0]["featured"] is True


def test_clause_d_no_pick_no_feature(monkeypatch):
    # The identical file without a stored pick stays unfeatured:
    # clause (d) is the pick, nothing else.
    star = _row("PX", "Companion Star", talent=85.0)
    rows = _attach(
        [_row("P1", "Undrafted Longshot", school="Monmouth", talent=41.0),
         star], monkeypatch,
        seasons={"P1": [_season(2025, "CAA")]}, picks={})
    assert rows[0]["featured"] is False


def test_clause_d_price_case(monkeypatch):
    # The named case: a first-round pick whose school clause can
    # never fire (Notre Dame stores "FBS Independents", priced at
    # the 0.72 default) and whose talent sits under the floor.
    price = _row("P_PRICE", "Jadarian Price", position="RB",
                 school="Notre Dame", talent=62.55)
    seasons = {"P_PRICE": [_season(2025, "FBS Independents")]}
    rows = _attach([price], monkeypatch, seasons=seasons,
                   picks={"P_PRICE": 32})
    assert rows[0]["featured"] is True
    # Same file, no pick on record: back behind the toggle.
    star = _row("PX", "Companion Star", talent=85.0)
    price2 = _row("P_PRICE", "Jadarian Price", position="RB",
                  school="Notre Dame", talent=62.55)
    rows = _attach([price2, star], monkeypatch, seasons=seasons,
                   picks={})
    assert rows[0]["featured"] is False


def _pick_map(monkeypatch, stored):
    import contextlib
    from data_building.rookie_pipeline import pipeline as pl

    @contextlib.contextmanager
    def _fake_conn():
        yield object()

    import dashboard_services.db as db_mod
    monkeypatch.setattr(db_mod, "get_conn", lambda: _fake_conn())
    monkeypatch.setattr(pl, "load_actual_picks_from_db",
                        lambda year, conn: stored)
    rookie_api._featured_pick_cache.clear()
    return rookie_api._actual_pick_map(2027)


def test_pick_map_reads_the_stored_picks(monkeypatch):
    stored = {"P1": {"actual_pick": 32}, "P2": {"actual_pick": None}}
    assert _pick_map(monkeypatch, stored) == {"P1": 32}


def test_pick_map_predraft_class_is_inert(monkeypatch):
    # A pre-draft class stores no confirmed picks: the loader's map
    # is empty and clause (d) has nothing to fire on.
    assert _pick_map(monkeypatch, {}) == {}


def test_pick_map_fail_soft(monkeypatch):
    import dashboard_services.db as db_mod

    def _boom():
        raise RuntimeError("db down")
    monkeypatch.setattr(db_mod, "get_conn", _boom)
    rookie_api._featured_pick_cache.clear()
    assert rookie_api._actual_pick_map(2027) == {}


def test_no_clause_no_feature_and_never_empty_guard(monkeypatch):
    rows = _attach([_row("P1", "Deep Name", talent=41.0),
                    _row("P2", "Deeper Name", talent=38.0)], monkeypatch)
    # Nobody qualifies: the guard flips everyone rather than ship an
    # empty default board.
    assert all(r["featured"] for r in rows)
    rows = _attach([_row("P1", "Deep Name", talent=41.0),
                    _row("P2", "Real Prospect", talent=85.0)], monkeypatch)
    assert rows[0]["featured"] is False
    assert rows[1]["featured"] is True


def test_attach_is_fail_soft(monkeypatch):
    def _boom(ids):
        raise RuntimeError("db down")
    monkeypatch.setattr(rookie_api, "_board_matched_ids",
                        lambda year, rs: set())
    monkeypatch.setattr(rookie_api, "_get_seasons_map", _boom)
    rows = [_row("P1", "Some Guy", talent=40.0)]
    rookie_api._attach_featured(rows, 2027)
    assert rows[0]["featured"] is True  # unflagged degrades to featured


# ── Board rendering: toggle, default view, composition ──────────────

def _board_body():
    from dashboard_services.pages.rookies_page import build_prospects_body
    return build_prospects_body(False)


def _page_html():
    """Body + the externalized prospects bundle (static/prospects.js,
    Batch 1 shell diet): page-JS assertions read both together."""
    from pathlib import Path as _P
    _js = (_P(__file__).parent.parent / "static" / "prospects.js").read_text(encoding="utf-8")
    return _board_body() + "\n" + _js


def test_toggle_markup_and_featured_default():
    body = _page_html()
    assert 'data-view="featured"' in body
    assert 'data-view="all"' in body
    assert "rkSetView('featured')" in body
    assert "rkSetView('all')" in body
    # Default view is Featured on every load.
    assert "var rkFeaturedOnly = true;" in body
    # The featured filter itself, fail-open on an unflagged row.
    assert "return r.featured !== false;" in body
    # Count line names the featured pool and the class total.
    assert "' featured prospects" in body
    assert "' total';" in body


def _ssr_fixture(monkeypatch, rows):
    import dashboard_services.rookie_api as ra
    import dashboard_services.pages.rookies_page as rp
    monkeypatch.setattr(ra, "get_board_rows", lambda year: rows)
    rp._ssr_cache.clear()
    return rp


def _ssr_row(i, featured):
    score = round(95.0 - i * 0.7, 2)
    band = "elite" if score >= 92 else "great" if score >= 80 else \
        "average" if score >= 70 else "day3"
    r = {"player_id": f"FIX_{i}", "name": f"Fixture Player {i}",
         "position": "WR", "position_rank": i, "school": "Fixture State",
         "overall_rank": i, "rank_delta": 0, "prospect_score": score,
         "percentiles": {"production": 90, "efficiency": 80,
                         "breakout": None},
         "tag": {"label": "x", "band": band}}
    if featured is not None:
        r["featured"] = featured
    return r


def test_ssr_default_view_excludes_non_featured(monkeypatch):
    rows = [_ssr_row(1, True), _ssr_row(2, False), _ssr_row(3, None)]
    rp = _ssr_fixture(monkeypatch, rows)
    body = rp.build_prospects_body(False)
    rp._ssr_cache.clear()
    assert "Fixture Player 1" in body
    assert "Fixture Player 2" not in body  # the All view's row only
    assert "Fixture Player 3" in body      # unflagged counts as featured
    assert "of 2 featured prospects" in body
    assert "3 total" in body


def test_ssr_all_featured_keeps_the_plain_count_line(monkeypatch):
    rows = [_ssr_row(1, True), _ssr_row(2, True)]
    rp = _ssr_fixture(monkeypatch, rows)
    body = rp.build_prospects_body(False)
    rp._ssr_cache.clear()
    assert "Showing 2 of 2 prospects" in body
    assert "featured prospects" not in body.split('id="rkCount"')[1] \
        .split("</div>")[0]
