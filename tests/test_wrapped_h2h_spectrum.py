"""All-time Head-to-Head Spectrum slide (Personal Season Wrapped).

The slide aggregates the viewer's career record against every opponent
across the league's season chain: prior seasons arrive as cache-only
snapshots (``prior_season_h2h``, built by the wrapped route from each
prior season's ctx via _wrapped_h2h_snapshot), the current season is
paired live from df_weekly, and identity across seasons is the roster
owner_id. Gating: no prior-season games for the viewer (first-year
league / uncached chain) or an all-tied slate omits the slide; tied
series are left off the spectrum but still count in the strip total.

Fixture league reuses the expansion suite's 4-team league (Alpha, Beta,
Gamma, Delta; owner ids u1..u4). Alpha's 2025 fixture record: Beta 3-1,
Gamma 2-0, no Delta meetings.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import pandas as pd  # noqa: E402

from dashboard_services.pages import history_page as H  # noqa: E402
from test_season_wrapped_expansion import (  # noqa: E402
    BOX, DRAFT_PICKS, TEAMS, _ctx, _df, _summary,
)


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    H._WRAPPED_PLAYER_CACHE.clear()
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()

    def _fake_matchups(platform, league_id, week, season=None):
        return [{"roster_id": rid, "starters": list(pp.keys()),
                 "players_points": dict(pp)}
                for rid, pp in (BOX.get(int(week)) or {}).items()]

    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _fake_matchups)
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_draft_picks",
        lambda platform, league_id, season, draft_id=None: list(DRAFT_PICKS))
    monkeypatch.setattr(
        "dashboard_services.season_efficiency.compute_league_season_efficiency",
        lambda ctx: {"by_rid": {
            1: {"actual": 500.0, "optimal": 520.0, "eff": 96.2},
            2: {"actual": 400.0, "optimal": 460.0, "eff": 87.0},
        }})
    monkeypatch.setattr(H, "_wrapped_luck",
                        lambda ctx: (("Alpha", 2.4), ("Gamma", -1.8)))
    yield
    H._WRAPPED_PLAYER_CACHE.clear()
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()


# (week, matchup_id, roster_id, points): Alpha goes 0-2 vs Beta, 1-1 vs
# Gamma, 1-0 vs Delta in the 2024 prior season.
PRIOR_GAMES = [
    (1, 1, 2, 110.0), (1, 1, 1, 90.0),
    (2, 2, 2, 105.0), (2, 2, 1, 95.0),
    (3, 3, 1, 120.0), (3, 3, 3, 100.0),
    (4, 4, 3, 115.0), (4, 4, 1, 105.0),
    (5, 5, 1, 110.0), (5, 5, 4, 90.0),
    (1, 6, 3, 100.0), (1, 6, 4, 80.0),
]


def _prior_ctx(games=PRIOR_GAMES):
    return {
        "platform": "sleeper", "season": 2024,
        "league": {"name": "Expansion League",
                   "settings": {"playoff_week_start": 5, "playoff_teams": 2}},
        "df_weekly": _df(games),
        "roster_map": dict(TEAMS),
        "rosters": [{"roster_id": rid, "owner_id": f"u{rid}"} for rid in TEAMS],
        "users": [{"user_id": f"u{rid}", "username": f"mgr{rid}",
                   "display_name": f"Manager {rid}"} for rid in TEAMS],
    }


def _ctx_with_priors(games=PRIOR_GAMES):
    ctx = _ctx()
    ctx["prior_season_h2h"] = [H._wrapped_h2h_snapshot(_prior_ctx(games), 2024)]
    return ctx


def _bare_ctx(snaps):
    """Minimal current-season ctx (no games) for aggregation unit tests."""
    return {
        "platform": "sleeper", "season": 2025,
        "df_weekly": pd.DataFrame(),
        "roster_map": dict(TEAMS),
        "rosters": [{"roster_id": rid, "owner_id": f"u{rid}"} for rid in TEAMS],
        "prior_season_h2h": snaps,
    }


def _snap(games, season=2024):
    return {"season": season, "games": games,
            "names": {"u1": "Alpha", "u2": "Beta", "u3": "Gamma",
                      "u4": "Delta"}}


# ── Snapshot: the real per-season pairing, keyed by owner ─────────────

def test_snapshot_keys_games_by_owner_id():
    snap = H._wrapped_h2h_snapshot(_prior_ctx(), 2024)
    assert snap["season"] == 2024
    assert snap["names"]["u1"] == "Alpha"
    # Alpha (u1) lost twice to Beta (u2), split Gamma (u3), beat Delta.
    assert snap["games"].count({"w": "u2", "l": "u1"}) == 2
    assert snap["games"].count({"w": "u1", "l": "u3"}) == 1
    assert snap["games"].count({"w": "u3", "l": "u1"}) == 1
    assert snap["games"].count({"w": "u1", "l": "u4"}) == 1


# ── Aggregation: totals, tied omission, headline variants ────────────

def test_all_time_totals_and_tied_series_omitted():
    out = H._wrapped_all_time_h2h(_ctx_with_priors(), "Alpha", 1)
    assert out is not None
    # All-time: Beta 3-3 (tied, off the spectrum), Gamma 3-1, Delta 1-0.
    assert {r["name"] for r in out["rows"]} == {"Gamma", "Delta"}
    gamma = next(r for r in out["rows"] if r["name"] == "Gamma")
    assert (gamma["w"], gamma["l"]) == (3, 1)
    assert gamma["pct"] == pytest.approx(0.75)
    # The strip still counts the tied series in the totals.
    assert (out["tot_w"], out["tot_l"], out["games"]) == (7, 4, 11)
    assert out["owned"] == 2 and out["n_opponents"] == 3
    assert out["first_season"] == 2024
    assert out["headline"] == "NOBODY OWNS YOU"


def test_headline_one_owner():
    snap = _snap([{"w": "u2", "l": "u1"}, {"w": "u2", "l": "u1"},
                  {"w": "u1", "l": "u3"}])
    out = H._wrapped_all_time_h2h(_bare_ctx([snap]), "Alpha", 1)
    assert out["headline"] == "ONLY ONE TEAM OWNS YOU"
    assert out["n_owners"] == 1


def test_headline_two_owners():
    snap = _snap([{"w": "u2", "l": "u1"}, {"w": "u2", "l": "u1"},
                  {"w": "u3", "l": "u1"}, {"w": "u3", "l": "u1"},
                  {"w": "u1", "l": "u4"}])
    out = H._wrapped_all_time_h2h(_bare_ctx([snap]), "Alpha", 1)
    assert out["headline"] == "2 TEAMS OWN YOU"
    assert out["n_owners"] == 2


def test_rows_sorted_by_win_pct_with_lanes_and_compressed_plot():
    out = H._wrapped_all_time_h2h(_ctx_with_priors(), "Alpha", 1)
    pcts = [r["pct"] for r in out["rows"]]
    assert pcts == sorted(pcts)
    for r in out["rows"]:
        assert r["lane"] in ("a1", "b1", "a2", "b2", "a3", "b3")
        # Compressed scale: even a 100% series plots inside the track,
        # which is inset for the end labels.
        assert 17.0 <= r["plot"] <= 80.0


# ── Gating ────────────────────────────────────────────────────────────

def test_no_prior_snapshots_omits():
    assert H._wrapped_all_time_h2h(_ctx(), "Alpha", 1) is None
    ctx = _ctx()
    ctx["prior_season_h2h"] = []
    assert H._wrapped_all_time_h2h(ctx, "Alpha", 1) is None


def test_viewer_absent_from_priors_omits():
    # Prior season happened, but the viewer (u1) played no games in it.
    snap = _snap([{"w": "u2", "l": "u3"}, {"w": "u3", "l": "u4"}])
    assert H._wrapped_all_time_h2h(_bare_ctx([snap]), "Alpha", 1) is None


def test_all_tied_omits():
    snap = _snap([{"w": "u1", "l": "u2"}, {"w": "u2", "l": "u1"}])
    assert H._wrapped_all_time_h2h(_bare_ctx([snap]), "Alpha", 1) is None


# ── Deck: presence, placement, omission, render ──────────────────────

def test_personal_deck_includes_spectrum_before_final_standing():
    ctx = _ctx_with_priors()
    slides = H._build_season_personal_slides(
        ctx, _summary(), "Expansion League", 2025, "Alpha", 1)
    kinds = [s["kind"] for s in slides]
    assert "h2hspectrum" in kinds
    assert kinds.index("h2hspectrum") == kinds.index("pstanding") - 1
    slide = next(s for s in slides if s["kind"] == "h2hspectrum")
    assert slide["eyebrow"] == "ALL-TIME HEAD-TO-HEAD · SINCE 2024"
    assert slide["title"] == "NOBODY OWNS YOU"
    boxes = {b["label"]: b["num"] for b in slide["boxes"]}
    assert boxes == {"Overall": "7-4", "Opponents owned": "2 OF 3",
                     "Games played": "11"}


def test_personal_deck_omits_spectrum_for_first_year_league():
    slides = H._build_season_personal_slides(
        _ctx(), _summary(), "Expansion League", 2025, "Alpha", 1)
    assert "h2hspectrum" not in [s["kind"] for s in slides]


def test_spectrum_slide_renders_spectrum_markup():
    ctx = _ctx_with_priors()
    html = H.render_history_wrapped_overlay(
        ctx, 2025, scope="personal", team="Alpha")
    assert "tw-h2h-track" in html
    assert "HAS YOUR NUMBER" in html and "FREE WINS" in html
    assert "NOBODY OWNS YOU" in html
    assert "Gamma" in html and "3-1" in html
