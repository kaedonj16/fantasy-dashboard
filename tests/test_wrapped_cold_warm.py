"""Wrapped cold-build round 2 (2027-01-01): the FIRST build of a deck.

Round 1 (#4095) fixed repeat opens. This round attacks the cold build
itself and hides the rest behind a warm:

1. build_regular_season_team_stats / _build_full_season_stats used to
   re-group the whole weekly frame once per owner (~1.5-2s per call on
   a 216-row frame, up to 5 calls per deck open). The pairing pass is
   now single-pass; the frames it returns must stay BIT-IDENTICAL to
   the old rescan (PF/PA float sums included) -- pinned here against a
   test-local copy of the old algorithm on adversarial fixtures.

2. The launcher bootstrap prefetches the deck when the launch button
   scrolls into view (the exact fetch the click would make), the click
   opens from the prefetched HTML or joins the in-flight prefetch, and
   the public share bootstrap never prefetches.

3. Completed-season decks are evergreen: a hit on the long cache tier
   renews the entry's store timestamp (throttled) instead of letting
   it expire on the 7-day clock while actively opened; short-tier
   hits never touch.
"""
from __future__ import annotations

import os
import random
import time

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")


# ── 1: stats single-pass equivalence ─────────────────────────────────

def _old_stats(df_weekly, league, full):
    """Verbatim copy of the pre-rewrite rescan algorithm."""
    import dashboard_services.pages.history_page as hp

    if df_weekly is None or df_weekly.empty:
        return pd.DataFrame()
    playoff_start = hp._playoff_start_week(league)
    df = df_weekly.copy()
    if "week" not in df.columns or "owner" not in df.columns \
            or "points" not in df.columns:
        return pd.DataFrame()
    df["week"] = pd.to_numeric(df["week"], errors="coerce")
    df["points"] = pd.to_numeric(df["points"], errors="coerce").fillna(0.0)
    if not full:
        df = df[df["week"] < playoff_start]
    if "finalized" in df.columns:
        finalized_df = df[df["finalized"] == True].copy()  # noqa: E712
        if not finalized_df.empty:
            df = finalized_df
    if df.empty:
        return pd.DataFrame()
    rows = []
    for owner, team_df in df.groupby("owner"):
        team_df = team_df.sort_values(
            ["week", "matchup_id"] if "matchup_id" in team_df.columns
            else ["week"])
        wins = losses = ties = 0
        pf = float(team_df["points"].sum())
        pa = 0.0
        if "matchup_id" in team_df.columns:
            for (week, matchup_id), grp in df[
                    df["week"].isin(team_df["week"].unique())].groupby(
                        ["week", "matchup_id"]):
                if len(grp) != 2:
                    continue
                grp = grp.copy()
                grp["points"] = pd.to_numeric(
                    grp["points"], errors="coerce").fillna(0.0)
                owner_rows = grp[grp["owner"] == owner]
                if owner_rows.empty:
                    continue
                my_row = owner_rows.iloc[0]
                opp_row = grp[grp["owner"] != owner]
                if opp_row.empty:
                    continue
                opp_row = opp_row.iloc[0]
                my_pts = float(my_row["points"])
                opp_pts = float(opp_row["points"])
                pa += opp_pts
                if my_pts > opp_pts:
                    wins += 1
                elif my_pts < opp_pts:
                    losses += 1
                else:
                    ties += 1
        games = wins + losses + ties
        avg = pf / games if games > 0 else 0.0
        std = float(team_df["points"].std()) if len(team_df) > 1 else 0.0
        best = float(team_df["points"].max()) if not team_df.empty else 0.0
        worst = float(team_df["points"].min()) if not team_df.empty else 0.0
        win_pct = wins / games if games > 0 else 0.0
        rows.append({"owner": owner, "Wins": wins, "Losses": losses,
                     "Ties": ties, "Win%": win_pct, "PF": pf, "PA": pa,
                     "AVG": avg, "STD": std, "MAX": best, "MIN": worst,
                     "Streak": ""})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(["Wins", "Win%", "PF", "PA"],
                          ascending=[False, False, False, True]
                          ).reset_index(drop=True)
    out["Rank"] = out.index + 1
    return out


def _frames_equal(a, b):
    if a.empty or b.empty:
        return bool(a.empty) and bool(b.empty)
    if list(a.columns) != list(b.columns):
        return False
    # .equals is exact for floats: the PA/PF accumulation order (and
    # therefore the bit pattern) must match the old rescan.
    return a.reset_index(drop=True).equals(b.reset_index(drop=True))


def test_team_stats_single_pass_matches_rescan_randomized():
    import dashboard_services.pages.history_page as hp

    rng = random.Random(20270101)
    league = {"settings": {"playoff_week_start": 15}}
    for _trial in range(60):
        owners = [f"T{i}" for i in range(rng.choice([2, 4, 6, 12]))]
        rows = []
        for wk in range(1, 19):
            shuffled = owners[:]
            rng.shuffle(shuffled)
            for i in range(len(owners) // 2):
                for j in (0, 1):
                    if rng.random() < 0.06:
                        continue  # bye / missing row
                    rows.append({
                        "week": wk, "matchup_id": i + 1,
                        "owner": shuffled[2 * i + j],
                        "points": rng.choice(
                            [0.0, 88.5, 100.0, 100.0, 123.456, 77.25]),
                        "finalized": rng.random() > 0.15,
                    })
            if rng.random() < 0.1:
                # 3-team group anomaly: must be skipped by both.
                for k, own in enumerate(
                        (owners[0], owners[1 % len(owners)], owners[-1])):
                    rows.append({"week": wk, "matchup_id": 99,
                                 "owner": own, "points": 50.0 + 10 * k,
                                 "finalized": True})
        df = pd.DataFrame(rows)
        for full, new in ((False, hp.build_regular_season_team_stats),
                          (True, hp._build_full_season_stats)):
            assert _frames_equal(_old_stats(df, league, full),
                                 new(df, league))


def test_team_stats_single_pass_edge_frames():
    import dashboard_services.pages.history_page as hp

    league = {"settings": {"playoff_week_start": 15}}
    # No matchup_id column + string points.
    df = pd.DataFrame([{"week": 1, "owner": "A", "points": "101.5"},
                       {"week": 1, "owner": "B", "points": 90}])
    for full, new in ((False, hp.build_regular_season_team_stats),
                      (True, hp._build_full_season_stats)):
        assert _frames_equal(_old_stats(df, league, full), new(df, league))
    # Same-owner pair (no opponent row) + a tie.
    df = pd.DataFrame([
        {"week": 1, "matchup_id": 1, "owner": "A", "points": 100.0},
        {"week": 1, "matchup_id": 1, "owner": "A", "points": 90.0},
        {"week": 1, "matchup_id": 2, "owner": "B", "points": 80.0},
        {"week": 1, "matchup_id": 2, "owner": "C", "points": 80.0},
    ])
    for full, new in ((False, hp.build_regular_season_team_stats),
                      (True, hp._build_full_season_stats)):
        assert _frames_equal(_old_stats(df, league, full), new(df, league))
    assert hp.build_regular_season_team_stats(pd.DataFrame(), league).empty
    assert hp._build_full_season_stats(None, league).empty


# ── 2: launcher prefetch pins ────────────────────────────────────────

def test_bootstrap_prefetches_on_visibility_and_click_joins():
    import dashboard_services.pages.history_page as hp

    for ns in ("wrapped", "weekly-wrapped", "myseason"):
        js = hp._wrapped_bootstrap_js(ns)
        assert "startWrappedPrefetch" in js
        assert "IntersectionObserver" in js
        assert "navigator.connection" in js and "saveData" in js
        # The prefetch fires the launcher's own URL (split-string
        # read, so the literal never reaches the public bootstrap).
        assert "launch.getAttribute('data-' + 'wrapped-url')" in js
        # Click fast-path: a completed prefetch opens with no fetch.
        assert "wrappedPrefetch.html" in js
        assert "launch.__wrappedPristine = wrappedPrefetch.html" in js
        # Click mid-prefetch joins the same promise (one build).
        assert "wrappedPrefetch.promise.then" in js
        # A retarget (week switch) drops the stash with the overlay.
        assert "wrappedPrefetch = null" in js


def test_public_bootstrap_never_prefetches():
    import dashboard_services.pages.history_page as hp

    pub = hp._wrapped_public_bootstrap_js("wrapped")
    assert "var launch = null" in pub
    # No click handler survives on the public page...
    assert "launch.addEventListener('click'" not in pub
    # ...and the prefetch machinery is fenced behind the null check.
    assert "if (launch && mount)" in pub
    # The literal attribute name stays out of the public bootstrap.
    assert "data-wrapped-url" not in pub


# ── 3: evergreen touch ───────────────────────────────────────────────

class _FakePageStore:
    """Same shape as the recap-perf fake: (ts, html) keyed records."""

    def __init__(self):
        self.data = {}

    def get(self, platform, season, league_id, page, ttl=1800.0):
        rec = self.data.get((platform, season, league_id, page))
        if rec is None:
            return None
        ts, html = rec
        if time.time() - ts <= ttl:
            return html
        return None

    def store(self, platform, season, league_id, page, html):
        self.data[(platform, season, league_id, page)] = (time.time(), html)


def test_maybe_touch_page_html_throttles_on_file_age(tmp_path,
                                                      monkeypatch):
    import app as appmod

    path = str(tmp_path / "entry.html")
    monkeypatch.setattr(appmod, "_page_html_tmp_path",
                        lambda *a, **k: path)
    appmod.store_page_html("sleeper", 2026, "L1", "deck", "<div>v1</div>")
    mtime0 = os.path.getmtime(path)
    # Fresh entry: a touch is a no-op (no rewrite across workers).
    appmod.maybe_touch_page_html("sleeper", 2026, "L1", "deck",
                                 "<div>v1</div>", min_age=86400.0)
    assert os.path.getmtime(path) == mtime0
    # Aged past the throttle: the touch renews the timestamp, same html.
    old = time.time() - 90000
    os.utime(path, (old, old))
    appmod.maybe_touch_page_html("sleeper", 2026, "L1", "deck",
                                 "<div>v1</div>", min_age=86400.0)
    assert os.path.getmtime(path) > old + 80000
    assert open(path).read() == "<div>v1</div>"


def _live_wrapped_client(monkeypatch, league_status):
    """Mirror of the round-1 live-tier harness (self-contained)."""
    import app as appmod
    import dashboard_services.pages.history_page as hp
    import routes.history_bp as hb

    from flask import Flask
    store = _FakePageStore()
    calls = {"renders": 0, "touches": []}

    def fake_render(ctx, season, show_pro_cta=False, viewer=None,
                    scope="league", team="", live=False,
                    confirmed_finish=None):
        calls["renders"] += 1
        return "<div class='wrapped-slide'>LIVE</div>"

    ctx = {"league_id": "L1", "season": 2026,
           "league": {"status": league_status}, "summary": {}}
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: ctx if a[1] == "L1" else None)
    monkeypatch.setattr(appmod, "get_page_html_from_cache", store.get)
    monkeypatch.setattr(appmod, "store_page_html", store.store)
    monkeypatch.setattr(appmod, "build_league_history_map",
                        lambda *a, **k: {})
    monkeypatch.setattr(
        appmod, "maybe_touch_page_html",
        lambda *a, **k: calls["touches"].append(a[3]))
    monkeypatch.setattr(hb, "resolve_league_id_for_season",
                        lambda **k: "L1")
    monkeypatch.setattr(hb, "_wrapped_request_has_premium",
                        lambda *a, **k: True)
    monkeypatch.setattr(hb, "_live_personal_wrapped_gate",
                        lambda *a, **k: (True, 3))
    monkeypatch.setattr(hp, "render_history_wrapped_overlay", fake_render)
    app = Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(hb.history_bp)
    url = ("/api/history/sleeper/2026/L1/wrapped"
           "?scope=personal&team=Team+1&history_season=2026")
    return app.test_client(), calls, url


def test_completed_season_hit_touches_long_tier(monkeypatch):
    client, calls, url = _live_wrapped_client(monkeypatch, "post_season")
    assert "LIVE" in client.get(url).get_json()["html"]
    assert calls["touches"] == []  # the build itself stores, no touch
    assert "LIVE" in client.get(url).get_json()["html"]
    assert calls["renders"] == 1  # second open was a hit
    assert len(calls["touches"]) == 1
    assert calls["touches"][0].endswith(":f=1")


def test_running_season_hit_never_touches(monkeypatch):
    client, calls, url = _live_wrapped_client(monkeypatch, "in_season")
    assert "LIVE" in client.get(url).get_json()["html"]
    assert "LIVE" in client.get(url).get_json()["html"]
    assert calls["renders"] == 1
    assert calls["touches"] == []  # f=0 short tier expires on schedule
