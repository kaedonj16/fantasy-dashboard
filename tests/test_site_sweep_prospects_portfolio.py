"""Site-sweep batch (prospects + portfolio) contracts.

1. /prospects market columns: a class with no real dynasty value and
   no rookie ADP anywhere (the 2027 class today: 0 of 194 board rows
   carry has_value or an avg_pick, and no league_adp_rookie_*_2027
   snapshot files exist) must not render the Value / ADP pair cells
   at all -- not in the SSR first paint and not in the client render.
   A class with data (2026: 79/81 has_value, 81/81 ADP) keeps the
   columns, dashes included for rows without a fact.

2. Bare /rankings is a 301 to /rankings/dynasty (it used to 404).

3. POST /api/portfolio/refresh clears each league's provider payload
   caches directly (Sleeper / ESPN / Yahoo / Fleaflicker), the way
   /api/refresh-league does, instead of relying on the kicked
   background rebuild to clear them indirectly. Fail-soft per league.
"""
import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_ROOT = Path(__file__).parent.parent


# ── 1. Prospects market columns ─────────────────────────────────────

def _row(**kw):
    d = {
        "player_id": "p1", "name": "Future Star", "position": "WR",
        "school": "State U", "overall_rank": 1, "position_rank": 1,
        "prospect_score": 98.2,
        "percentiles": {"production": 90, "efficiency": 88,
                        "breakout": 85},
        "has_value": False, "value": None, "sf_value": None,
        "avg_pick": None, "sf_avg_pick": None,
    }
    d.update(kw)
    return d


class TestSsrRowMarketGates:
    def test_no_data_class_renders_no_pair_cells(self):
        from dashboard_services.pages import rookies_page as rp
        html = rp._rk_board_row_html(_row(), show_value=False,
                                     show_adp=False)
        assert "pr-val" not in html
        assert "pr-adp" not in html
        assert "rk-pair-num dash" not in html

    def test_data_class_keeps_pair_cells_and_dashes(self):
        from dashboard_services.pages import rookies_page as rp
        html = rp._rk_board_row_html(_row(), show_value=True,
                                     show_adp=True)
        assert "pr-val" in html
        assert "pr-adp" in html
        # A row without a fact still dashes inside a kept column.
        assert "rk-pair-num dash" in html

    def test_data_row_renders_numbers(self):
        from dashboard_services.pages import rookies_page as rp
        html = rp._rk_board_row_html(
            _row(has_value=True, value=402, sf_value=486,
                 avg_pick=3.5, sf_avg_pick=2.5),
            show_value=True, show_adp=True)
        assert "486" in html and "402" in html
        assert "rk-pair-num dash" not in html


class TestSsrBoardGate:
    @pytest.fixture(autouse=True)
    def _clean_ssr_cache(self):
        from dashboard_services.pages import rookies_page as rp
        rp._ssr_cache.clear()
        yield
        rp._ssr_cache.clear()

    def _ssr_with_rows(self, monkeypatch, rows):
        from dashboard_services.pages import rookies_page as rp
        monkeypatch.setattr(
            "data_building.rookie_pipeline.pipeline."
            "get_active_rookie_class", lambda: 2027)
        monkeypatch.setattr(
            "dashboard_services.rookie_api.get_board_rows",
            lambda year: rows)
        return rp._prospects_ssr()

    def test_no_data_class_omits_both_columns(self, monkeypatch):
        rows = [_row(player_id=f"p{i}", overall_rank=i + 1)
                for i in range(3)]
        rows_html, shown, featured_total, total = self._ssr_with_rows(
            monkeypatch, rows)
        assert total == 3 and shown == 3
        assert "pr-val" not in rows_html
        assert "pr-adp" not in rows_html
        assert "rk-pair-num dash" not in rows_html
        from dashboard_services.pages import rookies_page as rp
        assert rp._ssr_cache["mkt"] == (False, False)

    def test_class_with_data_keeps_both_columns(self, monkeypatch):
        rows = [_row(has_value=True, value=402, sf_value=486,
                     avg_pick=3.5, sf_avg_pick=2.5)]
        rows_html, shown, featured_total, total = self._ssr_with_rows(
            monkeypatch, rows)
        assert "pr-val" in rows_html and "486" in rows_html
        assert "pr-adp" in rows_html
        from dashboard_services.pages import rookies_page as rp
        assert rp._ssr_cache["mkt"] == (True, True)

    def test_value_only_class_keeps_only_value(self, monkeypatch):
        rows = [_row(has_value=True, value=402, sf_value=486)]
        rows_html, *_ = self._ssr_with_rows(monkeypatch, rows)
        assert "pr-val" in rows_html
        assert "pr-adp" not in rows_html


def test_client_row_builder_gates_pair_cells():
    src = (_ROOT / "static" / "prospects.js").read_text()
    start = src.index("function rkBoardRow")
    end = src.index("function rkBandDivider")
    body = src[start:end]
    assert "rkBoardHasValue() ? rkValuePairCell(r) : ''" in body
    assert "rkBoardHasAdp() ? rkAdpPairCell(r) : ''" in body


# ── 2. /rankings redirect ───────────────────────────────────────────

def test_bare_rankings_redirects_301_to_dynasty():
    from flask import Flask
    import routes.seo_pages_bp as seo
    app = Flask(__name__)
    app.register_blueprint(seo.seo_pages_bp)
    client = app.test_client()
    resp = client.get("/rankings")
    assert resp.status_code == 301
    assert resp.headers["Location"].endswith("/rankings/dynasty")
    rules = {r.rule for r in app.url_map.iter_rules()}
    assert "/rankings/dynasty" in rules


# ── 3. Portfolio refresh provider clearing ──────────────────────────

@pytest.fixture(autouse=True)
def _isolate_dashboard_cache():
    try:
        import app as appmod
    except ImportError:
        yield
        return
    appmod.DASHBOARD_CACHE.clear()
    yield
    appmod.DASHBOARD_CACHE.clear()


def _membership(platform, league_id):
    return {"platform": platform, "league_id": league_id,
            "season": 2026, "name": f"League {league_id}"}


_PLATFORMS = ("sleeper", "espn", "yahoo", "fleaflicker")


def _wire_portfolio(monkeypatch):
    import routes.user_pages_bp as pages
    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_account_leagues",
        lambda *a, **k: [_membership(p, f"{p}-1") for p in _PLATFORMS])
    kicks = []
    monkeypatch.setattr(
        pages, "_kick_summary_refresh",
        lambda account_id, membership: kicks.append(
            membership["league_id"]))
    return pages, kicks


def _sign_in(client):
    with client.session_transaction() as sess:
        sess["account_id"] = 7


def _patch_clearers(monkeypatch, calls, fail_platform=None):
    def _mk(name):
        def _clear(*a, **k):
            calls.append((name, a))
            if name == fail_platform:
                raise RuntimeError("clearer boom")
        return _clear
    monkeypatch.setattr(
        "utils.utils.clear_league_provider_cache_for_league",
        _mk("sleeper"))
    monkeypatch.setattr(
        "dashboard_services.providers.espn_api."
        "clear_espn_league_caches", _mk("espn"))
    monkeypatch.setattr(
        "dashboard_services.providers.yahoo_api."
        "clear_yahoo_league_caches", _mk("yahoo"))
    monkeypatch.setattr(
        "dashboard_services.providers.fleaflicker_api."
        "clear_fleaflicker_league_caches", _mk("fleaflicker"))


def _post_all_platforms(client):
    return client.post("/api/portfolio/refresh", json={"leagues": [
        {"platform": p, "league_id": f"{p}-1", "season": 2026}
        for p in _PLATFORMS]})


def test_portfolio_refresh_clears_each_platform(offline_client,
                                                monkeypatch):
    _pages, kicks = _wire_portfolio(monkeypatch)
    _sign_in(offline_client)
    calls = []
    _patch_clearers(monkeypatch, calls)
    resp = _post_all_platforms(offline_client)
    assert resp.status_code == 200
    by_platform = {name: args for name, args in calls}
    assert by_platform["sleeper"] == ("sleeper-1",)
    assert by_platform["espn"] == ("espn-1", 2026)
    assert by_platform["yahoo"] == ("yahoo-1",)
    assert by_platform["fleaflicker"] == ("fleaflicker-1", 2026)
    # Every league was still kicked for its background rebuild.
    assert sorted(kicks) == sorted(f"{p}-1" for p in _PLATFORMS)


def test_portfolio_refresh_clearer_failure_is_fail_soft(
        offline_client, monkeypatch):
    _pages, kicks = _wire_portfolio(monkeypatch)
    _sign_in(offline_client)
    calls = []
    _patch_clearers(monkeypatch, calls, fail_platform="yahoo")
    resp = _post_all_platforms(offline_client)
    assert resp.status_code == 200
    assert resp.get_json()["ok"] is True
    # The failing clearer did not stop the other leagues or the kicks.
    assert {name for name, _a in calls} == set(_PLATFORMS)
    assert sorted(kicks) == sorted(f"{p}-1" for p in _PLATFORMS)
