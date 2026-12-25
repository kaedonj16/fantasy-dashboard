"""Player trade-value page discovery (2026-12-25).

The /player/<slug>/trade-value pages were orphaned: the sitemap listed
zero of them, the dynasty trade value chart's served HTML linked zero
of them (the server-rendered rankings boards link every row), and the
pages themselves carried noindex. These tests pin the fix:

- /sitemap.xml emits one /player/<slug>/trade-value URL per entry in
  the player slug index (the exact population the route can serve).
- The chart's server-rendered rows link player names to their
  trade-value pages with the rankings boards' rnk-player-link markup;
  other players surfaces (link_player_pages off) keep the plain name.
  (Pinned at the SSR unit level: a full chart-page render here would
  kick background builds that starve the portfolio heavy-gate test's
  shared semaphore in the full shard.)
- The served player page no longer carries noindex (the 404 path
  keeps it).

Skipped automatically when Flask/pandas aren't installed; they run in
CI where the full stack is present.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


def _html(client, path):
    r = client.get(path)
    assert r.status_code == 200, f"{path} -> {r.status_code}"
    return r.get_data(as_text=True)


def test_sitemap_emits_player_trade_value_urls(offline_client, monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "get_player_slug_index", lambda: {
        "jahmyr-gibbs": "9221",
        "jamarr-chase": "9758",
    })
    xml = _html(offline_client, "/sitemap.xml")
    assert "https://www.brfantasyfootball.com/player/jahmyr-gibbs/trade-value" in xml \
        or "/player/jahmyr-gibbs/trade-value" in xml
    assert "/player/jamarr-chase/trade-value" in xml
    # The chart itself is still listed.
    assert "/dynasty-trade-value-chart" in xml


def test_sitemap_survives_slug_index_failure(offline_client, monkeypatch):
    import app as app_module

    def _boom():
        raise RuntimeError("slug index unavailable")

    monkeypatch.setattr(app_module, "get_player_slug_index", _boom)
    xml = _html(offline_client, "/sitemap.xml")
    assert "/dynasty-trade-value-chart" in xml
    assert "/player/" not in xml


def test_chart_ssr_rows_link_player_pages(monkeypatch):
    import app as app_module

    payload = {"players": [{
        "id": "9221", "name": "Jahmyr Gibbs", "team": "DET",
        "position": "RB", "value": 1083.9, "sf_value": 1021.9,
        "ppg": 23.1, "total_pts": 300.0, "ppg_games": 13, "age": 23.7,
    }]}
    monkeypatch.setattr(app_module, "_build_league_players_payload",
                        lambda *a, **k: payload)
    monkeypatch.setattr(app_module, "_kick_player_precompute",
                        lambda *a, **k: None)

    rows, _jsonld = app_module._rankings_ssr_content(
        scoring_type="dynasty", is_sf=False, league_size=10,
        link_player_pages=True)
    assert ('<a class="rnk-player-link" '
            'href="/player/jahmyr-gibbs/trade-value">Jahmyr Gibbs</a>') in rows

    rows_plain, _ = app_module._rankings_ssr_content(
        scoring_type="dynasty", is_sf=False, league_size=10)
    assert "/player/jahmyr-gibbs/trade-value" not in rows_plain
    assert "Jahmyr Gibbs" in rows_plain


def test_player_page_is_indexable(offline_client, monkeypatch):
    import app as app_module

    # Serve a known slug through the real route with a one-player value
    # table, so the success path renders.
    table = [{
        "id": "9221", "name": "Jahmyr Gibbs", "position": "RB",
        "value": 1083.9, "sf_value": 1021.9,
        "pos_rank_label": "RB1", "sf_pos_rank_label": "RB1",
    }]
    monkeypatch.setattr(app_module, "get_model_value_table_cached",
                        lambda *a, **k: table)
    monkeypatch.setattr(app_module, "get_player_slug_index",
                        lambda: {"jahmyr-gibbs": "9221"})
    html = _html(offline_client, "/player/jahmyr-gibbs/trade-value")
    assert 'content="noindex' not in html
