"""Silent-failure visibility: a failed read must never paint as empty.

Pins the failed-vs-empty distinction for the paths the Dec 14 audit
flagged: pipeline-health reads (utils.data_cache.read_health), the
player modal's completed-weeks cache (app._player_completed_weeks_cached),
the Trade Intel player-pool load, the boot minify fallbacks, and the
/api/health/pipeline surface for a corrupt health store.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- read_health

def test_read_health_missing_file_is_genuinely_empty(tmp_path):
    from utils.data_cache import read_failure_counts, read_health
    before = read_failure_counts().get("pipeline_health", 0)
    assert read_health(tmp_path) == {}
    assert read_failure_counts().get("pipeline_health", 0) == before


def test_read_health_corrupt_file_is_a_distinct_error(tmp_path, caplog):
    from utils.data_cache import (
        HEALTH_READ_ERROR_KEY,
        read_failure_counts,
        read_health,
    )
    (tmp_path / "pipeline_health.json").write_text("{not json", encoding="utf-8")
    before = read_failure_counts().get("pipeline_health", 0)
    with caplog.at_level("WARNING"):
        data = read_health(tmp_path)
    assert data.get(HEALTH_READ_ERROR_KEY) == "pipeline_health_unreadable"
    assert read_failure_counts().get("pipeline_health", 0) == before + 1
    assert any("pipeline-health" in r.message for r in caplog.records
               if r.levelname == "WARNING")


def test_read_health_non_dict_payload_is_an_error(tmp_path):
    from utils.data_cache import HEALTH_READ_ERROR_KEY, read_health
    (tmp_path / "pipeline_health.json").write_text("[1, 2]", encoding="utf-8")
    assert HEALTH_READ_ERROR_KEY in read_health(tmp_path)


def test_read_health_valid_file_round_trips(tmp_path):
    from utils.data_cache import read_health, write_step_health
    write_step_health("step_a", "ok", at="2026-12-14T00:00:00+00:00",
                      cache_dir=tmp_path)
    data = read_health(tmp_path)
    assert data["step_a"]["status"] == "ok"


def test_health_pipeline_endpoint_reports_corrupt_store(
        offline_client, monkeypatch, tmp_path):
    monkeypatch.setenv("ADMIN_SECRET", "s3cret")
    monkeypatch.setattr("utils.paths.CACHE_DIR", tmp_path)
    headers = {"X-Admin-Secret": "s3cret"}
    resp = offline_client.get("/api/health/pipeline", headers=headers)
    assert resp.status_code == 200
    assert resp.get_json() == {}
    (tmp_path / "pipeline_health.json").write_text("{broken", encoding="utf-8")
    resp = offline_client.get("/api/health/pipeline", headers=headers)
    assert resp.status_code == 503
    assert resp.get_json()["error"] == "pipeline_health_unreadable"


# ------------------------------------------------------- completed-weeks cache

def test_completed_weeks_failure_returns_none_not_empty(monkeypatch, caplog):
    import app
    import utils.season_qualification as sq

    monkeypatch.setattr(app, "_pd_aux_cache_active", lambda: False)

    def _boom(pid, season):
        raise RuntimeError("schedule load exploded")

    monkeypatch.setattr(sq, "player_completed_weeks", _boom)
    before = app._COMPLETED_WEEKS_FAILURES.get("compute", 0)
    with caplog.at_level("WARNING"):
        assert app._player_completed_weeks_cached("123", 2026) is None
    assert app._COMPLETED_WEEKS_FAILURES.get("compute", 0) == before + 1
    assert any("completed-weeks" in r.message for r in caplog.records
               if r.levelname == "WARNING")


def test_completed_weeks_empty_success_is_empty_tuple(monkeypatch):
    import app
    import utils.season_qualification as sq

    monkeypatch.setattr(app, "_pd_aux_cache_active", lambda: False)
    monkeypatch.setattr(sq, "player_completed_weeks", lambda pid, season: [])
    result = app._player_completed_weeks_cached("456", 2026)
    assert result == ()
    assert result is not None


# ------------------------------------------------------------ trade intel page

def test_trade_intel_pool_failure_is_distinct_from_no_matches():
    src = (ROOT / "dashboard_services" / "pages" / "trade_intel_page.py"
           ).read_text(encoding="utf-8")
    # The old silent swallow is gone; failure is flagged and messaged.
    assert "_allPlayers = [];" not in src
    assert "_playersLoadFailed" in src
    assert "Player list could not load." in src
    # A genuinely empty result set still says "No players found."
    assert "No players found." in src
    # Non-OK HTTP responses count as failures, not as empty pools.
    assert "if (!res.ok) throw" in src


# ------------------------------------------------------------- minify fallback

def test_minify_fallbacks_log_at_warning():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    for label in ("[app.js] minify unavailable", "[public.js] minify unavailable",
                  "[app-features.js] minify unavailable",
                  "[dashboard.css] minify unavailable"):
        assert f'logger.warning("{label}' in src
        assert f'logger.info("{label}' not in src
    # The sanity-decline paths (minifier ran but output was rejected) warn too.
    assert "minify declined / sanity check failed" in src


# ------------------------------------------------------- portfolio cache scope

def test_portfolio_actions_cache_hits_advertise_their_ttl():
    src = (ROOT / "routes" / "user_pages_bp.py").read_text(encoding="utf-8")
    assert "_actions_cache_hit_response" in src
    assert '"X-Actions-Cache"' in src
    assert "private, max-age=" in src
