"""Tests for the runtime-index tripwire + ops email alert in startup_warmup.

The tripwire (added alongside PR #3845's log-only version) checks at boot
that the cache/ index files the web process reads actually shipped in the
container -- on 2026-12-20 they did not, and player names silently
degraded to raw IDs. A missing file now also sends ONE ops email per
process boot, except players_index.json when a fresh DB snapshot covers
it (the web reads the snapshot first, so names do not degrade).
"""
import pytest

import dashboard_services.startup_warmup as sw


@pytest.fixture(autouse=True)
def reset_alert_flag():
    sw._INDEX_ALERT_ATTEMPTED = False
    yield
    sw._INDEX_ALERT_ATTEMPTED = False


@pytest.fixture()
def fake_send(monkeypatch):
    calls = []

    class _Result:
        ok = True
        error = None

    def _send(**kwargs):
        calls.append(kwargs)
        return _Result()

    monkeypatch.setattr("utils.email.send_email", _send)
    monkeypatch.setenv("OPS_ALERT_EMAIL", "ops@example.com")
    return calls


def test_missing_files_alert_fires_exactly_once(fake_send, monkeypatch):
    monkeypatch.setattr(
        sw, "missing_runtime_index_files",
        lambda cache_dir=None: ["players_index.json", "teams_index.json"],
    )
    monkeypatch.setattr(sw, "_players_index_covered_by_db", lambda: False)

    assert sw.check_runtime_index_files() == [
        "players_index.json", "teams_index.json",
    ]
    assert sw.check_runtime_index_files() == [
        "players_index.json", "teams_index.json",
    ]
    assert len(fake_send) == 1
    assert fake_send[0]["to"] == "ops@example.com"
    assert "players_index.json" in fake_send[0]["text"]
    assert "teams_index.json" in fake_send[0]["text"]


def test_healthy_boot_never_alerts(fake_send, monkeypatch):
    monkeypatch.setattr(
        sw, "missing_runtime_index_files", lambda cache_dir=None: []
    )
    assert sw.check_runtime_index_files() == []
    assert fake_send == []


def test_db_covered_players_index_does_not_alert(fake_send, monkeypatch):
    monkeypatch.setattr(
        sw, "missing_runtime_index_files",
        lambda cache_dir=None: ["players_index.json"],
    )
    monkeypatch.setattr(sw, "_players_index_covered_by_db", lambda: True)
    assert sw.check_runtime_index_files() == ["players_index.json"]
    assert fake_send == []


def test_no_recipient_means_no_send_attempt_crash(monkeypatch):
    monkeypatch.delenv("OPS_ALERT_EMAIL", raising=False)
    monkeypatch.delenv("BREAKOUT_REPORT_EMAIL", raising=False)
    monkeypatch.delenv("EMAIL_USER", raising=False)
    monkeypatch.setattr(
        sw, "missing_runtime_index_files",
        lambda cache_dir=None: ["teams_index.json"],
    )
    # Must not raise even though nothing can be sent.
    assert sw.check_runtime_index_files() == ["teams_index.json"]


def test_missing_runtime_index_files_against_real_dir(tmp_path):
    (tmp_path / "players_index.json").write_text("{}")
    (tmp_path / "teams_index.json").write_text("{}")
    missing = sw.missing_runtime_index_files(cache_dir=tmp_path)
    assert "players_index.json" not in missing
    assert "teams_index.json" not in missing
    assert "players_index_relevant.json" in missing
    assert "idp_players_index.json" in missing
    assert "value_scale_1qb.json" in missing
