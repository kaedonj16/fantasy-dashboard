"""Tests for the runtime index-file tripwire in startup_warmup.

On 2026-12-20 the Hetzner Docker image silently shipped without cache/
(.dockerignore excluded it), so players_index.json and friends were missing
in the container and player names degraded to raw provider IDs site-wide.
The guard in dashboard_services.startup_warmup checks for the five index
files at worker warmup and logs a loud warning per missing file. Contract:
it names every missing file, returns [] when all are present, the committed
repo actually ships the files, and the check never breaks warmup.
"""
import logging

import dashboard_services.startup_warmup as sw


def test_missing_files_reported_by_name(tmp_path):
    (tmp_path / "players_index.json").write_text("{}")
    missing = sw.missing_runtime_index_files(tmp_path)
    assert "players_index.json" not in missing
    for name in (
        "players_index_relevant.json",
        "idp_players_index.json",
        "teams_index.json",
        "value_scale_1qb.json",
    ):
        assert name in missing


def test_all_present_returns_empty(tmp_path):
    for name in sw._RUNTIME_INDEX_FILES:
        (tmp_path / name).write_text("{}")
    assert sw.missing_runtime_index_files(tmp_path) == []


def test_empty_dir_reports_every_file(tmp_path):
    assert sw.missing_runtime_index_files(tmp_path) == list(
        sw._RUNTIME_INDEX_FILES
    )


def test_check_logs_a_warning_per_missing_file(monkeypatch, caplog):
    monkeypatch.setattr(
        sw,
        "missing_runtime_index_files",
        lambda: ["players_index.json", "teams_index.json"],
    )
    with caplog.at_level(logging.WARNING, logger=sw.logger.name):
        missing = sw.check_runtime_index_files()
    assert missing == ["players_index.json", "teams_index.json"]
    warned = [r.getMessage() for r in caplog.records]
    assert any("players_index.json" in m for m in warned)
    assert any("teams_index.json" in m for m in warned)


def test_check_never_raises_when_scan_fails(monkeypatch):
    def _boom():
        raise RuntimeError("scan exploded")

    monkeypatch.setattr(sw, "missing_runtime_index_files", _boom)
    assert sw.check_runtime_index_files() == []


def test_committed_repo_ships_every_index_file():
    # The regression this guards: the files must exist in the repo checkout
    # (and therefore in the Docker image / persistent cache volume).
    assert sw.missing_runtime_index_files() == []
