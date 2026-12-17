"""Pinning tests for the gzipped Sleeper weekly-stats cache.

Shipped historical seasons in cache/sleeper_stats/ are stored as minified
.json.gz (the plain files were ~99 MB); runtime-fetched weeks are still
written as plain .json. Every production reader must handle the mixed
directory: read_json sniffs gzip content, glob_json_files matches both
extensions, resolve_json_path finds whichever variant exists, and
fetch_week_stats serves a shipped .gz without refetching or rewriting it.
"""
from __future__ import annotations

import gzip
import io
import json
import os
from pathlib import Path

import pytest

# Importing the utils chain pulls pandas; skip cleanly in the lint-only shard.
pytest.importorskip("pandas")
pytest.importorskip("flask")

from utils import data_cache

PAYLOAD = {"8112": {"rec": 5, "rec_yd": 62}, "9509": {"rush_att": 11, "rush_yd": 40}}


def _write_plain(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _write_gz(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=0) as fh:
        fh.write(json.dumps(obj, separators=(",", ":")).encode("utf-8"))
    path.write_bytes(buf.getvalue())


def test_read_json_reads_plain_and_gz(tmp_path):
    plain = tmp_path / "a.json"
    _write_plain(plain, PAYLOAD)
    assert data_cache.read_json(str(plain)) == PAYLOAD

    gz = tmp_path / "b.json.gz"
    _write_gz(gz, PAYLOAD)
    assert data_cache.read_json(str(gz)) == PAYLOAD


def test_read_json_sniffs_content_not_extension(tmp_path):
    # A gzipped body under a plain .json name (mixed-format directory
    # robustness) still parses.
    p = tmp_path / "sleeper_stats_s2025_w1.json"
    _write_gz(p, PAYLOAD)
    assert data_cache.read_json(str(p)) == PAYLOAD


def test_read_json_missing_returns_none(tmp_path):
    assert data_cache.read_json(str(tmp_path / "nope.json")) is None
    assert data_cache.read_json_cached(str(tmp_path / "nope.json.gz")) is None


def test_read_json_cached_reads_gz(tmp_path):
    gz = tmp_path / "c.json.gz"
    _write_gz(gz, PAYLOAD)
    assert data_cache.read_json_cached(str(gz)) == PAYLOAD


def test_resolve_json_path_prefers_plain_then_gz(tmp_path):
    plain = tmp_path / "sleeper_stats_s2024_w3.json"
    assert data_cache.resolve_json_path(str(plain)) == str(plain)  # neither exists
    _write_gz(tmp_path / "sleeper_stats_s2024_w3.json.gz", PAYLOAD)
    assert data_cache.resolve_json_path(str(plain)).endswith(".json.gz")
    _write_plain(plain, PAYLOAD)
    assert data_cache.resolve_json_path(str(plain)) == str(plain)  # plain wins


def test_glob_json_files_matches_both_extensions(tmp_path):
    _write_plain(tmp_path / "sleeper_stats_s2025_w1.json", PAYLOAD)
    _write_gz(tmp_path / "sleeper_stats_s2025_w2.json.gz", PAYLOAD)
    _write_plain(tmp_path / "unrelated.json", PAYLOAD)
    pattern = str(tmp_path / "sleeper_stats_s2025_w*.json")
    found = sorted(os.path.basename(p) for p in data_cache.glob_json_files(pattern))
    assert found == ["sleeper_stats_s2025_w1.json", "sleeper_stats_s2025_w2.json.gz"]


def test_glob_json_files_non_json_pattern_unchanged(tmp_path):
    _write_plain(tmp_path / "x.txt.json", PAYLOAD)
    (tmp_path / "y.txt").write_text("hi")
    found = data_cache.glob_json_files(str(tmp_path / "*.txt"))
    assert [os.path.basename(p) for p in found] == ["y.txt"]


bulk = pytest.importorskip("data_building.external_data.sleeper_bulk_stats")


def test_fetch_week_stats_serves_shipped_gz_without_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(bulk, "CACHE_DIR", tmp_path)
    gz = tmp_path / "sleeper_stats" / "sleeper_stats_s2024_w5.json.gz"
    _write_gz(gz, PAYLOAD)

    def _boom(*a, **k):
        raise AssertionError("a shipped .gz week must not trigger a fetch")

    monkeypatch.setattr(bulk.requests, "get", _boom)
    assert bulk.fetch_week_stats(2024, 5) == PAYLOAD
    # The runtime writer must not materialise a plain copy next to the .gz.
    assert not (tmp_path / "sleeper_stats" / "sleeper_stats_s2024_w5.json").exists()


def test_fetch_week_stats_still_writes_plain_on_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(bulk, "CACHE_DIR", tmp_path)

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return PAYLOAD

    monkeypatch.setattr(bulk.requests, "get", lambda *a, **k: _Resp())
    assert bulk.fetch_week_stats(2026, 1) == PAYLOAD
    plain = tmp_path / "sleeper_stats" / "sleeper_stats_s2026_w1.json"
    assert plain.exists()
    assert json.loads(plain.read_text(encoding="utf-8")) == PAYLOAD


live_stats = pytest.importorskip("utils.live_stats")


def test_sleeper_week_stats_path_finds_gz(tmp_path, monkeypatch):
    monkeypatch.setattr(data_cache, "CACHE_DIR", tmp_path)
    gz = tmp_path / "sleeper_stats" / "sleeper_stats_s2023_w7.json.gz"
    _write_gz(gz, PAYLOAD)
    found = live_stats.sleeper_week_stats_path(2023, 7)
    assert found is not None and found.endswith(".json.gz")
    assert live_stats.load_sleeper_week_stats(2023, 7) == PAYLOAD


appmod = pytest.importorskip("app")


def test_week_stat_index_rows_reads_gz(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "CACHE_DIR", str(tmp_path))
    gz = tmp_path / "sleeper_stats" / "sleeper_stats_s2025_w1.json.gz"
    _write_gz(gz, {"101": {"gp": 1.0, "off_snp": 30, "pass_yd": 250, "pass_td": 2}})
    appmod._WEEK_STAT_INDEX.clear()
    rows = appmod._week_stat_index_rows(2025, 1)
    assert rows.get("101", {}).get("pass_yd") == 250


def test_sleeper_week_cache_populated_accepts_gz(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "CACHE_DIR", str(tmp_path))
    assert appmod._sleeper_week_cache_populated(2025, 1) is False
    _write_gz(tmp_path / "sleeper_stats" / "sleeper_stats_s2025_w1.json.gz", PAYLOAD)
    assert appmod._sleeper_week_cache_populated(2025, 1) is True


def test_sleeper_stats_by_week_reads_gz_season(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(appmod, "_ensure_sleeper_week_files", lambda season: None)
    _write_gz(
        tmp_path / "sleeper_stats" / "sleeper_stats_s2025_w2.json.gz",
        {"101": {"gp": 1.0, "off_snp": 30, "rec": 4, "rec_yd": 55}},
    )
    appmod._WEEK_STAT_INDEX.clear()
    out = appmod._sleeper_stats_by_week("101", 2025)
    assert out.get(2, {}).get("rec_yd") == 55
