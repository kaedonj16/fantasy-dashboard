"""Pins for the 2026-12-08 site-improvement fix.

The dynasty trade value chart was the one values surface with no dated
"Updated" stamp: every sibling board shows when its data refreshed
(dynasty hub "Last updated <date>", ROS "Updated <date>", top movers
"Updated <date> · refreshed daily"), while the chart only claimed its
values are "refreshed daily". The stamp now derives from the value data
itself: the newest player_values.last_updated across the rows the page
serves (that column is stamped NOW() by the daily value build),
formatted "%B %d, %Y" like the siblings. No timestamp in the data means
no stamp, never a render-time date standing in for data freshness.
"""
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("flask")

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
SEO = (ROOT / "routes" / "seo_pages_bp.py").read_text(encoding="utf-8")


# ── Derivation: the stamp is the data's build date ──────────────────────────

def _label(rows):
    from routes.seo_pages_bp import _value_table_updated_label
    return _value_table_updated_label(rows)


def test_label_uses_newest_row_timestamp():
    rows = [
        {"last_updated": datetime(2026, 12, 5, 4, 0)},
        {"last_updated": datetime(2026, 12, 8, 4, 30)},
        {"last_updated": datetime(2026, 12, 7, 23, 59)},
    ]
    assert _label(rows) == "December 08, 2026"


def test_label_accepts_iso_strings_and_aware_datetimes():
    assert _label([{"last_updated": "2026-12-08 04:30:00"}]) == "December 08, 2026"
    assert _label([{"last_updated": "2026-12-08T04:30:00+00:00"}]) == "December 08, 2026"
    aware = datetime(2026, 12, 8, 4, 30, tzinfo=timezone.utc)
    assert _label([{"last_updated": aware}]) == "December 08, 2026"


def test_label_ignores_unusable_rows_and_still_finds_the_date():
    rows = [{"name": "No Stamp"}, {"last_updated": None},
            {"last_updated": "not a date"}, "not-a-dict",
            {"last_updated": datetime(2026, 12, 8, 4, 30)}]
    assert _label(rows) == "December 08, 2026"


def test_label_fails_soft_without_timestamps():
    assert _label([]) is None
    assert _label(None) is None
    assert _label([{"name": "No Stamp"}]) is None
    assert _label([{"last_updated": None}]) is None
    assert _label([{"last_updated": "not a date"}]) is None


# ── Route wiring: the chart passes the derived label through ────────────────

def test_chart_route_passes_data_derived_label(monkeypatch):
    import routes.seo_pages_bp as seo

    captured = {}

    def fake_page_players(*args, **kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setattr(seo, "page_players", fake_page_players)
    monkeypatch.setattr(
        seo, "get_model_value_table_cached",
        lambda: [{"last_updated": datetime(2026, 12, 8, 4, 30)}],
    )
    assert seo.dynasty_trade_value_chart() == "ok"
    assert captured["_updated_label"] == "December 08, 2026"
    # The meta description carries the same data-derived full date.
    assert "Updated December 08, 2026" in captured["_desc"]


def test_chart_route_fails_soft_without_timestamps(monkeypatch):
    import routes.seo_pages_bp as seo

    captured = {}
    monkeypatch.setattr(seo, "page_players",
                        lambda *a, **k: captured.update(k) or "ok")
    monkeypatch.setattr(seo, "get_model_value_table_cached",
                        lambda: [{"name": "No Stamp"}])
    assert seo.dynasty_trade_value_chart() == "ok"
    assert captured["_updated_label"] is None


def test_chart_route_survives_value_table_failure(monkeypatch):
    import routes.seo_pages_bp as seo

    captured = {}
    monkeypatch.setattr(seo, "page_players",
                        lambda *a, **k: captured.update(k) or "ok")

    def boom():
        raise RuntimeError("db down")

    monkeypatch.setattr(seo, "get_model_value_table_cached", boom)
    assert seo.dynasty_trade_value_chart() == "ok"
    assert captured["_updated_label"] is None


# ── Render + source contracts ───────────────────────────────────────────────

def test_route_derives_stamp_from_the_value_table():
    assert "_value_table_updated_label(get_model_value_table_cached())" in SEO
    assert '_updated_label=updated_label' in SEO
    # The stamp format matches the sibling boards' full-date form.
    assert 'strftime("%B %d, %Y")' in SEO


def test_page_players_renders_stamp_under_chart_h1():
    assert "_updated_label: str | None = None" in APP
    assert "Updated {html.escape(_updated_label)}" in APP
    # The stamp rides the chart H1 block, in the subtitle slot under the
    # title, and only when a label was passed.
    h1_block = APP.split('if _canonical == "/dynasty-trade-value-chart":', 1)[1]
    h1_block = h1_block.split('body_html = body_html.replace(', 1)[0]
    assert "Dynasty Trade Value Chart</h1>{_stamp}" in h1_block
    assert 'if _updated_label else ""' in h1_block


def test_stamp_copy_has_no_em_dash():
    assert "Updated {html.escape(_updated_label)}" in APP
    assert "Updated \u2014" not in APP
