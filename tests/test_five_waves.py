"""Source contracts for the five-wave audit follow-through."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_trade_outcome_flags_nearest_board():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    ttv = (ROOT / "dashboard_services" / "trade_time_values.py").read_text(encoding="utf-8")
    assert "def get_or_persist_trade_value_meta" in ttv
    assert '"then_estimated"' in app
    assert "Approximate (nearest board)." in js


def test_prospects_paused_banner_with_rows():
    page = (ROOT / "dashboard_services" / "pages" / "rookies_page.py").read_text(encoding="utf-8")
    api = (ROOT / "dashboard_services" / "rookie_api.py").read_text(encoding="utf-8")
    assert "rkPausedBanner" in page
    assert 'payload["last_updated"]' in api


def test_schedule_idp_and_wednesday_copy():
    sched = (ROOT / "dashboard_services" / "pages" / "schedule_page.py").read_text(encoding="utf-8")
    # Unified page-head: the explainer prose is gone; the sub is the
    # season context line only.
    assert "Ratings rebuild on Wednesdays in-season" not in sched
    assert '<p class="page-head-sub">__SEASON__ season</p>' in sched


def test_keeper_mfl_banner():
    html = (ROOT / "dashboard_services" / "pages" / "_keeper_render.py").read_text(encoding="utf-8")
    assert "MFL draft rounds are not auto-imported" in html
    # R02.2: auction $ can import when providers expose amounts.
    assert "Auction $ paid was imported" in html or "enter auction $ paid" in html


def test_compare_does_not_call_am_a_pro_feature():
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "Advanced metrics are a PRO feature" not in js
    # The compare still carries the Start/Sit tab content.
    assert "What drives the score" in js
