"""Guides Latest strip: weekly editions expire once their week passes.

The /guides Latest strip led with the newest frozen Panic Meter
board (Week 16) while the live NFL state was already Week 17, and
static weekly editions (a week number in the slug) had no expiry at
all. A weekly edition is now eligible for Latest only while its week
is the live NFL week (season/week from the same Sleeper state the
site reads elsewhere); once the week passes, the lead falls to the
newest non-expired article. Expired weeklies still render in their
category section, and unknown NFL state expires nothing.
"""

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


def _html(client, path):
    r = client.get(path)
    assert r.status_code == 200, f"{path} -> {r.status_code}"
    return r.get_data(as_text=True)


def _latest_segment(html: str) -> str:
    start = html.index('<div class="guide-cathead"><h3>Latest</h3>')
    nxt = html.find('<div class="guide-cathead">', start + 1)
    return html[start:nxt if nxt != -1 else len(html)]


# ── The expiry predicate ─────────────────────────────────────────────────────

def test_expiry_compares_edition_week_to_live_nfl_week():
    from routes.public_bp import _weekly_edition_expired

    # Last week's edition in the current season: expired.
    assert _weekly_edition_expired(2026, 16, 2026, 17) is True
    # The current week's edition: still eligible.
    assert _weekly_edition_expired(2026, 17, 2026, 17) is False
    # A future week (state lagging the board): not expired.
    assert _weekly_edition_expired(2026, 18, 2026, 17) is False
    # Any edition from an older season is past, whatever its week.
    assert _weekly_edition_expired(2025, 16, 2026, 1) is True
    # Unknown live state never expires anything (fail open).
    assert _weekly_edition_expired(2026, 16, None, None) is False
    assert _weekly_edition_expired(2026, 16, 2026, None) is False
    assert _weekly_edition_expired(2026, None, 2026, 17) is False


def test_weekly_edition_parsed_from_slug_and_published_date():
    from routes.public_bp import _guide_weekly_edition

    assert _guide_weekly_edition("panic-meter-week-9") == (2026, 9)
    assert _guide_weekly_edition("trade-windows-week-7") == (2026, 7)
    # Not weekly editions: no trailing week number in the slug.
    assert _guide_weekly_edition("dynasty-offseason-calendar") is None
    assert _guide_weekly_edition("panic-meter-when-to-worry") is None


# ── The index ────────────────────────────────────────────────────────────────

_WEEKLY_ORDER = [
    "panic-meter-week-9",          # published 2026-11-09, Weekly Decisions
    "dynasty-rebuild-strategy",    # published 2026-10-02
    "contending-in-dynasty",       # published 2026-10-02
    "te-premium-leagues",          # published 2026-10-02
]


def test_weekly_edition_leads_latest_during_its_own_week(
        offline_client, monkeypatch):
    import routes.public_bp as public_bp

    monkeypatch.setattr(public_bp, "_GUIDE_ORDER", _WEEKLY_ORDER)
    monkeypatch.setattr(public_bp, "_nfl_season_week", lambda: (2026, 9))
    html = _html(offline_client, "/guides")
    assert 'href="/guides/panic-meter-week-9"' in _latest_segment(html)


def test_weekly_edition_expires_from_latest_once_its_week_passes(
        offline_client, monkeypatch):
    import routes.public_bp as public_bp

    monkeypatch.setattr(public_bp, "_GUIDE_ORDER", _WEEKLY_ORDER)
    monkeypatch.setattr(public_bp, "_nfl_season_week", lambda: (2026, 17))
    html = _html(offline_client, "/guides")
    latest = _latest_segment(html)
    # Out of Latest, lead falls to the newest non-expired article...
    assert 'href="/guides/panic-meter-week-9"' not in latest
    assert 'href="/guides/dynasty-rebuild-strategy"' in latest
    # ...but the edition is still on the index, in its category.
    assert html.count('href="/guides/panic-meter-week-9"') == 1
    weekly_at = html.index('<div class="guide-cathead"><h3>Weekly Decisions</h3>')
    assert 'href="/guides/panic-meter-week-9"' in html[weekly_at:]


def test_january_lead_is_the_offseason_calendar(offline_client, monkeypatch):
    import routes.public_bp as public_bp

    # The real January state: NFL Week 17, so the Week 16 Panic Meter
    # edition is last week's and the newest non-expired article (the
    # Dec 24 Dynasty Offseason Calendar) leads the strip.
    monkeypatch.setattr(public_bp, "_nfl_season_week", lambda: (2026, 17))
    html = _html(offline_client, "/guides")
    latest = _latest_segment(html)
    first_card = latest.index('class="guide-card"')
    assert 'href="/guides/dynasty-offseason-calendar"' in latest[first_card:]
    lead_href_at = latest.index('href="/guides/', first_card)
    assert latest[lead_href_at:].startswith(
        'href="/guides/dynasty-offseason-calendar"')
