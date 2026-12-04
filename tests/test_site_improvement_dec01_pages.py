"""Rendered-page pins for the 2026-12-01 site-improvement fixes.

Renders the real pages through the offline client (same pattern as
test_site_improvement_nov17_pages.py): /faq carries the scoped read-only
answer and the Autopilot entry, /pricing carries the pilot-framed
Autopilot line, /support renders brand icons instead of emojis,
/sitemap.xml lists /metrics, and /metrics serves a dated title, a
page-specific meta description, and an H1.

Skipped when Flask/pandas aren't installed; runs in CI with the full stack.
"""
import re
from urllib.parse import urlparse
import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u25B6]")


def _page(client, path):
    r = client.get(path)
    assert r.status_code == 200, f"{path} -> {r.status_code}"
    return r.get_data(as_text=True)


def _text(client, path):
    # Page bodies wrap copy across source lines; collapse whitespace so
    # phrase assertions match the rendered text, not the source layout.
    return " ".join(_page(client, path).split())


def test_faq_scopes_read_only_and_explains_autopilot(offline_client):
    body = _text(offline_client, "/faq")
    assert "By default, no. The dashboard is read-only" in body
    assert "The one exception is Autopilot" in body
    assert "What is Autopilot?" in body
    assert "sets your ESPN lineup for you" in body
    assert "Off, Approve, or Auto" in body
    # The old flat denial is gone from both the accordion and the JSON-LD.
    assert "No. The dashboard is read-only. It just reads public data" not in body


def test_pricing_names_autopilot(offline_client):
    body = _text(offline_client, "/pricing")
    assert "Autopilot (pilot)" not in body
    assert "included with PRO for ESPN leagues" in body
    assert "currently rolling out to pilot leagues" not in body


def test_support_uses_brand_icons_not_emojis(offline_client):
    html = _page(offline_client, "/support")
    # The old emoji pills are gone (scoped to the pills: the surrounding
    # app shell is shared chrome, not this page's UI copy).
    for old in ("▶️ YouTube", "🎮 Twitch", "🐦 Twitter/X"):
        assert old not in html
    section = html.split("Follow & Subscribe")[1].split("highlight-box")[0]
    assert not _EMOJI.search(section)
    for img in ("youtube-brands-solid.png", "twitch-brands-solid.png",
                "x-twitter-brands-solid.png"):
        assert img in section


def test_sitemap_lists_metrics(offline_client):
    xml = _page(offline_client, "/sitemap.xml")
    root = ET.fromstring(xml)
    ns = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
    paths = [urlparse(node.text).path or "/" for node in root.iter(f"{ns}loc")]
    assert "/metrics" in paths


def test_metrics_shell_matches_sibling_boards(offline_client):
    html = _page(offline_client, "/metrics")
    # Dated, branded title (offline NFL state pins the 2026 season).
    assert "<title>Advanced Metrics 2026 | BR Fantasy</title>" in html
    # Page-specific dated meta description, not the site-wide boilerplate.
    match = re.search(r'<meta name="description" content="([^"]+)"', html)
    assert match, "/metrics is missing a meta description"
    desc = match.group(1)
    assert desc.startswith("Advanced fantasy football metrics updated")
    assert "free fantasy football toolkit" not in desc
    # The page has a real H1 now.
    assert '<h1 class="am-cmd-title">Advanced Metrics</h1>' in html
