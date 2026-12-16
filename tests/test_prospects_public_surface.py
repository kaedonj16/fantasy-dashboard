"""Public prospects surface + support discoverability (2026-12-14).

The /prospects board already server-rendered its top 50 rows, but a
guest landing from search got no structured data for the board, no
crawlable explanation of the ordering rule or grade bands, no Pricing
or tool links in the footer, no Contact/Support entry in the public
nav, and a /support page whose meta description promised help while
the body only covered donations. These tests pin the additions.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


def _html(client, path):
    r = client.get(path)
    assert r.status_code == 200, f"{path} -> {r.status_code}"
    return r.get_data(as_text=True)


def _fixture_rows(n=55):
    rows = []
    for i in range(1, n + 1):
        score = round(95.0 - i * 0.7, 2)
        band = "elite" if score >= 94 else "great" if score >= 90 else \
            "good" if score >= 80 else "average" if score >= 70 else "day3"
        rows.append({
            "player_id": f"FIX_{i}",
            "name": f"Fixture Player {i}",
            "position": "WR",
            "position_rank": i,
            "school": "Fixture State",
            "overall_rank": i,
            "rank_delta": 0,
            "prospect_score": score,
            "percentiles": {"production": 90, "efficiency": 80,
                            "breakout": None},
            "tag": {"label": "x", "band": band},
        })
    return rows


@pytest.fixture()
def ssr_rows(monkeypatch):
    import dashboard_services.rookie_api as rookie_api
    import dashboard_services.pages.rookies_page as rookies_page

    rows = _fixture_rows()
    monkeypatch.setattr(rookie_api, "get_board_rows", lambda year: rows)
    rookies_page._ssr_cache.clear()
    yield rows
    rookies_page._ssr_cache.clear()


# ── Structured data + method section ────────────────────────────────────────

def test_itemlist_jsonld_matches_ssr_rows(ssr_rows):
    import json

    from dashboard_services.pages.rookies_page import prospects_itemlist_jsonld

    tag = prospects_itemlist_jsonld()
    assert tag.startswith('<script type="application/ld+json">')
    payload = tag[len('<script type="application/ld+json">'):-len("</script>")]
    ld = json.loads(payload)
    assert ld["@type"] == "ItemList"
    elements = ld["itemListElement"]
    assert len(elements) == 50
    assert elements[0]["position"] == 1
    assert elements[0]["item"]["name"] == "Fixture Player 1"
    assert "WR" in elements[0]["item"]["description"]


def test_seo_section_states_ordering_rule_and_bands():
    from dashboard_services.pages.rookies_page import prospects_seo_section

    section = prospects_seo_section(2027)
    assert "How the 2027 prospect rankings work" in section
    # Settled ordering rule: grade first, value only when real.
    assert "ordered by grade" in section
    assert "real dynasty trade value" in section
    # Bands exactly as prospect_tag defines them.
    for label, span in (("Elite", "94 and up"), ("Great", "90 to 93.9"),
                        ("Good", "80 to 89.9"), ("Average", "70 to 79.9"),
                        ("Day 3", "under 70")):
        assert f"<strong>{label}:</strong> {span}" in section
    # Archetype evidence stays one plain middot line, never chips.
    assert "one plain line" in section and "middot" in section
    # No em dashes in copy, no pill radius anywhere in the section.
    assert "—" not in section
    assert "999px" not in section


def test_guest_prospects_page_carries_section_and_jsonld(offline_client, ssr_rows):
    html = _html(offline_client, "/prospects")
    assert 'id="prospectsAbout"' in html
    assert '"@type":"ItemList"' in html
    assert "Fixture Player 1" in html
    # Structured data appears exactly once, inside its script tag, and
    # never as visible body text.
    assert html.count("itemListElement") == 1


# ── Guest discoverability ───────────────────────────────────────────────────

def test_footer_links_core_tools_and_pricing(offline_client):
    html = _html(offline_client, "/prospects")
    footer = html.split('class="site-footer-links"', 1)[1].split("</div>", 1)[0]
    for href in ('href="/rankings/dynasty"', 'href="/trade"',
                 'href="/prospects"', 'href="/pricing"',
                 'href="https://x.com/brfantasyhq"'):
        assert href in footer, href


def test_contact_page_directs_errors_and_suggestions_to_brfantasyhq(offline_client):
    html = _html(offline_client, "/contact")
    assert "https://x.com/brfantasyhq" in html
    assert "@brfantasyhq" in html
    assert "errors, corrections, and suggestions should go" in html
    assert "https://x.com/hoodiekj" not in html


def test_public_nav_links_pricing_contact_support(offline_client):
    html = _html(offline_client, "/prospects")
    assert "href='/pricing'" in html or 'href="/pricing"' in html
    assert "href='/contact'" in html or 'href="/contact"' in html
    assert "href='/support'" in html or 'href="/support"' in html


def test_support_page_offers_help_route(offline_client):
    html = _html(offline_client, "/support")
    assert "Need Help?" in html
    assert 'href="/faq"' in html
    assert 'href="/contact"' in html
    assert "mailto:" in html
    # The donations content the page exists for is still there.
    assert "Direct Support" in html
