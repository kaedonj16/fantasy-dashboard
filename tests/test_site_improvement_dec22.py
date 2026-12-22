"""Site improvement fixes, Dec 22 run (guides CTA / FAQ trial / band edge).

- Guide articles close with the one shared end-of-article CTA block:
  the guide's paired live tool plus the PRO trial line. (Shipped
  Dec 11; pinned here so the Dec 22 re-check has a regression test
  of its own, after a text-extraction check missed the footer and
  reported the block missing.)
- /faq answers the price question inline with the homepage's own
  numbers and names the free trial, instead of deferring to /pricing.
- Prospect bands are read off the displayed one-decimal grade, so a
  grade that prints as 70.0 bands Average, never Day 3 (and the same
  rule holds at the 80 / 90 / 94 edges).
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


# ── Guides: shared end-of-article CTA ────────────────────────────────────

def test_guide_cta_block_renders_with_trial_and_tool_link(offline_client):
    html = offline_client.get(
        "/guides/fantasy-playoff-checklist").get_data(as_text=True)
    assert html.count('class="guide-cta"') == 1
    # Context-matched tool: the checklist pairs with ROS rankings.
    assert 'href="/rankings/rest-of-season"' in html
    # Trial line, on the same /pro-trial/start route the homepage uses.
    assert 'href="/pro-trial/start"' in html
    assert "Try PRO free for 7 days" in html
    assert "no card required" in html


def test_guide_cta_block_is_shared_across_guides(offline_client):
    html = offline_client.get(
        "/guides/dynasty-trade-value").get_data(as_text=True)
    assert html.count('class="guide-cta"') == 1
    assert 'href="/dynasty-trade-value-chart"' in html
    assert 'href="/pro-trial/start"' in html


# ── FAQ: price + trial answered inline ───────────────────────────────────

def test_faq_premium_answer_states_prices_and_trial(offline_client):
    html = offline_client.get("/faq").get_data(as_text=True)
    assert "trial" in html.lower()
    # The homepage quick-answers wording, mirrored: same prices, same
    # trial terms, nothing invented.
    assert "Starter is $10 a year for PRO in 1 league" in html
    assert "All-Pro is $30 a year for up to 5 leagues" in html
    assert "Hall of Fame is $50 a year for every league you play" in html
    assert "Monthly billing is available on every plan" in html
    assert 'href="/pro-trial/start"' in html
    assert "no card required, one trial per account" in html


def test_faq_structured_data_carries_the_trial_answer():
    # The JSON-LD acceptedAnswer is generated from the same
    # FAQ_SECTIONS source as the accordion, so it must carry the
    # trial too (no drift between page and structured data).
    from routes.public_bp import FAQ_SECTIONS, _faq_plain
    answers = [a for _section, items in FAQ_SECTIONS for _q, a in items]
    premium = [a for a in answers if "premium or ad-free" in a or "$10" in a]
    assert premium, "no FAQ answer states the PRO price"
    plain = _faq_plain(premium[0])
    assert "try PRO free for 7 days" in plain
    assert "one trial per account" in plain


# ── Prospects: band from the displayed grade ─────────────────────────────

def _band_of_displayed(score):
    """Independent reference: band the one-decimal printed grade."""
    shown = float(f"{score:.1f}")
    if shown >= 94:
        return "elite"
    if shown >= 90:
        return "great"
    if shown >= 80:
        return "good"
    if shown >= 70:
        return "average"
    return "day3"


@pytest.mark.parametrize("raw,band", [
    (69.96, "average"),   # prints 70.0 (the Dec 22 live case)
    (69.94, "day3"),      # prints 69.9
    (79.96, "good"),      # prints 80.0
    (79.94, "average"),   # prints 79.9
    (89.96, "great"),     # prints 90.0
    (89.94, "good"),      # prints 89.9
    (93.96, "elite"),     # prints 94.0
    (93.94, "great"),     # prints 93.9
    (70.0, "average"),
    (80.0, "good"),
    (90.0, "great"),
    (94.0, "elite"),
])
def test_prospect_tag_bands_the_displayed_grade(raw, band):
    from dashboard_services.rookie_api import prospect_tag
    assert prospect_tag(raw)["band"] == band


def test_prospect_tag_matches_displayed_grade_across_the_edges():
    from dashboard_services.rookie_api import prospect_tag
    # Sweep the neighbourhood of every band edge at fine grain: the
    # band must always be the band of the grade a reader sees.
    for edge in (70, 80, 90, 94):
        for cents in range(-60, 61):
            raw = edge + cents / 100.0
            assert prospect_tag(raw)["band"] == _band_of_displayed(raw), raw


def test_board_grade_cell_and_band_agree_at_the_boundary():
    # The SSR board row prints the grade at one decimal and groups by
    # tag.band; at the reported boundary both must tell the same story.
    from dashboard_services.pages.rookies_page import _rk_grade_cell
    from dashboard_services.rookie_api import prospect_tag
    row = {"prospect_score": 69.96}
    assert ">70.0<" in _rk_grade_cell(row)
    assert prospect_tag(row["prospect_score"])["band"] == "average"
