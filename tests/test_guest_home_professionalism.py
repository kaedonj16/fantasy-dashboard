"""Pins for the guest homepage professionalism pass (Kaedon, 2026-12-11).

The approved mock's decisions, pinned against the production sources:
no LIVE VALUES ticker, no fixed animated background graph (the static
hero graph lives in test_landing_bg_visibility.py), the proof strip as
a quiet hairline row, one navy/sky blue system in landing scope, one
12px card system, a 26px section rhythm with 21px section headings,
and the connect card fix (stacked smart row, one-line Google button,
short placeholder). The landing block is maintained identically in
landing_lite.css (guests) and dashboard.css, so CSS pins run on both.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
LITE = (ROOT / "static" / "landing_lite.css").read_text(encoding="utf-8")
DASH = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
SHEETS = (LITE, DASH)


def _form_body():
    start = APP_PY.index('FORM_BODY = """')
    return APP_PY[start:APP_PY.index('\n"""\n', start)]


def test_no_ticker_markup_or_injection():
    assert "HOME_TICKER_HTML" not in APP_PY
    assert "home-ticker-band" not in _form_body()
    for css in SHEETS:
        assert ".home-ticker-band" not in css
        assert "homeTickScroll" not in css
        assert "homeTickPulse" not in css


def test_proof_strip_is_a_hairline_row_not_a_card():
    for css in SHEETS:
        assert (".ld-proof-strip { margin-top: 18px; background: transparent;"
                " border: 0; border-top: 1px solid var(--border);"
                " border-radius: 0; box-shadow: none; padding: 14px 0 0; }") in css
    # The number still comes from the live helper, never a hardcode.
    assert "{{ hero_trade_count }}" in _form_body()
    assert "_hero_trade_count_label()" in APP_PY


def test_one_card_system_12px_no_heavy_shadows():
    for css in SHEETS:
        hero = css[css.index(".ld-hero-card {"):]
        hero = hero[:hero.index("}")]
        assert "border-radius: 12px" in hero
        assert "box-shadow: none" in hero
        assert "0 16px 40px" not in hero
        card = css[css.index(".home-card {"):]
        card = card[:card.index("}")]
        assert "background: #122d4b" in card
        assert "border-radius: 12px" in card
        assert "radial-gradient" not in card
        assert ".home-card::before" not in css


def test_section_rhythm_and_heading_scale():
    for css in SHEETS:
        assert ".ld-main-row { display: flex; flex-direction: column; gap: 26px; margin-top: 26px; }" in css
        assert ".home-page .ld-gallery .ld-sec-h { font-size: 21px;" in css
        assert ".ld-get-sec .ld-sec-h { font-size: 21px;" in css
        assert ".home-page .faq h2 { font-size: 21px;" in css
        assert ".home-testimonials-title { font-size: 21px;" in css
        assert ".home-testimonials-title {" in css
        title = css[css.index(".home-testimonials-title {"):]
        assert "text-align: left" in title[:title.index("}")]


def test_royal_removed_from_landing_controls():
    for css in SHEETS:
        assert "#smartFindBtn { flex: 0 0 auto; width: 100%; background: #0369a1;" in css
        pro = css[css.index(".home-pro-inner {"):]
        pro = pro[:pro.index("}")]
        assert "border-top: 1px solid var(--border)" in pro
        assert "#2563eb" not in pro
        final = css[css.index(".home-page .ld-final-cta {"):]
        final = final[:final.index("}")]
        assert "#2563eb" not in final
        assert "border-top: 3px solid" not in final
        assert ".ld-gal-tab-ic { display: block; height: 20px; margin-bottom: 4px; color: #0284c7; }" in css
        assert ".ld-get-ic {" in css
        get_ic = css[css.index(".ld-get-ic {"):]
        assert "color: #0284c7" in get_ic[:get_ic.index("}")]


def test_connect_smart_row_stacks_at_every_width():
    for css in SHEETS:
        # No side-by-side smart row survives at desktop widths.
        assert ".smart-row { flex-direction: row; }" not in css
        assert "flex: 0 0 148px" not in css
        assert ('.smart-row input[type="text"] { width: 100%; box-sizing: border-box;'
                ' font: inherit; font-size: 14.5px; padding: 12px 14px;'
                ' border-radius: 12px; height: 50px; }') in css
        btn = css[css.index("#smartFindBtn {"):]
        btn = btn[:btn.index("}")]
        assert "width: 100%" in btn
        assert "height: 50px" in btn
        assert "box-shadow: none" in btn


def test_google_button_never_returns_to_the_118px_pin():
    for css in SHEETS:
        assert ".smart-returning .google-continue-btn { flex: 0 0 118px" not in css


def test_placeholder_short_form_in_markup_and_js_hint():
    assert 'placeholder="League link or Sleeper username"' in _form_body()
    assert "Paste your league link, or type your Sleeper username" not in APP_PY
    assert 'sleeper: "League link or Sleeper username",' in APP_JS


def test_desktop_main_row_stretches_and_pins_connect_footer():
    for css in SHEETS:
        assert "align-items: stretch; }" in css
        # The classic .home-hero-right rule (inlined via the critical
        # CSS) centers the column; the row must explicitly stretch it.
        assert ".ld-main-row .home-hero-right { display: flex; align-self: stretch; }" in css
        assert "#connectPage1 .smart-returning { margin-top: auto;" in css
        assert ".ld-main-row .home-hero-right { align-self: start; }" not in css


def test_light_mode_sky_text_and_hairlines():
    for css in SHEETS:
        assert 'html:not([data-theme="dark"]) .ld-eyebrow,' in css
        assert "border-color: #d5dfe9" in css


def test_changelog_announces_the_pass():
    from pin_helpers import changelog_entry

    entry = changelog_entry("calmer, cleaner look", tag="update", link="/")
    assert entry["date"] == "2026-12-11"
