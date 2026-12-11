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


def test_sample_pills_render_each_abbreviation_once():
    # The real ScoreZone pill (scorezone.js _gamePillTeamRow) is chip +
    # score only: "name appears exactly once". The hand-written sample
    # carried BOTH the logo-txt chip and an abv span, so every team
    # rendered twice ("KC KC").
    assert "rz-gp-abv" not in _form_body()


def test_selected_sample_pill_text_is_full_strength_on_its_tint():
    # The generic ScoreZone selected rules paint pill text white for the
    # real page's navy selected fill. The homepage pill's selected fill
    # is a light red tint, so the white leaked in and washed the sample
    # out (Kaedon screenshot, 2026-12-11). The hp-rz pins restore
    # full-strength text on the tint, in both sheets.
    for css in SHEETS:
        assert (".hp-rz .rz-game-pill.is-selected .rz-gp-score"
                " { color: var(--rz-text); }") in css
        assert (".hp-rz .rz-game-pill.is-selected .rz-gp-logo-txt"
                " { color: var(--rz-text); opacity: 1; }") in css
        assert (".hp-rz .rz-gp-logo-txt { font-size: 11px; font-weight: 800;"
                " color: var(--rz-text); }") in css


def test_live_status_and_position_badges_meet_contrast():
    # Measured on white / on the selected tint: #16a34a status was
    # 3.30:1 / 2.82:1, badge texts 2.81-3.15:1. The deepened values
    # measure 4.51:1 or better while staying in the same color families.
    for css in SHEETS:
        assert "rz-game-pill.is-live .rz-gp-status { color: #166534; }" in css
        assert (".hp-rz .rz-pos-QB { background: rgba(59, 130, 246, .18);"
                " color: #1d4ed8; }") in css
        assert (".hp-rz .rz-pos-RB { background: rgba(34, 197, 94, .16);"
                " color: #166534; }") in css
        assert (".hp-rz .rz-pos-WR { background: rgba(245, 158, 11, .18);"
                " color: #92400e; }") in css


def test_pro_and_get_cards_have_depth_again():
    # The shipped pass flattened PRO + What-you-get to white-on-white:
    # uniform 12% pastel icon chips, shadowless tiles on a white inner.
    # Depth returns quietly: a tint wash under the PRO tiles, a soft
    # hue-tinted shadow on the shared card treatment, per-tool chip
    # tints keyed to each icon's own color, dark tiles lifted a step.
    for css in SHEETS:
        assert ('html:not([data-theme="dark"]) .home-pro-inner'
                ' { background: #f2f7fb; }') in css
        assert "box-shadow: 0 1px 3px rgba(18, 45, 75, 0.07);" in css
        assert ('[data-theme="dark"] .home-pro-benefits li'
                ' { background: var(--accent-soft); }') in css
        assert (".home-pro-benefits li:nth-child(3) .home-pro-benefit-icon"
                " { background: rgba(234, 88, 12, 0.16); }") in css
        assert (".home-pro-benefits li:nth-child(4) .home-pro-benefit-icon"
                " { background: rgba(234, 179, 8, 0.22); }") in css
        get_ic = css[css.index(".ld-get-sec .ld-get-ic {"):]
        get_ic = get_ic[:get_ic.index("}")]
        assert "width: 34px" in get_ic
        assert "color: #0369a1" in get_ic


def test_changelog_announces_the_pass():
    from pin_helpers import changelog_entry

    entry = changelog_entry("calmer, cleaner look", tag="update", link="/")
    assert entry["date"] == "2026-12-11"
