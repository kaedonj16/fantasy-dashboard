"""Browser-level regressions for shared controls and narrow Team role tables."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _browser_page():
    playwright = pytest.importorskip("playwright.sync_api")
    pw = playwright.sync_playwright().start()
    try:
        browser = pw.chromium.launch(headless=True)
    except Exception:
        pw.stop()
        pytest.skip("Chromium is not installed")
    page = browser.new_page(viewport={"width": 360, "height": 740})
    return pw, browser, page


def test_required_custom_select_reports_error_and_focuses_visible_control():
    pw, browser, page = _browser_page()
    try:
        page.set_content('<form id="f"><label for="league">League</label><select id="league" required><option value="">Choose</option><option value="1">League One</option></select><button>Continue</button></form>')
        page.add_script_tag(path=str(ROOT / "static/custom_selects.js"))
        result = page.evaluate("""() => {
          const ok = document.querySelector('#f').reportValidity();
          const trigger = document.querySelector('.csd-trigger');
          return {ok, focused: document.activeElement === trigger,
                  invalid: trigger.getAttribute('aria-invalid'),
                  described: !!trigger.getAttribute('aria-describedby'),
                  visible: !document.querySelector('.csd-error').hidden};
        }""")
        assert result == {"ok": False, "focused": True, "invalid": "true", "described": True, "visible": True}
        page.click('.csd-trigger'); page.click('.csd-option[data-value="1"]')
        assert page.eval_on_selector('#league', 'e => ({value:e.value, valid:e.checkValidity()})') == {"value": "1", "valid": True}
    finally:
        browser.close(); pw.stop()


def test_opening_league_select_list_portals_out_of_mobile_sheet():
    # Regression: inside the open .br-sheet (transform: translateY(0))
    # the fixed-position .csd-list used viewport coordinates against
    # the sheet as its containing block, landing far below the trigger
    # and clipped by the sheet's overflow ancestors. While open the
    # list must live on <body>, sit 4px under the trigger, stay fully
    # in the viewport, and return to its wrap on pick.
    pw, browser, page = _browser_page()
    try:
        page.set_viewport_size({"width": 390, "height": 844})
        css = (ROOT / "static/dashboard.css").read_text(encoding="utf-8")
        options = "".join(
            f"<option value='{i}'>{name}</option>" for i, name in enumerate([
                "Ask every time", "League of Greatness", "Josh Allen's Twitter",
                "blackedraw", "KC fantasy-yearly", "The Gridiron",
                "Revenge of the Picks",
                "A Very Long League Name That Should Wrap On Mobile"]))
        page.set_content(f'''<style>{css}</style>
          <div class="br-sheet-scrim open"></div>
          <div class="br-sheet open"><div class="br-sheet-grip"></div>
            <div class="br-sheet-panels"><div class="br-sheet-panel">
              <div class="br-sheet-group">
                <div id="settingsDropdown" class="settings-dropdown">
                  <div class="settings-opening-row">
                    <label class="settings-menu-label" for="openingLeagueSelect">Opening league</label>
                    <select id="openingLeagueSelect" class="opening-league-select">{options}</select>
                  </div>
                </div>
              </div>
            </div></div>
          </div>''')
        page.add_script_tag(path=str(ROOT / "static/custom_selects.js"))
        page.wait_for_timeout(600)  # let the sheet group-in animation settle
        page.click('.csd-trigger')
        page.wait_for_timeout(300)
        result = page.evaluate("""() => {
          const t = document.querySelector('.csd-trigger').getBoundingClientRect();
          const l = document.querySelector('.csd-list');
          const r = l.getBoundingClientRect();
          return {parent: l.parentNode.tagName, gap: r.top - t.bottom,
                  top: r.top, bottom: r.bottom, left: r.left, right: r.right,
                  z: Number(getComputedStyle(l).zIndex),
                  wrap: getComputedStyle(l.querySelector('.csd-option')).whiteSpace};
        }""")
        assert result["parent"] == "BODY"
        assert 0 <= result["gap"] <= 8
        assert result["top"] >= 0 and result["bottom"] <= 844
        assert result["left"] >= 0 and result["right"] <= 390
        # Above the open sheet's calc(var(--z-notif-toast) + 2) = 100000.
        assert result["z"] > 100000
        assert result["wrap"] == "normal"
        page.click('.csd-option[data-value="1"]')
        page.wait_for_timeout(300)
        after = page.evaluate("""() => {
          const l = document.querySelector('.csd-list');
          return {value: document.getElementById('openingLeagueSelect').value,
                  parentClass: l.parentNode.className, display: l.style.display};
        }""")
        assert after["value"] == "1"
        assert after["parentClass"] == "csd-wrap"
        assert after["display"] == "none"
    finally:
        browser.close(); pw.stop()


def test_rb_role_table_fits_narrow_viewport_and_keeps_core_metrics():
    pw, browser, page = _browser_page()
    try:
        css = (ROOT / "static/dashboard.css").read_text(encoding="utf-8")
        page.set_content(f'''<style>{css}</style><div class="pm-team-usage pm-room-rb">
          <div class="pm-troom-row pm-troom-head"><span></span><span>RB Room</span><span>Snap %</span><span class="pm-col-tgt_share">Target share</span><span class="pm-col-carry_share">Carry share</span><span class="pm-col-touch_share">Touch share</span><span>PPR PPG</span></div>
          <div class="pm-troom-row pm-troom-focus"><span class="pm-troom-slot">1</span><span class="pm-troom-name">Example Runner</span><span class="pm-troom-snap"><b>68%</b></span><span class="pm-troom-num pm-col-tgt_share">12%</span><span class="pm-troom-num pm-col-carry_share">55%</span><span class="pm-troom-num pm-col-touch_share">48%</span><span class="pm-troom-num">17.2</span><span class="pm-rb-mobile-details">Target 12% · Carry 55% · Touch 48%</span></div>
        </div>''')
        metrics = page.eval_on_selector('.pm-team-usage', 'e => ({client:e.clientWidth, scroll:e.scrollWidth, text:e.innerText})')
        assert metrics["scroll"] <= metrics["client"] + 1
        assert all(label in metrics["text"] for label in ("Snap %", "PPR PPG", "Carry 55%", "Touch 48%"))
    finally:
        browser.close(); pw.stop()
