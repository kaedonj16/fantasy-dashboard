"""Unit tests for AI HTML allowlist sanitizer."""
from dashboard_services.ai.html_sanitize import sanitize_ai_html


def test_strips_script_tags():
    dirty = '<div class="ai-copy"><p>ok</p><script>alert(1)</script></div>'
    clean = sanitize_ai_html(dirty)
    assert "<script" not in clean.lower()
    assert "alert(1)" not in clean
    assert "ok" in clean
    assert 'class="ai-copy"' in clean


def test_strips_img_onerror():
    dirty = '<p>hi</p><img src=x onerror=alert(1)>'
    clean = sanitize_ai_html(dirty)
    assert "<img" not in clean.lower()
    assert "onerror" not in clean.lower()
    assert "alert(1)" not in clean
    assert "hi" in clean


def test_strips_event_handlers_on_allowed_tags():
    dirty = '<div class="ai-copy" onclick="evil()">safe</div>'
    clean = sanitize_ai_html(dirty)
    assert "onclick" not in clean.lower()
    assert "evil" not in clean
    assert "safe" in clean
    assert 'class="ai-copy"' in clean


def test_blocks_javascript_urls():
    dirty = '<a href="javascript:alert(1)">click</a><a href="https://example.com/x">ok</a>'
    clean = sanitize_ai_html(dirty)
    assert "javascript:" not in clean.lower()
    assert 'href="https://example.com/x"' in clean
    assert "ok" in clean


def test_strips_iframe_object_embed():
    dirty = (
        '<p>x</p><iframe src="https://evil"></iframe>'
        '<object data="x"></object><embed src="y">'
    )
    clean = sanitize_ai_html(dirty)
    assert "<iframe" not in clean.lower()
    assert "<object" not in clean.lower()
    assert "<embed" not in clean.lower()
    assert "x" in clean


def test_preserves_common_ai_markup():
    raw = (
        '<div class="ai-copy trade-ai-wrap">'
        '<p><strong>Headline</strong></p>'
        '<ul class="trade-ai-list"><li>One</li></ul>'
        "<br>"
        "</div>"
    )
    clean = sanitize_ai_html(raw)
    assert "<strong>Headline</strong>" in clean
    assert "<li>One</li>" in clean
    assert 'class="trade-ai-list"' in clean


def test_empty_and_none():
    assert sanitize_ai_html("") == ""
    assert sanitize_ai_html(None) == ""


def test_preserves_details_summary_and_open():
    # Regression (Kaedon, 2026-11-05): the Front Office Evidence toggles
    # and Reference collapses are <details>/<summary>; stripping the
    # tags left "Evidence" as loose unstyled text with no toggle.
    dirty = (
        '<details class="for-detail" open><summary><span>Evidence</span></summary>'
        '<div class="for-detail-body">rows</div></details>'
    )
    clean = sanitize_ai_html(dirty)
    assert "<details" in clean
    assert 'class="for-detail"' in clean
    assert " open" in clean
    assert "<summary>" in clean
    assert "Evidence" in clean and "rows" in clean


def test_preserves_safe_inline_styles_only():
    dirty = (
        '<div class="for-stamp" style="border-color:#1a7f4b;color:#1a7f4b">BUY</div>'
        '<span style="width:73%"></span>'
        '<div style="background:url(javascript:alert(1))">x</div>'
        '<div style="width:expression(alert(1))">y</div>'
    )
    clean = sanitize_ai_html(dirty)
    assert "border-color:#1a7f4b" in clean
    assert "width:73%" in clean
    assert "url(" not in clean
    assert "expression" not in clean
    assert "javascript:" not in clean
    assert "alert(1)" not in clean


def test_preserves_data_attributes_for_js_delegation():
    # The player modal and the report jump buttons are driven by
    # data-* hooks; stripping them silently disabled the controls.
    dirty = (
        '<span class="player-clickable" data-player-id="123" '
        'data-player-name="Jaylen Waddle"><strong>Jaylen Waddle</strong></span>'
        '<button type="button" data-for-jump="forBoard">Do this first</button>'
    )
    clean = sanitize_ai_html(dirty)
    assert 'data-player-id="123"' in clean
    assert 'data-player-name="Jaylen Waddle"' in clean
    assert 'data-for-jump="forBoard"' in clean


def test_keeps_button_without_event_handlers():
    # Regression: the Front Office Report card's "View full report" button was
    # stripped by the sanitizer (button wasn't allowlisted), so the card
    # rendered inert text and the full-report modal could never open.
    dirty = (
        '<div class="for-card-summary">'
        '<button type="button" class="for-view-full" id="forViewFullBtn"'
        ' onclick="evil()">View full report</button></div>'
    )
    clean = sanitize_ai_html(dirty)
    assert "<button" in clean.lower()
    assert 'id="forViewFullBtn"' in clean
    assert 'class="for-view-full"' in clean
    assert "onclick" not in clean.lower()
    assert "evil" not in clean
    assert "View full report" in clean


def test_preserves_section_and_scrollspy_tab_hooks():
    # Redesign v10: modal sections are <section id='forX'> and the
    # quick-nav tabs carry data-for-tab; stripping either breaks the
    # scrollspy navigation.
    dirty = (
        '<section class="for-msec" id="forHealth"><div>rows</div></section>'
        '<button type="button" data-for-jump="forHealth" data-for-tab="1">Health</button>'
    )
    clean = sanitize_ai_html(dirty)
    assert "<section" in clean
    assert 'id="forHealth"' in clean
    assert 'data-for-tab' in clean or "data-for-tab=" in clean
    assert 'data-for-jump="forHealth"' in clean
