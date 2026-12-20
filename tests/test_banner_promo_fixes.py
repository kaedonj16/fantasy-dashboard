"""Contracts for the 2026-12-20 banner-system fixes.

1. iOS push sequencing: web push on iOS only works from a Home Screen
   (standalone) app, so the push asks (first opt-in + re-prompt) are
   never offered to iOS users browsing in Safari.
2. Session-expired banner: no amber anywhere -- the banner and its
   button use the site sky/navy tokens (var(--accent) family).
3. Promo queue: one promo at a time. window._brPromoBusy() reports
   whether any promo surface (launch popup, install popup, push asks,
   changelog toast) is up, and every show path defers to it. Priority:
   launch popup > install popup > push ask > changelog toast.
4. First push ask timing: moment-based, not the flat 24h first-seen
   clock. It arms via _armFirstAsk() and fires at the same high-value
   moments the re-prompt uses (_pushMomentActive: ScoreZone, or the
   weekly hub on NFL game days).

Static assertions over static/app.js + static/dashboard.css, in the
style of test_push_digest.py's client assertions (no app import).
"""
from __future__ import annotations

import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(REPO, rel), encoding="utf-8") as f:
        return f.read()


def _segment(text, start, end):
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


JS = _read(os.path.join("static", "app.js"))
CSS = _read(os.path.join("static", "dashboard.css"))


# ── 1. iOS push sequencing ──────────────────────────────────────────────

def test_ios_browser_gate_defined_in_push_scope():
    seg = _segment(JS, "var NOTIF_KEY = 'push-notif-v1';",
                   "function urlBase64ToUint8Array")
    assert "_pushIOSBrowser" in seg
    assert "/iphone|ipad|ipod/i" in seg
    assert "navigator.standalone" in seg
    assert "display-mode: standalone" in seg


def test_first_optin_never_offered_in_ios_safari():
    seg = _segment(JS, "function showNotifBanner()",
                   "var banner = document.createElement('div');\n    banner.id = 'push-notif-banner';")
    assert "_pushIOSBrowser" in seg


def test_reprompt_never_offered_in_ios_safari():
    seg = _segment(JS, "function _repromptEligible()",
                   "function _hideReprompt()")
    assert "_pushIOSBrowser" in seg


# ── 2. Session-expired banner: no amber ─────────────────────────────────

def _session_banner_css():
    start = CSS.index("#session-expired-banner {")
    end = CSS.index("}", CSS.index(".se-close {", start)) + 1
    return CSS[start:end]


def test_session_banner_has_no_amber():
    block = _session_banner_css()
    assert "251, 191, 36" not in block
    assert "#fbbf24" not in block


def test_session_banner_uses_accent_tokens():
    block = _session_banner_css()
    assert "var(--accent)" in block          # border accent + button
    assert "var(--accent-soft)" in block     # button fill
    assert "var(--border)" in block
    assert "999px" not in block              # banned pill radius


def test_session_banner_capped_to_viewport():
    # Desktop/phone audit: nowrap copy + a long username overflowed both
    # edges of a 390px screen. The banner is capped and the button label
    # truncates instead.
    block = _session_banner_css()
    assert "max-width: calc(100vw - 24px)" in block
    assert "text-overflow: ellipsis" in block


def test_reprompt_banner_wraps_instead_of_squeezing():
    # Desktop/phone audit: the re-prompt's longer copy + labels squeezed
    # its text column in the shared single-row layout. It wraps now.
    seg = _segment(CSS, "#push-reprompt-banner {\n    flex-wrap: wrap;",
                   "#push-reprompt-banner .pwa-banner-actions .pwa-btn")
    assert "flex: 1 1 100%" in seg


# ── 3. One-at-a-time promo queue ────────────────────────────────────────

def test_promo_busy_helper_covers_all_surfaces():
    seg = _segment(JS, "window._brPromoBusy = function ()",
                   "// ── PWA install prompt")
    for needle in (".launch-popup-scrim",
                   "#pwa-install-popup",
                   "#pwa-install-banner.pwa-banner-visible",
                   "#push-notif-banner.pwa-banner-visible",
                   "#push-reprompt-banner.pwa-banner-visible",
                   ".notif-toast.notif-toast-visible"):
        assert needle in seg, needle


def test_push_ask_defers_to_promo_queue():
    seg = _segment(JS, "function showNotifBanner()",
                   "function hideBanner()")
    assert "_brPromoBusy" in seg


def test_reprompt_defers_to_promo_queue():
    seg = _segment(JS, "async function _maybeShowReprompt()",
                   "if (!_repromptEligible()) return;")
    assert "_brPromoBusy" in seg


def test_toast_defers_to_promo_queue():
    seg = _segment(JS, "function _showNotifToast(entry, _attempt)",
                   "// Build a richer popup than a plain text toast")
    assert "_brPromoBusy" in seg


# ── 4. First push ask: moment-based timing ──────────────────────────────

def test_moment_detector_shared_with_reprompt():
    assert "function _pushMomentActive()" in JS
    seg = _segment(JS, "function _repromptEligible()",
                   "function _hideReprompt()")
    assert "return _pushMomentActive();" in seg


def test_first_ask_arms_on_moments_not_the_24h_clock():
    assert "function _armFirstAsk()" in JS
    # Both subscription-check exits arm the moment-based first ask.
    assert JS.count("if (!asked) _armFirstAsk();") == 1
    assert "Notification.permission === 'default') _armFirstAsk();" in JS
    # The old flat-clock scheduling of the first ask is gone.
    assert "setTimeout(showNotifBanner, 45000)" not in JS


def test_promo_eligible_clock_kept_for_install_and_paywall():
    # The 24h first-seen helper itself stays: the install banner and the
    # paywall promo still gate on it. Only the first push ask moved off it.
    assert "window._brPromoEligible = function ()" in JS
