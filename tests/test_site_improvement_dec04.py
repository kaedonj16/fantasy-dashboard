"""Source-level pins for the 2026-12-04 site-improvement fixes (homepage).

Three finds, one PR:
- The homepage still carried the flat "never touches your lineups"
  claims the Dec 1 PR scoped on /faq. Autopilot (live to all PRO since
  Dec 3) sets ESPN lineups, so every homepage trust line is now scoped
  the same way: read-only by default, Autopilot is the opt-in exception.
  Five spots: the hero connect trust line, the two connect-flow card
  footers, the step-1 card footer, and the guest quick-answers FAQ.
- The homepage never mentioned the 7-day free trial that /pricing
  leads with. The PRO block's plans line now links the trial start
  next to the existing pricing link.
- The homepage meta description (which also feeds og:description and
  twitter:description) listed Sleeper and ESPN and omitted Yahoo; the
  JSON-LD Organization description omitted it too. Both lists now name
  all five supported platforms.

Source-level contracts in the style of the Nov 20 / Dec 01
site-improvement pins, so they run in the lightweight CI job.
"""
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(_ROOT + "/app.py", encoding="utf-8") as _fh:
    APP = _fh.read()


def _form_body() -> str:
    start = APP.index('FORM_BODY = """')
    end = APP.index('"""', start + len('FORM_BODY = """'))
    return " ".join(APP[start:end].split())


# ── Fix 1: homepage lineup claims are scoped ─────────────────────────────────

def test_homepage_has_no_unqualified_never_claims():
    body = _form_body()
    # The old flat denials are gone.
    assert "Read-only, never touches your lineups" not in body
    assert "BR Fantasy never touches your lineups, rosters or waivers" not in body
    assert "Nothing changes on your host site. We only read your league." not in body
    assert (
        "It never sets lineups, makes moves, or changes anything on your platform"
        not in body
    )
    assert "Read-only · Free for your first league" not in body


def test_homepage_trust_line_is_scoped():
    body = _form_body()
    assert (
        "Free for your first league. Read-only by default. "
        "Lineups change only if you turn on Autopilot on an ESPN league."
    ) in body


def test_homepage_card_footers_are_scoped():
    body = _form_body()
    assert "Read-only by default · Free for your first league" in body
    assert (
        "We only read your league. Nothing changes on your host site "
        "unless you turn on Autopilot on an ESPN league."
    ) in body
    assert (
        "Read-only by default either way. BR Fantasy touches lineups, "
        "rosters or waivers only if you turn on Autopilot on an ESPN league."
    ) in body


def test_homepage_quick_answer_is_scoped_like_the_faq():
    body = _form_body()
    assert "Is it really read-only?" in body
    assert "Yes, by default. BR Fantasy reads your league to build your boards." in body
    # Same grammar as the /faq fix: the one exception is Autopilot.
    assert "The one exception is Autopilot" in body
    assert "(Off, Approve, or Auto)" in body
    # The surviving "never" is explicitly conditioned on Autopilot being off.
    assert "With Autopilot off, it never sets lineups" in body


# ── Fix 2: the 7-day trial is visible on the homepage ────────────────────────

def test_homepage_pro_block_mentions_the_trial():
    body = _form_body()
    assert "Try PRO free for 7 days" in body
    assert 'href="/pro-trial/start?next=/"' in body
    assert "no card required" in body
    # The existing pricing path stays; no duplicate CTA was added.
    assert body.count('href="/pricing"') == 1


# ── Fix 3: homepage head platform lists include Yahoo ────────────────────────

def test_homepage_meta_description_includes_yahoo():
    assert "for Sleeper and ESPN: a trade calculator" not in APP
    assert "for Sleeper, ESPN, and Yahoo: a trade calculator" in APP


def test_homepage_json_ld_description_includes_yahoo():
    assert "league tools for Sleeper, ESPN, MFL, and Fleaflicker" not in APP
    assert "league tools for Sleeper, ESPN, Yahoo, MFL, and Fleaflicker" in APP
