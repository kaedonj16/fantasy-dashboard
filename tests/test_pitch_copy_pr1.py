"""Pitch-copy PR 1 pins: the homepage pitch surfaces name the best features.

- "What you get" grows from 3 strips to 6 compact tiles on the shared
  .ld-strip template plus one muted Plus line naming the rest.
- The homepage PRO block leads its benefits with Autopilot (ESPN-only,
  pricing copy) and its plans line carries the cross-league digest caveat.
- Every connect-flow Autopilot trust line is qualified "on an ESPN league".
- The home PRO modal gains the trial CTA and the 9-item feature list, and
  the generic paywall's "See other PRO tools" list names Autopilot.
- The homepage FAQ grows from 2 to 5 questions.

Source-level contracts, so they run in the lightweight CI job.
"""
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(_ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


APP = _read("app.py")
PAYWALL_JS = _read("static/paywall.js")


def _form_body() -> str:
    start = APP.index('FORM_BODY = """')
    end = APP.index('"""', start + len('FORM_BODY = """'))
    return " ".join(APP[start:end].split())


def test_what_you_get_has_six_tiles_and_plus_line():
    body = _form_body()
    sec = body[body.index('aria-label="What you get"'):]
    sec = sec[:sec.index("</section>")]
    for name in (
        "Matchup Board", "ScoreZone", "Start/Sit + Waivers",
        "Trade Values", "Front Office Report", "Autopilot",
    ):
        assert f"<strong>{name}" in sec
    assert sec.count('class="ld-strip"') == 6
    assert (
        "Plus: Roster Intel, Prospect Rankings, Opponent Scout, "
        "Schedule Rankings, Lineup Lab, Rooting Guide, Playoff Path, "
        "Weekly Wrapped"
    ) in sec
    assert "Sets your ESPN lineup and works waivers for you." in sec
    assert 'class="ld-get-pro-tag">PRO</em>' in sec


def test_pro_block_leads_with_autopilot_and_qualified_plans_line():
    body = _form_body()
    pro = body[body.index('class="home-pro"'):body.index('<section class="faq">')]
    benefits = pro[pro.index('class="home-pro-benefits"'):]
    assert benefits.index("<strong>Autopilot</strong>") < benefits.index(
        "<strong>Trade Strategy</strong>"
    )
    assert (
        "Sets your ESPN lineup from the start/sit scores and works waiver "
        "pickups for bye and injury coverage gaps, in the mode you pick "
        "per league: Off, Approve, or Auto"
    ) in pro
    assert "$10/year covers PRO tools for 1 league." in pro
    assert (
        "The cross-league weekly digest needs All-Pro or Hall of Fame coverage."
    ) in pro
    assert "covers all PRO tools" not in pro


def test_connect_trust_lines_are_espn_qualified():
    body = _form_body()
    assert "Lineups change only if you turn on Autopilot on an ESPN league." in body
    assert "unless you turn on Autopilot on an ESPN league." in body
    assert "only if you turn on Autopilot on an ESPN league." in body
    assert "turn on Autopilot.</p>" not in body
    assert "turn on Autopilot.</div>" not in body


def test_homepage_faq_has_five_questions():
    body = _form_body()
    faq = body[body.index('<section class="faq">'):]
    faq = faq[:faq.index("</section>")]
    assert faq.count('class="faq-item"') == 5
    for q in (
        "Is it really read-only?",
        "What if I do not have my league link?",
        "What does PRO add?",
        "What does PRO cost? Is there a free trial?",
        "Which platforms are supported?",
    ):
        assert f"<summary>{q}</summary>" in faq
    assert "Sleeper, ESPN, Yahoo, MFL, and Fleaflicker." in faq
    assert "Monthly billing is available on every plan." in faq


def test_home_pro_modal_has_trial_cta_and_feature_list():
    modal = PAYWALL_JS[PAYWALL_JS.index("function openHomeProModal"):]
    modal = modal[:modal.index("window.openHomeProModal")]
    assert "Try PRO free for 7 days" in modal
    assert "Full PRO access. No card required. One trial per account." in modal
    assert "<h3>What PRO includes</h3>" in modal
    for name in (
        "Autopilot", "Trade Strategy", "Trade Intelligence", "Breakout Engine",
        "Playoff Impact", "Front Office Report", "Weekly Recap",
        "Custom Draft Board", "Draft Grades",
    ):
        assert f"<strong>{name}</strong>" in modal


def test_generic_paywall_other_tools_names_autopilot():
    assert "Draft Deep Dive, and Autopilot (ESPN)." in PAYWALL_JS
