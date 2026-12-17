"""Focused tests for the PR 2 pitch-copy consistency sweep.

Pins: Terms billing matches the monthly-or-annual pricing reality, the
/pricing free grid qualifies Advanced Metrics as the core set, the dead
_PRO_FEATURES list is gone from billing_bp (rendered pricing groups are
the single source), the checkout-success league invite only shows for
league plans, /faq Q1 + Premium answers name the real flagship features,
/about names Autopilot/Start/Sit/ScoreZone/Wrapped with a flat platform
list, and FEATURES.md uses ScoreZone and documents the flagship features.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from routes.public_bp import FAQ_SECTIONS

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_BP = (ROOT / "routes" / "public_bp.py").read_text(encoding="utf-8")
BILLING = (ROOT / "routes" / "billing_bp.py").read_text(encoding="utf-8")
FEATURES = (ROOT / "FEATURES.md").read_text(encoding="utf-8")


def _answers():
    return {q: a for _section, items in FAQ_SECTIONS for q, a in items}


def _page(client, path):
    r = client.get(path)
    assert r.status_code == 200, f"{path} -> {r.status_code}"
    return " ".join(r.get_data(as_text=True).split())


# ── Terms: monthly or annual, matching /pricing ─────────────────────────────

def test_terms_billing_matches_pricing_intervals():
    assert "billed monthly or annually" in PUBLIC_BP
    for price in ("$1.49", "$4.49", "$7.49", "$10", "$30", "$50"):
        assert price in PUBLIC_BP
    assert "billed once per year" not in PUBLIC_BP
    assert "current annual term" not in PUBLIC_BP
    assert "end of the current term" in PUBLIC_BP


# ── /pricing free grid + dead code ──────────────────────────────────────────

def test_pricing_free_grid_qualifies_advanced_metrics():
    assert "Advanced Metrics (core set)" in BILLING


def test_pro_features_dead_list_removed():
    assert "_PRO_FEATURES = [" not in BILLING


def test_checkout_invite_gated_to_league_plans():
    # Personal plans must not see "PRO is on for your league / share this
    # link so every manager can unlock" copy on the success page.
    assert "leaguePlan ? showInvitePanel() : false" in BILLING


def test_pricing_render_keeps_pro_groups_and_qualified_free_label(offline_client):
    body = _page(offline_client, "/pricing")
    assert "Advanced Metrics (core set)" in body
    for group in ("Trade decisions", "Player discovery", "Weekly guidance",
                  "Autopilot", "Draft tools"):
        assert group in body


# ── /faq ────────────────────────────────────────────────────────────────────

def test_faq_q1_names_flagships_and_platforms():
    answer = _answers()["What is the BR Fantasy Dashboard?"]
    for name in ("ScoreZone", "Start/Sit", "Trade Intel", "Front Office",
                 "Weekly Wrapped", "prospect grades"):
        assert name in answer, name
    for platform in ("Sleeper", "ESPN", "Yahoo", "MFL", "Fleaflicker"):
        assert platform in answer, platform
    assert "power rankings, weekly summaries, matchup previews" not in answer
    assert "\u2014" not in answer


def test_faq_premium_answer_names_headline_pro_features():
    answer = _answers()["Is there a premium or ad-free mode?"]
    for name in ("Autopilot", "Trade Intel", "Front Office Report",
                 "Breakout Engine", "playoff-impact"):
        assert name in answer, name
    assert "Every plan is personal" in answer
    assert "not your league mates" in answer


def test_faq_json_ld_matches_rewritten_answers(offline_client):
    body = _page(offline_client, "/faq")
    # The FAQPage JSON-LD is generated from FAQ_SECTIONS, so the new Q1
    # copy must appear in the rendered page (accordion + structured data).
    assert "ScoreZone live scoring" in body


# ── /about ──────────────────────────────────────────────────────────────────

def test_about_features_name_flagships(offline_client):
    body = _page(offline_client, "/about")
    features = body.split("Features")[1].split("How Our Values")[0]
    for name in ("ScoreZone", "Start/Sit", "Autopilot", "Weekly Wrapped"):
        assert name in features, name


def test_about_platforms_flat_five(offline_client):
    body = _page(offline_client, "/about")
    section = body.split("Supported Platforms")[1].split("Free vs Premium")[0]
    for platform in ("Sleeper", "ESPN", "Yahoo", "MFL", "Fleaflicker"):
        assert platform in section, platform
    assert "plus MFL and Fleaflicker" not in body


def test_about_free_vs_premium_names_autopilot(offline_client):
    body = _page(offline_client, "/about")
    section = body.split("Free vs Premium")[1].split("Data Sources")[0]
    assert "Autopilot" in section
    assert "ScoreZone" in section


# ── FEATURES.md ─────────────────────────────────────────────────────────────

def test_features_md_scorezone_and_flagships():
    assert "Redzone (live)" not in FEATURES
    assert "**ScoreZone (live)**" in FEATURES
    for name in ("**Autopilot (PRO)**", "**Rooting Guide**",
                 "**Playoff Path / Title Odds**", "**Market Intel**",
                 "**Offseason Impact Tracker**"):
        assert name in FEATURES, name
    assert "Free on pricing; not paywalled" not in FEATURES
