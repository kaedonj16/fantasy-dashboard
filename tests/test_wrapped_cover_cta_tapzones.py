"""Wrapped cover regroup + Recap CTA + stage-anchored tap zones
(2026-12-30).

Kaedon's screenshot of the live personal cover (Blackedraw, "reg
season warriors"): title and stat boxes in the top third, a dead
dark middle, and the team name stranded alone above the footer.
Three fixes pinned here:

- Fix 1 (MINIMAL regroup only -- no new cover data fields, no new
  composition; a cover redesign is pending Kaedon's mock pick and
  may supersede this): the Timo cover renders the team identity
  block directly under the title, ahead of the stat boxes, and
  .tw-cover-team no longer pins itself to the slide bottom with
  margin-top:auto.
- Fix 2: the dashboard eliminated card's "View Your Recap" launcher
  inside .os-matchup-next is a real CTA (solid site navy, white
  14px/700 label, star icon visible) instead of the stripped 13px
  text link. Scoped to .os-matchup-next only. REVISED later the
  same day (approved mock view-your-recap-cta-mock): the CTA is
  NOT full width -- it sits on the RIGHT of the same row as the
  "Your Recap is ready." sentence (space-between flex row, boxy
  var(--radius-pill) corners). REVISED again 2026-12-31: on the
  live card the button sat inset, because the real launcher emits
  its empty overlay mount after the button and the mount counted
  as a third flex item, taking the far-right slot under
  space-between; the mount's box is now display:contents inside
  this row only, so the button reaches the far right.
- Fix 3: on desktop (>=768px) the prev/next tap zones anchor to the
  centered stage via --wrap-w / --wrap-h instead of the viewport,
  so the prev zone covers the slide's left 40% (it used to catch
  only a sliver of the slide on wide windows). Below 768px the
  stage is full-bleed and the base viewport rules stand.
"""
import re
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from dashboard_services.pages import history_page as H  # noqa: E402

CSS = (Path(__file__).resolve().parent.parent
       / "static" / "dashboard.css").read_text(encoding="utf-8")


def _rule(selector):
    # Anchored at column 0 so a scoped rule (.os-matchup-next
    # .wrapped-launch) or a media-block override (indented) never
    # shadows the base rule of the same name.
    m = re.search(r"(?m)^" + re.escape(selector)
                  + r" \{(?P<body>.*?)\}", CSS, re.S)
    assert m, f"rule not found: {selector}"
    return m.group("body")


def _anchored_rule(selector):
    """The stage-anchored desktop override for a tap zone: the rule
    whose body positions from --wrap-w (the base rule never does)."""
    for m in re.finditer(re.escape(selector) + r" \{(?P<body>.*?)\}",
                         CSS, re.S):
        if "var(--wrap-w)" in m.group("body"):
            return m
    raise AssertionError(f"stage-anchored rule not found: {selector}")


# ── Fix 1: cover regroup (existing fields only) ─────────────────────

_COVER_SLIDE = {
    "kind": "cover", "eyebrow": "2025 SEASON · Expansion League",
    "big": "Alpha", "word1": "YOUR", "word2": "SEASON",
    "boxes": [{"num": "3", "dp": 0, "label": "Wins"},
              {"num": "465", "dp": 0, "label": "Points for"},
              {"num": "1", "dp": 0, "label": "Finish"}],
    "num": False, "dp": 0, "suffix": "", "label": "", "sub": "",
}


def test_cover_team_name_rides_with_title_block():
    body = H._wrapped_timo_body(dict(_COVER_SLIDE), scope="personal")
    assert body is not None
    # Order: title, then the team identity block, then the stat
    # boxes -- one grouped block, no stranded bottom team name.
    assert body.index("tw-huge") < body.index("tw-cover-team") \
        < body.index("tw-totgrid")
    team_block = body[body.index("tw-cover-team"):body.index("tw-totgrid")]
    assert "Alpha" in team_block


def test_cover_team_block_not_pinned_to_slide_bottom():
    rule = _rule(".tw-cover-team")
    assert "margin-top: auto" not in rule
    assert "margin-top:" in rule  # a normal rhythm margin instead


def test_cover_keeps_existing_fields_only():
    # Superseded by the approved overview build (below): the old
    # "no new cover data" restriction is lifted. What still holds:
    # no PF-rank box was ever added to the personal cover.
    src = (Path(__file__).resolve().parent.parent
           / "dashboard_services" / "pages"
           / "history_page.py").read_text(encoding="utf-8")
    cover = src[src.index("_cover_boxes = ["):src.index("slides.append(_cover_slide)")]
    assert "Points rank" not in cover


# ── The approved overview cover (2026-12-30, "love it / build it") ──
# Every deck's cover runs one composition: identity grouped under
# the title, FOUR stat boxes from the deck's own data, a one-line
# verdict from the deck's own headline data (omitted when absent),
# and a contents list generated from the final slide list. Fixtures
# are the expansion suite's 4-team league (Alpha champion, regular
# season Weeks 1-4: Alpha 3-1, 465 points for).

from test_season_wrapped_expansion import BOX, DRAFT_PICKS, _ctx, _summary  # noqa: E402


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    H._WRAPPED_PLAYER_CACHE.clear()
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()

    def _fake_matchups(platform, league_id, week, season=None):
        return [{"roster_id": rid, "starters": list(pp.keys()),
                 "players_points": dict(pp)}
                for rid, pp in (BOX.get(int(week)) or {}).items()]

    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _fake_matchups)
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_draft_picks",
        lambda platform, league_id, season, draft_id=None: list(DRAFT_PICKS))
    monkeypatch.setattr(
        "dashboard_services.season_efficiency.compute_league_season_efficiency",
        lambda ctx: {"by_rid": {
            1: {"actual": 500.0, "optimal": 520.0, "eff": 96.2},
            2: {"actual": 400.0, "optimal": 460.0, "eff": 87.0},
        }})
    monkeypatch.setattr(H, "_wrapped_luck",
                        lambda ctx: (("Alpha", 2.4), ("Gamma", -1.8)))
    yield
    H._WRAPPED_PLAYER_CACHE.clear()
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()


def _personal(team="Alpha", rid=1):
    return H._build_season_personal_slides(
        _ctx(), _summary(), "Expansion League", 2025, team, rid)


def test_personal_cover_four_boxes_and_ppg_arithmetic():
    cover = _personal()[0]
    assert [b["label"] for b in cover["boxes"]] == [
        "Record", "Points for", "Pts / Game", "Finish"]
    nums = {b["label"]: b["num"] for b in cover["boxes"]}
    # Alpha's regular season in the fixture: 3-1 over Weeks 1-4,
    # 90+120+130+125 = 465 points for. The PPG denominator is the
    # games count from the same stats row (W+L+T = 4), never a
    # hardcoded week count: 465 / 4 = 116.25 -> "116.2".
    assert nums["Record"] == "3-1"
    assert nums["Points for"] == "465"
    assert nums["Pts / Game"] == f"{465 / 4:.1f}"
    assert nums["Finish"] == "1st"


def test_personal_cover_verdict_comes_from_posmix_data():
    slides = _personal()
    cover, mix = slides[0], next(s for s in slides if s["kind"] == "posmix")
    total = sum(m["pts"] for m in mix["mix"])
    top = max(mix["mix"], key=lambda m: m["pts"])
    share = top["pts"] / total * 100.0
    assert cover["cover_verdict_strong"] == f"{share:.0f}% of your points"
    assert cover["cover_verdict"].endswith(f"led by {top['best']}.")
    body = H._wrapped_timo_body(cover, scope="personal")
    assert "tw-cover-verdict" in body
    assert f"<strong>{share:.0f}% of your points</strong>" in body


def test_personal_cover_verdict_omitted_without_posmix(monkeypatch):
    monkeypatch.setattr(H, "_wrapped_player_leaders", lambda ctx: {})
    slides = _personal()
    assert all(s["kind"] != "posmix" for s in slides)
    cover = slides[0]
    assert "cover_verdict" not in cover
    body = H._wrapped_timo_body(cover, scope="personal")
    assert "tw-cover-verdict" not in body


def test_league_cover_champion_identity_boxes_and_verdict():
    slides = H._build_wrapped_slides(_ctx(), _summary(),
                                      "Expansion League", 2025,
                                      include_players=False)
    cover = slides[0]
    # Champion identity grouped under the title; the league name is
    # the identity block's meta line.
    assert cover["big"] == "Alpha"
    assert cover["sub"] == "Expansion League"
    assert [b["label"] for b in cover["boxes"]] == [
        "Champion record", "Total points", "Highest week", "Closest game"]
    nums = {b["label"]: b["num"] for b in cover["boxes"]}
    assert nums["Champion record"] == "3-1"  # the summary's own field
    # League total: 465 + 430 + 380 + 345 across the four fixture teams.
    assert nums["Total points"] == "1,620"
    assert nums["Highest week"] == "135.0"
    assert nums["Closest game"] == "10.0"
    assert cover["cover_verdict"].startswith("Alpha took the crown at 3-1")
    assert "decided by 10.0" in cover["cover_verdict"]


def test_weekly_covers_overview_boxes():
    import pandas as pd
    df = pd.DataFrame([
        {"week": 3, "owner": "Alpha", "points": 150.5, "matchup_id": 1,
         "finalized": True, "roster_id": "r1"},
        {"week": 3, "owner": "Beta", "points": 90.2, "matchup_id": 1,
         "finalized": True, "roster_id": "r2"},
        {"week": 3, "owner": "Gamma", "points": 120.0, "matchup_id": 2,
         "finalized": True, "roster_id": "r3"},
        {"week": 3, "owner": "Delta", "points": 119.4, "matchup_id": 2,
         "finalized": True, "roster_id": "r4"},
    ])
    ctx = {"platform": "sleeper", "league_id": "L1",
           "resolved_league_id": "L1", "season": 2026,
           "league": {"name": "Test League"}, "df_weekly": df,
           "players_map": {}}
    league_cover = H._build_weekly_wrapped_slides(
        ctx, "Test League", 2026, 3, include_players=False)[0]
    assert [b["label"] for b in league_cover["boxes"]] == [
        "TOTAL PTS", "TOP SCORE · Alpha", "CLOSEST MARGIN"]
    personal = H._build_weekly_personal_slides(
        ctx, "Test League", 2026, 3, "Alpha", "r1")
    pcover = personal[0]
    assert [b["label"] for b in pcover["boxes"]] == [
        "YOUR SCORE", "BETA", "MARGIN", "NEXT WEEK"]
    nums = {b["label"]: b["num"] for b in pcover["boxes"]}
    assert nums["YOUR SCORE"] == "150.5" and nums["MARGIN"] == "60.3"
    # The weekly verdict slot renders the deck's own headline.
    body = H._wrapped_timo_body(pcover, scope="personal", weekly=True,
                                team_name="Alpha")
    assert "tw-cover-verdict" in body
    assert "tw-cover-team" in body and "Alpha" in body


def test_cover_contents_numbers_match_final_slide_order():
    slides = _personal()
    slides.append({"kind": "recap", "eyebrow": "2025 RECAP", "num": False,
                   "big": "", "dp": 0, "suffix": "", "label": "", "sub": "",
                   "recap": {}})
    html = H._wrapped_overlay_markup(slides, {}, season=2025,
                                     scope="personal", team="Alpha")
    cover_html = html.split("data-kind='cover'", 1)[1].split("</section>", 1)[0]
    assert "tw-cover-contents" in cover_html
    entries = re.findall(
        r"tw-cc-n'>(\d+)</span><span class='tw-cc-t'>([^<]+)</span>",
        cover_html)
    # Slides 3 and 4 plus the finale, numbered by their real
    # positions in the deck the user pages through.
    assert [n for n, _t in entries] == ["03", "04", f"{len(slides):02d}"]
    assert entries[0][1] == "Position Mix"  # slide 3 is the posmix slide
    assert entries[-1][1] == "The Finish"   # the recap finale
    assert html.count("<section") == len(slides)


def test_my_season_cover_inherits_overview():
    from dashboard_services.my_season import (
        aggregate_portfolio, build_my_season_slides)
    from test_my_season_wrapped import _two_leagues
    agg = aggregate_portfolio(_two_leagues())
    slides = build_my_season_slides(agg, 2026, "Kaedon")
    cover = slides[0]
    labels = [b["label"] for b in cover["boxes"]]
    assert labels == ["Leagues", "Combined record",
                      "In playoff position", "Win rate"]
    win_box = cover["boxes"][-1]
    assert win_box["text"] == f"{agg['win_pct'] * 100:.1f}%"
    # No headline/posmix data exists in this deck: the verdict is
    # omitted, and the shared contents list still renders.
    html = H.render_my_season_wrapped_overlay(agg, 2026, "Kaedon")
    cover_html = html.split("data-kind='cover'", 1)[1].split("</section>", 1)[0]
    assert "tw-cover-contents" in cover_html
    assert "tw-cover-verdict" not in cover_html


def test_cover_css_uses_shared_templates():
    verdict = _rule(".tw-cover-verdict")
    assert "rgba(56, 189, 248, .10)" in verdict
    contents = _rule(".tw-cover-contents li")
    assert "border-top:" in contents
    assert "border-radius: 999px" not in CSS


# ── Fix 2: View Your Recap CTA, right side of the ready row ────────

def test_recap_cta_row_is_space_between_flex():
    # The row carrying the sentence + launcher is a flex row: the
    # sentence takes the left, the button the right (approved mock).
    rule = _rule(".os-matchup-next.os-recap-cta-row")
    assert "display: flex" in rule
    assert "justify-content: space-between" in rule
    assert "align-items: center" in rule


def test_recap_cta_button_is_not_full_width():
    rule = _rule(".os-matchup-next .wrapped-launch")
    assert "background: #122d4b" in rule
    assert "color: #fff" in rule
    assert "display: flex" in rule
    # Right-side row button: it keeps its own size, never the old
    # full-width block, and never a pill.
    assert "width: 100%" not in rule
    assert "flex: 0 0 auto" in rule
    assert "border-radius: var(--radius-pill)" in rule  # boxy 8px
    assert "border-radius: 999px" not in CSS
    assert "padding: 10px 18px" in rule
    assert "font-size: 14px" in rule
    assert "font-weight: 700" in rule


def test_recap_cta_row_markup_shares_the_sentence_row():
    # dashboard_page.py: the wrapped launcher row is the one div
    # carrying both the ready sentence and the launcher, tagged
    # with the row class the CSS above keys on.
    src = (Path(__file__).resolve().parent.parent
           / "dashboard_services" / "pages"
           / "dashboard_page.py").read_text(encoding="utf-8")
    row = src.index("os-recap-cta-row")
    assert src.index('"Your Recap is ready. "', row) > row
    assert src.index("_launcher_nm(", row) > row


def test_recap_cta_button_carries_star_as_only_icon():
    # The shared launcher markup: a classic five-point star and the
    # label, no sparkle, no trailing arrow entity.
    html = H._wrapped_launcher_html("/wrapped", label="View Your Recap")
    assert "fa-solid fa-star" in html
    assert "fa-wand" not in html and "&rarr;" not in html
    assert "> View Your Recap</button>" in html


def test_recap_cta_star_icon_visible_again():
    rule = _rule(".os-matchup-next .wrapped-launch i")
    assert "display: none" not in rule
    assert "display: inline-block" in rule


def test_recap_cta_hover_is_a_button_hover():
    rule = _rule(".os-matchup-next .wrapped-launch:hover")
    assert "background:" in rule
    assert "text-decoration: underline" not in rule


def test_other_launchers_keep_the_pill():
    # The base launcher (History etc.) is untouched by the CTA scope.
    rule = _rule(".wrapped-launch")
    assert "linear-gradient" in rule
    assert "border-radius: 999px" not in CSS


# ── Fix 2b: the button reaches the row's far right on the REAL
# markup (2026-12-31). #4076's fixture held only the sentence and
# the button, so space-between put the button flush right; the real
# launcher also emits its empty overlay mount AFTER the button, and
# that mount is a third flex item -- it took the far-right slot and
# held the button one full free-space gap off the card's right edge
# on the live dashboard. The mount's box comes out of the row.

def test_launcher_emits_mount_after_button():
    # The real-markup structure the row actually contains: button,
    # then the mount div, then the bootstrap script. This ordering
    # is what made the mount a flex item in the row.
    html = H._wrapped_launcher_html("/wrapped", label="View Your Recap")
    assert html.index("wrapped-launch") < html.index("id='wrappedMount'")
    assert html.index("id='wrappedMount'") < html.index("<script>")


def test_recap_cta_mount_box_removed_from_row():
    # display:contents: the mount generates no box, so the row is
    # back to two flex items (sentence, button) and space-between
    # puts the button at the card content's right edge. The overlay
    # the mount hosts is position:fixed, so it renders as before.
    rule = _rule('.os-matchup-next.os-recap-cta-row > div[id$="Mount"]')
    assert "display: contents" in rule


def test_recap_cta_mount_fix_scoped_to_the_row():
    # Other launcher placements (History, Weekly, My Season) are
    # not in this row; their mounts keep the default block box.
    assert CSS.count('id$="Mount"') == 1


# ── Fix 3: tap zones anchor to the stage on desktop ─────────────────

def test_tap_zones_anchor_to_stage_on_desktop():
    prev_m, nxt_m = _anchored_rule(".wrapped-tap-prev"), \
        _anchored_rule(".wrapped-tap-next")
    prev, nxt = prev_m.group("body"), nxt_m.group("body")
    assert "left: calc(50% - var(--wrap-w) / 2)" in prev
    assert "width: calc(var(--wrap-w) * .4)" in prev
    assert "right: calc(50% - var(--wrap-w) / 2)" in nxt
    assert "width: calc(var(--wrap-w) * .6)" in nxt
    # Vertical extent matches the stage the progress/close chrome
    # is positioned from.
    for body in (prev, nxt):
        assert "top: calc((100vh - var(--wrap-h)) / 2)" in body
        assert "height: var(--wrap-h)" in body
    # The anchored rules ride a >=768px block placed AFTER the base
    # .wrapped-tap rules (equal specificity: later wins -- a block
    # placed with the stage geometry, ~800 lines earlier, silently
    # lost the cascade and the zones stayed viewport-sized).
    base_at = CSS.index("\n.wrapped-tap {")
    for m in (prev_m, nxt_m):
        assert m.start() > base_at
        assert "@media (min-width: 768px)" in CSS[base_at:m.start()]


def test_tap_zones_keep_viewport_rules_below_desktop():
    # Base rules (outside the >=768px block) stay viewport-anchored:
    # below 768px the stage is full-bleed, so 40%/60% of the overlay
    # IS the slide.
    base = _rule(".wrapped-tap")
    assert "width: 40%" in base
    prev = _rule(".wrapped-tap-prev")
    assert "left: 0" in prev
    nxt = _rule(".wrapped-tap-next")
    assert "right: 0" in nxt and "width: 60%" in nxt


def test_chrome_stays_above_tap_zones():
    tap = _rule(".wrapped-tap")
    assert "z-index: 4" in tap
    for sel in (".wrapped-close", ".wrapped-share",
                ".wrapped-link", ".wrapped-pause"):
        assert "z-index: 6" in _rule(sel), sel
