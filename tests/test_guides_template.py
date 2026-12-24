"""Guides index + article template tests.

The guides index groups the articles by category with a chip, date,
and read time per card; each article page opens with a header carrying
its category chip, its own published/updated dates, the site byline, a
computed read time, and section-jump pills generated from the article's
actual h2 sections. Read time is computed from the article's word count
at READ_TIME_WPM. The sitemap carries each guide's own updated date as
its lastmod.

Data-level tests run without the app import; render tests go through
the real Flask stack via the ``offline_client`` fixture.
"""

import re

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


def _html(client, path):
    r = client.get(path)
    assert r.status_code == 200, f"{path} -> {r.status_code}"
    return r.get_data(as_text=True)


# ── Read time ────────────────────────────────────────────────────────────────

def test_read_time_computed_from_word_count():
    from routes.guides_content import (
        READ_TIME_WPM,
        guide_read_minutes,
        guide_word_count,
    )

    assert READ_TIME_WPM == 200
    body_400 = "<p>" + " ".join(["word"] * 400) + "</p>"
    assert guide_word_count(body_400) == 400
    assert guide_read_minutes(body_400) == 2
    # Markup does not count as words, and the floor is 1 minute.
    assert guide_word_count("<p>short <strong>guide</strong></p>") == 2
    assert guide_read_minutes("<p>short guide</p>") == 1
    assert guide_read_minutes("") == 1


def test_every_guide_has_a_real_read_time():
    from routes.guides_content import GUIDE_ORDER, GUIDES, guide_read_minutes

    for slug in GUIDE_ORDER:
        minutes = guide_read_minutes(GUIDES[slug]["body"])
        # The legacy guides run 1,000+ words, so 5-6 minutes at 200 wpm;
        # the pin is the honest range, not a decorative number. The
        # Week 9 Panic Meter deep dive (2,200+ words of full-board
        # evidence) honestly runs longer, so its cap is per-slug.
        cap = 12 if slug == "panic-meter-week-9" else 8
        assert 4 <= minutes <= cap, f"{slug} read time {minutes} min"


# ── Index grouping ───────────────────────────────────────────────────────────

def _latest_slugs():
    """The view's Latest strip: 3 newest by published date, ties in
    GUIDE_ORDER order."""
    from routes.guides_content import GUIDE_ORDER, GUIDES

    return [
        slug for _i, slug in sorted(
            enumerate(GUIDE_ORDER),
            key=lambda p: ((GUIDES[p[1]].get("published") or ""), -p[0]),
            reverse=True,
        )[:3]
    ]


def test_index_groups_guides_by_category(offline_client):
    from routes.guides_content import (
        GUIDE_CATEGORY_CHIPS,
        GUIDE_CATEGORY_ORDER,
        GUIDE_ORDER,
        GUIDES,
    )

    html = _html(offline_client, "/guides")
    latest = _latest_slugs()

    # Category headers render once each, in canonical order, for every
    # category that still has guides after the Latest strip takes its 3.
    rendered = [
        category for category in GUIDE_CATEGORY_ORDER
        if any(
            (GUIDES[slug].get("category") or "Guides") == category
            and slug not in latest
            for slug in GUIDE_ORDER
        )
    ]
    header_at = []
    for category in rendered:
        marker = f'<div class="guide-cathead"><h3>{category}</h3>'
        assert marker in html, f"missing category header: {category}"
        header_at.append(html.index(marker))
    assert header_at == sorted(header_at)

    # Each non-Latest guide card sits inside its own category's segment,
    # with the category chip, the updated date, and a read time on the
    # card. A Latest guide's only card sits in the Latest strip instead.
    segments = {}
    for i, category in enumerate(rendered):
        start = header_at[i]
        end = header_at[i + 1] if i + 1 < len(rendered) else len(html)
        segments[category] = html[start:end]
    latest_at = html.index('<div class="guide-cathead"><h3>Latest</h3>')
    latest_segment = html[latest_at:header_at[0]]
    for slug in GUIDE_ORDER:
        guide = GUIDES[slug]
        category = guide["category"]
        if slug in latest:
            assert f'href="/guides/{slug}"' in latest_segment, (
                f"{slug} card is not in the Latest strip"
            )
            assert f'href="/guides/{slug}"' not in segments[category], (
                f"{slug} card is duplicated under {category}"
            )
            continue
        segment = segments[category]
        assert f'href="/guides/{slug}"' in segment, (
            f"{slug} card is not under {category}"
        )
        chip_label = GUIDE_CATEGORY_CHIPS[category][0]
        assert f">{chip_label}</span>" in segment
        assert "min read" in segment
    # Every guide appears exactly once on the page: 29 cards total, not
    # 29 category cards plus the Latest strip repeating 3 of them.
    assert len(GUIDE_ORDER) == 29
    assert html.count('class="guide-card"') == len(GUIDE_ORDER)


def test_index_lists_each_guide_link_exactly_once(offline_client):
    from routes.guides_content import GUIDE_ORDER

    html = _html(offline_client, "/guides")
    for slug in GUIDE_ORDER:
        assert html.count(f'href="/guides/{slug}"') == 1, (
            f"{slug} link does not appear exactly once on the index"
        )


def test_index_skips_category_emptied_by_latest(offline_client, monkeypatch):
    import routes.public_bp as public_bp

    # A 3-guide index where every guide lands in the Latest strip: both
    # categories lose all their members to Latest, so neither renders an
    # (empty) section or a nav chip, and each guide still appears once.
    monkeypatch.setattr(public_bp, "_GUIDE_ORDER", [
        "two-for-one-consolidation-trade-case",
        "evaluating-a-trade",
        "using-the-trade-calculator",
    ])
    html = _html(offline_client, "/guides")
    assert '<div class="guide-cathead"><h3>Latest</h3>' in html
    assert '<div class="guide-cathead"><h3>Trade Case Studies</h3>' not in html
    assert '<div class="guide-cathead"><h3>Guides</h3>' not in html
    assert 'href="#guide-cat-trade-case-studies"' not in html
    assert html.count('class="guide-card"') == 3
    for slug in ("two-for-one-consolidation-trade-case",
                 "evaluating-a-trade", "using-the-trade-calculator"):
        assert html.count(f'href="/guides/{slug}"') == 1


def test_index_cards_label_the_top_date_as_updated(offline_client):
    html = _html(offline_client, "/guides")

    # The card-top date is the guide's updated date and must say so: the
    # bottom of the card already reads "Published <date>", so a bare top
    # date left readers unable to tell which was which (6 of 15 guides
    # have differing published/updated pairs). The article page labels
    # both; the index now matches its wording.
    assert '<span class="guide-date">Updated Oct 2, 2026</span>' in html
    assert '<span class="guide-date">Oct 2, 2026</span>' not in html


# ── Article header ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("slug", ["dynasty-trade-value", "waiver-wire-and-faab"])
def test_article_header_chip_dates_byline_and_chapter_list(offline_client, slug):
    from routes.guides_content import GUIDES, guide_read_minutes, guide_sections

    guide = GUIDES[slug]
    html = _html(offline_client, f"/guides/{slug}")

    # Full category name on the article chip, per-article date line, the
    # site byline, and the computed read time.
    assert f'<span class="guide-chip"' in html
    assert f'>{guide["category"]}</span>' in html
    published_long = "Jun 15, 2026" if slug == "dynasty-trade-value" else "Oct 2, 2026"
    assert f"Published {published_long}" in html
    assert "Updated Oct 2, 2026" in html
    assert "By" in html and "hoodiekj" in html and "founder of BR Fantasy" in html
    assert f"{guide_read_minutes(guide['body'])} min read" in html

    # The chapter list is generated from the article's actual h2 sections:
    # one numbered row per section, row title matches the heading text, and
    # each row target exists as an id in the rendered body.
    sections = guide_sections(guide["body"])
    assert len(sections) >= 5
    toc = html.split('<nav class="guide-toc"', 1)[1].split("</nav>", 1)[0]
    rows = re.findall(
        r'<a class="guide-toc-row" href="#guide-sec-([^"]+)">'
        r'<span class="guide-toc-num">(\d\d)</span>'
        r'<span class="guide-toc-title">([^<]+)</span>',
        toc,
    )
    assert [(anchor, title) for anchor, _num, title in rows] == [
        (anchor, title) for anchor, title in sections
    ]
    assert [num for _anchor, num, _title in rows] == [
        f"{i:02d}" for i in range(1, len(sections) + 1)
    ]
    for anchor, _title in sections:
        assert f'id="guide-sec-{anchor}"' in html


def test_article_chapter_list_is_rows_not_pills_with_smooth_scroll(offline_client):
    html = _html(offline_client, "/guides/dynasty-trade-value")

    # Chapter list, not pills: the labelled nav with numbered rows renders,
    # and no anchor in it carries the old pill shape.
    assert '<nav class="guide-toc" aria-label="In this guide">' in html
    assert '<div class="guide-toc-label">In this guide</div>' in html
    assert '<span class="guide-toc-num">01</span>' in html
    assert 'class="guide-toc-arrow"' in html
    toc_css = html.split(".guide-toc{", 1)[1].split(".guide-catnav{", 1)[0]
    assert "border-radius:999px" not in toc_css
    assert "border-radius:var(--radius-sm)" in toc_css

    # Smooth scroll is scoped to guide article pages, sections carry a
    # sticky-header scroll margin, and the landed section flashes.
    assert "html:has(.guide-article-page){scroll-behavior:smooth;}" in html
    assert ".guide-article-page .static-section-title{scroll-margin-top:" in html
    assert "@keyframes guide-sec-flash" in html
    assert ".static-section-title:target" in html


def test_article_prev_next_nav_structure(offline_client):
    from routes.guides_content import GUIDE_ORDER, GUIDES

    # A middle guide carries both links. The nav is one hairline-framed
    # <nav>, not a static-section card with its own top border stacked on
    # top of the card frame (the double frame the phone QA flagged).
    slug = "superflex-vs-1qb"
    idx = GUIDE_ORDER.index(slug)
    prev_slug, next_slug = GUIDE_ORDER[idx - 1], GUIDE_ORDER[idx + 1]
    html = _html(offline_client, f"/guides/{slug}")
    nav = html.split('<nav class="guide-prevnext"', 1)[1].split("</nav>", 1)[0]
    assert 'aria-label="More guides"' in html
    assert "static-section" not in nav
    assert 'style="margin-left:auto;"' not in nav

    # Each link is a flex segment whose arrow lives in its own fixed span
    # next to the title span, so the arrow stays attached to the title
    # instead of orphaning onto its own line when the title wraps.
    assert (
        f'<a class="guide-pn-link guide-pn-prev" href="/guides/{prev_slug}">'
        '<span class="guide-pn-arrow" aria-hidden="true">&larr;</span>'
        f'<span class="guide-pn-title">{GUIDES[prev_slug]["title"]}</span></a>'
    ) in nav
    assert (
        f'<a class="guide-pn-link guide-pn-next" href="/guides/{next_slug}">'
        f'<span class="guide-pn-title">{GUIDES[next_slug]["title"]}</span>'
        '<span class="guide-pn-arrow" aria-hidden="true">&rarr;</span></a>'
    ) in nav

    # The alignment rules live in the stylesheet: the next link's auto
    # left margin (what keeps it right-aligned when it wraps under the
    # previous link on a phone) and the single top hairline on the nav.
    pn_css = html.split(".guide-prevnext{", 1)[1].split("/* Chapter jumps", 1)[0]
    assert "display:flex" in pn_css and "flex-wrap:wrap" in pn_css
    assert "border-top:1px solid var(--border)" in pn_css
    assert "background" not in pn_css
    assert ".guide-pn-next{" in pn_css and "margin-left:auto" in pn_css
    assert ".guide-pn-arrow{flex:none;" in pn_css

    # Edge guides render only the link they have, still inside the nav.
    first = _html(offline_client, f"/guides/{GUIDE_ORDER[0]}")
    assert 'class="guide-pn-link guide-pn-prev"' not in first
    assert 'class="guide-pn-link guide-pn-next"' in first
    last = _html(offline_client, f"/guides/{GUIDE_ORDER[-1]}")
    assert 'class="guide-pn-link guide-pn-prev"' in last
    assert 'class="guide-pn-link guide-pn-next"' not in last


# ── Shared table style + article head alignment ─────────────────────────────

# The new guides that carry stat tables: the four Dynasty Outlook
# "full lines" tables. (The Week 9 Panic Meter board is not a table;
# it rides the .guide-board component pinned further down.)
_TABLE_GUIDES = (
    "dynasty-outlook-washington-burden-golden",
    "dynasty-outlook-olave-flowers-mcmillan",
    "dynasty-outlook-chase-st-brown-lamb",
    "dynasty-outlook-burden-tate-golden",
)


def test_new_guide_tables_use_the_shared_guide_table_style():
    from routes.guides_content import GUIDES

    for slug in _TABLE_GUIDES:
        body = GUIDES[slug]["body"]
        # One shared class inside a scroll wrapper, no per-table inline
        # styles left for the class to fight with. The Outlook tables
        # also carry the do-table modifier (navy header, the Outlook
        # card language) on the same shared class.
        assert '<div class="guide-table-scroll"><table class="guide-table do-table">' in body, slug
        assert "<table style=" not in body, slug
        assert '<td style=' not in body and '<th style=' not in body, slug
        # Numeric columns carry the right-align class in header and body.
        assert '<th class="num">' in body and '<td class="num">' in body, slug


def test_panic_meter_week9_board_uses_the_graphic_component():
    from routes.guides_content import GUIDES

    body = GUIDES["panic-meter-week-9"]["body"]
    # The board is the Panic Meter graphic's component now, not a table:
    # one shared board class, no table markup, no inline styles.
    assert '<div class="guide-board">' in body
    assert "<table" not in body
    assert 'style="' not in body

    rows = body.split('<div class="pm-row ')[1:]
    assert len(rows) == 12
    expected = [
        ("Ashton Jeanty", "8", "pm-panic", "Panic",
         "6 carries, split even with Washington. The lead role is gone."),
        ("J.K. Dobbins", "8", "pm-panic", "Panic",
         "4 carries to Coleman's 17. The flip stuck for a second week."),
        ("Tucker Kraft", "7", "pm-panic", "Panic",
         "3 targets in a 45-point game. Golden and Watson took 18."),
        ("D'Andre Swift", "6", "pm-worry", "Worry",
         "3.1 points after 27.9 last week. No catches on one target."),
        ("Zay Flowers", "6", "pm-worry", "Worry",
         "3 catches for 6 yards. Lamar is on IR, Brissett takes over."),
        ("Jared Goff", "6", "pm-worry", "Worry",
         "170 yards, no touchdowns, against a soft Miami defense."),
        ("Derrick Henry", "5", "pm-worry", "Worry",
         "17 carries for 57 yards. His third dud in four weeks."),
        ("Jameson Williams", "5", "pm-worry", "Worry",
         "2 targets while St. Brown took 10. His share is 8 percent."),
        ("Sam LaPorta", "5", "pm-worry", "Worry",
         "Under 7.5 points three straight weeks. Targets capped at 5."),
        ("Quinshon Judkins", "5", "pm-worry", "Worry",
         "15 carries for 43 yards against the softest run defense in the league."),
        ("Kyren Williams", "4", "pm-monitor", "Monitor",
         "9.1 points. Corum took 11 carries again. The split is settling."),
        ("Jaxon Smith-Njigba", "2", "pm-relax", "Relax",
         "10 targets in a 17-point game. The role is untouched."),
    ]
    for row, (name, score, band_cls, band, line) in zip(rows, expected):
        assert row.startswith(band_cls + '">'), (name, row[:40])
        assert f'<span class="pm-name">{name}</span>' in row
        assert f'<div class="pm-num">{score}</div>' in row
        assert f'<div class="pm-band">{band}</div>' in row
        # The segmented meter: ten segments, filled count equals score.
        assert row.count('<span class="pm-seg on"></span>') == int(score)
        assert row.count('<span class="pm-seg') == 10
        # The evidence line carries over verbatim from the old board.
        assert f'<p class="pm-line">{line}</p>' in row


_OUTLOOK_SLUGS = (
    "dynasty-outlook-washington-burden-golden",
    "dynasty-outlook-olave-flowers-mcmillan",
    "dynasty-outlook-chase-st-brown-lamb",
    "dynasty-outlook-burden-tate-golden",
)


def test_dynasty_outlook_articles_use_the_card_component():
    from routes.guides_content import GUIDES

    for slug in _OUTLOOK_SLUGS:
        body = GUIDES[slug]["body"]
        # Three photo-led player cards per article, no inline styles.
        assert body.count('<div class="do-card">') == 3, slug
        assert 'style="' not in body, slug
        # Each card's name bar carries the player's own full-line
        # numbers, taken from the article's stat table.
        tbl = re.search(r'<table.*?</table>', body, re.S).group(0)
        for r in re.findall(r'<tr>(.*?)</tr>', tbl, re.S):
            cells = [re.sub(r'<[^>]+>', '', c).strip() for c in
                     re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', r, re.S)]
            if cells and cells[0] != "Player":
                name, pts, exp = cells[0], cells[1], cells[2]
                assert f'<span class="do-name">{name}</span>' in body, (slug, name)
                assert f'{pts} PTS/G &middot; {exp} EXP/G' in body, (slug, name)
        # The poll strip closes the article in the graphic's framing.
        assert '<div class="do-poll">' in body, slug
        assert '<div class="do-poll-q">Who you taking?</div>' in body, slug


def test_outlook_namebar_wraps_instead_of_clipping_numbers(offline_client):
    html = _html(
        offline_client, "/guides/dynasty-outlook-washington-burden-golden")
    namebar_css = html.split(".do-namebar{", 1)[1].split("}", 1)[0]
    # A long name plus the numbers can exceed a phone's card width:
    # the bar wraps (numbers drop to their own right-aligned line)
    # rather than clipping the Expected/g figure at the card edge.
    assert "flex-wrap:wrap" in namebar_css
    assert ".do-nums{margin-left:auto" in html


def test_trade_windows_groups_carry_the_graphic_verdicts():
    from routes.guides_content import GUIDES

    body = GUIDES["trade-windows-week-7"]["body"]
    for cls, label, verdict in (
        ("tw-trap", "The trap", "Trap"),
        ("tw-buy", "Buy before the window", "Buy"),
        ("tw-sell", "Sell before the window", "Sell"),
        ("tw-hold", "Hold through it", "Hold"),
    ):
        assert f'<div class="tw-group {cls}">' in body, cls
        assert f'<span class="tw-group-label">{label}</span>' in body, cls
        assert f'<span class="tw-verdict">{verdict}</span>' in body, cls
    assert 'style="' not in body


def test_tate_polls_render_as_versus_blocks():
    from routes.guides_content import GUIDES

    body = GUIDES["carnell-tate-trade-polls"]["body"]
    assert body.count('<div class="poll-vs">') == 8
    for side_a, side_b in (
        ("Carnell Tate", "Garrett Wilson + a 2028 first-round pick"),
        ("Carnell Tate", "Matthew Golden"),
        ("Carnell Tate + a 2027 third", "Emeka Egbuka + a 2027 first"),
        ("Carnell Tate + Chuba Hubbard", "Justin Jefferson + Isaiah Likely"),
        ("Carnell Tate + DeVonta Smith", "Puka Nacua"),
        ("Carnell Tate + a 2028 second", "2028 and 2029 first-round picks"),
        ("Carnell Tate", "Jeremiyah Love"),
        ("Carnell Tate + a 2028 third", "Luther Burden III"),
    ):
        assert f'<div class="poll-side">{side_a}</div>' in body, side_a
        assert f'<div class="poll-side right">{side_b}</div>' in body, side_b
    assert body.count('<span class="poll-vs-badge">VS</span>') == 8
    assert 'style="' not in body


def test_new_guide_photos_use_the_shared_guide_photo_class():
    from routes.guides_content import GUIDES

    # Uniformity rule: every photo in the new guides (featured and
    # per-player alike) rides the one .guide-photo template; no guide
    # carries its own inline photo styles.
    photo_guides = (
        "panic-meter-week-9",
        "dynasty-outlook-washington-burden-golden",
        "dynasty-outlook-olave-flowers-mcmillan",
        "dynasty-outlook-chase-st-brown-lamb",
        "dynasty-outlook-burden-tate-golden",
        "trade-windows-week-7",
        "carnell-tate-trade-polls",
    )
    for slug in photo_guides:
        body = GUIDES[slug]["body"]
        assert '<img class="guide-photo" src=' in body, slug
        assert "<img src=" not in body, slug
        assert 'style="' not in body, slug


def test_article_table_style_and_head_alignment_rules(offline_client):
    html = _html(offline_client, "/guides/panic-meter-week-9")

    # The shared table rules live in the guide stylesheet: hairline row
    # dividers, headers bottom-aligned on one baseline, numeric columns
    # right-aligned, and min widths on the wide columns so the wrapper
    # scrolls on a phone instead of crushing them.
    table_css = html.split(".guide-table-scroll{", 1)[1].split(
        "/* One photo template", 1)[0]
    assert "overflow-x:auto" in table_css
    assert ".guide-table th{" in table_css
    assert "vertical-align:bottom" in table_css
    assert "border-bottom:1px solid var(--border)" in table_css
    assert ".guide-table .num{text-align:right" in table_css
    assert ".guide-table .col-main{min-width:" in table_css
    assert ".guide-table .col-text{min-width:" in table_css

    # A rendered stat table sits inside the scroll wrapper (checked on a
    # Dynasty Outlook article; the Week 9 board is a component, below).
    outlook = _html(
        offline_client, "/guides/dynasty-outlook-olave-flowers-mcmillan")
    assert '<div class="guide-table-scroll"><table class="guide-table do-table">' in outlook

    # The Panic Meter board stylesheet rules live in the same style
    # block: unfilled segments in the graphic's #e2e8f0, filled segments
    # carrying the softened tier color, navy score numerals.
    board_css = html.split(".guide-board{", 1)[1].split(
        "/* One photo template", 1)[0]
    assert ".guide-board .pm-seg{" in board_css
    assert "background:#e2e8f0" in board_css
    assert ".guide-board .pm-panic .pm-seg.on{background:#f08750;}" in board_css
    assert ".guide-board .pm-panic .pm-band{color:#ea580c;}" in board_css
    assert ".guide-board .pm-relax .pm-seg.on{background:#57bd7d;}" in board_css
    assert "color:#122d4b" in board_css

    # The rendered Week 9 page shows the board component, not a table.
    assert '<div class="guide-board">' in html
    assert '<table class="guide-table">' not in html

    # Article head: the chip is an unbreakable label and the dates drop
    # to their own line on narrow phones rather than squeezing it.
    head_css = html.split(
        ".guide-article-head .guide-card-top{", 1)[1].split(
        "/* One shared table style", 1)[0]
    assert "flex-wrap:wrap" in head_css
    assert ".guide-article-head .guide-chip{flex:none;white-space:nowrap;}" in head_css
    assert "@media(max-width:560px)" in head_css

    # The one photo template lives in the same stylesheet.
    photo_css = html.split(".guide-article-page .guide-photo{", 1)[1].split(
        "}", 1)[0]
    assert "display:block" in photo_css and "width:100%" in photo_css
    assert "border-radius:12px" in photo_css and "margin:6px 0 14px" in photo_css


# ── Sitemap ──────────────────────────────────────────────────────────────────

def test_sitemap_lastmod_comes_from_each_guides_updated_date(offline_client):
    from routes.guides_content import GUIDE_ORDER, GUIDES

    xml = _html(offline_client, "/sitemap.xml")
    for slug in GUIDE_ORDER:
        block = re.search(
            rf"<url><loc>[^<]*/guides/{slug}</loc>(.*?)</url>", xml
        )
        assert block, f"sitemap is missing /guides/{slug}"
        assert f"<lastmod>{GUIDES[slug]['updated']}</lastmod>" in block.group(1)
    # Static entries carry no lastmod; only guides gained one.
    privacy = re.search(r"<url><loc>[^<]*/privacy</loc>(.*?)</url>", xml)
    assert privacy and "<lastmod>" not in privacy.group(1)


# ── Latest strip + category chip nav + first case study ─────────────────────

def test_index_latest_strip_leads_with_newest_article(offline_client):
    html = _html(offline_client, "/guides")

    latest_at = html.index('<div class="guide-cathead"><h3>Latest</h3>')
    first_group_at = html.index(
        '<div class="guide-cathead"><h3>Trade Case Studies</h3>'
    )
    assert latest_at < first_group_at
    latest = html[latest_at:first_group_at]
    # The newest articles (published 2026-12-24, the AdSense Dec 31
    # wave) lead the strip: the dynasty offseason calendar is the first
    # Latest card, and the strip holds exactly 3 cards.
    assert latest.count('class="guide-card"') == 3
    first_card = latest.index('class="guide-card"')
    a1_card = latest.index('href="/guides/dynasty-offseason-calendar"')
    assert first_card < a1_card < first_card + 200


def test_index_category_chips_link_to_existing_section_anchors(offline_client):
    from routes.guides_content import GUIDE_CATEGORY_ORDER

    html = _html(offline_client, "/guides")
    nav = html.split('<nav class="guide-catnav">', 1)[1].split("</nav>", 1)[0]
    for category in GUIDE_CATEGORY_ORDER:
        anchor = "guide-cat-" + category.lower().replace(" ", "-")
        assert f'href="#{anchor}"' in nav, f"chip missing for {category}"
        assert f'id="{anchor}"' in html, f"section anchor missing: {anchor}"


def test_first_case_study_renders_with_both_tables(offline_client):
    html = _html(
        offline_client, "/guides/two-for-one-consolidation-trade-case"
    )
    assert "Two Receivers for an Elite Running Back" in html
    assert "Published Oct 30, 2026" in html
    # Both value tables and the closing bottom line render.
    assert html.count("<table") == 2
    for needle in ("Bijan Robinson", "Drake London", "Tetairoa McMillan",
                   "Justin Fields", "1,101", "604", "494", "1,011", "529",
                   "438", "1,108", "988"):
        assert needle in html, f"case study is missing {needle}"
    assert '<div class="highlight-box">' in html
    assert "Bottom line:" in html
    # The quotable finding and the method/data note are part of the article.
    assert "The finding:" in html
    assert "Data and method:" in html
    assert "October 30," in html
