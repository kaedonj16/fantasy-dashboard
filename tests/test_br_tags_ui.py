"""BR tag UI surfaces: static contract tests.

Pins the shared chip component, the evidence popover pattern, the
minimized pick-feed callout, and the cheat sheet no-wrap guarantee
(Kaedon: the chip stays inline on the name line, the name truncates,
the chip never drops to a second line).
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


def test_shared_chip_component_in_core():
    core = _read("static", "draft_board_core.js")
    assert "function brTagChipHtml(tag)" in core
    assert "brTagChipHtml: brTagChipHtml" in core
    assert "data-tip" in core  # evidence popover rides the chip


def test_chip_css_on_every_surface_no_pill_radius():
    surfaces = [
        _read("dashboard_services", "pages", "cheat_sheet_page.py"),
        _read("static", "draft_room.css"),
        _read("routes", "draft_db_bp.py"),
    ]
    for src in surfaces:
        assert ".br-tag-chip" in src
        start = src.index(".br-tag-chip { position")
        block = src[start:start + 500]
        assert "white-space:nowrap" in block.replace(" ", "")
        assert "999px" not in block
        # Popover: the site's data-tip pattern on hover / tap-focus.
        assert ".br-tag-chip::after" in src
        assert "attr(data-tip)" in src


def test_cheat_sheet_chip_never_wraps():
    page = _read("dashboard_services", "pages", "cheat_sheet_page.py")
    # The no-wrap guarantee: single nowrap flex line for name + chips,
    # chip is inflexible, so tight space truncates the name instead.
    assert re.search(r"\.cs-pcell\s*\{\s*flex-wrap:\s*nowrap", page)
    assert ".cs-pcell .br-tag-chip" in page
    js = _read("static", "cheat_sheet.js")
    # Chip renders in the name cell slot, redraft only.
    assert "brChip" in js and "C.brTagChipHtml(x.brTag)" in js
    # Filter narrows through visiblePlayer, never re-ranks.
    assert "state.tagFilter" in js
    assert "x.brTag.verb !== state.tagFilter" in js
    # Filter group exists in the page chrome.
    assert 'id="csTagF"' in page
    assert 'data-tag="Upside Shot"' in page
    # Edition stamp is surfaced from the board payload.
    assert "br_tag_edition" in js and "BR takes:" in js


def test_draft_room_chip_callout_and_recap():
    js = _read("static", "draft_room.js")
    assert "function brChipFor(p)" in js
    assert "state.type !== 'redraft'" in js  # v1 redraft gate
    # Best Available rows carry the chip on the name line.
    assert "esc(p.name) + brChipFor(p)" in js
    # Team detail rows carry the chip beside Pick Score.
    assert js.count("brChipFor(p)") >= 2
    # Callout is one compact line: verb, name, at most 6 evidence words.
    assert "function _brCalloutsHtml(allTeams)" in js
    assert "slice(0, 6)" in js
    assert "function _brCallsHtml(allTeams)" in js
    assert "BR calls in this draft" in js
    css = _read("static", "draft_room.css")
    callout = css[css.index(".dr-br-callout"):]
    callout = callout[:callout.index("}")]
    assert "font-size:11px" in callout.replace(" ", "")
    assert "white-space:nowrap" in callout.replace(" ", "")


def test_draft_db_chip_and_filter():
    bp = _read("routes", "draft_db_bp.py")
    assert "function brTagChipHtml(tag)" in bp
    assert "brTagChipHtml(it.br_tag)" in bp          # ADP explorer rows
    assert "brTagChipHtml(c.tag_at_pick)" in bp     # historical board cells
    assert "ddb-bt" in bp and "'br_take'" in bp      # filter group wired
    assert "BR called it" in _read(
        "dashboard_services", "pages", "draft_recap_page.py")


def test_draft_surfaces_display_target_not_buy():
    # Kaedon (2026-12-28): drafting isn't buying. The DATA verb
    # stays "Buy"; every DRAFT surface displays "Target".
    core = _read("static", "draft_board_core.js")
    assert "function brTagDisplayVerb(verb)" in core
    assert "verb === 'Buy' ? 'Target' : verb" in core
    assert "brTagDisplayVerb: brTagDisplayVerb" in core
    room = _read("static", "draft_room.js")
    assert "_brVerb(x.tag.verb)" in room  # feed callout + recap rows
    page = _read("dashboard_services", "pages", "cheat_sheet_page.py")
    # Filter keeps the data value, shows the draft label.
    assert 'data-tag="Buy" aria-pressed="false">Target</button>' in page
    bp = _read("routes", "draft_db_bp.py")
    assert "tag.verb === 'Buy' ? 'Target' : tag.verb" in bp
    assert 'data-v="buy">Target</button>' in bp
    assert "buy: 'Target'" in bp
    recap = _read("dashboard_services", "pages", "draft_recap_page.py")
    assert '"Target" if tag.get("verb") == "Buy"' in recap
    # Data layer untouched: the store still speaks "Buy".
    store = _read("dashboard_services", "br_tags.py")
    assert 'VERBS = ("Fade", "Buy", "Upside Shot")' in store


def test_player_modal_strip():
    js = _read("static", "player_modal.js")
    assert 'id="pmBrTagStrip"' in js
    assert "/api/br-tag/" in js
    # The redraft treatment (Kaedon, 2026-12-29): navy BR Target pill
    # (Buy displays as Target in the modal, as on draft surfaces),
    # the record's short headline on the collapsed line - never the
    # raw first evidence line - and ONE picture panel on expand:
    # succession chips and/or the projection dumbbell, both built
    # from the server-derived display block.
    assert "disp.verb_label" in js and "br-tag-pill" in js
    assert "disp.headline" in js
    assert "br-succ-chip" in js and "br-dumbbell" in js
    assert "disp.picture" in js and "disp.succession" in js
    assert "What changes this:" in js
    assert "Redraft · As of" in js and "Expires" in js
    # Dynasty trade-market value never renders in this strip: the
    # renderer reads no market field off the tag payload.
    assert "market_value" not in js and "market_pos_rank" not in js
    css = _read("static", "dashboard.css")
    assert ".br-tag-strip" in css
    assert ".br-tag-pill" in css and "#122d4b" in css
    assert ".br-dumbbell" in css and ".br-spots-tag" in css
    start = css.index(".br-tag-strip {")
    strip_css = css[start:css.index(".player-modal-header {", start)]
    assert "999px" not in strip_css
    # The boxy spots tag uses the small radius, not a pill radius.
    spots = css[css.index(".br-spots-tag {"):]
    assert "border-radius: 5px" in spots[:spots.index("}")]


def test_player_modal_strip_history_state_has_no_live_framing():
    # State-aware framing (Kaedon, 2026-12-29): live framing (navy
    # BR Target pill, confidence, succession/dumbbell picture) is
    # for a current-edition, non-expired record only. Expired /
    # graded records render in the muted history treatment - a
    # "Past BR call" chip, no confidence line, no live picture.
    js = _read("static", "player_modal.js")
    assert "t.state === 'live' && !disp.history" in js
    assert "br-tag-hist-chip" in js and "Past BR call" in js
    assert "br-tag-strip-history" in js
    # The live pill is built only inside the live branch: the pill
    # markup appears exactly once, after the isLive branch opens.
    assert js.count("br-tag-pill-br") == 1
    live_at = js.index("if (isLive) {")
    assert live_at < js.index("br-tag-pill-br")
    # The "What changes this" live footer is live-only too.
    assert "isLive && triggerText" in js
    css = _read("static", "dashboard.css")
    assert ".br-tag-hist-chip" in css
    start = css.index(".br-tag-hist-chip {")
    block = css[start:css.index("}", start)]
    assert "#122d4b" not in block  # history chip is muted, not navy
    assert "999px" not in block
