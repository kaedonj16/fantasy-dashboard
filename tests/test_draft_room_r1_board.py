"""Hybrid board guards for the Draft Room (approved 2026-12-11).

The board uses the approved Photo Ledger look shared with the Draft
Database board: team columns split under navy header cards with tight
gutters, the headshot as a full-height left rail in every filled cell,
the name wrapping by word beside it, and the pick's labelled Pick score /
Value pair (or its flag) in a strip anchored to the cell bottom. No
initials anywhere on board cells.
Live states (on the clock, your picks, last pick, keepers, traded picks)
keep their marks in the new grammar.
"""

import re
from pathlib import Path

from dashboard_services.pages.draft_room_page import build_draft_room_body


REPO = Path(__file__).resolve().parents[1]


def _body():
    # The .dr-* rules live in the versioned static/draft_room.css; read the
    # built body and the stylesheet together, as the browser does.
    css = (REPO / "static" / "draft_room.css").read_text(encoding="utf-8")
    return build_draft_room_body(None, None, None, is_guest=True) + css


def _source():
    return (REPO / "static" / "draft_room.js").read_text(encoding="utf-8")


def _cell_inner(source):
    return source.split("function cellInner(pn){", 1)[1].split(
        "\n  function buildBoard()", 1
    )[0]


def _board_section(body):
    return body.split("Hybrid board (approved 2026-12-11", 1)[1].split(
        "/* Best Available panel", 1
    )[0]


def test_board_columns_split_with_tight_gutters_and_navy_headers():
    body = _body()
    source = _source()

    # Columns separated top to bottom: 4px gutters on desktop, 3px on
    # phones, hairlines inside a column, board padding framing the strips.
    assert ".dr-board { display: grid; column-gap: 4px; row-gap: 0; min-width: max-content; padding: 10px;" in body
    assert "column-gap: 3px; padding: 6px;" in body
    assert "border-left: 1px solid #c9d8e8; border-right: 1px solid #c9d8e8;" in body
    # Navy header card per team column.
    assert ".dr-colhead { position: sticky; top: 0; z-index: 6; background: #122d4b;" in body
    assert "border-radius: 8px 8px 0 0;" in body.split(".dr-colhead {", 1)[1].split("}", 1)[0]
    # Round labels still stick to the left as their own light rail column.
    assert ".dr-rowhead { position: sticky; left: 0; z-index: 5;" in body
    # Columns keep the wide minimum on desktop and step down on phones;
    # the rail column is 34px / 26px to match.
    assert "minmax(' + (_phoneBoard ? 108 : 168) + 'px, 1fr)" in source
    assert "(_phoneBoard ? '26px' : '34px')" in source
    # The corner reads Rd like the mock strip head.
    assert '<div class="dr-colhead dr-rowhead dr-corner">Rd</div>' in source


def test_hybrid_cell_geometry_rail_name_and_bottom_strip():
    body = _body()

    # Cell height hugs the hybrid content; the cell is a flex column so the
    # strip anchors to its bottom.
    assert "height: 96px; min-height: 96px;" in body
    assert "display: flex; flex-direction: column; position: relative; overflow: hidden;" in body
    # Headshot rail: full height, fills the left edge, cover, top-anchored.
    assert ".dr-ph { position: relative; width: 64px; align-self: stretch;" in body
    assert ".dr-ph img { position: absolute; inset: 0; display: block; width: 100%; height: 100%;" in body
    assert "object-fit: cover; object-position: center top;" in body
    # Phone rail narrows like the mock.
    assert ".dr-ph { width: 36px; }" in body
    # Name block is vertically centered beside the rail and wraps by word:
    # no truncation, no mid-word breaks, no clamp.
    assert ".dr-cell-body { flex: 1; min-width: 0; align-self: center; padding: 14px 8px 4px 0;" in body
    name_rule = body.split(".dr-cell-name {", 1)[1].split("}", 1)[0]
    assert "font-size: 13.5px" in name_rule
    assert "overflow-wrap: break-word" in name_rule
    assert "anywhere" not in name_rule
    assert "max-height" not in name_rule
    assert "white-space: nowrap" not in name_rule
    # Bottom strip anchored to the cell bottom, tinted from the cell --pos.
    assert ".dr-cell-strip { flex: none; display: flex; align-items: center; min-height: 21px;" in body
    assert "border-top: 1px solid var(--border);" in body.split(".dr-cell-strip {", 1)[1].split("}", 1)[0]
    # Position reads as plain coloured text in the meta line, not a badge.
    assert ".dr-cell-pos { font-weight: 800; }" in body
    # No pill radius is introduced by the board rules.
    board = _board_section(body)
    assert "999px" not in board


def test_board_headshot_resolution_and_no_initials():
    source = _source()

    assert "function drBoardHsHtml(pl){" in source
    helper = source.split("function drBoardHsHtml(pl){", 1)[1].split(
        "\n  function cellInner(pn){", 1
    )[0]
    # Picks carry no headshot field: resolve the full pool record first.
    assert "playersById[String(pl.id)]" in helper
    assert "full.espnHeadshot" in helper
    # ESPN id builds the canonical full headshot URL.
    assert "'https://a.espncdn.com/i/headshots/nfl/players/full/' + eid + '.png'" in helper
    # Existing builder remains the next fallback (Sleeper CDN / team logo).
    assert "playerImgUrl(full.id != null ? full : pl)" in helper
    # No initials anywhere on board cells: no initials markup in the helper
    # or the cell builder, and a missing headshot returns the blank rail.
    assert "dr-hs" not in helper
    assert "ini" not in helper
    assert "return '<div class=\"dr-ph\"></div>';" in helper
    assert "onerror=\"this.remove()\"" in helper
    assert "pos !== 'DEF'" in helper
    inner = _cell_inner(source)
    assert "drBoardHsHtml(pl)" in inner
    assert "dr-hs" not in inner
    assert "drHsHtml(pl, '')" not in inner


def test_filled_cell_pick_band_and_bottom_strip_priority():
    source = _source()
    inner = _cell_inner(source)

    # Pick number in its own small band at the top-right, as round.pick.
    assert '<span class="dr-cell-num">\' + roundPickStr(pn) + \'</span>' in inner
    body = _body()
    num_rule = body.split(".dr-cell-num {", 1)[1].split("}", 1)[0]
    assert "top: 0; right: 0" in num_rule
    assert "border-bottom-left-radius: 6px" in num_rule
    # One bottom-strip occupant: Last pick flag, then KEEP, then the
    # traded-away owner, then a traded-in YOU, and only then the pair.
    filled = inner.split("var _strip = '';", 1)[1]
    order = [
        filled.index("dr-cell-lastflag"),
        filled.index("dr-cell-keepflag"),
        filled.index("dr-cell-owner"),
        filled.index("dr-cell-mineflag"),
        filled.index("dr-cell-pairside"),
    ]
    assert order == sorted(order)
    assert '<span class="dr-cell-lastflag">Last pick</span>' in inner
    assert "pn === justPick" in inner
    assert "'<div class=\"dr-cell-strip' + (_stripPair ? ' dr-cell-strip-pair' : '') + '\">' + _strip + '</div>'" in inner
    # Meta: position as coloured plain text beside the team.
    assert '<span class="dr-cell-pos" style="color:\' + posColor(pl.position) + \'">' in inner

    assert ".dr-cell-lastflag {" in body
    assert ".dr-cell-strip {" in body


def test_strip_pair_is_labelled_pick_score_and_value():
    source = _source()
    inner = _cell_inner(source)

    # The pair (approved cell treatment): Pick score on the left in its
    # psColor band, Value on the right, each number with its label in the
    # markup, so neither ever renders as a bare number.
    assert '<span class="dr-cell-pairlab">Pick score</span>' in inner
    assert '<span class="dr-cell-psnum" style="color:\' + psColor(_cvps) + \'">' in inner
    assert "var _cvps = relPS(pl, pn);" in inner
    assert '<span class="dr-cell-pairlab">Value</span>' in inner
    assert '<span class="dr-cell-valnum">\' + Math.round(pl.val) + \'</span>' in inner
    # The pair only fills the strip when no flag claimed it.
    assert "if (!_strip){" in inner
    assert "_stripPair = !!_pair;" in inner
    # The old Value / Pick Score toggle is gone: the strip always carries
    # both numbers, so nothing switches the cell's number any more.
    assert "_cellShowPs" not in source
    assert "drCellToggle" not in source
    body = _body()
    assert "drCellToggle" not in body
    assert ".dr-cell-strip-pair { justify-content: space-between; }" in body
    assert ".dr-cell-pairlab {" in body
    assert ".dr-cell-psnum {" in body
    assert ".dr-cell-valnum {" in body
    # On phones the pair wraps inside the strip, labels intact.
    assert ".dr-cell-strip-pair { flex-wrap: wrap; row-gap: 1px; }" in body


def test_empty_and_on_the_clock_cells():
    source = _source()
    inner = _cell_inner(source)
    empty = inner.split("if (!pl){", 1)[1].split("return eh;", 1)[0]

    # On the clock: label inside the empty cell, and no photo markup at all
    # in the empty branch (the headshot helper is only called for picks).
    assert '<span class="dr-cell-otc">On the clock</span>' in empty
    assert "pn === state.current" in empty
    assert "drBoardHsHtml" not in empty
    # Upcoming empties show the pick number; the centered round.pick is kept
    # only for owned/traded empties, under their flags.
    assert '<span class="dr-cell-num">\' + pn + \'</span>' in empty
    assert "else if (isMyPick(pn) || _eown)" in empty
    assert '<span class="dr-cell-mineflag">YOU</span>' in empty
    assert "tradedOwnerLabel(pn)" in empty

    body = _body()
    assert ".dr-cell-otc {" in body
    # The pulsing ring still marks the current cell.
    assert ".dr-cell-current { box-shadow: inset 0 0 0 2px var(--accent,#38bdf8); z-index: 1; animation: drPulse" in body
    assert ".dr-cell-empty { background: var(--card); }" in body
    assert "border-style: dashed" not in body.split(".dr-cell-empty {", 1)[1].split("}", 1)[0]


def test_you_marker_only_on_viewer_column_and_owned_picks():
    source = _source()
    board = source.split("function buildBoard(){", 1)[1].split(
        "\n  // Per-cell CSS var", 1
    )[0]

    # The header pill renders only for a column the viewer fully owns, with
    # the seat name under it; partial ownership keeps name + star, no pill.
    assert "ownsAllInColumn(s) ? '<span class=\"dr-youpill\">YOU</span><span class=\"dr-colhead-name\">'" in board
    assert "ownsAny ? ' ★' : ''" in board
    assert board.count("dr-youpill") == 1
    # Filled home-slot picks carry no in-cell YOU flag (the header pill and
    # the mine wash mark them); the flag is for traded-in picks only.
    inner = _cell_inner(source)
    assert "slotOnClock(pn, state.teams, state.order) !== state.slot" in inner

    body = _body()
    assert ".dr-colhead-name {" in body
    assert ".dr-cell-mine { box-shadow: inset 3px 0 0 var(--accent,#38bdf8);" in body
    assert ".dr-cell-claimed { box-shadow: inset 3px 0 0 var(--warning); }" in body
