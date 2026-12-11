"""Source contracts for the ScoreZone single-live-game default.

Primetime rule (Kaedon, 2026-12-10): when exactly one NFL game is live
(or at halftime), ScoreZone lands on that game instead of 'all' -- the
'all' view renders no field board. The default also fires later, when a
multi-game slate thins down to one live game, but only while the viewer
has never manually tapped a game pill in the current scope.

scorezone.js is a DOM-guarded IIFE; the repo's convention for this file
family is to assert on its source (see test_scorezone_game_strip.py).
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")


def _between(start_marker, end_marker):
    return SCOREZONE_JS.split(start_marker, 1)[1].split(end_marker, 1)[0]


def _helper():
    return _between("function _applySingleLiveDefault()", "function _matchupIsLive")


def _sole():
    return _between("function _soleLiveGameId()", "function _applySingleLiveDefault")


# ── The helper and its sole-live computation ────────────────────────────────
def test_single_live_helper_exists():
    assert "function _applySingleLiveDefault()" in SCOREZONE_JS
    assert "function _soleLiveGameId()" in SCOREZONE_JS


def test_sole_live_counts_live_and_halftime_via_normalized_status():
    sole = _sole()
    # Games are enumerated from the canonical slate options and judged with
    # the same normalized status resolver _anyLive() uses.
    assert "_nflMatchupOptions()" in sole
    assert "_normGameStatus(g)" in sole
    assert "norm === 'live'" in sole
    assert "norm === 'halftime'" in sole


def test_sole_live_only_when_exactly_one():
    sole = _sole()
    assert "liveIds.length === 1" in sole
    assert "liveIds.push(o.id)" in sole
    # No sole game -> the helper changes nothing.
    helper = _helper()
    assert "if (!soleLiveId) return false;" in helper


def test_helper_assigns_the_canonical_filter_not_a_second_state():
    helper = _helper()
    assert "_filters.nfl = soleLiveId;" in helper
    # The pre-existing pill-assignment contract is untouched: exactly one
    # literal pill assignment remains in the file.
    assert SCOREZONE_JS.count("_filters.nfl = next") == 1


def test_helper_only_changes_selection_when_it_actually_changes():
    helper = _helper()
    # Already on the sole live game: no-op (idempotent across polls).
    assert "if (_filters.nfl === soleLiveId) return false;" in helper
    # Only an untouched 'all' view is eligible, and a real change restarts
    # the feed at page 0.
    assert "if (_filters.nfl !== 'all') return false;" in helper
    assert "_feedPage = 0;" in helper


def test_helper_never_bounces_back_to_all():
    helper = _helper()
    # Nothing in the helper ever writes 'all' back over a selection; when
    # the auto-selected game goes final (0 live) the selection stays put.
    assert "_filters.nfl = 'all'" not in helper
    assert '_filters.nfl = "all"' not in helper


def test_helper_skips_partial_slate_loads():
    helper = _helper()
    # A scope load / progressive stream can momentarily show one live game
    # before the rest of the slate lands; that must not lock a pick in.
    assert "_loadingScope" in helper
    assert "_streaming" in helper


# ── Manual override wins ────────────────────────────────────────────────────
def test_touched_flag_defaults_false_and_guards_helper():
    assert "var _nflTouched = false;" in SCOREZONE_JS
    assert "if (_nflTouched) return false;" in _helper()


def test_pill_handler_sets_touched_flag():
    wire = _between("function _wireGameStrip(", "function _wireHeroCards")
    assert "_filters.nfl = next" in wire
    assert "_nflTouched = true;" in wire
    # The flag is set in the pill handler, after the canonical assignment,
    # so tapping 'all' counts as a manual choice too (next can be 'all').
    assert wire.index("_filters.nfl = next") < wire.index("_nflTouched = true;")


def test_scope_switch_resets_touched_flag():
    # The scope-switch handler rebuilds _filters from scratch; it must also
    # clear the touched flag so the rule can fire for the new scope.
    assert (
        "_filters = { nfl: 'all', rostered: 'all', pos: 'all', stat: 'all' };\n"
        "        _nflTouched = false;"
    ) in SCOREZONE_JS


# ── Hook points: state application, full render, partial poll update ──────
def test_helper_runs_when_state_is_applied():
    set_state = _between("function _setState(data)", "function _applyGameLink()")
    assert (
        "if (typeof _applySingleLiveDefault === 'function') "
        "_applySingleLiveDefault();"
    ) in set_state


def test_helper_runs_before_full_render_and_partial_update():
    render = _between("function _render() {", "var TABS = _tabsFor();")
    assert "_applySingleLiveDefault();" in render
    partial = _between("function _partialUpdate() {", "// Update timer text")
    assert "_applySingleLiveDefault();" in partial
