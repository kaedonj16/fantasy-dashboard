"""Grouped ESPN headshot sweep (2026-12-21): every surface that renders a
player photo must use the better ESPN headshot, not just the stored
espnHeadshot string.

The players index stores the espnHeadshot URL for only ~500 of ~5,925
players, but carries an espnID for nearly all of them (including every
IDP). Surfaces that read the stored string alone silently drop the photo
(or fall back to Sleeper's 250-350px thumb) for most players. These tests
pin the espnID derivation at each fixed site, functionally for the
helpers and at source level for the wiring.
"""

import ast
from pathlib import Path


ROOT = Path(__file__).parents[1]

GRAY_ID = "11742"          # Cedric Gray, LB: espnID only, no stored URL
GRAY_ESPN_ID = "4429834"
COOK_STORED = "https://a.espncdn.com/i/headshots/nfl/players/full/4379399.png"


def _extract_fn(path: Path, name: str, extra_globals=None):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            ns = dict(extra_globals or {})
            exec(compile(ast.Module(body=[node], type_ignores=[]),
                         str(path), "exec"), ns)
            return ns[name]
    raise AssertionError(f"{name} not found in {path}")


def _fake_index():
    return {
        GRAY_ID: {"name": "Cedric Gray", "espnID": GRAY_ESPN_ID},
        "8138": {"name": "James Cook III", "espnHeadshot": COOK_STORED,
                 "espnID": "4379399"},
    }


# --- Functional: the canonical derivation in app.py -------------------------

def test_rz_espn_headshot_derives_from_espn_id():
    fn = _extract_fn(ROOT / "app.py", "_rz_espn_headshot",
                     {"load_players_index": _fake_index})
    assert fn(GRAY_ID) == (
        f"https://a.espncdn.com/i/headshots/nfl/players/full/{GRAY_ESPN_ID}.png"
    )
    # Stored URL still wins for players that have one.
    assert fn("8138") == COOK_STORED
    assert fn("999999") == ""
    assert fn("") == ""


def test_seo_headshot_helper_derives_from_espn_id():
    fn = _extract_fn(ROOT / "routes" / "seo_pages_bp.py",
                     "_espn_headshot_from_meta")
    assert fn({"espnID": GRAY_ESPN_ID}) == (
        f"https://a.espncdn.com/i/headshots/nfl/players/full/{GRAY_ESPN_ID}.png"
    )
    assert fn({"espnHeadshot": COOK_STORED, "espnID": "4379399"}) == COOK_STORED
    assert fn({}) == ""
    assert fn(None) == ""


def test_breakout_headshot_helper_derives_from_espn_id():
    fn = _extract_fn(ROOT / "dashboard_services" / "breakout_api.py",
                     "_espn_headshot_from_meta")
    assert fn({"espnID": GRAY_ESPN_ID}) == (
        f"https://a.espncdn.com/i/headshots/nfl/players/full/{GRAY_ESPN_ID}.png"
    )
    assert fn({"espnHeadshot": COOK_STORED}) == COOK_STORED
    assert fn({}) == ""


# --- Source wiring: server stamps -------------------------------------------

def test_player_details_api_derives_headshot():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert ('"espnHeadshot": _rz_espn_headshot(player_id) '
            'or player_meta.get("espnHeadshot")') in source


def test_weekly_recap_face_derives_headshot():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    face = source.split("def _face_html", 1)[1].split("\ndef ", 1)[0]
    assert "espn = _rz_espn_headshot(pid)" in face


def test_since_last_visit_snapshot_derives_headshot():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    # Derivation unchanged; the derived URL is now right-sized through the
    # combiner (w=110 for the 36px digest discs, 2026-12-22 image pass).
    assert '"headshot": _hires_headshot_url(' in source
    assert '_rz_espn_headshot(spid, pidx) or meta.get("espnHeadshot")' in source


def test_seo_player_page_uses_derived_headshot():
    source = (ROOT / "routes" / "seo_pages_bp.py").read_text(encoding="utf-8")
    # The body hero right-sizes the derived URL via the combiner (w=320
    # for the 160px hero, 2026-12-22 image pass); og:image keeps the raw
    # derived URL.
    assert "headshot=_hires_headshot_url(_espn_headshot_from_meta(meta), 320) or None" in source
    assert "_img = _espn_headshot_from_meta(meta)" in source
    assert 'headshot=meta.get("espnHeadshot")' not in source


def test_breakout_stamps_all_use_derivation():
    source = (ROOT / "dashboard_services" / "breakout_api.py").read_text(
        encoding="utf-8")
    assert source.count("_espn_headshot_from_meta(pmeta)") == 3
    assert "cand['espnHeadshot'] = _espn_headshot_from_meta(pmeta) or None" in source
    assert ("candidate['espnHeadshot'] = "
            "_espn_headshot_from_meta(player_meta) or None") in source
    assert "pmeta.get('espnHeadshot')" not in source
    assert "player_meta.get('espnHeadshot')" not in source


# --- Source wiring: ScoreZone clients ---------------------------------------

def test_scorezone_js_headshots_are_espn_first():
    source = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
    assert "function _headshot(pid, pos)" in source
    helper = source.split("function _headshot(pid, pos)", 1)[1].split("\n  }", 1)[0]
    assert "brPlayerThumbUrl" in helper
    assert "espnHeadshot" in helper
    # Feed avatar routes through the helper; Moments media resolves
    # ESPN-first inline (its renderer is harness-extracted on its own).
    # The _eventHtml call is typeof-guarded: several feed harnesses
    # extract _eventHtml without the helper and must fall back to the
    # Sleeper thumb instead of throwing (CI caught the unguarded call).
    assert "_headshot(stHead ? stHead.pid : ev.pid, ev.pos)" in source
    assert "typeof _headshot === 'function'" in source
    moments = source.split("function _momentMediaHtml", 1)[1].split(
        "function _momentsRailHtml", 1)[0]
    assert "brPlayerThumbUrl" in moments
    assert "espnHeadshot" in moments
    assert ("avSrc = 'https://sleepercdn.com/content/nfl/players/thumb/'"
            not in source)
    assert ("src = 'https://sleepercdn.com/content/nfl/players/thumb/' + ev.pid"
            not in source)


def test_app_js_game_sheet_headshots_are_espn_first():
    source = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "function gsHeadshot(pid, pos)" in source
    helper = source.split("function gsHeadshot(pid, pos)", 1)[1].split("\n  }", 1)[0]
    assert "brPlayerThumbUrl" in helper
    assert "espnHeadshot" in helper
    assert "gsHeadshot(ev.pid, ev.pos)" in source
    assert "gsHeadshot(p.id, gr.pos)" in source
    assert ("src=\"https://sleepercdn.com/content/nfl/players/thumb/' + esc(ev.pid)"
            not in source)
    assert ("src=\"https://sleepercdn.com/content/nfl/players/thumb/' + esc(p.id)"
            not in source)
