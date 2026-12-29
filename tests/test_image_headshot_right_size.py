"""Focused tests for the image/headshot right-sizing pass (2026-12-22).

Kaedon's bar: optimize ONLY where quality is provably preserved. Every
path below was serving the raw 600px ESPN full PNG (~258 KB) into a
small slot; the fix routes it through the site's canonical ESPN combiner
transform (cquality=100, the Dec 21 quality standard) at a width that is
still at least 2x the largest CSS display size of that slot:

- SEO player page hero:    display 160px -> combiner w=320 (og:image raw)
- Win-graph key popover:   display  84px -> combiner w=180
- Since-last-visit digest: display  36px -> combiner w=110
- Team modal roster rows:  display  32px -> combiner w=110 (raw fallback)
- Draft room board rail:   display  64px -> combiner w=160
- Draft room avatar discs: display  44px -> combiner w=128 / hsUrl w=160
- Team logos: 500x500 files displayed <=46px -> stored at 128x128

Source-reading tests, matching the repo's page-test conventions; the
team-logo test reads the real files. No Flask app import.
"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_SRC = (ROOT / "app.py").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
DRAFT_JS = (ROOT / "static" / "draft_room.js").read_text(encoding="utf-8")
SEO_SRC = (ROOT / "routes" / "seo_pages_bp.py").read_text(encoding="utf-8")
USER_PAGES_SRC = (ROOT / "routes" / "user_pages_bp.py").read_text(encoding="utf-8")


# -- SEO player page -----------------------------------------------------------

def test_seo_player_hero_uses_combiner_320():
    assert "def _hires_headshot_url(*args, **kwargs):" in SEO_SRC
    assert (
        "headshot=_hires_headshot_url(_espn_headshot_from_meta(meta), 320) or None"
        in SEO_SRC
    )


def test_seo_og_image_keeps_raw_full_url():
    # Social cards want the big image: og:image / twitter:image still use
    # the untransformed _img value.
    assert "_img = _espn_headshot_from_meta(meta)" in SEO_SRC
    assert "og:image' content='{html.escape(_img)}'" in SEO_SRC


# -- Win-graph key-play popover -------------------------------------------------

def test_win_graph_headshot_uses_combiner_180():
    assert "def _hires_headshot_url(*args, **kwargs):" in USER_PAGES_SRC
    assert 'return _hires_headshot_url(url, 180) if url else ""' in USER_PAGES_SRC


# -- Since-last-visit digest -----------------------------------------------------

def test_slv_snapshot_headshot_uses_combiner_110():
    i = APP_SRC.index("def _slv_roster_snapshot")
    block = APP_SRC[i:i + 4000]
    assert '"headshot": _hires_headshot_url(' in block
    assert 'or meta.get("espnHeadshot") or "", 110' in block


# -- Team modal roster rows -------------------------------------------------------

def test_team_modal_rows_lead_with_combiner_110():
    i = APP_JS.index("const _tmHeadshot")
    block = APP_JS[i:i + 2500]
    assert "_hiResHeadshot(_raw, 110)" in block
    # The raw URL stays in the fallback chain behind the combiner crop.
    assert "srcs.push(_raw);" in block


# -- Draft room -------------------------------------------------------------------

def test_draft_board_rail_uses_combiner_160():
    i = DRAFT_JS.index("function drBoardHsHtml")
    block = DRAFT_JS[i:i + 1200]
    assert "url = _drHiResHeadshot(hs, 160);" in block


def test_draft_avatar_discs_use_combiner_160():
    # Unified with the board rail / hsUrl at w=160 so the same player
    # downloads ONE combiner URL across every draft-room pane instead of
    # a w=128 copy here and a w=160 copy on the board.
    i = DRAFT_JS.index("var drHsHtml")
    block = DRAFT_JS[i:i + 1500]
    assert "_drHiResHeadshot(p.espnHeadshot, 160)" in block


def test_draft_player_img_url_no_longer_delegates_to_w360():
    i = DRAFT_JS.index("var playerImgUrl")
    block = DRAFT_JS[i:i + 900]
    # DEF still prefers the shared helper (local logo path); player photos
    # go through the local hsUrl at w=160, not brPlayerImgUrl's w=360.
    assert "return hsUrl(p.id, p.espnHeadshot);" in block
    assert block.index("pos === 'DEF'") < block.index("return hsUrl")


# -- Team logos --------------------------------------------------------------------

def test_team_logos_stored_at_128():
    # The lint shard installs flask but not Pillow; skip there instead of
    # failing (repo convention for optional heavy deps).
    Image = pytest.importorskip("PIL.Image", reason="Pillow not installed")

    logo_dir = ROOT / "static" / "images" / "team_logos"
    files = sorted(logo_dir.glob("*.png"))
    assert len(files) == 32
    for f in files:
        with Image.open(f) as im:
            assert im.size[0] <= 128 and im.size[1] <= 128, f.name
