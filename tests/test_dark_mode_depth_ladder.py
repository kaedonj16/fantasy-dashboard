"""Dark-mode depth ladder contract.

The Stadium dark ladder shipped too compressed: page #030304 to card
#0a0a0b is a 1.04:1 step, so cards, nested panels and the page all read
as one black slab and the black drop shadows carry no depth (Kaedon's
screenshots, 2026-12-17). The approved widened ladder must keep visible
steps and a 1px inset top highlight in the dark shadow tokens, in every
stylesheet that defines its own dark token block.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["static/dashboard.css", "static/landing_lite.css", "static/seo_lite.css"]
LADDER = ["--bg", "--bg-alt", "--row", "--card", "--card-soft", "--raised"]


def _dark_tokens(css):
    block = re.search(r':root\[data-theme="dark"\]\s*\{([^}]*)\}', css)
    assert block, "dark token block missing"
    return dict(re.findall(r'(--[\w-]+):\s*(#[0-9a-fA-F]{6})\s*;', block.group(1)))


def _lum(hex_color):
    h = hex_color.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))

    def f(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def _contrast(a, b):
    la, lb = _lum(a), _lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def test_dark_ladder_steps_are_visible():
    for rel in FILES:
        tokens = _dark_tokens((ROOT / rel).read_text())
        for name in LADDER + ["--border"]:
            assert name in tokens, f"{rel}: {name} missing from dark block"
        lums = [_lum(tokens[n]) for n in LADDER]
        assert lums == sorted(lums) and len(set(lums)) == len(lums), \
            f"{rel}: ladder must strictly rise bg < bg-alt < row < card < card-soft < raised"
        assert _contrast(tokens["--card"], tokens["--bg"]) >= 1.10, \
            f"{rel}: card must visibly step off the page"
        assert _contrast(tokens["--card-soft"], tokens["--card"]) >= 1.05, \
            f"{rel}: nested panels must visibly step off their card"
        assert _contrast(tokens["--border"], tokens["--card"]) >= 1.35, \
            f"{rel}: border must carry card separation in dark mode"


def test_dark_character_cards_carry_top_highlight():
    # The five .cc-* character cards hardcode their own light shadow and
    # never consume the shadow tokens, so a shared dark-only rule must
    # hand them var(--shadow-sm), which carries the inset highlight.
    css = (ROOT / "static/dashboard.css").read_text()
    cards = [".cc-st-card", ".cc-aw-card", ".cc-fo-card",
             ".cc-inj-card", ".cc-act-card"]
    rules = re.findall(r'([^{}]+)\{([^{}]*)\}', css)
    hits = [(sel, body) for sel, body in rules
            if "box-shadow: var(--shadow-sm)" in body
            and all(f'[data-theme="dark"] {c}' in sel for c in cards)]
    assert hits, "no shared dark rule gives the character cards var(--shadow-sm)"


def test_dark_shadow_tokens_carry_top_highlight():
    for rel in FILES:
        css = (ROOT / rel).read_text()
        block = re.search(r':root\[data-theme="dark"\]\s*\{([^}]*)\}', css).group(1)
        shadows = re.findall(r'--shadow[\w-]*:\s*([^;]+);', block)
        assert shadows, f"{rel}: no dark shadow tokens"
        for value in shadows:
            assert value.strip().startswith(
                "inset 0 1px 0 rgba(255, 255, 255, 0.04)"), \
                f"{rel}: dark shadow token lost its top highlight: {value}"
