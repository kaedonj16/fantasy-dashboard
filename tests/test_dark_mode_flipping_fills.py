"""Guard: no rule may pair a theme-flipping fill with hardcoded white text.

``--text`` and ``--accent`` invert between themes: in light mode they are
navy (#122d4b), in dark mode ``--text`` is near-white (#f4f4f5) and
``--accent`` is light blue (#60a5fa in dashboard.css, #38bdf8 in
landing_lite.css). A rule that fills with one of them and hardcodes
``color: #fff`` therefore reads fine in light mode but is unreadable in
dark mode (white on near-white, or white on light blue at ~2.5:1). That
is exactly how the active dashboard Jump chip (e.g. "Injury Watch")
shipped invisible in dark mode.

Text on a ``var(--text)`` fill must use ``var(--bg)``; text on a
``var(--accent)`` fill must use ``var(--on-accent)``. Both tokens are
white in light mode, so light rendering is unchanged.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS_FILES = [
    ROOT / "static" / "dashboard.css",
    ROOT / "static" / "landing_lite.css",
]

_RULE_RE = re.compile(r"([^{}]+)\{([^{}]*)\}")
_FILL_RE = re.compile(r"background(?:-color)?:\s*var\(--(text|accent)\)(?![-\w])")
_WHITE_TEXT_RE = re.compile(r"(?<!-)color:\s*(#fff|#ffffff|white)\b")


def _violations(css_text):
    """Yield (selector, fill token) for every flipping-fill/white-text rule."""
    for selector, body in _RULE_RE.findall(css_text):
        normalized = " ".join(body.lower().split()).replace(" !important", "")
        fill = _FILL_RE.search(normalized)
        if fill and _WHITE_TEXT_RE.search(normalized):
            yield " ".join(selector.split())[-120:], fill.group(1)


def test_no_flipping_fill_pairs_with_white_text():
    offenders = []
    for path in CSS_FILES:
        for selector, token in _violations(path.read_text(encoding="utf-8")):
            offenders.append(
                f"{path.name}: {selector} (background: var(--{token}) with white text; "
                f"use var(--bg) on --text fills, var(--on-accent) on --accent fills)"
            )
    assert not offenders, (
        "rules pairing a theme-flipping fill with hardcoded white text "
        "are unreadable in dark mode:\n" + "\n".join(offenders)
    )
