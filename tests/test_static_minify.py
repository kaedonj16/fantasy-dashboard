"""Boot minify helper: serve *.min.* when rjsmin/rcssmin work, else the source."""
from __future__ import annotations

import shutil
import subprocess

import pytest

from utils import static_minify
from utils.static_minify import (
    best_jsmin,
    esbuild_jsmin,
    safe_jsmin,
    served_name,
    static_hash,
)


def test_missing_file_falls_back_to_original_name():
    assert served_name("definitely-missing-xyz.js") == "definitely-missing-xyz.js"
    assert static_hash("definitely-missing-xyz.js") == "0"


def test_existing_css_serves_source_or_minified():
    name = served_name("font-awesome.css")
    assert name in ("font-awesome.css", "font-awesome.min.css")
    assert static_hash(name) != "0"


# ── esbuild engine (best_jsmin) ───────────────────────────────────────────

_SNIPPET = (
    "function greetTheUserByName(userDisplayName) {\n"
    "  // a long, obvious comment that must disappear\n"
    "  const personalGreetingMessage = `Hello, ${userDisplayName}!`;\n"
    "  return personalGreetingMessage;\n"
    "}\n"
    "const renderedGreetingForThePage = greetTheUserByName('Kaedon');\n"
)


def test_best_jsmin_falls_back_to_safe_jsmin_without_esbuild(monkeypatch):
    monkeypatch.setattr(static_minify, "_esbuild_bin", lambda: None)
    assert best_jsmin(_SNIPPET) == safe_jsmin(_SNIPPET)


def test_esbuild_jsmin_returns_none_without_binary(monkeypatch):
    monkeypatch.setattr(static_minify, "_esbuild_bin", lambda: None)
    assert esbuild_jsmin(_SNIPPET) is None


@pytest.mark.skipif(static_minify._esbuild_bin() is None,
                    reason="esbuild binary not installed")
def test_esbuild_jsmin_actually_transforms():
    out = esbuild_jsmin(_SNIPPET)
    assert out is not None
    assert len(out) < len(_SNIPPET) * 0.8
    assert "long, obvious comment" not in out
    # Local identifiers are renamed (the rjsmin fallback cannot do this),
    # while string/template content survives untouched.
    assert "personalGreetingMessage" not in out
    assert "Hello, " in out


@pytest.mark.skipif(static_minify._esbuild_bin() is None,
                    reason="esbuild binary not installed")
def test_esbuild_jsmin_declines_on_syntax_error():
    assert esbuild_jsmin("function broken( { ;;") is None


@pytest.mark.skipif(
    static_minify._esbuild_bin() is None or shutil.which("node") is None,
    reason="needs esbuild binary and node",
)
def test_esbuild_output_executes_identically(tmp_path):
    """Source and minified output must produce the same runtime result,
    including a template interpolation bound to a renamed local."""
    src = _SNIPPET + "process.stdout.write(renderedGreetingForThePage);\n"
    out = esbuild_jsmin(src)
    assert out is not None
    expected = subprocess.run(
        ["node", "-e", src], capture_output=True, text=True, timeout=30,
    ).stdout
    got = subprocess.run(
        ["node", "-e", out], capture_output=True, text=True, timeout=30,
    ).stdout
    assert expected == "Hello, Kaedon!"
    assert got == expected


@pytest.mark.skipif(static_minify._esbuild_bin() is None,
                    reason="esbuild binary not installed")
def test_esbuild_minifies_real_app_js_smaller_than_rjsmin():
    from pathlib import Path

    text = (Path(static_minify.STATIC_DIR) / "app.js").read_text(
        encoding="utf-8")
    out = esbuild_jsmin(text)
    assert out is not None
    fallback = safe_jsmin(text)
    assert fallback is not None
    assert len(out) < len(fallback)
