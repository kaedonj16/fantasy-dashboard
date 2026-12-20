"""Static-asset carry-over: a deploy must not discard unchanged bundles.

The big versioned bundles (dashboard.min.css, public.min.js, ...) are
not precached -- they live in the asset bucket via stale-while-revalidate.
Activate used to delete the whole outgoing bucket, so any deploy that
changed one asset made the next launch re-download every bundle --
including byte-identical ones -- before it could paint styled.

The fix: utils/sw_cache.py derives the NEW build's versioned URL set
(static_asset_urls) and build_sw_text substitutes it into the built
worker as STATIC_ASSET_URLS (the same channel as CACHE_NAME). Activate
copies an outgoing entry into the new cache only when its exact URL --
version token included -- is in that set. The token is the content hash
of the file it names, so a changed asset's old URL misses the set by
construction.

These tests prove:
  * the derived set carries the URLs pages actually emit (source and
    minified served forms, the app.js-derived bundles, precache entries
    verbatim), each token being the MD5 of the bytes on disk;
  * changing an asset's bytes moves its URL out of the set;
  * (node, behavioural) activate carries an unchanged versioned entry,
    refuses a changed-token entry, refuses unversioned and non-/static/
    entries, and leaves the page bucket and offline shell untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "static"
TEMPLATE = (STATIC / "sw.js").read_text(encoding="utf-8")

from utils import sw_cache  # noqa: E402

_URLS_DEF_RE = re.compile(r"const STATIC_ASSET_URLS = (\[.*?\]);", re.DOTALL)


def _v(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()[:8]


_DASH_SRC = b"/* dashboard source */\n"
_DASH_MIN = b"/* dashboard minified */\n"
_APP_SRC = b"// app source\n"
_PUBLIC_MIN = b"// public bundle minified\n"
_FEATURES_MIN = b"// features bundle minified\n"
_WEEK_RANGE = b"// week range source\n"


def _tree(tmp_path: Path, dash_min: bytes = _DASH_MIN) -> Path:
    """A static/ tree with the template plus a few known-byte assets."""
    tree = tmp_path / "static"
    tree.mkdir(parents=True)
    (tree / "sw.js").write_text(TEMPLATE, encoding="utf-8")
    (tree / "dashboard.css").write_bytes(_DASH_SRC)
    (tree / "dashboard.min.css").write_bytes(dash_min)
    (tree / "app.js").write_bytes(_APP_SRC)
    (tree / "public.min.js").write_bytes(_PUBLIC_MIN)
    (tree / "app-features.min.js").write_bytes(_FEATURES_MIN)
    (tree / "week_range.js").write_bytes(_WEEK_RANGE)
    return tree


def test_derived_set_carries_the_urls_pages_emit(tmp_path):
    urls = sw_cache.static_asset_urls(_tree(tmp_path))
    # Minified served form (what signed-in pages load) and source form.
    assert f"/static/dashboard.min.css?v={_v(_DASH_MIN)}" in urls
    assert f"/static/dashboard.css?v={_v(_DASH_SRC)}" in urls
    # app.js-derived bundles built by app.py's bespoke builders.
    assert f"/static/public.min.js?v={_v(_PUBLIC_MIN)}" in urls
    assert f"/static/app-features.min.js?v={_v(_FEATURES_MIN)}" in urls
    # Assets pages serve unminified with a content-hash token.
    assert f"/static/week_range.js?v={_v(_WEEK_RANGE)}" in urls
    assert f"/static/app.js?v={_v(_APP_SRC)}" in urls
    # Precache entries ride verbatim (their tokens are already exact).
    assert "/static/BR_Logo.png?v=6c0c4828" in urls
    assert "/static/offline.html" in urls
    # Nothing in the set is outside /static/.
    assert all(u.startswith("/static/") for u in urls)


def test_changed_asset_moves_its_url_out_of_the_set(tmp_path):
    dash_min_v2 = b"/* dashboard minified v2 */\n"
    before = sw_cache.static_asset_urls(_tree(tmp_path / "a"))
    changed = sw_cache.static_asset_urls(_tree(tmp_path / "b", dash_min=dash_min_v2))
    old_url = f"/static/dashboard.min.css?v={_v(_DASH_MIN)}"
    assert old_url in before
    assert old_url not in changed
    assert f"/static/dashboard.min.css?v={_v(dash_min_v2)}" in changed
    # An untouched asset keeps its URL across the same change.
    assert f"/static/public.min.js?v={_v(_PUBLIC_MIN)}" in changed


def test_served_form_used_when_pipeline_would_serve_min(tmp_path, monkeypatch):
    # Pre-build the minified dashboard.css with a fresh sidecar (the CSS
    # sidecar is the source's MD5) so served_name() returns the minified
    # name without a minifier needing to be installed in this env.
    tree = _tree(tmp_path)
    (tree / "dashboard.min.css.src").write_text(hashlib.md5(_DASH_SRC).hexdigest())
    from utils import static_minify

    monkeypatch.setattr(static_minify, "STATIC_DIR", tree)
    monkeypatch.setattr(static_minify, "_CACHE", {})
    urls = sw_cache.static_asset_urls(tree)
    assert f"/static/dashboard.min.css?v={_v(_DASH_MIN)}" in urls


def test_build_sw_text_substitutes_the_url_set(tmp_path):
    tree = _tree(tmp_path)
    built = sw_cache.build_sw_text(tree)
    m = _URLS_DEF_RE.search(built)
    assert m, "built worker must carry a STATIC_ASSET_URLS definition"
    assert set(json.loads(m.group(1))) == set(sw_cache.static_asset_urls(tree))
    # The placeholder was actually replaced, not shipped empty.
    assert "const STATIC_ASSET_URLS = [];" not in built
    # Still exactly one definition of each substituted constant.
    assert len(re.findall(r"const STATIC_ASSET_URLS =", built)) == 1
    assert len(re.findall(r"const CACHE_NAME = '[^']+';", built)) == 1


def test_template_placeholder_is_single_and_empty():
    # The tracked template is the boot fallback: its list stays the empty
    # placeholder (a fallback-served worker carries nothing over, which
    # is the pre-fix behaviour, never a wrong-bytes risk).
    assert len(_URLS_DEF_RE.findall(TEMPLATE)) == 1
    assert "const STATIC_ASSET_URLS = [];" in TEMPLATE


def test_activate_carries_over_before_purging():
    fn_start = TEMPLATE.index("async function carryOverStaticAssets")
    fn = TEMPLATE[fn_start:TEMPLATE.index("self.addEventListener('activate'", fn_start)]
    # Only versioned /static/ URLs, only into the new asset cache, and
    # the page bucket is explicitly skipped as a copy source.
    assert "caches.open(CACHE_NAME)" in fn
    assert "key === PAGE_CACHE_NAME" in fn
    assert "u.pathname.startsWith('/static/')" in fn
    assert "v=" in fn
    assert "valid.has(u.pathname + u.search)" in fn
    # Carry-over runs before the purge in the activate handler, and the
    # purge still spares exactly the two live buckets.
    act = TEMPLATE[TEMPLATE.index("self.addEventListener('activate'"):]
    assert act.index("carryOverStaticAssets()") < act.index("keys.filter(")
    assert "keys.filter(k => k !== CACHE_NAME && k !== PAGE_CACHE_NAME)" in act


def _carryover_block() -> str:
    start = TEMPLATE.index("async function carryOverStaticAssets")
    end = TEMPLATE.index("// ── Fetch", start)
    return TEMPLATE[start:end]


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_carryover_behavior_node():
    """Behavioural: run the real activate handler against fake caches."""
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    harness = r"""
var stores = new Map();
function FakeCache() { this.map = new Map(); }
FakeCache.prototype.keys = function() {
  return Promise.resolve(Array.from(this.map.keys()).map(function(u) { return { url: u }; }));
};
FakeCache.prototype.match = function(req) { return Promise.resolve(this.map.get(req.url)); };
FakeCache.prototype.put = function(req, res) { this.map.set(req.url, res); return Promise.resolve(); };
var caches = {
  open: function(name) {
    if (!stores.has(name)) stores.set(name, new FakeCache());
    return Promise.resolve(stores.get(name));
  },
  keys: function() { return Promise.resolve(Array.from(stores.keys())); },
  delete: function(name) { return Promise.resolve(stores.delete(name)); }
};
var listeners = {};
var self = {
  addEventListener: function(type, fn) { listeners[type] = fn; },
  clients: { claim: function() { return Promise.resolve(); } }
};
var CACHE_NAME = 'br-fantasy-hNEW';
var PAGE_CACHE_NAME = 'br-fantasy-pages-v1';
var STATIC_ASSET_URLS = [
  '/static/dashboard.min.css?v=aaaa1111',
  '/static/week_range.js?v=cccc3333',
  '/static/offline.html'
];
""" + _carryover_block() + r"""
function seed(name, url, val) {
  return caches.open(name).then(function(c) { c.map.set(url, val); });
}
(async function() {
  await seed('br-fantasy-hOLD', 'https://x/static/dashboard.min.css?v=aaaa1111', 'CSS-CURRENT');
  await seed('br-fantasy-hOLD', 'https://x/static/dashboard.min.css?v=bbbb2222', 'CSS-STALE');
  await seed('br-fantasy-hOLD', 'https://x/static/week_range.js?v=cccc3333', 'WR-CURRENT');
  await seed('br-fantasy-hOLD', 'https://x/static/offline.html', 'OFFLINE-OLD');
  await seed('br-fantasy-hOLD', 'https://x/static/app.js', 'APP-UNVERSIONED');
  await seed('br-fantasy-hOLD', 'https://x/trades', 'PAGE-IN-ASSET-BUCKET');
  await seed('br-fantasy-pages-v1', 'https://x/', 'HOME-PAGE');
  await seed('br-fantasy-hNEW', 'https://x/static/offline.html', 'OFFLINE-NEW');
  var done = null;
  listeners.activate({ waitUntil: function(p) { done = p; } });
  await done;
  var fresh = stores.get('br-fantasy-hNEW');
  // (a) Unchanged versioned entries are in the new cache after activate.
  if (fresh.map.get('https://x/static/dashboard.min.css?v=aaaa1111') !== 'CSS-CURRENT') process.exit(3);
  if (fresh.map.get('https://x/static/week_range.js?v=cccc3333') !== 'WR-CURRENT') process.exit(4);
  // (b) A changed version token is NOT carried over.
  if (fresh.map.has('https://x/static/dashboard.min.css?v=bbbb2222')) process.exit(5);
  // (c) Unversioned and non-/static/ entries are NOT carried over; the
  // precached offline shell in the new bucket is not overwritten.
  if (fresh.map.get('https://x/static/offline.html') !== 'OFFLINE-NEW') process.exit(6);
  if (fresh.map.has('https://x/static/app.js')) process.exit(7);
  if (fresh.map.has('https://x/trades')) process.exit(8);
  // (d) The page bucket is untouched (still there, entry intact, and its
  // entries were not copied into the asset bucket); the old bucket is gone.
  if (!stores.has('br-fantasy-pages-v1')) process.exit(9);
  if (stores.get('br-fantasy-pages-v1').map.get('https://x/') !== 'HOME-PAGE') process.exit(10);
  if (fresh.map.has('https://x/')) process.exit(11);
  if (stores.has('br-fantasy-hOLD')) process.exit(12);
  process.exit(0);
})().catch(function(e) { console.error(e); process.exit(13); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "sw_carryover_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=15)
        assert res.returncode == 0, (res.stderr or res.stdout)
