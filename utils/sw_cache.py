"""Content-derived service-worker cache name (no manual version bumps).

Why this exists
---------------
Until 2026-10-29 every PR that shipped JS or CSS had to hand-bump
``CACHE_NAME`` in ``static/sw.js`` (``br-fantasy-vNNN``) plus the synced
pin in ``tests/pin_helpers.py``. Two files edited by nearly every PR
meant nearly every pair of parallel PRs conflicted on them, and the
version numbers cascaded across the queue (v141-v148 claimed in a
single day).

The cache name is now DERIVED from the bytes it exists to invalidate:

* the ``static/sw.js`` template itself (its fetch/precache logic),
* the precache asset set, parsed out of the template's own
  ``PRECACHE_URLS`` (offline shell + brand PNGs), and
* the first-party JS/CSS sources the boot pipeline minifies and pages
  load (``ASSET_FILES`` below: app.js, player_modal.js, dashboard.css,
  critical-home.css, the per-page bundles, ...).

:func:`compute_cache_name` hashes those bytes into
``br-fantasy-h<12 hex>``. At boot, app.py calls :func:`ensure_sw_js`,
which writes the served worker to ``static/sw.built.js`` (gitignored,
the same boot-build pattern as ``app.min.js`` / ``app-features.min.js``)
with the derived name substituted into the template's ``CACHE_NAME``
line, gated by a ``.src`` sidecar so an unchanged asset set is a no-op.
The ``/sw.js`` routes serve the built file; the tracked template is
only the fallback for a boot where the build declined, and its literal
``CACHE_NAME`` is a sane last-manual-version name, never edited again.

Consequences for PR authors: NONE. Ship JS/CSS/backend changes as
usual; when a cached asset's bytes change, the served worker's bytes
change with them, browsers pick up the new worker, and its activate
handler (which deletes every cache except the current asset cache and
the stable page cache) purges the old asset cache. The page cache
(``PAGE_CACHE_NAME`` in sw.js) is deliberately NOT name-derived: page
HTML survives asset-only deploys instead of being wiped with them.
When no cached asset changes, the name is
byte-stable, so backend-only deploys do not roll users' caches.

The built worker also carries STATIC_ASSET_URLS (substituted by
:func:`build_sw_text` through the same channel as CACHE_NAME): the
versioned /static/ URLs the new build serves, derived by
:func:`static_asset_urls` from the same asset set. Before purging,
activate copies an old cache's entry into the new cache when its exact
URL -- version token included -- is in that set, so the runtime-cached
minified bundles (which are not precached) survive a deploy that only
changed some other asset, while a changed asset's old URL misses the
set by construction and is never carried over.

Escape hatch: set the ``SW_CACHE_NAME`` env var to force a specific
cache name (any ``[A-Za-z0-9._-]`` string up to 80 chars). The served
worker then carries that name verbatim until the var is removed. This
is for the day a poisoned cache must be force-rolled by hand; it is
not part of any routine workflow.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"

TEMPLATE_FILENAME = "sw.js"
BUILT_FILENAME = "sw.built.js"
SIDECAR_FILENAME = "sw.built.js.src"

CACHE_NAME_ENV = "SW_CACHE_NAME"
_NAME_SAFE_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
_CACHE_NAME_DEF_RE = re.compile(r"const CACHE_NAME = '([^']+)';")
_STATIC_URLS_DEF_RE = re.compile(r"const STATIC_ASSET_URLS = \[.*?\];", re.DOTALL)
_PRECACHE_BLOCK_RE = re.compile(r"PRECACHE_URLS\s*=\s*\[(.*?)\]", re.DOTALL)
_PRECACHE_ENTRY_RE = re.compile(r"'(/static/[^']+)'")

# First-party sources the boot minify pipeline turns into the bundles
# pages load (app.py's _ensure_* / utils.static_minify.served_name),
# plus the offline shell and web manifest. The precache set is NOT
# repeated here: it is parsed out of the template itself, so editing
# PRECACHE_URLS in sw.js re-derives the name from the right files.
ASSET_FILES = (
    "app.js",
    "player_modal.js",
    "dashboard.css",
    "critical-home.css",
    "offline.html",
    "manifest.json",
    "cheat_sheet.js",
    "custom_selects.js",
    "draft_board_core.js",
    "draft_grade_curve.js",
    "draft_grade_team.js",
    "draft_room.css",
    "draft_room.js",
    "draft_room_wizard.js",
    "font-awesome.css",
    "icons.css",
    "keeper.js",
    "landing_lite.css",
    "paywall.css",
    "paywall.js",
    "pick_score.js",
    "player_page.js",
    "rankings.js",
    "scorezone.js",
    "seo_lite.css",
    "teams.js",
    "week_range.js",
)


def cache_name_override() -> str | None:
    """The SW_CACHE_NAME env override, or None when unset/unsafe."""
    raw = (os.environ.get(CACHE_NAME_ENV) or "").strip()
    if raw and _NAME_SAFE_RE.match(raw):
        return raw
    if raw:
        logger.warning(
            "[sw.js] ignoring %s=%r: not a safe cache name", CACHE_NAME_ENV, raw
        )
    return None


def _template_text(static_dir: Path) -> str:
    return (static_dir / TEMPLATE_FILENAME).read_text(encoding="utf-8")


def _precache_files(template_text: str) -> list[str]:
    """Filenames from the template's PRECACHE_URLS (query strings stripped)."""
    block = _PRECACHE_BLOCK_RE.search(template_text)
    if not block:
        return []
    files = []
    for entry in _PRECACHE_ENTRY_RE.findall(block.group(1)):
        name = entry[len("/static/"):].split("?", 1)[0]
        if name and name not in files:
            files.append(name)
    return files


def _asset_set(template_text: str) -> list[str]:
    """Ordered, de-duplicated files whose bytes feed the cache name."""
    ordered: list[str] = []
    for name in _precache_files(template_text) + list(ASSET_FILES):
        if name not in ordered:
            ordered.append(name)
    return ordered


def _precache_urls(template_text: str) -> list[str]:
    """The template's PRECACHE_URLS entries, verbatim (queries kept)."""
    block = _PRECACHE_BLOCK_RE.search(template_text)
    if not block:
        return []
    return _PRECACHE_ENTRY_RE.findall(block.group(1))


def _version_url(static_dir: Path, name: str) -> str | None:
    """``/static/<name>?v=<token>`` for a file on disk, else None.

    The token is the first 8 hex of the file's MD5 -- the exact rule
    every emitter of versioned asset URLs bottoms out in (app.py's
    ``_static_hash`` / ``_min_asset`` and the page modules' helpers),
    so a URL built here can only ever name the bytes actually in the
    file: if the file's bytes change, its URL here changes with them.
    """
    try:
        data = (static_dir / name).read_bytes()
    except OSError:
        return None
    return f"/static/{name}?v={hashlib.md5(data).hexdigest()[:8]}"


# Bundles app.py builds from ASSET_FILES sources with bespoke builders:
# _ensure_public_js splits app.js at the @public-js marker and
# _ensure_features_js takes the other half plus player_modal.js. They
# are not served_name() of any single asset, so their served filenames
# are listed explicitly. Both builders run BEFORE _ensure_sw_js() at
# boot, so the bytes are on disk when this runs and are hashed from
# disk like everything else; a file that is absent is simply skipped.
_DERIVED_BUNDLE_FILES = (
    "public.js",
    "public.min.js",
    "app-features.js",
    "app-features.min.js",
)


def static_asset_urls(static_dir: Path = STATIC_DIR) -> list[str]:
    """The versioned /static/ URLs the NEW build serves (path+query).

    Substituted into the built worker as STATIC_ASSET_URLS through the
    same build channel as CACHE_NAME. Activate carries an old cache's
    entry into the new cache only when its exact URL -- version token
    included -- is in this set, so an unchanged asset survives a deploy
    while a changed asset can never be carried over.

    The set is derived from the same inputs as the cache name: the
    template's precache entries verbatim (already versioned), then for
    every file in the derived asset set both the source file's URL and
    the URL of the file the minify pipeline serves for it (pages emit
    one or the other depending on the page and on whether minification
    declined; both URLs are content-addressed, so including both can
    never name wrong bytes), plus the app.js-derived bundles above.
    """
    template = _template_text(static_dir)
    urls: list[str] = []

    def _add(url: str | None) -> None:
        if url and url not in urls:
            urls.append(url)

    for entry in _precache_urls(template):
        _add(entry)

    # The served name for a source is decided by utils.static_minify's
    # served_name -- the same function the page renderers use -- but it
    # resolves against its own module-level STATIC_DIR, so consult it
    # only when it would look at THIS tree; otherwise fall back to the
    # mechanical minified-sibling name.
    served_name = None
    try:
        from utils import static_minify

        if static_minify.STATIC_DIR.resolve() == static_dir.resolve():
            served_name = static_minify.served_name
    except Exception:
        served_name = None

    for name in _asset_set(template):
        _add(_version_url(static_dir, name))
        served = None
        if served_name is not None:
            try:
                served = served_name(name)
            except Exception:
                served = None
        if served and served != name:
            _add(_version_url(static_dir, served))
        elif name.endswith((".js", ".css")):
            stem, _, ext = name.rpartition(".")
            _add(_version_url(static_dir, f"{stem}.min.{ext}"))

    for name in _DERIVED_BUNDLE_FILES:
        _add(_version_url(static_dir, name))

    return urls


def compute_cache_name(static_dir: Path = STATIC_DIR) -> str:
    """Derive the cache name from the template + cached asset bytes.

    The template's own CACHE_NAME value is normalised out before
    hashing (the name must not feed itself). Missing files hash as a
    fixed marker, so adding/removing a listed asset also rolls the
    name. Pure function of the tree: no env, no clock, no randomness.
    """
    template = _template_text(static_dir)
    normalised = _CACHE_NAME_DEF_RE.sub("const CACHE_NAME = '';", template, count=1)
    digest = hashlib.md5()  # noqa: S324 (cache key, not a security hash)
    digest.update(b"br-sw-cache-v1\0")
    digest.update(normalised.encode("utf-8"))
    for name in _asset_set(template):
        digest.update(b"\0file:")
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update((static_dir / name).read_bytes())
        except OSError:
            digest.update(b"<missing>")
    return f"br-fantasy-h{digest.hexdigest()[:12]}"


def effective_cache_name(static_dir: Path = STATIC_DIR) -> str:
    """The name the served worker must carry (env override wins)."""
    return cache_name_override() or compute_cache_name(static_dir)


def build_sw_text(static_dir: Path = STATIC_DIR, name: str | None = None) -> str:
    """The template text with CACHE_NAME replaced by the effective name.

    STATIC_ASSET_URLS is substituted the same way, with the new build's
    versioned asset URL set (see :func:`static_asset_urls`). Raises
    ValueError unless the template carries exactly one definition of
    each, so a stray second string can never silently diverge from the
    one the handlers actually use.
    """
    template = _template_text(static_dir)
    matches = _CACHE_NAME_DEF_RE.findall(template)
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one CACHE_NAME definition in static/sw.js, "
            f"found {len(matches)}"
        )
    url_matches = _STATIC_URLS_DEF_RE.findall(template)
    if len(url_matches) != 1:
        raise ValueError(
            f"expected exactly one STATIC_ASSET_URLS definition in "
            f"static/sw.js, found {len(url_matches)}"
        )
    text = _CACHE_NAME_DEF_RE.sub(
        f"const CACHE_NAME = '{name or effective_cache_name(static_dir)}';",
        template,
        count=1,
    )
    return _STATIC_URLS_DEF_RE.sub(
        lambda _m: "const STATIC_ASSET_URLS = "
        + json.dumps(static_asset_urls(static_dir))
        + ";",
        text,
        count=1,
    )


def ensure_sw_js(static_dir: Path = STATIC_DIR) -> str:
    """Write the served worker (sw.built.js) when the derived name moved.

    Same boot-build contract as the bundle builders in app.py: a
    ``.src`` sidecar stores the name the built file was generated for,
    so repeat boots with an unchanged asset set write nothing. Returns
    the filename the /sw.js routes should serve; on ANY failure the
    tracked template is served instead, so the site never breaks.
    """
    try:
        name = effective_cache_name(static_dir)
        built = static_dir / BUILT_FILENAME
        sidecar = static_dir / SIDECAR_FILENAME
        if (
            built.exists()
            and sidecar.exists()
            and sidecar.read_text(encoding="utf-8").strip() == name
        ):
            return BUILT_FILENAME
        built.write_text(build_sw_text(static_dir, name), encoding="utf-8")
        sidecar.write_text(name, encoding="utf-8")
        logger.info("[sw.js] built served worker with cache name %s", name)
        return BUILT_FILENAME
    except Exception as exc:  # build must never break the boot
        logger.info("[sw.js] auto cache-name build declined, serving template: %s", exc)
        return TEMPLATE_FILENAME


def served_sw_path(static_dir: Path = STATIC_DIR) -> Path:
    """Path of the worker to serve right now (built file once boot ran)."""
    built = static_dir / BUILT_FILENAME
    if built.exists() and (static_dir / SIDECAR_FILENAME).exists():
        return built
    return static_dir / TEMPLATE_FILENAME
