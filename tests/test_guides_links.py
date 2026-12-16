"""Guide link liveness: every internal href a guide page renders must
resolve to a registered route, in BOTH the public context and a
league-scoped context.

Regression source (2026-12-16): guide links were prefixed with the
league base even for targets that exist only unscoped
(/dynasty-trade-value-chart, /rankings/*), so the index intro links and
most end-of-article CTAs 404'd for anyone reading inside a league; the
playoff checklist's extra CTA pointed at an unscoped /waivers path that
has never existed (waivers is league-scoped only).
"""

import re
from urllib.parse import urlsplit

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

HREF_RE = re.compile(r'href="([^"]+)"')

# A real league context shape; the guides render league chrome for it
# without needing the league to exist in any database.
SCOPED_PREFIX = "/yahoo/2026/1307110"


def _internal_paths(html):
    paths = set()
    for href in HREF_RE.findall(html):
        if not href.startswith("/") or href.startswith("//"):
            continue
        path = href.split("#", 1)[0].split("?", 1)[0]
        if not path or path.startswith("/static/"):
            continue
        paths.add(path)
    return paths


def _resolves(adapter, path, depth=0):
    """True when the URL map serves this path (redirects followed once
    count, as does a route that exists for another method)."""
    from werkzeug.exceptions import MethodNotAllowed, NotFound
    from werkzeug.routing import RequestRedirect

    try:
        adapter.match(path, method="GET")
        return True
    except RequestRedirect as redir:
        if depth >= 2:
            return False
        return _resolves(adapter, urlsplit(redir.new_url).path, depth + 1)
    except MethodNotAllowed:
        return True
    except NotFound:
        return False


def _all_guide_paths(client):
    from routes.guides_content import GUIDE_ORDER

    pages = ["/guides", f"{SCOPED_PREFIX}/guides"]
    for slug in GUIDE_ORDER:
        pages.append(f"/guides/{slug}")
        pages.append(f"{SCOPED_PREFIX}/guides/{slug}")
    hrefs = set()
    for page in pages:
        r = client.get(page)
        assert r.status_code == 200, f"{page} -> {r.status_code}"
        hrefs |= _internal_paths(r.get_data(as_text=True))
    return hrefs


def test_every_guide_link_resolves_in_both_contexts(offline_client):
    import app as app_mod

    adapter = app_mod.app.url_map.bind("")
    dead = sorted(
        p for p in _all_guide_paths(offline_client) if not _resolves(adapter, p)
    )
    assert not dead, f"guide pages link to unregistered paths: {dead}"


def test_scoped_guide_ctas_point_at_unscoped_only_targets_bare(offline_client):
    """The diagnosed 404s, pinned directly: inside a league, the chart
    and rankings links render WITHOUT the league prefix, while the
    trade calculator keeps it (its scoped route exists)."""
    html = offline_client.get(f"{SCOPED_PREFIX}/guides").get_data(as_text=True)
    assert 'href="/dynasty-trade-value-chart"' in html
    assert 'href="/rankings/dynasty"' in html
    assert f'href="{SCOPED_PREFIX}/trade"' in html
    assert f'href="{SCOPED_PREFIX}/glossary"' in html
    assert f"{SCOPED_PREFIX}/dynasty-trade-value-chart" not in html
    assert f"{SCOPED_PREFIX}/rankings/" not in html

    article = offline_client.get(
        f"{SCOPED_PREFIX}/guides/panic-meter-when-to-worry"
    ).get_data(as_text=True)
    assert 'href="/rankings/rest-of-season"' in article
    assert f"{SCOPED_PREFIX}/rankings/rest-of-season" not in article


def test_checklist_waivers_cta_resolves_in_both_contexts(offline_client):
    public_html = offline_client.get(
        "/guides/fantasy-playoff-checklist"
    ).get_data(as_text=True)
    assert 'href="/waivers?tab=startsit"' not in public_html

    scoped_html = offline_client.get(
        f"{SCOPED_PREFIX}/guides/fantasy-playoff-checklist"
    ).get_data(as_text=True)
    assert f'href="{SCOPED_PREFIX}/waivers?tab=startsit"' in scoped_html
