"""No-un-fill refresh regression tests (Kaedon, 2026-12-24).

The bug: opening the PWA painted the personalized dashboard, the
background refresh then swapped in the fresh document -- the generic
(per-league cached) body, whose viewer sections are pending mounts --
and whole columns of filled sections were replaced by those mounts.
The fill script never re-runs after a swap, so the placeholders sat
forever while the refresh modal still announced "You're up to date",
and the header stayed the guest header from the cached shell.

The governing rule: a refresh updates data IN PLACE, site-wide.
Sections and cards stay painted; only the content inside them
changes. These tests drive the REAL brSwapChangedSections (extracted
from static/app.js) and the REAL dashboard fill script (rendered by
dashboard_page.py) against a fake DOM:

(a) generic body + mocked section API -> fills complete;
(b) a refresh swap with a fresh generic document must NOT revert any
    filled section to a mount/placeholder, while league-level content
    (standings) still updates and the sections whose data was
    preserved are reported for the atomic section-data refresh;
(c) a swap whose fresh side carries updated FILLED content updates
    the values in place;
(d) the fill-completion surface the refresh settle gate polls:
    brRunDashboardFills stays unresolved while a mount is pending and
    resolves once the fills land;
(e) the hero fill: a signed-in page whose hero answer comes back
    ready+empty (per-request viewer miss) keeps the mount and
    recovers on retry, while a guest page still unwraps to the
    generic strip.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")

from dashboard_services.pages import dashboard_page as dp  # noqa: E402
from dashboard_services.pages import offseason_dashboard_page as odp  # noqa: E402

FILL_JS = dp._dash_generic_fill_script("sleeper", 2026, "abc")
FILL_JS = FILL_JS.replace("<script>", "", 1).replace("</script>", "", 1)


def _swap_block() -> str:
    start = APP_JS.index("var SECTION_SKIP_IDS")
    end = APP_JS.index("// Pages that can be swapped in place", start)
    return APP_JS[start:end]


_WORLD = r"""
var window = globalThis;
var scriptReRunnable = function () { return true; };
var reexecScripts = function () {};
function T(v) { this.nodeType = 3; this.nodeValue = v; this.parentNode = null; }
var VOID_TAGS = { BR: 1, IMG: 1, INPUT: 1, META: 1, LINK: 1, HR: 1 };
function El(tag, attrs, children) {
  this.nodeType = 1; this.tagName = String(tag).toUpperCase();
  this._attrs = []; this._dataset = {}; this.childNodes = []; this.parentNode = null;
  var self = this;
  Object.keys(attrs || {}).forEach(function (k) { self.setAttribute(k, attrs[k]); });
  (children || []).forEach(function (c) { self.appendChild(typeof c === 'string' ? new T(c) : c); });
}
El.prototype.setAttribute = function (name, value) {
  value = String(value);
  for (var i = 0; i < this._attrs.length; i++) {
    if (this._attrs[i].name === name) { this._attrs[i].value = value; this._syncData(name, value); return; }
  }
  this._attrs.push({ name: name, value: value }); this._syncData(name, value);
};
El.prototype._syncData = function (name, value) {
  if (name.indexOf('data-') !== 0) return;
  var key = name.slice(5).replace(/-([a-z])/g, function (m, c) { return c.toUpperCase(); });
  this._dataset[key] = value;
};
El.prototype.getAttribute = function (name) {
  for (var i = 0; i < this._attrs.length; i++) if (this._attrs[i].name === name) return this._attrs[i].value;
  return null;
};
El.prototype.hasAttribute = function (name) { return this.getAttribute(name) !== null; };
El.prototype.removeAttribute = function (name) {
  this._attrs = this._attrs.filter(function (a) { return a.name !== name; });
};
El.prototype.appendChild = function (n) {
  if (n.parentNode) n.parentNode.removeChild(n);
  n.parentNode = this; this.childNodes.push(n); return n;
};
El.prototype.insertBefore = function (n, ref) {
  if (n.parentNode) n.parentNode.removeChild(n);
  n.parentNode = this;
  var i = ref ? this.childNodes.indexOf(ref) : -1;
  if (i < 0) this.childNodes.push(n); else this.childNodes.splice(i, 0, n);
  return n;
};
El.prototype.removeChild = function (n) {
  var i = this.childNodes.indexOf(n);
  if (i >= 0) { this.childNodes.splice(i, 1); n.parentNode = null; }
  return n;
};
El.prototype.remove = function () { if (this.parentNode) this.parentNode.removeChild(this); };
El.prototype.replaceWith = function (node) {
  var p = this.parentNode; if (!p) return;
  var i = p.childNodes.indexOf(this);
  if (node.parentNode) node.parentNode.removeChild(node);
  p.childNodes[i] = node; node.parentNode = p; this.parentNode = null;
};
El.prototype.cloneNode = function (deep) {
  var copy = new El(this.tagName.toLowerCase());
  var self = this;
  this._attrs.forEach(function (a) { copy.setAttribute(a.name, a.value); });
  if (deep) this.childNodes.forEach(function (c) {
    copy.appendChild(c.nodeType === 3 ? new T(c.nodeValue) : c.cloneNode(true));
  });
  return copy;
};
El.prototype.contains = function (node) {
  var n = node; while (n) { if (n === this) return true; n = n.parentNode; } return false;
};
El.prototype.closest = function (sel) {
  var n = this;
  while (n && n.nodeType === 1) { if (matchSimple(n, sel)) return n; n = n.parentNode; }
  return null;
};
function matchSimple(el, sel) {
  sel = String(sel).trim();
  if (!sel || el.nodeType !== 1) return false;
  var rest = sel;
  var tm = /^[a-zA-Z][a-zA-Z0-9-]*/.exec(rest);
  if (tm) {
    if (el.tagName !== tm[0].toUpperCase()) return false;
    rest = rest.slice(tm[0].length);
  }
  while (rest.length) {
    var c = rest.charAt(0);
    if (c === '#') {
      var m = /^#([A-Za-z0-9_-]+)/.exec(rest);
      if (!m || el.id !== m[1]) return false;
      rest = rest.slice(m[0].length);
    } else if (c === '.') {
      var m2 = /^\.([A-Za-z0-9_-]+)/.exec(rest);
      if (!m2 || !el.classList.contains(m2[1])) return false;
      rest = rest.slice(m2[0].length);
    } else if (c === '[') {
      var close = rest.indexOf(']');
      if (close < 0) return false;
      var body = rest.slice(1, close);
      var eq = body.indexOf('=');
      if (eq < 0) { if (!el.hasAttribute(body)) return false; }
      else {
        var an = body.slice(0, eq);
        var av = body.slice(eq + 1).replace(/^"|"$/g, '');
        if (el.getAttribute(an) !== av) return false;
      }
      rest = rest.slice(close + 1);
    } else return false;
  }
  return true;
}
function qsa(root, sel) {
  var parts = String(sel).split(','), out = [];
  (function walk(n) {
    (n.childNodes || []).forEach(function (ch) {
      if (ch.nodeType !== 1) return;
      if (parts.some(function (p) { return matchSimple(ch, p); })) out.push(ch);
      walk(ch);
    });
  })(root);
  return out;
}
El.prototype.querySelectorAll = function (sel) { return qsa(this, sel); };
El.prototype.querySelector = function (sel) { var r = qsa(this, sel); return r.length ? r[0] : null; };
function findById(root, id) {
  var found = null;
  (function walk(n) {
    if (found) return;
    if (n.nodeType === 1 && n.id === id) { found = n; return; }
    (n.childNodes || []).forEach(walk);
  })(root);
  return found;
}
function serialize(node) {
  if (node.nodeType === 3) return node.nodeValue;
  var s = '<' + node.tagName.toLowerCase();
  node._attrs.forEach(function (a) { s += ' ' + a.name + '="' + a.value + '"'; });
  s += '>';
  node.childNodes.forEach(function (c) { s += serialize(c); });
  return s + '</' + node.tagName.toLowerCase() + '>';
}
function parseHTML(html) {
  var frag = new El('frag');
  var stack = [frag];
  var re = /<!--[\s\S]*?-->|<[^>]+>|[^<]+/g, m;
  while ((m = re.exec(html))) {
    var tok = m[0];
    if (tok.charAt(0) === '<') {
      if (tok.indexOf('<!--') === 0) continue;
      if (tok.charAt(1) === '/') { if (stack.length > 1) stack.pop(); continue; }
      var selfClose = /\/>$/.test(tok);
      var inner = tok.slice(1, tok.length - (selfClose ? 2 : 1));
      var sp = inner.search(/\s/);
      var tag = (sp === -1 ? inner : inner.slice(0, sp)).toLowerCase();
      var attrStr = sp === -1 ? '' : inner.slice(sp + 1);
      var el = new El(tag);
      var are = /([A-Za-z0-9_:-]+)(?:\s*=\s*"([^"]*)")?/g, am;
      while ((am = are.exec(attrStr))) el.setAttribute(am[1], am[2] === undefined ? '' : am[2]);
      stack[stack.length - 1].appendChild(el);
      if (!selfClose && !VOID_TAGS[el.tagName]) stack.push(el);
    } else if (tok) {
      stack[stack.length - 1].appendChild(new T(tok));
    }
  }
  return frag;
}
Object.defineProperty(El.prototype, 'id', {
  get: function () { return this.getAttribute('id') || ''; },
  set: function (v) { this.setAttribute('id', v); },
});
Object.defineProperty(El.prototype, 'className', {
  get: function () { return this.getAttribute('class') || ''; },
  set: function (v) { this.setAttribute('class', v); },
});
Object.defineProperty(El.prototype, 'attributes', { get: function () { return this._attrs; } });
Object.defineProperty(El.prototype, 'dataset', { get: function () { return this._dataset; } });
Object.defineProperty(El.prototype, 'classList', { get: function () {
  var el = this;
  function set() { return new Set((el.getAttribute('class') || '').split(/\s+/).filter(Boolean)); }
  function save(s) { el.setAttribute('class', Array.from(s).join(' ')); }
  return {
    contains: function (c) { return set().has(c); },
    add: function (c) { var s = set(); s.add(c); save(s); },
    remove: function (c) { var s = set(); s.delete(c); save(s); },
    toggle: function (c, force) {
      var s = set(); var on = force === undefined ? !s.has(c) : !!force;
      if (on) s.add(c); else s.delete(c); save(s); return on;
    },
  };
} });
Object.defineProperty(El.prototype, 'textContent', {
  get: function () {
    var t = '';
    (function walk(n) { (n.childNodes || []).forEach(function (c) {
      if (c.nodeType === 3) t += c.nodeValue; else walk(c);
    }); })(this);
    return t;
  },
  set: function (v) { this.childNodes = []; if (v) this.appendChild(new T(String(v))); },
});
Object.defineProperty(El.prototype, 'outerHTML', { get: function () { return serialize(this); } });
Object.defineProperty(El.prototype, 'innerHTML', {
  get: function () { return this.childNodes.map(serialize).join(''); },
  set: function (html) {
    this.childNodes = [];
    var frag = parseHTML(String(html));
    while (frag.childNodes.length) this.appendChild(frag.childNodes[0]);
  },
});
Object.defineProperty(El.prototype, 'firstChild', { get: function () { return this.childNodes[0] || null; } });
Object.defineProperty(El.prototype, 'firstElementChild', {
  get: function () {
    for (var i = 0; i < this.childNodes.length; i++) if (this.childNodes[i].nodeType === 1) return this.childNodes[i];
    return null;
  },
});

var DOC = null, LIVE = null, FRESH = null;
var document = {
  title: '', hidden: false, visibilityState: 'visible',
  get activeElement() { return null; },
  getElementById: function (id) { return DOC ? findById(DOC, id) : null; },
  querySelector: function (sel) { var r = DOC ? qsa(DOC, sel) : []; return r.length ? r[0] : null; },
  querySelectorAll: function (sel) { return DOC ? qsa(DOC, sel) : []; },
  createElement: function (tag) { return new El(tag); },
  importNode: function (node) { return node.cloneNode(true); },
  addEventListener: function () {},
};
window.document = document;
globalThis.document = document;
window.addEventListener = function () {};
function DOMParser() {}
DOMParser.prototype.parseFromString = function () {
  return {
    getElementById: function (id) { return FRESH ? findById(FRESH, id) : null; },
    querySelector: function () { return null; },
    title: 'Fresh',
  };
};
globalThis.DOMParser = DOMParser;

function makeRoot(ts, bodyHTML) {
  var root = new El('main', {
    id: 'page-root', 'data-cache-ts': ts, 'data-platform': 'sleeper',
    'data-season': '2026', 'data-league-id': 'abc', 'data-ad-eligible': 'false',
  });
  root.innerHTML = bodyHTML;
  return root;
}
function setLive(root, metaContent) {
  LIVE = root;
  DOC = new El('html');
  var head = new El('head');
  var meta = new El('meta');
  meta.setAttribute('name', 'br-viewer-state');
  meta.setAttribute('content', metaContent);
  head.appendChild(meta);
  var body = new El('body');
  body.appendChild(root);
  DOC.appendChild(head);
  DOC.appendChild(body);
}
function mounts() { return document.querySelectorAll('[data-dash-section]'); }
function byId(id) { return document.getElementById(id); }
function fail(code, msg) { console.error('FAIL: ' + msg); process.exit(code); }
function flush(ms) { return new Promise(function (r) { setTimeout(r, ms || 25); }); }

var GENERIC_BODY = ''
  + '<div class="os-layout"><div class="os-main-col">'
  + '<div data-dash-section="hero"><section class="os-hero-strip">'
  + '<div class="os-hero-strip-name">Season Hub</div></section></div>'
  + '<section class="os-card os-matchup-preview" id="dash-sec-matchup" data-dash-section="matchup">'
  + '<div class="os-section-subtitle">Loading your matchup...</div></section>'
  + '<div class="os-action-queue" id="os-jump-actions" data-dash-section="actions">'
  + '<div class="os-section-subtitle">Loading your actions...</div></div>'
  + '<section class="os-card" id="dash-sec-standings"><div>Standings OLD</div></section>'
  + '</div><div class="os-side-col">'
  + '<section class="os-side-plain" id="dash-sec-awards" data-dash-section="awards">'
  + '<div>Loading awards...</div></section>'
  + '<div data-dash-section="gm"></div>'
  + '<div data-dash-section="review"></div>'
  + '<div data-dash-section="risers" id="dash-sec-risers"></div>'
  + '</div></div>';

var SECTION_HTML = {
  hero: '<section class="os-hero-strip"><div class="os-hero-strip-name">MY TEAM</div></section>',
  matchup: '<section class="os-card os-matchup-preview" id="dash-sec-matchup"><div>MY MATCHUP 100-90</div></section>',
  actions: '<div class="os-action-queue" id="os-jump-actions"><div>MY ACTIONS</div></div>',
  awards: '<section class="os-side-plain" id="dash-sec-awards"><div>MY AWARDS</div></section>',
  gm: '<section class="os-card gm-card"><div>GM CARD</div></section>',
  review: '<section class="os-card review-card"><div>REVIEW CARD</div></section>',
  risers: '<section id="dash-sec-risers"><div>MY RISERS</div></section>',
};
var FETCH_MODE = 'ready';
globalThis.fetch = function (url) {
  var sec = /[?&]section=([a-z_]+)/.exec(url)[1];
  var payload = FETCH_MODE === 'pending'
    ? { ready: false, pending: true }
    : { ready: true, html: SECTION_HTML[sec] || '' };
  return Promise.resolve({ json: function () { return Promise.resolve(payload); } });
};
"""

_SCENARIO_SWAP = r"""
async function main() {
  // (a) First paint: generic body, fills run to completion.
  setLive(makeRoot('1000', GENERIC_BODY), 'v1:1:1:u1:r1');
  eval(FILL_JS);
  await flush(50);
  if (mounts().length !== 0) fail(2, 'mounts remain after first fills: ' + mounts().length);
  if (byId('dash-sec-matchup').textContent.indexOf('MY MATCHUP 100-90') < 0)
    fail(3, 'matchup did not fill: ' + byId('dash-sec-matchup').textContent);
  if (document.querySelector('.os-hero-strip').textContent.indexOf('MY TEAM') < 0)
    fail(4, 'hero did not fill with the viewer strip');

  // (b) The reported bug: refresh swap with a FRESH GENERIC document.
  var freshBody = GENERIC_BODY.replace('Standings OLD', 'Standings NEW');
  FRESH = makeRoot('2000', freshBody);
  var stats = window.brSwapChangedSections('<html></html>');
  if (!stats) fail(5, 'generic refresh swap returned null');
  if (stats.skippedChanged) fail(6, 'mount preservation counted as skippedChanged');
  if (mounts().length !== 0)
    fail(7, 'swap reintroduced pending mounts: ' + mounts().length);
  if (byId('dash-sec-matchup').textContent.indexOf('MY MATCHUP 100-90') < 0)
    fail(8, 'matchup reverted to placeholder: ' + byId('dash-sec-matchup').textContent);
  if (byId('os-jump-actions').textContent.indexOf('MY ACTIONS') < 0)
    fail(9, 'actions reverted to placeholder');
  if (byId('dash-sec-awards').textContent.indexOf('MY AWARDS') < 0)
    fail(10, 'awards reverted to placeholder');
  if (byId('dash-sec-risers').textContent.indexOf('MY RISERS') < 0)
    fail(11, 'risers were un-filled');
  if (document.querySelector('.os-hero-strip').textContent.indexOf('MY TEAM') < 0)
    fail(12, 'hero reverted to the generic strip');
  if (LIVE.textContent.indexOf('GM CARD') < 0) fail(13, 'gm card was un-filled');
  if (LIVE.textContent.indexOf('REVIEW CARD') < 0) fail(14, 'review card was un-filled');
  if (byId('dash-sec-standings').textContent.indexOf('Standings NEW') < 0)
    fail(15, 'league-level content did not update');
  ['hero', 'matchup', 'actions', 'awards', 'gm'].forEach(function (s) {
    if (stats.preservedFilled.indexOf(s) < 0)
      fail(16, 'preservedFilled missing ' + s + ': ' + JSON.stringify(stats.preservedFilled));
  });
  if (LIVE.dataset.cacheTs !== '2000') fail(17, 'cacheTs not stamped: ' + LIVE.dataset.cacheTs);

  // (c) A swap whose fresh side carries updated FILLED content
  // updates the values in place.
  var filledBody = GENERIC_BODY
    .replace('<div data-dash-section="hero"><section class="os-hero-strip"><div class="os-hero-strip-name">Season Hub</div></section></div>', SECTION_HTML.hero)
    .replace('<section class="os-card os-matchup-preview" id="dash-sec-matchup" data-dash-section="matchup"><div class="os-section-subtitle">Loading your matchup...</div></section>',
             '<section class="os-card os-matchup-preview" id="dash-sec-matchup"><div>MY MATCHUP 120-80</div></section>')
    .replace('<div class="os-action-queue" id="os-jump-actions" data-dash-section="actions"><div class="os-section-subtitle">Loading your actions...</div></div>', SECTION_HTML.actions)
    .replace('<section class="os-side-plain" id="dash-sec-awards" data-dash-section="awards"><div>Loading awards...</div></section>', SECTION_HTML.awards)
    .replace('<div data-dash-section="gm"></div>', SECTION_HTML.gm)
    .replace('<div data-dash-section="review"></div>', SECTION_HTML.review)
    .replace('<div data-dash-section="risers" id="dash-sec-risers"></div>', SECTION_HTML.risers)
    .replace('Standings OLD', 'Standings NEWER');
  FRESH = makeRoot('3000', filledBody);
  var stats3 = window.brSwapChangedSections('<html></html>');
  if (!stats3) fail(18, 'filled-content swap returned null');
  if (byId('dash-sec-matchup').textContent.indexOf('MY MATCHUP 120-80') < 0)
    fail(19, 'matchup value did not update in place: ' + byId('dash-sec-matchup').textContent);
  if (byId('dash-sec-standings').textContent.indexOf('Standings NEWER') < 0)
    fail(20, 'standings did not update on the filled swap');
  if (mounts().length !== 0) fail(21, 'mounts appeared on the filled swap');

  // (b2) A section that rendered EMPTY live (its mount was removed)
  // shifts its siblings: the swap must still never un-fill the
  // visible sections, and the re-armed fills must restore the rest
  // before the refresh is allowed to settle.
  SECTION_HTML.review = '';
  setLive(makeRoot('4000', GENERIC_BODY), 'v1:1:1:u1:r1');
  eval(FILL_JS);
  await flush(50);
  if (mounts().length !== 0) fail(22, 'mounts remain after the empty-review fills');
  FRESH = makeRoot('5000', GENERIC_BODY.replace('Standings OLD', 'Standings NEWEST'));
  var stats4 = window.brSwapChangedSections('<html></html>');
  if (!stats4) fail(23, 'post-removal generic swap returned null');
  if (byId('dash-sec-matchup').textContent.indexOf('MY MATCHUP 100-90') < 0)
    fail(24, 'matchup un-filled after a sibling removal: ' + byId('dash-sec-matchup').textContent);
  if (byId('os-jump-actions').textContent.indexOf('MY ACTIONS') < 0)
    fail(25, 'actions un-filled after a sibling removal');
  await window.brRunDashboardFills();
  if (mounts().length !== 0)
    fail(26, 'mounts still pending after the re-armed fills: ' + mounts().length);
  if (LIVE.textContent.indexOf('GM CARD') < 0) fail(27, 'gm card not restored by the re-armed fills');
  if (byId('dash-sec-standings').textContent.indexOf('Standings NEWEST') < 0)
    fail(28, 'standings did not update on the post-removal swap');
  process.exit(0);
}
main().catch(function (e) { console.error('FAIL: exception: ' + (e && e.stack || e)); process.exit(30); });
"""

_SCENARIO_HERO_GATE = r"""
async function main() {
  // (e) Signed-in hero: ready+empty answers (per-request viewer
  // miss) must NOT unwrap the mount terminally; a later retry lands
  // the viewer's hero.
  var heroCalls = 0;
  globalThis.fetch = function (url) {
    var sec = /[?&]section=([a-z_]+)/.exec(url)[1];
    if (sec === 'hero') {
      heroCalls++;
      var payload = heroCalls < 2
        ? { ready: true, html: '' }
        : { ready: true, html: SECTION_HTML.hero };
      return Promise.resolve({ json: function () { return Promise.resolve(payload); } });
    }
    var p2 = MATCHUP_READY
      ? { ready: true, html: SECTION_HTML[sec] || '' }
      : { ready: false, pending: true };
    return Promise.resolve({ json: function () { return Promise.resolve(p2); } });
  };
  var MATCHUP_READY = false;
  setLive(makeRoot('1000', GENERIC_BODY), 'v1:1:1:u1:r1');
  eval(FILL_JS);
  await flush(50);
  // First hero answer was ready+empty: the mount must still exist
  // (not unwrapped to the generic strip for good).
  if (!document.querySelector('[data-dash-section="hero"]'))
    fail(2, 'signed-in hero mount was unwrapped by an empty answer');
  // (d) The settle gate's completion surface: while the matchup
  // mount is still pending, brRunDashboardFills must not resolve.
  var gateResolved = false;
  var gate = window.brRunDashboardFills().then(function () { gateResolved = true; });
  await flush(150);
  if (gateResolved) fail(3, 'fill completion resolved while a mount was still pending');
  if (mounts().length === 0) fail(4, 'expected a pending mount during the gate check');
  MATCHUP_READY = true;
  window.brRunDashboardFills();
  await Promise.race([gate, flush(5000).then(function () { return 'timeout'; })])
    .then(function (r) { if (r === 'timeout') fail(5, 'fill completion never resolved'); });
  if (!gateResolved) fail(6, 'gate promise did not resolve after fills landed');
  if (mounts().length !== 0) fail(7, 'mounts remain after the gate resolved');
  if (document.querySelector('.os-hero-strip').textContent.indexOf('MY TEAM') < 0)
    fail(8, 'signed-in hero never landed after the empty answers');

  // (e2) Guest hero: ready+empty still unwraps to the generic strip.
  globalThis.fetch = function (url) {
    var sec = /[?&]section=([a-z_]+)/.exec(url)[1];
    return Promise.resolve({ json: function () {
      return Promise.resolve({ ready: true, html: sec === 'hero' ? '' : (SECTION_HTML[sec] || '') });
    } });
  };
  setLive(makeRoot('1000', GENERIC_BODY), 'v1:0:0::');
  eval(FILL_JS);
  await flush(50);
  if (document.querySelector('[data-dash-section="hero"]'))
    fail(9, 'guest hero mount was not unwrapped');
  var strip = document.querySelector('.os-hero-strip');
  if (!strip || strip.textContent.indexOf('Season Hub') < 0)
    fail(10, 'guest generic hero strip was lost');
  process.exit(0);
}
main().catch(function (e) { console.error('FAIL: exception: ' + (e && e.stack || e)); process.exit(30); });
"""


def _run_node(scenario: str) -> subprocess.CompletedProcess:
    js = (
        _WORLD
        + "\nvar FILL_JS = " + json.dumps(FILL_JS) + ";\n"
        + _swap_block()
        + scenario
    )
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "no_unfill.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(js)
        return subprocess.run(
            ["node", fp], capture_output=True, text=True, timeout=60)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_refresh_swap_never_unfills_dashboard_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    res = _run_node(_SCENARIO_SWAP)
    assert res.returncode == 0, res.stderr or res.stdout


_SCENARIO_STRANDED_SWAP = r"""
async function main() {
  // (f) The hero fill is IN FLIGHT (its section fetch is the slow
  // one) when a refresh swap replaces an ancestor of the hero mount:
  // the fresh main column carries one extra card, so the walk swaps
  // the whole column unit and the live hero mount node is replaced
  // by the transplant's clone. The hero answer then lands, ready,
  // with the viewer's strip. It must fill the LIVE mount -- swapping
  // into the captured (now detached) mount and marking the section
  // done strands the generic hero on screen with no chain left to
  // retry it, which is the reported "hero stays in the generic info".
  var heroRelease = null;
  globalThis.fetch = function (url) {
    var sec = /[?&]section=([a-z_]+)/.exec(url)[1];
    if (sec === 'hero') {
      return new Promise(function (resolve) {
        heroRelease = function () {
          resolve({ json: function () {
            return Promise.resolve({ ready: true, html: SECTION_HTML.hero });
          } });
        };
      });
    }
    return Promise.resolve({ json: function () {
      return Promise.resolve({ ready: true, html: SECTION_HTML[sec] || '' });
    } });
  };
  setLive(makeRoot('1000', GENERIC_BODY), 'v1:1:1:u1:r1');
  eval(FILL_JS);
  await flush(50);
  if (!document.querySelector('[data-dash-section="hero"]'))
    fail(2, 'hero mount missing while its fill is in flight');
  if (byId('dash-sec-matchup').textContent.indexOf('MY MATCHUP 100-90') < 0)
    fail(3, 'matchup did not fill before the swap');

  // Fresh generic document: same mounts, one EXTRA card in the main
  // column (a section the warmed build adds), standings updated.
  var freshBody = GENERIC_BODY
    .replace('<section class="os-card" id="dash-sec-standings">',
             '<section class="os-card" id="dash-sec-extra"><div>EXTRA CARD</div></section>'
             + '<section class="os-card" id="dash-sec-standings">')
    .replace('Standings OLD', 'Standings NEW');
  FRESH = makeRoot('2000', freshBody);
  var stats = window.brSwapChangedSections('<html></html>');
  if (!stats) fail(4, 'mid-flight swap returned null');
  if (!document.querySelector('[data-dash-section="hero"]'))
    fail(5, 'hero mount vanished in the swap instead of being carried over');

  // The in-flight hero answer now lands with the viewer's strip.
  heroRelease();
  await flush(50);
  var strip = document.querySelector('.os-hero-strip');
  if (!strip || strip.textContent.indexOf('MY TEAM') < 0)
    fail(6, 'hero fill landed on a detached mount: live hero stays generic ('
      + (strip ? strip.textContent : 'no strip') + ')');
  if (document.querySelector('[data-dash-section="hero"]'))
    fail(7, 'hero mount remains after its fill landed');
  process.exit(0);
}
main().catch(function (e) { console.error('FAIL: exception: ' + (e && e.stack || e)); process.exit(30); });
"""

_SCENARIO_REARM_STRANDED = r"""
async function main() {
  // (g) A hero mount that lands AFTER the fill loop marked the hero
  // done (a swap reintroduced it, the loop's pending flag is false)
  // must still be picked up when the user returns to the tab: the
  // fill script's own re-arm (focus / visibility / pageshow) has to
  // scan the document for mounts, not only restart the sections it
  // still believes are pending.
  var DOC_L = {}, WIN_L = {};
  document.addEventListener = function (t, f) { (DOC_L[t] = DOC_L[t] || []).push(f); };
  window.addEventListener = function (t, f) { (WIN_L[t] = WIN_L[t] || []).push(f); };
  function fire(map, t, ev) { (map[t] || []).slice().forEach(function (f) { f(ev || {}); }); }

  setLive(makeRoot('1000', GENERIC_BODY), 'v1:1:1:u1:r1');
  eval(FILL_JS);
  await flush(50);
  if (mounts().length !== 0) fail(2, 'mounts remain after the first fills');
  if (document.querySelector('.os-hero-strip').textContent.indexOf('MY TEAM') < 0)
    fail(3, 'hero did not fill on first paint');

  // The filled strip is replaced by a fresh generic hero mount (the
  // swap-stranded state): the loop believes hero is done.
  var strip = document.querySelector('.os-hero-strip');
  var m = document.createElement('div');
  m.setAttribute('data-dash-section', 'hero');
  m.innerHTML = '<section class="os-hero-strip">'
    + '<div class="os-hero-strip-name">Season Hub</div></section>';
  strip.replaceWith(m);
  if (!document.querySelector('[data-dash-section="hero"]'))
    fail(4, 'stranded hero mount was not installed');

  // Returning to the tab (pageshow / focus / visibility) must re-arm
  // the fill for the mount that is actually on the page.
  fire(WIN_L, 'pageshow', { persisted: true });
  fire(WIN_L, 'focus');
  fire(DOC_L, 'visibilitychange');
  await flush(50);
  if (document.querySelector('[data-dash-section="hero"]'))
    fail(5, 're-arm ignored a live hero mount the loop marked done');
  var strip2 = document.querySelector('.os-hero-strip');
  if (!strip2 || strip2.textContent.indexOf('MY TEAM') < 0)
    fail(6, 're-armed hero fill did not land the viewer strip');
  process.exit(0);
}
main().catch(function (e) { console.error('FAIL: exception: ' + (e && e.stack || e)); process.exit(30); });
"""


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_hero_fill_survives_midflight_swap_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    res = _run_node(_SCENARIO_STRANDED_SWAP)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_rearm_rescans_for_stranded_mounts_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    res = _run_node(_SCENARIO_REARM_STRANDED)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_hero_empty_not_terminal_and_fill_gate_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    res = _run_node(_SCENARIO_HERO_GATE)
    assert res.returncode == 0, res.stderr or res.stdout


# ── Source pins for the wiring the node harness cannot reach ──────────────

def test_settle_gating_wired_into_refresh_paths():
    do_refresh = APP_JS[APP_JS.index("async function doRefresh()"):]
    do_refresh = do_refresh[: do_refresh.index("window.brRefreshLeague = doRefresh;")]
    # Both swap tiers gate on fill completion before success.
    assert do_refresh.count("await waitForDashFills(") >= 2
    assert "dashboard sections still loading after refresh swap" in do_refresh
    # Viewer-identity change takes the reload path, not a swap.
    assert "freshViewerChanged(fresh) && tryViewerChangedReload()" in do_refresh

    auto = APP_JS[APP_JS.index("async function autoRevalidate()"):]
    auto = auto[: auto.index("window.brMaybeAutoRevalidate")]
    assert "freshViewerChanged(fresh) && tryViewerChangedReload()" in auto
    # The final settle: a timed-out fill wait is a failure, and the
    # freshness stamp is credited only on the success side.
    gate = auto[auto.index("Final settle gate"):]
    assert "tapOutcome = 'fail';" in gate
    assert gate.index("tapOutcome = 'fail';") < gate.index("tapOutcome = 'success';")
    assert "stampFreshTs(revalidateTs)" in gate

    assert "await waitForDashFills(undefined)" in APP_JS


def test_fill_scripts_export_rearm_and_inplace_refresh():
    generic = dp._dash_generic_fill_script("sleeper", 2026, "abc")
    assert "window.brRunDashboardFills = function()" in generic
    assert "window.brRefreshDashboardSections = function(sections)" in generic
    # Signed-in hero empty answers are not terminal.
    assert "viewerSignedIn()" in generic
    injury = dp._dash_injury_fill_script("sleeper", 2026, "abc")
    assert "window.brRunDashboardInjuryFill = function()" in injury
    offseason = odp._offseason_generic_fill_script("sleeper", 2026, "abc")
    assert "window.brRunDashboardFills = function()" in offseason
    assert "window.brRefreshDashboardSections = function(sections)" in offseason
    assert "viewerSignedIn()" in offseason


def test_transplant_and_viewer_helpers_present():
    assert "function transplantLiveSections(curRoot, newRoot)" in APP_JS
    assert "window.brTransplantLiveSections = transplantLiveSections;" in APP_JS
    # Both swap paths use it: the section tier and applyNewRoot.
    assert APP_JS.count("transplantLiveSections(curRoot, newRoot)") >= 2
    assert "stats.pendingMounts = curRoot.querySelectorAll('[data-dash-section]').length;" in APP_JS
    # The fresh document's identity marker is extracted for the
    # viewer-changed check.
    assert "viewerState: vm ? (vm.getAttribute('content') || '') : ''" in APP_JS
