// BR Fantasy Dashboard - Service Worker
// Caches static assets and key pages for offline/fast repeat loads.
// Handles Web Push notifications.

// CACHE_NAME below is a FALLBACK literal, not a version anyone bumps.
// At boot, app.py (utils/sw_cache.py) rewrites this line in the served
// worker (static/sw.built.js) to a content-derived name,
// 'br-fantasy-h<hash of the cached asset set>', so the cache rolls
// automatically when sw.js, the precache assets, app.js, dashboard.css
// or the other first-party sources change. Do not edit this number to
// force an update; if the boot build ever declines, this literal is
// what ships, so it simply stays at the last hand-bumped version.
const CACHE_NAME = 'br-fantasy-v148';

// Page (navigation) cache: a SEPARATE bucket with a stable, hand-set name
// that is NOT derived from the asset set. CACHE_NAME above rolls on every
// deploy that changes a cached asset, and activate deletes every other
// cache -- when pages lived in that same bucket, every deploy wiped the
// page cache too, so the first post-deploy launch always faced the slow
// network race (and, on a bad connection, the offline shell). Pages now
// live here and survive asset-only deploys; this name changes only when
// the page-caching behaviour itself changes. Navigations are still
// network-first with the timeout race below, so a surviving cached page
// is only ever a fast paint while fresh HTML loads -- never a stale lock-in.
const PAGE_CACHE_NAME = 'br-fantasy-pages-v1';

// How long to wait on the network for a page before painting a cached /
// offline fallback. This is what kills the blank white screen on PWA launch:
// instead of staring at the browser's blank page while a slow/cold server
// trickles a response in (or never responds), we show the last-good page --
// or the offline shell -- and quietly update once the network finishes.
const NAV_TIMEOUT_MS = 3500;
// Explicit Refresh (bypass-cache / reload) skips the stale shell preference
// but still must not hang forever on a stuck fetch.
const NAV_REFRESH_TIMEOUT_MS = 45000;
// The home page ("/", the PWA start_url) is a plain server render with no
// league context to rebuild, so an explicit refresh of it must not sit on a
// blank / loading screen for the full league-scale wait above: paint the
// cached home after this much slower-than-usual network time and let the
// fresh copy swap in via nav-fresh when it lands (app.js always allows
// that swap on home unless the user has typed into the league form).
const NAV_HOME_REFRESH_TIMEOUT_MS = 8000;
// ScoreZone embeds live plays in the HTML (window.__rz__). Painting its cached
// shell after NAV_TIMEOUT_MS shows last session's plays, so ScoreZone
// navigations give the network a longer head start and don't prefer the
// stale shell on a mere timeout: a short grace waits the network out first,
// and the cache is only the last resort before the home/offline shells.
const NAV_RZ_TIMEOUT_MS = 8000;
const NAV_RZ_GRACE_MS = 7000;
// League pages (/<platform>/<season>/<league_id>/...) can take 30-60s for a
// cold league-context rebuild during live NFL games (the ctx cache busts every
// 2 minutes in live windows). When there is NO cached page the normal 3.5s /
// 20s navigation timeouts would win that race and leave a blank white screen,
// so uncached league navigations get a longer head start; the offline fallback
// still applies when the network truly fails. When a cached page exists it
// paints at the normal timeout and the live copy swaps in via nav-fresh when
// it lands.
const NAV_LEAGUE_TIMEOUT_MS = 60000;
const LEAGUE_PLATFORMS = ['sleeper', 'yahoo', 'espn', 'fleaflicker', 'mfl'];
// When there is nothing cached to paint after NAV_TIMEOUT_MS, keep waiting for
// the in-flight fetch up to this ceiling before showing the offline shell.
// Serving "You're offline" at 3.5s while the user is online (Render cold start,
// slow mobile) is a false positive -- only use the offline page after this
// longer wait, or when the network has actually failed.
const NAV_UNCACHED_GRACE_MS = 15000;

// Precache the offline shell + brand assets only. Versioned minified JS/CSS
// are served with ?v= hashes from HTML and cached via stale-while-revalidate
// on /static/* -- precaching unversioned app.js/dashboard.css fought those URLs.
const PRECACHE_URLS = [
  '/static/BR_Logo.png?v=6c0c4828',
  '/static/BR_Logo_dark.png?v=6c0c4828',
  '/static/BR_Mark.png?v=6c0c4828',
  '/static/BR_Mark_dark.png?v=6c0c4828',
  '/static/Website_Logo.png?v=6c0c4828',
  '/static/app-icon-180.png?v=b152bc26',
  '/static/app-icon-192.png?v=b152bc26',
  '/static/offline.html',
];

// Branded page shown when a navigation can't be served from network or cache.
const OFFLINE_URL = '/static/offline.html';

// Versioned /static/ URLs the CURRENT build serves, substituted into
// the built worker by utils/sw_cache.py (the same build channel as
// CACHE_NAME; the tracked template keeps this empty placeholder, so a
// template-served fallback worker simply carries nothing over). The
// activate handler copies an old cache's entry into the new cache only
// when its exact URL -- version token included -- appears here. The
// token is the content hash of the file it names, so an unchanged
// asset's URL survives a deploy, while a changed asset's old URL
// misses the set by construction and can never be carried over.
const STATIC_ASSET_URLS = [];

// ── Install: pre-cache static assets ─────────────────────────────────────────
self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(cache => cache.addAll(PRECACHE_URLS))
  );
  self.skipWaiting();
});

// ── Activate: carry over still-valid static assets, remove old caches ────────
// The big versioned bundles (dashboard.min.css, public.min.js, ...) are
// NOT precached -- they sit in the asset bucket via stale-while-revalidate
// -- so purging the old bucket wholesale made the first post-deploy launch
// re-download every one of them, even the byte-identical ones, before it
// could paint styled. Before the purge, copy each outgoing bucket's
// entries whose exact versioned URL belongs to the NEW build
// (STATIC_ASSET_URLS) into the new cache. Only /static/ URLs carrying a
// ?v= token are eligible: unversioned entries (the offline shell, plain
// source files) are never carried -- install re-precaches what the new
// build needs. The page bucket is never read or touched here; page HTML
// keeps surviving in PAGE_CACHE_NAME exactly as before.
async function carryOverStaticAssets() {
  const valid = new Set(STATIC_ASSET_URLS);
  if (!valid.size) return;
  const target = await caches.open(CACHE_NAME);
  const keys = await caches.keys();
  for (const key of keys) {
    if (key === CACHE_NAME || key === PAGE_CACHE_NAME) continue;
    const old = await caches.open(key);
    const requests = await old.keys();
    for (const req of requests) {
      try {
        const u = new URL(req.url);
        if (!u.pathname.startsWith('/static/')) continue;
        if (!/[?&]v=/.test(u.search)) continue;
        if (!valid.has(u.pathname + u.search)) continue;
        const res = await old.match(req);
        if (res) await target.put(req, res);
      } catch (_) {}
    }
  }
}

// Both live buckets survive: the current asset cache (CACHE_NAME) and the
// stable page cache (PAGE_CACHE_NAME). Everything else -- older derived
// asset caches, legacy br-fantasy-vNNN buckets -- is deleted.
self.addEventListener('activate', event => {
  event.waitUntil(
    carryOverStaticAssets()
      .catch(() => {})
      .then(() => caches.keys())
      .then(keys =>
        Promise.all(
          keys.filter(k => k !== CACHE_NAME && k !== PAGE_CACHE_NAME).map(k => caches.delete(k))
        )
      )
  );
  self.clients.claim();
});

// ── Fetch: stale-while-revalidate for static, network-first for pages ─────────
self.addEventListener('fetch', event => {
  const { request } = event;
  const url = new URL(request.url);

  // Never touch non-http(s) schemes. In particular blob:/data: URLs: on iOS and
  // in standalone PWAs an <a download> for a blob is treated as a *navigation*,
  // which would otherwise land in handleNavigate(), fail to fetch the blob, and
  // serve the cached home shell -- leaving a loading screen that never resolves
  // instead of downloading the file. Let the browser handle these natively.
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return;
  if (request.method !== 'GET' || url.origin !== self.location.origin) return;
  if (url.pathname.startsWith('/api/')) return;
  // Auth-mutating navigation: must always hit the network so the server actually
  // clears the session (and its Set-Cookie applies) as part of THIS navigation.
  // Serving /logout from cache -- or racing it against the cached-page timeout --
  // let the redirect to "/" fire before the session was cleared, so the user
  // landed back on their still-authenticated dashboard. Never cache/serve it.
  if (url.pathname === '/logout') return;

  // Static assets: stale-while-revalidate
  if (url.pathname.startsWith('/static/')) {
    event.respondWith(
      caches.open(CACHE_NAME).then(async cache => {
        const cached = await cache.match(request);
        const fetchPromise = fetch(request).then(response => {
          if (response && response.status === 200) {
            cache.put(request, response.clone());
          }
          return response;
        }).catch(() => null);
        return cached || fetchPromise;
      })
    );
    return;
  }

  // Navigation: network-first with a timeout fallback to cache / offline.
  //  - Network wins quickly  → fresh page (and we refresh the cache).
  //  - Network is slow        → serve the cached page (or offline shell) after
  //                             the timeout so the user never sees a blank
  //                             screen; the in-flight request keeps going and
  //                             updates the cache, then nudges the client.
  //  - Network fails / offline → cached page, else home shell, else offline.
  // Every successful page (including the "/" PWA start_url) is cached so repeat
  // launches paint instantly.
  if (request.mode === 'navigate') {
    event.respondWith(handleNavigate(request));
  }
});

// Explicit Refresh (and location.reload) must not prefer the 3.5s cached shell --
// that shell still has the old data-cache-ts, so the mobile "Refresh data" time
// looks unchanged even though the tap appeared to work. The page posts
// bypass-cache immediately before reload; reload/no-cache navigations wait
// longer for the network, then still fall back rather than hanging forever.
const bypassNavUrls = new Set();

function navKey(u) {
  try {
    var x = new URL(u, self.location.href);
    x.hash = '';
    return x.href;
  } catch (_) {
    return String(u || '');
  }
}

self.addEventListener('message', event => {
  const d = event.data || {};
  if (d.type === 'bypass-cache' && d.url) {
    bypassNavUrls.add(navKey(d.url));
    if (event.ports && event.ports[0]) event.ports[0].postMessage({ ok: true });
  }
  // Tap-to-update prompt: the user tapped, so let the waiting worker activate.
  if (d.type === 'SKIP_WAITING') {
    self.skipWaiting();
  }
});

function forceNetworkNav(request) {
  if (request.cache === 'reload' || request.cache === 'no-store' || request.cache === 'no-cache') {
    return true;
  }
  const key = navKey(request.url);
  if (bypassNavUrls.has(key)) {
    bypassNavUrls.delete(key);
    return true;
  }
  return false;
}

// A response that came back through an HTTP redirect (response.redirected)
// CANNOT be used to satisfy a navigation request: the browser rejects it and
// renders a blank screen. The PWA start_url is "/", which 302-redirects a
// signed-in user to their dashboard, so every launch hit exactly this case.
// Rebuild any redirected response as a plain, non-redirected one before it's
// ever returned to a navigation or written to the cache.
//
// Also strip hop-by-hop / length / encoding headers: fetch() already decoded
// the body, so keeping Content-Encoding: gzip (etc.) on the reconstructed
// Response makes some browsers -- especially iOS standalone PWAs -- refuse the
// navigation or paint a blank white screen.
async function unredirect(response) {
  if (!response || !response.redirected) return response;
  const body = await response.clone().blob();
  const headers = new Headers(response.headers);
  headers.delete('content-encoding');
  headers.delete('content-length');
  headers.delete('transfer-encoding');
  return new Response(body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

// Identity marker stamped into every page head by the server
// (<meta name="br-viewer-state">): signed-in / account / viewer ids at render
// time. The page cache is keyed by URL only, so a shell captured while the
// session was unresolved (guest paint, expired session) carries a different
// marker than the same URL rendered after sign-in.
function viewerStateOf(text) {
  if (!text) return null;
  const m = /<meta name="br-viewer-state" content="([^"]*)">/.exec(text);
  return m ? m[1] : null;
}

// The league snapshot build time stamped on #page-root at render
// (data-cache-ts, ms). Two shells of the same URL can be compared by
// it: a response whose ts is OLDER than the shell already cached is a
// stale-serve (the server's busy-degrade path answers with the
// previous build while a rebuild runs), and caching it would make
// tomorrow's launch paint data older than what this launch already
// had. Returns 0 when the document carries no usable stamp.
function pageCacheTsOf(text) {
  if (!text) return 0;
  const m = /id="page-root"[^>]*?data-cache-ts="(\d+)"/.exec(text)
    || /data-cache-ts="(\d+)"[^>]*?id="page-root"/.exec(text);
  return m ? parseInt(m[1], 10) || 0 : 0;
}

async function responseCacheTs(response) {
  if (!response) return 0;
  try {
    return pageCacheTsOf(await response.clone().text());
  } catch (_) {
    return 0;
  }
}

// The league picker served on "/" is a snapshot of one account state: it
// is rendered only while NO opening league resolves, so the moment a
// default league is set the document is wrong (it shows no default and
// unchecked boxes). It must never become a cached navigation shell --
// painting it on the next launch tells the user their default is gone
// when the stored default is untouched in the database. The server
// marks fresh picker documents with an X-BR-Opening-Picker header;
// documents cached before the header existed are recognized by the
// sheet's own lpBackdrop marker in the body.
function pickerHeader(response) {
  try {
    return !!(response && response.headers
      && response.headers.get('X-BR-Opening-Picker'));
  } catch (_) { return false; }
}

async function isPickerShell(response) {
  if (!response) return false;
  if (pickerHeader(response)) return true;
  try {
    const text = await response.clone().text();
    return text.indexOf('lpBackdrop') !== -1;
  } catch (_) { return false; }
}

// nav-fresh addressing. A window's URL is not always the navigation
// request's URL: a signed-in PWA launch requests "/", which the server
// redirects to the league dashboard, so the window sits on the
// dashboard URL while request.url stays "/". The page can also rewrite
// its own URL after load (the weekly hub's ?tab= replaceState). The SW
// therefore records where each navigation fetch actually landed and
// delivers nav-fresh to the window showing THAT document, matched by
// origin + pathname so query/hash drift (tab state, anchors) cannot
// strand the swap. A reload re-requests the window's current URL, so
// tolerating drift can never send the page somewhere else.
const navFinalUrls = new Map();

function noteNavFinalUrl(requestUrl, finalUrl) {
  if (!requestUrl || !finalUrl || finalUrl === requestUrl) return;
  try {
    navFinalUrls.set(requestUrl, finalUrl);
    while (navFinalUrls.size > 50) {
      navFinalUrls.delete(navFinalUrls.keys().next().value);
    }
  } catch (_) {}
}

function sameNavDocument(a, b) {
  if (!a || !b) return false;
  if (a === b) return true;
  try {
    const ua = new URL(a);
    const ub = new URL(b);
    return ua.origin === ub.origin && ua.pathname === ub.pathname;
  } catch (_) { return false; }
}

function notifyNavFresh(request, networkFetch, cachedResponse) {
  // Cached / offline shell went to the screen; when the real page lands, tell
  // the client so it can swap the stale paint for fresh data (app.js and
  // offline.html listen and reload only when appropriate).
  // Clone the painted copy NOW, synchronously: once it is returned to the
  // navigation its body is consumed and can no longer be read for the
  // marker comparison below.
  let cachedClone = null;
  try { cachedClone = cachedResponse ? cachedResponse.clone() : null; } catch (_) {}
  networkFetch.then(async response => {
    if (!response) return;
    // viewerChanged is true only when BOTH copies carry a marker and they
    // differ: the painted shell's identity state is stale (e.g. it shows
    // "link your team" to a signed-in manager). app.js treats that one case
    // as swap-worthy even without an explicit user refresh.
    let viewerChanged = false;
    let dataChanged = false;
    if (cachedClone) {
      try {
        const pair = await Promise.all([cachedClone.text(), response.clone().text()]);
        const before = viewerStateOf(pair[0]);
        const after = viewerStateOf(pair[1]);
        viewerChanged = !!(before && after && before !== after);
        // dataChanged: both shells carry a build stamp and they
        // differ -- the painted shell's DATA is stale, not just its
        // identity. app.js may swap for this even after the user has
        // started interacting, as long as they have not edited
        // anything (the interaction stand-down exists to protect
        // view/edit state, and a pure data change destroys neither
        // when no form is dirty and no field is focused).
        const beforeTs = pageCacheTsOf(pair[0]);
        const afterTs = pageCacheTsOf(pair[1]);
        // Strictly newer only: a stale-serve landing late (older
        // stamp) must never swap the painted shell BACKWARD.
        dataChanged = !!(beforeTs && afterTs && afterTs > beforeTs);
      } catch (_) {}
    }
    const targetUrl = navFinalUrls.get(request.url) || request.url;
    clients.matchAll({ type: 'window' }).then(wcs => {
      wcs.forEach(wc => {
        if (sameNavDocument(wc.url, targetUrl)) wc.postMessage({ type: 'nav-fresh', url: targetUrl, viewerChanged: viewerChanged, dataChanged: dataChanged });
      });
    });
  });
}

async function navigationFallback(cache, cached, requestUrl) {
  if (cached) return cached;
  // Only serve the cached home shell when the user actually asked for home
  // (PWA cold launch). Serving / for a different URL (e.g. /trades) paints
  // the wrong page -- the user taps Trades, sees Home content, then gets
  // "repainted" when the network finally lands. For non-home URLs, fall
  // through to the offline page instead.
  const pathname = (() => { try { return new URL(requestUrl).pathname; } catch (_) { return '/'; } })();
  if (pathname === '/' || pathname === '') {
    const home = await cache.match('/');
    if (home && !(await isPickerShell(home))) return home;
  }
  // The offline shell is precached into the ASSET bucket (CACHE_NAME), not
  // the page bucket this navigation is reading, so check there too before
  // giving up -- otherwise splitting the buckets would strand the offline
  // fallback on exactly the launches that need it.
  try {
    const assets = await caches.open(CACHE_NAME);
    if (pathname === '/' || pathname === '') {
      const home = await assets.match('/');
      if (home && !(await isPickerShell(home))) return home;
    }
    const offline = await assets.match(OFFLINE_URL);
    if (offline) return offline;
  } catch (_) {}
  const offline = await cache.match(OFFLINE_URL);
  return offline || Response.error();
}

async function handleNavigate(request) {
  // Pages live in the stable page bucket (see PAGE_CACHE_NAME above), not
  // the asset-derived bucket, so an asset-only deploy no longer wipes them.
  const cache = await caches.open(PAGE_CACHE_NAME);
  let cached = await cache.match(request);
  const skipStaleShell = forceNetworkNav(request);
  // The ScoreZone page (/<platform>/<season>/<league>/scorezone) embeds that
  // visit's plays in the HTML. Its cached shell is actively misleading, so
  // it gets the network-first treatment below.
  let rzNav = false;
  try {
    rzNav = new URL(request.url).pathname.includes('/scorezone');
  } catch (_) {}
  // The PWA start_url: a signed-in launch redirects on to the league
  // dashboard, but the navigation this worker races is for "/" itself.
  let homeNav = false;
  try {
    homeNav = new URL(request.url).pathname === '/';
  } catch (_) {}
  // League pages (/<platform>/<season>/<league_id>/...) can cold-rebuild for
  // up to ~60s during live games; give the network a longer head start before
  // painting the stale cached page. API routes are excluded earlier in the
  // fetch handler, so everything left under a platform segment is a league page.
  let leagueNav = false;
  try {
    const parts = new URL(request.url).pathname.split('/').filter(Boolean);
    leagueNav = parts.length >= 3
      && LEAGUE_PLATFORMS.indexOf(parts[0].toLowerCase()) !== -1
      && /^\d{4}$/.test(parts[1]);
  } catch (_) {}

  // A cached picker document is not a paintable shell (see isPickerShell
  // above): discard it, so a home navigation whose network copy is slow
  // waits for the network like an uncached launch instead of painting
  // the pre-default snapshot.
  if (cached && homeNav && await isPickerShell(cached)) {
    cached = null;
  }

  // Kick off the network request. Normalize redirects and only treat OK
  // responses as usable wins -- a fast 502 must not beat a good cached shell.
  // Clone BEFORE returning so the body isn't already consumed when we stash
  // it in the cache.
  // Remember a non-OK HTTP response (404/500/…) separately from a dead
  // connection. A fast 502 still must not beat a good cached shell, but a
  // never-visited URL that the server answered with 404 should show that
  // page -- not the "You're offline" shell.
  let networkError = null;
  const networkFetch = fetch(request).then(async response => {
    // Remember where the fetch actually landed (a signed-in launch's
    // "/" request redirects to the league dashboard) so nav-fresh can
    // address the window that painted the shell; unredirect() rebuilds
    // the response and drops response.url.
    noteNavFinalUrl(request.url, response && response.url);
    const clean = await unredirect(response);
    if (clean && clean.ok) {
      // Never let a stale-served response overwrite a NEWER cached
      // shell: the busy-degrade path returns the previous build
      // (older data-cache-ts) while a rebuild runs, and caching it
      // made the next launch paint older data than this one had.
      // The response is still returned to the navigation -- only
      // the cache write is skipped. When either side has no stamp
      // the write proceeds as before.
      let skipPut = false;
      if (cached) {
        const pair = await Promise.all([
          responseCacheTs(cached), responseCacheTs(clean),
        ]);
        skipPut = !!(pair[0] && pair[1] && pair[1] < pair[0]);
      }
      // Picker documents are returned to the navigation but never
      // written into the page cache (see pickerHeader above).
      if (!pickerHeader(clean)) {
        if (!skipPut) {
          try { cache.put(request, clean.clone()); } catch (_) {}
        }
      }
      return clean;
    }
    networkError = clean || null;
    return null;
  }).catch(() => null);

  // Guide documents (/guides, /guides/<slug>) are static content: they
  // change only on deploy, and a reader mid-article must never watch the
  // page refresh itself. With a cached copy, paint it immediately and
  // let the fetch already in flight update the cache silently for the
  // next visit -- no race, no nav-fresh nudge, no reload. (League-scoped
  // guide URLs live under a platform segment, so this prefix check only
  // matches the public documents.)
  let guideNav = false;
  try {
    const gp = new URL(request.url).pathname;
    guideNav = gp === '/guides' || gp.startsWith('/guides/');
  } catch (_) {}
  if (guideNav && cached) {
    return cached;
  }

  // ALWAYS race the network against a timeout -- even with an empty cache.
  // The previous "await network forever when uncached" path is what left PWA
  // cold launches stuck on a blank white screen when the origin was slow,
  // sleeping, or the fetch never settled (common on mobile / iOS standalone).
  // ScoreZone gets a longer head start: its cached shell holds stale plays.
  // League pages get the longest head start, but ONLY when there is no cached
  // page to paint: a cold rebuild during live games can take 30-60s, and with
  // nothing cached the alternative to waiting is a blank white screen for the
  // full wait (this is what a tap on a TD push notification hit). When a
  // cached page exists it paints at the normal timeout and the in-flight
  // fetch updates the cache + nudges the client (nav-fresh) when the live
  // copy lands.
  const waitMs = (leagueNav && !cached) ? NAV_LEAGUE_TIMEOUT_MS
    : skipStaleShell ? (homeNav ? NAV_HOME_REFRESH_TIMEOUT_MS : NAV_REFRESH_TIMEOUT_MS)
    : rzNav ? NAV_RZ_TIMEOUT_MS : NAV_TIMEOUT_MS;
  const timeout = new Promise(resolve => setTimeout(() => resolve(null), waitMs));
  const winner = await Promise.race([networkFetch, timeout]);

  if (winner) {
    // Explicit refresh prefers the network win; otherwise any OK response is fine.
    return winner;
  }

  // Timed out or network failed: never leave the navigation unsettled.
  // Prefer the URL's own cache, then a real HTTP error page (so a missing
  // route isn't painted as "You're offline"), then wait for the in-flight
  // fetch (uncached grace) before the home / offline shells. Keep the
  // fetch alive so a late success can nudge a reload when we did paint
  // a cached shell. ScoreZone paints its cached shell too: the page
  // live-polls /api/.../scorezone-data on boot, so the shell self-corrects
  // to fresh plays within seconds -- a 13-60s blank white screen while the
  // server rebuilds the HTML is worse than a briefly stale shell.
  if (cached) {
    notifyNavFresh(request, networkFetch, cached);
    return cached;
  }
  if (networkError) return networkError;

  // No cached paint available (or ScoreZone, holding out for fresh data). Do
  // NOT jump to offline.html yet -- that is what showed "You're offline"
  // during slow-but-online loads. Wait for the network (or a longer grace)
  // first.
  const graceMs = rzNav ? NAV_RZ_GRACE_MS : NAV_UNCACHED_GRACE_MS;
  const grace = new Promise(resolve => setTimeout(() => resolve(null), graceMs));
  const late = await Promise.race([networkFetch, grace]);
  if (late) return late;
  if (networkError) return networkError;
  notifyNavFresh(request, networkFetch, cached);
  return navigationFallback(cache, cached, request.url);
}

// ── Push notifications ─────────────────────────────────────────────────────────
self.addEventListener('push', event => {
  let data = { title: 'BR Fantasy', body: 'Check out the latest updates!' };
  if (event.data) {
    try { data = event.data.json(); } catch (_) {}
  }
  const options = {
    body: data.body || '',
    icon: '/static/BR_Mark.png?v=6c0c4828',
    badge: '/static/BR_Mark.png?v=6c0c4828',
    vibrate: [100, 50, 100],
    data: { url: data.url || '/' },
    tag: data.tag || 'br-fantasy',
    renotify: !!data.renotify,
  };
  if (data.actions && data.actions.length) options.actions = data.actions;
  event.waitUntil(
    self.registration.showNotification(data.title, options)
  );
});

// ── Notification click: open the linked page ───────────────────────────────────
self.addEventListener('notificationclick', event => {
  event.notification.close();
  const targetUrl = (event.notification.data && event.notification.data.url) || '/';
  // Fires for both body taps and action button taps -- same destination either way
  event.waitUntil(
    clients.matchAll({ type: 'window', includeUncontrolled: true }).then(wcs => {
      for (var i = 0; i < wcs.length; i++) {
        if (wcs[i].url === targetUrl && 'focus' in wcs[i]) return wcs[i].focus();
      }
      if (clients.openWindow) return clients.openWindow(targetUrl);
    })
  );
});
