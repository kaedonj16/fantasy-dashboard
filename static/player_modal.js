// ============================================================
// player_modal.js -- player overlay (openPlayerModal + closePlayerModal)
// Extracted from app.js. Watchlist / comparison stay in app.js.
//
// Full pages: load AFTER app.js.
// Lite/public.js pages: do NOT attach this file as a blocking script -- that
// would overwrite the openPlayerModal stub and skip lazy-loading features.
// _ensure_features_js concatenates this file into app-features.js instead.
// ============================================================

// Breakout eligibility is lazy: fetched only when the Breakout tab is opened,
// not on modal open. The tab handler's panel.dataset.loaded guard prevents
// duplicate fetches on rapid re-taps.

// Bounded per-player modal fetch cache (news + ADP). Reopening the same player
// within the TTL reuses the payload, and in-flight requests are shared, so
// repeated modal opens don't refetch identical data.
var _pmSmallCache = new Map(); // key -> { ts, promise, data }
var _PM_SMALL_TTL = 5 * 60 * 1000, _PM_SMALL_MAX = 40;
// Last token of a display name, ignoring generational suffixes so
// "Kenneth Walker III" shortens to "Walker", not "III".
function _pmLastName(full) {
  var parts = String(full || '').trim().split(/\s+/);
  while (parts.length > 1 && /^(II|III|IV|V|Jr|Sr)$/i.test(parts[parts.length - 1].replace(/\./g, ''))) {
    parts.pop();
  }
  return parts[parts.length - 1] || '';
}
// Bounded fetch for modal tab/panel loaders. Several of these used a raw
// fetch(): when the origin stalls the promise never settles, the .catch
// retry card never fires, and the tab spins forever (the Trades tab comment
// at _pmFetchTradesInto names this exact failure). Route them through the
// shared brFetchWithTimeout so a hang rejects as a TimeoutError and lands
// in the loader's existing error/retry state instead.
function _pmFetch(url, ms) {
  if (typeof window !== 'undefined' && typeof window.brFetchWithTimeout === 'function') {
    return window.brFetchWithTimeout(url, {}, ms || 20000);
  }
  return fetch(url);
}

function _pmSmallFetch(key, url, timeoutMs) {
  var now = Date.now();
  var hit = _pmSmallCache.get(key);
  if (hit) {
    if (hit.data !== undefined && now - hit.ts < _PM_SMALL_TTL) {
      _pmSmallCache.delete(key); _pmSmallCache.set(key, hit); // LRU refresh
      return Promise.resolve(hit.data);
    }
    if (hit.data === undefined && hit.promise) return hit.promise; // in-flight
    _pmSmallCache.delete(key); // expired or failed: fall through and refetch
  }
  var entry = { ts: now, promise: null, data: undefined };
  entry.promise = _pmFetch(url, timeoutMs || 15000)
    .then(function (r) { return r.ok ? r.json() : null; })
    .then(function (d) { entry.data = d; entry.ts = Date.now(); return d; })
    .catch(function () { _pmSmallCache.delete(key); return null; });
  _pmSmallCache.set(key, entry);
  if (_pmSmallCache.size > _PM_SMALL_MAX) {
    _pmSmallCache.delete(_pmSmallCache.keys().next().value);
  }
  return entry.promise;
}



// ── Advanced tab: Role sub-view ─────────────────────────────────────────
// The Advanced panel carries a Metrics | Role sub-toggle. Role renders the
// FULL single-player role experience with the same builders the Compare
// Roles tab uses (_cmpRoleCardHTML / _cmpRoleCompsHTML / _cmpRolesPaintMaps
// in app.js, which loads before this bundle), so the two surfaces cannot
// drift. The payload loads lazily on first Role open per player + window
// through _pmSmallFetch; nothing is fetched on modal open or for the
// default Metrics sub-view.
var _pmRoleState = { pid: '', win: 'season', loadedKey: '' };
// ── Header meta: role job ─────────────────────────────────────────
// The header meta line gains the player's role Job (season window)
// as one more quiet meta fact once the role payload lands:
// "WR21 · TB · 24.0 yrs · Alpha WR1". Job only: no Security, Trend
// or Confidence up here. Fails silent: no payload or no role data,
// the header simply never shows a job.
var _pmRoleHeaderJob = { pid: '', job: '' };
function _pmRoleNoteHeaderJob(pid, d) {
  var job = d && d.role && d.role.job ? String(d.role.job) : '';
  if (!pid || !job) return;
  _pmRoleHeaderJob = { pid: String(pid), job: job };
  _pmRolePaintHeaderJob();
}
function _pmRolePaintHeaderJob() {
  var bar = document.getElementById('pmTabBar');
  var pid = bar && bar.dataset ? bar.dataset.pmPlayerId : '';
  if (!pid || _pmRoleHeaderJob.pid !== String(pid)) return;
  var metaEl = document.getElementById('playerModalMeta');
  if (!metaEl || metaEl.querySelector('.pm-role-job')) return;
  var row = metaEl.querySelector('div');
  if (!row) return;
  var mkSep = function () {
    var s = document.createElement('span');
    s.setAttribute('style', 'opacity:.35;margin:0 3px;');
    s.textContent = '·';
    return s;
  };
  var el = document.createElement('span');
  el.className = 'pm-role-job';
  el.textContent = _pmRoleHeaderJob.job;
  // The job goes at the end of the meta row. The row is built by
  // joining its parts with separator spans, so appending ONE
  // separator plus the job yields exactly one separator before it
  // ("22.8 yrs · Workhorse"); when no job paints, nothing is
  // appended and the row never ends on a trailing separator.
  row.appendChild(mkSep()); row.appendChild(el);
}
function pmAdvSetSub(sub) {
  var panel = document.getElementById('pm-panel-metrics');
  if (!panel) return;
  panel.querySelectorAll('[data-pmsub]').forEach(function (b) {
    b.classList.toggle('is-active', b.getAttribute('data-pmsub') === sub);
  });
  var mv = document.getElementById('pmAdvMetricsView');
  var rv = document.getElementById('pmRoleView');
  if (mv) mv.hidden = sub !== 'metrics';
  if (rv) rv.hidden = sub !== 'role';
  if (sub === 'role') pmRoleLoad(false);
}
function pmRoleSetWindow(win) {
  if (_pmRoleState.win === win) return;
  _pmRoleState.win = win;
  document.querySelectorAll('[data-pmrolewin]').forEach(function (b) {
    b.classList.toggle('is-active', b.getAttribute('data-pmrolewin') === win);
  });
  pmRoleLoad(false);
}
function pmRoleRetry() { pmRoleLoad(true); }
function _pmRoleSeasonBase() {
  var bar = document.getElementById('pmTabBar');
  var s = parseInt(bar && bar.dataset ? bar.dataset.pmSeason : '', 10);
  return isNaN(s) ? new Date().getFullYear() : s;
}
function pmRoleLoad(force) {
  var body = document.getElementById('pmRoleBody');
  var bar = document.getElementById('pmTabBar');
  if (!body || !bar) return;
  var pid = bar.dataset.pmPlayerId;
  if (!pid) return;
  if (_pmRoleState.pid !== pid) { _pmRoleState.pid = pid; _pmRoleState.loadedKey = ''; }
  var base = _pmRoleSeasonBase();
  var season = _pmRoleState.win === 'lastseason' ? base - 1 : base;
  var key = 'role:' + pid + ':' + season + ':' + _pmRoleState.win;
  if (!force && _pmRoleState.loadedKey === key && body.innerHTML) return;
  if (typeof _cmpRoleCardHTML !== 'function' || typeof _cmpRolesPaintMaps !== 'function') {
    body.innerHTML = '<div class="compare-roles-note-card">Role view is unavailable right now. <button type="button" class="pm-role-retry" onclick="pmRoleRetry()">Retry</button></div>';
    return;
  }
  if (force) _pmSmallCache.delete(key);
  body.innerHTML = '<div class="compare-roles-grid pm-role-grid">' + (typeof _cmpRoleSkeletonHTML === 'function' ? _cmpRoleSkeletonHTML() : '<div class="compare-roles-loading"><div class="loading-spinner" style="width:16px;height:16px;"></div><span>Loading role...</span></div>') + '</div>';
  var url = '/api/player-role/' + encodeURIComponent(pid) + '?season=' + season + '&window=' + encodeURIComponent(_pmRoleState.win);
  _pmSmallFetch(key, url).then(function (d) {
    if (!body.isConnected || _pmRoleState.pid !== pid) return;
    if (!d || !d.role) {
      body.innerHTML = '<div class="compare-roles-note-card">Could not load role data for this window. <button type="button" class="pm-role-retry" onclick="pmRoleRetry()">Retry</button></div>';
      return;
    }
    _pmRoleState.loadedKey = key;
    if (typeof _cmpRoleRegisterData === 'function') _cmpRoleRegisterData(d);
    // The header shows the season window's Job only; loads for other
    // windows never touch it.
    if (_pmRoleState.win === 'season') _pmRoleNoteHeaderJob(pid, d);
    _pmRenderRoleView(d);
  }).catch(function () {
    if (body.isConnected) body.innerHTML = '<div class="compare-roles-note-card">Could not load role data for this window. <button type="button" class="pm-role-retry" onclick="pmRoleRetry()">Retry</button></div>';
  });
}
function _pmRenderRoleView(d) {
  var body = document.getElementById('pmRoleBody');
  if (!body) return;
  var stub = { player_id: d.player_id, name: d.name, position: d.pos, team: d.team, espnHeadshot: '' };
  body.innerHTML = '<div class="compare-roles-grid pm-role-grid">' + _cmpRoleCardHTML(stub, d, []) + '</div>'
    + (typeof _cmpRoleCompsHTML === 'function' ? _cmpRoleCompsHTML(d, _pmRoleCompRow) : '');
  _cmpRolesPaintMaps([d]);
}
// Comp rows in the modal open the comp's own player modal (staying in the
// modal flow) instead of deep-linking to /compare like the Compare view.
function _pmRoleCompRow(c, pid) {
  var esc = (typeof _cmpRolesEsc === 'function') ? _cmpRolesEsc : function (s) { return String(s == null ? '' : s); };
  var sim = (typeof _cmpRoleNum === 'function') ? _cmpRoleNum(c.similarity) : parseFloat(c.similarity);
  return '<button type="button" class="compare-roles-comp" data-compid="' + esc(String(c.player_id || '')) + '" data-compname="' + esc(c.name || '') + '" onclick="pmRoleOpenComp(this)">'
    + '<span class="compare-roles-comp-name">' + esc(c.name || '') + (c.pos || c.team ? ' <span class="compare-roles-comp-meta">' + esc([c.pos, c.team].filter(Boolean).join(' · ')) + '</span>' : '') + '</span>'
    + '<span class="compare-roles-comp-sim">' + (c.similarity != null && sim != null && !isNaN(sim) ? Math.round(sim) + '%' : '') + '</span>'
    + (c.match_line ? '<span class="compare-roles-comp-line">' + esc(c.match_line) + '</span>' : '')
    + (c.differ_line ? '<span class="compare-roles-comp-line compare-roles-comp-diff">' + esc(c.differ_line) + '</span>' : '')
    + '</button>';
}
function pmRoleOpenComp(el) {
  var cid = el && el.getAttribute('data-compid');
  var cname = (el && el.getAttribute('data-compname')) || '';
  if (!cid) return;
  if (typeof openPlayerModal === 'function') {
    openPlayerModal(cid, cname, { force: true, tab: 'metrics', roleSub: true });
  } else {
    var bar = document.getElementById('pmTabBar');
    var pid = bar && bar.dataset ? bar.dataset.pmPlayerId : '';
    window.location.href = '/compare?p1=' + encodeURIComponent(pid || '') + '&p2=' + encodeURIComponent(cid);
  }
}

// Shared game-logs JSON for the modal session, keyed by the exact URL.
// The Stats tab is the remaining in-modal consumer of the full game-logs
// payload; a repeat open (or a retry after a successful load in the same
// session) reuses the parsed payload instead of re-downloading every
// season. Bounded like _pmSmallCache. Failures evict the entry, so the
// Stats tab's Retry path always refetches.
var _pmGameLogsCache = new Map(); // url -> { ts, promise }
var _PM_GAMELOGS_TTL = 5 * 60 * 1000, _PM_GAMELOGS_MAX = 8;
function _pmGameLogsJson(url) {
  var now = Date.now();
  var hit = _pmGameLogsCache.get(url);
  if (hit && now - hit.ts < _PM_GAMELOGS_TTL) return hit.promise;
  _pmGameLogsCache.delete(url);
  var entry = { ts: now, promise: null };
  entry.promise = _pmFetch(url, 20000)
    .then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
    .catch(function (e) {
      if (_pmGameLogsCache.get(url) === entry) _pmGameLogsCache.delete(url);
      throw e;
    });
  _pmGameLogsCache.set(url, entry);
  if (_pmGameLogsCache.size > _PM_GAMELOGS_MAX) {
    _pmGameLogsCache.delete(_pmGameLogsCache.keys().next().value);
  }
  return entry.promise;
}

// Click-time early fetches: the modal's already-lazy section loads
// (Recent Form game-logs, market ADP, In-this-league trades/acquisition,
// the start/sit strip, and the deferred player-details payload) start
// when the modal opens, in parallel with the core details request,
// instead of chaining after it resolves. Promises are stashed by URL and
// the section loaders consume them, so nothing fetches twice: the
// loaders keep their exact URLs and end states.
var _pmEarlyJson = new Map(); // url -> Promise<json|null>
var _pmEarlyResp = new Map(); // url -> Promise<Response>
function _pmEarlyBound(map) {
  if (map.size > 24) map.delete(map.keys().next().value);
}
function _pmEarlyJsonFetch(url) {
  if (!_pmEarlyJson.has(url)) {
    _pmEarlyBound(_pmEarlyJson);
    _pmEarlyJson.set(url, _pmFetch(url, 15000)
      .then(function (r) { return r.ok ? r.json() : null; })
      .catch(function () { return null; }));
  }
  return _pmEarlyJson.get(url);
}
function _pmTakeEarlyJson(url) {
  var p = _pmEarlyJson.get(url);
  if (p) _pmEarlyJson.delete(url);
  return p || null;
}
function _pmEarlyResponseFetch(url) {
  if (!_pmEarlyResp.has(url)) {
    _pmEarlyBound(_pmEarlyResp);
    _pmEarlyResp.set(url, _pmFetch(url));
  }
  return _pmEarlyResp.get(url);
}
function _pmTakeEarlyResponse(url) {
  var p = _pmEarlyResp.get(url);
  if (p) _pmEarlyResp.delete(url);
  return p || null;
}
function _pmRecentFormUrl(playerId, season) {
  // Recent Form URL construction, shared by the click-time early fetch
  // and the speculative warmer so the two can never drift: the loader's
  // registry lookup (_pmTakeEarlyResponse) depends on exact string
  // equality with the URL _pmLoadRecentForm builds.
  var pathParts = window.location.pathname.split('/').filter(function (x) { return x; });
  var _season = pathParts[1] || season || new Date().getFullYear();
  var _leagueId = pathParts[2] || null;
  var _lt = (typeof brLeagueType === 'function') ? brLeagueType() : '';
  var _ls = (typeof brLeagueSize === 'function') ? brLeagueSize() : '';
  var rfUrl = '/api/player-recent-form/' + encodeURIComponent(playerId)
    + '?season=' + _season + '&league_type=' + _lt + '&league_size=' + _ls;
  if (_leagueId) rfUrl += '&league_id=' + _leagueId + '&platform=' + (pathParts[0] || 'sleeper');
  return rfUrl;
}
function _pmStartEarlyFetches(playerId, descriptor) {
  try {
    var ctx = (descriptor && descriptor.ctx) || {};
    var season = ctx.season, platform = ctx.platform, leagueId = ctx.leagueId;
    // Market ADP through the shared small-fetch cache: the Overview ADP
    // loader asks for the same key, so it adopts this in-flight request
    // instead of starting a second one after first paint. (URL built by
    // concatenation on purpose: the template-literal form stays unique
    // to the loader.)
    _pmSmallFetch('adp:' + playerId + ':' + season,
      '/api/player-adp/' + encodeURIComponent(playerId) + '?season=' + encodeURIComponent(season));
    // News and Role are NOT early-fetched on open: news loads through
    // _pmLoadNews when the Overview news section renders, and the role
    // payload loads through pmRoleLoad when Advanced > Role is actually
    // opened (pmAdvSetSub). Both used to fire on every open and hold
    // worker threads for sections most opens never view.
    // Recent Form: shared URL helper (see _pmRecentFormUrl) so the
    // loader's registry lookup hits.
    _pmEarlyResponseFetch(_pmRecentFormUrl(playerId, season));
    if (leagueId) {
      var qs = '?platform=' + encodeURIComponent(platform) + '&league_id=' + encodeURIComponent(leagueId)
        + '&season=' + encodeURIComponent(season);
      _pmEarlyJsonFetch('/api/player-league-trades/' + encodeURIComponent(playerId) + qs + '&limit=10');
      _pmEarlyJsonFetch('/api/player-acquisition/' + encodeURIComponent(playerId) + qs);
      _pmEarlyJsonFetch('/api/player-startsit-strip?platform=' + encodeURIComponent(platform || 'sleeper')
        + '&league_id=' + encodeURIComponent(leagueId)
        + '&season=' + encodeURIComponent(season || '')
        + '&player_id=' + encodeURIComponent(playerId));
    }
  } catch (e) { /* early fetches are an optimization only */ }
}

// Shared, bounded player-details request layer. Modal rendering and speculative
// viewport warming intentionally meet here so cache identity and request ownership
// cannot drift. This file is also concatenated into app-features.js.
(function () {
  'use strict';
  const MAX_ENTRIES = 24, MAX_BYTES = 2 * 1024 * 1024, TTL = 5 * 60 * 1000;
  const REQUEST_TIMEOUT = 12000;
  const cache = new Map(), inflight = new Map();
  let bytes = 0, generation = 0;
  const counters = window.__pmWarmMetrics = window.__pmWarmMetrics || {
    cacheHits: 0, inflightReuse: 0, speculativeStarts: 0, speculativeSkips: 0,
    foregroundStarts: 0, detailsRendered: 0, clickToRenderMs: [], coreRetries: 0,
    staleRenders: 0
  };

  function context(opts) {
    opts = opts || {};
    const parts = location.pathname.split('/').filter(Boolean);
    const query = new URLSearchParams(location.search);
    const leaguePath = parts.length >= 3 && !isNaN(parseInt(parts[1], 10));
    return {
      platform: String(opts.platform || (leaguePath ? parts[0] : (query.get('platform') || 'sleeper'))),
      season: String(opts.season || (leaguePath ? parts[1] : (query.get('season') || new Date().getFullYear()))),
      leagueId: String(opts.leagueId || (leaguePath ? parts[2] : (query.get('from_league') || ''))),
      leagueType: String(opts.leagueType || (typeof brLeagueType === 'function' ? brLeagueType() : '1qb')).toLowerCase(),
      leagueSize: String(opts.leagueSize || (typeof brLeagueSize === 'function' ? brLeagueSize() : 10)),
      account: String(opts.account || window._viewerUid || window._accountId || '')
    };
  }
  function descriptor(playerId, opts) {
    const id = String(playerId == null ? '' : playerId).trim();
    const ctx = context(opts);
    const q = new URLSearchParams({ season: ctx.season, league_type: ctx.leagueType, league_size: ctx.leagueSize });
    // Slim payload: the modal never reads the start/sit build or the folded
    // league trades/acquisition from player-details (both lazy-load their
    // own endpoints), so don't pay for them on the open path. Compare uses
    // its own non-slim URL and is unaffected.
    q.set('slim', '1');
    if (ctx.leagueId) { q.set('league_id', ctx.leagueId); q.set('platform', ctx.platform); }
    return { id, ctx, key: [id,ctx.platform,ctx.leagueId,ctx.season,ctx.leagueType,ctx.leagueSize,ctx.account].join('|'),
      url: '/api/player-details/' + encodeURIComponent(id) + '?' + q.toString() };
  }
  function eligible(id) {
    // DEF identifiers are deliberately allowed; picks and prospect-only ids are not.
    return !!id && !/^(pick[:_-]?|draft[:_-]?|rookie[:_-]?|prospect[:_-]?)/i.test(id);
  }
  function clone(value) {
    if (typeof structuredClone === 'function') return structuredClone(value);
    return JSON.parse(JSON.stringify(value));
  }
  function remove(key) { const old=cache.get(key); if(old){ bytes-=old.bytes; cache.delete(key); } }
  function storageKey(d) {
    // Account is deliberately storage-only: it affects ownership in the response
    // but must never be sent as an authority-bearing query parameter.
    return 'pm_cache_v3_' + d.url + '&_pm_account=' + encodeURIComponent(d.ctx.account || '');
  }
  function pruneStorage() {
    try {
      const entries=[];
      for(let i=0;i<localStorage.length;i++){
        const key=localStorage.key(i);
        if(!key||key.indexOf('pm_cache_v3_')!==0)continue;
        const raw=localStorage.getItem(key)||'';
        try {
          const value=JSON.parse(raw);
          if(!value||!value.data||!value.data.name||Date.now()-Number(value.ts||0)>=TTL){localStorage.removeItem(key);i--;continue;}
          entries.push({key:key,ts:Number(value.ts||0),bytes:raw.length*2});
        } catch(_){localStorage.removeItem(key);i--;}
      }
      entries.sort((a,b)=>b.ts-a.ts);
      let keptBytes=0;
      entries.forEach((entry,index)=>{
        keptBytes+=entry.bytes;
        if(index>=MAX_ENTRIES||keptBytes>MAX_BYTES)localStorage.removeItem(entry.key);
      });
    } catch(_) {}
  }
  function put(key, data, persistent, d) {
    let raw; try { raw=JSON.stringify(data); } catch (_) { return; }
    const size=raw.length * 2;
    if (!data || typeof data !== 'object' || !data.name || data.error || size > MAX_BYTES) return;
    remove(key); cache.set(key,{data:clone(data),ts:Date.now(),bytes:size}); bytes+=size;
    while(cache.size>MAX_ENTRIES || bytes>MAX_BYTES) remove(cache.keys().next().value);
    if (persistent) {
      try { localStorage.setItem(storageKey(d), JSON.stringify({ts:Date.now(),data:data})); } catch (_) {}
      pruneStorage();
    }
  }
  function legacy(d) {
    try {
      let raw=localStorage.getItem(storageKey(d));
      // Pre-account cache entries are safe only when there is no signed-in
      // account identity to isolate. New writes always use the isolated key.
      if(!raw&&!d.ctx.account)raw=localStorage.getItem('pm_cache_v3_'+d.url);
      const e=JSON.parse(raw||'null');
      return e&&Date.now()-e.ts<TTL&&e.data&&e.data.name&&!e.data.error?e.data:null;
    } catch(_){return null;}
  }
  function staleLegacy(d) {
    // Expired persistent copy, kept only as a last-resort render source:
    // when the network path fails outright (after the retry below), a
    // slightly stale profile beats the modal's error card. Freshness rules
    // still govern the normal path (legacy() above); this is consulted
    // only after both attempts have failed, and its result is never
    // re-cached, so the next open revalidates against the network.
    try {
      let raw=localStorage.getItem(storageKey(d));
      if(!raw&&!d.ctx.account)raw=localStorage.getItem('pm_cache_v3_'+d.url);
      const e=JSON.parse(raw||'null');
      return e&&e.data&&e.data.name&&!e.data.error?e.data:null;
    } catch(_){return null;}
  }
  function request(playerId, opts) {
    opts=opts||{}; const d=descriptor(playerId,opts);
    if(!eligible(d.id)) return Promise.reject(Object.assign(new Error('ineligible player'),{pmSkipped:true}));
    const hit=cache.get(d.key);
    if(hit && Date.now()-hit.ts<TTL){ cache.delete(d.key);cache.set(d.key,hit);counters.cacheHits++;return Promise.resolve(clone(hit.data)); }
    let expiredMem=null;
    if(hit){ expiredMem=hit.data; remove(d.key); }
    const old=inflight.get(d.key);
    if(old){ counters.inflightReuse++; old.foreground=old.foreground||!opts.speculative; return old.promise.then(clone); }
    if(!opts.speculative){const saved=legacy(d);if(saved){put(d.key,saved,false,d);counters.cacheHits++;return Promise.resolve(clone(saved));}}
    const startedGeneration=generation;
    const entry={foreground:!opts.speculative,controller:null,promise:null};
    counters[opts.speculative?'speculativeStarts':'foregroundStarts']++;
    function attempt(){
      const controller=typeof AbortController!=='undefined'?new AbortController():null;
      entry.controller=controller;
      const init={headers:opts.speculative?{'X-BR-Speculative':'player-details'}:{}};
      if(controller)init.signal=controller.signal;
      let timeoutId=null;
      const fetcher=typeof window.brFetchWithTimeout==='function'
        ? window.brFetchWithTimeout(d.url,init,REQUEST_TIMEOUT)
        : Promise.race([fetch(d.url,init),new Promise((_,reject)=>{timeoutId=setTimeout(()=>{if(controller)controller.abort();reject(new Error('Player details timeout'));},REQUEST_TIMEOUT);})]);
      return Promise.resolve(fetcher).then(res=>{
        if(res.status===204){counters.speculativeSkips++;const e=Object.assign(new Error('speculative skip'),{pmSkipped:true});throw e;}
        if(!res.ok){const e=new Error('HTTP '+res.status);if(res.status>=400&&res.status<500)e.pmNoRetry=true;throw e;}
        return res.json();
      }).then(data=>{
        if(!data||typeof data!=='object'||!data.name||data.error)throw new Error('Malformed player details');
        return data;
      }).finally(()=>{if(timeoutId)clearTimeout(timeoutId);});
    }
    // One quiet retry on failure -- the deferred payload's treatment,
    // applied to the core request: a cold first attempt (the usual cause
    // of the 12s timeout) warms the server-side caches, so the retry
    // usually lands fast. Speculative 204 skips and 4xx answers are not
    // retried. If the retry also fails and this is a foreground open, an
    // expired cached copy (memory first, then localStorage) renders
    // instead of the error card; with no copy, the failure propagates to
    // the existing error card exactly as before.
    entry.promise=attempt().catch(err=>{
      if(err&&(err.pmSkipped||err.pmNoRetry))throw err;
      counters.coreRetries++;
      return attempt();
    }).then(data=>{
      if(startedGeneration===generation)put(d.key,data,entry.foreground,d);
      return clone(data);
    }).catch(err=>{
      if(!opts.speculative&&!(err&&err.pmSkipped)){
        const stale=expiredMem||staleLegacy(d);
        if(stale){counters.staleRenders++;return clone(stale);}
      }
      throw err;
    }).finally(()=>{if(inflight.get(d.key)===entry)inflight.delete(d.key);});
    // A click adopting a speculative request gets an immediate ordinary retry on a safe 204.
    entry.promise=entry.promise.catch(err=>{if(err&&err.pmSkipped&&entry.foreground){if(inflight.get(d.key)===entry)inflight.delete(d.key);return request(playerId,Object.assign({},opts,{speculative:false}));}throw err;});
    inflight.set(d.key,entry); return entry.promise.then(clone);
  }
  window.pmPlayerDetails = {
    context, descriptor, load: request,
    invalidate: function(){generation++;cache.clear();bytes=0;},
    stats: function(){return {entries:cache.size,bytes:bytes,inflight:inflight.size,generation:generation,counters:counters};}
  };
})();

// The chart follows the modal's Dynasty/Redraft toggle: data carries both
// series (value_history = dynasty, value_history_redraft = redraft) and
// data.pmScoringType mirrors the toggle's current state. __pmVH (the Trades
// tab's "value change since trade") is NOT this: it stays dynasty always.
function _pmActiveVhFormat(data) {
  return (data && data.pmScoringType === 'redraft') ? 'redraft' : 'dynasty';
}
function _pmActiveValueHistory(data) {
  if (!data) return [];
  const series = _pmActiveVhFormat(data) === 'redraft'
    ? data.value_history_redraft : data.value_history;
  return Array.isArray(series) ? series : [];
}
function _pmVhLabel(fmt) {
  return fmt === 'redraft' ? 'Redraft Value History' : 'Dynasty Value History';
}

// Value-history chart renderer (Overview). Extracted from the
// details render so the deferred payload can draw the chart in
// place when the history arrives after first paint; the initial
// render calls it exactly as the inline block did.
function _pmRenderValueHistoryChart(data) {
      // ── Render value history chart in Overview panel ───────────────────────
      const _vhFmt = _pmActiveVhFormat(data);
      const _vhSeries = _pmActiveValueHistory(data);
      const _vhDiv = document.getElementById('playerValueChart');
      // Re-renders (format toggle, deferred patch) must be idempotent: drop
      // any range bar a previous draw inserted before drawing again, and
      // restamp the section label for the active format.
      if (_vhDiv && _vhDiv.parentNode) {
        _vhDiv.parentNode.querySelectorAll('.pvc-range-bar').forEach(b => b.remove());
      }
      const _vhLbl = document.getElementById('pmValueHistoryLabel');
      if (_vhLbl) _vhLbl.textContent = _pmVhLabel(_vhFmt);
      // A series can be non-empty yet carry no points at all (every row
      // null, e.g. a format whose tracking has not produced values for
      // this player): that is the empty state too, never a chart of
      // zeroes. The line renderer treats null as a gap, but the summary
      // below used to turn nulls into 0 and draw a flat line at 0.
      const _vhHasPoint = _vhSeries.some(d => d && ((d.value_1qb ?? d.value) != null || d.value_sf != null));
      // While the deferred payload is still in flight (data-vh-pending) or
      // its failure is on screen (data-vh-failed), an empty series means
      // "not arrived / not loaded", not "no history": never paint the
      // empty note over the loading state or the retryable error. The
      // deferred settle path clears both flags before drawing for real.
      if (_vhDiv && (!_vhSeries.length || !_vhHasPoint)
          && (_vhDiv.getAttribute('data-vh-pending') === '1'
            || _vhDiv.getAttribute('data-vh-failed') === '1')) {
        return;
      }
      if (_vhDiv && (!_vhSeries.length || !_vhHasPoint)) {
        // The active format has no history points yet (redraft tracking
        // only began in late October 2026): show the block with an honest
        // note instead of drawing the other format's line under this
        // format's label, and clear any stale summary from the last draw.
        const _vhSum = document.getElementById('pmVhSummary');
        if (_vhSum) { _vhSum.innerHTML = ''; _vhSum.style.display = 'none'; }
        _vhDiv.style.height = '';
        _vhDiv.innerHTML = '<div class="pm-vh-note" style="padding:10px 0;font-size:13px;color:var(--text-muted);">'
          + (_vhFmt === 'redraft'
            ? 'Redraft history is still building. Values have only been tracked since late October.'
            : 'No dynasty value history for this player yet.')
          + '</div>';
      }
      if (_vhHasPoint) {
        const chartDiv = document.getElementById('playerValueChart');
        if (chartDiv) {
          chartDiv.removeAttribute('data-vh-pending');
          chartDiv.removeAttribute('data-vh-failed');
          chartDiv.innerHTML = '';  // clears a prior thin-state note
          const fullHistory = _vhSeries;
          const formatDateLabel = (dateStr) => {
            if (!dateStr) return '';
            const m = String(dateStr).match(/^(\d{4})-(\d{2})-(\d{2})/);
            if (!m) return '';
            const [, year, month, day] = m;
            const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
            return `${monthNames[parseInt(month, 10) - 1]} ${parseInt(day, 10)}`;
          };
          const parseHistDate = (s) => {
            const m = String(s || '').match(/^(\d{4})-(\d{2})-(\d{2})/);
            return m ? new Date(+m[1], +m[2] - 1, +m[3]) : null;
          };
          const latestD   = parseHistDate(fullHistory[fullHistory.length - 1].as_of_date);
          const earliestD = parseHistDate(fullHistory[0].as_of_date);
          const spanDays  = (latestD && earliestD) ? (latestD - earliestD) / 86400000 : 0;

          // ── Range-aware summary above the chart ──────
          // The delta tracks the selected range, so switching
          // 1 Mo / 3 Mo / All re-answers "where is this value going" rather
          // than just redrawing. (No trend pill: it restated the delta's
          // direction, Kaedon's call 2026-11-04.)
          const _fmtVal = (v) => (typeof fmtInt === 'function')
            ? fmtInt(Math.round(v)) : Math.round(v).toLocaleString('en-US');
          // The range bar (created below) is re-homed into the summary
          // as a direct flex child, so the whole summary reads as one
          // compact cluster (value, delta + range, filter, uniform
          // gaps, no spread) at every width.
          // updateSummary() rewrites the summary's innerHTML on every
          // render, which detaches the bar; this closure reference
          // survives that, listeners intact, and the end of
          // updateSummary() appends it back.
          let _vhBarEl = null;
          function updateSummary(history) {
            const el = document.getElementById('pmVhSummary');
            if (!el) return;
            // Nulls are gaps, not zeroes: Number(null) is 0, so mapping
            // them through used to fabricate a 0 value / 0.0% summary
            // (and a flat line) for a series whose early rows predate
            // tracking. Keep only real points, in date order.
            const vals = history.map(d => (d.value_1qb ?? d.value) != null ? Number(d.value_1qb ?? d.value) : null)
              .filter(v => v != null && !isNaN(v));
            if (vals.length < 2) {
              // No summary cluster to join: park the bar back before the
              // chart (its standalone spot) rather than hiding it with
              // the summary.
              if (_vhBarEl && el.contains(_vhBarEl)) {
                el.parentNode.insertBefore(_vhBarEl, document.getElementById('playerValueChart'));
              }
              el.style.display = 'none'; el.innerHTML = ''; return;
            }
            el.style.display = '';
            const ysf2 = history.map(d => d.value_sf != null ? Number(d.value_sf) : null);
            // Pair each 1QB point with the SF point on its own date:
            // vals is null-filtered, so its indices no longer line up
            // with history/ysf2 once a gap exists.
            const dual = history.some((d, i) => (d.value_1qb ?? d.value) != null && ysf2[i] != null
              && Math.abs(Number(d.value_1qb ?? d.value) - ysf2[i]) > 1);
            const first = vals[0], last = vals[vals.length - 1];
            const diff = last - first;
            const pct = first ? diff / first * 100 : 0;
            const dir = pct > 0.5 ? 'up' : pct < -0.5 ? 'down' : 'flat';
            // Percent only, stacked beside the value (Kaedon's call
            // 2026-12-18): no arrow and no absolute point change, the
            // sign always shows, and "over <range>" sits directly
            // under the percent in the muted style.
            const pctTxt = `${pct < 0 ? '−' : '+'}${Math.abs(pct).toFixed(1)}%`;
            const activeBtn = document.querySelector('.pvc-range-bar .pvc-range-btn.is-active');
            const rangeLbl = activeBtn ? activeBtn.textContent.trim() : '';
            el.innerHTML = `
              <span class="pm-vh-now-lbl">${dual ? '1QB value' : 'Value'}</span>
              <div class="pm-vh-row">
                <span class="pm-vh-now-val">${_fmtVal(last)}</span>
                <div class="pm-vh-move">
                  <span class="pm-vh-delta ${dir}">${pctTxt}</span>
                  ${rangeLbl ? `<span class="pm-vh-range">over ${rangeLbl}</span>` : ''}
                </div>
              </div>`;
            // Peak/Floor are not in the summary (Kaedon's call
            // 2026-11-04): the chart's own Peak / Low callouts carry
            // them, with dates. Re-home the range bar into the value
            // row as its last item, right-aligned on that row.
            const _vhRow = el.querySelector('.pm-vh-row');
            if (_vhBarEl && _vhRow) _vhRow.appendChild(_vhBarEl);
          }

          let _vhLastHistory = fullHistory;
          function renderChart(history) {
            _vhLastHistory = history;
            updateSummary(history);
            const dates = history.map(d => formatDateLabel(d.as_of_date));

            // A date with no SF value stays a gap (null) so the line breaks
            // there. Substituting the primary value (the old ?? d.value
            // fallback) drew invented plunges to the 1QB line.
            const y1qb = history.map(d => (d.value_1qb ?? d.value) != null ? Number(d.value_1qb ?? d.value) : null);
            const ysf  = history.map(d => d.value_sf != null ? Number(d.value_sf) : null);

            // Show both 1QB and Superflex lines whenever they genuinely
            // diverge. Both columns are EMA-smoothed at the data layer
            // (smooth_value_history.py); the chart plots the stored values
            // exactly and never averages them itself. For players where SF
            // tracks 1QB the two coincide and we fall back to a single
            // "Value" line.
            const hasDualSeries = y1qb.some((v, i) => v != null && ysf[i] != null && Math.abs(v - ysf[i]) > 1);

            const isMobile = window.innerWidth <= 768;
            const chartHeight = isMobile ? 200 : 250;

            // A failed draw must never leave a silent grey box: the SVG
            // render is synchronous, so any throw lands on a compact
            // in-section error + Retry that redraws, and a resolved draw is
            // verified to have actually produced a chart before it counts
            // as success.
            const _vhDrawFailed = function () {
              if (!chartDiv.isConnected) return;
              if (window.brErrorState) {
                window.brErrorState(chartDiv, 'Could not load value history.', function () { renderChart(_vhLastHistory); }, { compact: true });
              }
            };
            try {
              if (!window.BRValueChart) throw new Error('BRValueChart unavailable');
              // Pin the container to the chart height before drawing so a
              // first open on a hidden panel and every later redraw measure
              // the same height (the SVG redraws itself on resize and on
              // Overview activation via pmSwitchTab).
              chartDiv.style.height = chartHeight + 'px';
              const vhSeries = [{
                name: hasDualSeries ? '1QB' : 'Value', values: y1qb,
                color: window.BRValueChart.heroColor, width: 3, hero: true,
              }];
              if (hasDualSeries) {
                vhSeries.push({
                  name: 'SF', values: ysf,
                  color: window.BRValueChart.sky, width: 1.5, dash: '8 5',
                });
              }
              window.BRValueChart.render(chartDiv, {
                height: chartHeight,
                labels: dates,
                series: vhSeries,
                band: hasDualSeries,
                peakLow: true,
                fmtVal: _fmtVal,
              });
              if (!chartDiv.querySelector('svg.br-vh-svg')) _vhDrawFailed();
            } catch (e) {
              _vhDrawFailed();
            }
          }

          // Time-range filter -- only show ranges the data actually spans (e.g. a
          // player with 2 weeks of history gets no "3 Mo"/"1 Yr" buttons).
          const RANGES = [{ label: '1 Mo', days: 30 }, { label: '3 Mo', days: 90 }, { label: '1 Yr', days: 365 }];
          const applicable = RANGES.filter(r => spanDays > r.days);
          if (applicable.length && latestD) {
            const subsetFor = (days) => {
              if (!isFinite(days)) return fullHistory;
              const cutoff = latestD.getTime() - days * 86400000;
              const sub = fullHistory.filter(d => { const dd = parseHistDate(d.as_of_date); return dd && dd.getTime() >= cutoff; });
              return sub.length ? sub : fullHistory;
            };
            const ranges = applicable.concat([{ label: 'All', days: Infinity }]);
            const bar = document.createElement('div');
            bar.className = 'otc-day-filters pvc-range-bar';
            bar.innerHTML = ranges.map(r =>
              `<button type="button" class="otc-day-filter pvc-range-btn${r.days === Infinity ? ' is-active' : ''}" data-days="${r.days}">${r.label}</button>`
            ).join('');
            chartDiv.parentNode.insertBefore(bar, chartDiv);
            _vhBarEl = bar;
            bar.addEventListener('click', (e) => {
              const b = e.target.closest('.pvc-range-btn');
              if (!b) return;
              bar.querySelectorAll('.pvc-range-btn').forEach(x => x.classList.toggle('is-active', x === b));
              renderChart(subsetFor(parseFloat(b.getAttribute('data-days'))));
            });
          }

          renderChart(fullHistory);
        }
      }
}

// ── Draft Pick Modal ────────────────────────────────────────────────────────
// Draft picks are class assets ("2027_1_mid"): several leagues hold one, so
// there is no single holder to show. The modal carries the pick's value, its
// value history, the pick-class ladder for the same season + round, and
// recent Trade DB trades involving that class of pick. Pick clicks route
// here explicitly; the player modal keeps rejecting pick ids.
function _pickSwitchTab(tab, ev) {
  if (ev && typeof ev.stopPropagation === 'function') ev.stopPropagation();
  const modal = document.getElementById('playerModal');
  if (!modal) return;
  modal.querySelectorAll('.pm-tab').forEach(t => {
    const on = t.getAttribute('data-ptab') === tab;
    t.classList.toggle('active', on);
    t.setAttribute('aria-selected', on ? 'true' : 'false');
  });
  modal.querySelectorAll('.pm-panel').forEach(p => p.classList.remove('pm-panel-active'));
  const panel = document.getElementById('pm-pick-panel-' + tab);
  if (panel) panel.classList.add('pm-panel-active');
}

function openPickModal(pickId, pickName) {
  if (document.getElementById('playerModal')) {
    closePlayerModal({ history: false, immediate: true, restoreFocus: false });
  }
  const overlay = document.createElement('div');
  overlay.className = 'player-modal-overlay';
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) closePlayerModal();
  });
  const modal = document.createElement('div');
  modal.className = 'player-modal';
  modal.id = 'playerModal';
  modal.setAttribute('role', 'dialog');
  modal.setAttribute('aria-modal', 'true');
  modal.setAttribute('aria-label', (pickName || 'Draft pick') + ': pick details');
  modal.innerHTML = `
    <div class="player-modal-header">
      <div class="player-modal-headshot-container pm-pick-ticket">
        <span class="pm-pick-ticket-icon"><i class="fa-solid fa-ticket"></i></span>
      </div>
      <div class="player-modal-title-section">
        <div class="player-modal-title-text">
          <h2 class="player-modal-name">${_pmEsc(pickName || 'Draft Pick')}</h2>
          <div class="player-modal-meta"><span>Draft pick</span></div>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:8px;flex-shrink:0;">
        <button class="player-modal-close" onclick="closePlayerModal()" aria-label="Close">×</button>
      </div>
    </div>
    <div class="pm-tab-bar" role="tablist" aria-label="Pick details">
      <button type="button" class="pm-tab active" role="tab" aria-selected="true" data-ptab="overview" onclick="_pickSwitchTab('overview', event)">Overview</button>
      <button type="button" class="pm-tab" role="tab" aria-selected="false" data-ptab="trades" onclick="_pickSwitchTab('trades', event)">Trades</button>
    </div>
    <div class="player-modal-body" id="playerModalBody">
      <div class="pm-panel pm-panel-active" id="pm-pick-panel-overview" role="tabpanel">
        <div class="pm-loading">Loading pick…</div>
      </div>
      <div class="pm-panel" id="pm-pick-panel-trades" role="tabpanel">
        <div class="pm-loading">Loading trades…</div>
      </div>
    </div>`;
  overlay.appendChild(modal);
  document.body.appendChild(overlay);
  document.body.style.overflow = 'hidden';
  overlay.dataset.playerId = String(pickId);

  const overview = modal.querySelector('#pm-pick-panel-overview');
  const tradesPanel = modal.querySelector('#pm-pick-panel-trades');
  const _fmtV = (v) => (v == null || isNaN(+v)) ? '-'
    : (Math.round(+v * 10) / 10).toLocaleString('en-US');
  const _parseD = (s) => {
    const m = String(s || '').match(/^(\d{4})-(\d{2})-(\d{2})/);
    return m ? new Date(+m[1], +m[2] - 1, +m[3]) : null;
  };
  const _dateLbl = (s) => {
    const d = _parseD(s);
    if (!d) return '';
    const mn = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    return mn[d.getMonth()] + ' ' + d.getDate();
  };

  let _detail = null;
  let _history = [];
  let _ladderFmt = '1qb';

  function _renderPickChart(rangeDays) {
    const chartDiv = document.getElementById('pmPickValueChart');
    const sumEl = document.getElementById('pmPickVhSummary');
    if (!chartDiv) return;
    const pts = _history.filter(d => d && ((d.value_1qb ?? d.value) != null || d.value_sf != null));
    if (!pts.length || !window.BRValueChart) {
      chartDiv.innerHTML = '<div class="pm-vh-note" style="padding:10px 0;font-size:13px;color:var(--text-muted);">No value history for this pick yet.</div>';
      if (sumEl) sumEl.innerHTML = '';
      return;
    }
    const latestD = _parseD(pts[pts.length - 1].as_of_date);
    let sub = pts;
    if (isFinite(rangeDays) && latestD) {
      const cutoff = latestD.getTime() - rangeDays * 86400000;
      const f = pts.filter(d => { const dd = _parseD(d.as_of_date); return dd && dd.getTime() >= cutoff; });
      if (f.length) sub = f;
    }
    const y1 = sub.map(d => (d.value_1qb ?? d.value) != null ? Number(d.value_1qb ?? d.value) : null);
    const ysf = sub.map(d => d.value_sf != null ? Number(d.value_sf) : null);
    const dual = y1.some((v, i) => v != null && ysf[i] != null && Math.abs(v - ysf[i]) > 1);
    const series = [{ name: dual ? '1QB' : 'Value', values: y1, color: window.BRValueChart.heroColor, width: 3, hero: true }];
    if (dual) series.push({ name: 'SF', values: ysf, color: window.BRValueChart.sky, width: 1.5, dash: '8 5' });
    const vals = y1.filter(v => v != null);
    if (sumEl) {
      if (vals.length >= 2) {
        const first = vals[0], last = vals[vals.length - 1];
        const diff = last - first;
        const pct = first ? (diff / first) * 100 : 0;
        const dir = pct > 0.5 ? 'up' : pct < -0.5 ? 'down' : 'flat';
        // Same summary format as the player modal: percent only,
        // stacked beside the value, "over <range>" underneath.
        const pctTxt = (pct < 0 ? '−' : '+') + Math.abs(pct).toFixed(1) + '%';
        const activeBtn = document.querySelector('#pmPickRangeBar .pvc-range-btn.is-active');
        const rangeLbl = activeBtn ? activeBtn.textContent.trim() : 'All';
        sumEl.innerHTML = '<span class="pm-vh-now-lbl">' + (dual ? '1QB value' : 'Value') + '</span>'
          + '<div class="pm-vh-row"><span class="pm-vh-now-val">' + _fmtV(last) + '</span>'
          + '<div class="pm-vh-move"><span class="pm-vh-delta ' + dir + '">' + pctTxt + '</span>'
          + '<span class="pm-vh-range">over ' + rangeLbl + '</span></div></div>';
      } else {
        sumEl.innerHTML = '';
      }
    }
    const isMobile = window.innerWidth <= 768;
    const chartHeight = isMobile ? 200 : 250;
    chartDiv.style.height = chartHeight + 'px';
    chartDiv.innerHTML = '';
    window.BRValueChart.render(chartDiv, {
      height: chartHeight,
      labels: sub.map(d => _dateLbl(d.as_of_date)),
      series,
      band: dual,
      peakLow: true,
      fmtVal: (v) => _fmtV(v),
    });
  }

  function _renderPickOverview() {
    if (!_detail || !overview) return;
    const d = _detail;
    const nameEl = modal.querySelector('.player-modal-name');
    if (nameEl && d.name) nameEl.textContent = d.name;
    const pts = _history.filter(x => x && (x.value_1qb ?? x.value) != null);
    const v1 = pts.length ? Number(pts[pts.length - 1].value_1qb ?? pts[pts.length - 1].value) : d.value;
    const vsf = (() => {
      const sp = _history.filter(x => x && x.value_sf != null);
      return sp.length ? Number(sp[sp.length - 1].value_sf) : d.sf_value;
    })();
    let chg30 = null, peak = null;
    if (pts.length) {
      peak = Math.max.apply(null, pts.map(x => Number(x.value_1qb ?? x.value)));
      const latestD = _parseD(pts[pts.length - 1].as_of_date);
      if (latestD && pts.length >= 2) {
        const cutoff = latestD.getTime() - 30 * 86400000;
        const base = pts.filter(x => { const dd = _parseD(x.as_of_date); return dd && dd.getTime() <= cutoff; });
        const b = base.length ? Number(base[base.length - 1].value_1qb ?? base[base.length - 1].value) : Number(pts[0].value_1qb ?? pts[0].value);
        if (b) chg30 = ((v1 - b) / b) * 100;
      }
    }
    const chg30Txt = chg30 == null ? '-'
      : (chg30 > 0 ? '+' : chg30 < 0 ? '−' : '') + Math.abs(chg30).toFixed(1) + '%';
    const hero = '<div class="pm-hero-row">'
      + '<div class="pm-hero-stat pm-hero-primary"><div class="pm-hero-label">Value</div>'
      + '<div class="pm-hero-val">' + _fmtV(v1 != null ? v1 : d.value) + '</div>'
      + '<div class="pm-hero-sub">1QB</div></div>'
      + '<div class="pm-hero-stat"><div class="pm-hero-label">SF Value</div>'
      + '<div class="pm-hero-val">' + _fmtV(vsf != null ? vsf : d.sf_value) + '</div>'
      + '<div class="pm-hero-sub">Superflex</div></div>'
      + '<div class="pm-hero-stat"><div class="pm-hero-label">30D Change</div>'
      + '<div class="pm-hero-val">' + chg30Txt + '</div>'
      + '<div class="pm-hero-sub">1QB value</div></div>'
      + '<div class="pm-hero-stat"><div class="pm-hero-label">Peak</div>'
      + '<div class="pm-hero-val">' + _fmtV(peak != null ? peak : (v1 != null ? v1 : d.value)) + '</div>'
      + '<div class="pm-hero-sub">Tracked history</div></div>'
      + '</div>';
    const ranges = [['7D', 7], ['30D', 30], ['90D', 90], ['All', Infinity]];
    const chartBlock = '<div class="player-modal-section">'
      + '<div class="pm-section-header"><span class="pm-section-label">Value History</span></div>'
      + '<div class="pm-vh-summary" id="pmPickVhSummary" aria-live="polite"></div>'
      + '<div class="otc-day-filters pvc-range-bar" id="pmPickRangeBar">'
      + ranges.map(([lbl, days]) => '<button type="button" class="otc-day-filter pvc-range-btn' + (!isFinite(days) ? ' is-active' : '') + '" data-days="' + days + '">' + lbl + '</button>').join('')
      + '</div>'
      + '<div id="pmPickValueChart"></div></div>';
    const ladderRows = (d.ladder || []).map(r => {
      const val = _ladderFmt === 'sf' ? r.sf_value : r.value;
      return '<div class="pm-pick-ladder-row' + (r.is_current ? ' is-current' : '') + '">'
        + '<span class="pm-pick-ladder-name">' + _pmEsc(r.name) + '</span>'
        + '<span class="pm-pick-ladder-val">' + _fmtV(val) + '</span></div>';
    }).join('');
    const ladder = '<div class="player-modal-section">'
      + '<div class="pm-section-header"><span class="pm-section-label">Pick Class · ' + d.season + ' Round ' + d.round + '</span>'
      + '<div class="otc-day-filters pvc-range-bar" id="pmPickLadderToggle">'
      + '<button type="button" class="otc-day-filter pvc-range-btn is-active" data-fmt="1qb">1QB</button>'
      + '<button type="button" class="otc-day-filter pvc-range-btn" data-fmt="sf">SF</button></div></div>'
      + '<div id="pmPickLadder">' + (ladderRows || '<div class="pm-loading">No ladder values for this class.</div>') + '</div></div>';
    overview.innerHTML = hero + '<hr class="pm-section-divider">' + chartBlock + ladder;
    const bar = document.getElementById('pmPickRangeBar');
    if (bar) bar.addEventListener('click', (e) => {
      const b = e.target.closest('.pvc-range-btn');
      if (!b) return;
      bar.querySelectorAll('.pvc-range-btn').forEach(x => x.classList.toggle('is-active', x === b));
      _renderPickChart(parseFloat(b.getAttribute('data-days')));
    });
    const tog = document.getElementById('pmPickLadderToggle');
    if (tog) tog.addEventListener('click', (e) => {
      const b = e.target.closest('.pvc-range-btn');
      if (!b) return;
      _ladderFmt = b.getAttribute('data-fmt');
      tog.querySelectorAll('.pvc-range-btn').forEach(x => x.classList.toggle('is-active', x === b));
      const lad = document.getElementById('pmPickLadder');
      if (lad && _detail) {
        lad.innerHTML = (_detail.ladder || []).map(r => {
          const val = _ladderFmt === 'sf' ? r.sf_value : r.value;
          return '<div class="pm-pick-ladder-row' + (r.is_current ? ' is-current' : '') + '">'
            + '<span class="pm-pick-ladder-name">' + _pmEsc(r.name) + '</span>'
            + '<span class="pm-pick-ladder-val">' + _fmtV(val) + '</span></div>';
        }).join('');
      }
    });
    _renderPickChart(Infinity);
  }

  function _renderPickTrades() {
    if (!tradesPanel || !_detail) return;
    const trades = _detail.trades || [];
    if (!trades.length) {
      tradesPanel.innerHTML = '<div class="pm-loading">No recent trades for this pick class.</div>';
      return;
    }
    const asset = (a) => '<div class="pm-pick-asset">' + _pmEsc(a.name)
      + (a.position ? ' <span class="pm-pick-asset-pos">' + _pmEsc(a.position) + '</span>' : '') + '</div>';
    tradesPanel.innerHTML = '<div class="player-modal-section">'
      + '<div class="pm-section-header"><span class="pm-section-label">Recent Trades · '
      + _detail.season + ' Round ' + _detail.round + ' picks</span></div>'
      + trades.map(t => '<div class="pm-trade-card"><div class="pm-trade-head"><div class="pm-trade-head-main">'
        + '<span class="pm-trade-date">' + _pmEsc(t.date || '') + '</span></div></div>'
        + '<div class="pm-trade-body"><div class="pm-trade-col">' + (t.side_a || []).map(asset).join('') + '</div>'
        + '<div class="pm-trade-swap">⇄</div>'
        + '<div class="pm-trade-col">' + (t.side_b || []).map(asset).join('') + '</div></div></div>').join('')
      + '</div>';
  }

  Promise.all([
    _pmFetch('/api/pick-details/' + encodeURIComponent(pickId), 15000)
      .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); }),
    _pmFetch('/api/player-value-history/' + encodeURIComponent(pickId) + '?days=365&league_type=1qb', 15000)
      .then(r => (r.ok ? r.json() : { history: [] }))
      .catch(() => ({ history: [] })),
  ]).then(([d, h]) => {
    if (!modal.isConnected) return;
    _detail = d;
    _history = (h && h.history) || [];
    _renderPickOverview();
    _renderPickTrades();
  }).catch(() => {
    if (!modal.isConnected) return;
    if (overview) overview.innerHTML = '<div class="pm-loading">Pick details unavailable right now.</div>';
    if (tradesPanel) tradesPanel.innerHTML = '';
  });
}
window.openPickModal = openPickModal;

function openPlayerModal(playerId, playerName, opts) {
  opts = opts || {};
  if (!opts.teamNavigation) {
    _pmTeamNavHistory = [];
    _pmTeamAdvOpen = false; _pmTeamSchedOpen = false; _pmTeamOtherOpen = false;
  }
  _pmTeamRestore = opts.restoreTeam || null;

  // Keep one modal and one request owner. A history restore may arrive while a
  // soft-navigation callback is still settling.
  if (document.getElementById('playerModal')) closePlayerModal({ history: false, immediate: true, preserveNavigation: !!opts.teamNavigation, restoreFocus: false });

  // Guests: a player-name click goes to the public player page (SEO landing),
  // not the in-app modal. Signed-in users keep the modal. opts.force bypasses
  // this (used when auto-opening from ?player= after sign-in).
  if (!opts.force && !window._isSignedIn) {
    const _guestSlug = pmSlugify(playerName);
    if (_guestSlug) {
      window.location.href = '/player/' + _guestSlug + '/trade-value';
      return;
    }
  }

  const _ppSlug = pmSlugify(playerName);

  // Resolve every response-affecting field through the shared loader.
  const _detailsDescriptor = window.pmPlayerDetails.descriptor(playerId, opts);
  const platform = _detailsDescriptor.ctx.platform;
  const season = _detailsDescriptor.ctx.season;
  const leagueId = _detailsDescriptor.ctx.leagueId || null;
  const apiUrl = _detailsDescriptor.url;

  // Fire the lazy section fetches and the deferred details payload NOW,
  // in parallel with the core request below; the section loaders adopt
  // these in-flight promises instead of starting cold after first paint.
  try { _pmStartEarlyFetches(playerId, _detailsDescriptor); } catch (_) {}
  // The deferred build is the modal's heaviest payload (value history,
  // prospect data, eligibility, breakout flags): a cold build measured
  // 20-30s in production, past the shared 15s small-fetch timeout, and a
  // timed-out attempt used to resolve null and leave every deferred-gated
  // tab (Breakout above all) hidden for that whole modal open. Give it a
  // 30s budget and one quiet retry: by the time a cold first attempt has
  // timed out, the server has usually finished and cached that build, so
  // the retry lands fast.
  const _deferredKey = 'deferred:' + playerId + ':' + _detailsDescriptor.ctx.season + ':' + (_detailsDescriptor.ctx.leagueId || '');
  const _deferredPromise = _pmSmallFetch(
    _deferredKey, _detailsDescriptor.url + '&deferred=1', 30000)
    .then(function (d) {
      if (d) return d;
      return _pmSmallFetch(_deferredKey + ':retry', _detailsDescriptor.url + '&deferred=1', 30000);
    });
  // Value History chart: its OWN fetch pair (dynasty + redraft series
  // from the standalone endpoint, the same one the pick modal uses), so
  // the chart draws as soon as the history lands instead of waiting for
  // the deferred payload above. The pair settles together: the
  // Dynasty/Redraft toggle reads both series off the modal's data
  // object, so a half-arrived pair is never drawn. A null pair (both
  // fetches failed) lands the chart block on its retryable error; the
  // deferred payload neither waits for nor is waited on by this fetch.
  const _vhBaseUrl = '/api/player-value-history/' + encodeURIComponent(playerId)
    + '?days=365&league_type=' + encodeURIComponent(_detailsDescriptor.ctx.leagueType)
    + '&league_size=' + encodeURIComponent(_detailsDescriptor.ctx.leagueSize);
  const _vhKeyBase = 'vh:' + playerId + ':' + _detailsDescriptor.ctx.leagueType
    + ':' + _detailsDescriptor.ctx.leagueSize;
  function _pmFetchVhPair(keySuffix) {
    return Promise.all([
      _pmSmallFetch(_vhKeyBase + ':dynasty' + keySuffix, _vhBaseUrl, 15000),
      _pmSmallFetch(_vhKeyBase + ':redraft' + keySuffix, _vhBaseUrl + '&scoring_type=redraft', 15000),
    ]).then(function (pair) {
      if (!pair[0] && !pair[1]) return null;
      return {
        dynasty: (pair[0] && Array.isArray(pair[0].history)) ? pair[0].history : [],
        redraft: (pair[1] && Array.isArray(pair[1].history)) ? pair[1].history : [],
      };
    });
  }
  const _vhPromise = _pmFetchVhPair('');
  // Breakout tab flags have their own light endpoint (cached ID sets
  // only: no value history, no prospect load, no league sync), fired in
  // parallel so the tab's visibility never waits on the full deferred
  // build above. One quiet retry on failure, same reasoning as the
  // deferred payload: a cold flags build warms the shared cache the
  // retry then reads.
  const _boFlagsUrl = '/api/player-breakout-tab/' + encodeURIComponent(playerId)
    + '?season=' + encodeURIComponent(_detailsDescriptor.ctx.season);
  const _boFlagsPromise = _pmFetch(_boFlagsUrl, 20000)
    .then(function (r) { return r.ok ? r.json() : null; })
    .catch(function () { return null; })
    .then(function (d) {
      if (d) return d;
      return _pmFetch(_boFlagsUrl, 20000)
        .then(function (r) { return r.ok ? r.json() : null; })
        .catch(function () { return null; });
    });

  // Create modal overlay
  const overlay = document.createElement('div');
  overlay.className = 'player-modal-overlay';
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) {
      closePlayerModal();
    }
  });

  // Create modal
  const modal = document.createElement('div');
  modal.className = 'player-modal';
  modal.id = 'playerModal';
  modal.setAttribute('role', 'dialog');
  modal.setAttribute('aria-modal', 'true');
  modal.setAttribute('aria-label', (playerName ? playerName + ': player details' : 'Player details'));

  modal.innerHTML = `
    <div class="player-modal-header">
        <div class="player-modal-headshot-container">
          <img class="player-modal-headshot" id="playerModalHeadshot" src="" alt="${playerName || 'Player'}" />
        </div>
      <div class="player-modal-title-section">
        <div class="player-modal-title-text">
          <h2 class="player-modal-name">${playerName || 'Loading...'}</h2>
          <div class="player-modal-meta" id="playerModalMeta">
            <span class="skeleton skeleton-line" style="display:inline-block;width:150px;height:12px;margin:2px 0 0;border-radius:5px;"></span>
          </div>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:8px;flex-shrink:0;">
        <button class="player-modal-watchlist-btn" id="playerModalWatchlistBtn" title="Add to watchlist" aria-pressed="false" style="display: none;"><span class="wl-star-glyph" aria-hidden="true">☆</span></button>
        ${_ppSlug ? `<a class="player-modal-page-btn" href="/player/${_ppSlug}/trade-value" title="View full player page">Player Page</a>` : ''}
        <button class="player-modal-close" onclick="closePlayerModal()" aria-label="Close">×</button>
      </div>
    </div>
    <div id="pmBrTagStrip"></div>
    <div class="pm-tab-bar" id="pmTabBar" role="tablist" aria-label="Player details" style="display:none">
      <button type="button" class="pm-tab active" role="tab" aria-selected="true" data-tab="overview" onclick="pmSwitchTab('overview', event)">Overview</button>
      <button type="button" class="pm-tab" role="tab" aria-selected="false" data-tab="stats" onclick="pmSwitchTab('stats', event)">Stats</button>
      <button type="button" class="pm-tab" role="tab" aria-selected="false" id="pmTabTeam" data-tab="team" onclick="pmSwitchTab('team', event)">Team</button>
      <button type="button" class="pm-tab" role="tab" aria-selected="false" id="pmTabMetrics" data-tab="metrics" onclick="pmSwitchTab('metrics', event)">Advanced</button>
      <button type="button" class="pm-tab" role="tab" aria-selected="false" id="pmTabProspect" data-tab="prospect" onclick="pmSwitchTab('prospect', event)">Rookie</button>
      <button type="button" class="pm-tab" role="tab" aria-selected="false" id="pmTabBreakout" data-tab="breakout" onclick="pmSwitchTab('breakout', event)">Breakout</button>
      <button type="button" class="pm-tab" role="tab" aria-selected="false" data-tab="trades" onclick="pmSwitchTab('trades', event)">Trades</button>
    </div>
    <div class="player-modal-body" id="playerModalBody">
      <div class="pm-skel" style="padding:16px 18px;">
        <div class="pm-hero-row">
          <div class="pm-hero-stat pm-hero-primary">
            <div class="skeleton skeleton-line" style="width:64%;height:9px;margin:0 auto 9px;"></div>
            <div class="skeleton skeleton-line" style="width:50%;height:22px;margin:2px auto 9px;"></div>
            <div class="skeleton skeleton-line" style="width:80%;height:8px;margin:0 auto;"></div>
          </div>
          <div class="pm-hero-stat">
            <div class="skeleton skeleton-line" style="width:64%;height:9px;margin:0 auto 9px;"></div>
            <div class="skeleton skeleton-line" style="width:50%;height:22px;margin:2px auto 9px;"></div>
            <div class="skeleton skeleton-line" style="width:80%;height:8px;margin:0 auto;"></div>
          </div>
          <div class="pm-hero-stat">
            <div class="skeleton skeleton-line" style="width:64%;height:9px;margin:0 auto 9px;"></div>
            <div class="skeleton skeleton-line" style="width:50%;height:22px;margin:2px auto 9px;"></div>
            <div class="skeleton skeleton-line" style="width:80%;height:8px;margin:0 auto;"></div>
          </div>
        </div>
        <hr class="pm-section-divider">
        <div class="skeleton skeleton-line" style="width:96px;height:10px;margin:14px 0 12px;"></div>
        <div class="skeleton" style="height:200px;border-radius:12px;"></div>
      </div>
    </div>
  `;

  overlay.appendChild(modal);
  document.body.appendChild(overlay);
  // BR tag strip: the modal is the evidence home for every chip on
  // every surface. One line under the header (BR Target pill,
  // confidence, the record's short headline); expanding shows the
  // picture panel built from the record's display fields. The
  // fetch is independent of the details payload and fails silent.
  try {
    fetch('/api/br-tag/' + encodeURIComponent(playerId))
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (d) {
        var host = document.getElementById('pmBrTagStrip');
        if (!host || !d || !d.tag) return;
        if (!document.getElementById('playerModal')) return;
        var t = d.tag;
        var disp = t.display || {};
        var pos = t.position || (disp.cost && disp.cost.pos) || '';
        // State-aware framing (Kaedon, 2026-12-29): the live BR
        // Target presentation (navy pill, confidence, succession /
        // dumbbell picture) belongs ONLY to a current-edition,
        // non-expired record. An expired or graded record is
        // history: it renders in the muted history treatment below
        // and never with live-call framing, however the frozen call
        // was shaped. The server clears the live picture fields on
        // non-live records (br_tags.tag_record); this branch is the
        // presentation side of the same rule, keyed on the state
        // the record carries - no gate is re-derived here.
        var isLive = t.state === 'live' && !disp.history;
        var verbLabel = disp.verb_label || (t.verb === 'Buy' ? 'Target' : t.verb || '');
        var headline = disp.headline || ((disp.evidence_clean || [])[0] || '');
        var targetIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><circle cx="12" cy="12" r="6.5"/><circle cx="12" cy="12" r="1.6" fill="currentColor" stroke="none"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3"/></svg>';
        var head;
        if (isLive) {
          head = '<button type="button" class="br-tag-strip-head" aria-expanded="false">'
            + '<span class="br-tag-pill">' + targetIcon + '<span class="br-tag-pill-br">BR</span><span class="br-tag-pill-verb">' + _pmEsc(verbLabel) + '</span></span>'
            + '<span class="br-tag-strip-meta">' + _pmEsc(t.confidence || '') + '<span class="br-tag-meta-word"> confidence</span></span>'
            + '<span class="br-tag-strip-ev">' + _pmEsc(headline) + '</span>'
            + '<span class="br-tag-strip-caret">&#9660;</span></button>';
        } else {
          var histWord = t.state === 'graded' ? 'Graded: ' + (t.outcome || '') : 'Expired';
          head = '<button type="button" class="br-tag-strip-head br-tag-hist-head" aria-expanded="false">'
            + '<span class="br-tag-hist-chip">Past BR call</span>'
            + '<span class="br-tag-strip-meta">' + _pmEsc(histWord) + '</span>'
            + '<span class="br-tag-strip-ev br-tag-hist-ev">' + _pmEsc(headline) + '</span>'
            + '<span class="br-tag-strip-caret">&#9660;</span></button>';
        }
        // Expanded panel: ONE picture, built only from the record's
        // own display fields (server-derived in br_tags._display_block).
        // The dynasty trade-market side of the cost stamp never
        // reaches this renderer.
        var pic = disp.picture || null;
        var succ = disp.succession || null;
        var panel = '';
        if (succ || pic) {
          panel += '<div class="br-tag-pic">';
          if (succ) {
            var spotsTag = '';
            if (pic && pic.spots) {
              spotsTag = '<span class="br-spots-tag">' + (pic.spots > 0 ? '+' : '') + pic.spots + ' spots</span>';
            }
            panel += '<div class="br-succ-line">'
              + '<span class="br-succ-flow"><span class="br-succ-chip br-succ-out">' + _pmEsc(succ.out_name || '') + '<span class="br-succ-state">OUT</span></span>'
              + '<svg class="br-succ-arrow" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><path d="M4 12h15M13 5l7 7-7 7"/></svg>'
              + '<span class="br-succ-chip br-succ-heir">' + _pmEsc(succ.heir_name || t.name || '') + '<span class="br-succ-state">NEXT UP</span></span></span>'
              + spotsTag + '</div>';
          }
          if (pic) {
            var lo = Math.max(1, Math.min(pic.proj_rank, pic.adp_rank) - 8);
            var hi = Math.max(pic.proj_rank, pic.adp_rank) + 11;
            if (hi - lo < 24) hi = lo + 24;
            var pct = function (r) { return ((r - lo) / (hi - lo) * 100).toFixed(1); };
            var projPct = pct(pic.proj_rank), adpPct = pct(pic.adp_rank);
            var segL = Math.min(projPct, adpPct), segW = Math.abs(projPct - adpPct);
            var clampLbl = function (p) { return Math.max(13, Math.min(87, p)); };
            var spotsTag2 = '';
            if (!succ && pic.spots) {
              spotsTag2 = '<div class="br-pic-spotsrow"><span class="br-spots-tag">' + (pic.spots > 0 ? '+' : '') + pic.spots + ' spots</span></div>';
            }
            panel += spotsTag2 + '<div class="br-dumbbell">'
              + '<div class="br-db-label br-db-label-top" style="left:' + clampLbl(projPct) + '%"><b>Proj. ' + _pmEsc(pos) + pic.proj_rank + '</b><span>PROJECTED FINISH</span></div>'
              + '<div class="br-db-track"><div class="br-db-seg" style="left:' + segL + '%;width:' + segW + '%"></div>'
              + '<span class="br-db-dot br-db-dot-proj" style="left:' + projPct + '%"></span>'
              + '<span class="br-db-dot br-db-dot-adp" style="left:' + adpPct + '%"></span></div>'
              + '<div class="br-db-label br-db-label-bottom" style="left:' + clampLbl(adpPct) + '%"><span>DRAFT COST</span><b>ADP ' + _pmEsc(pos) + pic.adp_rank + (pic.adp ? ' · Pick ' + pic.adp : '') + '</b></div>'
              + '<span class="br-db-end br-db-end-lo">' + _pmEsc(pos) + lo + '</span><span class="br-db-end br-db-end-hi">' + _pmEsc(pos) + hi + '</span>'
              + '</div>';
          } else if (succ && disp.cost_line) {
            panel += '<div class="br-tag-costline">' + _pmEsc(disp.cost_line) + '</div>';
          }
          panel += '</div>';
        } else {
          panel = '<div class="br-tag-pic">'
            + (disp.evidence_clean || []).map(function (e) { return '<div class="br-tag-strip-line">' + _pmEsc(e) + '</div>'; }).join('')
            + '</div>';
        }
        var _fmtD = function (s) {
          var m = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(s || ''));
          if (!m) return String(s || '');
          var months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
          return months[parseInt(m[2], 10) - 1] + ' ' + parseInt(m[3], 10) + ', ' + m[1];
        };
        var triggerText = String(t.trigger || '').replace(/^Changes if /, '');
        var foot = '<div class="br-tag-foot">'
          + (isLive && triggerText ? '<span class="br-tag-foot-trigger"><b>What changes this:</b> ' + _pmEsc(triggerText) + '</span>' : '<span></span>')
          + '<span class="br-tag-foot-meta">Redraft · As of ' + _pmEsc(_fmtD(t.asOf)) + ' · Expires ' + _pmEsc(_fmtD(t.expiry)) + '</span></div>';
        var body = '<div class="br-tag-strip-body" hidden>' + panel + foot
          + (t.outcome ? '<div class="br-tag-strip-line"><b>Outcome:</b> ' + _pmEsc(t.outcome) + (t.outcome_reason ? ' · ' + _pmEsc(t.outcome_reason) : '') + '</div>' : '')
          + '</div>';
        host.innerHTML = '<div class="br-tag-strip' + (isLive ? '' : ' br-tag-strip-history') + '">' + head + body + '</div>';
        var btn = host.querySelector('.br-tag-strip-head');
        var bodyEl = host.querySelector('.br-tag-strip-body');
        btn.addEventListener('click', function () {
          var open = bodyEl.hidden;
          bodyEl.hidden = !open;
          btn.setAttribute('aria-expanded', String(open));
        });
      })
      .catch(function () {});
  } catch (_) {}
  // Bind the tab bar to this player NOW, not when the details payload
  // lands further down: the header-Job painter (_pmRolePaintHeaderJob)
  // is guarded on dataset.pmPlayerId, and both of its triggers (the
  // role payload landing via _pmRoleNoteHeaderJob, the meta render in
  // the details callback) can fire before the details callback assigns
  // the dataset below — with a warm role endpoint or the session
  // small-fetch cache, the Job then never painted at all. Setting the
  // identity here is safe: every other pmPlayerId consumer is either
  // click-driven (tab switches, Role load) or additionally requires
  // rendered panels / a visible tab bar (live-panel refresh, modal
  // tour), none of which exist in the skeleton state, and the
  // painter's own pid check still blocks a stale player's job.
  const _pmBarEarly = modal.querySelector('#pmTabBar');
  if (_pmBarEarly) _pmBarEarly.dataset.pmPlayerId = String(playerId);
  document.body.style.overflow = 'hidden';
  overlay.dataset.playerId = String(playerId);
  overlay.dataset.playerName = playerName || '';
  const underlyingUrl = new URL(window.location.href);
  underlyingUrl.searchParams.delete('player'); underlyingUrl.searchParams.delete('player_name'); underlyingUrl.searchParams.delete('player_tab');
  overlay.dataset.pageUrl = underlyingUrl.pathname + underlyingUrl.search + underlyingUrl.hash;
  window.__brPlayerModal = { id: String(playerId), name: playerName || '', tab: opts.tab || 'overview' };
  const modalUrl = new URL(window.location.href);
  modalUrl.searchParams.set('player', playerId);
  if (playerName) modalUrl.searchParams.set('player_name', playerName);
  modalUrl.searchParams.set('player_tab', opts.tab || 'overview');
  const modalState = Object.assign({}, history.state || {}, { brPlayerModal: true, brPlayerId: String(playerId) });
  if (opts.teamNavigation) {
    // Teammates are an in-dialog navigation stack, not browser entries.
    history.replaceState(modalState, '', modalUrl);
  } else if (!opts.fromHistory) {
    history.pushState(modalState, '', modalUrl);
  } else if (!(history.state && history.state.brPlayerModal)) {
    // A shared/direct ?player URL needs a safe page entry beneath its modal.
    const pageUrl = new URL(modalUrl); pageUrl.searchParams.delete('player'); pageUrl.searchParams.delete('player_name'); pageUrl.searchParams.delete('player_tab');
    history.replaceState(Object.assign({}, history.state || {}, { brPlayerModal: false }), '', pageUrl);
    history.pushState(modalState, '', modalUrl);
  }

  // ── Accessibility: focus management + focus trap ──────────────────────────
  // Remember what had focus so closePlayerModal can restore it, then move focus
  // into the dialog so keyboard and screen-reader users land inside it instead
  // of tabbing through the page behind the overlay.
  if (!opts.teamNavigation) _pmModalOriginalFocus = (document.activeElement instanceof HTMLElement) ? document.activeElement : null;
  overlay._pmReturnFocus = _pmModalOriginalFocus;
  const _pmCloseBtn = modal.querySelector('.player-modal-close');
  if (_pmCloseBtn) { try { _pmCloseBtn.focus(); } catch (_) {} }
  // Keep Tab / Shift+Tab cycling within the dialog. Focusables are queried at
  // key time so tabs/buttons added after the async data load are included.
  overlay.addEventListener('keydown', function (e) {
    if (e.key !== 'Tab') return;
    const focusables = modal.querySelectorAll(
      'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
    );
    const visible = Array.prototype.filter.call(focusables, el => el.getClientRects().length > 0);
    if (!visible.length) return;
    const first = visible[0], last = visible[visible.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  });

  // Wire the watchlist star (add/remove this player from the device watchlist).
  try {
    const _wlBtn = document.getElementById('playerModalWatchlistBtn');
    if (_wlBtn && typeof _toggleWatchlist === 'function') {
      _wlBtn.style.display = '';
      _updateWatchlistBtn(_wlBtn, playerId);
      _wlBtn.onclick = function () {
        _toggleWatchlist({ player_id: playerId, name: playerName || '', position: (opts.position || '') });
        _updateWatchlistBtn(_wlBtn, playerId);
      };
    }
  } catch (_) {}

  // Shared loader deduplicates a click with queued/in-flight warm-up. The modal
  // owns only rendering; closing it never aborts adopted shared work.
  const _clickStarted = (window.performance && performance.now) ? performance.now() : Date.now();
  // Secondary modal-only work keeps DOM ownership and is aborted on close;
  // the shared details request deliberately does not use this controller.
  const _modalController = (typeof AbortController !== 'undefined') ? new AbortController() : null;
  overlay._pmRequestController = _modalController;
  if (typeof window.pmPromotePlayerWarmup === 'function') window.pmPromotePlayerWarmup(playerId, opts);
  // The details load is a named step so the error state's Try again can
  // re-run it IN PLACE (see _pmLoadDetails below). The old retry closed and
  // reopened the modal: closePlayerModal() defers to history.back(), and the
  // pending popstate then tore down the freshly reopened modal, so Try again
  // read as "close" to the user.

  const contextBreakoutCandidate = opts.isBreakoutCandidate === true && opts.breakoutCandidate
    ? opts.breakoutCandidate
    : null;
  // Breakout eligibility is lazy: fetched only when the Breakout tab is opened,
  // not on every modal open.

  // Details and eligibility intentionally have separate lifecycles. A slow or
  // unavailable Breakout service must never hold the useful player profile.
  function _pmLoadDetails() {
  window.pmPlayerDetails.load(playerId, opts).then(data => {
      const breakoutData = contextBreakoutCandidate;

      const modalBody = document.getElementById('playerModalBody');
      if (!modalBody || !overlay.isConnected || overlay.dataset.closed === '1'
          || document.querySelector('.player-modal-overlay') !== overlay
          || overlay.dataset.playerId !== String(playerId)) return; // stale/closed request
      window.__pmWarmMetrics.detailsRendered++;
      window.__pmWarmMetrics.clickToRenderMs.push(((window.performance && performance.now) ? performance.now() : Date.now()) - _clickStarted);
      if (window.__pmWarmMetrics.clickToRenderMs.length > 50) window.__pmWarmMetrics.clickToRenderMs.shift();

      if (data.error) {
        if (window.brErrorState) {
          window.brErrorState(modalBody, data.error, function () {
            _pmShowDetailsLoading();
            _pmLoadDetails();
          });
        } else {
          modalBody.innerHTML = `
            <div class="player-modal-loading">
              <div style="color: var(--loss); font-weight: 500;">Error loading player data</div>
              <div style="font-size: 13px;">${data.error}</div>
            </div>
          `;
        }
        return;
      }

      // Check if data has expected structure
      if (!data.name) {
        modalBody.innerHTML = `
          <div class="player-modal-loading">
            <div style="color: #f59e0b; font-weight: 500;">Player data incomplete</div>
            <div style="font-size: 13px;">Player ID: ${playerId}</div>
          </div>
        `;
        return;
      }

      // Determine badges using playerIndicators (same source as all other badge displays)
      let badges = '';
      const yearsExp = data.stats?.years_exp;
      const pid = String(data.player_id || playerId);

      // Check if player has no game logs (indicating a rookie without NFL stats).
      // Game logs themselves are lazy-loaded by the Stats tab; player-details now
      // ships a cheap has_game_logs boolean instead of the full per-week payload.
      const hasGameLogs = (typeof data.has_game_logs === 'boolean')
        ? data.has_game_logs
        : (data.game_logs_by_year && Object.keys(data.game_logs_by_year).length > 0);
      const isRookieWithoutGameLogs = !hasGameLogs && data.prospect_data && data.prospect_data.prospect_score != null;

      if (isElite(pid)) {
        badges += '<span class="player-badge player-badge-elite"><i class="fa-solid fa-star-solid" aria-hidden="true"></i> ELITE</span>';
      }
      // Rookie (drafted / year-0) gets the ROOKIE mark; a pre-draft prospect
      // gets the PROSPECT seedling instead.
      if ((yearsExp != null && yearsExp === 0) || isRookieWithoutGameLogs) {
        badges += '<span class="player-badge player-badge-rookie"><i class="fa-solid fa-registered-solid" aria-hidden="true"></i> ROOKIE</span>';
      } else if (isProspect(pid)) {
        badges += '<span class="player-badge player-badge-prospect"><i class="fa-solid fa-seedling" aria-hidden="true"></i> PROSPECT</span>';
      }
      // A card rendered by the Breakout Engine is authoritative even if the
      // player-specific membership request is stale or resolves differently.
      const boardEligible = !!contextBreakoutCandidate || (breakoutData && breakoutData.board_eligible === true);
      const resolvedBreakoutData = contextBreakoutCandidate
        ? { ...(breakoutData || {}), ...contextBreakoutCandidate, available: true, board_eligible: true }
        : breakoutData;
      if (boardEligible) {
        badges += '<span class="player-badge player-badge-breakout"><i class="fa-solid fa-fire" aria-hidden="true"></i> BREAKOUT</span>';
      }
      // Injury designation (from the full Sleeper feed). Severity by color.
      if (data.injury && data.injury.status) {
        const _u = String(data.injury.status).toUpperCase();
        let _icls = 'player-badge-inj-q';
        if (['IR', 'OUT', 'PUP', 'SUSP', 'NFI'].includes(_u)) _icls = 'player-badge-inj-out';
        else if (['DOUBTFUL', 'D'].includes(_u)) _icls = 'player-badge-inj-d';
        const _tip = [data.injury.body_part, data.injury.notes].filter(Boolean).join(' · ') || _u;
        const _lbl = _u.length > 14 ? _u.slice(0, 14) : _u;
        badges += `<span class="player-badge ${_icls}" title="${String(_tip).replace(/"/g, '&quot;')}"><i class="fa-solid fa-triangle-exclamation" aria-hidden="true"></i> ${_lbl}</span>`;
        const plan = data.injury.return_plan;
        // A "Monitor" verdict is implied by a QUESTIONABLE/DOUBTFUL tag, so
        // rendering both pills is redundant. Other verdicts (Hold, Move to
        // IR, Drop candidate, ...) still show: they give roster guidance the
        // status pill does not.
        const _planRedundant = plan && plan.verdict === 'Monitor'
          && ['QUESTIONABLE', 'Q', 'DOUBTFUL', 'D'].includes(_u);
        if (plan && plan.verdict && !_planRedundant) {
          const wk = plan.weeks_label || '';
          const src = plan.source === 'espn' ? 'ESPN approx' : 'approx';
          const tip = String(plan.reason || 'Approximate return guidance, not medical advice.')
            .replace(/"/g, '&quot;');
          badges += `<span class="player-badge player-badge-inj-q" title="${tip}"><i class="fa-solid fa-clock-rotate-left" aria-hidden="true"></i> ${escapeHtml(plan.verdict)}${wk ? ' · ' + escapeHtml(wk) : ''} <span style="opacity:.7;font-weight:500;">(${escapeHtml(src)})</span></span>`;
        }
      }

      // Name with inline badges
      const nameEl = document.querySelector('.player-modal-name');
      if (!nameEl) return;
      nameEl.style.cssText = 'display:flex;align-items:center;gap:8px;flex-wrap:wrap;';
      nameEl.innerHTML = `<span>${escapeHtml(playerName || data.name || 'Unknown Player')}</span>${badges}`;

      // Meta with dots separator
      const metaParts = [];
      if (data.position && data.pos_rank) metaParts.push(`<span style="font-weight:600;color:var(--text);">${data.position}${data.pos_rank}</span>`);
      if (data.team) metaParts.push(`<span>${data.team}</span>`);
      const ageNum = parseFloat(data.age);
      if (!isNaN(ageNum)) metaParts.push(`<span>${ageNum.toFixed(1)} yrs</span>`);
      
      const metaEl = document.getElementById('playerModalMeta');
      let metaHTML = `<div style="display:flex;align-items:center;flex-wrap:wrap;gap:0;">${metaParts.join('<span style="opacity:.35;margin:0 3px;">·</span>')}</div>`;
      if (data.fantasy_team) {
        const _ownerStr = data.fantasy_team_owner ? ` · <span style="opacity:.65;">@${escapeHtml(data.fantasy_team_owner)}</span>` : '';
        // The ownership line opens the fantasy team modal when a roster id is
        // known. Reuses the delegated .team-clickable handler in app.js.
        const _rid = (data.fantasy_roster_id != null) ? String(data.fantasy_roster_id) : '';
        const _teamHTML = _rid
          ? `<span class="team-clickable" role="button" tabindex="0" data-roster-id="${escapeHtml(_rid)}" data-team-name="${escapeHtml(data.fantasy_team)}" style="cursor:pointer;text-decoration:underline;text-underline-offset:2px;">${escapeHtml(data.fantasy_team)}</span>`
          : escapeHtml(data.fantasy_team);
        metaHTML += `<div style="font-size:11px;font-weight:600;color:var(--accent);margin-top:3px;opacity:.9;">${_teamHTML}${_ownerStr}</div>`;
      }
      metaEl.innerHTML = metaHTML;
      // If the role payload landed before this header render, the
      // Job joins the meta line now; otherwise it fills in on arrival.
      _pmRolePaintHeaderJob();

      // Watchlist note beneath the ownership line. When the player is watched it
      // is editable: _pmWlNoteHtml renders the saved note with an Edit button
      // (or an "Add note" button when empty), and _pmWlNoteEdit swaps it for
      // an inline editor that saves through the /note endpoint.
      try {
        if (typeof _getWatchlist === 'function' && typeof _pmWlNoteHtml === 'function') {
          const _watched = _getWatchlist().some(function (p) { return String(p.player_id) === String(playerId); });
          if (_watched) metaEl.insertAdjacentHTML('beforeend', _pmWlNoteHtml(playerId));
        }
      } catch (e) { /* watchlist store optional */ }

      // Update headshot. Defenses never render an NFL/ESPN logo: the
      // identity slot shows the site's two-tone brTeamBadge instead. A
      // kicker with no ESPN headshot falls back to his team's badge too.
      const headshotEl = document.getElementById('playerModalHeadshot');
      const _posU = String(data.position || '').toUpperCase();
      const _isDefId = _posU === 'DEF' || _posU === 'DST';
      const _isKickId = _posU === 'K' || _posU === 'PK';
      if ((_isDefId || (_isKickId && !data.espnHeadshot)) && data.team
          && typeof window.brTeamBadge === 'function') {
        const _badge = document.createElement('span');
        _badge.className = 'pm-def-badge';
        _badge.innerHTML = window.brTeamBadge(data.team, 'lg');
        if (headshotEl) headshotEl.replaceWith(_badge);
      } else if (headshotEl && data.espnHeadshot) {
        headshotEl.dataset.raw = data.espnHeadshot;
        headshotEl.onerror = function () {
          if (this.dataset.raw && this.src !== this.dataset.raw) { this.src = this.dataset.raw; }
          else { this.style.visibility = 'hidden'; }
        };
        headshotEl.src = _hiResHeadshot(data.espnHeadshot, 360);
      }

      // Extract player position
      const pos = data.position;

      // ── Hero row ─────────────────────────────────────────────────────────
      const val1qb = data.stats?.value || 0;
      const valsf  = data.stats?.sf_value || 0;
      const posRankLabel = data.stats?.pos_rank_label || (data.stats?.pos_rank ? `${pos}${data.stats.pos_rank}` : '');
      const expLabel = data.stats?.years_exp === 0 ? 'Rookie'
        : data.stats?.years_exp != null ? `${data.stats.years_exp} yr${data.stats.years_exp !== 1 ? 's' : ''}`
        : '-';

      // Dynasty vs Redraft values for the hero toggle. Default from the league
      // format (ESPN / settings.type 0|1 → redraft); on non-league pages, follow
      // the trade-calc / rankings scoring control when present.
      // Position multipliers MUST match SCORING_MULTS in utils/trade_value.py /
      // static/app.js trade calc.
      const PM_SCORING_MULTS = {
        ppr:  { QB: 1.00, RB: 1.00, WR: 1.00, TE: 1.00 },
        half: { QB: 1.00, RB: 1.06, WR: 0.97, TE: 0.94 },
        std:  { QB: 1.00, RB: 1.13, WR: 0.93, TE: 0.87 },
      };
      const _heroDyn = {
        v1: Number(val1qb) || 0,
        vs: Number(valsf) || 0,
        p1: data.stats?.pos_rank,
        o1: data.stats?.value_ovr_rank,
        ps: data.stats?.sf_pos_rank,
        os: data.stats?.sf_value_ovr_rank,
      };
      const _heroRd = {
        v1: Number(data.stats?.redraft_value_1qb) || 0,
        vs: Number(data.stats?.redraft_value_sf) || 0,
        p1: data.stats?.redraft_pos_rank,
        o1: data.stats?.redraft_value_ovr_rank,
        ps: data.stats?.redraft_sf_pos_rank,
        os: data.stats?.redraft_sf_value_ovr_rank,
      };
      const _fmtRanks = data.scoring_format_ranks || {};
      let pmScoringType = (data.default_scoring_type === 'redraft') ? 'redraft' : 'dynasty';
      let pmScoringFormat = (['ppr', 'half', 'std'].includes(data.default_scoring_format)
        ? data.default_scoring_format : 'ppr');
      if (!leagueId) {
        const _pageType = document.querySelector('#scoringTypeSelect')?.value
          || (typeof prScoringType !== 'undefined' ? prScoringType : null);
        if (_pageType === 'redraft' || _pageType === 'dynasty') {
          pmScoringType = _pageType;
        }
        const _pageFmt = document.querySelector('#scoringFormatSelect')?.value
          || (typeof getScoringFormat === 'function' ? getScoringFormat() : null);
        if (_pageFmt === 'ppr' || _pageFmt === 'half' || _pageFmt === 'std') {
          pmScoringFormat = _pageFmt;
        }
      }
      // Mirror of the toggle state for the (module-level) chart renderer,
      // which reads the active format off the data object at render time.
      data.pmScoringType = pmScoringType;
      const _heroFmt = (v) => (v > 0 ? v : '-');
      const _heroSub = (posR, ovrR) => (posR ? `POS ${posR} · OVR ${ovrR ?? '–'}` : '-');
      const _heroActive = () => {
        const base = pmScoringType === 'redraft' ? _heroRd : _heroDyn;
        const mults = PM_SCORING_MULTS[pmScoringFormat] || PM_SCORING_MULTS.ppr;
        const mult = mults[(pos || '').toUpperCase()] ?? 1;
        const scale = (v) => {
          const n = Number(v) || 0;
          if (n <= 0) return 0;
          return Math.floor(n * mult * 10 + 0.5) / 10;
        };
        let p1 = base.p1, o1 = base.o1, ps = base.ps, os = base.os;
        if (pmScoringFormat !== 'ppr') {
          const fr = _fmtRanks[pmScoringFormat] || {};
          if (pmScoringType === 'redraft') {
            p1 = fr.redraft_pos_rank;
            o1 = fr.redraft_value_ovr_rank;
            ps = fr.redraft_sf_pos_rank;
            os = fr.redraft_sf_value_ovr_rank;
          } else {
            p1 = fr.pos_rank;
            o1 = fr.value_ovr_rank;
            ps = fr.sf_pos_rank;
            os = fr.sf_value_ovr_rank;
          }
        }
        return { v1: scale(base.v1), vs: scale(base.vs), p1, o1, ps, os };
      };

      const thirdValueCard = data.stats?.pos_rank
        ? `<div class="pm-hero-stat">
            <div class="pm-hero-label">Dynasty</div>
            <div class="pm-hero-val">${posRankLabel || data.stats.pos_rank}</div>
          </div>`
        : `<div class="pm-hero-stat">
            <div class="pm-hero-label">Experience</div>
            <div class="pm-hero-val" id="pmExpLabel">${expLabel}</div>
          </div>`;

      const ppgVal       = data.stats?.ppg;
      const ppgRank      = data.stats?.ppg_rank;
      const ppgOvrRank   = data.stats?.ppg_ovr_rank;
      const ppgSeason    = data.stats?.ppg_season;
      const totalPts     = data.stats?.total_pts;
      const totalPtsRank = data.stats?.total_pts_rank;
      const totalPtsOvrRank = data.stats?.total_pts_ovr_rank;
      const seasonLabel  = ` · ${ppgSeason || season}`;
      // Games played rides beside the value (.pm-hero-games), not in the
      // sub: a games-prefixed sub ("11G · POS 48 · OVR 138") overflowed
      // its phone cell and ellipsized the OVR rank. Subs are ranks-only,
      // the same shape as the value cards' subs.
      const gamesTag = data.stats?.ppg_games != null ? `${data.stats.ppg_games}G` : '';
      // Scoring cards are permanent: absence of an appearance/data is not zero,
      // and we never silently replace the selected season with last season.
      const ppgCard = `<div class="pm-hero-stat">
            <div class="pm-hero-label">PPG${seasonLabel}</div>
            <div class="pm-hero-val"><span id="pmHeroPpgVal">${ppgVal != null ? Number(ppgVal).toFixed(1) : 'N/A'}</span><span class="pm-hero-games" id="pmHeroPpgGames">${gamesTag}</span></div>
            <div class="pm-hero-sub" id="pmHeroPpgSub">${ppgRank ? `POS ${ppgRank} · OVR ${ppgOvrRank ?? '–'}` : 'rank N/A'}</div>
          </div>`;
      const totalCard = `<div class="pm-hero-stat">
            <div class="pm-hero-label">Total${seasonLabel}</div>
            <div class="pm-hero-val"><span id="pmHeroTotalVal">${totalPts != null ? fmtPts(totalPts) : 'N/A'}</span><span class="pm-hero-games" id="pmHeroTotalGames">${gamesTag}</span></div>
            <div class="pm-hero-sub" id="pmHeroTotalSub">${totalPtsRank ? `POS ${totalPtsRank} · OVR ${totalPtsOvrRank ?? '–'}` : 'rank N/A'}</div>
          </div>`;

      // ── Prospect Profile tab ─────────────────────────────────────────────────
      const pd = data.prospect_data;
      const hasProspectData = pd && pd.prospect_score != null;
      // Builder form so the deferred payload can rebuild the panel in
      // place when prospect data arrives after first paint.
      const _buildProspectColHTML = function(pd) {
      let pdColHTML = '';
      if (pd && pd.prospect_score != null) {
        const pdConf  = parseFloat(pd.confidence_score || 0);

        // Profile facts: the old standalone Draft row and Measurables tile
        // row fold into the Profile card (mock layout). Every row hides
        // when its field is absent.
        const pdAdp1qb = pd.avg_pick != null ? parseFloat(pd.avg_pick).toFixed(1) : null;
        const pdAdpSf  = pd.sf_avg_pick != null ? parseFloat(pd.sf_avg_pick).toFixed(1) : null;
        const pdDraftCap = pd.draft_capital_label || (pd.projected_pick ? `Pick #${pd.projected_pick}` : null);
        const pdSizeStr = (pd.height_inches || pd.weight_lbs)
          ? [pd.height_inches ? `${Math.floor(pd.height_inches / 12)}-${pd.height_inches % 12}` : null,
             pd.weight_lbs ? `${pd.weight_lbs} lb` : null].filter(Boolean).join(' · ')
          : null;
        const pdFortyStr = pd.forty_yard ? `${pd.forty_yard}s` : null;
        const pdRasStr   = pd.ras_score  ? parseFloat(pd.ras_score).toFixed(1) : null;
        const pdAdpStr   = (pdAdp1qb || pdAdpSf)
          ? [pdAdp1qb ? `1QB ${pdAdp1qb}` : null, pdAdpSf ? `SF ${pdAdpSf}` : null].filter(Boolean).join(' · ')
          : null;
        const _pdKv = (k, v) => v
          ? `<div class="pm-rk-kv"><span>${k}</span><b>${_pmEsc(String(v))}</b></div>` : '';
        const pdProfileRows =
          _pdKv('School', pd.school) +
          _pdKv('Size', pdSizeStr) +
          _pdKv('40 dash', pdFortyStr) +
          _pdKv('RAS', pdRasStr) +
          _pdKv('NFL team', data.team) +
          _pdKv('Draft capital', pdDraftCap) +
          _pdKv('Mock ADP', pdAdpStr);
        const pdProfileCard = pdProfileRows
          ? `<div class="pm-rk-card"><div class="pm-rk-card-h">Profile</div>${pdProfileRows}</div>`
          : '';

        // Component scores
        const pdComponents = [
          {label:'Production',  val: pd.production_score,              color:'#10b981'},
          {label:'Efficiency',  val: pd.efficiency_score,              color:'#3b82f6'},
          {label:'Age',         val: pd.age_score,                     color:'#8b5cf6'},
          {label:'Breakout',    val: pd.breakout_profile_score,        color:'#f59e0b'},
          {label:'Athleticism', val: pd.athleticism_score,             color:'#ef4444'},
          {label:'Competition', val: pd.competition_score,             color:'#06b6d4'},
          {label:'Draft Cap.',  val: pd.projected_draft_capital_score, color:'#f97316'},
        ];
        const pdCompsHtml = pdComponents.map(c => {
          const v = parseFloat(c.val || 0);
          return `<div style="display:flex;align-items:center;gap:10px;margin-bottom:9px;">
            <div style="width:88px;flex-shrink:0;font-size:13px;color:var(--text);">${c.label}</div>
            <div style="flex:1;height:6px;background:var(--border);border-radius:3px;overflow:hidden;">
              <div style="height:100%;width:${Math.round(v)}%;background:${c.color};border-radius:3px;transition:width .3s;"></div>
            </div>
            <div style="width:28px;text-align:right;font-size:13px;font-weight:700;color:${c.color};">${v.toFixed(0)}</div>
          </div>`;
        }).join('');

        // Scouting notes (strip leading bullet chars stored in key_reasons)
        const pdReasons = (pd.key_reasons || '').split('\n')
          .map(l => l.replace(/^[•·\-\*]\s*/, '').trim())
          .filter(l => l);
        const pdScoutingHtml = pdReasons.length ? `
          <div class="pm-rk-card pm-rk-scout">
            <div class="pm-rk-card-h">Scouting notes</div>
            <ul style="margin:0;padding:0;list-style:none;">
              ${pdReasons.map(r => `<li style="font-size:13px;color:var(--text-muted);padding:3px 0 3px 14px;position:relative;line-height:1.5;"><span style="position:absolute;left:0;color:var(--accent);">·</span>${r}</li>`).join('')}
            </ul>
          </div>` : '';

        // Hero: four equal cards (mock layout). Each card hides when its
        // value is absent; there is no standalone Tier card.
        const pdScore      = parseFloat(pd.prospect_score || 0);
        const pdPosRankStr = pd.position_rank ? `${pos}${pd.position_rank}` : '';
        const pdClassYr    = pd.draft_class_year ? String(pd.draft_class_year) : '';
        const _pdHeroCard = (label, value, subs) => {
          if (value == null || value === '') return '';
          const subHtml = (subs || []).filter(Boolean)
            .map(s => `<div class="pm-rk-hero-s">${_pmEsc(String(s))}</div>`).join('');
          return `<div class="pm-rk-hero-card"><div class="pm-rk-hero-k">${label}</div><div class="pm-rk-hero-v">${_pmEsc(String(value))}</div>${subHtml}</div>`;
        };
        const _pdValStr = (raw) => (raw != null && raw !== '' && !isNaN(parseFloat(raw)))
          ? String(Math.round(parseFloat(raw))) : '';
        const pdHeroSection = `<div class="pm-rk-hero">`
          + _pdHeroCard('Prospect score', pdScore.toFixed(1), [pd.tier_label || ''])
          + _pdHeroCard('Class rank', pdPosRankStr,
              [pdClassYr ? `${pdClassYr} class` : '',
               pd.overall_rank ? `#${pd.overall_rank} overall` : ''])
          + _pdHeroCard('Rookie value · 1QB', _pdValStr(pd.rookie_value),
              [pdClassYr ? `At the ${pdClassYr} draft` : ''])
          + _pdHeroCard('Rookie value · SF', _pdValStr(pd.rookie_sf_value),
              [pdClassYr ? `At the ${pdClassYr} draft` : ''])
          + `</div>`;

        // Component radar: one axis per component that actually has a value,
        // scaled by the same 0-100 score the bars below use. Needs 3+ axes.
        const pdRadarComps = pdComponents.filter(c => c.val != null && c.val !== '' && !isNaN(parseFloat(c.val)));
        let pdRadarHtml = '';
        if (pdRadarComps.length >= 3) {
          const cx = 120, cy = 88, R = 54, n = pdRadarComps.length;
          const pt = (i, frac) => {
            const ang = (-90 + i * 360 / n) * Math.PI / 180;
            return [cx + R * frac * Math.cos(ang), cy + R * frac * Math.sin(ang)];
          };
          const ring = (frac) => pdRadarComps.map((c, i) => pt(i, frac).map(v => v.toFixed(1)).join(',')).join(' ');
          const polyPts = pdRadarComps.map((c, i) => pt(i, Math.max(0, Math.min(100, parseFloat(c.val))) / 100).map(v => v.toFixed(1)).join(',')).join(' ');
          const axes = pdRadarComps.map((c, i) => {
            const [x, y] = pt(i, 1);
            return `<line x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" stroke="var(--border)"/>`;
          }).join('');
          const dots = pdRadarComps.map((c, i) => {
            const [x, y] = pt(i, Math.max(0, Math.min(100, parseFloat(c.val))) / 100);
            return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.4" fill="${c.color}"/>`;
          }).join('');
          const labels = pdRadarComps.map((c, i) => {
            const ang = (-90 + i * 360 / n) * Math.PI / 180;
            const dx = Math.cos(ang), dy = Math.sin(ang);
            const x = cx + (R + 14) * dx, y = cy + (R + 14) * dy;
            const anchor = dx > 0.3 ? 'start' : dx < -0.3 ? 'end' : 'middle';
            return `<text x="${x.toFixed(1)}" y="${(y + 3).toFixed(1)}" font-size="9.5" fill="${c.color}" font-weight="700" text-anchor="${anchor}">${c.label}</text>`;
          }).join('');
          pdRadarHtml = `<div style="text-align:center;padding:2px 0 6px;"><svg width="240" height="176" viewBox="0 0 240 176" role="img" aria-label="Component score radar">`
            + [0.25, 0.5, 0.75, 1].map(f => `<polygon points="${ring(f)}" fill="none" stroke="var(--border)" stroke-width="1"/>`).join('')
            + axes
            + `<polygon points="${polyPts}" fill="rgba(59,130,246,.16)" stroke="#3b82f6" stroke-width="1.6"/>`
            + dots + labels + `</svg></div>`;
        }

        pdColHTML = `
          ${pdHeroSection}
          <div class="pm-rk-cols">
            <div class="pm-rk-card">
              <div class="pm-rk-card-h">Score components</div>
              ${pdRadarHtml}
              ${pdCompsHtml}
              <div class="pm-rk-conf">Data completeness: ${pdConf.toFixed(0)}</div>
            </div>
            <div class="pm-rk-stack">
              ${pdProfileCard}
              <div id="pmRookieReturns" data-pid="${playerId}"></div>
              <div class="pm-rk-card" id="pmProspectComparables">
                <div class="pm-rk-card-h">Comparables</div>
                <div id="pmComparablesBody" style="font-size:13px;color:var(--text-muted);">
                  <div style="display:flex;align-items:center;gap:8px;"><div class="loading-spinner" style="width:12px;height:12px;flex-shrink:0;"></div>Loading…</div>
                </div>
              </div>
            </div>
          </div>
          ${pdScoutingHtml}
        `;
      }

      return pdColHTML;
      };
      let pdColHTML = _buildProspectColHTML(pd);

      // ── Advanced Metrics / Prospect Profile + Value History flags ──
      const supportedMetricsPosition =
        ['QB', 'RB', 'WR', 'TE'].includes(String(pos || '').toUpperCase());
      // Eligibility at first paint is UNKNOWN, not "no": the core payload
      // deliberately carries neutral false flags (see the player-details
      // build) and the real answer rides the deferred payload, whose cold
      // build runs 20-30s. Gating the tab on that left Advanced muted and
      // unclickable for the whole wait on every player. A supported
      // position therefore starts enabled: the tab's own fetch answers
      // definitively on click (a 404 renders the honest empty state), and
      // the deferred patch below disables the tab only when it lands with
      // a definite "no" before the panel is ever opened.
      let hasMetrics = supportedMetricsPosition;
      // The block exists when EITHER format has points; the chart then
      // renders the active format's series (or its thin-state note).
      let hasChart   = (data.value_history && data.value_history.length > 0)
        || (data.value_history_redraft && data.value_history_redraft.length > 0);

      const vtTrendBadge = '';

      // ── Build Overview panel HTML ─────────────────────────────────────────
      const valPosRank   = data.stats?.pos_rank;
      const valPosLabel  = data.stats?.pos_rank_label;
      const valOvrRank   = data.stats?.value_ovr_rank;
      const sfPosRank    = data.stats?.sf_pos_rank;
      const sfPosLabel   = data.stats?.sf_pos_rank_label;
      const sfOvrRank    = data.stats?.sf_value_ovr_rank;

      // TE-premium pill: shown beside the value titles when THIS league applies
      // a TE premium and the player is a tight end. Half premium → "TE+",
      // full (1pt) premium → "TE++". Mirrors the value scaling done server-side.
      const _tep = (pos === 'TE') ? (Number(data.te_premium) || 0) : 0;
      const tepPill = _tep >= 0.75
        ? '<span class="pm-tep-pill" title="Full TE premium (+20%)">TE++</span>'
        : _tep >= 0.25
        ? '<span class="pm-tep-pill" title="TE premium (+10%)">TE+</span>'
        : '';

      // Sleeper ADP (same feed as the rankings page): dynasty + redraft, 1QB + SF,
      // grouped into two format cards. The value matching the viewer's league
      // type is highlighted.
      const _adp = data.stats?.adp;
      const _adpIsSf = brLeagueType() === 'sf';
      const _adpV = v => (v != null ? v : '<span class="pm-adp-na">–</span>');
      // Multi-source ADP (Sleeper / BR Fantasy / ESPN / Yahoo / MFL / Consensus).
      // The Sleeper source arrives inline; the market sources are lazy-loaded from
      // /api/player-adp and merged in after the modal opens (ESPN/Yahoo/MFL are
      // redraft-only globals, so they only fill the Redraft card). Falls back to
      // the old flat single-source shape for backward compatibility.
      let _adpSources = (_adp && Array.isArray(_adp.sources)) ? _adp.sources.slice()
        : (_adp ? [{ label: 'Sleeper', vals: _adp }] : []);
      // Highlight the value matching the viewer's league type.
      const _c1 = _adpIsSf ? '' : ' pm-adp-cur';
      const _cS = _adpIsSf ? ' pm-adp-cur' : '';
      // Market-range ADP: one card per format (Dynasty / Redraft); inside, the
      // 1QB and SF ranges sit side by side. Each source is a colored dot on a
      // shared draft-pick scale, with a spread band and a consensus marker, so
      // the market reads at a glance. A source with no value for the format is
      // hidden entirely -- no dot, no legend entry.
      const _adpColors = {
        'Sleeper': 'var(--adp-c-sleeper)', 'BR Fantasy': 'var(--adp-c-brf)',
        'BR Fantasy Live (14d)': 'var(--adp-c-brf-live)',
        'ESPN': 'var(--adp-c-espn)', 'Yahoo': 'var(--adp-c-yahoo)', 'MFL': 'var(--adp-c-mfl)',
      };
      const _adpEsc = s => String(s).replace(/[&<>"]/g,
        c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
      const _adpNum = v => (Math.round(v * 10) / 10).toFixed(1);
      // One range track for a (format, axis): dots + spread band + consensus mark
      // on an auto-scaled pick axis. Cons is the mean of the plotted dots
      // (BR Fantasy's 1..N rank included), so it sits among them -- e.g.
      // (2.0 + 4.3) / 2 → 3.2. A minimum span keeps a tight cluster looking
      // tight instead of stretching two near-equal picks across the whole track.
      const _adpRangeTrack = (pts, cons) => {
        const all = pts.map(p => p.v).concat(cons != null ? [cons] : []);
        if (!all.length) {
          return '<div class="pm-adp-scale pm-adp-scale-empty"><span class="pm-adp-na">–</span></div>'
               + '<div class="pm-adp-ends"></div>';
        }
        const lo = Math.min(...all), hi = Math.max(...all);
        const base = cons != null ? cons : lo;
        const span = Math.max(hi - lo, Math.max(2, base * 0.25));
        const mid = (lo + hi) / 2, pad = span * 0.12;
        const sLo = mid - span / 2 - pad, sHi = mid + span / 2 + pad;
        const pos = v => Math.max(0, Math.min(100, (v - sLo) / (sHi - sLo) * 100));
        const dots = pts.map(p => {
          const tip = `${_adpEsc(p.label)} ADP: ${_adpNum(p.v)}`;
          return `<span class="pm-adp-dot" style="left:${pos(p.v).toFixed(1)}%;background:${p.color}" tabindex="0" role="img" aria-label="${tip}" data-tooltip="${tip}"></span>`;
        }).join('');
        const cmk = cons != null
          ? `<span class="pm-adp-cmk" style="left:${pos(cons).toFixed(1)}%"></span>` : '';
        return `
          <div class="pm-adp-scale">
            <span class="pm-adp-line"></span>
            <span class="pm-adp-band" style="left:${pos(lo).toFixed(1)}%;right:${(100 - pos(hi)).toFixed(1)}%"></span>
            ${cmk}${dots}
          </div>
          <div class="pm-adp-ends"><span>${_adpNum(lo)}</span><span>${_adpNum(hi)}</span></div>`;
      };
      const _adpRangeBlock = (fmtKey, axisKey, axisLabel, isCur, sources) => {
        const k = fmtKey + '_' + axisKey;
        const pts = sources
          .filter(s => s.vals[k] != null)
          .map(s => ({ label: s.label, color: _adpColors[s.label] || 'var(--text-muted)', v: Number(s.vals[k]) }));
        // Mean of the dots on this axis (including BR Fantasy's ordinal rank).
        const cons = pts.length ? pts.reduce((sum, p) => sum + p.v, 0) / pts.length : null;
        return `
          <div class="pm-adp-range${isCur ? ' pm-adp-range-cur' : ''}">
            <div class="pm-adp-range-hd">
              <span class="pm-adp-range-ax">${axisLabel}</span>
              <span class="pm-adp-range-cons"${cons != null ? ' title="Average of the source values shown on this axis"' : ''}>${cons != null ? 'Cons <b>' + _adpNum(cons) + '</b>' : ''}</span>
            </div>
            ${_adpRangeTrack(pts, cons)}
          </div>`;
      };
      // One card per format, its 1QB + SF ranges side by side, and a legend of
      // just the sources that actually have data for that format.
      const _adpFmtCard = (sources, fmtKey, fmtLabel) => {
        const present = sources.filter(s =>
          s.vals[fmtKey + '_1qb'] != null || s.vals[fmtKey + '_sf'] != null);
        if (!present.length) return '';
        const legend = present.map(s =>
          `<span class="pm-adp-lg"><i class="pm-adp-dot-sm" style="background:${_adpColors[s.label] || 'var(--text-muted)'}"></i>${_adpEsc(s.label)}</span>`).join('');
        return `
          <div class="pm-adp-card" data-adp-fmt="${fmtKey}">
            <div class="pm-adp-card-h">${fmtLabel}</div>
            <div class="pm-adp-ranges">
              ${_adpRangeBlock(fmtKey, '1qb', '1QB', !_adpIsSf, present)}
              ${_adpRangeBlock(fmtKey, 'sf', 'SF', _adpIsSf, present)}
            </div>
            <div class="pm-adp-legend">${legend}</div>
          </div>`;
      };
      // Inner grid for the ADP block. Backend Consensus is a raw-ADP mean and
      // is dropped -- Cons on the range is the mean of the remaining dots
      // (BR Fantasy already ranked 1..N), so the marker sits among them.
      const _adpGridHTML = (sources) => {
        const srcs = sources.filter(s => s.label !== 'Consensus');
        const dyn = _adpFmtCard(srcs, 'dynasty', 'Dynasty');
        const rdr = _adpFmtCard(srcs, 'redraft', 'Redraft');
        if (!dyn && !rdr) return '';
        if (!dyn || !rdr) return dyn + rdr;   // one format only → no tabs needed
        // Both formats present: a Dynasty/Redraft segmented control so mobile
        // shows one card at a time (see .pm-adp-tabbed). Opens on the format the
        // modal is already set to; wider screens ignore the tabs and show both.
        const active = pmScoringType === 'redraft' ? 'redraft' : 'dynasty';
        const _tab = (key, label) =>
          `<button type="button" class="pm-adp-tab${key === active ? ' active' : ''}" data-adp-fmt="${key}" role="tab" aria-selected="${key === active}">${label}</button>`;
        return `<div class="pm-adp-tabs" role="tablist" aria-label="ADP format">${_tab('dynasty', 'Dynasty')}${_tab('redraft', 'Redraft')}</div>${dyn}${rdr}`;
      };
      // Wire the ADP format tabs after the grid renders: clicking a tab shows its
      // card and hides the other (mobile); on wide screens CSS shows both and
      // hides the tabs, so this state is simply ignored there.
      const _wireAdpTabs = (root) => {
        const tabs = Array.from(root.querySelectorAll('.pm-adp-tab'));
        if (!tabs.length) return;
        const cards = Array.from(root.querySelectorAll('.pm-adp-card[data-adp-fmt]'));
        const show = (fmt) => {
          cards.forEach(c => { c.hidden = c.getAttribute('data-adp-fmt') !== fmt; });
          tabs.forEach(b => {
            const on = b.getAttribute('data-adp-fmt') === fmt;
            b.classList.toggle('active', on);
            b.setAttribute('aria-selected', on ? 'true' : 'false');
          });
        };
        tabs.forEach(b => b.addEventListener('click', () => show(b.getAttribute('data-adp-fmt'))));
        show(pmScoringType === 'redraft' ? 'redraft' : 'dynasty');
      };
      // Skeleton shown while the market sources load, so all sources appear
      // together rather than Sleeper first.
      const _adpSkelCard = (fmtLabel) => `
        <div class="pm-adp-card">
          <div class="pm-adp-card-h">${fmtLabel}</div>
          <div class="pm-adp-ranges">
            ${[0, 1].map(() => `
              <div class="pm-adp-range">
                <div class="pm-adp-range-hd">
                  <span class="skeleton skeleton-line" style="width:26px;height:9px;"></span>
                  <span class="skeleton skeleton-line" style="width:42px;height:9px;"></span>
                </div>
                <div class="pm-adp-scale"><span class="skeleton skeleton-line" style="width:100%;height:6px;margin-top:8px;"></span></div>
                <div class="pm-adp-ends"></div>
              </div>`).join('')}
          </div>
        </div>`;
      const _adpSkeletonGrid = () => _adpSkelCard('Dynasty') + _adpSkelCard('Redraft');
      // Render the block with a skeleton up front; the real grid replaces it once
      // the market fetch settles (or falls back to what we have on timeout/error).
      const adpRow = `
        <div class="pm-adp-block pm-ov-adp" id="pmAdpBlock" data-pid="${playerId}">
          <div class="pm-adp-head">ADP</div>
          <div class="pm-adp-grid" id="pmAdpGrid">${_adpSkeletonGrid()}</div>
        </div>`;

      // Playoff schedule card: rendered synchronously from the player-details
      // payload (data.playoff_sos). Stays out entirely when the payload has no
      // SOS rank or no per-week rows -- never a placeholder card.
      // Builder form so the deferred payload can insert the card in
      // place when the playoff SoS arrives after first paint.
      const _buildPlayoffCard = function(_ps) {
      const _psWeeks = (_ps && Array.isArray(_ps.weeks)) ? _ps.weeks.filter(w => w && w.week != null) : [];
      let playoffCard = '';
      if (_ps && _ps.rank != null && isFinite(Number(_ps.rank)) && _psWeeks.length) {
        const _psPos = String(data.position || '').toUpperCase();
        const _psFirst = _psWeeks[0], _psLast = _psWeeks[_psWeeks.length - 1];
        const _rkTier = (r) => (r != null && Number(r) <= 10) ? 'easy'
          : (r != null && Number(r) > 20) ? 'hard' : 'mid';
        const _psRows = _psWeeks.map(w => {
          const _loc = w.at ? 'at' : 'vs';
          const _left = `Week ${w.week}${w.opp ? ` <span class="pm-playoff-loc">· ${_loc} ${_pmEsc(w.opp)}</span>` : ''}`;
          const _rightBits = [];
          if (w.opp_rank != null) _rightBits.push(`<span class="pm-rk pm-rk-${_rkTier(w.opp_rank)}">#${w.opp_rank}</span>`);
          if (w.opp_fpts != null && isFinite(Number(w.opp_fpts))) _rightBits.push(Number(w.opp_fpts).toFixed(1) + ' pts allowed');
          return `<div class="pm-playoff-row"><div class="pm-playoff-line"><span class="pm-playoff-week">${_left}</span>${_rightBits.length ? `<span class="pm-playoff-allowed">${_rightBits.join(' · ')}</span>` : ''}</div></div>`;
        }).join('');
        playoffCard = `
        <div class="pm-playoff-card pm-ov-playoff">
          <div class="pm-playoff-head">
            <span class="pm-section-label">Playoff schedule · Weeks ${_psFirst.week}-${_psLast.week}</span>
            <span class="pm-playoff-note">${_pmTeamOrd(Number(_ps.rank))} easiest${_psPos ? ` for ${_psPos}s` : ''}</span>
          </div>
          <div class="pm-playoff-rows">${_psRows}</div>
        </div>`;
      }

      return playoffCard;
      };
      const playoffCard = _buildPlayoffCard(data.playoff_sos);

      const _h0 = _heroActive();
      const _heroCardCount = 2 + (ppgCard ? 1 : 0) + (totalCard ? 1 : 0);
      const heroGridStyle = `style="grid-template-columns:repeat(${_heroCardCount},1fr);"`;
      const scoringToggles = `
        <div class="pm-scoring-toggles">
          <div class="pm-trades-toggle pm-scoring-toggle" id="pmScoringTypeToggle" role="tablist" aria-label="Value format">
            <button type="button" class="pm-trades-toggle-btn${pmScoringType === 'dynasty' ? ' active' : ''}" data-scoring="dynasty" role="tab" aria-selected="${pmScoringType === 'dynasty'}">Dynasty</button>
            <button type="button" class="pm-trades-toggle-btn${pmScoringType === 'redraft' ? ' active' : ''}" data-scoring="redraft" role="tab" aria-selected="${pmScoringType === 'redraft'}">Redraft</button>
          </div>
          <div class="pm-trades-toggle pm-scoring-toggle" id="pmScoringFormatToggle" role="tablist" aria-label="Scoring format">
            <button type="button" class="pm-trades-toggle-btn${pmScoringFormat === 'ppr' ? ' active' : ''}" data-format="ppr" role="tab" aria-selected="${pmScoringFormat === 'ppr'}">PPR</button>
            <button type="button" class="pm-trades-toggle-btn${pmScoringFormat === 'half' ? ' active' : ''}" data-format="half" role="tab" aria-selected="${pmScoringFormat === 'half'}">Half</button>
            <button type="button" class="pm-trades-toggle-btn${pmScoringFormat === 'std' ? ' active' : ''}" data-format="std" role="tab" aria-selected="${pmScoringFormat === 'std'}">STD</button>
          </div>
        </div>`;
      // Value History block (main column, below Recent Form). The series
      // rides the chart's own history fetch, so at first paint its
      // arrival is pending, not absent: unless the core payload already
      // carries a chart, the block renders immediately with a loading
      // state, and the history settle path replaces it with the chart,
      // the honest empty note, or a retryable error (see
      // _pmVhLoadFailed below).
      const _vhPending = !hasChart;
      const _vhLoadingHTML = '<div class="loading-state-msg"><div class="loading-spinner" aria-hidden="true"></div><span>Loading value history…</span></div>';
      const _valueHistoryBlockHTML = function(force) { return (hasChart || _vhPending || force) ? `
          <div class="pm-ov-value">
          <hr class="pm-section-divider">
          <div class="pm-section-header"><span class="pm-section-label" id="pmValueHistoryLabel">${pmScoringType === 'redraft' ? 'Redraft Value History' : 'Dynasty Value History'}</span></div>
          <div class="pm-vh-summary" id="pmVhSummary" aria-live="polite"></div>
          <div class="player-modal-chart-container" id="playerValueChart" style="min-height:200px;"${hasChart ? '' : ' data-vh-pending="1"'}>${hasChart ? '' : _vhLoadingHTML}</div>
          </div>
        ` : ''; };
      const valueHistoryBlock = _valueHistoryBlockHTML();

      // Recent News block (right rail, bottom).
      const newsBlock = (data.position && data.position !== 'PICK') ? `
          <div class="pm-news-section pm-ov-news" id="pmNewsSection">
            <hr class="pm-section-divider">
            <div class="pm-section-header"><span class="pm-section-label">Recent News</span></div>
            <div id="pmNewsBody" style="padding:8px 0;font-size:13px;color:var(--text-muted);max-height:300px;overflow-y:auto;">
              <div class="loading-spinner" style="width:14px;height:14px;flex-shrink:0;"></div>Loading…
            </div>
          </div>
        ` : '';

      // Value Category row (Overview rail, first panel): a label/value
      // row in the shared pm-ov-kv grammar. The Category row's value is
      // the player's category from the monthly value_categories
      // snapshot (the player-details payload's value_category, the
      // same snapshot behind the By Category view), then the trait, a
      // separate descriptor from the daily profiles compute,
      // middot-joined. One category for both formats, so there is no
      // Superflex row. No category in the snapshot, no panel: the
      // modal never falls back to the old profile taxonomy. Each name
      // is a shared [data-tooltip] trigger (the modal's Recent Form /
      // ADP-dot grammar: tabindex + data-tooltip + aria-label)
      // carrying the static one-line definition of that label, so the
      // terms explain themselves on tap/hover/focus without rendering
      // anything new by default.
      const _VP_DEFS = {
        'Blue Chip': 'The best of the best at his position: so insulated that one down or injured season does not cost him his top tier.',
        'Centerpiece': 'A core piece you build around: near the top of his position every year, consistent and highly secure, one step below Blue Chip.',
        'On the Rise': 'Producing at a high level right now, with his value climbing with it: pedigree insulates the price, but he has not done it long enough to be a core piece yet.',
        'Next Wave': 'A young player showing flashes in real play, spike games and a rising role, without the breakout yet: priced to rise.',
        'Locked-In Starter': 'A secure starter: real production and a stable price, without the insulation of the core tiers.',
        'Final Window': 'An elite older producer in his last window: top production now, with age closing the runway.',
        'Fading Star': 'Was priced among the elite at his position; the price has fallen hard, and the production underneath it fell too.',
        'Fading Asset': 'A starter-level price in steady decline, with production sliding alongside it.',
        'Reliable Depth': 'Dependable depth: a stable, usable asset priced below the starter tiers.',
        'Next Man Up': 'The clear second option behind an elite starter at his position: one injury away from a featured role.',
        'Stash': 'A young player\'s price held up by draft pedigree and situation while he waits for a real role.',
        'Roster Fringe': 'The bottom of the rosterable pool: a low price that still holds a roster spot.',
        'Cliff Edge': 'Stacked risk under the price: age, declining play, a shrinking role, or repeated missed time.',
        'Backed Pop': 'A sharp price jump that production and role trends actually support.',
        'Hollow Pop': 'A sharp price jump with little production or role evidence underneath it.',
        'Injury Dip': 'The price fell during a documented injury absence while his healthy play held up.',
        'Uninsulated': 'A real price resting on thin team commitment: late draft capital and a part-time role.',
        'TD-Priced': 'The price pays for touchdown-heavy scoring that his underlying play does not support.',
        'Priced Behind': 'The price lags his expected production, and it has not caught up yet.',
        'Roster Trap': 'A flat mid-tier price that barely moves, so the roster spot earns nothing.',
        'Whipsaw': 'One of the most volatile prices at his position, swinging hard in both directions.'
      };
      // Category colors: one palette shared with the By Category view
      // on Player Rankings (same hex per category on both surfaces,
      // the final list Kaedon approved in the mock, identical to the
      // --cat-* tokens in dashboard.css). The panel takes its
      // category's color as a full fill. Legacy profile-taxonomy
      // names keep their band hexes as an interim fallback only;
      // the modal's color key is the category now.
      const _VP_COLORS = {
        'Blue Chip': '#0284c7', 'Centerpiece': '#2563eb',
        'On the Rise': '#059669', 'Next Wave': '#0891b2',
        'Locked-In Starter': '#122d4b', 'Final Window': '#d97706',
        'Fading Star': '#dc2626', 'Fading Asset': '#881337',
        'Reliable Depth': '#64748b', 'Next Man Up': '#7c3aed',
        'Stash': '#c026d3', 'Roster Fringe': '#9ca3af',
        'Cornerstone': '#0284c7', 'Prime Core': '#2563eb',
        'Core Priced': '#2563eb', 'Rising Mid': '#059669',
        'Win-Now Vet': '#d97706', 'Bridge': '#d97706',
        'Steady Piece': '#64748b', 'Roster Depth': '#64748b'
      };
      const _vpProfile = (function() {
        // Category first, trait second: the category is the only
        // primary the modal shows now, and without one there is no
        // panel at all (no fallback to the old profile primaries,
        // and a trait never renders under a Category label alone).
        const _cat = data.value_category || '';
        if (!_cat) return '';
        const _trait = data.value_trait || '';
        const _name = (n) => {
          const _def = _VP_DEFS[n];
          if (!_def) return `<span class="pm-prof-name">${_pmEsc(n)}</span>`;
          return `<span class="pm-prof-name" tabindex="0" data-tooltip="${_pmEsc(_def)}" aria-label="${_pmEsc(n + '. ' + _def)}">${_pmEsc(n)}</span>`;
        };
        const _names = [_cat, _trait].filter(Boolean).map(_name).join(' · ');
        if (!_names) return '';
        const _row = `<div class="pm-ov-kv"><span>Category</span><b>${_names}</b></div>`;
        // Panel coloring (PR #3766, merged): the panel fills with
        // the category's shared palette color when it has one.
        const _color = _VP_COLORS[_cat] || null;
        if (!_color) return `<div class="pm-ov-profile">${_row}</div>`;
        return `<div class="pm-ov-profile pm-ov-colored" style="--vpc:${_color}">${_row}</div>`;
      })();

      // Two-column Overview body (mock layout): start/sit strip, scoring
      // toggles and the hero row stay full width above the columns. Main
      // column: Recent Form, Value History, ADP. Right rail:
      // Category, Playoff Schedule, Role, In this league, Availability, Recent News.
      // Every section keeps its existing id and render path; the lazy
      // loaders find them by id. On phone the columns flatten (CSS order)
      // to: hero, Recent Form, Value History, Profile, Playoff, Role, ADP,
      // In this league, Availability, Recent News.
      let overviewHTML = `
        <div id="pmStartSitStrip" class="pm-ss-strip" hidden></div>
        ${scoringToggles}
        <div class="pm-hero-row" ${heroGridStyle}>
          <div class="pm-hero-stat pm-hero-primary">
            <div class="pm-hero-label">1QB Value${tepPill}</div>
            <div class="pm-hero-val" id="pmHero1qbVal" style="color:#3b82f6;">${_heroFmt(_h0.v1)}</div>
            <div class="pm-hero-sub" id="pmHero1qbSub">${_heroSub(_h0.p1, _h0.o1)}</div>
          </div>
          <div class="pm-hero-stat">
            <div class="pm-hero-label">SF Value${tepPill}</div>
            <div class="pm-hero-val" id="pmHeroSfVal">${_heroFmt(_h0.vs)}</div>
            <div class="pm-hero-sub" id="pmHeroSfSub">${_heroSub(_h0.ps, _h0.os)}</div>
          </div>
          ${ppgCard}
          ${totalCard}
        </div>
        <div class="pm-ov-cols">
          <div class="pm-ov-main">
            <div id="pmRecentForm" class="pm-recent pm-ov-recent" data-pid="${playerId}" hidden></div>
            ${valueHistoryBlock}
            ${adpRow}
          </div>
          <div class="pm-ov-rail">
            ${_vpProfile}
            ${playoffCard}
            <div id="pmOvRole" class="pm-ov-role" hidden></div>
            <div id="pmInLeague" class="pm-inleague pm-ov-inleague" hidden></div>
            <div id="pmAvail" class="pm-avail" hidden></div>
            ${newsBlock}
          </div>
        </div>
      `;

      // ── Build Adv Metrics panel HTML ──────────────────────────────────────
      const _metricsBase = leagueId
        ? `/${platform}/${season}/${leagueId}/metrics`
        : '/metrics';
      const _metricsPos  = pos && pos !== 'PICK' ? pos : '';
      const _srch = '&search=' + encodeURIComponent(playerName || '');
      const _posSets = {
        QB: { label: 'Passing',   preset: 'Passing'   },
        RB: { label: 'Rushing',   preset: 'Rushing'   },
        WR: { label: 'Receiving', preset: 'Receiving' },
        TE: { label: 'Receiving', preset: 'Receiving' },
      };
      const _posSet = _posSets[_metricsPos];
      // The section title itself links to the filtered Adv Metrics leaderboard.
      // The info icon stays a separate control - it can't be nested inside
      // the title's link. An explicit page link also sits at the right of the
      // section header (the title link alone was too easy to miss); both use
      // the same URL: the AM page reads pos/preset/search on load, and its
      // search deep link filters the leaderboard to this player.
      const _advPageUrl = _posSet
        ? `${_metricsBase}?pos=${encodeURIComponent(_metricsPos)}&preset=${_posSet.preset}${_srch}`
        : `${_metricsBase}?search=${encodeURIComponent(playerName || '')}`;
      const _advTitle = _posSet
        ? `<a href="${_advPageUrl}" class="pm-section-label-link" title="Open ${_posSet.label} leaderboard">Advanced Metrics</a>`
        : 'Advanced Metrics';
      const _metricsPanelHTML = function(_hm) {
        const _advSubToggle = `
        <div class="compare-trends-mode pm-adv-submode" role="group" aria-label="Advanced sub-view">
          <button type="button" class="compare-trends-mode-btn is-active" data-pmsub="metrics" onclick="pmAdvSetSub('metrics')">Metrics</button>
          <button type="button" class="compare-trends-mode-btn" data-pmsub="role" onclick="pmAdvSetSub('role')">Role</button>
        </div>
        <div id="pmRoleView" class="pm-role-view" hidden>
          <div class="compare-trends-mode pm-role-winmode" role="group" aria-label="Role window">
            <button type="button" class="compare-trends-mode-btn is-active" data-pmrolewin="season" onclick="pmRoleSetWindow('season')">Season to date</button>
            <button type="button" class="compare-trends-mode-btn" data-pmrolewin="last4" onclick="pmRoleSetWindow('last4')">Last 4</button>
            <button type="button" class="compare-trends-mode-btn" data-pmrolewin="lastseason" onclick="pmRoleSetWindow('lastseason')">Last season</button>
          </div>
          <div id="pmRoleBody"></div>
        </div>`;
        const _metricsView = _hm ? `
        <div id="advancedMetricsSection">
          <div class="pm-section-header">
            <span class="pm-section-label">${_advTitle} <span id="advMetricsSeasonLabel" style="font-size:12px;opacity:.6;"></span><span class="adv-info-icon" onclick="advShowInfoTip(event)" aria-label="About metric tooltips">ⓘ</span></span>
            <a class="pm-adv-page-link" href="${_advPageUrl}" title="Open the Advanced Metrics page filtered to this player">Advanced Metrics page &#8250;</a>
          </div>
          <div id="advMetricsPills"></div>
          <div id="advancedMetricsContent">
            <div style="padding:12px 0;display:flex;align-items:center;gap:10px;">
              <div class="loading-spinner" style="width:16px;height:16px;"></div>
              <span style="font-size:13px;color:var(--text-muted);">Loading...</span>
            </div>
          </div>
          <div id="pmWeeklyTrendsWrap" data-position="${pos || ''}" data-pid="${playerId}">
            <button type="button" id="pmWeeklyTrendsBtn" class="pm-weekly-toggle"
              onclick="pmToggleWeeklyTrends('${playerId}')">Trends &#9662;</button>
            <div id="pmWeeklyTrendsBody" style="display:none;"></div>
          </div>
        </div>
      ` : _pmAdvEmptyHTML();
        return _advSubToggle + '<div id="pmAdvMetricsView">' + _metricsView + '</div>';
      };
      const metricsHTML = _metricsPanelHTML(hasMetrics);

      // ── Build Breakout panel HTML (lazy-loaded) ───────────────────────────
      const breakoutHTML = `
        <div style="padding:32px 0;display:flex;align-items:center;justify-content:center;gap:10px;">
          <div class="loading-spinner" style="width:16px;height:16px;"></div>
          <span style="font-size:13px;color:var(--text-muted);">Loading breakout analysis…</span>
        </div>
      `;

      // ── Build Trades panel HTML (lazy-loaded) ─────────────────────────────
      const tradesHTML = `
        <div style="padding:32px 0;display:flex;align-items:center;justify-content:center;gap:10px;">
          <div class="loading-spinner" style="width:16px;height:16px;"></div>
          <span style="font-size:13px;color:var(--text-muted);">Loading trade history…</span>
        </div>
      `;

      // ── Build Rookie panel HTML ─────────────────────────────────────────
      // Built whenever prospect data exists, regardless of game logs; a
      // rookie with no prospect data still gets the (lazy) Early NFL
      // returns mount point and nothing else.
      const prospectPanelHTML = hasProspectData ? pdColHTML
        : `<div id="pmRookieReturns" data-pid="${playerId}"></div>`;

      // ── Assemble panels into modal body ───────────────────────────────────
      modalBody.innerHTML = `
        <div class="pm-panel pm-panel-active" id="pm-panel-overview">${overviewHTML}</div>
        <div class="pm-panel" id="pm-panel-stats">
          <div class="player-modal-loading" style="padding:40px 0;">
            <div class="loading-spinner"></div>
            <div style="font-size:13px;margin-top:8px;color:var(--text-muted);">Loading stats…</div>
          </div>
        </div>
        <div class="pm-panel" id="pm-panel-team">
          <div class="player-modal-loading" style="padding:40px 0;">
            <div class="loading-spinner"></div>
            <div style="font-size:13px;margin-top:8px;color:var(--text-muted);">Loading team…</div>
          </div>
        </div>
        <div class="pm-panel" id="pm-panel-metrics">${metricsHTML}</div>
        <div class="pm-panel" id="pm-panel-prospect">${prospectPanelHTML}</div>
        <div class="pm-panel" id="pm-panel-breakout">${breakoutHTML}</div>
        <div class="pm-panel" id="pm-panel-trades">${tradesHTML}</div>
        <div class="pm-panel" id="pm-panel-live"></div>
      `;

      // Dynasty/Redraft + PPR/Half/STD toggles: swap hero 1QB/SF values +
      // ranks, and re-render the value history chart for the newly active
      // format's series (redraft history is served in the same payload).
      (function _wireScoringToggle() {
        const typeToggle = document.getElementById('pmScoringTypeToggle');
        const fmtToggle = document.getElementById('pmScoringFormatToggle');
        const applyHero = () => {
          const b = _heroActive();
          const v1 = document.getElementById('pmHero1qbVal');
          const s1 = document.getElementById('pmHero1qbSub');
          const vs = document.getElementById('pmHeroSfVal');
          const ss = document.getElementById('pmHeroSfSub');
          if (v1) v1.textContent = _heroFmt(b.v1);
          if (s1) s1.textContent = _heroSub(b.p1, b.o1);
          if (vs) vs.textContent = _heroFmt(b.vs);
          if (ss) ss.textContent = _heroSub(b.ps, b.os);
          const histLbl = document.getElementById('pmValueHistoryLabel');
          if (histLbl) {
            histLbl.textContent = pmScoringType === 'redraft'
              ? 'Redraft Value History' : 'Dynasty Value History';
          }
          if (typeToggle) {
            typeToggle.querySelectorAll('.pm-trades-toggle-btn').forEach(btn => {
              const on = btn.getAttribute('data-scoring') === pmScoringType;
              btn.classList.toggle('active', on);
              btn.setAttribute('aria-selected', on ? 'true' : 'false');
            });
          }
          if (fmtToggle) {
            fmtToggle.querySelectorAll('.pm-trades-toggle-btn').forEach(btn => {
              const on = btn.getAttribute('data-format') === pmScoringFormat;
              btn.classList.toggle('active', on);
              btn.setAttribute('aria-selected', on ? 'true' : 'false');
            });
          }
        };
        const applyValueHistory = () => {
          data.pmScoringType = pmScoringType;
          try { _pmRenderValueHistoryChart(data); } catch (e) { /* non-fatal */ }
        };
        if (typeToggle) {
          typeToggle.querySelectorAll('.pm-trades-toggle-btn').forEach(btn => {
            btn.addEventListener('click', () => {
              pmScoringType = btn.getAttribute('data-scoring') === 'redraft' ? 'redraft' : 'dynasty';
              applyHero();
              applyValueHistory();
            });
          });
        }
        if (fmtToggle) {
          fmtToggle.querySelectorAll('.pm-trades-toggle-btn').forEach(btn => {
            btn.addEventListener('click', () => {
              const f = btn.getAttribute('data-format');
              pmScoringFormat = (f === 'half' || f === 'std') ? f : 'ppr';
              applyHero();
            });
          });
        }
      })();

      // ── Load market ADP (BR Fantasy + Consensus), then reveal all at once ──
      // These need per-player draft-crawler DB queries, so they're fetched after
      // the modal opens. The block shows a skeleton until this settles, then
      // Sleeper + market render together (rather than Sleeper appearing first).
      (function _loadMarketAdp() {
        let _done = false;
        // Renders the ADP grid for the currently shown player. Returns false
        // when the modal moved on (closed or a different player), so late
        // responses never paint a stale player.
        const _render = (extra) => {
          const block = document.getElementById('pmAdpBlock');
          const grid = document.getElementById('pmAdpGrid');
          // Bail if the modal was closed or a different player is now shown.
          if (!block || !grid || block.dataset.pid !== String(playerId)) return false;
          const inner = _adpGridHTML(_adpSources.concat(extra || []));
          if (inner) {
            grid.innerHTML = inner;
            grid.classList.toggle('pm-adp-tabbed', !!grid.querySelector('.pm-adp-tabs'));
            _wireAdpTabs(grid);
            block.style.display = '';
          } else { block.style.display = 'none'; }   // no ADP anywhere → drop it
          return true;
        };
        const _reveal = (extra) => {
          if (_done) return;
          _done = true;
          _render(extra);
        };
        // Safety net: if the request hangs, reveal what we have so the skeleton
        // never sticks. A late success still merges in below (the skeleton
        // reveal is not a permanent gate), so a slow first load self-heals
        // instead of needing a close/reopen.
        const _t = setTimeout(() => _reveal([]), 8000);
        _pmSmallFetch('adp:' + playerId + ':' + season,
          `/api/player-adp/${encodeURIComponent(playerId)}?season=${encodeURIComponent(season)}`)
          .then(j => {
            clearTimeout(_t);
            const srcs = (j && Array.isArray(j.sources)) ? j.sources : [];
            if (_done) { _render(srcs); } else { _reveal(srcs); }
          })
          .catch(() => { clearTimeout(_t); _reveal([]); });
      })();

      // ── Show tab bar and configure it ─────────────────────────────────────
      const pmTabBar = document.getElementById('pmTabBar');

      // Inject Live/ScoreZone tab. Shown whenever the season is active (same gate
      // as the ScoreZone nav item), and always on the ScoreZone page/Demo itself
      // (#rz-root present). Hidden in the offseason. __seasonActive !== false
      // treats an unknown flag as active, preserving prior behavior.
      const _seasonActive = (window.__seasonActive !== false) || !!document.getElementById('rz-root');
      const _existLive = pmTabBar ? pmTabBar.querySelector('.pm-tab[data-tab="live"]') : null;
      if (_existLive) _existLive.remove();
      if (window.__rzGetPlayerLive && _seasonActive) {
        const _liveBtn = document.createElement('button');
        _liveBtn.className = 'pm-tab pm-tab-live';
        _liveBtn.dataset.tab = 'live';
        _liveBtn.onclick = function(e) { pmSwitchTab('live', e); };
        _liveBtn.innerHTML = '<span class="pm-live-dot"></span>ScoreZone';
        if (pmTabBar) pmTabBar.appendChild(_liveBtn);
      }
      pmTabBar.style.display = '';
      pmTabBar.dataset.pmPlayerId = playerId;
      pmTabBar.dataset.pmSeason = season;
      pmTabBar.dataset.pmPlayerName = data.name || playerName || '';
      pmTabBar.dataset.pmPosition = data.position || '';
      pmTabBar.dataset.pmTeam = data.team || '';
      pmTabBar.dataset.pmPpgRank = (data.stats && data.stats.ppg_rank != null) ? String(data.stats.ppg_rank) : '';
      // Belt-and-braces: the meta render above already ran, so if the
      // role payload was noted while this callback was still running
      // (its paint attempt found no bound player), paint the header
      // Job now that the tab bar carries this player's identity.
      _pmRolePaintHeaderJob();
      const _teamPanel = document.getElementById('pm-panel-team');
      if (_teamPanel && opts.teamSeason) _teamPanel.dataset.pmTeamSeason = String(opts.teamSeason);

      // Configure conditional tabs: disabled with tooltip instead of hidden
      const tabMetrics = document.getElementById('pmTabMetrics');
      if (tabMetrics) {
        tabMetrics.disabled = !hasMetrics;
        tabMetrics.title = hasMetrics ? '' : 'No advanced metrics available for this player';
        tabMetrics.classList.toggle('pm-tab-disabled', !hasMetrics);
      }
      const tabTeam = document.getElementById('pmTabTeam');
      const _teamPos = String(data.position || '').toUpperCase();
      const _showTeamTab = !!(data.team && ['QB', 'RB', 'WR', 'TE'].includes(_teamPos));
      if (tabTeam) {
        tabTeam.disabled = !_showTeamTab;
        tabTeam.title = _showTeamTab ? '' : 'Team data only available for QB/RB/WR/TE';
        tabTeam.classList.toggle('pm-tab-disabled', !_showTeamTab);
      }
      if (pmTabBar) pmTabBar.dataset.pmHasTeam = _showTeamTab ? '1' : '';
      const tabProspect = document.getElementById('pmTabProspect');
      // Rookie tab: shown for the whole season for every true rookie,
      // driven solely by the player-details is_rookie flag.
      const _isRookie = data.is_rookie === true;
      if (tabProspect) {
        tabProspect.style.display = _isRookie ? '' : 'none';
        tabProspect.disabled = !_isRookie;
        tabProspect.title = '';
        tabProspect.classList.toggle('pm-tab-disabled', !_isRookie);
      }
      if (pmTabBar) pmTabBar.dataset.pmPpg = (data.stats && data.stats.ppg != null) ? String(data.stats.ppg) : '';
      // Breakout tab: HARD RULE. The tab exists only when this player
      // has a breakout call: on the current board (on_breakout_board),
      // or surfaced in any earlier week this season (has_breakout_call
      // -- the tab then serves that week's card). A card rendered by
      // the Breakout Engine itself (boardEligible, from the candidate
      // context passed at open) is authoritative too: that click IS a
      // board call, so its tab shows at first paint instead of waiting
      // on the deferred payload or the flags fetch to agree. Otherwise
      // the tab is hidden outright at this paint: never disabled,
      // never titled; the flags fetch / deferred patch below can still
      // reveal it when they land.
      const tabBreakout = document.getElementById('pmTabBreakout');
      const _onBreakoutBoard = data.on_breakout_board === true || data.has_breakout_call === true || boardEligible;
      if (tabBreakout) {
        tabBreakout.style.display = _onBreakoutBoard ? '' : 'none';
      }
      const breakoutPanel = document.getElementById('pm-panel-breakout');
      if (breakoutPanel) breakoutPanel._breakoutData = resolvedBreakoutData;

      // ── Kicker / Defense tab set ─────────────────────────────────────────
      // Kickers get Overview + Game Logs only; defenses add the NFL
      // Rankings tab. Every skill-only tab (Team, Advanced, Rookie,
      // Breakout, Trades, Live) is hidden outright for both.
      const _kdPos = String(data.position || '').toUpperCase();
      const _isKd = _kdPos === 'K' || _kdPos === 'PK' || _kdPos === 'DEF' || _kdPos === 'DST';
      if (pmTabBar) {
        const _oldNflBtn = pmTabBar.querySelector('.pm-tab[data-tab="nflrankings"]');
        if (_oldNflBtn) _oldNflBtn.remove();
        const _oldNflPanel = document.getElementById('pm-panel-nflrankings');
        if (_oldNflPanel) _oldNflPanel.remove();
      }
      if (_isKd && pmTabBar) {
        pmTabBar.querySelectorAll('.pm-tab').forEach(_t => {
          const _tn = _t.getAttribute('data-tab');
          if (_tn !== 'overview' && _tn !== 'stats') {
            _t.style.display = 'none';
            _t.disabled = true;
          }
        });
        if (_kdPos === 'DEF' || _kdPos === 'DST') {
          const _nflBtn = document.createElement('button');
          _nflBtn.type = 'button';
          _nflBtn.className = 'pm-tab';
          _nflBtn.setAttribute('role', 'tab');
          _nflBtn.setAttribute('aria-selected', 'false');
          _nflBtn.dataset.tab = 'nflrankings';
          _nflBtn.textContent = 'NFL Rankings';
          _nflBtn.onclick = function(e) { pmSwitchTab('nflrankings', e); };
          const _statsBtn = pmTabBar.querySelector('.pm-tab[data-tab="stats"]');
          if (_statsBtn) pmTabBar.insertBefore(_nflBtn, _statsBtn);
          else pmTabBar.appendChild(_nflBtn);
          const _statsPanel = document.getElementById('pm-panel-stats');
          const _nflPanel = document.createElement('div');
          _nflPanel.className = 'pm-panel';
          _nflPanel.id = 'pm-panel-nflrankings';
          _nflPanel.setAttribute('role', 'tabpanel');
          if (_statsPanel && _statsPanel.parentElement) {
            _statsPanel.parentElement.insertBefore(_nflPanel, _statsPanel);
          }
        }
      }

      // Must be set before pmSwitchTab is called so the metrics lazy-load check works
      if (pmTabBar) pmTabBar.dataset.pmHasMetrics = hasMetrics ? '1' : '';

      // Switch to requested tab, or Overview by default
      const _initialTab = (opts && opts.tab) || 'overview';
      document.querySelectorAll('.pm-tab').forEach(t => t.classList.remove('active'));
      const _initTabBtn = document.querySelector(`.pm-tab[data-tab="${_initialTab}"]`);
      if (_initTabBtn && _initTabBtn.style.display !== 'none') {
        _initTabBtn.classList.add('active');
        pmSwitchTab(_initialTab);
        // Comp taps from the Role sub-view land back on Advanced > Role
        // for the swapped-in player, not on the default Metrics pane.
        if (_initialTab === 'metrics' && opts && opts.roleSub && typeof pmAdvSetSub === 'function') pmAdvSetSub('role');
      } else {
        const overviewTabBtn = document.querySelector('.pm-tab[data-tab="overview"]');
        if (overviewTabBtn) overviewTabBtn.classList.add('active');
      }

      // Sliding underline under the active player-modal tab. Init here (not at
      // modal creation) because the bar is display:none until now and its
      // conditional tabs have just been resolved.
      if (window.brSlideTabs) {
        window._pmSlideTabs = window.brSlideTabs(pmTabBar, {
          tabSelector: '.pm-tab', activeClass: 'active', underline: true
        });
      }

      // Warm the other tabs in the background so switching to them is instant.
      pmPrefetchTabs();

      // ── Lazy-load prospect comparables for rookies ─────────────────────────
      const _pmLoadComparables = function(pdObj) {
      if (data.is_rookie === true && pdObj && pdObj.player_id) {
        _pmFetch(`/api/prospects/comparables/${encodeURIComponent(pdObj.player_id)}`, 15000)
          .then(r => r.json())
          .then(cd => {
            const cb = document.getElementById('pmComparablesBody');
            if (!cb) return;
            const comps = cd.comparables || [];
            if (!comps.length) {
              cb.innerHTML = '<span style="color:var(--text-muted);">No close historical comps found.</span>';
              return;
            }
            const tierColors = ['','#10b981','#22d3ee','#3b82f6','#8b5cf6','#a855f7','#f59e0b','#f97316','#94a3b8','#64748b'];
            cb.innerHTML = comps.map(c => {
              const tc = tierColors[c.tier] || '#9ca3af';
              const pickStr = c.actual_pick ? ` · Pick ${c.actual_pick}` : '';
              return `<div style="display:flex;align-items:center;justify-content:space-between;padding:7px 0;border-bottom:1px solid var(--border);">
                <div>
                  <span style="font-weight:600;color:var(--text);font-size:13px;">${c.name}</span>
                  <span style="color:var(--text-muted);font-size:12px;margin-left:6px;">${c.draft_class_year}${pickStr}</span>
                  ${c.school ? `<span style="color:var(--text-muted);font-size:12px;"> · ${c.school}</span>` : ''}
                </div>
                <div style="display:flex;align-items:center;gap:8px;flex-shrink:0;">
                  <span style="font-size:12px;color:var(--text-muted);">${parseFloat(c.prospect_score).toFixed(1)}</span>
                  <span style="padding:2px 7px;border-radius:5px;font-size:10px;font-weight:700;background:${tc}22;color:${tc};border:1px solid ${tc}44;">T${c.tier}</span>
                </div>
              </div>`;
            }).join('');
          })
          .catch(() => {
            const cb = document.getElementById('pmComparablesBody');
            if (cb) cb.innerHTML = '';
          });
      }

      };
      _pmLoadComparables(pd);

      // ── Lazy-load news into Overview panel ────────────────────────────────
      // The load is a named step with its own in-section error + Retry: a
      // failed or timed-out news fetch (the small-fetch layer is bounded
      // now) must never leave this section on "Loading..." or take down
      // the rest of the modal.
      function _pmNewsLoadFailed() {
        const nb = document.getElementById('pmNewsBody');
        if (!nb) return;
        if (window.brErrorState) {
          window.brErrorState(nb, 'Could not load news.', function () {
            nb.innerHTML = '<div class="loading-spinner" style="width:14px;height:14px;flex-shrink:0;"></div>Loading…';
            _pmLoadNews();
          }, { compact: true });
        } else {
          nb.innerHTML = '<span style="color:var(--text-muted);font-size:13px;">Couldn\'t load news right now.</span>';
        }
      }
      function _pmLoadNews() {
        // No "some sources unavailable" banner: sources_failed is internal
        // source health (Reddit fails routinely from server IPs) and the
        // news that did load renders below it, so the banner was noise.
        // `failed` is still used below to pick the honest empty state.
        _pmSmallFetch('news:' + playerId, `/api/player-news/${encodeURIComponent(playerId)}`)
          .then(nd => {
            const nb = document.getElementById('pmNewsBody');
            if (!nb) return;
            if (!nd) { _pmNewsLoadFailed(); return; }
            const items = (nd.news || []).concat(nd.blurbs || []);
            const failed = nd.sources_failed || [];
            // Structured signals (free layer): chips above the headlines,
            // plus a labelled play-probability line when one applies. The
            // probability is a heuristic shown next to the raw projection
            // story, never folded into any score.
            const _escAttr = s => String(s == null ? '' : s).replace(/"/g, '&quot;');
            const signals = nd.signals || [];
            let sigHtml = '';
            if (signals.length) {
              sigHtml = '<div class="pm-news-signals">' + signals.map(s => {
                const tip = _escAttr([s.detail, s.source ? 'Source: ' + s.source : '', s.age || ''].filter(Boolean).join(' · '));
                return `<span class="pm-signal-chip pm-signal-${s.tone || 'info'}" title="${tip}">${s.label}</span>`;
              }).join('') + '</div>';
              const risk = signals.find(s => s.play_probability != null && s.play_probability > 0 && s.play_probability < 1);
              if (risk) {
                const riskTxt = String(risk.detail || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
                sigHtml += `<div class="pm-news-risk">Play probability ~${Math.round(risk.play_probability * 100)}% - ${riskTxt}</div>`;
              }
            }
            if (!items.length) {
              nb.innerHTML = sigHtml + (failed.length && !signals.length
                ? '<span style="color:var(--text-muted);font-size:13px;">Couldn\'t load news right now.</span>'
                : '<span style="color:var(--text-muted);font-size:13px;">No recent news found.</span>');
              return;
            }
            nb.innerHTML = sigHtml + items.map(n => `
              <div class="pm-news-item">
                <div class="pm-news-headline">
                  ${n.url
                    ? `<a href="${n.url}" target="_blank" rel="noopener" class="pm-news-link">${n.headline}</a>`
                    : `<span>${n.headline}</span>`}
                </div>
                ${n.description ? `<div class="pm-news-desc">${n.description}</div>` : ''}
                <div class="pm-news-meta">${[n.source, n.age].filter(Boolean).join(' · ')}</div>
              </div>
            `).join('');
          })
          .catch(() => { _pmNewsLoadFailed(); });
      }
      if (data.position && data.position !== 'PICK') _pmLoadNews();

      // Stash this player's value history so the Trades tab can show the
      // player's value change since each trade (client-side, no extra fetch).
      // Dynasty series only, even when the chart is showing redraft.
      try {
        window.__pmVH = {
          pid: String(playerId),
          hist: Array.isArray(data.value_history) ? data.value_history : [],
        };
      } catch (e) { /* non-fatal */ }

      pmInjectContextActions(playerId, playerName, data, leagueId, platform, season);
      _pmLoadInLeague(playerId, data, leagueId, platform, season);
      _pmSetupAvail(playerId, data);
      _pmLoadStartSitStrip(playerId, data, leagueId, platform, season);
      _pmLoadRecentForm(playerId, season, (data && data.position) || '');

      // The "vs Avg <pos><tier>" benchmark is reachable from Actions → Compare
      // (it offers the positional-tier averages as pickable opponents),
      // so it is no longer surfaced as a standalone header chip.

      // The value-history chart is NOT drawn here: it has its own fetch
      // (see _pmApplyVhHistory below) and draws the moment that lands,
      // so it never waits on the core or deferred payloads.

      // ── Deferred payload patch-in ──────────────────────────────────────
      // The deferred player-details payload (fired at click, in parallel
      // with the core) carries the sections the core defers: value history
      // + trend, the prospect profile, the breakout flag, playoff SoS, tab
      // eligibility, and the per-player-weeks hero correction. When it
      // lands, patch the open modal in place. A missing/failed payload
      // leaves the deferred sections absent as before. Value History
      // is no longer one of them: its chart has its own fetch and its
      // own retryable error (see _pmVhLoadFailed below).
      function _pmEnsureVhBlock() {
        var existing = document.getElementById('playerValueChart');
        if (existing) return existing;
        hasChart = true;
        var _mainCol = document.querySelector('.pm-ov-main');
        var _adpEl = document.getElementById('pmAdpBlock');
        if (!_mainCol || !_adpEl) return null;
        var _wrap = document.createElement('div');
        _wrap.innerHTML = _valueHistoryBlockHTML(true);
        if (_wrap.firstElementChild) _mainCol.insertBefore(_wrap.firstElementChild, _adpEl);
        return document.getElementById('playerValueChart');
      }
      function _pmPatchDeferred(dfd) {
        if (dfd.stats) data.stats = Object.assign({}, data.stats || {}, dfd.stats);
        // The chart's series are NOT taken from this payload anymore:
        // the chart has its own fetch (_pmApplyVhHistory) and this
        // patch must never race that draw or overwrite its series.
        data.value_trend = dfd.value_trend || null;
        data.playoff_sos = dfd.playoff_sos || null;
        data.has_game_logs = dfd.has_game_logs === true;
        data.has_advanced_metrics = dfd.has_advanced_metrics === true;
        if (dfd.is_rookie === true) data.is_rookie = true;

        // Hero scoring correction (the player's own completed weeks).
        if (dfd.stats) {
          var _gl2 = dfd.stats.ppg_games != null ? (dfd.stats.ppg_games + 'G') : '';
          var _pv = document.getElementById('pmHeroPpgVal');
          var _psub = document.getElementById('pmHeroPpgSub');
          var _pg = document.getElementById('pmHeroPpgGames');
          var _tv2 = document.getElementById('pmHeroTotalVal');
          var _tsub = document.getElementById('pmHeroTotalSub');
          var _tg = document.getElementById('pmHeroTotalGames');
          if (_pv) _pv.textContent = dfd.stats.ppg != null ? Number(dfd.stats.ppg).toFixed(1) : 'N/A';
          if (_pg) _pg.textContent = _gl2;
          if (_psub) _psub.textContent = dfd.stats.ppg_rank
            ? ('POS ' + dfd.stats.ppg_rank + ' · OVR ' + (dfd.stats.ppg_ovr_rank != null ? dfd.stats.ppg_ovr_rank : '–'))
            : 'rank N/A';
          if (_tv2) _tv2.textContent = dfd.stats.total_pts != null ? fmtPts(dfd.stats.total_pts) : 'N/A';
          if (_tg) _tg.textContent = _gl2;
          if (_tsub) _tsub.textContent = dfd.stats.total_pts_rank
            ? ('POS ' + dfd.stats.total_pts_rank + ' · OVR ' + (dfd.stats.total_pts_ovr_rank != null ? dfd.stats.total_pts_ovr_rank : '–'))
            : 'rank N/A';
          if (pmTabBar) {
            pmTabBar.dataset.pmPpg = dfd.stats.ppg != null ? String(dfd.stats.ppg) : '';
            pmTabBar.dataset.pmPpgRank = dfd.stats.ppg_rank != null ? String(dfd.stats.ppg_rank) : '';
          }
        }

        // __pmVH stays the deferred payload's dynasty series: the
        // Trades tab measures value change since each trade against
        // dynasty values. The chart itself is deliberately untouched
        // here (its own fetch owns the block, the series and the
        // pending/failed flags), so a deferred landing can never
        // double-draw or clear the chart's loading/error state.
        if (Array.isArray(dfd.value_history) && dfd.value_history.length) {
          try { window.__pmVH = { pid: String(playerId), hist: dfd.value_history }; } catch (e) {}
        }

        // Playoff schedule card: always lands directly under the
        // Profile panel, matching the synchronous render order, so
        // its position never depends on whether the SoS arrived with
        // the core payload or in this deferred one. With no Profile
        // panel it is the rail's first card.
        if (dfd.playoff_sos && !document.querySelector('.pm-ov-playoff')) {
          var _railEl = document.querySelector('.pm-ov-rail');
          var _pcHtml = _buildPlayoffCard(dfd.playoff_sos);
          if (_railEl && _pcHtml) {
            var _profEl = _railEl.querySelector('.pm-ov-profile');
            if (_profEl) _profEl.insertAdjacentHTML('afterend', _pcHtml);
            else _railEl.insertAdjacentHTML('afterbegin', _pcHtml);
          }
        }

        // Metrics tab eligibility: the deferred payload is the definite
        // answer. A "yes" upgrades a tab the core render left disabled
        // (unsupported positions never reach this: _hmNow requires a
        // supported one). A definite "no" disables the tab ONLY when its
        // panel was never opened: once the user has clicked, the tab's
        // own fetch has already rendered the honest empty state, and
        // muting the tab mid-read would be worse than leaving it.
        var _hmNow = supportedMetricsPosition
          && (dfd.has_advanced_metrics === true || dfd.has_game_logs === true);
        var _mp = document.getElementById('pm-panel-metrics');
        if (_hmNow && !hasMetrics) {
          hasMetrics = true;
          if (_mp) _mp.innerHTML = _metricsPanelHTML(true);
        } else if (!_hmNow && hasMetrics && !(_mp && _mp.dataset.loaded)) {
          hasMetrics = false;
          if (_mp) _mp.innerHTML = _metricsPanelHTML(false);
        }
        if (tabMetrics) {
          tabMetrics.disabled = !hasMetrics;
          tabMetrics.title = hasMetrics ? '' : 'No advanced metrics available for this player';
          tabMetrics.classList.toggle('pm-tab-disabled', !hasMetrics);
        }
        if (pmTabBar) pmTabBar.dataset.pmHasMetrics = hasMetrics ? '1' : '';

        // Rookie tab visibility; prospect panel content when it arrives.
        if (tabProspect) {
          tabProspect.style.display = dfd.is_rookie === true ? '' : 'none';
          tabProspect.disabled = dfd.is_rookie !== true;
        }
        if (dfd.prospect_data && dfd.prospect_data.prospect_score != null) {
          data.prospect_data = dfd.prospect_data;
          var _pp2 = document.getElementById('pm-panel-prospect');
          if (_pp2 && !(pd && pd.prospect_score != null)) {
            _pp2.innerHTML = _buildProspectColHTML(dfd.prospect_data);
            _pmLoadComparables(dfd.prospect_data);
          }
        }

        // Breakout tab: exists only with a real call (same hard rule as
        // the core render); the panel lazy-fetches its card when opened.
        // A board-context candidate is never hidden by this patch: its
        // click is itself a board call, so a stale flags read cannot
        // un-show a tab the board just handed out.
        if (tabBreakout) {
          var _onBo = dfd.on_breakout_board === true || dfd.has_breakout_call === true;
          if (_onBo) _pmRevealBreakoutTab(true);
          else if (!boardEligible) tabBreakout.style.display = 'none';
        }
      }
      // Value History failure + retry: the chart's own history fetch
      // pair is the only source of the chart data now. A failure lands
      // the block (already on screen with a loading state) on the
      // shared compact error + Retry, and Retry re-runs just the
      // history fetch in place with a fresh cache key (a null result is
      // cached under the original key, so reusing it would hand back
      // the same failure) and draws in place, without reopening the
      // modal and without touching the deferred payload.
      let _vhManualRetries = 0;
      function _pmVhLoadFailed() {
        if (!overlay.isConnected || overlay.dataset.closed === '1'
            || document.querySelector('.player-modal-overlay') !== overlay
            || overlay.dataset.playerId !== String(playerId)) return;
        const chartDiv = _pmEnsureVhBlock();
        if (!chartDiv) return;
        chartDiv.removeAttribute('data-vh-pending');
        chartDiv.setAttribute('data-vh-failed', '1');
        chartDiv.style.height = '';
        const _vhSum = document.getElementById('pmVhSummary');
        if (_vhSum) { _vhSum.innerHTML = ''; _vhSum.style.display = 'none'; }
        if (window.brErrorState) {
          window.brErrorState(chartDiv, 'Could not load value history.', _pmRetryVhHistory, { compact: true });
        } else {
          chartDiv.innerHTML = '<div class="pm-vh-note" style="padding:10px 0;font-size:13px;color:var(--text-muted);">Could not load value history. <button type="button" class="pm-vh-retry">Retry</button></div>';
          const _retryBtn = chartDiv.querySelector('.pm-vh-retry');
          if (_retryBtn) _retryBtn.addEventListener('click', _pmRetryVhHistory);
        }
      }
      function _pmRetryVhHistory() {
        const chartDiv = _pmEnsureVhBlock();
        if (!chartDiv) return;
        chartDiv.removeAttribute('data-vh-failed');
        chartDiv.setAttribute('data-vh-pending', '1');
        chartDiv.style.height = '';
        chartDiv.innerHTML = _vhLoadingHTML;
        _vhManualRetries++;
        _pmFetchVhPair(':manual' + _vhManualRetries)
          .then(function (pair) {
            if (!overlay.isConnected || overlay.dataset.closed === '1'
                || document.querySelector('.player-modal-overlay') !== overlay
                || overlay.dataset.playerId !== String(playerId)) return;
            if (!pair) { _pmVhLoadFailed(); return; }
            try { _pmApplyVhHistory(pair); } catch (e) { _pmVhLoadFailed(); }
          });
      }
      // The chart's own fetch settling: store both series on the modal
      // data (the Dynasty/Redraft toggle re-renders off them), clear
      // the pending/failed flags, and draw for the ACTIVE format (the
      // user may have toggled before this landed). A settled-but-empty
      // pair still goes through the renderer, which replaces the
      // loading state with its honest no-history note.
      function _pmApplyVhHistory(pair) {
        if (!pair) { _pmVhLoadFailed(); return; }
        data.value_history = pair.dynasty;
        data.value_history_redraft = pair.redraft;
        data.pmScoringType = pmScoringType;
        var _vhDiv = _pmEnsureVhBlock();
        if (_vhDiv) {
          _vhDiv.removeAttribute('data-vh-pending');
          _vhDiv.removeAttribute('data-vh-failed');
        }
        _pmRenderValueHistoryChart(data);
      }
      if (_vhPromise) {
        _vhPromise.then(function (pair) {
          try {
            if (!overlay.isConnected || overlay.dataset.closed === '1'
                || document.querySelector('.player-modal-overlay') !== overlay
                || overlay.dataset.playerId !== String(playerId)) return;
            if (!pair) { _pmVhLoadFailed(); return; }
            _pmApplyVhHistory(pair);
          } catch (e) { _pmVhLoadFailed(); }
        }).catch(function () { _pmVhLoadFailed(); });
      }
      // Breakout tab reveal shared by the flags fetch and the deferred
      // patch: show the tab when either source reports a real call, and
      // when this open explicitly requested the Breakout tab (a board
      // click or a ?player_tab=breakout link) while the user is still
      // sitting on the default Overview paint, land them on it. A user
      // who already picked another tab is never yanked across.
      function _pmRevealBreakoutTab(hasCall) {
        if (!tabBreakout || !hasCall) return;
        tabBreakout.style.display = '';
        if ((opts && opts.tab) === 'breakout') {
          var _activeBtn = document.querySelector('.pm-tab.active');
          if (_activeBtn && _activeBtn.getAttribute('data-tab') === 'overview') {
            pmSwitchTab('breakout');
          }
        }
      }
      if (_boFlagsPromise) {
        _boFlagsPromise.then(function (flags) {
          try {
            if (!flags || flags.error) return;
            if (!overlay.isConnected || overlay.dataset.closed === '1'
                || document.querySelector('.player-modal-overlay') !== overlay
                || overlay.dataset.playerId !== String(playerId)) return;
            if (flags.on_breakout_board === true || flags.has_breakout_call === true) {
              _pmRevealBreakoutTab(true);
            }
          } catch (e) { /* flags are best-effort; the deferred patch still applies */ }
        }).catch(function () { /* flags failure leaves the core render as-is */ });
      }
      if (_deferredPromise) {
        _deferredPromise.then(function(dfd) {
          try {
            if (!overlay.isConnected || overlay.dataset.closed === '1'
                || document.querySelector('.player-modal-overlay') !== overlay
                || overlay.dataset.playerId !== String(playerId)) return;
            // A failed deferred payload is silent, as before, for its
            // sections -- and now for Value History too: the chart has
            // its own fetch, so a deferred failure neither blocks nor
            // errors the chart (and a chart failure never reaches this
            // patch either).
            if (!dfd || dfd.error) return;
            _pmPatchDeferred(dfd);
          } catch (e) { /* deferred sections are best-effort */ }
        }).catch(function() { /* deferred sections are best-effort */ });
      }
    })
    .catch(err => {
      if (!overlay.isConnected || overlay.dataset.closed === '1'
          || document.querySelector('.player-modal-overlay') !== overlay) return;
      console.error('Error loading player data:', err);
      const b = document.getElementById('playerModalBody');
      if (!b) return;
      if (window.brErrorState) {
        window.brErrorState(b, 'Please try again.', function () {
          _pmShowDetailsLoading();
          _pmLoadDetails();
        });
      } else {
        b.innerHTML = `
          <div class="player-modal-loading">
            <div style="color: var(--loss); font-weight: 500;">Error loading player data</div>
            <div style="font-size: 13px;">Please try again</div>
          </div>
        `;
      }
    });
  }
  function _pmShowDetailsLoading() {
    const b = document.getElementById('playerModalBody');
    if (!b) return;
    b.innerHTML = '<div class="player-modal-loading" style="padding:32px 0;"><div class="loading-spinner"></div><div>Loading...</div></div>';
  }
  _pmLoadDetails();
}

function pmLeaguePath(suffix) {
  const parts = window.location.pathname.split('/').filter(Boolean);
  if (parts.length >= 3 && !isNaN(parseInt(parts[1], 10))) {
    return '/' + parts.slice(0, 3).join('/') + suffix;
  }
  const c = window.__brctx || {};
  if (c.leagueId && c.platform && c.season) {
    return '/' + c.platform + '/' + c.season + '/' + c.leagueId + suffix;
  }
  return suffix;
}

function pmCloseActionsMenu(wrap) {
  wrap = wrap || document.getElementById('pmContextActions');
  if (!wrap) return;
  const menu = wrap.querySelector('.pm-actions-dropdown');
  const trigger = wrap.querySelector('.pm-actions-trigger');
  if (menu) menu.hidden = true;
  if (trigger) trigger.setAttribute('aria-expanded', 'false');
  wrap.classList.remove('open');
}

function pmToggleActionsMenu(wrap) {
  if (!wrap) return;
  const menu = wrap.querySelector('.pm-actions-dropdown');
  const trigger = wrap.querySelector('.pm-actions-trigger');
  if (!menu || !trigger) return;
  if (menu.hidden) {
    menu.hidden = false;
    trigger.setAttribute('aria-expanded', 'true');
    wrap.classList.add('open');
  } else {
    pmCloseActionsMenu(wrap);
  }
}

// "In this league" section on the Overview tab: current ownership plus the
// player's trade events in this league. Reuses the working player-league-trades
// endpoint and the same side normalization as the Trades tab. Shows the top 3
// events, expanding the rest; hides entirely when nothing reliable exists.
function _pmRenderInLeague(el, events) {
  if (!el) return;
  if (!events.length) { el.hidden = true; el.innerHTML = ''; return; }
  const row = function (e) {
    return '<div class="pm-inleague-row"><span class="tl-mark ' + e.cls + '"></span>' +
      '<span class="pm-inleague-text">' + e.text + '</span></div>';
  };
  // Keep the current-ownership line always visible as a pinned footer; show the
  // most recent history by default, collapsing older entries behind the toggle.
  const nowEvent = (events[events.length - 1] && events[events.length - 1].cls === 'now')
    ? events[events.length - 1] : null;
  const history = nowEvent ? events.slice(0, -1) : events.slice();
  const recent = history.slice(-3).map(row).join('');
  const older = history.slice(0, -3).map(row).join('');
  el.hidden = false;
  el.innerHTML =
    '<hr class="pm-section-divider">' +
    '<div class="pm-section-header"><span class="pm-section-label">In this league</span></div>' +
    '<div class="pm-inleague-list">' +
    (older ? '<div class="pm-inleague-rest" hidden>' + older + '</div>' +
      '<button type="button" class="pm-inleague-more" onclick="var r=this.previousElementSibling; r.hidden=!r.hidden; this.textContent=r.hidden?\'View full history\':\'Show less\';">View full history</button>' : '') +
    recent +
    (nowEvent ? row(nowEvent) : '') +
    '</div>';
}

// Availability across the viewer's leagues, on the Overview rail above
// "In this league": collapsed at start, lazy-loaded on first expand with a
// content-shaped skeleton. Nothing is fetched while collapsed, a failure
// lands as an in-section error + Retry, and a league whose context is not
// loaded yet shows a loading row - never a value - while the section
// quietly re-checks as the league warms in the background. The header
// summary likewise stays unpopulated until every league is known.
// Guests never see the section - there is no league set to check against.
let _pmAvailPid = null;
let _pmAvailOpen = false;
let _pmAvailPolls = 0;
let _pmAvailTimer = null;
let _pmAvailLoading = false;
const _PM_AVAIL_POLL_MS = 5000;
const _PM_AVAIL_MAX_POLLS = 18;

function _pmAvailStopPolling() {
  if (_pmAvailTimer) { clearTimeout(_pmAvailTimer); _pmAvailTimer = null; }
}

function _pmAvailSignedIn() {
  if (window._isSignedIn) return true;
  const c = window.__brctx || {};
  return !!c.is_logged_in;
}

function _pmAvailSummaryText(s) {
  if (!s || !s.total) return 'No leagues linked';
  if (!s.checked) return 'Leagues not loaded yet';
  if (s.available > 0) return 'Available in ' + s.available + ' of ' + s.total + ' leagues';
  if (s.checked === s.total) return 'Rostered in all ' + s.total + (s.mine ? ' - yours in ' + s.mine : '');
  return 'Rostered in ' + s.checked + ' of ' + s.total + ' leagues';
}

function _pmSetupAvail(playerId, data) {
  const el = document.getElementById('pmAvail');
  if (!el) return;
  _pmAvailStopPolling();
  _pmAvailPid = String(playerId);
  _pmAvailOpen = false;
  _pmAvailPolls = 0;
  _pmAvailLoading = false;
  const pos = String((data && data.position) || '').toUpperCase();
  if (!_pmAvailSignedIn() || pos === 'PICK') { el.hidden = true; el.innerHTML = ''; return; }
  el.hidden = false;
  el.innerHTML =
    '<hr class="pm-section-divider">' +
    '<button type="button" class="pm-section-header pm-section-collapsible pm-avail-toggle" id="pmAvailToggle" aria-expanded="false" aria-controls="pmAvailBody">' +
      '<span class="pm-collapse-chevron" aria-hidden="true">&#9656;</span>' +
      '<span class="pm-avail-headtext">' +
        '<span class="pm-section-label">Availability</span>' +
        '<span class="pm-avail-secnote" id="pmAvailNote">Your leagues</span>' +
      '</span>' +
    '</button>' +
    '<div id="pmAvailBody" hidden></div>';
  document.getElementById('pmAvailToggle').addEventListener('click', _pmToggleAvail);
}

function _pmAvailSkeleton() {
  const widths = ['38%', '30%', '34%', '32%'];
  return '<div class="pm-avail-list">' + widths.map(function (w) {
    return '<div class="pm-avail-skrow"><span class="skeleton pm-avail-skline" style="width:' + w + '"></span><span class="skeleton pm-avail-skpill"></span></div>';
  }).join('') + '</div>';
}

function _pmToggleAvail() {
  const body = document.getElementById('pmAvailBody');
  const btn = document.getElementById('pmAvailToggle');
  if (!body || !btn) return;
  _pmAvailOpen = !_pmAvailOpen;
  btn.setAttribute('aria-expanded', _pmAvailOpen ? 'true' : 'false');
  const chev = btn.querySelector('.pm-collapse-chevron');
  if (chev) chev.innerHTML = _pmAvailOpen ? '&#9662;' : '&#9656;';
  const hint = btn.querySelector('.pm-collapse-hint');
  if (hint) hint.textContent = _pmAvailOpen ? 'Hide details' : 'Show details';
  body.hidden = !_pmAvailOpen;
  if (_pmAvailOpen && !body.dataset.loaded) {
    // Rows already rendered (some still loading): refresh softly so the
    // resolved leagues never blank back to a skeleton. First open loads.
    if (body.querySelector('.pm-avail-list')) _pmAvailRetry();
    else _pmLoadAvail();
  }
}

function _pmAvailRowHtml(r) {
  const league =
    '<span class="pm-avail-league"><span class="pm-avail-name">' + _pmEsc(r.name) + '</span>' +
    '<span class="pm-avail-sub">' + _pmEsc(r.sub) + '</span></span>';
  if (r.status === 'available') {
    return '<a class="pm-avail-row" href="' + r.href + '">' + league +
      '<span class="pm-avail-detail"></span>' +
      '<span class="pm-avail-status avail">Available</span>' +
      '<span class="pm-avail-action">Waivers &rsaquo;</span></a>';
  }
  if (r.status === 'rostered') {
    const detail = r.mine
      ? '<span class="pm-avail-owner"><b class="yours">Your team</b> - ' + _pmEsc(r.owner) + '</span> <span class="pm-avail-slot">' + _pmEsc(r.slot) + '</span>'
      : '<span class="pm-avail-owner"><b>' + _pmEsc(r.owner) + '</b></span> <span class="pm-avail-slot">' + _pmEsc(r.slot) + '</span>';
    return '<a class="pm-avail-row' + (r.mine ? ' mine' : '') + '" href="' + r.href + '">' + league +
      '<span class="pm-avail-detail">' + detail + '</span>' +
      '<span class="pm-avail-status rost">Rostered</span></a>';
  }
  // Not known yet: a loading row, not a value. The league name and format
  // are real; everything that would state a status stays skeleton.
  return '<div class="pm-avail-row loading" aria-label="Loading league">' + league +
    '<span class="pm-avail-detail"><span class="skeleton pm-avail-skline" style="width:90px"></span></span>' +
    '<span class="skeleton pm-avail-skpill"></span></div>';
}

function _pmAvailFailed(soft) {
  const body = document.getElementById('pmAvailBody');
  if (!body) return;
  _pmAvailStopPolling();
  if (soft && body.querySelector('.pm-avail-list')) {
    // A background re-check failed: keep the rows already on screen and
    // just offer the retry; never blank resolved leagues back to an error.
    _pmAvailShowRetry(body);
    return;
  }
  if (window.brErrorState) {
    window.brErrorState(body, 'Could not load availability.', function () { _pmAvailRetry(); }, { compact: true });
  } else {
    body.innerHTML = '<div class="pm-avail-error">Couldn\'t load availability. <button type="button" class="pm-avail-retry" onclick="_pmAvailRetry()">Retry</button></div>';
  }
}

function _pmAvailShowRetry(body) {
  if (body.querySelector('.pm-avail-retry')) return;
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'pm-avail-retry';
  btn.textContent = 'Retry unloaded leagues';
  btn.addEventListener('click', _pmAvailRetry);
  body.appendChild(btn);
}

function _pmAvailRetry() {
  _pmAvailPolls = 0;
  _pmLoadAvail(true);
}

function _pmAvailRender(entry) {
  const body = document.getElementById('pmAvailBody');
  if (!body) return;
  const rows = (entry.leagues || []).map(_pmAvailRowHtml).join('');
  const hasUnknown = (entry.leagues || []).some(function (r) { return r.status === 'unknown'; });
  body.innerHTML = '<div class="pm-avail-list">' + rows + '</div>';
  const note = document.getElementById('pmAvailNote');
  if (!hasUnknown) {
    _pmAvailStopPolling();
    body.dataset.loaded = '1';
    if (note) {
      note.textContent = _pmAvailSummaryText(entry.summary);
      note.classList.toggle('has-avail', !!(entry.summary && entry.summary.available > 0));
    }
    return;
  }
  // Some leagues still unknown: no summary value yet, and keep checking
  // while the poll budget lasts - the endpoint warms cold leagues in the
  // background, so unknowns resolve on their own.
  if (note) { note.textContent = 'Checking your leagues'; note.classList.remove('has-avail'); }
  if (_pmAvailPolls < _PM_AVAIL_MAX_POLLS) {
    _pmAvailStopPolling();
    const pid = _pmAvailPid;
    _pmAvailTimer = setTimeout(function () {
      _pmAvailTimer = null;
      if (_pmAvailPid !== pid) return;
      if (!document.getElementById('pmAvailBody')) return;
      _pmAvailPolls += 1;
      _pmLoadAvail(true);
    }, _PM_AVAIL_POLL_MS);
  } else {
    // Budget exhausted: surface the confirmed counts (floors, never an
    // "all" claim the unknowns could contradict) and hand over to Retry.
    if (note) note.textContent = _pmAvailSummaryText(entry.summary);
    _pmAvailShowRetry(body);
  }
}

function _pmLoadAvail(soft) {
  const body = document.getElementById('pmAvailBody');
  if (!body || !_pmAvailPid || _pmAvailLoading) return;
  const pid = _pmAvailPid;
  if (!soft) {
    _pmAvailStopPolling();
    _pmAvailPolls = 0;
    body.innerHTML = _pmAvailSkeleton();
  }
  _pmAvailLoading = true;
  _pmFetch('/api/player-availability?player_id=' + encodeURIComponent(pid), 15000)
    .then(function (r) { return r && r.ok ? r.json() : null; })
    .then(function (d) {
      _pmAvailLoading = false;
      if (_pmAvailPid !== pid) return; // modal moved on to another player
      const entry = d && d.ok && d.players ? d.players[pid] : null;
      if (!entry) { _pmAvailFailed(soft); return; }
      _pmAvailRender(entry);
    })
    .catch(function () {
      _pmAvailLoading = false;
      if (_pmAvailPid === pid) _pmAvailFailed(soft);
    });
}

function _pmLoadStartSitStrip(playerId, data, leagueId, platform, season) {
  // Slim one-line Start/Sit verdict at the top of the Overview. Only in a
  // league context where the endpoint can resolve the viewer's team; any
  // other state (hidden, failure) leaves the strip out entirely -- never a
  // placeholder or a fabricated verdict.
  var el = document.getElementById('pmStartSitStrip');
  if (!el) return;
  if (!leagueId) return;
  var pos = String((data && data.position) || '').toUpperCase();
  if (pos === 'PICK') return;
  var url = '/api/player-startsit-strip?platform=' + encodeURIComponent(platform || 'sleeper')
    + '&league_id=' + encodeURIComponent(leagueId)
    + '&season=' + encodeURIComponent(season || '')
    + '&player_id=' + encodeURIComponent(playerId);
  var ctrl = (typeof AbortController !== 'undefined') ? new AbortController() : null;
  var timer = ctrl ? setTimeout(function() { try { ctrl.abort(); } catch (e) {} }, 15000) : null;
  var _earlyStrip = _pmTakeEarlyJson(url);
  if (_earlyStrip && timer) { clearTimeout(timer); timer = null; }
  var _stripData = _earlyStrip || fetch(url, ctrl ? { signal: ctrl.signal } : undefined)
    .then(function(r) { return r.json(); });
  _stripData
    .then(function(d) {
      if (timer) clearTimeout(timer);
      if (!document.body.contains(el)) return;
      if (!d || d.state === 'hidden') return;
      function esc(s) {
        return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
      }
      function why(s) {
        // Numbers read bold in the compact strip; everything else is plain.
        return esc(s).replace(/(\d+(?:\.\d+)?)/g, '<b>$1</b>');
      }
      var link = '';
      if (d.compare) {
        var href = '/' + encodeURIComponent(platform || 'sleeper') + '/' + encodeURIComponent(season || '')
          + '/' + encodeURIComponent(leagueId) + '/waivers?tab=startsit&guest=' + encodeURIComponent(playerId);
        link = '<a class="pm-ss-link" href="' + href + '">Compare in Start/Sit ›</a>';
      }
      if (d.state === 'unavailable') {
        el.className = 'pm-ss-strip pm-ss-na';
        el.innerHTML = '<span class="pm-ss-text">' + esc(d.text || 'Start/sit unavailable') + '</span>' + link;
        el.hidden = false;
        return;
      }
      if (d.state !== 'ok') return;
      el.className = 'pm-ss-strip ' + (d.tone === 'start' ? 'pm-ss-start' : 'pm-ss-bench');
      // One line on desktop (Dec 20 spec): verdict, slot, then short
      // Score / Proj / matchup fragments inline, with the compare link
      // flush right. The strip is a single flex row; on small screens the
      // fragments wrap to a second line (see .pm-ss-frags media rule).
      // No pills, no filled box, and none of the reason's lineup-context
      // sentences. Fragment values are bolded via <b> after escaping, the
      // same treatment why() gives the reason fallback. Falls back to the
      // reason segments when an older payload carries no fragments.
      function fmt(n) { return String(Math.round(Number(n) * 100) / 100); }
      var frags = [];
      if (d.score != null) frags.push('Score <b>' + esc(fmt(d.score)) + '</b>');
      if (d.proj != null) frags.push('Proj <b>' + esc(fmt(d.proj)) + '</b>');
      if (d.def_rank && d.opp) frags.push(esc(d.opp) + ' <b>#' + esc(d.def_rank) + '</b> vs ' + esc(d.pos || '') + 's');
      var fragsHtml;
      if (frags.length) {
        fragsHtml = '<span class="pm-ss-frags">' + frags.map(function(f) { return '<span class="pm-ss-frag">' + f + '</span>'; }).join('<span class="pm-ss-dot">·</span>') + '</span>';
      } else {
        var _ssItems = [];
        String(d.reason || '').split(' · ').forEach(function(part) {
          if (part) _ssItems.push('<span class="pm-ss-frag">' + why(part) + '</span>');
        });
        fragsHtml = '<span class="pm-ss-frags">' + _ssItems.join('<span class="pm-ss-dot">·</span>') + '</span>';
      }
      el.innerHTML = '<span class="pm-ss-verdict">' + esc(d.verdict || '') + '</span>'
        + (d.slot ? '<span class="pm-ss-slot">' + esc(d.slot) + '</span>' : '')
        + fragsHtml
        + link;
      el.hidden = false;
    })
    .catch(function() { if (timer) clearTimeout(timer); });
}

function _pmLoadInLeague(playerId, data, leagueId, platform, season) {
  const el = document.getElementById('pmInLeague');
  if (!el) return;
  if (!leagueId) { el.hidden = true; return; }
  // Prefer folded-in data from player-details (saves 2 round-trips).
  // Fall back to standalone fetches when the keys are absent (e.g. cached
  // older response shape).
  // Bounded + session-cached JSON get (was a raw fetch with no timeout:
  // a stalled league-trades request hung the section forever). Same
  // contract as before: resolves the parsed payload, or null on failure.
  const jget = function (u) { return _pmSmallFetch('jget:' + u, u); };
  let tradesPromise, acqPromise;
  if (data && data.league_trades !== undefined && data.acquisition_events !== undefined) {
    tradesPromise = Promise.resolve(data.league_trades);
    acqPromise = Promise.resolve(data.acquisition_events);
  } else {
    // Standalone fetch path (the slim player-details payload always lands
    // here): show a loading skeleton in the section's own footprint while
    // the two fetches are in flight instead of a blank rail. The render
    // below replaces it; empty/failure end states are unchanged (the
    // ownership line only, or the section hides).
    el.innerHTML =
      '<hr class="pm-section-divider">' +
      '<div class="pm-section-header"><span class="pm-section-label">In this league</span></div>' +
      '<div class="pm-inleague-list">' +
      '<div class="pm-inleague-row"><span class="skeleton skeleton-line" style="display:block;width:72%;height:11px;border-radius:5px;"></span></div>' +
      '<div class="pm-inleague-row"><span class="skeleton skeleton-line" style="display:block;width:54%;height:11px;border-radius:5px;"></span></div>' +
      '</div>';
    el.hidden = false;
    const qs = '?platform=' + encodeURIComponent(platform) + '&league_id=' + encodeURIComponent(leagueId) +
      '&season=' + encodeURIComponent(season);
    const tradesUrl = '/api/player-league-trades/' + encodeURIComponent(playerId) + qs + '&limit=10';
    const acqUrl = '/api/player-acquisition/' + encodeURIComponent(playerId) + qs;
    tradesPromise = _pmTakeEarlyJson(tradesUrl) || jget(tradesUrl);
    acqPromise = _pmTakeEarlyJson(acqUrl) || jget(acqUrl);
  }

  Promise.all([tradesPromise, acqPromise]).then(function (res) {
    const tradesData = res[0] || {};
    const acqData = res[1] || {};
    const events = [];

    // Draft + waiver/FAAB add events (chronological base).
    // Date formatter: "Oct 15" from epoch ms timestamp.
    const fmtDate = function (ts) {
      if (!ts) return '';
      try {
        const d = new Date(Number(ts));
        if (isNaN(d.getTime())) return '';
        return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
      } catch (err) { return ''; }
    };
    (acqData.events || []).forEach(function (e) {
      const wkNum = (e.week != null) ? Number(e.week) : 0;
      const sortKey = Number(e.season || 0) * 100 + (e.kind === 'draft' ? 0 : wkNum);
      const dt = fmtDate(e.ts);
      const dtHtml = dt ? ' &middot; ' + escapeHtml(dt) : '';
      if (e.kind === 'draft') {
        let pickLbl = '';
        if (e.round && e.slot) pickLbl = e.round + '.' + (e.slot < 10 ? '0' + e.slot : e.slot);
        else if (e.pick_no) pickLbl = 'pick ' + e.pick_no;
        const by = e.team ? ' by ' + escapeHtml(e.team) : '';
        events.push({ cls: 'draft', sort: sortKey, text: 'Drafted' + (pickLbl ? ' ' + pickLbl : '') + by + dtHtml });
      } else {
        const wk = e.week ? ' &middot; Week ' + e.week : '';
        const faab = (e.faab != null && e.faab !== '') ? ' &middot; ' + e.faab + ' FAAB' : '';
        const by = e.team ? ' by ' + escapeHtml(e.team) : '';
        events.push({ cls: 'add', sort: sortKey, text: 'Added' + by + wk + dtHtml + faab });
      }
    });

    // Trade events.
    (tradesData.trades || []).forEach(function (t) {
      const wkNum = t.week ? Number(t.week) : 0;
      const sortKey = Number(t.season || season || 0) * 100 + wkNum;
      const wk = t.week ? ('Week ' + t.week) : (t.date || '');
      let who = '';
      if (typeof _pmNormalizeTradeSides === 'function') {
        const sides = _pmNormalizeTradeSides(t);
        if (sides && sides.a.team_name && sides.b.team_name) {
          who = ' (' + escapeHtml(sides.a.team_name) + ' &harr; ' + escapeHtml(sides.b.team_name) + ')';
        }
      }
      events.push({ cls: 'trade', sort: sortKey, text: 'Traded' + (wk ? ' &middot; ' + escapeHtml(wk) : '') + who });
    });

    events.sort(function (a, b) { return (a.sort || 0) - (b.sort || 0); });

    // Current ownership as the final, most-recent line.
    if (data && data.fantasy_team) {
      events.push({ cls: 'now', sort: Infinity, text: 'Now on <b>' + escapeHtml(data.fantasy_team) + '</b>' });
    }
    _pmRenderInLeague(el, events);
  });
}

function _pmRecentFormSkeleton() {
  // Loading placeholder in the real card's exact footprint: same divider,
  // header, and column structure (value line, 64px track, week line,
  // opponent line), with muted shimmer bars at plausible heights. The
  // pm-recent-skel-* sizes in dashboard.css mirror the real text line
  // boxes, so swapping in the real graph does not move anything.
  const heights = [58, 84, 44, 96, 68];
  const cols = heights.map(h =>
    '<div class="pm-recent-col">'
    + '<span class="skeleton pm-recent-skel-val"></span>'
    + `<div class="pm-recent-track"><div class="skeleton pm-recent-skel-bar" style="height:${h}%"></div></div>`
    + '<span class="skeleton pm-recent-skel-wk"></span>'
    + '<span class="skeleton pm-recent-skel-opp"></span>'
    + '</div>').join('');
  return '<hr class="pm-section-divider">'
    + '<div class="pm-section-header"><span class="skeleton pm-recent-skel-label"></span>'
    + '<span class="skeleton pm-recent-skel-cap"></span></div>'
    + `<div class="pm-recent-bars">${cols}</div>`;
}

function _pmRecentGameTip(g, oppText) {
  // Plain-text form of one Recent Form game, retained as the column's
  // aria-label and no-JS tooltip fallback. Segments are omitted when
  // their data is absent OR all zero (a back with pass_att 0 in his
  // stat line must not read "Pass 0 att, 0 yd"); nothing is invented
  // (there is no completions field, so passing shows attempts only).
  // TD, INT and fumble segments appear only when greater than zero.
  // Receiving uses labeled counts ("2 rec, 4 tgt"), never a fraction.
  // Snap/target share are deliberately not part of this feature.
  var s = (g && g.stats) || {};
  var parts = [];
  var header = 'Week ' + (g && g.week != null ? g.week : '');
  if (oppText) header += ' ' + oppText;
  parts.push(header);
  var pts = Number(g && g.fantasy_pts) || 0;
  parts.push(pts.toFixed(1) + ' pts');
  if (s.pass_att != null && Number(s.pass_att) > 0) {
    var passBits = [s.pass_att + ' att'];
    if (s.pass_yd != null) passBits.push(s.pass_yd + ' yd');
    var passStr = 'Pass ' + passBits.join(', ');
    if (s.pass_td != null && Number(s.pass_td) > 0) passStr += ', ' + s.pass_td + ' TD';
    if (s.pass_int != null && Number(s.pass_int) > 0) passStr += ', ' + s.pass_int + ' INT';
    parts.push(passStr);
  }
  if (s.rush_att != null && Number(s.rush_att) > 0) {
    var rushBits = [s.rush_att + ' att'];
    if (s.rush_yd != null) rushBits.push(s.rush_yd + ' yd');
    var rushStr = 'Rush ' + rushBits.join(', ');
    if (s.rush_td != null && Number(s.rush_td) > 0) rushStr += ', ' + s.rush_td + ' TD';
    parts.push(rushStr);
  }
  if ((s.rec != null && Number(s.rec) > 0)
      || (s.rec_tgt != null && Number(s.rec_tgt) > 0)) {
    var recBits = [];
    if (s.rec != null) recBits.push(s.rec + ' rec');
    if (s.rec_tgt != null) recBits.push(s.rec_tgt + ' tgt');
    if (s.rec_yd != null) recBits.push(s.rec_yd + ' yd');
    var recStr = 'Rec ' + recBits.join(', ');
    if (s.rec_td != null && Number(s.rec_td) > 0) recStr += ', ' + s.rec_td + ' TD';
    parts.push(recStr);
  }
  if (s.fum_lost != null && Number(s.fum_lost) > 0) parts.push(s.fum_lost + ' fum lost');
  return parts.join(' · ');
}

function _pmRecentGameRows(g) {
  // Structured stat rows for the Recent Form hover card. The order and
  // activity gates mirror the plain-text line above, but the rendered
  // card uses labeled values joined by middle dots.
  var s = (g && g.stats) || {};
  var rows = [];
  if (s.pass_att != null && Number(s.pass_att) > 0) {
    var passBits = [s.pass_att + ' att'];
    if (s.pass_yd != null) passBits.push(s.pass_yd + ' yd');
    if (s.pass_td != null && Number(s.pass_td) > 0) passBits.push(s.pass_td + ' TD');
    if (s.pass_int != null && Number(s.pass_int) > 0) passBits.push(s.pass_int + ' INT');
    rows.push(['Pass', passBits.join(' · ')]);
  }
  if (s.rush_att != null && Number(s.rush_att) > 0) {
    var rushBits = [s.rush_att + ' att'];
    if (s.rush_yd != null) rushBits.push(s.rush_yd + ' yd');
    if (s.rush_td != null && Number(s.rush_td) > 0) rushBits.push(s.rush_td + ' TD');
    rows.push(['Rush', rushBits.join(' · ')]);
  }
  if ((s.rec != null && Number(s.rec) > 0)
      || (s.rec_tgt != null && Number(s.rec_tgt) > 0)) {
    var recBits = [];
    if (s.rec != null) recBits.push(s.rec + ' rec');
    if (s.rec_tgt != null) recBits.push(s.rec_tgt + ' tgt');
    if (s.rec_yd != null) recBits.push(s.rec_yd + ' yd');
    if (s.rec_td != null && Number(s.rec_td) > 0) recBits.push(s.rec_td + ' TD');
    rows.push(['Rec', recBits.join(' · ')]);
  }
  return rows;
}

function _pmRecentGameCard(g, oppText, recentAvg) {
  // Data consumed by the shared tooltip positioner's card renderer.
  // Only box-score fields are used; the payload's adv fields (snap and
  // target share) are intentionally excluded from this surface.
  var s = (g && g.stats) || {};
  var header = 'Week ' + (g && g.week != null ? g.week : '');
  if (oppText) header += ' · ' + oppText;
  var avg = Number(recentAvg);
  return {
    header: header,
    points: (Number(g && g.fantasy_pts) || 0).toFixed(1),
    pointsUnit: 'pts',
    rows: _pmRecentGameRows(g),
    note: (s.fum_lost != null && Number(s.fum_lost) > 0)
      ? 'Fum lost ' + s.fum_lost : '',
    footer: isFinite(avg) ? 'Recent avg ' + avg.toFixed(1) : ''
  };
}
function _pmRecentOppText(g) {
  // Opponent for one game, from the game-log payload ("@LV" away, "LV"
  // home), in the modal schedule convention: "@ LV" away, "vs LV" home.
  // Empty when the payload has no opponent for the game.
  const _raw = String((g && g.opponent) || '').trim();
  if (!_raw || _raw === 'BYE') return '';
  return _raw.charAt(0) === '@' ? '@ ' + _raw.slice(1) : 'vs ' + _raw;
}

function _pmRecentSummary(games) {
  // Summary stats over exactly the games the Recent Form bars render
  // (the caller's last-5 slice of real games). Nothing is fetched or
  // invented here: every number derives from those games' fantasy_pts,
  // and the high and low keep their week and opponent. First game wins
  // a tie, matching the bars' first-max green treatment.
  const list = Array.isArray(games) ? games : [];
  if (!list.length) return null;
  const pts = list.map(g => Number(g.fantasy_pts) || 0);
  const total = pts.reduce((sum, v) => sum + v, 0);
  const sorted = pts.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  let high = list[0], low = list[0];
  list.forEach(g => {
    if ((Number(g.fantasy_pts) || 0) > (Number(high.fantasy_pts) || 0)) high = g;
    if ((Number(g.fantasy_pts) || 0) < (Number(low.fantasy_pts) || 0)) low = g;
  });
  const _game = g => ({
    pts: Number(g.fantasy_pts) || 0,
    week: g.week != null ? g.week : '',
    opp: _pmRecentOppText(g)
  });
  return {
    count: list.length,
    avg: total / list.length,
    total: total,
    median: median,
    high: _game(high),
    low: _game(low)
  };
}

function _pmRecentSummaryGameLabel(kind, game) {
  // "High, W13 vs JAX" / "Low, W11 vs NO": comma joins, no em dashes.
  return kind + ', W' + game.week + (game.opp ? ' ' + game.opp : '');
}

function _pmRecentSummaryTip(summary) {
  // Plain-text form of the header stats summary, used as the cluster's
  // aria-label and no-JS tooltip fallback.
  if (!summary) return '';
  return 'Last ' + summary.count + ' games: '
    + 'Total ' + summary.total.toFixed(1) + ' pts, '
    + 'Median ' + summary.median.toFixed(1) + ' pts, '
    + _pmRecentSummaryGameLabel('High', summary.high) + ': ' + summary.high.pts.toFixed(1) + ' pts, '
    + _pmRecentSummaryGameLabel('Low', summary.low) + ': ' + summary.low.pts.toFixed(1) + ' pts';
}

function _pmRecentSummaryCard(summary) {
  // Data consumed by the shared tooltip positioner's card renderer
  // (summary variant): a title, Total and Median rows, a separator,
  // then the High and Low rows with week and opponent. Nothing else.
  if (!summary) return null;
  return {
    header: 'LAST ' + summary.count + ' GAMES',
    summary: true,
    rows: [
      ['Total', summary.total.toFixed(1) + ' pts'],
      ['Median', summary.median.toFixed(1) + ' pts'],
      ['__sep__'],
      [_pmRecentSummaryGameLabel('High', summary.high), summary.high.pts.toFixed(1) + ' pts'],
      [_pmRecentSummaryGameLabel('Low', summary.low), summary.low.pts.toFixed(1) + ' pts']
    ]
  };
}

function _pmLoadRecentForm(playerId, season, pos) {
  // Recent Form bars on the Overview: the player's last 5 real games of the
  // current season, oldest to newest. Bars only (no trend line, per spec).
  // The card stays hidden when there are no real games to show.
  const el = document.getElementById('pmRecentForm');
  if (!el) return;
  // Skeleton up front in the card's footprint; the real bars replace it
  // when the logs land. No-data and failure paths re-hide the card below.
  el.innerHTML = _pmRecentFormSkeleton();
  el.hidden = false;
  let _barsRendered = false;
  // Same URL construction as the Stats tab's game-logs URL, but against
  // the lightweight recent-form endpoint (current season only).
  const pathParts = window.location.pathname.split('/').filter(p => p);
  const _platform = pathParts[0] || 'sleeper';
  const _season = pathParts[1] || season || new Date().getFullYear();
  const _leagueId = pathParts[2] || null;
  const _lt = (typeof brLeagueType === 'function') ? brLeagueType() : '';
  const _ls = (typeof brLeagueSize === 'function') ? brLeagueSize() : '';
  let rfUrl = `/api/player-recent-form/${encodeURIComponent(playerId)}?season=${_season}&league_type=${_lt}&league_size=${_ls}`;
  if (_leagueId) rfUrl += `&league_id=${_leagueId}&platform=${_platform}`;
  // One quiet retry: a single timeout or bad response used to hide the
  // card for the whole modal visit. The retry is always a fresh bounded
  // fetch, never the consumed early promise.
  const _rfAttempt = () => _pmFetch(rfUrl, 15000)
    .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); });
  const _rfEarly = _pmTakeEarlyResponse(rfUrl);
  const _rfFirst = _rfEarly
    ? _rfEarly.then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
    : _rfAttempt();
  _rfFirst
    .catch(() => _rfAttempt())
    .then(data => {
      // Stale-render guards, same as the neighboring lazy loaders: the
      // element must still be in the DOM and still belong to this player.
      if (!document.body.contains(el)) return;
      if (el.dataset.pid !== String(playerId)) return;
      const logsByYear = (data && data.game_logs_by_year) || {};
      let logs = logsByYear[_season] || logsByYear[String(_season)] || null;
      if (!Array.isArray(logs)) {
        const keys = Object.keys(logsByYear);
        if (keys.length === 1) logs = logsByYear[keys[0]];
      }
      if (!Array.isArray(logs) || !logs.length) { el.hidden = true; return; }
      // Real games only, same filter semantics as _buildStatsHTML (no byes,
      // no projections, box-score stats present) plus scored fantasy points.
      const real = logs.filter(g => {
        if (!g || g.is_bye || g.is_projection) return false;
        if (g.fantasy_pts == null) return false;
        const s = g.stats || {};
        return s.pass_yd != null || s.rush_att != null || s.rec != null || s.rec_tgt != null;
      }).slice().sort((a, b) => (Number(a.week) || 0) - (Number(b.week) || 0));
      if (!real.length) { el.hidden = true; return; }
      const shown = real.slice(-5);
      const _recentAvg = shown.reduce((sum, g) => sum + (Number(g.fantasy_pts) || 0), 0) / shown.length;
      const max = Math.max.apply(null, shown.map(g => Number(g.fantasy_pts) || 0));
      let _bestUsed = false;
      const cols = shown.map(g => {
        const pts = Number(g.fantasy_pts) || 0;
        const h = max > 0 ? Math.max(6, Math.round(pts / max * 100)) : 6;
        const _best = max > 0 && pts === max && !_bestUsed;
        if (_best) _bestUsed = true;
        // Opponent per game, shared with the header summary so the bars
        // and the summary can never disagree. The span stays (empty)
        // when the payload has no opponent for a game, so every column
        // keeps the same structure.
        const _opp = _pmRecentOppText(g);
        const _tip = _pmEsc(_pmRecentGameTip(g, _opp));
        const _card = _pmEsc(JSON.stringify(_pmRecentGameCard(g, _opp, _recentAvg)));
        return '<div class="pm-recent-col" tabindex="0" data-tooltip="' + _tip + '" data-tooltip-card="' + _card + '" aria-label="' + _tip + '">'
          + `<span class="pm-recent-val${_best ? ' pm-recent-val-best' : ''}">${pts.toFixed(1)}</span>`
          + `<div class="pm-recent-track"><div class="pm-recent-bar${_best ? ' pm-recent-bar-best' : ''}" style="height:${h}%"></div></div>`
          + `<span class="pm-recent-wk">W${g.week != null ? g.week : ''}</span>`
          + `<span class="pm-recent-opp">${_pmEsc(_opp)}</span>`
          + '</div>';
      }).join('');
      // Header stats cluster: replaces the old right-side caption.
      // One hover / tap / focus target for the whole cluster, carrying
      // the summary card payload for the shared tooltip positioner; the
      // bars keep their own per-game tooltips below.
      const _summary = _pmRecentSummary(shown);
      const _sumTip = _pmEsc(_pmRecentSummaryTip(_summary));
      const _sumCard = _pmEsc(JSON.stringify(_pmRecentSummaryCard(_summary)));
      const _statsHtml = '<div class="pm-recent-stats" tabindex="0" data-tooltip="' + _sumTip + '" data-tooltip-card="' + _sumCard + '" aria-label="' + _sumTip + '">'
        + '<span class="pm-recent-stat"><span>L' + _summary.count + ' avg</span><b>' + _summary.avg.toFixed(1) + '</b></span>'
        + '<span class="pm-recent-stat-div"></span>'
        + '<span class="pm-recent-stat"><span>High</span><b class="pm-recent-stat-best">' + _summary.high.pts.toFixed(1) + '</b></span>'
        + '<span class="pm-recent-stat-div"></span>'
        + '<span class="pm-recent-stat"><span>Low</span><b>' + _summary.low.pts.toFixed(1) + '</b></span>'
        + '</div>';
      el.innerHTML = '<hr class="pm-section-divider">'
        + '<div class="pm-section-header"><span class="pm-section-label">Recent form</span>'
        + _statsHtml + '</div>'
        + `<div class="pm-recent-bars">${cols}</div>`;
      el.hidden = false;
      _barsRendered = true;

      // Overview rail Role card: season target share / snap share plus the
      // position's production lines, aggregated from these same game logs
      // (the Stats tab's own per-game adv + box-score stats). Target share
      // is the totals ratio (player targets over the team targets implied
      // by each week's share), the same basis as the Team tab. Production
      // rows are position-aware: RBs lead with Rushing (Receiving under
      // it), QBs with Passing, WR/TE with Receiving. Each row renders
      // only when its data exists; the card stays hidden when none do.
      const roleEl = document.getElementById('pmOvRole');
      if (roleEl) {
        const _pos = String(pos || '').toUpperCase();
        const _nv = (v) => { const n = Number(v); return (v != null && isFinite(n)) ? n : null; };
        let _tsTeam = 0, _tsMine = 0, _snapSum = 0, _snapN = 0;
        let _rec = 0, _recYd = 0, _recTd = 0, _recGames = 0;
        let _rush = 0, _rushYd = 0, _rushTd = 0, _rushGames = 0;
        let _passYd = 0, _passTd = 0, _passInt = 0, _passGames = 0;
        real.forEach(g => {
          const s = g.stats || {}, a = g.adv || {};
          const tgt = _nv(s.rec_tgt), ts = _nv(a.target_share);
          if (tgt != null && ts != null && ts > 0) { _tsMine += tgt; _tsTeam += tgt / (ts / 100); }
          const sp = _nv(a.snap_pct);
          if (sp != null) { _snapSum += sp; _snapN++; }
          if (s.rec != null || s.rec_yd != null || s.rec_td != null) {
            _recGames++;
            _rec += _nv(s.rec) || 0; _recYd += _nv(s.rec_yd) || 0; _recTd += _nv(s.rec_td) || 0;
          }
          if (s.rush_att != null || s.rush_yd != null || s.rush_td != null) {
            _rushGames++;
            _rush += _nv(s.rush_att) || 0; _rushYd += _nv(s.rush_yd) || 0; _rushTd += _nv(s.rush_td) || 0;
          }
          if (s.pass_yd != null || s.pass_td != null) {
            _passGames++;
            _passYd += _nv(s.pass_yd) || 0; _passTd += _nv(s.pass_td) || 0; _passInt += _nv(s.pass_int) || 0;
          }
        });
        const _roleRows = [];
        const _shareBar = (v) => {
          const n = Math.max(0, Math.min(100, Number(v) || 0));
          const c = n >= 60 ? '#10b981' : n >= 25 ? '#3b82f6' : '#f59e0b';
          return `<div class="pm-ov-sharebar"><i style="width:${n.toFixed(1)}%;background:${c}"></i></div>`;
        };
        if (_tsTeam > 0) {
          const _tsPct = _tsMine / _tsTeam * 100;
          _roleRows.push(`<div class="pm-ov-kv"><span>Target share</span><b>${_tsPct.toFixed(1)}%</b></div>`);
          _roleRows.push(_shareBar(_tsPct));
        }
        if (_snapN) {
          const _snapPct = _snapSum / _snapN;
          _roleRows.push(`<div class="pm-ov-kv"><span>Snap share</span><b>${_snapPct.toFixed(1)}%</b></div>`);
          _roleRows.push(_shareBar(_snapPct));
        }
        // Position-dependent usage line, from these same game logs: RBs
        // live on touches, QBs on pass attempts. WR/TE usage is the target
        // share above, so they get no extra row.
        if (_pos === 'RB') {
          let _tch = 0, _tchG = 0;
          real.forEach(g => {
            const s = g.stats || {};
            if (s.rush_att != null || s.rec_tgt != null) { _tchG++; _tch += (_nv(s.rush_att) || 0) + (_nv(s.rec_tgt) || 0); }
          });
          if (_tchG) _roleRows.push(`<div class="pm-ov-kv"><span>Touches / game</span><b>${(_tch / _tchG).toFixed(1)}</b></div>`);
        } else if (_pos === 'QB') {
          let _pa = 0, _paG = 0;
          real.forEach(g => {
            const s = g.stats || {};
            if (s.pass_att != null) { _paG++; _pa += _nv(s.pass_att) || 0; }
          });
          if (_paG) _roleRows.push(`<div class="pm-ov-kv"><span>Pass att / game</span><b>${(_pa / _paG).toFixed(1)}</b></div>`);
        }
        const _recRow = _recGames ? `<div class="pm-ov-kv"><span>Receiving</span><b>${_rec} / ${_recYd} / ${_recTd}</b></div>` : '';
        const _rushRow = _rushGames ? `<div class="pm-ov-kv"><span>Rushing</span><b>${_rush} / ${_rushYd} / ${_rushTd}</b></div>` : '';
        const _passRow = _passGames ? `<div class="pm-ov-kv"><span>Passing</span><b>${_passYd.toLocaleString('en-US')} / ${_passTd} / ${_passInt}</b></div>` : '';
        if (_pos === 'RB') {
          if (_rushRow) _roleRows.push(_rushRow);
          if (_recRow) _roleRows.push(_recRow);
        } else if (_pos === 'QB') {
          if (_passRow) _roleRows.push(_passRow);
          if (_rushRow) _roleRows.push(_rushRow);
        } else if (_recRow) {
          _roleRows.push(_recRow);
        }
        if (_roleRows.length) {
          roleEl.innerHTML = `<div class="pm-section-header"><span class="pm-section-label">Role${_season ? ' · ' + _pmEsc(String(_season)) : ''}</span></div>` + _roleRows.join('');
          roleEl.hidden = false;
        }
      }
    })
    .catch(() => { /* card stays hidden on failure: drop the skeleton */
      if (!_barsRendered) el.hidden = true;
    });
}

function pmInjectContextActions(playerId, playerName, data, leagueId, platform, season) {
  const modal = document.getElementById('playerModal');
  if (!modal) return;

  const slug = pmSlugify(playerName);
  const pid = encodeURIComponent(playerId);

  // ── Ownership state ────────────────────────────────────────────────────────
  // "Your player" vs "another manager's" is decided by comparing the player's
  // roster id (from the details API) with the signed-in viewer's roster
  // (window._viewerRid, set on every page). No league context => no roster data,
  // so the actions fall back to the platform-neutral set.
  const hasLeague = !!leagueId;
  const rosterId = (data && data.fantasy_roster_id != null) ? String(data.fantasy_roster_id) : '';
  const viewerRid = (window._viewerRid != null && window._viewerRid !== '') ? String(window._viewerRid) : '';
  const isFreeAgent = hasLeague && !(data && data.fantasy_team) && !(data && data.ownership_unknown);
  const isMine = hasLeague && !!rosterId && !!viewerRid && rosterId === viewerRid;
  const isOther = hasLeague && !!(data && data.fantasy_team) && !isMine;

  const compareAction = {
    label: 'Compare',
    run: function () { if (typeof openCompareSearch === 'function') openCompareSearch(data); },
  };
  const watchAction = {
    label: 'Watch',
    run: function () {
      if (typeof _toggleWatchlist !== 'function') return;
      _toggleWatchlist({ player_id: playerId, name: playerName || '', position: (data && data.position) || '' });
      const _wlBtn = document.getElementById('playerModalWatchlistBtn');
      if (_wlBtn && typeof _updateWatchlistBtn === 'function') _updateWatchlistBtn(_wlBtn, playerId);
    },
  };

  let actions;
  if (isMine) {
    actions = [
      { label: 'Start / Sit', href: pmLeaguePath('/waivers') + '?tab=startsit' },
      compareAction,
      { label: 'Explore Trade Away', href: pmLeaguePath('/trade') + '?b=' + pid },
    ];
  } else if (isOther) {
    actions = [
      { label: 'Trade For', href: pmLeaguePath('/trade') + '?a=' + pid },
      compareAction,
      { label: 'View Team', run: function () {
          if (typeof openTeamModal === 'function' && rosterId) openTeamModal(rosterId, (data && data.fantasy_team) || '');
        } },
    ];
  } else if (isFreeAgent) {
    actions = [
      { label: 'Waiver Analysis', href: pmLeaguePath('/waivers') + '?a=' + pid },
      compareAction,
      watchAction,
    ];
  } else {
    // No league context.
    actions = [
      compareAction,
      { label: 'Recent Trades', run: function () { pmSwitchTab('trades'); } },
      watchAction,
    ];
  }
  if (slug) {
    actions.push({ label: 'Full Analysis', href: '/player/' + slug + '/trade-value' });
  }

  let wrap = document.getElementById('pmContextActions');
  if (!wrap) {
    wrap = document.createElement('div');
    wrap.id = 'pmContextActions';
    wrap.className = 'pm-actions-menu';
    const closeBtn = modal.querySelector('.player-modal-close');
    if (closeBtn && closeBtn.parentNode) {
      closeBtn.parentNode.insertBefore(wrap, closeBtn);
    } else {
      const tabBar = document.getElementById('pmTabBar');
      if (tabBar) tabBar.parentNode.insertBefore(wrap, tabBar);
      else modal.querySelector('.player-modal-header').after(wrap);
    }
  }

  wrap.textContent = '';
  const trigger = document.createElement('button');
  trigger.type = 'button';
  trigger.className = 'player-modal-page-btn pm-actions-trigger';
  trigger.id = 'pmActionsTrigger';
  trigger.setAttribute('aria-haspopup', 'menu');
  trigger.setAttribute('aria-expanded', 'false');
  trigger.setAttribute('aria-controls', 'pmActionsMenu');
  trigger.setAttribute('aria-label', 'Player actions');
  trigger.title = 'Player actions';
  trigger.appendChild(document.createTextNode('Actions'));
  const chevron = document.createElement('span');
  chevron.className = 'pm-actions-chevron';
  chevron.setAttribute('aria-hidden', 'true');
  trigger.appendChild(chevron);

  const menu = document.createElement('div');
  menu.id = 'pmActionsMenu';
  menu.className = 'pm-actions-dropdown';
  menu.setAttribute('role', 'menu');
  menu.hidden = true;

  actions.forEach(function (a) {
    let el;
    if (a.href) {
      el = document.createElement('a');
      el.href = a.href;
    } else {
      el = document.createElement('button');
      el.type = 'button';
    }
    el.className = 'pm-actions-item';
    el.setAttribute('role', 'menuitem');
    el.textContent = a.label;
    el.addEventListener('click', function () {
      pmCloseActionsMenu(wrap);
      if (typeof a.run === 'function') a.run();
    });
    menu.appendChild(el);
  });

  wrap.appendChild(trigger);
  wrap.appendChild(menu);

  if (!wrap._pmWired) {
    wrap._pmWired = true;
    wrap.addEventListener('click', function (e) {
      if (!e.target.closest('.pm-actions-trigger')) return;
      e.preventDefault();
      e.stopPropagation();
      pmToggleActionsMenu(wrap);
    });
    const overlay = modal.closest('.player-modal-overlay') || modal;
    overlay.addEventListener('click', function (e) {
      if (!wrap.contains(e.target)) pmCloseActionsMenu(wrap);
    });
    overlay.addEventListener('keydown', function (e) {
      if (e.key !== 'Escape') return;
      const openMenu = wrap.querySelector('.pm-actions-dropdown');
      if (!openMenu || openMenu.hidden) return;
      e.preventDefault();
      e.stopPropagation();
      pmCloseActionsMenu(wrap);
      const t = wrap.querySelector('.pm-actions-trigger');
      if (t) t.focus();
    });
  }
}

// ── Watchlist note editing on the Overview tab ───────────────────────────────
// Renders the saved note with an Edit button (or "+ Add note" when empty);
// the editor commits through _wlSetNote (app.js), which updates localStorage
// and mirrors to /api/watchlist/note when signed in. Clearing the text
// deletes the note.
function _pmWlNoteItem(playerId) {
  try {
    if (typeof _getWatchlist !== 'function') return null;
    return _getWatchlist().find(function (p) { return String(p.player_id) === String(playerId); }) || null;
  } catch (e) { return null; }
}

function _pmWlNoteHtml(playerId) {
  var item = _pmWlNoteItem(playerId);
  var note = item && item.note ? String(item.note).trim() : '';
  var pid = escapeHtml(String(playerId));
  var inner = note
    ? '<span class="pm-wl-note-star" aria-hidden="true">&#9733;</span>' +
      '<span class="pm-wl-note-text">' + escapeHtml(note) + '</span>' +
      '<button type="button" class="pm-wl-note-edit" data-pm-note="' + pid + '">Edit</button>'
    : '<button type="button" class="pm-wl-note-add" data-pm-note="' + pid + '">+ Add note</button>';
  return '<div class="pm-wl-note" id="pmWlNote">' + inner + '</div>';
}

// Swap the note area for an inline editor. Enter/blur commits, Esc cancels.
// The Escape branch stops propagation so the modal's own Escape-to-close
// handler does not fire while canceling an edit.
function _pmWlNoteEdit(playerId) {
  var wrap = document.getElementById('pmWlNote');
  if (!wrap) return;
  var item = _pmWlNoteItem(playerId);
  var current = item && item.note ? String(item.note) : '';
  wrap.innerHTML = '<input type="text" class="pm-wl-note-input" maxlength="500" ' +
    'placeholder="Add a note…" aria-label="Watchlist note">';
  var input = wrap.querySelector('input');
  input.value = current;
  input.focus();
  input.select();
  var done = false;
  function finish(save) {
    if (done) return;
    done = true;
    if (save && typeof _wlSetNote === 'function' && input.value.trim() !== current.trim()) {
      _wlSetNote(String(playerId), input.value.trim());
    }
    // Re-render from storage so the area always reflects the saved state.
    wrap.outerHTML = _pmWlNoteHtml(playerId);
  }
  input.addEventListener('keydown', function (ev) {
    if (ev.key === 'Enter') { ev.preventDefault(); ev.stopPropagation(); finish(true); }
    else if (ev.key === 'Escape') { ev.preventDefault(); ev.stopPropagation(); finish(false); }
  });
  input.addEventListener('blur', function () { finish(true); });
}

document.addEventListener('click', function (e) {
  var btn = e.target && e.target.closest ? e.target.closest('[data-pm-note]') : null;
  if (!btn) return;
  e.preventDefault();
  e.stopPropagation();
  _pmWlNoteEdit(btn.getAttribute('data-pm-note'));
});

// ── NFL Rankings tab (defenses) ─────────────────────────────────────────────
// Same .nt-* grammar as the /nfl-teams page: ranked rows with a percentile
// bar and rank badge, then the Defense vs Position block with that page's
// ease coloring. Data comes from /api/player-def-rankings/<team>.
function _pmDefRankBadge(rank) {
  if (!rank) return '<span class="nt-rbadge">N/A</span>';
  const tier = rank <= 10 ? ' nt-tier-g' : (rank >= 23 ? ' nt-tier-b' : '');
  return '<span class="nt-rbadge' + tier + '">#' + rank + '</span>';
}

function _pmRenderDefRankings(j, team, season) {
  const EASE_FG = { 1: '#22c55e', 2: '#84cc16', 3: '#f59e0b', 4: '#ef4444' };
  const EASE_BG = { 1: '#22c55e18', 2: '#84cc1618', 3: '#f59e0b18', 4: '#ef444418' };
  const easeTier = (rank, total) => {
    if (!rank || !total) return 0;
    const pct = rank / total;
    return pct <= 0.25 ? 1 : pct <= 0.50 ? 2 : pct <= 0.75 ? 3 : 4;
  };
  const rows = [
    ['Points Allowed / Game', j.metrics && j.metrics.pts_allow_pg],
    ['Yards Allowed / Game', j.metrics && j.metrics.yds_allow_pg],
    ['Sacks', j.metrics && j.metrics.sacks],
    ['Takeaways', j.metrics && j.metrics.takeaways],
  ];
  let h = '<section class="nt-psec"><h3>Team Defense</h3>';
  rows.forEach(([label, m]) => {
    m = m || {};
    const w = m.rank ? Math.max(4, Math.round((33 - m.rank) / 32 * 100)) : 4;
    const val = m.value != null ? Number(m.value).toFixed(1) : 'N/A';
    h += '<div class="nt-erow"><div class="nt-elab">' + label
      + '<span class="nt-eval">' + val + '</span></div>'
      + '<div class="nt-bar"><i style="width:' + w + '%"></i></div>'
      + '<div class="nt-erk">' + _pmDefRankBadge(m.rank) + '</div></div>';
  });
  h += '<p class="nt-fine">Season to date · ' + (j.games || 0) + ' games · Ranks out of 32.</p></section>';
  const vp = j.vs_position || {};
  let cells = '';
  ['QB', 'RB', 'WR', 'TE'].forEach(p => {
    const c = vp[p];
    if (!c || c.fpts_ppr_pg == null) return;
    const tier = easeTier(c.rank, c.total);
    const fg = tier ? EASE_FG[tier] : 'inherit';
    const bg = tier ? EASE_BG[tier] : null;
    const badge = c.rank
      ? '<span class="nt-rbadge"' + (bg ? ' style="background:' + bg + ';color:' + fg + '"' : '') + '>#' + c.rank + '</span>'
      : '';
    cells += '<div class="nt-def4cell"><div class="nt-def4pos">vs ' + p + '</div>'
      + '<div class="nt-def4val"><b style="color:' + fg + '">' + Number(c.fpts_ppr_pg).toFixed(1) + '</b></div>'
      + '<div class="nt-fine">FPTS/G</div><div>' + badge + '</div></div>';
  });
  h += '<section class="nt-psec"><h3>Defense vs Position</h3>';
  if (cells) {
    h += '<div class="nt-def4">' + cells + '</div>'
      + '<p class="nt-fine">Fantasy points allowed per game (PPR). Rank 1 = most allowed = easiest matchup. Only completed games count.</p>';
  } else {
    h += '<p class="nt-fine">Defensive matchup data is not available for this team and season.</p>';
  }
  h += '</section>';
  h += '<a class="pm-nfl-link" href="/nfl-teams?team=' + encodeURIComponent(team)
    + '&season=' + encodeURIComponent(season) + '">Open ' + team + ' on NFL Team Rankings</a>';
  return h;
}

// ── Player Modal Tab Switching (global) ──────────────────────────────────────
function pmSwitchTab(tab, clickEvent) {
  // A few dashboard surfaces use delegated player-row click handlers. Keep a
  // tab click inside the existing dialog so it cannot bubble into one of those
  // handlers and invoke openPlayerModal a second time.
  if (clickEvent && typeof clickEvent.stopPropagation === 'function') clickEvent.stopPropagation();
  // Don't switch to disabled tabs
  const targetBtn = document.querySelector('.pm-tab[data-tab="' + tab + '"]');
  if (targetBtn && (targetBtn.disabled || targetBtn.classList.contains('pm-tab-disabled'))) return;
  const pmBtns = Array.from(document.querySelectorAll('.pm-tab[data-tab]'));
  const pmOldIdx = pmBtns.findIndex(t => t.classList.contains('active'));
  const pmNewIdx = pmBtns.findIndex(t => t.getAttribute('data-tab') === tab);
  document.querySelectorAll('.pm-panel').forEach(p => p.classList.remove('pm-panel-active'));
  document.querySelectorAll('.pm-tab').forEach(t => {
    t.classList.remove('active');
    t.setAttribute('aria-selected', 'false');
  });
  const panel = document.getElementById('pm-panel-' + tab);
  const btn = document.querySelector('.pm-tab[data-tab="' + tab + '"]');
  if (panel) {
    panel.classList.add('pm-panel-active');
    if (window.brAnimateTabPanel) window.brAnimateTabPanel(panel, pmNewIdx - pmOldIdx);
  }
  if (btn) {
    btn.classList.add('active');
    btn.setAttribute('aria-selected', 'true');
  }
  // Value History chart: the SVG measures its container at draw time. If
  // the modal first opened on another tab, the Overview panel was
  // display:none then and the chart was drawn at a fallback width; a tab
  // switch is not a window resize, so redraw now that the panel is active
  // and the container has its real width. No-op when the player has no
  // chart (the redraw hook is only set by a successful BRValueChart draw).
  if (tab === 'overview') {
    requestAnimationFrame(() => {
      try {
        const cd = document.getElementById('playerValueChart');
        if (cd && cd._brVhRedraw) cd._brVhRedraw();
      } catch (e) {}
    });
  }
  // The Team tab manages its own edge-to-edge section padding, so drop the
  // modal body's inset while it's active.
  const _pmBodyEl = document.getElementById('playerModalBody');
  if (_pmBodyEl) _pmBodyEl.classList.toggle('pm-body-flush', tab === 'team');
  // Live box-score polling only belongs to a visible Team tab/section.
  if (tab !== 'team') _pmStopBoxLiveRefresh();
  else if (panel) {
    const liveItem = panel.querySelector('.pm-schedule-item.is-open .pm-schedule-toggle[data-status="live"]');
    if (liveItem && !liveItem.closest('.pm-team-sched-body[hidden]')) _pmStartBoxLiveRefresh(panel, liveItem.closest('.pm-schedule-item'));
  }
  if (window._pmSlideTabs) window._pmSlideTabs.sync(true);

  // Tabs are shareable/restorable but replace the current modal entry so minor
  // exploration does not turn Back into a tour through every tab.
  if (window.__brPlayerModal) {
    window.__brPlayerModal.tab = tab;
    const u = new URL(window.location.href);
    u.searchParams.set('player_tab', tab);
    history.replaceState(Object.assign({}, history.state || {}, { brPlayerModal: true }), '', u);
  }

  const pmTabBar = document.getElementById('pmTabBar');
  if (!pmTabBar) return;
  const playerId = pmTabBar.dataset.pmPlayerId;
  const season = pmTabBar.dataset.pmSeason;

  // ── Lazy-load Adv Metrics tab ────────────────────────────────────────────
  if (tab === 'metrics' && panel && !panel.dataset.loaded && pmTabBar && pmTabBar.dataset.pmHasMetrics) {
    panel.dataset.loaded = '1';
    const path = window.location.pathname;
    const match = path.match(/\/(sleeper|espn|yahoo|mfl)\/(\d+)\/([^\/]+)/);
    const leagueIdForMetrics = match ? match[3] : null;
    loadAdvancedMetrics(playerId, leagueIdForMetrics, 'auto');
  }

  // ── Lazy-load NFL Rankings tab (defenses) ────────────────────────────────
  if (tab === 'nflrankings' && panel && !panel.dataset.loaded) {
    panel.dataset.loaded = '1';
    const _defTeam = (pmTabBar.dataset.pmTeam || '').toUpperCase();
    panel.innerHTML = '<div class="pm-loading">Loading rankings…</div>';
    _pmFetch(`/api/player-def-rankings/${encodeURIComponent(_defTeam)}?season=${encodeURIComponent(season)}`, 15000)
      .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
      .then(j => { panel.innerHTML = _pmRenderDefRankings(j, _defTeam, season); })
      .catch(() => {
        panel.innerHTML = '<div class="pm-loading">Rankings unavailable right now.</div>';
      });
  }

  // ── Lazy-load Breakout tab ───────────────────────────────────────────────
  if (tab === 'breakout' && panel && !panel.dataset.loaded) {
    panel.dataset.loaded = '1';
    const _isPremium = document.getElementById('page-root')?.dataset.premium === 'true';
    if (!_isPremium) {
      panel.innerHTML = `
        <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px;padding:48px 24px;text-align:center;">
          <i class="fa-solid fa-lock" style="font-size:28px;color:var(--text-muted);opacity:0.5;"></i>
          <div style="font-size:15px;font-weight:700;color:var(--text);">Breakout Analysis is a PRO feature</div>
          <div style="font-size:13px;color:var(--text-muted);max-width:280px;line-height:1.5;">
            See breakout scores, opportunity drivers, hit probability, and PPG projections for every candidate.
          </div>
          <button onclick="showPaywall('breakout-candidates')"
                  style="margin-top:4px;padding:9px 20px;background:linear-gradient(135deg,#122d4b,#2563eb);
                         color:#fff;border:none;border-radius:10px;font-size:13px;font-weight:700;cursor:pointer;">
            Upgrade to PRO
          </button>
        </div>`;
      return;
    }
    const _cachedBreakoutData = panel._breakoutData;
    if (_cachedBreakoutData && _cachedBreakoutData.board_eligible === true &&
        (_cachedBreakoutData.weekly || _cachedBreakoutData.breakout_opportunity_score != null || _cachedBreakoutData.breakout_blend)) {
      const score = parseFloat(_cachedBreakoutData.weekly ? (_cachedBreakoutData.breakout_score || 0) : (_cachedBreakoutData.breakout_opportunity_score || 0));
      let scoreColor = '#10b981';
      if (score < 50) scoreColor = '#3b82f6';
      if (score < 40) scoreColor = '#f59e0b';
      if (score < 30) scoreColor = '#6b7280';
      panel.innerHTML = _cachedBreakoutData.weekly ? _buildWeeklyBkTabHTML(_cachedBreakoutData) : _buildBkTabHTML(_cachedBreakoutData, scoreColor);
      return;
    }
    const _boMatch = window.location.pathname.match(/\/(sleeper|espn|yahoo|mfl)\/(\d+)\/([^\/]+)/);
    const _boLeague = _boMatch ? _boMatch[3] : '';
    const _boPlatform = _boMatch ? _boMatch[1] : 'sleeper';
    const _boUrl = `/api/breakout/player/${encodeURIComponent(playerId)}?season=${encodeURIComponent(season)}&league_id=${encodeURIComponent(_boLeague)}&platform=${encodeURIComponent(_boPlatform)}`;
    // Lazy fetch on tab open (panel.dataset.loaded guards against duplicates).
    // The detail build is heavy cold (board + ranks + forecasts), past the
    // shared 20s budget on a first load: give it 30s and one quiet retry
    // before surfacing the error state, because a timed-out first attempt
    // leaves the server-side caches warm for the retry.
    const _bkFetchOnce = () => _pmFetch(_boUrl, 30000)
      .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); });
    const _bkRequest = _bkFetchOnce().catch(() => new Promise(res => setTimeout(res, 1200)).then(_bkFetchOnce));
    _bkRequest
      .then(data => {
        if (!panel.isConnected) return;
        if (!data || data.available === false || (!data.weekly && data.breakout_opportunity_score == null && !data.breakout_blend)) {
          panel.innerHTML = '<div class="player-modal-loading" style="padding:32px 0;"><div style="color:var(--text-muted);font-size:13px;">Not in this week’s board.</div></div>';
          return;
        }
        const score = parseFloat(data.weekly ? (data.breakout_score || 0) : (data.breakout_opportunity_score || 0));
        let scoreColor = '#10b981';
        if (score < 50) scoreColor = '#3b82f6';
        if (score < 40) scoreColor = '#f59e0b';
        if (score < 30) scoreColor = '#6b7280';
        // In-season (weekly usage engine) results render a dedicated view:
        // classification + score + confidence, concise reasons, main risk, a
        // compact usage comparison, and data freshness. Offseason results keep
        // the opportunity/projection view.
        panel.innerHTML = data.weekly ? _buildWeeklyBkTabHTML(data) : _buildBkTabHTML(data, scoreColor);
      })
      .catch(() => {
        if (panel.isConnected) {
          panel.dataset.loaded = '';
          window.brErrorState(panel, 'Could not load breakout analysis.', () => pmSwitchTab('breakout'), { compact: true });
        }
      });
  }

  // ── Live tab (ScoreZone context) ───────────────────────────────────────────
  if (tab === 'live' && panel && window.__rzGetPlayerLive) {
    panel.innerHTML = window.__rzGetPlayerLive(playerId);
    if (window._rzSyncTabLive) window._rzSyncTabLive(panel);
  }

  // ── Lazy-load Team tab (10-min localStorage cache for instant re-opens) ───
  if (tab === 'team' && panel && !panel.dataset.loaded && pmTabBar && pmTabBar.dataset.pmHasTeam) {
    panel.dataset.loaded = '1';
    const _viewSeason = panel.dataset.pmTeamSeason || season;
    panel.dataset.pmTeamSeason = String(_viewSeason);
    _pmLoadTeamPanel(panel, playerId, _viewSeason);
  }

  // ── Lazy-load Stats tab ──────────────────────────────────────────────────
  if (tab === 'stats' && panel && !panel.dataset.loaded) {
    panel.dataset.loaded = '1';
    const pathParts2 = window.location.pathname.split('/').filter(p => p);
    const _platform = pathParts2[0] || 'sleeper';
    const _season   = pathParts2[1] || new Date().getFullYear();
    const _leagueId = pathParts2[2] || null;
    const _lt = brLeagueType();
    const _ls = brLeagueSize();
    let logsUrl = `/api/player-game-logs/${encodeURIComponent(playerId)}?season=${_season}&league_type=${_lt}&league_size=${_ls}&all_years=1`;
    if (_leagueId) logsUrl += `&league_id=${_leagueId}&platform=${_platform}`;
    _pmGameLogsJson(logsUrl)
      .then(data => {
        if (!panel.isConnected) return;
        const logsByYear = data.game_logs_by_year || {};
        if (!Object.keys(logsByYear).length) {
          window.brEmptyState(panel, { icon: 'search', title: 'No game logs', message: 'No game-by-game data is available for this player yet.', compact: true });
          return;
        }
        panel.innerHTML = _buildStatsHTML(logsByYear, false, (pmTabBar && pmTabBar.dataset.pmPosition) || '', data.season_teams || {}, { seasonFinishes: data.season_finishes || {} });
      })
      .catch(() => {
        if (panel.isConnected) {
          window.brErrorState(panel, 'Could not load stats.', () => { panel.dataset.loaded = ''; pmSwitchTab(tab); }, { compact: true });
        }
      });
  }

  // ── Lazy-load Rookie tab Early NFL returns ─────────────────────────────
  if (tab === 'prospect' && panel && !panel.dataset.rookieLoaded) {
    panel.dataset.rookieLoaded = '1';
    _pmLoadRookieReturns(panel, playerId, pmTabBar);
  }

  // ── Lazy-load Trades tab (This League ↔ Trade DB toggle) ────────────────
  if (tab === 'trades' && panel && !panel.dataset.loaded) {
    panel.dataset.loaded = '1';
    pmLoadTradesTab(panel, playerId, season, pmTabBar);
  }
}

function _pmTradePathCtx() {
  const pathParts = window.location.pathname.split('/').filter(p => p);
  const platform = pathParts[0];
  const season = pathParts[1];
  const leagueId = pathParts[2];
  const isLeague = !!(platform && season && leagueId &&
    !['players','breakouts','prospects','trade-database','trade-intel','rankings','compare','guides','glossary','pricing','portfolio','watchlist'].includes(platform));
  return { platform, season, leagueId, isLeague };
}

function _pmTradeIsPick(a) {
  return !!a && (a.type === 'pick' || a.is_pick ||
    (a.name || '').toLowerCase().includes('pick') ||
    (a.name || '').toLowerCase().includes('round'));
}

// The asset's current value in the viewer's league format: SF value in
// superflex leagues, the 1QB value otherwise. Picks and FAAB never carry
// one. Null when the chosen-format value is absent (asset renders bare).
function _pmTradeChosenValue(a) {
  if (!a || _pmTradeIsPick(a)) return null;
  const raw = (typeof brLeagueType === 'function' && brLeagueType() === 'sf')
    ? a.sf_value : a.value;
  if (raw == null || raw === '') return null;
  const v = Number(raw);
  return isFinite(v) ? v : null;
}

function _pmRenderTradeAssets(assets, playerId, opts) {
  opts = opts || {};
  if (!assets || !assets.length) {
    return '<span style="font-size:12px;color:var(--text-muted);">-</span>';
  }
  return assets.map(a => {
    const isPick = _pmTradeIsPick(a);
    const isFocus = String(a.player_id || '') === String(playerId) || a.is_focus;
    const cls = isPick ? 'pm-trade-asset pm-pick' : (isFocus ? 'pm-trade-asset pm-focus' : 'pm-trade-asset');
    let label;
    if (isPick && a.pick_season != null && a.pick_round != null) {
      label = `${a.pick_season} R${a.pick_round}`;
      if (a.via) {
        label += (opts.focusTeamName && a.via === opts.focusTeamName)
          ? ' · own pick'
          : ` · via ${a.via}`;
      }
    } else {
      label = a.name || a.player_name || '?';
    }
    if (a.drafted_player && a.drafted_player.name && isPick && !String(label).includes('→')) {
      label = `${label} → ${a.drafted_player.name}`;
    }
    const pos = (!isPick && a.position) ? `<span class="pm-trade-pos">${a.position}</span>` : '';
    const since = (isFocus && opts.vchgBadge) ? opts.vchgBadge : '';
    let valSpan = '';
    if (opts.showValues) {
      const v = _pmTradeChosenValue(a);
      if (v != null) valSpan = `<span class="pm-trade-val">${Math.round(v)}</span>`;
    }
    return `<div class="${cls}">${label}${pos}${since}${valSpan}</div>`;
  }).join('');
}

function _pmNormalizeTradeSides(t) {
  // League API: { team_name, assets[] }. Trade DB: assets[] on side_a/side_b.
  const norm = (side) => {
    if (!side) return { team_name: '', assets: [] };
    if (Array.isArray(side)) return { team_name: '', assets: side };
    return {
      team_name: side.team_name || '',
      assets: side.assets || [],
      direction: side.direction || '',
    };
  };
  return { a: norm(t.side_a), b: norm(t.side_b) };
}

function _pmParseTradeDate(s) {
  s = String(s || '').trim();
  let m = s.match(/^(\d{4})-(\d{2})-(\d{2})/);
  if (m) return new Date(+m[1], +m[2] - 1, +m[3]);
  m = s.match(/^(\d{1,2})\/(\d{1,2})\/(\d{2,4})$/);
  if (m) { let y = +m[3]; if (y < 100) y += 2000; return new Date(y, +m[1] - 1, +m[2]); }
  const d = new Date(s);
  return isNaN(d.getTime()) ? null : d;
}

// This player's value change from the trade date to now, using the value
// history already loaded on the modal. Null when there's no reliable match.
function _pmValueChangeSince(tradeDateStr, playerId) {
  const vh = window.__pmVH;
  if (!vh || String(vh.pid) !== String(playerId) || !Array.isArray(vh.hist) || !vh.hist.length) return null;
  const target = _pmParseTradeDate(tradeDateStr);
  if (!target) return null;
  const hist = vh.hist;
  const val = (h) => Number(h.value_1qb ?? h.value);
  const nowVal = val(hist[hist.length - 1]);
  let best = null, bestDiff = Infinity;
  for (const h of hist) {
    const d = _pmParseTradeDate(h.as_of_date);
    if (!d) continue;
    const diff = Math.abs((d - target) / 86400000);
    if (diff < bestDiff) { bestDiff = diff; best = val(h); }
  }
  if (best == null || isNaN(best) || isNaN(nowVal) || bestDiff > 45) return null;
  return Math.round(nowVal - best);
}

function _pmRenderTradeCards(trades, playerId, { showTeams } = {}) {
  return trades.map(t => {
    const dateStr = t.date
      ? (String(t.date).includes('/') ? t.date
        : new Date(t.date).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' }))
      : '-';
    const _vchg = _pmValueChangeSince(t.date, playerId);
    const vchgBadge = (_vchg != null && _vchg !== 0)
      ? `<span class="pm-trade-vchg ${_vchg > 0 ? 'up' : 'down'}" title="This player's value change since the trade">${_vchg > 0 ? '+' : ''}${_vchg} since</span>`
      : '';
    const seasonBit = t.season ? `<span class="pm-trade-season">${t.season}</span>` : '';
    const sfBadge = (t.is_superflex === true || t.league_type === 'sf' || t.league_type === 'superflex')
      ? '<span class="pm-trade-badge pm-trade-badge-sf">SF</span>'
      : (t.is_superflex === false
        ? '<span class="pm-trade-badge pm-trade-badge-1qb">1QB</span>'
        : '');
    const sides = _pmNormalizeTradeSides(t);
    const teamA = (showTeams && sides.a.team_name)
      ? `<div class="pm-trade-team">${sides.a.direction || 'Received'} · ${sides.a.team_name}</div>` : '';
    const teamB = (showTeams && sides.b.team_name)
      ? `<div class="pm-trade-team">${sides.b.direction || 'Sent'} · ${sides.b.team_name}</div>` : '';
    const viaPick = t.via_draft_pick
      ? '<span class="pm-trade-badge pm-trade-badge-pick">Via draft pick</span>' : '';
    // League view: headline names the partner (the non-receiving side), the
    // since-trade chip rides the focus player's own asset line when that
    // line is rendered (head keeps it as a fallback), and a players-only
    // net footer appears when both sides have valued players.
    const partner = showTeams ? (sides.b.team_name || '') : '';
    const headline = partner ? `<div class="pm-trade-with">Trade with ${partner}</div>` : '';
    const _focusInA = (sides.a.assets || []).some(a =>
      String(a.player_id || '') === String(playerId) || a.is_focus);
    const headBadge = _focusInA ? '' : vchgBadge;
    const assetBadge = _focusInA ? vchgBadge : '';
    let footer = '';
    if (showTeams) {
      const _sumSide = (assets) => (assets || []).reduce((acc, a) => {
        const v = _pmTradeChosenValue(a);
        return v == null ? acc : { n: acc.n + 1, sum: acc.sum + v };
      }, { n: 0, sum: 0 });
      const _ra = _sumSide(sides.a.assets), _rb = _sumSide(sides.b.assets);
      if (_ra.n > 0 && _rb.n > 0) {
        const net = Math.round(_ra.sum - _rb.sum);
        const netCls = net > 0 ? ' up' : net < 0 ? ' down' : '';
        const netStr = net > 0 ? '+' + net : String(net);
        footer = `<div class="pm-trade-foot"><span>Players at today's values</span><span class="pm-trade-net${netCls}">${netStr}</span></div>`;
      }
    }
    const assetOpts = { showValues: !!showTeams, focusTeamName: sides.a.team_name || '' };
    return `<div class="pm-trade-card">
      <div class="pm-trade-head">
        <div class="pm-trade-head-main">${headline}<span class="pm-trade-date">${dateStr}${seasonBit ? ' · ' + seasonBit : ''}${headBadge}</span></div>
        <div style="display:flex;gap:5px;">${viaPick}${sfBadge}</div>
      </div>
      <div class="pm-trade-body">
        <div class="pm-trade-col">${teamA}${_pmRenderTradeAssets(sides.a.assets, playerId, Object.assign({}, assetOpts, { vchgBadge: assetBadge }))}</div>
        <div class="pm-trade-swap">⇄</div>
        <div class="pm-trade-col">${teamB}${_pmRenderTradeAssets(sides.b.assets, playerId, assetOpts)}</div>
      </div>
      ${footer}
    </div>`;
  }).join('');
}

// ── Rookie tab: Early NFL returns (lazy, from the same game-logs feed and
// the same real-game parsing as the Stats tab). The whole section stays
// hidden until real games come back; there is no placeholder state.
function _pmLoadRookieReturns(panel, playerId, pmTabBar) {
  const el = panel.querySelector('#pmRookieReturns');
  if (!el || el.dataset.pid !== String(playerId)) return;
  const pathParts = window.location.pathname.split('/').filter(p => p);
  const _platform = pathParts[0] || 'sleeper';
  const _season = pathParts[1] || new Date().getFullYear();
  const _leagueId = pathParts[2] || null;
  const _lt = brLeagueType();
  const _ls = brLeagueSize();
  // Current-season rows only, from the lightweight recent-form endpoint
  // (PR #2895; same {game_logs_by_year, season_teams} shape, one season).
  // This loader reads only the current/latest season, so it no longer
  // downloads the full multi-season game-logs payload. One quiet retry on
  // failure; the section stays hidden if the retry also fails, as before.
  let rfUrl = `/api/player-recent-form/${encodeURIComponent(playerId)}?season=${_season}&league_type=${_lt}&league_size=${_ls}`;
  if (_leagueId) rfUrl += `&league_id=${_leagueId}&platform=${_platform}`;
  const _rfAttempt = () => _pmFetch(rfUrl, 15000)
    .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); });
  _rfAttempt()
    .catch(() => _rfAttempt())
    .then(data => {
      if (!panel.isConnected || !el.isConnected || el.dataset.pid !== String(playerId)) return;
      const logsByYear = data.game_logs_by_year || {};
      const year = logsByYear[String(_season)] ? String(_season)
        : Object.keys(logsByYear).sort((a, b) => b - a)[0];
      if (!year) return;
      // Real games only: no byes, no projections (same filter as Stats).
      const real = (logsByYear[year] || []).filter(g => {
        if (g.is_bye || g.is_projection) return false;
        const s = g.stats || {};
        return s.pass_yd != null || s.rush_att != null || s.rec != null || s.rec_tgt != null;
      });
      if (!real.length) return;
      const _n = v => (v == null || v === '' || isNaN(+v) ? 0 : +v);
      const sum = k => real.reduce((acc, g) => acc + _n((g.stats || {})[k]), 0);
      const pos = String((pmTabBar && pmTabBar.dataset.pmPosition) || '').toUpperCase();
      const _kv = (k, v) => `<div class="pm-rk-kv"><span>${k}</span><b>${v}</b></div>`;
      let rows = '';
      const passAtt = sum('pass_att'), rushAtt = sum('rush_att'), targets = sum('rec_tgt');
      if (pos === 'QB' || passAtt > 0) {
        rows += _kv('Passing', `${sum('pass_att')} att · ${sum('pass_yd')} yd · ${sum('pass_td')} TD`);
      }
      if (pos === 'RB' || rushAtt > 0) {
        rows += _kv('Rushing', `${sum('rush_att')} att · ${sum('rush_yd')} yd · ${sum('rush_td')} TD`);
      }
      if (pos !== 'QB' || targets > 0) {
        rows += _kv('Receiving', `${targets} tgt · ${sum('rec')} rec · ${sum('rec_yd')} yd · ${sum('rec_td')} TD`);
      }
      const ppgStored = pmTabBar && pmTabBar.dataset.pmPpg ? parseFloat(pmTabBar.dataset.pmPpg) : null;
      const totalPts = real.reduce((acc, g) => acc + (g.fantasy_pts != null && !isNaN(+g.fantasy_pts) ? +g.fantasy_pts : 0), 0);
      const ppg = (ppgStored != null && !isNaN(ppgStored)) ? ppgStored : (real.length ? totalPts / real.length : null);
      let bestPts = null, bestWeek = null;
      real.forEach(g => {
        const v = g.fantasy_pts != null && !isNaN(+g.fantasy_pts) ? +g.fantasy_pts : null;
        if (v != null && (bestPts == null || v > bestPts)) { bestPts = v; bestWeek = g.week; }
      });
      const fantBits = [];
      if (ppg != null) fantBits.push(ppg.toFixed(1) + ' PPG');
      if (bestPts != null) fantBits.push('best ' + bestPts.toFixed(1) + (bestWeek != null ? ' in W' + bestWeek : ''));
      if (fantBits.length) rows += _kv('Fantasy', fantBits.join(' · '));
      const snaps = real
        .map(g => ({ week: g.week, v: (g.adv && g.adv.snap_pct != null && !isNaN(+g.adv.snap_pct)) ? +g.adv.snap_pct : null }))
        .filter(x => x.v != null)
        .sort((a, b) => (a.week || 0) - (b.week || 0));
      if (snaps.length) {
        rows += _kv('Snap share', snaps.map(x => x.v.toFixed(1)).join(' · '));
      }
      if (!rows) return;
      el.innerHTML = `<div class="pm-rk-card">
          <div class="pm-rk-card-h">Early NFL returns · ${year}</div>
          ${rows}
        </div>`;
    })
    .catch(() => { /* section simply stays hidden on failure */ });
}

function pmLoadTradesTab(panel, playerId, season, pmTabBar) {
  const playerName = (pmTabBar && pmTabBar.dataset.pmPlayerName) || '';
  const ctx = _pmTradePathCtx();
  const tdbBase = ctx.isLeague
    ? `/${ctx.platform}/${ctx.season}/${ctx.leagueId}/trade-database`
    : '/trade-database';
  const tdbLink = playerName
    ? `${tdbBase}?q=${encodeURIComponent(playerName)}`
    : tdbBase;

  const defaultScope = ctx.isLeague ? 'league' : 'db';
  const saved = panel.dataset.pmTradeScope || defaultScope;
  const scope = (saved === 'league' && !ctx.isLeague) ? 'db' : saved;
  panel.dataset.pmTradeScope = scope;

  const toggleHTML = ctx.isLeague
    ? `<div class="pm-trades-toggle" role="tablist" aria-label="Trade source">
        <button type="button" class="pm-trades-toggle-btn${scope === 'league' ? ' active' : ''}" data-scope="league">This League</button>
        <button type="button" class="pm-trades-toggle-btn${scope === 'db' ? ' active' : ''}" data-scope="db">Trade DB</button>
      </div>`
    : `<div class="pm-trades-toggle-note">Showing trades from the Trade Database</div>`;

  const linkHTML = `<div class="pm-trades-footer"><a href="${tdbLink}">Search all trades in Trade Database →</a></div>`;
  const bodyId = 'pm-trades-body';
  panel.innerHTML = `${toggleHTML}<div id="${bodyId}" class="pm-trades-body"><div class="player-modal-loading" style="padding:28px 0;"><div class="loading-spinner"></div><div style="color:var(--text-muted);font-size:13px;margin-top:8px;">Loading trade history…</div></div></div>${linkHTML}`;

  panel.querySelectorAll('.pm-trades-toggle-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const next = btn.dataset.scope;
      if (!next || next === panel.dataset.pmTradeScope) return;
      panel.dataset.pmTradeScope = next;
      panel.querySelectorAll('.pm-trades-toggle-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.scope === next);
      });
      _pmFetchTradesInto(panel, playerId, season, ctx);
    });
  });

  _pmFetchTradesInto(panel, playerId, season, ctx);
}

function _pmFetchTradesInto(panel, playerId, season, ctx) {
  const body = panel.querySelector('.pm-trades-body');
  if (!body) return;
  const scope = panel.dataset.pmTradeScope || 'db';
  body.innerHTML = '<div class="player-modal-loading" style="padding:28px 0;"><div class="loading-spinner"></div><div style="color:var(--text-muted);font-size:13px;margin-top:8px;">Loading trade history…</div></div>';

  let url;
  if (scope === 'league' && ctx.isLeague) {
    url = `/api/player-league-trades/${encodeURIComponent(playerId)}?platform=${encodeURIComponent(ctx.platform)}&league_id=${encodeURIComponent(ctx.leagueId)}&season=${encodeURIComponent(ctx.season || season)}&limit=50`;
  } else {
    url = `/api/trade-intel/player-trades/${encodeURIComponent(playerId)}?season=${encodeURIComponent(season)}&limit=20`;
    if (ctx.platform) url += `&platform=${encodeURIComponent(ctx.platform)}`;
    if (ctx.leagueId) url += `&league_id=${encodeURIComponent(ctx.leagueId)}`;
  }

  // Bound the wait: when the origin stalls, fail fast into the retry card
  // below instead of spinning until the CDN gives up (~100s).
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 15000);
  fetch(url, { signal: ctrl.signal })
    .then(r => { clearTimeout(timer); return r.json().then(d => ({ status: r.status, ok: r.ok, d: d || {} })).catch(() => ({ status: r.status, ok: r.ok, d: {} })); })
    .then(res => {
      if (!panel.isConnected || !body.isConnected) return;
      if (res.status === 403 && res.d.paywall) {
        body.innerHTML = '<div style="padding:18px 0;text-align:center;">'
          + '<div style="font-size:13px;color:var(--text-muted);margin-bottom:10px;">Market trade history is a PRO feature.</div>'
          + '<button type="button" class="login-gate-btn" id="pmTradesPaywallBtn">Upgrade</button></div>';
        var btn = body.querySelector('#pmTradesPaywallBtn');
        if (btn) btn.addEventListener('click', function () {
          if (typeof showPaywall === 'function') showPaywall('trade-history');
        });
        return;
      }
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const data = res.d;
      const trades = data.trades || [];
      if (!trades.length) {
        const emptyMsg = scope === 'league'
          ? 'No trades for this player in this league yet.'
          : 'No recent trades found for this player.';
        body.innerHTML = `<div class="player-modal-loading" style="padding:32px 0;"><div style="color:var(--text-muted);font-size:13px;">${emptyMsg}</div></div>`;
        return;
      }
      const countLine = (scope !== 'league' && data.total != null)
        ? `<div class="pm-trades-count">Showing ${trades.length} of ${data.total}</div>`
        : '';
      body.innerHTML = `${countLine}<div style="padding:4px 0;">${_pmRenderTradeCards(trades, playerId, { showTeams: scope === 'league' })}</div>`;
    })
    .catch(() => {
      clearTimeout(timer);
      if (panel.isConnected && body.isConnected) {
        window.brErrorState(body, 'Could not load trade history.', () => {
          _pmFetchTradesInto(panel, playerId, season, ctx);
        }, { compact: true });
      }
    });
}

// Lazy tabs (Stats / Trades / Adv Metrics) load on demand via pmSwitchTab;
// only the Team tab is prefetched in the background (pmPrefetchTabs warms its
// localStorage cache), so opening a modal never fires the league history-chain
// scans behind the Trades endpoints until the user actually asks for them.
// ── Team tab (player modal) ───────────────────────────────────────────────────
let _pmTeamAdvOpen = false;
let _pmTeamSchedOpen = false;
let _pmTeamOtherOpen = false;
let _pmTeamRequestSeq = 0;
let _pmTeamNavHistory = [];
let _pmModalOriginalFocus = null;
let _pmTeamRestore = null;
// Lazy box-score cache + in-flight dedupe, keyed by season_type + game_id.
const _pmBoxCache = Object.create(null); // key -> { ts, data }
const _pmBoxInflight = Object.create(null); // key -> Promise
const _PM_BOX_TTL_LIVE = 15000;
const _PM_BOX_TTL_FINAL = 10 * 60 * 1000;
let _pmBoxLiveTimer = null;
let _pmBoxLiveKey = '';
let _pmBoxGen = 0; // bumped on season/player change to drop stale responses

function _pmBoxCacheKey(seasonType, gameId) {
  return String(seasonType || 'reg') + '|' + String(gameId || '');
}

function _pmStopBoxLiveRefresh() {
  if (_pmBoxLiveTimer) {
    clearInterval(_pmBoxLiveTimer);
    _pmBoxLiveTimer = null;
  }
  _pmBoxLiveKey = '';
}

function _pmEsc(s) {
  return typeof escapeHtml === 'function'
    ? escapeHtml(String(s == null ? '' : s))
    : String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function _pmDashNum(v) {
  if (v == null || v === '') return '–';
  return String(v);
}

function _pmScheduleResultHtml(g) {
  if (!g || g.bye) return '<span class="pm-schedule-meta">Bye</span>';
  if (g.status === 'live') {
    const score = (g.team_pts != null && g.opp_pts != null)
      ? `${g.team_pts}–${g.opp_pts}`
      : '';
    const clock = [g.quarter, g.clock].filter(Boolean).join(' ');
    return `<span class="pm-schedule-live">LIVE</span>`
      + (score ? `<span class="pm-schedule-score">${_pmEsc(score)}</span>` : '')
      + (clock ? `<span class="pm-schedule-meta">${_pmEsc(clock)}</span>` : '');
  }
  if (g.status === 'final' || g.result) {
    const res = g.result || 'F';
    const cls = res === 'W' ? 'pm-schedule-w' : (res === 'L' ? 'pm-schedule-l' : 'pm-schedule-t');
    const score = (g.team_pts != null && g.opp_pts != null)
      ? `${g.team_pts}–${g.opp_pts}`
      : '';
    return `<span class="pm-schedule-result ${cls}">${_pmEsc(res)}</span>`
      + (score ? `<span class="pm-schedule-score">${_pmEsc(score)}</span>` : '')
      + (!score ? '<span class="pm-schedule-meta">Final</span>' : '');
  }
  const kick = g.kickoff || g.date_label || '';
  return kick
    ? `<span class="pm-schedule-meta">${_pmEsc(kick)}</span>`
    : '<span class="pm-schedule-meta">Scheduled</span>';
}

function _pmBuildScheduleHTML(data) {
  const games = Array.isArray(data.schedule) ? data.schedule : [];
  const viewSeason = Number(data.stats_season || data.season) || '';
  const team = data.team || '';
  const focusPid = String(data.player_id || '');
  const note = viewSeason ? `${viewSeason} · ${team || 'team'}` : (team || 'schedule');
  const schedOpen = _pmTeamSchedOpen;
  const schedChev = schedOpen ? '&#9662;' : '&#9656;';
  const schedHint = schedOpen ? 'Hide details' : 'Show details';
  // Clean single header row: no always-visible Next/Latest preview line
  // (it duplicated the header's own Next game line) and no Current week
  // shortcut button. Every game stays in the collapsible body.
  const header = `<button type="button" class="pm-section-header pm-section-collapsible pm-team-sched-toggle" aria-expanded="${schedOpen ? 'true' : 'false'}" aria-controls="pmTeamSchedBody">
      <span class="pm-collapse-chevron" aria-hidden="true">${schedChev}</span>
      <span class="pm-section-label">Schedule &amp; Results</span>
      <span class="pm-collapse-hint">${schedHint}</span>
    </button>`;
  if (!games.length) {
    return `<div class="pm-team-sec pm-team-schedule">
      ${header}
      <div class="pm-team-sched-body" id="pmTeamSchedBody"${schedOpen ? '' : ' hidden'}>
        <div class="pm-schedule-empty">Schedule unavailable for this season.</div>
      </div>
    </div>`;
  }
  const rows = games.map(function (g, idx) {
    if (g.bye) {
      return `<div class="pm-schedule-row pm-schedule-bye" data-bye="1">
        <span class="pm-schedule-week">${_pmEsc(g.week_label || ('Week ' + g.week))}</span>
        <span class="pm-schedule-opp"><span class="pm-schedule-opp-name">Bye week</span></span>
        <span class="pm-schedule-status"><span class="pm-schedule-meta">Bye</span></span>
        <span class="pm-schedule-chev" aria-hidden="true"></span>
      </div>`;
    }
    const post = g.is_postseason ? ' pm-schedule-post' : '';
    const gid = String(g.game_id || '');
    const st = String(g.season_type || 'reg');
    const logo = g.opponent_logo
      ? `<img class="pm-schedule-logo" src="${_pmEsc(g.opponent_logo)}" alt="" loading="lazy" decoding="async" onerror="this.style.display='none'">`
      : '';
    const oppName = g.opponent_name || g.opponent || '--';
    const ha = g.ha === '@' ? '@' : 'vs';
    const dateBit = g.date_label ? `<span class="pm-schedule-date">${_pmEsc(g.date_label)}</span>` : '';
    return `<div class="pm-schedule-item${post}" data-idx="${idx}" data-final="${g.status === 'final' ? '1' : '0'}">
      <button type="button" class="pm-schedule-toggle pm-schedule-row" aria-expanded="false"
        data-status="${_pmEsc(g.status || 'scheduled')}"
        data-game-id="${_pmEsc(gid)}" data-season-type="${_pmEsc(st)}"
        data-team="${_pmEsc(team)}" data-focus-pid="${_pmEsc(focusPid)}"
        data-home-team="" data-away-team="" data-opp="${_pmEsc(g.opponent || '')}"
        data-is-home="${g.is_home ? '1' : '0'}">
        <span class="pm-schedule-week">${_pmEsc(g.week_label || ('Week ' + g.week))}${dateBit}</span>
        <span class="pm-schedule-opp">
          ${logo}
          <span class="pm-schedule-opp-text">
            <span class="pm-schedule-ha">${ha}</span>
            <span class="pm-schedule-opp-name">${_pmEsc(oppName)}</span>
          </span>
        </span>
        <span class="pm-schedule-status">${_pmScheduleResultHtml(g)}</span>
        <span class="pm-schedule-chev" aria-hidden="true">&#9656;</span>
      </button>
      <div class="pm-boxscore" hidden></div>
    </div>`;
  }).join('');
  return `<div class="pm-team-sec pm-team-schedule">
    ${header}
    <div class="pm-team-sched-body" id="pmTeamSchedBody"${schedOpen ? '' : ' hidden'}>
      <div class="pm-schedule-list">${rows}</div>
    </div>
  </div>`;
}

function _pmBoxStatCell(v) {
  return `<td class="pm-boxscore-num">${_pmDashNum(v)}</td>`;
}

function _pmRenderBoxscoreHTML(payload, viewTeam, focusPid) {
  if (!payload || payload.available === false) {
    return `<div class="pm-boxscore-msg">Could not load box score.</div>`;
  }
  if (!payload.started) {
    return `<div class="pm-boxscore-msg">${_pmEsc(payload.message || 'Box score available once the game begins.')}</div>`;
  }
  const home = payload.home || {};
  const away = payload.away || {};
  const vt = viewTeam || payload.view_team || home.team || away.team || '';
  const statusLbl = payload.status === 'final' ? 'Final'
    : (payload.status === 'live'
      ? ['LIVE', payload.quarter, payload.clock].filter(Boolean).join(' · ')
      : 'In progress');
  const board = `<div class="pm-boxscore-board">
    <div class="pm-boxscore-side">
      ${away.logo ? `<img class="pm-boxscore-logo" src="${_pmEsc(away.logo)}" alt="" onerror="this.style.display='none'">` : ''}
      <span class="pm-boxscore-team">${_pmEsc(away.name || away.team || '--')}</span>
      <span class="pm-boxscore-pts">${_pmDashNum(away.pts)}</span>
    </div>
    <div class="pm-boxscore-mid"><span class="pm-boxscore-status">${_pmEsc(statusLbl)}</span></div>
    <div class="pm-boxscore-side pm-boxscore-side-home">
      <span class="pm-boxscore-pts">${_pmDashNum(home.pts)}</span>
      <span class="pm-boxscore-team">${_pmEsc(home.name || home.team || '--')}</span>
      ${home.logo ? `<img class="pm-boxscore-logo" src="${_pmEsc(home.logo)}" alt="" onerror="this.style.display='none'">` : ''}
    </div>
  </div>`;

  const teams = payload.teams || {};
  const pills = [away.team, home.team].filter(Boolean).map(function (t) {
    const active = String(t) === String(vt) ? ' active' : '';
    const label = (teams[t] && teams[t].name) || t;
    return `<button type="button" class="pm-boxscore-team-pill${active}" data-box-team="${_pmEsc(t)}">${_pmEsc(label)}</button>`;
  }).join('');

  const group = teams[vt] || teams[Object.keys(teams)[0]] || { groups: [] };
  let tables = '';
  const groups = (group.groups || []).slice();
  const focusGroup = groups.findIndex(g => (g.players || []).some(p => String(p.id || '') === String(focusPid || '')));
  if (focusGroup > 0) groups.unshift(groups.splice(focusGroup, 1)[0]);
  groups.forEach(function (g) {
    const cols = g.columns || [];
    const head = `<tr><th class="pm-boxscore-name">Player</th>${cols.map(function (c) {
      return `<th>${_pmEsc(c.label || c.key)}</th>`;
    }).join('')}</tr>`;
    const body = (g.players || []).map(function (p) {
      const focus = String(p.id || '') === String(focusPid || '') ? ' pm-boxscore-focus' : '';
      const click = p.id
        ? ` data-pid="${_pmEsc(p.id)}" data-pname="${_pmEsc(p.name)}" role="button" tabindex="0"`
        : '';
      const cells = cols.map(function (c) {
        return _pmBoxStatCell((p.cells || {})[c.key]);
      }).join('');
      return `<tr class="pm-boxscore-player${p.id ? ' pm-player-link' : ''}${focus}"${click}><td class="pm-boxscore-name">${_pmEsc(p.name)}</td>${cells}</tr>`;
    }).join('');
    tables += `<div class="pm-boxscore-group">
      <div class="pm-boxscore-pos">${_pmEsc(g.pos)}</div>
      <div class="pm-boxscore-scroll"><table class="pm-boxscore-table"><thead>${head}</thead><tbody>${body}</tbody></table></div>
    </div>`;
  });
  if (!tables) {
    tables = `<div class="pm-boxscore-msg">No player lines for this team yet.</div>`;
  }
  return `${board}
    <div class="pm-boxscore-pills" role="tablist" aria-label="Box score team">${pills}</div>
    <div class="pm-boxscore-body" data-view-team="${_pmEsc(vt)}">${tables}</div>`;
}

function _pmFetchBoxscore(gameId, seasonType, team, focusPid, gen, force) {
  const key = _pmBoxCacheKey(seasonType, gameId);
  const now = Date.now();
  const cached = _pmBoxCache[key];
  if (cached && !force) {
    const ttl = (cached.data && cached.data.status === 'live') ? _PM_BOX_TTL_LIVE : _PM_BOX_TTL_FINAL;
    if (now - cached.ts < ttl) {
      return Promise.resolve(cached.data);
    }
  }
  if (_pmBoxInflight[key] && !force) return _pmBoxInflight[key];
  const qs = new URLSearchParams({
    game_id: gameId,
    team: team || '',
    // Cache neutral game data. Focus highlighting and group ordering are applied
    // at render time, so opening the same game for another player cannot leak.
    focus_pid: '',
    season_type: seasonType || 'reg',
  });
  const p = _pmFetch('/api/player-team-boxscore?' + qs.toString())
    .then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    })
    .then(function (data) {
      delete _pmBoxInflight[key];
      if (gen != null && gen !== _pmBoxGen) return data; // caller ignores stale
      _pmBoxCache[key] = { ts: Date.now(), data: data };
      return data;
    })
    .catch(function (err) {
      delete _pmBoxInflight[key];
      throw err;
    });
  _pmBoxInflight[key] = p;
  return p;
}

function _pmRenderBoxInto(host, payload, viewTeam, focusPid) {
  if (!host) return;
  host.innerHTML = _pmRenderBoxscoreHTML(payload, viewTeam, focusPid || host._pmFocusPid);
  host._pmBoxPayload = payload;
  host._pmBoxTeam = viewTeam || payload.view_team || '';
  host._pmFocusPid = focusPid || host._pmFocusPid || '';
}

function _pmCollapseAllSchedule(panel) {
  if (!panel) return;
  panel.querySelectorAll('.pm-schedule-item.is-open').forEach(function (item) {
    item.classList.remove('is-open');
    const btn = item.querySelector('.pm-schedule-toggle');
    const box = item.querySelector('.pm-boxscore');
    if (btn) {
      btn.setAttribute('aria-expanded', 'false');
      const chev = btn.querySelector('.pm-schedule-chev');
      if (chev) chev.innerHTML = '&#9656;';
    }
    if (box) {
      box.hidden = true;
      box.innerHTML = '';
      box._pmBoxPayload = null;
    }
  });
  _pmStopBoxLiveRefresh();
}

function _pmStartBoxLiveRefresh(panel, item) {
  _pmStopBoxLiveRefresh();
  const btn = item && item.querySelector('.pm-schedule-toggle');
  const box = item && item.querySelector('.pm-boxscore');
  if (!btn || !box) return;
  const gameId = btn.dataset.gameId;
  const st = btn.dataset.seasonType || 'reg';
  const key = _pmBoxCacheKey(st, gameId);
  _pmBoxLiveKey = key;
  _pmBoxLiveTimer = setInterval(function () {
    if (!panel.isConnected || !item.isConnected || !item.classList.contains('is-open')) {
      _pmStopBoxLiveRefresh();
      return;
    }
    const gen = _pmBoxGen;
    _pmFetchBoxscore(gameId, st, btn.dataset.team, btn.dataset.focusPid, gen).then(function (data) {
      if (gen !== _pmBoxGen || !item.classList.contains('is-open')) return;
      if (!data || data.status !== 'live') {
        _pmRenderBoxInto(box, data, box._pmBoxTeam || btn.dataset.team, btn.dataset.focusPid);
        _pmStopBoxLiveRefresh();
        return;
      }
      const sx = box.scrollLeft, sy = box.scrollTop;
      const active = document.activeElement && document.activeElement.dataset && document.activeElement.dataset.pid;
      _pmRenderBoxInto(box, data, box._pmBoxTeam || btn.dataset.team, btn.dataset.focusPid);
      box.scrollLeft = sx; box.scrollTop = sy;
      if (active) { const restore = box.querySelector(`[data-pid="${CSS.escape(active)}"]`); if (restore) restore.focus(); }
    }).catch(function () { /* keep last good paint */ });
  }, _PM_BOX_TTL_LIVE);
}

function _pmLoadScheduleGame(panel, item, force) {
  if (!panel || !item) return;
  const btn = item.querySelector('.pm-schedule-toggle');
  const box = item.querySelector('.pm-boxscore');
  if (!btn || !box) return;
  box.innerHTML = '<div class="pm-boxscore-loading"><div class="loading-spinner" style="width:14px;height:14px;margin:0 auto;"></div><div>Loading box score…</div></div>';

  const gameId = btn.dataset.gameId;
  const st = btn.dataset.seasonType || 'reg';
  const team = btn.dataset.team || '';
  const focusPid = btn.dataset.focusPid || '';
  const gen = _pmBoxGen;
  if (!gameId) {
    box.innerHTML = '<div class="pm-boxscore-msg">Box score unavailable for this game.</div>';
    return;
  }
  _pmFetchBoxscore(gameId, st, team, focusPid, gen, force).then(function (data) {
    if (gen !== _pmBoxGen || !item.classList.contains('is-open')) return;
    _pmRenderBoxInto(box, data, team, focusPid);
    if (data && data.status === 'live') _pmStartBoxLiveRefresh(panel, item);
  }).catch(function () {
    if (gen !== _pmBoxGen || !item.classList.contains('is-open')) return;
    box.innerHTML = '';
    if (window.brErrorState) {
      window.brErrorState(box, 'Could not load box score.', function () {
        _pmLoadScheduleGame(panel, item, true);
      }, { compact: true });
    } else {
      box.innerHTML = '<div class="pm-boxscore-msg">Could not load box score.</div>';
    }
  });
}

function _pmExpandScheduleGame(panel, item) {
  if (!panel || !item) return;
  const wasOpen = item.classList.contains('is-open');
  _pmCollapseAllSchedule(panel);
  if (wasOpen) return;
  const btn = item.querySelector('.pm-schedule-toggle');
  const box = item.querySelector('.pm-boxscore');
  if (!btn || !box) return;
  item.classList.add('is-open');
  btn.setAttribute('aria-expanded', 'true');
  const chev = btn.querySelector('.pm-schedule-chev');
  if (chev) chev.innerHTML = '&#9662;';
  box.hidden = false;
  _pmLoadScheduleGame(panel, item, false);
}

// Tier color for a plain "higher rank = better" stat (Scoring, Pace), as a
// theme token so hero rank labels track light/dark like the profile bars.
function _pmTeamTierColor(rank, total) {
  if (rank == null || !total) return 'var(--text)';
  const third = Math.ceil(total / 3);
  if (rank <= third) return 'var(--win)';
  if (rank <= third * 2) return 'var(--warning)';
  return 'var(--loss)';
}

function _pmFmtTeamVal(key, val) {
  if (val == null || val === '') return '--';
  const n = Number(val);
  if (Number.isNaN(n)) return String(val);
  if (key === 'pass_rate') return (n * 100).toFixed(1) + '%';
  if (key === 'points' || key === 'plays_pg') return n.toFixed(1);
  if (key === 'pass_yds' || key === 'rush_yds' || key === 'total_yds' || key === 'pass_att' || key === 'rush_att') {
    return Math.round(n).toLocaleString();
  }
  if (key === 'pass_tds' || key === 'rush_tds') return String(Math.round(n));
  // O-line unit ratings are 0-100 league percentiles (100 = best).
  if (String(key || '').startsWith('oline_')) return String(Math.round(n));
  return String(n);
}

function _pmTeamInjBadge(injury) {
  const injRaw = String(injury || '').trim();
  if (!injRaw) return '';
  const u = injRaw.toUpperCase();
  let icls = 'player-badge-inj-q';
  if (['IR', 'OUT', 'O', 'PUP', 'SUSP', 'SUS', 'SUSPENDED', 'NFI', 'DNR', 'COV'].includes(u)) {
    icls = 'player-badge-inj-out';
  } else if (['DOUBTFUL', 'D'].includes(u)) {
    icls = 'player-badge-inj-d';
  }
  const code = u === 'QUESTIONABLE' ? 'Q'
    : u === 'DOUBTFUL' ? 'D'
    : (u === 'OUT' || u === 'O') ? 'OUT'
    : (u === 'SUSP' || u === 'SUS' || u === 'SUSPENDED') ? 'SUS'
    : (u.length > 4 ? u.slice(0, 4) : u);
  return `<span class="player-badge ${icls}" title="${injRaw.replace(/"/g, '&quot;')}"><i class="fa-solid fa-triangle-exclamation" aria-hidden="true"></i> ${code}</span>`;
}

function _pmTeamOrd(n) {
  const s = ['th', 'st', 'nd', 'rd'], v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}
function _pmTeamOrdSup(n) {
  return _pmTeamOrd(n).replace(/(st|nd|rd|th)$/, '<sup>$1</sup>');
}

// Plain rank tiers for offense-profile rank bars: top third green (good),
// middle yellow (mid), bottom red (bad). Same scale as Scoring/Pace hero
// ranks -- not inverted by whether the tendency "helps" the player's
// position.
function _pmTeamMetricColor(pos, key, rank, total) {
  return _pmTeamTierColor(rank, total);
}

// The player's NFL team palette from the shared BR_TEAM_COLORS map
// (app.js): focus segment in the team primary, teammates in successive
// color-mix steps of primary toward the secondary / white, rest neutral.
function _pmTeamPalette(team) {
  const abbr = (typeof window.brCanonNflTeam === 'function' && team)
    ? window.brCanonNflTeam(team) : team;
  const pair = (window.BR_TEAM_COLORS && abbr) ? window.BR_TEAM_COLORS[abbr] : null;
  const primary = pair ? pair[0] : '#3b82f6';
  const secondary = pair ? pair[1] : '#64748b';
  return [
    primary,
    `color-mix(in srgb, ${primary} 65%, ${secondary})`,
    `color-mix(in srgb, ${primary} 45%, #ffffff)`,
    `color-mix(in srgb, ${primary} 25%, #ffffff)`,
    `color-mix(in srgb, ${primary} 15%, #ffffff)`,
  ];
}

function _pmTeamProfileRow(pos, label, key, entry) {
  if (!entry || entry.rank == null) return '';
  const total = entry.total || 32, rank = entry.rank;
  const x = Math.max(2, Math.min(100, ((total - rank) / Math.max(1, total - 1)) * 100));
  const c = _pmTeamMetricColor(pos, key, rank, total);
  const val = _pmFmtTeamVal(key, entry.value);
  const tipExtra = entry.tip_extra ? ` · ${entry.tip_extra}` : '';
  const tip = `${label}: ${_pmTeamOrd(rank)} of ${total} · ${val}${tipExtra}`.replace(/"/g, '&quot;');
  // Whole row is hoverable/focusable so the detail is reachable by pointer
  // and keyboard. Uses the shared themed tooltip engine
  // (advEnterMetricDef/advShowMetricDef) rather than a native `title`: the
  // modal body clips overflow, so this fixed-position bubble actually shows
  // (and matches the app theme) where a native tooltip did not.
  const primaryCls = entry.primary ? ' pm-tp-primary' : '';
  const forChip = entry.primary && entry.primary_for
    ? `<span class="pm-tp-for">for ${String(entry.primary_for).replace(/</g, '')}</span>`
    : '';
  return `<div class="pm-tp-row${primaryCls}" data-def="${tip}" onmouseenter="advEnterMetricDef(event)" onmouseleave="advLeaveMetricDef(event)" onclick="advShowMetricDef(event)" tabindex="0" aria-label="${tip}">
    <span class="pm-tp-label">${label}${forChip}</span>
    <span class="pm-rb-track"><span class="pm-rb-fill" style="width:${x}%;background:${c}"></span></span>
    <span class="pm-tp-end"><span class="pm-tp-ord" style="color:${c}">${_pmTeamOrdSup(rank)}</span><span class="pm-tp-val">${val}</span></span>
  </div>`;
}

// Target-share bar (WR/TE only -- the endpoint carries target share, not carries).
function _pmTeamShareBar(data) {
  const pos = String(data.position || '').toUpperCase();
  if (pos !== 'WR' && pos !== 'TE') return '';
  const room = (data.depth_chart && data.depth_chart[pos]) || [];
  const segs = room.filter(p => p.tgt_share != null && p.tgt_share > 0)
    .map(p => ({ name: p.name, pct: p.tgt_share, me: p.is_focus }));
  if (!segs.length) return '';
  const rest = Math.max(0, 100 - segs.reduce((a, s) => a + s.pct, 0));
  const me = segs.find(s => s.me);
  // Segments read in the team's own colors: the focus player takes the
  // team primary, teammates step down the palette, rest stays neutral.
  const palette = _pmTeamPalette(data.team);
  let gi = 0;
  // Custom tooltip only (data-def + advEnterMetricDef), the same engine as
  // the metric rows above: a native title would surface a plain browser
  // tooltip instead, and never fires on touch.
  const bars = segs.map(s => {
    const col = s.me ? palette[0] : palette[Math.min(1 + gi++, palette.length - 1)];
    const tip = `${s.name}: ${s.pct}% of team targets`.replace(/"/g, '&quot;');
    return `<i class="${s.me ? 'me' : ''}" style="width:${s.pct}%;background:${col}" data-def="${tip}" onmouseenter="advEnterMetricDef(event)" onmouseleave="advLeaveMetricDef(event)" onclick="advShowMetricDef(event)">${s.pct >= 9 ? '<span>' + s.pct + '%</span>' : ''}</i>`;
  }).join('');
  const restBar = rest > 3 ? `<i style="width:${rest}%;background:var(--border)" data-def="Rest of offense: ${rest}%" onmouseenter="advEnterMetricDef(event)" onmouseleave="advLeaveMetricDef(event)" onclick="advShowMetricDef(event)"></i>` : '';
  const last = _pmLastName(data.player_name);
  return `<div class="pm-tshare-cap"><span>Team target share</span><span><b>${me ? me.pct + '%' : '--'}</b>${me ? ' to ' + last : ''}</span></div>
    <div class="pm-tshare-bar">${bars}${restBar}</div>`;
}

// RB situational usage bars (RB only). Shows touch distribution across six
// game situations. Data loads async from /api/team-rb-usage; this renders
// the bars from the API response. Segment colors come from the team's own
// palette (focus back in the team primary, teammates in palette steps,
// Others neutral), mapped by player name so a back keeps one color in
// every situation bar and in the legend; the payload's own colors are
// presentation only and are not used.
function _pmTeamUsageBars(usageData, focusName, team) {
  if (!usageData || !usageData.situations || !usageData.situations.length) return '';
  const focus = String(focusName || '').toLowerCase();
  const palette = _pmTeamPalette(team || usageData.team);
  const colorByName = {};
  let nextIdx = 1;
  const colorFor = (name) => {
    if (colorByName[name]) return colorByName[name];
    let entry;
    if (focus && String(name || '').toLowerCase() === focus) {
      entry = { col: palette[0], light: false };
    } else if (name === 'Others') {
      entry = { col: '#52525b', light: false };
    } else {
      const idx = Math.min(nextIdx++, palette.length - 1);
      entry = { col: palette[idx], light: idx >= 3 };
    }
    colorByName[name] = entry;
    return entry;
  };
  const bars = usageData.situations.map(function (sit) {
    if (!sit.segments || !sit.segments.length) return '';
    const segs = sit.segments.map(function (s) {
      const isMe = focus && String(s.name || '').toLowerCase() === focus;
      const cc = colorFor(s.name);
      const tip = `${s.name}: ${s.touches} touches (${s.pct}%)`;
      // A number only fits (and only reads) on a segment with real width;
      // below 9% it overflows the segment. On a light segment the number
      // renders dark so it stays visible against the pale fill.
      const label = (s.pct != null && Number(s.pct) >= 9 && s.touches >= 1)
        ? `<span${cc.light ? ' class="dark"' : ''}>${s.touches}</span>` : '';
      return `<i class="${isMe ? 'me' : ''}" style="width:${s.pct}%;background:${cc.col}" title="${tip.replace(/"/g, '&quot;')}">${label}</i>`;
    }).join('');
    return `<div class="pm-usage-row">
      <div class="pm-usage-label">${sit.label}<span class="pm-usage-total">${sit.total}</span></div>
      <div class="pm-tshare-bar pm-usage-bar">${segs}</div>
    </div>`;
  }).join('');
  if (!bars) return '';
  // Legend in the same team palette
  const seen = {};
  const legend = [];
  usageData.situations.forEach(function (sit) {
    (sit.segments || []).forEach(function (s) {
      if (!seen[s.name] && s.name !== 'Others') {
        seen[s.name] = true;
        legend.push(`<span class="pm-usage-legend-item"><i style="background:${colorFor(s.name).col}"></i>${s.name}</span>`);
      }
    });
  });
  return `<div class="pm-tshare-cap"><span>Backfield usage by situation</span><span>${usageData.season ? usageData.season + ' season' : ''}</span></div>
    <div class="pm-usage-legend">${legend.join('')}</div>
    <div class="pm-usage-bars">${bars}</div>`;
}

// Async loader for RB usage bars in the player modal team tab.
function _pmLoadUsageBars(container, team, season, focusName) {
  if (!container || !team) return;
  const url = `/api/team-rb-usage?team=${encodeURIComponent(team)}&season=${encodeURIComponent(season)}`;
  _pmFetch(url, 15000)
    .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
    .then(data => {
      if (!container.isConnected) return;
      const html = _pmTeamUsageBars(data, focusName, team);
      if (html) {
        container.innerHTML = html;
        // The situational card starts hidden so a no-data response never
        // leaves an empty bordered box in the second row.
        const card = container.closest('.pm-pair-situational');
        if (card) card.hidden = false;
      } else {
        // No situational data: the Week by Week card takes the full row.
        const row = container.closest('.pm-team-pair2');
        if (row) row.classList.add('pm-team-pair-solo');
      }
    })
    .catch(() => { /* silent: usage bars are enhancement, not critical */ });
}

function _pmTeamRoomColumns(pos, room) {
  room = room || [];
  const supported = key => room.some(row => row[key] != null);
  if (pos === 'QB') return [{ key: 'snap_pct', label: 'Snap %' }, { key: 'games', label: 'Games' }, { key: 'ppg', label: 'PPR PPG' }];
  // RB room headline number is real touches (carries + receptions), the
  // same count the weekly bars and situational cards use. The old
  // target/carry/touch share trio mixed definitions (touch share was
  // carries + targets) and disagreed with the facing cards.
  if (pos === 'RB') return [{ key: 'snap_pct', label: 'Snap %' }, { key: 'touches', label: 'Touch' }, { key: 'ppg', label: 'PPR PPG' }];
  return [{ key: 'tgt_share', label: 'Tgt %' }, { key: 'snap_pct', label: 'Snap %' }, { key: 'ppg', label: 'PPR PPG' }];
}

function _pmTeamRoomRow(row, i, pos, columns, roomTouchTotal) {
  const clickable = !row.is_focus && !!row.id;
  const cls = 'pm-troom-row' + (row.is_focus ? ' pm-troom-focus' : (clickable ? ' pm-troom-click pm-player-link' : '')) + (row.order === 1 ? ' pm-troom-starter' : '');
  const attrs = clickable
    ? ` data-pid="${row.id}" data-pname="${String(row.name || '').replace(/"/g, '&quot;')}" role="button" tabindex="0"`
    : '';
  const inj = _pmTeamInjBadge(row.injury);
  const snap = row.snap_pct != null
    ? `<span class="pm-troom-snap"><span class="pm-troom-bar"><span style="width:${Math.min(100, row.snap_pct)}%"></span></span><b>${row.snap_pct}%${row.snap_pct_source === 'derived' ? '<span class="pm-snap-est">est.</span>' : ''}</b></span>`
    : '<span class="pm-troom-num mut">--</span>';
  const metrics = (columns || _pmTeamRoomColumns(pos, [row])).map(function (col) {
    if (col.key === 'snap_pct') return snap;
    let value = row[col.key];
    if (value == null && col.fallback) value = row[col.fallback];
    const suffix = col.key.includes('share') && value != null ? '%' : '';
    return `<span class="pm-troom-num pm-col-${col.key}${value == null ? ' mut' : ''}">${value == null ? '--' : value + suffix}</span>`;
  }).join('');
  const rbDetails = pos === 'RB' ? `<span class="pm-rb-mobile-details">${[
    row.carries != null ? row.carries + ' car' : '',
    row.targets != null ? row.targets + ' tgt' : '',
    (row.touches != null && roomTouchTotal > 0)
      ? Math.round(100 * Number(row.touches) / roomTouchTotal) + '% of RB touches' : ''
  ].filter(Boolean).join(' · ')}</span>` : '';
  return `<div class="${cls}"${attrs}>
    <span class="pm-troom-slot">${i + 1}</span>
    <span class="pm-troom-name">${row.name || '--'}${inj}</span>
    ${metrics}${rbDetails}
  </div>`;
}

function _pmTeamMiniItem(row, i) {
  const clickable = !row.is_focus && !!row.id;
  const cls = 'pm-team-depth-row pm-mini-item' + (row.is_focus ? ' pm-mini-focus' : (clickable ? ' pm-mini-click pm-player-link' : ''));
  const attrs = clickable
    ? ` data-pid="${row.id}" data-pname="${String(row.name || '').replace(/"/g, '&quot;')}" role="button" tabindex="0"`
    : '';
  const inj = _pmTeamInjBadge(row.injury);
  return `<div class="${cls}"${attrs}><span class="pm-mini-ord">${i + 1}</span><span class="pm-mini-name">${row.name || '--'}</span>${inj}</div>`;
}

function _pmLoadTeamPanel(panel, playerId, viewSeason) {
  if (!panel || !playerId) return;
  const season = String(viewSeason || new Date().getFullYear());
  const requestId = String(++_pmTeamRequestSeq);
  panel.dataset.pmTeamSeason = season;
  panel.dataset.pmTeamPlayer = String(playerId);
  panel.dataset.pmTeamRequest = requestId;
  _pmBoxGen += 1;
  _pmStopBoxLiveRefresh();
  const _teamUrl = `/api/player-team/${encodeURIComponent(playerId)}?season=${encodeURIComponent(season)}`;
  const _teamKey = 'pm_team_v3_' + _teamUrl;
  const _teamTTL = 10 * 60 * 1000;
  const _renderTeam = (data) => {
    if (!panel.isConnected || panel.dataset.pmTeamRequest !== requestId ||
        panel.dataset.pmTeamSeason !== season || panel.dataset.pmTeamPlayer !== String(playerId)) return;
    if (!data || data.available === false) {
      window.brEmptyState(panel, { icon: 'search', title: 'No team data', message: 'Team context is not available for this player.', compact: true });
      return;
    }
    panel.innerHTML = _pmBuildTeamHTML(data);
    _pmWireTeamPanel(panel, playerId);
    if (_pmTeamRestore && String(_pmTeamRestore.playerId) === String(playerId)) {
      const restore = _pmTeamRestore; _pmTeamRestore = null;
      requestAnimationFrame(function () {
        const body = panel.closest('.player-modal-body'); if (body) body.scrollTop = restore.scrollTop || 0;
        if (restore.gameId) { const btn = Array.from(panel.querySelectorAll('.pm-schedule-toggle')).find(b => b.dataset.gameId === restore.gameId); if (btn) btn.click(); }
      });
    }
  };
  let _teamCached = null;
  try {
    const _e = JSON.parse(localStorage.getItem(_teamKey) || 'null');
    if (_e && Date.now() - _e.ts < _teamTTL) _teamCached = _e.data;
  } catch (_) {}
  if (_teamCached) {
    _renderTeam(_teamCached);
    return;
  }
  panel.innerHTML = '<div class="player-modal-loading" style="padding:32px 0;"><div class="loading-spinner"></div><div>Loading team...</div></div>';
  _pmFetch(_teamUrl)
    .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
    .then(data => {
      try { localStorage.setItem(_teamKey, JSON.stringify({ ts: Date.now(), data })); } catch (_) {}
      _renderTeam(data);
    })
    .catch(() => {
      if (panel.isConnected && panel.dataset.pmTeamRequest === requestId && panel.dataset.pmTeamSeason === season) {
        window.brErrorState(panel, 'Could not load team.', () => {
          _pmLoadTeamPanel(panel, playerId, season);
        }, { compact: true });
      }
    });
}

window.pmPickTeamSeason = function (playerId, yr) {
  const panel = document.getElementById('pm-panel-team');
  if (!panel || !playerId) return;
  const season = String(yr);
  if (String(panel.dataset.pmTeamSeason || '') === season && panel.querySelector('.pm-team-wrap')) {
    return;
  }
  // Season change clears any expanded game and drops in-flight box scores.
  _pmCollapseAllSchedule(panel);
  _pmBoxGen += 1;
  panel.dataset.pmTeamSeason = season;
  panel.dataset.loaded = '1';
  _pmLoadTeamPanel(panel, playerId, season);
};

function _pmBuildTeamHTML(data) {
  const team = data.team || '';
  const pos = String(data.position || '').toUpperCase();
  const crestAbbr = team.slice(0, 2);
  const logoImg = (typeof window.brTeamBadge === 'function' && team)
    ? window.brTeamBadge(team, 'md')
    : `<div class="pm-crest" aria-hidden="true">${crestAbbr}</div>`;
  const bye = data.bye_week != null ? `Bye ${data.bye_week}` : '';
  const summarySeason = Number(data.stats_season || data.season) || '';
  const summaryMode = data.data_mode === 'projection' ? 'Projected data' : 'Actual data';
  const contextGame = (Array.isArray(data.schedule) ? data.schedule : []).find(g => !g.bye && (g.status === 'live' || g.status !== 'final'));

  const ranks = data.ranks || {};
  const rm = data.ranks_more || {};
  const pr = (rm.pass_rate && rm.pass_rate.value != null) ? Math.round(Number(rm.pass_rate.value) * 100) : null;
  const heroStats = [
    ranks.points ? `<div class="pm-hero-stat"><div class="pm-hero-label">Scoring</div><div class="pm-hero-val" style="color:${_pmTeamTierColor(ranks.points.rank, ranks.points.total)}">${_pmTeamOrdSup(ranks.points.rank)}</div></div>` : '',
    rm.plays_pg ? `<div class="pm-hero-stat"><div class="pm-hero-label">Pace</div><div class="pm-hero-val" style="color:${_pmTeamTierColor(rm.plays_pg.rank, rm.plays_pg.total)}">${_pmTeamOrdSup(rm.plays_pg.rank)}</div></div>` : '',
    pr != null ? `<div class="pm-hero-stat pm-hero-split"><div class="pm-hero-label">Pass / Run</div>
      <div class="pm-hero-splitbar"><i style="width:${pr}%;background:var(--accent)"></i><i style="width:${100 - pr}%;background:var(--border)"></i></div>
      <div class="pm-hero-splitlbl"><span>${pr}% Pass</span><span>${100 - pr}% Run</span></div></div>` : '',
  ].join('');

  const primaryProfile = pos === 'RB'
    ? [['Rush Attempts', 'rush_att'], ['Rush Yards', 'rush_yds']]
    : [['Pass Attempts', 'pass_att'], ['Pass Yards', 'pass_yds']];
  const secondaryProfile = pos === 'RB'
    ? [['Pass Attempts', 'pass_att'], ['Pass Yards', 'pass_yds']]
    : [['Rush Attempts', 'rush_att'], ['Rush Yards', 'rush_yds']];
  const profile = primaryProfile
    .map(function (m) { return _pmTeamProfileRow(pos, m[0], m[1], ranks[m[1]]); }).join('');
  const moreProfile = secondaryProfile.map(function (m) { return _pmTeamProfileRow(pos, m[0], m[1], ranks[m[1]]); }).join('')
    + [['Total Yards', 'total_yds'], ['Pass TDs', 'pass_tds'], ['Rush TDs', 'rush_tds'], ['Pass Rate', 'pass_rate'], ['Plays / Game', 'plays_pg']]
      .map(function (m) { return _pmTeamProfileRow(pos, m[0], m[1], rm[m[1]]); }).join('');

  const room = (data.depth_chart && data.depth_chart[pos]) || [];
  const roomCols = _pmTeamRoomColumns(pos, room);
  // Room list: RB rooms sort by touches descending (the column the card
  // now headlines); other positions keep the target-share sort (nulls
  // last; depth order, then original order, breaks ties). The rest sit
  // behind a Show all toggle. Slot numbers follow the sorted order.
  const _roomSortKey = pos === 'RB' ? 'touches' : 'tgt_share';
  const _roomSorted = room.map((r, i) => ({ r: r, i: i })).sort((a, b) => {
    const av = a.r[_roomSortKey] != null ? Number(a.r[_roomSortKey]) : null;
    const bv = b.r[_roomSortKey] != null ? Number(b.r[_roomSortKey]) : null;
    if (av != null && bv != null && av !== bv) return bv - av;
    if (av != null && bv == null) return -1;
    if (av == null && bv != null) return 1;
    const ao = a.r.order != null ? Number(a.r.order) : 99;
    const bo = b.r.order != null ? Number(b.r.order) : 99;
    if (ao !== bo) return ao - bo;
    return a.i - b.i;
  });
  // Share-of-room touches for the RB details line: over EVERY room row,
  // including the ones behind the Show all toggle.
  const _roomTouchTotal = pos === 'RB'
    ? room.reduce((sum, r) => sum + (r.touches != null && isFinite(Number(r.touches)) ? Number(r.touches) : 0), 0)
    : 0;
  // Top 4 render up front, unless the focus player sits deeper, in which
  // case his row takes the fourth slot (e.g. WR1 / WR2 / WR3 / WR5).
  const _roomFocusIdx = _roomSorted.findIndex(x => x.r.is_focus);
  const _roomVisibleIdx = _roomSorted.length <= 4
    ? _roomSorted.map((_, i) => i)
    : (_roomFocusIdx > 3 ? [0, 1, 2, _roomFocusIdx] : [0, 1, 2, 3]);
  const _roomRowAt = (si) => _pmTeamRoomRow(_roomSorted[si].r, si, pos, roomCols, _roomTouchTotal);
  const _roomHiddenIdx = _roomSorted.map((_, i) => i).filter(i => !_roomVisibleIdx.includes(i));
  const roomRows = room.length
    ? _roomVisibleIdx.map(_roomRowAt).join('')
      + (_roomHiddenIdx.length
        ? `<div class="pm-room-more" hidden>${_roomHiddenIdx.map(_roomRowAt).join('')}</div>`
          + '<button type="button" class="pm-room-toggle" aria-expanded="false">Show all</button>'
        : '')
    : '<div class="pm-team-depth-empty">No role data available.</div>';
  const focusRole = room.find(r => r.is_focus);
  const roleLabel = focusRole && Number(focusRole.order) === 1 ? 'Starter' : (focusRole && focusRole.order ? `Depth ${focusRole.order}` : 'Team role');
  const posLine = [pos, roleLabel].filter(Boolean).join(' · ');
  const nextContext = contextGame
    ? `Next: ${contextGame.ha === '@' ? '@ ' : 'vs '}${_pmEsc(contextGame.opponent_name || contextGame.opponent || '')}${contextGame.kickoff ? ' · ' + _pmEsc(contextGame.kickoff) : ''}`
    : (bye || `${summarySeason} ${summaryMode}`);
  // Defense-vs-position for the upcoming matchup, served by the team-tab
  // payload (best-effort; hidden when the opponent has no completed games).
  const _dvp = data.def_vs_pos_matchup || null;
  let dvpLine = '';
  if (_dvp && _dvp.rank && _dvp.total) {
    const _pct = Number(_dvp.rank) / Number(_dvp.total);
    const _tier = _pct <= 0.25 ? 1 : _pct <= 0.50 ? 2 : _pct <= 0.75 ? 3 : 4;
    const _posWord = { QB: 'QBs', RB: 'RBs', WR: 'WRs', TE: 'TEs' }[String(_dvp.pos || '').toUpperCase()] || 'players';
    const _pts = _dvp.fpts_ppr_pg != null && isFinite(Number(_dvp.fpts_ppr_pg)) ? Number(_dvp.fpts_ppr_pg).toFixed(1) : '--';
    const _effTip = (_dvp.eff != null && _dvp.eff_label) ? ` Also allowing ${_dvp.eff} ${_dvp.eff_label}.` : '';
    const _tip = 'Fantasy points allowed per game, completed games only.' + _effTip;
    dvpLine = `<div class="pm-team-dvp" title="${_pmEsc(_tip)}">`
      + `vs ${_pmEsc(_dvp.opponent)}: <b>${_pts}</b> FPTS/G allowed to ${_posWord} `
      + `<span class="game-log-matchup mt${_tier}">${_pmTeamOrdSup(Number(_dvp.rank))} easiest</span></div>`;
  }
  const roleSummary = focusRole ? '<div class="pm-role-summary">' + roomCols.map(c => {
    let v = focusRole[c.key]; if (v == null && c.fallback) v = focusRole[c.fallback];
    const suffix = c.key.includes('share') && v != null ? '%' : '';
    return `<span><small>${c.label}</small><b>${v == null ? '—' : v + suffix}${c.key === 'snap_pct' && focusRole.snap_pct_source === 'derived' ? ' <i>est.</i>' : ''}</b></span>`;
  }).join('') + '</div>' : '';
  const shareBar = _pmTeamShareBar(data);

  // "Also competing for targets": the top target earner at each other
  // receiving position, rendered when that position has any target-share
  // data at all. Omitted entirely when no other position qualifies.
  const _compPosList = pos === 'QB' ? ['RB', 'WR', 'TE'] : ['RB', 'WR', 'TE'].filter(p => p !== pos);
  const _compRows = [];
  _compPosList.forEach(p => {
    const rows = ((data.depth_chart && data.depth_chart[p]) || [])
      .filter(r => r.tgt_share != null)
      .slice().sort((a, b) => Number(b.tgt_share) - Number(a.tgt_share));
    if (rows.length) _compRows.push({ p: p, row: rows[0] });
  });
  const _competingRow = ({ p, row }) => {
    const clickable = !row.is_focus && !!row.id;
    const cls = 'pm-troom-row pm-competing-row' + (clickable ? ' pm-troom-click pm-player-link' : '');
    const attrs = clickable
      ? ` data-pid="${row.id}" data-pname="${String(row.name || '').replace(/"/g, '&quot;')}" role="button" tabindex="0"`
      : '';
    return `<div class="${cls}"${attrs}><span class="pm-troom-slot pm-competing-slot">${p}1</span><span class="pm-troom-name">${_pmEsc(row.name || '--')}${_pmTeamInjBadge(row.injury)}</span><span class="pm-troom-num">${row.tgt_share}%</span></div>`;
  };
  // Also competing sits as its own full-width card under the paired rows
  // (RB/WR/TE). A QB has no competing block: his second-row card is His
  // Top Targets instead, built from the same depth data.
  const competingHTML = (pos !== 'QB' && _compRows.length) ? `<div class="pm-team-pair-card pm-pair-competing">
      <div class="pm-section-header"><span class="pm-section-label">Also competing for targets</span></div>
      ${_compRows.map(_competingRow).join('')}
    </div>` : '';

  // QB only: his top targets, the top target earners across the WR/TE/RB
  // rooms by target share (top 4), slot chip = position + depth order.
  let topTargetsHTML = '';
  if (pos === 'QB') {
    const _ttRows = [];
    ['RB', 'WR', 'TE'].forEach(p => {
      const rows = ((data.depth_chart && data.depth_chart[p]) || [])
        .filter(r => r.tgt_share != null)
        .slice().sort((a, b) => Number(b.tgt_share) - Number(a.tgt_share));
      rows.forEach((r, idx) => _ttRows.push({ p: p, row: r, slot: p + (r.order != null ? r.order : idx + 1) }));
    });
    _ttRows.sort((a, b) => Number(b.row.tgt_share) - Number(a.row.tgt_share));
    const _ttTop = _ttRows.slice(0, 4);
    if (_ttTop.length) {
      topTargetsHTML = `<div class="pm-team-pair-card pm-pair-toptargets">
      <div class="pm-section-header"><span class="pm-section-label">His Top Targets</span></div>
      ${_ttTop.map(({ slot, row }) => {
        const clickable = !row.is_focus && !!row.id;
        const cls = 'pm-troom-row pm-competing-row' + (clickable ? ' pm-troom-click pm-player-link' : '');
        const attrs = clickable
          ? ` data-pid="${row.id}" data-pname="${String(row.name || '').replace(/"/g, '&quot;')}" role="button" tabindex="0"`
          : '';
        return `<div class="${cls}"${attrs}><span class="pm-troom-slot pm-competing-slot">${slot}</span><span class="pm-troom-name">${_pmEsc(row.name || '--')}${_pmTeamInjBadge(row.injury)}</span><span class="pm-troom-num">${row.tgt_share}%</span></div>`;
      }).join('')}
    </div>`;
    }
  }

  const otherPos = ['QB', 'RB', 'WR', 'TE'].filter(function (p) { return p !== pos; });
  const miniCols = otherPos.map(function (p) {
    const rows = (data.depth_chart && data.depth_chart[p]) || [];
    const body = rows.length ? rows.slice(0, 5).map(_pmTeamMiniItem).join('') : '<div class="pm-team-depth-empty">--</div>';
    return `<div class="pm-mini-col"><h5>${p}</h5>${body}</div>`;
  }).join('');

  const roleName = _pmLastName(data.player_name) || pos;
  const advOpen = _pmTeamAdvOpen;
  const advChev = advOpen ? '&#9662;' : '&#9656;';
  const advHint = advOpen ? 'Hide details' : 'Show details';

  const viewSeason = Number(data.stats_season || data.season) || '';
  const dataMode = data.data_mode === 'projection' ? 'projection' : 'actual';
  const modeLabel = dataMode === 'projection' ? 'projections' : 'stats';
  const seasonNote = viewSeason ? `${viewSeason} · ${modeLabel}` : modeLabel;
  // Deep link to the public NFL Teams research page (same team + season).
  const teamsPageUrl = `/nfl-teams?team=${encodeURIComponent(team)}${viewSeason ? '&season=' + encodeURIComponent(viewSeason) : ''}`;
  const teamsPageLink = `<a class="pm-teams-page-link" href="${teamsPageUrl}">Open ${team ? _pmEsc(team) : 'team'} on the NFL Teams page &raquo;</a>`;
  const availableSeasons = (data.available_seasons || []).map(Number).filter(Boolean);
  const pid = String(data.player_id || '').replace(/'/g, '');
  let seasonPills = '';
  if (availableSeasons.length > 1 && pid) {
    seasonPills = '<div class="pm-team-season-pills" role="tablist" aria-label="Team season">'
      + availableSeasons.map(function (yr) {
        const active = Number(yr) === Number(viewSeason) ? ' active' : '';
        return `<button type="button" class="pm-team-season-pill${active}" data-year="${yr}" onclick="pmPickTeamSeason('${pid}', ${yr})">${yr}</button>`;
      }).join('')
      + '</div>';
  } else if (viewSeason) {
    seasonPills = `<span class="pm-team-season">${viewSeason} ${modeLabel}</span>`;
  }

  // Offensive-line unit ratings (0-100, 100 = best) from public play-by-play.
  // Kept as their own section -- not mixed into Offense Profile -- because they
  // are a different data source (not Sleeper volume/projections) and the
  // position-relevant metric should be easy to spot. Rank bars match the
  // Offense Profile visual language; "Grade" wording is avoided so these
  // aren't read as PFF-style grades (they're league-percentile unit ratings).
  const ol = data.oline;
  let olineSec = '';
  if (ol && (ol.pass_block != null || ol.run_block != null || ol.composite != null)) {
    const primaryKey = ol.primary || '';
    const primaryLabel = primaryKey === 'run_block' ? 'run block'
      : primaryKey === 'pass_block' ? 'pass block' : 'o-line';
    const rankNote = ol.primary_rank
      ? `#${ol.primary_rank} of ${ol.total_teams} ${primaryLabel}`
      : 'rank of 32';
    const ctx = [
      ol.pressure_rate != null ? ol.pressure_rate + '% pressure' : '',
      ol.sack_rate != null ? ol.sack_rate + '% sack' : '',
      ol.line_yards != null ? ol.line_yards + ' line yds' : '',
    ].filter(Boolean).join(' · ');
    const seasonBit = (ol.season && viewSeason && Number(ol.season) !== Number(viewSeason))
      ? ` Showing ${ol.season} ratings (latest available).`
      : '';
    const skillPos = ['QB', 'RB', 'WR', 'TE'].includes(pos);
    const mkOl = (label, metric, value, rank) => {
      if (value == null || rank == null) return '';
      const isPrimary = skillPos && primaryKey === metric;
      const tipExtra = metric === 'pass_block' && ol.sack_rate != null
        ? ol.sack_rate + '% sack'
        : metric === 'run_block' && ol.line_yards != null
          ? ol.line_yards + ' line yds'
          : '';
      return _pmTeamProfileRow(pos, label, 'oline_' + metric, {
        rank: rank,
        total: ol.total_teams,
        value: Math.round(value),
        primary: isPrimary,
        primary_for: isPrimary ? pos : '',
        tip_extra: tipExtra,
      });
    };
    // All three rows render directly (primary first, then the other half
    // and overall for context): the section is three rows tall, so a
    // Show/Hide disclosure and a repeated axis only added taps and noise.
    // The methodology note sits under the rows as a plain note.
    let olineRows = '';
    if (primaryKey === 'run_block') {
      olineRows = mkOl('Run Block', 'run_block', ol.run_block, ol.run_block_rank)
        + mkOl('Pass Block', 'pass_block', ol.pass_block, ol.pass_block_rank)
        + mkOl('Overall', 'composite', ol.composite, ol.composite_rank);
    } else {
      olineRows = mkOl('Pass Block', 'pass_block', ol.pass_block, ol.pass_block_rank)
        + mkOl('Run Block', 'run_block', ol.run_block, ol.run_block_rank)
        + mkOl('Overall', 'composite', ol.composite, ol.composite_rank);
    }
    if (olineRows) {
      olineSec = `<div class="pm-team-sec pm-oline-sec">
      <div class="pm-section-header"><span class="pm-section-label">Offensive Line</span><span class="pm-team-secnote">${rankNote}</span></div>
      ${olineRows}
      <div class="pm-team-note">0&ndash;100 unit rating (100 = best), from public play-by-play, not a commercial blocker grade. Bar = league rank (full bar = 1st).${ctx ? ' ' + ctx + '.' : ''}${seasonBit} <a class="pm-oline-link" href="/oline-rankings${ol.season ? '/' + ol.season : ''}" target="_blank" rel="noopener">Full rankings</a></div>
    </div>`;
    }
  }

  const scheduleSec = _pmBuildScheduleHTML(data);

  // Usage-by-week card: the right half of the Room / Usage pair. Built from
  // the payload's focus_weekly series (played weeks only, from the
  // weekly-metrics store). The metric is position-dependent: RBs are used
  // on touches, QBs on pass attempts, WR/TE on targets; when the position's
  // own metric has no data the card falls back through the other series
  // rather than showing the wrong stat. Bars need 2+ weeks; each summary
  // row hides when its data is absent; the whole card is omitted when the
  // series carries nothing renderable.
  const _fw = (Array.isArray(data.focus_weekly) ? data.focus_weekly : [])
    .filter(p => p && isFinite(Number(p.week)))
    .map(p => ({ week: Number(p.week), targets: p.targets, carries: p.carries, touches: p.touches, pass_att: p.pass_att, snap_share: p.snap_share }))
    .sort((a, b) => a.week - b.week);
  let usageCard = '';
  if (_fw.length) {
    const _metricDefs = [
      { key: 'touches', noun: 'Touches', low: 'touches', sing: 'touch' },
      { key: 'targets', noun: 'Targets', low: 'targets', sing: 'target' },
      { key: 'pass_att', noun: 'Pass attempts', low: 'pass attempts', sing: 'pass attempt' },
      { key: 'carries', noun: 'Carries', low: 'carries', sing: 'carry' },
    ];
    const _seriesFor = (key) => _fw.map(p => (p[key] != null && isFinite(Number(p[key]))) ? Number(p[key]) : null);
    const _wantKey = pos === 'RB' ? 'touches' : pos === 'QB' ? 'pass_att' : 'targets';
    let _metric = _metricDefs.find(m => m.key === _wantKey) || _metricDefs[1];
    let _mvals = _seriesFor(_metric.key);
    if (!_mvals.some(v => v != null)) {
      for (const m of _metricDefs) {
        const vs = _seriesFor(m.key);
        if (vs.some(v => v != null)) { _metric = m; _mvals = vs; break; }
      }
    }
    const _hasMetric = _mvals.some(v => v != null);
    let _bars = '';
    if (_fw.length >= 2 && _hasMetric) {
      const _vals = _mvals.map(v => v || 0);
      const _mx = Math.max.apply(null, _vals);
      const _mn = Math.min.apply(null, _vals);
      _bars = '<div class="pm-recent-bars pm-usage-wk-bars">' + _fw.map((p, i) => {
        const v = _vals[i];
        const h = _mx > 0 ? Math.max(6, Math.round(v / _mx * 100)) : 6;
        const low = v === _mn && _mn < 0.6 * _mx;
        return '<div class="pm-recent-col">'
          + `<span class="pm-recent-val">${_mvals[i] != null ? _mvals[i] : ''}</span>`
          + `<div class="pm-recent-track"><div class="pm-recent-bar${low ? ' pm-bar-low' : ''}" style="height:${h}%"></div></div>`
          + `<span class="pm-recent-wk">W${p.week}</span></div>`;
      }).join('') + '</div>';
    }
    // The two summaries share one divided two-cell row, label stacked
    // over value in each cell so the full values always show.
    let _sums = '';
    if (_hasMetric) {
      const _cells = [];
      const _last3 = _mvals.filter(v => v != null).slice(-3);
      if (_last3.length) {
        const _avg = _last3.reduce((a, b) => a + b, 0) / _last3.length;
        _cells.push(`<div class="pm-usage-sumcell"><span>${_metric.noun}, last ${_last3.length} week${_last3.length === 1 ? '' : 's'}</span><b>${_avg.toFixed(1)} / game</b></div>`);
      }
      let _hi = null;
      _fw.forEach((p, i) => { if (_mvals[i] != null && (_hi == null || _mvals[i] > _hi.v)) _hi = { v: _mvals[i], w: p.week }; });
      if (_hi) _cells.push(`<div class="pm-usage-sumcell"><span>Season high</span><b>${_hi.v} ${_metric.sing}${_hi.v === 1 ? '' : 's'} · Week ${_hi.w}</b></div>`);
      if (_cells.length) _sums = `<div class="pm-usage-summaries">${_cells.join('')}</div>`;
    }
    if (_bars || _sums) {
      usageCard = `<div class="pm-team-pair-card pm-pair-usage">
        <div class="pm-section-header"><span class="pm-section-label">Usage by Week</span></div>
        ${_bars}${_sums}
      </div>`;
    }
  }

  // Week by Week card: the left half of the second paired row. Last 3
  // played weeks only, one compact line per week, position-shaped like
  // the usage chart: RB car/tgt/touch, QB att/rush, WR/TE tgt (plus
  // carries when a week actually has one), snap % last. Most recent
  // week first. Rows spread evenly to fill the paired card's height.
  let wbwCard = '';
  if (_fw.length) {
    const _wbwRows = _fw.slice(-3).reverse().map(p => {
      const parts = [];
      if (pos === 'QB') {
        if (p.pass_att != null) parts.push(`${p.pass_att} att`);
        if (p.carries != null) parts.push(`${p.carries} rush`);
      } else if (pos === 'RB') {
        if (p.carries != null) parts.push(`${p.carries} car`);
        if (p.targets != null) parts.push(`${p.targets} tgt`);
        if (p.touches != null) parts.push(`${p.touches} touch`);
      } else {
        if (p.targets != null) parts.push(`${p.targets} tgt`);
        if (p.carries != null && Number(p.carries) > 0) parts.push(`${p.carries} car`);
      }
      if (p.snap_share != null && isFinite(Number(p.snap_share))) {
        parts.push(`${(Math.round(Number(p.snap_share) * 10) / 10).toFixed(1)}% snap`);
      }
      return parts.length ? `<div class="pm-wbw-row"><span class="pm-wbw-wk">Week ${p.week}</span><b>${parts.join(' · ')}</b></div>` : '';
    }).join('');
    if (_wbwRows) {
      wbwCard = `<div class="pm-team-pair-card pm-pair-wbw">
        <div class="pm-section-header"><span class="pm-section-label">Week by Week</span></div>
        <div class="pm-wbw-rows">${_wbwRows}</div>
      </div>`;
    }
  }

  // RB situational usage is the right half of the second paired row. It
  // loads async and may legitimately have no data, so the card starts
  // hidden; _pmLoadUsageBars unhides it only when bars actually render.
  const _sitCard = pos === 'RB'
    ? `<div class="pm-team-pair-card pm-pair-situational" hidden><div class="pm-usage-bars-wrap" data-team="${_pmEsc(team)}" data-season="${summarySeason}" data-focus="${_pmEsc(data.player_name || '')}"></div></div>`
    : '';
  // Second paired row: Week by Week on the left; on the right, His Top
  // Targets (QB), the situational card (RB), or the team target share
  // card (WR/TE). Either side may be absent; a lone card goes full width.
  const _shareCard = (pos === 'WR' || pos === 'TE') && shareBar
    ? `<div class="pm-team-pair-card pm-pair-share">${shareBar}</div>`
    : '';
  const _pair2Right = pos === 'QB' ? topTargetsHTML : pos === 'RB' ? _sitCard : _shareCard;
  const _pair2Html = (wbwCard || _pair2Right)
    ? `<div class="pm-team-pair pm-team-pair2${wbwCard && _pair2Right ? '' : ' pm-team-pair-solo'}">${wbwCard}${_pair2Right}</div>`
    : '';

  // Room footnote: names the season the usage actually came from (the
  // backend pins it via usage_timeframe) and how far the weekly series
  // runs, so the card's basis reads true next to every other card.
  const _usageSeason = data.usage_timeframe ? data.usage_timeframe.season : null;
  // The footnote's "through Week N" is the weekly store's edge for the
  // season (usage_timeframe.through_week), not the focus player's last
  // played week: his bye in the latest week used to make the card read
  // a week behind while the store already held that week's data.
  const _maxFwWeek = (data.usage_timeframe && data.usage_timeframe.through_week)
    || (_fw.length ? Math.max.apply(null, _fw.map(p => p.week)) : null);
  const _touchDef = pos === 'RB' ? ' Touch = carries + receptions.' : '';
  const roomNote = data.roster_timeframe && data.roster_timeframe.historical_unavailable
    ? `Historical depth charts are unavailable. This is the current roster; injuries are current, while usage is from ${_usageSeason != null ? _usageSeason : 'the latest available season'}.${_touchDef} PPR PPG uses PPR scoring. Tap any teammate to open their card.`
    : `Current Sleeper depth order and injuries.${_usageSeason != null ? ` All usage is ${_usageSeason}${_maxFwWeek ? ` through Week ${_maxFwWeek}` : ''}.` : ''}${_touchDef} PPR PPG uses PPR scoring. Tap any teammate to open their card.`;

  return `<div class="pm-team-wrap">
    <div class="pm-team-header">
      <div class="pm-team-wm" aria-hidden="true">${_pmEsc(team)}</div>
      <div class="pm-team-headtop">
        ${logoImg}
        <div class="pm-team-header-text">
          <div class="pm-team-name">${data.team_name || team}</div>
          <div class="pm-team-meta">${posLine}</div>
          <div class="pm-team-next">${nextContext}</div>${dvpLine}
        </div>
        <div class="pm-team-headright">${seasonPills}${teamsPageLink}</div>
      </div>
      ${data.team_timeframe && !data.team_timeframe.season_team_confirmed ? '<div class="pm-team-context-warning">No team record was found for this player in the selected season; current-team context is shown separately.</div>' : ''}
      ${heroStats ? '<div class="pm-team-herostats">' + heroStats + '</div>' : ''}
    </div>
    <div class="pm-team-pair${usageCard ? '' : ' pm-team-pair-solo'}">
      <div class="pm-team-pair-card pm-pair-room">
        <div class="pm-section-header"><span class="pm-section-label">Depth Chart / Competition</span></div>
        ${roleSummary}
        <div class="pm-team-usage pm-room-${pos.toLowerCase()}">
          <div class="pm-troom-row pm-troom-head"><span></span><span>${pos} Room</span>${roomCols.map(c => `<span class="pm-col-${c.key}">${c.label}</span>`).join('')}</div>
          ${roomRows}
        </div>
        <div class="pm-team-note">${roomNote}</div>
      </div>
      ${usageCard}
    </div>
    ${_pair2Html}
    ${competingHTML ? `<div class="pm-team-fullrow">${competingHTML}</div>` : ''}
    <div class="pm-team-sec pm-environment-sec">
      <div class="pm-section-header"><span class="pm-section-label">Offensive Environment</span></div>
      ${profile}
      <div class="pm-team-note">Bar = team rank of 32 (full bar = 1st). Volume and tendency ranks are neutral context, not a player grade.${dataMode === 'projection' ? ' Values are Sleeper season projections aggregated by team.' : ''}</div>
      <button type="button" class="pm-section-header pm-section-collapsible pm-team-adv-toggle" aria-expanded="${advOpen ? 'true' : 'false'}" aria-controls="pmTeamAdvBody">
        <span class="pm-collapse-chevron" aria-hidden="true">${advChev}</span>
        <span class="pm-section-label">More team ranks</span>
        <span class="pm-collapse-hint">${advHint}</span>
      </button>
      <div class="pm-team-adv-body" id="pmTeamAdvBody"${advOpen ? '' : ' hidden'}>
        ${moreProfile}
      </div>
    </div>
    ${olineSec}
    ${scheduleSec}
    <div class="pm-team-sec pm-other-sec">
      <button type="button" class="pm-section-header pm-section-collapsible pm-other-toggle" aria-expanded="${_pmTeamOtherOpen ? 'true' : 'false'}" aria-controls="pmTeamRosterBody">
        <span class="pm-collapse-chevron" aria-hidden="true">${_pmTeamOtherOpen ? '&#9662;' : '&#9656;'}</span><span class="pm-section-label">Full Roster / Reference</span>
      </button>
      <div class="pm-team-depth pm-other-body" id="pmTeamRosterBody"${_pmTeamOtherOpen ? '' : ' hidden'}><div class="pm-mini-grid">${miniCols}</div></div>
    </div>
  </div>`;
}


function _pmSyncDisclosure(button, body, open) {
  if (!button) return;
  button.setAttribute('aria-expanded', String(!!open));
  if (body) body.hidden = !open;
  const chev = button.querySelector('.pm-collapse-chevron, span[aria-hidden="true"]');
  if (chev) chev.innerHTML = open ? '&#9662;' : '&#9656;';
  const hint = button.querySelector('.pm-collapse-hint');
  if (hint) hint.textContent = open ? 'Hide details' : 'Show details';
}

function _pmWireTeamPanel(panel, playerId) {
  if (!panel) return;
  panel.dataset.pmPlayerId = String(playerId || '');

  // Load RB situational usage bars (async, non-blocking)
  try {
    const usageWrap = panel.querySelector('.pm-usage-bars-wrap');
    if (usageWrap) {
      const team = usageWrap.dataset.team || '';
      const season = usageWrap.dataset.season || String(new Date().getFullYear());
      const focus = usageWrap.dataset.focus || '';
      // Season totals (no week param).
      _pmLoadUsageBars(usageWrap, team, season, focus);
    }
  } catch (_) {}

  const openTeammate = function (row) {
    const pid = row && row.dataset.pid, pname = row && row.dataset.pname;
    if (!pid || typeof openPlayerModal !== 'function') return;
    const openItem = panel.querySelector('.pm-schedule-item.is-open');
    _pmTeamNavHistory.push({
      playerId: String(playerId),
      playerName: (document.querySelector('.player-modal-name') || {}).textContent || '',
      season: panel.dataset.pmTeamSeason,
      scrollTop: panel.closest('.player-modal-body') ? panel.closest('.player-modal-body').scrollTop : 0,
      advOpen: _pmTeamAdvOpen,
      scheduleOpen: _pmTeamSchedOpen,
      otherOpen: _pmTeamOtherOpen,
      gameId: openItem ? (openItem.querySelector('.pm-schedule-toggle') || {}).dataset.gameId : ''
    });
    _pmStopBoxLiveRefresh();
    openPlayerModal(pid, pname, { force: true, tab: 'team', teamSeason: panel.dataset.pmTeamSeason, teamNavigation: true });
  };

  // data-pid is also metadata for charts/trends.  Only an explicitly
  // interactive player row is a navigation target, for both pointer and
  // keyboard activation.
  const findPlayerNavTarget = function (target) {
    const row = target && target.closest && target.closest('.pm-player-link[data-pid][role="button"]');
    return row && panel.contains(row) ? row : null;
  };

  panel.onclick = function (e) {
    const target = e.target;
    const back = target.closest && target.closest('.pm-team-back');
    if (back) {
      const prev = _pmTeamNavHistory.pop();
      if (!prev) return;
      _pmTeamAdvOpen = prev.advOpen; _pmTeamSchedOpen = prev.scheduleOpen; _pmTeamOtherOpen = prev.otherOpen;
      openPlayerModal(prev.playerId, prev.playerName, { force: true, tab: 'team', teamSeason: prev.season, teamNavigation: true,
        restoreTeam: prev });
      return;
    }
    const nav = findPlayerNavTarget(target);
    if (nav) { e.preventDefault(); openTeammate(nav); return; }
    const roomTgl = target.closest && target.closest('.pm-room-toggle');
    if (roomTgl) {
      const more = panel.querySelector('.pm-room-more');
      const open = more ? more.hidden : false;
      if (more) more.hidden = !open;
      roomTgl.setAttribute('aria-expanded', String(open));
      roomTgl.textContent = open ? 'Show less' : 'Show all';
      return;
    }
    const adv = target.closest && target.closest('.pm-team-adv-toggle');
    if (adv) { _pmTeamAdvOpen = !_pmTeamAdvOpen; _pmSyncDisclosure(adv, panel.querySelector('.pm-team-adv-body'), _pmTeamAdvOpen); return; }
    const sched = target.closest && target.closest('.pm-team-sched-toggle');
    if (sched) { _pmTeamSchedOpen=!_pmTeamSchedOpen; const body=panel.querySelector('.pm-team-sched-body'); sched.setAttribute('aria-expanded',String(_pmTeamSchedOpen)); if(body) body.hidden=!_pmTeamSchedOpen; if(!_pmTeamSchedOpen)_pmCollapseAllSchedule(panel); return; }
    const other=target.closest && target.closest('.pm-other-toggle');
    if(other){ _pmTeamOtherOpen=!_pmTeamOtherOpen; _pmSyncDisclosure(other, panel.querySelector('.pm-other-body'), _pmTeamOtherOpen); return; }
    const game=target.closest && target.closest('.pm-schedule-toggle');
    if(game){ const item=game.closest('.pm-schedule-item'); if(item)_pmExpandScheduleGame(panel,item); return; }
    const pill=target.closest && target.closest('.pm-boxscore-team-pill');
    if(pill){ const host=pill.closest('.pm-boxscore'); if(host&&host._pmBoxPayload)_pmRenderBoxInto(host,host._pmBoxPayload,pill.dataset.boxTeam,host._pmFocusPid); }
  };
  panel.onkeydown = function(e){
    if (!(e.key === 'Enter' || e.key === ' ' || e.key === 'Spacebar')) return;
    const row=findPlayerNavTarget(e.target);
    if(row){e.preventDefault();openTeammate(row);}
  };
  const wrap=panel.querySelector('.pm-team-wrap');
  if(wrap && _pmTeamNavHistory.length){ const prev=_pmTeamNavHistory[_pmTeamNavHistory.length-1]; wrap.insertAdjacentHTML('afterbegin', `<button type="button" class="pm-team-back" aria-label="Back to ${_pmEsc(prev.playerName)}">&#8592; Back to ${_pmEsc(prev.playerName)}</button>`); }
}
function pmPrefetchTabs() {
  // Warm the Team tab in the background so tapping it is instant. The fetch
  // populates the same localStorage entry _pmLoadTeamPanel reads, so the tab
  // renders from cache on open. Runs idle/low-priority so it never competes
  // with the visible Overview render. Does not switch tabs.
  try {
    const pmTabBar = document.getElementById('pmTabBar');
    if (!pmTabBar || !pmTabBar.dataset.pmHasTeam) return;
    const playerId = pmTabBar.dataset.pmPlayerId;
    const season = pmTabBar.dataset.pmSeason || String(new Date().getFullYear());
    if (!playerId) return;
    const teamUrl = '/api/player-team/' + encodeURIComponent(playerId) + '?season=' + encodeURIComponent(season);
    const teamKey = 'pm_team_v3_' + teamUrl;
    const teamTTL = 10 * 60 * 1000;
    try {
      const cached = JSON.parse(localStorage.getItem(teamKey) || 'null');
      if (cached && Date.now() - cached.ts < teamTTL) return; // already warm
    } catch (_) {}
    const doFetch = function () {
      _pmFetch(teamUrl, 15000)
        .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
        .then(data => {
          try { localStorage.setItem(teamKey, JSON.stringify({ ts: Date.now(), data })); } catch (_) {}
        })
        .catch(() => {});
    };
    if (typeof requestIdleCallback === 'function') {
      requestIdleCallback(doFetch, { timeout: 3000 });
    } else {
      setTimeout(doFetch, 1200);
    }
  } catch (_) {}
}

// One weekly bar chart with an amber trend line traced through the bar
// tops (mock: Breakout frame). Blue bars; the lowest bar is muted when it
// sits well below the series max. Values sit above the bars, week labels
// below. Returns '' for fewer than 2 points so a chart never renders on a
// sliver of data.
function _pmBkWeeklyChart(title, points, opts) {
  const pts = (points || []).filter(p =>
    p && p.week != null && p.value != null && isFinite(Number(p.value)));
  if (pts.length < 2) return '';
  const vals = pts.map(p => Number(p.value));
  const maxVal = Math.max.apply(null, vals);
  const minVal = Math.min.apply(null, vals);
  const scaleMax = (opts && opts.max) || (maxVal > 0 ? maxVal : 1);
  const fmt = (opts && opts.fmt) || (v => String(Math.round(v)));
  const base = 66, maxH = 50;
  const barH = v => Math.max(2, Math.round(v / scaleMax * maxH * 10) / 10);
  let inner = '';
  pts.forEach((p, i) => {
    const v = Number(p.value);
    const h = barH(v);
    const x = 13 + 60 * i, cx = x + 17, y = base - h;
    const low = v === minVal && minVal < 0.6 * maxVal;
    inner += `<rect class="pm-bk-bar${low ? ' pm-bk-bar-low' : ''}" x="${x}" y="${y}" width="34" height="${h}" rx="3"/>`;
    inner += `<text class="pm-bk-val" x="${cx}" y="${y - 5}">${_pmEsc(fmt(v))}</text>`;
    inner += `<text class="pm-bk-wk" x="${cx}" y="80">W${p.week}</text>`;
  });
  const linePts = pts.map((p, i) => `${13 + 60 * i + 17},${base - barH(Number(p.value))}`).join(' ');
  const dots = pts.map((p, i) =>
    `<circle class="pm-bk-dot" cx="${13 + 60 * i + 17}" cy="${base - barH(Number(p.value))}" r="3"/>`).join('');
  return `<div class="pm-bk-chart">
    <div class="pm-section-header"><span class="pm-section-label">${_pmEsc(title)}</span></div>
    <svg class="pm-bk-svg" viewBox="0 0 ${60 * pts.length} 88" role="img" aria-label="${_pmEsc(title)}">${inner}<polyline class="pm-bk-line" points="${linePts}"/>${dots}</svg>
  </div>`;
}

// ── Grade verdict for a weekly breakout call ─────────────────────────────────
// Mirrors the Breakout page's grade pill + receipt (_boGradePillHtml /
// _boGradeReceiptHtml in app.py): the same bars, the same pass marks,
// the grader's own stored verdict -- never recomputed here. The pill
// toggles the receipt ("why this grade") open. The pill is the solid
// design (11px/800 white on the grade color, radius 6px), styled inline
// so it renders identically whatever order the board's pill CSS lands;
// it carries aria-label, never title (a title would be upgraded into a
// tooltip bubble pinned to the card edge).
function pmToggleBkGradeReceipt(btn, id) {
  const el = document.getElementById(id);
  if (!el) return;
  const show = el.hidden;
  el.hidden = !show;
  if (btn) btn.setAttribute('aria-expanded', show ? 'true' : 'false');
}

function _pmBkGradeReceiptHtml(data, receiptId) {
  const d = (data && data.grade_detail) || {};
  const fmtDelta = (v) => {
    if (v == null || isNaN(parseFloat(v))) return null;
    const n = parseFloat(v);
    return (n >= 0 ? '+' : '') + n.toFixed(1);
  };
  const check = '<svg viewBox="0 0 12 12" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M2 6.5 4.8 9 10 3"/></svg>';
  const cross = '<svg viewBox="0 0 12 12" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M3 3l6 6M9 3l-6 6"/></svg>';
  const row = (label, value, bar, ok) => `<div class="bo-rc-row"><span class="bo-rc-mark ${ok ? 'bo-rc-pass' : 'bo-rc-fail'}">${ok ? check : cross}</span><span class="bo-rc-label">${label}</span><span class="bo-rc-value">${value}</span><span>${bar}</span></div>`;
  let rows = '';
  const ppg = fmtDelta(d.ppg_delta);
  if (ppg !== null) rows += row('Production', ppg + ' PPG', 'bar +2.0', parseFloat(d.ppg_delta) >= 2.0);
  const opp = fmtDelta(d.opp_delta);
  if (opp !== null) rows += row('Role (touches)', opp + ' per game', 'bar +2.0', parseFloat(d.opp_delta) >= 2.0);
  const snap = fmtDelta(d.snap_delta);
  if (snap !== null) {
    const snapOk = parseFloat(d.snap_delta) >= 8.0 && (d.opp_delta == null || parseFloat(d.opp_delta) >= 0);
    rows += row('Role (snap share)', snap + ' pts', 'bar +8.0', snapOk);
  }
  if (!rows && d.outcome_games == null && !d.reason) return '';
  const reason = d.reason ? `<div class="bo-rc-foot">${_pmEsc(d.reason)}</div>` : '';
  const foot = d.outcome_games != null ? `<div class="bo-rc-foot">Graded over ${d.outcome_games} game${d.outcome_games === 1 ? '' : 's'}</div>` : '';
  return `<div class="bo-receipt" id="${receiptId}" hidden>${rows}${reason}${foot}</div>`;
}

function _pmBkGradeHtml(data) {
  const g = data && data.grade;
  if (g !== 'hit' && g !== 'partial' && g !== 'miss') {
    // No verdict yet: a historical call still tracking shows its live
    // forecast when one exists, else a plain still-tracking line. A
    // forecast is not a grade and is labeled as one.
    if (data && data.historical_call) {
      const fc = data.forecast || null;
      const wk = data.as_of_week != null ? `Week ${Number(data.as_of_week) + 1}` : 'that week';
      if (fc && fc.band_label) {
        return `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-top:10px;">
                  <span class="bo-fc-chip" title="Live projection from the games played so far. A forecast is not a grade.">Forecast: ${_pmEsc(fc.band_label)}</span>
                  <span style="font-size:11px;color:var(--text-muted);">Still tracking the ${wk} call - graded over the 3 weeks after the call.</span>
                </div>`;
      }
      return `<div style="font-size:11.5px;color:var(--text-muted);margin-top:10px;">Still tracking the ${wk} call - graded over the 3 weeks after the call.</div>`;
    }
    return '';
  }
  const label = g === 'hit' ? 'HIT' : (g === 'partial' ? 'PARTIAL' : 'MISS');
  const receiptId = 'pm-bk-grc-' + String(data.as_of_week != null ? data.as_of_week : 'x');
  const receiptHtml = _pmBkGradeReceiptHtml(data, receiptId);
  const pillColor = g === 'hit' ? '#16a34a' : (g === 'partial' ? '#d97706' : '#dc2626');
  const pillStyle = `background:${pillColor};color:#fff;font-size:11px;font-weight:800;letter-spacing:0.05em;padding:3px 10px;border:0;border-radius:6px;`;
  const pillHtml = receiptHtml
    ? `<button type="button" style="${pillStyle}cursor:pointer;" onclick="pmToggleBkGradeReceipt(this, '${receiptId}')" aria-expanded="false" aria-controls="${receiptId}" aria-label="Why this grade?">${label}</button>`
    : `<span style="${pillStyle}display:inline-block;">${label}</span>`;
  return `<div style="display:flex;align-items:center;gap:10px;margin-top:12px;">
            <span style="font-size:11px;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:var(--text-muted);">Verdict</span>
            ${pillHtml}
          </div>${receiptHtml}`;
}

// ── Weekly (in-season) breakout tab builder ──────────────────────────────────
// Renders the current-season usage-based read in the mock layout: a top row
// with the Role Change Score card (classification kind line, tier, definition,
// confidence folded in) beside the "Why the role is growing" card, then the
// weekly charts, the main risk, a compact baseline->recent usage comparison,
// and data freshness. Provisional signals and unavailable data are clearly
// marked. No DOM side effects.
function _buildWeeklyBkTabHTML(data) {
  const score = Math.round(parseFloat(data.breakout_score != null ? data.breakout_score : (data.breakout_opportunity_score || 0)));
  const conf  = Math.round(parseFloat(data.confidence != null ? data.confidence : (data.confidence_score || 0)));
  const cls   = data.classification || 'watchlist';
  const clsLabel = data.classification_label ||
    ({emerging_breakout:'Emerging Breakout', provisional_emerging:'Provisional Emerging', temporary_opportunity:'Temporary Opportunity', watchlist:'Watchlist'}[cls] || cls);

  // Score drives the tier word.
  let tier = 'Low';
  if (score >= 60)      { tier = 'Strong'; }
  else if (score >= 42) { tier = 'Notable'; }
  else if (score >= 18) { tier = 'Modest'; }

  const provisional = data.provisional === true;
  const weeksStale  = parseInt(data.weeks_stale || 0, 10) || 0;
  const asOfWeek    = data.as_of_week;
  // The call's week, labeled up top: a historical card must say which
  // week's call it is, not just "In season". The label names the week
  // the breakout is FOR (the stored as_of_week + 1; the API's
  // breakout_call.label already carries that naming).
  const callLabel   = (data.breakout_call && data.breakout_call.label)
    || (data.historical_call && asOfWeek != null ? 'Week ' + (Number(asOfWeek) + 1) : null);

  // ── Row 1: score card + why card ───────────────────────────────────────────
  const isInitial  = data.score_basis === 'initial_role';
  const provPill   = provisional
    ? `<span title="Limited current-season sample; read as an early signal."
         style="padding:3px 9px;border-radius:var(--radius-pill);background:var(--surface-2,rgba(255,255,255,0.06));
         color:var(--text-muted);font-size:11px;font-weight:700;text-transform:none;letter-spacing:0;">Provisional</span>`
    : '';
  const scoreCard = `
    <div class="pm-bk-card">
      <div class="pm-bk-kind">In season · ${callLabel ? _pmEsc(callLabel) + ' call · ' : ''}${_pmEsc(clsLabel)}${provPill}</div>
      <div class="pm-bk-title">${isInitial ? 'Initial Role Score' : 'Role Change Score'}</div>
      <div class="pm-bk-score-big">${score}</div>
      <div class="pm-bk-tier">${isInitial ? 'No prior NFL baseline' : tier + ' role change'}</div>
      <div class="pm-bk-def">${isInitial
        ? 'How strong his role is in his first NFL games, scored on its own with no prior baseline.'
        : 'How much his role has grown compared with his early-season baseline.'}</div>
      <div class="pm-bk-conf">Confidence ${conf} · evidence strength</div>
    </div>`;

  // ── Why (concise reasons) ──────────────────────────────────────────────────
  const reasons = Array.isArray(data.reasons) ? data.reasons.filter(Boolean).slice(0, 3)
                : String(data.key_reasons || '').split('\n').map(r => r.trim()).filter(Boolean).slice(0, 3);
  const whyCard = reasons.length ? `
    <div class="pm-bk-card">
      <div class="pm-bk-card-h">Why the role is growing</div>
      <ul class="pm-bk-why-list">${reasons.map(r => `<li>${_pmEsc(r)}</li>`).join('')}</ul>
    </div>` : '';

  let html = `<div class="pm-bk-top${whyCard ? '' : ' pm-bk-top-solo'}">${scoreCard}${whyCard}</div>`;
  html += _pmBkGradeHtml(data);

  // ── Weekly charts: snap share + targets, bars with amber trend lines ───────
  const wkSeries = Array.isArray(data.weekly_series) ? data.weekly_series : [];
  const snapPts = wkSeries.filter(p => p && p.snap_share != null)
    .map(p => ({ week: p.week, value: Number(p.snap_share) }));
  const tgtPts = wkSeries.filter(p => p && p.targets != null)
    .map(p => ({ week: p.week, value: Number(p.targets) }));
  const wkCharts = [
    _pmBkWeeklyChart('Snap share by week', snapPts,
      { max: 100, fmt: v => (Math.round(v * 10) / 10).toFixed(1) }),
    _pmBkWeeklyChart('Targets by week', tgtPts,
      { fmt: v => String(Math.round(v)) }),
  ].filter(Boolean);
  if (wkCharts.length) {
    html += `<div class="pm-bk-charts${wkCharts.length === 1 ? ' pm-bk-charts-1' : ''}">${wkCharts.join('')}</div>`;
  }

  // ── Usage comparison (baseline -> recent) ──────────────────────────────────
  const usage = Array.isArray(data.usage_comparison) ? data.usage_comparison : [];
  if (usage.length) {
    html += `<hr class="pm-section-divider">`;
    html += `<div class="pm-section-header"><span class="pm-section-label">Usage: baseline → recent</span></div>`;
    html += `<div style="display:flex;flex-direction:column;gap:5px;">`;
    usage.slice(0, 5).forEach(u => {
      const unit = u.unit || '';
      const fmt  = (v) => (v == null ? 'n/a' : (unit === '%' ? Math.round(v) + '%' : (Math.round(v * 10) / 10)));
      const d    = u.delta;
      const dColor = d == null ? 'var(--text-muted)' : (d >= 0 ? '#10b981' : '#f59e0b');
      const dStr = d == null ? '' : (d >= 0 ? '↑ +' : '↓ ') + fmt(Math.abs(d)).toString().replace('%','') + (unit === '%' ? 'pp' : '');
      html += `<div style="display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:12.5px;">
                 <span style="color:var(--text-muted);">${_pmEsc(u.label || u.key)}</span>
                 <span style="display:flex;align-items:center;gap:8px;">
                   <span style="color:var(--text);font-variant-numeric:tabular-nums;">${u.baseline == null ? 'Initial role: ' : fmt(u.baseline) + ' → '}<strong>${fmt(u.recent)}</strong></span>
                   <span style="color:${dColor};font-weight:700;min-width:52px;text-align:right;font-variant-numeric:tabular-nums;">${dStr}</span>
                 </span>
               </div>`;
    });
    html += `</div>`;
  }

  // ── Main risk ───────────────────────────────────────────────────────────────
  const risks = Array.isArray(data.risks) ? data.risks.filter(Boolean) : [];
  if (risks.length) {
    html += `<hr class="pm-section-divider">`;
    html += `<div style="display:flex;gap:9px;align-items:flex-start;background:rgba(245,158,11,0.08);
               border:1px solid rgba(245,158,11,0.22);border-radius:9px;padding:9px 11px;">
               <span style="color:#f59e0b;margin-top:1px;flex-shrink:0;"><i class="fa-solid fa-triangle-exclamation" aria-hidden="true"></i></span>
               <div style="font-size:12.5px;color:var(--text-muted);line-height:1.45;">
                 <span style="font-weight:700;color:var(--text);">Main risk:</span> ${_pmEsc(risks[0])}
                 ${risks.length > 1 ? `<span style="display:block;margin-top:3px;opacity:0.8;">${_pmEsc(risks[1])}</span>` : ''}
               </div>
             </div>`;
  }

  // ── Freshness footer ─────────────────────────────────────────────────────────
  const evalWeeks = Array.isArray(data.evaluated_weeks) ? data.evaluated_weeks : [];
  const recentWeeks = Array.isArray(data.recent_weeks) ? data.recent_weeks : [];
  const baseWeeks = Array.isArray(data.baseline_weeks) ? data.baseline_weeks : [];
  let freshBits = [];
  if (asOfWeek != null) freshBits.push(`Through week ${_pmEsc(asOfWeek)}`);
  if (recentWeeks.length) freshBits.push(`recent: wk ${recentWeeks.join(', ')}`);
  if (baseWeeks.length)   freshBits.push(`baseline: wk ${baseWeeks.join(', ')}`);
  if (weeksStale >= 1)    freshBits.push(`${weeksStale} wk stale`);
  if (freshBits.length) {
    html += `<div style="font-size:11px;color:var(--text-muted);margin-top:10px;text-align:right;">${_pmEsc(freshBits.join(' · '))}</div>`;
  }

  return html;
}

// ── Breakout tab HTML builder (returns HTML string, no DOM side effects) ─────
function _buildBkTabHTML(data, scoreColor) {
  // Headline = the 0-100 breakout SCORE: a blend of the opportunity-weighted
  // aggregate score and the model's hit probability (server-computed breakout_blend).
  // The fitted model can't weight opportunity (collinear with readiness + tiny
  // samples), so ranking on probability alone buried opportunity-rich players; the
  // blend puts opportunity back in. The model's raw hit chance is shown below it.
  const prob    = data.hit_probability != null ? parseFloat(data.hit_probability) : null;
  const probPct = prob != null ? Math.round(prob * 100) : null;
  const blend   = data.breakout_blend != null ? parseFloat(data.breakout_blend)
                : (prob != null ? prob : null);           // fallback: probability
  const score   = blend != null ? Math.round(blend * 100) : null;   // 0-100 headline
  // Tier + color from the blended score.
  let tier = 'Low', probColor = '#6b7280';
  if (score != null) {
    if (score >= 50)      { tier = 'Elite';    probColor = '#10b981'; }
    else if (score >= 38) { tier = 'High';     probColor = '#3b82f6'; }
    else if (score >= 25) { tier = 'Moderate'; probColor = '#f59e0b'; }
    else                  { tier = 'Low';      probColor = '#6b7280'; }
  }
  // Drive the whole modal's accent off the headline so the PPG tile, score and bars
  // agree. Fall back to the passed color when there's no score.
  scoreColor = score != null ? probColor : (scoreColor || '#3b82f6');

  const reasons = (data.key_reasons || '').split('\n')
    .map(r => r.replace(/^[•\-]\s*/, '').trim())
    .filter(r => r.length > 0)
    // Role fit is rendered as a dedicated chip below - drop the text duplicate.
    .filter(r => !/role fit for vacated targets/i.test(r));

  const txnSummary    = data.vacated_usage_summary || '';
  const addedCompSumm = data.added_competition_summary || '';

  // ── Role / archetype fit factor (context only - does not affect the score) ──
  let cd = data.component_details;
  if (typeof cd === 'string') { try { cd = JSON.parse(cd); } catch (e) { cd = {}; } }
  const aFit = (cd && cd.opportunity_opened && cd.opportunity_opened.archetype_fit) || null;
  let roleFitItem = '';
  if (aFit && aFit.label) {
    const fitColor = aFit.label === 'high' ? '#10b981'
                   : aFit.label === 'medium' ? '#f59e0b' : '#6b7280';
    roleFitItem = `
      <div title="How well this player's receiving role matches the vacated targets. Context only - it does not change the score."
           style="font-size:13px;display:flex;gap:12px;align-items:flex-start;padding:6px 0;border-bottom:1px solid var(--surface-2,rgba(255,255,255,0.06));margin-bottom:2px;">
        <span style="color:${fitColor};font-weight:700;flex-shrink:0;"><i class="fa-solid fa-bullseye" aria-hidden="true"></i></span>
        <span>
          <span style="font-weight:600;color:${fitColor};text-transform:capitalize;">${aFit.label} Role Fit</span>
          <span style="display:block;color:var(--text-muted);margin-top:2px;">Vacated Role: ${aFit.vacated_role}</span>
          <span style="display:block;color:var(--text-muted);">His Role: ${aFit.candidate_role}</span>
        </span>
      </div>`;
  }


  // ── PPG range computation ──────────────────────────────────────────────────
  const s1      = parseFloat(data.season1_ppr || 0);
  const prevPpg = parseFloat(data.prev_ppr_ppg || 0);
  let ppgRange = null;
  if (s1 > 0) {
    const modelPpg = s1 / 17;
    // Confidence-adjusted range: high confidence → tight band, low → wide
    // BREAKOUT_RANGE_V2 (guard: tests/test_breakout_display_honesty.py keeps
    // this copy and the app.py _boPpgRange copy identical). No prior-PPG low
    // floor: low = modelPpg * (1 - halfSpread) unconditionally.
    const conf = Math.min(100, Math.max(0, parseFloat(data.confidence_score || 70)));
    // halfSpread: 0.10 + (100-conf)/100*0.15 (+-10% at conf 100, +-25% at conf 0)
    const halfSpread = 0.10 + (100 - conf) / 100 * 0.15;
    const UPSIDE_CAP = 1.45;
    const highRaw  = modelPpg * (1 + halfSpread);
    const high     = (prevPpg > 0 && highRaw > prevPpg * UPSIDE_CAP) ? prevPpg * UPSIDE_CAP : highRaw;
    const low      = Math.min(modelPpg * (1 - halfSpread), high);
    const midPpg   = (low + high) / 2;
    const growth   = prevPpg > 0 ? Math.round((midPpg / prevPpg) * 100) / 100 : null;
    ppgRange = {
      lowStr:  (Math.round(low  * 10) / 10).toFixed(1),
      highStr: (Math.round(high * 10) / 10).toFixed(1),
      prevStr: prevPpg > 0 ? (Math.round(prevPpg * 10) / 10).toFixed(1) : null,
      delta:   prevPpg > 0 ? Math.round((midPpg - prevPpg) * 10) / 10 : null,
      growth,
      growthStr: growth !== null && growth > 1.30 ? growth.toFixed(2) + 'x prior' : null,
    };
  }

  const hitProb = probPct != null ? probPct + '%' : null;
  // Breakout rank among this season's candidates: "TE #2 · #14 overall".
  const rank = data.breakout_rank || null;

  // ── Hero: 2-column layout - PPG Range left, Probability + Rank stacked right ─
  // Fixed 2-col avoids the orphaned-score problem on mobile (3-item grids wrap).
  let html = `<div style="display:grid;grid-template-columns:1.5fr 1fr;gap:8px;margin-bottom:6px;align-items:stretch;">`;

  if (ppgRange) {
    const deltaHtml = ppgRange.delta !== null
      ? `<span style="font-weight:700;color:${ppgRange.delta >= 0 ? '#10b981' : '#f59e0b'};">
           ${ppgRange.delta >= 0 ? '↑ +' : '↓ '}${Math.abs(ppgRange.delta).toFixed(1)}
         </span>`
      : '';
    html += `
      <div class="pm-hero-stat" style="background:${scoreColor}1a;border-color:${scoreColor}33;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;">
        <div class="pm-hero-label" style="color:${scoreColor};">Projected PPG</div>
        <div style="font-size:22px;font-weight:800;color:${scoreColor};line-height:1.1;margin:4px 0;">
          ${ppgRange.lowStr}–${ppgRange.highStr}
        </div>
        ${ppgRange.prevStr ? `
        <div style="font-size:11px;color:var(--text-muted);display:flex;align-items:center;justify-content:center;gap:5px;margin-top:2px;">
          <span>vs ${ppgRange.prevStr} last season</span>${deltaHtml}
          ${ppgRange.growthStr ? `<span style="font-weight:700;">Implied growth ${ppgRange.growthStr}</span>` : ''}
        </div>` : ''}
      </div>`;
  } else {
    html += `
      <div class="pm-hero-stat" style="background:${scoreColor}1a;border-color:${scoreColor}33;">
        <div class="pm-hero-label" style="color:${scoreColor};">Breakout Score</div>
        <div class="pm-hero-val" style="color:${scoreColor};">${score != null ? score : '--'}</div>
      </div>`;
  }

  // Right column: Breakout Score headline (opportunity + model blend), with the
  // model's raw hit chance below it, then Rank.
  html += `<div style="display:flex;flex-direction:column;gap:8px;">
    <div class="pm-hero-stat">
      <div class="pm-hero-label">Breakout Score</div>
      <div class="pm-hero-val" style="color:${scoreColor};">${score != null ? score : '--'}</div>
      ${score != null ? `<div style="font-size:11px;font-weight:700;color:${scoreColor};text-transform:uppercase;letter-spacing:0.03em;margin-top:1px;">${tier}</div>` : ''}
      ${hitProb ? `<div style="font-size:11px;color:var(--text-muted);margin-top:1px;">${hitProb} hit rate</div>` : ''}
    </div>`;
  if (rank && rank.overall) {
    const posLabel = rank.position && rank.pos ? `${rank.position} #${rank.pos}` : null;
    html += `
    <div class="pm-hero-stat">
      <div class="pm-hero-label">Breakout Rank</div>
      <div class="pm-hero-val" style="color:${scoreColor};">${posLabel || ('#' + rank.overall)}</div>
      <div style="font-size:11px;color:var(--text-muted);margin-top:1px;">#${rank.overall} of ${rank.overall_total} overall</div>
    </div>`;
  }
  html += `</div></div>`;

  // ── What Changed ───────────────────────────────────────────────────────────
  const hasContext = (txnSummary && txnSummary !== 'No departures') ||
                     (addedCompSumm && addedCompSumm !== 'No new competition added');
  if (hasContext) {
    html += `
      <hr class="pm-section-divider">
      <div class="pm-section-header"><span class="pm-section-label">What Changed</span></div>
      <div style="display:flex;flex-direction:column;gap:8px;">
    `;
    if (txnSummary && txnSummary !== 'No departures') {
      html += `
        <div style="display:flex;gap:10px;align-items:flex-start;">
          <span style="font-size:14px;margin-top:1px;">&#8599;</span>
          <div style="font-size:13px;color:var(--text-muted);line-height:1.5;">${txnSummary}</div>
        </div>`;
    }
    if (addedCompSumm && addedCompSumm !== 'No new competition added') {
      html += `
        <div style="display:flex;gap:10px;align-items:flex-start;">
          <span style="font-size:14px;margin-top:1px;color:#ef4444;">&#8601;</span>
          <div style="font-size:13px;color:var(--text-muted);line-height:1.5;">${addedCompSumm}</div>
        </div>`;
    }
    html += `</div>`;
  }

  // ── Component breakdown ────────────────────────────────────────────────────
  const components = [
    { label: 'Opportunity',     val: data.opportunity_opened_score,  color: '#10b981' },
    { label: 'Competition',     val: data.competition_removed_score, color: '#3b82f6' },
    { label: 'Team Env.',       val: data.team_environment_score,    color: null      },
    { label: 'Readiness',       val: data.player_readiness_score,    color: '#8b5cf6' },
    { label: 'Role Trajectory', val: data.role_trajectory_score,     color: null      },
    { label: 'Confidence',      val: data.confidence_score,          color: '#6b7280' },
  ];
  // Always show the raw component breakdown (consistent across every position).
  // The old "what's driving it" contribution view reflected the fitted model's
  // coefficients -- but the headline Breakout Score is now an opportunity-weighted
  // blend, and the model's opportunity coefficient is 0, so the contribution view
  // contradicted the headline (and only existed for WR/RB, not curve QB/TE). The
  // raw 0-100 component scores are consistent with the blended score.
  const contribs = null;

  html += `<div class='pm-two-column'>`;

  // ── Component breakdown (left on desktop, below on mobile) ─────────────────
  html += `<div class='pm-left-column pm-bk-comp-col'>`;
  html += `<hr class="pm-section-divider">`;
  // Plain, uniform bars -- magnitude only, one accent color, no per-strength coloring.
  html += `<div class="pm-section-header"><span class="pm-section-label">Component Breakdown</span></div>`;
  html += '<div class="pm-comp-list-bo">';
  components.forEach(c => {
    const v    = parseFloat(c.val || 0);
    const fill = Math.min(100, Math.max(0, v));
    const disp = c.suffix ? v.toFixed(0) + c.suffix : v.toFixed(1);
    html += `
      <div class="pm-comp-row">
        <span class="pm-comp-label">${c.label}</span>
        <div class="pm-comp-bar-wrap"><div class="pm-comp-bar" style="width:${fill.toFixed(1)}%;background:${scoreColor};"></div></div>
        <span class="pm-comp-val" style="color:var(--text-muted);">${disp}</span>
      </div>`;
  });
  html += '</div></div>';

  // ── Key factors (right on desktop, above on mobile) ────────────────────────
  if (reasons.length || roleFitItem) {
    html += `<div class='pm-right-column pm-bk-reasons-col'>`;
    html += `<hr class="pm-section-divider">`;
    html += `<div class="pm-section-header"><span class="pm-section-label">Key Factors</span></div>`;
    html += `<div style="display:flex;flex-direction:column;gap:6px;">`;
    html += roleFitItem;
    reasons.forEach(r => {
      html += `<div style="font-size:13px;color:var(--text-muted);display:flex;gap:15px;align-items:flex-start;">
        <span style="color:${scoreColor};font-weight:700;flex-shrink:0;">•</span><span>${r}</span>
      </div>`;
    });
    html += `</div>`;
    if (data.peer_comparison) {
      html += `<div style="margin-top:10px;padding:8px 10px;background:var(--surface-2,rgba(255,255,255,0.04));border-radius:6px;border-left:2px solid ${scoreColor}44;">
        <div style="font-size:11px;color:var(--text-muted);line-height:1.5;">${data.peer_comparison}</div>
      </div>`;
    }
    html += `</div>`;
  }

  html += `</div>`;

  return html;
}

// ── Stats tab HTML builder (returns HTML string, no DOM side effects) ─────────
// Averages/Totals mode for the game-log mini strips. Module-level so the
// toggle and re-renders stay in sync across modal opens.
window._glAvgTot = window._glAvgTot || 'avg';
// Detailed (deep-column) state for the game-log tables, mirroring the
// Standings page's Detailed toggle: persisted in localStorage, applied
// per table via the gl-show-detail class plus the grp-colspan swap in
// glSetDetailed below.
if (window._glDetailed === undefined) {
  try { window._glDetailed = localStorage.getItem('br-gamelog-detailed') === '1'; }
  catch (e) { window._glDetailed = false; }
}

function _buildStatsHTML(game_logs_by_year, skipHeader, positionHint, seasonTeams, opts) {
  seasonTeams = seasonTeams || {};
  // summaryOnly: render the season summary strip only, no game-by-game table.
  // Used by the compare modal's Stats tab; the player modal and the standalone
  // /compare page keep the full logs.
  const _summaryOnly = !!(opts && opts.summaryOnly);
  const POS = (positionHint || '').toUpperCase();
  const _num = (v) => (v == null || v === '' || isNaN(+v) ? null : +v);
  const _r0 = (v) => String(Math.round(v));
  const _r1 = (v) => v.toFixed(1);

  // Tier tints: t-g (green) / t-o (orange) / t-r (red). Position-aware where
  // scoring baselines differ. BTK gets the same tier treatment as the other
  // efficiency metrics; RR is excluded entirely (never rendered).
  const _glTier = (key, v) => {
    if (v == null || !key) return '';
    if (key === 'pts' || key === 'xfp')
      return v >= (POS === 'QB' ? 24 : 18) ? 't-g' : v >= (POS === 'QB' ? 15 : 10) ? 't-o' : 't-r';
    switch (key) {
      case 'ypaRush': return v >= 5 ? 't-g' : v >= 4 ? 't-o' : 't-r';
      case 'ypaPass': return v >= 8 ? 't-g' : v >= 6.5 ? 't-o' : 't-r';
      case 'carPct': return v >= 65 ? 't-g' : v >= 45 ? 't-o' : 't-r';
      case 'td': return v >= 1 ? 't-g' : v >= 0.5 ? 't-o' : 't-r';
      case 'int': return v <= 0 ? 't-g' : v <= 1 ? 't-o' : 't-r';
      case 'btk': return v >= 4 ? 't-g' : v >= 2 ? 't-o' : 't-r';
      case 'ybc': return v >= 2 ? 't-g' : v >= 1 ? 't-o' : 't-r';
      case 'ypt': return v >= 9 ? 't-g' : v >= 7 ? 't-o' : 't-r';
      case 'tsPct': return v >= 25 ? 't-g' : v >= 18 ? 't-o' : 't-r';
      case 'snpPct': return v >= 80 ? 't-g' : v >= 60 ? 't-o' : 't-r';
      case 'wopr': return v >= 0.55 ? 't-g' : v >= 0.38 ? 't-o' : 't-r';
      case 'ydRush': return v >= 110 ? 't-g' : v >= 80 ? 't-o' : 't-r';
      case 'ydPass': return v >= 280 ? 't-g' : v >= 220 ? 't-o' : 't-r';
      case 'ydRec': return v >= 90 ? 't-g' : v >= 60 ? 't-o' : 't-r';
      case 'rec': return v >= 6 ? 't-g' : v >= 4 ? 't-o' : 't-r';
      case 'car': return v >= 22 ? 't-g' : v >= 15 ? 't-o' : 't-r';
      case 'att': return v >= 30 ? 't-g' : v >= 22 ? 't-o' : 't-r';
      case 'tar': return v >= 9 ? 't-g' : v >= 6 ? 't-o' : 't-r';
      default: return '';
    }
  };

  // Wash steps (gl-w1..gl-w4, the Schedule Rankings palette) for the
  // game-log table cells: a cell is colored by where the game sits in
  // the real distribution of player games at this position, NOT by the
  // hand-set _glTier bands above (those still drive the season strip).
  // Cutoffs are pool-derived -- see scripts/derive_game_log_tiers.py
  // (Sleeper weekly stats cache, 2025 + 2026 weeks 1-6, appearance-
  // filtered, involvement floors per position; pools: QB 722, RB 980,
  // WR 1873, TE 796 player-weeks). Shape: [step1 >=, step2 >=,
  // step3 <=, step4 <=]; null = no such step. TD / red-zone columns are
  // top-tail only (zero is a normal game). INT inverts (fewer is
  // better). Pts reuses its _glTier assignment (green -> 1, orange ->
  // 3, red -> 4); Rank bands are finish bands (1-5 / 6-12 / 13-24 /
  // 25+); xFP uses Kaedon's fixed calibration bands (its weekly pool
  // lives in the Postgres advanced store, not the stats cache). BTK /
  // YBC / ADOT / WOPR have no honest local pool and stay unwashed.
  const _GL_WASH = {
    QB: { patt: [42, 37, 25, 20], pcmp: [28, 24, 15, 12], pyd: [314.8, 270, 167, 119], pypa: [9.64, 8.27, 5.73, 4.78], ptd: [4, 3, null, null], pint: [null, null, 2, 2], car: [7, 5, null, null], ryd: [43.9, 27, null, null], rypa: [8.33, 6.43, 2.25, 0.68], rtd: [1, 1, null, null] },
    RB: { car: [21, 17, 9, 7], ryd: [104, 75, 33, 22], rypa: [6.43, 5.11, 3.12, 2.42], rtd: [2, 1, null, null], tar: [6, 4, 1, 0], rec: [5, 3, 0, 0], recyd: [43.1, 27, 2, null], rectd: [1, 1, null, null], ypt: [11.03, 7.67, 3.38, 1.67], carpct: [75, 63.6, 36, 27.1], tspct: [18.5, 12.9, 4, 0], rzcar: [5, 4, null, null], rztar: [2, 1, null, null], snppct: [81.2, 70.9, 42.4, 31.9] },
    WR: { tar: [10, 8, 3, 2], rec: [7, 5, 2, 1], recyd: [97, 67, 21, 10], rectd: [2, 1, null, null], ypt: [13.88, 10.48, 4.67, 2.67], tspct: [30.6, 24.3, 11.9, 8.9], rztar: [3, 2, null, null], car: [1, null, null, null], ryd: [3, null, null, null], rtd: [1, 1, null, null], snppct: [93.1, 86.1, 56.8, 40.8] },
    TE: { tar: [9, 6, 3, 2], rec: [7, 5, 2, 1], recyd: [77, 53, 20, 11], rectd: [2, 1, null, null], ypt: [12.15, 9.33, 4.8, 3.25], tspct: [25.8, 20, 11.1, 8.7], rztar: [3, 2, null, null], rtd: [1, 1, null, null], snppct: [91.7, 83.6, 53.8, 40.3] },
  };
  const _glWashStep = (key, v) => {
    if (v == null) return 0;
    if (key === 'pts') {
      const t = _glTier('pts', v);
      return t === 't-g' ? 1 : t === 't-o' ? 3 : t === 't-r' ? 4 : 0;
    }
    if (key === 'rank') return v <= 5 ? 1 : v <= 12 ? 2 : v <= 24 ? 3 : 4;
    if (key === 'xfp') return v >= 18 ? 1 : v >= 14 ? 2 : v < 5.5 ? 4 : v < 9 ? 3 : 0;
    const t = (_GL_WASH[POS] || {})[key];
    if (!t) return 0;
    if (key === 'pint') {
      if (t[0] != null && v <= t[0]) return 1;
      if (t[1] != null && v <= t[1]) return 2;
      if (t[3] != null && v >= t[3]) return 4;
      if (t[2] != null && v >= t[2]) return 3;
      return 0;
    }
    if (t[0] != null && v >= t[0]) return 1;
    if (t[3] != null && v <= t[3]) return 4;
    if (t[1] != null && v >= t[1]) return 2;
    if (t[2] != null && v <= t[2]) return 3;
    return 0;
  };

  // Column spec: get(g) -> number|null; fmt(v) -> string; agg: 'sum' | 'avg' |
  // 'wavg' (carries-weighted) | 'rate' (recomputed from season totals).
  // src 'adv' marks columns fed by the weekly advanced-metrics pipeline, so
  // seasons with no advanced rows (or projection-only seasons) hide them
  // instead of rendering a wall of dashes.
  const _C = (k, h, get, fmt, tier, agg, src, deep) =>
    ({ k, h, get, fmt, tier: tier || '', agg: agg || 'sum', src: src || 'stat', deep: !!deep });
  const _sGet = (sk) => (g) => _num((g.stats || {})[sk]);
  const _aGet = (ak) => (g) => _num((g.adv || {})[ak]);
  const _rateGet = (nk, dk) => (g) => {
    const s = g.stats || {};
    const d = _num(s[dk]);
    return d ? _num(s[nk]) / d : null;
  };

  // Verdict block: the Fantasy group leads the table with the game's
  // bottom line (Pts, weekly finish Rank, snap share, expected points)
  // before any box-score group. Rank comes from the payload's per-game
  // `rank` (server-computed finish at the position that week); SNP%
  // moved up here from Usage for the same reason.
  const _FANT = [
    _C('pts', 'Pts', (g) => _num(g.fantasy_pts), (v) => fmtPts(v), 'pts', 'sum'),
    _C('rank', 'Rank', (g) => _num(g.rank), (v) => String(Math.round(v)), '', 'none'),
    _C('snppct', 'SNP%', _aGet('snap_pct'), _r0, 'snpPct', 'avg', 'adv'),
    _C('xfp', 'xFP', _aGet('xfp'), _r1, 'xfp', 'sum', 'adv'),
  ];
  const _PASS = [
    _C('patt', 'Att', _sGet('pass_att'), _r0, 'att', 'sum'),
    _C('pcmp', 'Cmp', _sGet('pass_cmp'), _r0, '', 'sum'),
    // Cmp% is the Passing group's deep column: derived from the same
    // box-score stats as Y/A (no new feed), revealed by Detailed. Without
    // a deep column anywhere in a QB's groups the Detailed toggle had
    // nothing to reveal for QBs.
    _C('pcmpct', 'Cmp%', _rateGet('pass_cmp', 'pass_att'), (v) => String(Math.round(v * 100)), '', 'rate', 'stat', true),
    _C('pyd', 'Yd', _sGet('pass_yd'), _r0, 'ydPass', 'sum'),
    _C('pypa', 'Y/A', _rateGet('pass_yd', 'pass_att'), _r1, 'ypaPass', 'rate'),
    _C('ptd', 'TD', _sGet('pass_td'), (v) => String(v), 'td', 'sum'),
    _C('pint', 'INT', _sGet('pass_int'), (v) => String(v), 'int', 'sum'),
    // Detailed passing (Kaedon 2026-12-18: detailed stats for a QB mean
    // PASSING depth, not rushing): the weekly advanced table's QB line -
    // passing EPA (nflverse pbp), CPOE, intended air yards (NGS) and
    // sack rate - joined onto the payload as adv by the game-logs API.
    // src 'adv', so seasons/games without those rows hide them via _vis
    // instead of rendering dashes.
    _C('pepa', 'EPA', _aGet('pass_epa'), _r1, '', 'sum', 'adv', true),
    _C('cpoe', 'CPOE', _aGet('cpoe'), (v) => (v > 0 ? '+' : '') + v.toFixed(1), '', 'avg', 'adv', true),
    _C('iay', 'IAY', _aGet('iay'), _r1, '', 'avg', 'adv', true),
    _C('sackpct', 'Sack%', _aGet('sack_rate'), _r1, '', 'avg', 'adv', true),
  ];
  const _RUSH = [
    _C('car', 'Car', _sGet('rush_att'), _r0, 'car', 'sum'),
    _C('ryd', 'Yd', _sGet('rush_yd'), _r0, 'ydRush', 'sum'),
    _C('rypa', 'Yd/A', _rateGet('rush_yd', 'rush_att'), (v) => v.toFixed(2), 'ypaRush', 'rate'),
    _C('carpct', 'Car%', _aGet('carry_share'), _r0, 'carPct', 'avg', 'adv', true),
    _C('rtd', 'TD', _sGet('rush_td'), (v) => String(v), 'td', 'sum'),
    _C('btk', 'BTK', _aGet('btk'), _r0, 'btk', 'sum', 'adv', true),
    _C('rzcar', 'RZ Car', _aGet('rz_carries'), (v) => String(v), '', 'sum', 'adv', true),
    _C('ybc', 'YBC', _aGet('ybc'), _r1, 'ybc', 'wavg', 'adv', true),
  ];
  const _REC = [
    _C('tar', 'Tar', _sGet('rec_tgt'), _r0, 'tar', 'sum'),
    _C('rec', 'Rec', _sGet('rec'), _r0, 'rec', 'sum'),
    _C('recyd', 'Yd', _sGet('rec_yd'), _r0, 'ydRec', 'sum'),
    _C('rectd', 'TD', _sGet('rec_td'), (v) => String(v), 'td', 'sum'),
    _C('ypt', 'YPT', _rateGet('rec_yd', 'rec_tgt'), (v) => v.toFixed(2), 'ypt', 'rate', '', true),
    _C('tspct', 'TS%', _aGet('target_share'), _r0, 'tsPct', 'avg', 'adv', true),
    _C('adot', 'ADOT', _aGet('adot'), _r1, '', 'avg', 'adv', true),
    _C('rztar', 'RZ Tar', _aGet('rz_targets'), (v) => String(v), '', 'sum', 'adv', true),
  ];
  const _USE = [
    _C('wopr', 'WOPR', _aGet('wopr'), (v) => v.toFixed(2), 'wopr', 'avg', 'adv', true),
  ];
  // Kicker columns: made/att pairs by distance bucket, from the real
  // Sleeper keys (fgm_<bucket> makes, fgmiss_<bucket> misses). fgm_50p is
  // the 50+ total and already includes the 50-59 and 60+ makes. There is
  // no fgmiss_0_19 key, so the 0-19 attempts are what is left of FGA
  // after the other buckets; when any input is missing the column shows
  // makes only rather than an invented attempt count.
  const _pairCol = (k, h, madeFn, attFn) => {
    const nums = (g) => {
      const s = g.stats || {};
      const m = madeFn(s);
      if (m == null) return null;
      return [m, attFn ? attFn(s, m) : null];
    };
    const col = _C(k, h,
      (g) => { const p = nums(g); return p ? (p[1] == null ? String(p[0]) : p[0] + '/' + p[1]) : null; },
      (v) => String(v), '', 'pair');
    col.raw = nums;
    return col;
  };
  const _bAtt = (mk, msk) => (s) => {
    const m = _num(s[mk]), ms = _num(s[msk]);
    return (m == null || ms == null) ? null : m + ms;
  };
  const _made50 = (s) => {
    const t = _num(s.fgm_50p);
    if (t != null) return t;
    const a = _num(s.fgm_50_59), b = _num(s.fgm_60p);
    return (a == null && b == null) ? null : (a || 0) + (b || 0);
  };
  const _att50 = (s, m) => {
    const ms = _num(s.fgmiss_50p);
    if (ms != null) return m + ms;
    const a = _bAtt('fgm_50_59', 'fgmiss_50_59')(s);
    const b = _bAtt('fgm_60p', 'fgmiss_60p')(s);
    return (a == null || b == null) ? null : a + b;
  };
  const _KICK = [
    _C('fgm', 'FGM', _sGet('fgm'), _r0, '', 'sum'),
    _C('fga', 'FGA', _sGet('fga'), _r0, '', 'sum'),
    _pairCol('fg0', '0-19', (s) => _num(s.fgm_0_19), (s, m) => {
      const fga = _num(s.fga);
      if (fga == null) return null;
      const parts = [_bAtt('fgm_20_29', 'fgmiss_20_29')(s), _bAtt('fgm_30_39', 'fgmiss_30_39')(s),
        _bAtt('fgm_40_49', 'fgmiss_40_49')(s), _att50(s, _made50(s) || 0)];
      return parts.some((p) => p == null) ? null : fga - parts.reduce((a, b) => a + b, 0);
    }),
    _pairCol('fg20', '20-29', (s) => _num(s.fgm_20_29), (s, m) => { const a = _bAtt('fgm_20_29', 'fgmiss_20_29')(s); return a; }),
    _pairCol('fg30', '30-39', (s) => _num(s.fgm_30_39), (s, m) => { const a = _bAtt('fgm_30_39', 'fgmiss_30_39')(s); return a; }),
    _pairCol('fg40', '40-49', (s) => _num(s.fgm_40_49), (s, m) => { const a = _bAtt('fgm_40_49', 'fgmiss_40_49')(s); return a; }),
    _pairCol('fg50', '50+', _made50, _att50),
    _C('xpm', 'XPM', _sGet('xpm'), _r0, '', 'sum'),
    _C('xpa', 'XPA', _sGet('xpa'), _r0, '', 'sum'),
    _C('fglng', 'Long', _sGet('fgm_lng'), _r0, '', 'max'),
  ];
  // Defense columns: Sleeper team-defense keys (rows keyed by team
  // abbreviation). Def TD counts return TDs (def_td) plus special-teams
  // return TDs (def_st_td), the two Sleeper touchdown keys for a D/ST.
  const _DEF = [
    _C('dpa', 'PA', _sGet('pts_allow'), _r0, '', 'sum'),
    _C('dsack', 'Sack', _sGet('sack'), _r0, '', 'sum'),
    _C('dint', 'INT', _sGet('int'), _r0, '', 'sum'),
    _C('dfr', 'FR', _sGet('fum_rec'), _r0, '', 'sum'),
    _C('dtd', 'TD', (g) => {
      const s = g.stats || {};
      const a = _num(s.def_td), b = _num(s.def_st_td);
      return (a == null && b == null) ? null : (a || 0) + (b || 0);
    }, _r0, '', 'sum'),
    _C('dsfty', 'Sfty', _sGet('safe'), _r0, '', 'sum'),
  ];
  const _RUSH_COMPACT = ['car', 'ryd', 'rypa', 'rtd'];
  const _RATE_BASE = { rypa: ['rush_yd', 'rush_att'], ypt: ['rec_yd', 'rec_tgt'], pypa: ['pass_yd', 'pass_att'], pcmpct: ['pass_cmp', 'pass_att'] };

  // Column weights for the fixed-layout colgroup: the same per-column
  // pixel widths the glc-<key> CSS rules carried under auto layout, now
  // used as proportions. Each table's cols are stamped with percentage
  // widths renormalized over the weights actually in that table (all
  // stat weights with Detailed on, core weights only with it off), so
  // the table fills its wrap exactly in both states and the columns
  // stay proportional to these weights relative to each other.
  const _GL_COL_W = { pts: 52, rank: 42, snppct: 46, xfp: 42,
    patt: 40, pcmp: 40, pcmpct: 50, pyd: 46, pypa: 46, ptd: 34, pint: 38,
    pepa: 46, cpoe: 50, iay: 42, sackpct: 54,
    car: 38, ryd: 46, rypa: 50, carpct: 46, rtd: 34, btk: 40, rzcar: 54, ybc: 46,
    tar: 38, rec: 38, recyd: 46, rectd: 34, ypt: 50, tspct: 46, adot: 50, rztar: 54,
    wopr: 58,
    fgm: 38, fga: 38, fg0: 48, fg20: 52, fg30: 52, fg40: 52, fg50: 48,
    xpm: 38, xpa: 38, fglng: 44,
    dpa: 44, dsack: 44, dint: 38, dfr: 38, dtd: 34, dsfty: 42 };

  // Sectioned column groups for one season. A column shows only when at least
  // one real game has a value for it, so seasons without advanced rows render
  // the classic box-score table instead of empty xFP/BTK columns. Groups are
  // position-aware: RBs get the full rushing section, everyone else a compact
  // one, and the passing section appears for QBs (or anyone with pass stats).
  const _buildGroups = (realGames) => {
    const _vis = (cols) => cols.filter((c) => realGames.some((g) => c.get(g) != null));
    const _has = (fn) => realGames.some((g) => fn(g.stats || {}));
    const hasPass = _has((s) => s.pass_yd || s.pass_td || s.pass_int);
    const hasRush = _has((s) => s.rush_att || s.rush_yd || s.rush_td);
    const hasRec = _has((s) => s.rec_tgt || s.rec || s.rec_yd || s.rec_td);
    const hasUse = realGames.some((g) => (g.adv || {}).wopr != null);
    const groups = [];
    const fant = _vis(_FANT);
    if (fant.length) groups.push({ label: 'Fantasy', cols: fant });
    if (POS === 'K' || POS === 'PK') {
      const cols = _vis(_KICK);
      if (cols.length) groups.push({ label: 'Kicking', cols });
    }
    if (POS === 'DEF' || POS === 'DST') {
      const cols = _vis(_DEF);
      if (cols.length) groups.push({ label: 'Defense', cols });
    }
    if (hasPass || POS === 'QB') {
      const cols = _vis(_PASS);
      if (cols.length) groups.push({ label: 'Passing', cols });
    }
    if (hasRush || POS === 'RB') {
      const list = POS === 'RB' ? _RUSH : _RUSH.filter((c) => _RUSH_COMPACT.includes(c.k));
      const cols = _vis(list);
      if (cols.length) groups.push({ label: 'Rushing', cols });
    }
    if (hasRec || POS === 'RB' || POS === 'WR' || POS === 'TE') {
      const cols = _vis(_REC);
      if (cols.length) groups.push({ label: 'Receiving', cols });
    }
    if (hasUse) {
      const cols = _vis(_USE);
      if (cols.length) groups.push({ label: 'Usage', cols });
    }
    if (!groups.length) {
      // Projection-only player: fall back to a position-shaped, box-score-only
      // table (no advanced columns) rather than an empty grid. Rank is
      // excluded too: a projection has no finish to rank.
      const _nf = (cols) => cols.filter((c) => c.src !== 'adv' && c.k !== 'rank');
      groups.push({ label: 'Fantasy', cols: _nf(_FANT) });
      if (POS === 'K' || POS === 'PK') {
        groups.push({ label: 'Kicking', cols: _nf(_KICK) });
        return groups;
      }
      if (POS === 'DEF' || POS === 'DST') {
        groups.push({ label: 'Defense', cols: _nf(_DEF) });
        return groups;
      }
      const rushC = _nf(_RUSH.filter((c) => _RUSH_COMPACT.includes(c.k)));
      if (POS === 'QB') {
        groups.push({ label: 'Passing', cols: _nf(_PASS) });
        if (rushC.length) groups.push({ label: 'Rushing', cols: rushC });
      } else if (POS === 'RB') {
        groups.push({ label: 'Rushing', cols: _nf(_RUSH) });
        groups.push({ label: 'Receiving', cols: _nf(_REC) });
      } else {
        if (rushC.length) groups.push({ label: 'Rushing', cols: rushC });
        groups.push({ label: 'Receiving', cols: _nf(_REC) });
      }
    }
    return groups;
  };

  // Season aggregates over real (played, non-projection) games.
  const _SUM_S = { car: 'rush_att', ryd: 'rush_yd', rtd: 'rush_td', tar: 'rec_tgt', rec: 'rec',
                   recyd: 'rec_yd', rectd: 'rec_td', patt: 'pass_att', pyd: 'pass_yd',
                   ptd: 'pass_td', pint: 'pass_int',
                   fgm: 'fgm', fga: 'fga', xpm: 'xpm', xpa: 'xpa',
                   dpa: 'pts_allow', dsack: 'sack', dint: 'int', dfr: 'fum_rec',
                   dtd: 'def_td', dstd: 'def_st_td', dsfty: 'safe' };
  const _SUM_A = { xfp: 'xfp', btk: 'btk', rzcar: 'rz_carries', rztar: 'rz_targets' };
  const _AVG_A = { snp: 'snap_pct', carp: 'carry_share', tsp: 'target_share', adot: 'adot', wopr: 'wopr' };
  const _seasonAgg = (realGames) => {
    const agg = { n: 0, pts: 0, ybcW: 0, ybcC: 0, fgLng: 0 };
    Object.keys(_SUM_S).forEach((k) => { agg[k] = 0; });
    Object.keys(_SUM_A).forEach((k) => { agg[k] = 0; });
    Object.keys(_AVG_A).forEach((k) => { agg[k] = []; });
    realGames.forEach((g) => {
      const s = g.stats || {}, a = g.adv || {};
      agg.n++;
      agg.pts += _num(g.fantasy_pts) || 0;
      Object.entries(_SUM_S).forEach(([k, sk]) => { agg[k] += _num(s[sk]) || 0; });
      Object.entries(_SUM_A).forEach(([k, ak]) => { agg[k] += _num(a[ak]) || 0; });
      Object.entries(_AVG_A).forEach(([k, ak]) => {
        const v = _num(a[ak]);
        if (v != null) agg[k].push(v);
      });
      const ybc = _num(a.ybc), car = _num(s.rush_att);
      if (ybc != null && car) { agg.ybcW += ybc * car; agg.ybcC += car; }
      const _lng = _num(s.fgm_lng);
      if (_lng != null && _lng > agg.fgLng) agg.fgLng = _lng;
    });
    return agg;
  };
  const _mean = (arr) => (arr.length ? arr.reduce((x, y) => x + y, 0) / arr.length : null);
  const _seasonDerived = (agg) => ({
    rypa: agg.car ? agg.ryd / agg.car : null,
    ypt: agg.tar ? agg.recyd / agg.tar : null,
    pypa: agg.patt ? agg.pyd / agg.patt : null,
    snp: _mean(agg.snp),
    carp: _mean(agg.carp),
    tsp: _mean(agg.tsp),
    adot: _mean(agg.adot),
    wopr: _mean(agg.wopr),
    ybc: agg.ybcC ? agg.ybcW / agg.ybcC : null,
    td: agg.rtd + agg.rectd,
    fgpct: agg.fga ? (agg.fgm / agg.fga) * 100 : null,
    dtdAll: (agg.dtd || 0) + (agg.dstd || 0),
  });

  // Mini-stat strip spec per position. Each item:
  // [label, tierKey, avgVal, totVal, fmtAvg, fmtTot]
  const _stripItems = (agg, d) => {
    const n = agg.n;
    const pa = (v) => (n && v != null ? v / n : null);
    if (POS === 'QB') return [
      ['G', '', n, n, _r0, _r0],
      ['Pts', 'pts', pa(agg.pts), agg.pts, _r1, (v) => fmtPts(v)],
      ['Att', 'att', pa(agg.patt), agg.patt, _r0, _r0],
      ['Yd', 'ydPass', pa(agg.pyd), agg.pyd, _r0, _r0],
      ['Y/A', 'ypaPass', d.pypa, d.pypa, _r1, _r1],
      ['TD', 'td', pa(agg.ptd), agg.ptd, _r1, _r0],
      ['INT', 'int', pa(agg.pint), agg.pint, _r1, _r0],
      ['SNP%', 'snpPct', d.snp, d.snp, _r0, _r0],
    ];
    if (POS === 'K' || POS === 'PK') return [
      ['G', '', n, n, _r0, _r0],
      ['Pts', 'pts', pa(agg.pts), agg.pts, _r1, (v) => fmtPts(v)],
      ['FGM', '', pa(agg.fgm), agg.fgm, _r0, _r0],
      ['FGA', '', pa(agg.fga), agg.fga, _r0, _r0],
      ['FG%', '', d.fgpct, d.fgpct, (v) => Math.round(v) + '%', (v) => Math.round(v) + '%'],
      ['XPM', '', pa(agg.xpm), agg.xpm, _r0, _r0],
      ['XPA', '', pa(agg.xpa), agg.xpa, _r0, _r0],
      ['Long', '', agg.fgLng || null, agg.fgLng || null, _r0, _r0],
    ];
    if (POS === 'DEF' || POS === 'DST') return [
      ['G', '', n, n, _r0, _r0],
      ['Pts', 'pts', pa(agg.pts), agg.pts, _r1, (v) => fmtPts(v)],
      ['PA', '', pa(agg.dpa), agg.dpa, _r0, _r0],
      ['Sack', '', pa(agg.dsack), agg.dsack, _r0, _r0],
      ['INT', '', pa(agg.dint), agg.dint, _r0, _r0],
      ['FR', '', pa(agg.dfr), agg.dfr, _r0, _r0],
      ['TD', '', pa(d.dtdAll), d.dtdAll, _r0, _r0],
      ['Sfty', '', pa(agg.dsfty), agg.dsfty, _r0, _r0],
    ];
    if (POS === 'RB') return [
      ['G', '', n, n, _r0, _r0],
      ['Pts', 'pts', pa(agg.pts), agg.pts, _r1, (v) => fmtPts(v)],
      ['Car', 'car', pa(agg.car), agg.car, _r0, _r0],
      ['Yd', 'ydRush', pa(agg.ryd), agg.ryd, _r0, _r0],
      ['Yd/A', 'ypaRush', d.rypa, d.rypa, _r1, _r1],
      ['TD', 'td', pa(d.td), d.td, _r1, _r0],
      ['BTK', 'btk', pa(agg.btk), agg.btk, _r1, _r0],
      ['SNP%', 'snpPct', d.snp, d.snp, _r0, _r0],
    ];
    return [
      ['G', '', n, n, _r0, _r0],
      ['Pts', 'pts', pa(agg.pts), agg.pts, _r1, (v) => fmtPts(v)],
      ['Tar', 'tar', pa(agg.tar), agg.tar, _r0, _r0],
      ['Rec', 'rec', pa(agg.rec), agg.rec, _r0, _r0],
      ['Yd', 'ydRec', pa(agg.recyd), agg.recyd, _r0, _r0],
      ['YPT', 'ypt', d.ypt, d.ypt, _r1, _r1],
      ['TD', 'td', pa(d.td), d.td, _r1, _r0],
      ['SNP%', 'snpPct', d.snp, d.snp, _r0, _r0],
    ];
  };
  const _stripLabels = () => {
    if (POS === 'K' || POS === 'PK') return ['G', 'Pts', 'FGM', 'FGA', 'FG%', 'XPM', 'XPA', 'Long'];
    if (POS === 'DEF' || POS === 'DST') return ['G', 'Pts', 'PA', 'Sack', 'INT', 'FR', 'TD', 'Sfty'];
    if (POS === 'QB') return ['G', 'Pts', 'Att', 'Yd', 'Y/A', 'TD', 'INT', 'SNP%'];
    if (POS === 'RB') return ['G', 'Pts', 'Car', 'Yd', 'Yd/A', 'TD', 'BTK', 'SNP%'];
    return ['G', 'Pts', 'Tar', 'Rec', 'Yd', 'YPT', 'TD', 'SNP%'];
  };
  const _stripHTML = (items, n) => items.map(([label, tier, aV, tV, fA, fT]) => {
    const a = (n && aV != null) ? fA(aV) : '-';
    const t = (n && tV != null) ? fT(tV) : '-';
    const show = window._glAvgTot === 'tot' ? t : a;
    const tc = tier ? _glTier(tier, aV) : '';
    return `<div class="ms"><i>${label}</i><b class="${tc}" data-avg="${a}" data-tot="${t}">${show}</b></div>`;
  }).join('');

  // Season total for one column (tfoot). Rates recompute from season totals;
  // shares average; YBC is carries-weighted. 'none' columns (Rank) have no
  // meaningful season total and render a dash.
  const _totFor = (col, realGames) => {
    if (col.agg === 'none') return null;
    if (col.agg === 'pair') {
      // Made/att pairs total only over games whose attempts are known, so
      // the season pair never mixes a partial attempt count.
      let m = 0, a = 0, any = false;
      realGames.forEach((g) => {
        const p = col.raw && col.raw(g);
        if (p && p[1] != null) { m += p[0]; a += p[1]; any = true; }
      });
      return any ? m + '/' + a : null;
    }
    if (col.agg === 'max') {
      const vals = realGames.map((g) => col.get(g)).filter((v) => v != null);
      return vals.length ? Math.max.apply(null, vals) : null;
    }
    if (col.agg === 'rate') {
      const base = _RATE_BASE[col.k] || [];
      let nn = 0, dd = 0;
      realGames.forEach((g) => {
        const s = g.stats || {};
        const nv = _num(s[base[0]]), dv = _num(s[base[1]]);
        if (nv != null && dv) { nn += nv; dd += dv; }
      });
      return dd ? nn / dd : null;
    }
    if (col.agg === 'wavg') {
      let tw = 0, tc = 0;
      realGames.forEach((g) => {
        const v = col.get(g), c = _num((g.stats || {}).rush_att);
        if (v != null && c) { tw += v * c; tc += c; }
      });
      return tc ? tw / tc : null;
    }
    const vals = realGames.map((g) => col.get(g)).filter((v) => v != null);
    if (!vals.length) return null;
    const sum = vals.reduce((a, b) => a + b, 0);
    return col.agg === 'avg' ? sum / vals.length : sum;
  };

  // Matchup-difficulty chip: grades each game by how the opponent defense
  // ranks vs this position (same SoS-adjusted table as the Schedule Assistant,
  // #1 = easiest). Colors match sched_rank_color's 4-tier scale.
  const _mPosWord = ({ QB: 'QBs', RB: 'RBs', WR: 'WRs', TE: 'TEs' })[POS] || 'this position';
  const _matchupChip = (g) => {
    const rk = g.opp_rank, tot = g.opp_total;
    if (!rk || !tot) return '';
    const pct = rk / tot;
    const tier = pct <= 0.25 ? 1 : pct <= 0.50 ? 2 : pct <= 0.75 ? 3 : 4;
    const opp = (g.opponent || '').replace('@', '');
    const tip = `${opp} vs ${_mPosWord}: matchup rank #${rk} of ${tot} (#1 = easiest)`;
    return `<span class="game-log-matchup mt${tier}" title="${tip}">#${rk}</span>`;
  };
  const _oppCell = (g, dash) => {
    const code = g.opponent || dash;
    const chip = _matchupChip(g);
    return chip
      ? `<span class="opp-stack"><span class="opp-code">${code}</span>${chip}</span>`
      : code;
  };
  const _dateStr = (game) => {
    let ds = game.date || '';
    if (ds.length === 8) ds = `${parseInt(ds.substring(4, 6))}/${parseInt(ds.substring(6, 8))}`;
    return ds;
  };

  // Per-season headline stats for the merged season summary card (below).
  // Real games only: total is the sum of the season's fantasy points and
  // median / best come from that season's played weeks, exactly as the old
  // standalone top strip computed them for the latest season. Each season's
  // Finish (total-points positional finish, e.g. WR2) comes from
  // opts.seasonFinishes, keyed by year; a season with no finish entry
  // renders a dash instead of a fabricated rank.
  const _seasonHeadline = (realGames, agg) => {
    const _wkPts = realGames.map((g) => _num(g.fantasy_pts)).filter((v) => v != null).sort((a, b) => a - b);
    const median = !_wkPts.length ? null
      : _wkPts.length % 2 ? _wkPts[(_wkPts.length - 1) / 2]
      : (_wkPts[_wkPts.length / 2 - 1] + _wkPts[_wkPts.length / 2]) / 2;
    let bestPts = null, bestWeek = null;
    realGames.forEach((g) => {
      const v = _num(g.fantasy_pts);
      if (v != null && (bestPts == null || v > bestPts)) { bestPts = v; bestWeek = g.week; }
    });
    return { total: agg.pts, ppg: agg.n ? agg.pts / agg.n : null, median, bestPts, bestWeek };
  };
  const _finishes = (opts && opts.seasonFinishes) || {};
  const _finishStr = (yr) => {
    const v = _finishes[yr] != null ? _finishes[yr] : _finishes[String(yr)];
    return (v != null && String(v).trim() !== '') ? String(v).trim() : '';
  };
  // Finish cell for the closed-season strip: same .ms markup as
  // _stripHTML, with data-avg/data-tot both set to the finish so the
  // Averages/Totals toggle leaves it unchanged.
  const _finishCell = (yr, proj) => {
    const f = (!proj && POS) ? _finishStr(yr) : '';
    const label = f ? _pmEsc(POS + f) : '-';
    return `<div class="ms"><i>Finish</i><b data-avg="${label}" data-tot="${label}">${label}</b></div>`;
  };

  let statsHTML = '';
  if (game_logs_by_year && Object.keys(game_logs_by_year).length > 0) {
    const _mode = window._glAvgTot || 'avg';
    statsHTML += `
      <div class="player-modal-section">
        ${skipHeader ? '' : `
        <div class="pm-section-header">
          <span class="pm-section-label">Game Logs</span>
          <div class="gl-head-controls">
            <label class="st-detail-toggle" title="Show extra stat columns">
              <input type="checkbox" ${window._glDetailed ? 'checked' : ''} onchange="glSetDetailed(this)">
              <span class="st-detail-switch" aria-hidden="true"></span>
              <span>Detailed</span>
            </label>
            <div class="seg-light gl-toggle" role="group" aria-label="Season totals mode">
              <span class="${_mode === 'avg' ? 'on' : ''}" data-mode="avg" onclick="glSetAvgTot('avg', this)">Averages</span>
              <span class="${_mode === 'tot' ? 'on' : ''}" data-mode="tot" onclick="glSetAvgTot('tot', this)">Totals</span>
            </div>
          </div>
        </div>`}
        <div class="season-list">
    `;

    // Sort years in descending order (most recent first). The summary-only
    // compare view keeps just the latest season's strip.
    const _allYears = Object.keys(game_logs_by_year).sort((a, b) => b - a);
    const years = _summaryOnly ? _allYears.slice(0, 1) : _allYears;

    years.forEach((year, index) => {
      const gameLogs = game_logs_by_year[year];
      const isFirstYear = index === 0;
      const hasRealGames = gameLogs.some((g) => !g.is_projection && !g.is_bye && g.fantasy_pts != null);
      const hasProjGames = gameLogs.some((g) => g.is_projection);
      const isProjection = !hasRealGames && hasProjGames;   // ALL entries are projected
      const isMixed = hasRealGames && hasProjGames;         // active season mid-way

      // Real completed games drive the aggregates and column visibility;
      // projections, byes, and DNPs never mix in.
      const realGames = gameLogs.filter((g) => {
        if (g.is_bye || g.is_projection) return false;
        const s = g.stats || {};
        return s.pass_yd != null || s.rush_att != null || s.rec != null || s.rec_tgt != null
          || s.fgm != null || s.xpm != null || s.fgm_0_19 != null
          || s.pts_allow != null || s.sack != null;
      });
      let projTotalPts = 0, projGames = 0;
      gameLogs.forEach((g) => {
        if (g.is_projection && g.fantasy_pts != null) { projTotalPts += g.fantasy_pts; projGames++; }
      });

      const groups = _buildGroups(realGames);
      const allCols = groups.flatMap((gr) => gr.cols);
      // Colgroup for the fixed-layout table: frozen Date/Opp cols are
      // sized in CSS (44px / 86px); stat cols carry percentage widths
      // renormalized over this table's own weights for each Detailed
      // state (data-pct-on / data-pct-off), with the current state's
      // percentage inline. glSetDetailed swaps (or animates) between
      // the two; deep cols are 0% while Detailed is off.
      const _sumOn = allCols.reduce((s, c) => s + (_GL_COL_W[c.k] || 40), 0);
      const _sumOff = allCols.filter((c) => !c.deep)
        .reduce((s, c) => s + (_GL_COL_W[c.k] || 40), 0);
      const _pct = (v) => (Math.round(v * 10000) / 10000).toString();
      const _colgroupHTML = '<colgroup><col class="glcol-date"><col class="glcol-opp">'
        + allCols.map((c) => {
          const w = _GL_COL_W[c.k] || 40;
          const pOn = _sumOn ? (w / _sumOn) * 100 : 0;
          const pOff = c.deep ? 0 : (_sumOff ? (w / _sumOff) * 100 : 0);
          const cur = window._glDetailed ? pOn : pOff;
          return `<col class="glcol-${c.k}${c.deep ? ' glcol-deep' : ''}" data-pct-on="${_pct(pOn)}" data-pct-off="${_pct(pOff)}" style="width:${_pct(cur)}%">`;
        }).join('') + '</colgroup>';
      const agg = _seasonAgg(realGames);
      const d = _seasonDerived(agg);
      const team = seasonTeams[year] || seasonTeams[String(year)] || '';
      // Season header team mark: the site's two-tone brTeamBadge (team
      // primary field, secondary stripe) instead of plain text; the old
      // text chip stays as the fallback when the badge helper is absent
      // or doesn't know the team code.
      const teamBadge = team
        ? ((typeof window.brTeamBadge === 'function' && window.brTeamBadge(team, 'xs'))
          || `<span class="season-team">${team}</span>`)
        : '';
      const projPpg = projGames > 0 ? projTotalPts / projGames : 0;

      // Closed-row mini strip. Each value carries its average and total so the
      // toggle can flip without a re-render; tier tints stay put.
      const stripItems = isProjection
        ? _stripLabels().map((label, i) => {
          if (i === 0) return ['G', '', projGames, projGames, _r0, _r0];
          if (i === 1) return ['Pts', 'pts', projPpg, projTotalPts, (v) => '~' + _r1(v), (v) => '~' + fmtPts(v)];
          return [label, '', null, null, _r0, _r0];
        })
        : _stripItems(agg, d);
      const stripN = isProjection ? projGames : agg.n;

      // Merged concise summary card for this season (full-log view only;
      // the summary-only compare strip stays in the season header). Row 1
      // carries the old top strip's headline stats for THIS season; row 2
      // is the season strip minus its duplicated G / Pts cells. The Finish
      // cell shows THIS season's own total-points finish from
      // opts.seasonFinishes; seasons without one get a dash.
      let _sumCardHTML = '';
      if (!_summaryOnly) {
        const _hl = _seasonHeadline(realGames, agg);
        const _cell = (label, val) => `<div class="gl-sum-cell"><span class="gl-sum-label">${label}</span><span class="gl-sum-val">${val}</span></div>`;
        let _row1;
        if (isProjection) {
          _row1 = _cell('Total', '~' + fmtPts(projTotalPts))
            + _cell('PPG', '~' + _r1(projPpg))
            + _cell('Finish', '-')
            + _cell('Gms', String(projGames))
            + _cell('Median', '-')
            + _cell('Best', '-');
        } else {
          const _finStr = _finishStr(year);
          const _rankCell = (_finStr && POS)
            ? `<div class="gl-sum-cell"><span class="gl-sum-label">Finish</span><span class="gl-sum-rank">${_pmEsc(POS + _finStr)}</span></div>`
            : _cell('Finish', '-');
          _row1 = _cell('Total', agg.n ? _r1(_hl.total) : '-')
            + _cell('PPG', _hl.ppg != null ? _r1(_hl.ppg) : '-')
            + _rankCell
            + _cell('Gms', String(agg.n))
            + _cell('Median', _hl.median != null ? _r1(_hl.median) : '-')
            + _cell('Best', _hl.bestPts != null ? _r1(_hl.bestPts) + (_hl.bestWeek != null ? ` <span class="gl-sum-sub">W${_hl.bestWeek}</span>` : '') : '-');
        }
        _sumCardHTML = `<div class="gl-sum-card"><div class="gl-sum-main">${_row1}</div>`
          + `<div class="mini-stats gl-sum-avgs">${_stripHTML(stripItems.slice(2), stripN)}</div></div>`;
      }

      let rows = '';
      gameLogs.forEach((game) => {
        // Projection row
        if (game.is_projection) {
          const projVal = game.fantasy_pts != null ? fmtPts(game.fantasy_pts) : '-';
          rows += `
            <tr class="game-log-table-row game-log-proj-row">
              <td class="sticky glc-date">${_dateStr(game) || `Wk ${game.week}`}</td>
              <td class="game-log-table-opp glc-opp">${_oppCell(game, '-')}</td>
              <td class="game-log-table-pts game-log-proj-pts glc-pts">${projVal}</td>
              ${allCols.filter((c) => c.k !== 'pts').map((c) => `<td class="dash glc-${c.k}${c.deep ? ' gl-deep' : ''}">-</td>`).join('')}
            </tr>
          `;
          return;
        }

        const isBye = game.is_bye === true;
        const s = game.stats || {};
        const hasAnyStats = !isBye && (
          s.pass_yd != null || s.rush_att != null || s.rec != null || s.rec_tgt != null
          || s.fgm != null || s.xpm != null || s.fgm_0_19 != null
          || s.pts_allow != null || s.sack != null);
        const rowClass = isBye ? 'game-log-table-row game-log-bye'
          : hasAnyStats ? 'game-log-table-row' : 'game-log-table-row game-log-no-stats';
        const ptsStep = hasAnyStats && game.fantasy_pts != null ? _glWashStep('pts', game.fantasy_pts) : 0;
        const ptsCell = isBye ? '-' : hasAnyStats
          ? (game.fantasy_pts != null ? fmtPts(game.fantasy_pts) : '-')
          : '<span class="gl-dnp">DNP</span>';

        let cells = '';
        groups.forEach((gr) => {
          gr.cols.forEach((c, ci) => {
            if (c.k === 'pts') return; // Pts lives in its own fixed column
            const v = (isBye || !hasAnyStats) ? null : c.get(game);
            const step = _glWashStep(c.k, v);
            const cls = ((ci === 0 ? 'sec-start ' : '') + 'glc-' + c.k + ' ' + (c.deep ? 'gl-deep ' : '') + (step ? 'gl-w' + step : '')).trim();
            cells += `<td class="${cls}">${v == null ? '-' : c.fmt(v)}</td>`;
          });
        });

        rows += `
          <tr class="${rowClass}">
            <td class="sticky glc-date">${isBye ? '<span class="bye-code">BYE</span>' : _dateStr(game)}</td>
            <td class="game-log-table-opp glc-opp">${_oppCell(game, '-')}</td>
            <td class="game-log-table-pts sec-start glc-pts${ptsStep ? ' gl-w' + ptsStep : ''}">${ptsCell}</td>
            ${cells}
          </tr>
        `;
      });

      // Tfoot: season totals. Rates recompute from totals, shares average.
      let tfoot = '';
      if (isProjection) {
        const span = Math.max(allCols.length - 1, 1);
        // Same rule as the group headers: deep columns collapse to 0
        // width (they are not removed), so the note spans every column
        // in both Detailed states.
        const coreSpan = span;
        tfoot = `
          <tfoot>
            <tr class="game-log-table-total game-log-proj-row">
              <td class="sticky glc-date"><strong>Total</strong></td>
              <td class="glc-opp"><strong>${projGames}G</strong></td>
              <td class="game-log-table-pts game-log-proj-pts glc-pts"><strong>${fmtPts(projTotalPts)}</strong></td>
              <td colspan="${window._glDetailed ? span : coreSpan}" data-cs-all="${span}" data-cs-core="${coreSpan}" class="gl-tfoot-note">* Projected - actuals update when games are played</td>
            </tr>
          </tfoot>`;
      } else {
        tfoot = `
          <tfoot>
            <tr class="game-log-table-total">
              <td class="sticky glc-date"><strong>Total</strong></td>
              <td class="glc-opp"><strong>${agg.n}G</strong></td>
              ${allCols.map((c) => {
                const t = _totFor(c, realGames);
                const cls = ((c.k === 'pts' ? 'game-log-table-pts sec-start ' : '') + 'glc-' + c.k + (c.deep ? ' gl-deep' : '')).trim();
                return `<td class="${cls}"><strong>${t == null ? '-' : c.fmt(t)}</strong></td>`;
              }).join('')}
            </tr>
          </tfoot>`;
      }

      // Summary-only (compare modal): static header, no collapse toggle and no
      // game-by-game table below the strip.
      const _hdrCls = 'game-log-year-header season-row' + ((isFirstYear || _summaryOnly) ? '' : ' closed');
      const _hdrClick = _summaryOnly ? '' : ' onclick="toggleGameLogYear(this)"';
      const _chevron = _summaryOnly ? ''
        : `<span class="game-log-year-toggle${isFirstYear ? '' : ' collapsed'}" id="toggle-${year}">▼</span>`;
      statsHTML += `
        <div class="game-log-year-section season-card">
          <div class="${_hdrCls}"${_hdrClick}>
            <div class="season-left">
              ${_chevron}
              <span class="game-log-year-title">${year} Season</span>
              ${teamBadge}
              ${isProjection ? '<span class="game-log-proj-badge">Projected</span>' : ''}
            </div>
            ${_summaryOnly ? `<div class="mini-stats">${_stripHTML(stripItems, stripN)}</div>` : `<div class="mini-stats">${_finishCell(year, isProjection)}${_stripHTML(stripItems, stripN)}</div>`}
          </div>${_summaryOnly ? '' : `
          <div class="game-log-year-content${isFirstYear ? ' expanded' : ''}" id="year-${year}">
            ${_sumCardHTML}
            <div class="table-wrap">
              <table class="game-log-table gl-adv${window._glDetailed ? ' gl-show-detail' : ''}" style="--glmin-on:${130 + _sumOn}px;--glmin-off:${130 + _sumOff}px">
                ${_colgroupHTML}
                <thead>
                  <tr class="grp">
                    <th colspan="2"></th>
                    ${groups.map((gr) => {
                      const core = gr.cols.filter((c) => !c.deep).length;
                      const all = gr.cols.length;
                      const hasDeep = all > core;
                      // The header always spans ALL of the group's columns,
                      // in both Detailed states. On this fixed-layout table
                      // the deep columns are not removed while Detailed is
                      // off, they collapse to 0 width, so spanning them adds
                      // no width. Spanning only the core count misaligns
                      // every group whose deep columns are interleaved with
                      // core ones (RB Rushing: Car% sits between Yd/A and
                      // TD, so a core-only span covered Car/Yd/Yd/A/Car%,
                      // pushed Receiving one column left onto the rushing
                      // TD, and left the all-deep Usage header's text
                      // overflowing over Receiving's tail: "RECEIV USAGE").
                      // An all-deep group (Usage) still carries gl-deep so
                      // its header hides while Detailed is off (dashboard.css
                      // scopes that hide to the grp row; Usage is the last
                      // group, so removing its header shifts nothing).
                      const attrs = hasDeep ? ` data-cs-all="${all}" data-cs-core="${all}"` : '';
                      const cls = 'grp-h' + (hasDeep && core === 0 && !window._glDetailed ? ' gl-deep' : '');
                      return `<th colspan="${all}" class="${cls}"${attrs}>${gr.label}</th>`;
                    }).join('')}
                  </tr>
                  <tr class="cols">
                    <th class="sticky glc-date">Date</th>
                    <th class="glc-opp">Opp</th>
                    ${groups.map((gr) => gr.cols.map((c, ci) =>
                      `<th class="${((ci === 0 ? 'sec-start ' : '') + 'glc-' + c.k + (c.deep ? ' gl-deep' : '')).trim()}">${c.k === 'pts' && (isProjection || isMixed) ? 'Pts *' : c.h}</th>`
                    ).join('')).join('')}
                  </tr>
                </thead>
                <tbody>
                  ${rows}
                </tbody>
                ${tfoot}
              </table>
              <div class="scroll-hint" aria-hidden="true">&#10095;&#10095;</div>
            </div>
          </div>`}
        </div>
      `;
    });

    statsHTML += `
        </div>
      </div>
    `;
  }
  return statsHTML || '<div class="player-modal-loading" style="padding:40px 0;"><div style="color:var(--text-muted);font-size:13px;">No game log data available.</div></div>';
}

// Frozen-pane cover state for game-log tables: while a game-log wrap is
// scrolled sideways it carries .gl-scrolled, which lets the grp header
// row's corner patch in dashboard.css extend over the Pts segment of the
// pane so group labels hide from the pane's right edge, not the
// corner's. Delegated in the capture phase because scroll does not
// bubble; the class only flips when a wrap crosses scrollLeft 0.
//
// The same pass keeps the pane edge clean of glyph debris: a header
// label whose text straddles the pane's right edge while most of it is
// still covered (the last "T" of ATT, the tail of PASSING) would
// otherwise show as a disembodied tip floating at the edge. Once per
// animation frame per scroll, the straddling header cell is clipped at
// its text's right edge, so each label stays fully hidden until at
// least half of it has legitimately emerged past the pane. clip-path
// does not affect layout, and clips are cleared as soon as a cell no
// longer straddles or the wrap returns to rest.
if (!window._glScrollCoverWired) {
  window._glScrollCoverWired = true;
  const _glClipped = new WeakMap();
  const _glClipPass = function (w) {
    let clipped = _glClipped.get(w);
    if (!clipped) { clipped = new Set(); _glClipped.set(w, clipped); }
    const clear = function (el) {
      if (el.style.clipPath) el.style.clipPath = '';
      clipped.delete(el);
    };
    if (w.scrollLeft <= 0) { Array.from(clipped).forEach(clear); return; }
    const rows = w.querySelectorAll(':scope > table.game-log-table thead tr');
    if (rows.length < 2) return;
    const grpTh = rows[0].children, colsTh = rows[1].children;
    const mobile = window.matchMedia('(max-width: 768px)').matches;
    const frozen = mobile ? 3 : 2;
    if (!colsTh[frozen - 1]) return;
    const wr = w.getBoundingClientRect();
    const edge = colsTh[frozen - 1].getBoundingClientRect().right - wr.left;
    const grpEdge = mobile ? edge
      : grpTh[0].getBoundingClientRect().right - wr.left;
    const check = function (th, rowEdge) {
      if (!th || !th.textContent.trim()) { if (th) clear(th); return; }
      const cr = th.getBoundingClientRect();
      const rg = document.createRange();
      rg.selectNodeContents(th);
      const tr = rg.getBoundingClientRect();
      const cellLeft = cr.left - wr.left;
      const textL = tr.left - wr.left, textR = tr.right - wr.left;
      const vis = textR - rowEdge;
      if (textL < rowEdge && vis > 0 && vis < (textR - textL) / 2) {
        th.style.clipPath =
          'inset(0 0 0 ' + Math.min(textR - cellLeft, cr.width) + 'px)';
        clipped.add(th);
      } else {
        clear(th);
      }
    };
    for (let i = 1; i < grpTh.length; i++) check(grpTh[i], grpEdge);
    for (let i = frozen; i < colsTh.length; i++) check(colsTh[i], edge);
  };
  let _glRaf = 0, _glPendingWrap = null;
  document.addEventListener('scroll', function (e) {
    const w = e.target;
    if (!w || !w.classList || !w.classList.contains('table-wrap')) return;
    if (!w.querySelector(':scope > table.game-log-table')) return;
    w.classList.toggle('gl-scrolled', w.scrollLeft > 0);
    _glPendingWrap = w;
    if (!_glRaf) {
      _glRaf = requestAnimationFrame(function () {
        _glRaf = 0;
        const pw = _glPendingWrap;
        _glPendingWrap = null;
        if (pw) _glClipPass(pw);
      });
    }
  }, true);
}

// Detailed toggle for the game-log tables (Standings pattern): flips the
// deep (advanced) columns in every season table of the section at once.
// The tables carry their state in the gl-show-detail class; group header
// and projection-note colspans swap between the render-stamped
// data-cs-core / data-cs-all values so headers stay over their columns,
// and the colgroup's stat cols swap between their render-stamped
// data-pct-on / data-pct-off percentage widths.
//
// The swap is animated (Kaedon's approved mock, 2026-12-16): a FLIP pass
// pins the stat cols to their current pixel widths, flips the state,
// and interpolates to the target widths over 450ms easeOutCubic while
// the deep cells fade (in late on expand, out fast on contract). The
// frozen Date/Opp cols are never pinned or moved. Group colspans go to
// full at the START of an expand and to core only at the END of a
// contract, so headers sit over their columns in every final state.
// prefers-reduced-motion (or a hidden / colgroup-less table) keeps the
// old instant toggle. A re-toggle mid-flight cancels the running frame
// and restarts cleanly from the widths on screen at that moment.
window.glSetDetailed = function (input) {
  const on = !!(input && input.checked);
  window._glDetailed = on;
  try { localStorage.setItem('br-gamelog-detailed', on ? '1' : '0'); } catch (e) { /* private mode */ }
  const section = (input && input.closest('.player-modal-section')) || document;
  const reduce = typeof window.matchMedia === 'function'
    && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  section.querySelectorAll('table.game-log-table').forEach((t) => {
    _glApplyDetailed(t, on, !reduce);
  });
};

function _glSetColPcts(t, on) {
  t.querySelectorAll('colgroup col[data-pct-on]').forEach((col) => {
    col.style.width = (on ? col.dataset.pctOn : col.dataset.pctOff) + '%';
  });
}

function _glSwapColspans(t, on) {
  t.querySelectorAll('[data-cs-all]').forEach((el) => {
    el.colSpan = on ? el.dataset.csAll : el.dataset.csCore;
  });
}

function _glApplyDetailed(t, on, animate) {
  // Cancel any in-flight animation and strip its inline residue; the
  // class/colspan state it leaves behind is always a coherent one (see
  // the ordering rules in glSetDetailed's comment), and the fresh call
  // below measures from whatever is actually on screen.
  if (t._glAnimRaf) {
    cancelAnimationFrame(t._glAnimRaf);
    t._glAnimRaf = null;
    t.style.width = '';
    t.style.minWidth = '';
    t.querySelectorAll('.gl-deep').forEach((el) => {
      el.style.transition = '';
      el.style.opacity = '';
    });
  }
  const statCols = Array.from(t.querySelectorAll('colgroup col'))
    .filter((c) => c.dataset && c.dataset.pctOn !== undefined);
  const headCells = t.querySelectorAll('thead tr.cols th');
  const fromTableW = t.getBoundingClientRect ? t.getBoundingClientRect().width : 0;
  if (!animate || !statCols.length || !fromTableW || headCells.length < 3) {
    t.classList.toggle('gl-show-detail', on);
    _glSwapColspans(t, on);
    _glSetColPcts(t, on);
    return;
  }
  const statHeads = Array.from(headCells).slice(2);
  const widths = () => statHeads.map((th) => th.getBoundingClientRect().width);
  const fromW = widths();

  // Probe the target state: flip state, colspans and col percentages,
  // measure the true end layout (this also captures the phone
  // breakpoint's min-width sums, where the two states' table widths
  // differ), then set up the motion from the probed end state.
  t.classList.toggle('gl-show-detail', on);
  _glSwapColspans(t, on);
  _glSetColPcts(t, on);
  const toW = widths();
  const toTableW = t.getBoundingClientRect().width;
  const deepCells = Array.from(t.querySelectorAll('.gl-deep'));

  if (!on) {
    // Contract keeps the deep columns on screen while they shrink:
    // state class and full colspans stay until they reach zero.
    t.classList.add('gl-show-detail');
    _glSwapColspans(t, true);
  }
  // Pin the table and every stat col at the start frame so nothing
  // jumps; the phone min-width is pinned off for the same reason (the
  // inline table width carries the motion instead). The frozen cols
  // are never pinned: they are 44/86px in both states already.
  t.style.minWidth = '0px';
  t.style.width = fromTableW + 'px';
  statCols.forEach((c, i) => { c.style.width = fromW[i] + 'px'; });
  if (on) deepCells.forEach((el) => { el.style.opacity = '0'; });
  void t.offsetWidth; // commit the pinned start state before animating

  if (on) {
    deepCells.forEach((el) => {
      el.style.transition = 'opacity 200ms ease 180ms';
      el.style.opacity = '1';
    });
  } else {
    deepCells.forEach((el) => {
      el.style.transition = 'opacity 150ms ease';
      el.style.opacity = '0';
    });
  }

  const DUR = 450;
  const t0 = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
  const step = (now) => {
    const raw = Math.min(((now || t0) - t0) / DUR, 1);
    const p = 1 - Math.pow(1 - raw, 3); // easeOutCubic
    statCols.forEach((c, i) => {
      c.style.width = (fromW[i] + (toW[i] - fromW[i]) * p) + 'px';
    });
    t.style.width = (fromTableW + (toTableW - fromTableW) * p) + 'px';
    if (raw < 1) {
      t._glAnimRaf = requestAnimationFrame(step);
      return;
    }
    t._glAnimRaf = null;
    if (!on) {
      // Contract finishes by removing the deep columns for real:
      // state class and core colspans land only now, at zero width.
      t.classList.remove('gl-show-detail');
      _glSwapColspans(t, false);
    }
    deepCells.forEach((el) => {
      el.style.transition = '';
      el.style.opacity = '';
    });
    t.style.width = '';
    t.style.minWidth = '';
    _glSetColPcts(t, on); // release the pins back to % widths
  };
  t._glAnimRaf = requestAnimationFrame(step);
}

// Averages/Totals toggle for the game-log season summary cards. Flips the
// per-game average values in every season's card (and in the summary-only
// compare strip in the season header); the weekly tables are unaffected.
window.glSetAvgTot = function (mode, el) {
  window._glAvgTot = mode;
  const section = (el && el.closest('.player-modal-section')) || document;
  section.querySelectorAll('.gl-toggle span').forEach((s) => {
    s.classList.toggle('on', s.dataset.mode === mode);
  });
  section.querySelectorAll('.ms b').forEach((b) => {
    b.textContent = mode === 'tot' ? b.dataset.tot : b.dataset.avg;
  });
};



const _advMetricsCache = new Map();
const _advRanksCache = new Map(); // session cache for player-metric-ranks responses
let _advMetricsToken = 0; // incremented on each loadAdvancedMetrics call; guards stale callbacks

// _advFetch is now defined in app.js (with @public-js:include markers) so it's
// available in all bundles: app.min.js, public.js, and app-features.js.

// ── Advanced-metrics config cache ────────────────────────────────────────────
// Fetches LEADERBOARD_METRICS in frontend format once; cached for the session.
let _advMetricsCfg = null;
function _ensureAdvMetricsCfg() {
  if (_advMetricsCfg) return Promise.resolve(_advMetricsCfg);
  return _advFetch('/api/advanced-metrics/config', 12000)
    .then(function(r) { return r.ok ? r.json() : {}; })
    .then(function(d) { _advMetricsCfg = d.metrics || {}; return _advMetricsCfg; })
    .catch(function() { return {}; });
}

// Week-range helpers live in static/week_range.js, loaded by the core shell.

// Empty state for the Advanced tab when a player has no charted metrics.
function _pmAdvEmptyHTML() {
  return '<div class="pm-adv-empty">'
    + '<div class="pm-adv-empty-title">No advanced metrics for this player</div>'
    + '<div class="pm-adv-empty-sub">There is nothing to show yet. Metrics appear here once his games are charted.</div>'
    + '</div>';
}

// Per-category "Show N more" expander for the Advanced tab detail metrics.
// The toggle button sits directly before the hidden detail container.
window.pmToggleAdvDetails = function (btn) {
  if (!btn) return;
  const wrap = btn.nextElementSibling;
  if (!wrap) return;
  const show = !!wrap.hidden;
  wrap.hidden = !show;
  btn.setAttribute('aria-expanded', show ? 'true' : 'false');
  const n = btn.getAttribute('data-count') || '';
  btn.textContent = show ? 'Show less' : ('Show ' + n + ' more');
};

function _advParseSeasons(raw) {
  return String(raw || '').split(',').map(function(s) { return s.trim(); })
    .filter(function(s) { return /^\d{4}$/.test(s); })
    .map(Number);
}

window.advPickSeason = function(playerId, leagueId, yr) {
  const careerBtn = document.querySelector('.adv-season-pill[data-year="career"]');
  const yearPills = document.querySelectorAll('.adv-season-pill[data-year]:not([data-year="career"])');
  const careerOn = !!(careerBtn && careerBtn.classList.contains('active'));
  const selected = [];
  yearPills.forEach(function(p) {
    if (p.classList.contains('active')) selected.push(Number(p.dataset.year));
  });
  if (yr === 'career') {
    loadAdvancedMetrics(playerId, leagueId, 'career');
    return;
  }
  const year = Number(yr);
  if (careerOn || !selected.length) {
    loadAdvancedMetrics(playerId, leagueId, year);
    return;
  }
  if (selected.indexOf(year) >= 0) {
    const next = selected.filter(function(s) { return s !== year; });
    if (!next.length) return;
    next.sort(function(a, b) { return b - a; });
    loadAdvancedMetrics(playerId, leagueId, next.length === 1 ? next[0] : next.join(','));
    return;
  }
  const next = selected.concat([year]);
  next.sort(function(a, b) { return b - a; });
  loadAdvancedMetrics(playerId, leagueId, next.join(','));
};

/**
 * Player modal metrics tab: PRO metrics (VORP, WAR, WOPR, trends) are stripped
 * server-side for free users. After a successful metrics render, free users
 * get one slim dismissible line saying what was omitted, with a one-tap
 * upgrade path. The dismissal is remembered (brUpsell infra in paywall.js),
 * so it never nags. PRO users and error/empty states see nothing.
 */
function _pmMaybeProFooter(contentEl) {
  try {
    var root = document.getElementById('page-root');
    if (!root || root.getAttribute('data-premium') === 'true') return;
    if (!window.brUpsell) return;
    var wrap = document.createElement('div');
    wrap.className = 'pm-pro-footer';
    contentEl.appendChild(wrap);
    var shown = window.brUpsell.nudge(wrap, {
      key: 'pm-metrics',
      feature: 'advanced-metrics-metric-wopr',
      message: 'PRO adds VORP, WAR, WOPR, and trend intelligence for every player.',
      ctaLabel: 'Unlock'
    });
    if (!shown && wrap.parentNode) wrap.parentNode.removeChild(wrap);
  } catch (_) { /* never break the metrics tab for a prompt */ }
}

// ── Week chip selector (Advanced tab) ────────────────────────────────────
// The Weeks group is a row of week chips (W1..W<max>) sharing the season
// pill template: chips toggle individually, pointer drag-paint adds or
// removes a run, and the selection can be non-contiguous. The selection
// travels to the API as a `weeks` set (weeks=5,9,10,11,12); selecting
// every available week is the canonical no-week-args full-season load.
function _advSortedWeekSet(weeks) {
  return [...new Set((weeks || []).map(Number).filter(function(w) { return w > 0; }))]
    .sort(function(a, b) { return a - b; });
}

function _advGroupWeeksLabel(weeks) {
  const s = _advSortedWeekSet(weeks);
  const parts = [];
  let i = 0;
  while (i < s.length) {
    let j = i;
    while (j + 1 < s.length && s[j + 1] === s[j] + 1) j++;
    parts.push(j > i ? 'W' + s[i] + '\u2013' + s[j] : 'W' + s[i]);
    i = j + 1;
  }
  return parts.join(' + ');
}

function _advIsFullWeekSet(selected, availableWeeks) {
  const sel = _advSortedWeekSet(selected);
  const avail = _advSortedWeekSet(availableWeeks);
  return sel.length === avail.length
    && avail.every(function(w) { return sel.indexOf(w) >= 0; });
}

function _advWeeksReadout(selected, availableWeeks) {
  const sel = _advSortedWeekSet(selected);
  const avail = _advSortedWeekSet(availableWeeks);
  if (!avail.length || !sel.length) return '';
  if (_advIsFullWeekSet(sel, avail)) {
    return 'Full season \u00B7 Weeks ' + avail[0] + '\u2013' + avail[avail.length - 1];
  }
  return _advGroupWeeksLabel(sel) + ' \u00B7 ' + sel.length
    + (sel.length === 1 ? ' week' : ' weeks');
}

function _advLoadWeekSet(playerId, leagueId, season, selected, availableWeeks) {
  const avail = _advSortedWeekSet(availableWeeks);
  const sel = _advSortedWeekSet(selected)
    .filter(function(w) { return avail.indexOf(w) >= 0; });
  if (!sel.length) return;
  if (_advIsFullWeekSet(sel, avail)) {
    loadAdvancedMetrics(playerId, leagueId, season);
    return;
  }
  loadAdvancedMetrics(playerId, leagueId, season, null, null, sel);
}

function _advWireWeekChips(playerId, leagueId, season, availableWeeks, selected) {
  const wrap = document.getElementById('advWeekChips');
  if (!wrap) return;
  const avail = _advSortedWeekSet(availableWeeks);
  const sel = new Set(_advSortedWeekSet(selected));
  const readout = document.getElementById('advWeekReadout');
  const fullBtn = document.getElementById('advWeekFullBtn');
  let paintMode = null;
  let dirty = false;

  function paint() {
    if (readout) readout.textContent = _advWeeksReadout([...sel], avail);
    if (fullBtn) fullBtn.classList.toggle('active', _advIsFullWeekSet([...sel], avail));
  }
  function applyChip(chip, mode, painted) {
    const w = Number(chip.getAttribute('data-week'));
    if (!w || avail.indexOf(w) < 0) return;
    if (mode === 'add' && !sel.has(w)) {
      sel.add(w);
      chip.classList.add('active');
      chip.classList.add(painted ? 'adv-chip-paint' : 'adv-chip-pop');
      dirty = true;
    } else if (mode === 'remove' && sel.has(w) && sel.size > 1) {
      sel.delete(w);
      chip.classList.remove('active');
      dirty = true;
    }
    paint();
  }
  function commit() {
    if (!dirty) return;
    dirty = false;
    _advLoadWeekSet(playerId, leagueId, season, [...sel], avail);
  }

  wrap.querySelectorAll('.adv-week-chip').forEach(function(chip) {
    chip.addEventListener('pointerdown', function(e) {
      if (chip.disabled) return;
      e.preventDefault();
      const w = Number(chip.getAttribute('data-week'));
      paintMode = sel.has(w) ? 'remove' : 'add';
      applyChip(chip, paintMode, false);
    });
    chip.addEventListener('pointerenter', function() {
      if (!paintMode || chip.disabled) return;
      applyChip(chip, paintMode, true);
    });
    // Keyboard activation (click with no pointer detail): toggle + commit.
    chip.addEventListener('click', function(e) {
      if (e.detail !== 0 || chip.disabled) return;
      const w = Number(chip.getAttribute('data-week'));
      paintMode = sel.has(w) ? 'remove' : 'add';
      applyChip(chip, paintMode, false);
      paintMode = null;
      commit();
    });
  });
  window.addEventListener('pointerup', function() {
    if (!paintMode) return;
    paintMode = null;
    commit();
  });

  if (fullBtn) {
    fullBtn.addEventListener('click', function() {
      loadAdvancedMetrics(playerId, leagueId, season);
    });
  }
  // Presets live in the meta block beside the chips row, not inside the
  // chips container -- scope the lookup to it (falling back to the wrap).
  const metaEl = document.getElementById('advWeekMeta');
  (metaEl || wrap).querySelectorAll('[data-wk-preset]').forEach(function(btn) {
    btn.addEventListener('click', function() {
      const n = btn.getAttribute('data-wk-preset') === 'last3' ? 3 : 5;
      if (avail.length <= n) {
        loadAdvancedMetrics(playerId, leagueId, season);
        return;
      }
      _advLoadWeekSet(playerId, leagueId, season, avail.slice(avail.length - n), avail);
    });
  });
}

// Capture the currently painted metric-bar widths, keyed by metric, BEFORE
// a re-render replaces #advancedMetricsContent. Bars carry their metric key
// in data-metric-key (set by buildAdvancedMetricsHTML's _cells()).
function _pmAdvCaptureBarWidths(contentEl) {
  const prev = {};
  if (!contentEl) return prev;
  contentEl.querySelectorAll('.pm-comp-bar[data-metric-key]').forEach(function(bar) {
    const k = bar.getAttribute('data-metric-key');
    if (!k || prev[k] != null) return;
    if (bar.style.width) prev[k] = bar.style.width;
  });
  return prev;
}

// Slide each re-rendered bar FROM its previously painted width TO its new
// width (350ms ease-out) -- a micro-adjust, never a repaint from zero.
// Bars with no previous counterpart render at target width, unanimated.
// Instant under prefers-reduced-motion.
function _pmAdvSlideBars(contentEl, prev) {
  if (!contentEl || !prev) return;
  if (window.matchMedia
      && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const bars = [];
  contentEl.querySelectorAll('.pm-comp-bar[data-metric-key]').forEach(function(bar) {
    const k = bar.getAttribute('data-metric-key');
    if (!k || prev[k] == null) return;
    const target = bar.style.width;
    if (!target || target === prev[k]) return;
    bar.style.transition = 'none';
    bar.style.width = prev[k];
    bars.push([bar, target]);
  });
  if (!bars.length) return;
  void contentEl.offsetWidth;  // reflow so the from-width paints first
  bars.forEach(function(pair) {
    pair[0].style.transition = 'width 350ms ease-out';
    pair[0].style.width = pair[1];
  });
  setTimeout(function() {
    bars.forEach(function(pair) { pair[0].style.transition = ''; });
  }, 400);
}

// First-ever render of the tab only: fade the metrics block in. Updates go
// through _pmAdvSlideBars instead -- painted content is never re-animated.
function _pmAdvAnimateIn(contentEl) {
  if (!contentEl) return;
  contentEl.classList.remove('adv-metrics-in');
  void contentEl.offsetWidth;
  contentEl.classList.add('adv-metrics-in');
}

function loadAdvancedMetrics(playerId, leagueId, season, weekStart, weekEnd, weeks) {
  const token = ++_advMetricsToken;
  const contentEl = document.getElementById('advancedMetricsContent');
  if (!contentEl) return;

  const isAuto = season === 'auto';
  const selectedYears = _advParseSeasons(season);
  const isMultiSeason = selectedYears.length > 1;
  const hasExplicitSeason = season != null && season !== 'career' && season !== 'auto';
  const realSeason = hasExplicitSeason && !isMultiSeason;
  // Non-contiguous week set (chip selector): when given it wins over the
  // contiguous weekStart/weekEnd pair, which stays for legacy callers.
  const selectedWeeks = (realSeason && Array.isArray(weeks) && weeks.length)
    ? _advSortedWeekSet(weeks) : null;
  const hasWeekRange = realSeason && (selectedWeeks != null
    || (weekStart != null && weekEnd != null));

  const leagueParam = leagueId ? `&league_id=${encodeURIComponent(leagueId)}` : '';
  const seasonParam = hasExplicitSeason ? `&season=${encodeURIComponent(season)}` : '';
  const weekParam = selectedWeeks
    ? `&weeks=${selectedWeeks.join(',')}`
    : (hasWeekRange ? `&week_start=${weekStart}&week_end=${weekEnd}` : '');
  const url = `/api/player-advanced-metrics/${encodeURIComponent(playerId)}?_=1${leagueParam}${seasonParam}${weekParam}`;

  // When season is explicitly known and no week range, pre-fetch ranks in parallel
  // with the metrics request so we can render once with both instead of two renders.
  // Ranks fetches get a 30s budget (not the usual 12s): the endpoint computes
  // whole-position ranks live on a cold cache, and a 12s abort silently
  // resolved to null and rendered the whole tab with no "(#N)" rank subs.
  let _earlyRanksPromise = null;
  if (realSeason && !hasWeekRange) {
    let _rUrl = `/api/player-metric-ranks/${encodeURIComponent(playerId)}?season=${season}`;
    if (leagueId) _rUrl += `&league_id=${encodeURIComponent(leagueId)}`;
    const _rCached = _advRanksCache.get(_rUrl);
    _earlyRanksPromise = _rCached
      ? Promise.resolve(_rCached)
      : _advFetch(_rUrl, 30000).then(r => r.ok ? r.json() : null).catch(() => null).then(d => {
          if (d && d.ranks) {
            _advRanksCache.set(_rUrl, d);
            if (_advRanksCache.size > 20) _advRanksCache.delete(_advRanksCache.keys().next().value);
          }
          return d;
        });
  }

  const _cached = _advMetricsCache.get(url);
  // In-place refresh: already-painted metrics stay painted while a new
  // selection refetches; the spinner only covers a truly empty tab.
  const _hadPainted = !!contentEl.querySelector('.adv-metrics-grid, .pm-adv-empty');
  if (!_cached && !_hadPainted) {
    contentEl.innerHTML = `
      <div style="padding:12px 0;display:flex;align-items:center;gap:10px;">
        <div class="loading-spinner" style="width:16px;height:16px;"></div>
        <span style="font-size:13px;color:var(--text-muted);">Loading...</span>
      </div>
    `;
  }

  (_cached ? Promise.resolve(_cached) : _advFetch(url, 12000)
    .then(res => {
      // 404 = no stored metrics for this player. Surface that as an empty
      // payload instead of throwing -- the old `!res.ok` throw made a missing
      // row look like a network failure ("Retry").
      if (res.status === 404) {
        return res.json().catch(function() {
          return { error: 'No metrics available for this player' };
        });
      }
      if (!res.ok) throw new Error('HTTP ' + res.status);
      return res.json();
    })
    .then(data => {
      if (!data.error && !data.premium_required) {
        _advMetricsCache.set(url, data);
        if (_advMetricsCache.size > 8) _advMetricsCache.delete(_advMetricsCache.keys().next().value);
      }
      return data;
    }))
    .then(metricsData => {
      if (token !== _advMetricsToken) return; // superseded by a newer call
      if (metricsData.error || metricsData.premium_required) {
        // No-metrics state (the endpoint 404s into an error payload, and
        // premium_required arrives on the same shape with no distinct
        // paywall rendering in this tab): show the honest empty state.
        contentEl.innerHTML = _pmAdvEmptyHTML();
        return;
      }

      const availableSeasons = metricsData.available_seasons || [];

      // Auto mode: redirect to most recent season without rendering career view
      if (isAuto && availableSeasons.length > 0) {
        loadAdvancedMetrics(playerId, leagueId, availableSeasons[0]);
        return;
      }

      const activeSeason = metricsData.season;
      const selectedFromResp = (metricsData.selected_seasons || []).map(Number).filter(Boolean);
      const combinedYears = isMultiSeason
        ? (selectedFromResp.length ? selectedFromResp : selectedYears)
        : [];
      const isCareer = season === 'career' || (activeSeason == null && !isMultiSeason);

      // Update year label in section header
      const seasonLabelEl = document.getElementById('advMetricsSeasonLabel');
      if (seasonLabelEl) {
        let _wk = '';
        const _respWeeks = (metricsData.weeks || []).map(Number).filter(Boolean);
        if (_respWeeks.length) {
          // Non-contiguous selection: show the grouped set, never a fake
          // contiguous range. A full selection reads as the full season.
          const _availW = (metricsData.available_weeks || []).map(Number);
          _wk = _advIsFullWeekSet(_respWeeks, _availW)
            ? ' · Full season'
            : ' · ' + _advGroupWeeksLabel(_respWeeks);
        } else if (metricsData.week_start != null) {
          _wk = (metricsData.week_start === metricsData.week_end)
            ? ` · W${metricsData.week_start}`
            : ` · W${metricsData.week_start}–W${metricsData.week_end}`;
        }
        if (isMultiSeason) {
          seasonLabelEl.textContent = combinedYears.join(' + ');
        } else {
          seasonLabelEl.textContent = isCareer ? 'Career' : ((activeSeason || '') + _wk);
        }
      }

      const activeWS = metricsData.week_start != null ? Number(metricsData.week_start) : null;
      const activeWE = metricsData.week_end != null ? Number(metricsData.week_end) : null;
      const weekActive = activeWS != null;
      const availableWeeks = (metricsData.available_weeks || []).map(Number);

      // Season pills above the layout - always show when there's at least 1 season
      const pillsEl = document.getElementById('advMetricsPills');
      if (pillsEl && availableSeasons.length >= 1) {
        const lidExpr = leagueId ? `'${leagueId}'` : 'null';
        const activeYears = isMultiSeason
          ? combinedYears
          : ((!isCareer && activeSeason) ? [Number(activeSeason)] : []);
        const lidPick = leagueId ? `'${leagueId}'` : 'null';
        let pillsHTML = '<div class="adv-time-wrap"><div class="adv-time-ctl">';
        pillsHTML += '<div class="adv-time-group"><div class="adv-time-label">Season</div>';
        pillsHTML += '<div class="adv-metrics-season-pills">';
        pillsHTML += `<button type="button" class="adv-season-pill${isCareer ? ' active' : ''}" data-year="career" onclick="advPickSeason('${playerId}', ${lidPick}, 'career')">Career</button>`;
        availableSeasons.forEach(yr => {
          const activeClass = (!isCareer && activeYears.indexOf(Number(yr)) >= 0) ? ' active' : '';
          pillsHTML += `<button type="button" class="adv-season-pill${activeClass}" data-year="${yr}" onclick="advPickSeason('${playerId}', ${lidPick}, ${yr})">${yr}</button>`;
        });
        pillsHTML += '</div>';
        if (availableSeasons.length >= 2) {
          pillsHTML += '<div class="adv-season-hint">Tap more years to combine · only seasons with data are listed</div>';
        }
        pillsHTML += '</div>';
        // Week chips: only show when the player has per-week data for this season.
        if (!isCareer && !isMultiSeason && activeSeason && availableWeeks.length > 0) {
          const wkMin = Math.min(...availableWeeks);
          const wkMax = Math.max(...availableWeeks);
          const respWeeks = (metricsData.weeks || []).map(Number).filter(Boolean);
          // Current selection as a set: the server's week set when one was
          // requested, the legacy range's span otherwise, and every
          // available week when nothing is filtered (full season).
          let selWeeks;
          if (respWeeks.length) {
            selWeeks = respWeeks;
          } else if (activeWS != null) {
            selWeeks = availableWeeks.filter(function(w) { return w >= activeWS && w <= activeWE; });
          } else {
            selWeeks = availableWeeks.slice();
          }
          const selSet = new Set(selWeeks.map(Number));
          const isFullRange = _advIsFullWeekSet(selWeeks, availableWeeks);
          const lastNSet = n => availableWeeks.slice(Math.max(0, availableWeeks.length - n));
          const isLastN = n => availableWeeks.length > n
            && selWeeks.length === n
            && lastNSet(n).every(function(w) { return selSet.has(w); });
          let chipsHTML = '';
          for (let w = wkMin; w <= wkMax; w++) {
            const avail = availableWeeks.indexOf(w) >= 0;
            chipsHTML += '<button type="button" class="adv-season-pill adv-week-chip'
              + (avail && selSet.has(w) ? ' active' : '')
              + '" data-week="' + w + '"'
              + (avail ? '' : ' disabled aria-disabled="true"')
              + ' aria-label="Week ' + w + '">' + w + '</button>';
          }
          pillsHTML += '<div class="adv-time-group"><div class="adv-time-label">Weeks</div>'
            + '<div class="adv-week-chips" id="advWeekChips">'
            + '<button type="button" class="adv-season-pill adv-week-full-btn'
            + (isFullRange ? ' active' : '') + '" id="advWeekFullBtn">Full Season</button>'
            + chipsHTML
            + '</div>'
            + '<div class="adv-week-meta" id="advWeekMeta">'
            + '<span class="adv-week-readout" id="advWeekReadout">'
            + _advWeeksReadout(selWeeks, availableWeeks) + '</span>'
            + '<span class="adv-wk-presets">'
            + '<button type="button" class="adv-wk-preset' + (isLastN(3) ? ' active' : '') + '" data-wk-preset="last3">Last 3</button>'
            + '<button type="button" class="adv-wk-preset' + (isLastN(5) ? ' active' : '') + '" data-wk-preset="last5">Last 5</button>'
            + '</span></div></div>';
        }
        pillsHTML += '</div></div>';
        pillsEl.innerHTML = pillsHTML;
        if (!isCareer && !isMultiSeason && activeSeason && availableWeeks.length > 0) {
          const _respWeeks = (metricsData.weeks || []).map(Number).filter(Boolean);
          const _selWeeks = _respWeeks.length
            ? _respWeeks
            : (activeWS != null
              ? availableWeeks.filter(function(w) { return w >= activeWS && w <= activeWE; })
              : availableWeeks.slice());
          _advWireWeekChips(playerId, leagueId, activeSeason, availableWeeks, _selWeeks);
        }
      }

      // Populate bars -- fetch metric config and ranks, then render once with both.
      // When season was known upfront (_earlyRanksPromise), the ranks fetch ran in
      // parallel with the metrics fetch so both are likely already resolved here.
      // For week-range views or auto-season, we fall back to a sequential fetch.
      _ensureAdvMetricsCfg().then(function(cfg) {
        if (token !== _advMetricsToken) return;

        if (!isCareer && activeSeason) {
          // Determine the ranks promise to use.
          let _ranksPromise;
          if (_earlyRanksPromise && !weekActive) {
            // Already in-flight or resolved from the parallel pre-fetch above.
            _ranksPromise = _earlyRanksPromise;
          } else {
            // Week-range or auto-season: fetch ranks now (season resolved from response).
            let rankUrl = `/api/player-metric-ranks/${encodeURIComponent(playerId)}?season=${activeSeason}`;
            if (leagueId) rankUrl += `&league_id=${encodeURIComponent(leagueId)}`;
            const _rankWeeks = (metricsData.weeks || []).map(Number).filter(Boolean);
            if (weekActive && _rankWeeks.length) rankUrl += `&weeks=${_rankWeeks.join(',')}`;
            else if (weekActive) rankUrl += `&week_start=${activeWS}&week_end=${activeWE}`;
            const _rCached2 = _advRanksCache.get(rankUrl);
            _ranksPromise = _rCached2
              ? Promise.resolve(_rCached2)
              : _advFetch(rankUrl, 30000).then(r => r.ok ? r.json() : null).catch(() => null).then(d => {
                  if (d && d.ranks) {
                    _advRanksCache.set(rankUrl, d);
                    if (_advRanksCache.size > 20) _advRanksCache.delete(_advRanksCache.keys().next().value);
                  }
                  return d;
                });
          }

          _ranksPromise.then(function(ranksData) {
            if (token !== _advMetricsToken) return;
            const ranks = (ranksData && ranksData.ranks && Object.keys(ranksData.ranks).length)
              ? ranksData.ranks : null;
            const counts = (ranksData && ranksData.counts) ? ranksData.counts : null;
            const bounds = (ranksData && ranksData.bounds) ? ranksData.bounds : null;
            const _prevBarW = _pmAdvCaptureBarWidths(contentEl);
            contentEl.innerHTML = buildAdvancedMetricsHTML(metricsData, ranks, cfg, weekActive, counts, bounds, ranksData && ranksData.qualification);
            if (Object.keys(_prevBarW).length) _pmAdvSlideBars(contentEl, _prevBarW);
            else _pmAdvAnimateIn(contentEl);
            _pmMaybeProFooter(contentEl);
            _pmKickTrending(playerId, metricsData, activeSeason, isCareer, isMultiSeason);
          }).catch(function() {
            const _prevBarW = _pmAdvCaptureBarWidths(contentEl);
            contentEl.innerHTML = buildAdvancedMetricsHTML(metricsData, null, cfg, weekActive, null, null);
            if (Object.keys(_prevBarW).length) _pmAdvSlideBars(contentEl, _prevBarW);
            else _pmAdvAnimateIn(contentEl);
            _pmMaybeProFooter(contentEl);
            _pmKickTrending(playerId, metricsData, activeSeason, isCareer, isMultiSeason);
          });
        } else {
          const _prevBarW = _pmAdvCaptureBarWidths(contentEl);
          contentEl.innerHTML = buildAdvancedMetricsHTML(metricsData, null, cfg, weekActive, null, null);
          if (Object.keys(_prevBarW).length) _pmAdvSlideBars(contentEl, _prevBarW);
          _pmMaybeProFooter(contentEl);
          _pmKickTrending(playerId, metricsData, activeSeason, isCareer, isMultiSeason);
        }
      });

      // Update weekly-trends panel with current season and week range.
      const wtWrap = document.getElementById('pmWeeklyTrendsWrap');
      if (wtWrap) {
        // Store active week range so pmWtRender can filter accordingly.
        wtWrap.dataset.wkStart = activeWS != null ? String(activeWS) : '';
        wtWrap.dataset.wkEnd   = activeWE != null ? String(activeWE) : '';
        // Non-contiguous selections pass the exact set through; the
        // trends panel filters by membership, not by the min/max span.
        wtWrap.dataset.wkWeeks = (metricsData.weeks || []).map(Number).filter(Boolean).join(',');

        const s = (!isCareer && activeSeason) ? String(activeSeason) : '';
        if (wtWrap.dataset.season !== s) {
          // Season changed -- reset panel so it refetches.
          wtWrap.dataset.season = s;
          wtWrap.dataset.loaded = '';
          wtWrap._weeklyData = null;
          wtWrap._weeklyDataSeason = '';
          const wtBody = document.getElementById('pmWeeklyTrendsBody');
          if (wtBody) { wtBody.style.display = 'none'; wtBody.innerHTML = ''; }
          const wtBtn = document.getElementById('pmWeeklyTrendsBtn');
          if (wtBtn) wtBtn.innerHTML = 'Trends &#9662;';
        } else if (wtWrap.dataset.loaded) {
          // Panel already loaded -- re-render with updated week range filter.
          const wtBody = document.getElementById('pmWeeklyTrendsBody');
          if (wtBody && wtBody.style.display !== 'none') {
            pmWtRender(wtWrap, wtWrap.dataset.position || '');
          }
        }
        // Auto-open on first load (body still hidden after DOM insertion).
        const wtBodyEl = document.getElementById('pmWeeklyTrendsBody');
        if (wtBodyEl && wtBodyEl.style.display === 'none') {
          pmToggleWeeklyTrends(playerId);
        }
      }

      // Tell the Trends panel whether a season-over-season view is available
      // (2+ seasons of data) so it can offer the Weekly/Season toggle.
      const trendsWrap = document.getElementById('pmWeeklyTrendsWrap');
      if (trendsWrap) {
        trendsWrap.dataset.multiseason = (availableSeasons.length >= 2) ? '1' : '';
        trendsWrap.dataset.pid = playerId;
      }
    })
    .catch(err => {
      console.error('Error loading advanced metrics:', err);
      if (token !== _advMetricsToken) return;  // superseded by a newer open
      // A transient network error (e.g. ERR_NETWORK_CHANGED on a Wi-Fi switch)
      // used to hide the whole section, so it appeared to "never load" with no
      // way to recover. Keep it visible and offer a one-tap retry instead.
      contentEl.innerHTML = '<div style="padding:14px 0;font-size:13px;color:var(--text-muted);">'
        + 'Couldn’t load advanced metrics, network hiccup. '
        + '<button type="button" class="adv-retry-btn" style="margin-left:6px;padding:4px 12px;'
        + 'border:1px solid var(--border,#334155);border-radius:6px;background:transparent;'
        + 'color:var(--accent,#3b82f6);cursor:pointer;font-weight:700;">Retry</button>'
        + '</div>';
      const _btn = contentEl.querySelector('.adv-retry-btn');
      if (_btn) _btn.addEventListener('click', function() {
        loadAdvancedMetrics(playerId, leagueId, season, weekStart, weekEnd, weeks);
      });
    });
}

// ── Player modal: season-over-season metric trend ────────────────────────────
var _pmSeasonTrendCache = {};   // key: playerId + '|' + metric  → API payload

// Switch the Trends panel between the Weekly sparklines and the Season line
// charts. Season loads lazily on first switch.
function pmTrendsSetMode(playerId, mode) {
  var weeklyEl = document.getElementById('pmWtWeekly');
  var seasonEl = document.getElementById('pmWtSeason');
  if (!weeklyEl || !seasonEl) return;
  if (mode === 'season') {
    weeklyEl.style.display = 'none';
    seasonEl.style.display = '';
    if (!seasonEl.dataset.loaded) pmLoadSeasonAll(playerId, seasonEl);
  } else {
    seasonEl.style.display = 'none';
    weeklyEl.style.display = '';
  }
}

// Season mode: render a line chart for EVERY available metric at once (no
// picker), mirroring how weekly trends shows all stats. One call with
// metrics=all returns the option list and every series together.
function pmLoadSeasonAll(playerId, host) {
  host.innerHTML = '<div style="padding:10px 0;font-size:12px;color:var(--text-muted);">Loading season trends…</div>';
  var fail = function() { host.innerHTML = '<div style="padding:10px 0;font-size:12px;color:var(--text-muted);">Couldn’t load season trends.</div>'; };
  pmSeasonTrendFetch(playerId, 'all').then(function(data) {
    if (!data || !data.options || !data.options.length || !data.series) {
      host.innerHTML = '<div style="padding:10px 0;font-size:12px;color:var(--text-muted);">No multi-season data for this player.</div>';
      return;
    }
    host.dataset.loaded = '1';
    host.innerHTML = buildSeasonTrendRows(data.options, data.series, data.position);
  }).catch(fail);
}

// Season trends in the SAME slim two-column row format as the weekly trends:
// label + season sparkline + latest value / first→latest delta / current rank.
function buildSeasonTrendRows(options, series, position) {
  var pos = (position || '').toUpperCase();
  var accent = ((getComputedStyle(document.documentElement).getPropertyValue('--accent') || '').trim()) || '#3b82f6';
  var rows = '', minYr = null, maxYr = null;
  (options || []).forEach(function(o) {
    var pts = (series || {})[o.key];
    if (!pts) return;
    var withVal = pts.filter(function(p) { return p.value != null; });
    if (withVal.length < 2) return;   // need 2+ seasons for a trend
    var vals = withVal.map(function(p) { return p.value; });
    var first = withVal[0], last = withVal[withVal.length - 1];
    if (minYr == null || first.season < minYr) minYr = first.season;
    if (maxYr == null || last.season > maxYr) maxYr = last.season;
    var improved = (last.value !== first.value)
      ? (o.lower_better ? last.value < first.value : last.value > first.value) : null;
    var color = improved === true ? '#22c55e' : (improved === false ? '#ef4444' : accent);
    var deltaTxt = pmStFmt(Math.abs(last.value - first.value), o);
    var deltaHtml = '';
    if (improved === true) deltaHtml = '<span class="pm-wt-delta" style="color:#10b981">&#9650; +' + deltaTxt + '</span>';
    else if (improved === false) deltaHtml = '<span class="pm-wt-delta" style="color:#ef4444">&#9660; -' + deltaTxt + '</span>';
    var tips = withVal.map(function(p) {
      return p.season + ' · ' + pmStFmt(p.value, o) + (p.rank != null ? ' (' + pos + p.rank + ')' : '');
    });
    var rankTxt = (last.rank != null) ? (pos + last.rank) : '';
    rows += '<div class="pm-wt-row">'
      + '<div class="pm-wt-label">' + o.label + '</div>'
      + pmSparkline(vals, color, tips)
      + '<div class="pm-wt-stats">'
      + '<div class="pm-wt-stats-top">'
      + '<span class="pm-wt-last">' + pmStFmt(last.value, o) + '</span>'
      + deltaHtml
      + '</div>'
      + (rankTxt ? '<span class="pm-wt-avg">' + rankTxt + '</span>' : '')
      + '</div></div>';
  });
  if (!rows) return '<div style="padding:10px 0;color:var(--text-muted);font-size:12px;">Not enough multi-season data.</div>';
  return '<div class="pm-wt-grid pm-st-rows">' + rows + '</div>'
    + '<div class="pm-wt-footer">' + (minYr && maxYr ? (minYr + '&ndash;' + maxYr + ' &middot; ') : '')
    + '&#9650;&#9660; = first&rarr;latest season</div>';
}

function pmSeasonTrendFetch(playerId, metric) {
  var ck = playerId + '|' + (metric || '');
  if (_pmSeasonTrendCache[ck]) return Promise.resolve(_pmSeasonTrendCache[ck]);
  var url = '/api/player-advanced-metrics-trend/' + encodeURIComponent(playerId);
  if (metric) url += '?metrics=' + encodeURIComponent(metric);
  return _pmFetch(url, 15000).then(function(r) { return r.ok ? r.json() : null; }).then(function(d) {
    if (d) _pmSeasonTrendCache[ck] = d;
    return d;
  });
}

function pmStFmt(v, opt) {
  if (v == null) return '--';
  opt = opt || {};
  if (opt.pct) { var p = opt.pct_frac ? v * 100 : v; return (Math.round(p * 10) / 10) + '%'; }
  if (opt.integer) return Math.round(v).toLocaleString();
  return String(Math.round(v * 100) / 100);
}

// Line chart of one metric across seasons. Value drives the line; each point is
// annotated with the season and that season's positional rank, and the line is
// colored by whether the metric improved (respecting lower-is-better metrics).
function pmSeasonTrendChartHTML(points, opt, position) {
  opt = opt || {};
  var pos = (position || '').toUpperCase();
  var withVal = points.filter(function(p) { return p.value != null; });
  if (!withVal.length) return '<div style="padding:10px 0;font-size:12px;color:var(--text-muted);">No data for this metric.</div>';

  var vals = withVal.map(function(p) { return p.value; });
  var vmin = Math.min.apply(null, vals), vmax = Math.max.apply(null, vals);
  var span = (vmax - vmin) || Math.abs(vmax) || 1;
  var padV = span * 0.15;
  var lo = vmin - padV, hi = vmax + padV;

  var W = 320, H = 152, padL = 22, padR = 22, padTop = 24, padBot = 40;
  var innerW = W - padL - padR, innerH = H - padTop - padBot;
  var n = points.length;
  function xAt(i) { return n === 1 ? padL + innerW / 2 : padL + (i / (n - 1)) * innerW; }
  function yAt(v) { return padTop + innerH - ((v - lo) / ((hi - lo) || 1)) * innerH; }
  // Anchor edge labels inward so the first/last season + rank text can't clip
  // against the SVG bounds (which was chopping "RB33/95" → "B33/95", etc.).
  function anchorAt(i) { return (n > 1 && i === 0) ? 'start' : (n > 1 && i === n - 1) ? 'end' : 'middle'; }

  var first = withVal[0], last = withVal[withVal.length - 1];
  var lastIdx = -1, maxIdx = -1;
  points.forEach(function(p, i) {
    if (p.value == null) return;
    lastIdx = i;                                                   // most-recent point with data
    if (maxIdx < 0 || p.value > points[maxIdx].value) maxIdx = i;  // season high
  });
  var improved = null;
  if (withVal.length >= 2 && last.value !== first.value) {
    improved = opt.lower_better ? (last.value < first.value) : (last.value > first.value);
  }
  var accent = ((getComputedStyle(document.documentElement).getPropertyValue('--accent') || '').trim()) || '#3b82f6';
  var col = improved === true ? '#22c55e' : (improved === false ? '#ef4444' : accent);

  var linePts = [];
  points.forEach(function(p, i) { if (p.value != null) linePts.push(xAt(i).toFixed(1) + ',' + yAt(p.value).toFixed(1)); });

  var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="pm-st-svg" preserveAspectRatio="xMidYMid meet">';
  if (linePts.length >= 2) {
    var fx = linePts[0].split(',')[0], lx = linePts[linePts.length - 1].split(',')[0];
    var baseY = (padTop + innerH).toFixed(1);
    svg += '<path d="M' + fx + ',' + baseY + ' L' + linePts.join(' L') + ' L' + lx + ',' + baseY + ' Z" fill="' + col + '" opacity="0.10"/>';
    svg += '<polyline fill="none" stroke="' + col + '" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="' + linePts.join(' ') + '"/>';
  }
  points.forEach(function(p, i) {
    var x = xAt(i);
    var anchor = anchorAt(i);
    svg += '<text x="' + x.toFixed(1) + '" y="' + (H - 24) + '" text-anchor="' + anchor + '" class="pm-st-x">' + p.season + '</text>';
    var rankTxt = (p.rank != null) ? (pos + p.rank + (p.count ? '/' + p.count : '')) : '--';
    svg += '<text x="' + x.toFixed(1) + '" y="' + (H - 10) + '" text-anchor="' + anchor + '" class="pm-st-rank">' + rankTxt + '</text>';
    if (p.value == null) return;
    var y = yAt(p.value);
    var isLast = (i === lastIdx);
    var isMax  = (i === maxIdx);
    // Emphasize the most-recent point AND the season high (haloed, larger dot).
    if (isLast || isMax) {
      svg += '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="5.5" fill="' + col + '" opacity="0.20"/>';
      svg += '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="3.8" fill="' + col + '"/>';
    } else {
      svg += '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="3.0" fill="' + col + '"/>';
    }
    // Season high: mark the value with a ▲ in the line color so it reads even
    // when it coincides with the most-recent point.
    var valTxt = pmStFmt(p.value, opt) + (isMax ? ' ▲' : '');
    var valStyle = isMax ? ' style="fill:' + col + ';font-weight:900;"' : '';
    svg += '<text x="' + x.toFixed(1) + '" y="' + (y - 9).toFixed(1) + '" text-anchor="' + anchor + '" class="pm-st-val' + (isLast ? ' pm-st-val-last' : '') + '"' + valStyle + '>' + valTxt + '</text>';
  });
  svg += '</svg>';

  var cap;
  if (withVal.length >= 2) {
    var arrow = improved === true ? '▲' : (improved === false ? '▼' : '▬');
    var word  = improved === true ? 'improving' : (improved === false ? 'declining' : 'flat');
    cap = '<div class="pm-st-caption"><b>' + pmStFmt(first.value, opt) + '</b> → <b>' + pmStFmt(last.value, opt) + '</b> '
        + '<span style="color:' + col + ';font-weight:700;">' + arrow + ' ' + word + '</span>';
    if (first.rank != null && last.rank != null) cap += ' · rank ' + pos + first.rank + ' → ' + pos + last.rank;
    cap += '</div>';
  } else {
    cap = '<div class="pm-st-caption">Only one season of data.</div>';
  }
  if (opt.lower_better) cap += '<div class="pm-st-note">Lower is better -- the line is green when it drops.</div>';
  return cap + svg;
}

// ── Player modal: weekly usage trends ────────────────────────────────────────
var _pmSparkId = 0;
function pmSparkline(series, color, tips) {
  if (!series || series.length < 2) return '<div class="pm-wt-spark"></div>';
  var W = 240, H = 40, padX = 8, padTop = 8, padBot = 8;
  var iw = W - padX * 2, ih = H - padTop - padBot;
  var lo = Math.min.apply(null, series), hi = Math.max.apply(null, series);
  var span = (hi - lo) || Math.abs(hi) || 1, pad = span * 0.18;
  lo -= pad; hi += pad;
  var n = series.length;
  var x = function(i) { return padX + (i / (n - 1)) * iw; };
  var y = function(v) { return padTop + ih - ((v - lo) / ((hi - lo) || 1)) * ih; };
  var id = 'pmspk' + (++_pmSparkId);
  var pts = series.map(function(v, i) { return x(i).toFixed(1) + ',' + y(v).toFixed(1); });
  var baseY = (padTop + ih).toFixed(1);
  var avg = series.reduce(function(s, v) { return s + v; }, 0) / n;
  var s = '<div class="pm-wt-spark"><svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none" style="width:100%;height:auto;display:block;">';
  s += '<defs><linearGradient id="' + id + '" x1="0" x2="0" y1="0" y2="1">'
    + '<stop offset="0" stop-color="' + color + '" stop-opacity="0.24"/>'
    + '<stop offset="1" stop-color="' + color + '" stop-opacity="0.02"/></linearGradient></defs>';
  s += '<path d="M' + pts[0].split(',')[0] + ',' + baseY + ' L' + pts.join(' L') + ' L'
    + pts[pts.length - 1].split(',')[0] + ',' + baseY + ' Z" fill="url(#' + id + ')"/>';
  s += '<line x1="' + padX + '" x2="' + (W - padX) + '" y1="' + y(avg).toFixed(1) + '" y2="' + y(avg).toFixed(1)
    + '" stroke="' + color + '" stroke-width="1" stroke-dasharray="3 3" opacity="0.35"/>';
  s += '<polyline fill="none" stroke="' + color + '" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="' + pts.join(' ') + '"/>';
  // solid dot on every point (emphasize the latest); + invisible hover target
  series.forEach(function(v, i) {
    var last = i === n - 1, cx = x(i).toFixed(1), cy = y(v).toFixed(1);
    if (last) s += '<circle cx="' + cx + '" cy="' + cy + '" r="4.5" fill="' + color + '" opacity="0.20"/>';
    s += '<circle cx="' + cx + '" cy="' + cy + '" r="' + (last ? 3 : 2.2) + '" fill="' + color + '" stroke="var(--card,#fff)" stroke-width="1"/>';
    if (tips && tips[i]) {
      s += '<circle class="wk-dot" cx="' + cx + '" cy="' + cy + '" r="9" fill="transparent" '
        + 'style="pointer-events:all;cursor:pointer" data-tip="' + String(tips[i]).replace(/"/g, '&quot;') + '"/>';
    }
  });
  s += '</svg></div>';
  return s;
}

// ── Compare usage overlay: two series, one shared scale ─────────────────────
// Like pmSparkline but draws BOTH players on a single scale (both series'
// non-null values plus both averages) so the lines are honestly comparable.
// Series are aligned arrays of Number|null: null = bye / DNP / no data for
// that slot, and it breaks the line (no point drawn, never a zero). Each
// series gets a dashed average line in its own color. No area fill.
function pmSparklineDuo(seriesA, seriesB, colorA, colorB, tipsA, tipsB) {
  var a = seriesA || [], b = seriesB || [];
  var n = Math.max(a.length, b.length);
  if (!n) return '<div class="pm-wt-spark"></div>';
  function _avgOf(s) {
    var vs = s.filter(function(v) { return v != null && isFinite(v); });
    return vs.length ? vs.reduce(function(sm, v) { return sm + v; }, 0) / vs.length : null;
  }
  var vals = [];
  a.concat(b).forEach(function(v) { if (v != null && isFinite(v)) vals.push(v); });
  var avgA = _avgOf(a), avgB = _avgOf(b);
  if (avgA != null) vals.push(avgA);
  if (avgB != null) vals.push(avgB);
  if (!vals.length) return '<div class="pm-wt-spark"></div>';
  var W = 240, H = 40, padX = 8, padTop = 8, padBot = 8;
  var iw = W - padX * 2, ih = H - padTop - padBot;
  var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
  var span = (hi - lo) || Math.abs(hi) || 1, pad = span * 0.18;
  lo -= pad; hi += pad;
  var x = function(i) { return n === 1 ? W / 2 : padX + (i / (n - 1)) * iw; };
  var y = function(v) { return padTop + ih - ((v - lo) / ((hi - lo) || 1)) * ih; };
  function _seriesSvg(series, color, avg, tips) {
    var out = '';
    if (avg != null) {
      out += '<line x1="' + padX + '" x2="' + (W - padX) + '" y1="' + y(avg).toFixed(1) + '" y2="' + y(avg).toFixed(1)
        + '" stroke="' + color + '" stroke-width="1" stroke-dasharray="3 3" opacity="0.35"/>';
    }
    // Contiguous non-null runs become separate polylines: a gap (bye / DNP)
    // breaks the line instead of connecting across the missing week.
    var run = [];
    function flush() {
      if (run.length >= 2) {
        out += '<polyline fill="none" stroke="' + color + '" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="' + run.join(' ') + '"/>';
      }
      run = [];
    }
    series.forEach(function(v, i) {
      if (v == null || !isFinite(v)) { flush(); return; }
      run.push(x(i).toFixed(1) + ',' + y(v).toFixed(1));
    });
    flush();
    var lastIdx = -1;
    series.forEach(function(v, i) { if (v != null && isFinite(v)) lastIdx = i; });
    series.forEach(function(v, i) {
      if (v == null || !isFinite(v)) return;
      var last = i === lastIdx, cx = x(i).toFixed(1), cy = y(v).toFixed(1);
      if (last) out += '<circle cx="' + cx + '" cy="' + cy + '" r="4.5" fill="' + color + '" opacity="0.20"/>';
      out += '<circle cx="' + cx + '" cy="' + cy + '" r="' + (last ? 3 : 2.2) + '" fill="' + color + '" stroke="var(--card,#fff)" stroke-width="1"/>';
      if (tips && tips[i]) {
        out += '<circle class="wk-dot" cx="' + cx + '" cy="' + cy + '" r="9" fill="transparent" '
          + 'style="pointer-events:all;cursor:pointer" data-tip="' + String(tips[i]).replace(/"/g, '&quot;') + '"/>';
      }
    });
    return out;
  }
  var s = '<div class="pm-wt-spark cmp-u-spark"><svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none" style="width:100%;height:auto;display:block;">';
  s += _seriesSvg(a, colorA, avgA, tipsA);
  s += _seriesSvg(b, colorB, avgB, tipsB);
  s += '</svg></div>';
  return s;
}

// Weekly datapoint hover tooltip: shows "value + opponent" for the hovered
// point (delegated once, works for every .wk-dot the sparklines render).
(function () {
  if (typeof document === 'undefined') return;
  var tip = null;
  function ensureTip() {
    if (!tip) { tip = document.createElement('div'); tip.className = 'wk-tip'; document.body.appendChild(tip); }
    return tip;
  }
  function place(e) {
    // Clamp horizontally so the centered, nowrap bubble never spills off a
    // viewport edge, and flip below the point when there is no room above
    // (the CSS default transform renders it above via -100% - 10px).
    var w = tip.offsetWidth, h = tip.offsetHeight;
    var left = Math.max(w / 2 + 8, Math.min(e.clientX, window.innerWidth - w / 2 - 8));
    tip.style.left = left + 'px';
    if (e.clientY - h - 18 < 8) {
      tip.style.top = e.clientY + 'px';
      tip.style.transform = 'translate(-50%, 16px)';
    } else {
      tip.style.top = e.clientY + 'px';
      tip.style.transform = '';
    }
  }
  function show(d, e) { ensureTip(); tip.textContent = d.getAttribute('data-tip') || ''; place(e); tip.classList.add('show'); }
  document.addEventListener('pointerover', function (e) {
    if (e.pointerType && e.pointerType !== 'mouse') return;   // touch handled on pointerdown
    var d = e.target && e.target.closest && e.target.closest('.wk-dot');
    if (d) show(d, e);
  });
  document.addEventListener('pointermove', function (e) {
    if (tip && tip.classList.contains('show') && (!e.pointerType || e.pointerType === 'mouse')) place(e);
  });
  document.addEventListener('pointerout', function (e) {
    if (e.pointerType && e.pointerType !== 'mouse') return;   // don't yank the tip on touch-end
    var d = e.target && e.target.closest && e.target.closest('.wk-dot');
    if (d && tip) tip.classList.remove('show');
  });
  // Touch: tap a point to show its data; it stays until you tap elsewhere (a
  // plain pointerout on touch-end would flash it away instantly).
  document.addEventListener('pointerdown', function (e) {
    var d = e.target && e.target.closest && e.target.closest('.wk-dot');
    if (d) { show(d, e); e.preventDefault(); }
    else if (tip) { tip.classList.remove('show'); }
  }, true);
})();

// Shared renderer: sparkline rows for a player's weekly usage series.
function buildWeeklyTrendRows(weeks, position) {
  if (!weeks || weeks.length < 2) {
    return '<div style="padding:10px 0;color:var(--text-muted);font-size:12px;">Not enough weekly data for this season.</div>';
  }
  var pos = (position || '').toUpperCase();
  // Short unit word for the hover tooltip ("78 yds vs NYG"). Rates and % rows
  // carry no unit word (the % suffix / row label already says it).
  function _unitFor(label) {
    if (/%/.test(label) || /\//.test(label)) return '';
    if (/Yds/.test(label)) return 'yds';
    if (/Targets/.test(label)) return 'tgt';
    if (/Touches/.test(label)) return 'tch';
    if (/Carries/.test(label)) return 'car';
    if (/Receptions/.test(label)) return 'rec';
    if (/PPR/.test(label)) return 'pts';
    return '';
  }
  function _wt_row(label, series, color, suffix) {
    if (!series.some(function(v) { return v > 0; })) return '';
    var seasonAvg = series.reduce(function(s, v) { return s + v; }, 0) / series.length;
    var r3 = series.slice(-3);
    var recentAvg = r3.reduce(function(s, v) { return s + v; }, 0) / r3.length;
    var delta = recentAvg - seasonAvg;
    var deltaHtml = '';
    if (delta >= 0.5) deltaHtml = '<span class="pm-wt-delta" style="color:#10b981">&#9650; +' + delta.toFixed(1) + '</span>';
    else if (delta <= -0.5) deltaHtml = '<span class="pm-wt-delta" style="color:#ef4444">&#9660; ' + delta.toFixed(1) + '</span>';
    var lastWk = series[series.length - 1];
    // Per-week hover tooltip: "78 yds vs NYG" (opponent from the API), falling
    // back to "Wk 12 · 78 yds" when the opponent isn't known.
    var unit = _unitFor(label);
    var tips = series.map(function(val, i) {
      var w = weeks[i] || {};
      var num = Math.round(val * 10) / 10;
      var vTxt = (suffix === '%') ? (num + '%') : (num + (unit ? ' ' + unit : ''));
      return w.opponent ? (vTxt + ' vs ' + w.opponent)
                        : ('Wk ' + (w.week != null ? w.week : (i + 1)) + ' · ' + vTxt);
    });
    return '<div class="pm-wt-row">'
      + '<div class="pm-wt-label">' + label + '</div>'
      + pmSparkline(series, color, tips)
      + '<div class="pm-wt-stats">'
      + '<div class="pm-wt-stats-top">'
      + '<span class="pm-wt-last">' + seasonAvg.toFixed(1) + (suffix || '') + '</span>'
      + deltaHtml
      + '</div>'
      + '<span class="pm-wt-avg">LG: ' + lastWk.toFixed(1) + (suffix || '') + '</span>'
      + '</div></div>';
  }
  function rowFor(label, key, color, suffix) {
    return _wt_row(label, weeks.map(function(w) { return Number(w[key] || 0); }), color, suffix);
  }
  function rowForComputed(label, fn, color, suffix) {
    return _wt_row(label, weeks.map(fn), color, suffix);
  }
  var computedRows = '';
  var volumeRows = '';
  var shareRow = '';
  if (pos === 'RB') {
    volumeRows += rowFor('Carries', 'carries', '#f97316');
    volumeRows += rowFor('Rush Yds', 'rush_yards', '#fb923c');
    volumeRows += rowFor('Receptions', 'receptions', '#10b981');
    volumeRows += rowFor('Rec Yds', 'rec_yards', '#34d399');
    computedRows += rowForComputed('Yds/Carry', function(w) {
      var c = Number(w.carries || 0); return c > 0 ? Number(w.rush_yards || 0) / c : 0;
    }, '#f97316');
    computedRows += rowForComputed('Yds/Touch', function(w) {
      var t = Number(w.touches || 0); return t > 0 ? (Number(w.rush_yards || 0) + Number(w.rec_yards || 0)) / t : 0;
    }, '#ec4899');
    computedRows += rowForComputed('Catch %', function(w) {
      var tgt = Number(w.targets || 0); return tgt > 0 ? Number(w.receptions || 0) / tgt * 100 : 0;
    }, '#14b8a6', '%');
    shareRow = rowFor('Carry %', 'carry_share', '#fdba74', '%');
  } else if (pos === 'WR' || pos === 'TE') {
    volumeRows += rowFor('Receptions', 'receptions', '#10b981');
    volumeRows += rowFor('Rec Yds', 'rec_yards', '#34d399');
    volumeRows += rowFor('Rush Yds', 'rush_yards', '#fb923c');
    computedRows += rowForComputed('Yds/Target', function(w) {
      var t = Number(w.targets || 0); return t > 0 ? Number(w.rec_yards || 0) / t : 0;
    }, '#f97316');
    computedRows += rowForComputed('Yds/Rec', function(w) {
      var r = Number(w.receptions || 0); return r > 0 ? Number(w.rec_yards || 0) / r : 0;
    }, '#fb923c');
    computedRows += rowForComputed('Catch %', function(w) {
      var tgt = Number(w.targets || 0); return tgt > 0 ? Number(w.receptions || 0) / tgt * 100 : 0;
    }, '#14b8a6', '%');
    shareRow = rowFor('Tgt Share %', 'target_share', '#fbbf24', '%');
  }
  var rzRow = rowForComputed('RZ Touches', function(w) {
    return Number(w.rz_targets || 0) + Number(w.rz_carries || 0);
  }, '#ef4444');
  return '<div class="pm-wt-grid">'
    + rowFor('Snap %', 'snap_pct', '#3b82f6', '%')
    + rowFor('Targets', 'targets', '#f59e0b')
    + rowFor('Touches', 'touches', '#22c55e')
    + shareRow
    + volumeRows
    + rzRow
    + computedRows
    + rowFor('PPR Pts', 'ppr_pts', '#8b5cf6')
    + '</div>'
    + '<div class="pm-wt-footer">Wks ' + weeks[0].week + '&ndash;' + weeks[weeks.length - 1].week
    + ' &middot; &#9650;&#9660; = 3-wk trend vs avg</div>';
}

// ── Compare usage overlay: weekly metric specs ─────────────────────────────
// Spec shape: [label, fn(weekRow) -> Number|null, suffix]. The per-position
// sets and order mirror buildWeeklyTrendRows (Target % sits right after
// Targets for RB/WR/TE; RB adds Carry %/Carries; computed efficiency rows
// follow the volume rows; PPR Pts last). fn reads the raw weekly row
// regardless of position, so a WR's carries still plot on the Carries row
// when the union includes it.
//
// Missing-data semantics (compare only; buildWeeklyTrendRows is unchanged):
// a null in an aligned series means "no value for that week" and becomes a
// gap, excluded from that metric's avg / delta / LG / edge. Nulls come from
// week alignment (bye / DNP: no API row) AND from fn itself:
//   - Share / percent fields (snap_pct, target_share, carry_share) arrive as
//     null when the feed had no value that week -- e.g. a PLAYED week with
//     snap data missing. Null is missing, not 0.
//   - Computed rates are undefined (null) when their denominator is missing
//     or 0, instead of plotting a fake 0.
//   - RZ Touches is null only when BOTH parts are missing.
// Raw counting stats keep 0-is-0: a present row's 0 is a genuine zero.
function _cmpWeeklySpecsFor(pos) {
  pos = (pos || '').toUpperCase();
  function K(k) { return function(w) { return Number(w[k] || 0); }; }
  function KP(k) {
    return function(w) {
      var v = w[k];
      if (v == null || v === '' || isNaN(Number(v))) return null;
      return Number(v);
    };
  }
  function RATE(numK, denK, scale) {
    return function(w) {
      var d = w[denK];
      if (d == null || d === '' || !(Number(d) > 0)) return null;
      var r = Number(w[numK] || 0) / Number(d) * (scale || 1);
      return isFinite(r) ? r : null;
    };
  }
  var F = {
    snap: ['Snap %', KP('snap_pct'), '%'],
    targets: ['Targets', K('targets'), ''],
    targetPct: ['Target %', KP('target_share'), '%'],
    touches: ['Touches', K('touches'), ''],
    carryPct: ['Carry %', KP('carry_share'), '%'],
    carries: ['Carries', K('carries'), ''],
    rushYds: ['Rush Yds', K('rush_yards'), ''],
    rec: ['Receptions', K('receptions'), ''],
    recYds: ['Rec Yds', K('rec_yards'), ''],
    rz: ['RZ Touches', function(w) {
      var a = w.rz_targets, b = w.rz_carries;
      var aMiss = (a == null || a === ''), bMiss = (b == null || b === '');
      if (aMiss && bMiss) return null;
      return (aMiss ? 0 : Number(a) || 0) + (bMiss ? 0 : Number(b) || 0);
    }, ''],
    ypc: ['Yds/Carry', RATE('rush_yards', 'carries'), ''],
    ypt: ['Yds/Touch', function(w) {
      var t = w.touches;
      if (t == null || t === '' || !(Number(t) > 0)) return null;
      var r = (Number(w.rush_yards || 0) + Number(w.rec_yards || 0)) / Number(t);
      return isFinite(r) ? r : null;
    }, ''],
    yptgt: ['Yds/Target', RATE('rec_yards', 'targets'), ''],
    ypr: ['Yds/Rec', RATE('rec_yards', 'receptions'), ''],
    catchPct: ['Catch %', RATE('receptions', 'targets', 100), '%'],
    ppr: ['PPR Pts', K('ppr_pts'), ''],
  };
  var order = ['snap', 'targets'];
  if (pos === 'RB' || pos === 'WR' || pos === 'TE') order.push('targetPct');
  order.push('touches');
  if (pos === 'RB') order.push('carryPct', 'carries');
  if (pos === 'RB' || pos === 'WR' || pos === 'TE') order.push('rushYds', 'rec', 'recYds');
  order.push('rz');
  if (pos === 'RB') order.push('ypc', 'ypt', 'catchPct');
  if (pos === 'WR' || pos === 'TE') order.push('yptgt', 'ypr', 'catchPct');
  order.push('ppr');
  return order.map(function(k) { return F[k]; });
}

// Union of both players' spec sets, in canonical order.
var _CMP_SPEC_ORDER = ['Snap %', 'Targets', 'Target %', 'Touches', 'Carry %', 'Carries',
  'Rush Yds', 'Receptions', 'Rec Yds', 'RZ Touches', 'Yds/Carry', 'Yds/Touch',
  'Yds/Target', 'Yds/Rec', 'Catch %', 'PPR Pts'];
function _cmpWeeklyMetricSpecs(pos1, pos2) {
  var byLabel = {};
  _cmpWeeklySpecsFor(pos1).concat(_cmpWeeklySpecsFor(pos2)).forEach(function(sp) {
    if (!byLabel[sp[0]]) byLabel[sp[0]] = sp;
  });
  return _CMP_SPEC_ORDER.filter(function(l) { return byLabel[l]; })
    .map(function(l) { return byLabel[l]; });
}

function _cmpShortName(name) {
  var parts = String(name || '').trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return String(name || '');
  // Generational suffixes are not a surname: "Kenneth Walker III" -> "Walker".
  var last = parts[parts.length - 1].replace(/\.$/, '');
  if (parts.length > 1 && /^(jr|sr|ii|iii|iv|v)$/i.test(last)) return parts[parts.length - 2];
  return parts[parts.length - 1];
}

// One player's big-number block: season average (player color) + 3-wk-trend
// delta + "LG:" last-present-week line. Semantics match buildWeeklyTrendRows
// exactly (delta shown at |delta| >= 0.5, same colors). `series` holds only
// the player's VALUED points for the metric; when they have none (avg null)
// the block is a plain dash -- no number, no LG line, never a NaN.
function _cmpValBlock(avg, series, suffix, color, rightSide) {
  if (avg == null || !isFinite(avg) || !series || !series.length) {
    return '<div class="cmp-u-val' + (rightSide ? ' cmp-u-val-r' : '') + '">'
      + '<div class="cmp-u-val-top">'
      + '<span class="cmp-u-num" style="color:' + color + '">&mdash;</span>'
      + '</div></div>';
  }
  var r3 = series.slice(-3);
  var recentAvg = r3.reduce(function(s, v) { return s + v; }, 0) / r3.length;
  var delta = recentAvg - avg;
  var deltaHtml = '';
  if (delta >= 0.5) deltaHtml = '<span class="pm-wt-delta" style="color:#10b981">&#9650; +' + delta.toFixed(1) + '</span>';
  else if (delta <= -0.5) deltaHtml = '<span class="pm-wt-delta" style="color:#ef4444">&#9660; ' + delta.toFixed(1) + '</span>';
  var lg = series[series.length - 1];
  return '<div class="cmp-u-val' + (rightSide ? ' cmp-u-val-r' : '') + '">'
    + '<div class="cmp-u-val-top">'
    + '<span class="cmp-u-num" style="color:' + color + '">' + avg.toFixed(1) + (suffix || '') + '</span>'
    + deltaHtml
    + '</div>'
    + '<span class="cmp-u-lg">LG: ' + lg.toFixed(1) + (suffix || '') + '</span>'
    + '</div>';
}

function _cmpHeadHtml(name1, name2, color1, color2, summaryHtml) {
  return (summaryHtml ? '<div class="cmp-u-summary">' + summaryHtml + '</div>' : '')
    + '<div class="cmp-u-legend">'
    + '<span class="cmp-u-leg"><i style="background:' + color1 + '"></i>' + _pmEsc(name1) + '</span>'
    + '<span class="cmp-u-leg"><i style="background:' + color2 + '"></i>' + _pmEsc(name2) + '</span>'
    + '<span class="cmp-u-note">dashed = season avg</span>'
    + '</div>'
    + '<div class="cmp-u-row cmp-u-head">'
    + '<div class="cmp-u-metric"></div>'
    + '<div class="cmp-u-hname" style="color:' + color1 + '">' + _pmEsc(_cmpShortName(name1)) + '</div>'
    + '<div class="cmp-u-hchart"></div>'
    + '<div class="cmp-u-hname cmp-u-hname-r" style="color:' + color2 + '">' + _pmEsc(_cmpShortName(name2)) + '</div>'
    + '<div class="cmp-u-hedge">EDGE</div>'
    + '</div>';
}

function _cmpEdgeHtml(diff, short1, short2, color1, color2, fmtAbs) {
  // No diff at all (one side has no valued points for the metric) is not a
  // tie: it renders a dash and stays out of the leads count.
  if (diff == null || !isFinite(diff)) return '<div class="cmp-u-edge cmp-u-even">&mdash;</div>';
  if (Math.abs(diff) <= 0.05) return '<div class="cmp-u-edge cmp-u-even">Even</div>';
  var win = diff > 0;
  var txt = (fmtAbs ? fmtAbs(Math.abs(diff)) : Math.abs(diff).toFixed(1));
  return '<div class="cmp-u-edge" style="color:' + (win ? color1 : color2) + '">'
    + _pmEsc(win ? short1 : short2) + ' +' + txt + '</div>';
}

function _cmpSummaryHtml(leadA, leadB, total, name1, name2, color1, color2) {
  if (leadA === leadB) {
    return '<b>Dead even</b><span>across ' + total + ' categories</span>';
  }
  var aWins = leadA > leadB;
  return '<b>Head-to-head</b><span><span style="color:' + (aWins ? color1 : color2) + ';font-weight:700;">'
    + _pmEsc(aWins ? _cmpShortName(name1) : _cmpShortName(name2)) + '</span> leads '
    + (aWins ? leadA : leadB) + ' of ' + total + '</span>';
}

// Head-to-head weekly usage rows: one overlaid duo sparkline per metric.
// Both players align on the sorted union of their week numbers; a week a
// player has no row for (bye / DNP -- the API only returns weeks with usage)
// becomes null and breaks that player's line. A metric can also be null in
// a played week (missing field / undefined rate, per the spec semantics
// above) -- same treatment: a gap, out of that metric's avg/delta/LG/edge.
function buildCompareWeeklyTrendRows(weeks1, weeks2, pos1, pos2, name1, name2, color1, color2) {
  var muted = function(msg) {
    return '<div style="padding:10px 0;color:var(--text-muted);font-size:12px;">' + msg + '</div>';
  };
  if (!weeks1 || !weeks1.length) return muted('Not enough weekly data for ' + _pmEsc(name1) + ' this season.');
  if (!weeks2 || !weeks2.length) return muted('Not enough weekly data for ' + _pmEsc(name2) + ' this season.');
  var byWk1 = {}, byWk2 = {};
  weeks1.forEach(function(w) { byWk1[Number(w.week)] = w; });
  weeks2.forEach(function(w) { byWk2[Number(w.week)] = w; });
  var wkNums = Object.keys(byWk1).concat(Object.keys(byWk2))
    .map(Number).filter(function(v, i, arr) { return arr.indexOf(v) === i; })
    .sort(function(a, b) { return a - b; });
  var short1 = _cmpShortName(name1), short2 = _cmpShortName(name2);
  var rows = '', leadA = 0, leadB = 0, total = 0;
  _cmpWeeklyMetricSpecs(pos1, pos2).forEach(function(sp) {
    var label = sp[0], fn = sp[1], suffix = sp[2] || '';
    function aligned(byWk) {
      return wkNums.map(function(wk) { return byWk[wk] ? fn(byWk[wk]) : null; });
    }
    var sA = aligned(byWk1), sB = aligned(byWk2);
    // Valued points only: fn-nulls (missing field / undefined rate) are gaps
    // for this metric, exactly like a bye week with no row at all.
    var pA = sA.filter(function(v) { return v != null && isFinite(v); });
    var pB = sB.filter(function(v) { return v != null && isFinite(v); });
    if (!pA.length && !pB.length) return;   // no valued points on either side
    var anyPos = pA.some(function(v) { return v > 0; }) || pB.some(function(v) { return v > 0; });
    if (!anyPos) return;   // metric nobody produced in any valued week
    var avgA = pA.length ? pA.reduce(function(s, v) { return s + v; }, 0) / pA.length : null;
    var avgB = pB.length ? pB.reduce(function(s, v) { return s + v; }, 0) / pB.length : null;
    // ONE paired tip per week, hung on BOTH players' dots: hovering either
    // line shows both values for that week. A missing value (bye / DNP week
    // or a null metric) renders as a dash with no opponent.
    var tips = wkNums.map(function(wk, i) {
      function part(v, byWk, short) {
        if (v == null || !isFinite(v)) return short + ' —';
        var w = byWk[wk] || {};
        var num = Math.round(v * 10) / 10;
        var t = short + ' ' + num + suffix;
        if (w.opponent) t += ' vs ' + w.opponent;
        return t;
      }
      return 'Wk ' + wk + ' · ' + part(sA[i], byWk1, short1) + ' · ' + part(sB[i], byWk2, short2);
    });
    // A one-sided metric (one player has no valued points) gets no edge and
    // no vote in the summary strip -- it is not a category either side leads.
    var diff = (avgA != null && avgB != null) ? avgA - avgB : null;
    if (diff != null) {
      if (diff > 0.05) leadA++; else if (diff < -0.05) leadB++;
      total++;
    }
    rows += '<div class="cmp-u-row">'
      + '<div class="cmp-u-metric">' + label + '</div>'
      + _cmpValBlock(avgA, pA, suffix, color1, false)
      + pmSparklineDuo(sA, sB, color1, color2, tips, tips)
      + _cmpValBlock(avgB, pB, suffix, color2, true)
      + _cmpEdgeHtml(diff, short1, short2, color1, color2, null)
      + '</div>';
  });
  if (!rows) return muted('No weekly usage data to compare.');
  return '<div class="cmp-u">'
    + _cmpHeadHtml(name1, name2, color1, color2, _cmpSummaryHtml(leadA, leadB, total, name1, name2, color1, color2))
    + rows
    + '<div class="cmp-u-footer">Wks ' + wkNums[0] + '&ndash;' + wkNums[wkNums.length - 1]
    + ' &middot; &#9650;&#9660; = 3-wk trend vs avg &middot; gaps = bye / DNP</div>'
    + '</div>';
}

// Head-to-head multi-season rows: same .cmp-u grammar as the weekly overlay.
// Options merge by key (opts1 order, then opts2 extras); points align on the
// union of season years. Big number = latest season value; delta =
// first->latest (arrow/color respect lower_better, like buildSeasonTrendRows).
// A metric renders when at least one player has 2+ valued seasons; a player
// with a single season still shows a dot and their latest value.
function buildCompareSeasonTrendRows(opts1, series1, opts2, series2, name1, name2, color1, color2) {
  var byKey = {}, order = [];
  (opts1 || []).forEach(function(o) { if (!byKey[o.key]) { byKey[o.key] = o; order.push(o.key); } });
  (opts2 || []).forEach(function(o) { if (!byKey[o.key]) { byKey[o.key] = o; order.push(o.key); } });
  function valued(pts) { return (pts || []).filter(function(p) { return p.value != null; }); }
  var short1 = _cmpShortName(name1), short2 = _cmpShortName(name2);
  var rows = '', leadA = 0, leadB = 0, total = 0, minYr = null, maxYr = null;
  order.forEach(function(key) {
    var o = byKey[key];
    var v1 = valued((series1 || {})[key]), v2 = valued((series2 || {})[key]);
    if (v1.length < 2 && v2.length < 2) return;   // neither side has a trend
    var yrSet = {};
    v1.concat(v2).forEach(function(p) { yrSet[p.season] = 1; });
    var years = Object.keys(yrSet).map(Number).sort(function(a, b) { return a - b; });
    function aligned(v) {
      return years.map(function(yr) {
        var hit = null;
        v.forEach(function(p) { if (Number(p.season) === yr) hit = p; });
        return hit ? Number(hit.value) : null;
      });
    }
    var sA = aligned(v1), sB = aligned(v2);
    function statsOf(v) {
      if (!v.length) return null;
      var first = v[0], last = v[v.length - 1];
      return { first: first, last: last, n: v.length };
    }
    var stA = statsOf(v1), stB = statsOf(v2);
    years.forEach(function(yr) {
      if (minYr == null || yr < minYr) minYr = yr;
      if (maxYr == null || yr > maxYr) maxYr = yr;
    });
    function valBlock(st, color, rightSide) {
      if (!st) {
        return '<div class="cmp-u-val' + (rightSide ? ' cmp-u-val-r' : '') + '">'
          + '<div class="cmp-u-val-top"><span class="cmp-u-num" style="color:' + color + '">--</span></div></div>';
      }
      var deltaHtml = '';
      if (st.n >= 2 && st.last.value !== st.first.value) {
        var improved = o.lower_better ? st.last.value < st.first.value : st.last.value > st.first.value;
        var dTxt = pmStFmt(Math.abs(st.last.value - st.first.value), o);
        if (improved) deltaHtml = '<span class="pm-wt-delta" style="color:#10b981">&#9650; +' + dTxt + '</span>';
        else deltaHtml = '<span class="pm-wt-delta" style="color:#ef4444">&#9660; -' + dTxt + '</span>';
      }
      return '<div class="cmp-u-val' + (rightSide ? ' cmp-u-val-r' : '') + '">'
        + '<div class="cmp-u-val-top">'
        + '<span class="cmp-u-num" style="color:' + color + '">' + pmStFmt(st.last.value, o) + '</span>'
        + deltaHtml
        + '</div>'
        + '<span class="cmp-u-lg">' + st.first.season + ': ' + pmStFmt(st.first.value, o) + '</span>'
        + '</div>';
    }
    // ONE paired tip per season, hung on BOTH players' dots, so hovering
    // either line shows both values for that year (missing -> dash).
    var tips = years.map(function(yr, i) {
      function part(v, short) {
        return (v == null || !isFinite(v)) ? (short + ' —') : (short + ' ' + pmStFmt(v, o));
      }
      return yr + ' · ' + part(sA[i], short1) + ' · ' + part(sB[i], short2);
    });
    var diff = (stA && stB) ? (stA.last.value - stB.last.value) : null;
    if (diff != null) {
      if (diff > 0.05) leadA++; else if (diff < -0.05) leadB++;
      total++;
    }
    rows += '<div class="cmp-u-row">'
      + '<div class="cmp-u-metric">' + _pmEsc(o.label) + '</div>'
      + valBlock(stA, color1, false)
      + pmSparklineDuo(sA, sB, color1, color2, tips, tips)
      + valBlock(stB, color2, true)
      + _cmpEdgeHtml(diff, short1, short2, color1, color2, function(x) { return pmStFmt(x, o); })
      + '</div>';
  });
  if (!rows) return '<div style="padding:10px 0;color:var(--text-muted);font-size:12px;">Not enough multi-season data.</div>';
  return '<div class="cmp-u">'
    + _cmpHeadHtml(name1, name2, color1, color2, _cmpSummaryHtml(leadA, leadB, total, name1, name2, color1, color2))
    + rows
    + '<div class="cmp-u-footer">' + (minYr != null ? (minYr + '&ndash;' + maxYr + ' &middot; ') : '')
    + '&#9650;&#9660; = first&rarr;latest season</div>'
    + '</div>';
}

// ── Player modal: TRENDING hot/cold section ───────────────────────────────
// Surfaces only metrics with a significant recent trend at the top of the
// Advanced tab. Reuses the weekly series from /api/player-weekly-metrics and
// the pmSparkline renderer. Position-aware; quiet metrics stay as plain bars.
var _PM_TREND_MIN_WEEKS = 4;
var _PM_TREND_PCT = 0.15; // |3-wk avg vs season avg| >= 15% counts as moving

// Per-metric baseline floors, in the metric's own units. A percentage is
// only honest when the baseline it divides by clears the floor: below it,
// a backup-to-starter jump prints as +4405% (0.35/g -> 15.8/g), which is a
// NEW ROLE story, not a heating-up percentage. Unlisted metrics: floor 0
// (any positive baseline qualifies).
var _PM_TREND_FLOORS = {
  ppr_pts: 3.0, touches: 4, carries: 4, targets: 2.5, receptions: 2,
  rush_yards: 15, rec_yards: 15, carry_share: 10, target_share: 8,
  snap_pct: 20, rz_touches: 1, pass_att: 10,
  catch_pct: 10, yds_per_target: 3, yds_per_touch: 2,
};

// Correlated metrics tell one story (a backfield takeover moves touches,
// carry share, rush yards and PPR together). Cap each cluster at 2 of the
// final 4 cards so one event cannot fill the whole section. Unlisted keys
// are their own cluster.
var _PM_TREND_CLUSTERS = {
  touches: 'volume', carries: 'volume', targets: 'volume', receptions: 'volume',
  carry_share: 'share', target_share: 'share', snap_pct: 'share',
  ppr_pts: 'production', rush_yards: 'production', rec_yards: 'production',
  rz_touches: 'redzone',
  yds_per_touch: 'efficiency', yds_per_target: 'efficiency', catch_pct: 'efficiency',
  pass_att: 'passing',
};

// A prior week counts toward a baseline only if the player actually played
// in it (any activity field present on the weekly row).
function _pmWeekActive(w) {
  return Number(w.snap_pct || 0) > 0 || Number(w.touches || 0) > 0
    || Number(w.targets || 0) > 0 || Number(w.pass_att || 0) > 0;
}

function _pmTrendSeries(weeks, key, fn) {
  var s = weeks.map(function(w) {
    return fn ? fn(w) : Number(w[key] || 0);
  });
  return s;
}

function _pmTrendCallout(key, hot, recentAvg, suffix) {
  var r = Math.round(recentAvg * 10) / 10;
  var rs = r + (suffix || '');
  switch (key) {
    case 'targets': return hot ? ('Seeing more looks · ' + rs + '/g last 3') : ('Targets drying up · ' + rs + '/g last 3');
    case 'target_share': return hot ? ('Target hog · ' + rs + ' share last 3') : ('Losing target share · ' + rs + ' last 3');
    case 'touches': return hot ? ('Workhorse role · ' + rs + ' touches/g') : ('Touches fading · ' + rs + '/g last 3');
    case 'snap_pct': return hot ? ('Every-down role · ' + rs + ' snaps') : ('Losing snaps · ' + rs + ' last 3');
    case 'rz_touches': return hot ? 'Red-zone role surging · TDs coming' : 'Fading near the goal line';
    case 'carries': return hot ? ('Ground role growing · ' + rs + '/g') : ('Carries slipping · ' + rs + '/g last 3');
    case 'carry_share': return hot ? ('Backfield takeover · ' + rs + ' share') : ('Losing backfield share');
    case 'receptions': return hot ? ('Piling up catches · ' + rs + '/g') : ('Catches down · ' + rs + '/g last 3');
    case 'rec_yards': return hot ? ('Yardage surging · ' + rs + '/g') : ('Yardage dipping');
    case 'rush_yards': return hot ? ('Rushing yardage surging') : ('Rushing yardage dipping');
    case 'yds_per_target': return hot ? 'Explosive when targeted' : 'Efficiency slipping per target';
    case 'catch_pct': return hot ? 'Completion rate up' : 'Completion rate down';
    case 'ppr_pts': return hot ? ('Scoring surge · ' + rs + ' pts/g') : ('Production dipping · ' + rs + ' pts/g');
    case 'pass_att': return hot ? ('Airing it out · ' + rs + ' att/g') : ('Pass volume down');
    default: return hot ? 'Trending up lately' : 'Trending down lately';
  }
}

// Metric sets per position: [weeklyKey|fn, label, color, suffix, calloutKey]
function _pmTrendMetricSets(pos) {
  var p = (pos || '').toUpperCase();
  var common = [
    ['snap_pct', 'Snap Share', '#3b82f6', '%'],
    ['ppr_pts', 'PPR Pts/G', '#8b5cf6', ''],
  ];
  if (p === 'RB') {
    return [
      ['touches', 'Touches/G', '#22c55e', ''],
      ['carries', 'Carries/G', '#f97316', ''],
      ['carry_share', 'Carry Share', '#fdba74', '%'],
      ['rush_yards', 'Rush Yds/G', '#fb923c', ''],
      ['targets', 'Targets/G', '#f59e0b', ''],
      ['receptions', 'Receptions/G', '#10b981', ''],
      ['rz_touches', 'RZ Touches/G', '#ef4444', '', function(w) { return Number(w.rz_targets || 0) + Number(w.rz_carries || 0); }],
      ['yds_per_touch', 'Yds/Touch', '#ec4899', '', function(w) {
        var t = Number(w.touches || 0);
        return t > 0 ? (Number(w.rush_yards || 0) + Number(w.rec_yards || 0)) / t : 0;
      }],
    ].concat(common);
  }
  if (p === 'WR' || p === 'TE') {
    return [
      ['targets', 'Targets/G', '#f59e0b', ''],
      ['target_share', 'Target Share', '#fbbf24', '%'],
      ['receptions', 'Receptions/G', '#10b981', ''],
      ['rec_yards', 'Rec Yds/G', '#34d399', ''],
      ['touches', 'Touches/G', '#22c55e', ''],
      ['rz_touches', 'RZ Touches/G', '#ef4444', '', function(w) { return Number(w.rz_targets || 0) + Number(w.rz_carries || 0); }],
      ['yds_per_target', 'Yds/Target', '#f97316', '', function(w) {
        var t = Number(w.targets || 0);
        return t > 0 ? Number(w.rec_yards || 0) / t : 0;
      }],
      ['catch_pct', 'Catch %', '#14b8a6', '%', function(w) {
        var t = Number(w.targets || 0);
        return t > 0 ? Number(w.receptions || 0) / t * 100 : 0;
      }],
    ].concat(common);
  }
  if (p === 'QB') {
    return [
      ['pass_att', 'Pass Att/G', '#3b82f6', ''],
      ['ppr_pts', 'PPR Pts/G', '#8b5cf6', ''],
    ];
  }
  return common;
}

function pmComputeTrending(weeks, position) {
  if (!weeks || weeks.length < _PM_TREND_MIN_WEEKS) return [];
  var sets = _pmTrendMetricSets(position);
  var out = [];
  sets.forEach(function(spec) {
    var key = spec[0], label = spec[1], fn = spec[4];
    var series = _pmTrendSeries(weeks, key, (typeof fn === 'function') ? fn : null);
    if (!series.some(function(v) { return v > 0; })) return;
    var n = series.length;
    // Recent = last 3 weeks; baseline = all prior weeks. Comparing against
    // prior weeks (not the season avg, which includes the recent weeks) keeps
    // the signal sharp on small early-season samples.
    var r3 = series.slice(-3);
    var prior = series.slice(0, n - 3);
    if (!prior.length) return;
    var baseline = prior.reduce(function(s, v) { return s + v; }, 0) / prior.length;
    var recentAvg = r3.reduce(function(s, v) { return s + v; }, 0) / r3.length;
    var floor = _PM_TREND_FLOORS[key] || 0;
    var activePriors = weeks.slice(0, n - 3).filter(_pmWeekActive).length;
    var delta = recentAvg - baseline;
    var item = {
      key: key, label: label, color: spec[2], suffix: spec[3] || '',
      series: series, recentAvg: recentAvg, baseline: baseline, delta: delta,
      floor: floor, cluster: _PM_TREND_CLUSTERS[key] || key,
    };
    if (baseline >= floor && baseline > 0 && activePriors >= 2) {
      // Established baseline: the percentage is honest here. It still needs
      // both the relative gate and a real absolute move behind it.
      var pct = delta / baseline;
      if (Math.abs(pct) < _PM_TREND_PCT) return;
      if (Math.abs(delta) < floor * 0.3) return;
      item.kind = pct > 0 ? 'hot' : 'cold';
      item.hot = pct > 0;
      item.pct = pct;
    } else {
      // Near-zero baseline or too few active prior weeks: there is no honest
      // percentage. If the recent level is real on its own, this is an
      // emergence (a new role), shown as an absolute move off "was X".
      // Emergence is up-only; a fall from nothing is not a story.
      if (!(recentAvg >= floor) || !(recentAvg > baseline)) return;
      if (floor <= 0 && !(baseline > 0)) return;
      item.kind = 'newrole';
      item.hot = true;
      item.pct = null;
    }
    item.callout = _pmTrendCallout(key, item.hot, recentAvg, spec[3] || '');
    out.push(item);
  });
  // Rank by the size of the absolute move in floor units, not by raw %:
  // a +40% move on a real baseline outranks +4000% off nothing.
  out.sort(function(a, b) {
    var sa = Math.abs(a.delta) / (a.floor || 1);
    var sb = Math.abs(b.delta) / (b.floor || 1);
    return sb - sa;
  });
  // Cluster cap: at most 2 cards per cluster in the final 4.
  var picked = [];
  var perCluster = {};
  out.forEach(function(t) {
    if (picked.length >= 4) return;
    var c = perCluster[t.cluster] || 0;
    if (c >= 2) return;
    perCluster[t.cluster] = c + 1;
    picked.push(t);
  });
  return picked;
}

// ── Option A view: one verdict card, not one card per mover ───────────────
// The movers are one story told as a chain (efficiency or role moves first,
// production follows), so the section renders a single card: a verdict, the
// production hero, the remaining movers grouped as evidence, and a role
// anchor line for the role metrics that did NOT move. Rates (Yds/Target,
// Yds/Touch) are per play, never per game: their values, deltas and baselines
// carry no /g unit anywhere.
function _pmTrendIsRate(key) {
  return key === 'yds_per_target' || key === 'yds_per_touch';
}

function _pmTrendFmtVal(t, v) {
  var n = Math.round(v * 10) / 10;
  return t.suffix === '%' ? (n + '%') : ('' + n);
}

function _pmTrendFmtDelta(t) {
  var sign = t.delta >= 0 ? '+' : '-';
  if (t.suffix === '%') return sign + Math.abs(Math.round(t.delta)) + ' pts';
  if (_pmTrendIsRate(t.key)) return sign + (Math.round(Math.abs(t.delta) * 10) / 10);
  return sign + (Math.round(Math.abs(t.delta) * 10) / 10) + ' /g';
}

function _pmTrendFmtDeltaFull(t) {
  var txt = _pmTrendFmtDelta(t);
  if (t.kind !== 'newrole' && t.pct != null) {
    txt += ' · ' + (t.pct >= 0 ? '+' : '') + Math.round(t.pct * 100) + '%';
  }
  return txt;
}

function _pmTrendFmtBase(t) {
  var txt = 'was ' + _pmTrendFmtVal(t, t.baseline);
  if (t.suffix !== '%' && !_pmTrendIsRate(t.key)) txt += ' /g';
  return txt;
}

var _PM_TREND_GROUP_ORDER = ['efficiency', 'volume', 'share', 'redzone', 'passing', 'production'];
var _PM_TREND_GROUP_LABELS = {
  efficiency: 'EFFICIENCY', volume: 'VOLUME', share: 'ROLE / SHARE',
  redzone: 'RED ZONE', passing: 'PASSING', production: 'PRODUCTION',
};
var _PM_TREND_ROLE_KEYS = {
  RB: ['touches', 'carry_share', 'snap_pct'],
  WR: ['targets', 'target_share', 'snap_pct'],
  TE: ['targets', 'target_share', 'snap_pct'],
  QB: ['pass_att', 'snap_pct'],
};

// Role metrics that did not qualify as movers, as last-3 vs prior context.
// Flat role next to falling efficiency is a different read from role loss,
// so a non-move is shown, not hidden.
function pmComputeRoleAnchor(weeks, position, moverKeys) {
  if (!weeks || weeks.length < _PM_TREND_MIN_WEEKS) return [];
  var p = (position || '').toUpperCase();
  var keys = _PM_TREND_ROLE_KEYS[p] || ['snap_pct'];
  var specs = {};
  _pmTrendMetricSets(position).forEach(function(s) { specs[s[0]] = s; });
  var out = [];
  keys.forEach(function(key) {
    if (moverKeys && moverKeys[key]) return;
    var spec = specs[key];
    if (!spec) return;
    var series = _pmTrendSeries(weeks, key, (typeof spec[4] === 'function') ? spec[4] : null);
    var n = series.length;
    var prior = series.slice(0, n - 3);
    if (!prior.length) return;
    if (weeks.slice(0, n - 3).filter(_pmWeekActive).length < 2) return;
    var baseline = prior.reduce(function(s, v) { return s + v; }, 0) / prior.length;
    var r3 = series.slice(-3);
    var recentAvg = r3.reduce(function(s, v) { return s + v; }, 0) / r3.length;
    out.push({
      key: key, label: spec[1], suffix: spec[3] || '',
      recentAvg: recentAvg, baseline: baseline, delta: recentAvg - baseline,
      pct: baseline > 0 ? (recentAvg - baseline) / baseline : null,
    });
  });
  return out;
}

function pmBuildTrendingView(trending, weeks, position) {
  if (!trending || !trending.length) return null;
  var hero = null;
  ['ppr_pts', 'rec_yards', 'rush_yards'].forEach(function(k) {
    if (hero) return;
    trending.forEach(function(t) { if (!hero && t.key === k) hero = t; });
  });
  if (!hero) hero = trending[0];
  var rest = trending.filter(function(t) { return t !== hero; });
  var byCluster = {};
  rest.forEach(function(t) {
    var c = t.cluster || t.key;
    if (!byCluster[c]) byCluster[c] = [];
    byCluster[c].push(t);
  });
  var has = function(c) {
    return trending.some(function(t) { return t.cluster === c; });
  };
  var sameDir = function(c) {
    return trending.some(function(t) { return t.cluster === c && t.hot === hero.hot; });
  };
  var groups = [];
  _PM_TREND_GROUP_ORDER.forEach(function(c) {
    if (!byCluster[c]) return;
    var label = _PM_TREND_GROUP_LABELS[c] || c.toUpperCase();
    if (c === 'efficiency' && has('production') && sameDir('efficiency')) label += ' · THE CAUSE';
    if (c === 'production' && (has('efficiency') || has('volume') || has('share'))) label += ' · THE EFFECT';
    groups.push({ cluster: c, label: label, items: byCluster[c] });
  });
  Object.keys(byCluster).forEach(function(c) {
    if (_PM_TREND_GROUP_ORDER.indexOf(c) >= 0) return;
    groups.push({ cluster: c, label: _PM_TREND_GROUP_LABELS[c] || c.toUpperCase(), items: byCluster[c] });
  });
  var title, sub;
  if (hero.kind === 'newrole') {
    title = 'New role emerging';
    sub = hero.callout;
  } else {
    var dirWord = hero.hot ? 'Heating up' : 'Cooling off';
    var outcome = hero.hot ? 'surge' : 'dip';
    var driver;
    if (sameDir('efficiency')) driver = 'efficiency-led ' + outcome;
    else if (sameDir('volume') || sameDir('share')) driver = 'role-led ' + outcome;
    else driver = 'production ' + outcome;
    title = dirWord + ': ' + driver;
    if (sameDir('efficiency') && has('production')) {
      sub = hero.hot ? 'Efficiency is up first. Production followed.' : 'Efficiency fell first. Production followed.';
    } else if ((sameDir('volume') || sameDir('share')) && has('production')) {
      sub = hero.hot ? 'Role is up first. Production followed.' : 'Role fell first. Production followed.';
    } else {
      sub = hero.callout;
    }
  }
  var moverKeys = {};
  trending.forEach(function(t) { moverKeys[t.key] = true; });
  return {
    hero: hero, groups: groups, title: title, sub: sub,
    kind: hero.kind || (hero.hot ? 'hot' : 'cold'), hot: hero.hot,
    roleAnchor: pmComputeRoleAnchor(weeks, position, moverKeys),
  };
}

// Fire-and-forget kick for the TRENDING section. Only single-season views get
// one (weekly series are per-season); career/multi-season leave the placeholder
// empty.
function _pmKickTrending(playerId, metricsData, activeSeason, isCareer, isMultiSeason) {
  if (isCareer || isMultiSeason || !activeSeason) return;
  try {
    pmRenderTrendingSection(playerId, activeSeason, metricsData && metricsData.position);
  } catch (e) { /* trending is best-effort; never break the tab */ }
}

function pmRenderTrendingSection(playerId, season, position) {
  var host = document.getElementById('pmTrendingSection');
  if (!host) return;
  var wrap = document.getElementById('pmWeeklyTrendsWrap');
  var seasonParam = season ? ('?season=' + encodeURIComponent(season)) : '';
  var useCached = wrap && wrap._weeklyData && wrap._weeklyData.length >= _PM_TREND_MIN_WEEKS
    && String(wrap.dataset.season || '') === String(season || '');
  var p = useCached
    ? Promise.resolve({ weeks: wrap._weeklyData })
    : _pmFetch('/api/player-weekly-metrics/' + encodeURIComponent(playerId) + seasonParam, 15000)
        .then(function(r) { return r.json(); })
        .catch(function() { return { weeks: [] }; });
  p.then(function(d) {
    // Share the series with the collapsed Trends panel so opening it later
    // does not refetch.
    if (wrap && d && d.weeks && d.weeks.length) {
      wrap._weeklyData = d.weeks;
      wrap._weeklyDataSeason = String(season || '');
      wrap.dataset.season = String(season || '');
    }
    var trending = pmComputeTrending((d && d.weeks) || [], position);
    if (!trending.length) { host.innerHTML = ''; return; }
    var view = pmBuildTrendingView(trending, (d && d.weeks) || [], position);
    if (!view) { host.innerHTML = ''; return; }
    var weeksArr = (d && d.weeks) || [];
    var tipsFor = function(t) {
      return t.series.map(function(val, i) {
        var w = weeksArr[i] || {};
        var vTxt = _pmTrendFmtVal(t, val);
        return w.opponent ? (vTxt + ' vs ' + w.opponent)
                          : ('Wk ' + (w.week != null ? w.week : (i + 1)) + ' · ' + vTxt);
      });
    };
    var sparkFor = function(t) {
      var c = t.kind === 'newrole' ? '#2563eb' : (t.hot ? '#16a34a' : '#dc2626');
      return pmSparkline(t.series, c, tipsFor(t));
    };
    var cls = view.kind;
    var badge = cls === 'newrole' ? '&#9650; NEW ROLE'
      : (view.hot ? '&#9650; HEATING UP' : '&#9660; COOLING OFF');
    var hero = view.hero;
    // Collapsed by default: one summary line (dot, badge, verdict title)
    // carries the signal, and the detail (sub, hero, groups, role check)
    // sits behind the toggle so the metrics below start right away.
    var html = '<div class="pm-trending ' + cls + '">'
      + '<button type="button" class="pm-trending-toggle" aria-expanded="false" onclick="pmToggleTrending(this)">'
      + '<span class="pm-trending-dot"></span><span class="pm-trending-name">TRENDING</span>'
      + '<span class="pm-trend-badge ' + cls + '">' + badge + '</span>'
      + '<span class="pm-trending-title">' + view.title + '</span>'
      + '<span class="pm-trending-window">Last 3 vs prior</span>'
      + '<span class="pm-trending-chev" aria-hidden="true">&#9662;</span></button>'
      + '<div class="pm-trending-body" hidden>'
      + '<div class="pm-trend-verdict-sub">' + view.sub + '</div>'
      + '<div class="pm-trend-hero">'
      + '<div class="pm-trend-hero-main"><div class="pm-trend-metric">' + hero.label + '</div>'
      + '<div class="pm-trend-spark">' + sparkFor(hero) + '</div></div>'
      + '<div class="pm-trend-right"><div class="pm-trend-val">' + _pmTrendFmtVal(hero, hero.recentAvg) + '</div>'
      + '<div class="pm-trend-delta ' + cls + '">' + _pmTrendFmtDeltaFull(hero) + '</div>'
      + '<div class="pm-trend-base">' + _pmTrendFmtBase(hero) + '</div></div></div>';
    view.groups.forEach(function(g) {
      html += '<div class="pm-trend-group"><div class="pm-trend-group-head">' + g.label + '</div>';
      g.items.forEach(function(t) {
        var tCls = t.kind || (t.hot ? 'hot' : 'cold');
        html += '<div class="pm-trend-row ' + tCls + '">'
          + '<div class="pm-trend-spark">' + sparkFor(t) + '</div>'
          + '<div class="pm-trend-info"><div class="pm-trend-metric">' + t.label + '</div>'
          + '<div class="pm-trend-call">' + t.callout + '</div></div>'
          + '<div class="pm-trend-right"><div class="pm-trend-val">' + _pmTrendFmtVal(t, t.recentAvg) + '</div>'
          + '<div class="pm-trend-delta ' + tCls + '">' + _pmTrendFmtDeltaFull(t) + '</div>'
          + '<div class="pm-trend-base">' + _pmTrendFmtBase(t) + '</div></div>'
          + '</div>';
      });
      html += '</div>';
    });
    if (view.roleAnchor && view.roleAnchor.length) {
      var anchorTxt = view.roleAnchor.map(function(a) {
        return a.label + ' ' + _pmTrendFmtVal(a, a.recentAvg) + ' vs ' + _pmTrendFmtVal(a, a.baseline) + ' prior';
      }).join(' &middot; ');
      html += '<div class="pm-trend-role"><span class="pm-trend-role-lab">Role check</span> ' + anchorTxt + '</div>';
    }
    html += '</div></div>';
    // Only render if the host is still in the DOM (modal may have closed).
    if (document.getElementById('pmTrendingSection') === host) host.innerHTML = html;
  });
}

// Expand/collapse the TRENDING detail body from its summary header.
function pmToggleTrending(btn) {
  var card = btn && btn.closest ? btn.closest('.pm-trending') : null;
  var body = card ? card.querySelector('.pm-trending-body') : null;
  if (!body) return;
  var open = body.hidden;
  body.hidden = !open;
  btn.setAttribute('aria-expanded', open ? 'true' : 'false');
  card.classList.toggle('pm-trending-open', open);
}

// Collapse/expand a section in the player compare view.
// ── Advanced Metrics: tap-to-show definition tooltip (mobile-friendly) ──────
function _advGetTip() {
  let tip = document.getElementById('adv-metric-def-tip');
  if (!tip) {
    tip = document.createElement('div');
    tip.id = 'adv-metric-def-tip';
    tip.className = 'adv-def-tip';
    document.body.appendChild(tip);
    // Bubble phase so inline onclick handlers can call e.stopPropagation()
    // to prevent the metric-label click from immediately dismissing the tip.
    document.addEventListener('click', function(e) {
      if (!tip.contains(e.target)) tip.style.display = 'none';
    });
  }
  return tip;
}

function _advPositionTip(tip, anchorEl, mouseX, mouseY) {
  const tw = Math.min(240, window.innerWidth - 16);
  tip.style.maxWidth = tw + 'px';
  const tipH = tip.offsetHeight || 70;
  let left, top;
  if (mouseX != null && mouseY != null) {
    // Position near mouse cursor rather than element center (avoids wide-element offset).
    left = mouseX - tw / 2;
    left = Math.max(8, Math.min(left, window.innerWidth - tw - 8));
    top = mouseY + 16;
    if (top + tipH > window.innerHeight - 8) top = mouseY - tipH - 10;
    top = Math.max(8, top);
  } else {
    const rect = anchorEl.getBoundingClientRect();
    left = rect.left + rect.width / 2 - tw / 2;
    left = Math.max(8, Math.min(left, window.innerWidth - tw - 8));
    top = rect.bottom + 6;
    if (top + tipH > window.innerHeight - 8) top = rect.top - tipH - 6;
    top = Math.max(8, top);
  }
  tip.style.left = left + 'px';
  tip.style.top = top + 'px';
}

function advEnterMetricDef(e) {
  if (window.matchMedia('(pointer: coarse)').matches) return;
  const el = e.currentTarget;
  const def = el.dataset.def;
  if (!def) return;
  const tip = _advGetTip();
  clearTimeout(tip._hoverTid);
  tip.textContent = def;
  tip.dataset.src = def;
  tip.style.display = 'block';
  // Focus/keyboard events report clientX/Y as 0 -- pin to the element instead.
  const fromPointer = e.type === 'mouseenter' || e.type === 'mousemove' || e.type === 'pointerover';
  _advPositionTip(tip, el, fromPointer ? e.clientX : null, fromPointer ? e.clientY : null);
}

function advLeaveMetricDef(e) {
  if (window.matchMedia('(pointer: coarse)').matches) return;
  const tip = _advGetTip();
  tip._hoverTid = setTimeout(function() { tip.style.display = 'none'; }, 120);
}

function advShowMetricDef(e) {
  e.stopPropagation();
  if (!window.matchMedia('(pointer: coarse)').matches) return; // desktop uses hover
  const el = e.currentTarget;
  const def = el.dataset.def;
  if (!def) return;
  const tip = _advGetTip();
  // Toggle off if same metric tapped again
  if (tip.style.display !== 'none' && tip.dataset.src === el.dataset.def) {
    tip.style.display = 'none';
    return;
  }
  tip.textContent = def;
  tip.dataset.src = def;
  tip.style.display = 'block';
  _advPositionTip(tip, el, e.clientX, e.clientY);
}

function advShowInfoTip(e) {
  e.stopPropagation();
  const tip = _advGetTip();
  if (tip.style.display !== 'none' && tip.dataset.src === '__info__') {
    tip.style.display = 'none';
    return;
  }
  tip.textContent = 'Tap any metric name to see its definition.';
  tip.dataset.src = '__info__';
  tip.style.display = 'block';
  _advPositionTip(tip, e.currentTarget);
}



function pmWtRender(wrap, position) {
  var allWeeks = wrap._weeklyData || [];
  var wkStart = wrap.dataset.wkStart ? parseInt(wrap.dataset.wkStart) : null;
  var wkEnd   = wrap.dataset.wkEnd   ? parseInt(wrap.dataset.wkEnd)   : null;
  // Non-contiguous week set from the chip selector: filter by membership
  // in the exact set, never by its min/max span.
  var wkWeeks = (wrap.dataset.wkWeeks || '').split(',')
    .map(function(x) { return parseInt(x, 10); })
    .filter(function(x) { return !isNaN(x); });
  var setActive = wkWeeks.length > 0;
  var rangeActive = setActive || (wkStart != null && wkEnd != null);

  var weeks;
  if (setActive) {
    weeks = allWeeks.filter(function(w) {
      return wkWeeks.indexOf(Number(w.week)) >= 0;
    });
  } else if (rangeActive) {
    weeks = allWeeks.filter(function(w) {
      var wk = Number(w.week); return wk >= wkStart && wk <= wkEnd;
    });
  } else {
    var activeTab = document.querySelector('.pm-wt-tab.pm-wt-tab-active');
    var nStr = activeTab ? activeTab.dataset.n : '8';
    var n = (nStr === '' || nStr === undefined) ? 0 : (parseInt(nStr) || 8);
    weeks = n > 0 ? allWeeks.slice(-n) : allWeeks;
  }

  // Hide tab bar when a specific range is selected; show it for full-season mode.
  var body = document.getElementById('pmWeeklyTrendsBody');
  if (body) {
    var filterBar = body.querySelector('.pm-wt-filter-bar');
    if (filterBar) filterBar.style.display = rangeActive ? 'none' : '';
  }

  var el = document.getElementById('pmWtContent');
  if (el) el.innerHTML = buildWeeklyTrendRows(weeks, position);
}

function pmToggleWeeklyTrends(playerId) {
  var wrap = document.getElementById('pmWeeklyTrendsWrap');
  var body = document.getElementById('pmWeeklyTrendsBody');
  var btn  = document.getElementById('pmWeeklyTrendsBtn');
  if (!wrap || !body || !btn) return;

  var open = body.style.display !== 'none';
  if (open) {
    body.style.display = 'none';
    btn.innerHTML = 'Trends &#9662;';
    return;
  }
  body.style.display = '';
  btn.innerHTML = 'Trends &#9652;';
  if (wrap.dataset.loaded) return;
  wrap.dataset.loaded = '1';

  body.innerHTML = '<div style="padding:10px 0;color:var(--text-muted);font-size:12px;">Loading trends…</div>';
  var seasonParam = wrap.dataset.season ? ('?season=' + wrap.dataset.season) : '';
  var wrapPosition = wrap.dataset.position || '';
  // Reuse the weekly series prefetched for the TRENDING section when it is for
  // the same season (avoids a second fetch on open).
  var _cachedWeeks = (wrap._weeklyData && wrap._weeklyData.length
    && String(wrap._weeklyDataSeason || '') === String(wrap.dataset.season || ''))
    ? wrap._weeklyData : null;
  var _weeksPromise = _cachedWeeks
    ? Promise.resolve({ weeks: _cachedWeeks })
    : _pmFetch('/api/player-weekly-metrics/' + encodeURIComponent(playerId) + seasonParam, 15000)
        .then(function(r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); });
  _weeksPromise
    .then(function(d) {
      wrap._weeklyData = d.weeks || [];
      wrap._weeklyDataSeason = String(wrap.dataset.season || '');
      // Weekly ↔ Season mode toggle. Season is only offered when the player has
      // 2+ seasons of data (set by loadAdvancedMetrics on the wrap).
      var hasSeason = wrap.dataset.multiseason === '1';
      var modeBar = hasSeason
        ? '<div class="pm-trends-mode br-chip-pop">'
          + '<button type="button" class="pm-trends-mode-btn is-active" data-mode="weekly">Weekly</button>'
          + '<button type="button" class="pm-trends-mode-btn" data-mode="season">Season</button>'
          + '</div>'
        : '';
      body.innerHTML = modeBar
        + '<div id="pmWtWeekly">'
        + '<div class="pm-wt-filter-bar">'
        + '<div class="otc-day-filters pm-wt-tabs br-chip-pop">'
        + '<button class="otc-day-filter pm-wt-tab" data-n="">All</button>'
        + '<button class="otc-day-filter pm-wt-tab" data-n="4">L4</button>'
        + '<button class="otc-day-filter pm-wt-tab pm-wt-tab-active" data-n="8">L8</button>'
        + '<button class="otc-day-filter pm-wt-tab" data-n="12">L12</button>'
        + '</div>'
        + '</div>'
        + '<div id="pmWtContent"></div>'
        + '</div>'
        + '<div id="pmWtSeason" style="display:none;"></div>';
      var tabs = body.querySelectorAll('.pm-wt-tab');
      tabs.forEach(function(tab) {
        tab.addEventListener('click', function() {
          tabs.forEach(function(t) { t.classList.remove('pm-wt-tab-active'); });
          tab.classList.add('pm-wt-tab-active');
          pmWtRender(wrap, wrapPosition);
        });
      });
      body.querySelectorAll('.pm-trends-mode-btn').forEach(function(mb) {
        mb.addEventListener('click', function() {
          body.querySelectorAll('.pm-trends-mode-btn').forEach(function(b) { b.classList.remove('is-active'); });
          mb.classList.add('is-active');
          pmTrendsSetMode(playerId, mb.dataset.mode);
        });
      });
      pmWtRender(wrap, wrapPosition);
    })
    .catch(function() {
      // Clear the loaded guard before showing the error: it was set before
      // the fetch, so leaving it meant closing/reopening the Trends panel
      // returned early forever and the error card could never recover.
      // The retry re-runs the whole toggle load (close, then reopen).
      wrap.dataset.loaded = '';
      window.brErrorState(body, 'Could not load trends.', function() {
        body.style.display = 'none';
        pmToggleWeeklyTrends(playerId);
      }, { compact: true });
    });
}

const _ADV_METRIC_DESCS = {
  // keyed by metric key -- used by renderCompareMetricRows
  vorp: "Value Over Replacement Points: season PPR points minus a replacement-level starter at the same position (league-size aware, FLEX included). This is a season total, so missed games (injury, bench) can make VORP negative even when per-game production was starter-level.",
  war: "Wins Above Replacement: season VORP divided by points-per-win (≈ the league's weekly scoring spread). Translates points above replacement into the wins they were worth; elite players are typically 4-6+.",
  role_score: "Overall opportunity score (0-100) blending snap share, touches, and red-zone usage relative to the player's position.",
  expected_tds: "Expected touchdowns from the player's own opportunities: receiving TD equity on targets plus rushing TD equity on carries plus receiving TD equity on throws for passers (nflverse play-by-play). A season total.",
  xtd_per_game: "Expected touchdowns per game: the TD slice of the expected points model, from targets, carries, and throws (nflverse play-by-play).",
  td_over_expected: "Actual touchdowns (rushing + receiving + passing) minus expected touchdowns. Positive = outscored the TD expectation (regression risk); negative = TDs left on the board.",
  rec_first_down_rate: "Percent of targets that result in a first down (nflverse play-by-play). How often a target moves the chains, not just catches.",
  rush_first_down_rate: "Percent of carries that earn a first down (nflverse play-by-play). Chain-moving rate on the ground.",
  first_downs_per_game: "First downs per game from the player's own plays: as passer plus as rusher plus as receiver, each play counted once (nflverse play-by-play).",
  qb_rating_when_targeted: "Standard NFL passer rating (0 to 158.3) on throws targeting this player: targets as attempts, with completions, receiving yards, receiving TDs, and interceptions on those throws, totals first (nflverse play-by-play). One decimal.",
  pressure_rate_faced: "Percent of dropbacks (attempts plus sacks taken) on which the QB was pressured: PFR times_pressured divided by attempts plus times_sacked (PFR charting via nflverse). Lower is better.",
  goal_line_opp_share: "Share of the team's goal-line opportunities (carries plus targets snapped inside the opponent 5) that went to this player (nflverse play-by-play).",
  end_zone_target_rate: "Percent of targets thrown into the end zone: air yards at least the yards to the goal line on the target (nflverse play-by-play).",
  deep_target_rate: "Percent of targets thrown 20+ air yards downfield (nflverse play-by-play).",
  stuffed_rate: "Percent of carries stopped at or behind the line of scrimmage, yards gained <= 0 (nflverse play-by-play). Lower is better.",
  third_down_conv_rate: "Percent of third-down dropbacks that end in a first down, from the play's first-down flag or third_down_converted (nflverse play-by-play).",
  turnover_worthy_rate: "Percent of dropbacks charted as turnover-worthy throws (is_interception_worthy) by FTN charting via nflverse, whether or not they were actually intercepted. Lower is better.",
  contested_target_rate: "Percent of charted targets that were contested (tightly covered, is_contested_ball) per FTN charting via nflverse. Different from Contested Catch %: this is how often coverage was tight.",
  screen_target_rate: "Percent of charted targets that were screen passes (is_screen_pass) per FTN charting via nflverse.",
  first_read_tgt_pct: "Percent of charted targets where the receiver was the quarterback's first read (read_thrown) per FTN charting via nflverse, not PFF. Higher is better: the passing game is designed to go to him first.",
  designed_tgt_pct: "Percent of charted targets on designed plays with no quarterback progression, like screens and RPOs (read_thrown) per FTN charting via nflverse, not PFF. A usage type, not a quality grade: high means the offense schemes him the ball.",
  first_read_pct: "Percent of targeted throws that went to the quarterback's first read (read_thrown) per FTN charting via nflverse, not PFF. Designed throws like screens and RPOs count as first reads: the designed target is the first look by construction.",
  first_read_share: "Percent of his team's first-read plus designed targeted throws that went to this receiver (read_thrown) per FTN charting via nflverse, not PFF. Designed throws count as first-read throws. Higher is better: the offense's first-look passing runs through him.",
  rec_broken_tackles_per_reception: "Broken tackles per reception on receiving plays only, per Pro Football Reference charting: receiving broken tackles divided by receptions. Different from the combined rush plus rec broken tackle rates.",
  td_share: "Share of the team's offensive touchdowns scored by this player: rushing plus receiving TDs divided by the team's offensive TD total. Every offensive TD is one player's rush or receiving TD, so nothing double counts.",
  yards_per_team_pass_att: "Receiving yards per pass attempt by the player's team in games he played. Combines target share, efficiency, and team passing volume in one production rate; the closest available stand-in for yards per route run, which needs route data the feed does not carry.",
  weighted_target_share: "Target share weighted by team passing volume: targets per game as a percent of the league-average team pass attempts per game in games he played. The same target share counts for less on a team that rarely throws, so opportunity is comparable across offenses.",
  snap_share: "Percent of the team's offensive snaps the player was on the field for.",
  opportunity_share: "Share of the team's targets plus carries that went to this player.",
  rz_opp_share: "Share of the team's red-zone opportunities (carries + targets inside the 20) that went to this player; the goal-line role in one number.",
  yards_per_touch: "Yards gained per combined carry and reception.",
  yards_per_attempt: "Passing yards per attempt; core passing efficiency stat.",
  completion_pct: "Percent of pass attempts completed.",
  adjusted_completion_rate: "Completion percent adjusted for drops, throwaways, spikes, and batted passes.",
  out_of_pocket_rate: "Percent of dropbacks where the quarterback left the pocket, per FTN charting via nflverse, not PFF.",
  td_rate: "Percent of pass attempts that result in a touchdown.",
  int_rate: "Percent of pass attempts intercepted. Lower is better.",
  nfl_passer_rating: "Standard NFL passer rating (0-158.3).",
  pass_tds_per_game: "Passing touchdowns per game.",
  yards_per_carry: "Rushing yards gained per carry.",
  rush_td_rate: "Percent of carries that result in a touchdown.",
  breakaway_percentage: "Percent of rushing yards that came on runs of 15+ yards; explosiveness.",
  explosive_run_rate: "Percent of carries gaining 10+ yards; big-play rate on the ground (nflverse).",
  avoided_tackles_per_carry: "Broken tackles per carry on rush attempts (PFR charting via nflverse).",
  target_share: "Percent of the team's total targets directed at this player.",
  air_yards_per_game: "Receiving air yards per game; a measure of downfield target volume.",
  air_yards_share: "Share of the team's total passing air yards directed at this player; combines target share with depth of target.",
  yards_per_target: "Receiving yards earned per time targeted; measures efficiency on volume.",
  yards_per_reception: "Average yards gained per catch; higher means a more downfield/explosive role.",
  catch_rate: "Percent of targets caught.",
  target_quality_score: "Composite of how valuable a player's targets are (depth, location, situation).",
  avg_depth_of_target: "Average depth of target: how far downfield (in yards) the player is thrown to.",
  contested_catch_rate: "Percent of contested (tightly covered) targets the player came down with.",
  yards_after_catch_per_reception: "Average yards gained after the catch per reception.",
  yards_after_catch: "Total yards gained after the catch in the season.",
  drop_rate: "Percent of catchable targets dropped. Lower is better.",
  uncatchable_tgt_rate: "Percent of targets charted as uncatchable by FTN charting (off-target throws the receiver had no realistic chance to catch), via the nflverse FTN release, not PFF. Lower is better: a high rate means poor QB throw quality, not poor receiving.",
  ngs_avg_separation: "Average yards of separation from the nearest defender at the moment of catch/incompletion (NFL Next Gen Stats).",
  ngs_avg_cushion: "Average yards of cushion the defender gives at the snap (NFL Next Gen Stats).",
  ngs_avg_sep_score: "0-100 score: percentile of average separation among qualified players at the same position (NFL Next Gen Stats). 50 is the middle of the pack.",
  rushing_efficiency_score: "0-100 composite of rushing efficiency among qualified RBs (100 is average): rushing success rate, explosive run rate, rushing EPA per attempt, first-down rate and stuffed rate (nflverse). Requires 100 carries.",
  rb_creation_score: "0-100 composite of what a runner creates himself among qualified RBs (100 is average): rushing yards over expected per attempt (NFL Next Gen Stats), yards after contact and broken tackles per carry (Pro Football Reference), and breakaway rate. Requires 100 carries. Season only.",
  rb_blocking_context: "0-100 score for the rushing context a back was given, not his own skill (100 is average): yards before contact per carry (Pro Football Reference), stacked-box rate and time to the line of scrimmage (NFL Next Gen Stats), and his team's rushing EPA per attempt. Requires 100 carries.",
  passing_efficiency_score: "0-100 composite of passing efficiency among qualified QBs (100 is average): completion percentage over expected, bad-throw rate (Pro Football Reference), explosive pass rate, sack rate and third-down conversion rate. Requires 200 attempts. Season only.",
  receiving_efficiency_score: "0-100 composite of receiving efficiency among qualified players at the same position (100 is average): EPA per target, YAC above expectation and average separation (NFL Next Gen Stats), broken tackles and yards after catch per reception (Pro Football Reference), receiving success rate and explosive reception rate. Requires 50 targets for WRs and 65 for TEs.",
  explosive_rec_rate: "Percent of targets that gained 16+ yards (nflverse play-by-play).",
  ngs_avg_yac_above_expectation: "Yards after catch above what was expected given the catch situation (NFL Next Gen Stats).",
  ngs_avg_time_to_throw: "Average seconds from snap to throw (NFL Next Gen Stats).",
  ngs_aggressiveness: "Percent of attempts thrown into tight windows (NFL Next Gen Stats). A public analogue to big-time-throw rate.",
  ngs_avg_completed_air_yards: "Average air yards on completed passes (NFL Next Gen Stats).",
  ngs_avg_air_yards_to_sticks: "Average air yards relative to the first-down marker (NFL Next Gen Stats).",
  ngs_percent_attempts_gte_eight_defenders: "Percent of rush attempts against 8 or more defenders in the box (NFL Next Gen Stats).",
  qb_hit_rate: "Percent of dropbacks on which the passer was hit (nflverse). A public pressure-faced proxy.",
  explosive_pass_rate: "Percent of pass attempts that gained 16+ yards (nflverse).",
  play_action_rate: "Percent of dropbacks that are play-action (FTN charting).",
  play_action_epa: "Expected Points Added per play-action dropback (FTN + nflverse).",
  blitz_rate_faced: "Percent of dropbacks against a blitz (FTN charting).",
  epa_vs_blitz: "Expected Points Added per dropback against the blitz (FTN + nflverse).",
  epa_vs_stacked_box: "Expected Points Added per rush against 8+ defenders in the box (FTN + nflverse).",
  rushing_success_rate: "Percent of rushes with positive EPA (nflverse).",
  receiving_success_rate: "Percent of targets with positive EPA (nflverse).",
  rushing_epa_per_att: "Expected Points Added per rush attempt (nflverse).",
  receiving_epa_per_target: "Expected Points Added per target (nflverse).",
  epa_per_play: "Expected Points Added per play: the average value of each play the player was involved in.",
  passing_epa: "Total Expected Points Added on the player's pass attempts over the season.",
  rushing_epa: "Total Expected Points Added on the player's rushing attempts over the season.",
  receiving_epa: "Total Expected Points Added on the player's targets over the season.",
  cpoe: "Completion Percentage Over Expected: accuracy adjusted for throw difficulty.",
  ngs_rush_yards_over_expected_per_att: "Rush Yards Over Expected per attempt: yards created beyond what blocking/situation expected (NFL Next Gen Stats).",
  sack_rate: "Percent of dropbacks that ended in a sack. Lower is better.",
  scramble_rate: "Percent of dropbacks where the QB scrambled.",
  success_rate: "Percent of plays with positive EPA (a 'successful' play).",
  carries_per_game: "Carries per game.",
  targets_per_game: "Targets per game.",
  receptions_per_game: "Receptions per game.",
  touches_per_game: "Carries plus receptions per game.",
  // keyed by display label -- used by buildAdvancedMetricsHTML _cells()
  'Role Score': "Overall opportunity score (0-100) blending snap share, touches, and red-zone usage relative to the player's position.",
  'Snap Share': "Percent of the team's offensive snaps the player was on the field for.",
  'Route Partic': "Percent of the team's pass-play snaps on which the WR/TE ran a route. High route participation means a consistent full-time route runner.",
  'Opp Share': "Share of the team's targets plus carries that went to this player.",
  'RZ Opp Share': "Share of the team's red-zone opportunities (carries + targets inside the 20) that went to this player; the goal-line role in one number.",
  'PFF Off Grade': "PFF's overall offensive grade (0-100) from play-by-play charting.",
  'Yds/Touch': "Yards gained per combined carry and reception.",
  'PFF Pass Grade': "PFF's passing grade (0-100).",
  'BTT Rate': "PFF rate of high-difficulty, high-value throws (deep and into tight windows).",
  'Adj Comp %': "Completion percent adjusted for drops, throwaways, spikes, and batted passes.",
  'Passer Rating': "Standard NFL passer rating (0-158.3).",
  'Yds/Attempt': "Passing yards per attempt; core passing efficiency stat.",
  'Completion %': "Percent of pass attempts completed.",
  'TD/INT Ratio': "Touchdowns thrown per interception; combines pass TD rate and INT rate into a single efficiency ratio.",
  'Pressure→Sack%': "Percent of pressured dropbacks that turn into sacks. Lower is better.",
  'Yds/Carry': "Rushing yards gained per carry.",
  'Rush TD Rate': "Percent of carries that result in a touchdown.",
  'PFF Rush Grade': "PFF's rushing grade (0-100).",
  'Breakaway %': "Percent of rushing yards that came on runs of 15+ yards; explosiveness.",
  'Explosive Run %': "Percent of carries gaining 10+ yards; big-play rate on the ground (nflverse).",
  'Elusive Rating': "PFF metric for yards created after contact and missed tackles forced, independent of blocking.",
  'Broken Tackles/Carry': "Broken tackles per carry on rush attempts (PFR charting via nflverse).",
  'Catch Rate': "Percent of targets caught.",
  'Yds/Route Run': "Receiving yards earned per route run (from PFF). Elite WRs are typically 2.0+.",
  'Drop Rate': "Percent of catchable targets dropped. Lower is better.",
  'Yds/Target': "Receiving yards earned per time targeted; measures efficiency on volume.",
  'Yds/Reception': "Average yards gained per catch; higher means a more downfield/explosive role.",
  'YAC/Rec': "Average yards gained after the catch per reception.",
  'YAC (season)': "Total yards gained after the catch in the season.",
  'aDOT': "Average depth of target: how far downfield (in yards) the player is thrown to.",
  'Contested Catch %': "Percent of contested (tightly covered) targets the player came down with.",
  'Target Share': "Percent of the team's total targets directed at this player.",
  'Air Yds/Game': "Receiving air yards per game; a measure of downfield target volume.",
  'Air Yards Share': "Share of the team's total passing air yards directed at this player; combines target share with depth of target.",
  'WOPR': "Weighted Opportunity Rate: (1.5 × target share) + (0.7 × rush share). Combines air and ground touches into a single opportunity share signal; elite receivers typically exceed 0.50.",
  'VORP': "Value Over Replacement Points: season PPR points minus a replacement-level starter at the same position (league-size aware, FLEX included). This is a season total, so missed games (injury, bench) can make VORP negative even when per-game production was starter-level.",
  'WAR': "Wins Above Replacement: season VORP divided by points-per-win (≈ the league's weekly scoring spread). Translates points above replacement into the wins they were worth; elite players are typically 4-6+.",
  'Target Quality': "Composite of how valuable a player's targets are (depth, location, situation).",
  'Slot Rate': "Percent of routes run from the slot.",
  'Wide Rate': "Percent of routes run from out wide.",
  'Inline Rate': "Percent of snaps a tight end lined up inline (attached to the formation).",
  'Block Rate': "Percent of pass snaps spent blocking rather than running a route.",
  'PFF Block Grade': "PFF's pass blocking grade (0-100).",
  'Usage Trend': "Recent usage trend: positive means the player's usage has risen vs. their season average.",
  'Eff Trend': "Recent efficiency trend: positive means the player has been more efficient recently vs. their season average.",
  'Carries/G': "Carries per game.",
  'Rush Yds/G': "Rushing yards per game.",
  'Rush TDs/G': "Rushing touchdowns per game.",
  'Rec TDs/G': "Receiving touchdowns per game.",
  'Total TDs/G': "Total touchdowns per game.",
  'Targets/G': "Targets per game.",
  'Touches/G': "Carries plus receptions per game.",
  'Receptions/G': "Receptions per game.",
  'Pass TDs/G': "Passing touchdowns per game.",
  // Labels that previously had no definition (efficiency / EPA / NGS / volume tiles)
  'Passing EPA': "Total Expected Points Added on the player's pass attempts over the season.",
  'EPA/Play': "Expected Points Added per play: the average value of each play the player was involved in.",
  'CPOE': "Completion Percentage Over Expected: accuracy adjusted for throw difficulty.",
  'Success Rate': "Percent of plays with positive EPA (a 'successful' play).",
  'Sack Rate': "Percent of dropbacks that ended in a sack. Lower is better.",
  'Rushing EPA': "Total Expected Points Added on the player's rushing attempts over the season.",
  'RYOE/Att': "Rush Yards Over Expected per attempt: yards created beyond what blocking/situation expected (NFL Next Gen Stats).",
  'Separation': "Average yards of separation from the nearest defender at the moment of catch/incompletion (NFL Next Gen Stats).",
  'Cushion': "Average yards of cushion the defender gives at the snap (NFL Next Gen Stats).",
  'YAC Over Expected': "Yards after catch above what was expected given the catch situation (NFL Next Gen Stats).",
  'Receiving EPA': "Total Expected Points Added on the player's targets over the season.",
  'PPR Points': "Total PPR fantasy points scored in the season.",
  'PPR Pts/G': "PPR fantasy points per game.",
  'Rec Yds/G': "Receiving yards per game.",
  'Expected FP': "Expected fantasy points (full PPR): what a league-average player would score on this exact target/carry/dropback workload, from play-by-play (air yards, completion probability, expected YAC, field-position TD equity). Opportunity-based and outcome-independent.",
  'FP Over Exp': "Actual full-PPR points minus expected (xFP). Positive means the player out-scored their opportunity (often TD-driven, prone to regression); NEGATIVE means fantasy points left on the board (elite usage not yet cashed in), historically a positive-regression signal.",
};

function buildAdvancedMetricsHTML(metricsData, ranks, cfg, weekActive, counts, bounds, qualification) {
  counts = counts || {};
  bounds = bounds || {};
  let metrics = metricsData.metrics || {};
  // Normalize PFF position codes to canonical fantasy positions
  const _posNorm = { HB: 'RB', FB: 'RB', SE: 'WR', FL: 'WR' };
  const position = _posNorm[(metricsData.position || '').toUpperCase()] || metricsData.position;

  // Week-range view: only metrics that can be sliced by week are meaningful, so
  // drop everything that isn't weekly-capable (per the leaderboard config).
  if (weekActive && cfg && Object.keys(cfg).length) {
    const _wkOk = new Set(Object.keys(cfg).filter(k => cfg[k] && cfg[k].weeklyCapable));
    ['games', 'position'].forEach(k => _wkOk.add(k));  // meta keys used for rates
    const _filtered = {};
    for (const [k, v] of Object.entries(metrics)) { if (_wkOk.has(k)) _filtered[k] = v; }
    metrics = _filtered;
  }

  const defs = [];
  const g = metrics.games || 0;
  function _rankSub(key) {
    if (!ranks || !ranks[key]) return null;
    return `(#${ranks[key]})`;
  }
  function _pg(total) { return (g > 0 && total != null) ? total / g : null; }
  // Bar fill from the metric's value relative to the position's min–max range
  // (from the ranks API `bounds`). Preserves real magnitude -- a big lead at the
  // top shows a long bar with a visible gap; bunched values show small gaps --
  // while staying position-aware (bounds are built from that position's field).
  // Returns null when no usable bounds exist (→ caller uses a value-scale fallback).
  function _boundsFill(key, val) {
    if (val == null || !bounds || !bounds[key]) return null;
    const b = bounds[key];
    let lo = b[0], hi = b[1];
    if (!(hi > lo)) return null;  // degenerate range (all equal / single player)
    let t = (val - lo) / (hi - lo);
    if (cfg && cfg[key] && cfg[key].lower_better) t = 1 - t;
    t = Math.max(0, Math.min(1, t));
    return 8 + t * 92;  // 8% floor so the worst still shows a sliver
  }
  // Recover a metric's numeric value (stored, or derived per-game from a total)
  // so the bounds-fill post-process can scale any def's bar.
  const _PM_PER_GAME = {
    carries_per_game: 'total_carries', targets_per_game: 'total_targets',
    receptions_per_game: 'total_receptions', touches_per_game: 'total_touches',
    rush_tds_per_game: 'total_rush_tds', rec_tds_per_game: 'total_rec_tds',
    pass_tds_per_game: 'total_pass_tds', total_tds_per_game: 'total_tds',
    rec_yards_per_game: 'total_rec_yards', rush_yards_per_game: 'total_rush_yards',
    ppr_pts_per_game: 'ppr_pts',
  };
  function _metricVal(key) {
    if (metrics[key] != null) return metrics[key];
    if (_PM_PER_GAME[key]) return _pg(metrics[_PM_PER_GAME[key]]);
    return null;
  }
  // Realistic elite value for metrics with no positional bounds (e.g. career
  // view). Keeps bars from rendering at a misleading width via old heuristics.
  const _PM_FALLBACK_SCALE = {
    wopr: 0.65, air_yards_share: 38, air_yards_per_game: 110,
    targets_per_game: 11, receptions_per_game: 8,
    carries_per_game: 18, touches_per_game: 20,
    rz_target_share: 0.4, rz_opp_share: 0.4,
    yards_per_team_pass_att: 4,
    weighted_target_share: 40,
    rec_yards_per_game: 100, rush_yards_per_game: 110,
    pass_tds_per_game: 2.5, rush_tds_per_game: 1, rec_tds_per_game: 1,
    total_tds_per_game: 1.5, fpts_per_carry: 1.5, fpts_per_target: 3,
    explosive_run_rate: 0.25, avoided_tackles_per_carry: 2.5,
    ngs_avg_sep_score: 100, ngs_avg_time_to_throw: 3.5,
    rushing_efficiency_score: 130, rb_creation_score: 130,
    rb_blocking_context: 130, passing_efficiency_score: 130,
    receiving_efficiency_score: 130, explosive_rec_rate: 40,
    ngs_aggressiveness: 25, ngs_avg_completed_air_yards: 12,
    ngs_avg_air_yards_to_sticks: 4,
    ngs_percent_attempts_gte_eight_defenders: 50,
    qb_hit_rate: 25, explosive_pass_rate: 20,
    play_action_rate: 40, play_action_epa: 0.4,
    blitz_rate_faced: 40,
    epa_vs_blitz: 0.4, epa_vs_stacked_box: 0.3,
    rushing_success_rate: 55, receiving_success_rate: 55,
    rushing_epa_per_att: 0.3, receiving_epa_per_target: 0.6,
  };

  // Value: VORP / WAR -- season-only, injected by the API for season views.
  if (metrics.vorp != null) {
    const v = metrics.vorp;
    defs.push({ label: 'VORP', fill: Math.min(Math.max(v, 0) / 150 * 100, 100), display: (v >= 0 ? '+' : '') + v.toFixed(1), key: 'vorp', sub: _rankSub('vorp'), cat: 'Value' });
  }
  if (metrics.war != null) {
    const v = metrics.war;
    defs.push({ label: 'WAR', fill: Math.min(Math.max(v, 0) / 6 * 100, 100), display: (v >= 0 ? '+' : '') + v.toFixed(2), key: 'war', sub: _rankSub('war'), cat: 'Value' });
  }

  // Role Score is an internal signal (feeds breakout detection) and is not
  // surfaced on the front end -- the API no longer sends it.
  // Snap Share (0–1 → %).  85 % = starter ceiling → full bar.
  if (metrics.snap_share != null && position !== "QB") {
    const pct = metrics.snap_share * 100;
    defs.push({ label: 'Snap Share', fill: Math.min(pct / 85 * 100, 100), display: pct.toFixed(1) + '%', key: 'snap_share', sub: _rankSub('snap_share'), cat: 'General' });
  }
  // Shared skill-position usage metric (rather than RB-only). _shownKeys below
  // then guarantees the generic renderer cannot add a duplicate.
  if (['RB', 'WR', 'TE'].includes(position) && metrics.opportunity_share != null) {
    const oppShare = metrics.opportunity_share;
    defs.push({ label: 'Opp Share', fill: Math.min(oppShare * 4, 100), display: oppShare.toFixed(1) + '%', key: 'opportunity_share', sub: _rankSub('opportunity_share'), cat: 'General' });
  }

  if (position === 'QB') {
    if (metrics.pff_passing_grade != null) {
      const v = metrics.pff_passing_grade;
      defs.push({ label: 'PFF Pass Grade', fill: v, display: v.toFixed(1), key: 'pff_passing_grade', sub: _rankSub('pff_passing_grade'), cat: 'Passing' });
    }
    if (metrics.big_time_throw_rate != null) {
      const v = metrics.big_time_throw_rate;
      defs.push({ label: 'BTT Rate', fill: Math.min(v / 15 * 100, 100), display: v.toFixed(1) + '%', key: 'big_time_throw_rate', sub: _rankSub('big_time_throw_rate'), cat: 'Passing' });
    }
    if (metrics.adjusted_completion_rate != null) {
      const v = metrics.adjusted_completion_rate;
      defs.push({ label: 'Adj Comp %', fill: Math.min(Math.max(v - 55, 0) / 35 * 100, 100), display: v.toFixed(1) + '%', key: 'adjusted_completion_rate', sub: _rankSub('adjusted_completion_rate'), cat: 'Passing' });
    }
    if (metrics.nfl_passer_rating != null) {
      const v = metrics.nfl_passer_rating;
      defs.push({ label: 'Passer Rating', fill: Math.min(Math.max(v - 60, 0) / 70 * 100, 100), display: v.toFixed(1), key: 'nfl_passer_rating', sub: _rankSub('nfl_passer_rating'), cat: 'Passing' });
    }
    if (metrics.yards_per_attempt != null) {
      const v = metrics.yards_per_attempt;
      defs.push({ label: 'Yds/Attempt', fill: Math.min(Math.max(v - 4, 0) / 6 * 100, 100), display: v.toFixed(1), key: 'yards_per_attempt', sub: _rankSub('yards_per_attempt'), cat: 'Passing' });
    }
    if (metrics.completion_pct != null) {
      const pct = metrics.completion_pct;
      defs.push({ label: 'Completion %', fill: Math.min(Math.max(pct - 50, 0) / 35 * 100, 100), display: pct.toFixed(1) + '%', key: 'completion_pct', sub: _rankSub('completion_pct'), cat: 'Passing' });
    }
    if (metrics.td_rate != null && metrics.int_rate != null && metrics.int_rate > 0) {
      const ratio = metrics.td_rate / metrics.int_rate;
      defs.push({ label: 'TD/INT Ratio', fill: Math.min(ratio * 20, 100), display: ratio.toFixed(2), cat: 'Passing' });
    }
    if (metrics.passing_epa != null) {
      const v = metrics.passing_epa;
      defs.push({ label: 'Passing EPA', fill: Math.min(Math.max(v + 50, 0) / 200 * 100, 100), display: (v >= 0 ? '+' : '') + v.toFixed(1), key: 'passing_epa', sub: _rankSub('passing_epa'), cat: 'Passing' });
    }
    if (metrics.epa_per_play != null) {
      const v = metrics.epa_per_play;
      defs.push({ label: 'EPA/Play', fill: Math.min(Math.max(v + 0.2, 0) / 0.5 * 100, 100), display: (v >= 0 ? '+' : '') + v.toFixed(2), key: 'epa_per_play', sub: _rankSub('epa_per_play'), cat: 'Passing' });
    }
    if (metrics.cpoe != null) {
      const v = metrics.cpoe;
      defs.push({ label: 'CPOE', fill: Math.min(Math.max(v + 5, 0) / 15 * 100, 100), display: (v >= 0 ? '+' : '') + v.toFixed(1) + '%', key: 'cpoe', sub: _rankSub('cpoe'), cat: 'Passing' });
    }
    if (metrics.success_rate != null) {
      const v = metrics.success_rate;
      defs.push({ label: 'Success Rate', fill: Math.min(v / 55 * 100, 100), display: v.toFixed(1) + '%', key: 'success_rate', sub: _rankSub('success_rate'), cat: 'Passing' });
    }
    if (metrics.sack_rate != null) {
      const v = metrics.sack_rate;
      defs.push({ label: 'Sack Rate', fill: Math.max(0, 100 - v * 8), display: v.toFixed(1) + '%', key: 'sack_rate', sub: _rankSub('sack_rate'), cat: 'Passing' });
    }
    if (metrics.pressure_to_sack_rate != null) {
      const v = metrics.pressure_to_sack_rate;
      const fill = Math.max(0, 100 - v);
      defs.push({ label: 'Pressure→Sack%', fill, display: v.toFixed(1) + '%', key: 'pressure_to_sack_rate', sub: _rankSub('pressure_to_sack_rate'), cat: 'Passing' });
    }
    if (metrics.yards_per_carry != null) {
      const v = metrics.yards_per_carry;
      defs.push({ label: 'Yds/Carry', fill: Math.min(v / 7 * 100, 100), display: v.toFixed(1), key: 'yards_per_carry', sub: _rankSub('yards_per_carry'), cat: 'Rushing' });
    }
    if (metrics.rush_td_rate != null) {
      const v = metrics.rush_td_rate;
      defs.push({ label: 'Rush TD Rate', fill: Math.min(v * 800, 100), display: (v * 100).toFixed(1) + '%', key: 'rush_td_rate', sub: _rankSub('rush_td_rate'), cat: 'Rushing' });
    }
  } else if (position === 'RB') {
    if (metrics.pff_rushing_grade != null) {
      const v = metrics.pff_rushing_grade;
      defs.push({ label: 'PFF Rush Grade', fill: v, display: v.toFixed(1), key: 'pff_rushing_grade', sub: _rankSub('pff_rushing_grade'), cat: 'Rushing' });
    }
    if (metrics.breakaway_percentage != null) {
      const v = metrics.breakaway_percentage;
      defs.push({ label: 'Breakaway %', fill: Math.min(v * 2.5, 100), display: v.toFixed(1) + '%', key: 'breakaway_percentage', sub: _rankSub('breakaway_percentage'), cat: 'Rushing' });
    }
    if (metrics.explosive_runs_10_plus != null && metrics.total_carries > 0) {
      const v = metrics.explosive_runs_10_plus / metrics.total_carries;
      defs.push({ label: 'Explosive Run %', fill: Math.min(v / 0.25 * 100, 100), display: (v * 100).toFixed(1) + '%', key: 'explosive_run_rate', sub: _rankSub('explosive_run_rate'), cat: 'Rushing' });
    }
    if (metrics.rushing_epa != null) {
      const v = metrics.rushing_epa;
      defs.push({ label: 'Rushing EPA', fill: Math.min(Math.max(v + 20, 0) / 60 * 100, 100), display: (v >= 0 ? '+' : '') + v.toFixed(1), key: 'rushing_epa', sub: _rankSub('rushing_epa'), cat: 'Rushing' });
    }
    if (metrics.ngs_rush_yards_over_expected_per_att != null) {
      const v = metrics.ngs_rush_yards_over_expected_per_att;
      defs.push({ label: 'RYOE/Att', fill: Math.min(Math.max(v + 1, 0) / 2.5 * 100, 100), display: (v >= 0 ? '+' : '') + v.toFixed(2), key: 'ngs_rush_yards_over_expected_per_att', sub: _rankSub('ngs_rush_yards_over_expected_per_att'), cat: 'Rushing' });
    }
    if (metrics.elusive_rating != null) {
      const v = metrics.elusive_rating;
      defs.push({ label: 'Elusive Rating', fill: Math.min(v / 200 * 100, 100), display: v.toFixed(1), key: 'elusive_rating', sub: _rankSub('elusive_rating'), cat: 'Rushing' });
    }
    if (metrics.avoided_tackles != null && metrics.avoided_tackles > 0 && metrics.total_carries > 0) {
      const v = metrics.avoided_tackles / metrics.total_carries;
      defs.push({ label: 'Broken Tackles/Carry', fill: Math.min(v / 2.5 * 100, 100), display: v.toFixed(2), key: 'avoided_tackles_per_carry', sub: _rankSub('avoided_tackles_per_carry'), cat: 'Rushing' });
    }
    if (metrics.yards_per_carry != null) {
      const v = metrics.yards_per_carry;
      defs.push({ label: 'Yds/Carry', fill: Math.min(v / 7 * 100, 100), display: v.toFixed(1), key: 'yards_per_carry', sub: _rankSub('yards_per_carry'), cat: 'Rushing' });
    }
    if (metrics.yards_per_touch != null) {
      const v = metrics.yards_per_touch;
      defs.push({ label: 'Yds/Touch', fill: Math.min(v / 8 * 100, 100), display: v.toFixed(1), key: 'yards_per_touch', sub: _rankSub('yards_per_touch'), cat: 'General' });
    }
    if (metrics.rush_td_rate != null) {
      const v = metrics.rush_td_rate;
      defs.push({ label: 'Rush TD Rate', fill: Math.min(v * 1000, 100), display: (v * 100).toFixed(1) + '%', key: 'rush_td_rate', sub: _rankSub('rush_td_rate'), cat: 'Rushing' });
    }
    if (metrics.catch_rate != null) {
      const pct = metrics.catch_rate * 100;
      defs.push({ label: 'Catch Rate', fill: Math.min(pct / 95 * 100, 100), display: pct.toFixed(1) + '%', key: 'catch_rate', sub: _rankSub('catch_rate'), cat: 'Receiving' });
    }
    if (metrics.grades_offense != null) {
      const v = metrics.grades_offense;
      defs.push({ label: 'PFF Off Grade', fill: v, display: v.toFixed(1), key: 'grades_offense', sub: _rankSub('grades_offense'), cat: 'Rushing' });
    }
  } else if (position === 'WR' || position === 'TE') {
    if (metrics.grades_offense != null) {
      const v = metrics.grades_offense;
      defs.push({ label: 'PFF Off Grade', fill: v, display: v.toFixed(1), key: 'grades_offense', sub: _rankSub('grades_offense'), cat: 'Receiving' });
    }
    if (metrics.catch_rate != null) {
      const pct = metrics.catch_rate * 100;
      defs.push({ label: 'Catch Rate', fill: Math.min(pct / 85 * 100, 100), display: pct.toFixed(1) + '%', key: 'catch_rate', sub: _rankSub('catch_rate'), cat: 'Receiving' });
    }
    if (metrics.yprr != null) {
      const v = metrics.yprr;
      defs.push({ label: 'Yds/Route Run', fill: Math.min(v / 3.0 * 100, 100), display: v.toFixed(2), key: 'yprr', sub: _rankSub('yprr'), cat: 'Receiving' });
    }
    if (metrics.drop_rate != null) {
      const v = metrics.drop_rate;
      const fill = Math.max(0, 100 - v * 5);
      defs.push({ label: 'Drop Rate', fill, display: v.toFixed(1) + '%', key: 'drop_rate', sub: _rankSub('drop_rate'), cat: 'Receiving' });
    }
    if (metrics.yards_per_target != null) {
      const v = metrics.yards_per_target;
      defs.push({ label: 'Yds/Target', fill: Math.min(Math.max(v - 2, 0) / 10 * 100, 100), display: v.toFixed(1), key: 'yards_per_target', sub: _rankSub('yards_per_target'), cat: 'Receiving' });
    }
    if (metrics.yards_per_reception != null) {
      const v = metrics.yards_per_reception;
      defs.push({ label: 'Yds/Reception', fill: Math.min(Math.max(v - 4, 0) / 14 * 100, 100), display: v.toFixed(1), key: 'yards_per_reception', sub: _rankSub('yards_per_reception'), cat: 'Receiving' });
    }
    if (metrics.yards_after_catch_per_reception != null) {
      const v = metrics.yards_after_catch_per_reception;
      defs.push({ label: 'YAC/Rec', fill: Math.min(v / 10 * 100, 100), display: v.toFixed(1), key: 'yards_after_catch_per_reception', sub: _rankSub('yards_after_catch_per_reception'), cat: 'Receiving' });
    }
    if (metrics.yards_after_catch != null) {
      const v = metrics.yards_after_catch;
      defs.push({ label: 'YAC (season)', fill: Math.min(v / 600 * 100, 100), display: Math.round(v).toString(), key: 'yards_after_catch', sub: _rankSub('yards_after_catch'), cat: 'Volume' });
    }
    if (metrics.avg_depth_of_target != null) {
      const v = metrics.avg_depth_of_target;
      defs.push({ label: 'aDOT', fill: Math.min(v / 20 * 100, 100), display: v.toFixed(1), key: 'avg_depth_of_target', sub: _rankSub('avg_depth_of_target'), cat: 'Receiving' });
    }
    if (metrics.contested_catch_rate != null) {
      const v = metrics.contested_catch_rate;
      defs.push({ label: 'Contested Catch %', fill: Math.min(v / 65 * 100, 100), display: v.toFixed(1) + '%', key: 'contested_catch_rate', sub: _rankSub('contested_catch_rate'), cat: 'Receiving' });
    }
    if (metrics.ngs_avg_separation != null) {
      const v = metrics.ngs_avg_separation;
      defs.push({ label: 'Separation', fill: Math.min(v / 5 * 100, 100), display: v.toFixed(1), key: 'ngs_avg_separation', sub: _rankSub('ngs_avg_separation'), cat: 'Receiving' });
    }
    if (metrics.ngs_avg_cushion != null) {
      const v = metrics.ngs_avg_cushion;
      defs.push({ label: 'Cushion', fill: Math.min(v / 9 * 100, 100), display: v.toFixed(1), key: 'ngs_avg_cushion', sub: _rankSub('ngs_avg_cushion'), cat: 'Receiving' });
    }
    if (metrics.ngs_avg_yac_above_expectation != null) {
      const v = metrics.ngs_avg_yac_above_expectation;
      defs.push({ label: 'YAC Over Expected', fill: Math.min(Math.max(v + 2, 0) / 4 * 100, 100), display: (v >= 0 ? '+' : '') + v.toFixed(1), key: 'ngs_avg_yac_above_expectation', sub: _rankSub('ngs_avg_yac_above_expectation'), cat: 'Receiving' });
    }
    if (metrics.target_share != null) {
      const pct = metrics.target_share;
      defs.push({ label: 'Target Share', fill: Math.min(pct / 28 * 100, 100), display: pct.toFixed(1) + '%', key: 'target_share', sub: _rankSub('target_share'), cat: 'Receiving' });
    }
    if (metrics.air_yards_per_game != null) {
      const v = metrics.air_yards_per_game;
      defs.push({ label: 'Air Yds/Game', fill: Math.min(v / 110 * 100, 100), display: v.toFixed(1), key: 'air_yards_per_game', sub: _rankSub('air_yards_per_game'), cat: 'Receiving' });
    }
    if (metrics.air_yards_share != null) {
      const pct = metrics.air_yards_share;
      defs.push({ label: 'Air Yards Share', fill: Math.min(pct / 35 * 100, 100), display: pct.toFixed(1) + '%', key: 'air_yards_share', sub: _rankSub('air_yards_share'), cat: 'Receiving' });
    }
    if (metrics.wopr != null) {
      const v = metrics.wopr;
      // WOPR ≥ 0.50 is elite; scale bar so 0.65 = 100%
      defs.push({ label: 'WOPR', fill: Math.min(v / 0.65 * 100, 100), display: v.toFixed(3), key: 'wopr', sub: _rankSub('wopr'), cat: 'Receiving' });
    }
    if (metrics.target_quality_score != null) {
      const v = metrics.target_quality_score;
      defs.push({ label: 'Target Quality', fill: Math.min(v / 20 * 100, 100), display: v.toFixed(1), key: 'target_quality_score', sub: _rankSub('target_quality_score'), cat: 'Receiving' });
    }
    if (metrics.receiving_epa != null) {
      const v = metrics.receiving_epa;
      defs.push({ label: 'Receiving EPA', fill: Math.min(Math.max(v + 20, 0) / 80 * 100, 100), display: (v >= 0 ? '+' : '') + v.toFixed(1), key: 'receiving_epa', sub: _rankSub('receiving_epa'), cat: 'Receiving' });
    }
    if (metrics.slot_rate != null) {
      const v = metrics.slot_rate;
      defs.push({ label: 'Slot Rate', fill: Math.min(v, 100), display: v.toFixed(1) + '%', key: 'slot_rate', sub: _rankSub('slot_rate'), cat: 'Receiving' });
    }
    if (metrics.wide_rate != null) {
      const v = metrics.wide_rate;
      defs.push({ label: 'Wide Rate', fill: Math.min(v, 100), display: v.toFixed(1) + '%', key: 'wide_rate', sub: _rankSub('wide_rate'), cat: 'Receiving' });
    }
    if (position === 'TE' && metrics.inline_rate != null) {
      const v = metrics.inline_rate;
      defs.push({ label: 'Inline Rate', fill: Math.min(v, 100), display: v.toFixed(1) + '%', key: 'inline_rate', sub: _rankSub('inline_rate'), cat: 'Receiving' });
    }
    if (metrics.pass_block_rate != null) {
      const v = metrics.pass_block_rate;
      defs.push({ label: 'Block Rate', fill: Math.min(v, 100), display: v.toFixed(1) + '%', key: 'pass_block_rate', sub: _rankSub('pass_block_rate'), cat: 'Receiving' });
    }
    if (metrics.grades_pass_block != null) {
      const v = metrics.grades_pass_block;
      defs.push({ label: 'PFF Block Grade', fill: v, display: v.toFixed(1), cat: 'Receiving' });
    }
    if (metrics.yards_per_touch != null) {
      const v = metrics.yards_per_touch;
      defs.push({ label: 'Yds/Touch', fill: Math.min(v / 8 * 100, 100), display: v.toFixed(1), key: 'yards_per_touch', sub: _rankSub('yards_per_touch'), cat: 'General' });
    }
    const _topg = metrics.touches_per_game != null ? metrics.touches_per_game : _pg(metrics.total_touches);
    if (_topg != null) {
      defs.push({ label: 'Touches/G', fill: Math.min(_topg / 20 * 100, 100), display: _topg.toFixed(1), key: 'touches_per_game', sub: _rankSub('touches_per_game'), cat: 'General' });
    }
  }

  if (metrics.target_quality_score != null && position === 'RB') {
    const v = metrics.target_quality_score;
    defs.push({ label: 'Target Quality', fill: Math.min(v / 20 * 100, 100), display: v.toFixed(1), key: 'target_quality_score', sub: _rankSub('target_quality_score'), cat: 'Receiving' });
  }

  if (metrics.rz_opp_share != null && position !== 'QB') {
    const v = metrics.rz_opp_share;
    defs.push({ label: 'RZ Opp Share', fill: Math.min(v / 0.4 * 100, 100), display: (v * 100).toFixed(1) + '%', key: 'rz_opp_share', sub: _rankSub('rz_opp_share'), cat: 'General' });
  }

  if (metrics.usage_trend != null) {
    const trend = metrics.usage_trend;
    const icon = trend > 5 ? '<i class="fa-solid fa-arrow-trend-up" aria-hidden="true"></i> ' : trend < -5 ? '<i class="fa-solid fa-arrow-trend-down" aria-hidden="true"></i> ' : '';
    defs.push({
      label: 'Usage Trend',
      fill: Math.min(Math.max((trend + 50) / 100 * 100, 0), 100),
      display: icon + (trend > 0 ? '+' : '') + trend.toFixed(1) + '%',
      forceColor: trend > 5 ? '#10b981' : trend < -5 ? '#ef4444' : null,
      cat: 'General',
    });
  }

  if (metrics.efficiency_trend != null) {
    const trend = metrics.efficiency_trend;
    const icon = trend > 5 ? '<i class="fa-solid fa-arrow-trend-up" aria-hidden="true"></i> ' : trend < -5 ? '<i class="fa-solid fa-arrow-trend-down" aria-hidden="true"></i> ' : '';
    defs.push({
      label: 'Eff Trend',
      fill: Math.min(Math.max((trend + 50) / 100 * 100, 0), 100),
      display: icon + (trend > 0 ? '+' : '') + trend.toFixed(1) + '%',
      forceColor: trend > 5 ? '#10b981' : trend < -5 ? '#ef4444' : null,
      cat: 'General',
    });
  }

  // PPR fantasy points (all positions, when available -- week range view)
  if (metrics.ppr_pts != null) {
    const _ppMax = position === 'QB' ? 500 : position === 'RB' ? 350 : 300;
    defs.push({ label: 'PPR Points', fill: Math.min(metrics.ppr_pts / _ppMax * 100, 100), display: Math.round(metrics.ppr_pts).toString(), key: 'ppr_pts', sub: _rankSub('ppr_pts'), cat: 'General' });
  }
  if (metrics.ppr_pts_per_game != null) {
    defs.push({ label: 'PPR Pts/G', fill: Math.min(metrics.ppr_pts_per_game / 30 * 100, 100), display: metrics.ppr_pts_per_game.toFixed(1), key: 'ppr_pts_per_game', sub: _rankSub('ppr_pts_per_game'), cat: 'General' });
  }
  // Expected Fantasy Points (xFP, full PPR): opportunity value from play-by-play,
  // and actual-minus-expected. Negative "FP Over Exp" = points left on the board.
  if (metrics.expected_ppr != null) {
    const v = metrics.expected_ppr;
    defs.push({ label: 'Expected FP', fill: Math.min(v / 300 * 100, 100), display: v.toFixed(1), key: 'expected_ppr', sub: _rankSub('expected_ppr'), cat: 'Value' });
  }
  if (metrics.ppr_over_expected != null) {
    const v = metrics.ppr_over_expected;
    defs.push({ label: 'FP Over Exp', fill: Math.min(Math.max(v, 0) / 40 * 100, 100), display: (v >= 0 ? '+' : '') + v.toFixed(1), key: 'ppr_over_expected', sub: _rankSub('ppr_over_expected'), cat: 'Value' });
  }

  // Volume metrics per position (replacing old volDefs section)
  if (position === 'WR' || position === 'TE') {
    const _tpg = metrics.targets_per_game != null ? metrics.targets_per_game : _pg(metrics.total_targets);
    if (_tpg != null) defs.push({ label: 'Targets/G', fill: Math.min(_tpg / (position === 'TE' ? 8 : 12) * 100, 100), display: _tpg.toFixed(1), key: 'targets_per_game', sub: _rankSub('targets_per_game'), cat: 'Receiving' });
    const _rpg = metrics.receptions_per_game != null ? metrics.receptions_per_game : _pg(metrics.total_receptions);
    if (_rpg != null) defs.push({ label: 'Receptions/G', fill: Math.min(_rpg / 9 * 100, 100), display: _rpg.toFixed(1), key: 'receptions_per_game', sub: _rankSub('receptions_per_game'), cat: 'Receiving' });
    const _recypg = metrics.rec_yards_per_game != null ? metrics.rec_yards_per_game : _pg(metrics.total_rec_yards);
    if (_recypg != null) defs.push({ label: 'Rec Yds/G', fill: Math.min(_recypg / 100 * 100, 100), display: _recypg.toFixed(1), key: 'rec_yards_per_game', sub: _rankSub('rec_yards_per_game'), cat: 'Receiving' });
    const _rtdpg = metrics.rec_tds_per_game != null ? metrics.rec_tds_per_game : _pg(metrics.total_rec_tds);
    if (_rtdpg != null) defs.push({ label: 'Rec TDs/G', fill: Math.min(_rtdpg / 1 * 100, 100), display: _rtdpg.toFixed(1), key: 'rec_tds_per_game', sub: _rankSub('rec_tds_per_game'), cat: 'Receiving' });
    const _ttdpg = metrics.total_tds_per_game != null ? metrics.total_tds_per_game : _pg(metrics.total_tds);
    if (_ttdpg != null) defs.push({ label: 'Total TDs/G', fill: Math.min(_ttdpg / 1.5 * 100, 100), display: _ttdpg.toFixed(1), key: 'total_tds_per_game', sub: _rankSub('total_tds_per_game'), cat: 'General' });
  } else if (position === 'RB') {
    const _cpg = metrics.carries_per_game != null ? metrics.carries_per_game : _pg(metrics.total_carries);
    if (_cpg != null) defs.push({ label: 'Carries/G', fill: Math.min(_cpg / 22 * 100, 100), display: _cpg.toFixed(1), key: 'carries_per_game', sub: _rankSub('carries_per_game'), cat: 'Rushing' });
    const _tpgRb = metrics.targets_per_game != null ? metrics.targets_per_game : _pg(metrics.total_targets);
    if (_tpgRb != null) defs.push({ label: 'Targets/G', fill: Math.min(_tpgRb / 7 * 100, 100), display: _tpgRb.toFixed(1), key: 'targets_per_game', sub: _rankSub('targets_per_game'), cat: 'Receiving' });
    const _thpgRb = metrics.touches_per_game != null ? metrics.touches_per_game : _pg(metrics.total_touches);
    if (_thpgRb != null) defs.push({ label: 'Touches/G', fill: Math.min(_thpgRb / 25 * 100, 100), display: _thpgRb.toFixed(1), key: 'touches_per_game', sub: _rankSub('touches_per_game'), cat: 'General' });
    const _rypg = metrics.rush_yards_per_game != null ? metrics.rush_yards_per_game : _pg(metrics.total_rush_yards);
    if (_rypg != null) defs.push({ label: 'Rush Yds/G', fill: Math.min(_rypg / 110 * 100, 100), display: _rypg.toFixed(1), key: 'rush_yards_per_game', sub: _rankSub('rush_yards_per_game'), cat: 'Volume' });
    const _rushTdPg = metrics.rush_tds_per_game != null ? metrics.rush_tds_per_game : _pg(metrics.total_rush_tds);
    if (_rushTdPg != null) defs.push({ label: 'Rush TDs/G', fill: Math.min(_rushTdPg / 1.2 * 100, 100), display: _rushTdPg.toFixed(1), key: 'rush_tds_per_game', sub: _rankSub('rush_tds_per_game'), cat: 'Rushing' });
    const _recTdPgRb = metrics.rec_tds_per_game != null ? metrics.rec_tds_per_game : _pg(metrics.total_rec_tds);
    if (_recTdPgRb != null) defs.push({ label: 'Rec TDs/G', fill: Math.min(_recTdPgRb / 1 * 100, 100), display: _recTdPgRb.toFixed(1), key: 'rec_tds_per_game', sub: _rankSub('rec_tds_per_game'), cat: 'Receiving' });
    const _totTdPgRb = metrics.total_tds_per_game != null ? metrics.total_tds_per_game : _pg(metrics.total_tds);
    if (_totTdPgRb != null) defs.push({ label: 'Total TDs/G', fill: Math.min(_totTdPgRb / 1.5 * 100, 100), display: _totTdPgRb.toFixed(1), key: 'total_tds_per_game', sub: _rankSub('total_tds_per_game'), cat: 'General' });
  } else if (position === 'QB') {
    const _ptpg = metrics.pass_tds_per_game != null ? metrics.pass_tds_per_game : _pg(metrics.total_pass_tds);
    if (_ptpg != null) defs.push({ label: 'Pass TDs/G', fill: Math.min(_ptpg / 3 * 100, 100), display: _ptpg.toFixed(1), key: 'pass_tds_per_game', sub: _rankSub('pass_tds_per_game'), cat: 'Passing' });
    const _rushTdPgQb = metrics.rush_tds_per_game != null ? metrics.rush_tds_per_game : _pg(metrics.total_rush_tds);
    if (_rushTdPgQb != null) defs.push({ label: 'Rush TDs/G', fill: Math.min(_rushTdPgQb / 1 * 100, 100), display: _rushTdPgQb.toFixed(1), key: 'rush_tds_per_game', sub: _rankSub('rush_tds_per_game'), cat: 'Rushing' });
    const _totTdPgQb = metrics.total_tds_per_game != null ? metrics.total_tds_per_game : _pg(metrics.total_tds);
    if (_totTdPgQb != null) defs.push({ label: 'Total TDs/G', fill: Math.min(_totTdPgQb / 1.5 * 100, 100), display: _totTdPgQb.toFixed(1), key: 'total_tds_per_game', sub: _rankSub('total_tds_per_game'), cat: 'General' });
  }

  // Append any remaining cfg metrics not already covered above
  if (cfg && Object.keys(cfg).length) {
    const _shownLabels = new Set(defs.map(d => d.label));
    const _shownKeys = new Set([
      'vorp','war',
      'role_score','snap_share','opportunity_share',
      'rz_opp_share','yards_per_touch',
      'adjusted_completion_rate',
      'nfl_passer_rating','yards_per_attempt','completion_pct',
      'td_rate','int_rate','passing_epa','epa_per_play','cpoe',
      'success_rate','sack_rate','scramble_rate',
      'yards_per_carry','rush_td_rate',
      'breakaway_percentage','explosive_run_rate',
      'rushing_epa','ngs_rush_yards_over_expected_per_att',
      'avoided_tackles_per_carry','catch_rate',
      'drop_rate','yards_per_target','yards_per_reception',
      'yards_after_catch_per_reception','yards_after_catch',
      'avg_depth_of_target','contested_catch_rate',
      'ngs_avg_separation','ngs_avg_cushion','ngs_avg_yac_above_expectation',
      'target_share','air_yards_per_game','air_yards_share',
      'target_quality_score','receiving_epa',
      'usage_trend','efficiency_trend','games',
      'ppr_pts','ppr_pts_per_game',
      'rec_yards_per_game','rush_yards_per_game',
      'carries_per_game','targets_per_game','receptions_per_game','touches_per_game',
      'pass_tds_per_game','rush_tds_per_game','rec_tds_per_game',
    ]);
    for (const [key, spec] of Object.entries(cfg)) {
      if (_shownKeys.has(key)) continue;
      const val = metrics[key];
      if (val == null) continue;
      if (spec.positions && spec.positions.length && position) {
        if (!spec.positions.includes(position)) continue;
      }
      let fill, displayStr;
      // Display string (independent of bar scaling).
      if (spec.pct_frac) displayStr = (val * 100).toFixed(1) + '%';
      else if (spec.pct) displayStr = val.toFixed(1) + '%';
      else if (spec.integer) displayStr = Math.round(val).toString();
      else { const abs = Math.abs(val); displayStr = val.toFixed(abs >= 10 ? 1 : 2); }
      // Bar fill: prefer value-relative-to-position bounds (magnitude-preserving
      // + position-aware); fall back to a corrected per-metric value scale, then
      // a generic formula.
      const bf = _boundsFill(key, val);
      if (bf != null) {
        fill = bf;  // bounds already encode direction (good = high), no flip
      } else {
        const sc = _PM_FALLBACK_SCALE[key];
        if (spec.pct_frac) fill = Math.min(val * 100, 100);
        else if (sc) fill = Math.min(Math.abs(val) / sc * 100, 100);
        else if (spec.pct) fill = Math.min(Math.abs(val), 100);
        else if (spec.integer) fill = Math.min(Math.abs(val), 100);
        else { const abs = Math.abs(val); fill = abs < 1 ? abs * 100 : Math.min(abs * 5, 100); }
        if (spec.lower_better) fill = Math.max(0, 100 - fill);
      }
      defs.push({ label: spec.label || key, key, fill, display: displayStr, sub: _rankSub(key), desc: spec.desc || '' });
    }
  }

  // ── Bar fill model -- four shapes, each matched to what the metric means ────
  //  • SCORE  -- designed 0→ceiling scale; value ÷ ceiling (grades, ratings).
  //  • MINMAX -- wide-range value that can go negative (EPA totals); map the
  //             position's [min,max] onto the bar so a big lead AND negatives
  //             both render (lowest, often negative, sits at the floor).
  //  • RANK   -- compressed efficiency rates that bunch near the top; percentile
  //             within position so a mid-pack player reads mid-pack.
  //  • LEADER -- season totals (incl. Expected FP, FP Over Exp, VORP, WAR);
  //             value ÷ current position leader (½ leader = ½ bar). The leader
  //             fills 100%; negatives floor near empty.
  const _SCORE_CEIL = { role_score: 100, grades_offense: 100, pff_passing_grade: 100,
    pff_rushing_grade: 100, nfl_passer_rating: 158.3 };
  const _MINMAX_KEYS = new Set(['passing_epa', 'rushing_epa', 'receiving_epa']);
  const _RATE_KEYS = new Set(['avoided_tackles_per_carry', 'explosive_run_rate']);  // per-carry rates → rank
  function _rankFill(key) {
    const r = ranks && ranks[key];
    const n = counts && counts[key];
    if (!r || !n || n < 2) return null;
    return 8 + Math.max(0, Math.min(1, (n - r) / (n - 1))) * 92;  // #1 → 100, last → 8
  }
  function _leaderFill(key, val) {
    const b = bounds && bounds[key];
    if (!b || !(b[1] > 0)) return null;
    return Math.max(4, Math.min(100, (val / b[1]) * 100));  // relative to leader (max)
  }
  function _barFor(key, val) {
    const ceil = _SCORE_CEIL[key];
    if (ceil) return Math.max(4, Math.min(100, (val / ceil) * 100));
    const spec = cfg && cfg[key];
    if (_MINMAX_KEYS.has(key)) return _boundsFill(key, val) != null ? _boundsFill(key, val) : _rankFill(key);
    if ((spec && (spec.efficiency || spec.pct || spec.pct_frac)) || _RATE_KEYS.has(key)) {
      const r = _rankFill(key); return r != null ? r : _boundsFill(key, val);
    }
    const l = _leaderFill(key, val); return l != null ? l : _rankFill(key);  // volume
  }
  defs.forEach(function(d) {
    if (!d.key || d.forceColor) return;
    const val = _metricVal(d.key);
    if (val == null) return;
    let f = _barFor(d.key, val);
    if (f == null) f = _boundsFill(d.key, val);  // last resort
    if (f != null) d.fill = f;
  });

  if (defs.length === 0) return _pmAdvEmptyHTML();

  function _cells(m, isRank) {
    if (!m) return '<span></span><span></span><span></span>';
    const fill = Math.max(0, Math.min(100, m.fill));
    const color = m.forceColor || (fill >= 60 ? '#10b981' : fill >= 35 ? '#3b82f6' : '#f59e0b');
    const subCls = isRank ? ' rank-badge' : '';
    const subLine = m.sub ? `<div class="pm-comp-sub${subCls}">${m.sub}</div>` : '';
    const _desc = m.desc || _ADV_METRIC_DESCS[m.label] || '';
    // Custom hover tooltip only (data-def + advEnterMetricDef). No native title=
    // attribute -- it would surface a second, plain browser tooltip on hover.
    const _defAttr = _desc ? ` data-def="${_desc.replace(/"/g, '&quot;')}" onclick="advShowMetricDef(event)" onmouseenter="advEnterMetricDef(event)" onmouseleave="advLeaveMetricDef(event)"` : '';
    return `<span class="pm-comp-label"${_defAttr}>${m.label}</span>` +
      `<div class="pm-comp-bar-wrap"><div class="pm-comp-bar" data-metric-key="${(m.key || m.label || '').replace(/"/g, '')}" style="width:${fill.toFixed(1)}%;background:${color};"></div></div>` +
      `<div class="pm-comp-val" style="color:${color};">${m.display}${subLine}</div>`;
  }

  function _grid(arr, isRank) {
    const mid = Math.ceil(arr.length / 2);
    const left = arr.slice(0, mid);
    const right = arr.slice(mid);
    let rows = '';
    for (let i = 0; i < Math.max(left.length, right.length); i++) {
      rows += _cells(left[i], isRank);
      rows += '<div class="am-vert-sep"></div>';
      rows += _cells(right[i], isRank);
    }
    return `<div class="adv-metrics-grid">${rows}</div>`;
  }

  const _sampleNote = qualification && qualification.note ? ' · ' + qualification.note : '';
  const rankNote = ranks && Object.keys(ranks).length
    ? '<div class="am-rank-note">Ranked among qualified players' + _sampleNote + '</div>'
    : '';

  // Annotate defs with keys from cfg by matching labels
  if (cfg) {
    const _labelToKey = {};
    for (const [k, spec] of Object.entries(cfg)) {
      if (spec.label) _labelToKey[spec.label] = k;
    }
    for (const def of defs) {
      if (!def.key && def.label && _labelToKey[def.label]) {
        def.key = _labelToKey[def.label];
      }
    }
  }

  // TRENDING placeholder: filled async by pmRenderTrendingSection once the
  // weekly series loads. Stays empty (no section) when there is no signal.
  let html = '<div id="pmTrendingSection"></div>' + rankNote;
  if (cfg && Object.keys(cfg).length) {
    // Group defs by category using cfg (best-effort -- unlabeled defs go to 'Other')
    const _CAT_ORDER = ['Value', 'General', 'Passing', 'Rushing', 'Receiving', 'Volume'];
    const _catGroups = {};
    const _uncategorized = [];
    for (const def of defs) {
      const key = def.key;
      const spec = key && cfg[key];
      const cat = (spec && spec.category) || def.cat || null;
      if (cat) { (_catGroups[cat] = _catGroups[cat] || []).push(def); }
      else { _uncategorized.push(def); }
    }
    const orderedCats = _CAT_ORDER.filter(c => _catGroups[c]);
    for (const [c] of Object.entries(_catGroups)) { if (!_CAT_ORDER.includes(c)) orderedCats.push(c); }
    if (_uncategorized.length) orderedCats.push('__other__');
    if (_catGroups['__other__']) _catGroups['__other__'] = _uncategorized;
    else if (_uncategorized.length) _catGroups['__other__'] = _uncategorized;
    for (const cat of orderedCats) {
      // Alphabetical within each category for predictable scanning.
      const group = (_catGroups[cat] || []).slice()
        .sort((a, b) => (a.label || '').localeCompare(b.label || ''));
      if (!group.length) continue;
      const catLabel = cat === '__other__' ? '' : cat;
      if (catLabel) html += '<div class="am-metrics-cat-head">' + catLabel + '</div>';
      // Basic/detail split, mirroring Compare: metrics whose config entry
      // flags `basic` (and defs with no config entry at all) stay visible;
      // the rest hide behind a per-category expander. Alphabetical order is
      // kept within each set (the group sort above carries into both).
      const basics = [], details = [];
      group.forEach(def => {
        const spec = def.key ? cfg[def.key] : null;
        if (!spec || spec.basic) basics.push(def);
        else details.push(def);
      });
      if (basics.length) html += _grid(basics, true);
      if (details.length) {
        html += '<button type="button" class="cmp-cat-toggle" aria-expanded="false" data-count="' + details.length + '" onclick="pmToggleAdvDetails(this)">Show ' + details.length + ' more</button>';
        html += '<div class="pm-adv-detail" hidden>' + _grid(details, true) + '</div>';
      }
    }
  } else {
    html += _grid(defs, true);
  }

  if (metricsData.as_of_date) {
    html += `<div style="font-size:11px;color:var(--text-muted);margin-top:10px;text-align:right;">As of ${metricsData.as_of_date}</div>`;
  }

  return html;
}

function toggleGameLogYear(arg) {
  // Resolve the header element. Accepts the clicked header (preferred - works
  // when duplicate year IDs exist, e.g. both players in the compare modal) or
  // a year string for backward compatibility.
  let header;
  if (typeof arg === 'string') {
    const toggle = document.getElementById(`toggle-${arg}`);
    header = toggle ? toggle.closest('.game-log-year-header') : null;
  } else {
    header = arg;
  }
  if (!header) return;

  const content = header.nextElementSibling;
  const toggle = header.querySelector('.game-log-year-toggle');
  if (!content || !toggle) return;

  // Toggle the collapsed class only; the CSS rotates the original arrow glyph.
  // (Swapping innerHTML to a Font Awesome icon here caused an inconsistent/red
  // arrow on iOS when the injected glyph fell back to a system font.)
  if (content.classList.contains('expanded')) {
    content.classList.remove('expanded');
    toggle.classList.add('collapsed');
    header.classList.add('closed');
    // A row collapsed after a mode flip shows the current mode's values.
    const mode = window._glAvgTot || 'avg';
    header.querySelectorAll('.ms b').forEach((b) => {
      b.textContent = mode === 'tot' ? b.dataset.tot : b.dataset.avg;
    });
  } else {
    content.classList.add('expanded');
    toggle.classList.remove('collapsed');
    header.classList.remove('closed');
  }
}

function closePlayerModal() {
  const options = arguments[0] || {};
  if (options.history !== false && history.state && history.state.brPlayerModal) {
    history.back();
    return;
  }
  _pmStopBoxLiveRefresh();
  _pmBoxGen += 1;
  if (!options.preserveNavigation) { _pmTeamNavHistory = []; _pmTeamRestore = null; }
  const overlay = document.querySelector('.player-modal-overlay');
  if (overlay) {
    overlay.dataset.closed = '1';
    if (overlay._pmRequestController) { try { overlay._pmRequestController.abort(); } catch (_) {} }
    const _return = overlay._pmReturnFocus;
    document.body.style.overflow = '';
    overlay.style.opacity = '0';
    if (options.immediate) overlay.remove();
    else setTimeout(() => overlay.remove(), 200);
    // Restore focus to whatever opened the modal (the clicked player row / chip),
    // so keyboard users are not dumped back at the top of the document.
    if (options.restoreFocus !== false && _return && typeof _return.focus === 'function') {
      try { _return.focus(); } catch (_) {}
    }
  }
  window.__brPlayerModal = null;
  if (typeof window.pmResumeVisibilityWarmup === 'function') setTimeout(window.pmResumeVisibilityWarmup, 0);
}

window.openPlayerModal = openPlayerModal;
window.closePlayerModal = closePlayerModal;
if (window.openPlayerModal) {
  try { delete window.openPlayerModal.__stub; } catch (_) { window.openPlayerModal.__stub = false; }
}

// Visibility warm-up scheduler. One instance follows #page-root and is replaced
// on soft navigation; its observer/timers never retain detached page trees.
(function () {
  'use strict';
  const DWELL_MS=500, MAX_ATTEMPTS=16, MAX_QUEUE=12, HOVER_MS=120, MAX_CONCURRENT=2;
  let state=null;
  function enabled(){
    if(window.__PLAYER_DETAILS_WARMUP_DISABLED===true||!window._isSignedIn||!window.pmPlayerDetails)return false;
    const c=navigator.connection||navigator.mozConnection||navigator.webkitConnection;
    return !(c&&(c.saveData||/^(slow-2g|2g)$/.test(c.effectiveType||'')));
  }
  function hidden(el){return !el.isConnected||!!el.closest('.player-modal-overlay,[hidden],.collapsed,[aria-hidden="true"]')||el.getClientRects().length===0;}
  function info(el){
    const id=String(el.dataset.pmWarmId||el.dataset.playerId||el.dataset.pid||'').trim();
    if(!id||id==='0'||el.dataset.pmProspectOnly==='1'||el.dataset.position==='PICK'||/^(pick|draft|prospect)[:_-]/i.test(id))return null;
    const opts={speculative:true};
    if(el.dataset.pmWarmTab==='live')opts.tab='live';
    return {id:id,opts:opts,key:window.pmPlayerDetails.descriptor(id,opts).key};
  }
  function paused(){return !enabled()||document.hidden||navigator.onLine===false||document.getElementById('dashboardLoadingOverlay')?.style.display==='flex'||document.querySelector('.player-modal-overlay');}
  function pump(s){
    // Up to MAX_CONCURRENT speculative loads in flight (the server-side
    // warm semaphores stay the binding cap; this only widens the client
    // pump), up to MAX_ATTEMPTS per page view.
    if(s!==state||paused())return;
    while(s.running<MAX_CONCURRENT&&s.attempts<MAX_ATTEMPTS){
      let started=false;
      while(s.queue.length){
        const x=s.queue.shift();s.queued.delete(x.key);
        if(x.el&&!hidden(x.el)){s.running++;s.attempts++;started=true;try{if(typeof _pmEarlyResponseFetch==='function'&&typeof _pmRecentFormUrl==='function')_pmEarlyResponseFetch(_pmRecentFormUrl(x.id,x.opts&&x.opts.season));}catch(_){}window.pmPlayerDetails.load(x.id,x.opts).catch(()=>{}).finally(()=>{s.running--;setTimeout(()=>pump(s),0);});break;
        }
      }
      if(!started)return;
    }
  }
  function enqueue(s,el){
    const x=info(el);if(!x||s.seen.has(x.key)||s.queued.has(x.key)||s.attempts>=MAX_ATTEMPTS||s.queue.length>=MAX_QUEUE)return;
    x.el=el;s.seen.add(x.key);s.queued.add(x.key);s.queue.push(x);pump(s);
  }
  function candidates(root){return root.querySelectorAll('[data-player-id], [data-pm-warm-id], .watchlist-nav-item[data-pid], .wl-alert-item[data-pid], .wl-page-row[data-pid], .rz-player-row[data-pid], .rz-mt-row[data-pid], .rz-pl-tile[data-pid], .rz-top-row[data-pid], .rz-event[data-pid]');}
  function teardown(){
    if(!state)return;
    state.io?.disconnect();state.mo?.disconnect();state.abort?.abort();
    state.timers.forEach(clearTimeout);state.hoverTimers.forEach(clearTimeout);
    state.queue.length=0;state.queued.clear();state.seen.clear();state=null;
  }
  function init(root){
    root=root&&root.querySelectorAll?root:document;teardown();
    if(!enabled()||typeof IntersectionObserver==='undefined')return;
    const s=state={root:root,queue:[],queued:new Set(),seen:new Set(),timers:new Map(),hoverTimers:new Map(),attempts:0,running:0,abort:typeof AbortController!=='undefined'?new AbortController():null};
    s.io=new IntersectionObserver(entries=>entries.forEach(e=>{
      const old=s.timers.get(e.target);if(old){clearTimeout(old);s.timers.delete(e.target);}
      if(e.isIntersecting&&e.intersectionRatio>=.25&&!hidden(e.target))s.timers.set(e.target,setTimeout(()=>{s.timers.delete(e.target);if(state===s&&!hidden(e.target))enqueue(s,e.target);},DWELL_MS));
      else {const x=info(e.target);if(x&&s.queued.has(x.key)){s.queue=s.queue.filter(q=>q.key!==x.key);s.queued.delete(x.key);}}
    }),{threshold:[.25],rootMargin:'0px'});
    function observe(n){if(n.nodeType!==1)return;if(n.matches&&info(n))s.io.observe(n);if(n.querySelectorAll)candidates(n).forEach(el=>{if(info(el))s.io.observe(el);});}
    function forgetOne(el){
      s.io.unobserve(el);const timer=s.timers.get(el),hover=s.hoverTimers.get(el);
      if(timer)clearTimeout(timer);if(hover)clearTimeout(hover);
      s.timers.delete(el);s.hoverTimers.delete(el);
      const x=info(el);if(x&&s.queued.has(x.key)){s.queue=s.queue.filter(q=>q.key!==x.key);s.queued.delete(x.key);}
    }
    function forget(n){if(n.nodeType!==1)return;if(n.matches&&info(n))forgetOne(n);if(n.querySelectorAll)candidates(n).forEach(forgetOne);}
    candidates(root).forEach(el=>{if(info(el))s.io.observe(el);});
    s.mo=new MutationObserver(ms=>ms.forEach(m=>{m.addedNodes.forEach(observe);m.removedNodes.forEach(forget);}));s.mo.observe(root,{childList:true,subtree:true});
    const targetSelector='[data-player-id],[data-pm-warm-id],.watchlist-nav-item[data-pid],.wl-alert-item[data-pid],.wl-page-row[data-pid],.rz-player-row[data-pid],.rz-event[data-pid]';
    const listenerOpts=s.abort?{signal:s.abort.signal}:false;
    root.addEventListener('pointerover',e=>{const el=e.target.closest?.(targetSelector);if(!el||!root.contains(el))return;const prior=s.hoverTimers.get(el);if(prior)clearTimeout(prior);const t=setTimeout(()=>{s.hoverTimers.delete(el);enqueue(s,el);},HOVER_MS);s.hoverTimers.set(el,t);},listenerOpts);
    root.addEventListener('pointerout',e=>{const el=e.target.closest?.(targetSelector);if(!el||el.contains(e.relatedTarget))return;const t=s.hoverTimers.get(el);if(t)clearTimeout(t);s.hoverTimers.delete(el);},listenerOpts);
    root.addEventListener('focusin',e=>{const el=e.target.closest?.('[data-player-id],[data-pm-warm-id]');if(el)enqueue(s,el);},listenerOpts);
    document.addEventListener('visibilitychange',()=>pump(s),listenerOpts);window.addEventListener('online',()=>pump(s),listenerOpts);
  }
  window.pmPromotePlayerWarmup=function(id,opts){
    if(!state)return;const key=window.pmPlayerDetails.descriptor(id,opts||{}).key;
    state.queue=state.queue.filter(x=>x.key!==key);state.queued.delete(key);
  };
  window.pmInitVisibilityWarmup=init;window.pmStopVisibilityWarmup=teardown;window.pmResumeVisibilityWarmup=function(){if(state)pump(state);};
  // The feature bundle usually arrives after initPageRoot's first pass.
  const start=()=>{const root=document.getElementById('page-root')||document;const run=()=>{if(root.isConnected)init(root);};if(window.requestIdleCallback)requestIdleCallback(run,{timeout:1500});else setTimeout(run,250);};
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',start,{once:true});else start();
})();
