// BR ScoreZone live-scoreboard module -- extracted from app.js so it only loads
// on the ScoreZone page (gated server-side via page_scorezone). Runs deferred,
// after app.js, so the shared helpers it relies on (window.openPlayerModal,
// window._rzBuildLiveHtml, window._rzSyncTabLive) and window.__rz__ are ready.
// The IIFE still self-guards on #rz-root, so including it elsewhere is a no-op.

// ── BR ScoreZone ────────────────────────────────────────────────────────────────
(function () {
  var root = document.getElementById('rz-root');
  if (!root) return;

  var _state    = window.__rz__ || {};
  var _feed     = [];
  var _shownFeedIds = new Set();
  var _shownFeedIdsByScope = { league: new Set(), user: new Set() };
  // Rendering intent is explicit. Canonical feed order is computed before any
  // of these presentation-only modes are applied.
  var _animationMode = 'bulk'; // live | bulk | none
  // Game whose TD arrived inside a multi-play (bulk) poll: the board
  // still celebrates that TD play (app.js multi-play branch), while
  // everything else in the poll bulk-renders as before.
  var _fbTdBulkGame = null;
  var _animationNewIds = new Set();
  var _scopeJustSwitched = false;
  var _prevStats = {};
  var _prevPts   = {};
  var _countdown = 15;
  var _timer     = null;
  var _playerCache = {};
  var _isDemo   = !!_state.is_demo;
  // Shell-first page: the server sent identity only (no snapshot), so the
  // first payload arrives via the boot fetch below. A shell must never be
  // treated as data: not cached as last-good, not stamped as fresh.
  var _isShell  = !!_state.shell;
  var _demoT    = parseFloat(_state.demo_t || 150);
  var _scope    = _state.scope || 'league';
  var _filters  = { nfl: 'all', rostered: 'all', pos: 'all', stat: 'all' };
  var _nflTouched = false; // true once the viewer manually taps a game pill (incl. 'all'); auto single-live default never overrides it
  var _fbMountGid = null; // game id whose field board last rendered as a mount; a changed selection re-mounts (backload animation)
  var _filterOpen  = false;
  var _myTeamOnly  = false;
  var _bigPlaysOnly = false; // TD or >=4 fantasy pts
  var _momentsCollapsed = false; // Moments rail starts expanded; the viewer can collapse it (persisted per league+scope)
  var _heroMid    = null;
  var _heroTouched = false; // true once the viewer explicitly picks/clears the hero matchup
  // Strip arrow-scroll targets, one per horizontal strip (hero matchups,
  // NFL games). An arrow click records its destination here so a live poll
  // that replaces the strip node mid-animation restores the TARGET, not
  // the scrollLeft captured when the refresh started. Cleared once the
  // strip reaches the target, expires, or the viewer scrolls manually.
  var _heroStripScroll = { targetLeft: null, at: 0 };
  var _gameStripScroll = { targetLeft: null, at: 0 };
  var _settingsOpen = false; // compact-header Settings popover visibility
  var _seenPlayIds = new Set(); // live / demo play ids already in the feed
  var _seenContributions = new Set(); // contribution keys (play + pid) for deduping
  var _pbpGames = {}; // game_id → true once we have real PBP for that game
  var _pbpHistory = []; // full PBP contribution history (not capped)
  var _playGroupsByKey = {}; // canonical play groups: nflPlayKey → {contributionsByKey, primaryEvent, playState}
  var _kickEventsByKey = {}; // synthetic punt/kickoff events: nflPlayKey → {sig, event} (transitions + special cards with no player rows)
  var _openClipKey = null; // playId of the TD clip embed currently open (one at a time)
  var _openClipSurface = null; // surface that owns the open clip: 'feed' | 'rail'
  var _railCloseTimer = null; // pending cleanup for a shrinking rail card
  var _railAnimSeq = 0; // token guarding a grow's settle cleanup
  var _contributionsByKey = {}; // global contribution storage: contribKey → contribution (for revisions)
  var _alertsArmed = false; // suppress TD beep/push until the first hydration seeds the feed
  var _slideDir   = 'none';
  var _feedPage   = 0;
  var _prevMatchupPts = {};
  var _flashRids  = new Set();
  var _lastPollFailed = false;
  var _hadInteraction = false;
  // TD-alerts CTA dismissal is scoped per league + day (via _prefsKey) and
  // expires overnight: the old 'rz-notif-dismissed' flag was permanent and
  // global, so one tap years ago silenced the bar in every league forever.
  function _notifDismissKey() {
    var d = new Date();
    var day = d.getFullYear() + '-' + String(d.getMonth() + 1).padStart(2, '0') + '-' + String(d.getDate()).padStart(2, '0');
    return _prefsKey('notif-dismissed') + ':' + day;
  }
  function _notifDismissed() {
    try { return !!(localStorage && localStorage.getItem(_notifDismissKey())); } catch (_) { return false; }
  }
  // Real device-push readiness (async): 'granted' (permission + live
  // PushSubscription), 'granted-unsubscribed' (permission but no subscription
  // yet), 'default' (undecided), 'denied', 'unsupported', or null (unknown).
  // Notification.permission alone is NOT sufficient for push with the tab closed
  // -- a registered PushSubscription is -- so the CTA reflects this real state.
  var _pushState = null;
  function _refreshPushState() {
    try {
      if (typeof window.brPushStatus !== 'function') { _pushState = null; return; }
      window.brPushStatus().then(function(s) {
        if (s !== _pushState) { _pushState = s; _render(); }
      }).catch(function() {});
    } catch (_) {}
  }
  var _notifHistory = (function() {
    try { return JSON.parse(localStorage.getItem('rz-notif-history') || '[]'); } catch (_) { return []; }
  }());
  var _historyOpen = false;
  var _unreadCount = 0;
  // Deterministic alert identity → already-fired, so the same TD / injury /
  // lead-change / milestone never re-alerts on a later poll or a play revision.
  // Seeded from persisted history so a reload doesn't replay old alerts.
  var _alertedKeys = (function() {
    var s = new Set();
    try {
      _notifHistory.forEach(function(h) { if (h && h.key) s.add(h.key); });
    } catch (_) {}
    return s;
  }());
  var _milestonesSeen = {};
  var _prevInjury = {};
  var _prevLeader = {}; // matchup_id → leading roster_id (for lead-change events)
  var _scoreDelta = { me: 0, opp: 0 }; // pts gained since last poll (for hero card)
  var _loadingScope = false; // true while awaiting the first fetch after a scope switch
  // My Leagues can render matchup cards progressively, but its Plays feed is
  // only reconciled after every league slice arrives. Keep that feed in an
  // explicit loading state instead of briefly presenting an empty-state message.
  var _loadingPlays = false;
  var _mlNames  = [];        // My Leagues: league display names by portfolio index
  var _mlLoaded = null;      // My Leagues: Set of portfolio indices whose card has arrived (null = not streaming)
  var _mlFailed = null;      // My Leagues: Set of portfolio indices that failed to load
  var _scopeLoadError = null; // explicit first-load failure; never leave skeletons forever
  var _lastSuccessAt = null;
  var _pendingNewPlays = 0;
  var _streaming = false;    // true while a progressive My Leagues stream is in flight
  var _streamGen = 0;        // bumped on every scope switch so a stale stream/poll can abort
  // ── Request lifecycle ──────────────────────────────────────────────────────
  // Scope-generation checks alone cannot order two requests within the SAME
  // scope. Every _refresh()/_refreshUserStream() call claims a monotonically
  // increasing sequence id; only the current owner (matching seq AND gen AND
  // scope) may apply a response, reset controls, or clear the streaming/loading
  // flags. The in-flight request exposes its AbortController so a scope switch
  // or a manual refresh can cancel a stalled/active request and start clean.
  var _reqSeq   = 0;         // last-claimed request id; the highest is the owner
  var _inflight = null;      // { seq, gen, scope, controller } owning the network, or null
  var _lastDataAt = null;    // wall-clock of the last APPLIED upstream snapshot (true data
                             // freshness) -- distinct from _lastSuccessAt (a poll that merely
                             // completed, which may carry an error payload or restore last-good).
  var _lastCollectAt = null; // the DATA's own clock: the server collect time (payload
                             // updated_at) of the last applied snapshot. The stale badge
                             // ages THIS, never the poll's completion time, and a 304
                             // (content unchanged) must not advance it.
  var _visListenersWired = false; // guard so resume-on-visible listeners are wired only once
  // Every network request is bounded. The server's live budget is roughly a
  // ~12s scoreboard fetch plus a couple of short box-score calls, so the client
  // deadline sits just above that and stays armed through response-body reads
  // and JSON parsing (a slow body used to hang forever because the old timeout
  // was cleared the moment fetch() returned headers). A stream additionally has
  // an inactivity timeout so a feed that stalls between chunks cannot pin
  // _streaming true and disable refresh/polling indefinitely.
  // Stale-badge threshold: the badge means the DATA path is behind, not that
  // one poll hiccuped. The server collect cache rebuilds every ~60s and the
  // store poller collects every ~60s, so healthy data is never older than
  // ~2 minutes; 180s sits comfortably above that cadence and matches the
  // server-side store_stale threshold (STALE_THRESHOLD_S in
  // utils/scorezone_store.py), so client and server agree on "stale".
  var _STALE_BADGE_MS = 180000;
  var _RZ_FETCH_DEADLINE_MS  = 25000; // single league / aggregate user fetch
  var _RZ_STREAM_DEADLINE_MS = 90000; // whole My Leagues portfolio stream (up to 12 leagues)
  var _RZ_STREAM_IDLE_MS     = 20000; // no stream chunk for this long -> treat as stalled
  // Off-day visit reconcile: only re-fetch when the injected snapshot is older
  // than this (15 min). Game days always reconcile; a fresh off-day server
  // render costs zero extra requests.
  var _VISIT_RECONCILE_STALE_MS = 900000;
  // Last-good payload per scope so My Leagues → This League never paints
  // portfolio (cross-league) data under the league-scoped chrome.
  var _scopeCache = { league: null, user: null };
  // Server ETag per scope for conditional scorezone-data polls. When the
  // server's collect hasn't changed it answers 304 and the client keeps its
  // state, skipping the ~1MB download + re-parse on every 15s poll.
  var _rzEtagByScope = { league: null, user: null };
  // Canonical PBP is durable and scope-local. Payload caching alone is not
  // enough: an empty/partial poll must not discard already reconciled plays.
  var _scopeRuntime = { league: null, user: null };
  if (_state && !_isShell && Object.keys(_state).length) {
    _scopeCache[_state.scope || 'league'] = _state;
    // Seed the conditional-poll ETag from the server render: the embedded
    // snapshot is the exact payload this ETag names, so the first poll
    // (including the 250ms visit reconcile) sends If-None-Match and an
    // unchanged collect answers 304 instead of re-downloading the ~1MB
    // body the page already has. Demo renders stamp no ETag (and demo
    // polls skip conditional headers anyway).
    if (window.__rz_etag__) _rzEtagByScope[_state.scope || 'league'] = window.__rz_etag__;
  }

  function _prefsKey(kind) {
    var plat = _state.platform || 'x';
    var lid = _state.league_id || 'x';
    return 'rz-' + kind + ':' + plat + ':' + lid + ':' + _scope;
  }
  function _loadPrefs() {
    if (_isDemo) return;
    try {
      var h = localStorage.getItem(_prefsKey('hero-mid'));
      if (h !== null && h !== '') { _heroMid = h; _heroTouched = true; }
      var mt = localStorage.getItem(_prefsKey('my-team'));
      if (mt === '1') _myTeamOnly = true;
      if (mt === '0') _myTeamOnly = false;
      var bp = localStorage.getItem(_prefsKey('big-only'));
      if (bp === '1') _bigPlaysOnly = true;
      if (bp === '0') _bigPlaysOnly = false;
      var mc = localStorage.getItem(_prefsKey('moments-collapsed'));
      if (mc === '1') _momentsCollapsed = true;
      if (mc === '0') _momentsCollapsed = false;
    } catch (_) {}
  }
  function _savePrefs() {
    if (_isDemo) return;
    try {
      if (_heroTouched) {
        if (_heroMid) localStorage.setItem(_prefsKey('hero-mid'), String(_heroMid));
        else localStorage.removeItem(_prefsKey('hero-mid'));
      }
      localStorage.setItem(_prefsKey('my-team'), _myTeamOnly ? '1' : '0');
      localStorage.setItem(_prefsKey('big-only'), _bigPlaysOnly ? '1' : '0');
      localStorage.setItem(_prefsKey('moments-collapsed'), _momentsCollapsed ? '1' : '0');
    } catch (_) {}
  }

  document.addEventListener('click', function() { _hadInteraction = true; }, { once: true });

  // Keyboard activation for the Moments rail cards (role=button): Enter
  // / Space on the focused card toggles its clip, same as a tap. Inner
  // controls (the grown card's X button) keep their native behaviour.
  root.addEventListener('keydown', function(e) {
    if (e.key !== 'Enter' && e.key !== ' ' && e.key !== 'Spacebar') return;
    var t = e.target;
    if (!t || !t.classList || !t.classList.contains('rz-moment-card')) return;
    e.preventDefault();
    _toggleRailCard(t);
  });

  // Keep player-modal wiring in one delegated handler. ScoreZone replaces most of
  // its DOM on every render; attaching another listener to each rendered row as
  // well as this delegate opens two overlays from a single click (most visibly
  // on the Top Scorers rows and position-leader tiles).
  root.addEventListener('click', function(e) {
    var target = e.target;
    // TD clip Watch/Close on feed cards. Delegated for the same reason as
    // the box score button, and handled BEFORE the data-pid walk below so a
    // tap on Watch never opens the player modal for the card's player.
    var clipBtn = target && target.closest ? target.closest('[data-clip-toggle]') : null;
    if (clipBtn && root.contains(clipBtn)) {
      _toggleClip(clipBtn);
      e.stopPropagation();
      return;
    }
    // Moments section toggle: the rail's header collapses/expands the
    // rail in place. Only the moments wrap is rebuilt (from the state
    // var, which the next poll re-render also reads); nothing else on
    // the page is touched. Collapsing with a rail clip open closes
    // that clip first so no grown card is stranded in a hidden rail.
    var momentsToggle = target && target.closest ? target.closest('[data-moments-toggle]') : null;
    if (momentsToggle && root.contains(momentsToggle)) {
      _momentsCollapsed = !_momentsCollapsed;
      _savePrefs();
      if (_momentsCollapsed && _openClipSurface === 'rail') _closeRailClip();
      var momentsWrap = momentsToggle.closest ? momentsToggle.closest('.rz-moments-rail-wrap') : null;
      if (momentsWrap) {
        var freshMoments = _momentsRailHtml();
        if (freshMoments) {
          var momentsHolder = document.createElement('div');
          momentsHolder.innerHTML = freshMoments;
          if (momentsHolder.firstChild) momentsWrap.replaceWith(momentsHolder.firstChild);
        } else {
          momentsWrap.remove();
        }
      }
      e.stopPropagation();
      return;
    }
    // Moments rail: the whole card is the tap target (see
    // _toggleRailCard). The grown card's X button closes it; both are
    // handled here, before the data-pid walk. The X sits inside the
    // card, so it is checked first.
    var railClose = target && target.closest ? target.closest('[data-rail-close]') : null;
    if (railClose && root.contains(railClose)) {
      _closeRailClip();
      e.stopPropagation();
      return;
    }
    // Taps inside an open clip panel belong to the video itself (play,
    // pause, seek, fullscreen); they must never fall through to the
    // data-pid walk that opens the player modal for the card's player.
    var clipPanel = target && target.closest ? target.closest('.rz-clip-panel') : null;
    if (clipPanel && root.contains(clipPanel)) {
      return;
    }
    var railCard = target && target.closest ? target.closest('[data-rail-card]') : null;
    if (railCard && root.contains(railCard)) {
      _toggleRailCard(railCard);
      e.stopPropagation();
      return;
    }
    // Box score button on the filtered-game board. Delegated because the board
    // re-renders on every poll; the sheet itself mounts on document.body so a
    // re-render never destroys an open sheet.
    var bsBtn = target && target.closest ? target.closest('[data-boxscore-game]') : null;
    if (bsBtn && root.contains(bsBtn)) {
      _openBoxScore(bsBtn.getAttribute('data-boxscore-game'));
      e.stopPropagation();
      return;
    }
    // On Deck strip arrow: scrolls the chip row inside its own wrapper.
    var odBtn = target && target.closest ? target.closest('[data-ondeck-next]') : null;
    if (odBtn && root.contains(odBtn)) {
      var strip = odBtn.parentElement ? odBtn.parentElement.querySelector('.rz-ondeck-strip') : null;
      if (strip) strip.scrollBy({ left: 180, behavior: 'smooth' });
      e.stopPropagation();
      return;
    }
    // Walk up to find element with data-pid
    while (target && target !== root) {
      if (target.dataset && target.dataset.pid) {
        // Skip if it's a player-pts element (just displays score)
        if (target.classList.contains('rz-player-pts')) {
          target = target.parentElement;
          continue;
        }
        var pid = target.dataset.pid;
        if (pid && pid !== '0' && window.openPlayerModal) {
          window.openPlayerModal(pid, _name(pid), { tab: 'live' });
          e.stopPropagation();
          return;
        }
      }
      target = target.parentElement;
    }
  });

  function _playTDBeep() {
    if (!_hadInteraction) return;
    try {
      var ctx = new (window.AudioContext || window.webkitAudioContext)();
      var osc = ctx.createOscillator();
      var gain = ctx.createGain();
      osc.connect(gain); gain.connect(ctx.destination);
      osc.frequency.value = 880;
      osc.type = 'sine';
      gain.gain.setValueAtTime(0.18, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.35);
      osc.start(ctx.currentTime);
      osc.stop(ctx.currentTime + 0.35);
      // second note
      setTimeout(function() {
        try {
          var o2 = ctx.createOscillator(), g2 = ctx.createGain();
          o2.connect(g2); g2.connect(ctx.destination);
          o2.frequency.value = 1100; o2.type = 'sine';
          g2.gain.setValueAtTime(0.12, ctx.currentTime);
          g2.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.25);
          o2.start(ctx.currentTime); o2.stop(ctx.currentTime + 0.25);
        } catch (_) {}
      }, 160);
    } catch (_) {}
  }

  // Viewer ownership is part of the ScoreZone payload, not page-global state.
  // In particular, My Leagues roster ids are namespaced by portfolio index
  // (for example, "0:1" and "1:1") and must never be reduced to their local
  // roster id. Keep this contract scope-specific so a cache or stream from one
  // scope cannot identify teams in the other scope.
  function _myRidSet(data, scope) {
    data = data || {};
    scope = scope || data.scope || _scope;
    var ids;
    if (scope === 'user') {
      // User scope deliberately does not fall back to viewer_roster_id: the
      // complete list is the canonical identity for the portfolio.
      ids = Array.isArray(data.viewer_roster_ids) ? data.viewer_roster_ids : [];
    } else {
      ids = Array.isArray(data.viewer_roster_ids) && data.viewer_roster_ids.length
        ? data.viewer_roster_ids
        : (data.viewer_roster_id ? [data.viewer_roster_id] : []);
    }
    return new Set(ids.filter(function(id) {
      return id !== null && id !== undefined && id !== '';
    }).map(String));
  }
  var _myRids = _myRidSet(_state);

  // All canonical ScoreZone state replacement goes through this helper.  This
  // makes _myRids an exact snapshot of the active payload, including cached
  // scope restoration and progressive My Leagues slices.
  function _setState(data) {
    _state = data || {};
    _myRids = _myRidSet(_state, _scope);
    // typeof-guard: always defined in production, but _setState is also
    // exercised standalone by node harnesses that extract it in isolation.
    if (typeof _applyGameLink === 'function') _applyGameLink();
    if (typeof _applySingleLiveDefault === 'function') _applySingleLiveDefault();
  }

  // Deep link from the matchup drive bar (and any future surface):
  // /<platform>/<season>/<league>/scorezone?game=<game_id> lands focused on
  // that NFL game -- the same selection a tap on its game pill makes
  // (_filters.nfl: the game's board opens, the feed filters to it, the pill
  // renders selected and is scrolled into view by _wireGameStrip). The param
  // is read LAZILY, not at script eval: a soft-nav swap re-runs this script
  // before history.pushState publishes the new URL, so the param is only
  // reliable once data starts landing. One-shot: the first state that
  // actually carries games consumes it (hit or miss), so later polls and
  // scope switches never re-force the filter over the viewer.
  var _gameLinkDone = false;
  function _applyGameLink() {
    if (_gameLinkDone) return;
    var want = null;
    try { want = new URLSearchParams(window.location.search).get('game'); } catch (_) {}
    if (!want) return;
    var opts = _nflMatchupOptions();
    if (!opts.length) return; // games not loaded yet; a later state retries
    _gameLinkDone = true;
    var hit = null;
    for (var i = 0; i < opts.length; i++) { if (opts[i].id === want) { hit = opts[i]; break; } }
    if (!hit) {
      // The same matchup can arrive under two game_ids (e.g. a live "WSH @
      // PHI" and a pregame "WAS @ PHI"); the pill list collapses them to one
      // canonical row, so fall back to matching the canonical team pair.
      var info = _nflGameInfo(want) || (_state.games || {})[want] || null;
      if (info && info.away && info.home) {
        var key = [_canonTeam(info.away), _canonTeam(info.home)].sort().join('@');
        for (var j = 0; j < opts.length; j++) {
          if ([_canonTeam(opts[j].away), _canonTeam(opts[j].home)].sort().join('@') === key) { hit = opts[j]; break; }
        }
      }
    }
    if (hit) _filters.nfl = hit.id;
  }

  // A poll without the identity fields is incomplete, not evidence that the
  // viewer owns an arbitrary team. Retain this scope's last-good payload in
  // that case; an explicit empty value remains valid and renders as viewer
  // unavailable.
  function _hasViewerIdentityFields(data, scope) {
    if (!data || typeof data !== 'object') return false;
    if (scope === 'user') {
      return Object.prototype.hasOwnProperty.call(data, 'viewer_roster_ids');
    }
    return Object.prototype.hasOwnProperty.call(data, 'viewer_roster_ids')
      || Object.prototype.hasOwnProperty.call(data, 'viewer_roster_id');
  }

  function _heroMatchupPids() {
    if (!_heroMid) return null;
    var pids = new Set();
    if (_scope === 'league') {
      (_state.matchups || []).forEach(function(m) {
        if (String(m.matchup_id) === _heroMid) {
          (m.starters || []).forEach(function(p) { pids.add(p); });
          (m.players  || []).forEach(function(p) { pids.add(p); });
        }
      });
    } else {
      var myM = (_state.matchups || []).find(function(m) { return String(m.roster_id) === _heroMid; });
      if (myM) {
        var mid = String(myM.matchup_id);
        (_state.matchups || []).forEach(function(m) {
          if (String(m.matchup_id) === mid) {
            (m.starters || []).forEach(function(p) { pids.add(p); });
            (m.players  || []).forEach(function(p) { pids.add(p); });
          }
        });
      }
    }
    return pids.size ? pids : null;
  }

  // The ScoreZone feed and game strip are NFL-wide: they surface plays from every
  // tracked game, not just the games featuring the viewer's starters. So "live"
  // must mean *any* tracked NFL game is in progress. Keying it to the viewer's
  // own starters let the poll cadence fall back to the idle interval (up to 5
  // min) the moment those players' games went final, freezing the feed while
  // other games were still playing. Games/player_info are the authority here.
  function _anyLive() {
    var games = _state.games || {};
    var gids = Object.keys(games);
    for (var i = 0; i < gids.length; i++) {
      var norm = _normGameStatus(games[gids[i]]);
      if (norm === 'live' || norm === 'halftime') return true;
    }
    var info = _state.player_info || {};
    var pids = Object.keys(info);
    for (var j = 0; j < pids.length; j++) {
      if (String((info[pids[j]] || {}).game_code || '') === '1') return true;
    }
    return false;
  }

  // Primetime default: when exactly ONE NFL game is live (or at halftime),
  // there is only one game to watch, so land on it instead of 'all' -- the
  // 'all' view has no field board (_renderNflBoard returns '' for 'all').
  // Fires only while the viewer is still on 'all' and has never manually
  // tapped a game pill in this scope (_nflTouched); a manual pick (incl.
  // tapping 'all') wins for the rest of the scope. Idempotent: a no-op when
  // the sole live game is already selected, and it never bounces a selection
  // back to 'all' when that game goes final. Skipped while a scope load or
  // a progressive My Leagues stream is still in flight, so a partial slate
  // (which may only momentarily show one live game) cannot lock a pick in.
  function _soleLiveGameId() {
    var liveIds = [];
    var opts = _nflMatchupOptions();
    for (var i = 0; i < opts.length; i++) {
      var o = opts[i];
      var g = (_state.games || {})[o.id]
        || (typeof _nflGameInfoUncached === 'function' ? _nflGameInfoUncached(o.id) : null)
        || o;
      var norm = _normGameStatus(g);
      if (norm === 'live' || norm === 'halftime') liveIds.push(o.id);
    }
    return liveIds.length === 1 ? liveIds[0] : null;
  }

  function _applySingleLiveDefault() {
    if (_nflTouched) return false;
    if (typeof _loadingScope !== 'undefined' && _loadingScope) return false;
    if (typeof _streaming !== 'undefined' && _streaming) return false;
    if (_filters.nfl !== 'all') return false;
    var soleLiveId = _soleLiveGameId();
    if (!soleLiveId) return false;
    if (_filters.nfl === soleLiveId) return false;
    _filters.nfl = soleLiveId;
    _feedPage = 0;
    return true;
  }

  function _matchupIsLive(matchups) {
    var live = false;
    (matchups || []).forEach(function(m) {
      if (!m) return;
      (m.starters || []).forEach(function(pid) { if (_gameStatus(pid).type === 'live') live = true; });
    });
    return live;
  }

  // Resolve the two sides of the focused hero card. This League heroes can be
  // any matchup; My Leagues heroes are a viewer roster id.
  function _focusedPair() {
    // Without a current-state viewer identity, no hero side may be labelled or
    // scored as "Me". In particular, do not make the first roster in a pair a
    // surrogate viewer merely because a partial response omitted identity.
    if (!_myRids.size) return null;
    var mine = _myMatchups();
    if (!_heroMid) {
      var m0 = mine[0];
      return m0 ? { mine: m0, opp: _oppOf(m0), isMine: true } : null;
    }
    if (_scope === 'user') {
      var focused = mine.find(function(m) { return String(m.roster_id) === _heroMid; });
      if (!focused) return mine[0] ? { mine: mine[0], opp: _oppOf(mine[0]), isMine: true } : null;
      return { mine: focused, opp: _oppOf(focused), isMine: true };
    }
    var pair = (_state.matchups || []).filter(function(m) { return String(m.matchup_id) === _heroMid; });
    if (!pair.length) {
      var m1 = mine[0];
      return m1 ? { mine: m1, opp: _oppOf(m1), isMine: true } : null;
    }
    var mineSide = pair.find(function(m) { return _isMyRid(m.roster_id); }) || pair[0];
    var oppSide = pair.find(function(m) { return String(m.roster_id) !== String(mineSide.roster_id); }) || null;
    return { mine: mineSide, opp: oppSide, isMine: !!_isMyRid(mineSide.roster_id) };
  }

  function _syncScopeUrl() {
    try {
      var url = new URL(window.location.href);
      if (_scope === 'user') url.searchParams.set('scope', 'user');
      else url.searchParams.delete('scope');
      window.history.replaceState({}, '', url.pathname + url.search + url.hash);
    } catch (_) {}
  }

  // True when a not-yet-started game in this view kicks off within `mins`
  // minutes. player_info is already scoped to the fetched matchups, so this
  // only counts games that involve players on screen.
  function _kickoffWithin(mins) {
    var now = Date.now() / 1000;
    var horizon = now + mins * 60;
    return Object.keys(_state.player_info || {}).some(function(pid) {
      var p = _state.player_info[pid] || {};
      if (String(p.game_code || '0') !== '0') return false; // upcoming games only
      var ep = parseFloat(p.game_time_epoch || 0);
      return ep > 0 && ep <= horizon;
    });
  }

  // The window where ScoreZone presents its "live" look: a game actually in
  // progress, or the hour before the next kickoff. Used for the page-level
  // status chip (per-game badges stay accurate -- PRE until their own kickoff).
  function _liveWindow() {
    if (_anyLive()) return { on: true, live: true };
    if (_isDemo) return { on: true, live: true };
    if (_kickoffWithin(60)) return { on: true, live: false };
    return { on: false, live: false };
  }

  // Header status chip: "LIVE" once a game is in progress, "PREGAME" in the
  // hour before kickoff, nothing otherwise. Same pulsing dot in both states.
  function _statusChipHtml() {
    var w = _liveWindow();
    if (!w.on) return '';
    var cls = w.live ? 'rz-live-chip' : 'rz-live-chip rz-pregame-chip';
    return '<span class="' + cls + '"><span class="rz-nav-dot"></span>' + (w.live ? 'LIVE' : 'PREGAME') + '</span>';
  }

  function _fmtKickoff(ep) {
    var d = new Date(ep * 1000);
    if (isNaN(d.getTime())) return 'Upcoming';
    var day = d.toLocaleDateString([], { weekday: 'short' });
    var time = d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    return day + ' ' + time;
  }

  function _fmt(n) {
    if (n == null || n === '') return '0.0';
    return parseFloat(n).toFixed(1);
  }
  // ScoreZone-specific fantasy-point formatters that preserve precision
  // Preserve meaningful hundredths, strip unnecessary trailing zeros
  // Examples: 0.04→"0.04", 1.04→"1.04", 1.1→"1.1", 6→"6", 8.44→"8.44"
  function _fmtFantasyPrecise(n) {
    if (n == null || n === '') return '0';
    var val = parseFloat(n);
    if (isNaN(val)) return '0';
    // Round to hundredths to avoid floating-point artifacts
    var rounded = Math.round(val * 100) / 100;
    // Format with 2 decimals, then strip unnecessary trailing zeros
    var s = rounded.toFixed(2);
    // Remove trailing zeros after decimal: "1.00"→"1", "1.10"→"1.1", "1.04"→"1.04"
    s = s.replace(/\.?0+$/, '');
    return s;
  }
  function _fmtFantasyDelta(n) {
    return _fmtFantasyPrecise(n);
  }
  function _fmtFantasyTotal(n) {
    return _fmtFantasyPrecise(n);
  }
  function _fmtTimer(n) {
    n = Math.max(0, Math.round(n));
    return n >= 120 ? Math.round(n / 60) + 'm' : n + 's';
  }
  function _name(pid) { return ((_state.player_info || {})[pid] || {}).name || pid; }
  // Last token of a display name, ignoring generational suffixes so
  // "Kenneth Walker III" shortens to "Walker", not "III".
  function _shortName(full) {
    var parts = String(full || '').trim().split(/\s+/);
    while (parts.length > 1 && /^(II|III|IV|V|Jr|Sr)$/i.test(parts[parts.length - 1].replace(/\./g, ''))) {
      parts.pop();
    }
    return parts[parts.length - 1] || '';
  }
  function _pos(pid)  { return ((_state.player_info || {})[pid] || {}).pos  || ''; }
  function _team(pid) { return ((_state.player_info || {})[pid] || {}).team || ''; }
  function _statLine(pid) { return ((_state.player_info || {})[pid] || {}).stat_line || null; }
  // ESPN-first headshot for a ScoreZone player: player_info already
  // carries the server-stamped espnHeadshot (derived from espnID), and
  // brPlayerThumbUrl upgrades it through the hi-res combiner (w=160),
  // exactly like the field-board pin. Sleeper's thumb is only the
  // fallback for a pid with no ESPN entry.
  function _headshot(pid, pos) {
    if (!pid) return '';
    var p = (_state.player_info || {})[pid] || {};
    if (typeof window !== 'undefined' && typeof window.brPlayerThumbUrl === 'function') {
      return window.brPlayerThumbUrl({ id: pid, position: pos || p.pos || '', espnHeadshot: p.espnHeadshot || '' });
    }
    return p.espnHeadshot || ('https://sleepercdn.com/content/nfl/players/thumb/' + pid + '.jpg');
  }

  // Normalized NFL game status resolver. `g` is an _nflGameInfo() row keyed by
  // game_id -- the authoritative game-level snapshot. The server pre-normalizes
  // `g.status` (utils.scorezone_pbp.normalize_nfl_game_status); we prefer it and
  // only re-derive from the raw code/text when an older payload omits it.
  //
  // game_code is the game-level source of truth (shared gameStatusCode, with
  // ESPN mapped onto the same scale): 0 pregame, 1 live, 2 final. A game is
  // FINAL only when that code says 2 (or, lacking a code, the text is
  // explicitly final). A blank/unknown code is 'unknown' -- never final -- so a
  // bye, a provider gap, or a stale player record can't fake a completed game.
  // Returns 'pregame'|'live'|'halftime'|'final'|'delayed'|'unknown'.
  function _normGameStatus(g) {
    if (!g) return 'unknown';
    if (g.status) return String(g.status);
    var code = String(g.game_code || '');
    var txt  = String(g.game_status || '').toLowerCase();
    if (code === '1') return txt.indexOf('half') >= 0 ? 'halftime' : 'live';
    if (code === '2') return 'final';
    if (code === '0') return 'pregame';
    if (txt.indexOf('final') >= 0) return 'final';
    if (txt.indexOf('half') >= 0) return 'halftime';
    if (/postpon|delay|suspend|cancel/.test(txt)) return 'delayed';
    if (/progress|quarter|qtr|q[1-4]/.test(txt)) return 'live';
    return txt ? 'pregame' : 'unknown';
  }

  // Coarse per-player state for matchup math, resolved from the player's NFL
  // game (game-level authority), NOT the player's own possibly-stale record.
  //   'final' | 'live' | 'upcoming' | 'bye' | 'unknown' | 'empty'
  // 'live' folds in halftime; 'upcoming' folds in delayed (game not complete).
  function _playerGameState(pid) {
    if (pid === '0') return { type: 'empty', label: '', norm: 'empty' };
    var p = (_state.player_info || {})[pid] || {};
    var gid = p.game_id || '';
    var g = gid ? _nflGameInfo(gid) : null;
    if (!g) {
      // Rostered player whose team has no game this week = bye (not "to play").
      // No team at all = unknown. Neither is ever final.
      return p.team
        ? { type: 'bye', label: 'BYE', norm: 'bye' }
        : { type: 'unknown', label: '', norm: 'unknown' };
    }
    var norm = _normGameStatus(g);
    var coarse = norm === 'final' ? 'final'
               : (norm === 'live' || norm === 'halftime') ? 'live'
               : (norm === 'pregame' || norm === 'delayed') ? 'upcoming'
               : 'unknown';
    var label = coarse === 'final' ? 'FINAL'
              : coarse === 'live' ? (norm === 'halftime' ? 'HALF' : 'LIVE')
              : coarse === 'upcoming' ? (g.game_status || 'Upcoming')
              : '';
    return { type: coarse, label: label, norm: norm, game: g };
  }

  // Backward-compatible player status used throughout the render helpers.
  // type ∈ 'live' | 'final' | 'pre'. Derives from the game-level resolver so a
  // stale player_info record can never win over the authoritative game object.
  function _gameStatus(pid) {
    var s = _playerGameState(pid);
    if (s.type === 'final') return { label: 'FINAL', type: 'final' };
    if (s.type === 'live')  return { label: s.label || 'LIVE', type: 'live' };
    return { label: s.label || '', type: 'pre' };
  }

  // ── Fantasy matchup state ──────────────────────────────────────────────────
  // Per-side player counts by NFL game state. Bye/empty players are excluded
  // from `total` (they are not "relevant" to still-to-play), never counted as
  // upcoming, and never stuck as such. Counts derive from the normalized game
  // status only -- never from fantasy points, a 0.0 score, or a shown clock.
  function _sideCounts(matchup) {
    var c = { total: 0, final: 0, live: 0, upcoming: 0, unknown: 0, bye: 0 };
    if (!matchup) return c;
    (matchup.starters || []).forEach(function(pid) {
      if (pid === '0') return;
      var s = _playerGameState(pid).type;
      if (s === 'empty') return;
      if (s === 'bye') { c.bye++; return; }
      c.total++;
      if (s === 'final') c.final++;
      else if (s === 'live') c.live++;
      else if (s === 'upcoming') c.upcoming++;
      else c.unknown++;
    });
    return c;
  }

  // Fantasy matchup state resolver (§15). A matchup is FINAL only when every
  // relevant starter's NFL game is actually complete -- never because a single
  // player's game ended, and never from the fantasy score. LIVE takes
  // precedence over TO PLAY; unknown-only falls back to a neutral state.
  function _matchupState(a, b) {
    var ca = _sideCounts(a), cb = _sideCounts(b);
    var live = ca.live + cb.live;
    var upcoming = ca.upcoming + cb.upcoming;
    var unknown = ca.unknown + cb.unknown;
    var total = ca.total + cb.total;
    var state;
    if (live > 0) state = 'live';
    else if (upcoming > 0) state = 'toplay';
    else if (total > 0 && unknown === 0) state = 'final';
    else state = 'unknown';
    // Mid-round leg gate: the server stamps mid_round_leg on the
    // collect / matchup rows when this week is a non-final leg of a
    // multi-week playoff round -- the leg can be complete without
    // the matchup being decided, so it must not read "Final".
    if (state === 'final' && ((a && a.mid_round_leg)
        || (b && b.mid_round_leg) || _state.mid_round_leg)) state = 'leg';
    return {
      state: state, a: ca, b: cb,
      toPlayA: ca.upcoming, toPlayB: cb.upcoming,
      liveA: ca.live, liveB: cb.live
    };
  }

  // Center status column shared by every fantasy matchup card / row.
  // v3 look: one muted line instead of the LIVE / counts / PLAYING stack --
  // "3 playing · 2 for them" with a small live dot, "4 to play · 3 for
  // them", or "Final". Counts and wording still come from _matchupState,
  // and _matchupAria keeps the full screen-reader summary.
  function _matchupCenterHtml(a, b) {
    var ms = _matchupState(a, b);
    if (ms.state === 'live') {
      return '<div class="rz-mc-line"><span class="rz-mc-dot"></span>'
        + ms.liveA + ' playing · ' + ms.liveB + ' for them</div>';
    }
    if (ms.state === 'toplay') {
      return '<div class="rz-mc-line">'
        + ms.toPlayA + ' to play · ' + ms.toPlayB + ' for them</div>';
    }
    if (ms.state === 'final') return '<div class="rz-mc-line">Final</div>';
    if (ms.state === 'leg') return '<div class="rz-mc-line">Leg complete · round continues</div>';
    return '<div class="rz-mc-line">–</div>';
  }

  // Minimal HTML-attribute escape for aria-label text.
  function _esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  // Screen-reader summary for a fantasy matchup card (§21).
  function _matchupAria(nameA, ptsA, nameB, ptsB, ms) {
    var s = nameA + ' ' + _fmt(ptsA) + ', ' + nameB + ' ' + _fmt(ptsB);
    if (ms.state === 'toplay') {
      s += ', ' + ms.toPlayA + ' players to play versus ' + ms.toPlayB + ' players to play';
    } else if (ms.state === 'live') {
      s += ', live: ' + ms.liveA + ' versus ' + ms.liveB + ' players in play';
    } else if (ms.state === 'final') {
      s += ', final';
    } else if (ms.state === 'leg') {
      s += ', leg complete, round continues';
    }
    return s;
  }
  function _gameLine(pid) {
    var p = (_state.player_info || {})[pid] || {};
    if (!p.home || !p.away) return '';
    var a = p.away_pts, h = p.home_pts;
    if (a === '' && h === '') return p.away + ' @ ' + p.home;
    return p.away + ' ' + (a || '0') + ' @ ' + p.home + ' ' + (h || '0');
  }
  var _INJ_RANK = { '': 0, 'Q': 1, 'D': 2, 'O': 3, 'IR': 3 };
  function _injLabel(code) {
    return code === 'O' ? 'Out' : code === 'IR' ? 'IR' : code === 'D' ? 'Doubtful'
         : code === 'Q' ? 'Questionable' : code ? code : 'Active';
  }
  function _rosterOf(rid) {
    var s = String(rid);
    return (_state.rosters || []).find(function(r) { return String(r.roster_id) === s; });
  }
  function _ownerName(rid) {
    var roster = _rosterOf(rid);
    if (!roster) return '';
    var user = (_state.users || []).find(function(u) { return u.user_id === roster.owner_id; });
    var name = (user && user.display_name) || '';
    // Ambiguous owner identity: another roster in the same league scope
    // carries the same owner_id. Yahoo's viewer-personalized payload stamps
    // the caller's guid on every team, so every roster shares one owner_id
    // and the find above lands on the first user for all of them -- every
    // team labelled with that one name ("Sunday alex" on every card). The
    // roster's own team name is per-team and cannot collapse, so it wins
    // whenever the owner identity is shared. Scoped by the My Leagues
    // namespace prefix so the same person owning teams in two different
    // portfolio leagues does not trip it.
    if (roster.owner_id && roster.team_name) {
      var ns = String(roster.roster_id).indexOf(':') >= 0
        ? String(roster.roster_id).split(':')[0] : '';
      var shared = (_state.rosters || []).some(function(r) {
        if (String(r.roster_id) === String(roster.roster_id)) return false;
        var rns = String(r.roster_id).indexOf(':') >= 0
          ? String(r.roster_id).split(':')[0] : '';
        return rns === ns && r.owner_id === roster.owner_id;
      });
      if (shared) return roster.team_name;
    }
    return name || roster.team_name || '';
  }
  function _leagueOfRid(rid) {
    var s = String(rid);
    var m = (_state.matchups || []).find(function(x) { return String(x.roster_id) === s; });
    return (m && m.league_name) || '';
  }
  function _isMyRid(rid) { return _myRids.has(String(rid)); }

  // ── Scoring math ───────────────────────────────────────────────────────────────
  function _n(x) { return parseFloat(x || 0) || 0; }
  // Per-made-FG rate for a league. Leagues that score by distance define
  // buckets (Sleeper fgm_0_19..fgm_50p; ESPN fgm_0_39/fgm_40_49/fgm_50p); pick
  // the tightest bucket the league actually defines, else the flat fgm/fg rate.
  // Providers publish every kicking key with unused categories at an explicit
  // 0 (Sleeper keeps fgm_50p at 0 in leagues that score the split fgm_50_59 /
  // fgm_60p buckets, and fgm itself at 0), so a present-but-zero key must not
  // shadow the league's real rate further down the chain -- that scored every
  // 50-59 yard FG as 0 in exactly those leagues. The granular bucket for the
  // distance is checked before its aggregate, and the first nonzero rate wins.
  function _fgRate(yds, s) {
    yds = _n(yds);
    var order;
    if (yds >= 60) order = ['fgm_60p', 'fgm_50p', 'fgm_40_49', 'fgm_0_39', 'fgm', 'fg'];
    else if (yds >= 50) order = ['fgm_50_59', 'fgm_50p', 'fgm_40_49', 'fgm_0_39', 'fgm', 'fg'];
    else if (yds >= 40) order = ['fgm_40_49', 'fgm_0_39', 'fgm', 'fg'];
    else if (yds >= 30) order = ['fgm_30_39', 'fgm_0_39', 'fgm', 'fg'];
    else if (yds >= 20) order = ['fgm_20_29', 'fgm_0_39', 'fgm', 'fg'];
    else if (yds > 0)   order = ['fgm_0_19', 'fgm_0_39', 'fgm', 'fg'];
    else order = ['fgm', 'fg']; // unknown distance (e.g. cumulative box line)
    var firstPresent = null;
    for (var i = 0; i < order.length; i++) {
      if (s[order[i]] == null) continue;
      var rate = _n(s[order[i]]);
      if (firstPresent === null) firstPresent = rate;
      if (rate !== 0) return rate;
    }
    return firstPresent || 0;
  }
  function _fgPts(L, s) {
    // PBP normalizers retain distance buckets for each *made* kick.  Prefer
    // them for cumulative lines so two made kicks at different distances do
    // not get rescored at the latest kick's distance.  `fgm` is only the
    // unbucketed remainder, which prevents generic + bucket double counting.
    var bucketed = 0, pts = 0;
    var bucketDistances = {
      fgm_0_19: 10, fgm_20_29: 25, fgm_30_39: 35, fgm_0_39: 30,
      fgm_40_49: 45, fgm_50_59: 55, fgm_50p: 55, fgm_60p: 60
    };
    Object.keys(bucketDistances).forEach(function(key) {
      var count = _n(L[key]);
      if (!count) return;
      bucketed += count;
      // Canonical PBP buckets describe the distance; _fgRate selects the
      // league's actual configured bucket or its flat made-FG fallback.
      pts += count * _fgRate(bucketDistances[key], s);
    });
    var unbucketed = Math.max(0, _n(L.fgm) - bucketed);
    if (unbucketed) pts += unbucketed * _fgRate(_n(L.fg_yds) || _n(L.fg_long), s);
    // Per-yard FG scoring (Sleeper "fgm_yds"): points for every yard of made
    // FGs, on top of / instead of per-make or bucket points. Leagues that use
    // it define no flat fgm or distance bucket, so without this a made FG scored
    // zero. fg_yds is the cumulative made-FG yardage; fg_long is the single-kick
    // fallback when a feed omits the total.
    var perYd = _n(s.fgm_yds);
    if (perYd) pts += (_n(L.fg_yds) || _n(L.fg_long)) * perYd;
    return pts;
  }
  // Per-missed-FG rate for a league: the exact mirror of _fgRate over the
  // fgmiss key family (Sleeper fgmiss_0_19..fgmiss_60p / flat fgmiss; ESPN
  // fgmiss_0_39 / fgmiss_40_49 / fgmiss_50p / fgmiss). Rates are negative or
  // zero, and the same present-but-zero rule applies: an unused bucket
  // published at 0 must not shadow the league's real rate further down.
  function _fgMissRate(yds, s) {
    yds = _n(yds);
    var order;
    if (yds >= 60) order = ['fgmiss_60p', 'fgmiss_50p', 'fgmiss_40_49', 'fgmiss_0_39', 'fgmiss'];
    else if (yds >= 50) order = ['fgmiss_50_59', 'fgmiss_50p', 'fgmiss_40_49', 'fgmiss_0_39', 'fgmiss'];
    else if (yds >= 40) order = ['fgmiss_40_49', 'fgmiss_0_39', 'fgmiss'];
    else if (yds >= 30) order = ['fgmiss_30_39', 'fgmiss_0_39', 'fgmiss'];
    else if (yds >= 20) order = ['fgmiss_20_29', 'fgmiss_0_39', 'fgmiss'];
    else if (yds > 0)   order = ['fgmiss_0_19', 'fgmiss_0_39', 'fgmiss'];
    else order = ['fgmiss']; // unknown distance (e.g. cumulative box line)
    var firstPresent = null;
    for (var i = 0; i < order.length; i++) {
      if (s[order[i]] == null) continue;
      var rate = _n(s[order[i]]);
      if (firstPresent === null) firstPresent = rate;
      if (rate !== 0) return rate;
    }
    return firstPresent || 0;
  }
  function _fgMissPts(L, s) {
    // Mirror of _fgPts over the miss buckets PBP lines carry. The bucketed
    // counts cover part of the fgmiss total; the remainder is scored at the
    // flat (unknown-distance) miss rate.
    var bucketed = 0, pts = 0;
    var bucketDistances = {
      fgmiss_0_19: 10, fgmiss_20_29: 25, fgmiss_30_39: 35, fgmiss_0_39: 30,
      fgmiss_40_49: 45, fgmiss_50_59: 55, fgmiss_50p: 55, fgmiss_60p: 60
    };
    var hasMissKeys = L.fgmiss != null;
    Object.keys(bucketDistances).forEach(function(key) {
      if (L[key] != null) hasMissKeys = true;
      var count = _n(L[key]);
      if (!count) return;
      bucketed += count;
      pts += count * _fgMissRate(bucketDistances[key], s);
    });
    // Box-score lines carry no fgmiss keys at all: their misses are the
    // attempts that were not made, scored at the flat miss rate.
    var total = hasMissKeys ? _n(L.fgmiss) : Math.max(0, _n(L.fga) - _n(L.fgm));
    var unbucketed = Math.max(0, total - bucketed);
    if (unbucketed) pts += unbucketed * _fgMissRate(0, s);
    return pts;
  }
  function _lineToPts(L, s, pos) {
    if (!L) return 0;
    s = s || _state.scoring || {};
    var pts = _n(L.pass_yds) * _n(s.pass_yd) + _n(L.pass_td) * _n(s.pass_td) + _n(L.int) * _n(s.pass_int)
      + _n(L.rush_yds) * _n(s.rush_yd) + _n(L.rush_td) * _n(s.rush_td)
      + _n(L.rec) * _n(s.rec) + _n(L.rec_yds) * _n(s.rec_yd) + _n(L.rec_td) * _n(s.rec_td)
      + _n(L.fum_lost) * _n(s.fum_lost)
      // Sack yards lost (sack_yds is negative, QB only): the yards a QB
      // loses on a sack score at the league's rush_yd rate, on their own
      // key so passing/rushing totals are never polluted by them.
      + _n(L.sack_yds) * _n(s.rush_yd);
    // Two-point conversions (passing / rushing / receiving) resolve through the
    // same league scoring dictionary as every other stat -- never a hard-coded 2.
    // A league that omits or customizes these keys is respected exactly.
    pts += _n(L.pass_2pt) * _n(s.pass_2pt) + _n(L.rush_2pt) * _n(s.rush_2pt)
      + _n(L.rec_2pt) * _n(s.rec_2pt);
    // TE reception premium (bonus_rec_te) when the league runs one.
    if (String(pos || '').toUpperCase() === 'TE') pts += _n(L.rec) * _n(s.bonus_rec_te);
    // Kicker (distance-aware) + defense (Sleeper-style keys with common aliases)
    // Missed FGs subtract at the league's own fgmiss rate (0 in leagues that
    // do not penalize a miss, so this is a no-op there).
    pts += _fgPts(L, s) + _fgMissPts(L, s) + _n(L.xpm) * _n(s.xpm || s.xp);
    var sacks = _n(L.sacks != null ? L.sacks : L.sack);
    pts += sacks * _n(s.sack) + _n(L.def_int) * _n(s.int || s.def_int)
      + _n(L.fum_rec) * _n(s.fum_rec) + _n(L.def_td) * _n(s.def_td || s.td)
      // Safety: Sleeper calls the rate "safety", the modal default "safe".
      + _n(L.def_safety) * _n(s.safety != null ? s.safety : s.safe);
    return pts;
  }

  function _scoringForPid(pid, matchup) {
    var sbl = _state.scoring_by_league || {};
    var lid = (matchup && (matchup.league_id || matchup.leagueId)) || (_state.pid_league || {})[pid];
    if (lid && sbl[lid]) return sbl[lid];
    return _state.scoring || {};
  }
  // League-provider actuals are authoritative when published.  In particular,
  // zero and negative scores are real values and must not be replaced by a
  // larger independently calculated score.  The live stat line is only a
  // fallback when the provider has no actual for this player.
  function _playerPts(pid, matchup) {
    var pp = (matchup && matchup.players_points) || {};
    var platformN = (pp[pid] != null && pp[pid] !== '') ? parseFloat(pp[pid]) : NaN;
    var live = _lineToPts(_statLine(pid), _scoringForPid(pid, matchup));
    var gs = _gameStatus(pid);
    if (!isNaN(platformN)) return platformN;
    if ((gs.type === 'live' || gs.type === 'final') && _statLine(pid)) return live;
    return null;
  }
  function _totalPtsForPid(pid, scoring, newData) {
    var infoSrc = (newData && newData.player_info) || _state.player_info || {};
    var fromLine = _lineToPts((infoSrc[pid] || {}).stat_line || null, scoring || _scoringForPid(pid));
    var fromPlatform = NaN;
    var matchups = (newData && newData.matchups) || _state.matchups || [];
    for (var i = 0; i < matchups.length; i++) {
      var pp = matchups[i].players_points || {};
      if (pp[pid] != null && pp[pid] !== '') {
        var n = parseFloat(pp[pid]);
        if (!isNaN(n)) fromPlatform = isNaN(fromPlatform) ? n : Math.max(fromPlatform, n);
      }
    }
    if (isNaN(fromPlatform)) return fromLine;
    return Math.max(fromPlatform, fromLine);
  }

  

  // ── Seed snapshots ───────────────────────────────────────────────────────────
  function _seedPrevStats(data) {
    Object.keys(data.player_info || {}).forEach(function(pid) {
      var sl = data.player_info[pid].stat_line;
      if (sl) _prevStats[pid] = Object.assign({}, sl);
    });
    (data.matchups || []).forEach(function(m) {
      var pp = m.players_points || {};
      Object.keys(pp).forEach(function(pid) { _prevPts[pid] = pp[pid]; });
    });
  }

  // Clear poll-diff snapshots so a scope switch can rehydrate Plays from the
  // new payload instead of silently diffing against the other scope's lines.
  function _resetFeedSnapshots() {
    _prevStats = {};
    _prevPts = {};
    _milestonesSeen = {};
    _prevInjury = {};
    _prevLeader = {};
    _prevMatchupPts = {};
    _scoreDelta = { me: 0, opp: 0 };
    _flashRids = new Set();
    _seenPlayIds = new Set();
    _seenContributions = new Set();
    _pbpGames = {};
    _pbpHistory = [];
    _playGroupsByKey = {};
    _kickEventsByKey = {};
    _contributionsByKey = {};
    // A scope switch rehydrates from scratch -- re-arm alerts only after it does.
    _alertsArmed = false;
  }

  function _runtimeIdentity(data, scope) {
    data = data || {};
    return [scope || _scope, data.platform || '', data.league_id || '', data.season || '', data.week || ''].join(':');
  }

  function _saveScopeRuntime(scope) {
    scope = scope || _scope;
    _shownFeedIdsByScope[scope] = new Set(_shownFeedIds);
    _scopeRuntime[scope] = {
      identity: _runtimeIdentity(_state, scope),
      feed: _chronoSort(_feed),
      pbpHistory: _pbpHistory.slice().sort(_contributionCompare),
      pbpGames: Object.assign({}, _pbpGames),
      seenPlayIds: new Set(_seenPlayIds),
      seenContributions: new Set(_seenContributions),
      playGroupsByKey: Object.assign({}, _playGroupsByKey),
      kickEventsByKey: Object.assign({}, _kickEventsByKey),
      contributionsByKey: Object.assign({}, _contributionsByKey),
      prevStats: Object.assign({}, _prevStats),
      prevPts: Object.assign({}, _prevPts),
      prevMatchupPts: Object.assign({}, _prevMatchupPts)
    };
  }

  function _restoreScopeRuntime(scope, data) {
    var saved = _scopeRuntime[scope];
    if (!saved || saved.identity !== _runtimeIdentity(data, scope)) return false;
    _feed = _chronoSort(saved.feed);
    _pbpHistory = saved.pbpHistory.slice().sort(_contributionCompare);
    _pbpGames = Object.assign({}, saved.pbpGames);
    _seenPlayIds = new Set(saved.seenPlayIds);
    _seenContributions = new Set(saved.seenContributions);
    _playGroupsByKey = Object.assign({}, saved.playGroupsByKey);
    _kickEventsByKey = Object.assign({}, saved.kickEventsByKey || {});
    _contributionsByKey = Object.assign({}, saved.contributionsByKey);
    _prevStats = Object.assign({}, saved.prevStats);
    _prevPts = Object.assign({}, saved.prevPts);
    _prevMatchupPts = Object.assign({}, saved.prevMatchupPts);
    _shownFeedIds = new Set(_feed.map(_eid));
    _shownFeedIdsByScope[scope] = new Set(_shownFeedIds);
    return true;
  }

  // Same cold-boot order as page load: suppress milestone/injury/lead noise,
  // then turn current box scores into Plays against empty prevStats.
  function _hydrateFeed(data) {
    _seedMilestones(data);
    _seedInjuries(data);
    _seedLeaders(data);
    (data.matchups || []).forEach(function(m) {
      _prevMatchupPts[String(m.roster_id)] = parseFloat(m.points || 0);
    });
    _detectChanges(data, 'bulk');
    _seedPrevStats(data);
    // The first pass ingests a whole game of history at once; only alert on
    // TDs discovered by subsequent live polls, never on this initial backfill.
    _alertsArmed = true;
  }
  var _MS_THRS = [
    { key: 'rush_yds_100', field: 'rush_yds', thr: 100, label: '100+ rushing yards' },
    { key: 'rush_yds_150', field: 'rush_yds', thr: 150, label: '150+ rushing yards' },
    { key: 'pass_yds_300', field: 'pass_yds', thr: 300, label: '300+ passing yards' },
    { key: 'pass_yds_400', field: 'pass_yds', thr: 400, label: '400+ passing yards' },
    { key: 'rec_yds_100', field: 'rec_yds', thr: 100, label: '100+ receiving yards' },
    { key: 'td_2', field: '__tds', thr: 2, label: '2 touchdowns' },
    { key: 'td_3', field: '__tds', thr: 3, label: '3 touchdowns' },
  ];
  function _seedMilestones(data) {
    Object.keys(data.player_info || {}).forEach(function(pid) {
      var sl = (data.player_info[pid] || {}).stat_line;
      if (!sl) return;
      var seen = _milestonesSeen[pid] || {};
      var tds = (sl.rush_td||0) + (sl.rec_td||0) + (sl.pass_td||0);
      _MS_THRS.forEach(function(ms) {
        var val = ms.field === '__tds' ? tds : (sl[ms.field] || 0);
        if (val >= ms.thr) seen[ms.key] = true;
      });
      _milestonesSeen[pid] = seen;
    });
  }

  function _seedInjuries(data) {
    Object.keys(data.player_info || {}).forEach(function(pid) {
      _prevInjury[pid] = (data.player_info[pid] || {}).injury_status || '';
    });
  }

  function _seedLeaders(data) {
    var groups = {};
    (data.matchups || []).forEach(function(m) {
      var mid = String(m.matchup_id);
      (groups[mid] = groups[mid] || []).push(m);
    });
    Object.keys(groups).forEach(function(mid) {
      var pair = groups[mid];
      if (pair.length < 2) return;
      var a = pair[0], b = pair[1];
      var ptsA = parseFloat(a.points || 0), ptsB = parseFloat(b.points || 0);
      _prevLeader[mid] = (ptsA <= 0 && ptsB <= 0) ? null
        : (ptsA >= ptsB ? String(a.roster_id) : String(b.roster_id));
    });
  }

  // ── Play detection ─────────────────────────────────────────────────────────────
  function _rosterTags(data) {
    var myRosters = new Set(_myRids), oppRosters = new Set();
    (data.matchups || []).forEach(function(m) {
      if (!_isMyRid(m.roster_id)) return;
      var mid = String(m.matchup_id);
      (data.matchups || []).forEach(function(o) {
        if (String(o.matchup_id) === mid && !_isMyRid(o.roster_id)) oppRosters.add(String(o.roster_id));
      });
    });

    // `my`/`opp` mean exactly the viewer's own rosters and the rosters they are
    // actually playing this week. Both flags drive the feed "OPP" chip AND the
    // OPPONENT_TD alert path (_scoringAlertCandidates), so a roster must never
    // land in `opp` unless it is a real matchup opponent. In particular, focusing
    // a hero matchup the viewer is NOT in must not tag its teams as opponents:
    // doing so fired opponent alerts and stamped "OPP" on players from a matchup
    // the viewer merely opened to watch. The hero card lays those teams out on
    // its own via _focusedPair/_isMyRid, and the feed filter (_eventMatches)
    // already restricts the view to the focused matchup, so no roster tag is
    // needed here for a matchup the viewer does not belong to.

    var pidToRoster = {};
    (data.matchups || []).forEach(function(m) {
      (m.players || m.starters || []).forEach(function(pid) {
        // Prefer the viewer's roster when the same pid appears in multiple
        // My Leagues slices; otherwise first wins.
        var rid = String(m.roster_id);
        if (!(pid in pidToRoster)) pidToRoster[pid] = rid;
        else if (_isMyRid(rid) && !_isMyRid(pidToRoster[pid])) pidToRoster[pid] = rid;
      });
    });
    return { my: myRosters, opp: oppRosters, pidToRoster: pidToRoster };
  }


  function _isBigPlay(ev) {
    return ev.kind === 'td' || (ev.pts || 0) >= 4;
  }
  // "MM:SS" game clock → seconds remaining in the quarter (null if unparsable).
  function _clockSecs(clk) {
    var m = String(clk == null ? '' : clk).match(/(\d+):(\d+)/);
    if (!m) return null;
    return parseInt(m[1], 10) * 60 + parseInt(m[2], 10);
  }
  function _quarterNumber(value) {
    var s = String(value == null ? '' : value).trim().toUpperCase();
    if (/^Q[1-4]$/.test(s)) return parseInt(s.slice(1), 10);
    if (/^[1-4]$/.test(s)) return parseInt(s, 10);
    if (s === 'OT') return 5;
    var ot = s.match(/^(?:Q)?(\d+)OT$/);
    if (ot) return 4 + parseInt(ot[1], 10);
    var n = parseInt(s, 10);
    return n > 0 ? n : null;
  }
  function _kickoffEpoch(gid, data, pid) {
    data = data || _state || {};
    var game = (data.games || {})[gid] || {};
    var kickoff = parseFloat(game.game_time_epoch || game.kickoff_epoch || 0) || 0;
    if (kickoff) return kickoff;
    var pi = (data.player_info || {})[pid] || {};
    return parseFloat(pi.game_time_epoch || 0) || 0;
  }
  function _playWallTime(kickoff, quarter, clock) {
    var q = _quarterNumber(quarter);
    if (!kickoff || !q) return null;
    var period = q <= 4 ? 900 : 600;
    var cs = _clockSecs(clock);
    if (cs == null) return null;
    var elapsed = q <= 4
      ? (q - 1) * 900 + Math.max(0, 900 - cs)
      : 4 * 900 + (q - 5) * 600 + Math.max(0, period - cs);
    return kickoff + elapsed;
  }
  function _stableString(value) { return String(value == null ? '' : value); }
  function _contributionCompare(a, b) {
    var ga = _stableString(a.gameId), gb = _stableString(b.gameId);
    if (ga !== gb) return ga < gb ? -1 : 1;
    var sa = Number(a.seq || 0), sb = Number(b.seq || 0);
    if (sa !== sb) return sa - sb;
    var ka = _stableString(a.contribKey), kb = _stableString(b.contribKey);
    return ka < kb ? -1 : (ka > kb ? 1 : 0);
  }
  // Approximate wall-clock a play occurred at, so the feed reads in real
  // chronological order (newest first): game kickoff epoch + elapsed game
  // seconds. Live-only events (milestones, bulk) fall back to detection time.
  function _chronoKey(ev) {
    // Reconstruct elapsed game time first. Unlike a provider sequence number,
    // this remains comparable when plays from simultaneous games are merged.
    if (ev.playSortTs != null) return Number(ev.playSortTs);
    var gid = ev.gameId || ((_state.player_info || {})[ev.pid] || {}).game_id || '';
    var kickoff = Number(ev.kickoffEpoch || _kickoffEpoch(gid, _state, ev.pid));
    var wall = _playWallTime(kickoff, ev.gameQuarter, ev.gameClock);
    if (wall != null) return wall;
    // A provider sequence is still useful within one game when clock data is
    // absent, but it must not override the cross-game wall-clock estimate.
    if (ev.gameId && ev.seq != null) {
      var seqKickoff = kickoff;
      if (seqKickoff) return seqKickoff + (ev.seq * 0.001);
    }
    // Browser time is chronology only for synthetic, non-PBP events.
    return ev.fromPbp ? 0 : Number(ev.ts || ev.detectedAt || 0) / 1000;
  }
  // Newest first. Modern JavaScript's stable sort preserves ingestion order
  // for exact ties instead of quietly reintroducing the removed "For You"
  // ranking for simultaneous plays.
  function _chronoSort(list) {
    return list.slice().sort(function(a, b) {
      var ka = _chronoKey(a), kb = _chronoKey(b);
      if (ka !== kb) return kb - ka;
      var ga = _stableString(a.gameId), gb = _stableString(b.gameId);
      if (ga !== gb) return ga < gb ? -1 : 1;
      var sa = Number(a.seq || 0), sb = Number(b.seq || 0);
      if (sa !== sb) return sb - sa;
      var pa = _stableString(a.playId || a.nflPlayKey), pb = _stableString(b.playId || b.nflPlayKey);
      if (pa !== pb) return pa < pb ? -1 : 1;
      var ca = _stableString(a.contribKey || (a.contributions || []).map(function(c) { return c.contribKey; }).sort().join('|'));
      var cb = _stableString(b.contribKey || (b.contributions || []).map(function(c) { return c.contribKey; }).sort().join('|'));
      if (ca !== cb) return ca < cb ? -1 : 1;
      var ea = _eid(a), eb = _eid(b);
      return ea < eb ? -1 : (ea > eb ? 1 : 0);
    });
  }
  // "4" → "Q4", "5"+ → "OT"; pass through non-numeric labels ("OT", "Half").
  function _fmtQuarter(q) {
    var s = String(q == null ? '' : q).trim();
    if (!s) return '';
    if (/^\d+$/.test(s)) { var n = parseInt(s, 10); return n >= 5 ? 'OT' : ('Q' + n); }
    return s;
  }
  // Numeric ordering of a game quarter so two sources can be compared for
  // freshness by *period* (not by clock). Q1-Q4 → 1-4, halftime sits between
  // Q2 and Q3, OT/2OT/OT2 → 5,6,… Unknown/pregame text → -1 (not comparable).
  function _quarterRank(q) {
    var s = String(q == null ? '' : q).trim().toUpperCase();
    if (!s) return -1;
    if (/^Q?\d+$/.test(s)) return parseInt(s.replace('Q', ''), 10);
    if (s.indexOf('HALF') >= 0) return 2.5;
    if (s.indexOf('OT') >= 0 || s.indexOf('OVERTIME') >= 0) {
      var m = s.match(/(\d+)/);
      return 4 + (m ? parseInt(m[1], 10) : 1); // OT → 5, 2OT / OT2 → 6, …
    }
    return -1;
  }
  function _downDist(ev) {
    // Only a real scrimmage down (1-4) has a down & distance. Kickoffs
    // and other no-down plays arrive with down 0 (ESPN start.down) or no
    // down at all; rendering those literally produced "0th & 0" on
    // special-teams cards, so they get no situation text at all.
    var d = parseInt(ev.down, 10);
    if (!(d >= 1 && d <= 4)) return '';
    var ord = ({1:'1st', 2:'2nd', 3:'3rd', 4:'4th'})[d];
    var dist = ev.distance;
    if (dist != null && String(dist) !== '') return ord + ' & ' + dist;
    return ord + ' down';
  }
  // Sleeper-style running stat line for this player *through this play*
  // (e.g. "2/3 CMP, 13 YD, 1 TD"). Built from the server's cumulative snapshot.
  function _cumeLine(pos, c) {
    if (!c) return '';
    var p = [];
    var yd = function(n) { return _n(n) + ' yd'; };
    if (_n(c.pass_att)) {
      p.push(_n(c.pass_cmp) + '/' + _n(c.pass_att) + ' cmp');
      p.push(yd(c.pass_yds));
      if (_n(c.pass_td)) p.push(_n(c.pass_td) + ' td');
      if (_n(c.int)) p.push(_n(c.int) + ' int');
      if (_n(c.carries)) p.push(_n(c.rush_yds) + ' rush yd');
    } else if (_n(c.carries)) {
      p.push(_n(c.carries) + ' car');
      p.push(yd(c.rush_yds));
      if (_n(c.rush_td)) p.push(_n(c.rush_td) + ' td');
      if (_n(c.rec)) { p.push(_n(c.rec) + ' rec'); p.push(yd(c.rec_yds)); }
      if (_n(c.rec_td)) p.push(_n(c.rec_td) + ' rec td');
    } else if (_n(c.rec) || _n(c.targets)) {
      p.push(_n(c.rec) + '/' + _n(c.targets) + ' rec');
      p.push(yd(c.rec_yds));
      if (_n(c.rec_td)) p.push(_n(c.rec_td) + ' td');
    } else if (_n(c.fgm) || _n(c.xpm)) {
      if (_n(c.fgm)) p.push(_n(c.fgm) + ' fg');
      if (_n(c.xpm)) p.push(_n(c.xpm) + ' xp');
    }
    return p.join(', ');
  }
  // Points allowed for a DEF row: the opponent's current score, which the
  // payload already carries on player_info (home_pts / away_pts). Only for a
  // game that has started (live/final); null when it can't be established.
  function _defPtsAllowed(pid) {
    var p = (_state.player_info || {})[pid] || {};
    var code = String(p.game_code || '');
    if (code !== '1' && code !== '2') return null;
    var team = String(p.team || '').toUpperCase();
    var raw = null;
    if (team && team === String(p.home || '').toUpperCase()) raw = p.away_pts;
    else if (team && team === String(p.away || '').toUpperCase()) raw = p.home_pts;
    if (raw === '' || raw == null) return null;
    var n = parseFloat(raw);
    return isNaN(n) ? null : n;
  }
  // Cumulative stat line for a My Team / Opp roster row, built from the
  // player's box-score stat_line in player_info -- the same cumulative line
  // the row's points are computed from, so the evidence sits under the name.
  // Same lowercase grammar as _cumeLine, shaped per position for a full-game
  // line (attempts for QB/K, targets for pass catchers, points allowed for
  // DEF). Only stat groups the data actually has are shown; a player with no
  // stat_line yet (game not started) or a genuinely empty line gets '' and
  // the row renders no stat line at all -- never an all-zeros placeholder.
  function _rowStatLine(pid) {
    var c = _statLine(pid);
    if (!c) return '';
    var pos = _pos(pid);
    var yd = function(n) { return _n(n) + ' yd'; };
    if (pos === 'DEF') {
      var d = [];
      if (_n(c.sacks)) d.push(_n(c.sacks) + (_n(c.sacks) === 1 ? ' sack' : ' sacks'));
      if (_n(c.def_int)) d.push(_n(c.def_int) + ' int');
      if (_n(c.fum_rec)) d.push(_n(c.fum_rec) + ' fum rec');
      if (_n(c.def_td)) d.push(_n(c.def_td) + ' def td');
      var pa = _defPtsAllowed(pid);
      if (pa != null) d.push(pa + ' pts allowed');
      return d.join(', ');
    }
    if (pos === 'K') {
      var k = [];
      if (_n(c.fgm) || _n(c.fga)) k.push(_n(c.fga) ? (_n(c.fgm) + '/' + _n(c.fga) + ' fg') : (_n(c.fgm) + ' fg'));
      if (_n(c.xpm) || _n(c.xpa)) k.push(_n(c.xpa) ? (_n(c.xpm) + '/' + _n(c.xpa) + ' xp') : (_n(c.xpm) + ' xp'));
      return k.join(', ');
    }
    var groups = [];
    if (_n(c.pass_att) || _n(c.pass_yds) || _n(c.pass_td) || _n(c.int)) {
      var p = [];
      if (_n(c.pass_att)) p.push(_n(c.pass_cmp) + '/' + _n(c.pass_att) + ' cmp');
      p.push(yd(c.pass_yds));
      if (_n(c.pass_td)) p.push(_n(c.pass_td) + ' td');
      if (_n(c.int)) p.push(_n(c.int) + ' int');
      groups.push(p.join(', '));
    }
    if (_n(c.carries)) {
      var r = [_n(c.carries) + ' car', yd(c.rush_yds)];
      if (_n(c.rush_td)) r.push(_n(c.rush_td) + ' td');
      groups.push(r.join(', '));
    }
    if (_n(c.rec) || _n(c.rec_yds) || _n(c.rec_td)) {
      var v = [_n(c.rec) + ' rec', yd(c.rec_yds)];
      if (_n(c.rec_td)) v.push(_n(c.rec_td) + ' td');
      groups.push(v.join(', '));
    }
    var line = groups.join(' · ');
    if (_n(c.targets)) line = line ? (line + ' · ' + _n(c.targets) + ' tgt') : (_n(c.targets) + ' tgt');
    if (_n(c.fum_lost)) line = line ? (line + ' · ' + _n(c.fum_lost) + ' fum lost') : (_n(c.fum_lost) + ' fum lost');
    return line;
  }
  // Red zone = the ball is inside the *opponent's* 20. yardLine reads like
  // "SEA 16"; it's the red zone only when that team is not the offense's own.
  // Both sides go through _canonTeam: the feed spells Washington "WSH" in
  // the yard line while the player's team is stored "WAS", so a raw compare
  // read White's rush at his own WSH 8 as the opponent's red zone.
  function _isInRedZone(yardLine, offenseTeam) {
    var m = String(yardLine || '').match(/([A-Za-z]{2,3})\s*(\d{1,2})\b/);
    if (!m) return false;
    var n = parseInt(m[2], 10);
    if (!(n >= 1 && n <= 20)) return false;
    var off = _canonTeam(offenseTeam);
    if (!off) return false; // can't tell own 20 from opponent's -- don't guess
    return _canonTeam(m[1]) !== off;
  }
  
  function _describe(d, pos) {
    // Prefer play-by-play wording over bulk box-score shorthand
    // (e.g. "Throws a 66-yard touchdown pass" vs "66 yd TD pass").
    function _yds(n) {
      n = Math.round(n || 0);
      return n === 1 ? '1 yard' : n + ' yards';
    }

    // DEF: only sacks / INT / fumbles / defensive TDs
    if (pos === 'DEF') {
      var segs = [];
      var st = [];
      if (d.sacks   > 0) { segs.push(d.sacks   === 1 ? 'Records a sack' : 'Records ' + d.sacks + ' sacks'); st.push('sack'); }
      if (d.def_int > 0) { segs.push(d.def_int  === 1 ? 'Picks off a pass' : 'Picks off ' + d.def_int + ' passes'); st.push('int'); }
      if (d.fum_rec > 0) { segs.push(d.fum_rec  === 1 ? 'Recovers a fumble' : 'Recovers ' + d.fum_rec + ' fumbles'); st.push('fumble'); }
      if (d.def_td  > 0) { segs.push(d.def_td   === 1 ? 'Scores a defensive touchdown' : 'Scores ' + d.def_td + ' defensive touchdowns'); st.push('td'); }
      if (!segs.length) return null;
      return { desc: segs.join(' · '), kind: d.def_td > 0 ? 'td' : 'gain', stats: st };
    }

    // K: FG or PAT
    if (pos === 'K') {
      if (d.fgm > 0) {
        var dist = Math.round(d.fg_long || 0);
        return {
          desc: dist > 0 ? ('Drills a ' + dist + '-yard field goal') : 'Drills a field goal',
          kind: 'gain', stats: ['kick']
        };
      }
      if (d.xpm > 0) return { desc: 'Knocks through the extra point', kind: 'gain', stats: ['kick'] };
      if (d.fgmiss > 0) {
        // Distance only from the miss's own yardage (fg_long is the longest
        // MAKE — naming a miss with it would invent a number).
        var mdist = Math.round(d.fgmiss_yds || 0);
        return {
          desc: mdist > 0 ? ('Misses a ' + mdist + '-yard field goal') : 'Misses a field goal',
          kind: 'neg', stats: ['kick']
        };
      }
      return null;
    }

    // QB / RB / WR / TE
    var ry = Math.round(d.rec_yds), uy = Math.round(d.rush_yds), py = Math.round(d.pass_yds);
    var tdc = d.rec_td + d.rush_td + d.pass_td;
    var stats = [];
    if (d.rec      >= 1) stats.push('reception');
    if (d.carries  >= 1) stats.push('carry');
    if (d.pass_yds  > 0 || d.pass_td > 0) stats.push('pass');
    if (tdc         > 0) stats.push('td');
    if (d.int       > 0) stats.push('int');
    if (d.targets   > 0 && d.rec < 1) stats.push('target');

    var kind = tdc > 0 ? 'td' : (d.int > 0 ? 'neg'
             : ((d.rec >= 1 || d.carries >= 1 || d.pass_yds > 0) ? 'gain' : 'target'));

    // Single-play TD shapes -- read like a call from the booth.
    if (tdc === 1 && d.rec_td === 1 && d.rec === 1 && d.carries < 1) {
      return { desc: 'Hauls in a ' + ry + '-yard touchdown catch', kind: kind, stats: stats };
    }
    if (tdc === 1 && d.rush_td === 1 && d.carries === 1 && d.rec < 1) {
      return { desc: uy > 0 ? ('Breaks a ' + uy + '-yard touchdown run') : 'Punches it in for a touchdown', kind: kind, stats: stats };
    }
    if (tdc === 1 && d.pass_td === 1 && d.rec < 1 && d.carries < 1) {
      return { desc: 'Throws a ' + py + '-yard touchdown pass', kind: kind, stats: stats };
    }

    var segs = [];
    if (d.pass_td > 0) {
      segs.push(d.pass_td === 1 ? 'Throws a touchdown pass' : ('Throws ' + d.pass_td + ' touchdown passes'));
    } else if (d.pass_yds > 0) {
      segs.push(d.pass_yds === py && py > 0 && !(d.rec >= 1 || d.carries >= 1)
        ? ('Completes a pass for ' + _yds(py))
        : ('Moves the chains for ' + _yds(py) + ' through the air'));
    }
    if (d.rec_td > 0) {
      segs.push(d.rec_td === 1 ? 'Hauls in a touchdown catch' : ('Hauls in ' + d.rec_td + ' touchdown catches'));
    } else if (d.rec >= 1) {
      if (d.rec === 1) segs.push('Catches a pass for ' + _yds(ry));
      else segs.push('Hauls in ' + d.rec + ' catches for ' + _yds(ry));
    }
    if (d.rush_td > 0) {
      segs.push(d.rush_td === 1 ? 'Runs it in for a touchdown' : ('Runs in ' + d.rush_td + ' touchdowns'));
    } else if (d.carries >= 1) {
      if (d.carries === 1) segs.push(uy >= 0 ? ('Runs for ' + _yds(uy)) : ('Is stuffed for a loss of ' + _yds(-uy)));
      else segs.push('Rushes ' + d.carries + ' times for ' + _yds(uy));
    }
    if (!segs.length && d.targets > 0) segs.push('Targeted -- pass incomplete');
    if (d.int > 0) segs.push(d.int === 1 ? 'Throws an interception' : ('Throws ' + d.int + ' interceptions'));
    if (!segs.length) return null;
    return { desc: segs.join(' · '), kind: kind, stats: stats };
  }

  // Big-play FX for a freshly-arrived feed event: touchdowns flash (with a
  // confetti burst from the top of the feed when it's the viewer's own team),
  // and explosive non-TD plays (4+ fantasy points on one play) get a lighter
  // pulse. `container` is the scrollable feed list the burst is anchored to.
  function _bigPlayFx(node, ev, container, live) {
    if (ev.kind === 'td') {
      node.classList.add('rz-td-new');
      if (ev.mine) {
        node.classList.add('rz-td-mine');
        if (live && window.brConfetti) {
          try {
            window.brConfetti(container || node, {
              palette: ['#f59e0b', '#fbbf24', '#22c55e', '#ffffff'],
              y: 42, count: 30,
            });
          } catch (e) { /* confetti is decorative */ }
        }
      }
    } else if ((ev.pts || 0) >= 4) {
      node.classList.add('rz-bigplay');
    }
  }

  function _playsFromDiff(pid, oldL, newL, tags, scoring) {
    var pos = _pos(pid);
    var rid = tags.pidToRoster[pid] || '';
    var _pi = (_state.player_info || {})[pid] || {};
    var base = {
      pid: pid, name: _name(pid), pos: pos, nflTeam: _team(pid),
      rosterId: rid, owner: _ownerName(rid), league: _leagueOfRid(rid),
      mine: tags.my.has(rid), opp: tags.opp.has(rid),
      line: _gameLine(pid), ts: Date.now(),
      gameQuarter: _pi.game_quarter || '',
      gameClock:   _pi.game_clock   || '',
    };
    function mkEv(d, oldLine, newLine) {
      var info = _describe(d, pos);
      if (!info) return null;
      var earned = parseFloat((_lineToPts(newLine, scoring) - _lineToPts(oldLine, scoring)).toFixed(2));
      // Cumulative total after this play (boxscore + platform, whichever is higher).
      var totalPts = parseFloat(_totalPtsForPid(pid, scoring).toFixed(2));
      return Object.assign({}, base, {
        desc: info.desc, kind: info.kind, stats: info.stats, pts: earned,
        totalPts: totalPts, ts: Date.now() + Math.random()
      });
    }

    // DEF
    if (pos === 'DEF') {
      var d = {
        sacks:   (newL.sacks  ||0) - (oldL.sacks  ||0),
        def_int: (newL.def_int||0) - (oldL.def_int||0),
        fum_rec: (newL.fum_rec||0) - (oldL.fum_rec||0),
        def_td:  (newL.def_td ||0) - (oldL.def_td ||0)
      };
      if (d.sacks < 0.001 && d.def_int < 0.001 && d.fum_rec < 0.001 && d.def_td < 0.001) return [];
      var ev = mkEv(d, oldL, newL);
      return ev ? [ev] : [];
    }

    // K
    if (pos === 'K') {
      // Effective misses on a line: the fgmiss count when the line carries
      // one (PBP-shaped), else attempts that were not made (box-shaped).
      var _missOf = function(L) {
        return (L.fgmiss != null) ? (L.fgmiss || 0)
          : Math.max(0, (L.fga || 0) - (L.fgm || 0));
      };
      var d = {
        fgm:     (newL.fgm    ||0) - (oldL.fgm    ||0),
        fg_long: newL.fg_long ||0,
        xpm:     (newL.xpm    ||0) - (oldL.xpm    ||0),
        fgmiss:  _missOf(newL) - _missOf(oldL),
        fgmiss_yds: (newL.fgmiss_yds ||0) - (oldL.fgmiss_yds ||0)
      };
      // A pure-miss change earns a card ONLY when this league actually
      // penalizes the miss (negative miss points); at a 0 rate a miss is
      // not a fantasy contribution and stays cardless. A make/PAT in the
      // same window keeps its normal card, with the miss netted into its
      // points by mkEv's full-line diff.
      var missPts = _fgMissPts(newL, scoring) - _fgMissPts(oldL, scoring);
      if (d.fgm < 0.001 && d.xpm < 0.001 && !(d.fgmiss >= 0.001 && missPts < 0)) return [];
      var ev = mkEv(d, oldL, newL);
      return ev ? [ev] : [];
    }

    // Offensive: split into separate receiving, rushing, passing events
    var results = [];
    var Z = { pass_yds:0, pass_td:0, int:0, carries:0, rush_yds:0, rush_td:0, rec:0, rec_yds:0, rec_td:0, targets:0 };

    // Receiving / target
    var recD = Object.assign({}, Z, {
      rec:     (newL.rec    ||0) - (oldL.rec    ||0),
      rec_yds: (newL.rec_yds||0) - (oldL.rec_yds||0),
      rec_td:  (newL.rec_td ||0) - (oldL.rec_td ||0),
      targets: (newL.targets||0) - (oldL.targets||0)
    });
    if (recD.rec > 0.001 || recD.targets > 0.001) {
      var oldRec = Object.assign({}, Z, { rec: oldL.rec||0, rec_yds: oldL.rec_yds||0, rec_td: oldL.rec_td||0, targets: oldL.targets||0 });
      var newRec = Object.assign({}, Z, { rec: newL.rec||0, rec_yds: newL.rec_yds||0, rec_td: newL.rec_td||0, targets: newL.targets||0 });
      var ev = mkEv(recD, oldRec, newRec);
      if (ev) results.push(ev);
    }

    // Rushing
    var rushD = Object.assign({}, Z, {
      carries:  (newL.carries ||0) - (oldL.carries ||0),
      rush_yds: (newL.rush_yds||0) - (oldL.rush_yds||0),
      rush_td:  (newL.rush_td ||0) - (oldL.rush_td ||0)
    });
    if (rushD.carries > 0.001) {
      var oldRush = Object.assign({}, Z, { carries: oldL.carries||0, rush_yds: oldL.rush_yds||0, rush_td: oldL.rush_td||0 });
      var newRush = Object.assign({}, Z, { carries: newL.carries||0, rush_yds: newL.rush_yds||0, rush_td: newL.rush_td||0 });
      var ev = mkEv(rushD, oldRush, newRush);
      if (ev) results.push(ev);
    }

    // Passing
    var passD = Object.assign({}, Z, {
      pass_yds: (newL.pass_yds||0) - (oldL.pass_yds||0),
      pass_td:  (newL.pass_td ||0) - (oldL.pass_td ||0),
      int:      (newL.int     ||0) - (oldL.int     ||0)
    });
    if (passD.pass_yds > 0.001 || passD.pass_td > 0.001 || passD.int > 0.001) {
      var oldPass = Object.assign({}, Z, { pass_yds: oldL.pass_yds||0, pass_td: oldL.pass_td||0, int: oldL.int||0 });
      var newPass = Object.assign({}, Z, { pass_yds: newL.pass_yds||0, pass_td: newL.pass_td||0, int: newL.int||0 });
      var ev = mkEv(passD, oldPass, newPass);
      if (ev) results.push(ev);
    }

    return results;
  }


  function _pidFromPlayName(play, newData) {
    // CRITICAL: Validate explicit play.pid against canonical player_info before trusting it.
    // A backend/provider PID must exist in the canonical index to be used.
    // This prevents wrong-namespace, stale, or malformed PIDs from being blindly accepted.
    var info = (newData && newData.player_info) || _state.player_info || {};
    var pid = play.pid || '';
    if (pid && pid !== '0' && Object.prototype.hasOwnProperty.call(info, String(pid))) {
      return String(pid);
    }
    // Backend identity evidence is canonical even when the fantasy roster/player
    // metadata snapshot is stale.  Never accept a raw provider id here.
    var identity = play.identity || {};
    var canonical = String(identity.canonical_player_id || '');
    if (canonical && canonical !== '0' && ['exact','strong','fallback'].indexOf(identity.confidence) >= 0) {
      if (!Object.prototype.hasOwnProperty.call(info, canonical)) {
        info[canonical] = {name: identity.name || play.name || '', team: identity.team || play.team || '', pos: identity.position || ''};
      }
      return canonical;
    }
    
    // Explicit PID was either missing or not in canonical index - resolve by name
    var want = String(play.name || '').toLowerCase().trim();
    if (!want) return '';
    
    // Resolution order:
    // 1. Exact normalized full-name match
    // 2. Initial + surname match (already normalized by backend)
    // 3. Team-scoped surname match (handled by backend)
    var keys = Object.keys(info);
    for (var i = 0; i < keys.length; i++) {
      var row = info[keys[i]] || {};
      var nm = String(row.name || '').toLowerCase().trim();
      if (nm && nm === want) return keys[i];
      // DEF rows sometimes arrive as "KC DEF"
      if (row.pos === 'DEF' && row.team) {
        var defLabel = String(row.team).toLowerCase() + ' def';
        if (want === defLabel || want === String(row.team).toLowerCase()) return keys[i];
      }
    }
    return '';
  }

  // NFL play identity: game_id + play_id (no pid)
  // MUST include gid even when play_id exists to prevent cross-game collisions
  function _nflPlayKey(play, gid) {
    var playId = play.play_id || ('seq:' + (play.seq || 0));
    return gid + ':' + playId;
  }
  
  // Fantasy contribution identity: NFL play + pid + contribution role.
  // The role suffix keeps a touchdown and a two-point conversion by the SAME
  // player on the SAME provider play as distinct, individually-revisable
  // contributions (e.g. a QB sneak TD then a QB-sneak 2PT try) while both still
  // group under one canonical NFL play card.
  function _contributionKey(play, gid, pid) {
    var role = play.contrib_role ? ':' + play.contrib_role : '';
    return _nflPlayKey(play, gid) + ':' + pid + role;
  }
  
  // Check if contribution data changed (for detecting revisions)
  function _contributionDataChanged(existingContrib, newPlay, isInvalid) {
    if (!existingContrib) return true;
    
    // If validity changed, it's a revision
    if (!!existingContrib.isInvalid !== !!isInvalid) return true;
    // Provider revisions can toggle only the TD marker while retaining text and
    // sparse stat rows.  That still requires replacement/alert reconciliation.
    if (!!existingContrib.isTd !== !!newPlay.is_td) return true;
    
    // Compare stat lines
    var oldLine = existingContrib.line || {};
    var newLine = newPlay.stat_line || {};
    
    // Key stats to compare
    var keys = ['rec', 'rec_yds', 'rec_td', 'targets', 'carries', 'rush_yds', 'rush_td',
                'pass_yds', 'pass_td', 'int', 'pass_2pt', 'rush_2pt', 'rec_2pt',
                'fgm', 'fg_yds', 'fg_long',
                'fgm_0_19', 'fgm_20_29', 'fgm_30_39', 'fgm_0_39', 'fgm_40_49',
                'fgm_50_59', 'fgm_50p', 'fgm_60p', 'xpm', 'sacks', 'def_int', 'fum_rec', 'def_td', 'fum_lost', 'sack_yds', 'fg_blocked', 'def_safety'];
    
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i];
      var oldVal = parseFloat(oldLine[k] || 0);
      var newVal = parseFloat(newLine[k] || 0);
      if (Math.abs(oldVal - newVal) > 0.001) return true;
    }
    
    // Compare play text (for corrections)
    var oldText = (existingContrib.rawPlayText || '').toLowerCase();
    var newText = (newPlay.play_text || '').toLowerCase();
    if (oldText !== newText) {
      // Text changed - check if it's meaningful (not just formatting)
      if (oldText.replace(/\s+/g, ' ') !== newText.replace(/\s+/g, ' ')) {
        return true;
      }
    }

    // Clip stamps land minutes after the play (the matcher, then the
    // media fill) and change nothing above, so without this the
    // contribution is skipped forever and the card keeps whatever clip
    // state it first rendered with: no button, or the tweet embed long
    // after the native video exists.
    if ((existingContrib.clipTweetId || '') !== (newPlay.clip_tweet_id || '')) return true;
    if ((existingContrib.clipVideoUrl || '') !== (newPlay.clip_video_url || '')) return true;
    if ((existingContrib.clipPosterUrl || '') !== (newPlay.clip_poster_url || '')) return true;

    // A review can restate only the penalty ruling (enforced -> declined)
    // on an otherwise identical line; the card's penalty line must follow.
    if (JSON.stringify(existingContrib.penalty || null) !== JSON.stringify(newPlay.penalty || null)) return true;

    return false;
  }
  
  // Get description for nullified plays
  function _getNullifiedDesc(playState, rawPlayText) {
    if (playState === 'OVERTURNED') {
      return 'Play overturned by replay review';
    }
    if (playState === 'NULLIFIED') {
      return 'Play nullified by penalty';
    }
    if (playState === 'NO_PLAY') {
      // Check for specific pre-snap penalties
      var text = (rawPlayText || '').toLowerCase();
      if (text.indexOf('false start') >= 0) return 'False start · No Play';
      if (text.indexOf('delay of game') >= 0) return 'Delay of game · No Play';
      if (text.indexOf('encroachment') >= 0) return 'Encroachment · No Play';
      if (text.indexOf('offsides') >= 0) return 'Offsides · No Play';
      return 'No Play';
    }
    if (playState === 'CORRECTED') {
      return 'Stat correction';
    }
    return 'No Play';
  }

  // Select primary actor for a grouped NFL play based on fantasy relevance hierarchy
  function _selectPrimaryActor(contributions) {
    if (!contributions || !contributions.length) return null;
    if (contributions.length === 1) return contributions[0];
    // A defensive TD on a turnover is the play: on a pick-six or a
    // scoop-and-score the defense scored (~+8), which outweighs the
    // offender's turnover penalty below. The turnover-context gate keeps
    // a stray def_td stat (e.g. a cumulative teamStats figure riding an
    // offensive TD play) from ever stealing an offensive scorer's
    // headline; a return TD has no turnover context and still wins
    // through the defTD branch further down.
    var turnoverCtx = contributions.some(function(c) {
      return c.line.int > 0 || c.line.fum_lost > 0 || c.line.def_int > 0 || c.line.fum_rec > 0;
    });
    var defTD = contributions.find(function(c) { return c.line.def_td > 0; });
    if (defTD && turnoverCtx) return defTD;
    // A safety is the defense's score too (+2): the DST headlines it,
    // ahead of the ball carrier's negative yardage on a rush or a catch
    // in his own end zone. (Sack / incomplete-pass safeties already
    // resolved to the DST, since those rows match no yardage branch.)
    var defSafety = contributions.find(function(c) { return c.line.def_safety > 0; });
    if (defSafety) return defSafety;
    // A lost fumble is the play: the fumbler headlines it, ahead of the
    // yards he gained on the way (same treatment as a QB's interception).
    var fumLost = contributions.find(function(c) { return c.line.fum_lost > 0; });
    if (fumLost) return fumLost;
    // An interception is the play too: the QB who threw the pick headlines
    // it (and takes the negative points), ahead of the intended receiver's
    // bare target, which scores nothing.
    var passInt = contributions.find(function(c) { return c.line.int > 0; });
    if (passInt) return passInt;
    // Hierarchy: receiver > rusher > QB > kicker > DEF
    var recTD = contributions.find(function(c) { return c.line.rec_td > 0; });
    if (recTD) return recTD;
    var rec = contributions.find(function(c) { return c.line.rec > 0; });
    if (rec) return rec;
    var target = contributions.find(function(c) { return c.line.targets > 0 && !c.line.rec; });
    if (target) return target;
    var rushTD = contributions.find(function(c) { return c.line.rush_td > 0; });
    if (rushTD) return rushTD;
    var rush = contributions.find(function(c) { return c.line.carries > 0; });
    if (rush) return rush;
    var passTD = contributions.find(function(c) { return c.line.pass_td > 0; });
    if (passTD) return passTD;
    var pass = contributions.find(function(c) { return c.line.pass_yds > 0; });
    if (pass) return pass;
    if (defTD) return defTD;
    // A sacks-only DST row (the Tank01 extractor's text fallback emits
    // one where the ESPN path emits none) must not headline a plain sack
    // over the sacked QB: his sack_yds row below is the headline, the
    // ESPN treatment. The DST row still counts in totals; it just does
    // not win this branch when the QB's own sack row is present.
    var sackedQB = contributions.find(function(c) { return c.line.sack_yds < 0; });
    var defPlay = contributions.find(function(c) {
      if (c.line.def_int || c.line.fum_rec || c.line.def_safety) return true;
      return c.line.sacks && !sackedQB;
    });
    if (defPlay) return defPlay;
    // Standalone two-point conversion: the conversion actors carry only
    // the *_2pt keys, which no branch above matches, so without this tier
    // the headline fell to contribution order. Mirror the TD logic:
    // receiver, then rusher, then passer.
    var rec2pt = contributions.find(function(c) { return c.line.rec_2pt > 0; });
    if (rec2pt) return rec2pt;
    var rush2pt = contributions.find(function(c) { return c.line.rush_2pt > 0; });
    if (rush2pt) return rush2pt;
    var pass2pt = contributions.find(function(c) { return c.line.pass_2pt > 0; });
    if (pass2pt) return pass2pt;
    var kick = contributions.find(function(c) { return c.line.fgm || c.line.xpm || c.line.fgmiss; });
    if (kick) return kick;
    // A sack is the QB's play even when the only other row is an empty
    // mention (e.g. his own team's fumble recovery on the play): his
    // negative sack yards headline over the pid-order fallback.
    if (sackedQB) return sackedQB;
    return contributions[0];
  }

  // Yards a QB lost on a sack, read off the booth line ("... sacked at
  // BUF 25 for -8 yards", "... for a loss of 8 yards"). Used for stored
  // plays extracted before sack_yds existed, whose stat line is empty.
  function _sackYdsFromText(text) {
    var t = String(text || '');
    if (!/sacked/i.test(t)) return 0;
    var loss = t.match(/for\s+a\s+loss\s+of\s+(\d+)/i);
    if (loss) return -parseInt(loss[1], 10);
    var yds = t.match(/sacked\b[^.]*?for\s+(-?\d+|no gain)/i);
    if (!yds) return 0;
    return yds[1].toLowerCase() === 'no gain' ? 0 : parseInt(yds[1], 10);
  }

  // Improve play description with fantasy-focused copy
  // Helper to check if play is nullified
  function _isPlayNullified(event) {
    return event && (event.isNullified || event.playState !== 'VALID');
  }
  
  function _improvePlayDesc(primary, contributions, rawText) {
    var line = primary.line || {};
    var pos = primary.pos;
    var yds = Math.round(line.rec_yds || line.rush_yds || line.pass_yds || 0);
    // Two-point conversion (only when this actor's whole contribution is the
    // conversion -- a TD scorer who also ran the try still headlines the TD).
    if ((line.pass_2pt || line.rush_2pt || line.rec_2pt) && !line.rec_td && !line.rush_td && !line.pass_td) {
      if (line.rec_2pt) {
        var cqb = contributions.find(function(c) { return c.line.pass_2pt > 0 && c.pid !== primary.pid; });
        return 'Two-point conversion' + (cqb ? ' from ' + cqb.name : '');
      }
      if (line.pass_2pt) {
        var cwr = contributions.find(function(c) { return c.line.rec_2pt > 0 && c.pid !== primary.pid; });
        return 'Two-point conversion' + (cwr ? ' to ' + cwr.name : '');
      }
      return 'Two-point conversion';
    }
    // Fumble lost (the fumbler is primary; his yards on the play still
    // show in the stat line, but the turnover is the description)
    if (line.fum_lost > 0) {
      if (line.rec > 0) return 'Fumble lost on reception';
      if (line.carries > 0) return yds !== 0 ? Math.abs(yds) + '-yard run · fumble lost' : 'Fumble lost';
      if (line.sack_yds) return 'Sacked · fumble lost';
      return 'Fumble lost';
    }
    // Sack (QB primary): never show the raw booth line ("(Shotgun)
    // C.Williams sacked at BUF 25 for -8 yards (sack split by ...)").
    // Name the loss only -- no formation, no spot, no sacker credit.
    if (pos === 'QB' && (line.sack_yds || /sacked/i.test(rawText || ''))) {
      if (/\bsafety\b/i.test(rawText || '')) return 'Sacked in the end zone · Safety';
      var sackYds = Math.round(line.sack_yds || _sackYdsFromText(rawText));
      if (sackYds < 0) {
        return 'Sacked for a loss of ' + Math.abs(sackYds) + (Math.abs(sackYds) === 1 ? ' yard' : ' yards');
      }
      return 'Sacked for no gain';
    }
    // Receiving TD
    if (line.rec_td > 0 && line.rec > 0) {
      var qb = contributions.find(function(c) { return c.line.pass_td > 0 && c.pid !== primary.pid; });
      var qbName = qb ? qb.name : '';
      return yds > 0
        ? yds + '-yard TD reception' + (qbName ? ' from ' + qbName : '')
        : 'TD reception' + (qbName ? ' from ' + qbName : '');
    }
    // Completed pass (receiver primary)
    if (line.rec > 0) {
      var qb2 = contributions.find(function(c) { return (c.line.pass_yds > 0 || c.line.pass_td > 0) && c.pid !== primary.pid; });
      var qbName2 = qb2 ? qb2.name : '';
      // Handle negative yardage
      if (yds < 0) {
        return Math.abs(yds) + '-yard loss on reception' + (qbName2 ? ' from ' + qbName2 : '');
      }
      return yds > 0
        ? yds + '-yard reception' + (qbName2 ? ' from ' + qbName2 : '')
        : 'Reception' + (qbName2 ? ' from ' + qbName2 : '');
    }
    // Incomplete target
    if (line.targets > 0 && !line.rec) {
      var qb3 = contributions.find(function(c) { return c.pos === 'QB' && c.pid !== primary.pid; });
      var qbName3 = qb3 ? qb3.name : '';
      // An intercepted pass is not an ordinary incomplete target: the QB's
      // pick (or the DEF's interception) is the play. Say so, or the
      // intended receiver's log shows a phantom 4th incomplete target the
      // box score never credited.
      var picked = contributions.some(function(c) { return (c.line && (c.line.int > 0 || c.line.def_int > 0)); });
      if (picked) return 'Target' + (qbName3 ? ' from ' + qbName3 : '') + ' · intercepted';
      return 'Target' + (qbName3 ? ' from ' + qbName3 : '') + ' · incomplete';
    }
    // Rushing TD
    if (line.rush_td > 0 && line.carries > 0) {
      return yds > 0 ? yds + '-yard rushing TD' : 'Rushing TD';
    }
    // Rush
    if (line.carries > 0) {
      if (yds < 0 && /\bsafety\b/i.test(rawText || '')) return 'Tackled in the end zone · Safety';
      if (yds < 0) {
        var lossAbs = Math.abs(yds);
        var lossYds = lossAbs + (lossAbs === 1 ? ' yard' : ' yards');
        if (pos === 'QB') {
          return /kneel/i.test(rawText || '')
            ? 'Kneels for a loss of ' + lossYds
            : 'Scramble for a loss of ' + lossYds;
        }
        return 'Is stuffed for a loss of ' + lossYds;
      }
      if (pos === 'QB') return yds > 0 ? yds + '-yard scramble' : 'Scramble for no gain';
      return yds > 0 ? yds + '-yard run' : 'Run for no gain';
    }
    // Interception
    if (line.int > 0) return 'Pass intercepted';
    // Passing TD (QB primary - rare, only when no receiver mapped)
    if (line.pass_td > 0) return yds > 0 ? yds + '-yard TD pass' : 'TD pass';
    // Completed pass (QB primary -- the receiver did not resolve, so no
    // receiver branch above could name the play)
    if (line.pass_yds < 0) {
      var passLoss = Math.abs(Math.round(line.pass_yds));
      return 'Completed pass for a loss of ' + passLoss + (passLoss === 1 ? ' yard' : ' yards');
    }
    if (line.pass_yds > 0) return 'Completes a pass for ' + yds + (yds === 1 ? ' yard' : ' yards');
    // Spike (an incompletion by the book, but not a failed throw)
    if (pos === 'QB' && /spiked?\b/i.test(rawText || '')) return 'Spiked to stop the clock';
    // Incomplete pass with no resolved target: the QB's line is pass_att
    // only. Name it instead of leaking the raw booth line.
    if (line.pass_att > 0) return 'Pass incomplete';
    // Kicker
    if (line.fgm > 0) {
      var dist = Math.round(line.fg_long || line.fg_yds || 0);
      return dist > 0 ? dist + '-yard field goal' : 'Field goal';
    }
    if (line.xpm > 0) return 'Extra point';
    if (pos === 'K' && /extra point is blocked/i.test(rawText || '')) return 'Extra point blocked';
    if (line.fg_blocked > 0 || (line.fgmiss > 0 && /blocked/i.test(rawText || ''))
        || (pos === 'K' && /field goal is blocked/i.test(rawText || ''))) {
      var blkMatch = /(\d+)\s*yard field goal/i.exec(rawText || '');
      var blkDist = Math.round(line.fgmiss_yds || (blkMatch ? blkMatch[1] : 0));
      return blkDist > 0 ? (blkDist + '-yard field goal blocked') : 'Field goal blocked';
    }
    if (line.fgmiss > 0) {
      var missDist = Math.round(line.fgmiss_yds || 0);
      return missDist > 0 ? ('Misses a ' + missDist + '-yard field goal') : 'Misses a field goal';
    }
    // DEF - improved sack description
    if (line.sacks > 0 || line.sack > 0) {
      var sackCount = line.sacks || line.sack || 0;
      // Try to find QB being sacked
      var qb = contributions.find(function(c) { return c.pos === 'QB' && c.pid !== primary.pid; });
      var qbName = qb ? qb.name : '';
      if (sackCount === 1) {
        return qbName ? 'Sack of ' + qbName : 'Sack';
      }
      return sackCount + ' sacks';
    }
    if (line.def_int > 0) return 'Interception';
    if (line.fum_rec > 0) return 'Fumble recovery';
    if (line.def_safety > 0) return 'Safety';
    if (line.def_td > 0) return 'Defensive TD';
    // Fallback to raw or generic
    if (rawText) return rawText;
    var info = _describe(line, pos);
    return info ? info.desc : 'Play';
  }
  
  // Rebuild cumulative stats from valid PBP contributions
  function _rebuildCumulativeStats(pid, upToSeq, gameId) {
    if (!pid || !gameId) return null;
    
    var validContribs = _pbpHistory.filter(function(c) {
      return c.pid === pid && 
             c.gameId === gameId && 
             !c.isInvalid && 
             c.seq <= upToSeq;
    });
    
    if (validContribs.length === 0) return null;
    
    // Sort by seq
    validContribs.sort(function(a, b) { return a.seq - b.seq; });
    
    // Sum up stats
    var cume = {
      rec: 0, rec_yds: 0, rec_td: 0, targets: 0,
      carries: 0, rush_yds: 0, rush_td: 0,
      pass_yds: 0, pass_td: 0, pass_att: 0, pass_cmp: 0, int: 0,
      pass_2pt: 0, rush_2pt: 0, rec_2pt: 0,
      fgm: 0, fga: 0, xpm: 0, xpa: 0,
      fgm_0_19: 0, fgm_20_29: 0, fgm_30_39: 0, fgm_0_39: 0,
      fgm_40_49: 0, fgm_50_59: 0, fgm_50p: 0, fgm_60p: 0,
      fgmiss: 0, fgmiss_yds: 0,
      fgmiss_0_19: 0, fgmiss_20_29: 0, fgmiss_30_39: 0, fgmiss_0_39: 0,
      fgmiss_40_49: 0, fgmiss_50_59: 0, fgmiss_50p: 0, fgmiss_60p: 0,
      sacks: 0, def_int: 0, fum_rec: 0, def_td: 0, fum_lost: 0, sack_yds: 0, fg_blocked: 0, def_safety: 0
    };
    
    validContribs.forEach(function(c) {
      var line = c.line || {};
      Object.keys(cume).forEach(function(k) {
        cume[k] += parseFloat(line[k] || 0);
      });
    });
    
    return cume;
  }

  // Calculate post-play cumulative fantasy total from play.cume stats
  function _cumeToFantasyPts(cume, scoring, pos) {
    if (!cume || typeof cume !== 'object') return null;
    return parseFloat(_lineToPts(cume, scoring, pos).toFixed(2));
  }
  
  // Recalculate fantasy totals after play revision
  function _recalculateTotals(pid, gameId, newData, scoring) {
    if (!pid || !gameId) return null;
    
    // Find latest seq for this player in this game
    var latestSeq = -1;
    _pbpHistory.forEach(function(c) {
      if (c.pid === pid && c.gameId === gameId && c.seq > latestSeq) {
        latestSeq = c.seq;
      }
    });
    
    if (latestSeq < 0) return null;
    
    // Rebuild cumulative stats
    var cume = _rebuildCumulativeStats(pid, latestSeq, gameId);
    if (!cume) return null;
    
    var pos = _pos(pid);
    return _cumeToFantasyPts(cume, scoring, pos);
  }

  // Synthetic event for a punt / kickoff play that produced no player
  // contributions (the common case: the extractor retains every kick as
  // one play-level row). A routine kick becomes a thin possession / spot
  // transition -- never a card. A special kick (return TD, turnover on
  // the return, blocked punt, onside recovery, big return) becomes a
  // compact special-teams card headlined by the returner when he
  // resolved, else by the D/ST unit; a special kick with neither still
  // gets the card, because the play itself is the news.
  function _kickSyntheticEvent(playKey, play, kick, gid, newData, tags, scFor) {
    var epoch = _kickoffEpoch(gid, newData, '');
    var base = {
      playId: playKey, fromPbp: true, gameId: gid,
      seq: play.seq != null ? play.seq : 0,
      playSortTs: _playWallTime(epoch, play.quarter, play.clock),
      detectedAt: Date.now(),
      gameQuarter: play.quarter || '', gameClock: play.clock || '',
      down: play.down || '', distance: play.distance || '',
      yardLine: play.yard_line || '',
      contributions: [], isNullified: false,
      playState: play.play_state || 'VALID',
      scoreHome: play.score_home != null ? play.score_home : null,
      scoreAway: play.score_away != null ? play.score_away : null,
      line: {}, statLine: {}, cume: null, cumeStatLine: null,
      clipTweetId: '', clipUrl: '', clipVideoUrl: '', clipPosterUrl: '',
      penalty: play.penalty || null,
      impact: '', kick: kick
    };
    if (!kick.special) {
      var recv = kick.recv_team || '';
      var spot = String(play.end_yard_line || '');
      var spotTxt = '';
      if (spot && recv) {
        var sm = spot.match(/^([A-Z]{2,3})\s+(.+)$/);
        spotTxt = sm && sm[1] === recv ? 'at its ' + sm[2] : 'at the ' + spot;
      } else if (spot) {
        spotTxt = 'at the ' + spot;
      }
      var note = kick.touchback ? 'Touchback'
        : kick.fair_catch ? 'Fair catch'
        : kick.downed ? 'Downed'
        : kick.out_of_bounds ? 'Out of bounds' : '';
      var desc = (kick.kind === 'punt' ? 'Punt' : 'Kickoff')
        + (note ? ' · ' + note : '')
        + (recv ? ' · ' + recv + ' ball' : '')
        + (spotTxt ? ' ' + spotTxt : '');
      return Object.assign(base, {
        pid: '', name: '', pos: '', nflTeam: '', rosterId: '', owner: '', league: '',
        mine: false, opp: false, kind: 'transition', transition: true,
        stats: [], pts: 0, totalPts: 0, desc: desc
      });
    }
    var headlineTeam = kick.headline_team || kick.recv_team || '';
    var headlinePid = kick.returner_pid || '';
    if (!headlinePid && headlineTeam) {
      var info = newData.player_info || {};
      Object.keys(info).some(function(p) {
        var pi = info[p] || {};
        if (String(pi.pos || '').toUpperCase() === 'DEF'
            && String(pi.team || '').toUpperCase() === String(headlineTeam).toUpperCase()) {
          headlinePid = p;
          return true;
        }
        return false;
      });
    }
    // Clean card text synthesized from the kick classification -- never
    // the raw booth line, which drags in the punt distance, the landing
    // spot and the tackler credit ("T.Taylor punts 50 yards to BUF 10.
    // K.Shakir to BUF 35 for 25 yards (T.Taylor).").
    var kickLabel = kick.kind === 'punt' ? 'Punt' : 'Kickoff';
    var retYds = kick.return_yards != null ? Math.round(kick.return_yards) : null;
    var specialDesc = kick.special === 'blocked'
      ? (kick.kind === 'punt' ? 'Blocked punt' : 'Blocked kick')
      : kick.special === 'return_td'
        ? kickLabel + ' return TD' + (retYds ? ' · ' + retYds + ' yards' : '')
        : kick.special === 'turnover'
          ? kickLabel + ' return · fumble lost'
          : kick.special === 'onside'
            ? 'Onside kick recovered' + (headlineTeam ? ' by ' + headlineTeam : '')
            : kickLabel + ' return' + (retYds != null ? ' · ' + retYds + ' yards' : '');
    var rid = headlinePid ? (tags.pidToRoster[headlinePid] || '') : '';
    // Headline name: _name() falls back to the raw pid when the returner
    // is missing from player_info (a returner on no viewable roster, e.g.
    // a recently signed Texan), which headlined one card "11320". A
    // numeric ID is never a name: prefer the server's resolved returner
    // name (full name when it resolved him, else his booth abbreviation
    // from the play text), then the unit label.
    var rawName = headlinePid ? _name(headlinePid) : '';
    var resolvedName = (rawName && rawName !== headlinePid
      && !/^\d+$/.test(String(rawName).trim())) ? rawName : '';
    var retName = (kick.returner_name && !/^\d+$/.test(String(kick.returner_name).trim()))
      ? kick.returner_name : '';
    return Object.assign(base, {
      pid: headlinePid,
      name: resolvedName || retName
        || (headlineTeam ? headlineTeam + ' DEF' : 'Special teams'),
      pos: headlinePid ? _pos(headlinePid) : '',
      nflTeam: headlinePid ? _team(headlinePid) : headlineTeam,
      rosterId: rid, owner: rid ? _ownerName(rid) : '',
      league: rid ? _leagueOfRid(rid) : '',
      mine: rid ? tags.my.has(rid) : false,
      opp: rid ? tags.opp.has(rid) : false,
      kind: 'special', specialTeams: kick.special,
      stats: [], pts: 0,
      totalPts: headlinePid
        ? parseFloat(_totalPtsForPid(headlinePid, scFor(headlinePid), newData).toFixed(2)) : 0,
      desc: specialDesc
    });
  }

  function _eventsFromPbp(newData, tags, scFor) {
    var byGame = newData.pbp_by_game || {};
    var newContributions = [];
    var revisedPlayKeys = new Set(); // Track plays that need updates

    // Play-level punt / kickoff rows (pid-less by design): index them by
    // play key so group cards can be stamped and row-less kicks can get
    // their synthetic transition / special-teams events below.
    var kickByKey = {};
    Object.keys(byGame).forEach(function(gid) {
      (byGame[gid] || []).forEach(function(play) {
        if (play && play.play_kind && play.kick) {
          kickByKey[_nflPlayKey(play, gid)] = { play: play, kick: play.kick, gid: gid };
        }
      });
    });

    // Process new contributions
    Object.keys(byGame).forEach(function(gid) {
      _pbpGames[gid] = true;
      (byGame[gid] || []).forEach(function(play) {
        var pid = _pidFromPlayName(play, newData);
        if (!pid || pid === '0') return;
        
        // Roster ownership is OPTIONAL metadata - do not gate on it
        var rid = tags.pidToRoster[pid] || '';
        
        var contribKey = _contributionKey(play, gid, pid);
        var playKey = _nflPlayKey(play, gid);
        var playState = play.play_state || 'VALID';
        var isInvalid = playState === 'NO_PLAY' || playState === 'NULLIFIED' || playState === 'OVERTURNED';
        
        // Check if this is a revision of an existing contribution
        var existingContrib = _contributionsByKey[contribKey];
        var isRevision = !!existingContrib;
        
        // For invalid plays (NO_PLAY, NULLIFIED, OVERTURNED), create zeroed contribution
        if (isInvalid) {
          // If we've seen this contribution before and it was valid, this is a revision
          if (existingContrib && !existingContrib.isInvalid) {
            isRevision = true;
          }
          // Skip creating new invalid contributions unless it's a revision
          if (!isRevision) return;
        }
        
        // Check if contribution data changed (for revisions)
        if (isRevision) {
          var dataChanged = _contributionDataChanged(existingContrib, play, isInvalid);
          if (!dataChanged) return; // No change, skip
        }
        
        // Mark as seen after validation
        _seenContributions.add(contribKey);
        var line = play.stat_line || {};
        var scoring = scFor(pid);
        var pos = _pos(pid);
        // Stored plays extracted before sack_yds existed carry an empty
        // line for the sacked QB; recover the lost yards from the booth
        // text so the card scores and describes the sack, not a raw 0.
        if (pos === 'QB' && !line.sack_yds && !line.rush_yds && !line.pass_yds) {
          var _sackYds = _sackYdsFromText(play.play_text);
          if (_sackYds) line = Object.assign({}, line, { sack_yds: _sackYds });
        }
        var pts = parseFloat(_lineToPts(line, scoring, pos).toFixed(2));
        // A pure FG miss is a fantasy contribution only when this league
        // penalizes it (pts < 0). At a 0 miss rate it is a scoreless snap:
        // no contribution, no card — the same treatment as any play that
        // produces nothing under the league's scoring.
        var _missOnly = _n(line.fgmiss) > 0 && !_n(line.fgm) && !_n(line.xpm)
          && !_n(line.pass_yds) && !_n(line.pass_td) && !_n(line.rush_yds)
          && !_n(line.rush_td) && !_n(line.rec) && !_n(line.rec_yds)
          && !_n(line.rec_td) && !_n(line.def_td) && !_n(line.int)
          && !_n(line.fum_lost);
        if (_missOnly && !(pts < 0)) return;
        // Post-play total: use cume if available, else fall back to current total
        var cumePts = _cumeToFantasyPts(play.cume, scoring, pos);
        var totalPts = cumePts !== null ? cumePts : parseFloat(_totalPtsForPid(pid, scoring, newData).toFixed(2));
        var isTwoPoint = !!(line.pass_2pt || line.rush_2pt || line.rec_2pt);
        // A two-point conversion is its own event kind -- never 'td' -- so it can
        // never trigger a TD alert (Part 4) even when it appears as a standalone
        // event rather than a secondary contributor under the touchdown card.
        var kind = play.is_td ? 'td'
                 : ((line.int > 0 || line.fum_lost > 0 || line.sack_yds < 0 || (line.fgmiss > 0 && pts < 0)) ? 'neg'
                 : (isTwoPoint ? 'two_point'
                 : ((line.rec || line.carries || line.pass_yds || line.fgm || line.sacks || line.sack
                     || line.def_td || line.def_int || line.fum_rec) ? 'gain' : 'target')));
        var stats = [];
        if (line.rec) stats.push('reception');
        if (line.carries) stats.push('carry');
        if (line.pass_yds || line.pass_td) stats.push('pass');
        if (play.is_td || line.pass_td || line.rush_td || line.rec_td || line.def_td) stats.push('td');
        if (isTwoPoint) stats.push('two_point');
        if (line.int || line.def_int) stats.push('int');
        if (line.fum_lost) stats.push('fumble');
        if (line.fum_rec) stats.push('fumble_rec');
        if (line.targets && !line.rec) stats.push('target');
        if (line.fgm || line.xpm || line.fgmiss) stats.push('kick');
        if (line.sacks || line.sack || line.sack_yds) stats.push('sack');
        var contrib = {
          pid: pid, name: _name(pid), pos: pos, nflTeam: _team(pid),
          rosterId: rid || '', owner: rid ? _ownerName(rid) : '', league: rid ? _leagueOfRid(rid) : '',
          mine: rid ? tags.my.has(rid) : false, opp: rid ? tags.opp.has(rid) : false,
          line: line, pts: pts, kind: kind, stats: stats,
          isTwoPoint: isTwoPoint,
          contribRole: play.contrib_role || '',
          playKey: playKey,
          contribKey: contribKey,
          rawPlayText: play.play_text || '', isTd: !!play.is_td,
          // Penalty clauses parsed server-side from the booth text
          // (utils.scorezone._penalties_from_text); null when the play
          // had no foul, so cards render the line only when it is real.
          penalty: play.penalty || null,
          quarter: play.quarter || ((newData.player_info || {})[pid] || {}).game_quarter || '',
          clock: play.clock || ((newData.player_info || {})[pid] || {}).game_clock || '',
          down: play.down || '',
          distance: play.distance || '',
          yardLine: play.yard_line || '',
          seq: play.seq != null ? play.seq : 0,
          gameId: gid,
          kickoffEpoch: _kickoffEpoch(gid, newData, pid),
          cume: play.cume || null,
          cumeStatLine: play.cume || null,
          // Provider-stamped score after this play (ESPN homeScore/awayScore
          // carried through by the extractor); null when the source did not
          // send one, in which case _scoreStrForEvent derives it.
          scoreHome: (play.score_home != null ? play.score_home : null),
          scoreAway: (play.score_away != null ? play.score_away : null),
          // Matched TD clip (server-side matcher), empty when no clip exists.
          clipTweetId: play.clip_tweet_id || '',
          clipUrl: play.clip_url || '',
          clipVideoUrl: play.clip_video_url || '',
          clipPosterUrl: play.clip_poster_url || '',
          totalPts: totalPts,
          scoring: scoring,
          playState: playState,
          isInvalid: isInvalid,
          isRevision: isRevision
        };
        contrib.playSortTs = _playWallTime(contrib.kickoffEpoch, contrib.quarter, contrib.clock);
        contrib.detectedAt = existingContrib ? existingContrib.detectedAt : Date.now();
        
        // Store in global contribution map
        _contributionsByKey[contribKey] = contrib;
        
        newContributions.push(contrib);
        
        // Add to history only if not a revision
        if (!isRevision) {
          _pbpHistory.push(contrib);
        }
        
        // Mark play for update
        revisedPlayKeys.add(playKey);
      });
    });
    // Merge new contributions into canonical play groups
    newContributions.forEach(function(c) {
      var group = _playGroupsByKey[c.playKey];
      if (!group) {
        var contribsByKey = {};
        contribsByKey[c.contribKey] = c;
        _playGroupsByKey[c.playKey] = {
          contributionsByKey: contribsByKey,
          needsUpdate: true,
          gameId: c.gameId,
          seq: c.seq,
          playSortTs: c.playSortTs,
          detectedAt: c.detectedAt,
          playState: c.playState
        };
      } else {
        // Update or add contribution
        if (!group.contributionsByKey) {
          // Migrate old structure
          group.contributionsByKey = {};
          (group.contributions || []).forEach(function(old) {
            group.contributionsByKey[old.contribKey] = old;
          });
        }
        group.contributionsByKey[c.contribKey] = c;
        group.needsUpdate = true;
        // Update gameId/seq/playState from latest contribution
        if (c.gameId) group.gameId = c.gameId;
        if (c.seq != null) group.seq = c.seq;
        if (c.playState) group.playState = c.playState;
        // A revision may correct metadata, but a parsing failure must never
        // replace the first-known stable chronology with browser "now".
        if (group.playSortTs == null && c.playSortTs != null) group.playSortTs = c.playSortTs;
        if (group.detectedAt == null) group.detectedAt = c.detectedAt;
      }
    });
    
    // Mark revised plays for update
    revisedPlayKeys.forEach(function(playKey) {
      var group = _playGroupsByKey[playKey];
      if (group) group.needsUpdate = true;
    });
    // Generate/update events for plays that need it
    var events = [];
    Object.keys(_playGroupsByKey).forEach(function(playKey) {
      var group = _playGroupsByKey[playKey];
      if (!group.needsUpdate) return;
      group.needsUpdate = false;
      
      // Derive contributions array from contributionsByKey
      var contribs = group.contributionsByKey 
        ? Object.keys(group.contributionsByKey).map(function(k) { return group.contributionsByKey[k]; })
        : (group.contributions || []);
      contribs.sort(_contributionCompare);
      
      // Filter out invalid contributions for primary selection
      var validContribs = contribs.filter(function(c) { return !c.isInvalid; });

      // Provider-stamped score after this play, from any of its rows (all
      // rows of one play share the extractor's base stamp).
      var stamped = null;
      for (var _ci = 0; _ci < contribs.length; _ci++) {
        if (contribs[_ci].scoreHome != null && contribs[_ci].scoreAway != null) {
          stamped = contribs[_ci];
          break;
        }
      }
      // Matched TD clip, from any of the play's rows (same stamp logic).
      var clipSrc = null;
      for (var _ki = 0; _ki < contribs.length; _ki++) {
        if (contribs[_ki].clipTweetId) { clipSrc = contribs[_ki]; break; }
      }
      // Penalty clauses, from any of the play's rows (extractor stamps
      // the same list on every row of the play).
      var penSrc = null;
      for (var _pi2 = 0; _pi2 < contribs.length; _pi2++) {
        if (contribs[_pi2].penalty && contribs[_pi2].penalty.length) { penSrc = contribs[_pi2]; break; }
      }

      // If all contributions are invalid, mark play as nullified
      var playState = group.playState || 'VALID';
      var isNullified = playState !== 'VALID' || validContribs.length === 0;
      
      if (isNullified) {
        // Create nullified event
        var firstContrib = contribs[0];
        if (!firstContrib) return;
        
        var isNewPlay = !_seenPlayIds.has(playKey);
        if (isNewPlay) _seenPlayIds.add(playKey);
        
        // Recalculate totals after nullification
        var recalcTotal = _recalculateTotals(
          firstContrib.pid, 
          firstContrib.gameId, 
          newData, 
          firstContrib.scoring
        );
        
        var nullifiedEvent = {
          pid: firstContrib.pid,
          name: firstContrib.name,
          pos: firstContrib.pos,
          nflTeam: firstContrib.nflTeam,
          rosterId: firstContrib.rosterId,
          owner: firstContrib.owner,
          league: firstContrib.league,
          mine: firstContrib.mine,
          opp: firstContrib.opp,
          line: {},
          playSortTs: group.playSortTs != null ? group.playSortTs : firstContrib.playSortTs,
          detectedAt: group.detectedAt || firstContrib.detectedAt,
          gameQuarter: firstContrib.quarter,
          gameClock: firstContrib.clock,
          down: firstContrib.down,
          distance: firstContrib.distance,
          yardLine: firstContrib.yardLine,
          desc: _getNullifiedDesc(playState, firstContrib.rawPlayText),
          penalty: penSrc ? penSrc.penalty : null,
          kind: 'nullified',
          stats: [],
          pts: 0,
          statLine: {},
          cume: null,
          cumeStatLine: null,
          scoreHome: stamped ? stamped.scoreHome : null,
          scoreAway: stamped ? stamped.scoreAway : null,
          totalPts: recalcTotal !== null ? recalcTotal : 0,
          playId: playKey,
          fromPbp: true,
          contributions: contribs,
          isUpdate: !isNewPlay,
          isNullified: true,
          playState: playState,
          impact: '',
          gameId: group.gameId || firstContrib.gameId,
          seq: group.seq != null ? group.seq : firstContrib.seq
        };
        group.primaryEvent = nullifiedEvent;
        events.push(nullifiedEvent);
        return;
      }
      
      // Normal play processing with valid contributions
      var primary = _selectPrimaryActor(validContribs);
      if (!primary) return;
      
      var desc = _improvePlayDesc(primary, validContribs, primary.rawPlayText);
      // A grouped NFL play carries every fantasy contributor on the snap (e.g. a
      // passer + receiver, or a DST + the sacked QB), but the card is headlined
      // by the primary actor. Ownership must track that headline, not "any
      // contributor" -- otherwise a play where only a background contributor is
      // yours (your QB completing to an opponent's WR) headlines the opponent
      // yet reads as MY TEAM and leaks into the My Team filter. Secondary
      // contributors still surface via _secondaryContributors.
      var isNewPlay = !_seenPlayIds.has(playKey);
      if (isNewPlay) _seenPlayIds.add(playKey);

      var event = {
        pid: primary.pid,
        name: primary.name,
        pos: primary.pos,
        nflTeam: primary.nflTeam,
        rosterId: primary.rosterId,
        owner: primary.owner,
        league: primary.league,
        mine: !!primary.mine,
        opp: !!primary.opp,
        line: _gameLine(primary.pid),
        playSortTs: group.playSortTs != null ? group.playSortTs : primary.playSortTs,
        detectedAt: group.detectedAt || primary.detectedAt,
        gameQuarter: primary.quarter,
        gameClock: primary.clock,
        down: primary.down,
        distance: primary.distance,
        yardLine: primary.yardLine,
        desc: desc,
        kind: primary.kind,
        stats: primary.stats,
        pts: primary.pts,
        statLine: primary.line,
        cume: primary.cume,
        cumeStatLine: primary.cumeStatLine,
        scoreHome: stamped ? stamped.scoreHome : null,
        scoreAway: stamped ? stamped.scoreAway : null,
        totalPts: primary.totalPts,
        clipTweetId: clipSrc ? clipSrc.clipTweetId : '',
        clipUrl: clipSrc ? clipSrc.clipUrl : '',
        clipVideoUrl: clipSrc ? (clipSrc.clipVideoUrl || '') : '',
        clipPosterUrl: clipSrc ? (clipSrc.clipPosterUrl || '') : '',
        penalty: penSrc ? penSrc.penalty : null,
        playId: playKey,
        fromPbp: true,
        contributions: validContribs,
        isUpdate: !isNewPlay,
        isNullified: false,
        playState: playState,
        impact: '',
        gameId: group.gameId || primary.gameId,
        seq: group.seq != null ? group.seq : primary.seq
      };
      // A special punt / kickoff that also produced player rows (a
      // return TD's D/ST row, a lost fumble) keeps its normal card --
      // stamp it so the card renders as the special-teams play it is.
      var kickEnt = kickByKey[playKey];
      if (kickEnt && kickEnt.kick.special) {
        event.specialTeams = kickEnt.kick.special;
        event.kick = kickEnt.kick;
      }
      group.primaryEvent = event;
      events.push(event);
    });

    // Punt / kickoff plays with no player-card event of their own:
    // routine ones surface as thin transitions, special ones as
    // special-teams cards. A kick row that arrives after its play's
    // card already exists stamps that card in place instead.
    Object.keys(kickByKey).forEach(function(playKey) {
      var ent = kickByKey[playKey];
      var group = _playGroupsByKey[playKey];
      if (group && group.primaryEvent) {
        if (ent.kick.special && !group.primaryEvent.isNullified
            && group.primaryEvent.specialTeams !== ent.kick.special) {
          group.primaryEvent.specialTeams = ent.kick.special;
          group.primaryEvent.kick = ent.kick;
          events.push(Object.assign({}, group.primaryEvent, { isUpdate: true }));
        }
        return;
      }
      var sig = [ent.kick.special || '', ent.kick.return_yards,
                 ent.play.end_yard_line || '', ent.play.play_text || ''].join('|');
      var prev = _kickEventsByKey[playKey];
      if (prev && prev.sig === sig) return;
      var ev = _kickSyntheticEvent(playKey, ent.play, ent.kick, ent.gid, newData, tags, scFor);
      ev.isUpdate = !!prev;
      _kickEventsByKey[playKey] = { sig: sig, event: ev };
      events.push(ev);
    });

    // Reconcile each player's MOST RECENT running total to their authoritative
    // fantasy points. The PBP "cume" is a running sum of only the booth lines
    // our parser could score; a play whose text doesn't match a scoring pattern
    // (unusual phrasing, laterals, 2-pt tries, or yardage on plays we don't
    // model) is silently missed, so the cume drifts BELOW the player's real
    // total -- the mismatch users notice on a live card. The platform /
    // box-score total (_totalPtsForPid) is authoritative and current, so the
    // latest card must never show a total beneath it. Older cards keep their
    // through-that-play cume so the running-total progression stays intact.
    var _latestByPid = {};
    events.forEach(function(ev) {
      if (!ev || ev.isNullified || !ev.pid) return;
      var cur = _latestByPid[ev.pid];
      if (!cur || (ev.seq || 0) >= (cur.seq || 0)) _latestByPid[ev.pid] = ev;
    });
    Object.keys(_latestByPid).forEach(function(pid) {
      var ev = _latestByPid[pid];
      var auth = _totalPtsForPid(pid, scFor(pid), newData);
      if (!isNaN(auth) && auth > (_n(ev.totalPts) + 0.0001)) {
        ev.totalPts = parseFloat(auth.toFixed(2));
      }
    });
    return events;
  }

  // ── Alert history (on-site "Alerts" + local device signals) ─────────────────
  // The Alerts control represents MEANINGFUL ScoreZone alerts -- not the whole
  // Plays feed. Supported categories: my player's TD, opponent TD in my matchup,
  // meaningful injury changes, lead changes, and major milestones. Each entry
  // carries enough to render (time / type / player / desc / point delta /
  // league-matchup context) and a deterministic dedupe key so an alert never
  // fires twice across polls or a play revision.
  var ALERT_TD = 'TD', ALERT_OPP_TD = 'OPPONENT_TD', ALERT_INJURY = 'INJURY',
      ALERT_LEAD = 'LEAD_CHANGE', ALERT_MILESTONE = 'MILESTONE';
  function _pushAlert(entry) {
    if (!entry || !entry.key || _alertedKeys.has(entry.key)) return false;
    _alertedKeys.add(entry.key);
    _notifHistory.unshift({
      ts: entry.ts || Date.now(),
      key: entry.key,
      type: entry.type || ALERT_TD,
      // Legacy field kept so existing history CSS (.td/.score) still applies.
      kind: entry.kind || (entry.type === ALERT_TD ? 'td' : ''),
      name: entry.name || '',
      team: entry.team || '',
      desc: entry.desc || '',
      pts: (entry.pts != null ? entry.pts : 0),
      league: entry.league || '',
      matchup: entry.matchup || ''
    });
    if (_notifHistory.length > 50) _notifHistory = _notifHistory.slice(0, 50);
    try { localStorage.setItem('rz-notif-history', JSON.stringify(_notifHistory)); } catch (_) {}
    return true;
  }
  // Deterministic alert identity, e.g. td:{league}:{game}:{playId}.
  function _alertKey() {
    return Array.prototype.slice.call(arguments).map(function(x) {
      return String(x == null ? '' : x);
    }).join(':');
  }
  // Scoring-alert candidates from one poll batch. Each eligible event is
  // evaluated INDEPENDENTLY -- there is deliberately NO gate on the batch size,
  // so my TD still alerts when the same poll also carried the QB contribution,
  // another game's play, an injury, a lead change, or a revision. A two-point
  // conversion (kind 'two_point') and an overturned TD (kind 'nullified') are
  // NOT candidates, so a 2PT try never fires a TD alert and a tombstone never
  // re-alerts. Grouped play identity (one canonical playId per NFL scoring play)
  // plus the deterministic key means a passing TD's QB + receiver contributions
  // collapse to a single alert.
  function _scoringAlertCandidates(allEvents, leagueId) {
    var out = [];
    (allEvents || []).forEach(function(ev) {
      if (!ev || ev.kind !== 'td' || ev.isUpdate || ev.isNullified) return;
      if (!ev.mine && !ev.opp) return;
      var leagueCtx = ev.league || leagueId || '';
      var mine = !!ev.mine;
      var playRef = ev.playId || (ev.pid + ':' + (ev.ts || ''));
      out.push({
        ev: ev,
        type: mine ? ALERT_TD : ALERT_OPP_TD,
        key: _alertKey(mine ? 'td' : 'opp_td', leagueCtx, ev.gameId || '', playRef)
      });
    });
    return out;
  }

  function _detectChanges(newData, animationIntent) {
    var knownFeedIds = new Set(_feed.map(_eid));
    var tags = _rosterTags(newData);
    // Resolve scoring per player by league (user scope spans multiple leagues);
    // fall back to the single top-level scoring.
    var _sbl = newData.scoring_by_league, _pidLg = newData.pid_league || {};
    var _scFor = function(pid) {
      if (_sbl) {
        // Prefer the league of the roster this pid is tagged to (viewer-first),
        // so shared players don't inherit another league's last-write scoring.
        var rid = tags.pidToRoster[pid];
        var lid = null;
        if (rid) {
          var mm = (newData.matchups || []).find(function(x) { return String(x.roster_id) === String(rid); });
          if (mm && mm.league_id) lid = mm.league_id;
        }
        if (!lid) lid = _pidLg[pid];
        if (lid && _sbl[lid]) return _sbl[lid];
      }
      return newData.scoring || {};
    };
    var allEvents = [], handled = {};
    // Real play-by-play first (live / demo). Mark those games so we don't
    // also invent bulk-diff blurbs for the same snaps.
    var pbpEvents = _eventsFromPbp(newData, tags, _scFor);
    // No arbitrary limits - full PBP history retained
    // Separate new plays from updates
    var newPlays = [];
    var updates = [];
    pbpEvents.forEach(function(ev) {
      if (ev.isUpdate) {
        updates.push(ev);
      } else {
        newPlays.push(ev);
        allEvents.push(ev);
      }
      handled[ev.pid] = true;
    });
    // Update existing feed entries for plays that got new contributions
    updates.forEach(function(upd) {
      for (var i = 0; i < _feed.length; i++) {
        if (_feed[i].playId === upd.playId) {
          _feed[i] = upd;
          break;
        }
      }
    });
    Object.keys(newData.player_info || {}).forEach(function(pid) {
      var pi = newData.player_info[pid] || {};
      var newL = pi.stat_line;
      if (!newL) return;
      if (handled[pid]) return;
      var code = String(pi.game_code || '');
      var gid = pi.game_id || '';
      // Live/final: real play-by-play lines only -- never invent
      // boxscore-diff narratives or bulk "Scored X pts" cards.
      if (code === '1' || code === '2' || (gid && _pbpGames[gid])) {
        handled[pid] = true;
        return;
      }
      handled[pid] = true;
      var evs = _playsFromDiff(pid, _prevStats[pid] || {}, newL, tags, _scFor(pid));
      evs.forEach(function(ev) { allEvents.push(ev); });
    });
    (newData.matchups || []).forEach(function(m) {
      var pp = m.players_points || {};
      Object.keys(pp).forEach(function(pid) {
        if (handled[pid] || pid === '0') return;
        var info = newData.player_info[pid] || {};
        var gid = info.game_id || '';
        var code = String(info.game_code || '');
        // Live/final or any game with a PBP attempt: no bulk point dumps.
        if (code === '1' || code === '2' || (gid && _pbpGames[gid])) {
          handled[pid] = true;
          return;
        }
        var delta = parseFloat((parseFloat(pp[pid] || 0) - parseFloat(_prevPts[pid] || 0)).toFixed(2));
        if (delta <= 0.05) return;
        var rid = tags.pidToRoster[pid] || String(m.roster_id);
        allEvents.push({
          pid: pid, name: info.name || pid, pos: info.pos || '', nflTeam: info.team || '',
          rosterId: rid, owner: _ownerName(rid), league: _leagueOfRid(rid),
          desc: 'Scored ' + delta.toFixed(1) + ' pts', kind: 'gain', stats: ['pts'], pts: delta,
          totalPts: parseFloat(_totalPtsForPid(pid, _scFor(pid), newData).toFixed(2)),
          mine: tags.my.has(rid), opp: tags.opp.has(rid), line: '', ts: Date.now()
        });
      });
    });
    // Chronological within this batch (newest first), then prepend.
    allEvents = _chronoSort(allEvents);
    // Prepend in reverse so the sorted order survives unshift.
    for (var i = allEvents.length - 1; i >= 0; i--) _feed.unshift(allEvents[i]);
    // Keep the feed chronological overall (newest first) for first-page paint.
    _feed = _chronoSort(_feed);
    // No arbitrary cap - full history retained, rendering controlled by pagination

    // Push notification + audio chime for TDs + log to Alerts history. Only for
    // TDs found by a LIVE poll -- never the initial backfill of already-played
    // snaps. Each eligible TD is evaluated INDEPENDENTLY: a normal poll carries
    // many events (QB + receiver contributions, other games, injuries, lead
    // changes, revisions), and my TD must still alert even when it is not the
    // only event in the batch. We deliberately do NOT gate on allEvents.length.
    //
    // Canonical play-level dedupe: a passing TD arrives as two contributions
    // (QB pass_td + WR rec_td) that share ONE canonical playId, so the grouped
    // event is single per NFL play already; the deterministic td:{league}:
    // {game}:{playId} key guarantees one notification per scoring play and
    // suppresses repeats on later polls. A two-point conversion is kind
    // 'two_point', never 'td', so it can never masquerade as a TD alert. An
    // overturned TD becomes a 'nullified' event (kind !== 'td'), so a tombstone
    // reverses scoring WITHOUT emitting another TD notification.
    var _liveAlerts = _alertsArmed && animationIntent === 'live';
    var myTDs = [];
    if (_liveAlerts) {
      _scoringAlertCandidates(allEvents, newData.league_id || _state.league_id).forEach(function(cand) {
        var ev = cand.ev;
        // Opponent TD: recorded in Alerts (a matchup swing I care about) but
        // WITHOUT the celebratory local chime/vibration reserved for my TDs.
        var pushed = _pushAlert({
          key: cand.key, type: cand.type, name: ev.name, team: ev.nflTeam,
          desc: ev.desc, pts: ev.pts, league: ev.league || '',
          matchup: ev.rosterId || ''
        });
        if (pushed && cand.type === ALERT_TD) myTDs.push(ev);
      });
    }
    if (myTDs.length) {
      _playTDBeep();
      try { if (navigator.vibrate) navigator.vibrate([100, 50, 200]); } catch (_) {}
      // Immediate in-page notification while ScoreZone is open. Real device push
      // (works with the tab closed) is delivered server-side via the shared
      // push_subscriptions/VAPID path, deduped once per canonical play so
      // multiple polling clients cannot double-send.
      try {
        if (navigator.serviceWorker && navigator.serviceWorker.ready) {
          navigator.serviceWorker.ready.then(function(sw) {
            myTDs.forEach(function(ev) {
              var p = sw.showNotification('TD: ' + ev.name, {
                body: ev.desc + (ev.pts > 0 ? '  +' + _fmtFantasyPrecise(ev.pts) + ' pts' : ''),
                icon: '/static/BR_Mark.png?v=6c0c4828', tag: 'rz-td-' + (ev.playId || ev.pid)
              });
              if (p && p.catch) p.catch(function() {});
            });
          }).catch(function() {});
        }
      } catch (_) {}
    }

    var _specialCount = 0;

    // Injury-status changes: fire a feed event when a rostered player's status worsens mid-game
    Object.keys(newData.player_info || {}).forEach(function(pid) {
      var info = newData.player_info[pid] || {};
      var now = info.injury_status || '';
      var was = _prevInjury[pid];
      _prevInjury[pid] = now;
      if (was === undefined || now === was) return;
      if ((_INJ_RANK[now] || 0) <= (_INJ_RANK[was] || 0)) return; // only surface worsening
      var rid = tags.pidToRoster[pid] || '';
      // Only for players in a viewable matchup (mine or opp), to keep the feed relevant
      if (!tags.my.has(rid) && !tags.opp.has(rid)) return;
      _specialCount++;
      var injDesc = 'Injury: now ' + _injLabel(now);
      _feed.unshift({
        pid: pid, name: _name(pid), pos: _pos(pid), nflTeam: _team(pid),
        rosterId: rid, owner: _ownerName(rid), league: _leagueOfRid(rid),
        mine: tags.my.has(rid), opp: tags.opp.has(rid),
        desc: injDesc, kind: 'neg', stats: ['injury'],
        pts: 0, ts: Date.now(),
        line: '', gameQuarter: info.game_quarter || '', gameClock: info.game_clock || ''
      });
      // Meaningful injury change involving my team/opponent → Alerts history.
      // Keyed by the new status so each distinct worsening records once.
      if (_liveAlerts) {
        _pushAlert({
          key: _alertKey('injury', _leagueOfRid(rid) || '', pid, now),
          type: ALERT_INJURY, name: _name(pid), team: _team(pid),
          desc: injDesc, pts: 0, league: _leagueOfRid(rid) || '', matchup: rid
        });
      }
    });

    // Lead change alerts: fire once when the leading side flips in a matchup
    var _lcGroups = {};
    (newData.matchups || []).forEach(function(m) {
      var mid = String(m.matchup_id);
      (_lcGroups[mid] = _lcGroups[mid] || []).push(m);
    });
    Object.keys(_lcGroups).forEach(function(mid) {
      var pair = _lcGroups[mid];
      if (pair.length < 2) return;
      var a = pair[0], b = pair[1];
      var ptsA = parseFloat(a.points || 0), ptsB = parseFloat(b.points || 0);
      if (ptsA <= 0 && ptsB <= 0) return;
      var newLdr = ptsA >= ptsB ? String(a.roster_id) : String(b.roster_id);
      var prevLdr = _prevLeader[mid];
      _prevLeader[mid] = newLdr;
      if (prevLdr === undefined || prevLdr === null || prevLdr === newLdr) return;
      // Leader has flipped
      var isMyMid = _isMyRid(a.roster_id) || _isMyRid(b.roster_id);
      _specialCount++;
      var trailRid = newLdr === String(a.roster_id) ? String(b.roster_id) : String(a.roster_id);
      var leadPts = Math.max(ptsA, ptsB), trailPts = Math.min(ptsA, ptsB);
      var leadDesc = (_ownerName(newLdr) || 'Team') + ' takes the lead (' + _fmt(leadPts) + ' – ' + _fmt(trailPts) + ')';
      // The feed entry is a slim divider like the punt / kickoff
      // transitions, never a play card: as a card it borrowed pid '0''s
      // headshot and rendered a lone "0" delta column. The Alerts entry
      // below keeps the full sentence.
      _feed.unshift({
        pid: '0', name: 'Lead Change', pos: '', nflTeam: '',
        rosterId: newLdr, owner: _ownerName(newLdr) || 'Team',
        league: _leagueOfRid(newLdr),
        mine: isMyMid && _isMyRid(newLdr), opp: isMyMid && _isMyRid(trailRid),
        desc: 'Lead change · ' + (_ownerName(newLdr) || 'Team')
          + ' (' + _fmt(leadPts) + ' – ' + _fmt(trailPts) + ')',
        kind: 'transition', transition: true, leadChange: true,
        stats: ['lead_change'],
        pts: 0, ts: Date.now(),
        line: '', gameQuarter: '', gameClock: ''
      });
      // Lead change in MY matchup → Alerts history. Keyed by new leader + a
      // coarse score version so each genuine flip records once (not every poll).
      if (_liveAlerts && isMyMid) {
        _pushAlert({
          key: _alertKey('lead', _leagueOfRid(newLdr) || '', mid, newLdr, Math.round(leadPts)),
          type: ALERT_LEAD, name: 'Lead Change', team: '',
          desc: leadDesc, pts: 0, league: _leagueOfRid(newLdr) || '', matchup: mid
        });
      }
    });

    // Major player milestones (reusing the seeded thresholds) for players in my
    // matchup: a newly crossed threshold records once in Alerts, then is marked
    // seen so it never re-fires. Seeding on cold boot suppresses backfill noise.
    if (_liveAlerts) {
      Object.keys(newData.player_info || {}).forEach(function(pid) {
        var sl = (newData.player_info[pid] || {}).stat_line;
        if (!sl) return;
        var rid = tags.pidToRoster[pid] || '';
        if (!tags.my.has(rid) && !tags.opp.has(rid)) return;
        var seen = _milestonesSeen[pid] || {};
        var tds = (sl.rush_td || 0) + (sl.rec_td || 0) + (sl.pass_td || 0);
        _MS_THRS.forEach(function(ms) {
          var val = ms.field === '__tds' ? tds : (sl[ms.field] || 0);
          if (val < ms.thr || seen[ms.key]) return;
          seen[ms.key] = true;
          _specialCount++;
          _pushAlert({
            key: _alertKey('milestone', pid, ms.key, (newData.player_info[pid] || {}).game_id || ''),
            type: ALERT_MILESTONE, name: _name(pid), team: _team(pid),
            desc: ms.label, pts: 0, league: _leagueOfRid(rid) || '', matchup: rid
          });
        });
        _milestonesSeen[pid] = seen;
      });
    }

    // Determine presentation only after every canonical event for this update
    // exists. Multiple simultaneous arrivals always get the calm bulk reveal.
    _feed = _chronoSort(_feed);
    var newlyDetected = _feed.filter(function(ev) { return !knownFeedIds.has(_eid(ev)); });
    _animationNewIds = new Set(newlyDetected.map(_eid));
    if (animationIntent === 'bulk' || newlyDetected.length > 1) _animationMode = 'bulk';
    else if (animationIntent === 'live' && newlyDetected.length === 1) _animationMode = 'live';
    else _animationMode = 'none';
    // TD in a bundled poll (2026-12-14): a live-intent poll carrying
    // several new plays still flips to bulk for the feed, but when one
    // of those plays is a touchdown, remember its game so the board
    // render can pass fbLive for that game alone and the field board
    // celebrates the TD play itself. Intent 'live' already encodes
    // the visibility / freshness / scope guards, and a first load is
    // intent 'bulk', so nothing here fires on a cold render.
    _fbTdBulkGame = null;
    if (_animationMode === 'bulk' && animationIntent === 'live' && newlyDetected.length > 1) {
      var tdEv = newlyDetected.find(function(ev) { return (ev.kind === 'td' || ev.isTd) && ev.gameId; });
      if (tdEv) _fbTdBulkGame = String(tdEv.gameId);
    }

    // Increment unread count when user isn't on Plays tab
    if (_activeTab !== 'plays' && (allEvents.length + _specialCount)) _unreadCount += (allEvents.length + _specialCount);

    // Track which rosters had point changes (for score flash) + capture score delta.
    // When a hero card is focused, only accumulate deltas for that matchup so the
    // "+N this update" strip doesn't mix other My Leagues games.
    _scoreDelta = { me: 0, opp: 0 };
    var _focusMids = new Set();
    var _focusMeRid = null;
    if (_heroMid) {
      if (_scope === 'user') {
        var _fm = (newData.matchups || []).find(function(m) { return String(m.roster_id) === _heroMid; });
        if (_fm) { _focusMids.add(String(_fm.matchup_id)); _focusMeRid = String(_fm.roster_id); }
      } else {
        _focusMids.add(String(_heroMid));
        var _fpair = (newData.matchups || []).filter(function(m) { return String(m.matchup_id) === _heroMid; });
        var _fmine = _fpair.find(function(m) { return _isMyRid(m.roster_id); });
        if (_fmine) _focusMeRid = String(_fmine.roster_id);
      }
    }
    if (!_focusMids.size) {
      (newData.matchups || []).forEach(function(m) {
        if (_isMyRid(m.roster_id)) _focusMids.add(String(m.matchup_id));
      });
    }
    (newData.matchups || []).forEach(function(m) {
      var rid = String(m.roster_id);
      var newPts = parseFloat(m.points || 0);
      var oldPts = _prevMatchupPts[rid];
      if (oldPts !== undefined && Math.abs(newPts - oldPts) > 0.01) _flashRids.add(rid);
      if (oldPts !== undefined && _focusMids.has(String(m.matchup_id))) {
        var delta = parseFloat((newPts - oldPts).toFixed(1));
        if (_focusMeRid ? rid === _focusMeRid : _isMyRid(rid)) _scoreDelta.me += delta;
        else _scoreDelta.opp += delta;
      }
      _prevMatchupPts[rid] = newPts;
    });
  }

  // ── Filters ────────────────────────────────────────────────────────────────────
  // Canonical NFL team abbreviation (WSH→WAS, JAC→JAX, LA→LAR, …) so the same
  // team never reads as two different clubs. Uses the shared helper when present.
  function _canonTeam(abv) {
    if (window.brCanonNflTeam) return window.brCanonNflTeam(abv);
    var t = String(abv || '').trim().toUpperCase();
    if (t === 'WSH') return 'WAS';
    if (t === 'JAC') return 'JAX';
    if (t === 'LA') return 'LAR';
    return t;
  }
  function _nflMatchupOptions() {
    // Unique NFL games (away @ home) keyed by game_id. Prefer the authoritative
    // `_state.games` collection; fall back to deriving from player_info so an
    // older payload still yields a usable list.
    var byId = {};
    var addRow = function(gid, away, home, code, epoch) {
      if (!gid || !away || !home || byId[gid]) return;
      byId[gid] = {
        id: gid,
        label: away + ' @ ' + home,
        away: away,
        home: home,
        code: String(code || '0'),
        epoch: parseFloat(epoch || 0) || 0
      };
    };
    var games = _state.games || {};
    Object.keys(games).forEach(function(gid) {
      var g = games[gid] || {};
      addRow(gid, g.away || '', g.home || '', g.game_code, g.game_time_epoch);
    });
    Object.keys(_state.player_info || {}).forEach(function(pid) {
      var p = _state.player_info[pid] || {};
      addRow(p.game_id || '', p.away || '', p.home || '', p.game_code, p.game_time_epoch);
    });
    var rank = function(c) { return c === '1' ? 0 : c === '0' ? 1 : 2; };
    // Collapse the same real-world matchup that arrives under two game_ids or two
    // spellings of a team (e.g. a live "WSH @ PHI" and a pregame "WAS @ PHI").
    // A given pair meets at most once on a weekly slate, so a canonical, order-
    // independent team-pair key is a safe identity. Keep the more authoritative
    // row: live over pregame/final (rank), then the one already underway (epoch).
    var byMatchup = {};
    Object.keys(byId).forEach(function(gid) {
      var g = byId[gid];
      var key = [_canonTeam(g.away), _canonTeam(g.home)].sort().join('@');
      var cur = byMatchup[key];
      if (!cur) { byMatchup[key] = g; return; }
      var rd = rank(g.code) - rank(cur.code);
      if (rd < 0 || (rd === 0 && g.epoch < cur.epoch)) byMatchup[key] = g;
    });
    // Deterministic, stable slate order (§7): live → upcoming → final, then by
    // kickoff time, then label. Sorting by kickoff (not mutable score/clock)
    // keeps the row from reshuffling on every poll.
    return Object.keys(byMatchup).map(function(k) { return byMatchup[k]; }).sort(function(a, b) {
      var rd = rank(a.code) - rank(b.code);
      if (rd) return rd;
      if (a.epoch !== b.epoch) return a.epoch - b.epoch;
      return a.label.localeCompare(b.label);
    });
  }
  // Cleared at the top of each render/refresh pass so repeated per-player
  // lookups within one pass don't re-sort PBP for the same game.
  var _giCache = {};
  function _resetGameCache() { _giCache = {}; }
  function _nflGameInfo(gid) {
    if (!gid || gid === 'all') return null;
    if (Object.prototype.hasOwnProperty.call(_giCache, gid)) return _giCache[gid];
    var _row = _nflGameInfoUncached(gid);
    _giCache[gid] = _row;
    return _row;
  }
  function _nflGameInfoUncached(gid) {
    if (!gid || gid === 'all') return null;
    var games = _state.games || {};
    // Start with the server scoreboard when available, then enrich missing
    // situation fields from the PBP already loaded by the client. The server
    // row can legitimately arrive before the first situation snapshot.
    var info = _state.player_info || {};
    var row = games[gid] ? Object.assign({}, games[gid]) : null;
    if (!row) {
      Object.keys(info).some(function(pid) {
        var p = info[pid];
        if ((p.game_id || '') !== gid) return false;
        row = {
          game_id: gid,
          away: p.away || '', home: p.home || '',
          away_pts: p.away_pts || '', home_pts: p.home_pts || '',
          game_status: p.game_status || '', game_code: String(p.game_code || ''),
          game_clock: p.game_clock || '', game_quarter: p.game_quarter || '',
          game_time_epoch: p.game_time_epoch || 0,
          possession: '', down: '', distance: '', yard_line: ''
        };
        return true;
      });
    }
    if (!row) return null;
    var plays = (_state.pbp_by_game || {})[gid] || [];
    var playTeam = function(play) {
      if (play.team) return play.team;
      var pid = String(play.pid || '');
      return pid && info[pid] ? (info[pid].team || '') : '';
    };
    // Provider arrays are not guaranteed to be ordered. Pick the greatest
    // sequence carrying usable field context rather than the last array row.
    var ordered = plays.slice().sort(function(a, b) {
      var as = parseFloat((a || {}).seq), bs = parseFloat((b || {}).seq);
      if (!isFinite(as)) as = -1;
      if (!isFinite(bs)) bs = -1;
      return bs - as;
    });
    var best = ordered.find(function(pl) {
      pl = pl || {};
      // Play-level punt / kickoff rows carry the PRE-kick situation
      // (the punting team's 4th down, the kick snap spot): they must
      // never pose as the current situation -- the next scrimmage
      // play (or the scoreboard) owns that.
      if (pl.play_kind) return false;
      return !!(playTeam(pl) || pl.down || pl.distance || pl.yard_line || pl.clock || pl.quarter);
    }) || null;
    if (best) {
      // Situation fields the scoreboard never carries: always take from PBP.
      row.possession = playTeam(best) || row.possession || '';
      row.down = best.down || row.down || '';
      row.distance = best.distance || row.distance || '';
      row.yard_line = best.yard_line || row.yard_line || '';
      // Clock/quarter: the server scoreboard is the authoritative *current*
      // clock. PBP carries the clock of the last parsed play, which routinely
      // lags the board (a fresh 8:00 board was rendered as 9:10 because the
      // newest play ran at 9:10 remaining). Fill from PBP only when the board
      // lacks a value, or when PBP has advanced to a LATER period (quarter
      // change / OT). Never let a PBP clock replace a present board clock within
      // the same period -- a decreasing clock is not proof of freshness.
      var sbQ = row.game_quarter || '';
      var sbClk = row.game_clock || '';
      var pbpQ = best.quarter || '';
      var pbpClk = best.clock || '';
      var pbpLaterPeriod = _quarterRank(pbpQ) > _quarterRank(sbQ);
      if (!sbQ || pbpLaterPeriod) row.game_quarter = pbpQ || sbQ;
      if (!sbClk || pbpLaterPeriod) row.game_clock = pbpClk || sbClk;
    }
    return row;
  }
  var _POS_LIST  = ['QB', 'RB', 'WR', 'TE', 'K', 'DEF'];
  var _STAT_LIST = [['td','TD'], ['reception','Reception'], ['carry','Carry'],
                    ['pass','Pass'], ['target','Target'], ['int','INT'], ['lead_change','Lead']];

  function _eventMatches(ev) {
    // Punt / kickoff transitions are possession / spot dividers, not
    // player cards: they belong to the plain stream only, so every
    // player-oriented filter (mine, big plays, hero, rostered, pos,
    // stat) hides them; the NFL game filter still applies by game.
    // A stat filter hides a divider unless the divider carries that
    // stat itself, so the Lead filter still finds lead-change dividers.
    if (ev.transition) {
      if (_myTeamOnly || _bigPlaysOnly || _heroMid) return false;
      if (_filters.nfl !== 'all' && ev.gameId !== _filters.nfl) return false;
      if (_filters.rostered === 'rostered') return false;
      if (_filters.pos !== 'all') return false;
      if (_filters.stat !== 'all'
          && (ev.stats || []).indexOf(_filters.stat) < 0) return false;
      return true;
    }
    // Ownership filters inspect ALL contributions (QB + receiver both count)
    if (_myTeamOnly && !ev.mine) return false;
    if (_bigPlaysOnly && !_isBigPlay(ev)) return false;
    if (_filters.nfl !== 'all') {
      var gid = ev.gameId || ((_state.player_info || {})[ev.pid] || {}).game_id || '';
      if (gid !== _filters.nfl) return false;
    }
    // Events are headed by their primary actor. This keeps the rostered-only
    // view faithful to its label even when a grouped NFL play also contains
    // an unrostered contributor (for example, a passer's contribution).
    if (_filters.rostered === 'rostered' && !ev.rosterId) return false;
    // Position filter checks primary actor only
    if (_filters.pos !== 'all' && ev.pos !== _filters.pos) return false;
    if (_filters.stat !== 'all' && (ev.stats || []).indexOf(_filters.stat) < 0) return false;
    // Hero matchup: check if ANY contribution involves hero matchup players
    if (_heroMid) {
      var hp = _heroMatchupPids();
      if (hp) {
        var hasHero = hp.has(ev.pid);
        if (!hasHero && ev.contributions) {
          hasHero = ev.contributions.some(function(c) { return hp.has(c.pid); });
        }
        if (!hasHero) return false;
      }
    }
    return true;
  }
  function _topMatches(pid, rid) {
    if (_filters.nfl !== 'all') {
      var gid = ((_state.player_info || {})[pid] || {}).game_id || '';
      if (gid !== _filters.nfl) return false;
    }
    if (_filters.pos !== 'all' && _pos(pid) !== _filters.pos) return false;
    if (_heroMid) { var hp2 = _heroMatchupPids(); if (hp2 && !hp2.has(pid)) return false; }
    return true;
  }

  function _heroLabel() {
    if (!_heroMid) return '';
    if (_scope === 'league') {
      var groups = {};
      (_state.matchups || []).forEach(function(m) {
        var mid = String(m.matchup_id);
        (groups[mid] = groups[mid] || []).push(m);
      });
      var pair = groups[_heroMid] || [];
      if (pair.length >= 2) return (_ownerName(pair[0].roster_id) || 'Team') + ' vs ' + (_ownerName(pair[1].roster_id) || 'Team');
      return 'Matchup ' + _heroMid;
    }
    var m = (_state.matchups || []).find(function(x) { return String(x.roster_id) === _heroMid; });
    return (m && m.league_name) || 'Selected League';
  }

  function _teamLogoSrc(abv) {
    if (!abv) return '';
    if (window.brTeamLogoLocal) return window.brTeamLogoLocal(abv);
    var t = String(abv).toUpperCase();
    if (t === 'WSH') t = 'WAS';
    return '/static/images/team_logos/' + t + '.png';
  }
  // Live down-and-distance line. Returns '' unless the game is actually live,
  // so a final/pregame board never carries stale D&D (§2).
  function _nflBoardSitLine(g, norm) {
    if (!g || norm !== 'live') return '';
    var dd = _downDist({ down: g.down, distance: g.distance });
    var bits = [];
    if (dd) bits.push(dd);
    if (g.yard_line) bits.push(g.yard_line);
    return bits.join(' · ');
  }
  // Centered status line. FINAL / HALFTIME / kickoff / "Q3 · 7:42" -- driven by
  // the normalized game status, never a raw code guess.
  function _nflBoardClockLine(g, norm) {
    if (!g) return '';
    if (norm === 'final') return 'FINAL';
    if (norm === 'halftime') return 'HALFTIME';
    if (norm === 'pregame' || norm === 'delayed') {
      if (norm === 'delayed') return g.game_status || 'Delayed';
      var ep = parseFloat(g.game_time_epoch || 0);
      if (ep) return _fmtKickoff(ep);
      return g.game_status || 'Upcoming';
    }
    if (norm === 'live') {
      var q = _fmtQuarter(g.game_quarter || '');
      var clk = g.game_clock || '';
      var mid = [q, clk].filter(Boolean).join(' · ');
      return mid || 'LIVE';
    }
    return g.game_status || '';
  }
  // Box score lives on the filtered-game board, so it only exists when the
  // user is filtered to one NFL game (_renderNflBoard returns '' otherwise).
  // Field-board pin metadata (2026-11-29), handed to the shared renderer
  // as options.fbMeta: the play row's canonical player (headshot + name),
  // and whether he STARTS this week for the viewer ('mine') or for the
  // viewer's opponent ('opp'), with that play's fantasy points under his
  // league's scoring. Bench players and other rosters get neither the
  // coloured ring nor the points badge.
  function _fbPinMeta(row) {
    var pid = _pidFromPlayName(row || {}, _state);
    if (!pid || pid === '0') return {};
    var nm = _name(pid);
    var out = { pid: pid, name: nm !== pid ? nm : String((row && row.name) || ''), pos: _pos(pid),
      espnHeadshot: String(((_state.player_info || {})[pid] || {}).espnHeadshot || '') };
    var tags = _rosterTags(_state);
    var own = '', mm = null;
    (_state.matchups || []).forEach(function(m) {
      if (own === 'mine' || !m) return;
      if ((m.starters || []).map(String).indexOf(pid) < 0) return;
      var rid = String(m.roster_id);
      if (_isMyRid(rid)) { own = 'mine'; mm = m; }
      else if (!own && tags.opp.has(rid)) { own = 'opp'; mm = m; }
    });
    if (own) {
      out.own = own;
      out.pts = parseFloat(_lineToPts((row && row.stat_line) || {}, _scoringForPid(pid, mm), out.pos).toFixed(2));
    }
    return out;
  }

  function _boxScoreButtonHtml() {
    return '<button type="button" class="rz-boxscore-btn" aria-label="Box score" data-boxscore-game="' + _esc(_filters.nfl) + '">'
      + '<span class="rz-boxscore-ico" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" focusable="false"><rect x="2" y="3" width="20" height="18" rx="2" stroke="currentColor" stroke-width="0.9"/><path d="M2 5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v.8H2z" fill="currentColor"/><path d="M2.2 13.4h19.6M8.7 5.8V21" stroke="currentColor" stroke-width="0.8"/></svg></span>Box score</button>';
  }

  // ── ScoreZone Director ───────────────────────────────────────────────────
  // Director auto-selects which NFL game ScoreZone shows (the same canonical
  // _filters.nfl selection a pill tap makes) based on lineup relevance in the
  // payload the page already has: matchup starters/bench and margins from
  // _state.matchups, possession / red zone from the games snapshot (PBP
  // situation), per-player league counts from the viewer's own rosters in
  // this payload, and (Follow mode) the signed-in watchlist from
  // /api/watchlist. No video, clips, or streams: Director only moves the
  // selection. Off by default; the toggle and mode persist per league+scope.
  var _dir = {
    on: false, mode: 'mine',
    pinned: false, paused: false,
    logOpen: false, log: [],
    pending: null,          // { gid, reason, secs, kind }
    curDriveKey: null,      // drive key of the selected game when it was chosen
    stayDriveKey: null,     // drive key the viewer explicitly stayed on
    manualGid: null,        // last game the viewer tapped by hand (or 'all')
    settled: false, settledGid: null,
    scoringSeeded: false, scoringSeq: {},
    watchlist: null, wlLoading: false,
    metaStamp: null, metaCache: null,
    frozen: false, lastTick: 0
  };
  var _DIR_CLOSE_MARGIN = 20;   // fantasy points: a matchup inside this is "close"
  var _DIR_CLUTCH_MARGIN = 15;  // one remaining player can swing this
  // Anti-thrash: at a drive boundary a challenger must beat the current
  // game's score by this factor to take over. Without it, two similar
  // games trade the screen every drive as the has-the-ball and red-zone
  // multipliers flip between them.
  var _DIR_SWITCH_MARGIN = 1.25;

  function _dirSavePrefs() {
    if (_isDemo) return;
    try {
      localStorage.setItem(_prefsKey('director'), JSON.stringify({ on: _dir.on ? 1 : 0, mode: _dir.mode }));
    } catch (_) {}
  }
  function _dirLoadPrefs() {
    if (_isDemo) return;
    try {
      var raw = localStorage.getItem(_prefsKey('director'));
      if (!raw) return;
      var p = JSON.parse(raw);
      _dir.on = !!p.on;
      if (p.mode === 'follow' || p.mode === 'clutch' || p.mode === 'mine') _dir.mode = p.mode;
    } catch (_) {}
  }

  function _dirLoadWatchlist() {
    if (_dir.watchlist !== null || _dir.wlLoading) return;
    _dir.wlLoading = true;
    try {
      fetch('/api/watchlist', { credentials: 'same-origin' })
        .then(function(r) { return r.json(); })
        .then(function(d) {
          var s = new Set();
          ((d && d.items) || []).forEach(function(it) {
            if (it && it.player_id) s.add(String(it.player_id));
          });
          _dir.watchlist = s; _dir.wlLoading = false; _dir.metaStamp = null;
          _dirEvaluate();
        })
        .catch(function() { _dir.watchlist = new Set(); _dir.wlLoading = false; });
    } catch (_) { _dir.watchlist = new Set(); _dir.wlLoading = false; }
  }

  // Per-matchup context for the viewer's matchups: starters, bench, margin,
  // and how many starters each side still has in unfinished NFL games.
  function _dirContexts() {
    return _myMatchups().map(function(m) {
      var opp = _oppOf(m);
      var roster = (_state.rosters || []).find(function(r) {
        return String(r.roster_id) === String(m.roster_id);
      });
      var starters = (m.starters || []).map(String);
      var all = (roster && roster.players ? roster.players : (m.players || [])).map(String);
      var bench = all.filter(function(pid) { return starters.indexOf(pid) < 0; });
      return {
        margin: (parseFloat(m.points || 0) || 0) - (opp ? (parseFloat(opp.points || 0) || 0) : 0),
        myStarters: starters,
        oppStarters: opp ? (opp.starters || []).map(String) : [],
        myBench: bench,
        myLeft: _playersLeft(m),
        oppLeft: opp ? _playersLeft(opp) : 0
      };
    });
  }

  // How many of the viewer's own rosters start the player. My Leagues scope
  // counts this payload's rosters directly (a real cross-league count). In
  // This League scope the payload holds one league, so the server stamps
  // league_counts peeked from the viewer's fresh cached My Leagues
  // aggregate when one exists; take the larger of the two per player.
  function _dirLeagueCounts() {
    var counts = {};
    var server = _state.league_counts || {};
    Object.keys(server).forEach(function(pid) {
      var n = parseInt(server[pid], 10);
      if (isFinite(n) && n > 0) counts[String(pid)] = n;
    });
    var local = {};
    (_state.rosters || []).forEach(function(r) {
      if (!_isMyRid(r.roster_id)) return;
      (r.starters || []).forEach(function(pid) {
        pid = String(pid);
        if (pid === '0') return;
        local[pid] = (local[pid] || 0) + 1;
      });
    });
    Object.keys(local).forEach(function(pid) {
      if (local[pid] > (counts[pid] || 0)) counts[pid] = local[pid];
    });
    return counts;
  }

  function _dirMarginLabel(margin) {
    if (Math.abs(margin) < 0.05) return 'tied matchup';
    return (margin > 0 ? 'up ' : 'down ') + Math.abs(margin).toFixed(1);
  }

  // Situation for one game from the authoritative game row: possession team
  // (canonical), red-zone flag from the real yard line, NFL score diff.
  function _dirSit(g, norm) {
    var poss = norm === 'halftime' ? '' : _canonTeam(g.possession || '');
    var a = parseFloat(g.away_pts), h = parseFloat(g.home_pts);
    return {
      poss: poss,
      rz: !!(poss && _isInRedZone(g.yard_line, g.possession)),
      diff: (isFinite(a) && isFinite(h)) ? Math.abs(a - h) : null,
      quarter: _quarterRank(g.game_quarter),
      clockSecs: _clockSecs(g.game_clock)
    };
  }

  // Score one live game for My Team / Clutch Time. Returns the game's
  // presenting candidate { score, reason, tag } or null when nobody
  // relevant is in it. Candidates are tracked per role (mine / opp /
  // bench): the presenting candidate is MY starter whenever the game
  // holds one, so a shared game is always scored and labeled by my
  // player, never by the opponent's higher raw score. A fantasy-clutch
  // boost (last player left) still outranks that preference. Situation
  // (has the ball, red zone) and cross-league count multiply the bases:
  // my starter in a close matchup, then an opponent starter, then my
  // starter in a blowout, then my bench. The returned entry also carries
  // the per-role candidates (mine / opp / bench) and hasMine / hasOpp
  // flags: _dirActiveView's hard gate reads them, because raw scores
  // alone let an opponent-only game (300 base, x1.5 has-the-ball, x1.6
  // red zone) outscore my starter in a non-close matchup (200).
  function _dirScoreLineup(gid, sit, ctxs, counts, clutch) {
    var bestMine = null, bestOpp = null, bestBench = null;
    var starterSeen = false;
    function keep(role, cand) {
      if (role === 'mine') { if (!bestMine || cand.score > bestMine.score) bestMine = cand; }
      else if (role === 'opp') { if (!bestOpp || cand.score > bestOpp.score) bestOpp = cand; }
      else if (!bestBench || cand.score > bestBench.score) bestBench = cand;
    }
    function consider(pid, base, role, ctx) {
      var pi = (_state.player_info || {})[pid] || {};
      if ((pi.game_id || '') !== gid) return;
      if (role !== 'bench') starterSeen = true;
      var score = base * (1 + 0.2 * Math.max(0, (counts[pid] || 1) - 1));
      var team = _canonTeam(pi.team || '');
      var onField = sit.poss
        ? (pi.pos === 'DEF' ? sit.poss !== team : sit.poss === team)
        : false;
      if (onField) score *= 1.5;
      var rz = !!(onField && sit.rz && pi.pos !== 'DEF');
      if (rz) score *= 1.6;
      var nm = _shortName(pi.name || pid);
      var reason;
      if (clutch && ctx) {
        var lastMine = role === 'mine' && ctx.myLeft <= 1 && Math.abs(ctx.margin) <= _DIR_CLUTCH_MARGIN;
        var lastOpp = role === 'opp' && ctx.oppLeft <= 1 && Math.abs(ctx.margin) <= _DIR_CLUTCH_MARGIN;
        if (lastMine || lastOpp) {
          score = Math.max(score, 900) * (onField ? 1.2 : 1);
          reason = nm + (lastMine ? ' is your last player left, ' : ' is their last player left, ')
            + _dirMarginLabel(ctx.margin);
          keep(role, { score: score, reason: reason, tag: nm, pid: pid, tier: 'starter', role: role });
          return;
        }
      }
      if (rz) reason = sit.poss + ' in the red zone';
      else if (onField) reason = pi.pos === 'DEF' ? nm + ' on defense' : sit.poss + ' has the ball';
      else if (role === 'opp') reason = nm + ' plays against you';
      else reason = nm + ', ' + _dirMarginLabel(ctx ? ctx.margin : 0);
      keep(role, {
        score: score, reason: reason, pid: pid, role: role,
        tier: role === 'bench' ? 'bench' : 'starter',
        tag: nm + ((counts[pid] || 1) > 1 && role === 'mine' ? ' · x' + counts[pid] : '')
      });
    }
    ctxs.forEach(function(ctx) {
      var close = Math.abs(ctx.margin) <= _DIR_CLOSE_MARGIN;
      ctx.myStarters.forEach(function(pid) { consider(pid, close ? 400 : 200, 'mine', ctx); });
      ctx.oppStarters.forEach(function(pid) { consider(pid, close ? 320 : 300, 'opp', ctx); });
      ctx.myBench.forEach(function(pid) { consider(pid, 100, 'bench', ctx); });
    });
    // Presenting candidate: a fantasy-clutch boost wins first; then my
    // starter; then the opponent's starter; then my bench.
    var best = null;
    [bestMine, bestOpp].forEach(function(cand) {
      if (cand && cand.score >= 900 && (!best || cand.score > best.score)) best = cand;
    });
    if (!best) best = bestMine || bestOpp || bestBench;
    // The game's tier is its best tier: any starter in it makes it a
    // starter game, even when a bench player inside it scored higher.
    if (best && starterSeen) best.tier = 'starter';
    if (clutch && !bestMine) {
      // A genuinely close NFL finish also qualifies in Clutch Time, but a
      // fantasy-clutch player above outranks it, and a game holding my
      // starter is always presented by my player instead.
      var g = _nflGameInfo(gid) || {};
      if (sit.quarter >= 4 && sit.diff !== null && sit.diff <= 8) {
        var s = 500 + (8 - sit.diff) * 10;
        if (!best || s > best.score) {
          best = {
            score: s, pid: '', tier: 'starter', role: 'none',
            reason: 'Close finish, ' + (g.away || '') + ' ' + (g.away_pts || 0) + ' at ' + (g.home || '') + ' ' + (g.home_pts || 0),
            tag: 'Close finish'
          };
        }
      }
    }
    if (best) {
      best.mine = bestMine; best.opp = bestOpp; best.bench = bestBench;
      best.hasMine = !!bestMine; best.hasOpp = !!bestOpp;
    }
    return best;
  }

  // Follow mode: games containing a watchlist player who is present in this
  // payload. The server stamps the viewer's watchlist players into
  // player_info (with their real game) even when they are rostered nowhere
  // in the viewed scope, so Follow works for them too; a watchlist player
  // whose team has no resolvable game this week stays absent and unscored.
  function _dirScoreFollow(gid, sit) {
    if (!_dir.watchlist) { _dirLoadWatchlist(); return null; }
    var best = null;
    _dir.watchlist.forEach(function(pid) {
      var pi = (_state.player_info || {})[pid] || {};
      if ((pi.game_id || '') !== gid) return;
      var team = _canonTeam(pi.team || '');
      var onField = sit.poss
        ? (pi.pos === 'DEF' ? sit.poss !== team : sit.poss === team)
        : false;
      var score = 300 * (onField ? 1.5 : 1) * (onField && sit.rz && pi.pos !== 'DEF' ? 1.6 : 1);
      var nm = _shortName(pi.name || pid);
      var reason = onField && sit.rz && pi.pos !== 'DEF' ? sit.poss + ' in the red zone'
        : onField ? (pi.pos === 'DEF' ? nm + ' on defense' : sit.poss + ' has the ball')
        : nm + ' in this game';
      if (!best || score > best.score) best = { score: score, reason: reason, tag: nm, pid: pid, tier: 'starter' };
    });
    return best;
  }

  // Cheap payload fingerprint so relevance meta never survives a poll that
  // changed scores or plays, even if a payload omits updated_at.
  function _dirDataStamp() {
    var plays = 0, pts = 0;
    var byGame = _state.pbp_by_game || {};
    Object.keys(byGame).forEach(function(gid) { plays += (byGame[gid] || []).length; });
    (_state.matchups || []).forEach(function(m) { pts += parseFloat(m.points || 0) || 0; });
    return plays + ':' + pts.toFixed(1);
  }

  // Relevance meta for every live/halftime game, cached per payload stamp.
  function _dirMeta() {
    var stamp = [
      _state.updated_at || '', _dirDataStamp(), _scope, _dir.mode,
      _dir.watchlist ? _dir.watchlist.size : -1
    ].join('|');
    if (_dir.metaStamp === stamp && _dir.metaCache) return _dir.metaCache;
    var ctxs = _dirContexts();
    var counts = _dirLeagueCounts();
    var meta = {};
    _nflMatchupOptions().forEach(function(o) {
      var g = _nflGameInfo(o.id);
      if (!g) return;
      var norm = _normGameStatus(g);
      if (norm !== 'live' && norm !== 'halftime') return;
      var sit = _dirSit(g, norm);
      var m = _dir.mode === 'follow'
        ? _dirScoreFollow(o.id, sit)
        : _dirScoreLineup(o.id, sit, ctxs, counts, _dir.mode === 'clutch');
      if (m && m.score > 0) {
        m.gid = o.id; m.label = o.label; m.norm = norm;
        meta[o.id] = m;
      }
    });
    _dir.metaStamp = stamp; _dir.metaCache = meta;
    return meta;
  }

  function _dirBest(meta, excludeGid) {
    var best = null;
    Object.keys(meta || {}).forEach(function(gid) {
      if (gid === excludeGid) return;
      if (!best || meta[gid].score > best.score) best = meta[gid];
    });
    return best;
  }

  // Eligibility gate (Kaedon's rules). Selection, interrupts, and On
  // deck all read this view, never the raw meta:
  // 1. HARD GATE: while any live/halftime game holds one of MY starters,
  //    only those games are eligible. An opponent-only game can never be
  //    selected or held in that state, no matter how its situation
  //    multipliers score (an opponent starter at 300 base with the ball
  //    in the red zone reaches 720, over my non-close starter at 200).
  // 2. Otherwise opponent-starter games (and followed players / clutch
  //    finishes, which are starter tier) are eligible.
  // 3. My bench games are eligible only when no starter game is live.
  // Display tags keep the raw meta; only choosing is gated.
  function _dirActiveView(meta) {
    var anyMine = false, anyStarter = false;
    Object.keys(meta || {}).forEach(function(gid) {
      if (meta[gid].hasMine) anyMine = true;
      if (meta[gid].tier !== 'bench') anyStarter = true;
    });
    if (anyMine) {
      var mineView = {};
      Object.keys(meta).forEach(function(gid) {
        if (meta[gid].hasMine) mineView[gid] = meta[gid];
      });
      return mineView;
    }
    if (!anyStarter) return meta;
    var view = {};
    Object.keys(meta).forEach(function(gid) {
      if (meta[gid].tier !== 'bench') view[gid] = meta[gid];
    });
    return view;
  }

  // Drive identity from PBP. ESPN plays carry the source's real drive id
  // (drive_id, stamped by the extractor from the ESPN drive object), so the
  // key is the drive id of the latest play that carries one. Plays from
  // sources without drive ids fall back to the derived key: how many
  // possession changes the game's plays show, plus the team on the latest
  // contextual play. A drive "ends" for Director when this key changes,
  // the game leaves live, or the situation data disappears.
  function _dirDriveKey(gid) {
    var plays = ((_state.pbp_by_game || {})[gid] || []).filter(function(p) {
      return p && (p.team || p.pid) && (p.down || p.distance || p.yard_line);
    }).slice().sort(function(a, b) {
      return (parseFloat(a.seq) || 0) - (parseFloat(b.seq) || 0);
    });
    for (var i = plays.length - 1; i >= 0; i--) {
      if (plays[i].drive_id) return 'd:' + plays[i].drive_id;
    }
    var changes = 0, lastTeam = '';
    plays.forEach(function(p) {
      var t = _canonTeam(p.team || ((_state.player_info || {})[p.pid] || {}).team || '');
      if (!t) return;
      if (lastTeam && t !== lastTeam) changes++;
      lastTeam = t;
    });
    return changes + ':' + lastTeam;
  }

  // Highest seq of a scoring play (TD, made FG, or safety) per game, from
  // PBP rows. A safety is a score too: the defending DST's def_safety row
  // is what marks it.
  function _dirScoringSeqs() {
    var out = {};
    var byGame = _state.pbp_by_game || {};
    Object.keys(byGame).forEach(function(gid) {
      var max = -1;
      (byGame[gid] || []).forEach(function(p) {
        if (!p) return;
        var sl = p.stat_line || {};
        if (p.is_td || (parseFloat(sl.td) || 0) > 0 || (parseFloat(sl.fg_made) || 0) > 0
            || (parseFloat(sl.def_safety) || 0) > 0) {
          var s = parseFloat(p.seq) || 0;
          if (s > max) max = s;
        }
      });
      out[gid] = max;
    });
    return out;
  }

  function _dirLog(text) {
    var d = new Date();
    var hh = d.getHours(), mm = d.getMinutes();
    var ap = hh >= 12 ? 'PM' : 'AM'; hh = hh % 12 || 12;
    _dir.log.push({ t: hh + ':' + String(mm).padStart(2, '0') + ' ' + ap, text: text });
    if (_dir.log.length > 30) _dir.log = _dir.log.slice(-30);
    _dirSyncLog();
  }

  function _dirFrozenNow() {
    if (typeof _boxSheetEls !== 'undefined' && _boxSheetEls) return true;
    var board = root.querySelector('#rz-nfl-board');
    if (!board) return false;
    var r = board.getBoundingClientRect();
    // The viewer has scrolled well past the board into the feed.
    return r.bottom < 80;
  }

  function _dirDoSwitch(gid, reason) {
    var meta = _dirMeta();
    var label = (meta[gid] && meta[gid].label) || gid;
    _dir.pending = null;
    _dir.manualGid = null;
    _dir.stayDriveKey = null;
    _filters.nfl = gid;
    _feedPage = 0;
    _dir.curDriveKey = _dirDriveKey(gid);
    _dirLog('Switched to ' + label + '. ' + reason);
    _render();
    _dirSyncBanner();
  }

  function _dirStartPending(gid, reason, kind) {
    if (_dir.pending && _dir.pending.gid === gid) return;
    _dir.pending = { gid: gid, reason: reason, secs: 3, kind: kind || 'switch' };
    _dirSyncBanner();
  }

  // Settled gate: true only when the viewer has at least one relevant
  // player and EVERY relevant player (starters AND bench, from the same
  // contexts the scorer uses) is in a finished game. _playersLeft counts
  // starters only, so it must not gate settling: a live or upcoming bench
  // player blocks it. Bye / empty slots have no game and never block.
  function _dirRelevantFinal(ctxs) {
    var any = false;
    for (var i = 0; i < ctxs.length; i++) {
      var pids = ctxs[i].myStarters.concat(ctxs[i].myBench);
      for (var j = 0; j < pids.length; j++) {
        if (pids[j] === '0') continue;
        any = true;
        var t = _playerGameState(pids[j]).type;
        if (t !== 'final' && t !== 'bye' && t !== 'empty') return false;
      }
    }
    return any;
  }

  // Decision pass, run after each applied payload (and on control changes).
  function _dirEvaluate() {
    _dirSyncBanner();
    if (!_dir.on || _dir.paused || _dir.pinned) { _dir.pending = null; _dirSyncBanner(); _dirSyncLog(); return; }
    var meta = _dirMeta();
    var view = _dirActiveView(meta);
    var cur = _filters.nfl;
    var seqs = _dirScoringSeqs();

    // Settled: every relevant player (starters and bench) is in a final
    // game. Director parks on the closest finish and stops hunting. While
    // any relevant player is live or still to play, this must not fire:
    // the live game holding that player outranks every ended game.
    var ctxs = _dirContexts();
    var allFinal = _dirRelevantFinal(ctxs);
    if (allFinal && _dir.mode !== 'follow') {
      if (!_dir.settled) {
        var target = _dirClosestFinish();
        _dir.settled = true; _dir.settledGid = target;
        _dir.pending = null;
        if (target && cur !== target) {
          _filters.nfl = target; _feedPage = 0;
          _dir.curDriveKey = _dirDriveKey(target);
          _dirLog('Your players are final. Director settled on the closest finish.');
          _render();
        } else {
          _dirLog('Your players are final. Director settled here.');
          _render();
        }
        _dirSyncBanner();
      }
      _dir.scoringSeq = seqs; _dir.scoringSeeded = true;
      return;
    }
    if (_dir.settled && !allFinal) { _dir.settled = false; _dir.settledGid = null; }

    // Scoring-play interrupt: a NEW scoring play in another relevant game
    // may break the mid-drive hold.
    var interrupt = null;
    if (_dir.scoringSeeded) {
      Object.keys(seqs).forEach(function(gid) {
        if (gid === cur) return;
        if (seqs[gid] > (_dir.scoringSeq[gid] != null ? _dir.scoringSeq[gid] : -1)
            && view[gid] && (!interrupt || view[gid].score > view[interrupt].score)) {
          interrupt = gid;
        }
      });
    }
    _dir.scoringSeq = seqs; _dir.scoringSeeded = true;
    if (interrupt) {
      if (_dir.frozen) { _dirSyncBanner(); return; }
      _dirStartPending(interrupt, view[interrupt].reason + ', scoring play', 'score');
      return;
    }

    var best = _dirBest(view);
    if (!best) { _dir.pending = null; _dirSyncBanner(); return; }

    // Nothing selected (or a finished game is selected): take the best game.
    var curNorm = cur && cur !== 'all' && _nflGameInfo(cur)
      ? _normGameStatus(_nflGameInfo(cur)) : null;
    if (!cur || cur === 'all' || (curNorm !== 'live' && curNorm !== 'halftime')) {
      if (_dir.manualGid === 'all' && cur === 'all') return; // viewer chose All
      if (best.gid !== cur && !_dir.frozen) _dirStartPending(best.gid, best.reason, 'switch');
      return;
    }

    // Eligibility gate: the selected game is not in the eligible view
    // (an opponent-only game, or a game with nobody relevant in it,
    // while a my-starter game is live; or a bench-only game while any
    // starter game is live). It must never be held: preempt to the best
    // eligible game NOW, not at a drive boundary and not after the
    // switch countdown. Frozen (viewer browsing the feed / box score)
    // still defers the switch, as before. A manually tapped game with
    // nobody relevant in it and no my-starter game live keeps the old
    // drive-hold behavior below.
    var anyMineLive = Object.keys(view).some(function(gid) { return view[gid].hasMine; });
    if (!view[cur] && (anyMineLive || meta[cur])) {
      if (best.gid !== cur && !_dir.frozen) _dirDoSwitch(best.gid, best.reason);
      else { _dir.pending = null; _dirSyncBanner(); }
      return;
    }

    // A game is selected. Hold it while its current drive is alive.
    var dk = _dirDriveKey(cur);
    if (_dir.curDriveKey === null) _dir.curDriveKey = dk;
    if (dk === _dir.curDriveKey) {
      if (_dir.stayDriveKey === dk) { _dir.pending = null; _dirSyncBanner(); return; }
      // A pending switch whose target is still the best eligible game
      // (or a scoring-play interrupt still in the eligible view) keeps
      // its countdown: a payload landing inside the 3-second window must
      // not silently kill a switch the viewer is already being shown.
      if (_dir.pending && view[_dir.pending.gid]
          && (best.gid === _dir.pending.gid || _dir.pending.kind === 'score')) {
        _dirSyncBanner();
        return;
      }
      // Otherwise the best other game waits On deck until this drive ends.
      _dir.pending = null; _dirSyncBanner();
      return;
    }
    // Drive ended: hand off to the best game if it is not this one --
    // unless the current game is still eligible and the challenger only
    // edges it. Trading the screen every drive as the situation
    // multipliers flip is worse than staying; a real takeover (scoring
    // interrupt, eligibility preempt) never waits on this margin.
    _dir.curDriveKey = dk;
    _dir.stayDriveKey = null;
    var curEntry = view[cur];
    if (best.gid !== cur && curEntry && best.score < curEntry.score * _DIR_SWITCH_MARGIN) {
      _dir.pending = null; _dirSyncBanner();
      return;
    }
    if (best.gid !== cur && !_dir.frozen) _dirStartPending(best.gid, best.reason, 'switch');
    else { _dir.pending = null; _dirSyncBanner(); }
  }

  function _dirClosestFinish() {
    // Eligibility gate: an in-progress game always outranks an ended one,
    // so finals are only considered when nothing is live or at halftime.
    var bestGid = null, bestKey = null;
    ['live', 'final'].forEach(function(pass) {
      if (bestGid !== null) return;
      _nflMatchupOptions().forEach(function(o) {
        var g = _nflGameInfo(o.id);
        if (!g) return;
        var norm = _normGameStatus(g);
        var inPass = pass === 'live'
          ? (norm === 'live' || norm === 'halftime')
          : norm === 'final';
        if (!inPass) return;
        var sit = _dirSit(g, norm);
        if (sit.diff === null) return;
        if (bestKey === null || sit.diff < bestKey) { bestKey = sit.diff; bestGid = o.id; }
      });
    });
    return bestGid;
  }

  // 1s tick (called from the page _tick): countdown + freeze state.
  function _dirTick() {
    if (!_dir.on) return;
    var frozen = _dirFrozenNow();
    if (frozen !== _dir.frozen) {
      _dir.frozen = frozen;
      _dirSyncBanner();
    }
    if (!_dir.pending) return;
    if (frozen || _dir.paused || _dir.pinned) { _dirSyncBanner(); return; }
    _dir.pending.secs -= 1;
    if (_dir.pending.secs <= 0) {
      var p = _dir.pending;
      _dirDoSwitch(p.gid, p.reason);
    } else {
      _dirSyncBanner();
    }
  }

  // ── Director rendering ───────────────────────────────────────────────────
  var _DIR_ICONS = {
    pin: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 4h6l-1 7 3 3v2H7v-2l3-3-1-7z"/><path d="M12 16v5"/></svg>',
    pause: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M9 5v14"/><path d="M15 5v14"/></svg>',
    play: '<svg width="17" height="17" viewBox="0 0 24 24" fill="currentColor" stroke="none" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>',
    bell: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 9a6 6 0 1 0-12 0c0 6-2.5 7-2.5 7h17S18 15 18 9"/><path d="M10 20a2.2 2.2 0 0 0 4 0"/></svg>',
    chev: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg>',
    gear: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="3.2"/><path d="M19.4 15a1.7 1.7 0 0 0 .34 1.87l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06A1.7 1.7 0 0 0 15 19.4a1.7 1.7 0 0 0-1 1.55V21a2 2 0 1 1-4 0v-.09A1.7 1.7 0 0 0 9 19.4a1.7 1.7 0 0 0-1.87.34l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.7 1.7 0 0 0 4.6 15a1.7 1.7 0 0 0-1.55-1H3a2 2 0 1 1 0-4h.09A1.7 1.7 0 0 0 4.6 9a1.7 1.7 0 0 0-.34-1.87l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.7 1.7 0 0 0 9 4.6a1.7 1.7 0 0 0 1-1.55V3a2 2 0 1 1 4 0v.09a1.7 1.7 0 0 0 1 1.51 1.7 1.7 0 0 0 1.87-.34l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.7 1.7 0 0 0 19.4 9c.23.6.86 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.7 1.7 0 0 0-1.51 1z"/></svg>'
  };

  // My Team / Big Plays quick toggles: rendered in the control row beside
  // Settings (not inside the popover) so they are one tap away. Same ids
  // and classes the filter chip bar used, so the existing click wiring in
  // _render() binds them unchanged.
  function _quickToggleBtnsHtml() {
    var myTeamBtn = _myRids.size
      ? '<button type="button" class="rz-myteam-btn' + (_myTeamOnly ? ' active' : '') + '" id="rz-myteam-btn" aria-pressed="' + (_myTeamOnly ? 'true' : 'false') + '">My Team</button>'
      : '';
    var bigBtn = '<button type="button" class="rz-bigplays-btn' + (_bigPlaysOnly ? ' active' : '') + '" id="rz-bigplays-btn" aria-pressed="' + (_bigPlaysOnly ? 'true' : 'false') + '">Big Plays</button>';
    return myTeamBtn + bigBtn;
  }

  // Compact header: the Director card is gone. The control row carries
  // the Director label + master toggle on the left and, on the right, the
  // My Team / Big Plays quick toggles beside the Settings button; the
  // remaining header controls (view tabs, the Filter panel, scope,
  // Director settings, appearance) live in the Settings popover. Scope
  // also has a slim standalone row above the matchup strip; both render
  // from _scope and stay in sync through _render().
  function _dirControlHtml() {
    // A filter set inside the closed Settings popover is invisible from
    // the row (Kaedon, 2026-12-24: his play log looked out of sync and
    // nothing showed a filter was on), so the Settings button carries
    // the same count the popover's Filter toggle shows.
    var filterCount = _activeFilterCount();
    var filterBadge = filterCount
      ? '<span class="rz-tab-badge rz-filter-badge" aria-hidden="true">' + filterCount + '</span>' : '';
    return '<div class="rz-ctrl-wrap">'
      + '<div class="rz-ctrl-row">'
      + '<div class="rz-ctrl-dir"><span class="rz-dir-title">Director</span>'
      + '<button type="button" class="rz-dir-switch' + (_dir.on ? ' is-on' : '') + '" id="rz-dir-toggle" role="switch" aria-checked="' + (_dir.on ? 'true' : 'false') + '" aria-label="Director"><span class="rz-dir-knob"></span></button>'
      + '</div>'
      + '<div class="rz-ctrl-actions">' + _quickToggleBtnsHtml()
      + '<button type="button" class="rz-settings-btn" id="rz-settings-btn" aria-haspopup="true" aria-expanded="' + (_settingsOpen ? 'true' : 'false') + '" aria-label="' + (filterCount ? 'Settings, ' + filterCount + (filterCount === 1 ? ' filter' : ' filters') + ' active' : 'Settings') + '">' + _DIR_ICONS.gear + '<span class="rz-settings-label">Settings</span>' + filterBadge + '</button>'
      + '</div>'
      + '</div>'
      + (_settingsOpen ? _settingsPopoverHtml() : '')
      + '</div>';
  }

  function _settingsPopoverHtml() {
    var modes = [['mine', 'My Team'], ['follow', 'Follow'], ['clutch', 'Clutch Time']];
    var alertsOn = _pushState === 'granted';
    var tabs = _tabsFor().map(function(t) {
      var badge = (t.key === 'plays' && _unreadCount > 0 && _activeTab !== 'plays')
        ? '<span class="rz-tab-badge">' + (_unreadCount > 99 ? '99+' : _unreadCount) + '</span>' : '';
      return '<button type="button" class="rz-tab-btn' + (_activeTab === t.key ? ' active' : '') + '" data-tab="' + t.key + '">' + t.label + badge + '</button>';
    }).join('');
    var scopeHtml = _renderScopeToggle();
    var darkOn = _liveDarkOn(_anyLive());
    return '<div class="rz-set-backdrop" id="rz-set-backdrop"></div>'
      + '<div class="rz-set-pop" role="dialog" aria-label="ScoreZone settings">'
      + '<div class="rz-set-sec"><div class="rz-set-label">View</div>'
      + '<div class="rz-set-tabs">' + tabs + '</div></div>'
      + '<div class="rz-set-sec"><div class="rz-set-label">Filters</div>'
      + _renderFilterChips() + '</div>'
      + (scopeHtml ? '<div class="rz-set-sec"><div class="rz-set-label">Scope</div>' + scopeHtml + '</div>' : '')
      + '<div class="rz-set-sec' + (_dir.on ? '' : ' is-off') + '"><div class="rz-set-label">Director</div>'
      + '<div class="rz-dir-modes" role="group" aria-label="Director mode">'
      + modes.map(function(m) {
          return '<button type="button" class="rz-dir-mode' + (_dir.mode === m[0] ? ' active' : '') + '" data-dir-mode="' + m[0] + '" aria-pressed="' + (_dir.mode === m[0] ? 'true' : 'false') + '"' + (_dir.on ? '' : ' disabled') + '>' + m[1] + '</button>';
        }).join('')
      + '</div>'
      + '<div class="rz-set-dir-actions">'
      + '<button type="button" class="rz-dir-iconbtn' + (_dir.pinned ? ' active' : '') + '" id="rz-dir-pin" aria-label="Pin current game" aria-pressed="' + (_dir.pinned ? 'true' : 'false') + '"' + (_dir.on ? '' : ' disabled') + '>' + _DIR_ICONS.pin + '<span>Pin</span></button>'
      + '<button type="button" class="rz-dir-iconbtn' + (_dir.paused ? ' active' : '') + '" id="rz-dir-pause" aria-label="Pause Director" aria-pressed="' + (_dir.paused ? 'true' : 'false') + '"' + (_dir.on ? '' : ' disabled') + '>' + (_dir.paused ? _DIR_ICONS.play : _DIR_ICONS.pause) + '<span>' + (_dir.paused ? 'Resume' : 'Pause') + '</span></button>'
      + '<button type="button" class="rz-dir-iconbtn' + (alertsOn ? ' active' : '') + '" id="rz-dir-alerts" aria-label="Touchdown alerts" aria-pressed="' + (alertsOn ? 'true' : 'false') + '">' + _DIR_ICONS.bell + '<span>Alerts</span></button>'
      + '</div></div>'
      + '<div class="rz-set-sec"><div class="rz-set-label">Appearance</div>'
      + '<div class="rz-set-appear" role="group" aria-label="Appearance">'
      + '<button type="button" class="rz-appear-btn' + (darkOn ? ' active' : '') + '" data-appearance="dark" aria-pressed="' + (darkOn ? 'true' : 'false') + '">Dark</button>'
      + '<button type="button" class="rz-appear-btn' + (!darkOn ? ' active' : '') + '" data-appearance="light" aria-pressed="' + (!darkOn ? 'true' : 'false') + '">Light</button>'
      + '</div></div>'
      + '</div>';
  }

  // Control clicks are delegated ONCE on the persistent page root, never
  // bound per node. The old per-node binding stacked: _dirSyncBanner and
  // _dirSyncLog both re-ran the wiring on every sync, so a tap on a
  // long-lived node flipped state once per stacked listener (an even
  // count read as "nothing happens"). Delegation survives re-renders
  // (fresh nodes bubble to the same root) and can never stack.
  var _dirDelegated = false;
  function _dirWireControls() {
    if (_dirDelegated) return;
    _dirDelegated = true;
    root.addEventListener('click', _dirOnClick);
  }

  function _dirOnClick(ev) {
    var t = ev.target;
    if (!t || typeof t.closest !== 'function') return;
    if (t.closest('[data-dir-stay]')) {
      var cur = _filters.nfl;
      _dir.pending = null;
      if (cur && cur !== 'all') _dir.stayDriveKey = _dirDriveKey(cur);
      _dirLog('You stayed here.');
      _dirSyncBanner();
      return;
    }
    if (t.closest('[data-dir-now]')) {
      var p = _dir.pending;
      if (p) _dirDoSwitch(p.gid, p.reason);
      return;
    }
    var modeBtn = t.closest('[data-dir-mode]');
    if (modeBtn) {
      _dir.mode = modeBtn.getAttribute('data-dir-mode') || 'mine';
      _dir.metaStamp = null; _dir.settled = false;
      if (_dir.mode === 'follow') _dirLoadWatchlist();
      _dirSavePrefs();
      _render();
      _dirEvaluate();
      return;
    }
    if (t.closest('#rz-dir-toggle')) {
      // State is the source of truth: flip _dir.on exactly once per tap,
      // in every Director state (loading, frozen, settled, paused), and
      // let the render read the new state. No early returns.
      _dir.on = !_dir.on;
      if (!_dir.on) { _dir.pending = null; }
      if (_dir.on && _dir.mode === 'follow') _dirLoadWatchlist();
      _dirSavePrefs();
      _render();
      _dirEvaluate();
      return;
    }
    if (t.closest('#rz-dir-pin')) {
      _dir.pinned = !_dir.pinned;
      if (_dir.pinned) _dir.pending = null;
      _render();
      _dirEvaluate();
      return;
    }
    if (t.closest('#rz-dir-pause')) {
      _dir.paused = !_dir.paused;
      if (_dir.paused) _dir.pending = null;
      _render();
      _dirEvaluate();
      return;
    }
    if (t.closest('#rz-dir-alerts')) {
      // Wire to the page's real TD-alert flow: if the enable CTA is on the
      // page, press it; if alerts are already granted there is nothing to do.
      var en = root.querySelector('#rz-notif-enable');
      if (en) { en.click(); return; }
      if (_pushState === 'denied') {
        _dirLog('Touchdown alerts are blocked in browser settings.');
        _render();
      }
      return;
    }
    if (t.closest('#rz-dir-log-toggle')) {
      _dir.logOpen = !_dir.logOpen;
      _dirSyncLog();
    }
  }

  // Banner state -> DOM. The banner lives in a zero-height overlay anchor
  // inside the main card, so showing/clearing never shifts the layout.
  function _dirSyncBanner() {
    var bn = root.querySelector('#rz-dir-banner');
    if (!bn) return;
    var show = false, html = '';
    if (_activeTab !== 'plays') {
      bn.classList.remove('is-show');
      return;
    }
    if (_dir.on && _dir.frozen && !_dir.paused && !_dir.pinned && !_dir.settled) {
      show = true;
      html = '<span class="rz-dir-banner-text">Director paused while you browse</span>';
    } else if (_dir.on && _dir.pending) {
      var meta = _dirMeta();
      var m = meta[_dir.pending.gid];
      var label = m ? m.label : _dir.pending.gid;
      show = true;
      html = '<span class="rz-dir-banner-text">Switching to ' + _esc(label) + ' in ' + _dir.pending.secs
        + '. ' + _esc(_dir.pending.reason) + '</span>'
        + '<span class="rz-dir-banner-btns">'
        + '<button type="button" class="rz-dir-banner-btn" data-dir-stay="1">Stay</button>'
        + '<button type="button" class="rz-dir-banner-btn is-now" data-dir-now="1">Switch now</button>'
        + '</span>';
    }
    if (!show) {
      if (bn.classList.contains('is-show')) {
        bn.classList.remove('is-show');
        // Let the ease-out finish before clearing the content.
        var stale = bn;
        setTimeout(function() {
          if (!stale.classList.contains('is-show')) stale.innerHTML = '';
        }, 360);
      } else {
        bn.innerHTML = '';
      }
      return;
    }
    bn.innerHTML = '<div class="rz-dir-banner-card">' + html + '</div>';
    // Force a style flush so the enter transition runs from the hidden state.
    void bn.offsetWidth;
    bn.classList.add('is-show');
    _dirWireControls();
  }

  function _dirLogHtml() {
    if (!_dir.on || !_dir.log.length) return '';
    var last = _dir.log[_dir.log.length - 1];
    var head = '<button type="button" class="rz-dir-log-head" id="rz-dir-log-toggle" aria-expanded="' + (_dir.logOpen ? 'true' : 'false') + '">'
      + '<span class="rz-dir-log-last">' + _esc(last.t + ' · ' + last.text) + '</span>'
      + '<span class="rz-dir-log-chev' + (_dir.logOpen ? ' is-open' : '') + '">' + _DIR_ICONS.chev + '</span></button>';
    var body = '';
    if (_dir.logOpen) {
      body = '<div class="rz-dir-log-list">' + _dir.log.slice().reverse().map(function(e) {
        return '<div class="rz-dir-log-row"><span class="rz-dir-log-time">' + _esc(e.t) + '</span><span>' + _esc(e.text) + '</span></div>';
      }).join('') + '</div>';
    }
    return head + body;
  }

  function _dirSyncLog() {
    var el = root.querySelector('#rz-dir-log');
    if (!el) return;
    el.innerHTML = _dirLogHtml();
    el.style.display = (_dir.on && _dir.log.length) ? '' : 'none';
    _dirWireControls();
  }

  // Called at the end of _render() and _partialUpdate(): the control card,
  // banner, and log live outside the regions partial updates patch, so
  // Director re-syncs its own DOM after every paint.
  function _dirAfterRender() {
    _dirWireControls();
    _dirSyncBanner();
    _dirSyncLog();
  }

  // Slim combined reason + On deck line for the board foot.
  function _dirBoardFootHtml(g) {
    if (!_dir.on || !g) return '';
    var gid = _filters.nfl;
    var meta = _dirMeta();
    var parts = [];
    if (_dir.settled) {
      parts.push('Your players are final. Director settled on the closest finish.');
    } else {
      var cur = meta[gid];
      if (cur) parts.push((g.away || '') + ' at ' + (g.home || '') + ' · ' + cur.reason);
      var deck = _dirBest(_dirActiveView(meta), gid);
      parts.push(deck ? 'On deck: ' + deck.label + '. ' + deck.reason : 'On deck: none');
    }
    return '<div class="rz-dir-foot">' + _esc(parts.join(' · ')) + '</div>';
  }

  // ── Field position helpers (sticky bar fallback) ──
  // Spots are absolute field coordinates: 0 at the away goal line, 100 at
  // the home goal line.
  function _fbNormTeam(t) {
    var s = String(t || '').trim().toUpperCase();
    return ({ JAC: 'JAX', WSH: 'WAS', OAK: 'LV', SD: 'LAC', STL: 'LAR' })[s] || s;
  }
  function _fbSpotAbs(label, away, home) {
    var raw = String(label || '').trim().toUpperCase().replace(/\s+/g, ' ');
    if (/^(50|MIDFIELD)$/.test(raw)) return 50;
    var m = raw.match(/^([A-Z]{2,3})\s+(\d{1,2})$/);
    if (!m) return null;
    var terr = _fbNormTeam(m[1]), yard = Number(m[2]);
    if (yard < 0 || yard > 50) return null;
    if (terr === away) return yard;
    if (terr === home) return 100 - yard;
    return null;
  }
  // Fallback field board's own drive-signature registry (the shared app.js
  // renderer keeps its own): the last drive this fallback rendered, so a
  // live single-play arrival can be told apart from bulk jumps.
  var _fbPrevSig = null;
  var _fbAnimType = null; // animation the fallback board last emitted (score pop hook)

  // Fallback field board: since v2 (2026-11-30) the board is one shared
  // renderer in app.js (window._rzFieldBoardHtml, an SVG field). This page
  // only reaches the fallback when app.js's helpers did not load, and the
  // v2 markup cannot be drawn without them, so the board falls back to the
  // plain score row (no field) instead of a stale copy of the old board.
  function _nflFieldBoardHtml(g, plays) {
    _fbPrevSig = null;
    _fbAnimType = null;
    return '';
  }


  // ── Dynamicity (2026-11-15): updates land instead of swapping ─────────────
  var _dynPrev = { nflKey: null, nflScores: null, clock: '', sit: '', hero: {}, heroScores: {} };
  var _dynFlashHero = false;
  var _dynEntered = false;

  function _dynReduced() {
    try { return !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches); }
    catch (e) { return false; }
  }
  function _dynTeamColor(t) {
    var pair = (window.BR_TEAM_COLORS || {})[String(t || '').toUpperCase()];
    return pair ? pair[0] : '#16a34a';
  }

  // Live-window dark: ScoreZone borrows the REAL site dark mode
  // (data-theme="dark" on <html>, via window.brBorrowTheme) instead of
  // painting a scoped imitation, so the top nav, the bottom dock and the
  // box-score sheet (mounted outside #rz-root) all share the one palette.
  // The borrow never writes the persisted 'theme' preference: the choice
  // lives only in rzLiveDark, and leaving ScoreZone hands the user's own
  // theme back. Default on while games are live until the user picks
  // otherwise on this page.
  function _liveDarkPref() {
    try { return localStorage.getItem('rzLiveDark'); } catch (e) { return null; }
  }
  function _liveDarkOn(live) {
    var p = _liveDarkPref();
    if (p === '1') return true;
    if (p === '0') return false;
    return !!live;
  }
  function _globalDark() {
    return document.documentElement.getAttribute('data-theme') === 'dark';
  }
  var _rzBorrowed = false;       // this instance currently holds the borrow
  var _rzBorrowSettling = false; // our own data-theme write is landing
  function _applyBorrowed(dark) {
    if (typeof window.brBorrowTheme !== 'function') return;
    _rzBorrowSettling = true;
    try { window.brBorrowTheme(dark); } catch (e) {}
    // MutationObserver callbacks run as microtasks, before this macrotask
    // releases the guard, so our own write is never read as external.
    setTimeout(function() { _rzBorrowSettling = false; }, 0);
  }
  function _syncLiveDark(live) {
    var want = _liveDarkOn(live);
    if (want && !_rzBorrowed && !_globalDark()) {
      _rzBorrowed = true;
      _applyBorrowed(true);
    } else if (!want && _rzBorrowed) {
      _rzBorrowed = false;
      _applyBorrowed(false);
    }
    // Global dark already satisfies "on"; global light + no want = nothing.
  }
  function _restoreBorrowedTheme() {
    if (!_rzBorrowed) return;
    _rzBorrowed = false;
    _applyBorrowed(false);
  }
  // The user flipping the site's own theme toggle mid-borrow takes manual
  // control: the borrow ends silently (their persisted choice now rules,
  // so there is nothing to restore on exit).
  if (window.MutationObserver) {
    new MutationObserver(function() {
      if (_rzBorrowSettling) return;
      if (_rzBorrowed && !_globalDark()) _rzBorrowed = false;
    }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    // Soft-nav swaps #page-root in place: the moment this page's root is
    // detached, hand the borrowed theme back (the _tick detach branch is
    // the backstop if this observer was GC'd with the old DOM).
    if (root.parentNode) {
      new MutationObserver(function() {
        if (root.isConnected === false) _restoreBorrowedTheme();
      }).observe(root.parentNode, { childList: true });
    }
  }

  // Condensed sticky bar: pins under the ScoreZone header while the hero
  // field board is scrolled out of view, synced from the same game object
  // the board renders. Its field is the Matchups drive bar (mb-fld-*
  // markup/CSS) fed with this game's drive state; the bar itself only
  // appears once the field board is gone (see _bindStickyBar).
  function _stickyFieldPos(g) {
    try {
      if (window._rzFieldPosition) {
        var fp = window._rzFieldPosition(Object.assign({}, g, { status: 'live' }));
        if (fp) return fp;
      }
    } catch (e) {}
    // Fallback derivation, mirroring _nflFieldBoardHtml (used when the
    // shared app.js helpers did not load).
    if (!g.field_position_reliable) return null;
    var away = _fbNormTeam(g.away), home = _fbNormTeam(g.home);
    var poss = _fbNormTeam(g.possession);
    if (!poss || (poss !== away && poss !== home)) return null;
    var spot = _fbSpotAbs(g.yard_line, away, home);
    if (spot == null) return null;
    var side = poss === away ? 'away' : 'home';
    var ltg = null, distN = parseInt(String(g.distance), 10);
    var toGoal = side === 'away' ? 100 - spot : spot;
    var goalToGo = /goal/i.test(String(g.distance)) || (!isNaN(distN) && distN >= toGoal);
    if (!isNaN(distN) && distN >= 1 && !goalToGo) {
      var gain = side === 'away' ? spot + distN : spot - distN;
      if (gain > 0 && gain < 100) ltg = gain;
    }
    return { spot: spot, side: side, ltg: ltg, label: g.yard_line || '', toGoal: toGoal, goalToGo: goalToGo };
  }

  // Possession colour for the drive bar: the site team colour, lifted to
  // the same 0.45 HSL lightness floor the Matchups bar applies in dark
  // mode so dark primaries (GB, CHI, LV) stay readable on the dark card.
  function _stickyTc(team) {
    var raw = _dynTeamColor(team);
    var dark = false;
    try { dark = document.documentElement.getAttribute('data-theme') === 'dark'; } catch (e) {}
    if (!dark) return raw;
    var h = String(raw).replace('#', '');
    if (h.length !== 6) return raw;
    var r = parseInt(h.slice(0, 2), 16) / 255, gg = parseInt(h.slice(2, 4), 16) / 255, b = parseInt(h.slice(4, 6), 16) / 255;
    var mx = Math.max(r, gg, b), mn = Math.min(r, gg, b), l = (mx + mn) / 2;
    if (l >= 0.45) return raw;
    var d = mx - mn, s = d === 0 ? 0 : (l < 0.5 ? d / (mx + mn) : d / (2 - mx - mn)), hue = 0;
    if (d !== 0) { if (mx === r) hue = ((gg - b) / d) % 6; else if (mx === gg) hue = (b - r) / d + 2; else hue = (r - gg) / d + 4; hue *= 60; if (hue < 0) hue += 360; }
    l = 0.45;
    var c = (1 - Math.abs(2 * l - 1)) * s, x = c * (1 - Math.abs(((hue / 60) % 2) - 1)), m = l - c / 2, rr = 0, g2 = 0, bb = 0;
    if (hue < 60) { rr = c; g2 = x; } else if (hue < 120) { rr = x; g2 = c; } else if (hue < 180) { g2 = c; bb = x; }
    else if (hue < 240) { g2 = x; bb = c; } else if (hue < 300) { rr = x; bb = c; } else { rr = c; bb = x; }
    var to = function(v) { var n2 = Math.round((v + m) * 255).toString(16); return n2.length === 1 ? '0' + n2 : n2; };
    return '#' + to(rr) + to(g2) + to(bb);
  }

  // Animation state for the sticky bar: _stickyBarHtml records the
  // values it rendered into _stickyCur; after the rebuilt bar is in the
  // DOM, _animStickyBar FLIPs the moving parts from _stickyPrev (what
  // the previous bar showed) so a drive update glides instead of
  // jumping, and flashes a changed score like the hero board does.
  var _stickyPrev = null;
  var _stickyCur = null;

  function _stickyBarHtml(g) {
    if (_normGameStatus(g) !== 'live') { _stickyCur = null; return ''; }
    var aPts = (g.away_pts === '' || g.away_pts == null) ? '0' : g.away_pts;
    var hPts = (g.home_pts === '' || g.home_pts == null) ? '0' : g.home_pts;
    var clock = [_fmtQuarter(g.game_quarter || ''), g.game_clock || ''].filter(Boolean).join(' · ') || 'LIVE';
    var sit = _downDist({ down: g.down, distance: g.distance }) || '';
    var drive = '';
    var fillW = null, ballPct = null, fdPct = null;
    var fp = _stickyFieldPos(g);
    if (fp && fp.spot != null) {
      // The Matchups drive bar, verbatim markup: striped pill track,
      // team-colour gradient fill ending on the ball, yellow FD tick.
      // Geometry matches driveBarHtml in app.js (x = 10 + spot * 0.8;
      // the fill runs from the offence's own goal line to the ball).
      var xOf = function(a) { return Math.round((10 + a * 0.8) * 10) / 10; };
      var atkAway = fp.side === 'away';
      fillW = (Math.round((atkAway ? fp.spot : (100 - fp.spot)) * 8) / 10) + '%';
      ballPct = xOf(fp.spot) + '%';
      fdPct = (fp.ltg != null) ? xOf(Math.min(Math.max(fp.ltg, 1), 99)) + '%' : null;
      var fdTick = (fdPct != null)
        ? '<span class="mb-fld-fd" style="left:' + fdPct + '"></span>' : '';
      drive = '<div class="mb-fld-bar rz-sticky-drive" style="--mb-tc:' + _stickyTc(atkAway ? g.away : g.home) + '" aria-hidden="true">'
        + '<div class="mb-fld-track">'
        + '<span class="mb-fld-fill ' + (atkAway ? 'mb-away' : 'mb-home') + '" style="width:' + fillW + '"></span>'
        + fdTick + '<span class="mb-fld-ball" style="left:' + ballPct + '"></span></div></div>';
    }
    _stickyCur = {
      key: String(g.away || '') + '@' + String(g.home || ''),
      side: fp ? fp.side : null,
      fillW: fillW, ballX: ballPct, fdX: fdPct,
      aPts: aPts, hPts: hPts, clock: clock, sit: sit,
      away: g.away || '', home: g.home || ''
    };
    return '<div class="rz-sticky-bar" aria-hidden="true">'
      + '<span class="rz-sticky-team">' + _esc(g.away || '') + ' <b>' + aPts + '</b></span>'
      + '<span class="rz-sticky-mid"><span class="rz-sticky-clock">' + _esc(clock) + '</span>'
      + (sit ? '<span class="rz-sticky-sit">' + _esc(sit) + '</span>' : '') + drive + '</span>'
      + '<span class="rz-sticky-team right"><b>' + hPts + '</b> ' + _esc(g.home || '') + '</span></div>';
  }

  // The sticky bar is position:fixed under the ScoreZone header and shows
  // ONLY while the hero field board is not visible. An IntersectionObserver
  // on the field board with a negative top root margin (site nav + sticky
  // header height) does the flipping: the board counts as gone exactly
  // when it has scrolled under the header, so there is no scroll zone
  // where both show or neither does. Rebound after every render because
  // _render/_partialUpdate rebuild the board and bar elements.
  // Post-render motion for the rebuilt sticky bar. The bar element is
  // replaced wholesale on every render, so CSS transitions alone never
  // run: park each moving part at the previous render's value, force a
  // reflow, then restore the new value and let the scoped .rz-sticky-bar
  // transitions (dashboard.css) carry it there. A changed score gets
  // the hero board's team-colour flash; clock / situation changes get
  // the same quiet changed-flash the board's pill uses. Same game only:
  // a game switch snaps. Reduced motion: everything lands instantly.
  function _animStickyBar(bar) {
    var cur = _stickyCur;
    var prev = _stickyPrev;
    _stickyPrev = cur;
    if (!bar || !cur || !prev || prev.key !== cur.key || _dynReduced()) return;
    var glide = function(el, prop, from, to) {
      if (!el || from == null || to == null || from === to) return;
      el.style.transition = 'none';
      el.style[prop] = from;
      void el.offsetWidth;
      el.style.transition = '';
      el.style[prop] = to;
    };
    // The fill is anchored to the attacking team's goal line, so it
    // only glides within the same possession; the ball and the FD tick
    // live in absolute field coordinates and glide across a flip too.
    if (prev.side === cur.side) {
      glide(bar.querySelector('.mb-fld-fill'), 'width', prev.fillW, cur.fillW);
    }
    glide(bar.querySelector('.mb-fld-ball'), 'left', prev.ballX, cur.ballX);
    glide(bar.querySelector('.mb-fld-fd'), 'left', prev.fdX, cur.fdX);
    var num = function(v) { var n = parseFloat(v); return isNaN(n) ? null : n; };
    var scoreChanged = function(a, b) {
      var na = num(a), nb = num(b);
      return (na != null && nb != null) ? na !== nb : String(a) !== String(b);
    };
    var bs = bar.querySelectorAll('.rz-sticky-team b');
    if (bs[0] && scoreChanged(prev.aPts, cur.aPts)) {
      bs[0].classList.add('rz-score-flash-team');
      bs[0].style.setProperty('--rz-flash', _dynTeamColor(cur.away));
    }
    if (bs[1] && scoreChanged(prev.hPts, cur.hPts)) {
      bs[1].classList.add('rz-score-flash-team');
      bs[1].style.setProperty('--rz-flash', _dynTeamColor(cur.home));
    }
    var clockEl = bar.querySelector('.rz-sticky-clock');
    if (clockEl && prev.clock !== cur.clock) clockEl.classList.add('rz-changed-flash');
    var sitEl = bar.querySelector('.rz-sticky-sit');
    if (sitEl && prev.sit !== cur.sit) sitEl.classList.add('rz-changed-flash');
  }

  var _stickyObs = null;
  function _bindStickyBar() {
    if (_stickyObs) { _stickyObs.disconnect(); _stickyObs = null; }
    if (!root || !root.querySelector) return;
    var bar = root.querySelector('.rz-sticky-bar');
    if (!bar) return;
    _animStickyBar(bar);
    var board = root.querySelector('#rz-nfl-board');
    var field = board ? (board.querySelector('.rz-fb') || board) : null;
    // No Bar (Kaedon, 2026-12-24): the page has no .rz-header anymore, so
    // the sticky bar pins directly under the site nav. Clear any
    // --rz-header-h a previous version measured inline onto <html> so a
    // stale value can never offset the bar.
    document.documentElement.style.removeProperty('--rz-header-h');
    var navH = parseFloat(window.getComputedStyle(document.documentElement).getPropertyValue('--rz-nav-h')) || 0;
    if (!field || typeof window.IntersectionObserver !== 'function') {
      bar.classList.remove('is-on');
      return;
    }
    var topOff = Math.max(0, Math.round(navH));
    _stickyObs = new window.IntersectionObserver(function(entries) {
      for (var i = 0; i < entries.length; i++) {
        bar.classList.toggle('is-on', !entries[i].isIntersecting);
      }
    }, { rootMargin: '-' + topOff + 'px 0px 0px 0px', threshold: 0 });
    _stickyObs.observe(field);
  }

  // Moments film rail: TDs, 40+ style big plays (the feed's own big-play
  // rule) and turnovers, from the events the feed already carries. The
  // rail is a FILM rail: a play only earns a card when it actually has a
  // clip (the same clip fields the feed's Watch contract reads) or a
  // poster image; clipless plays stay in the feed as normal play cards
  // instead of sitting here as black placeholder boxes. The rail also
  // honours the feed's active scope via _eventMatches (My Team shows
  // only the viewer's players, Big Plays / game / position filters
  // match the feed), and it is rebuilt with every render, so a scope
  // change re-rails alongside the feed.
  //
  // The whole card is the player (Kaedon's locked design, 2026-11-15):
  // no Watch pill -- tapping anywhere on a card grows it in place to
  // the rail's full width over 450ms, its media becoming the 16:9 clip
  // (which starts playing), while the sibling cards slide away; an X
  // button on the grown card's name line closes it. The clip lives
  // INSIDE the grown card (the rail is still its own clip surface,
  // sharing the feed's one-open-clip key -- never a forward to the feed
  // card's toggle: the feed is paginated, so a moment whose card is on
  // another page has no feed toggle in the DOM to forward to). A render
  // that rebuilds the rail restores the grown card from _openClipKey.
  // The clip panel lives inside the card's media box: the thumbnail IS
  // the player surface, its own box growing from the compact rect into
  // the 16:9 player (Kaedon, 2026-11-16: the clip must grow from the
  // little thumbnail, not from below it -- the first build collapsed
  // the thumbnail away and popped a separate panel in under the name
  // line, so the expansion appeared to start below the thumbnail).
  function _momentMediaHtml(ev, initials) {
    if (ev.clipPosterUrl) {
      return '<img class="rz-moment-poster" src="' + _esc(ev.clipPosterUrl) + '" alt="" loading="lazy">';
    }
    // Clip but no poster: the player's headshot, resolved exactly like
    // the feed avatar (ESPN-first through brPlayerThumbUrl, team logo
    // for DEF), layered over the initials so a failed image falls back
    // to them, never to a black box. Resolved inline here (not via the
    // shared _headshot helper) because this renderer is extracted and
    // exercised on its own by the Moments harness.
    var isDef = String(ev.pos || '').toUpperCase() === 'DEF';
    var src, onErr;
    if (isDef) {
      var dt = String(ev.nflTeam || ev.pid || '').toUpperCase();
      if (dt === 'WSH') dt = 'WAS';
      src = '/static/images/team_logos/' + dt + '.png';
      onErr = "this.style.display='none'";
    } else {
      var mp = (typeof _state !== 'undefined' && _state.player_info && _state.player_info[ev.pid]) || {};
      src = (typeof window !== 'undefined' && typeof window.brPlayerThumbUrl === 'function')
        ? window.brPlayerThumbUrl({ id: ev.pid, position: ev.pos || mp.pos || '', espnHeadshot: mp.espnHeadshot || '' })
        : (mp.espnHeadshot || ('https://sleepercdn.com/content/nfl/players/thumb/' + ev.pid + '.jpg'));
      onErr = "this.style.display='none'";
    }
    return '<span class="rz-moment-initials" aria-hidden="true">' + _esc(initials) + '</span>'
      + '<img class="rz-moment-poster rz-moment-headshot" src="' + _esc(src) + '" alt="" loading="lazy" onerror="' + onErr + '">';
  }
  function _momentsRailHtml() {
    if (_activeTab !== 'plays') return '';
    var seen = {}, items = [];
    (_feed || []).forEach(function(ev) {
      if (!ev || items.length >= 10) return;
      if (!_eventMatches(ev)) return;
      // Any play with a clip is a Moment (Kaedon, 2026-11-30): there is
      // no play-size gate -- a TD, a 4+ point play and a turnover earn
      // nothing here that an ordinary clipped play does not. The clip
      // fields are the only gate (a tweet-matched play whose video is
      // still processing counts: clipTweetId alone qualifies).
      if (!(ev.clipTweetId || ev.clipVideoUrl || ev.clipPosterUrl)) return;
      var k = String(ev.playId || _eid(ev));
      if (seen[k]) return;
      seen[k] = 1;
      items.push(ev);
    });
    // Restore-by-key: if the rail owns the open clip, its card renders
    // grown with the player filled in. If the play fell
    // out of the rail (scope change, clip aged out), the surface closes
    // gracefully instead of pointing at a card that no longer exists.
    var railOpenEv = null;
    if (_openClipSurface === 'rail' && _openClipKey) {
      for (var _ri = 0; _ri < items.length; _ri++) {
        if (String(items[_ri].playId || _eid(items[_ri])) === _openClipKey) { railOpenEv = items[_ri]; break; }
      }
      if (!railOpenEv) { _openClipKey = null; _openClipSurface = null; }
    }
    if (!items.length) return '';
    var cards = items.map(function(ev) {
      var k = String(ev.playId || _eid(ev));
      var grown = !!railOpenEv && ev === railOpenEv;
      var initials = (ev.name || '?').trim().split(/\s+/).map(function(w) { return w[0] || ''; }).join('').slice(0, 2).toUpperCase();
      var poster = _momentMediaHtml(ev, initials);
      var d = _n(ev.pts);
      var delta = (d > 0.0001 ? '+' : '') + _fmtFantasyDelta(d);
      return '<div class="rz-moment-card' + (grown ? ' is-grown' : '') + '"'
        + ' data-rail-card="' + _esc(k) + '"'
        + ' data-tweet="' + _esc(ev.clipTweetId || '') + '" data-clip-url="' + _esc(ev.clipUrl || '')
        + '" data-clip-video="' + _esc(ev.clipVideoUrl || '') + '" data-clip-poster="' + _esc(ev.clipPosterUrl || '') + '"'
        + ' role="button" tabindex="0" aria-expanded="' + (grown ? 'true' : 'false')
        + '" aria-label="Watch clip: ' + _esc(ev.name || '') + '">'
        + '<div class="rz-moment-media">' + poster
        + '<div class="rz-clip-panel' + (grown ? ' is-open' : '') + '" data-clip-panel="' + (grown ? _esc(k) : '') + '">'
        + (grown ? _clipFrameHtml(ev) : '') + '</div></div>'
        + '<div class="rz-moment-row"><span class="rz-moment-name">' + _esc(ev.name || '') + '</span>'
        + '<span class="rz-moment-delta">' + delta + '</span>'
        + '<button type="button" class="rz-moment-x" data-rail-close aria-label="Close clip">'
        + '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M3.5 3.5l9 9m0-9l-9 9" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" fill="none"/></svg>'
        + '</button></div>'
        + '</div>';
    }).join('');
    // Collapsible section (Kaedon, 2026-12-24): expanded by default,
    // the header button toggles the rail and the choice persists via
    // _savePrefs ('moments-collapsed'). Collapsed renders the header
    // only -- no cards -- so a poll re-render keeps it collapsed.
    // _momentsCollapsed is read defensively: the Moments harnesses
    // extract this block and eval it without that var in scope.
    var collapsed = (typeof _momentsCollapsed !== 'undefined' && _momentsCollapsed);
    var head = '<button type="button" class="rz-moments-rail-head" data-moments-toggle'
      + ' aria-expanded="' + (collapsed ? 'false' : 'true') + '"'
      + ' aria-label="' + (collapsed ? 'Expand Moments' : 'Collapse Moments') + '">'
      + '<span class="rz-moments-rail-label">Moments</span>'
      + '<span class="rz-moments-rail-count">' + items.length + '</span>'
      + '<span class="rz-moments-rail-chev' + (collapsed ? '' : ' is-open') + '">'
      + '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg>'
      + '</span></button>';
    if (collapsed) {
      return '<div class="rz-moments-rail-wrap is-collapsed">' + head + '</div>';
    }
    return '<div class="rz-moments-rail-wrap">' + head
      + '<div class="rz-moments-rail' + (railOpenEv ? ' has-grown' : '') + '">' + cards + '</div></div>';
  }

  // Post-render motion: count NFL scores up with a scoring-team colour
  // flash, highlight clock / situation changes, cross-animate fantasy
  // lead flips, and flash the viewer's matchup card on their scoring play.
  function _dynAfterRender() {
    var reduced = _dynReduced();
    var board = document.getElementById('rz-nfl-board');
    if (board) {
      var g = _nflGameInfo(_filters.nfl) || {};
      var key = String(_filters.nfl);
      var scores = board.querySelectorAll('.rz-nfl-score');
      var cur = Array.prototype.map.call(scores, function(el) { return parseInt(el.textContent, 10); });
      var pill = board.querySelector('.rz-nfl-live-pill');
      var sit = board.querySelector('.rz-nfl-sit');
      if (!reduced && _dynPrev.nflKey === key && _dynPrev.nflScores) {
        scores.forEach(function(el, i) {
          var from = _dynPrev.nflScores[i], to = cur[i];
          if (from == null || isNaN(from) || isNaN(to) || from === to) return;
          el.classList.add('rz-score-flash-team');
          el.style.setProperty('--rz-flash', _dynTeamColor(i === 0 ? g.away : g.home));
          // Roll the digit columns in place (shared brOdometer); fall
          // back to the plain count if app.js did not provide it.
          if (window.brOdometer) {
            window.brOdometer(el, { from: from, to: to, dp: 0, dur: 450 });
          } else {
            var t0 = null;
            var step = function(ts) {
              if (!t0) t0 = ts;
              var k = Math.min(1, (ts - t0) / 300);
              el.textContent = String(Math.round(from + (to - from) * k));
              if (k < 1) requestAnimationFrame(step); else el.textContent = String(to);
            };
            requestAnimationFrame(step);
          }
        });
        if (pill && _dynPrev.clock && pill.textContent !== _dynPrev.clock) pill.classList.add('rz-changed-flash');
        if (sit && _dynPrev.sit && sit.textContent !== _dynPrev.sit) sit.classList.add('rz-changed-flash');
      }
      _dynPrev.nflKey = key;
      _dynPrev.nflScores = cur;
      _dynPrev.clock = pill ? pill.textContent : '';
      _dynPrev.sit = sit ? sit.textContent : '';
    }
    var cards = root.querySelectorAll('.rz-mc-hero');
    cards.forEach(function(card) {
      var key = card.getAttribute('data-heromid');
      if (!key) return;
      var leadEl = card.querySelector('.rz-mch-score.lead');
      var sideEl = leadEl ? leadEl.closest('.rz-mch-side') : null;
      var side = leadEl ? (sideEl && sideEl.classList.contains('right') ? 'R' : 'L') : '';
      var prev = _dynPrev.hero[key];
      if (!reduced && prev !== undefined && prev && side && prev !== side) {
        card.classList.add('rz-lead-flip');
        card.querySelectorAll('.rz-mch-score').forEach(function(el) { el.classList.add('rz-score-cross'); });
      }
      _dynPrev.hero[key] = side;
      // Hero fantasy scores roll in place when they move (shared
      // brOdometer), keyed by roster id so a re-render of the same
      // matchup animates from the last value it showed.
      if (window.brOdometer) {
        card.querySelectorAll('.rz-mch-score').forEach(function(el) {
          var rid = el.getAttribute('data-score-rid');
          if (!rid) return;
          var to = parseFloat(el.textContent);
          var from = _dynPrev.heroScores[rid];
          if (!reduced && from != null && !isNaN(from) && !isNaN(to) && from !== to) {
            window.brOdometer(el, { from: from, to: to, dp: 1, dur: 500 });
          }
          if (!isNaN(to)) _dynPrev.heroScores[rid] = to;
        });
      }
    });
    if (_dynFlashHero) {
      _dynFlashHero = false;
      var mine = root.querySelectorAll('.rz-mc-hero.viewer-matchup');
      (mine.length ? mine : cards).forEach(function(c) { c.classList.add('rz-card-flash'); });
    }
  }

  function _renderNflBoard() {
    if (_filters.nfl === 'all') return '';
    var g = _nflGameInfo(_filters.nfl);
    if (!g || (!g.away && !g.home)) return '';
    if (window._rzRenderGameBoard) {
      // The shared app.js renderer owns the board markup on the real page, so
      // the button must attach here too. Without this the button only existed
      // in the scorezone.js fallback below, which never runs when app.js loaded.
      // First render of this game selection is a mount: the board may
      // backload-animate its latest play once (app.js gates that on a
      // missing drive-signature baseline, so later bulk renders of the
      // same selection stay static even though fbBackload stays true
      // until the selection changes).
      var fbMount = _fbMountGid !== _filters.nfl;
      if (fbMount) _fbMountGid = _filters.nfl;
      // The Box score button rides inside the board at the right end of
      // the LIVE DRIVE block (passed through as fbBoxScore; the shared
      // renderer wraps it in .rz-fb-drive-wrap), not on its own
      // full-width row under the board. When the board renders no field
      // board (pregame / no spot), there is no drive wrap and the button
      // keeps its old sibling spot after the board.
      var boardHtml = window._rzRenderGameBoard(g, { id: 'rz-nfl-board', fbBackload: fbMount, fieldBoard: true, fbLive: _animationMode === 'live' || (!!_fbTdBulkGame && _fbTdBulkGame === String(_filters.nfl)), pbpPlays: (_state.pbp_by_game || {})[_filters.nfl] || [], fbMeta: _fbPinMeta, fbBoxScore: _boxScoreButtonHtml() });
      return boardHtml + _dirBoardFootHtml(g)
        + (boardHtml.indexOf('rz-fb-drive-wrap') >= 0 ? '' : _boxScoreButtonHtml())
        + _stickyBarHtml(g);
    }
    var norm = _normGameStatus(g);
    var live = norm === 'live';
    // Pregame (and delayed / unknown) has no score yet -- show kickoff instead
    // of "–" placeholders that read as broken before the game starts.
    var isPre = norm === 'pregame' || norm === 'delayed' || norm === 'unknown';
    var showScore = !isPre;
    var away = g.away || '--', home = g.home || '--';
    var aPts = (g.away_pts === '' || g.away_pts == null) ? '0' : g.away_pts;
    var hPts = (g.home_pts === '' || g.home_pts == null) ? '0' : g.home_pts;
    var poss = String(g.possession || '').toUpperCase();
    // Possession is a *current* marker -- only meaningful for a live game (§2).
    var awayPoss = live && poss && poss === String(away).toUpperCase();
    var homePoss = live && poss && poss === String(home).toUpperCase();
    // Field board (this page only): when it renders, its flag owns the yard
    // line, so the centre line keeps down & distance only.
    var fbHtml = live ? _nflFieldBoardHtml(g, (_state.pbp_by_game || {})[_filters.nfl] || []) : '';
    var sit = fbHtml ? (_downDist({ down: g.down, distance: g.distance }) || '') : _nflBoardSitLine(g, norm);
    var stateCls = ' is-' + norm;
    var logo = function(abv) {
      if (window.brTeamBadge) return window.brTeamBadge(abv, 'xs');
      var src = _teamLogoSrc(abv);
      if (!src) return '<span class="rz-nfl-badge rz-nfl-badge-txt">' + abv + '</span>';
      return '<img class="rz-nfl-badge" src="' + src + '" alt="" data-team="' + abv + '"'
        + ' onerror="var t=this.getAttribute(\'data-team\');if(t&&!this._espnFallback){this._espnFallback=1;this.src=(window.brTeamLogoEspn?window.brTeamLogoEspn(t):\'\');}else{this.style.display=\'none\';}">';
    };
    var team = function(abv, pts, hasBall, align) {
      // Possession dot overlays the badge corner (see app.js shared renderer);
      // never a flow item that can drift into the middle column.
      var ballHtml = hasBall
        ? '<span class="rz-nfl-poss" title="Possession" aria-label="Has possession"></span>' : '';
      var scoreHtml = showScore ? '<span class="rz-nfl-score' + (hasBall && _fbAnimType === 'td' ? ' rz-fb-score-pop' : '') + '">' + pts + '</span>' : '';
      // Score sits toward the center; the home block reverses so its logo stays
      // outermost (CSS row-reverse), keeping both scores flanking the middle.
      return '<div class="rz-nfl-team rz-nfl-' + align + (hasBall ? ' has-ball' : '') + '">'
        + '<span class="rz-nfl-logo-wrap">' + logo(abv) + ballHtml + '</span>'
        + scoreHtml
        + '</div>';
    };
    var mid;
    if (live) {
      var clock = [_fmtQuarter(g.game_quarter || ''), g.game_clock || '']
        .filter(Boolean).join(' · ') || 'LIVE';
      mid = '<div class="rz-nfl-mid">'
        + '<span class="rz-nfl-live-pill"><span class="rz-nfl-live-dot" aria-hidden="true"></span>' + clock + '</span>'
        + (sit ? '<span class="rz-nfl-sit">' + sit + '</span>' : '')
        + '</div>';
    } else if (isPre) {
      var day = '', tm = '';
      var ep = parseFloat(g.game_time_epoch || 0);
      if (norm === 'delayed') {
        tm = g.game_status || 'Delayed';
      } else if (ep) {
        var d = new Date(ep * 1000);
        if (!isNaN(d.getTime())) {
          day = d.toLocaleDateString([], { weekday: 'short' });
          tm = d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
        }
      }
      if (!tm) tm = g.game_status || 'Upcoming';
      mid = '<div class="rz-nfl-mid">'
        + (day ? '<span class="rz-nfl-kick-day">' + day + '</span>' : '')
        + '<span class="rz-nfl-kick-time">' + tm + '</span>'
        + '</div>';
    } else {  // final / halftime
      mid = '<div class="rz-nfl-mid"><span class="rz-nfl-state">' + _nflBoardClockLine(g, norm) + '</span></div>';
    }
    return '<div class="rz-nfl-board' + stateCls + (live ? ' is-live' : '') + '" id="rz-nfl-board">'
      + team(away, aPts, awayPoss, 'away')
      + mid
      + team(home, hPts, homePoss, 'home')
      + fbHtml
      + _dirBoardFootHtml(g)
      + _boxScoreButtonHtml()
      + '</div>' + _stickyBarHtml(g);
  }

  // Compact centered status for an NFL game pill. Pregame pills can ask
  // for the kickoff day as well as the time ("SUN · 1:00 PM"); the default
  // form stays time-only so existing aria labels keep their exact wording.
  function _gamePillStatus(g, norm, includeDay) {
    if (norm === 'final') return 'FINAL';
    if (norm === 'halftime') return 'HALF';
    if (norm === 'delayed') return 'DELAYED';
    if (norm === 'live') {
      var mid = [_fmtQuarter(g.game_quarter || ''), g.game_clock || ''].filter(Boolean).join(' ');
      return mid || 'LIVE';
    }
    var ep = parseFloat((g && g.game_time_epoch) || 0);
    if (ep) {
      var d = new Date(ep * 1000);
      if (!isNaN(d.getTime())) {
        var time = d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
        if (includeDay) {
          var day = d.toLocaleDateString([], { weekday: 'short' }).toUpperCase();
          return day + ' · ' + time;
        }
        return time;
      }
    }
    return (g && g.game_status) || 'PRE';
  }

  function _gamePillLogo(abv) {
    if (window.brTeamBadge) return window.brTeamBadge(abv, 'xs');
    var src = _teamLogoSrc(abv);
    if (!src) return '<span class="rz-gp-logo rz-gp-logo-txt">' + abv + '</span>';
    return '<img class="rz-gp-logo" src="' + src + '" alt="" data-team="' + abv + '"'
      + ' onerror="var t=this.getAttribute(\'data-team\');if(t&&!this._espnFallback){this._espnFallback=1;this.src=(window.brTeamLogoEspn?window.brTeamLogoEspn(t):\'\');}else{this.style.display=\'none\';}">';
  }

  // Badge chip already carries the abbreviation, so no separate abv text:
  // chip + score only (the board does the same; name appears exactly once).
  // In the versus line the away score follows its chip, while the home
  // score precedes its chip: chip-score-@-score-chip.
  function _gamePillTeamRow(abv, pts, side, showScore) {
    var logo = _gamePillLogo(abv);
    var score = showScore ? '<span class="rz-gp-score">' + (pts === '' ? '' : pts) + '</span>' : '';
    return '<span class="rz-gp-team ' + side + '">'
      + (side === 'home' ? score + logo : logo + score)
      + '</span>';
  }

  // ESPN-style horizontal NFL game selector (§4). One pill per NFL game plus an
  // "All" pill, all bound to the single canonical filter (`_filters.nfl`) so it
  // stays in lock-step with the Filter panel's Matchup control -- no second
  // game-selection state. Hidden entirely when there are no NFL games (§20).
  function _renderGameStrip() {
    var opts = _nflMatchupOptions();
    if (!opts.length) return '';
    var selectedAll = _filters.nfl === 'all';
    var pills = '<button type="button" class="rz-game-pill rz-game-pill-all'
      + (selectedAll ? ' is-selected' : '') + '" data-nfl-gid="all"'
      + ' aria-pressed="' + (selectedAll ? 'true' : 'false') + '"'
      + ' aria-label="Show all NFL games">'
      + '<span class="rz-gp-all">ALL</span></button>';
    pills += opts.map(function(o) {
      var g = _nflGameInfo(o.id) || o;
      var norm = _normGameStatus(g);
      var selected = _filters.nfl === o.id;
      var aPts = (g.away_pts === '' || g.away_pts == null) ? '' : g.away_pts;
      var hPts = (g.home_pts === '' || g.home_pts == null) ? '' : g.home_pts;
      var ariaStatus = _gamePillStatus(g, norm);
      var status = _gamePillStatus(g, norm, true);
      var showScore = norm !== 'pregame' && norm !== 'unknown';
      var aria = o.away + (showScore ? ' ' + aPts : '') + ' at ' + o.home + (showScore ? ' ' + hPts : '') + ', ' + ariaStatus;
      var dynCls = '';
      if (showScore) {
        var marg = Math.abs((parseFloat(aPts) || 0) - (parseFloat(hPts) || 0));
        if (norm === 'live' && /4|fourth/i.test(String(g.game_quarter || '')) && marg <= 8) dynCls = ' is-nailbiter';
        if (norm === 'final' && marg >= 17) dynCls = ' is-blowout-final';
      }
      return '<button type="button" class="rz-game-pill is-' + norm + dynCls
        + (selected ? ' is-selected' : '') + '" data-nfl-gid="' + o.id + '"'
        + ' aria-pressed="' + (selected ? 'true' : 'false') + '"'
        + ' aria-label="' + _esc(aria) + '">'
        + '<span class="rz-gp-status">' + status + '</span>'
        + '<span class="rz-gp-versus">'
        + _gamePillTeamRow(o.away, aPts, 'away', showScore)
        + '<span class="rz-gp-at" aria-hidden="true">@</span>'
        + _gamePillTeamRow(o.home, hPts, 'home', showScore)
        + '</span>'
        + (_dir.on ? (function() { var dm = _dirMeta()[o.id]; return dm && dm.tag ? '<span class="rz-gp-dirtag">' + _esc(dm.tag) + '</span>' : ''; })() : '')
        + '</button>';
    }).join('');
    return '<div class="rz-game-strip">'
      + '<div class="rz-game-scroller">'
      +   '<button type="button" class="rz-game-arrow left rz-arrow-off" data-game-arrow="-1" aria-label="Scroll to earlier games" hidden>&#8249;</button>'
      +   '<div class="rz-game-strip-scroll" role="group" aria-label="NFL games">'
      +   pills + '</div>'
      +   '<button type="button" class="rz-game-arrow right rz-arrow-off" data-game-arrow="1" aria-label="Scroll to more games" hidden>&#8250;</button>'
      + '</div></div>';
  }

  // The one filter-count definition: rostered / pos / stat set away from
  // 'all'. The game filter (nfl) is visible on the board, and My Team /
  // Big Plays show their own active state beside Settings, so none of
  // those count here. Both the popover's Filter toggle and the closed
  // Settings button's badge read this helper, so they can never disagree.
  function _activeFilterCount() {
    return ['rostered','pos','stat'].filter(function(k) { return _filters[k] !== 'all'; }).length;
  }

  function _renderFilterChips() {
    var activeCount = _activeFilterCount();
    var chips = '';
    if (_heroMid) chips += '<span class="rz-active-chip rz-hero-chip" data-clear-hero="1">&#9654; ' + _heroLabel() + ' ×</span>';
    // No My Team / Big Plays chips: both are toggle buttons in this same
    // bar, so a selected state already shows on the button itself. A
    // duplicate clear-pill below would be redundant.
    if (_filters.rostered === 'rostered') chips += '<span class="rz-active-chip" data-clear="rostered">Rostered ×</span>';
    if (_filters.pos  !== 'all') chips += '<span class="rz-active-chip" data-clear="pos">'  + _filters.pos  + ' ×</span>';
    if (_filters.stat !== 'all') {
      var sl = _STAT_LIST.find(function(x) { return x[0] === _filters.stat; });
      chips += '<span class="rz-active-chip" data-clear="stat">' + (sl ? sl[1] : _filters.stat) + ' ×</span>';
    }
    var panel = '';
    if (_filterOpen) {
      var fpRow = function(label, key, opts) {
        var btns = opts.map(function(o) {
          var val = Array.isArray(o) ? o[0] : o, lbl = Array.isArray(o) ? o[1] : o;
          return '<button class="otc-day-filter rz-fp-opt' + (_filters[key] === val ? ' active' : '') + '" data-fk="' + key + '" data-fv="' + val + '">' + lbl + '</button>';
        }).join('');
        return '<div class="rz-fp-row"><span class="rz-fp-label">' + label + '</span><div class="otc-day-filters rz-fp-opts">' + btns + '</div></div>';
      }
      var rOpts = [['all', 'All'], ['rostered', 'Rostered']];
      var pOpts = [['all','All']].concat(_POS_LIST.map(function(p) { return [p, p]; }));
      var sOpts = [['all','All']].concat(_STAT_LIST);
      panel = '<div class="rz-filter-panel">'
        + fpRow('Players', 'rostered', rOpts)
        + fpRow('Pos',  'pos',  pOpts)
        + fpRow('Type', 'stat', sOpts)
        + '</div>';
    }
    // My Team / Big Plays are NOT here anymore: they live in the control
    // row beside Settings (_quickToggleBtnsHtml) for one-tap toggling.
    // Compact header: no Alerts history button in the filter row (Kaedon
    // removed it with the old chip row); the history panel markup still
    // exists for any other opener.
    return '<div class="rz-chip-bar">'
      + '<button class="rz-filter-toggle' + (_filterOpen ? ' open' : '') + '" id="rz-filter-btn">'
      + (activeCount ? '⊞ Filter (' + activeCount + ')' : '⊞ Filter') + '</button>'
      + '<span class="br-chip-pop" style="display:contents">' + chips + '</span>'
      + '</div>'
      + panel;
  }

  // ── Render helpers ────────────────────────────────────────────────────────────
  function _posHtml(pos) {
    var safe = (pos || '').replace(/[^A-Z_]/g, '');
    return '<span class="rz-pos-badge rz-pos-' + safe + '">' + (pos || '?') + '</span>';
  }
  function _injuryDot(pid) {
    var inj = ((_state.player_info || {})[pid] || {}).injury_status || '';
    if (!inj) return '';
    var cls = inj === 'O' || inj === 'IR' ? 'out' : inj === 'D' ? 'doubtful' : 'questionable';
    return '<span class="rz-inj-dot ' + cls + '" title="' + inj + '"></span>';
  }

  function _playerRowHtml(pid, pts, isBench) {
    var gs = _gameStatus(pid), line = _gameLine(pid), isLive = gs.type === 'live';
    var dot = isLive ? '<span class="rz-live-dot-sm"></span>' : '';
    var meta = '<span class="rz-meta-game ' + gs.type + '">' + (line || gs.label || '') + '</span>';
    var stats = _rowStatLine(pid);
    return (
      '<div class="rz-player-row' + (isBench ? ' bench-row' : '') + '" data-pid="' + pid + '">'
      + _posHtml(_pos(pid))
      + '<div class="rz-player-info"><div class="rz-player-name">' + _name(pid) + _injuryDot(pid) + '</div>'
      + (stats ? '<div class="rz-player-stats">' + stats + '</div>' : '')
      + '<div class="rz-player-meta">' + dot + meta + '</div></div>'
      + '<div class="rz-player-pts' + (isLive ? ' live-pts' : '') + '" data-pid="' + pid + '">'
      + (pts != null ? _fmt(pts) : '–') + '</div></div>'
    );
  }
  function _rosterCard(matchup) {
    if (!matchup) return '<div class="rz-feed-empty">No lineup data.</div>';
    var starters = matchup.starters || [];
    var bench = matchup.bench_slots || matchup.bench || (matchup.players || []).filter(function(pid) { return pid !== '0' && !starters.includes(pid); });
    var rows = starters.map(function(pid) {
      if (pid === '0') return '<div class="rz-player-row"><span class="rz-pos-badge rz-pos-" style="opacity:.25"></span><div class="rz-player-info"><div class="rz-player-name" style="color:var(--rz-muted)">Empty slot</div></div><div class="rz-player-pts">–</div></div>';
      return _playerRowHtml(pid, _playerPts(pid, matchup), false);
    }).join('');
    var benchRows = bench.map(function(pid) {
      if (pid === '0') return '<div class="rz-player-row bench-row"><span class="rz-pos-badge rz-pos-" style="opacity:.25"></span><div class="rz-player-info"><div class="rz-player-name" style="color:var(--rz-muted)">Empty bench slot</div></div><div class="rz-player-pts">–</div></div>';
      return _playerRowHtml(pid, _playerPts(pid, matchup), true);
    }).join('');
    return '<div class="rz-roster-card">' + rows
      + (bench.length ? '<details class="rz-mt-bench"><summary class="rz-mt-bench-sum">Bench (' + bench.length + ')</summary>' + benchRows + '</details>' : '') + '</div>';
  }

  function _myMatchups() {
    return (_state.matchups || []).filter(function(m) { return _isMyRid(m.roster_id); });
  }
  function _oppOf(myM) {
    var mid = String(myM.matchup_id);
    return (_state.matchups || []).find(function(m) { return String(m.matchup_id) === mid && !_isMyRid(m.roster_id); });
  }

  // Previously auto-focused the viewer's own matchup in This League. That
  // filtered Plays down to one game by default; we now land on the full feed
  // and only filter when the viewer taps a hero card.
  function _defaultHeroMid() {
    return null;
  }

  // No-op kept so call sites stay stable. Hero focus is opt-in via tap.
  function _applyDefaultHero() {
    return;
  }

  // Starters whose NFL game is not yet complete (live OR upcoming). Byes and
  // empty slots don't count. Uses the authoritative game-level state, not the
  // player's raw game_code, so a stale "final" record can't drop the count.
  function _playersLeft(matchup) {
    if (!matchup) return 0;
    var c = _sideCounts(matchup);
    return c.live + c.upcoming;
  }
  // Starters whose NFL game has not started yet ("to play"). Live players are
  // deliberately excluded (§14). Byes/empty never count.
  function _playersToPlay(matchup) {
    if (!matchup) return 0;
    return _sideCounts(matchup).upcoming;
  }

  

  

  // Wrap the matchup cards in a horizontal scroller with prev/next arrows so
  // the strip is navigable on desktop (mouse, no h-scroll gesture) as well as
  // touch. Arrows/fades are toggled by _updateHeroArrows based on overflow.
  function _heroCardsWrap(deltaHtml, cardsHtml) {
    return '<div class="rz-hero-cards">' + deltaHtml
      + '<div class="rz-hero-scroller">'
      +   '<button type="button" class="rz-hero-arrow left rz-arrow-off" data-hero-arrow="-1" aria-label="Scroll to earlier matchups" hidden>&#8249;</button>'
      +   '<div class="rz-hero-cards-row">' + cardsHtml + '</div>'
      +   '<button type="button" class="rz-hero-arrow right rz-arrow-off" data-hero-arrow="1" aria-label="Scroll to more matchups" hidden>&#8250;</button>'
      + '</div>'
      + '</div>';
  }

  // Placeholder matchup cards shown while a scope switch (e.g. "My Leagues")
  // fetches its data, which can take a while when it spans many leagues.
  function _renderSkeletonHero() {
    var one =
      '<div class="rz-mc-hero rz-mc-skel" aria-hidden="true">'
      + '<div class="rz-skel-line rz-skel-league"></div>'
      + '<div class="rz-mch-matchup">'
      +   '<div class="rz-mch-side"><div class="rz-skel-line rz-skel-name"></div><div class="rz-skel-num"></div></div>'
      +   '<div class="rz-mch-vs"><div class="rz-skel-badge"></div></div>'
      +   '<div class="rz-mch-side right"><div class="rz-skel-line rz-skel-name"></div><div class="rz-skel-num"></div></div>'
      + '</div>'
      + '</div>';
    var cards = '';
    for (var i = 0; i < 4; i++) cards += one;
    return '<div class="rz-hero-cards"><div class="rz-hero-scroller"><div class="rz-hero-cards-row">'
      + cards + '</div></div></div>';
  }

  // One placeholder My Leagues card, labeled with the league name, shown while
  // that league's data is still streaming in.
  function _mlPlaceholderCard(name) {
    return '<div class="rz-mc-hero rz-mc-skel rz-mc-loading" aria-hidden="true">'
      + '<div class="rz-mch-league">' + (name || 'League') + '</div>'
      + '<div class="rz-mch-matchup">'
      +   '<div class="rz-mch-side"><div class="rz-skel-line rz-skel-name"></div><div class="rz-skel-num"></div></div>'
      +   '<div class="rz-mch-vs"><div class="rz-skel-badge"></div></div>'
      +   '<div class="rz-mch-side right"><div class="rz-skel-line rz-skel-name"></div><div class="rz-skel-num"></div></div>'
      + '</div>'
      + '</div>';
  }

  function _mlFailedCard(name) {
    return '<div class="rz-mc-hero rz-mc-failed" title="Could not load this league">'
      + '<div class="rz-mch-league">' + (name || 'League') + '</div>'
      + '<div class="rz-mch-matchup">'
      +   '<div class="rz-mch-side"><div class="rz-mch-owner">Unavailable</div><div class="rz-mch-score">--</div></div>'
      +   '<div class="rz-mch-vs"><span class="rz-mch-pre">ERR</span></div>'
      +   '<div class="rz-mch-side right"><div class="rz-mch-owner">--</div><div class="rz-mch-score">--</div></div>'
      + '</div>'
      + '</div>';
  }

  function _renderHeroCards() {
    // Score delta badge ("+N this update"): reflects the change from the most
    // recent poll. _detectChanges recomputes (and resets) _scoreDelta every
    // poll, so the badge updates each cycle and clears when nothing changed --
    // we only read it here (don't consume) so it survives per-second partial
    // re-renders between polls.
    var _dMe = _scoreDelta.me, _dOpp = _scoreDelta.opp;
    var _deltaHtml = '';
    if (_dMe > 0.05 || _dOpp > 0.05) {
      var _gain = _dMe - _dOpp;
      var _gainStr = (_gain >= 0 ? '+' : '') + _gain.toFixed(1);
      _deltaHtml = '<div class="rz-delta-strip"><span class="rz-delta ' + (_gain >= 0 ? 'pos' : 'neg') + '">' + _gainStr + ' this update</span></div>';
    }
    // Compact header: matchups render as two-row score strips in the
    // same carousel wrap (tap a strip to select it; tap the selected
    // strip again to clear). The full-card rendering below is only a
    // fall-through fallback for states the strip cannot render yet
    // (e.g. My Leagues while leagues are still streaming/pending).
    var stripStatus = function(ms) {
      return ms.state === 'final' ? 'Final' : ms.state === 'live' ? 'Live'
        : ms.state === 'leg' ? 'Leg'
        : ms.state === 'toplay' ? 'To play' : '–';
    };
    var stripItem = function(id, nameA, ptsA, ridA, nameB, ptsB, ridB, ms, selected, leagueName, isViewer) {
      var aLead = ptsA >= ptsB;
      // Two compact rows (one per team: name flexes, score right) so
      // team names stay fully readable at phone widths; the one-line
      // form ellipsized names to a character or two.
      // Live status (Kaedon 2026-12-28, mock Option B): NO pill and
      // no "Live" text on the card. A live matchup gets one 8px dot
      // in a fixed-width gutter immediately left of the score column,
      // vertically centered between the two rows, so it reads as the
      // whole matchup's status, not team A's. The gutter renders on
      // every card (empty unless live) so the score columns align
      // identically across the strip. The dot is the site's shared
      // live dot (.rz-live-dot-sm, br-live-pulse) and is decorative;
      // the aria-label (_matchupAria) still announces live status.
      // Final / Leg / To play keep their inline pill at the end of
      // team A's score row, wording unchanged; unknown gets no pill.
      var pillCls = ms.state === 'final' ? ' is-final'
        : ms.state === 'leg' ? ' is-toplay'
        : ms.state === 'toplay' ? ' is-toplay' : '';
      var pill = pillCls
        ? '<span class="rz-mcs-pill' + pillCls + '"><span class="rz-mcs-pill-dot"></span>' + stripStatus(ms) + '</span>'
        : '';
      var liveDot = ms.state === 'live'
        ? '<span class="rz-live-dot-sm" aria-hidden="true"></span>' : '';
      return '<div class="rz-mc-strip' + (selected ? ' selected' : '') + (ms.state === 'live' ? ' is-live' : '') + (isViewer ? ' viewer-matchup' : '') + '" data-heromid="' + id + '"'
        + ' role="button" tabindex="0" aria-pressed="' + (selected ? 'true' : 'false') + '"'
        + ' aria-label="' + _esc(_matchupAria(nameA, ptsA, nameB, ptsB, ms)) + '">'
        + '<div class="rz-mcs-main">'
        + '<div class="rz-mcs-row">'
        + (leagueName ? '<span class="rz-mcs-league">' + _esc(leagueName) + '</span>' : '')
        + '<span class="rz-mcs-name">' + _esc(nameA) + '</span>'
        + '</div>'
        + '<div class="rz-mcs-row">'
        + '<span class="rz-mcs-name">' + _esc(nameB) + '</span>'
        + '</div>'
        + '</div>'
        + '<span class="rz-mcs-gutter">' + liveDot + '</span>'
        + '<div class="rz-mcs-scores">'
        + '<div class="rz-mcs-row">'
        + '<span class="rz-mcs-score' + (aLead ? ' lead' : '') + '" data-score-rid="' + ridA + '">' + _fmt(ptsA) + '</span>'
        + pill
        + '</div>'
        + '<div class="rz-mcs-row">'
        + '<span class="rz-mcs-score' + (!aLead ? ' lead' : '') + '" data-score-rid="' + ridB + '">' + _fmt(ptsB) + '</span>'
        + '</div>'
        + '</div>'
        + '</div>';
    };
    if (_scope === 'user') {
      var sMine = _myMatchups();
      var sPending = (_mlLoaded || _mlFailed) && _mlNames.length && sMine.length < _mlNames.length;
      if (sMine.length && !sPending) {
        var sCards = sMine.map(function(m) {
          var opp = _oppOf(m);
          var myPts = parseFloat(m.points || 0), oppPts = parseFloat(opp ? opp.points || 0 : 0);
          var ms = _matchupState(m, opp);
          var oppName = opp ? (_ownerName(opp.roster_id) || 'Opp') : 'Opp';
          return stripItem(String(m.roster_id), 'Me', myPts, String(m.roster_id),
            oppName, oppPts, opp ? String(opp.roster_id) : '', ms,
            _heroMid === String(m.roster_id), m.league_name || '', true);
        }).join('');
        return _heroCardsWrap(_deltaHtml, sCards);
      }
    } else {
      var sGroups = {};
      (_state.matchups || []).forEach(function(m) {
        var mid = String(m.matchup_id);
        (sGroups[mid] = sGroups[mid] || []).push(m);
      });
      var sMyMid = null;
      var sMine2 = _myMatchups();
      if (sMine2[0]) sMyMid = String(sMine2[0].matchup_id);
      var sMids = Object.keys(sGroups).sort(function(a, b) {
        if (a === sMyMid) return -1;
        if (b === sMyMid) return 1;
        return parseInt(a) - parseInt(b);
      });
      var sCards2 = sMids.map(function(mid) {
        var pair = sGroups[mid], a = pair[0], b = pair[1];
        if (!b) return '';
        var ms = _matchupState(a, b);
        return stripItem(mid, _ownerName(a.roster_id) || 'Team', parseFloat(a.points || 0), String(a.roster_id),
          _ownerName(b.roster_id) || 'Team', parseFloat(b.points || 0), String(b.roster_id), ms,
          _heroMid === mid, '', mid === sMyMid);
      }).filter(Boolean).join('');
      if (sCards2) return _heroCardsWrap(_deltaHtml, sCards2);
    }
    if (_scope === 'user') {
      var mine = _myMatchups();
      // While streaming, show a named placeholder for every league whose card
      // hasn't arrived yet (loaded-but-teamless leagues are in _mlLoaded and get
      // no placeholder). Rendered after the real cards.
      var pending = '';
      if (_mlLoaded || _mlFailed) {
        var showingCache = _streaming && _scopeCache.user && (_scopeCache.user.matchups || []).length
          && _state === _scopeCache.user;
        for (var _pi = 0; _pi < _mlNames.length; _pi++) {
          if (_mlFailed && _mlFailed.has(_pi)) pending += _mlFailedCard(_mlNames[_pi]);
          else if (!showingCache && _mlLoaded && !_mlLoaded.has(_pi)) pending += _mlPlaceholderCard(_mlNames[_pi]);
        }
      }
      if (!mine.length && !pending) {
        return '<div class="rz-no-matchup">No leagues found for your account.<br><a href="?demo=1" class="rz-demo-link">View Demo</a></div>';
      }
      var cards = mine.map(function(m) {
        var opp = _oppOf(m);
        var myPts = parseFloat(m.points || 0), oppPts = parseFloat(opp ? opp.points || 0 : 0);
        var win = myPts >= oppPts;
        var ms = _matchupState(m, opp);
        var rid = String(m.roster_id);
        var selected = _heroMid === rid;
        var oppName = opp ? (_ownerName(opp.roster_id) || 'Opp') : 'Opp';
        return '<div class="rz-mc-hero' + (selected ? ' selected' : '') + (ms.state === 'live' ? ' is-live' : '') + '" data-heromid="' + rid + '"'
          + ' role="button" tabindex="0" aria-pressed="' + (selected ? 'true' : 'false') + '"'
          + ' aria-label="' + _esc(_matchupAria('You', myPts, oppName, oppPts, ms)) + '">'
          + '<div class="rz-mch-league">' + (m.league_name || 'League') + '</div>'
          + '<div class="rz-mch-matchup">'
          +   '<div class="rz-mch-side rz-mc-team-left">'
          +     '<div class="rz-mch-owner viewer">Me</div>'
          +     '<div class="rz-mch-score' + (win ? ' lead' : '') + '" data-score-rid="' + String(m.roster_id) + '">' + _fmt(myPts) + '</div>'
          +   '</div>'
          +   '<div class="rz-mch-vs rz-mc-center">' + _matchupCenterHtml(m, opp) + '</div>'
          +   '<div class="rz-mch-side right rz-mc-team-right">'
          +     '<div class="rz-mch-owner">' + oppName + '</div>'
          +     '<div class="rz-mch-score' + (!win ? ' lead' : '') + '" data-score-rid="' + (opp ? String(opp.roster_id) : '') + '">' + _fmt(oppPts) + '</div>'
          +   '</div>'
          + '</div>'
          + '</div>';
      }).join('');
      return _heroCardsWrap(_deltaHtml, cards + pending);
    }

    // This League mode: one card per matchup, viewer's first
    var groups = {};
    (_state.matchups || []).forEach(function(m) {
      var mid = String(m.matchup_id);
      (groups[mid] = groups[mid] || []).push(m);
    });
    if (!Object.keys(groups).length) {
      return '<div class="rz-no-matchup">No matchup data yet.<br><a href="?demo=1" class="rz-demo-link">View Demo</a></div>';
    }
    var myMid = null;
    var mine2 = _myMatchups();
    if (mine2[0]) myMid = String(mine2[0].matchup_id);
    var mids = Object.keys(groups).sort(function(a, b) {
      if (a === myMid) return -1;
      if (b === myMid) return 1;
      return parseInt(a) - parseInt(b);
    });
    var cards2 = mids.map(function(mid) {
      var pair = groups[mid], a = pair[0], b = pair[1];
      if (!b) return '';
      var ptsA = parseFloat(a.points || 0), ptsB = parseFloat(b.points || 0), aLead = ptsA >= ptsB;
      var ms = _matchupState(a, b);
      var selected = _heroMid === mid;
      var isViewer = mid === myMid;
      var nameA = _ownerName(a.roster_id) || 'Team';
      var nameB = _ownerName(b.roster_id) || 'Team';
      var vA = _isMyRid(a.roster_id), vB = _isMyRid(b.roster_id);
      return '<div class="rz-mc-hero' + (selected ? ' selected' : '') + (ms.state === 'live' ? ' is-live' : '') + (isViewer ? ' viewer-matchup' : '') + '" data-heromid="' + mid + '"'
        + ' role="button" tabindex="0" aria-pressed="' + (selected ? 'true' : 'false') + '"'
        + ' aria-label="' + _esc(_matchupAria(nameA, ptsA, nameB, ptsB, ms)) + '">'
        + '<div class="rz-mch-matchup">'
        +   '<div class="rz-mch-side rz-mc-team-left">'
        +     '<div class="rz-mch-owner' + (vA ? ' viewer' : '') + '">' + nameA + '</div>'
        +     '<div class="rz-mch-score' + (aLead ? ' lead' : '') + '" data-score-rid="' + String(a.roster_id) + '">' + _fmt(ptsA) + '</div>'
        +   '</div>'
        +   '<div class="rz-mch-vs rz-mc-center">' + _matchupCenterHtml(a, b) + '</div>'
        +   '<div class="rz-mch-side right rz-mc-team-right">'
        +     '<div class="rz-mch-owner' + (vB ? ' viewer' : '') + '">' + nameB + '</div>'
        +     '<div class="rz-mch-score' + (!aLead ? ' lead' : '') + '" data-score-rid="' + String(b.roster_id) + '">' + _fmt(ptsB) + '</div>'
        +   '</div>'
        + '</div>'
        + '</div>';
    }).filter(Boolean).join('');
    return _heroCardsWrap(_deltaHtml, cards2);
  }

  function _renderLeaguesSummary() {
    var mine = _myMatchups();
    if (!mine.length) return '<div class="rz-no-matchup">No leagues found for your account.</div>';
    var winning = 0;
    var cards = mine.map(function(m) {
      var opp = _oppOf(m);
      var myPts = parseFloat(m.points || 0), oppPts = parseFloat(opp ? opp.points || 0 : 0);
      var win = myPts >= oppPts;
      var diff = Math.abs(myPts - oppPts);
      var isClose = diff < 5;
      if (win) winning++;
      var oppName = opp ? (_ownerName(opp.roster_id) || 'Opponent') : 'Opponent';
      var myLeft = _playersLeft(m), oppLeft = _playersLeft(opp);
      return (
        '<div class="rz-lg-row' + (isClose ? ' rz-close-row' : '') + '">'
        + '<div class="rz-lg-name">' + (m.league_name || 'League') + '<span>vs ' + oppName + (myLeft > 0 ? ' · ' + myLeft + ' left' : '') + '</span></div>'
        + '<div class="rz-lg-score ' + (win ? 'win' : 'lose') + '">' + _fmt(myPts) + '</div>'
        + '<div class="rz-lg-sep">-</div>'
        + '<div class="rz-lg-score opp">' + _fmt(oppPts) + '</div>'
        + (isClose ? '<span class="rz-close-pip" title="Close game">!</span>' : '')
        + '<span class="rz-lg-pill ' + (win ? 'win' : 'lose') + '">' + (win ? 'W' : 'L') + '</span>'
        + '</div>'
      );
    }).join('');
    return (
      '<div class="rz-hero">'
      + '<div class="rz-hero-label">My Leagues  •  Week ' + (_state.week || '') + '  •  ' + winning + '-' + (mine.length - winning) + '</div>'
      + '<div class="rz-lg-list">' + cards + '</div>'
      + '</div>'
    );
  }

  function _mtRowHtml(pid, matchup) {
    if (pid === '0') {
      return '<div class="rz-mt-row is-empty"><span class="rz-pos-badge" style="opacity:.25">--</span>'
        + '<span class="rz-mt-name" style="color:var(--rz-muted)">Empty</span>'
        + '<span class="rz-mt-pts">–</span></div>';
    }
    var gs = _gameStatus(pid);
    var pts = _playerPts(pid, matchup);
    var live = gs.type === 'live';
    var status = live ? '<span class="rz-mt-live">LIVE</span>'
               : gs.type === 'final' ? '<span class="rz-mt-final">FINAL</span>'
               : '<span class="rz-mt-pre">' + (gs.label || '') + '</span>';
    // Last name only keeps the compact list scannable across many leagues.
    var full = _name(pid) || pid;
    var short = _shortName(full);
    return (
      '<div class="rz-mt-row' + (live ? ' is-live' : '') + '" data-pid="' + pid + '">'
      + _posHtml(_pos(pid))
      + '<span class="rz-mt-name" title="' + full + '">' + short + _injuryDot(pid) + '</span>'
      + status
      + '<span class="rz-mt-pts' + (live ? ' live-pts' : '') + '">' + (pts != null ? _fmt(pts) : '–') + '</span>'
      + '</div>'
    );
  }

  function _renderMyTeams() {
    var mine = _myMatchups();
    if (!mine.length) return '<div class="rz-feed-empty">No teams found.</div>';
    return '<div class="rz-mt-list">' + mine.map(function(m) {
      var opp = _oppOf(m);
      var myPts = parseFloat(m.points || 0);
      var oppPts = opp ? parseFloat(opp.points || 0) : 0;
      var starters = m.starters || [];
      var anyLive = starters.some(function(pid) { return pid !== '0' && _gameStatus(pid).type === 'live'; });
      var openAttr = anyLive ? ' open' : '';
      var score = _fmt(myPts) + ' – ' + _fmt(oppPts);
      var liveBadge = anyLive ? '<span class="rz-mt-sum-live">LIVE</span>' : '';
      var rows = starters.map(function(pid) { return _mtRowHtml(pid, m); }).join('');
      var bench = m.bench_slots || m.bench || (m.players || []).filter(function(pid) { return pid !== '0' && starters.indexOf(pid) < 0; });
      var benchHtml = '';
      if (bench.length) {
        benchHtml = '<details class="rz-mt-bench"><summary class="rz-mt-bench-sum">Bench (' + bench.length + ')</summary>'
          + bench.map(function(pid) { return pid === '0'
            ? '<div class="rz-mt-row"><span class="rz-pos-badge rz-pos-"></span><span class="rz-mt-name">Empty slot</span><span class="rz-mt-pts">–</span></div>'
            : _mtRowHtml(pid, m); }).join('')
          + '</details>';
      }
      return (
        '<details class="rz-mt-league"' + openAttr + '>'
        + '<summary class="rz-mt-sum">'
        + '<span class="rz-mt-lg">' + (m.league_name || 'League') + '</span>'
        + '<span class="rz-mt-score">' + score + '</span>'
        + liveBadge
        + '</summary>'
        + '<div class="rz-mt-starters">' + rows + '</div>'
        + benchHtml
        + '</details>'
      );
    }).join('') + '</div>';
  }

  function _renderScoreboard() {
    var groups = {};
    (_state.matchups || []).forEach(function(m) {
      var mid = String(m.matchup_id);
      (groups[mid] = groups[mid] || []).push(m);
    });
    var html = '';
    Object.keys(groups).sort().forEach(function(mid) {
      var pair = groups[mid], a = pair[0], b = pair[1];
      if (!b) return;
      var ptsA = parseFloat(a.points || 0), ptsB = parseFloat(b.points || 0), aLead = ptsA >= ptsB;
      var projA = a.projected_pts != null ? parseFloat(a.projected_pts) : null;
      var projB = b.projected_pts != null ? parseFloat(b.projected_pts) : null;
      var ms = _matchupState(a, b);
      var isClose = ms.state === 'live' && Math.abs(ptsA - ptsB) < 5;
      var cls = ms.state === 'live' ? 'live' : ms.state === 'final' ? 'final' : (ms.state === 'toplay' || ms.state === 'leg') ? 'toplay' : 'pre';
      var statusLabel = ms.state === 'live' ? 'LIVE'
        : ms.state === 'toplay' ? 'TO PLAY ' + ms.toPlayA + ' | ' + ms.toPlayB
        : ms.state === 'leg' ? 'LEG · ROUND CONTINUES'
        : ms.state === 'final' ? 'FINAL' : '';
      var vA = _isMyRid(a.roster_id), vB = _isMyRid(b.roster_id);
      var lgHdr = a.league_name ? '<span class="rz-mc-league">' + a.league_name + '</span>' : '';
      var leftA = _playersLeft(a), leftB = _playersLeft(b);
      html += '<div class="rz-matchup-card' + (isClose ? ' rz-close-card' : '') + '">'
        + '<div class="rz-mc-header">' + lgHdr + (statusLabel ? '<span class="rz-mc-status ' + cls + '">' + statusLabel + '</span>' : '') + (isClose ? '<span class="rz-close-label">Close</span>' : '') + '</div>'
        + '<div class="rz-mc-row">'
        + '<div class="rz-mc-name' + (vA ? ' viewer' : '') + '">' + (_ownerName(a.roster_id) || 'Team') + (leftA > 0 ? '<span class="rz-mc-left"> ' + leftA + ' left</span>' : '') + '</div>'
        + '<div class="rz-mc-pts-col">'
        +   '<div class="rz-mc-score' + (aLead ? ' leader' : '') + '">' + _fmt(ptsA) + '</div>'
        +   (projA != null ? '<div class="rz-mc-proj">Proj ' + _fmt(projA) + '</div>' : '')
        + '</div>'
        + '<div class="rz-mc-sep">-</div>'
        + '<div class="rz-mc-pts-col">'
        +   '<div class="rz-mc-score' + (!aLead ? ' leader' : '') + '">' + _fmt(ptsB) + '</div>'
        +   (projB != null ? '<div class="rz-mc-proj">Proj ' + _fmt(projB) + '</div>' : '')
        + '</div>'
        + '<div class="rz-mc-name' + (vB ? ' viewer' : '') + '" style="text-align:right">' + (_ownerName(b.roster_id) || 'Team') + (leftB > 0 ? '<span class="rz-mc-left"> ' + leftB + ' left</span>' : '') + '</div>'
        + '</div></div>';
    });
    return html || '<div class="rz-feed-empty">No matchup data yet.</div>';
  }

  function _renderPosLeaders(pidMap, myStarters) {
    var positions = ['QB', 'RB', 'WR', 'TE'];
    var leaders = {};
    Object.keys(pidMap).forEach(function(pid) {
      var p = (_state.player_info || {})[pid] || {};
      var pos = p.pos || '';
      if (positions.indexOf(pos) === -1) return;
      var pts = pidMap[pid].pts;
      if (pts <= 0) return;
      if (!leaders[pos] || pts > leaders[pos].pts) leaders[pos] = { pid: pid, pts: pts, roster_id: pidMap[pid].roster_id };
    });
    var tiles = positions.map(function(pos) {
      var ldr = leaders[pos];
      if (!ldr) return '<div class="rz-pl-tile rz-pl-empty"><div class="rz-pl-pos">' + pos + '</div><div class="rz-pl-name">-</div><div class="rz-pl-pts">-</div></div>';
      var p = (_state.player_info || {})[ldr.pid] || {};
      var mine = myStarters.has(ldr.pid) || _isMyRid(ldr.roster_id);
      return (
        '<div class="rz-pl-tile' + (mine ? ' mine' : '') + '" data-pid="' + ldr.pid + '">'
        + '<div class="rz-pl-pos">' + pos + '</div>'
        + '<div class="rz-pl-name">' + (p.name || ldr.pid).split(' ').pop() + '</div>'
        + '<div class="rz-pl-pts">' + _fmt(ldr.pts) + '</div>'
        + '</div>'
      );
    }).join('');
    return '<div class="rz-pos-leaders">' + tiles + '</div>';
  }

  function _renderTopPerformers() {
    var myStarters = new Set();
    _myMatchups().forEach(function(m) { (m.starters || []).forEach(function(p) { myStarters.add(p); }); });
    var pidMap = {};
    (_state.matchups || []).forEach(function(m) {
      var seen = {};
      var pp = m.players_points || {};
      Object.keys(pp).forEach(function(pid) { seen[pid] = true; });
      (m.starters || []).forEach(function(pid) { if (pid && pid !== '0') seen[pid] = true; });
      Object.keys(seen).forEach(function(pid) {
        var pts = parseFloat(_playerPts(pid, m) || 0);
        if (!pidMap[pid] || pts > pidMap[pid].pts) pidMap[pid] = { pts: pts, roster_id: m.roster_id };
      });
    });
    // Filtered map (respects active team/pos/owner filters) -- used for both
    // the leaderboard list and the position leaders strip so they stay consistent.
    var filteredMap = {};
    Object.keys(pidMap).forEach(function(pid) {
      if (pidMap[pid].pts > 0 && _topMatches(pid, pidMap[pid].roster_id)) filteredMap[pid] = pidMap[pid];
    });
    var sorted = Object.keys(filteredMap)
      .sort(function(a, b) { return filteredMap[b].pts - filteredMap[a].pts; })
      .slice(0, 25);
    if (!sorted.length) return _renderPosLeaders(filteredMap, myStarters) + '<div class="rz-feed-empty">No players match these filters yet.</div>';
    return _renderPosLeaders(filteredMap, myStarters) + sorted.map(function(pid, i) {
      var d = pidMap[pid], rank = i + 1;
      var rc = rank === 1 ? 'gold' : rank === 2 ? 'silver' : rank === 3 ? 'bronze' : '';
      var mine = myStarters.has(pid) || _isMyRid(d.roster_id);
      var p = (_state.player_info || {})[pid] || {};
      var gs = _gameStatus(pid);
      var live = gs.type === 'live' ? ' • <span style="color:var(--dot-live)">LIVE</span>' : '';
      var ctx = _scope === 'user' ? _leagueOfRid(d.roster_id) : _ownerName(d.roster_id);
      return (
        '<div class="rz-top-row" data-pid="' + pid + '">'
        + '<div class="rz-top-rank ' + rc + '">#' + rank + '</div>'
        + _posHtml(p.pos || '?')
        + '<div class="rz-top-info"><strong>' + (p.name || pid) + '</strong><span>' + (p.team || '') + live + '</span></div>'
        + '<div class="rz-top-owner' + (mine ? ' mine' : '') + '">' + ctx + '</div>'
        + '<div class="rz-top-pts">' + _fmt(d.pts) + '</div>'
        + '</div>'
      );
    }).join('');
  }


  function _eid(ev) {
    return ev.playId || [ev.pid || '0', ev.kind || 'event', ev.desc || '', ev.playSortTs || ev.ts || 0].join(':');
  }

  function _secondaryContributors(ev) {
    var seen = new Set([String(ev.pid || '')]);
    return (ev.contributions || []).filter(function(c) {
      if (!c || c.isInvalid || !c.pid || seen.has(String(c.pid))) return false;
      seen.add(String(c.pid));
      // A secondary line earns its space only when the canonical contribution
      // has fantasy impact.  This avoids making routine plays verbose.
      return Math.abs(_n(c.pts)) > 0.0001;
    });
  }

  // ── Score as of the play ─────────────────────────────────────────────────
  // A play card shows the game score AS OF that play -- the score resulting
  // after the play, the standard play-by-play convention -- never the game's
  // current score repeated on every card. Sources, in order:
  //   1. The provider stamp on the play's own rows (score_home / score_away,
  //      carried through additively by the extractors; ESPN gamepackage
  //      plays send homeScore / awayScore per play).
  //   2. Derivation: walk the game's play rows in seq order, accumulating
  //      NFL scoring per team (TD 6, FG 3, PAT 1, successful 2PT 2) from the
  //      modeled stat lines. The walk is trusted ONLY when its final totals
  //      reconcile exactly with the game's known current score: a scoring
  //      play the stat model cannot see breaks the reconciliation, and
  //      that game's cards fall back to stamped-only rather than printing
  //      a wrong running score.
  //   3. Neither available: no score line on the card. Silent beats wrong.
  var _asOfCache = {}; // gid -> {sig, map|null}
  function _playNflPoints(rows) {
    var pts = {};
    var td = {}, fg = {}, xp = {}, conv = {}, saf = {};
    (rows || []).forEach(function(r) {
      if (!r) return;
      var st = r.play_state || 'VALID';
      if (st === 'NO_PLAY' || st === 'NULLIFIED' || st === 'OVERTURNED') return;
      var t = String(r.team || '').toUpperCase();
      if (!t) return;
      var line = r.stat_line || {};
      if (r.is_td || _n(line.pass_td) || _n(line.rush_td) || _n(line.rec_td) || _n(line.def_td)) td[t] = true;
      if (_n(line.fgm)) fg[t] = true;
      if (_n(line.xpm)) xp[t] = true;
      if (_n(line.pass_2pt) || _n(line.rush_2pt) || _n(line.rec_2pt)) conv[t] = true;
      // A safety's row carries the DEFENDING team's abbreviation, so the
      // 2 points land on the right side of the walk.
      if (_n(line.def_safety)) saf[t] = true;
    });
    [td, fg, xp, conv, saf].forEach(function(set, i) {
      var val = [6, 3, 1, 2, 2][i];
      Object.keys(set).forEach(function(t) { pts[t] = (pts[t] || 0) + val; });
    });
    return pts;
  }
  function _asOfScoreMap(gid) {
    if (!gid) return null;
    var info = _nflGameInfo(gid);
    if (!info || !info.away || !info.home) return null;
    var anchorA = parseFloat(info.away_pts);
    var anchorH = parseFloat(info.home_pts);
    if (!isFinite(anchorA) || !isFinite(anchorH)) return null;
    var rows = (_state.pbp_by_game || {})[gid] || [];
    var sig = rows.length + '|' + anchorA + '|' + anchorH;
    var cached = _asOfCache[gid];
    if (cached && cached.sig === sig) return cached.map;
    var byKey = {};
    var keys = [];
    rows.forEach(function(r, i) {
      if (!r) return;
      var key = _nflPlayKey(r, gid);
      if (!byKey[key]) {
        var s = parseFloat(r.seq);
        byKey[key] = { rows: [], seq: isFinite(s) ? s : i, idx: i };
        keys.push(key);
      }
      byKey[key].rows.push(r);
    });
    keys.sort(function(a, b) {
      return (byKey[a].seq - byKey[b].seq) || (byKey[a].idx - byKey[b].idx);
    });
    var runA = 0, runH = 0;
    var map = {};
    keys.forEach(function(key) {
      var pts = _playNflPoints(byKey[key].rows);
      runA += pts[info.away] || 0;
      runH += pts[info.home] || 0;
      map[key] = { away: runA, home: runH };
    });
    var result = (runA === anchorA && runH === anchorH) ? map : null;
    _asOfCache[gid] = { sig: sig, map: result };
    return result;
  }
  function _scoreStrForEvent(ev, pi) {
    if (!pi || !pi.away || !pi.home) return '';
    // A nullified play never scored: its stamp (if any) can reflect the
    // pre-review ruling, so nullified cards use derivation only.
    if (!ev.isNullified && ev.scoreAway != null && ev.scoreHome != null) {
      return pi.away + ' ' + ev.scoreAway + '–' + ev.scoreHome + ' ' + pi.home;
    }
    var map = _asOfScoreMap(ev.gameId);
    if (map && ev.playId && map[ev.playId]) {
      var s = map[ev.playId];
      return pi.away + ' ' + s.away + '–' + s.home + ' ' + pi.home;
    }
    return '';
  }

  // ── Play clips ──────────────────────────────────────────────────────────
  // A card whose play has a matched official X clip gets a quiet Watch
  // button; tapping lazy-loads the X embed inside the card. Only one embed
  // is open at a time (phone memory), and cards without a clip render
  // exactly as before: no button, no placeholder.
  function _clipEmbedHtml(ev) {
    // The X embed, kept ONLY as the error fallback for a native stream
    // that failed to load. It is never the first thing a panel shows:
    // the embed app boots slowly and paints the whole tweet, which is
    // exactly what Kaedon rejected (2026-11-01/02).
    var srcLink = ev.clipUrl ? '<div class="rz-clip-src"><a href="' + ev.clipUrl
      + '" target="_blank" rel="noopener">View on X</a></div>' : '';
    return '<div class="rz-clip-loading" data-clip-loading role="status">'
      + '<span class="rz-clip-spin" aria-hidden="true"></span>'
      + '<span data-clip-load-text>Loading clip…</span></div>'
      + '<iframe class="rz-clip-frame" src="https://platform.twitter.com/embed/Tweet.html?id='
      + encodeURIComponent(ev.clipTweetId) + '&dnt=true" scrolling="no" '
      + 'allowfullscreen title="Play clip"></iframe>'
      + srcLink;
  }

  function _clipFrameHtml(ev) {
    var srcLink = ev.clipUrl ? '<div class="rz-clip-src"><a href="' + ev.clipUrl
      + '" target="_blank" rel="noopener">View on X</a></div>' : '';
    if (ev.clipVideoUrl) {
      // Native player: the matcher stored the post's own MP4 + poster, so
      // the poster paints immediately and playback starts on tap, with no
      // X embed app to boot.
      return '<video class="rz-clip-video" controls playsinline preload="metadata" referrerpolicy="no-referrer"'
        + (ev.clipPosterUrl ? ' poster="' + ev.clipPosterUrl + '"' : '')
        + ' src="' + ev.clipVideoUrl + '"></video>' + srcLink;
    }
    // Matched but X is still processing the video file (yesterday the
    // media variants lagged the post by many minutes). Show a processing
    // state, never the tweet: the open panel upgrades itself to the
    // video in place when the file lands (_upgradeOpenClipPanel), and
    // the heavy embed app never boots at all.
    return '<div class="rz-clip-processing" role="status">'
      + '<span class="rz-clip-spin rz-clip-spin-light" aria-hidden="true"></span>'
      + '<div class="rz-clip-processing-title">Clip is processing</div>'
      + '<div class="rz-clip-processing-sub">The video lands a few minutes after the play and swaps in here on its own.</div>'
      + '</div>' + srcLink;
  }

  var _CLIP_STILL_LOADING_MS = 12000; // when the loading row turns to "Still loading"

  function _upgradeOpenClipPanel(panel, ev) {
    // Media can land a poll after the tweet match (the clip is stored
    // first, its video file filled in shortly after). An open panel is
    // preserved across feed syncs, so without this it would keep showing
    // the tweet until the user closes and reopens. When the fresh event
    // carries the native file and the panel does not, swap the panel to
    // the video in place. A panel that already fell back after a video
    // error is left alone (no swap loop); close/reopen retries it.
    if (!panel || !ev || !ev.clipVideoUrl) return;
    if (panel.getAttribute('data-clip-fell-back')) return;
    if (panel.querySelector('.rz-clip-video')) return;
    panel.innerHTML = _clipFrameHtml(ev);
    panel.removeAttribute('data-clip-video-wired');
    _wireClipPanel(panel);
    var vid = panel.querySelector('.rz-clip-video');
    if (vid && vid.play) {
      var pr = vid.play();
      if (pr && pr.catch) pr.catch(function() {});
    }
  }

  function _clipFallbackToEmbed(panel) {
    // The native stream failed: a stale cached page shell can still carry
    // the pre-fix content policy that blocks video.twimg.com, or the
    // network dropped the file. Swap this panel to the X embed so the
    // play still shows instead of a dead black box.
    var card = panel.closest
      ? (panel.closest('.rz-event') || panel.closest('.rz-moments-rail-wrap')) : null;
    var btn = null;
    if (card) {
      // The toggle for THIS panel's play: feed cards key theirs by
      // data-clip-toggle, the Moments rail by its card's data-rail-card.
      var pkey = panel.getAttribute('data-clip-panel');
      if (pkey) {
        try { btn = card.querySelector('[data-clip-toggle="' + pkey + '"], [data-rail-card="' + pkey + '"]'); } catch (e) {}
      }
      if (!btn) btn = card.querySelector('[data-clip-toggle]');
    }
    var tweet = btn ? btn.getAttribute('data-tweet') : '';
    if (!tweet) return;
    panel.innerHTML = _clipEmbedHtml({
      clipTweetId: tweet,
      clipUrl: btn.getAttribute('data-clip-url') || '',
      clipVideoUrl: '', clipPosterUrl: ''
    });
    panel.setAttribute('data-clip-fell-back', '1');
    _wireClipPanel(panel);
  }

  function _wireClipVideo(panel) {
    var video = panel.querySelector('.rz-clip-video');
    if (!video || panel.getAttribute('data-clip-video-wired')) return;
    if (panel.getAttribute('data-clip-fell-back')) return;
    panel.setAttribute('data-clip-video-wired', '1');
    var onErr = function() {
      // The embed is the last resort, not the first response to an
      // error: a transient stream failure (a proxy hiccup, the web
      // worker restarting mid-request) errored the video on first open
      // and stranded the panel on the tweet until a close/reopen, even
      // though the same stream played fine seconds later (reproduced
      // in a clean browser profile, 2026-11-02). Reload the same
      // source once before giving up to the embed.
      if (panel.getAttribute('data-clip-retried')) {
        _clipFallbackToEmbed(panel);
        return;
      }
      panel.setAttribute('data-clip-retried', '1');
      setTimeout(function() {
        if (!video.isConnected || panel.getAttribute('data-clip-fell-back')) return;
        var src = video.getAttribute('src');
        if (!src) { _clipFallbackToEmbed(panel); return; }
        video.removeAttribute('src');
        video.load();
        video.setAttribute('src', src);
        video.load();
        var pr = video.play ? video.play() : null;
        if (pr && pr.catch) pr.catch(function() {});
      }, 1200);
    };
    if (video.error || video.networkState === 3) onErr();
    else video.addEventListener('error', onErr);
  }

  function _wireClipPanel(panel) {
    if (!panel) return;
    _wireClipVideo(panel);
    var frame = panel.querySelector('.rz-clip-frame');
    var loading = panel.querySelector('[data-clip-loading]');
    if (!frame || !loading || frame.getAttribute('data-clip-wired')) return;
    frame.setAttribute('data-clip-wired', '1');
    var wiredAt = Date.now();
    frame.addEventListener('load', function() {
      // The shell document loads before the tweet paints; keep the
      // loading row up briefly so it does not flash out and leave a
      // shorter, equally blank gap.
      var wait = Math.max(0, 1600 - (Date.now() - wiredAt));
      setTimeout(function() { loading.classList.add('is-done'); }, wait);
    });
    setTimeout(function() {
      if (loading.isConnected && !loading.classList.contains('is-done')) {
        var text = loading.querySelector('[data-clip-load-text]');
        if (text) text.textContent = 'Still loading. X clips can take a few seconds…';
      }
    }, _CLIP_STILL_LOADING_MS);
  }

  function _wireOpenClipPanels() {
    // Fresh cards built by _eventHtml (page rebuilds, first paint) carry a
    // new, unwired frame; panels preserved across feed syncs keep their
    // element and are skipped via the data-clip-wired flag.
    root.querySelectorAll('.rz-clip-panel.is-open').forEach(_wireClipPanel);
  }

  // Empty a rail card's clip panel (inside its media box) and release
  // it back to the plain thumbnail surface.
  function _finalizeRailPanel(panel) {
    var v = panel.querySelector('.rz-clip-video');
    if (v && v.pause) { try { v.pause(); } catch (e) {} }
    panel.classList.remove('is-open');
    panel.classList.remove('is-closing');
    panel.innerHTML = '';
    panel.style.height = '';
    panel.setAttribute('data-clip-panel', '');
  }

  // Finish a shrinking card instantly: thumbnail geometry restored,
  // panel emptied. Used by the settle guard when a new tap supersedes
  // an in-flight shrink.
  function _settleShrunkCard(card) {
    card.classList.remove('is-shrinking');
    var media = card.querySelector('.rz-moment-media');
    if (media) {
      media.removeAttribute('data-grow-token');
      media.style.height = '';
      media.style.width = '';
    }
    var panel = card.querySelector('[data-clip-panel]');
    if (panel) _finalizeRailPanel(panel);
  }

  // Reset the Moments rail's grown state without touching clip
  // ownership: the grown card's media box folds back into the
  // thumbnail (height pinned, then released to the compact 52px so
  // the CSS transition runs), siblings return, and every in-card
  // panel is emptied. Used when the other surface takes the open clip.
  function _resetRailDom() {
    if (_railCloseTimer) { clearTimeout(_railCloseTimer); _railCloseTimer = null; }
    var rail = root.querySelector('.rz-moments-rail');
    if (rail) rail.classList.remove('has-grown');
    root.querySelectorAll('.rz-moment-card.is-shrinking').forEach(_settleShrunkCard);
    root.querySelectorAll('.rz-moment-card.is-grown').forEach(function(c) {
      var media = c.querySelector('.rz-moment-media');
      if (media) {
        media.removeAttribute('data-grow-token');
        if (_dynReduced()) {
          c.classList.remove('is-grown');
          media.style.height = '';
          media.style.width = '';
        } else {
          media.style.width = '100%';
          media.style.height = media.offsetHeight + 'px';
          void media.offsetHeight; // reflow: pin before folding
          c.classList.remove('is-grown');
          media.style.height = '52px';
          setTimeout(function() {
            if (!c.classList.contains('is-grown') && !c.classList.contains('is-shrinking')) {
              media.style.height = '';
              media.style.width = '';
            }
          }, 480);
        }
      } else {
        c.classList.remove('is-grown');
      }
      c.setAttribute('aria-expanded', 'false');
    });
    root.querySelectorAll('.rz-moment-card .rz-clip-panel').forEach(_finalizeRailPanel);
  }

  // Collapse whatever clip is open on either surface. Feed cards and
  // the Moments rail share one open clip (_openClipKey), so opening or
  // closing on one surface always resets the other's panel and labels.
  function _collapseAllClips() {
    root.querySelectorAll('.rz-clip-panel.is-open').forEach(function(p) {
      p.classList.remove('is-open');
      p.innerHTML = '';
    });
    root.querySelectorAll('[data-clip-toggle]').forEach(function(b) {
      b.innerHTML = _clipBtnLabel(false);
    });
    _resetRailDom();
    _openClipSurface = null;
  }

  function _toggleClip(btn) {
    var card = btn.closest ? btn.closest('.rz-event') : null;
    if (!card) return;
    var panel = card.querySelector('[data-clip-panel]');
    var key = btn.getAttribute('data-clip-toggle');
    // A feed panel can only be open when the feed owns the clip (the
    // rail-owned case renders this card closed -- see _eventHtml), so
    // the panel's own state is the toggle truth here.
    var wasOpen = panel && panel.classList.contains('is-open');
    // Collapse whatever is open anywhere (feed or Moments rail) first.
    _collapseAllClips();
    if (wasOpen) {
      _openClipKey = null;
      return;
    }
    _openClipKey = key;
    _openClipSurface = 'feed';
    if (panel) {
      // The button's data attributes are a render-time snapshot; the
      // feed's current event for this play is fresher (its clip video
      // may have landed since the card last rebuilt).
      var freshEv = null;
      for (var _fi = 0; _fi < _feed.length; _fi++) {
        if (_feed[_fi] && _feed[_fi].playId === key) { freshEv = _feed[_fi]; break; }
      }
      panel.innerHTML = _clipFrameHtml({
        clipTweetId: (freshEv && freshEv.clipTweetId) || btn.getAttribute('data-tweet') || '',
        clipUrl: (freshEv && freshEv.clipUrl) || btn.getAttribute('data-clip-url') || '',
        clipVideoUrl: (freshEv && freshEv.clipVideoUrl) || btn.getAttribute('data-clip-video') || '',
        clipPosterUrl: (freshEv && freshEv.clipPosterUrl) || btn.getAttribute('data-clip-poster') || ''
      });
      panel.classList.add('is-open');
      _wireClipPanel(panel);
      var vid = panel.querySelector('.rz-clip-video');
      if (vid && vid.play) {
        var pr = vid.play();
        if (pr && pr.catch) pr.catch(function() {});
      }
    }
    btn.innerHTML = _clipBtnLabel(true);
  }

  // Moments rail: the whole card is the player. The rail used to
  // forward taps to the play's feed card toggle, but the feed renders
  // only the current page of 20 plays while the rail is built from the
  // whole feed -- a moment whose card sat on another page had no toggle
  // in the DOM, the lookup returned null, and the tap silently did
  // nothing (Kaedon, 2026-11-15: "I can't click anything on the moments
  // bar"). The rail is therefore its own clip surface, sharing
  // _openClipKey with the feed so exactly one clip is open across both
  // surfaces. Tapping a card grows it in place (450ms, siblings slide
  // away) with the clip playing inside it; the X on its name line, or
  // another tap on the grown card, shrinks it back.
  function _railSettle() {
    // Finish any in-flight rail shrink instantly so the next action
    // starts from a settled DOM; a pending switch-grow is discarded
    // (the new tap supersedes it).
    if (_railCloseTimer) {
      clearTimeout(_railCloseTimer);
      _railCloseTimer = null;
    }
    root.querySelectorAll('.rz-moment-card.is-shrinking').forEach(_settleShrunkCard);
  }

  function _railClipSnapshot(key, card) {
    // The card's data attributes are a render-time snapshot; the feed's
    // current event for this play is fresher (its clip video may have
    // landed since the rail last rebuilt). Same rule as _toggleClip.
    var freshEv = null;
    for (var _fi = 0; _fi < _feed.length; _fi++) {
      if (_feed[_fi] && _feed[_fi].playId === key) { freshEv = _feed[_fi]; break; }
    }
    return {
      clipTweetId: (freshEv && freshEv.clipTweetId) || card.getAttribute('data-tweet') || '',
      clipUrl: (freshEv && freshEv.clipUrl) || card.getAttribute('data-clip-url') || '',
      clipVideoUrl: (freshEv && freshEv.clipVideoUrl) || card.getAttribute('data-clip-video') || '',
      clipPosterUrl: (freshEv && freshEv.clipPosterUrl) || card.getAttribute('data-clip-poster') || ''
    };
  }

  function _grownMediaTargetH(card, media, rail) {
    // The grown media box is the rail's full width at 16:9. The card's
    // flex-basis grows to 100% of the rail's content box, so the media
    // target width is that minus the card's own padding + border (the
    // current card/media width gap). Computed arithmetically: a
    // measure-by-class-toggle would coalesce with the real class add
    // in WebKit and kill the card's flex-basis transition.
    var chrome = card.offsetWidth - media.offsetWidth;
    var w = (rail ? rail.clientWidth : card.offsetWidth) - chrome;
    return Math.max(0, Math.round(w * 9 / 16));
  }

  function _growRailCard(card, key) {
    var panel = card.querySelector('[data-clip-panel]');
    if (!panel) return;
    var media = card.querySelector('.rz-moment-media');
    _openClipKey = key;
    _openClipSurface = 'rail';
    panel.setAttribute('data-clip-panel', key);
    panel.innerHTML = _clipFrameHtml(_railClipSnapshot(key, card));
    panel.classList.add('is-open');
    _wireClipPanel(panel);
    var vid = panel.querySelector('.rz-clip-video');
    if (vid && vid.play) {
      var pr = vid.play();
      if (pr && pr.catch) pr.catch(function() {});
    }
    var rail = card.parentElement;
    if (rail) {
      rail.classList.add('has-grown');
      // Align the growing card to the rail's left edge: as it takes
      // the full visible width, its siblings slide away along the
      // scroll row (still full-size and tappable once scrolled to --
      // that is how a switch starts).
      var rr = rail.getBoundingClientRect();
      var cr = card.getBoundingClientRect();
      rail.scrollLeft += Math.round(cr.left - rr.left);
    }
    // The thumbnail IS the player surface: animate the media box's
    // own height from its compact rect (its top edge never moves --
    // it is the card's first block) to the 16:9 player height, in
    // sync with the card's width grow on the same 450ms ease. The
    // box's width is pinned to 100% of the card during the grow so
    // it tracks the card's animated width exactly (with only a
    // transitioning height set, WebKit would derive the width from
    // the height via the grown aspect-ratio instead of filling the
    // card). The clip panel fills the box, its video poster
    // continuous with the thumbnail poster underneath. Once settled,
    // the inline size is released so the grown CSS aspect-ratio
    // holds the geometry (and a resize re-derives it).
    if (media && !_dynReduced()) {
      var targetH = _grownMediaTargetH(card, media, rail);
      var startH = media.offsetHeight;
      if (targetH > startH + 1) {
        var token = ++_railAnimSeq;
        media.setAttribute('data-grow-token', String(token));
        media.style.width = '100%';
        media.style.height = startH + 'px';
        void media.offsetHeight; // reflow: pin before growing
        card.classList.add('is-grown');
        media.style.height = targetH + 'px';
        setTimeout(function() {
          if (media.getAttribute('data-grow-token') !== String(token)) return;
          media.removeAttribute('data-grow-token');
          if (card.classList.contains('is-grown')) {
            media.style.height = '';
            media.style.width = '';
          }
        }, 480);
      } else {
        card.classList.add('is-grown');
      }
    } else {
      card.classList.add('is-grown');
    }
    card.setAttribute('aria-expanded', 'true');
    if (rail) _pinRailCardLeft(rail, card);
  }

  function _pinRailCardLeft(rail, card) {
    // Keep the growing card's left edge pinned to the rail's left edge
    // for the duration of the grow. In the usual case (a full rail
    // that already overflows) the one-shot scroll in _growRailCard
    // aligns it before the first frame and this loop exits at once;
    // in a short rail the row only starts overflowing as the basis
    // grows, so the pin applies progressively as scroll room appears.
    if (!rail || !card || typeof requestAnimationFrame !== 'function') return;
    var t0 = Date.now();
    (function step() {
      if (!card.isConnected || !card.classList.contains('is-grown')) return;
      var rr = rail.getBoundingClientRect();
      var cr = card.getBoundingClientRect();
      var d = Math.round(cr.left - rr.left);
      if (d) rail.scrollLeft += d;
      if (d && Date.now() - t0 < 480) requestAnimationFrame(step);
    })();
  }

  function _shrinkRailCardEl(card, done) {
    // Shrink a grown card back to its compact slot: the reverse of
    // the grow. The media box's height is pinned then released to
    // the compact 52px, so the player surface folds back into the
    // thumbnail it grew from, the clip fading out over the poster as
    // it goes. (A switch reuses this: the siblings stay along the
    // scroll row throughout.)
    var panel = card.querySelector('[data-clip-panel]');
    var media = card.querySelector('.rz-moment-media');
    var vid = panel ? panel.querySelector('.rz-clip-video') : null;
    if (vid && vid.pause) { try { vid.pause(); } catch (e) {} }
    card.setAttribute('aria-expanded', 'false');
    if (media) media.removeAttribute('data-grow-token');
    if (_dynReduced()) {
      card.classList.remove('is-grown');
      if (media) { media.style.height = ''; media.style.width = ''; }
      if (panel) _finalizeRailPanel(panel);
      if (done) done();
      return;
    }
    if (media) {
      // Width pinned to the card (as in the grow) so the box tracks
      // the card's shrinking width instead of being derived from the
      // folding height via the aspect-ratio.
      media.style.width = '100%';
      media.style.height = media.offsetHeight + 'px';
      void media.offsetHeight; // reflow: pin before folding
    }
    card.classList.remove('is-grown');
    card.classList.add('is-shrinking');
    if (media) media.style.height = '52px';
    if (panel) panel.classList.add('is-closing');
    _railCloseTimer = setTimeout(function() {
      _railCloseTimer = null;
      _settleShrunkCard(card);
      // A re-render during the shrink replaces the rail wholesale; the
      // fresh build already restored state from _openClipKey, so a
      // pending switch-grow for the detached card is dropped.
      if (done && card.isConnected) done();
    }, 470);
  }

  function _closeRailClip() {
    _railSettle();
    var card = root.querySelector('.rz-moment-card.is-grown');
    _openClipKey = null;
    _openClipSurface = null;
    if (!card) { _resetRailDom(); return; }
    var rail = card.parentElement;
    _shrinkRailCardEl(card, null);
    if (rail) rail.classList.remove('has-grown');
  }

  function _toggleRailCard(card) {
    _railSettle();
    var key = card.getAttribute('data-rail-card');
    if (!key) return;
    if (_openClipSurface === 'rail' && _openClipKey === key) {
      _closeRailClip();
      return;
    }
    // One open clip across surfaces: a feed clip closes first.
    if (_openClipSurface === 'feed') _collapseAllClips();
    var cur = root.querySelector('.rz-moment-card.is-grown');
    if (cur && cur !== card) {
      // Switch: shrink the open card back into its slot first (the
      // siblings stay away), then grow the tapped card.
      _openClipKey = null;
      _openClipSurface = null;
      _shrinkRailCardEl(cur, function() { _growRailCard(card, key); });
      return;
    }
    _growRailCard(card, key);
  }

  function _clipBtnLabel(open) {
    return open ? 'Close'
      : '<svg class="rz-clip-ico" viewBox="0 0 16 16" width="10" height="10" aria-hidden="true"><path d="M4 2.5v11l9-5.5z" fill="currentColor"/></svg>Watch';
  }

  function _eventHtml(ev, animate) {
    // Punt / kickoff transition: a one-line divider (possession + spot),
    // never a card. Lead-change dividers carry an owner name + score, so
    // their text may wrap on narrow phones (rz-transition-lead in CSS).
    if (ev.transition) {
      return '<div class="rz-transition' + (ev.leadChange ? ' rz-transition-lead' : '')
        + '"><span class="rz-transition-line"></span>'
        + '<span class="rz-transition-text">' + _esc(ev.desc || '') + '</span>'
        + '<span class="rz-transition-line"></span></div>';
    }
    var tagLabel = ev.mine ? (_scope === 'user' && ev.league ? ev.league : 'MY TEAM')
                 : ev.opp  ? (_scope === 'user' && ev.league ? ('OPP · ' + ev.league) : 'OPP')
                 : (_scope === 'user' && ev.league ? ev.league : '');
    var tagCls = ev.mine ? 'mine' : 'opp';
    var tag = tagLabel ? '<span class="rz-event-tag ' + tagCls + '">' + tagLabel + '</span>' : '';
    var totalStr = (ev.totalPts != null && !isNaN(ev.totalPts)) ? _fmtFantasyTotal(ev.totalPts) : '';
    // Headline the points THIS play earned (like Sleeper's game log), with the
    // player's running total underneath. A zero-value play (incompletion,
    // stat we don't model) shows a muted "0" -- never a green "+0" that reads
    // like a score, and never the running total masquerading as the play's pts.
    var d = _n(ev.pts);
    var deltaPrimary = (d > 0.0001 ? '+' : (d < -0.0001 ? '' : '')) + _fmtFantasyDelta(d);
    var deltaSecondary = totalStr;
    var deltaCls = d > 0.0001 ? 'pos' : (d < -0.0001 ? 'neg' : 'zero');
    var posKey = (ev.pos || 'x').toLowerCase().replace(/[^a-z]/g, '');
    // On a return TD the card's points ride with the D/ST row (the
    // existing def_td handling), but the headline is the returner --
    // his name and photo carry the card.
    var stHead = null;
    if (ev.specialTeams === 'return_td' && ev.kick && ev.kick.returner_pid) {
      var stRaw = _name(ev.kick.returner_pid);
      var stResolved = (stRaw && stRaw !== ev.kick.returner_pid
        && !/^\d+$/.test(String(stRaw).trim())) ? stRaw : '';
      var stRet = (ev.kick.returner_name && !/^\d+$/.test(String(ev.kick.returner_name).trim()))
        ? ev.kick.returner_name : '';
      stHead = { pid: ev.kick.returner_pid, name: stRet || stResolved || 'Special Teams' };
    }
    var headName = stHead ? stHead.name : ev.name;
    // Last-resort guard for every card in this rendering path: a purely
    // numeric headline is a raw player ID that leaked through as a name
    // (see _kickSyntheticEvent), never a display name.
    if (!headName || /^\d+$/.test(String(headName).trim())) {
      var kickRet = (ev.kick && ev.kick.returner_name
        && !/^\d+$/.test(String(ev.kick.returner_name).trim()))
        ? ev.kick.returner_name : '';
      headName = kickRet || (ev.specialTeams ? 'Special Teams' : 'Unknown player');
    }
    var stChip = ev.specialTeams
      ? '<span class="rz-event-stchip">SPECIAL TEAMS'
        + (ev.specialTeams === 'return_td' ? ' · TD'
          : ev.specialTeams === 'turnover' ? ' · TURNOVER' : '') + '</span>'
      : '';
    var initials = (headName || '?').trim().split(/\s+/).map(function(w) { return w[0] || ''; }).join('').slice(0, 2).toUpperCase();
    // ── Sleeper-style situation strip ──────────────────────────────────────
    // Left: down & distance @ field spot, with a red-zone flag. Right: quarter
    // + clock over a compact score. (No reactions / replies.)
    var clockStr = [_fmtQuarter(ev.gameQuarter), ev.gameClock].filter(Boolean).join(' ');
    var dd = _downDist(ev);
    var situation = [dd, ev.yardLine].filter(Boolean).join(' @ ');
    var rzBadge = _isInRedZone(ev.yardLine, ev.nflTeam)
      ? '<span class="rz-event-rz">RZ</span>' : '';
    var pi = (_state.player_info || {})[ev.pid] || {};
    // Score as of THIS play (see _scoreStrForEvent) -- not the game's
    // current score, which made every card in a game read identically.
    var scoreStr = _scoreStrForEvent(ev, pi);
    var situationHtml = (situation || rzBadge)
      ? '<div class="rz-event-meta">'
        + '<span class="rz-event-situation">' + situation + rzBadge + '</span>'
        + '</div>'
      : '';
    // Yardage this player gained on the play (Sleeper's "+12 YD" chip).
    var sl = ev.statLine || {};
    var ydVal = null;
    if (_n(sl.carries)) ydVal = _n(sl.rush_yds);
    else if (_n(sl.rec)) ydVal = _n(sl.rec_yds);
    else if (_n(sl.sack_yds)) ydVal = _n(sl.sack_yds);
    else if ('pass_yds' in sl && !_n(sl.int)) ydVal = _n(sl.pass_yds);
    var ydChip = (ydVal != null)
      ? ' <span class="rz-event-yd ' + (ydVal > 0 ? 'pos' : (ydVal < 0 ? 'neg' : 'zero')) + '">'
        + (ydVal > 0 ? '+' : '') + ydVal + ' yd</span>'
      : '';
    // Running per-player stat line through this play (Sleeper-style context).
    // v3 look: secondary contributors fold into the meta block as its second
    // line (.rz-event-cume2, same muted style/size) instead of their own row.
    var cumeStr = _cumeLine(ev.pos, ev.cume);
    var secondary = _secondaryContributors(ev);
    var secondaryHtml = secondary.length
      ? '<div class="rz-event-cume2">' + secondary.map(function(c) {
          var pts = _n(c.pts);
          // A conversion contributor is tagged 2PT so the extra points read as a
          // two-point conversion rather than an unexplained bump on a TD card.
          var convTag = c.isTwoPoint ? '<span class="rz-event-2pt">2PT</span>' : '';
          return '<span class="rz-event-contributor"><span>' + c.name + convTag + '</span>'
            + '<strong class="' + (pts > 0 ? 'pos' : (pts < 0 ? 'neg' : 'zero')) + '">'
            + (pts > 0 ? '+' : '') + _fmtFantasyDelta(pts) + '</strong></span>';
        }).join('') + '</div>'
      : '';
    var cumeHtml = (cumeStr || secondaryHtml)
      ? '<div class="rz-event-cume">'
        + (cumeStr ? ev.pos + ' · ' + cumeStr : '')
        + secondaryHtml
        + '</div>'
      : '';
    // Penalty line: the foul the booth called on this play, with the
    // ruling the source stated (accepted / declined / offsetting). The
    // flag is the field board's own penalty flag (same SVG geometry and
    // gold cloth), so the feed and the board read as one system.
    var penaltyHtml = (ev.penalty && ev.penalty.length)
      ? ev.penalty.filter(function(p) { return p && p.foul; }).map(function(p) {
          return '<div class="rz-event-penalty">'
            + '<svg class="rz-event-penflag" viewBox="0 0 16 20" aria-hidden="true">'
            + '<path class="rz-event-penflag-pole" d="M3 2v17" stroke-width="1.8" stroke-linecap="round"/>'
            + '<path class="rz-event-penflag-cloth" d="M3.6 2.5h10l-2.4 3.6 2.4 3.6h-10z"/></svg>'
            + '<span>' + _esc(p.foul) + (p.state ? ', ' + _esc(p.state) : '') + '</span></div>';
        }).join('')
      : '';
    var isDef = !stHead && String(ev.pos || '').toUpperCase() === 'DEF';
    var defTeam = ev.nflTeam || (isDef ? ev.pid : '') || '';
    var avSrc, avOnErr, avBadgeHtml;
    if (isDef && defTeam && window.brTeamBadge) {
      avBadgeHtml = window.brTeamBadge(defTeam, 'xs');
    } else if (isDef && defTeam && window.brTeamLogoLocal) {
      avSrc = window.brTeamLogoLocal(defTeam);
      avOnErr = 'brDefImgOnError(this)';
    } else if (isDef && defTeam) {
      var _dt = String(defTeam).toUpperCase();
      if (_dt === 'WSH') _dt = 'WAS';
      avSrc = '/static/images/team_logos/' + _dt + '.png';
      avOnErr = "var t=this.getAttribute('data-team');if(t&&!this._espnFallback){this._espnFallback=1;this.src='https://a.espncdn.com/i/teamlogos/nfl/500/'+(String(t).toUpperCase()==='WAS'?'wsh':String(t).toLowerCase())+'.png';}else{this.parentNode.classList.add('img-err');}";
    } else {
      // Guarded: several test harnesses extract _eventHtml on its own,
      // without the _headshot helper, so fall back to the Sleeper thumb
      // there instead of throwing. Production always has the helper and
      // stays ESPN-first.
      avSrc = (typeof _headshot === 'function')
        ? _headshot(stHead ? stHead.pid : ev.pid, ev.pos)
        : 'https://sleepercdn.com/content/nfl/players/thumb/'
          + (stHead ? stHead.pid : ev.pid) + '.jpg';
      avOnErr = "this.parentNode.classList.add('img-err')";
    }
    var avInner = avBadgeHtml
      ? avBadgeHtml
      : '<img class="rz-headshot' + (isDef ? ' rz-team-logo' : '') + '" src="' + avSrc + '" alt=""'
        + (isDef && defTeam ? ' data-team="' + String(defTeam).replace(/"/g, '') + '"' : '')
        + ' onerror="' + avOnErr + '">';
    // Clips exist only for matched highlight plays (TDs, 40+ gains,
    // turnovers): the stamp is the gate, whatever the event kind.
    var hasClip = !!ev.clipTweetId;
    // The open clip belongs to one surface: when the Moments rail owns
    // it, the feed card for the same play renders closed (and vice
    // versa) so the clip never plays twice at once.
    var clipOpen = hasClip && _openClipKey === ev.playId && _openClipSurface !== 'rail';
    // Watch lives in the card's points rail now (2026-12-19, Kaedon's
    // approved mock): a compact pill under the rail's TOTAL, centred
    // vertically in the rail space below it, with NO source credit
    // anywhere on the card. It never gets a row of its own at any
    // width, and the body text keeps the body's full width. The embed
    // panel stays a full-width row below (it only takes space once
    // opened).
    var clipSpot = hasClip
      ? '<div class="rz-clip-spot"><button type="button" class="rz-clip-btn" data-clip-toggle="'
        + _esc(ev.playId) + '" data-tweet="' + _esc(ev.clipTweetId) + '" data-clip-url="' + _esc(ev.clipUrl || '')
        + '" data-clip-video="' + _esc(ev.clipVideoUrl || '') + '" data-clip-poster="' + _esc(ev.clipPosterUrl || '') + '">'
        + _clipBtnLabel(clipOpen) + '</button></div>'
      : '';
    var clipHtml = hasClip
      ? '<div class="rz-clip-panel' + (clipOpen ? ' is-open' : '') + '" data-clip-panel="'
        + _esc(ev.playId) + '">' + (clipOpen ? _clipFrameHtml(ev) : '') + '</div>'
      : '';
    return (
      '<div class="rz-event ' + ev.kind + (ev.mine ? ' is-mine' : '') + (ev.specialTeams ? ' rz-event-st' : '') + (_isBigPlay(ev) ? ' is-big' : '') + (hasClip ? ' has-clip' : '') + (animate ? '' : ' rz-event-old') + '" data-pid="' + ev.pid + '">'
      + '<div class="rz-event-avatar rz-av-' + posKey + '" data-init="' + initials + '">'
      + avInner
      + '</div>'
      + '<div class="rz-event-body">'
      + situationHtml
      + '<div class="rz-event-main"><span class="rz-event-name">' + headName + '</span>' + tag + stChip + '</div>'
      + '<div class="rz-event-desc">' + ev.desc + ydChip + '</div>'
      + penaltyHtml
      + cumeHtml
      + '</div>'
      + '<div class="rz-event-delta ' + deltaCls + '">'
      + ((scoreStr || clockStr) ? '<div class="rz-event-delta-game">'
        + (scoreStr ? '<div class="rz-event-score">' + scoreStr + '</div>' : '')
        + (clockStr ? '<div class="rz-event-clock">' + clockStr + '</div>' : '')
        + '</div>' : '')
      + '<div class="rz-event-delta-pts">' + (deltaPrimary || '') + '</div>'
      + (deltaSecondary ? '<div class="rz-event-total"><span>' + deltaSecondary + '</span> total</div>' : '')
      + clipSpot
      + '</div>'
      + clipHtml
      + '</div>'
    );
  }

  var _PAGE_SIZE = 20;

  // Expose live data to the global player modal (injected as "Live" tab)
  // Override the global stub with the live ScoreZone state + event feed
  function _modalPlayHistory() {
    // primaryEvent is regenerated in place whenever a provider revises or
    // nullifies a play, so this is both complete and latest-only. Do not use
    // the paginated/capped presentation feed as modal history.
    return _chronoSort(Object.keys(_playGroupsByKey).map(function(key) {
      return (_playGroupsByKey[key] || {}).primaryEvent;
    }).filter(Boolean).concat(_feed.filter(function(ev) { return !ev.fromPbp; })));
  }
  window.__rzGetPlayerLive = function(pid) {
    return window._rzBuildLiveHtml(pid, _state, _modalPlayHistory());
  };

  // "On deck": games kicking off within the next 90 min that include my players.
  function _onDeckHtml() {
    var info = _state.player_info || {};
    var myPids = new Set();
    _myMatchups().forEach(function(m) {
      (m.starters || []).forEach(function(pid) { myPids.add(pid); });
    });
    if (!myPids.size) return '';
    var now = Date.now() / 1000;
    var WINDOW = 90 * 60;
    var games = {};
    Object.keys(info).forEach(function(pid) {
      if (!myPids.has(pid)) return;
      var p = info[pid];
      if (String(p.game_code || '0') !== '0') return;        // upcoming only
      var ep = parseFloat(p.game_time_epoch || 0);
      if (!ep || ep < now || ep - now > WINDOW) return;       // within next 90 min
      var gid = p.game_id || (p.away + '@' + p.home);
      if (!games[gid]) games[gid] = { away: p.away, home: p.home, ep: ep, names: [] };
      games[gid].names.push((p.name || pid));
    });
    var gids = Object.keys(games).sort(function(a, b) { return games[a].ep - games[b].ep; });
    if (!gids.length) return '';
    // One kickoff slate shares its time: it goes in the header once and the
    // chips carry no clock at all. Only when kickoffs differ does each chip
    // carry its own time, so no information is lost on mixed slates.
    var eps = {};
    gids.forEach(function(gid) { eps[Math.round(games[gid].ep / 60)] = true; });
    var sharedKickoff = Object.keys(eps).length === 1;
    function _kickoffLabel(ep) {
      var d = new Date(ep * 1000);
      var time = d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
      var mins = Math.max(1, Math.round((ep - now) / 60));
      return time + ' · in ' + mins + 'm';
    }
    var chips = gids.map(function(gid) {
      var g = games[gid];
      var nameStr = g.names.slice(0, 3).join(', ') + (g.names.length > 3 ? ' +' + (g.names.length - 3) : '');
      return '<div class="rz-ondeck-chip">'
        + '<span class="rz-ondeck-game">' + g.away + ' @ ' + g.home + '</span>'
        + '<span class="rz-ondeck-players">' + nameStr + '</span>'
        + (sharedKickoff ? '' : '<span class="rz-ondeck-when">' + _kickoffLabel(g.ep) + '</span>')
        + '</div>';
    }).join('');
    var count = gids.length;
    var headWhen = sharedKickoff
      ? '<span class="rz-ondeck-when">' + _kickoffLabel(games[gids[0]].ep) + '</span>'
      : '<span class="rz-ondeck-when">next in ' + Math.max(1, Math.round((games[gids[0]].ep - now) / 60)) + 'm</span>';
    return '<div class="rz-ondeck-bar">'
      + '<div class="rz-ondeck-head">'
      +   '<span class="rz-ondeck-label">On deck</span>'
      +   '<span class="rz-ondeck-meta">'
      +     '<span class="rz-ondeck-count">' + count + (count === 1 ? ' game' : ' games') + '</span>'
      +     headWhen
      +   '</span>'
      + '</div>'
      + '<div class="rz-ondeck-stripwrap">'
      +   '<div class="rz-ondeck-strip">' + chips + '</div>'
      +   (count > 2 ? '<button type="button" class="rz-ondeck-next" data-ondeck-next aria-label="Scroll on deck games">›</button>' : '')
      + '</div>'
      + '</div>';
  }

  function _pregameScheduleHtml() {
    var info = _state.player_info || {};
    // When a matchup card is selected (hero), scope the schedule to that
    // matchup's games so its upcoming kickoffs stay visible; otherwise show
    // every game. focusPids is the selected matchup's player set (or null).
    var focusPids = _heroMid ? _heroMatchupPids() : null;
    var myPids = new Set();
    _myMatchups().forEach(function(m) {
      (m.players || []).forEach(function(pid) { myPids.add(pid); });
    });
    // Players to spotlight on each game card: the focused matchup's when one is
    // selected, otherwise the viewer's own.
    var spotPids = focusPids || myPids;
    var heroIsMine = !!_heroMid && _myMatchups().some(function(m) {
      return String(m.matchup_id) === _heroMid || String(m.roster_id) === _heroMid;
    });
    var spotLabel = (!focusPids || heroIsMine) ? 'My Players' : 'In Matchup';

    // Group scheduled/live players by game_id
    var gameMap = {};
    Object.keys(info).forEach(function(pid) {
      var p = info[pid];
      var gid = p.game_id || '';
      if (!gid || !p.home || !p.away) return;
      var code = String(p.game_code || '0');
      if (code === '2') return; // skip final games
      if (!gameMap[gid]) gameMap[gid] = { id: gid, home: p.home, away: p.away, status: p.game_status || '', code: code, kickoff: parseFloat(p.game_time_epoch || 0) || 0, spot: [], hasFocus: false };
      if (focusPids && focusPids.has(pid)) gameMap[gid].hasFocus = true;
      if (spotPids.has(pid)) gameMap[gid].spot.push({ name: p.name || pid, pos: p.pos || '' });
    });

    var gameIds = Object.keys(gameMap);
    // Focused matchup: keep only games that include one of its players.
    if (focusPids) gameIds = gameIds.filter(function(gid) { return gameMap[gid].hasFocus; });
    if (!gameIds.length) {
      return '<div class="rz-pregame-empty-hint">Plays appear here as games unfold -- targets, catches, carries and touchdowns with live fantasy points.'
      + (!_isDemo ? '<div class="rz-demo-cta"><a href="?demo=1" class="rz-demo-link">Try the ScoreZone demo</a></div>' : '')
      + '</div>';
    }

    // Sort: games with spotlighted players first
    gameIds.sort(function(a, b) {
      return (gameMap[b].spot.length > 0 ? 1 : 0) - (gameMap[a].spot.length > 0 ? 1 : 0);
    });

    var html = '<div class="rz-pregame-wrap">'
      + '<div class="rz-pregame-label">' + (gameIds.some(function(g) { return gameMap[g].code === '1'; }) ? 'Games in Progress' : 'Upcoming Games') + '</div>';

    gameIds.forEach(function(gid) {
      var g = gameMap[gid];
      var gameInfo = _nflGameInfo(gid) || g;
      var norm = _normGameStatus(gameInfo);
      var statusText = _gamePillStatus(gameInfo, norm, true);
      var showScore = norm !== 'pregame' && norm !== 'unknown';
      var awayPts = gameInfo.away_pts == null ? '' : gameInfo.away_pts;
      var homePts = gameInfo.home_pts == null ? '' : gameInfo.home_pts;
      var playerChip = '';
      if (g.spot.length) {
        var rows = g.spot.slice(0, 3).map(function(pl) {
          return '<span class="rz-pregame-player">' + _posHtml(pl.pos)
            + '<span class="rz-pregame-pname">' + pl.name + '</span></span>';
        }).join('');
        var moreN = g.spot.length - 3;
        var more = moreN > 0 ? '<span class="rz-pregame-more">+' + moreN + ' more</span>' : '';
        playerChip = '<div class="rz-pregame-players"><strong>' + spotLabel + '</strong>' + rows + more + '</div>';
      }
      html += '<div class="rz-pregame-game">'
        + '<div class="rz-game-pill rz-pregame-pill is-' + norm + '">'
        + '<span class="rz-gp-versus">'
        + _gamePillTeamRow(g.away, awayPts, 'away', showScore)
        + '<span class="rz-gp-at" aria-hidden="true">@</span>'
        + _gamePillTeamRow(g.home, homePts, 'home', showScore)
        + '</span>'
        + '<span class="rz-gp-status">' + statusText + '</span>'
        + '</div>'
        + playerChip
        + '</div>';
    });

    html += '</div>';
    return html;
  }

  function _syncFeed() {
    _resetGameCache();
    var container = document.getElementById('rz-feed-list');
    if (!container) return;

    // A cold switch has nothing useful to show, so keep the loading treatment.
    // When switching from This League with an existing feed, however, those
    // NFL plays are still valid while My Leagues adds its extra roster context.
    if (_loadingPlays || (_loadingScope && !_feed.length)) {
      // Content-shaped placeholder (shimmer rows) instead of a bare spinner.
      container.innerHTML = '<div class="sk-list" aria-hidden="true">'
        + '<div class="sk-card-row"><div class="sk-lines"><div class="skeleton skeleton-line w-80"></div><div class="skeleton skeleton-line w-60"></div></div><div class="skeleton sk-chip"></div></div>'
        + '<div class="sk-card-row"><div class="sk-lines"><div class="skeleton skeleton-line w-80"></div><div class="skeleton skeleton-line w-60"></div></div><div class="skeleton sk-chip"></div></div>'
        + '<div class="sk-card-row"><div class="sk-lines"><div class="skeleton skeleton-line w-80"></div><div class="skeleton skeleton-line w-60"></div></div><div class="skeleton sk-chip"></div></div>'
        + '</div>';
      _renderPagination(1);
      return;
    }

    // The feed is always reverse chronological: newest plays belong first.
    var filtered = _feed.filter(_eventMatches);
    var list = _chronoSort(filtered);
    // Hero focus alone should not force the "no matching" empty when the feed
    // itself is empty -- the pregame schedule already respects hero focus.
    var hardFilter = _filters.nfl !== 'all' || _filters.rostered !== 'all' || _filters.pos !== 'all' || _filters.stat !== 'all' || _myTeamOnly || _bigPlaysOnly
      || (_heroMid && _feed.length > 0);
    var totalPages = Math.max(1, Math.ceil(list.length / _PAGE_SIZE));
    if (_feedPage >= totalPages) _feedPage = totalPages - 1;

    if (!list.length) {
      if (hardFilter) {
        if (window.brEmptyState) {
          window.brEmptyState(container, {
            icon: 'search',
            title: 'No matching plays',
            message: 'Try clearing a filter to see more of the feed.',
            compact: true
          });
        } else {
          container.innerHTML = '<div class="rz-feed-empty">No plays match these filters yet.</div>';
        }
      } else {
        // Live/final with a PBP attempt but no lines yet -- honest empty, not
        // boxscore / "Scored X pts" fiction.
        var hasCanonicalPbp = _pbpHistory.length > 0
          || Object.keys(_playGroupsByKey).length > 0
          || _feed.some(function(row) { return row && row.fromPbp; });
        var pbpAttempted = Object.prototype.hasOwnProperty.call(_state, 'pbp_by_game')
          || Object.keys(_pbpGames).length > 0;
        var liveOrFinal = Object.keys(_state.player_info || {}).some(function(pid) {
          var c = String(((_state.player_info || {})[pid] || {}).game_code || '');
          return c === '1' || c === '2';
        });
        if (hasCanonicalPbp) {
          container.innerHTML = '<div class="rz-feed-empty">No plays match the current game or player selection.</div>';
        } else if (pbpAttempted && liveOrFinal) {
          container.innerHTML = '<div class="rz-feed-empty">Play-by-play lines aren’t available for these games yet. We only show real PBP -- not box-score summaries.</div>';
        } else {
          container.innerHTML = _pregameScheduleHtml();
        }
      }
      _renderPagination(totalPages);
      return;
    }

    // Clear empty-state placeholder if present
    var empty = container.querySelector('.rz-feed-empty');
    if (empty) empty.remove();

    if (_feedPage > 0) {
      // Static page: full rebuild from slice
      var pageItems = list.slice(_feedPage * _PAGE_SIZE, (_feedPage + 1) * _PAGE_SIZE);
      var frag2 = document.createDocumentFragment();
      pageItems.forEach(function(ev) {
        var wrap = document.createElement('div');
        wrap.innerHTML = _eventHtml(ev, false);
        var node = wrap.firstChild;
        node.dataset.eid = _eid(ev);
        frag2.appendChild(node);
      });
      container.innerHTML = '';
      container.appendChild(frag2);
      _renderPagination(totalPages);
      _wireOpenClipPanels();
      // Click handlers now managed by root event delegation
      return;
    }

    // Page 0: canonical DOM reconciliation first, presentation second.
    var page0Items = list.slice(0, _PAGE_SIZE);
    var page0Eids = new Set(page0Items.map(function(ev) { return _eid(ev); }));
    var reducedMotion = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    var mode = _animationMode;

    function _orderFeedDom(target, orderedItems) {
      var byId = {};
      target.querySelectorAll('[data-eid]').forEach(function(el) { byId[el.dataset.eid] = el; });
      orderedItems.forEach(function(ev) {
        var node = byId[_eid(ev)];
        if (node) target.appendChild(node);
      });
    }
    function _updateEventNode(node, ev) {
      var wrap = document.createElement('div');
      wrap.innerHTML = _eventHtml(ev, false);
      var fresh = wrap.firstChild;
      // Preserve an open clip embed across the content swap: replacing
      // innerHTML would destroy the loaded X iframe on every feed sync.
      // Detach the live panel first and swap it into the fresh card.
      var openPanel = node.querySelector('.rz-clip-panel.is-open');
      if (openPanel) openPanel.remove();
      // Preserve the card node (focus, listeners, and FLIP identity), while a
      // provider revision updates its semantic content and ordinary classes.
      node.className = fresh.className;
      node.innerHTML = fresh.innerHTML;
      node.dataset.pid = fresh.dataset.pid;
      if (openPanel) {
        var freshPanel = node.querySelector('.rz-clip-panel');
        if (freshPanel) freshPanel.replaceWith(openPanel);
        else openPanel = null;
        if (openPanel) _upgradeOpenClipPanel(openPanel, ev);
      }
    }

    var oldPositions = {};
    if (mode === 'live' && !reducedMotion) {
      container.querySelectorAll('[data-eid]').forEach(function(node) {
        oldPositions[node.dataset.eid] = node.getBoundingClientRect().top;
      });
    }

    // Remove off-page rows, update revisions in place, and create missing rows.
    container.querySelectorAll('[data-eid]').forEach(function(el) {
      if (!page0Eids.has(el.dataset.eid)) el.remove();
    });
    var byId = {};
    container.querySelectorAll('[data-eid]').forEach(function(el) { byId[el.dataset.eid] = el; });
    var inserted = [];
    page0Items.forEach(function(ev) {
      var id = _eid(ev), node = byId[id];
      if (node) {
        _updateEventNode(node, ev);
        return;
      }
      var wrap = document.createElement('div');
      wrap.innerHTML = _eventHtml(ev, false);
      node = wrap.firstChild;
      node.dataset.eid = id;
      byId[id] = node;
      inserted.push({ node: node, ev: ev, id: id });
      container.appendChild(node);
    });

    // The accessible DOM order becomes canonical synchronously. No animation
    // callback participates in identity, insertion, merging, or ordering.
    _orderFeedDom(container, page0Items);

    var liveInsert = mode === 'live' && inserted.length === 1
      && _animationNewIds.has(inserted[0].id);
    inserted.forEach(function(item, index) {
      _shownFeedIds.add(item.id);
      if (reducedMotion) return;
      if (liveInsert) {
        item.node.classList.add('is-live-enter');
        if (item.ev.kind === 'td') item.node.classList.add('rz-td-enter');
        if (item.ev.mine) _dynFlashHero = true;
        _bigPlayFx(item.node, item.ev, container, true);
      } else if (mode === 'bulk') {
        item.node.classList.add('is-bulk-enter');
        item.node.style.setProperty('--rz-reveal-delay', Math.min(index * 25, 200) + 'ms');
      }
    });

    if (liveInsert && !reducedMotion) {
      requestAnimationFrame(function() {
        container.querySelectorAll('[data-eid]').forEach(function(node) {
          if (!(node.dataset.eid in oldPositions)) return;
          var delta = oldPositions[node.dataset.eid] - node.getBoundingClientRect().top;
          if (Math.abs(delta) <= 0.5) return;
          node.style.transition = 'none';
          node.style.transform = 'translateY(' + delta + 'px)';
          node.classList.add('is-layout-moving');
          requestAnimationFrame(function() {
            node.style.transition = '';
            node.style.transform = '';
          });
        });
      });
    }

    _shownFeedIdsByScope[_scope] = new Set(_shownFeedIds);
    _animationMode = 'none';
    _animationNewIds = new Set();

    // Prune to page size
    var items = container.querySelectorAll('[data-eid]');
    for (var i = _PAGE_SIZE; i < items.length; i++) items[i].remove();

    _renderPagination(totalPages);
    _wireOpenClipPanels();

    // Live feed header
    var hdr = document.getElementById('rz-feed-hdr');
    if (hdr) {
      var totalEvts = list.length;
      var liveNow = _anyLive();
      var statusText = totalEvts
        ? (liveNow
          ? '<span class="rz-fh-dot"></span><span class="rz-fh-text">Live · <b>' + totalEvts + '</b> ' + (totalEvts === 1 ? 'play' : 'plays') + '</span>'
          : '<span class="rz-fh-text"><b>' + totalEvts + '</b> ' + (totalEvts === 1 ? 'play' : 'plays') + ' · Final</span>')
        : '';
      hdr.innerHTML = '<div class="rz-feed-hdr-left">' + statusText + '</div>'
        + (_pendingNewPlays ? '<button type="button" class="rz-new-plays" id="rz-new-plays">' + _pendingNewPlays + ' new play' + (_pendingNewPlays === 1 ? '' : 's') + '</button>' : '');
      var newest = hdr.querySelector('#rz-new-plays');
      if (newest) newest.addEventListener('click', function() {
        _pendingNewPlays = 0;
        var first = container.querySelector('[data-eid]');
        if (first && first.scrollIntoView) first.scrollIntoView({behavior: 'smooth', block: 'start'});
        _syncFeed();
      });
    }

    // Click handlers now managed by root event delegation
  }

  function _renderPagination(totalPages) {
    var el = document.getElementById('rz-feed-pagination');
    if (!el) return;
    if (totalPages <= 1) { el.innerHTML = ''; return; }
    var prevDis = _feedPage <= 0;
    var nextDis  = _feedPage >= totalPages - 1;
    el.innerHTML =
      '<button class="rz-page-btn' + (prevDis ? ' disabled' : '') + '" id="rz-page-prev"' + (prevDis ? ' disabled' : '') + '>← Prev</button>'
      + '<span class="rz-page-info">' + (_feedPage + 1) + ' / ' + totalPages + '</span>'
      + '<button class="rz-page-btn' + (nextDis ? ' disabled' : '') + '" id="rz-page-next"' + (nextDis ? ' disabled' : '') + '>Next →</button>';
    var prevBtn = el.querySelector('#rz-page-prev');
    var nextBtn = el.querySelector('#rz-page-next');
    if (prevBtn && !prevDis) prevBtn.addEventListener('click', function() { _feedPage--; _syncFeed(); });
    if (nextBtn && !nextDis) nextBtn.addEventListener('click', function() { _feedPage++; _syncFeed(); });
  }

  // Wire the NFL game pills to the single canonical filter (`_filters.nfl`).
  // A full _render() repaints the Filter panel from the same state, so both
  // controls stay synchronized with no second selection state (§5, §23).
  function _wireGameStrip(scrollToSelected) {
    root.querySelectorAll('[data-nfl-gid]').forEach(function(btn) {
      btn.addEventListener('click', function() {
        var next = btn.dataset.nflGid || 'all';
        if (_filters.nfl === next) return; // re-tapping the selection is a no-op
        _filters.nfl = next;
        _nflTouched = true;
        if (_dir.on) {
          _dir.manualGid = next;
          _dir.pending = null;
          _dir.curDriveKey = next !== 'all' ? _dirDriveKey(next) : null;
          _dir.stayDriveKey = _dir.curDriveKey;
        }
        _filterOpen = false;
        _feedPage = 0;
        _render();
      });
    });
    // Prev/next arrows share the hero strip's scroll mechanism.
    var gScroller = root.querySelector('.rz-game-scroller');
    if (gScroller) {
      _wireStripScroll(gScroller, gScroller.querySelector('.rz-game-strip-scroll'),
        'game-arrow', '.rz-game-pill', _gameStripScroll, false);
    }
    if (scrollToSelected) {
      var sel = root.querySelector('.rz-game-pill.is-selected:not(.rz-game-pill-all)');
      if (sel && sel.scrollIntoView) {
        try { sel.scrollIntoView({ inline: 'nearest', block: 'nearest' }); }
        catch (_) { /* older browsers: leave scroll as-is */ }
      }
    }
  }

  function _wireHeroCards() {
    root.querySelectorAll('[data-heromid]').forEach(function(el) {
      // Keyboard activation for the (role=button) matchup cards.
      el.addEventListener('keydown', function(e) {
        if (e.key === 'Enter' || e.key === ' ' || e.key === 'Spacebar') {
          e.preventDefault();
          el.click();
        }
      });
      el.addEventListener('click', function() {
        var mid = el.dataset.heromid;
        // Compact header: the score strips are a pure toggle -- tapping
        // a strip selects that matchup, tapping the already-selected
        // strip clears the selection. There is no expansion step.
        if (el.classList.contains('rz-mc-strip')) {
          // Tapping the already-selected strip card clears the selection
          // (the same clear the filter chip's data-clear-hero handler
          // performs); tapping any other strip card selects it.
          if (_heroMid === mid) {
            _heroMid = null;
            _heroTouched = true;
            _savePrefs();
            _feedPage = 0;
            _render();
            return;
          }
          _heroMid = mid;
          _heroTouched = true;
          _savePrefs();
          _feedPage = 0;
          _render();
          return;
        }
        var prevMid = _heroMid;
        var order = [];
        root.querySelectorAll('[data-heromid]').forEach(function(c) { order.push(c.dataset.heromid); });
        var oldIdx = order.indexOf(prevMid || '');
        var newIdx = order.indexOf(mid);
        if (prevMid === null) {
          _slideDir = 'from-right';
        } else if (prevMid === mid) {
          _slideDir = 'from-left';
        } else if (oldIdx >= 0 && newIdx >= 0) {
          _slideDir = newIdx > oldIdx ? 'from-right' : 'from-left';
        } else {
          _slideDir = 'from-right';
        }
        _heroMid = prevMid === mid ? null : mid;
        _heroTouched = true;
        _savePrefs();
        _feedPage = 0;
        _render();
      });
    });
  }

  // ── Shared strip scrolling (hero matchup strip + NFL game strip) ──────
  // One mechanism for every horizontal strip: prev/next arrows that hide
  // at the ends, edge fades, and clicks that scroll to an explicit target.
  // The target is the destination item's snapped position (its offsetLeft
  // minus the row's left gutter padding, clamped to the scrollable range):
  // both rows set scroll-padding-inline to that same gutter, so the
  // computed target IS the item's scroll-snap position and the strip
  // comes to rest exactly on it.
  // applied with scrollTo: a relative scrollBy under scroll-snap proximity
  // could snap straight back to the item the viewer was already on, which
  // is why the arrows felt dead. Smoothness comes from the row's CSS
  // scroll-behavior alone. Each click also records its target in the
  // strip's scroll state, so a live poll that replaces the strip node
  // mid-animation restores the target instead of rolling the click back;
  // the state clears when the target is reached, when it expires, or when
  // the viewer scrolls manually (wheel / touch).
  var _STRIP_TARGET_TTL_MS = 10000;

  function _stripTargetLive(state) {
    return !!state && state.targetLeft != null
      && (Date.now() - state.at) < _STRIP_TARGET_TTL_MS;
  }

  // The scrollLeft a poll refresh should restore for a replaced strip:
  // the recorded arrow target while one is in flight, else the position
  // the strip had when the refresh started.
  function _stripRestoreLeft(state, prevScrollLeft) {
    return _stripTargetLive(state) ? state.targetLeft : prevScrollLeft;
  }

  // Apply a poll-restore position instantly. Both rows carry CSS
  // scroll-behavior:smooth, which would otherwise animate the restore
  // from 0 on the fresh node (a strip visibly re-scrolling on every
  // poll, and a later refresh able to capture the restore mid-flight).
  // An instant restore lands exactly on the recorded snap position, so
  // the scroll listener clears the target on arrival instead of en route.
  function _setStripScrollLeft(row, left) {
    if (!row) return;
    var prev = row.style.scrollBehavior;
    row.style.scrollBehavior = 'auto';
    row.scrollLeft = left;
    row.style.scrollBehavior = prev;
  }

  function _updateStripArrows(scroller, row, arrowAttr) {
    if (!scroller || !row) return;
    var maxScroll = row.scrollWidth - row.clientWidth;
    var overflow = maxScroll > 4;
    var x = row.scrollLeft;
    var leftBtn = scroller.querySelector('[data-' + arrowAttr + '="-1"]');
    var rightBtn = scroller.querySelector('[data-' + arrowAttr + '="1"]');
    var leftOff = !overflow || x <= 3;
    var rightOff = !overflow || x >= maxScroll - 3;
    if (leftBtn) { leftBtn.hidden = leftOff; leftBtn.classList.toggle('rz-arrow-off', leftOff); }
    if (rightBtn) { rightBtn.hidden = rightOff; rightBtn.classList.toggle('rz-arrow-off', rightOff); }
    scroller.classList.toggle('rz-fade-left', overflow && x > 2);
    scroller.classList.toggle('rz-fade-right', overflow && x < maxScroll - 2);
  }

  function _stripTargetFor(row, itemSelector, dir) {
    var items = row.querySelectorAll(itemSelector);
    if (!items.length) return null;
    var maxScroll = Math.max(0, row.scrollWidth - row.clientWidth);
    var gutter = parseFloat(window.getComputedStyle(row).paddingLeft) || 0;
    var x = row.scrollLeft;
    var target = null;
    items.forEach(function(item) {
      var pos = Math.min(Math.max(item.offsetLeft - gutter, 0), maxScroll);
      if (dir > 0 && pos > x + 3 && (target === null || pos < target)) target = pos;
      if (dir < 0 && pos < x - 3 && (target === null || pos > target)) target = pos;
    });
    if (target === null) target = dir > 0 ? maxScroll : 0;
    return target;
  }

  function _wireStripScroll(scroller, row, arrowAttr, itemSelector, state, withWheel) {
    if (!scroller || !row) return;
    function update() { _updateStripArrows(scroller, row, arrowAttr); }
    scroller.querySelectorAll('[data-' + arrowAttr + ']').forEach(function(btn) {
      btn.addEventListener('click', function() {
        var dir = parseInt(btn.getAttribute('data-' + arrowAttr), 10);
        var target = _stripTargetFor(row, itemSelector, dir);
        if (target === null) return;
        state.targetLeft = target;
        state.at = Date.now();
        row.scrollTo({ left: target });
      });
    });
    if (withWheel) {
      // Vertical mouse-wheel to horizontal scroll (desktop mice have no
      // h-scroll). A manual scroll supersedes any recorded arrow target.
      row.addEventListener('wheel', function(e) {
        if (Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return; // let native h-scroll pass
        var maxScroll = row.scrollWidth - row.clientWidth;
        if (maxScroll <= 4) return;
        if ((e.deltaY < 0 && row.scrollLeft <= 0) || (e.deltaY > 0 && row.scrollLeft >= maxScroll)) return;
        e.preventDefault();
        state.targetLeft = null;
        row.scrollLeft += e.deltaY;
        update();
      }, { passive: false });
    }
    row.addEventListener('touchstart', function() { state.targetLeft = null; }, { passive: true });
    row.addEventListener('scroll', function() {
      if (state.targetLeft != null && Math.abs(row.scrollLeft - state.targetLeft) <= 3) {
        state.targetLeft = null; // target reached
      }
      update();
    }, { passive: true });
    update();
  }

  // Toggle the hero-strip arrows + edge fades based on current scroll position.
  // Re-queries the live DOM each call so it is safe to bind to window resize
  // once (the strip node is replaced on every render).
  function _updateHeroArrows() {
    var scroller = root.querySelector('.rz-hero-scroller');
    if (!scroller) return;
    _updateStripArrows(scroller, scroller.querySelector('.rz-hero-cards-row'), 'hero-arrow');
  }

  function _updateGameArrows() {
    var scroller = root.querySelector('.rz-game-scroller');
    if (!scroller) return;
    _updateStripArrows(scroller, scroller.querySelector('.rz-game-strip-scroll'), 'game-arrow');
  }

  function _wireHeroScroll() {
    var scroller = root.querySelector('.rz-hero-scroller');
    if (!scroller) return;
    _wireStripScroll(scroller, scroller.querySelector('.rz-hero-cards-row'),
      'hero-arrow', '.rz-mc-strip, .rz-mc-hero', _heroStripScroll, true);
  }

  function _renderScopeToggle(row) {
    var canUser = _isDemo || (_state.viewer_roster_ids && _state.viewer_roster_ids.length) || window._isSignedIn;
    if (!canUser) return '';
    return (
      '<div class="rz-scope-toggle' + (row ? ' rz-scope-toggle-row' : '') + '">'
      + '<button class="rz-scope-btn' + (_scope === 'league' ? ' active' : '') + '" data-scope="league">This League</button>'
      + '<button class="rz-scope-btn' + (_scope === 'user'   ? ' active' : '') + '" data-scope="user">My Leagues</button>'
      + '</div>'
    );
  }

  var _activeTab = 'plays';

  function _playsScoreBarHtml() {
    var pair = _focusedPair();
    var myMatchup = pair ? pair.mine : null, opp = pair ? pair.opp : null;
    var mine = myMatchup;
    if (!mine || _loadingScope) return '';
    var myPts = parseFloat(mine.points || 0), oppPts = parseFloat(opp ? opp.points || 0 : 0);
    var winning = myPts >= oppPts, diff = Math.abs(myPts - oppPts).toFixed(1);
    var live = _matchupIsLive([myMatchup, opp]) || (!_heroMid && _anyLive());
    var meLabel = pair.isMine ? 'Me' : (_ownerName(mine.roster_id) || 'Team');
    var oppLabel = opp ? (_ownerName(opp.roster_id) || 'Opp') : 'Opp';
    return '<div class="rz-plays-scorebar">'
      + '<span class="rz-psb-me' + (winning ? ' lead' : '') + '">' + meLabel + '  ' + _fmt(myPts) + '</span>'
      + '<span class="rz-psb-sep">' + (live ? '<span class="rz-psb-live-dot"></span>' : '') + 'vs</span>'
      + '<span class="rz-psb-opp' + (!winning ? ' lead' : '') + '">' + oppLabel + '  ' + _fmt(oppPts) + '</span>'
      + (live ? '<span class="rz-psb-spread">' + (winning ? '+' : '-') + diff + '</span>' : '')
      + '</div>';
  }

  // ── Stale badge ────────────────────────────────────────────────────────────
  // The badge derives from the DATA's age (server collect clock), never from
  // whether the last poll happened to fail: one dropped request on a phone
  // must not brand healthy data stale, and a dead server collect must read
  // stale even while every poll "succeeds" with a 304. It is re-synced on
  // every poll resolution (200, 304, failure) and on every 1s tick, so it
  // appears the moment the data crosses the threshold and clears on the
  // first poll whose snapshot is fresh again.
  function _noteCollectAt(data) {
    var t = data && parseFloat(data.updated_at || 0);
    _lastCollectAt = (t > 0) ? t * 1000 : Date.now();
  }

  function _dataIsStale() {
    return _lastCollectAt != null && (Date.now() - _lastCollectAt) > _STALE_BADGE_MS;
  }

  function _syncStaleBadge() {
    if (!root || !root.querySelector) return;
    // The badge lives in the scope row's meta group (.rz-scope-meta),
    // the container that replaced the old header's right side.
    var meta = root.querySelector('.rz-scope-meta');
    if (!meta) return;
    var badge = meta.querySelector('.rz-data-stale');
    if (_dataIsStale()) {
      var staleText = 'Stale' + (_lastCollectAt ? ' · updated ' + new Date(_lastCollectAt).toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'}) : '');
      if (!badge) {
        badge = document.createElement('span');
        badge.className = 'rz-stale-badge rz-data-stale';
        var timerEl = document.getElementById('rz-timer');
        meta.insertBefore(badge, (timerEl && timerEl.parentNode === meta) ? timerEl : null);
      }
      if (badge.textContent !== staleText) badge.textContent = staleText;
    } else if (badge) {
      badge.remove();
    }
  }

  // Patch a mounted panel without replacing the panel itself. Hidden panels are
  // deliberately refreshed too, so opening a tab never reveals stale scores.
  function _patchPanel(selector, html) {
    var panel = root.querySelector(selector);
    if (!panel || panel.innerHTML === html) return;
    var active = document.activeElement, focusId = active && panel.contains(active) ? active.id : '';
    var sx = panel.scrollLeft, sy = panel.scrollTop;
    panel.innerHTML = html;
    panel.scrollLeft = sx; panel.scrollTop = sy;
    if (focusId) { var restored = panel.querySelector('#' + CSS.escape(focusId)); if (restored) restored.focus(); }
  }

  // While the box-score sheet is open, poll/stream DOM patches are
  // deferred (state still updates; only the paint waits): a re-render
  // behind the sheet can shift the locked page's layout, and the sheet
  // is modal -- the viewer cannot act on fresher numbers until it
  // closes. _closeBoxScore flushes exactly one catch-up patch. The
  // flags themselves are declared with the sheet's state below (the
  // box-score harness extracts that block standalone).
  function _boxSheetIsOpen() {
    return (typeof _boxSheetEls !== 'undefined' && !!_boxSheetEls);
  }

  function _partialUpdate() {
    if (_boxSheetIsOpen()) { _boxDeferredPatch = true; return; }
    _resetGameCache();
    _applySingleLiveDefault();
    // Update timer text
    var timerEl = document.getElementById('rz-timer');
    if (timerEl) { timerEl.textContent = _fmtTimer(_countdown); timerEl.classList.remove('rz-timer-refreshing'); }

    // Update status text without rebuilding header controls (the refresh button
    // may currently own keyboard focus).
    var liveChipEl = root.querySelector('.rz-live-chip, .rz-next-chip, .rz-final-chip');
    var meta = root.querySelector('.rz-scope-meta');
    if (meta) {
      var liveChipHtml = _statusChipHtml();
      var chipHost = document.createElement('div'); chipHost.innerHTML = liveChipHtml;
      var nextChip = chipHost.firstChild;
      if (liveChipEl && nextChip && liveChipEl.outerHTML !== nextChip.outerHTML) liveChipEl.replaceWith(nextChip);
      else if (!liveChipEl && nextChip) meta.insertBefore(nextChip, timerEl);
      else if (liveChipEl && !nextChip) liveChipEl.remove();
      // The stale badge follows the data's age, not the last poll's fate;
      // _syncStaleBadge targets .rz-data-stale specifically so it can never
      // rewrite or remove the separate "Scores delayed" scoreboard chip,
      // which shares the .rz-stale-badge styling.
      _syncStaleBadge();
      timerEl = document.getElementById('rz-timer');
      if (timerEl) { timerEl.textContent = _lastPollFailed ? '↻' : _fmtTimer(_countdown); timerEl.setAttribute('aria-label', 'Refresh ScoreZone data'); }
    }

    // Replace hero cards in-place and re-wire. Preserve the strip's horizontal
    // scroll position so a live poll doesn't yank the user back to the start.
    var heroChanged = false;
    var heroWrap = root.querySelector('.rz-hero-cards, .rz-no-matchup');
    if (heroWrap) {
      var prevRow = heroWrap.querySelector('.rz-hero-cards-row');
      var prevScrollLeft = prevRow ? prevRow.scrollLeft : 0;
      var tempDiv = document.createElement('div');
      tempDiv.innerHTML = _renderHeroCards();
      var newHero = tempDiv.firstChild;
      if (newHero && heroWrap.outerHTML !== newHero.outerHTML) {
        heroWrap.parentNode.replaceChild(newHero, heroWrap);
        heroChanged = true;
        var newRow = newHero.querySelector && newHero.querySelector('.rz-hero-cards-row');
        var heroRestore = _stripRestoreLeft(_heroStripScroll, prevScrollLeft);
        if (newRow && heroRestore) _setStripScrollLeft(newRow, heroRestore);
      }
    }
    if (heroChanged) { _wireHeroCards(); _wireHeroScroll(); }
    else _updateHeroArrows(); // data/layout updates can change overflow without replacing markup

    // Update filter chips (hero chip may change)
    var showFilters = (_activeTab === 'plays' || _activeTab === 'top');
    var chipBar = root.querySelector('.rz-chip-bar');
    if (chipBar && showFilters) {
      var chipsChanged = false;
      var tempDiv2 = document.createElement('div');
      tempDiv2.innerHTML = _renderFilterChips();
      var newChips = tempDiv2.firstChild;
      if (newChips && chipBar.outerHTML !== newChips.outerHTML) { chipBar.parentNode.replaceChild(newChips, chipBar); chipsChanged = true; }
      if (chipsChanged) {
      // Re-wire chip clear handlers. The My Team / Big Plays toggles are
      // NOT re-wired here: they live in the control row (never replaced by
      // this sync) and keep the single listener _render() bound; binding
      // them again here would double-toggle on one tap.
      root.querySelectorAll('[data-clear]').forEach(function(btn) {
        btn.addEventListener('click', function() { _filters[btn.dataset.clear] = 'all'; _feedPage = 0; _render(); });
      });
      root.querySelectorAll('[data-clear-hero]').forEach(function(el) {
        el.addEventListener('click', function() { _heroMid = null; _heroTouched = true; _savePrefs(); _feedPage = 0; _render(); });
      });
      root.querySelectorAll('[data-fk]').forEach(function(btn) {
        btn.addEventListener('click', function() { _filters[btn.dataset.fk] = btn.dataset.fv; _filterOpen = false; _feedPage = 0; _render(); });
      });
      var filterBtn = root.querySelector('#rz-filter-btn');
      if (filterBtn) filterBtn.addEventListener('click', function() { _filterOpen = !_filterOpen; _render(); });
      }
    }

    // Refresh the NFL game pill strip in place (scores/status update) without
    // moving its horizontal scroll position or yanking the page.
    var stripEl = root.querySelector('.rz-game-strip');
    if (stripEl && showFilters) {
      var prevScroll = 0;
      var prevScrollEl = stripEl.querySelector('.rz-game-strip-scroll');
      if (prevScrollEl) prevScroll = prevScrollEl.scrollLeft;
      var stripWrap = document.createElement('div');
      stripWrap.innerHTML = _renderGameStrip();
      var newStrip = stripWrap.firstChild;
      if (newStrip && stripEl.outerHTML !== newStrip.outerHTML) {
        stripEl.parentNode.replaceChild(newStrip, stripEl);
        var newScrollEl = newStrip.querySelector && newStrip.querySelector('.rz-game-strip-scroll');
        var gameRestore = _stripRestoreLeft(_gameStripScroll, prevScroll);
        if (newScrollEl && gameRestore) _setStripScrollLeft(newScrollEl, gameRestore);
        _wireGameStrip(false);
      } else if (!newStrip) {
        stripEl.remove();
      }
    }

    // Refresh NFL matchup scoreboard (score / clock / d&d / possession)
    var boardEl = root.querySelector('#rz-nfl-board');
    var boardHtml = showFilters ? _renderNflBoard() : '';
    // The board HTML string also carries trailing siblings (shared
    // renderer): the sticky bar, plus the Box score button when the
    // board rendered no field board to carry it (the button otherwise
    // rides inside the board's drive wrap and refreshes with the board
    // itself). The fallback renderer nests the button inside the board
    // instead, but the sticky bar is a sibling either way. Capture the
    // old siblings so they can be refreshed with the board -- otherwise
    // the bar's score / clock / drive would freeze between full renders.
    var sib1 = boardEl ? boardEl.nextElementSibling : null;
    // Director's board foot is a board sibling in the shared-renderer path
    // (nested inside the board in the fallback path, where it needs no
    // sibling handling). Capture it so it refreshes with the board instead
    // of going stale or shifting the button/bar sibling math.
    var oldFoot = (sib1 && sib1.classList.contains('rz-dir-foot')) ? sib1 : null;
    var sibBtn = oldFoot ? oldFoot.nextElementSibling : sib1;
    var oldBtn = (sibBtn && sibBtn.classList.contains('rz-boxscore-btn')) ? sibBtn : null;
    var sib2 = oldBtn ? oldBtn.nextElementSibling : sibBtn;
    var oldBar = (sib2 && sib2.classList.contains('rz-sticky-bar')) ? sib2 : null;
    if (boardHtml) {
      var boardWrap = document.createElement('div');
      boardWrap.innerHTML = boardHtml;
      var newBoard = boardWrap.firstChild;
      var newBtn = null, newBar = null, newFoot = null;
      for (var ci = 0; ci < boardWrap.children.length; ci++) {
        if (boardWrap.children[ci].classList.contains('rz-boxscore-btn')) newBtn = boardWrap.children[ci];
        if (boardWrap.children[ci].classList.contains('rz-sticky-bar')) newBar = boardWrap.children[ci];
        if (boardWrap.children[ci].classList.contains('rz-dir-foot')) newFoot = boardWrap.children[ci];
      }
      if (boardEl && newBoard) boardEl.parentNode.replaceChild(newBoard, boardEl);
      else if (newBoard) {
        var chipBar2 = root.querySelector('.rz-chip-bar');
        var anchor = chipBar2 && (chipBar2.nextElementSibling && chipBar2.nextElementSibling.classList.contains('rz-filter-panel')
          ? chipBar2.nextElementSibling : chipBar2);
        var panelsHost = root.querySelector('.rz-main-card');
        if (anchor && anchor.parentNode) anchor.parentNode.insertBefore(newBoard, anchor.nextSibling);
        else if (panelsHost) panelsHost.insertBefore(newBoard, panelsHost.firstChild);
      }
      if (newBoard && newBoard.parentNode) {
        var cursor = newBoard;
        if (newFoot) {
          if (oldFoot) oldFoot.replaceWith(newFoot);
          else cursor.parentNode.insertBefore(newFoot, cursor.nextSibling);
          cursor = newFoot;
        } else if (oldFoot) oldFoot.remove();
        if (newBtn) {
          if (oldBtn) oldBtn.replaceWith(newBtn);
          else cursor.parentNode.insertBefore(newBtn, cursor.nextSibling);
          cursor = newBtn;
        } else if (oldBtn) oldBtn.remove();
        if (newBar) {
          if (oldBar) oldBar.replaceWith(newBar);
          else cursor.parentNode.insertBefore(newBar, cursor.nextSibling);
        } else if (oldBar) oldBar.remove();
      }
    } else if (boardEl) {
      boardEl.remove();
      if (oldFoot) oldFoot.remove();
      if (oldBtn) oldBtn.remove();
      if (oldBar) oldBar.remove();
    }

    // Refresh every mounted fantasy view from the same accepted state. This
    // includes inactive tabs; tab switching is therefore a pure visibility change.
    var pairNow = _focusedPair();
    _patchPanel('#rz-panel-mine', _scope === 'user' ? _renderMyTeams() : _rosterCard(pairNow ? pairNow.mine : null));
    _patchPanel('#rz-panel-opp', _rosterCard(pairNow ? pairNow.opp : null));
    _patchPanel('#rz-panel-top', _renderTopPerformers());
    var playsPanel = root.querySelector('#rz-panel-plays');
    if (playsPanel) {
      var oldBar = playsPanel.querySelector('.rz-plays-scorebar');
      var barHost = document.createElement('div'); barHost.innerHTML = _playsScoreBarHtml();
      var nextBar = barHost.firstChild;
      if (oldBar && nextBar && oldBar.outerHTML !== nextBar.outerHTML) oldBar.replaceWith(nextBar);
      else if (!oldBar && nextBar) playsPanel.appendChild(nextBar);
      else if (oldBar && !nextBar) oldBar.remove();
    }

    // Sync feed (live-patches page 0)
    _syncFeed();
    _bindStickyBar();
    if (typeof _dirAfterRender === 'function') _dirAfterRender();
  }

  function _tabsFor() {
    return _scope === 'user'
      ? [{ key: 'plays', label: 'Plays' }, { key: 'mine', label: 'My Teams' }, { key: 'top', label: 'Top' }]
      : [{ key: 'plays', label: 'Plays' }, { key: 'mine', label: 'My Team' }, { key: 'opp', label: 'Opp' }, { key: 'top', label: 'Top' }];
  }

  var _ALERT_TYPE_LABEL = {
    TD: 'TD', OPPONENT_TD: 'OPP TD', INJURY: 'INJURY',
    LEAD_CHANGE: 'LEAD', MILESTONE: 'MILESTONE'
  };
  function _historyPanelHtml() {
    if (!_notifHistory.length) return '';
    var rows = _notifHistory.map(function(h) {
      var d = new Date(h.ts);
      var timeStr = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      var ptsStr = h.pts > 0 ? '+' + _fmt(h.pts) + ' pts' : '';
      var type = h.type || (h.kind === 'td' ? 'TD' : '');
      var kindCls = (type === 'TD') ? ' td'
                  : (type === 'OPPONENT_TD') ? ' opp'
                  : (type === 'INJURY') ? ' injury'
                  : (type === 'LEAD_CHANGE') ? ' score'
                  : (type === 'MILESTONE') ? ' milestone' : '';
      var typeLabel = _ALERT_TYPE_LABEL[type] || '';
      var ctx = h.league ? ' · ' + h.league : '';
      var badge = typeLabel ? '<span class="rz-hist-type">' + typeLabel + '</span>' : '';
      return '<div class="rz-hist-row' + kindCls + '">'
        + '<span class="rz-hist-time">' + timeStr + '</span>'
        + badge
        + '<span class="rz-hist-desc">' + (h.name ? h.name + ' – ' : '') + h.desc + ctx + '</span>'
        + (ptsStr ? '<span class="rz-hist-pts">' + ptsStr + '</span>' : '')
        + '</div>';
    }).join('');
    return '<div class="rz-hist-overlay" id="rz-hist-overlay">'
      + '<div class="rz-hist-panel">'
      + '<div class="rz-hist-hdr"><span>ScoreZone Alerts</span>'
      + '<button class="rz-hist-clear" id="rz-hist-clear">Clear</button>'
      + '<button class="rz-hist-close" id="rz-hist-close">✕</button>'
      + '</div>'
      + '<div class="rz-hist-body">' + rows + '</div>'
      + '</div>'
      + '</div>';
  }

  // ── Full render ───────────────────────────────────────────────────────────────
  function _render() {
    if (_boxSheetIsOpen()) { _boxDeferredPatch = true; _boxDeferredRender = true; return; }
    _resetGameCache();
    _applySingleLiveDefault();
    var TABS = _tabsFor();
    if (!TABS.some(function(t) { return t.key === _activeTab; })) _activeTab = 'plays';

    var live = _anyLive();
    var idle = !_isDemo && !live && !_isGameDay();  // offseason / no games today
    var liveChip = _statusChipHtml();
    var demoPill = _isDemo ? '<span class="rz-demo-pill">DEMO</span>' : '';
    var showFilters = (_activeTab === 'plays' || _activeTab === 'top');

    var pair = _focusedPair();
    var myMatchup = pair ? pair.mine : null;
    var oppMatchup = pair ? pair.opp : null;

    var summary = _loadingScope
      ? (_scopeLoadError
        ? '<div class="rz-load-error" role="alert"><strong>Could not load ScoreZone</strong><span>Check your connection and try again.</span><div><button type="button" class="rz-page-btn" id="rz-load-retry">Retry</button>'
          + (_scope === 'user' ? '<button type="button" class="rz-page-btn" id="rz-load-league">This League</button>' : '') + '</div></div>'
        : _renderSkeletonHero())
      : _renderHeroCards();

    var minePanel = _scope === 'user' ? _renderMyTeams() : _rosterCard(myMatchup);

    // Pinned score bar for the Plays tab
    var playsScoreBar = _playsScoreBarHtml();

    var panels =
        '<div class="rz-panel' + (_activeTab === 'plays'  ? ' active' : '') + '" id="rz-panel-plays">' + _momentsRailHtml() + '<div class="rz-feed-hdr" id="rz-feed-hdr"></div><div id="rz-feed-list"></div><div id="rz-feed-pagination"></div>' + playsScoreBar + '</div>'
      + '<div class="rz-panel' + (_activeTab === 'mine'   ? ' active' : '') + '" id="rz-panel-mine">'   + minePanel              + '</div>'
      + (_scope === 'user' ? '' :
        '<div class="rz-panel' + (_activeTab === 'opp'    ? ' active' : '') + '" id="rz-panel-opp">'    + _rosterCard(oppMatchup) + '</div>')
      + '<div class="rz-panel' + (_activeTab === 'top'    ? ' active' : '') + '" id="rz-panel-top">'    + _renderTopPerformers()  + '</div>';

    var exitBtn  = _isDemo ? '<button class="rz-demo-exit" id="rz-demo-exit">Exit Demo</button>' : '';
    // The demo used to live in the nav; now it is linked from the idle header
    // so it stays discoverable without occupying a permanent nav slot.
    var demoLink = (idle && !_isDemo)
      ? '<a class="rz-demo-link" href="' + location.pathname + '?demo=1">Try the demo</a>' : '';
    var staleChip = _dataIsStale() ? '<span class="rz-stale-badge rz-data-stale">Stale' + (_lastCollectAt ? ' · updated ' + new Date(_lastCollectAt).toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'}) : '') + '</span>' : '';
    // ESPN scoreboard degradation surfaced by the server (scoreboard_status:
    // "stale"/"failed"). Some games may be missing live scores; say so in the
    // header instead of degrading silently.
    var sbChip = (_state.scoreboard_status === 'stale' || _state.scoreboard_status === 'failed')
      ? '<span class="rz-stale-badge" title="ESPN scoreboard unavailable; some games may show delayed scores.">Scores delayed</span>' : '';
    // Borrow the real site dark mode for this view (no scoped class):
    // the Appearance control lives in the Settings popover now; the
    // borrow syncs from the same rzLiveDark preference it always used.
    _syncLiveDark(live);
    if (!_dynEntered) {
      _dynEntered = true;
      root.classList.add('rz-theme-fade');
      setTimeout(function() { root.classList.remove('rz-theme-fade'); }, 420);
    }
    // Show the CTA based on REAL push readiness, not merely whether permission
    // was requested. 'granted' (subscribed) shows nothing; a browser-level
    // block shows a useful disabled state instead of silently doing nothing.
    var notifCta = '';
    var _ps = _pushState;
    if (!('Notification' in window)) {
      notifCta = '';
    } else if (_ps === 'denied') {
      notifCta = !_notifDismissed()
        ? '<div class="rz-notif-cta is-blocked" id="rz-notif-cta"><span>TD alerts are blocked. Enable notifications for this site in your browser settings.</span><button class="rz-notif-cta-x" id="rz-notif-dismiss">✕</button></div>'
        : '';
    } else if (_ps === 'granted') {
      notifCta = '';  // permission + live subscription: alerts enabled
    } else if (_ps === 'default' || _ps === 'granted-unsubscribed'
               || (_ps === null && Notification.permission === 'default')) {
      notifCta = !_notifDismissed()
        ? '<div class="rz-notif-cta" id="rz-notif-cta"><span>Enable TD alerts</span><button class="rz-notif-cta-btn" id="rz-notif-enable">Enable</button><button class="rz-notif-cta-x" id="rz-notif-dismiss">✕</button></div>'
        : '';
    }
    // No Bar (Kaedon, 2026-12-24): there is no .rz-header title bar
    // (the site nav above already carries the BR Fantasy Football
    // brand, so the second BR title was pure height). Everything the
    // header showed folds into the scope row: the league toggle on the
    // left, and a meta group on the right carrying the week chip, the
    // demo pill / exit / link, the stale badge, the delayed-scores chip
    // and the live chip. _syncStaleBadge and _partialUpdate retarget
    // .rz-scope-meta for their in-place chip updates.
    var scopeRow =
        '<div class="rz-scope-row">'
      + _renderScopeToggle(true)
      + '<div class="rz-scope-meta"><span class="rz-brand-week">Wk ' + (_state.week || '') + '</span>' + demoPill + exitBtn + demoLink + staleChip + sbChip + liveChip + '</div>'
      + '</div>';
    root.innerHTML =
      notifCta
      + '<div class="rz-content">'
      + scopeRow
      + summary
      + _dirControlHtml()
      + _onDeckHtml()
      + '<div class="rz-main-card">'
      + (showFilters ? _renderGameStrip() : '')
      + '<div class="rz-dir-banner-anchor"><div class="rz-dir-banner" id="rz-dir-banner" aria-live="polite"></div></div>'
      + (showFilters ? _renderNflBoard() : '')
      + panels
      + '<div class="rz-dir-log" id="rz-dir-log" style="display:none"></div>'
      + '</div>'
      + '</div>'
      + '<p class="rz-source-note" style="margin:12px 16px 0;font-size:11px;color:var(--text-muted);">Live scores and player lines use Sleeper ids plus ESPN box scores. Cross-league “My Leagues” follows your signed-in portfolio.</p>'
      + (_historyOpen ? _historyPanelHtml() : '');

    _syncFeed();
    _dynAfterRender();
    if (typeof _dirAfterRender === 'function') _dirAfterRender();

    // Settings popover (rebuilt each render). The toggle handler is bound
    // directly on the button and there is NO document-level outside-tap
    // closer: dismissal happens only via the popover's own backdrop
    // element or a second tap on the button, so the opening tap can
    // never dismiss the popover in the same event (the mock's dead
    // Filters button bug). Moments rail cards need no per-render wiring:
    // the root click delegation owns them (_toggleRailCard).
    var setBtn = root.querySelector('#rz-settings-btn');
    if (setBtn) setBtn.addEventListener('click', function() {
      _settingsOpen = !_settingsOpen;
      _render();
    });
    var setBackdrop = root.querySelector('#rz-set-backdrop');
    if (setBackdrop) setBackdrop.addEventListener('click', function() {
      _settingsOpen = false;
      _render();
    });
    // Appearance (Dark / Light) from the popover: writes the same
    // ScoreZone preference the old header Dark pill wrote, then
    // reconciles the borrow. When the user's own global theme is dark
    // the page stays dark either way (ScoreZone never overrides it);
    // the pref still records the choice for light-mode visits.
    root.querySelectorAll('[data-appearance]').forEach(function(btn) {
      btn.addEventListener('click', function() {
        var on = btn.getAttribute('data-appearance') === 'dark';
        try { localStorage.setItem('rzLiveDark', on ? '1' : '0'); } catch (e) {}
        _syncLiveDark(live);
        _render();
      });
    });
    // Sync sticky header top to actual nav height (prevents overlap on scroll)
    var topNav = document.querySelector('.top-nav');
    if (topNav) {
      var navH = Math.ceil(topNav.getBoundingClientRect().height);
      if (navH > 0) document.documentElement.style.setProperty('--rz-nav-h', navH + 'px');
    }
    _bindStickyBar();
    // A clip restored grown by key renders mid-row; align it to the
    // rail's left edge (the row is at final size here, so one scroll
    // lands it -- the same end state _pinRailCardLeft produces).
    var grownCard = root.querySelector('.rz-moment-card.is-grown');
    if (grownCard && grownCard.parentElement) {
      var railEl = grownCard.parentElement;
      railEl.scrollLeft += Math.round(
        grownCard.getBoundingClientRect().left - railEl.getBoundingClientRect().left);
    }

    // Slide animation when hero card selection changes
    if (_slideDir !== 'none') {
      var mc = root.querySelector('.rz-main-card');
      if (mc) {
        mc.classList.add('rz-slide-' + _slideDir);
        var _sd = _slideDir;
        setTimeout(function() { if (mc) mc.classList.remove('rz-slide-' + _sd); }, 300);
      }
      _slideDir = 'none';
    }

    var myTeamToggle = root.querySelector('#rz-myteam-btn');
    if (myTeamToggle) {
      myTeamToggle.addEventListener('click', function() {
        _myTeamOnly = !_myTeamOnly;
        _savePrefs();
        _feedPage = 0;
        _render();
      });
    }
    var bigToggle = root.querySelector('#rz-bigplays-btn');
    if (bigToggle) {
      bigToggle.addEventListener('click', function() {
        _bigPlaysOnly = !_bigPlaysOnly;
        _savePrefs();
        _feedPage = 0;
        _render();
      });
    }

    root.querySelectorAll('.rz-scope-btn').forEach(function(btn) {
      btn.addEventListener('click', function() {
        if (btn.dataset.scope === _scope) return;
        // The underlying NFL PBP does not change between scopes. Preserve an
        // already-loaded league feed as a provisional view while the portfolio
        // stream discovers any additional players from the viewer's leagues.
        var carryFeed = _scope === 'league' && btn.dataset.scope === 'user' && _feed.length
          ? _chronoSort(_feed)
          : null;
        _saveScopeRuntime(_scope); // freeze this scope's canonical PBP first
        _streamGen++; // abort any in-flight My Leagues stream / poll from a prior switch
        _cancelInflight('scope-switch'); // and actually abort the in-flight request/reader
        _streaming = false;
        _mlNames = []; _mlLoaded = null; _mlFailed = null;
        _scope = btn.dataset.scope;
        _loadingPlays = _scope === 'user' && !carryFeed;
        _scopeJustSwitched = true;
        _animationMode = 'bulk';
        _animationNewIds = new Set();
        _filters = { nfl: 'all', rostered: 'all', pos: 'all', stat: 'all' };
        _nflTouched = false; // new scope gets a fresh single-live default decision
        _fbMountGid = null; // the board remounts under the new scope
        _shownFeedIds = new Set(_shownFeedIdsByScope[_scope] || []);
        _filterOpen = false;
        _myTeamOnly = false;
        _bigPlaysOnly = false;
        _heroMid = null;
        _heroTouched = false; // restore prefs for the newly selected scope
        _loadPrefs();
        _feedPage = 0;
        _countdown = 1;
        // Prefer the last-good payload for this scope so a late My Leagues
        // response cannot flash ESPN/portfolio names under This League.
        var cached = _scopeCache[_scope];
        if (cached) {
          _setState(cached);
          _loadingScope = false;
          // Restore cards + canonical Plays immediately, then refresh in the background.
          if (!_restoreScopeRuntime(_scope, cached)) {
            _feed = [];
            _resetFeedSnapshots();
            _hydrateFeed(cached);
            _shownFeedIds = new Set(_feed.map(_eid));
          }
          _loadingPlays = false;
          _applyDefaultHero();
        } else {
          // Show skeleton cards until this scope's (often multi-league) data lands.
          _resetFeedSnapshots();
          // Keep shared NFL plays visible during a league → portfolio switch.
          // End-of-stream hydration replaces this provisional feed atomically.
          _feed = carryFeed || [];
          _loadingScope = true;
        }
        _syncScopeUrl();
        _render();
        // My Leagues streams a card at a time; This League is a single fetch.
        if (_scope === 'user') _refreshUserStream();
        else _refresh();
      });
    });
    root.querySelectorAll('.rz-tab-btn').forEach(function(btn) {
      btn.addEventListener('click', function() {
        _activeTab = btn.dataset.tab;
        _animationMode = 'none';
        if (_activeTab === 'plays') _unreadCount = 0;
        _render();
      });
    });
    var filterBtn = root.querySelector('#rz-filter-btn');
    if (filterBtn) filterBtn.addEventListener('click', function() {
      _animationMode = 'none';
      _filterOpen = !_filterOpen;
      _render();
    });
    root.querySelectorAll('[data-fk]').forEach(function(btn) {
      btn.addEventListener('click', function() {
        _animationMode = 'bulk';
        _filters[btn.dataset.fk] = btn.dataset.fv;
        _filterOpen = false;
        _feedPage = 0;
        _render();
      });
    });
    root.querySelectorAll('[data-clear]').forEach(function(chip) {
      chip.addEventListener('click', function() {
        _filters[chip.dataset.clear] = 'all';
        _feedPage = 0;
        _render();
      });
    });
    root.querySelectorAll('[data-clear-hero]').forEach(function(el) {
      el.addEventListener('click', function() { _heroMid = null; _heroTouched = true; _savePrefs(); _feedPage = 0; _render(); });
    });
    // No data-clear-myteam / data-clear-big wiring: those chips no longer
    // render. My Team / Big Plays clear by tapping their toggle buttons.
    var exitDemo = root.querySelector('#rz-demo-exit');
    if (exitDemo) exitDemo.addEventListener('click', function() { window.location.href = window.location.pathname; });
    var loadRetry = root.querySelector('#rz-load-retry');
    if (loadRetry) loadRetry.addEventListener('click', function() { _scopeLoadError = null; _render(); _scope === 'user' ? _refreshUserStream() : _refresh(); });
    var loadLeague = root.querySelector('#rz-load-league');
    if (loadLeague) loadLeague.addEventListener('click', function() { var b=root.querySelector('[data-scope="league"]'); if (b) b.click(); });

    var notifEnable = root.querySelector('#rz-notif-enable');
    if (notifEnable) notifEnable.addEventListener('click', function() {
      // Run the FULL device-push flow: permission → service worker →
      // PushSubscription (create/reuse) → persist to push_subscriptions. Only
      // treat alerts as enabled when the browser actually GRANTED permission and
      // a subscription was registered -- never merely because the prompt
      // resolved (a dismissed or denied prompt must not fake an enabled state).
      var done = function(status) {
        _pushState = (status === 'granted') ? 'granted'
                   : (status === 'denied') ? 'denied'
                   : (status === 'unsupported') ? 'unsupported'
                   : (status === 'error') ? 'granted-unsubscribed'
                   : 'default';
        _render();
      };
      if (typeof window.brEnablePush === 'function') {
        window.brEnablePush().then(done).catch(function() { done('error'); });
      } else if ('Notification' in window) {
        // Fallback: at least request permission, but do not claim enabled unless
        // it was granted.
        Notification.requestPermission().then(function(p) { done(p); }).catch(function() { done('error'); });
      }
    });
    var notifDismiss = root.querySelector('#rz-notif-dismiss');
    if (notifDismiss) notifDismiss.addEventListener('click', function() {
      var key = _notifDismissKey();
      try { localStorage && localStorage.setItem(key, '1'); } catch (_) {}
      _render();
      if (typeof window.brUndoToast === 'function') {
        window.brUndoToast('TD alerts bar hidden for today.', function() {
          try { localStorage && localStorage.removeItem(key); } catch (_) {}
          _render();
        });
      }
    });

    var histBtn = root.querySelector('#rz-hist-btn');
    if (histBtn) histBtn.addEventListener('click', function() {
      _historyOpen = true;
      _render();
    });
    var histClose = document.getElementById('rz-hist-close');
    if (histClose) histClose.addEventListener('click', function() {
      _historyOpen = false;
      _render();
    });
    var histOverlay = document.getElementById('rz-hist-overlay');
    if (histOverlay) histOverlay.addEventListener('click', function(e) {
      if (e.target === histOverlay) { _historyOpen = false; _render(); }
    });
    var histClear = document.getElementById('rz-hist-clear');
    if (histClear) histClear.addEventListener('click', function() {
      _notifHistory = [];
      try { localStorage && localStorage.removeItem('rz-notif-history'); } catch (_) {}
      _historyOpen = false;
      _render();
    });

    _wireHeroCards();
    _wireHeroScroll();
    _wireGameStrip(true);
  }

  // ── Polling ───────────────────────────────────────────────────────────────────
  // Concise diagnostics: request duration, timeout/error reason, scope, and any
  // discarded obsolete response. Never logs credentials or personal data.
  function _rzLog(event, detail) {
    try {
      if (window.console && console.debug) console.debug('[scorezone] ' + event, detail || {});
    } catch (_) {}
  }

  // A request owns the screen only while it is the newest one in the current
  // scope generation and scope. Older/obsolete requests silently discard their
  // responses instead of clobbering fresher state.
  function _ownsScreen(seq, gen, scope) {
    return seq === _reqSeq && gen === _streamGen && scope === _scope;
  }
  // Cancel whatever request currently owns the network (stalled or active) so a
  // manual refresh or scope switch can start clean. Ownership-aware: it only
  // drops the shared _inflight handle -- it never clears another request's
  // streaming/loading flags.
  function _cancelInflight(reason) {
    var f = _inflight;
    _inflight = null;
    if (f && f.controller) { try { f.controller.abort(); } catch (_) {} }
    if (f) _rzLog('cancel', { seq: f.seq, scope: f.scope, reason: reason });
  }

  // Restore last-good data for the active scope after a failed / obsolete fetch.
  // Never clear the skeleton onto a foreign scope's payload (that is how My
  // Leagues ESPN names used to appear under This League). Ownership-aware.
  function _recoverScopeLoad(seq, gen, scope) {
    if (!_ownsScreen(seq, gen, scope)) return;
    _lastPollFailed = true;
    _loadingPlays = false;
    if (!_loadingScope) return;
    var cached = _scopeCache[scope];
    if (cached) {
      _setState(cached);
      _loadingScope = false;
      _render();
    } else {
      _scopeLoadError = true;
      _render();
    }
  }

  // Manual refresh (timer tap / resume): guaranteed to run. Cancels a stalled or
  // active poll/stream and starts a fresh request with immediate loading
  // feedback so a hung stream can never leave the button inert.
  function _manualRefresh() {
    if (_scope === 'user') return _refreshUserStream({ manual: true });
    return _refresh({ manual: true });
  }

  // Pull-to-refresh (PWA): the core controller in app.js calls
  // window.brPageRefresh() when a top-of-page pull passes its threshold.
  // The hook is exactly the proven manual-refresh path above (timer tap /
  // resume), returning its promise so the indicator can wait for the fetch
  // to settle. Soft-nav detach is handled the same way _refresh handles it:
  // a swapped-out ScoreZone drops the registration instead of refreshing a
  // dead page, so later pages never inherit this hook.
  function _ptrPageRefresh() {
    if (root.isConnected === false) {
      if (window.brPageRefresh === _ptrPageRefresh) delete window.brPageRefresh;
      return Promise.resolve();
    }
    return _manualRefresh();
  }
  window.brPageRefresh = _ptrPageRefresh;

  async function _refresh(opts) {
    opts = opts || {};
    // Soft-nav swapped this page out: the DOM this closure owns is detached,
    // so polling and stream refreshes must stop instead of fetching forever.
    if (root.isConnected === false) return;
    // Automatic polls defer to whatever request already owns the network so they
    // never pile up. A manual refresh preempts: it cancels the in-flight request
    // (and a possibly-stalled My Leagues stream) and starts clean.
    if (_streaming) {
      if (!opts.manual) return; // a stream owns the screen
      if (_scope === 'user') return _refreshUserStream({ manual: true });
      _cancelInflight('manual-preempt-stream');
      _streaming = false;
    }
    if (_inflight) {
      if (!opts.manual) return; // a request is already in flight
      _cancelInflight('manual-preempt');
    }

    // Capture ownership at start so a late poll cannot overwrite a newer request
    // (or the other scope) after the user flips scope tabs or taps refresh.
    var mySeq = ++_reqSeq;
    var myGen = _streamGen;
    var myScope = _scope;
    var startedAt = Date.now();
    var wasLoading = _loadingScope;
    // Live vs bulk animation keys off actual data freshness, not merely "a poll
    // ran": a run that only restored last-good must not fake live continuity.
    var wasContinuouslyActive = !wasLoading && !_scopeJustSwitched
      && !document.hidden
      && (_lastDataAt == null || Date.now() - _lastDataAt < Math.max(60000, _pollInterval() * 2500));

    var controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    _inflight = { seq: mySeq, gen: myGen, scope: myScope, controller: controller };
    if (opts.manual) _lastPollFailed = false; // optimistic; a failure re-sets it

    // The deadline stays armed through header receipt, body consumption AND JSON
    // parsing. Clearing it after fetch() returned headers (the old behavior) let
    // a slow/stalled body hang the request forever.
    var timedOut = false;
    var deadline = setTimeout(function() {
      timedOut = true;
      if (controller) { try { controller.abort(); } catch (_) {} }
    }, _RZ_FETCH_DEADLINE_MS);
    function _release() {
      clearTimeout(deadline);
      if (_inflight && _inflight.seq === mySeq) _inflight = null;
    }

    try {
      var parts = window.location.pathname.split('/');
      var apiBase = '/api/' + parts[1] + '/' + parts[2] + '/' + parts[3];
      var url = apiBase + '/scorezone-data?_cb=' + Date.now() + '&scope=' + myScope;
      if (_isDemo) { _demoT += 15; url += '&demo=1&t=' + _demoT; }

      // Conditional poll: send the last ETag so an unchanged server collect
      // answers 304 with no body (demo varies every tick, so skip it there).
      // typeof-guard: the var is module-level in production, but defensive
      // here keeps refresh working if it is ever undefined.
      var _fetchHeaders = {};
      var _prevEtag = (!_isDemo && typeof _rzEtagByScope !== 'undefined') ? _rzEtagByScope[myScope] : null;
      if (_prevEtag) _fetchHeaders['If-None-Match'] = _prevEtag;
      var resp = await fetch(url, { cache: 'no-store', signal: controller ? controller.signal : undefined, headers: _fetchHeaders });
      // Consume + parse the body under the SAME deadline before releasing it.
      var newData = null, parseErr = null;
      if (resp.ok && resp.status !== 304) { try { newData = await resp.json(); } catch (e) { parseErr = e; } }
      var _respEtag = null;
      try { _respEtag = resp.headers.get('ETag'); } catch (_) {}
      if (_respEtag && !_isDemo && typeof _rzEtagByScope !== 'undefined') _rzEtagByScope[myScope] = _respEtag;
      _release();

      // 304: server confirms our snapshot is current. Nothing to parse or
      // apply; just record freshness and reset the countdown.
      if (resp.status === 304) {
        // Only the current owner may touch state / controls. A superseded
        // request (newer poll, scope switch, or manual preempt) discards
        // silently, even for a 304.
        if (!_ownsScreen(mySeq, myGen, myScope)) {
          _rzLog('discard-obsolete', { scope: myScope, seq: mySeq, ms: Date.now() - startedAt });
          return;
        }
        _lastPollFailed = false;
        _scopeLoadError = null;
        _lastSuccessAt = Date.now();
        _lastDataAt = Date.now();
        _countdown = _pollInterval();
        // A 304 proves our snapshot is byte-identical to the server's, so
        // _lastCollectAt deliberately does NOT advance: if the server collect
        // itself has stalled, the data keeps aging and the badge must say so.
        // But the badge DOM must still be re-synced here -- this path returns
        // without _partialUpdate(), which is exactly how a badge raised by
        // one failed poll used to latch on through endless healthy 304s.
        _syncStaleBadge();
        // The field board's "Updating play" expiry (45s / 3 renders in
        // _rzFieldBoardHtml) is only evaluated when the board renders, and
        // a 304 normally renders nothing -- so during a feed stall (the
        // exact case the expiry exists for) the pill could sit far past
        // its bound until the collect finally changed. While a board is
        // mounted and any game still wears the lag treatment, re-run the
        // partial update from the unchanged state so the expiry gets its
        // renders; once every entry has expired this stops firing.
        var _pendReg = window._rzFbPend;
        if (_pendReg && root.querySelector('#rz-nfl-board')
            && Object.keys(_pendReg).some(function(k) { var e = _pendReg[k]; return e && !e.expired; })) {
          _partialUpdate();
        }
        _rzLog('refresh-304', { scope: myScope, ms: Date.now() - startedAt });
        return;
      }

      // Only the current owner may touch state / controls. A superseded request
      // (newer poll, scope switch, or manual preempt) discards silently.
      if (!_ownsScreen(mySeq, myGen, myScope)) {
        _rzLog('discard-obsolete', { scope: myScope, seq: mySeq, ms: Date.now() - startedAt });
        return;
      }
      if (!resp.ok || parseErr) {
        _rzLog('refresh-fail', { scope: myScope, ms: Date.now() - startedAt,
          reason: parseErr ? 'parse' : ('http-' + resp.status) });
        _lastSuccessAt = resp.ok ? Date.now() : _lastSuccessAt; // transport succeeded even if body was bad
        _recoverScopeLoad(mySeq, myGen, myScope);
        if (_ownsScreen(mySeq, myGen, myScope) && !_loadingScope) _partialUpdate();
        return;
      }
      // Server stamps scope; reject a mismatched payload even if ownership lined up.
      if (newData && newData.scope && newData.scope !== myScope) {
        _rzLog('discard-scope', { scope: myScope, got: newData.scope });
        return;
      }
      // A 200 that carries an error (e.g. portfolio_unavailable) is NOT a fresh
      // snapshot. Treat it like a failure: keep last-good data, flag stale.
      if (newData && newData.error) {
        _rzLog('refresh-error-payload', { scope: myScope, error: String(newData.error) });
        _lastSuccessAt = Date.now(); // the request itself completed
        _recoverScopeLoad(mySeq, myGen, myScope);
        if (_ownsScreen(mySeq, myGen, myScope) && !_loadingScope) _partialUpdate();
        return;
      }
      if (!_hasViewerIdentityFields(newData, myScope)) {
        _rzLog('refresh-no-identity', { scope: myScope });
        _lastSuccessAt = Date.now();
        _recoverScopeLoad(mySeq, myGen, myScope);
        if (_ownsScreen(mySeq, myGen, myScope) && !_loadingScope) _partialUpdate();
        return;
      }
      _lastPollFailed = false;
      _scopeLoadError = null;
      _lastSuccessAt = Date.now();
      _lastDataAt = Date.now(); // real upstream data applied
      _noteCollectAt(newData); // the badge ages the payload's collect clock
      _loadingScope = false;
      _loadingPlays = false;
      // Apply state before detect so owner/league labels read the new payload.
      _setState(newData);
      _scopeCache[myScope] = newData;
      // A backfill poll (the first-load catch-up) reconciles to the latest plays
      // as history, never as live events -- so a snapshot that was stale (e.g. a
      // service-worker-cached shell) can't fire a burst of TD alerts for plays
      // that already happened. Subsequent polls animate/alert normally.
      _detectChanges(newData, (!opts.backfill && wasContinuouslyActive) ? 'live' : 'bulk');
      if (typeof _dirEvaluate === 'function') _dirEvaluate();
      _seedPrevStats(newData);
      _saveScopeRuntime(myScope);
      // After a scope switch the first fetch backfills history silently; arm
      // alerts so only subsequent live polls beep/notify.
      _alertsArmed = true;
      _applyDefaultHero(); // no-op: Plays start unfiltered; hero focus is opt-in
      _countdown = _pollInterval();

      // Polling must not replace controls, focus, expanded panels, or scroll.
      // Full rendering is reserved for the initial/scope load.
      if (wasLoading) _render(); else _partialUpdate();
      _scopeJustSwitched = false;
      _rzLog('refresh-ok', { scope: myScope, ms: Date.now() - startedAt, live: _anyLive() });

      // Auto-refresh Live tab in player modal if it's currently visible
      var livePanelEl = document.getElementById('pm-panel-live');
      if (livePanelEl && livePanelEl.classList.contains('pm-panel-active') && window.__rzGetPlayerLive) {
        var pmBar = document.getElementById('pmTabBar');
        var pmPid = pmBar ? pmBar.dataset.pmPlayerId : null;
        if (pmPid) {
          livePanelEl.innerHTML = window.__rzGetPlayerLive(pmPid);
          window._rzSyncTabLive(livePanelEl);
        }
      }

      // Flash scores that changed
      if (_flashRids.size) {
        root.querySelectorAll('[data-score-rid]').forEach(function(el) {
          if (_flashRids.has(el.dataset.scoreRid)) {
            el.classList.remove('rz-score-flash');
            void el.offsetWidth; // reflow to restart animation
            el.classList.add('rz-score-flash');
          }
        });
        _flashRids.clear();
      }
    } catch (e) {
      _release();
      if (!_ownsScreen(mySeq, myGen, myScope)) return; // aborted by a newer request; not our problem
      _rzLog('refresh-catch', { scope: myScope, ms: Date.now() - startedAt,
        reason: timedOut ? 'deadline' : (e && e.name === 'AbortError' ? 'abort' : 'network') });
      _recoverScopeLoad(mySeq, myGen, myScope);
      if (_ownsScreen(mySeq, myGen, myScope) && !_loadingScope) _partialUpdate();
    }
  }

  // ── Progressive My Leagues load ────────────────────────────────────────────
  // Stream the viewer's leagues one card at a time (NDJSON from &stream=1) so
  // each populates as it lands instead of waiting for the whole portfolio.
  // Degrades to the aggregate _refresh() if streaming is unavailable, the
  // response isn't a stream (server fell back), or the stream errors midway.
  function _emptyUserState() {
    return {
      scope: 'user', week: _state.week, season: _state.season,
      platform: _state.platform, league_id: _state.league_id,
      games_today: _state.games_today,
      games: {},
      matchups: [], rosters: [], users: [], leagues: [],
      player_info: {}, scoring: {}, scoring_by_league: {}, pid_league: {},
      viewer_roster_id: '', viewer_roster_ids: []
    };
  }

  function _mergeLeagueSlice(base, s) {
    (s.matchups || []).forEach(function(m) { base.matchups.push(m); });
    (s.rosters  || []).forEach(function(r) { base.rosters.push(r); });
    (s.users    || []).forEach(function(u) {
      if (!base.users.some(function(x) { return x.user_id === u.user_id; })) base.users.push(u);
    });
    (s.leagues  || []).forEach(function(l) { base.leagues.push(l); });
    Object.assign(base.player_info, s.player_info || {});
    if (!base.games) base.games = {};
    Object.keys(s.games || {}).forEach(function(gid) {
      // First slice wins per game_id, mirroring the server aggregate
      // (_scorezone_fetch_user): the games row carries the server-computed
      // field_position_reliable the field board requires.
      if (gid && !Object.prototype.hasOwnProperty.call(base.games, gid)) {
        base.games[gid] = s.games[gid];
      }
    });
    Object.assign(base.scoring_by_league, s.scoring_by_league || {});
    Object.assign(base.pid_league, s.pid_league || {});
    if (!base.pbp_by_game) base.pbp_by_game = {};
    Object.keys(s.pbp_by_game || {}).forEach(function(gid) {
      var arr = base.pbp_by_game[gid] || (base.pbp_by_game[gid] = []);
      (s.pbp_by_game[gid] || []).forEach(function(p) { arr.push(p); });
    });
    if (!base.scoring || !Object.keys(base.scoring).length) base.scoring = s.scoring || base.scoring;
    if (s.viewer_roster_id) {
      base.viewer_roster_ids.push(s.viewer_roster_id);
      if (!base.viewer_roster_id) base.viewer_roster_id = s.viewer_roster_id;
    }
  }

  async function _refreshUserStream(opts) {
    opts = opts || {};
    // This stream owns the screen until the next scope switch. Bumping the gen
    // supersedes any prior stream (its read loop sees the mismatch and cancels);
    // claiming a fresh request seq lets ownership checks order it against polls.
    var myGen = ++_streamGen;
    var mySeq = ++_reqSeq;
    _cancelInflight('stream-start'); // abort any active poll / stalled prior stream
    _streaming = true;
    _mlFailed = new Set();
    var startedAt = Date.now();

    var parts = window.location.pathname.split('/');
    var apiBase = '/api/' + parts[1] + '/' + parts[2] + '/' + parts[3];
    var url = apiBase + '/scorezone-data?_cb=' + Date.now() + '&scope=user&stream=1';

    var controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    _inflight = { seq: mySeq, gen: myGen, scope: 'user', controller: controller };

    var reader = null;
    var stallReason = null;
    // Overall deadline AND inactivity timeout. Either aborts the fetch/reader so
    // a stream that never returns headers, or stalls between chunks, can never
    // pin _streaming true and freeze manual refresh + automatic polling.
    var overall = setTimeout(function() { _abortStream('deadline'); }, _RZ_STREAM_DEADLINE_MS);
    var idle = null;
    function _bumpIdle() {
      if (idle) clearTimeout(idle);
      idle = setTimeout(function() { _abortStream('inactivity'); }, _RZ_STREAM_IDLE_MS);
    }
    function _abortStream(reason) {
      stallReason = reason;
      if (controller) { try { controller.abort(); } catch (_) {} }
      if (reader) { try { reader.cancel(); } catch (_) {} }
    }
    // Ownership-aware teardown: only clear the shared streaming/inflight flags if
    // THIS stream still owns them. A superseding stream/switch must be left alone.
    function _finish() {
      clearTimeout(overall);
      if (idle) clearTimeout(idle);
      if (_streamGen === myGen && _scope === 'user') _streaming = false;
      if (_inflight && _inflight.seq === mySeq) _inflight = null;
    }

    _bumpIdle();
    var resp;
    try { resp = await fetch(url, { cache: 'no-store', signal: controller ? controller.signal : undefined }); }
    catch (e) {
      _finish();
      _rzLog('stream-fetch-fail', { ms: Date.now() - startedAt,
        reason: stallReason || (e && e.name === 'AbortError' ? 'abort' : 'network') });
      if (myGen !== _streamGen || _scope !== 'user') return; // superseded
      return _refresh({ manual: opts.manual }); // recover via the aggregate fetch
    }
    if (myGen !== _streamGen) { _finish(); return; } // superseded by a newer switch
    var ctype = (resp.headers.get('content-type') || '');
    // Server fell back to aggregate JSON (no portfolio / error) → use it directly.
    if (!resp.ok || !resp.body || ctype.indexOf('ndjson') < 0) {
      _finish();
      if (myGen !== _streamGen) return;
      return _refresh({ manual: opts.manual });
    }

    var base = _emptyUserState();
    _mlNames = []; _mlLoaded = new Set();
    reader = resp.body.getReader();
    var decoder = new TextDecoder();
    var buf = '', gotLeague = false;

    function _handle(obj) {
      if (myGen !== _streamGen) return; // a newer scope switch owns the screen now
      if (obj.type === 'meta') {
        base.week = obj.week; base.season = obj.season;
        if (obj.games_today != null) base.games_today = obj.games_today;
        _mlNames = (obj.leagues || []).map(function(l) { return l.name || 'League'; });
        _loadingScope = false;
        // Keep last-good portfolio cards on screen until the first slice lands.
        // Never write an empty shell into _scopeCache.user (that poisoned switches).
        if (!(_state.matchups && _state.matchups.length)) {
          _setState(base);
        }
        _render();
      } else if (obj.type === 'league') {
        if (!obj.empty) { _mergeLeagueSlice(base, obj); gotLeague = true; }
        else if (obj.index != null) { (_mlFailed = _mlFailed || new Set()).add(obj.index); }
        if (obj.index != null) _mlLoaded.add(obj.index);
        // If a prior portfolio is already on screen, keep it until stream end so
        // cards don't collapse to the first arriving league.
        var keepCache = _scopeCache.user && (_scopeCache.user.matchups || []).length;
        if (!keepCache) {
          _setState(base);
          _seedMilestones(base); _seedInjuries(base); _seedLeaders(base);
          (base.matchups || []).forEach(function(m) { _prevMatchupPts[String(m.roster_id)] = parseFloat(m.points || 0); });
        }
        _render();
      } else if (obj.type === 'watchlist') {
        // Director Follow delta: watchlist players rostered nowhere in the
        // portfolio, with their real games. Merge like a slice so Follow
        // mode can score their games; Director meta must not stay cached.
        Object.assign(base.player_info, obj.player_info || {});
        if (!base.games) base.games = {};
        Object.assign(base.games, obj.games || {});
        var keepCache2 = _scopeCache.user && (_scopeCache.user.matchups || []).length;
        if (!keepCache2) _setState(base);
        if (typeof _dir !== 'undefined') { _dir.metaStamp = null; }
        _render();
      }
    }

    try {
      while (true) {
        var chunk = await reader.read();
        if (myGen !== _streamGen) { try { reader.cancel(); } catch (_) {} _finish(); return; }
        if (chunk.done) break;
        _bumpIdle(); // progress → reset the inactivity timer
        buf += decoder.decode(chunk.value, { stream: true });
        var lines = buf.split('\n');
        buf = lines.pop();
        for (var i = 0; i < lines.length; i++) {
          var line = lines[i].trim();
          if (!line) continue;
          var obj; try { obj = JSON.parse(line); } catch (_) { continue; }
          _handle(obj);
        }
      }
    } catch (e) {
      _mlNames = []; _mlLoaded = null;
      _finish();
      _rzLog('stream-read-fail', { ms: Date.now() - startedAt,
        reason: stallReason || (e && e.name === 'AbortError' ? 'abort' : 'network') });
      if (myGen === _streamGen && _scope === 'user') return _refresh({ manual: opts.manual });
      return;
    }

    // Stream completed normally.
    clearTimeout(overall);
    if (idle) clearTimeout(idle);
    if (myGen !== _streamGen) { _finish(); return; }
    if (!gotLeague) { _finish(); return _refresh({ manual: opts.manual }); }
    _setState(base);
    _scopeCache.user = base;
    if (typeof _dirEvaluate === 'function') _dirEvaluate();
    // Reconcile into restored canonical state; empty or partial slices cannot
    // wipe last-good real PBP and the existing keys still govern revisions.
    if (_scopeRuntime.user && _scopeRuntime.user.identity === _runtimeIdentity(base, 'user')) {
      _detectChanges(base, 'bulk');
      _seedPrevStats(base);
    } else {
      _feed = [];
      _shownFeedIds = new Set();
      _resetFeedSnapshots();
      _hydrateFeed(base);
      _shownFeedIds = new Set(_feed.map(_eid));
    }
    _saveScopeRuntime('user');
    _lastPollFailed = false;
    _scopeLoadError = null;
    _lastSuccessAt = Date.now();
    _lastDataAt = Date.now();
    _noteCollectAt(base);
    _loadingScope = false;
    _loadingPlays = false;
    _scopeJustSwitched = false;
    _countdown = _pollInterval();
    _finish(); // clear streaming/inflight before the final render reflects it
    _render();
    _rzLog('stream-ok', { leagues: _mlLoaded ? _mlLoaded.size : 0, ms: Date.now() - startedAt });
  }

  function _isGameDay() {
    if (_isDemo) return true;
    if (_anyLive()) return true; // already in progress -- always poll regardless of day/time
    // Server checks the week's schedule file for a game dated today.
    if (_state.games_today) return true;
    // Fallback: any player has a kickoff later today
    var now = Date.now() / 1000;
    var todayEnd = now - (now % 86400) + 86400; // midnight tonight UTC
    return Object.values(_state.player_info || {}).some(function(p) {
      var ep = parseFloat(p.game_time_epoch || 0);
      return ep > 0 && ep < todayEnd;
    });
  }

  // Age of the server-injected snapshot in ms, from its own updated_at clock.
  // Returns -1 when unknown (missing/zero) -- callers treat that as stale.
  function _snapshotAgeMs() {
    var t = _state && parseFloat(_state.updated_at || 0);
    if (!(t > 0)) return -1;
    return Date.now() - t * 1000;
  }

  // Visit reconcile: landing on ScoreZone (native load after another page, PWA
  // launch, or a service-worker-cached shell) re-syncs with the live API once,
  // right after first paint. Game days always reconcile -- plays may have
  // happened since the snapshot was generated. Off-days reconcile only when
  // the snapshot is stale, so a fresh server render costs zero extra requests.
  // Runs as backfill so already-played events never fire live alerts, and never
  // piles onto a poll/stream that already owns the network. Shows the thin
  // "updating" sync bar while the reconcile's network request is in flight so
  // the refresh is visible instead of silent.
  // Thin "updating" bar pinned to the viewport top while the visit reconcile
  // re-syncs. Created lazily on first use; harmless if the DOM isn't ready.
  var _syncBarEl = null;
  function _syncBar(on) {
    if (on) {
      if (!_syncBarEl) {
        _syncBarEl = document.createElement('div');
        _syncBarEl.className = 'rz-sync-bar';
        _syncBarEl.setAttribute('aria-hidden', 'true');
        document.body.appendChild(_syncBarEl);
      }
      void _syncBarEl.offsetWidth; // restart the creep animation on re-show
      _syncBarEl.classList.add('on');
    } else if (_syncBarEl) {
      _syncBarEl.classList.remove('on');
    }
  }
  function _visitReconcile() {
    if (_inflight || _streaming) return; // a poll or the user-scope stream already owns the feed
    var p;
    if (_isDemo) {
      p = _refresh();
    } else {
      var snapAge = _snapshotAgeMs();
      var stale = snapAge < 0 || snapAge > _VISIT_RECONCILE_STALE_MS;
      if (!_isGameDay() && !stale) return; // fresh off-day snapshot: nothing to do
      _rzLog('visit-reconcile', { gameDay: _isGameDay(), snapAgeMs: snapAge });
      p = (_scope === 'user') ? _refreshUserStream() : _refresh({ backfill: true }); // user stream always reconciles as bulk
    }
    _syncBar(true);
    if (p && typeof p.then === 'function') p.then(function() { _syncBar(false); }, function() { _syncBar(false); });
    else _syncBar(false);
  }

  function _nextGameEpoch() {
    var now = Date.now() / 1000;
    var earliest = Infinity;
    Object.values(_state.player_info || {}).forEach(function(p) {
      if (String(p.game_code || '0') !== '0') return;
      var ep = parseFloat(p.game_time_epoch || 0);
      if (ep > now && ep < earliest) earliest = ep;
    });
    return earliest === Infinity ? null : earliest;
  }

  function _pollInterval() {
    if (_isDemo) return 15;
    if (_anyLive()) return 8;
    var next = _nextGameEpoch();
    if (next) {
      var minsUntil = (next - Date.now() / 1000) / 60;
      if (minsUntil < 30) return 60;   // game kicking off soon
      if (minsUntil < 120) return 180; // within 2 hours → poll every 3 min
    }
    return 300; // no live games, nothing imminent → poll every 5 min
  }

  function _tick() {
    // Soft-nav swapped this page out: stop the 1s timer for good rather than
    // polling a detached page forever (and stacking one timer per visit).
    // Backstop for the detach observer: hand back a borrowed theme.
    if (root.isConnected === false) {
      _restoreBorrowedTheme();
      if (_timer) { clearInterval(_timer); _timer = null; }
      return;
    }
    if (_streaming) return; // hold the countdown/poll while a stream is loading cards
    // Offseason / non-game day: stay idle -- no countdown, no polling, no live
    // look. Checked first so the timer never ticks down when nothing is on.
    if (!_isDemo && !_isGameDay()) {
      _countdown = 3600;
      var elIdle = document.getElementById('rz-timer');
      if (elIdle && elIdle.textContent !== '-') elIdle.textContent = '-';
      return;
    }
    _countdown--;
    var el = document.getElementById('rz-timer');
    if (el) el.textContent = _fmtTimer(_countdown);
    _syncStaleBadge(); // data can cross the stale threshold between polls
    if (typeof _dirTick === 'function') _dirTick();
    if (_countdown <= 0) {
      // Never let an automatic poll pile onto an in-flight request; retry shortly.
      if (_inflight) { _countdown = 1; }
      else { _countdown = _pollInterval(); _refresh(); }
    }
  }

  document.addEventListener('click', function(e) {
    if (e.target && e.target.id === 'rz-timer') {
      var el = document.getElementById('rz-timer');
      if (el) { el.textContent = '↻'; el.classList.add('rz-timer-refreshing'); }
      // A timer tap is a user-initiated refresh press: it must show the
      // shared loading modal like the Refresh Data button, and settle
      // it from the manual refresh's outcome. (The resume/online path
      // below calls _manualRefresh directly and stays silent, as a
      // background refresh should.) The user-scope stream can stay
      // open indefinitely, so a hung wait is capped: the modal just
      // closes, mirroring pull-to-refresh's hung-hook behavior.
      var runManual = function () {
        var p = _manualRefresh();
        if (!window.brRefreshModal) return;
        window.brRefreshModal.show();
        var settled = false;
        var finish = function (failed) {
          if (settled) return; settled = true;
          if (failed || _lastPollFailed) window.brRefreshModal.fail(runManual);
          else window.brRefreshModal.succeed();
        };
        var cap = setTimeout(function () {
          if (settled) return; settled = true;
          window.brRefreshModal.hide();
        }, 15000);
        if (p && typeof p.then === 'function') {
          p.then(function () { clearTimeout(cap); finish(false); },
                 function () { clearTimeout(cap); finish(true); });
        } else { clearTimeout(cap); finish(false); }
      };
      runManual();
    }
  });

  // Resume promptly when the tab becomes visible again or the network returns,
  // without stacking duplicate timers/listeners. A single refresh (the stream
  // for My Leagues) re-syncs; the existing 1s _tick keeps the countdown honest.
  if (!_visListenersWired) {
    _visListenersWired = true;
    var _resumeIfStale = function() {
      if (document.hidden) return;
      if (_inflight || _streaming) return; // a request already owns the network; let it land
      if (!_isDemo && !_isGameDay()) return;
      // Skip a redundant refresh when data is already fresh and nothing failed.
      if (!_lastPollFailed && _lastDataAt != null
          && (Date.now() - _lastDataAt) < _pollInterval() * 1000) return;
      _rzLog('resume', { hidden: document.hidden });
      _manualRefresh();
    };
    document.addEventListener('visibilitychange', _resumeIfStale);
    window.addEventListener('online', _resumeIfStale);
    // BFCache restores (back/forward) don't reliably fire visibilitychange;
    // pageshow with persisted=true covers the return-to-ScoreZone case the same
    // way. The freshness + in-flight guards above dedupe the double fire.
    window.addEventListener('pageshow', function(e) { if (e && e.persisted) _resumeIfStale(); });
  }

  // Seed initial matchup points so first refresh doesn't trigger flash
  (_state.matchups || []).forEach(function(m) {
    _prevMatchupPts[String(m.roster_id)] = parseFloat(m.points || 0);
  });

  _loadPrefs();              // restore hero / My Team / Big Plays for this league+scope
  _dirLoadPrefs();           // restore Director on/mode for this league+scope
  _seedMilestones(_state);   // pre-mark already-crossed milestones (no retroactive events)
  _seedInjuries(_state);     // snapshot injuries so only changes fire later
  _seedLeaders(_state);      // snapshot leading rosters so lead-change events don't fire on load
  _detectChanges(_state, 'bulk'); // populate initial feed from empty _prevStats
  _seedPrevStats(_state);    // snapshot stat lines for the next poll diff
  _saveScopeRuntime(_scope); // initial real PBP is immediately restorable
  _alertsArmed = true;       // initial feed is backfill; only live polls alert after this
  _applyDefaultHero();       // no-op unless prefs restored a hero; focus stays opt-in by default
  // The page loaded with a server snapshot: seed data freshness from the
  // snapshot's own clock, not the boot time, so a stale snapshot served from
  // the service-worker page cache reads as stale everywhere downstream
  // (resume-on-visible guard, live/bulk heuristic, stale chip) instead of
  // masquerading as "just updated".
  if (_state && !_isShell && Object.keys(_state).length) {
    var _bootSnapAge = _snapshotAgeMs();
    _lastDataAt = _bootSnapAge >= 0 ? Date.now() - _bootSnapAge : Date.now();
    _lastSuccessAt = _lastDataAt;
    // Same clock for the stale badge: the snapshot's server collect time.
    var _bootCollect = parseFloat(_state.updated_at || 0);
    _lastCollectAt = _bootCollect > 0 ? _bootCollect * 1000 : _lastDataAt;
  }

  // An explicit Dark choice from a previous visit applies BEFORE the
  // first render, so the page never paints light and then cross-fades.
  // The default (no stored choice) waits for the first render to confirm
  // games are live, then borrows with the cross-fade.
  if (_liveDarkPref() === '1') _syncLiveDark(true);
  // Shell-first boot: paint the skeleton/loading state, not an empty board.
  if (_isShell) _loadingScope = true;
  _applyGameLink();          // ?game= deep link: focus that NFL game (no-op without one)
  _render();
  _refreshPushState();       // resolve real device-push readiness for the CTA
  if (_isShell) {
    // No snapshot was embedded: load the first payload now. Backfill
    // semantics, so plays that already happened land as history instead of
    // firing a burst of live alerts. A failure lands on the existing
    // load-error state with Retry (no last-good exists to restore).
    if (_scope === 'user') _refreshUserStream();
    else _refresh({ backfill: true });
  }
  // First load paints the server-injected snapshot immediately (never a blank
  // feed), then _visitReconcile pulls the latest right after paint instead of
  // waiting out the first poll interval. Canonical PBP dedupe means the
  // catch-up only adds genuinely newer plays, so nothing double-renders.
  // Off-days with a fresh snapshot skip it entirely: zero extra requests.
  // (Shell boots already have their fetch in flight, so this no-ops there.)
  setTimeout(_visitReconcile, 250);
  _timer = setInterval(_tick, 1000);
  // Re-evaluate hero-strip arrows when the viewport width changes.
  // ── Game box score sheet ──────────────────────────────────────────
  // Opened from the Box score button on the filtered-game board. Mounts on
  // document.body (outside #rz-root) so board re-renders on every poll never
  // destroy an open sheet. One fetch per open against
  // /api/player-team-boxscore, which returns both teams; the toggle only swaps
  // which side's tables render. Skill positions plus Kickers and Defense.
  var _boxSheet = null; // { gameId, team, data } | { gameId, error }
  var _boxSheetEls = null;
  // Poll/stream paints deferred while this sheet is open (set by the
  // gates at the top of _render/_partialUpdate, flushed by
  // _closeBoxScore). Declared here so the extracted sheet block the
  // box-score harness runs is self-contained.
  var _boxDeferredPatch = false;
  var _boxDeferredRender = false;
  // Per-session box-score cache keyed by game id, FINALS ONLY: a final's
  // numbers never change, so reopening a finished game reuses the fetched
  // sheet instead of refetching it. Live/scheduled games mutate per play
  // and deliberately keep the fetch-per-open behavior (including surfacing
  // fetch errors on reopen). Errors are never cached, so the sheet's retry
  // always refetches.
  var _boxCache = {}; // gameId -> data (status === 'final' payloads only)
  var _BOX_SKILL_POS = { QB: 'Quarterbacks', RB: 'Running backs', WR: 'Wide receivers', TE: 'Tight ends', K: 'Kickers', DEF: 'Defense' };

  function _boxStatusLine(d) {
    if (!d || d.started === false) return 'Not started';
    if (d.status === 'final') return 'Final';
    if (d.status === 'live') {
      var q = d.quarter ? 'Q' + d.quarter : '';
      var bits = [q, d.clock].filter(Boolean).join(' · ');
      return bits || 'Live';
    }
    return d.status || '';
  }

  // Team-stats comparison for the toggle's TEAM state: one shared table on
  // a fixed 40/20/40 grid, away value left, stat label centered, home value
  // right. Rows arrive shaped from the payload (key/label/kind + display
  // strings + numerics); counting rows also get a thin share bar inside
  // each value column, growing toward the center label.
  function _boxTeamStatsHtml(rows, away, home) {
    if (!rows.length) {
      return '<div class="rz-bs-empty"><p>No team stats yet.</p></div>';
    }
    var body = rows.map(function(r) {
      var aNum = (r.away_num === null || r.away_num === undefined) ? null : Number(r.away_num);
      var hNum = (r.home_num === null || r.home_num === undefined) ? null : Number(r.home_num);
      var lead = '';
      if (aNum !== null && hNum !== null && isFinite(aNum) && isFinite(hNum) && aNum !== hNum) {
        lead = (r.kind === 'lower' ? aNum < hNum : aNum > hNum) ? 'away' : 'home';
      }
      var hasBar = r.kind === 'counting' && aNum !== null && hNum !== null
        && isFinite(aNum) && isFinite(hNum) && (aNum + hNum) > 0;
      var html = '<tr' + (hasBar ? ' class="has-bar"' : '') + '>'
        + '<td class="rz-bs-teamcmp-val' + (lead === 'away' ? ' is-lead' : '') + '">'
        + (r.away === null || r.away === undefined || r.away === '' ? '–' : _esc(String(r.away))) + '</td>'
        + '<td class="rz-bs-teamcmp-lab">' + _esc(r.label || '') + '</td>'
        + '<td class="rz-bs-teamcmp-val' + (lead === 'home' ? ' is-lead' : '') + '">'
        + (r.home === null || r.home === undefined || r.home === '' ? '–' : _esc(String(r.home))) + '</td>'
        + '</tr>';
      if (hasBar) {
        var aShare = Math.round(aNum / (aNum + hNum) * 1000) / 10;
        var hShare = Math.round(hNum / (aNum + hNum) * 1000) / 10;
        html += '<tr class="rz-bs-teamcmp-bar">'
          + '<td><span class="rz-bs-teamcmp-track"><span class="rz-bs-teamcmp-fill rz-bs-teamcmp-fill-a'
          + (lead === 'away' ? ' is-lead' : '') + '" style="width:' + aShare + '%"></span></span></td>'
          + '<td></td>'
          + '<td><span class="rz-bs-teamcmp-track"><span class="rz-bs-teamcmp-fill rz-bs-teamcmp-fill-h'
          + (lead === 'home' ? ' is-lead' : '') + '" style="width:' + hShare + '%"></span></span></td>'
          + '</tr>';
      }
      return html;
    }).join('');
    return '<div class="rz-bs-tscroll"><table class="rz-bs-table rz-bs-teamcmp">'
      + '<colgroup><col class="rz-bs-col-val"><col class="rz-bs-col-lab"><col class="rz-bs-col-val"></colgroup>'
      + '<thead><tr><th scope="col" class="rz-bs-teamcmp-away">' + _esc(away.team || '') + '</th>'
      + '<th scope="col"><span class="rz-sr">Stat</span></th>'
      + '<th scope="col" class="rz-bs-teamcmp-home">' + _esc(home.team || '') + '</th></tr></thead>'
      + '<tbody>' + body + '</tbody></table></div>';
  }

  // options.showPlayerStatsNote === false renders the section line as
  // plain "Player stats" (the Matchups game sheet's ruling for its Stats
  // tab, whose port of this builder lives in app.js). Default: unchanged.
  function _boxSheetBodyHtml(options) {
    var showNote = !options || options.showPlayerStatsNote !== false;
    var s = _boxSheet;
    if (!s) return '';
    if (s.error) {
      return '<div class="rz-bs-empty"><span class="rz-bs-empty-ico">▦</span>'
        + '<p>Could not load the box score.</p>'
        + '<button type="button" class="rz-bs-retry" data-box-retry="1">Try again</button></div>';
    }
    var d = s.data || {};
    if (d.available === false) {
      return '<div class="rz-bs-empty"><span class="rz-bs-empty-ico">▦</span><p>'
        + _esc(d.error || 'Box score unavailable.') + '</p></div>';
    }
    if (d.started === false) {
      return '<div class="rz-bs-empty"><span class="rz-bs-empty-ico">▦</span><p>'
        + _esc(d.message || 'Box score available once the game begins.') + '</p></div>';
    }
    var away = d.away || {}, home = d.home || {};
    var teams = d.teams || {};
    // 'TEAM' is a real toggle state (the team-stats comparison), not a team
    // key, so the default-team guard must let it persist across renders.
    var team = (s.team === 'TEAM' || (s.team && teams[s.team])) ? s.team
      : (away.team || home.team || Object.keys(teams)[0] || '');
    s.team = team;
    var t = teams[team] || { groups: [] };
    var toggle = '<div class="rz-bs-teams" role="group" aria-label="Team">'
      + [away.team, 'TEAM', home.team].filter(Boolean).map(function(abv) {
          return '<button type="button" class="rz-bs-team' + (abv === team ? ' is-on' : '') + '"'
            + ' data-box-team="' + _esc(abv) + '" aria-pressed="' + (abv === team ? 'true' : 'false') + '">'
            + _esc(abv) + '</button>';
        }).join('')
      + '</div>';
    if (team === 'TEAM') {
      return '<div class="rz-bs-sec">Player stats' + (showNote ? ' <span class="rz-bs-note">\u00b7 fantasy points (PPR)</span>' : '') + '</div>'
        + toggle + _boxTeamStatsHtml(d.team_stats || [], away, home);
    }
    var groups = (t.groups || []).filter(function(gr) {
      return Object.prototype.hasOwnProperty.call(_BOX_SKILL_POS, gr.pos);
    });
    // Fantasy points from a shaped box-score cell map, on the sheet's
    // standard scoring. Offense is PPR as before. Kickers: 3 per made FG
    // and 1 per made XP (the site's own kicking defaults; per-kick
    // distances are not in the feed, only the long, so no distance
    // tiers). Defense is ONE team-unit row per team (the shaping layer
    // sums the defenders): sacks 1, INT 2, fumbles recovered 2,
    // defensive TD 6 (the weights ScoreZone already uses for defensive
    // plays); PA, YA, tackles, PD and FF are shown unscored. No
    // points-allowed tiers: the site's SCORING_DEFAULTS carry no
    // defensive PA tiers, so the team FP never invents them.
    function _boxFantasyPts(cells, pos) {
      var num = function(v) { var x = parseFloat(v); return isFinite(x) ? x : 0; };
      var made = function(v) {
        var x = parseFloat(String(v === null || v === undefined ? '' : v).split('/')[0]);
        return isFinite(x) ? x : 0;
      };
      var c = cells || {};
      if (pos === 'K') {
        return made(c.fg) * 3 + made(c.xp)
          + num(c.rush_td) * 6 + num(c.rec_td) * 6 + num(c.pass_td) * 4;
      }
      if (pos === 'DEF') {
        return num(c.sacks) + num(c.def_int) * 2 + num(c.fr) * 2 + num(c.def_td) * 6;
      }
      return num(c.pass_yds) / 25 + num(c.pass_td) * 4 - num(c.pass_int) * 2
        + num(c.rush_yds) / 10 + num(c.rush_td) * 6
        + num(c.rec) + num(c.rec_yds) / 10 + num(c.rec_td) * 6
        - num(c.fum_lost) * 2;
    }
    function _boxHasData(p, cols) {
      return cols.some(function(c) {
        var v = (p.cells || {})[c.key];
        return v !== null && v !== undefined && v !== '';
      });
    }
    // Prep pass: drop columns with no recorded data at all (all-dash
    // columns) and rows with no data, per group, before any table is
    // built -- the shared slot count below must reflect only the groups
    // that actually render.
    var rendered = groups.map(function(gr) {
      var cols = (gr.columns || []).filter(function(c) {
        return (gr.players || []).some(function(p) {
          var v = (p.cells || {})[c.key];
          return v !== null && v !== undefined && v !== '';
        });
      });
      var rows = (gr.players || [])
        .filter(function(p) { return _boxHasData(p, cols); })
        .map(function(p) { return { p: p, fp: _boxFantasyPts(p.cells, gr.pos) }; })
        .sort(function(a, b) { return b.fp - a.fp; });
      return { gr: gr, cols: cols, rows: rows };
    }).filter(function(r) { return r.rows.length; });
    // One fixed grid for every group in the panel: name + FP + slotCount
    // stat slots, where slotCount is the widest rendered group's column
    // count, floored at 4 (the approved mock's grid). Narrower groups pad
    // with empty .rz-bs-pad slots, so FP and the stat columns land in the
    // exact same x position in QB/RB/WR/TE instead of each group's table
    // sizing to its own columns and FP drifting group to group.
    var slotCount = rendered.reduce(function(m, r) {
      return Math.max(m, r.cols.length);
    }, 4);
    var tables = rendered.map(function(r) {
      var gr = r.gr, cols = r.cols, rows = r.rows;
      var groupFp = rows.reduce(function(s, r2) { return s + r2.fp; }, 0);
      var leadFp = rows[0].fp;
      var padHead = '', padCells = '', padCols = '';
      for (var i = cols.length; i < slotCount; i++) {
        padHead += '<th scope="col" class="rz-bs-pad"></th>';
        padCells += '<td class="rz-bs-pad"></td>';
        padCols += '<col class="rz-bs-cstat">';
      }
      var head = '<tr><th scope="col"><span class="rz-sr">Player</span></th>'
        + '<th scope="col" class="rz-bs-fp" title="Fantasy points (PPR)">FP</th>'
        + cols.map(function(c) { return '<th scope="col">' + _esc(c.label || c.key) + '</th>'; }).join('')
        + padHead + '</tr>';
      var body = rows.map(function(r2) {
        var p = r2.p;
        var cells = cols.map(function(c) {
          var v = (p.cells || {})[c.key];
          return '<td>' + (v === null || v === undefined || v === '' ? '–' : _esc(String(v))) + '</td>';
        }).join('');
        return '<tr data-pid="' + _esc(p.id || '') + '" data-pname="' + _esc(p.name || '') + '">'
          + '<td class="rz-bs-pname">' + _esc(p.name || '–') + '</td>'
          + '<td class="rz-bs-fp' + (r2.fp === leadFp && r2.fp > 0 ? ' is-lead' : '') + '">'
          + r2.fp.toFixed(1) + '</td>' + cells + padCells + '</tr>';
      }).join('');
      // Fixed-layout colgroup: FP 48px + one 52px column per stat slot
      // (real or pad), name takes the rest -- identical tracks in every
      // group. The inline min-width (128 name floor + FP + slots) is the
      // width below which the table scrolls instead of squeezing, and at
      // that width the FP sticky offset (128px in CSS) is exact.
      var colgroup = '<colgroup><col class="rz-bs-cname"><col class="rz-bs-cfp">'
        + cols.map(function() { return '<col class="rz-bs-cstat">'; }).join('')
        + padCols + '</colgroup>';
      return '<div class="rz-bs-ptitle"><span>' + _esc(_BOX_SKILL_POS[gr.pos] || gr.pos)
        + '</span><span class="rz-bs-gfp">' + groupFp.toFixed(1) + ' FP</span></div>'
        + '<div class="rz-bs-tscroll"><table class="rz-bs-table" data-sortable style="min-width:'
        + (176 + 52 * slotCount) + 'px">' + colgroup + '<thead>' + head
        + '</thead><tbody>' + body + '</tbody></table></div>';
    }).join('');
    if (!tables) {
      tables = '<div class="rz-bs-empty"><p>No player stats yet.</p></div>';
    }
    return '<div class="rz-bs-sec">Player stats' + (showNote ? ' <span class="rz-bs-note">\u00b7 fantasy points (PPR)</span>' : '') + '</div>' + toggle + tables;
  }

  function _renderBoxSheet() {
    if (!_boxSheet || !_boxSheetEls) return;
    var s = _boxSheet, d = s.error ? null : (s.data || {});
    var title = 'Box score', sub = 'Loading…';
    if (d) {
      var away = d.away || {}, home = d.home || {};
      if (away.team || home.team) title = (away.team || '–') + ' @ ' + (home.team || '–');
      var st = _boxStatusLine(d);
      var score = '';
      if (d.started !== false && away.pts !== null && away.pts !== undefined
          && home.pts !== null && home.pts !== undefined) {
        score = ' · ' + away.pts + '–' + home.pts;
      }
      sub = st + score;
    } else if (s.error) {
      sub = 'Unavailable';
    }
    _boxSheetEls.title.textContent = title;
    _boxSheetEls.sub.textContent = sub;
    _boxSheetEls.body.innerHTML = _boxSheetBodyHtml();
    // Tables rebuild on every render (team toggle), so wire sorting each time.
    if (typeof initGenericTableSort === 'function') initGenericTableSort(_boxSheetEls.body);
  }

  function _closeBoxScore() {
    if (_boxSheetEls) {
      if (_boxSheetEls.backdrop.parentNode) _boxSheetEls.backdrop.parentNode.removeChild(_boxSheetEls.backdrop);
      if (_boxSheetEls.sheet.parentNode) _boxSheetEls.sheet.parentNode.removeChild(_boxSheetEls.sheet);
      _boxSheetEls = null;
    }
    _boxSheet = null;
    document.removeEventListener('keydown', _boxSheetKey);
    // No body overflow restore here: the sheet never sets one. The
    // central br-scroll-lock (app.js) owns the background lock for
    // .rz-bs-sheet and releases it when the nodes leave the DOM.
    // Flush one catch-up patch for any poll/stream paints deferred
    // while the sheet was open (see _partialUpdate).
    if (_boxDeferredRender) {
      _boxDeferredRender = false;
      _boxDeferredPatch = false;
      if (typeof _render === 'function') _render();
    } else if (_boxDeferredPatch) {
      _boxDeferredPatch = false;
      if (typeof _partialUpdate === 'function') _partialUpdate();
    }
  }

  function _boxSheetKey(e) {
    if (e && e.key === 'Escape') _closeBoxScore();
  }

  function _openBoxScore(gameId) {
    if (!gameId) return;
    _closeBoxScore();
    var backdrop = document.createElement('div');
    backdrop.className = 'rz-bs-backdrop';
    var sheet = document.createElement('div');
    sheet.className = 'rz-bs-sheet';
    sheet.setAttribute('role', 'dialog');
    sheet.setAttribute('aria-modal', 'true');
    sheet.setAttribute('aria-label', 'Game box score');
    sheet.innerHTML =
      '<div class="rz-bs-handle" aria-hidden="true"></div>'
      + '<div class="rz-bs-head"><div><div class="rz-bs-title">Box score</div>'
      + '<div class="rz-bs-sub">Loading…</div></div>'
      + '<button type="button" class="rz-bs-x" data-box-close="1" aria-label="Close box score">✕</button></div>'
      + '<div class="rz-bs-body"><div class="rz-bs-empty"><p>Loading…</p></div></div>';
    document.body.appendChild(backdrop);
    document.body.appendChild(sheet);
    _boxSheetEls = {
      backdrop: backdrop, sheet: sheet,
      title: sheet.querySelector('.rz-bs-title'),
      sub: sheet.querySelector('.rz-bs-sub'),
      body: sheet.querySelector('.rz-bs-body'),
    };
    _boxSheet = { gameId: gameId, team: '', data: null };
    // Animate in after mount so the transition runs.
    requestAnimationFrame(function() {
      requestAnimationFrame(function() {
        backdrop.classList.add('open');
        sheet.classList.add('open');
      });
    });
    // No body overflow lock here: the central br-scroll-lock (app.js)
    // already locks the background for .rz-bs-sheet via its overlay
    // observer. Setting body overflow:hidden in this open path made
    // the lock misread the page as a window-scroller (body's computed
    // overflow-y flips from auto to hidden before its reconcile ran)
    // and pin a body-scrolled page, shifting the background up by
    // exactly the scroll offset for the whole time the sheet was open.
    document.addEventListener('keydown', _boxSheetKey);
    backdrop.addEventListener('click', _closeBoxScore);
    // Pull down to close: the sheet has always rendered a grab handle, but
    // no drag handler ever existed, so the gesture did nothing (only the
    // X, the backdrop and Escape closed it). Mirrors the More sheet's
    // swipe-down: drag from the handle/head at any time, or from the body
    // once it is scrolled to the top; past 90px the sheet closes, short
    // of that it snaps back. A downward drag while the body can still
    // scroll is left alone so the stat tables scroll normally.
    var _bsDrag = null; // { startY, delta, active, fromHead }
    sheet.addEventListener('touchstart', function(e) {
      _bsDrag = null;
      if (!e.touches || e.touches.length !== 1) return;
      var t = e.target;
      var closest = function(sel) { return t && t.closest ? t.closest(sel) : null; };
      if (closest('button')) return; // X / team toggle keep their taps
      var fromHead = !!(closest('.rz-bs-handle') || closest('.rz-bs-head'));
      if (!fromHead && _boxSheetEls.body.scrollTop > 0) return;
      _bsDrag = { startY: e.touches[0].clientY, delta: 0, active: false, fromHead: fromHead };
    }, { passive: true });
    sheet.addEventListener('touchmove', function(e) {
      if (!_bsDrag || !e.touches || e.touches.length !== 1) return;
      var dy = e.touches[0].clientY - _bsDrag.startY;
      if (!_bsDrag.active) {
        if (dy > 6 && (_bsDrag.fromHead || _boxSheetEls.body.scrollTop <= 0)) {
          _bsDrag.active = true;
          sheet.style.transition = 'none';
        } else if (dy < 0 || (!_bsDrag.fromHead && _boxSheetEls.body.scrollTop > 0)) {
          _bsDrag = null;
          return;
        } else return;
      }
      _bsDrag.delta = Math.max(0, dy);
      if (e.cancelable) e.preventDefault();
      sheet.style.transform = 'translateY(' + _bsDrag.delta + 'px)';
      backdrop.style.opacity = String(Math.max(0, 1 - _bsDrag.delta / 420));
    }, { passive: false });
    function _bsDragEnd() {
      if (!_bsDrag) return;
      var drag = _bsDrag;
      _bsDrag = null;
      if (!drag.active) return;
      sheet.style.transition = '';
      sheet.style.transform = '';
      backdrop.style.opacity = '';
      if (drag.delta > 90) _closeBoxScore();
    }
    sheet.addEventListener('touchend', _bsDragEnd);
    sheet.addEventListener('touchcancel', _bsDragEnd);
    sheet.addEventListener('click', function(e) {
      var t = e.target;
      var closest = function(sel) { return t && t.closest ? t.closest(sel) : null; };
      if (closest('[data-box-close]')) { _closeBoxScore(); return; }
      var retry = closest('[data-box-retry]');
      if (retry) { _openBoxScore(gameId); return; }
      var teamBtn = closest('[data-box-team]');
      if (teamBtn) {
        _boxSheet.team = teamBtn.getAttribute('data-box-team');
        _renderBoxSheet();
        return;
      }
      // Player rows tap through to the player modal, mirroring the page's own
      // data-pid delegation (the sheet lives outside #rz-root, so it wires its own).
      var pr = closest('[data-pid]');
      if (pr && window.openPlayerModal) {
        var pid = pr.getAttribute('data-pid');
        if (pid && pid !== '0') window.openPlayerModal(pid, pr.getAttribute('data-pname') || '', { tab: 'live' });
      }
    });
    function _applyBoxData(data) {
      if (!_boxSheet || _boxSheet.gameId !== gameId) return; // user moved on
      var d = data || {};
      var vt = d.view_team;
      var teams = d.teams || {};
      _boxSheet.team = (vt && teams[vt]) ? vt : ((d.away || {}).team || '');
      _boxSheet.data = d;
      _renderBoxSheet();
    }
    var _boxHit = _boxCache[gameId];
    if (_boxHit) {
      _applyBoxData(_boxHit);
      return;
    }
    var qs = '?game_id=' + encodeURIComponent(gameId);
    fetch('/api/player-team-boxscore' + qs)
      .then(function(r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
      .then(function(data) {
        if (data && data.status === 'final') _boxCache[gameId] = data;
        _applyBoxData(data);
      })
      .catch(function() {
        if (!_boxSheet || _boxSheet.gameId !== gameId) return;
        _boxSheet.error = true;
        _renderBoxSheet();
      });
  }

  // ── End game box score sheet ──

  // A resize can change the site nav's height, which moves both the
  // sticky bar's pin line and its observer margin: rebind.
  window.addEventListener('resize', _bindStickyBar);
  window.addEventListener('resize', _updateHeroArrows);
  window.addEventListener('resize', _updateGameArrows);
})();
