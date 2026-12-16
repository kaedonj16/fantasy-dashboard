// Teams-page analytics module -- extracted from the inline <script> in
// build_teams_body (app.py) so it's cached and minified instead of re-sent
// in the HTML on every teams navigation. Config arrives via window.__teamsCfg
// (set inline just before this loads). Deferred, so app.js globals are ready.

(function () {
    var _cfg = window.__teamsCfg || {};
    var _platform = _cfg.platform;
    var _leagueId = _cfg.leagueId;
    var _season = _cfg.season;
    var _leagueType = _cfg.leagueType;
    var _leagueSize = _cfg.leagueSize;
    // The cached Teams body is league-generic and carries no viewer id in
    // its cfg (Class A audit); fall back to the per-request, session-injected
    // window._viewerRid, the same source the card float uses.
    var _viewerRosterId = _cfg.viewerRosterId
        || (window._viewerRid != null && window._viewerRid !== '' ? String(window._viewerRid) : '');
    var _offseasonMode = _cfg.offseasonMode;
    var _draftEnded = _cfg.draftEnded;
    var _loaded = {};

    // Soft-nav / league switch can leave this module bound to the previous
    // room. Re-read the inline cfg and drop lazy-load flags when the league
    // identity changes so each panel fetches that league's data.
    function _syncLeagueCfg() {
        var next = window.__teamsCfg || {};
        var same = String(next.leagueId || '') === String(_leagueId || '')
            && String(next.platform || '') === String(_platform || '')
            && String(next.season || '') === String(_season || '');
        if (same) return;
        _cfg = next;
        _platform = next.platform;
        _leagueId = next.leagueId;
        _season = next.season;
        _leagueType = next.leagueType;
        _leagueSize = next.leagueSize;
        _viewerRosterId = next.viewerRosterId
            || (window._viewerRid != null && window._viewerRid !== '' ? String(window._viewerRid) : '');
        _offseasonMode = next.offseasonMode;
        _draftEnded = next.draftEnded;
        _loaded = {};
    }

    function _panelEmpty(panel, title, message, opts) {
        opts = opts || {};
        if (window.brEmptyState) {
            window.brEmptyState(panel, {
                icon: opts.icon || 'empty',
                title: title,
                message: message,
                compact: true,
                error: !!opts.error,
                retry: opts.retry
            });
            return;
        }
        panel.innerHTML = '<div class="analytics-empty">' + (message || title) + '</div>';
    }

    function _panelError(panel, message, retry) {
        if (window.brErrorState) {
            window.brErrorState(panel, message, retry, {compact: true});
            return;
        }
        panel.innerHTML = '<div class="analytics-empty">' + (message || 'Could not load data.') + '</div>';
    }

    // The Dynasty / This Season toggle only exists on dynasty leagues
    // (its state is the explicit format signal for Beat the Market). On
    // leagues without the toggle, no signal is sent and the server
    // classifies the league itself.
    var _btmLoadedFormat = undefined;
    function _btmFormatSignal() {
        if (!document.querySelector('.teams-mode-toggle')) return null;
        return window.__teamsValueMode === 'redraft' ? 'redraft' : 'dynasty';
    }

    function loadBtm() {
        _syncLeagueCfg();
        // Reload when the grading mode flipped since the last load, so the
        // VALUE tab never shows dynasty deltas in This Season mode.
        if (_loaded.btm && _btmLoadedFormat === _btmFormatSignal()) return;
        _loaded.btm = true;
        _btmLoadedFormat = _btmFormatSignal();
        var panel = document.getElementById('btmPanel');
        if (!panel) return;
        // Slim (narrow) rendering only in the desktop sidebar. On mobile the
        // analytics panel spans the full width of the tabbed card, so render
        // the rich full layout (with top movers) there.
        var slim = !!panel.closest('.teams-sidebar') &&
            window.matchMedia('(min-width: 1181px)').matches;

        function fmtDate(isoStr) {
            if (!isoStr) return '';
            var d = new Date(isoStr + 'T00:00:00');
            return d.toLocaleDateString('en-US', {month: 'short', day: 'numeric'});
        }

        function renderBtm(data, days) {
            if (data.error) {
                _panelEmpty(panel, 'Couldn’t load', data.error, {error: true, icon: 'error', retry: function () { fetchBtm(days); }});
                return;
            }
            var rows = data.rosters || [];
            var avgDelta = data.league_avg_delta || 0;
            var avgSign = avgDelta >= 0 ? '+' : '';
            var avgFmt = avgSign + Math.round(avgDelta).toLocaleString();
            // Largest deviation from the league average -- scales the diverging bars.
            var maxAbsVs = rows.reduce(function (m, r) {
                return Math.max(m, Math.abs(r.vs_avg || 0));
            }, 0) || 1;
            var html = '';

            // Header: title + window pills (full mode only)
            if (!slim) {
                html += '<div class="btm-header">' +
                    '<div class="btm-header-text">' +
                    '<span class="btm-title">Value Tracker</span>' +
                    '<span class="btm-subtitle">Which rosters gained the most ' + (data.scoring_type === 'redraft' ? 'redraft' : 'dynasty') + ' value?</span>' +
                    '</div>' +
                    '<div class="btm-window-pills">' +
                    '<button class="btm-pill' + (days === 7 ? ' active' : '') + '" data-days="7">7d</button>' +
                    '<button class="btm-pill' + (days === 14 ? ' active' : '') + '" data-days="14">14d</button>' +
                    '<button class="btm-pill' + (days === 30 ? ' active' : '') + '" data-days="30">30d</button>' +
                    '<button class="btm-pill' + (days === 60 ? ' active' : '') + '" data-days="60">60d</button>' +
                    '</div>' +
                    '</div>';
            }

            // Meta: date range + league avg (Mock 4 ranked-list header)
            var avgCls = avgDelta >= 0 ? 'pos-chg' : 'neg-chg';
            html += '<div class="rl-head">' +
                '<span class="rng">' + fmtDate(data.baseline_date) + ' – ' + fmtDate(data.latest_date) + '</span>' +
                '<span class="avg">League Avg: <b class="' + avgCls + '">' + avgFmt + '</b></span>' +
                '</div>';

            // Column header
            html += '<div class="rl-cols" aria-hidden="true">' +
                '<span class="c-team">TEAM</span>' +
                '<span class="c-30d">' + days + 'D</span>' +
                '<span class="c-vs">VS AVG</span>' +
                '</div>';

            // Rows
            html += '<div class="rl-rows' + (slim ? ' rl-slim' : '') + '">';
            rows.forEach(function (r, idx) {
                var pos = r.vs_avg >= 0;
                var chgCls = r.total_delta >= 0 ? 'pos-chg' : 'neg-chg';
                var pdSign = r.total_delta >= 0 ? '+' : '';
                var vsSign = pos ? '+' : '';
                var rkCls = idx === 0 ? 't1' : (idx === 1 ? 't2' : (idx === 2 ? 't3' : ''));
                var mine = _viewerRosterId && String(r.roster_id) === String(_viewerRosterId);

                var moversHtml = '';
                if (!slim && r.top_movers && r.top_movers.length) {
                    moversHtml = '<div class="btm-movers-row">';
                    r.top_movers.slice(0, 4).forEach(function (m) {
                        var mc = m.delta >= 0 ? 'btm-mover-pos' : 'btm-mover-neg';
                        var arrow = m.delta >= 0 ? '↑' : '↓';
                        var lastName = m.name.split(' ').slice(-1)[0];
                        var dFmt = (m.delta >= 0 ? '+' : '') + Math.round(m.delta);
                        moversHtml += '<span class="btm-mover ' + mc + '" title="' + _sosEsc(m.name) + ' · ' + _sosEsc(m.position) + '">' +
                            arrow + ' <strong>' + _sosEsc(lastName) + '</strong>&nbsp;' + dFmt +
                            '</span>';
                    });
                    moversHtml += '</div>';
                }

                // Diverging bar under the team name: fills from the center
                // (league avg) outward -- right/green for above-average
                // rosters, left/red for below -- scaled to the widest gap.
                var barPct = Math.min(50, Math.round(Math.abs(r.vs_avg || 0) / maxAbsVs * 50));
                var barStyle = (pos ? 'left:50%;' : 'right:50%;') + 'width:' + barPct + '%;';

                html += '<div class="rl-row' + (mine ? ' rl-mine' : '') + '">' +
                    '<div class="rk ' + rkCls + '">' + (idx + 1) + '</div>' +
                    '<div class="nm"><span class="rl-nm-text">' + _sosEsc(r.team_name) + '</span>' +
                    (mine ? '<span class="rl-you">YOU</span>' : '') +
                    moversHtml +
                    '<div class="vbar"><span class="vbar-mid"></span><em class="' + (pos ? 'gpos' : 'gneg') + '" style="' + barStyle + '"></em></div></div>' +
                    '<div class="chg ' + chgCls + '">' + pdSign + Math.round(r.total_delta).toLocaleString() + '</div>' +
                    '<div class="vs"><span class="' + (pos ? 'pill-pos' : 'pill-neg') + '">' + vsSign + Math.round(r.vs_avg).toLocaleString() + '</span></div>' +
                    '</div>';
            });
            html += '</div>';

            panel.innerHTML = html;

            panel.querySelectorAll('.btm-pill').forEach(function (btn) {
                btn.addEventListener('click', function () {
                    fetchBtm(parseInt(this.getAttribute('data-days')));
                });
            });
        }

        function fetchBtm(days) {
            panel.innerHTML = '<div class="analytics-skeleton"><div class="sk-shimmer sk-line" style="width:60%"></div><div class="sk-shimmer sk-line sk-line--w75" style="margin-top:10px"></div><div class="sk-shimmer sk-line sk-line--w50" style="margin-top:10px"></div><div class="sk-shimmer sk-line sk-line--w60" style="margin-top:10px"></div></div>';
            var _btmFmt = _btmFormatSignal();
            fetch('/api/beat-the-market?platform=' + _platform +
                '&league_id=' + _leagueId + '&season=' + _season +
                '&league_type=' + _leagueType + '&league_size=' + _leagueSize + '&days=' + days +
                (_btmFmt ? '&scoring_type=' + _btmFmt : ''))
                .then(function (r) {
                    return r.json();
                })
                .then(function (data) {
                    renderBtm(data, days);
                })
                .catch(function () {
                    // _panelError without a retry stranded this panel: _loaded.btm
                    // is already set, so re-clicking the tab never re-ran the load.
                    _panelError(panel, 'Could not load data.', function () { fetchBtm(days); });
                });
        }

        fetchBtm(30);
    }

    function _sosEsc(s) {
        return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
            return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c];
        });
    }

    // Rank 0 = hardest remaining schedule. Spread-based bars so clustered
    // opponent values (typical before week 1) still read as a ranking, not
    // a stack of identical full-width red pills.
    function _sosTier(idx, n, even) {
        if (even) return {key: 'even', label: 'Even'};
        var q = n <= 1 ? 0.5 : idx / (n - 1);
        if (q <= 0.2) return {key: 'hard', label: idx === 0 ? 'Hardest' : 'Hard'};
        if (q <= 0.45) return {key: 'hard', label: 'Hard'};
        if (q <= 0.7) return {key: 'mid', label: 'Average'};
        if (q < 1) return {key: 'easy', label: 'Easy'};
        return {key: 'easy', label: 'Easiest'};
    }

    function _sosBarPct(val, minOpp, spread) {
        if (spread < 0.05) return 48;
        return Math.round(22 + ((val - minOpp) / spread) * 78);
    }

    // Difficulty chip classes keyed off the tier: HARDEST/HARD/AVERAGE/EASY/EASIEST.
    function _sosDiffCls(tier, idx, n) {
        if (tier.key === 'even') return 'd-avg';
        if (tier.key === 'hard') return idx === 0 ? 'd-hardest' : 'd-hard';
        if (tier.key === 'easy') return idx === n - 1 ? 'd-easiest' : 'd-easy';
        return 'd-avg';
    }

    function renderSos(panel, data) {
        if (data.error) {
            delete _loaded.sos;
            _panelEmpty(panel, 'Couldn’t load', data.error, {error: true, icon: 'error', retry: function () { loadSos(); }});
            return;
        }
        var teams = data.teams || [];
        if (!teams.length) {
            _panelEmpty(panel, 'No schedule data', 'Schedule strength will appear once games are available.');
            return;
        }

        var usingPR = !!data.using_power_rankings;
        var usingProj = !!data.using_projections;
        var usingBlend = !!data.using_blend;
        var wr = data.weeks_remaining || 0;
        var values = teams.map(function (t) {
            return Number(t.avg_opp_points) || 0;
        });
        var maxOpp = Math.max.apply(null, values);
        var minOpp = Math.min.apply(null, values);
        var spread = maxOpp - minOpp;
        var even = spread < 0.05;
        var avgOpp = values.reduce(function (a, b) {
            return a + b;
        }, 0) / values.length;
        var n = teams.length;
        var viewerId = _viewerRosterId != null && _viewerRosterId !== '' ? String(_viewerRosterId) : '';

        var html = '<div class="rl-head">' +
            '<span class="rng"><b>' + wr + '</b> week' + (wr === 1 ? '' : 's') + ' left</span>' +
            '<span class="avg">' + (even ? 'Schedules look even' : 'Hardest first') + '</span>' +
            '</div>';

        if (usingProj) {
            html += '<div class="sos-note" role="note">No games played yet -- remaining opponents ranked by projected starter scoring.</div>';
        } else if (usingBlend) {
            html += '<div class="sos-note" role="note">Early results are mixed with preseason projections so one week doesn’t flip SOS.</div>';
        } else if (usingPR) {
            html += '<div class="sos-note" role="note">No games played yet -- SOS needs scoring and win rate, so remaining schedules look even.</div>';
        }

        html += '<div class="slegend" aria-hidden="true">' +
            '<span><i class="sleg-hard"></i>Hard</span>' +
            '<span><i class="sleg-avg"></i>Average</span>' +
            '<span><i class="sleg-easy"></i>Easy</span>' +
            '</div>';

        html += '<div class="rl-rows">';
        teams.forEach(function (t, idx) {
            var val = Number(t.avg_opp_points) || 0;
            var tier = _sosTier(idx, n, even);
            // Above-average opponent scoring = a harder remaining schedule.
            var hard = (val - avgOpp) >= 0;
            var vsLbl = (hard ? '+' : '') + (val - avgOpp).toFixed(1);
            var mine = viewerId && String(t.roster_id) === viewerId;
            var pct = _sosBarPct(val, minOpp, spread);
            var rkCls = idx === 0 ? 't1' : (idx === 1 ? 't2' : (idx === 2 ? 't3' : ''));

            var tipParts = [t.team_name || ''];
            if ((usingProj || usingBlend || !usingPR) && val) tipParts.push('SOS ' + val.toFixed(1));
            if (t.games_remaining) tipParts.push(t.games_remaining + ' games left');

            html += '<div class="rl-row' + (mine ? ' rl-mine' : '') + '"' +
                ' title="' + _sosEsc(tipParts.join(' · ')) + '">' +
                '<div class="rk ' + rkCls + '">' + (idx + 1) + '</div>' +
                '<div class="nm"><span class="rl-nm-text">' + _sosEsc(t.team_name) + '</span>' +
                (mine ? '<span class="rl-you">YOU</span>' : '') +
                '<div class="vbar"><em class="' + (hard ? 'gneg' : 'gpos') + '" style="left:0;width:' + pct + '%;"></em></div></div>' +
                '<div class="vs sos-vs"><span class="diff ' + _sosDiffCls(tier, idx, n) + '">' + tier.label.toUpperCase() + '</span>' +
                '<b class="' + (hard ? 'neg-chg' : 'pos-chg') + '">' + vsLbl + '</b></div>' +
                '</div>';
        });
        html += '</div>';
        panel.innerHTML = html;
    }

    function loadSos() {
        _syncLeagueCfg();
        if (_loaded.sos) return;
        _loaded.sos = true;
        var panel = document.getElementById('sosPanel');
        if (!panel) return;
        panel.innerHTML = '<div class="analytics-skeleton"><div class="sk-shimmer sk-line" style="width:60%"></div><div class="sk-shimmer sk-line sk-line--w75" style="margin-top:10px"></div><div class="sk-shimmer sk-line sk-line--w50" style="margin-top:10px"></div><div class="sk-shimmer sk-line sk-line--w60" style="margin-top:10px"></div></div>';
        fetch('/api/schedule-strength?platform=' + _platform +
            '&league_id=' + _leagueId + '&season=' + _season)
            .then(function (r) {
                return r.json();
            })
            .then(function (data) {
                renderSos(panel, data);
            })
            .catch(function () {
                // Clear the lazy-load flag so the retry (and any later tab
                // re-click) genuinely re-runs the load instead of returning
                // early on _loaded.sos.
                delete _loaded.sos;
                _panelError(panel, 'Could not load data.', function () { loadSos(); });
            });
    }

    // ── Roster-intel shared builders (sidebar tab + team drawer) ──
    var _RI_SIG_COLOR = {
        'Core': '#22c55e',
        'Sell High': '#ef4444',
        'Breakout': '#8b5cf6',
        'Sleeper': '#06b6d4',
        'Monitor': '#f59e0b',
        'Stash': '#0d9488',
        'Hold': 'var(--text-muted)',
        'Cut': '#94a3b8',
    };
    var _RI_HEALTH_COLOR = {
        'Strong': '#22c55e',
        'Average': 'var(--text-muted)',
        'Thin': '#f59e0b',
        'Aging': '#ef4444',
    };
    var _RI_POS_ORDER = ['QB', 'RB', 'WR', 'TE'];

    // Cached roster-intel fetch shared by the sidebar tab and the team drawer.
    // Keyed on the league identity so a league switch re-fetches.
    var _riDataPromise = null;
    var _riDataKey = '';
    function _riFetchData() {
        _syncLeagueCfg();
        var key = [_platform, _leagueId, _season, _leagueType, _viewerRosterId].join('|');
        if (!_riDataPromise || _riDataKey !== key) {
            _riDataKey = key;
            // Fetch FC dynasty ADP from the browser (server IP is blocked by FC).
            // Gracefully degrade to empty dict if FC is unavailable.
            var numQbs = _leagueType === 'sf' ? 2 : 1;
            _riDataPromise = fetch(
                'https://fantasycalc.com/api/values/current?numQbs=' + numQbs + '&ppr=0.5',
                {credentials: 'omit'}
            )
                .then(function (r) {
                    return r.ok ? r.json() : [];
                })
                .catch(function () {
                    return [];
                })
                .then(function (fcRaw) {
                    // Transform FC array into {sleeperId: {pos_rank, adp_rank, position}}
                    var fcAdp = {};
                    if (Array.isArray(fcRaw)) {
                        var posCounters = {};
                        var sorted = fcRaw.filter(function (e) {
                            return e && e.overallRank;
                        })
                            .sort(function (a, b) {
                                return a.overallRank - b.overallRank;
                            });
                        sorted.forEach(function (entry) {
                            var pl = entry.player || {};
                            var sid = String(pl.sleeperId || '');
                            if (!sid || sid === 'null' || sid === 'undefined') return;
                            var pos = String(pl.position || '').toUpperCase();
                            posCounters[pos] = (posCounters[pos] || 0) + 1;
                            fcAdp[sid] = {
                                adp_rank: entry.overallRank,
                                pos_rank: posCounters[pos],
                                position: pos,
                            };
                        });
                    }

                    return fetch('/api/roster-intel', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({
                            platform: _platform,
                            league_id: _leagueId,
                            season: _season,
                            league_type: _leagueType,
                            viewer_roster_id: _viewerRosterId || '',
                            fc_adp: fcAdp,
                        }),
                    }).then(function (r) {
                        return r.json();
                    });
                });
            // A rejected shared promise must not be cached: every later
            // caller (the sidebar panel AND the team drawer) would inherit
            // the same rejection for the rest of the session. Drop it so
            // the next call genuinely refetches.
            var _riP = _riDataPromise;
            _riP.catch(function () {
                if (_riDataPromise === _riP) { _riDataPromise = null; _riDataKey = ''; }
            });
        }
        return _riDataPromise;
    }

    // Suggested-moves summary for one intel team (same math as the sidebar).
    function _riSuggestedMoves(t) {
        var positions = t.positions || {};
        var buckets = {
            'Sell High': [],
            'Cut': [],
            'Breakout': [],
            'Sleeper': [],
            'Stash': [],
            'Monitor': []
        };
        var needs = [];
        var names = function (arr) {
            return arr.map(function (pl) {
                return pl.name;
            }).join(', ');
        };
        _RI_POS_ORDER.forEach(function (pos) {
            var pd = positions[pos];
            if (!pd || !pd.players.length) return;
            pd.players.forEach(function (pl) {
                if (buckets[pl.signal]) buckets[pl.signal].push(pl);
            });
            if (pd.health === 'Thin' || pd.health === 'Aging') {
                // A thin spot that already has a strong anchor (a Core/keeper, or
                // a top-third league rank at the position) needs depth behind it,
                // not an upgrade. Only a thin spot with no anchor wants an upgrade.
                var anchored = (pd.players || []).some(function (pl) {
                        return pl.signal === 'Core';
                    })
                    || (!!pd.league_rank && pd.league_rank <= Math.max(1, Math.round((pd.num_teams || 10) * 0.3)));
                needs.push({pos: pos, health: pd.health, anchored: anchored});
            }
        });
        var moves = [];
        var addMove = function (tag, color, body) {
            moves.push('<div class="ri-move"><span class="ri-move-tag" style="background:' + color + '">' + tag +
                '</span><span class="ri-move-body">' + body + '</span></div>');
        };
        if (buckets['Sell High'].length) addMove('Sell high', _RI_SIG_COLOR['Sell High'], '<b>' + names(buckets['Sell High']) + '</b><span class="why">: sell while the value is high.</span>');
        if (buckets['Cut'].length) addMove('Cut', '#64748b', '<b>' + names(buckets['Cut']) + '</b><span class="why">: low value; free the bench spot' + (buckets['Cut'].length > 1 ? 's' : '') + '.</span>');
        if (buckets['Breakout'].length) addMove('Breakout', _RI_SIG_COLOR['Breakout'], '<b>' + names(buckets['Breakout']) + '</b><span class="why">: breakout upside; hold for the leap.</span>');
        if (buckets['Sleeper'].length) addMove('Buy / hold', _RI_SIG_COLOR['Sleeper'], '<b>' + names(buckets['Sleeper']) + '</b><span class="why">: valued above the market.</span>');
        if (buckets['Stash'].length) addMove('Stash', _RI_SIG_COLOR['Stash'], '<b>' + names(buckets['Stash']) + '</b><span class="why">: young upside; stash for later.</span>');
        if (buckets['Monitor'].length) addMove('Monitor', _RI_SIG_COLOR['Monitor'], '<b>' + names(buckets['Monitor']) + '</b><span class="why">: slipping; watch closely.</span>');
        if (needs.length) {
            var needStr = needs.map(function (n) {
                var advice = n.health === 'Aging' ? 'get younger'
                    : (n.anchored ? 'add a backup' : 'shop for an upgrade');
                return '<b>' + n.pos + '</b> is ' + n.health.toLowerCase() + '<span class="why">, ' + advice + '</span>';
            }).join('; ');
            addMove('Target', _RI_HEALTH_COLOR['Thin'], needStr + '<span class="why">.</span>');
        }
        return '<div class="ri-summary"><div class="ri-summary-eyebrow">Suggested moves</div>' +
            (moves.length ? moves.join('') : '<div class="ri-summary-stable">Roster looks stable, no moves flagged.</div>') +
            '</div>';
    }

    // Signal -> drawer tag class (Mock 4 roster-intel tags).
    function _riTagClass(signal) {
        return {
            'Core': 'td-t-core',
            'Hold': 'td-t-hold',
            'Sell High': 'td-t-sell',
            'Upgrade': 'td-t-upgrade',
            'Downgrade': 'td-t-downgrade',
            'Stash': 'td-t-stash',
            'Sleeper': 'td-t-sleeper',
            'Breakout': 'td-t-breakout',
            'Monitor': 'td-t-monitor',
            'Cut': 'td-t-cut',
        }[signal] || 'td-t-hold';
    }

    // ── Team detail drawer (Mock 4) ──
    var _drawerDataCache = null;
    var _drawerDataEl = null;
    function _drawerPayload() {
        // Re-parse when soft-nav swaps in a new payload element (league switch).
        // Dynasty leagues also ship a This Season (redraft) payload; the
        // inline grading-mode toggle records the active mode on
        // window.__teamsValueMode, and the payload follows it.
        var el = document.getElementById('teamsDrawerData');
        if (window.__teamsValueMode === 'redraft') {
            var alt = document.getElementById('teamsDrawerDataRedraft');
            if (alt) el = alt;
        }
        if (el && el !== _drawerDataEl) {
            _drawerDataEl = el;
            try {
                _drawerDataCache = JSON.parse(el.textContent || '{}');
            } catch (e) {
                _drawerDataCache = {};
            }
        }
        return _drawerDataCache || {};
    }

    function _tdEsc(s) {
        return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
            return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c];
        });
    }

    // ── Team label popover ──
    // Tapping a team label on a card opens one shared fixed popover:
    // the label's definition, the trait's definition when a trait is
    // shown, and the composition numbers that earned the label (from
    // the server-rendered teamsLabelData payload). Capture-phase
    // handling so a label tap never falls through to the card's
    // drawer-open click.
    var _tlDataCache = null;
    var _tlBtn = null;
    function _tlPayload() {
        if (_tlDataCache) return _tlDataCache;
        var el = document.getElementById('teamsLabelData');
        try {
            _tlDataCache = el ? (JSON.parse(el.textContent || '{}') || {}) : {};
        } catch (e) {
            _tlDataCache = {};
        }
        return _tlDataCache;
    }
    function closeTeamLabelPop() {
        var pop = document.getElementById('teamLabelPop');
        if (pop) {
            pop.classList.remove('on');
            pop.setAttribute('aria-hidden', 'true');
        }
        if (_tlBtn) _tlBtn.setAttribute('aria-expanded', 'false');
        _tlBtn = null;
    }
    function openTeamLabelPop(btn) {
        var data = _tlPayload();
        var team = (data.teams || {})[btn.getAttribute('data-tl-rid') || ''];
        var pop = document.getElementById('teamLabelPop');
        if (!team || !team.primary || !pop) return;
        if (_tlBtn === btn && pop.classList.contains('on')) {
            closeTeamLabelPop();
            return;
        }
        closeTeamLabelPop();
        var defs = data.defs || {};
        var h = '<div class="tsc-tl-pop-name">' + _tdEsc(team.primary) + '</div>'
            + '<div class="tsc-tl-pop-def">' + _tdEsc(defs[team.primary] || '') + '</div>';
        if (team.trait) {
            h += '<div class="tsc-tl-pop-name is-trait">' + _tdEsc(team.trait) + '</div>'
                + '<div class="tsc-tl-pop-def">' + _tdEsc(defs[team.trait] || '') + '</div>';
        }
        (team.stats || []).forEach(function (s) {
            h += '<div class="tsc-tl-pop-stat"><span>' + _tdEsc(s.label) + '</span><b>' + _tdEsc(s.value) + '</b></div>';
        });
        pop.innerHTML = h;
        pop.classList.add('on');
        pop.setAttribute('aria-hidden', 'false');
        btn.setAttribute('aria-expanded', 'true');
        _tlBtn = btn;
        // Anchor under the tapped label, clamped to the viewport and
        // flipped above it when the card sits low on screen.
        var r = btn.getBoundingClientRect();
        var pw = pop.offsetWidth;
        var ph = pop.offsetHeight;
        var left = Math.max(8, Math.min(r.left, window.innerWidth - pw - 8));
        var top = r.bottom + 6;
        if (top + ph > window.innerHeight - 8) top = Math.max(8, r.top - ph - 6);
        pop.style.left = left + 'px';
        pop.style.top = top + 'px';
    }
    function wireTeamLabels() {
        document.addEventListener('click', function (e) {
            var btn = e.target && e.target.closest ? e.target.closest('.tsc-tl-name') : null;
            if (btn) {
                e.stopPropagation();
                openTeamLabelPop(btn);
                return;
            }
            if (_tlBtn && !(e.target.closest && e.target.closest('#teamLabelPop'))) {
                closeTeamLabelPop();
            }
        }, true);
        document.addEventListener('keydown', function (e) {
            if (e.key === 'Escape' || e.key === 'Esc') closeTeamLabelPop();
        });
        window.addEventListener('resize', closeTeamLabelPop);
        window.addEventListener('scroll', closeTeamLabelPop, true);
    }

    function _tdAvatar(t) {
        if (t.avatar) {
            return '<span class="td-ava"><img src="' + _tdEsc(t.avatar) + '" alt="" loading="lazy" decoding="async" onerror="this.style.visibility=\'hidden\'"></span>';
        }
        return '<span class="td-ava td-ava-mono">' + _tdEsc(t.initials || '?') + '</span>';
    }

    // Window label -> pill modifier class. The pill takes its colors from
    // the same window palette as the cards (.wt-* / .grade-window-label):
    // Bubble is amber, Long Shot grey, Rebuilding red, Contender green, etc.
    // (.td-win-* rules in dashboard.css), never the hard-coded green it
    // used to carry for every team.
    var _TD_WIN_CLS = {
        'Contend': 'td-win-contend',
        'Bubble': 'td-win-bubble',
        'Long Shot': 'td-win-long-shot',
        'Powerhouse': 'td-win-powerhouse',
        'Contender': 'td-win-contender',
        'Win-Now': 'td-win-win-now',
        'Contender Window': 'td-win-contender-window',
        'Rising': 'td-win-rising',
        'Crossroads': 'td-win-crossroads',
        'Treadmill': 'td-win-treadmill',
        'Retooling': 'td-win-retooling',
        'Rebuilding': 'td-win-rebuilding',
        'Full Rebuild': 'td-win-full-rebuild'
    };

    // Playoff odds display, same rule as the team modal and the Hub
    // (_fmt_playoff_pct_display): undecided odds read at one decimal,
    // floored to tenths, and literal 100 / 0 appears only for the sim's
    // exact values (mathematically clinched / eliminated; everything
    // else is capped at 99.9 / 0.1 by the simulator).
    function _tdFmtPlayoffOdds(v) {
        var raw = Number(v);
        if (!isFinite(raw)) return '';
        if (raw >= 100) return '100';
        if (raw <= 0) return '0';
        return (Math.floor(raw * 10 + 1e-9) / 10).toFixed(1);
    }

    function _tdHeadHtml(t) {
        var head = '<div class="td-head-row">' + _tdAvatar(t) +
            '<div class="td-head-id">' +
            '<div class="td-name">' + _tdEsc(t.name) + (t.is_viewer ? '<span class="tsc-you">YOU</span>' : '') + '</div>';
        var oddsTxt = (t.playoff_odds != null) ? _tdFmtPlayoffOdds(t.playoff_odds) : '';
        var titleTxt = (t.title_odds != null) ? _tdFmtPlayoffOdds(t.title_odds) : '';
        // Once the playoffs have started, title odds take the pill and
        // the settled playoff odds drop out; without title odds the
        // pill keeps showing Playoff Odds exactly as before.
        var titleMode = !!(t.playoffs_started && titleTxt);
        if (t.window || oddsTxt || titleMode) {
            head += '<div class="td-head-pills">';
            if (t.window) {
                head += '<span class="td-contend ' + (_TD_WIN_CLS[t.window] || 'td-win-crossroads') + '"><span class="td-dot" style="background:' + _tdEsc(t.win_color || '#94a3b8') + ';"></span>' + _tdEsc(t.window) + '</span>';
            }
            if (titleMode) {
                head += '<span class="td-odds">Title odds <b>' + titleTxt + '%</b></span>';
            } else {
                if (oddsTxt) {
                    head += '<span class="td-odds">Playoff odds <b>' + oddsTxt + '%</b></span>';
                }
                if (titleTxt) {
                    head += '<span class="td-odds">Title <b>' + titleTxt + '%</b></span>';
                }
            }
            head += '</div>';
        }
        head += '</div>';
        if (t.grade && t.grade !== '?') {
            head += '<div class="td-grade-block">' +
                '<div class="td-grade-kicker">TEAM GRADE</div>' +
                '<div class="td-big-grade ' + _tdEsc(t.grade_cls) + '">' + _tdEsc(t.grade) + '</div>' +
                '<div class="td-grade-sub">Pos index ' + _tdEsc(t.pos_index) + '</div>' +
                '</div>';
        }
        head += '<button class="td-x" id="teamDrawerClose" type="button" aria-label="Close team details">&#10005;</button></div>';
        return head;
    }

    var _TD_POSC = {QB: '#3b82f6', RB: '#22c55e', WR: '#f59e0b', TE: '#8b5cf6'};
    function _tdBodyHtml(t) {
        var html = '<div class="td-sec">POSITIONAL BREAKDOWN</div>' +
            '<div class="td-bar-legend"><span><span class="td-bar-sw"></span>Share of best in league</span><span><span class="td-bar-tk"></span>League average</span></div>';
        (t.positions || []).forEach(function (pos, i) {
            var pills = '<span class="td-pill">PLAYERS <b>' + pos.count + '</b></span>';
            if (pos.age) pills += '<span class="td-pill">AVG AGE <b>' + _tdEsc(pos.age) + ' yrs</b></span>';
            if (pos.rank) pills += '<span class="td-pill">RANK <b>#' + pos.rank + '/' + (pos.num_teams || '') + '</b></span>';
            if (pos.strength) pills += '<span class="td-pill">STRENGTH <b>' + _tdEsc(pos.strength) + '</b></span>';
            var chip = _TD_POSC[pos.pos] || '#64748b';
            var posMax = Number(pos.pos_max);
            var fillPct = 0, avgPct = 0;
            if (posMax > 0) {
                fillPct = Math.max(0, Math.min(100, Number(pos.total) / posMax * 100));
                avgPct = Math.max(0, Math.min(100, Number(pos.pos_avg) / posMax * 100));
            }
            html += '<details class="td-pos"' + (i === 0 ? ' open' : '') + '>' +
                '<summary><span class="td-chip" style="background:' + chip + ';">' + _tdEsc(pos.pos) + '</span>' +
                '<span class="td-barmid"><span class="td-bar"><span class="td-bar-fill" style="width:' + fillPct.toFixed(1) + '%;background:' + chip + ';"></span>' +
                '<span class="td-bar-avg" style="left:' + avgPct.toFixed(1) + '%;"></span></span></span>' +
                '<span class="td-pval">' + Number(pos.total).toFixed(1) + '</span>' +
                (pos.rank ? '<span class="td-rank">#' + pos.rank + '</span>' : '') +
                '</summary>' +
                '<div class="td-pdet"><div class="td-pills">' + pills + '</div>' +
                (pos.players_html || '<div class="td-note">No players at this position.</div>') +
                '</div></details>';
        });
        html += '<div class="td-sec">ROSTER INTEL</div>' +
            '<div class="td-intel" id="teamDrawerIntel">' +
            '<div class="analytics-skeleton"><div class="sk-shimmer sk-line" style="width:60%"></div>' +
            '<div class="sk-shimmer sk-line sk-line--w75" style="margin-top:10px"></div>' +
            '<div class="sk-shimmer sk-line sk-line--w50" style="margin-top:10px"></div></div></div>';
        return html;
    }

    function _tdInjectIntelTags(vt) {
        var byName = {};
        _RI_POS_ORDER.forEach(function (pos) {
            var pd = (vt.positions || {})[pos];
            if (!pd) return;
            (pd.players || []).forEach(function (pl) {
                if (pl && pl.name) byName[String(pl.name).toLowerCase()] = pl.signal;
            });
        });
        var body = document.getElementById('teamDrawerBody');
        if (!body) return;
        Array.prototype.forEach.call(body.querySelectorAll('.player-clickable[data-player-name]'), function (el) {
            var sig = byName[String(el.getAttribute('data-player-name') || '').toLowerCase()];
            if (!sig) return;
            var tag = document.createElement('span');
            tag.className = 'td-tag ' + _riTagClass(sig);
            tag.textContent = String(sig).toUpperCase();
            var row = el.closest('.td-prow');
            var slot = row ? row.querySelector('.td-tag-slot') : null;
            if (slot) { slot.appendChild(tag); } else { el.parentNode.insertBefore(tag, el); }
        });
    }

    function _tdLoadIntel(rid, t) {
        var box = document.getElementById('teamDrawerIntel');
        if (!box) return;
        // The roster-intel API only computes signals for the viewer's team.
        if (!t.is_viewer) {
            box.innerHTML = '<div class="td-note">Roster intel is only computed for your team, so this drawer shows the roster breakdown without move suggestions.</div>';
            return;
        }
        _riFetchData()
            .then(function (data) {
                var b = document.getElementById('teamDrawerIntel');
                if (!b) return;
                var teams = (data && data.teams) || [];
                var vt = null;
                teams.forEach(function (x) {
                    if (String(x.roster_id) === String(rid)) vt = x;
                });
                if (!vt) {
                    b.innerHTML = '<div class="td-note">Could not load roster intel.</div>';
                    return;
                }
                b.innerHTML = _riSuggestedMoves(vt);
                _tdInjectIntelTags(vt);
            })
            .catch(function () {
                var b2 = document.getElementById('teamDrawerIntel');
                if (b2) b2.innerHTML = '<div class="td-note">Could not load roster intel.</div>';
            });
    }

    function openTeamDrawer(rid) {
        var payload = _drawerPayload();
        var raw = payload[String(rid)];
        if (!raw) return;
        // is_viewer is NOT taken from the cached drawer payload (the body is
        // league-generic); derive it here from the session roster id.
        var t = Object.assign({}, raw, {
            is_viewer: !!_viewerRosterId && String(rid) === String(_viewerRosterId),
        });
        var drawer = document.getElementById('teamDrawer');
        var scrim = document.getElementById('teamDrawerScrim');
        if (!drawer || !scrim) return;
        document.getElementById('teamDrawerHead').innerHTML = _tdHeadHtml(t);
        document.getElementById('teamDrawerBody').innerHTML = _tdBodyHtml(t);
        drawer.classList.add('open');
        scrim.classList.add('open');
        document.body.classList.add('td-lock');
        var x = document.getElementById('teamDrawerClose');
        if (x) x.addEventListener('click', closeTeamDrawer);
        _tdLoadIntel(rid, t);
    }

    function closeTeamDrawer() {
        var drawer = document.getElementById('teamDrawer');
        var scrim = document.getElementById('teamDrawerScrim');
        if (drawer) drawer.classList.remove('open');
        if (scrim) scrim.classList.remove('open');
        document.body.classList.remove('td-lock');
    }

    function wireTeamDrawer() {
        var scrim = document.getElementById('teamDrawerScrim');
        if (scrim) scrim.addEventListener('click', closeTeamDrawer);
        Array.prototype.forEach.call(document.querySelectorAll('.team-strength-card'), function (card) {
            card.addEventListener('click', function (e) {
                if (e.target.closest('a')) return;
                openTeamDrawer(card.getAttribute('data-roster-id'));
            });
        });
        document.addEventListener('keydown', function (e) {
            if (e.key === 'Escape' || e.key === 'Esc') closeTeamDrawer();
        });
    }

    // ── Roster Intel band (discovery fix) ─────────────────────────────
    // A full-width band below the team grid, the viewer's own team only.
    // It reuses the drawer's signal data (_riFetchData) and tag classes,
    // and renders nothing when: no viewer team, the Dynasty/This Season
    // toggle is on the This Season pass (labels are hidden there), the
    // team-label coverage guard left the viewer's team unlabeled, or
    // the viewer team has no headline signals.
    var _RI_BAND_PRIORITY = ['Core', 'Sell High', 'Breakout', 'Sleeper', 'Monitor', 'Stash', 'Cut'];
    function loadRosterIntelBand() {
        var band = document.getElementById('rosterIntelBand');
        if (!band) return;
        _syncLeagueCfg();
        if (!_viewerRosterId || window.__teamsValueMode === 'redraft') {
            band.hidden = true;
            return;
        }
        var labels = _tlPayload();
        var myLabel = (labels.teams || {})[String(_viewerRosterId)];
        if (!myLabel || !myLabel.primary) {
            band.hidden = true;
            return;
        }
        _riFetchData()
            .then(function (data) {
                if (window.__teamsValueMode === 'redraft') { band.hidden = true; return; }
                var teams = (data && data.teams) || [];
                var vt = null;
                teams.forEach(function (x) {
                    if (String(x.roster_id) === String(_viewerRosterId)) vt = x;
                });
                if (!vt) { band.hidden = true; return; }
                var picked = [];
                _RI_POS_ORDER.forEach(function (pos) {
                    var pd = (vt.positions || {})[pos];
                    if (!pd) return;
                    (pd.players || []).forEach(function (pl) {
                        if (pl && pl.signal && _RI_BAND_PRIORITY.indexOf(pl.signal) >= 0) {
                            picked.push(pl);
                        }
                    });
                });
                picked.sort(function (a, b) {
                    return _RI_BAND_PRIORITY.indexOf(a.signal) - _RI_BAND_PRIORITY.indexOf(b.signal);
                });
                picked = picked.slice(0, 3);
                if (!picked.length) { band.hidden = true; return; }
                var rows = picked.map(function (pl) {
                    return '<div class="ri-band-row"><span class="td-tag ' + _riTagClass(pl.signal) + '">'
                        + _tdEsc(String(pl.signal).toUpperCase()) + '</span>'
                        + '<span class="ri-band-name">' + _tdEsc(pl.name) + '</span></div>';
                }).join('');
                band.innerHTML = '<div class="ri-band-head">'
                    + '<span class="ri-band-title">Roster Intel</span>'
                    + '<span class="ri-band-team">' + _tdEsc(vt.name || '') + '</span>'
                    + '<button type="button" class="ri-band-all" id="riBandAll">All signals &rarr;</button>'
                    + '</div>' + rows;
                band.hidden = false;
                var all = document.getElementById('riBandAll');
                if (all) all.addEventListener('click', function () {
                    openTeamDrawer(_viewerRosterId);
                    setTimeout(function () {
                        var sec = document.getElementById('teamDrawerIntel');
                        if (sec) sec.scrollIntoView({ block: 'start' });
                    }, 60);
                });
            })
            .catch(function () { band.hidden = true; });
    }

    function loadRosterIntel() {
        _syncLeagueCfg();
        if (_loaded.rosterIntel) return;
        _loaded.rosterIntel = true;
        var panel = document.getElementById('rosterIntelPanel');
        if (!panel) return;

        _riFetchData()
            .then(function (data) {
                if (data.error) {
                    delete _loaded.rosterIntel;
                    _panelEmpty(panel, 'Couldn’t load', data.error, {error: true, icon: 'error', retry: function () { loadRosterIntel(); }});
                    return;
                }
                var teams = data.teams || [];
                if (!teams.length) {
                    _panelEmpty(panel, 'No roster data', 'Roster breakdown will appear once teams are loaded.');
                    return;
                }

                var sigColor = {
                    'Core': '#22c55e',
                    'Sell High': '#ef4444',
                    'Breakout': '#8b5cf6',
                    'Sleeper': '#06b6d4',
                    'Monitor': '#f59e0b',
                    'Stash': '#0d9488',
                    'Hold': 'var(--text-muted)',
                    'Cut': '#94a3b8',
                };
                var sigDesc = {
                    'Core': 'Elite, in-prime asset: a keeper.',
                    'Sell High': 'Aging or market-hyped: sell while the value is high.',
                    'Breakout': 'On the Breakout Engine board: hold for the leap.',
                    'Sleeper': 'Valued above the dynasty market: buy or hold.',
                    'Monitor': 'Sharp recent drop: watch before value erodes.',
                    'Stash': 'Young/rookie upside below rosterable depth: hold for later.',
                    'Hold': 'No action needed right now.',
                    'Cut': 'Below rosterable depth or past prime: drop candidate.',
                };
                var healthColor = {
                    'Strong': '#22c55e',
                    'Average': 'var(--text-muted)',
                    'Thin': '#f59e0b',
                    'Aging': '#ef4444',
                };
                var healthDesc = {
                    'Strong': 'Top third of the league at this position.',
                    'Average': 'Middle of the pack for the league.',
                    'Thin': 'Fewer than two starter-grade assets.',
                    'Aging': 'Most of this group is past prime.',
                };
                var posColor = {QB: '#3b82f6', RB: '#22c55e', WR: '#f59e0b', TE: '#8b5cf6'};
                var POS_ORDER = ['QB', 'RB', 'WR', 'TE'];
                var esc = function (s) {
                    return (s || '').replace(/"/g, '&quot;');
                };
                var names = function (arr) {
                    return arr.map(function (p) {
                        return p.name;
                    }).join(', ');
                };

                var html = '';
                teams.forEach(function (t) {
                    var positions = t.positions || {};

                    html += _riSuggestedMoves(t);

                    // ── Legend for the signal chips ──
                    html += '<div class="ri-legend">' + ['Core', 'Sell High', 'Breakout', 'Sleeper', 'Stash', 'Monitor', 'Cut'].map(function (k) {
                        return '<span class="ri-legend-item" title="' + esc(sigDesc[k]) + '"><span class="ri-legend-dot" style="background:' + sigColor[k] + '"></span>' + k + '</span>';
                    }).join('') + '</div>';

                    POS_ORDER.forEach(function (pos) {
                        var pd = positions[pos];
                        if (!pd || !pd.players.length) return;

                        var rankStr = pd.league_rank ? (pd.league_rank + '/' + pd.num_teams) : '';
                        var hc = healthColor[pd.health] || 'var(--text-muted)';
                        var maxVal = pd.players.reduce(function (m, p) {
                            return Math.max(m, p.value || 0);
                        }, 0) || 1;
                        var pc = posColor[pos] || 'var(--text-muted)';

                        html += '<div class="ri-pos-section">' +
                            '<div class="ri-pos-header">' +
                            '<span class="ri-pos-label">' + pos + '</span>' +
                            '<div class="ri-pos-stats">' +
                            '<span>' + pd.player_count + ' player' + (pd.player_count !== 1 ? 's' : '') + '</span>' +
                            (pd.avg_age ? '<span>Avg ' + pd.avg_age + ' yrs</span>' : '') +
                            (rankStr ? '<span>Rank ' + rankStr + '</span>' : '') +
                            '</div>' +
                            '<span class="ri-health-badge" style="color:' + hc + ';" title="' + esc(healthDesc[pd.health] || '') + '">' + pd.health + '</span>' +
                            '</div>';

                        pd.players.forEach(function (p) {
                            // Market context note: show FC ADP divergence if notable
                            var mktNote = '';
                            if (p.mkt_gap !== null && p.mkt_gap !== undefined && Math.abs(p.mkt_gap) >= 4 && p.fc_pos_rank) {
                                var mktDir = p.mkt_gap > 0 ? 'mkt ↑' : 'mkt ↓';
                                var mktCol = p.mkt_gap > 0 ? '#ef4444' : '#06b6d4';
                                mktNote = ' <span style="font-size:10px;color:' + mktCol + ';margin-left:4px;">' + mktDir + '</span>';
                            }
                            var sc = sigColor[p.signal] || 'var(--text-muted)';
                            var metaParts = [];
                            if (p.pos_rank_label) metaParts.push(p.pos_rank_label);
                            if (p.age) metaParts.push('Age ' + parseFloat(p.age).toFixed(1));
                            if (p.fc_pos_rank) metaParts.push('FC ' + pos + p.fc_pos_rank);
                            var safeName = esc(p.name);
                            var barPct = Math.max(4, Math.round((p.value || 0) / maxVal * 100));
                            html += '<div class="ri-player-row">' +
                                '<div class="ri-player-info">' +
                                '<span class="ri-player-name player-clickable" style="cursor:pointer;" data-player-id="' + (p.player_id || '') + '" data-player-name="' + safeName + '">' + p.name + mktNote + '</span>' +
                                '<span class="ri-player-meta">' + metaParts.join(' · ') + '</span>' +
                                '</div>' +
                                '<div style="display:flex;align-items:center;gap:8px;flex-shrink:0;">' +
                                '<span class="ri-signal" style="color:' + sc + ';background:color-mix(in srgb,' + sc + ' 15%,transparent);" title="' + esc(sigDesc[p.signal] || '') + '">' + p.signal + '</span>' +
                                '<span class="ri-val"><span class="ri-val-bar" style="width:' + barPct + '%;background:' + pc + ';"></span><span class="ri-val-num">' + (p.value || 0) + '</span></span>' +
                                '</div>' +
                                '</div>';
                        });

                        html += '</div>';
                    });
                });

                panel.innerHTML = html || '';
                if (!html) {
                    _panelEmpty(panel, 'Roster looks stable', 'No actions flagged right now.');
                }
            })
            .catch(function (err) {
                console.warn('[roster-intel]', err);
                delete _loaded.rosterIntel;
                _panelError(panel, 'Could not load roster intel.', function () { loadRosterIntel(); });
            });
    }

    // Page-level tabs (TEAMS | VALUE | SCHEDULE). Toggles the full-width
    // sections and lazy-loads each view's data on first open.
    var _ptabToView = { teams: 'v-teams', value: 'v-value', sched: 'v-sched' };

    function _setActiveTabAttr(tab) {
        var layout = document.getElementById('teamsPageLayout');
        if (layout) layout.dataset.activeTab = tab;
    }

    function _activatePtab(tab, load) {
        document.querySelectorAll('.teams-ptabs [data-ptab]').forEach(function (b) {
            var on = b.dataset.ptab === tab;
            b.classList.toggle('on', on);
            b.setAttribute('aria-selected', on ? 'true' : 'false');
        });
        Object.keys(_ptabToView).forEach(function (k) {
            var sec = document.getElementById(_ptabToView[k]);
            if (sec) sec.classList.toggle('on', k === tab);
        });
        _setActiveTabAttr(tab);
        if (load) {
            if (tab === 'value') loadBtm();
            if (tab === 'sched') loadSos();
        }
    }

    function wirePageTabs() {
        document.querySelectorAll('.teams-ptabs [data-ptab]').forEach(function (btn) {
            btn.addEventListener('click', function () {
                _activatePtab(btn.dataset.ptab, true);
            });
        });
        // Schedule tab visibility follows the offseason gate (same as before).
        var schedBtn = document.getElementById('schedPtabBtn');
        if (schedBtn && !_offseasonMode) schedBtn.style.display = '';
    }

    // Auto-open a specific tab when navigated with a hash (e.g. #value / #sched)
    function _activateTabFromHash() {
        var hash = window.location.hash.replace('#', '');
        if (!hash) return;
        var map = { value: 'value', btm: 'value', sched: 'sched', sos: 'sched', teams: 'teams' };
        var tab = map[hash];
        if (tab) _activatePtab(tab, true);
    }

    // The Dynasty / This Season toggle flips window.__teamsValueMode in
    // the page's inline script; re-evaluate the band after any flip so
    // it hides on the This Season pass and returns on Dynasty.
    document.querySelectorAll('.teams-mode-toggle button').forEach(function (b) {
        b.addEventListener('click', function () {
            setTimeout(loadRosterIntelBand, 0);
        });
    });

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', function () {
            wirePageTabs();
            wireTeamDrawer();
            wireTeamLabels();
            loadRosterIntelBand();
            _activateTabFromHash();
        });
    } else {
        wirePageTabs();
        wireTeamDrawer();
        wireTeamLabels();
        loadRosterIntelBand();
        _activateTabFromHash();
    }
})();
