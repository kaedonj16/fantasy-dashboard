  var rkAllPlayers = [];   // full unfiltered list - never replaced after load
  var rkPercentilePool = '';  // percentile basis line from the rankings payload
  var rkPosFilters = new Set();
  var rkFeaturedOnly = true;  // board view: featured pool by default, every load
  var rkSearch    = '';
  var rkLoaded    = false;
  var rkFetchInFlight = false;  // a class/rankings fetch is outstanding
  var rkPipelinePaused = false;
  var rkDraftYear = null;
  var rkDraftComplete = false;
  var rkViewSel = '';      // class on show: 'all' or a year string (set on load)
  var rkIsArchiveView = false;  // payload came from the past-class archive
  var rkShowYearMeta = false;   // append the class year to row meta lines
  var rkSortKey = 'rank';  // active sort key (mirrors the #rkSort dropdown)
  var rkSortDir = 'asc';   // 'asc' | 'desc' -- flipped by clicking a column header
  // Default direction when a sort key is first chosen.
  var RK_SORT_DIRS = { rank: 'asc', prod: 'desc', eff: 'desc', brk: 'desc', name: 'asc',
    val_sf: 'desc', val_1qb: 'desc', adp_sf: 'asc', adp_1qb: 'asc', grade: 'desc' };
  // Market sort keys: the row field each orders by. Value sorts are
  // gated on the server's has_value flag (a real dynasty value, not
  // the grade translation); ADP sorts read the avg_pick fields.
  var RK_MARKET_FIELDS = { val_sf: 'sf_value', val_1qb: 'value',
    adp_sf: 'sf_avg_pick', adp_1qb: 'avg_pick' };

  // Watchlist (localStorage-backed) with the shared undo toast.
  var rkWatch = {};
  try {
    JSON.parse(localStorage.getItem('rkWatchlistV1') || '[]').forEach(function(id){ rkWatch[id] = true; });
  } catch (e) {}
  function rkSaveWatch() {
    try { localStorage.setItem('rkWatchlistV1', JSON.stringify(Object.keys(rkWatch))); } catch (e) {}
  }

  function rkEsc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;')
      .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  function rkInitials(name) {
    var parts = String(name || '').split(' ');
    return (((parts[0] || '').charAt(0) + (parts[1] ? parts[1].charAt(0) : '')) || '?').toUpperCase();
  }
  // ── Percentile display ─────────────────────────────────────────────────
  // Percentile values come from the API (computed within position against
  // the graded reference population); a null percentile renders nothing,
  // never a placeholder. The numeric prospect grade renders beside them
  // (board Grade column, modal Prospect Grade card).
  var RK_PCT_BOARD = [
    { key: 'production', label: 'Production', color: '#38bdf8' },
    { key: 'efficiency', label: 'Efficiency', color: '#38bdf8' },
    { key: 'breakout', label: 'Breakout', color: '#38bdf8' }
  ];
  var RK_TAG_CLASS = { elite: 'tag-elite', great: 'tag-great', good: 'tag-good', average: 'tag-average', day3: 'tag-day3' };
  var RK_BAND_COLORS = { elite: 'var(--accent)', great: '#0ea5e9', good: '#122d4b', average: '#64748b', day3: '#64748b' };
  var RK_BAND_SHORT = { elite: 'Elite', great: 'Great', good: 'Good', average: 'Average', day3: 'Day 3' };
  
  function rkPosRankLabel(r) {
    return (r.position && r.position_rank) ? String(r.position).toUpperCase() + r.position_rank : '';
  }
  function rkHeightStr(r) {
    var ht = parseInt(r.height_inches, 10);
    if (isNaN(ht)) return '';
    return Math.floor(ht / 12) + "'" + (ht % 12) + '"';
  }
  function rkWeightStr(r) {
    return r.weight_lbs ? r.weight_lbs + ' lbs' : '';
  }
  function rkPctOf(r, key) {
    var p = r && r.percentiles ? r.percentiles[key] : null;
    if (p == null || p === '' || isNaN(+p)) return null;
    return +p;
  }

  // ── Board ──────────────────────────────────────────────────────────────
  // One percentile stat cell: the plain number only, right-aligned and
  // vertically centered in the row (clean-numbers board, per the
  // approved mock). A missing percentile renders a muted dash, never a
  // blank hole.
  function rkStatCell(r, def, extraCls) {
    var p = rkPctOf(r, def.key);
    if (p === null) return '<span class="rk-pct rk-pct-dash ' + extraCls + '">&ndash;</span>';
    return '<span class="rk-pct ' + extraCls + '">' + p + '</span>';
  }

  // The numeric prospect grade cell (one decimal, right edge of the row).
  // A missing score renders the muted dash, never a placeholder number.
  function rkGradeCell(r) {
    var s = r.prospect_score == null || r.prospect_score === ''
      ? NaN : parseFloat(r.prospect_score);
    if (isNaN(s)) return '<span class="pr-grade none">-</span>';
    return '<span class="pr-grade">' + s.toFixed(1) + '</span>';
  }

  function rkNumOrNull(v) {
    if (v == null || v === '') return null;
    var n = parseFloat(v);
    return isNaN(n) ? null : n;
  }

  // An average pick as a draft position (14.5 -> '2.03'): round and
  // slot on a 12-team board. Null for an absent/invalid pick.
  function rkMktPickStr(p) {
    var n = rkNumOrNull(p);
    if (n === null || n <= 0) return null;
    var rnd = Math.floor((n - 1) / 12) + 1;
    var slot = Math.round(n - (rnd - 1) * 12);
    if (slot > 12) { rnd += 1; slot -= 12; }
    if (slot < 1) slot = 1;
    return rnd + '.' + (slot < 10 ? '0' : '') + slot;
  }

  // One stacked SF-over-1QB pair cell (the board's Value and ADP
  // columns). A missing fact is a muted dash in its line so the
  // column rhythm holds.
  function rkPairCell(sfTxt, qbTxt, extraCls) {
    function row(fmt, txt) {
      return '<span class="rk-pair-row"><span class="rk-pair-fmt">' + fmt +
        '</span><span class="rk-pair-num' + (txt === null ? ' dash' : '') + '">' +
        (txt === null ? '&ndash;' : rkEsc(txt)) + '</span></span>';
    }
    return '<span class="rk-pair ' + extraCls + '">' +
      row('SF', sfTxt) + row('1QB', qbTxt) + '</span>';
  }

  // The Value pair: real dynasty values only — a row without the
  // server's has_value flag renders dashes, never the grade
  // translation or display_value.
  function rkValuePairCell(r) {
    if (!r.has_value) return rkPairCell(null, null, 'pr-val');
    var sf = rkNumOrNull(r.sf_value), qb = rkNumOrNull(r.value);
    return rkPairCell(
      sf === null ? null : String(Math.round(sf)),
      qb === null ? null : String(Math.round(qb)), 'pr-val');
  }

  // The ADP pair from the row's avg_pick (1QB) / sf_avg_pick.
  function rkAdpPairCell(r) {
    return rkPairCell(rkMktPickStr(r.sf_avg_pick),
                      rkMktPickStr(r.avg_pick), 'pr-adp');
  }

  // Column-level market gates for the whole loaded board: a class
  // with no real values anywhere (a future class, like 2027 today)
  // hides the Value column outright instead of printing a column of
  // dashes, and the same for ADP. Each column gates on its own data,
  // so a class with ADP but no values shows ADP only.
  function rkBoardHasValue() {
    return rkAllPlayers.some(function(r) {
      return !!r.has_value &&
        (rkNumOrNull(r.sf_value) !== null || rkNumOrNull(r.value) !== null);
    });
  }
  function rkBoardHasAdp() {
    return rkAllPlayers.some(function(r) {
      return rkMktPickStr(r.sf_avg_pick) !== null ||
             rkMktPickStr(r.avg_pick) !== null;
    });
  }
  // Toggle the board's no-data classes (the page CSS hides the
  // header/row cells and drops the grid track) and prune the sort
  // dropdown to match: a hidden column is not a sort option, and a
  // sort key whose column just hid falls back to Rank.
  function rkSyncMarketColumns() {
    var hasVal = rkBoardHasValue(), hasAdp = rkBoardHasAdp();
    var card = document.getElementById('prospectsCard');
    if (card) {
      card.classList.toggle('rk-no-value', !hasVal);
      card.classList.toggle('rk-no-adp', !hasAdp);
    }
    var sel = document.getElementById('rkSort');
    if (sel) {
      Array.prototype.forEach.call(sel.options, function(o) {
        var hide = (RK_MARKET_FIELDS[o.value] &&
                    ((o.value.indexOf('val') === 0 && !hasVal) ||
                     (o.value.indexOf('adp') === 0 && !hasAdp)));
        o.hidden = !!hide;
        o.disabled = !!hide;
      });
    }
    // The Sort chip menu prunes with the select: a sort whose
    // column is hidden is not offered there either.
    document.querySelectorAll('.rk-sort-opt').forEach(function(b) {
      var k = b.getAttribute('data-sortkey');
      var hide = (RK_MARKET_FIELDS[k] &&
                  ((k.indexOf('val') === 0 && !hasVal) ||
                   (k.indexOf('adp') === 0 && !hasAdp)));
      b.style.display = hide ? 'none' : '';
    });
    if (RK_MARKET_FIELDS[rkSortKey] &&
        ((rkSortKey.indexOf('val') === 0 && !hasVal) ||
         (rkSortKey.indexOf('adp') === 0 && !hasAdp))) {
      rkSortKey = 'rank';
      rkSortDir = RK_SORT_DIRS.rank || 'asc';
      if (sel) sel.value = 'rank';
    }
    rkSyncSortChip();
  }

  // One board row (native pr-grid grammar): rank + movement triangles,
  // name with the site-wide position badge (the matchups page chip)
  // over a "WR1 · Ohio State" meta line, percentile stats as plain
  // numbers, the Value and ADP pair columns, numeric grade. No band
  // chip and no In-Season chip on the row: the tier divider lines
  // carry the band, and the season state shows once in the filter
  // tags.
  function rkBoardRow(r) {
    var pid = r.player_id || '';
    var pos = (r.position || '').toUpperCase();
    var rank = r.overall_rank != null && r.overall_rank !== '' ? +r.overall_rank : null;
    var delta = '';
    var d = r.rank_delta == null || r.rank_delta === '' ? null : parseInt(r.rank_delta, 10);
    if (d !== null && !isNaN(d) && d !== 0) {
      delta = '<span class="pr-rank-delta ' + (d > 0 ? 'up' : 'down') + '" title="' +
        Math.abs(d) + ' spot' + (Math.abs(d) === 1 ? '' : 's') + ' overall">' +
        (d > 0 ? '&#9650;' : '&#9660;') + Math.abs(d) + '</span>';
    }
    var star = rkWatch[pid]
      ? '<span class="pr-wl-star" title="On your watchlist">&#9733;</span>' : '';
    var posRank = rkPosRankLabel(r);
    var metaTxt = '';
    if (posRank && r.school) metaTxt = rkEsc(posRank) + ' &middot; ' + rkEsc(r.school);
    else if (posRank) metaTxt = rkEsc(posRank);
    else if (r.school) metaTxt = rkEsc(r.school);
    // Archive and combined views tag each row with its class year:
    // the same player name can appear in more than one class era.
    if (rkShowYearMeta && r.draft_class_year) {
      metaTxt = metaTxt ? metaTxt + ' &middot; ' + rkEsc(r.draft_class_year)
                        : rkEsc(r.draft_class_year);
    }
    return '<div class="pr-player-row pr-grid-row" data-pid="' + rkEsc(pid) + '" role="button" tabindex="0" aria-label="' + rkEsc(r.name || '') + '">' +
      '<span class="pr-rank">#' + (rank !== null && !isNaN(rank) ? rank : '-') + delta + '</span>' +
      '<span class="rk-player"><span class="pr-name"><span class="pr-nm">' + rkEsc(r.name || 'Unknown') + star + '</span>' +
        (pos ? '<span class="pos-badge ' + rkEsc(pos) + '">' + rkEsc(pos) + '</span>' : '') +
        '</span>' +
        (metaTxt ? '<span class="rk-meta">' + metaTxt + '</span>' : '') +
      '</span>' +
      rkStatCell(r, RK_PCT_BOARD[0], 'pr-prod') +
      rkStatCell(r, RK_PCT_BOARD[1], 'pr-eff') +
      rkStatCell(r, RK_PCT_BOARD[2], 'pr-brk') +
      // Class-level market gates, mirroring the SSR row builder: a
      // class with no real value (or no ADP) anywhere on the loaded
      // board does not render the pair cell at all, instead of a
      // column of dashes. rkSyncMarketColumns hides the header and
      // drops the grid track for the same classes.
      (rkBoardHasValue() ? rkValuePairCell(r) : '') +
      (rkBoardHasAdp() ? rkAdpPairCell(r) : '') +
      rkGradeCell(r) +
    '</div>';
  }

  // Tier line at the head of each band group on the default board order
  // (short band name in the band hue). Printed above the first group
  // too: with no tag chips on the rows, the tier lines are what name
  // every band.
  function rkBandDivider(band) {
    var color = RK_BAND_COLORS[band] || '#94a3b8';
    var label = RK_BAND_SHORT[band] || '';
    return '<div class="pr-tier-divider"><div class="pr-tier-divider-line" style="background:' +
      color + '"></div><span class="pr-tier-divider-label" style="color:' + color + '">' +
      rkEsc(label) + '</span><div class="pr-tier-divider-line" style="background:' +
      color + '"></div></div>';
  }

  // Filtered + sorted view of the board (shared by render and CSV export).
  function rkVisiblePlayers() {
    var players = rkAllPlayers.slice();
    // Featured view: a row the server did not flag featured stays out
    // (an unflagged row counts as featured, so flagless payloads, the
    // archive included, render exactly as before).
    if (rkFeaturedOnly) {
      players = players.filter(function(r) { return r.featured !== false; });
    }
    if (rkPosFilters.size > 0) {
      players = players.filter(function(r) {
        return rkPosFilters.has((r.position || '').toUpperCase());
      });
    }
    if (rkSearch.length > 0) {
      var q = rkSearch;
      // Shared matcher (brNameMatch, core bundle): normalized / compact /
      // initials / typo tolerant, ranked score -> prospect_score.
      if (typeof brRankPlayersByName === 'function') {
        return brRankPlayersByName(players, q, function(r) {
          return parseFloat(r.prospect_score || 0);
        });
      }
      var qL = q.toLowerCase();
      return players
        .map(function(r) {
          var n = (r.name || '').toLowerCase();
          return { r: r, s: n.includes(qL) ? 100 + (100 - n.indexOf(qL)) : 0 };
        })
        .filter(function(x) { return x.s > 0; })
        .sort(function(a, b) {
          return b.s - a.s ||
            (parseFloat(b.r.prospect_score || 0) - parseFloat(a.r.prospect_score || 0));
        })
        .map(function(x) { return x.r; });
    }
    var sortBy = rkSortKey;
    var rkDirMult = rkSortDir === 'asc' ? 1 : -1;
    function rkGradeOrder(a, b) {
      var ar = a.overall_rank > 0 ? +a.overall_rank : null;
      var br = b.overall_rank > 0 ? +b.overall_rank : null;
      if (ar === null && br === null) return 0;
      if (ar === null) return 1;
      if (br === null) return -1;
      return ar - br;
    }
    players.sort(function(a, b) {
      if (sortBy === 'prod' || sortBy === 'eff' || sortBy === 'brk') {
        var ck = sortBy === 'prod' ? 'production' : (sortBy === 'eff' ? 'efficiency' : 'breakout');
        var av = rkPctOf(a, ck), bv = rkPctOf(b, ck);
        if (av === null && bv === null) return 0;
        if (av === null) return 1;   // missing percentiles always last
        if (bv === null) return -1;
        return (av - bv) * rkDirMult;
      }
      if (sortBy === 'name') {
        return String(a.name || '').localeCompare(String(b.name || '')) * rkDirMult;
      }
      if (sortBy === 'grade') {
        var ag = rkNumOrNull(a.prospect_score), bg = rkNumOrNull(b.prospect_score);
        if (ag === null && bg === null) return rkGradeOrder(a, b);
        if (ag === null) return 1;   // missing grades always last
        if (bg === null) return -1;
        return (ag - bg) * rkDirMult || rkGradeOrder(a, b);
      }
      if (RK_MARKET_FIELDS[sortBy]) {
        // Market sorts: players carrying the fact first, in the
        // key's order; everyone else below in grade order (the
        // tail never flips with direction).
        var field = RK_MARKET_FIELDS[sortBy];
        var isVal = sortBy === 'val_sf' || sortBy === 'val_1qb';
        var ma = isVal && !a.has_value ? null : rkNumOrNull(a[field]);
        var mb = isVal && !b.has_value ? null : rkNumOrNull(b[field]);
        if (ma !== null && !(ma > 0)) ma = null;
        if (mb !== null && !(mb > 0)) mb = null;
        if (ma === null && mb === null) return rkGradeOrder(a, b);
        if (ma === null) return 1;
        if (mb === null) return -1;
        return (ma - mb) * rkDirMult || rkGradeOrder(a, b);
      }
      // 'rank', the default view: the server's payload order IS the
      // board order (value first, then grade — the ruling), so the
      // client preserves it instead of re-sorting by overall_rank.
      var ai = a._srv != null ? a._srv : null;
      var bi = b._srv != null ? b._srv : null;
      if (ai !== null && bi !== null) return (ai - bi) * rkDirMult;
      return rkGradeOrder(a, b) * rkDirMult;
    });
    return players;
  }

  // The count line reflects the active view: in the featured view it
  // names the featured pool and the full class behind it; in the All
  // view (or when the whole class is featured) it is the plain line.
  function rkCountLine(shown) {
    var total = rkAllPlayers.length;
    if (rkFeaturedOnly) {
      var feat = 0;
      rkAllPlayers.forEach(function(r) { if (r.featured !== false) feat++; });
      if (feat < total) {
        return 'Showing ' + shown + ' of ' + feat +
          ' featured prospects · ' + total + ' total';
      }
    }
    return 'Showing ' + shown + ' of ' + total + ' prospects';
  }

  function rkRender() {
    if (!rkLoaded) return;
    var listEl = document.getElementById('rkList');
    var emptyEl = document.getElementById('rkEmpty');
    var countEl = document.getElementById('rkCount');
    var headEl = document.getElementById('rkTableHeader');
    if (!listEl) return;
    rkSyncMarketColumns();
    var list = rkVisiblePlayers();

    if (!list.length) {
      listEl.innerHTML = '';
      if (emptyEl) {
        emptyEl.style.display = 'block';
        var emptyTitle = emptyEl.querySelector('.empty-state-title');
        var emptyMsg = emptyEl.querySelector('.empty-state-msg');
        var pausedEmpty = rkPipelinePaused && rkAllPlayers.length === 0 &&
          rkPosFilters.size === 0 && !rkSearch;
        if (emptyTitle) {
          emptyTitle.textContent = pausedEmpty ? 'Prospect rankings paused' : 'No prospects match';
        }
        if (emptyMsg) {
          emptyMsg.textContent = pausedEmpty
            ? 'The rookie pipeline is paused until the next draft cycle. Rankings will return when the class is rebuilt.'
            : 'Try clearing a filter or widening your position and tier selections.';
        }
      }
      if (headEl) headEl.style.display = 'none';
      if (countEl) countEl.style.display = 'none';
      return;
    }

    if (emptyEl) emptyEl.style.display = 'none';
    if (headEl) headEl.style.display = '';
    if (countEl) {
      countEl.textContent = rkCountLine(list.length);
      countEl.style.display = '';
    }

    // Band dividers only make sense on the default board order: all
    // positions, no search, the default (rank) view in its natural
    // direction. Market sorts never print them.
    var showDividers = rkPosFilters.size === 0 && !rkSearch &&
                       rkSortKey === 'rank' && rkSortDir === 'asc';
    var byPid = {};
    list.forEach(function(r) { byPid[r.player_id || ''] = r; });
    var html = '', lastBand = null;
    list.forEach(function(r) {
      var band = r.tag ? r.tag.band : null;
      if (showDividers && band && band !== lastBand) {
        html += rkBandDivider(band);
        lastBand = band;
      }
      html += rkBoardRow(r);
    });
    listEl.innerHTML = html;
    listEl.querySelectorAll('.pr-player-row').forEach(function(rowEl) {
      var r = byPid[rowEl.getAttribute('data-pid')];
      if (!r) return;
      rowEl.addEventListener('click', function() { rkOpenModal(r); });
      rowEl.addEventListener('keydown', function(ev) {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          rkOpenModal(r);
        }
      });
    });
  }

  // Export the current (filtered, sorted) board as CSV.
  function rkExportCSV() {
    var rows = [['Rank', 'Player', 'Position', 'School', 'Pos Rank',
                 'Production Pct', 'Efficiency Pct', 'Breakout Pct',
                 'Grade']];
    rkVisiblePlayers().forEach(function(r) {
      var gs = r.prospect_score == null || r.prospect_score === ''
        ? NaN : parseFloat(r.prospect_score);
      rows.push([
        r.overall_rank != null ? r.overall_rank : '',
        r.name || '', (r.position || '').toUpperCase(), r.school || '',
        rkPosRankLabel(r),
        rkPctOf(r, 'production') !== null ? rkPctOf(r, 'production') : '',
        rkPctOf(r, 'efficiency') !== null ? rkPctOf(r, 'efficiency') : '',
        rkPctOf(r, 'breakout') !== null ? rkPctOf(r, 'breakout') : '',
        isNaN(gs) ? '' : gs.toFixed(1)
      ]);
    });
    var csv = rows.map(function(row) {
      return row.map(function(c) {
        var s = String(c == null ? '' : c);
        return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
      }).join(',');
    }).join('\n');
    var blob = new Blob([csv], { type: 'text/csv' });
    var a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'rookie-prospects-' + (rkViewSel || rkDraftYear || 'class') + '.csv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function() { URL.revokeObjectURL(a.href); }, 1000);
  }

  // Sort chip (Rankings compact controls, Kaedon 2026-12-16): one
  // chip on the position row, its menu carries every sort. The
  // hidden #rkSort select stays the sync target for the chip, the
  // column headers and the market-column pruning.
  var RK_SORT_LABELS = { rank: 'Rank', val_sf: 'Value (SF)',
    val_1qb: 'Value (1QB)', adp_sf: 'ADP (SF)', adp_1qb: 'ADP (1QB)',
    grade: 'Grade', prod: 'Production %', eff: 'Efficiency %',
    brk: 'Breakout %', name: 'Name' };
  function rkSyncSortChip() {
    var lbl = document.getElementById('rkSortChipLabel');
    if (lbl) lbl.textContent = RK_SORT_LABELS[rkSortKey] || 'Rank';
    document.querySelectorAll('.rk-sort-opt').forEach(function(b) {
      var on = b.getAttribute('data-sortkey') === rkSortKey;
      b.classList.toggle('active', on);
      b.setAttribute('aria-checked', on ? 'true' : 'false');
    });
  }
  function rkToggleSortMenu(force) {
    var menu = document.getElementById('rkSortMenu');
    var chip = document.getElementById('rkSortChip');
    if (!menu || !chip) return;
    var show = (typeof force === 'boolean') ? force : menu.style.display !== 'flex';
    menu.style.display = show ? 'flex' : 'none';
    chip.setAttribute('aria-expanded', show ? 'true' : 'false');
  }
  function rkPickSort(key) {
    rkToggleSortMenu(false);
    rkSetSortKey(key);
  }

  function rkSetSortKey(key) {
    rkSortKey = key;
    rkSortDir = RK_SORT_DIRS[key] || 'desc';
    var sel = document.getElementById('rkSort');
    if (sel) sel.value = rkSortKey;
    rkSyncSortChip();
    rkRender();
  }
  // Clickable column headers: clicking the active key flips direction,
  // clicking a new key takes its default direction. The hidden select
  // and the Sort chip are kept in sync so all controls always agree.
  function rkHeaderSort(key) {
    if (rkSortKey === key) rkSortDir = (rkSortDir === 'desc' ? 'asc' : 'desc');
    else { rkSortKey = key; rkSortDir = RK_SORT_DIRS[key] || 'desc'; }
    var sel = document.getElementById('rkSort');
    if (sel) sel.value = rkSortKey;
    rkSyncSortChip();
    rkRender();
  }

  // Sync the open modal's star + nudge row after a watchlist change.
  function rkSyncModalWatch(card, pid, name) {
    var on = !!rkWatch[pid];
    card.querySelectorAll('.rk-star').forEach(function(s) {
      var was = s.classList.contains('watching');
      s.classList.toggle('watching', on);
      // Morph the glyph only on an actual state flip, not on every sync.
      // Shared .br-star-morph treatment (dashboard.css); this bundle does
      // not load the app.js motion layer, so the class is replayed here.
      if (was !== on) {
        var g = s.querySelector('.wl-star-glyph');
        if (g) {
          if (window.brStarMorph) { window.brStarMorph(g); }
          else if (!window.matchMedia || !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
            g.classList.remove('br-star-morph');
            void g.offsetWidth;
            g.classList.add('br-star-morph');
          }
        }
      }
      if (s.classList.contains('player-modal-watchlist-btn')) {
        s.classList.toggle('player-modal-watchlist-btn--active', on);
        s.setAttribute('aria-pressed', on ? 'true' : 'false');
        s.title = on ? 'Remove from watchlist' : 'Add to watchlist';
      }
    });
    var n = card.querySelector('.m-nudge');
    if (n) {
      n.classList.toggle('on', on);
      var sp = n.querySelector('span');
      if (sp) sp.textContent = on ? 'You will be nudged if ' + name + ' changes tiers.'
                                  : 'Get nudged if ' + name + ' changes tiers.';
    }
  }
  function rkToggleWatchModal(ev, pid, name) {
    ev.stopPropagation();
    if (rkWatch[pid]) {
      delete rkWatch[pid];
      rkSaveWatch();
    } else {
      rkWatch[pid] = true;
      rkSaveWatch();
      if (window.brUndoToast) {
        window.brUndoToast('Watching ' + name + '.', function() {
          delete rkWatch[pid];
          rkSaveWatch();
          rkRender();
          var card = document.getElementById('rkModalContent');
          if (card) rkSyncModalWatch(card, pid, name);
        });
      }
    }
    rkRender();
    var card = document.getElementById('rkModalContent');
    if (card) rkSyncModalWatch(card, pid, name);
  }

  function rkTogglePos(pos) {
    // No All chip (Rankings compact controls, Kaedon 2026-12-16):
    // an empty filter set means every position shows, and tapping
    // the active chip again clears it back to that state.
    if (pos === 'ALL') {
      rkPosFilters.clear();
    } else {
      if (rkPosFilters.has(pos)) rkPosFilters.delete(pos);
      else rkPosFilters.add(pos);
    }
    document.querySelectorAll('.pos-pill').forEach(function(b) {
      var on = rkPosFilters.has(b.getAttribute('data-pos'));
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    rkRender();
  }

  // Board view toggle: the featured pool or the full class. A plain
  // filter over the same payload; it composes with the position
  // pills and search, and every page load starts on Featured.
  function rkSetView(view) {
    rkFeaturedOnly = view !== 'all';
    var want = rkFeaturedOnly ? 'featured' : 'all';
    document.querySelectorAll('.view-pill').forEach(function(b) {
      var on = b.getAttribute('data-view') === want;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    rkRender();
  }

  function rkClearSearch() {
    document.getElementById('rookieSearch').value = '';
    rkSearch = '';
    document.getElementById('rookieSearchClear').style.display = 'none';
    rkRender();
  }



  function rkLoadingHtml() {
    return '<div class="rk-detail-loading"><div class="loading-spinner" style="width:12px;height:12px;flex-shrink:0;"></div>Loading\u2026</div>';
  }

  // ── Prospect report card modal ─────────────────────────────────────
  // Single-scroll report card (approved mock): navy grade header,
  // archetype band, rail (comparables + class standing) beside the
  // main column (production chart, season lines, grouped metric
  // breakdown, numbered scouting notes). Every value renders only
  // when the API returns it; a section with no data is omitted, never
  // filled with a placeholder.
  

  function rkOrdinal(n) {
    var s = ['th', 'st', 'nd', 'rd'], v = n % 100;
    return n + (s[(v - 20) % 10] || s[v] || s[0]);
  }

  function rkDisplayPercentiles(r, d) {
    if (d && d.percentiles) return d.percentiles;
    return (r && r.percentiles) || {};
  }

  // Name split for the report-card header: everything but the last
  // token is the first name (a generational suffix stays with the
  // last name).
  function rkRcNameParts(name) {
    var parts = String(name || '').trim().split(/\s+/).filter(Boolean);
    if (!parts.length) return { first: '', last: '' };
    if (parts.length === 1) return { first: '', last: parts[0] };
    var suffixes = { jr: 1, sr: 1, ii: 1, iii: 1, iv: 1, v: 1 };
    var lastIdx = parts.length - 1;
    if (lastIdx > 1 && suffixes[parts[lastIdx].toLowerCase().replace(/\./g, '')]) lastIdx--;
    return { first: parts.slice(0, lastIdx).join(' '), last: parts.slice(lastIdx).join(' ') };
  }

  function rkRcInitials(name) {
    var p = rkRcNameParts(name);
    var a = (p.first || p.last || '?').charAt(0);
    var b = p.first && p.last ? p.last.charAt(0) : '';
    return (a + b).toUpperCase();
  }

  // Headshot error fallback: a dead CDN URL swaps back to the initials
  // tile the photo replaced, so the hero/mini never shows a broken hole.
  function rkRcImgFallback(img) {
    var mini = img.hasAttribute('data-fb-mini');
    var tile = document.createElement(mini ? 'span' : 'div');
    tile.className = mini ? 'rc-mini-initials' : 'rc-initials';
    tile.innerHTML = mini
      ? rkEsc(rkRcInitials(img.getAttribute('data-fb-name') || ''))
      : '<b>' + rkEsc(rkRcInitials(img.getAttribute('data-fb-name') || '')) + '</b>' +
        (img.getAttribute('data-fb-school')
          ? '<span>' + rkEsc(img.getAttribute('data-fb-school')) + '</span>' : '');
    img.replaceWith(tile);
  }

  function rkRcGradeOf(r, d) {
    var v = (d && d.prospect_score != null && d.prospect_score !== '')
      ? d.prospect_score : r.prospect_score;
    var n = v == null || v === '' ? NaN : parseFloat(v);
    return isNaN(n) ? null : n;
  }

  // Grade number + context line ("WR1 · Elite Prospect") in the
  // header strip; the detail bundle's grade and tag win over the board row's.
  function rkRcFillContext(r, d) {
    var g = document.getElementById('rkRcGrade');
    if (g) {
      var gv = rkRcGradeOf(r, d);
      g.textContent = gv == null ? '-' : gv.toFixed(1);
    }
    var el = document.getElementById('rkRcContext');
    if (!el) return;
    var tag = (d && d.tag) || r.tag || {};
    var lead = rkPosRankLabel(r) ||
      (r.overall_rank != null && r.overall_rank !== '' ? '#' + r.overall_rank : '');
    var parts = [];
    if (lead) parts.push(rkEsc(lead));
    if (tag.label) parts.push('<span class="rc-band-name">' + rkEsc(tag.label) + '</span>');
    el.innerHTML = parts.join('<span class="rc-dot">&middot;</span>');
    // Sticky mini-header mirrors the grade only: no tier title
    // ("Great Prospect" and friends) rides on the sticky bar.
    var mg = document.getElementById('rkRcMiniGrade');
    if (mg) {
      var gv2 = rkRcGradeOf(r, d);
      mg.textContent = gv2 == null ? '-' : gv2.toFixed(1);
    }
  }

  // Header note: the breakout percentile against the drafted pool,
  // from the same percentiles payload the board carries.
  function rkRcFillHeroNote(r, d) {
    var el = document.getElementById('rkRcHeroNote');
    if (!el) return;
    var b = rkDisplayPercentiles(r, d).breakout;
    if (b == null || b === '' || isNaN(+b)) { el.style.display = 'none'; el.innerHTML = ''; return; }
    var pos = (r.position || '').toUpperCase();
    var years = '';
    var m = /(\d{4})\s*-\s*(\d{4})/.exec(rkPercentilePool || '');
    if (m) years = ', ' + m[1] + '-' + m[2];
    el.innerHTML = '<strong>' + rkOrdinal(Math.round(+b)) +
      ' percentile breakout</strong> vs drafted ' + rkEsc(pos) + 's' + years;
    el.style.display = '';
  }

  // Archetype band: the stored label is "<role> · <style>" (a single
  // role when unpaired); the evidence line splits the stored receipt.
  function rkRcRenderArch(r, d) {
    var host = document.getElementById('rkRcArch');
    if (!host) return;
    var arch = (d && d.archetype) || r.archetype || '';
    if (!arch) {
      host.style.display = 'none'; host.innerHTML = '';
      var staleConf = document.getElementById('rkRcConf');
      if (staleConf) { staleConf.style.display = 'none'; staleConf.innerHTML = ''; }
      return;
    }
    var parts = String(arch).split(' · ');
    var title = parts[0];
    var chip = parts.slice(1).join(' · ');
    var receipt = (d && d.archetype_receipt) || r.archetype_receipt || '';
    var chips = receipt
      ? receipt.split(/[·;]/).map(function(s) { return s.trim(); }).filter(Boolean)
      : [];
    var conf = (d && d.archetype_confidence) || r.archetype_confidence || '';
    var lit = conf === 'High' ? 3 : conf === 'Medium' ? 2 : conf === 'Low' ? 1 : 0;
    var html = '<div class="rc-arch-main">' +
      '<div class="rc-arch-head">' +
      '<div class="rc-arch-label">Projected Role</div>' +
      '<div class="rc-arch-row"><h3 class="rc-arch-title' + (chip ? '' : ' rc-arch-title-solo') + '">' + rkEsc(title) + '</h3>' +
      (chip ? '<span class="rc-arch-tag">' + rkEsc(chip) + '</span>' : '') + '</div>' +
      '</div>' +
      (chips.length
        ? '<p class="rc-arch-ev rc-arch-stats" aria-label="Archetype evidence">' + chips.map(function(c) {
            return rkEsc(c).replace(/(\d[\d.,]*%?)/, '<b>$1</b>');
          }).join('<span class="rc-ev-sep" aria-hidden="true">·</span>') + '</p>'
        : '') +
      '</div>';
    host.innerHTML = html;
    host.style.display = '';
    // Data completeness lives in the Grade Breakdown section: a
    // quiet label plus a tiny meter under that section's header.
    // It describes how much college evidence backs the read, not
    // how reliable the grade is.
    var confHost = document.getElementById('rkRcConf');
    if (confHost) {
      if (conf) {
        var segs = '';
        for (var i = 0; i < 3; i++) {
          segs += '<span class="rc-seg' + (i < lit ? ' on' : '') + '"></span>';
        }
        confHost.innerHTML = '<div class="rc-arch-conf-label">Data completeness: ' +
          rkEsc(conf) + '</div><div class="rc-meter">' + segs + '</div>';
        confHost.style.display = '';
      } else {
        confHost.style.display = 'none';
        confHost.innerHTML = '';
      }
    }
  }

  // Positional peers in board order, shared by the class-standing
  // panel. Null when the board cannot place the player.
  function rkRcPeers(r) {
    if (!r || !r.position || !rkAllPlayers.length) return null;
    var pos = (r.position || '').toUpperCase();
    var peers = rkAllPlayers.filter(function(x) {
      return (x.position || '').toUpperCase() === pos;
    });
    if (peers.length < 2) return null;
    peers.sort(function(a, b) {
      var ar = a.position_rank > 0 ? +a.position_rank : (a.overall_rank > 0 ? +a.overall_rank : 9999);
      var br = b.position_rank > 0 ? +b.position_rank : (b.overall_rank > 0 ? +b.overall_rank : 9999);
      return ar - br;
    });
    var idx = -1;
    for (var i = 0; i < peers.length; i++) {
      if (peers[i].player_id === r.player_id) { idx = i; break; }
    }
    if (idx < 0) return null;
    return { peers: peers, idx: idx, pos: pos };
  }

  // Class Standing panel (rail): position line, overall line, the
  // consensus mock-pick line, and the next player at the position.
  // Each row renders only from data the payloads actually carry.
  function rkRcRenderStanding(r) {
    var host = document.getElementById('rkRcStanding');
    if (!host) return;
    var ctx = rkRcPeers(r);
    var rows = '';
    if (ctx) {
      var myRank = r.position_rank > 0 ? +r.position_rank : ctx.idx + 1;
      var cls = r.draft_class_year || rkDraftYear || '';
      rows += '<div class="rc-kv"><span class="rc-k">Position</span><span class="rc-v">' +
        rkEsc(ctx.pos + myRank) + ' of ' + ctx.peers.length +
        (cls ? ' in the ' + cls + ' class' : '') + '</span></div>';
    }
    if (r.overall_rank != null && r.overall_rank !== '') {
      rows += '<div class="rc-kv"><span class="rc-k">Overall</span>' +
        '<span class="rc-v sky">#' + r.overall_rank + ' overall</span></div>';
    }
    var mockPick = r.projected_pick != null && r.projected_pick !== ''
      ? Math.round(parseFloat(r.projected_pick)) : null;
    if (mockPick != null) {
      var round = r.projected_round != null && r.projected_round !== ''
        ? parseInt(r.projected_round, 10) : Math.ceil(mockPick / 32);
      rows += '<div class="rc-kv"><span class="rc-k">Mock draft</span><span class="rc-v">' +
        'Mock pick ' + mockPick + ' &middot; Round ' + round + '</span></div>';
    }
    var note = '';
    if (ctx && ctx.idx < ctx.peers.length - 1) {
      var nxt = ctx.peers[ctx.idx + 1];
      var nRank = nxt.position_rank > 0 ? +nxt.position_rank : ctx.idx + 2;
      note = '<p class="rc-panel-note">Chased by <strong>' + rkEsc(nxt.name || '') +
        '</strong> (' + rkEsc(ctx.pos + nRank) +
        (nxt.school ? ', ' + rkEsc(nxt.school) : '') + ')</p>';
    }
    if (!rows && !note) { host.style.display = 'none'; host.innerHTML = ''; return; }
    host.innerHTML = '<h3 class="rc-panel-h">Class Standing</h3>' + rows + note;
    host.style.display = '';
  }

  // Market panel (rail, first panel, above Class Standing): the
  // player's real dynasty values and rookie ADP in both formats,
  // as 2x2 stat cells. Renders only when the player carries a real
  // value (the server's has_value flag) or a real ADP; a missing
  // individual fact is a dash cell, and a player with neither gets
  // no panel at all. The grade translation is never shown here.
  function rkRcRenderMarket(r, d) {
    var host = document.getElementById('rkRcMarket');
    if (!host) return;
    var src = (d && (d.has_value != null || d.avg_pick != null ||
                     d.sf_avg_pick != null)) ? d : r;
    var hasVal = !!(src && src.has_value);
    var sfV = hasVal ? rkNumOrNull(src.sf_value) : null;
    var qbV = hasVal ? rkNumOrNull(src.value) : null;
    var sfA = rkNumOrNull(src && src.sf_avg_pick);
    var qbA = rkNumOrNull(src && src.avg_pick);
    if (!hasVal && sfA === null && qbA === null) {
      host.style.display = 'none';
      host.innerHTML = '';
      return;
    }
    function cell(label, txt) {
      return '<div class="rc-gm-stat"><div class="rc-gm-label">' + label +
        '</div><div class="rc-mkt-val' + (txt === null ? ' dash' : '') + '">' +
        (txt === null ? '&ndash;' : txt) + '</div></div>';
    }
    host.innerHTML = '<h3 class="rc-panel-h">Market</h3>' +
      '<div class="rc-mkt-grid">' +
      cell('SF Value', sfV === null ? null : String(Math.round(sfV))) +
      cell('1QB Value', qbV === null ? null : String(Math.round(qbV))) +
      cell('SF ADP', sfA === null ? null : rkMktPickStr(sfA)) +
      cell('1QB ADP', qbA === null ? null : rkMktPickStr(qbA)) +
      '</div>';
    host.style.display = '';
  }

  // Comparables (rail): initials disc, name, class/pick/school meta,
  // band chip. Same payload the old modal rendered.
  var rkRcCompsState = { comps: [], legs: {} };
  function rkRcCompPanel(c) {
    var P = rkRcCompsState.legs || {};
    var C = c.components || {};
    var labels = [['production', 'Production'], ['efficiency', 'Efficiency'],
                  ['breakout', 'Breakout'], ['competition', 'Competition'],
                  ['athleticism', 'Athleticism'], ['age', 'Age'], ['capital', 'Draft capital']];
    var rows = labels.map(function(pair) {
      var pv = P[pair[0]], cv = C[pair[0]];
      if (pv == null || pv === '' || cv == null || cv === '') return '';
      pv = Math.round(+pv); cv = Math.round(+cv);
      return '<div class="rc-cmp-leg"><span class="rc-cmp-leg-name">' + pair[1] + '</span>' +
        '<span class="rc-cmp-bars"><i><b class="p" style="width:' + Math.max(0, Math.min(100, pv)) + '%"></b></i>' +
        '<i><b class="c" style="width:' + Math.max(0, Math.min(100, cv)) + '%"></b></i></span>' +
        '<span class="rc-cmp-vals"><b>' + pv + '</b> · ' + cv + '</span></div>';
    }).join('');
    if (!rows) return '<p class="rc-cmp-none">No shared profile data for this comp.</p>';
    return '<div class="rc-cmp-legend">Top bar is the prospect, bottom bar is the comp.</div>' + rows;
  }
  function rkRcRenderComps(comps, prospectLegs, isArchive) {
    rkRcCompsState = { comps: comps || [], legs: prospectLegs || {} };
    var host = document.getElementById('rkRcComps');
    if (!host) return;
    // Archive modals hide this section at open (past classes used
    // to carry no comparables at all); now that the endpoint
    // resolves archive prospects from their stored rows too, the
    // section follows the payload for archive rows: shown when
    // comps exist, kept absent when they do not. Live rows keep
    // the open-time behavior untouched.
    if (isArchive && host.closest) {
      var section = host.closest('.rc-comps-section');
      if (section) section.style.display = comps.length ? '' : 'none';
    }
    if (!comps.length) {
      host.innerHTML = '<div class="rc-empty">No close historical comps found.</div>';
      return;
    }
    host.innerHTML = comps.map(function(c, idx) {
      var meta = [c.draft_class_year,
                  c.actual_pick ? 'Pick ' + c.actual_pick : null,
                  c.school].filter(Boolean).join(' · ');
      var hs = c.headshot || c.headshot_url || '';
      // Initials are the fallback only: a transparent headshot PNG
      // over them lets the letters show through behind the player.
      var av = '<span class="rc-comp-av">' +
        (hs ? '<img src="' + rkEsc(hs) + '" alt="" loading="lazy" decoding="async" width="42" height="42" onerror="this.remove()">'
            : '<i>' + rkEsc(rkInitials(c.name)) + '</i>') + '</span>';
      var sim = c.similarity ? '<span class="rc-comp-sim"><b>' + c.similarity + '%</b> match</span>' : '';
      var why = (c.closest || []).map(function(p) {
        return p.label + ' ' + p.prospect + '/' + p.comp;
      }).join(' · ');
      var whyHtml = why ? '<div class="rc-comp-why">' + rkEsc(why) + '</div>' : '';
      return '<div class="rc-comp-wrap"><div class="rc-comp" data-comp-idx="' + idx + '">' + av +
        '<div class="rc-comp-info"><div class="rc-comp-name">' + rkEsc(c.name) + '</div>' +
        '<div class="rc-comp-meta">' + rkEsc(meta) + '</div>' + whyHtml + '</div>' +
        '<span class="rc-comp-chev"></span></div>' +
        '<div class="rc-comp-foot">' + sim +
        '<button class="rc-comp-cmp" type="button" data-comp-cmp="' + idx + '">Compare</button></div>' +
        '<div class="rc-comp-panel" hidden></div></div>';
    }).join('');
    host.addEventListener('click', function(ev) {
      var cmpBtn = ev.target.closest('[data-comp-cmp]');
      if (cmpBtn && host.contains(cmpBtn)) {
        var cc = rkRcCompsState.comps[+cmpBtn.getAttribute('data-comp-cmp')];
        if (cc) rkRcOpenCompCompare(cc);
        return;
      }
      var rowEl = ev.target.closest('[data-comp-idx]');
      if (!rowEl || !host.contains(rowEl)) return;
      var wrap = rowEl.parentElement;
      var panel = wrap.querySelector('.rc-comp-panel');
      var comp = rkRcCompsState.comps[+rowEl.getAttribute('data-comp-idx')];
      if (!comp || !panel) return;
      var open = wrap.classList.toggle('open');
      if (open && !panel.innerHTML) panel.innerHTML = rkRcCompPanel(comp);
      panel.hidden = !open;
    });
  }

  // A comp row's Compare button: load the comp as the right side
  // of the modal's Prospect Compare (the left side is already the
  // prospect whose modal this is). The picker pool only carries
  // the live classes, so a historical comp is loaded directly:
  // his row is built from the comparables payload (identity, grade
  // and the same leg values the comp panel pairs), then his
  // archive detail is fetched from the player endpoint and merged
  // over it, exactly as a picked player's detail fills his side.
  // A comp whose detail does not resolve still compares on the
  // payload profile.
  function rkRcOpenCompCompare(c) {
    var C = c.components || {};
    var fields = { production: 'production_score', efficiency: 'efficiency_score',
      breakout: 'breakout_profile_score', competition: 'competition_score',
      athleticism: 'athleticism_score', age: 'age_score' };
    var row = { player_id: c.archive_id || c.player_id, name: c.name,
      position: c.position, school: c.school,
      draft_class_year: c.draft_class_year, prospect_score: c.prospect_score,
      actual_pick: c.actual_pick, archive: true,
      headshot_url: c.headshot || c.headshot_url || '' };
    Object.keys(fields).forEach(function(k) {
      if (C[k] != null) row[fields[k]] = C[k];
    });
    if (C.capital != null) row.projected_draft_capital_score = C.capital;
    rkCmpState.right = { row: row, detail: null };
    rkCmpOpen();
    if (!c.archive_id) return;
    fetch('/api/prospects/player/' + encodeURIComponent(c.archive_id))
      .then(function(res){ return res.json(); })
      .then(function(d) {
        if (!d || d.error || !rkCmpState.right ||
            rkCmpState.right.row.player_id !== (c.archive_id || c.player_id)) return;
        var merged = {}, k;
        for (k in row) merged[k] = row[k];
        for (k in d) { if (d[k] != null && d[k] !== '') merged[k] = d[k]; }
        if (!merged.name) merged.name = c.name || '';
        rkCmpState.right = { row: merged, detail: d };
        rkCmpRender();
      })
      .catch(function() {});
  }

  // ── Prospect Compare ─────────────────────────────────────────────
  // Head-to-head against any other prospect from either class: the
  // modal body swaps to the compare view (Back restores the report
  // card). Both sides render from the same payloads the report card
  // uses: the opener's rankings row + detail bundle, and the picked
  // player's detail fetched from the same player endpoint. Nothing
  // is estimated: a leg or metric a player lacks renders as a dash
  // or drops its row.
  var RK_CMP_COMPONENTS = [
    { key: 'production', label: 'Production', field: 'production_score' },
    { key: 'efficiency', label: 'Efficiency', field: 'efficiency_score' },
    { key: 'breakout', label: 'Breakout', field: 'breakout_profile_score' },
    { key: 'competition', label: 'Competition', field: 'competition_score' },
    { key: 'utilization', label: 'Utilization', field: 'utilization_score' },
    { key: 'athleticism', label: 'Athleticism', field: 'athleticism_score' },
    { key: 'age', label: 'Age', field: 'age_score' },
    { key: 'capital', label: 'Draft Capital', field: 'projected_draft_capital_score' }
  ];
  var rkCmpState = { left: null, right: null, pool: null };

  function rkCmpCompVal(side, comp) {
    if (!side) return null;
    var d = side.detail || {}, r = side.row || {};
    var cs = d.component_scores || r.component_scores;
    var v = cs ? cs[comp.key] : null;
    if (v == null || v === '') v = d[comp.field];
    if (v == null || v === '') v = r[comp.field];
    if (v == null || v === '' || isNaN(+v)) return null;
    return +v;
  }

  // Picker pool: every stored prospect from both classes, from the
  // combined board. Archive rows are excluded (no detail payload to
  // compare against). Cached after the first load; the board on
  // screen is the fallback when the fetch fails.
  function rkCmpPoolRows(cb) {
    if (rkCmpState.pool) { cb(rkCmpState.pool); return; }
    fetch('/api/prospects/rankings?year=all')
      .then(function(res){ return res.json(); })
      .then(function(data) {
        var rows = ((data && data.rankings) || []).filter(function(x) {
          return x && x.player_id && !x.archive;
        });
        rkCmpState.pool = rows.length ? rows : rkAllPlayers.slice();
        cb(rkCmpState.pool);
      })
      .catch(function() {
        rkCmpState.pool = rkAllPlayers.slice();
        cb(rkCmpState.pool);
      });
  }

  function rkCmpTile(side) {
    var r = (side && side.row) || {};
    var d = (side && side.detail) || {};
    var hs = r.espnHeadshot || r.headshot_url || d.espnHeadshot || d.headshot_url || '';
    return '<span class="rc-comp-av rc-cmp-av">' +
      (hs ? '<img src="' + rkEsc(hs) + '" alt="" loading="lazy" decoding="async" width="64" height="64" onerror="this.remove()">'
          : '<i>' + rkEsc(rkRcInitials(r.name || '')) + '</i>') + '</span>';
  }

  function rkCmpFaceSide(side) {
    if (!side) {
      return '<div class="rc-cmp-side rc-cmp-side-empty">' +
        '<span class="rc-comp-av rc-cmp-av"><i>?</i></span>' +
        '<div class="rc-cmp-pname">Pick a prospect</div>' +
        '<div class="rc-cmp-pmeta">Search above to compare</div></div>';
    }
    var r = side.row || {}, d = side.detail || {};
    var g = rkRcGradeOf(r, d);
    var meta = [(r.position || '').toUpperCase(), r.school,
      r.draft_class_year ? r.draft_class_year + ' Class' : '']
      .filter(Boolean).join(' · ');
    return '<div class="rc-cmp-side">' + rkCmpTile(side) +
      '<div class="rc-cmp-pname">' + rkEsc(r.name || '') + '</div>' +
      '<div class="rc-cmp-pmeta">' + rkEsc(meta) + '</div>' +
      '<div class="rc-cmp-pgrade">' + (g == null ? '-' : g.toFixed(1)) + '</div>' +
      '<div class="rc-cmp-pgrade-label">Prospect Grade</div></div>';
  }

  function rkCmpRender() {
    var view = document.getElementById('rkCompareView');
    if (!view || view.style.display === 'none') return;
    var L = rkCmpState.left, R = rkCmpState.right;
    var pickName = document.getElementById('rkCmpPickName');
    if (pickName) pickName.textContent = L ? (L.row.name || '') : '';
    var face = document.getElementById('rkCmpFace');
    if (face) {
      face.innerHTML = '<div class="rc-cmp-face">' + rkCmpFaceSide(L) +
        '<div class="rc-cmp-vs">vs</div>' + rkCmpFaceSide(R) + '</div>';
    }
    var barsSec = document.getElementById('rkCmpBarsSection');
    var advSec = document.getElementById('rkCmpAdvSection');
    var detSec = document.getElementById('rkCmpDetailsSection');
    var notesSec = document.getElementById('rkCmpNotesSection');
    if (!R) {
      [barsSec, advSec, detSec, notesSec].forEach(function(s) { if (s) s.style.display = 'none'; });
      return;
    }
    // Component head-to-head: only legs both players carry.
    var barRows = [];
    RK_CMP_COMPONENTS.forEach(function(comp) {
      var lv = rkCmpCompVal(L, comp), rv = rkCmpCompVal(R, comp);
      if (lv == null || rv == null) return;
      var li = Math.round(lv), ri = Math.round(rv);
      var lw = Math.max(0, Math.min(100, li)), rw = Math.max(0, Math.min(100, ri));
      barRows.push('<div class="rc-cmp2-row">' +
        '<span class="rc-cmp2-val l' + (li >= ri ? ' win' : '') + '">' + li + '</span>' +
        '<span class="rc-cmp2-bar l"><i class="' + (li >= ri ? 'win' : 'dim') +
          '" style="width:' + lw + '%"></i></span>' +
        '<span class="rc-cmp2-label">' + rkEsc(comp.label) + '</span>' +
        '<span class="rc-cmp2-bar r"><i class="' + (ri >= li ? 'win' : 'dim') +
          '" style="width:' + rw + '%"></i></span>' +
        '<span class="rc-cmp2-val r' + (ri >= li ? ' win' : '') + '">' + ri + '</span></div>');
    });
    var bars = document.getElementById('rkCmpBars');
    if (bars) bars.innerHTML = barRows.length ? barRows.join('')
      : '<div class="rc-empty">No shared component scores.</div>';
    if (barsSec) barsSec.style.display = '';
    // Advanced metrics: both detail arrays merged by label, in the
    // left player's order with right-only labels appended. The side
    // with the higher percentile reads bold; a player missing the
    // metric gets a dash.
    function advOf(side) {
      var dd = (side && side.detail) || {};
      return ((dd.advanced) || []).filter(function(a) {
        return a && a.raw != null && !a.component;
      });
    }
    var byLabel = {}, order = [];
    advOf(L).forEach(function(a) { byLabel[a.label] = { l: a }; order.push(a.label); });
    advOf(R).forEach(function(a) {
      if (byLabel[a.label]) byLabel[a.label].r = a;
      else { byLabel[a.label] = { r: a }; order.push(a.label); }
    });
    var adv = document.getElementById('rkCmpAdv');
    if (adv) {
      adv.innerHTML = order.length ? order.map(function(label) {
        var pair = byLabel[label];
        var lp = pair.l && pair.l.percentile != null && !isNaN(+pair.l.percentile) ? +pair.l.percentile : null;
        var rp = pair.r && pair.r.percentile != null && !isNaN(+pair.r.percentile) ? +pair.r.percentile : null;
        var both = lp != null && rp != null;
        var lHtml = pair.l
          ? '<span class="rc-cmp3-val l' + (both && lp >= rp ? ' win' : '') + '">' + rkEsc(pair.l.raw) + '</span>'
          : '<span class="rc-cmp3-val l rc-cmp3-dash">&ndash;</span>';
        var rHtml = pair.r
          ? '<span class="rc-cmp3-val r' + (both && rp >= lp ? ' win' : '') + '">' + rkEsc(pair.r.raw) + '</span>'
          : '<span class="rc-cmp3-val r rc-cmp3-dash">&ndash;</span>';
        return '<div class="rc-cmp3-row">' + lHtml +
          '<span class="rc-cmp3-label">' + rkEsc(label) + '</span>' + rHtml + '</div>';
      }).join('') : '<div class="rc-empty">No advanced metrics for this pair.</div>';
    }
    if (advSec) advSec.style.display = '';
    // Details: class standing, age, height, weight. Detail values
    // win over the row's (the combined board's ranks are combined
    // ranks; the detail carries class ranks).
    function merged(side) {
      var out = {}, k;
      var rr = (side && side.row) || {}, dd = (side && side.detail) || {};
      for (k in rr) out[k] = rr[k];
      for (k in dd) { if (dd[k] != null && dd[k] !== '') out[k] = dd[k]; }
      return out;
    }
    function standing(side) {
      var m = merged(side);
      var pos = (m.position || '').toUpperCase();
      var yr = m.draft_class_year ? m.draft_class_year + ' class' : '';
      if (m.position_rank && m.position_class_size) {
        return pos + m.position_rank + ' of ' + m.position_class_size + (yr ? ' · ' + yr : '');
      }
      var lbl = rkPosRankLabel((side && side.row) || {});
      return lbl ? lbl + (yr ? ' · ' + yr : '') : '';
    }
    function ageStr(side) {
      var n = parseFloat(merged(side).age);
      return isNaN(n) ? '' : n.toFixed(1) + ' yrs';
    }
    function detVal(v, side) {
      return v ? '<span class="rc-cmp3-val ' + side + '">' + rkEsc(v) + '</span>'
               : '<span class="rc-cmp3-val ' + side + ' rc-cmp3-dash">&ndash;</span>';
    }
    var det = document.getElementById('rkCmpDetails');
    if (det) {
      det.innerHTML = [
        ['Class Standing', standing(L), standing(R)],
        ['Age', ageStr(L), ageStr(R)],
        ['Height', rkHeightStr(merged(L)), rkHeightStr(merged(R))],
        ['Weight', rkWeightStr(merged(L)), rkWeightStr(merged(R))]
      ].map(function(row) {
        return '<div class="rc-cmp3-row">' + detVal(row[1], 'l') +
          '<span class="rc-cmp3-label">' + row[0] + '</span>' + detVal(row[2], 'r') + '</div>';
      }).join('');
    }
    if (detSec) detSec.style.display = '';
    // Scouting Notes: the same key_reasons lines the report card
    // renders, side by side under each player's name. A player with
    // no notes gets a muted dash line, never an empty column.
    var notes = document.getElementById('rkCmpNotes');
    if (notes) {
      notes.innerHTML = '<div class="rc-cmp-notes">' +
        rkCmpNoteCol(L) + rkCmpNoteCol(R) + '</div>';
    }
    if (notesSec) notesSec.style.display = '';
  }

  // One player's compare-notes column: name header, then the note
  // lines parsed exactly as rkRcRenderNotes parses them (same
  // source, same filters, same cap).
  function rkCmpNoteCol(side) {
    var r = (side && side.row) || {}, d = (side && side.detail) || {};
    var src = d.key_reasons || r.key_reasons || '';
    var lines = String(src).split('\n')
      .map(function(l) { return l.trim().replace(/^[·\-•*]\s*/, ''); })
      .filter(function(l) { return l && !/projected pick/i.test(l); })
      .slice(0, 5);
    var body = lines.length
      ? '<ul class="rc-cmp-note-list">' + lines.map(function(l) {
          return '<li>' + rkEsc(l) + '</li>';
        }).join('') + '</ul>'
      : '<p class="rc-cmp-note-none">&ndash;</p>';
    return '<div class="rc-cmp-note-col">' +
      '<div class="rc-cmp-note-name">' + rkEsc(r.name || '') + '</div>' + body + '</div>';
  }

  function rkCmpRenderResults(q) {
    var host = document.getElementById('rkCmpResults');
    if (!host) return;
    var pool = rkCmpState.pool || [];
    var query = String(q || '').trim().toLowerCase();
    var leftId = rkCmpState.left && rkCmpState.left.row.player_id;
    var rightId = rkCmpState.right && rkCmpState.right.row.player_id;
    var rows = pool.filter(function(x) {
      if (!x || x.player_id === leftId) return false;
      if (!query) return true;
      return (x.name || '').toLowerCase().indexOf(query) >= 0 ||
             (x.school || '').toLowerCase().indexOf(query) >= 0;
    }).slice(0, 40);
    if (!rows.length) {
      host.innerHTML = '<div class="rc-cmp-opt-empty">No prospects found.</div>';
      host.style.display = '';
      return;
    }
    host.innerHTML = rows.map(function(x) {
      var g = rkRcGradeOf(x, null);
      var meta = [(x.position || '').toUpperCase(), x.school, x.draft_class_year]
        .filter(Boolean).join(' · ');
      return '<div class="rc-cmp-opt' + (x.player_id === rightId ? ' sel' : '') +
        '" data-cmp-pick="' + rkEsc(x.player_id) + '">' +
        '<span class="rc-cmp-opt-main"><span class="rc-cmp-opt-name">' +
          rkEsc(x.name || '') + '</span>' +
        '<span class="rc-cmp-opt-meta">' + rkEsc(meta) + '</span></span>' +
        '<span class="rc-cmp-opt-grade">' + (g == null ? '' : g.toFixed(1)) + '</span></div>';
    }).join('');
    host.style.display = '';
  }

  function rkCmpPick(pid) {
    var row = null;
    (rkCmpState.pool || []).forEach(function(x) { if (x.player_id === pid) row = x; });
    if (!row) return;
    rkCmpState.right = { row: row, detail: null };
    var input = document.getElementById('rkCmpSearch');
    if (input) input.value = row.name || '';
    var host = document.getElementById('rkCmpResults');
    if (host) host.style.display = 'none';
    rkCmpRender();
    var yearQ = row.draft_class_year || rkDraftYear || '';
    fetch('/api/prospects/player/' + encodeURIComponent(pid) + '?year=' + encodeURIComponent(yearQ))
      .then(function(res){ return res.json(); })
      .then(function(d) {
        if (rkCmpState.right && rkCmpState.right.row.player_id === pid) {
          rkCmpState.right.detail = d || {};
          rkCmpRender();
        }
      })
      .catch(function() {});
  }

  function rkCmpBuildView(view) {
    view.innerHTML =
      '<div class="rc-cmp-view">' +
        '<div class="rc-cmp-top">' +
          '<button class="rc-cmp-btn" data-cmp-back="1">&larr; Back</button>' +
          '<span class="rc-cmp-title">Compare Prospects</span>' +
          '<button class="rc-icon-btn rc-cmp-close" onclick="rkCloseModal()" aria-label="Close">&times;</button>' +
        '</div>' +
        '<div class="rc-cmp-picker">' +
          '<div class="rc-cmp-pick-fixed" id="rkCmpPickName"></div>' +
          '<button class="rc-cmp-btn" data-cmp-swap="1">Swap</button>' +
          '<div class="rc-cmp-search">' +
            '<input id="rkCmpSearch" type="text" placeholder="Search prospects" autocomplete="off">' +
            '<div class="rc-cmp-results" id="rkCmpResults" style="display:none"></div>' +
          '</div>' +
        '</div>' +
        '<div id="rkCmpFace"></div>' +
        '<section class="rc-section" id="rkCmpBarsSection" style="display:none">' +
          '<div class="rc-sec-head"><h3>Component Scores</h3></div>' +
          '<div id="rkCmpBars"></div>' +
        '</section>' +
        '<section class="rc-section" id="rkCmpAdvSection" style="display:none">' +
          '<div class="rc-sec-head"><h3>Advanced Metrics</h3></div>' +
          '<div id="rkCmpAdv"></div>' +
        '</section>' +
        '<section class="rc-section" id="rkCmpDetailsSection" style="display:none">' +
          '<div class="rc-sec-head"><h3>Details</h3></div>' +
          '<div id="rkCmpDetails"></div>' +
        '</section>' +
        '<section class="rc-section" id="rkCmpNotesSection" style="display:none">' +
          '<div class="rc-sec-head"><h3>Scouting Notes</h3></div>' +
          '<div id="rkCmpNotes"></div>' +
        '</section>' +
      '</div>';
    view.querySelector('[data-cmp-back]').addEventListener('click', rkCmpClose);
    view.querySelector('[data-cmp-swap]').addEventListener('click', function() {
      if (!rkCmpState.right) return;
      var t = rkCmpState.left;
      rkCmpState.left = rkCmpState.right;
      rkCmpState.right = t;
      var input = document.getElementById('rkCmpSearch');
      if (input) input.value = rkCmpState.right ? (rkCmpState.right.row.name || '') : '';
      rkCmpRender();
    });
    var input = view.querySelector('#rkCmpSearch');
    input.addEventListener('input', function() { rkCmpRenderResults(input.value); });
    input.addEventListener('focus', function() { rkCmpRenderResults(input.value); });
    input.addEventListener('blur', function() {
      setTimeout(function() {
        var host = document.getElementById('rkCmpResults');
        if (host) host.style.display = 'none';
      }, 150);
    });
    view.querySelector('#rkCmpResults').addEventListener('mousedown', function(ev) {
      var opt = ev.target.closest('[data-cmp-pick]');
      if (opt) rkCmpPick(opt.getAttribute('data-cmp-pick'));
    });
  }

  function rkCmpOpen() {
    var content = document.getElementById('rkModalContent');
    var view = document.getElementById('rkCompareView');
    if (!content || !view) return;
    rkCmpBuildView(view);
    Array.prototype.forEach.call(content.children, function(ch) {
      if (ch !== view) ch.style.display = 'none';
    });
    view.style.display = '';
    content.scrollTop = 0;
    rkCmpRender();
    rkCmpPoolRows(function() {});
  }

  function rkCmpClose() {
    var content = document.getElementById('rkModalContent');
    var view = document.getElementById('rkCompareView');
    if (!content || !view) return;
    view.style.display = 'none';
    Array.prototype.forEach.call(content.children, function(ch) {
      if (ch !== view) ch.style.display = '';
    });
    content.scrollTop = 0;
  }

  // Grade Breakdown: the four component SCORES (the stored leg
  // scores themselves), as two-line rows. This panel used to print
  // component percentiles, whose production driver ranked a
  // different season than the leg prices, and a generated read line
  // converted that artifact into a false scouting claim (the Becker
  // display audit, 2026-11-28): both are gone. Production carries a
  // one-line basis naming the season it was priced from. A component
  // with no score hides its row; the section hides when none survive.
  var RK_RC_COMPONENTS = [
    { key: 'production', label: 'Production' },
    { key: 'efficiency', label: 'Efficiency' },
    { key: 'breakout', label: 'Breakout' },
    { key: 'competition', label: 'Competition' }
  ];

  // Component scores: the detail bundle's component_scores win; the
  // payload's own stored leg-score fields are the first-paint
  // fallback (same fields, same values).
  function rkComponentScores(r, d) {
    if (d && d.component_scores) return d.component_scores;
    var map = { production: 'production_score', efficiency: 'efficiency_score',
                breakout: 'breakout_profile_score', competition: 'competition_score' };
    var out = {};
    Object.keys(map).forEach(function(k) {
      var v = (d && d[map[k]] != null && d[map[k]] !== '') ? d[map[k]]
        : (r ? r[map[k]] : null);
      if (v != null && v !== '') out[k] = v;
    });
    return out;
  }

  function rkRcRenderGrade(r, d) {
    var host = document.getElementById('rkRcGradeBreakdown');
    var section = document.getElementById('rkRcGradeSection');
    if (!host) return;
    var scores = rkComponentScores(r, d);
    var rows = [];
    RK_RC_COMPONENTS.forEach(function(c) {
      var v = scores ? scores[c.key] : null;
      if (v == null || v === '' || isNaN(+v)) return;
      rows.push({ key: c.key, label: c.label, score: Math.round(+v) });
    });
    if (!rows.length) {
      host.innerHTML = '';
      if (section) section.style.display = 'none';
      return;
    }
    var basis = (d && d.production_basis) || '';
    var html = rows.map(function(x) {
      var w = Math.max(0, Math.min(100, x.score));
      var out = '<div class="rc-gb-row"><div class="rc-gb-line1"><span class="rc-gb-name">' +
        rkEsc(x.label) + '</span><span class="rc-gb-val">' + x.score + '</span></div>' +
        '<span class="rc-mbar"><i style="width:' + w + '%"></i></span>';
      if (x.key === 'production' && basis) {
        out += '<p class="rc-gb-basis">' + rkEsc(basis) + '</p>';
      }
      return out + '</div>';
    }).join('');
    host.innerHTML = html;
    var side = document.getElementById('rkRcGradeSide');
    if (side) side.textContent = 'Component scores';
    if (section) section.style.display = '';
  }

  // Cohort strip: the historical hit-rate distribution for the
  // player's own grade window at his position, computed server-side
  // from the archive classes with complete four-year outcomes. A
  // stacked bar of best-season finishes — strongest sky for the
  // top tier, stepping down to the faintest outside segment —
  // with a one-line legend under it; absent when the payload
  // carries no cohort (small samples are suppressed server-side,
  // never estimated).
  function rkRcRenderCohort(r, d) {
    var host = document.getElementById('rkRcCohort');
    if (!host) return;
    var metaEl = host.querySelector('.rc-cohort-meta');
    var barEl = host.querySelector('.rc-cohort-bar');
    var legEl = host.querySelector('.rc-cohort-legend');
    var c = d && d.cohort;
    if (!c || !c.tiers || !c.tiers.length) {
      host.style.display = 'none';
      if (metaEl) metaEl.textContent = '';
      if (barEl) barEl.innerHTML = '';
      if (legEl) legEl.innerHTML = '';
      host.removeAttribute('title');
      return;
    }
    if (metaEl) metaEl.textContent = c.meta || '';
    var bar = '', leg = '';
    c.tiers.forEach(function(t, i) {
      var pctTxt = Math.round(t.share) + '%';
      bar += '<i class="rc-cohort-seg t' + (i + 1) +
        '" style="width:' + t.share + '%" title="' +
        rkEsc(t.label + ': ' + pctTxt + ' of the cohort (' +
          t.count + ' of ' + c.n + ')') + '"></i>';
      leg += '<span class="rc-cohort-leg"><i class="rc-cohort-chip t' +
        (i + 1) + '"></i>' + rkEsc(t.label) +
        (t.share >= 7 ? ' <b>' + pctTxt + '</b>' : '') + '</span>';
    });
    if (barEl) barEl.innerHTML = bar;
    if (legEl) legEl.innerHTML = leg;
    if (c.basis) host.title = c.basis;
    else host.removeAttribute('title');
    host.style.display = '';
  }

  // Grade meta: the within-class z-score and the grade
  // trajectory as two label-over-value stat cells at the top of
  // Grade Breakdown, split by a hairline in the section's own
  // row language. Each cell renders only when the payload
  // carries it; the movement cell bolds the two scores and
  // leaves the date muted, with no directional tint.
  var RK_RC_MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  function rkRcRenderGradeMeta(r, d) {
    var host = document.getElementById('rkRcGradeMeta');
    if (!host) return;
    var cells = [];
    var z = d && d.class_z != null && d.class_z !== '' ? +d.class_z : NaN;
    if (!isNaN(z)) {
      cells.push('<div class="rc-gm-stat"><div class="rc-gm-label">' +
        'Class Z-Score</div><div class="rc-gm-line"><b>' +
        z.toFixed(2) + '</b></div></div>');
    }
    var t = d && d.trajectory;
    if (t && t.from_date && t.from_score != null && t.to_score != null) {
      var dt = new Date(String(t.from_date) + 'T12:00:00');
      if (!isNaN(dt.getTime())) {
        cells.push('<div class="rc-gm-stat"><div class="rc-gm-label">' +
          'Grade Trend</div><div class="rc-gm-line"><b>' +
          (+t.from_score).toFixed(1) + '</b> on ' +
          RK_RC_MONTHS[dt.getMonth()] + ' ' + dt.getDate() +
          ' <span class="rc-gm-arrow">\u2192</span> <b>' +
          (+t.to_score).toFixed(1) + '</b> now</div></div>');
      }
    }
    if (!cells.length) {
      host.style.display = 'none';
      host.innerHTML = '';
      return;
    }
    host.innerHTML = cells.join('');
    host.style.display = '';
  }

  // Production by Year: the primary per-game rate for every stored
  // season, scaled to the peak; the in-progress season's bar is sky
  // and labeled. Trend chip compares the first and latest seasons.
  function rkRcRenderChart(r, d) {
    var host = document.getElementById('rkRcChart');
    if (!host) return;
    var lines = ((d && d.season_lines) || []).filter(function(l) { return l.rate != null; });
    var trend = document.getElementById('rkRcTrend');
    if (!lines.length) {
      host.innerHTML = '<div class="rc-empty">No season rates yet.</div>';
      if (trend) { trend.style.display = 'none'; trend.innerHTML = ''; }
      return;
    }
    var peak = 0;
    lines.forEach(function(l) { if (+l.rate > peak) peak = +l.rate; });
    var cols = 'repeat(' + lines.length + ', 1fr)';
    // Bars scale to the peak rate: a 120px ceiling on phones (the
    // value label rides above the bar inside the column, so the
    // tallest season never crowds the section head), 168px on
    // wider layouts.
    var maxH = window.innerWidth <= 860 ? 120 : 168;
    var bars = '', labels = '';
    lines.forEach(function(l) {
      var h = peak > 0 ? Math.max(14, Math.round((+l.rate) / peak * maxH)) : 14;
      bars += '<div class="rc-barcol"><div class="rc-barval' +
        (l.in_progress ? ' live' : '') + '">' + (+l.rate).toFixed(1) + '</div>' +
        '<div class="rc-bar' + (l.in_progress ? ' live' : '') +
        '" style="height:' + h + 'px"></div></div>';
      var detail = [l.team, l.gp != null ? l.gp + ' games' : '']
        .filter(Boolean).join(' · ');
      labels += '<div class="rc-barlab"><div class="rc-yr' +
        (l.in_progress ? ' liveyr' : '') + '">' + l.season + '</div>' +
        (detail ? '<div class="rc-detail">' + rkEsc(detail) + '</div>' : '') +
        '</div>';
    });
    host.innerHTML =
      '<p class="rc-subline">' + rkEsc(lines[0].rate_label || '') + ', by season</p>' +
      '<div class="rc-chart" style="grid-template-columns:' + cols + '">' + bars + '</div>' +
      '<div class="rc-barlabels" style="grid-template-columns:' + cols + '">' + labels + '</div>';
    if (trend) {
      var t = '';
      if (lines.length >= 2) {
        var f = lines[0], last = lines[lines.length - 1];
        if (+f.rate > 0) {
          var chg = Math.round(((+last.rate) - (+f.rate)) / (+f.rate) * 100);
          if (Math.abs(chg) >= 1) {
            t = 'Trend <b>' + (chg > 0 ? '+' : '') + chg + '% per-game vs ' + f.season + '</b>';
            trend.className = 'rc-trend' + (chg > 0 ? '' : ' down');
          }
        }
      }
      trend.innerHTML = t;
      trend.style.display = t ? '' : 'none';
    }
  }

  // Per-season dominator (fraction) from the detail bundle's
  // advanced_seasons, keyed by season year.
  function rkRcDomBySeason(d) {
    var by = {};
    ((d && d.advanced_seasons) || []).forEach(function(a) {
      if (a && a.season != null && a.dominator != null && a.dominator !== '') {
        by[a.season] = +a.dominator;
      }
    });
    return by;
  }

  // Year-over-year change of the primary per-game rate, as a signed
  // rounded percent; null when it cannot be computed or is flat.
  function rkRcRateDelta(lines, idx) {
    if (idx <= 0) return null;
    var prev = lines[idx - 1], cur = lines[idx];
    if (!prev || prev.rate == null || cur.rate == null || +prev.rate <= 0) return null;
    var dlt = Math.round(((+cur.rate) - (+prev.rate)) / (+prev.rate) * 100);
    return dlt !== 0 ? dlt : null;
  }

  function rkRcDeltaHtml(dlt) {
    if (dlt === null) return '';
    return '<span class="rc-yds-delta' + (dlt < 0 ? ' neg' : '') + '">' +
      (dlt > 0 ? '+' : '') + dlt + '%</span>';
  }

  // Season Lines, phone rendering: a strict grid of Season | GP |
  // Tgt/G | Yds/G | Yds/Rec | Dom | Prod on shared column edges. Columns
  // with no data anywhere stay out (the Dom column hides when no
  // season carries a dominator); the live season reads from its
  // tinted row and sky year alone, no pill.
  function rkRcSeasonGrid(lines, d, domBy) {
    var cols = (d && d.season_line_columns) || [];
    function colByLabel(re) {
      for (var i = 0; i < cols.length; i++) {
        if (re.test(cols[i].label || '')) return cols[i];
      }
      return null;
    }
    function cellVal(l, c) {
      var v = (l.cells || {})[c.key];
      return v != null ? (+v).toFixed(c.dp || 1) : '-';
    }
    var plan = [
      { h: 'Season', w: 'minmax(44px,1fr)', cls: 'rc-sg-season',
        val: function(l) { return String(l.season); } },
      { h: 'GP', w: '22px',
        val: function(l) { return l.gp != null ? String(l.gp) : '-'; } }
    ];
    var tgtCol = colByLabel(new RegExp('^Tgt/G$'));
    if (tgtCol) {
      plan.push({ h: 'Tgt/G', w: '32px',
        val: function(l) { return cellVal(l, tgtCol); } });
    }
    plan.push({ h: 'Yds/G', w: '42px', yds: true,
      val: function(l) { return l.rate != null ? (+l.rate).toFixed(1) : '-'; } });
    var yprCol = colByLabel(new RegExp('^Yds/(Rec|Carry)$'));
    if (yprCol) {
      plan.push({ h: yprCol.label, w: '58px',
        val: function(l) { return cellVal(l, yprCol); } });
    }
    var showDom = lines.some(function(l) { return domBy[l.season] != null; });
    if (showDom) {
      plan.push({ h: 'Dom', w: '27px',
        val: function(l) {
          var v = domBy[l.season];
          return v != null ? Math.round(v * 100) + '%' : '-';
        } });
    }
    // Prod column: the priced season's production price with a
    // plain "Priced" text marker under it; muted dash elsewhere.
    plan.push({ h: 'Prod', w: '36px', html: true,
      val: function(l) {
        return (l.priced && l.prod_price != null)
          ? (+l.prod_price).toFixed(1) + '<br><span class="rc-priced">Priced</span>'
          : '<span class="rc-prod-dash">-</span>';
      } });
    var tpl = plan.map(function(c) { return c.w; }).join(' ');
    var html = '<div class="rc-sg-row rc-sg-head" style="grid-template-columns:' + tpl + '">' +
      plan.map(function(c) {
        return '<span class="rc-sg-h' + (c.cls ? ' ' + c.cls : '') +
          '" data-col="' + rkEsc(c.h) + '">' + rkEsc(c.h) + '</span>';
      }).join('') + '</div>';
    lines.forEach(function(l, idx) {
      html += '<div class="rc-sg-row' + (l.in_progress ? ' live' : '') +
        (idx === lines.length - 1 ? ' rc-sg-last' : '') +
        '" style="grid-template-columns:' + tpl + '">' +
        plan.map(function(c) {
          var inner = c.html ? c.val(l) : rkEsc(c.val(l));
          if (c.yds) {
            var dlt = rkRcRateDelta(lines, idx);
            if (dlt !== null) {
              inner = '<span class="rc-yds-val">' + inner + '</span>' +
                rkRcDeltaHtml(dlt);
            }
          }
          return '<span class="rc-sg-c' + (c.cls ? ' ' + c.cls : '') +
            '" data-col="' + rkEsc(c.h) + '">' + inner + '</span>';
        }).join('') + '</div>';
    });
    return html;
  }

  // Season Lines: the desktop table (the overview column set from
  // the API's season_line_columns, per-game rates only, IN PROGRESS
  // pill on the live season, a Dom column and a quiet YoY delta in
  // the rate column) plus the phone grid. Each layout shows one.
  function rkRcRenderSeasonTable(r, d) {
    var host = document.getElementById('rkRcSeasonTable');
    if (!host) return;
    var lines = (d && d.season_lines) || [];
    // Archive modals hide this section at open (past classes used
    // to carry no season lines at all); now that archive details
    // can carry them, the section follows the payload for archive
    // rows: shown when lines exist, kept absent when they do not.
    // Live rows keep the open-time behavior untouched.
    if (r && r.archive && host.closest) {
      var section = host.closest('.rc-sec-season');
      if (section) section.style.display = lines.length ? '' : 'none';
    }
    if (!lines.length) {
      host.innerHTML = '<div class="rc-empty">No season lines yet.</div>';
      return;
    }
    var cols = (d && d.season_line_columns) || [];
    var useCols = cols.filter(function(c) { return c.ov; });
    if (!useCols.length) {
      useCols = [{ key: '__rate', label: lines[0].rate_label || '', dp: 1 }];
    }
    var domBy = rkRcDomBySeason(d);
    var showDom = lines.some(function(l) { return domBy[l.season] != null; });
    // The rate column is the overview column whose label matches
    // the primary rate's label (WR/TE/QB); where no column carries
    // it (RB scrimmage rate), the desktop table skips the delta.
    var rateColIdx = -1;
    useCols.forEach(function(c, ci) {
      if (rateColIdx < 0 && c.label && c.label === lines[0].rate_label) rateColIdx = ci;
    });
    var html = '<div class="rk-table-scroll rc-season-desktop"><table class="rc-table"><thead><tr>' +
      '<th>Season</th><th>GP</th>' +
      useCols.map(function(c) { return '<th>' + rkEsc(c.label) + '</th>'; }).join('') +
      (showDom ? '<th>Dom</th>' : '') +
      '<th>Prod</th>' +
      '</tr></thead><tbody>';
    lines.forEach(function(l, li) {
      html += '<tr' + (l.in_progress ? ' class="live"' : '') + '><td>' + l.season +
        '</td>' +
        '<td>' + (l.gp != null ? l.gp : '-') + '</td>' +
        useCols.map(function(c, ci) {
          var v = c.key === '__rate' ? l.rate : (l.cells || {})[c.key];
          var txt = v != null ? (+v).toFixed(c.dp || 1) : '-';
          if (ci === rateColIdx) {
            var dlt = rkRcRateDelta(lines, li);
            if (dlt !== null) {
              return '<td><span class="rc-yds-val">' + txt + '</span>' +
                rkRcDeltaHtml(dlt) + '</td>';
            }
          }
          return '<td>' + txt + '</td>';
        }).join('') +
        (showDom
          ? '<td>' + (domBy[l.season] != null
              ? Math.round(domBy[l.season] * 100) + '%' : '-') + '</td>'
          : '') +
        // Prod column: only the priced season carries its production
        // price, with a plain "Priced" text marker; every other
        // season shows a muted dash.
        (l.priced && l.prod_price != null
          ? '<td>' + (+l.prod_price).toFixed(1) +
            ' <span class="rc-priced">Priced</span></td>'
          : '<td><span class="rc-prod-dash">-</span></td>') +
        '</tr>';
    });
    html += '</tbody></table></div>' +
      '<div class="rc-season-grid">' + rkRcSeasonGrid(lines, d, domBy) + '</div>';
    host.innerHTML = html;
  }

  // Game Log: the stored per-game lines for EVERY season that
  // clears the coverage gate, stacked latest-first in the site
  // game log's season-card pattern (latest season expanded,
  // earlier seasons behind their own year toggles). Columns
  // mirror the standard log's per-position groups (Passing /
  // Rushing / Receiving): a column shows only when at least one
  // game that season has a value for it, and a cell with no
  // recorded value renders a dash, never a zero. The section
  // itself starts collapsed (its head is the disclosure toggle):
  // a 12-plus-row table mid-modal must not push the Target Map
  // and Metric Breakdown a full screen down. No gated games ->
  // the section stays hidden.
  function rkRcRenderGameLog(r, d) {
    var section = document.getElementById('rkRcGameLogSection');
    var host = document.getElementById('rkRcGameLog');
    if (!section || !host) return;
    var pbp = (d && d.pbp_derived) || null;
    var seasons = (pbp && pbp.games_by_season) || [];
    if (!seasons.length && pbp && pbp.games && pbp.games.length) {
      seasons = [{ season: pbp.logs_season, games: pbp.games }];
    }
    if (!seasons.length) {
      section.style.display = 'none';
      host.innerHTML = '';
      return;
    }
    var pos = (r.position || '').toUpperCase();
    var R1 = function(v) { return (Math.round(v * 10) / 10).toFixed(1); };
    var R2 = function(v) { return (Math.round(v * 100) / 100).toFixed(2); };
    function rate(g, nk, dk) {
      var dn = g[dk];
      if (dn == null || dn === 0 || g[nk] == null) return null;
      return g[nk] / dn;
    }
    // Column: label, per-game value (null = no recorded value),
    // formatter, totals kind ('sum', or 'rate' recomputed from
    // the summed numerator/denominator keys), and a core flag:
    // a group's core volume column (Att / Car / Tar / Rec) stays
    // visible even when no game that season has a value for it -
    // its cells render dashes - while every other column follows
    // the standard rule and shows only when a game has a value.
    function col(label, get, fmt, tot, nk, dk, core) {
      return { label: label, get: get, fmt: fmt, tot: tot, nk: nk, dk: dk, core: !!core };
    }
    function totalFor(c, games) {
      var i, v;
      if (c.tot === 'rate') {
        var n = 0, dn = 0, seen = false;
        for (i = 0; i < games.length; i++) {
          if (games[i][c.nk] != null && games[i][c.dk] != null) {
            n += games[i][c.nk]; dn += games[i][c.dk]; seen = true;
          }
        }
        return seen && dn ? n / dn : null;
      }
      var s = 0, any = false;
      for (i = 0; i < games.length; i++) {
        v = c.get(games[i]);
        if (v != null) { s += v; any = true; }
      }
      return any ? s : null;
    }
    function groupsFor(games) {
      function anyVal(get) {
        return games.some(function(g) { return get(g) != null; });
      }
      function anyStat(keys) {
        return games.some(function(g) {
          return keys.some(function(k) { return !!g[k]; });
        });
      }
      function vis(cols) {
        return cols.filter(function(c) { return c.core || anyVal(c.get); });
      }
      var pass = [
        col('Att', function(g) { return g.pass_att; }, String, 'sum', null, null, true),
        col('Cmp', function(g) { return g.pass_cmp; }, String, 'sum'),
        col('Yd', function(g) { return g.pass_yds; }, String, 'sum'),
        col('Y/A', function(g) { return rate(g, 'pass_yds', 'pass_att'); },
            R1, 'rate', 'pass_yds', 'pass_att'),
        col('TD', function(g) { return g.pass_td; }, String, 'sum'),
        col('INT', function(g) { return g.pass_int; }, String, 'sum')
      ];
      var rush = [
        col('Car', function(g) { return g.rush_att; }, String, 'sum', null, null, true),
        col('Yd', function(g) { return g.rush_yds; }, String, 'sum'),
        col('Yd/A', function(g) { return rate(g, 'rush_yds', 'rush_att'); },
            R2, 'rate', 'rush_yds', 'rush_att'),
        col('TD', function(g) { return g.rush_td; }, String, 'sum')
      ];
      var rec = [
        col('Tar', function(g) { return g.targets; }, String, 'sum', null, null, true),
        col('Rec', function(g) { return g.receptions; }, String, 'sum', null, null, true),
        col('Yd', function(g) { return g.rec_yds; }, String, 'sum'),
        col('TD', function(g) { return g.rec_td; }, String, 'sum'),
        col('YPT', function(g) { return rate(g, 'rec_yds', 'targets'); },
            R2, 'rate', 'rec_yds', 'targets')
      ];
      var byLabel = {};
      var pc = vis(pass);
      if ((pos === 'QB' || anyStat(['pass_att', 'pass_yds', 'pass_td', 'pass_int'])) && pc.length)
        byLabel.Passing = { label: 'Passing', cols: pc };
      var rc = vis(rush);
      if ((pos === 'RB' || anyStat(['rush_att', 'rush_yds', 'rush_td'])) && rc.length)
        byLabel.Rushing = { label: 'Rushing', cols: rc };
      var vc = vis(rec);
      if ((pos === 'RB' || pos === 'WR' || pos === 'TE' ||
           anyStat(['targets', 'receptions', 'rec_yds', 'rec_td'])) && vc.length)
        byLabel.Receiving = { label: 'Receiving', cols: vc };
      // Group order leads with the player's primary stat: a back's
      // log opens on Rushing, a receiver's on Receiving, a
      // quarterback's on Passing. Every group that clears its gate
      // still renders; only the sequence changes.
      var order = pos === 'RB' ? ['Rushing', 'Receiving', 'Passing']
        : (pos === 'WR' || pos === 'TE') ? ['Receiving', 'Rushing', 'Passing']
        : ['Passing', 'Rushing', 'Receiving'];
      return order.filter(function(l) { return byLabel[l]; })
        .map(function(l) { return byLabel[l]; });
    }
    function seasonHTML(sg, expanded) {
      var games = sg.games || [];
      var groups = groupsFor(games);
      var allCols = [];
      groups.forEach(function(gr) {
        gr.cols.forEach(function(c) { allCols.push(c); });
      });
      var html = '<div class="rc-gamelog-year' + (expanded ? ' open' : '') + '">' +
        '<button type="button" class="rc-gamelog-year-head" data-rk-gamelog-year aria-expanded="' +
          (expanded ? 'true' : 'false') + '">' +
          '<span class="rc-gamelog-year-title">' + sg.season + ' Season</span>' +
          '<span class="rc-gamelog-year-meta">' + games.length +
            (games.length === 1 ? ' game' : ' games') + '</span>' +
          '<span class="rc-gamelog-chev" aria-hidden="true">&rsaquo;</span>' +
        '</button>' +
        '<div class="rc-gamelog-year-body"' + (expanded ? '' : ' hidden') + '>' +
        '<div class="rc-gamelog-year-body-in">' +
        '<div class="rk-table-scroll"><table class="rc-table rc-gamelog-table">' +
        '<thead><tr class="grp"><th></th>' +
        groups.map(function(gr) {
          return '<th colspan="' + gr.cols.length + '">' + gr.label + '</th>';
        }).join('') +
        '</tr><tr class="cols"><th>Opponent</th>' +
        allCols.map(function(c) { return '<th>' + c.label + '</th>'; }).join('') +
        '</tr></thead><tbody>';
      games.forEach(function(g) {
        html += '<tr><td>' + rkEsc(g.opp || '') + '</td>' +
          allCols.map(function(c) {
            var v = c.get(g);
            return '<td>' + (v == null ? '-' : c.fmt(v)) + '</td>';
          }).join('') + '</tr>';
      });
      html += '</tbody><tfoot><tr><td>Total</td>' +
        allCols.map(function(c) {
          var t = totalFor(c, games);
          return '<td>' + (t == null ? '-' : c.fmt(t)) + '</td>';
        }).join('') + '</tr></tfoot></table></div></div></div></div>';
      return html;
    }
    host.innerHTML = seasons.map(function(sg, i) {
      return seasonHTML(sg, false);
    }).join('');
    var heads = host.querySelectorAll('[data-rk-gamelog-year]');
    for (var hi = 0; hi < heads.length; hi++) {
      heads[hi].addEventListener('click', function() {
        var year = this.parentNode;
        var body = year.querySelector('.rc-gamelog-year-body');
        var open = this.getAttribute('aria-expanded') === 'true';
        this.setAttribute('aria-expanded', open ? 'false' : 'true');
        if (!body) return;
        if (open) {
          year.classList.remove('open');
          // Let the close transition finish before the body leaves
          // the layout; reduced motion (and a missing matchMedia)
          // hides it on the spot. A reopen inside the window
          // cancels the hide via the class check.
          var reduce = window.matchMedia &&
            window.matchMedia('(prefers-reduced-motion: reduce)').matches;
          if (reduce) {
            body.hidden = true;
          } else {
            setTimeout(function() {
              if (!year.classList.contains('open')) body.hidden = true;
            }, 240);
          }
        } else {
          body.hidden = false;
          // Reflow once so the grid-rows transition starts from
          // the collapsed track instead of jumping to full height.
          void body.offsetWidth;
          year.classList.add('open');
        }
      });
    }
    var meta = document.getElementById('rkRcGameLogMeta');
    if (meta) {
      var total = 0;
      seasons.forEach(function(sg) { total += (sg.games || []).length; });
      if (seasons.length > 1) {
        meta.textContent = seasons[seasons.length - 1].season + '-' +
          seasons[0].season + ' · ' + total + ' games';
      } else {
        meta.textContent = (seasons[0].season ? seasons[0].season + ' season · ' : '') +
          total + (total === 1 ? ' game' : ' games');
      }
    }
    section.style.display = '';
  }

  // Metric Breakdown groups: every advanced row the API builds for
  // the position lands in exactly one group by its nature; a row the
  // map does not name falls to Context. Component-score rows never
  // render here (they are grades, not stored-stat metrics).
  var RK_RC_GROUPS = [
    { label: 'Production', keys: ['Dominator', 'Best Dominator', 'Mkt Share', 'Market Share',
        'Best Mkt Share', 'Best TD Share',
        'TD Share', 'Rec Yds/Gm', 'Rec Yds/Game', 'Scrim Yds/Gm', 'Rush Yds/Gm', 'Rush TDs',
        'Best Scrim Yds/Gm', 'Best Rush Yds/Gm', 'Best Rush TDs'] },
    { label: 'Efficiency', keys: ['Yds/Rec', 'Career Yds/Rec', 'Catch%', 'Catch Rate',
        'Best Yds/Rec', 'Best Catch%', 'Best Yds/Carry', 'Best Cmp%', 'Best TD:INT',
        'Best Yds/Att', 'Best AY/A',
        'Yds/Carry', 'Cmp%', 'TD:INT', 'Yds/Att', 'AY/A', 'WEPA',
        'Carries of 12+ yards', 'Carries of 20+ yards', 'Stuff rate vs. teammates',
        'Air yards per catch', 'YAC per reception'] },
    { label: 'Context', keys: ['Breakout Age', 'Tgt/Gm', 'Best Tgt/Gm', 'Targets/Game', 'Speed Score',
        'Median game', 'Boom games', 'Vs top-10 defenses', 'Top-3 play share'] },
    { label: 'Usage', keys: ['Red-zone target share', 'Red-zone carry share',
        'Carries inside the 5', 'Third-down target share', 'Third-down carry share',
        'Targets while trailing', 'Carries while trailing'] }
  ];

  // One line per metric: name, value, then the percentile bar and
  // label where the row has one (a row without a percentile renders
  // no bar at all, never an empty track or a dash).  A leading
  // "N of M" in a derived row's detail is the fraction behind its
  // share value and rides the value as muted same-line text; every
  // other detail is provenance, stated once over the section by
  // rkRcRenderMetrics instead of stacked under each name.
  function rkRcMetricRow(a) {
    var pct = a.percentile != null && a.percentile !== '' && !isNaN(+a.percentile)
      ? +a.percentile : null;
    var frac = null;
    if (a.detail) {
      var fm = /^(\d+) of (\d+)\b/.exec(String(a.detail));
      if (fm) frac = fm[1] + ' of ' + fm[2];
    }
    return '<div class="rc-metric-row' + (pct == null ? ' rc-row-nopct' : '') + '">' +
      '<span class="rc-m-name">' + rkEsc(a.label) +
        (a.season != null && a.season !== ''
          ? '<span class="rc-m-season">' + rkEsc(String(a.season)) + '</span>'
          : '') +
      '</span>' +
      '<span class="rc-m-val">' + rkEsc(a.raw) +
        (frac ? '<span class="rc-m-frac"> &middot; ' + frac + '</span>' : '') +
      '</span>' +
      (pct != null
        ? '<span class="rc-mbar"><i style="width:' + pct + '%"></i></span>' +
          '<span class="rc-mpct' + (pct >= 90 ? ' high' : '') + '">' +
            rkOrdinal(pct) + '<span class="rc-mpct-word"> percentile</span></span>'
        : '') +
      '</div>';
  }

  // Conference for the Context group's Competition row: the latest
  // completed season's stored conference (the same season the old
  // percentile panel anchored its Competition sub-line to).
  function rkRcConference(d) {
    var lines = (d && d.season_lines) || [];
    var line = null;
    for (var i = lines.length - 1; i >= 0; i--) {
      if (!lines[i].in_progress) { line = lines[i]; break; }
    }
    if (!line && lines.length) line = lines[lines.length - 1];
    if (!line) return '';
    var srow = null;
    ((d && d.seasons) || []).forEach(function(s) {
      if (s.season == line.season) srow = s;
    });
    return srow && srow.conference ? String(srow.conference) : '';
  }

  // Target map: targets by depth x direction for the detail's
  // target_zones season (WR/TE only).  The section renders only when
  // the splits cover at least 60% of the games he played; otherwise
  // it stays hidden outright, never shown as a partial placeholder.
  function rkRcRenderTargetMap(r, d) {
    var section = document.getElementById('rkRcTargetMapSection');
    var host = document.getElementById('rkRcTargetMap');
    if (!section || !host) return;
    var pos = (r.position || '').toUpperCase();
    var z = d && d.target_zones;
    var classified = 0;
    if (z && z.cells) z.cells.forEach(function(c) { classified += c.targets || 0; });
    var ok = z && (pos === 'WR' || pos === 'TE') && z.games_played > 0 &&
      z.games_covered >= 0.6 * z.games_played && classified > 0;
    if (!ok) { section.style.display = 'none'; host.innerHTML = ''; return; }
    var tm = z.target_map;
    if (tm && tm.zones && typeof _cmpRoleMapHTML === 'function' &&
        typeof _zmapTargetHTML === 'function' &&
        typeof _cmpRoleState === 'function') {
      // Parity composition (migration 069): render the Roles target
      // map itself - same shell, tile grid and summary strip -
      // registered where its mode toggle and zone popover look
      // payloads up (the prospect id is a non-numeric slug, so it
      // can never collide with an NFL player id in the registry).
      // The shell carries its own "Target map" head, so the
      // section's sec-head hides on this path only.  The coverage
      // line stays under the map: college splits are
      // coverage-gated in a way NFL play-by-play is not.
      var pid = String(r.player_id || '');
      var view = { player_id: pid, target_map: tm };
      window._roleDataByPid = window._roleDataByPid || {};
      window._roleDataByPid[pid] = view;
      var head = section.querySelector('.rc-sec-head');
      if (head) head.style.display = 'none';
      host.innerHTML = _cmpRoleMapHTML(view, false) +
        '<p class="rc-zmap-cap">' + z.season + ' season &middot; from ' +
        z.games_covered + ' of ' + z.games_played + ' games</p>';
      section.style.display = '';
      return;
    }
    var head2 = section.querySelector('.rc-sec-head');
    if (head2) head2.style.display = '';
    var byCell = {};
    z.cells.forEach(function(c) {
      byCell[c.depth + '|' + c.direction] = c;
    });
    var depths = [['deep', 'Deep'], ['intermediate', 'Intermediate'],
                  ['short', 'Short'], ['behind', 'Behind the line']];
    var dirs = ['left', 'middle', 'right'];
    var html = '<div class="rc-zmap"><div></div>' +
      dirs.map(function(dir) {
        return '<div class="zmap-cell zmap-collab">' + dir + '</div>';
      }).join('');
    depths.forEach(function(pair) {
      html += '<div class="zmap-cell zmap-rowlab">' + pair[1] + '</div>';
      dirs.forEach(function(dir) {
        var c = byCell[pair[0] + '|' + dir] || { targets: 0, yards: 0 };
        var share = classified > 0 ? (c.targets || 0) / classified * 100 : 0;
        var lv = share <= 0 ? 0 : (share < 8 ? 1 : (share < 15 ? 2 : 3));
        html += '<div class="zmap-cell zmap-data zmap-lv' + lv + '">' +
          '<span class="zmap-pct">' + Math.round(share) + '%</span>' +
          '<span class="zmap-cnt">' + (c.targets || 0) + ' tgt &middot; ' +
          (c.yards || 0) + ' yds</span></div>';
      });
    });
    html += '</div>' +
      '<p class="rc-zmap-cap">Targets by depth and direction, ' + z.season +
      ' - from ' + z.games_covered + ' of ' + z.games_played + ' games</p>';
    host.innerHTML = html;
    section.style.display = '';
  }

  function rkRcRenderMetrics(r, d) {
    var host = document.getElementById('rkRcMetrics');
    var section = document.getElementById('rkRcMetricsSection');
    if (!host) return;
    var rows = ((d && d.advanced) || []).filter(function(a) {
      return a && a.raw != null && !a.component;
    });
    var byGroup = RK_RC_GROUPS.map(function() { return []; });
    rows.forEach(function(a) {
      var gi = 2;  // unmapped rows fall to Context
      RK_RC_GROUPS.forEach(function(g, i) {
        if (g.keys.indexOf(a.label) >= 0) gi = i;
      });
      byGroup[gi].push(a);
    });
    // Self-derived entries (PBP rushing reads + team context) ride
    // this same list: same grouped rows, no percentile bar.
    ((d && d.derived_metrics) || []).forEach(function(e) {
      if (!e || !e.label || e.value == null || e.value === '') return;
      var row = { label: e.label, raw: e.value,
                  detail: e.detail || null, percentile: null };
      var gi = 2;  // unmapped rows fall to Context
      RK_RC_GROUPS.forEach(function(g, i) {
        if (g.keys.indexOf(row.label) >= 0) gi = i;
      });
      byGroup[gi].push(row);
    });
    // Competition row: conference as the value, the component
    // percentile as its bar. Both already ride the detail payload.
    var conf = rkRcConference(d);
    if (conf) {
      var cp = rkDisplayPercentiles(r, d).competition;
      byGroup[2].push({ label: 'Competition', raw: conf,
                        percentile: cp != null ? cp : null });
    }
    var html = '';
    RK_RC_GROUPS.forEach(function(g, i) {
      if (!byGroup[i].length) return;
      html += '<div class="rc-group"><div class="rc-group-label">' + g.label +
        '</div><div class="rc-group-rows">' +
        byGroup[i].map(rkRcMetricRow).join('') + '</div></div>';
    });
    // Provenance for the derived rows, stated once here instead of
    // stacked under every row: each derived detail carries its
    // season, and the line names the season (or seasons) in play.
    var prov = document.getElementById('rkRcMetricsProv');
    if (prov) {
      var years = {};
      ((d && d.derived_metrics) || []).forEach(function(e) {
        var ym = e && e.detail ? /(\d{4})/.exec(String(e.detail)) : null;
        if (ym) years[ym[1]] = true;
      });
      var ylist = Object.keys(years).sort();
      if (ylist.length === 1) {
        prov.textContent = 'Play-by-play rows from the ' + ylist[0] + ' season.';
        prov.style.display = '';
      } else if (ylist.length > 1) {
        prov.textContent = 'Play-by-play rows from the ' +
          ylist.slice(0, -1).join(', ') + ' and ' + ylist[ylist.length - 1] +
          ' seasons.';
        prov.style.display = '';
      } else {
        prov.textContent = '';
        prov.style.display = 'none';
      }
    }
    host.innerHTML = html;
    if (section) section.style.display = html ? '' : 'none';
  }

  // Scouting Notes: the model's stored key_reasons, numbered. The
  // projected-pick bullet is excluded (the pick lives in the header
  // meta and Class Standing now); capped at five. Notes render
  // identically before and after the detail bundle loads: the old
  // prose guard that deleted every "target" line when a season's
  // stored targets were impossible is gone (2026-12-01 audit) - it
  // also deleted the "Big target" portrait line, and the builder
  // already refuses to build notes from such seasons.
  function rkRcRenderNotes(r, d) {
    var host = document.getElementById('rkRcNotes');
    var section = document.getElementById('rkRcNotesSection');
    if (!host) return;
    var src = (d && d.key_reasons) || r.key_reasons || '';
    var lines = String(src).split('\n')
      .map(function(l) { return l.trim().replace(/^[·\-•*]\s*/, ''); })
      .filter(function(l) { return l && !/projected pick/i.test(l); })
      .slice(0, 5);
    if (!lines.length) {
      host.innerHTML = '';
      if (section) section.style.display = 'none';
      return;
    }
    host.innerHTML = lines.map(function(l, i) {
      return '<li><span class="rc-n">' + (i + 1) + '</span><span>' +
        rkEsc(l) + '</span></li>';
    }).join('');
    if (section) section.style.display = '';
  }

  function rkOpenModal(r) {
    var modal   = document.getElementById('rkModal');
    var content = document.getElementById('rkModalContent');
    var pid  = r.player_id || '';
    var name = r.name || 'Unknown';
    var pos  = (r.position || '').toUpperCase();
    var on = !!rkWatch[pid];
    var np = rkRcNameParts(name);

    // Header meta line: position (sky) | school | class year.
    var metaParts = [];
    if (pos) metaParts.push('<span class="rc-pos">' + rkEsc(pos) + '</span>');
    if (r.school) metaParts.push('<span>' + rkEsc(r.school) + '</span>');
    if (r.draft_class_year) metaParts.push('<span>' + r.draft_class_year + ' Class</span>');
    var metaHtml = metaParts.join('<span class="rc-sep">|</span>');

    // Vitals line: age, height, weight (present values only).
    var vitals = [];
    var ageNum = parseFloat(r.age);
    if (r.age != null && !isNaN(ageNum)) vitals.push('<b>' + ageNum.toFixed(1) + ' yrs</b>');
    var ht = rkHeightStr(r);
    if (ht) vitals.push(rkEsc(ht));
    var wt = rkWeightStr(r);
    if (wt) vitals.push(rkEsc(wt));

    var grade = rkRcGradeOf(r, null);

    // Hero/mini photo: the rankings payload already carries the ESPN
    // college headshot (espnHeadshot/headshot_url); initials are only
    // the fallback for prospects with no photo or a dead URL.
    var hsUrl = r.espnHeadshot || r.headshot_url || '';
    var heroTile = hsUrl
      ? '<img class="rc-headshot" src="' + rkEsc(hsUrl) + '" alt="" loading="lazy" data-fb-name="' + rkEsc(name) + '" data-fb-school="' + rkEsc(r.school || '') + '" onerror="rkRcImgFallback(this)">'
      : '<div class="rc-initials"><b>' + rkEsc(rkRcInitials(name)) + '</b>' +
          (r.school ? '<span>' + rkEsc(r.school) + '</span>' : '') + '</div>';
    var miniTile = hsUrl
      ? '<img class="rc-mini-headshot" src="' + rkEsc(hsUrl) + '" alt="" loading="lazy" data-fb-mini="1" data-fb-name="' + rkEsc(name) + '" onerror="rkRcImgFallback(this)">'
      : '<span class="rc-mini-initials">' + rkEsc(rkRcInitials(name)) + '</span>';

    content.innerHTML =
      '<div class="rc-actions">' +
        (r.archive ? '' :
          '<button class="rc-cmp-btn" data-rk-compare="1">Compare</button>') +
        '<button class="player-modal-watchlist-btn rk-star rc-icon-btn' +
          (on ? ' watching player-modal-watchlist-btn--active' : '') +
          '" data-rk-star="1" title="' + (on ? 'Remove from watchlist' : 'Add to watchlist') +
          '" aria-pressed="' + (on ? 'true' : 'false') + '" aria-label="Watch ' +
          rkEsc(name) + '"><span class="wl-star-glyph" aria-hidden="true">☆</span></button>' +
        '<button class="rc-icon-btn" onclick="rkCloseModal()" aria-label="Close">×</button>' +
      '</div>' +
      '<div class="rc-mini" id="rkRcMini" aria-hidden="true">' +
        miniTile +
        '<span class="rc-mini-name">' + rkEsc(name) + '</span>' +
        '<span class="rc-mini-grade"><span class="rc-mini-num" id="rkRcMiniGrade">-</span></span>' +
        '<button class="rc-mini-close" onclick="rkCloseModal()" aria-label="Close">×</button>' +
      '</div>' +
      '<div class="rc-headwrap">' +
      '<div class="rc-hero">' +
        '<div class="rc-hero-left">' +
          heroTile +
          '<div class="rc-nameblock">' +
            '<div class="rc-name">' + rkEsc(name) + '</div>' +
            '<div class="rc-meta1">' + metaHtml + '</div>' +
            (vitals.length
              ? '<div class="rc-vitals">' + vitals.join(' &nbsp;|&nbsp; ') + '</div>'
              : '') +
            '<div class="rc-hero-note" id="rkRcHeroNote" style="display:none"></div>' +
          '</div>' +
        '</div>' +
      '</div>' +
      '<div class="rc-topbar">' +
        '<div class="rc-bar-cell rc-bar-grade">' +
          '<div class="rc-grade-label">Prospect Grade</div>' +
          '<div class="rc-grade-num" id="rkRcGrade">' +
            (grade == null ? '-' : grade.toFixed(1)) + '</div>' +
          '<div class="rc-grade-context" id="rkRcContext"></div>' +
        '</div>' +
        '<section class="rc-arch" id="rkRcArch" style="display:none"></section>' +
      '</div>' +
        '<div class="rc-cohort" id="rkRcCohort" style="display:none">' +
          '<div class="rc-cohort-head"><span class="rc-cohort-label">Historical Hit Rate</span>' +
          '<span class="rc-cohort-meta"></span></div>' +
          '<div class="rc-cohort-bar"></div>' +
          '<div class="rc-cohort-legend"></div></div>' +
      '</div>' +
      '<div class="rc-profile-row" id="rkRcProfileLink" style="display:none"></div>' +
      '<div class="rc-body">' +
        '<aside class="rc-rail">' +
          '<div class="rc-panel" id="rkRcMarket" style="display:none"></div>' +
          '<div class="rc-panel" id="rkRcStanding" style="display:none"></div>' +
          '<section class="rc-section rc-comps-section">' +
            '<div class="rc-sec-head rc-comps-head"><h3>Comparable Players</h3></div>' +
            '<p class="rc-subline rc-comps-sub">Historical comps from the BR Fantasy database</p>' +
            '<div id="rkRcComps">' + rkLoadingHtml() + '</div>' +
          '</section>' +
        '</aside>' +
        '<div class="rc-main">' +
          '<section class="rc-section rc-sec-grade" id="rkRcGradeSection" style="display:none">' +
            '<div class="rc-sec-head"><h3>Grade Breakdown</h3>' +
              '<span class="rc-side" id="rkRcGradeSide"></span></div>' +
            '<div class="rc-grade-conf" id="rkRcConf" style="display:none"></div>' +
            '<div class="rc-grade-meta" id="rkRcGradeMeta" style="display:none"></div>' +
            '<div id="rkRcGradeBreakdown"></div>' +
          '</section>' +
          '<section class="rc-section rc-sec-notes" id="rkRcNotesSection">' +
            '<div class="rc-sec-head"><h3>Scouting Notes</h3></div>' +
            '<ul class="rc-notes" id="rkRcNotes"></ul>' +
          '</section>' +
          '<section class="rc-section rc-sec-prod">' +
            '<div class="rc-sec-head"><h3>Production by Year</h3>' +
              '<span class="rc-trend" id="rkRcTrend" style="display:none"></span></div>' +
            '<div id="rkRcChart">' + rkLoadingHtml() + '</div>' +
          '</section>' +
          '<section class="rc-section rc-sec-season">' +
            '<div class="rc-sec-head"><h3>Season Lines</h3></div>' +
            '<div id="rkRcSeasonTable">' + rkLoadingHtml() + '</div>' +
          '</section>' +
          '<section class="rc-section rc-sec-gamelog" id="rkRcGameLogSection" style="display:none">' +
            '<div class="rc-sec-head"><h3>Game Log</h3>' +
              '<span class="rc-side" id="rkRcGameLogMeta"></span></div>' +
            '<div id="rkRcGameLog"></div>' +
          '</section>' +
          '<section class="rc-section rc-sec-zones" id="rkRcTargetMapSection" style="display:none">' +
            '<div class="rc-sec-head"><h3>Target Map</h3></div>' +
            '<div id="rkRcTargetMap"></div>' +
          '</section>' +
          '<section class="rc-section rc-sec-metrics" id="rkRcMetricsSection">' +
            '<div class="rc-sec-head"><h3>Metric Breakdown</h3>' +
              '<span class="rc-side">Percentile</span></div>' +
            '<p class="rc-subline rc-metrics-prov" id="rkRcMetricsProv" style="display:none"></p>' +
            '<div class="rc-metric-head"><span>Metric</span><span class="r">Value</span>' +
              '<span></span><span class="r">Percentile</span></div>' +
            '<div id="rkRcMetrics">' + rkLoadingHtml() + '</div>' +
          '</section>' +
        '</div>' +
      '</div>' +
      '<footer class="rc-foot"><span class="rc-brand">BR Fantasy</span>' +
        '<p>BR Fantasy prospect report' +
          (rkPercentilePool ? ' &middot; ' + rkEsc(rkPercentilePool) : '') +
          ' &middot; Data: BR Fantasy / CFBD</p></footer>' +
      '<div id="rkCompareView" style="display:none"></div>';

    // Watchlist star (direct binding, no inline handler).
    var starBtn = content.querySelector('[data-rk-star]');
    if (starBtn) starBtn.addEventListener('click', function(ev) {
      rkToggleWatchModal(ev, pid, name);
    });
    // Compare entry: the left side is this prospect; any previous
    // pairing is cleared so each modal open starts a fresh compare.
    rkCmpState.left = { row: r, detail: null };
    rkCmpState.right = null;
    var cmpBtn = content.querySelector('[data-rk-compare]');
    if (cmpBtn) cmpBtn.addEventListener('click', function() { rkCmpOpen(); });
    rkRcFillContext(r, {});
    rkRcFillHeroNote(r, {});
    rkRcRenderArch(r, {});
    rkRcRenderCohort(r, {});
    rkRcRenderGradeMeta(r, {});
    // In the combined (All) view the board row's ranks are combined
    // ranks, so the class-standing panel waits for the detail payload
    // (which carries class ranks) instead of mislabeling them.
    if (rkViewSel !== 'all') rkRcRenderStanding(r);
    rkRcRenderMarket(r, {});
    rkRcRenderGrade(r, {});
    rkRcRenderNotes(r, {});
    // Archive rows carry no seasons, advanced metrics, or comps: the
    // sections that would render them are removed outright, never
    // shown as empty placeholders.
    if (r.archive) {
      ['.rc-sec-prod', '.rc-sec-season', '.rc-comps-section',
       '#rkRcMetricsSection'].forEach(function(sel) {
        var sec = content.querySelector(sel);
        if (sec) sec.style.display = 'none';
      });
    }
    content.scrollTop = 0;
    rkRcSetupMini();

    modal.style.display = 'flex';
    document.body.style.overflow = 'hidden';
    // Rail fit must run AFTER the modal is laid out: measured while
    // the modal is still display:none, clientHeight/offsetTop are 0
    // and the fit pinned the rail to max-height:0, leaving the left
    // rail empty on first paint until the first scroll recalculated.
    rkRcSetupRailFit();

    // Auto-link to Sleeper ID silently in background (stored
    // prospects only; archive ids have no Sleeper link to make).
    if (pid && !r.archive) {
      fetch('/api/prospects/auto-link/' + encodeURIComponent(pid)).catch(function(){});
    }

    // Detail bundle: season lines, advanced metrics, archetype,
    // percentiles, key reasons.
    var yearQ = r.draft_class_year || rkDraftYear || '';
    fetch('/api/prospects/player/' + encodeURIComponent(pid) + '?year=' + encodeURIComponent(yearQ))
      .then(function(res){ return res.json(); })
      .then(function(d) { rkFillDetail(r, d || {}); })
      .catch(function() {
        ['rkRcChart', 'rkRcSeasonTable', 'rkRcMetrics'].forEach(function(id) {
          var el = document.getElementById(id);
          if (el) el.innerHTML = '<span style="font-size:13px;color:var(--text-muted);">Details unavailable.</span>';
        });
      });

    // Historical comparables from real past draft classes; the
    // endpoint resolves archive prospects from their stored rows
    // too, so every class fetches.
    fetch('/api/prospects/comparables/' + encodeURIComponent(pid))
      .then(function(res){ return res.json(); })
      .then(function(cd) { rkRcRenderComps((cd && cd.comparables) || [], {
        production: r.production_score, efficiency: r.efficiency_score,
        breakout: r.breakout_profile_score, competition: r.competition_score,
        athleticism: r.athleticism_score, age: r.age_score,
        capital: r.projected_draft_capital_score }, !!r.archive); })
      .catch(function() {
        var cb = document.getElementById('rkRcComps');
        if (cb) cb.innerHTML = '<span style="font-size:13px;color:var(--text-muted);">Could not load comparables.</span>';
      });
  }

  function rkFillDetail(r, d) {
    rkRcFillContext(r, d);
    rkRcFillHeroNote(r, d);
    rkRcRenderArch(r, d);
    rkRcRenderCohort(r, d);
    rkRcRenderMarket(r, d);
    rkRcRenderGradeMeta(r, d);
    rkRcRenderGrade(r, d);
    rkRcRenderNotes(r, d);
    rkRcRenderChart(r, d);
    rkRcRenderSeasonTable(r, d);
    rkRcRenderGameLog(r, d);
    rkRcRenderTargetMap(r, d);
    rkRcRenderMetrics(r, d);
    rkRcRenderProfileLink(r, d);
    if (rkViewSel === 'all') rkRcRenderClassStanding(r, d);
    // Keep an open compare in sync: whichever side holds this
    // player takes the detail bundle when it lands.
    ['left', 'right'].forEach(function(k) {
      var s = rkCmpState[k];
      if (s && s.row && s.row.player_id === r.player_id) s.detail = d;
    });
    rkCmpRender();
  }

  // Full player profile bridge: the detail payload's
  // has_player_profile flag is set only when the player is in the
  // NFL system (drafted, linked, in the player pool), so the row
  // exists exactly for players whose standard modal can open.
  function rkRcRenderProfileLink(r, d) {
    var host = document.getElementById('rkRcProfileLink');
    if (!host) return;
    var sid = (d && d.has_player_profile && d.sleeper_id)
      ? String(d.sleeper_id) : '';
    if (!sid) { host.style.display = 'none'; host.innerHTML = ''; return; }
    host.innerHTML = '<button type="button" class="rc-profile-link"' +
      ' data-rk-profile-link="' + rkEsc(sid) + '">Full player profile &rsaquo;</button>';
    host.style.display = '';
    var btn = host.querySelector('[data-rk-profile-link]');
    if (btn) btn.addEventListener('click', function() {
      var pid = btn.getAttribute('data-rk-profile-link');
      var name = (r && r.name) || (d && d.name) || '';
      rkCloseModal();
      if (pid && typeof openPlayerModal === 'function') {
        openPlayerModal(pid, name, { force: true });
      }
    });
  }

  // Class Standing for the combined (All) view, rendered from the
  // detail payload because the board row's ranks there are combined
  // ranks. Only lines the payload can actually support are rendered:
  // archive details carry class sizes, stored details carry class
  // ranks; a line with no data behind it is omitted, never faked.
  function rkRcRenderClassStanding(r, d) {
    var host = document.getElementById('rkRcStanding');
    if (!host || !d) return;
    var pos = (r.position || '').toUpperCase();
    var cls = d.draft_class_year || r.draft_class_year || '';
    var rows = '';
    if (d.position_rank && d.position_class_size) {
      rows += '<div class="rc-kv"><span class="rc-k">Position</span><span class="rc-v">' +
        rkEsc(pos + d.position_rank) + ' of ' + d.position_class_size +
        (cls ? ' in the ' + cls + ' class' : '') + '</span></div>';
    }
    if (d.overall_rank != null && d.overall_rank !== '') {
      rows += '<div class="rc-kv"><span class="rc-k">Overall</span>' +
        '<span class="rc-v sky">#' + d.overall_rank + ' overall' +
        (d.class_size ? ' of ' + d.class_size : '') +
        (cls ? ' · ' + cls + ' class' : '') + '</span></div>';
    }
    var pick = d.actual_pick != null && d.actual_pick !== ''
      ? Math.round(parseFloat(d.actual_pick)) : null;
    if (pick != null && !isNaN(pick)) {
      rows += '<div class="rc-kv"><span class="rc-k">Draft pick</span><span class="rc-v">' +
        'Pick ' + pick + ' &middot; Round ' + Math.ceil(pick / 32) + '</span></div>';
    }
    var note = '';
    if (d.archive) {
      note = '<p class="rc-panel-note">Graded with the current model' +
        (d.model_version ? ' (' + rkEsc(d.model_version) + ')' : '') +
        '. Not the board as it stood on draft day.</p>';
    }
    if (!rows && !note) { host.style.display = 'none'; host.innerHTML = ''; return; }
    host.innerHTML = '<h3 class="rc-panel-h">Class Standing</h3>' + rows + note;
    host.style.display = '';
  }

  // Sticky mini-header: observe the hero inside the modal's own
  // scroll container; the bar slides in once the hero leaves the
  // scroll viewport and back out when it returns.
  var rkMiniObserver = null;

  function rkRcSetupMini() {
    var content = document.getElementById('rkModalContent');
    var mini = document.getElementById('rkRcMini');
    var hero = content ? content.querySelector('.rc-hero') : null;
    if (rkMiniObserver) { rkMiniObserver.disconnect(); rkMiniObserver = null; }
    if (!content || !mini || !hero || !('IntersectionObserver' in window)) return;
    mini.classList.remove('is-visible');
    mini.setAttribute('aria-hidden', 'true');
    rkMiniObserver = new IntersectionObserver(function(entries) {
      var vis = !(entries.length && entries[0].isIntersecting);
      mini.classList.toggle('is-visible', vis);
      mini.setAttribute('aria-hidden', vis ? 'false' : 'true');
    }, { root: content, threshold: 0 });
    rkMiniObserver.observe(hero);
  }

  // Rail fit: the sticky rail's CSS cap (90vh - 44px) is sized for
  // its stuck position under the mini header, but the rail starts
  // below the report header, so at rest its box hangs that far past
  // the modal's bottom edge and the rail's own scroll cannot bring
  // its end into view until the body scrolls. Fit the cap to the
  // window the rail actually has: the modal's bottom edge minus
  // the rail's top, wherever the body scroll currently puts it
  // (the stuck top, 44px, once the header has scrolled away).
  var rkRailFit = null;

  function rkRcSetupRailFit() {
    var content = document.getElementById('rkModalContent');
    var rail = content ? content.querySelector('.rc-rail') : null;
    if (rkRailFit) {
      rkRailFit.content.removeEventListener('scroll', rkRailFit.fn);
      window.removeEventListener('resize', rkRailFit.fn);
      rkRailFit = null;
    }
    if (!content || !rail) return;
    var fn = function() {
      if (!window.matchMedia('(min-width: 1025px)').matches) {
        rail.style.maxHeight = '';
        return;
      }
      // Not laid out yet (modal hidden): leave the CSS cap in place
      // instead of pinning the rail to a 0px max-height.
      if (!content.clientHeight) return;
      var top = Math.max(44, rail.offsetTop - content.scrollTop);
      rail.style.maxHeight = Math.max(0, content.clientHeight - top) + 'px';
    };
    rkRailFit = { content: content, fn: fn };
    content.addEventListener('scroll', fn, { passive: true });
    window.addEventListener('resize', fn);
    fn();
  }

  function rkCloseModal() {
    if (rkMiniObserver) { rkMiniObserver.disconnect(); rkMiniObserver = null; }
    document.getElementById('rkModal').style.display = 'none';
    document.body.style.overflow = '';
  }

  // Close on backdrop click
  document.getElementById('rkModal').addEventListener('click', function(e) {
    if (e.target === this) rkCloseModal();
  });

  // ── Load data ──────────────────────────────────────────────────────────────
  // The Class select (like Sort) joins the site's custom dropdown
  // (CSD). The app shell enhances selects on full loads and on
  // soft-nav roots; this explicit call covers the prospects root
  // itself, following the house pattern for page-owned selects.
  if (window.initCustomSelects) window.initCustomSelects(document.getElementById('prospectsCard'));

  // Sort menu: a click anywhere outside the chip / menu closes it.
  document.addEventListener('click', function(e) {
    var menu = document.getElementById('rkSortMenu');
    if (!menu || menu.style.display !== 'flex') return;
    if (e.target.closest && (e.target.closest('#rkSortMenu') || e.target.closest('#rkSortChip'))) return;
    rkToggleSortMenu(false);
  });

  (function() {
    var inp = document.getElementById('rookieSearch');
    var clr = document.getElementById('rookieSearchClear');
    inp.addEventListener('input', function() {
      rkSearch = inp.value.trim();
      clr.style.display = rkSearch.length > 0 ? 'block' : 'none';
      rkRender();
    });
  })();

  // Clickable column headers (native board pattern): click a column to
  // sort by it, click again to flip direction. Bound once; targets resolve
  // at event time so soft-nav re-renders keep working.
  if (!window.__rkSortBound) {
    window.__rkSortBound = true;
    (function() {
      function rkHeaderCell(e) {
        var cell = e.target && e.target.closest ? e.target.closest('#rkTableHeader [data-pr-sort-col]') : null;
        return cell || null;
      }
      function rkHeaderKey(cell) {
        var col = cell.getAttribute('data-pr-sort-col');
        if (col === 'player') return 'name';
        if (col === 'prod') return 'prod';
        if (col === 'eff') return 'eff';
        if (col === 'brk') return 'brk';
        if (col === 'val_sf') return 'val_sf';
        if (col === 'adp_sf') return 'adp_sf';
        return rkSortKey;
      }
      document.addEventListener('click', function(e) {
        var cell = rkHeaderCell(e);
        if (cell) rkHeaderSort(rkHeaderKey(cell));
      });
      document.addEventListener('keydown', function(e) {
        if (e.key !== 'Enter' && e.key !== ' ') return;
        var cell = rkHeaderCell(e);
        if (!cell) return;
        e.preventDefault();
        rkHeaderSort(rkHeaderKey(cell));
      });
    })();
  }

  // Cold load (no rows painted yet): show the loading skeleton as the
  // board's only content -- rows, header, count, and empty/error states
  // are cleared in the same pass, so the skeleton can never stack on
  // top of rendered rows while a fetch is in flight.
  // Refresh / class switch with a board already painted: keep the
  // painted rows, header, and count on screen (refresh is in-place
  // only, matching rankings.js) and swap in the new payload when it
  // lands; a failed fetch then leaves the last-good board standing
  // instead of an empty list under the error line.
  function rkShowLoading() {
    var listEl = document.getElementById('rkList');
    var hasRows = !!(listEl && listEl.querySelector('.pr-player-row'));
    var errEl = document.getElementById('rkError');
    if (errEl) errEl.style.display = 'none';
    if (hasRows) {
      var loadEl = document.getElementById('rkLoading');
      if (loadEl) loadEl.style.display = 'none';
      return;
    }
    if (listEl) listEl.innerHTML = '';
    var headEl = document.getElementById('rkTableHeader');
    if (headEl) headEl.style.display = 'none';
    var countEl = document.getElementById('rkCount');
    if (countEl) countEl.style.display = 'none';
    var emptyEl = document.getElementById('rkEmpty');
    if (emptyEl) emptyEl.style.display = 'none';
    var loadEl2 = document.getElementById('rkLoading');
    if (loadEl2) loadEl2.style.display = '';
  }

  // A failed fetch hides the skeleton without touching its markup;
  // the error line shows only when no board is painted (with SSR rows
  // on screen the board stays and the failure is silent, matching the
  // fail-soft server render).
  function rkLoadFailed() {
    rkFetchInFlight = false;
    var loadEl = document.getElementById('rkLoading');
    if (loadEl) loadEl.style.display = 'none';
    var hasRows = !!document.querySelector('#rkList .pr-player-row');
    var errEl = document.getElementById('rkError');
    if (errEl) errEl.style.display = hasRows ? 'none' : '';
  }

  fetch('/api/prospects/active-class')
    .then(function(r){ return r.json(); })
    .then(function(d) {
      rkDraftYear = d.draft_class_year || new Date().getFullYear();
      // Fetch draft status
      return fetch('/api/prospects/draft-status?year=' + rkDraftYear);
    })
    .then(function(r){ return r.json(); })
    .then(function(status) {
      rkDraftComplete = status.draft_complete || false;
      rkViewSel = String(rkDraftYear);
      return fetch('/api/prospects/rankings?year=' + rkDraftYear);
    })
    .then(function(r){ return r.json(); })
    .then(function(data) { rkApplyBoard(data); })
    .catch(function(err) {
      console.error('[rookies] Load error:', err);
      rkLoadFailed();
    });

  // Apply one rankings payload to the board: the initial active-class
  // load and every Class-selector switch share this path, so filters,
  // sort, count, and tags behave identically per class.
  function rkApplyBoard(data) {
    rkFetchInFlight = false;
    document.getElementById('rkLoading').style.display = 'none';
    var rkErrEl = document.getElementById('rkError');
    if (rkErrEl) rkErrEl.style.display = 'none';
    rkAllPlayers = data.rankings || [];
    // The payload order is the board's default order (the server
    // sorts value-first, then grade); stamp it so the default
    // 'rank' view can preserve it through filtering.
    rkAllPlayers.forEach(function(r, i) { r._srv = i; });
    rkPercentilePool = data.percentile_pool || '';
    rkLoaded = true;
    rkPipelinePaused = !!data.paused;
    rkIsArchiveView = !!data.archive;
    rkShowYearMeta = rkIsArchiveView;
    // Subtitle slot: context only -- the class on show. The percentile
    // pool prose that used to render here still lives in the payload
    // (rkPercentilePool) for the modal; it is not page-header copy.
    var poolEl = document.getElementById('rkClassLine');
    if (poolEl) {
      poolEl.textContent = rkViewSel === 'all' ? 'All draft classes' :
        (rkViewSel || rkDraftYear) + ' class';
    }
    // Past-class honesty line: archive boards are graded with the
    // current model, not the board as it stood on draft day.
    var noteEl = document.getElementById('rkArchiveNote');
    if (noteEl) noteEl.style.display = rkIsArchiveView ? '' : 'none';
    var pausedBanner = document.getElementById('rkPausedBanner');
    if (pausedBanner) {
      if (rkPipelinePaused && rkAllPlayers.length) {
        pausedBanner.style.display = '';
        var asOf = document.getElementById('rkPausedAsOf');
        if (asOf && data.last_updated) asOf.textContent = '(as of ' + data.last_updated + ')';
      } else {
        pausedBanner.style.display = 'none';
      }
    }
    rkRender();
  }

  // Class selector: fetch the chosen class (or the combined board)
  // and re-render through the same path as the initial load.
  function rkSetClass(sel) {
    rkViewSel = String(sel);
    rkLoaded = false;
    rkFetchInFlight = true;
    rkShowLoading();
    fetch('/api/prospects/rankings?year=' + encodeURIComponent(rkViewSel))
      .then(function(r){ return r.json(); })
      .then(function(data) { rkApplyBoard(data); })
      .catch(function(err) {
        console.error('[rookies] Class load error:', err);
        rkLoadFailed();
      });
  }

  // Targeted refresh: reload the board for the class on screen
  // through the same path as the class selector. Position filters,
  // search and sort are globals rkRender re-applies, so they are
  // preserved. Settles when the board reports loaded; the board's
  // error state rejects.
  window.brPageRefresh = function() {
    var list = document.getElementById('rkList');
    if (!list || list.isConnected === false) {
      delete window.brPageRefresh;
      return Promise.resolve();
    }
    rkSetClass(rkViewSel);
    return new Promise(function(resolve, reject) {
      var started = Date.now();
      var iv = setInterval(function() {
        var err = document.getElementById('rkError');
        if (err && err.style.display !== 'none' && err.textContent.trim()) {
          clearInterval(iv); reject(new Error('prospects load failed')); return;
        }
        if (rkLoaded) { clearInterval(iv); resolve(); return; }
        // rkLoadFailed with rows already on the board keeps those rows
        // and hides both states: that is the loader's own settled
        // failure mode, not a hang. rkFetchInFlight separates it from a
        // refresh still waiting on its fetch (which also keeps the old
        // rows painted with the skeleton hidden).
        var loadEl = document.getElementById('rkLoading');
        if (Date.now() - started > 800 && !rkFetchInFlight && loadEl && loadEl.style.display === 'none' &&
            document.querySelector('#rkList .pr-player-row')) {
          clearInterval(iv); resolve(); return;
        }
        if (Date.now() - started > 20000) {
          clearInterval(iv); reject(new Error('prospects load timed out'));
        }
      }, 120);
    });
  };

/* ════════════════════════════════════════════════════════════════════
   Class Strength view (Rookie Prospects page, 2026-12-05).
   Heat map of draft classes x rookie-draft segments (four rounds
   of a 12-team draft, each split into 4-pick segments over ranks
   1-48) from /api/prospects/class-strength: cells are mean grades,
   shading is relative within each segment column, each row carries
   the class's overall rank for the view, segment popovers list the
   players behind a segment, and the drill-in charts a class's
   shape against the 12-class average with an optional second-class
   compare. Below it, a positional strength map (classes x
   QB/RB/WR/TE) shows each position's top-12 mean grade per class
   on the current format's ordering, with the same column-relative
   shading and popover grammar. The map scrolls horizontally inside its own scroller
   with the class column pinned. All state lives in this IIFE;
   only the three seg handlers are exported for the page's inline
   onclick attributes.
   ════════════════════════════════════════════════════════════════════ */
(function () {
  var BAND_LABELS = ["1–4", "5–8", "9–12", "13–16", "17–20", "21–24",
    "25–28", "29–32", "33–36", "37–40", "41–44", "45–48"];
  var BAND_RANGES = [[1, 4], [5, 8], [9, 12], [13, 16], [17, 20],
    [21, 24], [25, 28], [29, 32], [33, 36], [37, 40], [41, 44],
    [45, 48]];
  function segName(i) {
    return "Round " + (Math.floor(i / 3) + 1) + " "
      + ["early", "mid", "late"][i % 3];
  }
  var RAMP = [[233, 240, 247], [185, 211, 235], [127, 174, 216],
              [74, 134, 182], [35, 84, 133], [18, 45, 75]];
  var DATA = null;
  // Drill-in shape curves ride their own lazy payload
  // (/class-strength/curves): the main payload no longer ships
  // every class's 48-point curve for every view, so the first
  // drill-in open fetches them (all views in one response) and
  // later opens draw from here.
  var CURVES = null;
  var curvesLoading = false;
  var state = { pos: "ALL", fmt: "1QB", cls: null, band: null,
                pop: null, cmp: null, sortHm: null, sortPm: null };
  var chart = null;
  var scrubbing = false;
  var lastNarrow = null;
  var popAnchor = null;

  function el(id) { return document.getElementById(id); }
  function esc(s) {
    return String(s == null ? "" : s).replace(/&/g, "&amp;")
      .replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
  function rampColor(t) {
    t = Math.max(0, Math.min(1, t));
    var x = t * (RAMP.length - 1);
    var i = Math.min(RAMP.length - 2, Math.floor(x));
    var f = x - i;
    var c = RAMP[i].map(function (v, j) {
      return Math.round(v + (RAMP[i + 1][j] - v) * f);
    });
    return "rgb(" + c[0] + "," + c[1] + "," + c[2] + ")";
  }
  function viewData() {
    if (state.pos === "ALL") return DATA.views.ALL[state.fmt];
    return DATA.views[state.pos];
  }
  function viewKey() {
    return state.pos === "ALL" ? "ALL|" + state.fmt : state.pos;
  }
  function avgCurve() {
    if (!CURVES || !CURVES.avg) return [];
    return CURVES.avg[viewKey()] || [];
  }
  function classCurve(cls) {
    if (!CURVES || !CURVES.curves) return null;
    var per = CURVES.curves[viewKey()];
    return per ? per[cls] || null : null;
  }
  function loadCurves() {
    if (CURVES || curvesLoading) return;
    curvesLoading = true;
    fetch("/api/prospects/class-strength/curves")
      .then(function (r) {
        if (!r.ok) throw new Error("class-strength curves " + r.status);
        return r.json();
      })
      .then(function (data) {
        CURVES = data;
        curvesLoading = false;
        if (state.cls !== null && DATA) renderDrill();
      })
      .catch(function () { curvesLoading = false; });
  }
  function fmt1(v) {
    return v === null || v === undefined ? "–" : Number(v).toFixed(1);
  }
  function medianOf(vals) {
    var s = vals.slice().sort(function (a, b) { return a - b; });
    var m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }
  function bandMembers(a, i) {
    var lo = BAND_RANGES[i][0], hi = BAND_RANGES[i][1];
    return a.players.slice(lo - 1, hi);
  }
  function colStatsFor(vd) {
    return BAND_LABELS.map(function (_, i) {
      var vals = DATA.classes.map(function (c) {
        return vd[c].bands[i].mean;
      }).filter(function (v) { return v !== null && v !== undefined; });
      if (!vals.length) return null;
      return { min: Math.min.apply(null, vals),
               max: Math.max.apply(null, vals), n: vals.length };
    });
  }
  function colRank(vd, cls, i) {
    var mean = vd[cls].bands[i].mean;
    var above = DATA.classes.filter(function (c) {
      var m = vd[c].bands[i].mean;
      return m !== null && m !== undefined && m > mean;
    }).length;
    return above + 1;
  }

  /* ── Column sorting: tapping a segment header (heat map) or a
     position header (positional map) cycles that column strongest
     first → weakest first → the default order (newest class
     first). Rows with an empty cell in the sorted column always
     land last, in both directions; ties keep the default order
     (Array.sort is stable). The sort is per map and resets when
     the position view or format changes. The overall rank beside
     each year is payload data, so reordering never renumbers it,
     and the drill-in panel re-renders under its class's row
     wherever the sort moves that row. ── */
  function sortedClasses(sort, keyFn) {
    var list = DATA.classes.slice();
    if (!sort) return list;
    list.sort(function (a, b) {
      var va = keyFn(a), vb = keyFn(b);
      var ea = va === null || va === undefined;
      var eb = vb === null || vb === undefined;
      if (ea && eb) return 0;
      if (ea) return 1;
      if (eb) return -1;
      return sort.dir === "desc" ? vb - va : va - vb;
    });
    return list;
  }
  function cycleSort(cur, idKey, key) {
    if (!cur || cur[idKey] !== key) {
      var first = { dir: "desc" };
      first[idKey] = key;
      return first;
    }
    if (cur.dir === "desc") {
      var second = { dir: "asc" };
      second[idKey] = key;
      return second;
    }
    return null;
  }
  function sortTap(map, key) {
    closePop();
    if (map === "hm") {
      state.sortHm = cycleSort(state.sortHm, "band", key);
    } else {
      state.sortPm = cycleSort(state.sortPm, "pos", key);
    }
    render();
  }
  function renderSortHeads() {
    document.querySelectorAll(".cs-hm-seg [data-sort-band]")
      .forEach(function (h) {
        var on = state.sortHm
          && state.sortHm.band === Number(h.dataset.sortBand);
        h.classList.toggle("on", !!on);
        var c = h.querySelector(".cs-caret");
        if (c) c.textContent = on
          ? (state.sortHm.dir === "desc" ? "▾" : "▴") : "";
      });
    document.querySelectorAll(".cs-pm-head [data-sort-pos]")
      .forEach(function (h) {
        var on = state.sortPm && state.sortPm.pos === h.dataset.sortPos;
        h.classList.toggle("on", !!on);
        var c = h.querySelector(".cs-caret");
        if (c) c.textContent = on
          ? (state.sortPm.dir === "desc" ? "▾" : "▴") : "";
      });
  }

  function render() {
    if (!DATA) return;
    var vd = viewData();
    var hm = el("csMap");
    var panel = el("csDrill");
    hm.innerHTML = "";
    // Relative shading: each band column is normalized on its own
    // min-max across classes, so the darkest cell in a column is that
    // band's strongest class and the palest its weakest.
    var colStats = colStatsFor(vd);
    var selRow = null;
    var hmOrder = sortedClasses(state.sortHm, function (c) {
      return vd[c].bands[state.sortHm ? state.sortHm.band : 0].mean;
    });
    hmOrder.forEach(function (cls) {
      var a = vd[cls];
      var row = document.createElement("div");
      row.className = "cs-hm-row" + (cls === state.cls ? " sel" : "")
        + (cls === state.cmp ? " cmp" : "");
      var isLive = DATA.live.indexOf(cls) >= 0;
      // Fixed two-line label: year + overall rank, then ONE meta
      // line — basis/state marker, then threshold counts, in that
      // order for every row (class size lives in the drill-in).
      // The SF QB counts ride the same line where they fit
      // (dropped after render if not).
      var meta = (isLive ? '<span class="live">LIVE</span> · '
                  : a.basis === "adp" ? "ADP · " : "")
        + a.n80 + " at 80+ · " + a.n70 + " at 70+";
      if (state.pos === "ALL" && state.fmt === "SF") {
        meta += '<span class="cs-meta-qb"> · ' + a.qb80
          + " QB at 80+ · " + a.qb70 + " QB at 70+</span>";
      }
      var cmpDot = cls === state.cmp ? '<span class="cs-cmp-dot"></span>' : "";
      var rankTxt = a.overall_rank !== null && a.overall_rank !== undefined
        ? '<span class="cs-yr-rank"> · #' + a.overall_rank + "</span>" : "";
      var html = '<div class="cs-cls"><div class="yr">' + cls + rankTxt
        + cmpDot + '</div><div class="meta">' + meta + "</div></div>";
      a.bands.forEach(function (b, i) {
        if (b.mean === null || b.mean === undefined) {
          html += '<div class="cs-cell empty">–</div>';
        } else {
          var cs = colStats[i];
          var t = cs.max > cs.min ? (b.mean - cs.min) / (cs.max - cs.min) : 0.5;
          var bg = rampColor(t);
          var fg = t >= 0.6 ? "#ffffff" : "#122d4b";
          var on = (state.pop && state.pop.cls === cls && state.pop.band === i)
            || (state.cls === cls && state.band === i) ? " on" : "";
          html += '<div class="cs-cell' + on + '" data-cls="' + cls
            + '" data-band="' + i + '" style="background:' + bg + ";color:"
            + fg + '">' + b.mean.toFixed(1) + "</div>";
        }
      });
      row.innerHTML = html;
      row.querySelectorAll(".cs-cell[data-band]").forEach(function (cellEl) {
        cellEl.addEventListener("click", function (e) {
          e.stopPropagation();
          cellTap(cls, Number(cellEl.dataset.band), cellEl);
        });
      });
      row.querySelectorAll(".cs-cell.empty").forEach(function (cellEl) {
        cellEl.addEventListener("click", function (e) {
          e.stopPropagation(); closePop();
        });
      });
      row.addEventListener("click", function () { labelTap(cls); });
      hm.appendChild(row);
      if (cls === state.cls) selRow = row;
    });
    if (selRow) {
      selRow.after(panel);
      panel.hidden = false;
    } else {
      hm.appendChild(panel);
      panel.hidden = true;
    }
    // The drill panel rides inside the horizontal scroller (so it
    // opens under the selected row) but keeps the scroller's
    // visible width, pinned left by its sticky CSS.
    var scroller = hm.closest ? hm.closest(".cs-scroll") : null;
    if (scroller) panel.style.width = scroller.clientWidth + "px";
    // The SF QB counts stay on the meta line only where the whole
    // line fits the pinned column; otherwise they drop (the label
    // is always exactly two lines).
    hm.querySelectorAll(".cs-meta-qb").forEach(function (qb) {
      var m = qb.parentElement;
      if (m && m.scrollWidth > m.clientWidth + 1) qb.remove();
    });
    el("csFmtSeg").classList.toggle("disabled", state.pos !== "ALL");
    renderSortHeads();
    renderDrill();
    renderPosMap();
  }

  /* ── Positional strength map: classes x positions under the
     panel's heat map. Each cell is the mean grade of the position's
     top 12 in the class on the current format's ordering; shading
     is relative within each position column, the same rule as the
     segment map. Row labels carry only the year and the class's
     overall rank for the format's All view, so the two maps' rows
     line up. Cells open a popover in the segment popover's grammar
     listing the players behind the cell. ── */
  var PM_POS = ["QB", "RB", "WR", "TE"];
  function pmColRank(pm, cls, pos) {
    var mean = pm[cls][pos].mean;
    var above = DATA.classes.filter(function (c) {
      var m = pm[c][pos].mean;
      return m !== null && m !== undefined && m > mean;
    }).length;
    return above + 1;
  }
  function renderPosMap() {
    if (!DATA || !DATA.posmap) return;
    var pm = DATA.posmap[state.fmt];
    var host = el("csPosMap");
    if (!pm || !host) return;
    host.innerHTML = "";
    var colStats = {};
    PM_POS.forEach(function (pos) {
      var vals = DATA.classes.map(function (c) {
        return pm[c][pos].mean;
      }).filter(function (v) { return v !== null && v !== undefined; });
      colStats[pos] = vals.length
        ? { min: Math.min.apply(null, vals),
            max: Math.max.apply(null, vals), n: vals.length }
        : null;
    });
    var pmOrder = sortedClasses(state.sortPm, function (c) {
      return pm[c][state.sortPm ? state.sortPm.pos : "QB"].mean;
    });
    pmOrder.forEach(function (cls) {
      var a = DATA.views.ALL[state.fmt][cls];
      var row = document.createElement("div");
      row.className = "cs-pm-row" + (cls === state.cls ? " sel" : "")
        + (cls === state.cmp ? " cmp" : "");
      var rankTxt = a.overall_rank !== null && a.overall_rank !== undefined
        ? '<span class="cs-yr-rank"> · #' + a.overall_rank + "</span>" : "";
      var html = '<div class="cs-cls"><div class="yr">' + cls + rankTxt
        + "</div></div>";
      PM_POS.forEach(function (pos) {
        var cell = pm[cls][pos];
        if (cell.mean === null || cell.mean === undefined) {
          html += '<div class="cs-cell empty">–</div>';
          return;
        }
        var cs = colStats[pos];
        var t = cs.max > cs.min
          ? (cell.mean - cs.min) / (cs.max - cs.min) : 0.5;
        var bg = rampColor(t);
        var fg = t >= 0.6 ? "#ffffff" : "#122d4b";
        var on = (state.pop && state.pop.pm && state.pop.cls === cls
          && state.pop.pos === pos) ? " on" : "";
        html += '<div class="cs-cell' + on + '" data-pcls="' + cls
          + '" data-ppos="' + pos + '" style="background:' + bg
          + ";color:" + fg + '">' + cell.mean.toFixed(1) + "</div>";
      });
      row.innerHTML = html;
      row.querySelectorAll(".cs-cell[data-ppos]").forEach(function (cellEl) {
        cellEl.addEventListener("click", function (e) {
          e.stopPropagation();
          pmCellTap(cls, cellEl.dataset.ppos, cellEl);
        });
      });
      row.querySelectorAll(".cs-cell.empty").forEach(function (cellEl) {
        cellEl.addEventListener("click", function (e) {
          e.stopPropagation(); closePop();
        });
      });
      host.appendChild(row);
    });
  }
  function openPmPop(cls, pos, cellEl) {
    var pm = DATA.posmap[state.fmt];
    var cell = pm[cls][pos];
    if (cell.mean === null || cell.mean === undefined) return;
    var popEl = el("csPop");
    var members = cell.players;
    if (!members) {
      // 1QB cells ship without a player list: their top 12 are the
      // head of the position view block, which the payload carries.
      var blk = DATA.views[pos] ? DATA.views[pos][cls] : null;
      members = blk ? blk.players.slice(0, cell.n) : [];
    }
    var grades = members.map(function (m) { return m[2]; });
    var med = medianOf(grades), best = Math.max.apply(null, grades);
    var colMeans = DATA.classes.map(function (c) {
      return pm[c][pos].mean;
    }).filter(function (v) { return v !== null && v !== undefined; });
    var colAvg = colMeans.reduce(function (s, v) { return s + v; }, 0)
      / colMeans.length;
    var d = cell.mean - colAvg;
    var dTxt = (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(1);
    var basisTxt = cell.basis === "adp" ? "ADP"
      : cell.basis === "value" ? "value" : "grade";
    var countTxt = cell.total > cell.n
      ? "Top " + cell.n + " of " + cell.total + " graded " + pos
        + "s · ordered by " + basisTxt
      : "All " + cell.total + " graded " + pos
        + "s in the class · ordered by " + basisTxt;
    var html = '<div class="pop-h">' + cls + " · " + pos + "</div>"
      + '<div class="pop-stats">'
      + '<div class="cs-stat"><span>Top-12 mean</span><b>'
      + cell.mean.toFixed(1) + "</b></div>"
      + '<div class="cs-stat"><span>Median</span><b>' + med.toFixed(1)
      + "</b></div>"
      + '<div class="cs-stat"><span>Best</span><b>' + best.toFixed(1)
      + "</b></div>"
      + '<div class="cs-stat"><span>Vs avg</span><b>' + dTxt + "</b></div>"
      + "</div>"
      + '<div class="pop-rank">#' + pmColRank(pm, cls, pos) + " of "
      + colMeans.length + " classes at " + pos + "</div>"
      + '<div class="pop-sub">' + countTxt + "</div>";
    html += '<div class="pop-list">' + members.map(function (m) {
      var right;
      if (m[3] !== null && m[3] !== undefined) {
        right = '<span class="pl-adp">ADP ' + Number(m[3]).toFixed(1)
          + '</span><span class="pl-vl">' + Number(m[2]).toFixed(1)
          + "</span>";
      } else if (m[4] !== null && m[4] !== undefined) {
        right = '<span class="pl-adp">Value ' + m[4]
          + ' · Grade</span><span class="pl-vl">'
          + Number(m[2]).toFixed(1) + "</span>";
      } else {
        right = '<span class="pl-vl">' + Number(m[2]).toFixed(1)
          + "</span>";
      }
      return '<div class="pl-row"><span class="pl-nm"><span class="pl-name">'
        + esc(m[0]) + "</span></span>"
        + '<span class="pl-right">' + right
        + "</span></div>";
    }).join("") + "</div>";
    popEl.innerHTML = html;
    var wide = members.length > 5 && window.innerWidth >= 720;
    popEl.classList.toggle("wide", wide);
    state.pop = { cls: cls, pos: pos, pm: true };
    popAnchor = cellEl;
    popEl.hidden = false;
    positionPop(cellEl);
    markPopCell();
  }
  function pmCellTap(cls, pos, cellEl) {
    if (state.pop && state.pop.pm && state.pop.cls === cls
        && state.pop.pos === pos) {
      closePop();
      return;
    }
    openPmPop(cls, pos, cellEl);
  }

  /* ── Shape chart: zoomed axis, legend above, pointer scrub ──
     Releasing the pointer leaves the last readout in place; on
     desktop, moving the mouse off the chart clears it. Any re-render
     resets the scrub. */
  function renderDrill() {
    if (state.cls === null || !DATA) { chart = null; return; }
    var vd = viewData();
    var a = vd[state.cls];
    var avg = avgCurve();
    var posTxt = state.pos === "ALL" ? "All positions" : state.pos;
    el("csDrillTitle").textContent = state.cls + " class shape";
    el("csDrillSub").textContent =
      (state.pos === "ALL"
        ? posTxt + " · " + (state.fmt === "SF" ? "Superflex" : "1QB")
        : posTxt)
      + " · Segments by " + (a.basis === "adp" ? "ADP"
                          : a.basis === "value" ? "value" : "grade")
      + (state.band !== null
         ? " · " + segName(state.band) + " highlighted" : "");
    el("csLgYear").textContent = state.cls;
    var cmpA = state.cmp !== null ? vd[state.cmp] : null;
    var cmpCurve = cmpA ? classCurve(state.cmp) : null;
    var lgc = el("csLgCmp");
    if (cmpA) {
      lgc.hidden = false;
      el("csLgCmpYear").textContent = state.cmp;
    } else {
      lgc.hidden = true;
    }
    // Stats are block data, not curve data: they render even while
    // the lazy curves are still in flight.
    var st = "";
    if (a.overall_rank !== null && a.overall_rank !== undefined) {
      st += '<div class="cs-stat"><b>#' + a.overall_rank
        + "</b><span>Overall of " + DATA.classes.length + "</span></div>";
    }
    st += '<div class="cs-stat"><b>' + fmt1(a.med20)
      + "</b><span>Median top 20</span></div>"
      + '<div class="cs-stat"><b>' + a.n90 + "</b><span>90+ elite</span></div>"
      + '<div class="cs-stat"><b>' + a.n80 + "</b><span>80+</span></div>"
      + '<div class="cs-stat"><b>' + a.n70 + "</b><span>70+</span></div>";
    if (state.pos === "ALL" && state.fmt === "SF") {
      st += '<div class="cs-stat"><b>' + a.qb80 + "</b><span>QB 80+</span></div>"
        + '<div class="cs-stat"><b>' + a.qb70 + "</b><span>QB 70+</span></div>";
    }
    el("csDrillStats").innerHTML = st;
    var curve = classCurve(state.cls);
    if (!curve) {
      // Curves are drill-in-only data on their own lazy payload;
      // the chart draws when they land (loadCurves re-renders).
      chart = null;
      el("csDrillSvg").innerHTML =
        '<div class="cs-chart-loading">Loading class shape…</div>';
      el("csChartTip").hidden = true;
      loadCurves();
      return;
    }
    var n = curve.length;
    var avgN = avg.slice(0, n);
    // Zoom the y-axis to the data: range across all curves, padded,
    // floor/ceiling snapped to round numbers.
    var lo = Infinity, hi = -Infinity;
    [curve, avgN, cmpCurve].forEach(function (c) {
      if (!c) return;
      c.forEach(function (v) {
        if (v !== null && v !== undefined) {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      });
    });
    if (!isFinite(lo)) { lo = 0; hi = 100; }
    var yMin = Math.max(0, Math.floor((lo - 4) / 5) * 5);
    var yMax = Math.min(100, Math.ceil((hi + 4) / 5) * 5);
    if (yMax - yMin < 20) {
      yMin = Math.max(0, yMin - 5);
      yMax = Math.min(100, yMax + 5);
      if (yMax - yMin < 20) {
        yMax = Math.min(100, yMin + 20);
        yMin = Math.max(0, yMax - 20);
      }
    }
    var host = el("csDrillSvg");
    var hostW = host.clientWidth || 720;
    var narrow = hostW <= 560;
    lastNarrow = narrow;
    var W = narrow ? Math.max(300, Math.round(hostW)) : 720;
    var H = narrow ? 300 : 272;
    var PL = narrow ? 30 : 38, PR = 10, PT = 16, PB = 24;
    var iw = W - PL - PR, ih = H - PT - PB;
    var X = function (r) { return PL + (r - 1) / (n - 1) * iw; };
    var Y = function (g) { return PT + (yMax - g) / (yMax - yMin) * ih; };
    chart = { curve: curve, avg: avgN, cmp: cmpCurve, n: n, W: W,
              PL: PL, PT: PT, iw: iw, ih: ih, X: X, Y: Y };
    var tickF = narrow ? 11.5 : 11;
    var yStep = (yMax - yMin) > 50 ? 20 : (yMax - yMin) > 25 ? 10 : 5;
    var s = '<svg viewBox="0 0 ' + W + " " + H
      + '" style="width:100%;height:auto;display:block" role="img">';
    for (var g = Math.ceil(yMin / yStep) * yStep; g <= yMax; g += yStep) {
      s += '<line x1="' + PL + '" y1="' + Y(g).toFixed(1) + '" x2="'
        + (W - PR) + '" y2="' + Y(g).toFixed(1)
        + '" stroke="#e3ebf3" stroke-width="1"/>';
      s += '<text x="' + (PL - 5) + '" y="' + (Y(g) + 4).toFixed(1)
        + '" font-size="' + tickF
        + '" fill="#8ba1b5" text-anchor="end" font-weight="600">'
        + g + "</text>";
    }
    var xTicks = [1, 6, 12, 18, 24, 30, 36, 42, 48].filter(function (r) {
      return r <= n;
    });
    if (n > 1 && xTicks.indexOf(n) < 0) xTicks.push(n);
    xTicks.forEach(function (r) {
      s += '<text x="' + X(r).toFixed(1) + '" y="' + (H - 6)
        + '" font-size="' + tickF
        + '" fill="#8ba1b5" text-anchor="middle" font-weight="600">'
        + r + "</text>";
    });
    if (state.band !== null) {
      var bLo = BAND_RANGES[state.band][0];
      var bHi = Math.min(BAND_RANGES[state.band][1], n);
      if (bLo <= n) {
        var stepX = iw / (n - 1);
        var x1 = Math.max(PL, X(bLo) - stepX / 2);
        var x2 = Math.min(W - PR, X(bHi) + stepX / 2);
        s += '<rect x="' + x1.toFixed(1) + '" y="' + PT + '" width="'
          + (x2 - x1).toFixed(1) + '" height="' + ih
          + '" fill="#4a97d4" opacity="0.13"/>';
        s += '<text x="' + ((x1 + x2) / 2).toFixed(1) + '" y="'
          + (PT + 13) + '" font-size="' + tickF
          + '" font-weight="800" fill="#122d4b" text-anchor="middle">'
          + BAND_LABELS[state.band] + "</text>";
      }
    }
    function pts(c) {
      return c.map(function (g, i) {
        return (g === null || g === undefined) ? null : [X(i + 1), Y(g)];
      }).filter(Boolean);
    }
    function line(c, attrs) {
      var p = pts(c);
      if (!p.length) return "";
      return '<polyline points="' + p.map(function (q) {
        return q[0].toFixed(1) + "," + q[1].toFixed(1);
      }).join(" ") + '" fill="none" ' + attrs + "/>";
    }
    var ap = pts(curve);
    if (ap.length) {
      s += '<path d="M ' + ap[0][0].toFixed(1) + ","
        + Y(yMin).toFixed(1) + " L " + ap.map(function (q) {
          return q[0].toFixed(1) + "," + q[1].toFixed(1);
        }).join(" L ") + " L " + ap[ap.length - 1][0].toFixed(1) + ","
        + Y(yMin).toFixed(1) + ' Z" fill="#4a97d4" opacity="0.16"/>';
    }
    s += line(avgN, 'stroke="#93a9bd" stroke-width="'
      + (narrow ? 2 : 1.8) + '" stroke-dasharray="5 4"');
    if (cmpCurve) {
      s += line(cmpCurve, 'stroke="#4a97d4" stroke-width="'
        + (narrow ? 2.6 : 2.4)
        + '" stroke-linejoin="round" stroke-linecap="round"');
    }
    s += line(curve, 'stroke="#122d4b" stroke-width="'
      + (narrow ? 3.2 : 2.8)
      + '" stroke-linejoin="round" stroke-linecap="round"');
    [1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48].forEach(function (r) {
      if (curve.length >= r && curve[r - 1] !== null
          && curve[r - 1] !== undefined) {
        s += '<circle cx="' + X(r).toFixed(1) + '" cy="'
          + Y(curve[r - 1]).toFixed(1) + '" r="' + (narrow ? 3 : 3.2)
          + '" fill="#122d4b"/>';
      }
    });
    s += '<g id="csScrubG" style="display:none">'
      + '<line id="csScrubLine" y1="' + PT + '" y2="' + (PT + ih)
      + '" stroke="#122d4b" stroke-width="1" opacity="0.4"/>'
      + '<circle id="csScrubDotB" r="' + (narrow ? 4.5 : 4)
      + '" fill="#ffffff" stroke="#7d97ad" stroke-width="2"/>'
      + '<circle id="csScrubDotC" r="' + (narrow ? 4.5 : 4)
      + '" fill="#4a97d4" stroke="#ffffff" stroke-width="1.5" style="display:none"/>'
      + '<circle id="csScrubDotA" r="' + (narrow ? 5 : 4.5)
      + '" fill="#122d4b" stroke="#ffffff" stroke-width="1.5"/>'
      + "</g>";
    s += "</svg>";
    host.innerHTML = s;
    el("csChartTip").hidden = true;
    var svg = host.querySelector("svg");
    svg.addEventListener("pointerdown", function (e) {
      scrubbing = true;
      try { svg.setPointerCapture(e.pointerId); } catch (err) {}
      scrubTo(e.clientX);
      e.preventDefault();
    });
    svg.addEventListener("pointermove", function (e) {
      if (scrubbing || e.pointerType === "mouse") scrubTo(e.clientX);
    });
    var endScrub = function () { scrubbing = false; };
    svg.addEventListener("pointerup", endScrub);
    svg.addEventListener("pointercancel", endScrub);
    svg.addEventListener("pointerleave", function (e) {
      if (e.pointerType === "mouse" && !scrubbing) clearScrub();
    });
  }

  function scrubTo(clientX) {
    if (!chart) return;
    var svg = document.querySelector("#csDrillSvg svg");
    if (!svg) return;
    var rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    var vx = (clientX - rect.left) / rect.width * chart.W;
    var idx = Math.round((vx - chart.PL) / chart.iw * (chart.n - 1));
    idx = Math.max(0, Math.min(chart.n - 1, idx));
    var rank = idx + 1;
    var gx = chart.X(rank);
    var g = el("csScrubG");
    if (!g) return;
    g.style.display = "";
    var ln = el("csScrubLine");
    ln.setAttribute("x1", gx.toFixed(1));
    ln.setAttribute("x2", gx.toFixed(1));
    var cv = chart.curve[idx], av = chart.avg[idx];
    var cm = chart.cmp ? chart.cmp[idx] : null;
    var dA = el("csScrubDotA"), dB = el("csScrubDotB");
    if (cv !== null && cv !== undefined) {
      dA.setAttribute("cx", gx.toFixed(1));
      dA.setAttribute("cy", chart.Y(cv).toFixed(1));
      dA.style.display = "";
    } else dA.style.display = "none";
    if (av !== null && av !== undefined) {
      dB.setAttribute("cx", gx.toFixed(1));
      dB.setAttribute("cy", chart.Y(av).toFixed(1));
      dB.style.display = "";
    } else dB.style.display = "none";
    var dC = el("csScrubDotC");
    if (dC) {
      if (cm !== null && cm !== undefined) {
        dC.setAttribute("cx", gx.toFixed(1));
        dC.setAttribute("cy", chart.Y(cm).toFixed(1));
        dC.style.display = "";
      } else dC.style.display = "none";
    }
    var tip = el("csChartTip");
    tip.innerHTML = '<div class="ct-rk">Rank ' + rank + "</div>"
      + "<div>" + state.cls + " · " + fmt1(cv) + "</div>"
      + (chart.cmp
         ? '<div class="ct-cmp">' + state.cmp + " · " + fmt1(cm) + "</div>"
         : "")
      + '<div class="ct-avg">Avg · ' + fmt1(av) + "</div>";
    tip.hidden = false;
    var wrapW = el("csDrillChart").clientWidth || rect.width;
    var cssX = gx / chart.W * rect.width;
    var half = tip.offsetWidth / 2;
    tip.style.left = Math.max(half + 1,
      Math.min(cssX, wrapW - half - 1)) + "px";
  }

  function clearScrub() {
    var g = el("csScrubG");
    if (g) g.style.display = "none";
    var tip = el("csChartTip");
    if (tip) tip.hidden = true;
  }

  /* ── Band popover + tap interactions ── */
  function markPopCell() {
    document.querySelectorAll(".cs-cell.on").forEach(function (c) {
      var isDrillBand = state.cls !== null
        && Number(c.dataset.cls) === state.cls
        && Number(c.dataset.band) === state.band;
      var isPopCell = popAnchor === c;
      if (!isDrillBand && !isPopCell) c.classList.remove("on");
    });
    if (popAnchor) popAnchor.classList.add("on");
  }
  function closePop() {
    state.pop = null;
    var popEl = el("csPop");
    if (popEl) popEl.hidden = true;
    if (popAnchor) {
      popAnchor.classList.remove("on");
      popAnchor = null;
    }
    markPopCell();
  }
  function positionPop(cellEl) {
    var popEl = el("csPop");
    var r = cellEl.getBoundingClientRect();
    var pw = popEl.offsetWidth, ph = popEl.offsetHeight;
    var vw = document.documentElement.clientWidth;
    var left = r.left + window.scrollX + r.width / 2 - pw / 2;
    left = Math.max(window.scrollX + 8,
      Math.min(left, window.scrollX + vw - pw - 8));
    var top = r.bottom + window.scrollY + 6;
    if (r.bottom + 6 + ph > window.innerHeight && r.top - 6 - ph > 0) {
      top = r.top + window.scrollY - 6 - ph;
    }
    popEl.style.left = left + "px";
    popEl.style.top = top + "px";
  }
  function openPop(cls, i, cellEl) {
    var vd = viewData();
    var a = vd[cls];
    var b = a.bands[i];
    if (b.mean === null || b.mean === undefined) return;
    var popEl = el("csPop");
    var cs = colStatsFor(vd)[i];
    var rank = colRank(vd, cls, i);
    var members = bandMembers(a, i);
    var grades = members.map(function (m) { return m[2]; });
    var med = medianOf(grades), best = Math.max.apply(null, grades);
    var colMeans = DATA.classes.map(function (c) {
      return vd[c].bands[i].mean;
    }).filter(function (v) { return v !== null && v !== undefined; });
    var colAvg = colMeans.reduce(function (s, v) { return s + v; }, 0)
      / colMeans.length;
    var d = b.mean - colAvg;
    var dTxt = (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(1);
    var basisTxt = a.basis === "adp" ? "ADP"
      : a.basis === "value" ? "Value" : "Grade";
    var posInfix = state.pos === "ALL" ? "" : " · " + state.pos;
    var html = '<div class="pop-h">' + cls + posInfix + " · " + segName(i)
      + " · " + basisTxt + " ranks " + BAND_RANGES[i][0] + "–"
      + BAND_RANGES[i][1] + "</div>"
      + '<div class="pop-stats">'
      + '<div class="cs-stat"><span>Players</span><b>' + b.n + "</b></div>"
      + '<div class="cs-stat"><span>Median</span><b>' + med.toFixed(1)
      + "</b></div>"
      + '<div class="cs-stat"><span>Best</span><b>' + best.toFixed(1)
      + "</b></div>"
      + '<div class="cs-stat"><span>Vs avg</span><b>' + dTxt + "</b></div>"
      + "</div>"
      + '<div class="pop-rank">#' + rank + " of " + cs.n
      + " classes in this segment</div>";
    html += '<div class="pop-list">' + members.map(function (m) {
      var posTag = state.pos === "ALL"
        ? '<span class="pl-pos"> · ' + esc(m[1]) + "</span>" : "";
      var right;
      if (m[3] !== null && m[3] !== undefined) {
        right = '<span class="pl-adp">ADP ' + Number(m[3]).toFixed(1)
          + '</span><span class="pl-vl">' + Number(m[2]).toFixed(1)
          + "</span>";
      } else if (m[4] !== null && m[4] !== undefined) {
        right = '<span class="pl-adp">Value ' + m[4]
          + ' · Grade</span><span class="pl-vl">'
          + Number(m[2]).toFixed(1) + "</span>";
      } else {
        right = '<span class="pl-vl">' + Number(m[2]).toFixed(1)
          + "</span>";
      }
      return '<div class="pl-row"><span class="pl-nm"><span class="pl-name">'
        + esc(m[0]) + "</span>" + posTag
        + '</span><span class="pl-right">' + right
        + "</span></div>";
    }).join("") + "</div>";
    html += '<div class="pop-act"><button type="button" id="csPopShape">'
      + "View class shape</button></div>";
    popEl.innerHTML = html;
    var wide = members.length > 5 && window.innerWidth >= 720;
    popEl.classList.toggle("wide", wide);
    state.pop = { cls: cls, band: i };
    popAnchor = cellEl;
    popEl.hidden = false;
    positionPop(cellEl);
    markPopCell();
    el("csPopShape").addEventListener("click", function () {
      var c = state.pop.cls, bIdx = state.pop.band;
      closePop();
      if (state.cmp === c) state.cmp = null;
      state.cls = c;
      state.band = bIdx;
      render();
      el("csDrill").scrollIntoView({ block: "nearest",
                                     behavior: "smooth" });
    });
  }
  function cellTap(cls, i, cellEl) {
    if (state.pop && state.pop.cls === cls && state.pop.band === i) {
      closePop();
      return;
    }
    openPop(cls, i, cellEl);
  }
  function labelTap(cls) {
    closePop();
    if (state.cls === null) {
      state.cls = cls; state.band = null;
    } else if (cls === state.cls && state.band !== null) {
      state.band = null;
    } else if (cls === state.cls) {
      state.cls = null; state.cmp = null;
    } else if (cls === state.cmp) {
      state.cmp = null;
    } else {
      state.cmp = cls;
    }
    render();
  }

  /* ── View switching + data load ── */
  var loadStarted = false;
  function loadData() {
    if (loadStarted) return;
    loadStarted = true;
    fetch("/api/prospects/class-strength")
      .then(function (r) {
        if (!r.ok) throw new Error("class-strength " + r.status);
        return r.json();
      })
      .then(function (data) {
        DATA = data;
        var ld = el("csLoading");
        if (ld) ld.style.display = "none";
        render();
      })
      .catch(function () {
        var ld = el("csLoading");
        if (ld) ld.style.display = "none";
        var er = el("csError");
        if (er) er.style.display = "";
      });
  }

  window.csSetView = function (view) {
    closePop();
    state.cmp = null;
    document.querySelectorAll("#csViewSeg button").forEach(function (x) {
      x.classList.toggle("on", x.dataset.csview === view);
    });
    el("rk-panel-rankings").style.display =
      view === "players" ? "" : "none";
    el("rk-panel-class").style.display =
      view === "class" ? "" : "none";
    if (view === "class") {
      loadData();
      if (DATA) render();
    }
  };
  window.csSetPos = function (pos) {
    closePop();
    state.cmp = null;
    state.sortHm = null;
    state.sortPm = null;
    // No All chip: no chip selected means every position shows, and
    // tapping the active chip again clears it back to ALL.
    state.pos = pos === state.pos ? "ALL" : pos;
    document.querySelectorAll("#csPosSeg button").forEach(function (x) {
      var on = x.dataset.pos === state.pos;
      x.classList.toggle("active", on);
      x.setAttribute("aria-pressed", on ? "true" : "false");
    });
    render();
  };
  window.csSetFmt = function (fmt) {
    closePop();
    state.cmp = null;
    state.sortHm = null;
    state.sortPm = null;
    state.fmt = fmt;
    document.querySelectorAll("#csFmtSeg button").forEach(function (x) {
      x.classList.toggle("on", x.dataset.fmt === fmt);
    });
    if (state.pos === "ALL") render();
  };

  document.addEventListener("click", function (e) {
    if (!state.pop) return;
    var popEl = el("csPop");
    if (popEl && popEl.contains(e.target)) return;
    if (e.target.closest && e.target.closest(".cs-cell[data-band]")) {
      return;
    }
    closePop();
  });
  // Sortable column headers: segment labels on the heat map,
  // position labels on the positional map.
  document.querySelectorAll(".cs-hm-seg [data-sort-band]")
    .forEach(function (h) {
      h.addEventListener("click", function () {
        sortTap("hm", Number(h.dataset.sortBand));
      });
    });
  document.querySelectorAll(".cs-pm-head [data-sort-pos]")
    .forEach(function (h) {
      h.addEventListener("click", function () {
        sortTap("pm", h.dataset.sortPos);
      });
    });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") closePop();
  });
  // Tapping off the chart clears the scrub readout. The readout is
  // pointer-events:none, and touch scrubs never fire pointerleave,
  // so without this the last rank's readout sticks on the chart
  // after the user's finger leaves it. The drill-in panel itself
  // is content, not a floating layer: page taps do not close it.
  document.addEventListener("pointerdown", function (e) {
    if (!chart) return;
    var wrap = el("csDrillChart");
    if (wrap && e.target && wrap.contains(e.target)) return;
    clearScrub();
  });
  window.addEventListener("resize", function () {
    closePop();
    var panel = el("csDrill");
    if (state.cls !== null && DATA && panel && !panel.hidden) {
      var sc = panel.closest ? panel.closest(".cs-scroll") : null;
      if (sc) panel.style.width = sc.clientWidth + "px";
      var w = el("csDrillSvg").clientWidth || 720;
      if ((w <= 560) !== lastNarrow) renderDrill();
    }
  });
})();
