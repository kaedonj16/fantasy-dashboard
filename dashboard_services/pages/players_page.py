"""Player Rankings (/players) page shell.

The static HTML/CSS/JS for the rankings page -- filters, skeleton, table header,
and styles. Extracted verbatim from app.py's page_players to shrink the monolith;
the route still assembles the dynamic parts (server-rendered rows, SEO intro,
TE-premium + league-context scripts) around this shell.
"""


def build_players_shell() -> str:
    body_html = """
    <div class="card central">
      <div class="card-body" style="padding-top:0;">

        <!-- Controls: merged header rows. Row 1 pairs the title with the
             Dynasty / Redraft / ROS toggle and search; Row 2 is ONE
             unified row: position chips, a divider, and a single Sort
             chip (whose menu carries the five sorts) on the left, and
             the utility group on the right (league context, then
             Legend / Settings; the Settings button opens the panel
             holding league format, league size and TE premium).
             Compact controls approved by Kaedon 2026-12-16 (mock:
             player-rankings compact controls); the utility group
             sharing Row 2's line is his same-day follow-up ("could
             all be on the same row"). At tablet / phone widths the
             utility group drops to its own full-width line under the
             chips, and the phone stack collapses to title, full-width
             mode segment, search, chip row, utility line, count. -->
        <div class="filter-controls-container">
          <!-- Row 1: title, format toggles, search -->
          <div class="filter-row filter-row-primary pr-head-row1">
            <div class="pr-titleblock">
              <h1 class="page-head-title">Player Rankings</h1>
              <p class="page-head-sub"><span id="prSubtitle">By dynasty value</span></p>
            </div>
            <div class="pr-seg" role="group" aria-label="Scoring type" id="prScoringSeg">
              <button type="button" class="pr-segbtn active" data-value="dynasty" onclick="prSetScoringType('dynasty')">Dynasty</button>
              <button type="button" class="pr-segbtn" data-value="redraft" onclick="prSetScoringType('redraft')">Redraft</button>
              <button type="button" class="pr-segbtn" data-value="ros" onclick="prSetScoringType('ros')">Rest of Season</button>
            </div>
            <!-- League format (1QB / SF) and league size live in the
                 Settings panel, not inline: one Settings button opens
                 all settings together (Kaedon, 2026-11-22). -->
            <!-- Search -->
            <div class="filter-search">
              <input id="prSearch" type="text" placeholder="Search players…" autocomplete="off"
                aria-label="Search players"
                style="width:100%;padding:8px 32px 8px 34px;border-radius:8px;
                       border:1px solid var(--border);background:var(--card-bg);
                       color:var(--text);font-size:13px;outline:none;box-sizing:border-box;">
              <span style="position:absolute;left:10px;top:50%;transform:translateY(-50%);
                           color:var(--text-muted);font-size:13px;pointer-events:none;"><i class="fa-solid fa-magnifying-glass"></i></span>
              <button id="prSearchClear" onclick="prClearSearch()" type="button"
                aria-label="Clear search"
                style="display:none;position:absolute;right:8px;top:50%;transform:translateY(-50%);
                       background:none;border:none;cursor:pointer;color:var(--text-muted);
                       font-size:15px;line-height:1;padding:2px;">&#x2715;</button>
            </div>

          </div>

          <!-- View toggle (Rankings / By Category): Dynasty only, as
               built in #3688, but it now renders immediately in
               Dynasty mode instead of waiting for a snapshot to load
               (Kaedon, 2026-12-16: the feature must be findable in
               the mode where it belongs). rankings.js scopes the row
               to Dynasty; without a snapshot the category view fails
               closed to an honest empty state. Categories are a
               monthly snapshot, values stay live. -->
          <div class="filter-row pr-view-row" id="prViewToggleRow">
            <div class="pr-seg pr-seg-sm" role="group" aria-label="View" id="prViewSeg">
              <button type="button" class="pr-segbtn active" data-view="rankings" onclick="prSetViewMode('rankings')">Rankings</button>
              <button type="button" class="pr-segbtn" data-view="categories" onclick="prSetViewMode('categories')">By Category</button>
            </div>
            <!-- The one snapshot date element (Kaedon, 2026-12-17):
                 a small muted subscript in the toggle row, reading
                 "Categories as of Dec 16, 2026". rankings.js fills it
                 only in category mode when a snapshot date exists and
                 the snapshot is non-empty; never a placeholder date,
                 and no second date element anywhere on the page. -->
            <span class="pr-cat-snapshot" id="prCatSnapshot" style="display:none;"></span>
          </div>

          <!-- Row 2: one unified chip row: position chips, a divider,
               and a single Sort chip whose menu carries the five sorts.
               There is NO All chip (Kaedon, 2026-12-16: "get rid of
               'all' and clean it up"): no position selected means every
               position shows, and tapping the active chip again clears
               it. -->
          <div class="filter-row filter-row-secondary pr-head-row2">
            <!-- Position filters -->
            <div class="otc-day-filters filter-positions br-chip-pop" role="group" aria-label="Filter by position">
              <button type="button" class="otc-day-filter pos-pill" data-pos="QB" aria-pressed="false" onclick="prTogglePos('QB')">QB</button>
              <button type="button" class="otc-day-filter pos-pill" data-pos="RB" aria-pressed="false" onclick="prTogglePos('RB')">RB</button>
              <button type="button" class="otc-day-filter pos-pill" data-pos="WR" aria-pressed="false" onclick="prTogglePos('WR')">WR</button>
              <button type="button" class="otc-day-filter pos-pill" data-pos="TE" aria-pressed="false" onclick="prTogglePos('TE')">TE</button>
              <button type="button" class="otc-day-filter pos-pill" data-pos="PICK" aria-pressed="false" onclick="prTogglePos('PICK')">Picks</button>
            </div>
            <span class="pr-vdiv" aria-hidden="true"></span>
            <!-- Sort chip + picker menu (the menu anchors to this row's
                 right edge). The five sorts the old sliding pill carried;
                 ADP / Name stay reachable from the column headers. -->
            <button type="button" class="pr-sort-chip" id="prSortChip" aria-haspopup="true" aria-expanded="false" onclick="prToggleSortMenu()">Sort: <span id="prSortChipLabel">Value</span> <span class="pr-sort-caret" aria-hidden="true">&#x25BE;</span></button>
            <div id="prSortMenu" class="pr-sort-menu" style="display:none;" role="menu" aria-label="Sort by">
              <button type="button" class="pr-sort-opt active" data-sortkey="value" role="menuitemradio" aria-checked="true" onclick="prPickSort('value')">Value</button>
              <button type="button" class="pr-sort-opt" data-sortkey="ppg" role="menuitemradio" aria-checked="false" onclick="prPickSort('ppg')">PPG</button>
              <button type="button" class="pr-sort-opt" data-sortkey="total_pts" role="menuitemradio" aria-checked="false" onclick="prPickSort('total_pts')">Total Points</button>
              <button type="button" class="pr-sort-opt" data-sortkey="age" role="menuitemradio" aria-checked="false" onclick="prPickSort('age')">Age</button>
              <button type="button" class="pr-sort-opt" data-sortkey="pos_rank" role="menuitemradio" aria-checked="false" onclick="prPickSort('pos_rank')">Pos Rank</button>
            </div>
            <!-- ADP source: only appears when sorting by ADP (per-source
                 columns replace it whenever the server sends them). -->
            <div class="filter-sort" id="prAdpSrcWrap" style="display:none;">
              <label class="filter-label" for="prAdpSource">ADP source</label>
              <select id="prAdpSource" onchange="prReloadAdpSource()"></select>
            </div>
            <!-- Hidden sort select: kept as the sync target for column-header
                 clicks and the ADP / Name sorts the Sort menu does not carry. -->
            <div class="filter-sort" style="display:none;">
              <label class="filter-label" for="prSort">Sort by</label>
              <select id="prSort" onchange="prSetSortKey(this.value)">
                <option value="value">Value</option>
                <option value="adp">ADP</option>
                <option value="age">Age</option>
                <option value="pos_rank">Pos Rank</option>
                <option value="ppg">PPG</option>
                <option value="total_pts">Total Points</option>
                <option value="name">Name (A-Z)</option>
              </select>
            </div>
            <!-- Utility group: the active league's context and the
                 Legend / Settings buttons share Row 2's line on
                 desktop, grouped on the right and vertically centered
                 (Kaedon, 2026-12-16: "could all be on the same row");
                 at tablet / phone widths the group drops to its own
                 full-width line under the chips. The settings summary
                 is the active league's format, size and scoring basis
                 at a glance (approved ROS mock, Kaedon 2026-11-22),
                 filled by updateSettingsIndicator() in rankings.js. -->
            <span class="pr-util-group">
            <span id="prSettingsSummary" class="pr-settings-summary"></span>
            <span class="pr-util-actions">
              <span style="position:relative;">
                <button id="prLegendBtn" class="filter-settings-btn" onclick="prToggleLegend()" type="button">Legend</button>
                <div id="prLegendPanel" class="filter-settings-panel" style="display:none;">
                  <div class="settings-section">
                    <span class="settings-section-label">Value tiers</span>
                    <div class="pr-legend-tiers">
                      <span><i style="background:#10b981"></i>T1 Elite</span>
                      <span><i style="background:#22d3ee"></i>T2 Star</span>
                      <span><i style="background:#3b82f6"></i>T3 High-End Starter</span>
                      <span><i style="background:#8b5cf6"></i>T4 Starter</span>
                      <span><i style="background:#a855f7"></i>T5 Flex</span>
                      <span><i style="background:#f59e0b"></i>T6 Bench</span>
                      <span><i style="background:#f97316"></i>T7 Deep Bench</span>
                      <span><i style="background:#94a3b8"></i>T8 Handcuff</span>
                      <span><i style="background:#64748b"></i>T9 Fringe</span>
                    </div>
                  </div>
                  <div class="settings-section">
                    <span class="settings-section-label">Row marks</span>
                    <p class="pr-legend-note"><span class="pr-rank-delta up">&#9650;3</span> / <span class="pr-rank-delta down">&#9660;3</span> spots moved in the overall rankings over the last 7 days. The small line beside the player is the 7-day value trend.</p>
                  </div>
                </div>
              </span>
              <!-- Settings button -->
              <span style="position:relative;">
              <button id="prSettingsBtn" class="filter-settings-btn" onclick="prToggleSettings()">
                Settings
              </button>

              <!-- Settings panel (hidden by default) -->
              <div id="prSettingsPanel" class="filter-settings-panel" style="display:none;">
                <div class="settings-section">
                  <span class="settings-section-label">Scoring Type</span>
                  <div class="settings-toggle-group">
                    <button class="settings-toggle active" data-value="dynasty" onclick="prSetScoringType('dynasty')">Dynasty</button>
                    <button class="settings-toggle" data-value="redraft" onclick="prSetScoringType('redraft')">Redraft</button>
                    <button class="settings-toggle" data-value="ros" onclick="prSetScoringType('ros')">Rest of Season</button>
                  </div>
                </div>
                <div class="settings-section" id="prRosWindowSection" style="display:none;">
                  <span class="settings-section-label">Window</span>
                  <div class="settings-toggle-group">
                    <button class="settings-toggle active" data-value="all" onclick="prSetRosWindow('all')">All ROS</button>
                    <button class="settings-toggle" data-value="stretch" onclick="prSetRosWindow('stretch')">Stretch</button>
                    <button class="settings-toggle" data-value="playoffs" id="prRosPlayoffsBtn" onclick="prSetRosWindow('playoffs')">Playoffs</button>
                  </div>
                </div>
                <div class="settings-section" id="prFormatSection">
                  <span class="settings-section-label">League Format</span>
                  <div class="settings-toggle-group">
                    <button class="settings-toggle active" data-value="1qb" onclick="prSetLeagueType('1qb')">1QB</button>
                    <button class="settings-toggle" data-value="sf" onclick="prSetLeagueType('sf')">SF</button>
                  </div>
                </div>
                <div class="settings-section" id="prSizeSection">
                  <span class="settings-section-label">League Size</span>
                  <div class="settings-toggle-group">
                    <button class="settings-toggle" data-value="8" onclick="prSetSize(8)">8</button>
                    <button class="settings-toggle active" data-value="10" onclick="prSetSize(10)">10</button>
                    <button class="settings-toggle" data-value="12" onclick="prSetSize(12)">12</button>
                    <button class="settings-toggle" data-value="14" onclick="prSetSize(14)">14</button>
                  </div>
                </div>
                <div class="settings-section" id="prTepSection">
                  <span class="settings-section-label">TE Premium</span>
                  <div class="settings-toggle-group">
                    <button class="settings-toggle active" data-value="0" onclick="prSetTePremium(0)">Off</button>
                    <button class="settings-toggle" data-value="0.5" onclick="prSetTePremium(0.5)">+0.5</button>
                    <button class="settings-toggle" data-value="1" onclick="prSetTePremium(1)">+1.0</button>
                  </div>
                </div>
              </div>
              </span>
            </span>
            </span>
          </div>
        </div>

        <!-- Loading: a skeleton list shaped like the ranked rows, so the table
             swaps in without a spinner and without the layout jumping. This
             block lives in a plain (non-f) string, so the rows are literal. -->
        <div id="prLoading" class="sk-list" role="status" aria-live="polite" aria-busy="true" style="margin-top:8px;">
          <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-80"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
          <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-60"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
          <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-80"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
          <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-60"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
          <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-80"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
          <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-60"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
          <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-80"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
          <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-60"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
        </div>

        <!-- Player count + CSV export (one row, per the approved mobile mock;
             app.py's SSR pass swaps this exact string to reveal the row).
             Icon is an inline SVG in currentColor, same as Prospects: the
             old PNG glyph is solid black in both themes. -->
        <div id="prCountRow" style="display:none;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;">
          <span id="prCount" style="font-size:13px;color:var(--text-muted);"></span>
          <button type="button" onclick="prExportCSV()" title="Download current list as CSV"
            style="padding:5px 10px;border-radius:8px;border:1px solid var(--border);
                   background:var(--surface);color:var(--text);font-size:12px;font-weight:600;
                   cursor:pointer;display:flex;align-items:center;gap:6px;white-space:nowrap;">
            <svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v11"/><path d="m7.5 10.5 4.5 4.5 4.5-4.5"/><path d="M4 19h16"/></svg> Export CSV
          </button>
        </div>

        <div id="prTableScroll">
        <!-- Table header -->
        <div id="prTableHeader" style="display:none;
             grid-template-columns:50px minmax(0,1fr) 64px 96px 108px;
             padding:7px 12px;border-radius:6px;
             background:var(--accent-soft);font-size:11px;
             font-weight:700;color:var(--accent);letter-spacing:0.04em;
             text-transform:uppercase;" class="pr-grid-row">
          <span>#</span>
          <span data-pr-sort-col="player" role="button" tabindex="0" title="Sort by player name">Player</span>
          <span id="prPpgHeader" data-pr-sort-col="ppg" role="button" tabindex="0" title="Sort by fantasy points per game" style="text-align:center;">PPG</span>
          <span id="prTotalHeader" data-pr-sort-col="total_pts" role="button" tabindex="0" title="Sort by total points" style="text-align:center;">Total Points</span>
          <span id="prSortHeader" data-pr-sort-col="sort" role="button" tabindex="0" title="Sort direction: click to flip" style="text-align:center;">Value</span>
        </div>

        <!-- Player rows -->
        <div id="prList"></div>
        </div>

        <!-- Empty state -->
        <div id="prEmpty" class="empty-state is-compact" style="display:none;" role="status">
          <span class="empty-state-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m20 20-4.7-4.7"/></svg>
          </span>
          <p class="empty-state-title">No players match</p>
          <p class="empty-state-msg">Try clearing a filter or searching a different name.</p>
        </div>

      </div>
    </div>

    <style>
      /* One grid for header + rows (approved rework): rank | player |
         PPG | Total Points | Value. Pos / team / age / sparkline live in
         the player subline now, so the numeric columns are wide enough to
         center exactly under their headers. */
      .pr-grid-row {
        display: grid;
        grid-template-columns: 50px minmax(0, 1fr) 64px 96px 108px;
        align-items: center;
        column-gap: 8px;
      }
      /* ROS plain list (Kaedon, 2026-11-22): in Rest of Season mode the
         board shows rank, player and Exp. Games only. The PPG and Value
         columns are hidden and the grid collapses to the three tracks
         that remain, on the header and every row. */
      #prTableScroll.pr-ros-plain .pr-grid-row:not(.pr-adp-mode) {
        grid-template-columns: 50px minmax(0, 1fr) 96px !important;
      }
      #prTableScroll.pr-ros-plain .pr-ppg,
      #prTableScroll.pr-ros-plain .pr-value,
      #prTableScroll.pr-ros-plain #prPpgHeader,
      #prTableScroll.pr-ros-plain #prSortHeader {
        display: none !important;
      }
      .pr-grid-row.pr-adp-mode { column-gap: 0; }
      /* Tighter rows (Kaedon, 2026-12-18): 56px -> 53px desktop so
         more players fit on screen at once; phones keep a 55px floor
         in the 640px block below so rows stay tappable. */
      .pr-player-row {
        padding: 0 12px;
        min-height: 53px;
        align-items: stretch;
        cursor: pointer;
        transition: background 0.12s ease;
      }
      .pr-player-row:hover { background: var(--accent-soft); }
      .pr-ppg { text-align: center; font-size: 14px; font-weight: 600; font-variant-numeric: tabular-nums; align-self: center; }
      .pr-total { text-align: center; font-size: 13px; font-weight: 600; color: var(--text-muted); font-variant-numeric: tabular-nums; align-self: center; }
      /* Headshot cell (player-modal treatment): full row height, square
         corners, bust flush on the row's bottom hairline. The initials
         disc is the fallback only, revealed when every image source
         fails (see prImgFallback in rankings.js). */
      .pr-photo {
        flex: none;
        align-self: stretch;
        display: flex;
        align-items: flex-end;
        width: 46px;
      }
      .pr-hs {
        width: 46px;
        height: 100%;
        display: block;
        object-fit: cover;
        object-position: top;
        border-radius: 0;
        background: transparent;
      }
      .pr-mono {
        width: 38px;
        height: 38px;
        flex: none;
        border-radius: 50%;
        align-items: center;
        justify-content: center;
        align-self: center;
        margin: 0 auto;
        background: var(--accent);
        color: #fff;
        font-size: 12.5px;
        font-weight: 800;
        letter-spacing: 0.02em;
      }
      .pr-name-text {
        display: flex;
        flex-direction: column;
        align-items: flex-start;
        justify-content: center;
        gap: 2px;
        min-width: 0;
        align-self: center;
        /* Hard guard: name-block content never paints over the numeric
           columns, however long a name, label or subline gets. */
        overflow: hidden;
      }
      .pr-age-sep {
        color: var(--text-muted);
        opacity: 0.6;
        font-weight: 600;
        flex: none;
      }
      .pr-age-inline { font-weight: 600; color: var(--text-muted); white-space: nowrap; }
      /* ROS mode: remaining-schedule rank muted after the player name
         (desktop). On phones it rides the subline instead. */
      .pr-sched { font-size: 11px; font-weight: 600; color: var(--text-muted); white-space: nowrap; }
      /* Role job label after the player name: same quiet treatment as
         the schedule rank, never a badge. No margin-left on either: the
         .pr-name-main gap already spaces them on the name line, and a
         margin would indent the label when it wraps under the name. */
      .pr-role-label { font-size: 11px; font-weight: 600; color: var(--text-muted); white-space: nowrap; }
      .pr-player-row + .pr-player-row { border-top: 1px solid var(--border); }
      #prTableScroll.pr-adp-scroll {
        overflow-x: auto;
        overscroll-behavior-x: contain;
        scrollbar-width: thin;
        /* Stay viewport-width so wide ADP rows scroll *inside* this wrapper
           instead of expanding the page (html/body clip overflow-x). */
        width: 100%;
        max-width: 100%;
        min-width: 0;
      }
      #prTableScroll.pr-adp-scroll .pr-adp-mode {
        min-width: max-content;
      }
      #prTableScroll.pr-adp-scroll .pr-name {
        min-width: 150px;
      }
      /* A sticky child cannot track the page viewport through an overflow-x
         scroller reliably: browsers treat that wrapper as its sticky scroll
         container, which made the header float over arbitrary player rows.
         Keep the ADP header at the top of its horizontally scrolling table. */
      #prTableScroll.pr-adp-scroll #prTableHeader {
        position: static;
      }
      .pr-rank {
        font-size: 14px;
        font-weight: 700;
        color: var(--text-muted);
        display: inline-flex;
        align-items: baseline;
        gap: 4px;
        justify-content: flex-start;
        white-space: nowrap;
        align-self: center;
        line-height: 1.25;
        font-variant-numeric: tabular-nums;
      }
      .pr-rank-arrow {
        font-size: 15px;
        font-weight: 700;
        line-height: 1;
      }
      .pr-rank-arrow.up   { color: #22c55e; }
      .pr-rank-arrow.down { color: #ef4444; }
      /* Overall rank movement, inline to the RIGHT of the rank number. */
      .pr-rank-delta {
        font-size: 10.5px;
        font-weight: 800;
        line-height: 1;
        white-space: nowrap;
      }
      .pr-rank-delta.up   { color: var(--win); }
      .pr-rank-delta.down { color: var(--loss); }
      .pr-arrows {
        display: flex;
        justify-content: center;
        align-items: center;
        font-size: 11px;
      }
      .pr-name {
        font-size: 14.5px;
        font-weight: 600;
        color: var(--text);
        display: flex;
        flex-direction: row;
        align-items: stretch;
        gap: 11px;
        min-width: 0;
        height: 100%;
      }
      .pr-name-main {
        display: flex;
        align-items: center;
        gap: 5px;
        flex-wrap: wrap;
        min-width: 0;
      }
      /* Subline under the name at every width (approved rework): sparkline,
         then "POSRANK · TEAM" as plain text exactly like the live join,
         then a muted middle-dot separator, then the age. */
      .pr-sub {
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 11px;
        font-weight: 600;
        color: var(--text-muted);
        white-space: nowrap;
        min-width: 0;
        max-width: 100%;
        overflow: hidden;
      }
      /* The subline's plain text segment shrinks and ellipsizes instead
         of running underneath the PPG / Value numbers on narrow rows. */
      .pr-sub > span:not([class]) {
        min-width: 0;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
      }
      .pr-sub > .pr-spark-sub-canvas { flex: none; }
      .pr-value {
        text-align: center;
        font-size: 19px;
        font-weight: 800;
        color: var(--accent);
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
        align-self: center;
      }
      /* Per-source ADP columns (sort-by-ADP view) */
      .pr-adp-head {
        text-align: center;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        user-select: none;
        transition: color 0.12s ease;
      }
      .pr-adp-head:hover { color: var(--text); }
      .pr-adp-head-active { color: var(--accent); }
      .pr-adp-sort-caret { font-size: 11px; }
      .pr-adp-cell {
        text-align: center;
        font-size: 13px;
        font-weight: 600;
        color: var(--text-muted);
        font-variant-numeric: tabular-nums;
      }
      .pr-adp-cell-active { color: var(--accent); font-weight: 700; }
      /* The number keeps its own centered box; the arrow hangs off its right edge
         with absolute positioning so it never shifts the number off-center. */
      .pr-adp-num { position: relative; display: inline-block; }
      /* Comparison arrow vs the sorted ADP source: green ▲ when this source ranks
         the player higher (earlier pick), red ▼ when lower (later pick). */
      .pr-adp-arrow { position: absolute; left: 100%; top: 50%; transform: translateY(-50%); margin-left: 3px; font-size: 11px; line-height: 1; }
      .pr-adp-arrow.up   { color: var(--win); }
      .pr-adp-arrow.down { color: var(--loss); }
      /* Compact Pos/Age/Team columns kept in the ADP view on desktop */
      .pr-adp-meta-h {
        text-align: center;
        font-size: 11px;
        opacity: 0.85;
      }
      .pr-adp-meta {
        text-align: center;
        font-size: 11px;
        color: var(--text-muted);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }
      /* Sticky table header */
      #prTableHeader {
        position: sticky;
        top: 60px;
        z-index: 5;
        border-radius: 6px;
        margin-bottom: 2px;
      }
      /* Clickable sort headers (AM-table pattern): pointer + arrow on active */
      #prTableHeader [data-pr-sort-col] {
        cursor: pointer;
        user-select: none;
        -webkit-tap-highlight-color: transparent;
      }
      #prTableHeader [data-pr-sort-col]:hover { color: var(--text); }
      #prTableHeader [data-pr-sort-col]:focus-visible {
        outline: 2px solid var(--accent);
        outline-offset: 2px;
      }

      /* Filter Controls */
      .filter-controls-container {
        display: flex;
        flex-direction: column;
        gap: 12px;
        padding: 16px 0 14px;
        border-bottom: 1px solid var(--border);
        margin-bottom: 12px;
      }
      .filter-row {
        display: flex;
        align-items: center;
        gap: 10px;
        flex-wrap: wrap;
        justify-content: space-between;
      }
      .filter-row-primary {
        gap: 12px;
      }
      .filter-row-secondary {
        padding-top: 4px;
        flex-wrap: nowrap;
        align-items: center;
      }
      .filter-row-secondary .active-settings-indicator {
        flex: 1;
        min-width: 0;
        overflow-x: auto;
        scrollbar-width: none;
        flex-wrap: nowrap;
      }
      .filter-row-secondary .active-settings-indicator::-webkit-scrollbar { display: none; }
      .filter-row-secondary .filter-sort-group { flex-shrink: 0; }
      .filter-search {
        position: relative;
        flex: 1;
        min-width: 200px;
      }
      .filter-positions {
        display: flex;
        gap: 6px;
        flex-wrap: wrap;
      }
      .filter-settings-btn {
        padding: 7px 14px;
        border-radius: 8px;
        border: 1px solid var(--border);
        background: var(--card-bg);
        color: var(--text);
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        display: flex;
        align-items: center;
        gap: 6px;
        white-space: nowrap;
        transition: transform 0.12s ease,opacity 0.12s ease,background-color 0.12s ease,color 0.12s ease,border-color 0.12s ease,box-shadow 0.12s ease;
      }
      .filter-settings-btn:hover {
        background: var(--accent-soft);
        border-color: var(--accent);
        color: var(--accent);
      }
      .filter-settings-panel {
        position: absolute;
        top: 100%;
        right: 0;
        margin-top: 8px;
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 12px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.15);
        padding: 16px;
        min-width: 260px;
        z-index: 1000;
      }
      .settings-section {
        margin-bottom: 16px;
      }
      .settings-section:last-of-type {
        margin-bottom: 0;
      }
      .settings-section-label {
        display: block;
        font-size: 11px;
        font-weight: 700;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 8px;
      }
      .settings-toggle-group {
        display: flex;
        gap: 6px;
      }
      .settings-toggle {
        flex: 1;
        padding: 8px 12px;
        border-radius: 8px;
        border: 1px solid var(--border);
        background: var(--card-bg);
        color: var(--text-muted);
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        transition: transform 0.12s ease,opacity 0.12s ease,background-color 0.12s ease,color 0.12s ease,border-color 0.12s ease,box-shadow 0.12s ease;
      }
      .settings-toggle.active {
        background: var(--accent);
        color: #fff;
        border-color: var(--accent);
      }
      .active-settings-indicator {
        display: flex;
        gap: 6px;
        align-items: center;
        flex-wrap: wrap;
      }
      .active-setting-tag {
        padding: 4px 10px;
        border-radius: var(--radius-pill, 8px);
        background: var(--accent-soft);
        color: var(--accent);
        font-size: 11px;
        font-weight: 600;
      }
      /* Current-settings summary next to the Settings button (approved
         ROS mock, Kaedon 2026-11-22): one muted line, bold navy
         segments — "1QB · 12 team · PPR" — filled by
         updateSettingsIndicator() in rankings.js. */
      .pr-settings-summary {
        font-size: 12.5px;
        font-weight: 700;
        color: var(--text-muted);
        white-space: nowrap;
        align-self: center;
      }
      .pr-settings-summary b { color: var(--accent); font-weight: 800; }
      .filter-sort-group {
        display: flex;
        align-items: center;
        gap: 10px;
        flex-shrink: 0;
      }
      .filter-sort {
        display: flex;
        align-items: center;
        gap: 8px;
      }
      .filter-sort select {
        padding: 7px 30px 7px 11px;
        border-radius: 9px;
        border: 1px solid var(--border);
        background: var(--card-bg);
        color: var(--text);
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        outline: none;
        min-height: 36px;
        min-width: 128px;
        transition: border-color 0.12s, box-shadow 0.12s;
        /* Custom chevron so both selects match across platforms */
        -webkit-appearance: none;
        appearance: none;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%2394a3b8' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E");
        background-repeat: no-repeat;
        background-position: right 11px center;
      }
      .filter-sort select:hover {
        border-color: var(--accent);
      }
      .filter-sort select:focus {
        border-color: var(--accent);
        box-shadow: 0 0 0 3px var(--accent-soft);
      }
      .filter-label {
        font-size: 11px;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.04em;
      }

      /* Merged header rows (approved rework) */
      /* Row 1 is a grid with fixed tracks for the format segments and the
         search box: the title/subtitle column is 1fr, so the subtitle
         getting longer in Redraft ("this-season redraft value") can no
         longer push the Dynasty/Redraft + 1QB/SF toggles and the search
         sideways when switching scoring type. The subtitle itself is
         pinned to one line so it can never wrap and push Row 2 down. */
      .pr-head-row1 {
        display: grid;
        grid-template-columns: minmax(0, 1fr) auto minmax(190px, 240px);
        align-items: center;
        justify-content: stretch;
        gap: 14px;
      }
      .pr-titleblock { min-width: 0; }
      .pr-titleblock .page-head-sub {
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }
      .pr-head-row1 .filter-search {
        margin-left: 0;
        flex: none;
        min-width: 0;
        width: 100%;
      }
      .pr-seg {
        display: inline-flex;
        gap: 3px;
        padding: 3px;
        border: 1px solid var(--border);
        border-radius: var(--radius-pill);
        background: var(--bg-alt, #f4f6f8);
        flex: none;
      }
      .pr-segbtn {
        border: 0;
        background: transparent;
        color: var(--text-muted);
        font: inherit;
        font-size: 12.5px;
        font-weight: 700;
        padding: 6px 12px;
        border-radius: 6px;
        cursor: pointer;
        white-space: nowrap;
      }
      .pr-segbtn.active { background: var(--accent); color: #fff; }
      .pr-seg-sm .pr-segbtn { padding: 6px 10px; font-size: 12px; }
      /* Row 2 (compact controls, Kaedon 2026-12-16): ONE chip row.
         Position chips and the Sort chip share the boxier
         var(--radius-pill) (8px) chip style; the row is the anchor
         for the Sort menu, which hangs off its right edge. */
      .pr-head-row2 { justify-content: flex-start; gap: 6px; flex-wrap: wrap; position: relative; }
      .pr-head-row2 .filter-positions { gap: 4px; flex-wrap: nowrap; }
      .pr-head-row2 .pos-pill { min-height: 36px; padding: 6px 13px; font-size: 13px; }
      .pr-head-row2 .pr-vdiv { margin: 0; }
      .pr-vdiv { width: 1px; height: 22px; background: var(--border); margin: 0 3px; flex: none; }
      .pr-sort-chip {
        flex: none;
        display: inline-flex;
        align-items: center;
        gap: 5px;
        min-height: 36px;
        padding: 6px 12px;
        border-radius: var(--radius-pill);
        border: 1px solid var(--border);
        background: var(--card-bg);
        color: var(--text-muted);
        font: inherit;
        font-size: 13px;
        font-weight: 600;
        white-space: nowrap;
        cursor: pointer;
      }
      .pr-sort-chip #prSortChipLabel { color: var(--accent); font-weight: 800; }
      .pr-sort-chip:hover { border-color: var(--accent); }
      .pr-sort-caret { font-size: 10px; line-height: 1; }
      .pr-sort-menu {
        position: absolute;
        right: 0;
        top: calc(100% + 6px);
        z-index: 1000;
        display: flex;
        flex-direction: column;
        gap: 2px;
        min-width: 168px;
        padding: 5px;
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 10px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.15);
      }
      .pr-sort-opt {
        border: 0;
        background: transparent;
        color: var(--text-muted);
        font: inherit;
        font-size: 13.5px;
        font-weight: 600;
        text-align: left;
        padding: 8px 10px;
        border-radius: 6px;
        cursor: pointer;
        white-space: nowrap;
      }
      .pr-sort-opt:hover { background: var(--accent-soft); }
      .pr-sort-opt.active { background: var(--accent-soft); color: var(--accent); font-weight: 800; }
      /* The utility group shares Row 2's line on desktop: league
         context and the Legend / Settings buttons grouped on the
         right, vertically centered with the chips, slimmer buttons
         than the old pinned-right group. At tablet / phone widths
         the group drops to its own full-width line under the chips
         (see the max-width: 768px block). */
      .pr-util-group { margin-left: auto; display: flex; align-items: center; gap: 10px; flex: none; }
      .pr-util-group .pr-settings-summary { min-width: 0; overflow: hidden; text-overflow: ellipsis; }
      .pr-util-actions { display: flex; gap: 8px; flex: none; align-items: center; }
      .pr-util-group .filter-settings-btn { padding: 5px 12px; font-size: 12.5px; min-height: 32px; }
      .pr-legend-tiers { display: flex; flex-direction: column; gap: 5px; font-size: 12.5px; font-weight: 600; color: var(--text); }
      .pr-legend-tiers i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 8px; }
      .pr-legend-note { font-size: 12.5px; line-height: 1.55; color: var(--text-muted); margin: 0; }

      /* Hover quick-look card (rankings.js prQl*): a fixed horizontal
         strip that opens below/above the hovered row on desktop pointers.
         Five zones share one height; footers pin to the column bottom so
         no column ends in dead space. Colors come from the page vars so
         the card follows light/dark like the board under it. */
      .ql-card {
        position: fixed; z-index: 240; display: none;
        width: min(980px, calc(100vw - 24px));
        grid-template-columns: 168px 146px minmax(120px, 1fr) 240px 178px;
        align-items: stretch;
        background: var(--card-bg); color: var(--text);
        border: 1px solid var(--border); border-radius: var(--radius-card, 14px);
        box-shadow: 0 18px 44px rgba(2, 6, 23, 0.28);
        padding: 16px 18px;
        font-variant-numeric: tabular-nums;
      }
      .ql-card.ql-open { display: grid; animation: qlIn 0.16s ease-out; }
      .ql-card.ql-solo { grid-template-columns: 168px 146px minmax(120px, 1fr); }
      @keyframes qlIn {
        from { opacity: 0; transform: translateY(4px) scale(0.99); }
        to { opacity: 1; transform: none; }
      }
      .ql-card::before {
        content: ""; position: absolute; top: -6px; left: var(--ql-caret-x, 120px);
        width: 11px; height: 11px; margin-left: -6px;
        background: var(--card-bg);
        border-left: 1px solid var(--border); border-top: 1px solid var(--border);
        transform: rotate(45deg);
      }
      .ql-card.ql-above::before {
        top: auto; bottom: -6px;
        border-left: none; border-top: none;
        border-right: 1px solid var(--border); border-bottom: 1px solid var(--border);
      }
      .pr-player-row.ql-on { box-shadow: inset 3px 0 0 var(--accent); }
      .ql-col {
        display: flex; flex-direction: column; min-width: 0;
        padding: 0 14px;
      }
      .ql-col:first-child { padding-left: 0; }
      .ql-col:last-child { padding-right: 0; }
      .ql-col + .ql-col { border-left: 1px solid var(--border); }
      .ql-zone-title {
        font-size: 10px; font-weight: 800; letter-spacing: 0.09em;
        text-transform: uppercase; color: var(--text-muted); margin-bottom: 10px;
      }
      .ql-empty { font-size: 12.5px; color: var(--text-muted); margin-top: auto; margin-bottom: auto; }
      .ql-skel {
        flex: 1; min-height: 74px; border-radius: var(--radius-sm, 8px);
        background: linear-gradient(100deg, var(--surface) 40%, var(--bg-alt) 50%, var(--surface) 60%);
        background-size: 200% 100%;
        animation: qlShimmer 1.2s linear infinite;
      }
      @keyframes qlShimmer { to { background-position: -200% 0; } }
      .ql-up { color: #22c55e; font-weight: 700; }
      .ql-down { color: #ef4444; font-weight: 700; }
      /* Identity zone */
      .ql-photo {
        position: relative; display: block; width: 100%; height: 96px;
        overflow: hidden; border-radius: var(--radius-sm, 8px);
        background: var(--surface); margin-bottom: 10px; flex: none;
      }
      .ql-hs {
        position: absolute; inset: 0; width: 100%; height: 100%;
        object-fit: cover; object-position: top center; display: block;
      }
      .ql-mono {
        position: absolute; inset: 0; display: none;
        align-items: center; justify-content: center;
        font-size: 30px; font-weight: 800; letter-spacing: 0.03em;
        background: var(--accent-soft); color: var(--accent);
      }
      .ql-mono.ql-mono-on { display: flex; position: static; height: 100%; }
      .ql-photo-pick {
        display: flex; align-items: center; justify-content: center;
        font-size: 30px; color: var(--text-muted);
      }
      .ql-name {
        font-size: 18px; font-weight: 800; line-height: 1.16;
        letter-spacing: -0.01em; color: var(--text);
      }
      .ql-name-lg { font-size: 16.5px; }
      .ql-name-xl { font-size: 15px; }
      .ql-nw { white-space: nowrap; }
      .ql-meta {
        display: flex; align-items: center; gap: 7px; flex-wrap: wrap;
        margin-top: 6px; margin-bottom: 10px;
        font-size: 12px; color: var(--text-muted); font-weight: 600;
      }
      /* Position hues are the site-wide .pos-badge palette (QB blue,
         RB green, WR amber, TE purple, K pink, DEF slate): solid chip,
         white text, like the matchup board's pos badges. The base
         accent chip stays for positions with no badge hue (PICK). */
      .ql-pospill {
        background: var(--accent-soft); color: var(--accent);
        font-size: 11px; font-weight: 800; padding: 2.5px 8px;
        border-radius: var(--radius-pill);
      }
      .ql-pospill.ql-pos-QB { background: #3b82f6; color: #fff; }
      .ql-pospill.ql-pos-RB { background: #22c55e; color: #fff; }
      .ql-pospill.ql-pos-WR { background: #f59e0b; color: #fff; }
      .ql-pospill.ql-pos-TE { background: #8b5cf6; color: #fff; }
      .ql-pospill.ql-pos-K { background: #c92c68; color: #fff; }
      .ql-pospill.ql-pos-DEF, .ql-pospill.ql-pos-IDP { background: #475569; color: #fff; }
      .ql-move {
        margin-top: auto; padding-top: 10px;
        border-top: 1px solid var(--border);
        display: flex; align-items: baseline; justify-content: space-between; gap: 8px;
        font-size: 12.5px;
      }
      /* Long flat text (the untracked-in-redraft note) stacks under the
         label instead of running on one nowrap line out of the column. */
      .ql-move.ql-move-stack {
        flex-direction: column; align-items: flex-start; gap: 3px;
      }
      .ql-move.ql-move-stack > span:last-child { white-space: normal; }
      .ql-move-label {
        font-size: 10px; font-weight: 800; letter-spacing: 0.08em;
        text-transform: uppercase; color: var(--text-muted); flex: none;
      }
      .ql-move > span:last-child { white-space: nowrap; }
      .ql-move-flat { color: var(--text-muted); font-weight: 600; }
      /* Value zone */
      .ql-values { display: flex; flex-direction: column; gap: 8px; flex: 1; }
      .ql-vbox {
        flex: 1; display: flex; flex-direction: column; justify-content: center; gap: 2px;
        background: var(--surface); border: 1px solid var(--border);
        border-radius: var(--radius-sm, 8px); padding: 8px 11px; min-width: 0;
      }
      .ql-vlab {
        font-size: 10px; font-weight: 800; letter-spacing: 0.08em;
        text-transform: uppercase; color: var(--text-muted);
      }
      .ql-vnum { font-size: 21px; font-weight: 800; line-height: 1.1; color: var(--text); }
      .ql-vsub { font-size: 11.5px; color: var(--text-muted); font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
      /* Trend zone */
      .ql-chart { flex: 1; min-height: 54px; position: relative; }
      .ql-chart svg { position: absolute; inset: 0; width: 100%; height: 100%; }
      .ql-trend-foot {
        display: flex; justify-content: space-between; align-items: baseline; gap: 8px;
        font-size: 11.5px; color: var(--text-muted); font-weight: 600; margin-top: 8px;
      }
      .ql-trend-flat { color: var(--text-muted); font-weight: 600; }
      /* Games zone */
      .ql-game { padding: 7px 0; border-top: 1px solid var(--border); }
      .ql-zone-title + .ql-game { border-top: none; padding-top: 0; }
      .ql-game-top {
        display: flex; justify-content: space-between; align-items: baseline; gap: 8px;
      }
      .ql-game-wk { font-size: 12px; font-weight: 800; color: var(--text); }
      .ql-game-pts { font-size: 14.5px; font-weight: 800; color: var(--text); }
      .ql-game-line { font-size: 12px; color: var(--text-muted); line-height: 1.45; margin-top: 2px; }
      .ql-col-games .ql-game { flex: 1; display: flex; flex-direction: column; justify-content: center; }
      /* Next matchup zone */
      .ql-next-panel {
        flex: 1; display: flex; flex-direction: column; min-width: 0;
        background: var(--surface); border: 1px solid var(--border);
        border-radius: var(--radius-sm, 8px); padding: 11px 12px;
      }
      .ql-next-head { display: flex; align-items: center; gap: 10px; }
      .ql-next-id { min-width: 0; }
      .ql-next-vs { font-size: 15.5px; font-weight: 800; color: var(--text); line-height: 1.15; }
      .ql-next-when { font-size: 11px; color: var(--text-muted); font-weight: 600; margin-top: 2px; white-space: normal; }
      .ql-next-bye { font-size: 11.5px; color: var(--text-muted); font-weight: 600; margin-top: 8px; }
      .ql-next-stat { display: flex; align-items: center; gap: 8px; margin-top: 12px; }
      .ql-next-num { font-size: 20px; font-weight: 800; color: var(--text); line-height: 1; }
      .ql-next-cap { font-size: 10.5px; color: var(--text-muted); font-weight: 600; line-height: 1.3; }
      .ql-next-rank { font-size: 12px; font-weight: 700; color: var(--text); margin-top: 9px; }
      .ql-next-pill {
        margin-top: auto; text-align: center; font-size: 12px; font-weight: 800;
        padding: 6px 8px; border-radius: var(--radius-pill);
      }
      @media (prefers-reduced-motion: reduce) {
        .ql-card.ql-open { animation: none; }
        .ql-skel { animation: none; }
      }

      @media (max-width: 600px) {
        .filter-positions {
          flex-wrap: nowrap;
          min-width: 0;
          align-items: center;
        }
        .filter-row-secondary { gap: 8px; }
      }

      .pr-tier-divider {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 3px 0 1px;
        pointer-events: none;
      }
      .pr-tier-divider-line {
        flex: 1;
        height: 1px;
        opacity: 0.5;
      }
      .pr-tier-divider-label {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.06em;
        opacity: 0.75;
        white-space: nowrap;
      }

      /* Mobile responsive */
      @media (max-width: 768px) {
        .filter-row-primary {
          flex-direction: row;
          flex-wrap: wrap;
          align-items: center;
        }
        .filter-search {
          max-width: 100%;
        }
        .filter-positions {
          justify-content: flex-start;
          gap: 6px;
        }
        .filter-label {
          white-space: nowrap;
        }
        /* Row 2 at tablet widths: the chip row wraps as one group;
           the utility group drops to its own full-width line below
           the chips, league context left and Legend / Settings right,
           the stacked arrangement the separate utility row gave. */
        .filter-row-secondary {
          flex-wrap: wrap;
          gap: 8px;
        }
        .pr-util-group {
          order: 5;
          flex: 1 1 100%;
          margin-left: 0;
          justify-content: space-between;
        }
        .filter-sort {
          min-width: 0;
          flex-direction: row;
          align-items: center;
          gap: 6px;
        }
        .filter-sort .filter-label {
          font-size: 10px;
        }
        .filter-sort select {
          width: auto;
          min-width: 0;
          max-width: 148px;
          min-height: 32px;
          height: 32px;
          font-size: 12px;
          padding-top: 0;
          padding-bottom: 0;
        }
        /* The ADP-source view (.pr-adp-mode) manages its own columns inline,
           so it is excluded from the fixed grid overrides. */

        /* ADP board (mobile): pin # + Player like schedule rankings; source
           columns scroll horizontally in #prTableScroll. left offsets match
           PR_ADP_RANK_W_MOBILE / PR_ADP_PLAYER_W_MOBILE in rankings.js. */
        #prTableScroll.pr-adp-scroll {
          -webkit-overflow-scrolling: touch;
        }
        #prTableScroll.pr-adp-scroll .pr-adp-mode.pr-player-row,
        #prTableScroll.pr-adp-scroll #prTableHeader.pr-adp-mode {
          padding-left: 0;
          padding-right: 0;
        }
        #prTableScroll.pr-adp-scroll .pr-adp-mode > .pr-adp-pin-rank,
        #prTableScroll.pr-adp-scroll #prTableHeader.pr-adp-mode > .pr-adp-pin-rank {
          position: sticky;
          left: 0;
          z-index: 2;
          box-sizing: border-box;
          padding-left: 8px;
          background: var(--card);
        }
        #prTableScroll.pr-adp-scroll .pr-adp-mode > .pr-adp-pin-player,
        #prTableScroll.pr-adp-scroll #prTableHeader.pr-adp-mode > .pr-adp-pin-player {
          position: sticky;
          left: 40px;
          z-index: 2;
          box-sizing: border-box;
          padding-right: 8px;
          min-width: 0;
          background: var(--card);
          border-right: 1px solid var(--border);
          box-shadow: 6px 0 7px -5px rgba(15, 23, 42, 0.18);
        }
        #prTableScroll.pr-adp-scroll #prTableHeader.pr-adp-mode > .pr-adp-pin-rank,
        #prTableScroll.pr-adp-scroll #prTableHeader.pr-adp-mode > .pr-adp-pin-player {
          background: var(--accent-soft);
          z-index: 3;
        }
        #prTableScroll.pr-adp-scroll #prTableHeader.pr-adp-mode > .pr-adp-pin-player {
          box-shadow: 6px 0 7px -5px rgba(15, 23, 42, 0.28);
        }
        #prTableScroll.pr-adp-scroll .pr-player-row.pr-adp-mode:hover > .pr-adp-pin {
          background: var(--accent-soft);
        }
        #prTableScroll.pr-adp-scroll .pr-adp-mode > .pr-adp-cell:last-child,
        #prTableScroll.pr-adp-scroll #prTableHeader.pr-adp-mode > .pr-adp-head:last-child {
          padding-right: 8px;
        }
        #prTableScroll.pr-adp-scroll .pr-adp-mode .pr-name {
          flex-wrap: nowrap;
          overflow: hidden;
          white-space: nowrap;
          text-overflow: ellipsis;
        }
      }
      @media (max-width: 640px) {
        /* Phone (approved rework): ONE grid for header + rows --
           rank | player | PPG | Value, tight 3px gaps. The Total Points
           header hides (its sort flips the Value column instead, the
           shipped #2716 semantics), and the rank delta sits inline to the
           RIGHT of the rank number. This page's inline sheet is the ONLY
           source of phone grid rules for this table (dashboard.css carries
           none). */
        .pr-grid-row:not(.pr-adp-mode) {
          grid-template-columns: 40px minmax(0, 1fr) 34px 60px !important;
          column-gap: 3px !important;
        }
        #prTableHeader:not(.pr-adp-mode) span:nth-child(4) { display: none !important; }
        /* Phone rows pad 0 10px, so the header pads to 10px too or its
           tracks sit 2px right of the rows'. */
        #prTableHeader:not(.pr-adp-mode) { padding: 7px 10px !important; }
        /* The Total Points cell hides too: on phones its sort flips the
           Value column (total on top, VAL sublabel), it is not a column. */
        .pr-total { display: none !important; }
        .pr-player-row { padding: 0 10px; min-height: 55px; }
        .pr-photo { width: 40px; }
        .pr-hs { width: 40px; }
        .pr-name { gap: 7px; }
        .pr-name-main { font-size: 13px; }
        .pr-sched { display: none; }
        .pr-sub { gap: 4px; font-size: 10.5px; }
        .pr-rank { font-size: 14px; }
        .pr-rank-delta { font-size: 10px; }
        .pr-ppg { font-size: 14px; }
        .pr-value { font-size: 15px; }
        /* Phone control stack (compact controls, Kaedon 2026-12-16):
           title, full-width mode segment with three equal segments,
           search, ONE nowrap chip row (five equal-flex position chips
           plus the Sort chip), the slim utility line, then the count
           line. The Settings / Legend buttons stay visible on phones
           (Kaedon, 2026-11-22: he could not find league settings at
           all when the whole pinned-right group was hidden). */
        .pr-head-row1 .page-head-title { font-size: 20px; }
        /* Phone stack stays the flex layout it was approved as; the
           fixed-track grid above is for the wider header only. The
           subtitle also goes back to wrapping here: at phone widths it
           cannot fit one line next to the scoring segment either way. */
        .pr-head-row1 { display: flex; flex-wrap: wrap; gap: 8px; }
        .pr-titleblock .page-head-sub { white-space: normal; overflow: visible; text-overflow: clip; }
        .pr-titleblock { flex: 1 1 100%; }
        .pr-head-row1 .pr-seg { order: 2; flex: 1 1 100%; }
        .pr-head-row1 .pr-segbtn { flex: 1; }
        .pr-head-row1 .filter-search {
          order: 3;
          flex: 1 1 100%;
          min-width: 0;
          margin-left: 0;
        }
        .filter-row-secondary { flex-wrap: wrap; gap: 8px; }
        /* The row wraps only so the utility group (flex-basis 100%
           in the 768px block) drops to its own line; the chip line
           itself stays one nowrap line because the positions group
           below has a zero basis and grows into whatever room the
           Sort chip leaves. */
        .pr-head-row2 { flex-wrap: wrap; gap: 6px; }
        .pr-vdiv { display: none; }
        .pr-sort-chip { min-height: 40px; padding: 6px 9px; font-size: 12.5px; }
        /* ROS plain list on phones: the Exp. Games cell is hidden at
           this width (its number already rides the row's meta line),
           so the ROS grid collapses to rank | player. The photo + name
           group anchors LEFT at the start of the player track (mock
           approved by Kaedon, 2026-11-22): a centered group floated
           mid-row and read as a mistake once the Value column was
           gone, so the row is a fixed left-anchored grid instead —
           rank, photo, name + role, meta line under. */
        #prTableScroll.pr-ros-plain .pr-grid-row:not(.pr-adp-mode) {
          grid-template-columns: 40px minmax(0, 1fr) !important;
        }
        #prTableScroll.pr-ros-plain #prTotalHeader { display: none !important; }
        #prTableScroll.pr-ros-plain .pr-name { justify-content: flex-start; }
        .filter-positions { flex: 1 1 0; flex-wrap: nowrap; overflow: visible; min-width: 0; }
        .filter-positions .pos-pill { flex: 1 1 0; min-width: 0; min-height: 40px; padding-left: 2px; padding-right: 2px; }
        /* ADP-source view on phones: compact header labels so "Sleeper" /
           "BR Fantasy" / "Consensus" read clearly in the scrollable pane. */
        #prTableHeader.pr-adp-mode .pr-adp-head {
          font-size: 11px;
          letter-spacing: 0;
          padding: 0 1px;
        }
        #prTableHeader.pr-adp-mode .pr-adp-sort-caret { font-size: 11px; }
        .pr-adp-mode .pr-adp-cell { font-size: 13px; }
      }

      /* Sticky column header -- keep the # / Player / Value labels visible while
         scrolling a long list (mock #3, annotation "Sticky header"). .card.central
         sets overflow:hidden, which would trap position:sticky, so this page opts
         its own card back into overflow:visible (nothing here needs the clip).
         --pr-sticky-top is measured from the sticky top-nav in rankings.js so the
         header docks right under it across desktop, mobile and PWA safe-areas. */
      .card.central { overflow: visible; }
      #prTableHeader {
        position: sticky;
        top: var(--pr-sticky-top, 56px);
        z-index: 20;
        box-shadow: 0 8px 12px -10px rgba(0, 0, 0, 0.28);
      }
      /* Hit-area floor (44px rule, 2026-11-14): coarse pointers only.
         Segmented control, sort toggle and the CSV export button were
         26-28px tall. */
      @media (pointer: coarse) {
        .pr-segbtn { min-height: 44px; }
        .pr-sort-chip { min-height: 44px; }
        .pr-head-row2 .pos-pill { min-height: 44px; }
        #prCountRow button { min-height: 44px; }
      }
      /* By Category view (monthly value-category snapshot): one shared
         card template, sticky category titles, 3 cards per row on
         desktop, 2 on tablet, 1 on phones. In category mode the Sort
         chip has no meaning; search and position chips keep working. */
      .pr-view-row { justify-content: flex-start; gap: 10px; padding-top: 2px; }
      .pr-cat-snapshot { font-size: 11.5px; font-weight: 500; color: var(--text-muted); align-self: flex-end; padding-bottom: 4px; }
      .pr-cat-mode #prSortChip,
      .pr-cat-mode #prSortMenu,
      .pr-cat-mode .pr-vdiv { display: none !important; }
      .pr-cat-section { margin-bottom: 26px; }
      .pr-cat-head {
        position: sticky;
        top: var(--pr-sticky-top, 60px);
        z-index: 4;
        display: flex;
        align-items: baseline;
        gap: 8px;
        padding: 10px 2px 8px;
        border-bottom: 2px solid var(--accent);
        margin-bottom: 10px;
      }
      /* The card-bg sticky backdrop applies ONLY to unfilled heads.
         On a filled head this page's later, equal-specificity
         background beat dashboard.css's .cat-fill-* background, so
         the bar painted card-bg white while the filled-head rule
         below painted the title/count white: a blank white bar
         (Kaedon's screenshot, 2026-12-17). */
      .pr-cat-head:not([class*="cat-fill-"]) { background: var(--card-bg); }
      .pr-cat-title { font-size: 17px; font-weight: 800; color: var(--text); letter-spacing: -0.01em; }
      .pr-cat-count { font-size: 12.5px; font-weight: 700; color: var(--text-muted); }
      /* Category colors (Kaedon, 2026-12-17): the shared .cat-fill-*
         palette in dashboard.css paints the section header solid in
         its category color; the title and count ride white on it.
         The filled head is a rounded bar (Kaedon design call): the
         site radius token and restored horizontal padding, never a
         flush boxy block. The filled bar carries no bottom border:
         the base head's accent underline was the only thing visible
         under the blank bar. Sticky behavior unchanged, cards
         unchanged. One palette for every surface, no per-section
         inline styles. */
      .pr-cat-head[class*="cat-fill-"] { border-radius: var(--radius); padding: 10px 12px 8px; border-bottom: none; }
      .pr-cat-head[class*="cat-fill-"] .pr-cat-title,
      .pr-cat-head[class*="cat-fill-"] .pr-cat-count { color: #fff; }
      .pr-cat-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 10px;
      }
      @media (max-width: 1024px) {
        .pr-cat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      }
      @media (max-width: 640px) {
        .pr-cat-grid { grid-template-columns: minmax(0, 1fr); }
      }
      .pr-cat-card {
        display: flex;
        align-items: stretch;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-card, 14px);
        overflow: hidden;
        min-width: 0;
      }
      .pr-cat-card.player-clickable { cursor: pointer; }
      .pr-cat-card.player-clickable:hover { border-color: var(--accent); }
      .pr-cat-photo {
        flex: none;
        width: 76px;
        align-self: stretch;
        display: flex;
        align-items: flex-end;
        background: var(--bg-alt, #f4f6f8);
      }
      .pr-cat-hs {
        width: 76px;
        height: 100%;
        display: block;
        object-fit: cover;
        object-position: top;
      }
      /* Pick tile: a large navy ticket centered in the panel, so the
         card reads as a draft-pick tile at a glance. The first cut
         used a 26px glyph in the muted text tone on the light panel,
         which read as an empty box on the live page (Kaedon,
         2026-12-16). */
      .pr-cat-pickicon {
        width: 76px;
        align-self: stretch;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 36px;
        color: var(--accent);
      }
      .pr-cat-main {
        flex: 1;
        min-width: 0;
        padding: 9px 10px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        gap: 3px;
      }
      .pr-cat-name {
        font-size: 14.5px;
        font-weight: 700;
        color: var(--text);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }
      .pr-cat-meta {
        display: flex;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
        font-size: 11.5px;
        font-weight: 600;
        color: var(--text-muted);
      }
      .pr-cat-pospick {
        background: var(--accent);
        color: #fff;
        font-size: 11px;
        font-weight: 800;
        padding: 2.5px 8px;
        border-radius: var(--radius-pill);
      }
      .pr-cat-value {
        flex: none;
        align-self: center;
        padding: 0 12px 0 4px;
        text-align: right;
      }
      .pr-cat-value-num {
        font-size: 19px;
        font-weight: 800;
        color: var(--accent);
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
      }
      .pr-cat-value-lab {
        font-size: 9.5px;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--text-muted);
      }

    </style>

    <!-- Player Rankings JS lives in static/rankings.js (injected below, deferred) -->
    """
    return body_html
