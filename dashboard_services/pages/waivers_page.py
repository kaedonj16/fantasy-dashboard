"""
Waiver Wire / Start-Sit Advisor page builder.

Renders the HTML shell for /<platform>/<season>/<league_id>/waivers.
Actual data is loaded client-side via /api/waiver-candidates and
/api/start-sit-options.
"""


def build_waivers_body(platform: str, season: int, league_id: str, ctx: dict) -> str:
    """Return the full HTML body for the Waivers page."""

    style = """
<style>
.wv-page { padding: 16px; max-width: 1100px; margin: 0 auto; }
.wv-filters { margin-bottom: 16px; }
.wv-filter-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.wv-pos-pills { display: flex; gap: 6px; flex-wrap: wrap; }

/* Mobile tab bar */
.wv-tab-bar {
  display: none; border-radius: 10px; overflow: hidden;
  border: 1px solid var(--border); margin-bottom: 16px; background: var(--card);
}
.wv-tab-btn {
  flex: 1; padding: 10px 0; min-height: 44px; font-size: 13px; font-weight: 700;
  border: none; background: none; color: var(--text-muted); cursor: pointer;
  transition: background .15s, color .15s;
}
.wv-tab-btn.active { background: var(--accent); color: #fff; }
.wv-tab-btn:first-child { border-right: 1px solid var(--border); }

@media(max-width: 768px) {
  .wv-tab-bar { display: flex; }
  .wv-layout { grid-template-columns: 1fr !important; }
  .wv-section { display: none; }
  .wv-section.wv-tab-active { display: block; }
  /* Position pills stay on ONE row on phones: nowrap + equal flex shares
     stop D/ST wrapping onto its own row when K and D/ST are both shown. */
  .wv-filter-row .wv-pos-pills { flex-wrap: nowrap; width: 100%; }
  .wv-pos-pills .wv-pos-btn { flex: 1 1 0; min-width: 0; padding-left: 4px; padding-right: 4px; }
  .wv-pos-pills .wv-pos-btn[hidden] { display: none; }
}
/* Lineup Lab (Start/Sit tab) */
.wv-ss-mode { display: inline-flex; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; margin: 0 0 12px; background: var(--card); }
.wv-ss-mode button { border: none; background: none; color: var(--text-muted); font-size: 13px; font-weight: 700; padding: 8px 18px; cursor: pointer; }
.wv-ss-mode button.on { background: var(--accent); color: #fff; }
.wv-guest-bar { margin: 0 0 12px; background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 12px; }
.wv-guest-search { position: relative; }
.wv-guest-ic { position: absolute; left: 13px; top: 18px; transform: translateY(-50%); color: var(--text-subtle); font-size: 14px; pointer-events: none; }
/* Selector must outrank dashboard.css's global input[type="text"] rule
   (0,1,1 beats a lone class), or its 10px padding wins and the search
   icon sits on top of the placeholder text. */
.wv-guest-search input.wv-guest-input { width: 100%; box-sizing: border-box; height: 36px; padding: 8px 12px 8px 38px; border: 1px solid var(--border); border-radius: var(--radius); background: var(--card); color: var(--text); font-size: 14px; }
.wv-guest-help { font-size: 12px; color: var(--text-muted); margin-top: 8px; }
.wv-guest-results { position: absolute; left: 0; right: 0; top: calc(100% + 4px); z-index: 40; background: var(--card); border: 1px solid var(--border); border-radius: 10px; box-shadow: 0 10px 28px rgba(0,0,0,.18); overflow: hidden; }
.wv-guest-result { display: flex; align-items: center; gap: 10px; width: 100%; padding: 8px 12px; border: none; background: none; color: var(--text); font-size: 13px; text-align: left; cursor: pointer; }
.wv-guest-result:hover { background: var(--input-bg, rgba(127,127,127,.08)); }
.wv-guest-av { flex: 0 0 auto; width: 30px; height: 30px; border-radius: 50%; background: var(--accent-soft); color: var(--accent); font-size: 11px; font-weight: 800; display: inline-flex; align-items: center; justify-content: center; }
.wv-guest-rmeta { display: block; font-size: 11px; color: var(--text-muted); margin-top: 1px; }
.wv-guest-rval { margin-left: auto; text-align: right; flex: 0 0 auto; }
.wv-guest-rank { display: block; font-size: 13px; font-weight: 800; color: var(--text); }
.wv-guest-rvalue { display: block; font-size: 11px; color: var(--text-muted); margin-top: 1px; }
.wv-guest-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.wv-guest-chips:empty { margin-top: 0; }
.wv-guest-chip { display: inline-flex; align-items: center; gap: 6px; padding: 4px 6px 4px 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--card); font-size: 13px; font-weight: 600; color: var(--text); }
.wv-guest-chip .wv-guest-owner { font-weight: 500; color: var(--text-muted); }
.wv-guest-chip .wv-guest-verdict { font-weight: 800; color: var(--win); }
.wv-guest-chip .wv-guest-verdict.bench { color: var(--text-muted); }
.wv-guest-chip button { border: none; background: none; color: var(--text-muted); font-size: 15px; line-height: 1; padding: 2px 4px; cursor: pointer; }
.wv-cx-guest { display: inline-block; margin-left: 6px; padding: 1px 6px; border-radius: 6px; background: var(--accent); color: #fff; font-size: 11px; font-weight: 800; letter-spacing: .04em; vertical-align: 2px; }
.wv-ss-guest-note { font-size: 13px; color: var(--text-muted); margin-top: 3px; }
.wv-lab-guest-chip { display: inline-block; margin-left: 6px; padding: 1px 6px; border-radius: 6px; background: var(--accent); color: #fff; font-size: 11px; font-weight: 800; letter-spacing: .04em; vertical-align: 2px; }
.wv-lab-guests { margin: 0 0 12px; padding: 10px 12px; border: 1px solid var(--border); border-radius: 12px; background: var(--card); }
.wv-lab-guests-title { font-size: 13px; font-weight: 800; letter-spacing: .05em; text-transform: uppercase; color: var(--text-muted); margin-bottom: 6px; }
.wv-lab-guest-row { display: flex; align-items: baseline; gap: 8px; font-size: 13px; padding: 3px 0; }
.wv-lab-guest-row .wv-lab-guest-note { margin-left: auto; font-size: 13px; color: var(--text-muted); text-align: right; }
.wv-lab-hero { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; margin-bottom: 12px; }
.wv-lab-hero .lbl { font-size: 11px; font-weight: 800; letter-spacing: .06em; color: var(--text-muted); text-transform: uppercase; margin-bottom: 10px; }
.wv-lab-winbar { display: flex; height: 34px; border-radius: 8px; overflow: hidden; font-weight: 800; font-size: 15px; }
.wv-lab-winbar .you { background: var(--accent); color: #fff; display: flex; align-items: center; justify-content: center; transition: width .3s; }
.wv-lab-winbar .opp { background: #e5e7eb; color: #374151; display: flex; align-items: center; justify-content: center; transition: width .3s; }
.wv-lab-dist { margin-top: 12px; }
.wv-lab-trow { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }
.wv-lab-trow .who { width: 34px; font-size: 13px; font-weight: 700; color: var(--text-muted); }
.wv-lab-trow .track { position: relative; flex: 1; height: 10px; background: #eef0f3; border-radius: 5px; }
.wv-lab-trow .fill { position: absolute; top: 0; bottom: 0; border-radius: 5px; background: var(--accent); opacity: .55; }
.wv-lab-trow .fill.o { background: #9ca3af; }
.wv-lab-trow .tick { position: absolute; top: -2px; bottom: -2px; width: 2px; background: #111827; }
.wv-lab-trow .nums { font-size: 13px; color: var(--text-muted); white-space: nowrap; }
.wv-lab-trow .nums b { color: var(--text); }
.wv-lab-scale { display: flex; justify-content: space-between; font-size: 11px; color: var(--text-muted); margin: 2px 0 0 42px; }
.wv-lab-modes { display: flex; gap: 8px; margin-top: 12px; }
.wv-lab-btn { flex: 1; border: 1px solid var(--border); background: var(--card); color: var(--text); border-radius: 10px; padding: 10px 0; font-size: 13px; font-weight: 700; cursor: pointer; }
.wv-lab-btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
.wv-lab-btn.on { outline: 2px solid var(--accent); outline-offset: -2px; }
.wv-lab-btn:disabled { opacity: .5; cursor: default; }
.wv-lab-slot { border-bottom: 1px solid var(--border); }
.wv-lab-row { display: flex; align-items: center; gap: 10px; width: 100%; border: none; background: none; padding: 12px 4px; cursor: pointer; text-align: left; color: var(--text); }
.wv-lab-pos { display: inline-flex; align-items: center; justify-content: center; min-width: 44px; padding: 3px 8px; border-radius: 20px; font-size: 11px; font-weight: 800; }
/* Pos chip hues match the site-wide .pos-badge palette (matchups page):
   QB brand blue, RB green, WR amber, TE purple, FLEX teal, K pink, DEF slate. */
.wv-lab-pos.qb { background: #3b82f6; color: #fff; }
.wv-lab-pos.rb { background: #22c55e; color: #fff; }
.wv-lab-pos.wr { background: #f59e0b; color: #fff; }
.wv-lab-pos.te { background: #8b5cf6; color: #fff; }
.wv-lab-pos.flex { background: #14b8a6; color: #fff; }
.wv-lab-pos.k { background: #c92c68; color: #fff; }
.wv-lab-pos.def { background: #475569; color: #fff; }
.wv-lab-main { flex: 1; min-width: 0; }
.wv-lab-name { font-size: 15px; font-weight: 700; }
.wv-lab-line1 { display: block; }
.wv-lab-line2 { display: flex; align-items: center; gap: 6px; margin-top: 4px; min-width: 0; }
.wv-lab-meta { display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--text-muted); flex-wrap: nowrap; flex: 0 1 auto; min-width: 0; overflow: hidden; }
.wv-lab-meta > span { white-space: nowrap; }
.wv-lab-rangeline { display: flex; align-items: center; gap: 8px; margin-top: 5px; }
.wv-lab-line2 .wv-lab-rangeline { flex: 1 1 auto; min-width: 36px; margin-top: 0; }
.wv-lab-rangeline .wv-lab-range { flex: 1; min-width: 0; }
.wv-lab-range { display: block; position: relative; height: 8px; background: #eef0f3; border-radius: 4px; }
.wv-lab-range .fill { position: absolute; top: 0; bottom: 0; background: var(--accent); opacity: .5; border-radius: 4px; }
.wv-lab-range .dot { position: absolute; top: -2px; width: 3px; height: 12px; background: #111827; border-radius: 2px; }
.wv-lab-end { font-size: 11px; color: var(--text-muted); white-space: nowrap; }
.wv-lab-end em { font-style: normal; font-weight: 800; font-size: 11px; letter-spacing: .05em; margin-right: 3px; }
.wv-lab-end .v { color: var(--text); font-weight: 700; }
.wv-lab-tag { font-size: 11px; font-weight: 700; padding: 1px 7px; border-radius: 20px; background: transparent; border: 1px solid currentColor; color: #4f46e5; }
.wv-lab-tag.td { color: #b45309; }
.wv-lab-tag.q { color: #b91c1c; }
.wv-lab-tag.boost, .wv-lab-tag.qb { color: #047857; }
.wv-lab-proj { flex: 0 0 auto; text-align: right; line-height: 1; }
.wv-lab-proj .n { display: block; font-size: 22px; font-weight: 800; font-variant-numeric: tabular-nums; letter-spacing: -.02em; }
.wv-lab-proj .l { display: block; font-size: 11px; font-weight: 800; letter-spacing: .07em; text-transform: uppercase; color: var(--text-subtle); margin-top: 3px; }
.wv-lab-chev { color: var(--text-muted); font-size: 18px; }
.wv-lab-sheet { display: none; padding: 0 4px 12px 54px; }
.wv-lab-slot.open .wv-lab-sheet { display: block; }
.wv-lab-slot.open .wv-lab-chev { transform: rotate(90deg); display: inline-block; }
.wv-lab-cap { font-size: 11px; color: var(--text-muted); font-weight: 700; margin-bottom: 6px; }
.wv-lab-opt { display: block; width: 100%; text-align: left; border: 1px solid var(--border); background: var(--card); border-radius: 10px; padding: 10px 12px; margin-bottom: 6px; cursor: pointer; color: var(--text); }
.wv-lab-opt.best { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
.wv-lab-opt .l1 { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 13px; }
.wv-lab-opt .dl { margin-left: auto; font-weight: 800; }
.wv-lab-opt .dl.up { color: #059669; }
.wv-lab-opt .dl.dn { color: #dc2626; }
.wv-lab-opt .l2 { display: block; margin-top: 6px; font-size: 13px; color: var(--text-muted); }
.wv-lab-fine { font-size: 13px; color: var(--text-muted); margin-top: 10px; }
/* Placeholder-only style (loading text, error/retry states). Never put this
   class on #wvLabBody itself: the rendered Lab replaces that container's
   innerHTML, so the 24px padding would survive into the loaded hero and
   lineup rows and stack on the page gutters. */
.wv-lab-skel { padding: 24px; text-align: center; color: var(--text-muted); font-size: 13px; }
/* Lab loading state: a structured skeleton mirroring the loaded layout (hero +
   lineup rows) with a shimmer sweep, so the section animates while it loads and
   the page does not jump when results arrive. */
.wv-lab-loadmsg { text-align: center; color: var(--text-muted); font-size: 13px; margin: 2px 0 14px; }
.wv-lab-dots span { display: inline-block; animation: wv-lab-blink 1.2s infinite; }
.wv-lab-dots span:nth-child(2) { animation-delay: .2s; }
.wv-lab-dots span:nth-child(3) { animation-delay: .4s; }
@keyframes wv-lab-blink { 0%, 60%, 100% { opacity: .25; } 30% { opacity: 1; } }
.wv-lab-sk-hero { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; margin-bottom: 12px; }
.wv-lab-sk-winbar { display: flex; height: 34px; border-radius: 8px; overflow: hidden; gap: 2px; }
.wv-lab-sk-winbar .skeleton { flex: 1; border-radius: 0; }
.wv-lab-sk-trow { display: flex; align-items: center; gap: 8px; margin-top: 10px; }
.wv-lab-sk-modes { display: flex; gap: 8px; margin-top: 12px; }
.wv-lab-sk-modes .skeleton { flex: 1; height: 38px; border-radius: 10px; }
.wv-lab-sk-slot { display: flex; align-items: center; gap: 10px; padding: 12px 4px; border-bottom: 1px solid var(--border); }
.wv-lab-sk-main { flex: 1; min-width: 0; }
@media (prefers-reduced-motion: reduce) {
  .wv-lab-dots span { animation: none; }
  .wv-lab-loading .skeleton::after { animation: none; }
  .wv-lab-slot.wv-lab-changed > .wv-lab-row { animation: none; }
}
/* Change flash: rows touched by Optimize or a manual swap fade from an
   accent tint back to transparent. */
@keyframes wv-lab-changed-flash {
  0% { background: var(--accent-soft); }
  100% { background: transparent; }
}
.wv-lab-slot.wv-lab-changed > .wv-lab-row { animation: wv-lab-changed-flash 1.6s ease-out; }
/* Summary line listing the swaps (or a one-off note) from the last action. */
.wv-lab-changes {
  font-size: 13px; color: var(--text-muted); background: var(--accent-soft);
  border-radius: 8px; padding: 8px 10px; margin: 0 0 8px;
}
/* Best moves card: the top single swaps that raise win probability. */
.wv-lab-moves { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; margin-bottom: 12px; }
.wv-lab-move { display: flex; align-items: center; gap: 8px; width: 100%; text-align: left; background: none; border: 1px solid var(--border); border-radius: 10px; padding: 9px 11px; margin-top: 6px; cursor: pointer; color: var(--text); font-size: 13px; }
.wv-lab-move .mv-names { font-weight: 700; }
.wv-lab-move .mv-win { margin-left: auto; color: var(--text-muted); font-weight: 700; white-space: nowrap; }
.wv-lab-move .dl.up { color: #059669; font-weight: 800; }
.wv-lab-moves-none { font-size: 13px; color: var(--text-muted); }
/* Why panel: sits under the tapped starter row, opened by tapping the range
   line. Only ever shows fields the payload actually carries. */
.wv-lab-why { display: none; padding: 10px 12px 12px; border-top: 1px dashed var(--border); }
.wv-lab-slot.why-open .wv-lab-why { display: block; }
.wv-lab-why .wl { font-size: 13px; margin-top: 4px; }
.wv-lab-why .wl b { color: var(--text-muted); font-weight: 700; text-transform: uppercase; font-size: 11px; letter-spacing: .05em; margin-right: 6px; }
.wv-lab-rangeline.tap { cursor: pointer; }
/* Live mode: final scores lock into the sim; in-progress players get a chip. */
.wv-lab-locked { font-size: 13px; font-weight: 800; color: #059669; }
.wv-lab-live-badge { background: var(--dot-live); color: #fff; border-radius: 6px; padding: 1px 6px; font-size: 11px; font-weight: 800; letter-spacing: .05em; margin-right: 6px; }
.wv-lab-live-chip { background: var(--dot-live); color: #fff; border-radius: 6px; padding: 1px 6px; font-size: 11px; font-weight: 800; letter-spacing: .05em; margin-left: 6px; vertical-align: 2px; }
.wv-lab-live-chip.final { background: #059669; }
/* Mobile: the Lab goes full width with tight gutters. Page padding drops to
   12px and the bench sheet loses its 54px desktop indent. */
@media (max-width: 768px) {
  .wv-page { padding: 12px; }
  .wv-lab-sheet { padding: 0 0 12px 12px; }
  .wv-lab-row { padding: 12px 0; }
}
/* Phones: usage, matchup, tags and the range cannot share one line without
   crushing the bar into a sliver. The meta takes its own full-width line and
   the MIN, bar, MAX line goes full width under it, so the bar stays a real
   gauge. Nothing is hidden or clipped. */
@media (max-width: 560px) {
  .wv-lab-line2 { flex-wrap: wrap; row-gap: 5px; }
  .wv-lab-line2 .wv-lab-meta { flex: 1 1 100%; flex-wrap: wrap; row-gap: 3px; overflow: visible; }
  .wv-lab-line2 .wv-lab-rangeline { flex: 1 1 100%; min-width: 0; }
}

.wv-layout { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
/* Grid items default to min-width:auto, so a wide flex child (the horizontally
   scrolling trending strip) would force its column -- and the whole 2-column
   layout -- to expand past the viewport instead of scrolling. min-width:0 lets
   the column stay at its 1fr track and the strip scroll inside it. */
.wv-section { min-width: 0; }
@media(min-width: 769px) { .wv-section { display: block !important; } }
.wv-section-title { font-size: 15px; font-weight: 700; margin-bottom: 12px; color: var(--text-muted); text-transform: uppercase; letter-spacing: .05em; }
.wv-loading { display: flex; justify-content: center; padding: 40px; }
/* Content-shaped loading placeholder -- mirrors the real rows so the layout
   doesn't jump when data arrives (replaces a bare centered spinner). */
.wv-skel { display: flex; flex-direction: column; gap: 8px; }
.wv-skel-row {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 12px; border-radius: 8px; background: var(--card); border: 1px solid var(--border);
}
.wv-skel-left { display: flex; flex-direction: column; gap: 7px; flex: 1; min-width: 0; }
.wv-skel-row .skeleton-line { margin: 0; }

/* Waiver wire rows -- one bordered container per list, rows separated by
   hairlines instead of each row owning a full border (no stack-of-boxes). */
.wv-list-card { background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; margin-bottom: 8px; }
.wv-player-row {
  display: flex; align-items: center; justify-content: space-between;
  padding: 13px 15px; background: transparent;
  border: 0; margin: 0; cursor: pointer; transition: background .12s;
}
.wv-player-row + .wv-player-row { border-top: 1px solid var(--border); }
.wv-player-row:hover { background: var(--row); }
.wv-player-name { font-weight: 600; font-size: 15px; color: var(--text); }
.wv-player-sub { font-size: 11px; color: var(--text-muted); margin-top: 2px; }
/* Right cluster -- still used by the big-game strip (single metric + live tag). */
.wv-right { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; justify-content: flex-end; }
.wv-advice-metric { display: flex; flex-direction: column; align-items: center; gap: 3px; min-width: 0; }
.wv-advice-label {
  font-size: 11px; line-height: 1; font-weight: 800; letter-spacing: .05em;
  text-transform: uppercase; color: var(--text-subtle); white-space: nowrap;
}
.wv-value { font-size: 13px; font-weight: 700; color: var(--text); font-variant-numeric: tabular-nums; }

/* Best-moves grid: Player | Recommendation | Proj | Value. */
.wv-bm-head, .wv-bm-row { display: grid; grid-template-columns: minmax(180px,.8fr) minmax(220px,1.2fr) auto; gap: 16px; }
.wv-bm-head { padding: 9px 16px; border-bottom: 1px solid var(--border); background: var(--row); }
.wv-bm-head span { font-size: 11px; font-weight: 800; letter-spacing: .07em; text-transform: uppercase; color: var(--text-subtle); }
.wv-bm-row { align-items: start; padding: 13px 16px; cursor: pointer; transition: background .12s; }
.wv-bm-row + .wv-bm-row { border-top: 1px solid var(--border); }
.wv-bm-row:hover { background: var(--row); }
.wv-bm-action { display: flex; flex-direction: column; gap: 6px; align-items: flex-start; min-width: 0; }
.wv-bm-chips { display: flex; flex-wrap: wrap; gap: 5px; min-width: 0; }
.wv-bm-claim { font-size: 11px; font-weight: 700; color: var(--text-subtle); line-height: 1.3; max-width: 100%; overflow-wrap: anywhere; }
.wv-bm-claim.hi { color: var(--warning); }
.wv-bm-main { min-width: 0; }
.wv-bm-name { font-weight: 700; font-size: 15px; color: var(--text); line-height: 1.2; overflow-wrap: anywhere; }
.wv-bm-sub { font-size: 11px; color: var(--text-muted); margin-top: 2px; }
/* Proj / Value grouped into one right-hand cell so the columns line up and can
   collapse together on small screens. */
.wv-bm-nums, .wv-bm-h-nums { display: flex; gap: 18px; }
.wv-bm-num, .wv-bm-h-nums span { min-width: 46px; text-align: right; }
.wv-bm-num { line-height: 1.05; }
.wv-bm-num b { font-weight: 800; font-size: 15px; color: var(--text); font-variant-numeric: tabular-nums; letter-spacing: -.01em; }
.wv-bm-num.empty b { color: var(--text-subtle); font-weight: 700; }
.wv-bm-num i { display: block; font-style: normal; font-size: 11px; font-weight: 800; letter-spacing: .05em; text-transform: uppercase; color: var(--text-subtle); margin-top: 3px; }
.wv-ctx-links { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; min-width: 0; }
.wv-bm-links { grid-column: 1; margin-top: -8px; }
.wv-ctx-link { font-size: 11px; font-weight: 600; color: var(--accent); text-decoration: none; padding: 3px 8px; border-radius: 6px; border: 1px solid var(--border); background: var(--surface); }
.wv-ctx-link:hover { background: var(--accent-soft); }
.wv-section-heading { display: flex; align-items: center; justify-content: space-between; gap: 8px 12px; flex-wrap: wrap; }
.wv-faab-toggle { display: inline-flex; align-items: center; gap: 6px; font-size: 11px; color: var(--text-muted); cursor: pointer; }
/* The inline-flex above beats the UA stylesheet's [hidden] -> display:none, so
   without this the FAAB checkbox stays visible in non-FAAB leagues even when
   JS correctly sets hidden. Tapping it then re-renders nothing (no FAAB data). */
.wv-faab-toggle[hidden] { display: none; }
.wv-faab-toggle input { accent-color: var(--accent); width: 14px; height: 14px; margin: 0; }
@media (max-width: 700px) {
  /* Big-game strip: drop its single metric onto a full-width row under the name. */
  .wv-player-row { flex-direction: column; align-items: stretch; gap: 10px; }
  .wv-right {
    width: 100%; gap: 10px 14px; flex-wrap: wrap;
    justify-content: flex-start; padding-top: 10px; border-top: 1px solid var(--border);
  }
}
@media (max-width: 720px) {
  /* Compact card: identity first, fixed metric cluster upper-right, then
     recommendation, claim guidance, and contextual actions. */
  .wv-bm-head { display: none; }
  .wv-list-card { overflow: clip; }
  .wv-bm-row { grid-template-columns: minmax(0,1fr) max-content; gap: 9px 12px; padding: 13px 12px; }
  .wv-bm-main { grid-column: 1; grid-row: 1; }
  .wv-bm-nums { grid-column: 2; grid-row: 1; align-self: start; }
  .wv-bm-action { grid-column: 1 / -1; grid-row: 2; gap: 7px; }
  .wv-bm-links { grid-column: 1 / -1; grid-row: 3; margin-top: 0; }
  .wv-bm-chips { width: 100%; }
  .wv-bm-nums { gap: 14px; }
  .wv-bm-num, .wv-bm-h-nums span { min-width: 40px; }
  .wv-ctx-links { margin-top: 2px; }
  .wv-horizon { max-width: 100%; flex-wrap: wrap; }
}
/* Waiver signal chips use the site's canonical `.chip .chip--sm` + a .signal-*
   colour alias (all defined once in dashboard.css). Nothing chip-related is
   overridden here. */
.wv-usage-chip {
  display: inline-block; font-size: 11px; font-weight: 700; color: var(--win);
  margin-left: 6px; white-space: nowrap;
}
/* Add/drop pairing: the suggested cut to make room for this target. Muted so it
   reads as a secondary hint under the player, with a small position tag. */
.wv-drop-hint {
  font-size: 11px; color: var(--text-muted); margin-top: 3px;
  display: flex; align-items: center; gap: 5px;
}
.wv-drop-lbl {
  font-size: 11px; font-weight: 800; letter-spacing: .04em; text-transform: uppercase;
  color: var(--loss); background: color-mix(in srgb, var(--loss) 13%, transparent);
  padding: 1px 5px; border-radius: 4px;
}
.wv-drop-pos { font-weight: 700; color: var(--text); }

/* Recommendation-horizon segmented control (#2): this week / next 4 wks / stash. */
.wv-horizon { display: inline-flex; flex-wrap: wrap; gap: 4px; margin: 0 0 12px; }
.wv-horizon-btn {
  font-size: 11px; font-weight: 600; padding: 5px 10px; border-radius: var(--radius-pill);
  border: 1px solid var(--border); background: transparent; color: var(--text-muted);
  cursor: pointer; white-space: nowrap;
}
.wv-horizon-btn.active {
  background: color-mix(in srgb, var(--accent) 15%, transparent);
  border-color: var(--accent); color: var(--text);
}
/* Unexpected-performances list shares the waiver-row look. */
.wv-biggames { margin-bottom: 8px; }
/* Muted chip fallback for watchlist / provisional tags. */
.chip--muted {
  background: color-mix(in srgb, var(--text-muted) 14%, transparent);
  color: var(--text-muted);
}

/* Trending-across-leagues strip: a horizontal, scrollable row of the most-added
   players Sleeper-wide that this league can still claim. */
.wv-trending-title { display: flex; align-items: center; gap: 6px; }
.wv-trending-title i { color: #f97316; }
.wv-trending-strip {
  display: flex; gap: 8px; overflow-x: auto; padding-bottom: 8px; margin-bottom: 18px;
  -webkit-overflow-scrolling: touch; scrollbar-width: thin;
  /* Signed-in GUI audit fix 8a: the right edge fades out, so the 4th
     chip peeking into view reads as a deliberate scroll affordance
     instead of an abrupt cut at the panel edge. */
  -webkit-mask-image: linear-gradient(90deg, #000 calc(100% - 32px), transparent);
  mask-image: linear-gradient(90deg, #000 calc(100% - 32px), transparent);
}
.wv-trend-chip {
  /* Basis sized against the strip: exactly 3 chips fit the panel and
     the 4th peeks (3 full + gaps + ~0.4 of the next chip). */
  flex: 0 0 calc((100% - 24px) / 3.4); max-width: 210px;
  display: flex; flex-direction: row; align-items: center; gap: 8px; text-align: left;
  padding: 8px 12px; border-radius: 10px; background: var(--card);
  border: 1px solid var(--border); cursor: pointer;
  transition: border-color .12s;
}
.wv-trend-chip:hover { border-color: var(--accent); }
.wv-trend-txt { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
/* Headshot with the site's initials fallback (fix 8b, mirroring the
   _face_html pattern from PR #2603): initials sit behind the photo,
   the photo hides them onload, and onerror removes the img so the
   initials return. A missing photo never renders an empty grey circle. */
.wv-trend-face {
  position: relative; width: 34px; height: 34px; border-radius: 50%;
  background: var(--row); border: 1px solid var(--border);
  display: grid; place-items: center; flex: 0 0 auto; overflow: hidden;
}
.wv-trend-init { font-size: 12px; font-weight: 800; color: var(--text-muted); }
.wv-trend-face img {
  position: absolute; inset: 0; width: 100%; height: 100%;
  object-fit: cover; border-radius: 50%;
}
.wv-trend-adds {
  font-size: 11px; font-weight: 800; color: #f97316;
  display: flex; align-items: center; gap: 4px; font-variant-numeric: tabular-nums;
}
.wv-trend-name {
  font-size: 13px; font-weight: 700; color: var(--text); white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; max-width: 100%;
}
.wv-trend-sub { font-size: 11px; color: var(--text-muted); white-space: nowrap; }

/* Link-your-team banner: shown when the roster isn't identified, so generic
   (non-personalized) ranks never masquerade as personalized. Dismissible;
   the dismissal is remembered per league in localStorage. */
.wv-link-banner {
  display: flex; align-items: center; gap: 10px; justify-content: space-between;
  border-radius: 10px; padding: 11px 12px; margin-bottom: 12px;
  border: 1px solid color-mix(in srgb, var(--accent) 32%, var(--border));
  background: color-mix(in srgb, var(--accent) 8%, transparent);
}
.wv-link-banner[hidden] { display: none; }
.wv-link-banner-main { display: flex; align-items: center; gap: 9px; font-size: 13px; color: var(--text); min-width: 0; }
.wv-link-banner-main i { color: var(--accent); flex-shrink: 0; }
.wv-link-banner-actions { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
.wv-link-banner-cta {
  font-size: 13px; font-weight: 700; color: #fff; background: var(--accent);
  border: none; border-radius: 8px; padding: 7px 13px; cursor: pointer; white-space: nowrap;
}
.wv-link-banner-x {
  font-size: 15px; line-height: 1; color: var(--text-muted); background: none;
  border: none; cursor: pointer; padding: 4px 6px; border-radius: 6px;
}
.wv-link-banner-x:hover { color: var(--text); background: rgba(148,163,184,.15); }

/* Lineup advice banner -- points left on the bench + suggested swaps */
.wv-ss-advice { border-radius: 10px; padding: 12px 14px; margin-bottom: 16px; border: 1px solid var(--border); }
.wv-ss-advice-ok { background: color-mix(in srgb, var(--win) 8%, transparent); border-color: color-mix(in srgb, var(--win) 30%, var(--border)); color: var(--text); font-size: 13px; font-weight: 600; }
.wv-ss-advice-ok i { color: var(--win); margin-right: 6px; }
.wv-ss-advice-warn { background: color-mix(in srgb, var(--accent) 7%, transparent); border-color: color-mix(in srgb, var(--accent) 30%, var(--border)); }
.wv-ss-advice-head { font-size: 15px; font-weight: 700; color: var(--text); }
.wv-ss-advice-head i { color: var(--accent); margin-right: 6px; }
.wv-ss-advice-head strong { color: var(--accent); }
.wv-ss-advice-sub { font-size: 11px; color: var(--text-muted); margin: 3px 0 10px; }
.wv-ss-swap { display: flex; align-items: center; gap: 8px; font-size: 13px; padding: 5px 0; border-top: 1px solid var(--border); flex-wrap: wrap; }
.wv-ss-swap-in { font-weight: 700; color: var(--win); }
.wv-ss-swap-arrow { font-size: 11px; color: var(--text-muted); }
.wv-ss-swap-out { font-weight: 600; color: var(--text-muted); text-decoration: line-through; }
.wv-ss-swap-pos { font-size: 11px; font-weight: 700; color: var(--text-muted); letter-spacing: .04em; }
.wv-ss-swap-slot { font-size: 11px; font-weight: 700; letter-spacing: .04em; color: var(--text-muted); border: 1px solid var(--border); border-radius: 4px; padding: 1px 5px; flex-shrink: 0; }
.wv-ss-swap-gain { margin-left: auto; font-weight: 800; font-size: 13px; color: var(--win); font-variant-numeric: tabular-nums; }
.wv-ss-swap-gain.wv-ss-swap-gain-neg { color: var(--loss); }
/* Start/Sit tracking: graded history of past advice */
.wv-ss-track { border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-top: 16px; background: var(--card); }
.wv-ss-track-head { font-size: 14px; font-weight: 700; color: var(--text); }
.wv-ss-track-head i { color: var(--accent); margin-right: 6px; }
.wv-ss-track-sub { font-size: 12px; color: var(--text-muted); margin: 3px 0 8px; }
.wv-ss-track-week { display: flex; align-items: baseline; gap: 8px; font-size: 13px; padding: 6px 0; border-top: 1px solid var(--border); flex-wrap: wrap; }
.wv-ss-track-week b { color: var(--text); }
.wv-ss-track-delta { margin-left: auto; font-weight: 800; font-variant-numeric: tabular-nums; color: var(--win); }
.wv-ss-track-delta.neg { color: var(--loss); }
.wv-ss-track-note { font-size: 12px; color: var(--text-muted); padding: 6px 0; border-top: 1px solid var(--border); }
.wv-ss-winprob { font-size: 11px; color: var(--text-muted); margin-top: 4px; }
.wv-ss-winprob strong { color: var(--win); font-variant-numeric: tabular-nums; }
.wv-ss-demote { font-size: 11px; font-weight: 700; padding: 1px 6px; border-radius: 5px; background: color-mix(in srgb, var(--loss) 12%, transparent); color: var(--loss); margin-left: 6px; }

/* Start/Sit player cards -- one bordered container per position, players as
   hairline-separated rows (no card-in-card borders); each row leads with its
   verdict badge and pulls the projection out as a hero number. */
.wv-ss-pos-group { margin-bottom: 16px; background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; }
.wv-ss-pos-label { font-size: 13px; font-weight: 800; color: var(--text); text-transform: uppercase; letter-spacing: .05em; margin: 0; padding: 12px 15px 11px; border-bottom: 1px solid var(--border); background: var(--row); }
.wv-ss-player {
  padding: 13px 15px; border-radius: 0; background: transparent;
  border: 0; margin: 0;
}
.wv-ss-player + .wv-ss-player { border-top: 1px solid var(--border); }
.wv-ss-player.wv-ss-start  { background: color-mix(in srgb, var(--win) 6%, transparent); }
.wv-ss-player.wv-ss-bye    { opacity: .55; }
.wv-ss-player.wv-ss-selected { background: var(--accent-soft); box-shadow: inset 0 0 0 2px var(--accent); }

/* Body row under the name: demoted stat strip on the left, hero projection
   pinned to the right. The dashed rule separates the read (who + verdict) from
   the supporting detail. */
.wv-ss-body { display: flex; align-items: flex-start; justify-content: space-between; gap: 16px; margin-top: 9px; padding-top: 9px; border-top: 1px dashed var(--border); }
.wv-ss-body .wv-ss-stats { margin-top: 0; flex: 1 1 auto; min-width: 0; }
.wv-ss-proj { flex: 0 0 auto; text-align: right; line-height: 1; }
.wv-ss-proj-num { font-size: 22px; font-weight: 800; color: var(--text); font-variant-numeric: tabular-nums; letter-spacing: -.02em; }
.wv-ss-proj-lbl { font-size: 11px; font-weight: 800; letter-spacing: .07em; text-transform: uppercase; color: var(--text-subtle); margin-top: 3px; }

/* Top row: name + badge */
.wv-ss-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.wv-ss-name-block { display: flex; align-items: center; gap: 6px; flex: 1; min-width: 0; cursor: pointer; }
.wv-ss-actions { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
@media (max-width: 700px) {
  /* Name/badge and the action buttons cannot share one narrow row -- START/FLEX
     pills overlapped "Open player" and long names wrapped into the buttons. */
  .wv-ss-top { flex-direction: column; align-items: stretch; gap: 8px; }
  .wv-ss-name-block { flex-wrap: wrap; row-gap: 4px; }
  .wv-ss-actions { flex-wrap: wrap; flex-shrink: 1; width: 100%; }
  .wv-ss-player .wv-player-name {
    min-width: 0; max-width: 100%;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
}

/* Stats row under the name */
.wv-ss-stats { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 6px; align-items: stretch; }
.wv-ss-div { width: 1px; align-self: stretch; background: var(--border); margin: 1px 0; flex: 0 0 auto; }
.wv-ss-stat { display: flex; flex-direction: column; gap: 1px; }
.wv-ss-stat-lbl { font-size: 11px; color: var(--text-subtle); text-transform: uppercase; letter-spacing: .04em; font-weight: 600; }
.wv-ss-stat-val { font-size: 13px; font-weight: 700; color: var(--text); }
.wv-ss-stat-val.muted { color: var(--text-muted); }
.wv-ss-env, .wv-ss-total, .wv-ss-cons, .wv-ss-qb { font-size: 11px; font-weight: 700; padding: 1px 7px; border-radius: 6px; align-self: flex-start; }
.wv-ss-cons-steady   { background: color-mix(in srgb, var(--win) 16%, transparent); color: var(--win); }
.wv-ss-cons-balanced { background: rgba(148,163,184,.16); color: var(--text-muted); }
.wv-ss-cons-volatile { background: color-mix(in srgb, var(--warning) 18%, transparent); color: var(--warning); }
.wv-ss-cons-boombust { background: rgba(168,85,247,.16); color: #7e22ce; }
[data-theme="dark"] .wv-ss-cons-boombust { background: rgba(168,85,247,.24); color: #c084fc; }
/* Subtle "from last season" superscript on blended floor-ceiling */
.wv-yr { font-size: .68em; font-weight: 600; color: var(--text-muted); vertical-align: super; margin-left: 2px; opacity: .85; }
.wv-ss-env-dome { background: rgba(59,130,246,.14); color: #1d4ed8; }
.wv-ss-env-cold { background: rgba(56,189,248,.16); color: #0369a1; }
.wv-ss-env-wind { background: rgba(148,163,184,.20); color: #475569; }
.wv-ss-env-precip { background: rgba(59,130,246,.14); color: #1d4ed8; }
[data-theme="dark"] .wv-ss-env-dome { background: rgba(59,130,246,.20); color: #60a5fa; }
[data-theme="dark"] .wv-ss-env-cold { background: rgba(56,189,248,.20); color: #7dd3fc; }
[data-theme="dark"] .wv-ss-env-wind { background: rgba(148,163,184,.24); color: #cbd5e1; }
[data-theme="dark"] .wv-ss-env-precip { background: rgba(59,130,246,.22); color: #93c5fd; }
/* QB situation: backup (amber) vs third-string or deeper (red). Dark variants
   keep the chip legible on the dark card background. */
.wv-ss-qb-qb2 { background: rgba(245,158,11,.16); color: #b45309; }
.wv-ss-qb-qb3 { background: rgba(239,68,68,.14); color: #b91c1c; }
[data-theme="dark"] .wv-ss-qb-qb2 { background: rgba(245,158,11,.22); color: #fbbf24; }
[data-theme="dark"] .wv-ss-qb-qb3 { background: rgba(239,68,68,.20); color: #f87171; }
/* Free news signal (ESPN injuries / Sleeper practice): same tones as the QB
   chip - amber for questionable/practice risk, red when unlikely to play,
   blue for practice-only info. Signal-only; never part of the score. */
.wv-ss-news { font-size: 11px; font-weight: 700; padding: 1px 7px; border-radius: 6px; align-self: flex-start; }
.wv-ss-news-warn { background: rgba(245,158,11,.16); color: #b45309; }
.wv-ss-news-bad { background: rgba(239,68,68,.14); color: #b91c1c; }
.wv-ss-news-info { background: rgba(59,130,246,.14); color: #1d4ed8; }
[data-theme="dark"] .wv-ss-news-warn { background: rgba(245,158,11,.22); color: #fbbf24; }
[data-theme="dark"] .wv-ss-news-bad { background: rgba(239,68,68,.20); color: #f87171; }
[data-theme="dark"] .wv-ss-news-info { background: rgba(59,130,246,.22); color: #93c5fd; }
/* Vegas implied team total: green when high, muted when low */
.wv-ss-total-high { background: color-mix(in srgb, var(--win) 16%, transparent); color: var(--win); }
.wv-ss-total-mid  { background: rgba(148,163,184,.16); color: var(--text-muted); }
.wv-ss-total-low  { background: color-mix(in srgb, var(--loss) 15%, transparent); color: var(--loss); }

/* Matchup chip: a 4-step easy→hard scale, so the middle "ok" keeps its own
   lime step; the endpoints use the win/warning/loss tokens. */
.wv-mu { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; }
.wv-mu-easy { background: color-mix(in srgb, var(--win) 16%, transparent); color: var(--win); }
.wv-mu-ok   { background: color-mix(in srgb, #84cc16 13%, transparent); color: #65a30d; }
.wv-mu-avg  { background: color-mix(in srgb, var(--warning) 16%, transparent); color: var(--warning); }
.wv-mu-hard { background: color-mix(in srgb, var(--loss) 15%, transparent); color: var(--loss); }
[data-theme="dark"] .wv-mu-ok { color: #a3e635; }

/* Opp plays faced: a tappable pace/possession stat. The value toggles a
   full-width detail panel (season / last-4 splits, sample, opp possession)
   kept collapsed so the card stays lean. Neutral colour throughout -- more
   plays is context, not a verdict. */
.wv-ss-plays-btn { cursor: pointer; border-bottom: 1px dashed var(--border); }
.wv-ss-plays-btn:hover { border-bottom-color: var(--accent); }
.wv-ss-plays-caret { font-size: .7em; margin-left: 3px; color: var(--text-muted); }
.wv-ss-plays-sub { font-size: 11px; color: var(--text-muted); margin-top: 1px; }
.wv-ss-plays-detail {
  flex-basis: 100%; display: none; margin-top: 6px; padding: 8px 10px;
  border-radius: 6px; background: var(--surface); border: 1px solid var(--border);
}
.wv-ss-plays-detail.open { display: block; }
.wv-ss-plays-detail-row {
  display: flex; align-items: baseline; justify-content: space-between;
  gap: 12px; font-size: 11px; padding: 2px 0;
}
.wv-ss-plays-detail-lbl { color: var(--text-muted); }
.wv-ss-plays-detail-val { font-weight: 700; color: var(--text); font-variant-numeric: tabular-nums; }

/* Badges */
.wv-ss-start-badge      { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: color-mix(in srgb, var(--win) 15%, transparent); color: var(--win); flex-shrink: 0; }
.wv-ss-flex-start-badge { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: color-mix(in srgb, var(--win) 15%, transparent); color: var(--win); border: 1px solid color-mix(in srgb, var(--win) 30%, transparent); flex-shrink: 0; }
.wv-ss-flex-badge       { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: color-mix(in srgb, var(--accent) 14%, transparent); color: var(--accent); flex-shrink: 0; }
.wv-ss-sit-badge        { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: var(--row); color: var(--text-muted); flex-shrink: 0; }
.wv-ss-bye-badge        { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: color-mix(in srgb, var(--warning) 15%, transparent); color: var(--warning); flex-shrink: 0; }
.wv-inj-out { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: color-mix(in srgb, var(--loss) 16%, transparent); color: var(--loss); }
.wv-inj-q   { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: color-mix(in srgb, var(--inj-q) 18%, transparent); color: var(--inj-q); }
.wv-inj-d   { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: color-mix(in srgb, var(--orange) 16%, transparent); color: var(--orange); }

/* Compare button */
.wv-cmp-btn {
  font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 6px;
  border: 1px solid var(--border); background: transparent; color: var(--text-muted);
  cursor: pointer; transition: background .12s, color .12s, border-color .12s; flex-shrink: 0;
}
.wv-cmp-btn:hover { border-color: var(--accent); color: var(--accent); }
.wv-cmp-btn.selected { background: var(--accent); color: #fff; border-color: var(--accent); }

/* Compare panel */
.wv-compare-panel {
  background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
  margin-bottom: 16px; overflow: hidden; padding: 14px;
}
.wv-compare-header {
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  padding: 0 0 10px; margin-bottom: 10px; border-bottom: 1px solid var(--border);
  font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: .05em;
  color: var(--text-muted);
}
.wv-cmp-picks { display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.wv-cmp-pick {
  display: inline-flex; align-items: center; gap: 6px; min-height: 32px;
  padding: 4px 6px 4px 10px; border: 1px solid var(--border); border-radius: var(--radius-pill);
  background: var(--card); color: var(--text); font-size: 12px; font-weight: 700;
  text-transform: none; letter-spacing: 0; white-space: nowrap;
}
.wv-cmp-pick-x {
  border: none; background: none; color: var(--text-muted); font-size: 14px; line-height: 1;
  min-width: 26px; min-height: 26px; padding: 2px; cursor: pointer;
}
.wv-cmp-clear {
  margin-left: auto; min-height: 36px; font-size: 11px; font-weight: 700; padding: 2px 10px;
  border-radius: 6px; border: 1px solid var(--border); background: transparent;
  color: var(--text-muted); cursor: pointer; text-transform: none; letter-spacing: 0;
}
@media (max-width: 600px) {
  .wv-compare-panel { padding: 12px; }
  .wv-cmp-title { order: 1; }
  .wv-cmp-clear { order: 2; margin-left: auto; }
  .wv-cmp-picks { order: 3; flex-basis: 100%; }
  .wv-cmp2-head .nm { white-space: normal; text-overflow: clip; overflow: visible; }
}
.wv-compare-grid {
  display: grid; grid-template-columns: 1fr 1fr; gap: 0;
}
.wv-compare-col { padding: 14px; }
.wv-compare-col:first-child { border-right: 1px solid var(--border); }
.wv-compare-player-name { font-size: 15px; font-weight: 700; margin-bottom: 2px; }
.wv-compare-player-sub  { font-size: 13px; color: var(--text-muted); margin-bottom: 12px; }
.wv-compare-row {
  display: flex; align-items: center; justify-content: space-between;
  padding: 6px 0; border-bottom: 1px solid var(--border); font-size: 13px;
}
.wv-compare-row:last-child { border-bottom: none; }
.wv-compare-lbl { color: var(--text-muted); font-size: 13px; }
.wv-compare-val { font-weight: 700; }
.wv-compare-win { color: var(--win); }
.wv-compare-lose { color: var(--loss); }

/* Shared-label compare: value(a) · LABEL · value(b), one label per metric */
.wv-cmp { padding: 0; }
.wv-cmp-row, .wv-cmp-head {
  display: grid; grid-template-columns: 1fr minmax(86px, auto) 1fr;
  align-items: center; gap: 10px; padding: 9px 0;
  border-bottom: 1px solid color-mix(in srgb, var(--border) 55%, transparent);
}
.wv-cmp-row:last-child { border-bottom: none; }
.wv-cmp-head { border-bottom: 2px solid var(--border); padding: 4px 0 10px; align-items: end; }
/* Values are muted by default so a highlighted winner actually stands out; the
   winner keeps full-strength colour + a soft pill (rules below). */
.wv-cmp-a { text-align: right; font-weight: 700; font-size: 13px; color: var(--text-muted); }
.wv-cmp-b { text-align: left;  font-weight: 700; font-size: 13px; color: var(--text-muted); }
.wv-cmp-lbl {
  text-align: center; color: var(--text-subtle); font-size: 11px;
  text-transform: uppercase; letter-spacing: .04em; font-weight: 700;
}
/* Winner gets a soft green pill; the loser just stays neutral (no red -- a
   lower projection isn't a failure). The value is wrapped in .wv-cmp-v so the
   pill hugs the number instead of filling the whole column. */
.wv-cmp-v { display: inline-block; }
.wv-cmp-a.wv-compare-win, .wv-cmp-b.wv-compare-win { color: var(--win); font-weight: 800; }
.wv-compare-win .wv-cmp-v {
  background: color-mix(in srgb, var(--win) 15%, transparent);
  padding: 3px 10px; border-radius: 99px;
}
.wv-compare-lose { color: var(--text-muted); font-weight: 700; }
.wv-cmp-hcol:first-child { text-align: right; }
.wv-cmp-name { font-size: 15px; font-weight: 800; color: var(--text); line-height: 1.15; }
.wv-cmp-sub  { font-size: 11px; color: var(--text-muted); }
.wv-cmp-headmeta { display: flex; align-items: center; gap: 6px; margin-top: 5px; flex-wrap: wrap; }
.wv-cmp-hcol:first-child .wv-cmp-headmeta { justify-content: flex-end; }
.wv-cmp-poschip {
  font-size: 11px; font-weight: 800; letter-spacing: .02em;
  padding: 1px 7px; border-radius: var(--radius-pill, 8px); white-space: nowrap;
}
.wv-cmp-vs {
  align-self: center; justify-self: center; font-size: 11px; font-weight: 800;
  color: var(--text-subtle); letter-spacing: .06em;
  border: 1px solid var(--border); border-radius: var(--radius-pill, 8px); padding: 3px 7px;
}
/* Verdict banner: the advisor's actual call, up top where it's read first. */
.wv-cmp-verdict {
  display: flex; align-items: center; gap: 11px; flex-wrap: wrap;
  padding: 13px 16px; border-bottom: 1px solid var(--border);
  background: linear-gradient(180deg, color-mix(in srgb, var(--win) 12%, transparent), transparent);
}
.wv-cmp-verdict.toss { background: rgba(148,163,184,.10); }
.wv-cmp-verdict-pill {
  font-size: 11px; font-weight: 800; letter-spacing: .07em;
  padding: 3px 9px; border-radius: 6px; background: var(--win); color: #fff; flex-shrink: 0;
}
.wv-cmp-verdict.toss .wv-cmp-verdict-pill { background: var(--text-muted); }
.wv-cmp-verdict-name { font-size: 15px; font-weight: 800; color: var(--text); }
.wv-cmp-verdict-why  { font-size: 13px; color: var(--text-muted); }
</style>
"""

    _skel_widths = [46, 38, 52, 34, 44, 40]
    wv_skel = '<div class="wv-skel">' + ''.join(
        '<div class="wv-skel-row"><div class="wv-skel-left">'
        f'<div class="skeleton skeleton-line" style="width:{w}%;height:11px"></div>'
        f'<div class="skeleton skeleton-line" style="width:{max(22, w - 16)}%;height:9px"></div>'
        '</div><div class="skeleton" style="width:44px;height:22px;border-radius:8px"></div></div>'
        for w in _skel_widths
    ) + '</div>'

    is_bb = False
    try:
        from utils.league_format import is_best_ball
        is_bb = is_best_ball(
            ctx.get("league") or {},
            settings=(ctx.get("league_settings")
                      or (ctx.get("league") or {}).get("settings")
                      or ctx.get("settings") or {}),
        )
    except Exception:
        is_bb = False
    startsit_tab_html = (
        "" if is_bb else
        '<button class="wv-tab-btn" id="wvTabStartSit" onclick="wvSetTab(\'startsit\')">Start/Sit</button>'
    )
    startsit_section_hidden = " hidden" if is_bb else ""

    html_body = f"""
<div class="wv-page">
  <div class="page-head"><div><h1 class="page-head-title">Waivers</h1></div></div>
  <!-- Position filter pills -->
  <div class="wv-filters">
    <div class="wv-filter-row">
      <div class="otc-day-filters wv-pos-pills">
        <button class="otc-day-filter wv-pos-btn" data-pos="QB" onclick="wvSetPos('QB')">QB</button>
        <button class="otc-day-filter wv-pos-btn" data-pos="RB" onclick="wvSetPos('RB')">RB</button>
        <button class="otc-day-filter wv-pos-btn" data-pos="WR" onclick="wvSetPos('WR')">WR</button>
        <button class="otc-day-filter wv-pos-btn" data-pos="TE" onclick="wvSetPos('TE')">TE</button>
        <button class="otc-day-filter wv-pos-btn" data-pos="K" hidden onclick="wvSetPos('K')">K</button>
        <button class="otc-day-filter wv-pos-btn" data-pos="DEF" hidden onclick="wvSetPos('DEF')">D/ST</button>
      </div>
    </div>
  </div>

  <!-- Mobile tab bar -->
  <div class="wv-tab-bar">
    <button class="wv-tab-btn active" id="wvTabWaivers" onclick="wvSetTab('waivers')">Waiver Wire</button>
    {startsit_tab_html}
  </div>

  <!-- Two-column layout -->
  <div class="wv-layout">
    <!-- Left: Waiver Wire -->
    <div class="wv-section wv-tab-active" id="wvSectionWaivers">
      <div id="wvTrendingWrap" hidden>
        <div class="wv-section-title wv-trending-title">
          <i class="fa-solid fa-fire" aria-hidden="true"></i> Trending across leagues
          <span class="wv-trending-window" style="font-weight:400;font-size:13px;color:var(--muted);">last 48h</span>
        </div>
        <div id="wvTrendingStrip" class="wv-trending-strip"></div>
      </div>
      <!-- Unexpected performances available in your league (big-game detector) -->
      <div id="wvBigGamesWrap" hidden>
        <div class="wv-section-title">Unexpected performances available in your league</div>
        <div id="wvBigGamesList" class="wv-biggames"></div>
      </div>
      <div class="wv-section-heading">
        <div class="wv-section-title" id="wvBestMovesTitle">Best moves for your team</div>
        <label class="wv-faab-toggle" id="wvFaabToggle" hidden>
          <input type="checkbox" id="wvShowFaab" onchange="wvToggleFaab(this.checked)">
          <span>FAAB</span>
        </label>
      </div>
      <div class="wv-horizon" id="wvHorizonCtl" role="tablist" aria-label="Recommendation horizon">
        <button type="button" class="wv-horizon-btn active" data-h="this_week" onclick="wvSetHorizon('this_week')">This week</button>
        <button type="button" class="wv-horizon-btn" data-h="four_week" onclick="wvSetHorizon('four_week')">Next 4 weeks</button>
        <button type="button" class="wv-horizon-btn" data-h="stash" onclick="wvSetHorizon('stash')">Long-term stash</button>
      </div>
      <!-- Link-your-team banner: only when the roster isn't identified, so the
           generic ranks below are never mistaken for personalized ones. -->
      <div id="wvLinkBanner" class="wv-link-banner" hidden>
        <div class="wv-link-banner-main">
          <i class="fa-solid fa-user-plus" aria-hidden="true"></i>
          <span>Link your team for personalized ranks, drop suggestions, and lineup-gain projections.</span>
        </div>
        <div class="wv-link-banner-actions">
          <button type="button" class="wv-link-banner-cta" onclick="wvLinkTeam()">Link my team</button>
          <button type="button" class="wv-link-banner-x" onclick="wvDismissLinkBanner()" aria-label="Dismiss">×</button>
        </div>
      </div>
      <div id="wvWaiverList">
        {wv_skel}
      </div>
    </div>

    <!-- Right: Start/Sit -->
    <div class="wv-section" id="wvSectionStartSit"{startsit_section_hidden}>
      <div class="wv-section-title">Start/Sit Advisor</div>
      <div class="wv-ss-mode" role="tablist" aria-label="Start/Sit mode">
        <button type="button" id="wvSsModeAdvise" class="on" onclick="wvSetSsMode('advise')">Advise</button>
        <button type="button" id="wvSsModeLab" onclick="wvSetSsMode('lab')">Lab</button>
      </div>
      <div class="wv-guest-bar" id="wvGuestBar">
        <div class="wv-guest-search">
          <i class="fa-solid fa-magnifying-glass wv-guest-ic" aria-hidden="true"></i>
          <input type="text" id="wvGuestInput" class="wv-guest-input" placeholder="Compare a player" autocomplete="off" aria-label="Add a guest player">
          <div id="wvGuestResults" class="wv-guest-results" hidden></div>
        </div>
        <div class="wv-guest-help">Free agents and other rosters join as Guests and get a verdict.</div>
        <div id="wvGuestChips" class="wv-guest-chips"></div>
      </div>
      <!-- Compare panel (hidden until 2 players selected) -->
      <div id="wvComparePanel" style="display:none;scroll-margin-top:16px;"></div>
      <div id="wvLab" hidden>
        <div id="wvLabBody"><div class="wv-lab-skel">Loading the Lab...</div></div>
      </div>
      <div id="wvStartSit">
        {wv_skel}
      </div>
      <div id="wvSsTracking"></div>
    </div>
  </div>
</div>
"""

    script = f"""
<script>
var WV_PLATFORM = '{platform}';
var WV_SEASON = {season};
var WV_LEAGUE_ID = '{league_id}';
var wvCurrentPos = 'ALL';
var wvWaiverData = [];
var wvHorizon = 'this_week';  // #2: default in-season to personalized immediate help
var wvShowFaab = false;  // FAAB hidden by default; the toggle opts it in
var wvFaabPreferenceSet = false;
var wvCandidateRequestSeq = 0;
var wvCandidateController = null;
// Verified-fresh settle record for the pull-to-refresh hook: written
// by wvLoadCandidates only when a load's payload actually renders
// (ok:true) or lands in the error state (ok:false). The hook settles
// on this record instead of "the skeleton is gone", which also
// happens when the error state replaces the skeleton.
var wvCandidateLoad = {{ seq: 0, ok: false, at: 0 }};
var wvTrendingData = [];
var wvBigGamesData = [];
var wvStartSitData = {{}};
var wvStartSitLoaded = false;  // set true once wvLoadStartSit has run
// Role job labels for Start/Sit rows: one bulk fetch per page (never one
// request per row), decorating rows client-side once it lands. null =
// not fetched yet, {{}} = fetched (or failed) with nothing to add.
var wvRoleLabels = null;
function wvRoleLabelText(pid) {{
  if (!wvRoleLabels) return '';
  const e = wvRoleLabels[String(pid)];
  if (!e || !e.job) return '';
  return e.security === 'Contingent' ? e.job + ' · Contingent' : e.job;
}}
function wvFetchRoleLabels() {{
  if (wvRoleLabels !== null) return;
  wvRoleLabels = {{}};
  fetch('/api/player-roles/labels')
    .then(r => r.ok ? r.json() : null)
    .then(d => {{
      if (d && d.labels) {{
        wvRoleLabels = d.labels;
        if (wvStartSitData && wvStartSitData.positions) wvRenderStartSit();
      }}
    }})
    .catch(() => {{}});
}}
var wvCompare = [null, null]; // [playerA, playerB]
var wvUsesK = false;   // league starts kickers (start-sit data or waiver-candidates)
var wvUsesDef = false; // league starts team defenses (same two sources)

// ── Lineup Lab (Start/Sit tab) ────────────────────────────────────────────
// Client-side 2,000-sim Monte Carlo around the server's projections.
// Common random numbers: one set of base draws per Lab load, so every swap
// delta is signal, not noise. No API round-trip per swap.
// Start/Sit guests: non-roster players (free agents or another team's)
// added for evaluation only. View state lives here and in the URL's
// ?guest= params; guests are never written into roster data.
var wvGuests = []; // {{player_id, name, pos, team, owner_label}}
var WV_GUEST_CAP = 5;
var wvGuestSearchTimer = null;
function wvGuestParam() {{
  return wvGuests.map(function(g) {{ return g.player_id; }}).join(',');
}}
var wvLabMode = 'advise';
var wvLabData = null;
var wvLabLineup = null;   // working lineup: array of starter entries
var wvLabBase = null;     // pid -> {{u0, u1, dud}} Float64Arrays (common random numbers)
var wvLabOppDraws = null; // opponent team totals per sim
var wvLabOppStats = null; // {{median, p10, p90}}
var wvLabResult = null;   // last evaluate() output
var wvLabLoading = false;
var wvLabLoadSeq = 0;      // increments per wvLoadLab; guards stale settles
var wvLabPrefetch = null;  // {{key, promise}}: background Lab payload fetch
var wvLabOpenSlots = {{}};   // slot index -> true while its bench sheet is expanded
var wvLabLastChanges = []; // change records (slot idx, out name, in name) from the last action
var wvLabLastAction = '';  // 'swap' | 'optimize' | 'upside': labels the change summary
var wvLabLastNote = '';    // one-off note line (e.g. no-gain upside), cleared by the next action
var wvLabNoGain = {{optimize: false, upside: false}};  // sticky no-gain state: disables
                                                     // the matching button until the lineup changes
var WV_LAB_SIMS = 2000;
// Shared-sample engine state (Feature: shared-sample sims). Every player's
// per-sim points are simulated ONCE per payload load, correlated through a
// single Cholesky of the full player pool, so evaluating any lineup is just
// summing the right players' samples. Swap deltas reprice only the swapped
// slot against the cached totals of the current lineup.
var wvLabSamples = null;     // pid -> {{own, raw}} Float64Arrays of per-sim points
var wvLabSamplesBase = null; // the wvLabBase object wvLabSamples was built from
var wvLabProfiles = {{}};      // pid -> profile (registered from payload entries)
var wvLabEffCache = {{}};      // pid|replPid|onset -> effective per-sim array (injury model applied)
var wvLabCurTotals = null;   // per-sim totals of wvLabLineup as last evaluated
var wvLabCurEffs = null;     // per-slot effective arrays behind wvLabCurTotals
var wvLabBusy = false;       // chunked-async Optimize/Chase in flight (buttons park)
var wvLabWhySlot = -1;       // slot whose "why" panel is open (-1 = none)

// In-game injury model for the Lab (single game). Per-position onset rates
// are read from the payload (wvLabData.injury_onset), which comes from the
// same research-backed table as the season engine
// (data_building/injury_rates.py); the fallback below mirrors those values.
// On injury the player leaves the game and the fantasy team starts its best
// eligible bench player instead — a waiver-wire replacement at
// WV_LAB_INJURY_REPLACEMENT of the starter's output when the bench is empty.
// Never a zero: taking a zero for an in-game injury would understate every
// lineup's floor. The injury draws live in the shared base (see
// wvLabBuildBase) so swap comparisons keep their common random numbers.
var wvLabInjuryOnset = null;   // pos -> per-game new-injury probability
var WV_LAB_INJURY_ONSET_FALLBACK = {{QB: 0.0455, RB: 0.0568, WR: 0.0504, TE: 0.0605, K: 0.0038, DEF: 0}};
var WV_LAB_INJURY_REPLACEMENT = 0.45;

function wvLabInjuryOnsetFor(pos) {{
  var t = wvLabInjuryOnset || WV_LAB_INJURY_ONSET_FALLBACK;
  var r = t[String(pos || '').toUpperCase()];
  return (r == null || !(r >= 0)) ? 0 : r;
}}

function wvSetSsMode(mode) {{
  wvLabMode = mode;
  var adv = document.getElementById('wvSsModeAdvise');
  var lab = document.getElementById('wvSsModeLab');
  if (adv) adv.classList.toggle('on', mode === 'advise');
  if (lab) lab.classList.toggle('on', mode === 'lab');
  var ss = document.getElementById('wvStartSit');
  if (ss) ss.hidden = (mode === 'lab');
  var labEl = document.getElementById('wvLab');
  if (labEl) labEl.hidden = (mode === 'advise');
  if (mode === 'lab') {{
    if (!wvLabData && !wvLabLoading) wvLoadLab();
    else if (wvLabData) wvRenderLab();
  }}
}}

// Seeded PRNG so a Lab session is reproducible while it is open.
function wvLabRng(seed) {{
  var a = seed >>> 0;
  return function() {{
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    var t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }};
}}

function wvLabSkewParams(mean, std, alpha) {{
  var delta = alpha / Math.sqrt(1 + alpha * alpha);
  var omega = std / Math.sqrt(Math.max(1e-6, 1 - 2 * delta * delta / Math.PI));
  var xi = mean - omega * delta * Math.sqrt(2 / Math.PI);
  return {{ delta: delta, omega: omega, xi: xi, w2: Math.sqrt(Math.max(0, 1 - delta * delta)) }};
}}

function wvLabBuildBase(pids, nSims, seed) {{
  var rand = wvLabRng(seed);
  var base = {{}};
  for (var k = 0; k < pids.length; k++) {{
    var u0 = new Float64Array(nSims), u1 = new Float64Array(nSims), dud = new Float64Array(nSims), inj = new Float64Array(nSims);
    for (var s = 0; s < nSims; s++) {{
      var a = rand() + 1e-12, b = rand(), e = rand(), g = rand();
      var r = Math.sqrt(-2 * Math.log(a));
      var ang = 2 * Math.PI * b;
      u0[s] = r * Math.cos(ang);
      u1[s] = r * Math.sin(ang);
      dud[s] = e;
      inj[s] = g;
    }}
    base[pids[k]] = {{ u0: u0, u1: u1, dud: dud, inj: inj }};
  }}
  return base;
}}

// One player's scoring draw for one sim: skew-normal margin, or the dud
// mixture (a lost week) when the dud uniform falls under the player's
// dud_risk. Pure function of the shared uniforms — used for starters and
// for injury replacements alike.
function wvLabDrawPlayer(sp, dud, dudU, c0, c1) {{
  var x;
  if (dudU < dud) {{
    x = sp.xi * 0.25 + sp.omega * 0.3 * c1;  // dud mixture: lost week
  }} else {{
    x = sp.xi + sp.omega * (sp.delta * Math.abs(c0) + sp.w2 * c1);
  }}
  return Math.max(0, x);
}}

function wvLabCholesky(mat) {{
  var n = mat.length, L = [], i, j, k;
  for (i = 0; i < n; i++) L.push(new Float64Array(n));
  for (i = 0; i < n; i++) {{
    for (j = 0; j <= i; j++) {{
      var s = mat[i][j];
      for (k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) L[i][j] = Math.sqrt(Math.max(s, 1e-9));
      else L[i][j] = s / Math.max(L[j][j], 1e-9);
    }}
  }}
  return L;
}}

// Best eligible bench player for an in-game injury replacement: the highest
// projected option in the slot's bench list (the payload builds bench lists
// per-slot, so every entry is eligible for the slot it sits under). Returns
// null when the bench is empty, in which case the evaluate loop falls back
// to a waiver-wire replacement draw.
function wvLabBestRepl(entry) {{
  var bench = (entry && entry.bench) || [], best = null, bi;
  for (bi = 0; bi < bench.length; bi++) {{
    var b = bench[bi];
    if (!b || !b.player_id || !wvLabBase || !wvLabBase[b.player_id]) continue;
    var pm = (b.profile && b.profile.mean) || 0;
    if (!best || pm > best.mean) best = {{ pid: b.player_id, mean: pm, pf: b.profile || {{}} }};
  }}
  if (!best) return null;
  var pf = best.pf;
  return {{
    pid: best.pid,
    pf: pf,
    sp: wvLabSkewParams(pf.mean || 0, pf.std || 8, pf.skew_alpha == null ? 2 : pf.skew_alpha),
    dud: pf.dud_risk || 0
  }};
}}

// ── Shared-sample engine ────────────────────────────────────────────────
// Each player's per-sim points are simulated ONCE per payload (correlated
// through one Cholesky of the FULL player pool), so evaluating any lineup
// is just summing the right players' samples. Because a subset of a
// multivariate normal keeps the matching submatrix covariance, lineups
// evaluated off the shared samples have the same distribution as lineups
// simulated on their own (Monte Carlo tolerance), and swap deltas compare
// identical sim streams, so they stay signal, not noise.
// Two draws are kept per player: "own" (correlated with the pool) and
// "raw" (the player's own uniforms, used for injury replacements exactly
// as the old per-call evaluator drew them).
function wvLabRegisterProfiles(lineup) {{
  var i, j;
  var list = lineup || [];
  for (i = 0; i < list.length; i++) {{
    var e = list[i];
    if (!e || !e.player_id) continue;
    if (e.profile && !wvLabProfiles[e.player_id]) wvLabProfiles[e.player_id] = e.profile;
    var bench = e.bench || [];
    for (j = 0; j < bench.length; j++) {{
      var b = bench[j];
      if (b && b.player_id && b.profile && !wvLabProfiles[b.player_id]) wvLabProfiles[b.player_id] = b.profile;
    }}
  }}
}}

function wvLabBuildSamples() {{
  var pids = Object.keys(wvLabBase || {{}});
  var n = WV_LAB_SIMS, i, j, s;
  var corr = (wvLabData && wvLabData.corr) || {{}};
  var mat = [];
  for (i = 0; i < pids.length; i++) {{
    var row = [];
    for (j = 0; j < pids.length; j++) {{
      if (i === j) {{ row.push(1); continue; }}
      var a = pids[i], b = pids[j];
      var key = a < b ? a + ':' + b : b + ':' + a;
      row.push(corr[key] || 0);
    }}
    mat.push(row);
  }}
  var L = wvLabCholesky(mat);
  var samples = {{}};
  for (i = 0; i < pids.length; i++) {{
    var pf = wvLabProfiles[pids[i]];
    if (!pf) continue;
    var sp = wvLabSkewParams(pf.mean || 0, pf.std || 8, pf.skew_alpha == null ? 2 : pf.skew_alpha);
    var dud = pf.dud_risk || 0;
    var bu = wvLabBase[pids[i]];
    var own = new Float64Array(n), raw = new Float64Array(n);
    for (s = 0; s < n; s++) {{
      var c0 = 0, c1 = 0;
      for (j = 0; j <= i; j++) {{
        c0 += L[i][j] * wvLabBase[pids[j]].u0[s];
        c1 += L[i][j] * wvLabBase[pids[j]].u1[s];
      }}
      own[s] = wvLabDrawPlayer(sp, dud, bu.dud[s], c0, c1);
      raw[s] = wvLabDrawPlayer(sp, dud, bu.dud[s], bu.u0[s], bu.u1[s]);
    }}
    samples[pids[i]] = {{ own: own, raw: raw }};
  }}
  wvLabSamples = samples;
  wvLabSamplesBase = wvLabBase;
  wvLabEffCache = {{}};
  wvLabCurTotals = null;
  wvLabCurEffs = null;
}}

function wvLabEnsureSamples(lineup) {{
  wvLabRegisterProfiles(lineup);
  if (!wvLabSamples || wvLabSamplesBase !== wvLabBase) {{ wvLabBuildSamples(); return; }}
  // A player whose profile arrived after the build (e.g. a swap candidate
  // first seen as a trial entry) triggers one rebuild; the pool order is
  // fixed, so existing players keep their exact sample values.
  for (var pid in wvLabProfiles) {{
    if (wvLabBase[pid] && !wvLabSamples[pid]) {{ wvLabBuildSamples(); return; }}
  }}
}}

// Effective per-sim points for one entry: the injury model and live
// locking applied to the player's shared samples.
// - A final live player is locked at their actual points (constant array).
// - With injury onset, sims where the player leaves early score the best
//   bench replacement's raw draw instead, or the player's own draw at
//   WV_LAB_INJURY_REPLACEMENT when the bench is empty. Never a zero.
// - Otherwise the player's own (correlated) samples, returned directly.
function wvLabEntryEff(entry) {{
  var pid = entry.player_id, s;
  var live = entry.live;
  if (live && live.status === 'final' && live.points != null) {{
    var lk = wvLabEffCache[pid + '|LOCK'];
    if (!lk) {{
      lk = new Float64Array(WV_LAB_SIMS);
      for (s = 0; s < WV_LAB_SIMS; s++) lk[s] = live.points;
      wvLabEffCache[pid + '|LOCK'] = lk;
    }}
    return lk;
  }}
  var smp = wvLabSamples && wvLabSamples[pid];
  if (!smp) return null;
  var onset = wvLabInjuryOnsetFor(entry.pos);
  if (!(onset > 0)) return smp.own;
  var repl = wvLabBestRepl(entry);
  if (repl && !wvLabSamples[repl.pid]) {{
    if (repl.pf) wvLabProfiles[repl.pid] = wvLabProfiles[repl.pid] || repl.pf;
    wvLabBuildSamples();
    smp = wvLabSamples[pid];
    if (!smp) return null;
  }}
  var key = pid + '|' + (repl ? repl.pid : '') + '|' + onset;
  var eff = wvLabEffCache[key];
  if (eff) return eff;
  eff = new Float64Array(WV_LAB_SIMS);
  var inj = wvLabBase[pid].inj, own = smp.own;
  var raw = repl ? wvLabSamples[repl.pid].raw : null;
  for (s = 0; s < WV_LAB_SIMS; s++) {{
    eff[s] = inj[s] < onset ? (raw ? raw[s] : own[s] * WV_LAB_INJURY_REPLACEMENT) : own[s];
  }}
  wvLabEffCache[key] = eff;
  return eff;
}}

function wvLabTotalsFor(lineup) {{
  wvLabEnsureSamples(lineup);
  var totals = new Float64Array(WV_LAB_SIMS), effs = [], i, s;
  for (i = 0; i < lineup.length; i++) {{
    var eff = wvLabEntryEff(lineup[i]);
    effs.push(eff);
    for (s = 0; s < WV_LAB_SIMS; s++) totals[s] += eff[s];
  }}
  return {{ totals: totals, effs: effs }};
}}

// Win probability only (no percentile sort): used by swap deltas.
function wvLabWinPct(lineup) {{
  if (!lineup.length || !wvLabOppDraws) return 0.5;
  var t = wvLabTotalsFor(lineup).totals, wins = 0, s;
  for (s = 0; s < WV_LAB_SIMS; s++) if (t[s] > wvLabOppDraws[s]) wins++;
  return wins / WV_LAB_SIMS;
}}

// Evaluate one lineup on the shared samples. Returns
// {{winPct, median, p10, p90}}. Evaluating the working lineup also caches
// its per-sim totals, which is what makes swap deltas O(1) slots.
function wvLabEvaluate(lineup) {{
  var n = WV_LAB_SIMS, s;
  if (!lineup.length || !wvLabOppDraws) return {{ winPct: 0.5, median: 0, p10: 0, p90: 0 }};
  var built = wvLabTotalsFor(lineup);
  var totals = built.totals;
  if (lineup === wvLabLineup) {{ wvLabCurTotals = totals; wvLabCurEffs = built.effs; }}
  var wins = 0;
  for (s = 0; s < n; s++) if (totals[s] > wvLabOppDraws[s]) wins++;
  var sorted = Array.prototype.slice.call(totals).sort(function(a, b) {{ return a - b; }});
  return {{
    winPct: wins / n,
    median: sorted[Math.floor(n / 2)],
    p10: sorted[Math.floor(n * 0.1)],
    p90: sorted[Math.floor(n * 0.9)]
  }};
}}

// Win% delta of swapping bench option b into slot si (common random
// numbers). Fast path: reprice only slot si against the cached totals of
// the current lineup; a one-slot trial differs from the current lineup in
// exactly that slot's effective samples, so the result is identical to a
// full evaluate of the trial. Falls back to a full evaluate whenever the
// cache is cold or stale.
function wvLabSwapDelta(si, b) {{
  if (wvLabLineup && wvLabResult && wvLabOppDraws) {{
    wvLabEnsureSamples([b]);
    // Read the cache AFTER ensuring samples: a rebuild (first sight of a
    // new profile) invalidates the cached totals, and then the full
    // evaluate below is the correct path.
    var effIn = wvLabEntryEff(b);
    var curTotals = wvLabCurTotals, curEffs = wvLabCurEffs;
    if (effIn && curTotals && curEffs && curEffs[si]) {{
      var wins = 0, s;
      for (s = 0; s < WV_LAB_SIMS; s++) {{
        if (curTotals[s] - curEffs[si][s] + effIn[s] > wvLabOppDraws[s]) wins++;
      }}
      return wins / WV_LAB_SIMS - wvLabResult.winPct;
    }}
  }}
  var trial = wvLabLineup.slice();
  trial[si] = b;
  return wvLabWinPct(trial) - wvLabResult.winPct;
}}

// One URL builder for the Lab payload: the background prefetch and the
// toggle load must request the exact same thing.
function wvLabUrl() {{
  var week = (wvStartSitData && wvStartSitData.current_week) || '';
  return '/api/lineup-lab?platform=' + encodeURIComponent(WV_PLATFORM)
    + '&league_id=' + encodeURIComponent(WV_LEAGUE_ID)
    + '&season=' + encodeURIComponent(WV_SEASON)
    + (week ? '&week=' + encodeURIComponent(week) : '')
    + (wvGuestParam() ? '&guests=' + encodeURIComponent(wvGuestParam()) : '');
}}

function wvLabKey() {{
  var week = (wvStartSitData && wvStartSitData.current_week) || '';
  return WV_LEAGUE_ID + '|' + WV_SEASON + '|' + week
    + (wvGuestParam() ? '|g=' + wvGuestParam() : '');
}}

// Warm the Lab payload in the background (and the server-side cache behind
// it) so the Lab is ready when its toggle is tapped. Failures are silent:
// the stash is dropped and the real load keeps its normal loading/error
// behavior. The warm-up fires only on intent (see wvWireLabIntent), never
// on page load: most Start/Sit views never open the Lab, and an unused
// prefetch still pays a full server-side Lab build.
function wvPrefetchLab() {{
  var key = wvLabKey();
  if (wvLabPrefetch && wvLabPrefetch.key === key) return;
  var p = fetch(wvLabUrl()).then(function(r) {{ return r.json(); }});
  wvLabPrefetch = {{ key: key, promise: p }};
  p.catch(function() {{
    if (wvLabPrefetch && wvLabPrefetch.key === key) wvLabPrefetch = null;
  }});
}}

// First interaction with the Lab toggle (hover, focus, touch, press) is the
// intent signal: warm the payload then, so it is usually ready by the time
// the click lands and wvLoadLab consumes the stash. Wired once; the key
// dedupe inside wvPrefetchLab keeps repeat signals free.
var wvLabIntentWired = false;
function wvWireLabIntent() {{
  if (wvLabIntentWired) return;
  var btn = document.getElementById('wvSsModeLab');
  if (!btn) return;
  wvLabIntentWired = true;
  ['pointerenter', 'pointerdown', 'focus', 'touchstart'].forEach(function(ev) {{
    btn.addEventListener(ev, wvPrefetchLab, {{ passive: true }});
  }});
}}

// Structured loading skeleton for the Lab: mirrors the loaded layout (hero +
// lineup rows) so the section animates while it loads and the page does not
// repaint when results arrive.
function wvLabSkeleton() {{
  var i, rows = '';
  for (i = 0; i < 9; i++) {{
    rows += '<div class="wv-lab-sk-slot">'
      + '<div class="skeleton" style="width:44px;height:12px;flex:none"></div>'
      + '<div class="wv-lab-sk-main">'
      + '<div class="skeleton skeleton-line w-40" style="margin:0 0 8px"></div>'
      + '<div class="skeleton skeleton-line w-80" style="margin:0"></div>'
      + '</div>'
      + '<div class="skeleton" style="width:40px;height:32px;flex:none"></div>'
      + '</div>';
  }}
  function trow() {{
    return '<div class="wv-lab-sk-trow">'
      + '<div class="skeleton" style="width:34px;height:12px;flex:none"></div>'
      + '<div class="skeleton" style="flex:1;height:10px"></div>'
      + '<div class="skeleton" style="width:64px;height:12px;flex:none"></div>'
      + '</div>';
  }}
  return '<div class="wv-lab-loading">'
    + '<div class="wv-lab-loadmsg">Simulating 2,000 lineups<span class="wv-lab-dots" aria-hidden="true"><span>.</span><span>.</span><span>.</span></span></div>'
    + '<div class="wv-lab-sk-hero">'
    + '<div class="skeleton skeleton-line w-60" style="margin:0 0 10px"></div>'
    + '<div class="wv-lab-sk-winbar"><div class="skeleton"></div><div class="skeleton"></div></div>'
    + trow() + trow()
    + '<div class="wv-lab-sk-modes"><div class="skeleton"></div><div class="skeleton"></div></div>'
    + '</div>'
    + '<div class="wv-section-title" style="margin-top:4px">Your lineup</div>'
    + '<div style="font-size:13px;color:var(--text-muted);margin:-6px 0 8px">tap a starter to swap</div>'
    + rows
    + '</div>';
}}

function wvLoadLab() {{
  wvLabLoading = true;
  var labSeq = ++wvLabLoadSeq;
  var body = document.getElementById('wvLabBody');
  if (body) body.innerHTML = wvLabSkeleton();
  // DOM failsafe like wvLoadStartSit: the Lab fetch has no abort signal
  // (it may be the shared prefetch promise), so if the skeleton is still
  // up after 25s, surface the same unavailable + Try again state the
  // catch renders instead of simulating forever. A late success for this
  // same load still renders over it (self-heals, same as the player
  // modal's ADP reveal); a newer load supersedes via labSeq.
  var labFailsafe = setTimeout(function() {{
    if (labSeq !== wvLabLoadSeq) return;
    var b = document.getElementById('wvLabBody');
    if (b && b.querySelector('.wv-lab-loading')) {{
      wvLabLoading = false;
      b.innerHTML = '<div class="wv-lab-skel">The Lab is unavailable right now. '
        + '<button type="button" class="wv-lab-btn" onclick="wvLabData=null;wvLoadLab()">Try again</button></div>';
    }}
  }}, 25000);
  // Consume the background prefetch when it is for this league/season/week;
  // a different week (or no prefetch) fetches fresh, exactly as before.
  var req;
  if (wvLabPrefetch && wvLabPrefetch.key === wvLabKey()) {{
    req = wvLabPrefetch.promise;
    wvLabPrefetch = null;
  }} else {{
    var url = wvLabUrl();
    req = fetch(url).then(function(r) {{ return r.json(); }});
  }}
  req.then(function(data) {{
    if (labSeq !== wvLabLoadSeq) return;
    clearTimeout(labFailsafe);
    wvLabLoading = false;
    if (!data || data.state !== 'loaded' || !data.you || !data.you.lineup) {{
      if (body) body.innerHTML = '<div class="wv-lab-skel">'
        + ((data && data.message) || 'The Lab is unavailable right now.')
        + ' <button type="button" class="wv-lab-btn" onclick="wvLabData=null;wvLoadLab()">Try again</button></div>';
      return;
    }}
    // Opponent failed to load: never render the degenerate 50/50. Say so and
    // let the user retry instead of showing a placeholder that looks real.
    if (data.opponent && data.opponent.missing) {{
      if (body) body.innerHTML = '<div class="wv-lab-skel">'
        + 'The opposing lineup could not be loaded, so there is no matchup to simulate yet.'
        + ' <button type="button" class="wv-lab-btn" onclick="wvLabData=null;wvLoadLab()">Try again</button></div>';
      return;
    }}
    wvLabData = data;
    // Per-position injury onset rates ship in the payload (single table in
    // data_building/injury_rates.py); the JS fallback covers re-executed
    // scripts that never went through wvLoadLab (e.g. node harnesses).
    wvLabInjuryOnset = (data && data.injury_onset) || null;
    // Deep copy: the working lineup mutates on swaps, the payload stays pristine.
    // Fresh data invalidates open sheets and change summaries from the old one.
    wvLabOpenSlots = {{}};
    wvLabLastChanges = [];
    wvLabLastAction = '';
    wvLabLastNote = '';
    wvLabNoGain = {{optimize: false, upside: false}};
    wvLabSamples = null;
    wvLabSamplesBase = null;
    wvLabProfiles = {{}};
    wvLabEffCache = {{}};
    wvLabCurTotals = null;
    wvLabCurEffs = null;
    wvLabWhySlot = -1;
    wvLabBusy = false;
    wvLabLineup = JSON.parse(JSON.stringify(data.you.lineup));
    // Guests join the bench pool of every slot they are eligible for, so
    // swaps, Best Moves, and the shared-sample sim treat them like any
    // other bench option -- marked guest, never written anywhere.
    // Unavailable guests stay out; the Guests block shows their reason.
    (data.guests || []).forEach(function(g) {{
      if (!g || g.available === false) return;
      wvLabLineup.forEach(function(e) {{
        if (!wvLabSlotEligible(e, g.pos)) return;
        if (!e.bench) e.bench = [];
        if (wvLabBenchHas(e.bench, g.player_id)) return;
        if (e.player_id === g.player_id) return;
        wvLabBenchInsert(e.bench, JSON.parse(JSON.stringify(g)));
      }});
    }});
    var pids = [];
    wvLabLineup.forEach(function(e) {{
      pids.push(e.player_id);
      (e.bench || []).forEach(function(b) {{ if (pids.indexOf(b.player_id) < 0) pids.push(b.player_id); }});
    }});
    var seed = (Date.now() % 100000) | 0;
    wvLabBase = wvLabBuildBase(pids, WV_LAB_SIMS, seed);
    var opp = data.opponent || {{}};
    if (opp.live_points != null) {{
      // Live mode: every opposing starter is final, so the opponent total
      // is a known constant, not a distribution.
      wvLabOppDraws = new Float64Array(WV_LAB_SIMS);
      for (var ls = 0; ls < WV_LAB_SIMS; ls++) wvLabOppDraws[ls] = opp.live_points;
      wvLabOppStats = {{ median: opp.live_points, p10: opp.live_points, p90: opp.live_points }};
    }} else if (opp.mean > 0) {{
      var rand = wvLabRng(seed + 7);
      var sp = wvLabSkewParams(opp.mean, opp.std || 15, 2.0);
      wvLabOppDraws = new Float64Array(WV_LAB_SIMS);
      var arr = [];
      for (var s = 0; s < WV_LAB_SIMS; s++) {{
        var a = rand() + 1e-12, b = rand();
        var r = Math.sqrt(-2 * Math.log(a)), ang = 2 * Math.PI * b;
        var x = Math.max(0, sp.xi + sp.omega * (sp.delta * Math.abs(r * Math.cos(ang)) + sp.w2 * r * Math.sin(ang)));
        wvLabOppDraws[s] = x; arr.push(x);
      }}
      arr.sort(function(x, y) {{ return x - y; }});
      wvLabOppStats = {{ median: arr[WV_LAB_SIMS >> 1], p10: arr[(WV_LAB_SIMS * 0.1) | 0], p90: arr[(WV_LAB_SIMS * 0.9) | 0] }};
    }} else {{
      wvLabOppDraws = null; wvLabOppStats = null;
    }}
    wvLabResult = wvLabEvaluate(wvLabLineup);
    wvRenderLab();
  }}).catch(function() {{
    if (labSeq !== wvLabLoadSeq) return;
    clearTimeout(labFailsafe);
    wvLabLoading = false;
    if (body) body.innerHTML = '<div class="wv-lab-skel">The Lab is unavailable right now. '
      + '<button type="button" class="wv-lab-btn" onclick="wvLabData=null;wvLoadLab()">Try again</button></div>';
  }});
}}

function wvLabEsc(s) {{ return String(s == null ? '' : s).replace(/'/g, "\\'").replace(/</g, '&lt;'); }}

function wvLabRangeBar(e, si) {{
  // Live mode: a finished game locks the score; there is no range left.
  if (e.live && e.live.status === 'final' && e.live.points != null) {{
    return '<span class="wv-lab-locked">Final · ' + e.live.points + ' pts</span>';
  }}
  var PMAX = 34;
  function pct(x) {{ return Math.max(0, Math.min(100, x / PMAX * 100)); }}
  var l = pct(e.floor || 0), r = pct(e.ceiling || 0), d = pct(e.proj || 0);
  // Starter rows (si given) open the why panel on tap; bench option rows
  // stay plain (their tap already means "swap").
  var tap = (si != null);
  return '<span class="wv-lab-rangeline' + (tap ? ' tap' : '') + '"'
    + (tap ? ' onclick="event.stopPropagation();wvLabToggleWhy(' + si + ')" title="Why this range?"' : '')
    + '><span class="wv-lab-end"><em>MIN</em><span class="v">' + (e.floor || 0) + '</span></span>'
    + '<span class="wv-lab-range"><span class="fill" style="left:' + l + '%;width:' + Math.max(0, r - l) + '%"></span>'
    + '<span class="dot" style="left:' + d + '%"></span></span>'
    + '<span class="wv-lab-end"><em>MAX</em><span class="v">' + (e.ceiling || 0) + '</span></span></span>';
}}

// Meta-line usage stat: the season average of the position's key usage stat
// (QB snap %, RB touches, WR/TE targets), the same convention as the
// Start/Sit cards. Empty when the payload has no usage data for the player.
function wvLabUsageLabel(e) {{
  var avg = e.usage_avg;
  if (avg == null || !(avg > 0)) return '';
  if (e.usage_stat === 'snap_pct') return Math.round(avg) + '% snaps';
  if (e.usage_stat === 'touches') return avg.toFixed(1) + ' touches/g';
  if (e.usage_stat === 'targets') return avg.toFixed(1) + ' targets/g';
  return '';
}}

function wvLabPosCls(slot) {{
  var p = String(slot || '').toLowerCase();
  return (p === 'qb' || p === 'rb' || p === 'wr' || p === 'te' || p === 'flex' || p === 'k' || p === 'def') ? ' ' + p : '';
}}

function wvLabTags(e) {{
  return (e.tags || []).map(function(t) {{
    return '<span class="wv-lab-tag ' + wvLabEsc(t.kind) + '">' + wvLabEsc(t.label) + '</span>';
  }}).join('');
}}

// ── Best moves card ─────────────────────────────────────────────────────
// The top single swaps that raise win probability by at least a full
// point, best first (at most 3). Rendered only in the fresh state: once an
// action has run, the changes summary line takes over the same spot.
function wvLabBestMoves() {{
  var moves = [], si, bi;
  if (!wvLabLineup || !wvLabResult) return moves;
  for (si = 0; si < wvLabLineup.length; si++) {{
    var bench = wvLabLineup[si].bench || [];
    for (bi = 0; bi < bench.length; bi++) {{
      var d = wvLabSwapDelta(si, bench[bi]);
      if (Math.round(d * 100) >= 1) {{
        moves.push({{ si: si, bi: bi, out: wvLabLineup[si].name, inn: bench[bi].name, delta: d }});
      }}
    }}
  }}
  moves.sort(function(a, b) {{ return b.delta - a.delta; }});
  return moves.slice(0, 3);
}}

function wvLabRenderBestMoves() {{
  if (wvLabLastChanges.length || wvLabLastNote) return '';
  var moves = wvLabBestMoves();
  var head = '<div class="wv-lab-moves"><div class="wv-lab-cap">Best moves</div>';
  if (!moves.length) {{
    return head + '<div class="wv-lab-moves-none">Your lineup is already the best single-swap option. No bench swap improves your win probability.</div></div>';
  }}
  var before = Math.round(wvLabResult.winPct * 100);
  var rows = moves.map(function(m) {{
    var after = Math.round((wvLabResult.winPct + m.delta) * 100);
    return '<button type="button" class="wv-lab-move" onclick="wvLabSwap(' + m.si + ',' + m.bi + ')">'
      + '<span class="mv-names">' + wvLabEsc(m.inn) + ' in for ' + wvLabEsc(m.out) + '</span>'
      + '<span class="mv-win">Win ' + before + '% → ' + after + '%</span>'
      + '<span class="dl up">+' + Math.round(m.delta * 100) + '%</span></button>';
  }}).join('');
  return head + rows + '</div>';
}}

// ── Why panel ───────────────────────────────────────────────────────────
// Tapping a starter's range line opens a panel under the row explaining
// the range from fields the payload actually carries: matchup string,
// usage (season average), game-log spread, and correlation partners.
// Lines with no data behind them are omitted, never invented.
function wvLabPlayerName(pid) {{
  var i, j;
  var list = wvLabLineup || [];
  for (i = 0; i < list.length; i++) {{
    if (list[i].player_id === pid) return list[i].name;
    var bench = list[i].bench || [];
    for (j = 0; j < bench.length; j++) if (bench[j].player_id === pid) return bench[j].name;
  }}
  return null;
}}

function wvLabWhyHtml(e) {{
  var lines = [];
  if (e.matchup) lines.push('<div class="wl"><b>Matchup</b>' + wvLabEsc(e.matchup) + '</div>');
  var usage = wvLabUsageLabel(e);
  if (usage) lines.push('<div class="wl"><b>Usage</b>' + wvLabEsc(usage) + ' (season average)</div>');
  var pf = e.profile || {{}};
  if (pf.std != null) {{
    var spread = 'Std ' + pf.std;
    if (pf.dud_risk) spread += ' · dud risk ' + Math.round(pf.dud_risk * 100) + '%';
    lines.push('<div class="wl"><b>Spread</b>' + spread + '</div>');
  }}
  var corr = (wvLabData && wvLabData.corr) || {{}}, partners = [], key;
  for (key in corr) {{
    var parts = key.split(':');
    if (parts.length !== 2) continue;
    var other = parts[0] === e.player_id ? parts[1] : (parts[1] === e.player_id ? parts[0] : null);
    if (other) partners.push({{ pid: other, rho: corr[key] }});
  }}
  partners.sort(function(a, b) {{ return Math.abs(b.rho) - Math.abs(a.rho); }});
  if (partners.length) {{
    var names = [];
    for (var i = 0; i < Math.min(3, partners.length); i++) {{
      var nm = wvLabPlayerName(partners[i].pid);
      if (nm) names.push(wvLabEsc(nm) + ' (' + (partners[i].rho >= 0 ? '+' : '') + partners[i].rho.toFixed(2) + ')');
    }}
    if (names.length) lines.push('<div class="wl"><b>Correlation</b>' + names.join(', ') + '</div>');
  }}
  if (e.live && e.live.status === 'final') {{
    lines.push('<div class="wl"><b>Live</b>Final: scored ' + e.live.points + ' pts. Locked in the sim.</div>');
  }} else if (e.live && e.live.status === 'live') {{
    lines.push('<div class="wl"><b>Live</b>In progress' + (e.live.points != null ? ': ' + e.live.points + ' pts so far' : '') + '. Still simulated.</div>');
  }}
  if (!lines.length) lines.push('<div class="wl">No extra detail for this player this week.</div>');
  return lines.join('');
}}

// Pure class toggle (like wvLabToggleSlot): opening one panel closes any
// other, and nothing re-renders.
function wvLabToggleWhy(si) {{
  var el = document.querySelector('.wv-lab-slot[data-si="' + si + '"]');
  if (wvLabWhySlot === si) {{
    if (el && el.classList.contains('why-open')) el.classList.toggle('why-open');
    wvLabWhySlot = -1;
    return;
  }}
  if (wvLabWhySlot >= 0) {{
    var prev = document.querySelector('.wv-lab-slot[data-si="' + wvLabWhySlot + '"]');
    if (prev && prev.classList.contains('why-open')) prev.classList.toggle('why-open');
  }}
  wvLabWhySlot = si;
  if (el && !el.classList.contains('why-open')) el.classList.toggle('why-open');
}}

function wvLabRenderHero() {{
  var opp = wvLabData.opponent || {{}};
  var r = wvLabResult;
  var winPct = Math.round(r.winPct * 100);
  var oppName = wvLabEsc(opp.name || 'Opponent');
  var lbl = 'Win probability · ' + WV_LAB_SIMS.toLocaleString() + ' sims · vs ' + oppName;
  if (wvLabData.live) lbl = '<span class="wv-lab-live-badge">LIVE</span>' + lbl + ' · final scores locked';
  var tmin = Math.min(r.p10, wvLabOppStats ? wvLabOppStats.p10 : r.p10);
  var tmax = Math.max(r.p90, wvLabOppStats ? wvLabOppStats.p90 : r.p90);
  var pad = (tmax - tmin) * 0.08 || 10;
  tmin -= pad; tmax += pad;
  function band(p10, p90, med) {{
    function pct(x) {{ return Math.max(0, Math.min(100, (x - tmin) / (tmax - tmin) * 100)); }}
    return {{ l: pct(p10), w: Math.max(1, pct(p90) - pct(p10)), tick: pct(med) }};
  }}
  var yb = band(r.p10, r.p90, r.median);
  var ob = wvLabOppStats ? band(wvLabOppStats.p10, wvLabOppStats.p90, wvLabOppStats.median) : null;
  function ticks() {{
    var out = [], n = 4, i;
    for (i = 0; i <= n; i++) out.push('<span>' + Math.round(tmin + (tmax - tmin) * i / n) + '</span>');
    return out.join('');
  }}
  return '<div class="wv-lab-hero">'
    + '<div class="lbl">' + lbl + '</div>'
    + '<div class="wv-lab-winbar"><div class="you" style="width:' + winPct + '%">' + winPct + '%</div>'
    + '<div class="opp" style="width:' + (100 - winPct) + '%">' + (100 - winPct) + '%</div></div>'
    + '<div class="wv-lab-dist">'
    + '<div class="wv-lab-trow"><span class="who">You</span><div class="track">'
    + '<div class="fill" style="left:' + yb.l + '%;width:' + yb.w + '%"></div>'
    + '<div class="tick" style="left:calc(' + yb.tick + '% - 1px)"></div></div>'
    + '<span class="nums"><b>' + r.median.toFixed(1) + '</b> · ' + Math.round(r.p10) + '-' + Math.round(r.p90) + '</span></div>'
    + (ob ? '<div class="wv-lab-trow"><span class="who">Opp</span><div class="track">'
      + '<div class="fill o" style="left:' + ob.l + '%;width:' + ob.w + '%"></div>'
      + '<div class="tick" style="left:calc(' + ob.tick + '% - 1px)"></div></div>'
      + '<span class="nums"><b>' + wvLabOppStats.median.toFixed(1) + '</b> · ' + Math.round(wvLabOppStats.p10) + '-' + Math.round(wvLabOppStats.p90) + '</span></div>' : '')
    + '</div><div class="wv-lab-scale">' + ticks() + '</div>'
    + '<div class="wv-lab-modes">'
    + wvLabActionButtons()
    + '</div></div>';
}}

// Optimize / Chase upside buttons. When an action proves the lineup already
// optimal (no improving swap / no ceiling gain), its button stays disabled
// until the next lineup change, so a repeat tap is not a dead click.
function wvLabActionButtons() {{
  if (wvLabBusy) {{
    return '<button type="button" class="wv-lab-btn" disabled>Chase upside</button>'
      + '<button type="button" class="wv-lab-btn primary" disabled>Optimizing...</button>';
  }}
  var chaseDis = wvLabNoGain.upside ? ' disabled title="Already your highest-ceiling lineup"' : '';
  var optDis = wvLabNoGain.optimize ? ' disabled title="Already optimized"' : '';
  var optLbl = wvLabNoGain.optimize ? 'Lineup optimized' : 'Optimize lineup';
  return '<button type="button" class="wv-lab-btn" onclick="wvLabChaseUpsideAsync()"' + chaseDis + '>Chase upside</button>'
    + '<button type="button" class="wv-lab-btn primary" onclick="wvLabOptimizeAsync()"' + optDis + '>' + optLbl + '</button>';
}}

function wvLabRenderSlots() {{
  var i;
  var changed = {{}};
  for (i = 0; i < (wvLabLastChanges || []).length; i++) changed[wvLabLastChanges[i].si] = true;
  return wvLabLineup.map(function(e, si) {{
    var usage = wvLabUsageLabel(e);
    var bench = (e.bench || []).slice();
    bench.forEach(function(b) {{ b._d = wvLabSwapDelta(si, b); }});
    bench.sort(function(a, b) {{ return b._d - a._d; }});
    var best = null;
    for (i = 0; i < bench.length; i++) {{
      if (bench[i]._d > 0 && (best === null || bench[i]._d > best)) best = bench[i]._d;
    }}
    var sheet = '';
    if (bench.length) {{
      var cap = 'bench · win% change';
      sheet = '<div class="wv-lab-sheet"><div class="wv-lab-cap">' + cap + '</div>' + bench.map(function(b, bi) {{
        var inner;
        var d = Math.round(b._d * 100);
        inner = '<span class="dl ' + (d >= 0 ? 'up' : 'dn') + '">' + (d >= 0 ? '+' : '') + d + '%</span>';
        var isBest = best !== null && b._d === best;
        return '<button type="button" class="wv-lab-opt' + (isBest ? ' best' : '') + '"'
          + ' onclick="event.stopPropagation();wvLabSwap(' + si + ',' + wvLabLineup[si].bench.indexOf(b) + ')">'
          + '<span class="l1"><span>' + wvLabEsc(b.name) + '</span>' + (b.guest ? '<span class="wv-lab-guest-chip">GUEST</span>' : '') + inner + '</span>'
          + '<span class="l2"><span>' + (b.proj || 0).toFixed(1) + ' proj' + (b.matchup ? ' · ' + wvLabEsc(b.matchup) : '') + '</span>'
          + wvLabRangeBar(b) + '</span></button>';
      }}).join('') + '</div>';
    }}
    var slotCls = 'wv-lab-slot' + (wvLabOpenSlots[si] ? ' open' : '')
      + (changed[si] ? ' wv-lab-changed' : '')
      + (wvLabWhySlot === si ? ' why-open' : '');
    var isFinal = e.live && e.live.status === 'final' && e.live.points != null;
    var isLive = e.live && e.live.status === 'live';
    var liveChip = isFinal ? '<span class="wv-lab-live-chip final">FINAL</span>'
      : (isLive ? '<span class="wv-lab-live-chip">LIVE</span>' : '');
    var projHtml = isFinal
      ? '<span class="wv-lab-proj"><span class="n">' + e.live.points + '</span><span class="l">FINAL</span></span>'
      : '<span class="wv-lab-proj"><span class="n">' + (e.proj || 0).toFixed(1) + '</span><span class="l">PROJ</span></span>';
    return '<div class="' + slotCls + '" data-si="' + si + '">'
      + '<button type="button" class="wv-lab-row" onclick="wvLabToggleSlot(' + si + ')">'
      + '<span class="wv-lab-pos' + wvLabPosCls(e.slot || e.pos) + '">' + wvLabEsc(e.slot || e.pos) + '</span>'
      + '<span class="wv-lab-main">'
      + '<span class="wv-lab-line1"><span class="wv-lab-name">' + wvLabEsc(e.name) + '</span>' + (e.guest ? '<span class="wv-lab-guest-chip">GUEST · ' + wvLabEsc(e.owner_label || 'Free Agent') + '</span>' : '') + liveChip + '</span>'
      + '<span class="wv-lab-line2"><span class="wv-lab-meta">'
      + (usage ? '<span>' + usage + '</span>' : '')
      + (e.matchup ? '<span>' + wvLabEsc(e.matchup) + '</span>' : '')
      + wvLabTags(e) + '</span>'
      + wvLabRangeBar(e, si)
      + '</span></span>'
      + projHtml
      + (bench.length ? '<span class="wv-lab-chev">›</span>' : '<span class="wv-lab-chev" style="visibility:hidden">›</span>')
      + '</button>' + sheet
      + '<div class="wv-lab-why">' + wvLabWhyHtml(e) + '</div></div>';
  }}).join('');
}}

// Guests summary above the lineup: who was added, whose he is, and either
// that he is live in the bench pools or the explicit reason he is not.
function wvLabRenderGuests() {{
  var guests = (wvLabData && wvLabData.guests) || [];
  if (!guests.length) return '';
  var rows = guests.map(function(g) {{
    var note = g.available === false
      ? wvLabEsc(g.unavailable_reason || 'Unavailable')
      : (g.proj || 0).toFixed(1) + ' proj · in the bench pools below';
    return '<div class="wv-lab-guest-row"><span><b>' + wvLabEsc(g.name) + '</b>'
      + ' <span style="color:var(--text-muted)">' + wvLabEsc(g.pos || '') + '</span></span>'
      + '<span class="wv-lab-guest-owner" style="color:var(--text-muted);font-size:13px">' + wvLabEsc(g.owner_label || 'Free Agent') + '</span>'
      + '<span class="wv-lab-guest-note">' + note + '</span></div>';
  }}).join('');
  return '<div class="wv-lab-guests"><div class="wv-lab-guests-title">Guests (hypothetical)</div>' + rows + '</div>';
}}

function wvRenderLab() {{
  var body = document.getElementById('wvLabBody');
  if (!body || !wvLabData) return;
  // Preserve scroll and expanded sheets across re-renders: a swap, optimize,
  // or chase-upside action must never visibly repaint the section or collapse
  // what the user had open.
  var sy = 0;
  try {{ sy = window.pageYOffset || (document.documentElement && document.documentElement.scrollTop) || 0; }} catch (_) {{}}
  var html = wvLabRenderHero()
    + wvLabRenderBestMoves()
    + wvLabRenderGuests()
    + '<div class="wv-section-title" style="margin-top:4px">Your lineup</div>'
    + '<div style="font-size:13px;color:var(--text-muted);margin:-6px 0 8px">tap a starter to swap · tap the range for the why</div>'
    + wvLabChangesLine()
    + wvLabRenderSlots()
    + '<p class="wv-lab-fine">' + WV_LAB_SIMS.toLocaleString()
    + ' simulations per lineup. Ranges centered on start/sit projections, spread from season game logs.</p>';
  body.innerHTML = html;
  try {{ if (window.scrollTo) window.scrollTo(0, sy); }} catch (_) {{}}
}}

// One-line summary of the last action above the lineup: the swaps it made,
// or a one-off note (e.g. Chase upside finding nothing to change).
function wvLabChangesLine() {{
  if (wvLabLastNote) {{
    return '<div class="wv-lab-changes">' + wvLabEsc(wvLabLastNote) + '</div>';
  }}
  if (!wvLabLastChanges || !wvLabLastChanges.length) return '';
  var n = wvLabLastChanges.length, parts = [], i;
  for (i = 0; i < n; i++) {{
    parts.push(wvLabEsc(wvLabLastChanges[i].inn) + ' in for ' + wvLabEsc(wvLabLastChanges[i].out));
  }}
  var prefix = wvLabLastAction === 'upside' ? 'Chased upside: ' : '';
  return '<div class="wv-lab-changes">' + prefix + n + (n === 1 ? ' swap: ' : ' swaps: ')
    + parts.join(', ') + '</div>';
}}

function wvLabToggleSlot(si) {{
  var el = document.querySelector('.wv-lab-slot[data-si="' + si + '"]');
  if (el) {{
    // Pure class toggle: no re-render, so nothing repaints or jumps.
    var open = el.classList.toggle('open');
    if (open) wvLabOpenSlots[si] = true; else delete wvLabOpenSlots[si];
  }}
}}

// Bench-shaped copy of a starter entry: what a demoted starter becomes.
function wvLabBenchEntry(e) {{
  return {{ player_id: e.player_id, name: e.name, pos: e.pos, slot: 'BN',
    proj: e.proj, floor: e.floor, ceiling: e.ceiling,
    matchup: e.matchup, tags: e.tags, profile: e.profile,
    usage_stat: e.usage_stat, usage_avg: e.usage_avg, live: e.live,
    guest: e.guest || undefined, owner_label: e.owner_label || undefined }};
}}

// True when a player of the given position may sit on the slot's bench.
// A missing eligibility list means unrestricted (legacy payloads); an
// explicitly empty list means nothing qualifies, so a starter the builder
// could not seat never suggests illegal swaps (matches the payload builder).
function wvLabSlotEligible(slotEntry, pos) {{
  var el = slotEntry.eligible;
  if (!el) return true;
  return el.indexOf(pos) >= 0;
}}

function wvLabBenchHas(bench, pid) {{
  for (var i = 0; i < bench.length; i++) if (bench[i].player_id === pid) return true;
  return false;
}}

// Insert keeping the payload's projection-desc bench order.
function wvLabBenchInsert(bench, entry) {{
  var i = 0;
  while (i < bench.length && (bench[i].proj || 0) >= (entry.proj || 0)) i++;
  bench.splice(i, 0, entry);
}}

// Promote bench[bi] of slot si into the starting lineup. One player, one
// start: the promoted player is pulled from every other slot's bench (the
// same bench arm can no longer start twice), and the demoted starter takes
// a bench seat in each slot they are eligible for. Returns the change
// record {{si, out, inn}}; callers re-render once.
function wvLabApplySwap(si, bi) {{
  var slot = wvLabLineup[si];
  var b = (slot.bench || [])[bi];
  var outName = slot.name, inName = b.name, pid = b.player_id;
  var i, k;
  for (i = 0; i < wvLabLineup.length; i++) {{
    if (i === si) continue;
    var ob = wvLabLineup[i].bench || [];
    var kept = [];
    for (k = 0; k < ob.length; k++) if (ob[k].player_id !== pid) kept.push(ob[k]);
    var demoted = wvLabBenchEntry(slot);
    if (wvLabSlotEligible(wvLabLineup[i], demoted.pos) && !wvLabBenchHas(kept, demoted.player_id)) {{
      wvLabBenchInsert(kept, demoted);
    }}
    wvLabLineup[i].bench = kept;
  }}
  var sb = (slot.bench || []).slice();
  sb[bi] = wvLabBenchEntry(slot);
  var nb = {{ player_id: b.player_id, name: b.name, pos: b.pos, slot: slot.slot,
    proj: b.proj, floor: b.floor, ceiling: b.ceiling,
    matchup: b.matchup, tags: b.tags, profile: b.profile,
    usage_stat: b.usage_stat, usage_avg: b.usage_avg, live: b.live,
    guest: b.guest || undefined, owner_label: b.owner_label || undefined,
    eligible: slot.eligible, bench: sb }};
  wvLabLineup[si] = nb;
  return {{si: si, out: outName, inn: inName}};
}}

// A lineup change clears both sticky no-gain states.
function wvLabClearNoGain() {{
  wvLabNoGain.optimize = false;
  wvLabNoGain.upside = false;
}}

// Ease the first changed row into view. An instant jump is disorienting
// right after the section deliberately preserves scroll across re-renders;
// smooth motion (or none under prefers-reduced-motion) keeps the user's
// place while still revealing the change.
function wvLabScrollChangedIntoView(si) {{
  var first = document.querySelector('.wv-lab-slot[data-si="' + si + '"]');
  if (!first || !first.scrollIntoView) return;
  var smooth = true;
  try {{ smooth = !window.matchMedia('(prefers-reduced-motion: reduce)').matches; }} catch (_) {{}}
  try {{ first.scrollIntoView({{block: 'nearest', behavior: smooth ? 'smooth' : 'auto'}}); }} catch (_) {{}}
}}

function wvLabSwap(si, bi) {{
  var change = wvLabApplySwap(si, bi);
  wvLabResult = wvLabEvaluate(wvLabLineup);
  wvLabLastAction = 'swap';
  wvLabLastNote = '';
  wvLabClearNoGain();
  wvLabLastChanges = [change];
  wvLabOpenSlots[si] = true;  // keep the swapped slot expanded through the render
  wvRenderLab();
}}

// Collapse repeated swaps of one slot into a single record: the player who
// started there originally out, the final starter in. A slot that ends where
// it began drops out entirely, so a summary never names an intermediate
// player as a starter or the same player as starting twice.
function wvLabCoalesceChanges(changes) {{
  var bySi = {{}}, order = [], i, out = [];
  for (i = 0; i < changes.length; i++) {{
    var c = changes[i];
    if (!bySi[c.si]) {{ bySi[c.si] = {{si: c.si, out: c.out, inn: c.inn}}; order.push(c.si); }}
    else bySi[c.si].inn = c.inn;
  }}
  for (i = 0; i < order.length; i++) {{
    var r = bySi[order[i]];
    if (r.inn !== r.out) out.push(r);
  }}
  out.sort(function(a, b) {{ return a.si - b.si; }});
  return out;
}}

// Chase upside: greedily apply the largest NET gain until none remains.
// Net gain = ceiling gained minus projection given up: a swap must add
// more upside than it costs in expected points, so a volatile dart-throw
// can't displace a steadier, better-projected starter on ceiling alone.
// Every swap re-seats the demoted starter on the other slots' benches,
// so gains are re-scanned after each swap; a bench player can only be
// promoted once because wvLabApplySwap pulls them from every other
// bench. The net score strictly rises with each swap, so the loop
// terminates; one wvLabEvaluate at the end refreshes the hero.
function wvLabChaseUpside() {{
  var changes = [], guard = 0, si, bi;
  var best = null;
  while (guard++ < 64) {{
    best = null;
    for (si = 0; si < wvLabLineup.length; si++) {{
      var starter = wvLabLineup[si];
      var bench = starter.bench || [];
      for (bi = 0; bi < bench.length; bi++) {{
        var projCost = Math.max(0, (starter.proj || 0) - (bench[bi].proj || 0));
        var gain = ((bench[bi].ceiling || 0) - (starter.ceiling || 0)) - projCost;
        if (gain > 0.05 && (!best || gain > best.gain)) best = {{ si: si, bi: bi, gain: gain }};
      }}
    }}
    if (!best) break;
    changes.push(wvLabApplySwap(best.si, best.bi));
  }}
  wvLabLastAction = 'upside';
  wvLabLastNote = '';
  if (!changes.length) {{
    // No ceiling gains anywhere: say so and park the button until the lineup
    // changes, instead of a dead-feeling second click.
    wvLabLastNote = 'Already your highest-ceiling lineup.';
    wvLabNoGain.upside = true;
    wvLabLastChanges = [];
    wvRenderLab();
    return;
  }}
  wvLabClearNoGain();
  if (best === null) wvLabNoGain.upside = true;  // loop ended: no gains remain
  wvLabResult = wvLabEvaluate(wvLabLineup);
  wvLabLastChanges = wvLabCoalesceChanges(changes);
  for (var ci = 0; ci < wvLabLastChanges.length; ci++) wvLabOpenSlots[wvLabLastChanges[ci].si] = true;
  wvRenderLab();
  // Ease the first changed row into view so the result is unmistakable.
  if (wvLabLastChanges.length) wvLabScrollChangedIntoView(wvLabLastChanges[0].si);
}}

// One greedy Optimize round: the single best improving swap against the
// current baseline, or null when no swap improves win probability.
function wvLabOptimizeScan() {{
  var best = null, si, bi;
  for (si = 0; si < wvLabLineup.length; si++) {{
    var bench = wvLabLineup[si].bench || [];
    for (bi = 0; bi < bench.length; bi++) {{
      var d = wvLabSwapDelta(si, bench[bi]);
      if (d > 0.001 && (!best || d > best.d)) best = {{ si: si, bi: bi, d: d }};
    }}
  }}
  return best;
}}

// Shared Optimize bookkeeping once the greedy rounds are done: noMore is
// true when the last scan found nothing (the lineup is optimal).
function wvLabFinishOptimize(changes, noMore) {{
  var ci;
  wvLabLastAction = 'optimize';
  wvLabLastNote = '';
  if (!changes.length) {{
    // Already optimal: say so and park the button until the lineup changes,
    // instead of a dead-feeling second click.
    wvLabLastNote = 'Already optimized. No swaps improve your win probability.';
    wvLabNoGain.optimize = true;
    wvLabLastChanges = [];
    wvRenderLab();
    return;
  }}
  wvLabClearNoGain();
  if (noMore) wvLabNoGain.optimize = true;  // loop ended: lineup is optimal
  wvLabLastChanges = wvLabCoalesceChanges(changes);
  for (ci = 0; ci < wvLabLastChanges.length; ci++) wvLabOpenSlots[wvLabLastChanges[ci].si] = true;
  wvRenderLab();
  // Ease the first changed row into view so the result of Optimize is
  // unmistakable.
  if (wvLabLastChanges.length) wvLabScrollChangedIntoView(wvLabLastChanges[0].si);
}}

function wvLabOptimize() {{
  var state = {{ changes: [], rounds: 0, lastNull: false }};
  while (state.rounds++ < 12) {{
    var best = wvLabOptimizeScan();
    if (!best) {{ state.lastNull = true; break; }}
    // apply without re-render until the end
    state.changes.push(wvLabApplySwap(best.si, best.bi));
    wvLabResult = wvLabEvaluate(wvLabLineup);  // re-baseline for the next pick
  }}
  wvLabFinishOptimize(state.changes, state.lastNull);
}}

// Chunked-async Optimize: one greedy round per tick so the page stays
// responsive and the busy button state paints between rounds. Same scan,
// same bookkeeping, same result as wvLabOptimize.
function wvLabOptimizeAsync() {{
  if (wvLabBusy) return;
  wvLabBusy = true;
  wvRenderLab();
  var state = {{ changes: [], rounds: 0, lastNull: false }};
  function step() {{
    if (state.rounds++ < 12) {{
      var best = wvLabOptimizeScan();
      if (best) {{
        state.changes.push(wvLabApplySwap(best.si, best.bi));
        wvLabResult = wvLabEvaluate(wvLabLineup);
        setTimeout(step, 0);
        return;
      }}
      state.lastNull = true;
    }}
    wvLabBusy = false;
    wvLabFinishOptimize(state.changes, state.lastNull);
  }}
  setTimeout(step, 0);
}}

// Chase upside scans only ceiling numbers (no sims), so it stays
// synchronous; the async wrapper just lets the busy state paint first.
function wvLabChaseUpsideAsync() {{
  if (wvLabBusy) return;
  wvLabBusy = true;
  wvRenderLab();
  setTimeout(function() {{
    wvLabBusy = false;
    wvLabChaseUpside();
  }}, 0);
}}


if (!window.__brctx) window.__brctx = {{}};
if (!window.__brctx.leagueId) window.__brctx.leagueId = WV_LEAGUE_ID;

function wvLeaguePath(suffix) {{
  return '/' + WV_PLATFORM + '/' + WV_SEASON + '/' + WV_LEAGUE_ID + suffix;
}}

// ── Link-your-team banner ───────────────────────────────────────────────────
// Shown whenever ?rid= didn't resolve to a roster (missing or stale), so the
// generic ranks below are never mistaken for personalized ones. Dismissal is
// remembered per league; linking your team hides it for good.
function wvLinkBannerDismissed() {{
  try {{ return localStorage.getItem('wv_link_banner_dismissed:' + WV_LEAGUE_ID) === '1'; }} catch (_) {{ return false; }}
}}
function wvRenderLinkBanner(personalized) {{
  const el = document.getElementById('wvLinkBanner');
  if (!el) return;
  el.hidden = personalized === true || wvLinkBannerDismissed();
}}
function wvDismissLinkBanner() {{
  const lsKey = 'wv_link_banner_dismissed:' + WV_LEAGUE_ID;
  try {{ localStorage.setItem(lsKey, '1'); }} catch (_) {{}}
  const el = document.getElementById('wvLinkBanner');
  if (el) el.hidden = true;
  if (typeof window.brUndoToast === 'function') {{
    window.brUndoToast('Banner dismissed.', function() {{
      try {{ localStorage.removeItem(lsKey); }} catch (_) {{}}
      const b = document.getElementById('wvLinkBanner');
      if (b) b.hidden = false;
    }});
  }}
}}
function wvLinkTeam() {{
  // Same identify flow the dashboard's "Link my team" uses (the link modal's
  // team picker / username lookup); it reloads the page on success, which
  // re-runs wvLoad with the new _viewerRid.
  if (window.linkMyTeam) {{ window.linkMyTeam(WV_PLATFORM, WV_LEAGUE_ID, WV_SEASON); }}
  else if (window.openLinkModal) {{ window.openLinkModal(); }}
  else {{ window.location.href = wvLeaguePath('/teams'); }}
}}

// K / D/ST pills are only meaningful when the league starts those positions.
// Either source (start-sit requirements, waiver-candidates league flags) can
// reveal them; nothing re-hides a pill the other source showed.
function wvSyncKdPills() {{
  document.querySelectorAll('.wv-pos-btn[data-pos="K"]').forEach(b => {{ b.hidden = !wvUsesK; }});
  document.querySelectorAll('.wv-pos-btn[data-pos="DEF"]').forEach(b => {{ b.hidden = !wvUsesDef; }});
}}

function wvSetTab(tab) {{
  const isWaivers = tab === 'waivers';
  const ss = document.getElementById('wvSectionStartSit');
  const ssTab = document.getElementById('wvTabStartSit');
  document.getElementById('wvSectionWaivers').classList.toggle('wv-tab-active', isWaivers);
  if (ss) ss.classList.toggle('wv-tab-active', !isWaivers);
  document.getElementById('wvTabWaivers').classList.toggle('active', isWaivers);
  if (ssTab) ssTab.classList.toggle('active', !isWaivers);
  // Lazy-load Start/Sit when the tab is first opened (skipped on init if hidden).
  if (!isWaivers && !wvStartSitLoaded) {{
    wvLoadStartSit();
  }}
}}

function wvSetPos(pos) {{
  // No ALL pill: no pill selected means every position shows, and
  // tapping the active pill again clears it back to ALL.
  if (pos === wvCurrentPos) pos = 'ALL';
  wvCurrentPos = pos;
  document.querySelectorAll('.wv-pos-btn').forEach(b => {{
    const key = b.getAttribute('data-pos') || b.textContent;
    b.classList.toggle('active', key === pos);
  }});
  // Every position is ranked server-side (see wvLoadCandidates), so any
  // position change refetches; the old client-side filter could only
  // show positions that survived the shared list's global top-30 cut.
  wvLoadCandidates();
  wvRenderStartSit();
  wvRenderTrending(wvTrendingData);
  wvRenderBigGames(wvBigGamesData);
}}

function wvToggleFaab(show) {{
  wvShowFaab = !!show;
  wvFaabPreferenceSet = true;
  wvRenderWaivers();
}}

// #2: switch recommendation horizon and re-fetch (the server re-weights the
// ranking so the list meaningfully reflects the choice).
function wvSetHorizon(h) {{
  if (h === wvHorizon) return;
  wvHorizon = h;
  document.querySelectorAll('.wv-horizon-btn').forEach(b => {{
    b.classList.toggle('active', b.getAttribute('data-h') === h);
  }});
  wvLoadCandidates();
}}

// ── Matchup chip helper ───────────────────────────────────────────────────────
function wvMuChip(rank, total) {{
  if (!rank || !total) return '';
  const pct = rank / total;
  if (pct <= 0.25) return `<span class="wv-mu wv-mu-easy">#${{rank}} easiest</span>`;
  if (pct <= 0.50) return `<span class="wv-mu wv-mu-ok">#${{rank}} favorable</span>`;
  if (pct <= 0.75) return `<span class="wv-mu wv-mu-avg">#${{rank}} tough</span>`;
  return `<span class="wv-mu wv-mu-hard">#${{rank}} hardest</span>`;
}}

function wvMuClass(rank, total) {{
  if (!rank || !total) return '';
  const pct = rank / total;
  if (pct <= 0.25) return 'wv-compare-win';
  if (pct <= 0.75) return '';
  return 'wv-compare-lose';
}}

// ── Injury badge ──────────────────────────────────────────────────────────────
function wvInjBadge(inj) {{
  if (!inj) return '';
  const u = inj.toUpperCase();
  // Healthy is not an injury flag: the API carries Sleeper's "Active"
  // status on every healthy player, and the fall-through below wore it
  // as an amber pill next to every name (2026-12-09).
  if (['ACTIVE', 'ACT', 'HEALTHY'].includes(u)) return '';
  if (['IR','OUT','PUP','SUSP'].includes(u)) return `<span class="wv-inj-out">${{u}}</span>`;
  if (['DOUBTFUL','D'].includes(u))          return `<span class="wv-inj-d">D</span>`;
  if (['QUESTIONABLE','Q','GTD'].includes(u)) return `<span class="wv-inj-q">Q</span>`;
  return `<span class="wv-inj-q">${{inj}}</span>`;
}}

// Venue / weather chip: live weather when available, else the static dome/cold
// venue tag. Rendered separately so it can sit after the matchup chip.
function wvVenueChip(p) {{
  const env = p.weather || p.game_env;
  if (!env) return '';
  const lbl = p.weather ? 'Weather' : 'Venue';
  const note = (env.note || '').replace(/"/g, '&quot;');
  return '<div class="wv-ss-stat"><span class="wv-ss-stat-lbl">' + lbl + '</span>' +
         '<span class="wv-ss-env wv-ss-env-' + env.kind + '" title="' + note + '">' +
         env.label + '</span></div>';
}}

// Backup / third-string QB signal: the team's effective starter is the QB2 or
// deeper on the Sleeper depth chart. Rendered in the card header so it reads
// without expanding the row; the tooltip names the actual starter.
function wvQbChip(p) {{
  const q = p.qb_situation;
  if (!q || !q.label) return '';
  const note = (q.note || '').replace(/"/g, '&quot;');
  return '<span class="wv-ss-qb wv-ss-qb-' + q.kind + '" title="' + note + '">' +
         q.label + '</span>';
}}

// Free news signal chip (ESPN injuries + Sleeper practice report): the top
// availability signal for the player's own week, next to the QB chip.
// Signal-only - it explains risk, it is not part of the start/sit score.
// The tooltip carries the detail plus the labelled play probability when
// one applies.
function wvNewsChip(p) {{
  const s = p.news_signal;
  if (!s || !s.label) return '';
  const tone = s.kind === 'unavailable' || s.kind === 'doubtful' ? 'bad'
    : s.kind === 'practice' && /^Limited/.test(s.label) ? 'info'
    : 'warn';
  let note = (s.note || '');
  if (s.play_probability != null && s.play_probability > 0 && s.play_probability < 1) {{
    note += ' Play probability ~' + Math.round(s.play_probability * 100) + '% (heuristic).';
  }}
  note = note.replace(/"/g, '&quot;');
  return '<span class="wv-ss-news wv-ss-news-' + tone + '" title="' + note + '">' +
         s.label + '</span>';
}}

// Starting-role chip (Wave 2 situation layer): the player's own role
// state this week - promoted into a starting job, benched, or returning.
// Display-only like the QB/news chips; the tooltip carries the state's
// reason from the server ("Starting for BAL: Lamar Jackson on IR").
function wvRoleChip(p) {{
  const r = p.role_situation;
  if (!r || !r.label) return '';
  const note = (r.note || '').replace(/"/g, '&quot;');
  return '<span class="wv-ss-news wv-ss-news-info" title="' + note + '">' +
         r.label + '</span>';
}}

// Vegas implied team total chip.
function wvVegasChip(p) {{
  if (p.implied_total == null) return '';
  const it = p.implied_total;
  const k = it >= 26 ? 'high' : (it <= 18 ? 'low' : 'mid');
  return '<div class="wv-ss-stat"><span class="wv-ss-stat-lbl">Vegas</span>' +
         '<span class="wv-ss-total wv-ss-total-' + k + '" title="Implied team total (Vegas)">' +
         it + ' implied</span></div>';
}}

// Weekly consistency chips: floor-ceiling range + boom/bust profile label.
function wvConsistencyChips(p) {{
  const c = p.consistency;
  if (!c || c.small_sample) return '';
  const k = c.label === 'Steady' ? 'steady'
          : c.label === 'Volatile' ? 'volatile'
          : c.label === 'Boom or bust' ? 'boombust' : 'balanced';
  const yr = c.season ? '<sup class="wv-yr" title="from the ' + c.season + ' season">’' + String(c.season).slice(-2) + '</sup>' : '';
  const tip = 'Consistency ' + c.consistency + '/100 · boom ' +
              Math.round(c.boom_rate * 100) + '% · bust ' +
              Math.round(c.bust_rate * 100) + '% (' + c.games + ' g' +
              (c.season ? ', ' + c.season : '') + ')';
  return '<div class="wv-ss-stat"><span class="wv-ss-stat-lbl">Floor–Ceil</span>' +
         '<span class="wv-ss-stat-val muted">' + c.floor + '–' + c.ceiling + yr + '</span></div>' +
         '<div class="wv-ss-stat"><span class="wv-ss-stat-lbl">Profile</span>' +
         '<span class="wv-ss-cons wv-ss-cons-' + k + '" title="' + tip + '">' + c.label + '</span></div>';
}}

// ── Opp plays faced (pace / possession context) ──────────────────────────────
// One tappable stat: the offensive plays this player's OPPONENT defense faces
// per game. The headline is the season average with a "x above/below NFL
// average" sub; tapping reveals the season/last-4 splits, sample size, and the
// opponent's own offensive possession, kept collapsed so the card stays lean.
// Deliberately neutral (no start/sit implication) -- pace is context only.
function wvPlaysRow(lbl, val) {{
  return '<div class="wv-ss-plays-detail-row">' +
         '<span class="wv-ss-plays-detail-lbl">' + lbl + '</span>' +
         '<span class="wv-ss-plays-detail-val">' + val + '</span></div>';
}}
function wvPlaysFacedChip(pv) {{
  if (!pv || pv.plays_faced_pg == null) return '';
  const faced = pv.plays_faced_pg;
  let sub = '';
  if (pv.vs_avg != null) {{
    const a = Math.abs(pv.vs_avg).toFixed(1);
    sub = pv.vs_avg > 0 ? (a + ' above NFL average')
        : (pv.vs_avg < 0 ? (a + ' below NFL average') : 'at NFL average');
  }}
  const rows = [wvPlaysRow('Season average', faced + '/gm')];
  if (pv.plays_faced_l4_pg != null) rows.push(wvPlaysRow('Last 4 games', pv.plays_faced_l4_pg + '/gm'));
  if (pv.games != null) rows.push(wvPlaysRow('Sample', pv.games + (pv.games === 1 ? ' game' : ' games')));
  if (pv.off_plays_pg != null) rows.push(wvPlaysRow('Opp off. possession', pv.off_plays_pg + ' plays/gm'));
  const detail = '<div class="wv-ss-plays-detail">' + rows.join('') + '</div>';
  const tip = 'Offensive plays this opponent&#39;s defense faces per game (pace/possession). Context only, not part of the start/sit score.';
  return '<div class="wv-ss-stat"><span class="wv-ss-stat-lbl">Opp plays faced</span>' +
         '<span class="wv-ss-stat-val wv-ss-plays-btn" role="button" tabindex="0" ' +
         'aria-expanded="false" title="' + tip + '" ' +
         'onclick="wvTogglePlays(this)" onkeydown="wvPlaysKey(event,this)">' +
         faced + '/gm<span class="wv-ss-plays-caret" aria-hidden="true">&#9662;</span></span>' +
         (sub ? '<span class="wv-ss-plays-sub">' + sub + '</span>' : '') +
         '</div>' + detail;
}}
function wvTogglePlays(el) {{
  const wrap = el.closest('.wv-ss-stats');
  if (!wrap) return;
  const d = wrap.querySelector('.wv-ss-plays-detail');
  if (!d) return;
  const open = d.classList.toggle('open');
  el.setAttribute('aria-expanded', open ? 'true' : 'false');
}}
function wvPlaysKey(e, el) {{
  if (e.key === 'Enter' || e.key === ' ') {{ e.preventDefault(); wvTogglePlays(el); }}
}}

// Compose the start/sit stats row in three groups, most-decisive first, with a
// thin divider between groups:
//   1. Output      - what to expect  (Proj PPG, L4 PPG)
//   2. Reliability - can I trust it   (Floor-Ceil, Profile, Usage)
//   3. The spot    - this week's game (Opp, Matchup, Vegas, Venue)
// 'Def vs pos' is folded into the Matchup chip's tooltip to keep the row lean.
function wvStatsRow(p) {{
  const chip = (lbl, val, cls) =>
    '<div class="wv-ss-stat"><span class="wv-ss-stat-lbl">' + lbl + '</span>' +
    '<span class="wv-ss-stat-val ' + (cls || '') + '">' + val + '</span></div>';

  // Proj PPG is pulled out of the strip and rendered as the card's hero number
  // (see the card template), so it is intentionally not pushed here.
  const g1 = [];
  if (p.last4_ppg > 0) g1.push(chip('L4 PPG', p.last4_ppg));
  if (p.value > 0)      g1.push(chip('Value', Math.round(p.value)));
  if (p.market_signal) {{
    const d = p.market_signal.delta;
    const cls = d > 0 ? 'signal-positive' : (d < 0 ? 'signal-negative' : 'muted');
    g1.push(chip('Market vs Projection', (d > 0 ? '+' : '') + d.toFixed(1), cls));
    g1.push('<span class="chip chip--sm chip--neutral" title="Market Confidence ' +
      Math.round(p.market_signal.confidence * 100) + '%">' + p.market_signal.label + '</span>');
  }}

  const g2 = [wvConsistencyChips(p)];
  if (p.usage_delta != null && Math.abs(p.usage_delta) >= 1) {{
    const upU = p.usage_delta > 0;
    const lblU = p.usage_stat === 'snap_pct' ? 'snap%' : (p.usage_stat === 'touches' ? 'touches' : 'targets');
    g2.push('<div class="wv-ss-stat"><span class="wv-ss-stat-lbl">Usage</span><span class="wv-ss-stat-val" style="color:' +
            (upU ? 'var(--win)' : 'var(--loss)') + '" title="Last-3-week ' + lblU + ' vs season avg">' +
            (upU ? '&#9650;' : '&#9660;') + ' ' + (upU ? '+' : '') + p.usage_delta + '</span></div>');
  }}

  const g3 = [];
  if (p.opponent) g3.push(chip('Opp', p.opponent, 'muted'));
  const mu = !p.on_bye ? wvMuChip(p.def_rank, p.def_total) : '';
  if (mu) {{
    const dtip = p.fpts_against > 0
      ? ' · ' + p.fpts_against + ' pts/gm allowed to ' + (p.position || 'the position')
      : '';
    g3.push('<div class="wv-ss-stat"><span class="wv-ss-stat-lbl">Matchup</span>' +
            '<span class="wv-ss-stat-val" title="Matchup rank (1 = easiest)' + dtip + '">' + mu + '</span></div>');
  }}
  if (!p.on_bye) g3.push(wvPlaysFacedChip(p.play_volume));
  g3.push(wvVegasChip(p));
  g3.push(wvVenueChip(p));

  const groups = [g1, g2, g3].map(g => g.filter(Boolean).join('')).filter(Boolean);
  return '<div class="wv-ss-stats">' +
         groups.join('<span class="wv-ss-div" aria-hidden="true"></span>') +
         '</div>';
}}

// ── Load ──────────────────────────────────────────────────────────────────────
// A section counts as painted when it holds real rendered content --
// not the loading skeleton and not an empty/error state. Refresh paths
// keep painted content on screen (refresh is in-place only): the
// skeleton is only for a cold load, and a failed refresh keeps the
// last-good content instead of replacing it with the error state.
function wvHasPainted(id) {{
  const el = document.getElementById(id);
  if (!el || !el.firstElementChild) return false;
  return !el.querySelector('.skeleton, .empty-state, .loading-state, .loading-state-msg');
}}
function wvRefreshFailed(id, message, retry) {{
  if (wvHasPainted(id)) {{
    if (window.brToast) window.brToast(message + ' Showing the last loaded data.');
    return;
  }}
  window.brErrorState(id, message, retry);
}}

function wvLoadCandidates() {{
  const requestSeq = ++wvCandidateRequestSeq;
  const requestedHorizon = wvHorizon;
  const requestedPos = wvCurrentPos;
  const requestedContext = `${{WV_PLATFORM}}:${{WV_SEASON}}:${{WV_LEAGUE_ID}}`;
  if (wvCandidateController) wvCandidateController.abort();
  wvCandidateController = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const _wvRid = window._viewerRid ? ('&rid=' + encodeURIComponent(window._viewerRid)) : '';
  const _h = '&horizon=' + encodeURIComponent(requestedHorizon);
  // Every position tab is ranked server-side: K / D/ST by the streaming
  // rankers, skill positions by the team-fit pipeline. Filtering the
  // shared ALL fetch client-side could only ever show the positions
  // that survived the global top-30 cut — a TE view came back empty
  // while TE free agents existed (2026-12-08).
  const _pos = (requestedPos !== 'ALL')
    ? ('&position=' + encodeURIComponent(requestedPos)) : '';
  // Without an identified roster we can't claim personalized improvement (#1).
  const bm = document.getElementById('wvBestMovesTitle');
  if (bm) bm.textContent = window._viewerRid ? 'Best moves for your team' : 'Top available players';
  if (!wvHasPainted('wvWaiverList')) {{
    window.brLoadingState('wvWaiverList', {{ rows: 4, compact: true, message: 'Loading ' + requestedHorizon.replace('_', ' ') + ' recommendations' }});
  }}
  // Bound the wait: the controller existed but nothing ever timed it
  // out, so a hung backend left the loading skeleton up forever. This
  // endpoint gets 45s, not the 20s the sibling sections use: a cold
  // pipeline build measured 12-28s on production (2026-12-09), so the
  // old 20s bound aborted legitimate first loads into the error state
  // while the server was still working. The catch below treats a
  // timeout abort (unlike a superseding load's abort) as the error
  // state with a retry.
  let candTimedOut = false;
  const candTimer = setTimeout(() => {{
    candTimedOut = true;
    if (wvCandidateController) {{ try {{ wvCandidateController.abort(); }} catch (_) {{}} }}
  }}, 45000);
  // DOM failsafe, matching the sibling sections: if the skeleton is somehow
  // still up at 50s (the abort did not reject the fetch, r.json() hung),
  // force the error state. A late success for this same load still renders
  // over it, and a superseding load's seq check keeps this quiet.
  const candFailsafe = setTimeout(() => {{
    if (requestSeq !== wvCandidateRequestSeq) return;
    const list = document.getElementById('wvWaiverList');
    if (list && list.querySelector('.skeleton')) {{
      wvCandidateLoad = {{ seq: requestSeq, ok: false, at: Date.now() }};
      window.brErrorState('wvWaiverList', 'Unable to load waiver data.', wvLoadCandidates);
    }}
  }}, 50000);
  fetch(`/api/waiver-candidates?platform=${{WV_PLATFORM}}&league_id=${{WV_LEAGUE_ID}}&season=${{WV_SEASON}}${{_wvRid}}${{_h}}${{_pos}}`,
        wvCandidateController ? {{ signal: wvCandidateController.signal }} : {{}})
    .then(r => r.json().then(d => ({{ ok: r.ok, d }})))
    .then(({{ ok, d }}) => {{
      clearTimeout(candTimer);
      clearTimeout(candFailsafe);
      if (requestSeq !== wvCandidateRequestSeq || requestedHorizon !== wvHorizon || requestedPos !== wvCurrentPos || requestedContext !== `${{WV_PLATFORM}}:${{WV_SEASON}}:${{WV_LEAGUE_ID}}`) return;
      if (!ok || d.error) {{
        wvCandidateLoad = {{ seq: requestSeq, ok: false, at: Date.now() }};
        wvRefreshFailed('wvWaiverList', (d && d.error) || 'Unable to load waiver data.', wvLoadCandidates);
        return;
      }}
      wvWaiverData = d.candidates || [];
      window._wvClaimChain = d.claim_chain || [];
      window._wvStreamingPlans = d.streaming_plans || [];
      // League K/DST usage flags also reveal the position pills (independent of
      // the start-sit data path in wvSyncPosPills).
      wvUsesK = wvUsesK || d.league_uses_k === true;
      wvUsesDef = wvUsesDef || d.league_uses_def === true;
      wvSyncKdPills();
      // Explicit personalization state: ?rid= missing or unresolvable means
      // generic ranks, and the banner says so instead of staying silent.
      wvRenderLinkBanner(d.personalized === true);
      window.wvFaabEnabled = d.faab_enabled === true;
      const toggle = document.getElementById('wvFaabToggle');
      if (toggle) toggle.hidden = !window.wvFaabEnabled;
      // FAAB leagues: show bid bands by default so managers don't have to hunt
      // for the toggle. Non-FAAB leagues keep the control hidden.
      if (window.wvFaabEnabled && !wvFaabPreferenceSet) {{
        wvShowFaab = true;
        const cb = document.getElementById('wvShowFaab');
        if (cb) cb.checked = true;
      }}
      wvRenderWaivers();
      wvCandidateLoad = {{ seq: requestSeq, ok: true, at: Date.now() }};
    }})
    .catch(err => {{
      clearTimeout(candTimer);
      clearTimeout(candFailsafe);
      if (requestSeq !== wvCandidateRequestSeq) return;
      // A superseding load aborts this one: stay quiet. A timeout abort is
      // a real failure for this request: fall into the retry state.
      if (err && err.name === 'AbortError' && !candTimedOut) return;
      wvCandidateLoad = {{ seq: requestSeq, ok: false, at: Date.now() }};
      wvRefreshFailed('wvWaiverList', 'Unable to load waiver data.', wvLoadCandidates);
    }});
}}

// ── Start/Sit guests ─────────────────────────────────────────────────────
// Guests ride along in the URL (?guest=<pid>, repeatable or comma-joined)
// so a modal "Compare in Start/Sit" deep link, a soft-nav swap, and a full
// reload all land on the same evaluation. League changes rebuild the page
// server-side, so stale guests never survive into another league.
// (wvGuests / wvGuestParam are declared with the Lab state above.)
// HTML escaper for the guest UI (search results, chips, guest rows).
// This helper was called from the guest search/chips/compare code since
// the guests build but never defined: every search-result render threw a
// ReferenceError inside the fetch handler, so the results dropdown never
// unhid and the search looked dead. Keep the definition next to its users.
function wvEsc(s) {{
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}}
function wvSyncGuestUrl() {{
  try {{
    var u = new URL(window.location.href);
    u.searchParams.delete('guest');
    wvGuests.forEach(function(g) {{ u.searchParams.append('guest', g.player_id); }});
    window.history.replaceState(null, '', u.toString());
  }} catch (e) {{}}
}}

function wvGuestById(pid) {{
  for (var i = 0; i < wvGuests.length; i++) {{
    if (String(wvGuests[i].player_id) === String(pid)) return wvGuests[i];
  }}
  return null;
}}

function wvRenderGuestChips() {{
  var box = document.getElementById('wvGuestChips');
  if (!box) return;
  if (!wvGuests.length) {{ box.innerHTML = ''; return; }}
  // Once start-sit data has loaded, the guest's own row carries the real
  // verdict (start / flex_start / would_start flags), so the chip can say
  // Would start vs Bench instead of just naming the owner.
  var verdictByPid = {{}};
  var positions = (wvStartSitData && wvStartSitData.positions) || {{}};
  for (var pos in positions) {{
    (positions[pos] || []).forEach(function(r) {{
      if (r.guest) verdictByPid[String(r.player_id)] =
        (r.start || r.flex_start || r.would_start) ? 'start' : 'bench';
    }});
  }}
  box.innerHTML = wvGuests.map(function(g) {{
    var label = g.name ? (g.name + (g.pos ? ' · ' + g.pos : '')) : ('Player ' + g.player_id);
    var owner = g.no_slot ? 'No slot in this league'
      : (g.owner_label ? g.owner_label : 'Loading...');
    var verdict = '';
    if (g.no_slot) verdict = '';
    else if (verdictByPid[String(g.player_id)] === 'start')
      verdict = ' <span class="wv-guest-verdict">Would start</span>';
    else if (verdictByPid[String(g.player_id)] === 'bench')
      verdict = ' <span class="wv-guest-verdict bench">Bench</span>';
    return '<span class="wv-guest-chip">' + wvEsc(label)
      + ' <span class="wv-guest-owner">' + wvEsc(owner) + '</span>' + verdict
      + '<button type="button" aria-label="Remove guest" onclick="wvRemoveGuest(\\'' + wvEsc(g.player_id) + '\\')">&times;</button></span>';
  }}).join('');
}}

// Server payloads are the source of truth for who a guest is and who owns
// him; search-result labels are only a stopgap until the fetch lands.
function wvSyncGuestsFromPayload(d) {{
  var list = (d && d.guests) || [];
  var changed = false;
  list.forEach(function(sg) {{
    var g = wvGuestById(sg.player_id);
    if (!g) return;
    if (g.name !== sg.name || g.pos !== sg.pos
        || g.owner_label !== sg.owner_label || !!g.no_slot !== !!sg.no_slot) {{
      g.name = sg.name; g.pos = sg.pos;
      g.owner_label = sg.owner_label; g.no_slot = !!sg.no_slot;
      changed = true;
    }}
  }});
  if (changed) wvRenderGuestChips();
}}

function wvAddGuest(p) {{
  if (!p || !p.player_id) return;
  if (wvGuestById(p.player_id)) return;
  if (wvGuests.length >= WV_GUEST_CAP) return;
  // Already rostered: the roster rows already carry his verdict.
  var positions = (wvStartSitData && wvStartSitData.positions) || {{}};
  for (var pos in positions) {{
    var rows = positions[pos] || [];
    for (var i = 0; i < rows.length; i++) {{
      if (!rows[i].guest && String(rows[i].player_id) === String(p.player_id)) return;
    }}
  }}
  wvGuests.push({{ player_id: String(p.player_id), name: p.name || '',
    pos: p.position || p.pos || '', team: p.team || '', owner_label: '' }});
  wvSyncGuestUrl();
  wvRenderGuestChips();
  wvRefreshGuests();
}}

function wvRemoveGuest(pid) {{
  wvGuests = wvGuests.filter(function(g) {{ return String(g.player_id) !== String(pid); }});
  wvSyncGuestUrl();
  wvRenderGuestChips();
  wvRefreshGuests();
}}

// Any guest change re-runs both surfaces: advice refetches with the new
// guest set; the Lab payload is keyed by guests, so drop the cached one.
function wvRefreshGuests() {{
  wvLoadStartSit();
  wvLabData = null;
  wvLabPrefetch = null;
  var lab = document.getElementById('wvLab');
  if (lab && !lab.hidden) wvLoadLab();
}}

function wvInitGuestsFromUrl() {{
  try {{
    var params = new URLSearchParams(window.location.search);
    var raw = [];
    params.getAll('guest').forEach(function(v) {{
      String(v).split(',').forEach(function(p) {{ if (p.trim()) raw.push(p.trim()); }});
    }});
    var seen = {{}};
    wvGuests = [];
    raw.forEach(function(pid) {{
      if (seen[pid] || wvGuests.length >= WV_GUEST_CAP) return;
      seen[pid] = true;
      wvGuests.push({{ player_id: pid, name: '', pos: '', team: '', owner_label: '' }});
    }});
  }} catch (e) {{ wvGuests = []; }}
  wvRenderGuestChips();
  var input = document.getElementById('wvGuestInput');
  if (input && !input._wvGuestWired) {{
    input._wvGuestWired = true;
    input.addEventListener('input', function() {{
      if (wvGuestSearchTimer) clearTimeout(wvGuestSearchTimer);
      wvGuestSearchTimer = setTimeout(function() {{ wvGuestSearch(input.value); }}, 220);
    }});
    input.addEventListener('blur', function() {{
      setTimeout(function() {{
        var box = document.getElementById('wvGuestResults');
        // Tabbing into the results moves focus inside the box; hiding it
        // then would strand a keyboard user mid-pick.
        if (box && !box.contains(document.activeElement)) box.hidden = true;
      }}, 180);
    }});
  }}
}}

function wvGuestSearch(q) {{
  var box = document.getElementById('wvGuestResults');
  if (!box) return;
  q = String(q || '').trim();
  if (q.length < 2) {{ box.hidden = true; box.innerHTML = ''; return; }}
  fetch('/api/players?q=' + encodeURIComponent(q) + '&limit=8')
    .then(function(r) {{ return r.json(); }})
    .then(function(d) {{
      var players = (d && d.players) || [];
      if (!players.length) {{
        box.innerHTML = '<div class="wv-guest-result" style="cursor:default">No players found</div>';
        box.hidden = false;
        return;
      }}
      box.innerHTML = players.map(function(p) {{
        // /api/players returns value + positional rank labels (no weekly
        // projection or owner: those are league context), so the honest
        // pre-add signal on the right is rank + model value.
        var parts = String(p.name || '').trim().split(/\\s+/);
        var initials = ((parts[0] || '').charAt(0) + (parts.length > 1 ? parts[parts.length - 1].charAt(0) : '')).toUpperCase();
        var meta = [p.position, p.team].filter(Boolean).join(' · ');
        var rank = p.pos_rank_label || '';
        var val = (p.value > 0) ? ('Value ' + Math.round(p.value)) : '';
        var right = (rank || val)
          ? '<span class="wv-guest-rval">'
            + (rank ? '<span class="wv-guest-rank">' + wvEsc(rank) + '</span>' : '')
            + (val ? '<span class="wv-guest-rvalue">' + wvEsc(val) + '</span>' : '')
            + '</span>'
          : '';
        return '<button type="button" class="wv-guest-result" onmousedown="wvGuestPick(this)" onclick="wvGuestPick(this)"'
          + ' data-pid="' + wvEsc(p.player_id) + '" data-name="' + wvEsc(p.name || '') + '"'
          + ' data-pos="' + wvEsc(p.position || '') + '" data-team="' + wvEsc(p.team || '') + '">'
          + '<span class="wv-guest-av" aria-hidden="true">' + wvEsc(initials) + '</span>'
          + '<span><span>' + wvEsc(p.name || '') + '</span>'
          + '<span class="wv-guest-rmeta">' + wvEsc(meta) + '</span></span>'
          + right + '</button>';
      }}).join('');
      box.hidden = false;
    }})
    .catch(function() {{ box.hidden = true; }});
}}

function wvGuestPick(el) {{
  var input = document.getElementById('wvGuestInput');
  var box = document.getElementById('wvGuestResults');
  wvAddGuest({{ player_id: el.getAttribute('data-pid'), name: el.getAttribute('data-name') || '',
    position: el.getAttribute('data-pos') || '', team: el.getAttribute('data-team') || '' }});
  if (input) input.value = '';
  if (box) {{ box.hidden = true; box.innerHTML = ''; }}
}}

function wvLoad() {{
  wvInitGuestsFromUrl();
  wvLoadCandidates();

  // Unexpected performances available in your league (#6/#7). Best-effort strip;
  // an ownership failure is visible rather than masquerading as no discoveries.
  wvLoadBigGames();

  fetch(`/api/trending-adds?platform=${{WV_PLATFORM}}&league_id=${{WV_LEAGUE_ID}}&season=${{WV_SEASON}}`)
    .then(r => r.json())
    .then(d => {{ wvTrendingData = d.trending || []; wvRenderTrending(wvTrendingData); }})
    .catch(() => {{}});

  // Start/Sit is below the fold on mobile (hidden tab). Only fetch on load
  // when visible; wvSetTab triggers it when the user opens the tab.
  if (wvStartSitVisible()) {{
    wvLoadStartSit();
  }}
}}

// Pull-to-refresh (PWA): the core controller in app.js calls
// window.brPageRefresh() when a top-of-page pull passes its threshold.
// There is no parallel loader here: the hook re-runs wvLoad(), the page's
// main load (candidates with the current position/horizon filters kept,
// big games, trending adds, and Start/Sit when its tab is visible).
// wvLoad's sections return no promises, so settle is polled off the main
// section's verified outcome record (wvCandidateLoad): success only when
// wvLoadCandidates' payload actually rendered; its error paths and its
// own 50 s failsafe record a failure the hook rejects on, so the core
// refresh falls through instead of claiming success. Scroll is restored on settle, and
// a soft-nav-detached list drops the registration instead of refreshing
// a dead page.
window.brPageRefresh = function() {{
  var list = document.getElementById('wvWaiverList');
  if (!list || list.isConnected === false) {{
    delete window.brPageRefresh;
    return Promise.resolve();
  }}
  var y = Math.max(window.scrollY || window.pageYOffset || 0,
    (document.documentElement && document.documentElement.scrollTop) || 0,
    (document.body && document.body.scrollTop) || 0);
  var started = Date.now();
  wvLoad();
  var seq = wvCandidateRequestSeq;
  return new Promise(function(resolve, reject) {{
    function restoreScroll() {{
      try {{ window.scrollTo(0, y); }} catch (e) {{}}
      if (document.documentElement) document.documentElement.scrollTop = y;
      if (document.body) document.body.scrollTop = y;
    }}
    var iv = setInterval(function() {{
      var elapsed = Date.now() - started;
      // Settle = wvLoadCandidates recorded a VERIFIED outcome for
      // this load (wvCandidateLoad, written only by the success
      // render or the error paths). The old signal -- "the skeleton
      // is gone" -- also fires when the ERROR state replaces the
      // skeleton, and the 26 s cap resolved unconditionally, so
      // failed and hung loads both read as successful refreshes.
      // Now success resolves, a recorded failure rejects (so the
      // core refresh falls through to the document path), and the
      // cap rejects too. A changed seq means a newer load superseded
      // this one: keep waiting for ITS record instead of settling on
      // a load that never landed.
      var rec = wvCandidateLoad;
      if (rec && rec.seq >= seq && rec.at >= started) {{
        clearInterval(iv);
        restoreScroll();
        if (rec.ok) resolve();
        else reject(new Error('waiver candidates load failed'));
        return;
      }}
      // The cap sits just past the candidates failsafe (50 s; the
      // fetch's own timeout is 45 s and a cold pipeline build has
      // measured 12-28 s), so a legitimately slow first load is not
      // cut off -- it either records an outcome or the failsafe
      // records the failure first.
      if (elapsed > 52000) {{
        clearInterval(iv);
        restoreScroll();
        reject(new Error('waiver candidates load timed out'));
      }}
    }}, 100);
  }});
}};

function wvLoadBigGames() {{
  // Abort if the backend hangs so the section falls through to the error
  // state with a retry instead of skeletons forever (matches wvLoadStartSit).
  var bgController = (typeof AbortController !== 'undefined') ? new AbortController() : null;
  var bgTimer = null;
  var bgFailsafe = null;
  var bgSettled = false;
  function bgShowError() {{
    if (bgSettled) return;
    bgSettled = true;
    if (bgTimer) clearTimeout(bgTimer);
    if (bgFailsafe) clearTimeout(bgFailsafe);
    const wrap = document.getElementById('wvBigGamesWrap'); if (wrap) wrap.hidden = false;
    window.brErrorState('wvBigGamesList', 'Availability could not be verified.', wvLoadBigGames);
  }}
  if (bgController) {{
    bgTimer = setTimeout(function() {{ try {{ bgController.abort(); }} catch (_) {{}} }}, 20000);
  }}
  // Failsafe: force the error state if skeletons persist past 25s.
  bgFailsafe = setTimeout(function() {{
    var list = document.getElementById('wvBigGamesList');
    if (list && list.querySelector('.skeleton')) bgShowError();
  }}, 25000);
  fetch(`/api/waiver-big-games?platform=${{WV_PLATFORM}}&league_id=${{WV_LEAGUE_ID}}&season=${{WV_SEASON}}`,
        bgController ? {{ signal: bgController.signal }} : undefined)
    .then(r => r.json().then(d => ({{ ok: r.ok, d }})))
    .then(({{ok, d}}) => {{
      if (bgSettled) return;
      bgSettled = true;
      if (bgTimer) clearTimeout(bgTimer);
      if (bgFailsafe) clearTimeout(bgFailsafe);
      if (!ok || d.availability === 'unavailable' || d.availability === 'stale') {{
        const wrap = document.getElementById('wvBigGamesWrap');
        if (wrap) wrap.hidden = false;
        window.brErrorState('wvBigGamesList', d.message || 'Availability could not be verified.', wvLoadBigGames, {{ title: 'Availability unavailable' }});
        return;
      }}
      wvBigGamesData = d.discoveries || []; wvRenderBigGames(wvBigGamesData);
    }})
    .catch(() => {{
      bgShowError();
    }});
}}

// Attempts for the current Start/Sit load. Reset by wvLoadStartSit; the
// manual "Try again" button re-enters through wvLoadStartSit.
var wvStartSitAttempts = 0;
function wvLoadStartSit() {{
  wvStartSitAttempts = 0;
  wvStartSitLoaded = true;
  wvFetchRoleLabels();
  wvFetchStartSit();
}}
// Returns true if the Start/Sit section is currently visible (not hidden by
// best-ball mode, and either on desktop or the active mobile tab).
function wvStartSitVisible() {{
  var ss = document.getElementById('wvSectionStartSit');
  if (!ss || ss.hidden) return false;
  // On mobile (<=768px) sections are tabbed; only load when the tab is active.
  if (window.matchMedia && window.matchMedia('(max-width: 768px)').matches) {{
    return ss.classList.contains('wv-tab-active');
  }}
  return true;
}}
function wvFetchStartSit() {{
  wvStartSitAttempts++;
  if (!wvHasPainted('wvStartSit')) {{
    window.brLoadingState('wvStartSit', {{ rows: 3, compact: true, message: 'Loading lineup' }});
  }}
  // Abort if the backend hangs (e.g. slow league-context fetch) so the panel
  // falls through to the error state with a retry instead of skeletons forever.
  var ssController = (typeof AbortController !== 'undefined') ? new AbortController() : null;
  var ssTimer = null;
  var ssFailsafe = null;
  var ssSettled = false;
  function ssShowError() {{
    if (ssSettled) return;
    ssSettled = true;
    if (ssTimer) clearTimeout(ssTimer);
    if (ssFailsafe) clearTimeout(ssFailsafe);
    wvRefreshFailed('wvStartSit', 'Unable to load lineup data.', wvLoadStartSit);
  }}
  if (ssController) {{
    ssTimer = setTimeout(function() {{ try {{ ssController.abort(); }} catch (_) {{}} }}, 20000);
  }}
  // Failsafe: if skeletons are still showing after 25s (abort didn't reject the
  // fetch, r.json() hung, etc.), force the error state with a retry.
  ssFailsafe = setTimeout(function() {{
    var el = document.getElementById('wvStartSit');
    if (el && el.querySelector('.skeleton')) ssShowError();
  }}, 25000);
  fetch(`/api/start-sit-options?platform=${{WV_PLATFORM}}&league_id=${{WV_LEAGUE_ID}}&season=${{WV_SEASON}}${{wvGuestParam() ? '&guests=' + encodeURIComponent(wvGuestParam()) : ''}}`,
        ssController ? {{ signal: ssController.signal }} : undefined)
    .then(r => r.json().then(d => ({{ ok: r.ok, d }})))
    .then(({{ok, d}}) => {{
      if (ssSettled) return;
      ssSettled = true;
      if (ssTimer) clearTimeout(ssTimer);
      if (ssFailsafe) clearTimeout(ssFailsafe);
      const state = d.state || (ok ? 'loaded' : 'temporarily_unavailable');
      if (state === 'sign_in_required') {{
        showLoginGate('wvStartSit', {{
          title: 'Sign in to see your lineup',
          description: 'Sign in to get personalized start/sit recommendations for your roster.'
        }});
        return;
      }}
      if (state === 'team_not_linked') {{
        window.brEmptyState('wvStartSit', {{ icon: 'users', title: 'Select your team', message: d.message,
          cta: '<a class="empty-state-cta" href="' + wvLeaguePath('/teams') + '">Select or link team</a>' }});
        return;
      }}
      if (!ok || state === 'temporarily_unavailable') {{
        // Transient: the league-context build was still in flight (slow cold
        // start, e.g. Fleaflicker) or the provider blinked. The backend marks
        // this retryable, so retry quietly a couple of times before surfacing
        // the error card. Skeletons stay up between attempts.
        var retryable = (state === 'temporarily_unavailable') || d.retryable === true;
        if (retryable && wvStartSitAttempts < 3) {{
          setTimeout(wvFetchStartSit, 4000);
          return;
        }}
        wvRefreshFailed('wvStartSit', d.message || 'Unable to load lineup data.', wvLoadStartSit);
        return;
      }}
      if (state === 'empty_roster') {{
        window.brEmptyState('wvStartSit', {{ icon: 'users', title: 'No eligible players', message: 'This roster has no active players in supported lineup positions.' }});
        return;
      }}
      wvStartSitData = d;
      wvSyncGuestsFromPayload(d);
      wvStartSitData._lineup_requirements = d.lineup_requirements || {{}};
      wvWireLabIntent();
      wvSyncPosPills();
      wvRenderStartSit();
      wvLoadTracking();
    }})
    .catch(() => {{
      ssShowError();
    }});
}}

// ── Unexpected performances available (big-game detector) ──────────────────────
var WV_BG_CATEGORY = {{
  priority: {{ label: 'Priority pickup', cls: 'chip--accent' }},
  speculative: {{ label: 'Speculative add', cls: 'chip--neutral' }},
  watchlist: {{ label: 'Watchlist', cls: 'chip--muted' }},
}};
var WV_BG_CAUTION = {{
  td_dependent: 'leaned on TDs',
  one_big_play: 'one long play',
  hot_efficiency: 'unsustainable efficiency',
  role_unconfirmed: 'usage not confirmed',
  uncertain_baseline: 'thin history',
}};

// ── Unexpected performances (big-game detector) ───────────────────────────────
// Compact rows: category badge + player + what-changed + week points. Factors,
// caution, and ROS projection expand on tap.
function wvRenderBigGames(items) {{
  const wrap = document.getElementById('wvBigGamesWrap');
  const list = document.getElementById('wvBigGamesList');
  if (!wrap || !list) return;
  let rows = items || [];
  if (wvCurrentPos !== 'ALL') rows = rows.filter(d => d.position === wvCurrentPos);
  if (!rows.length) {{ wrap.hidden = true; list.innerHTML = ''; return; }}
  wrap.hidden = false;
  const CAT = {{
    priority: ['PRIORITY', 'wv-cx-priority'],
    speculative: ['SPECULATIVE', 'wv-cx-spec'],
    watchlist: ['WATCHLIST', 'wv-cx-watch'],
  }};
  list.innerHTML = '<div class="wv-cx-card">' + rows.slice(0, 8).map(d => {{
    const meta = CAT[d.category] || [(d.category || '').toUpperCase() || 'WATCHLIST', 'wv-cx-watch'];
    const badge = `<span class="wv-cx-badge ${{meta[1]}}">${{meta[0]}}</span>`;
    const live = d.status === 'in_progress'
      ? '<span class="wv-cx-chip warn">Game in progress</span>' : '';
    // Evidence-based copy generated from the actual factors (no generic filler).
    const facts = (d.factors || []).slice(0, 2).join(' · ');
    const cautions = (d.cautions || []).map(c => WV_BG_CAUTION[c]).filter(Boolean);
    if (d.injury_note) {{ cautions.push(String(d.injury_note)); }}
    const sub = [d.team, d.position].filter(Boolean).join(' · ');
    const wkPts = d.actual_points != null ? d.actual_points
      : (d.week_points != null ? d.week_points : null);
    const projBlock = wkPts != null
      ? `<span class="wv-cx-proj"><span class="wv-cx-proj-num">${{wkPts}}</span><span class="wv-cx-proj-lbl">WK PTS</span></span>`
      : '';
    const escName = (d.name || '').replace(/'/g, "\\\\'");
    const pid = d.player_id;

    const ev = [];
    if (facts) ev.push(`<div class="wv-cx-evl"><span class="k">FACTORS</span>${{facts}}</div>`);
    if (cautions.length) ev.push(`<div class="wv-cx-evl caution"><span class="k">CAUTION</span>${{cautions.join(' · ')}}</div>`);
    if (d.ros_ppg != null) ev.push(`<div class="wv-cx-evl"><span class="k">ROS PROJ</span>${{d.ros_ppg}} pts/gm</div>`);

    return `
    <div class="wv-cx-row-wrap">
      <button type="button" class="wv-cx-row" aria-expanded="false"
          onclick="wvToggleSsRow(this)">
        ${{badge}}
        <span class="wv-cx-main">
          <span class="wv-cx-name" data-wl-star-pid="${{pid}}">${{d.name || ('Player ' + pid)}}${{wvInjBadge(d.injury_status)}}</span>
          ${{sub ? `<span class="wv-cx-sub">${{sub}}</span>` : ''}}
          ${{facts ? `<span class="wv-cx-why"><span class="wv-cx-k">WHAT CHANGED</span>${{facts}}</span>` : ''}}
          ${{live}}
        </span>
        ${{projBlock}}
        <span class="wv-cx-chev" aria-hidden="true">›</span>
      </button>
      <div class="wv-cx-detail">
        ${{ev.length ? `<div class="wv-cx-evidence-list">${{ev.join('')}}</div>` : ''}}
        <div class="wv-cx-actions" onclick="event.stopPropagation()">
          <button type="button" onclick="event.stopPropagation();openPlayerModal('${{pid}}', '${{escName}}')">Open player</button>
          <button type="button" onclick="event.stopPropagation();wvToggleCompare(${{JSON.stringify({{player_id: pid, name: d.name || ('Player ' + pid), position: d.position, team: d.team}}).replace(/"/g, '&quot;')}})">+ Compare</button>
        </div>
      </div>
    </div>`;
  }}).join('') + '</div>';
  if (window._wlStarDecorate) window._wlStarDecorate(list);
}}


// ── Waiver list ───────────────────────────────────────────────────────────────
// ── Best moves (waiver list) ──────────────────────────────────────────────────
// Compact rows: outcome badge + player + lineup gain + proj/value. Drop,
// schedule, usage, and FAAB evidence expand on tap. The group verdict names
// the single best move before any row is read.
function wvBmGroupVerdict(players) {{
  if (!window._viewerRid || !players.length) return '';
  // The verdict names the best REAL move: the first row with a positive
  // lineup gain, not blindly row 0 (a hold/stash can sit above a gain
  // in a position-filtered view).
  const top = players.find(p => (Number(p.lineup_gain) || 0) > 0);
  if (!top) return '';
  const gain = Number(top.lineup_gain) || 0;
  // Signed gain, never "+-5.0".
  const gainTxt = '+' + gain.toFixed(1);
  let txt = `Top move: add <b>${{top.name}}</b> (${{gainTxt}} pts).`;
  if (top.drop && top.drop.name) txt += ` Drop <b>${{top.drop.name}}</b>.`;
  return `<div class="wv-cx-verdict">${{txt}}</div>`;
}}

function wvBmClaimLine(p) {{
  let claimBid = '', claimTip = '', claimHi = false;
  if (p.faab_mode === 'waiver_priority' && p.faab_claim_guidance) {{
    claimBid = p.faab_claim_guidance;
    claimTip = p.faab_rationale || '';
    claimHi = /high/i.test(p.faab_claim_guidance);
  }} else if (window.wvFaabEnabled && wvShowFaab && (p.faab_high != null || p.faab_target != null || p.faab_dollars_target != null)) {{
    const hasDollars = p.faab_dollars_target != null;
    if (hasDollars) {{
      claimBid = 'FAAB bid $' + p.faab_dollars_low + ' · $' + p.faab_dollars_target + ' · $' + p.faab_dollars_high;
      claimTip = 'Suggested FAAB bid (low · target · stretch), capped at your remaining budget. ';
    }} else {{
      const parts = [p.faab_low, p.faab_target, p.faab_high].filter(v => v != null);
      claimBid = 'FAAB bid ' + parts.join(' · ') + '%';
      const denom = p.faab_pct_denominator === 'remaining_budget' ? 'remaining budget' : 'season budget';
      claimTip = 'Suggested FAAB as % of your ' + denom + ' (low · target · stretch). ';
    }}
    claimTip += (p.faab_rationale || '') + (p.faab_heuristic ? ' (heuristic estimate)' : '');
  }}
  if (!claimBid) return '';
  return `<div class="wv-cx-evl${{claimHi ? ' caution' : ''}}"><span class="k">CLAIM</span><span title="${{String(claimTip).replace(/"/g, '&quot;')}}">${{claimBid}}</span></div>`;
}}

// "Claim by" chip for players the transactions delta says were dropped
// after the league data was built (spec §5.2C). The time renders only
// when the league's waiver process is known; never guessed.
function wvDropChipText(p) {{
  const wp = p.waiver_process || null;
  let when = '';
  if (wp && wp.next_process_at) {{
    try {{
      when = new Intl.DateTimeFormat('en-US', {{ timeZone: 'America/New_York', hour: 'numeric', minute: '2-digit' }}).format(new Date(wp.next_process_at));
    }} catch (e) {{ when = ''; }}
  }}
  if (wp && wp.type === 'faab') return when ? ('On waivers · claim by ' + when + ' ET') : 'On waivers';
  return when ? ('Dropped today · claim by ' + when + ' ET') : 'Dropped today';
}}

function wvRenderWaivers() {{
  const list = document.getElementById('wvWaiverList');
  let players = wvWaiverData;
  if (wvCurrentPos !== 'ALL') players = players.filter(p => p.position === wvCurrentPos);
  if (!players.length) {{ window.brEmptyState('wvWaiverList', {{ icon: 'search', title: 'No waiver targets', message: 'Nothing to add at this position right now.', compact: true }}); return; }}
  const OUTCOME = {{
    add: ['ADD', 'wv-cx-add'],
    add_drop: ['ADD & DROP', 'wv-cx-adddrop'],
    stash: ['STASH', 'wv-cx-stash'],
    hold: ['HOLD', 'wv-cx-hold'],
    cannot_evaluate: ['HOLD', 'wv-cx-hold'],
  }};
  const verdict = wvBmGroupVerdict(players);
  // Honest no-moves state (2026-12-08): a personalized Best-moves list
  // with no real move in it must say so, instead of dressing stashes
  // and holds up as recommendations.
  const hasRealMove = players.some(p => p.outcome === 'add' || p.outcome === 'add_drop');
  const noMoves = (window._viewerRid && wvCurrentPos === 'ALL' && players.length && !hasRealMove)
    ? `<div class="wv-cx-group"><div class="wv-cx-notice">No moves worth making this week. Your lineup is set. Below are stashes and holds, not upgrades.</div></div>` : '';
  // Claim chain (2026-12-08): the real moves as a submittable order:
  // primary, same-position fallback if beaten, then the rest.
  let chainHtml = '';
  const chain = (window._wvClaimChain || []);
  if (window._viewerRid && wvCurrentPos === 'ALL' && chain.length >= 2) {{
    const esc = s => String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    const steps = chain.map(s => {{
      const bid = s.faab_dollars_target != null ? ' · $' + Math.round(s.faab_dollars_target)
        : (s.faab_target != null ? ' · ' + Math.round(s.faab_target) + '% FAAB' : '');
      const kind = s.kind === 'fallback' ? ` (if ${{esc(s.fallback_for || 'your top claim')}} is taken)` : '';
      const drop = s.drop_name ? ` · drop ${{esc(s.drop_name)}}` : '';
      return `<div class="wv-cx-evl"><span class="k">${{s.rank}}</span>${{esc(s.name)}} (${{esc(s.position)}})${{kind}}${{drop}}${{bid}}</div>`;
    }}).join('');
    chainHtml = `<div class="wv-cx-group"><div class="wv-cx-group-head"><div class="wv-cx-group-title">Your claim order</div></div></div><div class="wv-cx-card">${{steps}}</div>`;
  }}
  // Streaming plans (2026-12-08): how a QB/TE hole gets covered for
  // the next three weeks, not just this one.
  let planHtml = '';
  const plans = (window._wvStreamingPlans || []);
  if (window._viewerRid && wvCurrentPos === 'ALL' && plans.length) {{
    const esc = s => String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    planHtml = plans.map(pl => {{
      const names = Object.fromEntries((pl.players || []).map(p => [String(p.player_id), p.name]));
      const wk = (pl.weeks || []).map(w => `${{names[String(w.player_id)] || ''}} ${{w.pts}}`).join(' · ');
      const who = (pl.players || []).map(p => esc(p.name)).join(' + ');
      return `<div class="wv-cx-group"><div class="wv-cx-group-head"><div class="wv-cx-group-title">${{esc(pl.position)}} streaming plan: ${{who}}</div></div></div>` +
        `<div class="wv-cx-card"><div class="wv-cx-evl"><span class="k">NEXT 3 WKS</span>${{esc(wk)}}</div></div>`;
    }}).join('');
  }}
  list.innerHTML = noMoves + chainHtml + planHtml + (verdict ? `<div class="wv-cx-group"><div class="wv-cx-group-head">${{verdict}}</div></div>` : '') +
    '<div class="wv-cx-card">' + players.slice(0, 20).map(p => {{
    // Only a missing outcome (the unpersonalized Top-available list)
    // defaults to ADD; a known non-move outcome must never wear the
    // ADD badge — a covered QB room's hold rendered as ADD before.
    const oc = OUTCOME[p.outcome] || (p.outcome ? ['HOLD', 'wv-cx-hold'] : ['ADD', 'wv-cx-add']);
    const badge = `<span class="wv-cx-badge ${{oc[1]}}">${{oc[0]}}</span>`;

    // One-line summary: the lineup gain is the answer to "why add?".
    let gainTxt = '';
    let gainLbl = 'LINEUP';
    const gain = Number(p.lineup_gain) || 0;
    if (gain > 0) {{
      gainTxt = '+' + gain.toFixed(1) + ' pts this week';
      if (p.replaces && p.replaces.name) gainTxt += ' · Starts over ' + p.replaces.name;
    }} else if (p.signal) {{
      gainTxt = p.signal;
      gainLbl = 'Why add';
    }}
    // The server's shared why-line (utils.waivers.suggestion_why) is the
    // canonical phrasing across every surface; it carries the hole and
    // the drop, which the gain text above cannot.
    if (p.why) {{
      gainTxt = String(p.why).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
      gainLbl = 'Why';
    }}

    const sub = [p.position, p.team, p.pos_rank_label,
      p.rostered_pct != null ? Math.round(p.rostered_pct) + '% rostered' : '',
      p.adds_48h ? ('+' + wvFmtAdds(p.adds_48h) + ' adds') : ''].filter(Boolean).join(' · ');

    let usageChip = '';
    if (p.usage_delta != null && p.usage_delta >= 1) {{
      const statLbl = p.usage_stat === 'snap_pct' ? 'snap%' : (p.usage_stat === 'touches' ? 'touches' : 'targets');
      usageChip = `<span class="wv-cx-chip">&#9650; +${{p.usage_delta}} ${{statLbl}}</span>`;
    }}
    // Injury flag: a hurt player must never read as a clean add. Compact pill
    // by the name; the full note (designation + return timeline) rides in the
    // tap-to-expand evidence below.
    const injBadge = wvInjBadge(p.injury_status);
    // Fresh-drop flag: this player hit the wire after the league data
    // was built, so the chip names the claim deadline when known.
    let dropChip = '';
    if (p.dropped_at) {{
      dropChip = `<span class="wv-cx-chip">${{wvDropChipText(p)}}</span>`;
    }}
    // Starting-role flag (Wave 2): the promoted player's role reason
    // ("Starting for BAL this week") rides along as a chip.
    let roleChip = '';
    if (p.role_reason) {{
      const roleTxt = String(p.role_reason).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
      roleChip = `<span class="wv-cx-chip">${{roleTxt}}</span>`;
    }}
    // Big-game flag from last week rides along as a chip, not a row.
    let bgChip = '';
    if (p.big_game && p.big_game.category) {{
      const BG = {{ priority: 'Priority big game', speculative: 'Speculative big game', watchlist: 'Watchlist big game' }};
      const facts = (p.big_game.factors || []).join(' · ');
      bgChip = `<span class="wv-cx-chip" title="Unexpected performance last week${{facts ? ': ' + facts : ''}}">${{BG[p.big_game.category] || 'Big game'}}</span>`;
    }}

    const projBlock = `<span class="wv-cx-proj">` +
      `<span class="wv-cx-proj-num">${{p.ros_ppg != null ? p.ros_ppg : '–'}}</span>` +
      `<span class="wv-cx-proj-lbl">PROJ</span>` +
      (p.value > 0 ? `<span class="wv-cx-proj-sub">value ${{Math.round(p.value)}}</span>` : '') +
      `</span>`;

    // Evidence behind the tap: drop, schedule, usage, claim.
    const ev = [];
    if (p.injury_note) {{
      const injTxt = String(p.injury_note).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
      ev.push(`<div class="wv-cx-evl caution"><span class="k">INJURY</span>${{injTxt}}</div>`);
    }}
    if (p.drop && p.drop.name) {{
      ev.push(`<div class="wv-cx-evl"><span class="k">DROP</span>${{p.drop.name}}${{p.drop.position ? ' (' + p.drop.position + ')' : ''}} · Weakest spare below this target's value</div>`);
    }}
    if (p.schedule_urgency) {{
      ev.push(`<div class="wv-cx-evl"><span class="k">SCHEDULE</span>${{p.schedule_urgency}}</div>`);
    }}
    if (p.usage_delta != null && Math.abs(p.usage_delta) >= 1) {{
      const statLbl = p.usage_stat === 'snap_pct' ? 'snap%' : (p.usage_stat === 'touches' ? 'touches' : 'targets');
      const up = p.usage_delta > 0;
      ev.push(`<div class="wv-cx-evl"><span class="k">USAGE</span><span class="wv-cx-chip${{up ? '' : ' bad'}}">${{up ? '▲' : '▼'}} ${{up ? '+' : ''}}${{p.usage_delta}} ${{statLbl}}</span> last-3-week avg vs season avg</div>`);
    }}
    const vac = (p.vacated || []).filter(v => v && (v.weeks_out != null || v.return_source));
    if (vac.length) {{
      const espn = vac.some(v => v.return_source === 'espn');
      const wks = Math.max.apply(null, vac.map(v => Number(v.weeks_out) || 0));
      ev.push(`<div class="wv-cx-evl"><span class="k">RETURN</span>${{espn ? 'ESPN return' : 'Status estimate'}}${{wks > 0 ? ': ~' + wks + ' wk' + (wks === 1 ? '' : 's') + ' out' : ''}}</div>`);
    }}
    const claimLine = wvBmClaimLine(p);
    if (claimLine) ev.push(claimLine);
    if (p.market_opportunity) {{
      ev.push(`<div class="wv-cx-evl"><span class="k">MARKET</span>${{p.market_opportunity.label}} · Market projection ${{p.market_projection}}</div>`);
    }}

    const escName = (p.name || '').replace(/'/g, "\\\\'");
    const cmpObj = JSON.stringify({{player_id: p.player_id, name: p.name, position: p.position, team: p.team}}).replace(/"/g, '&quot;');

    return `
    <div class="wv-cx-row-wrap">
      <button type="button" class="wv-cx-row" aria-expanded="false"
          onclick="wvToggleSsRow(this)">
        ${{badge}}
        <span class="wv-cx-main">
          <span class="wv-cx-name" data-wl-star-pid="${{p.player_id}}">${{p.name}}${{injBadge}}</span>
          ${{sub ? `<span class="wv-cx-sub">${{sub}}${{usageChip}}</span>` : ''}}
          ${{gainTxt ? `<span class="wv-cx-why"><span class="wv-cx-k">${{gainLbl}}</span>${{gainTxt}}</span>` : ''}}
          ${{dropChip}}
          ${{roleChip}}
          ${{bgChip}}
        </span>
        ${{projBlock}}
        <span class="wv-cx-chev" aria-hidden="true">›</span>
      </button>
      <div class="wv-cx-detail">
        ${{ev.length ? `<div class="wv-cx-evidence-list">${{ev.join('')}}</div>` : ''}}
        <div class="wv-cx-actions" onclick="event.stopPropagation()">
          <button type="button" onclick="event.stopPropagation();openPlayerModal('${{p.player_id}}', '${{escName}}')">Open player</button>
          <button type="button" onclick="event.stopPropagation();wvToggleCompare(${{cmpObj}})">+ Compare</button>
          <a class="wv-cx-link" href="${{wvLeaguePath('/compare')}}?p1=${{encodeURIComponent(p.player_id)}}">Compare to roster</a>
        </div>
      </div>
    </div>`;
  }}).join('') + '</div>';
  if (window._wlStarDecorate) window._wlStarDecorate(list);
}}


// ── Trending across leagues (Sleeper league-wide add counts) ───────────────────
function wvFmtAdds(n) {{
  n = +n || 0;
  return n >= 1000 ? (n / 1000).toFixed(n >= 10000 ? 0 : 1).replace(/\\.0$/, '') + 'k' : String(n);
}}
function wvRenderTrending(items) {{
  const wrap = document.getElementById('wvTrendingWrap');
  const strip = document.getElementById('wvTrendingStrip');
  items = items || [];
  // Mirror the active position filter so the strip only shows players the rest
  // of the page is scoped to (ALL shows everything).
  const shown = (wvCurrentPos && wvCurrentPos !== 'ALL')
    ? items.filter(p => (p.position || '').toUpperCase() === wvCurrentPos)
    : items;
  if (!wrap || !strip || !shown.length) {{ if (wrap) wrap.hidden = true; return; }}
  // Cap the strip so a long league-wide add list can't dominate the page; the
  // strip scrolls horizontally, so a small set keeps it a glanceable accent.
  strip.innerHTML = shown.slice(0, 8).map(p => {{
    const pos = p.position || '';
    const sub = [pos, p.team].filter(Boolean).join(' · ');
    const nm = (p.name || '').replace(/'/g, "\\\\'");
    const tipName = (p.name || '').replace(/"/g, '&quot;');
    const tipAdds = wvFmtAdds(p.adds) + ' adds across Sleeper leagues in the last 48h';
    // Headshot + initials fallback (fix 8b, the _face_html pattern):
    // initials behind the photo, photo hides them onload, onerror
    // removes the img so the initials return. Player ids are numeric
    // Sleeper ids; anything else (team DEF ids) renders initials only.
    const ini = (p.name || '?').trim().split(/\\s+/).map(w => w[0]).slice(0, 2).join('').toUpperCase() || '?';
    const pid = String(p.player_id || '');
    const faceImg = /^\\d+$/.test(pid)
      ? `<img src="https://sleepercdn.com/content/nfl/players/thumb/${{pid}}.jpg" alt="" loading="lazy" decoding="async" onload="if(this.previousElementSibling)this.previousElementSibling.style.display='none'" onerror="this.remove()">`
      : '';
    const face = `<span class="wv-trend-face"><span class="wv-trend-init">${{ini}}</span>${{faceImg}}</span>`;
    return `
      <button type="button" class="wv-trend-chip" onclick="openPlayerModal('${{p.player_id}}', '${{nm}}')"
              title="${{tipName}} · ${{tipAdds}}">
        ${{face}}
        <span class="wv-trend-txt">
          <span class="wv-trend-adds"><i class="fa-solid fa-fire" aria-hidden="true"></i> ${{wvFmtAdds(p.adds)}}</span>
          <span class="wv-trend-name">${{p.name || ''}}${{wvInjBadge(p.injury_status)}}</span>
          <span class="wv-trend-sub">${{sub}}</span>
        </span>
      </button>`;
  }}).join('');
  wrap.hidden = false;
}}

// ── Streaming this week (matchup-based D/ST + K) ───────────────────────────────
// ── Compare slot management ───────────────────────────────────────────────────
function wvToggleCompare(p) {{
  const id = p.player_id;
  const inSlot0 = wvCompare[0] && wvCompare[0].player_id === id;
  const inSlot1 = wvCompare[1] && wvCompare[1].player_id === id;

  if (inSlot0) {{ wvCompare[0] = null; }}
  else if (inSlot1) {{ wvCompare[1] = null; }}
  else if (!wvCompare[0]) {{ wvCompare[0] = p; }}
  else if (!wvCompare[1]) {{ wvCompare[1] = p; }}
  else {{ wvCompare[0] = wvCompare[1]; wvCompare[1] = p; }}

  wvRenderCompare();
  wvRenderStartSit();

  // Once both players are picked the panel appears (often above the fold if you
  // scrolled down to pick) - bring it into view.
  if (wvCompare[0] && wvCompare[1]) {{
    const panel = document.getElementById('wvComparePanel');
    if (panel) panel.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
  }}
}}

function wvIsSelected(id) {{
  return (wvCompare[0] && wvCompare[0].player_id === id) ||
         (wvCompare[1] && wvCompare[1].player_id === id);
}}

// Remove one picked player from its compare header chip.
function wvRemoveCompareSlot(i) {{
  wvCompare[i] = null;
  wvRenderCompare();
  wvRenderStartSit();
}}

// One absence row, shared by the compare Game context groups and the
// single-player evidence detail. Entry text is "Name (Status, Reason)",
// with an optional "OL · " prefix inside the parens for linemen. The row
// is name + muted reason stacked on the left and the status as a small
// tag on the right, never the name and status running together inline.
function wvAbsLine(txt) {{
  const i = txt.indexOf(' (');
  if (i < 0) return `<span class="wv-abs"><span class="wv-abs-main"><b>${{txt}}</b></span></span>`;
  const nm = txt.slice(0, i);
  let st = txt.slice(i + 2);
  if (st.endsWith(')')) st = st.slice(0, -1);
  const parts = st.split(', ');
  const head = (parts.shift() || '').split(' · ');
  let pos = '';
  let status = head[0] || '';
  if (head.length > 1) {{ pos = head[0]; status = head[1]; }}
  const reason = parts.join(', ');
  const tagCls = status === 'Out' ? ' is-out' : ' is-ir';
  const posHtml = pos ? `<span class="wv-abs-pos"> · ${{pos}}</span>` : '';
  const reasonHtml = reason ? `<span class="wv-abs-reason">${{reason}}</span>` : '';
  const tagHtml = status ? `<span class="wv-abs-st wv-abs-tag${{tagCls}}">${{status.toUpperCase()}}</span>` : '';
  return `<span class="wv-abs"><span class="wv-abs-main"><b>${{nm}}${{posHtml}}</b>${{reasonHtml}}</span>${{tagHtml}}</span>`;
}}

// Absence lines for one player in the compare Game context section,
// grouped per side. The player objects handed to wvToggleCompare are the
// full start-sit rows, so they already carry p.absences; a player without
// them renders nothing.
function wvCmpAbsences(p) {{
  const grp = (label, list) => {{
    const lines = (list || []).map(a => a.text).filter(Boolean).map(wvAbsLine);
    return lines.length
      ? `<div class="wv-cmp2-absg"><div class="wv-cmp2-absh"><span class="wv-cmp2-absk">${{label}}</span><span class="wv-cmp2-abscount">${{lines.length}}</span></div>${{lines.join('')}}</div>` : '';
  }};
  const abs = p.absences || {{}};
  return grp('TEAMMATES OUT', abs.teammates) + grp('OPP DEFENSE OUT', abs.opponents);
}}

// Derive every comparable field for one player (values + a sortable number
// where a winner makes sense).
function wvCmpDerive(p) {{
  const c = p.consistency, cOk = c && !c.small_sample;
  const yr = cOk && c.season ? '<sup class="wv-yr" title="from the ' + c.season + ' season">’' + String(c.season).slice(-2) + '</sup>' : '';
  const pk = !cOk ? '' : (c.label === 'Steady' ? 'steady'
    : c.label === 'Volatile' ? 'volatile'
    : c.label === 'Boom or bust' ? 'boombust' : 'balanced');
  const env = p.weather || p.game_env;
  const olNum = p.oline && p.oline.primary_value != null ? Number(p.oline.primary_value) : null;
  let olTxt = '–';
  if (olNum != null) {{
    const olLbl = p.oline.primary === 'pass_block' ? 'pass blk'
      : p.oline.primary === 'run_block' ? 'run blk'
      : (p.position === 'RB' ? 'run blk'
        : (p.position === 'QB' || p.position === 'WR' || p.position === 'TE') ? 'pass blk' : 'o-line');
    const olRk = p.oline.primary_rank ? ' (#' + p.oline.primary_rank + ')' : '';
    olTxt = Math.round(olNum) + ' ' + olLbl + olRk;
  }}
  return {{
    proj:     p.proj_pts > 0 ? p.proj_pts : null,
    l4:       p.last4_ppg > 0 ? p.last4_ppg : (p.season_ppg > 0 ? p.season_ppg : null),
    floorNum: cOk ? c.floor : null,
    ceilNum:  cOk ? c.ceiling : null,
    flCeil:   cOk ? (c.floor + '–' + c.ceiling + yr) : '–',
    profile:  cOk ? `<span class="wv-ss-cons wv-ss-cons-${{pk}}">${{c.label}}</span>` : '–',
    boomBust: cOk ? (Math.round(c.boom_rate * 100) + '% / ' + Math.round(c.bust_rate * 100) + '%') : '–',
    opp:      p.opponent || (p.on_bye ? 'BYE' : '–'),
    def:      p.fpts_against > 0 ? `${{p.fpts_against}} pts` : (p.on_bye ? 'BYE' : '–'),
    defCls:   wvMuClass(p.def_rank, p.def_total),
    mu:       (!p.on_bye ? wvMuChip(p.def_rank, p.def_total) : '') || (p.on_bye ? '–' : 'No data'),
    playsFaced: (p.play_volume && p.play_volume.plays_faced_pg != null) ? p.play_volume.plays_faced_pg : null,
    playsVsAvg: (p.play_volume && p.play_volume.vs_avg != null) ? p.play_volume.vs_avg : null,
    playsL4:    (p.play_volume && p.play_volume.plays_faced_l4_pg != null) ? p.play_volume.plays_faced_l4_pg : null,
    vegasNum: p.implied_total != null ? p.implied_total : null,
    vegas:    p.implied_total != null ? (p.implied_total + ' implied') : '–',
    olineNum: olNum,
    oline:    olTxt,
    venue:    env ? `<span class="wv-ss-env wv-ss-env-${{env.kind}}">${{env.label}}</span>` : (p.on_bye ? 'BYE' : '–'),
    value:    p.value > 0 ? Math.round(p.value) : null,
    rank:     p.pos_rank_label || '–',
  }};
}}

// Signed "vs NFL average" for the neutral play-volume compare row (e.g. -6.1 /
// +1.7). Null renders as a dash so the row drops when neither side has data.
function wvFmtVsAvg(v) {{
  if (v == null) return '–';
  return (v > 0 ? '+' : '') + v.toFixed(1);
}}

// Winner classes for a pair of numeric values (higher is better by default).
function wvWinPair(av, bv, higher) {{
  if (av == null || bv == null || av === bv) return ['', ''];
  const aBetter = (higher === false) ? av < bv : av > bv;
  return aBetter ? ['wv-compare-win', 'wv-compare-lose'] : ['wv-compare-lose', 'wv-compare-win'];
}}

// Position-tinted rank chip (QB38, WR12…) for the compare header.
var WV_POS_COL = {{ QB: '#3b82f6', RB: '#22c55e', WR: '#f59e0b', TE: '#8b5cf6', K: '#14b8a6', DEF: '#64748b' }};
function wvPosChip(p) {{
  const lbl = p.pos_rank_label || p.position || '';
  if (!lbl) return '';
  const c = WV_POS_COL[p.position] || 'var(--text-muted)';
  return '<span class="wv-cmp-poschip" style="color:' + c + ';background:color-mix(in srgb,' + c + ' 15%,transparent);">' + lbl + '</span>';
}}

// Human-readable reasons the winner (side wi) beat the loser, drawn from the
// same factor breakdown the score is built from, so the "why" always agrees
// with the pick. Sorted by each factor's actual impact on the score.
// Matchup is intentionally omitted: weekly projections already include the
// opponent, so it is not part of the score product.
function wvVerdictReasons(a, b, wi) {{
  const fw = (wi === 0 ? a : b).score_factors || {{}};
  const fl = (wi === 0 ? b : a).score_factors || {{}};
  const cand = [];
  const projW = fw.proj || 0, projL = fl.proj || 0;
  if (projW > projL) {{
    cand.push({{ imp: projL > 0 ? projW / projL : 2, txt: 'higher projection (+' + (projW - projL).toFixed(1) + ')' }});
  }}
  const mult = [
    ['floor',   'a safer floor'],
    ['form',    'better recent form'],
    ['usage',   'a rising role'],
    ['vegas',   'a higher team total'],
    ['weather', 'a cleaner forecast'],
    ['avail',   'fewer injury concerns'],
    ['oline',   'a stronger offensive line'],
  ];
  mult.forEach(f => {{
    let mw = fw[f[0]] != null ? fw[f[0]] : 1, ml = fl[f[0]] != null ? fl[f[0]] : 1;
    if (f[0] === 'vegas') {{
      // The score factor is a position-adjusted multiplier, but this reason
      // names the higher *team total*: compare implied totals directly. A
      // milder RB haircut can otherwise outrank a genuinely higher WR total.
      const tw = (wi === 0 ? a : b).implied_total, tl = (wi === 0 ? b : a).implied_total;
      if (tw == null || tl == null) return;
      mw = tw; ml = tl;
    }}
    if (mw > ml + 1e-9) cand.push({{ imp: ml > 0 ? mw / ml : 2, txt: f[1] }});
  }});
  cand.sort((x, y) => y.imp - x.imp);
  return cand.slice(0, 2).map(c => c.txt);
}}

// The advisor's call: the single unified start_score decides it -- the exact same
// score behind the START badges and the optimal-lineup banner, so the three can
// never contradict each other. Returns the winning side plus the one or two
// signals that most decided it, or a toss-up when the scores are level.
function wvVerdict(a, b) {{
  const sa = a.start_score, sb = b.start_score;
  if (sa == null || sb == null) return null;
  if (Math.abs(sa - sb) < 0.1) return {{ idx: null }};
  const wi = sa > sb ? 0 : 1;
  return {{ idx: wi, reasons: wvVerdictReasons(a, b, wi) }};
}}

// ── Verdict-first compare ─────────────────────────────────────────────────────
// The verdict leads, then the deciding factors as visual bars, then the full
// comparison table behind one tap. The winner is the unified start_score; the
// reasons come from its score_factors breakdown.
function wvCmpBar(label, aVal, bVal) {{
  if (aVal == null || bVal == null) return '';
  const total = Number(aVal) + Number(bVal);
  const aPct = total > 0 ? Math.max(4, Math.min(96, Number(aVal) / total * 100)) : 50;
  const bPct = 100 - aPct;
  const fmt = v => (Math.round(v * 10) / 10);
  return `<div class="wv-cmp2-factor"><div class="fl">${{label}}</div>` +
    `<div class="wv-cmp2-bar-row"><span class="vn">${{fmt(aVal)}}</span>` +
    `<span class="wv-cmp2-track"><i class="a" style="width:${{aPct.toFixed(1)}}%"></i><i class="b" style="width:${{bPct.toFixed(1)}}%"></i></span>` +
    `<span class="vn r">${{fmt(bVal)}}</span></div></div>`;
}}

// Numeric pair behind a verdict reason, for the factor bars. Reasons without
// a clean numeric pair (weather, availability) return null and are skipped.
function wvCmpReasonBar(reasonTxt, da, db) {{
  const t = reasonTxt || '';
  if (t.indexOf('higher projection') === 0) return ['PROJECTION', da.proj, db.proj];
  if (t === 'a safer floor') return ['FLOOR', da.floorNum, db.floorNum];
  if (t === 'better recent form') return ['RECENT FORM (L4 PPG)', da.l4, db.l4];
  if (t === 'a higher team total') return ['VEGAS TOTAL', da.vegasNum, db.vegasNum];
  if (t === 'a stronger offensive line') return ['O-LINE', da.olineNum, db.olineNum];
  return null;
}}

function wvToggleCmpFull(btn) {{
  const full = document.getElementById('wvCmpFull');
  if (!full) return;
  const open = full.style.maxHeight && full.style.maxHeight !== '0px';
  full.style.maxHeight = open ? '0px' : full.scrollHeight + 'px';
  btn.setAttribute('aria-expanded', open ? 'false' : 'true');
  btn.textContent = open ? btn.dataset.label : 'Hide full comparison';
}}

function wvRenderCompare() {{
  const panel = document.getElementById('wvComparePanel');
  const a = wvCompare[0], b = wvCompare[1];
  if (!a || !b) {{ panel.style.display = 'none'; return; }}
  panel.style.display = 'block';

  const da = wvCmpDerive(a), db = wvCmpDerive(b);
  // True when a value carries no data, so a row where both sides are empty can
  // be dropped instead of printing a lonely pair of dashes.
  const isEmpty = (v) => {{
    if (v == null) return true;
    const t = String(v).replace(/<[^>]*>/g, '').trim();
    return t === '' || t === '–' || t === '-';
  }};
  // Shared single label per metric: value(a) · LABEL · value(b). Winning side's
  // value is pilled via .wv-cmp-v; rows empty on both sides are skipped.
  function row(label, aHtml, bHtml, aCls, bCls) {{
    if (isEmpty(aHtml) && isEmpty(bHtml)) return '';
    return '<div class="wv-cmp-row">' +
      '<span class="wv-cmp-a ' + (aCls || '') + '"><span class="wv-cmp-v">' + aHtml + '</span></span>' +
      '<span class="wv-cmp-lbl">' + label + '</span>' +
      '<span class="wv-cmp-b ' + (bCls || '') + '"><span class="wv-cmp-v">' + bHtml + '</span></span>' +
      '</div>';
  }}
  const dash = (v) => (v == null ? '–' : v);
  const wProj = wvWinPair(da.proj, db.proj, true);
  const wL4   = wvWinPair(da.l4, db.l4, true);
  const wVal  = wvWinPair(da.value, db.value, true);
  const wFl   = wvWinPair(da.floorNum, db.floorNum, true);
  const wVeg  = wvWinPair(da.vegasNum, db.vegasNum, true);
  const wOline = wvWinPair(da.olineNum, db.olineNum, true);
  // Position-relative 0-100 Start/Sit index (same one the player modal / Compare
  // page show). Null when the week's position pool was unavailable to build
  // the anchor. NOTE: the index is percentile-within-position, while the
  // verdict uses the raw start_score -- so across positions they can disagree
  // (a 73rd-pct WR can have a lower raw score than a 71st-pct RB). The label
  // names the positions when they differ so the bar never reads as head-to-head.
  const idxA = (a.start_score_pct == null ? null : Math.round(a.start_score_pct));
  const idxB = (b.start_score_pct == null ? null : Math.round(b.start_score_pct));
  const wIdx = wvWinPair(idxA, idxB, true);
  const _idxLabel = (a.position && b.position && a.position !== b.position)
    ? 'START/SIT INDEX · ' + a.position + ' vs ' + b.position + ' pct'
    : 'START/SIT INDEX';

  const sub = (p) => [p.team, p.position, p.opponent || (p.on_bye ? 'BYE' : '')].filter(Boolean).join(' · ');

  // Recommendation banner up top -- the reason people opened the advisor.
  // The single unified start_score decides it.
  const v = wvVerdict(a, b);
  let verdictHtml = '';
  let factorBars = '';
  if (v && v.idx != null) {{
    const w = v.idx === 0 ? a : b;
    const wName = wvLastName(w.name).toUpperCase();
    let why = v.reasons.join(' and ');
    why = why.charAt(0).toUpperCase() + why.slice(1);
    verdictHtml =
      '<div class="wv-cmp2-verdict">' +
        '<span class="wv-cmp2-pill">START</span>' +
        '<span><span class="wv-cmp2-name">' + w.name + '</span>' +
        '<span class="wv-cmp2-why">' + why + '.</span></span>' +
      '</div>';
    // Deciding factors as bars: the top reasons with numeric pairs, led by
    // the unified Start/Sit index itself.
    const bars = [wvCmpBar(_idxLabel, idxA, idxB)];
    (v.reasons || []).slice(0, 2).forEach(r => {{
      const rb = wvCmpReasonBar(r, da, db);
      if (rb) bars.push(wvCmpBar('WHY ' + wName + ' WINS · ' + rb[0], rb[1], rb[2]));
    }});
    const barsHtml = bars.filter(Boolean).join('');
    if (barsHtml) factorBars = `<div class="wv-cmp2-factors">${{barsHtml}}</div>`;
  }} else if (v) {{
    verdictHtml =
      '<div class="wv-cmp2-verdict toss">' +
        '<span class="wv-cmp2-pill">TOSS-UP</span>' +
        '<span><span class="wv-cmp2-why">Nearly identical outlook - go with your gut.</span></span>' +
      '</div>';
    const idxBar = wvCmpBar(_idxLabel, idxA, idxB);
    if (idxBar) factorBars = `<div class="wv-cmp2-factors">${{idxBar}}</div>`;
  }}

  const headCard = (p, dp, isWinner) => `
    <div class="wv-cmp2-head${{isWinner ? ' winner' : ''}}">
      <div class="nm">${{p.name}}</div>
      <div class="mt">${{sub(p)}}</div>
      <div class="pj">${{dp.proj != null ? dp.proj : '–'}}</div>
      <div class="pl">PROJ</div>
    </div>`;
  const winnerIdx = (v && v.idx != null) ? v.idx : -1;

  // Range: both floor-to-ceiling bars on ONE shared scale, labels in the
  // reserved lines wvRangeBar provides (Proj above, L4 below, clear gap
  // before the next player's name line).
  let rangeHtml = '';
  if (da.floorNum != null && da.ceilNum != null && db.floorNum != null && db.ceilNum != null) {{
    const rLo = Math.floor(Math.min(da.floorNum, db.floorNum)) - 2;
    const rHi = Math.ceil(Math.max(da.ceilNum, db.ceilNum)) + 2;
    const rangeRow = (p, dp) => `
      <div class="wv-cmp-range-row">
        <div class="wv-rg-head"><span class="wv-rg-name">${{p.name}}</span><span>Floor ${{dp.floorNum}} · Ceil ${{dp.ceilNum}}</span>${{p.consistency && p.consistency.label ? `<span class="wv-ev-profile">Profile ${{p.consistency.label}}</span>` : ''}}</div>
        ${{wvRangeBar({{ floor: dp.floorNum, ceiling: dp.ceilNum, proj: dp.proj, l4: dp.l4, lo: rLo, hi: rHi }})}}
      </div>`;
    rangeHtml = `<div class="wv-cmp-sec"><div class="wv-cmp-sec-h">RANGE</div>`
      + rangeRow(a, da) + rangeRow(b, db)
      + `<div class="wv-rg-axis"><span>${{rLo}} pts</span><span>${{rHi}} pts</span></div></div>`;
  }}

  // Game context: grouped shared-label rows. Context is not the score, so
  // these rows carry no winner highlighting (the matchup dot keeps its tier
  // colour). The same rows leave the flat full table below.
  const muTxtA = wvSsMatchupChip(a.def_rank, a.def_total) || da.mu;
  const muTxtB = wvSsMatchupChip(b.def_rank, b.def_total) || db.mu;
  const ctxRows =
    row('Matchup', muTxtA, muTxtB) +
    row('Venue', wvSsVenueText(a) || da.venue, wvSsVenueText(b) || db.venue) +
    row('Opp plays faced/game', da.playsFaced != null ? da.playsFaced + '/gm' : null, db.playsFaced != null ? db.playsFaced + '/gm' : null) +
    row('vs. NFL average', wvFmtVsAvg(da.playsVsAvg), wvFmtVsAvg(db.playsVsAvg));
  // Absences live in Game context too, grouped per player under the shared
  // rows; the head cards stay at name + meta + proj, as mocked. The section
  // renders when either the shared rows or any absence group has content.
  const absGroup = (p) => {{
    const inner = wvCmpAbsences(p);
    return inner ? `<div class="wv-cmp-abs"><div class="wv-cmp-abs-name">${{p.name}}</div>${{inner}}</div>` : '';
  }};
  const absHtml = absGroup(a) + absGroup(b);
  // Column heads inside the section, so the shared rows below are never a
  // guess about which side is which.
  const ctxHead = ctxRows
    ? `<div class="wv-cmp-row wv-cmp-head wv-cmp-ctx-head"><span class="wv-cmp-a">${{a.name}}</span><span class="wv-cmp-lbl">VS</span><span class="wv-cmp-b">${{b.name}}</span></div>` : '';
  const ctxHtml = (ctxRows || absHtml)
    ? `<div class="wv-cmp-sec"><div class="wv-cmp-sec-h">GAME CONTEXT</div>`
      + (ctxRows ? `<div class="wv-cmp">${{ctxHead}}${{ctxRows}}</div>` : '') + absHtml + `</div>` : '';

  const fullRows =
    row('Start/Sit index', dash(idxA), dash(idxB), wIdx[0], wIdx[1]) +
    row('Proj PPG', dash(da.proj), dash(db.proj), wProj[0], wProj[1]) +
    row('L4 PPG', dash(da.l4), dash(db.l4), wL4[0], wL4[1]) +
    row('Value', dash(da.value), dash(db.value), wVal[0], wVal[1]) +
    row('Floor–Ceil', da.flCeil, db.flCeil, wFl[0], wFl[1]) +
    row('Profile', da.profile, db.profile) +
    row('Boom / Bust', da.boomBust, db.boomBust) +
    row('Opponent', da.opp, db.opp) +
    row('Def vs pos', da.def, db.def, da.defCls, db.defCls) +
    row('Last 4 games', dash(da.playsL4), dash(db.playsL4)) +
    row('Vegas total', da.vegas, db.vegas, wVeg[0], wVeg[1]) +
    row('O-Line', da.oline, db.oline, wOline[0], wOline[1]);
  const fullCount = (fullRows.match(/wv-cmp-row/g) || []).length;

  const pickChip = (p, slot) => p
    ? `<span class="wv-cmp-pick"><span>${{p.name}}</span><button type="button" class="wv-cmp-pick-x" aria-label="Remove ${{p.name}} from comparison" onclick="wvRemoveCompareSlot(${{slot}})">&times;</button></span>` : '';

  panel.innerHTML = `
    <div class="wv-compare-panel">
      <div class="wv-compare-header">
        <span class="wv-cmp-title">Compare</span>
        <span class="wv-cmp-picks">${{pickChip(a, 0)}}${{pickChip(b, 1)}}</span>
        <button type="button" class="wv-cmp-clear" onclick="wvClearCompare()">Clear</button>
      </div>
      ${{verdictHtml}}
      <div class="wv-cmp2-heads">
        ${{headCard(a, da, winnerIdx === 0)}}
        <div class="wv-cmp2-vs">VS</div>
        ${{headCard(b, db, winnerIdx === 1)}}
      </div>
      ${{factorBars}}
      ${{rangeHtml}}
      ${{ctxHtml}}
      <button type="button" class="wv-cmp2-more" aria-expanded="false" data-label="Full comparison · ${{fullCount}} stats" onclick="wvToggleCmpFull(this)">Full comparison · ${{fullCount}} stats</button>
      <div class="wv-cmp2-full" id="wvCmpFull">
        <div class="wv-cmp">${{fullRows}}</div>
      </div>
    </div>`;
}}


function wvClearCompare() {{
  wvCompare = [null, null];
  wvRenderCompare();
  wvRenderStartSit();
}}

function wvSyncPosPills() {{
  const req = wvStartSitData._lineup_requirements || {{}};
  const pos = wvStartSitData.positions || {{}};
  wvUsesK = wvUsesK || (req.K > 0) || ((pos.K || []).length > 0);
  wvUsesDef = wvUsesDef || (req.DEF > 0) || ((pos.DEF || []).length > 0);
  wvSyncKdPills();
}}

function wvStartSitPositions() {{
  if (wvCurrentPos !== 'ALL') return [wvCurrentPos];
  const keys = ['QB','RB','WR','TE'];
  const pos = wvStartSitData.positions || {{}};
  if ((pos.K || []).length) keys.push('K');
  if ((pos.DEF || []).length) keys.push('DEF');
  return keys;
}}

// ── Compact Start/Sit list ────────────────────────────────────────────────────
// Verdict + projection + one-line matchup is the whole row. Evidence
// (floor/ceiling, L4 PPG, Vegas, opp plays faced, profile, injury) expands on
// tap. The group verdict answers the decision before any row is read.
function wvLastName(full) {{
  const parts = String(full || '').trim().split(/\\s+/);
  const suffix = /^(II|III|IV|V|JR|SR)\\.?$/i;
  while (parts.length > 1 && suffix.test(parts[parts.length - 1])) parts.pop();
  return parts.length ? parts[parts.length - 1] : (full || '');
}}

// "Start Walker and Warren. Flex Love over Judkins." Derived from the same
// server flags as the badges, so it can never contradict them.
function wvSsGroupVerdict(players) {{
  const starts = players.filter(p => p.start === true);
  const flexStarts = players.filter(p => p.flex_start === true);
  const benchFlex = players.find(p => p.flex_eligible === true && p.start !== true && p.flex_start !== true);
  const bits = [];
  if (starts.length) {{
    const names = starts.map(p => '<b>' + wvLastName(p.name) + '</b>');
    bits.push('Start ' + (names.length > 1
      ? names.slice(0, -1).join(', ') + ' and ' + names[names.length - 1]
      : names[0]) + '.');
  }}
  if (flexStarts.length) {{
    const names = flexStarts.map(p => '<b>' + wvLastName(p.name) + '</b>').join(' and ');
    bits.push('Flex ' + names + (benchFlex ? ' over ' + wvLastName(benchFlex.name) : '') + '.');
  }}
  players.filter(p => p.guest && p.would_start).forEach(function(g) {{
    bits.push('Guest <b>' + wvLastName(g.name) + '</b> starts over your ' + (g.guest_slot || '') + '.');
  }});
  return bits.length ? `<div class="wv-cx-verdict">${{bits.join(' ')}}</div>` : '';
}}

function wvSsMatchupChip(rank, total) {{
  if (!rank || !total) return '';
  const pct = rank / total;
  // Four tiers on the sched_rank_color ease scale (#1 = easiest).
  const tier = pct <= 0.25 ? 1 : pct <= 0.5 ? 2 : pct <= 0.75 ? 3 : 4;
  const lbl = tier === 1 ? 'easiest' : tier === 2 ? 'favorable' : tier === 3 ? 'tough' : 'hardest';
  // Dot + plain text, not a filled pill: the verdict badge is the only pill
  // left on the row (the filled .wv-cx-chip stays for waiver rows).
  return `<span class="wv-ss-mu mt${{tier}}"><span class="wv-ss-dot" aria-hidden="true"></span>#${{rank}} ${{lbl}}</span>`;
}}

// Demotion reasons the start/sit score can dock a player for. The row only
// ever chipped "low_total"; the rest were computed but never shown.
var WV_DEMOTION_LABELS = {{
  low_total: 'Low team total',
  weather: 'Bad weather',
  oline: 'Weak O-line',
  low_play_volume: 'Slow pace',
  volatile_role: 'Volatile role',
}};

// Short display labels for the multipliers behind one player's start/sit
// score. Same factor set wvVerdictReasons names on the compare card, plus
// the three it omits (oline, expected_plays, role).
var WV_SS_FACTOR_LABELS = {{
  floor: 'Floor',
  form: 'Form',
  usage: 'Usage',
  vegas: 'Vegas',
  weather: 'Weather',
  avail: 'Availability',
  oline: 'O-line',
  expected_plays: 'Pace',
  role: 'Role',
}};

// "WHY" line for the tap-to-expand evidence: the score factors that moved
// this player most, as +/- percentages. Only meaningful moves (>=1%),
// sorted by absolute impact, top 4.
function wvSsWhyLine(p) {{
  const f = p.score_factors || {{}};
  const rows = [];
  for (const key of Object.keys(WV_SS_FACTOR_LABELS)) {{
    const m = Number(f[key]);
    if (!isFinite(m)) continue;
    const pct = (m - 1) * 100;
    if (Math.abs(m - 1) < 0.01) continue;
    rows.push({{
      imp: Math.abs(m - 1),
      txt: WV_SS_FACTOR_LABELS[key] + ' ' + (pct >= 0 ? '+' : '-') + Math.abs(pct).toFixed(0) + '%',
    }});
  }}
  rows.sort((a, b) => b.imp - a.imp);
  return rows.slice(0, 4).map(r => r.txt).join(' · ');
}};

// Shared factor rows for the evidence "Why this call" section: the score
// factors that moved this player most (>=1%), sorted by absolute impact,
// top 4. wvSsWhyLine above is the compact text form of the same rows.
function wvSsFactors(p) {{
  const f = p.score_factors || {{}};
  const rows = [];
  for (const key of Object.keys(WV_SS_FACTOR_LABELS)) {{
    const m = Number(f[key]);
    if (!isFinite(m)) continue;
    const pct = (m - 1) * 100;
    if (Math.abs(m - 1) < 0.01) continue;
    rows.push({{ label: WV_SS_FACTOR_LABELS[key], pct, imp: Math.abs(m - 1) }});
  }}
  rows.sort((a, b) => b.imp - a.imp);
  return rows.slice(0, 4);
}}

// Plain sentence form of the factor rows: the strongest positive factors
// carry the call, the strongest negatives drag on it.
function wvSsWhySentence(rows) {{
  const pos = rows.filter(r => r.pct > 0);
  const neg = rows.filter(r => r.pct < 0);
  const bits = [];
  if (pos.length) {{
    const names = pos.slice(0, 2).map(r => r.label).join(' and ');
    bits.push(names + (pos.length > 1 ? ' carry it.' : ' carries it.'));
  }}
  if (neg.length) {{
    const names = neg.slice(0, 2).map(r => r.label).join(' and ');
    bits.push(names + (neg.length > 1 ? ' drag a little.' : ' drags a little.'));
  }}
  return bits.join(' ');
}}

// One floor-to-ceiling bar with reserved label lines: the Proj label sits
// in a fixed-height line ABOVE the bar and the L4 label in a fixed-height
// line BELOW it, so labels can never collide with a neighbouring row.
// Label positions are clamped to the bar width.
function wvRangeBar(o) {{
  const span = (o.hi - o.lo) || 1;
  const pct = (v) => Math.max(0, Math.min(100, (v - o.lo) / span * 100));
  const lbl = (v) => Math.max(7, Math.min(93, pct(v)));
  const fl = pct(o.floor), ce = pct(o.ceiling);
  const projLbl = (o.proj != null && o.proj > 0)
    ? `<span class="wv-rg-proj-lbl" style="left:${{lbl(o.proj).toFixed(1)}}%">Proj ${{o.proj}}</span>` : '';
  const l4Lbl = (o.l4 != null && o.l4 > 0)
    ? `<span class="wv-rg-l4-lbl" style="left:${{lbl(o.l4).toFixed(1)}}%">L4 ${{o.l4}}</span>` : '';
  const projDot = (o.proj != null && o.proj > 0)
    ? `<span class="wv-rg-proj-dot" style="left:${{pct(o.proj).toFixed(1)}}%"></span>` : '';
  const l4Dot = (o.l4 != null && o.l4 > 0)
    ? `<span class="wv-rg-l4-dot" style="left:${{pct(o.l4).toFixed(1)}}%"></span>` : '';
  return `<div class="wv-rg"><div class="wv-rg-lbl-line">${{projLbl}}</div>`
    + `<div class="wv-rg-bar"><span class="wv-rg-fill" style="left:${{fl.toFixed(1)}}%;width:${{Math.max(2, ce - fl).toFixed(1)}}%"></span>${{l4Dot}}${{projDot}}</div>`
    + `<div class="wv-rg-lbl-line">${{l4Lbl}}</div></div>`;
}}

// "Home · 22 mph wind" style venue line: home/away decoded from the matchup
// label ("vs X" = home, "@ X" = away), then the specific weather label when
// the game has notable weather, else the static dome/cold venue tag.
function wvSsVenueText(p) {{
  if (!p || p.on_bye) return '';
  const opp = p.opponent || '';
  const ha = opp.indexOf('vs ') === 0 ? 'Home' : (opp.indexOf('@ ') === 0 ? 'Away' : '');
  const wx = (p.weather && p.weather.label) || (p.game_env && p.game_env.label) || '';
  const parts = [];
  if (ha) parts.push(ha);
  if (wx) parts.push(wx);
  return parts.join(' · ');
}}

// Evidence grid for one player, regrouped into three stacked sections:
// Why this call (sentence + factor bars), Range (one floor-to-ceiling bar),
// Game context (one fact per row). Only sections and rows with data render.
function wvSsEvidence(p) {{
  const secs = [];
  const c = p.consistency;

  // A. Why this call.
  const factors = wvSsFactors(p);
  if (factors.length) {{
    const maxPct = Math.max(10, ...factors.map(r => Math.abs(r.pct)));
    const bars = factors.map(r => {{
      const w = Math.min(50, Math.abs(r.pct) / maxPct * 50);
      const fill = r.pct >= 0
        ? `<span class="wv-ev-fill pos" style="left:50%;width:${{w.toFixed(1)}}%"></span>`
        : `<span class="wv-ev-fill neg" style="left:${{(50 - w).toFixed(1)}}%;width:${{w.toFixed(1)}}%"></span>`;
      return `<div class="wv-ev-factor"><span class="wv-ev-flabel">${{r.label}}</span><span class="wv-ev-track">${{fill}}</span><span class="wv-ev-fval">${{r.pct >= 0 ? '+' : '-'}}${{Math.abs(r.pct).toFixed(0)}}%</span></div>`;
    }}).join('');
    const sentence = wvSsWhySentence(factors);
    secs.push(`<div class="wv-ev-sec"><div class="wv-ev-h">WHY THIS CALL</div>`
      + (sentence ? `<div class="wv-ev-sentence">${{sentence}}</div>` : '') + bars + `</div>`);
  }}

  // B. Range: one visual floor-to-ceiling bar, proj marker, L4 dot.
  if (c && !c.small_sample && c.floor != null && c.ceiling != null) {{
    const l4 = p.last4_ppg > 0 ? p.last4_ppg : null;
    const vals = [c.floor, c.ceiling];
    if (p.proj_pts > 0) vals.push(p.proj_pts);
    if (l4) vals.push(l4);
    const lo = Math.floor(Math.min(...vals)) - 3;
    const hi = Math.ceil(Math.max(...vals)) + 3;
    const profile = c.label ? `<span class="wv-ev-profile">Profile ${{c.label}}</span>` : '';
    secs.push(`<div class="wv-ev-sec"><div class="wv-ev-h">RANGE</div>`
      + `<div class="wv-rg-head"><span>Floor ${{c.floor}} · Ceil ${{c.ceiling}}</span>${{profile}}</div>`
      + wvRangeBar({{ floor: c.floor, ceiling: c.ceiling,
          proj: p.proj_pts > 0 ? p.proj_pts : null, l4, lo, hi }})
      + `</div>`);
  }}

  // C. Game context: one fact per row, label left, value right.
  const ctxRow = (k, v, sub) =>
    `<div class="wv-ev-ctx-row">${{k}}<span class="wv-ev-v">${{v}}${{sub || ''}}</span></div>`;
  const ctx = [];
  // Venue: home/away from the matchup label plus specific weather when there
  // is any ("vs X" = home, "@ X" = away). Display only.
  const venueTxt = wvSsVenueText(p);
  if (venueTxt) {{
    ctx.push(ctxRow('<span class="wv-ev-k">VENUE</span>', venueTxt));
  }}
  if (p.implied_total != null) {{
    ctx.push(ctxRow('<span class="wv-ev-k">VEGAS</span>', `${{p.implied_total}} implied`));
  }}
  const pv = p.play_volume;
  if (pv && pv.plays_faced_pg != null) {{
    let sub = '';
    if (pv.vs_avg != null) {{
      const a = Math.abs(pv.vs_avg).toFixed(1);
      sub = `<span class="wv-ev-s">${{pv.vs_avg > 0 ? a + ' above' : (pv.vs_avg < 0 ? a + ' below' : 'at')}} NFL avg</span>`;
    }}
    ctx.push(ctxRow('<span class="wv-ev-k">OPP PLAYS FACED</span>', `${{pv.plays_faced_pg}}/gm`, sub));
  }}
  // Notable absences around this player's game. Display only: the score never
  // sees these (Sleeper's projections already price teammate injuries in).
  // Each absence gets its own row via the shared wvAbsLine helper: name and
  // muted reason on the left, status tag on the right. Entry text is
  // "Name (IR, Knee)".
  const absT = ((p.absences && p.absences.teammates) || []).map(a => a.text).filter(Boolean).map(wvAbsLine);
  const absO = ((p.absences && p.absences.opponents) || []).map(a => a.text).filter(Boolean).map(wvAbsLine);
  if (absT.length) {{
    ctx.push(ctxRow('<span class="wv-ev-k">TEAMMATES OUT</span>', absT.join('')));
  }}
  if (absO.length) {{
    ctx.push(ctxRow('<span class="wv-ev-k">OPP DEFENSE OUT</span>', absO.join('')));
  }}
  if (p.injury_status) {{
    const plan = p.return_plan;
    const sub = (plan && plan.verdict) ? `<span class="wv-ev-s">${{plan.verdict}}${{plan.weeks_label ? ' · ' + plan.weeks_label : ''}} (approx)</span>` : '';
    ctx.push(ctxRow('<span class="wv-ev-k">INJURY</span>', p.injury_status, sub));
  }}
  if (ctx.length) {{
    secs.push(`<div class="wv-ev-sec"><div class="wv-ev-h">GAME CONTEXT</div>${{ctx.join('')}}</div>`);
  }}
  if (!secs.length) return '';
  return `<div class="wv-cx-evidence">${{secs.join('')}}</div>`;
}}

function wvToggleSsRow(btn) {{
  const wrap = btn.closest('.wv-cx-row-wrap');
  if (!wrap) return;
  const detail = wrap.querySelector('.wv-cx-detail');
  if (!detail) return;
  const open = wrap.classList.toggle('wv-cx-expanded');
  btn.setAttribute('aria-expanded', open ? 'true' : 'false');
  detail.style.maxHeight = open ? detail.scrollHeight + 'px' : '0px';
}}
function wvRenderStartSit() {{
  const el = document.getElementById('wvStartSit');
  const positions = wvStartSitPositions();
  const reqs = wvStartSitData._lineup_requirements || {{}};

  const sections = positions.map(pos => {{
    const players = (wvStartSitData.positions || {{}})[pos] || [];
    if (!players.length) return '';

    // Guests always show (they were added on purpose); the top-8 cap
    // applies to roster rows only.
    let _rosterShown = 0;
    const shown = players.filter(p => p.guest || (++_rosterShown <= 8));
    let benchLineDone = false;
    const rows = shown.map(p => {{
      const isStart     = p.start === true;
      const isFlexStart = p.flex_start === true;
      const isFlex      = p.flex_eligible === true && !isStart;
      const isBye       = p.on_bye === true;
      const isStarter   = isStart || isFlexStart;

      // BENCH LINE goes between the last starter and the first benched player.
      let sep = '';
      if (!isStarter && !isBye && !benchLineDone) {{
        // Only draw it when there was at least one starter above.
        const hadStarter = shown.some(q => q.start === true || q.flex_start === true);
        if (hadStarter) sep = '<div class="wv-cx-benchline">BENCH LINE</div>';
        benchLineDone = true;
      }}

      const badge = isBye
        ? '<span class="wv-cx-badge wv-cx-bye">BYE</span>'
        : isFlexStart
          ? '<span class="wv-cx-badge wv-cx-flexstart">FLEX</span>'
          : isStart
            ? '<span class="wv-cx-badge wv-cx-start">START</span>'
            : isFlex
              ? '<span class="wv-cx-badge wv-cx-flexq">FLEX?</span>'
              : '<span class="wv-cx-badge wv-cx-sit">SIT</span>';

      const injBadge = wvInjBadge(p.injury_status);
      const qbChip = wvQbChip(p);
      const newsChip = wvNewsChip(p);
      const roleChip = wvRoleChip(p);
      const jobLabel = wvRoleLabelText(p.player_id);
      const jobLabelHtml = jobLabel ? `<span class="wv-cx-role">${{jobLabel}}</span>` : '';
      const escName = (p.name || '').replace(/'/g, "\\'");
      const matchup = p.opponent
        ? `${{p.opponent}} ${{wvSsMatchupChip(p.def_rank, p.def_total)}}` : '';
      // Weather demotions name the specific condition ("22 mph wind") instead
      // of the generic "Bad weather" chip when the row carries a label.
      const demoteLbl = (p.demotion === 'weather' && p.weather && p.weather.label)
        ? p.weather.label
        : WV_DEMOTION_LABELS[p.demotion];
      const demoteChip = demoteLbl
        ? '<span class="wv-ss-demote"><span class="wv-ss-dot" aria-hidden="true"></span>' + demoteLbl + '</span>' : '';
      // Head-to-head win probability on the marginal call (server-flagged).
      const h2h = (isStart && p.close_call && p.close_call.win_prob != null)
        ? `<span class="wv-cx-h2h"><span class="bar"><i style="width:${{Math.round(p.close_call.win_prob * 100)}}%"></i></span><b>${{Math.round(p.close_call.win_prob * 100)}}%</b> to outscore ${{p.close_call.vs_name}}</span>`
        : '';
      const projBlock = (p.proj_pts > 0)
        ? `<span class="wv-cx-proj"><span class="wv-cx-proj-num">${{p.proj_pts}}</span><span class="wv-cx-proj-lbl">PROJ</span></span>`
        : '';
      const evidence = wvSsEvidence(p);
      const schedUrl = `${{wvLeaguePath('/schedule')}}?add=${{encodeURIComponent(p.player_id)}}`;

      // Quick-compare: once the first player is picked, every card shows a
      // compare button right on the row, so picking the second needs no
      // expanding. The already-picked card shows a filled check (tap removes).
      const qcPicked = wvIsSelected(p.player_id);
      const qcArmed = !!(wvCompare[0] && !wvCompare[1] && !qcPicked);
      const qcShow = qcPicked || qcArmed;
      const qcJson = JSON.stringify(p).replace(/"/g, '&quot;');
      const qcName = String(p.name || '').replace(/&/g, '&amp;').replace(/"/g, '&quot;');
      const qcBtn = qcShow
        ? `<button type="button" class="wv-cx-quickcmp${{qcPicked ? ' is-picked' : ''}}" aria-label="${{qcPicked ? 'Remove from comparison' : 'Compare'}} ${{qcName}}" onclick="wvToggleCompare(${{qcJson}})"><span aria-hidden="true">${{qcPicked ? '✓ Picked' : '+ Compare'}}</span></button>`
        : '';

      return sep + `
        <div class="wv-cx-row-wrap">
          <div class="wv-cx-rowline">
          <button type="button" class="wv-cx-row" aria-expanded="false"
              onclick="wvToggleSsRow(this)">
            ${{badge}}
            <span class="wv-cx-main">
              <span class="wv-cx-name">${{p.name}}${{p.guest ? `<span class="wv-cx-guest">GUEST · ${{wvEsc(p.owner_label || 'Free Agent')}}</span>` : ''}}${{injBadge}}${{qbChip}}${{newsChip}}${{roleChip}}${{jobLabelHtml}}</span>
              ${{matchup ? `<span class="wv-cx-why">${{matchup}}</span>` : ''}}
              ${{demoteChip ? `<span class="wv-cx-why">${{demoteChip}}</span>` : ''}}
              ${{p.guest && p.guest_note ? `<span class="wv-ss-guest-note">${{wvEsc(p.guest_note)}}</span>` : ''}}
              ${{p.flex_safeguard ? `<span class="wv-cx-why"><span class="wv-cx-k">Flex safeguard</span>Q tag: moved to FLEX so a late scratch can be covered by any RB/WR/TE.</span>` : ''}}
              ${{h2h}}
            </span>
            ${{projBlock}}
            ${{qcShow ? '' : '<span class="wv-cx-chev" aria-hidden="true">›</span>'}}
          </button>
          ${{qcBtn}}
          </div>
          <div class="wv-cx-detail">
            ${{evidence}}
            <div class="wv-cx-actions" onclick="event.stopPropagation()">
              <button type="button" class="wv-cx-act-primary" onclick="event.stopPropagation();openPlayerModal('${{p.player_id}}', '${{escName}}')">Open player</button>
              <button type="button" class="wv-cx-act-quiet" onclick="event.stopPropagation();window.location.href='${{schedUrl}}'">View schedule</button>
              <button type="button" class="wv-cx-act-quiet ${{wvIsSelected(p.player_id) ? 'selected' : ''}}"
                onclick="event.stopPropagation();wvToggleCompare(${{JSON.stringify(p).replace(/"/g, '&quot;')}})">${{wvIsSelected(p.player_id) ? '✓' : '+'}} Compare</button>
            </div>
          </div>
        </div>`;
    }}).join('');

    const slotCount = reqs[pos] || 1;
    const verdict = wvSsGroupVerdict(shown);
    return `<div class="wv-cx-group"><div class="wv-cx-group-head">` +
      `<div class="wv-cx-group-title">${{pos}} <span>(${{slotCount}} starter${{slotCount > 1 ? 's' : ''}})</span></div>` +
      verdict + `</div><div class="wv-cx-card">${{rows}}</div></div>`;
  }}).join('');

  // Lineup advice banner only makes sense across the whole lineup, so show it
  // when no single position is filtered.
  const advice = (wvCurrentPos === 'ALL') ? wvLineupAdvice() : '';
  if (sections) {{ el.innerHTML = advice + sections; }}
  else if (advice) {{ el.innerHTML = advice; }}
  else {{ window.brEmptyState(el, {{ icon: 'search', title: 'No roster data', message: 'We couldn’t find a lineup to analyze for this position.' }}); }}
  // Fresh rows may carry guest verdicts the chips could not show at add time.
  wvRenderGuestChips();
}}


// Optimal-lineup verdict: the points left on the bench vs the viewer's current
// starters, plus the specific swaps to fix it. Empty when the lineup is already
// optimal or the viewer has no starters set.
function wvLineupAdvice() {{
  const a = wvStartSitData.lineup_advice;
  if (!a || !a.has_current) return '';
  const esc = s => (s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;');
  const uncovered = (a.uncovered_starters || []).filter(Boolean);
  if (!a.swaps.length) {{
    // Never claim optimal on a partial evaluation: a starter with no
    // score row was not compared, so the honest state is "couldn't
    // evaluate", not a green check.
    if (uncovered.length || a.evaluated === false) {{
      const who = uncovered.length ? ` (${{uncovered.map(esc).join(', ')}})` : '';
      return `<div class="wv-ss-advice wv-ss-advice-warn"><div class="wv-ss-advice-head"><i class="fa-solid fa-triangle-exclamation" aria-hidden="true"></i> Couldn't evaluate every starter${{who}}, so this lineup isn't confirmed optimal.</div></div>`;
    }}
    if ((Number(a.delta) || 0) > 0) {{
      return `<div class="wv-ss-advice wv-ss-advice-warn"><div class="wv-ss-advice-head"><i class="fa-solid fa-arrow-trend-up" aria-hidden="true"></i> Nearly optimal. You're leaving <strong>${{Number(a.delta).toFixed(1)}}</strong> start-score points on the bench</div></div>`;
    }}
    return `<div class="wv-ss-advice wv-ss-advice-ok"><i class="fa-solid fa-circle-check" aria-hidden="true"></i> Your lineup is optimal. Start score ${{a.optimal_pts}}.</div>`;
  }}
  const swaps = a.swaps.slice(0, 4).map(s => {{
    const g = Number(s.gain) || 0;
    // Never prefix '+' onto a negative (that rendered as "+-5.0").
    const gainTxt = (g > 0 ? '+' : '') + g.toFixed(1);
    const gainCls = g < 0 ? ' wv-ss-swap-gain-neg' : '';
    const inPos = s.start && s.start.position ? ` <span class="wv-ss-swap-pos">${{esc(s.start.position)}}</span>` : '';
    const slot = s.slot || '';
    const slotNote = (slot && slot !== 'empty' && s.start && slot !== s.start.position)
      ? `<span class="wv-ss-swap-slot">${{esc(slot === 'SUPER_FLEX' ? 'SUPERFLEX' : slot)}}</span>` : '';
    if (!s.sit || !s.sit.name) {{
      return `<div class="wv-ss-swap">
        <span class="wv-ss-swap-in">${{esc(s.start.name)}}</span>${{inPos}}
        <span class="wv-ss-swap-arrow">into empty slot</span>
        ${{slotNote}}
        <span class="wv-ss-swap-gain${{gainCls}}">${{gainTxt}}</span>
      </div>`;
    }}
    const outPos = s.sit.position ? ` <span class="wv-ss-swap-pos">${{esc(s.sit.position)}}</span>` : '';
    return `<div class="wv-ss-swap">
      <span class="wv-ss-swap-in">${{esc(s.start.name)}}</span>${{inPos}}
      <span class="wv-ss-swap-arrow">over</span>
      <span class="wv-ss-swap-out">${{esc(s.sit.name)}}</span>${{outPos}}
      ${{slotNote}}
      <span class="wv-ss-swap-gain${{gainCls}}">${{gainTxt}}</span>
    </div>`;
  }}).join('');
  // A sub-point gain is a close call, not an optimal lineup: name it as
  // nearly optimal and still show the swap instead of hiding it.
  const headTxt = (a.delta < 1 ? 'Nearly optimal. ' : '') +
    `You're leaving <strong>${{a.delta.toFixed(1)}}</strong> start-score points on the bench`;
  const uncoveredNote = uncovered.length
    ? `<div class="wv-ss-advice-sub">Couldn't evaluate every starter (${{uncovered.map(esc).join(', ')}}), so this advice covers the rest of the lineup.</div>` : '';
  return `<div class="wv-ss-advice wv-ss-advice-warn">
    <div class="wv-ss-advice-head"><i class="fa-solid fa-arrow-trend-up" aria-hidden="true"></i> ${{headTxt}}</div>
    <div class="wv-ss-advice-sub">${{a.optimal_pts}} optimal vs ${{a.current_pts}} current lineup</div>
    ${{uncoveredNote}}
    ${{swaps}}
  </div>`;
}}

// ── Start/Sit tracking: how past advice graded out ─────────────────────────
// The snapshot for the current week is saved server-side when the options
// payload is built; past weeks grade against actuals. This panel stays
// hidden until at least one snapshot exists, and never blocks the board.
var wvTrackingLoaded = false;
function wvLoadTracking() {{
  if (wvTrackingLoaded) return;
  wvTrackingLoaded = true;
  fetch(`/api/start-sit-tracking?platform=${{WV_PLATFORM}}&league_id=${{WV_LEAGUE_ID}}&season=${{WV_SEASON}}`)
    .then(r => r.json())
    .then(d => wvRenderTracking(d))
    .catch(() => {{}});
}}
function wvRenderTracking(d) {{
  const el = document.getElementById('wvSsTracking');
  if (!el || !d || d.state === 'sign_in_required' || d.state === 'team_not_linked'
      || d.state === 'temporarily_unavailable' || d.state === 'no_snapshots') {{
    if (el) el.innerHTML = '';
    return;
  }}
  const esc = s => (s == null ? '' : String(s)).replace(/&/g,'&amp;').replace(/</g,'&lt;');
  const fmt = v => (v == null ? 'n/a' : Number(v).toFixed(1));
  const s = d.season || {{}};
  let head = '';
  if (d.state === 'graded') {{
    const delta = s.advice_delta;
    const deltaTxt = delta == null ? '' :
      ` Advice vs the lineup you had set: <b>${{delta > 0 ? '+' : ''}}${{fmt(delta)}}</b> points over ${{s.weeks_graded}} week${{s.weeks_graded === 1 ? '' : 's'}}.`;
    head = `<div class="wv-ss-track-sub">Recommended lineups scored ${{fmt(s.recommended_actual)}} of ${{fmt(s.optimal_actual)}} optimal (${{fmt(s.efficiency)}}% efficiency).${{deltaTxt}}` +
      ` Swaps ${{s.swap_record.hits}} of ${{s.swap_record.total}} hit. Close calls ${{s.close_record.hits}} of ${{s.close_record.total}} hit.</div>`;
  }} else {{
    head = `<div class="wv-ss-track-sub">Your Week ${{(d.pending_weeks || [])[0] || ''}} advice is saved. Grades land here after the week finals.</div>`;
  }}
  const calib = (d.calibration || []).filter(c => c.n >= 2).map(c =>
    `<div class="wv-ss-track-note">Close calls with a ${{esc(c.band)}} start score: starter won ${{c.hits}} of ${{c.n}} (${{fmt(c.hit_rate)}}%)</div>`).join('');
  const weeks = (d.weeks || []).map(w => {{
    if (!w.graded) {{
      return `<div class="wv-ss-track-week"><b>Week ${{w.week}}</b><span>Snapshot saved. Awaiting finals.</span></div>`;
    }}
    const delta = w.advice_delta;
    const dCls = (delta != null && delta < 0) ? ' neg' : '';
    const dTxt = delta == null ? '' : `${{delta > 0 ? '+' : ''}}${{fmt(delta)}} vs your set lineup`;
    const swaps = (w.swaps || []).slice(0, 3).map(sw => {{
      const sd = Number(sw.delta) || 0;
      return `<div class="wv-ss-track-note">${{esc(sw.start_name)}} ${{fmt(sw.actual_start)}} over ${{esc(sw.sit_name)}} ${{fmt(sw.actual_sit)}}: <b>${{sd > 0 ? '+' : ''}}${{fmt(sd)}}</b></div>`;
    }}).join('');
    return `<div class="wv-ss-track-week"><b>Week ${{w.week}}</b>` +
      `<span>Recommended ${{fmt(w.recommended_actual)}}</span>` +
      `<span>Optimal ${{fmt(w.optimal_actual)}}</span>` +
      `<span class="wv-ss-track-delta${{dCls}}">${{dTxt}}</span></div>${{swaps}}`;
  }}).join('');
  el.innerHTML = `<div class="wv-ss-track"><div class="wv-ss-track-head"><i class="fa-solid fa-chart-line" aria-hidden="true"></i>How the advice has done</div>${{head}}${{weeks}}${{calib}}</div>`;
}}

// Deep link: ?tab=startsit opens the Start/Sit Advisor (switches the mobile
// tab and scrolls the section into view on desktop). ?tab=lab does the same
// and also flips Start/Sit into Lab mode, which loads the Lab through the
// normal path (prefetch stash included).
function wvDeepLink() {{
  try {{
    const params = new URLSearchParams(window.location.search);
    let tab = (params.get('tab') || '').toLowerCase();
    // A guest deep link without a tab still means Start/Sit.
    if (!tab && params.get('guest')) tab = 'startsit';
    if (tab === 'startsit' || tab === 'lab') {{
      if (!document.getElementById('wvTabStartSit')) return;
      wvSetTab('startsit');
      if (tab === 'lab') wvSetSsMode('lab');
      const sec = document.getElementById('wvSectionStartSit');
      if (sec) sec.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
    }}
  }} catch (e) {{}}
}}

// This script re-executes after an in-place page swap (auto-revalidate /
// refresh), when DOMContentLoaded has already fired: init immediately instead
// of waiting for an event that will never come again.
if (document.readyState === 'loading') {{
  document.addEventListener('DOMContentLoaded', wvLoad);
  document.addEventListener('DOMContentLoaded', wvDeepLink);
}} else {{
  wvLoad();
  wvDeepLink();
}}
</script>
"""

    return style + html_body + script
