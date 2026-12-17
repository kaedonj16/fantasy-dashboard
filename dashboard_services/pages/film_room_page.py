"""Film Room page body: Prospect Scouting (admin portal).

Three views in one page, matching the approved mock: the scouted-
players hub (sortable), the per-player charting view (games strip,
selectable fields, trait rubric popovers, live grades, Compare), and
the full Rubric sheet. Bare titles and functional labels only: the
rubric popovers, the grades panel status line, and the Result
recorded-only note are the only prose. All data flows through
/api/film-room/*, which is scouting-gated and grader-scoped
server-side.
"""
from __future__ import annotations

import html
import json

from dashboard_services.film_room import (
    DISTANCES,
    FILM_SOURCES,
    PLAY_CONTEXTS,
    PLAY_TYPES,
    RESULTS_BY_POSITION,
    TRAITS,
)
from dashboard_services.film_rubric import CHARTING_CALLS, METHOD_LINES, RUBRIC

_CSS = """
.fr-wrap{width:100%;min-width:0;max-width:1280px;margin:0 auto;padding:24px 20px 64px;box-sizing:border-box}
.fr-head h1{margin:0 0 16px;font-size:22px;font-weight:800;letter-spacing:0;text-align:left;color:#122d4b}
.fr-head h1::after{display:none}
.fr-card{background:var(--card,#fff);border:1px solid var(--border,#e8eef4);border-radius:var(--radius,12px);box-shadow:0 1px 2px rgba(18,45,75,.05),0 1px 3px rgba(18,45,75,.06);margin-bottom:16px}
.fr-card-head{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:16px 20px;border-bottom:1px solid var(--border,#e8eef4)}
.fr-card-head h2{margin:0;font-size:16px;font-weight:800;color:#122d4b}
.fr-head-left{display:inline-flex;align-items:center;gap:10px;min-width:0}
.fr-card-count{font-size:13px;font-weight:700;color:var(--text-muted,#6b7280);font-variant-numeric:tabular-nums}
.fr-collapse-btn{font:inherit;font-size:13px;font-weight:700;color:#122d4b;background:none;border:0;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;width:32px;height:32px;border-radius:8px;padding:0}
.fr-collapse-btn:hover{background:#f1f5f9}
.fr-collapse-btn .fr-chev{display:inline-block;font-size:10px;transition:transform .18s ease}
.fr-collapse-btn[aria-expanded="false"] .fr-chev{transform:rotate(-90deg)}
.fr-collapsible{overflow:hidden;max-height:6000px;transition:max-height .25s ease,opacity .2s ease}
.fr-collapsible.collapsed{max-height:0;opacity:0}
.fr-card-pad{padding:16px 20px}
.fr-head-actions{display:inline-flex;gap:8px;align-items:center;flex-wrap:wrap}
.fr-row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.fr-input{font:inherit;font-size:14px;padding:8px 10px;border:1px solid #cbd5e1;border-radius:6px;background:var(--card,#fff);color:inherit;min-width:0;min-height:40px;box-sizing:border-box}
.fr-input[readonly]{background:#f4f6f8}
select.fr-input{appearance:none;-webkit-appearance:none;-moz-appearance:none;background-color:var(--card-bg,#fff);background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6' viewBox='0 0 10 6'%3E%3Cpath d='M0 0l5 6 5-6z' fill='%236b7280'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 11px center;border:1px solid var(--border,#e8eef4);border-radius:var(--radius,12px);padding:8px 30px 8px 12px;font-weight:500;color:var(--text,#122d4b);cursor:pointer;transition:border-color .15s ease,box-shadow .15s ease}
select.fr-input:hover{border-color:var(--accent,#122d4b)}
select.fr-input:focus{outline:none;border-color:var(--accent,#122d4b);box-shadow:0 0 0 3px rgba(59,130,246,.15)}
.fr-btn{font:inherit;font-size:13px;font-weight:700;color:#fff;background:#122d4b;border:1px solid #122d4b;border-radius:8px;padding:9px 14px;cursor:pointer}
.fr-btn:hover{background:#0f2747}
.fr-btn.secondary{background:var(--card,#fff);color:#122d4b;border:1px solid var(--border,#e8eef4)}
.fr-btn.secondary:hover{background:#f8fafc;border-color:#cbd5e1}
.fr-btn.small{padding:7px 11px;font-size:12px}
.fr-btn.on-dark{background:transparent;color:#fff;border:1px solid rgba(255,255,255,.45)}
.fr-btn.on-dark:hover{background:rgba(255,255,255,.12)}
.fr-btn:disabled{opacity:.45;cursor:default}
.fr-btn-ghost{font:inherit;font-size:13px;font-weight:700;color:#122d4b;background:var(--card,#fff);border:1px solid var(--border,#e8eef4);border-radius:8px;padding:7px 12px;cursor:pointer;text-decoration:none;display:inline-flex;align-items:center}
.fr-btn-ghost:hover{border-color:#cbd5e1;background:#f8fafc}
.fr-search-results{margin-top:8px;display:grid;gap:6px}
.fr-search-item{text-align:left;font:inherit;font-size:14px;padding:10px 12px;border:1px solid var(--border,#e8eef4);border-radius:8px;background:transparent;cursor:pointer;color:inherit}
.fr-search-item:hover{border-color:#38bdf8}
.fr-table{width:100%;border-collapse:separate;border-spacing:0;font-size:14px;font-variant-numeric:tabular-nums}
.fr-table th,.fr-table td{padding:10px 12px;text-align:left;vertical-align:middle;border-bottom:1px solid #eef2f6}
.fr-table thead th{background:#f8fafc;border-bottom:1px solid var(--border,#e8eef4);color:var(--text-muted,#6b7280);font-size:12px;font-weight:700;text-transform:none;letter-spacing:0;white-space:nowrap}
.fr-table tbody tr:last-child td{border-bottom:0}
.fr-hub-table{min-width:920px}
.fr-hub-table th,.fr-hub-table td{padding:12px 16px}
.fr-hub-table tbody tr{cursor:pointer}
.fr-hub-table tbody tr:hover td{background:#f8fafc}
.fr-hub-name{font-weight:800;color:#122d4b}
.fr-sort-th{font:inherit;font-weight:700;color:inherit;background:none;border:0;padding:0;cursor:pointer;white-space:nowrap;display:inline-flex;align-items:center;gap:5px}
.fr-sort-th .fr-caret{color:#122d4b;font-size:9px;min-width:9px}
.fr-crumb-row{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px}
.fr-back{font:inherit;font-size:13px;font-weight:700;color:var(--text-muted,#6b7280);background:none;border:0;padding:0;cursor:pointer}
.fr-back:hover{color:#122d4b}
.fr-player-card{padding:20px}
.fr-player-line{display:flex;align-items:center;gap:12px;flex-wrap:nowrap;min-width:0;overflow:hidden}
.fr-player-name{margin:0;font-size:28px;font-weight:800;color:#122d4b;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0;flex:1 1 auto}
.fr-player-meta{color:var(--text-muted,#6b7280);font-size:13px;white-space:nowrap;flex:0 0 auto}
.fr-pos-switch{display:inline-flex;gap:2px;flex-wrap:nowrap;margin:0;background:#f4f6f8;border:1px solid #eef2f6;border-radius:8px;padding:2px;flex:0 0 auto}
.fr-pos-btn{font:inherit;font-size:13px;font-weight:700;padding:7px 14px;border-radius:6px;border:0;background:transparent;cursor:pointer;color:var(--text-subtle,#64748b)}
.fr-pos-btn.active{background:#122d4b;color:#fff;box-shadow:0 1px 2px rgba(18,45,75,.05),0 1px 3px rgba(18,45,75,.06)}
.fr-saved{font-size:12px;color:var(--text-muted,#64748b);white-space:nowrap;flex:0 0 auto}
.fr-undo-chip{font:inherit;font-size:11px;font-weight:700;line-height:1;color:#122d4b;background:var(--card,#fff);border:1px solid #cbd5e1;border-radius:8px;padding:4px 6px;cursor:pointer;white-space:nowrap}
.fr-undo-chip:hover:not(:disabled){background:#f8fafc;border-color:#94a3b8}
.fr-undo-chip:disabled{opacity:.45;cursor:default}
.fr-undo-chip:focus-visible{outline:none;border-color:var(--accent,#122d4b);box-shadow:0 0 0 3px rgba(59,130,246,.15)}
.fr-drag-cell{display:inline-flex;align-items:center;gap:2px}
.fr-row-num{display:inline-block;min-width:16px;text-align:center;font-variant-numeric:tabular-nums}
.fr-drag{flex:0 0 auto;width:22px;height:38px;padding:0;border:0;border-radius:6px;background-color:transparent;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='16' viewBox='0 0 10 16'%3E%3Cg fill='%2394a3b8'%3E%3Ccircle cx='2.5' cy='2.5' r='1.4'/%3E%3Ccircle cx='7.5' cy='2.5' r='1.4'/%3E%3Ccircle cx='2.5' cy='8' r='1.4'/%3E%3Ccircle cx='7.5' cy='8' r='1.4'/%3E%3Ccircle cx='2.5' cy='13.5' r='1.4'/%3E%3Ccircle cx='7.5' cy='13.5' r='1.4'/%3E%3C/g%3E%3C/svg%3E");background-repeat:no-repeat;background-position:center;cursor:grab;touch-action:none}
.fr-drag:active{cursor:grabbing}
.fr-play-table tr.fr-dragging td{background:#e8eff7}
.fr-play-table tr.fr-dragging td:first-child{background:#e8eff7}
html.fr-drag-lock,html.fr-drag-lock body{overflow:hidden!important}
.fr-play-wrap.fr-drag-lock{overflow:hidden!important}
.fr-chart-grid{display:grid;grid-template-columns:minmax(0,1fr)}
.fr-games-sec{min-width:0;margin-bottom:16px}
.fr-games-sec .fr-card-head{padding-left:0;padding-right:0}
.fr-grades-panel{min-width:0}
@media (min-width:641px){#frTraitRows{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));column-gap:32px}}
@media (min-width:1100px){#frTraitRows{grid-template-columns:repeat(3,minmax(0,1fr))}}
.fr-film-grade{margin-bottom:6px}
.fr-film-grade-label{font-size:11px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;color:var(--text-subtle,#64748b);margin-bottom:2px}
.fr-film-grade-value{font-size:32px;font-weight:800;color:#122d4b;line-height:1.1}
.fr-film-grade-sub{font-size:13px;color:var(--text-muted,#6b7280);margin-top:2px}
.fr-film-grade-sub strong{color:#122d4b}
.fr-trait-row{padding:10px 0;border-bottom:1px solid #eef2f6}
.fr-trait-row:last-child{border-bottom:0;padding-bottom:2px}
.fr-trait-top{display:flex;align-items:baseline;gap:10px}
.fr-trait-name{flex:1;min-width:0;font-weight:700;font-size:14px;color:#122d4b}
.fr-trait-grade{font-weight:800;font-size:16px;color:#122d4b;font-variant-numeric:tabular-nums;white-space:nowrap}
.fr-trait-grade.none{font-size:12px;font-weight:700;color:var(--text-muted,#6b7280)}
.fr-trait-meta{font-size:12px;color:var(--text-muted,#6b7280);margin-top:1px}
.fr-trait-sits{font-size:12px;color:var(--text-muted,#6b7280);margin-top:2px}
.fr-meter{height:6px;background:#e9eef5;border-radius:var(--radius,12px);margin-top:6px;overflow:hidden}
.fr-meter span{display:block;height:100%;background:#38bdf8;border-radius:var(--radius,12px)}
.fr-meter span.qual{background:#122d4b}
.fr-games-list{display:flex;flex-direction:column;gap:8px;margin-top:14px}
.fr-games-list:empty{margin-top:0}
.fr-game-item{min-width:0}
.fr-game-head{font:inherit;width:100%;display:flex;align-items:center;gap:10px;background:var(--card,#fff);border:0;padding:10px 12px;cursor:pointer;color:#122d4b;text-align:left}
.fr-game-head .fr-gh-main{flex:1;min-width:0;display:flex;flex-direction:column;gap:2px;align-items:flex-start}
.fr-game-head .fr-gh-opp{font-size:14px;font-weight:800}
.fr-game-head .fr-gh-meta{font-size:12px;color:var(--text-muted,#6b7280)}
.fr-game-head.active{background:#122d4b;color:#fff}
.fr-game-head.active .fr-gh-meta{color:#cbd5e1}
.fr-game-head .fr-chev{display:inline-block;font-size:10px;flex:0 0 auto;transition:transform .18s ease}
.fr-game-head[aria-expanded="false"] .fr-chev{transform:rotate(-90deg)}
.fr-game-body{padding:12px 0 4px}
.fr-game-actions{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.fr-game-actions .fr-ga-meta{color:var(--text-muted,#6b7280);font-size:13px}
.fr-game-actions .fr-gb-actions{margin-left:auto;display:flex;gap:8px}
.fr-complete-tag{display:inline-flex;align-items:center;border:1px solid currentColor;border-radius:8px;padding:2px 7px;font-size:11px;font-weight:800;letter-spacing:.05em;text-transform:uppercase;color:#0284c7}
.fr-complete-tag:empty{display:none}
.fr-add-game-section{margin-top:14px;padding-top:14px;border-top:1px solid #eef2f6}
.fr-add-game{display:grid;grid-template-columns:1fr 1fr;gap:10px;align-items:end}
.fr-add-actions{display:flex;gap:8px;justify-content:flex-end;align-items:center;grid-column:1/-1}
@media (min-width:900px){.fr-add-game{grid-template-columns:1.2fr .8fr 1.1fr auto}.fr-add-actions{grid-column:auto}}
@media (max-width:899px){.fr-field-source{grid-column:1/-1}}
.fr-add-row-bar{margin-top:10px}
.fr-field{min-width:0}
.fr-field label{display:block;font-size:12px;font-weight:700;color:var(--text-muted,#6b7280);margin:0 0 5px}
.fr-field .fr-input{width:100%;min-height:44px}
.fr-play-wrap{overflow-x:auto}
.fr-game-body .fr-play-wrap{scrollbar-width:none}
.fr-game-body .fr-play-wrap::-webkit-scrollbar{display:none}
.fr-play-table{min-width:1320px}
.fr-play-table th,.fr-play-table td{padding:8px}
.fr-play-table thead th:first-child,.fr-play-table tbody td:first-child{position:sticky;left:0;z-index:1;background:var(--card,#fff)}
.fr-play-table thead th:first-child{background:#f8fafc;z-index:2}
.fr-play-table tbody td:first-child{text-align:center;font-weight:800;color:var(--text-muted,#6b7280)}
.fr-play-table tbody tr:nth-child(even) td:first-child{background:var(--row,#f8fafc)}
.fr-play-table tbody tr:hover td{background:#f8fafc}
.fr-play-table tbody tr:hover td:first-child{background:#f8fafc}
.fr-play-table tr.fr-locked td{background:#f4f6f8;color:var(--text-muted,#6b7280)}
.fr-play-table tr.fr-locked td:first-child{background:#f4f6f8}
.fr-play-table tr.fr-locked select,.fr-play-table tr.fr-locked input,.fr-play-table tr.fr-locked .fr-marks{opacity:.55}
.fr-play-table tr.fr-frozen select{opacity:.55}
.fr-play-table select{appearance:none;-webkit-appearance:none;-moz-appearance:none;font-family:inherit;font-size:13px;font-weight:500;color:var(--text,#122d4b);min-height:38px;padding:6px 25px 6px 8px;border:1px solid var(--border,#e8eef4);border-radius:var(--radius,12px);background-color:var(--card-bg,#fff);background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6' viewBox='0 0 10 6'%3E%3Cpath d='M0 0l5 6 5-6z' fill='%236b7280'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 11px center;cursor:pointer;box-sizing:border-box;transition:border-color .15s ease,box-shadow .15s ease}
.fr-play-table select:hover{border-color:var(--accent,#122d4b)}
.fr-play-table select[data-field="down"]{width:72px}
.fr-play-table select[data-field="distance"]{width:76px}
.fr-play-table select[data-field="play_type"]{width:148px}
.fr-play-table select[data-field="play_context"]{width:136px}
.fr-play-table select[data-field="play_result"]{width:198px}
.fr-play-table input{font:inherit;font-size:13px;color:inherit;width:100%;min-width:120px;min-height:38px;padding:6px 9px;border:1px solid #eef2f6;border-radius:6px;background:transparent;box-sizing:border-box}
.fr-play-table input:hover{border-color:var(--border,#e8eef4)}
.fr-play-table input:focus{border-color:var(--accent,#122d4b);background-color:var(--card,#fff);outline:none;box-shadow:0 0 0 3px rgba(59,130,246,.15)}
.fr-play-table select:focus{outline:none;border-color:var(--accent,#122d4b);box-shadow:0 0 0 3px rgba(59,130,246,.15)}
.fr-play-table thead th{z-index:3}
.fr-play-table thead th:first-child{z-index:4}
.fr-play-table.fr-pinned thead th{box-shadow:0 8px 12px -8px rgba(18,45,75,.22)}
.fr-marks{display:inline-flex;gap:2px;padding:1px;background:#f4f6f8;border:1px solid #eef2f6;border-radius:8px}
.fr-mark{font:inherit;font-size:13px;font-weight:700;width:34px;height:34px;border:0;border-radius:6px;background:transparent;cursor:pointer;color:var(--text-subtle,#64748b);padding:0}
.fr-mark:hover{background:#e9eef5;color:#122d4b}
.fr-mark.active{background:#122d4b;color:#fff}
.fr-mark:disabled{cursor:default}
.fr-marks:focus{outline:none;border-color:var(--accent,#122d4b);box-shadow:0 0 0 3px rgba(59,130,246,.15)}
.fr-mark:focus-visible,.fr-drag:focus-visible{outline:2px solid #38bdf8;outline-offset:-2px}
.fr-mark{-webkit-touch-callout:none;-webkit-user-select:none;user-select:none}
.fr-marktip{position:absolute;z-index:1300;width:300px;max-width:calc(100vw - 16px);background:#122d4b;color:#fff;border-radius:8px;padding:8px 10px;font-size:12px;line-height:1.45;box-shadow:0 10px 28px rgba(18,45,75,.28);pointer-events:none;box-sizing:border-box}
.fr-marktip[hidden]{display:none}
.fr-marktip .mt-h{font-weight:800;margin-bottom:2px}
.fr-del{font:inherit;font-size:12px;font-weight:700;border:0;background:transparent;color:#b91c1c;cursor:pointer}
.fr-num-btn{font:inherit;font-weight:800;color:inherit;background:none;border:0;padding:0;cursor:pointer;border-radius:6px}
.fr-num-btn:hover{color:#122d4b;text-decoration:underline}
.fr-num-btn:focus-visible{outline:2px solid #38bdf8;outline-offset:-2px}
.fr-play-table input.fr-num-edit{width:52px;min-width:0;min-height:30px;padding:2px 4px;text-align:center}
.fr-play-table tbody tr.fr-gap-row td{position:static;text-align:left;background:#f4f6f8;color:var(--text-muted,#6b7280);font-size:12px;font-weight:700;padding-top:5px;padding-bottom:5px;white-space:nowrap}
.fr-gap-in{position:sticky;left:12px;display:inline-block}
.fr-gap-add{font:inherit;font-size:12px;font-weight:700;margin-left:10px;padding:3px 9px;border:1px solid #cbd5e1;border-radius:8px;background:var(--card,#fff);color:#122d4b;cursor:pointer}
.fr-gap-add:hover:not(:disabled){border-color:#94a3b8;background:#f8fafc}
.fr-gap-add:disabled{opacity:.45;cursor:default}
.fr-add-row-bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.fr-add-num{display:inline-flex;align-items:center;gap:6px;font-size:13px;font-weight:700;color:var(--text-muted,#6b7280)}
.fr-add-num input{font:inherit;font-size:13px;font-weight:700;width:58px;min-height:32px;padding:4px 6px;border:1px solid var(--border,#e8eef4);border-radius:6px;background:transparent;box-sizing:border-box;text-align:center;color:var(--text,#122d4b)}
.fr-add-num input:focus{border-color:var(--accent,#122d4b);background-color:var(--card,#fff);outline:none;box-shadow:0 0 0 3px rgba(59,130,246,.15)}
.fr-muted{color:var(--text-muted,#6b7280);font-size:13px}
.fr-note{color:var(--text-muted,#6b7280);font-size:12px;margin-top:8px}
.fr-complete-bar{display:flex;justify-content:flex-end;align-items:center;gap:12px;border-top:1px solid #eef2f6;margin-top:14px;padding:12px 0 0}
.fr-compare-table th,.fr-compare-table td{padding:8px 12px}
.fr-compare-table tr.fr-cmp-total td{font-weight:800;border-top:1px solid var(--border,#e8eef4)}
.fr-pw-row{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:9px 0;border-bottom:1px solid #eef2f6}
.fr-pw-label{font-weight:700;color:#122d4b;min-width:150px}
.fr-pw-val{font-weight:700;color:#122d4b}
.fr-pw-set{display:flex;gap:8px;flex-wrap:wrap;align-items:center;padding-top:14px}
.fr-scout{border-bottom:1px solid #eef2f6;padding-bottom:8px}
.fr-scout .fr-pw-row{border-bottom:0;padding-bottom:2px}
.fr-scout-actions{margin-left:auto;display:inline-flex;gap:8px;align-items:center}
.fr-cmp-picker{display:flex;gap:8px;flex-wrap:wrap;padding:14px 20px 0}
.fr-btn.fr-cmp-on{background:#122d4b;color:#fff;border-color:#122d4b}
.fr-rubric-method{margin-bottom:16px}
.fr-rubric-method h3{font-size:18px;font-weight:800;color:#122d4b;border-bottom:2px solid #122d4b;padding-bottom:6px;margin:0 0 8px}
.fr-calls{margin:0;padding-left:18px;font-size:12.5px;line-height:1.45}
.fr-calls li{margin:0 0 3px}
.fr-calls li:last-child{margin-bottom:0}
.fr-calls-head{font-size:12px;font-weight:800;letter-spacing:.06em;text-transform:uppercase;color:var(--text-muted,#6b7280);margin:12px 0 6px}
.fr-rubric-panel .fr-calls-head{margin-top:0}
.fr-calls-toggle{font:inherit;display:flex;align-items:center;gap:8px;width:100%;background:none;border:0;padding:0;cursor:pointer;font-size:12px;font-weight:800;letter-spacing:.06em;text-transform:uppercase;color:var(--text-muted,#6b7280);margin:12px 0 6px;text-align:left}
.fr-calls-toggle:hover{color:#122d4b}
.fr-calls-count{font-size:12px;font-weight:700;letter-spacing:0;font-variant-numeric:tabular-nums}
.fr-calls-toggle .fr-chev{margin-left:auto;display:inline-block;font-size:10px;transition:transform .18s ease}
.fr-calls-toggle[aria-expanded="false"] .fr-chev{transform:rotate(-90deg)}
.fr-rubric-tabs{display:inline-flex;gap:2px;flex-wrap:nowrap;margin:0 0 14px;background:#f4f6f8;border:1px solid #eef2f6;border-radius:8px;padding:2px}
.fr-rtab{font:inherit;font-size:13px;font-weight:700;padding:7px 20px;border-radius:6px;border:0;background:transparent;cursor:pointer;color:var(--text-subtle,#64748b)}
.fr-rtab.active{background:#122d4b;color:#fff;box-shadow:0 1px 2px rgba(18,45,75,.05),0 1px 3px rgba(18,45,75,.06)}
.fr-rubric-trait{border:1px solid var(--border,#e8eef4);border-radius:var(--radius,12px);box-shadow:0 1px 2px rgba(18,45,75,.05),0 1px 3px rgba(18,45,75,.06);padding:12px 14px;margin-bottom:8px}
.fr-rubric-trait h4{font-size:14px;font-weight:800;color:#122d4b;margin:0 0 4px}
.fr-rubric-trait p{font-size:13px;line-height:1.45;margin:0}
.fr-rubric-marks{margin-top:7px;border-top:1px solid #eef2f6}
.fr-rubric-mark{display:flex;gap:10px;padding:4px 0;border-bottom:1px solid #eef2f6;font-size:12.5px;line-height:1.4}
.fr-rubric-mark:last-child{border-bottom:0}
.fr-rubric-mark b{flex:0 0 26px;text-align:center;color:#fff;background:#122d4b;border-radius:6px;height:20px;line-height:20px;font-size:12px}
.fr-rubric-trait .fr-anchors{margin-top:7px;padding-top:7px;border-top:1px solid #eef2f6;font-size:12px;line-height:1.45;color:var(--text-muted,#6b7280)}
.fr-rubric-trait .fr-anchors b{color:#122d4b}
.fr-th-btn{font:inherit;font-size:12px;font-weight:700;color:#122d4b;background:none;border:0;border-radius:6px;padding:4px 6px;cursor:pointer;white-space:normal;text-align:left;display:inline-flex;align-items:center;gap:6px;min-height:36px;max-width:176px}
.fr-th-btn:hover{background:#eef4fb}
.fr-th-info{display:inline-flex;align-items:center;justify-content:center;width:16px;height:16px;flex:0 0 16px;border:1.5px solid #cbd5e1;border-radius:50%;font-size:10px;font-weight:800;color:var(--text-subtle,#64748b)}
.fr-pop{position:absolute;z-index:1200;width:330px;max-width:calc(100vw - 16px);background:var(--card,#fff);border:1px solid var(--border,#e8eef4);border-radius:var(--radius,12px);box-shadow:0 18px 44px rgba(18,45,75,.18);padding:12px 14px 10px;box-sizing:border-box}
.fr-pop[hidden]{display:none}
.fr-pop .pop-h{font-size:14px;font-weight:800;color:#122d4b;margin-bottom:2px}
.fr-pop .pop-desc{font-size:12.5px;line-height:1.5;color:inherit;margin:4px 0 8px}
.fr-pop .pop-marks{display:flex;flex-direction:column;gap:5px;border-top:1px solid #eef2f6;padding-top:8px}
.fr-pop .pop-mark{display:flex;gap:8px;font-size:12px;line-height:1.45}
.fr-pop .pop-mark b{flex:0 0 24px;text-align:center;color:#fff;background:#122d4b;border-radius:6px;height:18px;line-height:18px;font-size:11px}
.fr-pop .pop-anchors{margin-top:9px;padding-top:8px;border-top:1px solid #eef2f6;font-size:12px;line-height:1.5;color:var(--text-muted,#6b7280)}
.fr-pop .pop-anchors b{color:#122d4b}
@media (max-width:640px){.fr-wrap{padding:16px 12px 48px}.fr-card-head{padding:14px 16px}.fr-card-pad{padding:14px 16px}.fr-player-card{padding:16px}.fr-player-line{display:grid;grid-template-columns:minmax(0,1fr) auto;grid-template-areas:'name saved' 'meta switch';column-gap:10px;row-gap:8px}.fr-player-name{font-size:16px;grid-area:name;white-space:normal;overflow:visible;text-overflow:clip}.fr-player-meta{font-size:11px;letter-spacing:-.4px;grid-area:meta;white-space:normal;min-width:0}.fr-pos-switch{grid-area:switch}.fr-pos-btn{padding:8px 6px;font-size:11px}.fr-saved{font-size:12px;grid-area:saved;justify-self:end}.fr-play-table{min-width:1260px}#frChartView{margin:0 -4px}.fr-games-sec .fr-card-head{padding-left:0;padding-right:0}.fr-game-body{padding:10px 0 2px}.fr-play-table th,.fr-play-table td{padding:6px}.fr-play-table select[data-field="down"]{width:64px}.fr-play-table select[data-field="distance"]{width:68px}.fr-play-table select[data-field="play_type"]{width:128px}.fr-play-table select[data-field="play_context"]{width:120px}.fr-play-table select[data-field="play_result"]{width:176px}.fr-grades-panel{background:transparent;border:0;box-shadow:none}.fr-grades-panel .fr-card-head{padding-left:0;padding-right:0}.fr-grades-panel .fr-card-pad{padding-left:0;padding-right:0}}
/* ── Custom Select Dropdown (CSD) ──────────────────────────────────
   Ported from the site component (static/dashboard.css): the native
   select stays in the DOM as the value store, hidden inside its
   wrap; the trigger button and the fixed-position list carry the
   visuals, so the menu is never clipped by the grid's scroll window.
   Var fallbacks match this file's convention (the site values). */
.csd-wrap > select{display:none!important;position:absolute;pointer-events:none}
.csd-wrap{position:relative;display:inline-block;vertical-align:middle}
/* Full-width form context (the add-game fields): the wrap fills the
   field, mirroring the site's full-width CSD contexts. */
.fr-field .csd-wrap{display:block;width:100%}
.csd-trigger{display:inline-flex;align-items:center;width:100%;box-sizing:border-box;text-align:left;cursor:pointer;font-family:inherit;line-height:1.4;background-color:var(--card-bg,#fff);color:var(--text,#122d4b);border:1px solid var(--border,#e8eef4);border-radius:var(--radius,12px);padding:6px 10px 6px 12px;font-size:13px;font-weight:500;transition:border-color .15s ease,box-shadow .15s ease}
.csd-trigger:hover{border-color:var(--accent,#122d4b)}
.csd-trigger:focus{outline:none;border-color:var(--accent,#122d4b);box-shadow:0 0 0 3px rgba(59,130,246,.15)}
.csd-value{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
.csd-arrow{flex-shrink:0;margin-left:8px;color:var(--text-muted,#6b7280);display:inline-flex;align-items:center;transition:transform .2s var(--ease-out,cubic-bezier(.2,.8,.3,1))}
.csd-wrap.is-open .csd-arrow{transform:rotate(180deg)}
.csd-list{position:fixed;top:0;left:0;background:var(--card,#fff);border:1px solid var(--border,#e8eef4);border-radius:var(--radius,12px);box-shadow:0 8px 28px rgba(15,23,42,.14);z-index:var(--z-chrome,9999);overflow:hidden;overflow-y:auto;max-height:280px;scrollbar-width:thin;opacity:0;transform:translateY(-6px);transition:opacity .14s ease,transform .14s var(--ease-out,cubic-bezier(.2,.8,.3,1))}
.csd-list.is-visible{opacity:1;transform:translateY(0)}
.csd-list.csd-list-portaled{z-index:calc(var(--z-notif-toast,99998) + 3)}
.csd-option{padding:8px 14px;font-size:13px;color:var(--text,#122d4b);cursor:pointer;white-space:nowrap;transition:background .08s}
.csd-option:hover,.csd-option.is-focused{background:var(--bg-alt,#f4f6f8)}
.csd-option.is-selected{color:var(--accent,#122d4b);font-weight:600;background:var(--accent-soft,#e9eef5)}
.csd-option.is-selected.is-focused,.csd-option.is-selected:hover{background:var(--accent-soft-2,#eef4fb)}
.csd-option.is-disabled{opacity:.4;cursor:not-allowed;pointer-events:none}
.csd-group-label{padding:8px 14px 3px;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:var(--text-muted,#6b7280)}
.csd-option + .csd-group-label,.csd-group-label + .csd-group-label{border-top:1px solid var(--border,#e8eef4);margin-top:4px;padding-top:10px}
.csd-trigger:disabled{cursor:not-allowed;opacity:.55}
.csd-option[aria-disabled="true"]{cursor:not-allowed;opacity:.5}
.csd-wrap.is-invalid .csd-trigger{border-color:var(--loss,#ef4444);outline:2px solid color-mix(in srgb,var(--loss,#ef4444) 28%,transparent)}
.csd-error{color:var(--loss,#ef4444);font-size:11px;line-height:1.35;margin-top:5px}
.csd-error[hidden]{display:none}
/* The grid's per-field widths move from the (now hidden) selects to
   their wraps, so the columns keep their exact sizes, and the locked
   / frozen dimming lands on the visible trigger. */
.fr-play-table .csd-wrap:has(> select[data-field="down"]){width:72px}
.fr-play-table .csd-wrap:has(> select[data-field="distance"]){width:76px}
.fr-play-table .csd-wrap:has(> select[data-field="play_type"]){width:148px}
.fr-play-table .csd-wrap:has(> select[data-field="play_context"]){width:136px}
.fr-play-table .csd-wrap:has(> select[data-field="play_result"]){width:198px}
.fr-play-table tr.fr-locked .csd-trigger,.fr-play-table tr.fr-frozen .csd-trigger{opacity:.55}
@media (max-width:640px){.fr-play-table .csd-wrap:has(> select[data-field="down"]){width:64px}.fr-play-table .csd-wrap:has(> select[data-field="distance"]){width:68px}.fr-play-table .csd-wrap:has(> select[data-field="play_type"]){width:128px}.fr-play-table .csd-wrap:has(> select[data-field="play_context"]){width:120px}.fr-play-table .csd-wrap:has(> select[data-field="play_result"]){width:176px}}
"""

_JS = """
const FR_TRAITS = __TRAITS__;
const FR_RUBRIC = __RUBRIC__;
const FR_PLAY_TYPES = __PLAY_TYPES__;
const FR_PLAY_CONTEXTS = __PLAY_CONTEXTS__;
const FR_RESULTS = __RESULTS__;
const FR_SOURCES = __SOURCES__;
const FR_DISTANCES = __DISTANCES__;
let frPopAnchor = null, frPopTimer = null;
function frClosePop(){
  const pop=$('#frPop'); if(pop) pop.hidden = true;
  if(frPopAnchor){ frPopAnchor.classList.remove('active'); frPopAnchor = null; }
}
function frPositionPop(anchor){
  const pop=$('#frPop'); const r=anchor.getBoundingClientRect();
  const pw=pop.offsetWidth, ph=pop.offsetHeight;
  const vw=document.documentElement.clientWidth;
  let left=r.left+window.scrollX+r.width/2-pw/2;
  left=Math.max(window.scrollX+8, Math.min(left, window.scrollX+vw-pw-8));
  let top=r.bottom+window.scrollY+6;
  if(r.bottom+6+ph>window.innerHeight && r.top-6-ph>0){ top=r.top+window.scrollY-6-ph; }
  pop.style.left=left+'px'; pop.style.top=top+'px';
}
function frOpenPop(anchor){
  const trait=anchor.dataset.trait;
  const entry=(FR_RUBRIC[frCharting.charted_position]||{})[trait];
  if(!entry) return;
  const pop=$('#frPop');
  const marks=['+2','+1','0','-1','-2'].map(m=>'<div class="pop-mark"><b>'+m+'</b><span>'+esc(entry.marks[m]||'')+'</span></div>').join('');
  pop.innerHTML='<div class="pop-h">'+esc(trait)+'</div>'
    +'<p class="pop-desc">'+esc(entry.description)+'</p>'
    +'<div class="pop-marks">'+marks+'</div>'
    +'<div class="pop-anchors"><b>Anchors:</b> '+esc(entry.anchors)+'</div>';
  if(frPopAnchor && frPopAnchor!==anchor) frPopAnchor.classList.remove('active');
  frPopAnchor=anchor; anchor.classList.add('active');
  pop.hidden=false; frPositionPop(anchor);
}
function frBindTraitHeaders(scope){
  scope.querySelectorAll('.fr-th-btn').forEach(btn=>{
    btn.addEventListener('pointerdown', e=>{ e.preventDefault(); });
    btn.addEventListener('mouseenter', ()=>{ clearTimeout(frPopTimer); frOpenPop(btn); });
    btn.addEventListener('mouseleave', ()=>{ frPopTimer=setTimeout(frClosePop, 180); });
    btn.addEventListener('click', e=>{
      e.preventDefault();
      if(frPopAnchor===btn && !$('#frPop').hidden){ frClosePop(); } else { frOpenPop(btn); }
    });
  });
}
// Mark-value descriptors: hovering a mark button (or long-pressing
// it on touch) previews what that value means for that trait, from
// the rubric's own per-trait mark definitions. A plain tap still
// selects the mark; a long-press only previews and swallows the
// click it would otherwise cause, so the row is never disturbed.
let frTipTimer=null, frLpTimer=null, frLpSuppress=false, frLpStart=null;
function frMarkDesc(btn){
  const group=btn.closest('.fr-marks'); if(!group) return null;
  const trait=group.dataset.trait;
  const v=parseInt(btn.dataset.v,10);
  const key=v>0?('+'+v):(''+v);
  const pos=frCharting?frCharting.charted_position:null;
  const entry=(FR_RUBRIC[pos]||{})[trait];
  const desc=entry && entry.marks ? entry.marks[key] : null;
  return desc ? {trait:trait, key:key, desc:desc, group:group} : null;
}
function frShowMarkTip(btn){
  const info=frMarkDesc(btn); if(!info) return;
  const tip=$('#frMarkTip'); if(!tip) return;
  tip.innerHTML='<div class="mt-h">'+esc(info.trait)+' · '+info.key+'</div>'
    +'<div>'+esc(info.desc)+'</div>';
  tip.hidden=false;
  const r=info.group.getBoundingClientRect();
  const tw=tip.offsetWidth, th=tip.offsetHeight;
  const vw=document.documentElement.clientWidth;
  let left=r.left+window.scrollX+r.width/2-tw/2;
  left=Math.max(window.scrollX+8, Math.min(left, window.scrollX+vw-tw-8));
  let top=r.top+window.scrollY-th-8;
  if(r.top-8-th<0){ top=r.bottom+window.scrollY+8; }
  tip.style.left=left+'px'; tip.style.top=top+'px';
}
function frHideMarkTip(){
  const tip=$('#frMarkTip'); if(tip) tip.hidden=true;
  clearTimeout(frTipTimer); clearTimeout(frLpTimer);
}
function frBindMarkTip(group){
  group.querySelectorAll('.fr-mark').forEach(b=>{
    b.addEventListener('mouseenter', ()=>{ clearTimeout(frTipTimer); frTipTimer=setTimeout(()=>frShowMarkTip(b), 250); });
    b.addEventListener('mouseleave', ()=>{ clearTimeout(frTipTimer); frHideMarkTip(); });
    b.addEventListener('pointerdown', e=>{
      if(e.pointerType==='mouse') return;
      frLpStart={x:e.clientX, y:e.clientY};
      clearTimeout(frLpTimer);
      frLpTimer=setTimeout(()=>{ frLpSuppress=true; frShowMarkTip(b); }, 450);
    });
    b.addEventListener('pointermove', e=>{
      if(!frLpStart) return;
      if(Math.abs(e.clientX-frLpStart.x)>10 || Math.abs(e.clientY-frLpStart.y)>10){
        clearTimeout(frLpTimer); frLpStart=null;
      }
    });
    ['pointerup','pointercancel'].forEach(ev=>b.addEventListener(ev, ()=>{
      clearTimeout(frLpTimer); frLpStart=null;
    }));
    b.addEventListener('contextmenu', e=>{ e.preventDefault(); });
  });
}
document.addEventListener('scroll', frHideMarkTip, {capture:true, passive:true});
document.addEventListener('pointerdown', e=>{
  const tip=$('#frMarkTip'); if(!tip || tip.hidden) return;
  if(e.target.closest && e.target.closest('.fr-marks')) return;
  frHideMarkTip();
}, true);
// Sticky play-grid header. The grid lives inside .fr-play-wrap, a
// horizontal scroller; a scroller is the sticky constraint for its
// descendants, so a CSS-only sticky top on the header row pins
// against the wrap (which never scrolls vertically) instead of the
// page — the row just gets pushed down by the offset and scrolls
// away. The header is therefore pinned by transform: on any scroll,
// translate the header cells so the row sits directly under the
// sticky top nav (measured live from the nav's own rect, so the
// offset is exact at every breakpoint and safe-area inset), clamped
// so it rides away with the end of the table. The header stays the
// same single table's own thead, so its columns can never drift out
// of alignment with the body, horizontally scrolled or not; when the
// game collapses or switches, the table leaves the DOM and nothing
// pinned remains.
let frStickyRaf=0;
function frUpdateStickyHead(){
  frStickyRaf=0;
  const table=document.querySelector('#frGamesList .fr-play-table');
  if(!table) return;
  const thead=table.querySelector('thead'); if(!thead) return;
  const ths=thead.querySelectorAll('th'); if(!ths.length) return;
  const headRect=thead.getBoundingClientRect();
  if(!headRect.height){
    ths.forEach(th=>{ th.style.transform=''; });
    table.classList.remove('fr-pinned');
    return;
  }
  const nav=document.querySelector('.top-nav');
  const navBottom=nav?nav.getBoundingClientRect().bottom:0;
  const tableRect=table.getBoundingClientRect();
  let delta=navBottom-headRect.top;
  const maxDelta=(tableRect.bottom-headRect.height)-headRect.top;
  if(delta>maxDelta) delta=maxDelta;
  if(delta<0) delta=0;
  const pinned=delta>0;
  table.classList.toggle('fr-pinned', pinned);
  const t=pinned?('translateY('+delta+'px)'):'';
  ths.forEach(th=>{ if(th.style.transform!==t) th.style.transform=t; });
}
function frQueueStickyHead(){
  if(frStickyRaf) return;
  frStickyRaf=requestAnimationFrame(frUpdateStickyHead);
}
document.addEventListener('scroll', frQueueStickyHead, {capture:true, passive:true});
window.addEventListener('resize', frQueueStickyHead);
document.addEventListener('click', e=>{
  const pop=$('#frPop'); if(!pop || pop.hidden) return;
  if(pop.contains(e.target)) return;
  if(e.target.closest && e.target.closest('.fr-th-btn')) return;
  frClosePop();
});
document.addEventListener('keydown', e=>{ if(e.key==='Escape') frClosePop(); });
window.addEventListener('resize', frClosePop);
document.addEventListener('DOMContentLoaded', ()=>{
  const pop=$('#frPop');
  if(pop){ pop.addEventListener('mouseenter', ()=>clearTimeout(frPopTimer));
           pop.addEventListener('mouseleave', ()=>{ frPopTimer=setTimeout(frClosePop, 180); }); }
});
// ── Custom Select Dropdown (CSD) ───────────────────────────────
// Ported from the site component in static/app.js (the enhancer
// behind the Settings selects and the league switcher), because
// this page does not load app.js. The native select stays in the
// DOM as the value store (CSS-hidden inside .csd-wrap); the
// trigger button and the fixed-position list carry the visuals
// and the interaction, and a pick sets the select's value and
// dispatches its change event, so the grid's autosave, the Undo
// snapshots, and the payload reads run exactly as before. Film
// adaptations: the trigger also copies the select's font size and
// min-height (the grid's controls share a 38px height the site
// surfaces never set), the wrap exposes _csdSync so Undo can
// refresh the trigger after a programmatic value set, an open
// menu CLOSES on scroll/resize instead of repositioning — the
// grid scrolls under a fixed menu, so a repositioned menu would
// detach from its row — and focusAt scrolls the focused option
// into view within the list only: the site's scrollIntoView also
// scrolls the grid under the menu (the list's layout box sits in
// a grid cell), which would trip the close-on-scroll rule on
// open and on every arrow-key step.
(function () {
  if (window.__brCustomSelectInstalled) return;
  window.__brCustomSelectInstalled = true;
  var seq = 0, openWrap = null, ARROW = '<svg width="10" height="6" viewBox="0 0 10 6" aria-hidden="true"><path d="M1 1L5 5L9 1" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>';
  function labelText(sel) {
    var labelled = sel.getAttribute('aria-labelledby');
    if (labelled) return labelled.split(/\\s+/).map(function(id){ var e=document.getElementById(id); return e ? e.textContent.trim() : ''; }).filter(Boolean).join(' ');
    if (sel.getAttribute('aria-label')) return sel.getAttribute('aria-label');
    var label = sel.id && document.querySelector('label[for="' + CSS.escape(sel.id) + '"]');
    if (!label) label = sel.closest('label');
    return label ? label.textContent.trim() : (sel.name || 'Select option');
  }
  function initOne(sel) {
    if (sel._csdDone || sel.multiple || sel.hasAttribute('data-no-custom')) return;
    sel._csdDone = true;
    var cs = getComputedStyle(sel), wrap=document.createElement('div'), trigger=document.createElement('button'), list=document.createElement('div'), error=document.createElement('div');
    wrap.className='csd-wrap'; if(sel.style.display==='none') wrap.style.display='none';
    var mw=parseFloat(cs.minWidth); if(mw>0) wrap.style.minWidth=mw+'px';
    var listId='csd-list-'+(++seq); trigger.type='button'; trigger.className='csd-trigger';
    trigger.setAttribute('role','combobox'); trigger.setAttribute('aria-haspopup','listbox'); trigger.setAttribute('aria-expanded','false'); trigger.setAttribute('aria-controls',listId);
    trigger.style.fontWeight=cs.fontWeight; trigger.style.fontSize=cs.fontSize; trigger.style.minHeight=cs.minHeight; trigger.style.borderRadius=cs.borderRadius; trigger.style.paddingTop=cs.paddingTop; trigger.style.paddingBottom=cs.paddingBottom; trigger.style.paddingLeft=cs.paddingLeft;
    trigger.innerHTML='<span class="csd-value"></span><span class="csd-arrow">'+ARROW+'</span>';
    list.id=listId; list.className='csd-list'; list.setAttribute('role','listbox'); list.style.display='none';
    error.id=listId+'-error'; error.className='csd-error'; error.setAttribute('role','alert'); error.hidden=true;
    sel.parentNode.insertBefore(wrap,sel); wrap.append(trigger,list,error,sel);
    var valueEl=trigger.querySelector('.csd-value'), isOpen=false, focusIndex=-1, typeBuffer='', typeTimer;
    function disabled(opt){ return opt.disabled || (opt.parentElement && opt.parentElement.tagName==='OPTGROUP' && opt.parentElement.disabled); }
    function rebuild(){
      list.innerHTML=''; Array.from(sel.children).forEach(function(child){
        if(child.tagName==='OPTGROUP') { var gl=document.createElement('div'); gl.className='csd-group-label'; gl.textContent=child.label; gl.setAttribute('role','presentation'); list.appendChild(gl); Array.from(child.children).forEach(add); }
        else if(child.tagName==='OPTION') add(child);
      }); sync();
      function add(opt){ var el=document.createElement('div'), off=disabled(opt), selected=opt.selected; el.id=listId+'-opt-'+Array.from(sel.options).indexOf(opt); el.className='csd-option'+(off?' is-disabled':'')+(selected?' is-selected':''); el.dataset.value=opt.value; el.textContent=opt.textContent.trim(); el.setAttribute('role','option'); el.setAttribute('aria-selected',selected?'true':'false'); if(off) el.setAttribute('aria-disabled','true'); list.appendChild(el); }
    }
    function sync(){
      var opt=sel.options[sel.selectedIndex]; valueEl.textContent=opt?opt.textContent.trim():'';
      trigger.disabled=!!sel.disabled; trigger.setAttribute('aria-disabled',sel.disabled?'true':'false');
      if(sel.required) trigger.setAttribute('aria-required','true'); else trigger.removeAttribute('aria-required');
      // NOTE: use validity.valid, NOT checkValidity(). checkValidity() synchronously
      // fires an 'invalid' event when the select is invalid, and the 'invalid'
      // handler below calls sync() -> infinite recursion -> stack overflow.
      var bad=!sel.disabled && !(sel.validity && sel.validity.valid); trigger.setAttribute('aria-invalid',bad?'true':'false'); wrap.classList.toggle('is-invalid',bad);
      if(!bad){error.hidden=true;error.textContent='';trigger.removeAttribute('aria-describedby');}
      var label=labelText(sel); trigger.setAttribute('aria-label',label+(valueEl.textContent?': '+valueEl.textContent:''));
      Array.from(list.querySelectorAll('[role=option]')).forEach(function(el){ var on=el.dataset.value===sel.value; el.classList.toggle('is-selected',on); el.setAttribute('aria-selected',on?'true':'false'); });
      if(sel.disabled) close();
    }
    function enabled(){ return Array.from(list.querySelectorAll('.csd-option:not(.is-disabled)')); }
    function focusAt(i){ var all=enabled(); if(!all.length)return; focusIndex=Math.max(0,Math.min(i,all.length-1)); all.forEach(function(e,n){e.classList.toggle('is-focused',n===focusIndex);}); trigger.setAttribute('aria-activedescendant',all[focusIndex].id); var el=all[focusIndex], lt=list.scrollTop, lb=lt+list.clientHeight, et=el.offsetTop, eb=et+el.offsetHeight; if(et<lt)list.scrollTop=et; else if(eb>lb)list.scrollTop=eb-list.clientHeight; }
    function portalList(){ if(list.parentNode===document.body)return; list.classList.toggle('csd-list-settings',!!wrap.closest('.settings-dropdown, .br-sheet')); document.body.appendChild(list); list.classList.add('csd-list-portaled'); }
    function restoreList(){ if(list.parentNode===wrap)return; wrap.insertBefore(list,error); list.classList.remove('csd-list-portaled'); list.classList.remove('csd-list-settings'); }
    function position(){ var r=trigger.getBoundingClientRect(), vv=window.visualViewport, vh=vv?vv.height:innerHeight, vw=vv?vv.width:innerWidth, below=vh-r.bottom-8, above=r.top-8, up=above>below&&below<120; list.style.minWidth=r.width+'px'; list.style.maxWidth=Math.max(160,vw-16)+'px'; list.style.left=Math.max(8,Math.min(r.left,vw-(list.offsetWidth||r.width)-8))+'px'; list.style.top=up?'auto':(r.bottom+4)+'px'; list.style.bottom=up?(vh-r.top+4)+'px':'auto'; list.style.maxHeight=Math.max(80,Math.min(280,up?above:below))+'px'; }
    function open(){ if(isOpen||sel.disabled)return; if(openWrap&&openWrap!==wrap)openWrap._csdClose(); openWrap=wrap; isOpen=true; wrap.classList.add('is-open'); trigger.setAttribute('aria-expanded','true'); list.style.display='block'; portalList(); position(); requestAnimationFrame(function(){list.classList.add('is-visible');}); var all=enabled(), ix=all.findIndex(function(e){return e.dataset.value===sel.value;}); focusAt(ix<0?0:ix); }
    function close(instant){ if(!isOpen)return; isOpen=false; if(openWrap===wrap)openWrap=null; wrap.classList.remove('is-open'); trigger.setAttribute('aria-expanded','false'); trigger.removeAttribute('aria-activedescendant'); list.classList.remove('is-visible'); if(instant){ list.style.display='none'; restoreList(); } else { setTimeout(function(){if(!isOpen){list.style.display='none'; restoreList();}},150); } }
    function pick(el){ if(!el||el.classList.contains('is-disabled')||sel.disabled)return; sel.value=el.dataset.value; sel.dispatchEvent(new Event('change',{bubbles:true})); sync(); close(); trigger.focus(); }
    trigger.addEventListener('click',function(e){e.stopPropagation();isOpen?close():open();});
    list.addEventListener('click',function(e){pick(e.target.closest('.csd-option'));});
    trigger.addEventListener('keydown',function(e){ var all=enabled(), k=e.key;
      if(k==='ArrowDown'||k==='ArrowUp'){e.preventDefault();if(!isOpen)open();else focusAt(focusIndex+(k==='ArrowDown'?1:-1));}
      else if(k==='Home'||k==='End'){e.preventDefault();if(!isOpen)open();focusAt(k==='Home'?0:all.length-1);}
      else if(k==='Enter'||k===' '){e.preventDefault();if(isOpen)pick(all[focusIndex]);else open();}
      else if(k==='Escape'){e.preventDefault();close(true);trigger.focus();} else if(k==='Tab')close();
      else if(k.length===1&&!e.ctrlKey&&!e.metaKey&&!e.altKey){ typeBuffer+=k.toLowerCase(); clearTimeout(typeTimer); typeTimer=setTimeout(function(){typeBuffer='';},600); var ix=all.findIndex(function(x){return x.textContent.trim().toLowerCase().startsWith(typeBuffer);}); if(ix>=0){e.preventDefault();if(!isOpen)open();focusAt(ix);} }
    });
    // Preserve native label activation after the select is visually replaced.
    var explicit=sel.id&&document.querySelector('label[for="'+CSS.escape(sel.id)+'"]'); if(explicit) explicit.addEventListener('click',function(e){if(e.target!==trigger){e.preventDefault();trigger.focus();}});
    sel.addEventListener('invalid',function(e){
      e.preventDefault(); sync(); error.textContent=sel.validationMessage||'Choose an option.'; error.hidden=false; trigger.setAttribute('aria-describedby',error.id); trigger.setAttribute('aria-invalid','true'); wrap.classList.add('is-invalid'); trigger.focus();
    });
    sel.addEventListener('change',sync); new MutationObserver(rebuild).observe(sel,{childList:true,subtree:true,attributes:true,attributeFilter:['disabled','selected','label']}); new MutationObserver(function(){wrap.style.display=sel.style.display==='none'?'none':'';sync();}).observe(sel,{attributes:true,attributeFilter:['style','disabled','required','aria-label','aria-labelledby']});
    wrap._csdClose=close; wrap._csdSync=sync; wrap._csdList=list; wrap._csdReposition=function(){if(isOpen)position();}; rebuild();
  }
  document.addEventListener('click',function(){if(openWrap)openWrap._csdClose();});
  // Film adaptation (see the header note): the open menu closes on
  // any scroll outside its own option list and on resize, instead
  // of trailing its row.
  document.addEventListener('scroll',function(e){ if(!openWrap)return; var l=openWrap._csdList; if(l&&(e.target===l||l.contains(e.target)))return; openWrap._csdClose(true); },true);
  addEventListener('resize',function(){if(openWrap)openWrap._csdClose(true);}); if(window.visualViewport) visualViewport.addEventListener('resize',function(){if(openWrap)openWrap._csdClose(true);});
  window.initCustomSelects=function(root){(root||document).querySelectorAll('select:not([data-no-custom]):not([multiple])').forEach(initOne);};
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',function(){window.initCustomSelects();});else window.initCustomSelects();
}());
let frCharting = null, frGameId = null, frSchedule = null;
let frCompareKey = null;
let frSaveTimers = {};
let frView = 'hub', frRubricReturn = 'hub';
let frCollapse = {pilot:null, scouted:null};
let frAddingGame = false, frAddingRow = false;
let frHubRows = [], frSort = {key:null, dir:0};
const $ = s => document.querySelector(s);
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function saved(msg){ const el=$('#frSaved'); if(el) el.textContent = msg || ''; }
// ── Undo (charting edits) ────────────────────────────────────────
// One in-page stack for the open charting view: the last ~20 field
// edits (trait marks, notes, Down/Distance/Type/Context/Result), each
// carrying the value from BEFORE the edit. Undo pops an entry,
// restores that value in state + control, and re-saves through the
// normal autosave path (an undo is not itself recorded). Drag
// reorders are structure, not field edits — never recorded here.
// The one Undo button renders inside the play grid's first header
// cell (renderGameBody), so it rides the sticky header's pinning
// and stays reachable at any scroll depth while a game is open.
let frUndoStack = [], frFieldSnap = {}, frNotesBase = {}, frUndoFor = '';
function frPlayCtx(playId){
  if(!frCharting) return null;
  for(const g of frCharting.games){
    const p=g.plays.find(x=>x.id===playId);
    if(p) return {game:g, play:p};
  }
  return null;
}
function frPushUndo(e){
  const ctx=frPlayCtx(e.play_id); if(ctx) e.game_id=ctx.game.id;
  frUndoStack.push(e);
  if(frUndoStack.length>20) frUndoStack.shift();
  frSyncUndoBtn();
}
function frSyncUndoBtn(){
  const b=$('#frUndoBtn'); if(b) b.disabled=!frUndoStack.length;
}
function frResetUndoFor(refKey){
  if(frUndoFor===refKey) return;
  frUndoFor=refKey; frUndoStack=[]; frFieldSnap={}; frNotesBase={};
  frSyncUndoBtn();
}
async function frUndo(){
  while(frUndoStack.length){
    const e=frUndoStack.pop(); frSyncUndoBtn();
    const ctx=frPlayCtx(e.play_id); if(!ctx) continue;  // play deleted
    const game=ctx.game, play=ctx.play;
    // Inert under the locks: my completion locks my marks + notes;
    // any completion freezes the structural selects.
    if(e.kind==='mark' || e.field==='notes'){
      if(game.is_complete) continue;
    } else if(game.is_complete || game.structure_frozen){ continue; }
    if(e.kind==='mark'){
      play.marks=play.marks||{};
      if(e.prev==null) delete play.marks[e.trait];
      else play.marks[e.trait]=e.prev;
    } else {
      play[e.field]=e.prev;
      if(frFieldSnap[play.id]) frFieldSnap[play.id][e.field]=e.prev;
    }
    const tr=document.querySelector('tr[data-play-id="'+play.id+'"]');
    if(tr){
      if(e.kind==='mark'){
        tr.querySelectorAll('.fr-marks').forEach(grp=>{
          if(grp.dataset.trait!==e.trait) return;
          grp.querySelectorAll('.fr-mark').forEach(b=>
            b.classList.toggle('active',
              (play.marks||{})[e.trait]===parseInt(b.dataset.v,10)));
        });
      } else if(e.field==='notes'){
        const inp=tr.querySelector('input[data-field="notes"]');
        if(inp) inp.value=e.prev||'';
      } else {
        const sel=tr.querySelector('select[data-field="'+e.field+'"]');
        if(sel){ sel.value=(e.prev==null?'':String(e.prev));
          const cw=sel.closest('.csd-wrap'); if(cw&&cw._csdSync) cw._csdSync(); }
      }
      queueSavePlay(play.id, tr, true);
    } else {
      // The play's game is not the open one: save from the play
      // object itself, same PATCH + refresh as a grid save.
      frSavePlayObject(play);
    }
    return;
  }
}
document.addEventListener('keydown', e=>{
  if(!((e.ctrlKey||e.metaKey) && !e.shiftKey &&
       (e.key==='z' || e.key==='Z'))) return;
  const t=e.target;
  // Typing in a text field keeps the browser's native text undo.
  if(t && (t.tagName==='INPUT' || t.tagName==='TEXTAREA')) return;
  const cv=$('#frChartView');
  if(!cv || cv.style.display==='none' || !frUndoStack.length) return;
  e.preventDefault(); frUndo();
});
async function api(path, opts){
  const r = await fetch(path, Object.assign({headers:{'Content-Type':'application/json'}}, opts||{}));
  if(!r.ok){
    let msg='Request failed: '+r.status;
    try{ const j=await r.json(); if(j && j.error) msg=j.error; }catch(e){}
    // A stale session answers API calls with this exact 403; the
    // honest recovery is the sign-in door, not a dead click. Other
    // 403s (the pilot gate) carry their own message and stay put.
    if(r.status===403 && msg==='Scouting sign-in required'){
      location.href='/admin/scouting/login';
    }
    const err=new Error(msg); err.status=r.status;
    throw err;
  }
  return r.status===204 ? null : r.json();
}
async function frRefreshPage(){
  // The app's Refresh Data / pull-to-refresh hook for this page:
  // reload the film data in place instead of the document path,
  // which has no league document to prove fresh here.
  await loadIndex();
  await loadPilot();
  if(frCharting){
    await reloadCharting();
    await loadSchedule();
  }
}
window.brPageRefresh = frRefreshPage;
function showView(name){
  frHideMarkTip();
  const prev=frView; frView=name;
  $('#frHubView').style.display = name==='hub' ? 'block' : 'none';
  $('#frChartView').style.display = name==='chart' ? 'block' : 'none';
  $('#frRubricView').style.display = name==='rubric' ? 'block' : 'none';
  // Scroll to the top only when entering a fresh view. Returning to
  // the hub keeps the hub's scroll place (its DOM is never rebuilt),
  // and coming back from the Rubric keeps the chart's place too.
  if(prev!==name && name!=='hub' && prev!=='rubric') window.scrollTo(0,0);
}
function frSetCalls(btn, open){
  btn.setAttribute('aria-expanded', open?'true':'false');
  const w=btn.nextElementSibling;
  if(w) w.classList.toggle('collapsed', !open);
}
function frToggleCalls(btn){
  frSetCalls(btn, btn.getAttribute('aria-expanded')!=='true');
}
function frCollapseCalls(sel){
  document.querySelectorAll(sel).forEach(b=>frSetCalls(b,false));
}
function frShowRubric(){
  frRubricReturn = frView==='chart' ? 'chart' : 'hub';
  // The rubric follows the player being scouted: entered from a
  // charting view it opens on that charting's position (the
  // position switcher's current value); entered from the hub it
  // opens on the first tab. A manual tab switch then stands
  // until the next entry.
  const pos = (frRubricReturn==='chart' && frCharting
    && ['QB','RB','WR','TE'].includes(frCharting.charted_position))
    ? frCharting.charted_position : 'QB';
  frRubricTab(pos);
  // Both calls disclosures start collapsed on every entry.
  frCollapseCalls('.fr-rubric-method .fr-calls-toggle');
  showView('rubric');
}
function frRubricTab(pos){
  document.querySelectorAll('.fr-rtab').forEach(b=>{
    const on=b.dataset.rtab===pos;
    b.classList.toggle('active',on);
    b.setAttribute('aria-selected', on?'true':'false');
  });
  document.querySelectorAll('.fr-rubric-panel').forEach(p=>{
    p.hidden = p.dataset.rpanel!==pos;
  });
  // The method block carries the active position's charting
  // calls as part of the method; they live only there.
  document.querySelectorAll('.fr-rubric-mcalls').forEach(p=>{
    p.hidden = p.dataset.mcalls!==pos;
  });
  // The position's calls disclosure restarts collapsed on
  // every tab switch; the toggle follows the active position.
  frCollapseCalls('.fr-rubric-mcalls .fr-calls-toggle');
}
function frBackFromRubric(){ showView(frRubricReturn); }
function frCollapseDefault(which){
  // The pilot list starts collapsed in both states: while the
  // pilot runs, its 51 rows would bury the hub's tools below
  // them; once it completes, the section is a finished record
  // and stays shut. The header carries the progress instead.
  if(which==='pilot') return false;
  return frHubRows.length > 0;
}
function frCollapseExpanded(which){
  const v=frCollapse[which];
  return v==null ? frCollapseDefault(which) : v;
}
function frApplyCollapse(which){
  const wrap = which==='pilot' ? $('#frPilotWrap') : $('#frIndexWrap');
  const btn = which==='pilot' ? $('#frPilotToggle') : $('#frScoutedToggle');
  const ex = frCollapseExpanded(which);
  if(wrap) wrap.classList.toggle('collapsed', !ex);
  if(btn) btn.setAttribute('aria-expanded', ex ? 'true' : 'false');
}
function frToggleCollapse(which){
  frCollapse[which] = !frCollapseExpanded(which);
  frApplyCollapse(which);
}
let frSearchTimer=null, frSearchSeq=0;
function frSearchInput(el){
  clearTimeout(frSearchTimer);
  frSearchTimer=setTimeout(async()=>{
    const q=el.value.trim(); const box=$('#frSearchResults'); box.innerHTML='';
    if(q.length<2) return;
    const seq=++frSearchSeq;
    let data;
    try{ data=await api('/api/film-room/search?q='+encodeURIComponent(q)); }
    catch(e){ return; }
    if(seq!==frSearchSeq) return;
    const results=data.results||[];
    if(!results.length){
      box.innerHTML='<div class="fr-muted">No matches</div>';
      return;
    }
    results.forEach(p=>{
      const b=document.createElement('button'); b.className='fr-search-item'; b.type='button';
      b.textContent=p.name+' · '+p.position+' · '+(p.school||'')+' · '+(p.draft_class_year||'');
      b.onclick=()=>frSelectPlayer(p); box.appendChild(b);
    });
  },220);
}
async function frOpenPreview(playerRef, pos){
  const q='/api/film-room/charting?player_ref='+encodeURIComponent(playerRef)
    +(pos?'&charted_position='+encodeURIComponent(pos):'');
  const data=await api(q);
  frCharting=data.charting; frCompareKey=null;
  frResetUndoFor(frCharting.player_ref+'|'+frCharting.charted_position);
  frGameId = frCharting.games.length ? frCharting.games[0].id : null;
  // Clear the add-game form with the player switch: until the new
  // schedule lands it must not still offer the previous player's
  // opponents (or his last picked date).
  frSchedule=null; frToggleAddGame(false); renderCharting(); renderAddGame(); loadSchedule(); showView('chart');
}
async function frSelectPlayer(p){
  // Opening a player is a read: the preview endpoint creates
  // nothing, so the player joins the Scouted list only when the
  // first game is added.
  try{ await frOpenPreview(p.player_ref, p.position || null); }
  catch(e){ saved(e.message || 'Could not open player'); }
}
async function frSwitchPosition(pos){
  if(!frCharting || pos===frCharting.charted_position) return;
  const btns=document.querySelectorAll('.fr-pos-btn');
  btns.forEach(b=>{ b.disabled=true; });
  try{ await frOpenPreview(frCharting.player_ref, pos); }
  catch(e){ saved(e.message || 'Could not switch position'); }
  btns.forEach(b=>{ b.disabled=false; });
}
async function frOpenCharting(cid){
  try{
    const d=await api('/api/film-room/chartings/'+cid);
    frCharting=d.charting; frCompareKey=null; frGameId = frCharting.games.length ? frCharting.games[0].id : null;
    frResetUndoFor(frCharting.player_ref+'|'+frCharting.charted_position);
    frSchedule=null; frToggleAddGame(false); renderCharting(); renderAddGame(); loadSchedule(); showView('chart');
  }catch(e){ saved(e.message || 'Could not open charting'); }
}
function frSortValue(p, key){
  if(key==='name') return (p.name||'').toLowerCase();
  if(key==='position') return (p.charted_position||'');
  if(key==='class') return p.draft_class_year==null ? null : p.draft_class_year;
  if(key==='plays') return p.plays_charted;
  if(key==='grade') return p.film_grade;
  return null;
}
function frSortedRows(){
  if(!frSort.key || !frSort.dir) return frHubRows.slice();
  const key=frSort.key, dir=frSort.dir;
  return frHubRows.slice().sort((a,b)=>{
    const va=frSortValue(a,key), vb=frSortValue(b,key);
    if(key==='grade'){
      const qa = va!=null, qb = vb!=null;
      if(qa!==qb) return qa ? -1 : 1;
      if(!qa) return 0;
      return (va-vb)*dir;
    }
    if(va==null && vb==null) return 0;
    if(va==null) return 1;
    if(vb==null) return -1;
    if(typeof va==='string') return va.localeCompare(vb)*dir;
    return (va-vb)*dir;
  });
}
function frSortClick(key){
  if(frSort.key!==key){ frSort={key:key, dir:-1}; }
  else if(frSort.dir===-1){ frSort.dir=1; }
  else { frSort={key:null, dir:0}; }
  renderHub();
}
function frOthersOf(rows){
  const seen={}, out=[];
  (rows||[]).forEach(r=>{ (r.others||[]).forEach(o=>{ if(!seen[o.grader]){ seen[o.grader]=1; out.push(o); } }); });
  return out;
}
function frOthersHead(rows){
  const all=frOthersOf(rows);
  if(!all.length) return '';
  if(all.length===1) return all[0].label || all[0].grader || '';
  return 'Other scouts';
}
function frOthersCell(p){
  const others=p.others||[];
  if(!others.length) return '';
  if(others.length===1) return esc(others[0].status||'');
  return others.map(o=>'<div>'+esc(o.label||o.grader)+': '+esc(o.status||'')+'</div>').join('');
}
function renderHub(){
  const tbody=$('#frIndexBody'); tbody.innerHTML='';
  const cnt=$('#frIndexCount'); if(cnt) cnt.textContent = frHubRows.length ? String(frHubRows.length) : '';
  const oh=$('#frOtherHead'); if(oh) oh.textContent = frOthersHead(frHubRows);
  document.querySelectorAll('.fr-sort-th').forEach(th=>{
    const caret = th.querySelector('.fr-caret');
    if(caret) caret.textContent = (frSort.key===th.dataset.sort && frSort.dir) ? (frSort.dir===-1?'▾':'▴') : '';
  });
  frSortedRows().forEach(p=>{
    const tr=document.createElement('tr');
    tr.innerHTML='<td class="fr-hub-name">'+esc(p.name)+'</td><td>'+esc(p.charted_position)+'</td><td>'+esc(p.school||'')+'</td><td>'+esc(p.draft_class_year||'')+'</td><td>'+p.games_charted+'</td><td>'+p.plays_charted+'</td><td>'+(p.film_grade==null?'Not enough evidence':p.film_grade.toFixed(2)+' ('+p.qualifying_count+' of '+p.trait_count+' traits)')+'</td><td>'+frOthersCell(p)+'</td>';
    tr.style.cursor='pointer'; tr.onclick=()=>frOpenCharting(p.charting_id);
    tbody.appendChild(tr);
  });
  if(!frHubRows.length){
    const tr=document.createElement('tr');
    tr.innerHTML='<td colspan="8" class="fr-muted">No players charted yet</td>';
    tbody.appendChild(tr);
  }
  frApplyCollapse('scouted');
}
async function loadIndex(){
  const data=await api('/api/film-room/players');
  frHubRows=data.players||[]; renderHub();
}
let frPilot = null;
async function loadPilot(){
  const data=await api('/api/film-room/pilot');
  frPilot=data.pilot||null; renderPilot();
}
function renderPilot(){
  if(!frPilot) return;
  const card=$('#frPilotCard'); if(!card) return;
  $('#frPilotState').textContent = frPilot.is_complete ? 'Complete' : '';
  const players=frPilot.players||[];
  const cnt=$('#frPilotCount');
  if(cnt){
    if(frPilot.is_complete || !players.length){
      // The finished record keeps the bare count it has always
      // shown next to the Complete tag.
      cnt.textContent = players.length ? String(players.length) : '';
    } else {
      // The header carries the requesting scout's progress so
      // the list itself can stay collapsed: how many of the set
      // he has charted, and how many of those are complete.
      const done=players.filter(p=>p.my_status==='Complete').length;
      const charted=players.filter(
        p=>p.my_status && p.my_status!=='Not started').length;
      cnt.textContent = charted+' charted · '+done+' complete of '
        +players.length;
    }
  }
  const oh=$('#frPilotOtherHead');
  if(oh) oh.textContent = frOthersHead(players);
  const ctl=$('#frPilotControls'); ctl.innerHTML='';
  if(frPilot.can_manage){
    const b=document.createElement('button'); b.type='button'; b.className='fr-btn small';
    b.textContent = frPilot.is_complete ? 'Reopen pilot' : 'Mark pilot complete';
    b.onclick=frTogglePilot; ctl.appendChild(b);
  }
  frApplyCollapse('pilot');
  const addCard=$('#frAddPlayerCard');
  if(addCard) addCard.style.display = frPilot.is_complete ? 'block' : 'none';
  const tbody=$('#frPilotBody'); tbody.innerHTML='';
  players.forEach(p=>{
    const tr=document.createElement('tr');
    tr.innerHTML='<td class="fr-hub-name">'+esc(p.name)+'</td><td>'+esc(p.position)+'</td><td>'+esc(p.school||'')+'</td><td>'+esc(p.draft_class_year||'')+'</td><td>'+p.games_charted+'</td><td>'+p.plays_charted+'</td><td>'+(p.film_grade==null?'Not enough evidence':p.film_grade.toFixed(2))+'</td><td>'+esc(p.my_status||'')+'</td><td>'+frOthersCell(p)+'</td>';
    if(p.resolved && p.player_ref){
      tr.style.cursor='pointer';
      tr.onclick=()=>frSelectPlayer({player_ref:p.player_ref, position:p.position});
    }
    tbody.appendChild(tr);
  });
}
async function frTogglePilot(){
  const action = frPilot && frPilot.is_complete ? 'reopen' : 'complete';
  try{
    await api('/api/film-room/pilot/'+action,{method:'POST',body:'{}'});
  }catch(e){ return; }
  await loadPilot().catch(()=>{});
  loadIndex();
}
function renderGrades(){
  if(!frCharting) return; const g=frCharting.grades;
  const fg=$('#frFilmGrade');
  if(g.film_grade==null){
    let status='Not enough evidence yet';
    if(g.closest_remaining) status+=' · '+g.closest_remaining+' more plays on the closest trait';
    fg.innerHTML='<div class="fr-film-grade"><div class="fr-film-grade-label">Film grade</div><div class="fr-muted">'+esc(status)+'</div></div>';
  } else {
    fg.innerHTML='<div class="fr-film-grade"><div class="fr-film-grade-label">Film grade</div><div class="fr-film-grade-value">'+g.film_grade.toFixed(2)+'</div><div class="fr-film-grade-sub">Mean of <strong>'+g.qualifying_count+'</strong> qualifying traits · <strong>'+esc(g.film_band||'')+'</strong></div></div>';
  }
  const box=$('#frTraitRows'); box.innerHTML='';
  g.traits.forEach(t=>{
    const row=document.createElement('div'); row.className='fr-trait-row';
    let gradeHtml, meta, pct, qual=false;
    if(t.qualifying && t.grade!=null){
      qual=true; gradeHtml=t.grade.toFixed(2);
      meta=t.plays_charted+' plays charted · Mean mark '+(t.mean>=0?'+':'')+Number(t.mean).toFixed(2)+' · '+esc(t.band||'');
      pct=Math.max(0, Math.min(100, Math.round(t.grade*10)));
    } else if(t.plays_charted>0){
      gradeHtml='Not enough evidence';
      meta=t.plays_charted+' plays charted · '+(25-t.plays_charted)+' more for a grade';
      pct=Math.max(0, Math.min(100, Math.round(t.plays_charted/25*100)));
    } else {
      gradeHtml='Not enough evidence'; meta='0 plays charted'; pct=0;
    }
    const typeLine=(t.play_types&&t.play_types.length)
      ? '<div class="fr-trait-sits">'+t.play_types.map(s=>esc(s.play_type)+' '+s.count).join(' · ')+'</div>'
      : '';
    const ctxLine=(t.play_contexts&&t.play_contexts.length)
      ? '<div class="fr-trait-sits">'+t.play_contexts.map(s=>esc(s.play_context)+' '+s.count).join(' · ')+'</div>'
      : '';
    row.innerHTML='<div class="fr-trait-top"><span class="fr-trait-name">'+esc(t.trait)+'</span><span class="fr-trait-grade'+(qual?'':' none')+'">'+gradeHtml+'</span></div><div class="fr-trait-meta">'+meta+'</div>'+typeLine+ctxLine+'<div class="fr-meter"><span class="'+(qual?'qual':'')+'" style="width:'+pct+'%"></span></div>';
    box.appendChild(row);
  });
  renderCompare();
}
function frComparePick(key){ frCompareKey=key; renderCompare(); }
function renderCompare(){
  const box=$('#frCompare'); if(!box) return;
  const c=frCharting;
  const others=c.others||[];
  if(!others.length){ box.style.display='none'; return; }
  box.style.display='block';
  const compares=c.compares||{};
  const eligible=others.filter(o=>compares[o.grader]);
  if(!eligible.length){
    box.innerHTML='<div class="fr-card-head"><h2>Compare</h2></div><div class="fr-card-pad">'
      +others.map(o=>'<p class="fr-muted" style="margin:0 0 4px">'+esc(o.label||o.grader)+': '+esc(o.status||'')+'</p>').join('')
      +'</div>';
    return;
  }
  if(!frCompareKey || !compares[frCompareKey]) frCompareKey=eligible[0].grader;
  const cmp=compares[frCompareKey];
  const noEv='<span class="fr-muted">Not enough evidence</span>';
  let rows=cmp.traits.map(t=>'<tr><td>'+esc(t.trait)+'</td><td>'+(t.mine==null?noEv:t.mine.toFixed(2))+'</td><td>'+(t.theirs==null?noEv:t.theirs.toFixed(2))+'</td><td>'+(t.delta==null?'':(t.delta>0?'+':'')+t.delta.toFixed(2))+'</td></tr>').join('');
  rows+='<tr class="fr-cmp-total"><td>Film grade</td><td>'+(cmp.my_film_grade==null?noEv:cmp.my_film_grade.toFixed(2))+'</td><td>'+(cmp.their_film_grade==null?noEv:cmp.their_film_grade.toFixed(2))+'</td><td>'+(cmp.film_delta==null?'':(cmp.film_delta>0?'+':'')+cmp.film_delta.toFixed(2))+'</td></tr>';
  let picker='';
  if(eligible.length>1){
    picker='<div class="fr-cmp-picker">'
      +eligible.map(o=>'<button type="button" class="fr-btn secondary small'+(o.grader===frCompareKey?' fr-cmp-on':'')+'" onclick="frComparePick(\\''+o.grader+'\\')">'+esc(o.label||o.grader)+'</button>').join('')
      +'</div>';
  }
  box.innerHTML='<div class="fr-card-head"><h2>Compare</h2></div>'+picker+'<div class="fr-play-wrap"><table class="fr-table fr-compare-table"><thead><tr><th>Trait</th><th>Mine</th><th>'+esc(cmp.other_label||cmp.other_grader)+'</th><th>Δ</th></tr></thead><tbody>'+rows+'</tbody></table></div>';
}
function currentGame(){ if(!frCharting || frGameId==null) return null; return frCharting.games.find(g=>g.id===frGameId) || null; }
function frMetaText(c){
  // The one-line header meta: the charted position (it follows
  // the position switcher, not the record position), the display
  // school, the class, and the live game/play counts.
  const g=c.games_charted||0, p=c.plays_charted||0;
  return [c.charted_position||'', c.school||'', c.draft_class_year||'',
    g+(g===1?' game':' games'), p+(p===1?' play':' plays')]
    .filter(s=>s!=='').join(' · ');
}
function renderCharting(){
  const c=frCharting; if(!c){ return; }
  $('#frPlayerTitle').textContent=c.player_name;
  $('#frPlayerMeta').textContent=frMetaText(c);
  document.querySelectorAll('.fr-pos-btn').forEach(b=>b.classList.toggle('active', b.dataset.pos===c.charted_position));
  renderGrades();
  renderGamesList();
}
function renderGamesList(){
  // One list, each game exactly once: a header row carrying
  // everything the old chip and the old game bar each repeated
  // (opponent, date, source, plays, my completion). The open game's
  // grid expands directly beneath its own header; tapping the open
  // header collapses it.
  const c=frCharting; if(!c) return;
  const list=$('#frGamesList'); list.innerHTML='';
  const open=currentGame();
  c.games.forEach(g=>{
    const isOpen = !!open && g.id===open.id;
    const item=document.createElement('div');
    item.className='fr-game-item'+(isOpen?' open':'');
    const head=document.createElement('button'); head.type='button';
    head.className='fr-game-head'+(isOpen?' active':'');
    head.setAttribute('aria-expanded', isOpen?'true':'false');
    head.innerHTML='<span class="fr-gh-main"><span class="fr-gh-opp">'+esc(g.opponent||'Game')+'</span><span class="fr-gh-meta">'+esc(g.game_date||'')+(g.film_source?' · '+esc(g.film_source):'')+' · '+g.plays.length+(g.plays.length===1?' play':' plays')+'</span></span>'
      +(g.is_complete?'<span class="fr-complete-tag">Complete</span>':'')
      +'<span class="fr-chev">&#9660;</span>';
    head.onclick=()=>{ frGameId = isOpen ? null : g.id; renderCharting(); };
    item.appendChild(head);
    if(isOpen){
      const body=document.createElement('div');
      body.className='fr-game-body';
      item.appendChild(body);
    }
    list.appendChild(item);
  });
  const bar=$('#frCompleteBar');
  if(open){
    bar.style.display='flex';
    $('#frCompleteTag').textContent = open.is_complete ? 'Complete' : '';
    $('#frCompleteBtn').textContent = open.is_complete ? 'Reopen' : 'Mark game complete';
  } else {
    bar.style.display='none';
  }
  const bodyEl=list.querySelector('.fr-game-body');
  if(bodyEl && open) renderGameBody(bodyEl, open);
}
function selHtml(field, options, cur, locked, extra){
  let h='<select data-field="'+field+'"'+(locked?' disabled':'')+(extra||'')+'>';
  options.forEach(o=>{ h+='<option value="'+esc(o.v)+'"'+(String(cur==null?'':cur)===String(o.v)?' selected':'')+'>'+esc(o.t)+'</option>'; });
  return h+'</select>';
}
function frGapRowHtml(from, to, nTraits){
  // A run of game plays with no charted row. Shared structure:
  // every scout sees the same numbers and the same gaps. The add
  // affordance targets the FIRST missing number; the rest of the
  // gap keeps its line after the add.
  const label=(from===to)
    ? 'Play '+from+' not charted'
    : 'Plays '+from+'\u2013'+to+' not charted';
  return '<tr class="fr-gap-row"><td colspan="'+(8+nTraits)
    +'"><span class="fr-gap-in"><span class="fr-gap-label">'+label
    +'</span><button type="button" class="fr-gap-add" data-n="'
    +from+'">Add play '+from+'</button></span></td></tr>';
}
function frStartRenumber(btn){
  // Tap the game number in the # cell to correct it inline. A
  // renumber is a structure edit (the server freeze applies);
  // committing reloads the charting so order, gaps, and counts all
  // re-derive from the server's numbers.
  const pid=parseInt(btn.dataset.renum,10);
  const play=findPlay(pid); if(!play) return;
  const cur=(play.game_number!=null?play.game_number:play.play_number);
  const input=document.createElement('input');
  input.type='number'; input.min='1'; input.step='1'; input.value=cur;
  input.className='fr-num-edit';
  input.setAttribute('aria-label','Game number for this play');
  btn.replaceWith(input); input.focus(); input.select();
  let done=false;
  const commit=async save=>{
    if(done) return; done=true;
    const v=parseInt(input.value,10);
    if(!save || isNaN(v) || v<1 || v===cur){ renderGamesList(); return; }
    try{
      await api('/api/film-room/plays/'+pid,
        {method:'PATCH', body:JSON.stringify({game_number:v})});
      saved('Saved'); await reloadCharting();
    }catch(e){
      saved(e.message || 'Could not renumber the play');
      renderGamesList();
    }
  };
  input.addEventListener('keydown',e=>{
    if(e.key==='Enter'){ e.preventDefault(); commit(true); }
    else if(e.key==='Escape'){ commit(false); }
  });
  input.addEventListener('blur',()=>commit(true));
}
function renderGameBody(wrap, g){
  frHideMarkTip();
  // Two locks on shared structure: MY completion locks my marks
  // (and, like any completion, the structure); the OTHER scout's
  // completion freezes only the structure — my rating stays open.
  const myLock=!!g.is_complete;
  const structLock=myLock || !!g.structure_frozen;
  const traits=FR_TRAITS[frCharting.charted_position]||[];
  const downOpts=[{v:'',t:''},{v:'1',t:'1st'},{v:'2',t:'2nd'},{v:'3',t:'3rd'},{v:'4',t:'4th'}];
  const distOpts=FR_DISTANCES.map(d=>({v:d,t:d}));
  const typeOpts=[{v:'',t:''}].concat(FR_PLAY_TYPES.map(s=>({v:s,t:s})));
  const ctxOpts=[{v:'',t:''}].concat(FR_PLAY_CONTEXTS.map(s=>({v:s,t:s})));
  const resOpts=[{v:'',t:''}].concat((FR_RESULTS[frCharting.charted_position]||[]).map(s=>({v:s,t:s})));
  let h='<div class="fr-game-actions">'
    +(g.last_edited?'<span class="fr-ga-meta">Last edited '+esc(String(g.last_edited).slice(0,10))+'</span>':'')
    +'<span class="fr-gb-actions"><button type="button" class="fr-btn secondary small" id="frDelGame"'+(structLock?' disabled':'')+'>Delete game</button></span></div>'
    +'<div class="fr-play-wrap"><table class="fr-table fr-play-table"><thead><tr><th><button type="button" class="fr-undo-chip" id="frUndoBtn" onclick="frUndo()"'+(frUndoStack.length?'':' disabled')+'>Undo</button></th><th>Down</th><th>Distance</th><th>Type</th><th>Context</th><th>Result</th><th>'
    + traits.map(t=>'<button type="button" class="fr-th-btn" data-trait="'+esc(t)+'">'+esc(t)+'<span class="fr-th-info">i</span></button>').join('</th><th>')
    +'</th><th>Notes</th><th></th></tr></thead><tbody>';
  // The grid thinks in GAME numbers (the offense's play number in
  // the game's real sequence), not add order: the # cell shows the
  // game number, and the holes between charted numbers render as
  // "not charted" gap lines so a second scout can see exactly
  // which game plays have no row yet. No trailing gap line: the
  // game's total is not known.
  const effNum=p=>(p.game_number!=null?p.game_number:p.play_number);
  let prevNum=0;
  g.plays.forEach(p=>{
    const gn=effNum(p);
    if(gn>prevNum+1) h+=frGapRowHtml(prevNum+1, gn-1, traits.length);
    prevNum=Math.max(prevNum, gn);
    const numHtml=structLock
      ? '<span class="fr-row-num">'+gn+'</span>'
      : '<button type="button" class="fr-row-num fr-num-btn" data-renum="'+p.id+'" title="Set the game number for this play">'+gn+'</button>';
    h+='<tr data-play-id="'+p.id+'"'+(myLock?' class="fr-locked"':(structLock?' class="fr-frozen"':''))+'><td><span class="fr-drag-cell"><button type="button" class="fr-drag" data-drag="'+p.id+'" aria-label="Drag to reorder play"></button>'+numHtml+'</span></td>'
      +'<td>'+selHtml('down', downOpts, p.down, structLock)+'</td>'
      +'<td>'+selHtml('distance', distOpts, p.distance||'', structLock)+'</td>'
      +'<td>'+selHtml('play_type', typeOpts, p.play_type||'', structLock)+'</td>'
      +'<td>'+selHtml('play_context', ctxOpts, p.play_context||'', structLock)+'</td>'
      +'<td>'+selHtml('play_result', resOpts, p.play_result||'', structLock)+'</td><td>'
      + traits.map(t=>{
          const cur=p.marks ? p.marks[t] : null;
          const btns=[-2,-1,0,1,2].map(v=>'<button type="button" class="fr-mark'+(cur===v?' active':'')+'" data-v="'+v+'"'+(myLock?' disabled':'')+'>'+(v>0?'+'+v:v)+'</button>').join('');
          return '<div class="fr-marks" tabindex="0" data-play="'+p.id+'" data-trait="'+esc(t)+'" aria-label="'+esc(t)+'">'+btns+'</div>';
        }).join('</td><td>')
      +'</td><td><input data-field="notes" value="'+esc(p.notes||'')+'"'+(myLock?' disabled':'')+'></td>'
      +'<td>'+(structLock?'':'<button type="button" class="fr-del">Delete</button>')+'</td></tr>';
  });
  const nextNum=g.plays.length?Math.max(...g.plays.map(effNum))+1:1;
  h+='</tbody></table></div>'
    // Add play lives under the last play row, at the bottom of the
    // grid: charting is append-at-the-bottom, so the control is
    // always where the next play goes, never back up in the game bar.
    // Adding a play is allowed even on a completed game — the play is
    // shared structure with no marks yet; each scout's own lock
    // still governs their rating of it. The number field carries the
    // suggested next game number and stays editable, so a scout who
    // skipped plays types the real one instead.
    +'<div class="fr-add-row-bar"><label class="fr-add-num">Play <input type="number" id="frAddNum" min="1" step="1" value="'+nextNum+'"></label><button type="button" class="fr-btn secondary small" id="frAddRow">Add play</button></div>'
    +'<p class="fr-note">Result: recorded for context only, never scored.</p>';
  wrap.innerHTML=h;
  frBindTraitHeaders(wrap);
  const tbody=wrap.querySelector('tbody');
  tbody.querySelectorAll('.fr-drag').forEach(h=>h.addEventListener('pointerdown',e=>frStartDrag(e,h)));
  tbody.querySelectorAll('.fr-num-btn').forEach(b=>b.addEventListener('click',()=>frStartRenumber(b)));
  tbody.querySelectorAll('.fr-gap-add').forEach(b=>b.addEventListener('click',async()=>{
    const n=parseInt(b.dataset.n,10); b.disabled=true;
    try{
      await api('/api/film-room/games/'+g.id+'/plays',
        {method:'POST', body:JSON.stringify({game_number:n})});
      saved('Saved'); await reloadCharting();
    }catch(e){
      saved(e.message || 'Could not add the play'); b.disabled=false;
    }
  }));
  tbody.querySelectorAll('tr').forEach(tr=>{
    const play=findPlay(parseInt(tr.dataset.playId,10)); if(!play) return;
    // Undo snapshots: selects record their pre-edit value on change;
    // notes record the value from before the editing burst (focus)
    // when the burst commits (change).
    if(!frFieldSnap[play.id]) frFieldSnap[play.id]={
      down:(play.down==null?null:play.down), distance:play.distance||'',
      play_type:play.play_type||'', play_context:play.play_context||'',
      play_result:play.play_result||''};
    tr.querySelectorAll('select').forEach(inp=>inp.addEventListener('change',()=>{
      const f=inp.dataset.field; let nv=inp.value;
      if(f==='down') nv=(nv===''?null:parseInt(nv,10));
      const snap=frFieldSnap[play.id];
      if(snap && snap[f]!==nv){
        frPushUndo({play_id:play.id, kind:'field', field:f, prev:snap[f]});
        snap[f]=nv;
      }
      queueSavePlay(play.id,tr);
    }));
    tr.querySelectorAll('input').forEach(inp=>{
      inp.addEventListener('input',()=>queueSavePlay(play.id,tr));
      inp.addEventListener('focus',()=>{
        if(frNotesBase[play.id]===undefined)
          frNotesBase[play.id]=play.notes||'';
      });
      inp.addEventListener('change',()=>{
        const base=frNotesBase[play.id]; delete frNotesBase[play.id];
        if(base!==undefined && inp.value!==base)
          frPushUndo({play_id:play.id, kind:'field', field:'notes', prev:base});
      });
    });
    tr.querySelectorAll('.fr-marks').forEach(group=>{
      group.querySelectorAll('.fr-mark').forEach(b=>b.addEventListener('click',()=>{
        if(frLpSuppress){ frLpSuppress=false; return; }
        frHideMarkTip();
        setMark(play,group,b); queueSavePlay(play.id,tr,true);
      }));
      frBindMarkTip(group);
      group.addEventListener('keydown',e=>markKey(e,play,group,tr));
    });
    const del=tr.querySelector('.fr-del');
    if(del) del.onclick=async()=>{
      const hasWork=(play.marks && Object.keys(play.marks).length) || (play.notes && String(play.notes).trim());
      if(hasWork && !window.confirm('Delete this play?')) return;
      try{ await api('/api/film-room/plays/'+play.id,{method:'DELETE'}); await reloadCharting(); }
      catch(e){ saved(e.message || 'Could not delete the play'); }
    };
  });
  const addBtn=$('#frAddRow');
  if(addBtn) addBtn.onclick=async()=>{
    if(frAddingRow) return;
    frAddingRow=true; addBtn.disabled=true;
    try{
      const numEl=$('#frAddNum');
      const typed=numEl?parseInt(numEl.value,10):NaN;
      const body=(isNaN(typed)||typed<1)?{}:{game_number:typed};
      const d=await api('/api/film-room/games/'+g.id+'/plays',
        {method:'POST', body:JSON.stringify(body)});
      // The new play lands at its game number, not at the end:
      // insert it in game-number order so the grid (and its gaps)
      // re-render truthfully without a refetch.
      const np=d.play;
      const nEff=(np.game_number!=null?np.game_number:np.play_number);
      let at=g.plays.findIndex(p=>(p.game_number!=null?p.game_number:p.play_number)>nEff);
      if(at<0) at=g.plays.length;
      g.plays.splice(at,0,np);
      frCharting.plays_charted+=1; renderCharting();
      const live=document.querySelector('tr[data-play-id="'+np.id+'"]');
      if(live){ const first=live.querySelector('.csd-trigger,select,input'); if(first) first.focus(); }
      saved('Saved');
    }catch(e){ saved(e.message || 'Could not add the play'); }
    frAddingRow=false;
  };
  const delBtn=$('#frDelGame');
  if(delBtn) delBtn.onclick=async()=>{
    if(!window.confirm('Delete this game and its plays?')) return;
    try{ await api('/api/film-room/games/'+g.id,{method:'DELETE'}); frGameId=null; await reloadCharting(); }
    catch(e){ saved(e.message || 'Could not delete the game'); }
  };
  // The row selects render native in the markup above; the CSD
  // enhancer wraps them in place (idempotent per select).
  if(window.initCustomSelects) window.initCustomSelects(wrap);
  frQueueStickyHead();
}
// ── Drag reorder ─────────────────────────────────────────────────
// Dragging starts ONLY from the row's grip handle (pointer capture +
// touch-action:none on the handle), so page scroll, the grid's
// horizontal scroll, and every other control in the row behave as
// usual. While a drag is active, page and grid scrolling are locked
// (html.fr-drag-lock + the wrap's own lock class). The dragged row
// itself hops slot to slot in the DOM as the pointer crosses each
// neighbour's midpoint — no transform on the <tr>, so the sticky
// first column and the pinned thead are untouched. On release the
// new order commits through the reorder endpoint (shared structure,
// adds class: allowed under a completion); on failure the grid
// re-renders from state, snapping the rows back, and the error
// surfaces in the save line. Moves are NOT undo entries.
function frStartDrag(e, handle){
  if(e.pointerType==='mouse' && e.button!==0) return;
  const tr=handle.closest('tr'); if(!tr) return;
  const tbody=tr.parentNode, wrap=tr.closest('.fr-play-wrap');
  const game=currentGame(); if(!game) return;
  // Gap lines are derived display, not rows: they leave the DOM
  // for the drag (the number set a drag preserves means the same
  // gaps come back on the re-render at drop).
  tbody.querySelectorAll('.fr-gap-row').forEach(r=>r.remove());
  e.preventDefault();
  try{ handle.setPointerCapture(e.pointerId); }catch(err){}
  const startOrder=Array.from(tbody.querySelectorAll('tr'))
    .map(r=>parseInt(r.dataset.playId,10));
  tr.classList.add('fr-dragging');
  document.documentElement.classList.add('fr-drag-lock');
  if(wrap) wrap.classList.add('fr-drag-lock');
  let done=false;
  const move=ev=>{
    let idx=Array.from(tbody.children).indexOf(tr);
    while(idx>0){
      const above=tbody.children[idx-1];
      const r=above.getBoundingClientRect();
      if(ev.clientY < r.top + r.height/2){
        tbody.insertBefore(tr, above); idx--;
      } else break;
    }
    while(idx<tbody.children.length-1){
      const below=tbody.children[idx+1];
      const r=below.getBoundingClientRect();
      if(ev.clientY > r.top + r.height/2){
        tbody.insertBefore(below, tr); idx++;
      } else break;
    }
  };
  const finish=async cancelled=>{
    if(done) return; done=true;
    document.removeEventListener('pointermove', move);
    document.removeEventListener('pointerup', up);
    document.removeEventListener('pointercancel', cancel);
    tr.classList.remove('fr-dragging');
    document.documentElement.classList.remove('fr-drag-lock');
    if(wrap) wrap.classList.remove('fr-drag-lock');
    if(cancelled){ renderGamesList(); return; }
    const newOrder=Array.from(tbody.querySelectorAll('tr'))
      .map(r=>parseInt(r.dataset.playId,10));
    if(newOrder.join(',')===startOrder.join(',')) return;
    try{
      const d=await api('/api/film-room/games/'+game.id+'/plays/reorder',
        {method:'POST', body:JSON.stringify({play_ids:newOrder})});
      // The server moved the plays between the SAME numbered
      // slots: take each play's new play_number/game_number from
      // the response, re-sort into game-number order, and re-render
      // so the numbers and the gap lines are the server's truth.
      const byId={};
      (d.plays||[]).forEach(p=>{ byId[p.id]=p; });
      game.plays.forEach(p=>{
        const u=byId[p.id];
        if(u){ p.play_number=u.play_number; p.game_number=u.game_number; }
      });
      const eff=p=>(p.game_number!=null?p.game_number:p.play_number);
      game.plays.sort((a,b)=>eff(a)-eff(b));
      renderGamesList();
      saved('Saved');
    }catch(err){
      renderGamesList();
      saved(err.message || 'Could not reorder plays');
    }
  };
  const up=()=>finish(false);
  const cancel=()=>finish(true);
  // Move/up listen on the document, not the handle: each DOM swap
  // re-parents the dragged row, which drops the handle's pointer
  // capture in Chromium — document-level listeners keep the drag
  // (and, critically, the drop) alive across every swap.
  document.addEventListener('pointermove', move);
  document.addEventListener('pointerup', up);
  document.addEventListener('pointercancel', cancel);
}
function setMark(play,group,btn){
  const v=parseInt(btn.dataset.v,10); const trait=group.dataset.trait;
  play.marks=play.marks||{};
  const prev=(play.marks[trait]===undefined?null:play.marks[trait]);
  if(play.marks[trait]===v){ delete play.marks[trait]; } else { play.marks[trait]=v; }
  const now=(play.marks[trait]===undefined?null:play.marks[trait]);
  if(prev!==now) frPushUndo({play_id:play.id, kind:'mark', trait:trait, prev:prev});
  group.querySelectorAll('.fr-mark').forEach(b=>b.classList.toggle('active', play.marks[trait]===parseInt(b.dataset.v,10)));
}
function markKey(e,play,group,tr){
  let v=null;
  if(e.key==='Backspace'||e.key==='Delete'||e.key===' '){ v='blank'; }
  else if(['-2','-1','0','1','2'].includes(e.key)){ v=parseInt(e.key,10); }
  else if(e.key==='+' ){ group.dataset.plus='1'; return; }
  else if(group.dataset.plus && ['1','2'].includes(e.key)){ v=parseInt(e.key,10); group.dataset.plus=''; }
  else return;
  e.preventDefault(); play.marks=play.marks||{}; const trait=group.dataset.trait;
  const prev=(play.marks[trait]===undefined?null:play.marks[trait]);
  if(v==='blank') delete play.marks[trait]; else play.marks[trait]=v;
  const now=(play.marks[trait]===undefined?null:play.marks[trait]);
  if(prev!==now) frPushUndo({play_id:play.id, kind:'mark', trait:trait, prev:prev});
  group.querySelectorAll('.fr-mark').forEach(b=>b.classList.toggle('active', play.marks[trait]===parseInt(b.dataset.v,10)));
  queueSavePlay(play.id,tr,true);
}
function playPayload(tr,play){
  const p={marks:play.marks||{}};
  tr.querySelectorAll('select,input').forEach(i=>{
    if(!i.dataset.field) return;
    let v=i.value;
    if(i.dataset.field==='down') v = v==='' ? null : parseInt(v,10);
    p[i.dataset.field]=v;
  });
  return p;
}
async function frAfterPlaySave(play, d){
  Object.assign(play,d.play||{});
  if(frCharting.charting_id){
    const detail=await api('/api/film-room/chartings/'+frCharting.charting_id);
    frCharting.grades=detail.charting.grades; frCharting.plays_charted=detail.charting.plays_charted; frCharting.games_charted=detail.charting.games_charted; frCharting.compare=detail.charting.compare; frCharting.other_status=detail.charting.other_status; frCharting.others=detail.charting.others; frCharting.compares=detail.charting.compares;
  } else {
    // First mark from a preview: the save ensured my charting
    // server-side — pick up its id and my grades without a
    // full re-render of the grid I'm editing.
    const prev=await api('/api/film-room/charting?player_ref='+encodeURIComponent(frCharting.player_ref)+'&charted_position='+encodeURIComponent(frCharting.charted_position));
    if(prev.charting){
      frCharting.charting_id=prev.charting.charting_id; frCharting.grades=prev.charting.grades; frCharting.plays_charted=prev.charting.plays_charted; frCharting.games_charted=prev.charting.games_charted; frCharting.compare=prev.charting.compare; frCharting.other_status=prev.charting.other_status; frCharting.others=prev.charting.others; frCharting.compares=prev.charting.compares;
    }
  }
  renderGrades(); renderHubMeta(); saved('Saved'); loadIndex(); loadPilot().catch(()=>{});
}
async function frSavePlayObject(play){
  // Save a play whose row is not rendered (its game is collapsed):
  // the payload comes from the play object instead of grid controls.
  saved('Saving…');
  try{
    const p={marks:play.marks||{}, down:(play.down==null?null:play.down),
      distance:play.distance||'', play_type:play.play_type||'',
      play_context:play.play_context||'',
      play_result:play.play_result||'', notes:play.notes||''};
    const d=await api('/api/film-room/plays/'+play.id,{method:'PATCH',body:JSON.stringify(p)});
    await frAfterPlaySave(play, d);
  }catch(e){ saved('Save failed'); }
}
function queueSavePlay(playId,tr,immediate){
  saved('Saving…');
  const run=async()=>{
    delete frSaveTimers[playId];
    const play=findPlay(playId); if(!play) return;
    try{
      const d=await api('/api/film-room/plays/'+playId,{method:'PATCH',body:JSON.stringify(playPayload(tr,play))});
      await frAfterPlaySave(play, d);
    }catch(e){ saved('Save failed'); }
  };
  // One timer per play: a single shared timer let an edit to play B
  // silently cancel play A's pending save inside the debounce window.
  clearTimeout(frSaveTimers[playId]);
  if(immediate) run(); else frSaveTimers[playId]=setTimeout(run,400);
}
function renderHubMeta(){
  $('#frPlayerMeta').textContent=frMetaText(frCharting);
}
function findPlay(id){ if(!frCharting) return null; for(const g of frCharting.games){ for(const p of g.plays){ if(p.id===id) return p; } } return null; }
async function reloadCharting(){
  if(!frCharting) return;
  // Fresh server state replaces the grid: pre-edit snapshots are
  // rebuilt lazily from the new play objects (undo entries carry
  // their own previous values and survive).
  frFieldSnap={}; frNotesBase={};
  if(!frCharting.charting_id){
    // A previewed player has no record to re-read; re-run the read.
    await frOpenPreview(frCharting.player_ref, frCharting.charted_position);
    return;
  }
  const d=await api('/api/film-room/chartings/'+frCharting.charting_id);
  frCharting=d.charting;
  if(frGameId && !frCharting.games.find(g=>g.id===frGameId)) frGameId = frCharting.games.length ? frCharting.games[0].id : null;
  renderCharting(); loadIndex();
}
async function loadSchedule(){
  if(!frCharting) return;
  try{
    const d=await api('/api/film-room/schedule?player_ref='+encodeURIComponent(frCharting.player_ref));
    frSchedule=d.schedule;
  }catch(e){ frSchedule=null; }
  renderAddGame();
}
function frToggleAddGame(open){
  const sec=$('#frAddGameSection'); const btn=$('#frShowAddGame');
  if(sec) sec.hidden=!open;
  if(btn) btn.style.display=open?'none':'';
  if(open){ const sel=$('#frOpp'); if(sel){ const cw=sel.closest('.csd-wrap'); const trig=cw?cw.querySelector('.csd-trigger'):null; (trig||sel).focus(); } }
}
function renderAddGame(){
  const sel=$('#frOpp'); const date=$('#frDate');
  sel.innerHTML='';
  // The date is always the user's to edit. A real schedule entry
  // fills it with the game's true date; the fallback never
  // pre-fills one — a wrong silent date is worse than an empty one.
  date.readOnly=false;
  if(frSchedule && frSchedule.games && frSchedule.games.length){
    frSchedule.games.forEach(g=>{
      const o=document.createElement('option'); o.value=g.opponent; o.dataset.date=g.game_date||'';
      o.textContent=g.opponent+(g.game_date?' · '+g.game_date:''); sel.appendChild(o);
    });
    if(sel.options.length) date.value=sel.options[0].dataset.date||'';
  } else {
    (frSchedule && frSchedule.teams ? frSchedule.teams : []).forEach(t=>{
      const o=document.createElement('option'); o.value=t; o.textContent=t; sel.appendChild(o);
    });
    date.value='';
  }
  // Add game stays disabled until there is an opponent to add: a tap
  // while the schedule is still loading used to do nothing at all.
  const addBtn=$('#frAddGameBtn');
  if(addBtn) addBtn.disabled = frAddingGame || !sel.options.length;
}
function frOppChange(){
  const sel=$('#frOpp'); const opt=sel.options[sel.selectedIndex];
  if(opt && opt.dataset.date){
    $('#frDate').value=opt.dataset.date;
  }
}
async function frAddGame(){
  if(!frCharting || frAddingGame) return;
  const body={opponent:$('#frOpp').value, game_date:$('#frDate').value, film_source:$('#frSource').value};
  if(!body.opponent){ saved('Pick an opponent first'); return; }
  frAddingGame=true;
  const btn=$('#frAddGameBtn'); if(btn) btn.disabled=true;
  try{
    if(!frCharting.charting_id){
      // First real work on a previewed player: the charting record
      // starts here, at the first game, not at the open.
      const created=await api('/api/film-room/chartings',{method:'POST',body:JSON.stringify({player_ref:frCharting.player_ref, charted_position:frCharting.charted_position})});
      frCharting.charting_id=created.charting.charting_id;
      frCharting.film_player_id=created.charting.film_player_id;
    }
    const d=await api('/api/film-room/chartings/'+frCharting.charting_id+'/games',{method:'POST',body:JSON.stringify(body)});
    // Append the returned game stub in place: the old flow re-fetched
    // the entire charting (every game, every play) plus the whole
    // hub list just to add one empty game.
    const game=d.game; game.plays=game.plays||[];
    frCharting.games.push(game);
    frCharting.games_charted+=1;
    frCharting.plays_charted+=(game.plays||[]).length;
    frGameId=game.id;
    frToggleAddGame(false);
    renderCharting();
    saved('Saved');
    loadPilot().catch(()=>{});
    loadIndex();
  }catch(e){
    saved(e.message || 'Could not add the game');
  }finally{
    frAddingGame=false;
    const b2=$('#frAddGameBtn');
    if(b2) b2.disabled = !($('#frOpp') && $('#frOpp').options.length);
  }
}
async function frToggleComplete(){
  const g=currentGame(); if(!g) return;
  const btn=$('#frCompleteBtn'); if(btn) btn.disabled=true;
  const action=g.is_complete?'reopen':'complete';
  try{
    await api('/api/film-room/games/'+g.id+'/'+action,{method:'POST',body:'{}'});
    if(action==='complete'){
      // A completed game's edits are locked; its undo entries would
      // be inert, so they leave the stack here.
      frUndoStack=frUndoStack.filter(e=>e.game_id!==g.id);
      frSyncUndoBtn();
    }
    await reloadCharting(); saved('Saved');
  }catch(e){
    saved(e.message || 'Could not update the game');
  }finally{
    if(btn) btn.disabled=false;
  }
}
document.addEventListener('DOMContentLoaded',()=>{ window.brPageRefresh = frRefreshPage; loadIndex().catch(()=>{}); loadPilot().catch(()=>{}); });
"""


def _calls_list(lines: list[str]) -> str:
    items = "".join(f"<li>{html.escape(line)}</li>" for line in lines)
    return f'<ul class="fr-calls">{items}</ul>'


def _calls_disclosure(label: str, lines: list[str]) -> str:
    """A charting-calls list behind a collapsed-by-default
    disclosure, in the page's existing pattern: a header row
    (label, call count, chevron) over a .fr-collapsible wrap
    that starts collapsed. The list stays in the DOM either
    way; frToggleCalls flips it."""
    return (
        '<button type="button" class="fr-calls-toggle" '
        'aria-expanded="false" onclick="frToggleCalls(this)">'
        f"<span>{html.escape(label)}</span>"
        f'<span class="fr-calls-count">{len(lines)}</span>'
        '<span class="fr-chev">&#9660;</span></button>'
        '<div class="fr-collapsible collapsed">'
        + _calls_list(lines) + "</div>")


def _rubric_sheet_html() -> str:
    positions = ("QB", "RB", "WR", "TE")
    parts = [
        # Shared method lines stay visible; the global charting
        # calls and the ACTIVE position's charting calls each sit
        # behind a collapsed-by-default disclosure in the method
        # block (one section per position, toggled with the tabs —
        # each position's calls live in exactly this one place,
        # never also in the tab panel).
        '<div class="fr-rubric-method"><h3>Method</h3>',
        _calls_list(METHOD_LINES),
        _calls_disclosure("Charting calls", CHARTING_CALLS["global"]),
    ]
    for i, pos in enumerate(positions):
        hidden = "" if i == 0 else " hidden"
        parts.append(
            f'<div class="fr-rubric-mcalls" data-mcalls="{pos}"{hidden}>')
        parts.append(_calls_disclosure(f"{pos} charting calls",
                                       CHARTING_CALLS[pos]))
        parts.append("</div>")
    parts.append("</div>")
    tabs = "".join(
        f'<button type="button" class="fr-rtab'
        f'{" active" if i == 0 else ""}" data-rtab="{pos}" role="tab" '
        f'aria-selected="{"true" if i == 0 else "false"}" '
        f'onclick="frRubricTab(\'{pos}\')">{pos}</button>'
        for i, pos in enumerate(positions))
    parts.append(f'<div class="fr-rubric-tabs" role="tablist">{tabs}</div>')
    for i, pos in enumerate(positions):
        hidden = "" if i == 0 else " hidden"
        parts.append(
            f'<div class="fr-rubric-panel" data-rpanel="{pos}"{hidden}>')
        for trait, entry in RUBRIC[pos].items():
            marks = "".join(
                f'<div class="fr-rubric-mark"><b>{html.escape(m)}</b>'
                f"<span>{html.escape(entry['marks'][m])}</span></div>"
                for m in ("+2", "+1", "0", "-1", "-2"))
            parts.append(
                '<div class="fr-rubric-trait">'
                f"<h4>{html.escape(trait)}</h4>"
                f"<p>{html.escape(entry['description'])}</p>"
                '<div class="fr-rubric-marks">' + marks + "</div>"
                f"<p class='fr-anchors'><b>Anchors:</b> "
                f"{html.escape(entry['anchors'])}</p></div>")
        parts.append("</div>")
    return "".join(parts)


_SCOUTS_JS = """
let frScouts=[], frPwRevealed=false, frPwCache=null;
async function frLoadScouts(){
  const box=$('#frScoutRows'); if(!box) return;
  const data=await api('/api/film-room/scouts');
  frScouts=data.scouts||[]; renderScouts();
}
function frScoutStatus(sc){ return sc.disabled ? 'Disabled' : (sc.has_password ? 'Set' : 'Not set'); }
function renderScouts(){
  const box=$('#frScoutRows'); if(!box) return;
  box.innerHTML='';
  frScouts.forEach(sc=>{
    const wrap=document.createElement('div'); wrap.className='fr-scout';
    wrap.innerHTML='<div class="fr-pw-row">'
      +'<span class="fr-pw-label">'+esc(sc.label)+'</span>'
      +'<span class="fr-muted">'+frScoutStatus(sc)+'</span>'
      +'<span class="fr-pw-val" id="frScoutVal-'+sc.key+'"></span>'
      +'<span class="fr-scout-actions">'
      +'<button type="button" class="fr-btn-ghost" onclick="frScoutRenameToggle(\\''+sc.key+'\\')">Rename</button>'
      +(sc.has_password?'<button type="button" class="fr-btn-ghost" onclick="frScoutRemove(\\''+sc.key+'\\')">Remove</button>':'')
      +'</span></div>'
      +'<div class="fr-pw-set" id="frScoutEdit-'+sc.key+'" style="display:none">'
      +'<input id="frScoutLabel-'+sc.key+'" class="fr-input" type="text" value="'+esc(sc.label)+'" autocomplete="off">'
      +'<button type="button" class="fr-btn secondary" onclick="frScoutRename(\\''+sc.key+'\\')">Save label</button>'
      +'</div>'
      +'<div class="fr-pw-set">'
      +'<input id="frScoutPw-'+sc.key+'" class="fr-input" type="password" placeholder="Password" autocomplete="new-password">'
      +'<button type="button" class="fr-btn" onclick="frScoutSetPw(\\''+sc.key+'\\')">Set password</button>'
      +'<span id="frScoutMsg-'+sc.key+'" class="fr-muted"></span>'
      +'</div>';
    box.appendChild(wrap);
  });
  renderPwVals();
}
function renderPwVals(){
  const btn=$('#frPwRevealBtn');
  if(btn) btn.textContent = frPwRevealed ? 'Hide' : 'Reveal';
  const a=$('#frAdminPwVal');
  if(a) a.textContent = (frPwRevealed && frPwCache) ? (frPwCache.admin.password || 'Not set') : '';
  frScouts.forEach(sc=>{
    const s=document.getElementById('frScoutVal-'+sc.key);
    if(!s) return;
    if(!frPwRevealed || !frPwCache){ s.textContent=''; return; }
    const rec=(frPwCache.scouts||{})[sc.key]||{};
    s.textContent = !rec.set ? '' : (rec.password || 'Unavailable');
  });
}
async function frRevealPw(){
  if(frPwRevealed){ frPwRevealed=false; renderPwVals(); return; }
  if(!frPwCache){
    frPwCache=await api('/api/film-room/passwords/reveal');
  }
  frPwRevealed=true; renderPwVals();
}
function frScoutsChanged(){
  frPwCache=null; frPwRevealed=false; renderPwVals();
  frLoadScouts().catch(()=>{});
}
function frScoutMsg(key,msg){ const m=document.getElementById('frScoutMsg-'+key); if(m) m.textContent=msg||''; }
async function frScoutSetPw(key){
  const p=document.getElementById('frScoutPw-'+key);
  if(!p || !p.value) return;
  try{
    await api('/api/film-room/scouts/'+key+'/password',{method:'POST',body:JSON.stringify({password:p.value})});
  }catch(e){ frScoutMsg(key, e.message||'Not set'); return; }
  frScoutsChanged();
}
function frScoutRenameToggle(key){
  const row=document.getElementById('frScoutEdit-'+key);
  if(row) row.style.display = row.style.display==='none' ? '' : 'none';
}
async function frScoutRename(key){
  const p=document.getElementById('frScoutLabel-'+key);
  if(!p || !p.value.trim()) return;
  try{
    await api('/api/film-room/scouts/'+key+'/label',{method:'POST',body:JSON.stringify({label:p.value})});
  }catch(e){ frScoutMsg(key, e.message||'Not renamed'); return; }
  frScoutsChanged();
}
async function frScoutRemove(key){
  try{
    await api('/api/film-room/scouts/'+key,{method:'DELETE'});
  }catch(e){ frScoutMsg(key, e.message||'Not removed'); return; }
  frScoutsChanged();
}
async function frAddScout(){
  const l=$('#frNewScoutLabel'), p=$('#frNewScoutPw'), msg=$('#frScoutAddMsg');
  if(!l.value.trim() || !p.value){ if(msg) msg.textContent='Label and password required'; return; }
  try{
    await api('/api/film-room/scouts',{method:'POST',body:JSON.stringify({label:l.value,password:p.value})});
  }catch(e){ if(msg) msg.textContent=e.message||'Not added'; return; }
  l.value=''; p.value=''; if(msg) msg.textContent='';
  frScoutsChanged();
}
document.addEventListener('DOMContentLoaded',()=>{ frLoadScouts().catch(()=>{}); });
"""


def build_film_room_body(is_owner: bool = False) -> str:
    pos_buttons = "".join(
        f'<button type="button" class="fr-pos-btn" data-pos="{p}" '
        f'onclick="frSwitchPosition(\'{p}\')">{p}</button>'
        for p in ("QB", "RB", "WR", "TE"))
    source_options = "".join(
        f'<option value="{html.escape(s)}">{html.escape(s)}</option>'
        for s in FILM_SOURCES)
    def _sort_th(key: str, label: str) -> str:
        return (f'<th><button type="button" class="fr-sort-th" '
                f'data-sort="{key}" onclick="frSortClick(\'{key}\')">'
                f'{label} <span class="fr-caret"></span></button></th>')

    sort_headers = (
        _sort_th("name", "Player") + _sort_th("position", "Position")
        + "<th>School</th>" + _sort_th("class", "Class")
        + "<th>Games</th>" + _sort_th("plays", "Plays")
        + _sort_th("grade", "Film grade"))
    # Scout management renders ONLY for the owner session; a
    # scout's page carries none of it (the API denies them
    # regardless). The admin password is env-managed: the card shows
    # it as server-set, view only. Scout rows are rendered by the
    # manager script from the owner-only scouts endpoint. Password
    # values are never in this HTML; the Reveal button fetches them
    # from the owner-only reveal endpoint at tap time.
    passwords_card = ""
    passwords_script = ""
    if is_owner:
        passwords_card = (
            '<section class="fr-card">'
            '<div class="fr-card-head"><h2>Scouts</h2>'
            '<button type="button" class="fr-btn-ghost" '
            'id="frPwRevealBtn" onclick="frRevealPw()">Reveal</button>'
            '</div>'
            '<div class="fr-card-pad">'
            '<div class="fr-pw-row">'
            '<span class="fr-pw-label">Admin password</span>'
            '<span class="fr-muted">Server-set</span>'
            '<span class="fr-pw-val" id="frAdminPwVal"></span>'
            '</div>'
            '<div id="frScoutRows"></div>'
            '<div class="fr-pw-set">'
            '<input id="frNewScoutLabel" class="fr-input" type="text" '
            'placeholder="Label" autocomplete="off">'
            '<input id="frNewScoutPw" class="fr-input" type="password" '
            'placeholder="Password" autocomplete="new-password">'
            '<button type="button" class="fr-btn" '
            'onclick="frAddScout()">Add scout</button>'
            '<span id="frScoutAddMsg" class="fr-muted"></span>'
            '</div>'
            '</div></section>')
        passwords_script = f"<script>{_SCOUTS_JS}</script>"
    return (
        f"<style>{_CSS}</style>"
        '<div class="fr-wrap">'
        # ── Hub view ──
        '<div id="frHubView">'
        '<div class="fr-head"><h1>Prospect Scouting</h1></div>'
        '<section class="fr-card" id="frPilotCard">'
        '<div class="fr-card-head"><span class="fr-head-left"><h2>Blind Pilot</h2>'
        '<span class="fr-card-count" id="frPilotCount"></span></span>'
        '<span class="fr-head-actions">'
        '<span class="fr-complete-tag" id="frPilotState"></span>'
        '<span class="fr-head-actions" id="frPilotControls"></span>'
        '<button type="button" class="fr-collapse-btn" id="frPilotToggle" '
        'aria-expanded="false" aria-label="Expand" '
        'onclick="frToggleCollapse(\'pilot\')">'
        '<span class="fr-chev">&#9660;</span></button>'
        '</span></div>'
        '<div class="fr-play-wrap fr-collapsible collapsed" id="frPilotWrap">'
        '<table class="fr-table fr-hub-table"><thead><tr>'
        '<th>Player</th><th>Position</th><th>School</th><th>Class</th>'
        '<th>Games</th><th>Plays</th><th>Film grade</th><th>Status</th>'
        '<th id="frPilotOtherHead"></th>'
        '</tr></thead><tbody id="frPilotBody"></tbody></table></div>'
        '</section>'
        '<section class="fr-card">'
        '<div class="fr-card-head"><span class="fr-head-left"><h2>Scouted players</h2>'
        '<span class="fr-card-count" id="frIndexCount"></span></span>'
        '<span class="fr-head-actions">'
        '<a class="fr-btn-ghost" href="/api/film-room/export.csv">'
        'Export CSV</a>'
        '<button type="button" class="fr-btn-ghost" '
        'onclick="frShowRubric()">Rubric</button>'
        '<button type="button" class="fr-collapse-btn" id="frScoutedToggle" '
        'aria-expanded="true" aria-label="Collapse" '
        'onclick="frToggleCollapse(\'scouted\')">'
        '<span class="fr-chev">&#9660;</span></button>'
        '</span></div>'
        '<div class="fr-play-wrap fr-collapsible" id="frIndexWrap">'
        '<table class="fr-table fr-hub-table"><thead><tr>'
        + sort_headers +
        '<th id="frOtherHead"></th>'
        '</tr></thead><tbody id="frIndexBody"></tbody></table></div>'
        '</section>'
        + passwords_card +
        '<section class="fr-card" id="frAddPlayerCard">'
        '<div class="fr-card-head"><h2>Add a player</h2></div>'
        '<div class="fr-card-pad">'
        '<input id="frSearch" class="fr-input" style="width:100%" '
        'placeholder="Search prospects by name" oninput="frSearchInput(this)">'
        '<div id="frSearchResults" class="fr-search-results"></div>'
        '</div></section>'
        '</div>'
        # ── Charting view ──
        '<div id="frChartView" style="display:none">'
        '<div class="fr-crumb-row">'
        '<button type="button" class="fr-back" '
        'onclick="showView(\'hub\')">&larr; Prospect Scouting</button>'
        '<button type="button" class="fr-btn-ghost" '
        'onclick="frShowRubric()">Rubric</button>'
        '</div>'
        '<section class="fr-card fr-player-card">'
        '<div class="fr-player-line">'
        '<h2 id="frPlayerTitle" class="fr-player-name"></h2>'
        '<span id="frPlayerMeta" class="fr-player-meta"></span>'
        f'<div class="fr-pos-switch">{pos_buttons}</div>'
        '<div id="frSaved" class="fr-saved" aria-live="polite"></div>'
        '</div>'
        '</section>'
        '<div class="fr-chart-grid">'
        '<section class="fr-games-sec">'
        '<div class="fr-card-head"><h2>Games</h2></div>'
        '<button type="button" class="fr-btn" '
        'id="frShowAddGame" onclick="frToggleAddGame(true)">Add game</button>'
        '<div class="fr-add-game-section" id="frAddGameSection" hidden>'
        '<div class="fr-add-game">'
        '<div class="fr-field"><label for="frOpp">Opponent</label>'
        '<select id="frOpp" class="fr-input" onchange="frOppChange()"></select></div>'
        '<div class="fr-field"><label for="frDate">Date</label>'
        '<input id="frDate" class="fr-input" type="date"></div>'
        '<div class="fr-field fr-field-source"><label for="frSource">Film source</label>'
        f'<select id="frSource" class="fr-input">{source_options}</select></div>'
        '<div class="fr-add-actions">'
        '<button type="button" class="fr-btn secondary" '
        'onclick="frToggleAddGame(false)">Cancel</button>'
        '<button type="button" class="fr-btn" id="frAddGameBtn" '
        'onclick="frAddGame()" disabled>Add game</button>'
        '</div>'
        '</div>'
        '</div>'
        '<div id="frGamesList" class="fr-games-list"></div>'
        '<div class="fr-complete-bar" id="frCompleteBar" style="display:none">'
        '<span class="fr-complete-tag" id="frCompleteTag"></span>'
        '<button type="button" class="fr-btn" id="frCompleteBtn" '
        'onclick="frToggleComplete()">Mark game complete</button>'
        '</div>'
        '</section>'
        '<aside class="fr-card fr-grades-panel">'
        '<div class="fr-card-head"><h2>Grades</h2></div>'
        '<div class="fr-card-pad">'
        '<div id="frFilmGrade"></div>'
        '<div id="frTraitRows"></div>'
        '</div>'
        '</aside>'
        '</div>'
        '<section class="fr-card" id="frCompare" style="display:none"></section>'
        '</div>'
        # ── Rubric view ──
        '<div id="frRubricView" style="display:none">'
        '<div class="fr-crumb-row">'
        '<button type="button" class="fr-back" '
        'onclick="frBackFromRubric()">&larr; Back</button>'
        '</div>'
        '<section class="fr-card">'
        '<div class="fr-card-head"><h2>Rubric</h2></div>'
        '<div class="fr-card-pad">'
        + _rubric_sheet_html() +
        '</div></section></div>'
        '</div>'
        '<div class="fr-pop" id="frPop" hidden></div>'
        '<div class="fr-marktip" id="frMarkTip" hidden></div>'
        f"<script>const _t={json.dumps(TRAITS)};"
        f"const _r={json.dumps(RUBRIC)};"
        f"const _st={json.dumps(PLAY_TYPES)};"
        f"const _sc={json.dumps(PLAY_CONTEXTS)};"
        f"const _res={json.dumps(RESULTS_BY_POSITION)};"
        f"const _src={json.dumps(FILM_SOURCES)};"
        f"const _d={json.dumps(DISTANCES)};</script>"
        f"<script>{_JS.replace('__TRAITS__', ' _t ').replace('__RUBRIC__', ' _r ').replace('__PLAY_TYPES__', ' _st ').replace('__PLAY_CONTEXTS__', ' _sc ').replace('__RESULTS__', ' _res ').replace('__SOURCES__', ' _src ').replace('__DISTANCES__', ' _d ')}</script>"
        + passwords_script
    )
