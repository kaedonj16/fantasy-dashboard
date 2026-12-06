"""Film Room page body: Prospect Scouting (admin portal).

Three views in one page, matching the approved mock: the scouted-
players hub (sortable), the per-player charting view (games strip,
selectable fields, trait rubric popovers, live grades, Compare), and
the full Rubric sheet. Bare titles and functional labels only — the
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
    RESULTS_BY_POSITION,
    SITUATIONS,
    TRAITS,
)
from dashboard_services.film_rubric import RUBRIC

_CSS = """
.fr-wrap{width:100%;min-width:0;max-width:1180px;margin:0 auto;padding:16px 16px 48px;box-sizing:border-box}
.fr-head h1{margin:0 0 12px;font-size:24px;color:#122d4b}
.fr-card{background:var(--card,#fff);border:1px solid var(--border,#e2e8f0);border-radius:var(--radius,12px);padding:16px;margin-bottom:16px}
.fr-card h2{margin:0 0 10px;font-size:16px;color:#122d4b}
.fr-row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.fr-input{font:inherit;font-size:14px;padding:8px 10px;border:1px solid var(--border,#cbd5e1);border-radius:var(--radius-sm,8px);background:var(--card,#fff);color:inherit;min-width:0}
.fr-btn{font:inherit;font-size:13px;font-weight:700;color:#fff;background:#122d4b;border:0;border-radius:var(--radius-sm,8px);padding:9px 14px;cursor:pointer}
.fr-btn.secondary{background:transparent;color:#122d4b;border:1px solid var(--border,#cbd5e1)}
.fr-btn.small{padding:5px 9px;font-size:12px}
.fr-btn:disabled{opacity:.45;cursor:default}
.fr-search-results{margin-top:8px;display:grid;gap:6px}
.fr-search-item{text-align:left;font:inherit;font-size:14px;padding:9px 11px;border:1px solid var(--border,#e2e8f0);border-radius:var(--radius-sm,8px);background:transparent;cursor:pointer;color:inherit}
.fr-search-item:hover{border-color:#38bdf8}
.fr-table{width:100%;border-collapse:collapse;font-size:13px}
.fr-table th,.fr-table td{border-bottom:1px solid var(--border,#e2e8f0);padding:7px 6px;text-align:left;vertical-align:top}
.fr-sort-th{font:inherit;font-size:13px;font-weight:700;color:inherit;background:none;border:0;padding:0;cursor:pointer;white-space:nowrap}
.fr-sort-th .fr-caret{color:#0284c7;font-size:11px}
.fr-pos-switch{display:flex;gap:6px;flex-wrap:wrap;margin:10px 0}
.fr-pos-btn{font:inherit;font-size:13px;font-weight:700;padding:7px 12px;border-radius:var(--radius-sm,8px);border:1px solid var(--border,#cbd5e1);background:transparent;cursor:pointer;color:inherit}
.fr-pos-btn.active{background:#122d4b;color:#fff;border-color:#122d4b}
.fr-grade{font-size:28px;font-weight:800;color:#122d4b}
.fr-band{font-size:13px;font-weight:700;color:#0284c7}
.fr-saved{font-size:12px;color:var(--text-muted,#64748b);min-height:16px}
.fr-games{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 12px}
.fr-game-chip{font:inherit;font-size:13px;padding:8px 11px;border:1px solid var(--border,#cbd5e1);border-radius:var(--radius-sm,8px);background:transparent;cursor:pointer;color:inherit;text-align:left}
.fr-game-chip.active{background:#122d4b;color:#fff;border-color:#122d4b}
.fr-game-chip .fr-chip-meta{display:block;font-size:11px;opacity:.75}
.fr-complete-tag{font-size:11px;font-weight:800;color:#0284c7}
.fr-game-chip.active .fr-complete-tag{color:#7dd3fc}
.fr-play-wrap{overflow-x:auto}
.fr-play-table{min-width:1080px}
.fr-play-table input,.fr-play-table select{width:100%;box-sizing:border-box;font:inherit;font-size:13px;padding:6px;border:1px solid transparent;border-radius:var(--radius-sm,8px);background:transparent;color:inherit}
.fr-play-table input:focus,.fr-play-table select:focus{border-color:#38bdf8;background:var(--card,#fff);outline:none}
.fr-play-table select{cursor:pointer}
.fr-play-table tr.fr-locked{opacity:.55}
.fr-marks{display:flex;gap:3px}
.fr-mark{font:inherit;font-size:12px;font-weight:700;width:28px;height:28px;border-radius:var(--radius-sm,8px);border:1px solid var(--border,#cbd5e1);background:transparent;cursor:pointer;color:inherit;padding:0}
.fr-mark.active{background:#122d4b;color:#fff;border-color:#122d4b}
.fr-mark:disabled{cursor:default}
.fr-marks:focus{outline:2px solid #38bdf8;outline-offset:2px}
.fr-del{font:inherit;font-size:12px;border:0;background:transparent;color:#b91c1c;cursor:pointer}
.fr-muted{color:var(--text-muted,#64748b);font-size:13px}
.fr-note{color:var(--text-muted,#64748b);font-size:12px;margin-top:8px}
.fr-complete-bar{position:sticky;bottom:12px;display:flex;justify-content:flex-end;align-items:center;gap:10px;margin-top:4px}
.fr-back{font:inherit;font-size:13px;font-weight:700;color:#122d4b;background:none;border:0;padding:0;cursor:pointer;margin-bottom:10px}
.fr-rubric-sec{margin-bottom:22px}
.fr-rubric-sec h3{font-size:15px;color:#122d4b;margin:0 0 6px}
.fr-rubric-sec h4{font-size:14px;color:#122d4b;margin:14px 0 4px}
.fr-rubric-sec p{font-size:13px;line-height:1.55;margin:4px 0}
.fr-rubric-sec .fr-anchors{color:var(--text-muted,#64748b);font-size:12.5px}
.fr-th-btn{font:inherit;font-size:13px;font-weight:700;color:inherit;background:none;border:0;padding:0;cursor:pointer;text-decoration:underline dotted var(--text-muted,#94a3b8) 1px;text-underline-offset:3px;white-space:normal;text-align:left}
.fr-th-btn:hover{color:#0284c7}
.fr-th-info{display:inline-flex;align-items:center;justify-content:center;width:15px;height:15px;margin-left:4px;border:1px solid var(--border,#cbd5e1);border-radius:var(--radius-sm,8px);font-size:10px;font-weight:800;color:var(--text-muted,#64748b);vertical-align:1px}
.fr-pop{position:absolute;z-index:1200;width:330px;max-width:calc(100vw - 16px);background:var(--card,#fff);border:1px solid var(--border,#e2e8f0);border-radius:var(--radius,12px);box-shadow:0 10px 28px rgba(18,45,75,.16);padding:12px 14px 10px;box-sizing:border-box}
.fr-pop[hidden]{display:none}
.fr-pop .pop-h{font-size:14px;font-weight:800;color:#122d4b;margin-bottom:2px}
.fr-pop .pop-desc{font-size:12.5px;line-height:1.5;color:inherit;margin:4px 0 8px}
.fr-pop .pop-marks{display:flex;flex-direction:column;gap:5px;border-top:1px solid var(--border,#e2e8f0);padding-top:8px}
.fr-pop .pop-mark{display:flex;gap:8px;font-size:12px;line-height:1.45}
.fr-pop .pop-mark b{flex:0 0 24px;text-align:center;color:#fff;background:#122d4b;border-radius:var(--radius-sm,8px);height:18px;line-height:18px;font-size:11px}
.fr-pop .pop-anchors{margin-top:9px;padding-top:8px;border-top:1px solid var(--border,#e2e8f0);font-size:12px;line-height:1.5;color:var(--text-muted,#64748b)}
.fr-pop .pop-anchors b{color:#122d4b}
@media (max-width:640px){.fr-wrap{padding:12px 10px 40px}.fr-play-table{min-width:1020px}.fr-mark{width:30px;height:32px}}
"""

_JS = """
const FR_TRAITS = __TRAITS__;
const FR_RUBRIC = __RUBRIC__;
const FR_SITUATIONS = __SITUATIONS__;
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
let frCharting = null, frSaveTimer = null, frGameId = null, frSchedule = null;
let frHubRows = [], frSort = {key:null, dir:0};
const $ = s => document.querySelector(s);
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function saved(msg){ const el=$('#frSaved'); if(el) el.textContent = msg || ''; }
async function api(path, opts){
  const r = await fetch(path, Object.assign({headers:{'Content-Type':'application/json'}}, opts||{}));
  if(!r.ok){ throw new Error('Request failed: '+r.status); }
  return r.status===204 ? null : r.json();
}
function showView(name){
  $('#frHubView').style.display = name==='hub' ? 'block' : 'none';
  $('#frChartView').style.display = name==='chart' ? 'block' : 'none';
  $('#frRubricView').style.display = name==='rubric' ? 'block' : 'none';
  window.scrollTo(0,0);
}
let frSearchTimer=null;
function frSearchInput(el){
  clearTimeout(frSearchTimer);
  frSearchTimer=setTimeout(async()=>{
    const q=el.value.trim(); const box=$('#frSearchResults'); box.innerHTML='';
    if(q.length<2) return;
    const data=await api('/api/film-room/search?q='+encodeURIComponent(q));
    (data.results||[]).forEach(p=>{
      const b=document.createElement('button'); b.className='fr-search-item'; b.type='button';
      b.textContent=p.name+' · '+p.position+' · '+(p.school||'')+' · '+(p.draft_class_year||'');
      b.onclick=()=>frSelectPlayer(p); box.appendChild(b);
    });
  },220);
}
async function frSelectPlayer(p){
  const data=await api('/api/film-room/chartings',{method:'POST',body:JSON.stringify({player_ref:p.player_ref})});
  frCharting=data.charting; frGameId = frCharting.games.length ? frCharting.games[0].id : null;
  frSchedule=null; renderCharting(); loadSchedule(); showView('chart'); loadIndex(); loadPilot().catch(()=>{});
}
async function frSwitchPosition(pos){
  if(!frCharting) return;
  const data=await api('/api/film-room/chartings',{method:'POST',body:JSON.stringify({player_ref:frCharting.player_ref,charted_position:pos})});
  frCharting=data.charting; frGameId = frCharting.games.length ? frCharting.games[0].id : null;
  renderCharting(); loadIndex();
}
async function frOpenCharting(cid){
  const d=await api('/api/film-room/chartings/'+cid);
  frCharting=d.charting; frGameId = frCharting.games.length ? frCharting.games[0].id : null;
  frSchedule=null; renderCharting(); loadSchedule(); showView('chart');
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
function renderHub(){
  const tbody=$('#frIndexBody'); tbody.innerHTML='';
  const otherName = frHubRows.length && frHubRows[0].other_grader ? frHubRows[0].other_grader : null;
  const oh=$('#frOtherHead'); if(oh) oh.textContent = otherName || '';
  document.querySelectorAll('.fr-sort-th').forEach(th=>{
    const caret = th.querySelector('.fr-caret');
    if(caret) caret.textContent = (frSort.key===th.dataset.sort && frSort.dir) ? (frSort.dir===-1?'▾':'▴') : '';
  });
  frSortedRows().forEach(p=>{
    const tr=document.createElement('tr');
    tr.innerHTML='<td>'+esc(p.name)+'</td><td>'+esc(p.charted_position)+'</td><td>'+esc(p.school||'')+'</td><td>'+esc(p.draft_class_year||'')+'</td><td>'+p.games_charted+'</td><td>'+p.plays_charted+'</td><td>'+(p.film_grade==null?'Not enough evidence':p.film_grade.toFixed(2)+' ('+p.qualifying_count+' of '+p.trait_count+' traits)')+'</td><td>'+esc(p.other_status||'')+'</td>';
    tr.style.cursor='pointer'; tr.onclick=()=>frOpenCharting(p.charting_id);
    tbody.appendChild(tr);
  });
}
async function loadIndex(){
  const data=await api('/api/film-room/players');
  frHubRows=data.players||[]; renderHub();
}
let frPilot = null, frPilotExpanded = false;
async function loadPilot(){
  const data=await api('/api/film-room/pilot');
  frPilot=data.pilot||null; renderPilot();
}
function renderPilot(){
  if(!frPilot) return;
  const card=$('#frPilotCard'); if(!card) return;
  $('#frPilotState').textContent = frPilot.is_complete ? 'Complete' : '';
  const players=frPilot.players||[];
  const oh=$('#frPilotOtherHead');
  if(oh) oh.textContent = players.length && players[0].other_grader ? players[0].other_grader : '';
  const ctl=$('#frPilotControls'); ctl.innerHTML='';
  if(frPilot.is_complete){
    const v=document.createElement('button'); v.type='button'; v.className='fr-btn secondary small';
    v.textContent = frPilotExpanded ? 'Hide' : 'View';
    v.onclick=()=>{ frPilotExpanded=!frPilotExpanded; renderPilot(); };
    ctl.appendChild(v);
  }
  if(frPilot.can_manage){
    const b=document.createElement('button'); b.type='button'; b.className='fr-btn small';
    b.textContent = frPilot.is_complete ? 'Reopen pilot' : 'Mark pilot complete';
    b.onclick=frTogglePilot; ctl.appendChild(b);
  }
  $('#frPilotWrap').style.display = (frPilot.is_complete && !frPilotExpanded) ? 'none' : 'block';
  const addCard=$('#frAddPlayerCard');
  if(addCard) addCard.style.display = frPilot.is_complete ? 'block' : 'none';
  const tbody=$('#frPilotBody'); tbody.innerHTML='';
  players.forEach(p=>{
    const tr=document.createElement('tr');
    tr.innerHTML='<td>'+esc(p.name)+'</td><td>'+esc(p.position)+'</td><td>'+esc(p.school||'')+'</td><td>'+esc(p.draft_class_year||'')+'</td><td>'+p.games_charted+'</td><td>'+p.plays_charted+'</td><td>'+(p.film_grade==null?'Not enough evidence':p.film_grade.toFixed(2))+'</td><td>'+esc(p.my_status||'')+'</td><td>'+esc(p.other_status||'')+'</td>';
    if(p.resolved && p.player_ref){
      tr.style.cursor='pointer';
      tr.onclick=()=>frSelectPlayer({player_ref:p.player_ref});
    }
    tbody.appendChild(tr);
  });
}
async function frTogglePilot(){
  const action = frPilot && frPilot.is_complete ? 'reopen' : 'complete';
  await api('/api/film-room/pilot/'+action,{method:'POST',body:'{}'});
  frPilotExpanded=false;
  await loadPilot().catch(()=>{});
  loadIndex();
}
function renderGrades(){
  if(!frCharting) return; const g=frCharting.grades;
  let status='';
  if(g.film_grade==null){
    status = g.closest_remaining ? 'Not enough evidence yet — '+g.closest_remaining+' more plays on the closest trait' : 'Not enough evidence';
  }
  $('#frFilmGrade').innerHTML = g.film_grade==null ? '<span class="fr-grade">—</span><div class="fr-muted">'+esc(status)+'</div>' : '<span class="fr-grade">'+g.film_grade.toFixed(2)+'</span> <span class="fr-band">'+esc(g.film_band||'')+'</span><div class="fr-muted">'+g.qualifying_count+' of '+g.trait_count+' traits qualifying</div>';
  const tb=$('#frTraitBody'); tb.innerHTML='';
  g.traits.forEach(t=>{ const tr=document.createElement('tr'); tr.innerHTML='<td>'+esc(t.trait)+'</td><td>'+t.plays_charted+'</td><td>'+(t.grade==null?'Not enough evidence':t.grade.toFixed(2))+'</td><td>'+esc(t.band||'')+'</td>'; tb.appendChild(tr); });
  renderCompare();
}
function renderCompare(){
  const box=$('#frCompare'); if(!box) return;
  const c=frCharting;
  if(!c.other_grader){ box.style.display='none'; return; }
  box.style.display='block';
  if(!c.compare){
    box.innerHTML='<h2>Compare</h2><p class="fr-muted">'+esc(c.other_grader)+': '+esc(c.other_status||'')+'</p>';
    return;
  }
  const cmp=c.compare;
  let rows=cmp.traits.map(t=>'<tr><td>'+esc(t.trait)+'</td><td>'+(t.mine==null?'—':t.mine.toFixed(2))+'</td><td>'+(t.theirs==null?'—':t.theirs.toFixed(2))+'</td><td>'+(t.delta==null?'—':(t.delta>0?'+':'')+t.delta.toFixed(2))+'</td></tr>').join('');
  rows+='<tr><td><b>Film grade</b></td><td><b>'+(cmp.my_film_grade==null?'—':cmp.my_film_grade.toFixed(2))+'</b></td><td><b>'+(cmp.their_film_grade==null?'—':cmp.their_film_grade.toFixed(2))+'</b></td><td><b>'+(cmp.film_delta==null?'—':(cmp.film_delta>0?'+':'')+cmp.film_delta.toFixed(2))+'</b></td></tr>';
  box.innerHTML='<h2>Compare</h2><div class="fr-play-wrap"><table class="fr-table"><thead><tr><th>Trait</th><th>Mine</th><th>'+esc(cmp.other_grader)+'</th><th>Δ</th></tr></thead><tbody>'+rows+'</tbody></table></div>';
}
function currentGame(){ if(!frCharting) return null; return frCharting.games.find(g=>g.id===frGameId) || frCharting.games[0] || null; }
function renderCharting(){
  const c=frCharting; if(!c){ return; }
  $('#frPlayerTitle').textContent=c.player_name+' — charting as '+c.charted_position;
  $('#frPlayerMeta').textContent=(c.record_position||'')+' · '+(c.school||'')+' · '+(c.draft_class_year||'')+' · '+c.games_charted+' games · '+c.plays_charted+' plays';
  document.querySelectorAll('.fr-pos-btn').forEach(b=>b.classList.toggle('active', b.dataset.pos===c.charted_position));
  renderGrades();
  const strip=$('#frGamesStrip'); strip.innerHTML='';
  c.games.forEach(g=>{
    const b=document.createElement('button'); b.type='button';
    b.className='fr-game-chip'+(currentGame() && g.id===currentGame().id?' active':'');
    b.innerHTML=esc(g.opponent||'Game')+'<span class="fr-chip-meta">'+esc(g.game_date||'')+(g.film_source?' · '+esc(g.film_source):'')+' · '+g.plays.length+' plays</span>'+(g.is_complete?' <span class="fr-complete-tag">Complete</span>':'');
    b.onclick=()=>{ frGameId=g.id; renderCharting(); };
    strip.appendChild(b);
  });
  renderGameGrid();
}
function selHtml(field, options, cur, locked, extra){
  let h='<select data-field="'+field+'"'+(locked?' disabled':'')+(extra||'')+'>';
  options.forEach(o=>{ h+='<option value="'+esc(o.v)+'"'+(String(cur==null?'':cur)===String(o.v)?' selected':'')+'>'+esc(o.t)+'</option>'; });
  return h+'</select>';
}
function renderGameGrid(){
  const wrap=$('#frGameGrid'); const g=currentGame();
  const bar=$('#frCompleteBar');
  if(!g){ wrap.innerHTML=''; bar.style.display='none'; return; }
  bar.style.display='flex';
  $('#frCompleteTag').textContent = g.is_complete ? 'Complete' : '';
  $('#frCompleteBtn').textContent = g.is_complete ? 'Reopen' : 'Mark game complete';
  const locked=g.is_complete;
  const traits=FR_TRAITS[frCharting.charted_position]||[];
  const downOpts=[{v:'',t:''},{v:'1',t:'1st'},{v:'2',t:'2nd'},{v:'3',t:'3rd'},{v:'4',t:'4th'}];
  const distOpts=FR_DISTANCES.map(d=>({v:d,t:d===''?'—':d}));
  const sitOpts=[{v:'',t:''}].concat(FR_SITUATIONS.map(s=>({v:s,t:s})));
  const resOpts=[{v:'',t:''}].concat((FR_RESULTS[frCharting.charted_position]||[]).map(s=>({v:s,t:s})));
  let h='<div class="fr-row" style="margin-bottom:10px"><strong>'+esc(g.opponent||'Game')+'</strong><span class="fr-muted">'+esc(g.game_date||'')+(g.film_source?' · '+esc(g.film_source):'')+'</span>'
    +(g.last_edited?'<span class="fr-muted">Last edited '+esc(String(g.last_edited).slice(0,10))+'</span>':'')
    +'<button type="button" class="fr-btn secondary small" id="frAddRow"'+(locked?' disabled':'')+'>Add row</button>'
    +'<button type="button" class="fr-btn secondary small" id="frDelGame"'+(locked?' disabled':'')+'>Delete game</button></div>'
    +'<div class="fr-play-wrap"><table class="fr-table fr-play-table"><thead><tr><th>#</th><th>Down</th><th>Distance</th><th>Situation</th><th>Result</th><th>'
    + traits.map(t=>'<button type="button" class="fr-th-btn" data-trait="'+esc(t)+'">'+esc(t)+'<span class="fr-th-info">?</span></button>').join('</th><th>')
    +'</th><th>Notes</th><th></th></tr></thead><tbody>';
  g.plays.forEach(p=>{
    h+='<tr data-play-id="'+p.id+'"'+(locked?' class="fr-locked"':'')+'><td>'+p.play_number+'</td>'
      +'<td>'+selHtml('down', downOpts, p.down, locked)+'</td>'
      +'<td>'+selHtml('distance', distOpts, p.distance||'', locked)+'</td>'
      +'<td>'+selHtml('situation', sitOpts, p.situation||'', locked)+'</td>'
      +'<td>'+selHtml('play_result', resOpts, p.play_result||'', locked)+'</td><td>'
      + traits.map(t=>{
          const cur=p.marks ? p.marks[t] : null;
          const btns=[-2,-1,0,1,2].map(v=>'<button type="button" class="fr-mark'+(cur===v?' active':'')+'" data-v="'+v+'"'+(locked?' disabled':'')+'>'+(v>0?'+'+v:v)+'</button>').join('');
          return '<div class="fr-marks" tabindex="0" data-play="'+p.id+'" data-trait="'+esc(t)+'" title="'+esc(t)+'">'+btns+'</div>';
        }).join('</td><td>')
      +'</td><td><input data-field="notes" value="'+esc(p.notes||'')+'"'+(locked?' disabled':'')+'></td>'
      +'<td>'+(locked?'':'<button type="button" class="fr-del">Delete</button>')+'</td></tr>';
  });
  h+='</tbody></table></div><p class="fr-note">Result: recorded for context only, never scored.</p>';
  wrap.innerHTML=h;
  frBindTraitHeaders(wrap);
  const tbody=wrap.querySelector('tbody');
  tbody.querySelectorAll('tr').forEach(tr=>{
    const play=findPlay(parseInt(tr.dataset.playId,10)); if(!play) return;
    tr.querySelectorAll('select,input').forEach(inp=>inp.addEventListener('change',()=>queueSavePlay(play.id,tr)));
    tr.querySelectorAll('input').forEach(inp=>inp.addEventListener('input',()=>queueSavePlay(play.id,tr)));
    tr.querySelectorAll('.fr-marks').forEach(group=>{
      group.querySelectorAll('.fr-mark').forEach(b=>b.addEventListener('click',()=>{ setMark(play,group,b); queueSavePlay(play.id,tr,true); }));
      group.addEventListener('keydown',e=>markKey(e,play,group,tr));
    });
    const del=tr.querySelector('.fr-del');
    if(del) del.onclick=async()=>{ await api('/api/film-room/plays/'+play.id,{method:'DELETE'}); await reloadCharting(); };
  });
  const addBtn=$('#frAddRow');
  if(addBtn) addBtn.onclick=async()=>{
    const d=await api('/api/film-room/games/'+g.id+'/plays',{method:'POST',body:'{}'});
    g.plays.push(d.play); frCharting.plays_charted+=1; renderCharting();
    const rows=wrap.querySelectorAll('tbody tr'); const last=rows[rows.length-1];
    if(last){ const first=last.querySelector('select,input'); if(first) first.focus(); }
    saved('Saved');
  };
  const delBtn=$('#frDelGame');
  if(delBtn) delBtn.onclick=async()=>{ await api('/api/film-room/games/'+g.id,{method:'DELETE'}); frGameId=null; await reloadCharting(); };
}
function setMark(play,group,btn){
  const v=parseInt(btn.dataset.v,10); const trait=group.dataset.trait;
  play.marks=play.marks||{};
  if(play.marks[trait]===v){ delete play.marks[trait]; } else { play.marks[trait]=v; }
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
  if(v==='blank') delete play.marks[trait]; else play.marks[trait]=v;
  group.querySelectorAll('.fr-mark').forEach(b=>b.classList.toggle('active', play.marks[trait]===parseInt(b.dataset.v,10)));
  queueSavePlay(play.id,tr,true);
}
function playPayload(tr,play){
  const p={marks:play.marks||{}};
  tr.querySelectorAll('select,input').forEach(i=>{
    let v=i.value;
    if(i.dataset.field==='down') v = v==='' ? null : parseInt(v,10);
    p[i.dataset.field]=v;
  });
  return p;
}
function queueSavePlay(playId,tr,immediate){
  saved('Saving…');
  clearTimeout(frSaveTimer);
  const run=async()=>{
    const play=findPlay(playId); if(!play) return;
    const d=await api('/api/film-room/plays/'+playId,{method:'PATCH',body:JSON.stringify(playPayload(tr,play))});
    Object.assign(play,d.play||{});
    const detail=await api('/api/film-room/chartings/'+frCharting.charting_id);
    frCharting.grades=detail.charting.grades; frCharting.plays_charted=detail.charting.plays_charted; frCharting.games_charted=detail.charting.games_charted; frCharting.compare=detail.charting.compare; frCharting.other_status=detail.charting.other_status;
    renderGrades(); renderHubMeta(); saved('Saved'); loadIndex();
  };
  if(immediate) run(); else frSaveTimer=setTimeout(run,400);
}
function renderHubMeta(){
  $('#frPlayerMeta').textContent=(frCharting.record_position||'')+' · '+(frCharting.school||'')+' · '+(frCharting.draft_class_year||'')+' · '+frCharting.games_charted+' games · '+frCharting.plays_charted+' plays';
}
function findPlay(id){ if(!frCharting) return null; for(const g of frCharting.games){ for(const p of g.plays){ if(p.id===id) return p; } } return null; }
async function reloadCharting(){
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
function renderAddGame(){
  const sel=$('#frOpp'); const date=$('#frDate');
  sel.innerHTML='';
  if(frSchedule && frSchedule.games && frSchedule.games.length){
    frSchedule.games.forEach(g=>{
      const o=document.createElement('option'); o.value=g.opponent; o.dataset.date=g.game_date||'';
      o.textContent=g.opponent+(g.game_date?' — '+g.game_date:''); sel.appendChild(o);
    });
    date.readOnly=true;
    if(sel.options.length) date.value=sel.options[0].dataset.date||'';
  } else {
    (frSchedule && frSchedule.teams ? frSchedule.teams : []).forEach(t=>{
      const o=document.createElement('option'); o.value=t; o.textContent=t; sel.appendChild(o);
    });
    date.readOnly=false;
  }
}
function frOppChange(){
  const sel=$('#frOpp'); const opt=sel.options[sel.selectedIndex];
  if(opt && opt.dataset.date!==undefined && frSchedule && frSchedule.games && frSchedule.games.length){
    $('#frDate').value=opt.dataset.date||'';
  }
}
async function frAddGame(){
  if(!frCharting) return;
  const body={opponent:$('#frOpp').value, game_date:$('#frDate').value, film_source:$('#frSource').value};
  if(!body.opponent) return;
  const d=await api('/api/film-room/chartings/'+frCharting.charting_id+'/games',{method:'POST',body:JSON.stringify(body)});
  frGameId=d.game.id; await reloadCharting(); saved('Saved');
}
async function frToggleComplete(){
  const g=currentGame(); if(!g) return;
  const action=g.is_complete?'reopen':'complete';
  await api('/api/film-room/games/'+g.id+'/'+action,{method:'POST',body:'{}'});
  await reloadCharting(); saved('Saved');
}
document.addEventListener('DOMContentLoaded',()=>{ loadIndex().catch(()=>{}); loadPilot().catch(()=>{}); });
"""


def _rubric_sheet_html() -> str:
    parts = []
    for pos in ("QB", "RB", "WR", "TE"):
        parts.append(f'<div class="fr-rubric-sec"><h3>{pos}</h3>')
        for trait, entry in RUBRIC[pos].items():
            marks = "".join(
                f"<tr><td><b>{html.escape(m)}</b></td>"
                f"<td>{html.escape(entry['marks'][m])}</td></tr>"
                for m in ("+2", "+1", "0", "-1", "-2"))
            parts.append(
                f"<h4>{html.escape(trait)}</h4>"
                f"<p>{html.escape(entry['description'])}</p>"
                '<table class="fr-table"><tbody>' + marks + "</tbody></table>"
                f"<p class='fr-anchors'><b>Anchors:</b> "
                f"{html.escape(entry['anchors'])}</p>")
        parts.append("</div>")
    return "".join(parts)


_GRADERS_JS = """
let frGraders = [];
async function frLoadGraders(){
  const box=$('#frGraderList'); if(!box) return;
  const data=await api('/api/film-room/graders');
  frGraders=data.graders||[]; renderGraders();
}
function renderGraders(){
  const box=$('#frGraderList'); if(!box) return;
  box.innerHTML='';
  if(!frGraders.length){
    box.innerHTML='<p class="fr-muted">No graders</p>'; return;
  }
  frGraders.forEach(g=>{
    const row=document.createElement('div'); row.className='fr-row';
    row.style.marginBottom='6px';
    const label=document.createElement('span');
    label.textContent=g.username+' · '+(g.source==='portal'?'Portal':'Config')+(g.disabled?' · Disabled':'');
    row.appendChild(label);
    if(!g.disabled){
      const b=document.createElement('button'); b.type='button';
      b.className='fr-btn secondary small'; b.textContent='Remove';
      b.onclick=()=>frRemoveGrader(g.username);
      row.appendChild(b);
    }
    box.appendChild(row);
  });
}
async function frAddGrader(){
  const u=$('#frGraderUser'), p=$('#frGraderPw'), msg=$('#frGraderMsg');
  if(!u.value.trim() || !p.value) return;
  try{
    await api('/api/film-room/graders',{method:'POST',body:JSON.stringify({username:u.value.trim(),password:p.value})});
  }catch(e){ if(msg) msg.textContent='Not added'; return; }
  u.value=''; p.value=''; if(msg) msg.textContent='';
  frLoadGraders();
}
async function frRemoveGrader(username){
  await api('/api/film-room/graders/'+encodeURIComponent(username),{method:'DELETE'});
  frLoadGraders();
}
document.addEventListener('DOMContentLoaded',()=>{ frLoadGraders().catch(()=>{}); });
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
    # Grader management renders ONLY for the owner session; a grader's
    # page carries none of it (the API denies them regardless).
    graders_card = ""
    graders_script = ""
    if is_owner:
        graders_card = (
            '<section class="fr-card"><h2>Graders</h2>'
            '<div id="frGraderList"></div>'
            '<div class="fr-row" style="margin-top:10px">'
            '<input id="frGraderUser" class="fr-input" placeholder="Username" '
            'autocomplete="off">'
            '<input id="frGraderPw" class="fr-input" type="password" '
            'placeholder="Password" autocomplete="new-password">'
            '<button type="button" class="fr-btn" '
            'onclick="frAddGrader()">Add grader</button>'
            '<span id="frGraderMsg" class="fr-muted"></span>'
            '</div></section>')
        graders_script = f"<script>{_GRADERS_JS}</script>"
    return (
        f"<style>{_CSS}</style>"
        '<div class="fr-wrap">'
        # ── Hub view ──
        '<div id="frHubView">'
        '<div class="fr-head"><h1>Prospect Scouting</h1></div>'
        '<section class="fr-card" id="frPilotCard">'
        '<div class="fr-row" style="justify-content:space-between">'
        '<h2 style="margin:0">Blind Pilot</h2>'
        '<span class="fr-complete-tag" id="frPilotState"></span></div>'
        '<div class="fr-row" id="frPilotControls" '
        'style="margin:10px 0"></div>'
        '<div class="fr-play-wrap" id="frPilotWrap">'
        '<table class="fr-table"><thead><tr>'
        '<th>Player</th><th>Position</th><th>School</th><th>Class</th>'
        '<th>Games</th><th>Plays</th><th>Film grade</th><th>Status</th>'
        '<th id="frPilotOtherHead"></th>'
        '</tr></thead><tbody id="frPilotBody"></tbody></table></div>'
        '</section>'
        '<section class="fr-card"><div class="fr-play-wrap">'
        '<table class="fr-table"><thead><tr>'
        + sort_headers +
        '<th id="frOtherHead"></th>'
        '</tr></thead><tbody id="frIndexBody"></tbody></table></div>'
        '<p><a href="/api/film-room/export.csv">Export CSV</a> · '
        '<a href="#" onclick="showView(\'rubric\');return false;">Rubric</a></p>'
        '</section>'
        + graders_card +
        '<section class="fr-card" id="frAddPlayerCard"><h2>Add a player</h2>'
        '<input id="frSearch" class="fr-input" style="width:100%" '
        'placeholder="Search prospects by name" oninput="frSearchInput(this)">'
        '<div id="frSearchResults" class="fr-search-results"></div></section>'
        '</div>'
        # ── Charting view ──
        '<div id="frChartView" style="display:none">'
        '<button type="button" class="fr-back" '
        'onclick="showView(\'hub\')">&larr; Prospect Scouting</button>'
        '<section class="fr-card">'
        '<h2 id="frPlayerTitle"></h2><p id="frPlayerMeta" class="fr-muted"></p>'
        f'<div class="fr-pos-switch">{pos_buttons}</div>'
        '<div id="frSaved" class="fr-saved" aria-live="polite"></div>'
        '<div id="frFilmGrade"></div>'
        '<div class="fr-play-wrap"><table class="fr-table"><thead><tr>'
        '<th>Trait</th><th>Plays</th><th>Grade</th><th>Band</th></tr></thead>'
        '<tbody id="frTraitBody"></tbody></table></div>'
        '</section>'
        '<section class="fr-card" id="frCompare" style="display:none"></section>'
        '<section class="fr-card"><h2>Games</h2>'
        '<div id="frGamesStrip" class="fr-games"></div>'
        '<div class="fr-row">'
        '<select id="frOpp" class="fr-input" onchange="frOppChange()"></select>'
        '<input id="frDate" class="fr-input" type="date">'
        f'<select id="frSource" class="fr-input">{source_options}</select>'
        '<button type="button" class="fr-btn" onclick="frAddGame()">Add game</button>'
        '</div>'
        '<div id="frGameGrid" style="margin-top:14px"></div>'
        '<div class="fr-complete-bar" id="frCompleteBar" style="display:none">'
        '<span class="fr-complete-tag" id="frCompleteTag"></span>'
        '<button type="button" class="fr-btn" id="frCompleteBtn" '
        'onclick="frToggleComplete()">Mark game complete</button>'
        '</div>'
        '</section>'
        '<p><a href="#" onclick="showView(\'rubric\');return false;">Rubric</a></p>'
        '</div>'
        # ── Rubric view ──
        '<div id="frRubricView" style="display:none">'
        '<button type="button" class="fr-back" '
        'onclick="showView(\'hub\')">&larr; Prospect Scouting</button>'
        '<section class="fr-card"><h2>Rubric</h2>'
        + _rubric_sheet_html() +
        '</section></div>'
        '</div>'
        '<div class="fr-pop" id="frPop" hidden></div>'
        f"<script>const _t={json.dumps(TRAITS)};"
        f"const _r={json.dumps(RUBRIC)};"
        f"const _s={json.dumps(SITUATIONS)};"
        f"const _res={json.dumps(RESULTS_BY_POSITION)};"
        f"const _src={json.dumps(FILM_SOURCES)};"
        f"const _d={json.dumps(DISTANCES)};</script>"
        f"<script>{_JS.replace('__TRAITS__', ' _t ').replace('__RUBRIC__', ' _r ').replace('__SITUATIONS__', ' _s ').replace('__RESULTS__', ' _res ').replace('__SOURCES__', ' _src ').replace('__DISTANCES__', ' _d ')}</script>"
        + graders_script
    )
