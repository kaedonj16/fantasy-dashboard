"""The signed-in league picker served on / when no opening league resolves.

Data discipline: everything here comes from account rows (user_leagues)
and the portfolio summary cache. Rendering the picker never calls a
provider and never builds a league context, so an open stays cheap; a
row whose record was never cached simply omits the record segment.
"""
from __future__ import annotations

import html

_PLAT_LABELS = {
    "sleeper": "Sleeper",
    "espn": "ESPN",
    "yahoo": "Yahoo",
    "mfl": "MFL",
    "fleaflicker": "Fleaflicker",
}

_PLAT_DOTS = {
    "sleeper": "#6d28d9",
    "espn": "#e02424",
    "yahoo": "#0e7a7b",
    "mfl": "#2563eb",
    "fleaflicker": "#ea580c",
}


def _ordinal(n) -> str:
    try:
        n = int(n)
    except (TypeError, ValueError):
        return ""
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def build_picker_rows(account_id: int) -> tuple[list[dict], dict | None]:
    """(rows, default league dict or None) for one account. DB reads only."""
    from dashboard_services.accounts import get_default_league, resolve_account_leagues

    leagues = resolve_account_leagues(account_id)
    default = get_default_league(account_id, leagues)
    default_key = None
    if default:
        default_key = (str(default.get("platform") or "").lower(),
                       str(default.get("league_id") or ""))

    rows = []
    for league in leagues:
        platform = str(league.get("platform") or "sleeper").lower()
        league_id = str(league.get("league_id") or "")
        season = league.get("season")
        summary = None
        try:
            from dashboard_services.portfolio_summary import get_cached_summary
            summary = get_cached_summary(account_id, platform, league_id, season)
        except Exception:
            summary = None
        if not isinstance(summary, dict):
            summary = {}
        team_name = str(summary.get("team_name") or "").strip()
        name = str(league.get("name") or summary.get("name") or "").strip()
        record = str(summary.get("record") or "").strip()
        rank = summary.get("rank")
        total = summary.get("total_teams")
        rows.append({
            "platform": platform,
            "league_id": league_id,
            "season": season,
            "name": name,
            "team_name": team_name,
            "title": team_name or name or "Unnamed League",
            "record": record,
            "rank": rank,
            "total_teams": total,
            "posture": str(summary.get("posture") or "").strip(),
            "posture_cls": str(summary.get("posture_cls") or "").strip(),
            "is_favorite": bool(league.get("is_favorite")),
            "is_default": bool(default_key and default_key == (platform, league_id)),
            "needs_reconnect": bool(
                league.get("connection_status") == "reauth_required"
                or summary.get("state") == "reconnect_required"
            ),
            "url": f"/{platform}/{season}/{league_id}/dashboard",
        })
    return rows, default


_PICKER_CSS = """
.lp-backdrop{position:fixed;inset:0;z-index:var(--z-modal);background:rgba(8,13,24,.48);
display:flex;align-items:center;justify-content:center;padding:20px;}
.lp-sheet{background:var(--card);color:var(--text);border-radius:var(--radius);
box-shadow:var(--shadow-lg);width:min(480px,94vw);max-height:85dvh;display:flex;
flex-direction:column;overflow:hidden;}
.lp-grab{display:none;}
.lp-head{display:flex;align-items:center;justify-content:space-between;
padding:16px 18px 10px;}
.lp-title{font-size:22px;font-weight:800;margin:0;color:var(--text);}
.lp-close{flex:0 0 auto;width:32px;height:32px;border:0;border-radius:var(--radius-sm);
background:none;color:var(--text-muted);font-size:22px;line-height:1;cursor:pointer;}
.lp-close:hover{color:var(--text);background:var(--accent-soft);}
.lp-default-line{display:flex;align-items:center;gap:6px;margin:0 18px;
padding:0 2px 10px;border-bottom:1px solid var(--border);font-size:12px;
color:var(--text-muted);}
.lp-default-line[hidden]{display:none;}
.lp-default-line strong{color:var(--text);font-weight:700;white-space:nowrap;
overflow:hidden;text-overflow:ellipsis;min-width:0;}
.lp-default-line button{margin-left:auto;flex:0 0 auto;border:0;background:none;
color:var(--accent-strong);font:inherit;font-weight:600;cursor:pointer;padding:0;}
[data-theme="dark"] .lp-default-line button{color:var(--accent);}
.lp-list{overflow-y:auto;padding:2px 10px 12px;display:flex;flex-direction:column;gap:8px;}
@media (min-width:769px){.lp-list{scrollbar-width:none;}.lp-list::-webkit-scrollbar{display:none;}}
.lp-row{display:flex;flex-direction:column;gap:4px;min-height:68px;padding:10px;
background:var(--card);border:1px solid var(--border);border-radius:var(--radius);
cursor:pointer;text-align:left;}
.lp-row:hover{border-color:var(--accent);}
.lp-top{display:flex;align-items:center;gap:6px;min-width:0;}
.lp-right{margin-left:auto;flex:0 0 auto;display:flex;align-items:center;gap:6px;}
.lp-title-line{flex:1 1 auto;display:flex;align-items:center;gap:6px;min-width:0;}
.lp-name{font-size:15px;font-weight:800;color:var(--text);white-space:nowrap;
overflow:hidden;text-overflow:ellipsis;min-width:0;}
.lp-badge{flex:0 0 auto;font-size:11px;font-weight:600;color:var(--text-muted);}
.lp-meta{display:flex;align-items:center;gap:5px;width:100%;font-size:12px;
color:var(--text-muted);white-space:nowrap;overflow:hidden;}
.lp-dot{flex:0 0 auto;width:8px;height:8px;border-radius:50%;}
.lp-meta-league{flex:0 0 auto;}
.lp-meta-plat{flex:0 0 auto;}
.lp-sep{display:inline-block;margin-left:5px;}
.lp-posture{flex:0 0 auto;font-weight:700;}
.lp-reconnect-bit{flex:0 0 auto;font-weight:700;color:#92400e;}
[data-theme="dark"] .lp-reconnect-bit{color:#fbbf24;}
@media (max-width:480px){.lp-meta{font-size:11px;letter-spacing:-.02em;}}
@media (max-width:339px){.lp-posture,.lp-reconnect-bit{display:none;}}
.lp-posture.contend{color:#15803d;}
.lp-posture.fringe,.lp-posture.bubble{color:#92400e;}
.lp-posture.rebuild{color:#b91c1c;}
.lp-rec{flex:0 0 auto;font-size:12.5px;padding:5px 8px;border-radius:var(--radius-pill);
background:var(--accent-soft);color:var(--text);white-space:nowrap;}
.lp-rec b{font-weight:800;}
.lp-rec span{color:var(--text-muted);font-weight:600;}
.lp-check{flex:0 0 auto;width:28px;height:28px;border:0;background:none;cursor:pointer;
display:inline-flex;align-items:center;justify-content:center;padding:0;}
.lp-check-box{width:18px;height:18px;border:2px solid var(--border);border-radius:var(--radius-sm);
display:inline-flex;align-items:center;justify-content:center;color:transparent;}
.lp-check.on .lp-check-box{background:var(--accent);border-color:var(--accent);color:var(--on-accent);}
@media (max-width:768px){
.lp-backdrop{padding:0;align-items:flex-end;}
.lp-sheet{width:100%;max-height:min(85dvh,100dvh);border-radius:var(--radius) var(--radius) 0 0;
padding-bottom:env(safe-area-inset-bottom);}
.lp-grab{display:block;width:40px;height:4px;border-radius:2px;background:var(--border);
margin:8px auto 0;}
.lp-title{font-size:20px;}
.lp-rec-total{display:none;}
}
"""

_PICKER_JS = """
<script>(function(){
var backdrop=document.getElementById('lpBackdrop');if(!backdrop)return;
document.body.style.overflow='hidden';
var dismissUrl=backdrop.getAttribute('data-dismiss')||'/portfolio';
function go(url){window.location.href=url;}
function post(url,body){return fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},
credentials:'same-origin',body:JSON.stringify(body||{})}).then(function(r){return r.json().catch(function(){return{};});});}
var notice=document.getElementById('lpNotice'),noticeName=document.getElementById('lpNoticeName');
function paintDefault(){
  var any=false;
  backdrop.querySelectorAll('.lp-row').forEach(function(row){
    var on=row.getAttribute('data-default')==='1';if(on)any=true;
    var chk=row.querySelector('.lp-check');if(chk){chk.classList.toggle('on',on);
      chk.setAttribute('aria-pressed',on?'true':'false');}
    var badge=row.querySelector('.lp-badge');if(badge)badge.hidden=!on;
    if(on&&noticeName)noticeName.textContent=row.getAttribute('data-name')||row.getAttribute('data-title')||'';
  });
  if(notice)notice.hidden=!any;
}
function clearDefault(){
  return post('/api/default-league',{clear:true}).then(function(d){
    if(d&&d.ok){
      backdrop.querySelectorAll('.lp-row').forEach(function(r){r.setAttribute('data-default','0');});
      paintDefault();
    }
  });
}
function rowDest(row){
  var url=row.getAttribute('data-url');
  return row.getAttribute('data-reconnect')==='1'?'/portfolio':url;
}
function toggleDefault(row){
  var platform=row.getAttribute('data-platform'),lid=row.getAttribute('data-league-id'),
      season=parseInt(row.getAttribute('data-season')||'0',10)||0;
  if(row.getAttribute('data-default')==='1'){clearDefault();return;}
  post('/api/default-league',{platform:platform,league_id:lid,season:season}).then(function(d){
    if(d&&d.ok){backdrop.querySelectorAll('.lp-row').forEach(function(r){r.setAttribute('data-default','0');});
      row.setAttribute('data-default','1');paintDefault();}
  });
}
function dismiss(){go(dismissUrl);}
// One delegated listener on the backdrop resolves every tap at event
// time. The picker lives on the portfolio page, whose refresh
// machinery swaps page-root DOM nodes in place; listeners attached to
// each row node die with the nodes they were attached to, leaving the
// visible rows dead, while a delegated listener keeps working because
// it re-resolves the target from the live DOM on every tap.
backdrop.addEventListener('click',function(e){
  if(e.target===backdrop){dismiss();return;}
  if(!e.target.closest)return;
  if(e.target.closest('#lpClose')){dismiss();return;}
  if(e.target.closest('#lpClearDefault')){clearDefault();return;}
  var chk=e.target.closest('.lp-check');
  if(chk){var crow=chk.closest('.lp-row');if(crow)toggleDefault(crow);return;}
  var row=e.target.closest('.lp-row');
  if(row)go(rowDest(row));
});
backdrop.addEventListener('keydown',function(e){
  if((e.key==='Enter'||e.key===' ')&&e.target.classList
      &&e.target.classList.contains('lp-row')){
    e.preventDefault();go(rowDest(e.target));}
});
document.addEventListener('keydown',function(e){if(e.key==='Escape')dismiss();});
paintDefault();
})();</script>
"""


def render_picker_html(rows: list[dict], dismiss_url: str) -> str:
    """The picker sheet markup for the signed-in home page."""
    parts = [
        f"<style>{_PICKER_CSS}</style>",
        f"<div class='lp-backdrop' id='lpBackdrop' data-dismiss='{html.escape(dismiss_url, quote=True)}'>",
        "<section class='lp-sheet' role='dialog' aria-modal='true' aria-label='My Leagues'>",
        "<div class='lp-grab' aria-hidden='true'></div>",
        "<div class='lp-head'><h2 class='lp-title'>My Leagues</h2>"
        "<button type='button' class='lp-close' id='lpClose' aria-label='Close'>&times;</button></div>",
    ]
    default_row = next((r for r in rows if r["is_default"]), None)
    # The default line is always in the sheet, hidden while no default
    # is set: paintDefault reveals it by toggling the hidden flag the
    # moment an in-picker set succeeds, so omitting the element when no
    # default is stored yet would leave a successful set with no line
    # and no Clear button until the next full page load.
    default_name = ""
    if default_row is not None:
        default_name = default_row["name"] or default_row["title"]
    notice_hidden = "" if default_row is not None else " hidden"
    parts.append(
        f"<div class='lp-default-line' id='lpNotice'{notice_hidden}><span>Default</span>"
        f"<strong id='lpNoticeName'>{html.escape(default_name)}</strong>"
        "<button type='button' id='lpClearDefault'>Clear</button></div>"
    )
    parts.append("<div class='lp-list' id='lpList'>")
    for row in rows:
        platform = row["platform"]
        plat_label = _PLAT_LABELS.get(platform, platform.title())
        title = row["title"]
        # Each bit carries its own trailing separator inside its span,
        # so the line can never open with a stray separator. Every bit
        # is flex-none, so each renders whole or not at all; the meta
        # line has the full row width on its own line, which is what
        # leaves room for the longest league names to stay whole.
        raw_bits = []
        if row["team_name"] and row["name"]:
            raw_bits.append(("league", row["name"]))
        raw_bits.append(("plat", plat_label))
        if row["posture"]:
            raw_bits.append(("posture", row["posture"]))
        if row["needs_reconnect"]:
            raw_bits.append(("reconnect", "Needs reconnect"))
        meta_bits = []
        for i, (kind, text) in enumerate(raw_bits):
            sep = ("<span class='lp-sep' aria-hidden='true'>·</span>"
                   if i < len(raw_bits) - 1 else "")
            if kind == "league":
                meta_bits.append(
                    f"<span class='lp-meta-league'>{html.escape(text)}{sep}</span>")
            elif kind == "plat":
                meta_bits.append(
                    f"<span class='lp-meta-plat'>{html.escape(text)}{sep}</span>")
            elif kind == "reconnect":
                meta_bits.append(
                    f"<span class='lp-reconnect-bit'>{html.escape(text)}</span>")
            else:
                cls = html.escape(row["posture_cls"], quote=True)
                meta_bits.append(
                    f"<span class='lp-posture {cls}'>{html.escape(text)}</span>")
        meta = "".join(meta_bits)
        rec = ""
        if row["record"] and not row["needs_reconnect"]:
            standing = ""
            if row["rank"]:
                standing = f" · {_ordinal(row['rank'])}"
                if row["total_teams"]:
                    standing += (f"<span class='lp-rec-total'> / "
                                 f"{html.escape(str(row['total_teams']))}</span>")
            rec = f"<span class='lp-rec'><b>{html.escape(row['record'])}</b><span>{standing}</span></span>"
        is_default = "1" if row["is_default"] else "0"
        is_reconnect = "1" if row["needs_reconnect"] else "0"
        badge_hidden = "" if row["is_default"] else " hidden"
        check_cls = " on" if row["is_default"] else ""
        check_pressed = "true" if row["is_default"] else "false"
        parts.append(
            f"<div class='lp-row' data-platform='{html.escape(platform, quote=True)}' "
            f"data-league-id='{html.escape(row['league_id'], quote=True)}' "
            f"data-season='{html.escape(str(row['season'] or ''), quote=True)}' "
            f"data-url='{html.escape(row['url'], quote=True)}' "
            f"data-default='{is_default}' data-reconnect='{is_reconnect}' "
            f"data-name='{html.escape(row['name'], quote=True)}' "
            f"data-title='{html.escape(title, quote=True)}' "
            f"role='link' tabindex='0' aria-label='Open {html.escape(title, quote=True)}'>"
            "<span class='lp-top'>"
            f"<span class='lp-title-line'><span class='lp-name'>{html.escape(title)}</span>"
            f"<span class='lp-badge'{badge_hidden}>Default</span></span>"
            "<span class='lp-right'>"
            f"{rec}"
            f"<button type='button' class='lp-check{check_cls}' aria-label='Set as default' "
            f"aria-pressed='{check_pressed}' title='Open this league by default'>"
            "<span class='lp-check-box'><svg width='11' height='11' viewBox='0 0 12 12' "
            "aria-hidden='true'><path d='M2 6.5L4.8 9L10 3' fill='none' stroke='currentColor' "
            "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'/></svg></span></button>"
            "</span></span>"
            f"<span class='lp-meta'><span class='lp-dot' "
            f"style='background:{_PLAT_DOTS.get(platform, '#64748b')}'></span>{meta}</span>"
            "</div>"
        )
    parts.append("</div></section></div>")
    parts.append(_PICKER_JS)
    return "".join(parts)
