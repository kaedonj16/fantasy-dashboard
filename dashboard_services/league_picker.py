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


def _initials(title: str) -> str:
    words = [w for w in str(title or "").split() if w]
    if not words:
        return "?"
    if len(words) == 1:
        return words[0][:2].upper()
    return (words[0][0] + words[1][0]).upper()


def _crest_color(title: str) -> str:
    hue = sum(ord(c) for c in str(title or "")) % 360
    return f"hsl({hue}, 52%, 46%)"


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
.lp-notice{margin:0 18px 10px;padding:9px 12px;border-radius:var(--radius-sm);
background:var(--accent-soft);color:var(--text);font-size:13px;line-height:1.45;}
.lp-notice button{border:0;background:none;color:var(--accent-strong);font:inherit;
font-weight:700;cursor:pointer;padding:0;text-decoration:underline;}
[data-theme="dark"] .lp-notice button{color:var(--accent);}
.lp-list{overflow-y:auto;padding:2px 10px 12px;display:flex;flex-direction:column;gap:8px;}
@media (min-width:769px){.lp-list{scrollbar-width:none;}.lp-list::-webkit-scrollbar{display:none;}}
.lp-row{display:flex;align-items:center;gap:5px;min-height:68px;padding:10px;
background:var(--card);border:1px solid var(--border);border-radius:var(--radius);
cursor:pointer;text-align:left;}
.lp-row:hover{border-color:var(--accent);}
.lp-crest{flex:0 0 auto;width:38px;height:38px;border-radius:9px;display:grid;
place-items:center;color:#fff;font-size:13px;font-weight:800;}
.lp-main{flex:1 1 auto;min-width:0;display:flex;flex-direction:column;gap:2px;}
.lp-title-line{display:flex;align-items:center;gap:6px;min-width:0;}
.lp-name{font-size:15px;font-weight:800;color:var(--text);white-space:nowrap;
overflow:hidden;text-overflow:ellipsis;min-width:0;}
.lp-badge{flex:0 0 auto;font-size:11px;font-weight:700;padding:2px 7px;
border-radius:var(--radius-pill);background:var(--accent);color:var(--on-accent);}
.lp-meta{display:flex;align-items:center;gap:5px;font-size:12px;color:var(--text-muted);
white-space:nowrap;overflow:hidden;}
.lp-dot{flex:0 0 auto;width:8px;height:8px;border-radius:50%;}
.lp-meta-league{flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;}
.lp-meta-plat{flex:0 0 auto;}
.lp-sep{display:inline-block;margin-left:5px;}
.lp-posture{flex:0 0 auto;font-weight:700;}
.lp-posture.contend{color:#15803d;}
.lp-posture.fringe,.lp-posture.bubble{color:#92400e;}
.lp-posture.rebuild{color:#b91c1c;}
.lp-rec{flex:0 0 auto;font-size:12.5px;padding:5px 8px;border-radius:var(--radius-pill);
background:var(--accent-soft);color:var(--text);white-space:nowrap;}
.lp-rec b{font-weight:800;}
.lp-rec span{color:var(--text-muted);font-weight:600;}
.lp-reconnect{flex:0 0 auto;font-size:12px;font-weight:700;padding:5px 8px;
border-radius:var(--radius-pill);background:#fef3c7;color:#92400e;white-space:nowrap;}
[data-theme="dark"] .lp-reconnect{background:rgba(245,158,11,.16);color:#fbbf24;}
.lp-check{flex:0 0 auto;width:28px;height:28px;border:0;background:none;cursor:pointer;
display:inline-flex;align-items:center;justify-content:center;padding:0;}
.lp-check-box{width:18px;height:18px;border:2px solid var(--border);border-radius:var(--radius-sm);
display:inline-flex;align-items:center;justify-content:center;color:transparent;}
.lp-check.on .lp-check-box{background:var(--accent);border-color:var(--accent);color:var(--on-accent);}
.lp-fav{flex:0 0 auto;width:28px;height:28px;border:0;background:none;cursor:pointer;
font-size:17px;color:var(--text-muted);opacity:.55;padding:0;}
.lp-fav.on{color:var(--gold,#ca8a04);opacity:1;}
.lp-kebab-wrap{position:relative;flex:0 0 auto;}
.lp-kebab{width:28px;height:28px;border:0;background:none;cursor:pointer;
color:var(--text-muted);font-size:17px;padding:0;border-radius:var(--radius-sm);}
.lp-kebab:hover{background:var(--accent-soft);color:var(--text);}
.lp-menu{position:absolute;right:0;top:calc(100% + 4px);z-index:5;min-width:170px;
background:var(--card);border-radius:var(--radius);padding:6px;
box-shadow:0 0 0 1px color-mix(in srgb, var(--border) 80%, transparent), var(--shadow-lg);}
.lp-menu button{display:block;width:100%;text-align:left;border:0;background:none;
color:var(--text);font:inherit;font-size:13px;font-weight:500;padding:9px 10px;
border-radius:calc(var(--radius) - 6px);cursor:pointer;}
.lp-menu button:hover{background:var(--accent-soft);color:var(--accent-strong);}
.lp-row:nth-last-child(-n+2) .lp-menu{top:auto;bottom:calc(100% + 4px);}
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
function closeMenus(){backdrop.querySelectorAll('.lp-menu').forEach(function(m){m.hidden=true;});}
var notice=document.getElementById('lpNotice'),noticeName=document.getElementById('lpNoticeName');
function paintDefault(){
  var any=false;
  backdrop.querySelectorAll('.lp-row').forEach(function(row){
    var on=row.getAttribute('data-default')==='1';if(on)any=true;
    var chk=row.querySelector('.lp-check');if(chk){chk.classList.toggle('on',on);
      chk.setAttribute('aria-pressed',on?'true':'false');}
    var badge=row.querySelector('.lp-badge');if(badge)badge.hidden=!on;
    if(on&&noticeName)noticeName.textContent=row.getAttribute('data-title')||'';
  });
  if(notice)notice.hidden=!any;
}
function clearDefault(){
  return post('/api/default-league',{clear:true}).then(function(){
    backdrop.querySelectorAll('.lp-row').forEach(function(r){r.setAttribute('data-default','0');});
    paintDefault();
  });
}
backdrop.querySelectorAll('.lp-row').forEach(function(row){
  var platform=row.getAttribute('data-platform'),lid=row.getAttribute('data-league-id'),
      season=parseInt(row.getAttribute('data-season')||'0',10)||0,
      url=row.getAttribute('data-url');
  var chk=row.querySelector('.lp-check');
  if(chk)chk.addEventListener('click',function(e){e.stopPropagation();closeMenus();
    if(row.getAttribute('data-default')==='1'){clearDefault();return;}
    post('/api/default-league',{platform:platform,league_id:lid,season:season}).then(function(d){
      if(d&&d.ok){backdrop.querySelectorAll('.lp-row').forEach(function(r){r.setAttribute('data-default','0');});
        row.setAttribute('data-default','1');paintDefault();}
    });
  });
  var fav=row.querySelector('.lp-fav');
  if(fav)fav.addEventListener('click',function(e){e.stopPropagation();closeMenus();
    var on=!fav.classList.contains('on');
    post('/api/my-leagues/favorite',{platform:platform,league_id:lid,favorite:on}).then(function(d){
      if(d&&d.ok){fav.classList.toggle('on',on);fav.setAttribute('aria-pressed',on?'true':'false');
        if(window.brGetMyLeagues)window.brGetMyLeagues({force:true});}
    });
  });
  var kebab=row.querySelector('.lp-kebab'),menu=row.querySelector('.lp-menu');
  if(kebab&&menu)kebab.addEventListener('click',function(e){e.stopPropagation();
    var was=menu.hidden;closeMenus();menu.hidden=!was;});
  if(menu)menu.querySelectorAll('button').forEach(function(b){b.addEventListener('click',function(e){
    e.stopPropagation();var act=b.getAttribute('data-act');
    if(act==='open')go(url);else if(act==='reconnect')go('/portfolio');
  });});
  row.addEventListener('click',function(){go(url);});
  row.addEventListener('keydown',function(e){
    if(e.target===row&&(e.key==='Enter'||e.key===' ')){e.preventDefault();go(url);}
  });
});
var clearBtn=document.getElementById('lpClearDefault');
if(clearBtn)clearBtn.addEventListener('click',function(){clearDefault();});
var clearBtn2=document.getElementById('lpAskEveryTime');
if(clearBtn2)clearBtn2.addEventListener('click',function(){clearDefault();});
function dismiss(){go(dismissUrl);}
var closeBtn=document.getElementById('lpClose');
if(closeBtn)closeBtn.addEventListener('click',dismiss);
backdrop.addEventListener('click',function(e){if(e.target===backdrop)dismiss();else closeMenus();});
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
        "<div class='lp-notice' id='lpNotice' hidden>Default: <strong id='lpNoticeName'></strong>. "
        "Opening the site goes straight there. "
        "<button type='button' id='lpClearDefault'>Clear default</button> · "
        "<button type='button' id='lpAskEveryTime'>Ask me every time</button></div>",
        "<div class='lp-list' id='lpList'>",
    ]
    for row in rows:
        platform = row["platform"]
        plat_label = _PLAT_LABELS.get(platform, platform.title())
        title = row["title"]
        # Each bit carries its own trailing separator inside its span, so
        # the league bit (the only one that may ellipsize) takes its
        # separator with it when it shrinks: the line can never open with
        # a stray separator, and the platform and posture bits are
        # flex-none, so they render whole or not at all.
        raw_bits = []
        if row["team_name"] and row["name"]:
            raw_bits.append(("league", row["name"]))
        raw_bits.append(("plat", plat_label))
        if row["posture"]:
            raw_bits.append(("posture", row["posture"]))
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
        reconnect = ""
        if row["needs_reconnect"]:
            reconnect = "<span class='lp-reconnect'>Needs reconnect</span>"
        menu_reconnect = ""
        if row["needs_reconnect"]:
            menu_reconnect = "<button type='button' data-act='reconnect'>Reconnect</button>"
        is_default = "1" if row["is_default"] else "0"
        badge_hidden = "" if row["is_default"] else " hidden"
        fav_cls = " on" if row["is_favorite"] else ""
        fav_pressed = "true" if row["is_favorite"] else "false"
        check_cls = " on" if row["is_default"] else ""
        check_pressed = "true" if row["is_default"] else "false"
        parts.append(
            f"<div class='lp-row' data-platform='{html.escape(platform, quote=True)}' "
            f"data-league-id='{html.escape(row['league_id'], quote=True)}' "
            f"data-season='{html.escape(str(row['season'] or ''), quote=True)}' "
            f"data-url='{html.escape(row['url'], quote=True)}' "
            f"data-default='{is_default}' data-title='{html.escape(title, quote=True)}' "
            f"role='link' tabindex='0' aria-label='Open {html.escape(title, quote=True)}'>"
            f"<span class='lp-crest' style='background:{_crest_color(title)}'>"
            f"{html.escape(_initials(title))}</span>"
            "<span class='lp-main'>"
            f"<span class='lp-title-line'><span class='lp-name'>{html.escape(title)}</span>"
            f"<span class='lp-badge'{badge_hidden}>Default</span></span>"
            f"<span class='lp-meta'><span class='lp-dot' "
            f"style='background:{_PLAT_DOTS.get(platform, '#64748b')}'></span>{meta}</span>"
            "</span>"
            f"{rec}{reconnect}"
            f"<button type='button' class='lp-check{check_cls}' aria-label='Set as default' "
            f"aria-pressed='{check_pressed}' title='Open this league by default'>"
            "<span class='lp-check-box'><svg width='11' height='11' viewBox='0 0 12 12' "
            "aria-hidden='true'><path d='M2 6.5L4.8 9L10 3' fill='none' stroke='currentColor' "
            "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'/></svg></span></button>"
            f"<button type='button' class='lp-fav{fav_cls}' aria-label='Favorite league' "
            f"aria-pressed='{fav_pressed}' title='Favorite'>&#9733;</button>"
            "<span class='lp-kebab-wrap'>"
            "<button type='button' class='lp-kebab' aria-label='League actions' "
            "aria-haspopup='true'>&vellip;</button>"
            f"<span class='lp-menu' hidden><button type='button' data-act='open'>Open league</button>"
            f"{menu_reconnect}</span></span>"
            "</div>"
        )
    parts.append("</div></section></div>")
    parts.append(_PICKER_JS)
    return "".join(parts)
