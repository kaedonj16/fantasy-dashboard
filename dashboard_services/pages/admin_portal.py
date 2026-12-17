"""Admin portal shell: the two-avenue header (Analytics · Prospect Scouting).

Shared by the Prospect Scouting pages (routes/film_room_bp.py), the
portal hub and the /admin/analytics page (routes/internal_bp.py).
Avenue visibility is role-scoped: the Analytics avenue exists only for
the site admin session or the Film Room owner; a scouting grader never
sees it.

The header also carries the portal's theme picker. The site's top nav
(which holds the main System / Light / Dark picker) is suppressed on
/admin paths, so without this the portal had no way to change the
theme at all. The picker uses the main site's contract — buttons with
``data-theme-pref`` writing the same localStorage ``theme`` key
('system' | 'light' | 'dark') — so on pages that load the site bundle
(Scouting, via render_page) the site's own theme code binds and syncs
it, and on the standalone portal pages (hub, Analytics) the small
script below does the same job. A pick here is a pick everywhere.
"""
from __future__ import annotations

import html

# No-flash theme boot for the standalone portal documents (hub, both
# login pages, Analytics): resolves the saved preference exactly like
# the main site's boot in app.py — explicit 'dark' is dark, explicit
# 'light' is light, anything else (system / missing / invalid) follows
# prefers-color-scheme. Pages rendered through the site shell already
# carry that boot and must not get a second copy.
THEME_BOOT_SCRIPT = (
    '<script>(function(){try{var t=localStorage.getItem("theme");'
    'var d=t==="dark"||((t!=="light")&&(window.matchMedia&&'
    'window.matchMedia("(prefers-color-scheme: dark)").matches));'
    'if(d)document.documentElement.setAttribute("data-theme","dark");'
    '}catch(e){}})();</script>'
)

# Standalone-page theme engine: applies the resolved theme, binds the
# picker, and tracks OS scheme flips live while the preference is
# System. On shell-rendered pages the site bundle already does all of
# this for [data-theme-pref] buttons; the writes here are the same
# explicit sets, so a doubly-bound click is idempotent.
PORTAL_THEME_JS = """
(function(){
  var PREFS=['system','light','dark'];
  function pref(){var t=null;try{t=localStorage.getItem('theme');}catch(e){}
    return PREFS.indexOf(t)!==-1?t:'system';}
  function dark(){var p=pref();return p==='dark'||(p==='system'&&!!(window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches));}
  function apply(){var r=document.documentElement;
    if(dark())r.setAttribute('data-theme','dark');else r.removeAttribute('data-theme');
    var p=pref();
    document.querySelectorAll('.ap-theme-option').forEach(function(b){
      var on=b.getAttribute('data-theme-pref')===p;
      b.classList.toggle('is-active',on);
      b.setAttribute('aria-checked',on?'true':'false');});}
  document.querySelectorAll('.ap-theme-option').forEach(function(b){
    if(b.__apThemeInitialized)return;b.__apThemeInitialized=true;
    b.addEventListener('click',function(){
      var m=b.getAttribute('data-theme-pref');
      if(PREFS.indexOf(m)===-1)return;
      try{localStorage.setItem('theme',m);}catch(e){}
      apply();});});
  try{var q=window.matchMedia('(prefers-color-scheme: dark)');
    var onChange=function(){if(pref()==='system')apply();};
    if(q.addEventListener)q.addEventListener('change',onChange);
    else if(q.addListener)q.addListener(onChange);}catch(e){}
  apply();
})();
"""

PORTAL_CSS = """
.ap-wrap{width:100%;min-width:0;max-width:1180px;margin:0 auto;padding:20px 16px 0;box-sizing:border-box}
.ap-head{display:flex;align-items:center;gap:14px;flex-wrap:wrap;border-bottom:2px solid #122d4b;padding-bottom:10px}
.ap-title{font-size:20px;font-weight:800;color:#122d4b;margin:0}
.ap-tabs{display:flex;gap:6px;flex-wrap:wrap}
.ap-tab{font:inherit;font-size:13px;font-weight:700;padding:7px 12px;border-radius:var(--radius-sm,8px);border:1px solid var(--border,#cbd5e1);background:transparent;color:inherit;text-decoration:none;cursor:pointer}
.ap-tab.active{background:#122d4b;color:#fff;border-color:#122d4b}
.ap-theme-picker{display:flex;gap:4px;margin-left:auto}
.ap-theme-option{font:inherit;font-size:12px;font-weight:700;padding:6px 9px;border-radius:var(--radius-sm,8px);border:1px solid var(--border,#cbd5e1);background:var(--bg-alt,transparent);color:var(--text-muted,#64748b);cursor:pointer}
.ap-theme-option:hover{color:inherit}
.ap-theme-option.is-active{background:var(--accent-soft,#e0f2fe);border-color:var(--accent,#38bdf8);color:var(--accent,#0369a1)}
.ap-user{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--text-muted,#64748b)}
.ap-user b{color:#122d4b}
.ap-logout{font:inherit;font-size:12px;font-weight:700;color:#122d4b;background:transparent;border:1px solid var(--border,#cbd5e1);border-radius:var(--radius-sm,8px);padding:5px 9px;cursor:pointer;text-decoration:none}
[data-theme="dark"] .ap-head{border-bottom-color:#1b4066}
[data-theme="dark"] .ap-title{color:#e2e8f0}
[data-theme="dark"] .ap-user b{color:#e2e8f0}
[data-theme="dark"] .ap-logout{color:#e2e8f0}
@media (max-width:640px){.ap-wrap{padding:14px 10px 0}.ap-theme-picker{margin-left:0}}
"""


def build_theme_picker() -> str:
    """The System / Light / Dark segmented picker, server-rendered with
    System active (the main site's default markup does the same; the
    theme scripts sync the real preference on load)."""
    options = "".join(
        '<button type="button" class="ap-theme-option%s" '
        'data-theme-pref="%s" role="radio" aria-checked="%s">%s</button>'
        % (" is-active" if pref == "system" else "",
           pref, "true" if pref == "system" else "false", label)
        for pref, label in (("system", "System"), ("light", "Light"),
                            ("dark", "Dark")))
    return ('<span class="ap-theme-picker" role="radiogroup" '
            'aria-label="Theme">' + options + '</span>')


def build_portal_header(active: str = "",
                        viewer_name: str = "",
                        can_analytics: bool = False,
                        logout_href: str = "") -> str:
    """The portal header HTML (with its scoped CSS and theme script).

    ``active`` is "analytics" or "scouting". The Analytics tab renders
    only when ``can_analytics`` — role scoping is enforced here as well
    as at the routes themselves.
    """
    tabs = []
    if can_analytics:
        tabs.append(
            '<a class="ap-tab%s" href="/admin/analytics">Analytics</a>'
            % (" active" if active == "analytics" else ""))
    tabs.append(
        '<a class="ap-tab%s" href="/admin/scouting">Prospect Scouting</a>'
        % (" active" if active == "scouting" else ""))
    user = ""
    if viewer_name:
        user = ('<span class="ap-user">Signed in as <b>%s</b></span>'
                % html.escape(viewer_name))
        if logout_href:
            user = ('<span class="ap-user">Signed in as <b>%s</b>'
                    '<a class="ap-logout" href="%s">Sign out</a></span>'
                    % (html.escape(viewer_name), html.escape(logout_href)))
    return ("<style>" + PORTAL_CSS + "</style>"
            '<div class="ap-wrap"><div class="ap-head">'
            '<p class="ap-title">Admin</p>'
            f'<nav class="ap-tabs">{"".join(tabs)}</nav>'
            + build_theme_picker() + user
            + "</div></div>"
            + "<script>" + PORTAL_THEME_JS + "</script>")
