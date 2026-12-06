"""Admin portal shell: the two-avenue header (Analytics · Prospect Scouting).

Shared by the Prospect Scouting pages (routes/film_room_bp.py) and
injected into the existing /admin/analytics page. Avenue visibility is
role-scoped: the Analytics avenue exists only for the site admin
session or the Film Room owner; a scouting grader never sees it.
"""
from __future__ import annotations

import html

PORTAL_CSS = """
.ap-wrap{width:100%;min-width:0;max-width:1180px;margin:0 auto;padding:20px 16px 0;box-sizing:border-box}
.ap-head{display:flex;align-items:center;gap:14px;flex-wrap:wrap;border-bottom:2px solid #122d4b;padding-bottom:10px}
.ap-title{font-size:20px;font-weight:800;color:#122d4b;margin:0}
.ap-tabs{display:flex;gap:6px;flex-wrap:wrap}
.ap-tab{font:inherit;font-size:13px;font-weight:700;padding:7px 12px;border-radius:var(--radius-sm,8px);border:1px solid var(--border,#cbd5e1);background:transparent;color:inherit;text-decoration:none;cursor:pointer}
.ap-tab.active{background:#122d4b;color:#fff;border-color:#122d4b}
.ap-user{margin-left:auto;display:flex;align-items:center;gap:8px;font-size:13px;color:var(--text-muted,#64748b)}
.ap-user b{color:#122d4b}
.ap-logout{font:inherit;font-size:12px;font-weight:700;color:#122d4b;background:transparent;border:1px solid var(--border,#cbd5e1);border-radius:var(--radius-sm,8px);padding:5px 9px;cursor:pointer;text-decoration:none}
@media (max-width:640px){.ap-wrap{padding:14px 10px 0}.ap-user{margin-left:0}}
"""


def build_portal_header(active: str = "",
                        viewer_name: str = "",
                        can_analytics: bool = False,
                        logout_href: str = "") -> str:
    """The portal header HTML (with its scoped CSS).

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
            f'<nav class="ap-tabs">{"".join(tabs)}</nav>{user}'
            "</div></div>")
