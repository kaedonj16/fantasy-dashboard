"""The Autopilot league chooser (Kaedon, 2026-12-21).

One shared template behind every entry surface: the Weekly dropdown
popover, the phone More sheet panel, and the page state rendered when
an Autopilot URL is landed on directly for a league that cannot use
Autopilot. Copy is the approved minimum: a title plus the league
dropdown, nothing else.

Rules (split gate, see autopilot_preview.autopilot_entry_state):
- 2+ usable ESPN leagues: the chooser always shows, even from an
  ESPN league.
- Exactly 1: no chooser in nav (PRO goes straight to that league,
  non-PRO gets the paywall); the page state still renders the
  chooser with that one league.
- 0: "No ESPN leagues connected." plus an Add an ESPN league button
  (the link-a-league flow for PRO; for non-PRO the paywall listing
  both steps, Add an ESPN league then Upgrade to PRO).

Picking a league is Autopilot-only: it navigates to that league's
Autopilot URL with the origin league carried as ?ap_from= so the
Autopilot page can offer a way back, and the route restores the
origin as the session's last-active league. The league switcher is
never invoked.
"""
from __future__ import annotations

import html
from urllib.parse import quote

KNOWN_PLATFORMS = ("espn", "sleeper", "yahoo", "fleaflicker", "mfl")


def autopilot_url(league: dict, origin=None) -> str:
    """Autopilot URL for one usable-league entry, with the origin
    league (a (platform, season, league_id) tuple) carried as the
    return context when it differs from the target league."""
    url = "/{}/{}/{}/autopilot".format(
        league["platform"], league["season"], league["league_id"])
    if origin:
        o_platform, o_season, o_league = origin
        if str(o_league) != str(league["league_id"]):
            url += "?ap_from=" + quote(
                f"{o_platform}/{o_season}/{o_league}", safe="")
    return url


def parse_ap_from(raw):
    """Validate an ?ap_from= value into (platform, season, league_id)
    or None. Anything malformed resolves to no return context."""
    if not raw:
        return None
    parts = str(raw).split("/")
    if len(parts) != 3:
        return None
    platform, season, league_id = parts
    platform = platform.lower()
    if platform not in KNOWN_PLATFORMS or not league_id:
        return None
    try:
        season = int(season)
    except (TypeError, ValueError):
        return None
    return (platform, season, league_id)


def chooser_html(state: dict, origin=None, variant: str = "popover",
                 hidden: bool = False) -> str:
    """The shared chooser block.

    state: autopilot_entry_state() output. origin: the current
    league as (platform, season, league_id). variant: "popover"
    (Weekly dropdown), "sheet" (More sheet), or "page" (direct
    landing page state); one template, variant only scopes the
    wrapper class.
    """
    e = html.escape
    is_pro = bool(state.get("is_pro"))
    leagues = state.get("leagues") or []
    title = (
        "Autopilot is ESPN only" if is_pro
        else "Autopilot is PRO · ESPN only"
    )
    mode = "go" if is_pro else "paywall"
    hidden_attr = " hidden" if hidden else ""
    # Span-based on purpose: the block renders inside the Weekly
    # dropdown menu, whose flat item markup (links, spans, buttons)
    # other nav code and tests parse; a nested <div> would truncate
    # that menu for every consumer that scans to its closing tag.
    # CSS gives the spans block layout. In the nav and the sheet the
    # block is an absolutely positioned overlay anchored to the
    # toggle row (the caller wraps both in .ap-chooser-anchor), so
    # opening it never widens or shifts its container; only the page
    # variant renders in flow.
    parts = [
        f'<span class="ap-chooser ap-chooser-{e(variant)}" data-ap-chooser '
        f'data-ap-mode="{mode}"{hidden_attr}>',
        f'<span class="ap-chooser-title">{e(title)}</span>',
    ]
    if leagues:
        options = ['<option value="" selected disabled>Choose a league</option>']
        for lg in leagues:
            label = lg["name"]
            if lg.get("team_name"):
                label += f" · {lg['team_name']}"
            options.append(
                f'<option value="{e(autopilot_url(lg, origin), quote=True)}">'
                f"{e(label)}</option>"
            )
        parts.append(
            '<select class="ap-chooser-select" data-ap-chooser-select '
            'aria-label="Choose a league">'
            + "".join(options) + "</select>"
        )
    else:
        parts.append(
            '<span class="ap-chooser-empty">No ESPN leagues connected.</span>')
        if is_pro:
            parts.append(
                '<button type="button" class="ap-chooser-add" '
                "onclick=\"if(typeof openLinkModal==='function')openLinkModal()\">"
                "Add an ESPN league</button>"
            )
        else:
            parts.append(
                '<button type="button" class="ap-chooser-add" '
                "onclick=\"if(typeof showPaywall==='function')"
                "showPaywall('autopilot',{steps:['Add an ESPN league',"
                "'Upgrade to PRO']})\">"
                "Add an ESPN league</button>"
            )
    parts.append("</span>")
    return "".join(parts)


def chooser_page_body(state: dict, origin=None) -> str:
    """The chooser as a full page state (direct Autopilot landing)."""
    return (
        '<section class="ap-chooser-page">'
        + chooser_html(state, origin=origin, variant="page")
        + "</section>"
    )
