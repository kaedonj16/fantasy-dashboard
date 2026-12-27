"""Autopilot notifications: push + email on executed and failed moves.

Events (Phase 1 plan Step 6):
- A run executed moves: what moved, and that it was verified by re-read.
- A run failed (ESPN rejection, verification mismatch, superseded plan,
  revalidation failures): the reason, verbatim from the execute result.
- A scheduled Approve run queued a plan with moves waiting.
- The missed-run watchdog found an Auto league whose scheduled window
  closed with no run at all (autopilot_watchdog): the needs-attention
  frame, naming the window, with Run now as the remedy.
- Waiver cascade events (Phase 1.5, autopilot_cascade): a claim was
  placed, a free agent was added, a claim was won, a claim missed and
  the cascade moved to its next target, the cascade ran out of
  targets, or the cascade stopped on a rejection or a guardrail.
  Routine progress uses its own subjects; running out of targets and
  stopping use the needs-attention frame.

Channels are gated by the league's stored per-league preferences
(autopilot_store settings notify_push / notify_email; both default on,
Kaedon's 2026-11-24 decision), and by the account-wide Autopilot
Alerts toggle in Notification Settings (push prefs key "autopilot",
default on): when that master toggle is off, _send and _queue both
no-op, so no push, email, queue entry or bell entry is produced. Push goes through the existing account
broadcast in utils.push_notifications; email through utils.email to the
account's own address. Every dispatched event also lands once in the
account's notifications bell inbox (record_user_notification, type
"autopilot", league named), so a user with no push subscription still
has an in-app trace; when both channels are off in settings, no inbox
entry is recorded either.

Every message names its league (the stored user_leagues display name):
an account can run Autopilot on several leagues, and a notification
that does not say which league moved is useless. Copy frames (Kaedon's
2026-11-29 direction): push titles are "Autopilot · <League Name>";
execution emails are "Autopilot set your lineup · <League Name>" and
open "Autopilot set your lineup in <League Name> for Week <n>.";
Approve-waiting emails are "Autopilot moves waiting · <League Name>".
The per-move detail lines are unchanged and follow the lead line.
When the name cannot be resolved the frames drop the league name
rather than blocking the notification.

Digest board (Kaedon's 2026-12-25 direction): the queued routine
emails render as a substitution board instead of plain text rows.
Queue payloads carry structured board items built at notify time
(swap groups from the plan, cascade fills from the cascade's target
list); each swap is one card with the IN player's ESPN headshot,
name, position and team on the left, a swap badge in the middle,
and the OUT player, dimmed, on the right. A league section carries
a change-count chip, and the executed-and-verified line appears
exactly once per email. Headshots derive only from the site's own
data (the entry's ESPN athlete id, cross-checked against
players_index by canon id; a name-only player needs a unique exact
index match), and any player who cannot be resolved with certainty
renders as initials, never a guessed photo. Immediate
action-needed sends keep the plain row rendering.

Batching (Kaedon's 2026-12-04 direction): routine reports are not
sent one action at a time. A clean lineup execution and a filled
coverage gap QUEUE in autopilot_store's notify queue and flush as one
compiled summary at the end of an Autopilot cron pass
(flush_queued_notifications). The flush compiles per account across
all of the account's leagues (Kaedon, 2026-12-25): one email and one
push per account per flush, with a section per league in the body,
while the bell inbox still records one entry per league. A single
league flushes exactly as before (a lone item keeps its original
frame; several items compile under "Autopilot update · <League>").
Only action-needed events dispatch immediately: failed moves,
needs-attention runs, rejections and verification failures, an
exhausted or stopped cascade, a missed scheduled run, and Approve
moves-waiting (a request, not a report). Inside a cascade,
intermediate steps never notify at all: a placed claim and a missed
claim send nothing, and the one summary at resolution compiles every
target tried and the one that landed.

Coverage-gap alarms are the one action-needed frame that does NOT
dispatch the moment it is raised (Kaedon, 2026-12-26): an execution
reports its gaps before the same pass's cascade step has had its
chance to fill them, so an instant alarm can announce an empty slot
that the pass itself fills seconds later. A gap alarm instead waits
in the notify queue as a held "gap_alarm" item carrying its full
needs-attention frame. At flush time (the end of the pass) each held
gap is re-checked against the league's cascade rows: a gap the pass
filled is suppressed as an alarm and folds into the digest as a
resolved note beside the fill's own board row, and only a gap still
open at pass end dispatches, with its original frame unchanged.
Other action-needed content on the same run (failures, the
executor's needs-attention flag, rejections) still dispatches
immediately, with the gap lines held out of it.

Nothing in here may fail an execution: every send is wrapped, failures
are logged, and the functions return a small report instead of raising.
"""
from __future__ import annotations

import html
import logging
import os
from typing import Any, Dict, List, Optional

from dashboard_services import autopilot_store as store

logger = logging.getLogger(__name__)


def _page_url(platform, season, league_id) -> str:
    return f"/{platform}/{season}/{league_id}/autopilot"


def _absolute_page_url(platform, season, league_id) -> str:
    """Absolute Autopilot-page URL for the email CTA (push keeps the
    relative path). Same base rule as utils.email._base_url."""
    base = (os.environ.get("SITE_BASE_URL")
            or "https://brfantasyfootball.com").rstrip("/")
    return f"{base}{_page_url(platform, season, league_id)}"


def _group_label(plan: Dict[str, Any], index: int) -> str:
    """Human label for one swap group: 'Start A over B'."""
    swaps = (plan or {}).get("swaps") or []
    if index is None or index >= len(swaps):
        return "Lineup move"
    group = swaps[index]
    if group.get("kind") == "ir":
        names = ", ".join(
            str(e.get("name") or "a player") for e in group.get("ir") or [])
        return f"Move {names} to IR" if names else "Move a player to IR"
    ins = ", ".join(str(e.get("name") or "a player") for e in group.get("in") or [])
    outs = ", ".join(str(e.get("name") or "a player") for e in group.get("out") or [])
    if ins and outs:
        return f"Start {ins} over {outs}"
    if ins:
        return f"Start {ins}"
    if outs:
        return f"Bench {outs}"
    return "Lineup move"


_PLAYERS_INDEX_CACHE: Optional[Dict[str, Any]] = None


def _players_index() -> Dict[str, Any]:
    """The site's players_index (canon id -> name/team/pos/espnID),
    loaded once per process. Never raises: no index just means every
    board player falls back to initials."""
    global _PLAYERS_INDEX_CACHE
    if _PLAYERS_INDEX_CACHE is None:
        try:
            from utils.utils import load_players_index

            _PLAYERS_INDEX_CACHE = load_players_index() or {}
        except Exception:
            logger.debug("autopilot notify: players index load failed",
                         exc_info=True)
            _PLAYERS_INDEX_CACHE = {}
    return _PLAYERS_INDEX_CACHE


def _headshot_url(espn_id) -> str:
    """ESPN combiner headshot for an ESPN athlete id, the derivation
    the rest of the site uses (_stamp_espn_headshot builds the raw
    URL from the same id; the combiner crop at w=180 is the site
    standard for row-sized photos, ~3x the 52px email display)."""
    try:
        pid = int(espn_id)
    except (TypeError, ValueError):
        return ""
    if pid <= 0:
        return ""
    return (
        "https://a.espncdn.com/combiner/i?img=/i/headshots/nfl/players/"
        f"full/{pid}.png&w=180&scale=crop&cquality=100"
    )


def _initials(name: str) -> str:
    parts = [p for p in str(name or "").split() if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _board_player(name=None, espn_id=None, canon_id=None, pos=None,
                  team=None) -> Dict[str, Any]:
    """Resolve one board player: photo, team and position, from the
    site's own data only.

    The photo id comes from the plan/cascade entry itself (an ESPN
    athlete id read off the league's own roster or the free-agent
    pool) or from players_index. When a canon id resolves in the
    index AND the entry carries its own ESPN id, the two must agree:
    a disagreement is a data conflict, and the row falls back to
    initials rather than risk showing the wrong player's photo.
    A name-only player resolves by unique exact name match in the
    index; anything ambiguous or missing falls back to initials.
    """
    index = _players_index()
    meta: Dict[str, Any] = {}
    if canon_id is not None:
        meta = index.get(str(canon_id)) or {}
    entry_espn = str(espn_id).strip() if espn_id is not None else ""
    if not entry_espn:
        entry_espn = ""
    meta_espn = str(meta.get("espnID") or "").strip()
    conflict = bool(entry_espn and meta_espn and entry_espn != meta_espn)
    photo_id = ""
    if not conflict:
        photo_id = meta_espn or entry_espn
    if not meta and photo_id:
        # Reverse lookup: team/pos for an ESPN id the index knows.
        for entry in index.values():
            if str((entry or {}).get("espnID") or "") == photo_id:
                meta = entry or {}
                break
    resolved_name = str(name or meta.get("name") or "A player")
    if not photo_id and not meta:
        matches = [
            entry for entry in index.values()
            if str((entry or {}).get("name") or "") == resolved_name
            and str((entry or {}).get("espnID") or "").strip()
        ]
        if len(matches) == 1:
            meta = matches[0]
            photo_id = str(meta.get("espnID") or "").strip()
    return {
        "name": resolved_name,
        "pos": str(pos or meta.get("pos") or "").strip(),
        "team": str(team or meta.get("team") or "").strip(),
        "img": _headshot_url(photo_id) if photo_id and not conflict else "",
        "initials": _initials(resolved_name),
    }


def _entry_board_player(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Board player from a plan swap / cascade target entry."""
    entry = entry or {}
    return _board_player(
        name=entry.get("name"),
        espn_id=entry.get("player_id"),
        canon_id=entry.get("canon_id"),
        pos=entry.get("pos"),
        team=entry.get("team"),
    )


def _swap_board_items(group: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Board rows for one swap group: ins paired with outs in order;
    an unpaired in is an IN-only row, an unpaired out an OUT-only
    row. IR groups are not swaps and return no rows (the caller
    keeps their plain line as a note)."""
    if (group or {}).get("kind") == "ir":
        return []
    ins = (group or {}).get("in") or []
    outs = (group or {}).get("out") or []
    items: List[Dict[str, Any]] = []
    for i in range(max(len(ins), len(outs))):
        in_entry = ins[i] if i < len(ins) else None
        out_entry = outs[i] if i < len(outs) else None
        kind = "swap" if in_entry and out_entry else (
            "add" if in_entry else "drop")
        items.append({
            "kind": kind,
            "in": _entry_board_player(in_entry) if in_entry else None,
            "out": _entry_board_player(out_entry) if out_entry else None,
            "note": "",
        })
    return items


def _league_name(account_id, platform, league_id) -> str:
    """The stored display name for this league, or "" when unknown.

    Reads the user_leagues record via accounts.get_saved_league_name
    (no provider fetch). Never raises: a missing name must not block
    or fail a notification.
    """
    try:
        from dashboard_services.accounts import get_saved_league_name

        return str(
            get_saved_league_name(account_id, platform, league_id) or ""
        ).strip()
    except Exception:
        logger.debug("autopilot notify: league name lookup failed", exc_info=True)
        return ""


def _push_title(league_name: str) -> str:
    """Push title: 'Autopilot · <League Name>' (bare 'Autopilot' fallback)."""
    return f"Autopilot · {league_name}" if league_name else "Autopilot"


def _moves_word(count: int) -> str:
    return "move" if count == 1 else "moves"


def _week(plan: Dict[str, Any]) -> Optional[int]:
    """The plan's scoring period, which for ESPN is the NFL week."""
    try:
        week = int((plan or {}).get("scoring_period"))
    except (TypeError, ValueError):
        return None
    return week if week > 0 else None


def _gap_line(gap: Dict[str, Any]) -> str:
    """One coverage-gap notification line with its ranked targets."""
    slot = str(gap.get("slot") or "a slot")
    starter = str(gap.get("starter_name") or "")
    if gap.get("reason") == "bye" and starter:
        what = f"{starter} is on bye"
    elif gap.get("reason") == "no_game" and starter:
        what = f"{starter} has no game this week"
    else:
        what = "the slot is empty"
    line = (
        f"Coverage gap at {slot}: {what}, and no rostered player "
        "can fill the slot."
    )
    targets = gap.get("targets") or []
    if targets:
        names = ", ".join(
            f"{t.get('name') or 'a player'} ({float(t['score']):.1f})"
            if isinstance(t.get("score"), (int, float))
            else str(t.get("name") or "a player")
            for t in targets
        )
        line += f" Top pickup targets: {names}."
    return line


def _swap_delta(plan: Dict[str, Any], index) -> Optional[float]:
    swaps = (plan or {}).get("swaps") or []
    if index is None or index >= len(swaps):
        return None
    delta = swaps[index].get("delta")
    return float(delta) if isinstance(delta, (int, float)) else None


def _account_email(account_id) -> Optional[str]:
    try:
        from dashboard_services.db import get_conn

        with get_conn() as conn:
            row = conn.execute(
                "SELECT email FROM accounts WHERE id = %s", (int(account_id),)
            ).fetchone()
        if row:
            return str(row["email"] or "").strip() or None
    except Exception:
        logger.debug("autopilot notify: account email lookup failed", exc_info=True)
    return None


def _autopilot_alerts_enabled(account_id) -> bool:
    """Global master gate from Notification Settings (prefs["autopilot"]).

    The per-league settings (notify_push / notify_email) still own the
    per-channel choice for a league; this is the account-wide switch
    added to Notification Settings, default ON so existing users see
    no change. When it is off, nothing dispatches and nothing is
    recorded in the bell inbox. Never raises: a lookup failure keeps
    today's behavior.
    """
    try:
        from utils.push_notifications import account_notif_enabled

        return account_notif_enabled(str(account_id), "autopilot")
    except Exception:
        logger.debug("autopilot notify: master gate lookup failed",
                     exc_info=True)
        return True


def _board_avatar_html(player: Dict[str, Any], side: str) -> str:
    """One player's photo cell: the ESPN headshot in a circle when it
    resolved, the initials monogram from the mock when it did not.
    The OUT side is quieter (dimmed photo, light ring)."""
    name = html.escape(str(player.get("name") or "A player"), quote=True)
    if player.get("img"):
        ring = "#122d4b" if side == "in" else "#dbe3ee"
        # Clients that honor filter (Apple Mail) gray the OUT photo
        # like the mock; the rest still get the dimmed opacity.
        opacity = "" if side == "in" else "opacity:.75;filter:grayscale(60%);"
        return (
            f'<td width="60" valign="top">'
            f'<img src="{html.escape(player["img"], quote=True)}" '
            f'width="52" height="52" alt="{name}" '
            f'style="display:block;border-radius:50%;'
            f"border:2px solid {ring};background:#eef2f7;{opacity}"
            f'object-fit:cover;"></td>'
        )
    if side == "in":
        bg, fg, ring = "#122d4b", "#ffffff", "#122d4b"
    else:
        bg, fg, ring = "#eef2f7", "#64748b", "#dbe3ee"
    return (
        f'<td width="60" valign="top">'
        f'<table role="presentation" cellpadding="0" cellspacing="0">'
        f'<tr><td width="52" height="52" align="center" '
        f'style="border-radius:50%;background:{bg};color:{fg};'
        f"border:2px solid {ring};font-size:16px;font-weight:800;"
        f'line-height:52px;">{html.escape(player.get("initials") or "?")}'
        f"</td></tr></table></td>"
    )


def _board_side_html(player: Optional[Dict[str, Any]], side: str) -> str:
    """One side of a swap row (photo + marker + name + pos/team). An
    empty side (the open half of an add/drop row) renders blank."""
    if not player:
        return '<td width="45%"></td>'
    if side == "in":
        marker = (
            '<div style="font-size:11px;font-weight:800;'
            'letter-spacing:.08em;color:#16a34a;">&#9650; IN</div>')
        name_color, name_weight = "#122d4b", "700"
    else:
        marker = (
            '<div style="font-size:11px;font-weight:800;'
            'letter-spacing:.08em;color:#dc2626;">&#9660; OUT</div>')
        name_color, name_weight = "#64748b", "600"
    meta_bits = [b for b in (player.get("pos"), player.get("team")) if b]
    meta_text = html.escape(" \u00b7 ".join(meta_bits))
    meta = (
        f'<div style="font-size:12px;color:#64748b;line-height:1.4;">'
        f'{meta_text}</div>'
        if meta_bits else "")
    return (
        f'<td width="45%" valign="top">'
        f'<table role="presentation" cellpadding="0" cellspacing="0">'
        f"<tr>{_board_avatar_html(player, side)}"
        f'<td valign="top">{marker}'
        f'<div style="font-size:15px;font-weight:{name_weight};'
        f'color:{name_color};line-height:1.3;">'
        f'{html.escape(str(player.get("name") or "A player"))}</div>'
        f"{meta}</td></tr></table></td>"
    )


def _board_row_html(item: Dict[str, Any]) -> str:
    """One board card: a swap (IN, badge, OUT), an add (IN only) or a
    drop (OUT only), on the mock's shared template. Table-based with
    inline styles; without border-radius or shadow support it still
    reads IN left, badge center, OUT right."""
    kind = item.get("kind") or "swap"
    badge = {"swap": "&#8644;", "add": "&#43;", "drop": "&#8722;"}.get(
        kind, "&#8644;")
    return (
        '<table role="presentation" width="100%" cellpadding="0" '
        'cellspacing="0" style="border-collapse:separate;'
        'margin:0 0 10px;">'
        '<tr><td class="em-card" style="background:#ffffff;'
        'border:1px solid #e6ebf2;border-radius:12px;'
        'padding:12px 14px;">'
        '<table role="presentation" width="100%" cellpadding="0" '
        'cellspacing="0"><tr>'
        f'{_board_side_html(item.get("in"), "in")}'
        '<td width="40" align="center" valign="middle">'
        '<table role="presentation" cellpadding="0" cellspacing="0">'
        '<tr><td width="30" height="30" align="center" '
        'style="border-radius:50%;background:#122d4b;color:#ffffff;'
        f'font-size:14px;line-height:30px;">{badge}</td></tr></table>'
        "</td>"
        f'{_board_side_html(item.get("out"), "out")}'
        "</tr></table></td></tr></table>"
    )


def _board_note_html(note: str) -> str:
    """A digest line that has no board structure keeps its plain
    hairline row inside the board, so nothing is dropped."""
    return (
        '<table role="presentation" width="100%" cellpadding="0" '
        'cellspacing="0" style="border-collapse:collapse;">'
        f'<tr><td class="em-row" style="padding:11px 8px 11px 0;'
        f'font-size:14px;color:#122d4b;line-height:1.45;text-align:left;'
        f'border-bottom:1px solid #e6ebf2;vertical-align:top;">'
        f"{html.escape(note)}</td></tr></table>"
    )


def _board_sections_html(sections, opener: str,
                         verified_line: str) -> str:
    """The substitution board body for a routine digest email: the
    change-count headline, the opener as its subline, one headed
    block per league (name, navy rule, change-count chip), the swap
    cards, and the verified line exactly once at the end."""
    total = sum(
        1 for section in sections for item in section.get("items") or []
        if item.get("kind") in ("swap", "add", "drop"))
    parts: List[str] = []
    if total:
        word = "change" if total == 1 else "changes"
        parts.append(
            f'<div style="font-size:26px;font-weight:800;'
            f'color:#122d4b;line-height:1.2;margin-top:16px;">'
            f"{total} lineup {word}</div>")
    if opener:
        parts.append(
            f'<p class="em-t" style="margin:6px 0 0;font-size:15px;'
            f'color:#122d4b;line-height:1.6;">{html.escape(opener)}</p>')
    for section in sections:
        items = section.get("items") or []
        if not items:
            continue
        count = sum(
            1 for item in items
            if item.get("kind") in ("swap", "add", "drop"))
        chip = ""
        if count:
            chip_word = "CHANGE" if count == 1 else "CHANGES"
            chip = (
                f'<td align="right" valign="middle">'
                f'<span style="font-size:11px;font-weight:800;'
                f'letter-spacing:.08em;color:#122d4b;background:#eef2f7;'
                f'padding:4px 8px;border-radius:6px;">'
                f"{count} {chip_word}</span></td>")
        league_name = str(section.get("league_name") or "")
        if league_name:
            parts.append(
                '<table role="presentation" width="100%" cellpadding="0" '
                'cellspacing="0" style="margin-top:18px;'
                'border-bottom:2px solid #122d4b;">'
                f'<tr><td style="font-size:16px;font-weight:800;'
                f'color:#122d4b;padding:0 0 8px;">'
                f"{html.escape(league_name)}</td>{chip}</tr></table>")
        for item in items:
            if item.get("kind") in ("swap", "add", "drop"):
                parts.append(_board_row_html(item))
            elif item.get("note"):
                parts.append(_board_note_html(str(item["note"])))
    if verified_line:
        parts.append(
            '<table role="presentation" width="100%" cellpadding="0" '
            'cellspacing="0" style="border-collapse:collapse;'
            'margin-top:4px;">'
            '<tr><td class="em-row" style="padding:12px 0 2px;'
            'font-size:13px;color:#64748b;line-height:1.6;'
            'border-top:1px solid #e6ebf2;">'
            '<span style="color:#16a34a;font-weight:800;">&#10003;'
            f"</span> {html.escape(verified_line)}</td></tr></table>")
    return "".join(parts)


def _section_board_items(payloads) -> List[Dict[str, Any]]:
    """One league's board items from its queued payloads, in queue
    order. Payloads that carry structured board items contribute
    them; a payload without any (queued before the board existed)
    contributes its email lines as plain notes, so its content still
    renders inside the board instead of vanishing."""
    items: List[Dict[str, Any]] = []
    for payload in payloads or []:
        board_items = (payload or {}).get("board_items")
        if board_items is not None:
            items.extend(board_items)
        else:
            for line in (payload or {}).get("email_lines") or []:
                items.append({"kind": "note", "note": line})
    return items


def _verified_line(sections, league_count: int) -> str:
    """The board's single verified line, or "" when it would not be
    true: it is only claimed when the email carries at least one
    board row and nothing but board rows and cascade attempt notes
    (every queued routine item was executed or filled and verified
    by re-reading the roster)."""
    has_row = False
    for section in sections or []:
        for item in section.get("items") or []:
            if item.get("kind") in ("swap", "add", "drop"):
                has_row = True
            elif item.get("kind") == "note" and str(
                    item.get("note") or "").startswith("Tried "):
                continue
            else:
                return ""
    if not has_row:
        return ""
    if league_count and league_count > 2:
        return ("Executed and verified by re-reading your roster "
                f"in all {league_count} leagues.")
    if league_count == 2:
        return ("Executed and verified by re-reading your roster "
                "in both leagues.")
    return "Executed and verified by re-reading your roster."


def _dispatch_push(account_id, push_title, push_lines, url,
                   league_id, platform) -> bool:
    """Send one account push broadcast. Never raises."""
    try:
        from utils.push_notifications import _broadcast_account

        sent = _broadcast_account(
            str(account_id), push_title, "\n".join(push_lines), url,
            tag="autopilot", league_id=str(league_id),
            platform=str(platform),
        )
        return bool(sent)
    except Exception:
        logger.warning("autopilot push failed", exc_info=True)
        return False


def _dispatch_email(account_id, platform, league_id, season,
                    email_subject, email_opener, email_lines,
                    league_name="", board_sections=None,
                    verified_line="") -> bool:
    """Send one Autopilot email through email_shell. Never raises.

    The CTA and the plain-text page link point at the given league's
    Autopilot page; the digest sender passes its first league. The
    headline drops a trailing " · <League>" from the subject (the
    kicker already names the league); a digest subject naming a
    league count keeps its full headline with league_name "".

    ``board_sections`` (routine queued reports only) renders the
    substitution board instead of the plain hairline rows: a list of
    {"league_name", "items"} sections built by the flush. Immediate
    action-needed sends pass none and keep the plain rendering.
    """
    try:
        email = _account_email(account_id)
        if not email:
            return False
        from utils.email import send_email

        from utils.digest import email_shell

        details_html = (
            f'<p class="em-t2" style="margin:14px 0 0;font-size:13px;'
            f'color:#64748b;line-height:1.6;">Details and the full '
            f"audit log are on your Autopilot page.</p>"
        )
        if board_sections:
            inner = (
                _board_sections_html(
                    board_sections, email_opener, verified_line)
                + details_html
            )
        else:
            rows = "".join(
                f'<tr><td class="em-row" style="padding:11px 8px 11px 0;'
                f'font-size:14px;color:#122d4b;line-height:1.45;'
                f'text-align:left;border-bottom:1px solid #e6ebf2;'
                f'vertical-align:top;">{html.escape(line)}</td></tr>'
                for line in email_lines
            )
            table = (
                '<table role="presentation" width="100%" cellpadding="0" '
                'cellspacing="0" style="border-collapse:collapse;'
                f'margin-top:10px;">{rows}</table>'
                if rows else ""
            )
            opener_html = (
                f'<p class="em-t" style="margin:14px 0 0;font-size:15px;'
                f'color:#122d4b;line-height:1.6;">'
                f"{html.escape(email_opener)}</p>"
                if email_opener else ""
            )
            inner = f"{opener_html}{table}{details_html}"
        headline = email_subject
        if league_name and headline.endswith(f" \u00b7 {league_name}"):
            headline = headline[: -len(f" \u00b7 {league_name}")]
        body_html = email_shell(
            inner,
            subtitle=email_subject,
            headline=headline,
            kicker=(
                f"Autopilot \u00b7 {league_name}"
                if league_name else "Autopilot"
            ),
            dash_url=_absolute_page_url(platform, season, league_id),
            cta_label="Open Autopilot",
            footer_kind="autopilot",
            preheader=email_opener or email_subject,
        )
        text_parts = [email_subject]
        if email_opener:
            text_parts.append(email_opener)
        text_parts.append("\n".join(email_lines))
        text_parts.append(
            "Autopilot page: "
            + _absolute_page_url(platform, season, league_id))
        result = send_email(
            email,
            email_subject,
            body_html,
            text="\n\n".join(text_parts),
            tags=["autopilot"],
        )
        return bool(getattr(result, "ok", False))
    except Exception:
        logger.warning("autopilot email failed", exc_info=True)
        return False


def _record_bell(account_id, push_title, push_lines, url,
                 league_id, league_name="") -> None:
    """Record one bell inbox entry mirroring the push frame."""
    try:
        from utils.push_notifications import record_user_notification

        record_user_notification(
            str(account_id), "autopilot", push_title,
            "\n".join(push_lines), url,
            league_id=str(league_id), league_name=league_name,
        )
    except Exception:
        logger.warning("autopilot inbox record failed", exc_info=True)


def _send(account_id, platform, league_id, season, settings,
          push_title, push_lines, email_subject, email_opener,
          email_lines, league_name="", board_sections=None,
          verified_line="") -> Dict[str, Any]:
    """Dispatch one notification over the enabled channels. Never raises.

    Push and email carry different frames (see module docstring): the
    push gets its own title and lead line; the email gets its own
    subject and an opening sentence, then the shared detail lines and
    the standing Autopilot-page call to action. When at least one
    channel is enabled in settings the event is also recorded once in
    the account's bell inbox, mirroring the push frame; when both are
    off, nothing is recorded.
    """
    report = {"push": False, "email": False}
    if not _autopilot_alerts_enabled(account_id):
        return report
    url = _page_url(platform, season, league_id)
    if settings.get("notify_push", True):
        report["push"] = _dispatch_push(
            account_id, push_title, push_lines, url, league_id, platform)
    if settings.get("notify_email", True):
        report["email"] = _dispatch_email(
            account_id, platform, league_id, season, email_subject,
            email_opener, email_lines, league_name=league_name,
            board_sections=board_sections, verified_line=verified_line)
    if settings.get("notify_push", True) or settings.get("notify_email", True):
        _record_bell(
            account_id, push_title, push_lines, url, league_id,
            league_name=league_name)
    return report


def _queue(account_id, platform, league_id, season, settings, kind,
           push_title, push_lines, email_subject, email_opener,
           email_lines, league_name="", board_items=None,
           payload_extra=None) -> Dict[str, Any]:
    """Queue one routine report for the compiled summary. Never raises.

    The stored payload is exactly the frame an immediate send would
    have used, so a lone queued item flushes with its original copy;
    several items compile into the account's summary at flush time
    (per league when the account queued one league, as one digest
    across leagues when it queued several). ``payload_extra`` merges
    caller metadata into the stored payload (the held gap alarm's
    per-gap re-check entries ride there).
    When both channels are off in settings nothing is queued (and, as
    with _send, no inbox entry is recorded either).
    """
    report = {"push": False, "email": False, "queued": False}
    if not _autopilot_alerts_enabled(account_id):
        return report
    if not (settings.get("notify_push", True)
            or settings.get("notify_email", True)):
        return report
    try:
        payload = {
            "push_title": push_title,
            "push_lines": list(push_lines),
            "email_subject": email_subject,
            "email_opener": email_opener,
            "email_lines": list(email_lines),
            "league_name": league_name,
            "board_items": list(board_items)
            if board_items is not None else None,
        }
        if payload_extra:
            payload.update(payload_extra)
        store.queue_notification(
            account_id, platform, league_id, season, kind, payload)
        report["queued"] = True
    except Exception:
        logger.warning("autopilot notify queue failed", exc_info=True)
    return report


def _compile_league_frames(payloads, league_name):
    """Compile one league's queued payloads into send frames.

    Returns (push_title, push_lines, email_subject, email_opener,
    email_lines). A lone payload keeps its original frame; several
    compile into one summary (subject "Autopilot update · <League>",
    each item's lead as a section over its detail lines), exactly the
    frames the per-league flush has always produced.
    """
    first = payloads[0]
    if len(payloads) == 1:
        return (
            first.get("push_title") or _push_title(league_name),
            first.get("push_lines") or [],
            first.get("email_subject") or "Autopilot update",
            first.get("email_opener") or "",
            first.get("email_lines") or [],
        )
    push_lines: List[str] = []
    email_lines: List[str] = []
    for payload in payloads:
        lines = payload.get("push_lines") or []
        if lines:
            push_lines.append(lines[0])
            push_lines.extend(f"  {line}" for line in lines[1:])
        elines = payload.get("email_lines") or []
        lead = (payload.get("email_opener")
                or (lines[0] if lines else ""))
        if lead:
            email_lines.append(lead)
        email_lines.extend(elines)
    subject = (
        f"Autopilot update · {league_name}"
        if league_name else "Autopilot update")
    opener = (
        f"Autopilot made {len(payloads)} updates in {league_name}."
        if league_name
        else f"Autopilot made {len(payloads)} updates.")
    return (_push_title(league_name), push_lines, subject, opener,
            email_lines)


def _section_lines(payloads) -> List[str]:
    """One league's digest section body: each item's lead, then its
    detail lines, in queue order."""
    lines: List[str] = []
    for payload in payloads:
        push_lines = payload.get("push_lines") or []
        lead = (payload.get("email_opener")
                or (push_lines[0] if push_lines else ""))
        if lead:
            lines.append(lead)
        lines.extend(payload.get("email_lines") or [])
    return lines


def _flush_account_digest(account_id, league_groups) -> None:
    """Dispatch one account's multi-league queue as a single digest.

    Exactly one push and one email per account, compiled from the
    leagues whose per-league settings enable that channel (a league
    with only one channel on still appears in that channel's digest
    and, when a channel ends up with a single league, that channel
    keeps the league's own compiled frame). The bell inbox still
    records one entry per league, with that league's compiled push
    lines and its own Autopilot page URL, so the per-league trace is
    not lost. Never raises.
    """
    if not _autopilot_alerts_enabled(account_id):
        return
    entries = []
    for (platform, league_id, season), items in league_groups.items():
        settings = store.get_settings(
            account_id, platform, league_id, season)
        payloads = [it.get("payload") or {} for it in items]
        league_name = payloads[0].get("league_name") or ""
        frames = _compile_league_frames(payloads, league_name)
        entries.append({
            "platform": platform, "league_id": league_id,
            "season": season, "settings": settings,
            "payloads": payloads, "league_name": league_name,
            "push_title": frames[0], "push_lines": frames[1],
            "email_subject": frames[2], "email_opener": frames[3],
            "email_lines": frames[4],
            "section_lines": _section_lines(payloads),
            "section_items": _section_board_items(payloads),
            "url": _page_url(platform, season, league_id),
        })
    for entry in entries:
        settings = entry["settings"]
        if settings.get("notify_push", True) \
                or settings.get("notify_email", True):
            _record_bell(
                account_id, _push_title(entry["league_name"]),
                entry["push_lines"], entry["url"], entry["league_id"],
                league_name=entry["league_name"])
    push_entries = [
        e for e in entries if e["settings"].get("notify_push", True)]
    if len(push_entries) == 1:
        entry = push_entries[0]
        _dispatch_push(
            account_id, entry["push_title"], entry["push_lines"],
            entry["url"], entry["league_id"], entry["platform"])
    elif len(push_entries) > 1:
        total = sum(len(e["payloads"]) for e in push_entries)
        names = [e["league_name"] for e in push_entries
                 if e["league_name"]]
        lead = (
            f"Autopilot made {total} updates across "
            f"{len(push_entries)} leagues")
        lead += f": {', '.join(names)}." if names else "."
        body_lines = [lead]
        for entry in push_entries:
            body_lines.append(
                f"{entry['league_name']}:" if entry["league_name"]
                else "League:")
            body_lines.extend(
                f"  {line}" for line in entry["push_lines"])
        first = push_entries[0]
        _dispatch_push(
            account_id, "Autopilot", body_lines, first["url"],
            first["league_id"], first["platform"])
    email_entries = [
        e for e in entries if e["settings"].get("notify_email", True)]

    def _entry_sections(entry_list):
        sections = [{
            "league_name": e["league_name"],
            "items": e["section_items"],
        } for e in entry_list]
        has_board = any(
            item.get("kind") in ("swap", "add", "drop")
            for section in sections for item in section["items"])
        return sections if has_board else None

    if len(email_entries) == 1:
        entry = email_entries[0]
        sections = _entry_sections(email_entries)
        _dispatch_email(
            account_id, entry["platform"], entry["league_id"],
            entry["season"], entry["email_subject"],
            entry["email_opener"], entry["email_lines"],
            league_name=entry["league_name"],
            board_sections=sections,
            verified_line=(
                _verified_line(sections, 1) if sections else ""))
    elif len(email_entries) > 1:
        total = sum(len(e["payloads"]) for e in email_entries)
        subject = f"Autopilot update · {len(email_entries)} leagues"
        opener = (
            f"Autopilot made {total} updates across "
            f"{len(email_entries)} leagues.")
        email_lines: List[str] = []
        for entry in email_entries:
            email_lines.append(
                entry["league_name"] or "Another league")
            email_lines.extend(entry["section_lines"])
        first = email_entries[0]
        sections = _entry_sections(email_entries)
        _dispatch_email(
            account_id, first["platform"], first["league_id"],
            first["season"], subject, opener, email_lines,
            league_name="", board_sections=sections,
            verified_line=(
                _verified_line(sections, len(email_entries))
                if sections else ""))


def _gap_filled(account_id, platform, league_id, season,
                gap: Dict[str, Any]) -> bool:
    """Pass-end re-check for one held coverage gap: did the pass fill it?

    The pass's own fill mechanism is the waiver cascade, so the
    cascade rows for the gap's week are the record: a row in "filled"
    status for the same slot (slot id when both sides carry one, else
    the slot name) means the slot is no longer empty. Any read
    failure answers False: dispatching an alarm that turns out
    unnecessary is the pre-hold behavior, while silently swallowing
    a real alarm is worse. Never raises.
    """
    try:
        week = gap.get("week")
        if week is None:
            return False
        cascades = store.list_cascades(
            account_id, platform, league_id, season,
            scoring_period=int(week))
        slot_id = gap.get("slot_id")
        slot = str(gap.get("slot") or "")
        for cascade in cascades or []:
            if cascade.get("status") != "filled":
                continue
            cascade_slot_id = cascade.get("gap_slot_id")
            if slot_id is not None and cascade_slot_id is not None:
                try:
                    if int(cascade_slot_id) == int(slot_id):
                        return True
                    continue
                except (TypeError, ValueError):
                    pass
            if slot and str(cascade.get("gap_slot") or "") == slot:
                return True
        return False
    except Exception:
        logger.warning("autopilot notify: gap re-check failed",
                       exc_info=True)
        return False


def _resolve_held_gap_alarm(account_id, platform, league_id, season,
                            settings, payload) -> List[Dict[str, Any]]:
    """Resolve one held gap alarm at flush time. Never raises.

    Each gap on the held item is re-checked (see _gap_filled). A gap
    still open dispatches the alarm: the stored frame verbatim when
    every gap is open, or the same frame carrying only the open
    gaps' lines when the pass filled some of them. Filled gaps come
    back as one resolved payload for the league's digest, one note
    line per filled gap, so the digest shows the gap as resolved
    beside the fill's own board row. A held item with no re-check
    entries (queued before they existed) can be neither confirmed
    nor cleared, so it dispatches as stored.
    """
    league_name = (payload or {}).get("league_name") or ""
    gaps = (payload or {}).get("gaps") or []
    if not gaps:
        _send(
            account_id, platform, league_id, season, settings,
            (payload or {}).get("push_title")
            or _push_title(league_name),
            (payload or {}).get("push_lines") or [],
            (payload or {}).get("email_subject")
            or "Autopilot needs your attention",
            (payload or {}).get("email_opener") or "",
            (payload or {}).get("email_lines") or [],
            league_name=league_name,
        )
        return []
    filled: List[Dict[str, Any]] = []
    open_gaps: List[Dict[str, Any]] = []
    for gap in gaps:
        if _gap_filled(account_id, platform, league_id, season, gap):
            filled.append(gap)
        else:
            open_gaps.append(gap)
    if open_gaps:
        if len(open_gaps) == len(gaps):
            push_lines = (payload or {}).get("push_lines") or []
            email_lines = (payload or {}).get("email_lines") or []
        else:
            stored_push = (payload or {}).get("push_lines") or []
            open_lines = [g.get("line") or "" for g in open_gaps]
            push_lines = stored_push[:1] + open_lines
            email_lines = open_lines
        _send(
            account_id, platform, league_id, season, settings,
            (payload or {}).get("push_title")
            or _push_title(league_name),
            push_lines,
            (payload or {}).get("email_subject")
            or "Autopilot needs your attention",
            (payload or {}).get("email_opener") or "",
            email_lines,
            league_name=league_name,
        )
    if not filled:
        return []
    resolved_lines = [
        f"Coverage gap at {g.get('slot') or 'a slot'} was filled "
        "during this pass."
        for g in filled
    ]
    subject = (
        f"Autopilot update · {league_name}"
        if league_name else "Autopilot update")
    return [{
        "push_title": (payload or {}).get("push_title")
        or _push_title(league_name),
        "push_lines": resolved_lines,
        "email_subject": subject,
        "email_opener": resolved_lines[0],
        "email_lines": resolved_lines[1:],
        "league_name": league_name,
        "board_items": [
            {"kind": "note", "note": line} for line in resolved_lines
        ],
    }]


def flush_queued_notifications() -> Dict[str, Any]:
    """Deliver every queued routine report, compiled per account.

    Called at the end of each Autopilot cron pass. Accounts with a
    single queued league flush exactly as an immediate send would
    have delivered them, just batched (see _compile_league_frames).
    Accounts with several queued leagues get the account digest (see
    _flush_account_digest): one email and one push across all their
    leagues, with the bell inbox still recording one entry per
    league. Held gap alarms resolve first, league by league (see
    _resolve_held_gap_alarm): a filled gap folds into the league's
    digest payloads as a resolved note, a still-open gap dispatches
    its alarm outside the digest, and a league left with no routine
    payloads takes no part in the digest at all. Queue rows are
    deleted once their account group has been dispatched. Never
    raises.
    """
    summary = {"groups": 0, "items": 0}
    try:
        rows = store.list_queued_notifications()
    except Exception:
        logger.warning("autopilot notify flush: queue read failed",
                       exc_info=True)
        return summary
    accounts: Dict[Any, List[Dict[str, Any]]] = {}
    for row in rows or []:
        accounts.setdefault(row.get("account_id"), []).append(row)
    for account_id, account_rows in accounts.items():
        try:
            league_groups: Dict[Any, List[Dict[str, Any]]] = {}
            for row in account_rows:
                key = (row.get("platform"), row.get("league_id"),
                       row.get("season"))
                league_groups.setdefault(key, []).append(row)
            # Resolve held gap alarms before compiling: filled gaps
            # become resolved digest payloads, still-open gaps
            # dispatch their alarm here and contribute nothing.
            resolved: Dict[Any, List[Dict[str, Any]]] = {}
            for (platform, league_id, season), items in \
                    league_groups.items():
                settings = store.get_settings(
                    account_id, platform, league_id, season)
                payloads: List[Dict[str, Any]] = []
                for it in items:
                    payload = it.get("payload") or {}
                    if it.get("kind") == "gap_alarm":
                        payloads.extend(_resolve_held_gap_alarm(
                            account_id, platform, league_id, season,
                            settings, payload))
                    else:
                        payloads.append(payload)
                if payloads:
                    resolved[(platform, league_id, season)] = payloads
            if len(resolved) == 1:
                (platform, league_id, season), payloads = next(
                    iter(resolved.items()))
                settings = store.get_settings(
                    account_id, platform, league_id, season)
                league_name = payloads[0].get("league_name") or ""
                frames = _compile_league_frames(payloads, league_name)
                sections = [{
                    "league_name": league_name,
                    "items": _section_board_items(payloads),
                }]
                has_board = any(
                    item.get("kind") in ("swap", "add", "drop")
                    for item in sections[0]["items"])
                _send(
                    account_id, platform, league_id, season, settings,
                    frames[0], frames[1], frames[2], frames[3],
                    frames[4], league_name=league_name,
                    board_sections=sections if has_board else None,
                    verified_line=(
                        _verified_line(sections, 1) if has_board else ""),
                )
            elif resolved:
                _flush_account_digest(
                    account_id,
                    {key: [{"payload": payload}
                            for payload in payloads]
                     for key, payloads in resolved.items()})
            store.delete_queued_notifications(
                [it.get("id") for it in account_rows])
            summary["groups"] += 1
            summary["items"] += len(account_rows)
        except Exception:
            logger.warning("autopilot notify flush: group failed",
                           exc_info=True)
    return summary



def _hold_gap_alarm(account_id, platform, league_id, season, settings,
                    league_name, gap_entries) -> Dict[str, Any]:
    """Hold a run's coverage-gap alarm in the notify queue. Never raises.

    The alarm frame is exactly the needs-attention frame an
    unfilled-gap send has always used; it is stored whole so the
    flush can dispatch it unchanged if the gap is still open at pass
    end, and the per-gap re-check entries ride in the payload (see
    _resolve_held_gap_alarm). When the queue refuses the hold for a
    reason other than the channel gates (which _send re-checks
    itself), the alarm falls back to the immediate send rather than
    being lost. Returns a report fragment for notify_execution.
    """
    gap_lines = [entry["line"] for entry in gap_entries]
    subject = (
        f"Autopilot needs your attention · {league_name}"
        if league_name else "Autopilot needs your attention"
    )
    opener = (
        f"Autopilot hit a problem in {league_name}."
        if league_name
        else "Autopilot hit a problem during a lineup run."
    )
    push_lines = ["A move needs your attention."] + gap_lines
    held = _queue(
        account_id, platform, league_id, season, settings, "gap_alarm",
        _push_title(league_name), push_lines, subject, opener, gap_lines,
        league_name=league_name, payload_extra={"gaps": gap_entries},
    )
    if held.get("queued"):
        return {"queued": True, "held": True}
    if not _autopilot_alerts_enabled(account_id) or not (
            settings.get("notify_push", True)
            or settings.get("notify_email", True)):
        # Refused by the gates: an immediate send would no-op too.
        return {"held": False}
    sent_now = _send(
        account_id, platform, league_id, season, settings,
        _push_title(league_name), push_lines, subject, opener, gap_lines,
        league_name=league_name,
    )
    return {"push": bool(sent_now.get("push")),
            "email": bool(sent_now.get("email")),
            "sent": True, "held": False}


def notify_execution(account_id, platform, league_id, season,
                     result: Dict[str, Any], plan: Optional[Dict[str, Any]] = None
                     ) -> Dict[str, Any]:
    """Notify after an execute_plan run (manual Accept or scheduled Auto).

    Silent when nothing executed, nothing failed, and nothing needs
    attention. Coverage gaps on an Auto-mode plan (a starting slot no
    rostered player can fill) always report too, with their ranked
    pickup targets, even when the run had no moves at all: the gap
    alarm is held for the pass-end re-check (see _hold_gap_alarm), so
    a gap the same pass's cascade fills never alarms. Informational skips (a move overtaken by a kickoff or a
    status change: outcomes "skipped_locked" / "skipped_status") are
    never failures: on their own they send nothing at all, and when a
    run also executed moves they appear as plain "Not applied" lines
    under the normal title. The one exception is the executor's
    ``needs_attention`` flag (a starter still starting who cannot
    play, with no valid replacement): that always sends, titled as
    needing attention when nothing executed. Never raises.
    """
    try:
        groups = (result or {}).get("groups") or []
        executed = [g for g in groups if g.get("outcome") == "executed"]
        applied = [g for g in groups if g.get("outcome") == "already_applied"]
        failed = [g for g in groups if g.get("outcome") == "failed"]
        info_skips = [
            g for g in groups
            if g.get("outcome") in ("skipped_locked", "skipped_status")
        ]
        needs_attention = bool((result or {}).get("needs_attention"))
        status = (result or {}).get("status")
        # Coverage gaps (Auto runs only): a starting slot no rostered
        # player can fill is reported with its ranked pickup targets
        # instead of the run silently starting a zero. Approve-mode
        # plans carry the same gaps, but there they render in the
        # page queue and never force a notification. The gap alarm
        # does not dispatch from here: it is held for the pass-end
        # re-check (see _hold_gap_alarm), so each entry keeps the
        # slot identity the flush re-checks alongside its line.
        gap_entries: List[Dict[str, Any]] = []
        if (plan or {}).get("mode") == "auto":
            for gap in (plan or {}).get("coverage_gaps") or []:
                gap_entries.append({
                    "slot": str(gap.get("slot") or ""),
                    "slot_id": gap.get("slot_id"),
                    "week": _week(plan),
                    "line": _gap_line(gap),
                })
        gap_lines = [entry["line"] for entry in gap_entries]
        if not executed and not failed and not needs_attention \
                and not gap_lines and status not in (
                    "rejected", "verification_failed",
                ):
            return {"push": False, "email": False, "sent": False}
        settings = store.get_settings(account_id, platform, league_id, season)
        plan = plan or {}
        lines: List[str] = []
        # Board items mirror the lines for the queued digest email:
        # swap groups become board rows, everything else (IR moves,
        # skips, failures) keeps its exact line as a note.
        board_items: List[Dict[str, Any]] = []

        def _board_for(g, line):
            swaps = plan.get("swaps") or []
            idx = g.get("index")
            group = swaps[idx] if idx is not None and idx < len(swaps) \
                else {}
            rows = _swap_board_items(group)
            if rows:
                board_items.extend(rows)
            else:
                board_items.append({"kind": "note", "note": line})

        for g in executed:
            line = (
                f"{_group_label(plan, g.get('index'))}. "
                "Executed and verified by re-reading your roster."
            )
            lines.append(line)
            _board_for(g, line)
        for g in applied:
            line = (
                f"{_group_label(plan, g.get('index'))}. "
                "Already in place; no write was needed."
            )
            lines.append(line)
            _board_for(g, line)
        for g in info_skips:
            detail = g.get("detail") or "The move no longer applies."
            line = f"{_group_label(plan, g.get('index'))}. Not applied: {detail}"
            lines.append(line)
            board_items.append({"kind": "note", "note": line})
        for g in failed:
            detail = g.get("detail") or "The move failed."
            line = f"{_group_label(plan, g.get('index'))}. Failed: {detail}"
            lines.append(line)
            board_items.append({"kind": "note", "note": line})
        # Gap lines deliberately stay out of `lines` and the board:
        # they ride the held gap alarm instead (see _hold_gap_alarm),
        # so an immediate send on this run never announces a slot
        # the same pass may still fill.
        if status == "rejected" and not failed and result.get("detail"):
            lines.append(f"ESPN rejected the lineup write: {result['detail']}")
        if status == "verification_failed":
            lines.append(
                "The write was accepted but verification failed, so this "
                "league's Autopilot is paused. Check the Autopilot page."
            )
        if needs_attention:
            names = ", ".join(
                str(n) for n in (result.get("stale_starters") or [])
            ) or "A starter"
            lines.append(
                f"{names} is still starting but cannot play, and no "
                "valid replacement was available. Check the Autopilot page."
            )
        league_name = _league_name(account_id, platform, league_id)
        week = _week(plan)
        week_clause = f" for Week {week}" if week else ""
        made = executed + applied
        if made:
            deltas = [
                d for d in (_swap_delta(plan, g.get("index")) for g in made)
                if d is not None
            ]
            delta_clause = f", {sum(deltas):+.1f} pts projected" if deltas else ""
            if failed:
                lead = (
                    f"Lineup updated{week_clause}: "
                    f"{len(made)} {_moves_word(len(made))} made{delta_clause}; "
                    f"{len(failed)} {_moves_word(len(failed))} "
                    f"need{'s' if len(failed) == 1 else ''} your attention."
                )
            else:
                verified = " Verified on ESPN." if executed else ""
                lead = (
                    f"Lineup set{week_clause}: "
                    f"{len(made)} {_moves_word(len(made))}{delta_clause}."
                    f"{verified}"
                )
            push_lines = [lead] + lines
            subject = (
                f"Autopilot set your lineup · {league_name}"
                if league_name else "Autopilot set your lineup"
            )
            in_clause = f" in {league_name}" if league_name else ""
            opener = f"Autopilot set your lineup{in_clause}{week_clause}."
        else:
            push_lines = ["A move needs your attention."] + lines
            subject = (
                f"Autopilot needs your attention · {league_name}"
                if league_name else "Autopilot needs your attention"
            )
            opener = (
                f"Autopilot hit a problem in {league_name}."
                if league_name
                else "Autopilot hit a problem during a lineup run."
            )
        report: Dict[str, Any] = {
            "push": False, "email": False, "sent": False}
        # Everything except the gaps dispatches exactly as it always
        # has; the gaps ride the held alarm below instead.
        base_trigger = bool(
            executed or applied or failed or needs_attention
        ) or status in ("rejected", "verification_failed")
        if base_trigger:
            if status == "executed" and made and not failed \
                    and not needs_attention:
                # Routine report: a fully clean lineup set is not
                # worth an instant email per run (Kaedon, 2026-12-04).
                # Queue it for the compiled account summary at the
                # next cron flush. Anything partial (even an
                # informational lock skip) still sends immediately,
                # like every other action-needed frame.
                queued = _queue(
                    account_id, platform, league_id, season, settings,
                    "execution", _push_title(league_name), push_lines,
                    subject, opener, lines, league_name=league_name,
                    board_items=board_items,
                )
                report["queued"] = bool(queued.get("queued"))
            else:
                sent_now = _send(
                    account_id, platform, league_id, season, settings,
                    _push_title(league_name), push_lines, subject,
                    opener, lines, league_name=league_name,
                )
                report["push"] = bool(sent_now.get("push"))
                report["email"] = bool(sent_now.get("email"))
                report["sent"] = True
        if gap_entries:
            held = _hold_gap_alarm(
                account_id, platform, league_id, season, settings,
                league_name, gap_entries)
            if held.get("queued"):
                report["queued"] = True
            if held.get("sent"):
                report["push"] = report["push"] or bool(held.get("push"))
                report["email"] = (
                    report["email"] or bool(held.get("email")))
                report["sent"] = True
            report["held"] = bool(held.get("held"))
        return report
    except Exception:
        logger.warning("autopilot notify_execution failed", exc_info=True)
        return {"push": False, "email": False, "sent": False}


def notify_plan_waiting(account_id, platform, league_id, season,
                        plan: Dict[str, Any]) -> Dict[str, Any]:
    """Notify that a scheduled Approve run queued moves. Never raises."""
    try:
        swaps = (plan or {}).get("swaps") or []
        if not swaps:
            return {"push": False, "email": False, "sent": False}
        settings = store.get_settings(account_id, platform, league_id, season)
        lines = [
            f"{_group_label(plan, i)} (+{g.get('delta'):.1f} start score)"
            if isinstance(g.get("delta"), (int, float))
            and g.get("kind") != "ir"
            else _group_label(plan, i)
            for i, g in enumerate(swaps)
        ]
        league_name = _league_name(account_id, platform, league_id)
        count = len(swaps)
        word = _moves_word(count)
        lead = (
            f"{count} lineup {word} "
            f"{'is' if count == 1 else 'are'} ready for your approval."
        )
        subject = (
            f"Autopilot moves waiting · {league_name}"
            if league_name else "Autopilot moves waiting"
        )
        opener = (
            f"Autopilot has {count} lineup {word} ready in {league_name}."
            if league_name
            else f"Autopilot has {count} lineup {word} ready for your approval."
        )
        report = _send(
            account_id, platform, league_id, season, settings,
            _push_title(league_name), [lead] + lines, subject, opener, lines,
            league_name=league_name,
        )
        report["sent"] = True
        return report
    except Exception:
        logger.warning("autopilot notify_plan_waiting failed", exc_info=True)
        return {"push": False, "email": False, "sent": False}


_ATTEMPT_LABELS = {
    "claim_failed": "the waiver claim missed at processing",
    "unavailable": "no longer available when Autopilot reached him",
    "below_bar": "did not clear the bar against the player he would "
                 "have replaced",
    "rejected": "ESPN rejected the move",
}


def _attempt_lines(attempts, targets, got_name=None) -> List[str]:
    """Compile a cascade's attempt history into summary lines.

    One line per target that was tried and did not land, in the order
    Autopilot tried them. Placed claims are intermediate steps, not
    outcomes, so they never appear; the target that landed is the
    summary's headline, not a line. Names resolve through the
    cascade's target list.
    """
    names = {}
    for target in targets or []:
        try:
            names[int(target.get("player_id"))] = target.get("name")
        except (TypeError, ValueError):
            continue
    lines: List[str] = []
    seen = set()
    for attempt in attempts or []:
        outcome = attempt.get("outcome")
        if outcome not in _ATTEMPT_LABELS:
            continue
        target_id = attempt.get("target_id")
        name = names.get(target_id) if target_id is not None else None
        name = name or attempt.get("target_name") or "A target"
        if got_name and name == got_name:
            continue
        key = (target_id, outcome)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"Tried {name}: {_ATTEMPT_LABELS[outcome]}.")
    return lines


def notify_cascade_event(account_id, platform, league_id, season, event, *,
                         week=None, slot=None, target_name=None,
                         drop_name=None, reason=None, process_label=None,
                         attempts=None, targets=None,
                         next_target_name=None) -> Dict[str, Any]:
    """Tell the owner how a waiver cascade resolved. Never raises.

    Notification policy (Kaedon, 2026-12-04): intermediate steps
    never notify. A placed claim and a missed claim ("failed_next")
    send nothing at all: the cascade advances to the next target on
    its own, and a "we missed Darren Waller" email is pointless.

    - "won" / "added" (the gap is filled): a routine report, queued
      for the compiled account summary. When earlier targets were
      tried first, the summary compiles them: every target tried, in
      order, and the one who landed.
    - "exhausted" / "stopped": the cascade needs the owner, so these
      dispatch immediately, with the full attempt list compiled in.
    """
    report = {"push": False, "email": False, "sent": False}
    if event in ("placed", "failed_next"):
        return report
    try:
        settings = store.get_settings(
            account_id, platform, league_id, season)
        league_name = _league_name(account_id, platform, league_id)
        slot_label = slot or "coverage"
        tried = _attempt_lines(attempts, targets, got_name=target_name)

        def _fill_board_items():
            """Board rows for a filled cascade: the landed target as
            the IN side (resolved through the cascade's own target
            list, which carries its ESPN player id and canon id),
            the drop as the OUT side when there was one (resolved by
            unique exact name match), tried targets as notes."""
            target_entry = next(
                (t for t in targets or []
                 if t.get("name") == target_name), {})
            in_player = _board_player(
                name=target_name,
                espn_id=target_entry.get("player_id"),
                canon_id=target_entry.get("canon_id"),
                pos=target_entry.get("pos"))
            out_player = _board_player(name=drop_name) \
                if drop_name else None
            kind = "swap" if out_player else "add"
            items = [{
                "kind": kind, "in": in_player, "out": out_player,
                "note": "",
            }]
            items.extend(
                {"kind": "note", "note": line} for line in tried)
            return items

        if event == "won":
            lead = (
                f"Autopilot's waiver claim won {target_name} for your "
                f"{slot_label} slot in Week {week}."
            )
            lines = tried + (
                [f"Dropped {drop_name} to make room."]
                if drop_name else []
            )
            subject = (
                f"Autopilot won {target_name} · {league_name}"
                if league_name else f"Autopilot won {target_name}"
            )
            return _queue(
                account_id, platform, league_id, season, settings,
                "cascade_filled", _push_title(league_name), [lead] + lines,
                subject, lead, lines, league_name=league_name,
                board_items=_fill_board_items(),
            ) | {"sent": False}
        if event == "added":
            lead = (
                f"Autopilot added {target_name} for your {slot_label} "
                f"slot in Week {week}."
            )
            lines = tried + (
                [f"Dropped {drop_name} to make room."]
                if drop_name else []
            )
            subject = (
                f"Autopilot added {target_name} · {league_name}"
                if league_name else f"Autopilot added {target_name}"
            )
            return _queue(
                account_id, platform, league_id, season, settings,
                "cascade_filled", _push_title(league_name), [lead] + lines,
                subject, lead, lines, league_name=league_name,
                board_items=_fill_board_items(),
            ) | {"sent": False}
        if event == "exhausted":
            lead = (
                f"Autopilot could not fill your {slot_label} slot in "
                f"Week {week}: every target on the list was tried."
            )
            lines = tried + [
                "The slot is still open. Pick a player yourself or "
                "add targets on the Autopilot page."
            ]
            subject = (
                f"Autopilot needs attention · {league_name}"
                if league_name else "Autopilot needs attention"
            )
        elif event == "stopped":
            lead = (
                f"Autopilot stopped working on your {slot_label} "
                f"slot in Week {week}."
            )
            lines = tried + ([reason] if reason else [])
            subject = (
                f"Autopilot needs attention · {league_name}"
                if league_name else "Autopilot needs attention"
            )
        else:
            return report
        report = _send(
            account_id, platform, league_id, season, settings,
            _push_title(league_name), [lead] + lines, subject, lead,
            lines, league_name=league_name,
        )
        report["sent"] = True
        return report
    except Exception:
        logger.warning("autopilot notify_cascade_event failed", exc_info=True)
        return report


def notify_missed_run(account_id, platform, league_id, season,
                      window_label: str, week: Optional[int] = None
                      ) -> Dict[str, Any]:
    """Notify that a scheduled Auto window closed with no run at all.

    Sent by the missed-run watchdog (autopilot_watchdog), at most once
    per (league, window): the watchdog claims the window in the store
    before calling this. Uses the needs-attention frame: push title
    "Autopilot · <League Name>", subject "Autopilot needs your
    attention · <League Name>". ``window_label`` is the window's start
    in Eastern, e.g. "Sunday 11:30 AM ET". Never raises.
    """
    try:
        settings = store.get_settings(account_id, platform, league_id, season)
        league_name = _league_name(account_id, platform, league_id)
        week_clause = f" for Week {week}" if week else ""
        lead = (
            f"The {window_label} window run never happened{week_clause}, "
            "so your lineup was not set."
        )
        lines = [
            "Run now is available on the league's Autopilot page.",
        ]
        subject = (
            f"Autopilot needs your attention · {league_name}"
            if league_name else "Autopilot needs your attention"
        )
        opener = (
            f"Autopilot missed a scheduled run in {league_name}."
            if league_name
            else "Autopilot missed a scheduled run."
        )
        report = _send(
            account_id, platform, league_id, season, settings,
            _push_title(league_name), [lead] + lines, subject, opener, lines,
            league_name=league_name,
        )
        report["sent"] = True
        return report
    except Exception:
        logger.warning("autopilot notify_missed_run failed", exc_info=True)
        return {"push": False, "email": False, "sent": False}
